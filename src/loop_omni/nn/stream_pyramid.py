# -*- coding: utf-8 -*-
"""Streaming 3-Tier Geometric Slot Pyramid (`RollingSlotPyramidState`, `StreamingSlotPyramidV5`).

Designed for Loop-Omni v0.5.0-r2 Sequential-in-Time (`B=64, W=256`), Parallel-across-Streams
training and streaming inference:
- Wraps an existing `SlotPyramidAttentionV4` + `w_raw_mqa: BF16Linear` + `k_raw_norm: AnchorRMSNorm`
  with ZERO duplicate learnable weights and ZERO duplicate `state_dict()` keys.
- Zero-external-dependency NVRTC CUDA C++ kernels (`0 B` local spill on `sm_89` and `sm_120`,
  `ctypes.c_void_p` buffers, SHA-256 `.cubin` disk cache) for BOTH:
  1) `ingest_ragged` (L0 raw ring + L1 geometric cohesion slots + L2 adaptive GaussMax pages),
  2) `attend_frontier` (L2 hot read + exact VOI gate + single-softmax two-hop + L0 raw MQA),
  with exact forward + backward autograd AND automatic pure-PyTorch fallback on CPU / non-standard dims.
- Guarantees:
  - ZERO in-place mutation on any tensor requiring gradients inside the current TBTT window;
  - Exact autograd flow to `q_normed`, `e_flat`, `slot_attn.*`, `w_raw_mqa`, `k_raw_norm`;
  - ZERO GPU-CPU syncs in `attend_frontier` and `ingest_ragged` (`< 1 ms` for `B=64` on RTX 4060 Ti);
  - `detach_window()` compacts all history beyond `max_hist_tokens` so VRAM stays strictly flat.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels import runtime as _rt
from .norm import AnchorRMSNorm, BF16Linear, _run_bf16_linear, _run_stacked_linear_split
from .slot_pyramid import SlotPyramidAttentionV4


# ---------------------------------------------------------------------------
# NVRTC CUDA C++ Kernels (0 B local spill on sm_89 & sm_120, dh in (64, 128))
# ---------------------------------------------------------------------------

_PYR_NVRTC_CACHE: dict[tuple[int, int, int], dict[str, Any]] = {}

_PYR_CUDA_SOURCE = r"""
#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#define RPT (HEAD_DIM / 32)
#define STRIDE_2D (2 * HEAD_DIM)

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

static __device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    } else {
        const float e = expf(x);
        return e / (1.0f + e);
    }
}

static __device__ __forceinline__ const float* two_tier_ptr_f32(
    const float* hist_p, const float* win_p, int id, int n_hist, int row_stride
) {
    return (id < n_hist)
        ? (hist_p + (long long)id * row_stride)
        : (win_p + (long long)(id - n_hist) * row_stride);
}

static __device__ __forceinline__ float two_tier_scalar_f32(
    const float* hist_p, const float* win_p, int id, int n_hist
) {
    return (id < n_hist) ? hist_p[id] : win_p[id - n_hist];
}

// 4-element descending top-k insertion in pure scalar registers (0 B spill!)
static __device__ __forceinline__ void insert_top4_page(
    float sc, int pid, float ndl,
    float& g0, float& g1, float& g2, float& g3,
    int& p0, int& p1, int& p2, int& p3,
    float& n0, float& n1, float& n2, float& n3
) {
    if (sc > g3) {
        g3 = sc; p3 = pid; n3 = ndl;
        if (g3 > g2) {
            float tg = g2; g2 = g3; g3 = tg;
            int tp = p2; p2 = p3; p3 = tp;
            float tn = n2; n2 = n3; n3 = tn;
        }
        if (g2 > g1) {
            float tg = g1; g1 = g2; g2 = tg;
            int tp = p1; p1 = p2; p2 = tp;
            float tn = n1; n1 = n2; n2 = tn;
        }
        if (g1 > g0) {
            float tg = g0; g0 = g1; g1 = tg;
            int tp = p0; p0 = p1; p1 = tp;
            float tn = n0; n0 = n1; n1 = tn;
        }
    }
}

static __device__ __forceinline__ void insert_top4_slot(
    float sc, long long st, int ln, int sid,
    float& a0, float& a1, float& a2, float& a3,
    long long& s0, long long& s1, long long& s2, long long& s3,
    int& l0, int& l1, int& l2, int& l3,
    int& i0, int& i1, int& i2, int& i3
) {
    if (sc > a3) {
        a3 = sc; s3 = st; l3 = ln; i3 = sid;
        if (a3 > a2) {
            float ta = a2; a2 = a3; a3 = ta;
            long long ts = s2; s2 = s3; s3 = ts;
            int tl = l2; l2 = l3; l3 = tl;
            int ti = i2; i2 = i3; i3 = ti;
        }
        if (a2 > a1) {
            float ta = a1; a1 = a2; a2 = ta;
            long long ts = s1; s1 = s2; s2 = ts;
            int tl = l1; l1 = l2; l2 = tl;
            int ti = i1; i1 = i2; i2 = ti;
        }
        if (a1 > a0) {
            float ta = a0; a0 = a1; a1 = ta;
            long long ts = s0; s0 = s1; s1 = ts;
            int tl = l0; l0 = l1; l1 = tl;
            int ti = i0; i0 = i1; i1 = ti;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: L0 Raw Ring Buffer Write (1 thread per token, zero sync!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void stream_pyr_raw_ring_write_kernel(
    const int* __restrict__ lane_offsets,
    const long long* __restrict__ init_lane_pos,
    const int* __restrict__ doc_flat,
    int* __restrict__ lane_raw_ids,
    int* __restrict__ lane_raw_docs,
    long long* __restrict__ lane_raw_pos,
    int B,
    int raw_base_id,
    int M_hist
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int s0 = lane_offsets[b];
    const int s1 = lane_offsets[b + 1];
    const int L = s1 - s0;
    const int tau_start = (L > M_hist) ? (L - M_hist) : 0;
    const long long p0 = init_lane_pos[b];
    const long long row_base = (long long)b * M_hist;

    for (int tau = tau_start + threadIdx.x; tau < L; tau += 128) {
        const int t = s0 + tau;
        const long long pos = p0 + tau;
        const int ring = (int)(pos % (long long)M_hist);
        lane_raw_ids[row_base + ring] = raw_base_id + t;
        lane_raw_docs[row_base + ring] = doc_flat[t];
        lane_raw_pos[row_base + ring] = pos;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused Ragged Ingest Forward (1 warp per (b, h), 0 B spill!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 1) void stream_pyr_ingest_fwd_kernel(
    const void* __restrict__ k_flat,
    const void* __restrict__ v_flat,
    const float* __restrict__ w_eff_flat,
    const int* __restrict__ doc_flat,
    const int* __restrict__ mod_flat,
    const int* __restrict__ lane_offsets,
    const float* __restrict__ thresh_cold_sq,   // [H]
    const float* __restrict__ thresh_hot_sq,    // [H]
    // Input per-lane / per-(b,h) states
    const long long* __restrict__ in_lane_pos,
    const long long* __restrict__ in_doc_start_pos,
    const int* __restrict__ in_last_doc,
    const int* __restrict__ in_last_mod,
    const unsigned char* __restrict__ in_has_any,
    const float* __restrict__ in_last_k,
    const unsigned char* __restrict__ in_has_open,
    const float* __restrict__ in_open_k_sum,
    const float* __restrict__ in_open_v_sum,
    const float* __restrict__ in_open_m,
    const float* __restrict__ in_open_q_sum,
    const long long* __restrict__ in_open_start,
    const int* __restrict__ in_open_len,
    const int* __restrict__ in_open_doc,
    const float* __restrict__ in_prev_slot_k,
    const int* __restrict__ in_prev_slot_doc,
    const unsigned char* __restrict__ in_has_prev_slot,
    const float* __restrict__ in_pend_k_sum,
    const float* __restrict__ in_pend_v_sum,
    const float* __restrict__ in_pend_m_sum,
    const float* __restrict__ in_pend_q_sum,
    const int* __restrict__ in_pend_doc,
    const long long* __restrict__ in_pend_end_pos,
    // Mutable non-diff metadata queues & arenas (cloned/pre-grown by caller)
    int* __restrict__ unclosed_sids,
    int* __restrict__ unclosed_cnt,
    int* __restrict__ lane_page_ids,
    int* __restrict__ lane_page_cnt,
    float* __restrict__ slot_disp_buf,
    long long* __restrict__ slot_start_buf,
    int* __restrict__ slot_len_buf,
    int* __restrict__ slot_doc_buf,
    float* __restrict__ page_disp_buf,
    int* __restrict__ page_doc_buf,
    int* __restrict__ page_slot_cnt_buf,
    long long* __restrict__ page_end_pos_buf,
    int* __restrict__ page_member_sids_buf,
    // Output differentiable tensors for this ingest call
    float* __restrict__ new_slot_kv,            // [max_new_s, 2*dh]
    float* __restrict__ new_slot_m,             // [max_new_s]
    float* __restrict__ new_page_kv,            // [max_new_p, 2*dh]
    float* __restrict__ new_page_m,             // [max_new_p]
    // Output updated states
    long long* __restrict__ out_lane_pos,
    long long* __restrict__ out_doc_start_pos,
    int* __restrict__ out_last_doc,
    int* __restrict__ out_last_mod,
    unsigned char* __restrict__ out_has_any,
    float* __restrict__ out_last_k,
    unsigned char* __restrict__ out_has_open,
    float* __restrict__ out_open_k_sum,
    float* __restrict__ out_open_v_sum,
    float* __restrict__ out_open_m,
    float* __restrict__ out_open_q_sum,
    long long* __restrict__ out_open_start,
    int* __restrict__ out_open_len,
    int* __restrict__ out_open_doc,
    float* __restrict__ out_prev_slot_k,
    int* __restrict__ out_prev_slot_doc,
    unsigned char* __restrict__ out_has_prev_slot,
    float* __restrict__ out_pend_k_sum,
    float* __restrict__ out_pend_v_sum,
    float* __restrict__ out_pend_m_sum,
    float* __restrict__ out_pend_q_sum,
    int* __restrict__ out_pend_doc,
    long long* __restrict__ out_pend_end_pos,
    // Backward routing maps + atomic counters + telemetry
    int* __restrict__ tok_slot_id,              // [S_tot, H]
    int* __restrict__ tok_lane,                 // [S_tot]
    int* __restrict__ slot_dst_page,            // [max_new_s]
    int* __restrict__ init_open_dst_slot,       // [B, H]
    int* __restrict__ init_pend_dst_page,       // [B, H]
    int* __restrict__ alloc_counters,           // [2]: [0]=slot_cnt, [1]=page_cnt
    float* __restrict__ stat_buf,               // [3*H + 5]: k_sq[H], slot_sq[H], slot_cnt[H], nf_hard[H]... -> see layout below
    int B,
    int H,
    int s_base,
    int p_base,
    int U_cap,
    int P_lane_cap,
    int page_cap,
    int p_min,
    int p_max,
    int enable_slot_comp,
    int enable_l2_pages,
    int use_adaptive_l2,
    int record_stats,
    int in_train_grad,
    int dtype_code
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh - b * H;
    if (b >= B) return;
    const int lane = threadIdx.x;

    const int s0_tok = lane_offsets[b];
    const int s1_tok = lane_offsets[b + 1];
    const int L = s1_tok - s0_tok;

    const long long bh_vec = (long long)bh * HEAD_DIM;

    __shared__ float sh_lk[HEAD_DIM];
    __shared__ float sh_psk[HEAD_DIM];
    float ok[RPT], ov[RPT], pk[RPT], pv[RPT];
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        ok[u] = in_open_k_sum[bh_vec + d];
        ov[u] = in_open_v_sum[bh_vec + d];
        pk[u] = in_pend_k_sum[bh_vec + d];
        pv[u] = in_pend_v_sum[bh_vec + d];
        sh_lk[d] = in_last_k[bh_vec + d];
        sh_psk[d] = in_prev_slot_k[bh_vec + d];
    }

    float om = in_open_m[bh];
    float oq = in_open_q_sum[bh];
    long long ost = in_open_start[bh];
    int olen = in_open_len[bh];
    int odoc = in_open_doc[bh];
    bool has_o = (in_has_open[bh] != 0);

    float pm = in_pend_m_sum[bh];
    float pq = in_pend_q_sum[bh];
    int pdoc = in_pend_doc[bh];
    long long pend_end = in_pend_end_pos[bh];

    int ps_doc = in_prev_slot_doc[bh];
    bool has_ps = (in_has_prev_slot[bh] != 0);

    long long lpos = in_lane_pos[b];
    long long dstart = in_doc_start_pos[b];
    int ldoc = in_last_doc[b];
    int lmod = in_last_mod[b];
    bool has_any = (in_has_any[b] != 0);

    int u_cnt = unclosed_cnt[bh];
    int p_cnt = lane_page_cnt[bh];

    bool open_has_init = has_o;
    bool pend_has_init = (u_cnt > 0);
    int open_tok_start = -1;
    int init_o_dst = has_o ? -2 : -1;
    int init_p_dst = (u_cnt > 0) ? -3 : -1;

    const float th_cold = thresh_cold_sq[h];
    const float th_hot = thresh_hot_sq[h];

    float acc_k_sq = 0.0f;
    float acc_k_cnt = 0.0f;
    float acc_sl_sq = 0.0f;
    float acc_sl_cnt = 0.0f;
    float acc_nf_cnt = 0.0f;
    float acc_nf_hard = 0.0f;
    float acc_p_nf_cnt = 0.0f;
    float acc_p_nf_hard = 0.0f;

    const long long u_row_base = (long long)bh * U_cap;
    const long long p_row_base = (long long)bh * P_lane_cap;

    for (int t = s0_tok; t < s1_tok; ++t) {
        if (h == 0 && lane == 0) {
            tok_lane[t] = b;
        }
        const long long th = (long long)t * H + h;
        const long long th_vec = th * HEAD_DIM;
        const float wt = fmaxf(w_eff_flat[th], 1e-6f);
        const int dt = doc_flat[t];
        const int mt = mod_flat[t];

        float kt[RPT], vt[RPT];
        float kn2_part = 0.0f;
        float dk2_part = 0.0f;
        float diff_o_part = 0.0f;
        const float inv_om_det = 1.0f / fmaxf(om, 1e-12f);

        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            const float kv = load_elem(k_flat, th_vec + d, dtype_code);
            const float vv = load_elem(v_flat, th_vec + d, dtype_code);
            kt[u] = kv;
            vt[u] = vv;
            kn2_part += kv * kv;
            const float dk = kv - sh_lk[d];
            dk2_part += dk * dk;
            const float do_v = kv - ok[u] * inv_om_det;
            diff_o_part += do_v * do_v;
        }
        const float kn2 = warp_sum_32(kn2_part);
        const float dk2 = warp_sum_32(dk2_part);
        const float dist2_o = warp_sum_32(diff_o_part);

        const bool same_doc = has_any && (dt == ldoc);
        const bool same_mod = has_any && (mt == lmod);
        const bool same_seg = same_doc && same_mod;
        const bool is_doc_chg = has_any && (!same_doc);

        if (record_stats && in_train_grad && same_seg) {
            acc_k_sq += dk2;
            acc_k_cnt += 1.0f;
        }

        const bool forced_open = (!enable_slot_comp) || (!same_seg);
        const bool b_open = forced_open || (!has_o) || (dist2_o > th_cold);

        if (record_stats && (!forced_open)) {
            acc_nf_cnt += 1.0f;
            if (b_open) acc_nf_hard += 1.0f;
        }

        // Close currently open L1 slot if has_o && b_open
        if (has_o && b_open) {
            const float m_safe = fmaxf(om, 1e-6f);
            const float inv_m = 1.0f / m_safe;
            float k_cl[RPT], v_cl[RPT];
            float kb2_part = 0.0f;
            float dsk_part = 0.0f;
            float dp_part = 0.0f;
            const float inv_pm_det = 1.0f / fmaxf(pm, 1e-12f);

            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                const float kc = ok[u] * inv_m;
                const float vc = ov[u] * inv_m;
                k_cl[u] = kc;
                v_cl[u] = vc;
                kb2_part += kc * kc;
                const float dsk = kc - sh_psk[d];
                dsk_part += dsk * dsk;
                const float dp = kc - pk[u] * inv_pm_det;
                dp_part += dp * dp;
            }
            const float kb2 = warp_sum_32(kb2_part);
            const float dsk2 = warp_sum_32(dsk_part);
            const float dp2 = warp_sum_32(dp_part);
            const float disp_cl = sqrtf(fmaxf(0.0f, oq * inv_m - kb2));

            if (record_stats && in_train_grad && has_ps && (ps_doc == odoc)) {
                acc_sl_sq += dsk2;
                acc_sl_cnt += 1.0f;
            }

            int s_loc = 0;
            if (lane == 0) {
                s_loc = atomicAdd(&alloc_counters[0], 1);
            }
            s_loc = __shfl_sync(0xffffffffu, s_loc, 0);
            const int s_glb = s_base + s_loc;

            // Write differentiable closed slot KV & M + metadata
            const long long s_kv_base = (long long)s_loc * STRIDE_2D;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                new_slot_kv[s_kv_base + d] = k_cl[u];
                new_slot_kv[s_kv_base + HEAD_DIM + d] = v_cl[u];
            }
            if (lane == 0) {
                new_slot_m[s_loc] = om;
                slot_disp_buf[s_glb] = disp_cl;
                slot_start_buf[s_glb] = ost;
                slot_len_buf[s_glb] = olen;
                slot_doc_buf[s_glb] = odoc;
                slot_dst_page[s_loc] = enable_l2_pages ? -3 : -1;
                if (open_has_init) {
                    init_o_dst = s_loc;
                    open_has_init = false;
                }
                if (open_tok_start >= 0) {
                    for (int j = open_tok_start; j < t; ++j) {
                        tok_slot_id[(long long)j * H + h] = s_loc;
                    }
                    open_tok_start = -1;
                }
            }
            open_has_init = false;
            open_tok_start = -1;

            // Pre-append L2 page seal check
            if (enable_l2_pages) {
                const bool doc_diff_p = (u_cnt > 0) && (pdoc != odoc);
                const bool adapt_open = use_adaptive_l2 && (u_cnt >= p_min) && (pdoc == odoc) && (dp2 > th_hot);
                const bool seal_pre = (u_cnt > 0) && (doc_diff_p || (use_adaptive_l2 ? adapt_open : (u_cnt >= p_max)));

                if (record_stats && use_adaptive_l2 && has_ps && (ps_doc == odoc)) {
                    acc_p_nf_cnt += 1.0f;
                    if (adapt_open || (u_cnt == 0)) acc_p_nf_hard += 1.0f;
                }

                if (seal_pre) {
                    const float inv_m2 = 1.0f / fmaxf(pm, 1e-12f);
                    float km_p[RPT], vm_p[RPT];
                    float km2_part = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) {
                        km_p[u] = pk[u] * inv_m2;
                        vm_p[u] = pv[u] * inv_m2;
                        km2_part += km_p[u] * km_p[u];
                    }
                    const float km2 = warp_sum_32(km2_part);
                    const float disp_p = sqrtf(fmaxf(0.0f, pq * inv_m2 - km2));

                    int p_loc = 0;
                    if (lane == 0) p_loc = atomicAdd(&alloc_counters[1], 1);
                    p_loc = __shfl_sync(0xffffffffu, p_loc, 0);
                    const int p_glb = p_base + p_loc;

                    const long long p_kv_base = (long long)p_loc * STRIDE_2D;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) {
                        const int d = u * 32 + lane;
                        new_page_kv[p_kv_base + d] = km_p[u];
                        new_page_kv[p_kv_base + HEAD_DIM + d] = vm_p[u];
                    }
                    if (lane == 0) {
                        new_page_m[p_loc] = pm;
                        page_disp_buf[p_glb] = disp_p;
                        page_doc_buf[p_glb] = pdoc;
                        page_slot_cnt_buf[p_glb] = u_cnt;
                        page_end_pos_buf[p_glb] = pend_end;
                        const long long m_base = (long long)p_glb * page_cap;
                        for (int ui = 0; ui < page_cap; ++ui) {
                            if (ui < u_cnt) {
                                const int sid_u = unclosed_sids[u_row_base + ui];
                                page_member_sids_buf[m_base + ui] = sid_u;
                                if (sid_u >= s_base) slot_dst_page[sid_u - s_base] = p_loc;
                                unclosed_sids[u_row_base + ui] = -1;
                            } else {
                                page_member_sids_buf[m_base + ui] = -1;
                            }
                        }
                        if (p_cnt < P_lane_cap) {
                            lane_page_ids[p_row_base + p_cnt] = p_glb;
                            p_cnt += 1;
                        }
                        if (pend_has_init) {
                            init_p_dst = p_loc;
                            pend_has_init = false;
                        }
                    }
                    p_cnt = __shfl_sync(0xffffffffu, p_cnt, 0);
                    pend_has_init = false;
                    u_cnt = 0;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) { pk[u] = 0.0f; pv[u] = 0.0f; }
                    pm = 0.0f; pq = 0.0f; pdoc = -1; pend_end = 0;
                }
            }

            // Append closed slot s_glb to unclosed queue & pending L2 accumulators
            if (lane == 0 && u_cnt < U_cap) {
                unclosed_sids[u_row_base + u_cnt] = s_glb;
            }
            if (u_cnt < U_cap) u_cnt += 1;

            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                pk[u] += m_safe * k_cl[u];
                pv[u] += m_safe * v_cl[u];
                sh_psk[d] = k_cl[u];
            }
            pm += m_safe;
            pq += m_safe * kb2;
            pdoc = odoc;
            pend_end = ost + (long long)olen - 1;
            ps_doc = odoc;
            has_ps = true;

            // Post-append L2 page seal (hit p_max OR doc boundary flush!)
            if (enable_l2_pages && (u_cnt >= p_max || (is_doc_chg && u_cnt > 0))) {
                const float inv_m2 = 1.0f / fmaxf(pm, 1e-12f);
                float km_p[RPT], vm_p[RPT];
                float km2_part = 0.0f;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) {
                    km_p[u] = pk[u] * inv_m2;
                    vm_p[u] = pv[u] * inv_m2;
                    km2_part += km_p[u] * km_p[u];
                }
                const float km2 = warp_sum_32(km2_part);
                const float disp_p = sqrtf(fmaxf(0.0f, pq * inv_m2 - km2));

                int p_loc = 0;
                if (lane == 0) p_loc = atomicAdd(&alloc_counters[1], 1);
                p_loc = __shfl_sync(0xffffffffu, p_loc, 0);
                const int p_glb = p_base + p_loc;

                const long long p_kv_base = (long long)p_loc * STRIDE_2D;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) {
                    const int d = u * 32 + lane;
                    new_page_kv[p_kv_base + d] = km_p[u];
                    new_page_kv[p_kv_base + HEAD_DIM + d] = vm_p[u];
                }
                if (lane == 0) {
                    new_page_m[p_loc] = pm;
                    page_disp_buf[p_glb] = disp_p;
                    page_doc_buf[p_glb] = pdoc;
                    page_slot_cnt_buf[p_glb] = u_cnt;
                    page_end_pos_buf[p_glb] = pend_end;
                    const long long m_base = (long long)p_glb * page_cap;
                    for (int ui = 0; ui < page_cap; ++ui) {
                        if (ui < u_cnt) {
                            const int sid_u = unclosed_sids[u_row_base + ui];
                            page_member_sids_buf[m_base + ui] = sid_u;
                            if (sid_u >= s_base) slot_dst_page[sid_u - s_base] = p_loc;
                            unclosed_sids[u_row_base + ui] = -1;
                        } else {
                            page_member_sids_buf[m_base + ui] = -1;
                        }
                    }
                    if (p_cnt < P_lane_cap) {
                        lane_page_ids[p_row_base + p_cnt] = p_glb;
                        p_cnt += 1;
                    }
                    if (pend_has_init) {
                        init_p_dst = p_loc;
                        pend_has_init = false;
                    }
                }
                p_cnt = __shfl_sync(0xffffffffu, p_cnt, 0);
                pend_has_init = false;
                u_cnt = 0;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) { pk[u] = 0.0f; pv[u] = 0.0f; }
                pm = 0.0f; pq = 0.0f; pdoc = -1; pend_end = 0;
            }
        }

        // Update open tail slot with token t
        if ((!has_o) || b_open) {
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                ok[u] = wt * kt[u];
                ov[u] = wt * vt[u];
            }
            om = wt;
            oq = wt * kn2;
            ost = lpos;
            olen = 1;
            odoc = dt;
            has_o = true;
            open_tok_start = t;
        } else {
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                ok[u] += wt * kt[u];
                ov[u] += wt * vt[u];
            }
            om += wt;
            oq += wt * kn2;
            olen += 1;
            if (open_tok_start < 0) open_tok_start = t;
        }

        if (!same_doc) dstart = lpos;
        lpos += 1;
        ldoc = dt;
        lmod = mt;
        has_any = true;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) sh_lk[u * 32 + lane] = kt[u];
    }

    // Mark remaining tokens still in final open tail as -2
    if (lane == 0) {
        if (open_has_init) init_o_dst = -2;
        if (open_tok_start >= 0) {
            for (int j = open_tok_start; j < s1_tok; ++j) {
                tok_slot_id[(long long)j * H + h] = -2;
            }
        }
        init_open_dst_slot[bh] = init_o_dst;
        init_pend_dst_page[bh] = init_p_dst;
    }

    // Store final states
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        out_open_k_sum[bh_vec + d] = ok[u];
        out_open_v_sum[bh_vec + d] = ov[u];
        out_pend_k_sum[bh_vec + d] = pk[u];
        out_pend_v_sum[bh_vec + d] = pv[u];
        out_last_k[bh_vec + d] = sh_lk[d];
        out_prev_slot_k[bh_vec + d] = sh_psk[d];
    }
    if (lane == 0) {
        out_open_m[bh] = om;
        out_open_q_sum[bh] = oq;
        out_open_start[bh] = ost;
        out_open_len[bh] = olen;
        out_open_doc[bh] = odoc;
        out_has_open[bh] = has_o ? 1 : 0;

        out_pend_m_sum[bh] = pm;
        out_pend_q_sum[bh] = pq;
        out_pend_doc[bh] = pdoc;
        out_pend_end_pos[bh] = pend_end;

        out_prev_slot_doc[bh] = ps_doc;
        out_has_prev_slot[bh] = has_ps ? 1 : 0;

        unclosed_cnt[bh] = u_cnt;
        lane_page_cnt[bh] = p_cnt;

        if (h == 0) {
            out_lane_pos[b] = lpos;
            out_doc_start_pos[b] = dstart;
            out_last_doc[b] = ldoc;
            out_last_mod[b] = lmod;
            out_has_any[b] = has_any ? 1 : 0;
        }

        // Telemetry layout in stat_buf (len = 4*H + 4):
        // [0..H-1]: k_sq, [H..2H-1]: slot_sq, [2H..3H-1]: slot_cnt, [3H..4H-1]: nf_hard
        // [4H+0]: k_cnt, [4H+1]: nf_cnt, [4H+2]: p_nf_cnt, [4H+3]: p_nf_hard
        if (record_stats) {
            if (in_train_grad) {
                if (acc_k_sq != 0.0f) atomicAdd(&stat_buf[h], acc_k_sq);
                if (h == 0 && acc_k_cnt != 0.0f) atomicAdd(&stat_buf[4 * H + 0], acc_k_cnt);
                if (acc_sl_sq != 0.0f) atomicAdd(&stat_buf[H + h], acc_sl_sq);
                if (acc_sl_cnt != 0.0f) atomicAdd(&stat_buf[2 * H + h], acc_sl_cnt);
            }
            if (acc_nf_hard != 0.0f) atomicAdd(&stat_buf[3 * H + h], acc_nf_hard);
            if (h == 0 && acc_nf_cnt != 0.0f) atomicAdd(&stat_buf[4 * H + 1], acc_nf_cnt);
            if (acc_p_nf_cnt != 0.0f) atomicAdd(&stat_buf[4 * H + 2], acc_p_nf_cnt);
            if (acc_p_nf_hard != 0.0f) atomicAdd(&stat_buf[4 * H + 3], acc_p_nf_hard);
        }
    }
}

// Helper: normalize mean-slot/page incoming grad -> raw sum grad (g_K, g_V, g_M)
static __device__ __forceinline__ void mean_grad_to_sum_grad(
    const float* kv_buf, const float* m_buf,
    const float* dkv_buf, const float* dm_buf,
    long long loc_id, int lane,
    float gK[RPT], float gV[RPT], float& gM
) {
    const float m_val = fmaxf(m_buf[loc_id], 1e-6f);
    const float inv_m = 1.0f / m_val;
    const long long base = loc_id * STRIDE_2D;
    float dot_part = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        const float dk = dkv_buf[base + d];
        const float dv = dkv_buf[base + HEAD_DIM + d];
        const float k = kv_buf[base + d];
        const float v = kv_buf[base + HEAD_DIM + d];
        gK[u] = dk * inv_m;
        gV[u] = dv * inv_m;
        dot_part += dk * k + dv * v;
    }
    const float tot_dot = warp_sum_32(dot_part);
    gM = dm_buf[loc_id] - tot_dot * inv_m;
}

static __device__ __forceinline__ void mean_grad_to_sum_grad_any(
    const void* kv_buf, const float* m_buf,
    const float* dkv_buf, const float* dm_buf,
    long long loc_id, int lane, int kv_dtype_code,
    float gK[RPT], float gV[RPT], float& gM
) {
    const float m_val = fmaxf(m_buf[loc_id], 1e-6f);
    const float inv_m = 1.0f / m_val;
    const long long base = loc_id * STRIDE_2D;
    float dot_part = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        const float dk = dkv_buf[base + d];
        const float dv = dkv_buf[base + HEAD_DIM + d];
        const float k = load_elem(kv_buf, base + d, kv_dtype_code);
        const float v = load_elem(kv_buf, base + HEAD_DIM + d, kv_dtype_code);
        gK[u] = dk * inv_m;
        gV[u] = dv * inv_m;
        dot_part += dk * k + dv * v;
    }
    const float tot_dot = warp_sum_32(dot_part);
    gM = dm_buf[loc_id] - tot_dot * inv_m;
}

// ---------------------------------------------------------------------------
// Kernel 2b: Fused Window-Batch Ingest Forward (1 warp per (b, h), t=0..W-1, 0 B spill!)
// Produces ONE compact flat window arena + per-(b,t,h) causal open-slot snapshots & L1/L2 counts!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 1) void stream_pyr_ingest_window_fwd_kernel(
    const void* __restrict__ k_win,             // [B, W, H, dh]
    const void* __restrict__ v_win,             // [B, W, H, dh]
    const float* __restrict__ w_eff_win,        // [B, W, H]
    const int* __restrict__ doc_win,            // [B, W]
    const int* __restrict__ mod_win,            // [B, W]
    const float* __restrict__ thresh_cold_sq,   // [H]
    const float* __restrict__ thresh_hot_sq,    // [H]
    // Input per-lane / per-(b,h) states
    const long long* __restrict__ in_lane_pos,
    const long long* __restrict__ in_doc_start_pos,
    const int* __restrict__ in_last_doc,
    const int* __restrict__ in_last_mod,
    const unsigned char* __restrict__ in_has_any,
    const float* __restrict__ in_last_k,
    const unsigned char* __restrict__ in_has_open,
    const float* __restrict__ in_open_k_sum,
    const float* __restrict__ in_open_v_sum,
    const float* __restrict__ in_open_m,
    const float* __restrict__ in_open_q_sum,
    const long long* __restrict__ in_open_start,
    const int* __restrict__ in_open_len,
    const int* __restrict__ in_open_doc,
    const float* __restrict__ in_prev_slot_k,
    const int* __restrict__ in_prev_slot_doc,
    const unsigned char* __restrict__ in_has_prev_slot,
    const float* __restrict__ in_pend_k_sum,
    const float* __restrict__ in_pend_v_sum,
    const float* __restrict__ in_pend_m_sum,
    const float* __restrict__ in_pend_q_sum,
    const int* __restrict__ in_pend_doc,
    const long long* __restrict__ in_pend_end_pos,
    // Mutable non-diff metadata queues & arenas
    int* __restrict__ unclosed_sids,
    int* __restrict__ unclosed_cnt,
    int* __restrict__ lane_page_ids,
    int* __restrict__ lane_page_cnt,
    float* __restrict__ slot_disp_buf,
    long long* __restrict__ slot_start_buf,
    int* __restrict__ slot_len_buf,
    int* __restrict__ slot_doc_buf,
    float* __restrict__ page_disp_buf,
    int* __restrict__ page_doc_buf,
    int* __restrict__ page_slot_cnt_buf,
    long long* __restrict__ page_end_pos_buf,
    int* __restrict__ page_member_sids_buf,
    // Output differentiable window arenas & per-step causal open-slot snapshots
    float* __restrict__ new_slot_kv,            // [max_new_s, 2*dh]
    float* __restrict__ new_slot_m,             // [max_new_s]
    float* __restrict__ new_page_kv,            // [max_new_p, 2*dh]
    float* __restrict__ new_page_m,             // [max_new_p]
    void* __restrict__ win_open_kv,             // [B, W, H, 2*dh] in dtype_code
    float* __restrict__ win_open_m,             // [B, W, H]
    float* __restrict__ win_open_disp,          // [B, W, H]
    long long* __restrict__ win_open_start,     // [B, W, H]
    int* __restrict__ win_open_len,             // [B, W, H]
    int* __restrict__ win_page_cnt,             // [B, W, H]
    int* __restrict__ win_unclosed_cnt,         // [B, W, H]
    int* __restrict__ win_doc_id,               // [B, W]
    long long* __restrict__ win_doc_start,      // [B, W]
    // Output updated end-of-window states
    long long* __restrict__ out_lane_pos,
    long long* __restrict__ out_doc_start_pos,
    int* __restrict__ out_last_doc,
    int* __restrict__ out_last_mod,
    unsigned char* __restrict__ out_has_any,
    float* __restrict__ out_last_k,
    unsigned char* __restrict__ out_has_open,
    float* __restrict__ out_open_k_sum,
    float* __restrict__ out_open_v_sum,
    float* __restrict__ out_open_m,
    float* __restrict__ out_open_q_sum,
    long long* __restrict__ out_open_start,
    int* __restrict__ out_open_len,
    int* __restrict__ out_open_doc,
    float* __restrict__ out_prev_slot_k,
    int* __restrict__ out_prev_slot_doc,
    unsigned char* __restrict__ out_has_prev_slot,
    float* __restrict__ out_pend_k_sum,
    float* __restrict__ out_pend_v_sum,
    float* __restrict__ out_pend_m_sum,
    float* __restrict__ out_pend_q_sum,
    int* __restrict__ out_pend_doc,
    long long* __restrict__ out_pend_end_pos,
    // Backward routing maps + atomic counters + telemetry
    unsigned char* __restrict__ win_tok_b_open, // [B, W, H]
    int* __restrict__ win_tok_closed_sid,       // [B, W, H]
    int* __restrict__ slot_dst_page,            // [max_new_s]
    int* __restrict__ init_pend_dst_page,       // [B, H]
    int* __restrict__ alloc_counters,           // [2]
    float* __restrict__ stat_buf,               // [4*H + 4]
    int B,
    int W,
    int H,
    int s_base,
    int p_base,
    int U_cap,
    int P_lane_cap,
    int page_cap,
    int p_min,
    int p_max,
    int enable_slot_comp,
    int enable_l2_pages,
    int use_adaptive_l2,
    int record_stats,
    int in_train_grad,
    int dtype_code
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh - b * H;
    if (b >= B) return;
    const int lane = threadIdx.x;
    const long long bh_vec = (long long)bh * HEAD_DIM;

    __shared__ float sh_lk[HEAD_DIM];
    __shared__ float sh_psk[HEAD_DIM];
    float ok[RPT], ov[RPT], pk[RPT], pv[RPT];
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        ok[u] = in_open_k_sum[bh_vec + d];
        ov[u] = in_open_v_sum[bh_vec + d];
        pk[u] = in_pend_k_sum[bh_vec + d];
        pv[u] = in_pend_v_sum[bh_vec + d];
        sh_lk[d] = in_last_k[bh_vec + d];
        sh_psk[d] = in_prev_slot_k[bh_vec + d];
    }

    float om = in_open_m[bh];
    float oq = in_open_q_sum[bh];
    long long ost = in_open_start[bh];
    int olen = in_open_len[bh];
    int odoc = in_open_doc[bh];
    bool has_o = (in_has_open[bh] != 0);

    float pm = in_pend_m_sum[bh];
    float pq = in_pend_q_sum[bh];
    int pdoc = in_pend_doc[bh];
    long long pend_end = in_pend_end_pos[bh];

    int ps_doc = in_prev_slot_doc[bh];
    bool has_ps = (in_has_prev_slot[bh] != 0);

    long long lpos = in_lane_pos[b];
    long long dstart = in_doc_start_pos[b];
    int ldoc = in_last_doc[b];
    int lmod = in_last_mod[b];
    bool has_any = (in_has_any[b] != 0);

    int u_cnt = unclosed_cnt[bh];
    int p_cnt = lane_page_cnt[bh];

    bool pend_has_init = (u_cnt > 0);
    int init_p_dst = (u_cnt > 0) ? -3 : -1;

    const float th_cold = thresh_cold_sq[h];
    const float th_hot = thresh_hot_sq[h];

    float acc_k_sq = 0.0f;
    float acc_k_cnt = 0.0f;
    float acc_sl_sq = 0.0f;
    float acc_sl_cnt = 0.0f;
    float acc_nf_cnt = 0.0f;
    float acc_nf_hard = 0.0f;
    float acc_p_nf_cnt = 0.0f;
    float acc_p_nf_hard = 0.0f;

    const long long u_row_base = (long long)bh * U_cap;
    const long long p_row_base = (long long)bh * P_lane_cap;

    for (int t = 0; t < W; ++t) {
        const long long bt = (long long)b * W + t;
        const long long bth = bt * H + h;
        const long long th_vec = bth * HEAD_DIM;
        const float wt = fmaxf(w_eff_win[bth], 1e-6f);
        const int dt = doc_win[bt];
        const int mt = mod_win[bt];

        float kt[RPT], vt[RPT];
        float kn2_part = 0.0f;
        float dk2_part = 0.0f;
        float diff_o_part = 0.0f;
        const float inv_om_det = 1.0f / fmaxf(om, 1e-12f);

        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            const float kv = load_elem(k_win, th_vec + d, dtype_code);
            const float vv = load_elem(v_win, th_vec + d, dtype_code);
            kt[u] = kv;
            vt[u] = vv;
            kn2_part += kv * kv;
            const float dk = kv - sh_lk[d];
            dk2_part += dk * dk;
            const float do_v = kv - ok[u] * inv_om_det;
            diff_o_part += do_v * do_v;
        }
        const float kn2 = warp_sum_32(kn2_part);
        const float dk2 = warp_sum_32(dk2_part);
        const float dist2_o = warp_sum_32(diff_o_part);

        const bool same_doc = has_any && (dt == ldoc);
        const bool same_mod = has_any && (mt == lmod);
        const bool same_seg = same_doc && same_mod;
        const bool is_doc_chg = has_any && (!same_doc);

        if (record_stats && in_train_grad && same_seg) {
            acc_k_sq += dk2;
            acc_k_cnt += 1.0f;
        }

        const bool forced_open = (!enable_slot_comp) || (!same_seg);
        const bool b_open = forced_open || (!has_o) || (dist2_o > th_cold);

        if (record_stats && (!forced_open)) {
            acc_nf_cnt += 1.0f;
            if (b_open) acc_nf_hard += 1.0f;
        }

        int closed_s_loc = -1;
        if (has_o && b_open) {
            const float m_safe = fmaxf(om, 1e-6f);
            const float inv_m = 1.0f / m_safe;
            float k_cl[RPT], v_cl[RPT];
            float kb2_part = 0.0f;
            float dsk_part = 0.0f;
            float dp_part = 0.0f;
            const float inv_pm_det = 1.0f / fmaxf(pm, 1e-12f);

            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                const float kc = ok[u] * inv_m;
                const float vc = ov[u] * inv_m;
                k_cl[u] = kc;
                v_cl[u] = vc;
                kb2_part += kc * kc;
                const float dsk = kc - sh_psk[d];
                dsk_part += dsk * dsk;
                const float dp = kc - pk[u] * inv_pm_det;
                dp_part += dp * dp;
            }
            const float kb2 = warp_sum_32(kb2_part);
            const float dsk2 = warp_sum_32(dsk_part);
            const float dp2 = warp_sum_32(dp_part);
            const float disp_cl = sqrtf(fmaxf(0.0f, oq * inv_m - kb2));

            if (record_stats && in_train_grad && has_ps && (ps_doc == odoc)) {
                acc_sl_sq += dsk2;
                acc_sl_cnt += 1.0f;
            }

            int s_loc = 0;
            if (lane == 0) s_loc = atomicAdd(&alloc_counters[0], 1);
            s_loc = __shfl_sync(0xffffffffu, s_loc, 0);
            closed_s_loc = s_loc;
            const int s_glb = s_base + s_loc;

            const long long s_kv_base = (long long)s_loc * STRIDE_2D;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                new_slot_kv[s_kv_base + d] = k_cl[u];
                new_slot_kv[s_kv_base + HEAD_DIM + d] = v_cl[u];
            }
            if (lane == 0) {
                new_slot_m[s_loc] = om;
                slot_disp_buf[s_glb] = disp_cl;
                slot_start_buf[s_glb] = ost;
                slot_len_buf[s_glb] = olen;
                slot_doc_buf[s_glb] = odoc;
                slot_dst_page[s_loc] = enable_l2_pages ? -3 : -1;
            }

            if (enable_l2_pages) {
                const bool doc_diff_p = (u_cnt > 0) && (pdoc != odoc);
                const bool adapt_open = use_adaptive_l2 && (u_cnt >= p_min) && (pdoc == odoc) && (dp2 > th_hot);
                const bool seal_pre = (u_cnt > 0) && (doc_diff_p || (use_adaptive_l2 ? adapt_open : (u_cnt >= p_max)));

                if (record_stats && use_adaptive_l2 && has_ps && (ps_doc == odoc)) {
                    acc_p_nf_cnt += 1.0f;
                    if (adapt_open || (u_cnt == 0)) acc_p_nf_hard += 1.0f;
                }

                if (seal_pre) {
                    const float inv_m2 = 1.0f / fmaxf(pm, 1e-12f);
                    float km_p[RPT], vm_p[RPT];
                    float km2_part = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) {
                        km_p[u] = pk[u] * inv_m2;
                        vm_p[u] = pv[u] * inv_m2;
                        km2_part += km_p[u] * km_p[u];
                    }
                    const float km2 = warp_sum_32(km2_part);
                    const float disp_p = sqrtf(fmaxf(0.0f, pq * inv_m2 - km2));

                    int p_loc = 0;
                    if (lane == 0) p_loc = atomicAdd(&alloc_counters[1], 1);
                    p_loc = __shfl_sync(0xffffffffu, p_loc, 0);
                    const int p_glb = p_base + p_loc;

                    const long long p_kv_base = (long long)p_loc * STRIDE_2D;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) {
                        const int d = u * 32 + lane;
                        new_page_kv[p_kv_base + d] = km_p[u];
                        new_page_kv[p_kv_base + HEAD_DIM + d] = vm_p[u];
                    }
                    if (lane == 0) {
                        new_page_m[p_loc] = pm;
                        page_disp_buf[p_glb] = disp_p;
                        page_doc_buf[p_glb] = pdoc;
                        page_slot_cnt_buf[p_glb] = u_cnt;
                        page_end_pos_buf[p_glb] = pend_end;
                        const long long m_base = (long long)p_glb * page_cap;
                        for (int ui = 0; ui < page_cap; ++ui) {
                            if (ui < u_cnt) {
                                const int sid_u = unclosed_sids[u_row_base + ui];
                                page_member_sids_buf[m_base + ui] = sid_u;
                                if (sid_u >= s_base) slot_dst_page[sid_u - s_base] = p_loc;
                                unclosed_sids[u_row_base + ui] = -1;
                            } else {
                                page_member_sids_buf[m_base + ui] = -1;
                            }
                        }
                        if (p_cnt < P_lane_cap) {
                            lane_page_ids[p_row_base + p_cnt] = p_glb;
                            p_cnt += 1;
                        }
                        if (pend_has_init) {
                            init_p_dst = p_loc;
                            pend_has_init = false;
                        }
                    }
                    p_cnt = __shfl_sync(0xffffffffu, p_cnt, 0);
                    pend_has_init = false;
                    u_cnt = 0;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) { pk[u] = 0.0f; pv[u] = 0.0f; }
                    pm = 0.0f; pq = 0.0f; pdoc = -1; pend_end = 0;
                }
            }

            if (lane == 0 && u_cnt < U_cap) {
                unclosed_sids[u_row_base + u_cnt] = s_glb;
            }
            if (u_cnt < U_cap) u_cnt += 1;

            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                pk[u] += m_safe * k_cl[u];
                pv[u] += m_safe * v_cl[u];
                sh_psk[d] = k_cl[u];
            }
            pm += m_safe;
            pq += m_safe * kb2;
            pdoc = odoc;
            pend_end = ost + (long long)olen - 1;
            ps_doc = odoc;
            has_ps = true;

            if (enable_l2_pages && (u_cnt >= p_max || (is_doc_chg && u_cnt > 0))) {
                const float inv_m2 = 1.0f / fmaxf(pm, 1e-12f);
                float km_p[RPT], vm_p[RPT];
                float km2_part = 0.0f;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) {
                    km_p[u] = pk[u] * inv_m2;
                    vm_p[u] = pv[u] * inv_m2;
                    km2_part += km_p[u] * km_p[u];
                }
                const float km2 = warp_sum_32(km2_part);
                const float disp_p = sqrtf(fmaxf(0.0f, pq * inv_m2 - km2));

                int p_loc = 0;
                if (lane == 0) p_loc = atomicAdd(&alloc_counters[1], 1);
                p_loc = __shfl_sync(0xffffffffu, p_loc, 0);
                const int p_glb = p_base + p_loc;

                const long long p_kv_base = (long long)p_loc * STRIDE_2D;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) {
                    const int d = u * 32 + lane;
                    new_page_kv[p_kv_base + d] = km_p[u];
                    new_page_kv[p_kv_base + HEAD_DIM + d] = vm_p[u];
                }
                if (lane == 0) {
                    new_page_m[p_loc] = pm;
                    page_disp_buf[p_glb] = disp_p;
                    page_doc_buf[p_glb] = pdoc;
                    page_slot_cnt_buf[p_glb] = u_cnt;
                    page_end_pos_buf[p_glb] = pend_end;
                    const long long m_base = (long long)p_glb * page_cap;
                    for (int ui = 0; ui < page_cap; ++ui) {
                        if (ui < u_cnt) {
                            const int sid_u = unclosed_sids[u_row_base + ui];
                            page_member_sids_buf[m_base + ui] = sid_u;
                            if (sid_u >= s_base) slot_dst_page[sid_u - s_base] = p_loc;
                            unclosed_sids[u_row_base + ui] = -1;
                        } else {
                            page_member_sids_buf[m_base + ui] = -1;
                        }
                    }
                    if (p_cnt < P_lane_cap) {
                        lane_page_ids[p_row_base + p_cnt] = p_glb;
                        p_cnt += 1;
                    }
                    if (pend_has_init) {
                        init_p_dst = p_loc;
                        pend_has_init = false;
                    }
                }
                p_cnt = __shfl_sync(0xffffffffu, p_cnt, 0);
                pend_has_init = false;
                u_cnt = 0;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) { pk[u] = 0.0f; pv[u] = 0.0f; }
                pm = 0.0f; pq = 0.0f; pdoc = -1; pend_end = 0;
            }
        }

        // Update open tail slot with token t
        if ((!has_o) || b_open) {
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                ok[u] = wt * kt[u];
                ov[u] = wt * vt[u];
            }
            om = wt;
            oq = wt * kn2;
            ost = lpos;
            olen = 1;
            odoc = dt;
            has_o = true;
        } else {
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                ok[u] += wt * kt[u];
                ov[u] += wt * vt[u];
            }
            om += wt;
            oq += wt * kn2;
            olen += 1;
        }

        if (!same_doc) dstart = lpos;
        lpos += 1;
        ldoc = dt;
        lmod = mt;
        has_any = true;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) sh_lk[u * 32 + lane] = kt[u];

        // Emit per-(b,t,h) causal open-tail snapshot + exact L1/L2 prefix counts!
        const float om_c = fmaxf(om, 1e-6f);
        const float inv_om_c = 1.0f / om_c;
        float ok2_p = 0.0f;
        const long long bth_2d = bth * STRIDE_2D;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            const float okm = ok[u] * inv_om_c;
            const float ovm = ov[u] * inv_om_c;
            store_elem(win_open_kv, bth_2d + d, okm, dtype_code);
            store_elem(win_open_kv, bth_2d + HEAD_DIM + d, ovm, dtype_code);
            ok2_p += okm * okm;
        }
        const float ok2_sum = warp_sum_32(ok2_p);
        if (lane == 0) {
            win_open_m[bth] = om;
            win_open_disp[bth] = sqrtf(fmaxf(0.0f, oq * inv_om_c - ok2_sum));
            win_open_start[bth] = ost;
            win_open_len[bth] = olen;
            win_page_cnt[bth] = p_cnt;
            win_unclosed_cnt[bth] = u_cnt;
            win_tok_b_open[bth] = b_open ? 1 : 0;
            win_tok_closed_sid[bth] = closed_s_loc;
            if (h == 0) {
                win_doc_id[bt] = dt;
                win_doc_start[bt] = dstart;
            }
        }
    }

    if (lane == 0) {
        init_pend_dst_page[bh] = init_p_dst;
    }

    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        out_open_k_sum[bh_vec + d] = ok[u];
        out_open_v_sum[bh_vec + d] = ov[u];
        out_pend_k_sum[bh_vec + d] = pk[u];
        out_pend_v_sum[bh_vec + d] = pv[u];
        out_last_k[bh_vec + d] = sh_lk[d];
        out_prev_slot_k[bh_vec + d] = sh_psk[d];
    }
    if (lane == 0) {
        out_open_m[bh] = om;
        out_open_q_sum[bh] = oq;
        out_open_start[bh] = ost;
        out_open_len[bh] = olen;
        out_open_doc[bh] = odoc;
        out_has_open[bh] = has_o ? 1 : 0;

        out_pend_m_sum[bh] = pm;
        out_pend_q_sum[bh] = pq;
        out_pend_doc[bh] = pdoc;
        out_pend_end_pos[bh] = pend_end;

        out_prev_slot_doc[bh] = ps_doc;
        out_has_prev_slot[bh] = has_ps ? 1 : 0;

        unclosed_cnt[bh] = u_cnt;
        lane_page_cnt[bh] = p_cnt;

        if (h == 0) {
            out_lane_pos[b] = lpos;
            out_doc_start_pos[b] = dstart;
            out_last_doc[b] = ldoc;
            out_last_mod[b] = lmod;
            out_has_any[b] = has_any ? 1 : 0;
        }

        if (record_stats) {
            if (in_train_grad) {
                if (acc_k_sq != 0.0f) atomicAdd(&stat_buf[h], acc_k_sq);
                if (h == 0 && acc_k_cnt != 0.0f) atomicAdd(&stat_buf[4 * H + 0], acc_k_cnt);
                if (acc_sl_sq != 0.0f) atomicAdd(&stat_buf[H + h], acc_sl_sq);
                if (acc_sl_cnt != 0.0f) atomicAdd(&stat_buf[2 * H + h], acc_sl_cnt);
            }
            if (acc_nf_hard != 0.0f) atomicAdd(&stat_buf[3 * H + h], acc_nf_hard);
            if (h == 0 && acc_nf_cnt != 0.0f) atomicAdd(&stat_buf[4 * H + 1], acc_nf_cnt);
            if (acc_p_nf_cnt != 0.0f) atomicAdd(&stat_buf[4 * H + 2], acc_p_nf_cnt);
            if (acc_p_nf_hard != 0.0f) atomicAdd(&stat_buf[4 * H + 3], acc_p_nf_hard);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2c: Fused Window-Batch Ingest Backward (1 warp per (b, h), reverse O(W) sweep, ZERO atomics!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void stream_pyr_ingest_window_bwd_kernel(
    const void* __restrict__ k_win,
    const void* __restrict__ v_win,
    const float* __restrict__ w_eff_win,
    const unsigned char* __restrict__ win_tok_b_open,
    const int* __restrict__ win_tok_closed_sid,
    const int* __restrict__ slot_dst_page,
    const int* __restrict__ init_pend_dst_page,
    const float* __restrict__ new_slot_kv,
    const float* __restrict__ new_slot_m,
    const float* __restrict__ new_page_kv,
    const float* __restrict__ new_page_m,
    const void* __restrict__ win_open_kv,
    const float* __restrict__ win_open_m,
    const float* __restrict__ d_new_slot_kv,
    const float* __restrict__ d_new_slot_m,
    const float* __restrict__ d_new_page_kv,
    const float* __restrict__ d_new_page_m,
    const float* __restrict__ d_win_open_kv,
    const float* __restrict__ d_win_open_m,
    const float* __restrict__ d_final_open_k,
    const float* __restrict__ d_final_open_v,
    const float* __restrict__ d_final_open_m,
    const float* __restrict__ d_final_pend_k,
    const float* __restrict__ d_final_pend_v,
    const float* __restrict__ d_final_pend_m,
    void* __restrict__ dk_win,
    void* __restrict__ dv_win,
    float* __restrict__ dw_eff_win,
    float* __restrict__ d_init_open_k,
    float* __restrict__ d_init_open_v,
    float* __restrict__ d_init_open_m,
    float* __restrict__ d_init_pend_k,
    float* __restrict__ d_init_pend_v,
    float* __restrict__ d_init_pend_m,
    int B,
    int W,
    int H,
    int has_dslot,
    int has_dpage,
    int has_dwopen,
    int has_dopen,
    int has_dpend,
    int dtype_code
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh - b * H;
    if (b >= B) return;
    const int lane = threadIdx.x;
    const long long bh_vec = (long long)bh * HEAD_DIM;

    float gK[RPT], gV[RPT];
    float gM = 0.0f;
    if (has_dopen) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            gK[u] = d_final_open_k[bh_vec + d];
            gV[u] = d_final_open_v[bh_vec + d];
        }
        gM = d_final_open_m[bh];
    } else {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) { gK[u] = 0.0f; gV[u] = 0.0f; }
    }

    for (int t = W - 1; t >= 0; --t) {
        const long long bth = ((long long)b * W + t) * H + h;
        if (has_dwopen) {
            float tK[RPT], tV[RPT];
            float tM = 0.0f;
            mean_grad_to_sum_grad_any(win_open_kv, win_open_m, d_win_open_kv, d_win_open_m, bth, lane, dtype_code, tK, tV, tM);
            #pragma unroll
            for (int u = 0; u < RPT; ++u) { gK[u] += tK[u]; gV[u] += tV[u]; }
            gM += tM;
        }

        const long long th_vec = bth * HEAD_DIM;
        const float wt = fmaxf(w_eff_win[bth], 1e-6f);
        float dw_part = 0.0f;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            const float kv = load_elem(k_win, th_vec + d, dtype_code);
            const float vv = load_elem(v_win, th_vec + d, dtype_code);
            store_elem(dk_win, th_vec + d, wt * gK[u], dtype_code);
            store_elem(dv_win, th_vec + d, wt * gV[u], dtype_code);
            dw_part += gK[u] * kv + gV[u] * vv;
        }
        const float dw_tot = warp_sum_32(dw_part) + gM;
        if (lane == 0) dw_eff_win[bth] = dw_tot;

        if (win_tok_b_open[bth] != 0) {
            const int s_loc = win_tok_closed_sid[bth];
            #pragma unroll
            for (int u = 0; u < RPT; ++u) { gK[u] = 0.0f; gV[u] = 0.0f; }
            gM = 0.0f;
            if (s_loc >= 0) {
                if (has_dslot) {
                    float tK[RPT], tV[RPT];
                    float tM = 0.0f;
                    mean_grad_to_sum_grad(new_slot_kv, new_slot_m, d_new_slot_kv, d_new_slot_m, (long long)s_loc, lane, tK, tV, tM);
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) { gK[u] += tK[u]; gV[u] += tV[u]; }
                    gM += tM;
                }
                const int p_loc = slot_dst_page[s_loc];
                if (p_loc >= 0 && has_dpage) {
                    float tK[RPT], tV[RPT];
                    float tM = 0.0f;
                    mean_grad_to_sum_grad(new_page_kv, new_page_m, d_new_page_kv, d_new_page_m, (long long)p_loc, lane, tK, tV, tM);
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) { gK[u] += tK[u]; gV[u] += tV[u]; }
                    gM += tM;
                } else if (p_loc == -3 && has_dpend) {
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) {
                        const int d = u * 32 + lane;
                        gK[u] += d_final_pend_k[bh_vec + d];
                        gV[u] += d_final_pend_v[bh_vec + d];
                    }
                    gM += d_final_pend_m[bh];
                }
            }
        }
    }

    // Remaining (gK, gV, gM) is exact d_init_open[bh]
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        d_init_open_k[bh_vec + d] = gK[u];
        d_init_open_v[bh_vec + d] = gV[u];
    }
    if (lane == 0) d_init_open_m[bh] = gM;

    // d_init_pend[bh]
    const int p_loc_p = init_pend_dst_page[bh];
    float gKp[RPT], gVp[RPT];
    float gMp = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) { gKp[u] = 0.0f; gVp[u] = 0.0f; }
    if (p_loc_p >= 0 && has_dpage) {
        float tK[RPT], tV[RPT];
        float tM = 0.0f;
        mean_grad_to_sum_grad(new_page_kv, new_page_m, d_new_page_kv, d_new_page_m, (long long)p_loc_p, lane, tK, tV, tM);
        #pragma unroll
        for (int u = 0; u < RPT; ++u) { gKp[u] += tK[u]; gVp[u] += tV[u]; }
        gMp += tM;
    } else if (p_loc_p == -3 && has_dpend) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            gKp[u] += d_final_pend_k[bh_vec + d];
            gVp[u] += d_final_pend_v[bh_vec + d];
        }
        gMp += d_final_pend_m[bh];
    }
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        d_init_pend_k[bh_vec + d] = gKp[u];
        d_init_pend_v[bh_vec + d] = gVp[u];
    }
    if (lane == 0) d_init_pend_m[bh] = gMp;
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused Ragged Ingest Backward (Tokens) — 1 warp per (t, h), ZERO atomics!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void stream_pyr_ingest_bwd_tok_kernel(
    const void* __restrict__ k_flat,
    const void* __restrict__ v_flat,
    const float* __restrict__ w_eff_flat,
    const int* __restrict__ tok_slot_id,
    const int* __restrict__ tok_lane,
    const int* __restrict__ slot_dst_page,
    const float* __restrict__ new_slot_kv,
    const float* __restrict__ new_slot_m,
    const float* __restrict__ new_page_kv,
    const float* __restrict__ new_page_m,
    const float* __restrict__ d_new_slot_kv,
    const float* __restrict__ d_new_slot_m,
    const float* __restrict__ d_new_page_kv,
    const float* __restrict__ d_new_page_m,
    const float* __restrict__ d_final_open_k,
    const float* __restrict__ d_final_open_v,
    const float* __restrict__ d_final_open_m,
    const float* __restrict__ d_final_pend_k,
    const float* __restrict__ d_final_pend_v,
    const float* __restrict__ d_final_pend_m,
    void* __restrict__ dk_flat,
    void* __restrict__ dv_flat,
    float* __restrict__ dw_eff_flat,
    int S_tot,
    int H,
    int has_dslot,
    int has_dpage,
    int has_dopen,
    int has_dpend,
    int dtype_code
) {
    const int gid = blockIdx.x;
    if (gid >= S_tot * H) return;
    const int lane = threadIdx.x;
    const int t = gid / H;
    const int h = gid - t * H;
    const int b = tok_lane[t];
    const int bh = b * H + h;
    const long long bh_vec = (long long)bh * HEAD_DIM;

    const int s_loc = tok_slot_id[gid];
    const int p_loc = (s_loc >= 0) ? slot_dst_page[s_loc] : -1;

    float gK[RPT], gV[RPT];
    float gM = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) { gK[u] = 0.0f; gV[u] = 0.0f; }

    // Path 1 (L1 closed slot or final open tail)
    if (s_loc >= 0 && has_dslot) {
        float gK1[RPT], gV1[RPT];
        float gM1 = 0.0f;
        mean_grad_to_sum_grad(new_slot_kv, new_slot_m, d_new_slot_kv, d_new_slot_m, s_loc, lane, gK1, gV1, gM1);
        #pragma unroll
        for (int u = 0; u < RPT; ++u) { gK[u] += gK1[u]; gV[u] += gV1[u]; }
        gM += gM1;
    } else if (s_loc == -2 && has_dopen) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            gK[u] += d_final_open_k[bh_vec + d];
            gV[u] += d_final_open_v[bh_vec + d];
        }
        gM += d_final_open_m[bh];
    }

    // Path 2 (L2 sealed page or final pending page)
    if (p_loc >= 0 && has_dpage) {
        float gK2[RPT], gV2[RPT];
        float gM2 = 0.0f;
        mean_grad_to_sum_grad(new_page_kv, new_page_m, d_new_page_kv, d_new_page_m, p_loc, lane, gK2, gV2, gM2);
        #pragma unroll
        for (int u = 0; u < RPT; ++u) { gK[u] += gK2[u]; gV[u] += gV2[u]; }
        gM += gM2;
    } else if (p_loc == -3 && has_dpend) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            gK[u] += d_final_pend_k[bh_vec + d];
            gV[u] += d_final_pend_v[bh_vec + d];
        }
        gM += d_final_pend_m[bh];
    }

    const long long th_vec = (long long)gid * HEAD_DIM;
    const float wt = fmaxf(w_eff_flat[gid], 1e-6f);
    float dw_part = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        const float kv = load_elem(k_flat, th_vec + d, dtype_code);
        const float vv = load_elem(v_flat, th_vec + d, dtype_code);
        store_elem(dk_flat, th_vec + d, wt * gK[u], dtype_code);
        store_elem(dv_flat, th_vec + d, wt * gV[u], dtype_code);
        dw_part += gK[u] * kv + gV[u] * vv;
    }
    const float dw_tot = warp_sum_32(dw_part) + gM;
    if (lane == 0) {
        dw_eff_flat[gid] = dw_tot;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Fused Ragged Ingest Backward (Init Open & Pend States) — ZERO atomics!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void stream_pyr_ingest_bwd_state_kernel(
    const int* __restrict__ init_open_dst_slot,
    const int* __restrict__ init_pend_dst_page,
    const int* __restrict__ slot_dst_page,
    const float* __restrict__ new_slot_kv,
    const float* __restrict__ new_slot_m,
    const float* __restrict__ new_page_kv,
    const float* __restrict__ new_page_m,
    const float* __restrict__ d_new_slot_kv,
    const float* __restrict__ d_new_slot_m,
    const float* __restrict__ d_new_page_kv,
    const float* __restrict__ d_new_page_m,
    const float* __restrict__ d_final_open_k,
    const float* __restrict__ d_final_open_v,
    const float* __restrict__ d_final_open_m,
    const float* __restrict__ d_final_pend_k,
    const float* __restrict__ d_final_pend_v,
    const float* __restrict__ d_final_pend_m,
    float* __restrict__ d_init_open_k,
    float* __restrict__ d_init_open_v,
    float* __restrict__ d_init_open_m,
    float* __restrict__ d_init_pend_k,
    float* __restrict__ d_init_pend_v,
    float* __restrict__ d_init_pend_m,
    int BH,
    int has_dslot,
    int has_dpage,
    int has_dopen,
    int has_dpend
) {
    const int bh = blockIdx.x;
    if (bh >= BH) return;
    const int lane = threadIdx.x;
    const long long bh_vec = (long long)bh * HEAD_DIM;

    // 1. d_init_open
    const int s_loc = init_open_dst_slot[bh];
    const int p_loc_o = (s_loc >= 0) ? slot_dst_page[s_loc] : -1;
    float gKo[RPT], gVo[RPT];
    float gMo = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) { gKo[u] = 0.0f; gVo[u] = 0.0f; }

    if (s_loc >= 0 && has_dslot) {
        float tK[RPT], tV[RPT]; float tM = 0.0f;
        mean_grad_to_sum_grad(new_slot_kv, new_slot_m, d_new_slot_kv, d_new_slot_m, s_loc, lane, tK, tV, tM);
        #pragma unroll
        for (int u = 0; u < RPT; ++u) { gKo[u] += tK[u]; gVo[u] += tV[u]; }
        gMo += tM;
    } else if (s_loc == -2 && has_dopen) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            gKo[u] += d_final_open_k[bh_vec + d];
            gVo[u] += d_final_open_v[bh_vec + d];
        }
        gMo += d_final_open_m[bh];
    }
    if (p_loc_o >= 0 && has_dpage) {
        float tK[RPT], tV[RPT]; float tM = 0.0f;
        mean_grad_to_sum_grad(new_page_kv, new_page_m, d_new_page_kv, d_new_page_m, p_loc_o, lane, tK, tV, tM);
        #pragma unroll
        for (int u = 0; u < RPT; ++u) { gKo[u] += tK[u]; gVo[u] += tV[u]; }
        gMo += tM;
    } else if (p_loc_o == -3 && has_dpend) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            gKo[u] += d_final_pend_k[bh_vec + d];
            gVo[u] += d_final_pend_v[bh_vec + d];
        }
        gMo += d_final_pend_m[bh];
    }
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        d_init_open_k[bh_vec + d] = gKo[u];
        d_init_open_v[bh_vec + d] = gVo[u];
    }
    if (lane == 0) d_init_open_m[bh] = gMo;

    // 2. d_init_pend
    const int p_loc_p = init_pend_dst_page[bh];
    float gKp[RPT], gVp[RPT];
    float gMp = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) { gKp[u] = 0.0f; gVp[u] = 0.0f; }

    if (p_loc_p >= 0 && has_dpage) {
        float tK[RPT], tV[RPT]; float tM = 0.0f;
        mean_grad_to_sum_grad(new_page_kv, new_page_m, d_new_page_kv, d_new_page_m, p_loc_p, lane, tK, tV, tM);
        #pragma unroll
        for (int u = 0; u < RPT; ++u) { gKp[u] += tK[u]; gVp[u] += tV[u]; }
        gMp += tM;
    } else if (p_loc_p == -3 && has_dpend) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            gKp[u] += d_final_pend_k[bh_vec + d];
            gVp[u] += d_final_pend_v[bh_vec + d];
        }
        gMp += d_final_pend_m[bh];
    }
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        d_init_pend_k[bh_vec + d] = gKp[u];
        d_init_pend_v[bh_vec + d] = gVp[u];
    }
    if (lane == 0) d_init_pend_m[bh] = gMp;
}

// ---------------------------------------------------------------------------
// Kernel 5: Fused Coarse Attend Forward (Frontier OR Causal At-Pos; 0 B spill!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void stream_pyr_coarse_fwd_kernel(
    const void* __restrict__ q_in,              // [N_q, H, dh]
    const long long* __restrict__ lanes,        // [N_q]
    const long long* __restrict__ q_cur_pos,    // [N_q]
    const long long* __restrict__ q_n_vis,      // [N_q]
    const int* __restrict__ q_doc,              // [N_q]
    const unsigned char* __restrict__ q_has_tok,// [N_q]
    const int* __restrict__ q_local_t,          // [N_q] (used iff use_qpos != 0)
    const float* __restrict__ sink_sigma,       // [H]
    const float* __restrict__ ssmax_gamma,      // [H]
    const float* __restrict__ beta0,            // [H]
    const float* __restrict__ beta1,            // [H]
    const float* __restrict__ tau_bw,           // [H]
    const unsigned char* __restrict__ has_open, // [B, H] (frontier mode)
    const void* __restrict__ open_k_sum,        // [B, H, dh] fp32 (frontier) OR q_open_kv/win_open_kv (qpos)
    const float* __restrict__ open_v_sum,       // [B, H, dh] (frontier)
    const float* __restrict__ open_m,           // [B, H] (frontier) OR q_open_m/win_open_m (qpos)
    const float* __restrict__ open_q_sum,       // [B, H] (frontier) OR q_open_disp/win_open_disp (qpos)
    const long long* __restrict__ open_start,   // [B, H] (frontier) OR q_open_start/win_open_start (qpos)
    const int* __restrict__ open_len,           // [B, H] (frontier) OR q_open_len/win_open_len (qpos)
    const int* __restrict__ open_doc,           // [B, H] (frontier)
    const int* __restrict__ unclosed_sids,
    const int* __restrict__ unclosed_cnt,
    const int* __restrict__ lane_page_ids,
    const int* __restrict__ lane_page_cnt,
    const int* __restrict__ win_page_cnt,       // [B, W, H] (qpos)
    const int* __restrict__ win_unclosed_cnt,   // [B, W, H] (qpos)
    const float* __restrict__ hist_slot_kv,
    const float* __restrict__ hist_slot_m,
    const float* __restrict__ win_slot_kv,
    const float* __restrict__ win_slot_m,
    const float* __restrict__ slot_disp,
    const long long* __restrict__ slot_start,
    const int* __restrict__ slot_len,
    const int* __restrict__ slot_doc,
    const float* __restrict__ hist_page_kv,
    const float* __restrict__ hist_page_m,
    const float* __restrict__ win_page_kv,
    const float* __restrict__ win_page_m,
    const float* __restrict__ page_disp,
    const int* __restrict__ page_doc,
    const int* __restrict__ page_slot_cnt,
    const int* __restrict__ page_member_sids,
    // Outputs
    float* __restrict__ o_out,                  // [N_q, H, dh] fp32
    float* __restrict__ lse_out,                // [N_q, H]
    unsigned char* __restrict__ want_fetch_out, // [N_q, H]
    float* __restrict__ voi_out,                // [N_q, H]
    float* __restrict__ bw_slots_out,           // [N_q, H]
    int* __restrict__ top_p_out,                // [N_q, H, 4]
    long long* __restrict__ top_starts_out,     // [N_q, H, 4]
    int* __restrict__ top_lens_out,             // [N_q, H, 4]
    float* __restrict__ top_alpha_out,          // [N_q, H, 4]
    int* __restrict__ top_sids_out,             // [N_q, H, 4]
    int N_q,
    int H,
    int W_win,
    int n_hs,
    int n_hp,
    int U_cap,
    int P_lane_cap,
    int page_cap,
    int enable_l2_gate,
    int enable_raw_exp,
    int raw_local_win,
    int raw_hist_cap_est,
    int use_qpos,
    int open_dtype_code,
    float w_l0,
    int dtype_code
) {
    const int gid = blockIdx.x;
    if (gid >= N_q * H) return;
    const int lane = threadIdx.x;
    const int iq = gid / H;
    const int h = gid - iq * H;
    const int b = (int)lanes[iq];
    const int bh = b * H + h;
    const long long gid_vec = (long long)gid * HEAD_DIM;
    const long long gid4 = (long long)gid * 4;

    const bool has_tok = (q_has_tok[iq] != 0);
    const float sink_h = sink_sigma[h];
    if (!has_tok) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) o_out[gid_vec + u * 32 + lane] = 0.0f;
        if (lane == 0) {
            lse_out[gid] = sink_h;
            want_fetch_out[gid] = 0;
            voi_out[gid] = -20.0f;
            bw_slots_out[gid] = 0.0f;
            for (int r = 0; r < 4; ++r) {
                top_p_out[gid4 + r] = -1;
                top_starts_out[gid4 + r] = -1;
                top_lens_out[gid4 + r] = 0;
                top_alpha_out[gid4 + r] = 0.0f;
                top_sids_out[gid4 + r] = -1;
            }
        }
        return;
    }

    const int cur_doc = q_doc[iq];
    const long long cur_pos = q_cur_pos[iq];
    const long long n_vis = q_n_vis[iq];
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    const float scale_ss = (1.0f + ssmax_gamma[h] * logf((float)n_vis)) * inv_sqrt_d;

    float qv[RPT];
    float qn2_part = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const float qval = load_elem(q_in, gid_vec + u * 32 + lane, dtype_code);
        qv[u] = qval;
        qn2_part += qval * qval;
    }
    const float q_norm_sc = sqrtf(warp_sum_32(qn2_part)) * inv_sqrt_d;

    const long long p_row_base = (long long)bh * P_lane_cap;
    const long long u_row_base = (long long)bh * U_cap;
    int p_cnt, u_cnt;
    const int* u_sids_ptr;
    long long bth_q = 0;
    if (use_qpos) {
        const int lt = q_local_t[iq];
        bth_q = ((long long)b * W_win + lt) * H + h;
        p_cnt = win_page_cnt[bth_q];
        u_cnt = win_unclosed_cnt[bth_q];
        const int final_p_cnt = lane_page_cnt[bh];
        const int next_pid = (p_cnt < final_p_cnt) ? lane_page_ids[p_row_base + p_cnt] : -1;
        u_sids_ptr = (next_pid >= 0)
            ? (page_member_sids + (long long)next_pid * page_cap)
            : (unclosed_sids + u_row_base);
    } else {
        p_cnt = lane_page_cnt[bh];
        u_cnt = unclosed_cnt[bh];
        u_sids_ptr = unclosed_sids + u_row_base;
    }

    float ok[RPT], ov[RPT];
    float om_val = 1e-6f;
    float o_disp = 0.0f;
    long long o_st = 0;
    int o_ln = 0;
    bool o_ok = false;

    if (use_qpos) {
        const long long o_idx = (use_qpos == 2) ? bth_q : (long long)gid;
        o_ln = open_len[o_idx];
        o_ok = (o_ln > 0);
        if (o_ok) {
            om_val = fmaxf(open_m[o_idx], 1e-6f);
            o_disp = open_q_sum[o_idx];
            o_st = open_start[o_idx];
            const long long o_2d = o_idx * STRIDE_2D;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                ok[u] = load_elem(open_k_sum, o_2d + d, open_dtype_code);
                ov[u] = load_elem(open_k_sum, o_2d + HEAD_DIM + d, open_dtype_code);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < RPT; ++u) { ok[u] = 0.0f; ov[u] = 0.0f; }
        }
    } else {
        o_ok = (has_open[bh] != 0) && (open_doc[bh] == cur_doc);
        if (o_ok) {
            const long long bh_vec = (long long)bh * HEAD_DIM;
            const float* ok_f32 = reinterpret_cast<const float*>(open_k_sum);
            om_val = fmaxf(open_m[bh], 1e-6f);
            const float inv_om = 1.0f / om_val;
            float kb2_p = 0.0f;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                ok[u] = ok_f32[bh_vec + d] * inv_om;
                ov[u] = open_v_sum[bh_vec + d] * inv_om;
                kb2_p += ok[u] * ok[u];
            }
            const float kb2 = warp_sum_32(kb2_p);
            o_disp = sqrtf(fmaxf(0.0f, open_q_sum[bh] * inv_om - kb2));
            o_st = open_start[bh];
            o_ln = open_len[bh];
        } else {
            #pragma unroll
            for (int u = 0; u < RPT; ++u) { ok[u] = 0.0f; ov[u] = 0.0f; }
        }
    }

    int tp0 = -1, tp1 = -1, tp2 = -1, tp3 = -1;
    int do_fetch = 1;
    float voi_val = -20.0f;
    float bw_val = 0.0f;

    float m_acc = sink_h;
    float d_acc = 1.0f;
    float o_acc[RPT];
    #pragma unroll
    for (int u = 0; u < RPT; ++u) o_acc[u] = 0.0f;

    if (enable_l2_gate) {
        float tg0 = -1e30f, tg1 = -1e30f, tg2 = -1e30f, tg3 = -1e30f;
        float tn0 = -1e30f, tn1 = -1e30f, tn2 = -1e30f, tn3 = -1e30f;
        float max_u_ndl = -1e30f;

        // 1. Closed L2 pages
        for (int pi = 0; pi < p_cnt; ++pi) {
            const int pid = lane_page_ids[p_row_base + pi];
            if (pid < 0 || page_doc[pid] != cur_doc) continue;
            const float* kv_p = two_tier_ptr_f32(hist_page_kv, win_page_kv, pid, n_hp, STRIDE_2D);
            const float pm = fmaxf(two_tier_scalar_f32(hist_page_m, win_page_m, pid, n_hp), 1e-12f);
            float dot_p = 0.0f;
            float vp[RPT];
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                dot_p += qv[u] * kv_p[d];
                vp[u] = kv_p[HEAD_DIM + d];
            }
            const float dot = warp_sum_32(dot_p);
            const float log_pm = logf(pm);
            const float lgt = scale_ss * dot + log_pm;

            const float m_new = fmaxf(m_acc, lgt);
            const float e_old = expf(m_acc - m_new);
            const float e_cur = expf(lgt - m_new);
            d_acc = d_acc * e_old + e_cur;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) o_acc[u] = o_acc[u] * e_old + e_cur * vp[u];
            m_acc = m_new;

            const int scnt = max(1, page_slot_cnt[pid]);
            const float log_sc = logf((float)scnt);
            const float gm = dot + q_norm_sc * page_disp[pid] * sqrtf(fmaxf(0.0f, 2.0f * log_sc));
            const float ndl = (log_pm - log_sc) + scale_ss * gm;
            insert_top4_page(gm, pid, ndl, tg0, tg1, tg2, tg3, tp0, tp1, tp2, tp3, tn0, tn1, tn2, tn3);
        }

        // 2. Unclosed L1 slots
        for (int ui = 0; ui < u_cnt; ++ui) {
            const int sid = u_sids_ptr[ui];
            if (sid < 0 || slot_doc[sid] != cur_doc) continue;
            const float* kv_s = two_tier_ptr_f32(hist_slot_kv, win_slot_kv, sid, n_hs, STRIDE_2D);
            const float sm = fmaxf(two_tier_scalar_f32(hist_slot_m, win_slot_m, sid, n_hs), 1e-12f);
            float dot_p = 0.0f;
            float vs[RPT];
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                dot_p += qv[u] * kv_s[d];
                vs[u] = kv_s[HEAD_DIM + d];
            }
            const float dot = warp_sum_32(dot_p);
            const float log_sm = logf(sm);
            const float lgt = scale_ss * dot + log_sm;

            const float m_new = fmaxf(m_acc, lgt);
            const float e_old = expf(m_acc - m_new);
            const float e_cur = expf(lgt - m_new);
            d_acc = d_acc * e_old + e_cur;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) o_acc[u] = o_acc[u] * e_old + e_cur * vs[u];
            m_acc = m_new;

            const int sl = slot_len[sid];
            if (sl >= 2) {
                const float log_sl = logf((float)sl);
                const float gm_s = dot + q_norm_sc * slot_disp[sid] * sqrtf(fmaxf(0.0f, 2.0f * log_sl));
                const float ndl_s = (log_sm - log_sl) + scale_ss * gm_s;
                max_u_ndl = fmaxf(max_u_ndl, ndl_s);
            }
        }

        // 3. Open tail slot
        if (o_ok) {
            float dot_p = 0.0f;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) dot_p += qv[u] * ok[u];
            const float dot = warp_sum_32(dot_p);
            const float lgt = scale_ss * dot + logf(om_val);
            const float m_new = fmaxf(m_acc, lgt);
            const float e_old = expf(m_acc - m_new);
            const float e_cur = expf(lgt - m_new);
            d_acc = d_acc * e_old + e_cur;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) o_acc[u] = o_acc[u] * e_old + e_cur * ov[u];
            m_acc = m_new;
        }

        const float lse_hot = m_acc + logf(d_acc);

        // Compute exact VOI = logsumexp(top_ndl, max_u_ndl) - lse_hot
        float m_nd = fmaxf(fmaxf(fmaxf(tn0, tn1), fmaxf(tn2, tn3)), max_u_ndl);
        if (m_nd > -1e20f) {
            float s_nd = 0.0f;
            if (tn0 > -1e20f) s_nd += expf(tn0 - m_nd);
            if (tn1 > -1e20f) s_nd += expf(tn1 - m_nd);
            if (tn2 > -1e20f) s_nd += expf(tn2 - m_nd);
            if (tn3 > -1e20f) s_nd += expf(tn3 - m_nd);
            if (max_u_ndl > -1e20f) s_nd += expf(max_u_ndl - m_nd);
            voi_val = (m_nd + logf(s_nd)) - lse_hot;
        } else {
            voi_val = -20.0f;
        }
        do_fetch = (voi_val > tau_bw[h]) ? 1 : 0;

        float l1_bw = 0.0f;
        if (tp0 >= 0) l1_bw += (float)page_slot_cnt[tp0];
        if (tp1 >= 0) l1_bw += (float)page_slot_cnt[tp1];
        if (tp2 >= 0) l1_bw += (float)page_slot_cnt[tp2];
        if (tp3 >= 0) l1_bw += (float)page_slot_cnt[tp3];
        if (enable_raw_exp) {
            long long he = cur_pos - (long long)raw_local_win;
            if (he < 0) he = 0;
            if (he > (long long)raw_hist_cap_est) he = (long long)raw_hist_cap_est;
            bw_val = l1_bw + w_l0 * (float)he;
        } else {
            bw_val = l1_bw;
        }

        if (!do_fetch) {
            const float inv_d = 1.0f / d_acc;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) o_out[gid_vec + u * 32 + lane] = o_acc[u] * inv_d;
            if (lane == 0) {
                lse_out[gid] = lse_hot;
                want_fetch_out[gid] = 0;
                voi_out[gid] = voi_val;
                bw_slots_out[gid] = bw_val;
                top_p_out[gid4 + 0] = tp0; top_p_out[gid4 + 1] = tp1;
                top_p_out[gid4 + 2] = tp2; top_p_out[gid4 + 3] = tp3;
                for (int r = 0; r < 4; ++r) {
                    top_starts_out[gid4 + r] = -1;
                    top_lens_out[gid4 + r] = 0;
                    top_alpha_out[gid4 + r] = 0.0f;
                    top_sids_out[gid4 + r] = -1;
                }
            }
            return;
        }

        // Reset accumulators for exact single-softmax two-hop expansion!
        m_acc = sink_h;
        d_acc = 1.0f;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) o_acc[u] = 0.0f;
    }

    // Full / Two-hop single-softmax pass
    for (int pi = 0; pi < p_cnt; ++pi) {
        const int pid = lane_page_ids[p_row_base + pi];
        if (pid < 0 || page_doc[pid] != cur_doc) continue;
        const bool is_exp = (!enable_l2_gate) || (pid == tp0 || pid == tp1 || pid == tp2 || pid == tp3);
        if (is_exp) {
            const int scnt = page_slot_cnt[pid];
            const long long m_base = (long long)pid * page_cap;
            for (int si = 0; si < scnt; ++si) {
                const int sid = page_member_sids[m_base + si];
                if (sid < 0) continue;
                const float* kv_s = two_tier_ptr_f32(hist_slot_kv, win_slot_kv, sid, n_hs, STRIDE_2D);
                const float sm = fmaxf(two_tier_scalar_f32(hist_slot_m, win_slot_m, sid, n_hs), 1e-12f);
                float dot_p = 0.0f;
                float vs[RPT];
                #pragma unroll
                for (int u = 0; u < RPT; ++u) {
                    const int d = u * 32 + lane;
                    dot_p += qv[u] * kv_s[d];
                    vs[u] = kv_s[HEAD_DIM + d];
                }
                const float lgt = scale_ss * warp_sum_32(dot_p) + logf(sm);
                const float m_new = fmaxf(m_acc, lgt);
                const float e_old = expf(m_acc - m_new);
                const float e_cur = expf(lgt - m_new);
                d_acc = d_acc * e_old + e_cur;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) o_acc[u] = o_acc[u] * e_old + e_cur * vs[u];
                m_acc = m_new;
            }
        } else {
            const float* kv_p = two_tier_ptr_f32(hist_page_kv, win_page_kv, pid, n_hp, STRIDE_2D);
            const float pm = fmaxf(two_tier_scalar_f32(hist_page_m, win_page_m, pid, n_hp), 1e-12f);
            float dot_p = 0.0f;
            float vp[RPT];
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                dot_p += qv[u] * kv_p[d];
                vp[u] = kv_p[HEAD_DIM + d];
            }
            const float lgt = scale_ss * warp_sum_32(dot_p) + logf(pm);
            const float m_new = fmaxf(m_acc, lgt);
            const float e_old = expf(m_acc - m_new);
            const float e_cur = expf(lgt - m_new);
            d_acc = d_acc * e_old + e_cur;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) o_acc[u] = o_acc[u] * e_old + e_cur * vp[u];
            m_acc = m_new;
        }
    }

    for (int ui = 0; ui < u_cnt; ++ui) {
        const int sid = u_sids_ptr[ui];
        if (sid < 0 || slot_doc[sid] != cur_doc) continue;
        const float* kv_s = two_tier_ptr_f32(hist_slot_kv, win_slot_kv, sid, n_hs, STRIDE_2D);
        const float sm = fmaxf(two_tier_scalar_f32(hist_slot_m, win_slot_m, sid, n_hs), 1e-12f);
        float dot_p = 0.0f;
        float vs[RPT];
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            dot_p += qv[u] * kv_s[d];
            vs[u] = kv_s[HEAD_DIM + d];
        }
        const float lgt = scale_ss * warp_sum_32(dot_p) + logf(sm);
        const float m_new = fmaxf(m_acc, lgt);
        const float e_old = expf(m_acc - m_new);
        const float e_cur = expf(lgt - m_new);
        d_acc = d_acc * e_old + e_cur;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) o_acc[u] = o_acc[u] * e_old + e_cur * vs[u];
        m_acc = m_new;
    }

    if (o_ok) {
        float dot_p = 0.0f;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) dot_p += qv[u] * ok[u];
        const float lgt = scale_ss * warp_sum_32(dot_p) + logf(om_val);
        const float m_new = fmaxf(m_acc, lgt);
        const float e_old = expf(m_acc - m_new);
        const float e_cur = expf(lgt - m_new);
        d_acc = d_acc * e_old + e_cur;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) o_acc[u] = o_acc[u] * e_old + e_cur * ov[u];
        m_acc = m_new;
    }

    const float lse_full = m_acc + logf(d_acc);
    const float inv_d = 1.0f / d_acc;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) o_out[gid_vec + u * 32 + lane] = o_acc[u] * inv_d;

    // Select top-4 L1 slots (len >= 2) for L0 raw expansion
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    long long s0 = -1, s1 = -1, s2 = -1, s3 = -1;
    int l0 = 0, l1 = 0, l2 = 0, l3 = 0;
    int i0 = -1, i1 = -1, i2 = -1, i3 = -1;

    if (enable_raw_exp) {
        const float b0h = beta0[h];
        const float b1h = beta1[h];
        for (int pi = 0; pi < p_cnt; ++pi) {
            const int pid = lane_page_ids[p_row_base + pi];
            if (pid < 0 || page_doc[pid] != cur_doc) continue;
            const bool is_exp = (!enable_l2_gate) || (pid == tp0 || pid == tp1 || pid == tp2 || pid == tp3);
            if (!is_exp) continue;
            const int scnt = page_slot_cnt[pid];
            const long long m_base = (long long)pid * page_cap;
            for (int si = 0; si < scnt; ++si) {
                const int sid = page_member_sids[m_base + si];
                if (sid < 0) continue;
                const int sl = slot_len[sid];
                if (sl < 2) continue;
                const float* kv_s = two_tier_ptr_f32(hist_slot_kv, win_slot_kv, sid, n_hs, STRIDE_2D);
                const float sm = fmaxf(two_tier_scalar_f32(hist_slot_m, win_slot_m, sid, n_hs), 1e-12f);
                float dot_p = 0.0f;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) dot_p += qv[u] * kv_s[u * 32 + lane];
                const float lgt = scale_ss * warp_sum_32(dot_p) + logf(sm);
                const float prob = expf(lgt - lse_full);
                const float sc = (prob * softplus_f32(b0h + b1h * slot_disp[sid])) / (float)sl;
                insert_top4_slot(sc, slot_start[sid], sl, sid, a0, a1, a2, a3, s0, s1, s2, s3, l0, l1, l2, l3, i0, i1, i2, i3);
            }
        }
        for (int ui = 0; ui < u_cnt; ++ui) {
            const int sid = u_sids_ptr[ui];
            if (sid < 0 || slot_doc[sid] != cur_doc) continue;
            const int sl = slot_len[sid];
            if (sl < 2) continue;
            const float* kv_s = two_tier_ptr_f32(hist_slot_kv, win_slot_kv, sid, n_hs, STRIDE_2D);
            const float sm = fmaxf(two_tier_scalar_f32(hist_slot_m, win_slot_m, sid, n_hs), 1e-12f);
            float dot_p = 0.0f;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) dot_p += qv[u] * kv_s[u * 32 + lane];
            const float lgt = scale_ss * warp_sum_32(dot_p) + logf(sm);
            const float prob = expf(lgt - lse_full);
            const float sc = (prob * softplus_f32(b0h + b1h * slot_disp[sid])) / (float)sl;
            insert_top4_slot(sc, slot_start[sid], sl, sid, a0, a1, a2, a3, s0, s1, s2, s3, l0, l1, l2, l3, i0, i1, i2, i3);
        }
        if (o_ok && o_ln >= 2) {
            const int sl = o_ln;
            float dot_p = 0.0f;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) dot_p += qv[u] * ok[u];
            const float lgt = scale_ss * warp_sum_32(dot_p) + logf(om_val);
            const float prob = expf(lgt - lse_full);
            const float sc = (prob * softplus_f32(b0h + b1h * o_disp)) / (float)sl;
            insert_top4_slot(sc, o_st, sl, -2, a0, a1, a2, a3, s0, s1, s2, s3, l0, l1, l2, l3, i0, i1, i2, i3);
        }
    }

    if (lane == 0) {
        lse_out[gid] = lse_full;
        want_fetch_out[gid] = 1;
        voi_out[gid] = voi_val;
        bw_slots_out[gid] = bw_val;
        top_p_out[gid4 + 0] = tp0; top_p_out[gid4 + 1] = tp1;
        top_p_out[gid4 + 2] = tp2; top_p_out[gid4 + 3] = tp3;
        top_starts_out[gid4 + 0] = s0; top_starts_out[gid4 + 1] = s1;
        top_starts_out[gid4 + 2] = s2; top_starts_out[gid4 + 3] = s3;
        top_lens_out[gid4 + 0] = l0; top_lens_out[gid4 + 1] = l1;
        top_lens_out[gid4 + 2] = l2; top_lens_out[gid4 + 3] = l3;
        top_alpha_out[gid4 + 0] = a0; top_alpha_out[gid4 + 1] = a1;
        top_alpha_out[gid4 + 2] = a2; top_alpha_out[gid4 + 3] = a3;
        top_sids_out[gid4 + 0] = i0; top_sids_out[gid4 + 1] = i1;
        top_sids_out[gid4 + 2] = i2; top_sids_out[gid4 + 3] = i3;
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Fused Coarse Attend Backward (Frontier OR Causal At-Pos; 0 B spill!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void stream_pyr_coarse_bwd_kernel(
    const void* __restrict__ q_in,
    const float* __restrict__ o_out,
    const float* __restrict__ lse_out,
    const unsigned char* __restrict__ want_fetch,
    const int* __restrict__ top_p_out,
    const int* __restrict__ top_sids_out,
    const int* __restrict__ top_lens_out,
    const float* __restrict__ do_out,
    const float* __restrict__ d_top_alpha,      // [N_q, H, 4] or NULL
    const long long* __restrict__ lanes,
    const long long* __restrict__ q_n_vis,      // [N_q]
    const int* __restrict__ q_doc,              // [N_q]
    const unsigned char* __restrict__ q_has_tok,// [N_q]
    const int* __restrict__ q_local_t,          // [N_q] (qpos)
    const float* __restrict__ sink_sigma,
    const float* __restrict__ ssmax_gamma,
    const float* __restrict__ beta0,
    const float* __restrict__ beta1,
    const unsigned char* __restrict__ has_open, // [B, H] (frontier)
    const void* __restrict__ open_k_sum,        // [B, H, dh] fp32 (frontier) OR q_open_kv/win_open_kv (qpos)
    const float* __restrict__ open_v_sum,       // [B, H, dh] (frontier)
    const float* __restrict__ open_m,           // [B, H] (frontier) OR q_open_m/win_open_m (qpos)
    const float* __restrict__ open_q_sum,       // [B, H] (frontier) OR q_open_disp/win_open_disp (qpos)
    const int* __restrict__ open_doc,           // [B, H] (frontier) OR q_open_len/win_open_len (qpos)
    const int* __restrict__ unclosed_sids,
    const int* __restrict__ unclosed_cnt,
    const int* __restrict__ lane_page_ids,
    const int* __restrict__ lane_page_cnt,
    const int* __restrict__ win_page_cnt,       // [B, W, H] (qpos)
    const int* __restrict__ win_unclosed_cnt,   // [B, W, H] (qpos)
    const float* __restrict__ hist_slot_kv,
    const float* __restrict__ hist_slot_m,
    const float* __restrict__ win_slot_kv,
    const float* __restrict__ win_slot_m,
    const float* __restrict__ slot_disp,
    const int* __restrict__ slot_doc,
    const float* __restrict__ hist_page_kv,
    const float* __restrict__ hist_page_m,
    const float* __restrict__ win_page_kv,
    const float* __restrict__ win_page_m,
    const int* __restrict__ page_doc,
    const int* __restrict__ page_slot_cnt,
    const int* __restrict__ page_member_sids,
    // Grad outputs
    void* __restrict__ dq_out,
    float* __restrict__ d_sink_sigma,
    float* __restrict__ d_ssmax_gamma,
    float* __restrict__ d_beta0,
    float* __restrict__ d_beta1,
    float* __restrict__ d_open_k_sum,           // [B, H, dh] (frontier) OR d_q_open_kv [N_q, H, 2*dh] (qpos)
    float* __restrict__ d_open_v_sum,           // [B, H, dh] (frontier)
    float* __restrict__ d_open_m,               // [B, H] (frontier) OR d_q_open_m [N_q, H] (qpos)
    float* __restrict__ d_win_slot_kv,
    float* __restrict__ d_win_slot_m,
    float* __restrict__ d_win_page_kv,
    float* __restrict__ d_win_page_m,
    int N_q,
    int H,
    int W_win,
    int n_hs,
    int n_hp,
    int U_cap,
    int P_lane_cap,
    int page_cap,
    int enable_l2_gate,
    int has_d_alpha,
    int has_win_s,
    int has_win_p,
    int use_qpos,
    int open_dtype_code,
    int dtype_code
) {
    const int gid = blockIdx.x;
    if (gid >= N_q * H) return;
    const int lane = threadIdx.x;
    const int iq = gid / H;
    const int h = gid - iq * H;
    const int b = (int)lanes[iq];
    const int bh = b * H + h;
    const long long gid_vec = (long long)gid * HEAD_DIM;
    const long long gid4 = (long long)gid * 4;

    if (q_has_tok[iq] == 0) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) store_elem(dq_out, gid_vec + u * 32 + lane, 0.0f, dtype_code);
        if (use_qpos == 1) {
            const long long gid_2d = (long long)gid * STRIDE_2D;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                d_open_k_sum[gid_2d + d] = 0.0f;
                d_open_k_sum[gid_2d + HEAD_DIM + d] = 0.0f;
            }
            if (lane == 0) d_open_m[gid] = 0.0f;
        }
        return;
    }

    const int cur_doc = q_doc[iq];
    const long long n_vis = q_n_vis[iq];
    const float log_nvis = logf((float)n_vis);
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    const float scale_ss = (1.0f + ssmax_gamma[h] * log_nvis) * inv_sqrt_d;
    const float lse = lse_out[gid];
    const bool did_fetch = (!enable_l2_gate) || (want_fetch[gid] != 0);

    float qv[RPT], dov[RPT], dq[RPT];
    float D_part = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        qv[u] = load_elem(q_in, gid_vec + d, dtype_code);
        dov[u] = do_out[gid_vec + d];
        D_part += o_out[gid_vec + d] * dov[u];
        dq[u] = 0.0f;
    }
    float D_row = warp_sum_32(D_part);

    const int tp0 = top_p_out[gid4 + 0];
    const int tp1 = top_p_out[gid4 + 1];
    const int tp2 = top_p_out[gid4 + 2];
    const int tp3 = top_p_out[gid4 + 3];

    // Extra d_prob contributions from L0 raw ste_bias via d_top_alpha -> (beta0, beta1, prob_s)
    int ts0 = -1, ts1 = -1, ts2 = -1, ts3 = -1;
    float dp_ex0 = 0.0f, dp_ex1 = 0.0f, dp_ex2 = 0.0f, dp_ex3 = 0.0f;
    const float b0h = beta0[h];
    const float b1h = beta1[h];
    float db0_acc = 0.0f;
    float db1_acc = 0.0f;

    const long long p_row_base = (long long)bh * P_lane_cap;
    const long long u_row_base = (long long)bh * U_cap;
    int p_cnt, u_cnt;
    const int* u_sids_ptr;
    long long bth_q = 0;
    if (use_qpos) {
        const int lt = q_local_t[iq];
        bth_q = ((long long)b * W_win + lt) * H + h;
        p_cnt = win_page_cnt[bth_q];
        u_cnt = win_unclosed_cnt[bth_q];
        const int final_p_cnt = lane_page_cnt[bh];
        const int next_pid = (p_cnt < final_p_cnt) ? lane_page_ids[p_row_base + p_cnt] : -1;
        u_sids_ptr = (next_pid >= 0)
            ? (page_member_sids + (long long)next_pid * page_cap)
            : (unclosed_sids + u_row_base);
    } else {
        p_cnt = lane_page_cnt[bh];
        u_cnt = unclosed_cnt[bh];
        u_sids_ptr = unclosed_sids + u_row_base;
    }

    const long long bh_vec = (long long)bh * HEAD_DIM;
    float ok[RPT], ov[RPT];
    float om_val = 1e-6f;
    float o_disp = 0.0f;
    bool o_ok = false;
    const long long o_idx = (use_qpos == 2) ? bth_q : (long long)gid;

    if (use_qpos) {
        o_ok = (open_doc[o_idx] > 0);
        if (o_ok) {
            om_val = fmaxf(open_m[o_idx], 1e-6f);
            o_disp = open_q_sum[o_idx];
            const long long o_2d = o_idx * STRIDE_2D;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                ok[u] = load_elem(open_k_sum, o_2d + d, open_dtype_code);
                ov[u] = load_elem(open_k_sum, o_2d + HEAD_DIM + d, open_dtype_code);
            }
        }
    } else {
        o_ok = (has_open[bh] != 0) && (open_doc[bh] == cur_doc);
        if (o_ok) {
            const float* ok_f32 = reinterpret_cast<const float*>(open_k_sum);
            om_val = fmaxf(open_m[bh], 1e-6f);
            const float inv_om = 1.0f / om_val;
            float kb2_p = 0.0f;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                ok[u] = ok_f32[bh_vec + d] * inv_om;
                ov[u] = open_v_sum[bh_vec + d] * inv_om;
                kb2_p += ok[u] * ok[u];
            }
            o_disp = sqrtf(fmaxf(0.0f, open_q_sum[bh] * inv_om - warp_sum_32(kb2_p)));
        }
    }

    if (has_d_alpha && did_fetch) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int sid = top_sids_out[gid4 + r];
            const int sl = top_lens_out[gid4 + r];
            const float ga = d_top_alpha[gid4 + r];
            if ((sid >= 0 || sid == -2) && sl >= 2 && ga != 0.0f) {
                float disp_r = 0.0f;
                float lgt_r = -1e30f;
                if (sid >= 0) {
                    disp_r = slot_disp[sid];
                    const float* kv_s = two_tier_ptr_f32(hist_slot_kv, win_slot_kv, sid, n_hs, STRIDE_2D);
                    const float sm = fmaxf(two_tier_scalar_f32(hist_slot_m, win_slot_m, sid, n_hs), 1e-12f);
                    float dot_p = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) dot_p += qv[u] * kv_s[u * 32 + lane];
                    lgt_r = scale_ss * warp_sum_32(dot_p) + logf(sm);
                } else if (o_ok) {
                    disp_r = o_disp;
                    float dot_p = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) dot_p += qv[u] * ok[u];
                    lgt_r = scale_ss * warp_sum_32(dot_p) + logf(om_val);
                }
                const float prob_r = expf(lgt_r - lse);
                const float z = b0h + b1h * disp_r;
                const float sp = softplus_f32(z);
                const float sig = sigmoid_f32(z);
                const float inv_sl = 1.0f / (float)sl;
                const float dpr = ga * sp * inv_sl;
                D_row += prob_r * dpr;
                db0_acc += ga * prob_r * sig * inv_sl;
                db1_acc += ga * prob_r * sig * disp_r * inv_sl;
                if (r == 0) { ts0 = sid; dp_ex0 = dpr; }
                else if (r == 1) { ts1 = sid; dp_ex1 = dpr; }
                else if (r == 2) { ts2 = sid; dp_ex2 = dpr; }
                else { ts3 = sid; dp_ex3 = dpr; }
            }
        }
    }

    float d_ss_acc = 0.0f;

    // 1. Pages (expanded L1 slots or unexpanded L2 pages)
    for (int pi = 0; pi < p_cnt; ++pi) {
        const int pid = lane_page_ids[p_row_base + pi];
        if (pid < 0 || page_doc[pid] != cur_doc) continue;
        const bool is_exp = did_fetch && ((!enable_l2_gate) || (pid == tp0 || pid == tp1 || pid == tp2 || pid == tp3));
        if (is_exp) {
            const int scnt = page_slot_cnt[pid];
            const long long m_base = (long long)pid * page_cap;
            for (int si = 0; si < scnt; ++si) {
                const int sid = page_member_sids[m_base + si];
                if (sid < 0) continue;
                const float* kv_s = two_tier_ptr_f32(hist_slot_kv, win_slot_kv, sid, n_hs, STRIDE_2D);
                const float sm = fmaxf(two_tier_scalar_f32(hist_slot_m, win_slot_m, sid, n_hs), 1e-12f);
                float dot_p = 0.0f, dp_p = 0.0f;
                float ks[RPT];
                #pragma unroll
                for (int u = 0; u < RPT; ++u) {
                    const int d = u * 32 + lane;
                    ks[u] = kv_s[d];
                    dot_p += qv[u] * ks[u];
                    dp_p += dov[u] * kv_s[HEAD_DIM + d];
                }
                const float dot = warp_sum_32(dot_p);
                float d_prob = warp_sum_32(dp_p);
                if (sid == ts0) d_prob += dp_ex0;
                else if (sid == ts1) d_prob += dp_ex1;
                else if (sid == ts2) d_prob += dp_ex2;
                else if (sid == ts3) d_prob += dp_ex3;
                const float prob = expf(scale_ss * dot + logf(sm) - lse);
                const float d_lgt = prob * (d_prob - D_row);
                const float sc_dlgt = scale_ss * d_lgt;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) dq[u] += sc_dlgt * ks[u];
                d_ss_acc += d_lgt * dot;

                if (has_win_s && sid >= n_hs) {
                    const int w_id = sid - n_hs;
                    const long long w_base = (long long)w_id * STRIDE_2D;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) {
                        const int d = u * 32 + lane;
                        atomicAdd(&d_win_slot_kv[w_base + d], sc_dlgt * qv[u]);
                        atomicAdd(&d_win_slot_kv[w_base + HEAD_DIM + d], prob * dov[u]);
                    }
                    if (lane == 0) atomicAdd(&d_win_slot_m[w_id], d_lgt / sm);
                }
            }
        } else {
            const float* kv_p = two_tier_ptr_f32(hist_page_kv, win_page_kv, pid, n_hp, STRIDE_2D);
            const float pm = fmaxf(two_tier_scalar_f32(hist_page_m, win_page_m, pid, n_hp), 1e-12f);
            float dot_p = 0.0f, dp_p = 0.0f;
            float kp[RPT];
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                kp[u] = kv_p[d];
                dot_p += qv[u] * kp[u];
                dp_p += dov[u] * kv_p[HEAD_DIM + d];
            }
            const float dot = warp_sum_32(dot_p);
            const float d_prob = warp_sum_32(dp_p);
            const float prob = expf(scale_ss * dot + logf(pm) - lse);
            const float d_lgt = prob * (d_prob - D_row);
            const float sc_dlgt = scale_ss * d_lgt;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) dq[u] += sc_dlgt * kp[u];
            d_ss_acc += d_lgt * dot;

            if (has_win_p && pid >= n_hp) {
                const int w_id = pid - n_hp;
                const long long w_base = (long long)w_id * STRIDE_2D;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) {
                    const int d = u * 32 + lane;
                    atomicAdd(&d_win_page_kv[w_base + d], sc_dlgt * qv[u]);
                    atomicAdd(&d_win_page_kv[w_base + HEAD_DIM + d], prob * dov[u]);
                }
                if (lane == 0) atomicAdd(&d_win_page_m[w_id], d_lgt / pm);
            }
        }
    }

    // 2. Unclosed L1 slots
    for (int ui = 0; ui < u_cnt; ++ui) {
        const int sid = u_sids_ptr[ui];
        if (sid < 0 || slot_doc[sid] != cur_doc) continue;
        const float* kv_s = two_tier_ptr_f32(hist_slot_kv, win_slot_kv, sid, n_hs, STRIDE_2D);
        const float sm = fmaxf(two_tier_scalar_f32(hist_slot_m, win_slot_m, sid, n_hs), 1e-12f);
        float dot_p = 0.0f, dp_p = 0.0f;
        float ks[RPT];
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            ks[u] = kv_s[d];
            dot_p += qv[u] * ks[u];
            dp_p += dov[u] * kv_s[HEAD_DIM + d];
        }
        const float dot = warp_sum_32(dot_p);
        float d_prob = warp_sum_32(dp_p);
        if (sid == ts0) d_prob += dp_ex0;
        else if (sid == ts1) d_prob += dp_ex1;
        else if (sid == ts2) d_prob += dp_ex2;
        else if (sid == ts3) d_prob += dp_ex3;
        const float prob = expf(scale_ss * dot + logf(sm) - lse);
        const float d_lgt = prob * (d_prob - D_row);
        const float sc_dlgt = scale_ss * d_lgt;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) dq[u] += sc_dlgt * ks[u];
        d_ss_acc += d_lgt * dot;

        if (has_win_s && sid >= n_hs) {
            const int w_id = sid - n_hs;
            const long long w_base = (long long)w_id * STRIDE_2D;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                atomicAdd(&d_win_slot_kv[w_base + d], sc_dlgt * qv[u]);
                atomicAdd(&d_win_slot_kv[w_base + HEAD_DIM + d], prob * dov[u]);
            }
            if (lane == 0) atomicAdd(&d_win_slot_m[w_id], d_lgt / sm);
        }
    }

    // 3. Open tail slot (exact chain rule back to open_k_sum/open_v_sum/open_m OR q_open_kv/q_open_m!)
    if (o_ok) {
        float dot_p = 0.0f, dp_p = 0.0f;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            dot_p += qv[u] * ok[u];
            dp_p += dov[u] * ov[u];
        }
        const float dot = warp_sum_32(dot_p);
        float d_prob = warp_sum_32(dp_p);
        if (ts0 == -2) d_prob += dp_ex0;
        else if (ts1 == -2) d_prob += dp_ex1;
        else if (ts2 == -2) d_prob += dp_ex2;
        else if (ts3 == -2) d_prob += dp_ex3;
        const float prob = expf(scale_ss * dot + logf(om_val) - lse);
        const float d_lgt = prob * (d_prob - D_row);
        const float sc_dlgt = scale_ss * d_lgt;
        d_ss_acc += d_lgt * dot;

        if (use_qpos == 1) {
            const long long gid_2d = (long long)gid * STRIDE_2D;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                dq[u] += sc_dlgt * ok[u];
                d_open_k_sum[gid_2d + d] = sc_dlgt * qv[u];
                d_open_k_sum[gid_2d + HEAD_DIM + d] = prob * dov[u];
            }
            if (lane == 0) d_open_m[gid] = d_lgt / om_val;
        } else if (use_qpos == 2) {
            const long long o_2d = o_idx * STRIDE_2D;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                dq[u] += sc_dlgt * ok[u];
                atomicAdd(&d_open_k_sum[o_2d + d], sc_dlgt * qv[u]);
                atomicAdd(&d_open_k_sum[o_2d + HEAD_DIM + d], prob * dov[u]);
            }
            if (lane == 0) atomicAdd(&d_open_m[o_idx], d_lgt / om_val);
        } else {
            const float inv_om = 1.0f / om_val;
            float m_corr_part = 0.0f;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                dq[u] += sc_dlgt * ok[u];
                const float dk_o = sc_dlgt * qv[u];
                const float dv_o = prob * dov[u];
                atomicAdd(&d_open_k_sum[bh_vec + d], dk_o * inv_om);
                atomicAdd(&d_open_v_sum[bh_vec + d], dv_o * inv_om);
                m_corr_part += dk_o * ok[u] + dv_o * ov[u];
            }
            const float m_corr = warp_sum_32(m_corr_part);
            if (lane == 0) {
                atomicAdd(&d_open_m[bh], (d_lgt - m_corr) * inv_om);
            }
        }
    } else if (use_qpos == 1) {
        const long long gid_2d = (long long)gid * STRIDE_2D;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            d_open_k_sum[gid_2d + d] = 0.0f;
            d_open_k_sum[gid_2d + HEAD_DIM + d] = 0.0f;
        }
        if (lane == 0) d_open_m[gid] = 0.0f;
    }

    // Write dq + per-head parameter grads
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        store_elem(dq_out, gid_vec + u * 32 + lane, dq[u], dtype_code);
    }
    if (lane == 0) {
        const float p_sink = expf(sink_sigma[h] - lse);
        atomicAdd(&d_sink_sigma[h], -p_sink * D_row);
        atomicAdd(&d_ssmax_gamma[h], d_ss_acc * log_nvis * inv_sqrt_d);
        if (db0_acc != 0.0f) atomicAdd(&d_beta0[h], db0_acc);
        if (db1_acc != 0.0f) atomicAdd(&d_beta1[h], db1_acc);
    }
}

// ---------------------------------------------------------------------------
// Kernel 7: Fused L0 Raw MQA Micro-Attention Forward (Frontier OR Causal At-Pos; 0 B spill!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void stream_pyr_raw_fwd_kernel(
    const float* __restrict__ q_raw,            // [N_q, H, dh] fp32
    const long long* __restrict__ lanes,        // [N_q]
    const float* __restrict__ theta_raw,        // [H]
    const unsigned char* __restrict__ want_fetch,
    const long long* __restrict__ top_starts,   // [N_q, H, 4]
    const int* __restrict__ top_lens,           // [N_q, H, 4]
    const long long* __restrict__ q_cur_pos,    // [N_q]
    const int* __restrict__ q_doc,              // [N_q]
    const unsigned char* __restrict__ q_has_tok,// [N_q]
    const int* __restrict__ lane_raw_ids,       // [B, M_hist]
    const int* __restrict__ lane_raw_docs,      // [B, M_hist]
    const long long* __restrict__ lane_raw_pos, // [B, M_hist]
    const void* __restrict__ hist_raw_kv,       // [n_hr, 2*dh]
    const void* __restrict__ win_raw_kv,        // [n_wr, 2*dh]
    float* __restrict__ o_raw_out,              // [N_q, H, dh] fp32
    float* __restrict__ lse_raw_out,            // [N_q, H]
    int N_q,
    int H,
    int n_hr,
    int M_hist,
    int W_loc,
    int hist_cap,
    int raw_dtype_code
) {
    const int gid = blockIdx.x;
    if (gid >= N_q * H) return;
    const int lane = threadIdx.x;
    const int iq = gid / H;
    const int h = gid - iq * H;
    const int b = (int)lanes[iq];
    const long long gid_vec = (long long)gid * HEAD_DIM;
    const float th_h = theta_raw[h];

    if (q_has_tok[iq] == 0) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) o_raw_out[gid_vec + u * 32 + lane] = 0.0f;
        if (lane == 0) lse_raw_out[gid] = th_h;
        return;
    }

    const int cur_doc = q_doc[iq];
    const long long cur_pos = q_cur_pos[iq];
    const long long loc_s = (cur_pos > (long long)W_loc) ? (cur_pos - (long long)W_loc) : 0;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    const long long ring_base = (long long)b * M_hist;

    float qv[RPT];
    #pragma unroll
    for (int u = 0; u < RPT; ++u) qv[u] = q_raw[gid_vec + u * 32 + lane];

    float m_acc = th_h;
    float d_acc = 1.0f;
    float o_acc[RPT];
    #pragma unroll
    for (int u = 0; u < RPT; ++u) o_acc[u] = 0.0f;

    // 1. Local W_loc window [loc_s .. cur_pos - 1]
    for (long long pos = loc_s; pos < cur_pos; ++pos) {
        const int ring = (int)(pos % (long long)M_hist);
        const int rid = lane_raw_ids[ring_base + ring];
        if (rid < 0 || lane_raw_pos[ring_base + ring] != pos || lane_raw_docs[ring_base + ring] != cur_doc) continue;
        const void* src = (rid < n_hr) ? hist_raw_kv : win_raw_kv;
        const long long r_off = (long long)((rid < n_hr) ? rid : (rid - n_hr)) * STRIDE_2D;
        float dot_p = 0.0f;
        float vr[RPT];
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            dot_p += qv[u] * load_elem(src, r_off + d, raw_dtype_code);
            vr[u] = load_elem(src, r_off + HEAD_DIM + d, raw_dtype_code);
        }
        const float lgt = warp_sum_32(dot_p) * inv_sqrt_d;
        const float m_new = fmaxf(m_acc, lgt);
        const float e_old = expf(m_acc - m_new);
        const float e_cur = expf(lgt - m_new);
        d_acc = d_acc * e_old + e_cur;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) o_acc[u] = o_acc[u] * e_old + e_cur * vr[u];
        m_acc = m_new;
    }

    // 2. Expanded top-4 historical slots (< loc_s, capped to hist_cap)
    if (want_fetch[gid] != 0 && hist_cap > 0) {
        const long long gid4 = (long long)gid * 4;
        int taken = 0;
        for (int r = 0; r < 4 && taken < hist_cap; ++r) {
            const long long st = top_starts[gid4 + r];
            const int ln = top_lens[gid4 + r];
            if (st < 0 || ln <= 0) continue;
            const long long ed = (st + (long long)ln < loc_s) ? (st + (long long)ln) : loc_s;
            for (long long pos = st; pos < ed && taken < hist_cap; ++pos) {
                taken += 1;
                const int ring = (int)(pos % (long long)M_hist);
                const int rid = lane_raw_ids[ring_base + ring];
                if (rid < 0 || lane_raw_pos[ring_base + ring] != pos || lane_raw_docs[ring_base + ring] != cur_doc) continue;
                const void* src = (rid < n_hr) ? hist_raw_kv : win_raw_kv;
                const long long r_off = (long long)((rid < n_hr) ? rid : (rid - n_hr)) * STRIDE_2D;
                float dot_p = 0.0f;
                float vr[RPT];
                #pragma unroll
                for (int u = 0; u < RPT; ++u) {
                    const int d = u * 32 + lane;
                    dot_p += qv[u] * load_elem(src, r_off + d, raw_dtype_code);
                    vr[u] = load_elem(src, r_off + HEAD_DIM + d, raw_dtype_code);
                }
                const float lgt = warp_sum_32(dot_p) * inv_sqrt_d;
                const float m_new = fmaxf(m_acc, lgt);
                const float e_old = expf(m_acc - m_new);
                const float e_cur = expf(lgt - m_new);
                d_acc = d_acc * e_old + e_cur;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) o_acc[u] = o_acc[u] * e_old + e_cur * vr[u];
                m_acc = m_new;
            }
        }
    }

    const float inv_d = 1.0f / d_acc;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) o_raw_out[gid_vec + u * 32 + lane] = o_acc[u] * inv_d;
    if (lane == 0) lse_raw_out[gid] = m_acc + logf(d_acc);
}

// ---------------------------------------------------------------------------
// Kernel 8: Fused L0 Raw MQA Micro-Attention Backward (Frontier OR Causal At-Pos; 0 B spill!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void stream_pyr_raw_bwd_kernel(
    const float* __restrict__ q_raw,
    const float* __restrict__ o_raw_out,
    const float* __restrict__ lse_raw_out,
    const float* __restrict__ do_raw,
    const long long* __restrict__ lanes,
    const float* __restrict__ theta_raw,
    const unsigned char* __restrict__ want_fetch,
    const long long* __restrict__ top_starts,
    const int* __restrict__ top_lens,
    const float* __restrict__ top_alpha,
    const long long* __restrict__ q_cur_pos,
    const int* __restrict__ q_doc,
    const unsigned char* __restrict__ q_has_tok,
    const int* __restrict__ lane_raw_ids,
    const int* __restrict__ lane_raw_docs,
    const long long* __restrict__ lane_raw_pos,
    const void* __restrict__ hist_raw_kv,
    const void* __restrict__ win_raw_kv,
    float* __restrict__ dq_raw_out,
    float* __restrict__ d_theta_raw,
    float* __restrict__ d_win_raw_kv,           // [n_wr, 2*dh] fp32
    float* __restrict__ d_top_alpha_out,        // [N_q, H, 4] fp32
    int N_q,
    int H,
    int n_hr,
    int M_hist,
    int W_loc,
    int hist_cap,
    float lambda_route,
    int has_win_r,
    int raw_dtype_code
) {
    const int gid = blockIdx.x;
    if (gid >= N_q * H) return;
    const int lane = threadIdx.x;
    const int iq = gid / H;
    const int h = gid - iq * H;
    const int b = (int)lanes[iq];
    const long long gid_vec = (long long)gid * HEAD_DIM;
    const long long gid4 = (long long)gid * 4;

    if (lane == 0) {
        for (int r = 0; r < 4; ++r) d_top_alpha_out[gid4 + r] = 0.0f;
    }
    if (q_has_tok[iq] == 0) {
        #pragma unroll
        for (int u = 0; u < RPT; ++u) dq_raw_out[gid_vec + u * 32 + lane] = 0.0f;
        return;
    }

    const int cur_doc = q_doc[iq];
    const long long cur_pos = q_cur_pos[iq];
    const long long loc_s = (cur_pos > (long long)W_loc) ? (cur_pos - (long long)W_loc) : 0;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    const long long ring_base = (long long)b * M_hist;
    const float lse = lse_raw_out[gid];

    float qv[RPT], dov[RPT], dq[RPT];
    float D_part = 0.0f;
    #pragma unroll
    for (int u = 0; u < RPT; ++u) {
        const int d = u * 32 + lane;
        qv[u] = q_raw[gid_vec + d];
        dov[u] = do_raw[gid_vec + d];
        D_part += o_raw_out[gid_vec + d] * dov[u];
        dq[u] = 0.0f;
    }
    const float D_row = warp_sum_32(D_part);

    // 1. Local W_loc window
    for (long long pos = loc_s; pos < cur_pos; ++pos) {
        const int ring = (int)(pos % (long long)M_hist);
        const int rid = lane_raw_ids[ring_base + ring];
        if (rid < 0 || lane_raw_pos[ring_base + ring] != pos || lane_raw_docs[ring_base + ring] != cur_doc) continue;
        const void* src = (rid < n_hr) ? hist_raw_kv : win_raw_kv;
        const long long r_off = (long long)((rid < n_hr) ? rid : (rid - n_hr)) * STRIDE_2D;
        float dot_p = 0.0f, dp_p = 0.0f;
        float kr[RPT];
        #pragma unroll
        for (int u = 0; u < RPT; ++u) {
            const int d = u * 32 + lane;
            kr[u] = load_elem(src, r_off + d, raw_dtype_code);
            dot_p += qv[u] * kr[u];
            dp_p += dov[u] * load_elem(src, r_off + HEAD_DIM + d, raw_dtype_code);
        }
        const float prob = expf(warp_sum_32(dot_p) * inv_sqrt_d - lse);
        const float d_lgt = prob * (warp_sum_32(dp_p) - D_row);
        const float sc_dlgt = inv_sqrt_d * d_lgt;
        #pragma unroll
        for (int u = 0; u < RPT; ++u) dq[u] += sc_dlgt * kr[u];
        if (has_win_r && rid >= n_hr) {
            const long long w_base = (long long)(rid - n_hr) * STRIDE_2D;
            #pragma unroll
            for (int u = 0; u < RPT; ++u) {
                const int d = u * 32 + lane;
                atomicAdd(&d_win_raw_kv[w_base + d], sc_dlgt * qv[u]);
                atomicAdd(&d_win_raw_kv[w_base + HEAD_DIM + d], prob * dov[u]);
            }
        }
    }

    // 2. Expanded top-4 historical slots + ste_bias grad to top_alpha
    if (want_fetch[gid] != 0 && hist_cap > 0) {
        int taken = 0;
        for (int r = 0; r < 4 && taken < hist_cap; ++r) {
            const long long st = top_starts[gid4 + r];
            const int ln = top_lens[gid4 + r];
            if (st < 0 || ln <= 0) continue;
            const long long ed = (st + (long long)ln < loc_s) ? (st + (long long)ln) : loc_s;
            float dlgt_slot = 0.0f;
            for (long long pos = st; pos < ed && taken < hist_cap; ++pos) {
                taken += 1;
                const int ring = (int)(pos % (long long)M_hist);
                const int rid = lane_raw_ids[ring_base + ring];
                if (rid < 0 || lane_raw_pos[ring_base + ring] != pos || lane_raw_docs[ring_base + ring] != cur_doc) continue;
                const void* src = (rid < n_hr) ? hist_raw_kv : win_raw_kv;
                const long long r_off = (long long)((rid < n_hr) ? rid : (rid - n_hr)) * STRIDE_2D;
                float dot_p = 0.0f, dp_p = 0.0f;
                float kr[RPT];
                #pragma unroll
                for (int u = 0; u < RPT; ++u) {
                    const int d = u * 32 + lane;
                    kr[u] = load_elem(src, r_off + d, raw_dtype_code);
                    dot_p += qv[u] * kr[u];
                    dp_p += dov[u] * load_elem(src, r_off + HEAD_DIM + d, raw_dtype_code);
                }
                const float prob = expf(warp_sum_32(dot_p) * inv_sqrt_d - lse);
                const float d_lgt = prob * (warp_sum_32(dp_p) - D_row);
                dlgt_slot += d_lgt;
                const float sc_dlgt = inv_sqrt_d * d_lgt;
                #pragma unroll
                for (int u = 0; u < RPT; ++u) dq[u] += sc_dlgt * kr[u];
                if (has_win_r && rid >= n_hr) {
                    const long long w_base = (long long)(rid - n_hr) * STRIDE_2D;
                    #pragma unroll
                    for (int u = 0; u < RPT; ++u) {
                        const int d = u * 32 + lane;
                        atomicAdd(&d_win_raw_kv[w_base + d], sc_dlgt * qv[u]);
                        atomicAdd(&d_win_raw_kv[w_base + HEAD_DIM + d], prob * dov[u]);
                    }
                }
            }
            if (lane == 0 && lambda_route != 0.0f && dlgt_slot != 0.0f) {
                const float al = top_alpha[gid4 + r];
                if (al > 1e-6f) {
                    d_top_alpha_out[gid4 + r] = lambda_route * dlgt_slot / al;
                }
            }
        }
    }

    #pragma unroll
    for (int u = 0; u < RPT; ++u) dq_raw_out[gid_vec + u * 32 + lane] = dq[u];
    if (lane == 0) {
        const float p_th = expf(theta_raw[h] - lse);
        atomicAdd(&d_theta_raw[h], -p_th * D_row);
    }
}
"""

_PYR_KERNEL_NAMES = (
    "stream_pyr_raw_ring_write_kernel",
    "stream_pyr_ingest_fwd_kernel",
    "stream_pyr_ingest_window_fwd_kernel",
    "stream_pyr_ingest_window_bwd_kernel",
    "stream_pyr_ingest_bwd_tok_kernel",
    "stream_pyr_ingest_bwd_state_kernel",
    "stream_pyr_coarse_fwd_kernel",
    "stream_pyr_coarse_bwd_kernel",
    "stream_pyr_raw_fwd_kernel",
    "stream_pyr_raw_bwd_kernel",
)


def _launch_packed(
    fn: Any,
    gx: int, gy: int, gz: int,
    bx: int, by: int, bz: int,
    stream_ptr: int,
    u64_vals: list[int],
    i32_vals: list[int],
    f32_vals: list[float] | tuple[float, ...] = (),
    tail_i32: list[int] | tuple[int, ...] = (),
) -> None:
    import ctypes
    n_u = len(u64_vals)
    n_i = len(i32_vals)
    n_f = len(f32_vals)
    n_t = len(tail_i32)
    c_u64 = (ctypes.c_uint64 * n_u)(*u64_vals) if n_u else None
    c_i32 = (ctypes.c_int32 * n_i)(*i32_vals) if n_i else None
    c_f32 = (ctypes.c_float * n_f)(*f32_vals) if n_f else None
    c_t32 = (ctypes.c_int32 * n_t)(*tail_i32) if n_t else None
    pa = (ctypes.c_void_p * (n_u + n_i + n_f + n_t))()
    off = 0
    if c_u64 is not None:
        base = ctypes.addressof(c_u64)
        for idx in range(n_u):
            pa[off + idx] = base + idx * 8
        off += n_u
    if c_i32 is not None:
        base = ctypes.addressof(c_i32)
        for idx in range(n_i):
            pa[off + idx] = base + idx * 4
        off += n_i
    if c_f32 is not None:
        base = ctypes.addressof(c_f32)
        for idx in range(n_f):
            pa[off + idx] = base + idx * 4
        off += n_f
    if c_t32 is not None:
        base = ctypes.addressof(c_t32)
        for idx in range(n_t):
            pa[off + idx] = base + idx * 4
    _rt.launch_raw(fn, gx, gy, gz, bx, by, bz, stream_ptr, pa)


def _dtype_to_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    raise ValueError(f"Unsupported dtype for stream_pyramid NVRTC: {dtype}")


def _get_pyr_kernels(head_dim: int, sm_major: int, sm_minor: int) -> dict[str, Any]:
    if head_dim not in (64, 128):
        raise ValueError(f"stream_pyramid NVRTC only supports head_dim in (64, 128), got {head_dim}")
    key = (head_dim, sm_major, sm_minor)
    cached = _PYR_NVRTC_CACHE.get(key)
    if cached is not None:
        return cached
    flags = [f"-DHEAD_DIM={head_dim}", "--use_fast_math"]
    entry = _rt.compile_and_load_module(
        _PYR_CUDA_SOURCE,
        _PYR_KERNEL_NAMES,
        sm_major,
        sm_minor,
        flags,
        tag="stream_pyramid_v5",
        include_sm=True,
    )
    _PYR_NVRTC_CACHE[key] = entry
    return entry


def check_stream_pyramid_zero_spill(device: str | torch.device = "cuda") -> dict[str, Any]:
    """Assert `local_spill_bytes == 0` for all StreamingSlotPyramidV5 NVRTC kernels on runtime + sm_89/sm_120."""
    dev = torch.device(device)
    maj, min_ = _rt.device_cap(dev)
    report: dict[str, Any] = {"sm": f"sm_{maj}{min_}", "kernels": {}, "offline_arches": {}, "all_zero_spill": True}
    for dh in (64, 128):
        mod = _get_pyr_kernels(dh, maj, min_)
        for kname, attrs in mod["meta"].items():
            report["kernels"][f"{kname}[dh={dh}]"] = dict(attrs)
            if int(attrs.get("local_spill_bytes", -1)) != 0:
                report["all_zero_spill"] = False
                raise AssertionError(f"Kernel {kname}[dh={dh}] spilled {attrs['local_spill_bytes']} B!")
    for arch_str, (amaj, amin) in (("sm_89", (8, 9)), ("sm_120", (12, 0))):
        ar: dict[str, Any] = {}
        for dh in (64, 128):
            raw, kind, _hit, _log = _rt.compile_nvrtc_cached(
                _PYR_CUDA_SOURCE, amaj, amin, [f"-DHEAD_DIM={dh}", "--use_fast_math"],
                tag="stream_pyramid_v5", prefer_cubin=True, use_cache=True,
            )
            if kind == "cubin":
                elf = _rt.parse_cubin_elf_metrics(raw)
                for kname in _PYR_KERNEL_NAMES:
                    m = elf.get(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
                    ar[f"{kname}[dh={dh}]"] = m
                    if int(m.get("local_spill_bytes", 0)) != 0:
                        report["all_zero_spill"] = False
                        raise AssertionError(f"Offline {arch_str} {kname}[dh={dh}] spilled {m['local_spill_bytes']} B!")
        report["offline_arches"][arch_str] = ar
    return report


# ---------------------------------------------------------------------------
# Internal helpers (zero in-place on grad tensors)
# ---------------------------------------------------------------------------

def _gather_two_tier(
    hist_t: torch.Tensor,
    win_t: torch.Tensor | None,
    ids: torch.Tensor,
    n_hist: int,
) -> torch.Tensor:
    ids_l = ids.to(dtype=torch.long)
    n_win = 0 if win_t is None else int(win_t.size(0))
    if n_hist == 0 and n_win == 0:
        return hist_t.new_zeros((*ids.shape, *hist_t.shape[1:]))
    if n_win == 0:
        return hist_t[ids_l.clamp(0, n_hist - 1)]
    if n_hist == 0:
        assert win_t is not None
        return win_t[ids_l.clamp(0, n_win - 1)]
    assert win_t is not None
    is_win = ids_l >= n_hist
    h_vals = hist_t[ids_l.clamp(0, n_hist - 1)]
    w_vals = win_t[(ids_l - n_hist).clamp(0, n_win - 1)]
    if h_vals.dtype != w_vals.dtype:
        h_vals = h_vals.to(dtype=w_vals.dtype)
    while is_win.ndim < h_vals.ndim:
        is_win = is_win.unsqueeze(-1)
    return torch.where(is_win, w_vals, h_vals)


def _prepare_tau_1d(tau: float | torch.Tensor, H: int, device: torch.device) -> torch.Tensor:
    if isinstance(tau, torch.Tensor):
        t = tau.detach().to(device=device, dtype=torch.float32)
        if t.numel() == 1:
            return t.reshape(1, 1).expand(1, H)
        return t.reshape(1, H)
    return torch.full((1, H), float(tau), dtype=torch.float32, device=device)


def _ensure_arena_cap(
    buf: torch.Tensor,
    used: int,
    need: int,
    *,
    fill_value: int | float = 0,
    min_cap: int = 512,
) -> torch.Tensor:
    cur_cap = int(buf.size(0))
    if need <= cur_cap:
        return buf
    new_cap = max(need, max(min_cap, cur_cap * 2))
    out = buf.new_full((new_cap, *buf.shape[1:]), fill_value)
    if used > 0:
        out[:used].copy_(buf[:used])
    return out


def _ensure_last_dim_cap(buf: torch.Tensor, need: int, *, fill_value: int = -1) -> torch.Tensor:
    cur_cap = int(buf.size(-1))
    if need <= cur_cap:
        return buf
    new_cap = max(need, max(16, cur_cap * 2))
    out = buf.new_full((*buf.shape[:-1], new_cap), fill_value)
    out[..., :cur_cap].copy_(buf)
    return out


# ---------------------------------------------------------------------------
# Autograd Functions wrapping NVRTC kernels
# ---------------------------------------------------------------------------

class _StreamPyrIngestNVRTCFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        w_eff_flat: torch.Tensor,
        init_open_k: torch.Tensor,
        init_open_v: torch.Tensor,
        init_open_m: torch.Tensor,
        init_pend_k: torch.Tensor,
        init_pend_v: torch.Tensor,
        init_pend_m: torch.Tensor,
        doc_i32: torch.Tensor,
        mod_i32: torch.Tensor,
        lo_i32: torch.Tensor,
        thresh_cold_1d: torch.Tensor,
        thresh_hot_1d: torch.Tensor,
        state: "RollingSlotPyramidState",
        mut_meta: dict[str, Any],
    ):
        S_tot, H, dh = k_flat.shape
        B = state.batch_size
        dev = k_flat.device
        dtype_code = _dtype_to_code(k_flat.dtype)

        k_c = k_flat if k_flat.is_contiguous() else k_flat.contiguous()
        v_c = v_flat if (v_flat.dtype == k_c.dtype and v_flat.is_contiguous()) else v_flat.to(dtype=k_c.dtype).contiguous()
        w_c = w_eff_flat if (w_eff_flat.dtype == torch.float32 and w_eff_flat.is_contiguous()) else w_eff_flat.float().contiguous()
        ok_in = init_open_k.float().contiguous()
        ov_in = init_open_v.float().contiguous()
        om_in = init_open_m.float().contiguous()
        pk_in = init_pend_k.float().contiguous()
        pv_in = init_pend_v.float().contiguous()
        pm_in = init_pend_m.float().contiguous()

        s_base = mut_meta["s_base"]
        p_base = mut_meta["p_base"]
        max_new_s = mut_meta["max_new_s"]
        max_new_p = mut_meta["max_new_p"]

        new_slot_kv = torch.zeros((max_new_s, 2 * dh), dtype=torch.float32, device=dev)
        new_slot_m = torch.zeros((max_new_s,), dtype=torch.float32, device=dev)
        new_page_kv = torch.zeros((max_new_p, 2 * dh), dtype=torch.float32, device=dev)
        new_page_m = torch.zeros((max_new_p,), dtype=torch.float32, device=dev)

        out_lane_pos = torch.empty_like(state.lane_pos)
        out_doc_start = torch.empty_like(state.doc_start_pos)
        out_last_doc = torch.empty_like(state.last_doc_id)
        out_last_mod = torch.empty_like(state.last_mod_id)
        out_has_any = torch.empty((B,), dtype=torch.uint8, device=dev)
        out_last_k = torch.empty_like(state.last_k)
        out_has_open = torch.empty((B, H), dtype=torch.uint8, device=dev)
        out_open_k = torch.empty_like(ok_in)
        out_open_v = torch.empty_like(ov_in)
        out_open_m = torch.empty_like(om_in)
        out_open_q = torch.empty_like(state.open_q_sum)
        out_open_start = torch.empty_like(state.open_start)
        out_open_len = torch.empty_like(state.open_len)
        out_open_doc = torch.empty_like(state.open_doc)
        out_prev_sk = torch.empty_like(state.prev_slot_k)
        out_prev_sd = torch.empty_like(state.prev_slot_doc)
        out_has_ps = torch.empty((B, H), dtype=torch.uint8, device=dev)
        out_pend_k = torch.empty_like(pk_in)
        out_pend_v = torch.empty_like(pv_in)
        out_pend_m = torch.empty_like(pm_in)
        out_pend_q = torch.empty_like(state.pending_q_sum)
        out_pend_doc = torch.empty_like(state.pending_doc)
        out_pend_end = torch.empty_like(state.pending_end_pos)

        tok_slot_id = torch.full((S_tot, H), -1, dtype=torch.int32, device=dev)
        tok_lane = torch.zeros((S_tot,), dtype=torch.int32, device=dev)
        slot_dst_page = torch.full((max_new_s,), -1, dtype=torch.int32, device=dev)
        init_open_dst_slot = torch.full((B, H), -1, dtype=torch.int32, device=dev)
        init_pend_dst_page = torch.full((B, H), -1, dtype=torch.int32, device=dev)
        alloc_counters = torch.zeros((2,), dtype=torch.int32, device=dev)
        stat_buf = torch.zeros((4 * H + 4,), dtype=torch.float32, device=dev)

        in_has_any_u8 = state.has_any_token.to(dtype=torch.uint8).contiguous()
        in_has_open_u8 = state.has_open.to(dtype=torch.uint8).contiguous()
        in_has_ps_u8 = state.has_prev_slot.to(dtype=torch.uint8).contiguous()

        unclosed_sids = mut_meta["unclosed_sids"]
        unclosed_cnt = mut_meta["unclosed_cnt"]
        lane_page_ids = mut_meta["lane_page_ids"]
        lane_page_cnt = mut_meta["lane_page_cnt"]

        maj, min_ = _rt.device_cap(dev)
        mod = _get_pyr_kernels(dh, maj, min_)
        fn = mod["funcs"]["stream_pyr_ingest_fwd_kernel"]
        stream_ptr = _rt.current_stream_ptr(dev)

        # Build param array via LaunchScratch? Wait: >48 u64 args! Use ctypes array cleanly (zero alloc impact: 1/step)
        import ctypes
        u64_vals = [
            k_c.data_ptr(), v_c.data_ptr(), w_c.data_ptr(), doc_i32.data_ptr(), mod_i32.data_ptr(),
            lo_i32.data_ptr(), thresh_cold_1d.data_ptr(), thresh_hot_1d.data_ptr(),
            state.lane_pos.data_ptr(), state.doc_start_pos.data_ptr(), state.last_doc_id.data_ptr(),
            state.last_mod_id.data_ptr(), in_has_any_u8.data_ptr(), state.last_k.data_ptr(),
            in_has_open_u8.data_ptr(), ok_in.data_ptr(), ov_in.data_ptr(), om_in.data_ptr(),
            state.open_q_sum.data_ptr(), state.open_start.data_ptr(), state.open_len.data_ptr(),
            state.open_doc.data_ptr(), state.prev_slot_k.data_ptr(), state.prev_slot_doc.data_ptr(),
            in_has_ps_u8.data_ptr(), pk_in.data_ptr(), pv_in.data_ptr(), pm_in.data_ptr(),
            state.pending_q_sum.data_ptr(), state.pending_doc.data_ptr(), state.pending_end_pos.data_ptr(),
            unclosed_sids.data_ptr(), unclosed_cnt.data_ptr(), lane_page_ids.data_ptr(), lane_page_cnt.data_ptr(),
            mut_meta["slot_disp_buf"].data_ptr(), mut_meta["slot_start_buf"].data_ptr(),
            mut_meta["slot_len_buf"].data_ptr(), mut_meta["slot_doc_buf"].data_ptr(),
            mut_meta["page_disp_buf"].data_ptr(), mut_meta["page_doc_buf"].data_ptr(),
            mut_meta["page_slot_cnt_buf"].data_ptr(), mut_meta["page_end_pos_buf"].data_ptr(),
            mut_meta["page_member_sids_buf"].data_ptr(),
            new_slot_kv.data_ptr(), new_slot_m.data_ptr(), new_page_kv.data_ptr(), new_page_m.data_ptr(),
            out_lane_pos.data_ptr(), out_doc_start.data_ptr(), out_last_doc.data_ptr(), out_last_mod.data_ptr(),
            out_has_any.data_ptr(), out_last_k.data_ptr(), out_has_open.data_ptr(),
            out_open_k.data_ptr(), out_open_v.data_ptr(), out_open_m.data_ptr(), out_open_q.data_ptr(),
            out_open_start.data_ptr(), out_open_len.data_ptr(), out_open_doc.data_ptr(),
            out_prev_sk.data_ptr(), out_prev_sd.data_ptr(), out_has_ps.data_ptr(),
            out_pend_k.data_ptr(), out_pend_v.data_ptr(), out_pend_m.data_ptr(),
            out_pend_q.data_ptr(), out_pend_doc.data_ptr(), out_pend_end.data_ptr(),
            tok_slot_id.data_ptr(), tok_lane.data_ptr(), slot_dst_page.data_ptr(),
            init_open_dst_slot.data_ptr(), init_pend_dst_page.data_ptr(),
            alloc_counters.data_ptr(), stat_buf.data_ptr(),
        ]
        i32_vals = [
            B, H, s_base, p_base,
            int(unclosed_sids.size(-1)), int(lane_page_ids.size(-1)), state.page_cap,
            mut_meta["p_min"], mut_meta["p_max"],
            1 if mut_meta["enable_slot_comp"] else 0,
            1 if mut_meta["enable_l2_pages"] else 0,
            1 if mut_meta["use_adaptive_l2"] else 0,
            1 if mut_meta["record_stats"] else 0,
            1 if mut_meta["in_train_grad"] else 0,
            dtype_code,
        ]
        n_u = len(u64_vals)
        n_i = len(i32_vals)
        c_u64 = (ctypes.c_uint64 * n_u)(*u64_vals)
        c_i32 = (ctypes.c_int32 * n_i)(*i32_vals)
        pa = (ctypes.c_void_p * (n_u + n_i))()
        u_base_addr = ctypes.addressof(c_u64)
        i_base_addr = ctypes.addressof(c_i32)
        for idx in range(n_u):
            pa[idx] = u_base_addr + idx * 8
        for idx in range(n_i):
            pa[n_u + idx] = i_base_addr + idx * 4
        _rt.launch_raw(fn, B * H, 1, 1, 32, 1, 1, stream_ptr, pa)

        mut_meta["out_non_diff"] = (
            out_lane_pos, out_doc_start, out_last_doc, out_last_mod, out_has_any.bool(), out_last_k,
            out_has_open.bool(), out_open_q, out_open_start, out_open_len, out_open_doc,
            out_prev_sk, out_prev_sd, out_has_ps.bool(), out_pend_q, out_pend_doc, out_pend_end,
            stat_buf,
        )

        ctx.save_for_backward(
            k_c, v_c, w_c, tok_slot_id, tok_lane, slot_dst_page,
            init_open_dst_slot, init_pend_dst_page,
            new_slot_kv, new_slot_m, new_page_kv, new_page_m,
        )
        ctx.meta = (B, S_tot, H, dh, dtype_code, k_flat.dtype, v_flat.dtype, w_eff_flat.dtype)
        return new_slot_kv, new_slot_m, new_page_kv, new_page_m, out_open_k, out_open_v, out_open_m, out_pend_k, out_pend_v, out_pend_m

    @staticmethod
    def backward(
        ctx,
        d_new_slot_kv, d_new_slot_m, d_new_page_kv, d_new_page_m,
        d_out_open_k, d_out_open_v, d_out_open_m, d_out_pend_k, d_out_pend_v, d_out_pend_m,
    ):
        (
            k_c, v_c, w_c, tok_slot_id, tok_lane, slot_dst_page,
            init_open_dst_slot, init_pend_dst_page,
            new_slot_kv, new_slot_m, new_page_kv, new_page_m,
        ) = ctx.saved_tensors
        B, S_tot, H, dh, dtype_code, k_dt, v_dt, w_dt = ctx.meta
        dev = k_c.device

        has_dslot = 1 if (d_new_slot_kv is not None or d_new_slot_m is not None) else 0
        dskv = torch.zeros_like(new_slot_kv) if d_new_slot_kv is None else d_new_slot_kv.float().contiguous()
        dsm = torch.zeros_like(new_slot_m) if d_new_slot_m is None else d_new_slot_m.float().contiguous()

        has_dpage = 1 if (d_new_page_kv is not None or d_new_page_m is not None) else 0
        dpkv = torch.zeros_like(new_page_kv) if d_new_page_kv is None else d_new_page_kv.float().contiguous()
        dpm = torch.zeros_like(new_page_m) if d_new_page_m is None else d_new_page_m.float().contiguous()

        has_dopen = 1 if (d_out_open_k is not None or d_out_open_v is not None or d_out_open_m is not None) else 0
        dok = torch.zeros((B, H, dh), dtype=torch.float32, device=dev) if d_out_open_k is None else d_out_open_k.float().contiguous()
        dov = torch.zeros((B, H, dh), dtype=torch.float32, device=dev) if d_out_open_v is None else d_out_open_v.float().contiguous()
        dom = torch.zeros((B, H), dtype=torch.float32, device=dev) if d_out_open_m is None else d_out_open_m.float().contiguous()

        has_dpend = 1 if (d_out_pend_k is not None or d_out_pend_v is not None or d_out_pend_m is not None) else 0
        dpk = torch.zeros((B, H, dh), dtype=torch.float32, device=dev) if d_out_pend_k is None else d_out_pend_k.float().contiguous()
        dpv = torch.zeros((B, H, dh), dtype=torch.float32, device=dev) if d_out_pend_v is None else d_out_pend_v.float().contiguous()
        dpm_st = torch.zeros((B, H), dtype=torch.float32, device=dev) if d_out_pend_m is None else d_out_pend_m.float().contiguous()

        dk_flat = torch.empty_like(k_c)
        dv_flat = torch.empty_like(v_c)
        dw_flat = torch.empty_like(w_c)

        d_init_ok = torch.empty((B, H, dh), dtype=torch.float32, device=dev)
        d_init_ov = torch.empty((B, H, dh), dtype=torch.float32, device=dev)
        d_init_om = torch.empty((B, H), dtype=torch.float32, device=dev)
        d_init_pk = torch.empty((B, H, dh), dtype=torch.float32, device=dev)
        d_init_pv = torch.empty((B, H, dh), dtype=torch.float32, device=dev)
        d_init_pm = torch.empty((B, H), dtype=torch.float32, device=dev)

        maj, min_ = _rt.device_cap(dev)
        mod = _get_pyr_kernels(dh, maj, min_)
        stream_ptr = _rt.current_stream_ptr(dev)

        _rt.launch_args(
            mod["funcs"]["stream_pyr_ingest_bwd_tok_kernel"],
            (S_tot * H, 1, 1), (32, 1, 1), stream_ptr,
            (
                ("u64", k_c.data_ptr()), ("u64", v_c.data_ptr()), ("u64", w_c.data_ptr()),
                ("u64", tok_slot_id.data_ptr()), ("u64", tok_lane.data_ptr()), ("u64", slot_dst_page.data_ptr()),
                ("u64", new_slot_kv.data_ptr()), ("u64", new_slot_m.data_ptr()),
                ("u64", new_page_kv.data_ptr()), ("u64", new_page_m.data_ptr()),
                ("u64", dskv.data_ptr()), ("u64", dsm.data_ptr()),
                ("u64", dpkv.data_ptr()), ("u64", dpm.data_ptr()),
                ("u64", dok.data_ptr()), ("u64", dov.data_ptr()), ("u64", dom.data_ptr()),
                ("u64", dpk.data_ptr()), ("u64", dpv.data_ptr()), ("u64", dpm_st.data_ptr()),
                ("u64", dk_flat.data_ptr()), ("u64", dv_flat.data_ptr()), ("u64", dw_flat.data_ptr()),
                ("i32", S_tot), ("i32", H),
                ("i32", has_dslot), ("i32", has_dpage), ("i32", has_dopen), ("i32", has_dpend),
                ("i32", dtype_code),
            ),
        )

        _rt.launch_args(
            mod["funcs"]["stream_pyr_ingest_bwd_state_kernel"],
            (B * H, 1, 1), (32, 1, 1), stream_ptr,
            (
                ("u64", init_open_dst_slot.data_ptr()), ("u64", init_pend_dst_page.data_ptr()),
                ("u64", slot_dst_page.data_ptr()),
                ("u64", new_slot_kv.data_ptr()), ("u64", new_slot_m.data_ptr()),
                ("u64", new_page_kv.data_ptr()), ("u64", new_page_m.data_ptr()),
                ("u64", dskv.data_ptr()), ("u64", dsm.data_ptr()),
                ("u64", dpkv.data_ptr()), ("u64", dpm.data_ptr()),
                ("u64", dok.data_ptr()), ("u64", dov.data_ptr()), ("u64", dom.data_ptr()),
                ("u64", dpk.data_ptr()), ("u64", dpv.data_ptr()), ("u64", dpm_st.data_ptr()),
                ("u64", d_init_ok.data_ptr()), ("u64", d_init_ov.data_ptr()), ("u64", d_init_om.data_ptr()),
                ("u64", d_init_pk.data_ptr()), ("u64", d_init_pv.data_ptr()), ("u64", d_init_pm.data_ptr()),
                ("i32", B * H),
                ("i32", has_dslot), ("i32", has_dpage), ("i32", has_dopen), ("i32", has_dpend),
            ),
        )

        return (
            dk_flat if k_dt == k_c.dtype else dk_flat.to(dtype=k_dt),
            dv_flat if v_dt == v_c.dtype else dv_flat.to(dtype=v_dt),
            dw_flat if w_dt == torch.float32 else dw_flat.to(dtype=w_dt),
            d_init_ok if ctx.needs_input_grad[3] else None,
            d_init_ov if ctx.needs_input_grad[4] else None,
            d_init_om if ctx.needs_input_grad[5] else None,
            d_init_pk if ctx.needs_input_grad[6] else None,
            d_init_pv if ctx.needs_input_grad[7] else None,
            d_init_pm if ctx.needs_input_grad[8] else None,
            None, None, None, None, None, None, None,
        )


class _StreamPyrIngestWindowNVRTCFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        k_win: torch.Tensor,            # [B, W, H, dh]
        v_win: torch.Tensor,            # [B, W, H, dh]
        w_eff_win: torch.Tensor,        # [B, W, H]
        init_open_k: torch.Tensor,      # [B, H, dh]
        init_open_v: torch.Tensor,      # [B, H, dh]
        init_open_m: torch.Tensor,      # [B, H]
        init_pend_k: torch.Tensor,      # [B, H, dh]
        init_pend_v: torch.Tensor,      # [B, H, dh]
        init_pend_m: torch.Tensor,      # [B, H]
        doc_i32: torch.Tensor,          # [B, W]
        mod_i32: torch.Tensor,          # [B, W]
        thresh_cold_1d: torch.Tensor,   # [H]
        thresh_hot_1d: torch.Tensor,    # [H]
        state: "RollingSlotPyramidState",
        mut_meta: dict[str, Any],
    ):
        B, W, H, dh = k_win.shape
        dev = k_win.device
        dtype_code = _dtype_to_code(k_win.dtype)

        k_c = k_win if k_win.is_contiguous() else k_win.contiguous()
        v_c = v_win if (v_win.dtype == k_c.dtype and v_win.is_contiguous()) else v_win.to(dtype=k_c.dtype).contiguous()
        w_c = w_eff_win if (w_eff_win.dtype == torch.float32 and w_eff_win.is_contiguous()) else w_eff_win.float().contiguous()
        ok_in = init_open_k.float().contiguous()
        ov_in = init_open_v.float().contiguous()
        om_in = init_open_m.float().contiguous()
        pk_in = init_pend_k.float().contiguous()
        pv_in = init_pend_v.float().contiguous()
        pm_in = init_pend_m.float().contiguous()

        s_base = mut_meta["s_base"]
        p_base = mut_meta["p_base"]
        max_new_s = mut_meta["max_new_s"]
        max_new_p = mut_meta["max_new_p"]

        new_slot_kv_raw = torch.empty((max_new_s, 2 * dh), dtype=torch.float32, device=dev)
        new_slot_m_raw = torch.empty((max_new_s,), dtype=torch.float32, device=dev)
        new_page_kv_raw = torch.empty((max_new_p, 2 * dh), dtype=torch.float32, device=dev)
        new_page_m_raw = torch.empty((max_new_p,), dtype=torch.float32, device=dev)

        win_open_kv = torch.empty((B, W, H, 2 * dh), dtype=k_c.dtype, device=dev)
        win_open_m = torch.empty((B, W, H), dtype=torch.float32, device=dev)
        win_open_disp = torch.empty((B, W, H), dtype=torch.float32, device=dev)
        win_open_start = torch.empty((B, W, H), dtype=torch.int64, device=dev)
        win_open_len = torch.empty((B, W, H), dtype=torch.int32, device=dev)
        win_page_cnt = torch.empty((B, W, H), dtype=torch.int32, device=dev)
        win_unclosed_cnt = torch.empty((B, W, H), dtype=torch.int32, device=dev)
        win_doc_id = torch.empty((B, W), dtype=torch.int32, device=dev)
        win_doc_start = torch.empty((B, W), dtype=torch.int64, device=dev)

        out_lane_pos = torch.empty_like(state.lane_pos)
        out_doc_start = torch.empty_like(state.doc_start_pos)
        out_last_doc = torch.empty_like(state.last_doc_id)
        out_last_mod = torch.empty_like(state.last_mod_id)
        out_has_any = torch.empty((B,), dtype=torch.uint8, device=dev)
        out_last_k = torch.empty_like(state.last_k)
        out_has_open = torch.empty((B, H), dtype=torch.uint8, device=dev)
        out_open_k = torch.empty_like(ok_in)
        out_open_v = torch.empty_like(ov_in)
        out_open_m = torch.empty_like(om_in)
        out_open_q = torch.empty_like(state.open_q_sum)
        out_open_start = torch.empty_like(state.open_start)
        out_open_len = torch.empty_like(state.open_len)
        out_open_doc = torch.empty_like(state.open_doc)
        out_prev_sk = torch.empty_like(state.prev_slot_k)
        out_prev_sd = torch.empty_like(state.prev_slot_doc)
        out_has_ps = torch.empty((B, H), dtype=torch.uint8, device=dev)
        out_pend_k = torch.empty_like(pk_in)
        out_pend_v = torch.empty_like(pv_in)
        out_pend_m = torch.empty_like(pm_in)
        out_pend_q = torch.empty_like(state.pending_q_sum)
        out_pend_doc = torch.empty_like(state.pending_doc)
        out_pend_end = torch.empty_like(state.pending_end_pos)

        win_tok_b_open = torch.empty((B, W, H), dtype=torch.uint8, device=dev)
        win_tok_closed_sid = torch.empty((B, W, H), dtype=torch.int32, device=dev)
        slot_dst_page_raw = torch.full((max_new_s,), -1, dtype=torch.int32, device=dev)
        init_pend_dst_page = torch.full((B, H), -1, dtype=torch.int32, device=dev)
        alloc_counters = torch.zeros((2,), dtype=torch.int32, device=dev)
        stat_buf = torch.zeros((4 * H + 4,), dtype=torch.float32, device=dev)

        in_has_any_u8 = state.has_any_token.to(dtype=torch.uint8).contiguous()
        in_has_open_u8 = state.has_open.to(dtype=torch.uint8).contiguous()
        in_has_ps_u8 = state.has_prev_slot.to(dtype=torch.uint8).contiguous()

        unclosed_sids = mut_meta["unclosed_sids"]
        unclosed_cnt = mut_meta["unclosed_cnt"]
        lane_page_ids = mut_meta["lane_page_ids"]
        lane_page_cnt = mut_meta["lane_page_cnt"]

        maj, min_ = _rt.device_cap(dev)
        mod = _get_pyr_kernels(dh, maj, min_)
        fn = mod["funcs"]["stream_pyr_ingest_window_fwd_kernel"]
        stream_ptr = _rt.current_stream_ptr(dev)

        u64_vals = [
            k_c.data_ptr(), v_c.data_ptr(), w_c.data_ptr(), doc_i32.data_ptr(), mod_i32.data_ptr(),
            thresh_cold_1d.data_ptr(), thresh_hot_1d.data_ptr(),
            state.lane_pos.data_ptr(), state.doc_start_pos.data_ptr(), state.last_doc_id.data_ptr(),
            state.last_mod_id.data_ptr(), in_has_any_u8.data_ptr(), state.last_k.data_ptr(),
            in_has_open_u8.data_ptr(), ok_in.data_ptr(), ov_in.data_ptr(), om_in.data_ptr(),
            state.open_q_sum.data_ptr(), state.open_start.data_ptr(), state.open_len.data_ptr(),
            state.open_doc.data_ptr(), state.prev_slot_k.data_ptr(), state.prev_slot_doc.data_ptr(),
            in_has_ps_u8.data_ptr(), pk_in.data_ptr(), pv_in.data_ptr(), pm_in.data_ptr(),
            state.pending_q_sum.data_ptr(), state.pending_doc.data_ptr(), state.pending_end_pos.data_ptr(),
            unclosed_sids.data_ptr(), unclosed_cnt.data_ptr(), lane_page_ids.data_ptr(), lane_page_cnt.data_ptr(),
            mut_meta["slot_disp_buf"].data_ptr(), mut_meta["slot_start_buf"].data_ptr(),
            mut_meta["slot_len_buf"].data_ptr(), mut_meta["slot_doc_buf"].data_ptr(),
            mut_meta["page_disp_buf"].data_ptr(), mut_meta["page_doc_buf"].data_ptr(),
            mut_meta["page_slot_cnt_buf"].data_ptr(), mut_meta["page_end_pos_buf"].data_ptr(),
            mut_meta["page_member_sids_buf"].data_ptr(),
            new_slot_kv_raw.data_ptr(), new_slot_m_raw.data_ptr(),
            new_page_kv_raw.data_ptr(), new_page_m_raw.data_ptr(),
            win_open_kv.data_ptr(), win_open_m.data_ptr(), win_open_disp.data_ptr(),
            win_open_start.data_ptr(), win_open_len.data_ptr(),
            win_page_cnt.data_ptr(), win_unclosed_cnt.data_ptr(),
            win_doc_id.data_ptr(), win_doc_start.data_ptr(),
            out_lane_pos.data_ptr(), out_doc_start.data_ptr(), out_last_doc.data_ptr(), out_last_mod.data_ptr(),
            out_has_any.data_ptr(), out_last_k.data_ptr(), out_has_open.data_ptr(),
            out_open_k.data_ptr(), out_open_v.data_ptr(), out_open_m.data_ptr(), out_open_q.data_ptr(),
            out_open_start.data_ptr(), out_open_len.data_ptr(), out_open_doc.data_ptr(),
            out_prev_sk.data_ptr(), out_prev_sd.data_ptr(), out_has_ps.data_ptr(),
            out_pend_k.data_ptr(), out_pend_v.data_ptr(), out_pend_m.data_ptr(),
            out_pend_q.data_ptr(), out_pend_doc.data_ptr(), out_pend_end.data_ptr(),
            win_tok_b_open.data_ptr(), win_tok_closed_sid.data_ptr(),
            slot_dst_page_raw.data_ptr(), init_pend_dst_page.data_ptr(),
            alloc_counters.data_ptr(), stat_buf.data_ptr(),
        ]
        i32_vals = [
            B, W, H, s_base, p_base,
            int(unclosed_sids.size(-1)), int(lane_page_ids.size(-1)), state.page_cap,
            mut_meta["p_min"], mut_meta["p_max"],
            1 if mut_meta["enable_slot_comp"] else 0,
            1 if mut_meta["enable_l2_pages"] else 0,
            1 if mut_meta["use_adaptive_l2"] else 0,
            1 if mut_meta["record_stats"] else 0,
            1 if mut_meta["in_train_grad"] else 0,
            dtype_code,
        ]
        _launch_packed(fn, B * H, 1, 1, 32, 1, 1, stream_ptr, u64_vals, i32_vals)

        # Compact new_page first & free raw buffer BEFORE cloning new_slot to minimize peak spike!
        n_s, n_p = alloc_counters.tolist()
        n_s = int(n_s)
        n_p = int(n_p)
        new_page_kv = new_page_kv_raw[:n_p].clone() if n_p > 0 else torch.empty((0, 2 * dh), dtype=torch.float32, device=dev)
        new_page_m = new_page_m_raw[:n_p].clone() if n_p > 0 else torch.empty((0,), dtype=torch.float32, device=dev)
        del new_page_kv_raw, new_page_m_raw
        if n_s == 0:
            new_slot_kv = torch.empty((0, 2 * dh), dtype=torch.float32, device=dev)
            new_slot_m = torch.empty((0,), dtype=torch.float32, device=dev)
            slot_dst_page = torch.empty((0,), dtype=torch.int32, device=dev)
        elif n_s * 4 >= max_new_s * 3:
            new_slot_kv = new_slot_kv_raw[:n_s]
            new_slot_m = new_slot_m_raw[:n_s]
            slot_dst_page = slot_dst_page_raw[:n_s]
        else:
            new_slot_kv = new_slot_kv_raw[:n_s].clone()
            new_slot_m = new_slot_m_raw[:n_s].clone()
            slot_dst_page = slot_dst_page_raw[:n_s].clone()
        del new_slot_kv_raw, new_slot_m_raw, slot_dst_page_raw

        mut_meta["n_actual_s"] = n_s
        mut_meta["n_actual_p"] = n_p
        mut_meta["out_non_diff"] = (
            out_lane_pos, out_doc_start, out_last_doc, out_last_mod, out_has_any.bool(), out_last_k,
            out_has_open.bool(), out_open_q, out_open_start, out_open_len, out_open_doc,
            out_prev_sk, out_prev_sd, out_has_ps.bool(), out_pend_q, out_pend_doc, out_pend_end,
            win_open_disp, win_open_start, win_open_len, win_page_cnt, win_unclosed_cnt,
            win_doc_id, win_doc_start, stat_buf,
        )

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
            k_c, v_c, w_c, win_tok_b_open, win_tok_closed_sid,
            slot_dst_page, init_pend_dst_page,
            new_slot_kv, new_slot_m, new_page_kv, new_page_m,
            win_open_kv, win_open_m,
        )
        ctx.meta = (B, W, H, dh, n_s, n_p, dtype_code, k_win.dtype, v_win.dtype, w_eff_win.dtype)
        return (
            new_slot_kv, new_slot_m, new_page_kv, new_page_m,
            win_open_kv, win_open_m,
            out_open_k, out_open_v, out_open_m,
            out_pend_k, out_pend_v, out_pend_m,
        )

    @staticmethod
    def backward(
        ctx,
        d_new_slot_kv, d_new_slot_m, d_new_page_kv, d_new_page_m,
        d_win_open_kv, d_win_open_m,
        d_out_open_k, d_out_open_v, d_out_open_m,
        d_out_pend_k, d_out_pend_v, d_out_pend_m,
    ):
        (
            k_c, v_c, w_c, win_tok_b_open, win_tok_closed_sid,
            slot_dst_page, init_pend_dst_page,
            new_slot_kv, new_slot_m, new_page_kv, new_page_m,
            win_open_kv, win_open_m,
        ) = ctx.saved_tensors
        B, W, H, dh, n_s, n_p, dtype_code, k_dt, v_dt, w_dt = ctx.meta
        dev = k_c.device

        has_dslot = 1 if (n_s > 0 and (d_new_slot_kv is not None or d_new_slot_m is not None)) else 0
        dskv = torch.empty(0, dtype=torch.float32, device=dev) if not has_dslot else (torch.zeros_like(new_slot_kv) if d_new_slot_kv is None else d_new_slot_kv.float().contiguous())
        dsm = torch.empty(0, dtype=torch.float32, device=dev) if not has_dslot else (torch.zeros_like(new_slot_m) if d_new_slot_m is None else d_new_slot_m.float().contiguous())

        has_dpage = 1 if (n_p > 0 and (d_new_page_kv is not None or d_new_page_m is not None)) else 0
        dpkv = torch.empty(0, dtype=torch.float32, device=dev) if not has_dpage else (torch.zeros_like(new_page_kv) if d_new_page_kv is None else d_new_page_kv.float().contiguous())
        dpm = torch.empty(0, dtype=torch.float32, device=dev) if not has_dpage else (torch.zeros_like(new_page_m) if d_new_page_m is None else d_new_page_m.float().contiguous())

        has_dwopen = 1 if (d_win_open_kv is not None or d_win_open_m is not None) else 0
        dwokv = torch.empty(0, dtype=torch.float32, device=dev) if not has_dwopen else (torch.zeros(win_open_kv.shape, dtype=torch.float32, device=dev) if d_win_open_kv is None else d_win_open_kv.float().contiguous())
        dwom = torch.empty(0, dtype=torch.float32, device=dev) if not has_dwopen else (torch.zeros_like(win_open_m) if d_win_open_m is None else d_win_open_m.float().contiguous())

        has_dopen = 1 if (d_out_open_k is not None or d_out_open_v is not None or d_out_open_m is not None) else 0
        dok = torch.empty(0, dtype=torch.float32, device=dev) if not has_dopen else (torch.zeros((B, H, dh), dtype=torch.float32, device=dev) if d_out_open_k is None else d_out_open_k.float().contiguous())
        dov = torch.empty(0, dtype=torch.float32, device=dev) if not has_dopen else (torch.zeros((B, H, dh), dtype=torch.float32, device=dev) if d_out_open_v is None else d_out_open_v.float().contiguous())
        dom = torch.empty(0, dtype=torch.float32, device=dev) if not has_dopen else (torch.zeros((B, H), dtype=torch.float32, device=dev) if d_out_open_m is None else d_out_open_m.float().contiguous())

        has_dpend = 1 if (d_out_pend_k is not None or d_out_pend_v is not None or d_out_pend_m is not None) else 0
        dpk = torch.empty(0, dtype=torch.float32, device=dev) if not has_dpend else (torch.zeros((B, H, dh), dtype=torch.float32, device=dev) if d_out_pend_k is None else d_out_pend_k.float().contiguous())
        dpv = torch.empty(0, dtype=torch.float32, device=dev) if not has_dpend else (torch.zeros((B, H, dh), dtype=torch.float32, device=dev) if d_out_pend_v is None else d_out_pend_v.float().contiguous())
        dpm_st = torch.empty(0, dtype=torch.float32, device=dev) if not has_dpend else (torch.zeros((B, H), dtype=torch.float32, device=dev) if d_out_pend_m is None else d_out_pend_m.float().contiguous())

        dk_win = torch.empty_like(k_c)
        dv_win = torch.empty_like(v_c)
        dw_win = torch.empty_like(w_c)

        d_init_ok = torch.empty((B, H, dh), dtype=torch.float32, device=dev)
        d_init_ov = torch.empty((B, H, dh), dtype=torch.float32, device=dev)
        d_init_om = torch.empty((B, H), dtype=torch.float32, device=dev)
        d_init_pk = torch.empty((B, H, dh), dtype=torch.float32, device=dev)
        d_init_pv = torch.empty((B, H, dh), dtype=torch.float32, device=dev)
        d_init_pm = torch.empty((B, H), dtype=torch.float32, device=dev)

        maj, min_ = _rt.device_cap(dev)
        mod = _get_pyr_kernels(dh, maj, min_)
        fn = mod["funcs"]["stream_pyr_ingest_window_bwd_kernel"]
        stream_ptr = _rt.current_stream_ptr(dev)

        u64_vals = [
            k_c.data_ptr(), v_c.data_ptr(), w_c.data_ptr(),
            win_tok_b_open.data_ptr(), win_tok_closed_sid.data_ptr(),
            int(slot_dst_page.data_ptr()) if n_s > 0 else 0,
            init_pend_dst_page.data_ptr(),
            int(new_slot_kv.data_ptr()) if n_s > 0 else 0,
            int(new_slot_m.data_ptr()) if n_s > 0 else 0,
            int(new_page_kv.data_ptr()) if n_p > 0 else 0,
            int(new_page_m.data_ptr()) if n_p > 0 else 0,
            win_open_kv.data_ptr(), win_open_m.data_ptr(),
            int(dskv.data_ptr()) if has_dslot else 0, int(dsm.data_ptr()) if has_dslot else 0,
            int(dpkv.data_ptr()) if has_dpage else 0, int(dpm.data_ptr()) if has_dpage else 0,
            int(dwokv.data_ptr()) if has_dwopen else 0, int(dwom.data_ptr()) if has_dwopen else 0,
            int(dok.data_ptr()) if has_dopen else 0, int(dov.data_ptr()) if has_dopen else 0, int(dom.data_ptr()) if has_dopen else 0,
            int(dpk.data_ptr()) if has_dpend else 0, int(dpv.data_ptr()) if has_dpend else 0, int(dpm_st.data_ptr()) if has_dpend else 0,
            dk_win.data_ptr(), dv_win.data_ptr(), dw_win.data_ptr(),
            d_init_ok.data_ptr(), d_init_ov.data_ptr(), d_init_om.data_ptr(),
            d_init_pk.data_ptr(), d_init_pv.data_ptr(), d_init_pm.data_ptr(),
        ]
        i32_vals = [
            B, W, H, has_dslot, has_dpage, has_dwopen, has_dopen, has_dpend, dtype_code,
        ]
        _launch_packed(fn, B * H, 1, 1, 32, 1, 1, stream_ptr, u64_vals, i32_vals)

        return (
            dk_win if k_dt == k_c.dtype else dk_win.to(dtype=k_dt),
            dv_win if v_dt == v_c.dtype else dv_win.to(dtype=v_dt),
            dw_win if w_dt == torch.float32 else dw_win.to(dtype=w_dt),
            d_init_ok if ctx.needs_input_grad[3] else None,
            d_init_ov if ctx.needs_input_grad[4] else None,
            d_init_om if ctx.needs_input_grad[5] else None,
            d_init_pk if ctx.needs_input_grad[6] else None,
            d_init_pv if ctx.needs_input_grad[7] else None,
            d_init_pm if ctx.needs_input_grad[8] else None,
            None, None, None, None, None, None,
        )


class _StreamPyrCoarseAttendNVRTCFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        sink_sigma: torch.Tensor,
        ssmax_gamma: torch.Tensor,
        beta0: torch.Tensor,
        beta1: torch.Tensor,
        open_k_arg: torch.Tensor,       # open_k_sum [B,H,dh] (frontier) OR q_open_kv [N_q,H,2*dh] (qpos)
        open_v_arg: torch.Tensor,       # open_v_sum [B,H,dh] (frontier) OR empty (qpos)
        open_m_arg: torch.Tensor,       # open_m [B,H] (frontier) OR q_open_m [N_q,H] (qpos)
        win_slot_kv: torch.Tensor,
        win_slot_m: torch.Tensor,
        win_page_kv: torch.Tensor,
        win_page_m: torch.Tensor,
        lanes: torch.Tensor,
        q_cur_pos: torch.Tensor,        # [N_q] int64
        q_n_vis: torch.Tensor,          # [N_q] int64
        q_doc: torch.Tensor,            # [N_q] int32
        q_has_tok: torch.Tensor,        # [N_q] uint8
        q_local_t: torch.Tensor | None, # [N_q] int32 (qpos) or None (frontier)
        q_open_disp: torch.Tensor | None,
        q_open_start: torch.Tensor | None,
        q_open_len: torch.Tensor | None,
        tau_bw_1d: torch.Tensor,
        state: "RollingSlotPyramidState",
        enable_l2_gate: bool,
        enable_raw_exp: bool,
        raw_local_win: int,
        raw_hist_cap_est: int,
        w_l0: float,
        qpos_mode: int = 0,             # 0=frontier, 1=gathered q_open_kv, 2=direct win_open_kv[b,t,h]
    ):
        N_q, H, dh = q.shape
        dev = q.device
        dtype_code = _dtype_to_code(q.dtype)
        use_qpos = int(qpos_mode)

        q_c = q if q.is_contiguous() else q.contiguous()
        sink_c = sink_sigma.float().contiguous()
        ss_c = ssmax_gamma.float().contiguous()
        b0_c = beta0.float().contiguous()
        b1_c = beta1.float().contiguous()
        if use_qpos:
            ok_c = open_k_arg if open_k_arg.is_contiguous() else open_k_arg.contiguous()
            open_dtype_code = _dtype_to_code(ok_c.dtype)
            ov_c = torch.empty(0, dtype=torch.float32, device=dev)
        else:
            ok_c = open_k_arg.float().contiguous()
            open_dtype_code = 0
            ov_c = open_v_arg.float().contiguous()
        om_c = open_m_arg.float().contiguous()
        wskv_c = win_slot_kv.float().contiguous()
        wsm_c = win_slot_m.float().contiguous()
        wpkv_c = win_page_kv.float().contiguous()
        wpm_c = win_page_m.float().contiguous()
        lanes_c = lanes.to(device=dev, dtype=torch.int64).contiguous()
        qpos_c = q_cur_pos.to(device=dev, dtype=torch.int64).contiguous()
        qnvis_c = q_n_vis.to(device=dev, dtype=torch.int64).contiguous()
        qdoc_c = q_doc.to(device=dev, dtype=torch.int32).contiguous()
        qht_c = q_has_tok.to(device=dev, dtype=torch.uint8).contiguous()

        if use_qpos:
            assert q_local_t is not None and q_open_disp is not None and q_open_start is not None and q_open_len is not None
            assert state.win_page_cnt is not None and state.win_unclosed_cnt is not None
            qlt_c = q_local_t.to(device=dev, dtype=torch.int32).contiguous()
            oq_arg = q_open_disp.float().contiguous()
            ost_arg = q_open_start.to(device=dev, dtype=torch.int64).contiguous()
            oln_arg = q_open_len.to(device=dev, dtype=torch.int32).contiguous()
            odoc_arg = oln_arg
            has_open_u8 = torch.empty(0, dtype=torch.uint8, device=dev)
            wpc_c = state.win_page_cnt
            wuc_c = state.win_unclosed_cnt
            W_win = int(state.win_len)
        else:
            qlt_c = torch.empty(0, dtype=torch.int32, device=dev)
            oq_arg = state.open_q_sum
            ost_arg = state.open_start
            oln_arg = state.open_len
            odoc_arg = state.open_doc
            has_open_u8 = state.has_open.to(dtype=torch.uint8).contiguous()
            wpc_c = torch.empty(0, dtype=torch.int32, device=dev)
            wuc_c = torch.empty(0, dtype=torch.int32, device=dev)
            W_win = 0

        o_out = torch.empty((N_q, H, dh), dtype=torch.float32, device=dev)
        lse_out = torch.empty((N_q, H), dtype=torch.float32, device=dev)
        want_fetch_u8 = torch.empty((N_q, H), dtype=torch.uint8, device=dev)
        voi_out = torch.empty((N_q, H), dtype=torch.float32, device=dev)
        bw_out = torch.empty((N_q, H), dtype=torch.float32, device=dev)
        top_p_out = torch.empty((N_q, H, 4), dtype=torch.int32, device=dev)
        top_starts = torch.empty((N_q, H, 4), dtype=torch.int64, device=dev)
        top_lens = torch.empty((N_q, H, 4), dtype=torch.int32, device=dev)
        top_alpha = torch.empty((N_q, H, 4), dtype=torch.float32, device=dev)
        top_sids = torch.empty((N_q, H, 4), dtype=torch.int32, device=dev)

        n_hs = state.n_hist_slots
        n_hp = state.n_hist_pages
        U_cap = int(state.unclosed_sids.size(-1))
        P_lane_cap = int(state.lane_page_ids.size(-1))

        maj, min_ = _rt.device_cap(dev)
        mod = _get_pyr_kernels(dh, maj, min_)
        fn = mod["funcs"]["stream_pyr_coarse_fwd_kernel"]
        stream_ptr = _rt.current_stream_ptr(dev)

        u64_vals = [
            q_c.data_ptr(), lanes_c.data_ptr(), qpos_c.data_ptr(), qnvis_c.data_ptr(),
            qdoc_c.data_ptr(), qht_c.data_ptr(),
            int(qlt_c.data_ptr()) if use_qpos else 0,
            sink_c.data_ptr(), ss_c.data_ptr(), b0_c.data_ptr(), b1_c.data_ptr(), tau_bw_1d.data_ptr(),
            int(has_open_u8.data_ptr()) if not use_qpos else 0,
            ok_c.data_ptr(),
            int(ov_c.data_ptr()) if not use_qpos else 0,
            om_c.data_ptr(), oq_arg.data_ptr(), ost_arg.data_ptr(), oln_arg.data_ptr(), odoc_arg.data_ptr(),
            state.unclosed_sids.data_ptr(), state.unclosed_cnt.data_ptr(),
            state.lane_page_ids.data_ptr(), state.lane_page_cnt.data_ptr(),
            int(wpc_c.data_ptr()) if use_qpos else 0,
            int(wuc_c.data_ptr()) if use_qpos else 0,
            state.hist_slot_kv.data_ptr(), state.hist_slot_m.data_ptr(),
            wskv_c.data_ptr(), wsm_c.data_ptr(),
            state.slot_disp_buf.data_ptr(), state.slot_start_buf.data_ptr(),
            state.slot_len_buf.data_ptr(), state.slot_doc_buf.data_ptr(),
            state.hist_page_kv.data_ptr(), state.hist_page_m.data_ptr(),
            wpkv_c.data_ptr(), wpm_c.data_ptr(),
            state.page_disp_buf.data_ptr(), state.page_doc_buf.data_ptr(),
            state.page_slot_cnt_buf.data_ptr(), state.page_member_sids_buf.data_ptr(),
            o_out.data_ptr(), lse_out.data_ptr(), want_fetch_u8.data_ptr(), voi_out.data_ptr(),
            bw_out.data_ptr(), top_p_out.data_ptr(), top_starts.data_ptr(), top_lens.data_ptr(),
            top_alpha.data_ptr(), top_sids.data_ptr(),
        ]
        i32_vals = [
            N_q, H, W_win, n_hs, n_hp, U_cap, P_lane_cap, state.page_cap,
            1 if enable_l2_gate else 0, 1 if enable_raw_exp else 0,
            int(raw_local_win), int(raw_hist_cap_est), use_qpos, open_dtype_code,
        ]
        _launch_packed(fn, N_q * H, 1, 1, 32, 1, 1, stream_ptr, u64_vals, i32_vals, (float(w_l0),), (dtype_code,))

        ctx.save_for_backward(
            q_c, o_out, lse_out, want_fetch_u8, top_p_out, top_sids, top_lens,
            lanes_c, qnvis_c, qdoc_c, qht_c, qlt_c,
            sink_c, ss_c, b0_c, b1_c,
            ok_c, ov_c, om_c, wskv_c, wsm_c, wpkv_c, wpm_c,
            has_open_u8, oq_arg, odoc_arg,
            state.unclosed_sids, state.unclosed_cnt, state.lane_page_ids, state.lane_page_cnt,
            wpc_c, wuc_c,
            state.hist_slot_kv, state.hist_slot_m,
            state.hist_page_kv, state.hist_page_m,
        )
        ctx.arena_bufs = (
            state.slot_disp_buf, state.slot_doc_buf,
            state.page_doc_buf, state.page_slot_cnt_buf, state.page_member_sids_buf,
        )
        ctx.set_materialize_grads(False)
        if enable_raw_exp:
            ctx.mark_non_differentiable(want_fetch_u8, voi_out, bw_out, top_starts, top_lens)
        else:
            ctx.mark_non_differentiable(want_fetch_u8, voi_out, bw_out, top_starts, top_lens, top_alpha)
        ctx.meta = (
            N_q, H, dh, W_win, n_hs, n_hp, U_cap, P_lane_cap, state.page_cap,
            bool(enable_l2_gate), bool(enable_raw_exp), use_qpos, open_dtype_code, dtype_code, q.dtype,
            sink_sigma.dtype, ssmax_gamma.dtype, beta0.dtype, beta1.dtype, open_k_arg.dtype,
        )
        return o_out, want_fetch_u8, voi_out, bw_out, top_starts, top_lens, top_alpha

    @staticmethod
    def backward(ctx, do_out, _dwf, _dvoi, _dbw, _dst, _dln, d_top_alpha):
        (
            q_c, o_out, lse_out, want_fetch_u8, top_p_out, top_sids, top_lens,
            lanes_c, qnvis_c, qdoc_c, qht_c, qlt_c,
            sink_c, ss_c, b0_c, b1_c,
            ok_c, ov_c, om_c, wskv_c, wsm_c, wpkv_c, wpm_c,
            has_open_u8, oq_arg, odoc_arg,
            unclosed_sids, unclosed_cnt, lane_page_ids, lane_page_cnt,
            wpc_c, wuc_c,
            hist_slot_kv, hist_slot_m,
            hist_page_kv, hist_page_m,
        ) = ctx.saved_tensors
        (
            slot_disp_buf, slot_doc_buf,
            page_doc_buf, page_slot_cnt_buf, page_member_sids_buf,
        ) = ctx.arena_bufs
        (
            N_q, H, dh, W_win, n_hs, n_hp, U_cap, P_lane_cap, page_cap,
            enable_l2_gate, enable_raw_exp, use_qpos, open_dtype_code, dtype_code, q_dt,
            sink_dt, ss_dt, b0_dt, b1_dt, ok_dt,
        ) = ctx.meta
        dev = q_c.device

        do_c = torch.zeros_like(o_out) if do_out is None else do_out.float().contiguous()
        has_d_alpha = 1 if (enable_raw_exp and d_top_alpha is not None) else 0
        dal_c = torch.empty(0, dtype=torch.float32, device=dev) if not has_d_alpha else d_top_alpha.float().contiguous()

        dq_out = torch.empty_like(q_c)
        d_sink = torch.zeros((H,), dtype=torch.float32, device=dev)
        d_ss = torch.zeros((H,), dtype=torch.float32, device=dev)
        d_b0 = torch.zeros((H,), dtype=torch.float32, device=dev)
        d_b1 = torch.zeros((H,), dtype=torch.float32, device=dev)
        if use_qpos == 1:
            d_ok = torch.empty(ok_c.shape, dtype=torch.float32, device=dev)
            d_ov = torch.empty(0, dtype=torch.float32, device=dev)
            d_om = torch.empty_like(om_c)
        elif use_qpos == 2:
            d_ok = torch.zeros(ok_c.shape, dtype=torch.float32, device=dev)
            d_ov = torch.empty(0, dtype=torch.float32, device=dev)
            d_om = torch.zeros_like(om_c)
        else:
            d_ok = torch.zeros_like(ok_c)
            d_ov = torch.zeros_like(ov_c)
            d_om = torch.zeros_like(om_c)
        has_win_s = 1 if (wskv_c.size(0) > 0 and (ctx.needs_input_grad[8] or ctx.needs_input_grad[9])) else 0
        has_win_p = 1 if (wpkv_c.size(0) > 0 and (ctx.needs_input_grad[10] or ctx.needs_input_grad[11])) else 0
        d_wskv = torch.zeros_like(wskv_c) if has_win_s else torch.empty(0, dtype=torch.float32, device=dev)
        d_wsm = torch.zeros_like(wsm_c) if has_win_s else torch.empty(0, dtype=torch.float32, device=dev)
        d_wpkv = torch.zeros_like(wpkv_c) if has_win_p else torch.empty(0, dtype=torch.float32, device=dev)
        d_wpm = torch.zeros_like(wpm_c) if has_win_p else torch.empty(0, dtype=torch.float32, device=dev)

        maj, min_ = _rt.device_cap(dev)
        mod = _get_pyr_kernels(dh, maj, min_)
        fn = mod["funcs"]["stream_pyr_coarse_bwd_kernel"]
        stream_ptr = _rt.current_stream_ptr(dev)

        u64_vals = [
            q_c.data_ptr(), o_out.data_ptr(), lse_out.data_ptr(), want_fetch_u8.data_ptr(),
            top_p_out.data_ptr(), top_sids.data_ptr(), top_lens.data_ptr(),
            do_c.data_ptr(), int(dal_c.data_ptr()) if has_d_alpha else 0,
            lanes_c.data_ptr(), qnvis_c.data_ptr(), qdoc_c.data_ptr(), qht_c.data_ptr(),
            int(qlt_c.data_ptr()) if use_qpos else 0,
            sink_c.data_ptr(), ss_c.data_ptr(), b0_c.data_ptr(), b1_c.data_ptr(),
            int(has_open_u8.data_ptr()) if not use_qpos else 0,
            ok_c.data_ptr(),
            int(ov_c.data_ptr()) if not use_qpos else 0,
            om_c.data_ptr(), oq_arg.data_ptr(), odoc_arg.data_ptr(),
            unclosed_sids.data_ptr(), unclosed_cnt.data_ptr(), lane_page_ids.data_ptr(), lane_page_cnt.data_ptr(),
            int(wpc_c.data_ptr()) if use_qpos else 0,
            int(wuc_c.data_ptr()) if use_qpos else 0,
            hist_slot_kv.data_ptr(), hist_slot_m.data_ptr(), wskv_c.data_ptr(), wsm_c.data_ptr(),
            slot_disp_buf.data_ptr(), slot_doc_buf.data_ptr(),
            hist_page_kv.data_ptr(), hist_page_m.data_ptr(), wpkv_c.data_ptr(), wpm_c.data_ptr(),
            page_doc_buf.data_ptr(), page_slot_cnt_buf.data_ptr(), page_member_sids_buf.data_ptr(),
            dq_out.data_ptr(), d_sink.data_ptr(), d_ss.data_ptr(), d_b0.data_ptr(), d_b1.data_ptr(),
            d_ok.data_ptr(),
            int(d_ov.data_ptr()) if not use_qpos else 0,
            d_om.data_ptr(),
            int(d_wskv.data_ptr()) if has_win_s else 0, int(d_wsm.data_ptr()) if has_win_s else 0,
            int(d_wpkv.data_ptr()) if has_win_p else 0, int(d_wpm.data_ptr()) if has_win_p else 0,
        ]
        i32_vals = [
            N_q, H, W_win, n_hs, n_hp, U_cap, P_lane_cap, page_cap,
            1 if enable_l2_gate else 0, has_d_alpha, has_win_s, has_win_p,
            use_qpos, open_dtype_code, dtype_code,
        ]
        _launch_packed(fn, N_q * H, 1, 1, 32, 1, 1, stream_ptr, u64_vals, i32_vals)

        return (
            (dq_out if q_dt == q_c.dtype else dq_out.to(dtype=q_dt)) if ctx.needs_input_grad[0] else None,
            (d_sink if sink_dt == torch.float32 else d_sink.to(dtype=sink_dt)) if ctx.needs_input_grad[1] else None,
            (d_ss if ss_dt == torch.float32 else d_ss.to(dtype=ss_dt)) if ctx.needs_input_grad[2] else None,
            (d_b0 if b0_dt == torch.float32 else d_b0.to(dtype=b0_dt)) if (has_d_alpha and ctx.needs_input_grad[3]) else None,
            (d_b1 if b1_dt == torch.float32 else d_b1.to(dtype=b1_dt)) if (has_d_alpha and ctx.needs_input_grad[4]) else None,
            (d_ok if ok_dt == torch.float32 else d_ok.to(dtype=ok_dt)) if ctx.needs_input_grad[5] else None,
            (d_ov if (not use_qpos and ctx.needs_input_grad[6]) else None),
            d_om if ctx.needs_input_grad[7] else None,
            d_wskv if (has_win_s and ctx.needs_input_grad[8]) else None,
            d_wsm if (has_win_s and ctx.needs_input_grad[9]) else None,
            d_wpkv if (has_win_p and ctx.needs_input_grad[10]) else None,
            d_wpm if (has_win_p and ctx.needs_input_grad[11]) else None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


class _StreamPyrRawAttendNVRTCFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        theta_raw: torch.Tensor,
        win_raw_kv: torch.Tensor,
        top_alpha: torch.Tensor,
        want_fetch_u8: torch.Tensor,
        top_starts: torch.Tensor,
        top_lens: torch.Tensor,
        lanes: torch.Tensor,
        q_cur_pos: torch.Tensor,
        q_doc: torch.Tensor,
        q_has_tok: torch.Tensor,
        state: "RollingSlotPyramidState",
        W_loc: int,
        hist_cap: int,
        lambda_route: float,
    ):
        N_q, H, dh = q_raw.shape
        dev = q_raw.device
        raw_dt = state.compute_dtype
        raw_dtype_code = _dtype_to_code(raw_dt)

        qr_c = q_raw.float().contiguous()
        th_c = theta_raw.float().contiguous()
        wrkv_c = win_raw_kv if (win_raw_kv.dtype == raw_dt and win_raw_kv.is_contiguous()) else win_raw_kv.to(dtype=raw_dt).contiguous()
        al_c = top_alpha.float().contiguous()
        wf_c = want_fetch_u8.contiguous()
        st_c = top_starts.contiguous()
        ln_c = top_lens.contiguous()
        lanes_c = lanes.to(device=dev, dtype=torch.int64).contiguous()
        qpos_c = q_cur_pos.to(device=dev, dtype=torch.int64).contiguous()
        qdoc_c = q_doc.to(device=dev, dtype=torch.int32).contiguous()
        qht_c = q_has_tok.to(device=dev, dtype=torch.uint8).contiguous()

        o_raw = torch.empty((N_q, H, dh), dtype=torch.float32, device=dev)
        lse_raw = torch.empty((N_q, H), dtype=torch.float32, device=dev)
        n_hr = state.n_hist_raw

        maj, min_ = _rt.device_cap(dev)
        mod = _get_pyr_kernels(dh, maj, min_)
        fn = mod["funcs"]["stream_pyr_raw_fwd_kernel"]
        stream_ptr = _rt.current_stream_ptr(dev)

        _rt.launch_args(
            fn, (N_q * H, 1, 1), (32, 1, 1), stream_ptr,
            (
                ("u64", qr_c.data_ptr()), ("u64", lanes_c.data_ptr()), ("u64", th_c.data_ptr()),
                ("u64", wf_c.data_ptr()), ("u64", st_c.data_ptr()), ("u64", ln_c.data_ptr()),
                ("u64", qpos_c.data_ptr()), ("u64", qdoc_c.data_ptr()), ("u64", qht_c.data_ptr()),
                ("u64", state.lane_raw_ids.data_ptr()), ("u64", state.lane_raw_docs.data_ptr()),
                ("u64", state.lane_raw_pos.data_ptr()),
                ("u64", state.hist_raw_kv.data_ptr()), ("u64", wrkv_c.data_ptr()),
                ("u64", o_raw.data_ptr()), ("u64", lse_raw.data_ptr()),
                ("i32", N_q), ("i32", H), ("i32", n_hr), ("i32", state.max_hist_tokens),
                ("i32", int(W_loc)), ("i32", int(hist_cap)), ("i32", raw_dtype_code),
            ),
        )

        ctx.save_for_backward(
            qr_c, o_raw, lse_raw, lanes_c, th_c, wf_c, st_c, ln_c, al_c,
            qpos_c, qdoc_c, qht_c,
            state.lane_raw_ids, state.lane_raw_docs, state.lane_raw_pos,
            state.hist_raw_kv, wrkv_c,
        )
        ctx.meta = (
            N_q, H, dh, n_hr, state.max_hist_tokens, int(W_loc), int(hist_cap),
            float(lambda_route), raw_dtype_code, theta_raw.dtype, win_raw_kv.dtype,
        )
        return o_raw

    @staticmethod
    def backward(ctx, do_raw):
        (
            qr_c, o_raw, lse_raw, lanes_c, th_c, wf_c, st_c, ln_c, al_c,
            qpos_c, qdoc_c, qht_c,
            lane_raw_ids, lane_raw_docs, lane_raw_pos,
            hist_raw_kv, wrkv_c,
        ) = ctx.saved_tensors
        N_q, H, dh, n_hr, M_hist, W_loc, hist_cap, lam, raw_dtype_code, th_dt, wr_dt = ctx.meta
        dev = qr_c.device

        dor_c = torch.zeros_like(o_raw) if do_raw is None else do_raw.float().contiguous()
        dq_raw = torch.empty_like(qr_c)
        d_th = torch.zeros((H,), dtype=torch.float32, device=dev)
        has_win_r = 1 if (wrkv_c.size(0) > 0 and ctx.needs_input_grad[2]) else 0
        d_wrkv = torch.zeros((wrkv_c.size(0), 2 * dh), dtype=torch.float32, device=dev) if has_win_r else torch.empty(0, dtype=torch.float32, device=dev)
        d_al = torch.empty((N_q, H, 4), dtype=torch.float32, device=dev)

        maj, min_ = _rt.device_cap(dev)
        mod = _get_pyr_kernels(dh, maj, min_)
        fn = mod["funcs"]["stream_pyr_raw_bwd_kernel"]
        stream_ptr = _rt.current_stream_ptr(dev)

        _rt.launch_args(
            fn, (N_q * H, 1, 1), (32, 1, 1), stream_ptr,
            (
                ("u64", qr_c.data_ptr()), ("u64", o_raw.data_ptr()), ("u64", lse_raw.data_ptr()),
                ("u64", dor_c.data_ptr()), ("u64", lanes_c.data_ptr()), ("u64", th_c.data_ptr()),
                ("u64", wf_c.data_ptr()), ("u64", st_c.data_ptr()), ("u64", ln_c.data_ptr()),
                ("u64", al_c.data_ptr()),
                ("u64", qpos_c.data_ptr()), ("u64", qdoc_c.data_ptr()), ("u64", qht_c.data_ptr()),
                ("u64", lane_raw_ids.data_ptr()), ("u64", lane_raw_docs.data_ptr()), ("u64", lane_raw_pos.data_ptr()),
                ("u64", hist_raw_kv.data_ptr()), ("u64", wrkv_c.data_ptr()),
                ("u64", dq_raw.data_ptr()), ("u64", d_th.data_ptr()),
                ("u64", int(d_wrkv.data_ptr()) if has_win_r else 0), ("u64", d_al.data_ptr()),
                ("i32", N_q), ("i32", H), ("i32", n_hr), ("i32", M_hist),
                ("i32", W_loc), ("i32", hist_cap), ("f32", lam),
                ("i32", has_win_r), ("i32", raw_dtype_code),
            ),
        )

        return (
            dq_raw if ctx.needs_input_grad[0] else None,
            (d_th if th_dt == torch.float32 else d_th.to(dtype=th_dt)) if ctx.needs_input_grad[1] else None,
            (d_wrkv if wr_dt == torch.float32 else d_wrkv.to(dtype=wr_dt)) if has_win_r else None,
            d_al if ctx.needs_input_grad[3] else None,
            None, None, None, None, None, None, None, None, None, None, None,
        )


# ---------------------------------------------------------------------------
# RollingSlotPyramidState
# ---------------------------------------------------------------------------

@dataclass
class RollingSlotPyramidState:
    """Persistent + current-window streaming state for `StreamingSlotPyramidV5`."""
    batch_size: int
    n_head: int
    head_dim: int
    d_raw_half: int
    max_hist_tokens: int
    page_size: int
    adaptive_pages: bool
    page_min_slots: int
    page_max_slots: int
    page_cap: int
    compute_dtype: torch.dtype

    lane_pos: torch.Tensor
    doc_start_pos: torch.Tensor
    last_doc_id: torch.Tensor
    last_mod_id: torch.Tensor
    has_any_token: torch.Tensor
    last_k: torch.Tensor

    has_open: torch.Tensor
    open_k_sum: torch.Tensor
    open_v_sum: torch.Tensor
    open_m: torch.Tensor
    open_q_sum: torch.Tensor
    open_start: torch.Tensor
    open_len: torch.Tensor
    open_doc: torch.Tensor

    hist_slot_kv: torch.Tensor
    hist_slot_m: torch.Tensor
    slot_disp_buf: torch.Tensor
    slot_start_buf: torch.Tensor
    slot_len_buf: torch.Tensor
    slot_doc_buf: torch.Tensor
    win_slot_kv_chunks: tuple[torch.Tensor, ...]
    win_slot_m_chunks: tuple[torch.Tensor, ...]
    n_win_slots: int

    prev_slot_k: torch.Tensor
    prev_slot_doc: torch.Tensor
    has_prev_slot: torch.Tensor

    unclosed_sids: torch.Tensor
    unclosed_cnt: torch.Tensor
    pending_k_sum: torch.Tensor
    pending_v_sum: torch.Tensor
    pending_m_sum: torch.Tensor
    pending_q_sum: torch.Tensor
    pending_doc: torch.Tensor
    pending_end_pos: torch.Tensor

    hist_page_kv: torch.Tensor
    hist_page_m: torch.Tensor
    page_disp_buf: torch.Tensor
    page_doc_buf: torch.Tensor
    page_slot_cnt_buf: torch.Tensor
    page_end_pos_buf: torch.Tensor
    page_member_sids_buf: torch.Tensor
    win_page_kv_chunks: tuple[torch.Tensor, ...]
    win_page_m_chunks: tuple[torch.Tensor, ...]
    n_win_pages: int
    lane_page_ids: torch.Tensor
    lane_page_cnt: torch.Tensor

    hist_raw_kv: torch.Tensor
    win_raw_kv_chunks: tuple[torch.Tensor, ...]
    n_win_raw: int
    lane_raw_ids: torch.Tensor
    lane_raw_docs: torch.Tensor
    lane_raw_pos: torch.Tensor

    max_lane_pages: int = 0
    max_unclosed_slots: int = 0
    max_page_slots: int = 0

    # Optional current-window causal snapshots populated by `ingest_window_batch`
    # (cleared to 0 / None on `detach_window` and `reset_lanes` -> 0 persistent overhead!)
    win_len: int = 0
    win_pos_start: torch.Tensor | None = None
    win_doc_id: torch.Tensor | None = None
    win_doc_start: torch.Tensor | None = None
    win_open_kv: torch.Tensor | None = None
    win_open_m: torch.Tensor | None = None
    win_open_disp: torch.Tensor | None = None
    win_open_start: torch.Tensor | None = None
    win_open_len: torch.Tensor | None = None
    win_page_cnt: torch.Tensor | None = None
    win_unclosed_cnt: torch.Tensor | None = None

    _cache_win_slot: tuple[torch.Tensor, torch.Tensor] | None = None
    _cache_win_page: tuple[torch.Tensor, torch.Tensor] | None = None
    _cache_win_raw: torch.Tensor | None = None

    @property
    def n_hist_slots(self) -> int:
        return int(self.hist_slot_kv.size(0))

    @property
    def n_total_slots(self) -> int:
        return int(self.hist_slot_kv.size(0)) + self.n_win_slots

    @property
    def n_hist_pages(self) -> int:
        return int(self.hist_page_kv.size(0))

    @property
    def n_total_pages(self) -> int:
        return int(self.hist_page_kv.size(0)) + self.n_win_pages

    @property
    def n_hist_raw(self) -> int:
        return int(self.hist_raw_kv.size(0))

    @property
    def n_total_raw(self) -> int:
        return int(self.hist_raw_kv.size(0)) + self.n_win_raw

    @property
    def slot_disp(self) -> torch.Tensor:
        return self.slot_disp_buf[:self.n_total_slots]

    @property
    def slot_start(self) -> torch.Tensor:
        return self.slot_start_buf[:self.n_total_slots]

    @property
    def slot_len(self) -> torch.Tensor:
        return self.slot_len_buf[:self.n_total_slots]

    @property
    def slot_doc(self) -> torch.Tensor:
        return self.slot_doc_buf[:self.n_total_slots]

    @property
    def page_disp(self) -> torch.Tensor:
        return self.page_disp_buf[:self.n_total_pages]

    @property
    def page_doc(self) -> torch.Tensor:
        return self.page_doc_buf[:self.n_total_pages]

    @property
    def page_slot_cnt(self) -> torch.Tensor:
        return self.page_slot_cnt_buf[:self.n_total_pages]

    @property
    def page_end_pos(self) -> torch.Tensor:
        return self.page_end_pos_buf[:self.n_total_pages]

    @property
    def page_member_sids(self) -> torch.Tensor:
        return self.page_member_sids_buf[:self.n_total_pages]

    def _get_win_slot_flat(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.n_win_slots == 0:
            return None, None
        if self._cache_win_slot is None:
            if len(self.win_slot_kv_chunks) == 1:
                self._cache_win_slot = (self.win_slot_kv_chunks[0], self.win_slot_m_chunks[0])
            else:
                self._cache_win_slot = (
                    torch.cat(self.win_slot_kv_chunks, dim=0),
                    torch.cat(self.win_slot_m_chunks, dim=0),
                )
        return self._cache_win_slot

    def _get_win_page_flat(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.n_win_pages == 0:
            return None, None
        if self._cache_win_page is None:
            if len(self.win_page_kv_chunks) == 1:
                self._cache_win_page = (self.win_page_kv_chunks[0], self.win_page_m_chunks[0])
            else:
                self._cache_win_page = (
                    torch.cat(self.win_page_kv_chunks, dim=0),
                    torch.cat(self.win_page_m_chunks, dim=0),
                )
        return self._cache_win_page

    def _get_win_raw_flat(self) -> torch.Tensor | None:
        if self.n_win_raw == 0:
            return None
        if self._cache_win_raw is None:
            if len(self.win_raw_kv_chunks) == 1:
                self._cache_win_raw = self.win_raw_kv_chunks[0]
            else:
                self._cache_win_raw = torch.cat(self.win_raw_kv_chunks, dim=0)
        return self._cache_win_raw


# ---------------------------------------------------------------------------
# StreamingSlotPyramidV5
# ---------------------------------------------------------------------------

class StreamingSlotPyramidV5(nn.Module):
    """Streaming 3-tier Slot Pyramid wrapper over existing `SlotPyramidAttentionV4` + `w_raw_mqa` + `k_raw_norm`.

    Holds non-owning references to `slot_attn`, `w_raw_mqa`, and `k_raw_norm` (accessible via
    `self.slot_attn`, `self.w_raw_mqa`, `self.k_raw_norm`) so embedding this module inside a model
    adds ZERO duplicate learnable weights and ZERO duplicate `state_dict()` keys.
    """

    def __init__(
        self,
        slot_attn: SlotPyramidAttentionV4,
        w_raw_mqa: BF16Linear,
        k_raw_norm: AnchorRMSNorm,
        max_hist_tokens: int = 4096,
    ):
        super().__init__()
        if int(max_hist_tokens) < 1:
            raise ValueError(f"max_hist_tokens must be >= 1, got {max_hist_tokens}")
        self._wrapped_refs: tuple[SlotPyramidAttentionV4, BF16Linear, AnchorRMSNorm] = (
            slot_attn,
            w_raw_mqa,
            k_raw_norm,
        )
        self.max_hist_tokens = int(max_hist_tokens)

    @property
    def slot_attn(self) -> SlotPyramidAttentionV4:
        return self._wrapped_refs[0]

    @property
    def w_raw_mqa(self) -> BF16Linear:
        return self._wrapped_refs[1]

    @property
    def k_raw_norm(self) -> AnchorRMSNorm:
        return self._wrapped_refs[2]

    def _can_use_nvrtc(self, dev: torch.device, dtype: torch.dtype) -> bool:
        sa = self.slot_attn
        return (
            dev.type == "cuda"
            and int(sa.head_dim) in (64, 128)
            and int(sa.d_raw) == 2 * int(sa.head_dim)
            and int(sa.l2_top_pages) == 4
            and int(sa.raw_top_slots) == 4
            and dtype in (torch.float32, torch.bfloat16, torch.float16)
            and _rt.nvrtc_available()
        )

    def empty_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> RollingSlotPyramidState:
        B = int(batch_size)
        dev = torch.device(device)
        sa = self.slot_attn
        H = int(sa.n_head)
        dh = int(sa.head_dim)
        d_raw_half = int(sa.d_raw) // 2
        M_hist = int(self.max_hist_tokens)
        p_sz = int(sa.l2_page_size)
        p_min = int(sa.l2_page_min_slots)
        p_max = int(sa.l2_page_max_slots)
        page_cap = max(p_sz, p_max)
        init_p_cap = max(64, (M_hist + max(p_min, 1) - 1) // max(p_min, 1) + 64)
        init_s_arena = max(512, B * H * 8)
        init_p_arena = max(256, B * H * 2)

        return RollingSlotPyramidState(
            batch_size=B,
            n_head=H,
            head_dim=dh,
            d_raw_half=d_raw_half,
            max_hist_tokens=M_hist,
            page_size=p_sz,
            adaptive_pages=bool(sa.enable_adaptive_l2_pages),
            page_min_slots=p_min,
            page_max_slots=p_max,
            page_cap=page_cap,
            compute_dtype=dtype,
            lane_pos=torch.zeros((B,), dtype=torch.int64, device=dev),
            doc_start_pos=torch.zeros((B,), dtype=torch.int64, device=dev),
            last_doc_id=torch.full((B,), -1, dtype=torch.int32, device=dev),
            last_mod_id=torch.full((B,), -1, dtype=torch.int32, device=dev),
            has_any_token=torch.zeros((B,), dtype=torch.bool, device=dev),
            last_k=torch.zeros((B, H, dh), dtype=torch.float32, device=dev),
            has_open=torch.zeros((B, H), dtype=torch.bool, device=dev),
            open_k_sum=torch.zeros((B, H, dh), dtype=torch.float32, device=dev),
            open_v_sum=torch.zeros((B, H, dh), dtype=torch.float32, device=dev),
            open_m=torch.zeros((B, H), dtype=torch.float32, device=dev),
            open_q_sum=torch.zeros((B, H), dtype=torch.float32, device=dev),
            open_start=torch.zeros((B, H), dtype=torch.int64, device=dev),
            open_len=torch.zeros((B, H), dtype=torch.int32, device=dev),
            open_doc=torch.full((B, H), -1, dtype=torch.int32, device=dev),
            hist_slot_kv=torch.empty((0, 2 * dh), dtype=torch.float32, device=dev),
            hist_slot_m=torch.empty((0,), dtype=torch.float32, device=dev),
            slot_disp_buf=torch.zeros((init_s_arena,), dtype=torch.float32, device=dev),
            slot_start_buf=torch.zeros((init_s_arena,), dtype=torch.int64, device=dev),
            slot_len_buf=torch.zeros((init_s_arena,), dtype=torch.int32, device=dev),
            slot_doc_buf=torch.full((init_s_arena,), -1, dtype=torch.int32, device=dev),
            win_slot_kv_chunks=(),
            win_slot_m_chunks=(),
            n_win_slots=0,
            prev_slot_k=torch.zeros((B, H, dh), dtype=torch.float32, device=dev),
            prev_slot_doc=torch.full((B, H), -1, dtype=torch.int32, device=dev),
            has_prev_slot=torch.zeros((B, H), dtype=torch.bool, device=dev),
            unclosed_sids=torch.full((B, H, page_cap), -1, dtype=torch.int32, device=dev),
            unclosed_cnt=torch.zeros((B, H), dtype=torch.int32, device=dev),
            pending_k_sum=torch.zeros((B, H, dh), dtype=torch.float32, device=dev),
            pending_v_sum=torch.zeros((B, H, dh), dtype=torch.float32, device=dev),
            pending_m_sum=torch.zeros((B, H), dtype=torch.float32, device=dev),
            pending_q_sum=torch.zeros((B, H), dtype=torch.float32, device=dev),
            pending_doc=torch.full((B, H), -1, dtype=torch.int32, device=dev),
            pending_end_pos=torch.zeros((B, H), dtype=torch.int64, device=dev),
            hist_page_kv=torch.empty((0, 2 * dh), dtype=torch.float32, device=dev),
            hist_page_m=torch.empty((0,), dtype=torch.float32, device=dev),
            page_disp_buf=torch.zeros((init_p_arena,), dtype=torch.float32, device=dev),
            page_doc_buf=torch.full((init_p_arena,), -1, dtype=torch.int32, device=dev),
            page_slot_cnt_buf=torch.zeros((init_p_arena,), dtype=torch.int32, device=dev),
            page_end_pos_buf=torch.zeros((init_p_arena,), dtype=torch.int64, device=dev),
            page_member_sids_buf=torch.full((init_p_arena, page_cap), -1, dtype=torch.int32, device=dev),
            win_page_kv_chunks=(),
            win_page_m_chunks=(),
            n_win_pages=0,
            lane_page_ids=torch.full((B, H, init_p_cap), -1, dtype=torch.int32, device=dev),
            lane_page_cnt=torch.zeros((B, H), dtype=torch.int32, device=dev),
            hist_raw_kv=torch.empty((0, 2 * d_raw_half), dtype=dtype, device=dev),
            win_raw_kv_chunks=(),
            n_win_raw=0,
            lane_raw_ids=torch.full((B, M_hist), -1, dtype=torch.int32, device=dev),
            lane_raw_docs=torch.full((B, M_hist), -1, dtype=torch.int32, device=dev),
            lane_raw_pos=torch.full((B, M_hist), -1, dtype=torch.int64, device=dev),
            max_lane_pages=0,
            max_unclosed_slots=0,
            max_page_slots=0,
        )

    def reset_lanes(
        self,
        state: RollingSlotPyramidState,
        reset_lane_mask: torch.Tensor,
    ) -> RollingSlotPyramidState:
        """Reset only lanes where `reset_lane_mask[b] == True` (pure functional, zero sync)."""
        B = state.batch_size
        dev = state.lane_pos.device
        rm = reset_lane_mask.to(device=dev, dtype=torch.bool).reshape(B)
        keep_b = ~rm
        keep_bh = keep_b.unsqueeze(-1)
        keep_bhd = keep_bh.unsqueeze(-1)
        keep_bh1 = keep_bh.unsqueeze(-1)
        keep_bm = keep_b.unsqueeze(-1)

        z_i64 = state.lane_pos.new_zeros(())
        z_i32 = state.last_doc_id.new_zeros(())
        m1_i32 = state.last_doc_id.new_full((), -1)
        m1_i64 = state.lane_raw_pos.new_full((), -1)
        z_f32 = state.open_m.new_zeros(())

        return RollingSlotPyramidState(
            batch_size=state.batch_size,
            n_head=state.n_head,
            head_dim=state.head_dim,
            d_raw_half=state.d_raw_half,
            max_hist_tokens=state.max_hist_tokens,
            page_size=state.page_size,
            adaptive_pages=state.adaptive_pages,
            page_min_slots=state.page_min_slots,
            page_max_slots=state.page_max_slots,
            page_cap=state.page_cap,
            compute_dtype=state.compute_dtype,
            lane_pos=torch.where(keep_b, state.lane_pos, z_i64),
            doc_start_pos=torch.where(keep_b, state.doc_start_pos, z_i64),
            last_doc_id=torch.where(keep_b, state.last_doc_id, m1_i32),
            last_mod_id=torch.where(keep_b, state.last_mod_id, m1_i32),
            has_any_token=state.has_any_token & keep_b,
            last_k=torch.where(keep_bhd, state.last_k, z_f32),
            has_open=state.has_open & keep_bh,
            open_k_sum=torch.where(keep_bhd, state.open_k_sum, z_f32),
            open_v_sum=torch.where(keep_bhd, state.open_v_sum, z_f32),
            open_m=torch.where(keep_bh, state.open_m, z_f32),
            open_q_sum=torch.where(keep_bh, state.open_q_sum, z_f32),
            open_start=torch.where(keep_bh, state.open_start, z_i64),
            open_len=torch.where(keep_bh, state.open_len, z_i32),
            open_doc=torch.where(keep_bh, state.open_doc, m1_i32),
            hist_slot_kv=state.hist_slot_kv,
            hist_slot_m=state.hist_slot_m,
            slot_disp_buf=state.slot_disp_buf,
            slot_start_buf=state.slot_start_buf,
            slot_len_buf=state.slot_len_buf,
            slot_doc_buf=state.slot_doc_buf,
            win_slot_kv_chunks=state.win_slot_kv_chunks,
            win_slot_m_chunks=state.win_slot_m_chunks,
            n_win_slots=state.n_win_slots,
            prev_slot_k=torch.where(keep_bhd, state.prev_slot_k, z_f32),
            prev_slot_doc=torch.where(keep_bh, state.prev_slot_doc, m1_i32),
            has_prev_slot=state.has_prev_slot & keep_bh,
            unclosed_sids=torch.where(keep_bh1, state.unclosed_sids, m1_i32),
            unclosed_cnt=torch.where(keep_bh, state.unclosed_cnt, z_i32),
            pending_k_sum=torch.where(keep_bhd, state.pending_k_sum, z_f32),
            pending_v_sum=torch.where(keep_bhd, state.pending_v_sum, z_f32),
            pending_m_sum=torch.where(keep_bh, state.pending_m_sum, z_f32),
            pending_q_sum=torch.where(keep_bh, state.pending_q_sum, z_f32),
            pending_doc=torch.where(keep_bh, state.pending_doc, m1_i32),
            pending_end_pos=torch.where(keep_bh, state.pending_end_pos, z_i64),
            hist_page_kv=state.hist_page_kv,
            hist_page_m=state.hist_page_m,
            page_disp_buf=state.page_disp_buf,
            page_doc_buf=state.page_doc_buf,
            page_slot_cnt_buf=state.page_slot_cnt_buf,
            page_end_pos_buf=state.page_end_pos_buf,
            page_member_sids_buf=state.page_member_sids_buf,
            win_page_kv_chunks=state.win_page_kv_chunks,
            win_page_m_chunks=state.win_page_m_chunks,
            n_win_pages=state.n_win_pages,
            lane_page_ids=torch.where(keep_bh1, state.lane_page_ids, m1_i32),
            lane_page_cnt=torch.where(keep_bh, state.lane_page_cnt, z_i32),
            hist_raw_kv=state.hist_raw_kv,
            win_raw_kv_chunks=state.win_raw_kv_chunks,
            n_win_raw=state.n_win_raw,
            lane_raw_ids=torch.where(keep_bm, state.lane_raw_ids, m1_i32),
            lane_raw_docs=torch.where(keep_bm, state.lane_raw_docs, m1_i32),
            lane_raw_pos=torch.where(keep_bm, state.lane_raw_pos, m1_i64),
            max_lane_pages=state.max_lane_pages,
            max_unclosed_slots=state.max_unclosed_slots,
            max_page_slots=state.max_page_slots,
            _cache_win_slot=state._cache_win_slot,
            _cache_win_page=state._cache_win_page,
            _cache_win_raw=state._cache_win_raw,
        )

    def ingest_ragged(
        self,
        state: RollingSlotPyramidState,
        e_flat: torch.Tensor,
        eta_flat: torch.Tensor | None,
        doc_flat: torch.Tensor,
        mod_flat: torch.Tensor,
        lane_offsets: torch.Tensor,
        *,
        tau_cold: float | torch.Tensor = 1.0,
        tau_hot: float | torch.Tensor = 1.0,
        enable_slot_compression: bool = True,
        enable_raw_expand: bool = True,
        enable_l2_pages: bool = True,
        record_stats: bool = True,
        force_eager: bool = False,
    ) -> RollingSlotPyramidState:
        """Append ragged per-lane tokens into L0 raw buffer, L1 geometric slots, and L2 adaptive pages."""
        del eta_flat
        S_tot = int(e_flat.size(0))
        if S_tot == 0:
            return state

        sa = self.slot_attn
        B = state.batch_size
        H = state.n_head
        dh = state.head_dim
        d = int(sa.d_model)
        dev = e_flat.device
        in_train_grad = bool(sa.training and torch.is_grad_enabled())

        # 1. Coalesced flat projections for all S_tot tokens
        k_lin, v_lin = _run_stacked_linear_split(sa, "_stk_kv_bf16", sa._stk_kv_linears, e_flat, (d, d))
        k_flat = sa.k_norm(k_lin.view(S_tot, H, dh))
        v_flat = v_lin.view(S_tot, H, dh)
        x_norm = F.rms_norm(e_flat.float(), (d,), eps=1e-6)
        w_raw_flat = F.linear(x_norm, sa.w_w.weight.float(), sa.w_w.bias.float())
        w_eff_flat = torch.sigmoid(w_raw_flat).clamp_min(1e-6)

        doc_i32 = doc_flat.to(device=dev, dtype=torch.int32).contiguous()
        mod_i32 = mod_flat.to(device=dev, dtype=torch.int32).contiguous()
        lo_i32 = lane_offsets.to(device=dev, dtype=torch.int32).contiguous()
        if int(lo_i32.numel()) != B + 1:
            raise ValueError(f"lane_offsets must have length {B + 1}, got {int(lo_i32.numel())}")

        use_nvrtc = (not force_eager) and self._can_use_nvrtc(dev, k_flat.dtype)

        # 2. L0 raw buffer update
        win_raw_kv_chunks = list(state.win_raw_kv_chunks)
        n_win_raw = state.n_win_raw
        lane_raw_ids = state.lane_raw_ids
        lane_raw_docs = state.lane_raw_docs
        lane_raw_pos = state.lane_raw_pos

        if enable_raw_expand:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_flat)
            d_half = state.d_raw_half
            k_raw_flat = self.k_raw_norm(raw_kv[:, :d_half])
            v_raw_flat = raw_kv[:, d_half:]
            if k_raw_flat.dtype != state.compute_dtype:
                k_raw_flat = k_raw_flat.to(dtype=state.compute_dtype)
                v_raw_flat = v_raw_flat.to(dtype=state.compute_dtype)
            raw_base_id = state.n_total_raw
            win_raw_kv_chunks.append(torch.cat([k_raw_flat, v_raw_flat], dim=-1))
            n_win_raw += S_tot

            with torch.no_grad():
                lane_raw_ids = lane_raw_ids.clone()
                lane_raw_docs = lane_raw_docs.clone()
                lane_raw_pos = lane_raw_pos.clone()
                if use_nvrtc:
                    maj, min_ = _rt.device_cap(dev)
                    mod = _get_pyr_kernels(dh, maj, min_)
                    _rt.launch_args(
                        mod["funcs"]["stream_pyr_raw_ring_write_kernel"],
                        (B, 1, 1), (128, 1, 1), _rt.current_stream_ptr(dev),
                        (
                            ("u64", lo_i32.data_ptr()), ("u64", state.lane_pos.data_ptr()),
                            ("u64", doc_i32.data_ptr()),
                            ("u64", lane_raw_ids.data_ptr()), ("u64", lane_raw_docs.data_ptr()),
                            ("u64", lane_raw_pos.data_ptr()),
                            ("i32", B), ("i32", raw_base_id), ("i32", state.max_hist_tokens),
                        ),
                    )
                else:
                    lo_64 = lo_i32.to(dtype=torch.int64)
                    lens = lo_64[1:] - lo_64[:-1]
                    K_max_r = int(lens.max().item())
                    if K_max_r > 0:
                        M_hist = state.max_hist_tokens
                        ar_k = torch.arange(K_max_r, device=dev, dtype=torch.int64).unsqueeze(0)
                        v_st = ar_k < lens.unsqueeze(1)
                        f_ix = (lo_64[:-1].unsqueeze(1) + ar_k).clamp(0, S_tot - 1)
                        if K_max_r <= M_hist:
                            pos_m = state.lane_pos.unsqueeze(1) + ar_k
                            ring_m = pos_m % M_hist
                            rid_m = (raw_base_id + f_ix).to(dtype=torch.int32)
                            d_st = doc_i32[f_ix]
                            lane_raw_ids = lane_raw_ids.scatter(1, ring_m, torch.where(v_st, rid_m, torch.gather(lane_raw_ids, 1, ring_m)))
                            lane_raw_docs = lane_raw_docs.scatter(1, ring_m, torch.where(v_st, d_st, torch.gather(lane_raw_docs, 1, ring_m)))
                            lane_raw_pos = lane_raw_pos.scatter(1, ring_m, torch.where(v_st, pos_m, torch.gather(lane_raw_pos, 1, ring_m)))
                        else:
                            t_off = (lens - M_hist).clamp_min(0).unsqueeze(1) + torch.arange(M_hist, device=dev, dtype=torch.int64).unsqueeze(0)
                            vt = t_off < lens.unsqueeze(1)
                            ft = (lo_64[:-1].unsqueeze(1) + t_off).clamp(0, S_tot - 1)
                            pt = state.lane_pos.unsqueeze(1) + t_off
                            rt = pt % M_hist
                            lane_raw_ids = lane_raw_ids.scatter(1, rt, torch.where(vt, (raw_base_id + ft).to(dtype=torch.int32), torch.gather(lane_raw_ids, 1, rt)))
                            lane_raw_docs = lane_raw_docs.scatter(1, rt, torch.where(vt, doc_i32[ft], torch.gather(lane_raw_docs, 1, rt)))
                            lane_raw_pos = lane_raw_pos.scatter(1, rt, torch.where(vt, pt, torch.gather(lane_raw_pos, 1, rt)))

        sigma_k = sa.sigma_k().detach().float().view(1, H)
        sigma_slot = sa.sigma_slot().detach().float().view(1, H)
        thresh_cold_sq = (_prepare_tau_1d(tau_cold, H, dev) * sigma_k).square()
        thresh_hot_sq = (_prepare_tau_1d(tau_hot, H, dev) * sigma_slot).square()

        use_adaptive_l2 = bool(state.adaptive_pages)
        p_min = state.page_min_slots
        p_max = state.page_max_slots if use_adaptive_l2 else state.page_size
        page_cap = state.page_cap

        # 3. Fast NVRTC path (ZERO GPU-CPU sync, ZERO Python tau loop, 1 kernel launch!)
        if use_nvrtc:
            s_base = state.n_total_slots
            p_base = state.n_total_pages
            max_new_s = S_tot * H
            max_new_p = ((S_tot + B) * H) if enable_l2_pages else 1

            slot_disp_buf = _ensure_arena_cap(state.slot_disp_buf, s_base, s_base + max_new_s, fill_value=0.0)
            slot_start_buf = _ensure_arena_cap(state.slot_start_buf, s_base, s_base + max_new_s, fill_value=0)
            slot_len_buf = _ensure_arena_cap(state.slot_len_buf, s_base, s_base + max_new_s, fill_value=0)
            slot_doc_buf = _ensure_arena_cap(state.slot_doc_buf, s_base, s_base + max_new_s, fill_value=-1)
            # Ensure unused slots in [s_base : s_base + max_new_s) have clean sentinel metadata
            slot_doc_buf[s_base:s_base + max_new_s].fill_(-1)
            slot_len_buf[s_base:s_base + max_new_s].zero_()

            page_disp_buf = _ensure_arena_cap(state.page_disp_buf, p_base, p_base + max_new_p, fill_value=0.0)
            page_doc_buf = _ensure_arena_cap(state.page_doc_buf, p_base, p_base + max_new_p, fill_value=-1)
            page_slot_cnt_buf = _ensure_arena_cap(state.page_slot_cnt_buf, p_base, p_base + max_new_p, fill_value=0)
            page_end_pos_buf = _ensure_arena_cap(state.page_end_pos_buf, p_base, p_base + max_new_p, fill_value=0)
            page_member_sids_buf = _ensure_arena_cap(state.page_member_sids_buf, p_base, p_base + max_new_p, fill_value=-1)
            page_doc_buf[p_base:p_base + max_new_p].fill_(-1)
            page_slot_cnt_buf[p_base:p_base + max_new_p].zero_()

            need_u_cap = page_cap if enable_l2_pages else (state.max_unclosed_slots + S_tot + 1)
            unclosed_sids = _ensure_last_dim_cap(state.unclosed_sids, need_u_cap, fill_value=-1).clone()
            unclosed_cnt = state.unclosed_cnt.clone()
            need_p_cap = state.max_lane_pages + (S_tot + 1 if enable_l2_pages else 0) + 1
            lane_page_ids = _ensure_last_dim_cap(state.lane_page_ids, need_p_cap, fill_value=-1).clone()
            lane_page_cnt = state.lane_page_cnt.clone()

            mut_meta: dict[str, Any] = {
                "s_base": s_base,
                "p_base": p_base,
                "max_new_s": max_new_s,
                "max_new_p": max_new_p,
                "unclosed_sids": unclosed_sids,
                "unclosed_cnt": unclosed_cnt,
                "lane_page_ids": lane_page_ids,
                "lane_page_cnt": lane_page_cnt,
                "slot_disp_buf": slot_disp_buf,
                "slot_start_buf": slot_start_buf,
                "slot_len_buf": slot_len_buf,
                "slot_doc_buf": slot_doc_buf,
                "page_disp_buf": page_disp_buf,
                "page_doc_buf": page_doc_buf,
                "page_slot_cnt_buf": page_slot_cnt_buf,
                "page_end_pos_buf": page_end_pos_buf,
                "page_member_sids_buf": page_member_sids_buf,
                "p_min": p_min,
                "p_max": p_max,
                "enable_slot_comp": bool(enable_slot_compression),
                "enable_l2_pages": bool(enable_l2_pages),
                "use_adaptive_l2": bool(use_adaptive_l2),
                "record_stats": bool(record_stats),
                "in_train_grad": bool(in_train_grad),
            }

            (
                new_slot_kv, new_slot_m, new_page_kv, new_page_m,
                out_open_k, out_open_v, out_open_m,
                out_pend_k, out_pend_v, out_pend_m,
            ) = _StreamPyrIngestNVRTCFn.apply(
                k_flat, v_flat, w_eff_flat,
                state.open_k_sum, state.open_v_sum, state.open_m,
                state.pending_k_sum, state.pending_v_sum, state.pending_m_sum,
                doc_i32, mod_i32, lo_i32,
                thresh_cold_sq.reshape(H).contiguous(),
                thresh_hot_sq.reshape(H).contiguous(),
                state,
                mut_meta,
            )

            (
                out_lane_pos, out_doc_start, out_last_doc, out_last_mod, out_has_any, out_last_k,
                out_has_open, out_open_q, out_open_start, out_open_len, out_open_doc,
                out_prev_sk, out_prev_sd, out_has_ps, out_pend_q, out_pend_doc, out_pend_end,
                stat_buf,
            ) = mut_meta["out_non_diff"]

            win_slot_kv_chunks = (*state.win_slot_kv_chunks, new_slot_kv)
            win_slot_m_chunks = (*state.win_slot_m_chunks, new_slot_m)
            n_win_slots = state.n_win_slots + max_new_s
            n_total_slots = s_base + max_new_s

            if enable_l2_pages:
                win_page_kv_chunks = (*state.win_page_kv_chunks, new_page_kv)
                win_page_m_chunks = (*state.win_page_m_chunks, new_page_m)
                n_win_pages = state.n_win_pages + max_new_p
                n_total_pages = p_base + max_new_p
            else:
                win_page_kv_chunks = state.win_page_kv_chunks
                win_page_m_chunks = state.win_page_m_chunks
                n_win_pages = state.n_win_pages
                n_total_pages = p_base

            if record_stats:
                with torch.no_grad():
                    k_sq = stat_buf[0:H]
                    sl_sq = stat_buf[H:2 * H]
                    sl_cnt = stat_buf[2 * H:3 * H]
                    nf_hard = stat_buf[3 * H:4 * H]
                    k_cnt = stat_buf[4 * H + 0]
                    nf_cnt = stat_buf[4 * H + 1]
                    p_nf_cnt = stat_buf[4 * H + 2]
                    p_nf_hard = stat_buf[4 * H + 3]
                    if in_train_grad:
                        sa._step_k_step_sq_sum.add_(k_sq)
                        sa._step_k_step_cnt.add_(k_cnt)
                        sa._step_slot_step_sq_sum.add_(sl_sq)
                        sa._step_slot_step_cnt.add_(sl_cnt)
                        if enable_slot_compression:
                            sa._step_nonforced_cnt.add_(nf_cnt)
                            sa._step_nonforced_hard.add_(nf_hard)
                    has_nf = nf_cnt > 0.0
                    sa._last_hard_rate.copy_(
                        torch.where(has_nf, nf_hard.sum() / (float(H) * nf_cnt).clamp_min(1.0), sa._last_hard_rate)
                    )
                    sa._last_head_hard_rates.copy_(
                        torch.where(has_nf, nf_hard / nf_cnt.clamp_min(1.0), sa._last_head_hard_rates)
                    )
                    sa._last_tanh_sat_frac.zero_()
                    sa._last_ambig_frac.zero_()
                    if n_total_slots > 0:
                        sl_v = slot_len_buf[:n_total_slots]
                        sl_cnt_all = (sl_v >= 1).float().sum().clamp_min(1.0)
                        sa._last_slot_len1_frac.copy_((sl_v == 1).float().sum() / sl_cnt_all)
                        sa._last_slot_len_ge2_frac.copy_((sl_v >= 2).float().sum() / sl_cnt_all)
                    if enable_l2_pages:
                        if n_total_pages > 0:
                            pc_v = page_slot_cnt_buf[:n_total_pages]
                            pc_val = pc_v > 0
                            pc_cnt = pc_val.float().sum()
                            sa._last_avg_page_slots.copy_(
                                torch.where(pc_cnt > 0.0, (pc_v.float() * pc_val.float()).sum() / pc_cnt.clamp_min(1.0), sa._last_avg_page_slots)
                            )
                        sa._last_page_tanh_sat_frac.zero_()
                        call_tok_h = float(S_tot * H)
                        if use_adaptive_l2:
                            has_pnf = p_nf_cnt > 0.0
                            sa._last_page_rate.copy_(
                                torch.where(has_pnf, p_nf_hard / p_nf_cnt.clamp_min(1.0), sa._last_page_rate)
                            )
                            sa._last_hot_pages_per_tok.copy_(p_nf_hard / max(call_tok_h, 1.0))
                            if in_train_grad:
                                sa._step_page_nonforced_cnt.add_(p_nf_cnt)
                                sa._step_page_nonforced_hard.add_(p_nf_hard)
                                sa._step_page_tok_cnt.add_(call_tok_h)
                        elif n_total_pages > 0 and n_total_slots > 0:
                            live_p_f = (page_slot_cnt_buf[:n_total_pages] > 0).float().sum()
                            live_s_f = (slot_len_buf[:n_total_slots] >= 1).float().sum().clamp_min(1.0)
                            sa._last_page_rate.copy_(live_p_f / live_s_f)
                            sa._last_hot_pages_per_tok.copy_(live_p_f / max(call_tok_h, 1.0))

            return RollingSlotPyramidState(
                batch_size=state.batch_size,
                n_head=state.n_head,
                head_dim=state.head_dim,
                d_raw_half=state.d_raw_half,
                max_hist_tokens=state.max_hist_tokens,
                page_size=state.page_size,
                adaptive_pages=state.adaptive_pages,
                page_min_slots=state.page_min_slots,
                page_max_slots=state.page_max_slots,
                page_cap=state.page_cap,
                compute_dtype=state.compute_dtype,
                lane_pos=out_lane_pos,
                doc_start_pos=out_doc_start,
                last_doc_id=out_last_doc,
                last_mod_id=out_last_mod,
                has_any_token=out_has_any,
                last_k=out_last_k,
                has_open=out_has_open,
                open_k_sum=out_open_k,
                open_v_sum=out_open_v,
                open_m=out_open_m,
                open_q_sum=out_open_q,
                open_start=out_open_start,
                open_len=out_open_len,
                open_doc=out_open_doc,
                hist_slot_kv=state.hist_slot_kv,
                hist_slot_m=state.hist_slot_m,
                slot_disp_buf=slot_disp_buf,
                slot_start_buf=slot_start_buf,
                slot_len_buf=slot_len_buf,
                slot_doc_buf=slot_doc_buf,
                win_slot_kv_chunks=win_slot_kv_chunks,
                win_slot_m_chunks=win_slot_m_chunks,
                n_win_slots=n_win_slots,
                prev_slot_k=out_prev_sk,
                prev_slot_doc=out_prev_sd,
                has_prev_slot=out_has_ps,
                unclosed_sids=unclosed_sids,
                unclosed_cnt=unclosed_cnt,
                pending_k_sum=out_pend_k,
                pending_v_sum=out_pend_v,
                pending_m_sum=out_pend_m,
                pending_q_sum=out_pend_q,
                pending_doc=out_pend_doc,
                pending_end_pos=out_pend_end,
                hist_page_kv=state.hist_page_kv,
                hist_page_m=state.hist_page_m,
                page_disp_buf=page_disp_buf,
                page_doc_buf=page_doc_buf,
                page_slot_cnt_buf=page_slot_cnt_buf,
                page_end_pos_buf=page_end_pos_buf,
                page_member_sids_buf=page_member_sids_buf,
                win_page_kv_chunks=win_page_kv_chunks,
                win_page_m_chunks=win_page_m_chunks,
                n_win_pages=n_win_pages,
                lane_page_ids=lane_page_ids,
                lane_page_cnt=lane_page_cnt,
                hist_raw_kv=state.hist_raw_kv,
                win_raw_kv_chunks=tuple(win_raw_kv_chunks),
                n_win_raw=n_win_raw,
                lane_raw_ids=lane_raw_ids,
                lane_raw_docs=lane_raw_docs,
                lane_raw_pos=lane_raw_pos,
                max_lane_pages=min(int(lane_page_ids.size(-1)), state.max_lane_pages + S_tot),
                max_unclosed_slots=min(int(unclosed_sids.size(-1)), page_cap if enable_l2_pages else state.max_unclosed_slots + S_tot),
                max_page_slots=page_cap if enable_l2_pages else state.max_page_slots,
            )

        # 4. Pure-PyTorch Eager Fallback (CPU or non-64/128 head_dim)
        return self._ingest_ragged_eager(
            state, k_flat, v_flat, w_eff_flat, doc_i32, mod_i32, lo_i32,
            thresh_cold_sq, thresh_hot_sq,
            win_raw_kv_chunks, n_win_raw, lane_raw_ids, lane_raw_docs, lane_raw_pos,
            enable_slot_compression=enable_slot_compression,
            enable_l2_pages=enable_l2_pages,
            record_stats=record_stats,
        )

    def ingest_window_batch(
        self,
        state: RollingSlotPyramidState,
        e_full: torch.Tensor,
        eta_full: torch.Tensor | None,
        doc_full: torch.Tensor,
        mod_full: torch.Tensor,
        *,
        tau_cold: float | torch.Tensor = 1.0,
        tau_hot: float | torch.Tensor = 1.0,
        enable_slot_compression: bool = True,
        enable_raw_expand: bool = True,
        enable_l2_pages: bool = True,
        record_stats: bool = True,
        force_eager: bool = False,
    ) -> RollingSlotPyramidState:
        """Ingest an entire `[B, W, d]` window in ONE fused NVRTC launch with O(B*W) flat arenas.

        Builds ONE compact differentiable `win_slot_kv / win_page_kv / win_raw_kv / win_open_kv`
        arena extending persistent history (zero `O(W^2)` `torch.cat` copies!) plus exact per-`(b,t,h)`
        causal open-tail snapshots & L1/L2 prefix counts for `attend_at_pos(..., query_pos)`.
        """
        del eta_full
        if e_full.ndim != 3:
            raise ValueError(f"e_full must have shape [B, W, d], got {tuple(e_full.shape)}")
        B, W, d_in = e_full.shape
        if B != state.batch_size:
            raise ValueError(f"Batch mismatch: e_full B={B} vs state B={state.batch_size}")
        if W == 0:
            return state

        sa = self.slot_attn
        H = state.n_head
        dh = state.head_dim
        d = int(sa.d_model)
        if d_in != d:
            raise ValueError(f"Model dim mismatch: e_full d={d_in} vs slot_attn d={d}")
        dev = e_full.device
        S_tot = B * W
        in_train_grad = bool(sa.training and torch.is_grad_enabled())
        win_pos_start = state.lane_pos.detach().clone()

        # 1. Coalesced flat projections for all B*W tokens
        e_flat = e_full.reshape(S_tot, d)
        k_lin, v_lin = _run_stacked_linear_split(sa, "_stk_kv_bf16", sa._stk_kv_linears, e_flat, (d, d))
        k_win = sa.k_norm(k_lin.view(S_tot, H, dh)).view(B, W, H, dh)
        v_win = v_lin.view(B, W, H, dh)
        x_norm = F.rms_norm(e_flat.float(), (d,), eps=1e-6)
        w_raw_flat = F.linear(x_norm, sa.w_w.weight.float(), sa.w_w.bias.float())
        w_eff_win = torch.sigmoid(w_raw_flat).clamp_min(1e-6).view(B, W, H)

        doc_i32 = doc_full.to(device=dev, dtype=torch.int32).contiguous()
        mod_i32 = mod_full.to(device=dev, dtype=torch.int32).contiguous()
        use_nvrtc = (not force_eager) and self._can_use_nvrtc(dev, k_win.dtype)

        # 2. L0 raw buffer update (1 flat [B*W, 2*d_raw_half] tensor)
        win_raw_kv_chunks = list(state.win_raw_kv_chunks)
        n_win_raw = state.n_win_raw
        lane_raw_ids = state.lane_raw_ids
        lane_raw_docs = state.lane_raw_docs
        lane_raw_pos = state.lane_raw_pos

        if enable_raw_expand:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_flat)
            d_half = state.d_raw_half
            k_raw_flat = self.k_raw_norm(raw_kv[:, :d_half])
            v_raw_flat = raw_kv[:, d_half:]
            if k_raw_flat.dtype != state.compute_dtype:
                k_raw_flat = k_raw_flat.to(dtype=state.compute_dtype)
                v_raw_flat = v_raw_flat.to(dtype=state.compute_dtype)
            raw_base_id = state.n_total_raw
            win_raw_kv_chunks.append(torch.cat([k_raw_flat, v_raw_flat], dim=-1))
            n_win_raw += S_tot

            with torch.no_grad():
                lane_raw_ids = lane_raw_ids.clone()
                lane_raw_docs = lane_raw_docs.clone()
                lane_raw_pos = lane_raw_pos.clone()
                lo_i32 = torch.arange(0, (B + 1) * W, W, device=dev, dtype=torch.int32)
                if use_nvrtc:
                    maj, min_ = _rt.device_cap(dev)
                    mod = _get_pyr_kernels(dh, maj, min_)
                    _rt.launch_args(
                        mod["funcs"]["stream_pyr_raw_ring_write_kernel"],
                        (B, 1, 1), (128, 1, 1), _rt.current_stream_ptr(dev),
                        (
                            ("u64", lo_i32.data_ptr()), ("u64", state.lane_pos.data_ptr()),
                            ("u64", doc_i32.data_ptr()),
                            ("u64", lane_raw_ids.data_ptr()), ("u64", lane_raw_docs.data_ptr()),
                            ("u64", lane_raw_pos.data_ptr()),
                            ("i32", B), ("i32", raw_base_id), ("i32", state.max_hist_tokens),
                        ),
                    )
                else:
                    M_hist = state.max_hist_tokens
                    tau_start = max(0, W - M_hist)
                    ar_w = torch.arange(tau_start, W, device=dev, dtype=torch.int64).unsqueeze(0)
                    pos_m = state.lane_pos.unsqueeze(1) + ar_w
                    ring_m = pos_m % M_hist
                    rid_m = (raw_base_id + torch.arange(B, device=dev, dtype=torch.int64).unsqueeze(1) * W + ar_w).to(dtype=torch.int32)
                    d_st = doc_i32[:, tau_start:W]
                    lane_raw_ids = lane_raw_ids.scatter(1, ring_m, rid_m)
                    lane_raw_docs = lane_raw_docs.scatter(1, ring_m, d_st)
                    lane_raw_pos = lane_raw_pos.scatter(1, ring_m, pos_m)

        sigma_k = sa.sigma_k().detach().float().view(1, H)
        sigma_slot = sa.sigma_slot().detach().float().view(1, H)
        thresh_cold_sq = (_prepare_tau_1d(tau_cold, H, dev) * sigma_k).square()
        thresh_hot_sq = (_prepare_tau_1d(tau_hot, H, dev) * sigma_slot).square()

        use_adaptive_l2 = bool(state.adaptive_pages)
        p_min = state.page_min_slots
        p_max = state.page_max_slots if use_adaptive_l2 else state.page_size
        page_cap = state.page_cap

        if use_nvrtc:
            s_base = state.n_total_slots
            p_base = state.n_total_pages
            max_new_s = S_tot * H
            max_new_p = (B * (W + 1) * H) if enable_l2_pages else 1

            slot_disp_buf = _ensure_arena_cap(state.slot_disp_buf, s_base, s_base + max_new_s, fill_value=0.0)
            slot_start_buf = _ensure_arena_cap(state.slot_start_buf, s_base, s_base + max_new_s, fill_value=0)
            slot_len_buf = _ensure_arena_cap(state.slot_len_buf, s_base, s_base + max_new_s, fill_value=0)
            slot_doc_buf = _ensure_arena_cap(state.slot_doc_buf, s_base, s_base + max_new_s, fill_value=-1)

            page_disp_buf = _ensure_arena_cap(state.page_disp_buf, p_base, p_base + max_new_p, fill_value=0.0)
            page_doc_buf = _ensure_arena_cap(state.page_doc_buf, p_base, p_base + max_new_p, fill_value=-1)
            page_slot_cnt_buf = _ensure_arena_cap(state.page_slot_cnt_buf, p_base, p_base + max_new_p, fill_value=0)
            page_end_pos_buf = _ensure_arena_cap(state.page_end_pos_buf, p_base, p_base + max_new_p, fill_value=0)
            page_member_sids_buf = _ensure_arena_cap(state.page_member_sids_buf, p_base, p_base + max_new_p, fill_value=-1)

            need_u_cap = page_cap if enable_l2_pages else (state.max_unclosed_slots + W + 1)
            unclosed_sids = _ensure_last_dim_cap(state.unclosed_sids, need_u_cap, fill_value=-1).clone()
            unclosed_cnt = state.unclosed_cnt.clone()
            need_p_cap = state.max_lane_pages + (W + 2 if enable_l2_pages else 0) + 1
            lane_page_ids = _ensure_last_dim_cap(state.lane_page_ids, need_p_cap, fill_value=-1).clone()
            lane_page_cnt = state.lane_page_cnt.clone()

            mut_meta: dict[str, Any] = {
                "s_base": s_base,
                "p_base": p_base,
                "max_new_s": max_new_s,
                "max_new_p": max_new_p,
                "unclosed_sids": unclosed_sids,
                "unclosed_cnt": unclosed_cnt,
                "lane_page_ids": lane_page_ids,
                "lane_page_cnt": lane_page_cnt,
                "slot_disp_buf": slot_disp_buf,
                "slot_start_buf": slot_start_buf,
                "slot_len_buf": slot_len_buf,
                "slot_doc_buf": slot_doc_buf,
                "page_disp_buf": page_disp_buf,
                "page_doc_buf": page_doc_buf,
                "page_slot_cnt_buf": page_slot_cnt_buf,
                "page_end_pos_buf": page_end_pos_buf,
                "page_member_sids_buf": page_member_sids_buf,
                "p_min": p_min,
                "p_max": p_max,
                "enable_slot_comp": bool(enable_slot_compression),
                "enable_l2_pages": bool(enable_l2_pages),
                "use_adaptive_l2": bool(use_adaptive_l2),
                "record_stats": bool(record_stats),
                "in_train_grad": bool(in_train_grad),
            }

            (
                new_slot_kv, new_slot_m, new_page_kv, new_page_m,
                win_open_kv, win_open_m,
                out_open_k, out_open_v, out_open_m,
                out_pend_k, out_pend_v, out_pend_m,
            ) = _StreamPyrIngestWindowNVRTCFn.apply(
                k_win, v_win, w_eff_win,
                state.open_k_sum, state.open_v_sum, state.open_m,
                state.pending_k_sum, state.pending_v_sum, state.pending_m_sum,
                doc_i32, mod_i32,
                thresh_cold_sq.reshape(H).contiguous(),
                thresh_hot_sq.reshape(H).contiguous(),
                state,
                mut_meta,
            )

            n_s = int(mut_meta["n_actual_s"])
            n_p = int(mut_meta["n_actual_p"])
            (
                out_lane_pos, out_doc_start, out_last_doc, out_last_mod, out_has_any, out_last_k,
                out_has_open, out_open_q, out_open_start, out_open_len, out_open_doc,
                out_prev_sk, out_prev_sd, out_has_ps, out_pend_q, out_pend_doc, out_pend_end,
                win_open_disp, win_open_start, win_open_len, win_page_cnt, win_unclosed_cnt,
                win_doc_id, win_doc_start, stat_buf,
            ) = mut_meta["out_non_diff"]

            if n_s > 0:
                win_slot_kv_chunks = (*state.win_slot_kv_chunks, new_slot_kv)
                win_slot_m_chunks = (*state.win_slot_m_chunks, new_slot_m)
            else:
                win_slot_kv_chunks = state.win_slot_kv_chunks
                win_slot_m_chunks = state.win_slot_m_chunks
            n_win_slots = state.n_win_slots + n_s
            n_total_slots = s_base + n_s

            if enable_l2_pages and n_p > 0:
                win_page_kv_chunks = (*state.win_page_kv_chunks, new_page_kv)
                win_page_m_chunks = (*state.win_page_m_chunks, new_page_m)
                n_win_pages = state.n_win_pages + n_p
                n_total_pages = p_base + n_p
            else:
                win_page_kv_chunks = state.win_page_kv_chunks
                win_page_m_chunks = state.win_page_m_chunks
                n_win_pages = state.n_win_pages
                n_total_pages = p_base

            if record_stats:
                with torch.no_grad():
                    k_sq = stat_buf[0:H]
                    sl_sq = stat_buf[H:2 * H]
                    sl_cnt = stat_buf[2 * H:3 * H]
                    nf_hard = stat_buf[3 * H:4 * H]
                    k_cnt = stat_buf[4 * H + 0]
                    nf_cnt = stat_buf[4 * H + 1]
                    p_nf_cnt = stat_buf[4 * H + 2]
                    p_nf_hard = stat_buf[4 * H + 3]
                    if in_train_grad:
                        sa._step_k_step_sq_sum.add_(k_sq)
                        sa._step_k_step_cnt.add_(k_cnt)
                        sa._step_slot_step_sq_sum.add_(sl_sq)
                        sa._step_slot_step_cnt.add_(sl_cnt)
                        if enable_slot_compression:
                            sa._step_nonforced_cnt.add_(nf_cnt)
                            sa._step_nonforced_hard.add_(nf_hard)
                    has_nf = nf_cnt > 0.0
                    sa._last_hard_rate.copy_(
                        torch.where(has_nf, nf_hard.sum() / (float(H) * nf_cnt).clamp_min(1.0), sa._last_hard_rate)
                    )
                    sa._last_head_hard_rates.copy_(
                        torch.where(has_nf, nf_hard / nf_cnt.clamp_min(1.0), sa._last_head_hard_rates)
                    )
                    sa._last_tanh_sat_frac.zero_()
                    sa._last_ambig_frac.zero_()
                    if n_total_slots > 0:
                        sl_v = slot_len_buf[:n_total_slots]
                        sl_cnt_all = (sl_v >= 1).float().sum().clamp_min(1.0)
                        sa._last_slot_len1_frac.copy_((sl_v == 1).float().sum() / sl_cnt_all)
                        sa._last_slot_len_ge2_frac.copy_((sl_v >= 2).float().sum() / sl_cnt_all)
                    if enable_l2_pages:
                        if n_total_pages > 0:
                            pc_v = page_slot_cnt_buf[:n_total_pages]
                            pc_val = pc_v > 0
                            pc_cnt = pc_val.float().sum()
                            sa._last_avg_page_slots.copy_(
                                torch.where(pc_cnt > 0.0, (pc_v.float() * pc_val.float()).sum() / pc_cnt.clamp_min(1.0), sa._last_avg_page_slots)
                            )
                        sa._last_page_tanh_sat_frac.zero_()
                        call_tok_h = float(S_tot * H)
                        if use_adaptive_l2:
                            has_pnf = p_nf_cnt > 0.0
                            sa._last_page_rate.copy_(
                                torch.where(has_pnf, p_nf_hard / p_nf_cnt.clamp_min(1.0), sa._last_page_rate)
                            )
                            sa._last_hot_pages_per_tok.copy_(p_nf_hard / max(call_tok_h, 1.0))
                            if in_train_grad:
                                sa._step_page_nonforced_cnt.add_(p_nf_cnt)
                                sa._step_page_nonforced_hard.add_(p_nf_hard)
                                sa._step_page_tok_cnt.add_(call_tok_h)
                        elif n_total_pages > 0 and n_total_slots > 0:
                            live_p_f = (page_slot_cnt_buf[:n_total_pages] > 0).float().sum()
                            live_s_f = (slot_len_buf[:n_total_slots] >= 1).float().sum().clamp_min(1.0)
                            sa._last_page_rate.copy_(live_p_f / live_s_f)
                            sa._last_hot_pages_per_tok.copy_(live_p_f / max(call_tok_h, 1.0))

            return RollingSlotPyramidState(
                batch_size=state.batch_size,
                n_head=state.n_head,
                head_dim=state.head_dim,
                d_raw_half=state.d_raw_half,
                max_hist_tokens=state.max_hist_tokens,
                page_size=state.page_size,
                adaptive_pages=state.adaptive_pages,
                page_min_slots=state.page_min_slots,
                page_max_slots=state.page_max_slots,
                page_cap=state.page_cap,
                compute_dtype=state.compute_dtype,
                lane_pos=out_lane_pos,
                doc_start_pos=out_doc_start,
                last_doc_id=out_last_doc,
                last_mod_id=out_last_mod,
                has_any_token=out_has_any,
                last_k=out_last_k,
                has_open=out_has_open,
                open_k_sum=out_open_k,
                open_v_sum=out_open_v,
                open_m=out_open_m,
                open_q_sum=out_open_q,
                open_start=out_open_start,
                open_len=out_open_len,
                open_doc=out_open_doc,
                hist_slot_kv=state.hist_slot_kv,
                hist_slot_m=state.hist_slot_m,
                slot_disp_buf=slot_disp_buf,
                slot_start_buf=slot_start_buf,
                slot_len_buf=slot_len_buf,
                slot_doc_buf=slot_doc_buf,
                win_slot_kv_chunks=win_slot_kv_chunks,
                win_slot_m_chunks=win_slot_m_chunks,
                n_win_slots=n_win_slots,
                prev_slot_k=out_prev_sk,
                prev_slot_doc=out_prev_sd,
                has_prev_slot=out_has_ps,
                unclosed_sids=unclosed_sids,
                unclosed_cnt=unclosed_cnt,
                pending_k_sum=out_pend_k,
                pending_v_sum=out_pend_v,
                pending_m_sum=out_pend_m,
                pending_q_sum=out_pend_q,
                pending_doc=out_pend_doc,
                pending_end_pos=out_pend_end,
                hist_page_kv=state.hist_page_kv,
                hist_page_m=state.hist_page_m,
                page_disp_buf=page_disp_buf,
                page_doc_buf=page_doc_buf,
                page_slot_cnt_buf=page_slot_cnt_buf,
                page_end_pos_buf=page_end_pos_buf,
                page_member_sids_buf=page_member_sids_buf,
                win_page_kv_chunks=win_page_kv_chunks,
                win_page_m_chunks=win_page_m_chunks,
                n_win_pages=n_win_pages,
                lane_page_ids=lane_page_ids,
                lane_page_cnt=lane_page_cnt,
                hist_raw_kv=state.hist_raw_kv,
                win_raw_kv_chunks=tuple(win_raw_kv_chunks),
                n_win_raw=n_win_raw,
                lane_raw_ids=lane_raw_ids,
                lane_raw_docs=lane_raw_docs,
                lane_raw_pos=lane_raw_pos,
                max_lane_pages=min(int(lane_page_ids.size(-1)), state.max_lane_pages + W + 1),
                max_unclosed_slots=min(int(unclosed_sids.size(-1)), page_cap if enable_l2_pages else state.max_unclosed_slots + W),
                max_page_slots=page_cap if enable_l2_pages else state.max_page_slots,
                win_len=W,
                win_pos_start=win_pos_start,
                win_doc_id=win_doc_id,
                win_doc_start=win_doc_start,
                win_open_kv=win_open_kv,
                win_open_m=win_open_m,
                win_open_disp=win_open_disp,
                win_open_start=win_open_start,
                win_open_len=win_open_len,
                win_page_cnt=win_page_cnt,
                win_unclosed_cnt=win_unclosed_cnt,
            )

        # Pure-PyTorch Eager Fallback (CPU or force_eager=True)
        lo_i32 = torch.arange(0, (B + 1) * W, W, device=dev, dtype=torch.int32)
        return self._ingest_ragged_eager(
            state, k_win.reshape(S_tot, H, dh), v_win.reshape(S_tot, H, dh), w_eff_win.reshape(S_tot, H),
            doc_i32.reshape(S_tot), mod_i32.reshape(S_tot), lo_i32,
            thresh_cold_sq, thresh_hot_sq,
            win_raw_kv_chunks, n_win_raw, lane_raw_ids, lane_raw_docs, lane_raw_pos,
            enable_slot_compression=enable_slot_compression,
            enable_l2_pages=enable_l2_pages,
            record_stats=record_stats,
            record_window_snapshots=True,
            win_pos_start=win_pos_start,
        )

    def _ingest_ragged_eager(
        self,
        state: RollingSlotPyramidState,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        w_eff_flat: torch.Tensor,
        doc_i32: torch.Tensor,
        mod_i32: torch.Tensor,
        lo_i32: torch.Tensor,
        thresh_cold_sq: torch.Tensor,
        thresh_hot_sq: torch.Tensor,
        win_raw_kv_chunks: list[torch.Tensor],
        n_win_raw: int,
        lane_raw_ids: torch.Tensor,
        lane_raw_docs: torch.Tensor,
        lane_raw_pos: torch.Tensor,
        *,
        enable_slot_compression: bool,
        enable_l2_pages: bool,
        record_stats: bool,
        record_window_snapshots: bool = False,
        win_pos_start: torch.Tensor | None = None,
    ) -> RollingSlotPyramidState:
        sa = self.slot_attn
        B, H, dh = state.batch_size, state.n_head, state.head_dim
        BH = B * H
        S_tot = int(k_flat.size(0))
        dev = k_flat.device
        in_train_grad = bool(sa.training and torch.is_grad_enabled())

        lo = lo_i32.to(dtype=torch.int64)
        lens = lo[1:] - lo[:-1]
        K_max = int(lens.max().item())
        ar_k = torch.arange(K_max, device=dev, dtype=torch.int64).unsqueeze(0)
        valid_step = ar_k < lens.unsqueeze(1)
        flat_idx = (lo[:-1].unsqueeze(1) + ar_k).clamp(0, S_tot - 1)

        k_step = k_flat[flat_idx].float()
        v_step = v_flat[flat_idx].float()
        w_step = w_eff_flat[flat_idx]
        doc_step = doc_i32[flat_idx]
        mod_step = mod_i32[flat_idx]

        lane_pos = state.lane_pos
        doc_start_pos = state.doc_start_pos
        last_doc_id = state.last_doc_id
        last_mod_id = state.last_mod_id
        has_any_token = state.has_any_token
        last_k = state.last_k

        has_open = state.has_open
        open_k_sum = state.open_k_sum
        open_v_sum = state.open_v_sum
        open_m = state.open_m
        open_q_sum = state.open_q_sum
        open_start = state.open_start
        open_len = state.open_len
        open_doc = state.open_doc

        prev_slot_k = state.prev_slot_k
        prev_slot_doc = state.prev_slot_doc
        has_prev_slot = state.has_prev_slot

        use_adaptive_l2 = bool(state.adaptive_pages)
        p_min = state.page_min_slots
        p_max = state.page_max_slots if use_adaptive_l2 else state.page_size
        page_cap = state.page_cap

        n_total_slots = state.n_total_slots
        n_total_pages = state.n_total_pages
        slot_disp_buf = _ensure_arena_cap(state.slot_disp_buf, n_total_slots, n_total_slots + K_max * BH, fill_value=0.0)
        slot_start_buf = _ensure_arena_cap(state.slot_start_buf, n_total_slots, n_total_slots + K_max * BH, fill_value=0)
        slot_len_buf = _ensure_arena_cap(state.slot_len_buf, n_total_slots, n_total_slots + K_max * BH, fill_value=0)
        slot_doc_buf = _ensure_arena_cap(state.slot_doc_buf, n_total_slots, n_total_slots + K_max * BH, fill_value=-1)

        max_new_p = (2 * K_max * BH) if enable_l2_pages else 0
        page_disp_buf = _ensure_arena_cap(state.page_disp_buf, n_total_pages, n_total_pages + max_new_p, fill_value=0.0)
        page_doc_buf = _ensure_arena_cap(state.page_doc_buf, n_total_pages, n_total_pages + max_new_p, fill_value=-1)
        page_slot_cnt_buf = _ensure_arena_cap(state.page_slot_cnt_buf, n_total_pages, n_total_pages + max_new_p, fill_value=0)
        page_end_pos_buf = _ensure_arena_cap(state.page_end_pos_buf, n_total_pages, n_total_pages + max_new_p, fill_value=0)
        page_member_sids_buf = _ensure_arena_cap(state.page_member_sids_buf, n_total_pages, n_total_pages + max_new_p, fill_value=-1)

        unclosed_sids = _ensure_last_dim_cap(state.unclosed_sids, page_cap if enable_l2_pages else state.max_unclosed_slots + K_max + 1, fill_value=-1)
        unclosed_cnt = state.unclosed_cnt
        pending_k_sum = state.pending_k_sum
        pending_v_sum = state.pending_v_sum
        pending_m_sum = state.pending_m_sum
        pending_q_sum = state.pending_q_sum
        pending_doc = state.pending_doc
        pending_end_pos = state.pending_end_pos
        lane_page_ids = _ensure_last_dim_cap(state.lane_page_ids, state.max_lane_pages + 2 * K_max + 1, fill_value=-1)
        lane_page_cnt = state.lane_page_cnt

        ar_bh = torch.arange(BH, device=dev, dtype=torch.int32).view(B, H)
        step_slot_kv: list[torch.Tensor] = []
        step_slot_m: list[torch.Tensor] = []
        step_page_kv: list[torch.Tensor] = []
        step_page_m: list[torch.Tensor] = []

        def _seal(seal_mask: torch.Tensor):
            nonlocal unclosed_sids, unclosed_cnt, pending_k_sum, pending_v_sum, pending_m_sum, pending_q_sum
            nonlocal pending_doc, pending_end_pos, n_total_pages, lane_page_ids, lane_page_cnt
            to_seal = seal_mask & (unclosed_cnt > 0)
            if not bool(to_seal.any().item()):
                return
            M2 = pending_m_sum
            inv_M2 = 1.0 / M2.clamp_min(1e-12)
            km = pending_k_sum * inv_M2.unsqueeze(-1)
            vm = pending_v_sum * inv_M2.unsqueeze(-1)
            step_page_kv.append(torch.cat([km, vm], dim=-1).reshape(BH, 2 * dh))
            step_page_m.append(M2.reshape(BH))
            p0 = n_total_pages
            p1 = p0 + BH
            n_total_pages = p1
            with torch.no_grad():
                ts_f = to_seal.reshape(BH)
                km2 = (km.detach() * km.detach()).sum(dim=-1)
                dp = (pending_q_sum * inv_M2.detach() - km2).clamp_min(0.0).sqrt().reshape(BH)
                uw = min(int(unclosed_sids.size(-1)), page_cap)
                ac = torch.arange(uw, device=dev, dtype=torch.int32).view(1, 1, uw)
                vc = to_seal.unsqueeze(-1) & (ac < unclosed_cnt.unsqueeze(-1))
                mbh = torch.where(vc, unclosed_sids[:, :, :uw], unclosed_sids.new_full((), -1)).reshape(BH, uw)
                page_disp_buf[p0:p1] = torch.where(ts_f, dp, dp.new_zeros(()))
                page_doc_buf[p0:p1] = torch.where(ts_f, pending_doc.reshape(BH), page_doc_buf.new_full((), -1))
                page_slot_cnt_buf[p0:p1] = torch.where(ts_f, unclosed_cnt.reshape(BH), page_slot_cnt_buf.new_zeros(()))
                page_end_pos_buf[p0:p1] = torch.where(ts_f, pending_end_pos.reshape(BH), page_end_pos_buf.new_zeros(()))
                page_member_sids_buf[p0:p1, :uw] = mbh
                if uw < page_cap:
                    page_member_sids_buf[p0:p1, uw:] = -1
                P_cap = int(lane_page_ids.size(-1))
                p_pos = lane_page_cnt.clamp(0, P_cap - 1).to(dtype=torch.long).unsqueeze(-1)
                old_p = torch.gather(lane_page_ids, -1, p_pos).squeeze(-1)
                lane_page_ids = lane_page_ids.scatter(-1, p_pos, torch.where(to_seal, ar_bh + p0, old_p).unsqueeze(-1))
                lane_page_cnt = lane_page_cnt + to_seal.to(dtype=torch.int32)
            ku = ~to_seal
            ku3 = ku.unsqueeze(-1)
            zf = pending_m_sum.new_zeros(())
            unclosed_sids = torch.where(ku3, unclosed_sids, unclosed_sids.new_full((), -1))
            unclosed_cnt = torch.where(ku, unclosed_cnt, unclosed_cnt.new_zeros(()))
            pending_k_sum = torch.where(ku3, pending_k_sum, zf)
            pending_v_sum = torch.where(ku3, pending_v_sum, zf)
            pending_m_sum = torch.where(ku, pending_m_sum, zf)
            pending_q_sum = torch.where(ku, pending_q_sum, zf)
            pending_doc = torch.where(ku, pending_doc, pending_doc.new_full((), -1))
            pending_end_pos = torch.where(ku, pending_end_pos, pending_end_pos.new_zeros(()))

        call_nf_cnt = torch.zeros((), dtype=torch.float32, device=dev)
        call_nf_hard = torch.zeros((H,), dtype=torch.float32, device=dev)
        call_p_nf_cnt = torch.zeros((), dtype=torch.float32, device=dev)
        call_p_nf_hard = torch.zeros((), dtype=torch.float32, device=dev)
        snap_open_kv: list[torch.Tensor] = []
        snap_open_m: list[torch.Tensor] = []
        snap_open_disp: list[torch.Tensor] = []
        snap_open_start: list[torch.Tensor] = []
        snap_open_len: list[torch.Tensor] = []
        snap_page_cnt: list[torch.Tensor] = []
        snap_unclosed_cnt: list[torch.Tensor] = []
        snap_doc_id: list[torch.Tensor] = []
        snap_doc_start: list[torch.Tensor] = []

        for tau in range(K_max):
            v_b = valid_step[:, tau]
            v_bh = v_b.unsqueeze(-1)
            v_bhd = v_bh.unsqueeze(-1)
            kt, vt, wt = k_step[:, tau], v_step[:, tau], w_step[:, tau]
            dt, mt = doc_step[:, tau], mod_step[:, tau]

            same_doc = has_any_token & (dt == last_doc_id)
            same_mod = has_any_token & (mt == last_mod_id)
            same_seg = same_doc & same_mod
            is_doc_change = has_any_token & (~same_doc)

            if record_stats and in_train_grad:
                with torch.no_grad():
                    pf = (v_b & same_seg).float()
                    dk = kt.detach() - last_k
                    sa._step_k_step_sq_sum.add_(((dk * dk).sum(dim=-1) * pf.unsqueeze(-1)).sum(dim=0))
                    sa._step_k_step_cnt.add_(pf.sum())

            with torch.no_grad():
                if not enable_slot_compression:
                    forced_open = torch.ones((B, H), dtype=torch.bool, device=dev)
                    b_open = torch.ones((B, H), dtype=torch.bool, device=dev)
                else:
                    forced_open = (~same_seg).unsqueeze(-1).expand(B, H)
                    diff_k = kt.detach() - open_k_sum.detach() / open_m.detach().clamp_min(1e-12).unsqueeze(-1)
                    b_open = forced_open | (~has_open) | ((diff_k * diff_k).sum(dim=-1) > thresh_cold_sq)
                if record_stats:
                    nf = (~forced_open) & v_bh
                    call_nf_cnt = call_nf_cnt + nf[:, 0].float().sum()
                    call_nf_hard = call_nf_hard + (b_open & nf).float().sum(dim=0)

            should_close = v_bh & has_open & b_open
            if bool(should_close.any().item()):
                sc3 = should_close.unsqueeze(-1)
                m_safe_bh = open_m.clamp_min(1e-6)
                k_bar_bh = open_k_sum / m_safe_bh.unsqueeze(-1)
                v_bar_bh = open_v_sum / m_safe_bh.unsqueeze(-1)
                step_slot_kv.append(torch.cat([k_bar_bh, v_bar_bh], dim=-1).reshape(BH, 2 * dh))
                step_slot_m.append(open_m.reshape(BH))
                s0 = n_total_slots
                s1 = s0 + BH
                n_total_slots = s1
                with torch.no_grad():
                    sc_f = should_close.reshape(BH)
                    kb2_bh = (k_bar_bh.detach() ** 2).sum(dim=-1)
                    d_bh = (open_q_sum / m_safe_bh.detach() - kb2_bh).clamp_min(0.0).sqrt()
                    slot_disp_buf[s0:s1] = torch.where(sc_f, d_bh.reshape(BH), slot_disp_buf.new_zeros(()))
                    slot_start_buf[s0:s1] = torch.where(sc_f, open_start.reshape(BH), slot_start_buf.new_zeros(()))
                    slot_len_buf[s0:s1] = torch.where(sc_f, open_len.reshape(BH), slot_len_buf.new_zeros(()))
                    slot_doc_buf[s0:s1] = torch.where(sc_f, open_doc.reshape(BH), slot_doc_buf.new_full((), -1))
                    if record_stats and in_train_grad:
                        spd = should_close & has_prev_slot & (prev_slot_doc == open_doc)
                        dsk = k_bar_bh.detach() - prev_slot_k
                        sa._step_slot_step_sq_sum.add_(torch.where(spd, (dsk * dsk).sum(dim=-1), dsk.new_zeros((B, H))).sum(dim=0))
                        sa._step_slot_step_cnt.add_(spd.float().sum(dim=0))

                if enable_l2_pages:
                    with torch.no_grad():
                        doc_diff_p = (unclosed_cnt > 0) & (pending_doc != open_doc)
                        if use_adaptive_l2:
                            kp_bar = pending_k_sum.detach() / pending_m_sum.detach().clamp_min(1e-12).unsqueeze(-1)
                            dp = k_bar_bh.detach() - kp_bar
                            adapt_open = (unclosed_cnt >= p_min) & (pending_doc == open_doc) & ((dp * dp).sum(dim=-1) > thresh_hot_sq)
                            seal_pre = should_close & (doc_diff_p | adapt_open)
                        else:
                            adapt_open = torch.zeros((B, H), dtype=torch.bool, device=dev)
                            seal_pre = should_close & (doc_diff_p | (unclosed_cnt >= p_max))
                        if record_stats and use_adaptive_l2:
                            spp = should_close & has_prev_slot & (prev_slot_doc == open_doc)
                            call_p_nf_cnt = call_p_nf_cnt + spp.float().sum()
                            call_p_nf_hard = call_p_nf_hard + ((adapt_open | (unclosed_cnt == 0)) & spp).float().sum()
                    _seal(seal_pre)

                with torch.no_grad():
                    U_cap = int(unclosed_sids.size(-1))
                    u_pos = unclosed_cnt.clamp(0, U_cap - 1).to(dtype=torch.long).unsqueeze(-1)
                    old_u = torch.gather(unclosed_sids, -1, u_pos).squeeze(-1)
                    unclosed_sids = unclosed_sids.scatter(-1, u_pos, torch.where(should_close, ar_bh + s0, old_u).unsqueeze(-1))
                    unclosed_cnt = unclosed_cnt + should_close.to(dtype=torch.int32)

                pending_k_sum = torch.where(sc3, pending_k_sum + m_safe_bh.unsqueeze(-1) * k_bar_bh, pending_k_sum)
                pending_v_sum = torch.where(sc3, pending_v_sum + m_safe_bh.unsqueeze(-1) * v_bar_bh, pending_v_sum)
                pending_m_sum = torch.where(should_close, pending_m_sum + m_safe_bh, pending_m_sum)
                with torch.no_grad():
                    pending_q_sum = torch.where(should_close, pending_q_sum + m_safe_bh.detach() * kb2_bh, pending_q_sum)
                    pending_doc = torch.where(should_close, open_doc, pending_doc)
                    pending_end_pos = torch.where(should_close, open_start + open_len.to(dtype=torch.int64) - 1, pending_end_pos)
                    prev_slot_k = torch.where(sc3, k_bar_bh.detach(), prev_slot_k)
                    prev_slot_doc = torch.where(should_close, open_doc, prev_slot_doc)
                    has_prev_slot = has_prev_slot | should_close

                if enable_l2_pages:
                    _seal((unclosed_cnt >= p_max) | (v_bh & is_doc_change.unsqueeze(-1) & (unclosed_cnt > 0)))

            start_new = (~has_open) | b_open
            open_k_sum = torch.where(v_bhd, torch.where(start_new.unsqueeze(-1), wt.unsqueeze(-1) * kt, open_k_sum + wt.unsqueeze(-1) * kt), open_k_sum)
            open_v_sum = torch.where(v_bhd, torch.where(start_new.unsqueeze(-1), wt.unsqueeze(-1) * vt, open_v_sum + wt.unsqueeze(-1) * vt), open_v_sum)
            open_m = torch.where(v_bh, torch.where(start_new, wt, open_m + wt), open_m)
            with torch.no_grad():
                qa = wt.detach() * (kt.detach() ** 2).sum(dim=-1)
                open_q_sum = torch.where(v_bh, torch.where(start_new, qa, open_q_sum + qa), open_q_sum)
                open_start = torch.where(v_bh, torch.where(start_new, lane_pos.unsqueeze(-1).expand(B, H), open_start), open_start)
                open_len = torch.where(v_bh, torch.where(start_new, open_len.new_ones(()), open_len + 1), open_len)
                open_doc = torch.where(v_bh, dt.unsqueeze(-1).expand(B, H), open_doc)
                has_open = has_open | v_bh
                doc_start_pos = torch.where(v_b, torch.where(same_doc, doc_start_pos, lane_pos), doc_start_pos)
                lane_pos = torch.where(v_b, lane_pos + 1, lane_pos)
                last_doc_id = torch.where(v_b, dt, last_doc_id)
                last_mod_id = torch.where(v_b, mt, last_mod_id)
                has_any_token = has_any_token | v_b
                last_k = torch.where(v_bhd, kt.detach(), last_k)

            if record_window_snapshots:
                om_c = open_m.clamp_min(1e-6)
                inv_om_c = 1.0 / om_c
                ok_m = open_k_sum * inv_om_c.unsqueeze(-1)
                ov_m = open_v_sum * inv_om_c.unsqueeze(-1)
                snap_open_kv.append(torch.cat([ok_m, ov_m], dim=-1))
                snap_open_m.append(open_m)
                with torch.no_grad():
                    od_t = (open_q_sum * inv_om_c.detach() - (ok_m.detach() ** 2).sum(dim=-1)).clamp_min(0.0).sqrt()
                    snap_open_disp.append(od_t)
                    snap_open_start.append(open_start)
                    snap_open_len.append(open_len)
                    snap_page_cnt.append(lane_page_cnt)
                    snap_unclosed_cnt.append(unclosed_cnt)
                    snap_doc_id.append(dt)
                    snap_doc_start.append(doc_start_pos)

        win_slot_kv_chunks = list(state.win_slot_kv_chunks)
        win_slot_m_chunks = list(state.win_slot_m_chunks)
        if step_slot_kv:
            win_slot_kv_chunks.append(step_slot_kv[0] if len(step_slot_kv) == 1 else torch.cat(step_slot_kv, dim=0))
            win_slot_m_chunks.append(step_slot_m[0] if len(step_slot_m) == 1 else torch.cat(step_slot_m, dim=0))
        win_page_kv_chunks = list(state.win_page_kv_chunks)
        win_page_m_chunks = list(state.win_page_m_chunks)
        if step_page_kv:
            win_page_kv_chunks.append(step_page_kv[0] if len(step_page_kv) == 1 else torch.cat(step_page_kv, dim=0))
            win_page_m_chunks.append(step_page_m[0] if len(step_page_m) == 1 else torch.cat(step_page_m, dim=0))

        if record_stats:
            with torch.no_grad():
                if in_train_grad and enable_slot_compression:
                    sa._step_nonforced_cnt.add_(call_nf_cnt)
                    sa._step_nonforced_hard.add_(call_nf_hard)
                if enable_l2_pages and use_adaptive_l2 and in_train_grad:
                    sa._step_page_nonforced_cnt.add_(call_p_nf_cnt)
                    sa._step_page_nonforced_hard.add_(call_p_nf_hard)
                    sa._step_page_tok_cnt.add_(float(S_tot * H))

        return RollingSlotPyramidState(
            batch_size=state.batch_size, n_head=state.n_head, head_dim=state.head_dim,
            d_raw_half=state.d_raw_half, max_hist_tokens=state.max_hist_tokens,
            page_size=state.page_size, adaptive_pages=state.adaptive_pages,
            page_min_slots=state.page_min_slots, page_max_slots=state.page_max_slots,
            page_cap=state.page_cap, compute_dtype=state.compute_dtype,
            lane_pos=lane_pos, doc_start_pos=doc_start_pos, last_doc_id=last_doc_id,
            last_mod_id=last_mod_id, has_any_token=has_any_token, last_k=last_k,
            has_open=has_open, open_k_sum=open_k_sum, open_v_sum=open_v_sum, open_m=open_m,
            open_q_sum=open_q_sum, open_start=open_start, open_len=open_len, open_doc=open_doc,
            hist_slot_kv=state.hist_slot_kv, hist_slot_m=state.hist_slot_m,
            slot_disp_buf=slot_disp_buf, slot_start_buf=slot_start_buf,
            slot_len_buf=slot_len_buf, slot_doc_buf=slot_doc_buf,
            win_slot_kv_chunks=tuple(win_slot_kv_chunks), win_slot_m_chunks=tuple(win_slot_m_chunks),
            n_win_slots=n_total_slots - state.n_hist_slots,
            prev_slot_k=prev_slot_k, prev_slot_doc=prev_slot_doc, has_prev_slot=has_prev_slot,
            unclosed_sids=unclosed_sids, unclosed_cnt=unclosed_cnt,
            pending_k_sum=pending_k_sum, pending_v_sum=pending_v_sum, pending_m_sum=pending_m_sum,
            pending_q_sum=pending_q_sum, pending_doc=pending_doc, pending_end_pos=pending_end_pos,
            hist_page_kv=state.hist_page_kv, hist_page_m=state.hist_page_m,
            page_disp_buf=page_disp_buf, page_doc_buf=page_doc_buf,
            page_slot_cnt_buf=page_slot_cnt_buf, page_end_pos_buf=page_end_pos_buf,
            page_member_sids_buf=page_member_sids_buf,
            win_page_kv_chunks=tuple(win_page_kv_chunks), win_page_m_chunks=tuple(win_page_m_chunks),
            n_win_pages=n_total_pages - state.n_hist_pages,
            lane_page_ids=lane_page_ids, lane_page_cnt=lane_page_cnt,
            hist_raw_kv=state.hist_raw_kv, win_raw_kv_chunks=tuple(win_raw_kv_chunks),
            n_win_raw=n_win_raw, lane_raw_ids=lane_raw_ids, lane_raw_docs=lane_raw_docs, lane_raw_pos=lane_raw_pos,
            max_lane_pages=int(lane_page_cnt.max().item()) if lane_page_cnt.numel() > 0 else 0,
            max_unclosed_slots=int(unclosed_cnt.max().item()) if unclosed_cnt.numel() > 0 else 0,
            max_page_slots=page_cap if enable_l2_pages else state.max_page_slots,
            win_len=K_max if record_window_snapshots else 0,
            win_pos_start=win_pos_start if record_window_snapshots else None,
            win_doc_id=torch.stack(snap_doc_id, dim=1) if record_window_snapshots else None,
            win_doc_start=torch.stack(snap_doc_start, dim=1) if record_window_snapshots else None,
            win_open_kv=torch.stack(snap_open_kv, dim=1) if record_window_snapshots else None,
            win_open_m=torch.stack(snap_open_m, dim=1) if record_window_snapshots else None,
            win_open_disp=torch.stack(snap_open_disp, dim=1) if record_window_snapshots else None,
            win_open_start=torch.stack(snap_open_start, dim=1) if record_window_snapshots else None,
            win_open_len=torch.stack(snap_open_len, dim=1) if record_window_snapshots else None,
            win_page_cnt=torch.stack(snap_page_cnt, dim=1) if record_window_snapshots else None,
            win_unclosed_cnt=torch.stack(snap_unclosed_cnt, dim=1) if record_window_snapshots else None,
        )

    def attend_at_pos(
        self,
        state: RollingSlotPyramidState,
        q_normed: torch.Tensor,
        active_lanes: torch.Tensor,
        query_pos: torch.Tensor,
        *,
        pos_is_global: bool = False,
        tau_bw: float | torch.Tensor = -1.5,
        enable_raw_expand: bool = True,
        enable_l2_fetch_gate: bool = True,
        record_stats: bool = True,
        force_eager: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Strictly causal (`<= query_pos`) batched GPU query over a window ingested via `ingest_window_batch`.

        Supports BOTH small `N_act <= 64` (serial jumps) AND large `N_act = B*W = 16,384` (batched K=1)
        with ZERO `torch.cat` copies and 0 B spill NVRTC kernels.
        `query_pos` defaults to window-local `[0, W)` (`pos_is_global=False`); pass `pos_is_global=True`
        if passing global stream positions `state.win_pos_start[b] + local_t`.
        """
        if state.win_open_kv is None or state.win_len <= 0 or state.win_pos_start is None:
            raise RuntimeError("attend_at_pos requires a window ingested via ingest_window_batch()")

        sa = self.slot_attn
        H = state.n_head
        dh = state.head_dim
        d = int(sa.d_model)
        dev = q_normed.device
        io_dtype = q_normed.dtype
        in_train_grad = bool(sa.training and torch.is_grad_enabled())

        is_3d = q_normed.ndim == 3
        if is_3d:
            N_b, M_slots, _ = q_normed.shape
            q_2d = q_normed.reshape(N_b * M_slots, d)
            lanes = active_lanes.to(device=dev, dtype=torch.long).repeat_interleave(M_slots)
            qpos_in = query_pos.to(device=dev, dtype=torch.long).repeat_interleave(M_slots)
        elif q_normed.ndim == 2:
            N_b, M_slots = int(q_normed.size(0)), 1
            q_2d = q_normed
            lanes = active_lanes.to(device=dev, dtype=torch.long)
            qpos_in = query_pos.to(device=dev, dtype=torch.long)
        else:
            raise ValueError(f"q_normed must be 2D [N_act, d] or 3D [N_act, M, d], got {tuple(q_normed.shape)}")

        N_q = int(q_2d.size(0))
        if N_q == 0:
            aux_empty = {
                "want_fetch": torch.empty((0, H), dtype=torch.bool, device=dev),
                "voi_score": torch.empty((0, H), dtype=torch.float32, device=dev),
                "bw_slots_q": torch.empty((0, H), dtype=torch.float32, device=dev),
            }
            return torch.empty_like(q_normed), aux_empty

        local_t = (qpos_in - state.win_pos_start[lanes]) if pos_is_global else qpos_in

        q_in, w_gate_logits, g_raw_logits = _run_stacked_linear_split(
            sa, "_stk_qgg_bf16", sa._stk_qgg_linears, q_2d, (d, d, d)
        )
        q = sa.q_norm(q_in.view(N_q, H, dh))

        use_nvrtc = (not force_eager) and self._can_use_nvrtc(dev, q.dtype)
        if use_nvrtc:
            assert (
                state.win_doc_id is not None
                and state.win_doc_start is not None
                and state.win_open_m is not None
                and state.win_open_disp is not None
                and state.win_open_start is not None
                and state.win_open_len is not None
            )
            has_tok = (local_t >= 0) & (local_t < state.win_len)
            lt_safe = local_t.clamp(0, state.win_len - 1)
            q_cur_pos = state.win_pos_start[lanes] + lt_safe
            q_n_vis = (q_cur_pos + 1 - state.win_doc_start[lanes, lt_safe]).clamp_min(1)
            q_doc = state.win_doc_id[lanes, lt_safe]
            q_has_tok_u8 = has_tok.to(dtype=torch.uint8)

            use_direct_open = N_q > ((state.batch_size * state.win_len) // 2)
            if use_direct_open:
                q_open_kv = state.win_open_kv
                q_open_m = state.win_open_m
                q_open_disp = state.win_open_disp
                q_open_start = state.win_open_start
                q_open_len = state.win_open_len
                qpos_mode = 2
            else:
                q_open_kv = state.win_open_kv[lanes, lt_safe]
                q_open_m = state.win_open_m[lanes, lt_safe]
                q_open_disp = state.win_open_disp[lanes, lt_safe]
                q_open_start = state.win_open_start[lanes, lt_safe]
                q_open_len = state.win_open_len[lanes, lt_safe]
                qpos_mode = 1

            w_skv, w_sm = state._get_win_slot_flat()
            w_pkv, w_pm = state._get_win_page_flat()
            empty_kv = torch.empty((0, 2 * dh), dtype=torch.float32, device=dev)
            empty_m = torch.empty((0,), dtype=torch.float32, device=dev)
            w_skv_t = empty_kv if w_skv is None else w_skv
            w_sm_t = empty_m if w_sm is None else w_sm
            w_pkv_t = empty_kv if w_pkv is None else w_pkv
            w_pm_t = empty_m if w_pm is None else w_pm
            tau_bw_1d = _prepare_tau_1d(tau_bw, H, dev).reshape(H).contiguous()

            W_loc = int(sa.raw_local_window)
            max_raw = int(sa.max_raw_tokens)
            hist_cap = max(0, max_raw - W_loc)
            raw_hist_cap_est = max(0, min(32, hist_cap))
            w_l0 = float(sa.d_raw) / float(2 * H * dh)

            o_coarse, want_fetch_u8, voi_score, bw_slots_q, top_starts, top_lens, top_alpha = _StreamPyrCoarseAttendNVRTCFn.apply(
                q, sa.sink_sigma, sa.ssmax_gamma, sa.beta0, sa.beta1,
                q_open_kv, empty_m, q_open_m,
                w_skv_t, w_sm_t, w_pkv_t, w_pm_t,
                lanes, q_cur_pos, q_n_vis, q_doc, q_has_tok_u8,
                lt_safe.to(dtype=torch.int32), q_open_disp, q_open_start, q_open_len,
                tau_bw_1d, state,
                bool(enable_l2_fetch_gate), bool(enable_raw_expand),
                W_loc, raw_hist_cap_est, w_l0, qpos_mode,
            )
            want_fetch = want_fetch_u8.bool()

            if record_stats and enable_l2_fetch_gate:
                with torch.no_grad():
                    valid_q_f = has_tok.unsqueeze(-1).expand(N_q, H).float()
                    v_sum = valid_q_f.sum()
                    w_sum = want_fetch.float().sum()
                    bw_used = (bw_slots_q * want_fetch.float()).sum()
                    sa._last_fetch_rate.copy_(w_sum / v_sum.clamp_min(1.0))
                    sa._last_bw_slots_per_tok.copy_(bw_used / v_sum.clamp_min(1.0))
                    sa._last_fetch_tanh_sat_frac.zero_()
                    if in_train_grad:
                        sa._step_fetch_cnt.add_(v_sum)
                        sa._step_fetch_hard.add_(w_sum)
                        sa._step_bw_slots_sum.add_(bw_used)
                        sa._step_bw_tok_cnt.add_(v_sum)

            o_coarse_flat = o_coarse.to(dtype=io_dtype).reshape(N_q, d) * torch.sigmoid(w_gate_logits)

            if enable_raw_expand and state.n_total_raw > 0:
                q_raw = sa._project_q_raw(q.unsqueeze(1)).squeeze(1).float()
                w_rkv = state._get_win_raw_flat()
                w_rkv_t = (
                    torch.empty((0, 2 * state.d_raw_half), dtype=state.compute_dtype, device=dev)
                    if w_rkv is None
                    else w_rkv
                )
                o_raw = _StreamPyrRawAttendNVRTCFn.apply(
                    q_raw, sa.theta_raw, w_rkv_t, top_alpha,
                    want_fetch_u8, top_starts, top_lens, lanes,
                    q_cur_pos, q_doc, q_has_tok_u8, state,
                    W_loc, hist_cap, float(sa.raw_lambda_route),
                )
                o_raw_normed = sa.raw_norm(o_raw.reshape(N_q, d).to(dtype=io_dtype))
                g_raw_val = torch.sigmoid(g_raw_logits)
                if sa.training and sa.raw_drop_prob > 0.0:
                    keep_raw = (torch.rand((N_q, 1), device=dev) >= sa.raw_drop_prob).to(dtype=o_raw_normed.dtype)
                    o_raw_gated = g_raw_val * o_raw_normed * keep_raw
                else:
                    o_raw_gated = g_raw_val * o_raw_normed
                if record_stats:
                    with torch.no_grad():
                        sa._last_g_raw_mean.copy_(g_raw_val.detach().float().mean())
                        sa._last_raw_expand_ratio.copy_((top_lens.detach() >= 2).float().mean())
                o_total = o_coarse_flat + o_raw_gated
            else:
                o_total = o_coarse_flat

            o_out_2d = _run_bf16_linear(sa.wo, o_total)
            o_out = o_out_2d.view(N_b, M_slots, d) if is_3d else o_out_2d
            aux = {
                "want_fetch": want_fetch.view(N_b, M_slots, H) if is_3d else want_fetch,
                "voi_score": voi_score.view(N_b, M_slots, H) if is_3d else voi_score,
                "bw_slots_q": bw_slots_q.view(N_b, M_slots, H) if is_3d else bw_slots_q,
            }
            return o_out, aux

        return self._attend_frontier_eager(
            state, q, w_gate_logits, g_raw_logits, lanes,
            N_b=N_b, M_slots=M_slots, is_3d=is_3d, io_dtype=io_dtype,
            tau_bw=tau_bw, enable_raw_expand=enable_raw_expand,
            enable_l2_fetch_gate=enable_l2_fetch_gate, record_stats=record_stats,
            local_t=local_t,
        )

    def attend_frontier(
        self,
        state: RollingSlotPyramidState,
        q_normed: torch.Tensor,
        active_lanes: torch.Tensor,
        *,
        tau_bw: float | torch.Tensor = -1.5,
        enable_raw_expand: bool = True,
        enable_l2_fetch_gate: bool = True,
        record_stats: bool = True,
        force_eager: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """ZERO-SYNC batched GPU frontier query (`< 1 ms` for `B=64` via fused NVRTC kernels).

        Supports both 2D `q_normed [N_act, d]` (with `active_lanes [N_act]`, allowing duplicate lane IDs)
        and 3D `q_normed [N_act, M, d]` (with `active_lanes [N_act]` broadcast across the `M` workspace slots).
        """
        sa = self.slot_attn
        H = state.n_head
        dh = state.head_dim
        d = int(sa.d_model)
        dev = q_normed.device
        io_dtype = q_normed.dtype
        in_train_grad = bool(sa.training and torch.is_grad_enabled())

        is_3d = q_normed.ndim == 3
        if is_3d:
            N_b, M_slots, _ = q_normed.shape
            q_2d = q_normed.reshape(N_b * M_slots, d)
            lanes = active_lanes.to(device=dev, dtype=torch.long).repeat_interleave(M_slots)
        elif q_normed.ndim == 2:
            N_b, M_slots = int(q_normed.size(0)), 1
            q_2d = q_normed
            lanes = active_lanes.to(device=dev, dtype=torch.long)
        else:
            raise ValueError(f"q_normed must be 2D [N_act, d] or 3D [N_act, M, d], got {tuple(q_normed.shape)}")

        N_q = int(q_2d.size(0))
        if N_q == 0:
            aux_empty = {
                "want_fetch": torch.empty((0, H), dtype=torch.bool, device=dev),
                "voi_score": torch.empty((0, H), dtype=torch.float32, device=dev),
                "bw_slots_q": torch.empty((0, H), dtype=torch.float32, device=dev),
            }
            return torch.empty_like(q_normed), aux_empty

        # 1. Fused Q, Post-SDPA gate, and L0 raw gate projection
        q_in, w_gate_logits, g_raw_logits = _run_stacked_linear_split(
            sa, "_stk_qgg_bf16", sa._stk_qgg_linears, q_2d, (d, d, d)
        )
        q = sa.q_norm(q_in.view(N_q, H, dh))

        use_nvrtc = (not force_eager) and self._can_use_nvrtc(dev, q.dtype)

        if use_nvrtc:
            w_skv, w_sm = state._get_win_slot_flat()
            w_pkv, w_pm = state._get_win_page_flat()
            empty_kv = torch.empty((0, 2 * dh), dtype=torch.float32, device=dev)
            empty_m = torch.empty((0,), dtype=torch.float32, device=dev)
            w_skv_t = empty_kv if w_skv is None else w_skv
            w_sm_t = empty_m if w_sm is None else w_sm
            w_pkv_t = empty_kv if w_pkv is None else w_pkv
            w_pm_t = empty_m if w_pm is None else w_pm
            tau_bw_1d = _prepare_tau_1d(tau_bw, H, dev).reshape(H).contiguous()

            W_loc = int(sa.raw_local_window)
            max_raw = int(sa.max_raw_tokens)
            hist_cap = max(0, max_raw - W_loc)
            raw_hist_cap_est = max(0, min(32, hist_cap))
            w_l0 = float(sa.d_raw) / float(2 * H * dh)

            q_cur_pos = (state.lane_pos[lanes] - 1).clamp_min(0)
            q_n_vis = (state.lane_pos[lanes] - state.doc_start_pos[lanes]).clamp_min(1)
            q_doc = state.last_doc_id[lanes]
            q_has_tok_u8 = state.has_any_token[lanes].to(dtype=torch.uint8)

            o_coarse, want_fetch_u8, voi_score, bw_slots_q, top_starts, top_lens, top_alpha = _StreamPyrCoarseAttendNVRTCFn.apply(
                q, sa.sink_sigma, sa.ssmax_gamma, sa.beta0, sa.beta1,
                state.open_k_sum, state.open_v_sum, state.open_m,
                w_skv_t, w_sm_t, w_pkv_t, w_pm_t,
                lanes, q_cur_pos, q_n_vis, q_doc, q_has_tok_u8,
                None, None, None, None,
                tau_bw_1d, state,
                bool(enable_l2_fetch_gate), bool(enable_raw_expand),
                W_loc, raw_hist_cap_est, w_l0, 0,
            )
            want_fetch = want_fetch_u8.bool()

            if record_stats and enable_l2_fetch_gate:
                with torch.no_grad():
                    has_tok = state.has_any_token[lanes]
                    valid_q_f = has_tok.unsqueeze(-1).expand(N_q, H).float()
                    v_sum = valid_q_f.sum()
                    w_sum = want_fetch.float().sum()
                    bw_used = (bw_slots_q * want_fetch.float()).sum()
                    sa._last_fetch_rate.copy_(w_sum / v_sum.clamp_min(1.0))
                    sa._last_bw_slots_per_tok.copy_(bw_used / v_sum.clamp_min(1.0))
                    sa._last_fetch_tanh_sat_frac.zero_()
                    if in_train_grad:
                        sa._step_fetch_cnt.add_(v_sum)
                        sa._step_fetch_hard.add_(w_sum)
                        sa._step_bw_slots_sum.add_(bw_used)
                        sa._step_bw_tok_cnt.add_(v_sum)

            o_coarse_flat = o_coarse.to(dtype=io_dtype).reshape(N_q, d) * torch.sigmoid(w_gate_logits)

            if enable_raw_expand and state.n_total_raw > 0:
                q_raw = sa._project_q_raw(q.unsqueeze(1)).squeeze(1).float()
                w_rkv = state._get_win_raw_flat()
                w_rkv_t = (
                    torch.empty((0, 2 * state.d_raw_half), dtype=state.compute_dtype, device=dev)
                    if w_rkv is None
                    else w_rkv
                )
                o_raw = _StreamPyrRawAttendNVRTCFn.apply(
                    q_raw, sa.theta_raw, w_rkv_t, top_alpha,
                    want_fetch_u8, top_starts, top_lens, lanes,
                    q_cur_pos, q_doc, q_has_tok_u8, state,
                    W_loc, hist_cap, float(sa.raw_lambda_route),
                )
                o_raw_normed = sa.raw_norm(o_raw.reshape(N_q, d).to(dtype=io_dtype))
                g_raw_val = torch.sigmoid(g_raw_logits)
                if sa.training and sa.raw_drop_prob > 0.0:
                    keep_raw = (torch.rand((N_q, 1), device=dev) >= sa.raw_drop_prob).to(dtype=o_raw_normed.dtype)
                    o_raw_gated = g_raw_val * o_raw_normed * keep_raw
                else:
                    o_raw_gated = g_raw_val * o_raw_normed
                if record_stats:
                    with torch.no_grad():
                        sa._last_g_raw_mean.copy_(g_raw_val.detach().float().mean())
                        sa._last_raw_expand_ratio.copy_((top_lens.detach() >= 2).float().mean())
                o_total = o_coarse_flat + o_raw_gated
            else:
                o_total = o_coarse_flat

            o_out_2d = _run_bf16_linear(sa.wo, o_total)
            o_out = o_out_2d.view(N_b, M_slots, d) if is_3d else o_out_2d
            aux = {
                "want_fetch": want_fetch.view(N_b, M_slots, H) if is_3d else want_fetch,
                "voi_score": voi_score.view(N_b, M_slots, H) if is_3d else voi_score,
                "bw_slots_q": bw_slots_q.view(N_b, M_slots, H) if is_3d else bw_slots_q,
            }
            return o_out, aux

        # Pure-PyTorch Eager Fallback (CPU or non-64/128 head_dim)
        return self._attend_frontier_eager(
            state, q, w_gate_logits, g_raw_logits, lanes,
            N_b=N_b, M_slots=M_slots, is_3d=is_3d, io_dtype=io_dtype,
            tau_bw=tau_bw, enable_raw_expand=enable_raw_expand,
            enable_l2_fetch_gate=enable_l2_fetch_gate, record_stats=record_stats,
        )

    def _attend_frontier_eager(
        self,
        state: RollingSlotPyramidState,
        q: torch.Tensor,
        w_gate_logits: torch.Tensor,
        g_raw_logits: torch.Tensor,
        lanes: torch.Tensor,
        *,
        N_b: int,
        M_slots: int,
        is_3d: bool,
        io_dtype: torch.dtype,
        tau_bw: float | torch.Tensor,
        enable_raw_expand: bool,
        enable_l2_fetch_gate: bool,
        record_stats: bool,
        local_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        sa = self.slot_attn
        N_q, H, dh = q.shape
        d = int(sa.d_model)
        dev = q.device
        in_train_grad = bool(sa.training and torch.is_grad_enabled())
        qf = q.float()

        use_qpos = local_t is not None
        if use_qpos:
            assert (
                local_t is not None
                and state.win_pos_start is not None
                and state.win_doc_id is not None
                and state.win_doc_start is not None
                and state.win_open_kv is not None
                and state.win_open_m is not None
                and state.win_open_disp is not None
                and state.win_open_start is not None
                and state.win_open_len is not None
                and state.win_page_cnt is not None
                and state.win_unclosed_cnt is not None
            )
            has_tok = (local_t >= 0) & (local_t < state.win_len)
            lt_safe = local_t.clamp(0, max(0, state.win_len - 1))
            cur_doc = state.win_doc_id[lanes, lt_safe]
            cur_pos = state.win_pos_start[lanes] + lt_safe
            n_vis = (cur_pos + 1 - state.win_doc_start[lanes, lt_safe]).clamp_min(1).float()
        else:
            cur_doc = state.last_doc_id[lanes]
            cur_lane_pos = state.lane_pos[lanes]
            cur_pos = (cur_lane_pos - 1).clamp_min(0)
            has_tok = state.has_any_token[lanes]
            n_vis = (cur_lane_pos - state.doc_start_pos[lanes]).clamp_min(1).float()

        log_nvis = torch.log(n_vis)
        inv_sqrt_dh = 1.0 / math.sqrt(float(dh))
        scale_ss = (1.0 + sa.ssmax_gamma.float().view(1, H) * log_nvis.view(N_q, 1)) * inv_sqrt_dh
        q_norm_scaled = torch.linalg.vector_norm(qf.detach(), dim=-1) * inv_sqrt_dh
        sink_f = sa.sink_sigma.float().view(1, H, 1).expand(N_q, H, 1)

        n_hs, n_hp = state.n_hist_slots, state.n_hist_pages
        if use_qpos:
            assert state.win_page_cnt is not None and state.win_unclosed_cnt is not None
            p_cnt_q = state.win_page_cnt[lanes, lt_safe]
            u_cnt_q = state.win_unclosed_cnt[lanes, lt_safe]
        else:
            p_cnt_q = state.lane_page_cnt[lanes]
            u_cnt_q = state.unclosed_cnt[lanes]
        P_max = int(p_cnt_q.max().item()) if state.n_total_pages > 0 else 0
        U_max = int(u_cnt_q.max().item()) if state.n_total_slots > 0 else 0

        if use_qpos:
            assert (
                state.win_open_kv is not None
                and state.win_open_m is not None
                and state.win_open_disp is not None
                and state.win_open_start is not None
                and state.win_open_len is not None
            )
            ok, ov = state.win_open_kv[lanes, lt_safe].split(dh, dim=-1)
            om = state.win_open_m[lanes, lt_safe].clamp_min(1e-6)
            o_disp = state.win_open_disp[lanes, lt_safe]
            o_start = state.win_open_start[lanes, lt_safe]
            o_len = state.win_open_len[lanes, lt_safe]
            o_valid = (o_len > 0) & has_tok.unsqueeze(-1)
        else:
            o_valid = state.has_open[lanes] & (state.open_doc[lanes] == cur_doc.unsqueeze(-1)) & has_tok.unsqueeze(-1)
            om = state.open_m[lanes].clamp_min(1e-6)
            ok = state.open_k_sum[lanes] / om.unsqueeze(-1)
            ov = state.open_v_sum[lanes] / om.unsqueeze(-1)
            with torch.no_grad():
                o_disp = (state.open_q_sum[lanes] / om.detach() - (ok.detach() ** 2).sum(dim=-1)).clamp_min(0.0).sqrt()
                o_start = state.open_start[lanes]
                o_len = state.open_len[lanes]

        w_skv, w_sm = state._get_win_slot_flat() if (U_max > 0 or P_max > 0) else (None, None)
        if P_max > 0:
            w_pkv, w_pm = state._get_win_page_flat()
            p_ids = state.lane_page_ids[lanes, :, :P_max]
            ar_p = torch.arange(P_max, device=dev, dtype=torch.int32).view(1, 1, P_max)
            p_safe = p_ids.clamp_min(0).to(dtype=torch.long)
            p_valid = (ar_p < p_cnt_q.unsqueeze(-1)) & (p_ids >= 0) & (state.page_doc[p_safe] == cur_doc.view(N_q, 1, 1)) & has_tok.view(N_q, 1, 1)
            p_scnt_q = state.page_slot_cnt[p_safe]
            p_disp_q = state.page_disp[p_safe]
            pk, pv = _gather_two_tier(state.hist_page_kv, w_pkv, p_ids, n_hp).split(dh, dim=-1)
            pm = _gather_two_tier(state.hist_page_m, w_pm, p_ids, n_hp)
        else:
            p_ids = torch.empty((N_q, H, 0), dtype=torch.int32, device=dev)
            p_valid = torch.empty((N_q, H, 0), dtype=torch.bool, device=dev)
            p_scnt_q = torch.empty((N_q, H, 0), dtype=torch.int32, device=dev)
            p_disp_q = torch.empty((N_q, H, 0), dtype=torch.float32, device=dev)
            pk = pv = torch.empty((N_q, H, 0, dh), dtype=torch.float32, device=dev)
            pm = torch.empty((N_q, H, 0), dtype=torch.float32, device=dev)

        if U_max > 0:
            if use_qpos:
                final_pc = state.lane_page_cnt[lanes]
                from_page = p_cnt_q < final_pc
                p_cap_l = int(state.lane_page_ids.size(-1))
                next_pid = torch.where(
                    from_page,
                    torch.gather(
                        state.lane_page_ids[lanes], -1,
                        p_cnt_q.clamp(0, max(0, p_cap_l - 1)).to(dtype=torch.long).unsqueeze(-1),
                    ).squeeze(-1),
                    p_cnt_q.new_full((), -1),
                )
                u_from_unclosed = state.unclosed_sids[lanes]
                if int(u_from_unclosed.size(-1)) < U_max:
                    u_from_unclosed = F.pad(u_from_unclosed, (0, U_max - int(u_from_unclosed.size(-1))), value=-1)
                else:
                    u_from_unclosed = u_from_unclosed[:, :, :U_max]
                if state.n_total_pages > 0:
                    pm_u = state.page_member_sids[next_pid.clamp_min(0).to(dtype=torch.long)]
                    if int(pm_u.size(-1)) < U_max:
                        pm_u = F.pad(pm_u, (0, U_max - int(pm_u.size(-1))), value=-1)
                    else:
                        pm_u = pm_u[:, :, :U_max]
                    u_ids = torch.where((from_page & (next_pid >= 0)).unsqueeze(-1), pm_u, u_from_unclosed)
                else:
                    u_ids = u_from_unclosed
            else:
                u_ids = state.unclosed_sids[lanes, :, :U_max]
            ar_u = torch.arange(U_max, device=dev, dtype=torch.int32).view(1, 1, U_max)
            u_safe = u_ids.clamp_min(0).to(dtype=torch.long)
            u_valid = (ar_u < u_cnt_q.unsqueeze(-1)) & (u_ids >= 0) & (state.slot_doc[u_safe] == cur_doc.view(N_q, 1, 1)) & has_tok.view(N_q, 1, 1)
            u_start_q = state.slot_start[u_safe]
            u_len_q = state.slot_len[u_safe]
            u_disp_q = state.slot_disp[u_safe]
            uk, uv = _gather_two_tier(state.hist_slot_kv, w_skv, u_ids, n_hs).split(dh, dim=-1)
            um = _gather_two_tier(state.hist_slot_m, w_sm, u_ids, n_hs)
        else:
            u_valid = torch.empty((N_q, H, 0), dtype=torch.bool, device=dev)
            u_start_q = torch.empty((N_q, H, 0), dtype=torch.int64, device=dev)
            u_len_q = torch.empty((N_q, H, 0), dtype=torch.int32, device=dev)
            u_disp_q = torch.empty((N_q, H, 0), dtype=torch.float32, device=dev)
            uk = uv = torch.empty((N_q, H, 0, dh), dtype=torch.float32, device=dev)
            um = torch.empty((N_q, H, 0), dtype=torch.float32, device=dev)

        neg_inf = float("-inf")
        dot_o = (qf * ok).sum(dim=-1, keepdim=True)
        lgt_o = torch.where(o_valid.unsqueeze(-1), scale_ss.unsqueeze(-1) * dot_o + torch.log(om.clamp_min(1e-12)).unsqueeze(-1), torch.full((N_q, H, 1), neg_inf, dtype=torch.float32, device=dev))
        dot_u = torch.einsum("qhd,qhcd->qhc", qf, uk) if U_max > 0 else torch.empty((N_q, H, 0), dtype=torch.float32, device=dev)
        lgt_u = torch.where(u_valid, scale_ss.unsqueeze(-1) * dot_u + torch.log(um.clamp_min(1e-12)), torch.full_like(dot_u, neg_inf)) if U_max > 0 else dot_u

        voi_score = torch.full((N_q, H), -20.0, dtype=torch.float32, device=dev)
        bw_slots_q = torch.zeros((N_q, H), dtype=torch.float32, device=dev)
        top_starts_all = top_lens_all = top_alpha_all = None

        if enable_l2_fetch_gate:
            dot_p = torch.einsum("qhd,qhcd->qhc", qf, pk) if P_max > 0 else torch.empty((N_q, H, 0), dtype=torch.float32, device=dev)
            lgt_p = torch.where(p_valid, scale_ss.unsqueeze(-1) * dot_p + torch.log(pm.clamp_min(1e-12)), torch.full_like(dot_p, neg_inf)) if P_max > 0 else dot_p
            hot_lgts = torch.cat([sink_f, lgt_p, lgt_u, lgt_o], dim=-1)
            hot_vals = torch.cat([pv, uv, ov.unsqueeze(2)], dim=2)
            lse_hot = torch.logsumexp(hot_lgts, dim=-1)
            prob_hot = F.softmax(hot_lgts, dim=-1)
            o_hot = torch.einsum("qhc,qhcd->qhd", prob_hot[..., 1:], hot_vals)

            with torch.no_grad():
                ndl_parts = []
                k2 = min(int(sa.l2_top_pages), P_max)
                if k2 > 0:
                    log_pcnt = torch.log(p_scnt_q.clamp_min(1).float())
                    gm_p = dot_p.detach() + q_norm_scaled.unsqueeze(-1) * p_disp_q * torch.sqrt((2.0 * log_pcnt).clamp_min(0.0))
                    lgt_ndl_p = (torch.log(pm.detach().clamp_min(1e-12)) - log_pcnt) + scale_ss.detach().unsqueeze(-1) * gm_p
                    top_gm_v, top_p_local = torch.topk(torch.where(p_valid, gm_p, torch.full_like(gm_p, -1e30)), k=k2, dim=-1)
                    top_p_valid = top_gm_v > -1e20
                    ndl_parts.append(torch.where(top_p_valid, torch.gather(lgt_ndl_p, -1, top_p_local), torch.full_like(top_gm_v, -1e30)))
                    l1_bw = (torch.gather(p_scnt_q.float(), -1, top_p_local) * top_p_valid.float()).sum(dim=-1)
                else:
                    top_p_local = torch.empty((N_q, H, 0), dtype=torch.long, device=dev)
                    top_p_valid = torch.empty((N_q, H, 0), dtype=torch.bool, device=dev)
                    l1_bw = torch.zeros((N_q, H), dtype=torch.float32, device=dev)
                if U_max > 0:
                    log_ul = torch.log(u_len_q.clamp_min(1).float())
                    gm_u = dot_u.detach() + q_norm_scaled.unsqueeze(-1) * u_disp_q * torch.sqrt((2.0 * log_ul).clamp_min(0.0))
                    lgt_nu = (torch.log(um.detach().clamp_min(1e-12)) - log_ul) + scale_ss.detach().unsqueeze(-1) * gm_u
                    ndl_parts.append(torch.where(u_valid & (u_len_q >= 2), lgt_nu, torch.full_like(lgt_nu, -1e30)).amax(dim=-1, keepdim=True))
                if ndl_parts:
                    ndl_all = torch.cat(ndl_parts, dim=-1)
                    voi_score = torch.where((ndl_all > -1e20).any(dim=-1), torch.logsumexp(ndl_all, dim=-1) - lse_hot.detach(), torch.full_like(lse_hot, -20.0))
                want_fetch = (voi_score > _prepare_tau_1d(tau_bw, H, dev)) & has_tok.unsqueeze(-1)
                if enable_raw_expand:
                    raw_hist_cap_est = max(0, min(32, max(0, int(sa.max_raw_tokens) - int(sa.raw_local_window))))
                    w_l0 = float(sa.d_raw) / float(2 * H * dh)
                    he = (cur_pos - int(sa.raw_local_window)).clamp(0, raw_hist_cap_est).float().unsqueeze(-1)
                    bw_slots_q = l1_bw + w_l0 * he
                else:
                    bw_slots_q = l1_bw

            if record_stats:
                with torch.no_grad():
                    valid_q_f = has_tok.unsqueeze(-1).expand(N_q, H).float()
                    v_sum = valid_q_f.sum()
                    w_sum = want_fetch.float().sum()
                    bw_used = (bw_slots_q * want_fetch.float()).sum()
                    sa._last_fetch_rate.copy_(w_sum / v_sum.clamp_min(1.0))
                    sa._last_bw_slots_per_tok.copy_(bw_used / v_sum.clamp_min(1.0))
                    sa._last_fetch_tanh_sat_frac.zero_()
                    if in_train_grad:
                        sa._step_fetch_cnt.add_(v_sum)
                        sa._step_fetch_hard.add_(w_sum)
                        sa._step_bw_slots_sum.add_(bw_used)
                        sa._step_bw_tok_cnt.add_(v_sum)

            if P_max > 0 and k2 > 0:
                exp_m = torch.zeros_like(p_valid).scatter_(2, top_p_local.clamp(0, P_max - 1), top_p_valid)
                lgt_p_unexp = torch.where(p_valid & (~exp_m), lgt_p, torch.full_like(lgt_p, neg_inf))
                tp_g = torch.where(top_p_valid, torch.gather(p_ids, 2, top_p_local.clamp(0, P_max - 1)), torch.zeros_like(top_p_local)).to(dtype=torch.long)
                exp_sids = state.page_member_sids[tp_g].reshape(N_q, H, -1)
                exp_sval = (exp_sids >= 0) & top_p_valid.unsqueeze(-1).expand(N_q, H, k2, state.page_cap).reshape(N_q, H, -1)
                ek, ev = _gather_two_tier(state.hist_slot_kv, w_skv, exp_sids, n_hs).split(dh, dim=-1)
                em = _gather_two_tier(state.hist_slot_m, w_sm, exp_sids, n_hs)
                lgt_e = torch.where(exp_sval, scale_ss.unsqueeze(-1) * torch.einsum("qhd,qhcd->qhc", qf, ek) + torch.log(em.clamp_min(1e-12)), torch.full((N_q, H, exp_sids.size(-1)), neg_inf, dtype=torch.float32, device=dev))
                es_s = exp_sids.clamp_min(0).to(dtype=torch.long)
                full_lgts = torch.cat([sink_f, lgt_p_unexp, lgt_e, lgt_u, lgt_o], dim=-1)
                full_vals = torch.cat([pv, ev, uv, ov.unsqueeze(2)], dim=2)
                prob_f = F.softmax(full_lgts, dim=-1)
                o_coarse = torch.where(want_fetch.unsqueeze(-1), torch.einsum("qhc,qhcd->qhd", prob_f[..., 1:], full_vals), o_hot)
                l1_p = prob_f[..., 1 + P_max:]
                l1_val = torch.cat([exp_sval, u_valid, o_valid.unsqueeze(-1)], dim=-1)
                l1_st = torch.cat([state.slot_start[es_s], u_start_q, o_start.unsqueeze(-1)], dim=-1)
                l1_ln = torch.cat([state.slot_len[es_s], u_len_q, o_len.unsqueeze(-1)], dim=-1)
                l1_dp = torch.cat([state.slot_disp[es_s], u_disp_q, o_disp.unsqueeze(-1)], dim=-1)
            else:
                o_coarse = o_hot
                l1_p = prob_hot[..., 1 + P_max:]
                l1_val = torch.cat([u_valid, o_valid.unsqueeze(-1)], dim=-1)
                l1_st = torch.cat([u_start_q, o_start.unsqueeze(-1)], dim=-1)
                l1_ln = torch.cat([u_len_q, o_len.unsqueeze(-1)], dim=-1)
                l1_dp = torch.cat([u_disp_q, o_disp.unsqueeze(-1)], dim=-1)

            alpha_eff = (l1_p * F.softplus(sa.beta0.float().view(1, H, 1) + sa.beta1.float().view(1, H, 1) * l1_dp)) / l1_ln.clamp_min(1).float()
            K_eff = min(int(sa.raw_top_slots), int(l1_p.size(-1)))
            if K_eff > 0:
                tv, ti = torch.topk(torch.where(l1_val & (l1_ln >= 2) & want_fetch.unsqueeze(-1), alpha_eff.detach(), torch.full_like(alpha_eff, -1.0)), k=K_eff, dim=-1)
                tok = tv > 0.0
                top_starts_all = torch.where(tok, torch.gather(l1_st, -1, ti), torch.full_like(ti, -1))
                top_lens_all = torch.where(tok, torch.gather(l1_ln, -1, ti), torch.zeros_like(ti))
                top_alpha_all = torch.where(tok, torch.gather(alpha_eff, -1, ti), torch.zeros_like(tv))
        else:
            want_fetch = has_tok.unsqueeze(-1).expand(N_q, H)
            if P_max > 0:
                asids = state.page_member_sids[p_ids.clamp_min(0).to(dtype=torch.long)].reshape(N_q, H, -1)
                asval = (asids >= 0) & p_valid.unsqueeze(-1).expand(N_q, H, P_max, state.page_cap).reshape(N_q, H, -1)
                ek, ev = _gather_two_tier(state.hist_slot_kv, w_skv, asids, n_hs).split(dh, dim=-1)
                em = _gather_two_tier(state.hist_slot_m, w_sm, asids, n_hs)
                lgt_e = torch.where(asval, scale_ss.unsqueeze(-1) * torch.einsum("qhd,qhcd->qhc", qf, ek) + torch.log(em.clamp_min(1e-12)), torch.full((N_q, H, asids.size(-1)), neg_inf, dtype=torch.float32, device=dev))
                as_s = asids.clamp_min(0).to(dtype=torch.long)
                e_st, e_ln, e_dp = state.slot_start[as_s], state.slot_len[as_s], state.slot_disp[as_s]
            else:
                asval = torch.empty((N_q, H, 0), dtype=torch.bool, device=dev)
                ev = torch.empty((N_q, H, 0, dh), dtype=torch.float32, device=dev)
                lgt_e = torch.empty((N_q, H, 0), dtype=torch.float32, device=dev)
                e_st = torch.empty((N_q, H, 0), dtype=torch.int64, device=dev)
                e_ln = torch.empty((N_q, H, 0), dtype=torch.int32, device=dev)
                e_dp = torch.empty((N_q, H, 0), dtype=torch.float32, device=dev)
            prob_all = F.softmax(torch.cat([sink_f, lgt_e, lgt_u, lgt_o], dim=-1), dim=-1)
            o_coarse = torch.einsum("qhc,qhcd->qhd", prob_all[..., 1:], torch.cat([ev, uv, ov.unsqueeze(2)], dim=2))
            l1_p = prob_all[..., 1:]
            l1_val = torch.cat([asval, u_valid, o_valid.unsqueeze(-1)], dim=-1)
            l1_st = torch.cat([e_st, u_start_q, o_start.unsqueeze(-1)], dim=-1)
            l1_ln = torch.cat([e_ln, u_len_q, o_len.unsqueeze(-1)], dim=-1)
            l1_dp = torch.cat([e_dp, u_disp_q, o_disp.unsqueeze(-1)], dim=-1)
            alpha_eff = (l1_p * F.softplus(sa.beta0.float().view(1, H, 1) + sa.beta1.float().view(1, H, 1) * l1_dp)) / l1_ln.clamp_min(1).float()
            K_eff = min(int(sa.raw_top_slots), int(l1_p.size(-1)))
            if K_eff > 0:
                tv, ti = torch.topk(torch.where(l1_val & (l1_ln >= 2), alpha_eff.detach(), torch.full_like(alpha_eff, -1.0)), k=K_eff, dim=-1)
                tok = tv > 0.0
                top_starts_all = torch.where(tok, torch.gather(l1_st, -1, ti), torch.full_like(ti, -1))
                top_lens_all = torch.where(tok, torch.gather(l1_ln, -1, ti), torch.zeros_like(ti))
                top_alpha_all = torch.where(tok, torch.gather(alpha_eff, -1, ti), torch.zeros_like(tv))

        o_coarse_flat = o_coarse.to(dtype=io_dtype).reshape(N_q, d) * torch.sigmoid(w_gate_logits)

        if enable_raw_expand and state.n_total_raw > 0:
            q_raw = sa._project_q_raw(q.unsqueeze(1)).squeeze(1).float()
            theta_f = sa.theta_raw.float()
            W_loc = int(sa.raw_local_window)
            hist_cap = max(0, int(sa.max_raw_tokens) - W_loc)
            M_hist = state.max_hist_tokens
            w_rkv = state._get_win_raw_flat()
            n_hr = state.n_hist_raw
            d_half = state.d_raw_half

            loc_pos = cur_pos.unsqueeze(1) + torch.arange(-W_loc, 0, device=dev, dtype=torch.int64).unsqueeze(0)
            loc_ring = loc_pos.clamp_min(0) % M_hist
            lc = lanes.unsqueeze(1)
            loc_rids = state.lane_raw_ids[lc, loc_ring]
            loc_val = (loc_pos >= 0) & has_tok.unsqueeze(1) & (loc_rids >= 0) & (state.lane_raw_pos[lc, loc_ring] == loc_pos) & (state.lane_raw_docs[lc, loc_ring] == cur_doc.unsqueeze(1))
            loc_k, loc_v = _gather_two_tier(state.hist_raw_kv, w_rkv, loc_rids, n_hr).float().split(d_half, dim=-1)
            loc_lgt = torch.where(loc_val.unsqueeze(1), torch.einsum("qhd,qcd->qhc", q_raw, loc_k) * inv_sqrt_dh, torch.full((N_q, H, W_loc), neg_inf, dtype=torch.float32, device=dev))
            theta_q = theta_f.view(1, H, 1).expand(N_q, H, 1)

            if hist_cap > 0 and top_starts_all is not None and top_lens_all is not None and top_alpha_all is not None:
                loc_start = (cur_pos - W_loc).clamp_min(0).view(N_q, 1, 1)
                h_len = ((top_starts_all + top_lens_all).clamp_max(loc_start) - top_starts_all).clamp_min(0)
                cum = torch.cumsum(h_len, dim=-1)
                j_ar = torch.arange(hist_cap, device=dev, dtype=torch.int64).view(1, 1, hist_cap)
                slot_i = (j_ar.unsqueeze(-1) >= cum.unsqueeze(-2)).sum(dim=-1).clamp(0, h_len.size(-1) - 1)
                hist_pos = torch.gather(top_starts_all, -1, slot_i) + (j_ar - torch.gather(cum - h_len, -1, slot_i))
                h_ring = hist_pos.clamp_min(0) % M_hist
                l3 = lanes.view(N_q, 1, 1).expand(N_q, H, hist_cap)
                h_rids = state.lane_raw_ids[l3, h_ring]
                h_val = (j_ar < cum[..., -1].unsqueeze(-1)) & want_fetch.unsqueeze(-1) & (hist_pos >= 0) & has_tok.view(N_q, 1, 1) & (h_rids >= 0) & (state.lane_raw_pos[l3, h_ring] == hist_pos) & (state.lane_raw_docs[l3, h_ring] == cur_doc.view(N_q, 1, 1))
                hk, hv = _gather_two_tier(state.hist_raw_kv, w_rkv, h_rids, n_hr).float().split(d_half, dim=-1)
                log_al = torch.log(torch.gather(top_alpha_all, -1, slot_i).clamp_min(1e-6))
                h_lgt = torch.where(h_val, torch.einsum("qhd,qhcd->qhc", q_raw, hk) * inv_sqrt_dh + float(sa.raw_lambda_route) * (log_al - log_al.detach()), torch.full((N_q, H, hist_cap), neg_inf, dtype=torch.float32, device=dev))
                p_c = F.softmax(torch.cat([loc_lgt, h_lgt, theta_q], dim=-1), dim=-1)
                o_raw = torch.einsum("qhc,qcd->qhd", p_c[..., :W_loc], loc_v) + torch.einsum("qhc,qhcd->qhd", p_c[..., W_loc:-1], hv)
            else:
                p_loc = F.softmax(torch.cat([loc_lgt, theta_q], dim=-1), dim=-1)
                o_raw = torch.einsum("qhc,qcd->qhd", p_loc[..., :-1], loc_v)
                if in_train_grad and (sa.beta0.requires_grad or sa.beta1.requires_grad):
                    o_raw = o_raw + ((sa.beta0.sum() + sa.beta1.sum()) * 0.0).to(dtype=o_raw.dtype)

            o_raw_normed = sa.raw_norm(o_raw.reshape(N_q, d).to(dtype=io_dtype))
            g_raw_val = torch.sigmoid(g_raw_logits)
            if sa.training and sa.raw_drop_prob > 0.0:
                keep_raw = (torch.rand((N_q, 1), device=dev) >= sa.raw_drop_prob).to(dtype=o_raw_normed.dtype)
                o_raw_gated = g_raw_val * o_raw_normed * keep_raw
            else:
                o_raw_gated = g_raw_val * o_raw_normed
            if record_stats:
                with torch.no_grad():
                    sa._last_g_raw_mean.copy_(g_raw_val.detach().float().mean())
                    if top_lens_all is not None:
                        sa._last_raw_expand_ratio.copy_((top_lens_all.detach() >= 2).float().mean())
            o_total = o_coarse_flat + o_raw_gated
        else:
            o_total = o_coarse_flat

        o_out_2d = _run_bf16_linear(sa.wo, o_total)
        o_out = o_out_2d.view(N_b, M_slots, d) if is_3d else o_out_2d
        aux = {
            "want_fetch": want_fetch.view(N_b, M_slots, H) if is_3d else want_fetch,
            "voi_score": voi_score.view(N_b, M_slots, H) if is_3d else voi_score,
            "bw_slots_q": bw_slots_q.view(N_b, M_slots, H) if is_3d else bw_slots_q,
        }
        return o_out, aux

    @torch.no_grad()
    def detach_window(self, state: RollingSlotPyramidState) -> RollingSlotPyramidState:
        """Detach current-window autograd graphs and compact history beyond `max_hist_tokens`."""
        B = state.batch_size
        H = state.n_head
        dh = state.head_dim
        dev = state.lane_pos.device
        M_hist = state.max_hist_tokens
        min_keep_pos = (state.lane_pos - M_hist).clamp_min(0)

        def _cat_pool(hist_t: torch.Tensor, chunks: tuple[torch.Tensor, ...]) -> torch.Tensor:
            if not chunks:
                return hist_t.detach()
            parts = ([hist_t.detach()] if hist_t.size(0) > 0 else []) + [c.detach() for c in chunks]
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

        all_raw_kv = _cat_pool(state.hist_raw_kv, state.win_raw_kv_chunks)
        all_slot_kv = _cat_pool(state.hist_slot_kv, state.win_slot_kv_chunks)
        all_slot_m = _cat_pool(state.hist_slot_m, state.win_slot_m_chunks)
        all_page_kv = _cat_pool(state.hist_page_kv, state.win_page_kv_chunks)
        all_page_m = _cat_pool(state.hist_page_m, state.win_page_m_chunks)

        slot_disp_v = state.slot_disp
        slot_start_v = state.slot_start
        slot_len_v = state.slot_len
        slot_doc_v = state.slot_doc
        page_disp_v = state.page_disp
        page_doc_v = state.page_doc
        page_scnt_v = state.page_slot_cnt
        page_end_v = state.page_end_pos
        page_members_v = state.page_member_sids

        # 1. Compact L0 raw ring buffer
        raw_keep = (state.lane_raw_ids >= 0) & (state.lane_raw_pos >= min_keep_pos.unsqueeze(1))
        live_rids = state.lane_raw_ids[raw_keep].to(dtype=torch.long)
        n_live_r = int(live_rids.numel())
        if n_live_r > 0:
            new_hist_raw_kv = all_raw_kv[live_rids].contiguous()
            new_lane_raw_ids = torch.full_like(state.lane_raw_ids, -1)
            new_lane_raw_ids[raw_keep] = torch.arange(n_live_r, device=dev, dtype=torch.int32)
            new_lane_raw_docs = torch.where(raw_keep, state.lane_raw_docs, state.lane_raw_docs.new_full((), -1))
            new_lane_raw_pos = torch.where(raw_keep, state.lane_raw_pos, state.lane_raw_pos.new_full((), -1))
        else:
            new_hist_raw_kv = torch.empty((0, 2 * state.d_raw_half), dtype=state.compute_dtype, device=dev)
            new_lane_raw_ids = torch.full_like(state.lane_raw_ids, -1)
            new_lane_raw_docs = torch.full_like(state.lane_raw_docs, -1)
            new_lane_raw_pos = torch.full_like(state.lane_raw_pos, -1)

        # 2. Compact L2 closed pages
        P_cur = int(state.lane_page_ids.size(-1))
        P_max_new = 0
        max_pslots_new = 0
        if P_cur > 0 and all_page_kv.size(0) > 0:
            ar_p = torch.arange(P_cur, device=dev, dtype=torch.int32).view(1, 1, P_cur)
            p_in = (ar_p < state.lane_page_cnt.unsqueeze(-1)) & (state.lane_page_ids >= 0)
            p_safe = state.lane_page_ids.clamp_min(0).to(dtype=torch.long)
            p_keep = p_in & (page_end_v[p_safe] >= min_keep_pos.view(B, 1, 1))
            order_p = torch.argsort((~p_keep).to(dtype=torch.int8), dim=-1, stable=True)
            sorted_pids = torch.gather(state.lane_page_ids, -1, order_p)
            sorted_pkeep = torch.gather(p_keep, -1, order_p)
            new_p_cnt = p_keep.sum(dim=-1).to(dtype=torch.int32)
            P_max_new = int(new_p_cnt.max().item()) if new_p_cnt.numel() > 0 else 0
            P_cap_new = max(64, P_max_new + 64)
            kept_pids_trim = sorted_pids[:, :, :P_max_new]
            kept_pkeep_trim = sorted_pkeep[:, :, :P_max_new]
            live_pids = kept_pids_trim[kept_pkeep_trim].to(dtype=torch.long)
            n_live_p = int(live_pids.numel())
            if n_live_p > 0:
                new_hist_page_kv = all_page_kv[live_pids].contiguous()
                new_hist_page_m = all_page_m[live_pids].contiguous()
                new_page_disp = page_disp_v[live_pids].contiguous()
                new_page_doc = page_doc_v[live_pids].contiguous()
                new_page_scnt = page_scnt_v[live_pids].contiguous()
                new_page_end = page_end_v[live_pids].contiguous()
                old_page_members = page_members_v[live_pids].contiguous()
                max_pslots_new = int(new_page_scnt.max().item())
                new_lane_page_ids = torch.full((B, H, P_cap_new), -1, dtype=torch.int32, device=dev)
                reidx_p = torch.full_like(kept_pids_trim, -1)
                reidx_p[kept_pkeep_trim] = torch.arange(n_live_p, device=dev, dtype=torch.int32)
                new_lane_page_ids[:, :, :P_max_new] = reidx_p
            else:
                new_hist_page_kv = torch.empty((0, 2 * dh), dtype=torch.float32, device=dev)
                new_hist_page_m = torch.empty((0,), dtype=torch.float32, device=dev)
                new_page_disp = torch.empty((0,), dtype=torch.float32, device=dev)
                new_page_doc = torch.empty((0,), dtype=torch.int32, device=dev)
                new_page_scnt = torch.empty((0,), dtype=torch.int32, device=dev)
                new_page_end = torch.empty((0,), dtype=torch.int64, device=dev)
                old_page_members = torch.empty((0, state.page_cap), dtype=torch.int32, device=dev)
                new_lane_page_ids = torch.full((B, H, 64), -1, dtype=torch.int32, device=dev)
                new_p_cnt = torch.zeros((B, H), dtype=torch.int32, device=dev)
        else:
            new_hist_page_kv = torch.empty((0, 2 * dh), dtype=torch.float32, device=dev)
            new_hist_page_m = torch.empty((0,), dtype=torch.float32, device=dev)
            new_page_disp = torch.empty((0,), dtype=torch.float32, device=dev)
            new_page_doc = torch.empty((0,), dtype=torch.int32, device=dev)
            new_page_scnt = torch.empty((0,), dtype=torch.int32, device=dev)
            new_page_end = torch.empty((0,), dtype=torch.int64, device=dev)
            old_page_members = torch.empty((0, state.page_cap), dtype=torch.int32, device=dev)
            new_lane_page_ids = torch.full((B, H, 64), -1, dtype=torch.int32, device=dev)
            new_p_cnt = torch.zeros((B, H), dtype=torch.int32, device=dev)

        # 3. Compact L1 closed slots
        U_cur = int(state.unclosed_sids.size(-1))
        if U_cur > 0 and all_slot_kv.size(0) > 0:
            ar_u = torch.arange(U_cur, device=dev, dtype=torch.int32).view(1, 1, U_cur)
            u_in = (ar_u < state.unclosed_cnt.unsqueeze(-1)) & (state.unclosed_sids >= 0)
            u_safe = state.unclosed_sids.clamp_min(0).to(dtype=torch.long)
            u_end = slot_start_v[u_safe] + slot_len_v[u_safe].to(dtype=torch.int64) - 1
            u_keep = u_in & (u_end >= min_keep_pos.view(B, 1, 1))
            order_u = torch.argsort((~u_keep).to(dtype=torch.int8), dim=-1, stable=True)
            sorted_usids = torch.gather(state.unclosed_sids, -1, order_u)
            sorted_ukeep = torch.gather(u_keep, -1, order_u)
            new_u_cnt = u_keep.sum(dim=-1).to(dtype=torch.int32)
            U_max_new = int(new_u_cnt.max().item()) if new_u_cnt.numel() > 0 else 0
            U_cap_new = max(state.page_cap, U_max_new)
            kept_usids_trim = sorted_usids[:, :, :U_max_new]
            kept_ukeep_trim = sorted_ukeep[:, :, :U_max_new]
        else:
            new_u_cnt = torch.zeros((B, H), dtype=torch.int32, device=dev)
            U_max_new = 0
            U_cap_new = state.page_cap
            kept_usids_trim = torch.empty((B, H, 0), dtype=torch.int32, device=dev)
            kept_ukeep_trim = torch.empty((B, H, 0), dtype=torch.bool, device=dev)

        pm_valid = old_page_members >= 0
        live_sids_p = old_page_members[pm_valid].to(dtype=torch.long)
        live_sids_u = kept_usids_trim[kept_ukeep_trim].to(dtype=torch.long)
        n_sp = int(live_sids_p.numel())
        n_su = int(live_sids_u.numel())
        n_live_s = n_sp + n_su

        if n_live_s > 0:
            live_sids = torch.cat([live_sids_p, live_sids_u], dim=0)
            new_hist_slot_kv = all_slot_kv[live_sids].contiguous()
            new_hist_slot_m = all_slot_m[live_sids].contiguous()
            new_slot_disp = slot_disp_v[live_sids].contiguous()
            new_slot_start = slot_start_v[live_sids].contiguous()
            new_slot_len = slot_len_v[live_sids].contiguous()
            new_slot_doc = slot_doc_v[live_sids].contiguous()

            new_page_members = torch.full_like(old_page_members, -1)
            if n_sp > 0:
                new_page_members[pm_valid] = torch.arange(0, n_sp, device=dev, dtype=torch.int32)
            new_unclosed_sids = torch.full((B, H, U_cap_new), -1, dtype=torch.int32, device=dev)
            if n_su > 0:
                reidx_u = torch.full_like(kept_usids_trim, -1)
                reidx_u[kept_ukeep_trim] = torch.arange(n_sp, n_sp + n_su, device=dev, dtype=torch.int32)
                new_unclosed_sids[:, :, :U_max_new] = reidx_u
        else:
            new_hist_slot_kv = torch.empty((0, 2 * dh), dtype=torch.float32, device=dev)
            new_hist_slot_m = torch.empty((0,), dtype=torch.float32, device=dev)
            new_slot_disp = torch.empty((0,), dtype=torch.float32, device=dev)
            new_slot_start = torch.empty((0,), dtype=torch.int64, device=dev)
            new_slot_len = torch.empty((0,), dtype=torch.int32, device=dev)
            new_slot_doc = torch.empty((0,), dtype=torch.int32, device=dev)
            new_page_members = torch.full_like(old_page_members, -1)
            new_unclosed_sids = torch.full((B, H, state.page_cap), -1, dtype=torch.int32, device=dev)

        has_u = new_u_cnt > 0
        if U_max_new > 0 and n_su > 0:
            u_mask_f = (new_unclosed_sids[:, :, :U_max_new] >= 0).float()
            u_idx_s = new_unclosed_sids[:, :, :U_max_new].clamp_min(0).to(dtype=torch.long)
            um_v = new_hist_slot_m[u_idx_s].clamp_min(1e-6) * u_mask_f
            uk_v, uv_v = new_hist_slot_kv[u_idx_s].split(dh, dim=-1)
            new_pending_m = um_v.sum(dim=-1)
            new_pending_k = (um_v.unsqueeze(-1) * uk_v).sum(dim=2)
            new_pending_v = (um_v.unsqueeze(-1) * uv_v).sum(dim=2)
            new_pending_q = (um_v * (uk_v * uk_v).sum(dim=-1)).sum(dim=-1)
            new_pending_doc = torch.where(has_u, state.pending_doc, state.pending_doc.new_full((), -1))
            last_u_col = (new_u_cnt - 1).clamp_min(0).to(dtype=torch.long)
            last_u_sid = torch.gather(new_unclosed_sids[:, :, :U_max_new], -1, last_u_col.unsqueeze(-1)).squeeze(-1).clamp_min(0).to(dtype=torch.long)
            new_pending_end = torch.where(
                has_u,
                new_slot_start[last_u_sid] + new_slot_len[last_u_sid].to(dtype=torch.int64) - 1,
                state.pending_end_pos.new_zeros(()),
            )
        else:
            new_pending_m = torch.zeros((B, H), dtype=torch.float32, device=dev)
            new_pending_k = torch.zeros((B, H, dh), dtype=torch.float32, device=dev)
            new_pending_v = torch.zeros((B, H, dh), dtype=torch.float32, device=dev)
            new_pending_q = torch.zeros((B, H), dtype=torch.float32, device=dev)
            new_pending_doc = torch.full((B, H), -1, dtype=torch.int32, device=dev)
            new_pending_end = torch.zeros((B, H), dtype=torch.int64, device=dev)

        return RollingSlotPyramidState(
            batch_size=state.batch_size, n_head=state.n_head, head_dim=state.head_dim,
            d_raw_half=state.d_raw_half, max_hist_tokens=state.max_hist_tokens,
            page_size=state.page_size, adaptive_pages=state.adaptive_pages,
            page_min_slots=state.page_min_slots, page_max_slots=state.page_max_slots,
            page_cap=state.page_cap, compute_dtype=state.compute_dtype,
            lane_pos=state.lane_pos.detach().clone(),
            doc_start_pos=state.doc_start_pos.detach().clone(),
            last_doc_id=state.last_doc_id.detach().clone(),
            last_mod_id=state.last_mod_id.detach().clone(),
            has_any_token=state.has_any_token.detach().clone(),
            last_k=state.last_k.detach().clone(),
            has_open=state.has_open.detach().clone(),
            open_k_sum=state.open_k_sum.detach().clone(),
            open_v_sum=state.open_v_sum.detach().clone(),
            open_m=state.open_m.detach().clone(),
            open_q_sum=state.open_q_sum.detach().clone(),
            open_start=state.open_start.detach().clone(),
            open_len=state.open_len.detach().clone(),
            open_doc=state.open_doc.detach().clone(),
            hist_slot_kv=new_hist_slot_kv, hist_slot_m=new_hist_slot_m,
            slot_disp_buf=new_slot_disp, slot_start_buf=new_slot_start,
            slot_len_buf=new_slot_len, slot_doc_buf=new_slot_doc,
            win_slot_kv_chunks=(), win_slot_m_chunks=(), n_win_slots=0,
            prev_slot_k=state.prev_slot_k.detach().clone(),
            prev_slot_doc=state.prev_slot_doc.detach().clone(),
            has_prev_slot=state.has_prev_slot.detach().clone(),
            unclosed_sids=new_unclosed_sids, unclosed_cnt=new_u_cnt,
            pending_k_sum=new_pending_k, pending_v_sum=new_pending_v,
            pending_m_sum=new_pending_m, pending_q_sum=new_pending_q,
            pending_doc=new_pending_doc, pending_end_pos=new_pending_end,
            hist_page_kv=new_hist_page_kv, hist_page_m=new_hist_page_m,
            page_disp_buf=new_page_disp, page_doc_buf=new_page_doc,
            page_slot_cnt_buf=new_page_scnt, page_end_pos_buf=new_page_end,
            page_member_sids_buf=new_page_members,
            win_page_kv_chunks=(), win_page_m_chunks=(), n_win_pages=0,
            lane_page_ids=new_lane_page_ids, lane_page_cnt=new_p_cnt,
            hist_raw_kv=new_hist_raw_kv, win_raw_kv_chunks=(), n_win_raw=0,
            lane_raw_ids=new_lane_raw_ids, lane_raw_docs=new_lane_raw_docs, lane_raw_pos=new_lane_raw_pos,
            max_lane_pages=P_max_new, max_unclosed_slots=U_max_new, max_page_slots=max_pslots_new,
        )


__all__ = [
    "RollingSlotPyramidState",
    "StreamingSlotPyramidV5",
    "check_stream_pyramid_zero_spill",
]
