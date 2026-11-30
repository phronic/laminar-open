// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/mimo_v2/mimo_gpu_ops.hpp"

#include <cmath>

namespace laminar::mimo::ops {

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int sh = 1; sh < 64; sh <<= 1) v += __shfl_xor(v, sh);
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    for (int sh = 1; sh < 64; sh <<= 1) v = fmaxf(v, __shfl_xor(v, sh));
    return v;
}

__global__ void mimo_router_topk_kernel(
    const float* logits, const float* bias, int32_t* out_ids, float* out_tw, int M, int E, int topk) {
    int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    const float* row = logits + static_cast<size_t>(m) * E;
    float scores[256];
    float choice[256];
    for (int e = 0; e < E; ++e) {
        float s = 1.0f / (1.0f + expf(-row[e]));
        scores[e] = s;
        choice[e] = s + bias[e];
    }
    int32_t picked[16];
    float picked_s[16];
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        int best_e = 0;
        float best_v = -1e30f;
        for (int e = 0; e < E; ++e) {
            if (choice[e] > best_v) {
                best_v = choice[e];
                best_e = e;
            }
        }
        choice[best_e] = -1e30f;
        picked[k] = best_e;
        picked_s[k] = scores[best_e];
        sum += scores[best_e];
    }
    float inv = 1.0f / (sum + 1e-20f);
    for (int k = 0; k < topk; ++k) {
        out_ids[m * topk + k] = picked[k];
        out_tw[m * topk + k] = picked_s[k] * inv;
    }
}

struct DflashScatterPtrs {
    const uint16_t* k_norm[5];
    uint16_t* k_cache[5];
    uint16_t* v_cache[5];
};

__global__ void dflash_ctx_kv_scatter_kernel(
    const uint16_t* flat_kv, DflashScatterPtrs ptrs,
    const uint16_t* cos_sin_swa, const int64_t* positions, const int64_t* kv_locs,
    int64_t k_stride_tok, int64_t v_stride_tok, int M, int nkv, float eps, float v_scale) {
    int bid = blockIdx.x;
    int h = bid % nkv;
    int tmp = bid / nkv;
    int l = tmp % 5;
    int m = tmp / 5;
    if (m >= M) return;
    int d = threadIdx.x;
    if (d >= 128) return;

    int64_t pos = positions[m];
    int64_t loc = kv_locs[m];
    if (loc < 0) return;
    const size_t layer_stride = static_cast<size_t>(2 * nkv) * 128;
    const uint16_t* base = flat_kv + static_cast<size_t>(m) * (5 * layer_stride) + static_cast<size_t>(l) * layer_stride;
    const uint16_t* kr = base + static_cast<size_t>(h) * 128;
    const uint16_t* vr = base + static_cast<size_t>(nkv + h) * 128;

    float kv = bf16_to_f32(kr[d]);
    float vv = bf16_to_f32(vr[d]) * v_scale;

    __shared__ float sk[128], sm[2];
    float ss = wave_sum(kv * kv);
    if ((d & 63) == 0) sm[d >> 6] = ss;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1]) / 128.0f + eps);
    float kn = kv * inv * bf16_to_f32(ptrs.k_norm[l][d]);
    sk[d] = kn;
    __syncthreads();

    float k_rot = kn;
    if (d < 64) {
        int pair = (d < 32) ? (d + 32) : (d - 32);
        int ci = (d < 32) ? d : (d - 32);
        const uint16_t* cs = cos_sin_swa + pos * 64;
        float cv = bf16_to_f32(cs[ci]);
        float sv = bf16_to_f32(cs[32 + ci]);
        k_rot = (d < 32) ? (kn * cv - sk[pair] * sv) : (kn * cv + sk[pair] * sv);
    }
    ptrs.k_cache[l][loc * k_stride_tok + h * 128 + d] = f32_to_bf16(k_rot);
    ptrs.v_cache[l][loc * v_stride_tok + h * 128 + d] = f32_to_bf16(vv);
}

__global__ void capture_aux_slot_kernel(const uint16_t* resid, uint16_t* aux_cat, int slot_idx, int M, int H) {
    int m = blockIdx.x;
    if (m >= M) return;
    const uint4* src = reinterpret_cast<const uint4*>(resid + static_cast<size_t>(m) * H);
    uint4* dst = reinterpret_cast<uint4*>(aux_cat + static_cast<size_t>(m) * (5 * H) + static_cast<size_t>(slot_idx) * H);
    int n_vec = H >> 3;
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) dst[i] = src[i];
}

__device__ __forceinline__ float4 swa_dequant4(uint32_t packed, float scale) {
    // Match the runtime weight decoder's zero treatment of the FNUZ 0x80 sentinel.
    packed &= ((packed & 0x7f7f7f7fu) + 0x7f7f7f7fu) | 0x7f7f7f7fu;
    const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(packed, false);
    const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(packed, true);
    return make_float4(lo[0] * scale, lo[1] * scale, hi[0] * scale, hi[1] * scale);
}

// One CTA owns an entire scale group (one row or one 128x128 tile). Keep its
// dequantized values in registers across the amax reduction; neither output
// depends on the other's rounding and no temporary allocation is needed.
template<bool PerRow>
__global__ void requant_swa_kv_tp8_kernel(
    const uint8_t* __restrict__ src, const float* __restrict__ sq, int sub,
    uint8_t* __restrict__ dst, float* __restrict__ scales) {
    const int tid = threadIdx.x;
    const int row0 = PerRow ? blockIdx.x : blockIdx.y * 128 + tid / 32;
    const int col0 = PerRow ? tid * 4 : blockIdx.x * 128 + (tid % 32) * 4;
    constexpr int packs = PerRow ? 4 : 16;
    constexpr int row_step = PerRow ? 0 : 8, col_step = PerRow ? 1024 : 0;
    float4 values[packs];
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < packs; ++i) {
        const int row = row0 + i * row_step, col = col0 + i * col_step;
        if (!PerRow && row >= 320) continue;  // final tile has only 64 rows
        const int src_row = row < 192 ? 3072 + sub * 192 + row : 3456 + sub * 128 + (row - 192);
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(src + src_row * 4096 + col);
        const float4 v = swa_dequant4(packed, sq[(src_row / 128) * 32 + col / 128]);
        values[i] = v;
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    __shared__ float sm[4];
    am = wave_max(am);
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    if (tid == 0) {
        const float peak = fmaxf(1e-10f, fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])));
        scales[blockIdx.y * 32 + blockIdx.x] = peak * (1.0f / 240.0f);
        sm[0] = 240.0f / peak;
    }
    __syncthreads();
    const float inv = sm[0];
#pragma unroll
    for (int i = 0; i < packs; ++i) {
        const int row = row0 + i * row_step, col = col0 + i * col_step;
        if (!PerRow && row >= 320) continue;
        const float4 v = values[i];
        const int lo = __builtin_amdgcn_cvt_pk_fp8_f32(v.x * inv, v.y * inv, 0, false);
        *reinterpret_cast<uint32_t*>(dst + row * 4096 + col) =
            __builtin_amdgcn_cvt_pk_fp8_f32(v.z * inv, v.w * inv, lo, true);
    }
}

// Pack FP8 QKV [N, K] -> [N/16, K/128, 2, 4, 16, 16]
__global__ void pack_fp8_qkv_kernel(const uint8_t* src, uint8_t* dst, int N, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    int r = static_cast<int>(idx / K);
    int c = static_cast<int>(idx % K);
    int n16 = r >> 4, nr = r & 15;
    int k128 = c >> 7, rem = c & 127;
    int half = rem >> 6;
    int kg = (rem >> 4) & 3;
    int b16 = rem & 15;
    int k_blocks = K >> 7;
    size_t dst_idx = (((((static_cast<size_t>(n16) * k_blocks + k128) * 2 + half) * 4 + kg) * 16 + nr) * 16) + b16;
    dst[dst_idx] = src[idx];
}

// Pack FP8 Dense [N, K] -> [N/16, K/128, 2(h64), 4(kg), 16(n), 2(k32), 2(h4), 4(k4)]
__global__ void pack_fp8_dense_kernel(const uint8_t* src, uint8_t* dst, int N, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    int r = static_cast<int>(idx / K);
    int c = static_cast<int>(idx % K);
    int n16 = r >> 4, nr = r & 15;
    int k128 = c >> 7, rem = c & 127;
    int h64 = rem >> 6;
    int k32 = (rem >> 5) & 1;
    int kg = (rem >> 3) & 3;
    int h4 = (rem >> 2) & 1;
    int k4 = rem & 3;
    int k_blocks = K >> 7;
    size_t dst_idx = (((((((static_cast<size_t>(n16) * k_blocks + k128) * 2 + h64) * 4 + kg) * 16 + nr) * 2 + k32) * 2 + h4) * 4) + k4;
    dst[dst_idx] = src[idx];
}

// Pack BF16 MFMA [N, K] -> [N/16, K/64, 2, 4, 16, 8]
__global__ void pack_bf16_mfma_kernel(const uint16_t* src, uint16_t* dst, int N, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    int r = static_cast<int>(idx / K);
    int c = static_cast<int>(idx % K);
    int n16 = r >> 4, nr = r & 15;
    int k64 = c >> 6, rem = c & 63;
    int h32 = rem >> 5;
    int kg = (rem >> 3) & 3;
    int b8 = rem & 7;
    int k_blocks = K >> 6;
    size_t dst_idx = (((((static_cast<size_t>(n16) * k_blocks + k64) * 2 + h32) * 4 + kg) * 16 + nr) * 8) + b8;
    dst[dst_idx] = src[idx];
}

// Per-row blk128 INT8 quant + pack for o_proj and draft_down
__global__ void pack_o_proj_w8a16_kernel(const uint16_t* w, int8_t* w_pack, uint16_t* s_pack, int N, int K) {
    int r = blockIdx.x;
    int kb = blockIdx.y;
    int tid = threadIdx.x;
    if (r >= N) return;
    int nkb = K >> 7;
    float v = bf16_to_f32(w[static_cast<size_t>(r) * K + kb * 128 + tid]);
    __shared__ float sm[2];
    float am = wave_max(fabsf(v));
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    float amax = fmaxf(fmaxf(sm[0], sm[1]), 1e-10f);
    uint16_t sc_bf = f32_to_bf16(amax / 127.0f);
    float sc = bf16_to_f32(sc_bf);
    int qi = max(-127, min(127, static_cast<int>(rintf(v / sc))));

    int n16 = r >> 4, nr = r & 15;
    int h64 = tid >> 6;
    int k32 = (tid >> 5) & 1;
    int kg = (tid >> 3) & 3;
    int h4 = (tid >> 2) & 1;
    int k4 = tid & 3;
    size_t dst_idx = (((((((static_cast<size_t>(n16) * nkb + kb) * 2 + h64) * 4 + kg) * 16 + nr) * 2 + k32) * 2 + h4) * 4) + k4;
    w_pack[dst_idx] = static_cast<int8_t>(qi);

    if (tid == 0) {
        int kb_per_wave = nkb >> 3;
        int wave_id = kb / kb_per_wave;
        int kb_in_w = kb % kb_per_wave;
        s_pack[((static_cast<size_t>(n16) * 8 + wave_id) * 16 + nr) * kb_per_wave + kb_in_w] = sc_bf;
    }
}

// Interleaved gate/up blk128 INT8 quant + pack for DFlash MLP
__global__ void pack_draft_gu_w128_kernel(const uint16_t* w13, int8_t* w_pack, uint32_t* s_pack, int I_loc) {
    int r = blockIdx.x;
    int kb = blockIdx.y;
    int tid = threadIdx.x;
    if (r >= I_loc) return;
    int n16 = r >> 4, nr = r & 15;
    int h64 = tid >> 6, k32 = (tid >> 5) & 1, kg = (tid >> 3) & 3, h4 = (tid >> 2) & 1, k4 = tid & 3;

    uint16_t sc_pair[2];
    __shared__ float sm[2];
    for (int gu = 0; gu < 2; ++gu) {
        float v = bf16_to_f32(w13[(static_cast<size_t>(gu) * I_loc + r) * 4096 + kb * 128 + tid]);
        float am = wave_max(fabsf(v));
        if ((tid & 63) == 0) sm[tid >> 6] = am;
        __syncthreads();
        float amax = fmaxf(fmaxf(sm[0], sm[1]), 1e-10f);
        uint16_t sc_bf = f32_to_bf16(amax / 127.0f);
        sc_pair[gu] = sc_bf;
        float sc = bf16_to_f32(sc_bf);
        int qi = max(-127, min(127, static_cast<int>(rintf(v / sc))));
        size_t dst_idx = ((((((((static_cast<size_t>(n16) * 32 + kb) * 2 + gu) * 2 + h64) * 4 + kg) * 16 + nr) * 2 + k32) * 2 + h4) * 4) + k4;
        w_pack[dst_idx] = static_cast<int8_t>(qi);
        __syncthreads();
    }
    if (tid == 0) {
        s_pack[(static_cast<size_t>(n16) * 32 + kb) * 16 + nr] =
            static_cast<uint32_t>(sc_pair[0]) | (static_cast<uint32_t>(sc_pair[1]) << 16);
    }
}

// LM-Head per-row INT8 quant + pack + VocabMeta16 [n_pad, 4]
__global__ void pack_lm_head_i8_meta_kernel(
    const uint16_t* w_bf16, uint8_t* w_pack, float* w_scale, float* tv_meta, int nvalid, int nvb) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int n_pad = nvb * 128;
    if (r >= n_pad) return;

    int vb = r >> 7;
    int sub = r & 127;
    int grp4 = sub >> 5;
    int nt2 = (sub >> 4) & 1;
    int row16 = sub & 15;

    if (r >= nvalid) {
        for (int c = tid; c < 4096; c += 256) {
            int k64 = c >> 6, rem = c & 63;
            int k2 = rem >> 5, kg4 = (rem >> 3) & 3, b8 = rem & 7;
            size_t dst = (((((((static_cast<size_t>(vb) * 4 + grp4) * 64 + k64) * 2 + nt2) * 4 + kg4) * 16 + row16) * 2 + k2) * 8) + b8;
            w_pack[dst] = 0;
        }
        if (tid == 0) {
            w_scale[r] = 0.0f;
            if (tv_meta) {
                tv_meta[r * 4 + 0] = 0.0f;
                tv_meta[r * 4 + 1] = 0.0f;
                tv_meta[r * 4 + 2] = 0.0f;
                tv_meta[r * 4 + 3] = 0.0f;
            }
        }
        return;
    }

    const uint16_t* wr = w_bf16 + static_cast<size_t>(r) * 4096;
    float am = 0.0f;
    for (int c = tid; c < 4096; c += 256) am = fmaxf(am, fabsf(bf16_to_f32(wr[c])));
    __shared__ float sm[4];
    am = wave_max(am);
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float sc = fmaxf(amax, 1e-10f) / 127.0f;
    float inv_sc = 1.0f / sc;

    float norm_sq = 0.0f, rho_sq = 0.0f;
    for (int c = tid; c < 4096; c += 256) {
        float wf = bf16_to_f32(wr[c]);
        int qi = max(-127, min(127, static_cast<int>(rintf(wf * inv_sc))));
        float wd = static_cast<float>(qi) * sc;
        norm_sq += wd * wd;
        float diff = wf - wd;
        rho_sq += diff * diff;

        int k64 = c >> 6, rem = c & 63;
        int k2 = rem >> 5, kg4 = (rem >> 3) & 3, b8 = rem & 7;
        size_t dst = (((((((static_cast<size_t>(vb) * 4 + grp4) * 64 + k64) * 2 + nt2) * 4 + kg4) * 16 + row16) * 2 + k2) * 8) + b8;
        w_pack[dst] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    }
    norm_sq = wave_sum(norm_sq);
    rho_sq = wave_sum(rho_sq);
    __shared__ float sm_n[4], sm_r[4];
    if ((tid & 63) == 0) { sm_n[tid >> 6] = norm_sq; sm_r[tid >> 6] = rho_sq; }
    __syncthreads();
    if (tid == 0) {
        w_scale[r] = sc;
        if (tv_meta) {
            tv_meta[r * 4 + 0] = sc;
            tv_meta[r * 4 + 1] = sqrtf(sm_n[0] + sm_n[1] + sm_n[2] + sm_n[3]) * 1.002f;
            tv_meta[r * 4 + 2] = sqrtf(sm_r[0] + sm_r[1] + sm_r[2] + sm_r[3]) * 1.002f;
            tv_meta[r * 4 + 3] = 0.0f;
        }
    }
}

// Exact BF16 LM-head pack: [nvalid, 4096] -> [nvb, 4(grp4), 128(k32), 2(nt2), 4(kg4), 16(row16), 8(b8)]
__global__ void pack_lm_head_bf16_kernel(const uint16_t* w_bf16, uint16_t* w_pack, int nvalid, int nvb) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int n_pad = nvb * 128;
    if (r >= n_pad) return;
    int vb = r >> 7;
    int sub = r & 127;
    int grp4 = sub >> 5;
    int nt2 = (sub >> 4) & 1;
    int row16 = sub & 15;
    const uint16_t* wr = (r < nvalid) ? (w_bf16 + static_cast<size_t>(r) * 4096) : nullptr;
    for (int c = tid; c < 4096; c += 256) {
        uint16_t val = wr ? wr[c] : 0u;
        int k32 = c >> 5;
        int kg4 = (c >> 3) & 3;
        int b8 = c & 7;
        size_t dst = ((((((static_cast<size_t>(vb) * 4 + grp4) * 128 + k32) * 2 + nt2) * 4 + kg4) * 16 + row16) * 8) + b8;
        w_pack[dst] = val;
    }
}

// Batched DFlash QK-RMSNorm + Neox RoPE(64) + KV cache scatter
__global__ void __launch_bounds__(128, 4) dflash_qkv_norm_rope_kv_kernel(
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const uint16_t* __restrict__ cos_sin_swa,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ kv_locs,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int M, int nq, int nkv, float eps, float v_scale) {
    const int nh_tot = nq + 2 * nkv;
    const int bid = blockIdx.x;
    const int m = bid / nh_tot;
    const int h = bid - m * nh_tot;
    if (m >= M) return;
    const int d = threadIdx.x;
    if (d >= 128) return;

    const uint16_t* src = qkv + (static_cast<size_t>(m) * nh_tot + h) * 128;
    if (h >= nq + nkv) {
        int64_t loc = kv_locs[m];
        if (loc < 0) return;
        int hv = h - (nq + nkv);
        float vv = bf16_to_f32(src[d]) * v_scale;
        v_cache[(static_cast<size_t>(loc) * nkv + hv) * 128 + d] = f32_to_bf16(vv);
        return;
    }
    const bool is_q = (h < nq);
    const uint16_t* nw = is_q ? q_norm_w : k_norm_w;
    float xv = bf16_to_f32(src[d]);
    __shared__ float sm_ss[2], sk[128];
    float ss = wave_sum(xv * xv);
    if ((d & 63) == 0) sm_ss[d >> 6] = ss;
    __syncthreads();
    float inv = rsqrtf((sm_ss[0] + sm_ss[1]) * (1.0f / 128.0f) + eps);
    float nx = bf16_to_f32(f32_to_bf16(xv * inv * bf16_to_f32(nw[d])));
    sk[d] = nx;
    __syncthreads();
    float rot = nx;
    if (d < 64) {
        int64_t pos = positions[m];
        const uint16_t* cs = cos_sin_swa + pos * 64;
        int ci = (d < 32) ? d : (d - 32);
        int pair = (d < 32) ? (d + 32) : (d - 32);
        float cv = bf16_to_f32(cs[ci]);
        float sv = bf16_to_f32(cs[32 + ci]);
        rot = (d < 32) ? (nx * cv - sk[pair] * sv) : (nx * cv + sk[pair] * sv);
    }
    if (is_q) {
        q_out[(static_cast<size_t>(m) * nq + h) * 128 + d] = f32_to_bf16(rot);
    } else {
        int64_t loc = kv_locs[m];
        if (loc >= 0) {
            int hk = h - nq;
            k_cache[(static_cast<size_t>(loc) * nkv + hk) * 128 + d] = f32_to_bf16(rot);
        }
    }
}

__global__ void reset_ipc_flags_fast_kernel(
    uint8_t* mq_ipc, uint8_t* xo_ipc, uint8_t* dh_ipc, size_t dh_ipc_u32,
    uint32_t* dh_part, size_t dh_part_u32,
    uint32_t* mq_ctl, uint32_t* xo_ctl, uint32_t* dh_ctl,
    uint32_t* mq_ch_ready, uint32_t* xo_ss_tag,
    uint32_t* xo_router_flags, uint32_t* xo_qkv_cnt,
    uint32_t* dfm_rdy_x, uint32_t* dfm_rdy_inter, uint32_t* dfm_rdy_a,
    uint32_t* pflags, uint32_t* va_done_cnt, size_t va_done_u32, int tp) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    if (tid < 64) {
        mq_ctl[tid] = (tid == 0) ? 1u : 0u;
        xo_ctl[tid] = (tid == 0) ? 1u : 0u;
        dh_ctl[tid] = (tid == 0) ? 1u : 0u;
    }

    constexpr size_t MQ_PAYLOAD = 512ull * 4096 * 2;
    constexpr size_t MQ_PEER_STRIDE = MQ_PAYLOAD + 512ull * 4;
    constexpr size_t MQ_FLAG_U32 = 512;
    const size_t n_slots = 2ull * static_cast<size_t>(tp);
    for (size_t i = tid; i < n_slots * MQ_FLAG_U32; i += stride) {
        size_t slot = i / MQ_FLAG_U32;
        size_t off = i % MQ_FLAG_U32;
        uint32_t* fp = reinterpret_cast<uint32_t*>(mq_ipc + slot * MQ_PEER_STRIDE + MQ_PAYLOAD);
        fp[off] = 0u;
    }

    constexpr size_t XO_LEG_PAYLOAD = 144ull * 4096 * 2;
    constexpr size_t XO_LEG_PEER_STRIDE = XO_LEG_PAYLOAD + 256ull * 4;
    const size_t XO_LEG_SLOT_BYTES = static_cast<size_t>(tp) * XO_LEG_PEER_STRIDE;
    const size_t XO_HI_IPC_OFF = (2ull * XO_LEG_SLOT_BYTES + 255ull) & ~255ull;
    constexpr size_t XO_HI_FLAG_OFF = 512ull * 4096 * 2;
    constexpr size_t XO_HI_PEER_STRIDE = XO_HI_FLAG_OFF + 256ull * 64;
    for (size_t i = tid; i < n_slots * 4096; i += stride) {
        size_t slot = i >> 12;
        size_t off = i & 4095;
        uint32_t* f_fast = reinterpret_cast<uint32_t*>(xo_ipc + slot * XO_LEG_PEER_STRIDE + 262144);
        f_fast[off] = 0u;
        if (off < 256) {
            uint32_t* f_leg = reinterpret_cast<uint32_t*>(xo_ipc + slot * XO_LEG_PEER_STRIDE + XO_LEG_PAYLOAD);
            f_leg[off] = 0u;
        }
        uint32_t* f_hi = reinterpret_cast<uint32_t*>(xo_ipc + XO_HI_IPC_OFF + slot * XO_HI_PEER_STRIDE + XO_HI_FLAG_OFF);
        f_hi[off] = 0u;
    }

    uint32_t* dh_u32 = reinterpret_cast<uint32_t*>(dh_ipc);
    for (size_t i = tid; i < dh_ipc_u32; i += stride) dh_u32[i] = 0u;
    if (dh_part) {
        uint4 zero4{0, 0, 0, 0};
        uint4* dp4 = reinterpret_cast<uint4*>(dh_part);
        const size_t n4 = dh_part_u32 >> 2;
        for (size_t i = tid; i < n4; i += stride) dp4[i] = zero4;
    }

    for (size_t i = tid; i < (2 * 32 * 32 + 2 * 140 * 32); i += stride) mq_ch_ready[i] = 0u;
    for (size_t i = tid; i < (2 * 512 * 32); i += stride) xo_ss_tag[i] = 0u;
    for (size_t i = tid; i < (256 * 16); i += stride) xo_router_flags[i] = 0u;
    for (size_t i = tid; i < (64 * 32); i += stride) xo_qkv_cnt[i] = 0u;
    for (size_t i = tid; i < (128 * 32); i += stride) {
        dfm_rdy_x[i] = 0u;
        dfm_rdy_inter[i] = 0u;
        dfm_rdy_a[i] = 0u;
    }
    if (pflags) {
        for (size_t i = tid; i < (48 * 4096); i += stride) pflags[i] = 0u;
    }
    for (size_t i = tid; i < va_done_u32; i += stride) va_done_cnt[i] = 0u;
}

}  // namespace

void mimo_router_topk(
    const float* logits_f32, const float* bias_f32, int32_t* out_ids, float* out_tw,
    int M, int E, int topk, hipStream_t stream) {
    hipLaunchKernelGGL(mimo_router_topk_kernel, dim3(M), dim3(64), 0, stream, logits_f32, bias_f32, out_ids, out_tw, M, E, topk);
}

void dflash_ctx_kv_scatter(
    const uint16_t* flat_kv, const uint16_t* const k_norm_w[5],
    const uint16_t* cos_sin_swa, const int64_t* positions, const int64_t* kv_locs,
    uint16_t* const k_caches[5], uint16_t* const v_caches[5],
    int64_t k_stride_tok, int64_t v_stride_tok, int M, float eps, float v_scale, hipStream_t stream, int nkv) {
    if (M <= 0 || nkv <= 0) return;
    DflashScatterPtrs ptrs{};
    for (int i = 0; i < 5; ++i) {
        ptrs.k_norm[i] = k_norm_w[i];
        ptrs.k_cache[i] = k_caches[i];
        ptrs.v_cache[i] = v_caches[i];
    }
    hipLaunchKernelGGL(
        dflash_ctx_kv_scatter_kernel, dim3(M * 5 * nkv), dim3(128), 0, stream,
        flat_kv, ptrs, cos_sin_swa, positions, kv_locs, k_stride_tok, v_stride_tok, M, nkv, eps, v_scale);
}

void capture_aux_slot(const uint16_t* resid, uint16_t* aux_cat, int slot_idx, int M, int H, hipStream_t stream) {
    hipLaunchKernelGGL(capture_aux_slot_kernel, dim3(M), dim3(256), 0, stream, resid, aux_cat, slot_idx, M, H);
}

void dflash_qkv_norm_rope_kv(
    const uint16_t* qkv, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* cos_sin_swa, const int64_t* positions, const int64_t* kv_locs,
    uint16_t* q_out, uint16_t* k_cache, uint16_t* v_cache,
    int M, int nq, int nkv, float eps, float v_scale, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        dflash_qkv_norm_rope_kv_kernel, dim3(M * (nq + 2 * nkv)), dim3(128), 0, stream,
        qkv, q_norm_w, k_norm_w, cos_sin_swa, positions, kv_locs,
        q_out, k_cache, v_cache, M, nq, nkv, eps, v_scale);
}

void dequant_requant_swa_kv_tp8_gpu(
    const uint8_t* tp4_fp8, const float* tp4_sq, int sub,
    uint8_t* out_fp8_blk128, float* out_sq_blk128,
    uint8_t* out_fp8_per_row, float* out_scale_per_row, hipStream_t stream) {
    hipLaunchKernelGGL(requant_swa_kv_tp8_kernel<false>, dim3(32, 3), dim3(256), 0, stream,
                       tp4_fp8, tp4_sq, sub, out_fp8_blk128, out_sq_blk128);
    hipLaunchKernelGGL(requant_swa_kv_tp8_kernel<true>, dim3(320), dim3(256), 0, stream,
                       tp4_fp8, tp4_sq, sub, out_fp8_per_row, out_scale_per_row);
}

void pack_fp8_qkv_gpu(const uint8_t* src, uint8_t* dst, int N, int K, hipStream_t stream) {
    size_t tot = static_cast<size_t>(N) * K;
    hipLaunchKernelGGL(pack_fp8_qkv_kernel, dim3(static_cast<uint32_t>((tot + 255) / 256)), dim3(256), 0, stream, src, dst, N, K);
}

void pack_fp8_dense_gpu(const uint8_t* src, uint8_t* dst, int N, int K, hipStream_t stream) {
    size_t tot = static_cast<size_t>(N) * K;
    hipLaunchKernelGGL(pack_fp8_dense_kernel, dim3(static_cast<uint32_t>((tot + 255) / 256)), dim3(256), 0, stream, src, dst, N, K);
}

void pack_bf16_mfma_gpu(const uint16_t* src, uint16_t* dst, int N, int K, hipStream_t stream) {
    size_t tot = static_cast<size_t>(N) * K;
    hipLaunchKernelGGL(pack_bf16_mfma_kernel, dim3(static_cast<uint32_t>((tot + 255) / 256)), dim3(256), 0, stream, src, dst, N, K);
}

void pack_o_proj_w8a16_gpu(const uint16_t* w_bf16, int8_t* w_pack, uint16_t* s_pack, int N, int K, hipStream_t stream) {
    hipLaunchKernelGGL(pack_o_proj_w8a16_kernel, dim3(N, K >> 7), dim3(128), 0, stream, w_bf16, w_pack, s_pack, N, K);
}

void pack_draft_gu_w128_gpu(const uint16_t* w13_bf16, int8_t* w_pack, uint32_t* s_pack, int I_loc, hipStream_t stream) {
    hipLaunchKernelGGL(pack_draft_gu_w128_kernel, dim3(I_loc, 32), dim3(128), 0, stream, w13_bf16, w_pack, s_pack, I_loc);
}

void pack_draft_down_w128_gpu(const uint16_t* w2_bf16, int8_t* w_pack, uint16_t* s_pack, int I_loc, hipStream_t stream) {
    hipLaunchKernelGGL(pack_o_proj_w8a16_kernel, dim3(4096, I_loc >> 7), dim3(128), 0, stream, w2_bf16, w_pack, s_pack, 4096, I_loc);
}

void pack_lm_head_i8_meta_gpu(
    const uint16_t* w_bf16, uint8_t* w_pack, float* w_scale, float* tv_meta, int nvalid, int nvb, hipStream_t stream) {
    hipLaunchKernelGGL(pack_lm_head_i8_meta_kernel, dim3(nvb * 128), dim3(256), 0, stream, w_bf16, w_pack, w_scale, tv_meta, nvalid, nvb);
}

void pack_lm_head_bf16_gpu(const uint16_t* w_bf16, uint16_t* w_pack, int nvalid, int nvb, hipStream_t stream) {
    hipLaunchKernelGGL(pack_lm_head_bf16_kernel, dim3(nvb * 128), dim3(256), 0, stream, w_bf16, w_pack, nvalid, nvb);
}

void reset_ipc_flags_fast(
    uint8_t* mq_ipc, uint8_t* xo_ipc, uint8_t* dh_ipc, size_t dh_ipc_bytes,
    void* dh_part, size_t dh_part_bytes,
    uint32_t* mq_ctl, uint32_t* xo_ctl, uint32_t* dh_ctl,
    uint32_t* mq_ch_ready, uint32_t* xo_ss_tag,
    uint32_t* xo_router_flags, uint32_t* xo_qkv_cnt,
    uint32_t* dfm_rdy_x, uint32_t* dfm_rdy_inter, uint32_t* dfm_rdy_a,
    uint32_t* pflags, uint32_t* va_done_cnt, size_t va_done_u32,
    hipStream_t stream, int tp) {
    hipLaunchKernelGGL(
        reset_ipc_flags_fast_kernel, dim3(256), dim3(256), 0, stream,
        mq_ipc, xo_ipc, dh_ipc, dh_ipc_bytes / 4,
        static_cast<uint32_t*>(dh_part), dh_part_bytes / 4,
        mq_ctl, xo_ctl, dh_ctl,
        mq_ch_ready, xo_ss_tag, xo_router_flags, xo_qkv_cnt,
        dfm_rdy_x, dfm_rdy_inter, dfm_rdy_a, pflags, va_done_cnt, va_done_u32, tp);
}

}  // namespace laminar::mimo::ops
