// SPDX-License-Identifier: Apache-2.0
#include "laminar/runtime/gpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace laminar::gpu {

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

using v4s = __attribute__((ext_vector_type(4))) short;
using v4f = __attribute__((ext_vector_type(4))) float;
using v4i = __attribute__((ext_vector_type(4))) int;
using v2i = __attribute__((ext_vector_type(2))) int;

using v2f = __attribute__((ext_vector_type(2))) float;
__device__ __forceinline__ float fast_exp2f(float x) {
    return __builtin_amdgcn_exp2f(x);
}

__device__ __forceinline__ float max16(float v) {
    v = fmaxf(v, __shfl_xor(v, 1));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 8));
    return v;
}

__device__ __forceinline__ float sum16(float v) {
    v += __shfl_xor(v, 1);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 8);
    return v;
}

// Zero-bank-conflict 16x8 BF16 wave-transpose of V[16][128] -> s_v[4][128] (uint64_t = 4 consecutive keys packed)
__device__ __forceinline__ void store_v_transposed_mfma(v4i vv, int kg, int vc, uint64_t* sv_wave) {
    uint32_t u0 = (uint32_t)vv[0], u1 = (uint32_t)vv[1], u2 = (uint32_t)vv[2], u3 = (uint32_t)vv[3];
    uint32_t sa0 = (kg & 2) ? u0 : u2, sa1 = (kg & 2) ? u1 : u3;
    uint32_t ra0 = __shfl_xor(sa0, 32), ra1 = __shfl_xor(sa1, 32);
    uint32_t t0 = (kg & 2) ? ra0 : u0, t1 = (kg & 2) ? ra1 : u1;
    uint32_t t2 = (kg & 2) ? u2 : ra0, t3 = (kg & 2) ? u3 : ra1;
    uint32_t sb0 = (kg & 1) ? t0 : t1, sb1 = (kg & 1) ? t2 : t3;
    uint32_t rb0 = __shfl_xor(sb0, 16), rb1 = __shfl_xor(sb1, 16);
    uint32_t p0 = (kg & 1) ? rb0 : t0, p1 = (kg & 1) ? t1 : rb0;
    uint32_t p2 = (kg & 1) ? rb1 : t2, p3 = (kg & 1) ? t3 : rb1;
    const v4i vpack = {
        (int)((p0 & 0xffffu) | ((p1 & 0xffffu) << 16)),
        (int)((p2 & 0xffffu) | ((p3 & 0xffffu) << 16)),
        (int)((p0 >> 16) | (p1 & 0xffff0000u)),
        (int)((p2 >> 16) | (p3 & 0xffff0000u)),
    };
    *reinterpret_cast<v4i*>(&sv_wave[vc * 8 + kg * 2]) = vpack;
}

__global__ void embed_lookup_kernel(const int64_t* ids, const uint16_t* w, uint16_t* out, int M, int H) {
    int m = blockIdx.x;
    if (m >= M) return;
    int64_t tid = ids[m];
    const uint4* src = reinterpret_cast<const uint4*>(w + tid * static_cast<int64_t>(H));
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H);
    int n_vec = H >> 3;
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) dst[i] = src[i];
}

__global__ void rmsnorm_kernel(const uint16_t* x, const uint16_t* w, uint16_t* out, int M, int D, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* xr = x + static_cast<size_t>(m) * D;
    uint16_t* yr = out + static_cast<size_t>(m) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        ss += v * v;
    }
    ss = wave_sum(ss);
    __shared__ float sm[4];
    int wave = threadIdx.x >> 6;
    if ((threadIdx.x & 63) == 0) sm[wave] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv * bf16_to_f32(w[i]));
    }
}

__global__ void layernorm_kernel(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* out, int M, int D, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* xr = x + static_cast<size_t>(m) * D;
    uint16_t* yr = out + static_cast<size_t>(m) * D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        s1 += v;
        s2 += v * v;
    }
    s1 = wave_sum(s1);
    s2 = wave_sum(s2);
    __shared__ float sm1[4], sm2[4];
    int wave = threadIdx.x >> 6;
    if ((threadIdx.x & 63) == 0) { sm1[wave] = s1; sm2[wave] = s2; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mean = (sm1[0] + sm1[1] + sm1[2] + sm1[3]) / static_cast<float>(D);
        float var = (sm2[0] + sm2[1] + sm2[2] + sm2[3]) / static_cast<float>(D) - mean * mean;
        sm1[0] = mean;
        sm2[0] = rsqrtf(fmaxf(var, 0.0f) + eps);
    }
    __syncthreads();
    float mean = sm1[0], inv = sm2[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float y = (bf16_to_f32(xr[i]) - mean) * inv * bf16_to_f32(w[i]);
        if (b) y += bf16_to_f32(b[i]);
        yr[i] = f32_to_bf16(y);
    }
}

__global__ void add_bf16_kernel(uint16_t* dst, const uint16_t* src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
}

__global__ void add_bias_bf16_kernel(uint16_t* dst, const uint16_t* bias, int M, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * D;
    if (idx < tot) {
        int col = static_cast<int>(idx % D);
        dst[idx] = f32_to_bf16(bf16_to_f32(dst[idx]) + bf16_to_f32(bias[col]));
    }
}

__global__ void silu_mul_kernel(const uint16_t* gu, uint16_t* out, int M, int inter) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * inter;
    if (idx >= tot) return;
    int m = static_cast<int>(idx / inter);
    int c = static_cast<int>(idx % inter);
    float g = bf16_to_f32(gu[static_cast<size_t>(m) * (2 * inter) + c]);
    float u = bf16_to_f32(gu[static_cast<size_t>(m) * (2 * inter) + inter + c]);
    float sg = g / (1.0f + expf(-g));
    out[idx] = f32_to_bf16(sg * u);
}

__global__ void gelu_inplace_kernel(uint16_t* x, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf16_to_f32(x[i]);
    // Exact PyTorch GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    float y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[i] = f32_to_bf16(y);
}

__global__ void scale_inplace_kernel(uint16_t* x, float scale, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = f32_to_bf16(bf16_to_f32(x[i]) * scale);
}

// One wave64 (64 threads) per (query_token, head) -> online Flash-Softmax over arbitrary paged KV slots!
// Exact support for head_dim=192, v_dim=128, GQA, causal mask, sliding_window=128, and attention_sink_bias!
__global__ void __launch_bounds__(64, 4) paged_attention_bf16_kernel(
    const uint16_t* q,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const int32_t* kv_slots,
    const int32_t* kv_offsets,
    const int32_t* q_offsets,
    const uint16_t* sinks,
    uint16_t* out,
    int bs, int nq, int nkv, int head_dim, int v_dim,
    int sliding_window, float sm_scale) {
    const int q_global = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;  // 0..63

    // Binary/linear search which batch sequence owns q_global
    int b = 0;
    while (b + 1 < bs && q_global >= q_offsets[b + 1]) ++b;
    const int q_beg = q_offsets[b];
    const int q_len = q_offsets[b + 1] - q_beg;
    const int q_local = q_global - q_beg;
    const int kv_beg = kv_offsets[b];
    const int kv_len = kv_offsets[b + 1] - kv_beg;
    const int q_pos_in_kv = (kv_len - q_len) + q_local;

    const int k_lo = (sliding_window > 0) ? max(0, q_pos_in_kv - sliding_window) : 0;
    const int k_hi = min(kv_len - 1, q_pos_in_kv);
    const int kvh = (h * nkv) / nq;

    // Load Q[q_global, h, 0..head_dim-1] into registers (head_dim <= 256 -> 3 or 4 floats/lane)
    const uint16_t* qp = q + (static_cast<size_t>(q_global) * nq + h) * head_dim;
    float qr[4] = {0.f, 0.f, 0.f, 0.f};
    const int n_q_iters = (head_dim + 63) >> 6;
    for (int i = 0; i < n_q_iters; ++i) {
        int d = i * 64 + lane;
        if (d < head_dim) qr[i] = bf16_to_f32(qp[d]);
    }

    // Online softmax state + V accumulator (v_dim <= 128 -> 2 floats/lane)
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc[2] = {0.f, 0.f};

    for (int t = k_lo; t <= k_hi; ++t) {
        int32_t slot = kv_slots[kv_beg + t];
        const uint16_t* kp = k_cache + (static_cast<size_t>(slot) * nkv + kvh) * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < n_q_iters; ++i) {
            int d = i * 64 + lane;
            if (d < head_dim) dot += qr[i] * bf16_to_f32(kp[d]);
        }
        float score = wave_sum(dot) * sm_scale;
        float new_m = fmaxf(m_run, score);
        float alpha = (m_run > -1e20f) ? expf(m_run - new_m) : 0.0f;
        float p = expf(score - new_m);
        l_run = l_run * alpha + p;
        m_run = new_m;

        const uint16_t* vp = v_cache + (static_cast<size_t>(slot) * nkv + kvh) * v_dim;
        if (lane < v_dim) acc[0] = acc[0] * alpha + p * bf16_to_f32(vp[lane]);
        if (lane + 64 < v_dim) acc[1] = acc[1] * alpha + p * bf16_to_f32(vp[lane + 64]);
    }

    float inv_l = 0.0f;
    if (sinks != nullptr) {
        float sv = bf16_to_f32(sinks[h]);
        float mg = fmaxf(m_run, sv);
        float w_att = (m_run > -1e20f) ? expf(m_run - mg) : 0.0f;
        float denom = l_run * w_att + expf(sv - mg);
        inv_l = (denom > 0.0f) ? (w_att / denom) : 0.0f;
    } else {
        inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    }

    uint16_t* op = out + (static_cast<size_t>(q_global) * nq + h) * v_dim;
    if (lane < v_dim) op[lane] = f32_to_bf16(acc[0] * inv_l);
    if (lane + 64 < v_dim) op[lane + 64] = f32_to_bf16(acc[1] * inv_l);
}
__global__ void __launch_bounds__(64, 4) paged_attention_fp8_fnuz_kernel(
    const uint16_t* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int32_t* kv_slots,
    const int32_t* kv_offsets,
    const int32_t* q_offsets,
    const uint16_t* sinks,
    uint16_t* out,
    int bs, int nq, int nkv, int head_dim, int v_dim,
    int sliding_window, float sm_scale, float k_scale, float v_scale) {
    const int q_global = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;  // 0..63

    int b = 0;
    while (b + 1 < bs && q_global >= q_offsets[b + 1]) ++b;
    const int q_beg = q_offsets[b];
    const int q_len = q_offsets[b + 1] - q_beg;
    const int q_local = q_global - q_beg;
    const int kv_beg = kv_offsets[b];
    const int kv_len = kv_offsets[b + 1] - kv_beg;
    const int q_pos_in_kv = (kv_len - q_len) + q_local;

    const int k_lo = (sliding_window > 0) ? max(0, q_pos_in_kv - sliding_window) : 0;
    const int k_hi = min(kv_len - 1, q_pos_in_kv);
    const int kvh = (h * nkv) / nq;

    const uint16_t* qp = q + (static_cast<size_t>(q_global) * nq + h) * head_dim;
    float qr[4] = {0.f, 0.f, 0.f, 0.f};
    const int n_q_iters = (head_dim + 63) >> 6;
    for (int i = 0; i < n_q_iters; ++i) {
        int d = i * 64 + lane;
        if (d < head_dim) qr[i] = bf16_to_f32(qp[d]);
    }

    const float eff_sm_scale = sm_scale * k_scale;
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc[2] = {0.f, 0.f};

    for (int t = k_lo; t <= k_hi; ++t) {
        int32_t slot = kv_slots[kv_beg + t];
        if (slot < 0) continue;
        const uint8_t* kp = k_cache + (static_cast<size_t>(slot) * nkv + kvh) * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < n_q_iters; ++i) {
            int d = i * 64 + lane;
            if (d < head_dim) {
                v2f f = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(kp[d]), false);
                dot += qr[i] * f[0];
            }
        }
        float score = wave_sum(dot) * eff_sm_scale;
        float new_m = fmaxf(m_run, score);
        float alpha = (m_run > -1e20f) ? expf(m_run - new_m) : 0.0f;
        float p = expf(score - new_m);
        l_run = l_run * alpha + p;
        m_run = new_m;

        const uint8_t* vp = v_cache + (static_cast<size_t>(slot) * nkv + kvh) * v_dim;
        if (lane < v_dim) {
            v2f fv = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(vp[lane]), false);
            acc[0] = acc[0] * alpha + p * fv[0];
        }
        if (lane + 64 < v_dim) {
            v2f fv = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(vp[lane + 64]), false);
            acc[1] = acc[1] * alpha + p * fv[0];
        }
    }

    float inv_l = 0.0f;
    if (sinks != nullptr) {
        float sv = bf16_to_f32(sinks[h]);
        float mg = fmaxf(m_run, sv);
        float w_att = (m_run > -1e20f) ? expf(m_run - mg) : 0.0f;
        float denom = l_run * w_att + expf(sv - mg);
        inv_l = (denom > 0.0f) ? (w_att / denom) : 0.0f;
    } else {
        inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    }
    inv_l *= v_scale;

    uint16_t* op = out + (static_cast<size_t>(q_global) * nq + h) * v_dim;
    if (lane < v_dim) op[lane] = f32_to_bf16(acc[0] * inv_l);
    if (lane + 64 < v_dim) op[lane + 64] = f32_to_bf16(acc[1] * inv_l);
}

// High-Throughput CDNA3 MFMA Paged FlashAttention Kernel for Prefill (bs=1, head_dim=192, v_dim=128):
// - 4 waves (256 threads) per WG = 64 Q tokens x 1 Q head per WG -> grid = (ceil(q_len/64), nq)!
// - Uses v_mfma_f32_16x16x16bf16_1k for BOTH Q@K^T (12 MFMAs per 16 KV tokens) and P@V (8 MFMAs per 16 KV tokens)!
// - Supports exact causal masking, SWA sliding window, virtual attention sinks, and paged kv_slots indirection!
__global__ void __launch_bounds__(256, 2) paged_flash_prefill_mfma_d192_v128_kernel(
    const uint16_t* __restrict__ q,        // [q_len, nq, 192]
    const uint16_t* __restrict__ k_cache,  // [num_slots, nkv, 192]
    const uint16_t* __restrict__ v_cache,  // [num_slots, nkv, 128]
    const int32_t* __restrict__ kv_slots,  // [kv_len]
    const int32_t* __restrict__ kv_offsets,// [2]
    const int32_t* __restrict__ q_offsets, // [2]
    const uint16_t* __restrict__ sinks,    // [nq] or nullptr
    uint16_t* __restrict__ out,            // [q_len, nq, 128]
    int nq, int nkv, int sliding_window, float sm_scale) {
    constexpr int D_QK = 192;
    constexpr int D_V = 128;
    constexpr int KB_N = D_QK / 16;  // 12
    constexpr float LOG2E = 1.4426950408889634f;

    const int tid = threadIdx.x;     // 0..255
    const int wave = tid >> 6;       // 0..3
    const int lane = tid & 63;       // 0..63
    const int col = lane & 15;       // 0..15 (MFMA A/B row or col index)
    const int kg = lane >> 4;        // 0..3  (MFMA k-group / output 4-row group)

    const int h = blockIdx.y;
    const int q_beg = q_offsets[0];
    const int q_len = q_offsets[1] - q_beg;
    const int kv_beg = kv_offsets[0];
    const int kv_len = kv_offsets[1] - kv_beg;
    const int prefix_len = kv_len - q_len;
    const int q_tile_base = blockIdx.x * 64;
    if (q_tile_base >= q_len) return;

    const int wave_q_base = q_tile_base + wave * 16;
    const int kvh = (h * nkv) / nq;
    const size_t k_stride0 = static_cast<size_t>(nkv) * D_QK;
    const size_t v_stride0 = static_cast<size_t>(nkv) * D_V;
    const uint16_t* k_base_ptr = k_cache + static_cast<size_t>(kvh) * D_QK;
    const uint16_t* v_base_ptr = v_cache + static_cast<size_t>(kvh) * D_V;

    // Active KV range for this 64-token Q tile!
    const int q_pos_min = prefix_len + q_tile_base;
    const int q_pos_max = prefix_len + min(q_len - 1, q_tile_base + 63);
    const int kv_lo = (sliding_window > 0) ? max(0, q_pos_min - sliding_window) : 0;
    const int kv_hi = min(kv_len - 1, q_pos_max);
    if (kv_lo > kv_hi) return;

    // Load 16 Q rows per wave into registers: lane (kg, col) loads Q[wave_q_base + col, kb*16 + kg*4 .. +3]
    v4s q_reg[KB_N];
    const int q_row_idx = wave_q_base + col;
    if (q_row_idx < q_len) {
        const uint16_t* qp = q + (static_cast<size_t>(q_beg + q_row_idx) * nq + h) * D_QK;
#pragma unroll
        for (int kb = 0; kb < KB_N; ++kb) {
            q_reg[kb] = *reinterpret_cast<const v4s*>(qp + kb * 16 + kg * 4);
        }
    } else {
#pragma unroll
        for (int kb = 0; kb < KB_N; ++kb) q_reg[kb] = {0, 0, 0, 0};
    }

    // Shared memory: s_k[16][48] uint64_t (6 KB) + s_v[4][128] uint64_t (4 KB) + s_p[4][16][16] bf16 (2 KB)
    __shared__ uint64_t s_k[16][D_QK / 4];
    __shared__ uint64_t s_v[4][D_V];
    __shared__ uint16_t s_p[4][16][16];

    v4f acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = {0.f, 0.f, 0.f, 0.f};
    float m_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_val[4] = {0.f, 0.f, 0.f, 0.f};

    const float sm_scale_log2 = sm_scale * LOG2E;

    // Thread mapping for cooperative K & V loads (256 threads loading 16 tokens):
    // K: 16 rows x 24 v4i (192 bf16 = 384B = 24 * 16B) = 384 v4i loads total -> tid 0..255 loads [0..255], tid 0..127 loads [256..383]
    const int kr0 = tid / 24;
    const int kc0 = tid % 24;
    const int kr1 = (tid + 256) / 24;
    const int kc1 = (tid + 256) % 24;
    // V: 16 rows x 16 v4i (128 bf16 = 256B = 16 * 16B) = 256 v4i loads -> wave=0..3 owns 4 rows (kg=0..3), vc=col=0..15!
    const int vr = wave * 4 + kg;
    const int vc = col;

    for (int sub_base = kv_lo; sub_base <= kv_hi; sub_base += 16) {
        const int sub_cnt = min(16, kv_hi - sub_base + 1);

        // Cooperative K load -> s_k[row][kb*4+kg]
        v4i kv0 = {0, 0, 0, 0};
        if (kr0 < sub_cnt) {
            int32_t sl = kv_slots[kv_beg + sub_base + kr0];
            kv0 = reinterpret_cast<const v4i*>(k_base_ptr + static_cast<size_t>(sl) * k_stride0)[kc0];
        }
        v4i kv1 = {0, 0, 0, 0};
        if (tid < 128 && kr1 < sub_cnt) {
            int32_t sl = kv_slots[kv_beg + sub_base + kr1];
            kv1 = reinterpret_cast<const v4i*>(k_base_ptr + static_cast<size_t>(sl) * k_stride0)[kc1];
        }
        // Cooperative V load -> wave-transposed s_v[wave][vc*8 + kg*2 .. +3]
        v4i vv = {0, 0, 0, 0};
        if (vr < sub_cnt) {
            int32_t sl = kv_slots[kv_beg + sub_base + vr];
            vv = reinterpret_cast<const v4i*>(v_base_ptr + static_cast<size_t>(sl) * v_stride0)[vc];
        }

        s_k[kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv0.x, kv0.y});
        s_k[kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv0.z, kv0.w});
        if (tid < 128) {
            s_k[kr1][kc1 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv1.x, kv1.y});
            s_k[kr1][kc1 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv1.z, kv1.w});
        }
        store_v_transposed_mfma(vv, kg, vc, s_v[wave]);
        __syncthreads();

        // Q @ K^T via 12 CDNA3 MFMA 16x16x16bf16_1k instructions:
        // CDNA3 mfma_16x16x16(A, B, C) produces C[row = kg*4+r (from A!), col = col (from B!)]!
        v4f s_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kb = 0; kb < KB_N; ++kb) {
            const v4s kv = __builtin_bit_cast(v4s, s_k[col][kb * 4 + kg]);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[kb], kv, s_acc, 0, 0, 0);
        }
        // s_acc[r] is score(Q_row = wave_q_base + kg*4 + r, K_pos = sub_base + col)!
        const int kv_pos = sub_base + col;
        const bool k_in_blk = (col < sub_cnt);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row16 = kg * 4 + r;
            const int q_local = wave_q_base + row16;
            const int q_pos = prefix_len + q_local;
            bool ok = (q_local < q_len) && k_in_blk && (kv_pos <= q_pos);
            if (sliding_window > 0) ok = ok && (q_pos <= kv_pos + sliding_window);
            const float sc = ok ? (s_acc[r] * sm_scale_log2) : -1e30f;
            const float blk_max = max16(sc);
            const float new_m = fmaxf(m_val[r], blk_max);
            const float rescale = (m_val[r] > -1e20f) ? fast_exp2f(m_val[r] - new_m) : 0.f;
            const float p_f = (ok && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
            const float blk_l = sum16(p_f);
            l_val[r] = l_val[r] * rescale + blk_l;
            m_val[r] = new_m;
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[t][r] *= rescale;
            s_p[wave][row16][col] = f32_to_bf16(p_f);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        // P @ V via 8 CDNA3 MFMA 16x16x16bf16_1k instructions: A = p_vec (Q rows), B = v_vec (V cols)!
        const v4s p_vec = *reinterpret_cast<const v4s*>(&s_p[wave][col][kg * 4]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const v4s v_vec = __builtin_bit_cast(v4s, s_v[kg][t * 16 + col]);
            acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_vec, v_vec, acc[t], 0, 0, 0);
        }
        __syncthreads();
    }

    // Virtual attention sink normalization & BF16 output writeback!
    const float sv_log2 = (sinks != nullptr) ? (bf16_to_f32(sinks[h]) * LOG2E) : -1e30f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int q_local = wave_q_base + kg * 4 + r;
        if (q_local >= q_len) continue;
        float inv_l = 0.0f;
        if (sinks != nullptr) {
            const float mg = fmaxf(m_val[r], sv_log2);
            const float w_att = (m_val[r] > -1e20f) ? fast_exp2f(m_val[r] - mg) : 0.0f;
            const float denom = l_val[r] * w_att + fast_exp2f(sv_log2 - mg);
            inv_l = (denom > 0.0f) ? (w_att / denom) : 0.0f;
        } else {
            inv_l = (l_val[r] > 0.0f) ? (1.0f / l_val[r]) : 0.0f;
        }
        uint16_t* op = out + (static_cast<size_t>(q_beg + q_local) * nq + h) * D_V;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            op[t * 16 + col] = f32_to_bf16(acc[t][r] * inv_l);
        }
    }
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

__global__ void build_rope_cache_kernel(uint16_t* out, int max_pos, int rotary_dim, double theta) {
    int pos = blockIdx.x;
    int half = rotary_dim >> 1;
    int i = threadIdx.x;
    if (pos >= max_pos || i >= half) return;
    double inv_freq = 1.0 / pow(theta, (2.0 * i) / static_cast<double>(rotary_dim));
    double ang = static_cast<double>(pos) * inv_freq;
    out[static_cast<size_t>(pos) * rotary_dim + i] = f32_to_bf16(static_cast<float>(cos(ang)));
    out[static_cast<size_t>(pos) * rotary_dim + half + i] = f32_to_bf16(static_cast<float>(sin(ang)));
}

struct DflashScatterPtrs {
    const uint16_t* k_norm[5];
    uint16_t* k_cache[5];
    uint16_t* v_cache[5];
};

__global__ void dflash_ctx_kv_scatter_kernel(
    const uint16_t* flat_kv, DflashScatterPtrs ptrs,
    const uint16_t* cos_sin_swa, const int64_t* positions, const int64_t* kv_locs,
    int64_t k_stride_tok, int64_t v_stride_tok, int M, float eps, float v_scale) {
    // Grid: (M * 5 * 2), blockDim: 128 (1 thread per head_dim element d in 0..127)
    int bid = blockIdx.x;
    int h = bid & 1;
    int tmp = bid >> 1;
    int l = tmp % 5;
    int m = tmp / 5;
    if (m >= M) return;
    int d = threadIdx.x;
    if (d >= 128) return;

    int64_t pos = positions[m];
    int64_t loc = kv_locs[m];
    if (loc < 0) return;
    const uint16_t* base = flat_kv + static_cast<size_t>(m) * 2560 + static_cast<size_t>(l) * 512;
    const uint16_t* kr = base + h * 128;
    const uint16_t* vr = base + 256 + h * 128;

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

// ---------------------------------------------------------------------------
// GPU Weight Conversion & Packing Kernels
// ---------------------------------------------------------------------------
__global__ void e4m3fn_to_fnuz_kernel(const uint8_t* src, uint8_t* dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint8_t b = src[i];
        dst[i] = (b == 0x80u) ? 0u : b;
    }
}

__global__ void scale_f32_kernel(const float* src, float* dst, float mult, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * mult;
}

__device__ __forceinline__ float fp8_e4m3fnuz_to_f32(uint8_t b) {
    // IEEE-like E4M3FNUZ (bias = 8, 0x80 is NaN, 0x00 is 0)
    if (b == 0u || b == 0x80u) return 0.0f;
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    float val;
    if (exp == 0u) {
        val = ldexpf(static_cast<float>(mant), -10);  // 2^-7 * (mant / 8)
    } else {
        val = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 8);
    }
    return sign ? -val : val;
}

__global__ void dequant_fp8_blk128_kernel(const uint8_t* w, const float* s, uint16_t* out, int N, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    int r = static_cast<int>(idx / K);
    int c = static_cast<int>(idx % K);
    int ks = (K + 127) >> 7;
    float sc = s[(r >> 7) * ks + (c >> 7)];
    out[idx] = f32_to_bf16(fp8_e4m3fnuz_to_f32(w[idx]) * sc);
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
    // src view: [n/16, 16(nr), k/128, 2(h64), 2(k32), 4(kg), 2(h4), 4(k4)]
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

// Per-row blk128 INT8 quant + pack for o_proj and draft_down:
// Grid: (N, K/128), Block: 128
__global__ void pack_o_proj_w8a16_kernel(const uint16_t* w, int8_t* w_pack, uint16_t* s_pack, int N, int K) {
    int r = blockIdx.x;
    int kb = blockIdx.y;
    int tid = threadIdx.x;  // 0..127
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
    int qi = static_cast<int>(rintf(v / sc));
    qi = max(-127, min(127, qi));

    int n16 = r >> 4, nr = r & 15;
    int h64 = tid >> 6;
    int k32 = (tid >> 5) & 1;
    int kg = (tid >> 3) & 3;
    int h4 = (tid >> 2) & 1;
    int k4 = tid & 3;
    size_t dst_idx = (((((((static_cast<size_t>(n16) * nkb + kb) * 2 + h64) * 4 + kg) * 16 + nr) * 2 + k32) * 2 + h4) * 4) + k4;
    w_pack[dst_idx] = static_cast<int8_t>(qi);

    if (tid == 0) {
        // s_pack: [ntile, wave=8, n=16, kb_in_wave=nkb/8]
        int kb_per_wave = nkb >> 3;
        int wave_id = kb / kb_per_wave;
        int kb_in_w = kb % kb_per_wave;
        s_pack[((static_cast<size_t>(n16) * 8 + wave_id) * 16 + nr) * kb_per_wave + kb_in_w] = sc_bf;
    }
}

// Interleaved gate/up blk128 INT8 quant + pack for DFlash MLP:
// w13: [2*I_loc, 4096], Grid: (I_loc, 32), Block: 128
__global__ void pack_draft_gu_w128_kernel(const uint16_t* w13, int8_t* w_pack, uint32_t* s_pack, int I_loc) {
    int r = blockIdx.x;   // 0..I_loc-1
    int kb = blockIdx.y;  // 0..31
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
        // [n16, kb=32, gu=2, h64=2, kg=4, nr=16, k32=2, h4=2, k4=4]
        size_t dst_idx = ((((((((static_cast<size_t>(n16) * 32 + kb) * 2 + gu) * 2 + h64) * 4 + kg) * 16 + nr) * 2 + k32) * 2 + h4) * 4) + k4;
        w_pack[dst_idx] = static_cast<int8_t>(qi);
        __syncthreads();
    }
    if (tid == 0) {
        s_pack[(static_cast<size_t>(n16) * 32 + kb) * 16 + nr] =
            static_cast<uint32_t>(sc_pair[0]) | (static_cast<uint32_t>(sc_pair[1]) << 16);
    }
}

// LM-Head per-row INT8 quant + pack + VocabMeta16 [n_pad, 4]:
// Grid: n_pad, Block: 256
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
            // [nvb, 4, 64(k64), 2(nt2), 4(kg4), 16(row16), 2(k2), 8(b8)]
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
// Matches mimo_draft_head_kernel<1> (72 us exact BF16 TP4 argmax, immune to activation outliers!).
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

// ---------------------------------------------------------------------------
// Vision & Audio Multimodal Kernels
// ---------------------------------------------------------------------------
__global__ void float_to_bf16_kernel(const float* src, uint16_t* dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

__global__ void vision_permute_kernel(
    const uint16_t* in, uint16_t* out, const int32_t* index, int num_groups, int unit_size, int dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(num_groups) * unit_size * dim;
    if (idx >= tot) return;
    int d = static_cast<int>(idx % dim);
    size_t tmp = idx / dim;
    int u = static_cast<int>(tmp % unit_size);
    int g = static_cast<int>(tmp / unit_size);
    int src_g = index[g];
    out[idx] = in[(static_cast<size_t>(src_g) * unit_size + u) * dim + d];
}

// One wave64 per (pos, head) for MiMo-VL ViT attention (supports GQA, 2D RoPE, window_size=64, sinks!)
__global__ void __launch_bounds__(64, 4) vision_rope_attn_kernel(
    const uint16_t* qkv, const float* cos_tab, const float* sin_tab,
    const uint16_t* sinks, uint16_t* out,
    int seq_len, int n_heads, int n_kv, int head_dim, int window_size, bool full_attn) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (qi >= seq_len || h >= n_heads || lane >= head_dim) return;

    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv * head_dim;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const int half = head_dim >> 1;
    const int kvh = (h * n_kv) / n_heads;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    // Apply RoPE to Q[qi, h]
    const uint16_t* qp = qkv + static_cast<size_t>(qi) * qkv_stride + h * head_dim;
    float qv = bf16_to_f32(qp[lane]);
    float q_pair = bf16_to_f32(qp[(lane < half) ? (lane + half) : (lane - half)]);
    float cq = cos_tab[static_cast<size_t>(qi) * head_dim + lane];
    float sq = sin_tab[static_cast<size_t>(qi) * head_dim + lane];
    float q_rot = (lane < half) ? (qv * cq - q_pair * sq) : (qv * cq + q_pair * sq);

    int k_lo = (!full_attn && window_size > 0) ? max(0, qi - window_size) : 0;
    int k_hi = (!full_attn && window_size > 0) ? min(seq_len - 1, qi + window_size) : (seq_len - 1);

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc = 0.0f;
    float sink_val = (sinks != nullptr) ? bf16_to_f32(sinks[h]) : 0.0f;

    for (int ki = k_lo; ki <= k_hi; ++ki) {
        const uint16_t* kp = qkv + static_cast<size_t>(ki) * qkv_stride + q_dim + kvh * head_dim;
        float kv = bf16_to_f32(kp[lane]);
        float k_pair = bf16_to_f32(kp[(lane < half) ? (lane + half) : (lane - half)]);
        float ck = cos_tab[static_cast<size_t>(ki) * head_dim + lane];
        float sk = sin_tab[static_cast<size_t>(ki) * head_dim + lane];
        float k_rot = (lane < half) ? (kv * ck - k_pair * sk) : (kv * ck + k_pair * sk);

        float dot = wave_sum(q_rot * k_rot) * scale;
        float new_m = fmaxf(m_run, dot);
        float alpha = (m_run > -1e20f) ? expf(m_run - new_m) : 0.0f;
        float p = expf(dot - new_m);
        l_run = l_run * alpha + p;
        m_run = new_m;

        const uint16_t* vp = qkv + static_cast<size_t>(ki) * qkv_stride + q_dim + kv_dim + kvh * head_dim;
        acc = acc * alpha + p * bf16_to_f32(vp[lane]);
    }
    // Virtual attention sink normalization (matching FA3 / sglang VisionFlash3Attention & LLM attention_sink_bias!)
    float inv_l = 0.0f;
    if (sinks != nullptr) {
        float mg = fmaxf(m_run, sink_val);
        float w_att = (m_run > -1e20f) ? expf(m_run - mg) : 0.0f;
        float denom = l_run * w_att + expf(sink_val - mg);
        inv_l = (denom > 0.0f) ? (w_att / denom) : 0.0f;
    } else {
        inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    }
    out[(static_cast<size_t>(qi) * n_heads + h) * head_dim + lane] = f32_to_bf16(acc * inv_l);
}

// Conv1d [L_in, C_in] -> [L_out, C_out] (w: [C_out, C_in, K])
__global__ void conv1d_bf16_kernel(
    const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* out,
    int L_in, int L_out, int C_in, int C_out, int K, int stride, int pad, bool apply_gelu) {
    int l = blockIdx.x;
    int co = blockIdx.y * blockDim.x + threadIdx.x;
    if (l >= L_out || co >= C_out) return;
    float acc = b ? bf16_to_f32(b[co]) : 0.0f;
    const uint16_t* w_co = w + static_cast<size_t>(co) * C_in * K;
    for (int k = 0; k < K; ++k) {
        int li = l * stride - pad + k;
        if (li < 0 || li >= L_in) continue;
        const uint16_t* x_li = x + static_cast<size_t>(li) * C_in;
        for (int ci = 0; ci < C_in; ++ci) {
            acc += bf16_to_f32(x_li[ci]) * bf16_to_f32(w_co[ci * K + k]);
        }
    }
    if (apply_gelu) acc = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865475f));
    out[static_cast<size_t>(l) * C_out + co] = f32_to_bf16(acc);
}

// Audio attention (supports B batches, L seqlen, head_dim=64, RoPE, causal + window_size)
__global__ void __launch_bounds__(64, 4) audio_attn_bf16_kernel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* cos_tab, const float* sin_tab, uint16_t* out,
    int B, int L, int n_heads, int head_dim, int window_size, bool causal) {
    const int bl = blockIdx.x;
    const int b = bl / L;
    const int qi = bl % L;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (b >= B || h >= n_heads || lane >= head_dim) return;

    const int D = n_heads * head_dim;
    const int half = head_dim >> 1;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const size_t b_off = static_cast<size_t>(b) * L * D;

    const uint16_t* qp = q + b_off + static_cast<size_t>(qi) * D + h * head_dim;
    float qv = bf16_to_f32(qp[lane]);
    float q_pair = bf16_to_f32(qp[(lane < half) ? (lane + half) : (lane - half)]);
    float cq = cos_tab[static_cast<size_t>(qi) * head_dim + lane];
    float sq = sin_tab[static_cast<size_t>(qi) * head_dim + lane];
    float q_rot = (lane < half) ? (qv * cq - q_pair * sq) : (qv * cq + q_pair * sq);

    int k_lo = (window_size > 0) ? max(0, qi - window_size) : 0;
    int k_hi = causal ? qi : (L - 1);
    if (window_size > 0) k_hi = min(k_hi, qi + window_size);

    float m_run = -1e30f, l_run = 0.0f, acc = 0.0f;
    for (int ki = k_lo; ki <= k_hi; ++ki) {
        const uint16_t* kp = k + b_off + static_cast<size_t>(ki) * D + h * head_dim;
        float kv = bf16_to_f32(kp[lane]);
        float k_pair = bf16_to_f32(kp[(lane < half) ? (lane + half) : (lane - half)]);
        float ck = cos_tab[static_cast<size_t>(ki) * head_dim + lane];
        float sk = sin_tab[static_cast<size_t>(ki) * head_dim + lane];
        float k_rot = (lane < half) ? (kv * ck - k_pair * sk) : (kv * ck + k_pair * sk);

        float dot = wave_sum(q_rot * k_rot) * scale;
        float new_m = fmaxf(m_run, dot);
        float alpha = (m_run > -1e20f) ? expf(m_run - new_m) : 0.0f;
        float p = expf(dot - new_m);
        l_run = l_run * alpha + p;
        m_run = new_m;

        const uint16_t* vp = v + b_off + static_cast<size_t>(ki) * D + h * head_dim;
        acc = acc * alpha + p * bf16_to_f32(vp[lane]);
    }
    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    out[b_off + static_cast<size_t>(qi) * D + h * head_dim + lane] = f32_to_bf16(acc * inv_l);
}

// Residual Vector Quantization nearest codebook search + in-place residual subtraction (1 WG/frame)
__global__ void rvq_encode_kernel(float* residual, const float* codebook, int32_t* out_codes, int T, int dim, int bins) {
    int t = blockIdx.x;
    int tid = threadIdx.x;  // 0..255
    if (t >= T) return;
    float* res = residual + static_cast<size_t>(t) * dim;

    float best_dist = 1e30f;
    int best_bin = 0;
    for (int b = tid; b < bins; b += blockDim.x) {
        const float* cb = codebook + static_cast<size_t>(b) * dim;
        float d2 = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float diff = res[i] - cb[i];
            d2 += diff * diff;
        }
        if (d2 < best_dist) {
            best_dist = d2;
            best_bin = b;
        }
    }
    __shared__ float sm_d[256];
    __shared__ int sm_b[256];
    sm_d[tid] = best_dist;
    sm_b[tid] = best_bin;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_d[tid + s] < sm_d[tid]) {
            sm_d[tid] = sm_d[tid + s];
            sm_b[tid] = sm_b[tid + s];
        }
        __syncthreads();
    }
    int win = sm_b[0];
    if (tid == 0) out_codes[t] = win;
    const float* wcb = codebook + static_cast<size_t>(win) * dim;
    for (int i = tid; i < dim; i += blockDim.x) res[i] -= wcb[i];
}

__global__ void sum4_bf16_kernel(uint16_t* a, const uint16_t* b, const uint16_t* c, const uint16_t* d, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]) + bf16_to_f32(c[i]) + bf16_to_f32(d[i]));
    }
}

}  // namespace

void gemm_bf16_nt(
    rocblas_handle handle, int M, int N, int K,
    const uint16_t* A, const uint16_t* B, uint16_t* C, float alpha, float beta) {
    // Row-major C[M, N] = A[M, K] * B[N, K]^T  <==>  Col-major C^T[N, M] = B^T^T[N, K] * A^T[K, M]
    // B stored row-major [N, K] == col-major [K, N], so transA = T gives [N, K]; A row-major [M, K] == col-major [K, M], transB = N.
    rocblas_status st = rocblas_gemm_ex(
        handle,
        rocblas_operation_transpose,
        rocblas_operation_none,
        N, M, K,
        &alpha,
        B, rocblas_datatype_bf16_r, K,
        A, rocblas_datatype_bf16_r, K,
        &beta,
        C, rocblas_datatype_bf16_r, N,
        C, rocblas_datatype_bf16_r, N,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) {
        throw std::runtime_error("rocblas_gemm_ex (bf16_nt) failed: " + std::to_string(static_cast<int>(st)));
    }
}

void gemm_bf16_to_f32_nt(
    rocblas_handle handle, int M, int N, int K,
    const uint16_t* A, const uint16_t* B, float* C) {
    float alpha = 1.0f, beta = 0.0f;
    rocblas_status st = rocblas_gemm_ex(
        handle,
        rocblas_operation_transpose,
        rocblas_operation_none,
        N, M, K,
        &alpha,
        B, rocblas_datatype_bf16_r, K,
        A, rocblas_datatype_bf16_r, K,
        &beta,
        C, rocblas_datatype_f32_r, N,
        C, rocblas_datatype_f32_r, N,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) {
        throw std::runtime_error("rocblas_gemm_ex (bf16_to_f32_nt) failed: " + std::to_string(static_cast<int>(st)));
    }
}

void embed_lookup_bf16(const int64_t* ids, const uint16_t* embed_w, uint16_t* out, int M, int H, hipStream_t stream) {
    hipLaunchKernelGGL(embed_lookup_kernel, dim3(M), dim3(256), 0, stream, ids, embed_w, out, M, H);
}

void rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out, int M, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(rmsnorm_kernel, dim3(M), dim3(256), 0, stream, x, w, out, M, D, eps);
}

void layernorm_bf16(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* out, int M, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(layernorm_kernel, dim3(M), dim3(256), 0, stream, x, w, b, out, M, D, eps);
}

void add_bf16_inplace(uint16_t* dst, const uint16_t* src, size_t n, hipStream_t stream) {
    hipLaunchKernelGGL(add_bf16_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)), dim3(256), 0, stream, dst, src, n);
}

void add_bias_bf16_inplace(uint16_t* dst, const uint16_t* bias, int M, int D, hipStream_t stream) {
    size_t tot = static_cast<size_t>(M) * D;
    hipLaunchKernelGGL(add_bias_bf16_kernel, dim3(static_cast<uint32_t>((tot + 255) / 256)), dim3(256), 0, stream, dst, bias, M, D);
}

void silu_mul_bf16(const uint16_t* gate_up, uint16_t* out, int M, int inter, hipStream_t stream) {
    size_t tot = static_cast<size_t>(M) * inter;
    hipLaunchKernelGGL(silu_mul_kernel, dim3(static_cast<uint32_t>((tot + 255) / 256)), dim3(256), 0, stream, gate_up, out, M, inter);
}

void gelu_bf16_inplace(uint16_t* x, size_t n, hipStream_t stream) {
    hipLaunchKernelGGL(gelu_inplace_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)), dim3(256), 0, stream, x, n);
}

void scale_bf16_inplace(uint16_t* x, float scale, size_t n, hipStream_t stream) {
    hipLaunchKernelGGL(scale_inplace_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)), dim3(256), 0, stream, x, scale, n);
}

void paged_attention_bf16(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* kv_slots, const int32_t* kv_offsets, const int32_t* q_offsets,
    const uint16_t* sinks, uint16_t* out,
    int bs, int nq, int nkv, int head_dim, int v_dim,
    int sliding_window, float sm_scale, hipStream_t stream,
    int total_q) {
    if (total_q < 0) {
        int32_t h_tot = 0;
        (void)hipMemcpyAsync(&h_tot, q_offsets + bs, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);
        total_q = h_tot;
    }
    if (total_q <= 0) return;
    if (bs == 1 && total_q >= 16 && head_dim == 192 && v_dim == 128) {
        int n_q_tiles = (total_q + 63) / 64;
        hipLaunchKernelGGL(
            paged_flash_prefill_mfma_d192_v128_kernel, dim3(n_q_tiles, nq), dim3(256), 0, stream,
            q, k_cache, v_cache, kv_slots, kv_offsets, q_offsets, sinks, out,
            nq, nkv, sliding_window, sm_scale);
    } else {
        hipLaunchKernelGGL(
            paged_attention_bf16_kernel, dim3(total_q, nq), dim3(64), 0, stream,
            q, k_cache, v_cache, kv_slots, kv_offsets, q_offsets, sinks, out,
            bs, nq, nkv, head_dim, v_dim, sliding_window, sm_scale);
    }
}
void paged_attention_fp8_fnuz(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const int32_t* kv_slots, const int32_t* kv_offsets, const int32_t* q_offsets,
    const uint16_t* sinks, uint16_t* out,
    int bs, int nq, int nkv, int head_dim, int v_dim,
    int sliding_window, float sm_scale, float k_scale, float v_scale, hipStream_t stream,
    int total_q) {
    if (total_q < 0) {
        int32_t h_tot = 0;
        (void)hipMemcpyAsync(&h_tot, q_offsets + bs, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);
        total_q = h_tot;
    }
    if (total_q <= 0) return;
    hipLaunchKernelGGL(
        paged_attention_fp8_fnuz_kernel, dim3(total_q, nq), dim3(64), 0, stream,
        q, k_cache, v_cache, kv_slots, kv_offsets, q_offsets, sinks, out,
        bs, nq, nkv, head_dim, v_dim, sliding_window, sm_scale, k_scale, v_scale);
}

void mimo_router_topk(
    const float* logits_f32, const float* bias_f32, int32_t* out_ids, float* out_tw,
    int M, int E, int topk, hipStream_t stream) {
    hipLaunchKernelGGL(mimo_router_topk_kernel, dim3(M), dim3(64), 0, stream, logits_f32, bias_f32, out_ids, out_tw, M, E, topk);
}

void build_rope_cache_bf16(uint16_t* out, int max_pos, int rotary_dim, double theta, hipStream_t stream) {
    hipLaunchKernelGGL(build_rope_cache_kernel, dim3(max_pos), dim3(rotary_dim >> 1), 0, stream, out, max_pos, rotary_dim, theta);
}

void dflash_ctx_kv_scatter(
    const uint16_t* flat_kv, const uint16_t* const k_norm_w[5],
    const uint16_t* cos_sin_swa, const int64_t* positions, const int64_t* kv_locs,
    uint16_t* const k_caches[5], uint16_t* const v_caches[5],
    int64_t k_stride_tok, int64_t v_stride_tok, int M, float eps, float v_scale, hipStream_t stream) {
    DflashScatterPtrs ptrs{};
    for (int i = 0; i < 5; ++i) {
        ptrs.k_norm[i] = k_norm_w[i];
        ptrs.k_cache[i] = k_caches[i];
        ptrs.v_cache[i] = v_caches[i];
    }
    hipLaunchKernelGGL(
        dflash_ctx_kv_scatter_kernel, dim3(M * 5 * 2), dim3(128), 0, stream,
        flat_kv, ptrs, cos_sin_swa, positions, kv_locs, k_stride_tok, v_stride_tok, M, eps, v_scale);
}

void capture_aux_slot(const uint16_t* resid, uint16_t* aux_cat, int slot_idx, int M, int H, hipStream_t stream) {
    hipLaunchKernelGGL(capture_aux_slot_kernel, dim3(M), dim3(256), 0, stream, resid, aux_cat, slot_idx, M, H);
}

void convert_e4m3fn_to_fnuz(const uint8_t* src, uint8_t* dst, size_t n, hipStream_t stream) {
    hipLaunchKernelGGL(e4m3fn_to_fnuz_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)), dim3(256), 0, stream, src, dst, n);
}

void scale_f32(const float* src, float* dst, float mult, size_t n, hipStream_t stream) {
    hipLaunchKernelGGL(scale_f32_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)), dim3(256), 0, stream, src, dst, mult, n);
}

void dequant_fp8_blk128_to_bf16(const uint8_t* w_fnuz, const float* s_2x, uint16_t* out_bf16, int N, int K, hipStream_t stream) {
    size_t tot = static_cast<size_t>(N) * K;
    hipLaunchKernelGGL(dequant_fp8_blk128_kernel, dim3(static_cast<uint32_t>((tot + 255) / 256)), dim3(256), 0, stream, w_fnuz, s_2x, out_bf16, N, K);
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

void vision_conv3d_patch_embed(
    const float* flat_patches, const uint16_t* weight, uint16_t* out,
    int N_patches, int patch_dim, int embed_dim, rocblas_handle handle, hipStream_t stream) {
    size_t n = static_cast<size_t>(N_patches) * patch_dim;
    uint16_t* tmp_bf16 = nullptr;
    (void)hipMalloc(&tmp_bf16, n * sizeof(uint16_t));
    hipLaunchKernelGGL(float_to_bf16_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)), dim3(256), 0, stream, flat_patches, tmp_bf16, n);
    (void)rocblas_set_stream(handle, stream);
    gemm_bf16_nt(handle, N_patches, embed_dim, patch_dim, tmp_bf16, weight, out);
    (void)hipStreamSynchronize(stream);
    (void)hipFree(tmp_bf16);
}

void vision_rope_and_attn(
    const uint16_t* qkv, const float* cos_tab, const float* sin_tab,
    const uint16_t* sinks, uint16_t* out,
    int seq_len, int n_heads, int n_kv, int head_dim, int window_size, bool full_attn, hipStream_t stream) {
    hipLaunchKernelGGL(
        vision_rope_attn_kernel, dim3(seq_len, n_heads), dim3(64), 0, stream,
        qkv, cos_tab, sin_tab, sinks, out, seq_len, n_heads, n_kv, head_dim, window_size, full_attn);
}

void vision_permute_merge_units(
    const uint16_t* in, uint16_t* out, const int32_t* index, int num_groups, int unit_size, int dim, hipStream_t stream) {
    size_t tot = static_cast<size_t>(num_groups) * unit_size * dim;
    hipLaunchKernelGGL(vision_permute_kernel, dim3(static_cast<uint32_t>((tot + 255) / 256)), dim3(256), 0, stream, in, out, index, num_groups, unit_size, dim);
}

void conv1d_bf16(
    const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* out,
    int L_in, int C_in, int C_out, int K, int stride, int pad, bool apply_gelu, hipStream_t stream) {
    int L_out = (L_in + 2 * pad - K) / stride + 1;
    hipLaunchKernelGGL(
        conv1d_bf16_kernel, dim3(L_out, (C_out + 63) / 64), dim3(64), 0, stream,
        x, w, b, out, L_in, L_out, C_in, C_out, K, stride, pad, apply_gelu);
}

void audio_attn_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* cos_tab, const float* sin_tab, uint16_t* out,
    int B, int L, int n_heads, int head_dim, int window_size, bool causal, hipStream_t stream) {
    hipLaunchKernelGGL(
        audio_attn_bf16_kernel, dim3(B * L, n_heads), dim3(64), 0, stream,
        q, k, v, cos_tab, sin_tab, out, B, L, n_heads, head_dim, window_size, causal);
}

void rvq_encode_step(float* residual, const float* codebook, int32_t* out_codes, int T, int dim, int bins, hipStream_t stream) {
    hipLaunchKernelGGL(rvq_encode_kernel, dim3(T), dim3(256), 0, stream, residual, codebook, out_codes, T, dim, bins);
}

void tp4_p2p_allreduce_bf16(uint16_t* ptrs[4], uint16_t* scratch_g0, size_t num_elems, hipStream_t streams[4]) {
    size_t bytes = num_elems * sizeof(uint16_t);
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(streams[r]);
    }
    (void)hipSetDevice(0);
    // Copy ranks 1,2,3 into GPU0 contiguous scratch [3, num_elems] via xGMI P2P
    for (int r = 1; r < 4; ++r) {
        (void)hipMemcpyPeerAsync(scratch_g0 + (r - 1) * num_elems, 0, ptrs[r], r, bytes, streams[0]);
    }
    hipLaunchKernelGGL(
        sum4_bf16_kernel, dim3(static_cast<uint32_t>((num_elems + 255) / 256)), dim3(256), 0, streams[0],
        ptrs[0], scratch_g0, scratch_g0 + num_elems, scratch_g0 + 2 * num_elems, num_elems);
    for (int r = 1; r < 4; ++r) {
        (void)hipMemcpyPeerAsync(ptrs[r], r, ptrs[0], 0, bytes, streams[0]);
    }
    (void)hipStreamSynchronize(streams[0]);
}

__global__ void reset_ipc_flags_fast_kernel(
    uint8_t* mq_ipc, uint8_t* xo_ipc, uint8_t* dh_ipc, size_t dh_ipc_u32,
    uint32_t* dh_part, size_t dh_part_u32,
    uint32_t* mq_ctl, uint32_t* xo_ctl, uint32_t* dh_ctl,
    uint32_t* mq_ch_ready, uint32_t* xo_ss_tag,
    uint32_t* xo_router_flags, uint32_t* xo_qkv_cnt,
    uint32_t* dfm_rdy_x, uint32_t* dfm_rdy_inter, uint32_t* dfm_rdy_a,
    uint32_t* pflags, uint32_t* va_done_cnt, size_t va_done_u32) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    // 1. Control & epoch words (64 u32 each; ctl[0]=1, ctl[1..63]=0)
    if (tid < 64) {
        mq_ctl[tid] = (tid == 0) ? 1u : 0u;
        xo_ctl[tid] = (tid == 0) ? 1u : 0u;
        dh_ctl[tid] = (tid == 0) ? 1u : 0u;
    }

    // 2. moear_qkv IPC flag tails: [2 par][4 peer] * 512 u32 at PAYLOAD_BYTES (4194304), stride 4196352
    constexpr size_t MQ_PAYLOAD = 512ull * 4096 * 2;
    constexpr size_t MQ_PEER_STRIDE = MQ_PAYLOAD + 512ull * 4;
    constexpr size_t MQ_FLAG_U32 = 512;
    for (size_t i = tid; i < 8 * MQ_FLAG_U32; i += stride) {
        size_t slot = i / MQ_FLAG_U32;
        size_t off = i % MQ_FLAG_U32;
        uint32_t* fp = reinterpret_cast<uint32_t*>(mq_ipc + slot * MQ_PEER_STRIDE + MQ_PAYLOAD);
        fp[off] = 0u;
    }

    // 3. xgpu_o legacy IPC flags:
    //    (a) FAST16_FLAG_OFF = 262144, 256*64B = 4096 u32 per [2 par][4 peer]
    //    (b) PAYLOAD_BYTES = 144*4096*2 = 1179648, 256 u32 per [2 par][4 peer]
    constexpr size_t XO_LEG_PAYLOAD = 144ull * 4096 * 2;
    constexpr size_t XO_LEG_PEER_STRIDE = XO_LEG_PAYLOAD + 256ull * 4;
    constexpr size_t XO_LEG_SLOT_BYTES = 4ull * XO_LEG_PEER_STRIDE;
    constexpr size_t XO_HI_IPC_OFF = (2ull * XO_LEG_SLOT_BYTES + 255ull) & ~255ull;
    constexpr size_t XO_HI_FLAG_OFF = 512ull * 4096 * 2;
    constexpr size_t XO_HI_FLAG_U32 = 256ull * 16;  // 16384 B = 4096 u32
    constexpr size_t XO_HI_PEER_STRIDE = XO_HI_FLAG_OFF + 256ull * 64;
    for (size_t i = tid; i < 8 * 4096; i += stride) {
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

    // 4. draft_head IPC buffer (tiny: <= 49 KB)
    uint32_t* dh_u32 = reinterpret_cast<uint32_t*>(dh_ipc);
    for (size_t i = tid; i < dh_ipc_u32; i += stride) dh_u32[i] = 0u;
    if (dh_part) {
        uint4 zero4{0, 0, 0, 0};
        uint4* dp4 = reinterpret_cast<uint4*>(dh_part);
        const size_t n4 = dh_part_u32 >> 2;
        for (size_t i = tid; i < n4; i += stride) dp4[i] = zero4;
    }

    // 5. Internal synchronization tags & flags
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

void reset_ipc_flags_fast(
    uint8_t* mq_ipc, uint8_t* xo_ipc, uint8_t* dh_ipc, size_t dh_ipc_bytes,
    void* dh_part, size_t dh_part_bytes,
    uint32_t* mq_ctl, uint32_t* xo_ctl, uint32_t* dh_ctl,
    uint32_t* mq_ch_ready, uint32_t* xo_ss_tag,
    uint32_t* xo_router_flags, uint32_t* xo_qkv_cnt,
    uint32_t* dfm_rdy_x, uint32_t* dfm_rdy_inter, uint32_t* dfm_rdy_a,
    uint32_t* pflags, uint32_t* va_done_cnt, size_t va_done_u32,
    hipStream_t stream) {
    hipLaunchKernelGGL(
        reset_ipc_flags_fast_kernel, dim3(256), dim3(256), 0, stream,
        mq_ipc, xo_ipc, dh_ipc, dh_ipc_bytes / 4,
        static_cast<uint32_t*>(dh_part), dh_part_bytes / 4,
        mq_ctl, xo_ctl, dh_ctl,
        mq_ch_ready, xo_ss_tag, xo_router_flags, xo_qkv_cnt,
        dfm_rdy_x, dfm_rdy_inter, dfm_rdy_a, pflags, va_done_cnt, va_done_u32);
}

// ---------------------------------------------------------------------------
// Fast FP8 E4M3FNUZ Dynamic Per-Token Quant & Block-128 -> Per-Row Requant
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp8_fnuz_to_f32_dev(uint8_t b) {
    if (b == 0u || b == 0x80u) return 0.0f;
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xf;
    int mant = b & 0x7;
    float v = (exp == 0) ? (ldexpf(static_cast<float>(mant), -10)) : (ldexpf(1.0f + mant * 0.125f, exp - 8));
    return sign ? -v : v;
}

__device__ __forceinline__ uint8_t f32_to_fp8_fnuz_dev(float f) {
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(f, 0.0f, 0, false);
    return static_cast<uint8_t>(pk & 0xffu);
}

__global__ void __launch_bounds__(256, 4) quant_per_token_fp8_fnuz_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ out, float* __restrict__ scale, int M, int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n_vec = K >> 3;  // 8 bf16 per uint4
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
    uint2* orow = reinterpret_cast<uint2*>(out + static_cast<size_t>(m) * K);
    __shared__ float sm[4];
    if (K == 2048) {
        // Single-pass register-cached path: 256 threads * 8 bf16 = 2048 elems (1x load, 1x barrier!)
        const uint4 v = xr[tid];
        const float f0 = bf16_to_f32(v.x & 0xffffu), f1 = bf16_to_f32(v.x >> 16);
        const float f2 = bf16_to_f32(v.y & 0xffffu), f3 = bf16_to_f32(v.y >> 16);
        const float f4 = bf16_to_f32(v.z & 0xffffu), f5 = bf16_to_f32(v.z >> 16);
        const float f6 = bf16_to_f32(v.w & 0xffffu), f7 = bf16_to_f32(v.w >> 16);
        float am = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                         fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        am = wave_max(am);
        if ((tid & 63) == 0) sm[tid >> 6] = am;
        __syncthreads();
        const float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        const float am_s = fmaxf(tot, 1e-10f);
        if (tid == 0) scale[m] = am_s * (1.0f / 240.0f);
        const float inv = 240.0f / am_s;
        uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(f0 * inv, f1 * inv, 0, false);
        p0 = __builtin_amdgcn_cvt_pk_fp8_f32(f2 * inv, f3 * inv, p0, true);
        uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(f4 * inv, f5 * inv, 0, false);
        p1 = __builtin_amdgcn_cvt_pk_fp8_f32(f6 * inv, f7 * inv, p1, true);
        orow[tid] = make_uint2(p0, p1);
        return;
    }
    if (K == 4096) {
        // Single-pass register-cached path: 256 threads * 16 bf16 = 4096 elems (1x load, 1x barrier!)
        const uint4 v0 = xr[tid];
        const uint4 v1 = xr[tid + 256];
        float f[16] = {
            bf16_to_f32(v0.x & 0xffffu), bf16_to_f32(v0.x >> 16),
            bf16_to_f32(v0.y & 0xffffu), bf16_to_f32(v0.y >> 16),
            bf16_to_f32(v0.z & 0xffffu), bf16_to_f32(v0.z >> 16),
            bf16_to_f32(v0.w & 0xffffu), bf16_to_f32(v0.w >> 16),
            bf16_to_f32(v1.x & 0xffffu), bf16_to_f32(v1.x >> 16),
            bf16_to_f32(v1.y & 0xffffu), bf16_to_f32(v1.y >> 16),
            bf16_to_f32(v1.z & 0xffffu), bf16_to_f32(v1.z >> 16),
            bf16_to_f32(v1.w & 0xffffu), bf16_to_f32(v1.w >> 16),
        };
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(f[j]));
        am = wave_max(am);
        if ((tid & 63) == 0) sm[tid >> 6] = am;
        __syncthreads();
        const float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        const float am_s = fmaxf(tot, 1e-10f);
        if (tid == 0) scale[m] = am_s * (1.0f / 240.0f);
        const float inv = 240.0f / am_s;
        uint32_t q0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[0] * inv, f[1] * inv, 0, false);
        q0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[2] * inv, f[3] * inv, q0, true);
        uint32_t q1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[4] * inv, f[5] * inv, 0, false);
        q1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[6] * inv, f[7] * inv, q1, true);
        uint32_t q2 = __builtin_amdgcn_cvt_pk_fp8_f32(f[8] * inv, f[9] * inv, 0, false);
        q2 = __builtin_amdgcn_cvt_pk_fp8_f32(f[10] * inv, f[11] * inv, q2, true);
        uint32_t q3 = __builtin_amdgcn_cvt_pk_fp8_f32(f[12] * inv, f[13] * inv, 0, false);
        q3 = __builtin_amdgcn_cvt_pk_fp8_f32(f[14] * inv, f[15] * inv, q3, true);
        orow[tid] = make_uint2(q0, q1);
        orow[tid + 256] = make_uint2(q2, q3);
        return;
    }
    float am = 0.0f;
    for (int i = tid; i < n_vec; i += 256) {
        uint4 v = xr[i];
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            am = fmaxf(am, fabsf(bf16_to_f32(ws[j] & 0xffffu)));
            am = fmaxf(am, fabsf(bf16_to_f32(ws[j] >> 16)));
        }
    }
    am = wave_max(am);
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    const float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float am_s = fmaxf(tot, 1e-10f);
    if (tid == 0) scale[m] = am_s * (1.0f / 240.0f);
    const float inv = 240.0f / am_s;
    for (int i = tid; i < n_vec; i += 256) {
        uint4 v = xr[i];
        uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(v.x & 0xffffu) * inv, bf16_to_f32(v.x >> 16) * inv, 0, false);
        p0 = __builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(v.y & 0xffffu) * inv, bf16_to_f32(v.y >> 16) * inv, p0, true);
        uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(v.z & 0xffffu) * inv, bf16_to_f32(v.z >> 16) * inv, 0, false);
        p1 = __builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(v.w & 0xffffu) * inv, bf16_to_f32(v.w >> 16) * inv, p1, true);
        orow[i] = make_uint2(p0, p1);
    }
}

__global__ void __launch_bounds__(256, 4) quant_per_token_fp8_fnuz_strided_kernel(
    const uint16_t* __restrict__ x, int stride_elems,
    uint8_t* __restrict__ out, float* __restrict__ scale, int M, int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n_vec = K >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * stride_elems);
    float am = 0.0f;
    for (int i = tid; i < n_vec; i += 256) {
        uint4 v = xr[i];
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            am = fmaxf(am, fabsf(bf16_to_f32(ws[j] & 0xffffu)));
            am = fmaxf(am, fabsf(bf16_to_f32(ws[j] >> 16)));
        }
    }
    am = wave_max(am);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    if (tid == 0) {
        float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float am_s = fmaxf(tot, 1e-10f);
        scale[m] = am_s * (1.0f / 240.0f);
        sm[0] = 240.0f / am_s;
    }
    __syncthreads();
    const float inv = sm[0];
    uint2* orow = reinterpret_cast<uint2*>(out + static_cast<size_t>(m) * K);
    for (int i = tid; i < n_vec; i += 256) {
        uint4 v = xr[i];
        uint32_t p0 = (__builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(v.x & 0xffffu) * inv, bf16_to_f32(v.x >> 16) * inv, 0, false) & 0xffffu)
                    | ((__builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(v.y & 0xffffu) * inv, bf16_to_f32(v.y >> 16) * inv, 0, false) & 0xffffu) << 16);
        uint32_t p1 = (__builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(v.z & 0xffffu) * inv, bf16_to_f32(v.z >> 16) * inv, 0, false) & 0xffffu)
                    | ((__builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(v.w & 0xffffu) * inv, bf16_to_f32(v.w >> 16) * inv, 0, false) & 0xffffu) << 16);
        orow[i] = make_uint2(p0, p1);
    }
}

__global__ void __launch_bounds__(256, 4) rmsnorm_to_fp8_fnuz_4096_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint8_t* __restrict__ out_fp8, float* __restrict__ scale, int M, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(m) * 4096 + static_cast<size_t>(tid) * 16;
    const uint4 x0 = *reinterpret_cast<const uint4*>(x + base);
    const uint4 x1 = *reinterpret_cast<const uint4*>(x + base + 8);
    const uint4 w0 = *reinterpret_cast<const uint4*>(w + static_cast<size_t>(tid) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(w + static_cast<size_t>(tid) * 16 + 8);
    float v[16];
    const uint32_t xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const uint32_t ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float a = bf16_to_f32(xs[i] & 0xffffu);
        float b = bf16_to_f32(xs[i] >> 16);
        v[2 * i] = a;
        v[2 * i + 1] = b;
        ss += a * a + b * b;
    }
    ss = wave_sum(ss);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 4096.0f) + eps);
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float y0 = v[2 * i] * inv_rms * bf16_to_f32(ws[i] & 0xffffu);
        float y1 = v[2 * i + 1] * inv_rms * bf16_to_f32(ws[i] >> 16);
        v[2 * i] = y0;
        v[2 * i + 1] = y1;
        am = fmaxf(am, fmaxf(fabsf(y0), fabsf(y1)));
    }
    am = wave_max(am);
    __shared__ float sm_am[4];
    if ((tid & 63) == 0) sm_am[tid >> 6] = am;
    __syncthreads();
    const float tot_am = fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3]));
    const float am_s = fmaxf(tot_am, 1e-10f);
    const float inv = 240.0f / am_s;
    if (tid == 0) scale[m] = am_s * (1.0f / 240.0f);
    uint4 pk;
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(v[4 * i] * inv, v[4 * i + 1] * inv, 0, false);
        q[i] = __builtin_amdgcn_cvt_pk_fp8_f32(v[4 * i + 2] * inv, v[4 * i + 3] * inv, lo, true);
    }
    pk = make_uint4(q[0], q[1], q[2], q[3]);
    *reinterpret_cast<uint4*>(out_fp8 + base) = pk;
}

__global__ void __launch_bounds__(256, 4) silu_mul_to_fp8_fnuz_4096_kernel(
    const uint16_t* __restrict__ gu, uint8_t* __restrict__ out_fp8, float* __restrict__ scale, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const size_t g_base = static_cast<size_t>(m) * 8192 + static_cast<size_t>(tid) * 16;
    const uint4 g0 = *reinterpret_cast<const uint4*>(gu + g_base);
    const uint4 g1 = *reinterpret_cast<const uint4*>(gu + g_base + 8);
    const uint4 u0 = *reinterpret_cast<const uint4*>(gu + g_base + 4096);
    const uint4 u1 = *reinterpret_cast<const uint4*>(gu + g_base + 4096 + 8);
    const uint32_t gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const uint32_t us[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float v[16];
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float ga = bf16_to_f32(gs[i] & 0xffffu);
        float gb = bf16_to_f32(gs[i] >> 16);
        float ua = bf16_to_f32(us[i] & 0xffffu);
        float ub = bf16_to_f32(us[i] >> 16);
        float ya = (ga * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-(ga * 1.44269504088896340736f)))) * ua;
        float yb = (gb * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-(gb * 1.44269504088896340736f)))) * ub;
        v[2 * i] = ya;
        v[2 * i + 1] = yb;
        am = fmaxf(am, fmaxf(fabsf(ya), fabsf(yb)));
    }
    am = wave_max(am);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    const float tot_am = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float am_s = fmaxf(tot_am, 1e-10f);
    const float inv = 240.0f / am_s;
    if (tid == 0) scale[m] = am_s * (1.0f / 240.0f);
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(v[4 * i] * inv, v[4 * i + 1] * inv, 0, false);
        q[i] = __builtin_amdgcn_cvt_pk_fp8_f32(v[4 * i + 2] * inv, v[4 * i + 3] * inv, lo, true);
    }
    *reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(m) * 4096 + static_cast<size_t>(tid) * 16) =
        make_uint4(q[0], q[1], q[2], q[3]);
}

__global__ void __launch_bounds__(256, 4) requant_fp8_blk128_to_per_row_kernel(
    const uint8_t* __restrict__ w_blk, const float* __restrict__ s_blk,
    uint8_t* __restrict__ w_row, float* __restrict__ s_row, int N, int K) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int s_cols = K >> 7;
    const int nb = n >> 7;
    const uint8_t* wr = w_blk + static_cast<size_t>(n) * K;
    float am = 0.0f;
    for (int k = tid; k < K; k += 256) {
        float v = fp8_fnuz_to_f32_dev(wr[k]) * s_blk[nb * s_cols + (k >> 7)];
        am = fmaxf(am, fabsf(v));
    }
    am = wave_max(am);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    if (tid == 0) {
        float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        s_row[n] = fmaxf(tot, 1e-10f) * (1.0f / 240.0f);
        sm[0] = 240.0f / fmaxf(tot, 1e-10f);
    }
    __syncthreads();
    const float inv = sm[0];
    uint8_t* dst = w_row + static_cast<size_t>(n) * K;
    for (int k = tid; k < K; k += 256) {
        float v = fp8_fnuz_to_f32_dev(wr[k]) * s_blk[nb * s_cols + (k >> 7)] * inv;
        dst[k] = f32_to_fp8_fnuz_dev(v);
    }
}

// Batched DFlash QK-RMSNorm + Neox RoPE(64) + KV cache scatter for arbitrary M (1..512)!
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

__global__ void batch_greedy_verify_advance_kernel(
    const int64_t* __restrict__ pred_ids,
    const int32_t* __restrict__ draft_cands,
    const uint8_t* __restrict__ has_draft,
    const int32_t* __restrict__ old_prefs,
    const int32_t* __restrict__ kv_slot_table,
    int slot_stride,
    int32_t* __restrict__ out_acc_lens,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_bonus,
    int32_t* __restrict__ out_new_prefs,
    int64_t* __restrict__ out_ctx_pos,
    int64_t* __restrict__ out_ctx_loc,
    int B) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const bool hd = (has_draft[b] != 0);
    int al = 0;
    for (int j = 0; j < 7; ++j) {
        int32_t pred = static_cast<int32_t>(pred_ids[b * 8 + j]);
        out_tokens[b * 8 + al++] = pred;
        if (!hd || pred != draft_cands[b * 7 + j]) break;
        if (j == 6) out_tokens[b * 8 + al++] = static_cast<int32_t>(pred_ids[b * 8 + 7]);
    }
    if (al < 1) al = 1;
    if (al > 8) al = 8;
    int pref = old_prefs[b];
    out_acc_lens[b] = al;
    out_bonus[b] = out_tokens[b * 8 + al - 1];
    out_new_prefs[b] = pref + al;
    const int32_t* slots = kv_slot_table + static_cast<size_t>(b) * slot_stride;
    for (int j = 0; j < 8; ++j) {
        if (j < al) {
            out_ctx_pos[b * 8 + j] = pref + j;
            out_ctx_loc[b * 8 + j] = slots[j];
        } else {
            out_ctx_pos[b * 8 + j] = 0;
            out_ctx_loc[b * 8 + j] = -1;
        }
    }
}

__global__ void gather_kv_contiguous_bf16_kernel(
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ kv_slots,
    uint16_t* __restrict__ k_contig,
    uint16_t* __restrict__ v_contig,
    const int32_t* __restrict__ dst_indices,
    int total_kv, int k_row_elems, int v_row_elems) {
    const int t = blockIdx.x;
    if (t >= total_kv) return;
    const int32_t slot = kv_slots[t];
    const int tid = threadIdx.x;
    if (slot < 0) return;
    const int dst_t = dst_indices ? dst_indices[t] : t;
    if (dst_t < 0) return;
    const uint4* k_src = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(slot) * k_row_elems);
    uint4* k_dst = reinterpret_cast<uint4*>(k_contig + static_cast<size_t>(dst_t) * k_row_elems);
    const int k_vec = k_row_elems >> 3;
    for (int i = tid; i < k_vec; i += blockDim.x) k_dst[i] = k_src[i];

    const uint4* v_src = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(slot) * v_row_elems);
    uint4* v_dst = reinterpret_cast<uint4*>(v_contig + static_cast<size_t>(dst_t) * v_row_elems);
    const int v_vec = v_row_elems >> 3;
    for (int i = tid; i < v_vec; i += blockDim.x) v_dst[i] = v_src[i];
}
__global__ void gather_kv_contiguous_fp8_fnuz_to_bf16_kernel(
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ kv_slots,
    uint16_t* __restrict__ k_contig,
    uint16_t* __restrict__ v_contig,
    const int32_t* __restrict__ dst_indices,
    int total_kv, int k_row_elems, int v_row_elems,
    float k_scale, float v_scale) {
    const int t = blockIdx.x;
    if (t >= total_kv) return;
    const int32_t slot = kv_slots[t];
    if (slot < 0) return;
    const int dst_t = dst_indices ? dst_indices[t] : t;
    if (dst_t < 0) return;
    const int tid = threadIdx.x;

    // 4 FP8 bytes -> 4 BF16 shorts (8 bytes) via native v_cvt_pk_f32_fp8!
    const uint32_t* k_src4 = reinterpret_cast<const uint32_t*>(k_cache + static_cast<size_t>(slot) * k_row_elems);
    uint2* k_dst4 = reinterpret_cast<uint2*>(k_contig + static_cast<size_t>(dst_t) * k_row_elems);
    const int k_vec4 = k_row_elems >> 2;
    for (int i = tid; i < k_vec4; i += blockDim.x) {
        const uint32_t u = k_src4[i];
        v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(u), false);
        v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(u), true);
        uint32_t b0 = static_cast<uint32_t>(f32_to_bf16(f0[0] * k_scale))
                    | (static_cast<uint32_t>(f32_to_bf16(f0[1] * k_scale)) << 16);
        uint32_t b1 = static_cast<uint32_t>(f32_to_bf16(f1[0] * k_scale))
                    | (static_cast<uint32_t>(f32_to_bf16(f1[1] * k_scale)) << 16);
        k_dst4[i] = make_uint2(b0, b1);
    }

    const uint32_t* v_src4 = reinterpret_cast<const uint32_t*>(v_cache + static_cast<size_t>(slot) * v_row_elems);
    uint2* v_dst4 = reinterpret_cast<uint2*>(v_contig + static_cast<size_t>(dst_t) * v_row_elems);
    const int v_vec4 = v_row_elems >> 2;
    for (int i = tid; i < v_vec4; i += blockDim.x) {
        const uint32_t u = v_src4[i];
        v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(u), false);
        v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(u), true);
        uint32_t b0 = static_cast<uint32_t>(f32_to_bf16(f0[0] * v_scale))
                    | (static_cast<uint32_t>(f32_to_bf16(f0[1] * v_scale)) << 16);
        uint32_t b1 = static_cast<uint32_t>(f32_to_bf16(f1[0] * v_scale))
                    | (static_cast<uint32_t>(f32_to_bf16(f1[1] * v_scale)) << 16);
        v_dst4[i] = make_uint2(b0, b1);
    }
}

__global__ void shard_topk64_lse_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ inv_temps,
    const int32_t* __restrict__ draft_toks,
    int shard_offset,
    int shard_rows,
    int M,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_stats) {
    // Grid = M WGs, Block = 256 threads (4 waves).
    // Pass 1: find exact shard max.
    // Pass 2: compute exact shard sum_exp(v - max) + wave-local candidate extraction (cutoff max - 16.0f).
    // Pass 3: select top-64 descending across the shard (exact for all tokens >= max - 16.0f, plus full LSE!).
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const float inv_t = inv_temps[m];
    const float* row = logits + static_cast<size_t>(m) * shard_rows;

    __shared__ float sm_max[4];
    __shared__ float sm_sum[4];
    __shared__ float sm_cval[256];
    __shared__ int32_t sm_cid[256];
    __shared__ int sm_cnt;

    // Pass 1: exact shard max
    float tmax = -1e30f;
    for (int i = tid; i < shard_rows; i += 256) {
        float v = row[i] * inv_t;
        if (v > tmax) tmax = v;
    }
    tmax = wave_max(tmax);
    if (lane == 0) sm_max[wave] = tmax;
    __syncthreads();
    float rmax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));

    // Pass 2: exact shard sum_exp + per-thread top-1 fallback + candidate collection above cutoff
    if (tid == 0) sm_cnt = 0;
    __syncthreads();
    const float cutoff = rmax - 13.82f;
    float tsum = 0.0f;
    float best_v = -1e30f;
    int32_t best_id = -1;
    for (int i = tid; i < shard_rows; i += 256) {
        float v = row[i] * inv_t;
        float d = v - rmax;
        if (d > -80.0f) tsum += __expf(d);
        if (v > best_v) { best_v = v; best_id = shard_offset + i; }
        if (v >= cutoff) {
            int pos = atomicAdd(&sm_cnt, 1);
            if (pos < 256) {
                sm_cval[pos] = v;
                sm_cid[pos] = shard_offset + i;
            }
        }
    }
    tsum = wave_sum(tsum);
    if (lane == 0) sm_sum[wave] = tsum;
    __syncthreads();
    float rsum = sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3];

    // If >256 tokens cleared cutoff (very flat / high temp), fall back to each thread's local best (256 strided winners)
    int cnt = sm_cnt;
    if (cnt > 256 || cnt == 0) {
        sm_cval[tid] = best_v;
        sm_cid[tid] = best_id;
        cnt = 256;
    }
    __syncthreads();

    // Pass 3: 64-step parallel argmax extraction from sm_cval[0..cnt) into out_vals/out_ids[m, 0..63]
    // (64 x 1-wave reduction = ~3 us/WG!)
    const int K = 64;
    for (int k = 0; k < K; ++k) {
        float lv = (tid < cnt) ? sm_cval[tid] : -1e30f;
        int li = (tid < cnt) ? tid : -1;
        // Wave max with index
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            float ov = __shfl_xor(lv, off, 64);
            int oi = __shfl_xor(li, off, 64);
            if (ov > lv || (ov == lv && oi >= 0 && (li < 0 || oi < li))) { lv = ov; li = oi; }
        }
        if (lane == 0) {
            sm_max[wave] = lv;
            reinterpret_cast<int*>(sm_sum)[wave] = li;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sm_max[0];
            int bi = reinterpret_cast<int*>(sm_sum)[0];
            for (int w = 1; w < 4; ++w) {
                float wv = sm_max[w];
                int wi = reinterpret_cast<int*>(sm_sum)[w];
                if (wv > bv || (wv == bv && wi >= 0 && (bi < 0 || wi < bi))) { bv = wv; bi = wi; }
            }
            if (bi >= 0 && bv > -1e29f) {
                out_vals[static_cast<size_t>(m) * K + k] = bv;
                out_ids[static_cast<size_t>(m) * K + k] = sm_cid[bi];
                sm_cval[bi] = -1e30f;
            } else {
                out_vals[static_cast<size_t>(m) * K + k] = -1e30f;
                out_ids[static_cast<size_t>(m) * K + k] = -1;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_stats[static_cast<size_t>(m) * 4 + 0] = rmax;
        out_stats[static_cast<size_t>(m) * 4 + 1] = rsum;
        int32_t dt = draft_toks ? draft_toks[m] : -1;
        if (dt >= shard_offset && dt < shard_offset + shard_rows) {
            out_stats[static_cast<size_t>(m) * 4 + 2] = row[dt - shard_offset] * inv_t;
            out_stats[static_cast<size_t>(m) * 4 + 3] = 1.0f;
        } else {
            out_stats[static_cast<size_t>(m) * 4 + 2] = -1e30f;
            out_stats[static_cast<size_t>(m) * 4 + 3] = 0.0f;
        }
    }
}

__global__ void moe_topk8_reduce_bf16_kernel(
    const uint16_t* __restrict__ down,
    const int32_t* __restrict__ ids,
    uint16_t* __restrict__ out,
    int M, int H) {
    const int m = blockIdx.x;
    if (m >= M) return;
    int id[8];
    for (int k = 0; k < 8; ++k) id[k] = ids[m * 8 + k];
    const int n_vec = H >> 3;
    for (int vi = threadIdx.x; vi < n_vec; vi += blockDim.x) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (static_cast<unsigned>(id[k]) < 256u) {
                const uint4 v = reinterpret_cast<const uint4*>(down + static_cast<size_t>(m * 8 + k) * H)[vi];
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc[2 * q + 0] += bf16_to_f32(static_cast<uint16_t>(words[q] & 0xffffu));
                    acc[2 * q + 1] += bf16_to_f32(static_cast<uint16_t>(words[q] >> 16));
                }
            }
        }
        uint4 res;
        res.x = static_cast<uint32_t>(f32_to_bf16(acc[0])) | (static_cast<uint32_t>(f32_to_bf16(acc[1])) << 16);
        res.y = static_cast<uint32_t>(f32_to_bf16(acc[2])) | (static_cast<uint32_t>(f32_to_bf16(acc[3])) << 16);
        res.z = static_cast<uint32_t>(f32_to_bf16(acc[4])) | (static_cast<uint32_t>(f32_to_bf16(acc[5])) << 16);
        res.w = static_cast<uint32_t>(f32_to_bf16(acc[6])) | (static_cast<uint32_t>(f32_to_bf16(acc[7])) << 16);
        reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * H)[vi] = res;
    }
}

__global__ void shard_argmax_f32_kernel(
    const float* __restrict__ logits, int shard_offset, int shard_rows, int M,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const float* row = logits + static_cast<size_t>(m) * shard_rows;
    float bv = -1e30f;
    int32_t bi = shard_offset;
    for (int i = tid; i < shard_rows; i += 256) {
        float v = row[i];
        if (v > bv || (v == bv && (shard_offset + i) < bi)) { bv = v; bi = shard_offset + i; }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 64);
        int32_t oi = __shfl_xor(bi, off, 64);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sm_v[4];
    __shared__ int32_t sm_i[4];
    if (lane == 0) { sm_v[wave] = bv; sm_i[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        float rv = sm_v[0]; int32_t ri = sm_i[0];
        for (int w = 1; w < 4; ++w) {
            if (sm_v[w] > rv || (sm_v[w] == rv && sm_i[w] < ri)) { rv = sm_v[w]; ri = sm_i[w]; }
        }
        out_vals[m] = rv;
        out_ids[m] = ri;
    }
}

__global__ void shard_argmax_bf16_kernel(
    const uint16_t* __restrict__ logits, int shard_offset, int shard_rows, int M,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const uint16_t* row = logits + static_cast<size_t>(m) * shard_rows;
    float bv = -1e30f;
    int32_t bi = shard_offset;
    for (int i = tid; i < shard_rows; i += 256) {
        float v = bf16_to_f32(row[i]);
        if (v > bv || (v == bv && (shard_offset + i) < bi)) { bv = v; bi = shard_offset + i; }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 64);
        int32_t oi = __shfl_xor(bi, off, 64);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sm_v[4];
    __shared__ int32_t sm_i[4];
    if (lane == 0) { sm_v[wave] = bv; sm_i[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        float rv = sm_v[0]; int32_t ri = sm_i[0];
        for (int w = 1; w < 4; ++w) {
            if (sm_v[w] > rv || (sm_v[w] == rv && sm_i[w] < ri)) { rv = sm_v[w]; ri = sm_i[w]; }
        }
        out_vals[m] = rv;
        out_ids[m] = ri;
    }
}

void quant_per_token_fp8_fnuz(
    const uint16_t* x_bf16, uint8_t* x_fp8, float* scale_f32, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(quant_per_token_fp8_fnuz_kernel, dim3(M), dim3(256), 0, stream, x_bf16, x_fp8, scale_f32, M, K);
}

void quant_per_token_fp8_fnuz_strided(
    const uint16_t* x_bf16, int stride_elems, uint8_t* x_fp8, float* scale_f32, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(quant_per_token_fp8_fnuz_strided_kernel, dim3(M), dim3(256), 0, stream,
                       x_bf16, stride_elems, x_fp8, scale_f32, M, K);
}

void rmsnorm_to_fp8_fnuz(
    const uint16_t* x_bf16, const uint16_t* w_bf16,
    uint8_t* out_fp8, float* scale_f32, int M, int D, float eps, hipStream_t stream) {
    if (M <= 0 || D <= 0) return;
    if (D == 4096) {
        hipLaunchKernelGGL(rmsnorm_to_fp8_fnuz_4096_kernel, dim3(M), dim3(256), 0, stream,
                           x_bf16, w_bf16, out_fp8, scale_f32, M, eps);
        return;
    }
    throw std::runtime_error("rmsnorm_to_fp8_fnuz only supports D=4096");
}

void silu_mul_to_fp8_fnuz(
    const uint16_t* gate_up_bf16, uint8_t* out_fp8, float* scale_f32, int M, int inter, hipStream_t stream) {
    if (M <= 0 || inter <= 0) return;
    if (inter == 4096) {
        hipLaunchKernelGGL(silu_mul_to_fp8_fnuz_4096_kernel, dim3(M), dim3(256), 0, stream,
                           gate_up_bf16, out_fp8, scale_f32, M);
        return;
    }
    throw std::runtime_error("silu_mul_to_fp8_fnuz only supports inter=4096");
}

void requant_fp8_blk128_to_per_row(
    const uint8_t* w_blk, const float* s_blk, uint8_t* w_row, float* s_row, int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(requant_fp8_blk128_to_per_row_kernel, dim3(N), dim3(256), 0, stream, w_blk, s_blk, w_row, s_row, N, K);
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

void batch_greedy_verify_advance_gpu(
    const int64_t* pred_ids, const int32_t* draft_cands, const uint8_t* has_draft,
    const int32_t* old_prefs, const int32_t* kv_slot_table, int slot_stride,
    int32_t* out_acc_lens, int32_t* out_tokens, int32_t* out_bonus,
    int32_t* out_new_prefs, int64_t* out_ctx_pos, int64_t* out_ctx_loc,
    int B, hipStream_t stream) {
    if (B <= 0) return;
    hipLaunchKernelGGL(
        batch_greedy_verify_advance_kernel, dim3((B + 63) / 64), dim3(64), 0, stream,
        pred_ids, draft_cands, has_draft, old_prefs, kv_slot_table, slot_stride,
        out_acc_lens, out_tokens, out_bonus, out_new_prefs, out_ctx_pos, out_ctx_loc, B);
}

void gather_kv_contiguous_bf16(
    const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* kv_slots,
    uint16_t* k_contig, uint16_t* v_contig,
    int total_kv, int nkv, int head_dim, int v_dim,
    hipStream_t stream,
    const int32_t* dst_indices) {
    if (total_kv <= 0) return;
    const int k_row = nkv * head_dim;
    const int v_row = nkv * v_dim;
    hipLaunchKernelGGL(
        gather_kv_contiguous_bf16_kernel, dim3(total_kv), dim3(256), 0, stream,
        k_cache, v_cache, kv_slots, k_contig, v_contig, dst_indices, total_kv, k_row, v_row);
}
void gather_kv_contiguous_fp8_fnuz_to_bf16(
    const uint8_t* k_cache, const uint8_t* v_cache,
    const int32_t* kv_slots,
    uint16_t* k_contig, uint16_t* v_contig,
    int total_kv, int nkv, int head_dim, int v_dim,
    float k_scale, float v_scale,
    hipStream_t stream,
    const int32_t* dst_indices) {
    if (total_kv <= 0) return;
    const int k_row = nkv * head_dim;
    const int v_row = nkv * v_dim;
    hipLaunchKernelGGL(
        gather_kv_contiguous_fp8_fnuz_to_bf16_kernel, dim3(total_kv), dim3(256), 0, stream,
        k_cache, v_cache, kv_slots, k_contig, v_contig, dst_indices,
        total_kv, k_row, v_row, k_scale, v_scale);
}

void shard_topk64_lse_f32(
    const float* logits_shard, const float* inv_temps, const int32_t* draft_toks,
    int shard_offset, int shard_rows, int M,
    float* out_vals, int32_t* out_ids, float* out_stats, hipStream_t stream) {
    if (M <= 0 || shard_rows <= 0) return;
    hipLaunchKernelGGL(
        shard_topk64_lse_f32_kernel, dim3(M), dim3(256), 0, stream,
        logits_shard, inv_temps, draft_toks, shard_offset, shard_rows, M,
        out_vals, out_ids, out_stats);
}

void moe_topk8_reduce_bf16(
    const uint16_t* down, const int32_t* ids, uint16_t* out,
    int M, int H, hipStream_t stream) {
    if (M <= 0 || H <= 0) return;
    hipLaunchKernelGGL(moe_topk8_reduce_bf16_kernel, dim3(M), dim3(256), 0, stream, down, ids, out, M, H);
}

void shard_argmax_f32(
    const float* logits_shard, int shard_offset, int shard_rows, int M,
    float* out_vals, int32_t* out_ids, hipStream_t stream) {
    if (M <= 0 || shard_rows <= 0) return;
    hipLaunchKernelGGL(shard_argmax_f32_kernel, dim3(M), dim3(256), 0, stream,
                       logits_shard, shard_offset, shard_rows, M, out_vals, out_ids);
}

void shard_argmax_bf16(
    const uint16_t* logits_shard, int shard_offset, int shard_rows, int M,
    float* out_vals, int32_t* out_ids, hipStream_t stream) {
    if (M <= 0 || shard_rows <= 0) return;
    hipLaunchKernelGGL(shard_argmax_bf16_kernel, dim3(M), dim3(256), 0, stream,
                       logits_shard, shard_offset, shard_rows, M, out_vals, out_ids);
}

}  // namespace laminar::gpu
