// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/deepseek_v41/dsv41_gpu_ops.hpp"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace laminar::dsv41::ops {

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Decode UE8M0 scale byte (exact: e==0 -> 2^-127 = 0x00400000 subnormal, e==255 -> 0/NaN safe)
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return __uint_as_float(0x00400000u);  // 2^-127
    if (e == 255) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Decode OCP FP8 E4M3FN byte to FP32 (bias=7, 0x7F/0xFF=NaN -> 0)
__device__ __forceinline__ float ocp_e4m3fn_to_f32(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t man = b & 0x7u;
    if (exp == 15u && man == 7u) return 0.0f;  // NaN
    float val = 0.0f;
    if (exp == 0u) {
        val = ldexpf(static_cast<float>(man), -9);
    } else {
        val = ldexpf(static_cast<float>(8u + man), static_cast<int>(exp) - 10);
    }
    return sign ? -val : val;
}

// Convert OCP E4M3FN byte directly to gfx942 E4M3FNUZ byte (values halved so scale *= 2.0f!)
// In E4M3FN: bias=7, exp 0..15. In E4M3FNUZ: bias=8, exp 0..15, 0x80 is NaN (-0 maps to +0).
// Because val_fnuz * (2 * s) == val_fn * s, the bit patterns are IDENTICAL for all non-zero/non-NaN values!
// Only exception: -0.0 (0x80) -> +0.0 (0x00), and OCP NaN (0x7F/0xFF) -> 0x00!
__device__ __forceinline__ uint8_t ocp_e4m3fn_to_fnuz_byte(uint8_t b) {
    if (b == 0x80u || (b & 0x7Fu) == 0x7Fu) return 0x00u;
    return b;
}

__device__ __forceinline__ uint8_t f32_to_fnuz_byte(float x) {
    float c = fminf(fmaxf(x, -240.0f), 240.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(c, 0.0f, 0u, false);
    return static_cast<uint8_t>(pk & 0xFFu);
}

__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
    const uint32_t c = nib & 7u;
    const uint32_t sign = (nib & 8u) << 28;
    const uint32_t e = 126u + (c >> 1);
    const uint32_t m = ((c & 1u) & static_cast<uint32_t>(c >= 3u)) << 22;
    return __uint_as_float((c == 0u) ? sign : (sign | (e << 23) | m));
}

__device__ __forceinline__ float round_fp4_e2m1_val(float s) {
    const float ax = fminf(fabsf(s), 6.0f);
    float q;
    if (ax < 2.0f) q = rintf(ax * 2.0f) * 0.5f;
    else if (ax < 4.0f) q = rintf(ax);
    else q = rintf(ax * 0.5f) * 2.0f;
    return copysignf(q, s);
}

__device__ __forceinline__ uint8_t encode_e2m1_nibble(float s) {
    const float ax = fminf(fabsf(s), 6.0f);
    uint8_t code;
    if (ax < 0.25f) code = 0;
    else if (ax < 0.75f) code = 1;
    else if (ax < 1.25f) code = 2;
    else if (ax < 1.75f) code = 3;
    else if (ax < 2.5f) code = 4;
    else if (ax < 3.5f) code = 5;
    else if (ax < 5.0f) code = 6;
    else code = 7;
    if (code == 0) return 0u;
    return (s < 0.0f) ? static_cast<uint8_t>(code | 8u) : code;
}

__device__ __forceinline__ int32_t ceil_ue8m0_exp(float x) {
    uint32_t u = __float_as_uint(x);
    return static_cast<int32_t>((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
}

// Round positive float to OCP E4M3FN and back to float32 (exact for compressed KV per-16 scales)
__device__ __forceinline__ float round_pos_e4m3fn(float x) {
    x = fminf(fmaxf(x, 1.0f / 512.0f), 448.0f);
    int e;
    float m = frexpf(x, &e);  // x = m * 2^e, m in [0.5, 1.0)
    int exp_unbiased = e - 1;
    if (exp_unbiased < -6) {
        // subnormal: multiples of 2^-9
        float q = rintf(x * 512.0f) * (1.0f / 512.0f);
        return fmaxf(q, 1.0f / 512.0f);
    }
    // normal: 3 mantissa bits (steps of 1/8)
    float scaled = ldexpf(x, 3 - exp_unbiased);  // in [8, 16)
    float q = rintf(scaled);
    return fminf(ldexpf(q, exp_unbiased - 3), 448.0f);
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    return v;
}

// ============================================================================
// 1. Weight Packers
// ============================================================================

// Layout: [N/16, K_pad/128, 2(k64), 4(kg), 16(n), 2(k32), 2(k8), 4(k4)] uint8
__global__ void pack_ocp_fp8_to_fnuz_b32_kernel(
    const uint8_t* __restrict__ w_ocp,
    const uint8_t* __restrict__ s_ue8m0,
    uint8_t* __restrict__ w_pack,
    float* __restrict__ s_pack,
    int N, int K, int K_pad) {
    const int n16 = blockIdx.x;
    const int k128 = blockIdx.y;
    const int tid = threadIdx.x;  // 0..255 (8 bytes per thread -> 2048 B tile)
    const int n_k128 = K_pad >> 7;
    const size_t tile_base = (static_cast<size_t>(n16) * n_k128 + k128) * 2048ULL;

    for (int i = tid; i < 2048; i += blockDim.x) {
        int rem = i;
        int k4 = rem & 3; rem >>= 2;
        int k8 = rem & 1; rem >>= 1;
        int k32 = rem & 1; rem >>= 1;
        int n_in = rem & 15; rem >>= 4;
        int kg = rem & 3; rem >>= 2;
        int k64 = rem & 1;
        int row = n16 * 16 + n_in;
        // Original K layout: [K_pad/128, 2(k64), 2(k32), 4(kg), 2(k8), 4(k4)]
        int col = k128 * 128 + k64 * 64 + k32 * 32 + kg * 8 + k8 * 4 + k4;
        uint8_t v = (row < N && col < K) ? ocp_e4m3fn_to_fnuz_byte(w_ocp[static_cast<size_t>(row) * K + col]) : 0u;
        w_pack[tile_base + i] = v;
    }

    // Scales: s_pack[N/32, K_pad/32] = 2.0f * ue8m0_to_f32(s_ue8m0[n32, k32])
    if ((n16 & 1) == 0 && tid < 4) {
        int n32 = n16 >> 1;
        int k32 = k128 * 4 + tid;
        int ks_in = K >> 5;
        int ks_pad = K_pad >> 5;
        float sc = (k32 < ks_in) ? (2.0f * ue8m0_to_f32(s_ue8m0[static_cast<size_t>(n32) * ks_in + k32])) : 0.0f;
        s_pack[static_cast<size_t>(n32) * ks_pad + k32] = sc;
    }
}


using U32x2 = uint32_t __attribute__((ext_vector_type(2)));
using BF16x8 = uint16_t __attribute__((ext_vector_type(8)));

__global__ void dequant_fnuz_b32_pack_to_bf16_kernel(
    const uint8_t* __restrict__ w_pack, const float* __restrict__ s_pack,
    uint16_t* __restrict__ out, int N, int K, int K_pad) {
    const int n16 = blockIdx.y, k128 = blockIdx.x;
    const int n = threadIdx.x >> 4, k8 = threadIdx.x & 15;
    const int row = n16 * 16 + n, col = k128 * 128 + k8 * 8;
    if (row >= N || col >= K) return;  // K%32 == 0, so the full 8-wide store fits.

    const size_t tile = static_cast<size_t>(n16) * (K_pad / 128) + k128;
    // Physical order inside a tile: k64, kg, n, k32, eight contiguous bytes.
    const int chunk = (((k8 >> 3) * 4 + (k8 & 3)) * 16 + n) * 2 + ((k8 >> 2) & 1);
    const U32x2 words = reinterpret_cast<const U32x2*>(w_pack + tile * 2048)[chunk];
    const float sc = s_pack[static_cast<size_t>(row / 32) * (K_pad / 32) + col / 32];
    // A packed +inf scale uniquely identifies UE8M0=254 (2^127 doubled).
    // Move the factor of two to the decoded value for this exponent.
    const bool overflow = __float_as_uint(sc) == 0x7f800000u;
    const float scale = overflow ? 0x1p127f : sc;
    BF16x8 result;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(words[i], false);
        auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(words[i], true);
        if (overflow) { lo += lo; hi += hi; }
        lo *= scale;
        hi *= scale;
        result[4*i] = f32_to_bf16(lo[0]);
        result[4*i+1] = f32_to_bf16(lo[1]);
        result[4*i+2] = f32_to_bf16(hi[0]);
        result[4*i+3] = f32_to_bf16(hi[1]);
    }
    *reinterpret_cast<BF16x8*>(out + static_cast<size_t>(row) * K + col) = result;
}


__global__ void pack_bf16_mfma_kernel(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int N, int K) {
    // [N/16, K/64, 2(k32), 4(kg), 16(n), 8(bf16)]
    const int n16 = blockIdx.x;
    const int k64 = blockIdx.y;
    const int tid = threadIdx.x;  // 0..255 (4 bf16 per thread -> 1024 bf16/tile)
    const int n_k64 = K >> 6;
    const size_t base = (static_cast<size_t>(n16) * n_k64 + k64) * 1024ULL;
    for (int i = tid; i < 1024; i += blockDim.x) {
        int rem = i;
        int k8 = rem & 7; rem >>= 3;
        int n_in = rem & 15; rem >>= 4;
        int kg = rem & 3; rem >>= 2;
        int k32 = rem & 1;
        int row = n16 * 16 + n_in;
        int col = k64 * 64 + k32 * 32 + kg * 8 + k8;
        dst[base + i] = src[static_cast<size_t>(row) * K + col];
    }
}

__global__ void pack_hc_fn_f32_to_bf16_kernel(
    const float* __restrict__ src, uint16_t* __restrict__ dst) {
    // src: [24, 20480] FP32 -> zero-pad rows 24..31 -> [20(split), 2(n16), 16(kb), 2(k32), 4(kg), 16(n), 8(bf16)]
    const int sp = blockIdx.x;    // 0..19
    const int n16 = blockIdx.y;   // 0..1
    const int kb = blockIdx.z;    // 0..15 (64 cols per kb, 1024 cols per split)
    const int tid = threadIdx.x;  // 0..255
    const size_t tile = (((static_cast<size_t>(sp) * 2 + n16) * 16 + kb) * 1024ULL);
    for (int i = tid; i < 1024; i += blockDim.x) {
        int rem = i;
        int k8 = rem & 7; rem >>= 3;
        int n_in = rem & 15; rem >>= 4;
        int kg = rem & 3; rem >>= 2;
        int k32 = rem & 1;
        int row = n16 * 16 + n_in;
        int col = sp * 1024 + kb * 64 + k32 * 32 + kg * 8 + k8;
        dst[tile + i] = (row < 24) ? f32_to_bf16(src[static_cast<size_t>(row) * 20480 + col]) : 0u;
    }
}

__global__ void pack_markov_w2_bf16_kernel(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int width) {
    // [n_tiles16, 8(k32), 4(kg), 16(n), 2(k16), 4(k4)] bf16 (4096 bf16 = 8192 B per 16-vocab tile)
    const int t16 = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(t16) * 4096ULL;
    for (int i = tid; i < 4096; i += blockDim.x) {
        int rem = i;
        int k4 = rem & 3; rem >>= 2;
        int k16 = rem & 1; rem >>= 1;
        int n_in = rem & 15; rem >>= 4;
        int kg = rem & 3; rem >>= 2;
        int k32 = rem & 7;
        int row = t16 * 16 + n_in;
        // Original K=256: [8(k32), 2(k16), 4(kg), 4(k4)]
        int col = k32 * 32 + k16 * 16 + kg * 4 + k4;
        dst[base + i] = (row < width) ? src[static_cast<size_t>(row) * 256 + col] : 0u;
    }
}

__global__ void pack_lm_head_w8a16_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ w_i8_pack,
    float* __restrict__ meta,
    int N) {
    // One WG per row r in [0..n_pad): computes per-row amax, scale, rho, and scatters packed int8!
    const int r = blockIdx.x;
    const int tid = threadIdx.x;  // 256 threads
    constexpr int H = 5120;
    const int n64 = r >> 6;
    const int n16_sub = (r >> 4) & 3;
    const int col16 = r & 15;

    if (r >= N) {
        if (tid == 0) {
            meta[static_cast<size_t>(r) * 2 + 0] = 0.0f;
            meta[static_cast<size_t>(r) * 2 + 1] = 0.0f;
        }
        for (int k = tid; k < H; k += blockDim.x) {
            int k64 = k >> 6;
            int sub16 = (k >> 4) & 3;
            int kg = (k >> 2) & 3;
            int k4 = k & 3;
            size_t off = ((((((static_cast<size_t>(n64) * 80 + k64) * 4 + n16_sub) * 4 + kg) * 16 + col16) * 4 + sub16) * 4 + k4);
            w_i8_pack[off] = 0u;
        }
        return;
    }

    const uint16_t* rowp = w_bf16 + static_cast<size_t>(r) * H;
    float lmax = 0.0f;
    float lnorm2 = 0.0f;
    for (int k = tid; k < H; k += blockDim.x) {
        float v = bf16_to_f32(rowp[k]);
        lmax = fmaxf(lmax, fabsf(v));
        lnorm2 += v * v;
    }
    __shared__ float sm_max[4], sm_n2[4], sm_e2[4];
    float wm = wave_max(lmax);
    float wn = wave_sum(lnorm2);
    if ((tid & 63) == 0) { sm_max[tid >> 6] = wm; sm_n2[tid >> 6] = wn; }
    __syncthreads();
    float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    float w_sc = fmaxf(amax, 1e-10f) / 127.0f;
    float inv_sc = 1.0f / w_sc;
    float w_norm = sqrtf(sm_n2[0] + sm_n2[1] + sm_n2[2] + sm_n2[3]);

    float lerr2 = 0.0f;
    for (int k = tid; k < H; k += blockDim.x) {
        float v = bf16_to_f32(rowp[k]);
        int qi = static_cast<int>(rintf(v * inv_sc));
        qi = max(-127, min(127, qi));
        float d = v - static_cast<float>(qi) * w_sc;
        lerr2 += d * d;
        int k64 = k >> 6;
        int sub16 = (k >> 4) & 3;
        int kg = (k >> 2) & 3;
        int k4 = k & 3;
        size_t off = ((((((static_cast<size_t>(n64) * 80 + k64) * 4 + n16_sub) * 4 + kg) * 16 + col16) * 4 + sub16) * 4 + k4);
        w_i8_pack[off] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    }
    float we = wave_sum(lerr2);
    if ((tid & 63) == 0) sm_e2[tid >> 6] = we;
    __syncthreads();
    if (tid == 0) {
        float err_norm = sqrtf(sm_e2[0] + sm_e2[1] + sm_e2[2] + sm_e2[3]);
        meta[static_cast<size_t>(r) * 2 + 0] = w_sc;
        meta[static_cast<size_t>(r) * 2 + 1] = err_norm * 1.004f + w_norm * 2e-5f;
    }
}

// ============================================================================
// 2. Core Prefill / mHC / KVLayout.V4 / FP4 / MoE / Engram / Vision Kernels
// ============================================================================

__global__ void rmsnorm_bf16_f32w_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ w, int w_is_f32,
    uint16_t* __restrict__ out, int M, int H, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const uint16_t* xr = x + static_cast<size_t>(m) * H;
    uint16_t* yr = out + static_cast<size_t>(m) * H;
    float s = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        s += v * v;
    }
    __shared__ float sm[4];
    float ws = wave_sum(s);
    if ((tid & 63) == 0) sm[tid >> 6] = ws;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(H) + eps);
    for (int i = tid; i < H; i += blockDim.x) {
        float wi = w_is_f32 ? static_cast<const float*>(w)[i] : bf16_to_f32(static_cast<const uint16_t*>(w)[i]);
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv * wi);
    }
}

__global__ void apply_rope_interleaved_bf16_kernel(
    uint16_t* __restrict__ x, int stride_elems, int n_heads, int head_dim, int rope_dim,
    const float* __restrict__ freqs_real, const int32_t* __restrict__ positions, int M, int inverse) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int pair = threadIdx.x;  // 0 .. rope_dim/2 - 1
    if (m >= M || h >= n_heads || pair >= (rope_dim >> 1)) return;
    const int pos = positions[m];
    const float c = freqs_real[static_cast<size_t>(pos) * rope_dim + pair * 2 + 0];
    const float s_raw = freqs_real[static_cast<size_t>(pos) * rope_dim + pair * 2 + 1];
    const float s = inverse ? -s_raw : s_raw;
    const int off = head_dim - rope_dim + pair * 2;
    uint16_t* p = x + static_cast<size_t>(m) * stride_elems + static_cast<size_t>(h) * head_dim + off;
    float x0 = bf16_to_f32(p[0]);
    float x1 = bf16_to_f32(p[1]);
    p[0] = f32_to_bf16(x0 * c - x1 * s);
    p[1] = f32_to_bf16(x0 * s + x1 * c);
}

// Write [M, 512] BF16 -> KVLayout.V4 (448 E4M3FNUZ + 64 BF16 + 7 UE8M0 + 1 pad)
__global__ void store_kv_v4_bf16_kernel(
    const uint16_t* __restrict__ kv_bf16, const int32_t* __restrict__ slots,
    uint8_t* __restrict__ kv_cache, int M, int page_size, int page_stride, int fake_quant_fp4) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int32_t slot = slots[m];
    if (slot < 0) return;
    const int tid = threadIdx.x;  // 0..255
    const int page = slot / page_size;
    const int off = slot % page_size;
    uint8_t* page_ptr = kv_cache + static_cast<size_t>(page) * page_stride;
    uint8_t* data_row = page_ptr + static_cast<size_t>(off) * 576ULL;
    uint8_t* scale_row = page_ptr + static_cast<size_t>(page_size) * 576ULL + static_cast<size_t>(off) * 8ULL;

    __shared__ float vals[512];
    const uint16_t* src = kv_bf16 + static_cast<size_t>(m) * 512ULL;
    vals[tid] = bf16_to_f32(src[tid]);
    vals[tid + 256] = bf16_to_f32(src[tid + 256]);
    __syncthreads();

    // Optional per-16 E4M3FN fake-quant FP4 for C1/C2 compressed KV
    if (fake_quant_fp4) {
        // 32 groups of 16 -> first 32 threads handle one group each? Faster: 256 threads, each group of 16 uses 8 threads
        int g = tid >> 3;        // 0..31
        int lane = tid & 7;      // 0..7 -> 2 elems each
        float a0 = vals[g * 16 + lane * 2 + 0];
        float a1 = vals[g * 16 + lane * 2 + 1];
        float lm = fmaxf(fabsf(a0), fabsf(a1));
        lm = fmaxf(lm, __shfl_xor(lm, 4, 64));
        lm = fmaxf(lm, __shfl_xor(lm, 2, 64));
        lm = fmaxf(lm, __shfl_xor(lm, 1, 64));
        float sc = round_pos_e4m3fn(fmaxf(lm, 6.0f / 512.0f) * (1.0f / 6.0f));
        float inv_sc = 1.0f / sc;
        vals[g * 16 + lane * 2 + 0] = round_fp4_e2m1_val(a0 * inv_sc) * sc;
        vals[g * 16 + lane * 2 + 1] = round_fp4_e2m1_val(a1 * inv_sc) * sc;
        __syncthreads();
    }

    // 7 NoPE tiles of 64 -> encode E4M3FNUZ + UE8M0
    // 7 tiles * 32 threads = 224 threads (tid 0..223)
    if (tid < 224) {
        int blk64 = tid >> 5;
        int l32 = tid & 31;
        float v0 = vals[blk64 * 64 + l32 * 2 + 0];
        float v1 = vals[blk64 * 64 + l32 * 2 + 1];
        float lm = fmaxf(fabsf(v0), fabsf(v1));
        lm = fmaxf(lm, __shfl_xor(lm, 16, 64));
        lm = fmaxf(lm, __shfl_xor(lm, 8, 64));
        lm = fmaxf(lm, __shfl_xor(lm, 4, 64));
        lm = fmaxf(lm, __shfl_xor(lm, 2, 64));
        lm = fmaxf(lm, __shfl_xor(lm, 1, 64));
        float sc_raw = fmaxf(lm, 1e-4f) * (1.0f / 224.0f);
        int32_t exp = max(1, min(254, ceil_ue8m0_exp(sc_raw)));
        float inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
        float c0 = fminf(fmaxf(v0 * inv_sc, -224.0f), 224.0f);
        float c1 = fminf(fmaxf(v1 * inv_sc, -224.0f), 224.0f);
        uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, 0u, false);
        data_row[blk64 * 64 + l32 * 2 + 0] = static_cast<uint8_t>(pk & 0xFFu);
        data_row[blk64 * 64 + l32 * 2 + 1] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
        if (l32 == 0) scale_row[blk64] = static_cast<uint8_t>(exp);
    } else if (tid < 256) {
        // Last 32 threads write 64 RoPE BF16 dims (2 each) + pad byte
        int r32 = tid - 224;
        uint16_t* rope_dst = reinterpret_cast<uint16_t*>(data_row + 448);
        rope_dst[r32 * 2 + 0] = f32_to_bf16(vals[448 + r32 * 2 + 0]);
        rope_dst[r32 * 2 + 1] = f32_to_bf16(vals[448 + r32 * 2 + 1]);
        if (r32 == 0) scale_row[7] = 0u;
    }
}

// Write [M, 128] BF16 -> paged FP4 index_k_cache (64B E2M1 + 4B UE8M0, 2-stage matching dsv41_compress_index.hip)
__global__ void store_index_k_fp4_bf16_kernel(
    const uint16_t* __restrict__ k_bf16, const int32_t* __restrict__ slots,
    uint8_t* __restrict__ idx_cache, int M, int idx_page_size, int idx_page_stride) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int32_t slot = slots[m];
    if (slot <= 0) return;  // slot 0 is sentinel
    const int tid = threadIdx.x;  // 64 threads -> 2 dims/thread across 128 dims (4 groups of 32 = 16 threads/group)
    const int g = tid >> 4;       // 0..3
    const int l16 = tid & 15;     // 0..15 -> pair (2*l16, 2*l16+1)
    const uint16_t* src = k_bf16 + static_cast<size_t>(m) * 128ULL + g * 32;
    float v0 = bf16_to_f32(src[l16 * 2 + 0]);
    float v1 = bf16_to_f32(src[l16 * 2 + 1]);

    // Stage 1: fake_quant_fp4 (per-32 UE8M0 floor 6*2^-126 -> BF16)
    float lm = fmaxf(fabsf(v0), fabsf(v1));
    lm = fmaxf(lm, __shfl_xor(lm, 8, 64));
    lm = fmaxf(lm, __shfl_xor(lm, 4, 64));
    lm = fmaxf(lm, __shfl_xor(lm, 2, 64));
    lm = fmaxf(lm, __shfl_xor(lm, 1, 64));
    int32_t e1 = ceil_ue8m0_exp(fmaxf(lm, 6.0f * ldexpf(1.0f, -126)) * (1.0f / 6.0f));
    float s1 = __uint_as_float(static_cast<uint32_t>(max(1, min(254, e1))) << 23);
    float inv1 = 1.0f / s1;
    v0 = bf16_to_f32(f32_to_bf16(round_fp4_e2m1_val(v0 * inv1) * s1));
    v1 = bf16_to_f32(f32_to_bf16(round_fp4_e2m1_val(v1 * inv1) * s1));

    // Stage 2: pack to 64B E2M1 + 4B UE8M0 (floor 1e-4, clamped [1, 254])
    lm = fmaxf(fabsf(v0), fabsf(v1));
    lm = fmaxf(lm, __shfl_xor(lm, 8, 64));
    lm = fmaxf(lm, __shfl_xor(lm, 4, 64));
    lm = fmaxf(lm, __shfl_xor(lm, 2, 64));
    lm = fmaxf(lm, __shfl_xor(lm, 1, 64));
    int32_t e2 = max(1, min(254, ceil_ue8m0_exp(fmaxf(lm, 1e-4f) * (1.0f / 6.0f))));
    float inv2 = __uint_as_float(static_cast<uint32_t>(254 - e2) << 23);
    uint8_t lo = encode_e2m1_nibble(v0 * inv2);
    uint8_t hi = encode_e2m1_nibble(v1 * inv2);

    const int page = slot / idx_page_size;
    const int off = slot % idx_page_size;
    uint8_t* page_ptr = idx_cache + static_cast<size_t>(page) * idx_page_stride;
    page_ptr[static_cast<size_t>(off) * 64ULL + g * 16 + l16] = static_cast<uint8_t>(lo | (hi << 4));
    if (l16 == 0) {
        page_ptr[static_cast<size_t>(idx_page_size) * 64ULL + static_cast<size_t>(off) * 4ULL + g] = static_cast<uint8_t>(e2);
    }
}

__global__ void mhc_scale_mixes_by_rsqrt_kernel(
    const uint16_t* __restrict__ x_hc, float* __restrict__ mixes_raw, int M, int hc_dim, float norm_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_hc + static_cast<size_t>(m) * hc_dim;
    float s = 0.0f;
    const int n8 = hc_dim >> 3;
    const BF16x8* xr8 = reinterpret_cast<const BF16x8*>(xr);
    for (int i = tid; i < n8; i += blockDim.x) {
        const BF16x8 v = xr8[i];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float f = bf16_to_f32(v[k]);
            s = fmaf(f, f, s);
        }
    }
    __shared__ float sm[4];
    float ws = wave_sum(s);
    if ((tid & 63) == 0) sm[tid >> 6] = ws;
    __syncthreads();
    float rsq = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(hc_dim) + norm_eps);
    if (tid < 24) {
        mixes_raw[static_cast<size_t>(m) * 24 + tid] *= rsq;
    }
}

__global__ void mhc_scale_mixes_bf16_to_f32_rsqrt_kernel(
    const uint16_t* __restrict__ x_hc, const uint16_t* __restrict__ mixes_bf16,
    float* __restrict__ mixes_f32, int M, int hc_dim, float norm_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n8 = hc_dim >> 3;
    const BF16x8* xr8 = reinterpret_cast<const BF16x8*>(x_hc + static_cast<size_t>(m) * hc_dim);
    float s = 0.0f;
    for (int i = tid; i < n8; i += blockDim.x) {
        const BF16x8 v = xr8[i];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float f = bf16_to_f32(v[k]);
            s = fmaf(f, f, s);
        }
    }
    __shared__ float sm[4];
    float ws = wave_sum(s);
    if ((tid & 63) == 0) sm[tid >> 6] = ws;
    __syncthreads();
    float rsq = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(hc_dim) + norm_eps);
    if (tid < 24) {
        mixes_f32[static_cast<size_t>(m) * 24 + tid] = bf16_to_f32(mixes_bf16[static_cast<size_t>(m) * 24 + tid]) * rsq;
    }
}

__global__ void mhc_mix_sinkhorn_f32_kernel(
    const float* __restrict__ mixes, const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    int M, int sinkhorn_iters, float hc_eps) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const float* mx = mixes + static_cast<size_t>(m) * 24;
    const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];
    for (int j = 0; j < 4; ++j) {
        float vp = mx[j] * s0 + hc_base[j];
        pre_out[static_cast<size_t>(m) * 4 + j] = (1.0f / (1.0f + expf(-vp))) + hc_eps;
        float vo = mx[4 + j] * s1 + hc_base[4 + j];
        post_out[static_cast<size_t>(m) * 4 + j] = 2.0f / (1.0f + expf(-vo));
    }
    float c[4][4];
    for (int i = 0; i < 4; ++i) {
        float rmax = -1e30f;
        for (int j = 0; j < 4; ++j) {
            c[i][j] = mx[8 + i * 4 + j] * s2 + hc_base[8 + i * 4 + j];
            rmax = fmaxf(rmax, c[i][j]);
        }
        float rsum = 0.0f;
        for (int j = 0; j < 4; ++j) { c[i][j] = expf(c[i][j] - rmax); rsum += c[i][j]; }
        for (int j = 0; j < 4; ++j) c[i][j] = c[i][j] / rsum + hc_eps;
    }
    // Col norm (iter 0)
    for (int j = 0; j < 4; ++j) {
        float cs = c[0][j] + c[1][j] + c[2][j] + c[3][j] + hc_eps;
        for (int i = 0; i < 4; ++i) c[i][j] /= cs;
    }
    for (int it = 1; it < sinkhorn_iters; ++it) {
        for (int i = 0; i < 4; ++i) {
            float rs = c[i][0] + c[i][1] + c[i][2] + c[i][3] + hc_eps;
            for (int j = 0; j < 4; ++j) c[i][j] /= rs;
        }
        for (int j = 0; j < 4; ++j) {
            float cs = c[0][j] + c[1][j] + c[2][j] + c[3][j] + hc_eps;
            for (int i = 0; i < 4; ++i) c[i][j] /= cs;
        }
    }
    float* dst = comb_out + static_cast<size_t>(m) * 16;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) dst[i * 4 + j] = c[i][j];
}

// Fused rsqrt(x_hc[m, hc_dim]) * mixes_raw[m, 24] + Sinkhorn(iters) in ONE launch (256T/row, zero global mixes write!).
__global__ void mhc_rsqrt_sinkhorn_f32_kernel(
    const uint16_t* __restrict__ x_hc, const float* __restrict__ mixes_raw,
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    int M, int hc_dim, int sinkhorn_iters, float norm_eps, float hc_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n8 = hc_dim >> 3;
    const BF16x8* xr8 = reinterpret_cast<const BF16x8*>(x_hc + static_cast<size_t>(m) * hc_dim);
    float s = 0.0f;
    for (int i = tid; i < n8; i += blockDim.x) {
        const BF16x8 v = xr8[i];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float f = bf16_to_f32(v[k]);
            s = fmaf(f, f, s);
        }
    }
    __shared__ float sm[4];
    float ws = wave_sum(s);
    if ((tid & 63) == 0) sm[tid >> 6] = ws;
    __syncthreads();
    if (tid == 0) {
        const float rsq = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(hc_dim) + norm_eps);
        const float* mx = mixes_raw + static_cast<size_t>(m) * 24;
        const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];
        for (int j = 0; j < 4; ++j) {
            float vp = (mx[j] * rsq) * s0 + hc_base[j];
            pre_out[static_cast<size_t>(m) * 4 + j] = (1.0f / (1.0f + expf(-vp))) + hc_eps;
            float vo = (mx[4 + j] * rsq) * s1 + hc_base[4 + j];
            post_out[static_cast<size_t>(m) * 4 + j] = 2.0f / (1.0f + expf(-vo));
        }
        float c[4][4];
        for (int i = 0; i < 4; ++i) {
            float rmax = -1e30f;
            for (int j = 0; j < 4; ++j) {
                c[i][j] = (mx[8 + i * 4 + j] * rsq) * s2 + hc_base[8 + i * 4 + j];
                rmax = fmaxf(rmax, c[i][j]);
            }
            float rsum = 0.0f;
            for (int j = 0; j < 4; ++j) { c[i][j] = expf(c[i][j] - rmax); rsum += c[i][j]; }
            for (int j = 0; j < 4; ++j) c[i][j] = c[i][j] / rsum + hc_eps;
        }
        for (int j = 0; j < 4; ++j) {
            float cs = c[0][j] + c[1][j] + c[2][j] + c[3][j] + hc_eps;
            for (int i = 0; i < 4; ++i) c[i][j] /= cs;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int i = 0; i < 4; ++i) {
                float rs = c[i][0] + c[i][1] + c[i][2] + c[i][3] + hc_eps;
                for (int j = 0; j < 4; ++j) c[i][j] /= rs;
            }
            for (int j = 0; j < 4; ++j) {
                float cs = c[0][j] + c[1][j] + c[2][j] + c[3][j] + hc_eps;
                for (int i = 0; i < 4; ++i) c[i][j] /= cs;
            }
        }
        float* dst = comb_out + static_cast<size_t>(m) * 16;
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) dst[i * 4 + j] = c[i][j];
    }
}

__global__ void mhc_pre_norm_bf16_kernel(
    const uint16_t* __restrict__ x_hc, const float* __restrict__ pre, const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ out, int M, int H, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n8 = H >> 3;
    const float p0 = pre ? pre[static_cast<size_t>(m) * 4 + 0] : 1.0f;
    const float p1 = pre ? pre[static_cast<size_t>(m) * 4 + 1] : 0.0f;
    const float p2 = pre ? pre[static_cast<size_t>(m) * 4 + 2] : 0.0f;
    const float p3 = pre ? pre[static_cast<size_t>(m) * 4 + 3] : 0.0f;
    const BF16x8* b0 = reinterpret_cast<const BF16x8*>(x_hc + static_cast<size_t>(m) * 4 * H);
    const BF16x8* b1 = b0 + n8, *b2 = b1 + n8, *b3 = b2 + n8;
    BF16x8* yr = reinterpret_cast<BF16x8*>(out + static_cast<size_t>(m) * H);
    if (!norm_w) {
        for (int i = tid; i < n8; i += blockDim.x) {
            const BF16x8 v0 = b0[i], v1 = b1[i], v2 = b2[i], v3 = b3[i];
            BF16x8 y;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                y[k] = f32_to_bf16(p0 * bf16_to_f32(v0[k]) + p1 * bf16_to_f32(v1[k]) +
                                   p2 * bf16_to_f32(v2[k]) + p3 * bf16_to_f32(v3[k]));
            }
            yr[i] = y;
        }
        return;
    }
    float s = 0.0f;
    for (int i = tid; i < n8; i += blockDim.x) {
        const BF16x8 v0 = b0[i], v1 = b1[i], v2 = b2[i], v3 = b3[i];
        BF16x8 comb;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint16_t b = f32_to_bf16(p0 * bf16_to_f32(v0[k]) + p1 * bf16_to_f32(v1[k]) +
                                     p2 * bf16_to_f32(v2[k]) + p3 * bf16_to_f32(v3[k]));
            comb[k] = b;
            float f = bf16_to_f32(b);
            s = fmaf(f, f, s);
        }
        yr[i] = comb;
    }
    __shared__ float sm[4];
    float ws = wave_sum(s);
    if ((tid & 63) == 0) sm[tid >> 6] = ws;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(H) + eps);
    const BF16x8* nw = reinterpret_cast<const BF16x8*>(norm_w);
    for (int i = tid; i < n8; i += blockDim.x) {
        const BF16x8 comb = yr[i];
        const BF16x8 w = nw[i];
        BF16x8 y;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            y[k] = f32_to_bf16(bf16_to_f32(comb[k]) * inv * bf16_to_f32(w[k]));
        }
        yr[i] = y;
    }
}

__global__ void mhc_post_bf16_kernel(
    const uint16_t* __restrict__ sub, const uint16_t* __restrict__ res_in,
    const float* __restrict__ post, const float* __restrict__ comb,
    uint16_t* __restrict__ res_out, int M, int H) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n8 = H >> 3;
    const BF16x8* sr = reinterpret_cast<const BF16x8*>(sub + static_cast<size_t>(m) * H);
    const BF16x8* r0 = reinterpret_cast<const BF16x8*>(res_in + static_cast<size_t>(m) * 4 * H);
    const BF16x8* r1 = r0 + n8, *r2 = r1 + n8, *r3 = r2 + n8;
    BF16x8* o0 = reinterpret_cast<BF16x8*>(res_out + static_cast<size_t>(m) * 4 * H);
    const float* po = post + static_cast<size_t>(m) * 4;
    const float* cm = comb + static_cast<size_t>(m) * 16;
    const float p0 = po[0], p1 = po[1], p2 = po[2], p3 = po[3];
    const float c00 = cm[0], c01 = cm[1], c02 = cm[2], c03 = cm[3];
    const float c10 = cm[4], c11 = cm[5], c12 = cm[6], c13 = cm[7];
    const float c20 = cm[8], c21 = cm[9], c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];
    for (int i = tid; i < n8; i += blockDim.x) {
        const BF16x8 sv = sr[i];
        const BF16x8 v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
        BF16x8 y0, y1, y2, y3;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float s = bf16_to_f32(sv[k]);
            const float rv0 = bf16_to_f32(v0[k]), rv1 = bf16_to_f32(v1[k]);
            const float rv2 = bf16_to_f32(v2[k]), rv3 = bf16_to_f32(v3[k]);
            y0[k] = f32_to_bf16(p0 * s + c00 * rv0 + c10 * rv1 + c20 * rv2 + c30 * rv3);
            y1[k] = f32_to_bf16(p1 * s + c01 * rv0 + c11 * rv1 + c21 * rv2 + c31 * rv3);
            y2[k] = f32_to_bf16(p2 * s + c02 * rv0 + c12 * rv1 + c22 * rv2 + c32 * rv3);
            y3[k] = f32_to_bf16(p3 * s + c03 * rv0 + c13 * rv1 + c23 * rv2 + c33 * rv3);
        }
        o0[i] = y0;
        o0[n8 + i] = y1;
        o0[2 * n8 + i] = y2;
        o0[3 * n8 + i] = y3;
    }
}

__global__ void mhc_stream_mean_bf16_kernel(const uint16_t* __restrict__ x_hc, uint16_t* __restrict__ out, int M, int H) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* b = x_hc + static_cast<size_t>(m) * 4 * H;
    uint16_t* y = out + static_cast<size_t>(m) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = 0.25f * (bf16_to_f32(b[i]) + bf16_to_f32(b[H + i]) + bf16_to_f32(b[2 * H + i]) + bf16_to_f32(b[3 * H + i]));
        y[i] = f32_to_bf16(v);
    }
}

__global__ void expand_hc4_bf16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out_hc, int M, int H) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* s = in + static_cast<size_t>(m) * H;
    uint16_t* d = out_hc + static_cast<size_t>(m) * 4 * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        uint16_t v = s[i];
        d[i] = v; d[H + i] = v; d[2 * H + i] = v; d[3 * H + i] = v;
    }
}

__global__ void dsv41_router_topk_vl_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias_text, const float* __restrict__ bias_vl,
    const int32_t* __restrict__ input_ids, int32_t image_token_id,
    int32_t* __restrict__ out_ids, float* __restrict__ out_tw,
    float route_scale, int M, int E, int topk) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;  // 64 threads (1 wave)
    const float* row = logits + static_cast<size_t>(m) * E;
    const bool is_vl = (bias_vl != nullptr && input_ids != nullptr && input_ids[m] == image_token_id);
    const float* bias = is_vl ? bias_vl : bias_text;

    __shared__ float s_g[384];
    __shared__ float s_score[384];
    for (int e = tid; e < E; e += 64) {
        float l = row[e];
        float sp = (l > 20.0f) ? l : ((l < -30.0f) ? 0.0f : log1pf(expf(l)));
        float g = sqrtf(fmaxf(sp, 0.0f));
        s_g[e] = g;
        float sc = g + bias[e];
        s_score[e] = isnan(sc) ? -1e30f : sc;
    }
    __syncthreads();

    __shared__ int32_t chosen[8];
    __shared__ float chosen_g[8];
    for (int k = 0; k < topk; ++k) {
        float bv = -1e30f;
        int bi = E;
        for (int e = tid; e < E; e += 64) {
            float v = s_score[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        for (int o = 32; o > 0; o >>= 1) {
            float ov = __shfl_xor(bv, o, 64);
            int oi = __shfl_xor(bi, o, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (tid == 0) {
            chosen[k] = bi;
            chosen_g[k] = (bi < E) ? s_g[bi] : 0.0f;
            if (bi < E) s_score[bi] = -1e30f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum_g = 0.0f;
        for (int k = 0; k < topk; ++k) sum_g += chosen_g[k];
        float denom = sum_g + 1e-20f;
        for (int k = 0; k < topk; ++k) {
            out_ids[static_cast<size_t>(m) * topk + k] = chosen[k];
            out_tw[static_cast<size_t>(m) * topk + k] = (topk > 1 ? (chosen_g[k] / denom) : chosen_g[k]) * route_scale;
        }
    }
}

__global__ void dequant_mxfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4, const uint8_t* __restrict__ s_ue8m0,
    uint16_t* __restrict__ out, int N, int K) {
    const int row = blockIdx.y;
    const int k_blk = blockIdx.x;  // 32 elements per k_blk
    const int l16 = threadIdx.x;   // 0..15 (1 byte = 2 nibbles)
    if (row >= N || k_blk * 32 >= K) return;
    float sc = ue8m0_to_f32(s_ue8m0[static_cast<size_t>(row) * (K >> 5) + k_blk]);
    uint8_t b = w_fp4[static_cast<size_t>(row) * (K >> 1) + k_blk * 16 + l16];
    uint16_t* dst = out + static_cast<size_t>(row) * K + k_blk * 32 + l16 * 2;
    dst[0] = f32_to_bf16(e2m1_to_f32(b & 0xFu) * sc);
    dst[1] = f32_to_bf16(e2m1_to_f32(b >> 4) * sc);
}

constexpr int kExpertH = 5120, kExpertI = 576;  // TP4 preshuffle geometry

// Four E2M1 magnitudes -> FNUZ bytes using one byte permute. The preshuffler
// has already canonicalized -0, so the sign can be copied unconditionally.
__device__ __forceinline__ uint32_t mxfp4_nibbles_to_fnuz(uint32_t nibbles) {
    const uint32_t mag = __builtin_amdgcn_perm(0x54504c48u, 0x44403800u, nibbles & 0x07070707u);
    return mag | ((nibbles & 0x08080808u) << 4);
}

// One lane carries eight consecutive columns of each of Blocks K32 groups.
// The even/odd bytes decode in parallel; interleave them back into BF16.
template<int Blocks>
__device__ __forceinline__ void dequant_expert_lane(
    const uint8_t* weights, uint32_t scales, uint16_t* dst) {
    using Words = uint32_t __attribute__((ext_vector_type(Blocks)));
    const Words words = *reinterpret_cast<const Words*>(weights);
#pragma unroll
    for (int kb = 0; kb < Blocks; ++kb) {
        const float sc = ue8m0_to_f32(static_cast<uint8_t>(scales >> (kb * 8)));
        const uint32_t ev = mxfp4_nibbles_to_fnuz(words[kb]);
        const uint32_t od = mxfp4_nibbles_to_fnuz(words[kb] >> 4);
        const auto e01 = __builtin_amdgcn_cvt_pk_f32_fp8(ev, false) * sc;
        const auto e23 = __builtin_amdgcn_cvt_pk_f32_fp8(ev, true) * sc;
        const auto o01 = __builtin_amdgcn_cvt_pk_f32_fp8(od, false) * sc;
        const auto o23 = __builtin_amdgcn_cvt_pk_f32_fp8(od, true) * sc;
        // E2M1 times a UE8M0 power of two is exact in BF16, including
        // subnormals (minimum nonzero magnitude 2^-128) and overflow to inf.
        using Pairs = uint32_t __attribute__((ext_vector_type(4)));
        const Pairs pairs = {
            __builtin_amdgcn_perm(__float_as_uint(o01[0]), __float_as_uint(e01[0]), 0x07060302u),
            __builtin_amdgcn_perm(__float_as_uint(o01[1]), __float_as_uint(e01[1]), 0x07060302u),
            __builtin_amdgcn_perm(__float_as_uint(o23[0]), __float_as_uint(e23[0]), 0x07060302u),
            __builtin_amdgcn_perm(__float_as_uint(o23[1]), __float_as_uint(e23[1]), 0x07060302u)};
        *reinterpret_cast<Pairs*>(dst + kb * 32) = pairs;
    }
}

__global__ void dequant_preshuffled_w13_to_bf16_kernel(
    const uint8_t* __restrict__ w13, uint16_t* __restrict__ out) {
    const int k128 = blockIdx.x, n16 = blockIdx.y;
    const int half = threadIdx.x >> 6, n = (threadIdx.x >> 2) & 15, kg = threadIdx.x & 3;
    const int lane = kg * 16 + n, row = half * kExpertI + n16 * 16 + n;
    const uint8_t* tile = w13 + (n16 * (kExpertH / 128) + k128) * 2176;
    const uint32_t scales = reinterpret_cast<const uint32_t*>(tile)[half * 16 + n];
    dequant_expert_lane<4>(tile + 128 + half * 1024 + lane * 16, scales,
                           out + row * kExpertH + k128 * 128 + kg * 8);
}

__global__ void dequant_preshuffled_w2_to_bf16_kernel(
    const uint8_t* __restrict__ w2, uint16_t* __restrict__ out) {
    const int k128 = blockIdx.x, n32 = blockIdx.y;
    const int half = threadIdx.x >> 6, n = (threadIdx.x >> 2) & 15, kg = threadIdx.x & 3;
    const int lane = kg * 16 + n, row = n32 * 32 + half * 16 + n;
    const uint8_t* tile = w2 + n32 * 9856;
    uint16_t* dst = out + row * kExpertI + k128 * 128 + kg * 8;
    if (k128 < 4) {
        const uint32_t scales = reinterpret_cast<const uint32_t*>(tile + 9216 + half * 256)[n * 4 + k128];
        dequant_expert_lane<4>(tile + k128 * 2048 + half * 1024 + lane * 16, scales, dst);
    } else {
        // Last 64 columns: two words per half, paired within each 16-byte lane.
        const uint32_t scales = reinterpret_cast<const uint32_t*>(tile + 9728)[n * 2 + half];
        dequant_expert_lane<2>(tile + 8192 + lane * 16 + half * 8, scales, dst);
    }
}

__global__ void clamped_swiglu_bf16_kernel(
    const uint16_t* __restrict__ gate_up, const uint16_t* __restrict__ up_opt,
    const float* __restrict__ tw_opt, uint16_t* __restrict__ out, int M, int I, float limit) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float w = tw_opt ? tw_opt[m] : 1.0f;
    const uint16_t* gp = up_opt ? (gate_up + static_cast<size_t>(m) * I) : (gate_up + static_cast<size_t>(m) * 2 * I);
    const uint16_t* up = up_opt ? (up_opt + static_cast<size_t>(m) * I) : (gate_up + static_cast<size_t>(m) * 2 * I + I);
    uint16_t* yp = out + static_cast<size_t>(m) * I;
    for (int i = threadIdx.x; i < I; i += blockDim.x) {
        float g = bf16_to_f32(gp[i]);
        float u = bf16_to_f32(up[i]);
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        float y = (g / (1.0f + expf(-g))) * u * w;
        yp[i] = f32_to_bf16(y);
    }
}

__global__ void scatter_add_bf16_to_f32_kernel(
    const uint16_t* __restrict__ src, const int32_t* __restrict__ tok_idx,
    float* __restrict__ dst_f32, int rows, int H) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int t = tok_idx[r];
    const uint16_t* sp = src + static_cast<size_t>(r) * H;
    float* dp = dst_f32 + static_cast<size_t>(t) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        atomicAdd(dp + i, bf16_to_f32(sp[i]));
    }
}

__global__ void add_f32_bf16_to_bf16_kernel(
    const float* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(a[i] + bf16_to_f32(b[i]));
}

// ============================================================================
// 3. Vision ViT, Aligner, Engram Prefill & Utility Kernels
// ============================================================================

__global__ void vision_apply_2d_rope_bf16_kernel(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    int N, int n_heads, int head_dim) {
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;  // 0 .. head_dim/2 - 1 (32 for head_dim=64)
    const int half = head_dim >> 1;
    if (n >= N || h >= n_heads || d >= half) return;
    const float c = cos_tbl[static_cast<size_t>(n) * half + d];
    const float s = sin_tbl[static_cast<size_t>(n) * half + d];
    auto rot = [&](uint16_t* buf) {
        uint16_t* p = buf + (static_cast<size_t>(n) * n_heads + h) * head_dim;
        float x1 = bf16_to_f32(p[d]);
        float x2 = bf16_to_f32(p[d + half]);
        p[d] = f32_to_bf16(x1 * c - x2 * s);
        p[d + half] = f32_to_bf16(x2 * c + x1 * s);
    };
    rot(q);
    rot(k);
}

__global__ void vision_bidirectional_attn_bf16_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
    int N, int n_heads, int head_dim) {
    // 1 wave (64 threads) per (query_pos n, head h); head_dim == 64 -> 1 dim/lane!
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (n >= N || h >= n_heads || d >= head_dim) return;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float qv = bf16_to_f32(q[(static_cast<size_t>(n) * n_heads + h) * head_dim + d]) * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int j = 0; j < N; ++j) {
        const size_t base = (static_cast<size_t>(j) * n_heads + h) * head_dim;
        float dot = wave_sum(qv * bf16_to_f32(k[base + d]));
        float m_new = fmaxf(m_max, dot);
        float alpha = expf(m_max - m_new);
        float p = expf(dot - m_new);
        acc = acc * alpha + p * bf16_to_f32(v[base + d]);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }
    out[(static_cast<size_t>(n) * n_heads + h) * head_dim + d] = f32_to_bf16(acc / fmaxf(l_sum, 1e-20f));
}

__global__ void vision_unfold_3x3_bf16_kernel(
    const uint16_t* __restrict__ in_nhwc, uint16_t* __restrict__ out_unfold,
    int n_vit_h, int n_vit_w, int dim, int ds) {
    // PyTorch: x.view(n_h, n_w, C).permute(2,0,1) -> pad right/bottom -> unfold(ds, stride=ds) -> [n_llm_h*n_llm_w, C*ds*ds]
    // Unfold channel order: c * (ds*ds) + ry * ds + rx
    const int lh = (n_vit_h + ds - 1) / ds;
    const int lw = (n_vit_w + ds - 1) / ds;
    const int tok = blockIdx.x;
    if (tok >= lh * lw) return;
    const int by = tok / lw;
    const int bx = tok % lw;
    const int ds2 = ds * ds;
    const int out_dim = dim * ds2;
    uint16_t* dst = out_unfold + static_cast<size_t>(tok) * out_dim;
    for (int idx = threadIdx.x; idx < out_dim; idx += blockDim.x) {
        int c = idx / ds2;
        int rem = idx % ds2;
        int ry = rem / ds;
        int rx = rem % ds;
        int y = by * ds + ry;
        int x = bx * ds + rx;
        dst[idx] = (y < n_vit_h && x < n_vit_w)
                       ? in_nhwc[(static_cast<size_t>(y) * n_vit_w + x) * dim + c]
                       : 0u;
    }
}

__global__ void gelu_bias_bf16_kernel(uint16_t* __restrict__ x, const uint16_t* __restrict__ bias, int M, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int d = idx % D;
    float v = bf16_to_f32(x[idx]) + (bias ? bf16_to_f32(bias[d]) : 0.0f);
    // Exact PyTorch F.gelu (erf)
    float y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = f32_to_bf16(y);
}

__global__ void add_bias_bf16_kernel(uint16_t* __restrict__ x, const uint16_t* __restrict__ bias, int M, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int d = idx % D;
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(bias[d]));
}

__global__ void vision_swiglu_bf16_kernel(const uint16_t* __restrict__ gu, uint16_t* __restrict__ out, int M, int I) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* g = gu + static_cast<size_t>(m) * 2 * I;
    const uint16_t* u = g + I;
    uint16_t* y = out + static_cast<size_t>(m) * I;
    for (int i = threadIdx.x; i < I; i += blockDim.x) {
        float gv = bf16_to_f32(g[i]);
        float uv = bf16_to_f32(u[i]);
        y[i] = f32_to_bf16((gv / (1.0f + expf(-gv))) * uv);
    }
}

__global__ void scatter_vision_span_bf16_kernel(
    uint16_t* __restrict__ h_tokens, int span_start, const int8_t* __restrict__ types,
    const int32_t* __restrict__ img_row_idx, int span_len,
    const uint16_t* __restrict__ img_start_w, const uint16_t* __restrict__ img_end_w,
    const uint16_t* __restrict__ img_nl_w, const uint16_t* __restrict__ aligned_img, int H) {
    const int k = blockIdx.x;
    if (k >= span_len) return;
    const int8_t tp = types[k];
    const uint16_t* src = nullptr;
    if (tp == 0) src = img_start_w;
    else if (tp == 1) src = aligned_img + static_cast<size_t>(img_row_idx[k]) * H;
    else if (tp == 2) src = img_nl_w;
    else if (tp == 3) src = img_end_w;
    if (!src) return;
    uint16_t* dst = h_tokens + static_cast<size_t>(span_start + k) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

__global__ void engram_gate_bf16_kernel(
    const uint16_t* __restrict__ x_hc, const uint16_t* __restrict__ kv,
    const uint16_t* __restrict__ q_w, const uint16_t* __restrict__ k_w,
    const int32_t* __restrict__ input_ids, int32_t image_token_id,
    uint16_t* __restrict__ out_hc, int M, int H, float eps) {
    const int m = blockIdx.x;
    const int c = blockIdx.y;  // 0..3
    if (m >= M || c >= 4) return;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_hc + (static_cast<size_t>(m) * 4 + c) * H;
    uint16_t* yr = out_hc + (static_cast<size_t>(m) * 4 + c) * H;
    if (input_ids && input_ids[m] == image_token_id) {
        for (int i = tid; i < H; i += blockDim.x) yr[i] = xr[i];
        return;
    }
    const uint16_t* kr = kv + (static_cast<size_t>(m) * 5 + c) * H;
    const uint16_t* vr = kv + (static_cast<size_t>(m) * 5 + 4) * H;
    const uint16_t* qwr = q_w + static_cast<size_t>(c) * H;
    const uint16_t* kwr = k_w + static_cast<size_t>(c) * H;

    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float hv = bf16_to_f32(xr[i]);
        float kvv = bf16_to_f32(kr[i]);
        float w = bf16_to_f32(qwr[i]) * bf16_to_f32(kwr[i]);
        sh += hv * hv;
        sk += kvv * kvv;
        sd += hv * w * kvv;
    }
    __shared__ float smh[4], smk[4], smd[4];
    float wh = wave_sum(sh), wk = wave_sum(sk), wd = wave_sum(sd);
    if ((tid & 63) == 0) { smh[tid >> 6] = wh; smk[tid >> 6] = wk; smd[tid >> 6] = wd; }
    __syncthreads();
    float rh = rsqrtf((smh[0] + smh[1] + smh[2] + smh[3]) / static_cast<float>(H) + eps);
    float rk = rsqrtf((smk[0] + smk[1] + smk[2] + smk[3]) / static_cast<float>(H) + eps);
    float dot = (smd[0] + smd[1] + smd[2] + smd[3]) * rh * rk * rsqrtf(static_cast<float>(H));
    float ssqrt = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    float gate = 1.0f / (1.0f + expf(-ssqrt));
    for (int i = tid; i < H; i += blockDim.x) {
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + gate * bf16_to_f32(vr[i]));
    }
}

__global__ void build_swa_indices_i32_kernel(
    const int32_t* __restrict__ req_slots, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_to_token, int32_t* __restrict__ out_indices,
    int M, int K1, int window_size, int req_stride) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int req = req_slots[m];
    const int pos = positions[m];
    const int start = max(0, pos - window_size + 1);
    const int32_t* rrow = req_to_token + static_cast<size_t>(req) * req_stride;
    int32_t* dst = out_indices + static_cast<size_t>(m) * K1;
    for (int k = threadIdx.x; k < K1; k += blockDim.x) {
        int p = start + k;
        dst[k] = (p <= pos) ? rrow[p] : -1;
    }
}

__global__ void c2_prefill_pool_store_kernel(
    const uint16_t* __restrict__ kv_bf16, const uint16_t* __restrict__ score_bf16,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_ids, float* __restrict__ state_kv_score,
    int32_t* __restrict__ out_valid,
    int M, int ring_size) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int pos = positions[m];
    const int req = req_ids[m];
    const int slot = pos % ring_size;
    float* st_cur = state_kv_score + (static_cast<size_t>(req) * ring_size + slot) * 1024ULL;
    const uint16_t* kvr = kv_bf16 + static_cast<size_t>(m) * 512ULL;
    const uint16_t* scr = score_bf16 + static_cast<size_t>(m) * 512ULL;
    for (int d = tid; d < 512; d += blockDim.x) {
        st_cur[d] = bf16_to_f32(kvr[d]);
        st_cur[512 + d] = bf16_to_f32(scr[d]);
    }
    if (tid == 0) out_valid[m] = (pos & 1);
}

__global__ void c2_prefill_pool_odd_kernel(
    const uint16_t* __restrict__ kv_bf16, const uint16_t* __restrict__ score_bf16,
    const float* __restrict__ norm_w_f32, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_ids, const float* __restrict__ state_kv_score,
    uint16_t* __restrict__ out_latent, int M, int ring_size, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int pos = positions[m];
    if ((pos & 1) == 0) return;
    const int tid = threadIdx.x;
    const int req = req_ids[m];
    const int prev_slot = (pos - 1) % ring_size;
    const float* st_prev = state_kv_score + (static_cast<size_t>(req) * ring_size + prev_slot) * 1024ULL;
    const uint16_t* kvr = kv_bf16 + static_cast<size_t>(m) * 512ULL;
    const uint16_t* scr = score_bf16 + static_cast<size_t>(m) * 512ULL;
    __shared__ float pooled[512];
    float sq = 0.0f;
    for (int d = tid; d < 512; d += blockDim.x) {
        float k0 = st_prev[d], s0 = st_prev[512 + d];
        float k1 = bf16_to_f32(kvr[d]), s1 = bf16_to_f32(scr[d]);
        float sm = fmaxf(s0, s1);
        float e0 = expf(s0 - sm), e1 = expf(s1 - sm);
        float p = bf16_to_f32(f32_to_bf16((e0 * k0 + e1 * k1) / (e0 + e1)));
        pooled[d] = p;
        sq += p * p;
    }
    __shared__ float smw[4];
    float ws = wave_sum(sq);
    if ((tid & 63) == 0) smw[tid >> 6] = ws;
    __syncthreads();
    float inv = rsqrtf((smw[0] + smw[1] + smw[2] + smw[3]) / 512.0f + eps);
    uint16_t* dst = out_latent + static_cast<size_t>(m) * 512ULL;
    for (int d = tid; d < 512; d += blockDim.x) {
        dst[d] = f32_to_bf16(pooled[d] * inv * norm_w_f32[d]);
    }
}

// 1-launch C2 prefill pair pooling on interleaved [M, 1024] (kv[512], score[512]).
// For any contiguous chunk (single-req or packed multi-req prefill), every odd position m whose
// predecessor (pos-1) is at row m-1 with the same req_id reads k0/s0 directly from kv_score_interleaved[m-1]
// (ZERO ring write-read hazard!). Only the rare odd token at row 0 or a request boundary reads
// state_kv_score[(pos-1) % ring_size]. And only the last <= ring_size tokens per request need to
// be persisted into state_kv_score for future chunks/decode!
__global__ void c2_prefill_pool_fast_kernel(
    const uint16_t* __restrict__ kv_score, const float* __restrict__ norm_w_f32,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ req_ids,
    float* __restrict__ state_kv_score, uint16_t* __restrict__ out_latent,
    int32_t* __restrict__ out_valid, int M, int ring_size, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;  // 256 threads -> 2 dims/thread across 512
    const int pos = positions[m];
    const int req = req_ids[m];
    if (tid == 0) out_valid[m] = (pos & 1);

    const uint16_t* kvr = kv_score + static_cast<size_t>(m) * 1024ULL;
    const uint16_t* scr = kvr + 512;

    // Persist into ring state ONLY if this token is within the final `ring_size` tokens of its request
    // (i.e. next row is end-of-batch, different req, or at least one of the next ring_size-1 rows is a boundary).
    // Checking `m + ring_size >= M || req_ids[m + ring_size] != req` guarantees exact final ring_size entries
    // with ZERO race across ring wraparound!
    const bool save_ring = (m + ring_size >= M) || (req_ids[m + ring_size] != req);
    if (save_ring) {
        const int slot = pos % ring_size;
        float* st_cur = state_kv_score + (static_cast<size_t>(req) * ring_size + slot) * 1024ULL;
        for (int d = tid; d < 512; d += blockDim.x) {
            st_cur[d] = bf16_to_f32(kvr[d]);
            st_cur[512 + d] = bf16_to_f32(scr[d]);
        }
    }
    if ((pos & 1) == 0) return;

    const bool prev_in_chunk = (m > 0 && req_ids[m - 1] == req && positions[m - 1] == pos - 1);
    const uint16_t* prev_kv = prev_in_chunk ? (kv_score + static_cast<size_t>(m - 1) * 1024ULL) : nullptr;
    const float* st_prev = prev_in_chunk
        ? nullptr
        : (state_kv_score + (static_cast<size_t>(req) * ring_size + ((pos - 1) % ring_size)) * 1024ULL);

    __shared__ float pooled[512];
    float sq = 0.0f;
    for (int d = tid; d < 512; d += blockDim.x) {
        float k0 = prev_in_chunk ? bf16_to_f32(prev_kv[d]) : st_prev[d];
        float s0 = prev_in_chunk ? bf16_to_f32(prev_kv[512 + d]) : st_prev[512 + d];
        float k1 = bf16_to_f32(kvr[d]);
        float s1 = bf16_to_f32(scr[d]);
        float sm = fmaxf(s0, s1);
        float e0 = expf(s0 - sm), e1 = expf(s1 - sm);
        float p = bf16_to_f32(f32_to_bf16((e0 * k0 + e1 * k1) / (e0 + e1)));
        pooled[d] = p;
        sq += p * p;
    }
    __shared__ float smw[4];
    float ws = wave_sum(sq);
    if ((tid & 63) == 0) smw[tid >> 6] = ws;
    __syncthreads();
    float inv = rsqrtf((smw[0] + smw[1] + smw[2] + smw[3]) / 512.0f + eps);
    uint16_t* dst = out_latent + static_cast<size_t>(m) * 512ULL;
    for (int d = tid; d < 512; d += blockDim.x) {
        dst[d] = f32_to_bf16(pooled[d] * inv * norm_w_f32[d]);
    }
}

// Prefill RAD Q RoPE + per-32 UE8M0 FP4 fake-quant: [M, 32, 128] BF16 in-place.
// Exact bit-for-bit match with `rad_idx_wqb_qw_kernel` lines 3480-3498!
// Grid: (M, 32), Block: 128 (4 subwarps of 32 threads = 4 blocks of 32 dims per head).
__global__ void rad_prefill_q_rope_fq4_bf16_kernel(
    uint16_t* __restrict__ q_bf16, const float* __restrict__ freqs_real,
    const int32_t* __restrict__ positions, int M, int max_pos) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= 32) return;
    const int tid = threadIdx.x;  // 0..127
    const int blk32 = tid >> 5;   // 0..3
    const int d32 = tid & 31;     // 0..31
    uint16_t* row = q_bf16 + (static_cast<size_t>(m) * 32ULL + h) * 128ULL + blk32 * 32;
    float v = bf16_to_f32(row[d32]);
    const float v_partner = __shfl_xor(v, 1, 64);
    if (blk32 >= 2) {
        int pos_m = positions[m];
        if (pos_m < 0 || pos_m >= max_pos) pos_m = 0;
        const float* fr_row = freqs_real + static_cast<size_t>(pos_m) * 64ULL;
        const int d_rope = (blk32 - 2) * 32 + d32;
        const int pair = d_rope >> 1;
        const bool is_im = (d_rope & 1) != 0;
        const float re = is_im ? v_partner : v;
        const float im = is_im ? v : v_partner;
        const float fr = fr_row[2 * pair];
        const float fi = fr_row[2 * pair + 1];
        v = bf16_to_f32(f32_to_bf16(is_im ? fmaf(re, fi, im * fr) : fmaf(re, fr, -(im * fi))));
    }
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
    constexpr float kFp4AmaxFloor = 6.0f * 1.1754943508222875e-38f;
    const int32_t exp = max(1, min(254, ceil_ue8m0_exp(fmaxf(amax, kFp4AmaxFloor) * (1.0f / 6.0f))));
    const float scale = __uint_as_float(static_cast<uint32_t>(exp) << 23);
    const float inv_s = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
    const uint16_t bf_deq = f32_to_bf16(round_fp4_e2m1_val(v * inv_s) * scale);
    row[d32] = bf_deq;
}

__global__ void scale_bf16_inplace_kernel(uint16_t* __restrict__ x, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = f32_to_bf16(bf16_to_f32(x[i]) * scale);
}

// Fused mHC post + pre_norm: writes res_out[M, 4, H] AND norm_out[M, H] in ONE pass!
// Cuts HBM traffic on [M, 4, H] (160 MB at M=4096) in HALF per sublayer (80x per prefill chunk)!
__global__ void mhc_post_pre_norm_bf16_kernel(
    const uint16_t* __restrict__ sub, const uint16_t* __restrict__ res_in,
    const float* __restrict__ post, const float* __restrict__ comb,
    const float* __restrict__ pre_next, const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ res_out, uint16_t* __restrict__ norm_out,
    int M, int H, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n8 = H >> 3;
    const BF16x8* sr = reinterpret_cast<const BF16x8*>(sub + static_cast<size_t>(m) * H);
    const BF16x8* r0 = reinterpret_cast<const BF16x8*>(res_in + static_cast<size_t>(m) * 4 * H);
    const BF16x8* r1 = r0 + n8, *r2 = r1 + n8, *r3 = r2 + n8;
    BF16x8* o0 = reinterpret_cast<BF16x8*>(res_out + static_cast<size_t>(m) * 4 * H);
    BF16x8* nr = reinterpret_cast<BF16x8*>(norm_out + static_cast<size_t>(m) * H);
    const float* po = post + static_cast<size_t>(m) * 4;
    const float* cm = comb + static_cast<size_t>(m) * 16;
    const float p0 = po[0], p1 = po[1], p2 = po[2], p3 = po[3];
    const float c00 = cm[0], c01 = cm[1], c02 = cm[2], c03 = cm[3];
    const float c10 = cm[4], c11 = cm[5], c12 = cm[6], c13 = cm[7];
    const float c20 = cm[8], c21 = cm[9], c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];
    const float pr0 = pre_next ? pre_next[static_cast<size_t>(m) * 4 + 0] : 1.0f;
    const float pr1 = pre_next ? pre_next[static_cast<size_t>(m) * 4 + 1] : 0.0f;
    const float pr2 = pre_next ? pre_next[static_cast<size_t>(m) * 4 + 2] : 0.0f;
    const float pr3 = pre_next ? pre_next[static_cast<size_t>(m) * 4 + 3] : 0.0f;

    float sq = 0.0f;
    for (int i = tid; i < n8; i += blockDim.x) {
        const BF16x8 sv = sr[i];
        const BF16x8 v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
        BF16x8 y0, y1, y2, y3, cb;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float s = bf16_to_f32(sv[k]);
            const float rv0 = bf16_to_f32(v0[k]), rv1 = bf16_to_f32(v1[k]);
            const float rv2 = bf16_to_f32(v2[k]), rv3 = bf16_to_f32(v3[k]);
            const uint16_t b0 = f32_to_bf16(p0 * s + c00 * rv0 + c10 * rv1 + c20 * rv2 + c30 * rv3);
            const uint16_t b1 = f32_to_bf16(p1 * s + c01 * rv0 + c11 * rv1 + c21 * rv2 + c31 * rv3);
            const uint16_t b2 = f32_to_bf16(p2 * s + c02 * rv0 + c12 * rv1 + c22 * rv2 + c32 * rv3);
            const uint16_t b3 = f32_to_bf16(p3 * s + c03 * rv0 + c13 * rv1 + c23 * rv2 + c33 * rv3);
            y0[k] = b0; y1[k] = b1; y2[k] = b2; y3[k] = b3;
            const uint16_t c = f32_to_bf16(pr0 * bf16_to_f32(b0) + pr1 * bf16_to_f32(b1) +
                                           pr2 * bf16_to_f32(b2) + pr3 * bf16_to_f32(b3));
            cb[k] = c;
            const float cf = bf16_to_f32(c);
            sq = fmaf(cf, cf, sq);
        }
        o0[i] = y0;
        o0[n8 + i] = y1;
        o0[2 * n8 + i] = y2;
        o0[3 * n8 + i] = y3;
        nr[i] = cb;
    }
    if (!norm_w) return;
    __shared__ float sm[4];
    const float ws = wave_sum(sq);
    if ((tid & 63) == 0) sm[tid >> 6] = ws;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(H) + eps);
    const BF16x8* nw = reinterpret_cast<const BF16x8*>(norm_w);
    for (int i = tid; i < n8; i += blockDim.x) {
        const BF16x8 cb = nr[i];
        const BF16x8 w = nw[i];
        BF16x8 y;
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = f32_to_bf16(bf16_to_f32(cb[k]) * inv * bf16_to_f32(w[k]));
        nr[i] = y;
    }
}

__global__ void build_dspark_draft_swa_indices_i32_kernel(
    const int32_t* __restrict__ req_slots, const int32_t* __restrict__ anchor_pos,
    const int32_t* __restrict__ draft_slots, const int32_t* __restrict__ req_to_token,
    int32_t* __restrict__ out_indices, int B, int block_size, int K1, int window_size, int req_stride) {
    const int m = blockIdx.x;
    if (m >= B * block_size) return;
    const int b = m / block_size;
    const int req = req_slots[b];
    const int apos = anchor_pos[b];
    const int start = max(0, apos - window_size + 1);
    const int win_len = max(0, apos - start + 1);
    const int32_t* rrow = req_to_token + static_cast<size_t>(req) * req_stride;
    const int32_t* drow = draft_slots + static_cast<size_t>(b) * block_size;
    int32_t* dst = out_indices + static_cast<size_t>(m) * K1;
    for (int k = threadIdx.x; k < K1; k += blockDim.x) {
        if (k < win_len) {
            dst[k] = rrow[start + k];
        } else if (k < win_len + block_size) {
            dst[k] = drow[k - win_len];
        } else {
            dst[k] = -1;
        }
    }
}

__global__ void residual_add_bf16_kernel(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int n) {
    const int i8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = n >> 3;
    if (i8 < n8) {
        BF16x8 d = reinterpret_cast<const BF16x8*>(dst)[i8];
        const BF16x8 s = reinterpret_cast<const BF16x8*>(src)[i8];
#pragma unroll
        for (int k = 0; k < 8; ++k) d[k] = f32_to_bf16(bf16_to_f32(d[k]) + bf16_to_f32(s[k]));
        reinterpret_cast<BF16x8*>(dst)[i8] = d;
    } else if (i8 == n8) {
        for (int i = n8 << 3; i < n; ++i) dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
    }
}

__global__ void fp32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}


__global__ void embed_lookup_shard_bf16_kernel(
    const int32_t* __restrict__ ids, const uint16_t* __restrict__ w_shard,
    uint16_t* __restrict__ out, int M, int H, int vocab_start, int vocab_end) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int32_t id = ids[m];
    uint16_t* dst = out + static_cast<size_t>(m) * H;
    if (id >= vocab_start && id < vocab_end) {
        const uint16_t* src = w_shard + static_cast<size_t>(id - vocab_start) * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = 0u;
    }
}

__global__ void p2p_allreduce_bf16_tp4_kernel(
    const uint16_t* __restrict__ p0, const uint16_t* __restrict__ p1,
    const uint16_t* __restrict__ p2, const uint16_t* __restrict__ p3,
    uint16_t* __restrict__ out, int n) {
    // Grid-strided 128-bit coalesced P2P reduce (each thread processes 8 BF16 = 16B per peer)
    const int n8 = n >> 3;
    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        const BF16x8 a = reinterpret_cast<const BF16x8*>(p0)[i8];
        const BF16x8 b = reinterpret_cast<const BF16x8*>(p1)[i8];
        const BF16x8 c = reinterpret_cast<const BF16x8*>(p2)[i8];
        const BF16x8 d = reinterpret_cast<const BF16x8*>(p3)[i8];
        BF16x8 y;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            y[k] = f32_to_bf16(bf16_to_f32(a[k]) + bf16_to_f32(b[k]) + bf16_to_f32(c[k]) + bf16_to_f32(d[k]));
        }
        reinterpret_cast<BF16x8*>(out)[i8] = y;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int i = n8 << 3; i < n; ++i) {
            out[i] = f32_to_bf16(bf16_to_f32(p0[i]) + bf16_to_f32(p1[i]) + bf16_to_f32(p2[i]) + bf16_to_f32(p3[i]));
        }
    }
}

__device__ __forceinline__ uint32_t ld_sys_u32(const void* p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)\n" : "=v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_sys_u32(void* p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off sc0 sc1\n" : : "v"(p), "v"(v) : "memory");
}

// 1-launch zero-event zero-copy xGMI Reduce-Scatter + Direct P2P Push for TP4 prefill (~0.68ms @ M=4096!)
__global__ void __launch_bounds__(256, 2)
xgmi_allreduce_bf16_tp4_prefill_kernel(
    const uint16_t* __restrict__ p0, const uint16_t* __restrict__ p1,
    const uint16_t* __restrict__ p2, const uint16_t* __restrict__ p3,
    uint16_t* __restrict__ o0, uint16_t* __restrict__ o1,
    uint16_t* __restrict__ o2, uint16_t* __restrict__ o3,
    uint32_t* flg0, uint32_t* flg1, uint32_t* flg2, uint32_t* flg3,
    int rank, int total_elems, uint32_t epoch) {
    const int bid = blockIdx.x;
    const int G = gridDim.x;
    const int tid = threadIdx.x;
    uint32_t* flgs[4] = {flg0, flg1, flg2, flg3};
    const int bank = (int)(epoch & 1u) * 32;
    // 1. Entry barrier across 4 peers: WG0 exchanges ready flags & wakes local WGs
    if (bid == 0) {
        if (tid < 4 && tid != rank) st_sys_u32(flgs[tid] + bank + rank * 4, epoch);
        if (tid < 4 && tid != rank) {
            for (int spin = 0; ld_sys_u32(flgs[rank] + bank + tid * 4) != epoch; ++spin) {
                if (spin >= 64) __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        if (tid == 0) st_sys_u32(flgs[rank] + bank + 16, epoch);
    } else if (tid == 0) {
        for (int spin = 0; ld_sys_u32(flgs[rank] + bank + 16) != epoch; ++spin) {
            if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    // 2. Reduce 1/4 slice with 2x unrolled 128-bit P2P loads/stores (saturates xGMI write-combining!)
    const int slice0 = (total_elems / 4) & ~7;
    const int off = rank * slice0;
    const int len = (rank == 3) ? (total_elems - 3 * slice0) : slice0;
    const int n8 = len >> 3;
    const BF16x8* a0 = reinterpret_cast<const BF16x8*>(p0 + off);
    const BF16x8* a1 = reinterpret_cast<const BF16x8*>(p1 + off);
    const BF16x8* a2 = reinterpret_cast<const BF16x8*>(p2 + off);
    const BF16x8* a3 = reinterpret_cast<const BF16x8*>(p3 + off);
    BF16x8* d0 = reinterpret_cast<BF16x8*>(o0 + off);
    BF16x8* d1 = reinterpret_cast<BF16x8*>(o1 + off);
    BF16x8* d2 = reinterpret_cast<BF16x8*>(o2 + off);
    BF16x8* d3 = reinterpret_cast<BF16x8*>(o3 + off);
    const int stride = G * blockDim.x;
    int i8 = bid * blockDim.x + tid;
    for (; i8 + stride < n8; i8 += 2 * stride) {
        const int j8 = i8 + stride;
        const BF16x8 u0 = a0[i8], u1 = a1[i8], u2 = a2[i8], u3 = a3[i8];
        const BF16x8 v0 = a0[j8], v1 = a1[j8], v2 = a2[j8], v3 = a3[j8];
        BF16x8 y0, y1;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            y0[k] = f32_to_bf16(bf16_to_f32(u0[k]) + bf16_to_f32(u1[k]) + bf16_to_f32(u2[k]) + bf16_to_f32(u3[k]));
            y1[k] = f32_to_bf16(bf16_to_f32(v0[k]) + bf16_to_f32(v1[k]) + bf16_to_f32(v2[k]) + bf16_to_f32(v3[k]));
        }
        d0[i8] = y0; d1[i8] = y0; d2[i8] = y0; d3[i8] = y0;
        d0[j8] = y1; d1[j8] = y1; d2[j8] = y1; d3[j8] = y1;
    }
    if (i8 < n8) {
        const BF16x8 v0 = a0[i8], v1 = a1[i8], v2 = a2[i8], v3 = a3[i8];
        BF16x8 y;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            y[k] = f32_to_bf16(bf16_to_f32(v0[k]) + bf16_to_f32(v1[k]) + bf16_to_f32(v2[k]) + bf16_to_f32(v3[k]));
        }
        d0[i8] = y; d1[i8] = y; d2[i8] = y; d3[i8] = y;
    }
    if (bid == 0 && tid == 0) {
        for (int i = n8 << 3; i < len; ++i) {
            uint16_t v = f32_to_bf16(bf16_to_f32(p0[off + i]) + bf16_to_f32(p1[off + i]) +
                                     bf16_to_f32(p2[off + i]) + bf16_to_f32(p3[off + i]));
            o0[off + i] = v; o1[off + i] = v; o2[off + i] = v; o3[off + i] = v;
        }
    }
    __threadfence_system();
    __syncthreads();

    // 3. Exit barrier: last WG signals peers & waits until all 3 peers finish pushing into our output
    __shared__ int is_last;
    if (tid == 0) {
        uint32_t done = atomicAdd(flgs[rank] + bank + 20, 1u) + 1u;
        is_last = (done == (uint32_t)G) ? 1 : 0;
        if (is_last) *(flgs[rank] + bank + 20) = 0u;
    }
    __syncthreads();
    if (is_last) {
        if (tid < 4 && tid != rank) st_sys_u32(flgs[tid] + bank + 64 + rank * 4, epoch);
        if (tid < 4 && tid != rank) {
            for (int spin = 0; ld_sys_u32(flgs[rank] + bank + 64 + tid * 4) != epoch; ++spin) {
                if (spin >= 64) __builtin_amdgcn_s_sleep(1);
            }
        }
    }
}

// 1-launch zero-event xGMI All-Gather of sharded RAD index outputs `[M, idx_cols]` (+ optional `[M, cand_cols]`):
// Each rank pushes its own `[r*slice_m .. min(M, (r+1)*slice_m))` rows directly to all 3 peers (~0.05ms @ 4K)!
__global__ void __launch_bounds__(256, 2)
xgmi_allgather_i32_tp4_prefill_kernel(
    int32_t* __restrict__ idx0, int32_t* __restrict__ idx1,
    int32_t* __restrict__ idx2, int32_t* __restrict__ idx3,
    int32_t* __restrict__ cnd0, int32_t* __restrict__ cnd1,
    int32_t* __restrict__ cnd2, int32_t* __restrict__ cnd3,
    uint32_t* flg0, uint32_t* flg1, uint32_t* flg2, uint32_t* flg3,
    int rank, int M, int slice_m, int idx_cols, int cand_cols, uint32_t epoch) {
    const int bid = blockIdx.x;
    const int G = gridDim.x;
    const int tid = threadIdx.x;
    uint32_t* flgs[4] = {flg0, flg1, flg2, flg3};
    int32_t* idxs[4] = {idx0, idx1, idx2, idx3};
    int32_t* cnds[4] = {cnd0, cnd1, cnd2, cnd3};
    const int bank = (int)(epoch & 1u) * 32;

    if (bid == 0) {
        if (tid < 4 && tid != rank) st_sys_u32(flgs[tid] + bank + rank * 4, epoch);
        if (tid < 4 && tid != rank) {
            for (int spin = 0; ld_sys_u32(flgs[rank] + bank + tid * 4) != epoch; ++spin) {
                if (spin >= 64) __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        if (tid == 0) st_sys_u32(flgs[rank] + bank + 16, epoch);
    } else if (tid == 0) {
        for (int spin = 0; ld_sys_u32(flgs[rank] + bank + 16) != epoch; ++spin) {
            if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    const int r_beg = min(M, rank * slice_m);
    const int r_end = min(M, (rank + 1) * slice_m);
    const int my_rows = r_end - r_beg;
    const int stride = G * blockDim.x;
    if (my_rows > 0) {
        const size_t n4_idx = (size_t(my_rows) * idx_cols) >> 2;
        const size_t off4_idx = (size_t(r_beg) * idx_cols) >> 2;
        const int4* src = reinterpret_cast<const int4*>(idxs[rank]) + off4_idx;
        int4* d0 = reinterpret_cast<int4*>(idxs[(rank + 1) & 3]) + off4_idx;
        int4* d1 = reinterpret_cast<int4*>(idxs[(rank + 2) & 3]) + off4_idx;
        int4* d2 = reinterpret_cast<int4*>(idxs[(rank + 3) & 3]) + off4_idx;
        for (size_t i = bid * blockDim.x + tid; i < n4_idx; i += stride) {
            const int4 v = src[i];
            d0[i] = v; d1[i] = v; d2[i] = v;
        }
        if (cand_cols > 0 && cnds[0] != nullptr) {
            const size_t n4_c = (size_t(my_rows) * cand_cols) >> 2;
            const size_t off4_c = (size_t(r_beg) * cand_cols) >> 2;
            const int4* csrc = reinterpret_cast<const int4*>(cnds[rank]) + off4_c;
            int4* cd0 = reinterpret_cast<int4*>(cnds[(rank + 1) & 3]) + off4_c;
            int4* cd1 = reinterpret_cast<int4*>(cnds[(rank + 2) & 3]) + off4_c;
            int4* cd2 = reinterpret_cast<int4*>(cnds[(rank + 3) & 3]) + off4_c;
            for (size_t i = bid * blockDim.x + tid; i < n4_c; i += stride) {
                const int4 v = csrc[i];
                cd0[i] = v; cd1[i] = v; cd2[i] = v;
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        uint32_t done = atomicAdd(flgs[rank] + bank + 20, 1u) + 1u;
        is_last = (done == (uint32_t)G) ? 1 : 0;
        if (is_last) *(flgs[rank] + bank + 20) = 0u;
    }
    __syncthreads();
    if (is_last) {
        if (tid < 4 && tid != rank) st_sys_u32(flgs[tid] + bank + 64 + rank * 4, epoch);
        if (tid < 4 && tid != rank) {
            for (int spin = 0; ld_sys_u32(flgs[rank] + bank + 64 + tid * 4) != epoch; ++spin) {
                if (spin >= 64) __builtin_amdgcn_s_sleep(1);
            }
        }
    }
}

__global__ void gather_rows_bf16_kernel(
    const uint16_t* __restrict__ src, const int32_t* __restrict__ indices,
    uint16_t* __restrict__ out, int rows, int H) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int idx = indices[r];
    const uint16_t* sp = src + static_cast<size_t>(idx) * H;
    uint16_t* dp = out + static_cast<size_t>(r) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) dp[i] = sp[i];
}
__global__ void p2p_allreduce_bf16_tp8_kernel(
    const uint16_t* p0, const uint16_t* p1, const uint16_t* p2, const uint16_t* p3,
    const uint16_t* p4, const uint16_t* p5, const uint16_t* p6, const uint16_t* p7,
    uint16_t* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = bf16_to_f32(p0[i]) + bf16_to_f32(p1[i]) + bf16_to_f32(p2[i]) + bf16_to_f32(p3[i]) +
                  bf16_to_f32(p4[i]) + bf16_to_f32(p5[i]) + bf16_to_f32(p6[i]) + bf16_to_f32(p7[i]);
        out[i] = f32_to_bf16(s);
    }
}

__global__ void copy_strided_rows_bf16_kernel(
    const uint16_t* __restrict__ src, int src_stride,
    uint16_t* __restrict__ dst, int dst_stride, int rows, int width) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t* sp = src + static_cast<size_t>(r) * src_stride;
    uint16_t* dp = dst + static_cast<size_t>(r) * dst_stride;
    for (int i = threadIdx.x; i < width; i += blockDim.x) dp[i] = sp[i];
}


__global__ void dspark_cat3_copy_bf16_kernel(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int slot_idx, int M, int H) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* sp = src + static_cast<size_t>(m) * H;
    uint16_t* dp = dst + (static_cast<size_t>(m) * 3ULL + static_cast<size_t>(slot_idx)) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) dp[i] = sp[i];
}

__global__ void fill_i32_kernel(int32_t* __restrict__ dst, int32_t val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}


__global__ void build_prefill_comp_indices_short_kernel(
    const int32_t* __restrict__ req_slots, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_to_token, int32_t* __restrict__ out_indices,
    int M, int topk, int ratio, int req_stride) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int req = req_slots[m];
    const int pos = positions[m];
    const int rsh = (ratio == 2) ? 1 : 0;
    const int n_vis = (pos + 1) >> rsh;
    const int32_t* rrow = req_to_token + static_cast<size_t>(req) * req_stride;
    int32_t* dst = out_indices + static_cast<size_t>(m) * topk;
    for (int j = threadIdx.x; j < topk; j += blockDim.x) {
        dst[j] = (j < n_vis) ? (rrow[j << rsh] >> rsh) : -1;
    }
}

// Requantize OCP E4M3FN `[N, K]` + UE8M0 `[N/32, K/32]` -> per-row E4M3FNUZ `[N, K]` + FP32 `[N]` scale.
__global__ void __launch_bounds__(256, 4) requant_ocp_b32_to_per_row_fp8_kernel(
    const uint8_t* __restrict__ w_ocp, const uint8_t* __restrict__ s_ue8m0,
    uint8_t* __restrict__ w_out, float* __restrict__ s_out, int N, int K) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int k32_cols = K >> 5;
    const uint8_t* wr = w_ocp + static_cast<size_t>(n) * K;
    const uint8_t* sr = s_ue8m0 + static_cast<size_t>(n >> 5) * k32_cols;
    float am = 0.0f;
    for (int k = tid; k < K; k += 256) {
        const uint8_t fnuz = ocp_e4m3fn_to_fnuz_byte(wr[k]);
        const uint8_t e = sr[k >> 5];
        const auto f2 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<uint32_t>(fnuz), false);
        const float v = (e == 254u) ? (f2[0] * 2.0f * 0x1p127f) : (f2[0] * (2.0f * ue8m0_to_f32(e)));
        am = fmaxf(am, fabsf(v));
    }
    am = wave_max(am);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    if (tid == 0) {
        const float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        const float sc = fmaxf(tot, 1e-10f) * (1.0f / 240.0f);
        s_out[n] = sc;
        sm[0] = 240.0f / fmaxf(tot, 1e-10f);
    }
    __syncthreads();
    const float inv = sm[0];
    uint8_t* dst = w_out + static_cast<size_t>(n) * K;
    for (int k = tid; k < K; k += 256) {
        const uint8_t fnuz = ocp_e4m3fn_to_fnuz_byte(wr[k]);
        const uint8_t e = sr[k >> 5];
        const auto f2 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<uint32_t>(fnuz), false);
        const float v = ((e == 254u) ? (f2[0] * 2.0f * 0x1p127f) : (f2[0] * (2.0f * ue8m0_to_f32(e)))) * inv;
        const uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0, false);
        dst[k] = static_cast<uint8_t>(pk & 0xffu);
    }
}

// Fused prefill qkv split + q_norm (+ optional FP8 quant) + kv_norm + RoPE + KVLayout.V4 store!
// Grid: (M,), Block: 320 (5 waves: waves 0..3 handle QR=1280 q_lora, wave 4 handles D=512 kv -> V4 store!)
__global__ void __launch_bounds__(320, 2) prefill_qkv_split_norm_rope_store_v4_kernel(
    const uint16_t* __restrict__ qkv_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ freqs_real,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slots,
    uint16_t* __restrict__ q_lora_bf16_out,
    uint8_t* __restrict__ q_lora_fp8_out,
    float* __restrict__ q_lora_fp8_s_out,
    uint8_t* __restrict__ swa_kv_cache,
    int M, int QR, int D, int page_size, int page_stride, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const uint16_t* row = qkv_in + static_cast<size_t>(m) * (QR + D);
    __shared__ float sm_q[4];
    if (wave < 4) {
        // QR=1280 across 256 threads -> 5 elems/thread (or loop by 256)
        float s = 0.0f;
        float xv[5];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int idx = j * 256 + tid;
            const float v = (idx < QR) ? bf16_to_f32(row[idx]) : 0.0f;
            xv[j] = v;
            s = fmaf(v, v, s);
        }
        const float ws = wave_sum(s);
        if (lane == 0) sm_q[wave] = ws;
        asm volatile("s_barrier" ::: "memory");
        const float inv = rsqrtf((sm_q[0] + sm_q[1] + sm_q[2] + sm_q[3]) / static_cast<float>(QR) + eps);
        uint16_t* q_dst = q_lora_bf16_out + static_cast<size_t>(m) * QR;
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int idx = j * 256 + tid;
            if (idx < QR) {
                const uint16_t b = f32_to_bf16(xv[j] * inv * bf16_to_f32(q_norm_w[idx]));
                q_dst[idx] = b;
                const float f = bf16_to_f32(b);
                xv[j] = f;
                am = fmaxf(am, fabsf(f));
            }
        }
        if (q_lora_fp8_out) {
            const float wm = wave_max(am);
            if (lane == 0) sm_q[wave] = wm;
            asm volatile("s_barrier" ::: "memory");
            const float tot = fmaxf(fmaxf(sm_q[0], sm_q[1]), fmaxf(sm_q[2], sm_q[3]));
            const float am_s = fmaxf(tot, 1e-10f);
            if (tid == 0) q_lora_fp8_s_out[m] = am_s * (1.0f / 240.0f);
            const float qinv = 240.0f / am_s;
            uint8_t* qf_dst = q_lora_fp8_out + static_cast<size_t>(m) * QR;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int idx = j * 256 + tid;
                if (idx < QR) {
                    const uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(xv[j] * qinv, 0.0f, 0, false);
                    qf_dst[idx] = static_cast<uint8_t>(pk & 0xffu);
                }
            }
        }
    } else {
        // Wave 4 (64 lanes) handles D=512 (8 elems/lane) -> RMSNorm -> RoPE -> V4 store!
        // Must execute matching barriers if waves 0..3 hit s_barrier!
        const int32_t slot = slots[m];
        const uint16_t* kv_src = row + QR;
        const BF16x8 raw = reinterpret_cast<const BF16x8*>(kv_src)[lane];
        const BF16x8 nw = reinterpret_cast<const BF16x8*>(kv_norm_w)[lane];
        float xv[8];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xv[i] = bf16_to_f32(raw[i]);
            ss = fmaf(xv[i], xv[i], ss);
        }
        const float inv = rsqrtf(wave_sum(ss) / 512.0f + eps);
        float nv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) nv[i] = bf16_to_f32(f32_to_bf16(xv[i] * inv * bf16_to_f32(nw[i])));
        if (slot >= 0) {
            const int page = slot / page_size;
            const int off_p = slot - page * page_size;
            uint8_t* page_ptr = swa_kv_cache + static_cast<size_t>(page) * page_stride;
            uint8_t* data_row = page_ptr + static_cast<size_t>(off_p) * 576ULL;
            uint8_t* scale_row = page_ptr + static_cast<size_t>(page_size) * 576ULL + static_cast<size_t>(off_p) * 8ULL;
            const int blk64 = lane >> 3;
            if (blk64 < 7) {
                float am = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(nv[i]));
                am = fmaxf(am, __shfl_xor(am, 4, 64));
                am = fmaxf(am, __shfl_xor(am, 2, 64));
                am = fmaxf(am, __shfl_xor(am, 1, 64));
                const float sc_raw = fmaxf(am, 1e-4f) * (1.0f / 224.0f);
                const int32_t exp = max(1, min(254, ceil_ue8m0_exp(sc_raw)));
                const float inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
                uint32_t pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(nv[0] * inv_sc, -224.0f), 224.0f),
                    fminf(fmaxf(nv[1] * inv_sc, -224.0f), 224.0f), 0u, false);
                pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(nv[2] * inv_sc, -224.0f), 224.0f),
                    fminf(fmaxf(nv[3] * inv_sc, -224.0f), 224.0f), pk0, true);
                uint32_t pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(nv[4] * inv_sc, -224.0f), 224.0f),
                    fminf(fmaxf(nv[5] * inv_sc, -224.0f), 224.0f), 0u, false);
                pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(nv[6] * inv_sc, -224.0f), 224.0f),
                    fminf(fmaxf(nv[7] * inv_sc, -224.0f), 224.0f), pk1, true);
                *reinterpret_cast<U32x2*>(data_row + lane * 8) = U32x2{pk0, pk1};
                if ((lane & 7) == 0) scale_row[blk64] = static_cast<uint8_t>(exp);
            } else {
                const int sub = lane & 7;
                const int pos = positions[m];
                const float* fp = freqs_real + static_cast<size_t>(pos) * 64ULL + sub * 8;
                BF16x8 out_r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float fr = fp[i * 2 + 0], fi = fp[i * 2 + 1];
                    out_r[i * 2 + 0] = f32_to_bf16(fmaf(nv[i * 2 + 0], fr, -(nv[i * 2 + 1] * fi)));
                    out_r[i * 2 + 1] = f32_to_bf16(fmaf(nv[i * 2 + 0], fi, nv[i * 2 + 1] * fr));
                }
                *reinterpret_cast<BF16x8*>(data_row + 448 + sub * 16) = out_r;
                if (sub == 0) scale_row[7] = 0u;
            }
        }
        // Match barriers of waves 0..3 so workgroup never deadlocks!
        asm volatile("s_barrier" ::: "memory");
        if (q_lora_fp8_out) asm volatile("s_barrier" ::: "memory");
    }
}

// Fused clamped SwiGLU `[M, 2*I]` -> per-row E4M3FNUZ `[M, I]` + `[M]` scale
__global__ void __launch_bounds__(256, 4) clamped_swiglu_to_fp8_kernel(
    const uint16_t* __restrict__ gate_up, uint8_t* __restrict__ out_fp8, float* __restrict__ out_scale,
    int M, int I, float limit) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const uint16_t* gp = gate_up + static_cast<size_t>(m) * 2 * I;
    const uint16_t* up = gp + I;
    // I = 576 -> max 3 elems/thread for 256 threads!
    float yv[3];
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = j * 256 + tid;
        float y = 0.0f;
        if (i < I) {
            float g = bf16_to_f32(gp[i]);
            float u = bf16_to_f32(up[i]);
            if (limit > 0.0f) { g = fminf(g, limit); u = fminf(fmaxf(u, -limit), limit); }
            y = bf16_to_f32(f32_to_bf16((g / (1.0f + expf(-g))) * u));
            am = fmaxf(am, fabsf(y));
        }
        yv[j] = y;
    }
    am = wave_max(am);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    const float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float am_s = fmaxf(tot, 1e-10f);
    if (tid == 0) out_scale[m] = am_s * (1.0f / 240.0f);
    const float inv = 240.0f / am_s;
    uint8_t* dst = out_fp8 + static_cast<size_t>(m) * I;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = j * 256 + tid;
        if (i < I) {
            const uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(yv[j] * inv, 0.0f, 0, false);
            dst[i] = static_cast<uint8_t>(pk & 0xffu);
        }
    }
}

// Fused inverse RoPE on `attn_out[M, 16, 512]` + per-row E4M3FNUZ quant for 2 groups `[M, 4096]`!
// Grid: (M, 2), Block: 256 (each thread owns 16 consecutive cols = 16/512 -> 32 threads/head, 8 heads/group!)
__global__ void __launch_bounds__(256, 4) inv_rope_and_quant_woa_fp8_kernel(
    const uint16_t* __restrict__ attn_out, const float* __restrict__ freqs_real,
    const int32_t* __restrict__ positions,
    uint8_t* __restrict__ g0_fp8, float* __restrict__ g0_s,
    uint8_t* __restrict__ g1_fp8, float* __restrict__ g1_s, int M) {
    const int m = blockIdx.x;
    const int grp = blockIdx.y;  // 0 or 1
    if (m >= M) return;
    const int tid = threadIdx.x;  // 0..255 -> 16 cols/thread across 4096 cols!
    const int col0 = tid * 16;    // 0..4080
    const int d_in_head = col0 & 511;  // 0..496 (aligned to 16; RoPE is [448..511]!)
    const uint16_t* src = attn_out + static_cast<size_t>(m) * 8192ULL + static_cast<size_t>(grp) * 4096ULL + col0;
    const BF16x8 v0 = reinterpret_cast<const BF16x8*>(src)[0];
    const BF16x8 v1 = reinterpret_cast<const BF16x8*>(src)[1];
    float f[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        f[i] = bf16_to_f32(v0[i]);
        f[8 + i] = bf16_to_f32(v1[i]);
    }
    if (d_in_head >= 448) {
        const int pos = positions[m];
        const float* fp = freqs_real + static_cast<size_t>(pos) * 64ULL + (d_in_head - 448);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x0 = f[2 * i], x1 = f[2 * i + 1];
            const float c = fp[2 * i], s = fp[2 * i + 1];
            f[2 * i]     = bf16_to_f32(f32_to_bf16(x0 * c + x1 * s));
            f[2 * i + 1] = bf16_to_f32(f32_to_bf16(-x0 * s + x1 * c));
        }
    }
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(f[i]));
    am = wave_max(am);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    const float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float am_s = fmaxf(tot, 1e-10f);
    float* sc_dst = grp ? g1_s : g0_s;
    uint8_t* fp8_dst = (grp ? g1_fp8 : g0_fp8) + static_cast<size_t>(m) * 4096ULL + col0;
    if (tid == 0) sc_dst[m] = am_s * (1.0f / 240.0f);
    const float inv = 240.0f / am_s;
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(f[4 * i] * inv, f[4 * i + 1] * inv, 0, false);
        q[i] = __builtin_amdgcn_cvt_pk_fp8_f32(f[4 * i + 2] * inv, f[4 * i + 3] * inv, lo, true);
    }
    *reinterpret_cast<uint4*>(fp8_dst) = make_uint4(q[0], q[1], q[2], q[3]);
}

// Concatenate `[M, 1024]` + `[M, 1024]` BF16 -> per-row E4M3FNUZ `[M, 2048]` + `[M]` scale (1-pass register-cached!)
__global__ void __launch_bounds__(256, 4) concat_quant_2x1024_to_fp8_kernel(
    const uint16_t* __restrict__ z0, const uint16_t* __restrict__ z1,
    uint8_t* __restrict__ out_fp8, float* __restrict__ out_scale, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;  // 0..255 -> 8 bf16/thread -> 0..127 read z0, 128..255 read z1!
    const uint16_t* src = (tid < 128)
        ? (z0 + static_cast<size_t>(m) * 1024ULL + tid * 8)
        : (z1 + static_cast<size_t>(m) * 1024ULL + (tid - 128) * 8);
    const BF16x8 v = *reinterpret_cast<const BF16x8*>(src);
    float f[8];
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { f[i] = bf16_to_f32(v[i]); am = fmaxf(am, fabsf(f[i])); }
    am = wave_max(am);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = am;
    __syncthreads();
    const float tot = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float am_s = fmaxf(tot, 1e-10f);
    if (tid == 0) out_scale[m] = am_s * (1.0f / 240.0f);
    const float inv = 240.0f / am_s;
    uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[0] * inv, f[1] * inv, 0, false);
    p0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[2] * inv, f[3] * inv, p0, true);
    uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[4] * inv, f[5] * inv, 0, false);
    p1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[6] * inv, f[7] * inv, p1, true);
    reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * 2048ULL)[tid] = make_uint2(p0, p1);
}

// 1-Pass Register-Cached Fused mHC post + pre_norm + optional per-row FP8 quant!
// 320T (5 waves) x 16 cols/thread = 5120 exact -> ZERO intermediate writes/re-reads to `norm_out`!
__global__ void __launch_bounds__(64, 8) mhc_mix_sinkhorn_from_rsqrt_f32_kernel(
    const float* __restrict__ mixes_raw, const float* __restrict__ res_rsqrt,
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    int M, int sinkhorn_iters, float hc_eps) {
    const int m = blockIdx.x * 64 + threadIdx.x;
    if (m >= M) return;
    const float rsq = res_rsqrt[m];
    const float* mr = mixes_raw + static_cast<size_t>(m) * 24;
    const float sp = hc_scale[0], spo = hc_scale[1], sc = hc_scale[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pre_out[static_cast<size_t>(m) * 4 + i] =
            __builtin_amdgcn_rcpf(1.0f + __expf(-(sp * (mr[i] * rsq) + hc_base[i])));
        post_out[static_cast<size_t>(m) * 4 + i] =
            2.0f * __builtin_amdgcn_rcpf(1.0f + __expf(-(spo * (mr[4 + i] * rsq) + hc_base[4 + i])));
    }
    float c[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float rs = hc_eps;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = __expf(sc * (mr[8 + i * 4 + j] * rsq) + hc_base[8 + i * 4 + j]);
            c[i][j] = v; rs += v;
        }
        const float irs = __builtin_amdgcn_rcpf(rs);
#pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j] *= irs;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float ics = __builtin_amdgcn_rcpf(c[0][j] + c[1][j] + c[2][j] + c[3][j] + hc_eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i][j] *= ics;
    }
#pragma unroll 4
    for (int it = 1; it < sinkhorn_iters; ++it) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float irs = __builtin_amdgcn_rcpf(c[i][0] + c[i][1] + c[i][2] + c[i][3] + hc_eps);
#pragma unroll
            for (int j = 0; j < 4; ++j) c[i][j] *= irs;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float ics = __builtin_amdgcn_rcpf(c[0][j] + c[1][j] + c[2][j] + c[3][j] + hc_eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i][j] *= ics;
        }
    }
    float* dst = comb_out + static_cast<size_t>(m) * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[i * 4 + j] = c[i][j];
    }
}

__global__ void __launch_bounds__(320, 2) mhc_post_pre_norm_quant_fp8_kernel(
    const uint16_t* __restrict__ sub, const uint16_t* __restrict__ res_in,
    const float* __restrict__ post, const float* __restrict__ comb,
    const float* __restrict__ pre_next, const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ res_out, uint16_t* __restrict__ norm_out,
    uint8_t* __restrict__ norm_fp8_out, float* __restrict__ norm_fp8_s_out,
    float* __restrict__ res_rsqrt_out,
    int M, int H, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n8 = H >> 3;  // 640
    const BF16x8* sr = reinterpret_cast<const BF16x8*>(sub + static_cast<size_t>(m) * H);
    const BF16x8* r0 = reinterpret_cast<const BF16x8*>(res_in + static_cast<size_t>(m) * 4 * H);
    const BF16x8* r1 = r0 + n8, *r2 = r1 + n8, *r3 = r2 + n8;
    BF16x8* o0 = reinterpret_cast<BF16x8*>(res_out + static_cast<size_t>(m) * 4 * H);
    BF16x8* nr = norm_out ? reinterpret_cast<BF16x8*>(norm_out + static_cast<size_t>(m) * H) : nullptr;
    const float* po = post + static_cast<size_t>(m) * 4;
    const float* cm = comb + static_cast<size_t>(m) * 16;
    const float p0 = po[0], p1 = po[1], p2 = po[2], p3 = po[3];
    const float c00 = cm[0], c01 = cm[1], c02 = cm[2], c03 = cm[3];
    const float c10 = cm[4], c11 = cm[5], c12 = cm[6], c13 = cm[7];
    const float c20 = cm[8], c21 = cm[9], c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];
    const float pr0 = pre_next ? pre_next[static_cast<size_t>(m) * 4 + 0] : 1.0f;
    const float pr1 = pre_next ? pre_next[static_cast<size_t>(m) * 4 + 1] : 0.0f;
    const float pr2 = pre_next ? pre_next[static_cast<size_t>(m) * 4 + 2] : 0.0f;
    const float pr3 = pre_next ? pre_next[static_cast<size_t>(m) * 4 + 3] : 0.0f;

    BF16x8 cb_reg[2];
    float sq = 0.0f;
    float res_sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = it * 320 + tid;
        if (i < n8) {
            const BF16x8 sv = sr[i];
            const BF16x8 v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
            BF16x8 y0, y1, y2, y3, cb;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float s = bf16_to_f32(sv[k]);
                const float rv0 = bf16_to_f32(v0[k]), rv1 = bf16_to_f32(v1[k]);
                const float rv2 = bf16_to_f32(v2[k]), rv3 = bf16_to_f32(v3[k]);
                const uint16_t b0 = f32_to_bf16(p0 * s + c00 * rv0 + c10 * rv1 + c20 * rv2 + c30 * rv3);
                const uint16_t b1 = f32_to_bf16(p1 * s + c01 * rv0 + c11 * rv1 + c21 * rv2 + c31 * rv3);
                const uint16_t b2 = f32_to_bf16(p2 * s + c02 * rv0 + c12 * rv1 + c22 * rv2 + c32 * rv3);
                const uint16_t b3 = f32_to_bf16(p3 * s + c03 * rv0 + c13 * rv1 + c23 * rv2 + c33 * rv3);
                y0[k] = b0; y1[k] = b1; y2[k] = b2; y3[k] = b3;
                const float f0 = bf16_to_f32(b0), f1 = bf16_to_f32(b1);
                const float f2 = bf16_to_f32(b2), f3 = bf16_to_f32(b3);
                if (res_rsqrt_out) {
                    res_sq = fmaf(f0, f0, res_sq); res_sq = fmaf(f1, f1, res_sq);
                    res_sq = fmaf(f2, f2, res_sq); res_sq = fmaf(f3, f3, res_sq);
                }
                const uint16_t c = f32_to_bf16(pr0 * f0 + pr1 * f1 + pr2 * f2 + pr3 * f3);
                cb[k] = c;
                const float cf = bf16_to_f32(c);
                sq = fmaf(cf, cf, sq);
            }
            o0[i] = y0;
            o0[n8 + i] = y1;
            o0[2 * n8 + i] = y2;
            o0[3 * n8 + i] = y3;
            cb_reg[it] = cb;
        }
    }
    __shared__ float sm[5];
    __shared__ float sm_res[5];
    const float ws = wave_sum(sq);
    const float ws_res = res_rsqrt_out ? wave_sum(res_sq) : 0.0f;
    if ((tid & 63) == 0) {
        sm[tid >> 6] = ws;
        sm_res[tid >> 6] = ws_res;
    }
    __syncthreads();
    if (res_rsqrt_out && tid == 0) {
        res_rsqrt_out[m] = rsqrtf((sm_res[0] + sm_res[1] + sm_res[2] + sm_res[3] + sm_res[4]) / static_cast<float>(4 * H) + eps);
    }
    if (!norm_w) {
        if (nr) {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int i = it * 320 + tid;
                if (i < n8) nr[i] = cb_reg[it];
            }
        }
        return;
    }
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4]) / static_cast<float>(H) + eps);
    const BF16x8* nw = reinterpret_cast<const BF16x8*>(norm_w);
    float am = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = it * 320 + tid;
        if (i < n8) {
            const BF16x8 w = nw[i];
            BF16x8 y;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint16_t b = f32_to_bf16(bf16_to_f32(cb_reg[it][k]) * inv * bf16_to_f32(w[k]));
                y[k] = b;
                am = fmaxf(am, fabsf(bf16_to_f32(b)));
            }
            nr[i] = y;
            cb_reg[it] = y;
        }
    }
    if (!norm_fp8_out) return;
    const float wm = wave_max(am);
    if ((tid & 63) == 0) sm[tid >> 6] = wm;
    __syncthreads();
    const float tot = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])), sm[4]);
    const float am_s = fmaxf(tot, 1e-10f);
    if (tid == 0) norm_fp8_s_out[m] = am_s * (1.0f / 240.0f);
    const float qinv = 240.0f / am_s;
    uint2* fp8_r = reinterpret_cast<uint2*>(norm_fp8_out + static_cast<size_t>(m) * H);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = it * 320 + tid;
        if (i < n8) {
            const BF16x8 y = cb_reg[it];
            uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(y[0]) * qinv, bf16_to_f32(y[1]) * qinv, 0, false);
            p0 = __builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(y[2]) * qinv, bf16_to_f32(y[3]) * qinv, p0, true);
            uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(y[4]) * qinv, bf16_to_f32(y[5]) * qinv, 0, false);
            p1 = __builtin_amdgcn_cvt_pk_fp8_f32(bf16_to_f32(y[6]) * qinv, bf16_to_f32(y[7]) * qinv, p1, true);
            fp8_r[i] = make_uint2(p0, p1);
        }
    }
}

}  // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void pack_ocp_fp8_to_fnuz_b32(
    const uint8_t* w_ocp, const uint8_t* s_ue8m0, uint8_t* w_pack_out, float* s_pack_out,
    int N, int K, int K_pad, hipStream_t stream) {
    hipLaunchKernelGGL(
        pack_ocp_fp8_to_fnuz_b32_kernel, dim3(N / 16, K_pad / 128), dim3(256), 0, stream,
        w_ocp, s_ue8m0, w_pack_out, s_pack_out, N, K, K_pad);
}

void pack_ocp_wo_a_to_fnuz_b32(
    const uint8_t* w_ocp, const uint8_t* s_ue8m0, uint8_t* w_pack_out, float* s_pack_out, hipStream_t stream) {
    // 2 groups x [1024, 4096] -> exact same per-group [64(n16), 32(k128), 2048B] layout as pack_ocp_fp8_to_fnuz_b32!
    pack_ocp_fp8_to_fnuz_b32(w_ocp, s_ue8m0, w_pack_out, s_pack_out, 2048, 4096, 4096, stream);
}


void dequant_fnuz_b32_pack_to_bf16(
    const uint8_t* w_pack, const float* s_pack, uint16_t* out_bf16,
    int N, int K, int K_pad, hipStream_t stream) {
    hipLaunchKernelGGL(dequant_fnuz_b32_pack_to_bf16_kernel, dim3((K + 127) / 128, (N + 15) / 16),
                       dim3(256), 0, stream, w_pack, s_pack, out_bf16, N, K, K_pad);
}

void requant_ocp_b32_to_per_row_fp8(
    const uint8_t* w_ocp, const uint8_t* s_ue8m0, uint8_t* w_row_fp8, float* s_row_f32,
    int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        requant_ocp_b32_to_per_row_fp8_kernel, dim3(N), dim3(256), 0, stream,
        w_ocp, s_ue8m0, w_row_fp8, s_row_f32, N, K);
}

void prefill_qkv_split_norm_rope_store_v4(
    const uint16_t* qkv_in, const uint16_t* q_norm_w, const uint16_t* kv_norm_w,
    const float* freqs_real, const int32_t* positions, const int32_t* slots,
    uint16_t* q_lora_bf16_out, uint8_t* q_lora_fp8_out, float* q_lora_fp8_s_out,
    uint8_t* swa_kv_cache, int M, int QR, int D, int page_size, int page_stride, float eps,
    hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        prefill_qkv_split_norm_rope_store_v4_kernel, dim3(M), dim3(320), 0, stream,
        qkv_in, q_norm_w, kv_norm_w, freqs_real, positions, slots,
        q_lora_bf16_out, q_lora_fp8_out, q_lora_fp8_s_out,
        swa_kv_cache, M, QR, D, page_size, page_stride, eps);
}

void clamped_swiglu_to_fp8(
    const uint16_t* gate_up, uint8_t* out_fp8, float* out_scale,
    int M, int I, float limit, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        clamped_swiglu_to_fp8_kernel, dim3(M), dim3(256), 0, stream,
        gate_up, out_fp8, out_scale, M, I, limit);
}

void inv_rope_and_quant_woa_fp8(
    const uint16_t* attn_out, const float* freqs_real, const int32_t* positions,
    uint8_t* g0_fp8, float* g0_s, uint8_t* g1_fp8, float* g1_s,
    int M, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        inv_rope_and_quant_woa_fp8_kernel, dim3(M, 2), dim3(256), 0, stream,
        attn_out, freqs_real, positions, g0_fp8, g0_s, g1_fp8, g1_s, M);
}

void concat_quant_2x1024_to_fp8(
    const uint16_t* z0, const uint16_t* z1,
    uint8_t* out_fp8, float* out_scale, int M, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        concat_quant_2x1024_to_fp8_kernel, dim3(M), dim3(256), 0, stream,
        z0, z1, out_fp8, out_scale, M);
}

void mhc_post_pre_norm_quant_fp8(
    const uint16_t* sub_out, const uint16_t* res_in,
    const float* post, const float* comb,
    const float* pre_next, const uint16_t* norm_w,
    uint16_t* res_out, uint16_t* norm_out,
    uint8_t* norm_fp8_out, float* norm_fp8_s_out,
    int M, int H, float eps, hipStream_t stream,
    float* res_rsqrt_out) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        mhc_post_pre_norm_quant_fp8_kernel, dim3(M), dim3(320), 0, stream,
        sub_out, res_in, post, comb, pre_next, norm_w,
        res_out, norm_out, norm_fp8_out, norm_fp8_s_out, res_rsqrt_out, M, H, eps);
}

void mhc_mix_sinkhorn_from_rsqrt_f32(
    const float* mixes_raw, const float* res_rsqrt,
    const float* hc_scale, const float* hc_base,
    float* pre_out, float* post_out, float* comb_out,
    int M, int sinkhorn_iters, float hc_eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        mhc_mix_sinkhorn_from_rsqrt_f32_kernel, dim3((M + 63) / 64), dim3(64), 0, stream,
        mixes_raw, res_rsqrt, hc_scale, hc_base, pre_out, post_out, comb_out, M, sinkhorn_iters, hc_eps);
}


void pack_bf16_mfma(const uint16_t* w_bf16, uint16_t* w_pack_out, int N, int K, hipStream_t stream) {
    hipLaunchKernelGGL(pack_bf16_mfma_kernel, dim3(N / 16, K / 64), dim3(256), 0, stream, w_bf16, w_pack_out, N, K);
}

void pack_hc_fn_f32_to_bf16(const float* hc_fn_f32, uint16_t* hc_fn_bf16_pack, hipStream_t stream) {
    hipLaunchKernelGGL(pack_hc_fn_f32_to_bf16_kernel, dim3(20, 2, 16), dim3(256), 0, stream, hc_fn_f32, hc_fn_bf16_pack);
}

void pack_markov_w2_bf16(const uint16_t* w2_bf16, uint16_t* w2_pack_out, int width, hipStream_t stream) {
    int n_tiles16 = (width + 15) / 16;
    hipLaunchKernelGGL(pack_markov_w2_bf16_kernel, dim3(n_tiles16), dim3(256), 0, stream, w2_bf16, w2_pack_out, width);
}

void pack_lm_head_w8a16(
    const uint16_t* w_bf16, uint8_t* w_i8_pack_out, float* meta_out, int N, hipStream_t stream) {
    int n_pad = ((N + 63) / 64) * 64;
    hipLaunchKernelGGL(pack_lm_head_w8a16_kernel, dim3(n_pad), dim3(256), 0, stream, w_bf16, w_i8_pack_out, meta_out, N);
}

void rmsnorm_bf16_f32w(
    const uint16_t* x, const void* w, bool w_is_f32, uint16_t* out, int M, int H, float eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(rmsnorm_bf16_f32w_kernel, dim3(M), dim3(256), 0, stream, x, w, w_is_f32 ? 1 : 0, out, M, H, eps);
}

void apply_rope_interleaved_bf16(
    uint16_t* x, int stride_elems, int n_heads, int head_dim, int rope_dim,
    const float* freqs_real, const int32_t* positions, int M, bool inverse, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        apply_rope_interleaved_bf16_kernel, dim3(M, n_heads), dim3(rope_dim / 2), 0, stream,
        x, stride_elems, n_heads, head_dim, rope_dim, freqs_real, positions, M, inverse ? 1 : 0);
}

void store_kv_v4_bf16(
    const uint16_t* kv_bf16, const int32_t* slots, uint8_t* kv_cache,
    int M, int page_size, int page_stride, bool fake_quant_fp4_e4m3, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        store_kv_v4_bf16_kernel, dim3(M), dim3(256), 0, stream,
        kv_bf16, slots, kv_cache, M, page_size, page_stride, fake_quant_fp4_e4m3 ? 1 : 0);
}

void store_index_k_fp4_bf16(
    const uint16_t* k_bf16, const int32_t* slots, uint8_t* index_k_cache,
    int M, int idx_page_size, int idx_page_stride, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        store_index_k_fp4_bf16_kernel, dim3(M), dim3(64), 0, stream,
        k_bf16, slots, index_k_cache, M, idx_page_size, idx_page_stride);
}


void mhc_scale_mixes_by_rsqrt(
    const uint16_t* x_hc, float* mixes_raw, int M, int hc_dim, float norm_eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        mhc_scale_mixes_by_rsqrt_kernel, dim3(M), dim3(256), 0, stream, x_hc, mixes_raw, M, hc_dim, norm_eps);
}
void mhc_scale_mixes_bf16_to_f32_rsqrt(
    const uint16_t* x_hc, const uint16_t* mixes_bf16, float* mixes_f32_out,
    int M, int hc_dim, float norm_eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        mhc_scale_mixes_bf16_to_f32_rsqrt_kernel, dim3(M), dim3(256), 0, stream,
        x_hc, mixes_bf16, mixes_f32_out, M, hc_dim, norm_eps);
}

void mhc_mix_sinkhorn_f32(
    const float* mixes_raw, const float* hc_scale, const float* hc_base,
    float* pre_out, float* post_out, float* comb_out,
    int M, int sinkhorn_iters, float hc_eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        mhc_mix_sinkhorn_f32_kernel, dim3((M + 63) / 64), dim3(64), 0, stream,
        mixes_raw, hc_scale, hc_base, pre_out, post_out, comb_out, M, sinkhorn_iters, hc_eps);
}

void mhc_pre_norm_bf16(
    const uint16_t* x_hc, const float* pre, const uint16_t* norm_w,
    uint16_t* out, int M, int H, float eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(mhc_pre_norm_bf16_kernel, dim3(M), dim3(256), 0, stream, x_hc, pre, norm_w, out, M, H, eps);
}

void mhc_post_bf16(
    const uint16_t* sub_out, const uint16_t* res_in,
    const float* post, const float* comb, uint16_t* res_out, int M, int H, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(mhc_post_bf16_kernel, dim3(M), dim3(256), 0, stream, sub_out, res_in, post, comb, res_out, M, H);
}

void mhc_stream_mean_bf16(const uint16_t* x_hc, uint16_t* out, int M, int H, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(mhc_stream_mean_bf16_kernel, dim3(M), dim3(256), 0, stream, x_hc, out, M, H);
}

void expand_hc4_bf16(const uint16_t* in, uint16_t* out_hc, int M, int H, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(expand_hc4_bf16_kernel, dim3(M), dim3(256), 0, stream, in, out_hc, M, H);
}

void dsv41_router_topk_vl(
    const float* logits, const float* bias_text, const float* bias_vl,
    const int32_t* input_ids, int32_t image_token_id,
    int32_t* out_ids, float* out_tw, float route_scale, int M, int E, int topk, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        dsv41_router_topk_vl_kernel, dim3(M), dim3(64), 0, stream,
        logits, bias_text, bias_vl, input_ids, image_token_id, out_ids, out_tw, route_scale, M, E, topk);
}

void dequant_mxfp4_to_bf16(
    const uint8_t* w_fp4, const uint8_t* s_ue8m0, uint16_t* out_bf16, int N, int K, hipStream_t stream) {
    hipLaunchKernelGGL(dequant_mxfp4_to_bf16_kernel, dim3(K / 32, N), dim3(16), 0, stream, w_fp4, s_ue8m0, out_bf16, N, K);
}

void dequant_preshuffled_w13_to_bf16(
    const uint8_t* w13_p_expert, uint16_t* out_bf16, hipStream_t stream) {
    hipLaunchKernelGGL(dequant_preshuffled_w13_to_bf16_kernel, dim3(kExpertH / 128, kExpertI / 16),
                       dim3(128), 0, stream, w13_p_expert, out_bf16);
}

void dequant_preshuffled_w2_to_bf16(
    const uint8_t* w2_p_expert, uint16_t* out_bf16, hipStream_t stream) {
    hipLaunchKernelGGL(dequant_preshuffled_w2_to_bf16_kernel, dim3((kExpertI + 127) / 128, kExpertH / 32),
                       dim3(128), 0, stream, w2_p_expert, out_bf16);
}

void clamped_swiglu_bf16(
    const uint16_t* gate_up, const uint16_t* up_opt, const float* tw_opt,
    uint16_t* out, int M, int I, float limit, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(clamped_swiglu_bf16_kernel, dim3(M), dim3(256), 0, stream, gate_up, up_opt, tw_opt, out, M, I, limit);
}

void scatter_add_bf16_to_f32(
    const uint16_t* src, const int32_t* tok_idx, float* dst_f32, int rows, int H, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(scatter_add_bf16_to_f32_kernel, dim3(rows), dim3(256), 0, stream, src, tok_idx, dst_f32, rows, H);
}

void add_f32_bf16_to_bf16(
    const float* acc_f32, const uint16_t* add_bf16, uint16_t* out_bf16, int total_elems, hipStream_t stream) {
    if (total_elems <= 0) return;
    hipLaunchKernelGGL(add_f32_bf16_to_bf16_kernel, dim3((total_elems + 255) / 256), dim3(256), 0, stream,
                       acc_f32, add_bf16, out_bf16, total_elems);
}

void vision_apply_2d_rope_bf16(
    uint16_t* q, uint16_t* k, const float* cos_tbl, const float* sin_tbl,
    int N, int n_heads, int head_dim, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(vision_apply_2d_rope_bf16_kernel, dim3(N, n_heads), dim3(head_dim / 2), 0, stream,
                       q, k, cos_tbl, sin_tbl, N, n_heads, head_dim);
}

void vision_bidirectional_attn_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int N, int n_heads, int head_dim, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(vision_bidirectional_attn_bf16_kernel, dim3(N, n_heads), dim3(head_dim), 0, stream,
                       q, k, v, out, N, n_heads, head_dim);
}

void vision_unfold_3x3_bf16(
    const uint16_t* in_nhwc, uint16_t* out_unfold, int n_vit_h, int n_vit_w, int dim, int ds, hipStream_t stream) {
    int n_tok = ((n_vit_h + ds - 1) / ds) * ((n_vit_w + ds - 1) / ds);
    if (n_tok <= 0) return;
    hipLaunchKernelGGL(vision_unfold_3x3_bf16_kernel, dim3(n_tok), dim3(256), 0, stream,
                       in_nhwc, out_unfold, n_vit_h, n_vit_w, dim, ds);
}

void gelu_bias_bf16(uint16_t* x, const uint16_t* bias, int M, int D, hipStream_t stream) {
    int tot = M * D;
    if (tot <= 0) return;
    hipLaunchKernelGGL(gelu_bias_bf16_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream, x, bias, M, D);
}

void add_bias_bf16(uint16_t* x, const uint16_t* bias, int M, int D, hipStream_t stream) {
    int tot = M * D;
    if (tot <= 0) return;
    hipLaunchKernelGGL(add_bias_bf16_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream, x, bias, M, D);
}

void vision_swiglu_bf16(const uint16_t* gate_up, uint16_t* out, int M, int inter_dim, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(vision_swiglu_bf16_kernel, dim3(M), dim3(256), 0, stream, gate_up, out, M, inter_dim);
}

void scatter_vision_span_bf16(
    uint16_t* h_tokens, int span_start, const int8_t* types, int span_len,
    const uint16_t* img_start_w, const uint16_t* img_end_w, const uint16_t* img_nl_w,
    const uint16_t* aligned_img, int H, hipStream_t stream) {
    if (span_len <= 0) return;
    // Compute running image row index on host for the tiny span (<= 1024 tokens)
    int32_t* d_idx = nullptr;
    int8_t* d_types = nullptr;
    (void)hipMalloc(&d_idx, static_cast<size_t>(span_len) * sizeof(int32_t));
    (void)hipMalloc(&d_types, static_cast<size_t>(span_len) * sizeof(int8_t));
    // `types` is host pointer here! Compute running index directly
    int32_t host_idx[1024];
    int run = 0;
    int cap = span_len < 1024 ? span_len : 1024;
    for (int k = 0; k < cap; ++k) {
        host_idx[k] = (types[k] == 1) ? run++ : 0;
    }
    (void)hipMemcpyAsync(d_types, types, static_cast<size_t>(cap), hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_idx, host_idx, static_cast<size_t>(cap) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    hipLaunchKernelGGL(scatter_vision_span_bf16_kernel, dim3(cap), dim3(256), 0, stream,
                       h_tokens, span_start, d_types, d_idx, cap, img_start_w, img_end_w, img_nl_w, aligned_img, H);
    (void)hipStreamSynchronize(stream);
    (void)hipFree(d_idx);
    (void)hipFree(d_types);
}

void engram_gate_bf16(
    const uint16_t* x_hc, const uint16_t* kv, const uint16_t* q_weight, const uint16_t* k_weight,
    const int32_t* input_ids, int32_t image_token_id, uint16_t* out_hc, int M, int H, float eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(engram_gate_bf16_kernel, dim3(M, 4), dim3(256), 0, stream,
                       x_hc, kv, q_weight, k_weight, input_ids, image_token_id, out_hc, M, H, eps);
}

void build_swa_indices_i32(
    const int32_t* req_slots, const int32_t* positions, const int32_t* req_to_token,
    int32_t* out_indices, int M, int K1, int window_size, int req_stride, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(build_swa_indices_i32_kernel, dim3(M), dim3(128), 0, stream,
                       req_slots, positions, req_to_token, out_indices, M, K1, window_size, req_stride);
}

void c2_prefill_pool_store(
    const uint16_t* kv_bf16, const uint16_t* score_bf16, const float* norm_w_f32,
    const int32_t* positions, const int32_t* req_ids, float* state_kv_score,
    uint16_t* out_latent_bf16, int32_t* out_valid_mask, int M, int ring_size, float eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(c2_prefill_pool_store_kernel, dim3(M), dim3(256), 0, stream,
                       kv_bf16, score_bf16, positions, req_ids, state_kv_score, out_valid_mask, M, ring_size);
    hipLaunchKernelGGL(c2_prefill_pool_odd_kernel, dim3(M), dim3(256), 0, stream,
                       kv_bf16, score_bf16, norm_w_f32, positions, req_ids, state_kv_score,
                       out_latent_bf16, M, ring_size, eps);
}

void c2_prefill_pool_fast(
    const uint16_t* kv_score_interleaved, const float* norm_w_f32,
    const int32_t* positions, const int32_t* req_ids, float* state_kv_score,
    uint16_t* out_latent_bf16, int32_t* out_valid_mask, int M, int ring_size, float eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        c2_prefill_pool_fast_kernel, dim3(M), dim3(256), 0, stream,
        kv_score_interleaved, norm_w_f32, positions, req_ids, state_kv_score,
        out_latent_bf16, out_valid_mask, M, ring_size, eps);
}

void rad_prefill_q_rope_fq4_bf16(
    uint16_t* q_bf16, const float* freqs_real, const int32_t* positions,
    int M, int max_pos, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        rad_prefill_q_rope_fq4_bf16_kernel, dim3(M, 32), dim3(128), 0, stream,
        q_bf16, freqs_real, positions, M, max_pos);
}

void scale_bf16_inplace(uint16_t* x, int n, float scale, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(scale_bf16_inplace_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, x, n, scale);
}

void mhc_post_pre_norm_bf16(
    const uint16_t* sub_out, const uint16_t* res_in,
    const float* post, const float* comb,
    const float* pre_next, const uint16_t* norm_w,
    uint16_t* res_out, uint16_t* norm_out,
    int M, int H, float eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        mhc_post_pre_norm_bf16_kernel, dim3(M), dim3(256), 0, stream,
        sub_out, res_in, post, comb, pre_next, norm_w, res_out, norm_out, M, H, eps);
}

void mhc_rsqrt_sinkhorn_f32(
    const uint16_t* x_hc, const float* mixes_raw,
    const float* hc_scale, const float* hc_base,
    float* pre_out, float* post_out, float* comb_out,
    int M, int hc_dim, int sinkhorn_iters, float norm_eps, float hc_eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        mhc_rsqrt_sinkhorn_f32_kernel, dim3(M), dim3(256), 0, stream,
        x_hc, mixes_raw, hc_scale, hc_base, pre_out, post_out, comb_out,
        M, hc_dim, sinkhorn_iters, norm_eps, hc_eps);
}

void build_dspark_draft_swa_indices_i32(
    const int32_t* req_slots, const int32_t* anchor_pos, const int32_t* draft_slots,
    const int32_t* req_to_token, int32_t* out_indices,
    int B, int block_size, int K1, int window_size, int req_stride, hipStream_t stream) {
    if (B <= 0 || block_size <= 0) return;
    hipLaunchKernelGGL(build_dspark_draft_swa_indices_i32_kernel, dim3(B * block_size), dim3(128), 0, stream,
                       req_slots, anchor_pos, draft_slots, req_to_token, out_indices,
                       B, block_size, K1, window_size, req_stride);
}


void residual_add_bf16(uint16_t* dst, const uint16_t* src, int n, hipStream_t stream) {
    if (n <= 0) return;
    const int work = (n + 7) >> 3;
    hipLaunchKernelGGL(residual_add_bf16_kernel, dim3((work + 255) / 256), dim3(256), 0, stream, dst, src, n);
}

void fp32_to_bf16(const float* src, uint16_t* dst, int n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(fp32_to_bf16_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, src, dst, n);
}


void embed_lookup_shard_bf16(
    const int32_t* ids, const uint16_t* w_shard, uint16_t* out,
    int M, int H, int vocab_start, int vocab_end, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(embed_lookup_shard_bf16_kernel, dim3(M), dim3(256), 0, stream,
                       ids, w_shard, out, M, H, vocab_start, vocab_end);
}

void p2p_allreduce_bf16_tp4(
    uint16_t* const peer_ptrs[4], uint16_t* out_local, int total_elems, hipStream_t stream) {
    if (total_elems <= 0) return;
    const int work = (total_elems + 7) >> 3;
    const int blocks = (work + 255) / 256;
    hipLaunchKernelGGL(
        p2p_allreduce_bf16_tp4_kernel, dim3(blocks < 1216 ? blocks : 1216), dim3(256), 0, stream,
        peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3], out_local, total_elems);
}


void xgmi_allreduce_bf16_tp4_prefill(
    uint16_t* const in_ptrs[4], uint16_t* const out_ptrs[4],
    uint32_t* const flg_ptrs[4], int rank, int total_elems, uint32_t epoch, hipStream_t stream) {
    if (total_elems <= 0) return;
    const int slice0 = (total_elems / 4) & ~7;
    const int len = (rank == 3) ? (total_elems - 3 * slice0) : slice0;
    const int blocks = std::max(1, std::min(304, (((len + 7) >> 3) + 255) / 256));
    hipLaunchKernelGGL(
        xgmi_allreduce_bf16_tp4_prefill_kernel, dim3(blocks), dim3(256), 0, stream,
        in_ptrs[0], in_ptrs[1], in_ptrs[2], in_ptrs[3],
        out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3],
        flg_ptrs[0], flg_ptrs[1], flg_ptrs[2], flg_ptrs[3], rank, total_elems, epoch);
}

void xgmi_allgather_i32_tp4_prefill(
    int32_t* const idx_ptrs[4], int32_t* const cand_ptrs[4],
    uint32_t* const flg_ptrs[4], int rank, int M, int slice_m,
    int idx_cols, int cand_cols, uint32_t epoch, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        xgmi_allgather_i32_tp4_prefill_kernel, dim3(64), dim3(256), 0, stream,
        idx_ptrs[0], idx_ptrs[1], idx_ptrs[2], idx_ptrs[3],
        cand_ptrs ? cand_ptrs[0] : nullptr, cand_ptrs ? cand_ptrs[1] : nullptr,
        cand_ptrs ? cand_ptrs[2] : nullptr, cand_ptrs ? cand_ptrs[3] : nullptr,
        flg_ptrs[0], flg_ptrs[1], flg_ptrs[2], flg_ptrs[3],
        rank, M, slice_m, idx_cols, cand_cols, epoch);
}

void gather_rows_bf16(
    const uint16_t* src, const int32_t* indices, uint16_t* out, int rows, int H, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(gather_rows_bf16_kernel, dim3(rows), dim3(256), 0, stream, src, indices, out, rows, H);
}

void p2p_allreduce_bf16_tp8(
    uint16_t* const peer_ptrs[8], uint16_t* out_local, int total_elems, hipStream_t stream) {
    if (total_elems <= 0) return;
    hipLaunchKernelGGL(
        p2p_allreduce_bf16_tp8_kernel, dim3((total_elems + 255) / 256), dim3(256), 0, stream,
        peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
        peer_ptrs[4], peer_ptrs[5], peer_ptrs[6], peer_ptrs[7], out_local, total_elems);
}

void copy_strided_rows_bf16(
    const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int rows, int width, hipStream_t stream) {
    if (rows <= 0 || width <= 0) return;
    hipLaunchKernelGGL(
        copy_strided_rows_bf16_kernel, dim3(rows), dim3(256), 0, stream,
        src, src_stride, dst, dst_stride, rows, width);
}


void dspark_cat3_copy_bf16(
    const uint16_t* src_row_mean, uint16_t* dst_3x, int slot_idx, int M, int H, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(dspark_cat3_copy_bf16_kernel, dim3(M), dim3(256), 0, stream, src_row_mean, dst_3x, slot_idx, M, H);
}

void fill_i32(int32_t* dst, int32_t val, int n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(fill_i32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, dst, val, n);
}


void build_prefill_comp_indices_short(
    const int32_t* req_slots, const int32_t* positions, const int32_t* req_to_token,
    int32_t* out_indices, int M, int topk, int ratio, int req_stride, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        build_prefill_comp_indices_short_kernel, dim3(M), dim3(256), 0, stream,
        req_slots, positions, req_to_token, out_indices, M, topk, ratio, req_stride);
}

__global__ void __launch_bounds__(256, 4) shard_argmax_bf16_rows_kernel(
    const uint16_t* __restrict__ logits, int M, int shard_rows, int vocab_start,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const uint16_t* lr = logits + static_cast<size_t>(row) * shard_rows;
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    const int n8 = shard_rows >> 3;
    const BF16x8* l8 = reinterpret_cast<const BF16x8*>(lr);
    for (int i = tid; i < n8; i += blockDim.x) {
        const BF16x8 v = l8[i];
        const int base = vocab_start + (i << 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float fv = bf16_to_f32(v[k]);
            const int gid = base + k;
            if (fv > best_v || (fv == best_v && gid < best_i) || isnan(fv)) {
                if (!isnan(best_v) || (isnan(fv) && gid < best_i)) {
                    best_v = fv;
                    best_i = gid;
                }
            }
        }
    }
    for (int j = (n8 << 3) + tid; j < shard_rows; j += blockDim.x) {
        const float fv = bf16_to_f32(lr[j]);
        const int gid = vocab_start + j;
        if (fv > best_v || (fv == best_v && gid < best_i) || isnan(fv)) {
            if (!isnan(best_v) || (isnan(fv) && gid < best_i)) {
                best_v = fv;
                best_i = gid;
            }
        }
    }
    auto better = [](float a, int ia, float b, int ib) {
        if (isnan(a) != isnan(b)) return isnan(a);
        if (a != b) return a > b;
        return ia < ib;
    };
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(best_v, o, 64);
        const int oi = __shfl_xor(best_i, o, 64);
        if (better(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[4];
    __shared__ int sm_i[4];
    if ((tid & 63) == 0) { sm_v[tid >> 6] = best_v; sm_i[tid >> 6] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0]; int bi = sm_i[0];
        for (int w = 1; w < 4; ++w) {
            if (better(sm_v[w], sm_i[w], bv, bi)) { bv = sm_v[w]; bi = sm_i[w]; }
        }
        out_val[row] = bv;
        out_idx[row] = bi;
    }
}

void shard_argmax_bf16_rows(
    const uint16_t* logits_bf16, int M, int shard_rows, int vocab_start,
    float* out_val, int32_t* out_idx, hipStream_t stream) {
    if (M <= 0 || shard_rows <= 0) return;
    hipLaunchKernelGGL(
        shard_argmax_bf16_rows_kernel, dim3(M), dim3(256), 0, stream,
        logits_bf16, M, shard_rows, vocab_start, out_val, out_idx);
}

__global__ void __launch_bounds__(64, 4) compute_engram_hashes_batch_kernel(
    const int32_t* __restrict__ verify_ids, const int32_t* __restrict__ verify_pos,
    const int32_t* __restrict__ engram_hist_b4,
    const int32_t* __restrict__ token_map, const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ primes, const int64_t* __restrict__ offsets,
    int64_t* __restrict__ out_l0, int64_t* __restrict__ out_l1,
    int B, int W, int vocab_size, int pad_token_id, int pad_comp_id, int image_token_id) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= B * W) return;
    const int b = row / W;
    const int j = row - b * W;
    const int base = b * W;
    const int32_t* hb = engram_hist_b4 + static_cast<size_t>(b) * 4;
    int32_t hist[3];
    if (j == 0) {
        hist[0] = hb[0]; hist[1] = hb[1]; hist[2] = hb[2];
    } else if (j == 1) {
        hist[0] = hb[1]; hist[1] = hb[2]; hist[2] = verify_ids[base + 0];
    } else if (j == 2) {
        hist[0] = hb[2]; hist[1] = verify_ids[base + 0]; hist[2] = verify_ids[base + 1];
    } else {
        hist[0] = verify_ids[base + j - 3];
        hist[1] = verify_ids[base + j - 2];
        hist[2] = verify_ids[base + j - 1];
    }
    constexpr int N = 4, NH = 8, C = 24;
    const int32_t tok = verify_ids[row];
    const int32_t pos = verify_pos[row];
    int32_t raw[4] = {
        tok,
        (pos >= 1) ? hist[2] : pad_token_id,
        (pos >= 2) ? hist[1] : pad_token_id,
        (pos >= 3) ? hist[0] : pad_token_id
    };
    int32_t comp[4];
    bool blocked = false;
#pragma unroll
    for (int s = 0; s < N; ++s) {
        if (pos < s || raw[s] == image_token_id || raw[s] < 0 || raw[s] >= vocab_size) blocked = true;
        comp[s] = blocked ? pad_comp_id : token_map[raw[s]];
    }
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int64_t* mult = multipliers + l * N;
        const int64_t* prm = primes + l * C;
        const int64_t* off = offsets + l * C;
        int64_t* dst = ((l == 0) ? out_l0 : out_l1) + static_cast<size_t>(row) * C;
        int64_t rolling = static_cast<int64_t>(comp[0]) * mult[0];
#pragma unroll
        for (int i = 1; i < N; ++i) {
            rolling ^= static_cast<int64_t>(comp[i]) * mult[i];
            const int cbase = (i - 1) * NH;
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const int64_t p = prm[cbase + h];
                int64_t rem = rolling % p;
                if (rem < 0) rem += p;
                dst[cbase + h] = rem + off[cbase + h];
            }
        }
    }
}

void compute_engram_hashes_batch(
    const int32_t* verify_ids, const int32_t* verify_pos, const int32_t* engram_hist_b4,
    const int32_t* token_map, const int64_t* multipliers, const int64_t* primes, const int64_t* offsets,
    int64_t* out_l0, int64_t* out_l1,
    int B, int W, int vocab_size, int pad_token_id, int pad_comp_id, int image_token_id,
    hipStream_t stream) {
    const int total = B * W;
    if (total <= 0) return;
    hipLaunchKernelGGL(
        compute_engram_hashes_batch_kernel, dim3((total + 63) / 64), dim3(64), 0, stream,
        verify_ids, verify_pos, engram_hist_b4, token_map, multipliers, primes, offsets,
        out_l0, out_l1, B, W, vocab_size, pad_token_id, pad_comp_id, image_token_id);
}


}  // namespace laminar::dsv41::ops
