// SPDX-License-Identifier: Apache-2.0
// Fused QKV split + NeoX partial/full RoPE (head_dim=192) + asymmetric K(192)/V(128) KV cache store
// for MiMo-V2.6 on gfx942 (supports both full-attention and sliding-window KV pools, TP4 and TP8).
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "megakernel_model_spec.cuh"

namespace mimo_rope_kv {

constexpr int HEAD_DIM = SPEC_HEAD_DIM;  // 192
constexpr int V_DIM = SPEC_VHEAD;        // 128

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// One block per token m (256 threads): handles Q (num_q_heads * 192), K (num_kv_heads * 192),
// and V (num_kv_heads * 128) with NeoX RoPE on the first rotary_dim channels of Q and K.
__device__ __forceinline__ float load_cs(const void* cs, int64_t idx, int is_bf16) {
  return is_bf16 ? bf2f(reinterpret_cast<const uint16_t*>(cs)[idx])
                 : reinterpret_cast<const float*>(cs)[idx];
}

// One block per token m (256 threads): handles Q (num_q_heads * 192), K (num_kv_heads * 192),
// and V (num_kv_heads * 128) with NeoX RoPE on the first rotary_dim channels of Q and K.
__global__ void __launch_bounds__(256, 4) mimo_rope_kv_kernel(
    const uint16_t* __restrict__ qkv,           // [M, q_size + k_size + v_size] bf16
    const int64_t* __restrict__ positions,      // [M] int64
    const void* __restrict__ cos_sin_cache,     // [max_pos, rotary_dim] bf16 or fp32
    const int64_t* __restrict__ locations,      // [M] int64 KV slot (< 0 skips write)
    uint16_t* __restrict__ q_out,               // [M, q_size] bf16
    uint16_t* __restrict__ k_cache,             // [num_slots, num_kv_heads, 192] bf16
    uint16_t* __restrict__ v_cache,             // [num_slots, num_kv_heads, 128] bf16
    int M,
    int num_q_heads,
    int num_kv_heads,
    int rotary_dim,
    int64_t k_stride0,
    int64_t v_stride0,
    float v_scale,
    int cos_sin_bf16) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;

  const int q_size = num_q_heads * HEAD_DIM;
  const int k_size = num_kv_heads * HEAD_DIM;
  const int v_size = num_kv_heads * V_DIM;
  const int qkv_stride = q_size + k_size + v_size;
  const int half_rot = rotary_dim >> 1;

  const uint16_t* row_qkv = qkv + (size_t)m * qkv_stride;
  uint16_t* row_qout = q_out + (size_t)m * q_size;
  const int64_t pos = positions[m];
  const int64_t cs_base = pos * (int64_t)rotary_dim;
  const int64_t loc = locations[m];

  // Hoist per-token cos/sin into LDS once (eliminates 18x redundant global reads per token!)
  __shared__ float sm_c[64], sm_s[64];
  if (tid < half_rot) {
    sm_c[tid] = load_cs(cos_sin_cache, cs_base + tid, cos_sin_bf16);
    sm_s[tid] = load_cs(cos_sin_cache, cs_base + half_rot + tid, cos_sin_bf16);
  }
  __syncthreads();

  // Fast 128-bit vectorized path for MiMo-V2.6 (HEAD_DIM=192, rotary_dim=64, half_rot=32, tail_dim=128)
  if (rotary_dim == 64 && HEAD_DIM == 192) {
    // 1. Q rotated [0..64): 16 heads * 32 pairs = 512 pairs -> 256 threads * 2 pairs (each thread does 4 pairs via uint2/bf16x2?
    // Actually 16 heads * 8 vec4 (each vec4 = 4 bf16 pairs) = 128 vec4 -> 128 threads do 64-bit loads/stores!
    // Better: 16 heads * (32/4 = 8) = 128 work items for rotated part, AND 16 heads * (128/8 = 16) = 256 work items for tail!
    // Let all 256 threads do the 128-bit tail copy first (exact 1x 128-bit load+store per thread for 16 heads!),
    // then first 128 threads (or 256 threads with 2 elems/thread) do the rotated part with 64-bit loads/stores!
    const int tail_vecs = num_q_heads * 16;  // 16 * 16 = 256 (each uint4 = 8 bf16)
    for (int idx = tid; idx < tail_vecs; idx += 256) {
      const int h = idx >> 4;
      const int v8 = idx & 15;
      const int off = h * 192 + 64 + (v8 << 3);
      *reinterpret_cast<uint4*>(row_qout + off) = *reinterpret_cast<const uint4*>(row_qkv + off);
    }
    // Rotated Q: 4 bf16 per thread (uint2 = 64-bit coalesced!) -> 8 threads/head * num_q_heads = 128 threads
    const int rot_vecs = num_q_heads * 8;
    for (int idx = tid; idx < rot_vecs; idx += 256) {
      const int h = idx >> 3;
      const int d4 = (idx & 7) << 2;  // 0, 4, ..., 28
      const int base = h * 192 + d4;
      const uint2 ux = *reinterpret_cast<const uint2*>(row_qkv + base);
      const uint2 uy = *reinterpret_cast<const uint2*>(row_qkv + base + 32);
      const float x0 = bf2f(ux.x & 0xffffu), x1 = bf2f(ux.x >> 16);
      const float x2 = bf2f(ux.y & 0xffffu), x3 = bf2f(ux.y >> 16);
      const float y0 = bf2f(uy.x & 0xffffu), y1 = bf2f(uy.x >> 16);
      const float y2 = bf2f(uy.y & 0xffffu), y3 = bf2f(uy.y >> 16);
      const float c0 = sm_c[d4 + 0], c1 = sm_c[d4 + 1], c2 = sm_c[d4 + 2], c3 = sm_c[d4 + 3];
      const float s0 = sm_s[d4 + 0], s1 = sm_s[d4 + 1], s2 = sm_s[d4 + 2], s3 = sm_s[d4 + 3];
      uint2 ox, oy;
      ox.x = (uint32_t)f2bf(x0 * c0 - y0 * s0) | ((uint32_t)f2bf(x1 * c1 - y1 * s1) << 16);
      ox.y = (uint32_t)f2bf(x2 * c2 - y2 * s2) | ((uint32_t)f2bf(x3 * c3 - y3 * s3) << 16);
      oy.x = (uint32_t)f2bf(y0 * c0 + x0 * s0) | ((uint32_t)f2bf(y1 * c1 + x1 * s1) << 16);
      oy.y = (uint32_t)f2bf(y2 * c2 + x2 * s2) | ((uint32_t)f2bf(y3 * c3 + x3 * s3) << 16);
      *reinterpret_cast<uint2*>(row_qout + base) = ox;
      *reinterpret_cast<uint2*>(row_qout + base + 32) = oy;
    }
    // 2. K + V store (128-bit coalesced!)
    if (loc >= 0) {
      const uint16_t* row_k = row_qkv + q_size;
      uint16_t* dst_k = k_cache + loc * k_stride0;
      const int k_tail_vecs = num_kv_heads * 16;  // 16 or 32
      if (tid < k_tail_vecs) {
        const int h = tid >> 4;
        const int v8 = tid & 15;
        const int off = h * 192 + 64 + (v8 << 3);
        *reinterpret_cast<uint4*>(dst_k + off) = *reinterpret_cast<const uint4*>(row_k + off);
      }
      const int k_rot_vecs = num_kv_heads * 8;  // 8 or 16
      if (tid >= 64 && tid < 64 + k_rot_vecs) {
        const int idx = tid - 64;
        const int h = idx >> 3;
        const int d4 = (idx & 7) << 2;
        const int base = h * 192 + d4;
        const uint2 ux = *reinterpret_cast<const uint2*>(row_k + base);
        const uint2 uy = *reinterpret_cast<const uint2*>(row_k + base + 32);
        const float x0 = bf2f(ux.x & 0xffffu), x1 = bf2f(ux.x >> 16);
        const float x2 = bf2f(ux.y & 0xffffu), x3 = bf2f(ux.y >> 16);
        const float y0 = bf2f(uy.x & 0xffffu), y1 = bf2f(uy.x >> 16);
        const float y2 = bf2f(uy.y & 0xffffu), y3 = bf2f(uy.y >> 16);
        const float c0 = sm_c[d4 + 0], c1 = sm_c[d4 + 1], c2 = sm_c[d4 + 2], c3 = sm_c[d4 + 3];
        const float s0 = sm_s[d4 + 0], s1 = sm_s[d4 + 1], s2 = sm_s[d4 + 2], s3 = sm_s[d4 + 3];
        uint2 ox, oy;
        ox.x = (uint32_t)f2bf(x0 * c0 - y0 * s0) | ((uint32_t)f2bf(x1 * c1 - y1 * s1) << 16);
        ox.y = (uint32_t)f2bf(x2 * c2 - y2 * s2) | ((uint32_t)f2bf(x3 * c3 - y3 * s3) << 16);
        oy.x = (uint32_t)f2bf(y0 * c0 + x0 * s0) | ((uint32_t)f2bf(y1 * c1 + x1 * s1) << 16);
        oy.y = (uint32_t)f2bf(y2 * c2 + x2 * s2) | ((uint32_t)f2bf(y3 * c3 + x3 * s3) << 16);
        *reinterpret_cast<uint2*>(dst_k + base) = ox;
        *reinterpret_cast<uint2*>(dst_k + base + 32) = oy;
      }
      const uint16_t* row_v = row_qkv + q_size + k_size;
      uint16_t* dst_v = v_cache + loc * v_stride0;
      const int v_vecs = v_size >> 3;  // 16 or 32 (8 bf16 per uint4)
      if (tid >= 128 && tid < 128 + v_vecs) {
        const int vi = tid - 128;
        uint4 rv = *reinterpret_cast<const uint4*>(row_v + (vi << 3));
        if (v_scale != 1.0f) {
          uint32_t w[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            uint32_t a = f2bf(bf2f(w[k] & 0xffffu) * v_scale);
            uint32_t b = f2bf(bf2f(w[k] >> 16) * v_scale);
            w[k] = a | (b << 16);
          }
          rv = make_uint4(w[0], w[1], w[2], w[3]);
        }
        *reinterpret_cast<uint4*>(dst_v + (vi << 3)) = rv;
      }
    }
    return;
  }

  // Generic fallback for non-64 rotary_dim
  const int q_pairs = num_q_heads * half_rot;
  for (int idx = tid; idx < q_pairs; idx += 256) {
    const int h = idx / half_rot;
    const int d = idx - h * half_rot;
    const int base = h * HEAD_DIM;
    const float c = sm_c[d];
    const float s = sm_s[d];
    const float x = bf2f(row_qkv[base + d]);
    const float y = bf2f(row_qkv[base + half_rot + d]);
    row_qout[base + d] = f2bf(x * c - y * s);
    row_qout[base + half_rot + d] = f2bf(y * c + x * s);
  }
  const int tail_dim = HEAD_DIM - rotary_dim;
  if (tail_dim > 0) {
    const int q_tail = num_q_heads * tail_dim;
    for (int idx = tid; idx < q_tail; idx += 256) {
      const int h = idx / tail_dim;
      const int d = idx - h * tail_dim;
      const int off = h * HEAD_DIM + rotary_dim + d;
      row_qout[off] = row_qkv[off];
    }
  }
  if (loc >= 0) {
    const uint16_t* row_k = row_qkv + q_size;
    uint16_t* dst_k = k_cache + loc * k_stride0;
    const int k_pairs = num_kv_heads * half_rot;
    for (int idx = tid; idx < k_pairs; idx += 256) {
      const int h = idx / half_rot;
      const int d = idx - h * half_rot;
      const int base = h * HEAD_DIM;
      const float c = sm_c[d];
      const float s = sm_s[d];
      const float x = bf2f(row_k[base + d]);
      const float y = bf2f(row_k[base + half_rot + d]);
      dst_k[base + d] = f2bf(x * c - y * s);
      dst_k[base + half_rot + d] = f2bf(y * c + x * s);
    }
    if (tail_dim > 0) {
      const int k_tail = num_kv_heads * tail_dim;
      for (int idx = tid; idx < k_tail; idx += 256) {
        const int h = idx / tail_dim;
        const int d = idx - h * tail_dim;
        const int off = h * HEAD_DIM + rotary_dim + d;
        dst_k[off] = row_k[off];
      }
    }
    const uint16_t* row_v = row_qkv + q_size + k_size;
    uint16_t* dst_v = v_cache + loc * v_stride0;
    const bool scale_v = (v_scale != 1.0f);
    for (int idx = tid; idx < v_size; idx += 256) {
      const uint16_t raw = row_v[idx];
      dst_v[idx] = scale_v ? f2bf(bf2f(raw) * v_scale) : raw;
    }
  }
}
}  // namespace mimo_rope_kv

extern "C" int mimo_rope_kv_launch(
    const void* qkv, const void* positions, const void* cos_sin_cache, const void* locations,
    void* q_out, void* k_cache, void* v_cache,
    int M, int num_q_heads, int num_kv_heads, int rotary_dim,
    int64_t k_stride0, int64_t v_stride0, float v_scale, int cos_sin_bf16, void* stream) {
  if (M <= 0) return 0;
  hipLaunchKernelGGL(
      mimo_rope_kv::mimo_rope_kv_kernel, dim3(M), dim3(256), 0, (hipStream_t)stream,
      reinterpret_cast<const uint16_t*>(qkv),
      reinterpret_cast<const int64_t*>(positions),
      cos_sin_cache,
      reinterpret_cast<const int64_t*>(locations),
      reinterpret_cast<uint16_t*>(q_out),
      reinterpret_cast<uint16_t*>(k_cache),
      reinterpret_cast<uint16_t*>(v_cache),
      M, num_q_heads, num_kv_heads, rotary_dim, k_stride0, v_stride0, v_scale, cos_sin_bf16);
  return (int)hipGetLastError();
}
