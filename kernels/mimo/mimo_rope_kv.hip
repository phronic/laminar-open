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
__device__ __forceinline__ uint8_t f2fp8_fnuz(float f) {
  f = fminf(240.0f, fmaxf(-240.0f, f));
  uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(f, 0.0f, 0, false);
  return (uint8_t)(pk & 0xffu);
}

// One block per token m (256 threads): handles Q (num_q_heads * 192), K (num_kv_heads * 192),
// and V (num_kv_heads * 128) with NeoX RoPE on the first rotary_dim channels of Q and K.
__device__ __forceinline__ float load_cs(const void* cs, int64_t idx, int is_bf16) {
  return is_bf16 ? bf2f(reinterpret_cast<const uint16_t*>(cs)[idx])
                 : reinterpret_cast<const float*>(cs)[idx];
}

// One block per token m (256 threads): handles Q (num_q_heads * 192), K (num_kv_heads * 192),
// and V (num_kv_heads * 128) with NeoX RoPE on the first rotary_dim channels of Q and K.
template <int KV_FP8, bool WRITE_CONTIG>
__global__ void __launch_bounds__(256, 4) mimo_rope_kv_kernel_t(
    const uint16_t* __restrict__ qkv,           // [M, q_size + k_size + v_size] bf16
    const int64_t* __restrict__ positions,      // [M] int64
    const void* __restrict__ cos_sin_cache,     // [max_pos, rotary_dim] bf16 or fp32
    const int64_t* __restrict__ locations,      // [M] int64 KV slot (< 0 skips KV cache write)
    uint16_t* __restrict__ q_out,               // [M, q_size] bf16
    void* __restrict__ k_cache,                 // [num_slots, num_kv_heads, 192] bf16 or fp8_fnuz
    void* __restrict__ v_cache,                 // [num_slots, num_kv_heads, 128] bf16 or fp8_fnuz
    uint16_t* __restrict__ k_contig_out,        // optional [total_k, num_kv_heads, 192] bf16
    uint16_t* __restrict__ v_contig_out,        // optional [total_k, num_kv_heads, 128] bf16
    const int32_t* __restrict__ contig_indices, // optional [M] target row in k_contig_out/v_contig_out (nullptr -> m)
    int M,
    int num_q_heads,
    int num_kv_heads,
    int rotary_dim,
    int64_t k_stride0,
    int64_t v_stride0,
    float v_scale,
    int cos_sin_bf16,
    float k_inv_scale,
    float v_inv_scale) {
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
  const int64_t c_idx = WRITE_CONTIG ? (contig_indices ? (int64_t)contig_indices[m] : (int64_t)m) : -1;
  const bool do_cache = (loc >= 0);
  const bool do_contig = WRITE_CONTIG && (c_idx >= 0);

  // Hoist per-token cos/sin into LDS once (eliminates 18x redundant global reads per token!)
  __shared__ float sm_c[64], sm_s[64];
  if (tid < half_rot) {
    sm_c[tid] = load_cs(cos_sin_cache, cs_base + tid, cos_sin_bf16);
    sm_s[tid] = load_cs(cos_sin_cache, cs_base + half_rot + tid, cos_sin_bf16);
  }
  __syncthreads();

  // Fast 128-bit vectorized path for MiMo-V2.6 (HEAD_DIM=192, rotary_dim=64, half_rot=32, tail_dim=128)
  if (rotary_dim == 64 && HEAD_DIM == 192) {
    const int tail_vecs = num_q_heads * 16;  // 16 * 16 = 256 (each uint4 = 8 bf16)
    for (int idx = tid; idx < tail_vecs; idx += 256) {
      const int h = idx >> 4;
      const int v8 = idx & 15;
      const int off = h * 192 + 64 + (v8 << 3);
      *reinterpret_cast<uint4*>(row_qout + off) = *reinterpret_cast<const uint4*>(row_qkv + off);
    }
    const int rot_vecs = num_q_heads * 8;
    for (int idx = tid; idx < rot_vecs; idx += 256) {
      const int h = idx >> 3;
      const int d4 = (idx & 7) << 2;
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
    if (do_cache || do_contig) {
      const uint16_t* row_k = row_qkv + q_size;
      uint16_t* dst_k_bf16 = do_cache ? (reinterpret_cast<uint16_t*>(k_cache) + loc * k_stride0) : nullptr;
      uint8_t* dst_k_fp8 = do_cache ? (reinterpret_cast<uint8_t*>(k_cache) + loc * k_stride0) : nullptr;
      uint16_t* dst_k_con = do_contig ? (k_contig_out + c_idx * k_stride0) : nullptr;
      const int k_tail_vecs = num_kv_heads * 16;  // 16 or 32
      if (tid < k_tail_vecs) {
        const int h = tid >> 4;
        const int v8 = tid & 15;
        const int off = h * 192 + 64 + (v8 << 3);
        const uint4 raw = *reinterpret_cast<const uint4*>(row_k + off);
        if (do_contig) *reinterpret_cast<uint4*>(dst_k_con + off) = raw;
        if (do_cache) {
          if constexpr (KV_FP8 == 0) {
            *reinterpret_cast<uint4*>(dst_k_bf16 + off) = raw;
          } else {
            uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
            uint8_t b[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              b[i * 2 + 0] = f2fp8_fnuz(bf2f(w[i] & 0xffffu) * k_inv_scale);
              b[i * 2 + 1] = f2fp8_fnuz(bf2f(w[i] >> 16) * k_inv_scale);
            }
            uint2 pk;
            pk.x = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
            pk.y = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
            *reinterpret_cast<uint2*>(dst_k_fp8 + off) = pk;
          }
        }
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
        const float rx0 = x0 * c0 - y0 * s0, rx1 = x1 * c1 - y1 * s1;
        const float rx2 = x2 * c2 - y2 * s2, rx3 = x3 * c3 - y3 * s3;
        const float ry0 = y0 * c0 + x0 * s0, ry1 = y1 * c1 + x1 * s1;
        const float ry2 = y2 * c2 + x2 * s2, ry3 = y3 * c3 + x3 * s3;
        if (do_contig || (do_cache && KV_FP8 == 0)) {
          uint2 ox, oy;
          ox.x = (uint32_t)f2bf(rx0) | ((uint32_t)f2bf(rx1) << 16);
          ox.y = (uint32_t)f2bf(rx2) | ((uint32_t)f2bf(rx3) << 16);
          oy.x = (uint32_t)f2bf(ry0) | ((uint32_t)f2bf(ry1) << 16);
          oy.y = (uint32_t)f2bf(ry2) | ((uint32_t)f2bf(ry3) << 16);
          if (do_contig) {
            *reinterpret_cast<uint2*>(dst_k_con + base) = ox;
            *reinterpret_cast<uint2*>(dst_k_con + base + 32) = oy;
          }
          if (do_cache) {
            if constexpr (KV_FP8 == 0) {
              *reinterpret_cast<uint2*>(dst_k_bf16 + base) = ox;
              *reinterpret_cast<uint2*>(dst_k_bf16 + base + 32) = oy;
            }
          }
        }
        if (do_cache) {
          if constexpr (KV_FP8 != 0) {
            uint32_t px = (uint32_t)f2fp8_fnuz(rx0 * k_inv_scale)
                        | ((uint32_t)f2fp8_fnuz(rx1 * k_inv_scale) << 8)
                        | ((uint32_t)f2fp8_fnuz(rx2 * k_inv_scale) << 16)
                        | ((uint32_t)f2fp8_fnuz(rx3 * k_inv_scale) << 24);
            uint32_t py = (uint32_t)f2fp8_fnuz(ry0 * k_inv_scale)
                        | ((uint32_t)f2fp8_fnuz(ry1 * k_inv_scale) << 8)
                        | ((uint32_t)f2fp8_fnuz(ry2 * k_inv_scale) << 16)
                        | ((uint32_t)f2fp8_fnuz(ry3 * k_inv_scale) << 24);
            *reinterpret_cast<uint32_t*>(dst_k_fp8 + base) = px;
            *reinterpret_cast<uint32_t*>(dst_k_fp8 + base + 32) = py;
          }
        }
      }
      const uint16_t* row_v = row_qkv + q_size + k_size;
      uint16_t* dst_v_bf16 = do_cache ? (reinterpret_cast<uint16_t*>(v_cache) + loc * v_stride0) : nullptr;
      uint8_t* dst_v_fp8 = do_cache ? (reinterpret_cast<uint8_t*>(v_cache) + loc * v_stride0) : nullptr;
      uint16_t* dst_v_con = do_contig ? (v_contig_out + c_idx * v_stride0) : nullptr;
      const int v_vecs = v_size >> 3;  // 16 or 32 (8 bf16 per uint4)
      if (tid >= 128 && tid < 128 + v_vecs) {
        const int vi = tid - 128;
        const int off = vi << 3;
        uint4 rv = *reinterpret_cast<const uint4*>(row_v + off);
        if (do_contig || (do_cache && KV_FP8 == 0)) {
          uint4 sv = rv;
          if (v_scale != 1.0f) {
            uint32_t w[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              uint32_t a = f2bf(bf2f(w[k] & 0xffffu) * v_scale);
              uint32_t b = f2bf(bf2f(w[k] >> 16) * v_scale);
              w[k] = a | (b << 16);
            }
            sv = make_uint4(w[0], w[1], w[2], w[3]);
          }
          if (do_contig) *reinterpret_cast<uint4*>(dst_v_con + off) = sv;
          if (do_cache) {
            if constexpr (KV_FP8 == 0) *reinterpret_cast<uint4*>(dst_v_bf16 + off) = sv;
          }
        }
        if (do_cache) {
          if constexpr (KV_FP8 != 0) {
            const float v_fp8_mul = v_scale * v_inv_scale;
            uint32_t w[4] = {rv.x, rv.y, rv.z, rv.w};
            uint8_t b[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              b[k * 2 + 0] = f2fp8_fnuz(bf2f(w[k] & 0xffffu) * v_fp8_mul);
              b[k * 2 + 1] = f2fp8_fnuz(bf2f(w[k] >> 16) * v_fp8_mul);
            }
            uint2 pk;
            pk.x = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
            pk.y = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
            *reinterpret_cast<uint2*>(dst_v_fp8 + off) = pk;
          }
        }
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

  // 2. Rotate K and store into k_cache[loc] (BF16 or FP8) and/or k_contig_out[c_idx] (BF16)
  if (do_cache || do_contig) {
    const uint16_t* row_k = row_qkv + q_size;
    uint16_t* dst_k_bf16 = do_cache ? (reinterpret_cast<uint16_t*>(k_cache) + loc * k_stride0) : nullptr;
    uint8_t* dst_k_fp8 = do_cache ? (reinterpret_cast<uint8_t*>(k_cache) + loc * k_stride0) : nullptr;
    uint16_t* dst_k_con = do_contig ? (k_contig_out + c_idx * k_stride0) : nullptr;

    const int k_pairs = num_kv_heads * half_rot;
    for (int idx = tid; idx < k_pairs; idx += 256) {
      const int h = idx / half_rot;
      const int d = idx - h * half_rot;
      const int base = h * HEAD_DIM;
      const float c = sm_c[d];
      const float s = sm_s[d];
      const float x = bf2f(row_k[base + d]);
      const float y = bf2f(row_k[base + half_rot + d]);
      const float rx = x * c - y * s;
      const float ry = y * c + x * s;
      if (do_contig) {
        dst_k_con[base + d] = f2bf(rx);
        dst_k_con[base + half_rot + d] = f2bf(ry);
      }
      if (do_cache) {
        if constexpr (KV_FP8 == 0) {
          dst_k_bf16[base + d] = f2bf(rx);
          dst_k_bf16[base + half_rot + d] = f2bf(ry);
        } else {
          dst_k_fp8[base + d] = f2fp8_fnuz(rx * k_inv_scale);
          dst_k_fp8[base + half_rot + d] = f2fp8_fnuz(ry * k_inv_scale);
        }
      }
    }
    if (tail_dim > 0) {
      const int k_tail = num_kv_heads * tail_dim;
      for (int idx = tid; idx < k_tail; idx += 256) {
        const int h = idx / tail_dim;
        const int d = idx - h * tail_dim;
        const int off = h * HEAD_DIM + rotary_dim + d;
        const uint16_t raw = row_k[off];
        if (do_contig) dst_k_con[off] = raw;
        if (do_cache) {
          if constexpr (KV_FP8 == 0) dst_k_bf16[off] = raw;
          else dst_k_fp8[off] = f2fp8_fnuz(bf2f(raw) * k_inv_scale);
        }
      }
    }
    const uint16_t* row_v = row_qkv + q_size + k_size;
    uint16_t* dst_v_bf16 = do_cache ? (reinterpret_cast<uint16_t*>(v_cache) + loc * v_stride0) : nullptr;
    uint8_t* dst_v_fp8 = do_cache ? (reinterpret_cast<uint8_t*>(v_cache) + loc * v_stride0) : nullptr;
    uint16_t* dst_v_con = do_contig ? (v_contig_out + c_idx * v_stride0) : nullptr;
    const bool scale_v = (v_scale != 1.0f);
    const float v_fp8_mul = v_scale * v_inv_scale;
    for (int idx = tid; idx < v_size; idx += 256) {
      const uint16_t raw = row_v[idx];
      const float vf = bf2f(raw);
      if (do_contig) {
        dst_v_con[idx] = scale_v ? f2bf(vf * v_scale) : raw;
      }
      if (do_cache) {
        if constexpr (KV_FP8 == 0) {
          dst_v_bf16[idx] = scale_v ? f2bf(vf * v_scale) : raw;
        } else {
          dst_v_fp8[idx] = f2fp8_fnuz(vf * v_fp8_mul);
        }
      }
    }
  }
}
}  // namespace mimo_rope_kv

extern "C" int mimo_rope_kv_launch_ex(
    const void* qkv, const void* positions, const void* cos_sin_cache, const void* locations,
    void* q_out, void* k_cache, void* v_cache,
    void* k_contig_out, void* v_contig_out, const void* contig_indices,
    int M, int num_q_heads, int num_kv_heads, int rotary_dim,
    int64_t k_stride0, int64_t v_stride0, float v_scale, int cos_sin_bf16,
    int kv_fp8, float k_inv_scale, float v_inv_scale, void* stream) {
  if (M <= 0) return 0;
  (void)hipGetLastError();
  const bool write_contig = (k_contig_out != nullptr && v_contig_out != nullptr);
  if (kv_fp8 == 0) {
    if (write_contig) {
      hipLaunchKernelGGL(
          (mimo_rope_kv::mimo_rope_kv_kernel_t<0, true>), dim3(M), dim3(256), 0, (hipStream_t)stream,
          reinterpret_cast<const uint16_t*>(qkv), reinterpret_cast<const int64_t*>(positions),
          cos_sin_cache, reinterpret_cast<const int64_t*>(locations),
          reinterpret_cast<uint16_t*>(q_out), k_cache, v_cache,
          reinterpret_cast<uint16_t*>(k_contig_out), reinterpret_cast<uint16_t*>(v_contig_out),
          reinterpret_cast<const int32_t*>(contig_indices),
          M, num_q_heads, num_kv_heads, rotary_dim, k_stride0, v_stride0, v_scale, cos_sin_bf16, k_inv_scale, v_inv_scale);
    } else {
      hipLaunchKernelGGL(
          (mimo_rope_kv::mimo_rope_kv_kernel_t<0, false>), dim3(M), dim3(256), 0, (hipStream_t)stream,
          reinterpret_cast<const uint16_t*>(qkv), reinterpret_cast<const int64_t*>(positions),
          cos_sin_cache, reinterpret_cast<const int64_t*>(locations),
          reinterpret_cast<uint16_t*>(q_out), k_cache, v_cache,
          nullptr, nullptr, nullptr,
          M, num_q_heads, num_kv_heads, rotary_dim, k_stride0, v_stride0, v_scale, cos_sin_bf16, k_inv_scale, v_inv_scale);
    }
  } else {
    if (write_contig) {
      hipLaunchKernelGGL(
          (mimo_rope_kv::mimo_rope_kv_kernel_t<1, true>), dim3(M), dim3(256), 0, (hipStream_t)stream,
          reinterpret_cast<const uint16_t*>(qkv), reinterpret_cast<const int64_t*>(positions),
          cos_sin_cache, reinterpret_cast<const int64_t*>(locations),
          reinterpret_cast<uint16_t*>(q_out), k_cache, v_cache,
          reinterpret_cast<uint16_t*>(k_contig_out), reinterpret_cast<uint16_t*>(v_contig_out),
          reinterpret_cast<const int32_t*>(contig_indices),
          M, num_q_heads, num_kv_heads, rotary_dim, k_stride0, v_stride0, v_scale, cos_sin_bf16, k_inv_scale, v_inv_scale);
    } else {
      hipLaunchKernelGGL(
          (mimo_rope_kv::mimo_rope_kv_kernel_t<1, false>), dim3(M), dim3(256), 0, (hipStream_t)stream,
          reinterpret_cast<const uint16_t*>(qkv), reinterpret_cast<const int64_t*>(positions),
          cos_sin_cache, reinterpret_cast<const int64_t*>(locations),
          reinterpret_cast<uint16_t*>(q_out), k_cache, v_cache,
          nullptr, nullptr, nullptr,
          M, num_q_heads, num_kv_heads, rotary_dim, k_stride0, v_stride0, v_scale, cos_sin_bf16, k_inv_scale, v_inv_scale);
    }
  }
  return (int)hipGetLastError();
}

extern "C" int mimo_rope_kv_launch(
    const void* qkv, const void* positions, const void* cos_sin_cache, const void* locations,
    void* q_out, void* k_cache, void* v_cache,
    int M, int num_q_heads, int num_kv_heads, int rotary_dim,
    int64_t k_stride0, int64_t v_stride0, float v_scale, int cos_sin_bf16, void* stream) {
  return mimo_rope_kv_launch_ex(
      qkv, positions, cos_sin_cache, locations, q_out, k_cache, v_cache,
      nullptr, nullptr, nullptr, M, num_q_heads, num_kv_heads, rotary_dim,
      k_stride0, v_stride0, v_scale, cos_sin_bf16, 0, 1.0f, 1.0f, stream);
}
