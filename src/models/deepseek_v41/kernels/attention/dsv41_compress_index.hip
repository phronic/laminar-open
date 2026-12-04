// SPDX-License-Identifier: Apache-2.0
// Native CDNA3 (gfx942) HIP kernels for DeepSeek-V4.1 low-ratio compression (ratio=1 & ratio=2)
// and FP4 indexer decode (Q/W prep, paged FP4 index logits + level-1 block max, GPU Top-K +
// candidate block selection). 100% CUDA-graph-capturable, zero host syncs.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_guard.cuh"

namespace dsv41_compress_index {

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

constexpr int A_SC1 = 16;  // gfx942 sc1: L2-coherent (bypasses L1)
constexpr int A_W   = 18;  // gfx942 NT + SC1 (bypass L1+L2 for streaming cold weights)
constexpr int HIDDEN_DIM = 5120;
constexpr int KV_DIM = 512;
constexpr int KV_NOPE_DIM = 448;
constexpr int KV_ROPE_DIM = 64;
constexpr int IDX_HEADS = 32;
constexpr int IDX_DIM = 128;
constexpr int IDX_ROPE_DIM = 64;
constexpr float FP4_AMAX_FLOOR = 6.0f * 1.1754943508222875e-38f;  // 6 * 2^-126
constexpr float FP8_FNUZ_MAX = 224.0f;

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}
#define BLD(r, off, aux)  __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD1(r, off, aux) __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))
__device__ __forceinline__ v4s s01(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s s23(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ void bar() {
  __syncthreads();
}
__device__ __forceinline__ void inv_l1() {
  asm volatile("buffer_inv sc0" ::: "memory");
}
// Zero-wbl2 L2-coherent atomicAdd on gfx942:
// `__hip_atomic_fetch_add(..., __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)` emits `buffer_wbl2 sc1`
// + `buffer_inv sc1` (flushing the ENTIRE 256MB Infinity Cache on MI325X -> +4-6 us per atomic!!).
// All preceding cross-WG stores use `A_SC1` + `s_waitcnt vmcnt(0)`, so RELAXED atomicAdd executes
// cleanly at L2 with ZERO `buffer_wbl2` and ZERO `buffer_inv sc1`!
__device__ __forceinline__ uint32_t atomic_add_l2(uint32_t* ptr, uint32_t val) {
  return __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void trip_ci(uint32_t* ctl, int line) {
  if (ctl != nullptr) {
    atomic_add_l2(ctl + 63, 1u);
    __builtin_amdgcn_raw_buffer_store_b32(line, rsrc(ctl + 62), 0, 0, A_SC1);
  }
  tile_guard::trip(tile_guard::IDX, line);
}
// Scalar / bit-exact math helpers (gfx942)
// ============================================================================

__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float bf2f(uint16_t b) {
  return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ float f2bf2f(float f) {
  return bf2f(f2bf(f));
}

__device__ __forceinline__ int32_t ceil_ue8m0_exp_raw(float x) {
  uint32_t u = __float_as_uint(x);
  int32_t exp = (int32_t)((u >> 23) & 0xFFu);
  uint32_t mant = u & 0x7FFFFFu;
  return exp + (mant != 0u ? 1 : 0);
}

__device__ __forceinline__ int32_t ceil_ue8m0_exp_clamped(float x) {
  int32_t e = ceil_ue8m0_exp_raw(x);
  return max(1, min(254, e));
}

__device__ __forceinline__ float inv_scale_ue8m0(int32_t exp) {
  return __uint_as_float((uint32_t)(254 - exp) << 23);
}

// Bit-exact positive float -> OCP E4M3FN -> float (RNE) for scale in [2^-9, 448.0].
// Matches `scale.clamp(2**-9, 448.0).to(torch.float8_e4m3fn).float()` on gfx942.
__device__ __forceinline__ float round_pos_to_e4m3fn_f32(float x) {
  x = fminf(fmaxf(x, 0.001953125f), 448.0f);  // [2^-9, 448.0]
  uint32_t u = __float_as_uint(x);
  int32_t exp32 = (int32_t)((u >> 23) & 0xFFu) - 127;
  uint32_t mant23 = u & 0x7FFFFFu;
  int32_t exp8;
  uint32_t mant3;
  if (exp32 < -6) {
    // Subnormal E4M3FN: exp8 = 0, value = mant3 * 2^-9
    int32_t shift = (-6 - exp32) + 20;  // 21..23
    uint32_t full = 0x800000u | mant23;
    uint32_t q = full >> shift;
    uint32_t rem = full & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u))) q += 1u;
    if (q >= 8u) {
      exp8 = 1;
      mant3 = 0u;
    } else {
      exp8 = 0;
      mant3 = q;
    }
  } else {
    exp8 = exp32 + 7;
    uint32_t q = mant23 >> 20;
    uint32_t rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) q += 1u;
    if (q >= 8u) {
      q = 0u;
      exp8 += 1;
    }
    if (exp8 > 15 || (exp8 == 15 && q > 6u)) {
      exp8 = 15;
      q = 6u;
    }
    mant3 = q;
  }
  if (exp8 == 0) {
    return (float)mant3 * 0.001953125f;
  }
  uint32_t out_u = ((uint32_t)(exp8 - 7 + 127) << 23) | (mant3 << 20);
  return __uint_as_float(out_u);
}

__device__ __forceinline__ float round_fp4_e2m1(float s) {
  const float ax = fminf(fabsf(s), 6.0f);
  float q;
  if (ax < 2.0f) {
    q = rintf(ax * 2.0f) * 0.5f;
  } else if (ax < 4.0f) {
    q = rintf(ax);
  } else {
    q = rintf(ax * 0.5f) * 2.0f;
  }
  return copysignf(q, s);
}

__device__ __forceinline__ uint8_t fp4_e2m1_code_non_rne(float x) {
  float ax = fminf(fabsf(x), 6.0f);
  uint8_t idx = (uint8_t)(ax > 0.25f) + (uint8_t)(ax > 0.75f) + (uint8_t)(ax > 1.25f)
              + (uint8_t)(ax > 1.75f) + (uint8_t)(ax > 2.5f) + (uint8_t)(ax > 3.5f)
              + (uint8_t)(ax > 5.0f);
  uint8_t sign = (x < 0.0f && idx != 0u) ? 8u : 0u;
  return idx | sign;
}

__device__ __forceinline__ uint8_t fp4_e2m1_code_rne(float x) {
  float ax = fminf(fabsf(x), 6.0f);
  uint8_t idx = (uint8_t)(ax >= 0.25f) + (uint8_t)(ax >= 0.75f) + (uint8_t)(ax >= 1.25f)
              + (uint8_t)(ax >= 1.75f) + (uint8_t)(ax >= 2.5f) + (uint8_t)(ax >= 3.5f)
              + (uint8_t)(ax >= 5.0f);
  bool is_b = (ax == 0.25f) || (ax == 0.75f) || (ax == 1.25f) || (ax == 1.75f)
           || (ax == 2.5f) || (ax == 3.5f) || (ax == 5.0f);
  if (is_b && (idx & 1u)) idx -= 1u;
  uint8_t sign = (x < 0.0f && idx != 0u) ? 8u : 0u;
  return idx | sign;
}

// Pure-branchless ZERO-MEMORY E2M1 FP4 decode * 2^(exp-127) -> exact BF16 (u16)!
__device__ __forceinline__ float e2m1_decode(uint32_t code) {
  const uint32_t c = code & 7u;
  const uint32_t sign = (code & 8u) << 28;
  const uint32_t e = 126u + (c >> 1);
  const uint32_t m = ((c & 1u) & (uint32_t)(c >= 3u)) << 22;
  return __uint_as_float((c == 0u) ? sign : (sign | (e << 23) | m));
}

__device__ __forceinline__ uint32_t e2m1_scaled_to_bf16_u16_fast(uint32_t code, uint32_t exp_m1_sh7) {
  const uint32_t c = code & 7u;
  const uint32_t sign = (code & 8u) << 12;
  const uint32_t mag = exp_m1_sh7 + ((c >> 1) << 7) + (((c >= 3u) & (c & 1u)) << 6);
  return (c == 0u) ? sign : (sign | mag);
}

// Hardware gfx942 E4M3FNUZ pack (clamped to [-224, 224], underflow -> 0x00, no NaN).
__device__ __forceinline__ uint16_t pack_fp8_fnuz_x2(float x, float y) {
  float cx = fmaxf(fminf(x, FP8_FNUZ_MAX), -FP8_FNUZ_MAX);
  float cy = fmaxf(fminf(y, FP8_FNUZ_MAX), -FP8_FNUZ_MAX);
  uint32_t packed = __builtin_amdgcn_cvt_pk_fp8_f32(cx, cy, 0u, false);
  return (uint16_t)(packed & 0xFFFFu);
}

// Order-preserving float -> uint32 for radix Top-K.
__device__ __forceinline__ uint32_t float_to_ordered(float f) {
  uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float warp_reduce_sum64(float v) {
  v += __shfl_xor(v, 32, 64);
  v += __shfl_xor(v, 16, 64);
  v += __shfl_xor(v, 8, 64);
  v += __shfl_xor(v, 4, 64);
  v += __shfl_xor(v, 2, 64);
  v += __shfl_xor(v, 1, 64);
  return v;
}

__device__ __forceinline__ float warp_reduce_max64(float v) {
  v = fmaxf(v, __shfl_xor(v, 32, 64));
  v = fmaxf(v, __shfl_xor(v, 16, 64));
  v = fmaxf(v, __shfl_xor(v, 8, 64));
  v = fmaxf(v, __shfl_xor(v, 4, 64));
  v = fmaxf(v, __shfl_xor(v, 2, 64));
  v = fmaxf(v, __shfl_xor(v, 1, 64));
  return v;
}

__device__ __forceinline__ float subwarp_reduce_max32(float v) {
  v = fmaxf(v, __shfl_xor(v, 16, 64));
  v = fmaxf(v, __shfl_xor(v, 8, 64));
  v = fmaxf(v, __shfl_xor(v, 4, 64));
  v = fmaxf(v, __shfl_xor(v, 2, 64));
  v = fmaxf(v, __shfl_xor(v, 1, 64));
  return v;
}

__device__ __forceinline__ float subwarp_reduce_max16(float v) {
  v = fmaxf(v, __shfl_xor(v, 8, 64));
  v = fmaxf(v, __shfl_xor(v, 4, 64));
  v = fmaxf(v, __shfl_xor(v, 2, 64));
  v = fmaxf(v, __shfl_xor(v, 1, 64));
  return v;
}

__device__ __forceinline__ int64_t load_i64_or_i32(const void* ptr, int idx, int is_i64) {
  if (is_i64) return static_cast<const int64_t*>(ptr)[idx];
  return (int64_t)static_cast<const int32_t*>(ptr)[idx];
}

// Fast power-of-2 page/offset decomposition (avoids expensive 64-bit integer div/mod!)
__device__ __forceinline__ void fast_divmod_pos(int64_t val, int div, int64_t& q, int64_t& r) {
  if ((div & (div - 1)) == 0) {
    const int sh = __ffs(div) - 1;
    q = val >> sh;
    r = val & (int64_t)(div - 1);
  } else {
    q = val / div;
    r = val - q * div;
  }
}

// ============================================================================
// Shared device helper: store latent [512] bf16 -> index_k_cache + kv_cache (V4)
// Called by 256 threads (4 waves of 64) with `latent_lds[512]` already populated.
// ============================================================================

__device__ __forceinline__ void store_latent_to_caches(
    const uint16_t* __restrict__ latent_lds,
    const uint16_t* __restrict__ wk_w,       // [128, 512] bf16, or nullptr
    const float* __restrict__ k_norm_w,      // [128] fp32, or nullptr
    const float* __restrict__ freqs_row,     // [64] fp32 (interleaved cos, sin)
    int64_t slot,
    uint8_t* __restrict__ kv_cache,
    int kv_page_size,
    int64_t kv_page_stride,
    uint8_t* __restrict__ index_k_cache,
    int idx_page_size,
    int64_t idx_page_stride,
    int has_indexer_k,
    int rne,
    float eps,
    float* __restrict__ tmp_lds) {           // >= 136 floats in LDS
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  // ---- Part A: Optional Index-K projection + k_norm + RoPE + 2-stage FP4 pack ----
  if (has_indexer_k && index_k_cache != nullptr && wk_w != nullptr) {
    // Hardware CDNA3 BF16 MFMA wk GEMV: wk_w packed as [8, 8, 2, 4, 16, 8] bf16!
    // 8 waves (512 threads) = 1 wave per N16 tile (all 8 N16 tiles = 128 rows in parallel!)
    // Each wave loads ONLY 1 tile (16 KB) across 8 K64 blocks -> 2x faster cold HBM load!
    const int kg = lane >> 4;  // 0..3
    const int c = lane & 15;   // 0..15
    const int n16 = wave;      // 0..7 -> covers all 128 rows in parallel!
    const auto rw = rsrc(wk_w + ((size_t)n16 * 8) * 1024);
    v4f acc = {0.f, 0.f, 0.f, 0.f};

    v4i w0[2], w1[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int off = j * 2048 + lane * 16;
      w0[j] = BLD(rw, off, 0);
      w1[j] = BLD(rw, off + 1024, 0);
    }
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int j = kb & 1;
      const v4i a0 = *reinterpret_cast<const v4i*>(latent_lds + kb * 64 + kg * 8);
      const v4i a1 = *reinterpret_cast<const v4i*>(latent_lds + kb * 64 + 32 + kg * 8);
      __builtin_amdgcn_sched_barrier(0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), s01(w0[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), s23(w0[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), s01(w1[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), s23(w1[j]), acc, 0, 0, 0);
      if (kb + 2 < 8) {
        const int noff = (kb + 2) * 2048 + lane * 16;
        w0[j] = BLD(rw, noff, 0);
        w1[j] = BLD(rw, noff + 1024, 0);
      }
    }
    if (kg == 0) {
      tmp_lds[n16 * 16 + c] = f2bf2f(acc[0]);
    }
    __syncthreads();

    // k_norm (RMSNorm fp32 on 128 dims) + RoPE on tail [64..127] + 2-stage FP4 pack.
    // Waves 0 & 1 (tid < 128) run Index-K while Waves 4..7 (tid >= 256) run Part B (KV store)
    // COMPLETELY IN PARALLEL!
    if (tid < 128) {
      const float v_raw = tmp_lds[tid];
      const float ss = warp_reduce_sum64(v_raw * v_raw);
      if (lane == 0) tmp_lds[128 + wave] = ss;
    }
    __syncthreads();
    if (tid < 128) {
      const float total_ss = tmp_lds[128] + tmp_lds[129];
      const float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + eps);
      float v = f2bf2f(tmp_lds[tid] * inv_rms * k_norm_w[tid]);
      const float v_partner = __shfl_xor(v, 1, 64);
      if (tid >= 64) {
        const int pair = (tid - 64) >> 1;
        const bool is_im = ((tid - 64) & 1) != 0;
        const float re = is_im ? v_partner : v;
        const float im = is_im ? v : v_partner;
        const float fr = freqs_row[2 * pair];
        const float fi = freqs_row[2 * pair + 1];
        const float rot = is_im ? fmaf(re, fi, im * fr) : fmaf(re, fr, -(im * fi));
        v = f2bf2f(rot);
      }

      // Stage 1: fake_quant_fp4 (per-32 UE8M0, FP4_AMAX_FLOOR)
      const float amax1 = subwarp_reduce_max32(fabsf(v));
      const float fake_s_raw = fmaxf(amax1, FP4_AMAX_FLOOR) * (1.0f / 6.0f);
      const int32_t fake_exp = ceil_ue8m0_exp_raw(fake_s_raw);
      const float fake_scale = __uint_as_float((uint32_t)fake_exp << 23);
      const float fake_inv = inv_scale_ue8m0(fake_exp);
      const float q1 = round_fp4_e2m1(v * fake_inv);
      const float deq = f2bf2f(q1 * fake_scale);

      // Stage 2: indexer pack (per-32 UE8M0, floor 1e-4)
      const float amax2 = subwarp_reduce_max32(fabsf(deq));
      const int32_t pack_exp = ceil_ue8m0_exp_clamped(fmaxf(amax2 * (1.0f / 6.0f), 1.0e-4f));
      const float pack_inv = inv_scale_ue8m0(pack_exp);
      const float scaled2 = deq * pack_inv;
      const uint8_t code = rne ? fp4_e2m1_code_rne(scaled2) : fp4_e2m1_code_non_rne(scaled2);
      const uint32_t partner_code = __shfl_xor((uint32_t)code, 1, 64);
      const uint32_t byte_val = (uint32_t)(code | (partner_code << 4));
      const uint32_t b1 = __shfl_xor(byte_val, 2, 64);
      const uint32_t b2 = __shfl_xor(byte_val, 4, 64);
      const uint32_t b3 = __shfl_xor(byte_val, 6, 64);

      int64_t page, off;
      fast_divmod_pos(slot, idx_page_size, page, off);
      uint8_t* page_ptr = index_k_cache + page * idx_page_stride;
      if ((tid & 7) == 0) {
        const uint32_t word = (byte_val & 0xFFu) | ((b1 & 0xFFu) << 8)
                            | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(page_ptr + off * 64 + (tid >> 1)) = word;
      }
      if ((tid & 31) == 0) {
        page_ptr[(int64_t)idx_page_size * 64 + off * 4 + (tid >> 5)] = (uint8_t)pack_exp;
      }
    }
  }

  // ---- Part B: Compressed KV RoPE + fake_quant_compressed_kv (per-16 E4M3FN) + KVLayout.V4 store ----
  // Waves 4..7 (tid 256..511 -> bt = 0..255) execute concurrently with waves 0..1 (Index-K store)!
  if (tid >= 256) {
    const int bt = tid - 256;
    const uint32_t pair_u32 = reinterpret_cast<const uint32_t*>(latent_lds)[bt];
    float v0 = bf2f((uint16_t)(pair_u32 & 0xFFFFu));
    float v1 = bf2f((uint16_t)(pair_u32 >> 16));
    if (bt >= 224) {
      const int pair = bt - 224;
      const float fr = freqs_row[2 * pair];
      const float fi = freqs_row[2 * pair + 1];
      const float r0 = fmaf(v0, fr, -(v1 * fi));
      const float r1 = fmaf(v0, fi, v1 * fr);
      v0 = f2bf2f(r0);
      v1 = f2bf2f(r1);
    }

    float amax16 = fmaxf(fabsf(v0), fabsf(v1));
    amax16 = fmaxf(amax16, __shfl_xor(amax16, 4, 64));
    amax16 = fmaxf(amax16, __shfl_xor(amax16, 2, 64));
    amax16 = fmaxf(amax16, __shfl_xor(amax16, 1, 64));
    const float e4m3_scale = round_pos_to_e4m3fn_f32(amax16 * (1.0f / 6.0f));
    v0 = f2bf2f(round_fp4_e2m1(v0 / e4m3_scale) * e4m3_scale);
    v1 = f2bf2f(round_fp4_e2m1(v1 / e4m3_scale) * e4m3_scale);

    int64_t kv_page, kv_off;
    fast_divmod_pos(slot, kv_page_size, kv_page, kv_off);
    uint8_t* kv_row = kv_cache + kv_page * kv_page_stride + kv_off * 576;
    uint8_t* kv_sc = kv_cache + kv_page * kv_page_stride + (int64_t)kv_page_size * 576 + kv_off * 8;

    if (bt >= 224) {
      const int pair = bt - 224;
      const uint32_t out_u32 = (uint32_t)f2bf(v0) | ((uint32_t)f2bf(v1) << 16);
      reinterpret_cast<uint32_t*>(kv_row + 448)[pair] = out_u32;
    } else {
      const float blk_amax = subwarp_reduce_max32(fmaxf(fabsf(v0), fabsf(v1)));
      const float scale_raw = fmaxf(1.0e-4f, blk_amax) * (1.0f / FP8_FNUZ_MAX);
      const int32_t scale_ue8m0 = ceil_ue8m0_exp_raw(scale_raw);
      const float inv_sc = inv_scale_ue8m0(scale_ue8m0);
      const uint32_t pk = (uint32_t)pack_fp8_fnuz_x2(v0 * inv_sc, v1 * inv_sc);
      const uint32_t pk_hi = __shfl_xor(pk, 1, 64);
      if ((bt & 1) == 0) {
        reinterpret_cast<uint32_t*>(kv_row)[bt >> 1] = pk | (pk_hi << 16);
      }
      if ((bt & 31) == 0) {
        kv_sc[bt >> 5] = (uint8_t)scale_ue8m0;
        if (bt == 0) kv_sc[7] = 0u;
      }
    }
  }
}

// Split Phase 2 helpers for 256-thread 4-WGs/CU lock-free 1-launch C1/C2!
//   - WG `m` (`0..M-1`): runs `store_latent_kv_only_256` (KV RoPE + fake_quant + KVLayout.V4 store!)
//   - WG `M + m` (`M..2M-1`): runs `store_latent_idxk_only_256` (wk GEMV + k_norm + RoPE + FP4 pack!)
// Running Part A and Part B on 2 separate CUs IN PARALLEL cuts ~1.5-2.0 us AND stays <= 64 VGPRs!
__device__ __forceinline__ void store_latent_kv_only_256(
    const uint16_t* __restrict__ latent_lds,
    const float* __restrict__ freqs_row,     // [64] fp32 (interleaved cos, sin)
    int64_t slot,
    uint8_t* __restrict__ kv_cache,
    int kv_page_size,
    int64_t kv_page_stride) {
  const int bt = threadIdx.x;  // 0..255 (2 dims/thread = 512 dims)
  const uint32_t pair_u32 = reinterpret_cast<const uint32_t*>(latent_lds)[bt];
  float v0 = bf2f((uint16_t)(pair_u32 & 0xFFFFu));
  float v1 = bf2f((uint16_t)(pair_u32 >> 16));
  if (bt >= 224) {
    const int pair = bt - 224;
    const float fr = freqs_row[2 * pair];
    const float fi = freqs_row[2 * pair + 1];
    const float r0 = fmaf(v0, fr, -(v1 * fi));
    const float r1 = fmaf(v0, fi, v1 * fr);
    v0 = f2bf2f(r0);
    v1 = f2bf2f(r1);
  }

  float amax16 = fmaxf(fabsf(v0), fabsf(v1));
  amax16 = fmaxf(amax16, __shfl_xor(amax16, 4, 64));
  amax16 = fmaxf(amax16, __shfl_xor(amax16, 2, 64));
  amax16 = fmaxf(amax16, __shfl_xor(amax16, 1, 64));
  const float e4m3_scale = round_pos_to_e4m3fn_f32(amax16 * (1.0f / 6.0f));
  v0 = f2bf2f(round_fp4_e2m1(v0 / e4m3_scale) * e4m3_scale);
  v1 = f2bf2f(round_fp4_e2m1(v1 / e4m3_scale) * e4m3_scale);

  int64_t kv_page, kv_off;
  fast_divmod_pos(slot, kv_page_size, kv_page, kv_off);
  uint8_t* kv_row = kv_cache + kv_page * kv_page_stride + kv_off * 576;
  uint8_t* kv_sc = kv_cache + kv_page * kv_page_stride + (int64_t)kv_page_size * 576 + kv_off * 8;

  if (bt >= 224) {
    const int pair = bt - 224;
    const uint32_t out_u32 = (uint32_t)f2bf(v0) | ((uint32_t)f2bf(v1) << 16);
    reinterpret_cast<uint32_t*>(kv_row + 448)[pair] = out_u32;
  } else {
    const float blk_amax = subwarp_reduce_max32(fmaxf(fabsf(v0), fabsf(v1)));
    const float scale_raw = fmaxf(1.0e-4f, blk_amax) * (1.0f / FP8_FNUZ_MAX);
    const int32_t scale_ue8m0 = ceil_ue8m0_exp_raw(scale_raw);
    const float inv_sc = inv_scale_ue8m0(scale_ue8m0);
    const uint32_t pk = (uint32_t)pack_fp8_fnuz_x2(v0 * inv_sc, v1 * inv_sc);
    const uint32_t pk_hi = __shfl_xor(pk, 1, 64);
    if ((bt & 1) == 0) {
      reinterpret_cast<uint32_t*>(kv_row)[bt >> 1] = pk | (pk_hi << 16);
    }
    if ((bt & 31) == 0) {
      kv_sc[bt >> 5] = (uint8_t)scale_ue8m0;
      if (bt == 0) kv_sc[7] = 0u;
    }
  }
}

__device__ __forceinline__ void store_latent_idxk_only_256(
    const uint16_t* __restrict__ latent_lds,
    const uint16_t* __restrict__ wk_w,       // [128, 512] bf16
    const float* __restrict__ k_norm_w,      // [128] fp32
    const float* __restrict__ freqs_row,     // [64] fp32
    int64_t slot,
    uint8_t* __restrict__ index_k_cache,
    int idx_page_size,
    int64_t idx_page_stride,
    int rne,
    float eps,
    float* __restrict__ tmp_lds) {
  const int tid = threadIdx.x;
  const int wave = tid >> 6;  // 0..3
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int c = lane & 15;

  // Compute BOTH N16 tiles (wave*2 and wave*2+1) per wave in ONE kb loop (reuses a0/a1, <= 64 VGPRs!)
  const auto rw0 = rsrc(wk_w + ((size_t)(wave * 2) * 8) * 1024);
  const auto rw1 = rsrc(wk_w + ((size_t)(wave * 2 + 1) * 8) * 1024);
  v4f acc0 = {0.f, 0.f, 0.f, 0.f};
  v4f acc1 = {0.f, 0.f, 0.f, 0.f};
  v4i wa0 = BLD(rw0, lane * 16, 0);
  v4i wa1 = BLD(rw0, 1024 + lane * 16, 0);
  v4i wb0 = BLD(rw1, lane * 16, 0);
  v4i wb1 = BLD(rw1, 1024 + lane * 16, 0);
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const v4i a0 = *reinterpret_cast<const v4i*>(latent_lds + kb * 64 + kg * 8);
    const v4i a1 = *reinterpret_cast<const v4i*>(latent_lds + kb * 64 + 32 + kg * 8);
    const v4s ba0 = s01(a0), ba1 = s23(a0), ba2 = s01(a1), ba3 = s23(a1);
    __builtin_amdgcn_sched_barrier(0);
    acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ba0, s01(wa0), acc0, 0, 0, 0);
    acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ba1, s23(wa0), acc0, 0, 0, 0);
    acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ba2, s01(wa1), acc0, 0, 0, 0);
    acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ba3, s23(wa1), acc0, 0, 0, 0);
    if (kb + 1 < 8) {
      const int noff = (kb + 1) * 2048 + lane * 16;
      wa0 = BLD(rw0, noff, 0);
      wa1 = BLD(rw0, noff + 1024, 0);
    }
    acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ba0, s01(wb0), acc1, 0, 0, 0);
    acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ba1, s23(wb0), acc1, 0, 0, 0);
    acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ba2, s01(wb1), acc1, 0, 0, 0);
    acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ba3, s23(wb1), acc1, 0, 0, 0);
    if (kb + 1 < 8) {
      const int noff = (kb + 1) * 2048 + lane * 16;
      wb0 = BLD(rw1, noff, 0);
      wb1 = BLD(rw1, noff + 1024, 0);
    }
  }
  if (kg == 0) {
    tmp_lds[(wave * 2) * 16 + c] = f2bf2f(acc0[0]);
    tmp_lds[(wave * 2 + 1) * 16 + c] = f2bf2f(acc1[0]);
  }
  bar();

  if (tid < 128) {
    const float v_raw = tmp_lds[tid];
    const float ss = warp_reduce_sum64(v_raw * v_raw);
    if (lane == 0) tmp_lds[128 + wave] = ss;
  }
  bar();
  if (tid < 128) {
    const float total_ss = tmp_lds[128] + tmp_lds[129];
    const float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + eps);
    float v = f2bf2f(tmp_lds[tid] * inv_rms * k_norm_w[tid]);
    const float v_partner = __shfl_xor(v, 1, 64);
    if (tid >= 64) {
      const int pair = (tid - 64) >> 1;
      const bool is_im = ((tid - 64) & 1) != 0;
      const float re = is_im ? v_partner : v;
      const float im = is_im ? v : v_partner;
      const float fr = freqs_row[2 * pair];
      const float fi = freqs_row[2 * pair + 1];
      const float rot = is_im ? fmaf(re, fi, im * fr) : fmaf(re, fr, -(im * fi));
      v = f2bf2f(rot);
    }

    const float amax1 = subwarp_reduce_max32(fabsf(v));
    const float fake_s_raw = fmaxf(amax1, FP4_AMAX_FLOOR) * (1.0f / 6.0f);
    const int32_t fake_exp = ceil_ue8m0_exp_raw(fake_s_raw);
    const float fake_scale = __uint_as_float((uint32_t)fake_exp << 23);
    const float fake_inv = inv_scale_ue8m0(fake_exp);
    const float q1 = round_fp4_e2m1(v * fake_inv);
    const float deq = f2bf2f(q1 * fake_scale);

    const float amax2 = subwarp_reduce_max32(fabsf(deq));
    const int32_t pack_exp = ceil_ue8m0_exp_clamped(fmaxf(amax2 * (1.0f / 6.0f), 1.0e-4f));
    const float pack_inv = inv_scale_ue8m0(pack_exp);
    const float scaled2 = deq * pack_inv;
    const uint8_t code = rne ? fp4_e2m1_code_rne(scaled2) : fp4_e2m1_code_non_rne(scaled2);
    const uint32_t partner_code = __shfl_xor((uint32_t)code, 1, 64);
    const uint32_t byte_val = (uint32_t)(code | (partner_code << 4));
    const uint32_t b1 = __shfl_xor(byte_val, 2, 64);
    const uint32_t b2 = __shfl_xor(byte_val, 4, 64);
    const uint32_t b3 = __shfl_xor(byte_val, 6, 64);

    int64_t page, off;
    fast_divmod_pos(slot, idx_page_size, page, off);
    uint8_t* page_ptr = index_k_cache + page * idx_page_stride;
    if ((tid & 7) == 0) {
      const uint32_t word = (byte_val & 0xFFu) | ((b1 & 0xFFu) << 8)
                          | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
      *reinterpret_cast<uint32_t*>(page_ptr + off * 64 + (tid >> 1)) = word;
    }
    if ((tid & 31) == 0) {
      page_ptr[(int64_t)idx_page_size * 64 + off * 4 + (tid >> 5)] = (uint8_t)pack_exp;
    }
  }
}
// ============================================================================
// Hardware CDNA3 BF16-MFMA Split-K Linear Projection: Y[M, N] = X[M, K] @ W_pack^T
// W_pack layout: [N/16, K/64, 2, 4, 16, 8] bf16 (matches pack_wo_a!)
// Split-K = 4 (for C2: 64 * 4 = 256 WGs -> 84% of 304 CUs; for C1: 32 * 8 = 256 WGs!)
// Each WG processes KBLOCKS / SPLIT_K K64 blocks across 4 waves (256 threads),
// writes fp32 partials to `partial_buf[sk, M, N]` (or reduces directly when SPLIT_K==1),
// and a tiny vectorized reduce kernel sums `SPLIT_K` partials -> Y (bf16 or fp32)!
// ============================================================================

template <int SPLIT_K, int NMT>
__global__ __launch_bounds__(256, 4) void bf16_linear_proj_mfma_sk_kernel(
    const uint16_t* __restrict__ X,       // [M, K] bf16
    const uint16_t* __restrict__ W_pack,  // [N/16, K/64, 2, 4, 16, 8] bf16
    float* __restrict__ partial,          // [SPLIT_K, M, N] fp32
    int M,
    int N,
    int K) {
  __shared__ float red[4][16][16];

  const int n16 = blockIdx.x;        // 0 .. N/16 - 1
  const int sk  = blockIdx.y;        // 0 .. SPLIT_K - 1
  const int mt_base = blockIdx.z * NMT;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;         // 0..3
  const int lane = tid & 63;
  const int kg = lane >> 4;          // 0..3
  const int c  = lane & 15;          // 0..15

  const int KBLOCKS = K >> 6;        // 5120 / 64 = 80
  const int sk_kblocks = KBLOCKS / SPLIT_K;  // 20 (SK=4) or 10 (SK=8)
  const int sk_base = sk * sk_kblocks;
  const int NB = sk_kblocks >> 2;    // 5 (SK=4)

  const auto rx = rsrc(X);
  int x_row[NMT];
  v4f acc[NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    const int row_c = (mt_base + t) * 16 + c;
    x_row[t] = (row_c < M) ? row_c : 0;
    acc[t] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  if ((sk_kblocks & 3) == 0) {
    const int kb0 = sk_base + wave * NB;
    const auto rw = rsrc(W_pack + ((size_t)n16 * KBLOCKS + (size_t)kb0) * 1024);
    int x_base[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) x_base[t] = (x_row[t] * K + kb0 * 64 + kg * 8) * 2;

    v4i w0[2], w1[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      if (j < NB) {
        w0[j] = BLD(rw, j * 2048 + lane * 16, A_W);
        w1[j] = BLD(rw, j * 2048 + 1024 + lane * 16, A_W);
      }
    }
    for (int blk = 0; blk < NB; blk++) {
      const int j = blk & 1;
      v4i a0[NMT], a1[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        a0[t] = BLD(rx, x_base[t] + blk * 128, 0);
        a1[t] = BLD(rx, x_base[t] + blk * 128 + 64, 0);
      }
      __builtin_amdgcn_sched_barrier(0);
      const v4s bw0 = s01(w0[j]), bw1 = s23(w0[j]), bw2 = s01(w1[j]), bw3 = s23(w1[j]);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0[t]), bw0, acc[t], 0, 0, 0);
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0[t]), bw1, acc[t], 0, 0, 0);
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1[t]), bw2, acc[t], 0, 0, 0);
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1[t]), bw3, acc[t], 0, 0, 0);
      }
      if (blk + 2 < NB) {
        const int nb = blk + 2;
        w0[j] = BLD(rw, nb * 2048 + lane * 16, A_W);
        w1[j] = BLD(rw, nb * 2048 + 1024 + lane * 16, A_W);
      }
    }
  } else {
    const auto rw = rsrc(W_pack + ((size_t)n16 * KBLOCKS + (size_t)sk_base) * 1024);
    int x_base[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) x_base[t] = (x_row[t] * K + sk_base * 64 + kg * 8) * 2;
    int blk = wave;
    if (blk < sk_kblocks) {
      v4i w0 = BLD(rw, blk * 2048 + lane * 16, A_W);
      v4i w1 = BLD(rw, blk * 2048 + 1024 + lane * 16, A_W);
      for (; blk < sk_kblocks; blk += 4) {
        const int nb = blk + 4;
        v4i nw0, nw1;
        if (nb < sk_kblocks) {
          nw0 = BLD(rw, nb * 2048 + lane * 16, A_W);
          nw1 = BLD(rw, nb * 2048 + 1024 + lane * 16, A_W);
        }
        v4i a0[NMT], a1[NMT];
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          a0[t] = BLD(rx, x_base[t] + blk * 128, 0);
          a1[t] = BLD(rx, x_base[t] + blk * 128 + 64, 0);
        }
        __builtin_amdgcn_sched_barrier(0);
        const v4s bw0 = s01(w0), bw1 = s23(w0), bw2 = s01(w1), bw3 = s23(w1);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0[t]), bw0, acc[t], 0, 0, 0);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0[t]), bw1, acc[t], 0, 0, 0);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1[t]), bw2, acc[t], 0, 0, 0);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1[t]), bw3, acc[t], 0, 0, 0);
        }
        if (nb < sk_kblocks) {
          w0 = nw0; w1 = nw1;
        }
      }
    }
  }

  for (int t = 0; t < NMT; t++) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      red[wave][kg * 4 + r][c] = acc[t][r];
    }
    __syncthreads();

    if (tid < 64) {
      const int mr = tid >> 2;
      const int q  = tid & 3;
      const int row = (mt_base + t) * 16 + mr;
      const int col = n16 * 16 + q * 4;
      if (row < M && col < N) {
        v4f ov;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          ov[i] = red[0][mr][q * 4 + i] + red[1][mr][q * 4 + i]
                + red[2][mr][q * 4 + i] + red[3][mr][q * 4 + i];
        }
        *reinterpret_cast<v4f*>(partial + ((int64_t)sk * M + row) * N + col) = ov;
      }
    }
    if (t + 1 < NMT) __syncthreads();
  }
}

// ============================================================================
// Kernel 1: C1 compress + store
// ============================================================================

struct C1Params {
  const uint16_t* x;           // [M, 5120] bf16
  const uint16_t* wkv_w;       // [512, 5120] bf16
  const float* norm_w;         // [512] fp32
  const uint16_t* wk_w;        // [128, 512] bf16 or nullptr
  const float* k_norm_w;       // [128] fp32 or nullptr
  const float* freqs_real;     // [max_pos, 64] fp32
  const void* pos;             // [M] int64 or int32
  const void* c1_out_loc;      // [M] int64 or int32
  uint16_t* kv_scratch;        // [8, MMAX, 512] fp32 partial scratch (reused by Split-K=8 proj + fused C1 norm)
  uint8_t* kv_cache;           // [num_pages, kv_page_stride] uint8
  uint8_t* index_k_cache;      // [num_idx_pages, idx_page_stride] uint8 or nullptr
  int64_t kv_page_stride;
  int64_t idx_page_stride;
  int M;
  int max_pos;
  int kv_page_size;
  int idx_page_size;
  int has_indexer_k;
  int rne;
  int pos_i64;
  int loc_i64;
  float eps;
};

__global__ __launch_bounds__(512, 2) void c1_norm_rope_store_kernel(C1Params p) {
  const int m = blockIdx.x;
  if (m >= p.M) return;

  __shared__ uint16_t latent_lds[KV_DIM];
  __shared__ float tmp_lds[136];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  // Fused Split-K=8 reduction + RMSNorm fp32 across all 512 threads (1 dim/thread)!
  const float* partial = reinterpret_cast<const float*>(p.kv_scratch);
  float s = 0.f;
#pragma unroll
  for (int sk = 0; sk < 8; sk++) {
    s += partial[((int64_t)sk * p.M + m) * KV_DIM + tid];
  }
  const float x0 = f2bf2f(s);
  const float ss = warp_reduce_sum64(x0 * x0);
  if (lane == 0) tmp_lds[wave] = ss;
  __syncthreads();
  const float total_ss = (tmp_lds[0] + tmp_lds[1]) + (tmp_lds[2] + tmp_lds[3])
                       + (tmp_lds[4] + tmp_lds[5]) + (tmp_lds[6] + tmp_lds[7]);
  const float inv_rms = rsqrtf(total_ss * (1.0f / (float)KV_DIM) + p.eps);
  latent_lds[tid] = f2bf(x0 * inv_rms * p.norm_w[tid]);
  __syncthreads();

  int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
  if (pos_m < 0 || pos_m >= p.max_pos) pos_m = 0;
  int64_t loc_m = load_i64_or_i32(p.c1_out_loc, m, p.loc_i64);
  if (loc_m <= 0) return;

  store_latent_to_caches(
      latent_lds, p.wk_w, p.k_norm_w, p.freqs_real + pos_m * KV_ROPE_DIM,
      loc_m, p.kv_cache, p.kv_page_size, p.kv_page_stride,
      p.index_k_cache, p.idx_page_size, p.idx_page_stride,
      p.has_indexer_k, p.rne, p.eps, tmp_lds);
}

// ============================================================================
// Kernel 2: C2 compress + pair pool + store + race-free state write
// ============================================================================

struct C2Params {
  const uint16_t* x;           // [M, 5120] bf16
  const uint16_t* wkv_gate_w;  // [1024, 5120] bf16 ([wkv; wgate])
  const float* norm_w;         // [512] fp32
  const uint16_t* wk_w;        // [128, 512] bf16 or nullptr
  const float* k_norm_w;       // [128] fp32 or nullptr
  const float* freqs_real;     // [max_pos, 64] fp32
  const void* req;             // [M] int64 or int32
  const void* pos;             // [M] int64 or int32
  const void* raw_out_loc;     // [M] int64 or int32
  const void* c2_out_loc;      // [M] int64 or int32
  float* kv_score_scratch;     // [M, 1024] fp32 (reduced output, read by c2_pair_pool & c2_state_write)
  float* state_kv_score;       // [total_state_rows, 1024] fp32
  float* sk_partial;           // [4, MMAX, 1024] fp32 scratch for Split-K=4 proj
  uint8_t* kv_cache;           // [num_pages, kv_page_stride] uint8
  uint8_t* index_k_cache;      // [num_idx_pages, idx_page_stride] uint8 or nullptr
  int64_t kv_page_stride;
  int64_t idx_page_stride;
  int M;
  int max_pos;
  int ring_size;
  int total_state_rows;
  int kv_page_size;
  int idx_page_size;
  int has_indexer_k;
  int rne;
  int req_i64;
  int pos_i64;
  int raw_loc_i64;
  int c2_loc_i64;
  float eps;
};

__global__ __launch_bounds__(512, 2) void c2_pair_pool_store_kernel(C2Params p) {
  const int m = blockIdx.x;
  if (m >= p.M) return;

  __shared__ uint16_t latent_lds[KV_DIM];
  __shared__ float tmp_lds[136];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  const int64_t req_m = load_i64_or_i32(p.req, m, p.req_i64);
  const int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
  const bool pad_m = (load_i64_or_i32(p.raw_out_loc, m, p.raw_loc_i64) <= 0);
  // Fused Split-K=4 reduction of cur_row[m, 0..1023] across 512 threads (1 kv + 1 score per thread)!
  float cv = 0.f;
  float cs = 0.f;
#pragma unroll
  for (int sk = 0; sk < 4; sk++) {
    const float* base = p.sk_partial + ((int64_t)sk * p.M + m) * 1024;
    cv += base[tid];
    cs += base[512 + tid];
  }
  const bool inline_state_write = (p.M < p.ring_size || p.M <= 1);
  if (!pad_m) {
    if (inline_state_write && pos_m >= 0) {
      const int64_t state_loc = req_m * p.ring_size + (pos_m % p.ring_size);
      float* dst = p.state_kv_score + state_loc * 1024;
      dst[tid] = cv;
      dst[512 + tid] = cs;
    } else if (!inline_state_write) {
      float* cur_dst = p.kv_score_scratch + (int64_t)m * 1024;
      cur_dst[tid] = cv;
      cur_dst[512 + tid] = cs;
    }
  }

  const int64_t loc_m = load_i64_or_i32(p.c2_out_loc, m, p.c2_loc_i64);
  if (pad_m || (pos_m & 1) == 0 || loc_m <= 0) return;
  bool in_batch = false;
  if (m > 0) {
    const int64_t req_prev = load_i64_or_i32(p.req, m - 1, p.req_i64);
    const int64_t pos_prev = load_i64_or_i32(p.pos, m - 1, p.pos_i64);
    const bool pad_prev = (load_i64_or_i32(p.raw_out_loc, m - 1, p.raw_loc_i64) <= 0);
    in_batch = (req_m == req_prev) && (pos_m == pos_prev + 1) && !pad_prev;
  }

  float pv = 0.f, ps = 0.f;
  if (in_batch) {
#pragma unroll
    for (int sk = 0; sk < 4; sk++) {
      const float* pbase = p.sk_partial + ((int64_t)sk * p.M + (m - 1)) * 1024;
      pv += pbase[tid];
      ps += pbase[512 + tid];
    }
  } else {
    const int64_t read_pos = pos_m - 1;
    const int64_t state_loc = (read_pos < 0)
        ? (int64_t)(p.total_state_rows - 1)
        : (req_m * p.ring_size + (read_pos % p.ring_size));
    const float* par_row = p.state_kv_score + state_loc * 1024;
    pv = par_row[tid];
    ps = par_row[512 + tid];
  }

  constexpr float LOG2E = 1.44269504088896340736f;
  const float mx = fmaxf(ps, cs);
  const float e_p = __builtin_amdgcn_exp2f((ps - mx) * LOG2E);
  const float e_c = __builtin_amdgcn_exp2f((cs - mx) * LOG2E);
  const float x0 = f2bf2f(fmaf(pv, e_p, cv * e_c) * __builtin_amdgcn_rcpf(e_p + e_c));

  const float ss = warp_reduce_sum64(x0 * x0);
  if (lane == 0) tmp_lds[wave] = ss;
  __syncthreads();
  const float total_ss = (tmp_lds[0] + tmp_lds[1]) + (tmp_lds[2] + tmp_lds[3])
                       + (tmp_lds[4] + tmp_lds[5]) + (tmp_lds[6] + tmp_lds[7]);
  const float inv_rms = rsqrtf(total_ss * (1.0f / (float)KV_DIM) + p.eps);
  latent_lds[tid] = f2bf(x0 * inv_rms * p.norm_w[tid]);
  __syncthreads();

  int64_t group_pos = pos_m - 1;
  if (group_pos < 0 || group_pos >= p.max_pos) group_pos = 0;

  store_latent_to_caches(
      latent_lds, p.wk_w, p.k_norm_w, p.freqs_real + group_pos * KV_ROPE_DIM,
      loc_m, p.kv_cache, p.kv_page_size, p.kv_page_stride,
      p.index_k_cache, p.idx_page_size, p.idx_page_stride,
      p.has_indexer_k, p.rne, p.eps, tmp_lds);
}

__global__ __launch_bounds__(256, 4) void c2_state_write_kernel(C2Params p) {
  const int m = blockIdx.x;
  if (m >= p.M) return;

  bool pad_m = (load_i64_or_i32(p.raw_out_loc, m, p.raw_loc_i64) <= 0);
  if (pad_m) return;

  int64_t req_m = load_i64_or_i32(p.req, m, p.req_i64);
  if (m + p.ring_size < p.M) {
    int64_t req_later = load_i64_or_i32(p.req, m + p.ring_size, p.req_i64);
    bool pad_later = (load_i64_or_i32(p.raw_out_loc, m + p.ring_size, p.raw_loc_i64) <= 0);
    if (req_m == req_later && !pad_later) return;
  }

  int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
  if (pos_m < 0) return;
  int64_t state_loc = req_m * p.ring_size + (pos_m % p.ring_size);

  const v4f* src = reinterpret_cast<const v4f*>(p.kv_score_scratch + (int64_t)m * 1024);
  v4f* dst = reinterpret_cast<v4f*>(p.state_kv_score + state_loc * 1024);
  dst[threadIdx.x] = src[threadIdx.x];  // 256 * 4 = 1024 floats
}

// ============================================================================
// Kernel 3: Indexer Q RoPE + fake_quant_fp4 AND head weights GEMV (1 launch)
// ============================================================================

struct IdxQWParams {
  const uint16_t* q_raw;           // [M, 32, 128] bf16
  const uint16_t* x;               // [M, 5120] bf16
  const uint16_t* weights_proj_w;  // [32, 5120] bf16 packed [2, 80, 2, 4, 16, 8]
  const float* freqs_real;         // [max_pos, 64] fp32
  const void* pos;                 // [M] int64 or int32
  uint16_t* q_out;                 // [M, 32, 128] bf16
  uint16_t* w_out;                 // [M, 32] bf16
  float* w_partial;                // [8, MMAX, 32] fp32 Split-K=8 scratch
  uint32_t* w_done_cnt;            // [MMAX/16 * 2] uint32 zeroed counters (self-resetting!)
  int M;
  int max_pos;
  int pos_i64;
  float head_weight_scale;
};

// ============================================================================
// Kernel 3: Fused Indexer Q RoPE + fake_quant_fp4 AND Split-K=8 BF16-MFMA head weights!
// Grid: (max(M, ceil(M/16)), 16 + 16), Block: 256:
//   - by in 0..15: Q RoPE + fake_quant_fp4 for row m=blockIdx.x, 2 heads/WG!
//   - by in 16..31: Split-K=8 for weights_proj [32, 5120] (n16 = (by-16)>>3 in 0..1,
//     sk = (by-16)&7 in 0..7 -> 16 WGs x 20 KB/WG instead of 2 WGs x 160 KB/WG!!).
//     Each split computes 10 K64 blocks across 4 waves (2..3 blocks/wave!), stores its
//     [16, 16] fp32 partial into `w_partial[sk, m, n16*16..]`, releases with `s_waitcnt vmcnt(0)`
//     + L2-coherent `atomicAdd` on `w_done_cnt` (A_SC1!), and the LAST split reduces all 8
//     partials directly into `w_out` and resets `w_done_cnt = 0`! ZERO extra kernel launch!
// ============================================================================
template <int NMT>
__global__ __launch_bounds__(256, 4) void indexer_q_w_prep_kernel(IdxQWParams p) {
  const int bx = blockIdx.x;
  const int by = blockIdx.y;
  const int tid = threadIdx.x;  // 0..255

  if (by < 16) {
    const int m = bx;
    if (m >= p.M) return;
    // 256 threads handle 2 heads: h = by*2 + (tid >> 7), dim d = tid & 127.
    const int h = by * 2 + (tid >> 7);
    const int d = tid & 127;
    const int64_t row_off = ((int64_t)m * IDX_HEADS + h) * IDX_DIM;
    const uint16_t* q_row = p.q_raw + row_off;
    float v = bf2f(q_row[d]);
    const float v_partner = __shfl_xor(v, 1, 64);
    if (d >= 64) {
      int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
      if (pos_m < 0 || pos_m >= p.max_pos) pos_m = 0;
      const float* fr_row = p.freqs_real + pos_m * IDX_ROPE_DIM;
      const int pair = (d - 64) >> 1;
      const bool is_im = ((d - 64) & 1) != 0;
      const float re = is_im ? v_partner : v;
      const float im = is_im ? v : v_partner;
      const float fr = fr_row[2 * pair];
      const float fi = fr_row[2 * pair + 1];
      const float rot = is_im ? fmaf(re, fi, im * fr) : fmaf(re, fr, -(im * fi));
      v = f2bf2f(rot);
    }
    // Per-32 UE8M0 fake_quant_fp4 (exact power-of-2 inv_scale, zero division!)
    const float amax = subwarp_reduce_max32(fabsf(v));
    const float s_raw = fmaxf(amax, FP4_AMAX_FLOOR) * (1.0f / 6.0f);
    const int32_t exp = ceil_ue8m0_exp_raw(s_raw);
    const float scale = __uint_as_float((uint32_t)exp << 23);
    const float inv_s = inv_scale_ue8m0(exp);
    const float deq = round_fp4_e2m1(v * inv_s) * scale;
    p.q_out[row_off + d] = f2bf(deq);
  } else {
    // by in 16..31 -> n16 = (by - 16) >> 3 (0..1), sk = (by - 16) & 7 (0..7)
    const int mt_base = bx * NMT;
    if (mt_base * 16 >= p.M) return;
    const int n16 = (by - 16) >> 3;
    const int sk  = (by - 16) & 7;
    __shared__ float red[4][16][16];

    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int kg = lane >> 4;
    const int c = lane & 15;

    constexpr int KBLOCKS = HIDDEN_DIM / 64;  // 80
    constexpr int SK = 8;
    constexpr int SK_BLK = KBLOCKS / SK;      // 10 K64 blocks per split!
    const int sk_base = sk * SK_BLK;

    const auto rx = rsrc(p.x);
    const auto rw = rsrc(p.weights_proj_w + ((size_t)n16 * KBLOCKS + (size_t)sk_base) * 1024);
    int x_base[NMT];
    v4f acc[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int row_c = (mt_base + t) * 16 + c;
      const int rc = (row_c < p.M) ? row_c : 0;
      x_base[t] = (rc * HIDDEN_DIM + sk_base * 64 + kg * 8) * 2;
      acc[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }

    int blk = wave;
    if (blk < SK_BLK) {
      v4i w0 = BLD(rw, blk * 2048 + lane * 16, 2);
      v4i w1 = BLD(rw, blk * 2048 + 1024 + lane * 16, 2);
      for (; blk < SK_BLK; blk += 4) {
        const int nb = blk + 4;
        v4i nw0, nw1;
        if (nb < SK_BLK) {
          nw0 = BLD(rw, nb * 2048 + lane * 16, 2);
          nw1 = BLD(rw, nb * 2048 + 1024 + lane * 16, 2);
        }
        v4i a0[NMT], a1[NMT];
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          a0[t] = BLD(rx, x_base[t] + blk * 128, 0);
          a1[t] = BLD(rx, x_base[t] + blk * 128 + 64, 0);
        }
        __builtin_amdgcn_sched_barrier(0);
        const v4s bw0 = s01(w0), bw1 = s23(w0), bw2 = s01(w1), bw3 = s23(w1);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0[t]), bw0, acc[t], 0, 0, 0);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0[t]), bw1, acc[t], 0, 0, 0);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1[t]), bw2, acc[t], 0, 0, 0);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1[t]), bw3, acc[t], 0, 0, 0);
        }
        if (nb < SK_BLK) {
          w0 = nw0; w1 = nw1;
        }
      }
    }

    const auto rp = rsrc(p.w_partial);
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        red[wave][kg * 4 + r][c] = acc[t][r];
      }
      __syncthreads();
      if (tid < 64) {
        const int mr = tid >> 2;
        const int q  = tid & 3;
        const int row = (mt_base + t) * 16 + mr;
        const int h = n16 * 16 + q * 4;
        if (row < p.M) {
          v4f ov;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            ov[i] = red[0][mr][q * 4 + i] + red[1][mr][q * 4 + i]
                  + red[2][mr][q * 4 + i] + red[3][mr][q * 4 + i];
          }
          const int byte_off = (((int)sk * p.M + row) * IDX_HEADS + h) * 4;
          __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, ov), rp, byte_off, 0, A_SC1);
        }
      }
      if (t + 1 < NMT) __syncthreads();
    }
    // Release fence: flush all buffer stores to L2 before incrementing done counter!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    __shared__ uint32_t is_last;
    if (tid == 0) {
      uint32_t* cnt_ptr = p.w_done_cnt + bx * 2 + n16;
      uint32_t prev = atomic_add_l2(cnt_ptr, 1u);
      is_last = (prev == (uint32_t)(SK - 1)) ? 1u : 0u;
      if (is_last) {
        __builtin_amdgcn_raw_buffer_store_b32(0, rsrc(cnt_ptr), 0, 0, A_SC1);
      }
    }
    __syncthreads();

    if (is_last && tid < 64) {
      const int mr = tid >> 2;
      const int q  = tid & 3;
      const int h = n16 * 16 + q * 4;
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int row = (mt_base + t) * 16 + mr;
        if (row < p.M) {
          v4f sum = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int s = 0; s < SK; s++) {
            const int byte_off = (((int)s * p.M + row) * IDX_HEADS + h) * 4;
            sum += __builtin_bit_cast(v4f, BLD(rp, byte_off, A_SC1));
          }
          const float s0 = f2bf2f(sum[0]) * p.head_weight_scale;
          const float s1 = f2bf2f(sum[1]) * p.head_weight_scale;
          const float s2 = f2bf2f(sum[2]) * p.head_weight_scale;
          const float s3 = f2bf2f(sum[3]) * p.head_weight_scale;
          const v2i pkt = {
              (int)((uint32_t)f2bf(s0) | ((uint32_t)f2bf(s1) << 16)),
              (int)((uint32_t)f2bf(s2) | ((uint32_t)f2bf(s3) << 16)),
          };
          *reinterpret_cast<v2i*>(p.w_out + (int64_t)row * IDX_HEADS + h) = pkt;
        }
      }
    }
  }
}
// ============================================================================
// Kernel 4: Paged FP4 Index Logits (Full + Candidate-Consumer + Fused Block Max)
// ============================================================================

struct IdxLogitsParams {
  const uint16_t* q;              // [M, 32, 128] bf16
  const uint16_t* w;              // [M, 32] bf16
  const void* req;                // [M] int64 or int32
  const void* pos;                // [M] int64 or int32
  const int32_t* req_to_token;    // [max_reqs, req_stride] int32
  const uint8_t* index_k_cache;   // [num_pages, idx_page_stride] uint8
  const int32_t* cand_blocks;     // [M, cand_n_blocks] int32, or nullptr (full mode)
  float* out_scores;              // [M, out_stride] fp32
  float* block_max_out;           // [M, block_max_stride] fp32, or nullptr
  int64_t idx_page_stride;
  int M;
  int lmax;
  int ratio;
  int req_stride;
  int idx_page_size;
  int cand_n_blocks;
  int block_size;
  int out_stride;
  int block_max_stride;
  int req_i64;
  int pos_i64;
};

__global__ __launch_bounds__(256, 2) void fp4_index_logits_paged_kernel(IdxLogitsParams p) {
  const int tile_idx = blockIdx.x;
  const int m = blockIdx.y;
  if (m >= p.M) return;

  const int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
  const int n_vis = min((int)((pos_m + 1) / p.ratio), p.lmax);
  const int tile_start = tile_idx * 64;

  const bool cand_mode = (p.cand_blocks != nullptr);
  if (!cand_mode) {
    // Early-exit entire invisible tiles, AND skip scoring completely when n_vis <= 512
    // (all visible compressed slots are selected without needing scores, and candidate_source
    // selects all blocks 0..ceil(n_vis/8)-1 too!).
    if (n_vis <= 512 || tile_start >= n_vis) return;
  } else {
    if (n_vis <= 512 || tile_start >= p.cand_n_blocks * p.block_size) return;
  }

  const int tid = threadIdx.x;
  const int wave = tid >> 6;   // 0..3
  const int lane = tid & 63;   // 0..63
  const int l16 = lane & 15;   // 0..15
  const int g4 = lane >> 4;    // 0..3

  const int64_t req_m = load_i64_or_i32(p.req, m, p.req_i64);
  const int32_t* req_row = p.req_to_token + req_m * p.req_stride;

  // LDS: K_lds[64][136] bf16 (17408 B) + Q_lds[32][136] bf16 (8704 B) + valid[64] + red[4][4][16]
  __shared__ uint16_t k_lds[64][136];
  __shared__ uint16_t q_lds[32][136];
  __shared__ uint8_t valid_lds[64];
  __shared__ float w_lds[32];
  __shared__ float red_lds[4][4][16];
  __shared__ float logit_lds[64];

  // Cooperative load W[m, 0..31] and Q[m, 0..31, 0..127]
  if (tid < 32) {
    w_lds[tid] = bf2f(p.w[(int64_t)m * IDX_HEADS + tid]);
  }
  const uint16_t* q_base = p.q + (int64_t)m * IDX_HEADS * IDX_DIM;
  for (int i = tid; i < 32 * 32; i += 256) {
    int h = i >> 5;
    int d4 = (i & 31) << 2;
    *reinterpret_cast<uint64_t*>(&q_lds[h][d4]) =
        *reinterpret_cast<const uint64_t*>(&q_base[h * IDX_DIM + d4]);
  }

  // Cooperative load & dequantize 64 K rows (4 threads per K row -> 16 payload bytes = 32 dims/thread)
  {
    const int k_row = tid >> 2;        // 0..63
    const int blk32 = tid & 3;         // 0..3 (each thread handles 1 block of 32 dims = 16 bytes)
    int l_pos = -1;
    bool is_valid = false;
    if (!cand_mode) {
      l_pos = tile_start + k_row;
      is_valid = (l_pos < n_vis);
    } else {
      int c_idx = tile_start + k_row;
      int total_c = p.cand_n_blocks * p.block_size;
      if (c_idx < total_c) {
        int blk = p.cand_blocks[(int64_t)m * p.cand_n_blocks + (c_idx / p.block_size)];
        if (blk >= 0) {
          l_pos = blk * p.block_size + (c_idx % p.block_size);
          is_valid = (l_pos >= 0 && l_pos < n_vis);
        }
      }
    }
    if (blk32 == 0) valid_lds[k_row] = is_valid ? 1u : 0u;

    uint16_t* dst = &k_lds[k_row][blk32 * 32];
    if (is_valid) {
      int64_t slot = (int64_t)req_row[l_pos * p.ratio] / p.ratio;
      int64_t page = slot / p.idx_page_size;
      int64_t off = slot % p.idx_page_size;
      const uint8_t* page_ptr = p.index_k_cache + page * p.idx_page_stride;
      const uint32_t exp = (uint32_t)page_ptr[(int64_t)p.idx_page_size * 64 + off * 4 + blk32];
      const v4i raw_pay = *reinterpret_cast<const v4i*>(page_ptr + off * 64 + blk32 * 16);
      const uint32_t words[4] = {(uint32_t)raw_pay[0], (uint32_t)raw_pay[1], (uint32_t)raw_pay[2], (uint32_t)raw_pay[3]};
      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst);
      if (exp >= 2u && exp <= 252u) {
        const uint32_t exp_m1_sh7 = (exp - 1u) << 7;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t v = words[w];
#pragma unroll
          for (int bi = 0; bi < 4; ++bi) {
            const uint32_t b = (v >> (bi * 8)) & 0xFFu;
            const uint32_t lo = e2m1_scaled_to_bf16_u16_fast(b & 0xFu, exp_m1_sh7);
            const uint32_t hi = e2m1_scaled_to_bf16_u16_fast(b >> 4, exp_m1_sh7);
            dst_u32[w * 4 + bi] = lo | (hi << 16);
          }
        }
      } else {
        const float scale = __uint_as_float(exp << 23);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t v = words[w];
#pragma unroll
          for (int bi = 0; bi < 4; ++bi) {
            const uint32_t b = (v >> (bi * 8)) & 0xFFu;
            const uint32_t lo = (uint32_t)f2bf(e2m1_decode(b & 0xFu) * scale);
            const uint32_t hi = (uint32_t)f2bf(e2m1_decode(b >> 4) * scale);
            dst_u32[w * 4 + bi] = lo | (hi << 16);
          }
        }
      }
    } else {
      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
      for (int i = 0; i < 16; ++i) dst_u32[i] = 0u;
    }
  }
  __syncthreads();

  // Compute Q[32, 128] @ K[64, 128]^T via CDNA3 16x16x16 BF16 MFMA.
  // Wave `wave` (0..3) owns K columns `k_base = wave * 16 .. wave * 16 + 15`.
  // In v_mfma_f32_16x16x16bf16_1k(a, b, c):
  //   A[16, 16]: lane (l16, g4) supplies A[row=l16, k=g4*4..g4*4+3] -> here A = K^T? No:
  //   Put A = K_tile[16, 128] (rows = k_col 0..15) and B = Q_tile[16, 128] (cols = head 0..15),
  //   OR A = Q_tile[16, 128] (rows = head 0..15) and B = K_tile[16, 128] (cols = k_col 0..15).
  //   With A = Q_tile (16 heads), B = K_tile (16 K cols):
  //   Output C[h, k]: lane (l16, g4) holds C[h = g4*4 + i, k = l16] for i = 0..3!
  //   That means each lane holds 4 heads for a SINGLE K column `k = l16`!
  const int k_col = wave * 16 + l16;
  float h_sum = 0.0f;

#pragma unroll
  for (int h_blk = 0; h_blk < 2; ++h_blk) {
    const int h_base = h_blk * 16;
    v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int d = 0; d < IDX_DIM; d += 16) {
      v4s a_vec, b_vec;
      const int d_off = d + g4 * 4;
      *reinterpret_cast<uint64_t*>(&a_vec) =
          *reinterpret_cast<const uint64_t*>(&q_lds[h_base + l16][d_off]);
      *reinterpret_cast<uint64_t*>(&b_vec) =
          *reinterpret_cast<const uint64_t*>(&k_lds[k_col][d_off]);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec, b_vec, acc, 0, 0, 0);
    }
    // Exact reference rounding: bf16 dot -> relu -> * bf16 weight -> bf16 -> sum
    const int h0 = h_base + g4 * 4;
    float s0 = f2bf2f(fmaxf(f2bf2f(acc[0]), 0.0f) * w_lds[h0 + 0]);
    float s1 = f2bf2f(fmaxf(f2bf2f(acc[1]), 0.0f) * w_lds[h0 + 1]);
    float s2 = f2bf2f(fmaxf(f2bf2f(acc[2]), 0.0f) * w_lds[h0 + 2]);
    float s3 = f2bf2f(fmaxf(f2bf2f(acc[3]), 0.0f) * w_lds[h0 + 3]);
    h_sum += (s0 + s1) + (s2 + s3);
  }

  red_lds[wave][g4][l16] = h_sum;
  __syncthreads();

  if (g4 == 0) {
    float total = red_lds[wave][0][l16] + red_lds[wave][1][l16]
                + red_lds[wave][2][l16] + red_lds[wave][3][l16];
    float logit = valid_lds[k_col] ? f2bf2f(total) : -INFINITY;
    logit_lds[k_col] = logit;
    int out_pos = tile_start + k_col;
    if (out_pos < p.out_stride) {
      p.out_scores[(int64_t)m * p.out_stride + out_pos] = logit;
    }
  }

  // Fused Level-1 Block Max for candidate-source layer (full mode, block_size == 8)
  if (!cand_mode && p.block_max_out != nullptr) {
    __syncthreads();
    const int num_blk_in_tile = 64 / p.block_size;
    if (tid < num_blk_in_tile) {
      int blk_global = (tile_start / p.block_size) + tid;
      int last_blk = (n_vis > 0) ? ((n_vis - 1) / p.block_size) : -1;
      if (blk_global < p.block_max_stride && blk_global <= last_blk) {
        float bmax = -INFINITY;
        if (blk_global == last_blk) {
          bmax = INFINITY;
        } else {
          int base = tid * p.block_size;
          for (int i = 0; i < p.block_size; ++i) {
            bmax = fmaxf(bmax, logit_lds[base + i]);
          }
        }
        p.block_max_out[(int64_t)m * p.block_max_stride + blk_global] = bmax;
      }
    }
  }
}

// ============================================================================
// Kernel 5: GPU Top-K + sorted slot transform + candidate block selection
// ============================================================================

struct IdxTopKParams {
  const float* scores;            // [M, score_stride] fp32 (full scores or cand_scores)
  const float* block_max;         // [M, block_max_stride] fp32 or nullptr
  const void* req;                // [M] int64 or int32
  const void* pos;                // [M] int64 or int32
  const int32_t* req_to_token;    // [max_reqs, req_stride] int32
  const int32_t* cand_blocks_in;  // [M, cand_n_blocks] int32 or nullptr (Mode A vs Mode B)
  int32_t* out_page_indices;      // [M, out_stride] int32
  int32_t* cand_blocks_out;       // [M, topk_blocks] int32 or nullptr
  int M;
  int lmax;
  int ratio;
  int req_stride;
  int score_stride;
  int block_max_stride;
  int out_stride;
  int topk;
  int topk_blocks;
  int cand_n_blocks;
  int block_size;
  int req_i64;
  int pos_i64;
};

// Ultra-fast wave64-shuffle + LDS bitonic sort of `N_POW2` int32 values ascending (256 threads).
// Stages k=2..64 run in wave64 registers via __shfl_xor (ZERO LDS traffic, ZERO barriers!).
// Only stages k=128, 256, 512 need LDS (~7 barriers total instead of 45 -> ~6x faster!).
__device__ __forceinline__ void bitonic_sort_i32_asc(int32_t* arr, int N_POW2) {
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  if (N_POW2 == 512) {
    auto sort64_reg = [&](int base, bool dir_asc) {
      int32_t v = arr[base + tid];
#pragma unroll
      for (int k = 2; k <= 64; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor(v, j, 64);
          const bool asc_stage = (k == 64) ? dir_asc : ((lane & k) == 0);
          const bool want_min = ((lane & j) == 0) ? asc_stage : !asc_stage;
          v = want_min ? min(v, other) : max(v, other);
        }
      }
      arr[base + tid] = v;
    };
    sort64_reg(0,   (wave & 1) == 0);
    sort64_reg(256, (wave & 1) == 0);
    bar();

#pragma unroll
    for (int k = 128; k <= 512; k <<= 1) {
      for (int j = k >> 1; j >= 64; j >>= 1) {
        const int block_sz = j << 1;
        const int blk_id = tid / j;
        const int blk_off = tid - blk_id * j;
        const int idx = blk_id * block_sz + blk_off;
        const int ixj = idx + j;
        const int32_t a = arr[idx];
        const int32_t b = arr[ixj];
        const bool asc = ((idx & k) == 0);
        if ((asc && a > b) || (!asc && a < b)) {
          arr[idx] = b;
          arr[ixj] = a;
        }
        bar();
      }
      auto finish_wave64 = [&](int base) {
        const int gidx = base + tid;
        const bool asc = ((gidx & k) == 0);
        int32_t v = arr[gidx];
#pragma unroll
        for (int j = 32; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor(v, j, 64);
          const bool want_min = ((lane & j) == 0) ? asc : !asc;
          v = want_min ? min(v, other) : max(v, other);
        }
        arr[gidx] = v;
      };
      finish_wave64(0);
      finish_wave64(256);
      if (k < 512) bar();
    }
    bar();
    return;
  }
  for (int k = 2; k <= N_POW2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int idx = tid; idx < N_POW2; idx += 256) {
        int ixj = idx ^ j;
        if (ixj > idx) {
          int32_t a = arr[idx];
          int32_t b = arr[ixj];
          bool asc = ((idx & k) == 0);
          if ((asc && a > b) || (!asc && a < b)) {
            arr[idx] = b;
            arr[ixj] = a;
          }
        }
      }
      bar();
    }
  }
}

__device__ __forceinline__ void bitonic_sort_kv_desc(uint32_t* keys, int32_t* vals, int N_POW2) {
  const int tid = threadIdx.x;
  for (int k = 2; k <= N_POW2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int idx = tid; idx < N_POW2; idx += 256) {
        int ixj = idx ^ j;
        if (ixj > idx) {
          uint32_t ka = keys[idx], kb = keys[ixj];
          int32_t va = vals[idx], vb = vals[ixj];
          bool desc = ((idx & k) == 0);
          bool swap_it = desc ? (ka < kb || (ka == kb && va > vb))
                              : (ka > kb || (ka == kb && va < vb));
          if (swap_it) {
            keys[idx] = kb; keys[ixj] = ka;
            vals[idx] = vb; vals[ixj] = va;
          }
        }
      }
      bar();
    }
  }
}

// Wave64 inclusive scan via 6 shfl_up steps (zero LDS, zero barriers!)
__device__ __forceinline__ uint32_t wave_inc_scan64(uint32_t v, int lane) {
  uint32_t t;
  t = __shfl_up(v, 1, 64);  if (lane >= 1)  v += t;
  t = __shfl_up(v, 2, 64);  if (lane >= 2)  v += t;
  t = __shfl_up(v, 4, 64);  if (lane >= 4)  v += t;
  t = __shfl_up(v, 8, 64);  if (lane >= 8)  v += t;
  t = __shfl_up(v, 16, 64); if (lane >= 16) v += t;
  t = __shfl_up(v, 32, 64); if (lane >= 32) v += t;
  return v;
}

__device__ __forceinline__ uint32_t u32_to_ordered(uint32_t u) {
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Ultra-fast vectorized BF16-aware 2-pass (or general 4-pass) MSB-first radix Top-K!
//   - 128-bit `v4i` loads (2x v4i = 2048 floats/iter!)
//   - 1-barrier 256-bin wave-scan descending bucket selection (replaces 4-barrier scan!)
//   - Single fused 2048-elem/iter sorted GT+EQ gather (ZERO global atomics, reads `arr` ONCE for gather!)
//   - When `k <= 1024` AND `out_sorted == true`: O(log K) zero-barrier parallel merge of sorted GT + EQ
//     (eliminates 3.24 us bitonic sort completely! Output `out_idx[0..k-1]` is ALREADY sorted ascending!)
//   - For arbitrary `k` (e.g. `topk_blocks == 2048` into global `cb_out`): falls back cleanly to
//     direct output write (`gt` then `eq` into `out_idx`).
__device__ __forceinline__ void radix_topk_select(
    const float* __restrict__ arr,
    int n,
    int k,
    int32_t* __restrict__ out_idx,
    uint32_t* __restrict__ hist_lds,     // 1024 uint32 = 4 waves x 256 bins (4 KB)
    uint32_t* __restrict__ state_lds,    // >= 16 uint32
    bool sort_asc = false,
    int32_t* __restrict__ tmp_gt_lds = nullptr) {  // >= k int32 if sort_asc
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  uint32_t* const my_hist = hist_lds + wave * 256;
  if (tid == 0) {
    state_lds[0] = 0u;
    state_lds[1] = (uint32_t)k;
    state_lds[4] = 0u;
  }
  bar();

  // 1-barrier 256-bin descending scan via wave64 shfl_up!
  auto select_bucket_1bar = [&](uint32_t shift, uint32_t cur_prefix) {
    const uint32_t rev_b = 255u - (uint32_t)tid;
    const uint32_t cnt = hist_lds[rev_b] + hist_lds[256u + rev_b]
                       + hist_lds[512u + rev_b] + hist_lds[768u + rev_b];
    const uint32_t w_inc = wave_inc_scan64(cnt, lane);
    if (lane == 63) state_lds[12 + wave] = w_inc;
    bar();
    uint32_t w_off = 0u;
    if (wave >= 1) w_off += state_lds[12];
    if (wave >= 2) w_off += state_lds[13];
    if (wave >= 3) w_off += state_lds[14];
    const uint32_t tot_inc = w_off + w_inc;
    const uint32_t tot_exc = tot_inc - cnt;
    const uint32_t rem = state_lds[1];
    if (tot_exc < rem && tot_inc >= rem) {
      state_lds[0] = cur_prefix | (rev_b << shift);
      state_lds[1] = rem - tot_exc;
    }
    bar();
  };

  const bool aligned16 = ((((uintptr_t)arr) & 15u) == 0u);
  const int n4 = aligned16 ? (n >> 2) : 0;
  const v4i* arr4 = reinterpret_cast<const v4i*>(arr);
  const int tail_base = n4 << 2;

  // Pass 0
  {
#pragma unroll
    for (int w = 0; w < 4; ++w) hist_lds[w * 256 + tid] = 0u;
    bar();
    uint32_t low_or = 0u;
    int i4 = tid;
    for (; i4 + 256 < n4; i4 += 512) {
      const v4i v0 = arr4[i4];
      const v4i v1 = arr4[i4 + 256];
      const uint32_t u0 = (uint32_t)v0[0], u1 = (uint32_t)v0[1], u2 = (uint32_t)v0[2], u3 = (uint32_t)v0[3];
      const uint32_t u4 = (uint32_t)v1[0], u5 = (uint32_t)v1[1], u6 = (uint32_t)v1[2], u7 = (uint32_t)v1[3];
      low_or |= (u0 | u1 | u2 | u3 | u4 | u5 | u6 | u7) & 0xFFFFu;
      atomicAdd(&my_hist[u32_to_ordered(u0) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u1) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u2) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u3) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u4) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u5) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u6) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u7) >> 24], 1u);
    }
    if (i4 < n4) {
      const v4i v0 = arr4[i4];
      const uint32_t u0 = (uint32_t)v0[0], u1 = (uint32_t)v0[1], u2 = (uint32_t)v0[2], u3 = (uint32_t)v0[3];
      low_or |= (u0 | u1 | u2 | u3) & 0xFFFFu;
      atomicAdd(&my_hist[u32_to_ordered(u0) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u1) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u2) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered(u3) >> 24], 1u);
    }
    for (int i = tail_base + tid; i < n; i += 256) {
      const uint32_t u = __float_as_uint(arr[i]);
      low_or |= u & 0xFFFFu;
      atomicAdd(&my_hist[u32_to_ordered(u) >> 24], 1u);
    }
    if (__any(low_or != 0u) && lane == 0) {
      atomicOr(&state_lds[4], 1u);
    }
    bar();
    select_bucket_1bar(24u, 0u);
  }

  // Pass 1 (and 2, 3 only if low16 non-zero)
  const int max_pass = (state_lds[4] != 0u) ? 4 : 2;
  for (int pass = 1; pass < max_pass; ++pass) {
    const uint32_t shift = (uint32_t)(24 - pass * 8);
    const uint32_t mask = ~0u << (32 - pass * 8);
    const uint32_t prefix = state_lds[0];
#pragma unroll
    for (int w = 0; w < 4; ++w) hist_lds[w * 256 + tid] = 0u;
    bar();
    int j4 = tid;
    for (; j4 + 256 < n4; j4 += 512) {
      const v4i v0 = arr4[j4];
      const v4i v1 = arr4[j4 + 256];
      const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]), k1 = u32_to_ordered((uint32_t)v0[1]);
      const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]), k3 = u32_to_ordered((uint32_t)v0[3]);
      const uint32_t k4 = u32_to_ordered((uint32_t)v1[0]), k5 = u32_to_ordered((uint32_t)v1[1]);
      const uint32_t k6 = u32_to_ordered((uint32_t)v1[2]), k7 = u32_to_ordered((uint32_t)v1[3]);
      if ((k0 & mask) == prefix) atomicAdd(&my_hist[(k0 >> shift) & 0xFFu], 1u);
      if ((k1 & mask) == prefix) atomicAdd(&my_hist[(k1 >> shift) & 0xFFu], 1u);
      if ((k2 & mask) == prefix) atomicAdd(&my_hist[(k2 >> shift) & 0xFFu], 1u);
      if ((k3 & mask) == prefix) atomicAdd(&my_hist[(k3 >> shift) & 0xFFu], 1u);
      if ((k4 & mask) == prefix) atomicAdd(&my_hist[(k4 >> shift) & 0xFFu], 1u);
      if ((k5 & mask) == prefix) atomicAdd(&my_hist[(k5 >> shift) & 0xFFu], 1u);
      if ((k6 & mask) == prefix) atomicAdd(&my_hist[(k6 >> shift) & 0xFFu], 1u);
      if ((k7 & mask) == prefix) atomicAdd(&my_hist[(k7 >> shift) & 0xFFu], 1u);
    }
    if (j4 < n4) {
      const v4i v0 = arr4[j4];
      const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]), k1 = u32_to_ordered((uint32_t)v0[1]);
      const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]), k3 = u32_to_ordered((uint32_t)v0[3]);
      if ((k0 & mask) == prefix) atomicAdd(&my_hist[(k0 >> shift) & 0xFFu], 1u);
      if ((k1 & mask) == prefix) atomicAdd(&my_hist[(k1 >> shift) & 0xFFu], 1u);
      if ((k2 & mask) == prefix) atomicAdd(&my_hist[(k2 >> shift) & 0xFFu], 1u);
      if ((k3 & mask) == prefix) atomicAdd(&my_hist[(k3 >> shift) & 0xFFu], 1u);
    }
    for (int i = tail_base + tid; i < n; i += 256) {
      const uint32_t key = float_to_ordered(arr[i]);
      if ((key & mask) == prefix) atomicAdd(&my_hist[(key >> shift) & 0xFFu], 1u);
    }
    bar();
    select_bucket_1bar(shift, prefix);
  }

  const uint32_t thresh = (state_lds[4] != 0u)
      ? state_lds[0]
      : ((state_lds[0] & 0x80000000u) ? state_lds[0] : (state_lds[0] | 0xFFFFu));

  // Fast single-pass fused GT + EQ sorted gather when k <= 1024 (reuses dead hist_lds[0..1023] for EQ!)
  if (k <= 1024) {
    int32_t* const eq_lds = reinterpret_cast<int32_t*>(hist_lds);
    int32_t* const gt_dst = (sort_asc && tmp_gt_lds != nullptr) ? tmp_gt_lds : out_idx;
    uint32_t gt_tot = 0u;
    uint32_t eq_tot = 0u;

    for (int base = 0; base < n; base += 2048) {
      const int i0 = base + tid * 8;
      uint32_t gmask = 0u, emask = 0u;
      if (aligned16 && i0 + 8 <= n) {
        const v4i v0 = arr4[i0 >> 2];
        const v4i v1 = arr4[(i0 >> 2) + 1];
        const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]), k1 = u32_to_ordered((uint32_t)v0[1]);
        const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]), k3 = u32_to_ordered((uint32_t)v0[3]);
        const uint32_t k4 = u32_to_ordered((uint32_t)v1[0]), k5 = u32_to_ordered((uint32_t)v1[1]);
        const uint32_t k6 = u32_to_ordered((uint32_t)v1[2]), k7 = u32_to_ordered((uint32_t)v1[3]);
        gmask = ((k0 > thresh) ? 1u : 0u) | ((k1 > thresh) ? 2u : 0u)
              | ((k2 > thresh) ? 4u : 0u) | ((k3 > thresh) ? 8u : 0u)
              | ((k4 > thresh) ? 16u : 0u) | ((k5 > thresh) ? 32u : 0u)
              | ((k6 > thresh) ? 64u : 0u) | ((k7 > thresh) ? 128u : 0u);
        emask = ((k0 == thresh) ? 1u : 0u) | ((k1 == thresh) ? 2u : 0u)
              | ((k2 == thresh) ? 4u : 0u) | ((k3 == thresh) ? 8u : 0u)
              | ((k4 == thresh) ? 16u : 0u) | ((k5 == thresh) ? 32u : 0u)
              | ((k6 == thresh) ? 64u : 0u) | ((k7 == thresh) ? 128u : 0u);
      } else {
        for (int c = 0; c < 8; ++c) {
          if (i0 + c < n) {
            const uint32_t kk = float_to_ordered(arr[i0 + c]);
            if (kk > thresh) gmask |= (1u << c);
            else if (kk == thresh) emask |= (1u << c);
          }
        }
      }
      const uint32_t gc = __popc(gmask);
      const uint32_t ec = __popc(emask);
      const uint32_t g_inc = wave_inc_scan64(gc, lane);
      const uint32_t e_inc = wave_inc_scan64(ec, lane);
      if (lane == 63) {
        state_lds[4 + wave] = g_inc;
        state_lds[8 + wave] = e_inc;
      }
      bar();
      uint32_t gw_off = 0u, ew_off = 0u;
      if (wave >= 1) { gw_off += state_lds[4]; ew_off += state_lds[8]; }
      if (wave >= 2) { gw_off += state_lds[5]; ew_off += state_lds[9]; }
      if (wave >= 3) { gw_off += state_lds[6]; ew_off += state_lds[10]; }
      uint32_t g_pos = gt_tot + gw_off + (g_inc - gc);
      uint32_t e_pos = eq_tot + ew_off + (e_inc - ec);
      while (gmask) {
        const int c = __ffs(gmask) - 1;
        gmask &= (gmask - 1u);
        if ((int)g_pos < k) gt_dst[g_pos] = i0 + c;
        g_pos++;
      }
      if ((int)eq_tot < k) {
        while (emask) {
          const int c = __ffs(emask) - 1;
          emask &= (emask - 1u);
          if ((int)e_pos < k) eq_lds[e_pos] = i0 + c;
          e_pos++;
        }
      }
      gt_tot += state_lds[4] + state_lds[5] + state_lds[6] + state_lds[7];
      eq_tot += state_lds[8] + state_lds[9] + state_lds[10] + state_lds[11];
      if (base + 2048 < n) bar();
    }
    bar();

    const int gt_cnt = min((int)gt_tot, k);
    const int need_eq = k - gt_cnt;
    if (sort_asc && tmp_gt_lds != nullptr) {
      // O(log K) zero-barrier parallel merge of two strictly ascending arrays!
      if (need_eq == 0) {
        for (int j = tid; j < k; j += 256) out_idx[j] = gt_dst[j];
      } else if (gt_cnt == 0) {
        for (int j = tid; j < k; j += 256) out_idx[j] = eq_lds[j];
      } else {
        for (int j = tid; j < gt_cnt; j += 256) {
          const int32_t val = gt_dst[j];
          int lo = 0, hi = need_eq;
          while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (eq_lds[mid] < val) lo = mid + 1; else hi = mid;
          }
          out_idx[j + lo] = val;
        }
        for (int j = tid; j < need_eq; j += 256) {
          const int32_t val = eq_lds[j];
          int lo = 0, hi = gt_cnt;
          while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (gt_dst[mid] < val) lo = mid + 1; else hi = mid;
          }
          out_idx[j + lo] = val;
        }
      }
      bar();
    } else if (need_eq > 0) {
      for (int j = tid; j < need_eq; j += 256) {
        out_idx[gt_cnt + j] = eq_lds[j];
      }
      bar();
    }
    return;
  }

  // General k > 1024 path (e.g. cand_blocks_out with topk_blocks == 2048)
  if (tid == 0) {
    state_lds[2] = 0u;
    state_lds[3] = 0u;
  }
  bar();
  const uint64_t lt_mask = (lane == 0) ? 0ull : (~0ull >> (64 - lane));
  auto emit_wave_hit = [&](bool hit, int idx_val, uint32_t* cnt_ptr, int base_off, int cap) {
    const uint64_t b = __ballot(hit);
    if (b != 0ull) {
      const uint32_t wcnt = (uint32_t)__popcll(b);
      uint32_t wbase = 0u;
      if (lane == 0) wbase = atomicAdd(cnt_ptr, wcnt);
      wbase = __shfl(wbase, 0, 64);
      if (hit) {
        const uint32_t pos = wbase + (uint32_t)__popcll(b & lt_mask);
        if ((int)pos < cap) out_idx[base_off + pos] = idx_val;
      }
    }
  };
  for (int base = 0; base < n; base += 256) {
    const int ii = base + tid;
    const bool h = (ii < n) && (float_to_ordered(arr[ii]) > thresh);
    emit_wave_hit(h, ii, &state_lds[2], 0, k);
  }
  bar();
  const int need_eq = k - (int)state_lds[2];
  if (need_eq > 0) {
    const int base_gt = (int)state_lds[2];
    for (int base = 0; base < n; base += 256) {
      const int ii = base + tid;
      const bool h = (ii < n) && (float_to_ordered(arr[ii]) == thresh);
      emit_wave_hit(h, ii, &state_lds[3], base_gt, need_eq);
    }
    bar();
  }
}
__global__ __launch_bounds__(256, 2) void index_topk_and_candidates_kernel(IdxTopKParams p) {
  const int m = blockIdx.x;
  if (m >= p.M) return;

  const int tid = threadIdx.x;
  const int64_t req_m = load_i64_or_i32(p.req, m, p.req_i64);
  const int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
  const int n_vis = min((int)((pos_m + 1) / p.ratio), p.lmax);
  const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
  int32_t* out_row = p.out_page_indices + (int64_t)m * p.out_stride;

  __shared__ int32_t idx_lds[1024];
  __shared__ int32_t gt_lds[1024];
  __shared__ uint32_t hist_lds[1024];
  __shared__ uint32_t state_lds[16];
  if (p.cand_blocks_in == nullptr) {
    // ---- Mode A: Full Top-K (+ optional candidate block publish) ----
    if (n_vis <= p.topk) {
      for (int j = tid; j < p.topk; j += 256) {
        out_row[j] = (j < n_vis) ? (req_row[j * p.ratio] / p.ratio) : -1;
      }
      if (p.cand_blocks_out != nullptr) {
        int n_blk = (n_vis + p.block_size - 1) / p.block_size;
        int32_t* cb_out = p.cand_blocks_out + (int64_t)m * p.topk_blocks;
        for (int b = tid; b < p.topk_blocks; b += 256) {
          cb_out[b] = (b < n_blk) ? b : -1;
        }
      }
      return;
    }

    // Direct sorted merge in radix_topk_select -> ZERO bitonic sort needed for Mode A!!
    radix_topk_select(
        p.scores + (int64_t)m * p.score_stride, n_vis, p.topk, idx_lds, hist_lds, state_lds,
        true, gt_lds);

    for (int j = tid; j < p.topk; j += 256) {
      int32_t pos_j = idx_lds[j];
      out_row[j] = (pos_j < n_vis) ? (req_row[pos_j * p.ratio] / p.ratio) : -1;
    }

    if (p.cand_blocks_out != nullptr && p.block_max != nullptr) {
      int n_blk = (n_vis + p.block_size - 1) / p.block_size;
      int32_t* cb_out = p.cand_blocks_out + (int64_t)m * p.topk_blocks;
      if (n_blk <= p.topk_blocks) {
        for (int b = tid; b < p.topk_blocks; b += 256) {
          cb_out[b] = (b < n_blk) ? b : -1;
        }
      } else {
        radix_topk_select(
            p.block_max + (int64_t)m * p.block_max_stride,
            n_blk, p.topk_blocks, cb_out, hist_lds, state_lds);
      }
    }
  } else {
    // ---- Mode B: Consumer Top-K among cand_blocks ----
    // `fp4_index_logits_paged_kernel` writes `-INFINITY` for every invalid/out-of-range candidate slot,
    // so we run fast 2-pass BF16-aware `radix_topk_select` directly on `sc_row[0..total_cand-1]`
    // and only map the 512 winning indices through `cb_in`!
    if (n_vis <= p.topk) {
      for (int j = tid; j < p.topk; j += 256) {
        out_row[j] = (j < n_vis) ? (req_row[j * p.ratio] / p.ratio) : -1;
      }
      return;
    }

    const int total_cand = p.cand_n_blocks * p.block_size;
    const float* sc_row = p.scores + (int64_t)m * p.score_stride;
    const int32_t* cb_in = p.cand_blocks_in + (int64_t)m * p.cand_n_blocks;
    const bool bs_pow2 = (p.block_size & (p.block_size - 1)) == 0;
    const int bs_shift = __ffs(p.block_size) - 1;
    const int bs_mask = p.block_size - 1;

    radix_topk_select(sc_row, total_cand, p.topk, idx_lds, hist_lds, state_lds);

    int k_sort = 1;
    while (k_sort < p.topk) k_sort <<= 1;
    for (int j = tid; j < k_sort; j += 256) {
      if (j < p.topk) {
        const int ci = idx_lds[j];
        const int bi = bs_pow2 ? (ci >> bs_shift) : (ci / p.block_size);
        const int bo = bs_pow2 ? (ci & bs_mask) : (ci - bi * p.block_size);
        const int blk = cb_in[bi];
        const int l_pos = (blk >= 0) ? (blk * p.block_size + bo) : -1;
        idx_lds[j] = (blk >= 0 && l_pos >= 0 && l_pos < n_vis) ? l_pos : 0x7FFFFFFF;
      } else {
        idx_lds[j] = 0x7FFFFFFF;
      }
    }
    __syncthreads();

    bitonic_sort_i32_asc(idx_lds, k_sort);

    for (int j = tid; j < p.topk; j += 256) {
      const int32_t pos_j = idx_lds[j];
      out_row[j] = (pos_j >= 0 && pos_j < n_vis) ? (req_row[pos_j * p.ratio] / p.ratio) : -1;
    }
  }
}
// ============================================================================
// 1-LAUNCH FUSED KERNELS (Zero inter-kernel gaps, CUDA-graph safe, 0 spills!)
// ============================================================================

// ---- 1-Launch C1 Compress (256 WGs = 32 n16 x 8 sk, 256 threads/WG) ----
struct C1FusedParams {
  C1Params base;
  uint32_t* ctl;     // [64]: ctl[0]=epoch, ctl[1]=exit_cnt, ctl[62..63]=guard
  uint32_t* pflags;  // [2 * 512]: bank[0..255]=WG done flags, bank[400]=obank_rdy
};

constexpr int CI_BANK_STRIDE = 512;
constexpr int CI_P1_CNT      = 0;    // [0]: single atomic completion counter for 256 WGs
constexpr int CI_P1_RDY      = 64;   // [64..191]: 8 x 64B-striped Phase 1 ready flag (== ep + 1)
constexpr int CI_SR_CNT      = 256;  // [256]: C2 state-read completion atomic counter
constexpr int CI_SR_RDY      = 320;  // [320]: C2 state-read ready flag (== ep + 1)
constexpr int CI_OBANK_RDY   = 400;  // [400]: obank zeroing finished (== ep)
template <int NMT>
__global__ __launch_bounds__(256, 4) void c1_compress_1launch_kernel(C1FusedParams fp) {
  const C1Params& p = fp.base;
  const int b = blockIdx.x;          // 0..255 (32 n16 x 8 sk = 256 WGs x 4 waves, 4 WGs/CU!)
  const int tid = threadIdx.x;       // 0..255
  const int wave = tid >> 6;         // 0..3
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int c  = lane & 15;

  union Smem {
    struct {
      float red[4][16][16];
      unsigned ep;
    } p1;
    struct {
      uint16_t latent[KV_DIM];
      float tmp[136];
    } p2;
  };
  __shared__ Smem sm;

  if (tid == 0) sm.p1.ep = (unsigned)BLD1(rsrc(fp.ctl), 0, A_SC1);
  bar();
  const unsigned ep = sm.p1.ep;
  const unsigned tag = ep + 1u;

  // Phase 1: Split-K=8 pipelined BF16-MFMA GEMM across 256 WGs x 4 waves (10 K64 blocks/split)!
  {
    const int n16 = b & 31;
    const int sk  = b >> 5;  // 0..7
    constexpr int KBLOCKS = HIDDEN_DIM / 64;   // 80
    constexpr int SK_KBLOCKS = KBLOCKS / 8;    // 10
    const int sk_base = sk * SK_KBLOCKS;
    const auto rx = rsrc(p.x);
    const auto rw = rsrc(p.wkv_w + ((size_t)n16 * KBLOCKS + (size_t)sk_base) * 1024);
    int x_base[NMT];
    v4f acc[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int row_c = t * 16 + c;
      const int rc = (row_c < p.M) ? row_c : 0;
      x_base[t] = (rc * HIDDEN_DIM + sk_base * 64 + kg * 8) * 2;
      acc[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }
    int blk = wave;
    if (blk < SK_KBLOCKS) {
      v4i w0 = BLD(rw, blk * 2048 + lane * 16, A_W);
      v4i w1 = BLD(rw, blk * 2048 + 1024 + lane * 16, A_W);
      for (; blk < SK_KBLOCKS; blk += 4) {
        const int nb = blk + 4;
        v4i nw0, nw1;
        if (nb < SK_KBLOCKS) {
          nw0 = BLD(rw, nb * 2048 + lane * 16, A_W);
          nw1 = BLD(rw, nb * 2048 + 1024 + lane * 16, A_W);
        }
        v4i a0[NMT], a1[NMT];
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          a0[t] = BLD(rx, x_base[t] + blk * 128, 0);
          a1[t] = BLD(rx, x_base[t] + blk * 128 + 64, 0);
        }
        __builtin_amdgcn_sched_barrier(0);
        const v4s bw0 = s01(w0), bw1 = s23(w0), bw2 = s01(w1), bw3 = s23(w1);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0[t]), bw0, acc[t], 0, 0, 0);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0[t]), bw1, acc[t], 0, 0, 0);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1[t]), bw2, acc[t], 0, 0, 0);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1[t]), bw3, acc[t], 0, 0, 0);
        }
        if (nb < SK_KBLOCKS) {
          w0 = nw0; w1 = nw1;
        }
      }
    }

    const auto rp = rsrc(p.kv_scratch);
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) sm.p1.red[wave][kg * 4 + r][c] = acc[t][r];
      bar();
      if (tid < 64) {
        const int mr = tid >> 2;
        const int q  = tid & 3;
        const int row = t * 16 + mr;
        const int col = n16 * 16 + q * 4;
        if (row < p.M) {
          v4f ov;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            ov[i] = sm.p1.red[0][mr][q * 4 + i] + sm.p1.red[1][mr][q * 4 + i]
                  + sm.p1.red[2][mr][q * 4 + i] + sm.p1.red[3][mr][q * 4 + i];
          }
          const uint32_t byte_off = (uint32_t)((((int64_t)sk * p.M + row) * KV_DIM + col) * 4);
          __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, ov), rp, byte_off, 0, A_SC1);
        }
      }
      if (t + 1 < NMT) bar();
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  // ZERO-ATOMIC LOCK-FREE 256-FLAG BARRIER!
  const bool do_idxk_split = (p.has_indexer_k && p.index_k_cache != nullptr && p.wk_w != nullptr);
  const int n_p2_wgs = do_idxk_split ? (2 * p.M) : p.M;
  const auto r_pf = rsrc(fp.pflags);
  if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)tag, r_pf, b * 4, 0, A_SC1);
  if (b >= n_p2_wgs) return;
  {
    const int poff = tid * 4;
    bool done = ((unsigned)BLD1(r_pf, poff, A_SC1) == tag);
    for (int spin = 0; __ballot(!done) != 0ull; spin++) {
      if (spin > (1 << 22)) { if (lane == 0) trip_ci(fp.ctl, __LINE__); break; }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      if (!done) done = ((unsigned)BLD1(r_pf, poff, A_SC1) == tag);
    }
  }
  bar();
  if (b == 0 && tid == 0) {
    __builtin_amdgcn_raw_buffer_store_b32((int)tag, rsrc(fp.ctl), 0, 0, A_SC1);
  }

  const bool is_idxk_wg = (do_idxk_split && b >= p.M);
  const int m = is_idxk_wg ? (b - p.M) : b;
  int64_t loc_m = load_i64_or_i32(p.c1_out_loc, m, p.loc_i64);
  if (loc_m <= 0) return;

  // Vectorized 128-bit v4f Phase 2 reduce across tid < 128!
  if (tid < 128) {
    const auto rp = rsrc(p.kv_scratch);
    v4f s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int sk = 0; sk < 8; sk++) {
      const uint32_t base_b = (uint32_t)((((int64_t)sk * p.M + m) * KV_DIM + tid * 4) * 4);
      s += __builtin_bit_cast(v4f, BLD(rp, base_b, A_SC1));
    }
    const float x0 = f2bf2f(s[0]), x1 = f2bf2f(s[1]), x2 = f2bf2f(s[2]), x3 = f2bf2f(s[3]);
    const float ss = warp_reduce_sum64(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    if (lane == 0) sm.p2.tmp[wave] = ss;
    sm.p2.latent[tid * 4 + 0] = f2bf(x0);
    sm.p2.latent[tid * 4 + 1] = f2bf(x1);
    sm.p2.latent[tid * 4 + 2] = f2bf(x2);
    sm.p2.latent[tid * 4 + 3] = f2bf(x3);
  }
  bar();
  {
    const float total_ss = sm.p2.tmp[0] + sm.p2.tmp[1];
    const float inv_rms = rsqrtf(total_ss * (1.0f / (float)KV_DIM) + p.eps);
    sm.p2.latent[tid] = f2bf(bf2f(sm.p2.latent[tid]) * inv_rms * p.norm_w[tid]);
    sm.p2.latent[tid + 256] = f2bf(bf2f(sm.p2.latent[tid + 256]) * inv_rms * p.norm_w[tid + 256]);
  }
  bar();

  int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
  if (pos_m < 0 || pos_m >= p.max_pos) pos_m = 0;
  if (!is_idxk_wg) {
    store_latent_kv_only_256(
        sm.p2.latent, p.freqs_real + pos_m * KV_ROPE_DIM,
        loc_m, p.kv_cache, p.kv_page_size, p.kv_page_stride);
  } else {
    store_latent_idxk_only_256(
        sm.p2.latent, p.wk_w, p.k_norm_w, p.freqs_real + pos_m * KV_ROPE_DIM,
        loc_m, p.index_k_cache, p.idx_page_size, p.idx_page_stride,
        p.rne, p.eps, sm.p2.tmp);
  }
}

// ---- 1-Launch C2 Compress (256 WGs x 256 threads = 64 n16 x 4 sk -> 4 waves/WG, 4 WGs/CU, ZERO atomics!) ----
struct C2FusedParams {
  C2Params base;
  uint32_t* ctl;     // [64]: ctl[0]=epoch, ctl[62..63]=guard
  uint32_t* pflags;  // [2 * 512]: pflags[0..255]=P1 monotonic flags, pflags[512..607]=SR monotonic flags
};

template <int NMT>
__global__ __launch_bounds__(256, 4) void c2_compress_1launch_kernel(C2FusedParams fp) {
  const C2Params& p = fp.base;
  const int b = blockIdx.x;          // 0..255 (64 n16 x 4 sk = 256 WGs x 4 waves, 4 WGs/CU!)
  const int tid = threadIdx.x;       // 0..255
  const int wave = tid >> 6;         // 0..3
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int c  = lane & 15;

  union Smem {
    struct {
      float red[4][16][16];
      unsigned ep;
    } p1;
    struct {
      uint16_t latent[KV_DIM];
      float tmp[136];
    } p2;
  };
  __shared__ Smem sm;

  if (tid == 0) sm.p1.ep = (unsigned)BLD1(rsrc(fp.ctl), 0, A_SC1);
  bar();
  const unsigned ep = sm.p1.ep;
  const unsigned tag = ep + 1u;

  // Phase 1: Split-K=4 pipelined BF16-MFMA GEMM across 256 WGs x 4 waves (5 K64 blocks/wave, 2-stage prefetch)!
  {
    const int n16 = b & 63;
    const int sk  = b >> 6;  // 0..3
    constexpr int KBLOCKS = HIDDEN_DIM / 64;   // 80
    constexpr int SK_KBLOCKS = KBLOCKS / 4;    // 20
    constexpr int NB = SK_KBLOCKS / 4;         // 5
    const int kb0 = sk * SK_KBLOCKS + wave * NB;

    const auto rx = rsrc(p.x);
    const auto rw = rsrc(p.wkv_gate_w + ((size_t)n16 * KBLOCKS + (size_t)kb0) * 1024);
    int x_base[NMT];
    v4f acc[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int row_c = t * 16 + c;
      const int rc = (row_c < p.M) ? row_c : 0;
      x_base[t] = (rc * HIDDEN_DIM + kb0 * 64 + kg * 8) * 2;
      acc[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }
    v4i w0[2], w1[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      w0[j] = BLD(rw, j * 2048 + lane * 16, A_W);
      w1[j] = BLD(rw, j * 2048 + 1024 + lane * 16, A_W);
    }
    for (int blk = 0; blk < NB; blk++) {
      const int j = blk & 1;
      v4i a0[NMT], a1[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        a0[t] = BLD(rx, x_base[t] + blk * 128, 0);
        a1[t] = BLD(rx, x_base[t] + blk * 128 + 64, 0);
      }
      __builtin_amdgcn_sched_barrier(0);
      const v4s bw0 = s01(w0[j]), bw1 = s23(w0[j]), bw2 = s01(w1[j]), bw3 = s23(w1[j]);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0[t]), bw0, acc[t], 0, 0, 0);
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0[t]), bw1, acc[t], 0, 0, 0);
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1[t]), bw2, acc[t], 0, 0, 0);
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1[t]), bw3, acc[t], 0, 0, 0);
      }
      if (blk + 2 < NB) {
        const int nb = blk + 2;
        w0[j] = BLD(rw, nb * 2048 + lane * 16, A_W);
        w1[j] = BLD(rw, nb * 2048 + 1024 + lane * 16, A_W);
      }
    }

    const auto rp = rsrc(p.sk_partial);
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) sm.p1.red[wave][kg * 4 + r][c] = acc[t][r];
      bar();
      if (tid < 64) {
        const int mr = tid >> 2;
        const int q  = tid & 3;
        const int row = t * 16 + mr;
        const int col = n16 * 16 + q * 4;
        if (row < p.M) {
          v4f ov;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            ov[i] = sm.p1.red[0][mr][q * 4 + i] + sm.p1.red[1][mr][q * 4 + i]
                  + sm.p1.red[2][mr][q * 4 + i] + sm.p1.red[3][mr][q * 4 + i];
          }
          const uint32_t byte_off = (uint32_t)((((int64_t)sk * p.M + row) * 1024 + col) * 4);
          __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, ov), rp, byte_off, 0, A_SC1);
        }
      }
      if (t + 1 < NMT) bar();
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  // ZERO-ATOMIC LOCK-FREE 256-FLAG BARRIER!
  const bool do_idxk_split = (p.has_indexer_k && p.index_k_cache != nullptr && p.wk_w != nullptr);
  const int n_p2_wgs = do_idxk_split ? (2 * p.M) : p.M;
  const auto r_pf = rsrc(fp.pflags);
  if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)tag, r_pf, b * 4, 0, A_SC1);
  if (b >= n_p2_wgs) return;
  {
    const int poff = tid * 4;
    bool done = ((unsigned)BLD1(r_pf, poff, A_SC1) == tag);
    for (int spin = 0; __ballot(!done) != 0ull; spin++) {
      if (spin > (1 << 22)) { if (lane == 0) trip_ci(fp.ctl, __LINE__); break; }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      if (!done) done = ((unsigned)BLD1(r_pf, poff, A_SC1) == tag);
    }
  }
  bar();
  if (b == 0 && tid == 0) {
    __builtin_amdgcn_raw_buffer_store_b32((int)tag, rsrc(fp.ctl), 0, 0, A_SC1);
  }

  const bool is_idxk_wg = (do_idxk_split && b >= p.M);
  const int m = is_idxk_wg ? (b - p.M) : b;
  const int64_t req_m = load_i64_or_i32(p.req, m, p.req_i64);
  const int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
  const bool tree_mode = (p.c2_loc_i64 < 0);  // negative flag encodes tree mode: raw_loc_i64 == W (8..16)!
  const bool pad_m = (load_i64_or_i32(p.raw_out_loc, m, tree_mode ? 0 : p.raw_loc_i64) <= 0);
  const int64_t loc_m = load_i64_or_i32(p.c2_out_loc, m, tree_mode ? 0 : p.c2_loc_i64);
  const int64_t actual_loc = tree_mode ? (loc_m & 0xFFFFFFLL) : loc_m;
  const bool do_pool = (!pad_m && ((pos_m & 1) != 0) && actual_loc > 0);
  const bool need_sr_sync = (!tree_mode && p.M >= p.ring_size && p.M > 1);

  if (is_idxk_wg && !do_pool) {
    if (need_sr_sync && tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)tag, r_pf, (512 + b) * 4, 0, A_SC1);
    }
    return;
  }

  // Vectorized 128-bit v4f Step 2a/2b across tid < 128!
  v4f cv = {0.f, 0.f, 0.f, 0.f}, cs = {0.f, 0.f, 0.f, 0.f};
  v4f pv = {0.f, 0.f, 0.f, 0.f}, ps = {0.f, 0.f, 0.f, 0.f};
  const auto rp = rsrc(p.sk_partial);
  if (tid < 128) {
#pragma unroll
    for (int sk = 0; sk < 4; sk++) {
      const uint32_t base_b = (uint32_t)((((int64_t)sk * p.M + m) * 1024) * 4);
      cv += __builtin_bit_cast(v4f, BLD(rp, base_b + (uint32_t)(tid * 16), A_SC1));
      cs += __builtin_bit_cast(v4f, BLD(rp, base_b + (uint32_t)((512 + tid * 4) * 4), A_SC1));
    }
    if (do_pool) {
      int par_batch_row = -1;
      if (tree_mode) {
        // In tree mode: `loc_m >> 24` encodes `par_idx + 1` (0 => root, read canonical c2_state_pool!).
        // When `p.raw_loc_i64 > 0` (uniform tree W): `par_batch_row = (m / tree_w) * tree_w + par_loc`.
        // When `p.raw_loc_i64 == 0` (Ragged Tree B>=2!): `par_loc` IS the exact global batch row `0..M-1`!
        const int tree_w = p.raw_loc_i64;
        const int par_loc = (int)(loc_m >> 24) - 1;
        if (tree_w > 0) {
          if (par_loc >= 0 && par_loc < tree_w) {
            par_batch_row = (m / tree_w) * tree_w + par_loc;
          }
        } else if (par_loc >= 0 && par_loc < p.M) {
          par_batch_row = par_loc;
        }
      } else if (m > 0) {
        const int64_t req_prev = load_i64_or_i32(p.req, m - 1, p.req_i64);
        const int64_t pos_prev = load_i64_or_i32(p.pos, m - 1, p.pos_i64);
        const bool pad_prev = (load_i64_or_i32(p.raw_out_loc, m - 1, p.raw_loc_i64) <= 0);
        if ((req_m == req_prev) && (pos_m == pos_prev + 1) && !pad_prev) par_batch_row = m - 1;
      }
      if (par_batch_row >= 0) {
#pragma unroll
        for (int sk = 0; sk < 4; sk++) {
          const uint32_t pbase_b = (uint32_t)((((int64_t)sk * p.M + par_batch_row) * 1024) * 4);
          pv += __builtin_bit_cast(v4f, BLD(rp, pbase_b + (uint32_t)(tid * 16), A_SC1));
          ps += __builtin_bit_cast(v4f, BLD(rp, pbase_b + (uint32_t)((512 + tid * 4) * 4), A_SC1));
        }
      } else {
        const int64_t read_pos = pos_m - 1;
        const int64_t state_loc = (read_pos < 0)
            ? (int64_t)(p.total_state_rows - 1)
            : (req_m * p.ring_size + (read_pos % p.ring_size));
        const float* par_row = p.state_kv_score + state_loc * 1024;
        pv = *reinterpret_cast<const v4f*>(par_row + tid * 4);
        ps = *reinterpret_cast<const v4f*>(par_row + 512 + tid * 4);
      }
    }
  }

  if (need_sr_sync) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)tag, r_pf, (512 + b) * 4, 0, A_SC1);
    }
  }

  if (tree_mode) {
    // In tree mode: NEVER touch canonical state_kv_score here (siblings share pos%ring_size!).
    // Instead save reduced [cv, cs] to p.kv_score_scratch[m, 0..1023] so VerifyBridge compacts
    // ONLY the winning path's states into state_kv_score[req * ring_size + pos % ring_size]!
    if (!is_idxk_wg && !pad_m && tid < 128 && p.kv_score_scratch != nullptr) {
      float* dst = p.kv_score_scratch + (int64_t)m * 1024;
      *reinterpret_cast<v4f*>(dst + tid * 4) = cv;
      *reinterpret_cast<v4f*>(dst + 512 + tid * 4) = cs;
    }
  } else {
    bool do_state_write = (!is_idxk_wg && !pad_m && pos_m >= 0);
    if (do_state_write && m + p.ring_size < p.M) {
      const int64_t req_later = load_i64_or_i32(p.req, m + p.ring_size, p.req_i64);
      const bool pad_later = (load_i64_or_i32(p.raw_out_loc, m + p.ring_size, p.raw_loc_i64) == 0);
      if (req_m == req_later && !pad_later) do_state_write = false;
    }
    if (do_state_write && !need_sr_sync && tid < 128) {
      const int64_t state_loc = req_m * p.ring_size + (pos_m % p.ring_size);
      float* dst = p.state_kv_score + state_loc * 1024;
      *reinterpret_cast<v4f*>(dst + tid * 4) = cv;
      *reinterpret_cast<v4f*>(dst + 512 + tid * 4) = cs;
    }
  }
  if (do_pool) {
    if (tid < 128) {
      constexpr float LOG2E = 1.44269504088896340736f;
      float ss4 = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float mx = fmaxf(ps[i], cs[i]);
        const float ep_v = __builtin_amdgcn_exp2f((ps[i] - mx) * LOG2E);
        const float ec_v = __builtin_amdgcn_exp2f((cs[i] - mx) * LOG2E);
        const float xv = f2bf2f(fmaf(pv[i], ep_v, cv[i] * ec_v) * __builtin_amdgcn_rcpf(ep_v + ec_v));
        sm.p2.latent[tid * 4 + i] = f2bf(xv);
        ss4 = fmaf(xv, xv, ss4);
      }
      const float ws = warp_reduce_sum64(ss4);
      if (lane == 0) sm.p2.tmp[wave] = ws;
    }
    bar();
    {
      const float total_ss = sm.p2.tmp[0] + sm.p2.tmp[1];
      const float inv_rms = rsqrtf(total_ss * (1.0f / (float)KV_DIM) + p.eps);
      sm.p2.latent[tid] = f2bf(bf2f(sm.p2.latent[tid]) * inv_rms * p.norm_w[tid]);
      sm.p2.latent[tid + 256] = f2bf(bf2f(sm.p2.latent[tid + 256]) * inv_rms * p.norm_w[tid + 256]);
    }
    bar();

    int64_t group_pos = pos_m - 1;
    if (group_pos < 0 || group_pos >= p.max_pos) group_pos = 0;
    if (!is_idxk_wg) {
      store_latent_kv_only_256(
          sm.p2.latent, p.freqs_real + group_pos * KV_ROPE_DIM,
          actual_loc, p.kv_cache, p.kv_page_size, p.kv_page_stride);
    } else {
      store_latent_idxk_only_256(
          sm.p2.latent, p.wk_w, p.k_norm_w, p.freqs_real + group_pos * KV_ROPE_DIM,
          actual_loc, p.index_k_cache, p.idx_page_size, p.idx_page_stride,
          p.rne, p.eps, sm.p2.tmp);
    }
  }

  if (!tree_mode && !is_idxk_wg && !pad_m && pos_m >= 0 && need_sr_sync) {
    {
      const bool is_poll = (tid < n_p2_wgs);
      const int poff = (512 + (is_poll ? tid : 0)) * 4;
      bool done = !is_poll;
      if (is_poll) done = ((unsigned)BLD1(r_pf, poff, A_SC1) == tag);
      for (int spin = 0; __ballot(!done) != 0ull; spin++) {
        if (spin > (1 << 22)) { if (lane == 0) trip_ci(fp.ctl, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        if (!done) done = ((unsigned)BLD1(r_pf, poff, A_SC1) == tag);
      }
    }
    bar();
    if (tid < 128) {
      const int64_t state_loc = req_m * p.ring_size + (pos_m % p.ring_size);
      float* dst = p.state_kv_score + state_loc * 1024;
      *reinterpret_cast<v4f*>(dst + tid * 4) = cv;
      *reinterpret_cast<v4f*>(dst + 512 + tid * 4) = cs;
    }
  }
}
// ---- 1-Launch Fused Indexer (Q/W prep + Paged FP4 Logits + Block Max + GPU Top-K) ----
// Fuses ALL THREE indexer launches into ONE single persistent launch!
// Grid = GRID_WGS = 272 WGs (<= 304 CUs, 100% resident on MI325X!), Block = 256 threads!
//   - Short context fast path (n_vis <= topk): skips Phase 1 Q/W prep AND Phase 2 logits on WGs 0..M-1?
//     Wait: different rows in a batch could have different pos_m!
//     So each row checks its own n_vis:
//       * Phase 1 (WGs 0..271):
//           - WGs 0..255: Q RoPE + fake_quant_fp4 for all (m, h_pair) jobs (grid-strided over M*16 jobs)!
//             Skips rows where n_vis <= topk!
//           - WGs 256..271: Split-K=8 weights_proj (2 n16 x 8 sk = 16 WGs, exact same MFMA kernel!),
//             stores w_partial (A_SC1), last split reduces -> w_out (A_SC1)!
//           - Last Phase 1 WG (out of active Phase 1 WGs) sets 8-way striped `IDX_P1_RDY = ep + 1`!
//       * Phase 2 (ALL 272 WGs):
//           - Spin on `IDX_P1_RDY[b & 7] == ep + 1`, `bar(); inv_l1();`!
//           - Grid-stride loop `for (int job = b; job < n_tiles_per_row * M; job += GRID_WGS)`:
//             runs exact `fp4_index_logits_paged` + Level-1 block_max (`A_SC1` stores to out_scores & block_max_out)!
//             Per-row atomic counter `row_tiles_done[m]` (in bank) tracks completed tiles for row m!
//       * Phase 3 (WGs 0..M-1):
//           - If row m had n_vis > topk: spin until `row_tiles_done[m] == n_tiles_per_row`, `bar(); inv_l1();`!
//           - Run exact `index_topk_and_candidates` (optimized parallel-scan + ballot-gather radix Top-K + bitonic sort)!
//       * Clean exit: WGs 0..M-1 wait for obank zeroing (`IDX_OBANK_RDY == ep`), last WG bumps `ctl[0] = ep + 1`!
constexpr int IDX_GRID_WGS    = 304;  // Full MI325X 304 CUs! (0..255 Q, 256..271 W, 0..303 Logits!)
constexpr int IDX_BANK_STRIDE = 512;
constexpr int IDX_P1_CNT      = 0;    // [0]: Phase 1 completion atomic counter
constexpr int IDX_W_DONE      = 16;   // [16..17]: Split-K=8 done counters for n16=0,1
constexpr int IDX_P1_RDY      = 64;   // [64..191]: 8 x 64B-striped Phase 1 ready flags (== ep + 1)
constexpr int IDX_ROW_DONE    = 256;  // [256..319]: per-row Phase 2 tile completion counters (up to 64 rows!)
constexpr int IDX_OBANK_RDY   = 400;  // [400]: obank zeroing ready (== ep)

struct IdxFusedParams {
  const uint16_t* q_raw;           // [M, 32, 128] bf16
  const uint16_t* x;               // [M, 5120] bf16
  const uint16_t* weights_proj_w;  // [2, 80, 2, 4, 16, 8] bf16
  const float* freqs_real;         // [max_pos, 64] fp32
  const void* req;                 // [M] int64 or int32
  const void* pos;                 // [M] int64 or int32
  const int32_t* req_to_token;     // [max_reqs, req_stride] int32
  const uint8_t* index_k_cache;    // [num_pages, idx_page_stride] uint8
  const int32_t* cand_blocks_in;   // [M, cand_n_blocks] int32 or nullptr
  uint16_t* q_buf;                 // [M, 32, 128] bf16
  uint16_t* w_buf;                 // [M, 32] bf16
  float* w_partial;                // [8, M, 32] fp32
  float* out_scores;               // [M, score_stride] fp32
  float* block_max_out;            // [M, block_max_stride] fp32 or nullptr
  int32_t* out_page_indices;       // [M, out_stride] int32
  int32_t* cand_blocks_out;        // [M, topk_blocks] int32 or nullptr
  uint32_t* ctl;                   // [64]: ctl[0]=epoch, ctl[1]=exit_cnt, ctl[62..63]=guard
  uint32_t* pflags;                // [2 * 512] uint32 double-buffered phase flags
  int64_t idx_page_stride;
  int M;
  int max_pos;
  int lmax;
  int ratio;
  int req_stride;
  int idx_page_size;
  int score_stride;
  int block_max_stride;
  int out_stride;
  int topk;
  int topk_blocks;
  int cand_n_blocks;
  int block_size;
  int req_i64;
  int pos_i64;
  float head_weight_scale;
};

template <int NMT, bool CAND_MODE>
__global__ __launch_bounds__(256, 2) void indexer_1launch_kernel(IdxFusedParams p) {
  const int b = blockIdx.x;        // 0 .. IDX_GRID_WGS - 1 (304)
  const int tid = threadIdx.x;     // 0 .. 255
  const int wave = tid >> 6;
  const int lane = tid & 63;
  // Shared memory union across all 3 phases (~27.6 KB -> 2 WGs/CU on gfx942, 0 spills!)
  union Smem {
    struct {
      float red[4][16][16];
      uint32_t is_last;
      unsigned ep;
    } p1;
    struct {
      uint16_t k_lds[64][136];   // 17408 B
      uint16_t q_lds[32][136];   // 8704 B
      float red_lds[4][4][16];   // 1024 B
      float logit_lds[64];       // 256 B
      float w_lds[32];           // 128 B
      uint8_t valid_lds[64];     // 64 B
    } p2;
    struct {
      int32_t idx_lds[1024];     // 4096 B
      int32_t gt_lds[1024];      // 4096 B (for zero-bitonic O(log K) sorted merge!)
      uint32_t hist_lds[1024];   // 4096 B (4 wave-private histograms -> reused as eq_lds!)
      uint32_t state_lds[16];    // 64 B -> Total = 12352 B (well inside 27.6 KB union!)
    } p3;
  };
  __shared__ Smem sm;

  if (tid == 0) sm.p1.ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  // Dynamic short-context check: if EVERY row m < M has n_vis <= topk, skip Phase 1 & Phase 2 completely!
  // M <= 48 fits in 1 single wave64 pass (~0.15 us, saves 6+ us when lmax >= 1024 at short ctx!)
  if (wave == 0) {
    bool need_full = false;
    if (p.lmax > p.topk && lane < p.M) {
      const int64_t pm = load_i64_or_i32(p.pos, lane, p.pos_i64);
      const int nv = min((int)((pm + 1) / p.ratio), p.lmax);
      need_full = (nv > p.topk);
    }
    const bool any_full = (__ballot(need_full) != 0ull);
    if (lane == 0) sm.p1.is_last = any_full ? 1u : 0u;
  }
  bar();
  const unsigned ep = sm.p1.ep;
  const bool all_trivial = (sm.p1.is_last == 0u);

  if (!all_trivial && b == IDX_GRID_WGS - 1) {
    const int par = (int)(ep & 1u);
    uint32_t* const bank  = p.pflags + par * IDX_BANK_STRIDE;
    uint32_t* const obank = p.pflags + (par ^ 1) * IDX_BANK_STRIDE;
    const auto r_ob = rsrc(obank);
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32(0, r_ob, IDX_P1_CNT * 4, 0, A_SC1);
    if (tid < 2)  __builtin_amdgcn_raw_buffer_store_b32(0, r_ob, (uint32_t)((IDX_W_DONE + tid) * 4), 0, A_SC1);
    if (tid < 64) __builtin_amdgcn_raw_buffer_store_b32(0, r_ob, (uint32_t)((IDX_ROW_DONE + tid) * 4), 0, A_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)ep, rsrc(bank + IDX_OBANK_RDY), 0, 0, A_SC1);
  }
  if (!all_trivial) {
    uint32_t* const bank = p.pflags + (int)(ep & 1u) * IDX_BANK_STRIDE;
    const int total_cols = CAND_MODE ? (p.cand_n_blocks * p.block_size) : p.lmax;
    const int n_tiles_per_row = (total_cols + 63) / 64;
    const int n_q_jobs = p.M * 16;
    const int n_q_wgs  = min(256, n_q_jobs);
    const int n_p1_wgs = n_q_wgs + 16;
    bool did_p1 = false;
    if (b < n_q_wgs) {
      did_p1 = true;
      const auto rq_out = rsrc(p.q_buf);
      for (int job = b; job < n_q_jobs; job += n_q_wgs) {
        const int m = job >> 4;
        const int by = job & 15;
        const int64_t pos_m_raw = load_i64_or_i32(p.pos, m, p.pos_i64);
        const int n_vis_m = min((int)((pos_m_raw + 1) / p.ratio), p.lmax);
        if (n_vis_m <= p.topk) continue;
        const int h = by * 2 + (tid >> 7);
        const int d = tid & 127;
        const int64_t row_off = ((int64_t)m * IDX_HEADS + h) * IDX_DIM;
        float v = bf2f(p.q_raw[row_off + d]);
        const float v_partner = __shfl_xor(v, 1, 64);
        if (d >= 64) {
          int64_t pos_m = pos_m_raw;
          if (pos_m < 0 || pos_m >= p.max_pos) pos_m = 0;
          const float* fr_row = p.freqs_real + pos_m * IDX_ROPE_DIM;
          const int pair = (d - 64) >> 1;
          const bool is_im = ((d - 64) & 1) != 0;
          const float re = is_im ? v_partner : v;
          const float im = is_im ? v : v_partner;
          const float fr = fr_row[2 * pair];
          const float fi = fr_row[2 * pair + 1];
          const float rot = is_im ? fmaf(re, fi, im * fr) : fmaf(re, fr, -(im * fi));
          v = f2bf2f(rot);
        }
        const float amax = subwarp_reduce_max32(fabsf(v));
        const float s_raw = fmaxf(amax, FP4_AMAX_FLOOR) * (1.0f / 6.0f);
        const int32_t exp = ceil_ue8m0_exp_raw(s_raw);
        const float scale = __uint_as_float((uint32_t)exp << 23);
        const float inv_s = inv_scale_ue8m0(exp);
        const uint16_t bf_deq = f2bf(round_fp4_e2m1(v * inv_s) * scale);
        // Coalesced 32-bit A_SC1 store (2 BF16 per pair)
        const uint32_t partner_bf = __shfl_xor((uint32_t)bf_deq, 1, 64);
        if ((d & 1) == 0) {
          const uint32_t pk = (uint32_t)bf_deq | (partner_bf << 16);
          __builtin_amdgcn_raw_buffer_store_b32((int)pk, rq_out, (uint32_t)((row_off + d) * 2), 0, A_SC1);
        }
      }
    } else if (b >= 256 && b < 272) {
      did_p1 = true;
      const int w_id = b - 256;  // 0..15
      const int n16  = w_id >> 3;
      const int sk   = w_id & 7;
      const int kg = lane >> 4;
      const int c  = lane & 15;

      constexpr int KBLOCKS = HIDDEN_DIM / 64;  // 80
      constexpr int SK = 8;
      constexpr int SK_BLK = KBLOCKS / SK;      // 10
      const int sk_base = sk * SK_BLK;

      const auto rx = rsrc(p.x);
      const auto rw = rsrc(p.weights_proj_w + ((size_t)n16 * KBLOCKS + (size_t)sk_base) * 1024);
      int x_base[NMT];
      v4f acc[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int row_c = t * 16 + c;
        const int rc = (row_c < p.M) ? row_c : 0;
        x_base[t] = (rc * HIDDEN_DIM + sk_base * 64 + kg * 8) * 2;
        acc[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      }

      int blk = wave;
      if (blk < SK_BLK) {
        v4i w0 = BLD(rw, blk * 2048 + lane * 16, 2);
        v4i w1 = BLD(rw, blk * 2048 + 1024 + lane * 16, 2);
        for (; blk < SK_BLK; blk += 4) {
          const int nb = blk + 4;
          v4i nw0, nw1;
          if (nb < SK_BLK) {
            nw0 = BLD(rw, nb * 2048 + lane * 16, 2);
            nw1 = BLD(rw, nb * 2048 + 1024 + lane * 16, 2);
          }
          v4i a0[NMT], a1[NMT];
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            a0[t] = BLD(rx, x_base[t] + blk * 128, 0);
            a1[t] = BLD(rx, x_base[t] + blk * 128 + 64, 0);
          }
          __builtin_amdgcn_sched_barrier(0);
          const v4s bw0 = s01(w0), bw1 = s23(w0), bw2 = s01(w1), bw3 = s23(w1);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0[t]), bw0, acc[t], 0, 0, 0);
            acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0[t]), bw1, acc[t], 0, 0, 0);
            acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1[t]), bw2, acc[t], 0, 0, 0);
            acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1[t]), bw3, acc[t], 0, 0, 0);
          }
          if (nb < SK_BLK) { w0 = nw0; w1 = nw1; }
        }
      }

      const auto rp = rsrc(p.w_partial);
      for (int t = 0; t < NMT; t++) {
#pragma unroll
        for (int r = 0; r < 4; r++) sm.p1.red[wave][kg * 4 + r][c] = acc[t][r];
        bar();
        if (tid < 64) {
          const int mr = tid >> 2;
          const int q  = tid & 3;
          const int row = t * 16 + mr;
          const int h = n16 * 16 + q * 4;
          if (row < p.M) {
            v4f ov;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              ov[i] = sm.p1.red[0][mr][q * 4 + i] + sm.p1.red[1][mr][q * 4 + i]
                    + sm.p1.red[2][mr][q * 4 + i] + sm.p1.red[3][mr][q * 4 + i];
            }
            const int byte_off = (((int)sk * p.M + row) * IDX_HEADS + h) * 4;
            __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, ov), rp, byte_off, 0, A_SC1);
          }
        }
        if (t + 1 < NMT) bar();
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        uint32_t prev = atomic_add_l2(bank + IDX_W_DONE + n16, 1u);
        sm.p1.is_last = (prev == (uint32_t)(SK - 1)) ? 1u : 0u;
      }
      bar();
      if (sm.p1.is_last && tid < 64) {
        const int mr = tid >> 2;
        const int q  = tid & 3;
        const int h = n16 * 16 + q * 4;
        const auto rw_out = rsrc(p.w_buf);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          const int row = t * 16 + mr;
          if (row < p.M) {
            v4f sum = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s = 0; s < SK; s++) {
              const int byte_off = (((int)s * p.M + row) * IDX_HEADS + h) * 4;
              sum += __builtin_bit_cast(v4f, BLD(rp, byte_off, A_SC1));
            }
            const float s0 = f2bf2f(sum[0]) * p.head_weight_scale;
            const float s1 = f2bf2f(sum[1]) * p.head_weight_scale;
            const float s2 = f2bf2f(sum[2]) * p.head_weight_scale;
            const float s3 = f2bf2f(sum[3]) * p.head_weight_scale;
            const v2i pkt = {
                (int)((uint32_t)f2bf(s0) | ((uint32_t)f2bf(s1) << 16)),
                (int)((uint32_t)f2bf(s2) | ((uint32_t)f2bf(s3) << 16)),
            };
            __builtin_amdgcn_raw_buffer_store_b64(pkt, rw_out, (uint32_t)(((int64_t)row * IDX_HEADS + h) * 2), 0, A_SC1);
          }
        }
      }
    }

    if (did_p1) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        const uint32_t prev = atomic_add_l2(bank + IDX_P1_CNT, 1u);
        if (prev + 1u == (uint32_t)n_p1_wgs) {
          const auto r_rdy = rsrc(bank + IDX_P1_RDY);
#pragma unroll
          for (int s = 0; s < 8; s++) {
            __builtin_amdgcn_raw_buffer_store_b32((int)(ep + 1u), r_rdy, (uint32_t)(s * 16 * 4), 0, A_SC1);
          }
        }
      }
    }

    // ========================================================================
    // PHASE 2: Paged FP4 Index Logits + Level-1 Block Max (ALL 272 WGs, grid-strided!)
    // ========================================================================
    const int total_logit_jobs = n_tiles_per_row * p.M;
    const int jobs_per_wg = (total_logit_jobs + IDX_GRID_WGS - 1) / IDX_GRID_WGS;
    const int job_start = b * jobs_per_wg;
    const int job_end   = min(total_logit_jobs, job_start + jobs_per_wg);
    if (job_start < job_end) {
      if (tid == 0) {
        const auto r_rdy = rsrc(bank + IDX_P1_RDY + (b & 7) * 16);
        unsigned rdy = (unsigned)BLD1(r_rdy, 0, A_SC1);
        for (int spin = 0; rdy != (ep + 1u); spin++) {
          if (spin > (1 << 22)) { trip_ci(p.ctl, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          rdy = (unsigned)BLD1(r_rdy, 0, A_SC1);
        }
      }
      bar();
      inv_l1();
      const int l16 = lane & 15;
      const int g4  = lane >> 4;
      const int k_col = wave * 16 + l16;
      int cached_m = -1;
      int loaded_q_m = -1;
      uint32_t done_for_cached = 0u;
      for (int job = job_start; job < job_end; ++job) {
        const int m = job / n_tiles_per_row;
        const int tile_idx = job - m * n_tiles_per_row;
        if (m != cached_m && cached_m >= 0) {
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          bar();
          if (tid == 0) {
            atomic_add_l2(bank + IDX_ROW_DONE + cached_m, done_for_cached);
          }
          done_for_cached = 0u;
        }
        cached_m = m;

        const int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
        const int n_vis = min((int)((pos_m + 1) / p.ratio), p.lmax);
        const int tile_start = tile_idx * 64;
        const bool skip_tile = (!CAND_MODE)
            ? (n_vis <= p.topk || tile_start >= n_vis)
            : (n_vis <= p.topk || tile_start >= total_cols);

        if (!skip_tile) {
          if (m != loaded_q_m) {
            if (loaded_q_m >= 0) bar();
            if (tid < 32) {
              sm.p2.w_lds[tid] = bf2f(p.w_buf[(int64_t)m * IDX_HEADS + tid]);
            }
            const uint16_t* q_base = p.q_buf + (int64_t)m * IDX_HEADS * IDX_DIM;
            for (int i = tid; i < 32 * 16; i += 256) {
              const int h = i >> 4;
              const int d8 = (i & 15) << 3;
              *reinterpret_cast<v4i*>(&sm.p2.q_lds[h][d8]) =
                  *reinterpret_cast<const v4i*>(&q_base[h * IDX_DIM + d8]);
            }
            loaded_q_m = m;
          } else {
            bar();
          }
          const int64_t req_m = load_i64_or_i32(p.req, m, p.req_i64);
          const int32_t* req_row = p.req_to_token + req_m * p.req_stride;

          {
            const int k_row = tid >> 2;
            const int blk32 = tid & 3;
            int l_pos = -1;
            bool is_valid = false;
            if constexpr (!CAND_MODE) {
              l_pos = tile_start + k_row;
              is_valid = (l_pos < n_vis);
            } else {
              int c_idx = tile_start + k_row;
              if (c_idx < total_cols) {
                int blk = p.cand_blocks_in[(int64_t)m * p.cand_n_blocks + (c_idx / p.block_size)];
                if (blk >= 0) {
                  l_pos = blk * p.block_size + (c_idx % p.block_size);
                  is_valid = (l_pos >= 0 && l_pos < n_vis);
                }
              }
            }
            if (blk32 == 0) sm.p2.valid_lds[k_row] = is_valid ? 1u : 0u;
            uint16_t* dst = &sm.p2.k_lds[k_row][blk32 * 32];
            if (is_valid) {
              const int64_t slot = (int64_t)req_row[l_pos * p.ratio] / p.ratio;
              int64_t page, off;
              fast_divmod_pos(slot, p.idx_page_size, page, off);
              const uint8_t* page_ptr = p.index_k_cache + page * p.idx_page_stride;
              const uint32_t exp = (uint32_t)page_ptr[(int64_t)p.idx_page_size * 64 + off * 4 + blk32];
              const v4i raw_pay = *reinterpret_cast<const v4i*>(page_ptr + off * 64 + blk32 * 16);
              const uint32_t words[4] = {(uint32_t)raw_pay[0], (uint32_t)raw_pay[1], (uint32_t)raw_pay[2], (uint32_t)raw_pay[3]};
              uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst);
              if (exp >= 2u && exp <= 252u) {
                const uint32_t exp_m1_sh7 = (exp - 1u) << 7;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                  const uint32_t v = words[w];
#pragma unroll
                  for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t bv = (v >> (bi * 8)) & 0xFFu;
                    const uint32_t lo = e2m1_scaled_to_bf16_u16_fast(bv & 0xFu, exp_m1_sh7);
                    const uint32_t hi = e2m1_scaled_to_bf16_u16_fast(bv >> 4, exp_m1_sh7);
                    dst_u32[w * 4 + bi] = lo | (hi << 16);
                  }
                }
              } else {
                const float scale = __uint_as_float(exp << 23);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                  const uint32_t v = words[w];
#pragma unroll
                  for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t bv = (v >> (bi * 8)) & 0xFFu;
                    const uint32_t lo = (uint32_t)f2bf(e2m1_decode(bv & 0xFu) * scale);
                    const uint32_t hi = (uint32_t)f2bf(e2m1_decode(bv >> 4) * scale);
                    dst_u32[w * 4 + bi] = lo | (hi << 16);
                  }
                }
              }
            } else {
              uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
              for (int i = 0; i < 16; ++i) dst_u32[i] = 0u;
            }
          }
          bar();

          float h_sum = 0.0f;
#pragma unroll
          for (int h_blk = 0; h_blk < 2; ++h_blk) {
            const int h_base = h_blk * 16;
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int d = 0; d < IDX_DIM; d += 16) {
              v4s a_vec, b_vec;
              const int d_off = d + g4 * 4;
              *reinterpret_cast<uint64_t*>(&a_vec) =
                  *reinterpret_cast<const uint64_t*>(&sm.p2.q_lds[h_base + l16][d_off]);
              *reinterpret_cast<uint64_t*>(&b_vec) =
                  *reinterpret_cast<const uint64_t*>(&sm.p2.k_lds[k_col][d_off]);
              acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec, b_vec, acc, 0, 0, 0);
            }
            const int h0 = h_base + g4 * 4;
            const float s0 = f2bf2f(fmaxf(f2bf2f(acc[0]), 0.0f) * sm.p2.w_lds[h0 + 0]);
            const float s1 = f2bf2f(fmaxf(f2bf2f(acc[1]), 0.0f) * sm.p2.w_lds[h0 + 1]);
            const float s2 = f2bf2f(fmaxf(f2bf2f(acc[2]), 0.0f) * sm.p2.w_lds[h0 + 2]);
            const float s3 = f2bf2f(fmaxf(f2bf2f(acc[3]), 0.0f) * sm.p2.w_lds[h0 + 3]);
            h_sum += (s0 + s1) + (s2 + s3);
          }
          sm.p2.red_lds[wave][g4][l16] = h_sum;
          bar();

          if (g4 == 0) {
            const float total = sm.p2.red_lds[wave][0][l16] + sm.p2.red_lds[wave][1][l16]
                              + sm.p2.red_lds[wave][2][l16] + sm.p2.red_lds[wave][3][l16];
            const float logit = sm.p2.valid_lds[k_col] ? f2bf2f(total) : -INFINITY;
            sm.p2.logit_lds[k_col] = logit;
            const int out_pos = tile_start + k_col;
            if (out_pos < p.score_stride) {
              const uint32_t boff = (uint32_t)(((int64_t)m * p.score_stride + out_pos) * 4);
              __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(logit), rsrc(p.out_scores), boff, 0, A_SC1);
            }
          }

          if constexpr (!CAND_MODE) {
            if (p.block_max_out != nullptr) {
              bar();
              const int bs = p.block_size;
              if (tid * bs < 64) {
                const int blk_global = (tile_start + tid * bs) / bs;
                const int last_blk = (n_vis - 1) / bs;
                if (blk_global < p.block_max_stride && blk_global <= last_blk) {
                  float bmax = -INFINITY;
                  if (blk_global == last_blk) {
                    bmax = INFINITY;
                  } else {
                    const int base = tid * bs;
                    for (int i = 0; i < bs; ++i) bmax = fmaxf(bmax, sm.p2.logit_lds[base + i]);
                  }
                  const uint32_t boff = (uint32_t)(((int64_t)m * p.block_max_stride + blk_global) * 4);
                  __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(bmax), rsrc(p.block_max_out), boff, 0, A_SC1);
                }
              }
            }
          }
        }
        done_for_cached += 1u;
      }
      if (cached_m >= 0 && done_for_cached > 0u) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        bar();
        if (tid == 0) {
          atomic_add_l2(bank + IDX_ROW_DONE + cached_m, done_for_cached);
        }
      }
    }
  }

  // ========================================================================
  // PHASE 3: Parallel GPU Top-K + Candidate Blocks!
  // For Mode A with cand_blocks_out:
  //   - WGs `0 .. M-1` run score Top-K + bitonic sort -> `out_page_indices`
  //   - WGs `M .. 2M-1` run `block_max` Top-K -> `cand_blocks_out` IN PARALLEL!!
  //   Single radix_topk_select call site -> ZERO SGPR spills AND 2x faster Mode A!
  // ========================================================================
  const bool do_cb_parallel = (!CAND_MODE && p.cand_blocks_out != nullptr && p.block_max_out != nullptr);
  const int n_p3_wgs = do_cb_parallel ? (2 * p.M) : p.M;
  if (b < n_p3_wgs) {
  const bool is_cb_wg = (do_cb_parallel && b >= p.M);
  const int m = is_cb_wg ? (b - p.M) : b;
  const int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
  const int64_t req_m = load_i64_or_i32(p.req, m, p.req_i64);
  const int n_vis = min((int)((pos_m + 1) / p.ratio), p.lmax);
  const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
  int32_t* out_row = p.out_page_indices + (int64_t)m * p.out_stride;
  const int total_cols = CAND_MODE ? (p.cand_n_blocks * p.block_size) : p.lmax;
  const int n_tiles_per_row = (total_cols + 63) / 64;
  if (n_vis <= p.topk) {
    if (!is_cb_wg) {
      for (int j = tid; j < p.topk; j += 256) {
        out_row[j] = (j < n_vis) ? (req_row[j * p.ratio] / p.ratio) : -1;
      }
    } else {
      const int n_blk = (n_vis + p.block_size - 1) / p.block_size;
      int32_t* cb_out = p.cand_blocks_out + (int64_t)m * p.topk_blocks;
      for (int bi = tid; bi < p.topk_blocks; bi += 256) {
        cb_out[bi] = (bi < n_blk) ? bi : -1;
      }
    }
  } else {
    if (tid == 0) {
      uint32_t* const bank = p.pflags + (int)(ep & 1u) * IDX_BANK_STRIDE;
      const auto r_rd = rsrc(bank + IDX_ROW_DONE + m);
      unsigned rd = (unsigned)BLD1(r_rd, 0, A_SC1);
      for (int spin = 0; rd < (unsigned)n_tiles_per_row; spin++) {
        if (spin > (1 << 22)) { trip_ci(p.ctl, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        rd = (unsigned)BLD1(r_rd, 0, A_SC1);
      }
    }
    bar();
    inv_l1();

    if constexpr (!CAND_MODE) {
      const int n_blk = (n_vis + p.block_size - 1) / p.block_size;
      const float* arr_in = is_cb_wg
          ? (p.block_max_out + (int64_t)m * p.block_max_stride)
          : (p.out_scores + (int64_t)m * p.score_stride);
      const int arr_n = is_cb_wg ? n_blk : n_vis;
      const int arr_k = is_cb_wg ? p.topk_blocks : p.topk;
      int32_t* dst_idx = is_cb_wg
          ? (p.cand_blocks_out + (int64_t)m * p.topk_blocks)
          : sm.p3.idx_lds;
      if (arr_n <= arr_k) {
        for (int bi = tid; bi < arr_k; bi += 256) {
          dst_idx[bi] = (bi < arr_n) ? bi : -1;
        }
      } else {
        // Mode A score Top-K uses zero-bitonic O(log K) sorted merge directly!
        radix_topk_select(
            arr_in, arr_n, arr_k, dst_idx, sm.p3.hist_lds, sm.p3.state_lds,
            !is_cb_wg, is_cb_wg ? nullptr : sm.p3.gt_lds);
      }
      if (!is_cb_wg) {
        for (int j = tid; j < p.topk; j += 256) {
          const int32_t pos_j = sm.p3.idx_lds[j];
          out_row[j] = (pos_j < n_vis) ? (req_row[pos_j * p.ratio] / p.ratio) : -1;
        }
      }
    } else {
      const float* sc_row = p.out_scores + (int64_t)m * p.score_stride;
      const int32_t* cb_in = p.cand_blocks_in + (int64_t)m * p.cand_n_blocks;
      const bool bs_pow2 = (p.block_size & (p.block_size - 1)) == 0;
      const int bs_shift = __ffs(p.block_size) - 1;
      const int bs_mask  = p.block_size - 1;

      radix_topk_select(sc_row, total_cols, p.topk, sm.p3.idx_lds, sm.p3.hist_lds, sm.p3.state_lds);
      int k_sort = 1;
      while (k_sort < p.topk) k_sort <<= 1;
      for (int j = tid; j < k_sort; j += 256) {
        if (j < p.topk) {
          const int ci = sm.p3.idx_lds[j];
          const int bi = bs_pow2 ? (ci >> bs_shift) : (ci / p.block_size);
          const int bo = bs_pow2 ? (ci & bs_mask)   : (ci - bi * p.block_size);
          const int blk = cb_in[bi];
          const int l_pos = (blk >= 0) ? (blk * p.block_size + bo) : -1;
          sm.p3.idx_lds[j] = (blk >= 0 && l_pos >= 0 && l_pos < n_vis) ? l_pos : 0x7FFFFFFF;
        } else {
          sm.p3.idx_lds[j] = 0x7FFFFFFF;
        }
      }
      bar();
      bitonic_sort_i32_asc(sm.p3.idx_lds, k_sort);
      for (int j = tid; j < p.topk; j += 256) {
        const int32_t pos_j = sm.p3.idx_lds[j];
        out_row[j] = (pos_j >= 0 && pos_j < n_vis) ? (req_row[pos_j * p.ratio] / p.ratio) : -1;
      }
    }
  }
  }

  // Race-free epoch hygiene: ALL 304 WGs sync via ctl[16] atomic so no delayed
  // WG can ever read ctl[0] == ep + 1 on entry; last-arriving WG waits for obank
  // zeroing, resets ctl[16] = 0, then advances ctl[0] = ep + 1!
  if (!all_trivial) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      if (atomic_add_l2(p.ctl + 16, 1u) + 1u == (uint32_t)IDX_GRID_WGS) {
        const auto r_obr = rsrc(p.pflags + (int)(ep & 1u) * IDX_BANK_STRIDE + IDX_OBANK_RDY);
        unsigned obr = (unsigned)BLD1(r_obr, 0, A_SC1);
        for (int spin = 0; obr != ep; spin++) {
          if (spin > (1 << 22)) { trip_ci(p.ctl, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          obr = (unsigned)BLD1(r_obr, 0, A_SC1);
        }
        const auto rc = rsrc(p.ctl);
        __builtin_amdgcn_raw_buffer_store_b32(0, rc, 16 * 4, 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_raw_buffer_store_b32((int)(ep + 1u), rc, 0, 0, A_SC1);
      }
    }
  }
}

}  // namespace dsv41_compress_index

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" {

int dsv41_compress_index_set_guard(void* guard_ptr) { return tile_guard::set_record(guard_ptr); }
int dsv41_c1_params_size() { return (int)sizeof(dsv41_compress_index::C1Params); }
int dsv41_c2_params_size() { return (int)sizeof(dsv41_compress_index::C2Params); }
int dsv41_idx_qw_params_size() { return (int)sizeof(dsv41_compress_index::IdxQWParams); }
int dsv41_idx_logits_params_size() { return (int)sizeof(dsv41_compress_index::IdxLogitsParams); }
int dsv41_idx_topk_params_size() { return (int)sizeof(dsv41_compress_index::IdxTopKParams); }
int dsv41_c1_fused_params_size() { return (int)sizeof(dsv41_compress_index::C1FusedParams); }
int dsv41_c2_fused_params_size() { return (int)sizeof(dsv41_compress_index::C2FusedParams); }
int dsv41_idx_fused_params_size() { return (int)sizeof(dsv41_compress_index::IdxFusedParams); }
int dsv41_c1_compress_launch(const dsv41_compress_index::C1Params* p, hipStream_t stream) {
  if (!p || p->M <= 0) return 0;
  const int nmt = (p->M + 15) / 16;
  // Split-K=8 for C1 (32 * 8 = 256 WGs -> 84% of 304 CUs!), Multi-MT reuses W across M=1..48!
  if (nmt == 1) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::bf16_linear_proj_mfma_sk_kernel<8, 1>),
        dim3(dsv41_compress_index::KV_DIM / 16, 8, 1), dim3(256), 0, stream,
        p->x, p->wkv_w, reinterpret_cast<float*>(p->kv_scratch), p->M,
        dsv41_compress_index::KV_DIM, dsv41_compress_index::HIDDEN_DIM);
  } else if (nmt == 2) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::bf16_linear_proj_mfma_sk_kernel<8, 2>),
        dim3(dsv41_compress_index::KV_DIM / 16, 8, 1), dim3(256), 0, stream,
        p->x, p->wkv_w, reinterpret_cast<float*>(p->kv_scratch), p->M,
        dsv41_compress_index::KV_DIM, dsv41_compress_index::HIDDEN_DIM);
  } else {
    hipLaunchKernelGGL(
        (dsv41_compress_index::bf16_linear_proj_mfma_sk_kernel<8, 3>),
        dim3(dsv41_compress_index::KV_DIM / 16, 8, (nmt + 2) / 3), dim3(256), 0, stream,
        p->x, p->wkv_w, reinterpret_cast<float*>(p->kv_scratch), p->M,
        dsv41_compress_index::KV_DIM, dsv41_compress_index::HIDDEN_DIM);
  }
  hipLaunchKernelGGL(
      dsv41_compress_index::c1_norm_rope_store_kernel,
      dim3(p->M), dim3(512), 0, stream, *p);
  return (int)hipGetLastError();
}

int dsv41_c2_compress_launch(const dsv41_compress_index::C2Params* p, hipStream_t stream) {
  if (!p || p->M <= 0) return 0;
  const int nmt = (p->M + 15) / 16;
  // Split-K=4 for C2 (64 * 4 = 256 WGs -> 84% of 304 CUs!), Multi-MT reuses W across M=1..48!
  if (nmt == 1) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::bf16_linear_proj_mfma_sk_kernel<4, 1>),
        dim3(1024 / 16, 4, 1), dim3(256), 0, stream,
        p->x, p->wkv_gate_w, p->sk_partial, p->M,
        1024, dsv41_compress_index::HIDDEN_DIM);
  } else if (nmt == 2) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::bf16_linear_proj_mfma_sk_kernel<4, 2>),
        dim3(1024 / 16, 4, 1), dim3(256), 0, stream,
        p->x, p->wkv_gate_w, p->sk_partial, p->M,
        1024, dsv41_compress_index::HIDDEN_DIM);
  } else {
    hipLaunchKernelGGL(
        (dsv41_compress_index::bf16_linear_proj_mfma_sk_kernel<4, 3>),
        dim3(1024 / 16, 4, (nmt + 2) / 3), dim3(256), 0, stream,
        p->x, p->wkv_gate_w, p->sk_partial, p->M,
        1024, dsv41_compress_index::HIDDEN_DIM);
  }
  hipLaunchKernelGGL(
      dsv41_compress_index::c2_pair_pool_store_kernel,
      dim3(p->M), dim3(512), 0, stream, *p);
  if (p->M >= p->ring_size && p->M > 1) {
    hipLaunchKernelGGL(
        dsv41_compress_index::c2_state_write_kernel,
        dim3(p->M), dim3(256), 0, stream, *p);
  }
  return (int)hipGetLastError();
}

int dsv41_idx_qw_launch(const dsv41_compress_index::IdxQWParams* p, hipStream_t stream) {
  if (!p || p->M <= 0) return 0;
  // by in 0..15: Q RoPE + fake_quant_fp4 (M x 16 WGs)
  // by in 16..31: Split-K=8 for weights_proj (Multi-MT reuses weights across M=1..48!)
  const int nmt = (p->M + 15) / 16;
  dim3 grid(p->M, 16 + 16);
  if (nmt == 1) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::indexer_q_w_prep_kernel<1>),
        grid, dim3(256), 0, stream, *p);
  } else if (nmt == 2) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::indexer_q_w_prep_kernel<2>),
        grid, dim3(256), 0, stream, *p);
  } else {
    hipLaunchKernelGGL(
        (dsv41_compress_index::indexer_q_w_prep_kernel<3>),
        grid, dim3(256), 0, stream, *p);
  }
  return (int)hipGetLastError();
}

int dsv41_idx_logits_launch(const dsv41_compress_index::IdxLogitsParams* p, hipStream_t stream) {
  if (!p || p->M <= 0) return 0;
  int total_cols = (p->cand_blocks != nullptr) ? (p->cand_n_blocks * p->block_size) : p->lmax;
  if (total_cols <= 0) return 0;
  dim3 grid((total_cols + 63) / 64, p->M);
  hipLaunchKernelGGL(
      dsv41_compress_index::fp4_index_logits_paged_kernel,
      grid, dim3(256), 0, stream, *p);
  return (int)hipGetLastError();
}

int dsv41_idx_topk_launch(const dsv41_compress_index::IdxTopKParams* p, hipStream_t stream) {
  if (!p || p->M <= 0) return 0;
  hipLaunchKernelGGL(
      dsv41_compress_index::index_topk_and_candidates_kernel,
      dim3(p->M), dim3(256), 0, stream, *p);
  return (int)hipGetLastError();
}

int dsv41_c1_compress_1launch(const dsv41_compress_index::C1FusedParams* fp, hipStream_t stream) {
  if (!fp || fp->base.M <= 0) return 0;
  const int M = fp->base.M;
  if (M <= 16) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::c1_compress_1launch_kernel<1>),
        dim3(256), dim3(256), 0, stream, *fp);
  } else if (M <= 32) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::c1_compress_1launch_kernel<2>),
        dim3(256), dim3(256), 0, stream, *fp);
  } else if (M <= 48) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::c1_compress_1launch_kernel<3>),
        dim3(256), dim3(256), 0, stream, *fp);
  } else {
    return dsv41_c1_compress_launch(&fp->base, stream);
  }
  return (int)hipGetLastError();
}

int dsv41_c2_compress_1launch(const dsv41_compress_index::C2FusedParams* fp, hipStream_t stream) {
  if (!fp || fp->base.M <= 0) return 0;
  const int M = fp->base.M;
  if (M <= 16) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::c2_compress_1launch_kernel<1>),
        dim3(256), dim3(256), 0, stream, *fp);
  } else if (M <= 32) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::c2_compress_1launch_kernel<2>),
        dim3(256), dim3(256), 0, stream, *fp);
  } else if (M <= 48) {
    hipLaunchKernelGGL(
        (dsv41_compress_index::c2_compress_1launch_kernel<3>),
        dim3(256), dim3(256), 0, stream, *fp);
  } else {
    return dsv41_c2_compress_launch(&fp->base, stream);
  }
  return (int)hipGetLastError();
}
int dsv41_indexer_1launch(const dsv41_compress_index::IdxFusedParams* p, hipStream_t stream) {
  if (!p || p->M <= 0 || p->lmax <= 0) return 0;
  const int M = p->M;
  const bool cand = (p->cand_blocks_in != nullptr);
  const dim3 grid(dsv41_compress_index::IDX_GRID_WGS);
  const dim3 blk(256);
  if (!cand) {
    if (M <= 16) {
      hipLaunchKernelGGL((dsv41_compress_index::indexer_1launch_kernel<1, false>), grid, blk, 0, stream, *p);
    } else if (M <= 32) {
      hipLaunchKernelGGL((dsv41_compress_index::indexer_1launch_kernel<2, false>), grid, blk, 0, stream, *p);
    } else if (M <= 48) {
      hipLaunchKernelGGL((dsv41_compress_index::indexer_1launch_kernel<3, false>), grid, blk, 0, stream, *p);
    } else {
      return -1;
    }
  } else {
    if (M <= 16) {
      hipLaunchKernelGGL((dsv41_compress_index::indexer_1launch_kernel<1, true>), grid, blk, 0, stream, *p);
    } else if (M <= 32) {
      hipLaunchKernelGGL((dsv41_compress_index::indexer_1launch_kernel<2, true>), grid, blk, 0, stream, *p);
    } else if (M <= 48) {
      hipLaunchKernelGGL((dsv41_compress_index::indexer_1launch_kernel<3, true>), grid, blk, 0, stream, *p);
    } else {
      return -1;
    }
  }
  return (int)hipGetLastError();
}

}  // extern "C"


// === RadAuxEngramIdx: Fused indexer.wq_b + 3x Faster Long-Ctx FP4 Logits + Parallel Radix Top-K ===
namespace rad_idx_v3 {

constexpr int HIDDEN_DIM   = 5120;
constexpr int Q_LORA_DIM   = 1280;
constexpr int IDX_HEADS    = 32;
constexpr int IDX_DIM      = 128;
constexpr int IDX_ROPE_DIM = 64;
constexpr float FP4_AMAX_FLOOR = 6.0f * 1.1754943508222875e-38f;
constexpr int A_SC1 = 16;
constexpr int A_W   = 18;

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = (unsigned)__builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = (unsigned)__builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}

#define BLD(r, off, aux)     __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD1(r, off, aux)    __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))
#define BST1(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b32((v), (r), (off), 0, (aux))
#define BST2(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b64((v), (r), (off), 0, (aux))
#define BST4(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b128((v), (r), (off), 0, (aux))

__device__ __forceinline__ uint32_t atomic_add_l2(uint32_t* ptr, uint32_t val) {
  return __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void bar() { __syncthreads(); }
__device__ __forceinline__ void inv_l1() { asm volatile("buffer_inv sc0" ::: "memory"); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }
__device__ __forceinline__ float f2bf2f(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ uint32_t f2bf2(float a, float b) {
  return (uint32_t)f2bf(a) | ((uint32_t)f2bf(b) << 16);
}
__device__ __forceinline__ v4s s01(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s s23(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ v4s unpack_fp8x4_bf16(int w) {
  const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, false);
  const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, true);
  return __builtin_bit_cast(v4s, (v2i){
      (int)__builtin_amdgcn_perm(__float_as_uint(lo.y), __float_as_uint(lo.x), 0x07060302u),
      (int)__builtin_amdgcn_perm(__float_as_uint(hi.y), __float_as_uint(hi.x), 0x07060302u)});
}
__device__ __forceinline__ v4f mfma_bf16(v4s a, v4s b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ int64_t load_i64_or_i32(const void* ptr, int idx, int is_i64) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx] : (int64_t)static_cast<const int32_t*>(ptr)[idx];
}
__device__ __forceinline__ float subwarp_reduce_max32(float v) {
  v = fmaxf(v, __shfl_xor(v, 16, 64));
  v = fmaxf(v, __shfl_xor(v, 8, 64));
  v = fmaxf(v, __shfl_xor(v, 4, 64));
  v = fmaxf(v, __shfl_xor(v, 2, 64));
  v = fmaxf(v, __shfl_xor(v, 1, 64));
  return v;
}
__device__ __forceinline__ int32_t ceil_ue8m0_exp_raw(float x) {
  uint32_t u = __float_as_uint(x);
  return (int32_t)((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
}
__device__ __forceinline__ float inv_scale_ue8m0(int32_t exp) {
  return __uint_as_float((uint32_t)(254 - exp) << 23);
}
__device__ __forceinline__ float round_fp4_e2m1(float s) {
  const float ax = fminf(fabsf(s), 6.0f);
  float q;
  if (ax < 2.0f) q = rintf(ax * 2.0f) * 0.5f;
  else if (ax < 4.0f) q = rintf(ax);
  else q = rintf(ax * 0.5f) * 2.0f;
  return copysignf(q, s);
}
__device__ __forceinline__ float e2m1_decode(uint32_t code) {
  const uint32_t c = code & 7u;
  const uint32_t sign = (code & 8u) << 28;
  const uint32_t e = 126u + (c >> 1);
  const uint32_t m = ((c & 1u) & (uint32_t)(c >= 3u)) << 22;
  return __uint_as_float((c == 0u) ? sign : (sign | (e << 23) | m));
}
__device__ __forceinline__ uint32_t e2m1_scaled_to_bf16_u16_fast(uint32_t code, uint32_t exp_m1_sh7) {
  const uint32_t c = code & 7u;
  const uint32_t sign = (code & 8u) << 12;
  const uint32_t mag = exp_m1_sh7 + ((c >> 1) << 7) + (((c >= 3u) & (c & 1u)) << 6);
  return (c == 0u) ? sign : (sign | mag);
}
__device__ __forceinline__ uint32_t u32_to_ordered(uint32_t u) {
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ uint32_t float_to_ordered(float f) {
  return u32_to_ordered(__float_as_uint(f));
}
__device__ __forceinline__ uint32_t wave_inc_scan64(uint32_t v, int lane) {
  uint32_t t;
  t = __shfl_up(v, 1, 64);  if (lane >= 1)  v += t;
  t = __shfl_up(v, 2, 64);  if (lane >= 2)  v += t;
  t = __shfl_up(v, 4, 64);  if (lane >= 4)  v += t;
  t = __shfl_up(v, 8, 64);  if (lane >= 8)  v += t;
  t = __shfl_up(v, 16, 64); if (lane >= 16) v += t;
  t = __shfl_up(v, 32, 64); if (lane >= 32) v += t;
  return v;
}

// ============================================================================
// KERNEL 1: FUSED `indexer.wq_b` + Q RoPE + fake_quant_fp4 + `weights_proj` + SHORT-CTX EARLY-EXIT
// ============================================================================
struct RadIdxWqbQwParams {
  const uint16_t* q_lora;
  const uint8_t* wqb_w_pack;
  const float* wqb_s_pack;
  const uint16_t* x;
  const uint16_t* weights_proj_w;
  const float* freqs_real;
  const void* req;
  const void* pos;
  const int32_t* req_to_token;
  uint16_t* q_out;
  uint16_t* w_out;
  float* w_partial;
  uint32_t* w_done_cnt;
  int32_t* out_page_indices;
  int32_t* cand_blocks_out;
  int M;
  int max_pos;
  int lmax;
  int ratio;
  int req_stride;
  int out_stride;
  int topk;
  int topk_blocks;
  int block_size;
  int req_i64;
  int pos_i64;
  float head_weight_scale;
};

template <int NMT>
__global__ void __launch_bounds__(320, 2)
rad_idx_wqb_qw_kernel(RadIdxWqbQwParams p) {
  const int b = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, kg = lane >> 4, c = lane & 15;
  __shared__ uint32_t s_any_full;
  if (wave == 0) {
    bool nf = false;
    if (p.lmax > p.topk && lane < p.M) {
      const int64_t pm = load_i64_or_i32(p.pos, lane, p.pos_i64);
      const int nv = min((int)((pm + 1) / p.ratio), p.lmax);
      nf = (nv > p.topk);
    }
    const uint64_t bm = __ballot(nf);
    if (lane == 0) s_any_full = (bm != 0ull) ? 1u : 0u;
  }
  bar();
  if (s_any_full == 0u) {
    if (b < p.M) {
      const int64_t req_m = load_i64_or_i32(p.req, b, p.req_i64);
      const int64_t pos_m = load_i64_or_i32(p.pos, b, p.pos_i64);
      const int rsh = (p.ratio == 2) ? 1 : 0;
      const int n_vis = min((int)((pos_m + 1) >> rsh), p.lmax);
      const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
      int32_t* out_row = p.out_page_indices + (int64_t)b * p.out_stride;
      for (int j = tid; j < p.topk; j += 320) out_row[j] = (j < n_vis) ? (req_row[j << rsh] >> rsh) : -1;
      if (p.cand_blocks_out != nullptr) {
        const int n_blk = (n_vis + p.block_size - 1) / p.block_size;
        int32_t* cb_out = p.cand_blocks_out + (int64_t)b * p.topk_blocks;
        for (int bi = tid; bi < p.topk_blocks; bi += 320) cb_out[bi] = (bi < n_blk) ? bi : -1;
      }
    }
    return;
  }

  if (b < 128) {
    const int n32 = b, n16_0 = n32 * 2, h = n32 >> 2, blk32 = n32 & 3;
    constexpr int NCH_K = Q_LORA_DIM / 128;
    const auto r_w0 = rsrc(p.wqb_w_pack + (size_t)(n16_0 + 0) * NCH_K * 2048);
    const auto r_w1 = rsrc(p.wqb_w_pack + (size_t)(n16_0 + 1) * NCH_K * 2048);
    const auto r_s  = rsrc(p.wqb_s_pack + (size_t)n32 * (NCH_K * 4));
    const auto r_x  = rsrc(p.q_lora);
    const int woff0 = wave * 2048 + lane * 16, woff1 = (wave + 5) * 2048 + lane * 16;

    v4f ws0 = __builtin_bit_cast(v4f, BLD(r_s, wave * 16, 0));
    v4i wa0 = BLD(r_w0, woff0 + 0, A_W), wa1 = BLD(r_w0, woff0 + 1024, A_W);
    v4i wb0 = BLD(r_w1, woff0 + 0, A_W), wb1 = BLD(r_w1, woff0 + 1024, A_W);
    v4f ws1 = __builtin_bit_cast(v4f, BLD(r_s, (wave + 5) * 16, 0));
    v4i nwa0 = BLD(r_w0, woff1 + 0, A_W), nwa1 = BLD(r_w0, woff1 + 1024, A_W);
    v4i nwb0 = BLD(r_w1, woff1 + 0, A_W), nwb1 = BLD(r_w1, woff1 + 1024, A_W);

    v4f acc0[NMT], acc1[NMT];
    int x_row_off[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int row_c = t * 16 + c;
      x_row_off[t] = ((row_c < p.M) ? row_c : 0) * Q_LORA_DIM;
      acc0[t] = (v4f){0,0,0,0}; acc1[t] = (v4f){0,0,0,0};
    }
    auto run_k128 = [&](int kb, v4f ws, v4i a_0, v4i a_1, v4i b_0, v4i b_1) {
      const int k_base = kb * 128 + kg * 8;
      v4i x0[NMT], x1[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int xb = (x_row_off[t] + k_base) * 2;
        x0[t] = BLD(r_x, xb + 0, 0); x1[t] = BLD(r_x, xb + 64, 0);
      }
      {
        const v4s u0 = unpack_fp8x4_bf16(a_0.x), u1 = unpack_fp8x4_bf16(a_0.y);
        const v4s u2 = unpack_fp8x4_bf16(a_0.z), u3 = unpack_fp8x4_bf16(a_0.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p0 = mfma_bf16(s01(x0[t]), u0, (v4f){0,0,0,0}); p0 = mfma_bf16(s23(x0[t]), u1, p0);
          v4f p1 = mfma_bf16(s01(x1[t]), u2, (v4f){0,0,0,0}); p1 = mfma_bf16(s23(x1[t]), u3, p1);
          acc0[t] += p0 * ws[0] + p1 * ws[1];
        }
      }
      {
        const v4s u0 = unpack_fp8x4_bf16(b_0.x), u1 = unpack_fp8x4_bf16(b_0.y);
        const v4s u2 = unpack_fp8x4_bf16(b_0.z), u3 = unpack_fp8x4_bf16(b_0.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p0 = mfma_bf16(s01(x0[t]), u0, (v4f){0,0,0,0}); p0 = mfma_bf16(s23(x0[t]), u1, p0);
          v4f p1 = mfma_bf16(s01(x1[t]), u2, (v4f){0,0,0,0}); p1 = mfma_bf16(s23(x1[t]), u3, p1);
          acc1[t] += p0 * ws[0] + p1 * ws[1];
        }
      }
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int xb = (x_row_off[t] + k_base) * 2;
        x0[t] = BLD(r_x, xb + 128, 0); x1[t] = BLD(r_x, xb + 192, 0);
      }
      {
        const v4s u4 = unpack_fp8x4_bf16(a_1.x), u5 = unpack_fp8x4_bf16(a_1.y);
        const v4s u6 = unpack_fp8x4_bf16(a_1.z), u7 = unpack_fp8x4_bf16(a_1.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p2 = mfma_bf16(s01(x0[t]), u4, (v4f){0,0,0,0}); p2 = mfma_bf16(s23(x0[t]), u5, p2);
          v4f p3 = mfma_bf16(s01(x1[t]), u6, (v4f){0,0,0,0}); p3 = mfma_bf16(s23(x1[t]), u7, p3);
          acc0[t] += p2 * ws[2] + p3 * ws[3];
        }
      }
      {
        const v4s u4 = unpack_fp8x4_bf16(b_1.x), u5 = unpack_fp8x4_bf16(b_1.y);
        const v4s u6 = unpack_fp8x4_bf16(b_1.z), u7 = unpack_fp8x4_bf16(b_1.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p2 = mfma_bf16(s01(x0[t]), u4, (v4f){0,0,0,0}); p2 = mfma_bf16(s23(x0[t]), u5, p2);
          v4f p3 = mfma_bf16(s01(x1[t]), u6, (v4f){0,0,0,0}); p3 = mfma_bf16(s23(x1[t]), u7, p3);
          acc1[t] += p2 * ws[2] + p3 * ws[3];
        }
      }
    };
    run_k128(wave, ws0, wa0, wa1, wb0, wb1);
    run_k128(wave + 5, ws1, nwa0, nwa1, nwb0, nwb1);

    __shared__ float red[5][16][32];
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        red[wave][kg * 4 + r][0  + c] = acc0[t][r];
        red[wave][kg * 4 + r][16 + c] = acc1[t][r];
      }
      bar();
      for (int row_base = 0; row_base < 16; row_base += 10) {
        const int row = row_base + (tid >> 5), d32 = tid & 31, m = t * 16 + row;
        if (row < 16 && m < p.M) {
          float v = f2bf2f(red[0][row][d32] + red[1][row][d32] + red[2][row][d32]
                         + red[3][row][d32] + red[4][row][d32]);
          const float v_partner = __shfl_xor(v, 1, 64);
          if (blk32 >= 2) {
            int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
            if (pos_m < 0 || pos_m >= p.max_pos) pos_m = 0;
            const float* fr_row = p.freqs_real + pos_m * IDX_ROPE_DIM;
            const int d_rope = (blk32 - 2) * 32 + d32, pair = d_rope >> 1;
            const bool is_im = (d_rope & 1) != 0;
            const float re = is_im ? v_partner : v, im = is_im ? v : v_partner;
            const float fr = fr_row[2 * pair], fi = fr_row[2 * pair + 1];
            v = f2bf2f(is_im ? fmaf(re, fi, im * fr) : fmaf(re, fr, -(im * fi)));
          }
          const float amax = subwarp_reduce_max32(fabsf(v));
          const int32_t exp = ceil_ue8m0_exp_raw(fmaxf(amax, FP4_AMAX_FLOOR) * (1.0f / 6.0f));
          const float scale = __uint_as_float((uint32_t)exp << 23), inv_s = inv_scale_ue8m0(exp);
          const uint16_t bf_deq = f2bf(round_fp4_e2m1(v * inv_s) * scale);
          const uint32_t p_bf = __shfl_xor((uint32_t)bf_deq, 1, 64);
          if ((d32 & 1) == 0) {
            const int64_t out_off = ((int64_t)m * IDX_HEADS + h) * IDX_DIM + blk32 * 32 + d32;
            *reinterpret_cast<uint32_t*>(p.q_out + out_off) = (uint32_t)bf_deq | (p_bf << 16);
          }
        }
      }
      if (t + 1 < NMT) bar();
    }
  } else {
    const int wid = b - 128, n16 = wid >> 3, sk = wid & 7;
    constexpr int KBLOCKS = HIDDEN_DIM / 64, SK = 8, SK_BLK = KBLOCKS / SK;
    const int sk_base = sk * SK_BLK;
    const auto rx = rsrc(p.x);
    const auto rw = rsrc(p.weights_proj_w + ((size_t)n16 * KBLOCKS + (size_t)sk_base) * 1024);
    int x_base[NMT]; v4f acc[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int rc = (t * 16 + c < p.M) ? (t * 16 + c) : 0;
      x_base[t] = (rc * HIDDEN_DIM + sk_base * 64 + kg * 8) * 2;
      acc[t] = (v4f){0,0,0,0};
    }
    v4i w0 = BLD(rw, wave * 2048 + lane * 16, A_W), w1 = BLD(rw, wave * 2048 + 1024 + lane * 16, A_W);
    v4i nw0 = BLD(rw, (wave + 5) * 2048 + lane * 16, A_W), nw1 = BLD(rw, (wave + 5) * 2048 + 1024 + lane * 16, A_W);
    auto do_blk = [&](int blk, v4i ww0, v4i ww1) {
      const v4s bw0 = s01(ww0), bw1 = s23(ww0), bw2 = s01(ww1), bw3 = s23(ww1);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const v4i a0 = BLD(rx, x_base[t] + blk * 128, 0), a1 = BLD(rx, x_base[t] + blk * 128 + 64, 0);
        acc[t] = mfma_bf16(s01(a0), bw0, acc[t]); acc[t] = mfma_bf16(s23(a0), bw1, acc[t]);
        acc[t] = mfma_bf16(s01(a1), bw2, acc[t]); acc[t] = mfma_bf16(s23(a1), bw3, acc[t]);
      }
    };
    do_blk(wave, w0, w1); do_blk(wave + 5, nw0, nw1);
    __shared__ float red[5][16][16];
    const auto rp = rsrc(p.w_partial);
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[t][r];
      bar();
      if (tid < 64) {
        const int mr = tid >> 2, q = tid & 3, row = t * 16 + mr, h = n16 * 16 + q * 4;
        if (row < p.M) {
          v4f ov;
#pragma unroll
          for (int i = 0; i < 4; i++) ov[i] = red[0][mr][q*4+i]+red[1][mr][q*4+i]+red[2][mr][q*4+i]+red[3][mr][q*4+i]+red[4][mr][q*4+i];
          BST4(__builtin_bit_cast(v4i, ov), rp, (uint32_t)((((int)sk * p.M + row) * IDX_HEADS + h) * 4), A_SC1);
        }
      }
      if (t + 1 < NMT) bar();
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    __shared__ uint32_t is_last;
    if (tid == 0) {
      uint32_t* cnt = p.w_done_cnt + n16;
      const uint32_t prev = atomic_add_l2(cnt, 1u);
      is_last = (prev == (uint32_t)(SK - 1)) ? 1u : 0u;
      if (is_last) BST1(0, rsrc(cnt), 0, A_SC1);
    }
    bar();
    if (is_last && tid < 64) {
      const int mr = tid >> 2, q = tid & 3, h = n16 * 16 + q * 4;
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int row = t * 16 + mr;
        if (row < p.M) {
          v4f sum = {0,0,0,0};
#pragma unroll
          for (int s = 0; s < SK; s++) sum += __builtin_bit_cast(v4f, BLD(rp, (uint32_t)((((int)s * p.M + row) * IDX_HEADS + h) * 4), A_SC1));
          const v2i pkt = {
              (int)f2bf2(f2bf2f(sum[0]) * p.head_weight_scale, f2bf2f(sum[1]) * p.head_weight_scale),
              (int)f2bf2(f2bf2f(sum[2]) * p.head_weight_scale, f2bf2f(sum[3]) * p.head_weight_scale),
          };
          *reinterpret_cast<v2i*>(p.w_out + (int64_t)row * IDX_HEADS + h) = pkt;
        }
      }
    }
  }
}

// ============================================================================
// KERNEL 2: ULTRA-LEAN <= 88-VGPR (2 WGs/CU!) ZERO-DIV SHARED-K FP4 INDEX LOGITS v3!
//   Why v2 had 169 VGPRs: LLVM hoisted `raw_pay` and `e2m1_decode` inside the unrolled loop!
//   Fix: clean `if (exp >= 2 && exp <= 252) { fast loop } else { slow loop }` (identical to
//   original 2-WGs/CU code!) + ZERO 64-bit divisions + SHARED-K across `MAX_G = 6` DSpark tokens!
// ============================================================================
struct RadIdxLogitsParams {
  const uint16_t* q;
  const uint16_t* w;
  const void* req;
  const void* pos;
  const int32_t* req_to_token;
  const uint8_t* index_k_cache;
  const int32_t* cand_blocks;
  float* out_scores;
  float* block_max_out;
  int64_t idx_page_stride;
  int M;
  int lmax;
  int ratio;
  int req_stride;
  int idx_page_size;
  int cand_n_blocks;
  int block_size;
  int out_stride;
  int block_max_stride;
  int topk;
  int req_i64;
  int pos_i64;
  int tiles_per_wg;
  int q_group_size;
};

template <bool CAND_MODE, int MAX_G>
__global__ void __launch_bounds__(256, 2)
rad_fp4_index_logits_v3_kernel(RadIdxLogitsParams p) {
  const int tile_idx = blockIdx.x;
  const int m0 = blockIdx.y * MAX_G;
  if (m0 >= p.M) return;

  const int tid  = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int l16  = lane & 15;
  const int g4   = lane >> 4;

  const int g_cnt = min(MAX_G, p.M - m0);
  const int rsh = (p.ratio == 2) ? 1 : 0;
  const int ps_sh = __ffs(p.idx_page_size) - 1;
  const int64_t ps_mask = (int64_t)(p.idx_page_size - 1);
  const int total_cols = CAND_MODE ? (p.cand_n_blocks * p.block_size) : p.lmax;
  const int tile_start = tile_idx * 64;

  int max_n_vis = 0;
  int nv0 = 0;
  bool same_req = true;
  const int64_t req0 = load_i64_or_i32(p.req, m0, p.req_i64);
  if constexpr (MAX_G == 1) {
    nv0 = min((int)((load_i64_or_i32(p.pos, m0, p.pos_i64) + 1) >> rsh), p.lmax);
    max_n_vis = nv0;
    if (nv0 <= p.topk || (!CAND_MODE && tile_start >= nv0) || (CAND_MODE && tile_start >= total_cols)) return;
  } else {
    bool any = false;
    for (int g = 0; g < g_cnt; g++) {
      const int nv = min((int)((load_i64_or_i32(p.pos, m0 + g, p.pos_i64) + 1) >> rsh), p.lmax);
      if (nv > p.topk) { any = true; max_n_vis = max(max_n_vis, nv); }
      if (g > 0 && load_i64_or_i32(p.req, m0 + g, p.req_i64) != req0) same_req = false;
    }
    if (!any || (!CAND_MODE && tile_start >= max_n_vis)) return;
  }

  const int bs_sh = __ffs(p.block_size) - 1;
  const int bs_mask = p.block_size - 1;

  // CAND_MODE empty-tile fast exit: if all blocks covering this 64-col tile are < 0 (or out of range),
  // fill out_scores[tile] with -INFINITY directly and skip K dequant + all 16 MFMAs!
  if constexpr (CAND_MODE) {
    const int n_blks_tile = max(1, 64 >> bs_sh);
    const int blk_start = tile_start >> bs_sh;
    __shared__ uint32_t s_any_cand;
    if (wave == 0) {
      bool ok = false;
      if (lane < n_blks_tile) {
        const int bi = blk_start + lane;
        if (bi < p.cand_n_blocks) {
          const int blk = p.cand_blocks[(int64_t)m0 * p.cand_n_blocks + bi];
          if (blk >= 0 && (blk << bs_sh) < nv0) ok = true;
        }
      }
      const uint64_t bm = __ballot(ok);
      if (lane == 0) s_any_cand = (bm != 0ull) ? 1u : 0u;
    }
    bar();
    if (s_any_cand == 0u) {
      if (tid < 64) {
        const int out_pos = tile_start + tid;
        if (out_pos < p.out_stride) p.out_scores[(int64_t)m0 * p.out_stride + out_pos] = -INFINITY;
      }
      return;
    }
  }

  __shared__ uint16_t k_lds[64][136];
  __shared__ uint16_t q_lds[32][136];
  __shared__ float w_lds[32];
  __shared__ float red_lds[4][4][16];
  __shared__ float logit_lds[64];

  auto load_k_tile = [&](int64_t req_id, int nv_lim) {
    const int32_t* req_row = p.req_to_token + req_id * p.req_stride;
    const int k_row = tid >> 2;
    const int blk32 = tid & 3;
    int l_pos = -1;
    bool is_valid = false;
    if constexpr (!CAND_MODE) {
      l_pos = tile_start + k_row;
      is_valid = (l_pos < nv_lim);
    } else {
      const int c_idx = tile_start + k_row;
      if (c_idx < total_cols) {
        const int blk = p.cand_blocks[(int64_t)m0 * p.cand_n_blocks + (c_idx >> bs_sh)];
        if (blk >= 0) {
          l_pos = (blk << bs_sh) + (c_idx & bs_mask);
          is_valid = (l_pos >= 0 && l_pos < nv_lim);
        }
      }
    }
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&k_lds[k_row][blk32 * 32]);
    if (is_valid) {
      const int64_t slot = (int64_t)(req_row[l_pos << rsh] >> rsh);
      const int64_t page = slot >> ps_sh;
      const int64_t off  = slot & ps_mask;
      const uint8_t* page_ptr = p.index_k_cache + page * p.idx_page_stride;
      const uint32_t exp = (uint32_t)page_ptr[(int64_t)p.idx_page_size * 64 + off * 4 + blk32];
      const v4i raw_pay = *reinterpret_cast<const v4i*>(page_ptr + off * 64 + blk32 * 16);
      if (exp >= 2u && exp <= 252u) {
        const uint32_t e7 = (exp - 1u) << 7;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t v = (uint32_t)raw_pay[w];
#pragma unroll
          for (int bi = 0; bi < 4; ++bi) {
            const uint32_t bv = (v >> (bi * 8)) & 0xFFu;
            dst_u32[w * 4 + bi] = e2m1_scaled_to_bf16_u16_fast(bv & 0xFu, e7)
                                | (e2m1_scaled_to_bf16_u16_fast(bv >> 4, e7) << 16);
          }
        }
      } else {
        const float sc = __uint_as_float(exp << 23);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t v = (uint32_t)raw_pay[w];
#pragma unroll
          for (int bi = 0; bi < 4; ++bi) {
            const uint32_t bv = (v >> (bi * 8)) & 0xFFu;
            dst_u32[w * 4 + bi] = (uint32_t)f2bf(e2m1_decode(bv & 0xFu) * sc)
                                | ((uint32_t)f2bf(e2m1_decode(bv >> 4) * sc) << 16);
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) dst_u32[i] = 0u;
    }
  };

  // Cooperative load & dequantize 64 K rows ONCE when MAX_G==1 or all MAX_G tokens share req0!
  if (MAX_G == 1 || same_req) {
    load_k_tile(req0, max_n_vis);
  }

  // If MAX_G == 1, load Q[m0] BEFORE the single bar() to overlap with K loads!
  if constexpr (MAX_G == 1) {
    if (tid < 32) w_lds[tid] = bf2f(p.w[(int64_t)m0 * IDX_HEADS + tid]);
    const uint16_t* q_base = p.q + (int64_t)m0 * IDX_HEADS * IDX_DIM;
    for (int i = tid; i < 32 * 16; i += 256) {
      const int h = i >> 4, d8 = (i & 15) << 3;
      *reinterpret_cast<v4i*>(&q_lds[h][d8]) = *reinterpret_cast<const v4i*>(&q_base[h * IDX_DIM + d8]);
    }
    bar();
  } else if (same_req) {
    bar();
  }

  const int k_col = wave * 16 + l16;

#pragma nounroll
  for (int g = 0; g < g_cnt; ++g) {
    const int m  = m0 + g;
    const int nv = (MAX_G == 1) ? nv0 : min((int)((load_i64_or_i32(p.pos, m, p.pos_i64) + 1) >> rsh), p.lmax);
    if (nv <= p.topk || (!CAND_MODE && tile_start >= nv)) continue;

    if constexpr (MAX_G > 1) {
      if (!same_req) {
        load_k_tile(load_i64_or_i32(p.req, m, p.req_i64), nv);
      }
      if (tid < 32) w_lds[tid] = bf2f(p.w[(int64_t)m * IDX_HEADS + tid]);
      const uint16_t* q_base = p.q + (int64_t)m * IDX_HEADS * IDX_DIM;
      for (int i = tid; i < 32 * 16; i += 256) {
        const int h = i >> 4, d8 = (i & 15) << 3;
        *reinterpret_cast<v4i*>(&q_lds[h][d8]) = *reinterpret_cast<const v4i*>(&q_base[h * IDX_DIM + d8]);
      }
      bar();
    }

    float h_sum = 0.0f;
#pragma unroll
    for (int h_blk = 0; h_blk < 2; ++h_blk) {
      const int h_base = h_blk * 16;
      v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int d = 0; d < IDX_DIM; d += 16) {
        v4s a_vec, b_vec;
        const int d_off = d + g4 * 4;
        *reinterpret_cast<uint64_t*>(&a_vec) = *reinterpret_cast<const uint64_t*>(&q_lds[h_base + l16][d_off]);
        *reinterpret_cast<uint64_t*>(&b_vec) = *reinterpret_cast<const uint64_t*>(&k_lds[k_col][d_off]);
        acc = mfma_bf16(a_vec, b_vec, acc);
      }
      const int h0 = h_base + g4 * 4;
      h_sum += (f2bf2f(fmaxf(f2bf2f(acc[0]), 0.0f) * w_lds[h0 + 0])
              + f2bf2f(fmaxf(f2bf2f(acc[1]), 0.0f) * w_lds[h0 + 1]))
             + (f2bf2f(fmaxf(f2bf2f(acc[2]), 0.0f) * w_lds[h0 + 2])
              + f2bf2f(fmaxf(f2bf2f(acc[3]), 0.0f) * w_lds[h0 + 3]));
    }
    red_lds[wave][g4][l16] = h_sum;
    bar();

    if (g4 == 0) {
      const float total = (red_lds[wave][0][l16] + red_lds[wave][1][l16])
                        + (red_lds[wave][2][l16] + red_lds[wave][3][l16]);
      const int out_pos = tile_start + k_col;
      bool col_ok;
      if constexpr (!CAND_MODE) col_ok = (out_pos < nv);
      else {
        const int blk = (out_pos < total_cols) ? p.cand_blocks[(int64_t)m * p.cand_n_blocks + (out_pos >> bs_sh)] : -1;
        const int lp = (blk >= 0) ? ((blk << bs_sh) + (out_pos & bs_mask)) : -1;
        col_ok = (blk >= 0 && lp >= 0 && lp < nv);
      }
      const float logit = col_ok ? f2bf2f(total) : -INFINITY;
      logit_lds[k_col] = logit;
      if (out_pos < p.out_stride) p.out_scores[(int64_t)m * p.out_stride + out_pos] = logit;
    }
    if constexpr (!CAND_MODE) {
      if (p.block_max_out != nullptr) {
        bar();
        const int bs = p.block_size;
        if (tid * bs < 64) {
          const int blk_global = (tile_start + tid * bs) >> bs_sh;
          const int last_blk = (nv - 1) >> bs_sh;
          if (blk_global < p.block_max_stride && blk_global <= last_blk) {
            float bmax = (blk_global == last_blk) ? INFINITY : -INFINITY;
            if (blk_global != last_blk) {
              const int base = tid * bs;
              for (int i = 0; i < bs; ++i) bmax = fmaxf(bmax, logit_lds[base + i]);
            }
            p.block_max_out[(int64_t)m * p.block_max_stride + blk_global] = bmax;
          }
        }
      }
    }
    if constexpr (MAX_G > 1) {
      if (g + 1 < g_cnt) bar();
    }
  }
}

// ============================================================================
// KERNEL 3: ULTRA-FAST 2-BARRIER ATOMIC-HISTOGRAM PARALLEL TOP-K v3!
//   - `S == 1` (N <= 8192): 100% IN-LDS ZERO-GLOBAL-TRAFFIC fast path!
//     AND runs `scores` (rt < M) AND `block_max` (rt >= M) IN PARALLEL!
//   - `S > 1` (16K..64K): Direct L2 atomicAdd into 256-bin `hist_sum[rt, 256]` (1 load/thread
//     in LAST WG instead of looping over S histograms!) + 2 single-line waits + LAST-WG finalize!
// ============================================================================
constexpr int MAX_TOPK_SPLITS = 32;
constexpr int MAX_RTASKS      = 128;
constexpr int RT_BK_STRIDE    = 16;

struct RadParallelTopKV3Params {
  const float* scores;
  const float* block_max;
  const void* req;
  const void* pos;
  const int32_t* req_to_token;
  const int32_t* cand_blocks_in;
  int32_t* out_page_indices;
  int32_t* cand_blocks_out;
  uint32_t* hist_sum;             // [MAX_RTASKS, 2 (par), 2 (pass), 256] uint32 (ONLY 512 KB total!)
  uint32_t* rt_bank;              // [MAX_RTASKS, 2, 16] uint32 (zero-init once!)
  int32_t* gt_buf;                // [MAX_RTASKS, 2048] int32
  int32_t* eq_buf;                // [MAX_RTASKS, 2048] int32
  uint32_t* ctl;                  // [64]: ctl[0]=epoch (init 1), ctl[1]=exit_cnt
  int M;
  int lmax;
  int ratio;
  int req_stride;
  int score_stride;
  int block_max_stride;
  int out_stride;
  int topk;
  int topk_blocks;
  int cand_n_blocks;
  int block_size;
  int req_i64;
  int pos_i64;
  int n_splits;
};

__device__ __forceinline__ void bitonic_sort_512_asc(int32_t* arr) {
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  auto sort64 = [&](int base, bool dir_asc) {
    int32_t v = arr[base + tid];
#pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
#pragma unroll
      for (int j = k >> 1; j > 0; j >>= 1) {
        const int32_t other = __shfl_xor(v, j, 64);
        const bool asc_st = (k == 64) ? dir_asc : ((lane & k) == 0);
        const bool want_min = ((lane & j) == 0) ? asc_st : !asc_st;
        v = want_min ? min(v, other) : max(v, other);
      }
    }
    arr[base + tid] = v;
  };
  sort64(0, (wave & 1) == 0);
  sort64(256, (wave & 1) == 0);
  bar();
#pragma unroll
  for (int k = 128; k <= 512; k <<= 1) {
    for (int j = k >> 1; j >= 64; j >>= 1) {
      const int blk_id = tid / j;
      const int idx = blk_id * (j << 1) + (tid - blk_id * j);
      const int ixj = idx + j;
      const int32_t a = arr[idx], b = arr[ixj];
      const bool asc = ((idx & k) == 0);
      if ((asc && a > b) || (!asc && a < b)) { arr[idx] = b; arr[ixj] = a; }
      bar();
    }
    auto fin64 = [&](int base) {
      const int gidx = base + tid;
      const bool asc = ((gidx & k) == 0);
      int32_t v = arr[gidx];
#pragma unroll
      for (int j = 32; j > 0; j >>= 1) {
        const int32_t other = __shfl_xor(v, j, 64);
        const bool want_min = ((lane & j) == 0) ? asc : !asc;
        v = want_min ? min(v, other) : max(v, other);
      }
      arr[gidx] = v;
    };
    fin64(0); fin64(256);
    if (k < 512) bar();
  }
  bar();
}

// Fast 100%-LDS single-WG BF16 radix Top-K (for S == 1: 4K ctx & block_max!)
__device__ __forceinline__ void single_wg_bf16_topk(
    const float* __restrict__ arr, int n, int k,
    int32_t* __restrict__ out_idx, uint32_t* __restrict__ hist_lds, uint32_t* __restrict__ st_lds,
    bool sort_asc, int32_t* __restrict__ gt_lds) {
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  uint32_t* const my_hist = hist_lds + wave * 256;
  if (tid == 0) { st_lds[0] = 0u; st_lds[1] = (uint32_t)k; }
  bar();

  auto sel_b = [&](uint32_t shift, uint32_t cur_pref) {
    const uint32_t rev_b = 255u - (uint32_t)tid;
    const uint32_t cnt = hist_lds[rev_b] + hist_lds[256u + rev_b] + hist_lds[512u + rev_b] + hist_lds[768u + rev_b];
    const uint32_t w_inc = wave_inc_scan64(cnt, lane);
    if (lane == 63) st_lds[12 + wave] = w_inc;
    bar();
    uint32_t w_off = 0u;
    if (wave >= 1) w_off += st_lds[12];
    if (wave >= 2) w_off += st_lds[13];
    if (wave >= 3) w_off += st_lds[14];
    const uint32_t tot_inc = w_off + w_inc, tot_exc = tot_inc - cnt, rem = st_lds[1];
    if (tot_exc < rem && tot_inc >= rem) {
      st_lds[0] = cur_pref | (rev_b << shift);
      st_lds[1] = rem - tot_exc;
    }
    bar();
  };

  const bool aligned16 = ((((uintptr_t)arr) & 15u) == 0u);
  const int n4 = aligned16 ? (n >> 2) : 0;
  const v4i* arr4 = reinterpret_cast<const v4i*>(arr);
  const int tail_base = n4 << 2;

  // Pass 0
  for (int w = 0; w < 4; ++w) hist_lds[w * 256 + tid] = 0u;
  bar();
  for (int i4 = tid; i4 < n4; i4 += 256) {
    const v4i v0 = arr4[i4];
    atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[0]) >> 24], 1u);
    atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[1]) >> 24], 1u);
    atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[2]) >> 24], 1u);
    atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[3]) >> 24], 1u);
  }
  for (int i = tail_base + tid; i < n; i += 256) atomicAdd(&my_hist[float_to_ordered(arr[i]) >> 24], 1u);
  bar();
  sel_b(24u, 0u);

  // Pass 1
  const uint32_t pref0 = st_lds[0];
  for (int w = 0; w < 4; ++w) hist_lds[w * 256 + tid] = 0u;
  bar();
  for (int i4 = tid; i4 < n4; i4 += 256) {
    const v4i v0 = arr4[i4];
    const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]), k1 = u32_to_ordered((uint32_t)v0[1]);
    const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]), k3 = u32_to_ordered((uint32_t)v0[3]);
    if ((k0 & 0xFF000000u) == pref0) atomicAdd(&my_hist[(k0 >> 16) & 0xFFu], 1u);
    if ((k1 & 0xFF000000u) == pref0) atomicAdd(&my_hist[(k1 >> 16) & 0xFFu], 1u);
    if ((k2 & 0xFF000000u) == pref0) atomicAdd(&my_hist[(k2 >> 16) & 0xFFu], 1u);
    if ((k3 & 0xFF000000u) == pref0) atomicAdd(&my_hist[(k3 >> 16) & 0xFFu], 1u);
  }
  for (int i = tail_base + tid; i < n; i += 256) {
    const uint32_t kk = float_to_ordered(arr[i]);
    if ((kk & 0xFF000000u) == pref0) atomicAdd(&my_hist[(kk >> 16) & 0xFFu], 1u);
  }
  bar();
  sel_b(16u, pref0);

  const uint32_t thresh = st_lds[0] & 0xFFFF0000u;
  if (k <= 1024) {
    int32_t* const eq_l = reinterpret_cast<int32_t*>(hist_lds);
    int32_t* const gt_d = (sort_asc && gt_lds != nullptr) ? gt_lds : out_idx;
    uint32_t gt_tot = 0u, eq_tot = 0u;
    for (int base = 0; base < n; base += 2048) {
      const int i0 = base + tid * 8;
      uint32_t gm = 0u, em = 0u;
      if (aligned16 && i0 + 8 <= n) {
        const v4i v0 = arr4[i0 >> 2], v1 = arr4[(i0 >> 2) + 1];
        const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]) & 0xFFFF0000u;
        const uint32_t k1 = u32_to_ordered((uint32_t)v0[1]) & 0xFFFF0000u;
        const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]) & 0xFFFF0000u;
        const uint32_t k3 = u32_to_ordered((uint32_t)v0[3]) & 0xFFFF0000u;
        const uint32_t k4 = u32_to_ordered((uint32_t)v1[0]) & 0xFFFF0000u;
        const uint32_t k5 = u32_to_ordered((uint32_t)v1[1]) & 0xFFFF0000u;
        const uint32_t k6 = u32_to_ordered((uint32_t)v1[2]) & 0xFFFF0000u;
        const uint32_t k7 = u32_to_ordered((uint32_t)v1[3]) & 0xFFFF0000u;
        gm = ((k0>thresh)?1u:0u)|((k1>thresh)?2u:0u)|((k2>thresh)?4u:0u)|((k3>thresh)?8u:0u)
           | ((k4>thresh)?16u:0u)|((k5>thresh)?32u:0u)|((k6>thresh)?64u:0u)|((k7>thresh)?128u:0u);
        em = ((k0==thresh)?1u:0u)|((k1==thresh)?2u:0u)|((k2==thresh)?4u:0u)|((k3==thresh)?8u:0u)
           | ((k4==thresh)?16u:0u)|((k5==thresh)?32u:0u)|((k6==thresh)?64u:0u)|((k7==thresh)?128u:0u);
      } else {
        for (int c = 0; c < 8; ++c) if (i0 + c < n) {
          const uint32_t kk = float_to_ordered(arr[i0 + c]) & 0xFFFF0000u;
          if (kk > thresh) gm |= (1u << c); else if (kk == thresh) em |= (1u << c);
        }
      }
      const uint32_t gc = __popc(gm), ec = __popc(em);
      const uint32_t gi = wave_inc_scan64(gc, lane), ei = wave_inc_scan64(ec, lane);
      if (lane == 63) { st_lds[4 + wave] = gi; st_lds[8 + wave] = ei; }
      bar();
      uint32_t gwo = 0u, ewo = 0u;
      if (wave >= 1) { gwo += st_lds[4]; ewo += st_lds[8]; }
      if (wave >= 2) { gwo += st_lds[5]; ewo += st_lds[9]; }
      if (wave >= 3) { gwo += st_lds[6]; ewo += st_lds[10]; }
      uint32_t gpos = gt_tot + gwo + (gi - gc), epos = eq_tot + ewo + (ei - ec);
      while (gm) { const int c = __ffs(gm) - 1; gm &= (gm - 1u); if ((int)gpos < k) gt_d[gpos] = i0 + c; gpos++; }
      if ((int)eq_tot < k) while (em) { const int c = __ffs(em) - 1; em &= (em - 1u); if ((int)epos < k) eq_l[epos] = i0 + c; epos++; }
      gt_tot += st_lds[4] + st_lds[5] + st_lds[6] + st_lds[7];
      eq_tot += st_lds[8] + st_lds[9] + st_lds[10] + st_lds[11];
      if (base + 2048 < n) bar();
    }
    bar();
    const int gt_cnt = min((int)gt_tot, k), need_eq = k - gt_cnt;
    if (sort_asc && gt_lds != nullptr) {
      if (need_eq == 0) { for (int j = tid; j < k; j += 256) out_idx[j] = gt_d[j]; }
      else if (gt_cnt == 0) { for (int j = tid; j < k; j += 256) out_idx[j] = eq_l[j]; }
      else {
        for (int j = tid; j < gt_cnt; j += 256) {
          const int32_t v = gt_d[j]; int l = 0, r = need_eq;
          while (l < r) { int mid = (l + r) >> 1; if (eq_l[mid] < v) l = mid + 1; else r = mid; }
          out_idx[j + l] = v;
        }
        for (int j = tid; j < need_eq; j += 256) {
          const int32_t v = eq_l[j]; int l = 0, r = gt_cnt;
          while (l < r) { int mid = (l + r) >> 1; if (gt_d[mid] < v) l = mid + 1; else r = mid; }
          out_idx[j + l] = v;
        }
      }
      bar();
    } else if (need_eq > 0) {
      for (int j = tid; j < need_eq; j += 256) out_idx[gt_cnt + j] = eq_l[j];
      bar();
    }
  } else {
    // k = 2048 (cand_blocks_out): fast single-pass wave-scan directly to out_idx!
    uint32_t gt_tot = 0u, eq_tot = 0u;
    // First write gt directly, then eq — 2 tiny passes on N<=8192 (4 iters = 1.5us!)
    for (int base = 0; base < n; base += 2048) {
      const int i0 = base + tid * 8;
      uint32_t gm = 0u;
      if (aligned16 && i0 + 8 <= n) {
        const v4i v0 = arr4[i0 >> 2], v1 = arr4[(i0 >> 2) + 1];
        gm = (((u32_to_ordered((uint32_t)v0[0])&0xFFFF0000u)>thresh)?1u:0u)|(((u32_to_ordered((uint32_t)v0[1])&0xFFFF0000u)>thresh)?2u:0u)
           | (((u32_to_ordered((uint32_t)v0[2])&0xFFFF0000u)>thresh)?4u:0u)|(((u32_to_ordered((uint32_t)v0[3])&0xFFFF0000u)>thresh)?8u:0u)
           | (((u32_to_ordered((uint32_t)v1[0])&0xFFFF0000u)>thresh)?16u:0u)|(((u32_to_ordered((uint32_t)v1[1])&0xFFFF0000u)>thresh)?32u:0u)
           | (((u32_to_ordered((uint32_t)v1[2])&0xFFFF0000u)>thresh)?64u:0u)|(((u32_to_ordered((uint32_t)v1[3])&0xFFFF0000u)>thresh)?128u:0u);
      } else {
        for (int c = 0; c < 8; ++c) if (i0 + c < n && (float_to_ordered(arr[i0 + c]) & 0xFFFF0000u) > thresh) gm |= (1u << c);
      }
      const uint32_t gc = __popc(gm), gi = wave_inc_scan64(gc, lane);
      if (lane == 63) st_lds[4 + wave] = gi;
      bar();
      uint32_t gwo = 0u;
      if (wave >= 1) gwo += st_lds[4]; if (wave >= 2) gwo += st_lds[5]; if (wave >= 3) gwo += st_lds[6];
      uint32_t gpos = gt_tot + gwo + (gi - gc);
      while (gm) { const int c = __ffs(gm) - 1; gm &= (gm - 1u); if ((int)gpos < k) out_idx[gpos] = i0 + c; gpos++; }
      gt_tot += st_lds[4] + st_lds[5] + st_lds[6] + st_lds[7];
      if (base + 2048 < n) bar();
    }
    bar();
    const int gt_cnt = min((int)gt_tot, k);
    if (gt_cnt < k) {
      for (int base = 0; base < n && (int)(gt_cnt + eq_tot) < k; base += 2048) {
        const int i0 = base + tid * 8;
        uint32_t em = 0u;
        if (aligned16 && i0 + 8 <= n) {
          const v4i v0 = arr4[i0 >> 2], v1 = arr4[(i0 >> 2) + 1];
          em = (((u32_to_ordered((uint32_t)v0[0])&0xFFFF0000u)==thresh)?1u:0u)|(((u32_to_ordered((uint32_t)v0[1])&0xFFFF0000u)==thresh)?2u:0u)
             | (((u32_to_ordered((uint32_t)v0[2])&0xFFFF0000u)==thresh)?4u:0u)|(((u32_to_ordered((uint32_t)v0[3])&0xFFFF0000u)==thresh)?8u:0u)
             | (((u32_to_ordered((uint32_t)v1[0])&0xFFFF0000u)==thresh)?16u:0u)|(((u32_to_ordered((uint32_t)v1[1])&0xFFFF0000u)==thresh)?32u:0u)
             | (((u32_to_ordered((uint32_t)v1[2])&0xFFFF0000u)==thresh)?64u:0u)|(((u32_to_ordered((uint32_t)v1[3])&0xFFFF0000u)==thresh)?128u:0u);
        } else {
          for (int c = 0; c < 8; ++c) if (i0 + c < n && (float_to_ordered(arr[i0 + c]) & 0xFFFF0000u) == thresh) em |= (1u << c);
        }
        const uint32_t ec = __popc(em), ei = wave_inc_scan64(ec, lane);
        if (lane == 63) st_lds[8 + wave] = ei;
        bar();
        uint32_t ewo = 0u;
        if (wave >= 1) ewo += st_lds[8]; if (wave >= 2) ewo += st_lds[9]; if (wave >= 3) ewo += st_lds[10];
        uint32_t epos = gt_cnt + eq_tot + ewo + (ei - ec);
        while (em) { const int c = __ffs(em) - 1; em &= (em - 1u); if ((int)epos < k) out_idx[epos] = i0 + c; epos++; }
        eq_tot += st_lds[8] + st_lds[9] + st_lds[10] + st_lds[11];
        if (base + 2048 < n) bar();
      }
    }
  }
}

template <bool CAND_MODE, bool MULTI_WG>
__global__ void __launch_bounds__(256, 2)
rad_parallel_topk_v3_kernel(RadParallelTopKV3Params p) {
  const int s    = blockIdx.x;
  const int rt   = blockIdx.y;
  const int S    = p.n_splits;
  const int tid  = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  const bool is_cb = (!CAND_MODE && rt >= p.M);
  const int m = is_cb ? (rt - p.M) : rt;
  if (m >= p.M) return;

  __shared__ uint32_t hist_lds[1024];  // 4 KB
  __shared__ uint32_t st_lds[16];
  __shared__ int32_t  idx_lds[512];    // 2 KB
  __shared__ int32_t  gt_lds[512];     // 2 KB (for S==1 zero-bitonic merge)

  const int64_t req_m = load_i64_or_i32(p.req, m, p.req_i64);
  const int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
  const int rsh = (p.ratio == 2) ? 1 : 0;
  const int n_vis = min((int)((pos_m + 1) >> rsh), p.lmax);
  const int total_cand = CAND_MODE ? (p.cand_n_blocks * p.block_size) : 0;
  const int n_blk = (n_vis + p.block_size - 1) / p.block_size;
  const int arr_n = CAND_MODE ? total_cand : (is_cb ? n_blk : n_vis);
  const int arr_k = is_cb ? p.topk_blocks : p.topk;

  if constexpr (!MULTI_WG) {
    // 100% IN-LDS ZERO-BARRIER FAST PATH (S == 1: 4K ctx AND parallel block_max!)
    if (n_vis <= p.topk || (!CAND_MODE && arr_n <= arr_k)) {
      if (!is_cb) {
        const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
        int32_t* out_row = p.out_page_indices + (int64_t)m * p.out_stride;
        for (int j = tid; j < p.topk; j += 256) out_row[j] = (j < n_vis) ? (req_row[j << rsh] >> rsh) : -1;
      } else {
        int32_t* cb_out = p.cand_blocks_out + (int64_t)m * p.topk_blocks;
        for (int bi = tid; bi < p.topk_blocks; bi += 256) cb_out[bi] = (bi < n_blk) ? bi : -1;
      }
      return;
    }
    const float* arr = is_cb ? (p.block_max + (int64_t)m * p.block_max_stride)
                             : (p.scores    + (int64_t)m * p.score_stride);
    if constexpr (!CAND_MODE) {
      if (is_cb) {
        single_wg_bf16_topk(arr, n_blk, p.topk_blocks, p.cand_blocks_out + (int64_t)m * p.topk_blocks, hist_lds, st_lds, false, nullptr);
      } else {
        single_wg_bf16_topk(arr, n_vis, p.topk, idx_lds, hist_lds, st_lds, true, gt_lds);
        const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
        int32_t* out_row = p.out_page_indices + (int64_t)m * p.out_stride;
        for (int j = tid; j < p.topk; j += 256) {
          const int32_t pos_j = idx_lds[j];
          out_row[j] = (pos_j < n_vis) ? (req_row[pos_j << rsh] >> rsh) : -1;
        }
      }
    } else {
      single_wg_bf16_topk(arr, total_cand, p.topk, idx_lds, hist_lds, st_lds, false, nullptr);
      const int32_t* cb_in = p.cand_blocks_in + (int64_t)m * p.cand_n_blocks;
      const int bs_sh = __ffs(p.block_size) - 1, bs_mask = p.block_size - 1;
      for (int j = tid; j < 512; j += 256) {
        if (j < p.topk) {
          const int ci = idx_lds[j], blk = cb_in[ci >> bs_sh];
          const int lp = (blk >= 0) ? ((blk << bs_sh) + (ci & bs_mask)) : -1;
          idx_lds[j] = (blk >= 0 && lp >= 0 && lp < n_vis) ? lp : 0x7FFFFFFF;
        } else idx_lds[j] = 0x7FFFFFFF;
      }
      bar();
      bitonic_sort_512_asc(idx_lds);
      const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
      int32_t* out_row = p.out_page_indices + (int64_t)m * p.out_stride;
      for (int j = tid; j < p.topk; j += 256) {
        const int32_t pos_j = idx_lds[j];
        out_row[j] = (pos_j >= 0 && pos_j < n_vis) ? (req_row[pos_j << rsh] >> rsh) : -1;
      }
    }
    return;
  }

  // ---- MULTI-WG PARALLEL PATH (16K & 64K: 2 single-line waits + direct atomic 256-bin hist!) ----
  __shared__ unsigned s_ep;
  __shared__ uint32_t s_flag;
  if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  bar();
  const unsigned ep  = s_ep;
  const unsigned tag = ep + 1u;
  const int par      = (int)(ep & 1u);

  uint32_t* const bk  = p.rt_bank + ((size_t)rt * 2 + (size_t)par) * RT_BK_STRIDE;
  uint32_t* const h0  = p.hist_sum + (((size_t)rt * 2 + (size_t)par) * 2 + 0) * 256;
  uint32_t* const h1  = p.hist_sum + (((size_t)rt * 2 + (size_t)par) * 2 + 1) * 256;
  const auto r_bk = rsrc(bk);

  auto bump_epoch_at_exit = [&]() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      const uint32_t tot_wgs = (uint32_t)(gridDim.x * gridDim.y);
      if (atomic_add_l2(p.ctl + 1, 1u) + 1u == tot_wgs) {
        BST1(0, rsrc(p.ctl + 1), 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        BST1((int)tag, rsrc(p.ctl), 0, A_SC1);
      }
    }
  };

  // For `is_cb` (block_max has ONLY N <= 8192 blocks!): run 100% IN-LDS on WG s == 0, other S-1 WGs exit immediately!
  if (is_cb || n_vis <= p.topk || (!CAND_MODE && arr_n <= arr_k)) {
    if (s == 0) {
      if (n_vis <= p.topk || (!CAND_MODE && arr_n <= arr_k)) {
        if (!is_cb) {
          const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
          int32_t* out_row = p.out_page_indices + (int64_t)m * p.out_stride;
          for (int j = tid; j < p.topk; j += 256) out_row[j] = (j < n_vis) ? (req_row[j << rsh] >> rsh) : -1;
        } else {
          int32_t* cb_out = p.cand_blocks_out + (int64_t)m * p.topk_blocks;
          for (int bi = tid; bi < p.topk_blocks; bi += 256) cb_out[bi] = (bi < n_blk) ? bi : -1;
        }
      } else {
        // is_cb with n_blk > topk_blocks (e.g. 8192 -> 2048): 1-WG fast LDS path (runs in parallel with score Top-K!)
        single_wg_bf16_topk(p.block_max + (int64_t)m * p.block_max_stride, n_blk, p.topk_blocks,
                            p.cand_blocks_out + (int64_t)m * p.topk_blocks, hist_lds, st_lds, false, nullptr);
      }
    }
    bump_epoch_at_exit();
    return;
  }

  const float* const arr = p.scores + (int64_t)m * p.score_stride;
  const int chunk4 = ((arr_n + 3) / 4 + S - 1) / S;
  const int lo = min(arr_n, s * chunk4 * 4);
  const int hi = min(arr_n, (s + 1) * chunk4 * 4);
  const int slice_len = hi - lo;
  uint32_t* const my_hist = hist_lds + wave * 256;

  auto select_bucket = [&](uint32_t cnt, uint32_t shift, uint32_t cur_prefix, uint32_t rem, int out_off) {
    const uint32_t rev_b = 255u - (uint32_t)tid;
    const uint32_t w_inc = wave_inc_scan64(cnt, lane);
    if (lane == 63) st_lds[12 + wave] = w_inc;
    bar();
    uint32_t w_off = 0u;
    if (wave >= 1) w_off += st_lds[12];
    if (wave >= 2) w_off += st_lds[13];
    if (wave >= 3) w_off += st_lds[14];
    const uint32_t tot_inc = w_off + w_inc, tot_exc = tot_inc - cnt;
    if (tot_exc < rem && tot_inc >= rem) {
      BST1((int)(cur_prefix | (rev_b << shift)), r_bk, (uint32_t)(out_off * 4), A_SC1);
      BST1((int)(rem - tot_exc), r_bk, (uint32_t)((out_off + 1) * 4), A_SC1);
    }
  };

  const bool aligned16 = ((((uintptr_t)(arr + lo)) & 15u) == 0u);
  const int n4 = aligned16 ? (slice_len >> 2) : 0;
  const v4i* arr4 = reinterpret_cast<const v4i*>(arr + lo);
  const int tail_base = lo + (n4 << 2);

  // ---- PASS 0: Direct L2 atomicAdd into 256-bin `h0` -> LAST WG reads 1 bin/thread! ----
  {
#pragma unroll
    for (int w = 0; w < 4; ++w) hist_lds[w * 256 + tid] = 0u;
    bar();
    int i4 = tid;
    for (; i4 + 256 < n4; i4 += 512) {
      const v4i v0 = arr4[i4], v1 = arr4[i4 + 256];
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[0]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[1]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[2]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[3]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v1[0]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v1[1]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v1[2]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v1[3]) >> 24], 1u);
    }
    if (i4 < n4) {
      const v4i v0 = arr4[i4];
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[0]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[1]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[2]) >> 24], 1u);
      atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[3]) >> 24], 1u);
    }
    for (int i = tail_base + tid; i < hi; i += 256) atomicAdd(&my_hist[float_to_ordered(arr[i]) >> 24], 1u);
    bar();
    const uint32_t bin_cnt = hist_lds[tid] + hist_lds[256 + tid] + hist_lds[512 + tid] + hist_lds[768 + tid];
    if (bin_cnt > 0u) atomic_add_l2(h0 + tid, bin_cnt);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) s_flag = (atomic_add_l2(bk + 0, 1u) + 1u == (unsigned)S) ? 1u : 0u;
    bar();
    if (s_flag) {
      inv_l1();
      const uint32_t rev_b = 255u - (uint32_t)tid;
      const auto r_h0 = rsrc(h0);
      const uint32_t sum_b = (unsigned)BLD1(r_h0, rev_b * 4, A_SC1);
      BST1(0, r_h0, rev_b * 4, A_SC1);
      if (tid == 0) BST1(0, r_bk, 0 * 4, A_SC1);
      select_bucket(sum_b, 24u, 0u, (uint32_t)arr_k, 2);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) BST1((int)tag, r_bk, 1 * 4, A_SC1);
    } else {
      if (tid == 0) {
        unsigned rv = (unsigned)BLD1(r_bk, 1 * 4, A_SC1);
        for (int sp = 0; rv != tag; sp++) { if (sp >= 256) __builtin_amdgcn_s_sleep(1); asm volatile("":::"memory"); rv = (unsigned)BLD1(r_bk, 1 * 4, A_SC1); }
      }
      bar();
      inv_l1();
    }
  }

  // ---- PASS 1: Direct L2 atomicAdd into 256-bin `h1` -> LAST WG reads 1 bin/thread! ----
  const uint32_t prefix0 = (unsigned)BLD1(r_bk, 2 * 4, A_SC1);
  const uint32_t rem0    = (unsigned)BLD1(r_bk, 3 * 4, A_SC1);
  {
#pragma unroll
    for (int w = 0; w < 4; ++w) hist_lds[w * 256 + tid] = 0u;
    bar();
    int j4 = tid;
    for (; j4 + 256 < n4; j4 += 512) {
      const v4i v0 = arr4[j4], v1 = arr4[j4 + 256];
      const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]), k1 = u32_to_ordered((uint32_t)v0[1]);
      const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]), k3 = u32_to_ordered((uint32_t)v0[3]);
      const uint32_t k4 = u32_to_ordered((uint32_t)v1[0]), k5 = u32_to_ordered((uint32_t)v1[1]);
      const uint32_t k6 = u32_to_ordered((uint32_t)v1[2]), k7 = u32_to_ordered((uint32_t)v1[3]);
      if ((k0 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k0 >> 16) & 0xFFu], 1u);
      if ((k1 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k1 >> 16) & 0xFFu], 1u);
      if ((k2 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k2 >> 16) & 0xFFu], 1u);
      if ((k3 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k3 >> 16) & 0xFFu], 1u);
      if ((k4 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k4 >> 16) & 0xFFu], 1u);
      if ((k5 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k5 >> 16) & 0xFFu], 1u);
      if ((k6 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k6 >> 16) & 0xFFu], 1u);
      if ((k7 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k7 >> 16) & 0xFFu], 1u);
    }
    if (j4 < n4) {
      const v4i v0 = arr4[j4];
      const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]), k1 = u32_to_ordered((uint32_t)v0[1]);
      const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]), k3 = u32_to_ordered((uint32_t)v0[3]);
      if ((k0 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k0 >> 16) & 0xFFu], 1u);
      if ((k1 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k1 >> 16) & 0xFFu], 1u);
      if ((k2 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k2 >> 16) & 0xFFu], 1u);
      if ((k3 & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(k3 >> 16) & 0xFFu], 1u);
    }
    for (int i = tail_base + tid; i < hi; i += 256) {
      const uint32_t kk = float_to_ordered(arr[i]);
      if ((kk & 0xFF000000u) == prefix0) atomicAdd(&my_hist[(kk >> 16) & 0xFFu], 1u);
    }
    bar();
    const uint32_t bin_cnt = hist_lds[tid] + hist_lds[256 + tid] + hist_lds[512 + tid] + hist_lds[768 + tid];
    if (bin_cnt > 0u) atomic_add_l2(h1 + tid, bin_cnt);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) s_flag = (atomic_add_l2(bk + 4, 1u) + 1u == (unsigned)S) ? 1u : 0u;
    bar();
    if (s_flag) {
      inv_l1();
      const uint32_t rev_b = 255u - (uint32_t)tid;
      const auto r_h1 = rsrc(h1);
      const uint32_t sum_b = (unsigned)BLD1(r_h1, rev_b * 4, A_SC1);
      BST1(0, r_h1, rev_b * 4, A_SC1);
      if (tid == 0) BST1(0, r_bk, 4 * 4, A_SC1);
      select_bucket(sum_b, 16u, prefix0, rem0, 6);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) BST1((int)tag, r_bk, 5 * 4, A_SC1);
    } else {
      if (tid == 0) {
        unsigned rv = (unsigned)BLD1(r_bk, 5 * 4, A_SC1);
        for (int sp = 0; rv != tag; sp++) { if (sp >= 256) __builtin_amdgcn_s_sleep(1); asm volatile("":::"memory"); rv = (unsigned)BLD1(r_bk, 5 * 4, A_SC1); }
      }
      bar();
      inv_l1();
    }
  }

  const uint32_t thresh = (unsigned)BLD1(r_bk, 6 * 4, A_SC1) & 0xFFFF0000u;

  const auto r_gt = rsrc(p.gt_buf + (size_t)rt * 2048);
  const auto r_eq = rsrc(p.eq_buf + (size_t)rt * 2048);

  for (int base = lo; base < hi; base += 2048) {
    const int i0 = base + tid * 8;
    uint32_t gm = 0u, em = 0u;
    if (aligned16 && i0 + 8 <= hi) {
      const v4i v0 = *reinterpret_cast<const v4i*>(arr + i0);
      const v4i v1 = *reinterpret_cast<const v4i*>(arr + i0 + 4);
      const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]) & 0xFFFF0000u;
      const uint32_t k1 = u32_to_ordered((uint32_t)v0[1]) & 0xFFFF0000u;
      const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]) & 0xFFFF0000u;
      const uint32_t k3 = u32_to_ordered((uint32_t)v0[3]) & 0xFFFF0000u;
      const uint32_t k4 = u32_to_ordered((uint32_t)v1[0]) & 0xFFFF0000u;
      const uint32_t k5 = u32_to_ordered((uint32_t)v1[1]) & 0xFFFF0000u;
      const uint32_t k6 = u32_to_ordered((uint32_t)v1[2]) & 0xFFFF0000u;
      const uint32_t k7 = u32_to_ordered((uint32_t)v1[3]) & 0xFFFF0000u;
      gm = ((k0>thresh)?1u:0u)|((k1>thresh)?2u:0u)|((k2>thresh)?4u:0u)|((k3>thresh)?8u:0u)
         | ((k4>thresh)?16u:0u)|((k5>thresh)?32u:0u)|((k6>thresh)?64u:0u)|((k7>thresh)?128u:0u);
      em = ((k0==thresh)?1u:0u)|((k1==thresh)?2u:0u)|((k2==thresh)?4u:0u)|((k3==thresh)?8u:0u)
         | ((k4==thresh)?16u:0u)|((k5==thresh)?32u:0u)|((k6==thresh)?64u:0u)|((k7==thresh)?128u:0u);
    } else {
      for (int c = 0; c < 8; ++c) if (i0 + c < hi) {
        const uint32_t kk = float_to_ordered(arr[i0 + c]) & 0xFFFF0000u;
        if (kk > thresh) gm |= (1u << c); else if (kk == thresh) em |= (1u << c);
      }
    }
    const uint32_t gc = __popc(gm), ec = __popc(em);
    const uint32_t gi = wave_inc_scan64(gc, lane), ei = wave_inc_scan64(ec, lane);
    if (lane == 63) { st_lds[4 + wave] = gi; st_lds[8 + wave] = ei; }
    bar();
    if (tid == 0) {
      const uint32_t wg_g = st_lds[4] + st_lds[5] + st_lds[6] + st_lds[7];
      const uint32_t wg_e = st_lds[8] + st_lds[9] + st_lds[10] + st_lds[11];
      st_lds[0] = (wg_g > 0u) ? atomic_add_l2(bk + 8, wg_g) : 0u;
      st_lds[1] = (wg_e > 0u) ? atomic_add_l2(bk + 9, wg_e) : 0u;
    }
    bar();
    uint32_t gwo = 0u, ewo = 0u;
    if (wave >= 1) { gwo += st_lds[4]; ewo += st_lds[8]; }
    if (wave >= 2) { gwo += st_lds[5]; ewo += st_lds[9]; }
    if (wave >= 3) { gwo += st_lds[6]; ewo += st_lds[10]; }
    uint32_t gpos = st_lds[0] + gwo + (gi - gc), epos = st_lds[1] + ewo + (ei - ec);
    while (gm) { const int c = __ffs(gm) - 1; gm &= (gm - 1u); if ((int)gpos < arr_k) BST1(i0 + c, r_gt, (uint32_t)(gpos * 4), A_SC1); gpos++; }
    while (em) { const int c = __ffs(em) - 1; em &= (em - 1u); if ((int)epos < arr_k) BST1(i0 + c, r_eq, (uint32_t)(epos * 4), A_SC1); epos++; }
    if (base + 2048 < hi) bar();
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) s_flag = (atomic_add_l2(bk + 10, 1u) + 1u == (unsigned)S) ? 1u : 0u;
  bar();

  if (s_flag) {
    inv_l1();
    const int gt_cnt = min((int)(unsigned)BLD1(r_bk, 8 * 4, A_SC1), arr_k);
    if (tid == 0) {
      BST1(0, r_bk, 8 * 4, A_SC1);
      BST1(0, r_bk, 9 * 4, A_SC1);
      BST1(0, r_bk, 10 * 4, A_SC1);
    }
    if constexpr (!CAND_MODE) {
      for (int j = tid; j < 512; j += 256) {
        if (j < gt_cnt)     idx_lds[j] = BLD1(r_gt, (uint32_t)(j * 4), A_SC1);
        else if (j < arr_k) idx_lds[j] = BLD1(r_eq, (uint32_t)((j - gt_cnt) * 4), A_SC1);
        else                idx_lds[j] = 0x7FFFFFFF;
      }
      bar();
      bitonic_sort_512_asc(idx_lds);
      const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
      int32_t* out_row = p.out_page_indices + (int64_t)m * p.out_stride;
      for (int j = tid; j < p.topk; j += 256) {
        const int32_t pos_j = idx_lds[j];
        out_row[j] = (pos_j < n_vis) ? (req_row[pos_j << rsh] >> rsh) : -1;
      }
    } else {
      const int32_t* cb_in = p.cand_blocks_in + (int64_t)m * p.cand_n_blocks;
      const int bs_sh = __ffs(p.block_size) - 1, bs_mask = p.block_size - 1;
      for (int j = tid; j < 512; j += 256) {
        if (j < arr_k) {
          const int ci = (j < gt_cnt) ? BLD1(r_gt, (uint32_t)(j * 4), A_SC1)
                                      : BLD1(r_eq, (uint32_t)((j - gt_cnt) * 4), A_SC1);
          const int blk = cb_in[ci >> bs_sh];
          const int lp  = (blk >= 0) ? ((blk << bs_sh) + (ci & bs_mask)) : -1;
          idx_lds[j] = (blk >= 0 && lp >= 0 && lp < n_vis) ? lp : 0x7FFFFFFF;
        } else idx_lds[j] = 0x7FFFFFFF;
      }
      bar();
      bitonic_sort_512_asc(idx_lds);
      const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
      int32_t* out_row = p.out_page_indices + (int64_t)m * p.out_stride;
      for (int j = tid; j < p.topk; j += 256) {
        const int32_t pos_j = idx_lds[j];
        out_row[j] = (pos_j >= 0 && pos_j < n_vis) ? (req_row[pos_j << rsh] >> rsh) : -1;
      }
    }
  }
  bump_epoch_at_exit();
}

// ============================================================================
// KERNEL 4: 1-LAUNCH FUSED SHORT/MEDIUM-CONTEXT INDEXER (lmax <= 4096, M <= 16, !cand, !do_cb)
//   Grid = dim3(144), Block = dim3(320) (__launch_bounds__(320, 2)):
//   - Step 0: Dynamic all_trivial early exit -> WGs 0..M-1 write identity indices, ZERO extra launches!
//   - Step 1: WGs 0..127 run wq_b+RoPE+FP4 (q_out A_SC1), WGs 128..143 run weights_proj (w_out A_SC1)
//             + lock-free 144-flag sync (rt_bank[par] -> zero global atomics in P1->P2!).
//   - Step 2: All 144 WGs run shared-K FP4 index logits (MAX_G=3 for M<=6, else adaptive group)
//             with same_req guard -> out_scores A_SC1 -> atomic tile done counter!
//   - Step 3: WGs 0..M-1 wait for row tiles -> 100%-LDS single_wg_bf16_topk -> out_page_indices!
//   - Race-free ctl[0] advance ONLY on last-arriving WG (ctl[16] atomic == 144 -> reset ctl[16], bump ctl[0])!
// ============================================================================
struct RadIdx1LaunchParams {
  const uint16_t* q_lora;
  const uint8_t* wqb_w_pack;
  const float* wqb_s_pack;
  const uint16_t* x;
  const uint16_t* weights_proj_w;
  const float* freqs_real;
  const void* req;
  const void* pos;
  const int32_t* req_to_token;
  const uint8_t* index_k_cache;
  uint16_t* q_out;
  uint16_t* w_out;
  float* w_partial;
  float* out_scores;
  int32_t* out_page_indices;
  uint32_t* pflags;   // [2 * 512] uint32 double-buffered flags/counters (dedicated to 1-launch!)
  uint32_t* ctl;      // [64]: ctl[0]=epoch (init 1), ctl[16]=exit_cnt (init 0), ctl[63]=trip
  int64_t idx_page_stride;
  int M;
  int max_pos;
  int lmax;
  int ratio;
  int req_stride;
  int idx_page_size;
  int score_stride;
  int out_stride;
  int topk;
  int req_i64;
  int pos_i64;
  float head_weight_scale;
};

constexpr int R1L_GRID_WGS  = 144;
constexpr int R1L_BANK_STR  = 512;
constexpr int R1L_W_DONE    = 0;    // [2]   Split-K=8 weights_proj done counters (reset in obank)
constexpr int R1L_P1_FLAGS  = 16;   // [144] per-WG Phase 1 done flags (== tag)
constexpr int R1L_P2_DONE   = 192;  // [16]  per-row Phase 2 tile-group done counters (reset in obank)
constexpr int R1L_OB_RDY    = 256;  // [1]   obank zeroed flag (== tag)

template <int NMT>
__global__ void __launch_bounds__(320, 2)
rad_idx_1launch_kernel(RadIdx1LaunchParams p) {
  const int b    = blockIdx.x;   // 0..143
  const int tid  = threadIdx.x;  // 0..319
  const int wave = tid >> 6;     // 0..4
  const int lane = tid & 63;
  const int kg   = lane >> 4;
  const int c    = lane & 15;
  const int l16  = lane & 15;
  const int g4   = lane >> 4;

  union Smem {
    struct {
      float red[5][16][32];
      uint32_t flag;
      unsigned ep;
    } p1;
    struct {
      uint16_t k_lds[64][136];   // 17408 B
      uint16_t q_lds[32][136];   // 8704 B
      float w_lds[32];           // 128 B
      float red_lds[4][4][16];   // 1024 B
    } p2;
    struct {
      uint32_t hist_lds[1024];   // 4096 B
      uint32_t st_lds[16];       // 64 B
      int32_t  idx_lds[512];     // 2048 B
      int32_t  gt_lds[512];      // 2048 B
    } p3;
  };
  __shared__ Smem sm;

  // Step 0: Dynamic all_trivial early exit (1 wave64 pass, ZERO ctl writes, ZERO extra launches!)
  if (wave == 0) {
    bool nf = false;
    if (p.lmax > p.topk && lane < p.M) {
      const int64_t pm = load_i64_or_i32(p.pos, lane, p.pos_i64);
      const int rsh0 = (p.ratio == 2) ? 1 : 0;
      const int nv = min((int)((pm + 1) >> rsh0), p.lmax);
      nf = (nv > p.topk);
    }
    const uint64_t bm = __ballot(nf);
    if (lane == 0) {
      sm.p1.flag = (bm != 0ull) ? 1u : 0u;
      sm.p1.ep   = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
    }
  }
  bar();
  if (sm.p1.flag == 0u) {
    if (b < p.M) {
      const int64_t req_m = load_i64_or_i32(p.req, b, p.req_i64);
      const int64_t pos_m = load_i64_or_i32(p.pos, b, p.pos_i64);
      const int rsh0 = (p.ratio == 2) ? 1 : 0;
      const int n_vis = min((int)((pos_m + 1) >> rsh0), p.lmax);
      const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
      int32_t* out_row = p.out_page_indices + (int64_t)b * p.out_stride;
      for (int j = tid; j < p.topk; j += 320) out_row[j] = (j < n_vis) ? (req_row[j << rsh0] >> rsh0) : -1;
    }
    return;
  }

  const unsigned ep  = sm.p1.ep;
  const unsigned tag = ep + 1u;
  const int par      = (int)(ep & 1u);
  uint32_t* const bank  = p.pflags + (size_t)par * R1L_BANK_STR;
  uint32_t* const obank = p.pflags + (size_t)(par ^ 1) * R1L_BANK_STR;
  const auto r_bank = rsrc(bank);

  // WG 0 clears opposite bank's atomic counters at t=0
  if (b == 0) {
    const auto r_ob = rsrc(obank);
    if (tid < 2)  BST1(0, r_ob, (uint32_t)((R1L_W_DONE + tid) * 4), A_SC1);
    if (tid < 16) BST1(0, r_ob, (uint32_t)((R1L_P2_DONE + tid) * 4), A_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) BST1((int)tag, r_bank, R1L_OB_RDY * 4, A_SC1);
    bar();
  }

  // ---- STEP 1: WGs 0..127 wq_b+RoPE+FP4 (q_out A_SC1), WGs 128..143 weights_proj (w_out A_SC1) ----
  if (b < 128) {
    const int n32 = b, n16_0 = n32 * 2, h = n32 >> 2, blk32 = n32 & 3;
    constexpr int NCH_K = Q_LORA_DIM / 128;
    const auto r_w0 = rsrc(p.wqb_w_pack + (size_t)(n16_0 + 0) * NCH_K * 2048);
    const auto r_w1 = rsrc(p.wqb_w_pack + (size_t)(n16_0 + 1) * NCH_K * 2048);
    const auto r_s  = rsrc(p.wqb_s_pack + (size_t)n32 * (NCH_K * 4));
    const auto r_x  = rsrc(p.q_lora);
    const int woff0 = wave * 2048 + lane * 16, woff1 = (wave + 5) * 2048 + lane * 16;

    v4f ws0 = __builtin_bit_cast(v4f, BLD(r_s, wave * 16, 0));
    v4i wa0 = BLD(r_w0, woff0 + 0, A_W), wa1 = BLD(r_w0, woff0 + 1024, A_W);
    v4i wb0 = BLD(r_w1, woff0 + 0, A_W), wb1 = BLD(r_w1, woff0 + 1024, A_W);
    v4f ws1 = __builtin_bit_cast(v4f, BLD(r_s, (wave + 5) * 16, 0));
    v4i nwa0 = BLD(r_w0, woff1 + 0, A_W), nwa1 = BLD(r_w0, woff1 + 1024, A_W);
    v4i nwb0 = BLD(r_w1, woff1 + 0, A_W), nwb1 = BLD(r_w1, woff1 + 1024, A_W);

    v4f acc0[NMT], acc1[NMT];
    int x_row_off[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int row_c = t * 16 + c;
      x_row_off[t] = ((row_c < p.M) ? row_c : 0) * Q_LORA_DIM;
      acc0[t] = (v4f){0,0,0,0}; acc1[t] = (v4f){0,0,0,0};
    }
    auto run_k128 = [&](int kb, v4f ws, v4i a_0, v4i a_1, v4i b_0, v4i b_1) {
      const int k_base = kb * 128 + kg * 8;
      v4i x0[NMT], x1[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int xb = (x_row_off[t] + k_base) * 2;
        x0[t] = BLD(r_x, xb + 0, 0); x1[t] = BLD(r_x, xb + 64, 0);
      }
      {
        const v4s u0 = unpack_fp8x4_bf16(a_0.x), u1 = unpack_fp8x4_bf16(a_0.y);
        const v4s u2 = unpack_fp8x4_bf16(a_0.z), u3 = unpack_fp8x4_bf16(a_0.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p0 = mfma_bf16(s01(x0[t]), u0, (v4f){0,0,0,0}); p0 = mfma_bf16(s23(x0[t]), u1, p0);
          v4f p1 = mfma_bf16(s01(x1[t]), u2, (v4f){0,0,0,0}); p1 = mfma_bf16(s23(x1[t]), u3, p1);
          acc0[t] += p0 * ws[0] + p1 * ws[1];
        }
      }
      {
        const v4s u0 = unpack_fp8x4_bf16(b_0.x), u1 = unpack_fp8x4_bf16(b_0.y);
        const v4s u2 = unpack_fp8x4_bf16(b_0.z), u3 = unpack_fp8x4_bf16(b_0.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p0 = mfma_bf16(s01(x0[t]), u0, (v4f){0,0,0,0}); p0 = mfma_bf16(s23(x0[t]), u1, p0);
          v4f p1 = mfma_bf16(s01(x1[t]), u2, (v4f){0,0,0,0}); p1 = mfma_bf16(s23(x1[t]), u3, p1);
          acc1[t] += p0 * ws[0] + p1 * ws[1];
        }
      }
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int xb = (x_row_off[t] + k_base) * 2;
        x0[t] = BLD(r_x, xb + 128, 0); x1[t] = BLD(r_x, xb + 192, 0);
      }
      {
        const v4s u4 = unpack_fp8x4_bf16(a_1.x), u5 = unpack_fp8x4_bf16(a_1.y);
        const v4s u6 = unpack_fp8x4_bf16(a_1.z), u7 = unpack_fp8x4_bf16(a_1.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p2 = mfma_bf16(s01(x0[t]), u4, (v4f){0,0,0,0}); p2 = mfma_bf16(s23(x0[t]), u5, p2);
          v4f p3 = mfma_bf16(s01(x1[t]), u6, (v4f){0,0,0,0}); p3 = mfma_bf16(s23(x1[t]), u7, p3);
          acc0[t] += p2 * ws[2] + p3 * ws[3];
        }
      }
      {
        const v4s u4 = unpack_fp8x4_bf16(b_1.x), u5 = unpack_fp8x4_bf16(b_1.y);
        const v4s u6 = unpack_fp8x4_bf16(b_1.z), u7 = unpack_fp8x4_bf16(b_1.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p2 = mfma_bf16(s01(x0[t]), u4, (v4f){0,0,0,0}); p2 = mfma_bf16(s23(x0[t]), u5, p2);
          v4f p3 = mfma_bf16(s01(x1[t]), u6, (v4f){0,0,0,0}); p3 = mfma_bf16(s23(x1[t]), u7, p3);
          acc1[t] += p2 * ws[2] + p3 * ws[3];
        }
      }
    };
    run_k128(wave, ws0, wa0, wa1, wb0, wb1);
    run_k128(wave + 5, ws1, nwa0, nwa1, nwb0, nwb1);

    const auto r_qout = rsrc(p.q_out);
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        sm.p1.red[wave][kg * 4 + r][0  + c] = acc0[t][r];
        sm.p1.red[wave][kg * 4 + r][16 + c] = acc1[t][r];
      }
      bar();
      for (int row_base = 0; row_base < 16; row_base += 10) {
        const int row = row_base + (tid >> 5), d32 = tid & 31, m = t * 16 + row;
        if (row < 16 && m < p.M) {
          float v = f2bf2f(sm.p1.red[0][row][d32] + sm.p1.red[1][row][d32] + sm.p1.red[2][row][d32]
                         + sm.p1.red[3][row][d32] + sm.p1.red[4][row][d32]);
          const float v_partner = __shfl_xor(v, 1, 64);
          if (blk32 >= 2) {
            int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
            if (pos_m < 0 || pos_m >= p.max_pos) pos_m = 0;
            const float* fr_row = p.freqs_real + pos_m * IDX_ROPE_DIM;
            const int d_rope = (blk32 - 2) * 32 + d32, pair = d_rope >> 1;
            const bool is_im = (d_rope & 1) != 0;
            const float re = is_im ? v_partner : v, im = is_im ? v : v_partner;
            const float fr = fr_row[2 * pair], fi = fr_row[2 * pair + 1];
            v = f2bf2f(is_im ? fmaf(re, fi, im * fr) : fmaf(re, fr, -(im * fi)));
          }
          const float amax = subwarp_reduce_max32(fabsf(v));
          const int32_t exp = ceil_ue8m0_exp_raw(fmaxf(amax, FP4_AMAX_FLOOR) * (1.0f / 6.0f));
          const float scale = __uint_as_float((uint32_t)exp << 23), inv_s = inv_scale_ue8m0(exp);
          const uint16_t bf_deq = f2bf(round_fp4_e2m1(v * inv_s) * scale);
          const uint32_t p_bf = __shfl_xor((uint32_t)bf_deq, 1, 64);
          if ((d32 & 1) == 0) {
            const uint32_t out_off = (uint32_t)((((int64_t)m * IDX_HEADS + h) * IDX_DIM + blk32 * 32 + d32) * 2);
            BST1((int)((uint32_t)bf_deq | (p_bf << 16)), r_qout, out_off, A_SC1);
          }
        }
      }
      if (t + 1 < NMT) bar();
    }
  } else {
    const int wid = b - 128, n16 = wid >> 3, sk = wid & 7;
    constexpr int KBLOCKS = HIDDEN_DIM / 64, SK = 8, SK_BLK = KBLOCKS / SK;
    const int sk_base = sk * SK_BLK;
    const auto rx = rsrc(p.x);
    const auto rw = rsrc(p.weights_proj_w + ((size_t)n16 * KBLOCKS + (size_t)sk_base) * 1024);
    int x_base[NMT]; v4f acc[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int rc = (t * 16 + c < p.M) ? (t * 16 + c) : 0;
      x_base[t] = (rc * HIDDEN_DIM + sk_base * 64 + kg * 8) * 2;
      acc[t] = (v4f){0,0,0,0};
    }
    v4i w0 = BLD(rw, wave * 2048 + lane * 16, A_W), w1 = BLD(rw, wave * 2048 + 1024 + lane * 16, A_W);
    v4i nw0 = BLD(rw, (wave + 5) * 2048 + lane * 16, A_W), nw1 = BLD(rw, (wave + 5) * 2048 + 1024 + lane * 16, A_W);
    auto do_blk = [&](int blk, v4i ww0, v4i ww1) {
      const v4s bw0 = s01(ww0), bw1 = s23(ww0), bw2 = s01(ww1), bw3 = s23(ww1);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const v4i a0 = BLD(rx, x_base[t] + blk * 128, 0), a1 = BLD(rx, x_base[t] + blk * 128 + 64, 0);
        acc[t] = mfma_bf16(s01(a0), bw0, acc[t]); acc[t] = mfma_bf16(s23(a0), bw1, acc[t]);
        acc[t] = mfma_bf16(s01(a1), bw2, acc[t]); acc[t] = mfma_bf16(s23(a1), bw3, acc[t]);
      }
    };
    do_blk(wave, w0, w1); do_blk(wave + 5, nw0, nw1);
    const auto rp = rsrc(p.w_partial);
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) sm.p1.red[wave][kg * 4 + r][c] = acc[t][r];
      bar();
      if (tid < 64) {
        const int mr = tid >> 2, q = tid & 3, row = t * 16 + mr, h = n16 * 16 + q * 4;
        if (row < p.M) {
          v4f ov;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            ov[i] = sm.p1.red[0][mr][q*4+i] + sm.p1.red[1][mr][q*4+i] + sm.p1.red[2][mr][q*4+i]
                  + sm.p1.red[3][mr][q*4+i] + sm.p1.red[4][mr][q*4+i];
          }
          BST4(__builtin_bit_cast(v4i, ov), rp, (uint32_t)((((int)sk * p.M + row) * IDX_HEADS + h) * 4), A_SC1);
        }
      }
      if (t + 1 < NMT) bar();
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      const uint32_t prev = atomic_add_l2(bank + R1L_W_DONE + n16, 1u);
      sm.p1.flag = (prev == (uint32_t)(SK - 1)) ? 1u : 0u;
    }
    bar();
    if (sm.p1.flag && tid < 64) {
      const int mr = tid >> 2, q = tid & 3, h = n16 * 16 + q * 4;
      const auto r_wout = rsrc(p.w_out);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int row = t * 16 + mr;
        if (row < p.M) {
          v4f sum = {0,0,0,0};
#pragma unroll
          for (int s = 0; s < SK; s++) {
            sum += __builtin_bit_cast(v4f, BLD(rp, (uint32_t)((((int)s * p.M + row) * IDX_HEADS + h) * 4), A_SC1));
          }
          const v2i pkt = {
              (int)f2bf2(f2bf2f(sum[0]) * p.head_weight_scale, f2bf2f(sum[1]) * p.head_weight_scale),
              (int)f2bf2(f2bf2f(sum[2]) * p.head_weight_scale, f2bf2f(sum[3]) * p.head_weight_scale),
          };
          BST2(pkt, r_wout, (uint32_t)(((int64_t)row * IDX_HEADS + h) * 2), A_SC1);
        }
      }
    }
  }

  // Publish Phase 1 done (lock-free 144-flag array in current bank!)
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) BST1((int)tag, r_bank, (uint32_t)((R1L_P1_FLAGS + b) * 4), A_SC1);

  // Wait for ALL 144 Phase 1 WGs (3 waves poll 144 flags in parallel!)
  if (tid < R1L_GRID_WGS) {
    const uint32_t poff = (uint32_t)((R1L_P1_FLAGS + tid) * 4);
    bool done = ((unsigned)BLD1(r_bank, poff, A_SC1) == tag);
    for (int spin = 0; __ballot(!done) != 0ull; spin++) {
      if (spin > (1 << 22)) { if (lane == 0) BST1(__LINE__, rsrc(p.ctl), 63 * 4, A_SC1); break; }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      if (!done) done = ((unsigned)BLD1(r_bank, poff, A_SC1) == tag);
    }
  }
  bar();
  inv_l1();

  // ---- STEP 2: FP4 Index Logits (lmax <= 4096 -> n_tiles <= 64, waves 0..3 compute!) ----
  const int rsh = (p.ratio == 2) ? 1 : 0;
  const int ps_sh = __ffs(p.idx_page_size) - 1;
  const int64_t ps_mask = (int64_t)(p.idx_page_size - 1);
  const int n_tiles = (p.lmax + 63) / 64;
  // Adaptive query group size: MAX_G=3 for M<=6 (<=128 WGs <= 144!), MAX_G=2 for M=7..12, MAX_G=4 for M=13..16
  const int g_size = (p.M <= 1) ? 1 : ((p.M <= 6) ? 3 : ((p.M <= 12) ? 2 : 4));
  const int n_groups = (p.M + g_size - 1) / g_size;
  const int total_jobs = n_tiles * n_groups;
  const auto r_sc = rsrc(p.out_scores);
  const int k_col = wave * 16 + l16;

  for (int job = b; job < total_jobs; job += R1L_GRID_WGS) {
    const int grp = job / n_tiles;
    const int tile_idx = job - grp * n_tiles;
    const int m0 = grp * g_size;
    const int g_cnt = min(g_size, p.M - m0);
    const int tile_start = tile_idx * 64;

    int max_n_vis = 0;
    bool any = false;
    bool same_req = true;
    const int64_t req0 = load_i64_or_i32(p.req, m0, p.req_i64);
    for (int g = 0; g < g_cnt; g++) {
      const int nv = min((int)((load_i64_or_i32(p.pos, m0 + g, p.pos_i64) + 1) >> rsh), p.lmax);
      if (nv > p.topk) { any = true; max_n_vis = max(max_n_vis, nv); }
      if (g > 0 && load_i64_or_i32(p.req, m0 + g, p.req_i64) != req0) same_req = false;
    }

    if (any && tile_start < max_n_vis) {
      auto load_k_256 = [&](int64_t req_id, int nv_lim) {
        if (tid < 256) {
          const int32_t* req_row = p.req_to_token + req_id * p.req_stride;
          const int k_row = tid >> 2;
          const int blk32 = tid & 3;
          const int l_pos = tile_start + k_row;
          uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sm.p2.k_lds[k_row][blk32 * 32]);
          if (l_pos < nv_lim) {
            const int64_t slot = (int64_t)(req_row[l_pos << rsh] >> rsh);
            const int64_t page = slot >> ps_sh;
            const int64_t off  = slot & ps_mask;
            const uint8_t* page_ptr = p.index_k_cache + page * p.idx_page_stride;
            const uint32_t exp = (uint32_t)page_ptr[(int64_t)p.idx_page_size * 64 + off * 4 + blk32];
            const v4i raw_pay = *reinterpret_cast<const v4i*>(page_ptr + off * 64 + blk32 * 16);
            if (exp >= 2u && exp <= 252u) {
              const uint32_t e7 = (exp - 1u) << 7;
#pragma unroll
              for (int w = 0; w < 4; ++w) {
                const uint32_t v = (uint32_t)raw_pay[w];
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                  const uint32_t bv = (v >> (bi * 8)) & 0xFFu;
                  dst_u32[w * 4 + bi] = e2m1_scaled_to_bf16_u16_fast(bv & 0xFu, e7)
                                      | (e2m1_scaled_to_bf16_u16_fast(bv >> 4, e7) << 16);
                }
              }
            } else {
              const float sc = __uint_as_float(exp << 23);
#pragma unroll
              for (int w = 0; w < 4; ++w) {
                const uint32_t v = (uint32_t)raw_pay[w];
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                  const uint32_t bv = (v >> (bi * 8)) & 0xFFu;
                  dst_u32[w * 4 + bi] = (uint32_t)f2bf(e2m1_decode(bv & 0xFu) * sc)
                                      | ((uint32_t)f2bf(e2m1_decode(bv >> 4) * sc) << 16);
                }
              }
            }
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) dst_u32[i] = 0u;
          }
        }
      };

      if (same_req) {
        load_k_256(req0, max_n_vis);
        bar();
      }

      for (int g = 0; g < g_cnt; ++g) {
        const int m = m0 + g;
        const int nv = min((int)((load_i64_or_i32(p.pos, m, p.pos_i64) + 1) >> rsh), p.lmax);
        if (nv <= p.topk || tile_start >= nv) continue;
        if (!same_req) load_k_256(load_i64_or_i32(p.req, m, p.req_i64), nv);
        if (tid < 32) sm.p2.w_lds[tid] = bf2f(p.w_out[(int64_t)m * IDX_HEADS + tid]);
        const uint16_t* q_base = p.q_out + (int64_t)m * IDX_HEADS * IDX_DIM;
        for (int i = tid; i < 32 * 16; i += 320) {
          const int h = i >> 4, d8 = (i & 15) << 3;
          *reinterpret_cast<v4i*>(&sm.p2.q_lds[h][d8]) = *reinterpret_cast<const v4i*>(&q_base[h * IDX_DIM + d8]);
        }
        bar();

        if (tid < 256) {
          float h_sum = 0.0f;
#pragma unroll
          for (int h_blk = 0; h_blk < 2; ++h_blk) {
            const int h_base = h_blk * 16;
            v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int d = 0; d < IDX_DIM; d += 16) {
              v4s a_vec, b_vec;
              const int d_off = d + g4 * 4;
              *reinterpret_cast<uint64_t*>(&a_vec) = *reinterpret_cast<const uint64_t*>(&sm.p2.q_lds[h_base + l16][d_off]);
              *reinterpret_cast<uint64_t*>(&b_vec) = *reinterpret_cast<const uint64_t*>(&sm.p2.k_lds[k_col][d_off]);
              acc = mfma_bf16(a_vec, b_vec, acc);
            }
            const int h0 = h_base + g4 * 4;
            h_sum += (f2bf2f(fmaxf(f2bf2f(acc[0]), 0.0f) * sm.p2.w_lds[h0 + 0])
                    + f2bf2f(fmaxf(f2bf2f(acc[1]), 0.0f) * sm.p2.w_lds[h0 + 1]))
                   + (f2bf2f(fmaxf(f2bf2f(acc[2]), 0.0f) * sm.p2.w_lds[h0 + 2])
                    + f2bf2f(fmaxf(f2bf2f(acc[3]), 0.0f) * sm.p2.w_lds[h0 + 3]));
          }
          sm.p2.red_lds[wave][g4][l16] = h_sum;
        }
        bar();
        if (tid < 256 && g4 == 0) {
          const float total = (sm.p2.red_lds[wave][0][l16] + sm.p2.red_lds[wave][1][l16])
                            + (sm.p2.red_lds[wave][2][l16] + sm.p2.red_lds[wave][3][l16]);
          const int out_pos = tile_start + k_col;
          const float logit = (out_pos < nv) ? f2bf2f(total) : -INFINITY;
          if (out_pos < p.score_stride) {
            BST1(__float_as_int(logit), r_sc, (uint32_t)(((int64_t)m * p.score_stride + out_pos) * 4), A_SC1);
          }
        }
        if (g + 1 < g_cnt) bar();
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
    }
    if (tid == 0) {
      for (int g = 0; g < g_cnt; g++) {
        atomic_add_l2(bank + R1L_P2_DONE + (m0 + g), 1u);
      }
    }
    if (job + R1L_GRID_WGS < total_jobs) bar();
  }
  bar();


  // ---- STEP 3: WGs 0..M-1 run 100%-LDS single_wg_bf16_topk (256T) -> out_page_indices! ----
  if (b < p.M) {
    const int m = b;
    const int64_t req_m = load_i64_or_i32(p.req, m, p.req_i64);
    const int64_t pos_m = load_i64_or_i32(p.pos, m, p.pos_i64);
    const int n_vis = min((int)((pos_m + 1) >> rsh), p.lmax);
    const int32_t* req_row = p.req_to_token + req_m * p.req_stride;
    int32_t* out_row = p.out_page_indices + (int64_t)m * p.out_stride;

    if (n_vis <= p.topk) {
      for (int j = tid; j < p.topk; j += 320) out_row[j] = (j < n_vis) ? (req_row[j << rsh] >> rsh) : -1;
    } else {
      if (tid == 0) {
        const uint32_t poff = (uint32_t)((R1L_P2_DONE + m) * 4);
        unsigned done = (unsigned)BLD1(r_bank, poff, A_SC1);
        for (int spin = 0; done < (unsigned)n_tiles; spin++) {
          if (spin > (1 << 22)) { dsv41_compress_index::trip_ci(p.ctl, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          done = (unsigned)BLD1(r_bank, poff, A_SC1);
        }
      }
      bar();
      inv_l1();

      // single_wg_bf16_topk uses 256 threads + internal bar() — keep ALL 320 threads synced on bar()
      // via inline 256T-guarded Top-K (exact identical radix logic, 0 deadlocks on wave 4!)
      const float* arr = p.out_scores + (int64_t)m * p.score_stride;
      uint32_t* const my_hist = sm.p3.hist_lds + (wave & 3) * 256;
      if (tid == 0) { sm.p3.st_lds[0] = 0u; sm.p3.st_lds[1] = (uint32_t)p.topk; }
      bar();

      auto sel_b320 = [&](uint32_t shift, uint32_t cur_pref) {
        uint32_t rev_b = 0u, cnt = 0u, w_inc = 0u;
        if (tid < 256) {
          rev_b = 255u - (uint32_t)tid;
          cnt = sm.p3.hist_lds[rev_b] + sm.p3.hist_lds[256u + rev_b]
              + sm.p3.hist_lds[512u + rev_b] + sm.p3.hist_lds[768u + rev_b];
          w_inc = wave_inc_scan64(cnt, lane);
          if (lane == 63) sm.p3.st_lds[12 + wave] = w_inc;
        }
        bar();
        if (tid < 256) {
          uint32_t w_off = 0u;
          if (wave >= 1) w_off += sm.p3.st_lds[12];
          if (wave >= 2) w_off += sm.p3.st_lds[13];
          if (wave >= 3) w_off += sm.p3.st_lds[14];
          const uint32_t tot_inc = w_off + w_inc, tot_exc = tot_inc - cnt, rem = sm.p3.st_lds[1];
          if (tot_exc < rem && tot_inc >= rem) {
            sm.p3.st_lds[0] = cur_pref | (rev_b << shift);
            sm.p3.st_lds[1] = rem - tot_exc;
          }
        }
        bar();
      };

      const bool aligned16 = ((((uintptr_t)arr) & 15u) == 0u);
      const int n4 = aligned16 ? (n_vis >> 2) : 0;
      const v4i* arr4 = reinterpret_cast<const v4i*>(arr);
      const int tail_base = n4 << 2;

      // Pass 0
      if (tid < 256) { for (int w = 0; w < 4; ++w) sm.p3.hist_lds[w * 256 + tid] = 0u; }
      bar();
      if (tid < 256) {
        for (int i4 = tid; i4 < n4; i4 += 256) {
          const v4i v0 = arr4[i4];
          atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[0]) >> 24], 1u);
          atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[1]) >> 24], 1u);
          atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[2]) >> 24], 1u);
          atomicAdd(&my_hist[u32_to_ordered((uint32_t)v0[3]) >> 24], 1u);
        }
        for (int i = tail_base + tid; i < n_vis; i += 256) atomicAdd(&my_hist[float_to_ordered(arr[i]) >> 24], 1u);
      }
      bar();
      sel_b320(24u, 0u);

      // Pass 1
      const uint32_t pref0 = sm.p3.st_lds[0];
      if (tid < 256) { for (int w = 0; w < 4; ++w) sm.p3.hist_lds[w * 256 + tid] = 0u; }
      bar();
      if (tid < 256) {
        for (int i4 = tid; i4 < n4; i4 += 256) {
          const v4i v0 = arr4[i4];
          const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]), k1 = u32_to_ordered((uint32_t)v0[1]);
          const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]), k3 = u32_to_ordered((uint32_t)v0[3]);
          if ((k0 & 0xFF000000u) == pref0) atomicAdd(&my_hist[(k0 >> 16) & 0xFFu], 1u);
          if ((k1 & 0xFF000000u) == pref0) atomicAdd(&my_hist[(k1 >> 16) & 0xFFu], 1u);
          if ((k2 & 0xFF000000u) == pref0) atomicAdd(&my_hist[(k2 >> 16) & 0xFFu], 1u);
          if ((k3 & 0xFF000000u) == pref0) atomicAdd(&my_hist[(k3 >> 16) & 0xFFu], 1u);
        }
        for (int i = tail_base + tid; i < n_vis; i += 256) {
          const uint32_t kk = float_to_ordered(arr[i]);
          if ((kk & 0xFF000000u) == pref0) atomicAdd(&my_hist[(kk >> 16) & 0xFFu], 1u);
        }
      }
      bar();
      sel_b320(16u, pref0);

      const uint32_t thresh = sm.p3.st_lds[0] & 0xFFFF0000u;
      int32_t* const eq_l = reinterpret_cast<int32_t*>(sm.p3.hist_lds);
      int32_t* const gt_d = sm.p3.gt_lds;
      uint32_t gt_tot = 0u, eq_tot = 0u;
      for (int base = 0; base < n_vis; base += 2048) {
        uint32_t gm = 0u, em = 0u, gc = 0u, ec = 0u, gi = 0u, ei = 0u;
        const int i0 = base + tid * 8;
        if (tid < 256) {
          if (aligned16 && i0 + 8 <= n_vis) {
            const v4i v0 = arr4[i0 >> 2], v1 = arr4[(i0 >> 2) + 1];
            const uint32_t k0 = u32_to_ordered((uint32_t)v0[0]) & 0xFFFF0000u;
            const uint32_t k1 = u32_to_ordered((uint32_t)v0[1]) & 0xFFFF0000u;
            const uint32_t k2 = u32_to_ordered((uint32_t)v0[2]) & 0xFFFF0000u;
            const uint32_t k3 = u32_to_ordered((uint32_t)v0[3]) & 0xFFFF0000u;
            const uint32_t k4 = u32_to_ordered((uint32_t)v1[0]) & 0xFFFF0000u;
            const uint32_t k5 = u32_to_ordered((uint32_t)v1[1]) & 0xFFFF0000u;
            const uint32_t k6 = u32_to_ordered((uint32_t)v1[2]) & 0xFFFF0000u;
            const uint32_t k7 = u32_to_ordered((uint32_t)v1[3]) & 0xFFFF0000u;
            gm = ((k0>thresh)?1u:0u)|((k1>thresh)?2u:0u)|((k2>thresh)?4u:0u)|((k3>thresh)?8u:0u)
               | ((k4>thresh)?16u:0u)|((k5>thresh)?32u:0u)|((k6>thresh)?64u:0u)|((k7>thresh)?128u:0u);
            em = ((k0==thresh)?1u:0u)|((k1==thresh)?2u:0u)|((k2==thresh)?4u:0u)|((k3==thresh)?8u:0u)
               | ((k4==thresh)?16u:0u)|((k5==thresh)?32u:0u)|((k6==thresh)?64u:0u)|((k7==thresh)?128u:0u);
          } else {
            for (int cc = 0; cc < 8; ++cc) if (i0 + cc < n_vis) {
              const uint32_t kk = float_to_ordered(arr[i0 + cc]) & 0xFFFF0000u;
              if (kk > thresh) gm |= (1u << cc); else if (kk == thresh) em |= (1u << cc);
            }
          }
          gc = __popc(gm); ec = __popc(em);
          gi = wave_inc_scan64(gc, lane); ei = wave_inc_scan64(ec, lane);
          if (lane == 63) { sm.p3.st_lds[4 + wave] = gi; sm.p3.st_lds[8 + wave] = ei; }
        }
        bar();
        if (tid < 256) {
          uint32_t gwo = 0u, ewo = 0u;
          if (wave >= 1) { gwo += sm.p3.st_lds[4]; ewo += sm.p3.st_lds[8]; }
          if (wave >= 2) { gwo += sm.p3.st_lds[5]; ewo += sm.p3.st_lds[9]; }
          if (wave >= 3) { gwo += sm.p3.st_lds[6]; ewo += sm.p3.st_lds[10]; }
          uint32_t gpos = gt_tot + gwo + (gi - gc), epos = eq_tot + ewo + (ei - ec);
          while (gm) { const int cc = __ffs(gm) - 1; gm &= (gm - 1u); if ((int)gpos < p.topk) gt_d[gpos] = i0 + cc; gpos++; }
          if ((int)eq_tot < p.topk) while (em) { const int cc = __ffs(em) - 1; em &= (em - 1u); if ((int)epos < p.topk) eq_l[epos] = i0 + cc; epos++; }
        }
        gt_tot += sm.p3.st_lds[4] + sm.p3.st_lds[5] + sm.p3.st_lds[6] + sm.p3.st_lds[7];
        eq_tot += sm.p3.st_lds[8] + sm.p3.st_lds[9] + sm.p3.st_lds[10] + sm.p3.st_lds[11];
        if (base + 2048 < n_vis) bar();
      }
      bar();
      const int gt_cnt = min((int)gt_tot, p.topk), need_eq = p.topk - gt_cnt;
      if (need_eq == 0) {
        for (int j = tid; j < p.topk; j += 320) sm.p3.idx_lds[j] = gt_d[j];
      } else if (gt_cnt == 0) {
        for (int j = tid; j < p.topk; j += 320) sm.p3.idx_lds[j] = eq_l[j];
      } else {
        for (int j = tid; j < gt_cnt; j += 320) {
          const int32_t v = gt_d[j]; int l = 0, r = need_eq;
          while (l < r) { int mid = (l + r) >> 1; if (eq_l[mid] < v) l = mid + 1; else r = mid; }
          sm.p3.idx_lds[j + l] = v;
        }
        for (int j = tid; j < need_eq; j += 320) {
          const int32_t v = eq_l[j]; int l = 0, r = gt_cnt;
          while (l < r) { int mid = (l + r) >> 1; if (gt_d[mid] < v) l = mid + 1; else r = mid; }
          sm.p3.idx_lds[j + l] = v;
        }
      }
      bar();
      for (int j = tid; j < p.topk; j += 320) {
        const int32_t pos_j = sm.p3.idx_lds[j];
        out_row[j] = (pos_j < n_vis) ? (req_row[pos_j << rsh] >> rsh) : -1;
      }
    }
  }

  // Race-free epoch hygiene: ALL 144 WGs sync via ctl[16] atomic; last-arriving WG waits for OB_RDY,
  // resets ctl[16] = 0, then advances ctl[0] = ep + 1!
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    if (atomic_add_l2(p.ctl + 16, 1u) + 1u == (uint32_t)R1L_GRID_WGS) {
      unsigned obr = (unsigned)BLD1(r_bank, R1L_OB_RDY * 4, A_SC1);
      for (int spin = 0; obr != tag; spin++) {
        if (spin > (1 << 22)) { dsv41_compress_index::trip_ci(p.ctl, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        obr = (unsigned)BLD1(r_bank, R1L_OB_RDY * 4, A_SC1);
      }
      BST1(0, rsrc(p.ctl), 16 * 4, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      BST1((int)tag, rsrc(p.ctl), 0, A_SC1);
    }
  }
}

}  // namespace rad_idx_v3

extern "C" {

int rad_idx_wqb_qw_params_size() { return (int)sizeof(rad_idx_v3::RadIdxWqbQwParams); }
int rad_idx_logits_params_size() { return (int)sizeof(rad_idx_v3::RadIdxLogitsParams); }
int rad_idx_topk_params_size()   { return (int)sizeof(rad_idx_v3::RadParallelTopKV3Params); }
int rad_idx_1launch_params_size(){ return (int)sizeof(rad_idx_v3::RadIdx1LaunchParams); }

int rad_idx_wqb_qw_launch(const void* p_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const rad_idx_v3::RadIdxWqbQwParams*>(p_ptr);
  if (p.M <= 0 || p.M > 48) return -1;
  hipStream_t s = (hipStream_t)stream;
  if (p.M <= 16)      hipLaunchKernelGGL((rad_idx_v3::rad_idx_wqb_qw_kernel<1>), dim3(144), dim3(320), 0, s, p);
  else if (p.M <= 32) hipLaunchKernelGGL((rad_idx_v3::rad_idx_wqb_qw_kernel<2>), dim3(144), dim3(320), 0, s, p);
  else                hipLaunchKernelGGL((rad_idx_v3::rad_idx_wqb_qw_kernel<3>), dim3(144), dim3(320), 0, s, p);
  return (int)hipGetLastError();
}

int rad_idx_logits_launch(const void* p_ptr, void* stream) {
  auto p = *reinterpret_cast<const rad_idx_v3::RadIdxLogitsParams*>(p_ptr);
  if (p.M <= 0 || p.lmax <= 0) return 0;
  const bool cand = (p.cand_blocks != nullptr);
  const int total_cols = cand ? (p.cand_n_blocks * p.block_size) : p.lmax;
  const int n_tiles = (total_cols + 63) / 64;
  if (n_tiles <= 0) return 0;
  hipStream_t s = (hipStream_t)stream;
  if (!cand) {
    // Adaptive shared-K query grouping: MAX_G=16 for large prefill chunks (cuts FP4 K decode & loads 2.67x vs G=6!)
    if (p.q_group_size >= 16 && p.M >= 16 && (n_tiles * ((p.M + 15) / 16)) >= 128) {
      hipLaunchKernelGGL((rad_idx_v3::rad_fp4_index_logits_v3_kernel<false, 16>), dim3(n_tiles, (p.M + 15) / 16), dim3(256), 0, s, p);
    } else if (p.q_group_size >= 6 && p.M >= 6 && (n_tiles * ((p.M + 5) / 6)) >= 128) {
      hipLaunchKernelGGL((rad_idx_v3::rad_fp4_index_logits_v3_kernel<false, 6>), dim3(n_tiles, (p.M + 5) / 6), dim3(256), 0, s, p);
    } else if (p.q_group_size >= 3 && p.M >= 3 && (n_tiles * ((p.M + 2) / 3)) >= 64) {
      hipLaunchKernelGGL((rad_idx_v3::rad_fp4_index_logits_v3_kernel<false, 3>), dim3(n_tiles, (p.M + 2) / 3), dim3(256), 0, s, p);
    } else if (p.q_group_size >= 2 && p.M >= 2 && (n_tiles * ((p.M + 1) / 2)) >= 32) {
      hipLaunchKernelGGL((rad_idx_v3::rad_fp4_index_logits_v3_kernel<false, 2>), dim3(n_tiles, (p.M + 1) / 2), dim3(256), 0, s, p);
    } else {
      hipLaunchKernelGGL((rad_idx_v3::rad_fp4_index_logits_v3_kernel<false, 1>), dim3(n_tiles, p.M), dim3(256), 0, s, p);
    }
  } else {
    hipLaunchKernelGGL((rad_idx_v3::rad_fp4_index_logits_v3_kernel<true, 1>), dim3(n_tiles, p.M), dim3(256), 0, s, p);
  }
  return (int)hipGetLastError();
}

int rad_idx_topk_launch(const void* p_ptr, void* stream) {
  auto p = *reinterpret_cast<const rad_idx_v3::RadParallelTopKV3Params*>(p_ptr);
  if (p.M <= 0) return 0;
  const bool cand = (p.cand_blocks_in != nullptr);
  const bool do_cb = (!cand && p.cand_blocks_out != nullptr && p.block_max != nullptr);
  const int n_rt = do_cb ? (2 * p.M) : p.M;
  const int n_eff = cand ? (p.cand_n_blocks * p.block_size) : p.lmax;
  int S = p.n_splits;
  if (S <= 0) {
    if (n_eff <= 8192)       S = 1;
    else if (n_eff <= 16384) S = min(8,  max(1, 304 / n_rt));
    else                     S = min(16, max(1, 304 / n_rt));
  }
  S = max(1, min(S, min(rad_idx_v3::MAX_TOPK_SPLITS, 304 / n_rt)));
  p.n_splits = S;
  hipStream_t s = (hipStream_t)stream;
  if (S == 1) {
    if (!cand) hipLaunchKernelGGL((rad_idx_v3::rad_parallel_topk_v3_kernel<false, false>), dim3(1, n_rt), dim3(256), 0, s, p);
    else       hipLaunchKernelGGL((rad_idx_v3::rad_parallel_topk_v3_kernel<true,  false>), dim3(1, n_rt), dim3(256), 0, s, p);
  } else {
    if (!cand) hipLaunchKernelGGL((rad_idx_v3::rad_parallel_topk_v3_kernel<false, true>), dim3(S, n_rt), dim3(256), 0, s, p);
    else       hipLaunchKernelGGL((rad_idx_v3::rad_parallel_topk_v3_kernel<true,  true>), dim3(S, n_rt), dim3(256), 0, s, p);
  }
  return (int)hipGetLastError();
}

int rad_idx_1launch_launch(const void* p_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const rad_idx_v3::RadIdx1LaunchParams*>(p_ptr);
  if (p.M <= 0 || p.M > 16 || p.lmax <= 0 || p.lmax > 4096 || p.topk > 512) return -1;
  hipStream_t s = (hipStream_t)stream;
  hipLaunchKernelGGL(
      (rad_idx_v3::rad_idx_1launch_kernel<1>),
      dim3(rad_idx_v3::R1L_GRID_WGS), dim3(320), 0, s, p);
  return (int)hipGetLastError();
}

}  // extern "C"
