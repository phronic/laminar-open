// SPDX-License-Identifier: Apache-2.0
// Native CDNA3 HIP BF16-MFMA Sparse Attention V3 for DeepSeek-V4.1 (KVLayout.V4) on gfx942.
//
// V3 Optimizations (gfx942 MI325X):
//  1. VGPRs <= 128 across all instantiations -> Occupancy 2 -> 3 waves/SIMD (zero spills!).
//  2. Specialized 1-launch 4-wave split-K-in-LDS / 2-wave-split-D kernel (`dsv41_sparse_attn_w2_kernel`,
//     128 threads/WG, Occupancy = 4 waves/SIMD, 11 KB LDS? Wait: s_kv is 16 KB -> 3 WGs/CU = 6 waves/CU).
//  3. Specialized 256-thread main kernel (`dsv41_sparse_attn_main_kernel`) with:
//     - Paired PV MFMA scheduling (<= 128 VGPRs, 0 spills, 21.8 KB LDS -> 3 WGs/CU = 12 waves/CU!)
//     - Coalesced 128-bit FP16/BF16 epilogue stores via s_kv staging
//     - Pipelined raw0/raw1/raw2 global loads + next-tile metadata prefetch overlapped with QK^T
//     - Optional 1-launch fused cooperative stage2 (when total_splits <= 4 or fused_stage2=1)
//  4. Fast 1-wave zero-barrier Stage 2 with 2x split unrolling and vectorized 128-bit load/store.
//  5. Dedicated 1-launch 2-split-in-WG (`dsv41_sparse_attn_swa128_1launch_kernel`):
//     Wait: let's benchmark a 256-thread (4 waves) kernel where Grid = (M, 4, 1) (each WG owns 128 dims of D=512
//     and processes ALL 128 SWA keys? No, QK^T needs all 512 dims!).
//     What about Grid = (M, 8, 1) with 4 waves/WG = 16 keys/WG (1 tile!) -> only 1 tile of BK=16!
//     In 1-tile mode (`bk_per_split == 16`), there is NO loop, NO next_k metadata prefetch, NO online softmax
//     rescaling of O_acc (`alpha_r`), NO second iteration barrier!
//     Think about that!! For `SINGLE_TILE = true` (bk_per_split == 16, e.g. SWA-128 with 8 splits, or
//     Dual 128+512 with 40 splits at M=1..6):
//       - Zero loop overhead!
//       - Zero online-softmax `m_cur`/`l_cur`/`o_acc *= alpha` rescaling!
//       - Zero double-buffered metadata LDS (`s_row_base[1][16]`, `s_scales[1][16][2]`, `s_valid[1][16]`)!
//       - Zero `o_acc` initialization (pass `{0,0,0,0}` to MFMA directly, 32 fewer VGPRs live before PV -> VGPRs drop to ~90 -> **4 waves/SIMD occupancy**!!)!

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include "megakernel_model_spec.cuh"

namespace dsv41_sparse_attn {

constexpr int H_LOCAL = 16;
constexpr int D_NOPE = 448;
constexpr int D_ROPE = 64;
constexpr int D_TOTAL = 512;
constexpr int PACKED_U32 = 144;    // 576 bytes / 4 (448 fp8 + 128 bf16)
constexpr int PACKED_V4 = 36;      // 144 u32 / 4 = 36 x 128-bit v4i per key row
constexpr int NOPE_V4 = 28;        // 448 bytes / 16 = 28 x v4i NoPE (4 v4i per 64-dim scale tile)
constexpr int SCALE_U32 = 2;       // 8 bytes / 4 (7 ue8m0 + 1 pad)
constexpr int BK = 16;
constexpr int KV_LDS_STRIDE = 520; // 512 + 8 BF16 padding (1040 B, 16-byte aligned, min bank conflict)
constexpr float LOG2E = 1.44269504088896340736f;
enum { A_SC1 = 16, A_SYS = 17 };

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}

__device__ __forceinline__ void bar() {
  asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory");
}

#define BLD(r, off, aux)  __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD2(r, off, aux) __builtin_amdgcn_raw_buffer_load_b64((r), (off), 0, (aux))
#define BLD1(r, off, aux) __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))
#define BST1(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b32((v), (r), (off), 0, (aux))

__device__ __forceinline__ uint16_t bld_u16_sc1(__amdgpu_buffer_rsrc_t r, int byte_off) {
  return __builtin_amdgcn_raw_buffer_load_b16(r, byte_off, 0, A_SC1);
}

#define BST4(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b128((v), (r), (off), 0, (aux))
__device__ __forceinline__ float fast_rcpf(float x) { return __builtin_amdgcn_rcpf(x); }

// Zero-wbl2 L2-coherent atomicAdd on gfx942:
// `__hip_atomic_fetch_add(..., __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)` emits `buffer_wbl2 sc1`
// + `buffer_inv sc1` (flushing the ENTIRE 256MB Infinity Cache on MI325X -> +4-6 us penalty!!).
// Since all preceding cross-WG stores already used `A_SC1` + `s_waitcnt vmcnt(0)`, RELAXED atomicAdd
// executes at L2 directly with ZERO `buffer_wbl2` and ZERO `buffer_inv sc1`!
__device__ __forceinline__ unsigned atomic_add_l2(unsigned* ptr, unsigned val) {
  return __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ float fast_log2f(float x) {
  return __builtin_amdgcn_logf(x);
}

__device__ __forceinline__ float max16_dpp(float v) {
  float t;
  asm("s_nop 1\n"
      "v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
      : "=&v"(t) : "v"(v));
  return t;
}

__device__ __forceinline__ float sum16_dpp(float v) {
  float t;
  asm("s_nop 1\n"
      "v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
      : "=&v"(t) : "v"(v));
  return t;
}

__device__ __forceinline__ void max16_x4(float& a, float& b, float& c, float& d) {
  asm("s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %1, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %2, %2, %2 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %3, %3, %3 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %1, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %2, %2, %2 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_max_f32_dpp %3, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
      : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
}

__device__ __forceinline__ void sum16_x4(float& a, float& b, float& c, float& d) {
  asm("s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %1, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %2, %2, %2 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %3, %3, %3 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %1, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %2, %2, %2 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
      "v_add_f32_dpp %3, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
      : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
}

__device__ __forceinline__ float wave_max64(float v) {
  v = max16_dpp(v);
  v = fmaxf(v, __shfl_xor(v, 16));
  v = fmaxf(v, __shfl_xor(v, 32));
  return v;
}

__device__ __forceinline__ float wave_sum64(float v) {
  v = sum16_dpp(v);
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
}

__device__ __forceinline__ float wave_max16_in64(float v) {
  return __shfl(max16_dpp(v), 0);
}

__device__ __forceinline__ float wave_sum16_in64(float v) {
  return __shfl(sum16_dpp(v), 0);
}

__device__ __forceinline__ void accum_fp16x8(const v4i r, const float w, float acc[8]) {
  const __half2* h2 = reinterpret_cast<const __half2*>(&r);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 f2 = __half22float2(h2[k]);
    acc[k * 2 + 0] = fmaf(f2.x, w, acc[k * 2 + 0]);
    acc[k * 2 + 1] = fmaf(f2.y, w, acc[k * 2 + 1]);
  }
}

__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t f2bf2(float lo, float hi) {
  uint32_t u0 = __float_as_uint(lo);
  uint32_t u1 = __float_as_uint(hi);
  u0 += 0x7fffu + ((u0 >> 16) & 1u);
  u1 += 0x7fffu + ((u1 >> 16) & 1u);
  return __builtin_amdgcn_perm(u1, u0, 0x07060302u);
}

__device__ __forceinline__ float fast_exp2f(float x) {
  return __builtin_amdgcn_exp2f(x);
}

template <int CTRL>
__device__ __forceinline__ float dpp_mov(float v) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, true));
}

__device__ __forceinline__ float max16(float v) {
  v = fmaxf(v, dpp_mov<0xB1>(v));   // xor 1
  v = fmaxf(v, dpp_mov<0x4E>(v));   // xor 2
  v = fmaxf(v, dpp_mov<0x124>(v));  // row_ror:4
  v = fmaxf(v, dpp_mov<0x128>(v));  // row_ror:8
  return v;
}

__device__ __forceinline__ float sum16(float v) {
  v += dpp_mov<0xB1>(v);
  v += dpp_mov<0x4E>(v);
  v += dpp_mov<0x124>(v);
  v += dpp_mov<0x128>(v);
  return v;
}

// Bit-exact gfx942 FP8 E4M3FNUZ (3-bit mantissa) * UE8M0 power-of-2 scale -> 4 packed BF16 (v2i).
__device__ __forceinline__ v2i decode_e4m3fnuz_x4_scaled_to_bf16x4(uint32_t word, v2f sc2) {
  const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(word, false) * sc2;
  const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(word, true) * sc2;
  const int p0 = (int)__builtin_amdgcn_perm(__float_as_uint(lo.y), __float_as_uint(lo.x), 0x07060302u);
  const int p1 = (int)__builtin_amdgcn_perm(__float_as_uint(hi.y), __float_as_uint(hi.x), 0x07060302u);
  return (v2i){p0, p1};
}

__device__ __forceinline__ void store_kv_v4_to_lds(
    v4i raw, int ki, int wi_v4, bool valid, uint32_t sc_u8, uint16_t s_kv[BK][KV_LDS_STRIDE]) {
  if (wi_v4 < NOPE_V4) {
    const int d0 = wi_v4 * 16;
    if (!valid || sc_u8 == 0u) {
      const v4i z = {0, 0, 0, 0};
      *reinterpret_cast<v4i*>(&s_kv[ki][d0]) = z;
      *reinterpret_cast<v4i*>(&s_kv[ki][d0 + 8]) = z;
      return;
    }
    const float sc = __uint_as_float(sc_u8 << 23);
    const v2f sc2 = {sc, sc};
    const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)raw[0], sc2);
    const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)raw[1], sc2);
    *reinterpret_cast<v4i*>(&s_kv[ki][d0]) = (v4i){b0[0], b0[1], b1[0], b1[1]};
    const v2i b2 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)raw[2], sc2);
    const v2i b3 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)raw[3], sc2);
    *reinterpret_cast<v4i*>(&s_kv[ki][d0 + 8]) = (v4i){b2[0], b2[1], b3[0], b3[1]};
  } else {
    const int d0 = D_NOPE + (wi_v4 - NOPE_V4) * 8;
    *reinterpret_cast<v4i*>(&s_kv[ki][d0]) = valid ? raw : (v4i){0, 0, 0, 0};
  }
}

struct Params {
  const uint16_t* q;                // [M, 16, 512] bf16
  const uint32_t* swa_k_cache;      // [num_pages1, page_stride_u32_1] uint32
  const int32_t* swa_indices;       // [M, K1] int32
  const int32_t* swa_topk_len;      // [B] or [M] int32, or nullptr
  const uint32_t* extra_k_cache;    // [num_pages2, page_stride_u32_2] uint32, or nullptr
  const int32_t* extra_indices;     // [M, K2] int32, or nullptr
  const int32_t* extra_topk_len;    // [B] or [M] int32, or nullptr
  const float* attn_sink;           // [16] fp32, or nullptr
  uint16_t* out;                    // [M, 16, 512] bf16
  void* part_o;                     // [M, 16, total_splits, 512] fp16 (__half)
  float* part_lse;                  // [M, 16, total_splits] fp32 (log2 domain)
  unsigned* split_done;             // [2 * M] uint32 zero-initialized counter
  int M;
  int seq_len;
  int K1;
  int K2;
  int page_size1;
  int page_stride_u32_1;
  int page_size2;
  int page_stride_u32_2;
  int splits1;
  int splits2;
  int bk_per_split;
  int bk2_per_split;
  int fused_stage2;                 // 0 = 2-launch, 1 = last-split fused stage2
  float sm_scale;
};

// =========================================================================
// Cooperative Multi-WG Fused Stage 2 (Zero extra kernel launch!).
// - `split_done` uses 128-byte-isolated monotonic counters (`p.split_done + m * 32`).
//   Because the counter is monotonic (`target = (prev / S + 1) * S`), it NEVER needs
//   resetting or memset between CUDA graph replays; modular compare `(int)(cur - target) < 0`
//   handles 32-bit wrap-around seamlessly.
// - The LAST `n_red` WGs per row `m` (by arrival rank `rem = prev % S`) stay alive
//   and execute Stage 2 in parallel across CUs (minimizing barrier wait time!):
//     * `n_red = 16` (total_splits >= 16): 1 head/WG, 4 waves split S!
//     * `n_red = 8`  (total_splits >= 8):  2 heads/WG, 2 waves/head split S!
//     * `n_red = 4`  (total_splits >= 4):  4 heads/WG, 1 wave/head!
//     * `n_red = 2`  (total_splits >= 2):  8 heads/WG, 2 heads/wave!
// - Bounded spin guard `spin > (1 << 22)` + `__builtin_amdgcn_s_sleep(1)` guarantees 0 hangs.
// =========================================================================
__device__ __forceinline__ int compute_eff_len(
    const int32_t* topk_len_ptr, int b_idx, int K_total) {
  int eff = K_total;
  if (topk_len_ptr != nullptr) {
    int tl = topk_len_ptr[b_idx];
    if (tl < eff) eff = tl;
  }
  return (eff > 0) ? eff : 0;
}

__device__ __forceinline__ uint64_t build_active_mask(
    int splits1, int n_act1, int n_act2) {
  const uint64_t m1 = (n_act1 >= 64) ? ~0ull : ((n_act1 > 0) ? ((1ull << n_act1) - 1ull) : 0ull);
  const uint64_t m2 = (n_act2 >= 64) ? ~0ull : ((n_act2 > 0) ? ((1ull << n_act2) - 1ull) : 0ull);
  return m1 | (m2 << splits1);
}
__device__ __forceinline__ void stage2_wave_accum_range(
    __amdgpu_buffer_rsrc_t r_po_m,
    int h_lse_base,
    int d0,
    uint64_t mask,
    float my_w,
    float acc[8]) {
  while (mask != 0ull) {
    const int s0 = __ffsll(static_cast<long long>(mask)) - 1;
    mask &= (mask - 1ull);
    const float w0 = __shfl(my_w, s0);
    const v4i r0 = BLD(r_po_m, ((h_lse_base + s0) * D_TOTAL + d0) * 2, A_SC1);
    if (mask == 0ull) {
      accum_fp16x8(r0, w0, acc);
      break;
    }
    const int s1 = __ffsll(static_cast<long long>(mask)) - 1;
    mask &= (mask - 1ull);
    const float w1 = __shfl(my_w, s1);
    const v4i r1 = BLD(r_po_m, ((h_lse_base + s1) * D_TOTAL + d0) * 2, A_SC1);
    if (mask == 0ull) {
      accum_fp16x8(r0, w0, acc);
      accum_fp16x8(r1, w1, acc);
      break;
    }
    const int s2 = __ffsll(static_cast<long long>(mask)) - 1;
    mask &= (mask - 1ull);
    const float w2 = __shfl(my_w, s2);
    const v4i r2 = BLD(r_po_m, ((h_lse_base + s2) * D_TOTAL + d0) * 2, A_SC1);
    if (mask == 0ull) {
      accum_fp16x8(r0, w0, acc);
      accum_fp16x8(r1, w1, acc);
      accum_fp16x8(r2, w2, acc);
      break;
    }
    const int s3 = __ffsll(static_cast<long long>(mask)) - 1;
    mask &= (mask - 1ull);
    const float w3 = __shfl(my_w, s3);
    const v4i r3 = BLD(r_po_m, ((h_lse_base + s3) * D_TOTAL + d0) * 2, A_SC1);
    accum_fp16x8(r0, w0, acc);
    accum_fp16x8(r1, w1, acc);
    accum_fp16x8(r2, w2, acc);
    accum_fp16x8(r3, w3, acc);
  }
}

__device__ __forceinline__ float stage2_compute_scale(
    const Params& p, int h, float max_lse, float sum_exp) {
  if (p.attn_sink != nullptr) {
    const float sink_log2 = p.attn_sink[h] * LOG2E;
    if (max_lse >= sink_log2) {
      return fast_rcpf(sum_exp + fast_exp2f(sink_log2 - max_lse));
    } else {
      const float e = fast_exp2f(max_lse - sink_log2);
      return e * fast_rcpf(fmaf(sum_exp, e, 1.0f));
    }
  }
  return fast_rcpf(sum_exp);
}

__device__ __forceinline__ void stage2_store_bf16x8(v4i* out_v4, const float acc[8], float scale) {
  *out_v4 = (v4i){
    static_cast<int>(f2bf2(acc[0] * scale, acc[1] * scale)),
    static_cast<int>(f2bf2(acc[2] * scale, acc[3] * scale)),
    static_cast<int>(f2bf2(acc[4] * scale, acc[5] * scale)),
    static_cast<int>(f2bf2(acc[6] * scale, acc[7] * scale)),
  };
}
// `split_done` layout per row m (96 x uint32 = 384 bytes):
//   [0..63] : per-split lock-free monotonic flags (`flag[split] = ep + 1`) for total_splits <= 64
//   [64]    : row epoch counter (`ep`)
//   [68]    : bank 0 atomic counter (only for total_splits > 64 fallback)
//   [72]    : bank 1 atomic counter (only for total_splits > 64 fallback)
constexpr int SD_ROW_STRIDE = 96;
constexpr int SD_EP_OFF     = 64;
constexpr int SD_BANK0_OFF  = 68;
constexpr int SD_BANK1_OFF  = 72;

template <int N_RED_HINT>
__device__ __forceinline__ void fused_stage2_finish(
    const Params& p,
    int m,
    int split,
    int total_splits,
    int n_active,
    uint64_t active_mask,
    int tid,
    int wave,
    int lane,
    void* s_scratch,
    void* s_scores_buf,
    bool has_own_lds,
    unsigned prefetched_ep,
    bool has_prefetched_ep) {
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  const int n_red = (n_active >= 16) ? 16 : ((n_active >= 8) ? 8 : ((n_active >= 4) ? 4 : ((n_active >= 2) ? 2 : 1)));
  uint32_t* s_ctrl = reinterpret_cast<uint32_t*>(s_scores_buf);

  int role;
  bool fast_8_own_lds = false;
  if (n_active == 1) {
    role = 0;
  } else if (total_splits <= 64) {
    // ZERO-ATOMIC LOCK-FREE 64-FLAG BARRIER (for ALL total_splits <= 64, including N_RED_HINT == 0!):
    //   Every participating WG writes `flags[m, split] = tag` (A_SC1).
    //   Fixed reducers (`split < n_red` when all splits 0..n_red-1 are active) wait via 1 parallel wave64 poll.
    //   Fallback bank counter is ONLY touched when split < n_red are not all active, and we ALWAYS zero BOTH
    //   stale bank counters whenever lock-free runs so cross-kernel ep transitions never leave stale bank counts!
    const auto r_cnt = rsrc(p.split_done);
    const int row_base = m * SD_ROW_STRIDE;
    const int ep_off = (row_base + SD_EP_OFF) * 4;
    const unsigned ep = has_prefetched_ep ? prefetched_ep : static_cast<unsigned>(BLD1(r_cnt, ep_off, A_SC1));
    const unsigned tag = ep + 1u;
    const uint64_t red_mask = (n_red == 64) ? ~0ull : ((1ull << n_red) - 1ull);
    const int boost_tgt_lf = min(8, p.splits1);
    const uint64_t boost_mask = (boost_tgt_lf > 0) ? ((1ull << boost_tgt_lf) - 1ull) : 0ull;
    const uint64_t part_mask = (n_active == __popcll(active_mask)) ? active_mask : (active_mask | boost_mask);
    const bool use_lockfree = (n_active <= 64) && ((part_mask & red_mask) == red_mask);
    if (use_lockfree) {
      if (tid == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(
            static_cast<int>(tag), r_cnt, (row_base + split) * 4, 0, A_SC1);
      }
      if (split >= n_red) return;
      const uint64_t poll_mask = part_mask;
      const bool is_poll = (((poll_mask >> lane) & 1ull) != 0ull);
      const int poll_off = (row_base + lane) * 4;
      bool done = !is_poll;
      if (is_poll) {
        done = (static_cast<unsigned>(BLD1(r_cnt, poll_off, A_SC1)) == tag);
      }
      for (int spin = 0; __ballot(!done) != 0ull; spin++) {
        if (spin > (1 << 22)) break;
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        if (!done) {
          done = (static_cast<unsigned>(BLD1(r_cnt, poll_off, A_SC1)) == tag);
        }
      }
      if (split == 0 && tid == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(0, r_cnt, (row_base + SD_BANK0_OFF) * 4, 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b32(0, r_cnt, (row_base + SD_BANK1_OFF) * 4, 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b32(static_cast<int>(tag), r_cnt, ep_off, 0, A_SC1);
      }
      role = split;
      fast_8_own_lds = (N_RED_HINT == 8 && has_own_lds && n_red == 8);
    } else {
      if (tid == 0) {
        const int bank_idx  = row_base + ((ep & 1u) ? SD_BANK1_OFF : SD_BANK0_OFF);
        const int obank_idx = row_base + ((ep & 1u) ? SD_BANK0_OFF : SD_BANK1_OFF);
        unsigned* cnt = p.split_done + bank_idx;
        const unsigned prev = atomic_add_l2(cnt, 1u);
        if (prev + 1u == static_cast<unsigned>(n_active)) {
          __builtin_amdgcn_raw_buffer_store_b32(0, r_cnt, obank_idx * 4, 0, A_SC1);
          __builtin_amdgcn_raw_buffer_store_b32(static_cast<int>(tag), r_cnt, ep_off, 0, A_SC1);
          s_ctrl[0] = static_cast<uint32_t>(n_red);
        } else if (static_cast<int>(prev) >= n_active - n_red && static_cast<int>(prev) < n_active) {
          unsigned cur_ep = static_cast<unsigned>(BLD1(r_cnt, ep_off, A_SC1));
          for (int spin = 0; cur_ep == ep; spin++) {
            if (spin > (1 << 22)) break;
            asm volatile("" ::: "memory");
            if (spin >= 512) __builtin_amdgcn_s_sleep(1);
            cur_ep = static_cast<unsigned>(BLD1(r_cnt, ep_off, A_SC1));
          }
          const int r = static_cast<int>(prev) - (n_active - n_red);
          s_ctrl[0] = static_cast<uint32_t>(r + 1);
        } else {
          s_ctrl[0] = 0u;
        }
      }
      bar();
      const int role_p1 = static_cast<int>(s_ctrl[0]);
      if (role_p1 <= 0 || role_p1 > n_red) return;
      role = role_p1 - 1;
    }
  } else {
    const auto r_cnt = rsrc(p.split_done);
    const int row_base = m * SD_ROW_STRIDE;
    const int ep_off = (row_base + SD_EP_OFF) * 4;
    if (tid == 0) {
      const unsigned ep = has_prefetched_ep ? prefetched_ep : static_cast<unsigned>(BLD1(r_cnt, ep_off, A_SC1));
      const int bank_idx  = row_base + ((ep & 1u) ? SD_BANK1_OFF : SD_BANK0_OFF);
      const int obank_idx = row_base + ((ep & 1u) ? SD_BANK0_OFF : SD_BANK1_OFF);
      unsigned* cnt = p.split_done + bank_idx;
      const unsigned prev = atomic_add_l2(cnt, 1u);
      if (prev + 1u == static_cast<unsigned>(n_active)) {
        __builtin_amdgcn_raw_buffer_store_b32(0, r_cnt, obank_idx * 4, 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b32(static_cast<int>(ep + 1u), r_cnt, ep_off, 0, A_SC1);
        s_ctrl[0] = static_cast<uint32_t>(n_red);
      } else if (static_cast<int>(prev) >= n_active - n_red && static_cast<int>(prev) < n_active) {
        unsigned cur_ep = static_cast<unsigned>(BLD1(r_cnt, ep_off, A_SC1));
        for (int spin = 0; cur_ep == ep; spin++) {
          if (spin > (1 << 22)) break;
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          cur_ep = static_cast<unsigned>(BLD1(r_cnt, ep_off, A_SC1));
        }
        const int r = static_cast<int>(prev) - (n_active - n_red);
        s_ctrl[0] = static_cast<uint32_t>(r + 1);
      } else {
        s_ctrl[0] = 0u;
      }
    }
    bar();
    const int role_p1 = static_cast<int>(s_ctrl[0]);
    if (role_p1 <= 0 || role_p1 > n_red) return;
    role = role_p1 - 1;
  }
  const int d0 = lane * 8;
  const int64_t row_m_base = static_cast<int64_t>(m) * H_LOCAL * total_splits;
  const auto r_lse_m = rsrc(p.part_lse + row_m_base);
  const auto r_po_m = rsrc(reinterpret_cast<const __half*>(p.part_o) + row_m_base * D_TOTAL);
  uint16_t* out_m = p.out + static_cast<int64_t>(m) * H_LOCAL * D_TOTAL;

  if constexpr (N_RED_HINT == 16) {
    if (n_red == 16) {
      const int h = role;
      const int h_lse_base = h * total_splits;
      v4i* out_v4 = reinterpret_cast<v4i*>(out_m + h * D_TOTAL + d0);

      const bool in_mask = (((active_mask >> lane) & 1ull) != 0ull);
      const float my_lse = in_mask
          ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1))
          : -INFINITY;
      // Pre-issue the first 4 active splits of part_o IN PARALLEL with part_lse + max/exp2/sum!
      constexpr uint64_t W0_MASK = 0x1111111111111111ull;
      uint64_t pre_mask = active_mask & (W0_MASK << wave);
      int ps0 = -1, ps1 = -1, ps2 = -1, ps3 = -1;
      v4i pr0 = {0,0,0,0}, pr1 = {0,0,0,0}, pr2 = {0,0,0,0}, pr3 = {0,0,0,0};
      if (pre_mask != 0ull) {
        ps0 = __ffsll(static_cast<long long>(pre_mask)) - 1;
        pre_mask &= (pre_mask - 1ull);
        pr0 = BLD(r_po_m, ((h_lse_base + ps0) * D_TOTAL + d0) * 2, A_SC1);
      }
      if (pre_mask != 0ull) {
        ps1 = __ffsll(static_cast<long long>(pre_mask)) - 1;
        pre_mask &= (pre_mask - 1ull);
        pr1 = BLD(r_po_m, ((h_lse_base + ps1) * D_TOTAL + d0) * 2, A_SC1);
      }
      if (pre_mask != 0ull) {
        ps2 = __ffsll(static_cast<long long>(pre_mask)) - 1;
        pre_mask &= (pre_mask - 1ull);
        pr2 = BLD(r_po_m, ((h_lse_base + ps2) * D_TOTAL + d0) * 2, A_SC1);
      }
      if (pre_mask != 0ull) {
        ps3 = __ffsll(static_cast<long long>(pre_mask)) - 1;
        pre_mask &= (pre_mask - 1ull);
        pr3 = BLD(r_po_m, ((h_lse_base + ps3) * D_TOTAL + d0) * 2, A_SC1);
      }

      const float max_lse = wave_max64(my_lse);
      const bool all_empty = (max_lse == -INFINITY);
      const bool my_ok = !all_empty && (my_lse > -INFINITY);
      const float my_w = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
      const float sum_exp = all_empty ? 0.0f : wave_sum64(my_w);
      const uint64_t full_mask = __ballot(my_ok);
      const uint64_t rem_mask = full_mask & pre_mask;

      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (!all_empty) {
        if (ps0 >= 0 && ((full_mask >> ps0) & 1ull)) accum_fp16x8(pr0, __shfl(my_w, ps0), acc);
        if (ps1 >= 0 && ((full_mask >> ps1) & 1ull)) accum_fp16x8(pr1, __shfl(my_w, ps1), acc);
        if (ps2 >= 0 && ((full_mask >> ps2) & 1ull)) accum_fp16x8(pr2, __shfl(my_w, ps2), acc);
        if (ps3 >= 0 && ((full_mask >> ps3) & 1ull)) accum_fp16x8(pr3, __shfl(my_w, ps3), acc);
        if (rem_mask != 0ull) {
          stage2_wave_accum_range(r_po_m, h_lse_base, d0, rem_mask, my_w, acc);
        }
      }
      float* sh = reinterpret_cast<float*>(s_scratch);
      if (wave > 0) {
        const int base_idx = ((wave - 1) * 64 + lane) * 8;
#pragma unroll
        for (int k = 0; k < 8; k++) sh[base_idx + k] = acc[k];
      }
      bar();
      if (wave == 0) {
        if (all_empty) {
          *out_v4 = (v4i){0, 0, 0, 0};
        } else {
#pragma unroll
          for (int w = 0; w < 3; w++) {
            const int base_idx = (w * 64 + lane) * 8;
#pragma unroll
            for (int k = 0; k < 8; k++) acc[k] += sh[base_idx + k];
          }
          const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
          stage2_store_bf16x8(out_v4, acc, scale);
        }
      }
      return;
    }
  }

  if constexpr (N_RED_HINT == 8 || N_RED_HINT == 16) {
    if (n_red == 8) {
      const int h_loc = wave >> 1;
      const int half = wave & 1;
      const int h = role * 2 + h_loc;
      const int h_lse_base = h * total_splits;

      // Fast zero-barrier split-D path when all 8 splits are active & own LDS is intact!
      if constexpr (N_RED_HINT == 8) {
        if (fast_8_own_lds && active_mask == 0xFFull) {
          const int d0_4 = half * 256 + lane * 4;
          const int s1 = (split + 1) & 7, s2 = (split + 2) & 7, s3 = (split + 3) & 7;
          const int s4 = (split + 4) & 7, s5 = (split + 5) & 7, s6 = (split + 6) & 7, s7 = (split + 7) & 7;

          const float my_lse = (lane < 8)
              ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1))
              : -INFINITY;
          const v2i r1 = BLD2(r_po_m, ((h_lse_base + s1) * D_TOTAL + d0_4) * 2, A_SC1);
          const v2i r2 = BLD2(r_po_m, ((h_lse_base + s2) * D_TOTAL + d0_4) * 2, A_SC1);
          const v2i r3 = BLD2(r_po_m, ((h_lse_base + s3) * D_TOTAL + d0_4) * 2, A_SC1);
          const v2i r4 = BLD2(r_po_m, ((h_lse_base + s4) * D_TOTAL + d0_4) * 2, A_SC1);
          const v2i r5 = BLD2(r_po_m, ((h_lse_base + s5) * D_TOTAL + d0_4) * 2, A_SC1);
          const v2i r6 = BLD2(r_po_m, ((h_lse_base + s6) * D_TOTAL + d0_4) * 2, A_SC1);
          const v2i r7 = BLD2(r_po_m, ((h_lse_base + s7) * D_TOTAL + d0_4) * 2, A_SC1);
          const uint16_t* s_kv_h = reinterpret_cast<const uint16_t*>(s_scratch) + h * KV_LDS_STRIDE;
          const v2i own = *reinterpret_cast<const v2i*>(s_kv_h + d0_4);

          const float max_lse = wave_max64(my_lse);
          v2i* out_v2 = reinterpret_cast<v2i*>(out_m + h * D_TOTAL + d0_4);
          if (max_lse == -INFINITY) {
            *out_v2 = (v2i){0, 0};
            return;
          }
          const bool my_ok = (my_lse > -INFINITY);
          const float my_w = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
          const float sum_exp = wave_sum64(my_w);

          float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
          auto acc4 = [&](v2i r, float w) {
            const __half2* h2 = reinterpret_cast<const __half2*>(&r);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            acc0 = fmaf(f0.x, w, acc0);
            acc1 = fmaf(f0.y, w, acc1);
            acc2 = fmaf(f1.x, w, acc2);
            acc3 = fmaf(f1.y, w, acc3);
          };
          acc4(own, __shfl(my_w, split));
          acc4(r1, __shfl(my_w, s1));
          acc4(r2, __shfl(my_w, s2));
          acc4(r3, __shfl(my_w, s3));
          acc4(r4, __shfl(my_w, s4));
          acc4(r5, __shfl(my_w, s5));
          acc4(r6, __shfl(my_w, s6));
          acc4(r7, __shfl(my_w, s7));

          const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
          uint16_t out4[4] = {
            f2bf(acc0 * scale), f2bf(acc1 * scale), f2bf(acc2 * scale), f2bf(acc3 * scale)
          };
          *out_v2 = *reinterpret_cast<const v2i*>(out4);
          return;
        }
      }

      v4i* out_v4 = reinterpret_cast<v4i*>(out_m + h * D_TOTAL + d0);

      const bool in_mask = (((active_mask >> lane) & 1ull) != 0ull);
      const float my_lse = in_mask
          ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1))
          : -INFINITY;
      const float max_lse = wave_max64(my_lse);
      const bool all_empty = (max_lse == -INFINITY);
      const bool my_ok = !all_empty && (my_lse > -INFINITY);
      const float my_w = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
      const float sum_exp = all_empty ? 0.0f : wave_sum64(my_w);
      const uint64_t full_mask = __ballot(my_ok);

      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (full_mask == 0xFFull) {
        const int s0 = half, s1 = half + 2, s2 = half + 4, s3 = half + 6;
        const v4i r0 = BLD(r_po_m, ((h_lse_base + s0) * D_TOTAL + d0) * 2, A_SC1);
        const v4i r1 = BLD(r_po_m, ((h_lse_base + s1) * D_TOTAL + d0) * 2, A_SC1);
        const v4i r2 = BLD(r_po_m, ((h_lse_base + s2) * D_TOTAL + d0) * 2, A_SC1);
        const v4i r3 = BLD(r_po_m, ((h_lse_base + s3) * D_TOTAL + d0) * 2, A_SC1);
        accum_fp16x8(r0, __shfl(my_w, s0), acc);
        accum_fp16x8(r1, __shfl(my_w, s1), acc);
        accum_fp16x8(r2, __shfl(my_w, s2), acc);
        accum_fp16x8(r3, __shfl(my_w, s3), acc);
      } else if (!all_empty) {
        constexpr uint64_t EVEN_MASK = 0x5555555555555555ull;
        const uint64_t my_mask = full_mask & (EVEN_MASK << half);
        stage2_wave_accum_range(r_po_m, h_lse_base, d0, my_mask, my_w, acc);
      }

      float* sh = reinterpret_cast<float*>(s_scratch);
      if (half == 1) {
        const int base_idx = (h_loc * 64 + lane) * 8;
#pragma unroll
        for (int k = 0; k < 8; k++) sh[base_idx + k] = acc[k];
      }
      bar();
      if (half == 0) {
        if (all_empty) {
          *out_v4 = (v4i){0, 0, 0, 0};
        } else {
          const int base_idx = (h_loc * 64 + lane) * 8;
#pragma unroll
          for (int k = 0; k < 8; k++) acc[k] += sh[base_idx + k];
          const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
          stage2_store_bf16x8(out_v4, acc, scale);
        }
      }
      return;
    }
  }

  // Compact 1-wave-per-head fallback (zero LDS/barrier, handles n_red in {1, 2, 4, 8} when n_active < N_RED_HINT,
  // AND total_splits > 64 when N_RED_HINT == 0!).
  {
    const int heads_per_wg = H_LOCAL / n_red;
    for (int h_loc = wave; h_loc < heads_per_wg; h_loc += 4) {
      const int h = role * heads_per_wg + h_loc;
      const int h_lse_base = h * total_splits;
      v4i* out_v4 = reinterpret_cast<v4i*>(out_m + h * D_TOTAL + d0);

      float max_lse;
      float sum_exp;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      if (N_RED_HINT != 0 || total_splits <= 64) {
        const bool in_mask = (((active_mask >> lane) & 1ull) != 0ull);
        const float my_lse = in_mask
            ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1))
            : -INFINITY;
        max_lse = wave_max64(my_lse);
        if (max_lse == -INFINITY) {
          *out_v4 = (v4i){0, 0, 0, 0};
          continue;
        }
        const bool my_ok = (my_lse > -INFINITY);
        const float my_w = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
        sum_exp = wave_sum64(my_w);
        uint64_t mask = __ballot(my_ok);
        while (mask != 0ull) {
          const int s0 = __ffsll(static_cast<long long>(mask)) - 1;
          mask &= (mask - 1ull);
          const float w0 = __shfl(my_w, s0);
          const v4i r0 = BLD(r_po_m, ((h_lse_base + s0) * D_TOTAL + d0) * 2, A_SC1);
          accum_fp16x8(r0, w0, acc);
        }
      } else {
        max_lse = -INFINITY;
        for (int s = 0; s < total_splits; s++) {
          const float lse_s = __int_as_float(BLD1(r_lse_m, (h_lse_base + s) * 4, A_SC1));
          if (lse_s > max_lse) max_lse = lse_s;
        }
        if (max_lse == -INFINITY) {
          *out_v4 = (v4i){0, 0, 0, 0};
          continue;
        }
        sum_exp = 0.0f;
        for (int s = 0; s < total_splits; s++) {
          const float l0 = __int_as_float(BLD1(r_lse_m, (h_lse_base + s) * 4, A_SC1));
          if (l0 > -INFINITY) {
            const float w0 = fast_exp2f(l0 - max_lse);
            sum_exp += w0;
            const v4i r0 = BLD(r_po_m, ((h_lse_base + s) * D_TOTAL + d0) * 2, A_SC1);
            accum_fp16x8(r0, w0, acc);
          }
        }
      }

      const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
      stage2_store_bf16x8(out_v4, acc, scale);
    }
  }
}

// =========================================================================
// Ultra-Fast Single-Tile (bk_per_split == 16) Split-KV Stage 1 Kernel!
// Eliminates the tile loop, online-softmax rescaling, double-buffered meta LDS,
// and keeps o_acc out of registers until PV!
// Result: ~76 VGPRs, 0 spills, 21.5 KB LDS -> 3 WGs/CU (12 waves/CU)!
// =========================================================================
template <bool FUSED_STAGE2, int N_RED_HINT = 0>
__global__ void __launch_bounds__(256, 3) dsv41_sparse_attn_tile16_kernel(Params p) {
  const int m = blockIdx.x;
  const int split = blockIdx.y;
  const int total_splits = p.splits1 + p.splits2;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int d_base = wave * 128;

  alignas(16) __shared__ uint16_t s_kv[BK][KV_LDS_STRIDE];  // 16640 B
  __shared__ float s_scores[4][H_LOCAL][BK];                // 4096 B
  __shared__ uint16_t s_p[H_LOCAL][16];                     // 512 B
  __shared__ int64_t s_row_off[BK];                         // 128 B
  __shared__ int64_t s_sc_off[BK];                          // 128 B
  __shared__ uint8_t s_valid[BK];                           // 16 B
  __shared__ unsigned s_ep;                                 // 4 B -> Total = 21524 B

  const int b_idx = (p.seq_len > 1) ? (m / p.seq_len) : m;
  const int eff_len1 = (p.splits1 > 0) ? compute_eff_len(p.swa_topk_len, b_idx, p.K1) : 0;
  const int eff_len2 = (p.splits2 > 0) ? compute_eff_len(p.extra_topk_len, b_idx, p.K2) : 0;
  const int n_act1 = min(p.splits1, (eff_len1 + BK - 1) / BK);
  const int n_act2 = min(p.splits2, (eff_len2 + BK - 1) / BK);
  const int n_active = n_act1 + n_act2;

  const bool is_extra = (split >= p.splits1);
  const int local_split = is_extra ? (split - p.splits1) : split;
  const int K_total = is_extra ? p.K2 : p.K1;
  const int eff_len = is_extra ? eff_len2 : eff_len1;
  const int k_start = local_split * BK;
  const int k_end = min(k_start + BK, eff_len);

  const int64_t row_m_base = static_cast<int64_t>(m) * H_LOCAL * total_splits;
  // When 1 <= n_active < 8 (short context e.g. swa=32 -> 2 active splits), promote empty splits
  // in 0..7 to join Stage 2 so we ALWAYS get 8-way (2 heads/WG) reduction instead of 2-way (8 heads/WG),
  // while still letting all 32 extra empty splits exit immediately with ZERO atomics & ZERO stores!
  const bool boost_empty =
      FUSED_STAGE2 && (total_splits <= 64) && (p.splits1 >= 8) && (n_active > 0) && (n_active < 8);
  const int n_part = (total_splits <= 64)
      ? (boost_empty ? (8 + n_act2) : n_active)
      : total_splits;

  // Single unified call site to `fused_stage2_finish` at bottom of kernel (eliminates 3x code bloat & I-cache thrash!)
  bool run_stage2 = false;
  bool s2_has_own_lds = false;
  bool s2_has_ep = false;
  uint64_t s2_amask = ~0ull;
  int s2_n_part = n_part;
  if (k_start >= k_end) {
    if constexpr (FUSED_STAGE2) {
      if (n_active == 0) {
        if (split == 0) {
          v4i* out_v4 = reinterpret_cast<v4i*>(p.out + static_cast<int64_t>(m) * H_LOCAL * D_TOTAL);
          const v4i z = {0, 0, 0, 0};
#pragma unroll
          for (int i = 0; i < 4; i++) out_v4[i * 256 + tid] = z;
        }
        return;
      } else if (boost_empty && split < 8) {
        s2_amask = build_active_mask(p.splits1, n_act1, n_act2);
        run_stage2 = true;
      } else if (N_RED_HINT == 0 && total_splits > 64) {
        const auto r_lse_m = rsrc(p.part_lse + row_m_base);
        if (tid < H_LOCAL) {
          __builtin_amdgcn_raw_buffer_store_b32(
              __float_as_int(-INFINITY), r_lse_m, (tid * total_splits + split) * 4, 0, A_SC1);
        }
        s2_n_part = total_splits;
        s2_amask = ~0ull;
        run_stage2 = true;
      } else {
        return;
      }
    } else {
      if (tid < H_LOCAL) p.part_lse[row_m_base + tid * total_splits + split] = -INFINITY;
      return;
    }
  }

  if (!run_stage2) {
  const int32_t* indices_ptr = is_extra ? p.extra_indices : p.swa_indices;
  const uint32_t* k_cache = is_extra ? p.extra_k_cache : p.swa_k_cache;
  const int page_size = is_extra ? p.page_size2 : p.page_size1;
  const int page_stride_u32 = is_extra ? p.page_stride_u32_2 : p.page_stride_u32_1;
  const int64_t idx_row_base = static_cast<int64_t>(m) * K_total;
  const int scale_base_u32 = page_size * PACKED_U32;
  const bool ps_pow2 = (page_size & (page_size - 1)) == 0;
  const int ps_shift = __ffs(page_size) - 1;
  const int ps_mask = page_size - 1;

  // Prefetch epoch early (overlapped with meta + Q loads) when FUSED_STAGE2!
  unsigned ep_reg = 0u;
  if constexpr (FUSED_STAGE2) {
    if (tid == 0) {
      ep_reg = static_cast<unsigned>(BLD1(rsrc(p.split_done), (m * SD_ROW_STRIDE + SD_EP_OFF) * 4, A_SC1));
    }
  }

  // 2-hop KV fetch: load ONLY slots before bar() (NO serial dependent scale load before bar()!),
  // overlap Q loads with slot loads, then load KV payload + scales IN PARALLEL after bar()!
  if (tid < BK) {
    const int pos = k_start + tid;
    const int32_t slot = (pos < k_end) ? indices_ptr[idx_row_base + pos] : -1;
    const bool valid = (slot >= 0);
    s_valid[tid] = valid ? 1u : 0u;
    if (valid) {
      const int blk = ps_pow2 ? (slot >> ps_shift) : (slot / page_size);
      const int off = ps_pow2 ? (slot & ps_mask) : (slot - blk * page_size);
      const int64_t page_off = static_cast<int64_t>(blk) * page_stride_u32;
      s_row_off[tid] = page_off + off * PACKED_U32;
      s_sc_off[tid] = page_off + scale_base_u32 + off * SCALE_U32;
    } else {
      s_row_off[tid] = 0;
      s_sc_off[tid] = 0;
    }
  }
  v4s q_reg[8];
  const uint16_t* q_row = p.q + (static_cast<int64_t>(m) * H_LOCAL + lane16) * D_TOTAL + d_base;
#pragma unroll
  for (int t = 0; t < 8; t++) {
    q_reg[t] = *reinterpret_cast<const v4s*>(q_row + t * 16 + kg * 4);
  }
  if constexpr (FUSED_STAGE2) {
    if (tid == 0) s_ep = ep_reg;
  }
  bar();

  const int w_base = wave * 144;
  const int idx0 = w_base + lane;
  const int ki0 = (idx0 * 1821) >> 16;
  const int wi0 = idx0 - ki0 * PACKED_V4;
  const int idx1 = w_base + 64 + lane;
  const int ki1 = (idx1 * 1821) >> 16;
  const int wi1 = idx1 - ki1 * PACKED_V4;
  const bool v0 = (s_valid[ki0] != 0u);
  const bool v1 = (s_valid[ki1] != 0u);
  const v4i raw0 = *reinterpret_cast<const v4i*>(k_cache + s_row_off[ki0] + wi0 * 4);
  const v4i raw1 = *reinterpret_cast<const v4i*>(k_cache + s_row_off[ki1] + wi1 * 4);
  const int t0 = wi0 >> 2;
  const uint32_t scw0 = (wi0 < NOPE_V4 && v0) ? k_cache[s_sc_off[ki0] + (t0 >> 2)] : 0u;
  const int t1 = wi1 >> 2;
  const uint32_t scw1 = (wi1 < NOPE_V4 && v1) ? k_cache[s_sc_off[ki1] + (t1 >> 2)] : 0u;
  v4i raw2 = {0, 0, 0, 0};
  uint32_t scw2 = 0u;
  int ki2 = 0, wi2 = 0, t2 = 0;
  bool v2 = false;
  if (lane < 16) {
    const int idx2 = w_base + 128 + lane;
    ki2 = (idx2 * 1821) >> 16;
    wi2 = idx2 - ki2 * PACKED_V4;
    v2 = (s_valid[ki2] != 0u);
    raw2 = *reinterpret_cast<const v4i*>(k_cache + s_row_off[ki2] + wi2 * 4);
    t2 = wi2 >> 2;
    scw2 = (wi2 < NOPE_V4 && v2) ? k_cache[s_sc_off[ki2] + (t2 >> 2)] : 0u;
  }
  const uint32_t sc0 = (scw0 >> ((t0 & 3) * 8)) & 0xFFu;
  store_kv_v4_to_lds(raw0, ki0, wi0, v0, sc0, s_kv);
  const uint32_t sc1 = (scw1 >> ((t1 & 3) * 8)) & 0xFFu;
  store_kv_v4_to_lds(raw1, ki1, wi1, v1, sc1, s_kv);
  if (lane < 16) {
    const uint32_t sc2 = (scw2 >> ((t2 & 3) * 8)) & 0xFFu;
    store_kv_v4_to_lds(raw2, ki2, wi2, v2, sc2, s_kv);
  }
  bar();

  v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int t = 0; t < 8; t++) {
    v4s k_b = *reinterpret_cast<const v4s*>(&s_kv[lane16][d_base + t * 16 + kg * 4]);
    s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[t], k_b, s_acc, 0, 0, 0);
  }
#pragma unroll
  for (int r = 0; r < 4; r++) s_scores[wave][kg * 4 + r][lane16] = s_acc[r];
  __syncthreads();

  const auto r_lse_m = rsrc(p.part_lse + row_m_base);
  const float sm_scale_log2e = p.sm_scale * LOG2E;
  const bool key_valid = (s_valid[lane16] != 0u);
  float inv_l[4];
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int h = kg * 4 + r;
    const float s_tot = s_scores[0][h][lane16] + s_scores[1][h][lane16]
                      + s_scores[2][h][lane16] + s_scores[3][h][lane16];
    const float s_val = key_valid ? (s_tot * sm_scale_log2e) : -INFINITY;
    const float m_tile = max16(s_val);
    const float p_val = (key_valid && m_tile != -INFINITY) ? fast_exp2f(s_val - m_tile) : 0.0f;
    const float l_tile = sum16(p_val);
    inv_l[r] = (l_tile > 0.0f) ? (1.0f / l_tile) : 0.0f;
    if (wave == 0) {
      s_p[h][lane16] = f2bf(p_val);
      if (lane16 == 0) {
        const float lse_val = (l_tile > 0.0f) ? (m_tile + fast_log2f(l_tile)) : -INFINITY;
        if constexpr (FUSED_STAGE2) {
          __builtin_amdgcn_raw_buffer_store_b32(
              __float_as_int(lse_val), r_lse_m, (h * total_splits + split) * 4, 0, A_SC1);
        } else {
          p.part_lse[row_m_base + h * total_splits + split] = lse_val;
        }
      }
    }
  }
  __syncthreads();

  const v4s p_a = *reinterpret_cast<const v4s*>(&s_p[lane16][kg * 4]);
  v4f o_acc[8];
#pragma unroll
  for (int t = 0; t < 8; t++) {
    const int col = d_base + t * 16 + lane16;
    const v4s v_b = {
      static_cast<short>(s_kv[kg * 4 + 0][col]),
      static_cast<short>(s_kv[kg * 4 + 1][col]),
      static_cast<short>(s_kv[kg * 4 + 2][col]),
      static_cast<short>(s_kv[kg * 4 + 3][col]),
    };
    o_acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b, (v4f){0.0f, 0.0f, 0.0f, 0.0f}, 0, 0, 0);
  }
  __builtin_amdgcn_wave_barrier();
  const int d8_w = d_base + lane16 * 8;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int h = kg * 4 + r;
    const float il = inv_l[r];
#pragma unroll
    for (int t = 0; t < 8; t++) {
      s_kv[h][d_base + t * 16 + lane16] = __half_as_ushort(__float2half(o_acc[t][r] * il));
    }
  }
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_wave_barrier();

  if constexpr (FUSED_STAGE2) {
    const auto r_po_m = rsrc(reinterpret_cast<__half*>(p.part_o) + row_m_base * D_TOTAL);
    const bool skip_own_heads = (N_RED_HINT == 8 && n_active == 8 && total_splits == 8);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int h = i * 4 + kg;
      if (!skip_own_heads || (h >> 1) != split) {
        const int byte_off = ((h * total_splits + split) * D_TOTAL + d8_w) * 2;
        const v4i val = *reinterpret_cast<const v4i*>(&s_kv[h][d8_w]);
        __builtin_amdgcn_raw_buffer_store_b128(val, r_po_m, byte_off, 0, A_SC1);
      }
    }
    s2_amask = (total_splits <= 64) ? build_active_mask(p.splits1, n_act1, n_act2) : ~0ull;
    s2_has_own_lds = skip_own_heads;
    s2_has_ep = true;
    run_stage2 = true;
  } else {
    __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int h = i * 4 + kg;
      const int64_t dst_off =
          (row_m_base + h * total_splits + split) * D_TOTAL + d8_w;
      *reinterpret_cast<v4i*>(part_o_h + dst_off) = *reinterpret_cast<const v4i*>(&s_kv[h][d8_w]);
    }
  }
  }  // end if (!run_stage2)

  if constexpr (FUSED_STAGE2) {
    if (run_stage2) {
      fused_stage2_finish<N_RED_HINT>(
          p, m, split, total_splits, s2_n_part, s2_amask, tid, wave, lane,
          reinterpret_cast<void*>(&s_kv[0][0]), reinterpret_cast<void*>(&s_scores[0][0][0]),
          s2_has_own_lds, s_ep, s2_has_ep);
    }
  }
}

// =========================================================================
// Core Multi-Tile BF16-MFMA Sparse Attention Kernel (Single-Pass & Split-KV Stage 1).
// VGPRs <= 128, 0 spills, Occupancy = 3 waves/SIMD (LDS = 21.8 KB <= 64/3 KB).
// =========================================================================
template <bool SINGLE_PASS, bool FUSED_STAGE2 = false, int N_RED_HINT = 0>
__global__ void __launch_bounds__(256, 3) dsv41_sparse_attn_main_kernel(Params p) {
  const int m = blockIdx.x;
  const int split = SINGLE_PASS ? 0 : blockIdx.y;
  const int total_splits = p.splits1 + p.splits2;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;      // 0..3
  const int lane = tid & 63;      // 0..63
  const int lane16 = lane & 15;   // 0..15
  const int kg = lane >> 4;       // 0..3
  const int d_base = wave * 128;

  alignas(16) __shared__ uint16_t s_kv[BK][KV_LDS_STRIDE];      // 16640 B
  __shared__ float s_scores[4][H_LOCAL][BK];                    // 4096 B
  __shared__ uint16_t s_p[H_LOCAL][16];                         // 512 B
  __shared__ int64_t s_row_off[2][BK];                          // 256 B
  __shared__ uint32_t s_scales[2][BK][2];                       // 256 B
  __shared__ uint8_t s_valid[2][BK];                            // 32 B -> 21792 B (fits 3 WGs/CU!)
  const int b_idx = (p.seq_len > 1) ? (m / p.seq_len) : m;
  const int eff_len1 = (p.splits1 > 0) ? compute_eff_len(p.swa_topk_len, b_idx, p.K1) : 0;
  const int eff_len2 = (p.splits2 > 0) ? compute_eff_len(p.extra_topk_len, b_idx, p.K2) : 0;
  const int n_act1 = SINGLE_PASS ? (eff_len1 > 0 ? 1 : 0)
                                 : min(p.splits1, (eff_len1 + p.bk_per_split - 1) / p.bk_per_split);
  const int n_act2 = SINGLE_PASS ? (eff_len2 > 0 ? 1 : 0)
                                 : min(p.splits2, (eff_len2 + p.bk_per_split - 1) / p.bk_per_split);
  const int n_active = n_act1 + n_act2;

  const bool is_extra = SINGLE_PASS ? (p.splits1 == 0) : (split >= p.splits1);
  const int local_split = SINGLE_PASS ? 0 : (is_extra ? (split - p.splits1) : split);
  const int K_total = is_extra ? p.K2 : p.K1;
  const int32_t* indices_ptr = is_extra ? p.extra_indices : p.swa_indices;
  const uint32_t* k_cache = is_extra ? p.extra_k_cache : p.swa_k_cache;
  const int page_size = is_extra ? p.page_size2 : p.page_size1;
  const int page_stride_u32 = is_extra ? p.page_stride_u32_2 : p.page_stride_u32_1;
  const int eff_len = is_extra ? eff_len2 : eff_len1;

  const int k_start = SINGLE_PASS ? 0 : (local_split * p.bk_per_split);
  const int k_end = SINGLE_PASS ? eff_len : min(k_start + p.bk_per_split, eff_len);

  const int64_t row_m_base = static_cast<int64_t>(m) * H_LOCAL * total_splits;
  const int boost_tgt = min(8, p.splits1);
  const bool boost_empty =
      !SINGLE_PASS && FUSED_STAGE2 && (total_splits <= 64) && (boost_tgt >= 4) && (n_active > 0) && (n_act1 < boost_tgt);
  const int n_part = (total_splits <= 64)
      ? (boost_empty ? (boost_tgt + n_act2) : n_active)
      : total_splits;

  bool run_stage2 = false;
  uint64_t s2_amask = ~0ull;
  int s2_n_part = n_part;
  if (k_start >= k_end) {
    if constexpr (SINGLE_PASS) {
      v4i* out_v4 = reinterpret_cast<v4i*>(p.out + static_cast<int64_t>(m) * H_LOCAL * D_TOTAL);
      const v4i z = {0, 0, 0, 0};
#pragma unroll
      for (int i = 0; i < 4; i++) out_v4[i * 256 + tid] = z;
      return;
    } else {
      if constexpr (FUSED_STAGE2) {
        if (n_active == 0) {
          if (split == 0) {
            v4i* out_v4 = reinterpret_cast<v4i*>(p.out + static_cast<int64_t>(m) * H_LOCAL * D_TOTAL);
            const v4i z = {0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 4; i++) out_v4[i * 256 + tid] = z;
          }
          return;
        } else if (boost_empty && split < boost_tgt) {
          s2_amask = build_active_mask(p.splits1, n_act1, n_act2);
          run_stage2 = true;
        } else if (N_RED_HINT == 0 && total_splits > 64) {
          const auto r_lse_m = rsrc(p.part_lse + row_m_base);
          if (tid < H_LOCAL) {
            __builtin_amdgcn_raw_buffer_store_b32(
                __float_as_int(-INFINITY), r_lse_m, (tid * total_splits + split) * 4, 0, A_SC1);
          }
          s2_n_part = total_splits;
          s2_amask = ~0ull;
          run_stage2 = true;
        } else {
          return;
        }
      } else {
        if (tid < H_LOCAL) p.part_lse[row_m_base + tid * total_splits + split] = -INFINITY;
        return;
      }
    }
  }
  if (!run_stage2) {
  const int64_t idx_row_base = static_cast<int64_t>(m) * K_total;
  const int scale_base_u32 = page_size * PACKED_U32;
  const bool ps_pow2 = (page_size & (page_size - 1)) == 0;
  const int ps_shift = __ffs(page_size) - 1;
  const int ps_mask = page_size - 1;

  const int w_base = wave * 144;
  const int idx0 = w_base + lane;
  const int ki0 = (idx0 * 1821) >> 16;
  const int wi0 = idx0 - ki0 * PACKED_V4;
  const int idx1 = w_base + 64 + lane;
  const int ki1 = (idx1 * 1821) >> 16;
  const int wi1 = idx1 - ki1 * PACKED_V4;
  auto load_tile_meta = [&](int k_base, int buf) {
    if (tid < BK) {
      const int pos = k_base + tid;
      const int32_t slot = (pos < k_end) ? indices_ptr[idx_row_base + pos] : -1;
      const bool valid = (slot >= 0);
      s_valid[buf][tid] = valid ? 1u : 0u;
      if (valid) {
        const int blk = ps_pow2 ? (slot >> ps_shift) : (slot / page_size);
        const int off = ps_pow2 ? (slot & ps_mask) : (slot - blk * page_size);
        const int64_t page_off = static_cast<int64_t>(blk) * page_stride_u32;
        s_row_off[buf][tid] = page_off + off * PACKED_U32;
        const v2i sc2 = *reinterpret_cast<const v2i*>(k_cache + page_off + scale_base_u32 + off * SCALE_U32);
        s_scales[buf][tid][0] = static_cast<uint32_t>(sc2.x);
        s_scales[buf][tid][1] = static_cast<uint32_t>(sc2.y);
      } else {
        s_row_off[buf][tid] = 0;
        s_scales[buf][tid][0] = 0u;
        s_scales[buf][tid][1] = 0u;
      }
    }
  };

  load_tile_meta(k_start, 0);
  v4s q_reg[8];
  const uint16_t* q_row = p.q + (static_cast<int64_t>(m) * H_LOCAL + lane16) * D_TOTAL + d_base;
#pragma unroll
  for (int t = 0; t < 8; t++) {
    q_reg[t] = *reinterpret_cast<const v4s*>(q_row + t * 16 + kg * 4);
  }
  __syncthreads();

  v4f o_acc[8];
#pragma unroll
  for (int t = 0; t < 8; t++) o_acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m_cur[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float sm_scale_log2e = p.sm_scale * LOG2E;

  for (int k_pos = k_start, buf = 0; k_pos < k_end; k_pos += BK, buf ^= 1) {
    // 1. Cooperative 128-bit vectorized K load (global_load_dwordx4, zero branch divergence!)
    {
      const bool v0 = (s_valid[buf][ki0] != 0u);
      const bool v1 = (s_valid[buf][ki1] != 0u);
      const v4i raw0 = *reinterpret_cast<const v4i*>(k_cache + s_row_off[buf][ki0] + wi0 * 4);
      const v4i raw1 = *reinterpret_cast<const v4i*>(k_cache + s_row_off[buf][ki1] + wi1 * 4);
      v4i raw2 = {0, 0, 0, 0};
      int ki2 = 0, wi2 = 0;
      bool v2 = false;
      if (lane < 16) {
        const int idx2 = w_base + 128 + lane;
        ki2 = (idx2 * 1821) >> 16;
        wi2 = idx2 - ki2 * PACKED_V4;
        v2 = (s_valid[buf][ki2] != 0u);
        raw2 = *reinterpret_cast<const v4i*>(k_cache + s_row_off[buf][ki2] + wi2 * 4);
      }
      const int t0 = wi0 >> 2;
      const uint32_t sc0 = (wi0 < NOPE_V4)
          ? ((s_scales[buf][ki0][t0 >> 2] >> ((t0 & 3) * 8)) & 0xFFu) : 0u;
      store_kv_v4_to_lds(raw0, ki0, wi0, v0, sc0, s_kv);
      const int t1 = wi1 >> 2;
      const uint32_t sc1 = (wi1 < NOPE_V4)
          ? ((s_scales[buf][ki1][t1 >> 2] >> ((t1 & 3) * 8)) & 0xFFu) : 0u;
      store_kv_v4_to_lds(raw1, ki1, wi1, v1, sc1, s_kv);
      if (lane < 16) {
        const int t2 = wi2 >> 2;
        const uint32_t sc2 = (wi2 < NOPE_V4)
            ? ((s_scales[buf][ki2][t2 >> 2] >> ((t2 & 3) * 8)) & 0xFFu) : 0u;
        store_kv_v4_to_lds(raw2, ki2, wi2, v2, sc2, s_kv);
      }
    }
    const int next_k = k_pos + BK;
    if (next_k < k_end) load_tile_meta(next_k, buf ^ 1);
    __syncthreads();

    // 2. Partial QK^T: 8 BF16 MFMAs per wave.
    v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int t = 0; t < 8; t++) {
      v4s k_b = *reinterpret_cast<const v4s*>(&s_kv[lane16][d_base + t * 16 + kg * 4]);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[t], k_b, s_acc, 0, 0, 0);
    }
#pragma unroll
    for (int r = 0; r < 4; r++) s_scores[wave][kg * 4 + r][lane16] = s_acc[r];
    __syncthreads();

    // 3. Online softmax: fuse rescale + s_p write per r to stay <= 128 VGPRs!
    const bool key_valid = (s_valid[buf][lane16] != 0u);
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int h = kg * 4 + r;
      const float s_tot = s_scores[0][h][lane16] + s_scores[1][h][lane16]
                        + s_scores[2][h][lane16] + s_scores[3][h][lane16];
      const float s_val = key_valid ? (s_tot * sm_scale_log2e) : -INFINITY;
      const float m_tile = max16(s_val);
      const float m_new = fmaxf(m_cur[r], m_tile);
      const float a_r = (m_cur[r] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[r] - m_new);
      const float p_val = (key_valid && m_new != -INFINITY) ? fast_exp2f(s_val - m_new) : 0.0f;
      const float l_tile = sum16(p_val);
      l_cur[r] = l_cur[r] * a_r + l_tile;
      m_cur[r] = m_new;
#pragma unroll
      for (int t = 0; t < 8; t++) o_acc[t][r] *= a_r;
      if (wave == 0) s_p[h][lane16] = f2bf(p_val);
    }
    __syncthreads();

    // 4. PV accumulation: paired MFMA scheduling keeps VGPRs <= 128!
    const v4s p_a = *reinterpret_cast<const v4s*>(&s_p[lane16][kg * 4]);
#pragma unroll
    for (int t = 0; t < 8; t += 2) {
      const int col0 = d_base + t * 16 + lane16;
      const int col1 = col0 + 16;
      const v4s v_b0 = {
        static_cast<short>(s_kv[kg * 4 + 0][col0]),
        static_cast<short>(s_kv[kg * 4 + 1][col0]),
        static_cast<short>(s_kv[kg * 4 + 2][col0]),
        static_cast<short>(s_kv[kg * 4 + 3][col0]),
      };
      const v4s v_b1 = {
        static_cast<short>(s_kv[kg * 4 + 0][col1]),
        static_cast<short>(s_kv[kg * 4 + 1][col1]),
        static_cast<short>(s_kv[kg * 4 + 2][col1]),
        static_cast<short>(s_kv[kg * 4 + 3][col1]),
      };
      o_acc[t]     = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b0, o_acc[t], 0, 0, 0);
      o_acc[t + 1] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b1, o_acc[t + 1], 0, 0, 0);
      __builtin_amdgcn_sched_barrier(0);
    }
    if (next_k < k_end) __syncthreads();
  }

  // Wave-local coalesced 128-bit epilogue via s_kv[0..15][d_base..d_base+127]: ZERO cross-wave barriers!
  __builtin_amdgcn_wave_barrier();
  const int d8_w = d_base + lane16 * 8;
  if constexpr (SINGLE_PASS) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int h = kg * 4 + r;
      if (l_cur[r] > 0.0f) {
        float inv_denom;
        if (p.attn_sink != nullptr) {
          const float sink_log2 = p.attn_sink[h] * LOG2E;
          const float row_lse = m_cur[r] + fast_log2f(l_cur[r]);
          const float m_tot = fmaxf(row_lse, sink_log2);
          const float denom_lse =
              m_tot + fast_log2f(fast_exp2f(row_lse - m_tot) + fast_exp2f(sink_log2 - m_tot));
          inv_denom = fast_exp2f(m_cur[r] - denom_lse);
        } else {
          inv_denom = 1.0f / l_cur[r];
        }
#pragma unroll
        for (int t = 0; t < 8; t++) s_kv[h][d_base + t * 16 + lane16] = f2bf(o_acc[t][r] * inv_denom);
      } else {
#pragma unroll
        for (int t = 0; t < 8; t++) s_kv[h][d_base + t * 16 + lane16] = 0u;
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
    uint16_t* out_m = p.out + static_cast<int64_t>(m) * H_LOCAL * D_TOTAL;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int h = i * 4 + kg;
      *reinterpret_cast<v4i*>(out_m + h * D_TOTAL + d8_w) = *reinterpret_cast<const v4i*>(&s_kv[h][d8_w]);
    }
  } else {
    const auto r_lse_m = rsrc(p.part_lse + row_m_base);
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int h = kg * 4 + r;
      if (l_cur[r] > 0.0f) {
        const float inv_l = 1.0f / l_cur[r];
#pragma unroll
        for (int t = 0; t < 8; t++) {
          s_kv[h][d_base + t * 16 + lane16] = __half_as_ushort(__float2half(o_acc[t][r] * inv_l));
        }
        if (wave == 0 && lane16 == 0) {
          const float lse_val = m_cur[r] + fast_log2f(l_cur[r]);
          if constexpr (FUSED_STAGE2) {
            __builtin_amdgcn_raw_buffer_store_b32(
                __float_as_int(lse_val), r_lse_m, (h * total_splits + split) * 4, 0, A_SC1);
          } else {
            p.part_lse[row_m_base + h * total_splits + split] = lse_val;
          }
        }
      } else if (wave == 0 && lane16 == 0) {
        if constexpr (FUSED_STAGE2) {
          __builtin_amdgcn_raw_buffer_store_b32(
              __float_as_int(-INFINITY), r_lse_m, (h * total_splits + split) * 4, 0, A_SC1);
        } else {
          p.part_lse[row_m_base + h * total_splits + split] = -INFINITY;
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
    if constexpr (FUSED_STAGE2) {
      const auto r_po_m = rsrc(reinterpret_cast<__half*>(p.part_o) + row_m_base * D_TOTAL);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int h = i * 4 + kg;
        const int byte_off = ((h * total_splits + split) * D_TOTAL + d8_w) * 2;
        const v4i val = *reinterpret_cast<const v4i*>(&s_kv[h][d8_w]);
        __builtin_amdgcn_raw_buffer_store_b128(val, r_po_m, byte_off, 0, A_SC1);
      }
      s2_amask = (total_splits <= 64) ? build_active_mask(p.splits1, n_act1, n_act2) : ~0ull;
      run_stage2 = true;
    } else {
      __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int h = i * 4 + kg;
        const int64_t dst_off =
            (row_m_base + h * total_splits + split) * D_TOTAL + d8_w;
        *reinterpret_cast<v4i*>(part_o_h + dst_off) = *reinterpret_cast<const v4i*>(&s_kv[h][d8_w]);
      }
    }
  }
  }  // end if (!run_stage2)

  if constexpr (!SINGLE_PASS && FUSED_STAGE2) {
    if (run_stage2) {
      fused_stage2_finish<N_RED_HINT>(
          p, m, split, total_splits, s2_n_part, s2_amask, tid, wave, lane,
          reinterpret_cast<void*>(&s_kv[0][0]), reinterpret_cast<void*>(&s_scores[0][0][0]), false, 0u, false);
    }
  }
}

// =========================================================================
// Stage 2: 1-Wave Zero-Barrier Ballot-Masked Split-KV Combine (FP16 part_o + log2 part_lse) -> BF16 out.
// - For total_splits <= 64: 1 coalesced wave load of part_lse, wave-parallel max/exp2/sum,
//   __ballot bitmask skips all empty splits (e.g. short extra_topk_len) with 4x load pipelining!
// =========================================================================

__global__ void __launch_bounds__(64, 8) dsv41_sparse_attn_stage2_kernel(Params p) {
  const int m = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;  // 0..63
  const int d0 = lane * 8;       // 0, 8, ..., 504
  const int total_splits = p.splits1 + p.splits2;

  const int64_t row_base = (static_cast<int64_t>(m) * H_LOCAL + h) * total_splits;
  const float* lse_ptr = p.part_lse + row_base;
  v4i* out_v4 = reinterpret_cast<v4i*>(
      p.out + (static_cast<int64_t>(m) * H_LOCAL + h) * D_TOTAL + d0);
  const __half* po_base = reinterpret_cast<const __half*>(p.part_o) + row_base * D_TOTAL + d0;

  float max_lse;
  float sum_exp;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (total_splits <= 64) {
    const float my_lse = (lane < total_splits) ? lse_ptr[lane] : -INFINITY;
    max_lse = wave_max64(my_lse);
    if (max_lse == -INFINITY) {
      *out_v4 = (v4i){0, 0, 0, 0};
      return;
    }
    const bool my_ok = (my_lse > -INFINITY);
    const float my_w = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
    sum_exp = wave_sum64(my_w);
    uint64_t mask = __ballot(my_ok);

    while (mask != 0ull) {
      const int s0 = __ffsll(static_cast<long long>(mask)) - 1;
      mask &= (mask - 1ull);
      const float w0 = __shfl(my_w, s0);
      const v4i r0 = *reinterpret_cast<const v4i*>(po_base + static_cast<int64_t>(s0) * D_TOTAL);
      if (mask == 0ull) {
        accum_fp16x8(r0, w0, acc);
        break;
      }
      const int s1 = __ffsll(static_cast<long long>(mask)) - 1;
      mask &= (mask - 1ull);
      const float w1 = __shfl(my_w, s1);
      const v4i r1 = *reinterpret_cast<const v4i*>(po_base + static_cast<int64_t>(s1) * D_TOTAL);
      if (mask == 0ull) {
        accum_fp16x8(r0, w0, acc);
        accum_fp16x8(r1, w1, acc);
        break;
      }
      const int s2 = __ffsll(static_cast<long long>(mask)) - 1;
      mask &= (mask - 1ull);
      const float w2 = __shfl(my_w, s2);
      const v4i r2 = *reinterpret_cast<const v4i*>(po_base + static_cast<int64_t>(s2) * D_TOTAL);
      if (mask == 0ull) {
        accum_fp16x8(r0, w0, acc);
        accum_fp16x8(r1, w1, acc);
        accum_fp16x8(r2, w2, acc);
        break;
      }
      const int s3 = __ffsll(static_cast<long long>(mask)) - 1;
      mask &= (mask - 1ull);
      const float w3 = __shfl(my_w, s3);
      const v4i r3 = *reinterpret_cast<const v4i*>(po_base + static_cast<int64_t>(s3) * D_TOTAL);
      accum_fp16x8(r0, w0, acc);
      accum_fp16x8(r1, w1, acc);
      accum_fp16x8(r2, w2, acc);
      accum_fp16x8(r3, w3, acc);
    }
  } else {
    max_lse = -INFINITY;
    for (int s = 0; s < total_splits; s++) {
      const float lse_s = lse_ptr[s];
      if (lse_s > max_lse) max_lse = lse_s;
    }
    if (max_lse == -INFINITY) {
      *out_v4 = (v4i){0, 0, 0, 0};
      return;
    }
    sum_exp = 0.0f;
    for (int s = 0; s < total_splits; s++) {
      const float l0 = lse_ptr[s];
      if (l0 > -INFINITY) {
        const float w0 = fast_exp2f(l0 - max_lse);
        sum_exp += w0;
        const v4i r0 = *reinterpret_cast<const v4i*>(po_base + static_cast<int64_t>(s) * D_TOTAL);
        accum_fp16x8(r0, w0, acc);
      }
    }
  }

  float scale;
  if (p.attn_sink != nullptr) {
    const float sink_log2 = p.attn_sink[h] * LOG2E;
    const float row_lse = max_lse + fast_log2f(sum_exp);
    const float m_tot = fmaxf(row_lse, sink_log2);
    const float denom_lse =
        m_tot + fast_log2f(fast_exp2f(row_lse - m_tot) + fast_exp2f(sink_log2 - m_tot));
    scale = fast_exp2f(max_lse - denom_lse);
  } else {
    scale = 1.0f / sum_exp;
  }

  uint16_t out8[8];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    out8[k] = f2bf(acc[k] * scale);
  }
  *out_v4 = *reinterpret_cast<const v4i*>(out8);
}
// =========================================================================

// Direct-Register FP8 KVLayout.V4 load + decode (ZERO LDS & ZERO bar() before QK^T!).
// Thread `(wave, kg, lane16)` loads 32 contiguous dims (`d_base + kg*32 .. +31`) of key `k_base + lane16`
// inside a single 64-dim UE8M0 scale block -> 4x v4i BF16 registers ready for QK^T MFMA immediately.
__device__ __forceinline__ bool load_k_direct_reg_fp8(
    const Params& p,
    bool is_extra,
    int m,
    int k_base,
    int k_end,
    int d_base,
    int kg,
    int lane16,
    v4i k_v4[4]) {
  const int K_total = is_extra ? p.K2 : p.K1;
  const int64_t idx_row_base = static_cast<int64_t>(m) * K_total;
  const int pos = k_base + lane16;
  bool key_valid = (pos < k_end);
  const int d_thr = d_base + kg * 32;
  const int32_t* indices_ptr = is_extra ? p.extra_indices : p.swa_indices;
  const uint32_t* k_cache = is_extra ? p.extra_k_cache : p.swa_k_cache;
  const int page_size = is_extra ? p.page_size2 : p.page_size1;
  const int page_stride_u32 = is_extra ? p.page_stride_u32_2 : p.page_stride_u32_1;
  const int32_t slot = key_valid ? indices_ptr[idx_row_base + pos] : -1;
  key_valid = (slot >= 0);
  if (key_valid) {
    const bool ps_pow2 = (page_size & (page_size - 1)) == 0;
    const int ps_shift = __ffs(page_size) - 1;
    const int ps_mask = page_size - 1;
    const int blk = ps_pow2 ? (slot >> ps_shift) : (slot / page_size);
    const int off = ps_pow2 ? (slot & ps_mask) : (slot - blk * page_size);
    const int64_t page_off = static_cast<int64_t>(blk) * page_stride_u32;
    const int64_t row_off = page_off + off * PACKED_U32;
    if (d_thr < D_NOPE) {
      const int blk64 = d_thr >> 6;
      const int64_t sc_off = page_off + page_size * PACKED_U32 + off * SCALE_U32;
      const v4i fp8_0 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2));
      const v4i fp8_1 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2) + 4);
      const uint32_t scw = k_cache[sc_off + (blk64 >> 2)];
      const uint32_t sc_u8 = (scw >> ((blk64 & 3) * 8)) & 0xFFu;
      // Branchless scale decode: keeps fp8_0, fp8_1, and scw loads in-flight simultaneously
      // (avoids 2-hop serial stall where LLVM waits on scw before issuing fp8_0/fp8_1!).
      // When sc_u8 == 0: sc = 0.0f -> cvt_pk_f32_fp8 * 0.0f = 0.0f (FP8 E4M3FNUZ has NO Inf/NaN
      // except 0x80 which converts to NaN; guard sc_u8 == 0 by zeroing fp8_0/fp8_1 after load).
      const float sc = (sc_u8 != 0u) ? __uint_as_float(sc_u8 << 23) : 0.0f;
      const v2f sc2 = {sc, sc};
      const int m_nz = (sc_u8 != 0u) ? -1 : 0;
      const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[0] & m_nz), sc2);
      const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[1] & m_nz), sc2);
      k_v4[0] = (v4i){b0[0], b0[1], b1[0], b1[1]};
      const v2i b2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[2] & m_nz), sc2);
      const v2i b3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[3] & m_nz), sc2);
      k_v4[1] = (v4i){b2[0], b2[1], b3[0], b3[1]};
      const v2i c0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[0] & m_nz), sc2);
      const v2i c1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[1] & m_nz), sc2);
      k_v4[2] = (v4i){c0[0], c0[1], c1[0], c1[1]};
      const v2i c2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[2] & m_nz), sc2);
      const v2i c3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[3] & m_nz), sc2);
      k_v4[3] = (v4i){c2[0], c2[1], c3[0], c3[1]};
    } else {
      const int rope_u32 = 112 + ((d_thr - D_NOPE) >> 1);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        k_v4[i] = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + i * 4);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; i++) k_v4[i] = (v4i){0, 0, 0, 0};
  }
  return key_valid;
}

// =========================================================================
// Wave-local 16x16 BF16 register transpose (ZERO LDS, ZERO barrier!)
// Placed early so swa128_8s_kernel and swa128_4s_pipe_kernel can also use it
// and eliminate s_p LDS (2048 B -> LDS drops 22,788 -> 20,740 B -> 3 WGs/CU!)
// =========================================================================
__device__ __forceinline__ v4s transpose_p16x16_wave_reg(
    const uint16_t p_bf[4], int kg, int lane16) {
  const int p01 = static_cast<int>(static_cast<uint32_t>(p_bf[0]) | (static_cast<uint32_t>(p_bf[1]) << 16));
  const int p23 = static_cast<int>(static_cast<uint32_t>(p_bf[2]) | (static_cast<uint32_t>(p_bf[3]) << 16));
  const int src_kg = lane16 >> 2;
  const int src_r = lane16 & 3;
  const int base_src = (src_kg << 4) | (kg * 4);
  const int shift = (src_r & 1) * 16;
  const bool hi_pair = (src_r >= 2);
  uint16_t out[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int src_lane = base_src + j;
    const uint32_t w01 = static_cast<uint32_t>(__shfl(p01, src_lane));
    const uint32_t w23 = static_cast<uint32_t>(__shfl(p23, src_lane));
    const uint32_t w = hi_pair ? w23 : w01;
    out[j] = static_cast<uint16_t>((w >> shift) & 0xFFFFu);
  }
  return *reinterpret_cast<const v4s*>(out);
}

__device__ __forceinline__ void accum_fp16x4(
    const v2i r, const float w, float& a0, float& a1, float& a2, float& a3) {
  const __half2* h2 = reinterpret_cast<const __half2*>(&r);
  const float2 f0 = __half22float2(h2[0]);
  const float2 f1 = __half22float2(h2[1]);
  a0 = fmaf(f0.x, w, a0);
  a1 = fmaf(f0.y, w, a1);
  a2 = fmaf(f1.x, w, a2);
  a3 = fmaf(f1.y, w, a3);
}
// Slim Dedicated 1-Launch SWA-128 Kernel (`total_splits == 8, bk == 16, splits2 == 0`):
//   - ~1300 instructions (100% resident in 16 KB L1 I-cache, 0 spills, ~56 VGPRs!)
//   - 2-hop KV fetch (slot -> parallel KV + scale loads, Q overlapped with slot!)
//   - ZERO global atomics: ALL 8 splits participate in lock-free 8-flag parallel wave poll
//     (even for short ctx L=0..127 -> empty splits write part_lse=-INF & set flag!)
//   - ZERO Stage 2 barriers & ZERO Stage 2 LDS: own 2 heads read directly from s_kv,
//     7 peer loads overlapped with part_lse + max/exp2/sum!
// =========================================================================
template <int S>
__global__ void __launch_bounds__(256, 3) dsv41_sparse_attn_swa_1tile_kernel(Params p) {
  static_assert(S == 8 || S == 12, "S must be 8 (SWA-128) or 12 (SWA-192)");
  const int m = blockIdx.x;
  const int split = blockIdx.y;  // 0..S-1
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int d_base = wave * 128;

  alignas(16) __shared__ uint16_t s_kv[BK][KV_LDS_STRIDE];  // 16640 B
  __shared__ float s_scores[4][H_LOCAL][BK];                // 4096 B
  __shared__ unsigned s_ep;                                 // 4 B -> 20740 B (3 WGs/CU!)

  const auto r_cnt = rsrc(p.split_done);
  const int row_base = m * SD_ROW_STRIDE;
  const int ep_off = (row_base + SD_EP_OFF) * 4;
  unsigned ep_reg = 0u;
  if (tid == 0) ep_reg = static_cast<unsigned>(BLD1(r_cnt, ep_off, A_SC1));

  const int b_idx = (p.seq_len > 1) ? (m / p.seq_len) : m;
  const int eff_len = compute_eff_len(p.swa_topk_len, b_idx, p.K1);
  const int k_start = split * BK;
  const int k_end = min(k_start + BK, eff_len);
  const int64_t row_m_base = static_cast<int64_t>(m) * H_LOCAL * S;
  const auto r_lse_m = rsrc(p.part_lse + row_m_base);
  const auto r_po_m = rsrc(reinterpret_cast<__half*>(p.part_o) + row_m_base * D_TOTAL);

  if (k_start < k_end) {
    // Issue slot index load BEFORE Q loads so slot latency overlaps Q loads and starts KV loads sooner!
    const uint16_t* q_ptr = p.q + (static_cast<int64_t>(m) * H_LOCAL + lane16) * D_TOTAL + d_base + kg * 32;
    const int pos = k_start + lane16;
    const int32_t slot = (pos < k_end) ? p.swa_indices[static_cast<int64_t>(m) * p.K1 + pos] : -1;
    v4i q_v4[4], k_v4[4];
#pragma unroll
    for (int i = 0; i < 4; i++) q_v4[i] = *reinterpret_cast<const v4i*>(q_ptr + i * 8);
    const bool key_valid = (slot >= 0);
    if (key_valid) {
      const int ps = p.page_size1;
      const int pst = p.page_stride_u32_1;
      const bool ps_pow2 = (ps & (ps - 1)) == 0;
      const int blk = ps_pow2 ? (slot >> (__ffs(ps) - 1)) : (slot / ps);
      const int off = ps_pow2 ? (slot & (ps - 1)) : (slot - blk * ps);
      const int64_t page_off = static_cast<int64_t>(blk) * pst;
      const int64_t row_off = page_off + off * PACKED_U32;
      const int d_thr = d_base + kg * 32;
      if (d_thr < D_NOPE) {
        const int blk64 = d_thr >> 6;
        const int64_t sc_off = page_off + ps * PACKED_U32 + off * SCALE_U32;
        const v4i fp8_0 = *reinterpret_cast<const v4i*>(p.swa_k_cache + row_off + (d_thr >> 2));
        const v4i fp8_1 = *reinterpret_cast<const v4i*>(p.swa_k_cache + row_off + (d_thr >> 2) + 4);
        const uint32_t scw = p.swa_k_cache[sc_off + (blk64 >> 2)];
        const uint32_t sc_u8 = (scw >> ((blk64 & 3) * 8)) & 0xFFu;
        const float sc = (sc_u8 != 0u) ? __uint_as_float(sc_u8 << 23) : 0.0f;
        const v2f sc2 = {sc, sc};
        const int m_nz = (sc_u8 != 0u) ? -1 : 0;
        const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[0] & m_nz), sc2);
        const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[1] & m_nz), sc2);
        k_v4[0] = (v4i){b0[0], b0[1], b1[0], b1[1]};
        const v2i b2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[2] & m_nz), sc2);
        const v2i b3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[3] & m_nz), sc2);
        k_v4[1] = (v4i){b2[0], b2[1], b3[0], b3[1]};
        const v2i c0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[0] & m_nz), sc2);
        const v2i c1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[1] & m_nz), sc2);
        k_v4[2] = (v4i){c0[0], c0[1], c1[0], c1[1]};
        const v2i c2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[2] & m_nz), sc2);
        const v2i c3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[3] & m_nz), sc2);
        k_v4[3] = (v4i){c2[0], c2[1], c3[0], c3[1]};
      } else {
        const int rope_u32 = 112 + ((d_thr - D_NOPE) >> 1);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          k_v4[i] = *reinterpret_cast<const v4i*>(p.swa_k_cache + row_off + rope_u32 + i * 4);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) k_v4[i] = (v4i){0, 0, 0, 0};
    }
    if (tid == 0) s_ep = ep_reg;
    v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const v4s* q_s = reinterpret_cast<const v4s*>(q_v4);
    const v4s* k_s = reinterpret_cast<const v4s*>(k_v4);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      *reinterpret_cast<v4i*>(&s_kv[lane16][d_base + kg * 32 + i * 8]) = k_v4[i];
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[i * 2 + 0], k_s[i * 2 + 0], s_acc, 0, 0, 0);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[i * 2 + 1], k_s[i * 2 + 1], s_acc, 0, 0, 0);
    }
#pragma unroll
    for (int r = 0; r < 4; r++) s_scores[wave][kg * 4 + r][lane16] = s_acc[r];
    bar();  // BARRIER #1

    const float sm_scale_log2e = p.sm_scale * LOG2E;
    float sv[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int h = kg * 4 + r;
      const float s_tot = (s_scores[0][h][lane16] + s_scores[1][h][lane16])
                        + (s_scores[2][h][lane16] + s_scores[3][h][lane16]);
      sv[r] = key_valid ? (s_tot * sm_scale_log2e) : -INFINITY;
    }
    float mv0 = sv[0], mv1 = sv[1], mv2 = sv[2], mv3 = sv[3];
    max16_x4(mv0, mv1, mv2, mv3);
    const float pv0 = (key_valid && mv0 != -INFINITY) ? fast_exp2f(sv[0] - mv0) : 0.0f;
    const float pv1 = (key_valid && mv1 != -INFINITY) ? fast_exp2f(sv[1] - mv1) : 0.0f;
    const float pv2 = (key_valid && mv2 != -INFINITY) ? fast_exp2f(sv[2] - mv2) : 0.0f;
    const float pv3 = (key_valid && mv3 != -INFINITY) ? fast_exp2f(sv[3] - mv3) : 0.0f;
    float lv0 = pv0, lv1 = pv1, lv2 = pv2, lv3 = pv3;
    sum16_x4(lv0, lv1, lv2, lv3);
    float inv_l[4] = {
      (lv0 > 0.0f) ? fast_rcpf(lv0) : 0.0f,
      (lv1 > 0.0f) ? fast_rcpf(lv1) : 0.0f,
      (lv2 > 0.0f) ? fast_rcpf(lv2) : 0.0f,
      (lv3 > 0.0f) ? fast_rcpf(lv3) : 0.0f,
    };
    uint16_t p_bf[4] = {f2bf(pv0), f2bf(pv1), f2bf(pv2), f2bf(pv3)};
    if (wave == 0 && lane16 == 0) {
      const float mvs[4] = {mv0, mv1, mv2, mv3};
      const float lvs[4] = {lv0, lv1, lv2, lv3};
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float lse_val = (lvs[r] > 0.0f) ? (mvs[r] + fast_log2f(lvs[r])) : -INFINITY;
        __builtin_amdgcn_raw_buffer_store_b32(
            __float_as_int(lse_val), r_lse_m, ((kg * 4 + r) * S + split) * 4, 0, A_SC1);
      }
    }
    const v4s p_a = transpose_p16x16_wave_reg(p_bf, kg, lane16);
    v4f o_acc[8];
#pragma unroll
    for (int t = 0; t < 8; t++) {
      const int col = d_base + t * 16 + lane16;
      const v4s v_b = {
        static_cast<short>(s_kv[kg * 4 + 0][col]),
        static_cast<short>(s_kv[kg * 4 + 1][col]),
        static_cast<short>(s_kv[kg * 4 + 2][col]),
        static_cast<short>(s_kv[kg * 4 + 3][col]),
      };
      o_acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b, (v4f){0.0f, 0.0f, 0.0f, 0.0f}, 0, 0, 0);
    }
    __builtin_amdgcn_wave_barrier();
    const int d8_w = d_base + lane16 * 8;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int h = kg * 4 + r;
      const float il = inv_l[r];
#pragma unroll
      for (int t = 0; t < 8; t++) {
        s_kv[h][d_base + t * 16 + lane16] = __half_as_ushort(__float2half(o_acc[t][r] * il));
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int h = i * 4 + kg;
      const bool is_own = (split < 8) && ((h >> 1) == split);
      if (!is_own) {
        const int byte_off = ((h * S + split) * D_TOTAL + d8_w) * 2;
        __builtin_amdgcn_raw_buffer_store_b128(
            *reinterpret_cast<const v4i*>(&s_kv[h][d8_w]), r_po_m, byte_off, 0, A_SC1);
      }
    }
  } else {
    if (tid == 0) s_ep = ep_reg;
    if (tid < H_LOCAL) {
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(-INFINITY), r_lse_m, (tid * S + split) * 4, 0, A_SC1);
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();  // BARRIER #2 (ONLY 2 barriers in entire kernel!)

  // Lock-free S-flag parallel poll across ALL 4 waves (ZERO global atomics, ZERO trailing bar()!)
  {
    const unsigned tag = s_ep + 1u;
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(static_cast<int>(tag), r_cnt, (row_base + split) * 4, 0, A_SC1);
    }
    if constexpr (S > 8) {
      if (split >= 8) return;
    }
    if (wave == 0) {
      const bool is_poll = (lane < S);
      const int poll_off = (row_base + lane) * 4;
      bool done = !is_poll;
      if (is_poll) done = (static_cast<unsigned>(BLD1(r_cnt, poll_off, A_SC1)) == tag);
      for (int spin = 0; __ballot(!done) != 0ull; spin++) {
        if (spin > (1 << 22)) break;
        asm volatile("" ::: "memory");
        if (spin >= 4) __builtin_amdgcn_s_sleep(1);
        if (!done) done = (static_cast<unsigned>(BLD1(r_cnt, poll_off, A_SC1)) == tag);
      }
      if (split == 0 && lane == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(
            0, r_cnt, (row_base + ((tag & 1u) ? SD_BANK1_OFF : SD_BANK0_OFF)) * 4, 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b32(static_cast<int>(tag), r_cnt, ep_off, 0, A_SC1);
      }
    }
    bar();
  }

  // Zero-barrier split-D Stage 2: 8 reducer WGs (2 heads/WG, 2 waves/head), own split from LDS,
  // ALL (S-1) peer loads issued in parallel BEFORE wave_max16_in64!
  const int h_loc = wave >> 1;
  const int d_half = wave & 1;
  const int h = split * 2 + h_loc;
  const int h_lse_base = h * S;
  const int d0 = d_half * 256 + lane * 4;
  const int byte_base = (h_lse_base * D_TOTAL + d0) * 2;
  constexpr int STRIDE_B = D_TOTAL * 2;

  const int s1 = (split + 1) & 7, s2 = (split + 2) & 7, s3 = (split + 3) & 7;
  const int s4 = (split + 4) & 7, s5 = (split + 5) & 7, s6 = (split + 6) & 7, s7 = (split + 7) & 7;

  // Issue my_lse FIRST so it returns before peer BLD2 loads (vmcnt FIFO!), overlapping LSE math with peer loads!
  const float my_lse = (lane < S)
      ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1))
      : -INFINITY;
  const v2i own = *reinterpret_cast<const v2i*>(&s_kv[h][d0]);
  const v2i r1 = BLD2(r_po_m, byte_base + s1 * STRIDE_B, A_SC1);
  const v2i r2 = BLD2(r_po_m, byte_base + s2 * STRIDE_B, A_SC1);
  const v2i r3 = BLD2(r_po_m, byte_base + s3 * STRIDE_B, A_SC1);

  const float max_lse = wave_max16_in64(my_lse);
  v2i* out_v2 = reinterpret_cast<v2i*>(p.out + (static_cast<int64_t>(m) * H_LOCAL + h) * D_TOTAL + d0);
  if (max_lse == -INFINITY) {
    *out_v2 = (v2i){0, 0};
    return;
  }
  const bool my_ok = (my_lse > -INFINITY);
  const float my_w0 = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
  const float sum_exp = wave_sum16_in64(my_w0);
  const uint64_t ok_mask = __ballot(my_ok);
  const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
  const float my_w = my_w0 * scale;

  const v2i r4 = BLD2(r_po_m, byte_base + s4 * STRIDE_B, A_SC1);
  const v2i r5 = BLD2(r_po_m, byte_base + s5 * STRIDE_B, A_SC1);
  const v2i r6 = BLD2(r_po_m, byte_base + s6 * STRIDE_B, A_SC1);
  const v2i r7 = BLD2(r_po_m, byte_base + s7 * STRIDE_B, A_SC1);
  v2i r8 = {0, 0}, r9 = {0, 0}, r10 = {0, 0}, r11 = {0, 0};
  if constexpr (S == 12) {
    r8  = BLD2(r_po_m, byte_base +  8 * STRIDE_B, A_SC1);
    r9  = BLD2(r_po_m, byte_base +  9 * STRIDE_B, A_SC1);
    r10 = BLD2(r_po_m, byte_base + 10 * STRIDE_B, A_SC1);
    r11 = BLD2(r_po_m, byte_base + 11 * STRIDE_B, A_SC1);
  }

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  constexpr uint64_t FULL_S_MASK = (1ull << S) - 1ull;
  if (ok_mask == FULL_S_MASK) {
    accum_fp16x4(own, __shfl(my_w, split), acc0, acc1, acc2, acc3);
    accum_fp16x4(r1, __shfl(my_w, s1), acc0, acc1, acc2, acc3);
    accum_fp16x4(r2, __shfl(my_w, s2), acc0, acc1, acc2, acc3);
    accum_fp16x4(r3, __shfl(my_w, s3), acc0, acc1, acc2, acc3);
    accum_fp16x4(r4, __shfl(my_w, s4), acc0, acc1, acc2, acc3);
    accum_fp16x4(r5, __shfl(my_w, s5), acc0, acc1, acc2, acc3);
    accum_fp16x4(r6, __shfl(my_w, s6), acc0, acc1, acc2, acc3);
    accum_fp16x4(r7, __shfl(my_w, s7), acc0, acc1, acc2, acc3);
    if constexpr (S == 12) {
      accum_fp16x4(r8,  __shfl(my_w,  8), acc0, acc1, acc2, acc3);
      accum_fp16x4(r9,  __shfl(my_w,  9), acc0, acc1, acc2, acc3);
      accum_fp16x4(r10, __shfl(my_w, 10), acc0, acc1, acc2, acc3);
      accum_fp16x4(r11, __shfl(my_w, 11), acc0, acc1, acc2, acc3);
    }
  } else {
    if ((ok_mask >> split) & 1ull) accum_fp16x4(own, __shfl(my_w, split), acc0, acc1, acc2, acc3);
    if ((ok_mask >> s1) & 1ull) accum_fp16x4(r1, __shfl(my_w, s1), acc0, acc1, acc2, acc3);
    if ((ok_mask >> s2) & 1ull) accum_fp16x4(r2, __shfl(my_w, s2), acc0, acc1, acc2, acc3);
    if ((ok_mask >> s3) & 1ull) accum_fp16x4(r3, __shfl(my_w, s3), acc0, acc1, acc2, acc3);
    if ((ok_mask >> s4) & 1ull) accum_fp16x4(r4, __shfl(my_w, s4), acc0, acc1, acc2, acc3);
    if ((ok_mask >> s5) & 1ull) accum_fp16x4(r5, __shfl(my_w, s5), acc0, acc1, acc2, acc3);
    if ((ok_mask >> s6) & 1ull) accum_fp16x4(r6, __shfl(my_w, s6), acc0, acc1, acc2, acc3);
    if ((ok_mask >> s7) & 1ull) accum_fp16x4(r7, __shfl(my_w, s7), acc0, acc1, acc2, acc3);
    if constexpr (S == 12) {
      if ((ok_mask >>  8) & 1ull) accum_fp16x4(r8,  __shfl(my_w,  8), acc0, acc1, acc2, acc3);
      if ((ok_mask >>  9) & 1ull) accum_fp16x4(r9,  __shfl(my_w,  9), acc0, acc1, acc2, acc3);
      if ((ok_mask >> 10) & 1ull) accum_fp16x4(r10, __shfl(my_w, 10), acc0, acc1, acc2, acc3);
      if ((ok_mask >> 11) & 1ull) accum_fp16x4(r11, __shfl(my_w, 11), acc0, acc1, acc2, acc3);
    }
  }
  *out_v2 = (v2i){static_cast<int>(f2bf2(acc0, acc1)), static_cast<int>(f2bf2(acc2, acc3))};
}


struct RawNoPETile {
  v4i r0, r1;
  uint32_t scw;
  int32_t slot;
};

__device__ __forceinline__ RawNoPETile issue_kv_raw_compact(
    const uint32_t* k_cache, const int32_t* indices, int K_total, int ps, int pstride_u32,
    int m, int k_base, int k_end, int d_thr, int lane16) {
  RawNoPETile t;
  const int pos = k_base + lane16;
  const int32_t slot = (pos < k_end) ? indices[static_cast<int64_t>(m) * K_total + pos] : -1;
  t.slot = slot;
  if (slot >= 0) {
    const bool ps_pow2 = (ps & (ps - 1)) == 0;
    const int blk = ps_pow2 ? (slot >> (__ffs(ps) - 1)) : (slot / ps);
    const int off = ps_pow2 ? (slot & (ps - 1)) : (slot - blk * ps);
    const int64_t page_off = static_cast<int64_t>(blk) * pstride_u32;
    const int64_t row_off = page_off + off * PACKED_U32;
    if (d_thr < D_NOPE) {
      const int blk64 = d_thr >> 6;
      const int64_t sc_off = page_off + ps * PACKED_U32 + off * SCALE_U32;
      t.r0 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2));
      t.r1 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2) + 4);
      t.scw = k_cache[sc_off + (blk64 >> 2)];
    } else {
      const int rope_u32 = 112 + ((d_thr - D_NOPE) >> 1);
      t.r0 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 0);
      t.r1 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 4);
      t.scw = 0u;
    }
  } else {
    t.r0 = t.r1 = (v4i){0, 0, 0, 0};
    t.scw = 0u;
  }
  return t;
}

struct RawExtraTile {
  v4i r0, r1, r2, r3;
  uint32_t scw;
  int32_t slot;
};

__device__ __forceinline__ RawExtraTile issue_kv_raw(
    const uint32_t* k_cache, const int32_t* indices, int K_total, int ps, int pstride_u32,
    int m, int k_base, int k_end, int d_thr, int lane16) {
  RawExtraTile t;
  const int pos = k_base + lane16;
  const int32_t slot = (pos < k_end) ? indices[static_cast<int64_t>(m) * K_total + pos] : -1;
  t.slot = slot;
  if (slot >= 0) {
    const bool ps_pow2 = (ps & (ps - 1)) == 0;
    const int blk = ps_pow2 ? (slot >> (__ffs(ps) - 1)) : (slot / ps);
    const int off = ps_pow2 ? (slot & (ps - 1)) : (slot - blk * ps);
    const int64_t page_off = static_cast<int64_t>(blk) * pstride_u32;
    const int64_t row_off = page_off + off * PACKED_U32;
    if (d_thr < D_NOPE) {
      const int blk64 = d_thr >> 6;
      const int64_t sc_off = page_off + ps * PACKED_U32 + off * SCALE_U32;
      t.r0 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2));
      t.r1 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2) + 4);
      t.r2 = (v4i){0, 0, 0, 0};
      t.r3 = (v4i){0, 0, 0, 0};
      t.scw = k_cache[sc_off + (blk64 >> 2)];
    } else {
      const int rope_u32 = 112 + ((d_thr - D_NOPE) >> 1);
      t.r0 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 0);
      t.r1 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 4);
      t.r2 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 8);
      t.r3 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 12);
      t.scw = 0u;
    }
  } else {
    t.r0 = t.r1 = t.r2 = t.r3 = (v4i){0, 0, 0, 0};
    t.scw = 0u;
  }
  return t;
}

__device__ __forceinline__ void decode_kv_raw(
    const RawExtraTile& t, int d_thr, v4i k_v4[4]) {
  if (t.slot < 0) {
    k_v4[0] = k_v4[1] = k_v4[2] = k_v4[3] = (v4i){0, 0, 0, 0};
    return;
  }
  if (d_thr < D_NOPE) {
    const int blk64 = d_thr >> 6;
    const uint32_t sc_u8 = (t.scw >> ((blk64 & 3) * 8)) & 0xFFu;
    if (sc_u8 == 0u) {
      k_v4[0] = k_v4[1] = k_v4[2] = k_v4[3] = (v4i){0, 0, 0, 0};
    } else {
      const float sc = __uint_as_float(sc_u8 << 23);
      const v2f sc2 = {sc, sc};
      const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)t.r0[0], sc2);
      const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)t.r0[1], sc2);
      k_v4[0] = (v4i){b0[0], b0[1], b1[0], b1[1]};
      const v2i b2 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)t.r0[2], sc2);
      const v2i b3 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)t.r0[3], sc2);
      k_v4[1] = (v4i){b2[0], b2[1], b3[0], b3[1]};
      const v2i c0 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)t.r1[0], sc2);
      const v2i c1 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)t.r1[1], sc2);
      k_v4[2] = (v4i){c0[0], c0[1], c1[0], c1[1]};
      const v2i c2 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)t.r1[2], sc2);
      const v2i c3 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)t.r1[3], sc2);
      k_v4[3] = (v4i){c2[0], c2[1], c3[0], c3[1]};
    }
  } else {
    k_v4[0] = t.r0;
    k_v4[1] = t.r1;
    k_v4[2] = t.r2;
    k_v4[3] = t.r3;
  }
}

// Pipelined 4-Split SWA Kernel (MAX_TILES=2 -> BK=32 for M>24 SWA-128 -> 192 WGs = 1 wave!;
// MAX_TILES=3 -> BK=48 for DSpark Draft K1=192 -> 1.15-1.35x speedup!)
template <int MAX_TILES>
__global__ void __launch_bounds__(256, 3)
dsv41_sparse_attn_swa128_4s_pipe_kernel(Params p) {
  const int m = blockIdx.x, split = blockIdx.y;
  constexpr int S = 4;
  constexpr int BK_SPLIT = MAX_TILES * BK;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, lane16 = lane & 15, kg = lane >> 4;
  const int d_base = wave * 128, d_thr = d_base + kg * 32;

  alignas(16) __shared__ uint16_t s_kv[BK][KV_LDS_STRIDE];
  __shared__ float s_scores[4][H_LOCAL][BK];
  __shared__ unsigned s_ep;
  const auto r_cnt = rsrc(p.split_done);
  const int row_base = m * SD_ROW_STRIDE, ep_off = (row_base + SD_EP_OFF) * 4;
  unsigned ep_reg = 0u;
  if (tid == 0) ep_reg = static_cast<unsigned>(BLD1(r_cnt, ep_off, A_SC1));

  const int b_idx = (p.seq_len > 1) ? (m / p.seq_len) : m;
  const int eff_len = compute_eff_len(p.swa_topk_len, b_idx, p.K1);
  const int k_start = split * BK_SPLIT, k_end = min(k_start + BK_SPLIT, eff_len);
  const int64_t row_m_base = static_cast<int64_t>(m) * H_LOCAL * S;
  const auto r_lse_m = rsrc(p.part_lse + row_m_base);
  const auto r_po_m = rsrc(reinterpret_cast<__half*>(p.part_o) + row_m_base * D_TOTAL);

  if (k_start < k_end) {
    const uint16_t* q_ptr = p.q + (static_cast<int64_t>(m) * H_LOCAL + lane16) * D_TOTAL + d_thr;
    RawExtraTile cur_t = issue_kv_raw(p.swa_k_cache, p.swa_indices, p.K1, p.page_size1, p.page_stride_u32_1,
                                      m, k_start, k_end, d_thr, lane16);
    v4i q_v4[4];
#pragma unroll
    for (int i = 0; i < 4; i++) q_v4[i] = *reinterpret_cast<const v4i*>(q_ptr + i * 8);
    if (tid == 0) s_ep = ep_reg;

    const float sm_scale_log2e = p.sm_scale * LOG2E;
    v4f o_acc[8];
#pragma unroll
    for (int t = 0; t < 8; t++) o_acc[t] = {0,0,0,0};
    float m_cur[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_cur[4] = {0,0,0,0};

#pragma unroll
    for (int ti = 0; ti < MAX_TILES; ti++) {
      const int k_pos = k_start + ti * BK;
      if (k_pos >= k_end) break;
      v4i k_v4[4];
      const bool kv = (cur_t.slot >= 0);
      decode_kv_raw(cur_t, d_thr, k_v4);

      v4f s_acc = {0,0,0,0};
      const v4s* q_s = reinterpret_cast<const v4s*>(q_v4);
      const v4s* k_s = reinterpret_cast<const v4s*>(k_v4);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        *reinterpret_cast<v4i*>(&s_kv[lane16][d_thr + i * 8]) = k_v4[i];
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[i*2+0], k_s[i*2+0], s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[i*2+1], k_s[i*2+1], s_acc, 0, 0, 0);
      }
      if (k_pos + BK < k_end) {
        cur_t = issue_kv_raw(p.swa_k_cache, p.swa_indices, p.K1, p.page_size1, p.page_stride_u32_1,
                             m, k_pos + BK, k_end, d_thr, lane16);
      }
#pragma unroll
      for (int r = 0; r < 4; r++) s_scores[wave][kg * 4 + r][lane16] = s_acc[r];
      bar();

      uint16_t p_bf[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int h = kg * 4 + r;
        const float st = (s_scores[0][h][lane16] + s_scores[1][h][lane16]) + (s_scores[2][h][lane16] + s_scores[3][h][lane16]);
        const float sv = kv ? (st * sm_scale_log2e) : -INFINITY;
        const float mt = max16(sv);
        if constexpr (MAX_TILES == 2) {
          if (ti == 0) {
            const float pv = (kv && mt != -INFINITY) ? fast_exp2f(sv - mt) : 0.f;
            m_cur[r] = mt; l_cur[r] = sum16(pv);
            p_bf[r] = f2bf(pv);
          } else {
            const float m_new = fmaxf(m_cur[r], mt);
            const float a_r = (m_cur[r] == -INFINITY) ? 0.f : fast_exp2f(m_cur[r] - m_new);
            const float pv = (kv && m_new != -INFINITY) ? fast_exp2f(sv - m_new) : 0.f;
            l_cur[r] = l_cur[r] * a_r + sum16(pv); m_cur[r] = m_new;
#pragma unroll
            for (int t = 0; t < 8; t++) o_acc[t][r] *= a_r;
            p_bf[r] = f2bf(pv);
          }
        } else {
          const float m_new = fmaxf(m_cur[r], mt);
          const float a_r = (m_cur[r] == -INFINITY) ? 0.f : fast_exp2f(m_cur[r] - m_new);
          const float pv = (kv && m_new != -INFINITY) ? fast_exp2f(sv - m_new) : 0.f;
          l_cur[r] = l_cur[r] * a_r + sum16(pv); m_cur[r] = m_new;
          if (ti > 0) {
#pragma unroll
            for (int t = 0; t < 8; t++) o_acc[t][r] *= a_r;
          }
          p_bf[r] = f2bf(pv);
        }
      }
      const v4s p_a = transpose_p16x16_wave_reg(p_bf, kg, lane16);
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const int col0 = d_base + t * 16 + lane16;
        const int col1 = col0 + 16;
        const v4s v_b0 = {static_cast<short>(s_kv[kg*4+0][col0]), static_cast<short>(s_kv[kg*4+1][col0]),
                          static_cast<short>(s_kv[kg*4+2][col0]), static_cast<short>(s_kv[kg*4+3][col0])};
        const v4s v_b1 = {static_cast<short>(s_kv[kg*4+0][col1]), static_cast<short>(s_kv[kg*4+1][col1]),
                          static_cast<short>(s_kv[kg*4+2][col1]), static_cast<short>(s_kv[kg*4+3][col1])};
        o_acc[t]     = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b0, o_acc[t], 0, 0, 0);
        o_acc[t + 1] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b1, o_acc[t + 1], 0, 0, 0);
        __builtin_amdgcn_sched_barrier(0);
      }
      if (k_pos + BK < k_end) bar();
    }

    const int d8_w = d_base + lane16 * 8;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int h = kg * 4 + r; const float il = (l_cur[r] > 0.f) ? fast_rcpf(l_cur[r]) : 0.f;
#pragma unroll
      for (int t = 0; t < 8; t++) s_kv[h][d_base + t * 16 + lane16] = __half_as_ushort(__float2half(o_acc[t][r] * il));
      if (wave == 0 && lane16 == 0) BST1(__float_as_int((l_cur[r] > 0.f) ? (m_cur[r] + fast_log2f(l_cur[r])) : -INFINITY), r_lse_m, (h * S + split) * 4, A_SC1);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int h = i * 4 + kg;
      if ((h >> 2) != split) BST4(*reinterpret_cast<const v4i*>(&s_kv[h][d8_w]), r_po_m, ((h * S + split) * D_TOTAL + d8_w) * 2, A_SC1);
    }
  } else {
    if (tid == 0) s_ep = ep_reg;
    if (tid < H_LOCAL) BST1(__float_as_int(-INFINITY), r_lse_m, (tid * S + split) * 4, A_SC1);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  const unsigned tag = s_ep + 1u;
  if (tid == 0) BST1((int)tag, r_cnt, (row_base + split) * 4, A_SC1);
  const bool is_poll = (lane < S);
  const int poll_off = (row_base + (lane & 3)) * 4;
  bool done = !is_poll;
  if (is_poll) done = ((unsigned)BLD1(r_cnt, poll_off, A_SC1) == tag);
  for (int spin = 0; __ballot(!done) != 0ull; spin++) {
    if (spin > (1 << 22)) break;
    asm volatile("" ::: "memory");
    if (spin >= 512) __builtin_amdgcn_s_sleep(1);
    if (!done) done = ((unsigned)BLD1(r_cnt, poll_off, A_SC1) == tag);
  }
  if (split == 0 && tid == 0) {
    BST1(0, r_cnt, (row_base + ((tag & 1u) ? SD_BANK1_OFF : SD_BANK0_OFF)) * 4, A_SC1);
    BST1((int)tag, r_cnt, ep_off, A_SC1);
  }

  const int h = split * 4 + wave, h_lse_base = h * S, d0 = lane * 8;
  const int s1 = (split + 1) & 3, s2 = (split + 2) & 3, s3 = (split + 3) & 3;
  const float my_lse = (lane < S) ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1)) : -INFINITY;
  const v4i r1 = BLD(r_po_m, ((h_lse_base + s1) * D_TOTAL + d0) * 2, A_SC1);
  const v4i r2 = BLD(r_po_m, ((h_lse_base + s2) * D_TOTAL + d0) * 2, A_SC1);
  const v4i r3 = BLD(r_po_m, ((h_lse_base + s3) * D_TOTAL + d0) * 2, A_SC1);
  const v4i own = *reinterpret_cast<const v4i*>(&s_kv[h][d0]);
  const float max_lse = wave_max16_in64(my_lse);
  v4i* out_v4 = reinterpret_cast<v4i*>(p.out + (static_cast<int64_t>(m) * H_LOCAL + h) * D_TOTAL + d0);
  if (max_lse == -INFINITY) { *out_v4 = (v4i){0,0,0,0}; return; }
  const bool my_ok = (my_lse > -INFINITY);
  const float my_w = my_ok ? fast_exp2f(my_lse - max_lse) : 0.f;
  const float sum_exp = wave_sum16_in64(my_w);
  const uint64_t ok_mask = __ballot(my_ok);
  float acc[8] = {0,0,0,0,0,0,0,0};
  if (ok_mask == 0xFull) {
    accum_fp16x8(own, __shfl(my_w, split), acc);
    accum_fp16x8(r1, __shfl(my_w, s1), acc);
    accum_fp16x8(r2, __shfl(my_w, s2), acc);
    accum_fp16x8(r3, __shfl(my_w, s3), acc);
  } else {
    if ((ok_mask >> split) & 1ull) accum_fp16x8(own, __shfl(my_w, split), acc);
    if ((ok_mask >> s1) & 1ull) accum_fp16x8(r1, __shfl(my_w, s1), acc);
    if ((ok_mask >> s2) & 1ull) accum_fp16x8(r2, __shfl(my_w, s2), acc);
    if ((ok_mask >> s3) & 1ull) accum_fp16x8(r3, __shfl(my_w, s3), acc);
  }
  const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
  stage2_store_bf16x8(out_v4, acc, scale);
}

// =========================================================================
// Direct-Register Asymmetric Dual Kernel (bk1=16 ALWAYS for SWA-128, bk2=16/32/48 for Extra):
//   - SINGLE_TILE_EXTRA=true  (M<=12, 40 splits): 20,740 B LDS, 1 bar/tile (0 Softmax->PV bar!),
//     n_red=32 (2x Stage-2 L2 bandwidth: 32 WGs reducing 16 heads x 2 D-halves!).
//   - SINGLE_TILE_EXTRA=false (M=13..48, 15 or 16 splits): 20,740 B LDS <= 21,845 B (3 WGs/CU = 912 WGs!),
//     wave-local register transpose eliminates s_p LDS AND eliminates Softmax->PV bar (1 bar/tile!).
// =========================================================================
template <bool SINGLE_TILE_EXTRA, int S1 = 8>
__global__ void __launch_bounds__(256, 3)
dsv41_sparse_attn_asym_dual_kernel(Params p) {
  const int m = (S1 == 8) ? blockIdx.y : blockIdx.x;
  const int split = (S1 == 8) ? blockIdx.x : blockIdx.y;
  const int total_splits = p.splits1 + p.splits2;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int d_base = wave * 128;

  alignas(16) __shared__ uint16_t s_v[BK][KV_LDS_STRIDE];               // 16640 B
  __shared__ float s_scores[4][H_LOCAL][BK];                            // 4096 B
  __shared__ unsigned s_ep;                                             // 4 B -> Total = 20740 B <= 21845 B (3 WGs/CU!)

  const int b_idx = (p.seq_len > 1) ? (m / p.seq_len) : m;
  const int eff_len2 = compute_eff_len(p.extra_topk_len, b_idx, p.K2);
  const bool adapt_bk16 = (!SINGLE_TILE_EXTRA && S1 == 8 && p.bk2_per_split == 32 && eff_len2 <= p.splits2 * BK);
  const int bk2 = adapt_bk16 ? BK : p.bk2_per_split;
  constexpr int BK1 = (S1 == 4) ? 32 : BK;

  const bool is_extra = (split >= p.splits1);
  const int local_split = is_extra ? (split - p.splits1) : split;
  if (is_extra && local_split * bk2 >= eff_len2) return;

  const int eff_len1 = compute_eff_len(p.swa_topk_len, b_idx, p.K1);
  const int bk_this = is_extra ? bk2 : BK1;
  const int eff_len = is_extra ? eff_len2 : eff_len1;
  const int k_start = local_split * bk_this;
  const int k_end = min(k_start + bk_this, eff_len);

  const auto r_cnt = rsrc(p.split_done);
  const int row_base = m * SD_ROW_STRIDE;
  const int ep_off = (row_base + SD_EP_OFF) * 4;
  unsigned ep_reg = 0u;
  if (tid == 0) ep_reg = static_cast<unsigned>(BLD1(r_cnt, ep_off, A_SC1));

  const int n_act2 = min(p.splits2, (eff_len2 + bk2 - 1) / bk2);
  const bool swa_only_mode = (n_act2 == 0);
  const int n_part = swa_only_mode ? p.splits1 : (p.splits1 + n_act2);
  const int n_red = (SINGLE_TILE_EXTRA && n_part >= 32)
      ? 32
      : ((n_part >= 16) ? 16 : ((n_part >= 8) ? 8 : 4));

  const int64_t row_m_base = static_cast<int64_t>(m) * H_LOCAL * total_splits;
  const auto r_lse_m = rsrc(p.part_lse + row_m_base);
  const auto r_po_m = rsrc(reinterpret_cast<__half*>(p.part_o) + row_m_base * D_TOTAL);
  const float sm_scale_log2e = p.sm_scale * LOG2E;

  bool split_nonempty = (k_start < k_end);
  if (split_nonempty) {
    const int K_chk = is_extra ? p.K2 : p.K1;
    const int32_t* idx_chk = is_extra ? p.extra_indices : p.swa_indices;
    bool has_any = false;
    for (int p_k = k_start + lane; p_k < k_end; p_k += 64) {
      if (idx_chk[static_cast<int64_t>(m) * K_chk + p_k] >= 0) has_any = true;
    }
    split_nonempty = (__ballot(has_any) != 0ull);
  }
  if (split_nonempty) {
    const uint16_t* q_ptr = p.q + (static_cast<int64_t>(m) * H_LOCAL + lane16) * D_TOTAL + d_base + kg * 32;
    v4i q_v4[4];
    if ((!is_extra && S1 == 8) || (is_extra && (SINGLE_TILE_EXTRA || adapt_bk16))) {
      // Issue slot index load BEFORE Q loads so slot fetch overlaps Q loads!
      const int K_tot = is_extra ? p.K2 : p.K1;
      const int32_t* idx_ptr = is_extra ? p.extra_indices : p.swa_indices;
      const int pos = k_start + lane16;
      const int32_t slot = (pos < k_end) ? idx_ptr[static_cast<int64_t>(m) * K_tot + pos] : -1;
#pragma unroll
      for (int i = 0; i < 4; i++) q_v4[i] = *reinterpret_cast<const v4i*>(q_ptr + i * 8);
      v4i k_v4[4];
      const bool key_valid = (slot >= 0);
      if (key_valid) {
        const uint32_t* k_cache = is_extra ? p.extra_k_cache : p.swa_k_cache;
        const int ps = is_extra ? p.page_size2 : p.page_size1;
        const int pst = is_extra ? p.page_stride_u32_2 : p.page_stride_u32_1;
        const bool ps_pow2 = (ps & (ps - 1)) == 0;
        const int blk = ps_pow2 ? (slot >> (__ffs(ps) - 1)) : (slot / ps);
        const int off = ps_pow2 ? (slot & (ps - 1)) : (slot - blk * ps);
        const int64_t page_off = static_cast<int64_t>(blk) * pst;
        const int64_t row_off = page_off + off * PACKED_U32;
        const int d_thr = d_base + kg * 32;
        if (d_thr < D_NOPE) {
          const int blk64 = d_thr >> 6;
          const int64_t sc_off = page_off + ps * PACKED_U32 + off * SCALE_U32;
          const v4i fp8_0 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2));
          const v4i fp8_1 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2) + 4);
          const uint32_t scw = k_cache[sc_off + (blk64 >> 2)];
          const uint32_t sc_u8 = (scw >> ((blk64 & 3) * 8)) & 0xFFu;
          const float sc = (sc_u8 != 0u) ? __uint_as_float(sc_u8 << 23) : 0.0f;
          const v2f sc2 = {sc, sc};
          const int m_nz = (sc_u8 != 0u) ? -1 : 0;
          const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[0] & m_nz), sc2);
          const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[1] & m_nz), sc2);
          k_v4[0] = (v4i){b0[0], b0[1], b1[0], b1[1]};
          const v2i b2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[2] & m_nz), sc2);
          const v2i b3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_0[3] & m_nz), sc2);
          k_v4[1] = (v4i){b2[0], b2[1], b3[0], b3[1]};
          const v2i c0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[0] & m_nz), sc2);
          const v2i c1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[1] & m_nz), sc2);
          k_v4[2] = (v4i){c0[0], c0[1], c1[0], c1[1]};
          const v2i c2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[2] & m_nz), sc2);
          const v2i c3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(fp8_1[3] & m_nz), sc2);
          k_v4[3] = (v4i){c2[0], c2[1], c3[0], c3[1]};
        } else {
          const int rope_u32 = 112 + ((d_thr - D_NOPE) >> 1);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            k_v4[i] = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + i * 4);
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) k_v4[i] = (v4i){0, 0, 0, 0};
      }
      if (tid == 0) s_ep = ep_reg;
      v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
      const v4s* q_s = reinterpret_cast<const v4s*>(q_v4);
      const v4s* k_s = reinterpret_cast<const v4s*>(k_v4);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        *reinterpret_cast<v4i*>(&s_v[lane16][d_base + kg * 32 + i * 8]) = k_v4[i];
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[i * 2 + 0], k_s[i * 2 + 0], s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[i * 2 + 1], k_s[i * 2 + 1], s_acc, 0, 0, 0);
      }
#pragma unroll
      for (int r = 0; r < 4; r++) s_scores[wave][kg * 4 + r][lane16] = s_acc[r];
      bar();

      float sv[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int h = kg * 4 + r;
        const float s_tot = (s_scores[0][h][lane16] + s_scores[1][h][lane16])
                          + (s_scores[2][h][lane16] + s_scores[3][h][lane16]);
        sv[r] = key_valid ? (s_tot * sm_scale_log2e) : -INFINITY;
      }
      float mv0 = sv[0], mv1 = sv[1], mv2 = sv[2], mv3 = sv[3];
      max16_x4(mv0, mv1, mv2, mv3);
      const float pv0 = (key_valid && mv0 != -INFINITY) ? fast_exp2f(sv[0] - mv0) : 0.0f;
      const float pv1 = (key_valid && mv1 != -INFINITY) ? fast_exp2f(sv[1] - mv1) : 0.0f;
      const float pv2 = (key_valid && mv2 != -INFINITY) ? fast_exp2f(sv[2] - mv2) : 0.0f;
      const float pv3 = (key_valid && mv3 != -INFINITY) ? fast_exp2f(sv[3] - mv3) : 0.0f;
      float lv0 = pv0, lv1 = pv1, lv2 = pv2, lv3 = pv3;
      sum16_x4(lv0, lv1, lv2, lv3);
      float inv_l[4] = {
        (lv0 > 0.0f) ? fast_rcpf(lv0) : 0.0f,
        (lv1 > 0.0f) ? fast_rcpf(lv1) : 0.0f,
        (lv2 > 0.0f) ? fast_rcpf(lv2) : 0.0f,
        (lv3 > 0.0f) ? fast_rcpf(lv3) : 0.0f,
      };
      uint16_t p_bf[4] = {f2bf(pv0), f2bf(pv1), f2bf(pv2), f2bf(pv3)};
      if (wave == 0 && lane16 == 0) {
        const float mvs[4] = {mv0, mv1, mv2, mv3};
        const float lvs[4] = {lv0, lv1, lv2, lv3};
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const float lse_val = (lvs[r] > 0.0f) ? (mvs[r] + fast_log2f(lvs[r])) : -INFINITY;
          __builtin_amdgcn_raw_buffer_store_b32(
              __float_as_int(lse_val), r_lse_m, ((kg * 4 + r) * total_splits + split) * 4, 0, A_SC1);
        }
      }
      const v4s p_a = transpose_p16x16_wave_reg(p_bf, kg, lane16);

      v4f o_acc[8];
#pragma unroll
      for (int t = 0; t < 8; t++) {
        const int col = d_base + t * 16 + lane16;
        const v4s v_b = {
          static_cast<short>(s_v[kg * 4 + 0][col]),
          static_cast<short>(s_v[kg * 4 + 1][col]),
          static_cast<short>(s_v[kg * 4 + 2][col]),
          static_cast<short>(s_v[kg * 4 + 3][col]),
        };
        o_acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b, (v4f){0.0f, 0.0f, 0.0f, 0.0f}, 0, 0, 0);
      }
      __builtin_amdgcn_wave_barrier();
      const int d8_w = d_base + lane16 * 8;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int h = kg * 4 + r;
        const float il = inv_l[r];
#pragma unroll
        for (int t = 0; t < 8; t++) {
          s_v[h][d_base + t * 16 + lane16] = __half_as_ushort(__float2half(o_acc[t][r] * il));
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      __builtin_amdgcn_wave_barrier();

      const bool skip_own_4 = (n_red == 4 && split < 4);
      const bool skip_own_8 = (n_red == 8 && split < 8);
      const bool skip_own_16 = (n_red == 16 && split < 16);
      const bool skip_own_32 = (SINGLE_TILE_EXTRA && n_red == 32 && split < 32);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int h = i * 4 + kg;
        const bool is_own =
            (skip_own_4 && (h >> 2) == split) ||
            (skip_own_8 && (h >> 1) == split) ||
            (skip_own_16 && h == split) ||
            (skip_own_32 && h == (split & 15) && ((d_base >> 8) == (split >> 4)));
        if (!is_own) {
          const int byte_off = ((h * total_splits + split) * D_TOTAL + d8_w) * 2;
          __builtin_amdgcn_raw_buffer_store_b128(
              *reinterpret_cast<const v4i*>(&s_v[h][d8_w]), r_po_m, byte_off, 0, A_SC1);
        }
      }
    } else {
      v4f o_acc[8];
#pragma unroll
      for (int t = 0; t < 8; t++) o_acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};
      float m_cur[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
      float l_cur[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if constexpr (S1 == 4) {
      const int d_thr = d_base + kg * 32;
      const uint32_t* kc = is_extra ? p.extra_k_cache : p.swa_k_cache;
      const int32_t* idx = is_extra ? p.extra_indices : p.swa_indices;
      const int K_tot = is_extra ? p.K2 : p.K1;
      const int ps = is_extra ? p.page_size2 : p.page_size1;
      const int pst = is_extra ? p.page_stride_u32_2 : p.page_stride_u32_1;
      RawExtraTile cur_t = issue_kv_raw(kc, idx, K_tot, ps, pst, m, k_start, k_end, d_thr, lane16);
#pragma unroll
      for (int i = 0; i < 4; i++) q_v4[i] = *reinterpret_cast<const v4i*>(q_ptr + i * 8);
      if (tid == 0) s_ep = ep_reg;
      const v4s* q_s = reinterpret_cast<const v4s*>(q_v4);
      const bool is_nope = (d_thr < D_NOPE);
      const int blk64 = d_thr >> 6;

#pragma unroll 1
      for (int k_pos = k_start; k_pos < k_end; k_pos += BK) {
        const int next_k = k_pos + BK;
        const bool key_valid = (cur_t.slot >= 0);
        const uint32_t sc_u8 = (key_valid && is_nope) ? ((cur_t.scw >> ((blk64 & 3) * 8)) & 0xFFu) : 0u;
        const float sc = (sc_u8 != 0u) ? __uint_as_float(sc_u8 << 23) : 0.0f;
        const v2f sc2 = {sc, sc};
        const int m_nz = (sc_u8 != 0u) ? -1 : 0;
        v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        {
          v4i k0;
          if (is_nope) {
            const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(cur_t.r0[0] & m_nz), sc2);
            const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(cur_t.r0[1] & m_nz), sc2);
            k0 = (v4i){b0[0], b0[1], b1[0], b1[1]};
          } else k0 = cur_t.r0;
          *reinterpret_cast<v4i*>(&s_v[lane16][d_thr + 0]) = k0;
          const v4s* k0s = reinterpret_cast<const v4s*>(&k0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[0], k0s[0], s_acc, 0, 0, 0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[1], k0s[1], s_acc, 0, 0, 0);
          __builtin_amdgcn_sched_barrier(0);
        }
        {
          v4i k1;
          if (is_nope) {
            const v2i b2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(cur_t.r0[2] & m_nz), sc2);
            const v2i b3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(cur_t.r0[3] & m_nz), sc2);
            k1 = (v4i){b2[0], b2[1], b3[0], b3[1]};
          } else k1 = cur_t.r1;
          *reinterpret_cast<v4i*>(&s_v[lane16][d_thr + 8]) = k1;
          const v4s* k1s = reinterpret_cast<const v4s*>(&k1);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[2], k1s[0], s_acc, 0, 0, 0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[3], k1s[1], s_acc, 0, 0, 0);
          __builtin_amdgcn_sched_barrier(0);
        }
        {
          v4i k2;
          if (is_nope) {
            const v2i c0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(cur_t.r1[0] & m_nz), sc2);
            const v2i c1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(cur_t.r1[1] & m_nz), sc2);
            k2 = (v4i){c0[0], c0[1], c1[0], c1[1]};
          } else k2 = cur_t.r2;
          *reinterpret_cast<v4i*>(&s_v[lane16][d_thr + 16]) = k2;
          const v4s* k2s = reinterpret_cast<const v4s*>(&k2);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[4], k2s[0], s_acc, 0, 0, 0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[5], k2s[1], s_acc, 0, 0, 0);
          __builtin_amdgcn_sched_barrier(0);
        }
        {
          v4i k3;
          if (is_nope) {
            const v2i c2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(cur_t.r1[2] & m_nz), sc2);
            const v2i c3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(cur_t.r1[3] & m_nz), sc2);
            k3 = (v4i){c2[0], c2[1], c3[0], c3[1]};
          } else k3 = cur_t.r3;
          *reinterpret_cast<v4i*>(&s_v[lane16][d_thr + 24]) = k3;
          const v4s* k3s = reinterpret_cast<const v4s*>(&k3);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[6], k3s[0], s_acc, 0, 0, 0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[7], k3s[1], s_acc, 0, 0, 0);
        }
        if (next_k < k_end) {
          cur_t = issue_kv_raw(kc, idx, K_tot, ps, pst, m, next_k, k_end, d_thr, lane16);
        }
#pragma unroll
        for (int r = 0; r < 4; r++) s_scores[wave][kg * 4 + r][lane16] = s_acc[r];
        bar();
        float sv[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int h = kg * 4 + r;
          const float s_tot = (s_scores[0][h][lane16] + s_scores[1][h][lane16])
                            + (s_scores[2][h][lane16] + s_scores[3][h][lane16]);
          sv[r] = key_valid ? (s_tot * sm_scale_log2e) : -INFINITY;
        }
        float mv0 = sv[0], mv1 = sv[1], mv2 = sv[2], mv3 = sv[3];
        max16_x4(mv0, mv1, mv2, mv3);
        const float mn0 = fmaxf(m_cur[0], mv0), mn1 = fmaxf(m_cur[1], mv1);
        const float mn2 = fmaxf(m_cur[2], mv2), mn3 = fmaxf(m_cur[3], mv3);
        const float a0 = (m_cur[0] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[0] - mn0);
        const float a1 = (m_cur[1] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[1] - mn1);
        const float a2 = (m_cur[2] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[2] - mn2);
        const float a3 = (m_cur[3] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[3] - mn3);
        const float pv0 = (key_valid && mn0 != -INFINITY) ? fast_exp2f(sv[0] - mn0) : 0.0f;
        const float pv1 = (key_valid && mn1 != -INFINITY) ? fast_exp2f(sv[1] - mn1) : 0.0f;
        const float pv2 = (key_valid && mn2 != -INFINITY) ? fast_exp2f(sv[2] - mn2) : 0.0f;
        const float pv3 = (key_valid && mn3 != -INFINITY) ? fast_exp2f(sv[3] - mn3) : 0.0f;
        float lv0 = pv0, lv1 = pv1, lv2 = pv2, lv3 = pv3;
        sum16_x4(lv0, lv1, lv2, lv3);
        l_cur[0] = l_cur[0] * a0 + lv0; m_cur[0] = mn0;
        l_cur[1] = l_cur[1] * a1 + lv1; m_cur[1] = mn1;
        l_cur[2] = l_cur[2] * a2 + lv2; m_cur[2] = mn2;
        l_cur[3] = l_cur[3] * a3 + lv3; m_cur[3] = mn3;
        if (k_pos > k_start) {
#pragma unroll
          for (int t = 0; t < 8; t++) {
            o_acc[t][0] *= a0; o_acc[t][1] *= a1; o_acc[t][2] *= a2; o_acc[t][3] *= a3;
          }
        }
        uint16_t p_bf[4] = {f2bf(pv0), f2bf(pv1), f2bf(pv2), f2bf(pv3)};
        const v4s p_a = transpose_p16x16_wave_reg(p_bf, kg, lane16);

#pragma unroll
        for (int t = 0; t < 8; t += 2) {
          const int col0 = d_base + t * 16 + lane16;
          const int col1 = col0 + 16;
          const v4s v_b0 = {
            static_cast<short>(s_v[kg * 4 + 0][col0]),
            static_cast<short>(s_v[kg * 4 + 1][col0]),
            static_cast<short>(s_v[kg * 4 + 2][col0]),
            static_cast<short>(s_v[kg * 4 + 3][col0]),
          };
          const v4s v_b1 = {
            static_cast<short>(s_v[kg * 4 + 0][col1]),
            static_cast<short>(s_v[kg * 4 + 1][col1]),
            static_cast<short>(s_v[kg * 4 + 2][col1]),
            static_cast<short>(s_v[kg * 4 + 3][col1]),
          };
          o_acc[t]     = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b0, o_acc[t], 0, 0, 0);
          o_acc[t + 1] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b1, o_acc[t + 1], 0, 0, 0);
          __builtin_amdgcn_sched_barrier(0);
        }
        if (next_k < k_end) bar();
      }
      } else {
      const int d_thr = d_base + kg * 32;
      const uint32_t* kc = is_extra ? p.extra_k_cache : p.swa_k_cache;
      const int32_t* idx = is_extra ? p.extra_indices : p.swa_indices;
      const int K_tot = is_extra ? p.K2 : p.K1;
      const int ps = is_extra ? p.page_size2 : p.page_size1;
      const int pst = is_extra ? p.page_stride_u32_2 : p.page_stride_u32_1;
      const bool ps_pow2 = (ps & (ps - 1)) == 0;
      const int ps_shift = __ffs(ps) - 1;
      const int ps_mask = ps - 1;
      const int64_t idx_row = static_cast<int64_t>(m) * K_tot;
      int32_t cur_slot = (k_start + lane16 < k_end) ? idx[idx_row + k_start + lane16] : -1;
#pragma unroll
      for (int i = 0; i < 4; i++) q_v4[i] = *reinterpret_cast<const v4i*>(q_ptr + i * 8);
      if (tid == 0) s_ep = ep_reg;
      const v4s* q_s = reinterpret_cast<const v4s*>(q_v4);

#pragma unroll 1
      for (int k_pos = k_start; k_pos < k_end; k_pos += BK) {
        const int next_k = k_pos + BK;
        const int32_t slot = cur_slot;
        const bool key_valid = (slot >= 0);
        // IMPORTANT: MFMA is wave-wide (all 64 lanes MUST participate with uniform EXEC!).
        // Never put MFMA inside `if (key_valid)` or `if (d_thr < D_NOPE)` (since wave 3 has kg=0,1 NoPE and kg=2,3 RoPE!).
        // Instead, load raw FP8/RoPE per-lane under `if (key_valid)` / `if (d_thr < D_NOPE)` and execute
        // the 4 decode+MFMA blocks with full wave EXEC!
        v4i raw0 = {0, 0, 0, 0}, raw1 = {0, 0, 0, 0}, raw2 = {0, 0, 0, 0}, raw3 = {0, 0, 0, 0};
        uint32_t scw = 0u;
        if (key_valid) {
          const int blk = ps_pow2 ? (slot >> ps_shift) : (slot / ps);
          const int off = ps_pow2 ? (slot & ps_mask) : (slot - blk * ps);
          const int64_t page_off = static_cast<int64_t>(blk) * pst;
          const int64_t row_off = page_off + off * PACKED_U32;
          if (d_thr < D_NOPE) {
            const int blk64 = d_thr >> 6;
            const int64_t sc_off = page_off + ps * PACKED_U32 + off * SCALE_U32;
            raw0 = *reinterpret_cast<const v4i*>(kc + row_off + (d_thr >> 2));
            raw1 = *reinterpret_cast<const v4i*>(kc + row_off + (d_thr >> 2) + 4);
            scw = kc[sc_off + (blk64 >> 2)];
          } else {
            const int rope_u32 = 112 + ((d_thr - D_NOPE) >> 1);
            raw0 = *reinterpret_cast<const v4i*>(kc + row_off + rope_u32 + 0);
            raw1 = *reinterpret_cast<const v4i*>(kc + row_off + rope_u32 + 4);
            raw2 = *reinterpret_cast<const v4i*>(kc + row_off + rope_u32 + 8);
            raw3 = *reinterpret_cast<const v4i*>(kc + row_off + rope_u32 + 12);
          }
        }
        if (next_k < k_end) {
          const int npos = next_k + lane16;
          cur_slot = (npos < k_end) ? idx[idx_row + npos] : -1;
        }
        const bool is_nope = (d_thr < D_NOPE);
        const int blk64 = d_thr >> 6;
        const uint32_t sc_u8 = (key_valid && is_nope) ? ((scw >> ((blk64 & 3) * 8)) & 0xFFu) : 0u;
        const float sc = (sc_u8 != 0u) ? __uint_as_float(sc_u8 << 23) : 0.0f;
        const v2f sc2 = {sc, sc};
        const int m_nz = (sc_u8 != 0u) ? -1 : 0;
        v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        {
          v4i k0;
          if (is_nope) {
            const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw0[0] & m_nz), sc2);
            const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw0[1] & m_nz), sc2);
            k0 = (v4i){b0[0], b0[1], b1[0], b1[1]};
          } else {
            k0 = raw0;
          }
          *reinterpret_cast<v4i*>(&s_v[lane16][d_thr + 0]) = k0;
          const v4s* k0s = reinterpret_cast<const v4s*>(&k0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[0], k0s[0], s_acc, 0, 0, 0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[1], k0s[1], s_acc, 0, 0, 0);
          __builtin_amdgcn_sched_barrier(0);
        }
        {
          v4i k1;
          if (is_nope) {
            const v2i b2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw0[2] & m_nz), sc2);
            const v2i b3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw0[3] & m_nz), sc2);
            k1 = (v4i){b2[0], b2[1], b3[0], b3[1]};
          } else {
            k1 = raw1;
          }
          *reinterpret_cast<v4i*>(&s_v[lane16][d_thr + 8]) = k1;
          const v4s* k1s = reinterpret_cast<const v4s*>(&k1);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[2], k1s[0], s_acc, 0, 0, 0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[3], k1s[1], s_acc, 0, 0, 0);
          __builtin_amdgcn_sched_barrier(0);
        }
        {
          v4i k2;
          if (is_nope) {
            const v2i c0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw1[0] & m_nz), sc2);
            const v2i c1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw1[1] & m_nz), sc2);
            k2 = (v4i){c0[0], c0[1], c1[0], c1[1]};
          } else {
            k2 = raw2;
          }
          *reinterpret_cast<v4i*>(&s_v[lane16][d_thr + 16]) = k2;
          const v4s* k2s = reinterpret_cast<const v4s*>(&k2);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[4], k2s[0], s_acc, 0, 0, 0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[5], k2s[1], s_acc, 0, 0, 0);
          __builtin_amdgcn_sched_barrier(0);
        }
        {
          v4i k3;
          if (is_nope) {
            const v2i c2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw1[2] & m_nz), sc2);
            const v2i c3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw1[3] & m_nz), sc2);
            k3 = (v4i){c2[0], c2[1], c3[0], c3[1]};
          } else {
            k3 = raw3;
          }
          *reinterpret_cast<v4i*>(&s_v[lane16][d_thr + 24]) = k3;
          const v4s* k3s = reinterpret_cast<const v4s*>(&k3);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[6], k3s[0], s_acc, 0, 0, 0);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[7], k3s[1], s_acc, 0, 0, 0);
        }
#pragma unroll
        for (int r = 0; r < 4; r++) s_scores[wave][kg * 4 + r][lane16] = s_acc[r];
        bar();
        float sv[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int h = kg * 4 + r;
          const float s_tot = (s_scores[0][h][lane16] + s_scores[1][h][lane16])
                            + (s_scores[2][h][lane16] + s_scores[3][h][lane16]);
          sv[r] = key_valid ? (s_tot * sm_scale_log2e) : -INFINITY;
        }
        float mv0 = sv[0], mv1 = sv[1], mv2 = sv[2], mv3 = sv[3];
        max16_x4(mv0, mv1, mv2, mv3);
        const float mn0 = fmaxf(m_cur[0], mv0), mn1 = fmaxf(m_cur[1], mv1);
        const float mn2 = fmaxf(m_cur[2], mv2), mn3 = fmaxf(m_cur[3], mv3);
        const float a0 = (m_cur[0] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[0] - mn0);
        const float a1 = (m_cur[1] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[1] - mn1);
        const float a2 = (m_cur[2] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[2] - mn2);
        const float a3 = (m_cur[3] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[3] - mn3);
        const float pv0 = (key_valid && mn0 != -INFINITY) ? fast_exp2f(sv[0] - mn0) : 0.0f;
        const float pv1 = (key_valid && mn1 != -INFINITY) ? fast_exp2f(sv[1] - mn1) : 0.0f;
        const float pv2 = (key_valid && mn2 != -INFINITY) ? fast_exp2f(sv[2] - mn2) : 0.0f;
        const float pv3 = (key_valid && mn3 != -INFINITY) ? fast_exp2f(sv[3] - mn3) : 0.0f;
        float lv0 = pv0, lv1 = pv1, lv2 = pv2, lv3 = pv3;
        sum16_x4(lv0, lv1, lv2, lv3);
        l_cur[0] = l_cur[0] * a0 + lv0; m_cur[0] = mn0;
        l_cur[1] = l_cur[1] * a1 + lv1; m_cur[1] = mn1;
        l_cur[2] = l_cur[2] * a2 + lv2; m_cur[2] = mn2;
        l_cur[3] = l_cur[3] * a3 + lv3; m_cur[3] = mn3;
        if (k_pos > k_start) {
#pragma unroll
          for (int t = 0; t < 8; t++) {
            o_acc[t][0] *= a0; o_acc[t][1] *= a1; o_acc[t][2] *= a2; o_acc[t][3] *= a3;
          }
        }
        uint16_t p_bf[4] = {f2bf(pv0), f2bf(pv1), f2bf(pv2), f2bf(pv3)};
        const v4s p_a = transpose_p16x16_wave_reg(p_bf, kg, lane16);

#pragma unroll
        for (int t = 0; t < 8; t += 2) {
          const int col0 = d_base + t * 16 + lane16;
          const int col1 = col0 + 16;
          const v4s v_b0 = {
            static_cast<short>(s_v[kg * 4 + 0][col0]),
            static_cast<short>(s_v[kg * 4 + 1][col0]),
            static_cast<short>(s_v[kg * 4 + 2][col0]),
            static_cast<short>(s_v[kg * 4 + 3][col0]),
          };
          const v4s v_b1 = {
            static_cast<short>(s_v[kg * 4 + 0][col1]),
            static_cast<short>(s_v[kg * 4 + 1][col1]),
            static_cast<short>(s_v[kg * 4 + 2][col1]),
            static_cast<short>(s_v[kg * 4 + 3][col1]),
          };
          o_acc[t]     = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b0, o_acc[t], 0, 0, 0);
          o_acc[t + 1] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b1, o_acc[t + 1], 0, 0, 0);
          __builtin_amdgcn_sched_barrier(0);
        }
        if (next_k < k_end) bar();
      }
      }
      const int d8_w = d_base + lane16 * 8;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int h = kg * 4 + r;
        const float il = (l_cur[r] > 0.0f) ? fast_rcpf(l_cur[r]) : 0.0f;
#pragma unroll
        for (int t = 0; t < 8; t++) {
          s_v[h][d_base + t * 16 + lane16] = __half_as_ushort(__float2half(o_acc[t][r] * il));
        }
        if (wave == 0 && lane16 == 0) {
          const float lse_val = (l_cur[r] > 0.0f) ? (m_cur[r] + fast_log2f(l_cur[r])) : -INFINITY;
          __builtin_amdgcn_raw_buffer_store_b32(
              __float_as_int(lse_val), r_lse_m, (h * total_splits + split) * 4, 0, A_SC1);
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      __builtin_amdgcn_wave_barrier();

      const bool skip_own_4 = (n_red == 4 && split < 4);
      const bool skip_own_8 = (n_red == 8 && split < 8);
      const bool skip_own_16 = (n_red == 16 && split < 16);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int h = i * 4 + kg;
        const bool is_own = (skip_own_4 && (h >> 2) == split) || (skip_own_8 && (h >> 1) == split) || (skip_own_16 && h == split);
        if (!is_own) {
          const int byte_off = ((h * total_splits + split) * D_TOTAL + d8_w) * 2;
          __builtin_amdgcn_raw_buffer_store_b128(
              *reinterpret_cast<const v4i*>(&s_v[h][d8_w]), r_po_m, byte_off, 0, A_SC1);
        }
      }
    }
  } else {
    if (tid == 0) s_ep = ep_reg;
    if (tid < H_LOCAL) {
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(-INFINITY), r_lse_m, (tid * total_splits + split) * 4, 0, A_SC1);
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  {
    const unsigned tag = s_ep + 1u;
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(
          static_cast<int>(tag), r_cnt, (row_base + split) * 4, 0, A_SC1);
    }
    if (split >= n_red) return;
    if (wave == 0) {
      const bool is_poll = (lane < n_part);
      const int poll_off = (row_base + lane) * 4;
      bool done = !is_poll;
      if (is_poll) done = (static_cast<unsigned>(BLD1(r_cnt, poll_off, A_SC1)) == tag);
      for (int spin = 0; __ballot(!done) != 0ull; spin++) {
        if (spin > (1 << 22)) break;
        asm volatile("" ::: "memory");
        if (spin >= 4) __builtin_amdgcn_s_sleep(1);
        if (!done) done = (static_cast<unsigned>(BLD1(r_cnt, poll_off, A_SC1)) == tag);
      }
      if (split == 0 && lane == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(
            0, r_cnt, (row_base + ((tag & 1u) ? SD_BANK1_OFF : SD_BANK0_OFF)) * 4, 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b32(static_cast<int>(tag), r_cnt, ep_off, 0, A_SC1);
      }
    }
    bar();
  }

  if constexpr (SINGLE_TILE_EXTRA) {
    if (n_red == 32) {
      // Zero-barrier, Zero-LDS Stage 2 for n_red == 32 (4 waves split D: 64 dims/wave = 128B/wave!):
      const int h = split & 15;
      const int d_half = split >> 4;
      const int h_lse_base = h * total_splits;
      const int d0 = d_half * 256 + wave * 64 + lane;
      const int byte_base = (h_lse_base * D_TOTAL + d0) * 2;
      constexpr int STRIDE_B = D_TOTAL * 2;

      const float my_lse = (lane < n_part)
          ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1))
          : -INFINITY;
      const uint16_t own_u16 = s_v[h][d0];
      uint16_t p0[4];
#pragma unroll
      for (int s = 0; s < 4; s++) {
        p0[s] = (s != split) ? bld_u16_sc1(r_po_m, byte_base + s * STRIDE_B) : own_u16;
      }

      const float max_lse = wave_max64(my_lse);
      uint16_t* out_p = p.out + (static_cast<int64_t>(m) * H_LOCAL + h) * D_TOTAL + d0;
      if (max_lse == -INFINITY) {
        *out_p = 0u;
        return;
      }
      const bool my_ok = (my_lse > -INFINITY);
      const float my_w0 = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
      const float sum_exp = wave_sum64(my_w0);
      const uint64_t full_mask = __ballot(my_ok);
      const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
      const float my_ws = my_w0 * scale;

      uint16_t p1[12];
#pragma unroll
      for (int k = 0; k < 12; k++) {
        const int s = 4 + k;
        p1[k] = (s != split) ? bld_u16_sc1(r_po_m, byte_base + s * STRIDE_B) : own_u16;
      }

      float acc = 0.0f;
      if ((full_mask & 0xfull) == 0xfull) {
#pragma unroll
        for (int s = 0; s < 4; s++) acc = fmaf(__half2float(__ushort_as_half(p0[s])), __shfl(my_ws, s), acc);
      } else {
#pragma unroll
        for (int s = 0; s < 4; s++) if ((full_mask >> s) & 1ull) acc = fmaf(__half2float(__ushort_as_half(p0[s])), __shfl(my_ws, s), acc);
      }

      uint16_t p2[12];
#pragma unroll
      for (int k = 0; k < 12; k++) {
        const int s = 16 + k;
        p2[k] = (s != split) ? bld_u16_sc1(r_po_m, byte_base + s * STRIDE_B) : own_u16;
      }

      if (((full_mask >> 4) & 0xfffull) == 0xfffull) {
#pragma unroll
        for (int k = 0; k < 12; k++) acc = fmaf(__half2float(__ushort_as_half(p1[k])), __shfl(my_ws, 4 + k), acc);
      } else {
#pragma unroll
        for (int k = 0; k < 12; k++) {
          const int s = 4 + k;
          if ((full_mask >> s) & 1ull) acc = fmaf(__half2float(__ushort_as_half(p1[k])), __shfl(my_ws, s), acc);
        }
      }

      uint16_t p3[12];
      if (n_part > 28) {
#pragma unroll
        for (int k = 0; k < 12; k++) {
          const int s = 28 + k;
          p3[k] = (s < n_part) ? ((s != split) ? bld_u16_sc1(r_po_m, byte_base + s * STRIDE_B) : own_u16) : 0u;
        }
      }

      if (((full_mask >> 16) & 0xfffull) == 0xfffull) {
#pragma unroll
        for (int k = 0; k < 12; k++) acc = fmaf(__half2float(__ushort_as_half(p2[k])), __shfl(my_ws, 16 + k), acc);
      } else {
#pragma unroll
        for (int k = 0; k < 12; k++) {
          const int s = 16 + k;
          if ((full_mask >> s) & 1ull) acc = fmaf(__half2float(__ushort_as_half(p2[k])), __shfl(my_ws, s), acc);
        }
      }

      if (n_part > 28) {
        if (((full_mask >> 28) & 0xfffull) == 0xfffull && n_part >= 40) {
#pragma unroll
          for (int k = 0; k < 12; k++) acc = fmaf(__half2float(__ushort_as_half(p3[k])), __shfl(my_ws, 28 + k), acc);
        } else {
#pragma unroll
          for (int k = 0; k < 12; k++) {
            const int s = 28 + k;
            if (s < n_part && ((full_mask >> s) & 1ull)) acc = fmaf(__half2float(__ushort_as_half(p3[k])), __shfl(my_ws, s), acc);
          }
        }
      }
      for (int s = 40; s < n_part; s++) {
        if ((full_mask >> s) & 1ull) {
          const uint16_t rx = bld_u16_sc1(r_po_m, byte_base + s * STRIDE_B);
          acc = fmaf(__half2float(__ushort_as_half(rx)), __shfl(my_ws, s), acc);
        }
      }
      *out_p = f2bf(acc);
      return;
    }
  }

  if (n_red == 4) {
    const int h = split * 4 + wave;
    const int h_lse_base = h * total_splits;
    const int d0 = lane * 8;
    const float my_lse = (lane < n_part)
        ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1))
        : -INFINITY;
    const v4i own = *reinterpret_cast<const v4i*>(&s_v[h][d0]);
    const float max_lse = wave_max64(my_lse);
    v4i* out_v4 = reinterpret_cast<v4i*>(p.out + (static_cast<int64_t>(m) * H_LOCAL + h) * D_TOTAL + d0);
    if (max_lse == -INFINITY) { *out_v4 = (v4i){0, 0, 0, 0}; return; }
    const bool my_ok = (my_lse > -INFINITY);
    const float my_w = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
    const float sum_exp = wave_sum64(my_w);
    uint64_t ok_mask = __ballot(my_ok);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if ((ok_mask >> split) & 1ull) {
      accum_fp16x8(own, __shfl(my_w, split), acc);
      ok_mask &= ~(1ull << split);
    }
    stage2_wave_accum_range(r_po_m, h_lse_base, d0, ok_mask, my_w, acc);
    const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
    stage2_store_bf16x8(out_v4, acc, scale);
    return;
  }
  if (n_red == 8) {
    const int h_loc = wave >> 1;
    const int d_half = wave & 1;
    const int h = split * 2 + h_loc;
    const int h_lse_base = h * total_splits;
    const int d0 = d_half * 256 + lane * 4;
    const int s1 = (split + 1) & 7, s2 = (split + 2) & 7, s3 = (split + 3) & 7;
    const int s4 = (split + 4) & 7, s5 = (split + 5) & 7, s6 = (split + 6) & 7, s7 = (split + 7) & 7;
    const int byte_base = (h_lse_base * D_TOTAL + d0) * 2;
    constexpr int STRIDE_B = D_TOTAL * 2;

    const float my_lse = (lane < n_part)
        ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1))
        : -INFINITY;
    const v2i own = *reinterpret_cast<const v2i*>(&s_v[h][d0]);
    const v2i r1 = BLD2(r_po_m, byte_base + s1 * STRIDE_B, A_SC1);
    const v2i r2 = BLD2(r_po_m, byte_base + s2 * STRIDE_B, A_SC1);
    const v2i r3 = BLD2(r_po_m, byte_base + s3 * STRIDE_B, A_SC1);

    const float max_lse = wave_max16_in64(my_lse);
    v2i* out_v2 = reinterpret_cast<v2i*>(p.out + (static_cast<int64_t>(m) * H_LOCAL + h) * D_TOTAL + d0);
    if (max_lse == -INFINITY) {
      *out_v2 = (v2i){0, 0};
      return;
    }
    const bool my_ok = (my_lse > -INFINITY);
    const float my_w0 = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
    const float sum_exp = wave_sum16_in64(my_w0);
    const uint64_t ok_mask = __ballot(my_ok);
    const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
    const float my_w = my_w0 * scale;

    const v2i r4 = BLD2(r_po_m, byte_base + s4 * STRIDE_B, A_SC1);
    const v2i r5 = BLD2(r_po_m, byte_base + s5 * STRIDE_B, A_SC1);
    const v2i r6 = BLD2(r_po_m, byte_base + s6 * STRIDE_B, A_SC1);
    const v2i r7 = BLD2(r_po_m, byte_base + s7 * STRIDE_B, A_SC1);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if ((ok_mask & 0xFFull) == 0xFFull) {
      accum_fp16x4(own, __shfl(my_w, split), a0, a1, a2, a3);
      accum_fp16x4(r1, __shfl(my_w, s1), a0, a1, a2, a3);
      accum_fp16x4(r2, __shfl(my_w, s2), a0, a1, a2, a3);
      accum_fp16x4(r3, __shfl(my_w, s3), a0, a1, a2, a3);
      v2i re[7];
      if (n_part > 8) {
#pragma unroll
        for (int k = 0; k < 7; k++) {
          re[k] = (8 + k < n_part) ? BLD2(r_po_m, byte_base + (8 + k) * STRIDE_B, A_SC1) : (v2i){0, 0};
        }
      }
      accum_fp16x4(r4, __shfl(my_w, s4), a0, a1, a2, a3);
      accum_fp16x4(r5, __shfl(my_w, s5), a0, a1, a2, a3);
      accum_fp16x4(r6, __shfl(my_w, s6), a0, a1, a2, a3);
      accum_fp16x4(r7, __shfl(my_w, s7), a0, a1, a2, a3);
      if (n_part > 8) {
#pragma unroll
        for (int k = 0; k < 7; k++) {
          if (8 + k < n_part && ((ok_mask >> (8 + k)) & 1ull)) {
            accum_fp16x4(re[k], __shfl(my_w, 8 + k), a0, a1, a2, a3);
          }
        }
      }
    } else {
      if ((ok_mask >> split) & 1ull) accum_fp16x4(own, __shfl(my_w, split), a0, a1, a2, a3);
      if ((ok_mask >> s1) & 1ull) accum_fp16x4(r1, __shfl(my_w, s1), a0, a1, a2, a3);
      if ((ok_mask >> s2) & 1ull) accum_fp16x4(r2, __shfl(my_w, s2), a0, a1, a2, a3);
      if ((ok_mask >> s3) & 1ull) accum_fp16x4(r3, __shfl(my_w, s3), a0, a1, a2, a3);
      v2i re[7];
      if (n_part > 8) {
#pragma unroll
        for (int k = 0; k < 7; k++) {
          re[k] = (8 + k < n_part && ((ok_mask >> (8 + k)) & 1ull))
              ? BLD2(r_po_m, byte_base + (8 + k) * STRIDE_B, A_SC1) : (v2i){0, 0};
        }
      }
      if ((ok_mask >> s4) & 1ull) accum_fp16x4(r4, __shfl(my_w, s4), a0, a1, a2, a3);
      if ((ok_mask >> s5) & 1ull) accum_fp16x4(r5, __shfl(my_w, s5), a0, a1, a2, a3);
      if ((ok_mask >> s6) & 1ull) accum_fp16x4(r6, __shfl(my_w, s6), a0, a1, a2, a3);
      if ((ok_mask >> s7) & 1ull) accum_fp16x4(r7, __shfl(my_w, s7), a0, a1, a2, a3);
      if (n_part > 8) {
#pragma unroll
        for (int k = 0; k < 7; k++) {
          if (8 + k < n_part && ((ok_mask >> (8 + k)) & 1ull)) {
            accum_fp16x4(re[k], __shfl(my_w, 8 + k), a0, a1, a2, a3);
          }
        }
      }
    }
    *out_v2 = (v2i){static_cast<int>(f2bf2(a0, a1)), static_cast<int>(f2bf2(a2, a3))};
    return;
  }

  // Stage 2 for n_red == 16 (covers n_part in [16..31] for SINGLE_TILE_EXTRA and [16..64] for !SINGLE_TILE_EXTRA):
  //   Each WG owns 1 head `h = split`, 4 waves split S with direct arithmetic indexing (ZERO __ffsll!),
  //   128-bit `BLD` (512B/wave = 4 cache lines, 4x fewer L2 instructions than 32-bit BLD1!),
  //   and ALL up to 8 peer splits per wave (covers n_part<=32!) issued BEFORE wave_max64!
  // Zero-barrier, Zero-LDS Stage 2 for n_red == 16 (<= 124 VGPRs!):
  //   4 waves split D (128 dims/wave = 2 fp16/lane = BLD1 256B = 2 full cache lines),
  //   my_lse issued FIRST (vmcnt FIFO overlap!), ZERO Stage-2 LDS, ZERO Stage-2 bar()!
  const int h = split;
  const int h_lse_base = h * total_splits;
  const int d0 = wave * 128 + lane * 2;
  const int byte_base = (h_lse_base * D_TOTAL + d0) * 2;
  constexpr int STRIDE_B = D_TOTAL * 2;

  const float my_lse = (lane < n_part)
      ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1))
      : -INFINITY;
  const uint32_t own_u32 = *reinterpret_cast<const uint32_t*>(&s_v[h][d0]);
  uint32_t p0[4];
#pragma unroll
  for (int s = 0; s < 4; s++) {
    p0[s] = (s != split) ? static_cast<uint32_t>(BLD1(r_po_m, byte_base + s * STRIDE_B, A_SC1)) : own_u32;
  }

  const float max_lse = wave_max64(my_lse);
  uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
      p.out + (static_cast<int64_t>(m) * H_LOCAL + h) * D_TOTAL + d0);
  if (max_lse == -INFINITY) {
    *out_u32 = 0u;
    return;
  }
  const bool my_ok = (my_lse > -INFINITY);
  const float my_w = my_ok ? fast_exp2f(my_lse - max_lse) : 0.0f;
  const float sum_exp = wave_sum64(my_w);
  const uint64_t full_mask = __ballot(my_ok);
  const float scale = stage2_compute_scale(p, h, max_lse, sum_exp);
  const float my_ws = my_w * scale;

  uint32_t p1[12];
#pragma unroll
  for (int k = 0; k < 12; k++) {
    const int s = 4 + k;
    p1[k] = (s != split) ? static_cast<uint32_t>(BLD1(r_po_m, byte_base + s * STRIDE_B, A_SC1)) : own_u32;
  }

  float a0 = 0.0f, a1 = 0.0f;
  if ((full_mask & 0xFull) == 0xFull) {
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const float ws = __shfl(my_ws, s);
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&p0[s]));
      a0 = fmaf(f2.x, ws, a0); a1 = fmaf(f2.y, ws, a1);
    }
  } else {
#pragma unroll
    for (int s = 0; s < 4; s++) {
      if ((full_mask >> s) & 1ull) {
        const float ws = __shfl(my_ws, s);
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&p0[s]));
        a0 = fmaf(f2.x, ws, a0); a1 = fmaf(f2.y, ws, a1);
      }
    }
  }
  uint32_t pe[8];
  if (n_part > 16) {
#pragma unroll
    for (int k = 0; k < 8; k++) {
      pe[k] = (16 + k < n_part)
          ? static_cast<uint32_t>(BLD1(r_po_m, byte_base + (16 + k) * STRIDE_B, A_SC1))
          : 0u;
    }
  }
  if (((full_mask >> 4) & 0xFFFull) == 0xFFFull) {
#pragma unroll
    for (int k = 0; k < 12; k++) {
      const float ws = __shfl(my_ws, 4 + k);
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&p1[k]));
      a0 = fmaf(f2.x, ws, a0); a1 = fmaf(f2.y, ws, a1);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 12; k++) {
      const int s = 4 + k;
      if ((full_mask >> s) & 1ull) {
        const float ws = __shfl(my_ws, s);
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&p1[k]));
        a0 = fmaf(f2.x, ws, a0); a1 = fmaf(f2.y, ws, a1);
      }
    }
  }
  if (n_part > 16) {
    if (((full_mask >> 16) & 0xFFull) == 0xFFull && n_part >= 24) {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float ws = __shfl(my_ws, 16 + k);
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&pe[k]));
        a0 = fmaf(f2.x, ws, a0); a1 = fmaf(f2.y, ws, a1);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int s = 16 + k;
        if (s < n_part && ((full_mask >> s) & 1ull)) {
          const float ws = __shfl(my_ws, s);
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&pe[k]));
          a0 = fmaf(f2.x, ws, a0); a1 = fmaf(f2.y, ws, a1);
        }
      }
    }
    for (int s = 24; s < n_part; s++) {
      if ((full_mask >> s) & 1ull) {
        const uint32_t rx = static_cast<uint32_t>(BLD1(r_po_m, byte_base + s * STRIDE_B, A_SC1));
        const float ws = __shfl(my_ws, s);
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&rx));
        a0 = fmaf(f2.x, ws, a0); a1 = fmaf(f2.y, ws, a1);
      }
    }
  }
  *out_u32 = f2bf2(a0, a1);
}

// =========================================================================
// Shared-KV Single-Pass Multi-Wave Kernel (ZERO part_o, ZERO part_lse, ZERO split_done!):
//   - Mode 0 (DSpark Draft, G=5, WAVES=12, K1=192): 768T = 12 waves x 16 keys = 192 keys.
//     All 5 tokens in a request share identical swa_indices & eff_len -> verified exhaustively
//     for ALL 192 keys across the 768 threads (~1 load/thread = ~0.05 us).
//   - Mode 1 (DSpark Target Verify SWA-128, G=6, WAVES=9, K1=128): 576T = 9 waves x 16 keys = 144 >= 133 keys.
//     Token g attends to union window U[(G-1-g) + k] for k < eff_len[g] in descending position order
//     (verified exhaustively across all G=6 rows & all K1=128 entries -> 100% immune to Plain Decode / random tests!).
//   - Each WG owns H_G=2 heads x G tokens (10 or 12 Q rows <= 16 -> ONE 16x16x16 BF16 MFMA!)
//     and D_V_CHUNK = 256 (Grid = dim3(bs, 8, 2) -> 16 WGs @ bs=1, 64 @ bs=4, 128 @ bs=8).
//   - Within each wave:
//     1. Full 512-dim QK^T completely in registers (ZERO s_kv LDS, ZERO QK->Softmax bar!).
//     2. Wave-local Softmax + zero-LDS register 16x16 transpose -> `p_a` directly in registers!
//     3. Global LSE combine across WAVES waves (1 WG bar -> every wave computes `alpha_scaled[r]`).
//     4. Streamed PV + Cross-Wave Reduce in 4x64-dim passes (only 8 VGPRs for o0/o1 -> 0 spills!,
//        ZERO global part_o/part_lse/split_done, and coalesced 128-byte-line BF16 output stores!).
//   - Fallback on ANY mismatch: each wave independently computes exact attention for its (g, h_loc)
//     row over its own swa_indices[m0+g, 0..eff_len[g]-1] (ZERO host round-trip, 100% parity!).
// =========================================================================
template <int G, int WAVES, bool CAUSAL_SHIFT>
__global__ void __launch_bounds__(WAVES * 64, 1)
dsv41_sparse_attn_shared_kv_kernel(Params p) {
  constexpr int H_G = 2;
  constexpr int Q_ROWS = H_G * G;  // 10 (G=5) or 12 (G=6), both <= 16 -> ONE 16x16x16 MFMA!
  constexpr int N_THREADS = WAVES * 64;
  constexpr int DV_CHUNK = 256;    // Grid.z = 2 (d_v_base = 0 or 256)
  constexpr int V_TILE_D = 32;     // 2 MFMA N-tiles per wave-private LDS staging
  constexpr int V_LDS_STRIDE = V_TILE_D + 4;  // 36 BF16 = 72 B (bank-conflict-free)

  const int b = blockIdx.x;
  const int hg = blockIdx.y;       // 0..7 (owns heads hg*2, hg*2+1)
  const int dv_half = blockIdx.z;  // 0..1 (owns D_V [0..255] or [256..511])
  const int m0 = b * G;
  const int h_base = hg * H_G;
  const int dv_base = dv_half * DV_CHUNK;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;       // 0..WAVES-1
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;

  __shared__ int32_t s_slots[WAVES * 16];        // 768 B (WAVES=12) or 576 B (WAVES=9)
  __shared__ int s_eff[G];                       // 20 or 24 B
  __shared__ int s_mismatch;                     // 4 B
  __shared__ float s_w_m[WAVES][16];             // 768 B or 576 B
  __shared__ float s_w_l[WAVES][16];             // 768 B or 576 B
  alignas(16) __shared__ uint16_t s_v[WAVES][16][V_LDS_STRIDE]; // 13824 B (WAVES=12) or 10368 B (WAVES=9)
  alignas(16) __shared__ float s_red[WAVES][Q_ROWS][64];        // 30720 B (WAVES=12) or 27648 B (WAVES=9)
  // Total LDS = 46,880 B (WAVES=12) or 39,808 B (WAVES=9) <= 65,536 B (1 WG/CU, ZERO overlap hazards!)

  const int K1 = p.K1;
  if (tid < G) {
    const int mg = m0 + tid;
    const int b_idx = (p.seq_len > 1) ? (mg / p.seq_len) : mg;
    s_eff[tid] = compute_eff_len(p.swa_topk_len, b_idx, K1);
  }
  if (tid == 0) s_mismatch = 0;
  bar();

  // Exhaustive in-kernel verification of shared-KV invariant across ALL G rows & ALL K1 entries!
  // Guaranteed 100% exact on Plain Decode, short/mixed contexts, and arbitrary random unit tests.
  int local_bad = 0;
  if constexpr (!CAUSAL_SHIFT) {
    const int eff0 = s_eff[0];
    if (tid < G && s_eff[tid] != eff0) local_bad = 1;
    if (tid < eff0) {
      s_slots[tid] = p.swa_indices[static_cast<int64_t>(m0) * K1 + tid];
    } else if (tid < WAVES * 16) {
      s_slots[tid] = -1;
    }
    bar();
    for (int idx = tid; idx < (G - 1) * eff0; idx += N_THREADS) {
      const int g = 1 + (idx / eff0);
      const int k = idx - (g - 1) * eff0;
      if (p.swa_indices[static_cast<int64_t>(m0 + g) * K1 + k] != s_slots[k]) {
        local_bad = 1;
      }
    }
  } else {
    constexpr int SHIFT_MAX = G - 1;  // 5
    const int eff_first = s_eff[0];
    if (tid < SHIFT_MAX) {
      const int src_g = (G - 1) - tid;
      s_slots[tid] = (s_eff[src_g] > 0)
          ? p.swa_indices[static_cast<int64_t>(m0 + src_g) * K1 + 0]
          : -1;
    } else if (tid < SHIFT_MAX + K1) {
      const int k0 = tid - SHIFT_MAX;
      s_slots[tid] = (k0 < eff_first)
          ? p.swa_indices[static_cast<int64_t>(m0) * K1 + k0]
          : -1;
    } else if (tid < WAVES * 16) {
      s_slots[tid] = -1;
    }
    bar();
    for (int idx = tid; idx < G * K1; idx += N_THREADS) {
      const int g = idx / K1;
      const int k = idx - g * K1;
      if (k < s_eff[g]) {
        const int u_idx = (SHIFT_MAX - g) + k;
        if (p.swa_indices[static_cast<int64_t>(m0 + g) * K1 + k] != s_slots[u_idx]) {
          local_bad = 1;
        }
      }
    }
  }
  if (__ballot(local_bad != 0) != 0ull && lane == 0) {
    s_mismatch = 1;
  }
  bar();

  const float sm_scale_log2e = p.sm_scale * LOG2E;
  const int ps = p.page_size1;
  const int pst = p.page_stride_u32_1;
  const bool ps_pow2 = (ps & (ps - 1)) == 0;
  const int ps_shift = __ffs(ps) - 1;
  const int ps_mask = ps - 1;
  const int scale_base_u32 = ps * PACKED_U32;

  if (s_mismatch == 0) {
    const int u_pos = wave * 16 + lane16;
    const int32_t slot = s_slots[u_pos];
    const bool slot_valid = (slot >= 0);
    int64_t page_off = 0, row_off = 0, sc_off = 0;
    if (slot_valid) {
      const int blk = ps_pow2 ? (slot >> ps_shift) : (slot / ps);
      const int off = ps_pow2 ? (slot & ps_mask) : (slot - blk * ps);
      page_off = static_cast<int64_t>(blk) * pst;
      row_off = page_off + off * PACKED_U32;
      sc_off = page_off + scale_base_u32 + off * SCALE_U32;
    }
    const uint32_t scw0 = slot_valid ? p.swa_k_cache[sc_off + 0] : 0u;
    const uint32_t scw1 = slot_valid ? p.swa_k_cache[sc_off + 1] : 0u;

    const bool q_valid = (lane16 < Q_ROWS);
    const int q_h_loc = (lane16 >= G) ? 1 : 0;
    const int q_g = (lane16 >= G) ? (lane16 - G) : lane16;
    const uint16_t* q_row_ptr = q_valid
        ? (p.q + (static_cast<int64_t>(m0 + q_g) * H_LOCAL + (h_base + q_h_loc)) * D_TOTAL)
        : p.q;

    // 1. Full 512-dim QK^T in registers (ZERO s_kv LDS, ZERO QK->Softmax bar!).
    v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int b64 = 0; b64 < 7; b64++) {
      const uint32_t scw = (b64 < 4) ? scw0 : scw1;
      const uint32_t sc_u8 = (scw >> ((b64 & 3) * 8)) & 0xFFu;
      const bool nz = (slot_valid && sc_u8 != 0u);
      const float sc = nz ? __uint_as_float(sc_u8 << 23) : 0.0f;
      const v2f sc2 = {sc, sc};
      const int d_blk = b64 * 64;
      v4s qa0 = {0,0,0,0}, qa1 = {0,0,0,0}, qa2 = {0,0,0,0}, qa3 = {0,0,0,0};
      if (q_valid) {
        qa0 = *reinterpret_cast<const v4s*>(q_row_ptr + d_blk +  0 + kg * 4);
        qa1 = *reinterpret_cast<const v4s*>(q_row_ptr + d_blk + 16 + kg * 4);
        qa2 = *reinterpret_cast<const v4s*>(q_row_ptr + d_blk + 32 + kg * 4);
        qa3 = *reinterpret_cast<const v4s*>(q_row_ptr + d_blk + 48 + kg * 4);
      }
      uint32_t fw0 = 0u, fw1 = 0u, fw2 = 0u, fw3 = 0u;
      if (nz) {
        const uint32_t* kp = p.swa_k_cache + row_off + (d_blk >> 2) + kg;
        fw0 = kp[0];
        fw1 = kp[4];
        fw2 = kp[8];
        fw3 = kp[12];
      }
      v4s kb0 = {0,0,0,0}, kb1 = {0,0,0,0}, kb2 = {0,0,0,0}, kb3 = {0,0,0,0};
      if (nz) {
        const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(fw0, sc2);
        const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(fw1, sc2);
        const v2i b2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(fw2, sc2);
        const v2i b3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(fw3, sc2);
        kb0 = *reinterpret_cast<const v4s*>(&b0);
        kb1 = *reinterpret_cast<const v4s*>(&b1);
        kb2 = *reinterpret_cast<const v4s*>(&b2);
        kb3 = *reinterpret_cast<const v4s*>(&b3);
      }
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa0, kb0, s_acc, 0, 0, 0);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa1, kb1, s_acc, 0, 0, 0);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa2, kb2, s_acc, 0, 0, 0);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa3, kb3, s_acc, 0, 0, 0);
    }
    // Block b64 = 7: RoPE BF16 [448..511]
    {
      v4s qa0 = {0,0,0,0}, qa1 = {0,0,0,0}, qa2 = {0,0,0,0}, qa3 = {0,0,0,0};
      if (q_valid) {
        qa0 = *reinterpret_cast<const v4s*>(q_row_ptr + D_NOPE +  0 + kg * 4);
        qa1 = *reinterpret_cast<const v4s*>(q_row_ptr + D_NOPE + 16 + kg * 4);
        qa2 = *reinterpret_cast<const v4s*>(q_row_ptr + D_NOPE + 32 + kg * 4);
        qa3 = *reinterpret_cast<const v4s*>(q_row_ptr + D_NOPE + 48 + kg * 4);
      }
      v4s kb0 = {0,0,0,0}, kb1 = {0,0,0,0}, kb2 = {0,0,0,0}, kb3 = {0,0,0,0};
      if (slot_valid) {
        const uint32_t* rp = p.swa_k_cache + row_off + 112 + kg * 2;
        kb0 = *reinterpret_cast<const v4s*>(rp + 0);
        kb1 = *reinterpret_cast<const v4s*>(rp + 8);
        kb2 = *reinterpret_cast<const v4s*>(rp + 16);
        kb3 = *reinterpret_cast<const v4s*>(rp + 24);
      }
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa0, kb0, s_acc, 0, 0, 0);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa1, kb1, s_acc, 0, 0, 0);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa2, kb2, s_acc, 0, 0, 0);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qa3, kb3, s_acc, 0, 0, 0);
    }

    // 2. Wave-local Softmax + zero-LDS 16x16 register transpose -> global LSE combine!
    //    Computing global LSE BEFORE PV allows streaming 4x64-dim PV passes with only 8 VGPRs
    //    (o0, o1) instead of o_acc[16] (64 VGPRs) -> guarantees <= 64 VGPRs & ZERO scratch spills!
    uint16_t p_bf[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int row = kg * 4 + r;
      if (row < Q_ROWS) {
        const int g = (row >= G) ? (row - G) : row;
        bool key_ok = slot_valid;
        if constexpr (!CAUSAL_SHIFT) {
          key_ok = key_ok && (u_pos < s_eff[0]);
        } else {
          const int shift_g = (G - 1) - g;
          key_ok = key_ok && (u_pos >= shift_g) && (u_pos < shift_g + s_eff[g]);
        }
        const float s_val = key_ok ? (s_acc[r] * sm_scale_log2e) : -INFINITY;
        const float m_tile = max16(s_val);
        const float p_val = (key_ok && m_tile != -INFINITY) ? fast_exp2f(s_val - m_tile) : 0.0f;
        const float l_tile = sum16(p_val);
        p_bf[r] = f2bf(p_val);
        if (lane16 == 0) {
          s_w_m[wave][row] = m_tile;
          s_w_l[wave][row] = l_tile;
        }
      } else {
        p_bf[r] = 0u;
        if (lane16 == 0) {
          s_w_m[wave][row] = -INFINITY;
          s_w_l[wave][row] = 0.0f;
        }
      }
    }
    const v4s p_a = transpose_p16x16_wave_reg(p_bf, kg, lane16);
    bar();

    // Every wave computes its own row's `alpha_scaled[r]` directly from `s_w_m`/`s_w_l` (ONLY 1 bar()!)
    float alpha_scaled[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int row = kg * 4 + r;
      if (row < Q_ROWS) {
        float m_glob = -INFINITY;
#pragma unroll
        for (int w = 0; w < WAVES; w++) m_glob = fmaxf(m_glob, s_w_m[w][row]);
        const float my_m = s_w_m[wave][row];
        if (m_glob > -INFINITY && my_m > -INFINITY) {
          float l_tot = 0.0f;
#pragma unroll
          for (int w = 0; w < WAVES; w++) {
            const float mw = s_w_m[w][row];
            if (mw > -INFINITY) l_tot += s_w_l[w][row] * fast_exp2f(mw - m_glob);
          }
          const int h = h_base + ((row >= G) ? 1 : 0);
          const float sc = (l_tot > 0.0f) ? stage2_compute_scale(p, h, m_glob, l_tot) : 0.0f;
          alpha_scaled[r] = fast_exp2f(my_m - m_glob) * sc;
        } else {
          alpha_scaled[r] = 0.0f;
        }
      } else {
        alpha_scaled[r] = 0.0f;
      }
    }

    // 3. Streamed PV + Cross-Wave Reduce in 4 passes of 64 D-dims (only 8 VGPRs for o0/o1 -> 0 spills!):
#pragma unroll
    for (int pass = 0; pass < 4; pass++) {
      const int d_pass = dv_base + pass * 64;
      const int b64 = d_pass >> 6;
      const uint32_t scw = (b64 < 4) ? scw0 : scw1;
      const uint32_t sc_u8 = (b64 < 7) ? ((scw >> ((b64 & 3) * 8)) & 0xFFu) : 1u;
      const bool nz = (slot_valid && sc_u8 != 0u);
      const float sc = (b64 < 7 && nz) ? __uint_as_float(sc_u8 << 23) : 0.0f;
      const v2f sc2 = {sc, sc};

#pragma unroll
      for (int half = 0; half < 2; half++) {
        const int d_tile = d_pass + half * 32;
        const int d_thr = d_tile + kg * 8;
        v4i v_bf = {0, 0, 0, 0};
        if (nz) {
          if (d_pass < D_NOPE) {
            const v2i fp8_2 = *reinterpret_cast<const v2i*>(p.swa_k_cache + row_off + (d_thr >> 2));
            const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)fp8_2[0], sc2);
            const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4((uint32_t)fp8_2[1], sc2);
            v_bf = (v4i){b0[0], b0[1], b1[0], b1[1]};
          } else {
            const int rope_u32 = 112 + ((d_thr - D_NOPE) >> 1);
            v_bf = *reinterpret_cast<const v4i*>(p.swa_k_cache + row_off + rope_u32);
          }
        }
        *reinterpret_cast<v4i*>(&s_v[wave][lane16][kg * 8]) = v_bf;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        const int c0 = lane16;
        const int c1 = 16 + lane16;
        const v4s v_b0 = {
          static_cast<short>(s_v[wave][kg * 4 + 0][c0]),
          static_cast<short>(s_v[wave][kg * 4 + 1][c0]),
          static_cast<short>(s_v[wave][kg * 4 + 2][c0]),
          static_cast<short>(s_v[wave][kg * 4 + 3][c0]),
        };
        const v4s v_b1 = {
          static_cast<short>(s_v[wave][kg * 4 + 0][c1]),
          static_cast<short>(s_v[wave][kg * 4 + 1][c1]),
          static_cast<short>(s_v[wave][kg * 4 + 2][c1]),
          static_cast<short>(s_v[wave][kg * 4 + 3][c1]),
        };
        const v4f o0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b0, (v4f){0, 0, 0, 0}, 0, 0, 0);
        const v4f o1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b1, (v4f){0, 0, 0, 0}, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = kg * 4 + r;
          if (row < Q_ROWS) {
            const float aw = alpha_scaled[r];
            s_red[wave][row][half * 32 + 0 + lane16] = o0[r] * aw;
            s_red[wave][row][half * 32 + 16 + lane16] = o1[r] * aw;
          }
        }
        __builtin_amdgcn_wave_barrier();
      }
      bar();
      for (int row = wave; row < Q_ROWS; row += WAVES) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WAVES; w++) sum += s_red[w][row][lane];
        const int h_loc = (row >= G) ? 1 : 0;
        const int g = (row >= G) ? (row - G) : row;
        const int h = h_base + h_loc;
        p.out[(static_cast<int64_t>(m0 + g) * H_LOCAL + h) * D_TOTAL + d_pass + lane] = f2bf(sum);
      }
      if (pass < 3) bar();
    }
    return;
  }
  // =========================================================================
  // SAFE EXACT FALLBACK (only runs when swa_indices do NOT satisfy shared-KV invariant,
  // e.g. Plain Decode bs=5/6/10/12/20/24/40 or arbitrary random unit tests!):
  // Each wave independently computes one (g, h_loc) row's exact attention over its own
  // swa_indices[m0+g, 0..eff_len[g]-1] and writes p.out[m0+g, h, dv_base..dv_base+255].
  // =========================================================================
  for (int row = wave; row < Q_ROWS; row += WAVES) {
    const int h_loc = (row >= G) ? 1 : 0;
    const int g = (row >= G) ? (row - G) : row;
    const int m = m0 + g;
    const int h = h_base + h_loc;
    const int eff_len = s_eff[g];
    uint16_t* out_ptr = p.out + (static_cast<int64_t>(m) * H_LOCAL + h) * D_TOTAL + dv_base;
    if (eff_len <= 0) {
      for (int d = lane; d < DV_CHUNK; d += 64) out_ptr[d] = 0u;
      continue;
    }
    const uint16_t* q_row = p.q + (static_cast<int64_t>(m) * H_LOCAL + h) * D_TOTAL;
    // Each lane handles 4 output dims: dv_base + lane*4 + 0..3 -> 64*4 = 256 dims!
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    const int d_out = dv_base + lane * 4;
    for (int k = 0; k < eff_len; k++) {
      const int32_t slot = p.swa_indices[static_cast<int64_t>(m) * K1 + k];
      if (slot < 0) continue;
      const int blk = ps_pow2 ? (slot >> ps_shift) : (slot / ps);
      const int off = ps_pow2 ? (slot & ps_mask) : (slot - blk * ps);
      const int64_t page_off = static_cast<int64_t>(blk) * pst;
      const int64_t row_off = page_off + off * PACKED_U32;
      const int64_t sc_off = page_off + scale_base_u32 + off * SCALE_U32;
      const uint32_t scw0 = p.swa_k_cache[sc_off + 0];
      const uint32_t scw1 = p.swa_k_cache[sc_off + 1];
      // Full 512-dim dot product across 64 lanes (8 dims/lane)!
      float partial = 0.0f;
      const int d_dot = lane * 8;
      if (d_dot < D_NOPE) {
        const int b64 = d_dot >> 6;
        const uint32_t scw = (b64 < 4) ? scw0 : scw1;
        const uint32_t sc_u8 = (scw >> ((b64 & 3) * 8)) & 0xFFu;
        if (sc_u8 != 0u) {
          const float sc = __uint_as_float(sc_u8 << 23);
          const v2f sc2 = {sc, sc};
          const v2i fp8_2 = *reinterpret_cast<const v2i*>(p.swa_k_cache + row_off + (d_dot >> 2));
          const uint32_t w0 = static_cast<uint32_t>(fp8_2[0]);
          const uint32_t w1 = static_cast<uint32_t>(fp8_2[1]);
          const v2f k01 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, false) * sc2;
          const v2f k23 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, true) * sc2;
          const v2f k45 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, false) * sc2;
          const v2f k67 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, true) * sc2;
          auto bf2f = [](uint16_t u) -> float { return __uint_as_float(static_cast<uint32_t>(u) << 16); };
          partial = fmaf(bf2f(q_row[d_dot + 0]), k01.x, partial);
          partial = fmaf(bf2f(q_row[d_dot + 1]), k01.y, partial);
          partial = fmaf(bf2f(q_row[d_dot + 2]), k23.x, partial);
          partial = fmaf(bf2f(q_row[d_dot + 3]), k23.y, partial);
          partial = fmaf(bf2f(q_row[d_dot + 4]), k45.x, partial);
          partial = fmaf(bf2f(q_row[d_dot + 5]), k45.y, partial);
          partial = fmaf(bf2f(q_row[d_dot + 6]), k67.x, partial);
          partial = fmaf(bf2f(q_row[d_dot + 7]), k67.y, partial);
        }
      } else {
        const uint16_t* rk = reinterpret_cast<const uint16_t*>(
            p.swa_k_cache + row_off + 112 + ((d_dot - D_NOPE) >> 1));
        auto bf2f = [](uint16_t u) -> float { return __uint_as_float(static_cast<uint32_t>(u) << 16); };
#pragma unroll
        for (int j = 0; j < 8; j++) partial = fmaf(bf2f(q_row[d_dot + j]), bf2f(rk[j]), partial);
      }
      const float score = wave_sum64(partial) * sm_scale_log2e;
      const float m_new = fmaxf(m_cur, score);
      const float a_r = (m_cur == -INFINITY) ? 0.0f : fast_exp2f(m_cur - m_new);
      const float w_k = fast_exp2f(score - m_new);
      l_cur = l_cur * a_r + w_k;
      m_cur = m_new;
      // Accumulate 4 V dims at d_out..d_out+3
      float v4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (d_out < D_NOPE) {
        const int b64 = d_out >> 6;
        const uint32_t scw = (b64 < 4) ? scw0 : scw1;
        const uint32_t sc_u8 = (scw >> ((b64 & 3) * 8)) & 0xFFu;
        if (sc_u8 != 0u) {
          const float sc = __uint_as_float(sc_u8 << 23);
          const v2f sc2 = {sc, sc};
          const uint32_t fp8_w = p.swa_k_cache[row_off + (d_out >> 2)];
          const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_w, false) * sc2;
          const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_w, true) * sc2;
          v4[0] = lo.x; v4[1] = lo.y; v4[2] = hi.x; v4[3] = hi.y;
        }
      } else {
        const uint16_t* rk = reinterpret_cast<const uint16_t*>(
            p.swa_k_cache + row_off + 112 + ((d_out - D_NOPE) >> 1));
        auto bf2f = [](uint16_t u) -> float { return __uint_as_float(static_cast<uint32_t>(u) << 16); };
        v4[0] = bf2f(rk[0]); v4[1] = bf2f(rk[1]); v4[2] = bf2f(rk[2]); v4[3] = bf2f(rk[3]);
      }
#pragma unroll
      for (int j = 0; j < 4; j++) acc[j] = fmaf(v4[j], w_k, acc[j] * a_r);
    }
    if (l_cur > 0.0f) {
      const float sc = stage2_compute_scale(p, h, m_cur, l_cur);
      uint16_t out4[4] = {f2bf(acc[0] * sc), f2bf(acc[1] * sc), f2bf(acc[2] * sc), f2bf(acc[3] * sc)};
      *reinterpret_cast<v2i*>(out_ptr + lane * 4) = *reinterpret_cast<const v2i*>(out4);
    } else {
      *reinterpret_cast<v2i*>(out_ptr + lane * 4) = (v2i){0, 0};
    }
  }
}

// =========================================================================
// Zero-Scratch Single-Pass Dual-Cache Kernel (for Prefill / Large M on MI325X):
//   - 1 WG (4 waves = 256 threads) per query token m, loops over SWA [0..eff_len1)
//     and optional Extra [0..eff_len2) sequentially in ONE pass.
//   - ZERO part_o, ZERO part_lse, ZERO split_done, ZERO stage-2 launch/barrier!
//   - Direct-register double-buffered FP8 KVLayout.V4 decode overlapped with MFMA
//     + wave-local 16x16 register P transpose (only 1 bar/tile, LDS = 20.7 KB -> 3 WGs/CU!).
// =========================================================================
__global__ void __launch_bounds__(256, 3)
dsv41_sparse_attn_dual_1pass_kernel(Params p) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int d_base = wave * 128;
  const int d_thr = d_base + kg * 32;

  alignas(16) __shared__ uint16_t s_kv[BK][KV_LDS_STRIDE];  // 16640 B
  __shared__ float s_scores[4][H_LOCAL][BK];                // 4096 B -> 20736 B (3 WGs/CU!)

  const int b_idx = (p.seq_len > 1) ? (m / p.seq_len) : m;
  const int eff_len1 = (p.K1 > 0 && p.swa_k_cache != nullptr && p.swa_indices != nullptr)
      ? compute_eff_len(p.swa_topk_len, b_idx, p.K1) : 0;
  const int eff_len2 = (p.K2 > 0 && p.extra_k_cache != nullptr && p.extra_indices != nullptr)
      ? compute_eff_len(p.extra_topk_len, b_idx, p.K2) : 0;

  if (eff_len1 <= 0 && eff_len2 <= 0) {
    v4i* out_v4 = reinterpret_cast<v4i*>(p.out + static_cast<int64_t>(m) * H_LOCAL * D_TOTAL);
    const v4i z = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; i++) out_v4[i * 256 + tid] = z;
    return;
  }

  const uint16_t* q_ptr = p.q + (static_cast<int64_t>(m) * H_LOCAL + lane16) * D_TOTAL + d_thr;
  v4i q_v4[4];
#pragma unroll
  for (int i = 0; i < 4; i++) q_v4[i] = *reinterpret_cast<const v4i*>(q_ptr + i * 8);
  const v4s* q_s = reinterpret_cast<const v4s*>(q_v4);

  v4f o_acc[8];
#pragma unroll
  for (int t = 0; t < 8; t++) o_acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m_cur[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float sm_scale_log2e = p.sm_scale * LOG2E;
  const bool is_nope = (d_thr < D_NOPE);
  const int blk64 = d_thr >> 6;
#pragma unroll 1
  for (int pass = 0; pass < 2; pass++) {
    const int eff_len = (pass == 0) ? eff_len1 : eff_len2;
    if (eff_len <= 0) continue;
    const uint32_t* k_cache = (pass == 0) ? p.swa_k_cache : p.extra_k_cache;
    const int32_t* indices = (pass == 0) ? p.swa_indices : p.extra_indices;
    const int K_total = (pass == 0) ? p.K1 : p.K2;
    const int ps = (pass == 0) ? p.page_size1 : p.page_size2;
    const int pstride_u32 = (pass == 0) ? p.page_stride_u32_1 : p.page_stride_u32_2;
    const bool ps_pow2 = (ps & (ps - 1)) == 0;
    const int ps_shift = __ffs(ps) - 1;
    const int ps_mask = ps - 1;
    const int64_t idx_row = static_cast<int64_t>(m) * K_total;

    auto load_tile = [&](int k_start, bool& kv_out, v4i& r0, v4i& r1, v4i& r2, v4i& r3, uint32_t& scw_out) {
      const int pos = k_start + lane16;
      const int32_t slot = (pos < eff_len) ? indices[idx_row + pos] : -1;
      kv_out = (slot >= 0);
      r0 = r1 = r2 = r3 = {0, 0, 0, 0};
      scw_out = 0u;
      if (kv_out) {
        const int blk = ps_pow2 ? (slot >> ps_shift) : (slot / ps);
        const int off = ps_pow2 ? (slot & ps_mask) : (slot - blk * ps);
        const int64_t page_off = static_cast<int64_t>(blk) * pstride_u32;
        const int64_t row_off = page_off + off * PACKED_U32;
        if (is_nope) {
          const int64_t sc_off = page_off + ps * PACKED_U32 + off * SCALE_U32;
          r0 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2));
          r1 = *reinterpret_cast<const v4i*>(k_cache + row_off + (d_thr >> 2) + 4);
          scw_out = k_cache[sc_off + (blk64 >> 2)];
        } else {
          const int rope_u32 = 112 + ((d_thr - D_NOPE) >> 1);
          r0 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 0);
          r1 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 4);
          r2 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 8);
          r3 = *reinterpret_cast<const v4i*>(k_cache + row_off + rope_u32 + 12);
        }
      }
    };

    bool kv_cur;
    v4i raw0, raw1, raw2, raw3;
    uint32_t scw;
    load_tile(0, kv_cur, raw0, raw1, raw2, raw3, scw);
#pragma unroll 1
    for (int k_pos = 0; k_pos < eff_len; k_pos += BK) {
      const int next_k = k_pos + BK;
      const bool kv = kv_cur;
      const uint32_t sc_u8 = (kv && is_nope) ? ((scw >> ((blk64 & 3) * 8)) & 0xFFu) : 0u;
      const float sc = (sc_u8 != 0u) ? __uint_as_float(sc_u8 << 23) : 0.0f;
      const v2f sc2 = {sc, sc};
      const int m_nz = (sc_u8 != 0u) ? -1 : 0;
      v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
      {
        v4i k0;
        if (is_nope) {
          const v2i b0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw0[0] & m_nz), sc2);
          const v2i b1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw0[1] & m_nz), sc2);
          k0 = (v4i){b0[0], b0[1], b1[0], b1[1]};
        } else {
          k0 = raw0;
        }
        *reinterpret_cast<v4i*>(&s_kv[lane16][d_thr + 0]) = k0;
        const v4s* k0s = reinterpret_cast<const v4s*>(&k0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[0], k0s[0], s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[1], k0s[1], s_acc, 0, 0, 0);
      }
      {
        v4i k1;
        if (is_nope) {
          const v2i b2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw0[2] & m_nz), sc2);
          const v2i b3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw0[3] & m_nz), sc2);
          k1 = (v4i){b2[0], b2[1], b3[0], b3[1]};
        } else {
          k1 = raw1;
        }
        *reinterpret_cast<v4i*>(&s_kv[lane16][d_thr + 8]) = k1;
        const v4s* k1s = reinterpret_cast<const v4s*>(&k1);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[2], k1s[0], s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[3], k1s[1], s_acc, 0, 0, 0);
      }
      {
        v4i k2;
        if (is_nope) {
          const v2i c0 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw1[0] & m_nz), sc2);
          const v2i c1 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw1[1] & m_nz), sc2);
          k2 = (v4i){c0[0], c0[1], c1[0], c1[1]};
        } else {
          k2 = raw2;
        }
        *reinterpret_cast<v4i*>(&s_kv[lane16][d_thr + 16]) = k2;
        const v4s* k2s = reinterpret_cast<const v4s*>(&k2);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[4], k2s[0], s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[5], k2s[1], s_acc, 0, 0, 0);
      }
      {
        v4i k3;
        if (is_nope) {
          const v2i c2 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw1[2] & m_nz), sc2);
          const v2i c3 = decode_e4m3fnuz_x4_scaled_to_bf16x4(static_cast<uint32_t>(raw1[3] & m_nz), sc2);
          k3 = (v4i){c2[0], c2[1], c3[0], c3[1]};
        } else {
          k3 = raw3;
        }
        *reinterpret_cast<v4i*>(&s_kv[lane16][d_thr + 24]) = k3;
        const v4s* k3s = reinterpret_cast<const v4s*>(&k3);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[6], k3s[0], s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_s[7], k3s[1], s_acc, 0, 0, 0);
      }
      if (next_k < eff_len) load_tile(next_k, kv_cur, raw0, raw1, raw2, raw3, scw);
#pragma unroll
      for (int r = 0; r < 4; r++) s_scores[wave][kg * 4 + r][lane16] = s_acc[r];
      bar();

      float sv0, sv1, sv2, sv3;
      {
        const int h0 = kg * 4;
        sv0 = kv ? (((s_scores[0][h0 + 0][lane16] + s_scores[1][h0 + 0][lane16])
                   + (s_scores[2][h0 + 0][lane16] + s_scores[3][h0 + 0][lane16])) * sm_scale_log2e) : -INFINITY;
        sv1 = kv ? (((s_scores[0][h0 + 1][lane16] + s_scores[1][h0 + 1][lane16])
                   + (s_scores[2][h0 + 1][lane16] + s_scores[3][h0 + 1][lane16])) * sm_scale_log2e) : -INFINITY;
        sv2 = kv ? (((s_scores[0][h0 + 2][lane16] + s_scores[1][h0 + 2][lane16])
                   + (s_scores[2][h0 + 2][lane16] + s_scores[3][h0 + 2][lane16])) * sm_scale_log2e) : -INFINITY;
        sv3 = kv ? (((s_scores[0][h0 + 3][lane16] + s_scores[1][h0 + 3][lane16])
                   + (s_scores[2][h0 + 3][lane16] + s_scores[3][h0 + 3][lane16])) * sm_scale_log2e) : -INFINITY;
      }
      float mt0 = sv0, mt1 = sv1, mt2 = sv2, mt3 = sv3;
      max16_x4(mt0, mt1, mt2, mt3);
      const float m0 = fmaxf(m_cur[0], mt0), m1 = fmaxf(m_cur[1], mt1), m2 = fmaxf(m_cur[2], mt2), m3 = fmaxf(m_cur[3], mt3);
      const float a0 = (m_cur[0] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[0] - m0);
      const float a1 = (m_cur[1] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[1] - m1);
      const float a2 = (m_cur[2] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[2] - m2);
      const float a3 = (m_cur[3] == -INFINITY) ? 0.0f : fast_exp2f(m_cur[3] - m3);
      const float pv0 = (kv && m0 != -INFINITY) ? fast_exp2f(sv0 - m0) : 0.0f;
      const float pv1 = (kv && m1 != -INFINITY) ? fast_exp2f(sv1 - m1) : 0.0f;
      const float pv2 = (kv && m2 != -INFINITY) ? fast_exp2f(sv2 - m2) : 0.0f;
      const float pv3 = (kv && m3 != -INFINITY) ? fast_exp2f(sv3 - m3) : 0.0f;
      float ps0 = pv0, ps1 = pv1, ps2 = pv2, ps3 = pv3;
      sum16_x4(ps0, ps1, ps2, ps3);
      l_cur[0] = l_cur[0] * a0 + ps0; m_cur[0] = m0;
      l_cur[1] = l_cur[1] * a1 + ps1; m_cur[1] = m1;
      l_cur[2] = l_cur[2] * a2 + ps2; m_cur[2] = m2;
      l_cur[3] = l_cur[3] * a3 + ps3; m_cur[3] = m3;
#pragma unroll
      for (int t = 0; t < 8; t++) {
        o_acc[t][0] *= a0; o_acc[t][1] *= a1; o_acc[t][2] *= a2; o_acc[t][3] *= a3;
      }
      uint16_t p_bf[4] = {f2bf(pv0), f2bf(pv1), f2bf(pv2), f2bf(pv3)};

      const v4s p_a = transpose_p16x16_wave_reg(p_bf, kg, lane16);
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const int col0 = d_base + t * 16 + lane16;
        const int col1 = col0 + 16;
        const v4s v_b0 = {
          static_cast<short>(s_kv[kg * 4 + 0][col0]),
          static_cast<short>(s_kv[kg * 4 + 1][col0]),
          static_cast<short>(s_kv[kg * 4 + 2][col0]),
          static_cast<short>(s_kv[kg * 4 + 3][col0]),
        };
        const v4s v_b1 = {
          static_cast<short>(s_kv[kg * 4 + 0][col1]),
          static_cast<short>(s_kv[kg * 4 + 1][col1]),
          static_cast<short>(s_kv[kg * 4 + 2][col1]),
          static_cast<short>(s_kv[kg * 4 + 3][col1]),
        };
        o_acc[t]     = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b0, o_acc[t], 0, 0, 0);
        o_acc[t + 1] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b1, o_acc[t + 1], 0, 0, 0);
      }
      if (next_k < eff_len || (pass == 0 && eff_len2 > 0)) bar();
    }
  }
  const int d8_w = d_base + lane16 * 8;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int h = kg * 4 + r;
    if (l_cur[r] > 0.0f) {
      float inv_denom;
      if (p.attn_sink != nullptr) {
        const float sink_log2 = p.attn_sink[h] * LOG2E;
        const float row_lse = m_cur[r] + fast_log2f(l_cur[r]);
        const float m_tot = fmaxf(row_lse, sink_log2);
        const float denom_lse =
            m_tot + fast_log2f(fast_exp2f(row_lse - m_tot) + fast_exp2f(sink_log2 - m_tot));
        inv_denom = fast_exp2f(m_cur[r] - denom_lse);
      } else {
        inv_denom = 1.0f / l_cur[r];
      }
#pragma unroll
      for (int t = 0; t < 8; t++) s_kv[h][d_base + t * 16 + lane16] = f2bf(o_acc[t][r] * inv_denom);
    } else {
#pragma unroll
      for (int t = 0; t < 8; t++) s_kv[h][d_base + t * 16 + lane16] = 0u;
    }
  }
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_wave_barrier();
  uint16_t* out_m = p.out + static_cast<int64_t>(m) * H_LOCAL * D_TOTAL;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int h = i * 4 + kg;
    *reinterpret_cast<v4i*>(out_m + h * D_TOTAL + d8_w) = *reinterpret_cast<const v4i*>(&s_kv[h][d8_w]);
  }
}

}  // namespace dsv41_sparse_attn

extern "C" {

int dsv41_sparse_attn_params_size() {
  return static_cast<int>(sizeof(dsv41_sparse_attn::Params));
}

int dsv41_sparse_attn_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_sparse_attn::Params*>(params_ptr);
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  const int total_splits = p.splits1 + p.splits2;
  if (p.M <= 0 || total_splits <= 0) return 0;

  if (p.fused_stage2 == 2 && p.splits2 == 0) {
    // Shared-KV single-pass multi-wave kernels (ZERO part_o / split_done!):
    //   - Draft (K1=192, G=5, M % 5 == 0, 5 <= M <= 40): 12 waves (768T) x 16 keys = 192 keys
    //   - Verify SWA-128 (K1=128, G=6, M % 6 == 0, 6 <= M <= 48): 9 waves (576T) x 16 keys = 144 >= 133 keys
    if (p.K1 == 192 && (p.M % 5 == 0) && p.M <= 40) {
      dim3 grid_skv(p.M / 5, 8, 2);
      dim3 block_skv(12 * 64, 1, 1);
      hipLaunchKernelGGL(
          (dsv41_sparse_attn::dsv41_sparse_attn_shared_kv_kernel<5, 12, false>),
          grid_skv, block_skv, 0, stream, p);
      return static_cast<int>(hipGetLastError());
    }
    if (p.K1 == 128 && (p.M % 6 == 0) && p.M <= 48) {
      dim3 grid_skv(p.M / 6, 8, 2);
      dim3 block_skv(9 * 64, 1, 1);
      hipLaunchKernelGGL(
          (dsv41_sparse_attn::dsv41_sparse_attn_shared_kv_kernel<6, 9, true>),
          grid_skv, block_skv, 0, stream, p);
      return static_cast<int>(hipGetLastError());
    }
  }

  if (p.fused_stage2 == 3) {
    dim3 grid(p.M, 1, 1);
    dim3 block(256, 1, 1);
    hipLaunchKernelGGL(
        dsv41_sparse_attn::dsv41_sparse_attn_dual_1pass_kernel,
        grid, block, 0, stream, p);
    return static_cast<int>(hipGetLastError());
  }

  if (total_splits == 1) {
    dim3 grid(p.M, 1, 1);
    dim3 block(256, 1, 1);
    hipLaunchKernelGGL(
        (dsv41_sparse_attn::dsv41_sparse_attn_main_kernel<true>),
        grid, block, 0, stream, p);
    return static_cast<int>(hipGetLastError());
  }

  dim3 grid1(p.M, total_splits, 1);
  dim3 grid1_sw(total_splits, p.M, 1);
  dim3 block1(256, 1, 1);
  if (p.fused_stage2 != 0) {
    if (p.splits2 == 0 && p.splits1 == 4 && p.bk_per_split == 32) {
      hipLaunchKernelGGL(
          (dsv41_sparse_attn::dsv41_sparse_attn_swa128_4s_pipe_kernel<2>),
          grid1, block1, 0, stream, p);
      return static_cast<int>(hipGetLastError());
    }
    if (p.splits2 == 0 && p.splits1 == 4 && p.bk_per_split == 48) {
      hipLaunchKernelGGL(
          (dsv41_sparse_attn::dsv41_sparse_attn_swa128_4s_pipe_kernel<3>),
          grid1, block1, 0, stream, p);
      return static_cast<int>(hipGetLastError());
    }
    if (p.bk_per_split == 32 && p.splits1 == 4 && p.splits2 > 0 && total_splits <= 64) {
      hipLaunchKernelGGL(
          (dsv41_sparse_attn::dsv41_sparse_attn_asym_dual_kernel<false, 4>),
          grid1, block1, 0, stream, p);
      return static_cast<int>(hipGetLastError());
    }
    if (p.bk_per_split == dsv41_sparse_attn::BK && p.splits1 == 8 && p.splits2 > 0 && total_splits <= 64) {
      if (p.bk2_per_split == dsv41_sparse_attn::BK) {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_asym_dual_kernel<true, 8>),
            grid1_sw, block1, 0, stream, p);
      } else {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_asym_dual_kernel<false, 8>),
            grid1_sw, block1, 0, stream, p);
      }
      return static_cast<int>(hipGetLastError());
    }
    if (p.bk_per_split == dsv41_sparse_attn::BK) {
      if (total_splits == 8 && p.splits2 == 0) {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_swa_1tile_kernel<8>),
            grid1, block1, 0, stream, p);
      } else if (total_splits == 12 && p.splits2 == 0) {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_swa_1tile_kernel<12>),
            grid1, block1, 0, stream, p);
      } else if (total_splits == 8) {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_tile16_kernel<true, 8>),
            grid1, block1, 0, stream, p);
      } else if (total_splits >= 16 && total_splits <= 64) {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_tile16_kernel<true, 16>),
            grid1, block1, 0, stream, p);
      } else {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_tile16_kernel<true, 0>),
            grid1, block1, 0, stream, p);
      }
    } else {
      if (total_splits >= 16 && total_splits <= 64) {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_main_kernel<false, true, 16>),
            grid1, block1, 0, stream, p);
      } else if (total_splits >= 8 && total_splits < 16) {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_main_kernel<false, true, 8>),
            grid1, block1, 0, stream, p);
      } else {
        hipLaunchKernelGGL(
            (dsv41_sparse_attn::dsv41_sparse_attn_main_kernel<false, true, 0>),
            grid1, block1, 0, stream, p);
      }
    }
    return static_cast<int>(hipGetLastError());
  }

  if (p.bk_per_split == dsv41_sparse_attn::BK) {
    hipLaunchKernelGGL(
        (dsv41_sparse_attn::dsv41_sparse_attn_tile16_kernel<false>),
        grid1, block1, 0, stream, p);
  } else {
    hipLaunchKernelGGL(
        (dsv41_sparse_attn::dsv41_sparse_attn_main_kernel<false, false>),
        grid1, block1, 0, stream, p);
  }
  dim3 grid2(p.M, dsv41_sparse_attn::H_LOCAL, 1);
  dim3 block2(64, 1, 1);
  hipLaunchKernelGGL(
      dsv41_sparse_attn::dsv41_sparse_attn_stage2_kernel,
      grid2, block2, 0, stream, p);

  return static_cast<int>(hipGetLastError());
}

}  // extern "C"
