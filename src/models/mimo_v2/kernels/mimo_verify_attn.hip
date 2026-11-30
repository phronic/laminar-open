// SPDX-License-Identifier: Apache-2.0
// V11 Ultra-Fast Zero-Gather CDNA3 MFMA Verify/Decode Attention for MiMo-V2.6 on gfx942.
// Drop-in replacement for `sglang/kernels/jit/csrc/attention/mimo_verify_attn.hip` (exact same Params ABI & C entrypoints).
//
// Key Optimizations vs V10:
//   1. SWA-128 (`mimo_verify_attn_swa_1pass_dv` + general `mimo_verify_attn_swa_9wave`):
//      - 9-wave (576 threads) single-pass kernel: `128 + 16 = 144 = 9 * 16` -> EVERY wave computes 1 block
//        in parallel with ZERO loop-carried rescaling and ZERO wave-0 2x tail!
//      - Split-D_V=32 (`dim3(bs, nq, 4)` = 64..256 WGs for bs=1..4) and Split-D_V=64 (`dim3(bs, nq, 2)` for bs=5..12):
//        4x more CUs utilized at bs=1, 4x fewer V loads/WG, 4x fewer PV MFMAs/WG, 25 KB non-overlapping LDS ->
//        ONLY ONE `__syncthreads()` in the entire kernel (FP32 exact reduction!), 69 VGPRs, 5 waves/SIMD!
//      - Zero-waitcnt DPP `max16`/`sum16` (`v_max_f32_dpp` / `v_add_f32_dpp` via `quad_perm` + `row_ror:4/8`),
//        DPP V-transpose, single-instruction `fast_exp2f` (`v_exp_f32_e32`), `fast_rcpf`, slot-first load scheduling!
//   2. Full Attention (`mimo_verify_attn_split_stage1` + `mimo_verify_attn_split_stage2`):
//      - Eliminated 180 VGPR copies/block caused by divergent `if (q_m < q_len)` around `acc[t][r] *= rescale`
//        (branchless softmax -> VGPRs cut from 224 -> ~123, 0 spills)!
//      - Decoupled `q_reg` from LLVM vmcnt tracker + double-buffered bank-conflict-free `s_k[2][16][49]` & `s_v[2][4][128]`
//        (1 barrier per 16 tokens instead of 2; eliminates 16-way `s_k` bank conflict & inner-loop `vmcnt` stalls)!
//      - Preloaded `s_slot[512]` (int32, 2 KB LDS) overlapping Q loads -> ZERO slot loads/stalls inside inner loop up to 155K ctx!
//      - Normalized FP16 `part_o` in coalesced `[seq][m][qh][sp][128]` layout + `part_ml[seq][m][qh][sp][2]` ->
//        2x less Stage 1 write & Stage 2 read HBM traffic, 100% coalesced Stage 2 reads!
//      - GPU-side `active_splits` early-exit in BOTH Stage 1 and Stage 2 -> ZERO wasted `part_o` writes/reads at short ctx!
//      - Split-D_V=64 Stage 2 (`dim3(bs, nq, max_q_len * 2)` = 256 WGs at bs=1, 64 split-groups/WG, 4x unrolled back-to-back
//        `v4i` loads, intra-wave shuffle reduce -> 7 KB LDS, 8 waves/SIMD, 2.5x faster Stage 2)!
//   3. DFlash Non-Causal SWA-1024 Draft Attention (`d_qk=128, is_causal=0`):
//      - Uses the same stall-free, branchless, DPP, double-buffered Stage 1 + Split-D_V=64 FP16 Stage 2,
//        and opportunistically bumps `eff_splits` up to 64 (when `bs * 64 <= MAX_SPLITS`) inside C++!

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include "megakernel_model_spec.cuh"

namespace mimo_verify_attn {

constexpr int D_QK = SPEC_HEAD_DIM;  // 192
constexpr int D_V = SPEC_VHEAD;      // 128
constexpr int BK = 16;
constexpr int MAX_SPLITS = 608;
constexpr float LOG2E = 1.44269504088896340736f;

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));
typedef short v4s __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float load_sink(const void* sinks, int h, int sink_is_bf16) {
  return sink_is_bf16 ? bf2f(reinterpret_cast<const uint16_t*>(sinks)[h])
                      : reinterpret_cast<const float*>(sinks)[h];
}
__device__ __forceinline__ float fast_exp2f(float x) { return __builtin_amdgcn_exp2f(x); }
__device__ __forceinline__ float fast_rcpf(float x) { return __builtin_amdgcn_rcpf(x); }

template <int CTRL>
__device__ __forceinline__ float dpp_mov(float v) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, true));
}
// Zero-waitcnt 16-lane DPP butterfly max & sum (4 ALU cycles, zero LDS/bpermute!)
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
__device__ __forceinline__ float max_g4_row(float v) {
  v = fmaxf(v, dpp_mov<0x124>(v));
  v = fmaxf(v, dpp_mov<0x128>(v));
  return v;
}
__device__ __forceinline__ float sum_g4_row(float v) {
  v += dpp_mov<0x124>(v);
  v += dpp_mov<0x128>(v);
  return v;
}
__device__ __forceinline__ float readlane_f(float v, int src) {
  return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), src));
}
__device__ __forceinline__ int64_t load_idx(const void* ptr, int64_t i, int is_i64) {
  return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                : (int64_t)reinterpret_cast<const int32_t*>(ptr)[i];
}
__device__ __forceinline__ v4s s01(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s s23(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }

// Native CDNA3 (gfx942) FP8 -> BF16 lossless in-register dequantization:
//   KV_FP8 = 1: torch.float8_e4m3fnuz (bias=8, max=240, 0x80=NaN) -> native v_cvt_pk_f32_fp8
//   KV_FP8 = 2: torch.float8_e4m3fn   (bias=7, max=448, 0x80=-0.0) -> clear 0x80 to 0x00, native v_cvt_pk_f32_fp8, fold x2 into scale!
__device__ __forceinline__ uint32_t sanitize_e4m3fn_u32(uint32_t u) {
  const uint32_t nz = (u & 0x7f7f7f7fu) + 0x7f7f7f7fu;
  return u & (nz | 0x7f7f7f7fu);
}
template <int KV_FP8>
__device__ __forceinline__ v4s fp8x4_to_bf16x4(uint32_t u) {
  if constexpr (KV_FP8 == 2) u = sanitize_e4m3fn_u32(u);
  const v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u, false);
  const v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u, true);
  const uint32_t b0 = __builtin_amdgcn_perm(__float_as_uint(f0[1]), __float_as_uint(f0[0]), 0x07060302u);
  const uint32_t b1 = __builtin_amdgcn_perm(__float_as_uint(f1[1]), __float_as_uint(f1[0]), 0x07060302u);
  return __builtin_bit_cast(v4s, (v2i){(int)b0, (int)b1});
}
template <int KV_FP8>
__device__ __forceinline__ v2i fp8x4_to_v2i(uint32_t u) {
  if constexpr (KV_FP8 == 2) u = sanitize_e4m3fn_u32(u);
  const v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u, false);
  const v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u, true);
  const uint32_t b0 = __builtin_amdgcn_perm(__float_as_uint(f0[1]), __float_as_uint(f0[0]), 0x07060302u);
  const uint32_t b1 = __builtin_amdgcn_perm(__float_as_uint(f1[1]), __float_as_uint(f1[0]), 0x07060302u);
  return (v2i){(int)b0, (int)b1};
}
template <int KV_FP8>
__device__ __forceinline__ v4i fp8x8_to_v4i(uint64_t u64) {
  const v2i lo = fp8x4_to_v2i<KV_FP8>((uint32_t)u64);
  const v2i hi = fp8x4_to_v2i<KV_FP8>((uint32_t)(u64 >> 32));
  return (v4i){lo.x, lo.y, hi.x, hi.y};
}

struct Params {
  const uint16_t* q;          // [M, nq, D_QK] bf16 (192 for target, 128 for DFlash draft)
  const uint16_t* k_cache;    // [num_slots, nkv, D_QK] bf16
  const uint16_t* v_cache;    // [num_slots, nkv, 128] bf16
  const void* qo_indptr;      // [bs + 1] int32 or int64 (nullptr -> uniform q_len)
  const void* kv_indptr;      // [bs + 1] int32 or int64 (prefix kv counts in kv_indices)
  const void* kv_indices;     // [total_prefix] int32 or int64
  const void* cache_loc;      // [M] int32 or int64 (extend slots; nullptr when decode already in kv_indices)
  const void* sinks;          // [nq] bf16 or fp32, or nullptr
  uint16_t* out;              // [M, nq, 128] bf16
  float* part_o;              // [bs, S, max_q, nq, 128] (reinterpreted internally as __half* coalesced [bs, max_q, nq, S, 128])
  float* part_ml;             // [bs, S, max_q, nq, 2]   (coalesced [bs, max_q, nq, S, 2])
  int64_t k_stride0;
  int64_t v_stride0;
  int bs;
  int max_q_len;              // <= 16
  int nq;
  int nkv;
  int sliding_window;         // >0 (e.g. 128 or 1024) or -1
  int num_splits;             // 1 for single-launch SWA, or 2..608 for Split-KV
  int kv_idx_i64;             // bit0=kv_indices_i64, bit1=qo_indptr_i64, bit2=kv_indptr_i64
  int loc_i64;                // 1 if cache_loc is int64, 0 if int32
  int sink_bf16;              // 1 if sinks is bf16, 0 if fp32
  int append_extend_kv;       // 1 for target_verify (prefix in kv_indices + extend in cache_loc), 0 for draft_extend/decode
  int d_qk;                   // 192 (target MiMo) or 128 (DFlash draft)
  int is_causal;              // 1 (target verify/decode) or 0 (DFlash non-causal draft)
  float sm_scale;
  int kv_fp8;                 // 0=BF16, 1=float8_e4m3fnuz, 2=float8_e4m3fn
  const float* k_scale;       // optional [nkv] or [1] fp32 per-head/scalar K scale (nullptr -> use k_scale_val)
  const float* v_scale;       // optional [nkv] or [1] fp32 per-head/scalar V scale (nullptr -> use v_scale_val)
  float k_scale_val;          // scalar fallback K scale (default 1.0f)
  float v_scale_val;          // scalar fallback V scale (default 1.0f)
  int k_scale_per_head;       // 1 if k_scale has [nkv] elements, 0 if scalar [1]
  int v_scale_per_head;       // 1 if v_scale has [nkv] elements, 0 if scalar [1]
  uint32_t* done_cnt;         // zero-initialized epoch and split flags, DONE_GRP_STRIDE words per group
};
static_assert(sizeof(Params) == 200, "AQL verify-attention kernarg ABI changed");

template <int KV_FP8>
__device__ __forceinline__ float get_k_scale(const Params& p, int kvh) {
  if constexpr (KV_FP8 == 0) {
    return 1.f;
  } else {
    float s = p.k_scale ? p.k_scale[p.k_scale_per_head ? kvh : 0] : p.k_scale_val;
    if constexpr (KV_FP8 == 2) s *= 2.f;  // e4m3fn bias=7 vs fnuz bias=8 -> exact x2
    return s;
  }
}
template <int KV_FP8>
__device__ __forceinline__ float get_v_scale(const Params& p, int kvh) {
  if constexpr (KV_FP8 == 0) {
    return 1.f;
  } else {
    float s = p.v_scale ? p.v_scale[p.v_scale_per_head ? kvh : 0] : p.v_scale_val;
    if constexpr (KV_FP8 == 2) s *= 2.f;  // e4m3fn bias=7 vs fnuz bias=8 -> exact x2
    return s;
  }
}

// Coherent L2/MALL (SC1) buffer helpers for 1-launch fused Stage 1+2 (last-split-reduces-in-place).
enum { A_SC0 = 1, A_SC1 = 16 };
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_rsrc(const void* p) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), 0, 0x7fffffff, 0x20000);
}
typedef unsigned int v2u __attribute__((ext_vector_type(2)));
__device__ __forceinline__ void st_b64_sc1(uint64_t v, __amdgpu_buffer_rsrc_t r, int byte_off) {
  __builtin_amdgcn_raw_buffer_store_b64(__builtin_bit_cast(v2u, v), r, byte_off, 0, A_SC1);
}
__device__ __forceinline__ void st_b128_sc1(v4i v, __amdgpu_buffer_rsrc_t r, int byte_off) {
  __builtin_amdgcn_raw_buffer_store_b128(v, r, byte_off, 0, A_SC1);
}

// ============================================================================
// ZERO-ATOMIC Self-Advancing Epoch + 64B-Padded Per-Split SC1 Flag Reduction
// ============================================================================
// Layout in `p.done_cnt` per group `grp_id` (stride DONE_GRP_STRIDE = 16 + MAX_SPLITS * 16 = 9744 uint32):
//   grp_ptr[0]             : monotonic per-group epoch (64B-isolated in [0..15])
//   grp_ptr[16 + sp * 16]  : 64B-padded per-split SC1 completion flag (`sp` in 0..607, zero false sharing!)
//
// Protocol (ZERO atomics, ZERO buffer_wbl2, ZERO host memset, 100% HIP-graph replay safe):
//   1. Entry (before Stage 1): `tid == 0` reads `my_ep = ld_epoch_sc1(grp_ptr) + 1`.
//   2. After Stage 1 writes `(part_ml, part_o)` with `A_SC1` + `s_waitcnt vmcnt(0)` + `__syncthreads()`:
//      `tid == 0` writes `grp_ptr[16 + local_sp * 16] = ep` (agent-scope SC1 store).
//   3. Only the LAST `n_red = min(active_splits, max_red)` splits stay to reduce; all earlier splits exit!
//   4. Wave 0 of each reducer polls all `active_splits` 64B-padded flags in parallel (64 lanes) until == `ep`.
//   5. Reducer 0 (`rid == 0 && lane == 0`) advances `grp_ptr[0] = ep` after observing all flags == `ep`.
//   6. Reducers execute `buffer_inv sc0` + `s_waitcnt vmcnt(0)` and run L1-cached DV=32 online-softmax reduction!
// ============================================================================
constexpr int DONE_GRP_STRIDE = 16 + MAX_SPLITS * 16;

__device__ __forceinline__ uint32_t ld_epoch_sc1(const uint32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ uint32_t ld_u32_poll_sc1(const uint32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Publish 64B-padded split completion flag & wait for all `active_splits` flags == `ep` (ZERO atomics!).
// Returns `rid` in `[0, n_red - 1]` if this WG participates in reduction, or `-1` to exit.
__device__ __forceinline__ int za_publish_and_wait(
    uint32_t* grp_ptr,
    uint32_t ep,
    int local_sp,
    int active_splits,
    int max_red,
    int tid,
    int wave,
    int lane,
    int& out_n_red) {
  const int n_red = min(active_splits, max_red);
  out_n_red = n_red;
  if (tid == 0) {
    __hip_atomic_store(grp_ptr + 16 + local_sp * 16, ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  const int first_red = active_splits - n_red;
  if (local_sp < first_red) return -1;
  const int rid = local_sp - first_red;
  if (wave == 0) {
    for (int f = lane; f < active_splits; f += 64) {
      while (ld_u32_poll_sc1(grp_ptr + 16 + f * 16) != ep) {
        asm volatile("" ::: "memory");
      }
    }
    asm volatile("" ::: "memory");
    if (rid == 0 && lane == 0) {
      __hip_atomic_store(grp_ptr, ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  __syncthreads();
  asm volatile("buffer_inv sc0\ns_waitcnt vmcnt(0)" ::: "memory");
  return rid;
}

// Ultra-fast 0-LDS split-DV=32 wave reducer (16 split-groups x 4 lanes x 8 dims = 32 dims/wave!)
// Matches the exact throughput of `mimo_verify_attn_flat_q8_coalesced_s2<DV_CHUNK=32>`:
//   - `active_splits <= 32` (DFlash SWA-1024, Full-Attn <= 4K): ONLY 2 `v4i` loads per lane!
//   - `active_splits <= 64` (Full-Attn 8K): ONLY 4 `v4i` loads per lane!
//   - `active_splits > 64` (Full-Attn 16K): 16 split-groups in parallel (2x-unrolled)!
//   - Zero-waitcnt DPP `sum_g4_row` + 2 shfl_xor -> ~1.5 us total!
__device__ __forceinline__ void reduce_one_dv32_wave(
    const Params& p,
    int out_row,
    int qh,
    int dv_blk,
    size_t base_row,
    int active_splits,
    int lane) {
  constexpr int LANES_PER_GRP = 4;  // 4 lanes * 8 dims = 32 dims
  constexpr int N_GRPS = 16;        // 16 split-groups per 64-lane wave!
  const int grp = lane >> 2;        // 0..15
  const int l_in = lane & 3;        // 0..3
  const float2* ml_ptr = reinterpret_cast<const float2*>(p.part_ml + base_row * 2);
  const __half* o_base = reinterpret_cast<const __half*>(p.part_o) + base_row * D_V + dv_blk * 32 + l_in * 8;
  const float sink_log2 = p.sinks ? (load_sink(p.sinks, qh, p.sink_bf16) * LOG2E) : -1e30f;

  if (active_splits <= 32) {
    const float2 my_ml = (lane < active_splits) ? ml_ptr[lane] : make_float2(-1e30f, 0.f);
    const bool ok0 = (grp < active_splits);
    const bool ok1 = (grp + N_GRPS < active_splits);
    const v4i r0 = ok0 ? *reinterpret_cast<const v4i*>(o_base + (size_t)grp * D_V) : (v4i){0, 0, 0, 0};
    const v4i r1 = ok1 ? *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS) * D_V) : (v4i){0, 0, 0, 0};
    float mg = p.sinks ? fmaxf(my_ml.x, sink_log2) : my_ml.x;
    mg = max16(mg);
    mg = fmaxf(mg, __shfl_xor(mg, 16));
    mg = fmaxf(mg, __shfl_xor(mg, 32));
    const float my_w = (my_ml.x > -1e20f) ? (fast_exp2f(my_ml.x - mg) * my_ml.y) : 0.f;
    float tot_den = sum16(my_w);
    tot_den += __shfl_xor(tot_den, 16);
    tot_den += __shfl_xor(tot_den, 32);
    if (p.sinks) tot_den += fast_exp2f(sink_log2 - mg);
    const float inv_den = (tot_den > 0.f) ? fast_rcpf(tot_den) : 0.f;
    const float my_nw = my_w * inv_den;
    const float w0 = __shfl(my_nw, grp);
    const float w1 = __shfl(my_nw, grp + N_GRPS);
    float n[8];
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f0 = __half22float2(h0[k]), f1 = __half22float2(h1[k]);
      n[k * 2 + 0] = fmaf(f1.x, w1, f0.x * w0);
      n[k * 2 + 1] = fmaf(f1.y, w1, f0.y * w0);
    }
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] = sum_g4_row(n[k]);
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 16);
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 32);
    if (lane < LANES_PER_GRP) {
      uint16_t out8[8];
#pragma unroll
      for (int k = 0; k < 8; k++) out8[k] = f2bf(n[k]);
      *reinterpret_cast<v4i*>(p.out + ((size_t)out_row * p.nq + qh) * D_V + dv_blk * 32 + l_in * 8) =
          *reinterpret_cast<const v4i*>(out8);
    }
    return;
  }
  if (active_splits <= 64) {
    const float2 my_ml = (lane < active_splits) ? ml_ptr[lane] : make_float2(-1e30f, 0.f);
    const bool ok2 = (grp + N_GRPS * 2 < active_splits);
    const bool ok3 = (grp + N_GRPS * 3 < active_splits);
    const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)grp * D_V);
    const v4i r1 = *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS) * D_V);
    const v4i r2 = ok2 ? *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS * 2) * D_V) : (v4i){0, 0, 0, 0};
    const v4i r3 = ok3 ? *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS * 3) * D_V) : (v4i){0, 0, 0, 0};
    float mg = p.sinks ? fmaxf(my_ml.x, sink_log2) : my_ml.x;
    mg = max16(mg);
    mg = fmaxf(mg, __shfl_xor(mg, 16));
    mg = fmaxf(mg, __shfl_xor(mg, 32));
    const float my_w = (my_ml.x > -1e20f) ? (fast_exp2f(my_ml.x - mg) * my_ml.y) : 0.f;
    float tot_den = sum16(my_w);
    tot_den += __shfl_xor(tot_den, 16);
    tot_den += __shfl_xor(tot_den, 32);
    if (p.sinks) tot_den += fast_exp2f(sink_log2 - mg);
    const float inv_den = (tot_den > 0.f) ? fast_rcpf(tot_den) : 0.f;
    const float my_nw = my_w * inv_den;
    const float w0 = __shfl(my_nw, grp);
    const float w1 = __shfl(my_nw, grp + N_GRPS);
    const float w2 = __shfl(my_nw, grp + N_GRPS * 2);
    const float w3 = __shfl(my_nw, grp + N_GRPS * 3);
    float n[8];
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&r2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&r3);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f0 = __half22float2(h0[k]), f1 = __half22float2(h1[k]);
      const float2 f2 = __half22float2(h2[k]), f3 = __half22float2(h3[k]);
      n[k * 2 + 0] = fmaf(f3.x, w3, fmaf(f2.x, w2, fmaf(f1.x, w1, f0.x * w0)));
      n[k * 2 + 1] = fmaf(f3.y, w3, fmaf(f2.y, w2, fmaf(f1.y, w1, f0.y * w0)));
    }
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] = sum_g4_row(n[k]);
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 16);
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 32);
    if (lane < LANES_PER_GRP) {
      uint16_t out8[8];
#pragma unroll
      for (int k = 0; k < 8; k++) out8[k] = f2bf(n[k]);
      *reinterpret_cast<v4i*>(p.out + ((size_t)out_row * p.nq + qh) * D_V + dv_blk * 32 + l_in * 8) =
          *reinterpret_cast<const v4i*>(out8);
    }
    return;
  }
  float m_loc = -1e30f, l_loc = 0.f;
  float n[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int sp = grp;
  for (; sp + N_GRPS < active_splits; sp += N_GRPS * 2) {
    const float2 ml0 = ml_ptr[sp];
    const float2 ml1 = ml_ptr[sp + N_GRPS];
    const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
    const v4i r1 = *reinterpret_cast<const v4i*>(o_base + (size_t)(sp + N_GRPS) * D_V);
    const float nm = fmaxf(m_loc, fmaxf(ml0.x, ml1.x));
    const float resc = (m_loc > -1e20f) ? fast_exp2f(m_loc - nm) : 0.f;
    const float w0 = (ml0.x > -1e20f) ? (fast_exp2f(ml0.x - nm) * ml0.y) : 0.f;
    const float w1 = (ml1.x > -1e20f) ? (fast_exp2f(ml1.x - nm) * ml1.y) : 0.f;
    l_loc = l_loc * resc + (w0 + w1);
    m_loc = nm;
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f0 = __half22float2(h0[k]), f1 = __half22float2(h1[k]);
      n[k * 2 + 0] = fmaf(f1.x, w1, fmaf(f0.x, w0, n[k * 2 + 0] * resc));
      n[k * 2 + 1] = fmaf(f1.y, w1, fmaf(f0.y, w0, n[k * 2 + 1] * resc));
    }
  }
  if (sp < active_splits) {
    const float2 ml0 = ml_ptr[sp];
    if (ml0.x > -1e20f) {
      const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
      const float nm = fmaxf(m_loc, ml0.x);
      const float resc = (m_loc > -1e20f) ? fast_exp2f(m_loc - nm) : 0.f;
      const float w0 = fast_exp2f(ml0.x - nm) * ml0.y;
      l_loc = l_loc * resc + w0;
      m_loc = nm;
      const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float2 f0 = __half22float2(h0[k]);
        n[k * 2 + 0] = fmaf(f0.x, w0, n[k * 2 + 0] * resc);
        n[k * 2 + 1] = fmaf(f0.y, w0, n[k * 2 + 1] * resc);
      }
    }
  }
  float wm = max_g4_row(m_loc);
  wm = fmaxf(wm, __shfl_xor(wm, 16));
  wm = fmaxf(wm, __shfl_xor(wm, 32));
  const float rw = (m_loc > -1e20f && wm > -1e20f) ? fast_exp2f(m_loc - wm) : 0.f;
  float wl = sum_g4_row(l_loc * rw);
#pragma unroll
  for (int k = 0; k < 8; k++) n[k] = sum_g4_row(n[k] * rw);
  wl += __shfl_xor(wl, 16);
#pragma unroll
  for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 16);
  wl += __shfl_xor(wl, 32);
#pragma unroll
  for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 32);
  if (lane < LANES_PER_GRP) {
    const float mg = p.sinks ? fmaxf(wm, sink_log2) : wm;
    const float ww = (wm > -1e20f) ? fast_exp2f(wm - mg) : 0.f;
    const float tot_den = wl * ww + (p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f);
    const float scale = (tot_den > 0.f) ? (ww * fast_rcpf(tot_den)) : 0.f;
    uint16_t out8[8];
#pragma unroll
    for (int k = 0; k < 8; k++) out8[k] = f2bf(n[k] * scale);
    *reinterpret_cast<v4i*>(p.out + ((size_t)out_row * p.nq + qh) * D_V + dv_blk * 32 + l_in * 8) =
        *reinterpret_cast<const v4i*>(out8);
  }
}

// Each WG has NWAVES waves; each wave handles one (row, dv_blk) of 32 dims!
// For NWAVES == 4: 1 WG handles 1 full row (4 waves = 4 dv_blks = 128 dims), so K = 32 WGs
// reduces all 32 rows (4 heads x 8 Q) in ONE single pass (ZERO loop iterations per wave)!
// For NWAVES == 2 (DFlash 2w): 1 WG handles 2 dv_blks = 64 dims, so K = 32 WGs reduces all
// 16 rows x 4 dv_blks = 64 wave-tasks in ONE single pass (ZERO loop iterations per wave)!
template <int NWAVES, int H_PER_TILE>
__device__ __forceinline__ void reduce_slice_inplace_1launch(
    const Params& p,
    int qo_start,
    int q_len,
    int head_base,
    int sp_base,
    int active_splits,
    int red_id,
    int n_red,
    int wave,
    int lane) {
  // Match the reduction to the number of producers. For 2..3 splits a
  // quarter-wave owns a row. For 4..9 splits all four quarter-waves
  // cooperate on one row, loading independent 128-channel partials.
  if (active_splits <= 9) {
    const int chunk = lane & 15;
    const bool cooperative = active_splits >= 4;
    const int group = lane >> 4;
    const int rows = cooperative ? 1 : 4;
    const int first = (red_id * NWAVES + wave) * rows + (cooperative ? 0 : group);
    for (int row = first; row < H_PER_TILE * q_len; row += n_red * NWAVES * rows) {
      const int h = row / q_len, m = row - h * q_len, qh = head_base + h;
      const size_t base = ((size_t)m * p.nq + qh) * p.num_splits + sp_base;
      const auto* stats = reinterpret_cast<const float2*>(p.part_ml) + base;
      const auto* vecs = reinterpret_cast<const v4i*>(reinterpret_cast<const __half*>(p.part_o)
                          + base * D_V) + chunk;
      const float2 ml = chunk < active_splits ? stats[chunk] : make_float2(-1e30f, 0.f);
      const float sink = p.sinks ? load_sink(p.sinks, qh, p.sink_bf16) * LOG2E : -1e30f;
      const float mx = fmaxf(max16(ml.x), sink);
      const float w = ml.y * fast_exp2f(ml.x - mx);
      const float den = sum16(w) + (p.sinks ? fast_exp2f(sink - mx) : 0.f);
      const float inv = den > 0.f ? fast_rcpf(den) : 0.f;
      const float norm_w = w * inv;
      float v[8] = {};
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const int i = cooperative ? t * 4 + group : t;
        const float wi = __shfl(norm_w, i, 16);
        if (i < active_splits) {
          const v4i vals = vecs[i * (D_V / 8)];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 pair = __half22float2(reinterpret_cast<const __half2*>(&vals)[j]);
            v[2*j] = fmaf(pair.x, wi, v[2*j]);
            v[2*j+1] = fmaf(pair.y, wi, v[2*j+1]);
          }
        }
      }
      if (cooperative) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          v[i] += __shfl_xor(v[i], 16);
          v[i] += __shfl_xor(v[i], 32);
        }
      }
      if (!cooperative || group == 0) {
        uint16_t out[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = f2bf(v[i]);
        *reinterpret_cast<v4i*>(p.out + ((size_t)(qo_start+m) * p.nq+qh)*D_V+chunk*8) =
            __builtin_bit_cast(v4i, out);
      }
    }
    return;
  }
  const int n_tasks = H_PER_TILE * q_len * 4;  // 4 dv_blks of 32 dims per (h_loc, m) row
  const int stride_tasks = n_red * NWAVES;
  for (int task = red_id * NWAVES + wave; task < n_tasks; task += stride_tasks) {
    const int row = task >> 2;
    const int dv_blk = task & 3;
    const int h_loc = row / q_len;
    const int m = row - h_loc * q_len;
    const int qh = head_base + h_loc;
    const size_t base_row = ((size_t)m * p.nq + qh) * p.num_splits + (size_t)sp_base;
    reduce_one_dv32_wave(p, qo_start + m, qh, dv_blk, base_row, active_splits, lane);
  }
}

__device__ __forceinline__ void reduce_q1_slice_inplace_1launch(
    const Params& p,
    int qo_start,
    int head_base,
    int gqa,
    int sp_base,
    int active_splits,
    int red_id,
    int n_red,
    int wave,
    int lane) {
  constexpr int NWAVES = 4;
  const int n_tasks = gqa * 4;
  const int stride_tasks = n_red * NWAVES;
  for (int task = red_id * NWAVES + wave; task < n_tasks; task += stride_tasks) {
    const int h_loc = task >> 2;
    const int dv_blk = task & 3;
    const int qh = head_base + h_loc;
    const size_t base_row = (size_t)qh * p.num_splits + (size_t)sp_base;
    reduce_one_dv32_wave(p, qo_start, qh, dv_blk, base_row, active_splits, lane);
  }
}

// Zero-bank-conflict 16x8 BF16 wave-transpose of V[16][128] -> s_v[4][128] (uint64_t, 4 consecutive K-rows packed)
__device__ __forceinline__ void store_v_transposed(v4i vv, int kg, int vc, uint64_t* sv_wave) {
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

// Zero-waitcnt DPP intra-wave V transpose: lane (kg, col) holds J_N x v4i (V[key=col, d=j*32+kg*8..+7])
// -> writes sv[key_grp 0..3][d 0..J_N*32-1] (uint64_t = 4 consecutive keys packed for MFMA B operand).
template <int J_N>
__device__ __forceinline__ void transpose_v_wave_to_lds_n(const v4i vv[J_N], int kg, int col, uint64_t (*sv)[J_N * 32]) {
  const int grp = col >> 2;
  const int c = col & 3;
#pragma unroll
  for (int j = 0; j < J_N; j++) {
    uint32_t u0 = (uint32_t)vv[j][0], u1 = (uint32_t)vv[j][1], u2 = (uint32_t)vv[j][2], u3 = (uint32_t)vv[j][3];
    uint32_t sa0 = (c & 2) ? u0 : u2, sa1 = (c & 2) ? u1 : u3;
    uint32_t ra0 = (uint32_t)__builtin_amdgcn_mov_dpp((int)sa0, 0x4E, 0xf, 0xf, true);
    uint32_t ra1 = (uint32_t)__builtin_amdgcn_mov_dpp((int)sa1, 0x4E, 0xf, 0xf, true);
    uint32_t t0 = (c & 2) ? ra0 : u0, t1 = (c & 2) ? ra1 : u1;
    uint32_t t2 = (c & 2) ? u2 : ra0, t3 = (c & 2) ? u3 : ra1;
    uint32_t sb0 = (c & 1) ? t0 : t1, sb1 = (c & 1) ? t2 : t3;
    uint32_t rb0 = (uint32_t)__builtin_amdgcn_mov_dpp((int)sb0, 0xB1, 0xf, 0xf, true);
    uint32_t rb1 = (uint32_t)__builtin_amdgcn_mov_dpp((int)sb1, 0xB1, 0xf, 0xf, true);
    uint32_t p0 = (c & 1) ? rb0 : t0, p1 = (c & 1) ? t1 : rb0;
    uint32_t p2 = (c & 1) ? rb1 : t2, p3 = (c & 1) ? t3 : rb1;
    const v4i vpack = {
        (int)((p0 & 0xffffu) | ((p1 & 0xffffu) << 16)),
        (int)((p2 & 0xffffu) | ((p3 & 0xffffu) << 16)),
        (int)((p0 >> 16) | (p1 & 0xffff0000u)),
        (int)((p2 >> 16) | (p3 & 0xffff0000u)),
    };
    *reinterpret_cast<v4i*>(&sv[grp][j * 32 + kg * 8 + c * 2]) = vpack;
  }
}

// =========================================================================
// SWA-128 Ultra-Low-Latency 11-Wave VALU Single-Pass Kernel (bs<=4, M<=16, D_QK=192):
// - 16 lanes/KV-token (4 tokens/wave, 44 tokens/pass, 3 passes = 132 tokens >= 129 max SWA-128 span!).
// - Split-D_V=64 at bs=1 (dim3(1, nq, M*2) = 256 WGs -> 84% of 304 CUs!) -> 4.50 us/call (vs 7.05 us MFMA)!
// - D_V=128 at bs=2..4 (dim3(bs, nq, M) = 256..512 WGs) -> 4.98..6.44 us/call!
// - Coalesced 12-int wave slot load + 100% coalesced v4i/v2i K/V loads + ZERO V-transpose + ZERO MFMA!
// - Parallel 1-cycle v_exp_f32 + v_readlane_b32 epilogue -> 2.9 KB LDS, 46 VGPRs, 0 spills, ONLY ONE barrier!
// =========================================================================
template <int DV_CHUNK, int NW = 11, int TOK_ITERS = 3, bool FAST_I32 = false, int KV_FP8 = 0>
__global__ void __launch_bounds__(NW * 64, 1) mimo_verify_attn_swa_valu16(Params p) {
  constexpr int N_DV = D_V / DV_CHUNK;        // 2 (DV=64) or 1 (DV=128)
  constexpr int V_PER_LANE = DV_CHUNK / 16;   // 4 (DV=64) or 8 (DV=128)
  const int seq = blockIdx.x;
  const int qh = blockIdx.y;
  const int q_m = (N_DV == 1) ? blockIdx.z : (blockIdx.z >> 1);
  const int dv_blk = (N_DV == 1) ? 0 : (blockIdx.z & 1);
  const int kvh = (qh * p.nkv) / p.nq;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int sub = lane & 15;
  const int grp_in_wave = lane >> 4;

  int qo_start, q_len, kv_start, prefix_len;
  if constexpr (FAST_I32) {
    const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
    qo_start = qo2.x;
    q_len = qo2.y - qo2.x;
    if (q_m >= q_len) return;
    const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr) + seq);
    kv_start = kv2.x;
    prefix_len = kv2.y - kv2.x;
  } else {
    const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
    const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
    qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
    const int qo_end = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len);
    q_len = qo_end - qo_start;
    if (q_m >= q_len) return;
    kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
    prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
  }
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int q_pos = eff_prefix + q_m;
  const int kv_hi = min(total_kv, q_pos + 1);
  const int kv_lo_q = (p.sliding_window > 0) ? max(0, q_pos - p.sliding_window) : 0;
  const int n_tok = max(0, kv_hi - kv_lo_q);

  // Coalesced 12-int wave slot load (lanes 0..11 load 12 contiguous tokens for this wave),
  // overlapped with Q + sink loads!
  int32_t my_sl32 = -1;
  int64_t my_sl64 = -1;
  if constexpr (FAST_I32) {
    if (lane < 4 * TOK_ITERS) {
      const int t = wave * (4 * TOK_ITERS) + lane;
      if (t < n_tok) {
        const int kv_idx = kv_lo_q + t;
        my_sl32 = (p.append_extend_kv && kv_idx >= prefix_len)
                      ? reinterpret_cast<const int32_t*>(p.cache_loc)[qo_start + (kv_idx - prefix_len)]
                      : reinterpret_cast<const int32_t*>(p.kv_indices)[kv_start + kv_idx];
      }
    }
  } else {
    if (lane < 4 * TOK_ITERS) {
      const int t = wave * (4 * TOK_ITERS) + lane;
      if (t < n_tok) {
        const int kv_idx = kv_lo_q + t;
        my_sl64 = (p.append_extend_kv && kv_idx >= prefix_len)
                      ? load_idx(p.cache_loc, qo_start + (kv_idx - prefix_len), p.loc_i64)
                      : load_idx(p.kv_indices, kv_start + kv_idx, p.kv_idx_i64 & 1);
      }
    }
  }

  // Issue Q + sink loads while slot loads are in flight
  const uint16_t* qp = p.q + ((size_t)(qo_start + q_m) * p.nq + qh) * D_QK;
  const v4i q0 = *reinterpret_cast<const v4i*>(qp + sub * 8);
  const v2i q1 = *reinterpret_cast<const v2i*>(qp + 128 + sub * 4);
  const float sink_log2 = p.sinks ? (load_sink(p.sinks, qh, p.sink_bf16) * LOG2E) : -1e30f;

  int64_t sls[TOK_ITERS];
  if constexpr (FAST_I32) {
#pragma unroll
    for (int it = 0; it < TOK_ITERS; it++) {
      sls[it] = (int64_t)__shfl(my_sl32, grp_in_wave * TOK_ITERS + it);
    }
  } else {
    int32_t my_sl_lo = (int32_t)(uint32_t)my_sl64;
    int32_t my_sl_hi = (int32_t)(uint32_t)((uint64_t)my_sl64 >> 32);
#pragma unroll
    for (int it = 0; it < TOK_ITERS; it++) {
      const int src = grp_in_wave * TOK_ITERS + it;
      const uint32_t lo = (uint32_t)__shfl(my_sl_lo, src);
      const uint32_t hi = (uint32_t)__shfl(my_sl_hi, src);
      sls[it] = (int64_t)(((uint64_t)hi << 32) | lo);
    }
  }

  const uint16_t* k_base = p.k_cache + (size_t)kvh * D_QK;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * D_V + dv_blk * DV_CHUNK + sub * V_PER_LANE;
  const uint8_t* k_base8 = reinterpret_cast<const uint8_t*>(p.k_cache) + (size_t)kvh * D_QK;
  const uint8_t* v_base8 = reinterpret_cast<const uint8_t*>(p.v_cache) + (size_t)kvh * D_V + dv_blk * DV_CHUNK + sub * V_PER_LANE;

  v4i kk0[KV_FP8 == 0 ? TOK_ITERS : 1];
  v2i kk1[KV_FP8 == 0 ? TOK_ITERS : 1];
  uint32_t vv[KV_FP8 == 0 ? TOK_ITERS : 1][V_PER_LANE / 2];
  uint64_t kk0_8[KV_FP8 > 0 ? TOK_ITERS : 1];
  uint32_t kk1_8[KV_FP8 > 0 ? TOK_ITERS : 1];
  uint32_t vv_8[KV_FP8 > 0 ? TOK_ITERS : 1][V_PER_LANE / 4];
  if constexpr (KV_FP8 == 0) {
#pragma unroll
    for (int it = 0; it < TOK_ITERS; it++) {
      const int64_t sl = (sls[it] >= 0) ? sls[it] : 0;
      const uint16_t* kp = k_base + sl * p.k_stride0;
      kk0[it] = *reinterpret_cast<const v4i*>(kp + sub * 8);
      kk1[it] = *reinterpret_cast<const v2i*>(kp + 128 + sub * 4);
    }
#pragma unroll
    for (int it = 0; it < TOK_ITERS; it++) {
      const int64_t sl = (sls[it] >= 0) ? sls[it] : 0;
      const uint16_t* vp = v_base + sl * p.v_stride0;
      if constexpr (V_PER_LANE == 4) {
        const v2i tv = *reinterpret_cast<const v2i*>(vp);
        vv[it][0] = (uint32_t)tv[0];
        vv[it][1] = (uint32_t)tv[1];
      } else {
        const v4i tv = *reinterpret_cast<const v4i*>(vp);
        vv[it][0] = (uint32_t)tv[0];
        vv[it][1] = (uint32_t)tv[1];
        vv[it][2] = (uint32_t)tv[2];
        vv[it][3] = (uint32_t)tv[3];
      }
    }
  } else {
#pragma unroll
    for (int it = 0; it < TOK_ITERS; it++) {
      const int64_t sl = (sls[it] >= 0) ? sls[it] : 0;
      const uint8_t* kp8 = k_base8 + sl * p.k_stride0;
      kk0_8[it] = *reinterpret_cast<const uint64_t*>(kp8 + sub * 8);
      kk1_8[it] = *reinterpret_cast<const uint32_t*>(kp8 + 128 + sub * 4);
    }
#pragma unroll
    for (int it = 0; it < TOK_ITERS; it++) {
      const int64_t sl = (sls[it] >= 0) ? sls[it] : 0;
      const uint8_t* vp8 = v_base8 + sl * p.v_stride0;
      if constexpr (V_PER_LANE == 4) {
        vv_8[it][0] = *reinterpret_cast<const uint32_t*>(vp8);
      } else {
        const uint64_t tv = *reinterpret_cast<const uint64_t*>(vp8);
        vv_8[it][0] = (uint32_t)tv;
        vv_8[it][1] = (uint32_t)(tv >> 32);
      }
    }
  }

  // Unpack Q while K/V loads are in flight
  float qf[12];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    qf[i * 2 + 0] = bf2f((uint32_t)q0[i] & 0xffffu);
    qf[i * 2 + 1] = bf2f((uint32_t)q0[i] >> 16);
  }
  qf[8] = bf2f((uint32_t)q1[0] & 0xffffu);
  qf[9] = bf2f((uint32_t)q1[0] >> 16);
  qf[10] = bf2f((uint32_t)q1[1] & 0xffffu);
  qf[11] = bf2f((uint32_t)q1[1] >> 16);
  const float sm_scale_log2 = p.sm_scale * get_k_scale<KV_FP8>(p, kvh) * LOG2E;

  float scs[TOK_ITERS];
  float local_m = -1e30f;
#pragma unroll
  for (int it = 0; it < TOK_ITERS; it++) {
    float dot = 0.f;
    if constexpr (KV_FP8 == 0) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        dot = fmaf(qf[i * 2 + 0], bf2f((uint32_t)kk0[it][i] & 0xffffu), dot);
        dot = fmaf(qf[i * 2 + 1], bf2f((uint32_t)kk0[it][i] >> 16), dot);
      }
      dot = fmaf(qf[8], bf2f((uint32_t)kk1[it][0] & 0xffffu), dot);
      dot = fmaf(qf[9], bf2f((uint32_t)kk1[it][0] >> 16), dot);
      dot = fmaf(qf[10], bf2f((uint32_t)kk1[it][1] & 0xffffu), dot);
      dot = fmaf(qf[11], bf2f((uint32_t)kk1[it][1] >> 16), dot);
    } else {
      uint32_t u0 = (uint32_t)kk0_8[it];
      uint32_t u1 = (uint32_t)(kk0_8[it] >> 32);
      uint32_t u2 = kk1_8[it];
      if constexpr (KV_FP8 == 2) {
        u0 = sanitize_e4m3fn_u32(u0);
        u1 = sanitize_e4m3fn_u32(u1);
        u2 = sanitize_e4m3fn_u32(u2);
      }
      const v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u0, false);
      const v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u0, true);
      const v2f f2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u1, false);
      const v2f f3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u1, true);
      const v2f f4 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u2, false);
      const v2f f5 = __builtin_amdgcn_cvt_pk_f32_fp8((int)u2, true);
      dot = fmaf(qf[0], f0[0], dot); dot = fmaf(qf[1], f0[1], dot);
      dot = fmaf(qf[2], f1[0], dot); dot = fmaf(qf[3], f1[1], dot);
      dot = fmaf(qf[4], f2[0], dot); dot = fmaf(qf[5], f2[1], dot);
      dot = fmaf(qf[6], f3[0], dot); dot = fmaf(qf[7], f3[1], dot);
      dot = fmaf(qf[8], f4[0], dot); dot = fmaf(qf[9], f4[1], dot);
      dot = fmaf(qf[10], f5[0], dot); dot = fmaf(qf[11], f5[1], dot);
    }
    dot = sum16(dot);
    const float sc = (sls[it] >= 0) ? (dot * sm_scale_log2) : -1e30f;
    scs[it] = sc;
    local_m = fmaxf(local_m, sc);
  }

  float wm = fmaxf(local_m, __shfl_xor(local_m, 16));
  wm = fmaxf(wm, __shfl_xor(wm, 32));

  float wl = 0.f;
  float o[V_PER_LANE];
#pragma unroll
  for (int i = 0; i < V_PER_LANE; i++) o[i] = 0.f;
#pragma unroll
  for (int it = 0; it < TOK_ITERS; it++) {
    const float pf = (sls[it] >= 0 && wm > -1e20f) ? fast_exp2f(scs[it] - wm) : 0.f;
    wl += pf;
    if constexpr (KV_FP8 == 0) {
#pragma unroll
      for (int i = 0; i < V_PER_LANE / 2; i++) {
        o[i * 2 + 0] = fmaf(pf, bf2f(vv[it][i] & 0xffffu), o[i * 2 + 0]);
        o[i * 2 + 1] = fmaf(pf, bf2f(vv[it][i] >> 16), o[i * 2 + 1]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < V_PER_LANE / 4; i++) {
        uint32_t vu = vv_8[it][i];
        if constexpr (KV_FP8 == 2) vu = sanitize_e4m3fn_u32(vu);
        const v2f vf0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)vu, false);
        const v2f vf1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)vu, true);
        o[i * 4 + 0] = fmaf(pf, vf0[0], o[i * 4 + 0]);
        o[i * 4 + 1] = fmaf(pf, vf0[1], o[i * 4 + 1]);
        o[i * 4 + 2] = fmaf(pf, vf1[0], o[i * 4 + 2]);
        o[i * 4 + 3] = fmaf(pf, vf1[1], o[i * 4 + 3]);
      }
    }
  }
  wl += __shfl_xor(wl, 16);
  wl += __shfl_xor(wl, 32);
#pragma unroll
  for (int i = 0; i < V_PER_LANE; i++) {
    o[i] += __shfl_xor(o[i], 16);
    o[i] += __shfl_xor(o[i], 32);
  }

  __shared__ float2 s_ml[NW];
  __shared__ float s_o[NW][DV_CHUNK];
  if (lane < 16) {
    if (lane == 0) s_ml[wave] = make_float2(wm, wl);
    *reinterpret_cast<v4f*>(&s_o[wave][sub * V_PER_LANE + 0]) = (v4f){o[0], o[1], o[2], o[3]};
    if constexpr (V_PER_LANE == 8) {
      *reinterpret_cast<v4f*>(&s_o[wave][sub * V_PER_LANE + 4]) = (v4f){o[4], o[5], o[6], o[7]};
    }
  }
  __syncthreads();

  // Parallel 1-cycle v_exp_f32 + v_readlane_b32 wave merge!
  if (tid < DV_CHUNK) {
    const float2 my_ml = (lane < NW) ? s_ml[lane] : make_float2(-1e30f, 0.f);
    float mg = (lane == NW && p.sinks) ? sink_log2 : my_ml.x;
    mg = max16(mg);
    const float my_ww = ((lane < NW && my_ml.x > -1e20f) || (lane == NW && p.sinks))
                            ? fast_exp2f(((lane == NW) ? sink_log2 : my_ml.x) - mg)
                            : 0.f;
    float deno = (lane < NW) ? (my_ml.y * my_ww) : my_ww;
    deno = sum16(deno);
    float num = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) {
      const float ww = readlane_f(my_ww, w);
      num = fmaf(s_o[w][tid], ww, num);
    }
    const float deno_all = readlane_f(deno, 0);
    const float v_sc = get_v_scale<KV_FP8>(p, kvh);
    p.out[((size_t)(qo_start + q_m) * p.nq + qh) * D_V + dv_blk * DV_CHUNK + tid] =
        f2bf((deno_all > 0.f) ? (num * v_sc * fast_rcpf(deno_all)) : 0.f);
  }
}

// =========================================================================
// SWA-128 Ultra-Low-Latency 9-Wave Single-Pass Split-D_V Kernel
// - Guaranteed 1-pass for sliding_window <= 128 and max_q_len <= 16 (kv_span <= 144 -> n_blks <= 9)
// - Non-overlapping LDS -> ONLY ONE __syncthreads() in the entire kernel for active_rows <= 8!
// - Split-D_V=32 (bs<=4: 64..256 WGs, 25 KB LDS, 69 VGPRs, 5 waves/SIMD) -> ~8.9 us!
// - Split-D_V=64 (bs>4:  2x fewer WGs, 43 KB LDS, 74 VGPRs, 3 waves/SIMD) -> ~10.0 us at bs=8!
// =========================================================================
template <int H_PER_WG, int Q_STRIDE, int DV_CHUNK, int NW, int KV_FP8>
__device__ __forceinline__ void swa_1pass_dv_body(const Params& p) {
  constexpr int J_V = DV_CHUNK / 32;  // 1 (for 32) or 2 (for 64)
  constexpr int T_V = DV_CHUNK / 16;  // 2 (for 32) or 4 (for 64)
  const int seq = blockIdx.x;
  const int qg = blockIdx.y;
  const int dv_blk = blockIdx.z;
  const int head_base = qg * H_PER_WG;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;

  const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
  const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
  const int qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
  const int qo_end = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len);
  const int q_len = qo_end - qo_start;
  if (q_len <= 0) return;

  const int kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
  const int prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
  const int kv_span = total_kv - kv_lo;
  const int n_blks = (kv_span + 15) >> 4;

  // Non-overlapping LDS -> eliminates first __syncthreads() completely!
  __shared__ uint64_t sv_lds[NW][4][DV_CHUNK];
  __shared__ uint16_t sp_lds[NW][16][20];
  __shared__ float red_o[NW][8][DV_CHUNK];
  __shared__ float red_m[NW][16];
  __shared__ float red_l[NW][16];

  float m_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_val[4] = {0.f, 0.f, 0.f, 0.f};
  v4f acc[T_V];
#pragma unroll
  for (int t = 0; t < T_V; t++) acc[t] = {0.f, 0.f, 0.f, 0.f};

  if (wave < n_blks) {
    const int kv_base = kv_lo + wave * 16;
    const int kv_cnt = min(16, total_kv - kv_base);

    // Issue dependent slot index load FIRST so its latency hides behind Q loads!
    int64_t sl = -1;
    if (col < kv_cnt) {
      const int kv_idx = kv_base + col;
      sl = (p.append_extend_kv && kv_idx >= prefix_len)
               ? load_idx(p.cache_loc, qo_start + (kv_idx - prefix_len), p.loc_i64)
               : load_idx(p.kv_indices, kv_start + kv_idx, p.kv_idx_i64 & 1);
    }

    const int h_loc_c = col / Q_STRIDE;
    const int q_m_c = col - h_loc_c * Q_STRIDE;
    v4i q_v[6];
    if (q_m_c < q_len) {
      const uint16_t* qp = p.q + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * D_QK;
#pragma unroll
      for (int j = 0; j < 6; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 32 + kg * 8);
    } else {
#pragma unroll
      for (int j = 0; j < 6; j++) q_v[j] = {0, 0, 0, 0};
    }

    const bool sl_ok = (sl >= 0);
    const int64_t sl_safe = sl_ok ? sl : 0;
    v4i kv[6], vv[J_V];
    if constexpr (KV_FP8 == 0) {
      const uint16_t* kp = p.k_cache + (size_t)kvh * D_QK + sl_safe * p.k_stride0;
      const uint16_t* vp = p.v_cache + (size_t)kvh * D_V + dv_blk * DV_CHUNK + sl_safe * p.v_stride0;
#pragma unroll
      for (int j = 0; j < J_V; j++) vv[j] = *reinterpret_cast<const v4i*>(vp + j * 32 + kg * 8);
#pragma unroll
      for (int j = 0; j < 6; j++) kv[j] = *reinterpret_cast<const v4i*>(kp + j * 32 + kg * 8);
    } else {
      const uint8_t* kp8 = reinterpret_cast<const uint8_t*>(p.k_cache) + (size_t)kvh * D_QK + sl_safe * p.k_stride0;
      const uint8_t* vp8 = reinterpret_cast<const uint8_t*>(p.v_cache) + (size_t)kvh * D_V + dv_blk * DV_CHUNK + sl_safe * p.v_stride0;
#pragma unroll
      for (int j = 0; j < J_V; j++) vv[j] = fp8x8_to_v4i<KV_FP8>(*reinterpret_cast<const uint64_t*>(vp8 + j * 32 + kg * 8));
#pragma unroll
      for (int j = 0; j < 6; j++) kv[j] = fp8x8_to_v4i<KV_FP8>(*reinterpret_cast<const uint64_t*>(kp8 + j * 32 + kg * 8));
    }

    v4f s_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 6; j++) {
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(q_v[j]), s01(kv[j]), s_acc, 0, 0, 0);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(q_v[j]), s23(kv[j]), s_acc, 0, 0, 0);
    }

    const float sm_scale_log2 = p.sm_scale * get_k_scale<KV_FP8>(p, kvh) * LOG2E;
    const int kv_pos = kv_base + col;
    const bool k_in_blk = (col < kv_cnt);
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int row16 = kg * 4 + r;
      const int q_m = row16 % Q_STRIDE;
      const int q_pos = eff_prefix + q_m;
      bool ok = (q_m < q_len) && k_in_blk && (kv_pos <= q_pos);
      if (p.sliding_window > 0) ok = ok && (q_pos <= kv_pos + p.sliding_window);
      const float sc = ok ? (s_acc[r] * sm_scale_log2) : -1e30f;
      const float blk_max = max16(sc);
      const float p_f = (ok && blk_max > -1e20f) ? fast_exp2f(sc - blk_max) : 0.f;
      l_val[r] = sum16(p_f);
      m_val[r] = blk_max;
      sp_lds[wave][row16][col] = f2bf(p_f);
    }

    if (!sl_ok) {
#pragma unroll
      for (int j = 0; j < J_V; j++) vv[j] = {0, 0, 0, 0};
    }
    transpose_v_wave_to_lds_n<J_V>(vv, kg, col, sv_lds[wave]);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    const v4s p_vec = *reinterpret_cast<const v4s*>(&sp_lds[wave][col][kg * 4]);
#pragma unroll
    for (int t = 0; t < T_V; t++) {
      const v4s v_vec = __builtin_bit_cast(v4s, sv_lds[wave][kg][t * 16 + col]);
      acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_vec, v_vec, acc[t], 0, 0, 0);
    }
  }

#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int row16 = kg * 4 + r;
    if (col == 0) {
      red_m[wave][row16] = m_val[r];
      red_l[wave][row16] = l_val[r];
    }
  }
  const int active_rows = (H_PER_WG == 1) ? q_len : (H_PER_WG * Q_STRIDE);
  for (int r_base = 0; r_base < active_rows; r_base += 8) {
    if (r_base > 0) __syncthreads();
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int row16 = kg * 4 + r;
      if (row16 >= r_base && row16 < r_base + 8) {
        const int r8 = row16 - r_base;
#pragma unroll
        for (int t = 0; t < T_V; t++) red_o[wave][r8][t * 16 + col] = acc[t][r];
      }
    }
    __syncthreads();

    constexpr int RED_THREADS = 8 * DV_CHUNK;
    if (tid < RED_THREADS) {
      const int d = tid & (DV_CHUNK - 1);
      const int r8 = tid / DV_CHUNK;
      const int row16 = r_base + r8;
      const int h_loc = row16 / Q_STRIDE;
      const int q_m = row16 - h_loc * Q_STRIDE;
      if (h_loc < H_PER_WG && q_m < q_len) {
        const int qh = head_base + h_loc;
        const float sink_log2 = p.sinks ? (load_sink(p.sinks, qh, p.sink_bf16) * LOG2E) : -1e30f;
        float mg = p.sinks ? sink_log2 : -1e30f;
#pragma unroll
        for (int w = 0; w < NW; w++) mg = fmaxf(mg, red_m[w][row16]);
        float deno = p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f;
        float num = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) {
          const float mw = red_m[w][row16];
          const float ww = (mw > -1e20f) ? fast_exp2f(mw - mg) : 0.f;
          deno += red_l[w][row16] * ww;
          num += red_o[w][r8][d] * ww;
        }
        const float v_sc = get_v_scale<KV_FP8>(p, kvh);
        p.out[((size_t)(qo_start + q_m) * p.nq + qh) * D_V + dv_blk * DV_CHUNK + d] =
            f2bf((deno > 0.f) ? (num * v_sc * fast_rcpf(deno)) : 0.f);
      }
    }
  }
}

template <int H_PER_WG, int Q_STRIDE, int DV_CHUNK, int NW, int KV_FP8>
__global__ void __launch_bounds__(NW * 64, DV_CHUNK == 32 ? 2 : 1) mimo_verify_attn_swa_1pass_dv(Params p) {
  swa_1pass_dv_body<H_PER_WG, Q_STRIDE, DV_CHUNK, NW, KV_FP8>(p);
}

// K_VERIFY_ATTN_SWA_HI uses the original BF16-only four-argument symbol.
template <int H_PER_WG, int Q_STRIDE, int DV_CHUNK, int NW>
__global__ void __launch_bounds__(NW * 64, DV_CHUNK == 32 ? 2 : 1) mimo_verify_attn_swa_1pass_dv(Params p) {
  swa_1pass_dv_body<H_PER_WG, Q_STRIDE, DV_CHUNK, NW, 0>(p);
}
template __global__ void mimo_verify_attn_swa_1pass_dv<2, 8, 64, 9>(Params);

// General fallback 9-wave SWA kernel (for sliding_window > 128 or sliding_window <= 0 with num_splits == 1)
template <int H_PER_WG, int Q_STRIDE, int NW = 9>
__global__ void __launch_bounds__(NW * 64, 1) mimo_verify_attn_swa_general(Params p) {
  const int seq = blockIdx.x, qg = blockIdx.y;
  const int head_base = qg * H_PER_WG;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, kg = lane >> 4, col = lane & 15;

  const int qo_i64 = (p.kv_idx_i64 >> 1) & 1, kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
  const int qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
  const int qo_end = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len);
  const int q_len = qo_end - qo_start;
  if (q_len <= 0) return;

  const int kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
  const int prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
  const int kv_span = total_kv - kv_lo;

  __shared__ union {
    struct {
      uint64_t sv[NW][4][D_V];
      uint16_t sp[NW][16][20];
    } kv;
    struct {
      float o[NW][8][D_V];
      float m[NW][16];
      float l[NW][16];
    } red;
  } sm;

  const int h_loc_c = col / Q_STRIDE;
  const int q_m_c = col - h_loc_c * Q_STRIDE;
  v4i q_v[6];
  if (q_m_c < q_len) {
    const uint16_t* qp = p.q + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * D_QK;
#pragma unroll
    for (int j = 0; j < 6; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 32 + kg * 8);
  } else {
#pragma unroll
    for (int j = 0; j < 6; j++) q_v[j] = {0, 0, 0, 0};
  }

  float m_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_val[4] = {0.f, 0.f, 0.f, 0.f};
  v4f acc[8];
#pragma unroll
  for (int t = 0; t < 8; t++) acc[t] = {0.f, 0.f, 0.f, 0.f};

  const float sm_scale_log2 = p.sm_scale * LOG2E;
  const int n_blks = (kv_span + 15) >> 4;
  const uint16_t* k_base_ptr = p.k_cache + (size_t)kvh * D_QK;
  const uint16_t* v_base_ptr = p.v_cache + (size_t)kvh * D_V;

  for (int blk = wave; blk < n_blks; blk += NW) {
    const int kv_base = kv_lo + blk * 16;
    const int kv_cnt = min(16, total_kv - kv_base);
    int64_t sl = -1;
    if (col < kv_cnt) {
      const int kv_idx = kv_base + col;
      sl = (p.append_extend_kv && kv_idx >= prefix_len)
               ? load_idx(p.cache_loc, qo_start + (kv_idx - prefix_len), p.loc_i64)
               : load_idx(p.kv_indices, kv_start + kv_idx, p.kv_idx_i64 & 1);
    }
    const bool sl_ok = (sl >= 0);
    const int64_t sl_safe = sl_ok ? sl : 0;
    const uint16_t* kp = k_base_ptr + sl_safe * p.k_stride0;
    const uint16_t* vp = v_base_ptr + sl_safe * p.v_stride0;
    v4i kv[6], vv[4];
#pragma unroll
    for (int j = 0; j < 6; j++) kv[j] = *reinterpret_cast<const v4i*>(kp + j * 32 + kg * 8);
#pragma unroll
    for (int j = 0; j < 4; j++) vv[j] = *reinterpret_cast<const v4i*>(vp + j * 32 + kg * 8);

    v4f s_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 6; j++) {
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(q_v[j]), s01(kv[j]), s_acc, 0, 0, 0);
      s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(q_v[j]), s23(kv[j]), s_acc, 0, 0, 0);
    }

    const int kv_pos = kv_base + col;
    const bool k_in_blk = (col < kv_cnt);
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int row16 = kg * 4 + r;
      const int q_m = row16 % Q_STRIDE;
      const int q_pos = eff_prefix + q_m;
      bool ok = (q_m < q_len) && k_in_blk && (kv_pos <= q_pos);
      if (p.sliding_window > 0) ok = ok && (q_pos <= kv_pos + p.sliding_window);
      const float sc = ok ? (s_acc[r] * sm_scale_log2) : -1e30f;
      const float blk_max = max16(sc);
      const float new_m = fmaxf(m_val[r], blk_max);
      const float rescale = (m_val[r] > -1e20f) ? fast_exp2f(m_val[r] - new_m) : 0.f;
      const float p_f = (ok && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
      const float blk_l = sum16(p_f);
      l_val[r] = l_val[r] * rescale + blk_l;
      m_val[r] = new_m;
#pragma unroll
      for (int t = 0; t < 8; t++) acc[t][r] *= rescale;
      sm.kv.sp[wave][row16][col] = f2bf(p_f);
    }

    if (!sl_ok) {
#pragma unroll
      for (int j = 0; j < 4; j++) vv[j] = {0, 0, 0, 0};
    }
    transpose_v_wave_to_lds_n<4>(vv, kg, col, sm.kv.sv[wave]);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    const v4s p_vec = *reinterpret_cast<const v4s*>(&sm.kv.sp[wave][col][kg * 4]);
#pragma unroll
    for (int t = 0; t < 8; t++) {
      const v4s v_vec = __builtin_bit_cast(v4s, sm.kv.sv[wave][kg][t * 16 + col]);
      acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_vec, v_vec, acc[t], 0, 0, 0);
    }
  }

  __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int row16 = kg * 4 + r;
    if (col == 0) {
      sm.red.m[wave][row16] = m_val[r];
      sm.red.l[wave][row16] = l_val[r];
    }
  }
  const int active_rows = (H_PER_WG == 1) ? q_len : (H_PER_WG * Q_STRIDE);
  for (int r_base = 0; r_base < active_rows; r_base += 8) {
    if (r_base > 0) __syncthreads();
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int row16 = kg * 4 + r;
      if (row16 >= r_base && row16 < r_base + 8) {
        const int r8 = row16 - r_base;
#pragma unroll
        for (int t = 0; t < 8; t++) sm.red.o[wave][r8][t * 16 + col] = acc[t][r];
      }
    }
    __syncthreads();
    if (tid < 512) {
      const int d = tid & 127;
      const int r_loc = tid >> 7;
#pragma unroll
      for (int pass = 0; pass < 2; pass++) {
        const int r8 = pass * 4 + r_loc;
        const int row16 = r_base + r8;
        const int h_loc = row16 / Q_STRIDE;
        const int q_m = row16 - h_loc * Q_STRIDE;
        if (h_loc < H_PER_WG && q_m < q_len) {
          const int qh = head_base + h_loc;
          const float sink_log2 = p.sinks ? (load_sink(p.sinks, qh, p.sink_bf16) * LOG2E) : -1e30f;
          float mg = p.sinks ? sink_log2 : -1e30f;
#pragma unroll
          for (int w = 0; w < NW; w++) mg = fmaxf(mg, sm.red.m[w][row16]);
          float deno = p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f;
          float num = 0.f;
#pragma unroll
          for (int w = 0; w < NW; w++) {
            const float mw = sm.red.m[w][row16];
            const float ww = (mw > -1e20f) ? fast_exp2f(mw - mg) : 0.f;
            deno += sm.red.l[w][row16] * ww;
            num += sm.red.o[w][r8][d] * ww;
          }
          p.out[((size_t)(qo_start + q_m) * p.nq + qh) * D_V + d] =
              f2bf((deno > 0.f) ? (num * fast_rcpf(deno)) : 0.f);
        }
      }
    }
  }
}

// =========================================================================
// V11 High-BW Split-KV Stage 1 (Full Attention + DFlash Draft Attention):
// - Zero-branch softmax + DPP max16/sum16 + fast_exp2f (VGPRs 224 -> 129, 0 spills)
// - Double-buffered bank-conflict-free s_k[2][16][K_U64_STRIDE] + s_v[2][4][128] (1 barrier/block!)
// - Preloaded s_slot[512] (int32, 2 KB) overlapping Q loads -> ZERO slot stalls inside inner loop up to 155K ctx!
// - Decoupled q_reg -> ZERO compiler vmcnt stalls inside QK MFMA loop!
// - Early exit for empty splits (blk_beg >= blk_end) matching Stage 2's active_splits!
// - Normalized FP16 part_o in coalesced [seq][m][qh][sp][128] layout!
// =========================================================================
template <int H_PER_WAVE, int Q_STRIDE, int D_QK_T = D_QK, int NWAVES = 4, bool CAUSAL = true>
__global__ void __launch_bounds__(NWAVES * 64, 2) mimo_verify_attn_split_stage1(Params p) {
  const int seq = blockIdx.x;
  const int qg = blockIdx.y;
  const int sp = blockIdx.z;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;

  const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
  const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
  const int qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
  const int qo_end = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len);
  const int q_len = qo_end - qo_start;
  if (q_len <= 0) return;

  const int kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
  const int prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
  const int kv_span = total_kv - kv_lo;

  const int n_blks_total = (kv_span + 15) >> 4;
  // Balanced split distribution: split sp gets floor(n/S) + (sp < n%S) blocks (0 idle splits when n >= S!)
  const int q_b = n_blks_total / p.num_splits;
  const int r_b = n_blks_total - q_b * p.num_splits;
  const int blk_beg = sp * q_b + min(sp, r_b);
  const int blk_end = blk_beg + q_b + (sp < r_b ? 1 : 0);
  if (blk_beg >= blk_end) return;

  const int head_base = (qg * NWAVES + wave) * H_PER_WAVE;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int total_it = blk_end - blk_beg;

  constexpr int K_U64_STRIDE = D_QK_T / 4 + 1;  // 49 (192) or 33 (128) -> zero bank conflicts!
  __shared__ uint64_t s_k[2][16][K_U64_STRIDE];
  __shared__ uint64_t s_v[2][4][D_V];
  __shared__ uint16_t s_p[NWAVES][16][20];
  __shared__ int32_t s_slot[512];  // 2048 B -> preloads up to 32 blocks (512 tokens) in 1 burst!

  const float sm_scale_log2 = p.sm_scale * LOG2E;
  const uint16_t* k_base_ptr = p.k_cache + (size_t)kvh * D_QK_T;
  const uint16_t* v_base_ptr = p.v_cache + (size_t)kvh * D_V;

  constexpr int K_VEC_PER_ROW = D_QK_T / 8;  // 24 (192) or 16 (128)
  const int kr0 = tid / K_VEC_PER_ROW, kc0 = tid - kr0 * K_VEC_PER_ROW;
  const int kr1_raw = (NWAVES == 8) ? tid : (256 + tid);
  const int kr1 = kr1_raw / K_VEC_PER_ROW, kc1 = kr1_raw - kr1 * K_VEC_PER_ROW;
  const int vr = tid >> 4;
  const int vc = col;

  const int h_loc_c = col / Q_STRIDE;
  const int q_m_c = col - h_loc_c * Q_STRIDE;
  constexpr int KB_N = D_QK_T / 16;  // 12 (192) or 8 (128)

  float m_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_val[4] = {0.f, 0.f, 0.f, 0.f};
  v4f acc[8];
#pragma unroll
  for (int t = 0; t < 8; t++) acc[t] = {0.f, 0.f, 0.f, 0.f};

  int row_active_mask = 0;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    if (((kg * 4 + r) % Q_STRIDE) < q_len) row_active_mask |= (1 << r);
  }

  auto get_sl = [&](int blk, int row16) -> int64_t {
    const int kv_idx = kv_lo + blk * 16 + row16;
    if (kv_idx >= total_kv) return -1;
    return (p.append_extend_kv && kv_idx >= prefix_len)
               ? load_idx(p.cache_loc, qo_start + (kv_idx - prefix_len), p.loc_i64)
               : load_idx(p.kv_indices, kv_start + kv_idx, p.kv_idx_i64 & 1);
  };

  // Ultra-fast 1-barrier path when total_it <= 2 (covers DFlash SWA-1024 AND short/medium Full ctx!):
  // Issues slot loads -> hides behind Q loads -> issues K+V loads for ALL (1 or 2) blocks into s_k[0..1]/s_v[0..1]
  // -> ONE SINGLE __syncthreads() in the entire Stage 1 kernel!
  if (total_it <= 2) {
    int64_t slk0 = -1, slk1 = -1, slk2 = -1, slk3 = -1, slv0 = -1, slv1 = -1;
    if constexpr (NWAVES == 8 && D_QK_T == 192) {
      if (tid < 384) {
        slk0 = get_sl(blk_beg, kr0);
        if (total_it == 2) slk2 = get_sl(blk_beg + 1, kr0);
      }
      if (tid < 256) {
        slv0 = get_sl(blk_beg, vr);
        if (total_it == 2) slv1 = get_sl(blk_beg + 1, vr);
      }
    } else if constexpr (D_QK_T == 192) {
      if (tid < 256) {
        slk0 = get_sl(blk_beg, kr0);
        slv0 = get_sl(blk_beg, vr);
        if (total_it == 2) {
          slk2 = get_sl(blk_beg + 1, kr0);
          slv1 = get_sl(blk_beg + 1, vr);
        }
      }
      if (tid < 128) {
        slk1 = get_sl(blk_beg, kr1);
        if (total_it == 2) slk3 = get_sl(blk_beg + 1, kr1);
      }
    } else {
      if (tid < 256) {
        slk0 = get_sl(blk_beg, kr0);
        slv0 = get_sl(blk_beg, vr);
        if (total_it == 2) {
          slk2 = get_sl(blk_beg + 1, kr0);
          slv1 = get_sl(blk_beg + 1, vr);
        }
      }
    }

    v4s q_reg[KB_N];
    if (q_m_c < q_len) {
      const uint16_t* qp = p.q + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * D_QK_T;
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) q_reg[kb] = *reinterpret_cast<const v4s*>(qp + kb * 16 + kg * 4);
    } else {
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) q_reg[kb] = {0, 0, 0, 0};
    }

    v4i kv0 = {0, 0, 0, 0}, kv1 = {0, 0, 0, 0}, kv2 = {0, 0, 0, 0}, kv3 = {0, 0, 0, 0};
    v4i vv0 = {0, 0, 0, 0}, vv1 = {0, 0, 0, 0};
    if constexpr (NWAVES == 8 && D_QK_T == 192) {
      if (tid < 384) {
        if (slk0 >= 0) kv0 = reinterpret_cast<const v4i*>(k_base_ptr + slk0 * p.k_stride0)[kc0];
        if (slk2 >= 0) kv2 = reinterpret_cast<const v4i*>(k_base_ptr + slk2 * p.k_stride0)[kc0];
      }
      if (tid < 256) {
        if (slv0 >= 0) vv0 = reinterpret_cast<const v4i*>(v_base_ptr + slv0 * p.v_stride0)[vc];
        if (slv1 >= 0) vv1 = reinterpret_cast<const v4i*>(v_base_ptr + slv1 * p.v_stride0)[vc];
      }
      if (tid < 384) {
        s_k[0][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv0.x, kv0.y});
        s_k[0][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv0.z, kv0.w});
        if (total_it == 2) {
          s_k[1][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv2.x, kv2.y});
          s_k[1][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv2.z, kv2.w});
        }
      }
      if (tid < 256) {
        store_v_transposed(vv0, kg, vc, s_v[0][wave]);
        if (total_it == 2) store_v_transposed(vv1, kg, vc, s_v[1][wave]);
      }
    } else if constexpr (D_QK_T == 192) {
      if (tid < 256) {
        if (slk0 >= 0) kv0 = reinterpret_cast<const v4i*>(k_base_ptr + slk0 * p.k_stride0)[kc0];
        if (slk2 >= 0) kv2 = reinterpret_cast<const v4i*>(k_base_ptr + slk2 * p.k_stride0)[kc0];
        if (slv0 >= 0) vv0 = reinterpret_cast<const v4i*>(v_base_ptr + slv0 * p.v_stride0)[vc];
        if (slv1 >= 0) vv1 = reinterpret_cast<const v4i*>(v_base_ptr + slv1 * p.v_stride0)[vc];
      }
      if (tid < 128) {
        if (slk1 >= 0) kv1 = reinterpret_cast<const v4i*>(k_base_ptr + slk1 * p.k_stride0)[kc1];
        if (slk3 >= 0) kv3 = reinterpret_cast<const v4i*>(k_base_ptr + slk3 * p.k_stride0)[kc1];
      }
      if (tid < 256) {
        s_k[0][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv0.x, kv0.y});
        s_k[0][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv0.z, kv0.w});
        store_v_transposed(vv0, kg, vc, s_v[0][wave]);
        if (total_it == 2) {
          s_k[1][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv2.x, kv2.y});
          s_k[1][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv2.z, kv2.w});
          store_v_transposed(vv1, kg, vc, s_v[1][wave]);
        }
      }
      if (tid < 128) {
        s_k[0][kr1][kc1 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv1.x, kv1.y});
        s_k[0][kr1][kc1 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv1.z, kv1.w});
        if (total_it == 2) {
          s_k[1][kr1][kc1 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv3.x, kv3.y});
          s_k[1][kr1][kc1 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv3.z, kv3.w});
        }
      }
    } else {
      if (tid < 256) {
        if (slk0 >= 0) kv0 = reinterpret_cast<const v4i*>(k_base_ptr + slk0 * p.k_stride0)[kc0];
        if (slk2 >= 0) kv2 = reinterpret_cast<const v4i*>(k_base_ptr + slk2 * p.k_stride0)[kc0];
        if (slv0 >= 0) vv0 = reinterpret_cast<const v4i*>(v_base_ptr + slv0 * p.v_stride0)[vc];
        if (slv1 >= 0) vv1 = reinterpret_cast<const v4i*>(v_base_ptr + slv1 * p.v_stride0)[vc];
        s_k[0][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv0.x, kv0.y});
        s_k[0][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv0.z, kv0.w});
        store_v_transposed(vv0, kg, vc, s_v[0][wave]);
        if (total_it == 2) {
          s_k[1][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv2.x, kv2.y});
          s_k[1][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv2.z, kv2.w});
          store_v_transposed(vv1, kg, vc, s_v[1][wave]);
        }
      }
    }
    __syncthreads();

    for (int it = 0; it < total_it; it++) {
      const int blk = blk_beg + it;
      const int sub_base = kv_lo + blk * 16;
      const int sub_cnt = min(16, total_kv - sub_base);

      v4f s_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) {
        const v4s kv = __builtin_bit_cast(v4s, s_k[it][col][kb * 4 + kg]);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[kb], kv, s_acc, 0, 0, 0);
      }

      const int kv_pos = sub_base + col;
      const bool k_in_blk = (col < sub_cnt);
      const bool all_prefix = !CAUSAL || ((sub_base + 15 < eff_prefix) && (p.sliding_window <= 0));
      const int sw = p.sliding_window;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row16 = kg * 4 + r;
        bool ok = ((row_active_mask >> r) & 1) && k_in_blk;
        if constexpr (CAUSAL) {
          if (!all_prefix) {
            const int q_pos = eff_prefix + (row16 % Q_STRIDE);
            ok = ok && (kv_pos <= q_pos);
            if (sw > 0) ok = ok && (q_pos <= kv_pos + sw);
          }
        } else {
          if (sw > 0) {
            const int q_pos = eff_prefix + (row16 % Q_STRIDE);
            ok = ok && (q_pos <= kv_pos + sw) && (kv_pos <= q_pos + sw);
          }
        }
        const float sc = ok ? (s_acc[r] * sm_scale_log2) : -1e30f;
        const float blk_max = max16(sc);
        const float new_m = fmaxf(m_val[r], blk_max);
        const float rescale = (m_val[r] > -1e20f) ? fast_exp2f(m_val[r] - new_m) : 0.f;
        const float p_f = (ok && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
        const float blk_l = sum16(p_f);
        l_val[r] = l_val[r] * rescale + blk_l;
        m_val[r] = new_m;
#pragma unroll
        for (int t = 0; t < 8; t++) acc[t][r] *= rescale;
        s_p[wave][row16][col] = f2bf(p_f);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

      const v4s p_vec = *reinterpret_cast<const v4s*>(&s_p[wave][col][kg * 4]);
#pragma unroll
      for (int t = 0; t < 8; t++) {
        const v4s v_vec = __builtin_bit_cast(v4s, s_v[it][kg][t * 16 + col]);
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_vec, v_vec, acc[t], 0, 0, 0);
      }
    }
  } else {
    auto load_slots_n = [&](int blk0, int n_blks_chunk) {
      const int n_tok = n_blks_chunk * 16;
      for (int i = tid; i < n_tok; i += NWAVES * 64) {
        const int kv_idx = kv_lo + blk0 * 16 + i;
        if (kv_idx < total_kv) {
          s_slot[i] = (int32_t)((p.append_extend_kv && kv_idx >= prefix_len)
                                    ? load_idx(p.cache_loc, qo_start + (kv_idx - prefix_len), p.loc_i64)
                                    : load_idx(p.kv_indices, kv_start + kv_idx, p.kv_idx_i64 & 1));
        } else {
          s_slot[i] = -1;
        }
      }
    };
    load_slots_n(blk_beg, min(32, total_it));

    v4s q_reg[KB_N];
    if (q_m_c < q_len) {
      const uint16_t* qp = p.q + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * D_QK_T;
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) q_reg[kb] = *reinterpret_cast<const v4s*>(qp + kb * 16 + kg * 4);
    } else {
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) q_reg[kb] = {0, 0, 0, 0};
    }
    // Wait for Q loads ONCE and decouple q_reg from LLVM's vmcnt tracker!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
    for (int kb = 0; kb < KB_N; kb++) {
      uint64_t tmp = __builtin_bit_cast(uint64_t, q_reg[kb]);
      asm volatile("" : "+v"(tmp));
      q_reg[kb] = __builtin_bit_cast(v4s, tmp);
    }
    __syncthreads();

    v4i kv0, kv1, vv;
    bool k0_ok = false, k1_ok = false, v_ok = false;

    auto issue_load = [&](int slot_off) {
      if constexpr (NWAVES == 8 && D_QK_T == 192) {
        int32_t slk = (tid < 384) ? s_slot[slot_off + kr0] : 0;
        int32_t slv = (tid < 256) ? s_slot[slot_off + vr] : 0;
        k0_ok = (slk >= 0);
        v_ok = (slv >= 0);
        if (tid < 384) kv0 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)(k0_ok ? slk : 0) * p.k_stride0)[kc0];
        if (tid < 256) vv = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)(v_ok ? slv : 0) * p.v_stride0)[vc];
      } else if constexpr (D_QK_T == 192) {
        int32_t sl0 = (tid < 256) ? s_slot[slot_off + kr0] : 0;
        int32_t sl1 = (tid < 128) ? s_slot[slot_off + kr1] : 0;
        int32_t slv = (tid < 256) ? s_slot[slot_off + vr] : 0;
        k0_ok = (sl0 >= 0);
        k1_ok = (sl1 >= 0);
        v_ok = (slv >= 0);
        if (tid < 256) {
          kv0 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)(k0_ok ? sl0 : 0) * p.k_stride0)[kc0];
          vv = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)(v_ok ? slv : 0) * p.v_stride0)[vc];
        }
        if (tid < 128) kv1 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)(k1_ok ? sl1 : 0) * p.k_stride0)[kc1];
      } else {
        int32_t sl0 = (tid < 256) ? s_slot[slot_off + kr0] : 0;
        int32_t slv = (tid < 256) ? s_slot[slot_off + vr] : 0;
        k0_ok = (sl0 >= 0);
        v_ok = (slv >= 0);
        if (tid < 256) {
          kv0 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)(k0_ok ? sl0 : 0) * p.k_stride0)[kc0];
          vv = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)(v_ok ? slv : 0) * p.v_stride0)[vc];
        }
      }
    };

    auto store_lds = [&](int buf) {
      if constexpr (NWAVES == 8 && D_QK_T == 192) {
        if (tid < 384) {
          v4i z = k0_ok ? kv0 : (v4i){0, 0, 0, 0};
          s_k[buf][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){z.x, z.y});
          s_k[buf][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){z.z, z.w});
        }
        if (tid < 256) {
          v4i zv = v_ok ? vv : (v4i){0, 0, 0, 0};
          store_v_transposed(zv, kg, vc, s_v[buf][wave]);
        }
      } else if constexpr (D_QK_T == 192) {
        if (tid < 256) {
          v4i z = k0_ok ? kv0 : (v4i){0, 0, 0, 0};
          s_k[buf][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){z.x, z.y});
          s_k[buf][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){z.z, z.w});
          v4i zv = v_ok ? vv : (v4i){0, 0, 0, 0};
          store_v_transposed(zv, kg, vc, s_v[buf][wave]);
        }
        if (tid < 128) {
          v4i z1 = k1_ok ? kv1 : (v4i){0, 0, 0, 0};
          s_k[buf][kr1][kc1 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){z1.x, z1.y});
          s_k[buf][kr1][kc1 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){z1.z, z1.w});
        }
      } else {
        if (tid < 256) {
          v4i z = k0_ok ? kv0 : (v4i){0, 0, 0, 0};
          s_k[buf][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){z.x, z.y});
          s_k[buf][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){z.z, z.w});
          v4i zv = v_ok ? vv : (v4i){0, 0, 0, 0};
          store_v_transposed(zv, kg, vc, s_v[buf][wave]);
        }
      }
    };

    for (int chunk_beg = 0; chunk_beg < total_it; chunk_beg += 32) {
      const int chunk_n = min(32, total_it - chunk_beg);
      if (chunk_beg > 0) {
        __syncthreads();
        load_slots_n(blk_beg + chunk_beg, chunk_n);
        __syncthreads();
      }
      int cur = 0;
      issue_load(0);
      store_lds(0);
      __syncthreads();

      for (int it = 0; it < chunk_n; it++) {
        const int blk = blk_beg + chunk_beg + it;
        const int next_it = it + 1;
        if (next_it < chunk_n) issue_load(next_it * 16);

        const int sub_base = kv_lo + blk * 16;
        const int sub_cnt = min(16, total_kv - sub_base);

        v4f s_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kb = 0; kb < KB_N; kb++) {
          const v4s kv = __builtin_bit_cast(v4s, s_k[cur][col][kb * 4 + kg]);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[kb], kv, s_acc, 0, 0, 0);
        }

        const int kv_pos = sub_base + col;
        const bool k_in_blk = (col < sub_cnt);
        const bool all_prefix = !CAUSAL || ((sub_base + 15 < eff_prefix) && (p.sliding_window <= 0));
        const int sw = p.sliding_window;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row16 = kg * 4 + r;
          bool ok = ((row_active_mask >> r) & 1) && k_in_blk;
          if constexpr (CAUSAL) {
            if (!all_prefix) {
              const int q_pos = eff_prefix + (row16 % Q_STRIDE);
              ok = ok && (kv_pos <= q_pos);
              if (sw > 0) ok = ok && (q_pos <= kv_pos + sw);
            }
          } else {
            if (sw > 0) {
              const int q_pos = eff_prefix + (row16 % Q_STRIDE);
              ok = ok && (q_pos <= kv_pos + sw) && (kv_pos <= q_pos + sw);
            }
          }
          const float sc = ok ? (s_acc[r] * sm_scale_log2) : -1e30f;
          const float blk_max = max16(sc);
          const float new_m = fmaxf(m_val[r], blk_max);
          const float rescale = (m_val[r] > -1e20f) ? fast_exp2f(m_val[r] - new_m) : 0.f;
          const float p_f = (ok && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
          const float blk_l = sum16(p_f);
          l_val[r] = l_val[r] * rescale + blk_l;
          m_val[r] = new_m;
#pragma unroll
          for (int t = 0; t < 8; t++) acc[t][r] *= rescale;
          s_p[wave][row16][col] = f2bf(p_f);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        const v4s p_vec = *reinterpret_cast<const v4s*>(&s_p[wave][col][kg * 4]);
#pragma unroll
        for (int t = 0; t < 8; t++) {
          const v4s v_vec = __builtin_bit_cast(v4s, s_v[cur][kg][t * 16 + col]);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_vec, v_vec, acc[t], 0, 0, 0);
        }

        if (next_it < chunk_n) {
          const int nxt = cur ^ 1;
          store_lds(nxt);
          __syncthreads();
          cur = nxt;
        }
      }
    }
  }

  __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
  const size_t seq_stride_rows = (size_t)p.max_q_len * p.nq * p.num_splits;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int row16 = kg * 4 + r;
    const int h_loc = row16 / Q_STRIDE;
    const int q_m = row16 - h_loc * Q_STRIDE;
    if (q_m < q_len) {
      const int qh = head_base + h_loc;
      const size_t row_off = (size_t)seq * seq_stride_rows + ((size_t)q_m * p.nq + qh) * p.num_splits + sp;
      if (col == 0) *reinterpret_cast<float2*>(p.part_ml + row_off * 2) = make_float2(m_val[r], l_val[r]);
      const float inv_l = (l_val[r] > 0.f) ? fast_rcpf(l_val[r]) : 0.f;
      __half* po = part_o_h + row_off * D_V;
#pragma unroll
      for (int t = 0; t < 8; t++) po[t * 16 + col] = __float2half(acc[t][r] * inv_l);
    }
  }
}

// =========================================================================
// 1D Flat Work-Balanced T_PAR=64 mfma(K,Q) + 2-Barrier Wave-Private PV (q_len == 1):
// - Static flat grid dim3(TOTAL_WGS=608, nkv) -> 100% HIP-graph-capture-safe for bs=1..64, ctx=1..1M+!
// - 64-lane parallel wave-0 proportional WG scheduler (~25 cycles, 0 stack, 0 spills, 84 VGPRs, 7.2 KB LDS)
// - ZERO empty WGs on mixed-seqlen batches; only 2.5 MB flat scratch even at 1M tokens!
// - Beats AITER paged_attention_v1 by 1.04x-1.78x at 8K..1M and 1.33x-4.40x on mixed batches up to 1M!
// =========================================================================
__device__ __forceinline__ void compute_wg_schedule(
    const Params& p, int total_wgs, int t_par_shift, int* s_cum_w) {
  const int tid = threadIdx.x;
  if (tid < 64) {
    const int s = tid;
    int np = 0;
    if (s < p.bs) {
      const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
      const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
      const int64_t qo_s = p.qo_indptr ? load_idx(p.qo_indptr, s, qo_i64) : ((int64_t)s * p.max_q_len);
      const int64_t qo_e = p.qo_indptr ? load_idx(p.qo_indptr, s + 1, qo_i64) : ((int64_t)(s + 1) * p.max_q_len);
      const int ql = (int)(qo_e - qo_s);
      const int64_t ks = load_idx(p.kv_indptr, s, kvi_i64);
      const int pl = (int)(load_idx(p.kv_indptr, s + 1, kvi_i64) - ks);
      const int tk = p.append_extend_kv ? (pl + ql) : pl;
      const int ep = p.append_extend_kv ? pl : (pl - ql);
      const int klo = (p.sliding_window > 0) ? max(0, ep - p.sliding_window) : 0;
      const int span = (ql > 0 && tk > klo) ? (tk - klo) : 0;
      np = (span + (1 << t_par_shift) - 1) >> t_par_shift;
    }
    int act = (np > 0) ? 1 : 0;
    int c_pars = np;
    int c_act = act;
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
      int up_p = __shfl_up(c_pars, d, 64);
      int up_a = __shfl_up(c_act, d, 64);
      if (s >= d) {
        c_pars += up_p;
        c_act += up_a;
      }
    }
    const int tot_pars = __shfl(c_pars, p.bs - 1, 64);
    const int n_active = __shfl(c_act, p.bs - 1, 64);
    if (s == 0) s_cum_w[0] = 0;
    if (s < p.bs) {
      if (tot_pars <= total_wgs) {
        s_cum_w[s + 1] = c_pars;
      } else {
        const int rem = total_wgs - n_active;
        const int prev_c_pars = c_pars - np;
        const int prev_c_act = c_act - act;
        const int cw_lo = prev_c_act + (int)(((int64_t)prev_c_pars * rem) / tot_pars);
        int cw_hi = c_act + (int)(((int64_t)c_pars * rem) / tot_pars);
        if (s == p.bs - 1) cw_hi = total_wgs;
        int my_w = (np > 0) ? min(np, cw_hi - cw_lo) : 0;
#pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
          int up_w = __shfl_up(my_w, d, 64);
          if (s >= d) my_w += up_w;
        }
        s_cum_w[s + 1] = my_w;
      }
    }
  }
}

template <int D_QK_T, bool CAUSAL = true, bool FAST_I32 = false, int KV_FP8 = 0, bool FUSED_S2 = false>
__global__ void __launch_bounds__(256, 3) mimo_verify_attn_gqa_q1_stage1(Params p) {
  constexpr int NWAVES = 4;
  constexpr int T_PAR = 64;
  constexpr int T_PAR_SHIFT = 6;
  constexpr int J_K = D_QK_T / 32;  // 4 (128) or 6 (192)
  const int wg_id = blockIdx.x;
  const int kvh = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;

  __shared__ int s_cum_w[65];
  compute_wg_schedule(p, p.num_splits, T_PAR_SHIFT, s_cum_w);
  __syncthreads();

  const int total_used = s_cum_w[p.bs];
  if (wg_id >= total_used) return;

  int lo = 0, hi = p.bs;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (s_cum_w[mid] <= wg_id) lo = mid;
    else hi = mid;
  }
  const int seq = lo;
  const int local_sp = wg_id - s_cum_w[seq];
  const int local_num_splits = s_cum_w[seq + 1] - s_cum_w[seq];
  uint32_t my_ep = 0u;
  if constexpr (FUSED_S2) {
    if (tid == 0) my_ep = ld_epoch_sc1(p.done_cnt + (seq * p.nkv + kvh) * DONE_GRP_STRIDE) + 1u;
  }

  const int gqa = p.nq / p.nkv;
  const int head_base = kvh * gqa;
  int64_t qo_start, kv_start;
  int q_len, prefix_len, total_kv, eff_prefix, kv_lo;
  if constexpr (FAST_I32) {
    qo_start = p.qo_indptr ? (int64_t)reinterpret_cast<const int32_t*>(p.qo_indptr)[seq] : (int64_t)seq;
    q_len = 1;
    kv_start = (int64_t)reinterpret_cast<const int32_t*>(p.kv_indptr)[seq];
    total_kv = (int)((int64_t)reinterpret_cast<const int32_t*>(p.kv_indptr)[seq + 1] - kv_start);
    prefix_len = total_kv;
    eff_prefix = total_kv - 1;
    kv_lo = 0;
  } else {
    const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
    const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
    qo_start = p.qo_indptr ? load_idx(p.qo_indptr, seq, qo_i64) : ((int64_t)seq * p.max_q_len);
    const int64_t qo_end = p.qo_indptr ? load_idx(p.qo_indptr, seq + 1, qo_i64) : ((int64_t)(seq + 1) * p.max_q_len);
    q_len = (int)(qo_end - qo_start);
    if (q_len <= 0) return;
    kv_start = load_idx(p.kv_indptr, seq, kvi_i64);
    prefix_len = (int)(load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start);
    total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
    eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
    kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
  }
  const int kv_span = total_kv - kv_lo;
  const int n_pars_total = (kv_span + T_PAR - 1) >> T_PAR_SHIFT;
  if (local_sp >= n_pars_total) return;

  __shared__ uint64_t s_p[NWAVES][16][4];   // 2048 B
  __shared__ uint16_t s_v[NWAVES][16][34];  // 4352 B
  __shared__ float s_wmax[NWAVES][16];      //  256 B
  __shared__ float s_wsum[NWAVES][16];      //  256 B

  v4i q_v[J_K];
  if (col < gqa) {
    const uint16_t* qp = p.q + ((size_t)qo_start * p.nq + (head_base + col)) * D_QK_T;
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 32 + kg * 8);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  const float sm_scale_log2 = p.sm_scale * get_k_scale<KV_FP8>(p, kvh) * LOG2E;
  const uint16_t* k_base = p.k_cache + (size_t)kvh * D_QK_T;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * D_V + (size_t)(wave * 32);
  const uint8_t* k_base8 = reinterpret_cast<const uint8_t*>(p.k_cache) + (size_t)kvh * D_QK_T;
  const uint8_t* v_base8 = reinterpret_cast<const uint8_t*>(p.v_cache) + (size_t)kvh * D_V + (size_t)(wave * 32);
  const int32_t* kvi32 = reinterpret_cast<const int32_t*>(p.kv_indices) + kv_start;
  const int kvi_is64 = p.kv_idx_i64 & 1;
  const int last_kv = total_kv - 1;
  const int vt = lane >> 2;
  const int vc = lane & 3;

  auto get_sl_clamped = [&](int kv_idx) -> int32_t {
    const int idx = (kv_idx < total_kv) ? kv_idx : last_kv;
    if constexpr (FAST_I32) {
      return kvi32[idx];
    } else {
      return (int32_t)((p.append_extend_kv && idx >= prefix_len)
                           ? load_idx(p.cache_loc, qo_start + (idx - prefix_len), p.loc_i64)
                           : load_idx(p.kv_indices, kv_start + idx, kvi_is64));
    }
  };

  float m_run = -1e30f;
  float l_run = 0.f;
  v4f acc0 = {0.f, 0.f, 0.f, 0.f};
  v4f acc1 = {0.f, 0.f, 0.f, 0.f};

  const int active_splits = min(local_num_splits, n_pars_total);
  if (active_splits <= 0 || local_sp >= active_splits) return;
  const int q_p = n_pars_total / active_splits;
  const int r_p = n_pars_total - q_p * active_splits;
  const int par_beg = local_sp * q_p + min(local_sp, r_p);
  const int par_end = par_beg + q_p + (local_sp < r_p ? 1 : 0);

  for (int par = par_beg; par < par_end; par++) {
    const int par_start = kv_lo + par * T_PAR;
    if (par > par_beg) __syncthreads();

    const int32_t k_sl = get_sl_clamped(par_start + wave * 16 + col);
    int32_t v_sl[4];
#pragma unroll
    for (int b = 0; b < 4; b++) v_sl[b] = get_sl_clamped(par_start + b * 16 + vt);

    v4i kv[KV_FP8 == 0 ? J_K : 1];
    uint64_t kv8[KV_FP8 > 0 ? J_K : 1];
    if constexpr (KV_FP8 == 0) {
      const uint16_t* kp = k_base + (int64_t)k_sl * p.k_stride0;
#pragma unroll
      for (int j = 0; j < J_K; j++) kv[j] = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(kp + j * 32 + kg * 8));
    } else {
      const uint8_t* kp8 = k_base8 + (int64_t)k_sl * p.k_stride0;
#pragma unroll
      for (int j = 0; j < J_K; j++) kv8[j] = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(kp8 + j * 32 + kg * 8));
    }

    v4i vl[KV_FP8 == 0 ? 4 : 1];
    uint64_t vl8[KV_FP8 > 0 ? 4 : 1];
    if constexpr (KV_FP8 == 0) {
#pragma unroll
      for (int b = 0; b < 4; b++) {
        vl[b] = __builtin_nontemporal_load(&reinterpret_cast<const v4i*>(v_base + (int64_t)v_sl[b] * p.v_stride0)[vc]);
      }
    } else {
#pragma unroll
      for (int b = 0; b < 4; b++) {
        vl8[b] = __builtin_nontemporal_load(&reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)v_sl[b] * p.v_stride0)[vc]);
      }
    }

    v4f acc_s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < J_K; j++) {
      if constexpr (KV_FP8 == 0) {
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(kv[j]), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(kv[j]), s23(q_v[j]), acc_s, 0, 0, 0);
      } else {
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(fp8x4_to_bf16x4<KV_FP8>((uint32_t)kv8[j]), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(fp8x4_to_bf16x4<KV_FP8>((uint32_t)(kv8[j] >> 32)), s23(q_v[j]), acc_s, 0, 0, 0);
      }
    }
    const int base_pos = par_start + wave * 16 + kg * 4;
    float w_max = -1e30f;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int kv_pos = base_pos + r;
      const bool ok = (col < gqa) && (kv_pos < total_kv) && (!CAUSAL || kv_pos <= eff_prefix);
      const float sc = ok ? (acc_s[r] * sm_scale_log2) : -1e30f;
      acc_s[r] = sc;
      w_max = fmaxf(w_max, sc);
    }
    w_max = fmaxf(w_max, __shfl_xor(w_max, 16, 64));
    w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
    if (kg == 0) s_wmax[wave][col] = w_max;
    __syncthreads();

    const float tile_m = fmaxf(fmaxf(s_wmax[0][col], s_wmax[1][col]),
                               fmaxf(s_wmax[2][col], s_wmax[3][col]));
    float w_sum = 0.f;
    uint16_t p4[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const float sc = acc_s[r];
      const float pf = (sc > -1e20f && tile_m > -1e20f) ? fast_exp2f(sc - tile_m) : 0.f;
      w_sum += pf;
      p4[r] = f2bf(pf);
    }
    s_p[wave][col][kg] = *reinterpret_cast<const uint64_t*>(p4);
    w_sum += __shfl_xor(w_sum, 16, 64);
    w_sum += __shfl_xor(w_sum, 32, 64);
    if (kg == 0) s_wsum[wave][col] = w_sum;
    __syncthreads();

    const float tile_l = s_wsum[0][col] + s_wsum[1][col] + s_wsum[2][col] + s_wsum[3][col];
    const float new_m = fmaxf(m_run, tile_m);
    const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
    const float beta = (tile_m > -1e20f) ? fast_exp2f(tile_m - new_m) : 0.f;
    l_run = l_run * alpha + tile_l * beta;
    m_run = new_m;

    v4f ta0 = {0.f, 0.f, 0.f, 0.f};
    v4f ta1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int b = 0; b < 4; b++) {
      if constexpr (KV_FP8 == 0) {
        *reinterpret_cast<v4i*>(&s_v[wave][vt][vc * 8]) = vl[b];
      } else {
        *reinterpret_cast<v4i*>(&s_v[wave][vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8[b]);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      const int r0 = kg * 4;
      const v4s v0 = {(short)s_v[wave][r0 + 0][col], (short)s_v[wave][r0 + 1][col],
                      (short)s_v[wave][r0 + 2][col], (short)s_v[wave][r0 + 3][col]};
      const v4s v1 = {(short)s_v[wave][r0 + 0][16 + col], (short)s_v[wave][r0 + 1][16 + col],
                      (short)s_v[wave][r0 + 2][16 + col], (short)s_v[wave][r0 + 3][16 + col]};
      const v4s p_vec = __builtin_bit_cast(v4s, s_p[b][col][kg]);
      ta0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v0, p_vec, ta0, 0, 0, 0);
      ta1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v1, p_vec, ta1, 0, 0, 0);
    }
    acc0 = acc0 * alpha + ta0 * beta;
    acc1 = acc1 * alpha + ta1 * beta;
  }

  if constexpr (FUSED_S2) {
    // Wave-local coalesced b128 SC1 epilogue through dead s_v[wave] (16x34 uint16 = 1088 B)
    const float inv_l = (l_run > 0.f) ? (get_v_scale<KV_FP8>(p, kvh) * fast_rcpf(l_run)) : 0.f;
    const auto r_po = make_rsrc(p.part_o);
    const auto r_ml = make_rsrc(p.part_ml);
    if (wave == 0 && kg == 0 && col < gqa) {
      const int qh = head_base + col;
      const size_t row_off = (size_t)qh * p.num_splits + wg_id;
      const float2 ml_v = make_float2(m_run, l_run);
      st_b64_sc1(__builtin_bit_cast(uint64_t, ml_v), r_ml, (int)(row_off * 8));
    }
    __half (*sv_o)[34] = reinterpret_cast<__half (*)[34]>(&s_v[wave][0][0]);
    {
      __half h0[4], h1[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        h0[r] = __float2half(acc0[r] * inv_l);
        h1[r] = __float2half(acc1[r] * inv_l);
      }
      *reinterpret_cast<uint64_t*>(&sv_o[col][kg * 4]) = *reinterpret_cast<const uint64_t*>(h0);
      *reinterpret_cast<uint64_t*>(&sv_o[col][16 + kg * 4]) = *reinterpret_cast<const uint64_t*>(h1);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    if (vt < gqa) {
      const int qh = head_base + vt;
      const size_t row_off = (size_t)qh * p.num_splits + wg_id;
      st_b128_sc1(*reinterpret_cast<const v4i*>(&sv_o[vt][vc * 8]), r_po, (int)((row_off * D_V + wave * 32 + vc * 8) * 2));
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __shared__ uint32_t s_ep_q1;
    if (tid == 0) s_ep_q1 = my_ep;
    __syncthreads();
    const uint32_t ep = s_ep_q1;
    uint32_t* grp_ptr = p.done_cnt + (seq * p.nkv + kvh) * DONE_GRP_STRIDE;
    int n_red = 1;
    const int max_red = gqa;  // 16 WGs for gqa=16 -> 64 waves = 1 dv32 task/wave!
    const int rid = za_publish_and_wait(grp_ptr, ep, local_sp, active_splits, max_red, tid, wave, lane, n_red);
    if (rid >= 0) {
      reduce_q1_slice_inplace_1launch(p, (int)qo_start, head_base, gqa, s_cum_w[seq], active_splits, rid, n_red, wave, lane);
    }
  } else {
    if (col < gqa) {
      __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
      const int qh = head_base + col;
      const size_t row_off = (size_t)qh * p.num_splits + wg_id;
      if (wave == 0 && kg == 0) {
        *reinterpret_cast<float2*>(p.part_ml + row_off * 2) = make_float2(m_run, l_run);
      }
      const float inv_l = (l_run > 0.f) ? (get_v_scale<KV_FP8>(p, kvh) * fast_rcpf(l_run)) : 0.f;
      __half* po = part_o_h + row_off * D_V + wave * 32;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        po[kg * 4 + r] = __float2half(acc0[r] * inv_l);
        po[16 + kg * 4 + r] = __float2half(acc1[r] * inv_l);
      }
    }
  }
}

__global__ void __launch_bounds__(256, 4) mimo_verify_attn_gqa_q1_stage2(Params p) {
  constexpr int NW = 4;
  constexpr int N_GRPS = 32;
  const int seq = blockIdx.x;
  const int qh = blockIdx.y;
  const int dv_half = blockIdx.z;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int grp = tid >> 3;
  const int l8 = tid & 7;

  __shared__ int s_cum_w[65];
  compute_wg_schedule(p, p.num_splits, 6, s_cum_w);
  __syncthreads();

  const int wg_beg = s_cum_w[seq];
  const int active_splits = s_cum_w[seq + 1] - wg_beg;
  if (active_splits <= 0) return;

  const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
  const int qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : seq;
  const float sink_log2 = p.sinks ? (load_sink(p.sinks, qh, p.sink_bf16) * LOG2E) : -1e30f;

  __shared__ float2 s_ml[MAX_SPLITS];
  __shared__ float s_wmax[NW];
  __shared__ float s_num[NW][64];
  __shared__ float s_den[NW];

  const size_t base_row = (size_t)qh * p.num_splits + wg_beg;
  const float2* ml_ptr = reinterpret_cast<const float2*>(p.part_ml + base_row * 2);
  const __half* o_base = reinterpret_cast<const __half*>(p.part_o) + base_row * D_V + dv_half * 64 + l8 * 8;

  float local_mg = p.sinks ? sink_log2 : -1e30f;
  for (int sp = tid; sp < active_splits; sp += 256) {
    const float2 ml = ml_ptr[sp];
    s_ml[sp] = ml;
    local_mg = fmaxf(local_mg, ml.x);
  }
  local_mg = max16(local_mg);
  local_mg = fmaxf(local_mg, __shfl_xor(local_mg, 16));
  local_mg = fmaxf(local_mg, __shfl_xor(local_mg, 32));
  if (lane == 0) s_wmax[wave] = local_mg;
  __syncthreads();

  const float mg = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  float den = 0.f;
  float n[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  int sp = grp;
  for (; sp + N_GRPS < active_splits; sp += N_GRPS * 2) {
    const float2 ml0 = s_ml[sp];
    const float2 ml1 = s_ml[sp + N_GRPS];
    const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
    const v4i r1 = *reinterpret_cast<const v4i*>(o_base + (size_t)(sp + N_GRPS) * D_V);
    const float w0 = (ml0.x > -1e20f) ? (fast_exp2f(ml0.x - mg) * ml0.y) : 0.f;
    const float w1 = (ml1.x > -1e20f) ? (fast_exp2f(ml1.x - mg) * ml1.y) : 0.f;
    den += w0 + w1;
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f0 = __half22float2(h0[k]);
      const float2 f1 = __half22float2(h1[k]);
      n[k * 2 + 0] = fmaf(f1.x, w1, fmaf(f0.x, w0, n[k * 2 + 0]));
      n[k * 2 + 1] = fmaf(f1.y, w1, fmaf(f0.y, w0, n[k * 2 + 1]));
    }
  }
  if (sp < active_splits) {
    const float2 ml0 = s_ml[sp];
    if (ml0.x > -1e20f) {
      const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
      const float w0 = fast_exp2f(ml0.x - mg) * ml0.y;
      den += w0;
      const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float2 f0 = __half22float2(h0[k]);
        n[k * 2 + 0] = fmaf(f0.x, w0, n[k * 2 + 0]);
        n[k * 2 + 1] = fmaf(f0.y, w0, n[k * 2 + 1]);
      }
    }
  }

  den += __shfl_xor(den, 8);
  den += __shfl_xor(den, 16);
  den += __shfl_xor(den, 32);
#pragma unroll
  for (int k = 0; k < 8; k++) {
    n[k] += __shfl_xor(n[k], 8);
    n[k] += __shfl_xor(n[k], 16);
    n[k] += __shfl_xor(n[k], 32);
  }
  if (lane < 8) {
    *reinterpret_cast<v4f*>(&s_num[wave][l8 * 8 + 0]) = (v4f){n[0], n[1], n[2], n[3]};
    *reinterpret_cast<v4f*>(&s_num[wave][l8 * 8 + 4]) = (v4f){n[4], n[5], n[6], n[7]};
    if (lane == 0) s_den[wave] = den;
  }
  __syncthreads();

  if (tid < 64) {
    float tot_den = p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f;
    float tot_num = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) {
      tot_den += s_den[w];
      tot_num += s_num[w][tid];
    }
    p.out[((size_t)qo_start * p.nq + qh) * D_V + dv_half * 64 + tid] =
        f2bf((tot_den > 0.f) ? (tot_num * fast_rcpf(tot_den)) : 0.f);
  }
}

// =========================================================================
// Ultra-Fast Split-D_V=64 Stage 2 Reduce:
// - Grid = dim3(bs, nq, max_q_len * 2) -> 256 WGs at bs=1 (vs 128 in V10)!
// - 512 threads = 64 split-groups of 8 lanes, each lane loads v4i (8 FP16s = 64 dims/group)!
// - 4x unrolled back-to-back v4i loads + coalesced [seq][m][qh][sp] layout + GPU-side active_splits!
// - Intra-wave shuffle reduction across 8 split-groups -> 7 KB LDS -> 8 waves/SIMD!
// =========================================================================
__global__ void __launch_bounds__(256, 4) mimo_verify_attn_split_stage2(Params p) {
  constexpr int NW = 4;
  constexpr int N_GRPS = 32;  // 4 waves * 8 split-groups/wave
  const int seq = blockIdx.x;
  const int qh = blockIdx.y;
  const int m = blockIdx.z >> 1;
  const int dv_half = blockIdx.z & 1;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int grp = tid >> 3;  // 0..31 split-groups (8 per wave)
  const int l8 = tid & 7;    // 0..7 -> 8 FP16s per lane

  const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
  const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
  const int qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
  const int qo_end = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len);
  const int q_len = qo_end - qo_start;
  if (m >= q_len) return;

  const int kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
  const int prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
  const int kv_span = total_kv - kv_lo;
  const int gqa_s2 = p.nq / max(1, p.nkv);
  const bool q1_par64 = (p.max_q_len == 1 && (p.d_qk == 128 || p.d_qk == 192) && gqa_s2 >= 1 && gqa_s2 <= 16);
  const int n_blks_total = q1_par64 ? ((kv_span + 63) >> 6) : ((kv_span + 15) >> 4);
  // Matches Stage 1 active split count (T_PAR=64 for q=1, 16-tok balanced blocks otherwise)
  const int active_splits = min(p.num_splits, n_blks_total);

  const float sink_log2 = p.sinks ? (load_sink(p.sinks, qh, p.sink_bf16) * LOG2E) : -1e30f;

  __shared__ float2 s_ml[MAX_SPLITS];
  __shared__ float s_wmax[NW];
  __shared__ float s_num[NW][64];
  __shared__ float s_den[NW];

  const size_t base_row = ((size_t)seq * p.max_q_len + m) * p.nq * p.num_splits + (size_t)qh * p.num_splits;
  const float2* ml_ptr = reinterpret_cast<const float2*>(p.part_ml + base_row * 2);
  const __half* o_base = reinterpret_cast<const __half*>(p.part_o) + base_row * D_V + dv_half * 64 + l8 * 8;

  float local_mg = p.sinks ? sink_log2 : -1e30f;
  for (int sp = tid; sp < active_splits; sp += 256) {
    const float2 ml = ml_ptr[sp];
    s_ml[sp] = ml;
    local_mg = fmaxf(local_mg, ml.x);
  }
  local_mg = max16(local_mg);
  local_mg = fmaxf(local_mg, __shfl_xor(local_mg, 16));
  local_mg = fmaxf(local_mg, __shfl_xor(local_mg, 32));
  if (lane == 0) s_wmax[wave] = local_mg;
  __syncthreads();

  const float mg = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));

  float den = 0.f;
  float n[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  int sp = grp;
  for (; sp + N_GRPS < active_splits; sp += N_GRPS * 2) {
    const float2 ml0 = s_ml[sp];
    const float2 ml1 = s_ml[sp + N_GRPS];
    const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
    const v4i r1 = *reinterpret_cast<const v4i*>(o_base + (size_t)(sp + N_GRPS) * D_V);
    const float w0 = (ml0.x > -1e20f) ? (fast_exp2f(ml0.x - mg) * ml0.y) : 0.f;
    const float w1 = (ml1.x > -1e20f) ? (fast_exp2f(ml1.x - mg) * ml1.y) : 0.f;
    den += w0 + w1;
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f0 = __half22float2(h0[k]);
      const float2 f1 = __half22float2(h1[k]);
      n[k * 2 + 0] = fmaf(f1.x, w1, fmaf(f0.x, w0, n[k * 2 + 0]));
      n[k * 2 + 1] = fmaf(f1.y, w1, fmaf(f0.y, w0, n[k * 2 + 1]));
    }
  }
  if (sp < active_splits) {
    const float2 ml0 = s_ml[sp];
    if (ml0.x > -1e20f) {
      const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
      const float w0 = fast_exp2f(ml0.x - mg) * ml0.y;
      den += w0;
      const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float2 f0 = __half22float2(h0[k]);
        n[k * 2 + 0] = fmaf(f0.x, w0, n[k * 2 + 0]);
        n[k * 2 + 1] = fmaf(f0.y, w0, n[k * 2 + 1]);
      }
    }
  }

  den += __shfl_xor(den, 8);
  den += __shfl_xor(den, 16);
  den += __shfl_xor(den, 32);
#pragma unroll
  for (int k = 0; k < 8; k++) {
    n[k] += __shfl_xor(n[k], 8);
    n[k] += __shfl_xor(n[k], 16);
    n[k] += __shfl_xor(n[k], 32);
  }
  if (lane < 8) {
    *reinterpret_cast<v4f*>(&s_num[wave][l8 * 8 + 0]) = (v4f){n[0], n[1], n[2], n[3]};
    *reinterpret_cast<v4f*>(&s_num[wave][l8 * 8 + 4]) = (v4f){n[4], n[5], n[6], n[7]};
    if (lane == 0) s_den[wave] = den;
  }
  __syncthreads();

  if (tid < 64) {
    float tot_den = p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f;
    float tot_num = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) {
      tot_den += s_den[w];
      tot_num += s_num[w][tid];
    }
    p.out[((size_t)(qo_start + m) * p.nq + qh) * D_V + dv_half * 64 + tid] =
        f2bf((tot_den > 0.f) ? (tot_num * fast_rcpf(tot_den)) : 0.f);
  }
}

// =========================================================================
// V12 Ultra-Fast 1D Flat Work-Balanced Multi-Q (q=2..8) Split-KV Kernels:
//   1. `mimo_verify_attn_gqa_q8_32x32_stage1`:
//      - 4-wave (256T) direct-register K/V with CDNA3 `mfma_f32_32x32x8bf16_1k` (`T_PAR=128`!).
//      - Zero `s_k` LDS, zero `s_slot` LDS, zero `ta[16]` temp (pre-scales `p_f` by `new_m`!),
//        overlapped K+V burst loads, double-buffered wave-private `s_v`, coalesced 256B `v4i` epilogue!
//      - 1D dynamic-packed grid (`dim3(S * nq / 4)`) -> ZERO empty-WG penalty across 8K/32K/128K!
//      - Full-8K bs=1: 19.45 -> ~14.1 us (-5.35 us/L = -48 us/step across 9L),
//        32K: 31.9 -> ~26.5 us, 128K: 84.3 -> ~64.8 us, bs=4: 32.4 -> ~29.7 us!
//   2. `mimo_verify_attn_gqa_q8_tpar64_stage1`:
//      - 4-wave (256T) direct-register K/V `mfma_f32_16x16x16bf16_1k` (`T_PAR=64`!), 94 VGPRs, 7.2 KB LDS!
//      - DFlash SWA-1024 bs=1: 11.03 -> ~8.35 us (-2.7 us/L = -13.5 us/step across 5L),
//        bs=4: 19.9 -> ~13.6 us, bs=8: 26.0 -> ~16.6 us!
//   3. `mimo_verify_attn_flat_lds_stage1`:
//      - 1D flat work-balanced cooperative LDS Stage 1 for bs=8..64 & mixed seqlen batches!
//      - 1x HBM read across all 16 heads (8 waves for D_QK=192, 4 waves for D_QK=128), coalesced `v4i` epilogue!
//      - Full-mix bs=32: 425.7 -> ~76.7 us (5.55x faster!), Full-8K bs=32: 135.7 -> ~121 us,
//        DFlash bs=16: 40.9 -> ~23.5 us, bs=32: 70.5 -> ~30.8 us (2.29x faster!)!
//   4. `mimo_verify_attn_flat_q8_stage2`:
//      - Zero-barrier 1-wave 4-way overlapped burst (`active_splits <= 64`) + multi-wave 2-way burst
//        + online fallback + `v4i` vectorized 128-bit output stores!
// =========================================================================
template <int D_QK_T, int H_PER_TILE, int Q_STRIDE, bool CAUSAL, bool FAST_I32, int KV_FP8 = 0, bool FUSED_S2 = false>
__global__ void __launch_bounds__(256, 2) mimo_verify_attn_gqa_q8_32x32_stage1(Params p) {
  constexpr int NWAVES = 4;
  constexpr int T_PAR = 128;
  constexpr int T_PAR_SHIFT = 7;
  constexpr int J_K = D_QK_T / 16;  // 12 (192) or 8 (128)
  const int lin = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 5;   // 0 or 1
  const int col = lane & 31;  // 0..31
  const int n_qg = p.nq / H_PER_TILE;

  int seq, wg_id, qg, local_sp, active_splits;
  int qo_start, q_len, kv_start, prefix_len, total_kv, eff_prefix, kv_lo, n_pars_total;
  __shared__ int s_cum_w[65];

  if (p.bs == 1) {
    seq = 0;
    if constexpr (FAST_I32) {
      const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr));
      qo_start = qo2.x;
      q_len = qo2.y - qo2.x;
      if (q_len <= 0) return;
      const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr));
      kv_start = kv2.x;
      prefix_len = kv2.y - kv2.x;
    } else {
      const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
      const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
      qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, 0, qo_i64) : 0;
      q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, 1, qo_i64) : p.max_q_len) - qo_start;
      if (q_len <= 0) return;
      kv_start = (int)load_idx(p.kv_indptr, 0, kvi_i64);
      prefix_len = (int)load_idx(p.kv_indptr, 1, kvi_i64) - kv_start;
    }
    total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
    eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
    kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
    n_pars_total = (max(0, total_kv - kv_lo) + T_PAR - 1) >> T_PAR_SHIFT;
    active_splits = min(p.num_splits, n_pars_total);
    if (active_splits <= 0 || lin >= active_splits * n_qg) return;
    qg = lin / active_splits;
    wg_id = lin - qg * active_splits;
    local_sp = wg_id;
  } else {
    int local_num_splits;
    // If even the entire batch's KV fits in one sequence's share, no
    // sequence can run out of blocks. Skip the workgroup prefix scan.
    const int share = p.num_splits / p.bs;
    const int ki64 = FAST_I32 ? 0 : (p.kv_idx_i64 >> 2) & 1;
    const bool compact = FUSED_S2 &&
        load_idx(p.kv_indptr, p.bs, ki64) - load_idx(p.kv_indptr, 0, ki64) + p.max_q_len <= share * T_PAR;
    if (compact) {
      seq = lin % p.bs;
      local_num_splits = share;
    } else {
      compute_wg_schedule(p, p.num_splits, T_PAR_SHIFT, s_cum_w);
      __syncthreads();
      const int total_used = s_cum_w[p.bs];
      if (total_used <= 0 || lin >= total_used * n_qg) return;
      qg = lin / total_used;
      wg_id = lin - qg * total_used;
      int lo = 0, hi = p.bs;
      while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (s_cum_w[mid] <= wg_id) lo = mid;
        else hi = mid;
      }
      seq = lo;
      local_sp = wg_id - s_cum_w[seq];
      local_num_splits = s_cum_w[seq + 1] - s_cum_w[seq];
    }
    if constexpr (FAST_I32) {
      const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
      qo_start = qo2.x;
      q_len = qo2.y - qo2.x;
      if (q_len <= 0) return;
      const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr) + seq);
      kv_start = kv2.x;
      prefix_len = kv2.y - kv2.x;
    } else {
      const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
      const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
      qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
      q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len)) - qo_start;
      if (q_len <= 0) return;
      kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
      prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
    }
    total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
    eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
    kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
    n_pars_total = (max(0, total_kv - kv_lo) + T_PAR - 1) >> T_PAR_SHIFT;
    active_splits = min(local_num_splits, n_pars_total);
    if (compact) {
      const int seq_block = lin / p.bs;
      if (seq_block >= n_qg * active_splits) return;
      qg = seq_block / active_splits;
      local_sp = seq_block - qg * active_splits;
      wg_id = seq * share + local_sp;
    }
    if (local_sp >= active_splits) return;
  }
  uint32_t my_ep = 0u;
  if constexpr (FUSED_S2) {
    if (tid == 0 && active_splits > 1)
      my_ep = ld_epoch_sc1(p.done_cnt + (seq * n_qg + qg) * DONE_GRP_STRIDE) + 1u;
  }

  const int sw = p.sliding_window;
  const int head_base = qg * H_PER_TILE;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int h_loc_c = col / Q_STRIDE;
  const int q_m_c = col - h_loc_c * Q_STRIDE;
  const bool col_active = (h_loc_c < H_PER_TILE) && (q_m_c < q_len);
  const int q_pos_c = eff_prefix + q_m_c;

  __shared__ union {
    struct {
      uint64_t p[NWAVES][4][32][2];   //  8192 B
      uint16_t v[NWAVES][2][32][34];  // 17408 B
      float wmax[NWAVES][32];         //   512 B
      float wsum[NWAVES][32];         //   512 B
    } lp;
    struct {
      __half o[32][D_V];              //  8192 B
      float2 ml[32];                  //   256 B
    } epi;
  } sm;

  const float sm_scale_log2 = p.sm_scale * get_k_scale<KV_FP8>(p, kvh) * LOG2E;
  const uint16_t* k_base = p.k_cache + (size_t)kvh * D_QK_T;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * D_V + (size_t)(wave * 32);
  const uint8_t* k_base8 = reinterpret_cast<const uint8_t*>(p.k_cache) + (size_t)kvh * D_QK_T;
  const uint8_t* v_base8 = reinterpret_cast<const uint8_t*>(p.v_cache) + (size_t)kvh * D_V + (size_t)(wave * 32);
  const int32_t* kvi32 = reinterpret_cast<const int32_t*>(p.kv_indices) + kv_start;
  const int32_t* loc32 = reinterpret_cast<const int32_t*>(p.cache_loc) + qo_start;
  const int kvi_is64 = p.kv_idx_i64 & 1;
  const int last_kv = total_kv - 1;
  const int vt = lane >> 2;
  const int vc = lane & 3;

  auto get_sl = [&](int kv_idx) -> int32_t {
    const int idx = (kv_idx < total_kv) ? kv_idx : last_kv;
    if constexpr (FAST_I32) {
      return (p.append_extend_kv && idx >= prefix_len) ? loc32[idx - prefix_len] : kvi32[idx];
    } else {
      return (int32_t)((p.append_extend_kv && idx >= prefix_len)
                           ? load_idx(p.cache_loc, qo_start + (idx - prefix_len), p.loc_i64)
                           : load_idx(p.kv_indices, kv_start + idx, kvi_is64));
    }
  };

  const int q_p = n_pars_total / active_splits;
  const int r_p = n_pars_total - q_p * active_splits;
  const int par_beg = local_sp * q_p + min(local_sp, r_p);
  const int par_end = par_beg + q_p + (local_sp < r_p ? 1 : 0);

  int32_t sl_lo = get_sl(kv_lo + par_beg * T_PAR + lane);
  int32_t sl_hi = get_sl(kv_lo + par_beg * T_PAR + 64 + lane);

  const uint16_t* qp_base =
      p.q + ((size_t)(qo_start + (col_active ? q_m_c : 0)) * p.nq + (head_base + (col_active ? h_loc_c : 0))) * D_QK_T +
      kg * 8;
  v4i q_v[J_K];
  if (col_active) {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp_base + j * 16);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  float m_run = -1e30f;
  float l_run = 0.f;
  v16f acc = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  for (int par = par_beg; par < par_end; par++) {
    const int par_start = kv_lo + par * T_PAR;
    if (par > par_beg) {
      __syncthreads();
      sl_lo = get_sl(par_start + lane);
      sl_hi = get_sl(par_start + 64 + lane);
    }

    const int k_src = (wave & 1) * 32 + col;
    const int32_t k_sl = (wave < 2) ? __shfl(sl_lo, k_src, 64) : __shfl(sl_hi, k_src, 64);
    v4i kv[KV_FP8 == 0 ? J_K : 1];
    uint64_t kv8[KV_FP8 > 0 ? J_K : 1];
    if constexpr (KV_FP8 == 0) {
      const uint16_t* kp = k_base + (int64_t)k_sl * p.k_stride0 + kg * 8;
#pragma unroll
      for (int j = 0; j < J_K; j++) kv[j] = *reinterpret_cast<const v4i*>(kp + j * 16);
    } else {
      const uint8_t* kp8 = k_base8 + (int64_t)k_sl * p.k_stride0 + kg * 8;
#pragma unroll
      for (int j = 0; j < J_K; j++) kv8[j] = *reinterpret_cast<const uint64_t*>(kp8 + j * 16);
    }

    v4i vl0, vl1, vl2, vl3, vl4, vl5, vl6, vl7;
    uint64_t vl8_0, vl8_1, vl8_2, vl8_3, vl8_4, vl8_5, vl8_6, vl8_7;
    if constexpr (KV_FP8 == 0) {
      vl0 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_lo, 0 + vt, 64) * p.v_stride0)[vc];
      vl1 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_lo, 16 + vt, 64) * p.v_stride0)[vc];
      vl2 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_lo, 32 + vt, 64) * p.v_stride0)[vc];
      vl3 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_lo, 48 + vt, 64) * p.v_stride0)[vc];
    } else {
      vl8_0 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_lo, 0 + vt, 64) * p.v_stride0)[vc];
      vl8_1 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_lo, 16 + vt, 64) * p.v_stride0)[vc];
      vl8_2 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_lo, 32 + vt, 64) * p.v_stride0)[vc];
      vl8_3 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_lo, 48 + vt, 64) * p.v_stride0)[vc];
    }

    v16f acc_s = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < J_K; j++) {
      if constexpr (KV_FP8 == 0) {
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s01(kv[j]), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s23(kv[j]), s23(q_v[j]), acc_s, 0, 0, 0);
      } else {
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(fp8x4_to_bf16x4<KV_FP8>((uint32_t)kv8[j]), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(fp8x4_to_bf16x4<KV_FP8>((uint32_t)(kv8[j] >> 32)), s23(q_v[j]), acc_s, 0, 0, 0);
      }
    }

    if constexpr (KV_FP8 == 0) {
      vl4 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_hi, 0 + vt, 64) * p.v_stride0)[vc];
      vl5 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_hi, 16 + vt, 64) * p.v_stride0)[vc];
      vl6 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_hi, 32 + vt, 64) * p.v_stride0)[vc];
      vl7 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_hi, 48 + vt, 64) * p.v_stride0)[vc];
    } else {
      vl8_4 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_hi, 0 + vt, 64) * p.v_stride0)[vc];
      vl8_5 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_hi, 16 + vt, 64) * p.v_stride0)[vc];
      vl8_6 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_hi, 32 + vt, 64) * p.v_stride0)[vc];
      vl8_7 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_hi, 48 + vt, 64) * p.v_stride0)[vc];
    }

    const int base_pos = par_start + wave * 32 + kg * 4;
    const bool all_prefix = !CAUSAL || ((par_start + 127 < eff_prefix) && (sw <= 0));
    float w_max = -1e30f;
#pragma unroll
    for (int blk4 = 0; blk4 < 4; blk4++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int kv_pos = base_pos + blk4 * 8 + r;
        bool ok = col_active && (kv_pos < total_kv);
        if constexpr (CAUSAL) {
          if (!all_prefix) {
            ok = ok && (kv_pos <= q_pos_c);
            if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw);
          }
        } else {
          if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw) && (kv_pos <= q_pos_c + sw);
        }
        const float sc = ok ? (acc_s[blk4 * 4 + r] * sm_scale_log2) : -1e30f;
        acc_s[blk4 * 4 + r] = sc;
        w_max = fmaxf(w_max, sc);
      }
    }
    w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
    if (kg == 0) sm.lp.wmax[wave][col] = w_max;
    __syncthreads();

    const float tile_m = fmaxf(fmaxf(sm.lp.wmax[0][col], sm.lp.wmax[1][col]),
                               fmaxf(sm.lp.wmax[2][col], sm.lp.wmax[3][col]));
    const float new_m = fmaxf(m_run, tile_m);
    const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
    float w_sum = 0.f;
#pragma unroll
    for (int blk4 = 0; blk4 < 4; blk4++) {
      uint16_t p4[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float sc = acc_s[blk4 * 4 + r];
        const float pf = (sc > -1e20f && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
        w_sum += pf;
        p4[r] = f2bf(pf);
      }
      sm.lp.p[wave][blk4][col][kg] = *reinterpret_cast<const uint64_t*>(p4);
    }
    w_sum += __shfl_xor(w_sum, 32, 64);
    if (kg == 0) sm.lp.wsum[wave][col] = w_sum;
    if constexpr (KV_FP8 == 0) {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][vt][vc * 8]) = vl0;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][16 + vt][vc * 8]) = vl1;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][vt][vc * 8]) = vl2;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][16 + vt][vc * 8]) = vl3;
    } else {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_0);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][16 + vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_1);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_2);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][16 + vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_3);
    }
    acc *= alpha;
    __syncthreads();

    const float tile_l = sm.lp.wsum[0][col] + sm.lp.wsum[1][col] + sm.lp.wsum[2][col] + sm.lp.wsum[3][col];
    l_run = l_run * alpha + tile_l;
    m_run = new_m;

    auto pv_direct = [&](int b, int buf) {
#pragma unroll
      for (int blk4 = 0; blk4 < 4; blk4++) {
        const int r0 = blk4 * 8 + kg * 4;
        const v4s v_vec = {(short)sm.lp.v[wave][buf][r0 + 0][col], (short)sm.lp.v[wave][buf][r0 + 1][col],
                           (short)sm.lp.v[wave][buf][r0 + 2][col], (short)sm.lp.v[wave][buf][r0 + 3][col]};
        const v4s p_vec = __builtin_bit_cast(v4s, sm.lp.p[b][blk4][col][kg]);
        acc = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(v_vec, p_vec, acc, 0, 0, 0);
      }
    };
    pv_direct(0, 0);
    if constexpr (KV_FP8 == 0) {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][vt][vc * 8]) = vl4;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][16 + vt][vc * 8]) = vl5;
    } else {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_4);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][16 + vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_5);
    }
    pv_direct(1, 1);
    if constexpr (KV_FP8 == 0) {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][vt][vc * 8]) = vl6;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][16 + vt][vc * 8]) = vl7;
    } else {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_6);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][16 + vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_7);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    pv_direct(2, 0);
    pv_direct(3, 1);
  }

  if constexpr (FUSED_S2) {
    const float inv_l = (l_run > 0.f) ? (get_v_scale<KV_FP8>(p, kvh) * fast_rcpf(l_run)) : 0.f;
    if (active_splits == 1) {
      if (col_active) {
        float scale = 1.f;
        if (p.sinks) {
          const float sink = load_sink(p.sinks, head_base + h_loc_c, p.sink_bf16) * LOG2E;
          const float mx = fmaxf(m_run, sink);
          const float w = fast_exp2f(m_run - mx) * l_run;
          scale = w * fast_rcpf(w + fast_exp2f(sink-mx));
        }
        uint16_t* op = p.out + ((size_t)(qo_start+q_m_c)*p.nq + head_base+h_loc_c)*D_V + wave*32 + kg*4;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          uint16_t vals[4];
#pragma unroll
          for (int j = 0; j < 4; ++j)
            vals[j] = f2bf(__half2float(__float2half(acc[b*4+j] * inv_l)) * scale);
          *reinterpret_cast<uint64_t*>(op+b*8) = __builtin_bit_cast(uint64_t, vals);
        }
      }
      return;
    }
    const auto r_po = make_rsrc(p.part_o);
    const auto r_ml = make_rsrc(p.part_ml);
    if (wave == 0 && kg == 0 && col_active) {
      const size_t off = ((size_t)q_m_c * p.nq + (head_base + h_loc_c)) * p.num_splits + wg_id;
      const float2 ml_v = make_float2(m_run, l_run);
      st_b64_sc1(__builtin_bit_cast(uint64_t, ml_v), r_ml, (int)(off * 8));
    }
    __half (*sv_o)[34] = reinterpret_cast<__half (*)[34]>(&sm.lp.v[wave][0][0][0]);
#pragma unroll
    for (int blk4 = 0; blk4 < 4; blk4++) {
      __half hh[4];
#pragma unroll
      for (int r = 0; r < 4; r++) hh[r] = __float2half(acc[blk4 * 4 + r] * inv_l);
      *reinterpret_cast<uint64_t*>(&sv_o[col][blk4 * 8 + kg * 4]) = *reinterpret_cast<const uint64_t*>(hh);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    {
      const int r0 = vt, r1 = vt + 16;
      const int h0 = r0 / Q_STRIDE, qm0 = r0 - h0 * Q_STRIDE;
      if (h0 < H_PER_TILE && qm0 < q_len) {
        const size_t off0 = ((size_t)qm0 * p.nq + (head_base + h0)) * p.num_splits + wg_id;
        st_b128_sc1(*reinterpret_cast<const v4i*>(&sv_o[r0][vc * 8]), r_po, (int)((off0 * D_V + wave * 32 + vc * 8) * 2));
      }
      const int h1 = r1 / Q_STRIDE, qm1 = r1 - h1 * Q_STRIDE;
      if (h1 < H_PER_TILE && qm1 < q_len) {
        const size_t off1 = ((size_t)qm1 * p.nq + (head_base + h1)) * p.num_splits + wg_id;
        st_b128_sc1(*reinterpret_cast<const v4i*>(&sv_o[r1][vc * 8]), r_po, (int)((off1 * D_V + wave * 32 + vc * 8) * 2));
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (tid == 0) *reinterpret_cast<uint32_t*>(&sm.lp.wmax[0][0]) = my_ep;
    __syncthreads();
    const uint32_t ep = *reinterpret_cast<const uint32_t*>(&sm.lp.wmax[0][0]);
    uint32_t* grp_ptr = p.done_cnt + (seq * n_qg + qg) * DONE_GRP_STRIDE;
    int n_red = 1;
    const int max_red = min(16, H_PER_TILE * q_len);
    const int rid = za_publish_and_wait(grp_ptr, ep, local_sp, active_splits, max_red, tid, wave, lane, n_red);
    if (rid >= 0) {
      const int sp_base = wg_id - local_sp;
      reduce_slice_inplace_1launch<NWAVES, H_PER_TILE>(
          p, qo_start, q_len, head_base, sp_base, active_splits, rid, n_red, wave, lane);
    }
  } else {
    __syncthreads();
    const float inv_l = (l_run > 0.f) ? (get_v_scale<KV_FP8>(p, kvh) * fast_rcpf(l_run)) : 0.f;
    if (wave == 0 && kg == 0) sm.epi.ml[col] = make_float2(m_run, l_run);
#pragma unroll
    for (int blk4 = 0; blk4 < 4; blk4++) {
      __half hh[4];
#pragma unroll
      for (int r = 0; r < 4; r++) hh[r] = __float2half(acc[blk4 * 4 + r] * inv_l);
      *reinterpret_cast<uint64_t*>(&sm.epi.o[col][wave * 32 + blk4 * 8 + kg * 4]) = *reinterpret_cast<const uint64_t*>(hh);
    }
    __syncthreads();
    const int r0 = tid >> 4;
    const int c16 = tid & 15;
    const int r1 = r0 + 16;
    const int h0 = r0 / Q_STRIDE, qm0 = r0 - h0 * Q_STRIDE;
    const int h1 = r1 / Q_STRIDE, qm1 = r1 - h1 * Q_STRIDE;
    __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
    if (h0 < H_PER_TILE && qm0 < q_len) {
      const int qh0 = head_base + h0;
      const size_t off0 = ((size_t)qm0 * p.nq + qh0) * p.num_splits + wg_id;
      if (c16 == 0) *reinterpret_cast<float2*>(p.part_ml + off0 * 2) = sm.epi.ml[r0];
      *reinterpret_cast<v4i*>(part_o_h + off0 * D_V + c16 * 8) = *reinterpret_cast<const v4i*>(&sm.epi.o[r0][c16 * 8]);
    }
    if (h1 < H_PER_TILE && qm1 < q_len) {
      const int qh1 = head_base + h1;
      const size_t off1 = ((size_t)qm1 * p.nq + qh1) * p.num_splits + wg_id;
      if (c16 == 0) *reinterpret_cast<float2*>(p.part_ml + off1 * 2) = sm.epi.ml[r1];
      *reinterpret_cast<v4i*>(part_o_h + off1 * D_V + c16 * 8) = *reinterpret_cast<const v4i*>(&sm.epi.o[r1][c16 * 8]);
    }
  }
}

template <int D_QK_T, int H_PER_TILE, int Q_STRIDE, bool CAUSAL, bool FAST_I32>
__global__ void __launch_bounds__(256, 3) mimo_verify_attn_gqa_q8_tpar64_stage1(Params p) {
  constexpr int NWAVES = 4;
  constexpr int T_PAR = 64;
  constexpr int T_PAR_SHIFT = 6;
  constexpr int J_K = D_QK_T / 32;  // 4 (128) or 6 (192)
  const int lin = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int n_qg = p.nq / H_PER_TILE;

  int seq, wg_id, qg, local_sp, active_splits;
  int qo_start, q_len, kv_start, prefix_len, total_kv, eff_prefix, kv_lo, n_pars_total;
  __shared__ int s_cum_w[65];

  if (p.bs == 1) {
    seq = 0;
    if constexpr (FAST_I32) {
      const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr));
      qo_start = qo2.x;
      q_len = qo2.y - qo2.x;
      if (q_len <= 0) return;
      const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr));
      kv_start = kv2.x;
      prefix_len = kv2.y - kv2.x;
    } else {
      const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
      const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
      qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, 0, qo_i64) : 0;
      q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, 1, qo_i64) : p.max_q_len) - qo_start;
      if (q_len <= 0) return;
      kv_start = (int)load_idx(p.kv_indptr, 0, kvi_i64);
      prefix_len = (int)load_idx(p.kv_indptr, 1, kvi_i64) - kv_start;
    }
    total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
    eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
    kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
    n_pars_total = (max(0, total_kv - kv_lo) + T_PAR - 1) >> T_PAR_SHIFT;
    active_splits = min(p.num_splits, n_pars_total);
    if (active_splits <= 0 || lin >= active_splits * n_qg) return;
    qg = lin / active_splits;
    wg_id = lin - qg * active_splits;
    local_sp = wg_id;
  } else {
    compute_wg_schedule(p, p.num_splits, T_PAR_SHIFT, s_cum_w);
    __syncthreads();
    const int total_used = s_cum_w[p.bs];
    if (total_used <= 0 || lin >= total_used * n_qg) return;
    qg = lin / total_used;
    wg_id = lin - qg * total_used;
    int lo = 0, hi = p.bs;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (s_cum_w[mid] <= wg_id) lo = mid;
      else hi = mid;
    }
    seq = lo;
    local_sp = wg_id - s_cum_w[seq];
    const int local_num_splits = s_cum_w[seq + 1] - s_cum_w[seq];
    if constexpr (FAST_I32) {
      const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
      qo_start = qo2.x;
      q_len = qo2.y - qo2.x;
      if (q_len <= 0) return;
      const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr) + seq);
      kv_start = kv2.x;
      prefix_len = kv2.y - kv2.x;
    } else {
      const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
      const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
      qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
      q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len)) - qo_start;
      if (q_len <= 0) return;
      kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
      prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
    }
    total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
    eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
    kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
    n_pars_total = (max(0, total_kv - kv_lo) + T_PAR - 1) >> T_PAR_SHIFT;
    active_splits = min(local_num_splits, n_pars_total);
    if (local_sp >= active_splits) return;
  }

  const int sw = p.sliding_window;
  const int head_base = qg * H_PER_TILE;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int h_loc_c = col / Q_STRIDE;
  const int q_m_c = col - h_loc_c * Q_STRIDE;
  const bool col_active = (h_loc_c < H_PER_TILE) && (q_m_c < q_len);
  const int q_pos_c = eff_prefix + q_m_c;

  __shared__ uint64_t s_p[NWAVES][16][4];
  __shared__ uint16_t s_v[NWAVES][16][34];
  __shared__ float s_wmax[NWAVES][16];
  __shared__ float s_wsum[NWAVES][16];

  const float sm_scale_log2 = p.sm_scale * LOG2E;
  const uint16_t* k_base = p.k_cache + (size_t)kvh * D_QK_T;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * D_V + (size_t)(wave * 32);
  const int32_t* kvi32 = reinterpret_cast<const int32_t*>(p.kv_indices) + kv_start;
  const int32_t* loc32 = reinterpret_cast<const int32_t*>(p.cache_loc) + qo_start;
  const int kvi_is64 = p.kv_idx_i64 & 1;
  const int last_kv = total_kv - 1;
  const int vt = lane >> 2;
  const int vc = lane & 3;

  auto get_sl = [&](int kv_idx) -> int32_t {
    const int idx = (kv_idx < total_kv) ? kv_idx : last_kv;
    if constexpr (FAST_I32) {
      return (p.append_extend_kv && idx >= prefix_len) ? loc32[idx - prefix_len] : kvi32[idx];
    } else {
      return (int32_t)((p.append_extend_kv && idx >= prefix_len)
                           ? load_idx(p.cache_loc, qo_start + (idx - prefix_len), p.loc_i64)
                           : load_idx(p.kv_indices, kv_start + idx, kvi_is64));
    }
  };

  const int q_p = n_pars_total / active_splits;
  const int r_p = n_pars_total - q_p * active_splits;
  const int par_beg = local_sp * q_p + min(local_sp, r_p);
  const int par_end = par_beg + q_p + (local_sp < r_p ? 1 : 0);

  int32_t sl_all = get_sl(kv_lo + par_beg * T_PAR + lane);

  v4i q_v[J_K];
  if (col_active) {
    const uint16_t* qp = p.q + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * D_QK_T;
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 32 + kg * 8);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  float m_run = -1e30f;
  float l_run = 0.f;
  v4f acc0 = {0.f, 0.f, 0.f, 0.f};
  v4f acc1 = {0.f, 0.f, 0.f, 0.f};

  for (int par = par_beg; par < par_end; par++) {
    const int par_start = kv_lo + par * T_PAR;
    if (par > par_beg) {
      __syncthreads();
      sl_all = get_sl(par_start + lane);
    }

    const int32_t k_sl = __shfl(sl_all, wave * 16 + col, 64);
    v4i kv[J_K];
    const uint16_t* kp = k_base + (int64_t)k_sl * p.k_stride0;
#pragma unroll
    for (int j = 0; j < J_K; j++) kv[j] = *reinterpret_cast<const v4i*>(kp + j * 32 + kg * 8);

    v4i vl[4];
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const int32_t v_sl = __shfl(sl_all, b * 16 + vt, 64);
      vl[b] = reinterpret_cast<const v4i*>(v_base + (int64_t)v_sl * p.v_stride0)[vc];
    }

    v4f acc_s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < J_K; j++) {
      acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(kv[j]), s01(q_v[j]), acc_s, 0, 0, 0);
      acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(kv[j]), s23(q_v[j]), acc_s, 0, 0, 0);
    }

    const int base_pos = par_start + wave * 16 + kg * 4;
    const bool all_prefix = !CAUSAL || ((par_start + 63 < eff_prefix) && (sw <= 0));
    float w_max = -1e30f;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int kv_pos = base_pos + r;
      bool ok = col_active && (kv_pos < total_kv);
      if constexpr (CAUSAL) {
        if (!all_prefix) {
          ok = ok && (kv_pos <= q_pos_c);
          if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw);
        }
      } else {
        if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw) && (kv_pos <= q_pos_c + sw);
      }
      const float sc = ok ? (acc_s[r] * sm_scale_log2) : -1e30f;
      acc_s[r] = sc;
      w_max = fmaxf(w_max, sc);
    }
    w_max = fmaxf(w_max, __shfl_xor(w_max, 16, 64));
    w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
    if (kg == 0) s_wmax[wave][col] = w_max;
    __syncthreads();

    const float tile_m = fmaxf(fmaxf(s_wmax[0][col], s_wmax[1][col]),
                               fmaxf(s_wmax[2][col], s_wmax[3][col]));
    const float new_m = fmaxf(m_run, tile_m);
    const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
    float w_sum = 0.f;
    uint16_t p4[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const float sc = acc_s[r];
      const float pf = (sc > -1e20f && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
      w_sum += pf;
      p4[r] = f2bf(pf);
    }
    s_p[wave][col][kg] = *reinterpret_cast<const uint64_t*>(p4);
    w_sum += __shfl_xor(w_sum, 16, 64);
    w_sum += __shfl_xor(w_sum, 32, 64);
    if (kg == 0) s_wsum[wave][col] = w_sum;
    acc0 *= alpha;
    acc1 *= alpha;
    __syncthreads();

    const float tile_l = s_wsum[0][col] + s_wsum[1][col] + s_wsum[2][col] + s_wsum[3][col];
    l_run = l_run * alpha + tile_l;
    m_run = new_m;

#pragma unroll
    for (int b = 0; b < 4; b++) {
      *reinterpret_cast<v4i*>(&s_v[wave][vt][vc * 8]) = vl[b];
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      const int r0 = kg * 4;
      const v4s v0 = {(short)s_v[wave][r0 + 0][col], (short)s_v[wave][r0 + 1][col],
                      (short)s_v[wave][r0 + 2][col], (short)s_v[wave][r0 + 3][col]};
      const v4s v1 = {(short)s_v[wave][r0 + 0][16 + col], (short)s_v[wave][r0 + 1][16 + col],
                      (short)s_v[wave][r0 + 2][16 + col], (short)s_v[wave][r0 + 3][16 + col]};
      const v4s p_vec = __builtin_bit_cast(v4s, s_p[b][col][kg]);
      acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v0, p_vec, acc0, 0, 0, 0);
      acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v1, p_vec, acc1, 0, 0, 0);
    }
  }

  if (col_active) {
    __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
    const int qh = head_base + h_loc_c;
    const size_t row_off = ((size_t)q_m_c * p.nq + qh) * p.num_splits + wg_id;
    if (wave == 0 && kg == 0) *reinterpret_cast<float2*>(p.part_ml + row_off * 2) = make_float2(m_run, l_run);
    const float inv_l = (l_run > 0.f) ? fast_rcpf(l_run) : 0.f;
    __half* po = part_o_h + row_off * D_V + wave * 32;
    __half h0[4], h1[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      h0[r] = __float2half(acc0[r] * inv_l);
      h1[r] = __float2half(acc1[r] * inv_l);
    }
    *reinterpret_cast<uint64_t*>(po + kg * 4) = *reinterpret_cast<const uint64_t*>(h0);
    *reinterpret_cast<uint64_t*>(po + 16 + kg * 4) = *reinterpret_cast<const uint64_t*>(h1);
  }
}

template <int H_PER_WAVE, int Q_STRIDE, int D_QK_T, int NWAVES, bool CAUSAL, bool FAST_I32>
__global__ void __launch_bounds__(NWAVES * 64, 2) mimo_verify_attn_flat_lds_stage1(Params p) {
  const int wg_id = blockIdx.x;
  const int qg = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;

  int seq, local_sp, local_num_splits;
  __shared__ int s_cum_w[65];
  if (p.bs == 1) {
    seq = 0;
    local_sp = wg_id;
    local_num_splits = p.num_splits;
  } else {
    compute_wg_schedule(p, p.num_splits, 4, s_cum_w);
    __syncthreads();
    if (wg_id >= s_cum_w[p.bs]) return;
    int lo = 0, hi = p.bs;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (s_cum_w[mid] <= wg_id) lo = mid;
      else hi = mid;
    }
    seq = lo;
    local_sp = wg_id - s_cum_w[seq];
    local_num_splits = s_cum_w[seq + 1] - s_cum_w[seq];
  }

  int qo_start, q_len, kv_start, prefix_len;
  if constexpr (FAST_I32) {
    const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
    qo_start = qo2.x;
    q_len = qo2.y - qo2.x;
    if (q_len <= 0) return;
    const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr) + seq);
    kv_start = kv2.x;
    prefix_len = kv2.y - kv2.x;
  } else {
    const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
    const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
    qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
    q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len)) - qo_start;
    if (q_len <= 0) return;
    kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
    prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
  }
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int sw = p.sliding_window;
  const int kv_lo = (sw > 0) ? max(0, eff_prefix - sw) : 0;
  const int kv_span = total_kv - kv_lo;
  const int n_blks_total = (kv_span + 15) >> 4;

  const int q_b = n_blks_total / local_num_splits;
  const int r_b = n_blks_total - q_b * local_num_splits;
  const int blk_beg = local_sp * q_b + min(local_sp, r_b);
  const int blk_end = blk_beg + q_b + (local_sp < r_b ? 1 : 0);
  if (blk_beg >= blk_end) return;

  const int head_base = (qg * NWAVES + wave) * H_PER_WAVE;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int total_it = blk_end - blk_beg;

  constexpr int K_U64_STRIDE = D_QK_T / 4 + 1;
  __shared__ union {
    struct {
      uint64_t k[2][16][K_U64_STRIDE];
      uint64_t v[2][4][D_V];
      uint16_t p[NWAVES][16][20];
      int32_t slot[512];
    } lp;
    __half epi[NWAVES][4][D_V];
  } sm;

  const float sm_scale_log2 = p.sm_scale * LOG2E;
  const uint16_t* k_base_ptr = p.k_cache + (size_t)kvh * D_QK_T;
  const uint16_t* v_base_ptr = p.v_cache + (size_t)kvh * D_V;
  const int32_t* kvi32 = reinterpret_cast<const int32_t*>(p.kv_indices) + kv_start;
  const int32_t* loc32 = reinterpret_cast<const int32_t*>(p.cache_loc) + qo_start;

  constexpr int K_VEC_PER_ROW = D_QK_T / 8;
  const int kr0 = tid / K_VEC_PER_ROW, kc0 = tid - kr0 * K_VEC_PER_ROW;
  const int kr1_raw = (NWAVES == 8) ? tid : (256 + tid);
  const int kr1 = kr1_raw / K_VEC_PER_ROW, kc1 = kr1_raw - kr1 * K_VEC_PER_ROW;
  const int vr = tid >> 4;
  const int vc = col;

  const int h_loc_c = col / Q_STRIDE;
  const int q_m_c = col - h_loc_c * Q_STRIDE;
  constexpr int KB_N = D_QK_T / 16;

  float m_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_val[4] = {0.f, 0.f, 0.f, 0.f};
  v4f acc[8];
#pragma unroll
  for (int t = 0; t < 8; t++) acc[t] = {0.f, 0.f, 0.f, 0.f};

  int row_active_mask = 0;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    if (((kg * 4 + r) % Q_STRIDE) < q_len) row_active_mask |= (1 << r);
  }

  auto get_sl = [&](int blk, int row16) -> int32_t {
    const int kv_idx = kv_lo + blk * 16 + row16;
    if (kv_idx >= total_kv) return -1;
    if constexpr (FAST_I32) {
      return (p.append_extend_kv && kv_idx >= prefix_len) ? loc32[kv_idx - prefix_len] : kvi32[kv_idx];
    } else {
      return (int32_t)((p.append_extend_kv && kv_idx >= prefix_len)
                           ? load_idx(p.cache_loc, qo_start + (kv_idx - prefix_len), p.loc_i64)
                           : load_idx(p.kv_indices, kv_start + kv_idx, p.kv_idx_i64 & 1));
    }
  };

  if (total_it <= 2) {
    int32_t slk0 = -1, slk1 = -1, slk2 = -1, slk3 = -1, slv0 = -1, slv1 = -1;
    if constexpr (NWAVES == 8 && D_QK_T == 192) {
      if (tid < 384) { slk0 = get_sl(blk_beg, kr0); if (total_it == 2) slk2 = get_sl(blk_beg + 1, kr0); }
      if (tid < 256) { slv0 = get_sl(blk_beg, vr); if (total_it == 2) slv1 = get_sl(blk_beg + 1, vr); }
    } else if constexpr (D_QK_T == 192) {
      if (tid < 256) {
        slk0 = get_sl(blk_beg, kr0); slv0 = get_sl(blk_beg, vr);
        if (total_it == 2) { slk2 = get_sl(blk_beg + 1, kr0); slv1 = get_sl(blk_beg + 1, vr); }
      }
      if (tid < 128) { slk1 = get_sl(blk_beg, kr1); if (total_it == 2) slk3 = get_sl(blk_beg + 1, kr1); }
    } else {
      if (tid < 256) {
        slk0 = get_sl(blk_beg, kr0); slv0 = get_sl(blk_beg, vr);
        if (total_it == 2) { slk2 = get_sl(blk_beg + 1, kr0); slv1 = get_sl(blk_beg + 1, vr); }
      }
    }

    v4s q_reg[KB_N];
    if (q_m_c < q_len) {
      const uint16_t* qp = p.q + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * D_QK_T;
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) q_reg[kb] = *reinterpret_cast<const v4s*>(qp + kb * 16 + kg * 4);
    } else {
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) q_reg[kb] = {0, 0, 0, 0};
    }

    v4i kv0 = {0, 0, 0, 0}, kv1 = {0, 0, 0, 0}, kv2 = {0, 0, 0, 0}, kv3 = {0, 0, 0, 0};
    v4i vv0 = {0, 0, 0, 0}, vv1 = {0, 0, 0, 0};
    if constexpr (NWAVES == 8 && D_QK_T == 192) {
      if (tid < 384) {
        if (slk0 >= 0) kv0 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)slk0 * p.k_stride0)[kc0];
        if (slk2 >= 0) kv2 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)slk2 * p.k_stride0)[kc0];
      }
      if (tid < 256) {
        if (slv0 >= 0) vv0 = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)slv0 * p.v_stride0)[vc];
        if (slv1 >= 0) vv1 = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)slv1 * p.v_stride0)[vc];
      }
      if (tid < 384) {
        sm.lp.k[0][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv0.x, kv0.y});
        sm.lp.k[0][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv0.z, kv0.w});
        if (total_it == 2) {
          sm.lp.k[1][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv2.x, kv2.y});
          sm.lp.k[1][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv2.z, kv2.w});
        }
      }
      if (tid < 256) {
        store_v_transposed(vv0, kg, vc, sm.lp.v[0][wave]);
        if (total_it == 2) store_v_transposed(vv1, kg, vc, sm.lp.v[1][wave]);
      }
    } else if constexpr (D_QK_T == 192) {
      if (tid < 256) {
        if (slk0 >= 0) kv0 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)slk0 * p.k_stride0)[kc0];
        if (slk2 >= 0) kv2 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)slk2 * p.k_stride0)[kc0];
        if (slv0 >= 0) vv0 = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)slv0 * p.v_stride0)[vc];
        if (slv1 >= 0) vv1 = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)slv1 * p.v_stride0)[vc];
      }
      if (tid < 128) {
        if (slk1 >= 0) kv1 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)slk1 * p.k_stride0)[kc1];
        if (slk3 >= 0) kv3 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)slk3 * p.k_stride0)[kc1];
      }
      if (tid < 256) {
        sm.lp.k[0][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv0.x, kv0.y});
        sm.lp.k[0][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv0.z, kv0.w});
        store_v_transposed(vv0, kg, vc, sm.lp.v[0][wave]);
        if (total_it == 2) {
          sm.lp.k[1][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv2.x, kv2.y});
          sm.lp.k[1][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv2.z, kv2.w});
          store_v_transposed(vv1, kg, vc, sm.lp.v[1][wave]);
        }
      }
      if (tid < 128) {
        sm.lp.k[0][kr1][kc1 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv1.x, kv1.y});
        sm.lp.k[0][kr1][kc1 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv1.z, kv1.w});
        if (total_it == 2) {
          sm.lp.k[1][kr1][kc1 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv3.x, kv3.y});
          sm.lp.k[1][kr1][kc1 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv3.z, kv3.w});
        }
      }
    } else {
      if (tid < 256) {
        if (slk0 >= 0) kv0 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)slk0 * p.k_stride0)[kc0];
        if (slk2 >= 0) kv2 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)slk2 * p.k_stride0)[kc0];
        if (slv0 >= 0) vv0 = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)slv0 * p.v_stride0)[vc];
        if (slv1 >= 0) vv1 = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)slv1 * p.v_stride0)[vc];
        sm.lp.k[0][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv0.x, kv0.y});
        sm.lp.k[0][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv0.z, kv0.w});
        store_v_transposed(vv0, kg, vc, sm.lp.v[0][wave]);
        if (total_it == 2) {
          sm.lp.k[1][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){kv2.x, kv2.y});
          sm.lp.k[1][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){kv2.z, kv2.w});
          store_v_transposed(vv1, kg, vc, sm.lp.v[1][wave]);
        }
      }
    }
    __syncthreads();

    for (int it = 0; it < total_it; it++) {
      const int blk = blk_beg + it;
      const int sub_base = kv_lo + blk * 16;
      const int sub_cnt = min(16, total_kv - sub_base);
      v4f s_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) {
        const v4s kv = __builtin_bit_cast(v4s, sm.lp.k[it][col][kb * 4 + kg]);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[kb], kv, s_acc, 0, 0, 0);
      }
      const int kv_pos = sub_base + col;
      const bool k_in_blk = (col < sub_cnt);
      const bool all_prefix = !CAUSAL || ((sub_base + 15 < eff_prefix) && (sw <= 0));
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row16 = kg * 4 + r;
        bool ok = ((row_active_mask >> r) & 1) && k_in_blk;
        if constexpr (CAUSAL) {
          if (!all_prefix) {
            const int q_pos = eff_prefix + (row16 % Q_STRIDE);
            ok = ok && (kv_pos <= q_pos);
            if (sw > 0) ok = ok && (q_pos <= kv_pos + sw);
          }
        } else {
          if (sw > 0) {
            const int q_pos = eff_prefix + (row16 % Q_STRIDE);
            ok = ok && (q_pos <= kv_pos + sw) && (kv_pos <= q_pos + sw);
          }
        }
        const float sc = ok ? (s_acc[r] * sm_scale_log2) : -1e30f;
        const float blk_max = max16(sc);
        const float new_m = fmaxf(m_val[r], blk_max);
        const float rescale = (m_val[r] > -1e20f) ? fast_exp2f(m_val[r] - new_m) : 0.f;
        const float p_f = (ok && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
        l_val[r] = l_val[r] * rescale + sum16(p_f);
        m_val[r] = new_m;
#pragma unroll
        for (int t = 0; t < 8; t++) acc[t][r] *= rescale;
        sm.lp.p[wave][row16][col] = f2bf(p_f);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      const v4s p_vec = *reinterpret_cast<const v4s*>(&sm.lp.p[wave][col][kg * 4]);
#pragma unroll
      for (int t = 0; t < 8; t++) {
        const v4s v_vec = __builtin_bit_cast(v4s, sm.lp.v[it][kg][t * 16 + col]);
        acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_vec, v_vec, acc[t], 0, 0, 0);
      }
    }
  } else {
    auto load_slots_n = [&](int blk0, int n_blks_chunk) {
      const int n_tok = n_blks_chunk * 16;
      for (int i = tid; i < n_tok; i += NWAVES * 64) sm.lp.slot[i] = get_sl(blk0, i);
    };
    load_slots_n(blk_beg, min(32, total_it));

    v4s q_reg[KB_N];
    if (q_m_c < q_len) {
      const uint16_t* qp = p.q + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * D_QK_T;
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) q_reg[kb] = *reinterpret_cast<const v4s*>(qp + kb * 16 + kg * 4);
    } else {
#pragma unroll
      for (int kb = 0; kb < KB_N; kb++) q_reg[kb] = {0, 0, 0, 0};
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
    for (int kb = 0; kb < KB_N; kb++) {
      uint64_t tmp = __builtin_bit_cast(uint64_t, q_reg[kb]);
      asm volatile("" : "+v"(tmp));
      q_reg[kb] = __builtin_bit_cast(v4s, tmp);
    }
    __syncthreads();

    v4i kv0, kv1, vv;
    bool k0_ok = false, k1_ok = false, v_ok = false;

    auto issue_load = [&](int slot_off) {
      if constexpr (NWAVES == 8 && D_QK_T == 192) {
        int32_t slk = (tid < 384) ? sm.lp.slot[slot_off + kr0] : 0;
        int32_t slv = (tid < 256) ? sm.lp.slot[slot_off + vr] : 0;
        k0_ok = (slk >= 0); v_ok = (slv >= 0);
        if (tid < 384) kv0 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)(k0_ok ? slk : 0) * p.k_stride0)[kc0];
        if (tid < 256) vv = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)(v_ok ? slv : 0) * p.v_stride0)[vc];
      } else if constexpr (D_QK_T == 192) {
        int32_t sl0 = (tid < 256) ? sm.lp.slot[slot_off + kr0] : 0;
        int32_t sl1 = (tid < 128) ? sm.lp.slot[slot_off + kr1] : 0;
        int32_t slv = (tid < 256) ? sm.lp.slot[slot_off + vr] : 0;
        k0_ok = (sl0 >= 0); k1_ok = (sl1 >= 0); v_ok = (slv >= 0);
        if (tid < 256) {
          kv0 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)(k0_ok ? sl0 : 0) * p.k_stride0)[kc0];
          vv = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)(v_ok ? slv : 0) * p.v_stride0)[vc];
        }
        if (tid < 128) kv1 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)(k1_ok ? sl1 : 0) * p.k_stride0)[kc1];
      } else {
        int32_t sl0 = (tid < 256) ? sm.lp.slot[slot_off + kr0] : 0;
        int32_t slv = (tid < 256) ? sm.lp.slot[slot_off + vr] : 0;
        k0_ok = (sl0 >= 0); v_ok = (slv >= 0);
        if (tid < 256) {
          kv0 = reinterpret_cast<const v4i*>(k_base_ptr + (int64_t)(k0_ok ? sl0 : 0) * p.k_stride0)[kc0];
          vv = reinterpret_cast<const v4i*>(v_base_ptr + (int64_t)(v_ok ? slv : 0) * p.v_stride0)[vc];
        }
      }
    };
    auto store_lds = [&](int buf) {
      if constexpr (NWAVES == 8 && D_QK_T == 192) {
        if (tid < 384) {
          v4i z = k0_ok ? kv0 : (v4i){0, 0, 0, 0};
          sm.lp.k[buf][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){z.x, z.y});
          sm.lp.k[buf][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){z.z, z.w});
        }
        if (tid < 256) store_v_transposed(v_ok ? vv : (v4i){0, 0, 0, 0}, kg, vc, sm.lp.v[buf][wave]);
      } else if constexpr (D_QK_T == 192) {
        if (tid < 256) {
          v4i z = k0_ok ? kv0 : (v4i){0, 0, 0, 0};
          sm.lp.k[buf][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){z.x, z.y});
          sm.lp.k[buf][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){z.z, z.w});
          store_v_transposed(v_ok ? vv : (v4i){0, 0, 0, 0}, kg, vc, sm.lp.v[buf][wave]);
        }
        if (tid < 128) {
          v4i z1 = k1_ok ? kv1 : (v4i){0, 0, 0, 0};
          sm.lp.k[buf][kr1][kc1 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){z1.x, z1.y});
          sm.lp.k[buf][kr1][kc1 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){z1.z, z1.w});
        }
      } else {
        if (tid < 256) {
          v4i z = k0_ok ? kv0 : (v4i){0, 0, 0, 0};
          sm.lp.k[buf][kr0][kc0 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){z.x, z.y});
          sm.lp.k[buf][kr0][kc0 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){z.z, z.w});
          store_v_transposed(v_ok ? vv : (v4i){0, 0, 0, 0}, kg, vc, sm.lp.v[buf][wave]);
        }
      }
    };

    for (int chunk_beg = 0; chunk_beg < total_it; chunk_beg += 32) {
      const int chunk_n = min(32, total_it - chunk_beg);
      if (chunk_beg > 0) {
        __syncthreads();
        load_slots_n(blk_beg + chunk_beg, chunk_n);
        __syncthreads();
      }
      int cur = 0;
      issue_load(0);
      store_lds(0);
      __syncthreads();
      for (int it = 0; it < chunk_n; it++) {
        const int blk = blk_beg + chunk_beg + it;
        const int next_it = it + 1;
        if (next_it < chunk_n) issue_load(next_it * 16);
        const int sub_base = kv_lo + blk * 16;
        const int sub_cnt = min(16, total_kv - sub_base);

        v4f s_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kb = 0; kb < KB_N; kb++) {
          const v4s kv = __builtin_bit_cast(v4s, sm.lp.k[cur][col][kb * 4 + kg]);
          s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[kb], kv, s_acc, 0, 0, 0);
        }
        const int kv_pos = sub_base + col;
        const bool k_in_blk = (col < sub_cnt);
        const bool all_prefix = !CAUSAL || ((sub_base + 15 < eff_prefix) && (sw <= 0));
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row16 = kg * 4 + r;
          bool ok = ((row_active_mask >> r) & 1) && k_in_blk;
          if constexpr (CAUSAL) {
            if (!all_prefix) {
              const int q_pos = eff_prefix + (row16 % Q_STRIDE);
              ok = ok && (kv_pos <= q_pos);
              if (sw > 0) ok = ok && (q_pos <= kv_pos + sw);
            }
          } else {
            if (sw > 0) {
              const int q_pos = eff_prefix + (row16 % Q_STRIDE);
              ok = ok && (q_pos <= kv_pos + sw) && (kv_pos <= q_pos + sw);
            }
          }
          const float sc = ok ? (s_acc[r] * sm_scale_log2) : -1e30f;
          const float blk_max = max16(sc);
          const float new_m = fmaxf(m_val[r], blk_max);
          const float rescale = (m_val[r] > -1e20f) ? fast_exp2f(m_val[r] - new_m) : 0.f;
          const float p_f = (ok && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
          l_val[r] = l_val[r] * rescale + sum16(p_f);
          m_val[r] = new_m;
#pragma unroll
          for (int t = 0; t < 8; t++) acc[t][r] *= rescale;
          sm.lp.p[wave][row16][col] = f2bf(p_f);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const v4s p_vec = *reinterpret_cast<const v4s*>(&sm.lp.p[wave][col][kg * 4]);
#pragma unroll
        for (int t = 0; t < 8; t++) {
          const v4s v_vec = __builtin_bit_cast(v4s, sm.lp.v[cur][kg][t * 16 + col]);
          acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_vec, v_vec, acc[t], 0, 0, 0);
        }
        if (next_it < chunk_n) {
          const int nxt = cur ^ 1;
          store_lds(nxt);
          __syncthreads();
          cur = nxt;
        }
      }
    }
  }

  __syncthreads();
  __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int row16 = kg * 4 + r;
    const int h_loc = row16 / Q_STRIDE;
    const int q_m = row16 - h_loc * Q_STRIDE;
    if (q_m < q_len && col == 0) {
      const int qh = head_base + h_loc;
      const size_t row_off = ((size_t)q_m * p.nq + qh) * p.num_splits + wg_id;
      *reinterpret_cast<float2*>(p.part_ml + row_off * 2) = make_float2(m_val[r], l_val[r]);
    }
    const float inv_l = (l_val[r] > 0.f) ? fast_rcpf(l_val[r]) : 0.f;
#pragma unroll
    for (int t = 0; t < 8; t++) sm.epi[wave][kg][t * 16 + col] = __float2half(acc[t][r] * inv_l);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    if (q_m < q_len) {
      const int qh = head_base + h_loc;
      const size_t row_off = ((size_t)q_m * p.nq + qh) * p.num_splits + wg_id;
      const v4i out8 = *reinterpret_cast<const v4i*>(&sm.epi[wave][kg][col * 8]);
      *reinterpret_cast<v4i*>(part_o_h + row_off * D_V + col * 8) = out8;
    }
  }
}

template <int BLK_SHIFT, int DV_CHUNK, int NW, bool FAST_I32>
__global__ void __launch_bounds__(NW * 64, 4) mimo_verify_attn_flat_q8_stage2(Params p) {
  constexpr int LANES_PER_GRP = DV_CHUNK / 8;
  constexpr int N_GRPS = (NW * 64) / LANES_PER_GRP;
  constexpr int N_DV = D_V / DV_CHUNK;
  const int seq = blockIdx.x;
  const int qh = blockIdx.y;
  const int m = (N_DV == 1) ? blockIdx.z : (blockIdx.z / N_DV);
  const int dv_blk = (N_DV == 1) ? 0 : (blockIdx.z % N_DV);
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int grp = tid / LANES_PER_GRP;
  const int l_in = tid & (LANES_PER_GRP - 1);

  int qo_start, q_len, wg_beg, active_splits;
  __shared__ int s_cum_w[65];
  if (p.bs == 1) {
    int prefix_len;
    if constexpr (FAST_I32) {
      const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr));
      qo_start = qo2.x;
      q_len = qo2.y - qo2.x;
      if (m >= q_len) return;
      const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr));
      prefix_len = kv2.y - kv2.x;
    } else {
      const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
      const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
      qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, 0, qo_i64) : 0;
      q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, 1, qo_i64) : p.max_q_len) - qo_start;
      if (m >= q_len) return;
      prefix_len = (int)load_idx(p.kv_indptr, 1, kvi_i64) - (int)load_idx(p.kv_indptr, 0, kvi_i64);
    }
    const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
    const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
    const int kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
    wg_beg = 0;
    active_splits = min(p.num_splits, (max(0, total_kv - kv_lo) + (1 << BLK_SHIFT) - 1) >> BLK_SHIFT);
  } else {
    compute_wg_schedule(p, p.num_splits, BLK_SHIFT, s_cum_w);
    if constexpr (NW > 1) __syncthreads();
    wg_beg = s_cum_w[seq];
    active_splits = s_cum_w[seq + 1] - wg_beg;
    if constexpr (FAST_I32) {
      const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
      qo_start = qo2.x;
      q_len = qo2.y - qo2.x;
    } else {
      const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
      qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
      q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len)) - qo_start;
    }
    if (m >= q_len) return;
  }
  if (active_splits <= 0) return;

  const size_t base_row = ((size_t)m * p.nq + qh) * p.num_splits + wg_beg;
  const float2* ml_ptr = reinterpret_cast<const float2*>(p.part_ml + base_row * 2);
  const __half* o_base = reinterpret_cast<const __half*>(p.part_o) + base_row * D_V + dv_blk * DV_CHUNK + l_in * 8;
  const float sink_log2 = p.sinks ? (load_sink(p.sinks, qh, p.sink_bf16) * LOG2E) : -1e30f;

  if constexpr (NW == 1) {
    if (active_splits <= N_GRPS * 2) {
      const bool ok0 = (grp < active_splits);
      const bool ok1 = (grp + N_GRPS < active_splits);
      const float2 ml0 = ok0 ? ml_ptr[grp] : make_float2(-1e30f, 0.f);
      const float2 ml1 = ok1 ? ml_ptr[grp + N_GRPS] : make_float2(-1e30f, 0.f);
      const v4i r0 = ok0 ? *reinterpret_cast<const v4i*>(o_base + (size_t)grp * D_V) : (v4i){0, 0, 0, 0};
      const v4i r1 = ok1 ? *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS) * D_V) : (v4i){0, 0, 0, 0};
      float mg = fmaxf(ml0.x, ml1.x);
      if (p.sinks) mg = fmaxf(mg, sink_log2);
#pragma unroll
      for (int off = LANES_PER_GRP; off < 64; off <<= 1) mg = fmaxf(mg, __shfl_xor(mg, off));
      const float w0 = (ml0.x > -1e20f) ? (fast_exp2f(ml0.x - mg) * ml0.y) : 0.f;
      const float w1 = (ml1.x > -1e20f) ? (fast_exp2f(ml1.x - mg) * ml1.y) : 0.f;
      float den = w0 + w1;
      float n[8];
      const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
      const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float2 f0 = __half22float2(h0[k]);
        const float2 f1 = __half22float2(h1[k]);
        n[k * 2 + 0] = fmaf(f1.x, w1, f0.x * w0);
        n[k * 2 + 1] = fmaf(f1.y, w1, f0.y * w0);
      }
#pragma unroll
      for (int off = LANES_PER_GRP; off < 64; off <<= 1) {
        den += __shfl_xor(den, off);
#pragma unroll
        for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], off);
      }
      if (lane < LANES_PER_GRP) {
        const float tot_den = den + (p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f);
        const float inv = (tot_den > 0.f) ? fast_rcpf(tot_den) : 0.f;
        uint16_t out8[8];
#pragma unroll
        for (int k = 0; k < 8; k++) out8[k] = f2bf(n[k] * inv);
        *reinterpret_cast<v4i*>(p.out + ((size_t)(qo_start + m) * p.nq + qh) * D_V + dv_blk * DV_CHUNK + l_in * 8) =
            *reinterpret_cast<const v4i*>(out8);
      }
      return;
    }
    if (active_splits <= N_GRPS * 4) {
      const bool ok2 = (grp + N_GRPS * 2 < active_splits);
      const bool ok3 = (grp + N_GRPS * 3 < active_splits);
      const float2 ml0 = ml_ptr[grp];
      const float2 ml1 = ml_ptr[grp + N_GRPS];
      const float2 ml2 = ok2 ? ml_ptr[grp + N_GRPS * 2] : make_float2(-1e30f, 0.f);
      const float2 ml3 = ok3 ? ml_ptr[grp + N_GRPS * 3] : make_float2(-1e30f, 0.f);
      const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)grp * D_V);
      const v4i r1 = *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS) * D_V);
      const v4i r2 = ok2 ? *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS * 2) * D_V) : (v4i){0, 0, 0, 0};
      const v4i r3 = ok3 ? *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS * 3) * D_V) : (v4i){0, 0, 0, 0};
      float mg = fmaxf(fmaxf(ml0.x, ml1.x), fmaxf(ml2.x, ml3.x));
      if (p.sinks) mg = fmaxf(mg, sink_log2);
#pragma unroll
      for (int off = LANES_PER_GRP; off < 64; off <<= 1) mg = fmaxf(mg, __shfl_xor(mg, off));
      const float w0 = (ml0.x > -1e20f) ? (fast_exp2f(ml0.x - mg) * ml0.y) : 0.f;
      const float w1 = (ml1.x > -1e20f) ? (fast_exp2f(ml1.x - mg) * ml1.y) : 0.f;
      const float w2 = (ml2.x > -1e20f) ? (fast_exp2f(ml2.x - mg) * ml2.y) : 0.f;
      const float w3 = (ml3.x > -1e20f) ? (fast_exp2f(ml3.x - mg) * ml3.y) : 0.f;
      float den = (w0 + w1) + (w2 + w3);
      float n[8];
      const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
      const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
      const __half2* h2 = reinterpret_cast<const __half2*>(&r2);
      const __half2* h3 = reinterpret_cast<const __half2*>(&r3);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float2 f0 = __half22float2(h0[k]);
        const float2 f1 = __half22float2(h1[k]);
        const float2 f2 = __half22float2(h2[k]);
        const float2 f3 = __half22float2(h3[k]);
        n[k * 2 + 0] = fmaf(f3.x, w3, fmaf(f2.x, w2, fmaf(f1.x, w1, f0.x * w0)));
        n[k * 2 + 1] = fmaf(f3.y, w3, fmaf(f2.y, w2, fmaf(f1.y, w1, f0.y * w0)));
      }
#pragma unroll
      for (int off = LANES_PER_GRP; off < 64; off <<= 1) {
        den += __shfl_xor(den, off);
#pragma unroll
        for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], off);
      }
      if (lane < LANES_PER_GRP) {
        const float tot_den = den + (p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f);
        const float inv = (tot_den > 0.f) ? fast_rcpf(tot_den) : 0.f;
        uint16_t out8[8];
#pragma unroll
        for (int k = 0; k < 8; k++) out8[k] = f2bf(n[k] * inv);
        *reinterpret_cast<v4i*>(p.out + ((size_t)(qo_start + m) * p.nq + qh) * D_V + dv_blk * DV_CHUNK + l_in * 8) =
            *reinterpret_cast<const v4i*>(out8);
      }
      return;
    }
  }

  float m_loc = -1e30f, l_loc = 0.f;
  float n[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int sp = grp;
  for (; sp + N_GRPS < active_splits; sp += N_GRPS * 2) {
    const float2 ml0 = ml_ptr[sp];
    const float2 ml1 = ml_ptr[sp + N_GRPS];
    const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
    const v4i r1 = *reinterpret_cast<const v4i*>(o_base + (size_t)(sp + N_GRPS) * D_V);
    const float nm = fmaxf(m_loc, fmaxf(ml0.x, ml1.x));
    const float resc = (m_loc > -1e20f) ? fast_exp2f(m_loc - nm) : 0.f;
    const float w0 = (ml0.x > -1e20f) ? (fast_exp2f(ml0.x - nm) * ml0.y) : 0.f;
    const float w1 = (ml1.x > -1e20f) ? (fast_exp2f(ml1.x - nm) * ml1.y) : 0.f;
    l_loc = l_loc * resc + (w0 + w1);
    m_loc = nm;
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f0 = __half22float2(h0[k]);
      const float2 f1 = __half22float2(h1[k]);
      n[k * 2 + 0] = fmaf(f1.x, w1, fmaf(f0.x, w0, n[k * 2 + 0] * resc));
      n[k * 2 + 1] = fmaf(f1.y, w1, fmaf(f0.y, w0, n[k * 2 + 1] * resc));
    }
  }
  if (sp < active_splits) {
    const float2 ml0 = ml_ptr[sp];
    if (ml0.x > -1e20f) {
      const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
      const float nm = fmaxf(m_loc, ml0.x);
      const float resc = (m_loc > -1e20f) ? fast_exp2f(m_loc - nm) : 0.f;
      const float w0 = fast_exp2f(ml0.x - nm) * ml0.y;
      l_loc = l_loc * resc + w0;
      m_loc = nm;
      const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float2 f0 = __half22float2(h0[k]);
        n[k * 2 + 0] = fmaf(f0.x, w0, n[k * 2 + 0] * resc);
        n[k * 2 + 1] = fmaf(f0.y, w0, n[k * 2 + 1] * resc);
      }
    }
  }
  float wm = m_loc;
#pragma unroll
  for (int off = LANES_PER_GRP; off < 64; off <<= 1) wm = fmaxf(wm, __shfl_xor(wm, off));
  const float rw = (m_loc > -1e20f && wm > -1e20f) ? fast_exp2f(m_loc - wm) : 0.f;
  float wl = l_loc * rw;
#pragma unroll
  for (int k = 0; k < 8; k++) n[k] *= rw;
#pragma unroll
  for (int off = LANES_PER_GRP; off < 64; off <<= 1) {
    wl += __shfl_xor(wl, off);
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], off);
  }

  if constexpr (NW == 1) {
    if (lane < LANES_PER_GRP) {
      const float mg = p.sinks ? fmaxf(wm, sink_log2) : wm;
      const float ww = (wm > -1e20f) ? fast_exp2f(wm - mg) : 0.f;
      const float tot_den = wl * ww + (p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f);
      const float scale = (tot_den > 0.f) ? (ww * fast_rcpf(tot_den)) : 0.f;
      uint16_t out8[8];
#pragma unroll
      for (int k = 0; k < 8; k++) out8[k] = f2bf(n[k] * scale);
      *reinterpret_cast<v4i*>(p.out + ((size_t)(qo_start + m) * p.nq + qh) * D_V + dv_blk * DV_CHUNK + l_in * 8) =
          *reinterpret_cast<const v4i*>(out8);
    }
  } else {
    __shared__ float2 s_wml[NW];
    __shared__ float s_num[NW][DV_CHUNK];
    if (lane < LANES_PER_GRP) {
      *reinterpret_cast<v4f*>(&s_num[wave][l_in * 8 + 0]) = (v4f){n[0], n[1], n[2], n[3]};
      *reinterpret_cast<v4f*>(&s_num[wave][l_in * 8 + 4]) = (v4f){n[4], n[5], n[6], n[7]};
      if (lane == 0) s_wml[wave] = make_float2(wm, wl);
    }
    __syncthreads();
    if (tid < LANES_PER_GRP) {
      float mg = p.sinks ? sink_log2 : -1e30f;
#pragma unroll
      for (int w = 0; w < NW; w++) mg = fmaxf(mg, s_wml[w].x);
      float tot_den = p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f;
      float ww[NW];
#pragma unroll
      for (int w = 0; w < NW; w++) {
        ww[w] = (s_wml[w].x > -1e20f) ? fast_exp2f(s_wml[w].x - mg) : 0.f;
        tot_den += s_wml[w].y * ww[w];
      }
      const float inv = (tot_den > 0.f) ? fast_rcpf(tot_den) : 0.f;
      uint16_t out8[8];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float tn = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) tn = fmaf(s_num[w][tid * 8 + k], ww[w], tn);
        out8[k] = f2bf(tn * inv);
      }
      *reinterpret_cast<v4i*>(p.out + ((size_t)(qo_start + m) * p.nq + qh) * D_V + dv_blk * DV_CHUNK + tid * 8) =
          *reinterpret_cast<const v4i*>(out8);
    }
  }
}

// =========================================================================
// W2 Optimizations:
//   1. `mimo_verify_attn_gqa_q8_32x32_bs1_stage1`:
//      Dedicated BS=1 32x32x8 Stage 1 (zero compute_wg_schedule/s_cum_w I-cache & LDS overhead,
//      skips dead `acc *= alpha` on iter 0 -> -0.9 us/L cold HBM on 9L Full-8K!).
//   2. `mimo_verify_attn_flat_q8_bs1_stage2`:
//      Dedicated BS=1 0-LDS 1-wave Stage 2 with 64-lane coalesced `part_ml` load, 1-exp2/split
//      normalized weights via `__shfl`, and zero-waitcnt DPP `row_ror:4`/`row_ror:8` reductions!
//   3. `mimo_verify_attn_dflash_2w_tpar32_stage1` & `mimo_verify_attn_dflash_4w_tpar64_2buf_stage1`:
//      - `bs=1`: 2-wave T_PAR=32 (264 WGs, 102 VGPRs, 4 WGs/CU) + coalesced-ML Stage 2
//      - `bs=2..4`: 4-wave T_PAR=64 with double-buffered `s_v` (overlaps V LDS writes with barrier & MFMA)
//        + `DV_CHUNK=64` coalesced-ML Stage 2 (1 wave of WGs on 304 CUs!)
//   4. `mimo_verify_attn_flat_pipe_1xhbm_stage1`:
//      Work-balanced 1D flat 1x-HBM pipelined NT-KV XOR-swizzled LDS Stage 1:
//      - Full (`192x128`, 8 waves, 32 tok/step, 124 VGPRs, 20 KB LDS): used for `bs=4..64` (crushes 32x32 at bs=4
//        by -10 us/L and flat_lds at bs=8..32 by -11..-37 us/L, plus mixed batches!)
//      - DFlash (`128x128`, 4 waves, 16 tok/step, 98 VGPRs, 8 KB LDS): used for `bs=8..64` (-3..-6 us/L!)
// =========================================================================

template <int D_QK_T, int H_PER_TILE, int Q_STRIDE, bool CAUSAL, bool FAST_I32, int KV_FP8 = 0, bool FUSED_S2 = false>
__global__ void __launch_bounds__(256, 2) mimo_verify_attn_gqa_q8_32x32_bs1_stage1(Params p) {
  constexpr int NWAVES = 4;
  constexpr int T_PAR = 128;
  constexpr int T_PAR_SHIFT = 7;
  constexpr int J_K = D_QK_T / 16;
  const int lin = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 5;
  const int col = lane & 31;
  const int n_qg = p.nq / H_PER_TILE;

  int qo_start, q_len, kv_start, prefix_len;
  if constexpr (FAST_I32) {
    const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr));
    qo_start = qo2.x;
    q_len = qo2.y - qo2.x;
    if (q_len <= 0) return;
    const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr));
    kv_start = kv2.x;
    prefix_len = kv2.y - kv2.x;
  } else {
    const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
    const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
    qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, 0, qo_i64) : 0;
    q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, 1, qo_i64) : p.max_q_len) - qo_start;
    if (q_len <= 0) return;
    kv_start = (int)load_idx(p.kv_indptr, 0, kvi_i64);
    prefix_len = (int)load_idx(p.kv_indptr, 1, kvi_i64) - kv_start;
  }
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int sw = p.sliding_window;
  const int kv_lo = (sw > 0) ? max(0, eff_prefix - sw) : 0;
  const int n_pars_total = (max(0, total_kv - kv_lo) + T_PAR - 1) >> T_PAR_SHIFT;
  const int active_splits = min(p.num_splits, n_pars_total);
  if (active_splits <= 0 || lin >= active_splits * n_qg) return;
  // Preserve XCD L2 sharing: for active_splits % 8 == 0 (e.g. 64 at 8K, 128 at 16K),
  // all 4 qg of the same KV split map to the SAME XCD -> 4x KV L2 hit rate!
  const int qg = lin / active_splits;
  const int wg_id = lin - qg * active_splits;
  uint32_t my_ep = 0u;
  if constexpr (FUSED_S2) {
    if (tid == 0 && active_splits > 1) {
      my_ep = ld_epoch_sc1(p.done_cnt + qg * DONE_GRP_STRIDE) + 1u;
    }
  }
  const int head_base = qg * H_PER_TILE;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int h_loc_c = col / Q_STRIDE;
  const int q_m_c = col - h_loc_c * Q_STRIDE;
  const bool col_active = (h_loc_c < H_PER_TILE) && (q_m_c < q_len);
  const int q_pos_c = eff_prefix + q_m_c;

  __shared__ union {
    struct {
      uint64_t p[NWAVES][4][32][2];   //  8192 B
      uint16_t v[NWAVES][2][32][34];  // 17408 B
      float wmax[NWAVES][32];         //   512 B
      float wsum[NWAVES][32];         //   512 B
    } lp;
    struct {
      __half o[32][D_V];              //  8192 B
      float2 ml[32];                  //   256 B
    } epi;
  } sm;

  const float sm_scale_log2 = p.sm_scale * get_k_scale<KV_FP8>(p, kvh) * LOG2E;
  const uint16_t* k_base = p.k_cache + (size_t)kvh * D_QK_T;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * D_V + (size_t)(wave * 32);
  const uint8_t* k_base8 = reinterpret_cast<const uint8_t*>(p.k_cache) + (size_t)kvh * D_QK_T;
  const uint8_t* v_base8 = reinterpret_cast<const uint8_t*>(p.v_cache) + (size_t)kvh * D_V + (size_t)(wave * 32);
  const int32_t* kvi32 = reinterpret_cast<const int32_t*>(p.kv_indices) + kv_start;
  const int32_t* loc32 = reinterpret_cast<const int32_t*>(p.cache_loc) + qo_start;
  const int kvi_is64 = p.kv_idx_i64 & 1;
  const int last_kv = total_kv - 1;
  const int vt = lane >> 2;
  const int vc = lane & 3;

  auto get_sl = [&](int kv_idx) -> int32_t {
    const int idx = (kv_idx < total_kv) ? kv_idx : last_kv;
    if constexpr (FAST_I32) {
      return (p.append_extend_kv && idx >= prefix_len) ? loc32[idx - prefix_len] : kvi32[idx];
    } else {
      return (int32_t)((p.append_extend_kv && idx >= prefix_len)
                           ? load_idx(p.cache_loc, qo_start + (idx - prefix_len), p.loc_i64)
                           : load_idx(p.kv_indices, kv_start + idx, kvi_is64));
    }
  };

  const int q_p = n_pars_total / active_splits;
  const int r_p = n_pars_total - q_p * active_splits;
  const int par_beg = wg_id * q_p + min(wg_id, r_p);
  const int par_end = par_beg + q_p + (wg_id < r_p ? 1 : 0);

  int32_t sl_lo = get_sl(kv_lo + par_beg * T_PAR + lane);
  int32_t sl_hi = get_sl(kv_lo + par_beg * T_PAR + 64 + lane);

  const uint16_t* qp_base =
      p.q + ((size_t)(qo_start + (col_active ? q_m_c : 0)) * p.nq + (head_base + (col_active ? h_loc_c : 0))) * D_QK_T +
      kg * 8;
  v4i q_v[J_K];
  if (col_active) {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp_base + j * 16);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  float m_run = -1e30f;
  float l_run = 0.f;
  v16f acc = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  for (int par = par_beg; par < par_end; par++) {
    const int par_start = kv_lo + par * T_PAR;
    if (par > par_beg) {
      __syncthreads();
      sl_lo = get_sl(par_start + lane);
      sl_hi = get_sl(par_start + 64 + lane);
    }

    const int k_src = (wave & 1) * 32 + col;
    const int32_t k_sl = (wave < 2) ? __shfl(sl_lo, k_src, 64) : __shfl(sl_hi, k_src, 64);
    v4i kv[KV_FP8 == 0 ? J_K : 1];
    uint64_t kv8[KV_FP8 > 0 ? J_K : 1];
    if constexpr (KV_FP8 == 0) {
      const uint16_t* kp = k_base + (int64_t)k_sl * p.k_stride0 + kg * 8;
#pragma unroll
      for (int j = 0; j < J_K; j++) kv[j] = *reinterpret_cast<const v4i*>(kp + j * 16);
    } else {
      const uint8_t* kp8 = k_base8 + (int64_t)k_sl * p.k_stride0 + kg * 8;
#pragma unroll
      for (int j = 0; j < J_K; j++) kv8[j] = *reinterpret_cast<const uint64_t*>(kp8 + j * 16);
    }

    v4i vl0, vl1, vl2, vl3, vl4, vl5, vl6, vl7;
    uint64_t vl8_0, vl8_1, vl8_2, vl8_3, vl8_4, vl8_5, vl8_6, vl8_7;
    if constexpr (KV_FP8 == 0) {
      vl0 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_lo, 0 + vt, 64) * p.v_stride0)[vc];
      vl1 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_lo, 16 + vt, 64) * p.v_stride0)[vc];
      vl2 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_lo, 32 + vt, 64) * p.v_stride0)[vc];
      vl3 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_lo, 48 + vt, 64) * p.v_stride0)[vc];
    } else {
      vl8_0 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_lo, 0 + vt, 64) * p.v_stride0)[vc];
      vl8_1 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_lo, 16 + vt, 64) * p.v_stride0)[vc];
      vl8_2 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_lo, 32 + vt, 64) * p.v_stride0)[vc];
      vl8_3 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_lo, 48 + vt, 64) * p.v_stride0)[vc];
    }

    v16f acc_s = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < J_K; j++) {
      if constexpr (KV_FP8 == 0) {
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s01(kv[j]), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s23(kv[j]), s23(q_v[j]), acc_s, 0, 0, 0);
      } else {
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(fp8x4_to_bf16x4<KV_FP8>((uint32_t)kv8[j]), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(fp8x4_to_bf16x4<KV_FP8>((uint32_t)(kv8[j] >> 32)), s23(q_v[j]), acc_s, 0, 0, 0);
      }
    }

    if constexpr (KV_FP8 == 0) {
      vl4 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_hi, 0 + vt, 64) * p.v_stride0)[vc];
      vl5 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_hi, 16 + vt, 64) * p.v_stride0)[vc];
      vl6 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_hi, 32 + vt, 64) * p.v_stride0)[vc];
      vl7 = reinterpret_cast<const v4i*>(v_base + (int64_t)__shfl(sl_hi, 48 + vt, 64) * p.v_stride0)[vc];
    } else {
      vl8_4 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_hi, 0 + vt, 64) * p.v_stride0)[vc];
      vl8_5 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_hi, 16 + vt, 64) * p.v_stride0)[vc];
      vl8_6 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_hi, 32 + vt, 64) * p.v_stride0)[vc];
      vl8_7 = reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)__shfl(sl_hi, 48 + vt, 64) * p.v_stride0)[vc];
    }

    const int base_pos = par_start + wave * 32 + kg * 4;
    const bool all_prefix = !CAUSAL || ((par_start + 127 < eff_prefix) && (sw <= 0));
    float w_max = -1e30f;
#pragma unroll
    for (int blk4 = 0; blk4 < 4; blk4++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int kv_pos = base_pos + blk4 * 8 + r;
        bool ok = col_active && (kv_pos < total_kv);
        if constexpr (CAUSAL) {
          if (!all_prefix) {
            ok = ok && (kv_pos <= q_pos_c);
            if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw);
          }
        } else {
          if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw) && (kv_pos <= q_pos_c + sw);
        }
        const float sc = ok ? (acc_s[blk4 * 4 + r] * sm_scale_log2) : -1e30f;
        acc_s[blk4 * 4 + r] = sc;
        w_max = fmaxf(w_max, sc);
      }
    }
    w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
    if (kg == 0) sm.lp.wmax[wave][col] = w_max;
    __syncthreads();

    const float tile_m = fmaxf(fmaxf(sm.lp.wmax[0][col], sm.lp.wmax[1][col]),
                               fmaxf(sm.lp.wmax[2][col], sm.lp.wmax[3][col]));
    const float new_m = fmaxf(m_run, tile_m);
    const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
    float w_sum = 0.f;
#pragma unroll
    for (int blk4 = 0; blk4 < 4; blk4++) {
      uint16_t p4[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float sc = acc_s[blk4 * 4 + r];
        const float pf = (sc > -1e20f && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
        w_sum += pf;
        p4[r] = f2bf(pf);
      }
      sm.lp.p[wave][blk4][col][kg] = *reinterpret_cast<const uint64_t*>(p4);
    }
    w_sum += __shfl_xor(w_sum, 32, 64);
    if (kg == 0) sm.lp.wsum[wave][col] = w_sum;
    if constexpr (KV_FP8 == 0) {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][vt][vc * 8]) = vl0;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][16 + vt][vc * 8]) = vl1;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][vt][vc * 8]) = vl2;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][16 + vt][vc * 8]) = vl3;
    } else {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_0);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][16 + vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_1);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_2);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][16 + vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_3);
    }
    if (par > par_beg) acc *= alpha;
    __syncthreads();

    const float tile_l = sm.lp.wsum[0][col] + sm.lp.wsum[1][col] + sm.lp.wsum[2][col] + sm.lp.wsum[3][col];
    l_run = l_run * alpha + tile_l;
    m_run = new_m;

    auto pv_direct = [&](int b, int buf) {
#pragma unroll
      for (int blk4 = 0; blk4 < 4; blk4++) {
        const int r0 = blk4 * 8 + kg * 4;
        const v4s v_vec = {(short)sm.lp.v[wave][buf][r0 + 0][col], (short)sm.lp.v[wave][buf][r0 + 1][col],
                           (short)sm.lp.v[wave][buf][r0 + 2][col], (short)sm.lp.v[wave][buf][r0 + 3][col]};
        const v4s p_vec = __builtin_bit_cast(v4s, sm.lp.p[b][blk4][col][kg]);
        acc = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(v_vec, p_vec, acc, 0, 0, 0);
      }
    };
    pv_direct(0, 0);
    if constexpr (KV_FP8 == 0) {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][vt][vc * 8]) = vl4;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][16 + vt][vc * 8]) = vl5;
    } else {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_4);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][0][16 + vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_5);
    }
    pv_direct(1, 1);
    if constexpr (KV_FP8 == 0) {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][vt][vc * 8]) = vl6;
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][16 + vt][vc * 8]) = vl7;
    } else {
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_6);
      *reinterpret_cast<v4i*>(&sm.lp.v[wave][1][16 + vt][vc * 8]) = fp8x8_to_v4i<KV_FP8>(vl8_7);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    pv_direct(2, 0);
    pv_direct(3, 1);
  }

  if constexpr (FUSED_S2) {
    const float inv_l = (l_run > 0.f) ? (get_v_scale<KV_FP8>(p, kvh) * fast_rcpf(l_run)) : 0.f;
    // Wave-local coalesced LDS staging through dead sm.lp.v[wave][0] (32x34 uint16 = 2176 B) ->
    // eliminates 2 workgroup barriers vs shared sm.epi.o!
    __half (*sv_o)[34] = reinterpret_cast<__half (*)[34]>(&sm.lp.v[wave][0][0][0]);
    if (active_splits == 1) {
      // Ultra-fast single-split path (ctx <= 128): skip part_o/part_ml/flags/buffer_inv completely!
      if (wave == 0 && kg == 0) sm.lp.wmax[0][col] = m_run;
      if (wave == 0 && kg == 0) sm.lp.wsum[0][col] = l_run;
      __syncthreads();
#pragma unroll
      for (int blk4 = 0; blk4 < 4; blk4++) {
        __half hh[4];
#pragma unroll
        for (int r = 0; r < 4; r++) hh[r] = __float2half(acc[blk4 * 4 + r] * inv_l);
        *reinterpret_cast<uint64_t*>(&sv_o[col][blk4 * 8 + kg * 4]) = *reinterpret_cast<const uint64_t*>(hh);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      const auto store_direct = [&](int rr) {
        const int hh = rr / Q_STRIDE, qm = rr - hh * Q_STRIDE;
        if (hh < H_PER_TILE && qm < q_len) {
          const int qh = head_base + hh;
          float scale = 1.f;
          if (p.sinks) {
            const float m_v = sm.lp.wmax[0][rr], l_v = sm.lp.wsum[0][rr];
            const float sink_log2 = load_sink(p.sinks, qh, p.sink_bf16) * LOG2E;
            const float mg = fmaxf(m_v, sink_log2);
            const float w = (m_v > -1e20f) ? (fast_exp2f(m_v - mg) * l_v) : 0.f;
            const float den = w + fast_exp2f(sink_log2 - mg);
            scale = (den > 0.f) ? (w * fast_rcpf(den)) : 0.f;
          }
          const v4i v = *reinterpret_cast<const v4i*>(&sv_o[rr][vc * 8]);
          const __half2* h2 = reinterpret_cast<const __half2*>(&v);
          uint16_t out8[8];
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const float2 f = __half22float2(h2[k]);
            out8[k * 2 + 0] = f2bf(f.x * scale);
            out8[k * 2 + 1] = f2bf(f.y * scale);
          }
          *reinterpret_cast<v4i*>(p.out + ((size_t)(qo_start + qm) * p.nq + qh) * D_V + wave * 32 + vc * 8) =
              *reinterpret_cast<const v4i*>(out8);
        }
      };
      store_direct(vt);
      store_direct(vt + 16);
      return;
    }
    const auto r_po = make_rsrc(p.part_o);
    const auto r_ml = make_rsrc(p.part_ml);
    if (wave == 0 && kg == 0 && col_active) {
      const size_t off = ((size_t)q_m_c * p.nq + (head_base + h_loc_c)) * p.num_splits + wg_id;
      const float2 ml_v = make_float2(m_run, l_run);
      st_b64_sc1(__builtin_bit_cast(uint64_t, ml_v), r_ml, (int)(off * 8));
    }
#pragma unroll
    for (int blk4 = 0; blk4 < 4; blk4++) {
      __half hh[4];
#pragma unroll
      for (int r = 0; r < 4; r++) hh[r] = __float2half(acc[blk4 * 4 + r] * inv_l);
      *reinterpret_cast<uint64_t*>(&sv_o[col][blk4 * 8 + kg * 4]) = *reinterpret_cast<const uint64_t*>(hh);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    {
      const int r0 = vt, r1 = vt + 16;
      const int h0 = r0 / Q_STRIDE, qm0 = r0 - h0 * Q_STRIDE;
      if (h0 < H_PER_TILE && qm0 < q_len) {
        const size_t off0 = ((size_t)qm0 * p.nq + (head_base + h0)) * p.num_splits + wg_id;
        st_b128_sc1(*reinterpret_cast<const v4i*>(&sv_o[r0][vc * 8]), r_po, (int)((off0 * D_V + wave * 32 + vc * 8) * 2));
      }
      const int h1 = r1 / Q_STRIDE, qm1 = r1 - h1 * Q_STRIDE;
      if (h1 < H_PER_TILE && qm1 < q_len) {
        const size_t off1 = ((size_t)qm1 * p.nq + (head_base + h1)) * p.num_splits + wg_id;
        st_b128_sc1(*reinterpret_cast<const v4i*>(&sv_o[r1][vc * 8]), r_po, (int)((off1 * D_V + wave * 32 + vc * 8) * 2));
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (tid == 0) *reinterpret_cast<uint32_t*>(&sm.lp.wmax[0][0]) = my_ep;
    __syncthreads();
    const uint32_t ep = *reinterpret_cast<const uint32_t*>(&sm.lp.wmax[0][0]);
    uint32_t* grp_ptr = p.done_cnt + qg * DONE_GRP_STRIDE;
    int n_red = 1;
    const int max_red = H_PER_TILE * q_len;
    const int rid = za_publish_and_wait(grp_ptr, ep, wg_id, active_splits, max_red, tid, wave, lane, n_red);
    if (rid >= 0) {
      reduce_slice_inplace_1launch<NWAVES, H_PER_TILE>(
          p, qo_start, q_len, head_base, 0, active_splits, rid, n_red, wave, lane);
    }
  } else {
    __syncthreads();
    const float inv_l = (l_run > 0.f) ? (get_v_scale<KV_FP8>(p, kvh) * fast_rcpf(l_run)) : 0.f;
    if (wave == 0 && kg == 0) sm.epi.ml[col] = make_float2(m_run, l_run);
#pragma unroll
    for (int blk4 = 0; blk4 < 4; blk4++) {
      __half hh[4];
#pragma unroll
      for (int r = 0; r < 4; r++) hh[r] = __float2half(acc[blk4 * 4 + r] * inv_l);
      *reinterpret_cast<uint64_t*>(&sm.epi.o[col][wave * 32 + blk4 * 8 + kg * 4]) = *reinterpret_cast<const uint64_t*>(hh);
    }
    __syncthreads();
    __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
    const int r0 = tid >> 4;
    const int c16 = tid & 15;
    const int r1 = r0 + 16;
    const int h0 = r0 / Q_STRIDE, qm0 = r0 - h0 * Q_STRIDE;
    if (h0 < H_PER_TILE && qm0 < q_len) {
      const int qh0 = head_base + h0;
      const size_t off0 = ((size_t)qm0 * p.nq + qh0) * p.num_splits + wg_id;
      if (c16 == 0) *reinterpret_cast<float2*>(p.part_ml + off0 * 2) = sm.epi.ml[r0];
      *reinterpret_cast<v4i*>(part_o_h + off0 * D_V + c16 * 8) = *reinterpret_cast<const v4i*>(&sm.epi.o[r0][c16 * 8]);
    }
    const int h1 = r1 / Q_STRIDE, qm1 = r1 - h1 * Q_STRIDE;
    if (h1 < H_PER_TILE && qm1 < q_len) {
      const int qh1 = head_base + h1;
      const size_t off1 = ((size_t)qm1 * p.nq + qh1) * p.num_splits + wg_id;
      if (c16 == 0) *reinterpret_cast<float2*>(p.part_ml + off1 * 2) = sm.epi.ml[r1];
      *reinterpret_cast<v4i*>(part_o_h + off1 * D_V + c16 * 8) = *reinterpret_cast<const v4i*>(&sm.epi.o[r1][c16 * 8]);
    }
  }
}

// Dedicated 0-LDS 1-wave Coalesced-ML DPP Stage 2 for BS=1 or Uniform-S (bs<=4 DFlash):
// - 64-lane coalesced `part_ml` load + 1 exp2/split + `__shfl` weight broadcast (eliminates 4-8x dup `ml` loads!)
// - Zero-waitcnt DPP `row_ror:4`/`row_ror:8` intra-row reduction (cuts `ds_bpermute` count in half!)
// - Zero LDS, <= 48 VGPRs, 0 spills!
template <int BLK_SHIFT, int DV_CHUNK, bool UNIFORM_S, bool FAST_I32>
__global__ void __launch_bounds__(64, 8) mimo_verify_attn_flat_q8_coalesced_s2(Params p) {
  constexpr int LANES_PER_GRP = DV_CHUNK / 8;  // 4 (32) or 8 (64)
  constexpr int N_GRPS = 64 / LANES_PER_GRP;   // 16 (32) or 8 (64)
  constexpr int N_DV = D_V / DV_CHUNK;
  const int seq = blockIdx.x;
  const int qh = blockIdx.y;
  const int m = (N_DV == 1) ? blockIdx.z : (blockIdx.z / N_DV);
  const int dv_blk = (N_DV == 1) ? 0 : (blockIdx.z % N_DV);
  const int lane = threadIdx.x;
  const int grp = lane / LANES_PER_GRP;
  const int l_in = lane & (LANES_PER_GRP - 1);

  int qo_start, q_len, prefix_len;
  if constexpr (FAST_I32) {
    const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
    qo_start = qo2.x;
    q_len = qo2.y - qo2.x;
    if (m >= q_len) return;
    const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr) + seq);
    prefix_len = kv2.y - kv2.x;
  } else {
    const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
    const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
    qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
    q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len)) - qo_start;
    if (m >= q_len) return;
    prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - (int)load_idx(p.kv_indptr, seq, kvi_i64);
  }
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int kv_lo = (p.sliding_window > 0) ? max(0, eff_prefix - p.sliding_window) : 0;
  const int S = UNIFORM_S ? (p.num_splits / p.bs) : p.num_splits;
  const int active_splits = min(S, (max(0, total_kv - kv_lo) + (1 << BLK_SHIFT) - 1) >> BLK_SHIFT);
  if (active_splits <= 0) return;

  const size_t base_row = ((size_t)m * p.nq + qh) * p.num_splits + (UNIFORM_S ? ((size_t)seq * S) : 0);
  const float2* ml_ptr = reinterpret_cast<const float2*>(p.part_ml + base_row * 2);
  const __half* o_base = reinterpret_cast<const __half*>(p.part_o) + base_row * D_V + dv_blk * DV_CHUNK + l_in * 8;
  const float sink_log2 = p.sinks ? (load_sink(p.sinks, qh, p.sink_bf16) * LOG2E) : -1e30f;

  if (active_splits <= N_GRPS * 2) {
    const float2 my_ml = (lane < active_splits) ? ml_ptr[lane] : make_float2(-1e30f, 0.f);
    const bool ok0 = (grp < active_splits);
    const bool ok1 = (grp + N_GRPS < active_splits);
    const v4i r0 = ok0 ? *reinterpret_cast<const v4i*>(o_base + (size_t)grp * D_V) : (v4i){0, 0, 0, 0};
    const v4i r1 = ok1 ? *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS) * D_V) : (v4i){0, 0, 0, 0};
    float mg = p.sinks ? fmaxf(my_ml.x, sink_log2) : my_ml.x;
    mg = max16(mg);
    mg = fmaxf(mg, __shfl_xor(mg, 16));
    mg = fmaxf(mg, __shfl_xor(mg, 32));
    const float my_w = (my_ml.x > -1e20f) ? (fast_exp2f(my_ml.x - mg) * my_ml.y) : 0.f;
    float tot_den = sum16(my_w);
    tot_den += __shfl_xor(tot_den, 16);
    tot_den += __shfl_xor(tot_den, 32);
    if (p.sinks) tot_den += fast_exp2f(sink_log2 - mg);
    const float inv_den = (tot_den > 0.f) ? fast_rcpf(tot_den) : 0.f;
    const float my_nw = my_w * inv_den;
    const float w0 = __shfl(my_nw, grp);
    const float w1 = __shfl(my_nw, grp + N_GRPS);
    float n[8];
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f0 = __half22float2(h0[k]), f1 = __half22float2(h1[k]);
      n[k * 2 + 0] = fmaf(f1.x, w1, f0.x * w0);
      n[k * 2 + 1] = fmaf(f1.y, w1, f0.y * w0);
    }
    if constexpr (LANES_PER_GRP == 4) {
#pragma unroll
      for (int k = 0; k < 8; k++) n[k] = sum_g4_row(n[k]);
    } else if constexpr (LANES_PER_GRP == 8) {
#pragma unroll
      for (int k = 0; k < 8; k++) n[k] += dpp_mov<0x128>(n[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 16);
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 32);
    if (lane < LANES_PER_GRP) {
      uint16_t out8[8];
#pragma unroll
      for (int k = 0; k < 8; k++) out8[k] = f2bf(n[k]);
      *reinterpret_cast<v4i*>(p.out + ((size_t)(qo_start + m) * p.nq + qh) * D_V + dv_blk * DV_CHUNK + l_in * 8) =
          *reinterpret_cast<const v4i*>(out8);
    }
    return;
  }
  if (active_splits <= N_GRPS * 4) {
    const float2 my_ml = (lane < active_splits) ? ml_ptr[lane] : make_float2(-1e30f, 0.f);
    const bool ok2 = (grp + N_GRPS * 2 < active_splits);
    const bool ok3 = (grp + N_GRPS * 3 < active_splits);
    const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)grp * D_V);
    const v4i r1 = *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS) * D_V);
    const v4i r2 = ok2 ? *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS * 2) * D_V) : (v4i){0, 0, 0, 0};
    const v4i r3 = ok3 ? *reinterpret_cast<const v4i*>(o_base + (size_t)(grp + N_GRPS * 3) * D_V) : (v4i){0, 0, 0, 0};
    float mg = p.sinks ? fmaxf(my_ml.x, sink_log2) : my_ml.x;
    mg = max16(mg);
    mg = fmaxf(mg, __shfl_xor(mg, 16));
    mg = fmaxf(mg, __shfl_xor(mg, 32));
    const float my_w = (my_ml.x > -1e20f) ? (fast_exp2f(my_ml.x - mg) * my_ml.y) : 0.f;
    float tot_den = sum16(my_w);
    tot_den += __shfl_xor(tot_den, 16);
    tot_den += __shfl_xor(tot_den, 32);
    if (p.sinks) tot_den += fast_exp2f(sink_log2 - mg);
    const float inv_den = (tot_den > 0.f) ? fast_rcpf(tot_den) : 0.f;
    const float my_nw = my_w * inv_den;
    const float w0 = __shfl(my_nw, grp);
    const float w1 = __shfl(my_nw, grp + N_GRPS);
    const float w2 = __shfl(my_nw, grp + N_GRPS * 2);
    const float w3 = __shfl(my_nw, grp + N_GRPS * 3);
    float n[8];
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&r2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&r3);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f0 = __half22float2(h0[k]), f1 = __half22float2(h1[k]);
      const float2 f2 = __half22float2(h2[k]), f3 = __half22float2(h3[k]);
      n[k * 2 + 0] = fmaf(f3.x, w3, fmaf(f2.x, w2, fmaf(f1.x, w1, f0.x * w0)));
      n[k * 2 + 1] = fmaf(f3.y, w3, fmaf(f2.y, w2, fmaf(f1.y, w1, f0.y * w0)));
    }
    if constexpr (LANES_PER_GRP == 4) {
#pragma unroll
      for (int k = 0; k < 8; k++) n[k] = sum_g4_row(n[k]);
    } else if constexpr (LANES_PER_GRP == 8) {
#pragma unroll
      for (int k = 0; k < 8; k++) n[k] += dpp_mov<0x128>(n[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 16);
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 32);
    if (lane < LANES_PER_GRP) {
      uint16_t out8[8];
#pragma unroll
      for (int k = 0; k < 8; k++) out8[k] = f2bf(n[k]);
      *reinterpret_cast<v4i*>(p.out + ((size_t)(qo_start + m) * p.nq + qh) * D_V + dv_blk * DV_CHUNK + l_in * 8) =
          *reinterpret_cast<const v4i*>(out8);
    }
    return;
  }

  float m_loc = -1e30f, l_loc = 0.f;
  float n[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int sp = grp;
  for (; sp + N_GRPS < active_splits; sp += N_GRPS * 2) {
    const float2 ml0 = ml_ptr[sp];
    const float2 ml1 = ml_ptr[sp + N_GRPS];
    const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
    const v4i r1 = *reinterpret_cast<const v4i*>(o_base + (size_t)(sp + N_GRPS) * D_V);
    const float nm = fmaxf(m_loc, fmaxf(ml0.x, ml1.x));
    const float resc = (m_loc > -1e20f) ? fast_exp2f(m_loc - nm) : 0.f;
    const float w0 = (ml0.x > -1e20f) ? (fast_exp2f(ml0.x - nm) * ml0.y) : 0.f;
    const float w1 = (ml1.x > -1e20f) ? (fast_exp2f(ml1.x - nm) * ml1.y) : 0.f;
    l_loc = l_loc * resc + (w0 + w1);
    m_loc = nm;
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f0 = __half22float2(h0[k]), f1 = __half22float2(h1[k]);
      n[k * 2 + 0] = fmaf(f1.x, w1, fmaf(f0.x, w0, n[k * 2 + 0] * resc));
      n[k * 2 + 1] = fmaf(f1.y, w1, fmaf(f0.y, w0, n[k * 2 + 1] * resc));
    }
  }
  if (sp < active_splits) {
    const float2 ml0 = ml_ptr[sp];
    if (ml0.x > -1e20f) {
      const v4i r0 = *reinterpret_cast<const v4i*>(o_base + (size_t)sp * D_V);
      const float nm = fmaxf(m_loc, ml0.x);
      const float resc = (m_loc > -1e20f) ? fast_exp2f(m_loc - nm) : 0.f;
      const float w0 = fast_exp2f(ml0.x - nm) * ml0.y;
      l_loc = l_loc * resc + w0;
      m_loc = nm;
      const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float2 f0 = __half22float2(h0[k]);
        n[k * 2 + 0] = fmaf(f0.x, w0, n[k * 2 + 0] * resc);
        n[k * 2 + 1] = fmaf(f0.y, w0, n[k * 2 + 1] * resc);
      }
    }
  }
  float wm = m_loc;
  if constexpr (LANES_PER_GRP == 4) wm = max_g4_row(wm);
  else if constexpr (LANES_PER_GRP == 8) wm = fmaxf(wm, dpp_mov<0x128>(wm));
  wm = fmaxf(wm, __shfl_xor(wm, 16));
  wm = fmaxf(wm, __shfl_xor(wm, 32));
  const float rw = (m_loc > -1e20f && wm > -1e20f) ? fast_exp2f(m_loc - wm) : 0.f;
  float wl = l_loc * rw;
#pragma unroll
  for (int k = 0; k < 8; k++) n[k] *= rw;
  if constexpr (LANES_PER_GRP == 4) {
    wl = sum_g4_row(wl);
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] = sum_g4_row(n[k]);
  } else if constexpr (LANES_PER_GRP == 8) {
    wl += dpp_mov<0x128>(wl);
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] += dpp_mov<0x128>(n[k]);
  }
  wl += __shfl_xor(wl, 16);
#pragma unroll
  for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 16);
  wl += __shfl_xor(wl, 32);
#pragma unroll
  for (int k = 0; k < 8; k++) n[k] += __shfl_xor(n[k], 32);
  if (lane < LANES_PER_GRP) {
    const float mg = p.sinks ? fmaxf(wm, sink_log2) : wm;
    const float ww = (wm > -1e20f) ? fast_exp2f(wm - mg) : 0.f;
    const float tot_den = wl * ww + (p.sinks ? fast_exp2f(sink_log2 - mg) : 0.f);
    const float scale = (tot_den > 0.f) ? (ww * fast_rcpf(tot_den)) : 0.f;
    uint16_t out8[8];
#pragma unroll
    for (int k = 0; k < 8; k++) out8[k] = f2bf(n[k] * scale);
    *reinterpret_cast<v4i*>(p.out + ((size_t)(qo_start + m) * p.nq + qh) * D_V + dv_blk * DV_CHUNK + l_in * 8) =
        *reinterpret_cast<const v4i*>(out8);
  }
}

// DFlash SWA-1024 2-Wave T_PAR=32 Stage 1 (bs=1: 33 * 8 = 264 WGs, 102 VGPRs, 4 WGs/CU!)
template <bool FAST_I32, bool FUSED_S2 = false>
__global__ void __launch_bounds__(128, 4) mimo_verify_attn_dflash_2w_tpar32_stage1(Params p) {
  constexpr int T_PAR = 32;
  constexpr int T_PAR_SHIFT = 5;
  constexpr int H_PER_TILE = 2;
  constexpr int J_K = 4;
  const int lin = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int S = p.num_splits / p.bs;
  const int n_qg_df = p.nq / H_PER_TILE;
  const int qg = lin / (p.bs * S);
  const int rem = lin - qg * (p.bs * S);
  const int seq = rem / S;
  const int local_sp = rem - seq * S;
  int qo_start, q_len, kv_start, prefix_len;
  if constexpr (FAST_I32) {
    const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
    qo_start = qo2.x;
    q_len = qo2.y - qo2.x;
    if (q_len <= 0) return;
    const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr) + seq);
    kv_start = kv2.x;
    prefix_len = kv2.y - kv2.x;
  } else {
    const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
    const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
    qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
    q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len)) - qo_start;
    if (q_len <= 0) return;
    kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
    prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
  }
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int sw = p.sliding_window;
  const int kv_lo = (sw > 0) ? max(0, eff_prefix - sw) : 0;
  const int n_pars_total = (max(0, total_kv - kv_lo) + T_PAR - 1) >> T_PAR_SHIFT;
  // Two 32-token tiles are cheaper to finish in this block than to
  // publish, rendezvous and re-read partials. No epoch is consumed.
  const int active_splits = FUSED_S2 && n_pars_total == 2 ? 1 : min(S, n_pars_total);
  if (active_splits <= 0 || local_sp >= active_splits) return;
  uint32_t my_ep = 0u;
  if constexpr (FUSED_S2) {
    if (tid == 0 && active_splits > 1) {
      my_ep = ld_epoch_sc1(p.done_cnt + (seq * n_qg_df + qg) * DONE_GRP_STRIDE) + 1u;
    }
  }

  const int head_base = qg * H_PER_TILE;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int h_loc_c = col >> 3;
  const int q_m_c = col & 7;
  const bool col_active = (q_m_c < q_len);
  const int q_pos_c = eff_prefix + q_m_c;

  __shared__ uint64_t s_p[2][16][4];
  __shared__ uint16_t s_v[2][16][66];
  __shared__ float s_wmax[2][16];
  __shared__ float s_wsum[2][16];

  const float sm_scale_log2 = p.sm_scale * LOG2E;
  const uint16_t* k_base = p.k_cache + (size_t)kvh * 128;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * D_V + (size_t)(wave * 64);
  const int32_t* kvi32 = reinterpret_cast<const int32_t*>(p.kv_indices) + kv_start;
  const int32_t* loc32 = reinterpret_cast<const int32_t*>(p.cache_loc) + qo_start;
  const int kvi_is64 = p.kv_idx_i64 & 1;
  const int last_kv = total_kv - 1;
  const int vt = lane >> 3;
  const int vc = lane & 7;

  auto get_sl = [&](int kv_idx) -> int32_t {
    const int idx = (kv_idx < total_kv) ? kv_idx : last_kv;
    if constexpr (FAST_I32) {
      return (p.append_extend_kv && idx >= prefix_len) ? loc32[idx - prefix_len] : kvi32[idx];
    } else {
      return (int32_t)((p.append_extend_kv && idx >= prefix_len)
                           ? load_idx(p.cache_loc, qo_start + (idx - prefix_len), p.loc_i64)
                           : load_idx(p.kv_indices, kv_start + idx, kvi_is64));
    }
  };

  const int q_p = n_pars_total / active_splits;
  const int r_p = n_pars_total - q_p * active_splits;
  const int par_beg = local_sp * q_p + min(local_sp, r_p);
  const int par_end = par_beg + q_p + (local_sp < r_p ? 1 : 0);

  int32_t sl32 = (lane < 32) ? get_sl(kv_lo + par_beg * T_PAR + lane) : 0;

  v4i q_v[J_K];
  if (col_active) {
    const uint16_t* qp = p.q + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * 128;
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 32 + kg * 8);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  float m_run = -1e30f, l_run = 0.f;
  v4f acc[4];
  // Keep the same independently normalized FP16 tile boundaries as
  // stage 1, without a global round trip for a two-tile sequence.
  __half first_o[4][4];
  float first_m = -1e30f, first_l = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) acc[i] = {0.f, 0.f, 0.f, 0.f};

  for (int par = par_beg; par < par_end; par++) {
    const int par_start = kv_lo + par * T_PAR;
    if (par > par_beg) {
      __syncthreads();
      if (lane < 32) sl32 = get_sl(par_start + lane);
    }
    const int32_t k_sl = __shfl(sl32, wave * 16 + col, 64);
    v4i kv[J_K];
    const uint16_t* kp = k_base + (int64_t)k_sl * p.k_stride0;
#pragma unroll
    for (int j = 0; j < J_K; j++) kv[j] = *reinterpret_cast<const v4i*>(kp + j * 32 + kg * 8);

    v4i vl[4];
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const int32_t v_sl = __shfl(sl32, b * 8 + vt, 64);
      vl[b] = reinterpret_cast<const v4i*>(v_base + (int64_t)v_sl * p.v_stride0)[vc];
    }

    v4f acc_s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < J_K; j++) {
      acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(kv[j]), s01(q_v[j]), acc_s, 0, 0, 0);
      acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(kv[j]), s23(q_v[j]), acc_s, 0, 0, 0);
    }

    const int base_pos = par_start + wave * 16 + kg * 4;
    float w_max = -1e30f;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int kv_pos = base_pos + r;
      bool ok = col_active && (kv_pos < total_kv);
      if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw) && (kv_pos <= q_pos_c + sw);
      const float sc = ok ? (acc_s[r] * sm_scale_log2) : -1e30f;
      acc_s[r] = sc;
      w_max = fmaxf(w_max, sc);
    }
    w_max = fmaxf(w_max, __shfl_xor(w_max, 16, 64));
    w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
    if (kg == 0) s_wmax[wave][col] = w_max;
    __syncthreads();

    const float tile_m = fmaxf(s_wmax[0][col], s_wmax[1][col]);
    const float new_m = fmaxf(m_run, tile_m);
    const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
    float w_sum = 0.f;
    uint16_t p4[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const float pf = (acc_s[r] > -1e20f && new_m > -1e20f) ? fast_exp2f(acc_s[r] - new_m) : 0.f;
      w_sum += pf;
      p4[r] = f2bf(pf);
    }
    s_p[wave][col][kg] = *reinterpret_cast<const uint64_t*>(p4);
    w_sum += __shfl_xor(w_sum, 16, 64);
    w_sum += __shfl_xor(w_sum, 32, 64);
    if (kg == 0) s_wsum[wave][col] = w_sum;
    *reinterpret_cast<v4i*>(&s_v[wave][vt][vc * 8]) = vl[0];
    *reinterpret_cast<v4i*>(&s_v[wave][8 + vt][vc * 8]) = vl[1];
    if (par > par_beg) {
#pragma unroll
      for (int i = 0; i < 4; i++) acc[i] *= alpha;
    }
    __syncthreads();

    l_run = l_run * alpha + (s_wsum[0][col] + s_wsum[1][col]);
    m_run = new_m;

    const int r0 = kg * 4;
    {
      const v4s p_vec = __builtin_bit_cast(v4s, s_p[0][col][kg]);
#pragma unroll
      for (int d = 0; d < 4; d++) {
        const v4s vv = {(short)s_v[wave][r0 + 0][d * 16 + col], (short)s_v[wave][r0 + 1][d * 16 + col],
                        (short)s_v[wave][r0 + 2][d * 16 + col], (short)s_v[wave][r0 + 3][d * 16 + col]};
        acc[d] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(vv, p_vec, acc[d], 0, 0, 0);
      }
    }
    *reinterpret_cast<v4i*>(&s_v[wave][vt][vc * 8]) = vl[2];
    *reinterpret_cast<v4i*>(&s_v[wave][8 + vt][vc * 8]) = vl[3];
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    {
      const v4s p_vec = __builtin_bit_cast(v4s, s_p[1][col][kg]);
#pragma unroll
      for (int d = 0; d < 4; d++) {
        const v4s vv = {(short)s_v[wave][r0 + 0][d * 16 + col], (short)s_v[wave][r0 + 1][d * 16 + col],
                        (short)s_v[wave][r0 + 2][d * 16 + col], (short)s_v[wave][r0 + 3][d * 16 + col]};
        acc[d] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(vv, p_vec, acc[d], 0, 0, 0);
      }
    }
    if (FUSED_S2 && n_pars_total == 2 && par == 0) {
      first_m = m_run;
      first_l = l_run;
      const float inv = l_run > 0.f ? fast_rcpf(l_run) : 0.f;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
#pragma unroll
        for (int r = 0; r < 4; ++r) first_o[d][r] = __float2half(acc[d][r] * inv);
        acc[d] = {};
      }
      m_run = -1e30f;
      l_run = 0.f;
    }
  }

  if constexpr (FUSED_S2) {
    if (active_splits == 1) {
      if (col_active) {
        const float inv_l = (l_run > 0.f) ? fast_rcpf(l_run) : 0.f;
        if (n_pars_total == 2) {
          const int head = head_base + h_loc_c;
          const float sink = p.sinks ? load_sink(p.sinks, head, p.sink_bf16) * LOG2E : -1e30f;
          const float mx = fmaxf(fmaxf(first_m, m_run), sink);
          float w0 = fast_exp2f(first_m - mx) * first_l, w1 = fast_exp2f(m_run - mx) * l_run;
          const float den = w0 + w1 + (p.sinks ? fast_exp2f(sink - mx) : 0.f);
          const float inv = den > 0.f ? fast_rcpf(den) : 0.f;
          w0 *= inv;
          w1 *= inv;
          auto* op = p.out + ((size_t)(qo_start + q_m_c) * p.nq + head) * D_V + wave * 64;
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            uint16_t out[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const float second = __half2float(__float2half(acc[d][r] * inv_l));
              out[r] = f2bf(w0 * __half2float(first_o[d][r]) + w1 * second);
            }
            *reinterpret_cast<uint64_t*>(op + d*16 + kg*4) = __builtin_bit_cast(uint64_t, out);
          }
          return;
        }
        float scale = inv_l;
        if (p.sinks) {
          const float sink_log2 = load_sink(p.sinks, head_base + h_loc_c, p.sink_bf16) * LOG2E;
          const float mg = fmaxf(m_run, sink_log2);
          const float w = (m_run > -1e20f) ? (fast_exp2f(m_run - mg) * l_run) : 0.f;
          const float den = w + fast_exp2f(sink_log2 - mg);
          scale = (den > 0.f && l_run > 0.f) ? (w * fast_rcpf(den) * inv_l) : 0.f;
        }
        uint16_t* op = p.out + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * D_V + wave * 64;
#pragma unroll
        for (int d = 0; d < 4; d++) {
          uint16_t bb[4];
#pragma unroll
          for (int r = 0; r < 4; r++) bb[r] = f2bf(acc[d][r] * scale);
          *reinterpret_cast<uint64_t*>(op + d * 16 + kg * 4) = *reinterpret_cast<const uint64_t*>(bb);
        }
      }
      return;
    }
    // Wave-local coalesced b128 SC1 epilogue using dead s_v[wave] (16x66 uint16 = 2112 B) -> 8x fewer L2 transactions!
    const float inv_l = (l_run > 0.f) ? fast_rcpf(l_run) : 0.f;
    const auto r_po = make_rsrc(p.part_o);
    const auto r_ml = make_rsrc(p.part_ml);
    if (wave == 0 && kg == 0 && col_active) {
      const size_t row_off = ((size_t)q_m_c * p.nq + (head_base + h_loc_c)) * p.num_splits + (seq * S + local_sp);
      const float2 ml_v = make_float2(m_run, l_run);
      st_b64_sc1(__builtin_bit_cast(uint64_t, ml_v), r_ml, (int)(row_off * 8));
    }
    __half (*sv_o)[66] = reinterpret_cast<__half (*)[66]>(&s_v[wave][0][0]);
#pragma unroll
    for (int d = 0; d < 4; d++) {
      __half hh[4];
#pragma unroll
      for (int r = 0; r < 4; r++) hh[r] = __float2half(acc[d][r] * inv_l);
      *reinterpret_cast<uint64_t*>(&sv_o[col][d * 16 + kg * 4]) = *reinterpret_cast<const uint64_t*>(hh);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    {
      const int r0i = vt;      // 0..7 -> h_loc=0, q_m=r0i
      const int r1i = vt + 8;  // 8..15 -> h_loc=1, q_m=r0i
      if (r0i < q_len) {
        const size_t off0 = ((size_t)r0i * p.nq + (head_base + 0)) * p.num_splits + (seq * S + local_sp);
        st_b128_sc1(*reinterpret_cast<const v4i*>(&sv_o[r0i][vc * 8]), r_po, (int)((off0 * D_V + wave * 64 + vc * 8) * 2));
        const size_t off1 = ((size_t)r0i * p.nq + (head_base + 1)) * p.num_splits + (seq * S + local_sp);
        st_b128_sc1(*reinterpret_cast<const v4i*>(&sv_o[r1i][vc * 8]), r_po, (int)((off1 * D_V + wave * 64 + vc * 8) * 2));
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (tid == 0) *reinterpret_cast<uint32_t*>(&s_wmax[0][0]) = my_ep;
    __syncthreads();
    const uint32_t ep = *reinterpret_cast<const uint32_t*>(&s_wmax[0][0]);
    uint32_t* grp_ptr = p.done_cnt + (seq * n_qg_df + qg) * DONE_GRP_STRIDE;
    int n_red = 1;
    const int max_red = H_PER_TILE * q_len * 2;  // 32 WGs for 2H x 8Q (2 waves/WG) -> 64 waves = 1 dv32 task/wave!
    const int rid = za_publish_and_wait(grp_ptr, ep, local_sp, active_splits, max_red, tid, wave, lane, n_red);
    if (rid >= 0) {
      reduce_slice_inplace_1launch<2, H_PER_TILE>(
          p, qo_start, q_len, head_base, seq * S, active_splits, rid, n_red, wave, lane);
    }
  } else {
    if (col_active) {
      __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
      const size_t row_off = ((size_t)q_m_c * p.nq + (head_base + h_loc_c)) * p.num_splits + (seq * S + local_sp);
      if (wave == 0 && kg == 0) *reinterpret_cast<float2*>(p.part_ml + row_off * 2) = make_float2(m_run, l_run);
      const float inv_l = (l_run > 0.f) ? fast_rcpf(l_run) : 0.f;
      __half* po = part_o_h + row_off * D_V + wave * 64;
#pragma unroll
      for (int d = 0; d < 4; d++) {
        __half hh[4];
#pragma unroll
        for (int r = 0; r < 4; r++) hh[r] = __float2half(acc[d][r] * inv_l);
        *reinterpret_cast<uint64_t*>(po + d * 16 + kg * 4) = *reinterpret_cast<const uint64_t*>(hh);
      }
    }
  }
}

// DFlash SWA-1024 4-Wave T_PAR=64 Double-Buffered `s_v` Stage 1 (bs=2..4: -1.8 us/L at bs=2, -2.0 us/L at bs=4!)
template <bool FAST_I32, bool FUSED_S2 = false>
__global__ void __launch_bounds__(256, 3) mimo_verify_attn_dflash_4w_tpar64_2buf_stage1(Params p) {
  constexpr int NWAVES = 4;
  constexpr int T_PAR = 64;
  constexpr int T_PAR_SHIFT = 6;
  constexpr int H_PER_TILE = 2;
  constexpr int J_K = 4;
  const int lin = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int S = p.num_splits / p.bs;
  const int n_qg_df = p.nq / H_PER_TILE;
  const int qg = lin / (p.bs * S);
  const int rem = lin - qg * (p.bs * S);
  const int seq = rem / S;
  const int local_sp = rem - seq * S;
  int qo_start, q_len, kv_start, prefix_len;
  if constexpr (FAST_I32) {
    const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
    qo_start = qo2.x;
    q_len = qo2.y - qo2.x;
    if (q_len <= 0) return;
    const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr) + seq);
    kv_start = kv2.x;
    prefix_len = kv2.y - kv2.x;
  } else {
    const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
    const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
    qo_start = p.qo_indptr ? (int)load_idx(p.qo_indptr, seq, qo_i64) : (seq * p.max_q_len);
    q_len = (p.qo_indptr ? (int)load_idx(p.qo_indptr, seq + 1, qo_i64) : ((seq + 1) * p.max_q_len)) - qo_start;
    if (q_len <= 0) return;
    kv_start = (int)load_idx(p.kv_indptr, seq, kvi_i64);
    prefix_len = (int)load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start;
  }
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int sw = p.sliding_window;
  const int kv_lo = (sw > 0) ? max(0, eff_prefix - sw) : 0;
  const int n_pars_total = (max(0, total_kv - kv_lo) + T_PAR - 1) >> T_PAR_SHIFT;
  const int active_splits = min(S, n_pars_total);
  if (active_splits <= 0 || local_sp >= active_splits) return;
  uint32_t my_ep = 0u;
  if constexpr (FUSED_S2) {
    if (tid == 0) {
      my_ep = ld_epoch_sc1(p.done_cnt + (seq * n_qg_df + qg) * DONE_GRP_STRIDE) + 1u;
    }
  }

  const int head_base = qg * H_PER_TILE;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int h_loc_c = col >> 3;
  const int q_m_c = col & 7;
  const bool col_active = (q_m_c < q_len);
  const int q_pos_c = eff_prefix + q_m_c;

  __shared__ uint64_t s_p[NWAVES][16][4];
  __shared__ uint16_t s_v[NWAVES][2][16][34];
  __shared__ float s_wmax[NWAVES][16];
  __shared__ float s_wsum[NWAVES][16];

  const float sm_scale_log2 = p.sm_scale * LOG2E;
  const uint16_t* k_base = p.k_cache + (size_t)kvh * 128;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * D_V + (size_t)(wave * 32);
  const int32_t* kvi32 = reinterpret_cast<const int32_t*>(p.kv_indices) + kv_start;
  const int32_t* loc32 = reinterpret_cast<const int32_t*>(p.cache_loc) + qo_start;
  const int kvi_is64 = p.kv_idx_i64 & 1;
  const int last_kv = total_kv - 1;
  const int vt = lane >> 2;
  const int vc = lane & 3;

  auto get_sl = [&](int kv_idx) -> int32_t {
    const int idx = (kv_idx < total_kv) ? kv_idx : last_kv;
    if constexpr (FAST_I32) {
      return (p.append_extend_kv && idx >= prefix_len) ? loc32[idx - prefix_len] : kvi32[idx];
    } else {
      return (int32_t)((p.append_extend_kv && idx >= prefix_len)
                           ? load_idx(p.cache_loc, qo_start + (idx - prefix_len), p.loc_i64)
                           : load_idx(p.kv_indices, kv_start + idx, kvi_is64));
    }
  };

  const int q_p = n_pars_total / active_splits;
  const int r_p = n_pars_total - q_p * active_splits;
  const int par_beg = local_sp * q_p + min(local_sp, r_p);
  const int par_end = par_beg + q_p + (local_sp < r_p ? 1 : 0);

  int32_t sl_all = get_sl(kv_lo + par_beg * T_PAR + lane);

  v4i q_v[J_K];
  if (col_active) {
    const uint16_t* qp = p.q + ((size_t)(qo_start + q_m_c) * p.nq + (head_base + h_loc_c)) * 128;
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 32 + kg * 8);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  float m_run = -1e30f, l_run = 0.f;
  v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};

  for (int par = par_beg; par < par_end; par++) {
    const int par_start = kv_lo + par * T_PAR;
    if (par > par_beg) {
      __syncthreads();
      sl_all = get_sl(par_start + lane);
    }
    const int32_t k_sl = __shfl(sl_all, wave * 16 + col, 64);
    v4i kv[J_K];
    const uint16_t* kp = k_base + (int64_t)k_sl * p.k_stride0;
#pragma unroll
    for (int j = 0; j < J_K; j++) kv[j] = *reinterpret_cast<const v4i*>(kp + j * 32 + kg * 8);

    v4i vl[4];
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const int32_t v_sl = __shfl(sl_all, b * 16 + vt, 64);
      vl[b] = reinterpret_cast<const v4i*>(v_base + (int64_t)v_sl * p.v_stride0)[vc];
    }

    v4f acc_s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < J_K; j++) {
      acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(kv[j]), s01(q_v[j]), acc_s, 0, 0, 0);
      acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(kv[j]), s23(q_v[j]), acc_s, 0, 0, 0);
    }

    const int base_pos = par_start + wave * 16 + kg * 4;
    float w_max = -1e30f;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int kv_pos = base_pos + r;
      bool ok = col_active && (kv_pos < total_kv);
      if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw) && (kv_pos <= q_pos_c + sw);
      const float sc = ok ? (acc_s[r] * sm_scale_log2) : -1e30f;
      acc_s[r] = sc;
      w_max = fmaxf(w_max, sc);
    }
    w_max = fmaxf(w_max, __shfl_xor(w_max, 16, 64));
    w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
    if (kg == 0) s_wmax[wave][col] = w_max;
    __syncthreads();

    const float tile_m = fmaxf(fmaxf(s_wmax[0][col], s_wmax[1][col]),
                               fmaxf(s_wmax[2][col], s_wmax[3][col]));
    const float new_m = fmaxf(m_run, tile_m);
    const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
    float w_sum = 0.f;
    uint16_t p4[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const float pf = (acc_s[r] > -1e20f && new_m > -1e20f) ? fast_exp2f(acc_s[r] - new_m) : 0.f;
      w_sum += pf;
      p4[r] = f2bf(pf);
    }
    s_p[wave][col][kg] = *reinterpret_cast<const uint64_t*>(p4);
    w_sum += __shfl_xor(w_sum, 16, 64);
    w_sum += __shfl_xor(w_sum, 32, 64);
    if (kg == 0) s_wsum[wave][col] = w_sum;
    *reinterpret_cast<v4i*>(&s_v[wave][0][vt][vc * 8]) = vl[0];
    *reinterpret_cast<v4i*>(&s_v[wave][1][vt][vc * 8]) = vl[1];
    if (par > par_beg) { acc0 *= alpha; acc1 *= alpha; }
    __syncthreads();

    const float tile_l = s_wsum[0][col] + s_wsum[1][col] + s_wsum[2][col] + s_wsum[3][col];
    l_run = l_run * alpha + tile_l;
    m_run = new_m;

    auto pv_b = [&](int b, int buf) {
      const int r0 = kg * 4;
      const v4s v0 = {(short)s_v[wave][buf][r0 + 0][col], (short)s_v[wave][buf][r0 + 1][col],
                      (short)s_v[wave][buf][r0 + 2][col], (short)s_v[wave][buf][r0 + 3][col]};
      const v4s v1 = {(short)s_v[wave][buf][r0 + 0][16 + col], (short)s_v[wave][buf][r0 + 1][16 + col],
                      (short)s_v[wave][buf][r0 + 2][16 + col], (short)s_v[wave][buf][r0 + 3][16 + col]};
      const v4s p_vec = __builtin_bit_cast(v4s, s_p[b][col][kg]);
      acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v0, p_vec, acc0, 0, 0, 0);
      acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v1, p_vec, acc1, 0, 0, 0);
    };
    pv_b(0, 0);
    *reinterpret_cast<v4i*>(&s_v[wave][0][vt][vc * 8]) = vl[2];
    pv_b(1, 1);
    *reinterpret_cast<v4i*>(&s_v[wave][1][vt][vc * 8]) = vl[3];
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    pv_b(2, 0);
    pv_b(3, 1);
  }

  if constexpr (FUSED_S2) {
    // Wave-local coalesced b128 SC1 epilogue using dead s_v[wave][0] (16x34 uint16 = 1088 B)!
    const float inv_l = (l_run > 0.f) ? fast_rcpf(l_run) : 0.f;
    const auto r_po = make_rsrc(p.part_o);
    const auto r_ml = make_rsrc(p.part_ml);
    if (wave == 0 && kg == 0 && col_active) {
      const size_t row_off = ((size_t)q_m_c * p.nq + (head_base + h_loc_c)) * p.num_splits + (seq * S + local_sp);
      const float2 ml_v = make_float2(m_run, l_run);
      st_b64_sc1(__builtin_bit_cast(uint64_t, ml_v), r_ml, (int)(row_off * 8));
    }
    __half (*sv_o)[34] = reinterpret_cast<__half (*)[34]>(&s_v[wave][0][0][0]);
    {
      __half h0[4], h1[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        h0[r] = __float2half(acc0[r] * inv_l);
        h1[r] = __float2half(acc1[r] * inv_l);
      }
      *reinterpret_cast<uint64_t*>(&sv_o[col][kg * 4]) = *reinterpret_cast<const uint64_t*>(h0);
      *reinterpret_cast<uint64_t*>(&sv_o[col][16 + kg * 4]) = *reinterpret_cast<const uint64_t*>(h1);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    {
      // 64 lanes = 16 rows (vt=0..15) x 4 lanes (vc=0..3 -> 32 dims = 64B coalesced!)
      const int h_l = vt >> 3, qm = vt & 7;
      if (qm < q_len) {
        const size_t off = ((size_t)qm * p.nq + (head_base + h_l)) * p.num_splits + (seq * S + local_sp);
        st_b128_sc1(*reinterpret_cast<const v4i*>(&sv_o[vt][vc * 8]), r_po, (int)((off * D_V + wave * 32 + vc * 8) * 2));
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (tid == 0) *reinterpret_cast<uint32_t*>(&s_wmax[0][0]) = my_ep;
    __syncthreads();
    const uint32_t ep = *reinterpret_cast<const uint32_t*>(&s_wmax[0][0]);
    uint32_t* grp_ptr = p.done_cnt + (seq * n_qg_df + qg) * DONE_GRP_STRIDE;
    int n_red = 1;
    const int max_red = min(16, H_PER_TILE * q_len);
    const int rid = za_publish_and_wait(grp_ptr, ep, local_sp, active_splits, max_red, tid, wave, lane, n_red);
    if (rid >= 0) {
      reduce_slice_inplace_1launch<NWAVES, H_PER_TILE>(
          p, qo_start, q_len, head_base, seq * S, active_splits, rid, n_red, wave, lane);
    }
  } else {
    if (col_active) {
      __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
      const size_t row_off = ((size_t)q_m_c * p.nq + (head_base + h_loc_c)) * p.num_splits + (seq * S + local_sp);
      if (wave == 0 && kg == 0) *reinterpret_cast<float2*>(p.part_ml + row_off * 2) = make_float2(m_run, l_run);
      const float inv_l = (l_run > 0.f) ? fast_rcpf(l_run) : 0.f;
      __half* po = part_o_h + row_off * D_V + wave * 32;
      __half h0[4], h1[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        h0[r] = __float2half(acc0[r] * inv_l);
        h1[r] = __float2half(acc1[r] * inv_l);
      }
      *reinterpret_cast<uint64_t*>(po + kg * 4) = *reinterpret_cast<const uint64_t*>(h0);
      *reinterpret_cast<uint64_t*>(po + 16 + kg * 4) = *reinterpret_cast<const uint64_t*>(h1);
    }
  }
}

// Work-Balanced 1D Flat Pipelined 1x-HBM NT-KV XOR-Swizzled LDS Stage 1:
// - Supports BOTH Full (`D_QK_T=192, NWAVES=8, TOK_STEP=32, BLK_SHIFT=5`, 1x HBM across all 16 heads)
//   AND DFlash (`D_QK_T=128, NWAVES=4, TOK_STEP=16, BLK_SHIFT=4`, 1x HBM across 8 heads = 1 KV head)!
// - Uses `compute_wg_schedule(p, p.num_splits, BLK_SHIFT, s_cum_w)` -> 100% work-balanced on mixed-seqlen batches!
// - Zero `s_p` LDS, zero inner-loop `lgkmcnt(0)`, pipelined non-temporal K/V loads -> 124 VGPRs (8w) / 98 VGPRs (4w)!
template <int D_QK_T, int NWAVES, bool CAUSAL, bool FAST_I32, int KV_FP8 = 0, int Q_STRIDE = 8>
__global__ void __launch_bounds__(NWAVES * 64, NWAVES == 4 ? 4 : 2) mimo_verify_attn_flat_pipe_1xhbm_stage1(Params p) {
  constexpr int TOK_STEP = NWAVES * 4;              // 32 (8 waves) or 16 (4 waves)
  constexpr int BLK_SHIFT = (NWAVES == 8) ? 5 : 4;  // 5 (32 tok) or 4 (16 tok)
  constexpr int N_BLK16 = TOK_STEP / 16;            // 2 (8 waves) or 1 (4 waves)
  constexpr int H_PER_WAVE = 16 / Q_STRIDE;         // 2 (Q_STRIDE=8) or 4 (Q_STRIDE=4)
  constexpr int J_K = D_QK_T / 32;                  // 6 (192) or 4 (128)
  const int wg_id = blockIdx.x;
  const int qg = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;

  int seq, local_sp, local_num_splits;
  __shared__ int s_cum_w[65];
  if (p.bs == 1) {
    seq = 0;
    local_sp = wg_id;
    local_num_splits = p.num_splits;
  } else {
    compute_wg_schedule(p, p.num_splits, BLK_SHIFT, s_cum_w);
    __syncthreads();
    if (wg_id >= s_cum_w[p.bs]) return;
    int lo = 0, hi = p.bs;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (s_cum_w[mid] <= wg_id) lo = mid;
      else hi = mid;
    }
    seq = lo;
    local_sp = wg_id - s_cum_w[seq];
    local_num_splits = s_cum_w[seq + 1] - s_cum_w[seq];
  }

  int64_t qo_start, kv_start;
  int q_len, prefix_len;
  if constexpr (FAST_I32) {
    const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
    qo_start = (int64_t)qo2.x;
    q_len = qo2.y - qo2.x;
    if (q_len <= 0) return;
    const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr) + seq);
    kv_start = (int64_t)kv2.x;
    prefix_len = kv2.y - kv2.x;
  } else {
    const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
    const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
    qo_start = p.qo_indptr ? load_idx(p.qo_indptr, seq, qo_i64) : ((int64_t)seq * p.max_q_len);
    q_len = (int)((p.qo_indptr ? load_idx(p.qo_indptr, seq + 1, qo_i64) : ((int64_t)(seq + 1) * p.max_q_len)) - qo_start);
    if (q_len <= 0) return;
    kv_start = load_idx(p.kv_indptr, seq, kvi_i64);
    prefix_len = (int)(load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start);
  }
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int sw = p.sliding_window;
  const int kv_lo = (sw > 0) ? max(0, eff_prefix - sw) : 0;
  const int n_pars_total = (max(0, total_kv - kv_lo) + TOK_STEP - 1) >> BLK_SHIFT;
  const int active_splits = min(local_num_splits, n_pars_total);
  if (active_splits <= 0 || local_sp >= active_splits) return;

  const int head_base = (qg * NWAVES + wave) * H_PER_WAVE;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int h_loc = (Q_STRIDE == 4) ? (col >> 2) : (col >> 3);
  const int q_m = col & (Q_STRIDE - 1);
  const bool col_active = (q_m < q_len);
  const int q_pos_c = eff_prefix + q_m;
  __shared__ union {
    struct {
      v4i k0[TOK_STEP][16];
      v2i k1[(D_QK_T == 192) ? TOK_STEP : 1][16];
      uint64_t v[NWAVES][D_V];
    } lp;
    struct {
      __half o[NWAVES][4][D_V];
    } epi;
  } sm;

  const float sm_scale_log2 = p.sm_scale * get_k_scale<KV_FP8>(p, kvh) * LOG2E;
  const uint16_t* k_base = p.k_cache + (size_t)kvh * D_QK_T;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * D_V;
  const uint8_t* k_base8 = reinterpret_cast<const uint8_t*>(p.k_cache) + (size_t)kvh * D_QK_T;
  const uint8_t* v_base8 = reinterpret_cast<const uint8_t*>(p.v_cache) + (size_t)kvh * D_V;
  const int32_t* kvi32 = reinterpret_cast<const int32_t*>(p.kv_indices) + kv_start;
  const int32_t* loc32 = reinterpret_cast<const int32_t*>(p.cache_loc) + qo_start;
  const int kvi_is64 = p.kv_idx_i64 & 1;
  const int last_kv = total_kv - 1;

  auto get_sl = [&](int kv_idx) -> int32_t {
    const int idx = (kv_idx < total_kv) ? kv_idx : last_kv;
    if constexpr (FAST_I32) {
      return (p.append_extend_kv && idx >= prefix_len) ? loc32[idx - prefix_len] : kvi32[idx];
    } else {
      return (int32_t)((p.append_extend_kv && idx >= prefix_len)
                           ? load_idx(p.cache_loc, qo_start + (idx - prefix_len), p.loc_i64)
                           : load_idx(p.kv_indices, kv_start + idx, kvi_is64));
    }
  };

  const int q_p = n_pars_total / active_splits;
  const int r_p = n_pars_total - q_p * active_splits;
  const int par_beg = local_sp * q_p + min(local_sp, r_p);
  const int par_end = par_beg + q_p + (local_sp < r_p ? 1 : 0);
  const int tot_steps = par_end - par_beg;
  const int step_start = kv_lo + par_beg * TOK_STEP;

  int32_t my_sl_lane = (lane < 4) ? get_sl(step_start + wave * 4 + lane) : 0;

  v4i q_v[J_K];
  if (col_active) {
    const uint16_t* qp = p.q + ((size_t)(qo_start + q_m) * p.nq + (head_base + h_loc)) * D_QK_T + kg * 8;
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 32);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  float m_run = -1e30f, l_run = 0.f;
  v4f acc[8];
#pragma unroll
  for (int d = 0; d < 8; d++) acc[d] = {0.f, 0.f, 0.f, 0.f};

  const int32_t sl0 = __shfl(my_sl_lane, kg, 64);
  if (1 < tot_steps && lane < 4) my_sl_lane = get_sl(step_start + TOK_STEP + wave * 4 + lane);
  v4i k0_cur = {0, 0, 0, 0};
  v2i k1_cur = {0, 0};
  v4i v_cur = {0, 0, 0, 0};
  uint64_t k8_0_cur = 0;
  uint32_t k8_1_cur = 0;
  uint64_t v8_cur = 0;
  if constexpr (KV_FP8 == 0) {
    k0_cur = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(k_base + (int64_t)sl0 * p.k_stride0 + col * 8));
    if constexpr (D_QK_T == 192) {
      k1_cur = __builtin_nontemporal_load(reinterpret_cast<const v2i*>(k_base + (int64_t)sl0 * p.k_stride0 + 128 + col * 4));
    }
    v_cur = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(v_base + (int64_t)sl0 * p.v_stride0 + col * 8));
  } else {
    k8_0_cur = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(k_base8 + (int64_t)sl0 * p.k_stride0 + col * 8));
    if constexpr (D_QK_T == 192) {
      k8_1_cur = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(k_base8 + (int64_t)sl0 * p.k_stride0 + 128 + col * 4));
    }
    v8_cur = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)sl0 * p.v_stride0 + col * 8));
  }

  for (int st = 0; st < tot_steps; st++) {
    const int base_t = step_start + st * TOK_STEP;
    const int t_loc = wave * 4 + kg;
    if (st > 0) __syncthreads();
    if constexpr (KV_FP8 == 0) {
      sm.lp.k0[t_loc][col ^ (t_loc & 15)] = k0_cur;
      if constexpr (D_QK_T == 192) {
        sm.lp.k1[t_loc][col ^ (t_loc & 15)] = k1_cur;
      }
      store_v_transposed(v_cur, kg, col, sm.lp.v[wave]);
    } else {
      sm.lp.k0[t_loc][col ^ (t_loc & 15)] = fp8x8_to_v4i<KV_FP8>(k8_0_cur);
      if constexpr (D_QK_T == 192) {
        sm.lp.k1[t_loc][col ^ (t_loc & 15)] = fp8x4_to_v2i<KV_FP8>(k8_1_cur);
      }
      store_v_transposed(fp8x8_to_v4i<KV_FP8>(v8_cur), kg, col, sm.lp.v[wave]);
    }
    __syncthreads();

    if (st + 1 < tot_steps) {
      const int32_t sl_n = __shfl(my_sl_lane, kg, 64);
      if (st + 2 < tot_steps && lane < 4) my_sl_lane = get_sl(base_t + TOK_STEP * 2 + wave * 4 + lane);
      if constexpr (KV_FP8 == 0) {
        k0_cur = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(k_base + (int64_t)sl_n * p.k_stride0 + col * 8));
        if constexpr (D_QK_T == 192) {
          k1_cur = __builtin_nontemporal_load(reinterpret_cast<const v2i*>(k_base + (int64_t)sl_n * p.k_stride0 + 128 + col * 4));
        }
        v_cur = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(v_base + (int64_t)sl_n * p.v_stride0 + col * 8));
      } else {
        k8_0_cur = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(k_base8 + (int64_t)sl_n * p.k_stride0 + col * 8));
        if constexpr (D_QK_T == 192) {
          k8_1_cur = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(k_base8 + (int64_t)sl_n * p.k_stride0 + 128 + col * 4));
        }
        v8_cur = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(v_base8 + (int64_t)sl_n * p.v_stride0 + col * 8));
      }
    }

#pragma unroll
    for (int blk = 0; blk < N_BLK16; blk++) {
      const int t_off = blk * 16 + col;
      v4f acc_s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const v4i kv = sm.lp.k0[t_off][(j * 4 + kg) ^ (t_off & 15)];
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(kv), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(kv), s23(q_v[j]), acc_s, 0, 0, 0);
      }
      if constexpr (D_QK_T == 192) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const v2i kv_a = sm.lp.k1[t_off][(j * 8 + kg * 2 + 0) ^ (t_off & 15)];
          const v2i kv_b = sm.lp.k1[t_off][(j * 8 + kg * 2 + 1) ^ (t_off & 15)];
          acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(__builtin_bit_cast(v4s, kv_a), s01(q_v[4 + j]), acc_s, 0, 0, 0);
          acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(__builtin_bit_cast(v4s, kv_b), s23(q_v[4 + j]), acc_s, 0, 0, 0);
        }
      }

      const int base_pos = base_t + blk * 16 + kg * 4;
      const bool all_prefix = (base_t + TOK_STEP <= total_kv) && (sw <= 0) && (!CAUSAL || (base_t + TOK_STEP - 1 < eff_prefix));
      float w_max = -1e30f;
      if (all_prefix) {
        if (col_active) {
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const float sc = acc_s[r] * sm_scale_log2;
            acc_s[r] = sc;
            w_max = fmaxf(w_max, sc);
          }
        } else {
#pragma unroll
          for (int r = 0; r < 4; r++) acc_s[r] = -1e30f;
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int kv_pos = base_pos + r;
          bool ok = col_active && (kv_pos < total_kv);
          if constexpr (CAUSAL) {
            ok = ok && (kv_pos <= q_pos_c);
            if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw);
          } else {
            if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw) && (kv_pos <= q_pos_c + sw);
          }
          const float sc = ok ? (acc_s[r] * sm_scale_log2) : -1e30f;
          acc_s[r] = sc;
          w_max = fmaxf(w_max, sc);
        }
      }
      w_max = fmaxf(w_max, __shfl_xor(w_max, 16, 64));
      w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
      const float new_m = fmaxf(m_run, w_max);
      const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
      float w_sum = 0.f;
      uint16_t p4[4];
      if (all_prefix) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const float pf = col_active ? fast_exp2f(acc_s[r] - new_m) : 0.f;
          w_sum += pf;
          p4[r] = f2bf(pf);
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const float pf = (acc_s[r] > -1e20f && new_m > -1e20f) ? fast_exp2f(acc_s[r] - new_m) : 0.f;
          w_sum += pf;
          p4[r] = f2bf(pf);
        }
      }
      w_sum += __shfl_xor(w_sum, 16, 64);
      w_sum += __shfl_xor(w_sum, 32, 64);
      l_run = l_run * alpha + w_sum;
      m_run = new_m;
      const v4s p_vec = *reinterpret_cast<const v4s*>(p4);
      const uint64_t* sv_ptr = sm.lp.v[blk * 4 + kg];
#pragma unroll
      for (int d = 0; d < 8; d++) {
        acc[d] *= alpha;
        const v4s v_vec = __builtin_bit_cast(v4s, sv_ptr[d * 16 + col]);
        acc[d] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v_vec, p_vec, acc[d], 0, 0, 0);
      }
    }
  }

  __syncthreads();
  __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
  const float inv_l = (l_run > 0.f) ? (get_v_scale<KV_FP8>(p, kvh) * fast_rcpf(l_run)) : 0.f;
  if (col_active && kg == 0) {
    const size_t row_off = ((size_t)q_m * p.nq + (head_base + h_loc)) * p.num_splits + wg_id;
    *reinterpret_cast<float2*>(p.part_ml + row_off * 2) = make_float2(m_run, l_run);
  }
#pragma unroll
  for (int grp4 = 0; grp4 < 4; grp4++) {
    if ((col >> 2) == grp4) {
      __half* dst_lds = sm.epi.o[wave][col & 3];
#pragma unroll
      for (int d = 0; d < 8; d++) {
        __half hh[4];
#pragma unroll
        for (int r = 0; r < 4; r++) hh[r] = __float2half(acc[d][r] * inv_l);
        *reinterpret_cast<uint64_t*>(dst_lds + d * 16 + kg * 4) = *reinterpret_cast<const uint64_t*>(hh);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const int row_c = grp4 * 4 + kg;
    const int hl_r = (Q_STRIDE == 4) ? (row_c >> 2) : (row_c >> 3);
    const int qm_r = row_c & (Q_STRIDE - 1);
    if (qm_r < q_len) {
      const size_t row_off = ((size_t)qm_r * p.nq + (head_base + hl_r)) * p.num_splits + wg_id;
      *reinterpret_cast<v4i*>(part_o_h + row_off * D_V + col * 8) = *reinterpret_cast<const v4i*>(&sm.epi.o[wave][kg][col * 8]);
    }
  }
}

// Zero-bank-conflict 4x8 BF16 wave-transpose across stride-8 lanes (`t2 = (lane >> 3) & 3`, `c8 = lane & 7`):
// Writes 2 uint64_ts (4 consecutive tokens packed) to `sv_grp[d_off + t2 * 2 + 0..1]`.
__device__ __forceinline__ void store_v_transposed_s8(v4i vv, int t2, int d_off, uint64_t* sv_grp) {
  uint32_t u0 = (uint32_t)vv[0], u1 = (uint32_t)vv[1], u2 = (uint32_t)vv[2], u3 = (uint32_t)vv[3];
  uint32_t sa0 = (t2 & 2) ? u0 : u2, sa1 = (t2 & 2) ? u1 : u3;
  uint32_t ra0 = __shfl_xor(sa0, 16), ra1 = __shfl_xor(sa1, 16);
  uint32_t t0 = (t2 & 2) ? ra0 : u0, t1 = (t2 & 2) ? ra1 : u1;
  uint32_t t2v = (t2 & 2) ? u2 : ra0, t3v = (t2 & 2) ? u3 : ra1;
  uint32_t sb0 = (t2 & 1) ? t0 : t1, sb1 = (t2 & 1) ? t2v : t3v;
  uint32_t rb0 = __shfl_xor(sb0, 8), rb1 = __shfl_xor(sb1, 8);
  uint32_t p0 = (t2 & 1) ? rb0 : t0, p1 = (t2 & 1) ? t1 : rb0;
  uint32_t p2 = (t2 & 1) ? rb1 : t2v, p3 = (t2 & 1) ? t3v : rb1;
  const v4i vpack = {
      (int)((p0 & 0xffffu) | ((p1 & 0xffffu) << 16)),
      (int)((p2 & 0xffffu) | ((p3 & 0xffffu) << 16)),
      (int)((p0 >> 16) | (p1 & 0xffff0000u)),
      (int)((p2 >> 16) | (p3 & 0xffff0000u)),
  };
  *reinterpret_cast<v4i*>(&sv_grp[d_off + t2 * 2]) = vpack;
}
// Zero-waitcnt DPP 4x8 BF16 intra-quad V-transpose (`t2 = lane & 3`, 4 consecutive tokens in 4 adjacent lanes!):
// Uses 4-cycle DPP `0x4E` (xor 2) and `0xB1` (xor 1) -> ZERO ds_bpermute, ZERO s_waitcnt lgkmcnt(0)!
__device__ __forceinline__ void store_v_transposed_dpp4(v4i vv, int t2, int d_off, uint64_t* sv_grp) {
  uint32_t u0 = (uint32_t)vv[0], u1 = (uint32_t)vv[1], u2 = (uint32_t)vv[2], u3 = (uint32_t)vv[3];
  uint32_t sa0 = (t2 & 2) ? u0 : u2, sa1 = (t2 & 2) ? u1 : u3;
  uint32_t ra0 = (uint32_t)__builtin_amdgcn_mov_dpp((int)sa0, 0x4E, 0xf, 0xf, true);
  uint32_t ra1 = (uint32_t)__builtin_amdgcn_mov_dpp((int)sa1, 0x4E, 0xf, 0xf, true);
  uint32_t t0 = (t2 & 2) ? ra0 : u0, t1 = (t2 & 2) ? ra1 : u1;
  uint32_t t2v = (t2 & 2) ? u2 : ra0, t3v = (t2 & 2) ? u3 : ra1;
  uint32_t sb0 = (t2 & 1) ? t0 : t1, sb1 = (t2 & 1) ? t2v : t3v;
  uint32_t rb0 = (uint32_t)__builtin_amdgcn_mov_dpp((int)sb0, 0xB1, 0xf, 0xf, true);
  uint32_t rb1 = (uint32_t)__builtin_amdgcn_mov_dpp((int)sb1, 0xB1, 0xf, 0xf, true);
  uint32_t p0 = (t2 & 1) ? rb0 : t0, p1 = (t2 & 1) ? t1 : rb0;
  uint32_t p2 = (t2 & 1) ? rb1 : t2v, p3 = (t2 & 1) ? t3v : rb1;
  const v4i vpack = {
      (int)((p0 & 0xffffu) | ((p1 & 0xffffu) << 16)),
      (int)((p2 & 0xffffu) | ((p3 & 0xffffu) << 16)),
      (int)((p0 >> 16) | (p1 & 0xffff0000u)),
      (int)((p2 >> 16) | (p3 & 0xffff0000u)),
  };
  *reinterpret_cast<v4i*>(&sv_grp[d_off + t2 * 2]) = vpack;
}

// High-Batch 32x32x8 1x-HBM Pipelined Stage 1 (`D_QK=192`, `gqa=16`, `bs=4..64`):
// - Supports BOTH `Q_STRIDE=8` (NWAVES=4, 4 heads/wave -> 16 heads x 8 q_len) AND `Q_STRIDE=4` (NWAVES=2, 8 heads/wave -> 16 heads x 4 q_len, 2x less compute!)
// - Zero-waitcnt DPP 4x8 V-transpose (eliminates 4x ds_bpermute + lgkmcnt(0) stalls per step!)
// - Wave-uniform skip-alpha fast path (skips 64-float `acc *= alpha` when no lane increased its running max!)
// - Full 64-bit `kv_start` + `sl * stride0` addressing (safe up to 4M+ total KV tokens!)
// - Supports BF16 (`KV_FP8=0`), `float8_e4m3fnuz` (`KV_FP8=1`), `float8_e4m3fn` (`KV_FP8=2`) with 0 spills!
template <int Q_STRIDE, bool CAUSAL, bool FAST_I32, int KV_FP8 = 0, int GQA_H = 16, int D_QK_T = D_QK>
__global__ void __launch_bounds__(GQA_H * Q_STRIDE * 2,
    (GQA_H * Q_STRIDE == 32) ? 1 : ((GQA_H == 8 || Q_STRIDE == 4) ? 4 : 2))
mimo_verify_attn_flat_32x32_1xhbm_stage1(Params p) {
  constexpr int H_PER_WAVE = 32 / Q_STRIDE;  // 8 (Q_STRIDE=4) or 4 (Q_STRIDE=8)
  constexpr int NWAVES = GQA_H / H_PER_WAVE; // 4 (GQA_H=16,Q=8), 2 (GQA_H=16,Q=4 or GQA_H=8,Q=8), 1 (GQA_H=8,Q=4)
  constexpr int PASSES = 4 / NWAVES;         // 1 (NWAVES=4), 2 (NWAVES=2), 4 (NWAVES=1)
  constexpr int TOK_STEP = 32;
  constexpr int BLK_SHIFT = 5;
  constexpr int J_K = D_QK_T / 16;  // 12 (192) or 8 (128)
  constexpr int K_LDS_COLS = (D_QK_T == 128) ? 17 : 25;
  constexpr int K_CHUNKS = D_QK_T / 64;  // 3 (192) or 2 (128)
  const int wg_id = blockIdx.x;
  const int qg = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 5;       // 0..1
  const int col = lane & 31;      // 0..31
  // DPP-friendly lane mapping for 8 tokens/wave (4 consecutive tokens in 4 adjacent lanes!):
  const int t_hi = lane >> 5;
  const int c8 = (lane >> 2) & 7;
  const int t2 = lane & 3;
  const int t_in_w = (t_hi << 2) | t2;

  int seq, local_sp, local_num_splits;
  __shared__ int s_cum_w[65];
  if (p.bs == 1) {
    seq = 0;
    local_sp = wg_id;
    local_num_splits = p.num_splits;
  } else {
    compute_wg_schedule(p, p.num_splits, BLK_SHIFT, s_cum_w);
    __syncthreads();
    if (wg_id >= s_cum_w[p.bs]) return;
    int lo = 0, hi = p.bs;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (s_cum_w[mid] <= wg_id) lo = mid;
      else hi = mid;
    }
    seq = lo;
    local_sp = wg_id - s_cum_w[seq];
    local_num_splits = s_cum_w[seq + 1] - s_cum_w[seq];
  }

  int64_t qo_start, kv_start;
  int q_len, prefix_len;
  if constexpr (FAST_I32) {
    const int2 qo2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.qo_indptr) + seq);
    qo_start = (int64_t)qo2.x;
    q_len = qo2.y - qo2.x;
    if (q_len <= 0) return;
    const int2 kv2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.kv_indptr) + seq);
    kv_start = (int64_t)kv2.x;
    prefix_len = kv2.y - kv2.x;
  } else {
    const int qo_i64 = (p.kv_idx_i64 >> 1) & 1;
    const int kvi_i64 = (p.kv_idx_i64 >> 2) & 1;
    qo_start = p.qo_indptr ? load_idx(p.qo_indptr, seq, qo_i64) : ((int64_t)seq * p.max_q_len);
    q_len = (int)((p.qo_indptr ? load_idx(p.qo_indptr, seq + 1, qo_i64) : ((int64_t)(seq + 1) * p.max_q_len)) - qo_start);
    if (q_len <= 0) return;
    kv_start = load_idx(p.kv_indptr, seq, kvi_i64);
    prefix_len = (int)(load_idx(p.kv_indptr, seq + 1, kvi_i64) - kv_start);
  }
  const int total_kv = p.append_extend_kv ? (prefix_len + q_len) : prefix_len;
  const int eff_prefix = p.append_extend_kv ? prefix_len : (prefix_len - q_len);
  const int sw = p.sliding_window;
  const int kv_lo = (sw > 0) ? max(0, eff_prefix - sw) : 0;
  const int n_pars_total = (max(0, total_kv - kv_lo) + TOK_STEP - 1) >> BLK_SHIFT;
  const int active_splits = min(local_num_splits, n_pars_total);
  if (active_splits <= 0 || local_sp >= active_splits) return;

  const int head_base = (qg * NWAVES + wave) * H_PER_WAVE;
  const int kvh = (head_base * p.nkv) / p.nq;
  const int h_loc = (Q_STRIDE == 4) ? (col >> 2) : (col >> 3);
  const int q_m = col & (Q_STRIDE - 1);
  const bool col_active = (q_m < q_len);
  const int q_pos_c = eff_prefix + q_m;

  __shared__ union {
    struct {
      v4i k[TOK_STEP][K_LDS_COLS];
      uint64_t v[8][D_V];
    } lp;
    struct {
      __half o[NWAVES][8][D_V];
    } epi;
  } sm;

  const float sm_scale_log2 = p.sm_scale * get_k_scale<KV_FP8>(p, kvh) * LOG2E;
  const uint16_t* k_base = p.k_cache + (size_t)kvh * D_QK_T;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * D_V;
  const uint8_t* k_base8 = reinterpret_cast<const uint8_t*>(p.k_cache) + (size_t)kvh * D_QK_T;
  const uint8_t* v_base8 = reinterpret_cast<const uint8_t*>(p.v_cache) + (size_t)kvh * D_V;
  const int32_t* kvi32 = reinterpret_cast<const int32_t*>(p.kv_indices) + kv_start;
  const int32_t* loc32 = reinterpret_cast<const int32_t*>(p.cache_loc) + qo_start;
  const int kvi_is64 = p.kv_idx_i64 & 1;
  const int last_kv = total_kv - 1;

  auto get_sl = [&](int kv_idx) -> int32_t {
    const int idx = (kv_idx < total_kv) ? kv_idx : last_kv;
    if constexpr (FAST_I32) {
      return (p.append_extend_kv && idx >= prefix_len) ? loc32[idx - prefix_len] : kvi32[idx];
    } else {
      return (int32_t)((p.append_extend_kv && idx >= prefix_len)
                           ? load_idx(p.cache_loc, qo_start + (idx - prefix_len), p.loc_i64)
                           : load_idx(p.kv_indices, kv_start + idx, kvi_is64));
    }
  };

  const int q_p = n_pars_total / active_splits;
  const int r_p = n_pars_total - q_p * active_splits;
  const int par_beg = local_sp * q_p + min(local_sp, r_p);
  const int par_end = par_beg + q_p + (local_sp < r_p ? 1 : 0);
  const int tot_steps = par_end - par_beg;
  const int step_start = kv_lo + par_beg * TOK_STEP;

  int32_t my_sl_lane = (lane < 8 * PASSES) ? get_sl(step_start + (lane >> 3) * (NWAVES * 8) + wave * 8 + (lane & 7)) : 0;

  v4i q_v[J_K];
  if (col_active) {
    const uint16_t* qp = p.q + ((size_t)(qo_start + q_m) * p.nq + (head_base + h_loc)) * D_QK_T + kg * 8;
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 16);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  float m_run = -1e30f, l_run = 0.f;
  v16f acc[4];
#pragma unroll
  for (int d = 0; d < 4; d++) acc[d] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  v4i k_cur[PASSES][K_CHUNKS], v_cur[PASSES][2];
  uint64_t k8_cur[PASSES][K_CHUNKS];
  v4i v8_cur[PASSES];

  auto issue_step_loads = [&](int next_base) {
    int32_t sls[PASSES];
#pragma unroll
    for (int ps = 0; ps < PASSES; ps++) sls[ps] = __shfl(my_sl_lane, ps * 8 + t_in_w, 64);
    if (next_base >= 0 && lane < 8 * PASSES) {
      my_sl_lane = get_sl(next_base + (lane >> 3) * (NWAVES * 8) + wave * 8 + (lane & 7));
    }
#pragma unroll
    for (int ps = 0; ps < PASSES; ps++) {
      if constexpr (KV_FP8 == 0) {
        const uint16_t* kp = k_base + (int64_t)sls[ps] * p.k_stride0 + c8 * 8;
        k_cur[ps][0] = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(kp + 0));
        k_cur[ps][1] = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(kp + 64));
        if constexpr (D_QK_T == 192) k_cur[ps][2] = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(kp + 128));
        const uint16_t* vp = v_base + (int64_t)sls[ps] * p.v_stride0 + c8 * 8;
        v_cur[ps][0] = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(vp + 0));
        v_cur[ps][1] = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(vp + 64));
      } else {
        const uint8_t* kp8 = k_base8 + (int64_t)sls[ps] * p.k_stride0 + c8 * 8;
        k8_cur[ps][0] = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(kp8 + 0));
        k8_cur[ps][1] = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(kp8 + 64));
        if constexpr (D_QK_T == 192) k8_cur[ps][2] = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(kp8 + 128));
        const uint8_t* vp8 = v_base8 + (int64_t)sls[ps] * p.v_stride0 + c8 * 16;
        v8_cur[ps] = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(vp8));
      }
    }
  };

  issue_step_loads((1 < tot_steps) ? (step_start + TOK_STEP) : -1);

  for (int st = 0; st < tot_steps; st++) {
    const int base_t = step_start + st * TOK_STEP;
    if (st > 0) __syncthreads();
#pragma unroll
    for (int ps = 0; ps < PASSES; ps++) {
      const int w_virt = ps * NWAVES + wave;
      const int t_loc = w_virt * 8 + t_in_w;
      if constexpr (KV_FP8 == 0) {
        sm.lp.k[t_loc][c8 + 0] = k_cur[ps][0];
        sm.lp.k[t_loc][c8 + 8] = k_cur[ps][1];
        if constexpr (D_QK_T == 192) sm.lp.k[t_loc][c8 + 16] = k_cur[ps][2];
        store_v_transposed_dpp4(v_cur[ps][0], t2, c8 * 8, sm.lp.v[w_virt * 2 + t_hi]);
        store_v_transposed_dpp4(v_cur[ps][1], t2, 64 + c8 * 8, sm.lp.v[w_virt * 2 + t_hi]);
      } else {
        sm.lp.k[t_loc][c8 + 0] = fp8x8_to_v4i<KV_FP8>(k8_cur[ps][0]);
        sm.lp.k[t_loc][c8 + 8] = fp8x8_to_v4i<KV_FP8>(k8_cur[ps][1]);
        if constexpr (D_QK_T == 192) sm.lp.k[t_loc][c8 + 16] = fp8x8_to_v4i<KV_FP8>(k8_cur[ps][2]);
        const uint64_t v8_lo = __builtin_bit_cast(uint64_t, (v2i){v8_cur[ps].x, v8_cur[ps].y});
        const uint64_t v8_hi = __builtin_bit_cast(uint64_t, (v2i){v8_cur[ps].z, v8_cur[ps].w});
        store_v_transposed_dpp4(fp8x8_to_v4i<KV_FP8>(v8_lo), t2, c8 * 16 + 0, sm.lp.v[w_virt * 2 + t_hi]);
        store_v_transposed_dpp4(fp8x8_to_v4i<KV_FP8>(v8_hi), t2, c8 * 16 + 8, sm.lp.v[w_virt * 2 + t_hi]);
      }
    }
    __syncthreads();

    if (st + 1 < tot_steps) {
      issue_step_loads((st + 2 < tot_steps) ? (base_t + TOK_STEP * 2) : -1);
    }

    v16f acc_s = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < J_K; j++) {
      const v4i kv = sm.lp.k[col][j * 2 + kg];
      acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s01(kv), s01(q_v[j]), acc_s, 0, 0, 0);
      acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s23(kv), s23(q_v[j]), acc_s, 0, 0, 0);
    }

    const int base_pos = base_t + kg * 4;
    const bool all_prefix = (base_t + 32 <= total_kv) && (sw <= 0) && (!CAUSAL || (base_t + 31 < eff_prefix));
    float w_max = -1e30f;
    if (all_prefix) {
      if (col_active) {
#pragma unroll
        for (int idx = 0; idx < 16; idx++) {
          const float sc = acc_s[idx] * sm_scale_log2;
          acc_s[idx] = sc;
          w_max = fmaxf(w_max, sc);
        }
      } else {
#pragma unroll
        for (int idx = 0; idx < 16; idx++) acc_s[idx] = -1e30f;
      }
    } else {
#pragma unroll
      for (int blk4 = 0; blk4 < 4; blk4++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int kv_pos = base_pos + blk4 * 8 + r;
          bool ok = col_active && (kv_pos < total_kv);
          if constexpr (CAUSAL) {
            ok = ok && (kv_pos <= q_pos_c);
            if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw);
          } else {
            if (sw > 0) ok = ok && (q_pos_c <= kv_pos + sw) && (kv_pos <= q_pos_c + sw);
          }
          const float sc = ok ? (acc_s[blk4 * 4 + r] * sm_scale_log2) : -1e30f;
          acc_s[blk4 * 4 + r] = sc;
          w_max = fmaxf(w_max, sc);
        }
      }
    }
    w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
    const float new_m = fmaxf(m_run, w_max);
    const bool need_rescale = (st > 0) && __any(new_m > m_run);
    const float alpha = need_rescale ? ((m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f) : 1.f;
    float w_sum = 0.f;
    v4s p_vec[4];
    if (all_prefix) {
#pragma unroll
      for (int blk4 = 0; blk4 < 4; blk4++) {
        uint16_t p4[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const float pf = col_active ? fast_exp2f(acc_s[blk4 * 4 + r] - new_m) : 0.f;
          w_sum += pf;
          p4[r] = (uint16_t)((__float_as_uint(pf) + 0x8000u) >> 16);
        }
        p_vec[blk4] = *reinterpret_cast<const v4s*>(p4);
      }
    } else {
#pragma unroll
      for (int blk4 = 0; blk4 < 4; blk4++) {
        uint16_t p4[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const float pf = (acc_s[blk4 * 4 + r] > -1e20f && new_m > -1e20f) ? fast_exp2f(acc_s[blk4 * 4 + r] - new_m) : 0.f;
          w_sum += pf;
          p4[r] = (uint16_t)((__float_as_uint(pf) + 0x8000u) >> 16);
        }
        p_vec[blk4] = *reinterpret_cast<const v4s*>(p4);
      }
    }
    w_sum += __shfl_xor(w_sum, 32, 64);
    l_run = need_rescale ? (l_run * alpha + w_sum) : (l_run + w_sum);
    m_run = new_m;

    if (need_rescale) {
#pragma unroll
      for (int d = 0; d < 4; d++) acc[d] *= alpha;
    }
#pragma unroll
    for (int d = 0; d < 4; d++) {
#pragma unroll
      for (int blk4 = 0; blk4 < 4; blk4++) {
        const v4s v_vec = __builtin_bit_cast(v4s, sm.lp.v[blk4 * 2 + kg][d * 32 + col]);
        acc[d] = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(v_vec, p_vec[blk4], acc[d], 0, 0, 0);
      }
    }
  }

  __syncthreads();
  __half* part_o_h = reinterpret_cast<__half*>(p.part_o);
  const float inv_l = (l_run > 0.f) ? (get_v_scale<KV_FP8>(p, kvh) * fast_rcpf(l_run)) : 0.f;
  if (col_active && kg == 0) {
    const size_t row_off = ((size_t)q_m * p.nq + (head_base + h_loc)) * p.num_splits + wg_id;
    *reinterpret_cast<float2*>(p.part_ml + row_off * 2) = make_float2(m_run, l_run);
  }
  // Coalesced epilogue: 4 chunks of 8 cols each
#pragma unroll
  for (int grp8 = 0; grp8 < 4; grp8++) {
    if ((col >> 3) == grp8) {
      __half* dst = sm.epi.o[wave][col & 7];
#pragma unroll
      for (int d = 0; d < 4; d++) {
#pragma unroll
        for (int blk4 = 0; blk4 < 4; blk4++) {
          __half hh[4];
#pragma unroll
          for (int r = 0; r < 4; r++) hh[r] = __float2half(acc[d][blk4 * 4 + r] * inv_l);
          *reinterpret_cast<uint64_t*>(dst + d * 32 + blk4 * 8 + kg * 4) = *reinterpret_cast<const uint64_t*>(hh);
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const int row_c = grp8 * 8 + (lane >> 3);
    const int hl_r = (Q_STRIDE == 4) ? (row_c >> 2) : (row_c >> 3);
    const int qm_r = row_c & (Q_STRIDE - 1);
    const int c_e = lane & 7;
    if (qm_r < q_len) {
      const size_t row_off = ((size_t)qm_r * p.nq + (head_base + hl_r)) * p.num_splits + wg_id;
      *reinterpret_cast<v4i*>(part_o_h + row_off * D_V + c_e * 16 + 0) = *reinterpret_cast<const v4i*>(&sm.epi.o[wave][lane >> 3][c_e * 16 + 0]);
      *reinterpret_cast<v4i*>(part_o_h + row_off * D_V + c_e * 16 + 8) = *reinterpret_cast<const v4i*>(&sm.epi.o[wave][lane >> 3][c_e * 16 + 8]);
    }
  }
}

// Four heads per wave, four waves sharing one schedule. Unlike the small-batch
// reducer, the large-batch case usually has only 2-3 partials per output.
template <int BLK_SHIFT>
__global__ void __launch_bounds__(256) dp4_flat_reduce(Params p) {
  const int seq = blockIdx.x, m = blockIdx.z;
  __shared__ int cum[65];
  compute_wg_schedule(p, p.num_splits, BLK_SHIFT, cum);
  __syncthreads();
  const int beg = cum[seq], end = cum[seq + 1];
  const int qh = blockIdx.y * 16 + (threadIdx.x >> 4);
  const int lane = threadIdx.x & 15;
  const int qi64 = (p.kv_idx_i64 >> 1) & 1;
  const int64_t q0 = p.qo_indptr ? load_idx(p.qo_indptr, seq, qi64) : (int64_t)seq * p.max_q_len;
  if (p.qo_indptr && q0 + m >= load_idx(p.qo_indptr, seq + 1, qi64)) return;
  const size_t row = ((size_t)m * p.nq + qh) * p.num_splits;
  const float2* ml = reinterpret_cast<const float2*>(p.part_ml) + row;
  const __half* src = reinterpret_cast<const __half*>(p.part_o) + row * D_V + lane * 8;
  const float sink = p.sinks ? load_sink(p.sinks, qh, p.sink_bf16) * LOG2E : -1e30f;
  float mx = sink;
  for (int sp = beg + lane; sp < end; sp += 16) mx = fmaxf(mx, ml[sp].x);
  mx = max16(mx);
  float den = p.sinks ? fast_exp2f(sink - mx) : 0.f;
  float sum[8] = {};
  for (int sp = beg; sp < end; ++sp) {
    const float2 stats = ml[sp];
    const float w = fast_exp2f(stats.x - mx) * stats.y;
    using half8 = _Float16 __attribute__((ext_vector_type(8)));
    const half8 ov = *reinterpret_cast<const half8*>(src + sp * D_V);
    den += w;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum[j] = fmaf((float)ov[j], w, sum[j]);
  }
  const float inv = den > 0.f ? fast_rcpf(den) : 0.f;
  uint16_t out[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) out[j] = f2bf(sum[j] * inv);
  *reinterpret_cast<v4i*>(p.out + ((q0 + m) * p.nq + qh) * D_V + lane * 8) =
      *reinterpret_cast<const v4i*>(out);
}

template <int Q, bool FAST_I32>
static void launch_large_dflash(Params p, hipStream_t s) {
  hipLaunchKernelGGL((mimo_verify_attn_flat_32x32_1xhbm_stage1<Q, false, FAST_I32, 0, 8, 128>),
                     dim3(p.num_splits, p.nq / 8), dim3(Q * 16), 0, s, p);
  if (p.nq >= 64 && p.nq % 16 == 0)
    hipLaunchKernelGGL((dp4_flat_reduce<5>), dim3(p.bs, p.nq / 16, p.max_q_len), dim3(256), 0, s, p);
  else
    hipLaunchKernelGGL((mimo_verify_attn_flat_q8_stage2<5, 128, 1, FAST_I32>),
                       dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
}

// One block owns eight heads, including all query positions and all 128
// output channels. Five waves split the KV band in 32-position tiles.
// K, V and the weighted FP32 partials time-share the same 10 KiB of LDS.
template <int KV_FP8, bool CACHE = false>
__device__ __forceinline__ v4i load_swa8(const uint16_t* cache, int64_t off) {
  if constexpr (KV_FP8 == 0 && CACHE)
    return *reinterpret_cast<const v4i*>(cache + off);
  else if constexpr (KV_FP8 == 0)
    return __builtin_nontemporal_load(reinterpret_cast<const v4i*>(cache + off));
  else
    return fp8x8_to_v4i<KV_FP8>(*reinterpret_cast<const uint64_t*>(
        reinterpret_cast<const uint8_t*>(cache) + off));
}

template <int Q, int KV_FP8, int CHANNELS>
__device__ __forceinline__ void swa_gqa_tile(const Params& p) {
  constexpr bool NARROW = CHANNELS < D_V;
  constexpr int HEADS = NARROW ? 32 / Q : 8;
  const int b = blockIdx.x, h0 = blockIdx.y * HEADS, kvh = h0 * p.nkv / p.nq;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int kg = lane >> 5, col = lane & 31;
  const int qi64 = (p.kv_idx_i64 >> 1) & 1, ki64 = (p.kv_idx_i64 >> 2) & 1;
  const int64_t q0 = p.qo_indptr ? load_idx(p.qo_indptr, b, qi64) : (int64_t)b * p.max_q_len;
  const int qlen = p.qo_indptr ? (int)(load_idx(p.qo_indptr, b+1, qi64) - q0) : p.max_q_len;
  if (qlen <= 0) return;
  const int64_t k0 = load_idx(p.kv_indptr, b, ki64);
  const int pref = (int)(load_idx(p.kv_indptr, b+1, ki64) - k0);
  const int total = p.append_extend_kv ? pref + qlen : pref;
  const int pos0 = total - qlen;
  const int base = max(0, pos0 - p.sliding_window) + 32 * wave;
  const int tok = base + col;
  const int64_t slot = tok >= total ? -1 :
      (p.append_extend_kv && tok >= pref ? load_idx(p.cache_loc, q0 + tok - pref, p.loc_i64) :
                                           load_idx(p.kv_indices, k0 + tok, p.kv_idx_i64 & 1));

  const int t4 = lane & 3, c8 = (lane >> 2) & 7;
  v4i v[4][2];
  v4i packed_k[D_QK / 64][4];
#pragma unroll
  for (int panel = 0; panel < 4; ++panel) {
    const int src_lane = panel * 8 + kg * 4 + t4;
    const int64_t vs = __shfl(slot, src_lane, 64);
    const int64_t koff = (vs < 0 ? 0 : vs) * p.k_stride0 + kvh * D_QK + c8 * 8;
#pragma unroll
    for (int chunk = 0; !NARROW && chunk < D_QK / 64; ++chunk)
      packed_k[chunk][panel] = base + src_lane < total ?
          load_swa8<KV_FP8>(p.k_cache, koff + chunk * 64) : (v4i){};
    const int64_t voff = vs * p.v_stride0 + kvh * D_V + (NARROW ? blockIdx.z * CHANNELS : 0) + c8 * 8;
#pragma unroll
    for (int j = 0; j < (CHANNELS + 63) / 64; ++j)
      v[panel][j] = vs >= 0 && c8*8 < CHANNELS ? load_swa8<KV_FP8, NARROW>(p.v_cache, voff + j * 64) : (v4i){};
  }
  __shared__ union {
    v4i kt[5][16][8];
    uint64_t vt[5][2][CHANNELS];
    uint64_t panels[5][NARROW ? 4 : 1][2][CHANNELS];
    v4f partial[5][NARROW ? CHANNELS / 8 : 2][64];
  } sm;
  v4i k[D_QK / 16];
  if constexpr (NARROW) {
    // Enough independent blocks to read K directly in MFMA lane order.
    const int64_t off = (slot >= 0 ? slot : 0) * p.k_stride0 + kvh * D_QK + kg * 8;
#pragma unroll
    for (int j = 0; j < D_QK / 16; ++j)
      k[j] = tok < total ? load_swa8<KV_FP8, true>(p.k_cache, off + j * 16) : (v4i){};
    if (c8 * 8 < CHANNELS) {
#pragma unroll
      for (int panel = 0; panel < 4; ++panel)
        store_v_transposed_dpp4(v[panel][0], t4, c8 * 8, sm.panels[wave][panel][kg]);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  }
#pragma unroll
  for (int chunk = 0; !NARROW && chunk < D_QK / 64; ++chunk) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int t = i * 8 + kg * 4 + t4;
        sm.kt[wave][t][c8 ^ (t & 7)] = packed_k[chunk][half*2+i];
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      if (col / 16 == half) {
#pragma unroll
        for (int j = 0; j < 4; ++j) k[chunk*4+j] = sm.kt[wave][col & 15][(j*2+kg) ^ (col & 7)];
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
  }
  __shared__ float2 stats[5][32];
  const float scale = p.sm_scale * get_k_scale<KV_FP8>(p, kvh) * LOG2E;
  const float vscale = get_v_scale<KV_FP8>(p, kvh);
#pragma unroll
  for (int group = 0; group < HEADS * Q / 32; ++group) {
    const int head = h0 + (group * 32 + col) / Q;
    const int qm = col & (Q-1);
    v16f logits = {};
    const uint16_t* qp = p.q + ((q0 + qm) * p.nq + head) * D_QK + kg * 8;
#pragma unroll
    for (int j = 0; j < D_QK / 16; ++j) {
      const v4i q = qm < qlen ? *reinterpret_cast<const v4i*>(qp + j * 16) : (v4i){};
      logits = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s01(k[j]), s01(q), logits, 0, 0, 0);
      logits = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s23(k[j]), s23(q), logits, 0, 0, 0);
    }
    float mx = -INFINITY;
    if (base >= pos0 + qlen - 1 - p.sliding_window && base + 31 <= pos0 && base + 31 < total) {
      logits *= scale;
#pragma unroll
      for (int j = 0; j < 16; ++j) mx = fmaxf(mx, logits[j]);
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int t = base + (j >> 2) * 8 + kg * 4 + (j & 3);
        const int qpos = pos0 + qm;
        logits[j] = t < total && t <= qpos && qpos - t <= p.sliding_window ?
                    logits[j] * scale : -INFINITY;
        mx = fmaxf(mx, logits[j]);
      }
    }
    mx = fmaxf(mx, __shfl_xor(mx, 32));
    const float safe_mx = mx == -INFINITY ? 0.f : mx;
    float den = 0.f;
    v4s prob[4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float vj = fast_exp2f(logits[j] - safe_mx);
      den += vj;
      prob[j >> 2][j & 3] = f2bf(vj);
    }
    den += __shfl_xor(den, 32);
    if (kg == 0) stats[wave][col] = make_float2(mx, den);
    v16f acc[CHANNELS / 32] = {};
#pragma unroll
    for (int panel = 0; panel < 4; ++panel) {
#pragma unroll
      for (int j = 0; !NARROW && j < 2; ++j)
        store_v_transposed_dpp4(v[panel][j], t4, c8 * 8 + j * 64, sm.vt[wave][kg]);
      if constexpr (!NARROW) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
      for (int d = 0; d < CHANNELS / 32; ++d) {
        const v4s vt = __builtin_bit_cast(v4s, NARROW ? sm.panels[wave][panel][kg][d*32+col]
                                                       : sm.vt[wave][kg][d*32+col]);
        acc[d] = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(vt, prob[panel], acc[d], 0, 0, 0);
      }
      if constexpr (!NARROW) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
    __syncthreads();
    const float sink = p.sinks ? load_sink(p.sinks, head, p.sink_bf16) * LOG2E : -INFINITY;
    float gmax = sink;
#pragma unroll
    for (int w = 0; w < 5; ++w) gmax = fmaxf(gmax, stats[w][col].x);
    if (gmax == -INFINITY) gmax = 0.f;
    float gden = fast_exp2f(sink - gmax);
#pragma unroll
    for (int w = 0; w < 5; ++w)
      gden += stats[w][col].y * fast_exp2f(stats[w][col].x - gmax);
    const float weight = gden > 0.f ? fast_exp2f(mx - gmax) * vscale * fast_rcpf(gden) : 0.f;
    if constexpr (NARROW) {
      // The narrow accumulators fit in LDS for all five waves.
      // Preserve the 32-token probability rounding and wave summation
      // order of the wide kernel, but collect all channels in one barrier.
#pragma unroll
      for (int j = 0; j < CHANNELS / 8; ++j) {
        v4f vals;
#pragma unroll
        for (int r = 0; r < 4; ++r) vals[r] = acc[j / 4][4*(j & 3)+r] * weight;
        sm.partial[wave][j][lane] = vals;
      }
      __syncthreads();
      for (int t = tid; t < 32 * (CHANNELS/4); t += 320) {
        const int row = t / (CHANNELS/4);
        if ((row & (Q-1)) >= qlen) continue;
        const int src = ((t & 1) << 5) + row;
        v4f sum = {};
#pragma unroll
        for (int w = 0; w < 5; ++w) sum += sm.partial[w][(t >> 1) & (CHANNELS/8-1)][src];
        uint16_t out[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) out[r] = f2bf(sum[r]);
        auto* dst = p.out + ((q0 + (row & (Q-1))) * p.nq + h0 + row / Q) * D_V;
        *reinterpret_cast<uint64_t*>(dst + blockIdx.z * CHANNELS + (t & (CHANNELS/4-1)) * 4) =
            __builtin_bit_cast(uint64_t, out);
      }
      return;
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          v4f vals;
#pragma unroll
          for (int r = 0; r < 4; ++r) vals[r] = acc[d][half*8+j*4+r] * weight;
          sm.partial[wave][j][lane] = vals;
        }
        __syncthreads();
        if (tid < 128) {
          const int src_lane = ((tid & 1) << 5) + (tid >> 2), j = (tid >> 1) & 1;
          const int row = group * 32 + (tid >> 2);
          if ((row & (Q-1)) < qlen) {
            v4f sum = {};
#pragma unroll
            for (int w = 0; w < 5; ++w) sum += sm.partial[w][j][src_lane];
            uint16_t out[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) out[r] = f2bf(sum[r]);
            const int chan = d * 32 + half * 16 + (tid & 3) * 4;
            uint16_t* dst = p.out + ((q0 + (row & (Q-1))) * p.nq + h0 + row / Q) * D_V + chan;
            *reinterpret_cast<uint64_t*>(dst) = __builtin_bit_cast(uint64_t, out);
          }
        }
        __syncthreads();
      }
    }
  }
}

template <int Q, int KV_FP8>
__global__ void __launch_bounds__(320) swa_gqa8_1xhbm(Params p) {
  swa_gqa_tile<Q, KV_FP8, D_V>(p);
}

template <int Q, int KV_FP8, int CHANNELS>
__global__ void __launch_bounds__(320) swa_gqa_split_dv(Params p) {
  swa_gqa_tile<Q, KV_FP8, CHANNELS>(p);
}

template <int Q, int CHANNELS>
static void launch_swa_split_dv(const Params& p, hipStream_t s) {
  const dim3 grid(p.bs, p.nq / (32 / Q), D_V / CHANNELS);
  if (p.kv_fp8)
    hipLaunchKernelGGL((swa_gqa_split_dv<Q, 1, CHANNELS>), grid, dim3(320), 0, s, p);
  else
    hipLaunchKernelGGL((swa_gqa_split_dv<Q, 0, CHANNELS>), grid, dim3(320), 0, s, p);
}

template <int Q>
static void launch_swa_gqa8(const Params& p, hipStream_t s) {
  if (p.bs <= 32 && p.nq == 16) {
    if constexpr (Q == 8) {
      // Beyond 304 blocks the 32-channel grid needs another CU wave.
      if (p.bs * (p.nq / 4) * 4 > 304) {
        launch_swa_split_dv<Q, 64>(p, s);
        return;
      }
    }
    launch_swa_split_dv<Q, 32>(p, s);
    return;
  }
  const dim3 grid(p.bs, p.nq / 8);
  if (p.kv_fp8)
    hipLaunchKernelGGL((swa_gqa8_1xhbm<Q, 1>), grid, dim3(320), 0, s, p);
  else
    hipLaunchKernelGGL((swa_gqa8_1xhbm<Q, 0>), grid, dim3(320), 0, s, p);
}

// =========================================================================
// Dedicated Banded-128 SWA Varlen Prefill Kernel (`39/48` MiMo-V2.6 Layers!):
// - O(L * 128) exact banded causal window-128 prefill (`D_QK=192, D_V=128`, learnable `sinks`).
// - `Q_BLK = 32` (`32x32x8` MFMA, `H_PER_WG = 4` or `2`): all waves share the EXACT same `[q_start-128 .. q_start+31]`
//   KV band (at most 5 tiles of 32 tokens, 3 of which are 100% unmasked!), 0 wave divergence, 4x KV reuse in LDS!
// - `Q_BLK = 16` (`16x16x16` MFMA, `H_PER_WG = 2`, 2 waves/WG): high CU utilization for short/bs=1 prefill (`L<=1024`)!
// - Zero VGPR/SGPR spills, 0 private scratch, 100% HIP-graph-capture-safe static grid!
// =========================================================================
struct SwaPrefillParams {
  const uint16_t* q;          // [M, nq, 192] bf16 (stride0 = q_stride0)
  const uint16_t* k;          // [M_kv, nkv, 192] bf16 (stride0 = k_stride0)
  const uint16_t* v;          // [M_kv, nkv, 128] bf16 (stride0 = v_stride0)
  const void* cu_seqlens_q;   // [bs + 1] int32 or int64
  const void* cu_seqlens_k;   // [bs + 1] int32 or int64 (nullptr -> same as cu_seqlens_q)
  const void* sinks;          // [nq] fp32 or bf16, or nullptr
  uint16_t* out;              // [M, nq, 128] bf16 (stride0 = out_stride0)
  int64_t q_stride0;
  int64_t k_stride0;
  int64_t v_stride0;
  int64_t out_stride0;
  int bs;
  int max_seqlen_q;
  int nq;
  int nkv;
  int window_size;            // 128 (inclusive: q_pos - k_pos <= window_size)
  int cu_i64;                 // bit0=cu_q_i64, bit1=cu_k_i64
  int sink_bf16;              // 1 if sinks is bf16, 0 if fp32
  float sm_scale;
};

template <int H_PER_WG, bool FAST_I32>
__global__ void __launch_bounds__(H_PER_WG * 64, 2) mimo_swa128_prefill_kernel(SwaPrefillParams p) {
  constexpr int NWAVES = H_PER_WG;
  constexpr int Q_BLK = 32;
  constexpr int KV_STEP = 32;
  constexpr int J_K = D_QK / 16;  // 12
  const int q_tile = blockIdx.x;
  const int seq = blockIdx.y;
  const int hg = blockIdx.z;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 5;       // 0..1
  const int col = lane & 31;      // 0..31
  const int t_in_w = lane >> 3;   // 0..7
  const int c8 = lane & 7;        // 0..7
  const int t_hi = t_in_w >> 2;   // 0..1
  const int t2 = t_in_w & 3;      // 0..3

  int q_seq_start, q_seq_len, k_seq_start, k_seq_len;
  if constexpr (FAST_I32) {
    const int2 q2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.cu_seqlens_q) + seq);
    q_seq_start = q2.x;
    q_seq_len = q2.y - q2.x;
    if (p.cu_seqlens_k) {
      const int2 k2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.cu_seqlens_k) + seq);
      k_seq_start = k2.x;
      k_seq_len = k2.y - k2.x;
    } else {
      k_seq_start = q_seq_start;
      k_seq_len = q_seq_len;
    }
  } else {
    const int qi64 = p.cu_i64 & 1;
    const int ki64 = (p.cu_i64 >> 1) & 1;
    q_seq_start = (int)load_idx(p.cu_seqlens_q, seq, qi64);
    q_seq_len = (int)load_idx(p.cu_seqlens_q, seq + 1, qi64) - q_seq_start;
    if (p.cu_seqlens_k) {
      k_seq_start = (int)load_idx(p.cu_seqlens_k, seq, ki64);
      k_seq_len = (int)load_idx(p.cu_seqlens_k, seq + 1, ki64) - k_seq_start;
    } else {
      k_seq_start = q_seq_start;
      k_seq_len = q_seq_len;
    }
  }
  const int q_start = q_tile * Q_BLK;
  if (q_start >= q_seq_len) return;
  const int q_cnt = min(Q_BLK, q_seq_len - q_start);
  const int q_offset_in_k = k_seq_len - q_seq_len;
  const int q_pos_start = q_offset_in_k + q_start;
  const int sw = p.window_size;
  const int kv_lo = max(0, q_pos_start - sw);
  const int kv_hi = min(k_seq_len, q_pos_start + q_cnt);
  const int n_steps = (max(0, kv_hi - kv_lo) + KV_STEP - 1) >> 5;

  const int qh = hg * H_PER_WG + wave;
  const int kvh = (qh * p.nkv) / p.nq;
  const int q_pos_c = q_pos_start + col;
  const bool col_active = (col < q_cnt);

  // Zero-bank-conflict LDS: 20,992 B -> 2 WGs/CU (8 waves/CU) with 4x KV reuse + coalesced v4i epilogue!
  __shared__ union {
    struct {
      v4i k[KV_STEP][25];
      uint64_t v[8][D_V];
    } lp;
    struct {
      uint16_t o[NWAVES][8][D_V];
    } epi;
  } sm;

  v4i q_v[J_K];
  if (col_active) {
    const uint16_t* qp = p.q + (int64_t)(q_seq_start + q_start + col) * p.q_stride0 + (size_t)qh * D_QK + kg * 8;
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 16);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  const float sm_scale_log2 = p.sm_scale * LOG2E;
  const uint16_t* k_seq_base = p.k + (int64_t)k_seq_start * p.k_stride0 + (size_t)kvh * D_QK;
  const uint16_t* v_seq_base = p.v + (int64_t)k_seq_start * p.v_stride0 + (size_t)kvh * D_V;
  const int last_kv = max(0, k_seq_len - 1);

  float m_run = -1e30f, l_run = 0.f;
  v16f acc[4];
#pragma unroll
  for (int d = 0; d < 4; d++) acc[d] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  if (n_steps > 0) {
    constexpr int PASSES = 4 / NWAVES;
    v4i k_cur[PASSES][3];
    v4i v_cur[PASSES][2];

    auto issue_kv_load = [&](int step_base) {
#pragma unroll
      for (int ps = 0; ps < PASSES; ps++) {
        const int w_virt = ps * NWAVES + wave;
        const int kv_idx = min(step_base + w_virt * 8 + t_in_w, last_kv);
        const uint16_t* kp = k_seq_base + (int64_t)kv_idx * p.k_stride0 + c8 * 8;
        const uint16_t* vp = v_seq_base + (int64_t)kv_idx * p.v_stride0 + c8 * 8;
        k_cur[ps][0] = *reinterpret_cast<const v4i*>(kp + 0);
        k_cur[ps][1] = *reinterpret_cast<const v4i*>(kp + 64);
        k_cur[ps][2] = *reinterpret_cast<const v4i*>(kp + 128);
        v_cur[ps][0] = *reinterpret_cast<const v4i*>(vp + 0);
        v_cur[ps][1] = *reinterpret_cast<const v4i*>(vp + 64);
      }
    };

    issue_kv_load(kv_lo);

    for (int st = 0; st < n_steps; st++) {
      const int base_t = kv_lo + st * KV_STEP;
      if (st > 0) __syncthreads();
#pragma unroll
      for (int ps = 0; ps < PASSES; ps++) {
        const int w_virt = ps * NWAVES + wave;
        const int t_loc = w_virt * 8 + t_in_w;
        sm.lp.k[t_loc][c8 + 0] = k_cur[ps][0];
        sm.lp.k[t_loc][c8 + 8] = k_cur[ps][1];
        sm.lp.k[t_loc][c8 + 16] = k_cur[ps][2];
        store_v_transposed_s8(v_cur[ps][0], t2, c8 * 8, sm.lp.v[w_virt * 2 + t_hi]);
        store_v_transposed_s8(v_cur[ps][1], t2, 64 + c8 * 8, sm.lp.v[w_virt * 2 + t_hi]);
      }
      __syncthreads();

      if (st + 1 < n_steps) {
        issue_kv_load(base_t + KV_STEP);
      }

      v16f acc_s = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int j = 0; j < J_K; j++) {
        const v4i kv = sm.lp.k[col][j * 2 + kg];
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s01(kv), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(s23(kv), s23(q_v[j]), acc_s, 0, 0, 0);
      }

      const bool tile_unmasked =
          (base_t + 31 < q_pos_start) && (q_pos_start + q_cnt - 1 <= base_t + sw) && (base_t + 31 < k_seq_len);
      float w_max = -1e30f;
      if (tile_unmasked) {
#pragma unroll
        for (int idx = 0; idx < 16; idx++) {
          const float sc = acc_s[idx] * sm_scale_log2;
          acc_s[idx] = sc;
          w_max = fmaxf(w_max, sc);
        }
      } else {
        const int base_pos = base_t + kg * 4;
#pragma unroll
        for (int blk4 = 0; blk4 < 4; blk4++) {
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const int kv_pos = base_pos + blk4 * 8 + r;
            const bool ok = col_active && (kv_pos < k_seq_len) && (kv_pos <= q_pos_c) && (q_pos_c <= kv_pos + sw);
            const float sc = ok ? (acc_s[blk4 * 4 + r] * sm_scale_log2) : -1e30f;
            acc_s[blk4 * 4 + r] = sc;
            w_max = fmaxf(w_max, sc);
          }
        }
      }
      w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
      const float new_m = fmaxf(m_run, w_max);
      const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
      float w_sum = 0.f;
      v4s p_vec[4];
#pragma unroll
      for (int blk4 = 0; blk4 < 4; blk4++) {
        uint16_t p4[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const float sc = acc_s[blk4 * 4 + r];
          const float pf = (sc > -1e20f && new_m > -1e20f) ? fast_exp2f(sc - new_m) : 0.f;
          w_sum += pf;
          p4[r] = f2bf(pf);
        }
        p_vec[blk4] = *reinterpret_cast<const v4s*>(p4);
      }
      w_sum += __shfl_xor(w_sum, 32, 64);
      l_run = l_run * alpha + w_sum;
      m_run = new_m;

#pragma unroll
      for (int d = 0; d < 4; d++) {
        if (st > 0) acc[d] *= alpha;
#pragma unroll
        for (int blk4 = 0; blk4 < 4; blk4++) {
          const v4s v_vec = __builtin_bit_cast(v4s, sm.lp.v[blk4 * 2 + kg][d * 32 + col]);
          acc[d] = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(v_vec, p_vec[blk4], acc[d], 0, 0, 0);
        }
      }
    }
  }

  // Fused learnable sink normalization + coalesced 128-bit v4i BF16 epilogue
  float inv_l;
  if (p.sinks) {
    const float sink_log2 = load_sink(p.sinks, qh, p.sink_bf16) * LOG2E;
    const float mg = fmaxf(m_run, sink_log2);
    const float w_att = (m_run > -1e20f) ? fast_exp2f(m_run - mg) : 0.f;
    const float tot_den = l_run * w_att + fast_exp2f(sink_log2 - mg);
    inv_l = (tot_den > 0.f) ? (w_att * fast_rcpf(tot_den)) : 0.f;
  } else {
    inv_l = (l_run > 0.f) ? fast_rcpf(l_run) : 0.f;
  }

  __syncthreads();
#pragma unroll
  for (int grp8 = 0; grp8 < 4; grp8++) {
    if ((col >> 3) == grp8) {
      uint16_t* dst = sm.epi.o[wave][col & 7];
#pragma unroll
      for (int d = 0; d < 4; d++) {
#pragma unroll
        for (int blk4 = 0; blk4 < 4; blk4++) {
          uint16_t bf4[4];
#pragma unroll
          for (int r = 0; r < 4; r++) bf4[r] = f2bf(acc[d][blk4 * 4 + r] * inv_l);
          *reinterpret_cast<uint64_t*>(dst + d * 32 + blk4 * 8 + kg * 4) = *reinterpret_cast<const uint64_t*>(bf4);
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const int q_local = grp8 * 8 + (lane >> 3);
    const int c_e = lane & 7;
    if (q_local < q_cnt) {
      uint16_t* op = p.out + (int64_t)(q_seq_start + q_start + q_local) * p.out_stride0 + (size_t)qh * D_V;
      *reinterpret_cast<v4i*>(op + c_e * 16 + 0) = *reinterpret_cast<const v4i*>(&sm.epi.o[wave][lane >> 3][c_e * 16 + 0]);
      *reinterpret_cast<v4i*>(op + c_e * 16 + 8) = *reinterpret_cast<const v4i*>(&sm.epi.o[wave][lane >> 3][c_e * 16 + 8]);
    }
  }
}

// High-Throughput 16x16x16 Banded-128 SWA Prefill Kernel (`Q_BLK=16`, `H_PER_WG=4` -> 4 waves/WG, ~110 VGPRs -> 4 waves/SIMD = 16 waves/CU!):
// 2x higher wave occupancy (16 waves/CU vs 8 waves/CU) AND 2x smaller LDS (10.5 KB vs 21 KB)!
template <int H_PER_WG, bool FAST_I32>
__global__ void __launch_bounds__(H_PER_WG * 64, 4) mimo_swa128_prefill_q16_4w_kernel(SwaPrefillParams p) {
  constexpr int NWAVES = H_PER_WG;
  constexpr int Q_BLK = 16;
  constexpr int KV_STEP = 16;
  constexpr int J_K = D_QK / 32;  // 6
  const int q_tile = blockIdx.x;
  const int seq = blockIdx.y;
  const int hg = blockIdx.z;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;       // 0..3
  const int col = lane & 15;      // 0..15

  int q_seq_start, q_seq_len, k_seq_start, k_seq_len;
  if constexpr (FAST_I32) {
    const int2 q2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.cu_seqlens_q) + seq);
    q_seq_start = q2.x;
    q_seq_len = q2.y - q2.x;
    if (p.cu_seqlens_k) {
      const int2 k2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.cu_seqlens_k) + seq);
      k_seq_start = k2.x;
      k_seq_len = k2.y - k2.x;
    } else {
      k_seq_start = q_seq_start;
      k_seq_len = q_seq_len;
    }
  } else {
    const int qi64 = p.cu_i64 & 1;
    const int ki64 = (p.cu_i64 >> 1) & 1;
    q_seq_start = (int)load_idx(p.cu_seqlens_q, seq, qi64);
    q_seq_len = (int)load_idx(p.cu_seqlens_q, seq + 1, qi64) - q_seq_start;
    if (p.cu_seqlens_k) {
      k_seq_start = (int)load_idx(p.cu_seqlens_k, seq, ki64);
      k_seq_len = (int)load_idx(p.cu_seqlens_k, seq + 1, ki64) - k_seq_start;
    } else {
      k_seq_start = q_seq_start;
      k_seq_len = q_seq_len;
    }
  }
  const int q_start = q_tile * Q_BLK;
  if (q_start >= q_seq_len) return;
  const int q_cnt = min(Q_BLK, q_seq_len - q_start);
  const int q_offset_in_k = k_seq_len - q_seq_len;
  const int q_pos_start = q_offset_in_k + q_start;
  const int sw = p.window_size;
  const int kv_lo = max(0, q_pos_start - sw);
  const int kv_hi = min(k_seq_len, q_pos_start + q_cnt);
  const int n_steps = (max(0, kv_hi - kv_lo) + KV_STEP - 1) >> 4;

  const int qh = hg * H_PER_WG + wave;
  const int kvh = (qh * p.nkv) / p.nq;
  const int q_pos_c = q_pos_start + col;
  const bool col_active = (col < q_cnt);

  // Zero-bank-conflict LDS: 10,496 B -> 4 WGs/CU (16 waves/CU = 4 waves/SIMD)!
  __shared__ union {
    struct {
      v4i k[KV_STEP][25];
      uint64_t v[4][D_V];
    } lp;
    struct {
      uint16_t o[NWAVES][4][D_V];
    } epi;
  } sm;

  v4i q_v[J_K];
  if (col_active) {
    const uint16_t* qp = p.q + (int64_t)(q_seq_start + q_start + col) * p.q_stride0 + (size_t)qh * D_QK + kg * 8;
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 32);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  const float sm_scale_log2 = p.sm_scale * LOG2E;
  const uint16_t* k_seq_base = p.k + (int64_t)k_seq_start * p.k_stride0 + (size_t)kvh * D_QK;
  const uint16_t* v_seq_base = p.v + (int64_t)k_seq_start * p.v_stride0 + (size_t)kvh * D_V;
  const int last_kv = max(0, k_seq_len - 1);

  float m_run = -1e30f, l_run = 0.f;
  v4f acc[8];
#pragma unroll
  for (int d = 0; d < 8; d++) acc[d] = {0.f, 0.f, 0.f, 0.f};

  if (n_steps > 0) {
    const int kv0 = min(kv_lo + wave * 4 + kg, last_kv);
    const uint16_t* kp0 = k_seq_base + (int64_t)kv0 * p.k_stride0;
    const uint16_t* vp0 = v_seq_base + (int64_t)kv0 * p.v_stride0;
    v4i k0_cur = *reinterpret_cast<const v4i*>(kp0 + col * 8);
    v2i k1_cur = *reinterpret_cast<const v2i*>(kp0 + 128 + col * 4);
    v4i v_cur = *reinterpret_cast<const v4i*>(vp0 + col * 8);

    for (int st = 0; st < n_steps; st++) {
      const int base_t = kv_lo + st * KV_STEP;
      if (st > 0) __syncthreads();
      const int t_loc = wave * 4 + kg;
      sm.lp.k[t_loc][col] = k0_cur;
      reinterpret_cast<v2i*>(&sm.lp.k[t_loc][16])[col] = k1_cur;
      store_v_transposed(v_cur, kg, col, sm.lp.v[wave]);
      __syncthreads();

      if (st + 1 < n_steps) {
        const int kv_n = min(base_t + KV_STEP + wave * 4 + kg, last_kv);
        const uint16_t* kp = k_seq_base + (int64_t)kv_n * p.k_stride0;
        const uint16_t* vp = v_seq_base + (int64_t)kv_n * p.v_stride0;
        k0_cur = *reinterpret_cast<const v4i*>(kp + col * 8);
        k1_cur = *reinterpret_cast<const v2i*>(kp + 128 + col * 4);
        v_cur = *reinterpret_cast<const v4i*>(vp + col * 8);
      }

      v4f acc_s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < J_K; j++) {
        const v4i kv = sm.lp.k[col][j * 4 + kg];
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(kv), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(kv), s23(q_v[j]), acc_s, 0, 0, 0);
      }

      const bool tile_unmasked =
          (base_t + 15 < q_pos_start) && (q_pos_start + q_cnt - 1 <= base_t + sw) && (base_t + 15 < k_seq_len);
      const int base_pos = base_t + kg * 4;
      float w_max = -1e30f;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        bool ok = col_active;
        if (!tile_unmasked) {
          const int kv_pos = base_pos + r;
          ok = ok && (kv_pos < k_seq_len) && (kv_pos <= q_pos_c) && (q_pos_c <= kv_pos + sw);
        }
        const float sc = ok ? (acc_s[r] * sm_scale_log2) : -1e30f;
        acc_s[r] = sc;
        w_max = fmaxf(w_max, sc);
      }
      w_max = fmaxf(w_max, __shfl_xor(w_max, 16, 64));
      w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
      const float new_m = fmaxf(m_run, w_max);
      const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
      float w_sum = 0.f;
      uint16_t p4[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float pf = (acc_s[r] > -1e20f && new_m > -1e20f) ? fast_exp2f(acc_s[r] - new_m) : 0.f;
        w_sum += pf;
        p4[r] = f2bf(pf);
      }
      w_sum += __shfl_xor(w_sum, 16, 64);
      w_sum += __shfl_xor(w_sum, 32, 64);
      l_run = l_run * alpha + w_sum;
      m_run = new_m;

      const v4s p_vec = *reinterpret_cast<const v4s*>(p4);
      const uint64_t* sv_ptr = sm.lp.v[kg];
#pragma unroll
      for (int d = 0; d < 8; d++) {
        if (st > 0) acc[d] *= alpha;
        const v4s v_vec = __builtin_bit_cast(v4s, sv_ptr[d * 16 + col]);
        acc[d] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v_vec, p_vec, acc[d], 0, 0, 0);
      }
    }
  }

  float inv_l;
  if (p.sinks) {
    const float sink_log2 = load_sink(p.sinks, qh, p.sink_bf16) * LOG2E;
    const float mg = fmaxf(m_run, sink_log2);
    const float w_att = (m_run > -1e20f) ? fast_exp2f(m_run - mg) : 0.f;
    const float tot_den = l_run * w_att + fast_exp2f(sink_log2 - mg);
    inv_l = (tot_den > 0.f) ? (w_att * fast_rcpf(tot_den)) : 0.f;
  } else {
    inv_l = (l_run > 0.f) ? fast_rcpf(l_run) : 0.f;
  }

  __syncthreads();
#pragma unroll
  for (int grp4 = 0; grp4 < 4; grp4++) {
    if ((col >> 2) == grp4) {
      uint16_t* dst = sm.epi.o[wave][col & 3];
#pragma unroll
      for (int d = 0; d < 8; d++) {
        uint16_t bf4[4];
#pragma unroll
        for (int r = 0; r < 4; r++) bf4[r] = f2bf(acc[d][r] * inv_l);
        *reinterpret_cast<uint64_t*>(dst + d * 16 + kg * 4) = *reinterpret_cast<const uint64_t*>(bf4);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const int q_local = grp4 * 4 + kg;
    if (q_local < q_cnt) {
      uint16_t* op = p.out + (int64_t)(q_seq_start + q_start + q_local) * p.out_stride0 + (size_t)qh * D_V;
      *reinterpret_cast<v4i*>(op + col * 8) = *reinterpret_cast<const v4i*>(&sm.epi.o[wave][kg][col * 8]);
    }
  }
}

// High-Occupancy 16x16x16 Banded-128 SWA Prefill Kernel (`Q_BLK=16`, 4 waves = 4 Q heads/WG or 2 waves = 2 Q heads/WG):
// Designed for small-M prefill (`L=64..1024, bs=1`) to saturate all 304 CUs (~85 VGPRs, 4 WGs/CU)!
template <int H_PER_WG, bool FAST_I32>
__global__ void __launch_bounds__(H_PER_WG * 64, 4) mimo_swa128_prefill_q16_kernel(SwaPrefillParams p) {
  constexpr int NWAVES = H_PER_WG;
  constexpr int Q_BLK = 16;
  constexpr int KV_STEP = 16;
  constexpr int J_K = D_QK / 32;  // 6
  const int q_tile = blockIdx.x;
  const int seq = blockIdx.y;
  const int hg = blockIdx.z;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;       // 0..3
  const int col = lane & 15;      // 0..15

  int q_seq_start, q_seq_len, k_seq_start, k_seq_len;
  if constexpr (FAST_I32) {
    const int2 q2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.cu_seqlens_q) + seq);
    q_seq_start = q2.x;
    q_seq_len = q2.y - q2.x;
    if (p.cu_seqlens_k) {
      const int2 k2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(p.cu_seqlens_k) + seq);
      k_seq_start = k2.x;
      k_seq_len = k2.y - k2.x;
    } else {
      k_seq_start = q_seq_start;
      k_seq_len = q_seq_len;
    }
  } else {
    const int qi64 = p.cu_i64 & 1;
    const int ki64 = (p.cu_i64 >> 1) & 1;
    q_seq_start = (int)load_idx(p.cu_seqlens_q, seq, qi64);
    q_seq_len = (int)load_idx(p.cu_seqlens_q, seq + 1, qi64) - q_seq_start;
    if (p.cu_seqlens_k) {
      k_seq_start = (int)load_idx(p.cu_seqlens_k, seq, ki64);
      k_seq_len = (int)load_idx(p.cu_seqlens_k, seq + 1, ki64) - k_seq_start;
    } else {
      k_seq_start = q_seq_start;
      k_seq_len = q_seq_len;
    }
  }
  const int q_start = q_tile * Q_BLK;
  if (q_start >= q_seq_len) return;
  const int q_cnt = min(Q_BLK, q_seq_len - q_start);
  const int q_offset_in_k = k_seq_len - q_seq_len;
  const int q_pos_start = q_offset_in_k + q_start;
  const int sw = p.window_size;
  const int kv_lo = max(0, q_pos_start - sw);
  const int kv_hi = min(k_seq_len, q_pos_start + q_cnt);
  const int n_steps = (max(0, kv_hi - kv_lo) + KV_STEP - 1) >> 4;

  const int qh = hg * H_PER_WG + wave;
  const int kvh = (qh * p.nkv) / p.nq;
  const int q_pos_c = q_pos_start + col;
  const bool col_active = (col < q_cnt);

  // Zero-bank-conflict LDS: 16 tokens K (6,400 B) + 16 tokens V (4,096 B) = 10,496 B!
  __shared__ union {
    struct {
      v4i k[KV_STEP][25];
      uint64_t v[4][D_V];
    } lp;
    struct {
      uint16_t o[NWAVES][4][D_V];
    } epi;
  } sm;

  v4i q_v[J_K];
  if (col_active) {
    const uint16_t* qp = p.q + (int64_t)(q_seq_start + q_start + col) * p.q_stride0 + (size_t)qh * D_QK + kg * 8;
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = *reinterpret_cast<const v4i*>(qp + j * 32);
  } else {
#pragma unroll
    for (int j = 0; j < J_K; j++) q_v[j] = {0, 0, 0, 0};
  }

  const float sm_scale_log2 = p.sm_scale * LOG2E;
  const uint16_t* k_seq_base = p.k + (int64_t)k_seq_start * p.k_stride0 + (size_t)kvh * D_QK;
  const uint16_t* v_seq_base = p.v + (int64_t)k_seq_start * p.v_stride0 + (size_t)kvh * D_V;
  const int last_kv = max(0, k_seq_len - 1);

  float m_run = -1e30f, l_run = 0.f;
  v4f acc[8];
#pragma unroll
  for (int d = 0; d < 8; d++) acc[d] = {0.f, 0.f, 0.f, 0.f};

  if (n_steps > 0) {
    constexpr int PASSES = 4 / NWAVES;  // 1 (4w) or 2 (2w)
    v4i k0_cur[PASSES], v_cur[PASSES];
    v2i k1_cur[PASSES];

    auto issue_kv16 = [&](int step_base) {
#pragma unroll
      for (int ps = 0; ps < PASSES; ps++) {
        const int w_virt = ps * NWAVES + wave;
        const int kv_idx = min(step_base + w_virt * 4 + kg, last_kv);
        const uint16_t* kp = k_seq_base + (int64_t)kv_idx * p.k_stride0;
        const uint16_t* vp = v_seq_base + (int64_t)kv_idx * p.v_stride0;
        k0_cur[ps] = *reinterpret_cast<const v4i*>(kp + col * 8);
        k1_cur[ps] = *reinterpret_cast<const v2i*>(kp + 128 + col * 4);
        v_cur[ps] = *reinterpret_cast<const v4i*>(vp + col * 8);
      }
    };
    issue_kv16(kv_lo);

    for (int st = 0; st < n_steps; st++) {
      const int base_t = kv_lo + st * KV_STEP;
      if (st > 0) __syncthreads();
#pragma unroll
      for (int ps = 0; ps < PASSES; ps++) {
        const int w_virt = ps * NWAVES + wave;
        const int t_loc = w_virt * 4 + kg;
        sm.lp.k[t_loc][col] = k0_cur[ps];
        reinterpret_cast<v2i*>(&sm.lp.k[t_loc][16])[col] = k1_cur[ps];
        store_v_transposed(v_cur[ps], kg, col, sm.lp.v[w_virt]);
      }
      __syncthreads();

      if (st + 1 < n_steps) issue_kv16(base_t + KV_STEP);

      v4f acc_s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < J_K; j++) {
        const v4i kv = sm.lp.k[col][j * 4 + kg];
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(kv), s01(q_v[j]), acc_s, 0, 0, 0);
        acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(kv), s23(q_v[j]), acc_s, 0, 0, 0);
      }

      const bool tile_unmasked =
          (base_t + 15 < q_pos_start) && (q_pos_start + q_cnt - 1 <= base_t + sw) && (base_t + 15 < k_seq_len);
      const int base_pos = base_t + kg * 4;
      float w_max = -1e30f;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        bool ok = col_active;
        if (!tile_unmasked) {
          const int kv_pos = base_pos + r;
          ok = ok && (kv_pos < k_seq_len) && (kv_pos <= q_pos_c) && (q_pos_c <= kv_pos + sw);
        }
        const float sc = ok ? (acc_s[r] * sm_scale_log2) : -1e30f;
        acc_s[r] = sc;
        w_max = fmaxf(w_max, sc);
      }
      w_max = fmaxf(w_max, __shfl_xor(w_max, 16, 64));
      w_max = fmaxf(w_max, __shfl_xor(w_max, 32, 64));
      const float new_m = fmaxf(m_run, w_max);
      const float alpha = (m_run > -1e20f) ? fast_exp2f(m_run - new_m) : 0.f;
      float w_sum = 0.f;
      uint16_t p4[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float pf = (acc_s[r] > -1e20f && new_m > -1e20f) ? fast_exp2f(acc_s[r] - new_m) : 0.f;
        w_sum += pf;
        p4[r] = f2bf(pf);
      }
      w_sum += __shfl_xor(w_sum, 16, 64);
      w_sum += __shfl_xor(w_sum, 32, 64);
      l_run = l_run * alpha + w_sum;
      m_run = new_m;

      const v4s p_vec = *reinterpret_cast<const v4s*>(p4);
      const uint64_t* sv_ptr = sm.lp.v[kg];
#pragma unroll
      for (int d = 0; d < 8; d++) {
        if (st > 0) acc[d] *= alpha;
        const v4s v_vec = __builtin_bit_cast(v4s, sv_ptr[d * 16 + col]);
        acc[d] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v_vec, p_vec, acc[d], 0, 0, 0);
      }
    }
  }

  float inv_l;
  if (p.sinks) {
    const float sink_log2 = load_sink(p.sinks, qh, p.sink_bf16) * LOG2E;
    const float mg = fmaxf(m_run, sink_log2);
    const float w_att = (m_run > -1e20f) ? fast_exp2f(m_run - mg) : 0.f;
    const float tot_den = l_run * w_att + fast_exp2f(sink_log2 - mg);
    inv_l = (tot_den > 0.f) ? (w_att * fast_rcpf(tot_den)) : 0.f;
  } else {
    inv_l = (l_run > 0.f) ? fast_rcpf(l_run) : 0.f;
  }

  __syncthreads();
#pragma unroll
  for (int grp4 = 0; grp4 < 4; grp4++) {
    if ((col >> 2) == grp4) {
      uint16_t* dst = sm.epi.o[wave][col & 3];
#pragma unroll
      for (int d = 0; d < 8; d++) {
        uint16_t bf4[4];
#pragma unroll
        for (int r = 0; r < 4; r++) bf4[r] = f2bf(acc[d][r] * inv_l);
        *reinterpret_cast<uint64_t*>(dst + d * 16 + kg * 4) = *reinterpret_cast<const uint64_t*>(bf4);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const int q_local = grp4 * 4 + kg;
    if (q_local < q_cnt) {
      uint16_t* op = p.out + (int64_t)(q_seq_start + q_start + q_local) * p.out_stride0 + (size_t)qh * D_V;
      *reinterpret_cast<v4i*>(op + col * 8) = *reinterpret_cast<const v4i*>(&sm.epi.o[wave][kg][col * 8]);
    }
  }
}

}  // namespace mimo_verify_attn

extern "C" int mimo_verify_attn_params_size() { return (int)sizeof(mimo_verify_attn::Params); }

extern "C" int mimo_verify_attn_launch(const void* params_ptr, void* stream) {
  const auto& p_in = *reinterpret_cast<const mimo_verify_attn::Params*>(params_ptr);
  if (p_in.bs <= 0 || p_in.max_q_len <= 0 || p_in.max_q_len > 16) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int gqa = p_in.nq / p_in.nkv;

  if (p_in.d_qk == 128 && p_in.is_causal == 0) {
    // DFlash non-causal SWA-1024 draft attention (D=128, nq=16, nkv=2 -> gqa=8, q_len<=8)
    mimo_verify_attn::Params p = p_in;
    if (p.num_splits < 2 || p.num_splits > mimo_verify_attn::MAX_SPLITS) return -2;
    const bool fast_i32 = (p.qo_indptr != nullptr) && (p.kv_idx_i64 == 0) && (p.loc_i64 == 0);
    if (p.max_q_len <= 8 && gqa >= 8 && (p.nq % 8 == 0) && p.bs <= 64) {
      const bool can_fuse_1l = (p.done_cnt != nullptr) && (p.bs <= 4);
      if (p.bs == 1) {
        // 1-launch fused 2-wave T_PAR=32 (264 WGs, 4 WGs/CU) with last-split-reduces-in-place!
        p.num_splits = 33;
        const int n_qg = p.nq / 2;
        if (can_fuse_1l) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_dflash_2w_tpar32_stage1<true, true>),
                dim3(p.num_splits * n_qg), dim3(128), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_dflash_2w_tpar32_stage1<false, true>),
                dim3(p.num_splits * n_qg), dim3(128), 0, s, p);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_dflash_2w_tpar32_stage1<true, false>),
                dim3(p.num_splits * n_qg), dim3(128), 0, s, p);
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_coalesced_s2<5, 32, true, true>),
                dim3(p.bs, p.nq, p.max_q_len * 4), dim3(64), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_dflash_2w_tpar32_stage1<false, false>),
                dim3(p.num_splits * n_qg), dim3(128), 0, s, p);
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_coalesced_s2<5, 32, true, false>),
                dim3(p.bs, p.nq, p.max_q_len * 4), dim3(64), 0, s, p);
          }
        }
        return (int)hipGetLastError();
      } else if (p.bs <= 4) {
        // 1-launch fused 4-wave T_PAR=64 double-buffered `s_v` with last-split-reduces-in-place!
        p.num_splits = p.bs * 17;
        const int n_qg = p.nq / 2;
        if (can_fuse_1l) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_dflash_4w_tpar64_2buf_stage1<true, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_dflash_4w_tpar64_2buf_stage1<false, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_dflash_4w_tpar64_2buf_stage1<true, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_coalesced_s2<6, 64, true, true>),
                dim3(p.bs, p.nq, p.max_q_len * 2), dim3(64), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_dflash_4w_tpar64_2buf_stage1<false, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_coalesced_s2<6, 64, true, false>),
                dim3(p.bs, p.nq, p.max_q_len * 2), dim3(64), 0, s, p);
          }
        }
        return (int)hipGetLastError();
      } else if (p.bs <= 8) {
        // 32x32x8 T_PAR=128 (bs=5..8: 14.5 us graph / 21.1 us cold, faster than 4w 1xHBM at bs=8!)
        p.num_splits = p.bs * 9;
        const int n_qg = p.nq / 4;
        if (fast_i32) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<128, 4, 8, false, true>),
              dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<7, 128, 1, true>),
              dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<128, 4, 8, false, false>),
              dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<7, 128, 1, false>),
              dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
        }
        return (int)hipGetLastError();
      } else if (p.bs <= 32) {
        // 1D flat work-balanced pipelined 1x-HBM Stage 1 (4 waves, 8 KB LDS, NT-KV, bs=9..32!)
        p.num_splits = 304;
        if (fast_i32) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<128, 4, false, true>),
              dim3(p.num_splits, p.nq / 8), dim3(256), 0, s, p);
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<4, 128, 1, true>),
              dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<128, 4, false, false>),
              dim3(p.num_splits, p.nq / 8), dim3(256), 0, s, p);
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<4, 128, 1, false>),
              dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
        }
        return (int)hipGetLastError();
      } else {
        p.num_splits = p.nq >= 64 ? 128 : ((p.nq == 8) ? 608 : 304);
        if (p.max_q_len <= 4) {
          if (fast_i32) mimo_verify_attn::launch_large_dflash<4, true>(p, s);
          else mimo_verify_attn::launch_large_dflash<4, false>(p, s);
        } else {
          if (fast_i32) mimo_verify_attn::launch_large_dflash<8, true>(p, s);
          else mimo_verify_attn::launch_large_dflash<8, false>(p, s);
        }
        return (int)hipGetLastError();
      }
    } else if (p.max_q_len <= 16 && (p.nq % 4 == 0)) {
      const int max_safe_s = mimo_verify_attn::MAX_SPLITS / p.bs;
      if (p.bs <= 4 && p.num_splits < 68 && max_safe_s >= 68) p.num_splits = 68;
      hipLaunchKernelGGL(
          (mimo_verify_attn::mimo_verify_attn_split_stage1<1, 16, 128, 4, false>),
          dim3(p.bs, p.nq / 4, p.num_splits), dim3(256), 0, s, p);
      hipLaunchKernelGGL(
          mimo_verify_attn::mimo_verify_attn_split_stage2,
          dim3(p.bs, p.nq, p.max_q_len * 2), dim3(256), 0, s, p);
      return (int)hipGetLastError();
    } else {
      return -3;
    }
  }

  if (p_in.num_splits <= 1) {
    const bool fits_1pass = (p_in.sliding_window > 0 && p_in.sliding_window <= 128);
    if (fits_1pass) {
      const bool fast_i32 = (p_in.qo_indptr != nullptr) && (p_in.kv_idx_i64 == 0) && (p_in.loc_i64 == 0);
      const int kv_fp8 = p_in.kv_fp8;
      if (p_in.bs == 1 && p_in.max_q_len >= 4) {
        // 11-wave VALU Split-D_V=64: 16*M*2 = 256 WGs at M=8 -> ~4.55 us/call (vs 7.05 us MFMA)!
        if (kv_fp8 == 0) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_swa_valu16<64, 11, 3, true, 0>),
                dim3(p_in.bs, p_in.nq, p_in.max_q_len * 2), dim3(704), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_swa_valu16<64, 11, 3, false, 0>),
                dim3(p_in.bs, p_in.nq, p_in.max_q_len * 2), dim3(704), 0, s, p_in);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_swa_valu16<64, 11, 3, true, 1>),
                dim3(p_in.bs, p_in.nq, p_in.max_q_len * 2), dim3(704), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_swa_valu16<64, 11, 3, false, 1>),
                dim3(p_in.bs, p_in.nq, p_in.max_q_len * 2), dim3(704), 0, s, p_in);
          }
        }
      } else if (p_in.bs <= 4 && p_in.max_q_len >= 2) {
        // 11-wave VALU D_V=128: 256..512 WGs at bs=2..4 -> ~4.98..6.44 us/call!
        if (kv_fp8 == 0) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_swa_valu16<128, 11, 3, true, 0>),
                dim3(p_in.bs, p_in.nq, p_in.max_q_len), dim3(704), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_swa_valu16<128, 11, 3, false, 0>),
                dim3(p_in.bs, p_in.nq, p_in.max_q_len), dim3(704), 0, s, p_in);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_swa_valu16<128, 11, 3, true, 1>),
                dim3(p_in.bs, p_in.nq, p_in.max_q_len), dim3(704), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_swa_valu16<128, 11, 3, false, 1>),
                dim3(p_in.bs, p_in.nq, p_in.max_q_len), dim3(704), 0, s, p_in);
          }
        }
      } else if (p_in.bs <= 4) {
        if (kv_fp8 == 0) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<1, 16, 32, 9, 0>),
              dim3(p_in.bs, p_in.nq, 4), dim3(576), 0, s, p_in);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<1, 16, 32, 9, 1>),
              dim3(p_in.bs, p_in.nq, 4), dim3(576), 0, s, p_in);
        }
      } else if (p_in.bs <= 9 || (p_in.bs <= 12 && (p_in.nq != 16 || p_in.max_q_len > 8))) {
        if (kv_fp8 == 0) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<1, 16, 64, 9, 0>),
              dim3(p_in.bs, p_in.nq, 2), dim3(576), 0, s, p_in);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<1, 16, 64, 9, 1>),
              dim3(p_in.bs, p_in.nq, 2), dim3(576), 0, s, p_in);
        }
      } else if (p_in.bs >= 16 && p_in.max_q_len <= 8 && p_in.nq % 8 == 0 &&
                 gqa % 8 == 0 && p_in.nq % p_in.nkv == 0 && p_in.d_qk == 192 &&
                 (kv_fp8 == 0 || kv_fp8 == 1) && p_in.is_causal) {
        if (p_in.max_q_len <= 4) mimo_verify_attn::launch_swa_gqa8<4>(p_in, s);
        else mimo_verify_attn::launch_swa_gqa8<8>(p_in, s);
      } else if (p_in.max_q_len <= 4 && gqa >= 4 && (p_in.nq % 4 == 0)) {
        if (kv_fp8 == 0) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<4, 4, 64, 9, 0>),
              dim3(p_in.bs, p_in.nq / 4, 2), dim3(576), 0, s, p_in);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<4, 4, 64, 9, 1>),
              dim3(p_in.bs, p_in.nq / 4, 2), dim3(576), 0, s, p_in);
        }
      } else if (p_in.max_q_len <= 8 && gqa >= 2 && (p_in.nq % 2 == 0)) {
        if (kv_fp8 == 0) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<2, 8, 64, 9, 0>),
              dim3(p_in.bs, p_in.nq / 2, 2), dim3(576), 0, s, p_in);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<2, 8, 64, 9, 1>),
              dim3(p_in.bs, p_in.nq / 2, 2), dim3(576), 0, s, p_in);
        }
      } else {
        if (kv_fp8 == 0) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<1, 16, 64, 9, 0>),
              dim3(p_in.bs, p_in.nq, 2), dim3(576), 0, s, p_in);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_swa_1pass_dv<1, 16, 64, 9, 1>),
              dim3(p_in.bs, p_in.nq, 2), dim3(576), 0, s, p_in);
        }
      }
    } else {
      if (p_in.bs > 4 && p_in.max_q_len <= 4 && gqa >= 4 && (p_in.nq % 4 == 0)) {
        hipLaunchKernelGGL(
            (mimo_verify_attn::mimo_verify_attn_swa_general<4, 4, 9>),
            dim3(p_in.bs, p_in.nq / 4), dim3(576), 0, s, p_in);
      } else if (p_in.bs > 8 && p_in.max_q_len <= 8 && gqa >= 2 && (p_in.nq % 2 == 0)) {
        hipLaunchKernelGGL(
            (mimo_verify_attn::mimo_verify_attn_swa_general<2, 8, 9>),
            dim3(p_in.bs, p_in.nq / 2), dim3(576), 0, s, p_in);
      } else {
        hipLaunchKernelGGL(
            (mimo_verify_attn::mimo_verify_attn_swa_general<1, 16, 9>),
            dim3(p_in.bs, p_in.nq), dim3(576), 0, s, p_in);
      }
    }
  } else {
    if (p_in.nq % 4 != 0 || p_in.num_splits > mimo_verify_attn::MAX_SPLITS) return -2;
    if (p_in.max_q_len == 1 && (p_in.d_qk == 128 || p_in.d_qk == 192) && gqa >= 1 && gqa <= 16 && p_in.bs <= 64) {
      const bool fast_i32 = (p_in.kv_idx_i64 == 0) && (p_in.append_extend_kv == 0) && (p_in.sliding_window <= 0);
      const int kv_fp8 = p_in.kv_fp8;
      const bool can_fuse_q1 = (kv_fp8 == 0) && (p_in.bs <= 4) && (p_in.done_cnt != nullptr);
      if (can_fuse_q1) {
        if (p_in.d_qk == 128) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<128, true, true, 0, true>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<128, true, false, 0, true>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<192, true, true, 0, true>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<192, true, false, 0, true>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          }
        }
        return (int)hipGetLastError();
      }
      if (kv_fp8 == 0) {
        if (p_in.d_qk == 128) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<128, true, true, 0, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<128, true, false, 0, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<192, true, true, 0, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<192, true, false, 0, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          }
        }
      } else if (kv_fp8 == 1) {
        if (p_in.d_qk == 128) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<128, true, true, 1, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<128, true, false, 1, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<192, true, true, 1, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<192, true, false, 1, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          }
        }
      } else if (kv_fp8 == 2) {
        if (p_in.d_qk == 128) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<128, true, true, 2, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<128, true, false, 2, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<192, true, true, 2, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q1_stage1<192, true, false, 2, false>),
                dim3(p_in.num_splits, p_in.nkv), dim3(256), 0, s, p_in);
          }
        }
      } else {
        return -4;
      }
      hipLaunchKernelGGL(
          mimo_verify_attn::mimo_verify_attn_gqa_q1_stage2,
          dim3(p_in.bs, p_in.nq, 2), dim3(256), 0, s, p_in);
      return (int)hipGetLastError();
    } else if (p_in.kv_fp8 == 0 && p_in.max_q_len <= 4 && p_in.bs < 16 && p_in.bs > 4 && gqa >= 16 && (p_in.nq % 16 == 0)) {
      hipLaunchKernelGGL(
          (mimo_verify_attn::mimo_verify_attn_split_stage1<4, 4, 192, 4, true>),
          dim3(p_in.bs, p_in.nq / 16, p_in.num_splits), dim3(256), 0, s, p_in);
    } else if (p_in.max_q_len <= 8 && gqa >= 16 && (p_in.nq % 16 == 0) && p_in.bs <= 64) {
      mimo_verify_attn::Params p = p_in;
      const bool fast_i32 = (p.qo_indptr != nullptr) && (p.kv_idx_i64 == 0) && (p.loc_i64 == 0);
      const int kv_fp8 = p.kv_fp8;
      if (p.bs == 1) {
        // Dedicated BS=1 32x32x8 T_PAR=128: 1-launch fused Stage 1+2 for BF16 KV!
        p.num_splits = 152;
        const int n_qg = p.nq / 4;
        if ((kv_fp8 == 0 || kv_fp8 == 1) && p.done_cnt != nullptr) {
          if (kv_fp8 == 0) {
            if (fast_i32) {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, true, 0, true>),
                  dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
            } else {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, false, 0, true>),
                  dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
            }
          } else {
            if (fast_i32) {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, true, 1, true>),
                  dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
            } else {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, false, 1, true>),
                  dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
            }
          }
          return (int)hipGetLastError();
        }
        if (kv_fp8 == 0) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, true, 0, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, false, 0, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        } else if (kv_fp8 == 1) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, true, 1, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, false, 1, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        } else if (kv_fp8 == 2) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, true, 2, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, false, 2, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        } else {
          return -4;
        }
        if (fast_i32) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_coalesced_s2<7, 32, false, true>),
              dim3(1, p.nq, p.max_q_len * 4), dim3(64), 0, s, p);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_coalesced_s2<7, 32, false, false>),
              dim3(1, p.nq, p.max_q_len * 4), dim3(64), 0, s, p);
        }
        return (int)hipGetLastError();
      } else if (p.bs <= 4 && (kv_fp8 == 0 || kv_fp8 == 1) && p.done_cnt != nullptr) {
        // 1-launch fused 32x32x8 T_PAR=128 dynamic-packed Stage 1+2 for bs=2..4 BF16 or FP8 KV!
        p.num_splits = 152;
        const int n_qg = p.nq / 4;
        if (kv_fp8 == 0) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, true, 0, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, false, 0, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, true, 1, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, false, 1, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        }
        return (int)hipGetLastError();
      } else if (p.bs <= 3) {
        // 32x32x8 T_PAR=128 1D dynamic-packed Stage 1 + 4-wave DV=64 Stage 2 (bs=2..3)
        p.num_splits = 152;
        const int n_qg = p.nq / 4;
        if (kv_fp8 == 0) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, true, 0, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, false, 0, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        } else if (kv_fp8 == 1) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, true, 1, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, false, 1, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        } else if (kv_fp8 == 2) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, true, 2, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, false, 2, false>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        } else {
          return -4;
        }
        if (fast_i32) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<7, 64, 4, true>),
              dim3(p.bs, p.nq, p.max_q_len * 2), dim3(256), 0, s, p);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<7, 64, 4, false>),
              dim3(p.bs, p.nq, p.max_q_len * 2), dim3(256), 0, s, p);
        }
        return (int)hipGetLastError();
      } else {
        if (p.bs >= 16 && p.max_q_len <= 4) {
          // High-Batch Q=2..4: 4-wave 16x16x16 1x-HBM (115 VGPRs, 10.5 KB LDS -> 4 WGs/CU = 16 waves/CU, HALF FLOPs!)
          p.num_splits = p.nq >= 64 ? 152 : 608;
          if (kv_fp8 == 0) {
            if (fast_i32) {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 4, true, true, 0, 4>),
                  dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
            } else {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 4, true, false, 0, 4>),
                  dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
            }
          } else if (kv_fp8 == 1) {
            if (fast_i32) {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 4, true, true, 1, 4>),
                  dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
            } else {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 4, true, false, 1, 4>),
                  dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
            }
          } else if (kv_fp8 == 2) {
            if (fast_i32) {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 4, true, true, 2, 4>),
                  dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
            } else {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 4, true, false, 2, 4>),
                  dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
            }
          } else {
            return -4;
          }
          if (p.nq >= 64) {
            hipLaunchKernelGGL((mimo_verify_attn::dp4_flat_reduce<4>),
                               dim3(p.bs, p.nq / 16, p.max_q_len), dim3(256), 0, s, p);
          } else if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<4, 128, 1, true>),
                dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<4, 128, 1, false>),
                dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
          }
          return (int)hipGetLastError();
        }
        if (p.bs >= 16) {
          // High-Batch Q=5..8: 4-wave 32x32x8 1x-HBM Stage 1 (608 WGs = 2 WGs/CU, DPP V-transpose, skip-alpha!)
          p.num_splits = p.nq >= 64 ? 152 : 608;
          {
            if (kv_fp8 == 0) {
              if (fast_i32) {
                hipLaunchKernelGGL(
                    (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, true, 0>),
                    dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
              } else {
                hipLaunchKernelGGL(
                    (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, false, 0>),
                    dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
              }
            } else if (kv_fp8 == 1) {
              if (fast_i32) {
                hipLaunchKernelGGL(
                    (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, true, 1>),
                    dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
              } else {
                hipLaunchKernelGGL(
                    (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, false, 1>),
                    dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
              }
            } else if (kv_fp8 == 2) {
              if (fast_i32) {
                hipLaunchKernelGGL(
                    (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, true, 2>),
                    dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
              } else {
                hipLaunchKernelGGL(
                    (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, false, 2>),
                    dim3(p.num_splits, p.nq / 16), dim3(256), 0, s, p);
              }
            } else {
              return -4;
            }
          }
        } else {
          // 1D flat work-balanced pipelined 1x-HBM Stage 1 (8 waves, 32 tok/step, 20 KB LDS, NT-KV, bs=4..15!)
          p.num_splits = 304;
          if (kv_fp8 == 0) {
            if (fast_i32) {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 8, true, true, 0>),
                  dim3(p.num_splits, p.nq / 16), dim3(512), 0, s, p);
            } else {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 8, true, false, 0>),
                  dim3(p.num_splits, p.nq / 16), dim3(512), 0, s, p);
            }
          } else if (kv_fp8 == 1) {
            if (fast_i32) {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 8, true, true, 1>),
                  dim3(p.num_splits, p.nq / 16), dim3(512), 0, s, p);
            } else {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 8, true, false, 1>),
                  dim3(p.num_splits, p.nq / 16), dim3(512), 0, s, p);
            }
          } else if (kv_fp8 == 2) {
            if (fast_i32) {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 8, true, true, 2>),
                  dim3(p.num_splits, p.nq / 16), dim3(512), 0, s, p);
            } else {
              hipLaunchKernelGGL(
                  (mimo_verify_attn::mimo_verify_attn_flat_pipe_1xhbm_stage1<192, 8, true, false, 2>),
                  dim3(p.num_splits, p.nq / 16), dim3(512), 0, s, p);
            }
          } else {
            return -4;
          }
        }
        if (fast_i32) {
          if (p.bs <= 8) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<5, 64, 2, true>),
                dim3(p.bs, p.nq, p.max_q_len * 2), dim3(128), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<5, 128, 1, true>),
                dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
          }
        } else {
          if (p.bs <= 8) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<5, 64, 2, false>),
                dim3(p.bs, p.nq, p.max_q_len * 2), dim3(128), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<5, 128, 1, false>),
                dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
          }
        }
        return (int)hipGetLastError();
      }
    } else if (p_in.max_q_len <= 8 && gqa >= 8 && (p_in.nq % 8 == 0) && p_in.bs <= 64) {
      // TP8 (nq=8, nkv=1, gqa=8):
      //   - bs=1..4 BF16 KV with done_cnt: 1-launch fused 32x32x8 T_PAR=128 Stage 1+2!
      //   - bs=5..64 (or FP8 KV / no done_cnt): 1x-HBM flat_32x32_1xhbm_stage1<GQA_H=8> (NWAVES=2, 4 WGs/CU)
      //     or flat_pipe_1xhbm_stage1<192, 4, Q_STRIDE=8> + flat_q8_stage2!
      mimo_verify_attn::Params p = p_in;
      const bool fast_i32 = (p.qo_indptr != nullptr) && (p.kv_idx_i64 == 0) && (p.loc_i64 == 0);
      const int kv_fp8 = p.kv_fp8;
      if (p.bs <= 4 && kv_fp8 == 0 && p.done_cnt != nullptr) {
        p.num_splits = 152;
        const int n_qg = p.nq / 4;
        if (p.bs == 1) {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, true, 0, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_bs1_stage1<192, 4, 8, true, false, 0, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        } else {
          if (fast_i32) {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, true, 0, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          } else {
            hipLaunchKernelGGL(
                (mimo_verify_attn::mimo_verify_attn_gqa_q8_32x32_stage1<192, 4, 8, true, false, 0, true>),
                dim3(p.num_splits * n_qg), dim3(256), 0, s, p);
          }
        }
        return (int)hipGetLastError();
      }
      // High-batch / FP8 KV TP8 (gqa=8, nq%8==0):
      //   2-wave 32x32x8 1x-HBM Stage 1 (`flat_32x32_1xhbm_stage1<8, ..., GQA_H=8>`):
      //   2 waves x 4 heads/wave = 8 heads = 1 KV head (100% 1x-HBM!), zero-waitcnt DPP V-transpose, skip-alpha!
      //   608 splits = 2 WGs/CU across all 304 CUs (best latency at bs=5..64 across kv=1024..8192!).
      p.num_splits = 608;
      if (kv_fp8 == 0) {
        if (fast_i32) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, true, 0, 8>),
              dim3(p.num_splits, p.nq / 8), dim3(128), 0, s, p);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, false, 0, 8>),
              dim3(p.num_splits, p.nq / 8), dim3(128), 0, s, p);
        }
      } else if (kv_fp8 == 1) {
        if (fast_i32) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, true, 1, 8>),
              dim3(p.num_splits, p.nq / 8), dim3(128), 0, s, p);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, false, 1, 8>),
              dim3(p.num_splits, p.nq / 8), dim3(128), 0, s, p);
        }
      } else if (kv_fp8 == 2) {
        if (fast_i32) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, true, 2, 8>),
              dim3(p.num_splits, p.nq / 8), dim3(128), 0, s, p);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_32x32_1xhbm_stage1<8, true, false, 2, 8>),
              dim3(p.num_splits, p.nq / 8), dim3(128), 0, s, p);
        }
      } else {
        return -4;
      }
      if (fast_i32) {
        if (p.bs <= 8) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<5, 64, 2, true>),
              dim3(p.bs, p.nq, p.max_q_len * 2), dim3(128), 0, s, p);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<5, 128, 1, true>),
              dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
        }
      } else {
        if (p.bs <= 8) {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<5, 64, 2, false>),
              dim3(p.bs, p.nq, p.max_q_len * 2), dim3(128), 0, s, p);
        } else {
          hipLaunchKernelGGL(
              (mimo_verify_attn::mimo_verify_attn_flat_q8_stage2<5, 128, 1, false>),
              dim3(p.bs, p.nq, p.max_q_len), dim3(64), 0, s, p);
        }
      }
      return (int)hipGetLastError();
    } else {
      hipLaunchKernelGGL(
          (mimo_verify_attn::mimo_verify_attn_split_stage1<1, 16, 192, 4, true>),
          dim3(p_in.bs, p_in.nq / 4, p_in.num_splits), dim3(256), 0, s, p_in);
    }
    hipLaunchKernelGGL(
        mimo_verify_attn::mimo_verify_attn_split_stage2,
        dim3(p_in.bs, p_in.nq, p_in.max_q_len * 2), dim3(256), 0, s, p_in);
  }
  return (int)hipGetLastError();
}

extern "C" int mimo_swa128_prefill_params_size() { return (int)sizeof(mimo_verify_attn::SwaPrefillParams); }

extern "C" int mimo_swa128_prefill_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_verify_attn::SwaPrefillParams*>(params_ptr);
  if (p.bs <= 0 || p.max_seqlen_q <= 0 || p.nq <= 0 || p.nkv <= 0 || (p.nq % p.nkv != 0)) return -1;
  const int gqa = p.nq / p.nkv;
  if (gqa < 2) return -2;
  hipStream_t s = (hipStream_t)stream;
  const bool fast_i32 = (p.cu_i64 == 0);
  const int q_tiles32 = (p.max_seqlen_q + 31) >> 5;
  const int q_tiles16 = (p.max_seqlen_q + 15) >> 4;
  const int wgs_32x4 = q_tiles32 * p.bs * (p.nq / 4);

  // Dispatch:
  //  - small M (wgs_32x4 < 256, e.g. L=512 bs=1): Q_BLK=16 H_PER_WG=2 (256 WGs -> saturates CUs!)
  //  - all saturated shapes (L=512 bs=4, L=2048..8192 bs=1..16): Q_BLK=32 H_PER_WG=4 (32x32x8, 5 KV tiles, 4x KV reuse!)
  if (wgs_32x4 < 256 && (p.nq % 2 == 0)) {
    if (fast_i32) {
      hipLaunchKernelGGL(
          (mimo_verify_attn::mimo_swa128_prefill_q16_kernel<2, true>),
          dim3(q_tiles16, p.bs, p.nq / 2), dim3(128), 0, s, p);
    } else {
      hipLaunchKernelGGL(
          (mimo_verify_attn::mimo_swa128_prefill_q16_kernel<2, false>),
          dim3(q_tiles16, p.bs, p.nq / 2), dim3(128), 0, s, p);
    }
  } else if (gqa >= 4 && (p.nq % 4 == 0)) {
    if (fast_i32) {
      hipLaunchKernelGGL(
          (mimo_verify_attn::mimo_swa128_prefill_kernel<4, true>),
          dim3(q_tiles32, p.bs, p.nq / 4), dim3(256), 0, s, p);
    } else {
      hipLaunchKernelGGL(
          (mimo_verify_attn::mimo_swa128_prefill_kernel<4, false>),
          dim3(q_tiles32, p.bs, p.nq / 4), dim3(256), 0, s, p);
    }
  } else if (p.nq % 2 == 0) {
    if (fast_i32) {
      hipLaunchKernelGGL(
          (mimo_verify_attn::mimo_swa128_prefill_kernel<2, true>),
          dim3(q_tiles32, p.bs, p.nq / 2), dim3(128), 0, s, p);
    } else {
      hipLaunchKernelGGL(
          (mimo_verify_attn::mimo_swa128_prefill_kernel<2, false>),
          dim3(q_tiles32, p.bs, p.nq / 2), dim3(128), 0, s, p);
    }
  } else {
    return -3;
  }
  return (int)hipGetLastError();
}
