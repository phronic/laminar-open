// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash-1017 Furnace Megakernel:
// Fused multi-step DSpark Markov Draft Sampler + direct xGMI 8-byte TP All-Gather on gfx942.
//
// Runs all gamma (1..8) Markov draft steps inside a SINGLE persistent 256-WG x 512-thread kernel:
//   1. Gather markov_w1[prev_tok] -> LDS latent [bs, 128] BF16
//   2. BF16 MFMA 16x16x16 GEMM/GEMV against packed markov_w2_local [width, 128] -> BF16 bias
//      - A = w2 (M=16 vocab), B = latent (N=16 batch) so each lane (kg, c) directly owns
//        batch row `c` and 4 consecutive vocab tokens `v0..v0+3` = ONE exact Philox quad!
//   3. Add base_logits[row, step, v] in FP32 (+ optional vectorized store to logits_out)
//   4. Optional exact Philox4x32-10 Gumbel-max noise for rows with temperature != 0
//   5. Exact argmax + NaN priority + lowest global-index tie-break via 64-bit monotonic encoding:
//      `key_u64 = (ord_f32(val) << 32) | ~global_idx` -> single unsigned 64-bit max!
//   6. Zero-atomic persistent WG0 barrier (256 WGs -> 16 cache-line flag poll by WG0 in parallel)
//      + direct xGMI 8-byte/row TP4/TP8 All-Gather across peer IPC buffers (or skip_ar)
//   7. Write draft_tokens[row * gamma + step] (+ optional verify_ids_out), broadcast next tokens
//      to 8 XCD-striped ready cache lines, and loop immediately to step + 1.
//   8. Advance noise offset (if inc_offset != 0) and persistent epoch counter.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#ifndef DSV41_MARKOV_STANDALONE
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_tp.cuh"
#endif
#include "megakernel_tile_guard.cuh"

#ifndef FURNACE_TILE_TP
#define FURNACE_TILE_TP 4
#endif

namespace dsv41_markov_draft {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "dsv41_markov_draft requires TP4 or TP8");

constexpr int MAX_BS = 16;
constexpr int MAX_GAMMA = 8;
constexpr int RANK_DIM = 256;
constexpr int N_K32 = RANK_DIM / 32;  // 8 k32 chunks (256 BF16 = 512 B/row)
constexpr int GRID_WGS = 304;
constexpr int BLOCK_THREADS = 512;
constexpr int NUM_WAVES = BLOCK_THREADS / 64;  // 8 waves/WG -> 2432 waves total (100% of 304 CUs!)
constexpr int NO_INDEX = 2147483647;
constexpr float UNIFORM_SCALE = 2.3283064365386963e-10f;  // 2^-32

enum { A_SC1 = 16, A_SYS = 17, A_W = 18 };

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

// IPC layout: 8-slot ring buffer by (epoch & 7), per-step, per-peer 64-bit encoded Cand + 64B flag.
// Eliminates cross-GPU IPC overwrite races when fast GPUs lead by >= 2 steps!
// Payload per (step, peer): MAX_BS * 8 bytes (u64 top1 Cand per row) at +0..+127
// Flag per (step, peer): 64 bytes (single u32 epoch) at +128..+191
// Margin/top2 payload per (step, peer): MAX_BS * 4 bytes (u32 ord_f32 of 2nd-best logit per row) at +192..+255
// Total per peer per step: STILL 256 B! Zero IPC buffer growth!
constexpr int IPC_PAYLOAD_BYTES = MAX_BS * 16;        // 256 B (supports up to 16 cols x Top-2 = 256B for bs<=8 K2 tree!)
constexpr int IPC_FLAG_OFF      = IPC_PAYLOAD_BYTES;  // 256 B
constexpr int IPC_TOP2_OFF      = 320;                // 320..383 (64 B = 16 x u32 ord_f32!)
constexpr int IPC_PEER_STRIDE   = 384;                // 384 B (64B-aligned!)
constexpr int IPC_STEP_STRIDE   = TP * IPC_PEER_STRIDE;
constexpr int IPC_SLOT_BYTES    = MAX_GAMMA * IPC_STEP_STRIDE;
constexpr int IPC_SLOTS         = 8;
constexpr int IPC_SLOT_MASK     = IPC_SLOTS - 1;
constexpr size_t IPC_BYTES      = (size_t)IPC_SLOTS * (size_t)IPC_SLOT_BYTES;
// Local scratch layout:
//   part_buf: [2 (par), MAX_BS, GRID_WGS] uint64 (coalesced per-row reduction by WG0!)
//             = 2 * 16 * 304 * 8 = 77,824 B (19,456 u32)
//   flags:    [2 (par), MAX_GAMMA, FLG_STEP_STRIDE] uint32:
//             +0..+303    : wg_done_epoch[0..303] (zero-atomic! WG b writes epoch to +b)
//             +320..+335  : next_tok[0..15] (published by WG0)
//             +384..+511  : 8 XCD-striped step ready flags at +384 + xcd * 16 (64B stride!)
constexpr int FLG_STEP_STRIDE = 512;
constexpr int FLG_WG_DONE     = 0;
constexpr int FLG_NEXT_TOK    = 320;
constexpr int FLG_RDY_BASE    = 384;
constexpr int FLG_TOTAL_U32   = 2 * MAX_GAMMA * FLG_STEP_STRIDE;
// part_buf holds [2 (par), MAX_BS, GRID_WGS] x 16B = {top1_lo, top1_hi, top2_ord, epoch_or_pad}
// (for bs==1: [2, MAX_GAMMA, GRID_WGS] x 16B = 16*304*4 <= 32*304*4 -> same buffer!)
constexpr int PART_TOTAL_U32  = 2 * MAX_BS * GRID_WGS * 4;
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}

#define BLD(r, off, aux)  __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD2(r, off, aux) __builtin_amdgcn_raw_buffer_load_b64((r), (off), 0, (aux))
#define BLD1(r, off, aux) __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }

__device__ __forceinline__ float round_f32_to_bf16_f32(float f) {
  const uint32_t u = __float_as_uint(f);
  const uint32_t nan_res = (u & 0xffff0000u) | 0x00400000u;
  const uint32_t rne_res = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
  return __uint_as_float(((u & 0x7fffffffu) > 0x7f800000u) ? nan_res : rne_res);
}

__device__ __forceinline__ v4s s01(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s s23(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory"); }
__device__ __forceinline__ void inv_l1() { asm volatile("buffer_inv sc0" ::: "memory"); }

__device__ __attribute__((noinline, cold)) void trip_ctl(unsigned* ctl, unsigned line) {
  if (ctl) atomicAdd(ctl + 63, 1u);
  tile_guard::trip(tile_guard::DRAFT, line);
}

// ============================================================================
// Exact 64-bit monotonic candidate encoding (matches markov_sample.py:130-165):
//   - Invalid (no valid candidate): 0ull
//   - Valid (val, global_idx):
//       ord_val = 0xFFFFFFFFu           if val is NaN  (beats all finite & +Inf!)
//               = 0x80000000u           if val == ±0.0 (canonicalized)
//               = ~u                    if val < 0     (-Inf -> 0x007FFFFF > 0)
//               = u | 0x80000000u       if val > 0     (+Inf -> 0xFF800000 < NaN)
//       enc = ((uint64_t)ord_val << 32) | (uint32_t)(~global_idx)
//   Then `a > b` (single unsigned 64-bit max!) is 100% IDENTICAL to:
//     valid beats invalid; NaN beats finite; larger value wins; lowest global_idx breaks ties!
// ============================================================================
__device__ __forceinline__ uint64_t encode_cand(float val, int global_idx) {
  const uint32_t u = __float_as_uint(val);
  const uint32_t abs_u = u & 0x7fffffffu;
  const uint32_t signed_ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  const uint32_t non_nan_ord = (abs_u == 0u) ? 0x80000000u : signed_ord;
  const uint32_t ord = (abs_u > 0x7f800000u) ? 0xffffffffu : non_nan_ord;
  return ((uint64_t)ord << 32) | (uint32_t)(~global_idx);
}

__device__ __forceinline__ int decode_cand_idx(uint64_t enc) {
  return (enc == 0ull) ? NO_INDEX : (int)(~(uint32_t)(enc & 0xffffffffull));
}

__device__ __forceinline__ float decode_ord_f32(uint32_t ord) {
  if (ord == 0u) return -1e30f;
  if (ord == 0xffffffffu) return 0.f;
  if (ord == 0x80000000u) return 0.f;
  const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
  return __uint_as_float(u);
}

__device__ __forceinline__ void top2_update(uint64_t& b1, uint32_t& b2, uint64_t c) {
  const uint32_t ord = (uint32_t)(c >> 32);
  if (c > b1) {
    b2 = max(b2, (uint32_t)(b1 >> 32));
    b1 = c;
  } else if (ord > b2) {
    b2 = ord;
  }
}

__device__ __forceinline__ void top2_merge(uint64_t& b1, uint32_t& b2, uint64_t c1, uint32_t c2) {
  if (c1 == b1) {
    b2 = max(b2, c2);
  } else if (c1 > b1) {
    b2 = max((uint32_t)(b1 >> 32), c2);
    b1 = c1;
  } else {
    b2 = max(b2, (uint32_t)(c1 >> 32));
  }
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
  const uint32_t lo = (uint32_t)__shfl_xor((int)(uint32_t)v, mask);
  const uint32_t hi = (uint32_t)__shfl_xor((int)(uint32_t)(v >> 32), mask);
  return ((uint64_t)hi << 32) | lo;
}

__device__ __forceinline__ uint64_t wave_max_u64(uint64_t v) {
  v = max(v, shfl_xor_u64(v, 1));
  v = max(v, shfl_xor_u64(v, 2));
  v = max(v, shfl_xor_u64(v, 4));
  v = max(v, shfl_xor_u64(v, 8));
  v = max(v, shfl_xor_u64(v, 16));
  v = max(v, shfl_xor_u64(v, 32));
  return v;
}

__device__ __forceinline__ void wave_top2_u64(uint64_t& b1, uint32_t& b2) {
#pragma unroll
  for (int m = 1; m <= 32; m <<= 1) {
    const uint64_t o1 = shfl_xor_u64(b1, m);
    const uint32_t o2 = (uint32_t)__shfl_xor((int)b2, m);
    top2_merge(b1, b2, o1, o2);
  }
}

// ============================================================================
// Top-4 candidate helpers for GPU-resident K=2 Parallel-Beam Markov Speculative Tree
// ============================================================================
struct Top4Cand {
  uint64_t v[4];
};

__device__ __forceinline__ void top4_insert(Top4Cand& t, uint64_t c) {
  if (c <= t.v[3]) return;
  if (c == t.v[0] || c == t.v[1] || c == t.v[2]) return;
  const uint64_t a0 = t.v[0], a1 = t.v[1], a2 = t.v[2];
  const bool g0 = (c > a0), g1 = (c > a1), g2 = (c > a2);
  t.v[0] = g0 ? c : a0;
  t.v[1] = g0 ? a0 : (g1 ? c : a1);
  t.v[2] = g1 ? a1 : (g2 ? c : a2);
  t.v[3] = g2 ? a2 : c;
}

__device__ __forceinline__ void top4_merge(Top4Cand& a, const Top4Cand& b) {
  // Inputs are descending and come from disjoint vocab ranges (only the
  // zero sentinel can repeat). Keep the upper half of their bitonic merge.
  const uint64_t x0 = max(a.v[0], b.v[3]), x1 = max(a.v[1], b.v[2]);
  const uint64_t x2 = max(a.v[2], b.v[1]), x3 = max(a.v[3], b.v[0]);
  const uint64_t h0 = max(x0, x2), h1 = max(x1, x3);
  const uint64_t l0 = min(x0, x2), l1 = min(x1, x3);
  a = {{max(h0, h1), min(h0, h1), max(l0, l1), min(l0, l1)}};
}

__device__ __forceinline__ Top4Cand shfl_xor_top4(const Top4Cand& t, int mask) {
  Top4Cand r;
  r.v[0] = shfl_xor_u64(t.v[0], mask);
  r.v[1] = shfl_xor_u64(t.v[1], mask);
  r.v[2] = shfl_xor_u64(t.v[2], mask);
  r.v[3] = shfl_xor_u64(t.v[3], mask);
  return r;
}

__device__ __forceinline__ void wave_top4_u64(Top4Cand& t) {
#pragma unroll
  for (int m = 1; m <= 32; m <<= 1) {
    top4_merge(t, shfl_xor_top4(t, m));
  }
}
// ============================================================================
// Exact Philox4x32-10 matching Triton tl.philox & markov_sample.py:_philox
// ============================================================================
struct Philox4 {
  uint32_t w0, w1, w2, w3;
};

__device__ __forceinline__ float fast_neg_log1pf_neg(float u) {
  // Exact to ~1 ULP across all u in [0.5*2^-32, 1 - 0.5*2^-32] using hardware v_log_f32!
  // Small u (< 2^-5): degree-5 Taylor series has rel err < 5e-9 (exact FP32).
  constexpr float LN2 = 0.69314718055994530942f;
  if (u < 0.03125f) {
    return u * fmaf(u, fmaf(u, fmaf(u, fmaf(u, 0.2f, 0.25f), 0.33333334f), 0.5f), 1.0f);
  }
  return -__builtin_amdgcn_logf(1.0f - u) * LN2;
}

__device__ __forceinline__ float gumbel_key_from_word(float value, float inv_temp, uint32_t word) {
  constexpr float LN2 = 0.69314718055994530942f;
  const float uniform = ((float)word + 0.5f) * UNIFORM_SCALE;
  const float exp_noise = fast_neg_log1pf_neg(uniform);
  return fmaf(value, inv_temp, -__builtin_amdgcn_logf(exp_noise) * LN2);
}

__device__ __forceinline__ uint64_t gumbel_quad_best(
    float v0_val, float v1_val, float v2_val, float v3_val,
    float temp,
    uint64_t key,
    uint32_t quad,
    uint32_t row,
    uint32_t step,
    uint32_t offset_u32,
    int v0,
    int width,
    int vocab_start,
    uint64_t best) {
  uint32_t k0 = (uint32_t)(key & 0xffffffffull);
  uint32_t k1 = (uint32_t)(key >> 32);
  uint32_t c0 = quad, c1 = row, c2 = step, c3 = offset_u32;
#pragma unroll
  for (int r = 0; r < 10; r++) {
    const uint32_t lo_a = c0 * 0xD2511F53u;
    const uint32_t hi_a = __umulhi(c0, 0xD2511F53u);
    const uint32_t lo_b = c2 * 0xCD9E8D57u;
    const uint32_t hi_b = __umulhi(c2, 0xCD9E8D57u);
    c0 = hi_b ^ c1 ^ k0;
    c1 = lo_b;
    c2 = hi_a ^ c3 ^ k1;
    c3 = lo_a;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  const float inv_temp = 1.0f / temp;
  if (v0 + 4 <= width) {
    best = max(best, encode_cand(gumbel_key_from_word(v0_val, inv_temp, c0), v0 + 0 + vocab_start));
    best = max(best, encode_cand(gumbel_key_from_word(v1_val, inv_temp, c1), v0 + 1 + vocab_start));
    best = max(best, encode_cand(gumbel_key_from_word(v2_val, inv_temp, c2), v0 + 2 + vocab_start));
    best = max(best, encode_cand(gumbel_key_from_word(v3_val, inv_temp, c3), v0 + 3 + vocab_start));
  } else {
    const float vals[4] = {v0_val, v1_val, v2_val, v3_val};
    const uint32_t pw[4] = {c0, c1, c2, c3};
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int v = v0 + r;
      if (v < width) {
        best = max(best, encode_cand(gumbel_key_from_word(vals[r], inv_temp, pw[r]), v + vocab_start));
      }
    }
  }
  return best;
}

// ============================================================================
// Parameter struct
// ============================================================================
struct MarkovDraftParams {
  uint8_t* ipc[TP];            // peer IPC buffers (IPC_BYTES each)
  const void* base_logits;     // [bs, gamma, padded_width] BF16 or FP32
  const int64_t* anchor_tokens;// [bs] int64
  const uint16_t* markov_w1;   // [vocab_size, 128] BF16
  const uint16_t* markov_w2;   // packed [n_tiles16, 4(k32), 4(kg), 16(n), 2(k16), 4(k4)] BF16
  const float* temperatures;   // optional [bs] FP32 (nullptr if greedy_draft)
  int64_t* offset_ptr;         // optional [1] int64 (Philox offset; incremented if inc_offset)
  int64_t* draft_tokens_out;   // [bs * gamma] int64
  float* logits_out;           // optional [bs, gamma, padded_width] FP32
  int64_t* verify_ids_out;     // optional [bs, gamma + 1] int64
  uint32_t* part_buf;          // [2, MAX_BS, GRID_WGS, 2] uint32 local WG reduction scratch
  unsigned* flags;             // [2, MAX_GAMMA, FLG_STEP_STRIDE] uint32 step sync flags
  unsigned* ctl;               // [64]: ctl[0]=epoch (init 1), ctl[63]=trips
  uint64_t philox_key;         // 64-bit Philox key
  int bs;                      // 1..16
  int gamma;                   // 1..8
  int vocab_start;             // global start index of this rank's shard (multiple of 4)
  int width;                   // valid vocab cols in this rank's shard (e.g. 32320)
  int padded_width;            // padded cols in base_logits / logits_out (>= width)
  int base_is_fp32;            // 1 if base_logits is FP32, 0 if BF16
  int has_sampled_rows;        // 1 if temperatures may have nonzero rows, 0 for pure greedy
  int inc_offset;              // 1 to increment offset_ptr[0] += 1 at end
  int rank;                    // 0..tp-1
  int tp;                      // 1, 4, or 8
  int skip_ar;                 // 1 to skip xGMI all-gather (single-GPU / TP=1)
};

// ============================================================================
// WG0 reduction + xGMI All-Gather + token broadcast helper (noinline -> 0 SGPR spills!)
// ============================================================================
__device__ __forceinline__ void wg0_reduce_and_xgmi(
    const MarkovDraftParams* __restrict__ pp,
    int step,
    unsigned epoch,
    int par,
    int active_wgs,
    int tid,
    int wave,
    int lane,
    uint64_t s_loc_win[MAX_BS],
    uint32_t s_loc_top2[MAX_BS],
    int s_prev[MAX_BS]) {
  const int bs = pp->bs;
  const int gamma = pp->gamma;
  const int tp = pp->tp;
  const int rank = pp->rank;
  const bool do_ar = (pp->skip_ar == 0 && tp > 1);
  const auto r_part = rsrc(pp->part_buf + (size_t)par * MAX_BS * GRID_WGS * 4);
  const auto r_flg = rsrc(pp->flags + (size_t)(par * MAX_GAMMA + step) * FLG_STEP_STRIDE);

  // 1. Threads 1..active_wgs-1 poll wg_done_epoch[1..active_wgs-1] in parallel!
  if (tid > 0 && tid < active_wgs) {
    const uint32_t foff = (uint32_t)((FLG_WG_DONE + tid) * 4);
    unsigned f = (unsigned)BLD1(r_flg, foff, A_SC1);
    for (int spin = 0; f != epoch; spin++) {
      if (spin > (1 << 22)) {
        trip_ctl(pp->ctl, __LINE__);
        break;
      }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      f = (unsigned)BLD1(r_flg, foff, A_SC1);
    }
  }
  bar();
  // 2. Parallel per-row top-2 reduction across 8 waves! (single b128 load per WG = same L2 traffic!)
  for (int r = wave; r < bs; r += NUM_WAVES) {
    uint64_t b1 = 0ull;
    uint32_t b2 = 0u;
    for (int g = lane; g < active_wgs; g += 64) {
      const v4i pk = BLD(r_part, (uint32_t)((r * GRID_WGS + g) * 16), A_SC1);
      const uint64_t v1 = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
      const uint32_t v2 = (uint32_t)pk.z;
      top2_merge(b1, b2, v1, v2);
    }
    wave_top2_u64(b1, b2);
    if (lane == 0) {
      s_loc_win[r] = b1;
      s_loc_top2[r] = b2;
    }
  }
  bar();

  // 3. Wave 0 handles direct xGMI All-Gather of {top1, top2} (remote-only, zero self-IPC!)
  //    + token outputs + optional exact margin float + XCD broadcast
  if (wave == 0) {
    uint64_t glob_win = (lane < bs) ? s_loc_win[lane] : 0ull;
    uint32_t glob_t2  = (lane < bs) ? s_loc_top2[lane] : 0u;

    if (do_ar) {
      const int ipc_slot = (int)(epoch & (unsigned)IPC_SLOT_MASK);
      const uint32_t base_off = (uint32_t)(
          ipc_slot * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + rank * IPC_PEER_STRIDE);
      if (lane < bs) {
        const v2i pk = {(int)(uint32_t)glob_win, (int)(uint32_t)(glob_win >> 32)};
#pragma nounroll
        for (int peer = 0; peer < tp; peer++) {
          if (peer != rank) {
            const auto rp = rsrc(pp->ipc[peer]);
            __builtin_amdgcn_raw_buffer_store_b64(pk, rp, base_off + (uint32_t)(lane * 8), 0, A_SYS);
            if (pp->verify_ids_out != nullptr) {
              __builtin_amdgcn_raw_buffer_store_b32((int)glob_t2, rp, base_off + (uint32_t)(IPC_TOP2_OFF + lane * 4), 0, A_SYS);
            }
          }
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

      if (lane == 0) {
        const uint32_t foff = base_off + (uint32_t)IPC_FLAG_OFF;
#pragma nounroll
        for (int peer = 0; peer < tp; peer++) {
          if (peer != rank) {
            __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(pp->ipc[peer]), foff, 0, A_SYS);
          }
        }
      }

      const auto r_self = rsrc(pp->ipc[rank]);
      if (lane < tp && lane != rank) {
        const uint32_t foff = (uint32_t)(
            ipc_slot * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + lane * IPC_PEER_STRIDE + IPC_FLAG_OFF);
        unsigned f = (unsigned)BLD1(r_self, foff, A_SYS);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) {
            trip_ctl(pp->ctl, __LINE__);
            break;
          }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(r_self, foff, A_SYS);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

      if (lane < bs) {
#pragma nounroll
        for (int src = 0; src < tp; src++) {
          if (src != rank) {
            const uint32_t pbase = (uint32_t)(
                ipc_slot * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + src * IPC_PEER_STRIDE);
            const v2i pk = BLD2(r_self, pbase + (uint32_t)(lane * 8), A_SYS);
            const uint64_t v1 = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
            const uint32_t v2 = (pp->verify_ids_out != nullptr)
                ? (uint32_t)BLD1(r_self, pbase + (uint32_t)(IPC_TOP2_OFF + lane * 4), A_SYS)
                : 0u;
            top2_merge(glob_win, glob_t2, v1, v2);
          }
        }
      }
    }

    if (lane < bs) {
      const int tok_i32 = decode_cand_idx(glob_win);
      const int64_t win_tok = (int64_t)tok_i32;
      pp->draft_tokens_out[(int64_t)lane * gamma + step] = win_tok;
      if (pp->verify_ids_out != nullptr) {
        const float m1 = decode_ord_f32((uint32_t)(glob_win >> 32));
        const float m2 = decode_ord_f32(glob_t2);
        reinterpret_cast<float*>(pp->verify_ids_out)[lane * gamma + step] = fmaxf(0.f, m1 - m2);
      }
      s_prev[lane] = tok_i32;
      if (step + 1 < gamma) {
        __builtin_amdgcn_raw_buffer_store_b32(
            tok_i32, r_flg, (uint32_t)((FLG_NEXT_TOK + lane) * 4), 0, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    if (step + 1 < gamma) {
      if (lane < 8) {
        __builtin_amdgcn_raw_buffer_store_b32(
            (int)epoch, r_flg, (uint32_t)((FLG_RDY_BASE + lane * 16) * 4), 0, A_SC1);
      }
    } else {
      if (lane == 0) {
        if (pp->inc_offset != 0 && pp->offset_ptr != nullptr) {
          pp->offset_ptr[0] = pp->offset_ptr[0] + 1;
        }
        __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(pp->ctl), 0, 0, A_SC1);
      }
    }
  }
}

// ============================================================================
// Ultra-fast bs == 1 WG0 fused b128 reduction + xGMI All-Gather + 64-bit (tok, epoch) broadcast!
// Each peer WG writes ONE b128 `{lo, hi, epoch, 0}` to `part_buf[par][step][bid]` (16B/WG).
// WG0 polls + loads payload in ONE b128 per thread -> 1 bar() total (vs 2 bar()s + 2 L2 round-trips!),
// then broadcasts `{win_tok, epoch}` in ONE b64 store to 8 XCD cache lines!
// ============================================================================
__device__ __forceinline__ int wg0_reduce_and_xgmi_bs1(
    const MarkovDraftParams* __restrict__ pp,
    int step,
    unsigned epoch,
    int par,
    int active_wgs,
    int tid,
    int wave,
    int lane,
    uint64_t wg0_best,
    uint32_t wg0_top2,
    uint64_t s_loc_win[MAX_BS],
    uint32_t s_loc_top2[MAX_BS]) {
  const int gamma = pp->gamma;
  const int tp = pp->tp;
  const int rank = pp->rank;
  const bool do_ar = (pp->skip_ar == 0 && tp > 1);
  const auto r_slot = rsrc(pp->part_buf + (size_t)(par * MAX_GAMMA + step) * GRID_WGS * 4);
  const auto r_flg = rsrc(pp->flags + (size_t)(par * MAX_GAMMA + step) * FLG_STEP_STRIDE);

  uint64_t b1 = (tid == 0) ? wg0_best : 0ull;
  uint32_t b2 = (tid == 0) ? wg0_top2 : 0u;
  if (tid > 0 && tid < active_wgs) {
    const uint32_t soff = (uint32_t)(tid * 16);
    v4i pk = BLD(r_slot, soff, A_SC1);
    for (int spin = 0; (unsigned)pk.z != epoch; spin++) {
      if (spin > (1 << 22)) {
        trip_ctl(pp->ctl, __LINE__);
        break;
      }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      pk = BLD(r_slot, soff, A_SC1);
    }
    b1 = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
    b2 = (uint32_t)pk.w;
  }
  if (wave * 64 < active_wgs) {
    wave_top2_u64(b1, b2);
    if (lane == 0) { s_loc_win[wave] = b1; s_loc_top2[wave] = b2; }
  }
  if (active_wgs > 64) bar();

  int tok_out = 0;
  if (wave == 0) {
    uint64_t glob_win = b1;
    uint32_t glob_t2 = b2;
    if (active_wgs > 64) {
      const int nw = (active_wgs + 63) >> 6;
      uint64_t wv1 = (lane < nw) ? s_loc_win[lane] : 0ull;
      uint32_t wv2 = (lane < nw) ? s_loc_top2[lane] : 0u;
      top2_merge(wv1, wv2, shfl_xor_u64(wv1, 1), (uint32_t)__shfl_xor((int)wv2, 1));
      top2_merge(wv1, wv2, shfl_xor_u64(wv1, 2), (uint32_t)__shfl_xor((int)wv2, 2));
      top2_merge(wv1, wv2, shfl_xor_u64(wv1, 4), (uint32_t)__shfl_xor((int)wv2, 4));
      glob_win = wv1;
      glob_t2 = wv2;
    }

    if (do_ar) {
      const int ipc_slot = (int)(epoch & (unsigned)IPC_SLOT_MASK);
      const uint32_t base_off = (uint32_t)(
          ipc_slot * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + rank * IPC_PEER_STRIDE);
      if (lane == 0) {
        const v2i pk = {(int)(uint32_t)glob_win, (int)(uint32_t)(glob_win >> 32)};
#pragma nounroll
        for (int peer = 0; peer < tp; peer++) {
          if (peer != rank) {
            const auto rp = rsrc(pp->ipc[peer]);
            __builtin_amdgcn_raw_buffer_store_b64(pk, rp, base_off, 0, A_SYS);
            if (pp->verify_ids_out != nullptr) {
              __builtin_amdgcn_raw_buffer_store_b32((int)glob_t2, rp, base_off + (uint32_t)IPC_TOP2_OFF, 0, A_SYS);
            }
          }
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const uint32_t foff = base_off + (uint32_t)IPC_FLAG_OFF;
#pragma nounroll
        for (int peer = 0; peer < tp; peer++) {
          if (peer != rank) {
            __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(pp->ipc[peer]), foff, 0, A_SYS);
          }
        }
      }
      const auto r_self = rsrc(pp->ipc[rank]);
      if (lane < tp && lane != rank) {
        const uint32_t foff = (uint32_t)(
            ipc_slot * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + lane * IPC_PEER_STRIDE + IPC_FLAG_OFF);
        unsigned f = (unsigned)BLD1(r_self, foff, A_SYS);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) {
            trip_ctl(pp->ctl, __LINE__);
            break;
          }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(r_self, foff, A_SYS);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
#pragma nounroll
        for (int src = 0; src < tp; src++) {
          if (src != rank) {
            const uint32_t pbase = (uint32_t)(
                ipc_slot * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + src * IPC_PEER_STRIDE);
            const v2i pk = BLD2(r_self, pbase, A_SYS);
            const uint64_t v1 = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
            const uint32_t v2 = (pp->verify_ids_out != nullptr)
                ? (uint32_t)BLD1(r_self, pbase + (uint32_t)IPC_TOP2_OFF, A_SYS)
                : 0u;
            top2_merge(glob_win, glob_t2, v1, v2);
          }
        }
      }
    }

    const int tok_i32 = decode_cand_idx(glob_win);
    const int bcast_tok = __shfl(tok_i32, 0);
    if (lane == 0) {
      const int64_t win_tok = (int64_t)bcast_tok;
      pp->draft_tokens_out[step] = win_tok;
      if (pp->verify_ids_out != nullptr) {
        const float m1 = decode_ord_f32((uint32_t)(glob_win >> 32));
        const float m2 = decode_ord_f32(glob_t2);
        reinterpret_cast<float*>(pp->verify_ids_out)[step] = fmaxf(0.f, m1 - m2);
      }
      if (step + 1 >= gamma) {
        if (pp->inc_offset != 0 && pp->offset_ptr != nullptr) {
          pp->offset_ptr[0] = pp->offset_ptr[0] + 1;
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(pp->ctl), 0, 0, A_SC1);
      }
    }
    if (step + 1 < gamma && lane < 8) {
      // Fused 64-bit store: {next_tok, epoch} into 8 XCD cache lines (64B stride)!
      const v2i rpk = {bcast_tok, (int)epoch};
      __builtin_amdgcn_raw_buffer_store_b64(
          rpk, r_flg, (uint32_t)((FLG_RDY_BASE + lane * 16) * 4), 0, A_SC1);
    }
    tok_out = bcast_tok;
  }
  return tok_out;
}

template <bool BASE_FP32>
__device__ __forceinline__ float load_base_logit(
    const void* __restrict__ base_logits, int64_t idx) {
  if constexpr (BASE_FP32) {
    return reinterpret_cast<const float*>(base_logits)[idx];
  } else {
    return bf2f(reinterpret_cast<const uint16_t*>(base_logits)[idx]);
  }
}

// ============================================================================
// Main Persistent Multi-Step Fused Markov Draft + xGMI Kernel
// Grid: (304,), Block: (512,) (8 waves of 64 lanes = 2432 waves total -> 100% of 304 CUs!)
// For width<=38912 (SINGLE_TILE=true): preload w2 ONCE into VGPRs -> 5x less L2/HBM traffic across steps!
// ============================================================================
template <bool BASE_FP32, bool HAS_SAMPLED, bool STORE_LOGITS, bool SINGLE_TILE>
__global__ void __launch_bounds__(BLOCK_THREADS, 1)
dsv41_markov_draft_kernel(MarkovDraftParams p) {
  __shared__ uint16_t s_lat[MAX_BS][RANK_DIM];   // 8192 B: latent [bs, 256] BF16
  __shared__ uint64_t s_wbest[NUM_WAVES][MAX_BS];// 1024 B: wave-level best u64 Cand
  __shared__ uint32_t s_wtop2[NUM_WAVES][MAX_BS];//  512 B: wave-level 2nd-best u32 ord
  __shared__ uint64_t s_loc_win[MAX_BS];         //  128 B: WG0 rank-local winner u64
  __shared__ uint32_t s_loc_top2[MAX_BS];        //   64 B: WG0 rank-local 2nd-best u32 ord
  __shared__ int s_prev[MAX_BS];                 //   64 B: current step prev_tok
  __shared__ float s_temp[MAX_BS];               //   64 B: row temperatures
  __shared__ MarkovDraftParams s_p;              //  ~160 B: params in LDS
  __shared__ unsigned s_epoch;
  __shared__ uint32_t s_offset_u32;

  const int bid        = blockIdx.x;   // 0..active_wgs-1
  const int active_wgs = gridDim.x;    // <= GRID_WGS (e.g. 253 for TP4 width=32320!)
  const int tid        = threadIdx.x;  // 0..511
  const int wave       = tid >> 6;     // 0..7
  const int lane       = tid & 63;     // 0..63
  const int kg         = lane >> 4;    // 0..3
  const int c          = lane & 15;    // 0..15

  const int bs = p.bs;
  const int gamma = p.gamma;
  const int width = p.width;
  const int padded_width = p.padded_width;
  const int vocab_start = p.vocab_start;

  const int eff_cols = STORE_LOGITS ? padded_width : width;
  const int n_tiles = (eff_cols + 15) >> 4;
  const int wave_id = bid * NUM_WAVES + wave;
  const bool row_active = (c < bs);

  // When SINGLE_TILE (n_tiles <= 2432; e.g. TP4 width=32320 -> 2020 tiles, TP8 -> 1010 tiles),
  // preload markov_w2 BEFORE init bar() so HBM/L2 fetch overlaps Step 0 setup (keep aux=0 so
  // 15.8 MiB markov_w2 stays hot in the 256 MB Infinity Cache across steps!).
  const bool has_w2_cached = SINGLE_TILE && (wave_id < n_tiles) && (wave_id * 16 < width);
  v4i w2_cache[SINGLE_TILE ? N_K32 : 1];
  if constexpr (SINGLE_TILE) {
    if (has_w2_cached) {
      const auto r_w2_base = rsrc(p.markov_w2);
      const uint32_t w_tile_off = (uint32_t)((size_t)wave_id * (size_t)(N_K32 * 1024u) + (size_t)lane * 16u);
#pragma unroll
      for (int k32 = 0; k32 < N_K32; k32++) {
        w2_cache[k32] = BLD(r_w2_base, w_tile_off + (uint32_t)(k32 * 1024u), 0);
      }
    }
  }
  if (tid == 0) {
    s_p = p;
    s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
    if constexpr (HAS_SAMPLED) {
      s_offset_u32 = (p.offset_ptr != nullptr)
          ? (uint32_t)(p.offset_ptr[0] & 0xffffffffll)
          : 0u;
    } else {
      s_offset_u32 = 0u;
    }
  }
  if (tid < bs) {
    const int64_t anc = p.anchor_tokens[tid];
    s_prev[tid] = (int)anc;
    if constexpr (HAS_SAMPLED) {
      s_temp[tid] = (p.temperatures != nullptr) ? p.temperatures[tid] : 0.0f;
    } else {
      s_temp[tid] = 0.0f;
    }
    // (verify_ids_out is optional float* margins_out [bs * gamma]; never write anchor there!)
  }
  bar();

#pragma nounroll
  for (int step = 0; step < gamma; step++) {
    // 1. For bs > 1: stage latent[0..bs-1, 0..255] into LDS + bar().
    //    For bs == 1: skip LDS staging & bar() — every lane reads its 8 BF16 directly from L1-cached markov_w1[tok]!
    const int tok_bs1 = (bs == 1) ? s_prev[0] : 0;
    if (bs > 1) {
      if (tid < bs * (RANK_DIM / 8)) {
        const int r = tid >> 5;
        const int k8 = tid & 31;
        const int tok = s_prev[r];
        const v4i v = *reinterpret_cast<const v4i*>(s_p.markov_w1 + (size_t)tok * RANK_DIM + k8 * 8);
        *reinterpret_cast<v4i*>(&s_lat[r][k8 * 8]) = v;
      }
      bar();
    }

    // 2. BF16 MFMA + add base_logits + optional store + Philox + 64-bit umax
    uint64_t best = 0ull;
    uint32_t best2 = 0u;

    const int64_t row_step_off = row_active
        ? (((int64_t)c * (int64_t)gamma + (int64_t)step) * (int64_t)padded_width)
        : 0;

    if constexpr (SINGLE_TILE) {
      if (wave_id < n_tiles) {
        const int v0 = wave_id * 16 + kg * 4;
        const bool fast_base = row_active && (v0 + 4 <= width);

        v4f bv_f32 = {0.f, 0.f, 0.f, 0.f};
        v2i bv_bf16 = {0, 0};
        if (fast_base) {
          if constexpr (BASE_FP32) {
            bv_f32 = *reinterpret_cast<const v4f*>(
                reinterpret_cast<const float*>(s_p.base_logits) + row_step_off + v0);
          } else {
            bv_bf16 = *reinterpret_cast<const v2i*>(
                reinterpret_cast<const uint16_t*>(s_p.base_logits) + row_step_off + v0);
          }
        }
        v4f acc = {0.f, 0.f, 0.f, 0.f};
        if (has_w2_cached) {
          if (bs == 1) {
            const uint16_t* const w1_row = s_p.markov_w1 + (size_t)tok_bs1 * RANK_DIM;
            // Load all 16 x v4s (128B) in parallel before MFMA chain (overlapping with base_logits load!)
            v4s b0k[N_K32], b1k[N_K32];
#pragma unroll
            for (int k32 = 0; k32 < N_K32; k32++) {
              b0k[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 +  0 + kg * 4);
              b1k[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 + 16 + kg * 4);
            }
#pragma unroll
            for (int k32 = 0; k32 < N_K32; k32++) {
              acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w2_cache[k32]), b0k[k32], acc, 0, 0, 0);
              acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w2_cache[k32]), b1k[k32], acc, 0, 0, 0);
            }
          } else {
            const int rc = row_active ? c : 0;
#pragma unroll
            for (int k32 = 0; k32 < N_K32; k32++) {
              const v4s b0k = *reinterpret_cast<const v4s*>(&s_lat[rc][k32 * 32 +  0 + kg * 4]);
              const v4s b1k = *reinterpret_cast<const v4s*>(&s_lat[rc][k32 * 32 + 16 + kg * 4]);
              acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w2_cache[k32]), b0k, acc, 0, 0, 0);
              acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w2_cache[k32]), b1k, acc, 0, 0, 0);
            }
          }
        }
        if (row_active) {
          if (fast_base) {
            float v_0, v_1, v_2, v_3;
            if constexpr (BASE_FP32) {
              v_0 = bv_f32[0] + round_f32_to_bf16_f32(acc[0]);
              v_1 = bv_f32[1] + round_f32_to_bf16_f32(acc[1]);
              v_2 = bv_f32[2] + round_f32_to_bf16_f32(acc[2]);
              v_3 = bv_f32[3] + round_f32_to_bf16_f32(acc[3]);
            } else {
              v_0 = bf2f((uint32_t)bv_bf16.x & 0xffffu) + round_f32_to_bf16_f32(acc[0]);
              v_1 = bf2f((uint32_t)bv_bf16.x >> 16)     + round_f32_to_bf16_f32(acc[1]);
              v_2 = bf2f((uint32_t)bv_bf16.y & 0xffffu) + round_f32_to_bf16_f32(acc[2]);
              v_3 = bf2f((uint32_t)bv_bf16.y >> 16)     + round_f32_to_bf16_f32(acc[3]);
            }
            if constexpr (STORE_LOGITS) {
              if (!HAS_SAMPLED || s_temp[c] != 0.0f) {
                const v4f sv = {v_0, v_1, v_2, v_3};
                *reinterpret_cast<v4f*>(s_p.logits_out + row_step_off + v0) = sv;
              }
            }
            if constexpr (HAS_SAMPLED) {
              const float my_temp = s_temp[c];
              if (my_temp != 0.0f) {
                const uint32_t quad = (uint32_t)((v0 + s_p.vocab_start) >> 2);
                best = gumbel_quad_best(
                    v_0, v_1, v_2, v_3,
                    my_temp, s_p.philox_key, quad, (uint32_t)c, (uint32_t)step, s_offset_u32,
                    v0, s_p.width, s_p.vocab_start, best);
              } else {
                const int vs = s_p.vocab_start;
                best = max(best, encode_cand(v_0, v0 + 0 + vs));
                best = max(best, encode_cand(v_1, v0 + 1 + vs));
                best = max(best, encode_cand(v_2, v0 + 2 + vs));
                best = max(best, encode_cand(v_3, v0 + 3 + vs));
              }
            } else {
              top2_update(best, best2, encode_cand(v_0, v0 + 0 + vocab_start));
              top2_update(best, best2, encode_cand(v_1, v0 + 1 + vocab_start));
              top2_update(best, best2, encode_cand(v_2, v0 + 2 + vocab_start));
              top2_update(best, best2, encode_cand(v_3, v0 + 3 + vocab_start));
            }
          } else {
            float tail_v[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
              const int v = v0 + r;
              float xv = (v < padded_width) ? load_base_logit<BASE_FP32>(s_p.base_logits, row_step_off + v) : 0.f;
              if (v < width) xv += round_f32_to_bf16_f32(acc[r]);
              tail_v[r] = xv;
              if constexpr (STORE_LOGITS) {
                if (v < padded_width) s_p.logits_out[row_step_off + v] = xv;
              }
            }
            if (v0 < width) {
              if constexpr (HAS_SAMPLED) {
                const float my_temp = s_temp[c];
                if (my_temp != 0.0f) {
                  const uint32_t quad = (uint32_t)((v0 + s_p.vocab_start) >> 2);
                  best = gumbel_quad_best(
                      tail_v[0], tail_v[1], tail_v[2], tail_v[3],
                      my_temp, s_p.philox_key, quad, (uint32_t)c, (uint32_t)step, s_offset_u32,
                      v0, s_p.width, s_p.vocab_start, best);
                } else {
                  const int vs = s_p.vocab_start;
#pragma unroll
                  for (int r = 0; r < 4; r++) {
                    const int v = v0 + r;
                    if (v < s_p.width) best = max(best, encode_cand(tail_v[r], v + vs));
                  }
                }
              } else {
#pragma unroll
                for (int r = 0; r < 4; r++) {
                  const int v = v0 + r;
                  if (v < width) top2_update(best, best2, encode_cand(tail_v[r], v + vocab_start));
                }
              }
            }
          }
        }
      }
    } else {
      v4s b0[N_K32], b1[N_K32];
      if (bs == 1) {
        const uint16_t* const w1_row = s_p.markov_w1 + (size_t)tok_bs1 * RANK_DIM;
#pragma unroll
        for (int k32 = 0; k32 < N_K32; k32++) {
          b0[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 +  0 + kg * 4);
          b1[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 + 16 + kg * 4);
        }
      } else {
        const int rc = row_active ? c : 0;
#pragma unroll
        for (int k32 = 0; k32 < N_K32; k32++) {
          b0[k32] = *reinterpret_cast<const v4s*>(&s_lat[rc][k32 * 32 +  0 + kg * 4]);
          b1[k32] = *reinterpret_cast<const v4s*>(&s_lat[rc][k32 * 32 + 16 + kg * 4]);
        }
      }
#pragma nounroll
      for (int tile = wave_id; tile < n_tiles; tile += active_wgs * NUM_WAVES) {
        const int v0 = tile * 16 + kg * 4;
        const bool tile_has_bias = (tile * 16 < width);
        const bool fast_base = row_active && (v0 + 4 <= width);

        v4f bv_f32 = {0.f, 0.f, 0.f, 0.f};
        v2i bv_bf16 = {0, 0};
        if (fast_base) {
          if constexpr (BASE_FP32) {
            bv_f32 = *reinterpret_cast<const v4f*>(
                reinterpret_cast<const float*>(p.base_logits) + row_step_off + v0);
          } else {
            bv_bf16 = *reinterpret_cast<const v2i*>(
                reinterpret_cast<const uint16_t*>(p.base_logits) + row_step_off + v0);
          }
        }

        v4f acc = {0.f, 0.f, 0.f, 0.f};
        if (tile_has_bias) {
          const auto r_w2_base = rsrc(p.markov_w2);
          const uint32_t w_tile_off = (uint32_t)((size_t)tile * (size_t)(N_K32 * 1024u) + (size_t)lane * 16u);
          v4i w0 = BLD(r_w2_base, w_tile_off + 0u, A_W);
          v4i w1 = BLD(r_w2_base, w_tile_off + 1024u, A_W);
          v4i w2 = BLD(r_w2_base, w_tile_off + 2048u, A_W);
          v4i w3 = BLD(r_w2_base, w_tile_off + 3072u, A_W);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w0), b0[0], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w0), b1[0], acc, 0, 0, 0);
          w0 = BLD(r_w2_base, w_tile_off + 4096u, A_W);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w1), b0[1], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w1), b1[1], acc, 0, 0, 0);
          w1 = BLD(r_w2_base, w_tile_off + 5120u, A_W);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w2), b0[2], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w2), b1[2], acc, 0, 0, 0);
          w2 = BLD(r_w2_base, w_tile_off + 6144u, A_W);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w3), b0[3], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w3), b1[3], acc, 0, 0, 0);
          w3 = BLD(r_w2_base, w_tile_off + 7168u, A_W);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w0), b0[4], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w0), b1[4], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w1), b0[5], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w1), b1[5], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w2), b0[6], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w2), b1[6], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w3), b0[7], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w3), b1[7], acc, 0, 0, 0);
        }
        if (row_active) {
          if (fast_base) {
            float v_0, v_1, v_2, v_3;
            if constexpr (BASE_FP32) {
              v_0 = bv_f32[0] + round_f32_to_bf16_f32(acc[0]);
              v_1 = bv_f32[1] + round_f32_to_bf16_f32(acc[1]);
              v_2 = bv_f32[2] + round_f32_to_bf16_f32(acc[2]);
              v_3 = bv_f32[3] + round_f32_to_bf16_f32(acc[3]);
            } else {
              v_0 = bf2f((uint32_t)bv_bf16.x & 0xffffu) + round_f32_to_bf16_f32(acc[0]);
              v_1 = bf2f((uint32_t)bv_bf16.x >> 16)     + round_f32_to_bf16_f32(acc[1]);
              v_2 = bf2f((uint32_t)bv_bf16.y & 0xffffu) + round_f32_to_bf16_f32(acc[2]);
              v_3 = bf2f((uint32_t)bv_bf16.y >> 16)     + round_f32_to_bf16_f32(acc[3]);
            }
            if constexpr (STORE_LOGITS) {
              if (!HAS_SAMPLED || s_temp[c] != 0.0f) {
                const v4f sv = {v_0, v_1, v_2, v_3};
                *reinterpret_cast<v4f*>(p.logits_out + row_step_off + v0) = sv;
              }
            }
            if constexpr (HAS_SAMPLED) {
              const float my_temp = s_temp[c];
              if (my_temp != 0.0f) {
                const uint32_t quad = (uint32_t)((v0 + vocab_start) >> 2);
                best = gumbel_quad_best(
                    v_0, v_1, v_2, v_3,
                    my_temp, s_p.philox_key, quad, (uint32_t)c, (uint32_t)step, s_offset_u32,
                    v0, width, vocab_start, best);
              } else {
                best = max(best, encode_cand(v_0, v0 + 0 + vocab_start));
                best = max(best, encode_cand(v_1, v0 + 1 + vocab_start));
                best = max(best, encode_cand(v_2, v0 + 2 + vocab_start));
                best = max(best, encode_cand(v_3, v0 + 3 + vocab_start));
              }
            } else {
              top2_update(best, best2, encode_cand(v_0, v0 + 0 + vocab_start));
              top2_update(best, best2, encode_cand(v_1, v0 + 1 + vocab_start));
              top2_update(best, best2, encode_cand(v_2, v0 + 2 + vocab_start));
              top2_update(best, best2, encode_cand(v_3, v0 + 3 + vocab_start));
            }
          } else {
            float tail_v[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
              const int v = v0 + r;
              float xv = (v < padded_width) ? load_base_logit<BASE_FP32>(p.base_logits, row_step_off + v) : 0.f;
              if (v < width) xv += round_f32_to_bf16_f32(acc[r]);
              tail_v[r] = xv;
              if constexpr (STORE_LOGITS) {
                if (v < padded_width) p.logits_out[row_step_off + v] = xv;
              }
            }
            if (v0 < width) {
              if constexpr (HAS_SAMPLED) {
                const float my_temp = s_temp[c];
                if (my_temp != 0.0f) {
                  const uint32_t quad = (uint32_t)((v0 + vocab_start) >> 2);
                  best = gumbel_quad_best(
                      tail_v[0], tail_v[1], tail_v[2], tail_v[3],
                      my_temp, s_p.philox_key, quad, (uint32_t)c, (uint32_t)step, s_offset_u32,
                      v0, width, vocab_start, best);
                } else {
#pragma unroll
                  for (int r = 0; r < 4; r++) {
                    const int v = v0 + r;
                    if (v < width) best = max(best, encode_cand(tail_v[r], v + vocab_start));
                  }
                }
              } else {
#pragma unroll
                for (int r = 0; r < 4; r++) {
                  const int v = v0 + r;
                  if (v < width) top2_update(best, best2, encode_cand(tail_v[r], v + vocab_start));
                }
              }
            }
          }
        }
      }
    }
    // 3. Wave reduction across the 4 kg-groups for each batch row c (0..15)
    top2_merge(best, best2, shfl_xor_u64(best, 16), (uint32_t)__shfl_xor((int)best2, 16));
    top2_merge(best, best2, shfl_xor_u64(best, 32), (uint32_t)__shfl_xor((int)best2, 32));
    if (kg == 0 && row_active) {
      s_wbest[wave][c] = best;
      s_wtop2[wave][c] = best2;
    }
    bar();

    // 4. WG reduction across 8 waves + cross-WG sync + xGMI All-Gather + next-tok broadcast
    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);
    unsigned* step_flg = s_p.flags + (size_t)(par * MAX_GAMMA + step) * FLG_STEP_STRIDE;

    if (bs == 1) {
      uint64_t wg_best = 0ull;
      uint32_t wg_top2 = 0u;
      if (tid == 0) {
        wg_best = s_wbest[0][0];
        wg_top2 = s_wtop2[0][0];
#pragma unroll
        for (int w = 1; w < NUM_WAVES; w++) {
          top2_merge(wg_best, wg_top2, s_wbest[w][0], s_wtop2[w][0]);
        }
        if (bid != 0) {
          // Single 128-bit store fuses {top1_lo, top1_hi, epoch, top2_ord}! (ZERO extra traffic!)
          const auto r_slot = rsrc(s_p.part_buf + (size_t)(par * MAX_GAMMA + step) * GRID_WGS * 4);
          const v4i spk = {(int)(uint32_t)wg_best, (int)(uint32_t)(wg_best >> 32), (int)epoch, (int)wg_top2};
          __builtin_amdgcn_raw_buffer_store_b128(spk, r_slot, (uint32_t)(bid * 16), 0, A_SC1);
        }
      }
      if (bid == 0) {
        const int next_tok = wg0_reduce_and_xgmi_bs1(
            &s_p, step, epoch, par, active_wgs, tid, wave, lane, wg_best, wg_top2, s_loc_win, s_loc_top2);
        if (step + 1 < gamma) {
          if (tid == 0) s_prev[0] = next_tok;
          bar();
        }
      } else if (step + 1 < gamma) {
        if (tid == 0) {
          const auto r_flg = rsrc(step_flg);
          const uint32_t roff = (uint32_t)((FLG_RDY_BASE + (bid & 7) * 16) * 4);
          v2i rpk = BLD2(r_flg, roff, A_SC1);
          for (int spin = 0; (unsigned)rpk.y != epoch; spin++) {
            if (spin > (1 << 22)) {
              trip_ctl(s_p.ctl, __LINE__);
              break;
            }
            asm volatile("" ::: "memory");
            if (spin >= 512) __builtin_amdgcn_s_sleep(1);
            rpk = BLD2(r_flg, roff, A_SC1);
          }
          s_prev[0] = rpk.x;
        }
        bar();
      }
    } else {
      if (wave == 0) {
        const auto r_part = rsrc(s_p.part_buf + (size_t)par * MAX_BS * GRID_WGS * 4);
        if (lane < bs) {
          uint64_t wg_best = s_wbest[0][lane];
          uint32_t wg_top2 = s_wtop2[0][lane];
#pragma unroll
          for (int w = 1; w < NUM_WAVES; w++) {
            top2_merge(wg_best, wg_top2, s_wbest[w][lane], s_wtop2[w][lane]);
          }
          const v4i pk = {(int)(uint32_t)wg_best, (int)(uint32_t)(wg_best >> 32), (int)wg_top2, 0};
          __builtin_amdgcn_raw_buffer_store_b128(
              pk, r_part, (uint32_t)((lane * GRID_WGS + bid) * 16), 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0 && bid != 0) {
          __builtin_amdgcn_raw_buffer_store_b32(
              (int)epoch, rsrc(step_flg), (uint32_t)((FLG_WG_DONE + bid) * 4), 0, A_SC1);
        }
      }

      if (bid == 0) {
        wg0_reduce_and_xgmi(&s_p, step, epoch, par, active_wgs, tid, wave, lane, s_loc_win, s_loc_top2, s_prev);
        if (step + 1 < gamma) bar();
      } else if (step + 1 < gamma) {
        const auto r_flg = rsrc(step_flg);
        if (tid == 0) {
          const uint32_t roff = (uint32_t)((FLG_RDY_BASE + (bid & 7) * 16) * 4);
          unsigned rv = (unsigned)BLD1(r_flg, roff, A_SC1);
          for (int spin = 0; rv != epoch; spin++) {
            if (spin > (1 << 22)) {
              trip_ctl(s_p.ctl, __LINE__);
              break;
            }
            asm volatile("" ::: "memory");
            if (spin >= 512) __builtin_amdgcn_s_sleep(1);
            rv = (unsigned)BLD1(r_flg, roff, A_SC1);
          }
        }
        bar();
        if (tid < bs) {
          s_prev[tid] = (int)BLD1(r_flg, (uint32_t)((FLG_NEXT_TOK + tid) * 4), A_SC1);
        }
        bar();
      }
    }
  }
}

// Persistent high-batch sampler. Keep the low-batch IPC, including epoch-tagged
// partials, disjoint: the two launches can alternate on the same allocations.
constexpr int HB_ROWS = 128, HB_K2_REQS = MAX_BS / 2;
constexpr int HB_GROUPS = HB_ROWS / HB_K2_REQS;
constexpr int HB_COLS = HB_ROWS * 2;
constexpr int HB_NEXT = GRID_WGS, HB_READY = HB_NEXT + HB_COLS;
constexpr int HB_STRIDE = HB_READY + HB_GROUPS * 16;
constexpr int HB_PART_U32 = PART_TOTAL_U32 + HB_COLS * GRID_WGS * 4;
constexpr int HB_FLAGS_U32 = FLG_TOTAL_U32 + MAX_GAMMA * HB_STRIDE;
constexpr size_t HB_IPC_BYTES = IPC_BYTES * (1 + HB_GROUPS);
static_assert(MAX_BS * 2 * sizeof(uint64_t) == IPC_PAYLOAD_BYTES);

template <int SCOPE, bool BACKOFF = true>
__device__ __forceinline__ void hb_wait(__amdgpu_buffer_rsrc_t buf, int off, unsigned epoch, unsigned* ctl) {
  for (int spin = 0; static_cast<unsigned>(BLD1(buf, off, SCOPE)) != epoch; ++spin) {
    if (spin == (1 << 22)) { trip_ctl(ctl, __LINE__); break; }
    asm volatile("" ::: "memory");
    if constexpr (BACKOFF) {
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
    }
  }
}

// All group leaders have one producer wave. Drain every group's remote payload
// before WG0 sends a single system-scope notification to each peer.
__device__ __forceinline__ void hb_exchange_barrier(
    const MarkovDraftParams& p, __amdgpu_buffer_rsrc_t flags, int step, unsigned epoch, int ng) {
  const int bid = blockIdx.x, lane = threadIdx.x & 63;
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if (!lane && bid) __builtin_amdgcn_raw_buffer_store_b32(
      epoch, flags, (HB_READY + bid * 16 + 1) * 4, 0, A_SC1);
  const int notify = IPC_BYTES + (epoch & IPC_SLOT_MASK) * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + IPC_FLAG_OFF;
  if (!bid) {
    if (lane > 0 && lane < ng) hb_wait<A_SC1>(flags, (HB_READY + lane * 16 + 1) * 4, epoch, p.ctl);
    __builtin_amdgcn_wave_barrier();
    if (!lane) for (int peer = 0; peer < p.tp; ++peer) if (peer != p.rank)
      __builtin_amdgcn_raw_buffer_store_b32(epoch, rsrc(p.ipc[peer]), notify + p.rank * IPC_PEER_STRIDE, 0, A_SYS);
  }
  if (lane < p.tp && lane != p.rank)
    hb_wait<A_SYS>(rsrc(p.ipc[p.rank]), notify + lane * IPC_PEER_STRIDE, epoch, p.ctl);
  __builtin_amdgcn_wave_barrier();
}

template <bool FP32, bool SAMPLED>
__global__ void __launch_bounds__(BLOCK_THREADS)
dsv41_markov_draft_hb_kernel(MarkovDraftParams p) {
  alignas(16) __shared__ uint16_t latent[MAX_BS][RANK_DIM];
  __shared__ uint64_t wins[NUM_WAVES][MAX_BS];
  __shared__ uint32_t seconds[NUM_WAVES][MAX_BS];
  __shared__ int prev[HB_ROWS];
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int bid = blockIdx.x, tile0 = bid * NUM_WAVES + wave;
  const int c = lane & 15, kg = lane >> 4, ng = (p.bs + 15) / 16;
  const bool margins = p.verify_ids_out != nullptr;
  const int tiles = ((p.logits_out ? p.padded_width : p.width) + 15) / 16;
  const auto w2 = rsrc(p.markov_w2);
  v4i cache[N_K32];
  if (tile0 * 16 < p.width) {
#pragma unroll
    for (int k = 0; k < N_K32; ++k) cache[k] = BLD(w2, (tile0 * N_K32 + k) * 1024 + lane * 16, 0);
  }
  const unsigned epoch = BLD1(rsrc(p.ctl), 0, A_SC1);
  const uint32_t offset = SAMPLED && p.offset_ptr ? static_cast<uint32_t>(*p.offset_ptr) : 0;
  const auto part = rsrc(p.part_buf + PART_TOTAL_U32);
  if (tid < p.bs) prev[tid] = static_cast<int>(p.anchor_tokens[tid]);
  bar();
  for (int step = 0; step < p.gamma; ++step) {
    const auto flags = rsrc(p.flags + FLG_TOTAL_U32 + step * HB_STRIDE);
    for (int group = 0; group < ng; ++group) {
      const int row = group * MAX_BS + c;
      const int lr = tid >> 5, k8 = tid & 31;
      if (group * MAX_BS + lr < p.bs) {
        *reinterpret_cast<v4i*>(&latent[lr][k8 * 8]) = *reinterpret_cast<const v4i*>(
            p.markov_w1 + static_cast<size_t>(prev[group * MAX_BS + lr]) * RANK_DIM + k8 * 8);
      }
      bar();
      const int rc = row < p.bs ? c : 0;
      const size_t base = (static_cast<size_t>(row) * p.gamma + step) * p.padded_width;
      const float temp = (SAMPLED && row < p.bs && p.temperatures) ? p.temperatures[row] : 0.f;
      uint64_t best = 0;
      uint32_t second = 0;
      for (int tile = tile0; tile < tiles; tile += gridDim.x * NUM_WAVES) {
        const int v0 = tile * 16 + kg * 4;
        v4f acc = {};
        if (tile * 16 < p.width) {
#pragma unroll
          for (int k = 0; k < N_K32; ++k) {
            const v4i w = tile == tile0 ? cache[k] : BLD(w2, (tile * N_K32 + k) * 1024 + lane * 16, 0);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w),
                *reinterpret_cast<const v4s*>(&latent[rc][k * 32 + kg * 4]), acc, 0, 0, 0);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w),
                *reinterpret_cast<const v4s*>(&latent[rc][k * 32 + 16 + kg * 4]), acc, 0, 0, 0);
          }
        }
        if (row < p.bs) {
          float val[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int v = v0 + j;
            val[j] = v < p.padded_width ? load_base_logit<FP32>(p.base_logits, base + v) : 0.f;
            if (v < p.width) val[j] += round_f32_to_bf16_f32(acc[j]);
            if (p.logits_out && v < p.padded_width && (!SAMPLED || temp != 0.f || v0 + 4 > p.width))
              p.logits_out[base + v] = val[j];
            if (v < p.width && temp == 0.f) {
              const uint64_t cand = encode_cand(val[j], p.vocab_start + v);
              if (!SAMPLED && margins) top2_update(best, second, cand);
              else best = max(best, cand);
            }
          }
          if (SAMPLED && temp != 0.f && v0 < p.width)
            best = gumbel_quad_best(val[0], val[1], val[2], val[3], temp, p.philox_key,
                (v0 + p.vocab_start) >> 2, c, step, offset + (p.inc_offset ? group : 0),
                v0, p.width, p.vocab_start, best);
        }
      }
      for (int m = 16; m <= 32; m *= 2)
        top2_merge(best, second, shfl_xor_u64(best, m), __shfl_xor(second, m));
      if (!kg) { wins[wave][c] = best; seconds[wave][c] = second; }
      bar();
      if (wave == 0 && lane < MAX_BS && row < p.bs) {
        best = wins[0][c]; second = seconds[0][c];
#pragma unroll
        for (int w = 1; w < NUM_WAVES; ++w) top2_merge(best, second, wins[w][c], seconds[w][c]);
        const v4i pack = {(int)best, (int)(best >> 32), (int)second, 0};
        __builtin_amdgcn_raw_buffer_store_b128(pack, part, (row * GRID_WGS + bid) * 16, 0, A_SC1);
      }
      // wins is overwritten only after the next group's latent-load barrier.
    }
    if (wave == 0) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32(epoch, flags, bid * 4, 0, A_SC1);
    }

    // One leader WG per 16 rows: all groups collect their peers concurrently.
    if (bid < ng) {
      if (tid < gridDim.x) hb_wait<A_SC1>(flags, tid * 4, epoch, p.ctl);
      bar();
      for (int r = wave; r < MAX_BS && bid * MAX_BS + r < p.bs; r += NUM_WAVES) {
        uint64_t best = 0;
        uint32_t second = 0;
        for (int g = lane; g < gridDim.x; g += 64) {
          const v4i pk = BLD(part, ((bid * MAX_BS + r) * GRID_WGS + g) * 16, A_SC1);
          top2_merge(best, second, __builtin_bit_cast(uint64_t, (v2i){pk.x, pk.y}), pk.z);
        }
        wave_top2_u64(best, second);
        if (!lane) { wins[0][r] = best; seconds[0][r] = second; }
      }
      bar();
      if (wave == 0) {
        const int row = bid * MAX_BS + lane;
        const bool active = lane < MAX_BS && row < p.bs;
        uint64_t best = active ? wins[0][lane] : 0;
        uint32_t second = active ? seconds[0][lane] : 0;
        if (!p.skip_ar && p.tp > 1) {
          const int base = (bid + 1) * IPC_BYTES + (epoch & IPC_SLOT_MASK) * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE;
          const int send = base + p.rank * IPC_PEER_STRIDE;
          for (int peer = 0; peer < p.tp; ++peer) if (peer != p.rank && active) {
            const auto dst = rsrc(p.ipc[peer]);
            __builtin_amdgcn_raw_buffer_store_b64(__builtin_bit_cast(v2i, best), dst, send + lane * 8, 0, A_SYS);
            if (margins) __builtin_amdgcn_raw_buffer_store_b32(second, dst, send + IPC_TOP2_OFF + lane * 4, 0, A_SYS);
          }
          hb_exchange_barrier(p, flags, step, epoch, ng);
          if (active) for (int peer = 0; peer < p.tp; ++peer) if (peer != p.rank) {
            const auto src = rsrc(p.ipc[p.rank]);
            const int recv = base + peer * IPC_PEER_STRIDE;
            const v2i val = BLD2(src, recv + lane * 8, A_SYS);
            top2_merge(best, second, __builtin_bit_cast(uint64_t, val),
                       margins ? (uint32_t)BLD1(src, recv + IPC_TOP2_OFF + lane * 4, A_SYS) : 0);
          }
        }
        if (active) {
          const int tok = decode_cand_idx(best);
          p.draft_tokens_out[row * p.gamma + step] = tok;
          if (margins) reinterpret_cast<float*>(p.verify_ids_out)[row * p.gamma + step] =
              fmaxf(0.f, decode_ord_f32(best >> 32) - decode_ord_f32(second));
          if (step + 1 < p.gamma)
            __builtin_amdgcn_raw_buffer_store_b32(tok, flags, (HB_NEXT + row) * 4, 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (!lane && step + 1 < p.gamma)
          __builtin_amdgcn_raw_buffer_store_b32(epoch, flags, (HB_READY + bid * 16) * 4, 0, A_SC1);
        if (!bid && !lane && step + 1 == p.gamma) {
          if (p.inc_offset && p.offset_ptr) *p.offset_ptr += ng;
          __builtin_amdgcn_raw_buffer_store_b32(epoch + 1, rsrc(p.ctl), 0, 0, A_SC1);
        }
      }
    }
    if (step + 1 < p.gamma) {
      if (tid < ng) hb_wait<A_SC1>(flags, (HB_READY + tid * 16) * 4, epoch, p.ctl);
      bar();
      if (tid < p.bs) prev[tid] = BLD1(flags, (HB_NEXT + tid) * 4, A_SC1);
      bar();
    }
  }
}


// ============================================================================
// GPU-Resident K=2 Parallel-Beam Top-4 Markov Speculative Tree Kernel (B=1..4)
// ============================================================================
// Runs ALL 5 DSpark Markov steps in ONE persistent launch with ZERO extra weights:
//   - Expands up to K=2 parent tokens per request in parallel inside the existing
//     16-column BF16 MFMA (total columns = 2 * B <= 8 <= 16 -> same MFMA throughput!).
//   - Reduces Top-4 candidates per (req, parent) across 253 WGs and 4 TP GPUs via xGMI
//     (reusing existing IPC_PEER_STRIDE=256B: up to 8 rows * 4 top4 = 32 u64? Wait:
//      for B=1..4 with K=2: step 0 has B<=4 parents (4*4*8 = 128B), steps 1..4 have
//      2*B <= 8 parents. Use `ipc_slot` stride `IPC_SLOT_BYTES` cleanly:
//      for B=1: 2 parents * 4 * 8B = 64B (fits easily in 128B payload!).
//      for B=2: 4 parents * 4 * 8B = 128B (fits EXACTLY in 128B payload!).
//      So Tree mode supports B=1 (W=16) and B=2 (W=12/16) with ZERO IPC buffer growth!!
//      And at the end of step 4, WG0 selects the exact Best-First Top-(tree_w - 1) subtree
//      by cumulative top-4 softmax probability (tail=3.0) and writes:
//        tree_out[b * (3 * tree_w) + 0 * tree_w + node] = token_id   (node 0 = anchor)
//        tree_out[b * (3 * tree_w) + 1 * tree_w + node] = parent_idx (-1 for node 0)
//        tree_out[b * (3 * tree_w) + 2 * tree_w + node] = depth      (0 for node 0, 1..5 for drafts)
//      (passed via `p.verify_ids_out` as `int32_t*`, with `tree_w` encoded in `p.base_is_fp32`!)
//      Also writes top-1 chain into `p.draft_tokens_out[b * 5 + 0..4]` for host compatibility!
__device__ __forceinline__ void top2_fast_ins(uint64_t& a, uint64_t& b, uint64_t x) {
  const bool gt_a = (x > a);
  const uint64_t lo = gt_a ? a : x;
  a = gt_a ? x : a;
  b = (lo > b) ? lo : b;
}
__device__ __forceinline__ void top2_fast_mrg(uint64_t& a, uint64_t& b, uint64_t c1, uint64_t c2) {
  const uint64_t x1 = (c1 == a) ? 0ull : c1;
  top2_fast_ins(a, b, x1);
  const uint64_t x2 = (c2 == a) ? 0ull : c2;
  top2_fast_ins(a, b, x2);
}

// Out-of-line Best-First tree selector: keeps main kernel VGPRs low (0 spills across all 253 WGs!).
// Writes 4 * TREE_W int32s per request: {tok[W], par[W], dep[W], prob_bits[W]}!
template <int TREE_W, int MAX_POOL>
__device__ __noinline__ void finalize_tree_bestfirst(
    int r, int psz, int gamma, int min_prob_pct,
    const int* pool_tok, const int* pool_par, const int* pool_dep, const float* pool_prob,
    int* chosen_pool, int* pool_to_tree, int32_t* verify_ids_out, int64_t* draft_tokens_out) {
  for (int i = 0; i < MAX_POOL; i++) pool_to_tree[i] = -1;
  chosen_pool[0] = 0;
  pool_to_tree[0] = 0;
  int t_sz = 1;
  const float min_prob = (min_prob_pct > 0) ? (0.01f * (float)min_prob_pct) : 0.0f;
  while (t_sz < TREE_W) {
    int best_p = -1; float best_pr = -1.f; int best_d = 99;
    for (int i = 1; i < psz; i++) {
      if (pool_to_tree[i] >= 0) continue;
      const int par = pool_par[i];
      if (par < 0 || pool_to_tree[par] < 0) continue;
      const float pr = pool_prob[i];
      const int dp = pool_dep[i];
      if (pr > best_pr || (pr == best_pr && dp < best_d)) {
        best_pr = pr; best_d = dp; best_p = i;
      }
    }
    if (best_p < 0 || (t_sz >= 2 && best_pr < min_prob)) break;
    pool_to_tree[best_p] = t_sz;
    chosen_pool[t_sz++] = best_p;
  }
  int32_t* out_base = verify_ids_out + r * (4 * TREE_W);
  for (int j = 0; j < TREE_W; j++) {
    if (j < t_sz) {
      const int pid = chosen_pool[j];
      out_base[0 * TREE_W + j] = pool_tok[pid];
      out_base[1 * TREE_W + j] = (j == 0) ? -1 : pool_to_tree[pool_par[pid]];
      out_base[2 * TREE_W + j] = pool_dep[pid];
      out_base[3 * TREE_W + j] = __float_as_int(pool_prob[pid]);
    } else {
      out_base[0 * TREE_W + j] = 0;
      out_base[1 * TREE_W + j] = -2;
      out_base[2 * TREE_W + j] = 0;
      out_base[3 * TREE_W + j] = 0;
    }
  }
  int best_leaf = 0; int best_ld = 0; float best_lp = -1.f;
  for (int i = 1; i < psz; i++) {
    if (pool_dep[i] > best_ld || (pool_dep[i] == best_ld && pool_prob[i] > best_lp)) {
      best_ld = pool_dep[i]; best_lp = pool_prob[i]; best_leaf = i;
    }
  }
  int cur = best_leaf;
  while (cur > 0) {
    const int dp = pool_dep[cur];
    if (dp >= 1 && dp <= gamma) {
      draft_tokens_out[(int64_t)r * gamma + (dp - 1)] = (int64_t)pool_tok[cur];
    }
    cur = pool_par[cur];
  }
}

// Parallel 1-wave64 Best-First Tree Selector (MAX_POOL <= 69):
// Replaces serial 1-thread O(W * MAX_POOL) loop (64 us) with ~1.5 us parallel wave64 reduction!
template <int TREE_W, int MAX_POOL>
__device__ __noinline__ void finalize_tree_bestfirst_wave64(
    int r, int psz, int gamma, int min_prob_pct,
    const int* pool_tok, const int* pool_par, const int* pool_dep, const float* pool_prob,
    int* chosen_pool, int* pool_to_tree, int32_t* verify_ids_out, int64_t* draft_tokens_out,
    int lane) {
  if (lane < MAX_POOL) pool_to_tree[lane] = -1;
  if (lane + 64 < MAX_POOL) pool_to_tree[lane + 64] = -1;
  if (lane == 0) { chosen_pool[0] = 0; pool_to_tree[0] = 0; }
  __builtin_amdgcn_wave_barrier();

  const int idx0 = lane, idx1 = lane + 64;
  const bool v0 = (idx0 >= 1 && idx0 < psz);
  const bool v1 = (idx1 >= 1 && idx1 < psz);
  const int par0 = v0 ? pool_par[idx0] : -1, dep0 = v0 ? pool_dep[idx0] : 99;
  const float pr0 = v0 ? pool_prob[idx0] : -1.f;
  const int par1 = v1 ? pool_par[idx1] : -1, dep1 = v1 ? pool_dep[idx1] : 99;
  const float pr1 = v1 ? pool_prob[idx1] : -1.f;
  auto enc = [](float pr, int dep, int idx) -> uint64_t {
    return ((uint64_t)__float_as_uint(pr) << 32) | ((uint64_t)(99 - dep) << 16) | (uint64_t)(255 - idx);
  };
  const uint64_t k0_base = v0 ? enc(pr0, dep0, idx0) : 0ull;
  const uint64_t k1_base = v1 ? enc(pr1, dep1, idx1) : 0ull;
  bool chosen0 = false, chosen1 = false;
  const float min_prob = (min_prob_pct > 0) ? (0.01f * (float)min_prob_pct) : 0.0f;
  const uint64_t min_key = ((uint64_t)__float_as_uint(min_prob) << 32);
  int t_sz = 1;
  uint64_t mask_lo = 1ull, mask_hi = 0ull;
  auto is_in = [&](int p) -> bool {
    return (p < 64) ? (((mask_lo >> p) & 1ull) != 0ull) : (((mask_hi >> (p - 64)) & 1ull) != 0ull);
  };
  for (int step = 1; step < TREE_W; ++step) {
    uint64_t cand = 0ull;
    if (v0 && !chosen0 && par0 >= 0 && is_in(par0)) cand = k0_base;
    if (v1 && !chosen1 && par1 >= 0 && is_in(par1) && k1_base > cand) cand = k1_base;
    const uint64_t best = wave_max_u64(cand);
    if (best == 0ull || (t_sz >= 2 && best < min_key)) break;
    const int best_p = 255 - (int)(best & 255ull);
    if (idx0 == best_p) chosen0 = true;
    if (idx1 == best_p) chosen1 = true;
    if (best_p < 64) mask_lo |= (1ull << best_p); else mask_hi |= (1ull << (best_p - 64));
    if (lane == 0) { pool_to_tree[best_p] = t_sz; chosen_pool[t_sz] = best_p; }
    ++t_sz;
  }
  __builtin_amdgcn_wave_barrier();

  int32_t* out_base = verify_ids_out + r * (4 * TREE_W);
  if (lane < TREE_W) {
    if (lane < t_sz) {
      const int pid = chosen_pool[lane];
      out_base[0 * TREE_W + lane] = pool_tok[pid];
      out_base[1 * TREE_W + lane] = (lane == 0) ? -1 : pool_to_tree[pool_par[pid]];
      out_base[2 * TREE_W + lane] = pool_dep[pid];
      out_base[3 * TREE_W + lane] = __float_as_int(pool_prob[pid]);
    } else {
      out_base[0 * TREE_W + lane] = 0;
      out_base[1 * TREE_W + lane] = -2;
      out_base[2 * TREE_W + lane] = 0;
      out_base[3 * TREE_W + lane] = 0;
    }
  }
  auto enc_l = [](int dep, float pr, int idx) -> uint64_t {
    return ((uint64_t)dep << 48) | ((uint64_t)__float_as_uint(pr) << 16) | (uint64_t)(255 - idx);
  };
  uint64_t lk = 0ull;
  if (v0) lk = enc_l(dep0, pr0, idx0);
  if (v1 && enc_l(dep1, pr1, idx1) > lk) lk = enc_l(dep1, pr1, idx1);
  const uint64_t best_lk = wave_max_u64(lk);
  if (draft_tokens_out && lane == 0 && best_lk != 0ull) {
    int cur = 255 - (int)(best_lk & 255ull);
    while (cur > 0) {
      const int dp = pool_dep[cur];
      if (dp >= 1 && dp <= gamma) draft_tokens_out[(int64_t)r * gamma + (dp - 1)] = (int64_t)pool_tok[cur];
      cur = pool_par[cur];
    }
  }
}

// One LDS pool per request owned by a reducer WG. Both K=2 launch modes
// use the same expansion order and floating-point operations, including ties.
struct K2Pool {
  static constexpr int CAP = 1 + MAX_GAMMA * 4;
  int tok[CAP], par[CAP], dep[CAP];
  float prob[CAP];
  int size, front[2];
  struct Child { float prob; int parent, token; } children[4];

  __device__ void init(int anchor) {
    tok[0] = anchor; par[0] = -1; dep[0] = 0; prob[0] = 1.f;
    size = 1; front[0] = front[1] = 0;
  }

  __device__ __forceinline__ void extend(int step, const uint64_t top[][2], int* next) {
    int count = 0;
    for (int k = 0; k < (step ? 2 : 1); ++k) {
      const int pid = front[k];
      const float pp = prob[pid];
      const float l0 = decode_ord_f32(top[k][0] >> 32), l1 = decode_ord_f32(top[k][1] >> 32);
      const float ex1 = __expf(fmaxf(l1 - l0, -30.f));
      const float inv_d = 1.f / (1.f + 3.f * ex1);
      const int t0 = decode_cand_idx(top[k][0]), t1 = decode_cand_idx(top[k][1]);
      if (t0 != NO_INDEX) children[count++] = {pp * inv_d, pid, t0};
      if (t1 != NO_INDEX) children[count++] = {pp * ex1 * inv_d, pid, t1};
    }
    int n = size;
    for (int i = 0; i < count && n < CAP; ++i, ++n) {
      int best = i;
      for (int j = i + 1; j < count; ++j)
        if (children[j].prob > children[best].prob) best = j;
      const Child child = children[best];
      children[best] = children[i];
      tok[n] = child.token; par[n] = child.parent; dep[n] = step + 1; prob[n] = child.prob;
      if (i < 2) front[i] = n;
    }
    if (n - size < 2) front[1] = front[0];
    size = n;
    next[0] = tok[front[0]];
    next[1] = tok[front[1]];
  }
};

// The two lists cover disjoint vocabulary intervals. Valid encoded keys
// therefore never repeat, even when logits tie (the key includes the ID).
__device__ __forceinline__ void merge_k2(uint64_t& a, uint64_t& b, uint64_t x, uint64_t y) {
  b = max(max(b, y), min(a, x));
  a = max(a, x);
}

// A producer wave owns one 16-token vocabulary tile for the whole launch.
// A reducer WG owns the tree pools for just one group of eight requests.
template <int TREE_W>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
dsv41_markov_tree_k2_hb_kernel(MarkovDraftParams p) {
  alignas(16) __shared__ uint16_t latent[MAX_BS][RANK_DIM];
  __shared__ uint64_t wave_top[NUM_WAVES][MAX_BS][2], top[MAX_BS][2];
  __shared__ int prev[HB_COLS];
  __shared__ K2Pool pool[HB_K2_REQS];
  __shared__ int chosen[HB_K2_REQS][TREE_W], tree_idx[HB_K2_REQS][K2Pool::CAP];
  const int bid = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int tile = bid * NUM_WAVES + wave, c = lane & 15, kg = lane >> 4;
  const int v0 = tile * 16 + kg * 4, cols = 2 * p.bs;
  const int ng = (p.bs + HB_K2_REQS - 1) / HB_K2_REQS;
  const int owner_row = bid * HB_K2_REQS;
  const unsigned epoch = BLD1(rsrc(p.ctl), 0, A_SC1);
  const auto part = rsrc(p.part_buf + PART_TOTAL_U32);
  const auto w2 = rsrc(p.markov_w2);
  v4i w2_cache[N_K32];
  if (tile * 16 < p.width) {
#pragma unroll
    for (int k = 0; k < N_K32; ++k)
      w2_cache[k] = BLD(w2, (tile * N_K32 + k) * 1024 + lane * 16, 0);
  }
  if (tid < p.bs) prev[2 * tid] = prev[2 * tid + 1] = p.anchor_tokens[tid];
  if (tid < HB_K2_REQS && owner_row + tid < p.bs) pool[tid].init(p.anchor_tokens[owner_row + tid]);
  bar();
#pragma nounroll
  for (int step = 0; step < p.gamma; ++step) {
    const auto flags = rsrc(p.flags + FLG_TOTAL_U32 + step * HB_STRIDE);
    for (int group = 0; group < ng; ++group) {
      const int first = group * MAX_BS, col = first + c;
      const int lr = tid >> 5, k8 = (tid & 31) * 8;
      if (first + lr < cols) {
        const uint16_t* src = p.markov_w1 + static_cast<size_t>(prev[first + lr]) * RANK_DIM;
        *reinterpret_cast<v4i*>(latent[lr] + k8) = *reinterpret_cast<const v4i*>(src + k8);
      }
      bar();
      uint64_t a = 0, b = 0;
      if (tile * 16 < p.width) {
        v4f acc = {};
        const uint16_t* lat = latent[col < cols ? c : 0] + kg * 4;
#pragma unroll
        for (int k = 0; k < N_K32; ++k) {
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w2_cache[k]),
              *reinterpret_cast<const v4s*>(lat + k * 32), acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w2_cache[k]),
              *reinterpret_cast<const v4s*>(lat + k * 32 + 16), acc, 0, 0, 0);
        }
        if (col < cols && (step || !(c & 1))) {
          const size_t row = static_cast<size_t>(col >> 1) * p.gamma + step;
          const auto* base = static_cast<const uint16_t*>(p.base_logits) + row * p.padded_width;
#pragma unroll
          for (int j = 0; j < 4; ++j) if (v0 + j < p.width)
            top2_fast_ins(a, b, encode_cand(bf2f(base[v0 + j]) + round_f32_to_bf16_f32(acc[j]),
                                            p.vocab_start + v0 + j));
        }
      }
      merge_k2(a, b, shfl_xor_u64(a, 16), shfl_xor_u64(b, 16));
      merge_k2(a, b, shfl_xor_u64(a, 32), shfl_xor_u64(b, 32));
      if (!kg) { wave_top[wave][c][0] = a; wave_top[wave][c][1] = b; }
      bar();
      if (!wave && lane < MAX_BS && col < cols) {
        a = wave_top[0][c][0]; b = wave_top[0][c][1];
#pragma unroll
        for (int w = 1; w < NUM_WAVES; ++w) merge_k2(a, b, wave_top[w][c][0], wave_top[w][c][1]);
        const v4i pk = __builtin_bit_cast(v4i, (ulonglong2){a, b});
        __builtin_amdgcn_raw_buffer_store_b128(pk, part, (col * GRID_WGS + bid) * 16, 0, A_SC1);
      }
    }
    if (!wave) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (!lane) __builtin_amdgcn_raw_buffer_store_b32(epoch, flags, bid * 4, 0, A_SC1);
    }

    if (bid < ng) {
      if (tid < gridDim.x) hb_wait<A_SC1>(flags, tid * 4, epoch, p.ctl);
      bar();
      for (int k = 0; k < 2; ++k) {
        const int lc = 2 * wave + k, col = owner_row * 2 + lc;
        if (col < cols) {
          uint64_t a = 0, b = 0;
          for (int g = lane; g < gridDim.x; g += 64) {
            const auto pk = __builtin_bit_cast(ulonglong2, BLD(part, (col * GRID_WGS + g) * 16, A_SC1));
            merge_k2(a, b, pk.x, pk.y);
          }
#pragma unroll
          for (int m = 1; m <= 32; m *= 2) merge_k2(a, b, shfl_xor_u64(a, m), shfl_xor_u64(b, m));
          if (!lane) { top[lc][0] = a; top[lc][1] = b; }
        }
      }
      bar();
      if (!wave) {
        const bool active = lane < MAX_BS && 2 * owner_row + lane < cols;
        if (!p.skip_ar && p.tp > 1) {
          const int base = (bid + 1) * IPC_BYTES + (epoch & IPC_SLOT_MASK) * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE;
          uint64_t a = active ? top[lane][0] : 0, b = active ? top[lane][1] : 0;
          if (active) for (int peer = 0; peer < p.tp; ++peer) if (peer != p.rank) {
            __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, (ulonglong2){a, b}),
                rsrc(p.ipc[peer]), base + p.rank * IPC_PEER_STRIDE + lane * 16, 0, A_SYS);
          }
          hb_exchange_barrier(p, flags, step, epoch, ng);
          if (active) {
            const auto src = rsrc(p.ipc[p.rank]);
            for (int peer = 0; peer < p.tp; ++peer) if (peer != p.rank) {
              const auto pk = __builtin_bit_cast(ulonglong2, BLD(src, base + peer * IPC_PEER_STRIDE + lane * 16, A_SYS));
              merge_k2(a, b, pk.x, pk.y);
            }
            top[lane][0] = a; top[lane][1] = b;
          }
          __builtin_amdgcn_wave_barrier();
        }
        if (lane < HB_K2_REQS && owner_row + lane < p.bs) {
          int* next = prev + 2 * (owner_row + lane);
          pool[lane].extend(step, top + 2 * lane, next);
          if (step + 1 < p.gamma) {
            __builtin_amdgcn_raw_buffer_store_b64((v2i){next[0], next[1]}, flags,
                (HB_NEXT + 2 * (owner_row + lane)) * 4, 0, A_SC1);
          }
        }
        if (step + 1 < p.gamma) {
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          if (!lane) __builtin_amdgcn_raw_buffer_store_b32(epoch, flags, (HB_READY + bid * 16) * 4, 0, A_SC1);
        }
      }
    }
    if (step + 1 < p.gamma) {
      if (tid < ng) hb_wait<A_SC1>(flags, (HB_READY + tid * 16) * 4, epoch, p.ctl);
      bar();
      if (tid < cols) prev[tid] = BLD1(flags, (HB_NEXT + tid) * 4, A_SC1);
      bar();
    }
  }
  if (bid < ng) {
    bar();
    if (owner_row + wave < p.bs) {
      const auto& s = pool[wave];
      finalize_tree_bestfirst_wave64<TREE_W, K2Pool::CAP>(owner_row + wave, s.size, p.gamma, 0,
          s.tok, s.par, s.dep, s.prob, chosen[wave], tree_idx[wave],
          reinterpret_cast<int32_t*>(p.verify_ids_out), p.draft_tokens_out, lane);
    }
    if (!bid && !tid) __builtin_amdgcn_raw_buffer_store_b32(epoch + 1, rsrc(p.ctl), 0, 0, A_SC1);
  }
}

// One wave exchanges sorted candidate lists. Buffer resources are wave-scalar;
// use lane-varying global addresses for the multicast, retaining system scope
// and draining all payload stores before issuing any epoch stores.
template <int K, int MAX_COLS>
__device__ __forceinline__ void tree_exchange(const MarkovDraftParams& p, int step, unsigned epoch,
                                             int cols, uint64_t (&local)[MAX_COLS][K], int lane) {
  constexpr int COLS_PER_GROUP = K == 4 ? 4 : 8;
  const int base = (epoch & IPC_SLOT_MASK) * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE;
  const int own = base + p.rank * IPC_PEER_STRIDE;
  const int peer = lane >> 3;
  if (peer < p.tp && peer != p.rank) {
#pragma unroll
    for (int i = 0; i < MAX_COLS * K / 2; i += 8) {
      const int pair = i + (lane & 7), col = pair / (K / 2), q = pair * 2 % K;
      if (col < cols) {
        const v2i a = __builtin_bit_cast(v2i, local[col][q]);
        const v2i b = __builtin_bit_cast(v2i, local[col][q + 1]);
        const v4i payload = {a.x, a.y, b.x, b.y};
        asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1"
                     :: "v"(p.ipc[peer] + own + pair * 16), "v"(payload) : "memory");
      }
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  const auto self = rsrc(p.ipc[p.rank]);
  if (lane < p.tp && lane != p.rank) {
    asm volatile("global_store_dword %0, %1, off sc0 sc1"
                 :: "v"(p.ipc[lane] + own + IPC_FLAG_OFF), "v"(epoch) : "memory");
    hb_wait<A_SYS, false>(self, base + lane * IPC_PEER_STRIDE + IPC_FLAG_OFF, epoch, p.ctl);
  }
  __builtin_amdgcn_wave_barrier();
  const int src = lane / COLS_PER_GROUP;
  for (int first = 0; first < cols; first += COLS_PER_GROUP) {
    const int col = first + lane % COLS_PER_GROUP;
    uint64_t keys[K] = {};
    if (src < p.tp && col < cols) {
      if (src == p.rank) {
#pragma unroll
        for (int i = 0; i < K; ++i) keys[i] = local[col][i];
      } else {
#pragma unroll
        for (int i = 0; i < K; i += 2) {
          const v4i x = BLD(self, base + src * IPC_PEER_STRIDE + (col * K + i) * 8, A_SYS);
          keys[i] = __builtin_bit_cast(uint64_t, (v2i){x.x, x.y});
          keys[i + 1] = __builtin_bit_cast(uint64_t, (v2i){x.z, x.w});
        }
      }
    }
#pragma unroll
    for (int m = COLS_PER_GROUP; m < TP * COLS_PER_GROUP; m *= 2) {
      if constexpr (K == 2) {
        top2_fast_mrg(keys[0], keys[1], shfl_xor_u64(keys[0], m), shfl_xor_u64(keys[1], m));
      } else {
        Top4Cand a = {{keys[0], keys[1], keys[2], keys[3]}};
        const Top4Cand other = shfl_xor_top4(a, m);
        top4_merge(a, other);
        // Real shards are disjoint, but identical encoded candidates from
        // overlapping peer lists must still count once (as in top4_insert).
        if ((a.v[1] && a.v[0] == a.v[1]) || (a.v[2] && a.v[1] == a.v[2]) ||
            (a.v[3] && a.v[2] == a.v[3])) {
          a = {{keys[0], keys[1], keys[2], keys[3]}};
#pragma unroll
          for (int i = 0; i < 4; ++i) top4_insert(a, other.v[i]);
        }
#pragma unroll
        for (int i = 0; i < K; ++i) keys[i] = a.v[i];
      }
    }
    if (!src && col < cols) {
#pragma unroll
      for (int i = 0; i < K; ++i) local[col][i] = keys[i];
    }
  }
  __builtin_amdgcn_wave_barrier();
}
__device__ __forceinline__ void merge_mz(float& m, float& z, float om, float oz) {
  if (oz <= 0.f) return;
  if (z <= 0.f) { m = om; z = oz; return; }
  const float mx = fmaxf(m, om);
  z = z * __expf(fmaxf(m - mx, -40.f)) + oz * __expf(fmaxf(om - mx, -40.f));
  m = mx;
}

// Exchange Top-4 candidates AND exact full-vocab softmax (m, z) per parent across TP peers!
// Uses the existing unused 64B IPC_TOP2_OFF (+320..+383) inside IPC_PEER_STRIDE (0 extra bytes!).
template <int MAX_COLS>
__device__ __noinline__ void tree_exchange_k4_mz(
    const MarkovDraftParams& p, int step, unsigned epoch, int cols,
    uint64_t (&local)[MAX_COLS][4], float (&loc_m)[MAX_COLS], float (&loc_z)[MAX_COLS], int lane) {
  constexpr int COLS_PER_GROUP = 4;
  const int base = (epoch & IPC_SLOT_MASK) * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE;
  const int own = base + p.rank * IPC_PEER_STRIDE;
  const int peer = lane >> 3;
  if (peer < p.tp && peer != p.rank) {
    const int pair = lane & 7;  // 8 pairs = 4 cols * 2 pairs (all 16 candidates!)
    const int col = pair >> 1, q = (pair & 1) << 1;
    if (col < cols) {
      const v2i a = __builtin_bit_cast(v2i, local[col][q]);
      const v2i b = __builtin_bit_cast(v2i, local[col][q + 1]);
      const v4i payload = {a.x, a.y, b.x, b.y};
      asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1"
                   :: "v"(p.ipc[peer] + own + pair * 16), "v"(payload) : "memory");
    }
    if ((lane & 7) < cols) {
      const int mc = lane & 7;
      const v2i mz_pk = {__float_as_int(loc_m[mc]), __float_as_int(loc_z[mc])};
      asm volatile("global_store_dwordx2 %0, %1, off sc0 sc1"
                   :: "v"(p.ipc[peer] + own + IPC_TOP2_OFF + mc * 8), "v"(mz_pk) : "memory");
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  const auto self = rsrc(p.ipc[p.rank]);
  if (lane < p.tp && lane != p.rank) {
    asm volatile("global_store_dword %0, %1, off sc0 sc1"
                 :: "v"(p.ipc[lane] + own + IPC_FLAG_OFF), "v"(epoch) : "memory");
    hb_wait<A_SYS, false>(self, base + lane * IPC_PEER_STRIDE + IPC_FLAG_OFF, epoch, p.ctl);
  }
  __builtin_amdgcn_wave_barrier();
  const int src = lane / COLS_PER_GROUP;
  const int col = lane % COLS_PER_GROUP;
  uint64_t keys[4] = {};
  float my_m = -1e30f, my_z = 0.f;
  if (src < p.tp && col < cols) {
    if (src == p.rank) {
#pragma unroll
      for (int i = 0; i < 4; ++i) keys[i] = local[col][i];
      my_m = loc_m[col]; my_z = loc_z[col];
    } else {
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const v4i x = BLD(self, base + src * IPC_PEER_STRIDE + (col * 4 + i) * 8, A_SYS);
        keys[i] = __builtin_bit_cast(uint64_t, (v2i){x.x, x.y});
        keys[i + 1] = __builtin_bit_cast(uint64_t, (v2i){x.z, x.w});
      }
      const v2i mz = BLD2(self, base + src * IPC_PEER_STRIDE + IPC_TOP2_OFF + col * 8, A_SYS);
      my_m = __int_as_float(mz.x); my_z = __int_as_float(mz.y);
    }
  }
#pragma unroll
  for (int m = COLS_PER_GROUP; m < TP * COLS_PER_GROUP; m *= 2) {
    Top4Cand a = {{keys[0], keys[1], keys[2], keys[3]}};
    const Top4Cand other = shfl_xor_top4(a, m);
    top4_merge(a, other);
    if ((a.v[1] && a.v[0] == a.v[1]) || (a.v[2] && a.v[1] == a.v[2]) ||
        (a.v[3] && a.v[2] == a.v[3])) {
      a = {{keys[0], keys[1], keys[2], keys[3]}};
#pragma unroll
      for (int i = 0; i < 4; ++i) top4_insert(a, other.v[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) keys[i] = a.v[i];
    merge_mz(my_m, my_z, __shfl_xor(my_m, m), __shfl_xor(my_z, m));
  }
  if (!src && col < cols) {
#pragma unroll
    for (int i = 0; i < 4; ++i) local[col][i] = keys[i];
    loc_m[col] = my_m; loc_z[col] = my_z;
  }
  __builtin_amdgcn_wave_barrier();
}

template <int TREE_W>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(2, 4)))
dsv41_markov_tree_k2_kernel(MarkovDraftParams p) {
  static_assert(TREE_W >= 6 && TREE_W <= 16, "TREE_W must be in 6..16");
  constexpr int K_BEAM = 2;
  constexpr int MAX_TREE_BS = 8;                  // up to 8 reqs * 2 beam cols = 16 MFMA cols (1 SINGLE LAUNCH for B=8!)
  constexpr int MAX_COLS = MAX_TREE_BS * K_BEAM;  // 16 active MFMA columns (all inside ONE 16-col BF16 MFMA!)
  constexpr int MAX_POOL = K2Pool::CAP;

  __shared__ uint16_t s_lat[MAX_COLS][RANK_DIM];        // 4096 B
  __shared__ uint64_t s_wtop[NUM_WAVES][MAX_COLS][2];   // 1024 B (Top-2 u64 per col!)
  __shared__ uint64_t s_loc_top[MAX_COLS][2];           //  128 B
  __shared__ int s_prev[MAX_COLS];                      //   32 B
  __shared__ K2Pool pools[MAX_TREE_BS];
  __shared__ int s_chosen_pool[MAX_TREE_BS][TREE_W];
  __shared__ int s_pool_to_tree[MAX_TREE_BS][MAX_POOL];
  __shared__ MarkovDraftParams s_p;
  __shared__ unsigned s_epoch;
  const int bid        = blockIdx.x;
  const int active_wgs = gridDim.x;
  const int tid        = threadIdx.x;
  const int wave       = tid >> 6;
  const int lane       = tid & 63;
  const int kg         = lane >> 4;
  const int c          = lane & 15;

  const int bs = p.bs;  // 1..4
  const int gamma = p.gamma;  // 5
  const int width = p.width;
  const int padded_width = p.padded_width;
  const int vocab_start = p.vocab_start;
  const int n_tiles = (width + 15) >> 4;
  const int wave_id = bid * NUM_WAVES + wave;
  const bool has_w2_cached = (wave_id < n_tiles) && (wave_id * 16 < width);

  v4i w2_cache[N_K32];
  if (has_w2_cached) {
    const auto r_w2_base = rsrc(p.markov_w2);
    const uint32_t w_tile_off = (uint32_t)((size_t)wave_id * (size_t)(N_K32 * 1024u) + (size_t)lane * 16u);
#pragma unroll
    for (int k32 = 0; k32 < N_K32; k32++) {
      w2_cache[k32] = BLD(r_w2_base, w_tile_off + (uint32_t)(k32 * 1024u), 0);
    }
  }
  if (tid == 0) {
    s_p = p;
    s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  }
  if (tid < bs) {
    const int anc = (int)p.anchor_tokens[tid];
    s_prev[tid * K_BEAM + 0] = anc;
    s_prev[tid * K_BEAM + 1] = anc;
    if (bid == 0) pools[tid].init(anc);
  }
  bar();

#pragma nounroll
  for (int step = 0; step < gamma; step++) {
    const int k_cur = (step == 0) ? 1 : K_BEAM;
    const int n_cols = bs * K_BEAM;
    const int req_c = c >> 1;
    const int k_c   = c & 1;
    const bool col_active = (c < n_cols) && (k_c < k_cur);
    const int tok0_bs1 = (bs == 1) ? s_prev[0] : 0;
    const int tok1_bs1 = (bs == 1) ? s_prev[1] : 0;
    if (bs > 1) {
      if (tid < n_cols * (RANK_DIM / 8)) {
        const int r = tid >> 5;
        const int k8 = tid & 31;
        const int tok = s_prev[r];
        const v4i v = *reinterpret_cast<const v4i*>(s_p.markov_w1 + (size_t)tok * RANK_DIM + k8 * 8);
        *reinterpret_cast<v4i*>(&s_lat[r][k8 * 8]) = v;
      }
      bar();
    }

    uint64_t t0 = 0ull, t1 = 0ull;
    if (wave_id < n_tiles) {
      const int v0 = wave_id * 16 + kg * 4;
      const int64_t row_step_off = col_active
          ? (((int64_t)req_c * (int64_t)gamma + (int64_t)step) * (int64_t)padded_width)
          : 0;
      const bool fast_base = col_active && (v0 + 4 <= width);
      v2i bv_bf16 = {0, 0};
      if (fast_base) {
        bv_bf16 = *reinterpret_cast<const v2i*>(
            reinterpret_cast<const uint16_t*>(s_p.base_logits) + row_step_off + v0);
      }
      v4f acc = {0.f, 0.f, 0.f, 0.f};
      if (has_w2_cached) {
        if (bs == 1) {
          const uint16_t* const w1_row = s_p.markov_w1 + (size_t)((c == 1) ? tok1_bs1 : tok0_bs1) * RANK_DIM;
          v4s b0k[N_K32], b1k[N_K32];
#pragma unroll
          for (int k32 = 0; k32 < N_K32; k32++) {
            b0k[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 +  0 + kg * 4);
            b1k[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 + 16 + kg * 4);
          }
#pragma unroll
          for (int k32 = 0; k32 < N_K32; k32++) {
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w2_cache[k32]), b0k[k32], acc, 0, 0, 0);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w2_cache[k32]), b1k[k32], acc, 0, 0, 0);
          }
        } else {
          const int rc = col_active ? c : 0;
#pragma unroll
          for (int k32 = 0; k32 < N_K32; k32++) {
            const v4s b0k = *reinterpret_cast<const v4s*>(&s_lat[rc][k32 * 32 +  0 + kg * 4]);
            const v4s b1k = *reinterpret_cast<const v4s*>(&s_lat[rc][k32 * 32 + 16 + kg * 4]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w2_cache[k32]), b0k, acc, 0, 0, 0);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w2_cache[k32]), b1k, acc, 0, 0, 0);
          }
        }
      }
      if (col_active) {
        if (fast_base) {
          top2_fast_ins(t0, t1, encode_cand(bf2f((uint32_t)bv_bf16.x & 0xffffu) + round_f32_to_bf16_f32(acc[0]), v0 + 0 + vocab_start));
          top2_fast_ins(t0, t1, encode_cand(bf2f((uint32_t)bv_bf16.x >> 16)     + round_f32_to_bf16_f32(acc[1]), v0 + 1 + vocab_start));
          top2_fast_ins(t0, t1, encode_cand(bf2f((uint32_t)bv_bf16.y & 0xffffu) + round_f32_to_bf16_f32(acc[2]), v0 + 2 + vocab_start));
          top2_fast_ins(t0, t1, encode_cand(bf2f((uint32_t)bv_bf16.y >> 16)     + round_f32_to_bf16_f32(acc[3]), v0 + 3 + vocab_start));
        } else if (v0 < width) {
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const int v = v0 + r;
            if (v < width) {
              const float xv = bf2f(reinterpret_cast<const uint16_t*>(s_p.base_logits)[row_step_off + v])
                  + round_f32_to_bf16_f32(acc[r]);
              top2_fast_ins(t0, t1, encode_cand(xv, v + vocab_start));
            }
          }
        }
      }
    }

    top2_fast_mrg(t0, t1, shfl_xor_u64(t0, 16), shfl_xor_u64(t1, 16));
    top2_fast_mrg(t0, t1, shfl_xor_u64(t0, 32), shfl_xor_u64(t1, 32));
    if (kg == 0 && c < n_cols) {
      s_wtop[wave][c][0] = t0;
      s_wtop[wave][c][1] = t1;
    }
    bar();

    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);
    unsigned* step_flg = s_p.flags + (size_t)(par * MAX_GAMMA + step) * FLG_STEP_STRIDE;
    const auto r_part = rsrc(s_p.part_buf + (size_t)par * MAX_BS * GRID_WGS * 4);
    if (wave == 0) {
      if (lane < n_cols) {
        uint64_t a0 = s_wtop[0][lane][0], a1 = s_wtop[0][lane][1];
#pragma unroll
        for (int w = 1; w < NUM_WAVES; w++) {
          top2_fast_mrg(a0, a1, s_wtop[w][lane][0], s_wtop[w][lane][1]);
        }
        const v4i pk = {(int)(uint32_t)a0, (int)(uint32_t)(a0 >> 32),
                        (int)(uint32_t)a1, (int)(uint32_t)(a1 >> 32)};
        __builtin_amdgcn_raw_buffer_store_b128(pk, r_part, (uint32_t)((lane * GRID_WGS + bid) * 16), 0, A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0 && bid != 0) {
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(step_flg), (uint32_t)((FLG_WG_DONE + bid) * 4), 0, A_SC1);
      }
    }

    if (bid == 0) {
      const auto r_flg = rsrc(step_flg);
      if (tid > 0 && tid < active_wgs) {
        const uint32_t foff = (uint32_t)((FLG_WG_DONE + tid) * 4);
        unsigned f = (unsigned)BLD1(r_flg, foff, A_SC1);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(r_flg, foff, A_SC1);
        }
      }
      bar();
      // 8 waves handle up to 16 columns (2 cols/wave -> wave*2 + 0, wave*2 + 1) in parallel!
      for (int c_sub = 0; c_sub < 2; c_sub++) {
        const int col_id = wave * 2 + c_sub;
        if (col_id < n_cols) {
          uint64_t a0 = 0ull, a1 = 0ull;
          for (int g = lane; g < active_wgs; g += 64) {
            const v4i pk = BLD(r_part, (uint32_t)((col_id * GRID_WGS + g) * 16), A_SC1);
            top2_fast_mrg(a0, a1, ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x,
                                  ((uint64_t)(uint32_t)pk.w << 32) | (uint32_t)pk.z);
          }
#pragma unroll
          for (int m = 1; m <= 32; m <<= 1) {
            top2_fast_mrg(a0, a1, shfl_xor_u64(a0, m), shfl_xor_u64(a1, m));
          }
          if (lane == 0) { s_loc_top[col_id][0] = a0; s_loc_top[col_id][1] = a1; }
        }
      }
      bar();
      if (wave == 0) {
        if (!s_p.skip_ar && s_p.tp > 1) tree_exchange(s_p, step, epoch, n_cols, s_loc_top, lane);

        if (lane < bs) {
          const int r = lane;
          auto& pool = pools[r];
          pool.extend(step, s_loc_top + r * K_BEAM, s_prev + r * K_BEAM);
          s_p.draft_tokens_out[(int64_t)r * gamma + step] = (int64_t)decode_cand_idx(s_loc_top[r * K_BEAM + 0][0]);

          if (step + 1 < gamma) {
            for (int k = 0; k < K_BEAM; k++) {
              __builtin_amdgcn_raw_buffer_store_b32(
                  s_prev[r * K_BEAM + k], r_flg, (uint32_t)((FLG_NEXT_TOK + r * K_BEAM + k) * 4), 0, A_SC1);
            }
          } else if (bs > 1 && s_p.verify_ids_out != nullptr) {
            finalize_tree_bestfirst<TREE_W, MAX_POOL>(
                r, pool.size, gamma, s_p.base_is_fp32,
                pool.tok, pool.par, pool.dep, pool.prob,
                s_chosen_pool[r], s_pool_to_tree[r],
                reinterpret_cast<int32_t*>(s_p.verify_ids_out), s_p.draft_tokens_out);
          }
        }
        if (bs == 1 && step + 1 == gamma && s_p.verify_ids_out != nullptr) {
          __builtin_amdgcn_wave_barrier();
          const auto& pool = pools[0];
          if (__any(lane < pool.size && !isfinite(pool.prob[lane]))) {
            if (lane == 0) finalize_tree_bestfirst<TREE_W, MAX_POOL>(0, pool.size, gamma, s_p.base_is_fp32,
                pool.tok, pool.par, pool.dep, pool.prob, s_chosen_pool[0], s_pool_to_tree[0],
                reinterpret_cast<int32_t*>(s_p.verify_ids_out), s_p.draft_tokens_out);
          } else {
            finalize_tree_bestfirst_wave64<TREE_W, MAX_POOL>(0, pool.size, gamma, s_p.base_is_fp32,
                pool.tok, pool.par, pool.dep, pool.prob, s_chosen_pool[0], s_pool_to_tree[0],
                reinterpret_cast<int32_t*>(s_p.verify_ids_out), s_p.draft_tokens_out, lane);
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (step + 1 < gamma) {
          if (lane < 8) {
            __builtin_amdgcn_raw_buffer_store_b32(
                (int)epoch, r_flg, (uint32_t)((FLG_RDY_BASE + lane * 16) * 4), 0, A_SC1);
          }
        } else if (lane == 0) {
          __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(s_p.ctl), 0, 0, A_SC1);
        }
      }
      if (step + 1 < gamma) bar();
    } else if (step + 1 < gamma) {
      const auto r_flg = rsrc(step_flg);
      if (wave == 0) {
        if (lane == 0) {
          const uint32_t roff = (uint32_t)((FLG_RDY_BASE + (bid & 7) * 16) * 4);
          unsigned rv = (unsigned)BLD1(r_flg, roff, A_SC1);
          for (int spin = 0; rv != epoch; spin++) {
            if (spin > (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
            asm volatile("" ::: "memory");
            if (spin >= 512) __builtin_amdgcn_s_sleep(1);
            rv = (unsigned)BLD1(r_flg, roff, A_SC1);
          }
        }
        __builtin_amdgcn_wave_barrier();
        if (lane < n_cols) {
          s_prev[lane] = (int)BLD1(r_flg, (uint32_t)((FLG_NEXT_TOK + lane) * 4), A_SC1);
        }
      }
      bar();
    }
  }
}

// ============================================================================
// GPU-Resident K=4 Parallel-Beam Top-4 Markov Speculative Tree Kernel (B == 1)
// ============================================================================
// Expands K_BEAM = 4 parents x Top-4 children = 16 candidates/level inside ONE 16-col BF16 MFMA!
// The 16 candidates occupy 128 bytes of the existing IPC payload; each parent
// uses two 16-byte partial slots in the existing WG reduction scratch.
// Unlocks 75.2% Top-4 Markov recall at depth 0 (vs 53.0% Top-2) and 73.5% at depth 1!
// The beam sort already ordered each expansion by probability. Merge the four
// 16-node levels in wave quarters, then merge the four children of the root.
// Probability is nonincreasing on every path, so (probability, earlier pool
// index) is exactly the best-first order, including depth and insertion ties.
template <int W, int CAP>
__device__ __noinline__ void finalize_k4(int psz, int gamma, int pct, const int* start,
    const int* tok, const int* par, const int* dep, const float* prob,
    int* chosen, int* tree_idx, int32_t* out, int64_t* draft, int lane) {
  // Keep the general best-first algorithm for longer trees or a rounded edge
  // with child > parent. The fast path never assumes approximate FP ordering.
  bool inverted = false;
  for (int i = lane + 1; i < psz; i += 64) inverted |= !(prob[i] <= prob[par[i]]);
  if (gamma > 5 || __any(inverted)) {
    finalize_tree_bestfirst_wave64<W, CAP>(0, psz, gamma, pct, tok, par, dep, prob,
                                           chosen, tree_idx, out, draft, lane);
    return;
  }
  const int q = lane & 15;
  auto key = [&](int level, int pos) -> uint64_t {
    if (level >= gamma) return 0;
    const int id = start[level] + pos;
    if (id >= start[level + 1]) return 0;
    return (uint64_t(__float_as_uint(prob[id])) << 32) | uint32_t(255 - id);
  };
  uint64_t v = key(1 + (lane >> 4), q);
  auto merge = [&](uint64_t reversed) {
    v = max(v, reversed);
#pragma unroll
    for (int d = 8; d; d >>= 1) {
      const uint64_t other = shfl_xor_u64(v, d);
      v = (q & d) ? min(v, other) : max(v, other);
    }
  };
  merge(shfl_xor_u64(v, 31));
  merge(shfl_xor_u64(v, 47));
  merge(key(0, 15 - q));
  const int j = lane + 1;
  const bool take = j < W && v && (j == 1 || pct <= 0 ||
                      __uint_as_float(uint32_t(v >> 32)) >= float(pct) * 0.01f);
  const int id = 255 - int(v & 255);
  if (lane == 0) tree_idx[0] = 0;
  if (take) tree_idx[id] = j;
  __builtin_amdgcn_wave_barrier();
  if (j < W) {
    out[j] = take ? tok[id] : 0;
    out[W + j] = take ? tree_idx[par[id]] : -2;
    out[2 * W + j] = take ? dep[id] : 0;
    out[3 * W + j] = take ? __float_as_int(prob[id]) : 0;
  }
  if (lane == 0) {
    out[0] = tok[0]; out[W] = -1; out[2 * W] = 0; out[3 * W] = __float_as_int(1.f);
    int d = gamma;
    while (d && start[d - 1] == psz) --d;
    for (int i = d ? start[d - 1] : 0; i > 0; i = par[i]) draft[dep[i] - 1] = tok[i];
  }
}

template <int TREE_W>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(3, 8)))
dsv41_markov_tree_k4_kernel(MarkovDraftParams p) {
  static_assert(TREE_W >= 8 && TREE_W <= 16, "TREE_W must be in 8..16");
  constexpr int K_BEAM = 4;
  constexpr int MAX_POOL = 128; // supports gamma <= 10 (1 + 4 + 9*12 = 113 <= 128)

  __shared__ uint64_t s_wtop[NUM_WAVES][K_BEAM][4];  // 1024 B (Top-4 u64 per parent!)
  __shared__ float s_wm[NUM_WAVES][K_BEAM];          //  128 B (exact max logit per wave)
  __shared__ float s_wz[NUM_WAVES][K_BEAM];          //  128 B (exact sum exp per wave)
  __shared__ uint64_t s_loc_top[K_BEAM][4];          //  128 B
  __shared__ float s_loc_m[K_BEAM];                  //   16 B
  __shared__ float s_loc_z[K_BEAM];                  //   16 B
  __shared__ v4i s_lat[K_BEAM][RANK_DIM / 8];        // one coalesced W1 row load per parent/WG
  __shared__ int s_prev[K_BEAM];                     //   16 B
  __shared__ int s_pool_tok[MAX_POOL];
  __shared__ int s_pool_par[MAX_POOL];
  __shared__ int s_pool_dep[MAX_POOL];
  __shared__ float s_pool_prob[MAX_POOL];
  __shared__ int s_level_start[12];  // start of each expansion up to gamma=10
  __shared__ int s_front_id[K_BEAM];
  __shared__ int s_chosen_pool[TREE_W];
  __shared__ int s_pool_to_tree[MAX_POOL];
  __shared__ MarkovDraftParams s_p;
  __shared__ unsigned s_epoch;

  const int bid        = blockIdx.x;
  const int active_wgs = gridDim.x;
  const int tid        = threadIdx.x;
  const int wave       = tid >> 6;
  const int lane       = tid & 63;
  const int kg         = lane >> 4;
  const int c          = lane & 15;

  const int gamma = p.gamma;
  const int width = p.width;
  const int padded_width = p.padded_width;
  const int vocab_start = p.vocab_start;
  const int n_tiles = (width + 15) >> 4;
  const int wave_id = bid * NUM_WAVES + wave;
  const bool has_w2_cached = (wave_id < n_tiles) && (wave_id * 16 < width);

  v4i w2_cache[N_K32];
  if (has_w2_cached) {
    const auto r_w2_base = rsrc(p.markov_w2);
    const uint32_t w_tile_off = (uint32_t)((size_t)wave_id * (size_t)(N_K32 * 1024u) + (size_t)lane * 16u);
#pragma unroll
    for (int k32 = 0; k32 < N_K32; k32++) {
      w2_cache[k32] = BLD(r_w2_base, w_tile_off + (uint32_t)(k32 * 1024u), 0);
    }
  }
  if (tid == 0) {
    s_p = p;
    s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
    const int anc = (int)p.anchor_tokens[0];
    for (int k = 0; k < K_BEAM; k++) s_prev[k] = anc;
    if (bid == 0) {
      s_pool_tok[0] = anc; s_pool_par[0] = -1; s_pool_dep[0] = 0; s_pool_prob[0] = 1.0f;
      s_front_id[0] = 0; s_front_id[1] = -1; s_front_id[2] = -1; s_front_id[3] = -1;
    }
  }
  bar();
  int pool_size = 1;  // only WG0 wave0 extends the pool

#pragma nounroll
  for (int step = 0; step < gamma; step++) {
    const int k_cur = (step == 0) ? 1 : K_BEAM;
    const bool col_active = (c < k_cur);
    if (tid < k_cur * (RANK_DIM / 8)) {
      const int parent = tid / (RANK_DIM / 8), chunk = tid % (RANK_DIM / 8);
      s_lat[parent][chunk] = reinterpret_cast<const v4i*>(
          s_p.markov_w1 + (size_t)s_prev[parent] * RANK_DIM)[chunk];
    }
    bar();

    Top4Cand loc = {{0ull, 0ull, 0ull, 0ull}};
    if (wave_id < n_tiles) {
      const int v0 = wave_id * 16 + kg * 4;
      const int64_t row_step_off = col_active ? ((int64_t)step * (int64_t)padded_width) : 0;
      const bool fast_base = col_active && (v0 + 4 <= width);
      v2i bv_bf16 = {0, 0};
      if (fast_base) {
        bv_bf16 = *reinterpret_cast<const v2i*>(
            reinterpret_cast<const uint16_t*>(s_p.base_logits) + row_step_off + v0);
      }
      v4f acc = {0.f, 0.f, 0.f, 0.f};
      if (has_w2_cached) {
        const uint16_t* const w1_row = reinterpret_cast<const uint16_t*>(s_lat[col_active ? c : 0]);
        v4s b0k[N_K32], b1k[N_K32];
#pragma unroll
        for (int k32 = 0; k32 < N_K32; k32++) {
          b0k[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 +  0 + kg * 4);
          b1k[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 + 16 + kg * 4);
        }
#pragma unroll
        for (int k32 = 0; k32 < N_K32; k32++) {
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w2_cache[k32]), b0k[k32], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w2_cache[k32]), b1k[k32], acc, 0, 0, 0);
        }
      }
      if (col_active) {
        float loc_m = -1e30f, loc_z = 0.f;
        const int inv_t_pct = (s_p.base_is_fp32 >> 8) & 0xfff;
        const float inv_t = (inv_t_pct > 0) ? ((float)inv_t_pct * 0.01f) : 1.0f;
        if (fast_base) {
          const float x0 = (bf2f((uint32_t)bv_bf16.x & 0xffffu) + round_f32_to_bf16_f32(acc[0])) * inv_t;
          const float x1 = (bf2f((uint32_t)bv_bf16.x >> 16)     + round_f32_to_bf16_f32(acc[1])) * inv_t;
          const float x2 = (bf2f((uint32_t)bv_bf16.y & 0xffffu) + round_f32_to_bf16_f32(acc[2])) * inv_t;
          const float x3 = (bf2f((uint32_t)bv_bf16.y >> 16)     + round_f32_to_bf16_f32(acc[3])) * inv_t;
          loc_m = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
          loc_z = __expf(fmaxf(x0 - loc_m, -40.f)) + __expf(fmaxf(x1 - loc_m, -40.f))
                + __expf(fmaxf(x2 - loc_m, -40.f)) + __expf(fmaxf(x3 - loc_m, -40.f));
          const uint64_t a = encode_cand(x0, v0 + vocab_start);
          const uint64_t b = encode_cand(x1, v0 + 1 + vocab_start);
          const uint64_t d = encode_cand(x2, v0 + 2 + vocab_start);
          const uint64_t e = encode_cand(x3, v0 + 3 + vocab_start);
          const uint64_t hi0 = max(a, b), lo0 = min(a, b), hi1 = max(d, e), lo1 = min(d, e);
          const uint64_t mid0 = min(hi0, hi1), mid1 = max(lo0, lo1);
          loc = {{max(hi0, hi1), max(mid0, mid1), min(mid0, mid1), min(lo0, lo1)}};
        } else if (v0 < width) {
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const int v = v0 + r;
            if (v < width) {
              const float xv = (bf2f(reinterpret_cast<const uint16_t*>(s_p.base_logits)[row_step_off + v])
                  + round_f32_to_bf16_f32(acc[r])) * inv_t;
              merge_mz(loc_m, loc_z, xv, 1.0f);
              top4_insert(loc, encode_cand(xv, v + vocab_start));
            }
          }
        }
        merge_mz(loc_m, loc_z, __shfl_xor(loc_m, 16), __shfl_xor(loc_z, 16));
        merge_mz(loc_m, loc_z, __shfl_xor(loc_m, 32), __shfl_xor(loc_z, 32));
        if (kg == 0) {
          s_wm[wave][c] = loc_m;
          s_wz[wave][c] = loc_z;
        }
      } else if (kg == 0 && c < k_cur) {
        s_wm[wave][c] = -1e30f;
        s_wz[wave][c] = 0.f;
      }
    } else if (kg == 0 && c < k_cur) {
      s_wm[wave][c] = -1e30f;
      s_wz[wave][c] = 0.f;
    }

    top4_merge(loc, shfl_xor_top4(loc, 16));
    top4_merge(loc, shfl_xor_top4(loc, 32));
    if (kg == 0 && c < k_cur) {
#pragma unroll
      for (int q = 0; q < 4; q++) s_wtop[wave][c][q] = loc.v[q];
    }
    bar();

    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);
    unsigned* step_flg = s_p.flags + (size_t)(par * MAX_GAMMA + step) * FLG_STEP_STRIDE;
    const auto r_part = rsrc(s_p.part_buf + (size_t)par * MAX_BS * GRID_WGS * 4);
    // Store 2 x 128-bit slots per active parent (4 parents * 2 = 8 <= MAX_BS=16!)
    if (wave == 0) {
      const int w = (lane >> 2) & 7, parent = lane & 3;
      Top4Cand acc4 = {};
      float wm = -1e30f, wz = 0.f;
      if (parent < k_cur) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc4.v[i] = s_wtop[w][parent][i];
        wm = s_wm[w][parent]; wz = s_wz[w][parent];
      }
#pragma unroll
      for (int dist = 4; dist <= 16; dist *= 2) {
        top4_merge(acc4, shfl_xor_top4(acc4, dist));
        merge_mz(wm, wz, __shfl_xor(wm, dist), __shfl_xor(wz, dist));
      }
      if (lane < k_cur) {
        const v4i pk0 = {(int)(uint32_t)acc4.v[0], (int)(uint32_t)(acc4.v[0] >> 32),
                         (int)(uint32_t)acc4.v[1], (int)(uint32_t)(acc4.v[1] >> 32)};
        const v4i pk1 = {(int)(uint32_t)acc4.v[2], (int)(uint32_t)(acc4.v[2] >> 32),
                         (int)(uint32_t)acc4.v[3], (int)(uint32_t)(acc4.v[3] >> 32)};
        const v4i pkz = {__float_as_int(wm), __float_as_int(wz), 0, 0};
        __builtin_amdgcn_raw_buffer_store_b128(pk0, r_part, (uint32_t)(((lane * 2 + 0) * GRID_WGS + bid) * 16), 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b128(pk1, r_part, (uint32_t)(((lane * 2 + 1) * GRID_WGS + bid) * 16), 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b128(pkz, r_part, (uint32_t)(((8 + lane) * GRID_WGS + bid) * 16), 0, A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0 && bid != 0) {
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(step_flg), (uint32_t)((FLG_WG_DONE + bid) * 4), 0, A_SC1);
      }
    }

    if (bid == 0) {
      const auto r_flg = rsrc(step_flg);
      if (tid > 0 && tid < active_wgs) {
        hb_wait<A_SC1, false>(r_flg, (FLG_WG_DONE + tid) * 4, epoch, s_p.ctl);
      }
      bar();
      {
        const int col = wave & 3;
        const int half = wave >> 2;
        if (col < k_cur) {
          auto load_top = [&](int g) -> Top4Cand {
            const v4i pk0 = BLD(r_part, (uint32_t)(((col * 2 + 0) * GRID_WGS + g) * 16), A_SC1);
            const v4i pk1 = BLD(r_part, (uint32_t)(((col * 2 + 1) * GRID_WGS + g) * 16), A_SC1);
            return {{__builtin_bit_cast(uint64_t, (v2i){pk0.x, pk0.y}),
                     __builtin_bit_cast(uint64_t, (v2i){pk0.z, pk0.w}),
                     __builtin_bit_cast(uint64_t, (v2i){pk1.x, pk1.y}),
                     __builtin_bit_cast(uint64_t, (v2i){pk1.z, pk1.w})}};
          };
          const int first = half * 64 + lane;
          Top4Cand acc4 = first < active_wgs ? load_top(first) : Top4Cand{};
          float gm = -1e30f, gz = 0.f;
          if (first < active_wgs) {
            const v2i mz0 = BLD2(r_part, (uint32_t)(((8 + col) * GRID_WGS + first) * 16), A_SC1);
            gm = __int_as_float(mz0.x); gz = __int_as_float(mz0.y);
          }
          for (int g = first + 128; g < active_wgs; g += 128) {
            top4_merge(acc4, load_top(g));
            const v2i mzg = BLD2(r_part, (uint32_t)(((8 + col) * GRID_WGS + g) * 16), A_SC1);
            merge_mz(gm, gz, __int_as_float(mzg.x), __int_as_float(mzg.y));
          }
          wave_top4_u64(acc4);
#pragma unroll
          for (int sh = 1; sh <= 32; sh <<= 1) merge_mz(gm, gz, __shfl_xor(gm, sh), __shfl_xor(gz, sh));
          if (lane == 0) {
#pragma unroll
            for (int q = 0; q < 4; q++) s_wtop[half][col][q] = acc4.v[q];
            s_wm[half][col] = gm; s_wz[half][col] = gz;
          }
        }
      }
      bar();
      if (wave == 0 && lane < k_cur) {
        Top4Cand acc4 = {{s_wtop[0][lane][0], s_wtop[0][lane][1], s_wtop[0][lane][2], s_wtop[0][lane][3]}};
        top4_merge(acc4, {{s_wtop[1][lane][0], s_wtop[1][lane][1], s_wtop[1][lane][2], s_wtop[1][lane][3]}});
        float gm = s_wm[0][lane], gz = s_wz[0][lane];
        merge_mz(gm, gz, s_wm[1][lane], s_wz[1][lane]);
#pragma unroll
        for (int q = 0; q < 4; q++) s_loc_top[lane][q] = acc4.v[q];
        s_loc_m[lane] = gm; s_loc_z[lane] = gz;
      }
      if (wave == 0) __builtin_amdgcn_wave_barrier();

      if (wave == 0) {
        if (!s_p.skip_ar && s_p.tp > 1) tree_exchange_k4_mz(s_p, step, epoch, k_cur, s_loc_top, s_loc_m, s_loc_z, lane);

        // 16-lane parallel EXACT full-vocab softmax + 4-stage warp bitonic sort in VGPRs!
        {
          const int n_tot = k_cur * 4;
          const int pi = lane >> 2;
          const int q  = lane & 3;
          float my_prob = -1.0f;
          int my_par = -1;
          int my_tok = NO_INDEX;
          if (lane < n_tot) {
            const int pid = s_front_id[pi];
            const float p_prob = s_pool_prob[pid];
            const float mg = s_loc_m[pi];
            const float zg = s_loc_z[pi];
            const int tk = decode_cand_idx(s_loc_top[pi][q]);
            const float lq = decode_ord_f32((uint32_t)(s_loc_top[pi][q] >> 32));
            if (tk != NO_INDEX) {
              const float ex = __expf(fmaxf(lq - mg, -30.f));
              my_prob = p_prob * ex * __builtin_amdgcn_rcpf(zg + 1e-12f);
              my_par = pid;
              my_tok = tk;
            }
          }
          int source = lane;
          auto bcmp = [&](int dist, int dir_mask) {
            const float op = __shfl_xor(my_prob, dist);
            const int other = __shfl_xor(source, dist);
            const bool dir = ((lane & dir_mask) == 0);
            const bool hi  = ((lane & dist) != 0);
            const bool swap = dir ? (hi ? (op < my_prob) : (op > my_prob))
                                  : (hi ? (op > my_prob) : (op < my_prob));
            if (swap) { my_prob = op; source = other; }
          };
          bcmp(1, 2);
          bcmp(2, 4); bcmp(1, 4);
          bcmp(4, 8); bcmp(2, 8); bcmp(1, 8);
          bcmp(8, 16); bcmp(4, 16); bcmp(2, 16); bcmp(1, 16);
          my_par = __shfl(my_par, source);
          my_tok = __shfl(my_tok, source);
          const int psz0 = pool_size;
          const uint64_t valid = __ballot(lane < 16 && my_tok != NO_INDEX);
          const int count = __popcll(valid);
          // With a partial vocabulary and non-finite probabilities the sort
          // can leave holes. Keep the valid candidates' relative order but
          // never publish a pool id that names an unwritten LDS slot.
          if (valid & (valid + 1)) {
            const int before = __popcll(valid & ((1ull << lane) - 1));
            const int dest = (valid >> lane) & 1 ? before : count + lane - before;
            my_tok = __builtin_amdgcn_ds_permute(dest * 4, my_tok);
            my_par = __builtin_amdgcn_ds_permute(dest * 4, my_par);
            my_prob = __int_as_float(__builtin_amdgcn_ds_permute(dest * 4, __float_as_int(my_prob)));
          }
          const int lvl_cap = (gamma > 5) ? 12 : 16;
          const int n_add = min(min(count, lvl_cap), MAX_POOL - psz0);
          pool_size += n_add;
          if (lane < n_add) {
            const int nid = psz0 + lane;
            s_pool_tok[nid]  = my_tok;
            s_pool_par[nid]  = my_par;
            s_pool_dep[nid]  = step + 1;
            s_pool_prob[nid] = my_prob;
          }
          const int first_tok = __shfl(my_tok, 0);
          if (lane < K_BEAM) {
            const int use_i = (lane < n_add) ? lane : 0;
            const int f_tok = (n_add > 0) ? (lane < n_add ? my_tok : first_tok) : s_prev[0];
            s_front_id[lane] = (n_add > 0) ? (psz0 + use_i) : s_front_id[0];
            s_prev[lane] = f_tok;
          }
          if (lane == 0) {
            if (step < 10) {
              s_level_start[step] = psz0;
              s_level_start[step + 1] = psz0 + n_add;
            }
            s_p.draft_tokens_out[step] = (int64_t)decode_cand_idx(s_loc_top[0][0]);
          }
          __builtin_amdgcn_wave_barrier();
          // Lossless early-exit: when max frontier prob < min_prob, no future step can add a kept node!
          const int min_pct_u = s_p.base_is_fp32 & 0xff;
          const bool early_stop = (step + 1 < gamma) && (step >= 1) && (min_pct_u > 0) &&
                                  (s_pool_prob[s_front_id[0]] < (float)min_pct_u * 0.01f);
          const bool is_final = (step + 1 == gamma) || early_stop;
          if (is_final && s_p.verify_ids_out != nullptr) {
            if (early_stop) {
              if (lane == 0) {
                for (int ks = step + 1; ks < gamma; ++ks) s_p.draft_tokens_out[ks] = (int64_t)s_prev[0];
              }
              finalize_tree_bestfirst_wave64<TREE_W, MAX_POOL>(
                  0, psz0 + n_add, gamma, min_pct_u,
                  s_pool_tok, s_pool_par, s_pool_dep, s_pool_prob,
                  s_chosen_pool, s_pool_to_tree,
                  reinterpret_cast<int32_t*>(s_p.verify_ids_out), s_p.draft_tokens_out, lane);
            } else {
              finalize_k4<TREE_W, MAX_POOL>(
                  psz0 + n_add, gamma, min_pct_u, s_level_start,
                  s_pool_tok, s_pool_par, s_pool_dep, s_pool_prob,
                  s_chosen_pool, s_pool_to_tree,
                  reinterpret_cast<int32_t*>(s_p.verify_ids_out), s_p.draft_tokens_out, lane);
            }
          }
          if (step + 1 < gamma) {
            if (lane < 8 * K_BEAM) {
              const uint32_t tok_w = early_stop ? 0xffffffffu : uint32_t(s_prev[lane % K_BEAM]);
              const auto word = (uint64_t(epoch) << 32) | uint64_t(tok_w);
              auto* line = reinterpret_cast<uint64_t*>(step_flg + FLG_RDY_BASE + (lane / K_BEAM) * 16);
              __hip_atomic_store(line + 1 + lane % K_BEAM, word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
          }
          if (is_final) {
            if (lane == 0) {
              asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
              __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(s_p.ctl), 0, 0, A_SC1);
            }
            if (early_stop) s_prev[0] = -1;
          }
        }
      }
      if (step + 1 < gamma) {
        bar();
        if (s_prev[0] < 0) break;
      }
    } else if (step + 1 < gamma) {
      if (wave == 0 && lane < K_BEAM) {
        const auto* line = reinterpret_cast<const uint64_t*>(step_flg + FLG_RDY_BASE + (bid & 7) * 16);
        const auto* slot = line + 1 + lane;
        uint64_t word = __hip_atomic_load(slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        for (int spin = 0; uint32_t(word >> 32) != epoch; ++spin) {
          if (spin == (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(2);
          word = __hip_atomic_load(slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_prev[lane] = int(uint32_t(word));
      }
      bar();
      if (s_prev[0] < 0) break;
    }
  }
}

// ============================================================================
// GPU-Resident Stochastic K=4 Without-Replacement Speculative Tree Kernel (B == 1)
// ============================================================================
// 100% distribution-exact for T > 0 lossless SpecInfer/Sequoia rejection sampling:
//   - Draws up to 4 DISTINCT children per frontier parent via exact Gumbel-Top-4
//     (without-replacement from q_u = softmax(logits / T), Kool et al. 2019).
//   - Stores exact unscaled FP32 draft logits into logits_out[dslot, :] and exact
//     8-GPU global (m_q, Z_q) into verify_ids_out[4*TREE_W + 2*dslot .. +1].
//   - Allocates TREE_W - 1 draft slots strictly from deterministic (step, budget,
//     1/Z_q, frontier_used) — ZERO dependence on sampled tokens => ZERO selection bias!
template <int TREE_W>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(2, 8)))
dsv41_markov_tree_k4_stoch_kernel(MarkovDraftParams p) {
  static_assert(TREE_W >= 8 && TREE_W <= 16, "TREE_W must be in 8..16");
  constexpr int K_BEAM = 4;
  constexpr int MAX_DSLOTS = 32;

  __shared__ uint64_t s_wtop[NUM_WAVES][K_BEAM][4];  // 1024 B (Gumbel-Top-4 u64 per parent)
  __shared__ float s_wm[NUM_WAVES][K_BEAM];          //  128 B (exact unperturbed max scaled logit)
  __shared__ float s_wz[NUM_WAVES][K_BEAM];          //  128 B (exact unperturbed sum exp)
  __shared__ uint64_t s_loc_top[K_BEAM][4];          //  128 B
  __shared__ float s_loc_m[K_BEAM];                  //   16 B
  __shared__ float s_loc_z[K_BEAM];                  //   16 B
  __shared__ v4i s_lat[K_BEAM][RANK_DIM / 8];
  __shared__ int s_prev[K_BEAM];
  __shared__ int s_front_id[K_BEAM];
  __shared__ int s_front_bud[K_BEAM];
  __shared__ int s_front_cnt;
  __shared__ int s_tree_tok[TREE_W];
  __shared__ int s_tree_par[TREE_W];
  __shared__ int s_tree_dep[TREE_W];
  __shared__ int s_tree_dslot[TREE_W];
  __shared__ float s_dslot_m[MAX_DSLOTS];
  __shared__ float s_dslot_z[MAX_DSLOTS];
  __shared__ int s_tree_sz;
  __shared__ float s_inv_t;
  __shared__ uint32_t s_offset_u32;
  __shared__ MarkovDraftParams s_p;
  __shared__ unsigned s_epoch;

  const int bid        = blockIdx.x;
  const int active_wgs = gridDim.x;
  const int tid        = threadIdx.x;
  const int wave       = tid >> 6;
  const int lane       = tid & 63;
  const int kg         = lane >> 4;
  const int c          = lane & 15;

  const int gamma = min(p.gamma, 8);
  const int width = p.width;
  const int padded_width = p.padded_width;
  const int vocab_start = p.vocab_start;
  const int n_tiles = (width + 15) >> 4;
  const int wave_id = bid * NUM_WAVES + wave;
  const bool has_w2_cached = (wave_id < n_tiles) && (wave_id * 16 < width);

  v4i w2_cache[N_K32];
  if (has_w2_cached) {
    const auto r_w2_base = rsrc(p.markov_w2);
    const uint32_t w_tile_off = (uint32_t)((size_t)wave_id * (size_t)(N_K32 * 1024u) + (size_t)lane * 16u);
#pragma unroll
    for (int k32 = 0; k32 < N_K32; k32++) {
      w2_cache[k32] = BLD(r_w2_base, w_tile_off + (uint32_t)(k32 * 1024u), 0);
    }
  }
  if (tid == 0) {
    s_p = p;
    s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
    s_offset_u32 = (p.offset_ptr != nullptr) ? (uint32_t)(p.offset_ptr[0] & 0xffffffffull) : 0u;
    const float temp = (p.temperatures != nullptr) ? p.temperatures[0] : 1.0f;
    const int dscale_pct = (p.base_is_fp32 >> 8) & 0xfff;
    const float dscale = (dscale_pct > 0) ? ((float)dscale_pct * 0.01f) : 1.0f;
    s_inv_t = dscale / fmaxf(temp, 1e-5f);
    const int a0 = (int)p.anchor_tokens[0];
#pragma unroll
    for (int k = 0; k < K_BEAM; k++) { s_prev[k] = a0; s_front_id[k] = 0; s_front_bud[k] = 0; }
    s_front_bud[0] = TREE_W - 1;
    s_front_cnt = 1;
    s_tree_sz = 1;
    s_tree_tok[0] = a0; s_tree_par[0] = -1; s_tree_dep[0] = 0; s_tree_dslot[0] = -1;
    for (int j = 1; j < TREE_W; ++j) {
      s_tree_tok[j] = 0; s_tree_par[j] = -2; s_tree_dep[j] = 0; s_tree_dslot[j] = -1;
    }
  }
  if (tid < MAX_DSLOTS) {
    s_dslot_m[tid] = 0.0f;
    s_dslot_z[tid] = 0.0f;
  }
  bar();

  const float inv_t = s_inv_t;
  const uint32_t offset_u32 = s_offset_u32;

#pragma nounroll
  for (int step = 0; step < gamma; step++) {
    const int k_cur = (step == 0) ? 1 : max(1, min(s_front_cnt, K_BEAM));
    const bool col_active = (c < k_cur);
    if (tid < k_cur * (RANK_DIM / 8)) {
      const int parent = tid / (RANK_DIM / 8), chunk = tid % (RANK_DIM / 8);
      s_lat[parent][chunk] = reinterpret_cast<const v4i*>(
          s_p.markov_w1 + (size_t)s_prev[parent] * RANK_DIM)[chunk];
    }
    bar();

    Top4Cand loc = {{0ull, 0ull, 0ull, 0ull}};
    if (wave_id < n_tiles) {
      const int v0 = wave_id * 16 + kg * 4;
      const int64_t row_step_off = col_active ? ((int64_t)step * (int64_t)padded_width) : 0;
      const bool fast_base = col_active && (v0 + 4 <= width);
      v2i bv_bf16 = {0, 0};
      if (fast_base) {
        bv_bf16 = *reinterpret_cast<const v2i*>(
            reinterpret_cast<const uint16_t*>(s_p.base_logits) + row_step_off + v0);
      }
      v4f acc = {0.f, 0.f, 0.f, 0.f};
      if (has_w2_cached) {
        const uint16_t* const w1_row = reinterpret_cast<const uint16_t*>(s_lat[col_active ? c : 0]);
        v4s b0k[N_K32], b1k[N_K32];
#pragma unroll
        for (int k32 = 0; k32 < N_K32; k32++) {
          b0k[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 +  0 + kg * 4);
          b1k[k32] = *reinterpret_cast<const v4s*>(w1_row + k32 * 32 + 16 + kg * 4);
        }
#pragma unroll
        for (int k32 = 0; k32 < N_K32; k32++) {
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(w2_cache[k32]), b0k[k32], acc, 0, 0, 0);
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(w2_cache[k32]), b1k[k32], acc, 0, 0, 0);
        }
      }
      if (col_active) {
        float loc_m = -1e30f, loc_z = 0.f;
        const int dslot = (step == 0) ? 0 : (1 + (step - 1) * K_BEAM + c);
        const int64_t d_off = (int64_t)dslot * (int64_t)padded_width;
        // Philox4x32-10 for exact Gumbel-Top-4 without-replacement sampling
        uint32_t k0 = (uint32_t)(s_p.philox_key & 0xffffffffull);
        uint32_t k1 = (uint32_t)(s_p.philox_key >> 32);
        uint32_t c0 = (uint32_t)((v0 + vocab_start) >> 2);
        uint32_t c1 = (uint32_t)(step * 4 + c);
        uint32_t c2 = 0x4B345354u;
        uint32_t c3 = offset_u32;
#pragma nounroll
        for (int r = 0; r < 10; r++) {
          const uint32_t lo_a = c0 * 0xD2511F53u, hi_a = __umulhi(c0, 0xD2511F53u);
          const uint32_t lo_b = c2 * 0xCD9E8D57u, hi_b = __umulhi(c2, 0xCD9E8D57u);
          c0 = hi_b ^ c1 ^ k0; c1 = lo_b;
          c2 = hi_a ^ c3 ^ k1; c3 = lo_a;
          k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
        }
        if (fast_base) {
          const float r0 = bf2f((uint32_t)bv_bf16.x & 0xffffu) + round_f32_to_bf16_f32(acc[0]);
          const float r1 = bf2f((uint32_t)bv_bf16.x >> 16)     + round_f32_to_bf16_f32(acc[1]);
          const float r2 = bf2f((uint32_t)bv_bf16.y & 0xffffu) + round_f32_to_bf16_f32(acc[2]);
          const float r3 = bf2f((uint32_t)bv_bf16.y >> 16)     + round_f32_to_bf16_f32(acc[3]);
          if (s_p.logits_out != nullptr && dslot < MAX_DSLOTS) {
            const v4f sv = {r0, r1, r2, r3};
            *reinterpret_cast<v4f*>(s_p.logits_out + d_off + v0) = sv;
          }
          const float x0 = r0 * inv_t, x1 = r1 * inv_t, x2 = r2 * inv_t, x3 = r3 * inv_t;
          loc_m = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
          loc_z = __expf(fmaxf(x0 - loc_m, -40.f)) + __expf(fmaxf(x1 - loc_m, -40.f))
                + __expf(fmaxf(x2 - loc_m, -40.f)) + __expf(fmaxf(x3 - loc_m, -40.f));
          const uint64_t a = encode_cand(gumbel_key_from_word(r0, inv_t, c0), v0 + 0 + vocab_start);
          const uint64_t b = encode_cand(gumbel_key_from_word(r1, inv_t, c1), v0 + 1 + vocab_start);
          const uint64_t d = encode_cand(gumbel_key_from_word(r2, inv_t, c2), v0 + 2 + vocab_start);
          const uint64_t e = encode_cand(gumbel_key_from_word(r3, inv_t, c3), v0 + 3 + vocab_start);
          const uint64_t hi0 = (a > b) ? a : b, lo0 = (a > b) ? b : a;
          const uint64_t hi1 = (d > e) ? d : e, lo1 = (d > e) ? e : d;
          const uint64_t mid0 = (hi0 < hi1) ? hi0 : hi1, mid1 = (lo0 > lo1) ? lo0 : lo1;
          loc = {{(hi0 > hi1) ? hi0 : hi1, (mid0 > mid1) ? mid0 : mid1, (mid0 < mid1) ? mid0 : mid1, (lo0 < lo1) ? lo0 : lo1}};
        } else if (v0 < width) {
          const uint32_t pw[4] = {c0, c1, c2, c3};
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const int v = v0 + r;
            if (v < width) {
              const float rv = bf2f(reinterpret_cast<const uint16_t*>(s_p.base_logits)[row_step_off + v])
                  + round_f32_to_bf16_f32(acc[r]);
              if (s_p.logits_out != nullptr && dslot < MAX_DSLOTS) {
                s_p.logits_out[d_off + v] = rv;
              }
              merge_mz(loc_m, loc_z, rv * inv_t, 1.0f);
              top4_insert(loc, encode_cand(gumbel_key_from_word(rv, inv_t, pw[r]), v + vocab_start));
            }
          }
        }
        merge_mz(loc_m, loc_z, __shfl_xor(loc_m, 16), __shfl_xor(loc_z, 16));
        merge_mz(loc_m, loc_z, __shfl_xor(loc_m, 32), __shfl_xor(loc_z, 32));
        if (kg == 0) {
          s_wm[wave][c] = loc_m;
          s_wz[wave][c] = loc_z;
        }
      } else if (kg == 0 && c < k_cur) {
        s_wm[wave][c] = -1e30f;
        s_wz[wave][c] = 0.f;
      }
    } else if (kg == 0 && c < k_cur) {
      s_wm[wave][c] = -1e30f;
      s_wz[wave][c] = 0.f;
    }

    top4_merge(loc, shfl_xor_top4(loc, 16));
    top4_merge(loc, shfl_xor_top4(loc, 32));
    if (kg == 0 && c < k_cur) {
#pragma unroll
      for (int q = 0; q < 4; q++) s_wtop[wave][c][q] = loc.v[q];
    }
    bar();

    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);
    unsigned* step_flg = s_p.flags + (size_t)(par * MAX_GAMMA + step) * FLG_STEP_STRIDE;
    const auto r_part = rsrc(s_p.part_buf + (size_t)par * MAX_BS * GRID_WGS * 4);
    if (wave == 0) {
      const int w = (lane >> 2) & 7, parent = lane & 3;
      Top4Cand acc4 = {};
      float wm = -1e30f, wz = 0.f;
      if (parent < k_cur) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc4.v[i] = s_wtop[w][parent][i];
        wm = s_wm[w][parent]; wz = s_wz[w][parent];
      }
#pragma unroll
      for (int dist = 4; dist <= 16; dist *= 2) {
        top4_merge(acc4, shfl_xor_top4(acc4, dist));
        merge_mz(wm, wz, __shfl_xor(wm, dist), __shfl_xor(wz, dist));
      }
      if (lane < k_cur) {
        const v4i pk0 = {(int)(uint32_t)acc4.v[0], (int)(uint32_t)(acc4.v[0] >> 32),
                         (int)(uint32_t)acc4.v[1], (int)(uint32_t)(acc4.v[1] >> 32)};
        const v4i pk1 = {(int)(uint32_t)acc4.v[2], (int)(uint32_t)(acc4.v[2] >> 32),
                         (int)(uint32_t)acc4.v[3], (int)(uint32_t)(acc4.v[3] >> 32)};
        const v4i pkz = {__float_as_int(wm), __float_as_int(wz), 0, 0};
        __builtin_amdgcn_raw_buffer_store_b128(pk0, r_part, (uint32_t)(((lane * 2 + 0) * GRID_WGS + bid) * 16), 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b128(pk1, r_part, (uint32_t)(((lane * 2 + 1) * GRID_WGS + bid) * 16), 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b128(pkz, r_part, (uint32_t)(((8 + lane) * GRID_WGS + bid) * 16), 0, A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0 && bid != 0) {
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(step_flg), (uint32_t)((FLG_WG_DONE + bid) * 4), 0, A_SC1);
      }
    }

    if (bid == 0) {
      const auto r_flg = rsrc(step_flg);
      if (tid > 0 && tid < active_wgs) {
        hb_wait<A_SC1, false>(r_flg, (FLG_WG_DONE + tid) * 4, epoch, s_p.ctl);
      }
      bar();
      {
        const int col = wave & 3;
        const int half = wave >> 2;
        if (col < k_cur) {
          const int n0 = (active_wgs + 1) >> 1;
          const int i_lo = half ? n0 : 0;
          const int i_hi = half ? active_wgs : n0;
          Top4Cand best = {};
          float loc_m = -1e30f, loc_z = 0.f;
          for (int i = i_lo + lane; i < i_hi; i += 64) {
            const v4i p0 = BLD(r_part, (uint32_t)(((col * 2 + 0) * GRID_WGS + i) * 16), A_SC1);
            const v4i p1 = BLD(r_part, (uint32_t)(((col * 2 + 1) * GRID_WGS + i) * 16), A_SC1);
            const v4i pz = BLD(r_part, (uint32_t)(((8 + col) * GRID_WGS + i) * 16), A_SC1);
            const Top4Cand cur = {{
              ((uint64_t)(uint32_t)p0.y << 32) | (uint32_t)p0.x,
              ((uint64_t)(uint32_t)p0.w << 32) | (uint32_t)p0.z,
              ((uint64_t)(uint32_t)p1.y << 32) | (uint32_t)p1.x,
              ((uint64_t)(uint32_t)p1.w << 32) | (uint32_t)p1.z
            }};
            top4_merge(best, cur);
            merge_mz(loc_m, loc_z, __int_as_float(pz.x), __int_as_float(pz.y));
          }
          wave_top4_u64(best);
#pragma unroll
          for (int sh = 1; sh <= 32; sh <<= 1) merge_mz(loc_m, loc_z, __shfl_xor(loc_m, sh), __shfl_xor(loc_z, sh));
          if (lane == 0) {
#pragma unroll
            for (int q = 0; q < 4; q++) s_wtop[half][col][q] = best.v[q];
            s_wm[half][col] = loc_m;
            s_wz[half][col] = loc_z;
          }
        }
      }
      bar();
      if (wave == 0) {
        if (lane < k_cur) {
          Top4Cand t0 = {{s_wtop[0][lane][0], s_wtop[0][lane][1], s_wtop[0][lane][2], s_wtop[0][lane][3]}};
          const Top4Cand t1 = {{s_wtop[1][lane][0], s_wtop[1][lane][1], s_wtop[1][lane][2], s_wtop[1][lane][3]}};
          top4_merge(t0, t1);
          float gm = s_wm[0][lane], gz = s_wz[0][lane];
          merge_mz(gm, gz, s_wm[1][lane], s_wz[1][lane]);
#pragma unroll
          for (int q = 0; q < 4; q++) s_loc_top[lane][q] = t0.v[q];
          s_loc_m[lane] = gm;
          s_loc_z[lane] = gz;
        }
        __builtin_amdgcn_wave_barrier();
        if (!s_p.skip_ar && s_p.tp > 1) {
          tree_exchange_k4_mz(s_p, step, epoch, k_cur, s_loc_top, s_loc_m, s_loc_z, lane);
        }
        if (lane == 0) {
          int next_cnt = 0;
          int next_id[K_BEAM], next_bud[K_BEAM], next_tok[K_BEAM];
          const int fcnt = s_front_cnt;
          int tsz = s_tree_sz;
          const int shape_mode = s_p.base_is_fp32 & 0xff;
          for (int pi = 0; pi < fcnt; ++pi) {
            const int pid = s_front_id[pi];
            int B = min(s_front_bud[pi], TREE_W - tsz);
            if (B <= 0) continue;
            const int dslot = (step == 0) ? 0 : (1 + (step - 1) * K_BEAM + pi);
            const float mg = s_loc_m[pi], zg = s_loc_z[pi];
            const float p_max = 1.0f / fmaxf(zg, 1.0f);
            // Zero-bias deterministic total-budget compaction at root (depends ONLY on deterministic 1/Z_0!)
            if (step == 0 && pi == 0) {
              if (shape_mode == 5) {
                // Hybrid optimal: deep chain on high-conf, compact multi-child on prose (depends ONLY on 1/Z_0!)
                B = (p_max < 0.65f) ? min(B, 8) : ((p_max < 0.88f) ? min(B, 10) : B);
              } else if (shape_mode == 1) {
                B = (p_max < 0.30f) ? min(B, 6) : ((p_max < 0.55f) ? min(B, 8) : B);
              } else if (shape_mode == 2) {
                B = (p_max < 0.35f) ? min(B, 5) : ((p_max < 0.65f) ? min(B, 7) : min(B, 9));
              } else if (shape_mode == 3) {
                B = min(B, gamma);
              } else if (shape_mode == 4) {
                B = (p_max < 0.30f) ? min(B, 7) : ((p_max < 0.50f) ? min(B, 9) : B);
              }
            }
            const int avail_f = (step + 1 < gamma) ? (K_BEAM - next_cnt) : 0;
            int k_take = 1;
            if (shape_mode == 3) {
              k_take = 1;
            } else if (shape_mode == 5) {
              if (avail_f <= 0) {
                k_take = min(3, B);
              } else if (step == 0) {
                k_take = (p_max < 0.65f && B >= 4) ? 3 : ((p_max < 0.88f && B >= 3) ? 2 : 1);
              } else if (step == 1 && pi == 0) {
                k_take = (p_max < 0.72f && B >= 4) ? 2 : 1;
              } else {
                k_take = 1;
              }
            } else if (shape_mode == 1 || shape_mode == 2 || shape_mode == 4) {
              if (avail_f <= 0) {
                k_take = min(2, B);
              } else if (step == 0) {
                const float thr0 = (shape_mode == 2) ? 0.55f : 0.72f;
                k_take = (p_max < thr0 && B >= 3) ? 2 : 1;
              } else if (step == 1 && pi == 0 && shape_mode != 2) {
                k_take = (p_max < 0.50f && B >= 4) ? 2 : 1;
              } else {
                k_take = 1;
              }
            } else {
              if (avail_f <= 0) {
                k_take = min(4, B);
              } else if (B == 1) {
                k_take = 1;
              } else if (B == 2) {
                k_take = (p_max < 0.45f) ? 2 : 1;
              } else if (B <= 4) {
                k_take = (p_max < 0.35f) ? 3 : ((p_max < 0.65f) ? 2 : 1);
              } else {
                k_take = (p_max < 0.30f) ? 4 : ((p_max < 0.55f) ? 3 : ((p_max < 0.80f) ? 2 : 1));
              }
            }
            s_tree_dslot[pid] = dslot;
            if (dslot < MAX_DSLOTS) {
              s_dslot_m[dslot] = mg;
              s_dslot_z[dslot] = zg;
            }
            int ch_bud[4] = {0, 0, 0, 0};
            const int rem = B - k_take;
            if (rem > 0 && avail_f > 0) {
              const int max_fb = min(k_take, avail_f);
              if (max_fb == 1) {
                ch_bud[0] = rem;
              } else if (max_fb == 2) {
                const int b1 = (shape_mode == 1 || shape_mode == 2 || shape_mode == 4 || shape_mode == 5)
                    ? ((step == 0 && rem >= 4) ? 2 : ((rem >= 3) ? 1 : 0))
                    : ((rem >= 3) ? min(2, rem / 3) : 0);
                ch_bud[0] = rem - b1;
                ch_bud[1] = b1;
              } else if (max_fb == 3) {
                const int b1 = (rem >= 2) ? min(2, rem / 3 + 1) : 0;
                const int b2 = (rem - b1 >= 3) ? 1 : 0;
                ch_bud[0] = rem - b1 - b2;
                ch_bud[1] = b1;
                ch_bud[2] = b2;
              } else {
                const int b1 = (rem >= 2) ? min(2, rem / 3 + 1) : 0;
                const int b2 = (rem - b1 >= 2) ? 1 : 0;
                const int b3 = (rem - b1 - b2 >= 4) ? 1 : 0;
                ch_bud[0] = rem - b1 - b2 - b3;
                ch_bud[1] = b1;
                ch_bud[2] = b2;
                ch_bud[3] = b3;
              }
            }
            for (int q = 0; q < k_take && tsz < TREE_W; ++q) {
              const int tk = decode_cand_idx(s_loc_top[pi][q]);
              if (tk == NO_INDEX) continue;
              const int nid = tsz++;
              s_tree_tok[nid] = tk;
              s_tree_par[nid] = pid;
              s_tree_dep[nid] = step + 1;
              s_tree_dslot[nid] = -1;
              if (ch_bud[q] > 0 && next_cnt < K_BEAM) {
                next_id[next_cnt] = nid;
                next_bud[next_cnt] = ch_bud[q];
                next_tok[next_cnt] = tk;
                ++next_cnt;
              }
            }
          }
          s_tree_sz = tsz;
          s_front_cnt = next_cnt;
          if (s_p.draft_tokens_out != nullptr) {
            s_p.draft_tokens_out[step] = (int64_t)((next_cnt > 0) ? next_tok[0] : decode_cand_idx(s_loc_top[0][0]));
          }
          for (int k = 0; k < K_BEAM; ++k) {
            if (k < next_cnt) {
              s_front_id[k] = next_id[k];
              s_front_bud[k] = next_bud[k];
              s_prev[k] = next_tok[k];
            } else {
              s_front_id[k] = 0;
              s_front_bud[k] = 0;
              s_prev[k] = (next_cnt > 0) ? next_tok[0] : s_prev[0];
            }
          }
        }
        __builtin_amdgcn_wave_barrier();
        const bool early_stop = (step + 1 < gamma) && (s_front_cnt == 0);
        const bool is_final = (step + 1 == gamma) || early_stop;
        if (is_final && s_p.verify_ids_out != nullptr) {
          int32_t* out = reinterpret_cast<int32_t*>(s_p.verify_ids_out);
          if (lane < TREE_W) {
            out[0 * TREE_W + lane] = s_tree_tok[lane];
            out[1 * TREE_W + lane] = s_tree_par[lane];
            out[2 * TREE_W + lane] = s_tree_dep[lane];
            out[3 * TREE_W + lane] = s_tree_dslot[lane];
          }
          if (lane < MAX_DSLOTS) {
            out[4 * TREE_W + lane * 2 + 0] = __float_as_int(s_dslot_m[lane]);
            out[4 * TREE_W + lane * 2 + 1] = __float_as_int(s_dslot_z[lane]);
          }
          if (lane == 0 && early_stop && s_p.draft_tokens_out != nullptr) {
            for (int ks = step + 1; ks < gamma; ++ks) s_p.draft_tokens_out[ks] = (int64_t)s_prev[0];
          }
        }
        if (step + 1 < gamma) {
          if (lane < 8 * K_BEAM) {
            const uint32_t tok_w = early_stop ? 0xffffffffu
                : ((uint32_t(s_prev[lane % K_BEAM]) & 0x00ffffffu) | (uint32_t(s_front_cnt & 0xf) << 24));
            const auto word = (uint64_t(epoch) << 32) | uint64_t(tok_w);
            auto* line = reinterpret_cast<uint64_t*>(step_flg + FLG_RDY_BASE + (lane / K_BEAM) * 16);
            __hip_atomic_store(line + 1 + lane % K_BEAM, word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          }
        }
        if (is_final) {
          if (lane == 0) {
            if (s_p.offset_ptr != nullptr && s_p.inc_offset) {
              s_p.offset_ptr[0] = (int64_t)(offset_u32 + 1u);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(s_p.ctl), 0, 0, A_SC1);
          }
          if (early_stop) s_prev[0] = -1;
        }
      }
      if (step + 1 < gamma) {
        bar();
        if (s_prev[0] < 0) break;
      }
    } else if (step + 1 < gamma) {
      if (wave == 0 && lane < K_BEAM) {
        const auto* line = reinterpret_cast<const uint64_t*>(step_flg + FLG_RDY_BASE + (bid & 7) * 16);
        const auto* slot = line + 1 + lane;
        uint64_t word = __hip_atomic_load(slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        for (int spin = 0; uint32_t(word >> 32) != epoch; ++spin) {
          if (spin == (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(2);
          word = __hip_atomic_load(slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        const uint32_t w32 = uint32_t(word);
        s_prev[lane] = (w32 == 0xffffffffu) ? -1 : int(w32 & 0x00ffffffu);
        if (lane == 0 && w32 != 0xffffffffu) s_front_cnt = int((w32 >> 24) & 0xfu);
      }
      bar();
      if (s_prev[0] < 0) break;
    }
  }
}

template __global__ void dsv41_markov_tree_k4_stoch_kernel<12>(MarkovDraftParams p);
template __global__ void dsv41_markov_tree_k4_stoch_kernel<16>(MarkovDraftParams p);

template __global__ void dsv41_markov_tree_k2_kernel<6>(MarkovDraftParams p);
template __global__ void dsv41_markov_tree_k2_kernel<8>(MarkovDraftParams p);
template __global__ void dsv41_markov_tree_k2_kernel<12>(MarkovDraftParams p);
template __global__ void dsv41_markov_tree_k2_kernel<16>(MarkovDraftParams p);
template __global__ void dsv41_markov_tree_k4_kernel<8>(MarkovDraftParams p);
template __global__ void dsv41_markov_tree_k4_kernel<12>(MarkovDraftParams p);
template __global__ void dsv41_markov_tree_k4_kernel<16>(MarkovDraftParams p);
}  // namespace dsv41_markov_draft

// ============================================================================
// C exports
// ============================================================================
extern "C" {

int dsv41_markov_params_size() {
  return (int)sizeof(dsv41_markov_draft::MarkovDraftParams);
}

size_t dsv41_markov_ipc_bytes() {
  return dsv41_markov_draft::IPC_BYTES;
}

int dsv41_markov_part_u32() {
  return dsv41_markov_draft::PART_TOTAL_U32;
}

int dsv41_markov_flags_u32() {
  return dsv41_markov_draft::FLG_TOTAL_U32;
}

size_t dsv41_markov_hb_ipc_bytes() { return dsv41_markov_draft::HB_IPC_BYTES; }
int dsv41_markov_hb_part_u32() { return dsv41_markov_draft::HB_PART_U32; }
int dsv41_markov_hb_flags_u32() { return dsv41_markov_draft::HB_FLAGS_U32; }

int dsv41_markov_draft_hb_launch(const void* params_ptr, void* stream_ptr) {
  using namespace dsv41_markov_draft;
  const auto& p = *static_cast<const MarkovDraftParams*>(params_ptr);
  if (p.bs <= 0 || p.bs > HB_ROWS) return -1;
  if (p.gamma <= 0 || p.gamma > MAX_GAMMA) return -2;
  if (p.width <= 0 || p.padded_width < p.width) return -3;
  if (p.vocab_start & 3) return -4;
  const int cols = p.logits_out ? p.padded_width : p.width;
  const int wgs = (cols - 1) / (16 * NUM_WAVES) + 1;
  const dim3 grid(max((p.bs + 15) / 16, min(wgs, GRID_WGS)));
  const dim3 block(BLOCK_THREADS);
  const hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
#define HB_LAUNCH(F_, S_) hipLaunchKernelGGL((dsv41_markov_draft_hb_kernel<F_, S_>), grid, block, 0, stream, p)
  if (p.base_is_fp32) {
    if (p.has_sampled_rows) HB_LAUNCH(true, true); else HB_LAUNCH(true, false);
  } else {
    if (p.has_sampled_rows) HB_LAUNCH(false, true); else HB_LAUNCH(false, false);
  }
#undef HB_LAUNCH
  return static_cast<int>(hipGetLastError());
}

int dsv41_markov_tree_k2_hb_launch(const void* params_ptr, int tree_w, void* stream_ptr) {
  using namespace dsv41_markov_draft;
  if (!params_ptr) return -1;
  const auto& p = *static_cast<const MarkovDraftParams*>(params_ptr);
  if (p.bs < 1 || p.bs > HB_ROWS) return -1;
  if (p.gamma < 1 || p.gamma > 5) return -2;
  if (p.width <= 0 || p.padded_width < p.width || p.width > GRID_WGS * NUM_WAVES * 16) return -3;
  if (p.vocab_start & 3) return -4;
  if (p.base_is_fp32 || p.has_sampled_rows || !p.verify_ids_out) return -5;
  if (!p.skip_ar && (p.tp < 1 || p.tp > TP || p.rank < 0 || p.rank >= p.tp)) return -6;
  const dim3 grid(max((p.width + NUM_WAVES * 16 - 1) / (NUM_WAVES * 16),
                      (p.bs + HB_K2_REQS - 1) / HB_K2_REQS));
  const hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  switch (tree_w) {
    case 4: hipLaunchKernelGGL((dsv41_markov_tree_k2_hb_kernel<4>), grid, dim3(BLOCK_THREADS), 0, stream, p); break;
    case 5: hipLaunchKernelGGL((dsv41_markov_tree_k2_hb_kernel<5>), grid, dim3(BLOCK_THREADS), 0, stream, p); break;
    case 6: hipLaunchKernelGGL((dsv41_markov_tree_k2_hb_kernel<6>), grid, dim3(BLOCK_THREADS), 0, stream, p); break;
    case 8: hipLaunchKernelGGL((dsv41_markov_tree_k2_hb_kernel<8>), grid, dim3(BLOCK_THREADS), 0, stream, p); break;
    default: return -7;
  }
  return static_cast<int>(hipGetLastError());
}

int dsv41_markov_set_guard(void* guard_ptr) {
  return tile_guard::set_record(guard_ptr);
}

int dsv41_markov_draft_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_markov_draft::MarkovDraftParams*>(params_ptr);
  if (p.bs <= 0 || p.bs > dsv41_markov_draft::MAX_BS) return -1;
  if (p.gamma <= 0 || p.gamma > dsv41_markov_draft::MAX_GAMMA) return -2;
  if (p.width < 0 || p.padded_width < p.width) return -3;
  if ((p.vocab_start & 3) != 0) return -4;

  const bool fp32 = (p.base_is_fp32 != 0);
  const bool samp = (p.has_sampled_rows != 0);
  const bool store = (p.logits_out != nullptr);
  const int eff_cols = store ? p.padded_width : p.width;
  const int n_tiles = (eff_cols + 15) >> 4;
  const int needed_wgs = (n_tiles + dsv41_markov_draft::NUM_WAVES - 1) / dsv41_markov_draft::NUM_WAVES;
  const int active_wgs = (needed_wgs < 1) ? 1
      : ((needed_wgs > dsv41_markov_draft::GRID_WGS) ? dsv41_markov_draft::GRID_WGS : needed_wgs);
  const bool single = (n_tiles <= dsv41_markov_draft::GRID_WGS * dsv41_markov_draft::NUM_WAVES);

  const dim3 grid(active_wgs);
  const dim3 block(dsv41_markov_draft::BLOCK_THREADS);
  hipStream_t stream = (hipStream_t)stream_ptr;

#define LAUNCH_MKV(F_, SA_, ST_, SI_) \
  hipLaunchKernelGGL((dsv41_markov_draft::dsv41_markov_draft_kernel<F_, SA_, ST_, SI_>), grid, block, 0, stream, p)

  if (single) {
    if (!fp32 && !samp && !store)      LAUNCH_MKV(false, false, false, true);
    else if (!fp32 && !samp && store)  LAUNCH_MKV(false, false, true,  true);
    else if (!fp32 && samp && !store)  LAUNCH_MKV(false, true,  false, true);
    else if (!fp32 && samp && store)   LAUNCH_MKV(false, true,  true,  true);
    else if (fp32 && !samp && !store)  LAUNCH_MKV(true,  false, false, true);
    else if (fp32 && !samp && store)   LAUNCH_MKV(true,  false, true,  true);
    else if (fp32 && samp && !store)   LAUNCH_MKV(true,  true,  false, true);
    else                               LAUNCH_MKV(true,  true,  true,  true);
  } else {
    if (!fp32 && !samp && !store)      LAUNCH_MKV(false, false, false, false);
    else if (!fp32 && !samp && store)  LAUNCH_MKV(false, false, true,  false);
    else if (!fp32 && samp && !store)  LAUNCH_MKV(false, true,  false, false);
    else if (!fp32 && samp && store)   LAUNCH_MKV(false, true,  true,  false);
    else if (fp32 && !samp && !store)  LAUNCH_MKV(true,  false, false, false);
    else if (fp32 && !samp && store)   LAUNCH_MKV(true,  false, true,  false);
    else if (fp32 && samp && !store)   LAUNCH_MKV(true,  true,  false, false);
    else                               LAUNCH_MKV(true,  true,  true,  false);
  }
#undef LAUNCH_MKV
  return (int)hipGetLastError();
}

}  // extern "C"
