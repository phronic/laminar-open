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
// Payload per (step, peer): MAX_BS * 8 bytes = 128 bytes (u64 encoded Cand per row).
// Flag per (step, peer): 64 bytes (single u32 epoch at offset 128).
// Total per peer per step: 256 B; per step: TP * 256 B; 8 slots * 8 steps <= 131,072 B.
constexpr int IPC_PAYLOAD_BYTES = MAX_BS * 8;         // 128 B
constexpr int IPC_FLAG_OFF      = IPC_PAYLOAD_BYTES;  // 128 B
constexpr int IPC_PEER_STRIDE   = 256;                // 256 B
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
constexpr int PART_TOTAL_U32  = 2 * MAX_BS * GRID_WGS * 2;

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
    int s_prev[MAX_BS]) {
  const int bs = pp->bs;
  const int gamma = pp->gamma;
  const int tp = pp->tp;
  const int rank = pp->rank;
  const bool do_ar = (pp->skip_ar == 0 && tp > 1);
  const auto r_part = rsrc(pp->part_buf + (size_t)par * MAX_BS * GRID_WGS * 2);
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
  // 2. Parallel per-row reduction across 8 waves! (all part_buf loads use A_SC1 -> bypass L1)
  for (int r = wave; r < bs; r += NUM_WAVES) {
    uint64_t mx = 0ull;
    for (int g = lane; g < active_wgs; g += 64) {
      const v2i pk = BLD2(r_part, (uint32_t)((r * GRID_WGS + g) * 8), A_SC1);
      const uint64_t v = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
      mx = max(mx, v);
    }
    mx = wave_max_u64(mx);
    if (lane == 0) {
      s_loc_win[r] = mx;
    }
  }
  bar();

  // 3. Wave 0 handles direct 8-byte/row xGMI All-Gather (remote-only, zero self-IPC!)
  //    + token outputs + XCD broadcast
  if (wave == 0) {
    uint64_t glob_win = (lane < bs) ? s_loc_win[lane] : 0ull;

    if (do_ar) {
      const int ipc_slot = (int)(epoch & (unsigned)IPC_SLOT_MASK);
      const uint32_t base_off = (uint32_t)(
          ipc_slot * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + rank * IPC_PEER_STRIDE);
      if (lane < bs) {
        const v2i pk = {(int)(uint32_t)glob_win, (int)(uint32_t)(glob_win >> 32)};
#pragma nounroll
        for (int peer = 0; peer < tp; peer++) {
          if (peer != rank) {
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rsrc(pp->ipc[peer]), base_off + (uint32_t)(lane * 8), 0, A_SYS);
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
        // Keep local winner in glob_win; read ONLY remote peers (src != rank) from r_self!
#pragma nounroll
        for (int src = 0; src < tp; src++) {
          if (src != rank) {
            const uint32_t soff = (uint32_t)(
                ipc_slot * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + src * IPC_PEER_STRIDE + lane * 8);
            const v2i pk = BLD2(r_self, soff, A_SYS);
            const uint64_t v = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
            glob_win = max(glob_win, v);
          }
        }
      }
    }

    if (lane < bs) {
      const int tok_i32 = decode_cand_idx(glob_win);
      const int64_t win_tok = (int64_t)tok_i32;
      pp->draft_tokens_out[(int64_t)lane * gamma + step] = win_tok;
      if (pp->verify_ids_out != nullptr) {
        pp->verify_ids_out[(int64_t)lane * (gamma + 1) + (step + 1)] = win_tok;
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
    uint64_t s_loc_win[MAX_BS]) {
  const int gamma = pp->gamma;
  const int tp = pp->tp;
  const int rank = pp->rank;
  const bool do_ar = (pp->skip_ar == 0 && tp > 1);
  const auto r_slot = rsrc(pp->part_buf + (size_t)(par * MAX_GAMMA + step) * GRID_WGS * 4);
  const auto r_flg = rsrc(pp->flags + (size_t)(par * MAX_GAMMA + step) * FLG_STEP_STRIDE);

  uint64_t mx = (tid == 0) ? wg0_best : 0ull;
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
    mx = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
  }
  if (wave * 64 < active_wgs) {
    mx = wave_max_u64(mx);
    if (lane == 0) s_loc_win[wave] = mx;
  }
  if (active_wgs > 64) bar();

  int tok_out = 0;
  if (wave == 0) {
    uint64_t glob_win = mx;
    if (active_wgs > 64) {
      const int nw = (active_wgs + 63) >> 6;
      uint64_t wv = (lane < nw) ? s_loc_win[lane] : 0ull;
      wv = max(wv, shfl_xor_u64(wv, 1));
      wv = max(wv, shfl_xor_u64(wv, 2));
      wv = max(wv, shfl_xor_u64(wv, 4));
      glob_win = wv;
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
            __builtin_amdgcn_raw_buffer_store_b64(pk, rsrc(pp->ipc[peer]), base_off, 0, A_SYS);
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
            const uint32_t soff = (uint32_t)(
                ipc_slot * IPC_SLOT_BYTES + step * IPC_STEP_STRIDE + src * IPC_PEER_STRIDE);
            const v2i pk = BLD2(r_self, soff, A_SYS);
            const uint64_t v = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
            glob_win = max(glob_win, v);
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
        pp->verify_ids_out[step + 1] = win_tok;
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
  __shared__ uint64_t s_loc_win[MAX_BS];         //  128 B: WG0 rank-local winner u64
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
    if (bid == 0 && p.verify_ids_out != nullptr) {
      p.verify_ids_out[(int64_t)tid * (gamma + 1) + 0] = anc;
    }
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
              best = max(best, encode_cand(v_0, v0 + 0 + vocab_start));
              best = max(best, encode_cand(v_1, v0 + 1 + vocab_start));
              best = max(best, encode_cand(v_2, v0 + 2 + vocab_start));
              best = max(best, encode_cand(v_3, v0 + 3 + vocab_start));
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
                  if (v < width) best = max(best, encode_cand(tail_v[r], v + vocab_start));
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
              best = max(best, encode_cand(v_0, v0 + 0 + vocab_start));
              best = max(best, encode_cand(v_1, v0 + 1 + vocab_start));
              best = max(best, encode_cand(v_2, v0 + 2 + vocab_start));
              best = max(best, encode_cand(v_3, v0 + 3 + vocab_start));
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
                  if (v < width) best = max(best, encode_cand(tail_v[r], v + vocab_start));
                }
              }
            }
          }
        }
      }
    }
    // 3. Wave reduction across the 4 kg-groups for each batch row c (0..15)
    best = max(best, shfl_xor_u64(best, 16));
    best = max(best, shfl_xor_u64(best, 32));
    if (kg == 0 && row_active) {
      s_wbest[wave][c] = best;
    }
    bar();

    // 4. WG reduction across 8 waves + cross-WG sync + xGMI All-Gather + next-tok broadcast
    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);
    unsigned* step_flg = s_p.flags + (size_t)(par * MAX_GAMMA + step) * FLG_STEP_STRIDE;

    if (bs == 1) {
      uint64_t wg_best = 0ull;
      if (tid == 0) {
        wg_best = s_wbest[0][0];
#pragma unroll
        for (int w = 1; w < NUM_WAVES; w++) {
          wg_best = max(wg_best, s_wbest[w][0]);
        }
        if (bid != 0) {
          // Single 128-bit store fuses payload + epoch flag! (0 separate flag store, 0 waitcnt!)
          const auto r_slot = rsrc(s_p.part_buf + (size_t)(par * MAX_GAMMA + step) * GRID_WGS * 4);
          const v4i spk = {(int)(uint32_t)wg_best, (int)(uint32_t)(wg_best >> 32), (int)epoch, 0};
          __builtin_amdgcn_raw_buffer_store_b128(spk, r_slot, (uint32_t)(bid * 16), 0, A_SC1);
        }
      }
      if (bid == 0) {
        const int next_tok = wg0_reduce_and_xgmi_bs1(
            &s_p, step, epoch, par, active_wgs, tid, wave, lane, wg_best, s_loc_win);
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
        const auto r_part = rsrc(s_p.part_buf + (size_t)par * MAX_BS * GRID_WGS * 2);
        if (lane < bs) {
          uint64_t wg_best = s_wbest[0][lane];
#pragma unroll
          for (int w = 1; w < NUM_WAVES; w++) {
            wg_best = max(wg_best, s_wbest[w][lane]);
          }
          const v2i pk = {(int)(uint32_t)wg_best, (int)(uint32_t)(wg_best >> 32)};
          __builtin_amdgcn_raw_buffer_store_b64(
              pk, r_part, (uint32_t)((lane * GRID_WGS + bid) * 8), 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0 && bid != 0) {
          __builtin_amdgcn_raw_buffer_store_b32(
              (int)epoch, rsrc(step_flg), (uint32_t)((FLG_WG_DONE + bid) * 4), 0, A_SC1);
        }
      }

      if (bid == 0) {
        wg0_reduce_and_xgmi(&s_p, step, epoch, par, active_wgs, tid, wave, lane, s_loc_win, s_prev);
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
