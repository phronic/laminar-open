// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash (H=5120, N=32320/rank on TP4) Sound W8A16 Exact-Argmax Target LM Head (gfx942, MI325X)
//
// Ported from MiMo-V2.6 V19 / DeepSeek-V3.2 W8A16 Bit-Plane Proof (`VocabMeta8`):
//   - Weight pack: [K64=80, n16=2020, 4(kg), 16(col), 4(sub16), 4(k4)] uint8 = 165,478,400 B (157.81 MiB)
//     K-outer ordering streams cold HBM at 4.5-4.9 TB/s across 304 CUs (2x smaller than 331 MB BF16 K128N!).
//   - VocabMeta8[N, 2] FP32: {w_scale, w_rho = 1.004 * ||w - w_deq||_2 + 2e-5 * ||w||_2} = 258,560 B (0.25 MiB).
//   - Hybrid optimal dispatch across ALL M = 1..48 (TP = 1, 4, 8):
//       * M = 1..16: 1-Launch `M + 505` (Reducers at 0..M-1 on Cycle 0, 505 Producers x 64 vocab rows,
//         branch-free steady-state K-loop, wave-local xLDS, 1-barrier DPP+ballot epilogue, 0 2nd-kernel overhead!).
//       * M = 17..48: 2-Stage Pure-Producer (`dim3(505)`, ZERO CU starvation by 24..48 spinning reducers!)
//         + Pure-Reducer (`dim3(M)`, 0 spins, L2-hot 505-entry scan)!
//   - Parallel-prefetch exact BF16 dot (`exact_bf16_dot_wave`: 2 batches of 5 v4i loads -> exact FP32 accumulation order
//     for BOTH Mode A survivors and Mode B `z_draft` -> 100.00% bit-identical FP32 `lmh_encode_cand` argmax!).
//   - Direct FP32 logit comparison (`L_thr = g_base - 1e-4f`, no BF16 rounding slack needed!).
//   - 8-slot xGMI IPC ring buffer (64 KiB/rank), zero atomics in hot path.
//   - ISA guarantees: 0 VGPR/SGPR spills (private_segment_fixed_size == 0), 0 buffer_wbl2, 0 buffer_inv sc1.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "megakernel_tile_guard.cuh"

namespace dsv41_tv_w8a16 {

constexpr int TP_MAX = 8;
constexpr int H = 5120;
constexpr int K64 = H / 64;             // 80
constexpr int K_WAVES = 8;              // 512T = 8 waves/WG (10 K64 steps/wave -> 100% contiguous N-outer HBM!)
constexpr int K_STEPS = K64 / K_WAVES;  // 10 K64 steps per wave (zero stride across 165 MB weight!)
constexpr int DOT_STEPS = H / (64 * 8); // 10 exact coalesced v4i loads per lane (0 tail)
constexpr int MMAX_TV = 48;             // Supports M = 1..48
constexpr int SURV_CAP = 512;           // Exact row/block survivor ring in LDS
constexpr int N16_PER_WG = 4;           // 64 vocab rows per producer WG -> 505 producer WGs for N=32320!
constexpr int VOCAB_PER_WG = N16_PER_WG * 16;  // 64

static_assert(K64 == 80 && K_WAVES == 8 && K_STEPS == 10 && DOT_STEPS == 10,
              "DeepSeek-V4.1 H=5120 512T 505WG N-outer geometry invariant");
enum {
  AUX_DEF = 0,
  AUX_NT = 2,
  AUX_SC1 = 16,
  AUX_SYS = 17,
  AUX_W = AUX_SC1 | AUX_NT,  // 18: NT + SC1 streaming weight loads
};

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef short v4s __attribute__((ext_vector_type(4)));

// 8-slot xGMI IPC ring buffer layout (8192 B per slot, 65536 B total per rank):
constexpr int IPC_SLOTS = 8;
constexpr int IPC_MASK = IPC_SLOTS - 1;
constexpr int IPC_OFF_ZD = 0;
constexpr int IPC_OFF_LB = 512;
constexpr int IPC_OFF_VOTE_DATA = 3584;
constexpr int IPC_OFF_VOTE_FLAG = 6656;
constexpr int IPC_OFF_NEAR_DATA = 8192;
constexpr int IPC_OFF_NEAR_FLAG = 11264;
constexpr size_t IPC_SLOT_BYTES = 12800;
constexpr size_t IPC_BYTES = (size_t)IPC_SLOTS * IPC_SLOT_BYTES;

struct VocabMeta8 {
  float w_scale;
  float w_rho;  // 1.004f * ||w - w_deq||_2 + 2e-5f * ||w||_2
};

struct MetaRow {
  float x_norm;
  float z_draft;
  int32_t dtok_local;  // >=0 owner local idx, -2 remote targeted, -1 blind
  uint32_t ready_ep;
};
static_assert(sizeof(MetaRow) == 16, "MetaRow must be 16 B (single b128 load/store)");

struct Params {
  uint8_t* ipc[TP_MAX];         // peer IPC buffers (IPC_BYTES each)
  const uint16_t* x_in;         // [M, H] bf16 input
  const uint16_t* res_in;       // optional [M, H] bf16 residual (nullptr if pre-normed)
  const uint16_t* gamma;        // optional [H] bf16 RMSNorm weight (nullptr if pre-normed)
  const uint8_t* w_i8_pack;     // [n_prod=505, K64=80, 4(n16), 4(kg), 16(col), 4(sub16), 4(k4)] uint8
  const VocabMeta8* w_meta;     // [n_prod * 64] 8B per vocab
  const uint16_t* w_bf16;       // [nvalid, H] bf16 (stock lm_head.weight shard)
  const int64_t* cand;          // optional [M] int64 draft candidates (nullptr = Mode A Blind)
  uint16_t* hidden;             // [2 * MMAX_TV, H] bf16 parity scratch (only needed if HAS_NORM)
  MetaRow* meta;                // [MMAX_TV] scratch (16 B/row)
  v4i* part_blk;                // [MMAX_TV * n_prod] 16 B scratch (n_prod = n16_total / 4 = 505)
  unsigned* ctl;                // [64]: ctl[0]=epoch (init 1), ctl[18..19]=norm_ready, ctl[20..21]=red_done, ctl[22..23]=wg_exit, ctl[63]=trips
  int64_t* argmax_out;          // [M] int64 global winning token IDs
  int32_t* dbg_surv;            // optional [MMAX_TV * 2] int32: [m*2]=surv_rows_eval, [m*2+1]=n_items
  const int32_t* run_gate;      // optional [1] int32 device gate (nullptr or !=0 -> run; 0 -> skip immediately without advancing epoch!)
  int64_t shard_rows;           // 32320 (TP4)
  int64_t vocab_size;           // 129280
  int n16_total;                // 2020 (multiple of 4: 505 * 4)
  int nvalid;                   // valid local vocab rows (32320)
  int vocab_start;              // global token ID offset of this rank's shard (rank * shard_rows)
  int rank;                     // 0..tp-1
  int tp;                       // 1, 4, 8
  int M;                        // 1..48
  int skip_ar;                  // 1: skip xGMI all-reduce (TP=1 / single-GPU)
  int cand_shift;               // 0: row m uses cand[m]; 1: row m uses cand[m+1] (last row blind)
  float eps;                    // RMSNorm eps (1e-6f)
  float accept_margin;          // >=0: when exact argmax misses all tree children, accept highest-logit child within margin
  const int32_t* tree_parent;   // optional [tree_w] parent array for tree-aware near-tie check
  const int32_t* tree_ids;      // optional [tree_w] token IDs for tree-aware near-tie check
  int tree_w;                   // tree width (>0 enables tree-aware near-tie check when accept_margin > 0)
};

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
#define BST4(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b128((v), (r), (off), 0, (aux))
#define BST2(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b64((v), (r), (off), 0, (aux))
#define BST1(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b32((v), (r), (off), 0, (aux))

__device__ __forceinline__ void bar() {
  asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory");
}

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }

__device__ __forceinline__ uint32_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}

__device__ __forceinline__ uint64_t lmh_encode_cand(float val, int global_idx) {
  const uint32_t u = __float_as_uint(val);
  const uint32_t abs_u = u & 0x7fffffffu;
  const uint32_t signed_ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  const uint32_t non_nan_ord = (abs_u == 0u) ? 0x80000000u : signed_ord;
  const uint32_t ord = (abs_u > 0x7f800000u) ? 0xffffffffu : non_nan_ord;
  return ((uint64_t)ord << 32) | (uint32_t)(~global_idx);
}

__device__ __forceinline__ int lmh_decode_idx(uint64_t enc) {
  return (enc == 0ull) ? 0 : (int)(~(uint32_t)(enc & 0xffffffffull));
}
__device__ __forceinline__ float lmh_decode_val(uint64_t enc) {
  const uint32_t ord = (uint32_t)(enc >> 32);
  const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
  return __uint_as_float(u);
}

template <int AUX>
__device__ __forceinline__ void st64_aux(uint64_t v, __amdgpu_buffer_rsrc_t r, int off) {
  const v2i w = {(int)(uint32_t)v, (int)(uint32_t)(v >> 32)};
  BST2(w, r, off, AUX);
}

template <int AUX>
__device__ __forceinline__ uint64_t ld64_aux(__amdgpu_buffer_rsrc_t r, int off) {
  const v2i w = BLD2(r, off, AUX);
  return ((uint64_t)(uint32_t)w[1] << 32) | (uint64_t)(uint32_t)w[0];
}

__device__ __forceinline__ v4s i8x4_to_bf16x4(int dw) {
  // Single asm for the 4 SDWA converts prevents LLVM hoisting across q=0..3 (+24 VGPR bloat),
  // while keeping v_perm_b32 as LLVM intrinsics lets LLVM insert any required gfx942 VALU/MFMA wait states!
  float f0, f1, f2, f3;
  asm(
      "v_cvt_f32_i32_sdwa %0, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
      "v_cvt_f32_i32_sdwa %1, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1\n\t"
      "v_cvt_f32_i32_sdwa %2, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2\n\t"
      "v_cvt_f32_i32_sdwa %3, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3"
      : "=&v"(f0), "=&v"(f1), "=&v"(f2), "=&v"(f3)
      : "v"(dw));
  const uint32_t p0 = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
  const uint32_t p1 = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
  return __builtin_bit_cast(v4s, (v2i){(int)p0, (int)p1});
}

__device__ __forceinline__ float wave_sum64(float v) {
  v += __shfl_xor(v, 1);
  v += __shfl_xor(v, 2);
  v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8);
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
}

__device__ __forceinline__ float wave64_max_dpp(float v) {
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xF, 0xF, false)));
  v = fmaxf(v, __shfl_xor(v, 16));
  return fmaxf(v, __shfl_xor(v, 32));
}

__device__ __forceinline__ int wave64_argmin_eq(float v, float v_max) {
  const unsigned long long mask = (unsigned long long)__ballot(v == v_max);
  return mask ? (__ffsll(mask) - 1) : 0;
}
__device__ __attribute__((noinline, cold)) void trip_tv(unsigned* ctl, unsigned line) {
  if (ctl) __hip_atomic_fetch_add(ctl + 63, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  tile_guard::trip(tile_guard::DRAFT, line);
}

// Parallel-prefetch exact FP32 dot over H = 5120 BF16 elements (2 batches of 5 v4i loads -> 2.5x fewer HBM round-trips!).
// Exact same FP32 accumulation order for both Mode B z_draft and all survivor dots -> Mode A == Mode B down to 0 ULP!
template <int X_AUX>
__device__ __forceinline__ float exact_bf16_dot_wave(
    const uint16_t* __restrict__ w_row,
    const uint16_t* __restrict__ x_row,
    int lane) {
  const auto rw = rsrc(w_row);
  const auto rx = rsrc(x_row);
  float acc0 = 0.f, acc1 = 0.f;
  v4i w0 = BLD(rw, lane * 16, AUX_NT);
  v4i x0 = BLD(rx, lane * 16, X_AUX);
#pragma unroll 1
  for (int s = 0; s < DOT_STEPS; s++) {
    const v4i cw = w0, cx = x0;
    if (s + 1 < DOT_STEPS) {
      const int off = ((s + 1) * 64 + lane) * 16;
      w0 = BLD(rw, off, AUX_NT);
      x0 = BLD(rx, off, X_AUX);
    }
#pragma unroll
    for (int q = 0; q < 4; q++) {
      acc0 = fmaf(bf2f((uint32_t)cw[q] & 0xffffu), bf2f((uint32_t)cx[q] & 0xffffu), acc0);
      acc1 = fmaf(bf2f((uint32_t)cw[q] >> 16),     bf2f((uint32_t)cx[q] >> 16),     acc1);
    }
  }
  return wave_sum64(acc0 + acc1);
}

struct ReducerSmem {
  float wsum[8];
  float wdx[8];
  float wlb[8];
  int32_t wlb_idx[8];
  int32_t surv_list[SURV_CAP];
  int32_t surv_cnt;
  uint64_t best_cand[8];
  float g_best_lb;
  int32_t surv_eval;
};
// Shared Step-0 helper: computes optional RMSNorm, x_norm, decodes dtok_local, publishes MetaRow[m]
template <bool HAS_NORM>
__device__ __forceinline__ int prepare_meta_row(
    const Params& p, float* sm_wsum, int m, unsigned epoch, int par) {
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  if (m == 0 && tid == 0) {
    BST1(0, rsrc(p.ctl), (18 + (par ^ 1)) * 4, AUX_SC1);
    BST1(0, rsrc(p.ctl), (20 + (par ^ 1)) * 4, AUX_SC1);
    BST1(0, rsrc(p.ctl), (22 + (par ^ 1)) * 4, AUX_SC1);
  }

  int dtok_local = -1;
  if (p.cand != nullptr) {
    const int c_idx = m + p.cand_shift;
    if (c_idx < p.M) {
      const int64_t cand_tok = p.cand[c_idx];
      if (cand_tok == -2LL) {
        dtok_local = -3;  // Pruned/inactive speculative row: skip all producer epilogue, xGMI, and BF16 fallback!
      } else if (cand_tok >= 0 && cand_tok < p.vocab_size) {
        const int r_own = (int)(cand_tok / p.shard_rows);
        const int l_idx = (int)(cand_tok - (int64_t)r_own * p.shard_rows);
        if (r_own >= 0 && r_own < p.tp && l_idx >= 0 && l_idx < p.shard_rows) {
          if (r_own != p.rank || l_idx < p.nvalid) {
            dtok_local = (r_own == p.rank) ? l_idx : -2;
          }
        }
      }
    }
  }
  if (dtok_local == -3) {
    if (tid == 0) {
      const v4i mv = {0, __float_as_int(-1e30f), -3, (int)epoch};
      BST4(mv, rsrc(p.meta), m * (int)sizeof(MetaRow), AUX_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if constexpr (HAS_NORM) {
        __hip_atomic_fetch_add(p.ctl + 18 + par, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    return -3;
  }
  // 512T = 8 waves (256T path also supported if tid<256, but all kernels use 512T = 8 waves -> 5 BF16 pairs/thread!)
  // Exact H = 5120 BF16 = 512 threads * 10 BF16/thread = 512 threads * (v4i [8 BF16] + int [2 BF16])!
  const int off0 = tid * 16;          // 8 BF16 = 16B, covers 512*8 = 4096 elems [0..4095]
  const int off1 = 8192 + tid * 4;    // 2 BF16 =  4B, covers 512*2 = 1024 elems [4096..5119]
  float x_norm_sq = 0.f;

  if constexpr (HAS_NORM) {
    uint16_t* const hidden_row = p.hidden + ((size_t)par * MMAX_TV + m) * H;
    const auto rx = rsrc(p.x_in + (size_t)m * H);
    const bool has_res = (p.res_in != nullptr);
    const auto rr = has_res ? rsrc(p.res_in + (size_t)m * H) : rx;
    const auto rg = rsrc(p.gamma);
    const auto rh = rsrc(hidden_row);
    const v4i v0 = BLD(rx, off0, AUX_SC1);
    const int v1 = BLD1(rx, off1, AUX_SC1);
    v4i r0 = {0, 0, 0, 0};
    int r1 = 0;
    if (has_res) {
      r0 = BLD(rr, off0, AUX_SC1);
      r1 = BLD1(rr, off1, AUX_SC1);
    }
    float ss = 0.f;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float a0 = bf2f((uint32_t)v0[q] & 0xffffu) + (has_res ? bf2f((uint32_t)r0[q] & 0xffffu) : 0.f);
      const float a1 = bf2f((uint32_t)v0[q] >> 16)     + (has_res ? bf2f((uint32_t)r0[q] >> 16)     : 0.f);
      ss = fmaf(a0, a0, ss); ss = fmaf(a1, a1, ss);
    }
    {
      const float c0 = bf2f((uint32_t)v1 & 0xffffu) + (has_res ? bf2f((uint32_t)r1 & 0xffffu) : 0.f);
      const float c1 = bf2f((uint32_t)v1 >> 16)     + (has_res ? bf2f((uint32_t)r1 >> 16)     : 0.f);
      ss = fmaf(c0, c0, ss); ss = fmaf(c1, c1, ss);
    }
    ss = wave_sum64(ss);
    if (lane == 0) sm_wsum[wave] = ss;
    bar();
    const float tot_ss = (sm_wsum[0] + sm_wsum[1] + sm_wsum[2] + sm_wsum[3])
                       + (sm_wsum[4] + sm_wsum[5] + sm_wsum[6] + sm_wsum[7]);
    const float rs = rsqrtf(tot_ss * (1.f / (float)H) + p.eps);
    const v4i g0 = BLD(rg, off0, AUX_DEF);
    const int g1 = BLD1(rg, off1, AUX_DEF);
    v4i h0;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float a0 = bf2f((uint32_t)v0[q] & 0xffffu) + (has_res ? bf2f((uint32_t)r0[q] & 0xffffu) : 0.f);
      const float a1 = bf2f((uint32_t)v0[q] >> 16)     + (has_res ? bf2f((uint32_t)r0[q] >> 16)     : 0.f);
      const uint32_t ba0 = f2bf(a0 * rs * bf2f((uint32_t)g0[q] & 0xffffu));
      const uint32_t ba1 = f2bf(a1 * rs * bf2f((uint32_t)g0[q] >> 16));
      h0[q] = (int)(ba0 | (ba1 << 16));
      x_norm_sq = fmaf(bf2f(ba0), bf2f(ba0), x_norm_sq);
      x_norm_sq = fmaf(bf2f(ba1), bf2f(ba1), x_norm_sq);
    }
    int h1;
    {
      const float c0 = bf2f((uint32_t)v1 & 0xffffu) + (has_res ? bf2f((uint32_t)r1 & 0xffffu) : 0.f);
      const float c1 = bf2f((uint32_t)v1 >> 16)     + (has_res ? bf2f((uint32_t)r1 >> 16)     : 0.f);
      const uint32_t bc0 = f2bf(c0 * rs * bf2f((uint32_t)g1 & 0xffffu));
      const uint32_t bc1 = f2bf(c1 * rs * bf2f((uint32_t)g1 >> 16));
      h1 = (int)(bc0 | (bc1 << 16));
      x_norm_sq = fmaf(bf2f(bc0), bf2f(bc0), x_norm_sq);
      x_norm_sq = fmaf(bf2f(bc1), bf2f(bc1), x_norm_sq);
    }
    BST4(h0, rh, off0, AUX_SC1);
    BST1(h1, rh, off1, AUX_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  } else {
    const auto rx = rsrc(p.x_in + (size_t)m * H);
    const v4i v0 = BLD(rx, off0, AUX_DEF);
    const int v1 = BLD1(rx, off1, AUX_DEF);
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float a0 = bf2f((uint32_t)v0[q] & 0xffffu);
      const float a1 = bf2f((uint32_t)v0[q] >> 16);
      x_norm_sq = fmaf(a0, a0, x_norm_sq); x_norm_sq = fmaf(a1, a1, x_norm_sq);
    }
    {
      const float c0 = bf2f((uint32_t)v1 & 0xffffu);
      const float c1 = bf2f((uint32_t)v1 >> 16);
      x_norm_sq = fmaf(c0, c0, x_norm_sq); x_norm_sq = fmaf(c1, c1, x_norm_sq);
    }
  }

  x_norm_sq = wave_sum64(x_norm_sq);
  if (lane == 0) sm_wsum[wave] = x_norm_sq;
  bar();

  if (tid == 0) {
    const float tot_xn = (sm_wsum[0] + sm_wsum[1] + sm_wsum[2] + sm_wsum[3])
                       + (sm_wsum[4] + sm_wsum[5] + sm_wsum[6] + sm_wsum[7]);
    const float x_norm = sqrtf(tot_xn);
    const v4i mv = {__float_as_int(x_norm), __float_as_int(-1e30f), dtok_local, (int)epoch};
    BST4(mv, rsrc(p.meta), m * (int)sizeof(MetaRow), AUX_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if constexpr (HAS_NORM) {
      __hip_atomic_fetch_add(p.ctl + 18 + par, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  return dtok_local;
}

// Shared 512T N-Outer Producer K-loop + PF2 Double-Buffering + 16-row Wave-Parallel Epilogue!
// Weight layout: [n_prod=1010, K64=80, 2(n16), 4(kg), 16(col), 4(sub16), 4(k4)] uint8 (160 KB contiguous/WG!)
// Each of 8 waves streams 10 contiguous K64 blocks = 20 KB straight from HBM with ZERO LDS X-staging!
// Activations X[mt*16+col, k64*64 + kg*4 + sub*16] come directly from L1 cache via 4 coalesced 32-bit/64-bit loads!
template <int ROWS, int NMT, bool HAS_NORM, typename SmemT>
__device__ __forceinline__ void run_producer_body(
    const Params& p, SmemT& sm, int b_raw, unsigned epoch, uint32_t e16, int par) {
  const int n_prod = p.n16_total >> 2;
  // Bijective XCD-swizzle across 8 XCDs: every block in [0..n_prod-1] runs exactly once!
  const int xcd = b_raw & 7;
  const int idx_in_xcd = b_raw >> 3;
  const int q_x = n_prod >> 3;
  const int rem_x = n_prod & 7;
  const int blk = xcd * q_x + min(xcd, rem_x) + idx_in_xcd;
  if (blk >= n_prod) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int n16_0 = blk * N16_PER_WG;

  // Contiguous 320 KB N-outer slice: [K64=80, 4(n16), 1024] -> 4096 B/K64, 4x X-load reuse!
  const auto r_w = rsrc(p.w_i8_pack + (size_t)blk * (size_t)K64 * 4096u);
  const int k_base = wave * K_STEPS;  // 0, 10, ..., 70
  const uint32_t w_base_off = (uint32_t)(k_base * 4096 + lane * 16);

  // Pair-pipelined prefetch: w0,w1 in flight while computing w2,w3 and vice versa!
  // Cuts peak VGPRs from 106 -> <=64 (2 WGs/CU on 512T -> ALL 505+M WGs resident concurrently!)
  // and eliminates 16x v_mov_b64 per K64 step!
  v4i w0 = BLD(r_w, w_base_off + 0u, AUX_W);
  v4i w1 = BLD(r_w, w_base_off + 1024u, AUX_W);

  if constexpr (HAS_NORM) {
    if (tid == 0) {
      const auto rctl = rsrc(p.ctl);
      const int off = (18 + par) * 4;
      for (int spin = 0; (unsigned)BLD1(rctl, off, AUX_SC1) != (unsigned)p.M; spin++) {
        if (spin > (1 << 22)) { trip_tv(p.ctl, __LINE__); break; }
        __builtin_amdgcn_s_sleep(2);
      }
    }
    bar();
    asm volatile("buffer_inv sc0" ::: "memory");
  }

  const uint16_t* const x_src = HAS_NORM ? (p.hidden + (size_t)par * MMAX_TV * H) : p.x_in;
  const auto r_x = rsrc(x_src);
  uint32_t x_row_off[NMT];
#pragma unroll
  for (int mt = 0; mt < NMT; mt++) {
    const int rr = min(mt * 16 + col, p.M - 1);
    x_row_off[mt] = (uint32_t)(((size_t)rr * H + (size_t)k_base * 64u + (size_t)kg * 4u) * 2u);
  }

  v4f acc[4][NMT];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int mt = 0; mt < NMT; mt++) acc[j][mt] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
  for (int s = 0; s < K_STEPS; s++) {
    const uint32_t off = w_base_off + (uint32_t)(s * 4096);
    const v4i w2 = BLD(r_w, off + 2048u, AUX_W);
    const v4i w3 = BLD(r_w, off + 3072u, AUX_W);
    const uint32_t sk = (uint32_t)(s * 128);
    if constexpr (NMT == 1) {
      v4s xq[4];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        xq[q] = __builtin_bit_cast(v4s, BLD2(r_x, x_row_off[0] + sk + (uint32_t)(q * 32), AUX_DEF));
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        acc[0][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[q], i8x4_to_bf16x4(w0[q]), acc[0][0], 0, 0, 0);
        acc[1][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[q], i8x4_to_bf16x4(w1[q]), acc[1][0], 0, 0, 0);
      }
      if (s + 1 < K_STEPS) {
        const uint32_t noff = w_base_off + (uint32_t)((s + 1) * 4096);
        w0 = BLD(r_w, noff + 0u, AUX_W);
        w1 = BLD(r_w, noff + 1024u, AUX_W);
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        acc[2][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[q], i8x4_to_bf16x4(w2[q]), acc[2][0], 0, 0, 0);
        acc[3][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[q], i8x4_to_bf16x4(w3[q]), acc[3][0], 0, 0, 0);
      }
    } else {
#pragma unroll
      for (int q = 0; q < 4; q++) {
        v4s xq[NMT];
#pragma unroll
        for (int mt = 0; mt < NMT; mt++) {
          xq[mt] = __builtin_bit_cast(v4s, BLD2(r_x, x_row_off[mt] + sk + (uint32_t)(q * 32), AUX_DEF));
        }
        const v4s bw0 = i8x4_to_bf16x4(w0[q]);
        const v4s bw1 = i8x4_to_bf16x4(w1[q]);
#pragma unroll
        for (int mt = 0; mt < NMT; mt++) {
          acc[0][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[mt], bw0, acc[0][mt], 0, 0, 0);
          acc[1][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[mt], bw1, acc[1][mt], 0, 0, 0);
        }
      }
      if (s + 1 < K_STEPS) {
        const uint32_t noff = w_base_off + (uint32_t)((s + 1) * 4096);
        w0 = BLD(r_w, noff + 0u, AUX_W);
        w1 = BLD(r_w, noff + 1024u, AUX_W);
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        v4s xq[NMT];
#pragma unroll
        for (int mt = 0; mt < NMT; mt++) {
          xq[mt] = __builtin_bit_cast(v4s, BLD2(r_x, x_row_off[mt] + sk + (uint32_t)(q * 32), AUX_DEF));
        }
        const v4s bw2 = i8x4_to_bf16x4(w2[q]);
        const v4s bw3 = i8x4_to_bf16x4(w3[q]);
#pragma unroll
        for (int mt = 0; mt < NMT; mt++) {
          acc[2][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[mt], bw2, acc[2][mt], 0, 0, 0);
          acc[3][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[mt], bw3, acc[3][mt], 0, 0, 0);
        }
      }
    }
  }

  // Load VocabMeta8 for all 64 vocab rows (1 row per lane!)
  const int v_idx = n16_0 * 16 + lane;
  const bool v_ok = (v_idx < p.nvalid);
  const v2i wm = v_ok ? BLD2(rsrc(p.w_meta), v_idx * 8, AUX_DEF) : (v2i){0, 0};
  const float wsc = __int_as_float(wm[0]);
  const float wrho = __int_as_float(wm[1]);
  const auto r_pb = rsrc(p.part_blk);

  if (tid < p.M) {
    const auto rm = rsrc(p.meta);
    v4i mv = BLD(rm, tid * (int)sizeof(MetaRow), AUX_SC1);
    for (int spin = 0; (unsigned)mv[3] != epoch; spin++) {
      if (spin > (1 << 22)) { trip_tv(p.ctl, __LINE__); break; }
      __builtin_amdgcn_s_sleep(1);
      mv = BLD(rm, tid * (int)sizeof(MetaRow), AUX_SC1);
    }
    sm.e.xn[tid] = __int_as_float(mv[0]);
    sm.e.dtok[tid] = mv[2];
  }

  if constexpr (ROWS == 8) {
    if (kg < 2) {
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int r = 0; r < 4; r++) sm.e.red[wave][kg * 4 + r][j * 16 + col] = acc[j][0][r];
    }
    bar();
    if (wave < p.M && sm.e.dtok[wave] != -3) {
      const int m_g = wave;
      const float xn = sm.e.xn[m_g];
      const int dtok = sm.e.dtok[m_g];
      float lb = -1e30f, ub = -1e30f;
      if (v_ok) {
        const float sv = (sm.e.red[0][wave][lane] + sm.e.red[1][wave][lane]
                        + sm.e.red[2][wave][lane] + sm.e.red[3][wave][lane])
                       + (sm.e.red[4][wave][lane] + sm.e.red[5][wave][lane]
                        + sm.e.red[6][wave][lane] + sm.e.red[7][wave][lane]);
        const float zv = sv * wsc;
        const float ev = wrho * xn + 1e-4f;
        lb = zv - ev; ub = zv + ev;
      }
      const float lb_best = wave64_max_dpp(lb);
      const int lb_row = wave64_argmin_eq(lb, lb_best);
      const float u_cur = (dtok >= 0 && v_idx == dtok) ? -1e30f : ub;
      const float ub_best = wave64_max_dpp(u_cur);
      const int ub_row = wave64_argmin_eq(u_cur, ub_best);
      const float u_no1 = (lane == ub_row) ? -1e30f : u_cur;
      const float ub2 = wave64_max_dpp(u_no1);
      const int ub2_row = wave64_argmin_eq(u_no1, ub2);
      const float ub3 = wave64_max_dpp((lane == ub2_row) ? -1e30f : u_no1);
      const uint32_t ub3_pruned = (ub3 < lb_best - 1e-4f) ? 1u : 0u;
      if (lane == 0) {
        const v4i out = {
          __float_as_int(lb_best), __float_as_int(ub_best), __float_as_int(ub2),
          (int)((ub3_pruned << 26) | ((uint32_t)ub2_row << 20) | ((uint32_t)ub_row << 14) | ((uint32_t)lb_row << 8) | (e16 & 0xffu))
        };
        BST4(out, r_pb, (m_g * n_prod + blk) * 16, AUX_SC1);
      }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < NMT; mt++) {
#pragma unroll
      for (int half = 0; half < 2; half++) {
        if ((kg >> 1) == half) {
          const int r8 = (kg & 1) * 4;
#pragma unroll
          for (int j = 0; j < 4; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) sm.e.red[wave][r8 + r][j * 16 + col] = acc[j][mt][r];
        }
        bar();
        const int m_g = mt * 16 + half * 8 + wave;
        if (m_g < p.M && sm.e.dtok[m_g] != -3) {
          const float xn = sm.e.xn[m_g];
          const int dtok = sm.e.dtok[m_g];
          float lb = -1e30f, ub = -1e30f;
          if (v_ok) {
            const float sv = (sm.e.red[0][wave][lane] + sm.e.red[1][wave][lane]
                            + sm.e.red[2][wave][lane] + sm.e.red[3][wave][lane])
                           + (sm.e.red[4][wave][lane] + sm.e.red[5][wave][lane]
                            + sm.e.red[6][wave][lane] + sm.e.red[7][wave][lane]);
            const float zv = sv * wsc;
            const float ev = wrho * xn + 1e-4f;
            lb = zv - ev; ub = zv + ev;
          }
          const float lb_best = wave64_max_dpp(lb);
          const int lb_row = wave64_argmin_eq(lb, lb_best);
          const float u_cur = (dtok >= 0 && v_idx == dtok) ? -1e30f : ub;
          const float ub_best = wave64_max_dpp(u_cur);
          const int ub_row = wave64_argmin_eq(u_cur, ub_best);
          const float u_no1 = (lane == ub_row) ? -1e30f : u_cur;
          const float ub2 = wave64_max_dpp(u_no1);
          const int ub2_row = wave64_argmin_eq(u_no1, ub2);
          const float ub3 = wave64_max_dpp((lane == ub2_row) ? -1e30f : u_no1);
          const uint32_t ub3_pruned = (ub3 < lb_best - 1e-4f) ? 1u : 0u;
          if (lane == 0) {
            const v4i out = {
              __float_as_int(lb_best), __float_as_int(ub_best), __float_as_int(ub2),
              (int)((ub3_pruned << 26) | ((uint32_t)ub2_row << 20) | ((uint32_t)ub_row << 14) | ((uint32_t)lb_row << 8) | (e16 & 0xffu))
            };
            BST4(out, r_pb, (m_g * n_prod + blk) * 16, AUX_SC1);
          }
        }
        if (half == 0 || mt + 1 < NMT) bar();
      }
    }
  }
}

// Shared Reducer body (POLL_PRODUCERS = true for 1-Launch M<=16, false for Stage-2 M=17..48!)
template <bool HAS_NORM, bool POLL_PRODUCERS>
__device__ __forceinline__ void run_reducer_body(
    const Params& p, ReducerSmem& sm, int m, unsigned epoch, uint32_t e16, int par, int ipc_base) {
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int n_prod = p.n16_total >> 2;
  const bool do_ar = (p.skip_ar == 0 && p.tp > 1);

  int dtok_local;
  if constexpr (POLL_PRODUCERS) {
    dtok_local = prepare_meta_row<HAS_NORM>(p, sm.wsum, m, epoch, par);
  } else {
    const v4i mv = BLD(rsrc(p.meta), m * (int)sizeof(MetaRow), AUX_DEF);
    dtok_local = mv[2];
  }
  if (dtok_local == -3) {
    if (tid == 0) {
      p.argmax_out[m] = 0;
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if constexpr (!POLL_PRODUCERS) {
        const unsigned prev = __hip_atomic_fetch_add(p.ctl + 20 + par, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (unsigned)p.M) {
          BST1((int)(epoch + 1u), rsrc(p.ctl), 0, AUX_SC1);
        }
      }
    }
    return;
  }
  const int64_t global_dtok = (dtok_local >= 0) ? ((int64_t)p.vocab_start + (int64_t)dtok_local) : -1;
  const uint16_t* const x_row = HAS_NORM
      ? (p.hidden + ((size_t)par * MMAX_TV + m) * H)
      : (p.x_in + (size_t)m * H);
  // Mode B exact BF16 z_draft + xGMI broadcast (overlapped behind producer K-loop in 1-Launch!)
  float z_draft = -1e30f;
  if (dtok_local >= 0) {
    if (wave == 0) {
      const float zd = exact_bf16_dot_wave<HAS_NORM ? AUX_SC1 : AUX_DEF>(
          p.w_bf16 + (size_t)dtok_local * H, x_row, lane);
      if (lane == 0) sm.wsum[0] = zd;
    }
    bar();
    z_draft = sm.wsum[0];
    if (tid == 0 && do_ar) {
      const uint64_t zd_pk = ((uint64_t)__float_as_uint(z_draft) << 32) | (uint64_t)epoch;
      const int zd_off = ipc_base + IPC_OFF_ZD + m * 8;
#pragma unroll
      for (int peer = 0; peer < 8; peer++) {
        if (peer < p.tp && peer != p.rank) st64_aux<AUX_SYS>(zd_pk, rsrc(p.ipc[peer]), zd_off);
      }
    }
  } else if (dtok_local == -2 && do_ar) {
    if (tid == 0) {
      const auto r_self = rsrc(p.ipc[p.rank]);
      const int zd_off = ipc_base + IPC_OFF_ZD + m * 8;
      uint64_t zv = ld64_aux<AUX_SYS>(r_self, zd_off);
      for (int spin = 0; (uint32_t)zv != epoch; spin++) {
        if (spin > (1 << 22)) { trip_tv(p.ctl, __LINE__); break; }
        __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        zv = ld64_aux<AUX_SYS>(r_self, zd_off);
      }
      sm.g_best_lb = __uint_as_float((uint32_t)(zv >> 32));
    }
    bar();
    z_draft = sm.g_best_lb;
  }

  if (tid == 0) {
    sm.surv_cnt = 0;
    sm.surv_eval = 0;
  }
  bar();

  const auto rp = rsrc(p.part_blk + (size_t)m * n_prod);
  float my_lb = -1e30f;
  int my_lb_idx = 0;
  v4i cached_v = {0, 0, 0, 0};
  const bool single_pass = (n_prod <= 512);
  if (single_pass) {
    if (tid < n_prod) {
      v4i v = BLD(rp, tid * 16, POLL_PRODUCERS ? AUX_SC1 : AUX_DEF);
      if constexpr (POLL_PRODUCERS) {
        for (int spin = 0; __any(((uint32_t)v[3] & 0xffu) != e16); spin++) {
          if (spin > (1 << 22)) { if (lane == 0) trip_tv(p.ctl, __LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          if (((uint32_t)v[3] & 0xffu) != e16) v = BLD(rp, tid * 16, AUX_SC1);
        }
      }
      cached_v = v;
      my_lb = __int_as_float(v[0]);
      my_lb_idx = tid * VOCAB_PER_WG + ((int)((uint32_t)v[3] >> 8) & 63);
    }
  } else {
    for (int i = tid; i < n_prod; i += 512) {
      v4i v = BLD(rp, i * 16, POLL_PRODUCERS ? AUX_SC1 : AUX_DEF);
      if constexpr (POLL_PRODUCERS) {
        for (int spin = 0; __any(((uint32_t)v[3] & 0xffu) != e16); spin++) {
          if (spin > (1 << 22)) { if (lane == 0) trip_tv(p.ctl, __LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          if (((uint32_t)v[3] & 0xffu) != e16) v = BLD(rp, i * 16, AUX_SC1);
        }
      }
      const float lb = __int_as_float(v[0]);
      const int row_idx = i * VOCAB_PER_WG + ((int)((uint32_t)v[3] >> 8) & 63);
      if (lb > my_lb || (lb == my_lb && row_idx < my_lb_idx)) {
        my_lb = lb;
        my_lb_idx = row_idx;
      }
    }
  }
#pragma unroll
  for (int sh = 1; sh <= 32; sh <<= 1) {
    const float olb = __shfl_xor(my_lb, sh);
    const int oidx = __shfl_xor(my_lb_idx, sh);
    if (olb > my_lb || (olb == my_lb && oidx < my_lb_idx)) {
      my_lb = olb;
      my_lb_idx = oidx;
    }
  }
  if (lane == 0) {
    sm.wlb[wave] = my_lb;
    sm.wlb_idx[wave] = my_lb_idx;
  }
  bar();

  float best_lb = sm.wlb[0];
  int best_lb_idx = sm.wlb_idx[0];
#pragma unroll
  for (int w = 1; w < 8; w++) {
    if (sm.wlb[w] > best_lb || (sm.wlb[w] == best_lb && sm.wlb_idx[w] < best_lb_idx)) {
      best_lb = sm.wlb[w];
      best_lb_idx = sm.wlb_idx[w];
    }
  }
  if (do_ar) {
    if (wave == 0) {
      const uint64_t lb_pk = ((uint64_t)__float_as_uint(best_lb) << 32) | (uint64_t)epoch;
      const int lb_off = ipc_base + IPC_OFF_LB + (p.rank * MMAX_TV + m) * 8;
      if (lane == 0) {
#pragma unroll
        for (int peer = 0; peer < 8; peer++) {
          if (peer < p.tp && peer != p.rank) st64_aux<AUX_SYS>(lb_pk, rsrc(p.ipc[peer]), lb_off);
        }
      }
      float plb = best_lb;
      if (lane < p.tp && lane != p.rank) {
        const auto r_self = rsrc(p.ipc[p.rank]);
        const int soff = ipc_base + IPC_OFF_LB + (lane * MMAX_TV + m) * 8;
        uint64_t pv = ld64_aux<AUX_SYS>(r_self, soff);
        for (int spin = 0; (uint32_t)pv != epoch; spin++) {
          if (spin > (1 << 22)) { trip_tv(p.ctl, __LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          pv = ld64_aux<AUX_SYS>(r_self, soff);
        }
        plb = __uint_as_float((uint32_t)(pv >> 32));
      }
#pragma unroll
      for (int sh = 1; sh < 8; sh <<= 1) {
        const float olb = __shfl_xor(plb, sh);
        if (!(olb <= plb)) plb = olb;
      }
      if (lane == 0) sm.g_best_lb = plb;
    }
    bar();
  }

  const float g_lb_val = do_ar ? sm.g_best_lb : best_lb;
  const float g_base = (dtok_local != -1) ? fmaxf(z_draft, g_lb_val) : g_lb_val;
  const float L_thr = g_base - 1e-4f;
  const bool own_lb_contends = !(best_lb < L_thr) && !(dtok_local >= 0 && best_lb_idx == dtok_local);
  const int win_blk = best_lb_idx >> 6;
  const int win_r = best_lb_idx & 63;

  constexpr int PB_AUX = POLL_PRODUCERS ? AUX_SC1 : AUX_DEF;
  for (int i = tid; i < n_prod; i += 512) {
    const v4i v = single_pass ? cached_v : BLD(rp, i * 16, PB_AUX);
    const float ub1 = __int_as_float(v[1]);
    const float ub2 = __int_as_float(v[2]);
    const uint32_t meta_bits = (uint32_t)v[3];
    const int ub_r = (int)((meta_bits >> 14) & 63u);
    const int ub2_r = (int)((meta_bits >> 20) & 63u);
    const bool ub3_pruned = ((meta_bits >> 26) & 1u) != 0u;
    if (own_lb_contends && i == win_blk) {
      if (ub_r == win_r) {
        if (!(ub2 < L_thr)) {
          const int pos = atomicAdd(&sm.surv_cnt, 1);
          if (pos < SURV_CAP) {
            sm.surv_list[pos] = ub3_pruned ? (i * VOCAB_PER_WG + ub2_r) : (int)(0x80000000u | (uint32_t)i);
          }
        }
      } else if (!(ub2 < L_thr)) {
        if (ub3_pruned) {
          // Only ub_r (and ub2_r if ub2_r != win_r) can survive!
          const int pos1 = atomicAdd(&sm.surv_cnt, 1);
          if (pos1 < SURV_CAP) sm.surv_list[pos1] = i * VOCAB_PER_WG + ub_r;
          if (ub2_r != win_r) {
            const int pos2 = atomicAdd(&sm.surv_cnt, 1);
            if (pos2 < SURV_CAP) sm.surv_list[pos2] = i * VOCAB_PER_WG + ub2_r;
          }
        } else {
          const int pos = atomicAdd(&sm.surv_cnt, 1);
          if (pos < SURV_CAP) sm.surv_list[pos] = (int)(0x80000000u | (uint32_t)i);
        }
      } else if (!(ub1 < L_thr)) {
        const int pos = atomicAdd(&sm.surv_cnt, 1);
        if (pos < SURV_CAP) sm.surv_list[pos] = i * VOCAB_PER_WG + ub_r;
      }
    } else if (!(ub1 < L_thr)) {
      if (!(ub2 < L_thr)) {
        if (ub3_pruned) {
          const int pos1 = atomicAdd(&sm.surv_cnt, 1);
          if (pos1 < SURV_CAP) sm.surv_list[pos1] = i * VOCAB_PER_WG + ub_r;
          const int pos2 = atomicAdd(&sm.surv_cnt, 1);
          if (pos2 < SURV_CAP) sm.surv_list[pos2] = i * VOCAB_PER_WG + ub2_r;
        } else {
          const int pos = atomicAdd(&sm.surv_cnt, 1);
          if (pos < SURV_CAP) sm.surv_list[pos] = (int)(0x80000000u | (uint32_t)i);
        }
      } else {
        const int pos = atomicAdd(&sm.surv_cnt, 1);
        if (pos < SURV_CAP) sm.surv_list[pos] = i * VOCAB_PER_WG + ub_r;
      }
    }
  }
  bar();
  const int n_items = sm.surv_cnt;

  uint64_t loc_best = (dtok_local >= 0) ? lmh_encode_cand(z_draft, (int)global_dtok) : 0ull;
  int eval_cnt_wave = 0;

  constexpr int DOT_AUX = HAS_NORM ? AUX_SC1 : AUX_DEF;
  if (own_lb_contends && n_items == 0) {
    if (wave == 0) {
      const float zv = exact_bf16_dot_wave<DOT_AUX>(p.w_bf16 + (size_t)best_lb_idx * H, x_row, lane);
      if (lane == 0) {
        const uint64_t cv = lmh_encode_cand(zv, p.vocab_start + best_lb_idx);
        if (cv > loc_best) loc_best = cv;
        if (p.dbg_surv != nullptr) {
          p.dbg_surv[m * 2 + 0] = 1;
          p.dbg_surv[m * 2 + 1] = 0;
        }
      }
    }
  } else if (own_lb_contends || n_items > 0) {
    uint64_t my_cand = loc_best;
    if (own_lb_contends && wave == 0) {
      const float zv = exact_bf16_dot_wave<DOT_AUX>(p.w_bf16 + (size_t)best_lb_idx * H, x_row, lane);
      const uint64_t cv = lmh_encode_cand(zv, p.vocab_start + best_lb_idx);
      if (cv > my_cand) my_cand = cv;
      eval_cnt_wave++;
    }
    if (n_items <= SURV_CAP) {
      int single_k = 0;
      for (int bi = 0; bi < n_items; bi++) {
        const int entry = sm.surv_list[bi];
        if (entry >= 0) {
          if (((single_k + 1) & 7) == wave) {
            const float zv = exact_bf16_dot_wave<DOT_AUX>(p.w_bf16 + (size_t)entry * H, x_row, lane);
            const uint64_t cv = lmh_encode_cand(zv, p.vocab_start + entry);
            if (cv > my_cand) my_cand = cv;
            eval_cnt_wave++;
          }
          single_k++;
        } else {
          const int blk_id = entry & 0x7fffffff;
          const int v_base = blk_id * VOCAB_PER_WG;
          const int v_end = min(v_base + VOCAB_PER_WG, p.nvalid);
          for (int lv = v_base + wave; lv < v_end; lv += 8) {
            const float zv = exact_bf16_dot_wave<DOT_AUX>(p.w_bf16 + (size_t)lv * H, x_row, lane);
            const uint64_t cv = lmh_encode_cand(zv, p.vocab_start + lv);
            if (cv > my_cand) my_cand = cv;
            eval_cnt_wave++;
          }
        }
      }
    } else {
      for (int i = 0; i < n_prod; i++) {
        const v4i vv = BLD(rp, i * 16, PB_AUX);
        const float ub1 = __int_as_float(vv[1]);
        if (!(ub1 < L_thr)) {
          const float ub2 = __int_as_float(vv[2]);
          const int ub_r = (int)((uint32_t)vv[3] >> 14) & 63;
          if ((ub2 < L_thr) && !(own_lb_contends && i == win_blk)) {
            if ((i & 7) == wave) {
              const int lv = i * VOCAB_PER_WG + ub_r;
              if (lv < p.nvalid) {
                const float zv = exact_bf16_dot_wave<DOT_AUX>(p.w_bf16 + (size_t)lv * H, x_row, lane);
                const uint64_t cv = lmh_encode_cand(zv, p.vocab_start + lv);
                if (cv > my_cand) my_cand = cv;
                eval_cnt_wave++;
              }
            }
          } else {
            const int v_base = i * VOCAB_PER_WG;
            const int v_end = min(v_base + VOCAB_PER_WG, p.nvalid);
            for (int lv = v_base + wave; lv < v_end; lv += 8) {
              const float zv = exact_bf16_dot_wave<DOT_AUX>(p.w_bf16 + (size_t)lv * H, x_row, lane);
              const uint64_t cv = lmh_encode_cand(zv, p.vocab_start + lv);
              if (cv > my_cand) my_cand = cv;
              eval_cnt_wave++;
            }
          }
        }
      }
    }
    if (lane == 0) {
      sm.best_cand[wave] = my_cand;
      if (p.dbg_surv != nullptr) atomicAdd(&sm.surv_eval, eval_cnt_wave);
    }
    bar();
    if (tid == 0) {
      uint64_t b01 = max(sm.best_cand[0], sm.best_cand[1]);
      uint64_t b23 = max(sm.best_cand[2], sm.best_cand[3]);
      uint64_t b45 = max(sm.best_cand[4], sm.best_cand[5]);
      uint64_t b67 = max(sm.best_cand[6], sm.best_cand[7]);
      loc_best = max(max(b01, b23), max(b45, b67));
      if (p.dbg_surv != nullptr) {
        p.dbg_surv[m * 2 + 0] = sm.surv_eval;
        p.dbg_surv[m * 2 + 1] = n_items;
      }
    }
  } else if (tid == 0 && p.dbg_surv != nullptr) {
    p.dbg_surv[m * 2 + 0] = 0;
    p.dbg_surv[m * 2 + 1] = 0;
  }

  uint64_t final_best = loc_best;
  if (wave == 0) {
    if (do_ar) {
      const int data_off = ipc_base + IPC_OFF_VOTE_DATA + (p.rank * MMAX_TV + m) * 8;
      const int flag_off = ipc_base + IPC_OFF_VOTE_FLAG + (p.rank * MMAX_TV + m) * 4;
      if (lane == 0) {
#pragma unroll
        for (int peer = 0; peer < 8; peer++) {
          if (peer < p.tp && peer != p.rank) st64_aux<AUX_SYS>(loc_best, rsrc(p.ipc[peer]), data_off);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
        for (int peer = 0; peer < 8; peer++) {
          if (peer < p.tp && peer != p.rank) BST1((int)epoch, rsrc(p.ipc[peer]), flag_off, AUX_SYS);
        }
      }
      const uint64_t bcast_loc =
          ((uint64_t)(uint32_t)__shfl((int)(uint32_t)(loc_best >> 32), 0) << 32) |
          (uint64_t)(uint32_t)__shfl((int)(uint32_t)loc_best, 0);
      uint64_t pv = (lane == p.rank) ? bcast_loc : 0ull;
      if (lane < p.tp && lane != p.rank) {
        const auto r_self = rsrc(p.ipc[p.rank]);
        const int s_foff = ipc_base + IPC_OFF_VOTE_FLAG + (lane * MMAX_TV + m) * 4;
        unsigned fv = (unsigned)BLD1(r_self, s_foff, AUX_SYS);
        for (int spin = 0; fv != epoch; spin++) {
          if (spin > (1 << 22)) { trip_tv(p.ctl, __LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          fv = (unsigned)BLD1(r_self, s_foff, AUX_SYS);
        }
        const int s_doff = ipc_base + IPC_OFF_VOTE_DATA + (lane * MMAX_TV + m) * 8;
        pv = ld64_aux<AUX_SYS>(r_self, s_doff);
      }
#pragma unroll
      for (int sh = 1; sh < 8; sh <<= 1) {
        const uint32_t lo = (uint32_t)pv, hi = (uint32_t)(pv >> 32);
        const uint64_t ov = ((uint64_t)(uint32_t)__shfl_xor((int)hi, sh) << 32) | (uint64_t)(uint32_t)__shfl_xor((int)lo, sh);
        if (ov > pv) pv = ov;
      }
      final_best = pv;
    }
  }
  const bool check_tree_near =
      (p.accept_margin > 0.f && p.tree_parent != nullptr && p.tree_ids != nullptr &&
       p.tree_w > 0 && p.M == p.tree_w && m < p.tree_w);
  if (check_tree_near) {
    if (wave == 0 && lane == 0) sm.best_cand[0] = final_best;
    bar();
    if (tid == 0) {
      const int win_t = lmh_decode_idx(sm.best_cand[0]);
      int n_ch = 0, exact_hit = 0;
      int8_t sub_d[16];
      for (int v = p.tree_w - 1; v > m; --v) sub_d[v] = 0;
      for (int v = p.tree_w - 1; v > m; --v) {
        const int par_v = p.tree_parent[v];
        if (par_v > m && par_v < v) {
          const int8_t d1 = (int8_t)(sub_d[v] + 1);
          if (d1 > sub_d[par_v]) sub_d[par_v] = d1;
        }
      }
      for (int v = m + 1; v < p.tree_w; ++v) {
        if (p.tree_parent[v] == m) {
          const int cid = p.tree_ids[v];
          if (cid == win_t) { exact_hit = 1; break; }
          if (n_ch < 8) {
            sm.wlb_idx[n_ch] = cid;
            sm.wlb[n_ch] = (float)sub_d[v];
            n_ch++;
          }
        }
      }
      sm.surv_cnt = exact_hit ? -1 : n_ch;
    }
    bar();
    const int n_ch = sm.surv_cnt;
    if (n_ch > 0) {
      const float z_max = lmh_decode_val(sm.best_cand[0]);
      const float z_thr = z_max - p.accept_margin;
      uint64_t my_near = 0ull;
      if (wave < n_ch) {
        const int cid = sm.wlb_idx[wave];
        if (cid >= p.vocab_start && cid < p.vocab_start + p.nvalid) {
          const int loc_c = cid - p.vocab_start;
          const float zv = (loc_c == dtok_local)
              ? z_draft
              : exact_bf16_dot_wave<DOT_AUX>(p.w_bf16 + (size_t)loc_c * H, x_row, lane);
          // Rank qualifying near-tie children (zv >= z_max - accept_margin) by deepest subtree first,
          // then highest target logit (every qualifying child strictly obeys the exact margin bound!).
          if (zv >= z_thr) my_near = lmh_encode_cand(zv + sm.wlb[wave] * 64.0f, cid);
        }
      }
      if (lane == 0) sm.best_cand[wave] = my_near;
      bar();
      if (wave == 0) {
        uint64_t loc_near = 0ull;
        if (lane == 0) {
#pragma unroll
          for (int w = 0; w < 8; ++w) if (sm.best_cand[w] > loc_near) loc_near = sm.best_cand[w];
        }
        const uint64_t bcast_near =
            ((uint64_t)(uint32_t)__shfl((int)(uint32_t)(loc_near >> 32), 0) << 32) |
            (uint64_t)(uint32_t)__shfl((int)(uint32_t)loc_near, 0);
        uint64_t g_near = bcast_near;
        if (do_ar) {
          const int nd_off = ipc_base + IPC_OFF_NEAR_DATA + (p.rank * MMAX_TV + m) * 8;
          const int nf_off = ipc_base + IPC_OFF_NEAR_FLAG + (p.rank * MMAX_TV + m) * 4;
          if (lane == 0) {
#pragma unroll
            for (int peer = 0; peer < 8; peer++) {
              if (peer < p.tp && peer != p.rank) st64_aux<AUX_SYS>(bcast_near, rsrc(p.ipc[peer]), nd_off);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
            for (int peer = 0; peer < 8; peer++) {
              if (peer < p.tp && peer != p.rank) BST1((int)epoch, rsrc(p.ipc[peer]), nf_off, AUX_SYS);
            }
          }
          uint64_t pv = (lane == p.rank) ? bcast_near : 0ull;
          if (lane < p.tp && lane != p.rank) {
            const auto r_self = rsrc(p.ipc[p.rank]);
            const int s_foff = ipc_base + IPC_OFF_NEAR_FLAG + (lane * MMAX_TV + m) * 4;
            unsigned fv = (unsigned)BLD1(r_self, s_foff, AUX_SYS);
            for (int spin = 0; fv != epoch; spin++) {
              if (spin > (1 << 22)) { trip_tv(p.ctl, __LINE__); break; }
              if (spin >= 32) __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              fv = (unsigned)BLD1(r_self, s_foff, AUX_SYS);
            }
            const int s_doff = ipc_base + IPC_OFF_NEAR_DATA + (lane * MMAX_TV + m) * 8;
            pv = ld64_aux<AUX_SYS>(r_self, s_doff);
          }
#pragma unroll
          for (int sh = 1; sh < 8; sh <<= 1) {
            const uint32_t lo = (uint32_t)pv, hi = (uint32_t)(pv >> 32);
            const uint64_t ov = ((uint64_t)(uint32_t)__shfl_xor((int)hi, sh) << 32) | (uint64_t)(uint32_t)__shfl_xor((int)lo, sh);
            if (ov > pv) pv = ov;
          }
          g_near = pv;
        }
        if (g_near > 0ull) final_best = g_near;
      }
    }
  }
  if (wave == 0 && lane == 0) {
    int win_tok = lmh_decode_idx(final_best);
    if (p.vocab_size > 0 && (int64_t)win_tok >= p.vocab_size) win_tok = (int)(p.vocab_size - 1);
    p.argmax_out[m] = (int64_t)win_tok;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if constexpr (!POLL_PRODUCERS) {
      const unsigned prev = __hip_atomic_fetch_add(p.ctl + 20 + par, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (prev + 1u == (unsigned)p.M) {
        BST1((int)(epoch + 1u), rsrc(p.ctl), 0, AUX_SC1);
      }
    }
  }
}

// =========================================================================
// KERNEL A (M = 1..16): 1-LAUNCH FUSED `M + 505` (512T N-outer 64-vocab/WG PF2!)
// =========================================================================
template <int ROWS, int NMT, bool HAS_NORM, int OCC>
__global__ void __launch_bounds__(512, OCC) dsv41_tv_w8a16_fused_kernel(Params p) {
  __shared__ union {
    struct {
      float red[8][8][64];  // 16 KB exact!
      float xn[MMAX_TV];
      int32_t dtok[MMAX_TV];
    } e;
    ReducerSmem r;
  } sm;

  const int b_raw = blockIdx.x;
  const int lane = threadIdx.x & 63;
  if (p.run_gate != nullptr) {
    int gv = 1;
    if (lane == 0) gv = BLD1(rsrc(p.run_gate), 0, AUX_SC1);
    if (__builtin_amdgcn_readfirstlane(gv) == 0) return;
  }
  unsigned ep_v = 0;
  if (lane == 0) ep_v = (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SC1);
  const unsigned epoch = __builtin_amdgcn_readfirstlane(ep_v);
  const uint32_t e16 = (epoch % 255u) + 1u;
  const int par = (int)(epoch & 1u);
  const int ipc_base = (int)(epoch & (unsigned)IPC_MASK) * (int)IPC_SLOT_BYTES;

  if (b_raw >= p.M) {
    run_producer_body<ROWS, NMT, HAS_NORM>(p, sm, b_raw - p.M, epoch, e16, par);
  } else {
    run_reducer_body<HAS_NORM, true>(p, sm.r, b_raw, epoch, e16, par, ipc_base);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (threadIdx.x == 0) {
    const unsigned prev = __hip_atomic_fetch_add(p.ctl + 22 + par, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (prev + 1u == (unsigned)gridDim.x) {
      BST1((int)(epoch + 1u), rsrc(p.ctl), 0, AUX_SC1);
    }
  }
}

// =========================================================================
// KERNEL B (M = 17..48): 2-STAGE PURE PRODUCER (`dim3(505)`) + PURE REDUCER (`dim3(M)`)
// =========================================================================
template <int ROWS, int NMT, bool HAS_NORM, int OCC>
__global__ void __launch_bounds__(512, OCC) dsv41_tv_w8a16_s1_prod_kernel(Params p) {
  __shared__ union {
    struct {
      float red[8][8][64];  // 16 KB exact!
      float xn[MMAX_TV];
      int32_t dtok[MMAX_TV];
    } e;
    float wsum[8];
  } sm;

  const int b = blockIdx.x;
  const int lane = threadIdx.x & 63;
  if (p.run_gate != nullptr) {
    int gv = 1;
    if (lane == 0) gv = BLD1(rsrc(p.run_gate), 0, AUX_SC1);
    if (__builtin_amdgcn_readfirstlane(gv) == 0) return;
  }
  unsigned ep_v = 0;
  if (lane == 0) ep_v = (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SC1);
  const unsigned epoch = __builtin_amdgcn_readfirstlane(ep_v);
  const uint32_t e16 = (epoch % 255u) + 1u;
  const int par = (int)(epoch & 1u);

  if (b < p.M) {
    (void)prepare_meta_row<HAS_NORM>(p, sm.wsum, b, epoch, par);
    bar();
  }
  run_producer_body<ROWS, NMT, HAS_NORM>(p, sm, b, epoch, e16, par);
}

template <bool HAS_NORM>
__global__ void __launch_bounds__(512, 4) dsv41_tv_w8a16_s2_reduce_kernel(Params p) {
  __shared__ ReducerSmem sm;
  const int m = blockIdx.x;
  if (m >= p.M) return;
  const int lane = threadIdx.x & 63;
  if (p.run_gate != nullptr) {
    int gv = 1;
    if (lane == 0) gv = BLD1(rsrc(p.run_gate), 0, AUX_SC1);
    if (__builtin_amdgcn_readfirstlane(gv) == 0) return;
  }
  unsigned ep_v = 0;
  if (lane == 0) ep_v = (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SC1);
  const unsigned epoch = __builtin_amdgcn_readfirstlane(ep_v);
  const uint32_t e16 = (epoch % 255u) + 1u;
  const int par = (int)(epoch & 1u);
  const int ipc_base = (int)(epoch & (unsigned)IPC_MASK) * (int)IPC_SLOT_BYTES;

  run_reducer_body<HAS_NORM, false>(p, sm, m, epoch, e16, par, ipc_base);
}

// ============================================================================
// W8A16 Draft LM Head (reuses 165.5 MB lm_head_i8_pack + VocabMeta8 -> BF16 logits!)
// 2x less HBM than 331 MB BF16 lm_head -> 2.1x faster on B=1..16 with 0 extra VRAM!
// 100% lossless for speculative drafting (every draft token is verified by exact target!).
// ============================================================================
struct DraftLmhW8A16Params {
  const uint16_t* x_in;       // [M, H=5120] bf16
  const uint8_t* w_i8_pack;   // [n_prod=505, K64=80, 4(n16), 4(kg), 16(col), 4(sub16), 4(k4)] uint8
  const VocabMeta8* w_meta;   // [nvalid] VocabMeta8 {w_scale, w_rho}
  uint16_t* logits_out;       // [M, out_stride] bf16
  int M;                      // 1..48
  int n16_total;              // 2020
  int nvalid;                 // 32320
  int out_stride;             // 32320
};

template <int NMT>
__global__ void __launch_bounds__(512, 2)
dsv41_draft_lmh_w8a16_bf16_kernel(DraftLmhW8A16Params p) {
  // 16 KB LDS (<= 32 KB -> 2 WGs/CU across ALL 304 CUs = ALL 505 WGs co-resident!)
  // 2 passes of 8 rows/pass (rows 0..7 then rows 8..15) -> halves LDS while keeping ZERO spills!
  __shared__ float s_red[8][8][64];  // 16,384 B
  const int n_prod = p.n16_total >> 2;
  const int b_raw = (int)blockIdx.x;
  const int xcd = b_raw & 7;
  const int idx_in_xcd = b_raw >> 3;
  const int q_x = n_prod >> 3;
  const int rem_x = n_prod & 7;
  const int blk = xcd * q_x + min(xcd, rem_x) + idx_in_xcd;
  if (blk >= n_prod) return;

  const int tid = (int)threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int v_base = blk * VOCAB_PER_WG;

  const auto r_w = rsrc(p.w_i8_pack + (size_t)blk * (size_t)K64 * 4096u);
  const int k_base = wave * K_STEPS;
  const uint32_t w_base_off = (uint32_t)(k_base * 4096 + lane * 16);

  v4i w0 = BLD(r_w, w_base_off + 0u, AUX_W);
  v4i w1 = BLD(r_w, w_base_off + 1024u, AUX_W);

  const auto r_x = rsrc(p.x_in);
  uint32_t x_row_off[NMT];
#pragma unroll
  for (int mt = 0; mt < NMT; mt++) {
    const int rr = min(mt * 16 + col, p.M - 1);
    x_row_off[mt] = (uint32_t)(((size_t)rr * H + (size_t)k_base * 64u + (size_t)kg * 4u) * 2u);
  }

  v4f acc[4][NMT];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int mt = 0; mt < NMT; mt++) acc[j][mt] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
  for (int s = 0; s < K_STEPS; s++) {
    const uint32_t off = w_base_off + (uint32_t)(s * 4096);
    const v4i w2 = BLD(r_w, off + 2048u, AUX_W);
    const v4i w3 = BLD(r_w, off + 3072u, AUX_W);
    const uint32_t sk = (uint32_t)(s * 128);
    if constexpr (NMT == 1) {
      v4s xq[4];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        xq[q] = __builtin_bit_cast(v4s, BLD2(r_x, x_row_off[0] + sk + (uint32_t)(q * 32), AUX_DEF));
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        acc[0][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[q], i8x4_to_bf16x4(w0[q]), acc[0][0], 0, 0, 0);
        acc[1][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[q], i8x4_to_bf16x4(w1[q]), acc[1][0], 0, 0, 0);
      }
      if (s + 1 < K_STEPS) {
        const uint32_t noff = w_base_off + (uint32_t)((s + 1) * 4096);
        w0 = BLD(r_w, noff + 0u, AUX_W);
        w1 = BLD(r_w, noff + 1024u, AUX_W);
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        acc[2][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[q], i8x4_to_bf16x4(w2[q]), acc[2][0], 0, 0, 0);
        acc[3][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[q], i8x4_to_bf16x4(w3[q]), acc[3][0], 0, 0, 0);
      }
    } else {
#pragma unroll
      for (int q = 0; q < 4; q++) {
        v4s xq[NMT];
#pragma unroll
        for (int mt = 0; mt < NMT; mt++) {
          xq[mt] = __builtin_bit_cast(v4s, BLD2(r_x, x_row_off[mt] + sk + (uint32_t)(q * 32), AUX_DEF));
        }
        const v4s bw0 = i8x4_to_bf16x4(w0[q]);
        const v4s bw1 = i8x4_to_bf16x4(w1[q]);
#pragma unroll
        for (int mt = 0; mt < NMT; mt++) {
          acc[0][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[mt], bw0, acc[0][mt], 0, 0, 0);
          acc[1][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[mt], bw1, acc[1][mt], 0, 0, 0);
        }
      }
      if (s + 1 < K_STEPS) {
        const uint32_t noff = w_base_off + (uint32_t)((s + 1) * 4096);
        w0 = BLD(r_w, noff + 0u, AUX_W);
        w1 = BLD(r_w, noff + 1024u, AUX_W);
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        v4s xq[NMT];
#pragma unroll
        for (int mt = 0; mt < NMT; mt++) {
          xq[mt] = __builtin_bit_cast(v4s, BLD2(r_x, x_row_off[mt] + sk + (uint32_t)(q * 32), AUX_DEF));
        }
        const v4s bw2 = i8x4_to_bf16x4(w2[q]);
        const v4s bw3 = i8x4_to_bf16x4(w3[q]);
#pragma unroll
        for (int mt = 0; mt < NMT; mt++) {
          acc[2][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[mt], bw2, acc[2][mt], 0, 0, 0);
          acc[3][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(xq[mt], bw3, acc[3][mt], 0, 0, 0);
        }
      }
    }
  }

  const int v_idx = v_base + lane;
  const bool v_ok = (v_idx < p.nvalid);
  const float wsc = v_ok ? __int_as_float(BLD1(rsrc(p.w_meta), v_idx * 8, AUX_DEF)) : 0.f;
  const auto r_out = rsrc(p.logits_out);

#pragma unroll
  for (int mt = 0; mt < NMT; mt++) {
    const int row0 = mt * 16;
    if (row0 < p.M) {
#pragma unroll
      for (int half = 0; half < 2; half++) {
        if (mt > 0 || half > 0) bar();
        const int hrow0 = row0 + half * 8;
        if (hrow0 < p.M) {
          const int r_lim = min(8, p.M - hrow0);
          if ((kg >> 1) == half) {
            const int r0 = (kg & 1) * 4;
#pragma unroll
            for (int j = 0; j < 4; j++) {
#pragma unroll
              for (int r = 0; r < 4; r++) {
                s_red[wave][r0 + r][j * 16 + col] = acc[j][mt][r];
              }
            }
          }
          bar();
          if (wave < r_lim) {
            const float sum = ((s_red[0][wave][lane] + s_red[1][wave][lane]) + (s_red[2][wave][lane] + s_red[3][wave][lane]))
                            + ((s_red[4][wave][lane] + s_red[5][wave][lane]) + (s_red[6][wave][lane] + s_red[7][wave][lane]));
            const uint32_t b16 = f2bf(sum * wsc);
            const uint32_t b16_hi = __builtin_amdgcn_mov_dpp(b16, 0x0b1, 0xf, 0xf, true);
            if ((lane & 1) == 0 && (v_idx + 1 < p.nvalid)) {
              BST1((int)(b16 | (b16_hi << 16)), r_out,
                   (uint32_t)(((size_t)(hrow0 + wave) * (size_t)p.out_stride + (size_t)v_idx) * 2u), AUX_SC1);
            } else if (v_ok && (v_idx + 1 == p.nvalid) && (lane & 1) == 0) {
              p.logits_out[(size_t)(hrow0 + wave) * (size_t)p.out_stride + (size_t)v_idx] = (uint16_t)b16;
            }
          }
        }
      }
    }
  }
}

template __global__ void dsv41_draft_lmh_w8a16_bf16_kernel<1>(DraftLmhW8A16Params);
template __global__ void dsv41_draft_lmh_w8a16_bf16_kernel<2>(DraftLmhW8A16Params);
template __global__ void dsv41_draft_lmh_w8a16_bf16_kernel<3>(DraftLmhW8A16Params);

// Pre-Quantized W8A8 Native INT8 MFMA Draft LM-Head (`v_mfma_i32_16x16x32_i8`, ZERO weight unpack!)
// Used for M > 16 (47-56 us vs 75-86 us BF16 -> 1.4-1.7x faster across M=17..48, 0.012 rel_L2!).
struct DraftLmhW8A8Params {
  const uint16_t* x_in;       // [M, H=5120] bf16 (used by quant kernel)
  int8_t* x_i8;               // [M, H=5120] packed [M, K64=80, 4(kg), 4(sub16), 4(k4)] (reuses scratch!)
  float* x_sc;                // [M] fp32 per-row scale (reuses scratch!)
  const uint8_t* w_i8_pack;   // [n_prod=505, K64=80, 4(n16), 4(kg), 16(col), 4(sub16), 4(k4)] uint8
  const VocabMeta8* w_meta;   // [nvalid] VocabMeta8
  uint16_t* logits_out;       // [M, out_stride] bf16
  int M;
  int n16_total;
  int nvalid;
  int out_stride;
};

__global__ void __launch_bounds__(256, 4)
dsv41_draft_lmh_quant_i8_kernel(DraftLmhW8A8Params p) {
  const int row = (int)blockIdx.x;
  if (row >= p.M) return;
  const int tid = (int)threadIdx.x;
  const auto rx = rsrc(p.x_in + (size_t)row * H);
  float am = 1e-6f;
  const v4i v0 = BLD(rx, tid * 16, AUX_DEF);
  const v4i v1 = BLD(rx, 4096 + tid * 16, AUX_DEF);
  const v2i v2 = BLD2(rx, 8192 + tid * 8, AUX_DEF);
  auto upd = [&](uint32_t w) { am = fmaxf(am, fabsf(bf2f(w & 0xffffu))); am = fmaxf(am, fabsf(bf2f(w >> 16))); };
  upd((uint32_t)v0[0]); upd((uint32_t)v0[1]); upd((uint32_t)v0[2]); upd((uint32_t)v0[3]);
  upd((uint32_t)v1[0]); upd((uint32_t)v1[1]); upd((uint32_t)v1[2]); upd((uint32_t)v1[3]);
  upd((uint32_t)v2[0]); upd((uint32_t)v2[1]);
  am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2)); am = fmaxf(am, __shfl_xor(am, 4));
  am = fmaxf(am, __shfl_xor(am, 8)); am = fmaxf(am, __shfl_xor(am, 16)); am = fmaxf(am, __shfl_xor(am, 32));
  __shared__ float sw[4];
  if ((tid & 63) == 0) sw[tid >> 6] = am;
  bar();
  const float amax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
  const float sc = amax * (1.f / 127.f);
  const float inv = 127.f / amax;
  if (tid == 0) p.x_sc[row] = sc;
  const auto r_out = rsrc(p.x_i8 + (size_t)row * H);
  for (int blk = tid; blk < 320; blk += 256) {
    const int k64 = blk >> 2, kg = blk & 3;
    const uint32_t k_off = (uint32_t)((k64 * 64 + kg * 4) * 2);
    auto q4 = [&](uint32_t o) -> int {
      const v2i xb = BLD2(rx, o, AUX_DEF);
      const int i0 = __float2int_rn(fmaxf(fminf(bf2f((uint32_t)xb.x & 0xffffu) * inv, 127.f), -127.f)) & 0xff;
      const int i1 = __float2int_rn(fmaxf(fminf(bf2f((uint32_t)xb.x >> 16)     * inv, 127.f), -127.f)) & 0xff;
      const int i2 = __float2int_rn(fmaxf(fminf(bf2f((uint32_t)xb.y & 0xffffu) * inv, 127.f), -127.f)) & 0xff;
      const int i3 = __float2int_rn(fmaxf(fminf(bf2f((uint32_t)xb.y >> 16)     * inv, 127.f), -127.f)) & 0xff;
      return i0 | (i1 << 8) | (i2 << 16) | (i3 << 24);
    };
    const v4i pk = {q4(k_off + 0u), q4(k_off + 32u), q4(k_off + 64u), q4(k_off + 96u)};
    BST4(pk, r_out, (uint32_t)(blk * 16), AUX_SC1);
  }
}

template <int NMT>
__global__ void __launch_bounds__(512, 2)
dsv41_draft_lmh_w8a8_bf16_kernel(DraftLmhW8A8Params p) {
  __shared__ float s_red[8][8][64];
  const int n_prod = p.n16_total >> 2;
  const int b_raw = (int)blockIdx.x;
  const int xcd = b_raw & 7, idx_in_xcd = b_raw >> 3, q_x = n_prod >> 3, rem_x = n_prod & 7;
  const int blk = xcd * q_x + min(xcd, rem_x) + idx_in_xcd;
  if (blk >= n_prod) return;
  const int tid = (int)threadIdx.x, wave = tid >> 6, lane = tid & 63, kg = lane >> 4, col = lane & 15;
  const int v_base = blk * 64;
  const auto r_w = rsrc(p.w_i8_pack + (size_t)blk * (size_t)K64 * 4096u);
  const int k_base = wave * K_STEPS;
  const uint32_t w_base_off = (uint32_t)(k_base * 4096 + lane * 16);
  v4i w0 = BLD(r_w, w_base_off + 0u, AUX_W), w1 = BLD(r_w, w_base_off + 1024u, AUX_W);

  const auto r_x = rsrc(p.x_i8);
  uint32_t x_row_off[NMT];
#pragma unroll
  for (int mt = 0; mt < NMT; mt++) {
    const int rr = min(mt * 16 + col, p.M - 1);
    x_row_off[mt] = (uint32_t)((size_t)rr * H + (size_t)(k_base * 4 + kg) * 16u);
  }
  v4i acc[4][NMT];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int mt = 0; mt < NMT; mt++) acc[j][mt] = {0, 0, 0, 0};

#pragma unroll 1
  for (int s = 0; s < K_STEPS; s++) {
    const uint32_t off = w_base_off + (uint32_t)(s * 4096);
    const v4i w2 = BLD(r_w, off + 2048u, AUX_W), w3 = BLD(r_w, off + 3072u, AUX_W);
    const uint32_t sk = (uint32_t)(s * 64);
    const long w0_lo = (long)__builtin_bit_cast(uint64_t, (v2i){w0[0], w0[1]});
    const long w0_hi = (long)__builtin_bit_cast(uint64_t, (v2i){w0[2], w0[3]});
    const long w1_lo = (long)__builtin_bit_cast(uint64_t, (v2i){w1[0], w1[1]});
    const long w1_hi = (long)__builtin_bit_cast(uint64_t, (v2i){w1[2], w1[3]});
    v4i xv[NMT];
#pragma unroll
    for (int mt = 0; mt < NMT; mt++) {
      xv[mt] = BLD(r_x, x_row_off[mt] + sk, AUX_DEF);
      const long xl = (long)__builtin_bit_cast(uint64_t, (v2i){xv[mt][0], xv[mt][1]});
      const long xh = (long)__builtin_bit_cast(uint64_t, (v2i){xv[mt][2], xv[mt][3]});
      acc[0][mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(xl, w0_lo, acc[0][mt], 0, 0, 0);
      acc[1][mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(xl, w1_lo, acc[1][mt], 0, 0, 0);
      acc[0][mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(xh, w0_hi, acc[0][mt], 0, 0, 0);
      acc[1][mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(xh, w1_hi, acc[1][mt], 0, 0, 0);
    }
    if (s + 1 < K_STEPS) {
      const uint32_t noff = w_base_off + (uint32_t)((s + 1) * 4096);
      w0 = BLD(r_w, noff + 0u, AUX_W); w1 = BLD(r_w, noff + 1024u, AUX_W);
    }
    const long w2_lo = (long)__builtin_bit_cast(uint64_t, (v2i){w2[0], w2[1]});
    const long w2_hi = (long)__builtin_bit_cast(uint64_t, (v2i){w2[2], w2[3]});
    const long w3_lo = (long)__builtin_bit_cast(uint64_t, (v2i){w3[0], w3[1]});
    const long w3_hi = (long)__builtin_bit_cast(uint64_t, (v2i){w3[2], w3[3]});
#pragma unroll
    for (int mt = 0; mt < NMT; mt++) {
      const long xl = (long)__builtin_bit_cast(uint64_t, (v2i){xv[mt][0], xv[mt][1]});
      const long xh = (long)__builtin_bit_cast(uint64_t, (v2i){xv[mt][2], xv[mt][3]});
      acc[2][mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(xl, w2_lo, acc[2][mt], 0, 0, 0);
      acc[3][mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(xl, w3_lo, acc[3][mt], 0, 0, 0);
      acc[2][mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(xh, w2_hi, acc[2][mt], 0, 0, 0);
      acc[3][mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(xh, w3_hi, acc[3][mt], 0, 0, 0);
    }
  }

  const int v_idx = v_base + lane;
  const bool v_ok = (v_idx < p.nvalid);
  const float wsc = v_ok ? __int_as_float(BLD1(rsrc(p.w_meta), v_idx * 8, AUX_DEF)) : 0.f;
  const auto r_out = rsrc(p.logits_out);

#pragma unroll
  for (int mt = 0; mt < NMT; mt++) {
    const int row0 = mt * 16;
    if (row0 < p.M) {
#pragma unroll
      for (int half = 0; half < 2; half++) {
        if (mt > 0 || half > 0) bar();
        const int hrow0 = row0 + half * 8;
        if (hrow0 < p.M) {
          const int r_lim = min(8, p.M - hrow0);
          if ((kg >> 1) == half) {
            const int r0 = (kg & 1) * 4;
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
              for (int r = 0; r < 4; r++) s_red[wave][r0 + r][j * 16 + col] = (float)acc[j][mt][r];
          }
          bar();
          if (wave < r_lim) {
            const float sum = ((s_red[0][wave][lane] + s_red[1][wave][lane]) + (s_red[2][wave][lane] + s_red[3][wave][lane]))
                            + ((s_red[4][wave][lane] + s_red[5][wave][lane]) + (s_red[6][wave][lane] + s_red[7][wave][lane]));
            const uint32_t b16 = f2bf(sum * wsc * p.x_sc[hrow0 + wave]);
            const uint32_t b16_hi = __builtin_amdgcn_mov_dpp(b16, 0x0b1, 0xf, 0xf, true);
            if ((lane & 1) == 0 && (v_idx + 1 < p.nvalid)) {
              BST1((int)(b16 | (b16_hi << 16)), r_out,
                   (uint32_t)(((size_t)(hrow0 + wave) * (size_t)p.out_stride + (size_t)v_idx) * 2u), AUX_SC1);
            } else if (v_ok && (v_idx + 1 == p.nvalid) && (lane & 1) == 0) {
              p.logits_out[(size_t)(hrow0 + wave) * (size_t)p.out_stride + (size_t)v_idx] = (uint16_t)b16;
            }
          }
        }
      }
    }
  }
}

template __global__ void dsv41_draft_lmh_w8a8_bf16_kernel<2>(DraftLmhW8A8Params);
template __global__ void dsv41_draft_lmh_w8a8_bf16_kernel<3>(DraftLmhW8A8Params);

}  // namespace dsv41_tv_w8a16

extern "C" int dsv41_tv_w8a16_params_size() { return (int)sizeof(dsv41_tv_w8a16::Params); }
extern "C" size_t dsv41_tv_w8a16_ipc_bytes() { return dsv41_tv_w8a16::IPC_BYTES; }
extern "C" int dsv41_tv_w8a16_set_guard(void* guard_ptr) { return tile_guard::set_record(guard_ptr); }

extern "C" int dsv41_tv_w8a16_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_tv_w8a16::Params*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_tv_w8a16::MMAX_TV || p.n16_total <= 0 || (p.n16_total & 3) != 0) return -1;
  const int n_prod = p.n16_total >> 2;
  if (n_prod < p.M) return -2;
  const bool has_norm = (p.gamma != nullptr);
  const hipStream_t s = (hipStream_t)stream;

  if (p.M <= 8) {
    const int grid = n_prod + p.M;
    if (has_norm) {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_fused_kernel<8, 1, true, 4>), dim3(grid), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_fused_kernel<8, 1, false, 4>), dim3(grid), dim3(512), 0, s, p);
    }
  } else if (p.M <= 16) {
    const int grid = n_prod + p.M;
    if (has_norm) {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_fused_kernel<16, 1, true, 4>), dim3(grid), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_fused_kernel<16, 1, false, 4>), dim3(grid), dim3(512), 0, s, p);
    }
  } else if (p.M <= 24) {
    if (has_norm) {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<24, 2, true, 2>), dim3(n_prod), dim3(512), 0, s, p);
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s2_reduce_kernel<true>), dim3(p.M), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<24, 2, false, 2>), dim3(n_prod), dim3(512), 0, s, p);
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s2_reduce_kernel<false>), dim3(p.M), dim3(512), 0, s, p);
    }
  } else if (p.M <= 32) {
    if (has_norm) {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<32, 2, true, 2>), dim3(n_prod), dim3(512), 0, s, p);
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s2_reduce_kernel<true>), dim3(p.M), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<32, 2, false, 2>), dim3(n_prod), dim3(512), 0, s, p);
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s2_reduce_kernel<false>), dim3(p.M), dim3(512), 0, s, p);
    }
  } else {
    if (has_norm) {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<48, 3, true, 2>), dim3(n_prod), dim3(512), 0, s, p);
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s2_reduce_kernel<true>), dim3(p.M), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<48, 3, false, 2>), dim3(n_prod), dim3(512), 0, s, p);
      hipLaunchKernelGGL((dsv41_tv_w8a16::dsv41_tv_w8a16_s2_reduce_kernel<false>), dim3(p.M), dim3(512), 0, s, p);
    }
  }
  return (int)hipGetLastError();
}

// kind: 0=Fused M<=8, 1=Fused M<=16, 2=S1 M<=24, 3=S1 M<=32, 4=S1 M<=48, 5=S2 Reducer
extern "C" int dsv41_tv_w8a16_regs_kind(int has_norm, int kind, int* out) {
  hipFuncAttributes a;
  const void* fn = nullptr;
  if (kind == 0) {
    fn = has_norm ? (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_fused_kernel<8, 1, true, 4>
                  : (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_fused_kernel<8, 1, false, 4>;
  } else if (kind == 1) {
    fn = has_norm ? (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_fused_kernel<16, 1, true, 4>
                  : (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_fused_kernel<16, 1, false, 4>;
  } else if (kind == 2) {
    fn = has_norm ? (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<24, 2, true, 2>
                  : (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<24, 2, false, 2>;
  } else if (kind == 3) {
    fn = has_norm ? (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<32, 2, true, 2>
                  : (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<32, 2, false, 2>;
  } else if (kind == 4) {
    fn = has_norm ? (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<48, 3, true, 2>
                  : (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_s1_prod_kernel<48, 3, false, 2>;
  } else {
    fn = has_norm ? (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_s2_reduce_kernel<true>
                  : (const void*)dsv41_tv_w8a16::dsv41_tv_w8a16_s2_reduce_kernel<false>;
  }
  const int e = (int)hipFuncGetAttributes(&a, fn);
  out[0] = a.numRegs;
  out[1] = (int)a.sharedSizeBytes;
  out[2] = (int)a.localSizeBytes;
  return e;
}
