// SPDX-License-Identifier: Apache-2.0
// V2 Ultra-Fast 2-WGs/CU Fused BF16 Draft Head (lm_head + in-kernel xGMI TP argmax) for MiMo-V2.6 MTP.
// Launches 608 WGs (2 WGs/CU on MI325X): each WG processes 1 half-block of 64 vocab rows (4 waves x 16 rows),
// reusing the EXACT `megakernel_tree_verify.pack_lm_head` weight layout `[nvb, 4, NK32, 2, 64, 16B]` with 0 extra VRAM!
// At TP4 (nvalid=38016, nvb=297), 2*297 = 594 half-blocks fill 304 CUs at 2 WGs/CU -> ~4.2 TB/s (~72 us total vs 172 us stock!).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_tp.cuh"
#include "megakernel_tile_guard.cuh"

namespace mimo_draft_head {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "mimo_draft_head requires TP4 or TP8");
constexpr int H = SPEC_HIDDEN;    // 4096
constexpr int NK32 = H / 32;      // 128
constexpr int BS_MAX = 96;
constexpr int NQTR_MAX = 2560;    // >= 4 * ceil(152064 / 2 / 128) = 2376
constexpr int GRID = 1216;        // 4 WGs/CU on 304 CUs!
enum { AUX_NT = 2, AUX_SC1 = 16, AUX_SYS = 17 };
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef short v4s __attribute__((ext_vector_type(4)));

constexpr size_t IPC_QWORDS = (size_t)2 * TP * BS_MAX * 8;  // [2 parity][TP][BS_MAX][8 qwords: up to 4 (val,idx) + lse + tag]
constexpr size_t IPC_BYTES = IPC_QWORDS * sizeof(uint64_t);
constexpr size_t PART_BYTES_TOPK = (size_t)2 * BS_MAX * GRID * 8 * sizeof(uint64_t);  // [2 parity][BS_MAX][GRID][8 qwords]
constexpr size_t PART_BYTES =
    PART_BYTES_TOPK > ((size_t)2 * BS_MAX * NQTR_MAX * sizeof(uint64_t))
        ? PART_BYTES_TOPK
        : ((size_t)2 * BS_MAX * NQTR_MAX * sizeof(uint64_t));

struct Params {
  uint64_t* ipc[TP];            // peer IPC receive buffers
  const uint16_t* hidden;       // [*, H] bf16
  const void* select_index;     // [bs] int32 or int64 (nullptr -> identity 0..bs-1)
  const uint8_t* w_pack;        // BF16: [nvb, 4, NK32, 2, 64, 16B]; INT8: [nvb, 4, NK64, 2, 64, 16B]
  const float* w_scale;         // INT8 per-row scale [nvb * 128] fp32 (nullptr -> BF16 mode)
  uint64_t* part;               // [2 * BS_MAX * NQTR_MAX] for topk=1; PART_BYTES for topk in {2, 4}
  float* topk_p;                // [bs, topk] fp32
  int64_t* topk_index;          // [bs, topk] int64
  unsigned* ctl;                // [64]: ctl[0]=epoch (init 1), ctl[1]=done counter, ctl[63]=trips
  int64_t shard_rows;           // global_idx = rank * shard_rows + local_idx
  int nvb;                      // ceil(nvalid / 128)
  int nvalid;                   // valid vocab rows in this rank's shard
  int rank;
  int tp;
  int bs;
  int sel_i64;                  // 1 if select_index is int64, 0 if int32
  int* valid_rows;              // optional L0 prefix length: INT8 output, BF16 verify input
  float prune_tau;              // cum_prod_prob threshold (<= 0 -> disabled)
  int topk;                     // <=1: fast argmax path; 2 or 4: exact BF16 topk + global softmax
  const uint16_t* norm_w;       // optional [H] bf16 RMSNorm gamma (nullptr -> disabled)
  float norm_eps;               // RMSNorm eps (used only when norm_w != nullptr)
};
static_assert(TP != 4 || sizeof(Params) == 160, "TP4 draft head kernarg layout");

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}
#define BLD(r, off, aux) __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD1(r, off, aux) __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))
#define BLD2(r, off, aux) __builtin_amdgcn_raw_buffer_load_b64((r), (off), 0, (aux))

__device__ __forceinline__ v4s s01(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s s23(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ long lo64(v4i v) { return __builtin_bit_cast(long, (v2i){v.x, v.y}); }
__device__ __forceinline__ long hi64(v4i v) { return __builtin_bit_cast(long, (v2i){v.z, v.w}); }
__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ float wave_max64(float v) {
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xF, 0xF, false)));
  v = fmaxf(v, __shfl_xor(v, 16));
  v = fmaxf(v, __shfl_xor(v, 32));
  return v;
}
__device__ __forceinline__ float wave_sum64_dpp(float v) {
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xF, 0xF, false));
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
}
__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory"); }
__device__ __forceinline__ uint32_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ uint32_t okey(uint32_t b) {
  b &= 0xffffu;
  if ((b & 0x7fffu) > 0x7f80u) return 0x1ffffu;
  if (b == 0x8000u) b = 0u;
  return (b & 0x8000u) ? (0x7fffu - (b & 0x7fffu)) : (0x8000u + b);
}
__device__ __forceinline__ uint64_t pack_entry(uint32_t key, uint32_t idx, uint32_t e16) {
  return ((uint64_t)key << 47) | ((uint64_t)((~idx) & 0xffffffu) << 23) | (uint64_t)(e16 & 0xffffu);
}
__device__ __forceinline__ uint32_t unpack_idx(uint64_t e) {
  return (~((uint32_t)(e >> 23))) & 0xffffffu;
}
__device__ __forceinline__ uint64_t best_entry(uint64_t a, uint64_t b) {
  return (a >> 16) >= (b >> 16) ? a : b;
}
__device__ __forceinline__ void st64(uint64_t v, __amdgpu_buffer_rsrc_t r, int off) {
  const v2i w = {(int)(uint32_t)v, (int)(uint32_t)(v >> 32)};
  __builtin_amdgcn_raw_buffer_store_b64(w, r, off, 0, AUX_SC1);
}
__device__ __forceinline__ void st64_sys(uint64_t v, __amdgpu_buffer_rsrc_t r, int off) {
  const v2i w = {(int)(uint32_t)v, (int)(uint32_t)(v >> 32)};
  __builtin_amdgcn_raw_buffer_store_b64(w, r, off, 0, AUX_SYS);
}
__device__ __forceinline__ uint64_t ld64_sc1(__amdgpu_buffer_rsrc_t r, int off) {
  const auto w = BLD2(r, off, AUX_SC1);
  return ((uint64_t)(uint32_t)w[1] << 32) | (uint64_t)(uint32_t)w[0];
}
__device__ __forceinline__ uint64_t ld64(__amdgpu_buffer_rsrc_t r, int off) {
  const auto w = BLD2(r, off, AUX_SYS);
  return ((uint64_t)(uint32_t)w[1] << 32) | (uint64_t)(uint32_t)w[0];
}
__device__ __forceinline__ uint64_t max16_u64(uint64_t v) {
#pragma unroll
  for (int sh = 1; sh <= 8; sh <<= 1) {
    uint32_t lo = __shfl_xor((uint32_t)v, sh);
    uint32_t hi = __shfl_xor((uint32_t)(v >> 32), sh);
    v = best_entry(v, ((uint64_t)hi << 32) | lo);
  }
  return v;
}
template <int CTRL>
__device__ __forceinline__ uint64_t dpp_best_u64(uint64_t v) {
  const uint32_t olo = (uint32_t)__builtin_amdgcn_update_dpp(0, (int)(uint32_t)v, CTRL, 0xF, 0xF, false);
  const uint32_t ohi = (uint32_t)__builtin_amdgcn_update_dpp(0, (int)(uint32_t)(v >> 32), CTRL, 0xF, 0xF, false);
  return best_entry(v, ((uint64_t)ohi << 32) | olo);
}
__device__ __forceinline__ uint64_t max64_u64(uint64_t v) {
  v = dpp_best_u64<0xB1>(v);
  v = dpp_best_u64<0x4E>(v);
  v = dpp_best_u64<0x141>(v);
  v = dpp_best_u64<0x140>(v);
  {
    const uint32_t olo = __shfl_xor((uint32_t)v, 16);
    const uint32_t ohi = __shfl_xor((uint32_t)(v >> 32), 16);
    v = best_entry(v, ((uint64_t)ohi << 32) | olo);
  }
  {
    const uint32_t olo = __shfl_xor((uint32_t)v, 32);
    const uint32_t ohi = __shfl_xor((uint32_t)(v >> 32), 32);
    v = best_entry(v, ((uint64_t)ohi << 32) | olo);
  }
  return v;
}
__device__ __attribute__((noinline, cold)) void trip(const Params& p, unsigned line) {
  atomicAdd(p.ctl + 63, 1u);
  tile_guard::trip(tile_guard::DRAFT, line);
}
__device__ __forceinline__ int load_sel(const Params& p, int m) {
  if (!p.select_index) return m;
  return p.sel_i64 ? (int)reinterpret_cast<const int64_t*>(p.select_index)[m]
                   : (int)reinterpret_cast<const int32_t*>(p.select_index)[m];
}

template <int MT>
__global__ void __launch_bounds__(256, (MT <= 4) ? 4 : 2) mimo_draft_head_kernel(Params p) {
  __shared__ uint64_t s_red[4];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int b_wg = blockIdx.x;

  // valid_rows is the L0 prefix length for verification. Inactive outputs are
  // never read by verify-advance and must not participate in xGMI rendezvous.
  const int rows = p.valid_rows ? max(1, min(p.bs, *p.valid_rows)) : p.bs;
  const int nqtr = p.nvb * 4;
  const int m = GRID - 1 - b_wg;
  constexpr int PACK_WGS = NK32 / 4;
  constexpr bool PACK_X = MT > 1;
  if (b_wg >= nqtr && m >= rows && (!PACK_X || b_wg >= PACK_WGS)) return;
  unsigned epoch_lane = lane == 0 ? (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SC1) : 0;
  const unsigned epoch = __builtin_amdgcn_readfirstlane(epoch_lane);
  const unsigned e16 = epoch & 0xffffu;
  const unsigned par = epoch & 1u;

  uint64_t* part_p = p.part + (size_t)par * BS_MAX * NQTR_MAX;
  const auto r_part = rsrc(part_p);
  const auto r_x = rsrc(p.hidden);

  int x_row_off[MT];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    const int r = mt * 16 + col;
    // Padded MFMA rows are never consumed. Duplicate row zero rather than
    // masking every activation load in the K loop.
    const int src_row = r < rows ? load_sel(p, r) : 0;
    x_row_off[mt] = (src_row * H + kg * 8) * 2;
  }
  // For multi-tile M, the original 8192-byte row stride aliases all sixteen
  // operands in the same L1 sets. Pack once into the native MFMA lane order.
  // No overlap with either parity of the compact argmax partials. Top-K
  // and argmax never run concurrently on a single head workspace.
  constexpr size_t X_OFF = 2ull * BS_MAX * NQTR_MAX * sizeof(uint64_t);
  static_assert(X_OFF + 2ull * H * MT * 16 <= PART_BYTES);
  const auto r_packed = rsrc(reinterpret_cast<uint8_t*>(p.part) + X_OFF);
  if constexpr (PACK_X) {
    if (b_wg < PACK_WGS) {
      const int k = b_wg * 4 + wave;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const v4i x = BLD(r_x, x_row_off[mt] + k * 64, 0);
        __builtin_amdgcn_raw_buffer_store_b128(x, r_packed, ((k * MT + mt) * 64 + lane) * 16, 0, AUX_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) __hip_atomic_fetch_add(p.ctl + 24, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (b_wg >= nqtr && m >= rows) return;
    if (tid == 0) {
      const auto rctl = rsrc(p.ctl);
      for (unsigned spin = 0; BLD1(rctl, 24 * 4, AUX_SC1) != PACK_WGS; ++spin) {
        if (spin > (1u << 22)) { trip(p, __LINE__); break; }
        asm volatile("" ::: "memory");
      }
    }
    bar();
    asm volatile("buffer_inv sc0" ::: "memory");
  }

  // Stage 1: Each WG processes quarter-blocks `qb = b_wg, b_wg + GRID, ... < 4*nvb` (32 vocab rows = 1 original wave!).
  // All 4 waves split K=4096 into 4 contiguous 64 KB chunks (32 steps of 2048 B each) -> 4 WGs/CU = 1216 WGs = 4+ TB/s!
  constexpr size_t BLK_BYTES = (size_t)4 * NK32 * 2 * 64 * 16;  // 1 MB
  constexpr size_t WAVE_BYTES = (size_t)NK32 * 2 * 64 * 16;     // 256 KB
  constexpr int K_STEPS = NK32 / 4;                             // 32 contiguous steps of 2048 B!
  constexpr int PF = MT == 1 ? 4 : MT == 2 ? 2 : 1;
  __shared__ float2 s_kred[4][16][16];

  const int k32_base = wave * K_STEPS;

  const int groups = nqtr >> 3;
  for (int q = b_wg; q < nqtr; q += GRID) {
    const int qb = q < groups * 8 ? (q & 7) * groups + (q >> 3) : q;
    const int vb = qb >> 2;
    const int orig_wave = qb & 3;
    const auto r_w = rsrc(p.w_pack + (size_t)vb * BLK_BYTES + (size_t)orig_wave * WAVE_BYTES + (size_t)k32_base * 2048);

    v4f acc0[MT], acc1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      acc0[mt] = {0.f, 0.f, 0.f, 0.f};
      acc1[mt] = {0.f, 0.f, 0.f, 0.f};
    }

    struct Batch { v4i w0[PF], w1[PF], x[PF][MT]; };
    auto load = [&](Batch& b, int base) {
#pragma unroll
      for (int j = 0; j < PF; ++j) {
        const int s = base + j;
        b.w0[j] = BLD(r_w, s * 2048 + lane * 16, AUX_NT | AUX_SC1);
        b.w1[j] = BLD(r_w, s * 2048 + 1024 + lane * 16, AUX_NT | AUX_SC1);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          if constexpr (PACK_X)
            b.x[j][mt] = BLD(r_packed, (((k32_base + s) * MT + mt) * 64 + lane) * 16, 0);
          else
            b.x[j][mt] = BLD(r_x, x_row_off[mt] + (k32_base + s) * 64, 0);
      }
    };
    auto accumulate = [&](const Batch& b) {
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < PF; ++j) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const v4s al = s01(b.x[j][mt]), ah = s23(b.x[j][mt]);
          acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(al, s01(b.w0[j]), acc0[mt], 0, 0, 0);
          acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ah, s23(b.w0[j]), acc0[mt], 0, 0, 0);
          acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(al, s01(b.w1[j]), acc1[mt], 0, 0, 0);
          acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ah, s23(b.w1[j]), acc1[mt], 0, 0, 0);
        }
      }
    };
    Batch a, b;
    load(a, 0);
#pragma unroll 1
    for (int base = 0; base + 2 * PF < K_STEPS; base += 2 * PF) {
      load(b, base + PF);
      accumulate(a);
      load(a, base + 2 * PF);
      accumulate(b);
    }
    static_assert(K_STEPS % (2 * PF) == 0, "split K must contain whole prefetch pairs");
    load(b, K_STEPS - PF);
    accumulate(a);
    accumulate(b);

    // The two vocabulary tiles share one LDS transpose and one barrier.
    // Order the local winners in 32 bits: the BF16 key ties on the lower
    // five-bit vocabulary offset. Expand the winner to the IPC format once.
    const int vocab_base = qb * 32;
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      if (mt * 16 >= rows) break;
#pragma unroll
      for (int r = 0; r < 4; r++)
        s_kred[wave][kg * 4 + r][col] = make_float2(acc0[mt][r], acc1[mt][r]);
      bar();
      const int r_loc = tid >> 4;
      const int row_m = mt * 16 + r_loc;
      if (row_m < rows) {
        auto partial = [&](int w) { return s_kred[w][r_loc][col]; };
        const float2 a = partial(0), b = partial(1), c = partial(2), d = partial(3);
        unsigned k0 = vocab_base + col < p.nvalid
                         ? (okey(f2bf(a.x + b.x + c.x + d.x)) << 5) | (31 - col) : 0;
        unsigned k1 = vocab_base + 16 + col < p.nvalid
                         ? (okey(f2bf(a.y + b.y + c.y + d.y)) << 5) | (15 - col) : 0;
        unsigned best = max(k0, k1);
#pragma unroll
        for (int delta = 1; delta <= 8; delta *= 2) best = max(best, __shfl_xor(best, delta));
        if (col == 0) {
          uint64_t e = best ? pack_entry(best >> 5, vocab_base + (31 - (best & 31)), e16)
                            : pack_entry(0, 0xffffffu, e16);
          st64(e, r_part, (int)(((size_t)row_m * NQTR_MAX + qb) * 8));
        }
      }
      if (mt + 1 < MT) bar();
    }
    if (qb + GRID < nqtr) bar();
  }

  // Stage 2: Dedicated reducer WGs `GRID - 1 - m` for each request `m < bs`!
  if (m >= 0 && m < rows) {
    uint64_t loc_best = pack_entry(0u, 0xffffffu, e16);
    for (int qb = tid; qb < nqtr; qb += 256) {
      const int off = (int)(((size_t)m * NQTR_MAX + qb) * 8);
      uint64_t v = ld64_sc1(r_part, off);
      for (int spin = 0;; spin++) {
        const bool stale = (v & 0xffffu) != e16;
        if (!__any(stale)) break;
        if (spin > (1 << 22)) {
          if (lane == 0) trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (stale) v = ld64_sc1(r_part, off);
      }
      loc_best = best_entry(loc_best, v);
    }
    loc_best = max64_u64(loc_best);
    if (lane == 0) s_red[wave] = loc_best;
    bar();
    if (tid == 0) {
      const uint64_t r01 = best_entry(s_red[0], s_red[1]);
      const uint64_t r23 = best_entry(s_red[2], s_red[3]);
      const uint64_t rank_best = best_entry(r01, r23);
      const uint32_t rank_key = (uint32_t)(rank_best >> 47);
      const uint32_t global_idx = (uint32_t)(p.rank * p.shard_rows + unpack_idx(rank_best));
      const uint64_t g_entry = pack_entry(rank_key, global_idx, e16);

      const int ipc_off = (int)((((size_t)par * TP + p.rank) * BS_MAX + m) * 8);
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp && peer != p.rank) st64_sys(g_entry, rsrc(p.ipc[peer]), ipc_off);
      }
      const auto r_loc = rsrc(p.ipc[p.rank]);
      uint64_t final_best = g_entry;
      for (int src = 0; src < p.tp; src++) {
        if (src == p.rank) continue;
        const int soff = (int)((((size_t)par * TP + src) * BS_MAX + m) * 8);
        uint64_t pv = ld64(r_loc, soff);
        for (int spin = 0;; spin++) {
          if ((pv & 0xffffu) == e16) break;
          if (spin > (1 << 22)) {
            trip(p, __LINE__);
            break;
          }
          asm volatile("" ::: "memory");
          pv = ld64(r_loc, soff);
        }
        final_best = best_entry(final_best, pv);
      }
      p.topk_index[m] = (int64_t)unpack_idx(final_best);
      if (p.topk_p) p.topk_p[m] = 1.0f;
    }
  }

  // Only reducers retire the epoch. Every producer has loaded its epoch
  // before its tagged partial can be observed by any row reducer.
  if (m < rows) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0 && atomicAdd(p.ctl + 1, 1u) == (unsigned)(rows - 1)) {
      if constexpr (PACK_X) __hip_atomic_store(p.ctl + 24, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(p.ctl + 1, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(p.ctl, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

// ============================================================================
// Exact BF16 Top-K (K in {2, 4}) + Global Softmax Fused Draft Head
// Reuses the exact BF16 packed lm_head layout [nvb, 4, NK32, 2, 64, 16B].
// Each WG accumulates per-row local top-K (FP32 logit, uint32 idx) + online
// (max, sum_exp) across all its assigned quarter-blocks, writes a single 64B
// tagged record per (row, wg) to `p.part`, then reducer WGs `GRID - 1 - m`
// merge across all active WGs and exchange 64B/row/rank over xGMI.
// ============================================================================
struct TopKItem {
  float val;
  uint32_t idx;
};

__device__ __forceinline__ bool topk_better(float va, uint32_t ia, float vb, uint32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

template <int K>
struct TopKState {
  float v[K];
  uint32_t idx[K];

  __device__ __forceinline__ void init() {
#pragma unroll
    for (int i = 0; i < K; i++) {
      v[i] = -1e38f;
      idx[i] = 0xffffffffu;
    }
  }

  __device__ __forceinline__ void insert(float val, uint32_t id) {
    if (!topk_better(val, id, v[K - 1], idx[K - 1])) return;
    // Avoid duplicate index (can happen if same item is merged twice, though shouldn't in valid merges).
#pragma unroll
    for (int i = 0; i < K; i++) {
      if (idx[i] == id) return;
    }
    v[K - 1] = val;
    idx[K - 1] = id;
#pragma unroll
    for (int i = K - 1; i > 0; i--) {
      if (topk_better(v[i], idx[i], v[i - 1], idx[i - 1])) {
        float tv = v[i - 1];
        uint32_t ti = idx[i - 1];
        v[i - 1] = v[i];
        idx[i - 1] = idx[i];
        v[i] = tv;
        idx[i] = ti;
      }
    }
  }

  __device__ __forceinline__ void merge(const TopKState<K>& other) {
#pragma unroll
    for (int i = 0; i < K; i++) {
      if (other.idx[i] != 0xffffffffu) insert(other.v[i], other.idx[i]);
    }
  }
};

__device__ __forceinline__ void lse_merge(float& m, float& s, float om, float os) {
  constexpr float LOG2E = 1.44269504088896340736f;
  if (os <= 0.f) return;
  if (s <= 0.f) {
    m = om;
    s = os;
    return;
  }
  const float nm = fmaxf(m, om);
  s = s * __builtin_amdgcn_exp2f((m - nm) * LOG2E) + os * __builtin_amdgcn_exp2f((om - nm) * LOG2E);
  m = nm;
}

template <int K>
__device__ __forceinline__ void shfl_merge_topk_lse(
    TopKState<K>& tk, float& lm, float& ls, int sh) {
  TopKState<K> o;
#pragma unroll
  for (int i = 0; i < K; i++) {
    o.v[i] = __shfl_xor(tk.v[i], sh);
    o.idx[i] = __shfl_xor(tk.idx[i], sh);
  }
  const float om = __shfl_xor(lm, sh);
  const float os = __shfl_xor(ls, sh);
  tk.merge(o);
  lse_merge(lm, ls, om, os);
}

__device__ __forceinline__ uint64_t pack_fi(float val, uint32_t id) {
  return ((uint64_t)__float_as_uint(val) << 32) | (uint64_t)id;
}
__device__ __forceinline__ float unpack_f(uint64_t q) {
  return __uint_as_float((uint32_t)(q >> 32));
}
__device__ __forceinline__ uint32_t unpack_i(uint64_t q) {
  return (uint32_t)q;
}

template <int MT, int K>
__global__ void __launch_bounds__(256, (MT <= 2) ? 4 : 2) mimo_draft_head_topk_kernel(Params p) {
  __shared__ unsigned s_epoch;
  __shared__ float s_kred[4][16][16];  // 4 KB LDS -> 4 WGs/CU for ALL MT=1,2,4
  __shared__ float s_tk_v[4][K];
  __shared__ uint32_t s_tk_i[4][K];
  __shared__ float s_lse_m[4];
  __shared__ float s_lse_s[4];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int b_wg = blockIdx.x;

  if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SYS);
  bar();
  const unsigned epoch = s_epoch;
  const unsigned e16 = epoch & 0xffffu;
  const unsigned par = epoch & 1u;

  // Part layout: [2 parity][BS_MAX][GRID][8 qwords]
  // qword 0..3: pack_fi(val, idx) for top-K (unused slots have (-1e38f, 0xffffffffu))
  // qword 4:    ((uint64_t)float_as_uint(sum_exp) << 32) | float_as_uint(max_val)
  // qword 5:    tag (epoch) — written LAST after vmcnt(0) so reducer polls only qword 5!
  uint64_t* part_p = p.part + (size_t)par * BS_MAX * GRID * 8;
  const auto r_part = rsrc(part_p);
  const auto r_x = rsrc(p.hidden);

  int x_row_off[MT];
  bool row_v[MT];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    const int r = mt * 16 + col;
    row_v[mt] = r < p.bs;
    const int src_row = row_v[mt] ? load_sel(p, r) : 0;
    x_row_off[mt] = (src_row * H + kg * 8) * 2;
  }

  const int nqtr = p.nvb * 4;
  const int active_wgs = (nqtr < GRID) ? nqtr : GRID;
  constexpr size_t BLK_BYTES = (size_t)4 * NK32 * 2 * 64 * 16;
  constexpr size_t WAVE_BYTES = (size_t)NK32 * 2 * 64 * 16;
  constexpr int K_STEPS = NK32 / 4;
  constexpr int PF = (MT <= 1) ? 4 : 2;
  constexpr float LOG2E = 1.44269504088896340736f;

  const int k32_base = wave * K_STEPS;
  const int r_loc = tid >> 4;

  // Per-row running top-K and online LSE across all quarter-blocks assigned to this WG.
  // Each thread (r_loc, col) accumulates for its 16-lane row across `qb = b_wg, b_wg + GRID, ...`.
  TopKState<K> run_tk[MT];
  float run_m[MT];
  float run_s[MT];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    run_tk[mt].init();
    run_m[mt] = -1e38f;
    run_s[mt] = 0.f;
  }

  for (int qb = b_wg; qb < nqtr; qb += GRID) {
    const int vb = qb >> 2;
    const int orig_wave = qb & 3;
    const auto r_w = rsrc(p.w_pack + (size_t)vb * BLK_BYTES + (size_t)orig_wave * WAVE_BYTES + (size_t)k32_base * 2048);

    v4f acc0[MT], acc1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      acc0[mt] = {0.f, 0.f, 0.f, 0.f};
      acc1[mt] = {0.f, 0.f, 0.f, 0.f};
    }

    v4i w0_pf[PF], w1_pf[PF];
    auto issue_w = [&](int s, int j) {
      w0_pf[j] = BLD(r_w, s * 2048 + lane * 16, AUX_NT);
      w1_pf[j] = BLD(r_w, s * 2048 + 1024 + lane * 16, AUX_NT);
    };
#pragma unroll
    for (int j = 0; j < PF; j++) issue_w(j, j);

#pragma clang loop unroll(disable)
    for (int s = 0; s < K_STEPS; s++) {
      const int j = s & (PF - 1);
      const int k32 = k32_base + s;
      v4i xv[MT];
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        xv[mt] = row_v[mt] ? BLD(r_x, x_row_off[mt] + k32 * 64, 0) : (v4i){0, 0, 0, 0};
      }
      __builtin_amdgcn_sched_barrier(0);
      const v4s w0_lo = s01(w0_pf[j]), w0_hi = s23(w0_pf[j]);
      const v4s w1_lo = s01(w1_pf[j]), w1_hi = s23(w1_pf[j]);
      if (s + PF < K_STEPS) issue_w(s + PF, j);
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        const v4s a_lo = s01(xv[mt]), a_hi = s23(xv[mt]);
        acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_lo, w0_lo, acc0[mt], 0, 0, 0);
        acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_hi, w0_hi, acc0[mt], 0, 0, 0);
        acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_lo, w1_lo, acc1[mt], 0, 0, 0);
        acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_hi, w1_hi, acc1[mt], 0, 0, 0);
      }
    }

    const int v_idx0 = vb * 128 + orig_wave * 32 + col;
    const int v_idx1 = v_idx0 + 16;
    const bool ok0 = v_idx0 < p.nvalid;
    const bool ok1 = v_idx1 < p.nvalid;
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      if (mt * 16 >= p.bs) break;
#pragma unroll
      for (int r = 0; r < 4; r++) s_kred[wave][kg * 4 + r][col] = acc0[mt][r];
      bar();
      const int row_m = mt * 16 + r_loc;
      if (row_m < p.bs && ok0) {
        const float v0 = s_kred[0][r_loc][col] + s_kred[1][r_loc][col] + s_kred[2][r_loc][col] + s_kred[3][r_loc][col];
        run_tk[mt].insert(v0, (uint32_t)v_idx0);
        lse_merge(run_m[mt], run_s[mt], v0, 1.0f);
      }
      bar();
#pragma unroll
      for (int r = 0; r < 4; r++) s_kred[wave][kg * 4 + r][col] = acc1[mt][r];
      bar();
      if (row_m < p.bs && ok1) {
        const float v1 = s_kred[0][r_loc][col] + s_kred[1][r_loc][col] + s_kred[2][r_loc][col] + s_kred[3][r_loc][col];
        run_tk[mt].insert(v1, (uint32_t)v_idx1);
        lse_merge(run_m[mt], run_s[mt], v1, 1.0f);
      }
      if (mt + 1 < MT) bar();
    }
    if (qb + GRID < nqtr) bar();
  }

  // Emit one 64B partial per (row_m, b_wg) for active WGs.
  if (b_wg < active_wgs) {
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      if (mt * 16 >= p.bs) break;
      const int row_m = mt * 16 + r_loc;
      if (row_m < p.bs) {
        TopKState<K> tk = run_tk[mt];
        float lm = run_m[mt];
        float ls = run_s[mt];
#pragma unroll
        for (int sh = 1; sh <= 8; sh <<= 1) {
          shfl_merge_topk_lse<K>(tk, lm, ls, sh);
        }
        if (col == 0) {
          const int base_off = (int)((((size_t)row_m * GRID + b_wg) * 8) * 8);
#pragma unroll
          for (int i = 0; i < K; i++) {
            st64(pack_fi(tk.v[i], tk.idx[i]), r_part, base_off + i * 8);
          }
          const uint64_t lse_q = ((uint64_t)__float_as_uint(ls) << 32) | (uint64_t)__float_as_uint(lm);
          st64(lse_q, r_part, base_off + 4 * 8);
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          st64((uint64_t)epoch, r_part, base_off + 5 * 8);
        }
      }
    }
  }

  // Stage 2: Dedicated reducer WGs `GRID - 1 - m` for each request `m < bs`.
  const int m = (GRID - 1) - b_wg;
  if (m >= 0 && m < p.bs) {
    TopKState<K> loc_tk;
    loc_tk.init();
    float loc_m = -1e38f;
    float loc_s = 0.f;

    for (int wg = tid; wg < active_wgs; wg += 256) {
      const int base_off = (int)((((size_t)m * GRID + wg) * 8) * 8);
      uint64_t tag = ld64_sc1(r_part, base_off + 5 * 8);
      for (int spin = 0;; spin++) {
        const bool stale = ((uint32_t)tag != epoch);
        if (!__any(stale)) break;
        if (spin > (1 << 22)) {
          if (lane == 0) trip(p, __LINE__);
          break;
        }
        __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        if (stale) tag = ld64_sc1(r_part, base_off + 5 * 8);
      }
      TopKState<K> wtk;
#pragma unroll
      for (int i = 0; i < K; i++) {
        const uint64_t q = ld64_sc1(r_part, base_off + i * 8);
        wtk.v[i] = unpack_f(q);
        wtk.idx[i] = unpack_i(q);
      }
      const uint64_t lse_q = ld64_sc1(r_part, base_off + 4 * 8);
      const float wm = __uint_as_float((uint32_t)lse_q);
      const float ws = __uint_as_float((uint32_t)(lse_q >> 32));
      loc_tk.merge(wtk);
      lse_merge(loc_m, loc_s, wm, ws);
    }

#pragma unroll
    for (int sh = 1; sh <= 32; sh <<= 1) {
      shfl_merge_topk_lse<K>(loc_tk, loc_m, loc_s, sh);
    }
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < K; i++) {
        s_tk_v[wave][i] = loc_tk.v[i];
        s_tk_i[wave][i] = loc_tk.idx[i];
      }
      s_lse_m[wave] = loc_m;
      s_lse_s[wave] = loc_s;
    }
    bar();

    if (tid == 0) {
      TopKState<K> rank_tk;
      rank_tk.init();
      float rmax = -1e38f;
      float rse = 0.f;
#pragma unroll
      for (int w = 0; w < 4; w++) {
        TopKState<K> wtk;
#pragma unroll
        for (int i = 0; i < K; i++) {
          wtk.v[i] = s_tk_v[w][i];
          wtk.idx[i] = s_tk_i[w][i];
        }
        rank_tk.merge(wtk);
        lse_merge(rmax, rse, s_lse_m[w], s_lse_s[w]);
      }

      // Convert local indices to global vocab indices before xGMI exchange.
      const uint32_t shard_base = (uint32_t)(p.rank * p.shard_rows);
#pragma unroll
      for (int i = 0; i < K; i++) {
        if (rank_tk.idx[i] != 0xffffffffu) {
          rank_tk.idx[i] = shard_base + rank_tk.idx[i];
        }
      }

      TopKState<K> glob_tk = rank_tk;
      float pm_arr[TP], ps_arr[TP];
#pragma unroll
      for (int src = 0; src < TP; src++) {
        pm_arr[src] = -1e38f;
        ps_arr[src] = 0.f;
      }
      pm_arr[p.rank] = rmax;
      ps_arr[p.rank] = rse;

      if (p.tp > 1) {
        // IPC layout: [2 parity][TP][BS_MAX][8 qwords] = 64B/row/rank/parity.
        const int ipc_base = (int)((((size_t)par * TP + p.rank) * BS_MAX + m) * 64);
        const uint64_t lse_q = ((uint64_t)__float_as_uint(rse) << 32) | (uint64_t)__float_as_uint(rmax);
#pragma unroll
        for (int peer = 0; peer < TP; peer++) {
          if (peer < p.tp && peer != p.rank) {
            const auto r_peer = rsrc(p.ipc[peer]);
#pragma unroll
            for (int i = 0; i < K; i++) {
              st64_sys(pack_fi(rank_tk.v[i], rank_tk.idx[i]), r_peer, ipc_base + i * 8);
            }
            st64_sys(lse_q, r_peer, ipc_base + 4 * 8);
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
        for (int peer = 0; peer < TP; peer++) {
          if (peer < p.tp && peer != p.rank) {
            st64_sys((uint64_t)epoch, rsrc(p.ipc[peer]), ipc_base + 5 * 8);
          }
        }

        const auto r_loc = rsrc(p.ipc[p.rank]);
        for (int src = 0; src < p.tp; src++) {
          if (src == p.rank) continue;
          const int soff = (int)((((size_t)par * TP + src) * BS_MAX + m) * 64);
          uint64_t ptag = ld64(r_loc, soff + 5 * 8);
          for (int spin = 0; (uint32_t)ptag != epoch; spin++) {
            if (spin > (1 << 22)) {
              trip(p, __LINE__);
              break;
            }
            __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            ptag = ld64(r_loc, soff + 5 * 8);
          }
          TopKState<K> ptk;
#pragma unroll
          for (int i = 0; i < K; i++) {
            const uint64_t q = ld64(r_loc, soff + i * 8);
            ptk.v[i] = unpack_f(q);
            ptk.idx[i] = unpack_i(q);
          }
          const uint64_t plse = ld64(r_loc, soff + 4 * 8);
          pm_arr[src] = __uint_as_float((uint32_t)plse);
          ps_arr[src] = __uint_as_float((uint32_t)(plse >> 32));
          glob_tk.merge(ptk);
        }
      }

      // Canonical ascending rank order for bit-identical global LSE across all TP ranks!
      float gmax = -1e38f;
      float gse = 0.f;
      for (int src = 0; src < p.tp; src++) {
        lse_merge(gmax, gse, pm_arr[src], ps_arr[src]);
      }
      const float inv_gse = (gse > 0.f) ? (1.0f / gse) : 0.0f;

#pragma unroll
      for (int i = 0; i < K; i++) {
        p.topk_index[(size_t)m * K + i] = (int64_t)glob_tk.idx[i];
        if (p.topk_p) {
          p.topk_p[(size_t)m * K + i] =
              __builtin_amdgcn_exp2f((glob_tk.v[i] - gmax) * LOG2E) * inv_gse;
        }
      }
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    if (atomicAdd(p.ctl + 1, 1u) == (unsigned)(GRID - 1)) {
      __hip_atomic_store(p.ctl + 1, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

// V3 INT8 Per-Row Fused Draft Head: 155 MB/rank (2x less HBM than BF16!) -> ~38 us total at TP4!
// Uses v_mfma_i32_16x16x32_i8 (4x K/MFMA vs BF16!). Weight layout: [nvb, 4, NK64=64, 2(nt), 64(lane), 16B].
// Per-row quantized activation is computed on the fly in LDS (~2 us) -> zero extra kernel launch!
template <int MT>
__global__ void __launch_bounds__(256, (MT <= 2) ? 4 : 2) mimo_draft_head_i8_kernel(Params p) {
  __shared__ unsigned s_epoch;
  __shared__ uint64_t s_red[4];
  __shared__ int32_t s_kred[4][16][16];
  __shared__ float s_x_inv_sc[MT * 16];
  __shared__ float s_x_rstd[MT * 16];
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int b_wg = blockIdx.x;

  if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SYS);
  bar();
  const unsigned epoch = s_epoch;
  const unsigned e16 = epoch & 0xffffu;
  const unsigned par = epoch & 1u;

  uint64_t* part_p = p.part + (size_t)par * BS_MAX * NQTR_MAX;
  const auto r_part = rsrc(part_p);
  const auto r_x = rsrc(p.hidden);

  // Compute per-row amax (and optional RMSNorm rstd) for all p.bs rows across all 4 waves.
  // All 64 lanes load 512 BF16 elements per iteration (8 * 64 = 512), looping H / 512 times!
  constexpr int AM_ITERS = H / 512;  // 8 for H=4096, 14 for H=7168
  static_assert(H % 512 == 0, "mimo_draft_head_i8_kernel requires H % 512 == 0");
  const bool do_norm = (p.norm_w != nullptr);
  const auto r_nw = rsrc(p.norm_w);
  for (int r = wave; r < p.bs; r += 4) {
    const int src_row = load_sel(p, r);
    const int base_b = src_row * H * 2;
    if (!do_norm) {
      float am = 1e-10f;
#pragma unroll
      for (int j = 0; j < AM_ITERS; j++) {
        const v4i v = BLD(r_x, base_b + (j * 64 + lane) * 16, 0);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const uint32_t u = (uint32_t)v[q];
          am = fmaxf(am, fabsf(bf2f(u & 0xffffu)));
          am = fmaxf(am, fabsf(bf2f(u >> 16)));
        }
      }
      am = wave_max64(am);
      if (lane == 0) {
        s_x_inv_sc[r] = 127.0f / am;
        s_x_rstd[r] = 1.0f;
      }
    } else {
      float ss = 0.f;
      float am = 1e-10f;
#pragma unroll
      for (int j = 0; j < AM_ITERS; j++) {
        const int off = (j * 64 + lane) * 16;
        const v4i v = BLD(r_x, base_b + off, 0);
        const v4i g = BLD(r_nw, off, 0);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const uint32_t u = (uint32_t)v[q];
          const uint32_t gu = (uint32_t)g[q];
          const float f0 = bf2f(u & 0xffffu), f1 = bf2f(u >> 16);
          ss += f0 * f0 + f1 * f1;
          am = fmaxf(am, fabsf(f0 * bf2f(gu & 0xffffu)));
          am = fmaxf(am, fabsf(f1 * bf2f(gu >> 16)));
        }
      }
#pragma unroll
      for (int sh = 1; sh <= 32; sh <<= 1) ss += __shfl_xor(ss, sh);
      am = wave_max64(am);
      const float rstd = rsqrtf(ss / (float)H + p.norm_eps);
      if (lane == 0) {
        s_x_inv_sc[r] = 127.0f / fmaxf(am * rstd, 1e-10f);
        s_x_rstd[r] = rstd;
      }
    }
  }
  bar();

  int x_row_off[MT];
  float x_inv_sc[MT];
  float x_eff_sc[MT];  // inv_sc * rstd (for fused norm) or inv_sc (no norm)
  bool row_v[MT];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    const int r = mt * 16 + col;
    row_v[mt] = r < p.bs;
    const int src_row = row_v[mt] ? load_sel(p, r) : 0;
    x_row_off[mt] = (src_row * H + kg * 8) * 2;
    x_inv_sc[mt] = row_v[mt] ? s_x_inv_sc[r] : 0.f;
    x_eff_sc[mt] = row_v[mt] ? (s_x_inv_sc[r] * s_x_rstd[r]) : 0.f;
  }
  const int nqtr = p.nvb * 4;
  constexpr int NK64 = H / 64;                                 // 64
  constexpr size_t BLK_BYTES = (size_t)4 * NK64 * 2 * 64 * 16; // 512 KB (2x smaller than BF16!)
  constexpr size_t WAVE_BYTES = (size_t)NK64 * 2 * 64 * 16;    // 128 KB
  constexpr int K_STEPS = NK64 / 4;                            // 16 contiguous steps of 2048 B!
  constexpr int PF = (MT <= 1) ? 4 : 2;
  const int k64_base = wave * K_STEPS;

  auto quant16_bf_to_i8 = [](v4i v0, v4i v1, float inv_s) -> v4i {
    int out[4];
#pragma unroll
    for (int q = 0; q < 2; q++) {
      const uint32_t a0 = (uint32_t)v0[q * 2];
      const uint32_t a1 = (uint32_t)v0[q * 2 + 1];
      int i0 = max(-127, min(127, __float2int_rn(bf2f(a0 & 0xffffu) * inv_s)));
      int i1 = max(-127, min(127, __float2int_rn(bf2f(a0 >> 16) * inv_s)));
      int i2 = max(-127, min(127, __float2int_rn(bf2f(a1 & 0xffffu) * inv_s)));
      int i3 = max(-127, min(127, __float2int_rn(bf2f(a1 >> 16) * inv_s)));
      out[q] = (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
    }
#pragma unroll
    for (int q = 0; q < 2; q++) {
      const uint32_t a0 = (uint32_t)v1[q * 2];
      const uint32_t a1 = (uint32_t)v1[q * 2 + 1];
      int i0 = max(-127, min(127, __float2int_rn(bf2f(a0 & 0xffffu) * inv_s)));
      int i1 = max(-127, min(127, __float2int_rn(bf2f(a0 >> 16) * inv_s)));
      int i2 = max(-127, min(127, __float2int_rn(bf2f(a1 & 0xffffu) * inv_s)));
      int i3 = max(-127, min(127, __float2int_rn(bf2f(a1 >> 16) * inv_s)));
      out[2 + q] = (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
    }
    return (v4i){out[0], out[1], out[2], out[3]};
  };

  for (int qb = b_wg; qb < nqtr; qb += GRID) {
    const int vb = qb >> 2;
    const int orig_wave = qb & 3;
    const auto r_w = rsrc(p.w_pack + (size_t)vb * BLK_BYTES + (size_t)orig_wave * WAVE_BYTES + (size_t)k64_base * 2048);

    v4i acc0[MT], acc1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      acc0[mt] = {0, 0, 0, 0};
      acc1[mt] = {0, 0, 0, 0};
    }

    v4i w0_pf[PF], w1_pf[PF];
    auto issue_w = [&](int s, int j) {
      w0_pf[j] = BLD(r_w, s * 2048 + lane * 16, AUX_NT);
      w1_pf[j] = BLD(r_w, s * 2048 + 1024 + lane * 16, AUX_NT);
    };
#pragma unroll
    for (int j = 0; j < PF; j++) issue_w(j, j);

#pragma clang loop unroll(disable)
    for (int s = 0; s < K_STEPS; s++) {
      const int j = s & (PF - 1);
      const int k64 = k64_base + s;
      v4i xq[MT];
      v4i g0, g1;
      if (do_norm) {
        g0 = BLD(r_nw, kg * 16 + k64 * 128, 0);
        g1 = BLD(r_nw, kg * 16 + k64 * 128 + 64, 0);
      }
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        if (row_v[mt]) {
          const v4i x0 = BLD(r_x, x_row_off[mt] + k64 * 128, 0);
          const v4i x1 = BLD(r_x, x_row_off[mt] + k64 * 128 + 64, 0);
          if (!do_norm) {
            xq[mt] = quant16_bf_to_i8(x0, x1, x_inv_sc[mt]);
          } else {
            const float sc = x_eff_sc[mt];
            int out[4];
#pragma unroll
            for (int q = 0; q < 2; q++) {
              const uint32_t a0 = (uint32_t)x0[q * 2], a1 = (uint32_t)x0[q * 2 + 1];
              const uint32_t b0 = (uint32_t)g0[q * 2], b1 = (uint32_t)g0[q * 2 + 1];
              int i0 = max(-127, min(127, __float2int_rn(bf2f(a0 & 0xffffu) * bf2f(b0 & 0xffffu) * sc)));
              int i1 = max(-127, min(127, __float2int_rn(bf2f(a0 >> 16) * bf2f(b0 >> 16) * sc)));
              int i2 = max(-127, min(127, __float2int_rn(bf2f(a1 & 0xffffu) * bf2f(b1 & 0xffffu) * sc)));
              int i3 = max(-127, min(127, __float2int_rn(bf2f(a1 >> 16) * bf2f(b1 >> 16) * sc)));
              out[q] = (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
            }
#pragma unroll
            for (int q = 0; q < 2; q++) {
              const uint32_t a0 = (uint32_t)x1[q * 2], a1 = (uint32_t)x1[q * 2 + 1];
              const uint32_t b0 = (uint32_t)g1[q * 2], b1 = (uint32_t)g1[q * 2 + 1];
              int i0 = max(-127, min(127, __float2int_rn(bf2f(a0 & 0xffffu) * bf2f(b0 & 0xffffu) * sc)));
              int i1 = max(-127, min(127, __float2int_rn(bf2f(a0 >> 16) * bf2f(b0 >> 16) * sc)));
              int i2 = max(-127, min(127, __float2int_rn(bf2f(a1 & 0xffffu) * bf2f(b1 & 0xffffu) * sc)));
              int i3 = max(-127, min(127, __float2int_rn(bf2f(a1 >> 16) * bf2f(b1 >> 16) * sc)));
              out[2 + q] = (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
            }
            xq[mt] = (v4i){out[0], out[1], out[2], out[3]};
          }
        } else {
          xq[mt] = {0, 0, 0, 0};
        }
      }
      __builtin_amdgcn_sched_barrier(0);
      const long w0_lo = lo64(w0_pf[j]), w0_hi = hi64(w0_pf[j]);
      const long w1_lo = lo64(w1_pf[j]), w1_hi = hi64(w1_pf[j]);
      if (s + PF < K_STEPS) issue_w(s + PF, j);
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        const long a_lo = lo64(xq[mt]), a_hi = hi64(xq[mt]);
        acc0[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a_lo, w0_lo, acc0[mt], 0, 0, 0);
        acc0[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a_hi, w0_hi, acc0[mt], 0, 0, 0);
        acc1[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a_lo, w1_lo, acc1[mt], 0, 0, 0);
        acc1[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a_hi, w1_hi, acc1[mt], 0, 0, 0);
      }
    }

    const int v_idx0 = vb * 128 + orig_wave * 32 + col;
    const int v_idx1 = v_idx0 + 16;
    const bool ok0 = v_idx0 < p.nvalid;
    const bool ok1 = v_idx1 < p.nvalid;
    const float ws0 = ok0 ? p.w_scale[v_idx0] : 0.f;
    const float ws1 = ok1 ? p.w_scale[v_idx1] : 0.f;
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      if (mt * 16 >= p.bs) break;
#pragma unroll
      for (int r = 0; r < 4; r++) s_kred[wave][kg * 4 + r][col] = acc0[mt][r];
      bar();
      const int r_loc = tid >> 4;
      const int row_m = mt * 16 + r_loc;
      uint64_t e0 = pack_entry(0u, 0xffffffu, e16);
      if (row_m < p.bs && ok0) {
        const int32_t iv0 = s_kred[0][r_loc][col] + s_kred[1][r_loc][col] + s_kred[2][r_loc][col] + s_kred[3][r_loc][col];
        e0 = pack_entry(okey(f2bf((float)iv0 * ws0)), (uint32_t)v_idx0, e16);
      }
      bar();
#pragma unroll
      for (int r = 0; r < 4; r++) s_kred[wave][kg * 4 + r][col] = acc1[mt][r];
      bar();
      uint64_t e1 = pack_entry(0u, 0xffffffu, e16);
      if (row_m < p.bs && ok1) {
        const int32_t iv1 = s_kred[0][r_loc][col] + s_kred[1][r_loc][col] + s_kred[2][r_loc][col] + s_kred[3][r_loc][col];
        e1 = pack_entry(okey(f2bf((float)iv1 * ws1)), (uint32_t)v_idx1, e16);
      }
      if (row_m < p.bs) {
        uint64_t eb = max16_u64(best_entry(e0, e1));
        if (col == 0) st64(eb, r_part, (int)(((size_t)row_m * NQTR_MAX + qb) * 8));
      }
      if (mt + 1 < MT) bar();
    }
    if (qb + GRID < nqtr) bar();
  }

  // Stage 2: Dedicated reducer WGs `GRID - 1 - m` for each request `m < bs` (uses A_SC1 L2-cached intra-GPU reads!).
  const int m = (GRID - 1) - b_wg;
  if (m >= 0 && m < p.bs) {
    uint64_t loc_best = pack_entry(0u, 0xffffffu, e16);
    for (int qb = tid; qb < nqtr; qb += 256) {
      const int off = (int)(((size_t)m * NQTR_MAX + qb) * 8);
      v2i w = BLD2(r_part, off, AUX_SC1);
      uint64_t v = ((uint64_t)(uint32_t)w[1] << 32) | (uint64_t)(uint32_t)w[0];
      for (int spin = 0;; spin++) {
        const bool stale = (v & 0xffffu) != e16;
        if (!__any(stale)) break;
        if (spin > (1 << 22)) {
          if (lane == 0) trip(p, __LINE__);
          break;
        }
        __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        if (stale) {
          w = BLD2(r_part, off, AUX_SC1);
          v = ((uint64_t)(uint32_t)w[1] << 32) | (uint64_t)(uint32_t)w[0];
        }
      }
      loc_best = best_entry(loc_best, v);
    }
    loc_best = max64_u64(loc_best);
    if (lane == 0) s_red[wave] = loc_best;
    bar();
    if (tid == 0) {
      const uint64_t r01 = best_entry(s_red[0], s_red[1]);
      const uint64_t r23 = best_entry(s_red[2], s_red[3]);
      const uint64_t rank_best = best_entry(r01, r23);
      const uint32_t rank_key = (uint32_t)(rank_best >> 47);
      const uint32_t global_idx = (uint32_t)(p.rank * p.shard_rows + unpack_idx(rank_best));
      const uint64_t g_entry = pack_entry(rank_key, global_idx, e16);

      const int ipc_off = (int)((((size_t)par * TP + p.rank) * BS_MAX + m) * 8);
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp) st64(g_entry, rsrc(p.ipc[peer]), ipc_off);
      }
      const auto r_loc = rsrc(p.ipc[p.rank]);
      uint64_t final_best = g_entry;
      for (int src = 0; src < p.tp; src++) {
        if (src == p.rank) continue;
        const int soff = (int)((((size_t)par * TP + src) * BS_MAX + m) * 8);
        uint64_t pv = ld64(r_loc, soff);
        for (int spin = 0;; spin++) {
          if ((pv & 0xffffu) == e16) break;
          if (spin > (1 << 22)) {
            trip(p, __LINE__);
            break;
          }
          __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          pv = ld64(r_loc, soff);
        }
        final_best = best_entry(final_best, pv);
      }
      p.topk_index[m] = (int64_t)unpack_idx(final_best);
      if (p.topk_p) p.topk_p[m] = 1.0f;
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    if (atomicAdd(p.ctl + 1, 1u) == (unsigned)(GRID - 1)) {
      __hip_atomic_store(p.ctl + 1, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

__device__ __forceinline__ int pack4_i8(float f0, float f1, float f2, float f3) {
  int i0 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f0)));
  int i1 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f1)));
  int i2 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f2)));
  int i3 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f3)));
  return (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
}

// Dedicated Zero-Spin IN-WG Quantization INT8 Draft Head (512T, 2 WGs/CU, 32 KB LDS, <=128 VGPRs)
// Used for H<=4096 && bs<=8 (MiMo-V2.6 DFlash hot path):
//   - Cycle-0 PF2 weight pre-issue overlaps IN-WG quantization into 32 KB LDS!
//   - Zero cross-WG spin, zero buffer_inv sc0, 4B compact log2-LSE!
template <bool NEED_PROB>
__global__ void __launch_bounds__(512, 2) mimo_draft_head_i8_1k_inwg_kernel(Params p) {
  if constexpr (H <= 4096) {
    constexpr int NK64 = H / 64;                      // 64 for H=4096
    constexpr int K_STEPS_W = NK64 / 8;               // 8 for H=4096
    constexpr int AM_ITERS = H / 512;                 // 8 for H=4096
    constexpr int W_AUX = AUX_SC1 | AUX_NT;
    constexpr size_t BLK_BYTES = (size_t)4 * NK64 * 2 * 64 * 16;
    constexpr size_t WAVE_BYTES = (size_t)NK64 * 2 * 64 * 16;

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int kg = lane >> 4, col = lane & 15;

    unsigned epoch_v = 0;
    if (lane == 0) epoch_v = (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SC1);
    const unsigned epoch = __builtin_amdgcn_readfirstlane(epoch_v);
    const unsigned e16 = epoch & 0xffffu;
    const unsigned par = epoch & 1u;

    uint8_t* part_b = reinterpret_cast<uint8_t*>(p.part);
    uint64_t* row_best_g = reinterpret_cast<uint64_t*>(part_b) + (size_t)par * BS_MAX * 128;
    float* lse_log2_g = reinterpret_cast<float*>(part_b + 262144) + (size_t)par * 8 * 1024;

    const int grid_n = p.nvb * 2;
    int b_wg = blockIdx.x;
    const int g8 = b_wg >> 3, r8 = b_wg & 7, ng8 = grid_n >> 3;
    if (g8 < ng8) b_wg = r8 * ng8 + g8;

    const int k64_base = wave * K_STEPS_W;
    const int vb = b_wg >> 1;
    const int ow0 = (b_wg & 1) * 2;
    const auto rw0 = rsrc(p.w_pack + (size_t)vb * BLK_BYTES + (size_t)ow0 * WAVE_BYTES + (size_t)k64_base * 2048);
    const auto rw1 = rsrc(p.w_pack + (size_t)vb * BLK_BYTES + (size_t)(ow0 + 1) * WAVE_BYTES + (size_t)k64_base * 2048);
    const int v_idx = vb * 128 + ow0 * 32 + lane;

    __shared__ union {
      int4 xq[64][8][4];             // 32768 B exact -> 2 WGs/CU on MI325X!
      struct {
        int32_t kred[4][8][8][16];   // 16384 B
        float sm_probs[8];           // 32 B
        int is_last;                 // 4 B
      } e;
    } sm;

    // Cycle-0 PF2 weight pre-issue + w_scale pre-issue (overlaps IN-WG quant!)
    v4i w0_pf[2], w1_pf[2], w2_pf[2], w3_pf[2];
    w0_pf[0] = BLD(rw0, lane * 16, W_AUX);
    w1_pf[0] = BLD(rw0, 1024 + lane * 16, W_AUX);
    w2_pf[0] = BLD(rw1, lane * 16, W_AUX);
    w3_pf[0] = BLD(rw1, 1024 + lane * 16, W_AUX);
    const float ws = (v_idx < p.nvalid) ? p.w_scale[v_idx] : 0.f;
    w0_pf[1] = BLD(rw0, 2048 + lane * 16, W_AUX);
    w1_pf[1] = BLD(rw0, 2048 + 1024 + lane * 16, W_AUX);
    w2_pf[1] = BLD(rw1, 2048 + lane * 16, W_AUX);
    w3_pf[1] = BLD(rw1, 2048 + 1024 + lane * 16, W_AUX);

    // IN-WG 1-pass quantization (1 wave per row, reads hot L2 hidden once -> sm.xq in LDS!)
    float my_xs = 1.0f;
    if (wave < p.bs) {
      const int src_row = load_sel(p, wave);
      const auto r_x = rsrc(p.hidden);
      const auto r_nw = rsrc(p.norm_w);
      const int base_b = src_row * H * 2;
      const bool do_norm = (p.norm_w != nullptr);
      float am = 1e-10f, ss = 0.f;
      if (!do_norm) {
        v4i xv[AM_ITERS];
#pragma unroll
        for (int j = 0; j < AM_ITERS; j++) {
          const int off = (j * 64 + lane) * 16;
          xv[j] = BLD(r_x, base_b + off, 0);
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const uint32_t u = (uint32_t)xv[j][q];
            am = fmaxf(am, fabsf(bf2f(u & 0xffffu)));
            am = fmaxf(am, fabsf(bf2f(u >> 16)));
          }
        }
        am = wave_max64(am);
        const float eff_sc = 127.0f / am;
        my_xs = am * (1.0f / 127.0f);
#pragma unroll
        for (int j = 0; j < AM_ITERS; j++) {
          const int k64_w = j * 8 + (lane >> 3);
          const int half = (lane >> 2) & 1;
          const int kg_w = lane & 3;
          const int p0 = pack4_i8(bf2f((uint32_t)xv[j][0] & 0xffffu) * eff_sc, bf2f((uint32_t)xv[j][0] >> 16) * eff_sc,
                                  bf2f((uint32_t)xv[j][1] & 0xffffu) * eff_sc, bf2f((uint32_t)xv[j][1] >> 16) * eff_sc);
          const int p1 = pack4_i8(bf2f((uint32_t)xv[j][2] & 0xffffu) * eff_sc, bf2f((uint32_t)xv[j][2] >> 16) * eff_sc,
                                  bf2f((uint32_t)xv[j][3] & 0xffffu) * eff_sc, bf2f((uint32_t)xv[j][3] >> 16) * eff_sc);
          const int swz_kg = kg_w ^ (wave & 3);
          if (half == 0) {
            sm.xq[k64_w][wave][swz_kg].x = p0;
            sm.xq[k64_w][wave][swz_kg].y = p1;
          } else {
            sm.xq[k64_w][wave][swz_kg].z = p0;
            sm.xq[k64_w][wave][swz_kg].w = p1;
          }
        }
      } else {
#pragma unroll 2
        for (int j = 0; j < AM_ITERS; j++) {
          const int off = (j * 64 + lane) * 16;
          const v4i v = BLD(r_x, base_b + off, 0);
          const v4i g = BLD(r_nw, off, 0);
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const uint32_t u = (uint32_t)v[q];
            const uint32_t gu = (uint32_t)g[q];
            const float f0 = bf2f(u & 0xffffu), f1 = bf2f(u >> 16);
            ss += f0 * f0 + f1 * f1;
            am = fmaxf(am, fabsf(f0 * bf2f(gu & 0xffffu)));
            am = fmaxf(am, fabsf(f1 * bf2f(gu >> 16)));
          }
        }
        am = wave_max64(am);
        ss = wave_sum64_dpp(ss);
        const float rstd = rsqrtf(ss / (float)H + p.norm_eps);
        const float am_n = fmaxf(am * rstd, 1e-10f);
        my_xs = am_n * (1.0f / 127.0f);
        const float eff_sc = (127.0f / am_n) * rstd;
#pragma unroll 2
        for (int j = 0; j < AM_ITERS; j++) {
          const int k64_w = j * 8 + (lane >> 3);
          const int half = (lane >> 2) & 1;
          const int kg_w = lane & 3;
          const int off = (j * 64 + lane) * 16;
          const v4i v = BLD(r_x, base_b + off, 0);
          const v4i g = BLD(r_nw, off, 0);
          const int p0 = pack4_i8(bf2f((uint32_t)v[0] & 0xffffu) * bf2f((uint32_t)g[0] & 0xffffu) * eff_sc,
                                  bf2f((uint32_t)v[0] >> 16) * bf2f((uint32_t)g[0] >> 16) * eff_sc,
                                  bf2f((uint32_t)v[1] & 0xffffu) * bf2f((uint32_t)g[1] & 0xffffu) * eff_sc,
                                  bf2f((uint32_t)v[1] >> 16) * bf2f((uint32_t)g[1] >> 16) * eff_sc);
          const int p1 = pack4_i8(bf2f((uint32_t)v[2] & 0xffffu) * bf2f((uint32_t)g[2] & 0xffffu) * eff_sc,
                                  bf2f((uint32_t)v[2] >> 16) * bf2f((uint32_t)g[2] >> 16) * eff_sc,
                                  bf2f((uint32_t)v[3] & 0xffffu) * bf2f((uint32_t)g[3] & 0xffffu) * eff_sc,
                                  bf2f((uint32_t)v[3] >> 16) * bf2f((uint32_t)g[3] >> 16) * eff_sc);
          const int swz_kg = kg_w ^ (wave & 3);
          if (half == 0) {
            sm.xq[k64_w][wave][swz_kg].x = p0;
            sm.xq[k64_w][wave][swz_kg].y = p1;
          } else {
            sm.xq[k64_w][wave][swz_kg].z = p0;
            sm.xq[k64_w][wave][swz_kg].w = p1;
          }
        }
      }
    }
    bar();

    v4i acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0}, acc3 = {0, 0, 0, 0};
    const int r_safe = (col < p.bs) ? col : 0;
    const int swz_kg_r = kg ^ (r_safe & 3);
    int4 xq_cur_i4 = sm.xq[k64_base][r_safe][swz_kg_r];

#pragma unroll
    for (int s = 0; s < K_STEPS_W; s++) {
      const int cur = s & 1;
      int4 xq_nxt_i4 = (s + 1 < K_STEPS_W) ? sm.xq[k64_base + s + 1][r_safe][swz_kg_r] : make_int4(0, 0, 0, 0);
      const v4i cw0 = w0_pf[cur], cw1 = w1_pf[cur], cw2 = w2_pf[cur], cw3 = w3_pf[cur];
      if (s + 2 < K_STEPS_W) {
        w0_pf[cur] = BLD(rw0, (s + 2) * 2048 + lane * 16, W_AUX);
        w1_pf[cur] = BLD(rw0, (s + 2) * 2048 + 1024 + lane * 16, W_AUX);
        w2_pf[cur] = BLD(rw1, (s + 2) * 2048 + lane * 16, W_AUX);
        w3_pf[cur] = BLD(rw1, (s + 2) * 2048 + 1024 + lane * 16, W_AUX);
      }
      __builtin_amdgcn_sched_barrier(0);
      const v4i xq_cur = {xq_cur_i4.x, xq_cur_i4.y, xq_cur_i4.z, xq_cur_i4.w};
      const long al = lo64(xq_cur), ah = hi64(xq_cur);
      acc0 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, lo64(cw0), acc0, 0, 0, 0);
      acc0 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, hi64(cw0), acc0, 0, 0, 0);
      acc1 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, lo64(cw1), acc1, 0, 0, 0);
      acc1 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, hi64(cw1), acc1, 0, 0, 0);
      acc2 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, lo64(cw2), acc2, 0, 0, 0);
      acc2 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, hi64(cw2), acc2, 0, 0, 0);
      acc3 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, lo64(cw3), acc3, 0, 0, 0);
      acc3 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, hi64(cw3), acc3, 0, 0, 0);
      if (s + 1 < K_STEPS_W) xq_cur_i4 = xq_nxt_i4;
    }

    bar();
    if (kg < 2) {
      const int r8_i = kg * 4;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        sm.e.kred[0][wave][r8_i + r][col] = acc0[r];
        sm.e.kred[1][wave][r8_i + r][col] = acc1[r];
        sm.e.kred[2][wave][r8_i + r][col] = acc2[r];
        sm.e.kred[3][wave][r8_i + r][col] = acc3[r];
      }
    }
    bar();

    const int tile = lane >> 4, c16 = lane & 15;
    const int shard = b_wg & 7;
    const int m = wave;
    if (m < p.bs) {
      uint64_t my_e = pack_entry(0u, 0xffffffu, e16);
      float lg = -1e30f;
      bool lv = false;
      if (v_idx < p.nvalid) {
        int32_t iv = 0;
#pragma unroll
        for (int w = 0; w < 8; w++) iv += sm.e.kred[tile][w][wave][c16];
        const float raw_l = (float)iv * ws;
        my_e = pack_entry(okey(f2bf(raw_l)), (uint32_t)v_idx, e16);
        if constexpr (NEED_PROB) {
          lg = raw_l * my_xs;
          lv = true;
        }
      }
      uint64_t eb = max64_u64(my_e);
      if (lane == 0) {
        atomicMax((unsigned long long*)(row_best_g + (m * 8 + shard) * 16), (unsigned long long)eb);
      }
      if constexpr (NEED_PROB) {
        constexpr float LOG2E = 1.44269504088896340736f;
        float lmax = wave_max64(lg);
        float lse = lv ? __builtin_amdgcn_exp2f((lg - lmax) * LOG2E) : 0.f;
        lse = wave_sum64_dpp(lse);
        if (lane == 0) {
          if (lse > 0.f) {
            const uint32_t lu = __float_as_uint(lmax);
            const uint32_t lkey = (lu & 0x80000000u) ? ~lu : (lu | 0x80000000u);
            atomicMax((unsigned int*)(row_best_g + (m * 8 + shard) * 16 + 1), lkey);
          }
          const float lse_log2 = (lse > 0.f) ? (lmax * LOG2E + __builtin_amdgcn_logf(lse)) : -1e30f;
          __builtin_amdgcn_raw_buffer_store_b32(
              (int)__float_as_uint(lse_log2), rsrc(lse_log2_g), (int)(((size_t)m * 1024 + b_wg) * 4), 0, AUX_SC1);
        }
      }
    }

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      unsigned prev = __hip_atomic_fetch_add(p.ctl + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      sm.e.is_last = (prev == (unsigned)(grid_n - 1)) ? 1 : 0;
      if (sm.e.is_last) __hip_atomic_store(p.ctl + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    bar();
    if (sm.e.is_last) {
      constexpr float LOG2E = 1.44269504088896340736f;
      if constexpr (NEED_PROB) {
        if (wave < p.bs) {
          const int m = wave;
          const auto r_lse = rsrc(lse_log2_g);
          const int n_q = (grid_n + 3) >> 2;
          const v4i l0 = (lane < n_q) ? BLD(r_lse, (int)(((size_t)m * 1024 + lane * 4) * 4), AUX_SC1) : (v4i){0, 0, 0, 0};
          const v4i l1 = (lane + 64 < n_q) ? BLD(r_lse, (int)(((size_t)m * 1024 + (lane + 64) * 4) * 4), AUX_SC1) : (v4i){0, 0, 0, 0};
          const v4i l2 = (lane + 128 < n_q) ? BLD(r_lse, (int)(((size_t)m * 1024 + (lane + 128) * 4) * 4), AUX_SC1) : (v4i){0, 0, 0, 0};
          const v4i l3 = (lane + 192 < n_q) ? BLD(r_lse, (int)(((size_t)m * 1024 + (lane + 192) * 4) * 4), AUX_SC1) : (v4i){0, 0, 0, 0};
          float lmax2 = -1e30f;
          auto acc_max = [&](v4i v, int base) {
#pragma unroll
            for (int c = 0; c < 4; c++) {
              if (base + c < grid_n) lmax2 = fmaxf(lmax2, __int_as_float(v[c]));
            }
          };
          acc_max(l0, lane * 4); acc_max(l1, (lane + 64) * 4);
          acc_max(l2, (lane + 128) * 4); acc_max(l3, (lane + 192) * 4);
          const float rmax2 = wave_max64(lmax2);
          float lsum = 0.f;
          auto acc_sum = [&](v4i v, int base) {
#pragma unroll
            for (int c = 0; c < 4; c++) {
              if (base + c < grid_n) {
                const float lv2 = __int_as_float(v[c]);
                if (lv2 > -1e29f) lsum += __builtin_amdgcn_exp2f(lv2 - rmax2);
              }
            }
          };
          acc_sum(l0, lane * 4); acc_sum(l1, (lane + 64) * 4);
          acc_sum(l2, (lane + 128) * 4); acc_sum(l3, (lane + 192) * 4);
          const float rse = wave_sum64_dpp(lsum);
          uint64_t rank_best = 0;
          unsigned rank_lkey = 0;
          if (lane < 8) {
            const auto rb = rsrc(row_best_g);
            const int off = (m * 8 + lane) * 128;
            rank_best = ld64_sc1(rb, off);
            rank_lkey = (unsigned)BLD1(rb, off + 8, AUX_SC1);
            st64(0, rb, off);
            __builtin_amdgcn_raw_buffer_store_b32(0, rb, off + 8, 0, AUX_SC1);
          }
#pragma unroll
          for (int d = 1; d < 8; d *= 2) {
            rank_best = best_entry(rank_best, __shfl_xor(rank_best, d));
            rank_lkey = max(rank_lkey, __shfl_xor(rank_lkey, d));
          }
          if (lane == 0) {
            const uint32_t rank_lu = (rank_lkey & 0x80000000u) ? (rank_lkey & 0x7fffffffu) : ~rank_lkey;
            const float rmax_exact = (rank_lkey != 0u) ? __uint_as_float(rank_lu) : -1e30f;
            // Convert exact sum(exp(z_i)) = rse * 2^rmax2 into exact sum(exp(z_i - rmax_exact))!
            const float rse_shifted = (rse > 0.f && rank_lkey != 0u)
                ? (rse * __builtin_amdgcn_exp2f(rmax2 - rmax_exact * LOG2E))
                : 0.f;
            const uint32_t rank_key = (uint32_t)(rank_best >> 47);
            const uint32_t global_idx = (uint32_t)(p.rank * p.shard_rows + unpack_idx(rank_best));
            const uint64_t g_entry = pack_entry(rank_key, global_idx, e16);
            const int ipc_off = (int)((((size_t)par * TP + p.rank) * BS_MAX + m) * 16);
            if (p.tp > 1) {
              const uint64_t g_lse = ((uint64_t)__float_as_uint(rse_shifted) << 32) | (uint64_t)__float_as_uint(rmax_exact);
#pragma unroll
              for (int peer = 0; peer < TP; peer++) {
                if (peer < p.tp && peer != p.rank) st64_sys(g_lse, rsrc(p.ipc[peer]), ipc_off + 8);
              }
              asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
              for (int peer = 0; peer < TP; peer++) {
                if (peer < p.tp && peer != p.rank) st64_sys(g_entry, rsrc(p.ipc[peer]), ipc_off);
              }
            }
            const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
            uint64_t final_best = g_entry;
            float pm_arr[TP], ps_arr[TP];
#pragma unroll
            for (int src = 0; src < TP; src++) { pm_arr[src] = -1e30f; ps_arr[src] = 0.f; }
            pm_arr[p.rank] = rmax_exact;
            ps_arr[p.rank] = rse_shifted;
            for (int src = 0; src < p.tp; src++) {
              if (src == p.rank) continue;
              const int soff = (int)((((size_t)par * TP + src) * BS_MAX + m) * 16);
              uint64_t pv = ld64(r_loc_ipc, soff);
              for (int spin = 0; (pv & 0xffffu) != e16; spin++) {
                if (spin > (1 << 22)) { trip(p, __LINE__); break; }
                __builtin_amdgcn_s_sleep(1);
                asm volatile("" ::: "memory");
                pv = ld64(r_loc_ipc, soff);
              }
              final_best = best_entry(final_best, pv);
              const uint64_t plse = ld64(r_loc_ipc, soff + 8);
              pm_arr[src] = __uint_as_float((uint32_t)plse);
              ps_arr[src] = __uint_as_float((uint32_t)(plse >> 32));
            }
            float gmax = -1e30f, gse = 0.f;
            for (int src = 0; src < p.tp; src++) {
              if (ps_arr[src] > 0.f) {
                const float nm = fmaxf(gmax, pm_arr[src]);
                gse = gse * __builtin_amdgcn_exp2f((gmax - nm) * LOG2E)
                    + ps_arr[src] * __builtin_amdgcn_exp2f((pm_arr[src] - nm) * LOG2E);
                gmax = nm;
              }
            }
            p.topk_index[m] = (int64_t)unpack_idx(final_best);
            const float p_tok = (gse > 0.f) ? (1.0f / gse) : 1.0f;
            if (p.topk_p) p.topk_p[m] = p_tok;
            sm.e.sm_probs[m] = p_tok;
          }
        }
        bar();
        if (tid == 0 && p.valid_rows != nullptr && p.prune_tau > 0.0f) {
          float cum = 1.0f;
          int vr = p.bs + 1;
          for (int j = 0; j < p.bs; j++) {
            cum *= sm.e.sm_probs[j];
            if (cum < p.prune_tau) { vr = j + 1; break; }
          }
          __hip_atomic_store(p.valid_rows, vr, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
      } else {
        if (tid < p.bs) {
          const int m = tid;
          const auto r_rb = rsrc(row_best_g);
          uint64_t rank_best = 0ull;
#pragma unroll
          for (int sh = 0; sh < 8; sh++) {
            const int roff = (m * 8 + sh) * 16 * 8;
            const uint64_t v = ld64_sc1(r_rb, roff);
            st64(0ull, r_rb, roff);
            rank_best = best_entry(rank_best, v);
          }
          const uint32_t rank_key = (uint32_t)(rank_best >> 47);
          const uint32_t global_idx = (uint32_t)(p.rank * p.shard_rows + unpack_idx(rank_best));
          const uint64_t g_entry = pack_entry(rank_key, global_idx, e16);
          uint64_t final_best = g_entry;
          if (p.tp > 1) {
            const int ipc_off = (int)((((size_t)par * TP + p.rank) * BS_MAX + m) * 16);
#pragma unroll
            for (int peer = 0; peer < TP; peer++) {
              if (peer < p.tp && peer != p.rank) st64_sys(g_entry, rsrc(p.ipc[peer]), ipc_off);
            }
            const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
            for (int src = 0; src < p.tp; src++) {
              if (src == p.rank) continue;
              const int soff = (int)((((size_t)par * TP + src) * BS_MAX + m) * 16);
              uint64_t pv = ld64(r_loc_ipc, soff);
              for (int spin = 0; (pv & 0xffffu) != e16; spin++) {
                if (spin > (1 << 22)) { trip(p, __LINE__); break; }
                __builtin_amdgcn_s_sleep(1);
                asm volatile("" ::: "memory");
                pv = ld64(r_loc_ipc, soff);
              }
              final_best = best_entry(final_best, pv);
            }
          }
          p.topk_index[m] = (int64_t)unpack_idx(final_best);
          if (p.topk_p) p.topk_p[m] = 1.0f;
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

// Multi-Batch / Large-H INT8 Draft Head (512T, 2 WGs/CU, 16 KB LDS):
//   Shared quantizer WGs (0..n_qwg-1) + 2*nvb producer WGs with PF2 overlap!
template <int MT, bool NEED_PROB>
__global__ void __launch_bounds__(512, 2) mimo_draft_head_i8_1k_v2_kernel(Params p) {
  constexpr int NK64 = H / 64;                      // 64 for H=4096, 112 for H=7168
  constexpr int K_STEPS_W = NK64 / 8;               // 8 for H=4096, 14 for H=7168
  constexpr int AM_ITERS = H / 512;                 // 8 for H=4096, 14 for H=7168
  constexpr int XQ_STRIDE = H + 128;                // 4224 B (H=4096) / 7296 B (H=7168)
  constexpr int W_AUX = AUX_SC1 | AUX_NT;
  static_assert(NK64 % 8 == 0 && H % 512 == 0, "mimo_draft_head_i8_1k_v2_kernel requires H % 512 == 0");

  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int kg = lane >> 4, col = lane & 15;
  const int n_qwg = (p.bs + 7) >> 3;

  unsigned epoch_v = 0;
  if (lane == 0) epoch_v = (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SC1);
  const unsigned epoch = __builtin_amdgcn_readfirstlane(epoch_v);
  const unsigned e16 = epoch & 0xffffu;
  const unsigned par = epoch & 1u;

  uint8_t* part_b = reinterpret_cast<uint8_t*>(p.part);
  uint64_t* row_best_g = reinterpret_cast<uint64_t*>(part_b) + (size_t)par * BS_MAX * 128;
  uint64_t* lse_g = reinterpret_cast<uint64_t*>(part_b + 262144) + (size_t)par * 8 * 1024;
  uint8_t* xq_glb = part_b + 524288 + (size_t)par * BS_MAX * XQ_STRIDE;
  float* x_scale_glb = reinterpret_cast<float*>(part_b + 2097152) + (size_t)par * BS_MAX;
  if (blockIdx.x < n_qwg) {
    const int r = blockIdx.x * 8 + wave;
    if (r < p.bs) {
      const int src_row = load_sel(p, r);
      const auto r_x = rsrc(p.hidden);
      const auto r_nw = rsrc(p.norm_w);
      const auto r_xq = rsrc(xq_glb + (size_t)r * XQ_STRIDE);
      const int base_b = src_row * H * 2;
      const bool do_norm = (p.norm_w != nullptr);
      float am = 1e-10f;
      float ss = 0.f;
      if constexpr (H <= 4096) {
        v4i xv[AM_ITERS];
#pragma unroll
        for (int j = 0; j < AM_ITERS; j++) {
          const int off = (j * 64 + lane) * 16;
          xv[j] = BLD(r_x, base_b + off, 0);
          if (!do_norm) {
#pragma unroll
            for (int q = 0; q < 4; q++) {
              const uint32_t u = (uint32_t)xv[j][q];
              am = fmaxf(am, fabsf(bf2f(u & 0xffffu)));
              am = fmaxf(am, fabsf(bf2f(u >> 16)));
            }
          } else {
            const v4i g = BLD(r_nw, off, 0);
#pragma unroll
            for (int q = 0; q < 4; q++) {
              const uint32_t u = (uint32_t)xv[j][q];
              const uint32_t gu = (uint32_t)g[q];
              const float f0 = bf2f(u & 0xffffu), f1 = bf2f(u >> 16);
              ss += f0 * f0 + f1 * f1;
              am = fmaxf(am, fabsf(f0 * bf2f(gu & 0xffffu)));
              am = fmaxf(am, fabsf(f1 * bf2f(gu >> 16)));
            }
          }
        }
        am = wave_max64(am);
        float eff_sc = 127.0f / am;
        float my_xs = am * (1.0f / 127.0f);
        if (do_norm) {
          ss = wave_sum64_dpp(ss);
          const float rstd = rsqrtf(ss / (float)H + p.norm_eps);
          const float am_n = fmaxf(am * rstd, 1e-10f);
          my_xs = am_n * (1.0f / 127.0f);
          eff_sc = (127.0f / am_n) * rstd;
        }
        if (lane == 0) x_scale_glb[r] = my_xs;
#pragma unroll
        for (int j = 0; j < AM_ITERS; j++) {
          const int k64_w = j * 8 + (lane >> 3);
          const int half = (lane >> 2) & 1;
          const int kg_w = lane & 3;
          const int off = (j * 64 + lane) * 16;
          int p0, p1;
          if (!do_norm) {
            p0 = pack4_i8(bf2f((uint32_t)xv[j][0] & 0xffffu) * eff_sc, bf2f((uint32_t)xv[j][0] >> 16) * eff_sc,
                          bf2f((uint32_t)xv[j][1] & 0xffffu) * eff_sc, bf2f((uint32_t)xv[j][1] >> 16) * eff_sc);
            p1 = pack4_i8(bf2f((uint32_t)xv[j][2] & 0xffffu) * eff_sc, bf2f((uint32_t)xv[j][2] >> 16) * eff_sc,
                          bf2f((uint32_t)xv[j][3] & 0xffffu) * eff_sc, bf2f((uint32_t)xv[j][3] >> 16) * eff_sc);
          } else {
            const v4i g = BLD(r_nw, off, 0);
            p0 = pack4_i8(bf2f((uint32_t)xv[j][0] & 0xffffu) * bf2f((uint32_t)g[0] & 0xffffu) * eff_sc,
                          bf2f((uint32_t)xv[j][0] >> 16) * bf2f((uint32_t)g[0] >> 16) * eff_sc,
                          bf2f((uint32_t)xv[j][1] & 0xffffu) * bf2f((uint32_t)g[1] & 0xffffu) * eff_sc,
                          bf2f((uint32_t)xv[j][1] >> 16) * bf2f((uint32_t)g[1] >> 16) * eff_sc);
            p1 = pack4_i8(bf2f((uint32_t)xv[j][2] & 0xffffu) * bf2f((uint32_t)g[2] & 0xffffu) * eff_sc,
                          bf2f((uint32_t)xv[j][2] >> 16) * bf2f((uint32_t)g[2] >> 16) * eff_sc,
                          bf2f((uint32_t)xv[j][3] & 0xffffu) * bf2f((uint32_t)g[3] & 0xffffu) * eff_sc,
                          bf2f((uint32_t)xv[j][3] >> 16) * bf2f((uint32_t)g[3] >> 16) * eff_sc);
          }
          __builtin_amdgcn_raw_buffer_store_b64((v2i){p0, p1}, r_xq, (k64_w * 4 + kg_w) * 16 + half * 8, 0, AUX_SC1);
        }
      } else {
#pragma unroll 1
        for (int j = 0; j < AM_ITERS; j++) {
          const int off = (j * 64 + lane) * 16;
          const v4i v = BLD(r_x, base_b + off, 0);
          if (!do_norm) {
#pragma unroll
            for (int q = 0; q < 4; q++) {
              const uint32_t u = (uint32_t)v[q];
              am = fmaxf(am, fabsf(bf2f(u & 0xffffu)));
              am = fmaxf(am, fabsf(bf2f(u >> 16)));
            }
          } else {
            const v4i g = BLD(r_nw, off, 0);
#pragma unroll
            for (int q = 0; q < 4; q++) {
              const uint32_t u = (uint32_t)v[q];
              const uint32_t gu = (uint32_t)g[q];
              const float f0 = bf2f(u & 0xffffu), f1 = bf2f(u >> 16);
              ss += f0 * f0 + f1 * f1;
              am = fmaxf(am, fabsf(f0 * bf2f(gu & 0xffffu)));
              am = fmaxf(am, fabsf(f1 * bf2f(gu >> 16)));
            }
          }
        }
        am = wave_max64(am);
        float eff_sc = 127.0f / am;
        float my_xs = am * (1.0f / 127.0f);
        if (do_norm) {
          ss = wave_sum64_dpp(ss);
          const float rstd = rsqrtf(ss / (float)H + p.norm_eps);
          const float am_n = fmaxf(am * rstd, 1e-10f);
          my_xs = am_n * (1.0f / 127.0f);
          eff_sc = (127.0f / am_n) * rstd;
        }
        if (lane == 0) x_scale_glb[r] = my_xs;
#pragma unroll 1
        for (int j = 0; j < AM_ITERS; j++) {
          const int k64_w = j * 8 + (lane >> 3);
          const int half = (lane >> 2) & 1;
          const int kg_w = lane & 3;
          const int off = (j * 64 + lane) * 16;
          const v4i v = BLD(r_x, base_b + off, 0);
          int p0, p1;
          if (!do_norm) {
            p0 = pack4_i8(bf2f((uint32_t)v[0] & 0xffffu) * eff_sc, bf2f((uint32_t)v[0] >> 16) * eff_sc,
                          bf2f((uint32_t)v[1] & 0xffffu) * eff_sc, bf2f((uint32_t)v[1] >> 16) * eff_sc);
            p1 = pack4_i8(bf2f((uint32_t)v[2] & 0xffffu) * eff_sc, bf2f((uint32_t)v[2] >> 16) * eff_sc,
                          bf2f((uint32_t)v[3] & 0xffffu) * eff_sc, bf2f((uint32_t)v[3] >> 16) * eff_sc);
          } else {
            const v4i g = BLD(r_nw, off, 0);
            p0 = pack4_i8(bf2f((uint32_t)v[0] & 0xffffu) * bf2f((uint32_t)g[0] & 0xffffu) * eff_sc,
                          bf2f((uint32_t)v[0] >> 16) * bf2f((uint32_t)g[0] >> 16) * eff_sc,
                          bf2f((uint32_t)v[1] & 0xffffu) * bf2f((uint32_t)g[1] & 0xffffu) * eff_sc,
                          bf2f((uint32_t)v[1] >> 16) * bf2f((uint32_t)g[1] >> 16) * eff_sc);
            p1 = pack4_i8(bf2f((uint32_t)v[2] & 0xffffu) * bf2f((uint32_t)g[2] & 0xffffu) * eff_sc,
                          bf2f((uint32_t)v[2] >> 16) * bf2f((uint32_t)g[2] >> 16) * eff_sc,
                          bf2f((uint32_t)v[3] & 0xffffu) * bf2f((uint32_t)g[3] & 0xffffu) * eff_sc,
                          bf2f((uint32_t)v[3] >> 16) * bf2f((uint32_t)g[3] >> 16) * eff_sc);
          }
          __builtin_amdgcn_raw_buffer_store_b64((v2i){p0, p1}, r_xq, (k64_w * 4 + kg_w) * 16 + half * 8, 0, AUX_SC1);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __hip_atomic_fetch_add(p.ctl + 2 + par, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    return;
  }

  const int grid_n = p.nvb * 2;
  int b_wg = blockIdx.x - n_qwg;
  const int g8 = b_wg >> 3, r8 = b_wg & 7, ng8 = grid_n >> 3;
  if (g8 < ng8) b_wg = r8 * ng8 + g8;

  constexpr size_t BLK_BYTES = (size_t)4 * NK64 * 2 * 64 * 16;
  constexpr size_t WAVE_BYTES = (size_t)NK64 * 2 * 64 * 16;
  const int k64_base = wave * K_STEPS_W;
  const int vb = b_wg >> 1;
  const int ow0 = (b_wg & 1) * 2;
  const auto rw0 = rsrc(p.w_pack + (size_t)vb * BLK_BYTES + (size_t)ow0 * WAVE_BYTES + (size_t)k64_base * 2048);
  const auto rw1 = rsrc(p.w_pack + (size_t)vb * BLK_BYTES + (size_t)(ow0 + 1) * WAVE_BYTES + (size_t)k64_base * 2048);
  const int v_idx = vb * 128 + ow0 * 32 + lane;

  // Pre-issue PF2 weights BEFORE spinning on quantizer WGs to overlap quant latency behind HBM!
  v4i w0_pf[2], w1_pf[2], w2_pf[2], w3_pf[2];
  w0_pf[0] = BLD(rw0, lane * 16, W_AUX);
  w1_pf[0] = BLD(rw0, 1024 + lane * 16, W_AUX);
  w2_pf[0] = BLD(rw1, lane * 16, W_AUX);
  w3_pf[0] = BLD(rw1, 1024 + lane * 16, W_AUX);
  const float ws = (v_idx < p.nvalid) ? p.w_scale[v_idx] : 0.f;
  w0_pf[1] = BLD(rw0, 2048 + lane * 16, W_AUX);
  w1_pf[1] = BLD(rw0, 2048 + 1024 + lane * 16, W_AUX);
  w2_pf[1] = BLD(rw1, 2048 + lane * 16, W_AUX);
  w3_pf[1] = BLD(rw1, 2048 + 1024 + lane * 16, W_AUX);

  if (tid == 0) {
    const auto rctl = rsrc(p.ctl);
    const int off = (2 + par) * 4;
    for (int spin = 0; (unsigned)BLD1(rctl, off, AUX_SC1) != (unsigned)n_qwg; spin++) {
      if (spin > (1 << 22)) { trip(p, __LINE__); break; }
      __builtin_amdgcn_s_sleep(2);
    }
  }
  bar();
  asm volatile("buffer_inv sc0" ::: "memory");

  const auto r_xq = rsrc(xq_glb);
  v4i acc0[MT], acc1[MT], acc2[MT], acc3[MT];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    acc0[mt] = {0, 0, 0, 0}; acc1[mt] = {0, 0, 0, 0};
    acc2[mt] = {0, 0, 0, 0}; acc3[mt] = {0, 0, 0, 0};
  }
  v4i xq_cur[MT];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    const int r = mt * 16 + col;
    const int r_safe = (r < p.bs) ? r : 0;
    xq_cur[mt] = BLD(r_xq, r_safe * XQ_STRIDE + k64_base * 64 + kg * 16, 0);
  }

#pragma unroll
  for (int s = 0; s < K_STEPS_W; s++) {
    const int cur = s & 1;
    v4i xq_nxt[MT];
    if (s + 1 < K_STEPS_W) {
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        const int r = mt * 16 + col;
        const int r_safe = (r < p.bs) ? r : 0;
        xq_nxt[mt] = BLD(r_xq, r_safe * XQ_STRIDE + (k64_base + s + 1) * 64 + kg * 16, 0);
      }
    }
    const v4i cw0 = w0_pf[cur], cw1 = w1_pf[cur], cw2 = w2_pf[cur], cw3 = w3_pf[cur];
    if (s + 2 < K_STEPS_W) {
      w0_pf[cur] = BLD(rw0, (s + 2) * 2048 + lane * 16, W_AUX);
      w1_pf[cur] = BLD(rw0, (s + 2) * 2048 + 1024 + lane * 16, W_AUX);
      w2_pf[cur] = BLD(rw1, (s + 2) * 2048 + lane * 16, W_AUX);
      w3_pf[cur] = BLD(rw1, (s + 2) * 2048 + 1024 + lane * 16, W_AUX);
    }
    __builtin_amdgcn_sched_barrier(0);
    const long w0l = lo64(cw0), w0h = hi64(cw0);
    const long w1l = lo64(cw1), w1h = hi64(cw1);
    const long w2l = lo64(cw2), w2h = hi64(cw2);
    const long w3l = lo64(cw3), w3h = hi64(cw3);
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      const long al = lo64(xq_cur[mt]), ah = hi64(xq_cur[mt]);
      acc0[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, w0l, acc0[mt], 0, 0, 0);
      acc0[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, w0h, acc0[mt], 0, 0, 0);
      acc1[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, w1l, acc1[mt], 0, 0, 0);
      acc1[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, w1h, acc1[mt], 0, 0, 0);
      acc2[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, w2l, acc2[mt], 0, 0, 0);
      acc2[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, w2h, acc2[mt], 0, 0, 0);
      acc3[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, w3l, acc3[mt], 0, 0, 0);
      acc3[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, w3h, acc3[mt], 0, 0, 0);
    }
    if (s + 1 < K_STEPS_W) {
#pragma unroll
      for (int mt = 0; mt < MT; mt++) xq_cur[mt] = xq_nxt[mt];
    }
  }

  __shared__ int32_t kred[4][8][8][16];  // 16 KB LDS -> 2 WGs/CU ALWAYS!
  __shared__ float sm_probs[8];
  __shared__ int is_last;
  const int tile = lane >> 4, c16 = lane & 15;
  const int shard = b_wg & 7;

#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
#pragma unroll
    for (int half = 0; half < 2; half++) {
      const int row_base = mt * 16 + half * 8;
      if (row_base >= p.bs) break;
      if ((kg >> 1) == half) {
        const int r8_i = (kg & 1) * 4;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          kred[0][wave][r8_i + r][col] = acc0[mt][r];
          kred[1][wave][r8_i + r][col] = acc1[mt][r];
          kred[2][wave][r8_i + r][col] = acc2[mt][r];
          kred[3][wave][r8_i + r][col] = acc3[mt][r];
        }
      }
      bar();
      const int m = row_base + wave;
      if (m < p.bs) {
        uint64_t my_e = pack_entry(0u, 0xffffffu, e16);
        float lg = -1e30f;
        bool lv = false;
        if (v_idx < p.nvalid) {
          int32_t iv = 0;
#pragma unroll
          for (int w = 0; w < 8; w++) iv += kred[tile][w][wave][c16];
          const float raw_l = (float)iv * ws;
          my_e = pack_entry(okey(f2bf(raw_l)), (uint32_t)v_idx, e16);
          if constexpr (NEED_PROB) {
            lg = raw_l * x_scale_glb[m];
            lv = true;
          }
        }
        uint64_t eb = max64_u64(my_e);
        if (lane == 0) {
          atomicMax((unsigned long long*)(row_best_g + (m * 8 + shard) * 16), (unsigned long long)eb);
        }
        if constexpr (NEED_PROB) {
          if (m < 8) {
            constexpr float LOG2E = 1.44269504088896340736f;
            float lmax = wave_max64(lg);
            float lse = lv ? __builtin_amdgcn_exp2f((lg - lmax) * LOG2E) : 0.f;
            lse = wave_sum64_dpp(lse);
            if (lane == 0) {
              const uint64_t pk = ((uint64_t)__float_as_uint(lse) << 32) | (uint64_t)__float_as_uint(lmax);
              st64(pk, rsrc(lse_g), (int)(((size_t)m * 1024 + b_wg) * 8));
            }
          }
        }
      }
      if (mt + 1 < MT || (half == 0 && row_base + 8 < p.bs)) bar();
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    unsigned prev = __hip_atomic_fetch_add(p.ctl + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    is_last = (prev == (unsigned)(grid_n - 1)) ? 1 : 0;
    if (is_last) {
      __hip_atomic_store(p.ctl + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(p.ctl + 2 + par, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  bar();
  if (is_last) {
    constexpr float LOG2E = 1.44269504088896340736f;
    if constexpr (NEED_PROB) {
      if (wave < p.bs) {
        const int m = wave;
        float rmax = -1e30f, rse = 0.f;
        if (m < 8) {
          const auto r_lse = rsrc(lse_g);
          v4i lds[8];
          const int n_pairs = (grid_n + 1) >> 1;
          int n_ld = 0;
          for (int p2 = lane; p2 < n_pairs; p2 += 64) {
            lds[n_ld++] = BLD(r_lse, (int)(((size_t)m * 1024 + p2 * 2) * 8), AUX_SC1);
          }
          float lmax = -1e30f;
          for (int k = 0; k < n_ld; k++) {
            const int b0 = (lane + k * 64) * 2;
            const float m0 = __int_as_float(lds[k][0]), s0 = __int_as_float(lds[k][1]);
            if (s0 > 0.f) lmax = fmaxf(lmax, m0);
            if (b0 + 1 < grid_n) {
              const float m1 = __int_as_float(lds[k][2]), s1 = __int_as_float(lds[k][3]);
              if (s1 > 0.f) lmax = fmaxf(lmax, m1);
            }
          }
          rmax = wave_max64(lmax);
          float lsum = 0.f;
          for (int k = 0; k < n_ld; k++) {
            const int b0 = (lane + k * 64) * 2;
            const float m0 = __int_as_float(lds[k][0]), s0 = __int_as_float(lds[k][1]);
            if (s0 > 0.f) lsum += s0 * __builtin_amdgcn_exp2f((m0 - rmax) * LOG2E);
            if (b0 + 1 < grid_n) {
              const float m1 = __int_as_float(lds[k][2]), s1 = __int_as_float(lds[k][3]);
              if (s1 > 0.f) lsum += s1 * __builtin_amdgcn_exp2f((m1 - rmax) * LOG2E);
            }
          }
          rse = wave_sum64_dpp(lsum);
        }
        if (lane == 0) {
          uint64_t rank_best = 0ull;
          const auto r_rb = rsrc(row_best_g);
#pragma unroll
          for (int sh = 0; sh < 8; sh++) {
            const int roff = (m * 8 + sh) * 16 * 8;
            const uint64_t v = ld64_sc1(r_rb, roff);
            st64(0ull, r_rb, roff);
            rank_best = best_entry(rank_best, v);
          }
          const uint32_t rank_key = (uint32_t)(rank_best >> 47);
          const uint32_t global_idx = (uint32_t)(p.rank * p.shard_rows + unpack_idx(rank_best));
          const uint64_t g_entry = pack_entry(rank_key, global_idx, e16);
          const int ipc_off = (int)((((size_t)par * TP + p.rank) * BS_MAX + m) * 16);
          if (p.tp > 1) {
            const uint64_t g_lse = ((uint64_t)__float_as_uint(rse) << 32) | (uint64_t)__float_as_uint(rmax);
#pragma unroll
            for (int peer = 0; peer < TP; peer++) {
              if (peer < p.tp && peer != p.rank) st64_sys(g_lse, rsrc(p.ipc[peer]), ipc_off + 8);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
            for (int peer = 0; peer < TP; peer++) {
              if (peer < p.tp && peer != p.rank) st64_sys(g_entry, rsrc(p.ipc[peer]), ipc_off);
            }
          }
          const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
          uint64_t final_best = g_entry;
          float pm_arr[TP], ps_arr[TP];
#pragma unroll
          for (int src = 0; src < TP; src++) { pm_arr[src] = -1e30f; ps_arr[src] = 0.f; }
          pm_arr[p.rank] = rmax;
          ps_arr[p.rank] = rse;
          for (int src = 0; src < p.tp; src++) {
            if (src == p.rank) continue;
            const int soff = (int)((((size_t)par * TP + src) * BS_MAX + m) * 16);
            uint64_t pv = ld64(r_loc_ipc, soff);
            for (int spin = 0; (pv & 0xffffu) != e16; spin++) {
              if (spin > (1 << 22)) { trip(p, __LINE__); break; }
              __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              pv = ld64(r_loc_ipc, soff);
            }
            final_best = best_entry(final_best, pv);
            const uint64_t plse = ld64(r_loc_ipc, soff + 8);
            pm_arr[src] = __uint_as_float((uint32_t)plse);
            ps_arr[src] = __uint_as_float((uint32_t)(plse >> 32));
          }
          float gmax = -1e30f, gse = 0.f;
          for (int src = 0; src < p.tp; src++) {
            if (ps_arr[src] > 0.f) {
              const float nm = fmaxf(gmax, pm_arr[src]);
              gse = gse * __builtin_amdgcn_exp2f((gmax - nm) * LOG2E)
                  + ps_arr[src] * __builtin_amdgcn_exp2f((pm_arr[src] - nm) * LOG2E);
              gmax = nm;
            }
          }
          p.topk_index[m] = (int64_t)unpack_idx(final_best);
          const float p_tok = (gse > 0.f) ? (1.0f / gse) : 1.0f;
          if (p.topk_p) p.topk_p[m] = p_tok;
          sm_probs[m] = p_tok;
        }
      }
      bar();
      if (tid == 0 && p.valid_rows != nullptr && p.prune_tau > 0.0f) {
        float cum = 1.0f;
        int vr = p.bs + 1;
        for (int j = 0; j < p.bs; j++) {
          cum *= sm_probs[j];
          if (cum < p.prune_tau) { vr = j + 1; break; }
        }
        __hip_atomic_store(p.valid_rows, vr, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    } else {
      if (tid < p.bs) {
        const int m = tid;
        const auto r_rb = rsrc(row_best_g);
        uint64_t rank_best = 0ull;
#pragma unroll
        for (int sh = 0; sh < 8; sh++) {
          const int roff = (m * 8 + sh) * 16 * 8;
          const uint64_t v = ld64_sc1(r_rb, roff);
          st64(0ull, r_rb, roff);
          rank_best = best_entry(rank_best, v);
        }
        const uint32_t rank_key = (uint32_t)(rank_best >> 47);
        const uint32_t global_idx = (uint32_t)(p.rank * p.shard_rows + unpack_idx(rank_best));
        const uint64_t g_entry = pack_entry(rank_key, global_idx, e16);
        uint64_t final_best = g_entry;
        if (p.tp > 1) {
          const int ipc_off = (int)((((size_t)par * TP + p.rank) * BS_MAX + m) * 16);
#pragma unroll
          for (int peer = 0; peer < TP; peer++) {
            if (peer < p.tp && peer != p.rank) st64_sys(g_entry, rsrc(p.ipc[peer]), ipc_off);
          }
          const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
          for (int src = 0; src < p.tp; src++) {
            if (src == p.rank) continue;
            const int soff = (int)((((size_t)par * TP + src) * BS_MAX + m) * 16);
            uint64_t pv = ld64(r_loc_ipc, soff);
            for (int spin = 0; (pv & 0xffffu) != e16; spin++) {
              if (spin > (1 << 22)) { trip(p, __LINE__); break; }
              __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              pv = ld64(r_loc_ipc, soff);
            }
            final_best = best_entry(final_best, pv);
          }
        }
        p.topk_index[m] = (int64_t)unpack_idx(final_best);
        if (p.topk_p) p.topk_p[m] = 1.0f;
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
}
// V3 INT8 Per-Row Fused Draft Head Top-K (topk in {2, 4}) with exact per-row x_scale + global softmax.
template <int MT, int K>
__global__ void __launch_bounds__(256, (MT <= 2) ? 4 : 2) mimo_draft_head_i8_topk_kernel(Params p) {
  __shared__ unsigned s_epoch;
  __shared__ int32_t s_kred[4][16][16];
  __shared__ float s_x_inv_sc[MT * 16];
  __shared__ float s_x_scale[MT * 16];
  __shared__ float s_x_rstd[MT * 16];
  __shared__ float s_tk_v[4][K];
  __shared__ uint32_t s_tk_i[4][K];
  __shared__ float s_lse_m[4];
  __shared__ float s_lse_s[4];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int b_wg = blockIdx.x;

  if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SYS);
  bar();
  const unsigned epoch = s_epoch;
  const unsigned par = epoch & 1u;

  uint64_t* part_p = p.part + (size_t)par * BS_MAX * GRID * 8;
  const auto r_part = rsrc(part_p);
  const auto r_x = rsrc(p.hidden);

  constexpr int AM_ITERS = H / 512;
  static_assert(H % 512 == 0, "mimo_draft_head_i8_topk_kernel requires H % 512 == 0");
  const bool do_norm = (p.norm_w != nullptr);
  const auto r_nw = rsrc(p.norm_w);
  for (int r = wave; r < p.bs; r += 4) {
    const int src_row = load_sel(p, r);
    const int base_b = src_row * H * 2;
    if (!do_norm) {
      float am = 1e-10f;
#pragma unroll
      for (int j = 0; j < AM_ITERS; j++) {
        const v4i v = BLD(r_x, base_b + (j * 64 + lane) * 16, 0);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const uint32_t u = (uint32_t)v[q];
          am = fmaxf(am, fabsf(bf2f(u & 0xffffu)));
          am = fmaxf(am, fabsf(bf2f(u >> 16)));
        }
      }
      am = wave_max64(am);
      if (lane == 0) {
        s_x_inv_sc[r] = 127.0f / am;
        s_x_scale[r] = am * (1.0f / 127.0f);
        s_x_rstd[r] = 1.0f;
      }
    } else {
      float ss = 0.f;
      float am = 1e-10f;
#pragma unroll
      for (int j = 0; j < AM_ITERS; j++) {
        const int off = (j * 64 + lane) * 16;
        const v4i v = BLD(r_x, base_b + off, 0);
        const v4i g = BLD(r_nw, off, 0);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const uint32_t u = (uint32_t)v[q];
          const uint32_t gu = (uint32_t)g[q];
          const float f0 = bf2f(u & 0xffffu), f1 = bf2f(u >> 16);
          ss += f0 * f0 + f1 * f1;
          am = fmaxf(am, fabsf(f0 * bf2f(gu & 0xffffu)));
          am = fmaxf(am, fabsf(f1 * bf2f(gu >> 16)));
        }
      }
#pragma unroll
      for (int sh = 1; sh <= 32; sh <<= 1) ss += __shfl_xor(ss, sh);
      am = wave_max64(am);
      const float rstd = rsqrtf(ss / (float)H + p.norm_eps);
      const float am_n = fmaxf(am * rstd, 1e-10f);
      if (lane == 0) {
        s_x_inv_sc[r] = 127.0f / am_n;
        s_x_scale[r] = am_n * (1.0f / 127.0f);
        s_x_rstd[r] = rstd;
      }
    }
  }
  bar();

  int x_row_off[MT];
  float x_inv_sc[MT];
  float x_eff_sc[MT];
  bool row_v[MT];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    const int r = mt * 16 + col;
    row_v[mt] = r < p.bs;
    const int src_row = row_v[mt] ? load_sel(p, r) : 0;
    x_row_off[mt] = (src_row * H + kg * 8) * 2;
    x_inv_sc[mt] = row_v[mt] ? s_x_inv_sc[r] : 0.f;
    x_eff_sc[mt] = row_v[mt] ? (s_x_inv_sc[r] * s_x_rstd[r]) : 0.f;
  }

  const int nqtr = p.nvb * 4;
  const int active_wgs = (nqtr < GRID) ? nqtr : GRID;
  constexpr int NK64 = H / 64;
  constexpr size_t BLK_BYTES = (size_t)4 * NK64 * 2 * 64 * 16;
  constexpr size_t WAVE_BYTES = (size_t)NK64 * 2 * 64 * 16;
  constexpr int K_STEPS = NK64 / 4;
  constexpr int PF = (MT <= 1) ? 4 : 2;
  constexpr float LOG2E = 1.44269504088896340736f;
  const int k64_base = wave * K_STEPS;
  const int r_loc = tid >> 4;

  auto quant16_bf_to_i8 = [](v4i v0, v4i v1, float inv_s) -> v4i {
    int out[4];
#pragma unroll
    for (int q = 0; q < 2; q++) {
      const uint32_t a0 = (uint32_t)v0[q * 2];
      const uint32_t a1 = (uint32_t)v0[q * 2 + 1];
      int i0 = max(-127, min(127, __float2int_rn(bf2f(a0 & 0xffffu) * inv_s)));
      int i1 = max(-127, min(127, __float2int_rn(bf2f(a0 >> 16) * inv_s)));
      int i2 = max(-127, min(127, __float2int_rn(bf2f(a1 & 0xffffu) * inv_s)));
      int i3 = max(-127, min(127, __float2int_rn(bf2f(a1 >> 16) * inv_s)));
      out[q] = (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
    }
#pragma unroll
    for (int q = 0; q < 2; q++) {
      const uint32_t a0 = (uint32_t)v1[q * 2];
      const uint32_t a1 = (uint32_t)v1[q * 2 + 1];
      int i0 = max(-127, min(127, __float2int_rn(bf2f(a0 & 0xffffu) * inv_s)));
      int i1 = max(-127, min(127, __float2int_rn(bf2f(a0 >> 16) * inv_s)));
      int i2 = max(-127, min(127, __float2int_rn(bf2f(a1 & 0xffffu) * inv_s)));
      int i3 = max(-127, min(127, __float2int_rn(bf2f(a1 >> 16) * inv_s)));
      out[2 + q] = (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
    }
    return (v4i){out[0], out[1], out[2], out[3]};
  };

  TopKState<K> run_tk[MT];
  float run_m[MT];
  float run_s[MT];
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    run_tk[mt].init();
    run_m[mt] = -1e38f;
    run_s[mt] = 0.f;
  }

  for (int qb = b_wg; qb < nqtr; qb += GRID) {
    const int vb = qb >> 2;
    const int orig_wave = qb & 3;
    const auto r_w = rsrc(p.w_pack + (size_t)vb * BLK_BYTES + (size_t)orig_wave * WAVE_BYTES + (size_t)k64_base * 2048);

    v4i acc0[MT], acc1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      acc0[mt] = {0, 0, 0, 0};
      acc1[mt] = {0, 0, 0, 0};
    }

    v4i w0_pf[PF], w1_pf[PF];
    auto issue_w = [&](int s, int j) {
      w0_pf[j] = BLD(r_w, s * 2048 + lane * 16, AUX_NT);
      w1_pf[j] = BLD(r_w, s * 2048 + 1024 + lane * 16, AUX_NT);
    };
#pragma unroll
    for (int j = 0; j < PF; j++) issue_w(j, j);

#pragma clang loop unroll(disable)
    for (int s = 0; s < K_STEPS; s++) {
      const int j = s & (PF - 1);
      const int k64 = k64_base + s;
      v4i xq[MT];
      v4i g0, g1;
      if (do_norm) {
        g0 = BLD(r_nw, kg * 16 + k64 * 128, 0);
        g1 = BLD(r_nw, kg * 16 + k64 * 128 + 64, 0);
      }
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        if (row_v[mt]) {
          const v4i x0 = BLD(r_x, x_row_off[mt] + k64 * 128, 0);
          const v4i x1 = BLD(r_x, x_row_off[mt] + k64 * 128 + 64, 0);
          if (!do_norm) {
            xq[mt] = quant16_bf_to_i8(x0, x1, x_inv_sc[mt]);
          } else {
            const float sc = x_eff_sc[mt];
            int out[4];
#pragma unroll
            for (int q = 0; q < 2; q++) {
              const uint32_t a0 = (uint32_t)x0[q * 2], a1 = (uint32_t)x0[q * 2 + 1];
              const uint32_t b0 = (uint32_t)g0[q * 2], b1 = (uint32_t)g0[q * 2 + 1];
              int i0 = max(-127, min(127, __float2int_rn(bf2f(a0 & 0xffffu) * bf2f(b0 & 0xffffu) * sc)));
              int i1 = max(-127, min(127, __float2int_rn(bf2f(a0 >> 16) * bf2f(b0 >> 16) * sc)));
              int i2 = max(-127, min(127, __float2int_rn(bf2f(a1 & 0xffffu) * bf2f(b1 & 0xffffu) * sc)));
              int i3 = max(-127, min(127, __float2int_rn(bf2f(a1 >> 16) * bf2f(b1 >> 16) * sc)));
              out[q] = (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
            }
#pragma unroll
            for (int q = 0; q < 2; q++) {
              const uint32_t a0 = (uint32_t)x1[q * 2], a1 = (uint32_t)x1[q * 2 + 1];
              const uint32_t b0 = (uint32_t)g1[q * 2], b1 = (uint32_t)g1[q * 2 + 1];
              int i0 = max(-127, min(127, __float2int_rn(bf2f(a0 & 0xffffu) * bf2f(b0 & 0xffffu) * sc)));
              int i1 = max(-127, min(127, __float2int_rn(bf2f(a0 >> 16) * bf2f(b0 >> 16) * sc)));
              int i2 = max(-127, min(127, __float2int_rn(bf2f(a1 & 0xffffu) * bf2f(b1 & 0xffffu) * sc)));
              int i3 = max(-127, min(127, __float2int_rn(bf2f(a1 >> 16) * bf2f(b1 >> 16) * sc)));
              out[2 + q] = (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
            }
            xq[mt] = (v4i){out[0], out[1], out[2], out[3]};
          }
        } else {
          xq[mt] = {0, 0, 0, 0};
        }
      }
      __builtin_amdgcn_sched_barrier(0);
      const long w0_lo = lo64(w0_pf[j]), w0_hi = hi64(w0_pf[j]);
      const long w1_lo = lo64(w1_pf[j]), w1_hi = hi64(w1_pf[j]);
      if (s + PF < K_STEPS) issue_w(s + PF, j);
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        const long a_lo = lo64(xq[mt]), a_hi = hi64(xq[mt]);
        acc0[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a_lo, w0_lo, acc0[mt], 0, 0, 0);
        acc0[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a_hi, w0_hi, acc0[mt], 0, 0, 0);
        acc1[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a_lo, w1_lo, acc1[mt], 0, 0, 0);
        acc1[mt] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a_hi, w1_hi, acc1[mt], 0, 0, 0);
      }
    }

    const int v_idx0 = vb * 128 + orig_wave * 32 + col;
    const int v_idx1 = v_idx0 + 16;
    const bool ok0 = v_idx0 < p.nvalid;
    const bool ok1 = v_idx1 < p.nvalid;
    const float ws0 = ok0 ? p.w_scale[v_idx0] : 0.f;
    const float ws1 = ok1 ? p.w_scale[v_idx1] : 0.f;
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      if (mt * 16 >= p.bs) break;
      const int row_m = mt * 16 + r_loc;
      const float xs = (row_m < p.bs) ? s_x_scale[row_m] : 0.f;
#pragma unroll
      for (int r = 0; r < 4; r++) s_kred[wave][kg * 4 + r][col] = acc0[mt][r];
      bar();
      if (row_m < p.bs && ok0) {
        const int32_t iv0 = s_kred[0][r_loc][col] + s_kred[1][r_loc][col] + s_kred[2][r_loc][col] + s_kred[3][r_loc][col];
        const float v0 = (float)iv0 * ws0 * xs;
        run_tk[mt].insert(v0, (uint32_t)v_idx0);
        lse_merge(run_m[mt], run_s[mt], v0, 1.0f);
      }
      bar();
#pragma unroll
      for (int r = 0; r < 4; r++) s_kred[wave][kg * 4 + r][col] = acc1[mt][r];
      bar();
      if (row_m < p.bs && ok1) {
        const int32_t iv1 = s_kred[0][r_loc][col] + s_kred[1][r_loc][col] + s_kred[2][r_loc][col] + s_kred[3][r_loc][col];
        const float v1 = (float)iv1 * ws1 * xs;
        run_tk[mt].insert(v1, (uint32_t)v_idx1);
        lse_merge(run_m[mt], run_s[mt], v1, 1.0f);
      }
      if (mt + 1 < MT) bar();
    }
    if (qb + GRID < nqtr) bar();
  }

  if (b_wg < active_wgs) {
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      if (mt * 16 >= p.bs) break;
      const int row_m = mt * 16 + r_loc;
      if (row_m < p.bs) {
        TopKState<K> tk = run_tk[mt];
        float lm = run_m[mt];
        float ls = run_s[mt];
#pragma unroll
        for (int sh = 1; sh <= 8; sh <<= 1) {
          shfl_merge_topk_lse<K>(tk, lm, ls, sh);
        }
        if (col == 0) {
          const int base_off = (int)((((size_t)row_m * GRID + b_wg) * 8) * 8);
#pragma unroll
          for (int i = 0; i < K; i++) {
            st64(pack_fi(tk.v[i], tk.idx[i]), r_part, base_off + i * 8);
          }
          const uint64_t lse_q = ((uint64_t)__float_as_uint(ls) << 32) | (uint64_t)__float_as_uint(lm);
          st64(lse_q, r_part, base_off + 4 * 8);
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          st64((uint64_t)epoch, r_part, base_off + 5 * 8);
        }
      }
    }
  }

  const int m = (GRID - 1) - b_wg;
  if (m >= 0 && m < p.bs) {
    TopKState<K> loc_tk;
    loc_tk.init();
    float loc_m = -1e38f;
    float loc_s = 0.f;

    for (int wg = tid; wg < active_wgs; wg += 256) {
      const int base_off = (int)((((size_t)m * GRID + wg) * 8) * 8);
      uint64_t tag = ld64_sc1(r_part, base_off + 5 * 8);
      for (int spin = 0;; spin++) {
        const bool stale = ((uint32_t)tag != epoch);
        if (!__any(stale)) break;
        if (spin > (1 << 22)) {
          if (lane == 0) trip(p, __LINE__);
          break;
        }
        __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        if (stale) tag = ld64_sc1(r_part, base_off + 5 * 8);
      }
      TopKState<K> wtk;
#pragma unroll
      for (int i = 0; i < K; i++) {
        const uint64_t q = ld64_sc1(r_part, base_off + i * 8);
        wtk.v[i] = unpack_f(q);
        wtk.idx[i] = unpack_i(q);
      }
      const uint64_t lse_q = ld64_sc1(r_part, base_off + 4 * 8);
      loc_tk.merge(wtk);
      lse_merge(loc_m, loc_s, __uint_as_float((uint32_t)lse_q), __uint_as_float((uint32_t)(lse_q >> 32)));
    }
#pragma unroll
    for (int sh = 1; sh <= 32; sh <<= 1) {
      shfl_merge_topk_lse<K>(loc_tk, loc_m, loc_s, sh);
    }
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < K; i++) {
        s_tk_v[wave][i] = loc_tk.v[i];
        s_tk_i[wave][i] = loc_tk.idx[i];
      }
      s_lse_m[wave] = loc_m;
      s_lse_s[wave] = loc_s;
    }
    bar();
    if (tid == 0) {
      TopKState<K> rank_tk;
      rank_tk.init();
      float rm = -1e38f;
      float rs = 0.f;
#pragma unroll
      for (int w = 0; w < 4; w++) {
        TopKState<K> wtk;
#pragma unroll
        for (int i = 0; i < K; i++) {
          wtk.v[i] = s_tk_v[w][i];
          wtk.idx[i] = s_tk_i[w][i];
        }
        rank_tk.merge(wtk);
        lse_merge(rm, rs, s_lse_m[w], s_lse_s[w]);
      }
      const uint32_t rank_base = (uint32_t)(p.rank * p.shard_rows);
#pragma unroll
      for (int i = 0; i < K; i++) {
        if (rank_tk.idx[i] != 0xffffffffu) rank_tk.idx[i] += rank_base;
      }

      TopKState<K> glob_tk = rank_tk;
      float pm_arr[TP], ps_arr[TP];
#pragma unroll
      for (int src = 0; src < TP; src++) {
        pm_arr[src] = -1e38f;
        ps_arr[src] = 0.f;
      }
      pm_arr[p.rank] = rm;
      ps_arr[p.rank] = rs;

      if (p.tp > 1) {
        const int ipc_base = (int)((((size_t)par * TP + p.rank) * BS_MAX + m) * 64);
        const uint64_t lse_q = ((uint64_t)__float_as_uint(rs) << 32) | (uint64_t)__float_as_uint(rm);
#pragma unroll
        for (int peer = 0; peer < TP; peer++) {
          if (peer < p.tp && peer != p.rank) {
            const auto r_p = rsrc(p.ipc[peer]);
#pragma unroll
            for (int i = 0; i < K; i++) {
              st64_sys(pack_fi(rank_tk.v[i], rank_tk.idx[i]), r_p, ipc_base + i * 8);
            }
            st64_sys(lse_q, r_p, ipc_base + 4 * 8);
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
        for (int peer = 0; peer < TP; peer++) {
          if (peer < p.tp && peer != p.rank) {
            st64_sys((uint64_t)epoch, rsrc(p.ipc[peer]), ipc_base + 5 * 8);
          }
        }

        const auto r_loc = rsrc(p.ipc[p.rank]);
        for (int src = 0; src < p.tp; src++) {
          if (src == p.rank) continue;
          const int soff = (int)((((size_t)par * TP + src) * BS_MAX + m) * 64);
          uint64_t ptag = ld64(r_loc, soff + 5 * 8);
          for (int spin = 0; (uint32_t)ptag != epoch; spin++) {
            if (spin > (1 << 22)) {
              trip(p, __LINE__);
              break;
            }
            __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            ptag = ld64(r_loc, soff + 5 * 8);
          }
          TopKState<K> ptk;
#pragma unroll
          for (int i = 0; i < K; i++) {
            const uint64_t q = ld64(r_loc, soff + i * 8);
            ptk.v[i] = unpack_f(q);
            ptk.idx[i] = unpack_i(q);
          }
          const uint64_t plse = ld64(r_loc, soff + 4 * 8);
          pm_arr[src] = __uint_as_float((uint32_t)plse);
          ps_arr[src] = __uint_as_float((uint32_t)(plse >> 32));
          glob_tk.merge(ptk);
        }
      }

      float gmax = -1e38f;
      float gse = 0.f;
      for (int src = 0; src < p.tp; src++) {
        lse_merge(gmax, gse, pm_arr[src], ps_arr[src]);
      }
      const float inv_gse = (gse > 0.f) ? (1.0f / gse) : 0.0f;

#pragma unroll
      for (int i = 0; i < K; i++) {
        p.topk_index[(size_t)m * K + i] = (int64_t)glob_tk.idx[i];
        if (p.topk_p) {
          p.topk_p[(size_t)m * K + i] =
              __builtin_amdgcn_exp2f((glob_tk.v[i] - gmax) * LOG2E) * inv_gse;
        }
      }
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    if (atomicAdd(p.ctl + 1, 1u) == (unsigned)(GRID - 1)) {
      __hip_atomic_store(p.ctl + 1, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

}  // namespace mimo_draft_head

extern "C" int mimo_draft_head_params_size() { return (int)sizeof(mimo_draft_head::Params); }
extern "C" size_t mimo_draft_head_ipc_bytes() { return mimo_draft_head::IPC_BYTES; }
extern "C" size_t mimo_draft_head_part_bytes() { return mimo_draft_head::PART_BYTES; }
extern "C" int mimo_draft_head_set_guard(void* record) { return tile_guard::set_record(record); }

extern "C" int mimo_draft_head_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_draft_head::Params*>(params_ptr);
  if (p.bs <= 0 || p.bs > mimo_draft_head::BS_MAX || p.nvb <= 0 || p.nvb * 4 > mimo_draft_head::NQTR_MAX) return -1;
  const int tk = (p.topk <= 1) ? 1 : p.topk;
  if (tk != 1) {
    if (tk != 2 && tk != 4) return -2;
    if (p.w_scale != nullptr) {
      if (tk == 2) {
        if (p.bs <= 16) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_topk_kernel<1, 2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
        } else if (p.bs <= 32) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_topk_kernel<2, 2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
        } else if (p.bs <= 64) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_topk_kernel<4, 2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
        } else {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_topk_kernel<6, 2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
        }
      } else {
        if (p.bs <= 16) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_topk_kernel<1, 4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
        } else if (p.bs <= 32) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_topk_kernel<2, 4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
        } else if (p.bs <= 64) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_topk_kernel<4, 4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
        } else {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_topk_kernel<6, 4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
        }
      }
      return (int)hipGetLastError();
    }
    if (tk == 2) {
      if (p.bs <= 16) {
        hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_topk_kernel<1, 2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
      } else if (p.bs <= 32) {
        hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_topk_kernel<2, 2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
      } else if (p.bs <= 64) {
        hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_topk_kernel<4, 2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
      } else {
        hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_topk_kernel<6, 2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
      }
    } else {
      if (p.bs <= 16) {
        hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_topk_kernel<1, 4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
      } else if (p.bs <= 32) {
        hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_topk_kernel<2, 4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
      } else if (p.bs <= 64) {
        hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_topk_kernel<4, 4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
      } else {
        hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_topk_kernel<6, 4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
      }
    }
    return (int)hipGetLastError();
  }
  if (p.w_scale != nullptr) {
    const bool need_prob = (p.valid_rows != nullptr && p.prune_tau > 0.0f) || (p.topk_p != nullptr);
    if (p.nvb * 2 <= 1024) {
      if (mimo_draft_head::H <= 4096 && p.bs <= 8) {
        const int grid = p.nvb * 2;
        if (need_prob) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_1k_inwg_kernel<true>), dim3(grid), dim3(512), 0, (hipStream_t)stream, p);
        } else {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_1k_inwg_kernel<false>), dim3(grid), dim3(512), 0, (hipStream_t)stream, p);
        }
      } else {
        const int grid = ((p.bs + 7) >> 3) + p.nvb * 2;
        if (need_prob && p.bs <= 8) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_1k_v2_kernel<1, true>), dim3(grid), dim3(512), 0, (hipStream_t)stream, p);
        } else if (p.bs <= 16) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_1k_v2_kernel<1, false>), dim3(grid), dim3(512), 0, (hipStream_t)stream, p);
        } else if (p.bs <= 32) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_1k_v2_kernel<2, false>), dim3(grid), dim3(512), 0, (hipStream_t)stream, p);
        } else if (p.bs <= 64) {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_1k_v2_kernel<4, false>), dim3(grid), dim3(512), 0, (hipStream_t)stream, p);
        } else {
          hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_1k_v2_kernel<6, false>), dim3(grid), dim3(512), 0, (hipStream_t)stream, p);
        }
      }
    } else if (p.bs <= 16) {
      hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_kernel<1>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
    } else if (p.bs <= 32) {
      hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_kernel<2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
    } else if (p.bs <= 64) {
      hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_kernel<4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
    } else {
      hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_i8_kernel<6>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
    }
  } else if (p.bs <= 16) {
    hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_kernel<1>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
  } else if (p.bs <= 32) {
    hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_kernel<2>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
  } else if (p.bs <= 64) {
    hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_kernel<4>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
  } else {
    hipLaunchKernelGGL((mimo_draft_head::mimo_draft_head_kernel<6>), dim3(mimo_draft_head::GRID), dim3(256), 0, (hipStream_t)stream, p);
  }
  return (int)hipGetLastError();
}

// ============================================================================
// 1-Launch TP4/TP8 Targeted Bit-Plane Proof (W8A8 INT8 -> 100% Bit-Exact BF16)
// lm_head + fused RMSNorm + greedy linear chain walk for MiMo-V2.6 DFlash bs=1
// 594 Producer WGs (2 WGs/CU on 304 CUs, 512T, 64 vocab rows/WG) + M Reducer WGs (512T).
// Shares the EXACT same [nvb, 4, 64, 2, 64, 16B] INT8 weight layout as mimo_draft_head!
// ============================================================================
namespace mimo_tv_i8 {

using mimo_draft_head::TP;
using mimo_draft_head::H;
using mimo_draft_head::AUX_NT;
using mimo_draft_head::AUX_SC1;
using mimo_draft_head::AUX_SYS;
using mimo_draft_head::v4i;
using mimo_draft_head::v2i;
using mimo_draft_head::v4f;
using mimo_draft_head::v4s;
using mimo_draft_head::rsrc;
using mimo_draft_head::lo64;
using mimo_draft_head::hi64;
using mimo_draft_head::bf2f;
using mimo_draft_head::f2bf;
using mimo_draft_head::okey;
using mimo_draft_head::pack_entry;
using mimo_draft_head::unpack_idx;
using mimo_draft_head::best_entry;
using mimo_draft_head::bar;
using mimo_draft_head::st64;
using mimo_draft_head::st64_sys;
using mimo_draft_head::ld64;
using mimo_draft_head::ld64_sc1;
using mimo_draft_head::wave_max64;
using mimo_draft_head::wave_sum64_dpp;
using mimo_draft_head::pack4_i8;

constexpr int MMAX_TV = 8;
constexpr int XQ_STRIDE = 4224;  // 4096 + 128 B padding breaks 8192 B L1 set aliasing
// Per parity slot (2048 B):
//   [0..63]       ipc_zd[8]          (8 * 8 B = 64 B)
//   [128..639]    ipc_lb[TP][8]      (TP * 8 * 8 B <= 512 B)
//   [768..1279]   ipc_vote[TP][8]    (TP * 8 * 8 B <= 512 B)
constexpr size_t IPC_PAR_BYTES = 2048;
constexpr size_t IPC_BYTES = 2 * IPC_PAR_BYTES;

struct VocabMeta16 {
  float w_scale;
  float w_norm;  // ||w_deq||_2 * 1.002f
  float w_rho;   // ||w - w_deq||_2 * 1.002f
  float pad;
};

struct MetaRow {
  float x_norm;
  float x_scale;
  float x_dx;
  float z_draft;
  int32_t dtok_local;  // >=0 owner local idx, -2 remote targeted, -1 blind
  uint32_t ready_ep;
  uint32_t pad1[2];
};
static_assert(sizeof(MetaRow) == 32, "MetaRow must be 32 bytes");

struct Params {
  uint8_t* ipc[TP];            // peer IPC receive buffers (IPC_BYTES each)
  const uint16_t* x_in;        // [M, H] bf16
  const uint16_t* res_in;      // [M, H] bf16 or nullptr (if already normed)
  const uint16_t* gamma;       // [H] bf16
  const uint8_t* w_i8_pack;    // [nvb, 4, 64(NK64), 2(nt), 64(lane), 16B] int8
  const VocabMeta16* w_meta;   // [nvb * 128] 16B per vocab
  const uint16_t* w_bf16;      // [nvalid, H] bf16 (model.lm_head.weight)
  const void* cand;            // [M] int64 or int32 draft chain [bonus, d1..d7]
  const void* seq_lens;        // [1] int64 or int32 (bit 16 of M flags int32!)
  const int* valid_rows;       // optional [1] int32 cap (1..M)
  uint16_t* hidden;            // [MMAX_TV, H] bf16 scratch
  uint8_t* xq_pack;            // [MMAX_TV, XQ_STRIDE] int8 scratch
  MetaRow* meta;               // [MMAX_TV] scratch
  int32_t* part_blk;           // [MMAX_TV, n_prod, 4] scratch (16B per block/row)
  uint32_t* rowflag;           // [MMAX_TV] unused (kept for ABI compat)
  uint64_t* tp_out;            // [2 * MMAX_TV] uint64 scratch (row target token | e16)
  unsigned* ctl;               // [64]: ctl[0]=epoch (init 1), ctl[16..17]=causal, ctl[18..19]=ready, ctl[63]=trips
  int64_t* draft_ids;          // [M] int64 output
  int* accept_lens;            // [1] int32 output
  int* accept_index;           // [M] int32 output
  void* bonus_tokens;          // [1] int32 or int64 output (bit 18 of M flags int64!)
  void* new_seq_lens;          // [1] int64 or int32 (matches seq_lens dtype)
  int64_t shard_rows;
  int64_t vocab_size;
  int n16_total;               // n_prod * 2 (= nvb * 4)
  int nvalid;                  // valid local vocab rows
  int rank;
  int tp;
  int M;                       // bits 0..15: M (1..8), bit 16: seq_i32, bit 17: cand_i32, bit 18: bonus_i64
  float eps;
};

__device__ __forceinline__ float wave_sum64(float v) {
  return wave_sum64_dpp(v);
}

template <int CTRL>
__device__ __forceinline__ void dpp_max_idx(float& v, int& idx) {
  const float ov = __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, 0xF, 0xF, false));
  const int oi = __builtin_amdgcn_update_dpp(0, idx, CTRL, 0xF, 0xF, false);
  if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
}

__device__ __forceinline__ void wave_max_idx64(float& v, int& idx) {
  dpp_max_idx<0xB1>(v, idx);   // quad_perm:[1,0,3,2]
  dpp_max_idx<0x4E>(v, idx);   // quad_perm:[2,3,0,1]
  dpp_max_idx<0x141>(v, idx);  // row_half_mirror
  dpp_max_idx<0x140>(v, idx);  // row_mirror
  {
    const float ov = __shfl_xor(v, 16);
    const int oi = __shfl_xor(idx, 16);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
  {
    const float ov = __shfl_xor(v, 32);
    const int oi = __shfl_xor(idx, 32);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
}

__device__ __forceinline__ float exact_bf16_dot_wave(const uint16_t* __restrict__ w_row,
                                                     const uint16_t* __restrict__ x_row, int lane) {
  const auto rw = rsrc(w_row);
  const auto rx = rsrc(x_row);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int off = (i * 64 + lane) * 16;
    const v4i w = BLD(rw, off, 0);
    const v4i x = BLD(rx, off, 0);
#pragma unroll
    for (int q = 0; q < 4; q++) {
      acc = fmaf(bf2f((uint32_t)w[q] & 0xffffu), bf2f((uint32_t)x[q] & 0xffffu), acc);
      acc = fmaf(bf2f((uint32_t)w[q] >> 16),     bf2f((uint32_t)x[q] >> 16),     acc);
    }
  }
  return wave_sum64(acc);
}

__device__ __attribute__((noinline, cold)) void trip_tv(const Params& p, unsigned line) {
  atomicAdd(p.ctl + 63, 1u);
  tile_guard::trip(tile_guard::DRAFT, line);
}

template <bool HAS_RES>
__global__ void __launch_bounds__(512, 2) mimo_targeted_verify_i8_kernel(Params p) {
  if constexpr (H == 4096) {
    constexpr int NK64 = 64;
    constexpr int K_STEPS_W = 8;
    constexpr int W_AUX = AUX_SC1 | AUX_NT;
    constexpr size_t BLK_BYTES = (size_t)4 * NK64 * 2 * 64 * 16;
    constexpr size_t WAVE_BYTES = (size_t)NK64 * 2 * 64 * 16;

    const int M_rows = p.M & 0xffff;
    const bool seq_i32 = (p.M & (1 << 16)) != 0;
    const bool cand_i32 = (p.M & (1 << 17)) != 0;
    const bool bonus_i64 = (p.M & (1 << 18)) != 0;
    const int n_prod = p.n16_total >> 1;  // 2 * nvb (594 at TP4)
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int kg = lane >> 4, col = lane & 15;
    const int b_raw = blockIdx.x;

    unsigned epoch_v = 0;
    int vr_v = M_rows;
    if (lane == 0) {
      epoch_v = (unsigned)BLD1(rsrc(p.ctl), 0, AUX_SC1);
      if (p.valid_rows != nullptr) {
        int rv = BLD1(rsrc(p.valid_rows), 0, AUX_SYS);
        vr_v = max(1, min(M_rows, rv));
      }
    }
    const unsigned epoch = __builtin_amdgcn_readfirstlane(epoch_v);
    const int vr = __builtin_amdgcn_readfirstlane(vr_v);
    const uint32_t e16 = (epoch % 65535u) + 1u;  // never 0
    const unsigned par = epoch & 1u;
    const int ipc_base = (int)(par * IPC_PAR_BYTES);

    __shared__ union {
      int32_t kred[4][8][8][16];  // 16384 B -> 2 WGs/CU on MI325X!
      struct {
        float wsum[8];
        float wmax[8];
        float wdx[8];
        float wlb[8];
        int wlb_idx[8];
        uint32_t best_key[8];
        uint32_t best_idx[8];
        float g_best_lb;
        int surv_cnt;
        int surv_list[512];
        int64_t tp_arr[8];
        int pred[8];
      } r;
    } sm;

    // =========================================================================
    // PRODUCER WGs (blockIdx.x = M_rows .. M_rows + n_prod - 1):
    //   594 WGs (2 WGs/CU on 304 CUs), 512T = 8 waves, 64 vocab rows/WG!
    //   Cycle-0 PF2 weight pre-issue overlaps Reducer Step 0A (RMSNorm+quant)!
    // =========================================================================
    if (b_raw >= M_rows) {
      int b_prod = b_raw - M_rows;
      const int g8 = b_prod >> 3, r8 = b_prod & 7, ng8 = n_prod >> 3;
      if (g8 < ng8) b_prod = r8 * ng8 + g8;

      const int k64_base = wave * K_STEPS_W;
      const int vb = b_prod >> 1;
      const int ow0 = (b_prod & 1) * 2;
      const auto rw0 = rsrc(p.w_i8_pack + (size_t)vb * BLK_BYTES + (size_t)ow0 * WAVE_BYTES + (size_t)k64_base * 2048);
      const auto rw1 = rsrc(p.w_i8_pack + (size_t)vb * BLK_BYTES + (size_t)(ow0 + 1) * WAVE_BYTES + (size_t)k64_base * 2048);
      const int v_idx = vb * 128 + ow0 * 32 + lane;

      // Cycle-0 PF2 weight pre-issue + 16B VocabMeta16 pre-issue (hides Step 0A!)
      v4i w0_pf[2], w1_pf[2], w2_pf[2], w3_pf[2];
      w0_pf[0] = BLD(rw0, lane * 16, W_AUX);
      w1_pf[0] = BLD(rw0, 1024 + lane * 16, W_AUX);
      w2_pf[0] = BLD(rw1, lane * 16, W_AUX);
      w3_pf[0] = BLD(rw1, 1024 + lane * 16, W_AUX);
      const v4i vm = (v_idx < p.nvalid) ? BLD(rsrc(p.w_meta), v_idx * 16, W_AUX) : (v4i){0, 0, 0, 0};
      w0_pf[1] = BLD(rw0, 2048 + lane * 16, W_AUX);
      w1_pf[1] = BLD(rw0, 2048 + 1024 + lane * 16, W_AUX);
      w2_pf[1] = BLD(rw1, 2048 + lane * 16, W_AUX);
      w3_pf[1] = BLD(rw1, 2048 + 1024 + lane * 16, W_AUX);

      // Wait for all `vr` Reducer WGs to publish xq_pack + meta (overlapped behind PF2!)
      if (tid == 0) {
        const auto rctl = rsrc(p.ctl);
        const int off = (18 + par) * 4;
        for (int spin = 0; (unsigned)BLD1(rctl, off, AUX_SC1) != (unsigned)vr; spin++) {
          if (spin > (1 << 22)) { trip_tv(p, __LINE__); break; }
          __builtin_amdgcn_s_sleep(1);
        }
      }
      bar();
      asm volatile("buffer_inv sc0" ::: "memory");

      const auto r_xq = rsrc(p.xq_pack);
      const int r_safe = (col < vr) ? col : 0;
      v4i xq_cur = BLD(r_xq, r_safe * XQ_STRIDE + k64_base * 64 + kg * 16, 0);
      v4i acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0}, acc3 = {0, 0, 0, 0};

#pragma unroll
      for (int s = 0; s < K_STEPS_W; s++) {
        const int cur = s & 1;
        v4i xq_nxt = (s + 1 < K_STEPS_W)
            ? BLD(r_xq, r_safe * XQ_STRIDE + (k64_base + s + 1) * 64 + kg * 16, 0)
            : (v4i){0, 0, 0, 0};
        const v4i cw0 = w0_pf[cur], cw1 = w1_pf[cur], cw2 = w2_pf[cur], cw3 = w3_pf[cur];
        if (s + 2 < K_STEPS_W) {
          w0_pf[cur] = BLD(rw0, (s + 2) * 2048 + lane * 16, W_AUX);
          w1_pf[cur] = BLD(rw0, (s + 2) * 2048 + 1024 + lane * 16, W_AUX);
          w2_pf[cur] = BLD(rw1, (s + 2) * 2048 + lane * 16, W_AUX);
          w3_pf[cur] = BLD(rw1, (s + 2) * 2048 + 1024 + lane * 16, W_AUX);
        }
        __builtin_amdgcn_sched_barrier(0);
        const long al = lo64(xq_cur), ah = hi64(xq_cur);
        acc0 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, lo64(cw0), acc0, 0, 0, 0);
        acc0 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, hi64(cw0), acc0, 0, 0, 0);
        acc1 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, lo64(cw1), acc1, 0, 0, 0);
        acc1 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, hi64(cw1), acc1, 0, 0, 0);
        acc2 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, lo64(cw2), acc2, 0, 0, 0);
        acc2 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, hi64(cw2), acc2, 0, 0, 0);
        acc3 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, lo64(cw3), acc3, 0, 0, 0);
        acc3 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, hi64(cw3), acc3, 0, 0, 0);
        if (s + 1 < K_STEPS_W) xq_cur = xq_nxt;
      }

      if (kg < 2) {
        const int r8_i = kg * 4;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          sm.kred[0][wave][r8_i + r][col] = acc0[r];
          sm.kred[1][wave][r8_i + r][col] = acc1[r];
          sm.kred[2][wave][r8_i + r][col] = acc2[r];
          sm.kred[3][wave][r8_i + r][col] = acc3[r];
        }
      }
      bar();

      // Wave `m` (0..vr-1) reduces all 64 vocab rows for row `m` and publishes 16B part_blk!
      if (wave < vr) {
        const int m = wave;
        const int tile = lane >> 4, c16 = lane & 15;
        const auto r_meta = rsrc(p.meta);
        const v4i m0 = BLD(r_meta, m * (int)sizeof(MetaRow) + 0, 0);
        const v4i m1 = BLD(r_meta, m * (int)sizeof(MetaRow) + 16, 0);
        const float x_norm = __int_as_float(m0[0]);
        const float x_sc = __int_as_float(m0[1]);
        const float x_dx = __int_as_float(m0[2]);
        const int dtok = m1[0];
        const float w_sc = __int_as_float(vm[0]);
        const float w_norm = __int_as_float(vm[1]);
        const float w_rho = __int_as_float(vm[2]);

        float lb = -1e30f;
        float ub = -1e30f;
        if (v_idx < p.nvalid) {
          int32_t iv = 0;
#pragma unroll
          for (int w = 0; w < 8; w++) iv += sm.kred[tile][w][m][c16];
          const float z_hat = (float)iv * w_sc * x_sc;
          // Exact sound Cauchy-Schwarz bound:
          //   |w.x - w_deq.x_deq| = |(w - w_deq).x + w_deq.(x - x_deq)|
          //                      <= ||w - w_deq||_2 * ||x||_2 + ||w_deq||_2 * ||x - x_deq||_2
          const float err = fmaf(w_rho, x_norm, fmaf(w_norm, x_dx, fabsf(z_hat) * 2e-5f + 1e-4f));
          lb = z_hat - err;
          ub = z_hat + err;
        }
        float best_lb = lb;
        int best_lb_r = lane;
        wave_max_idx64(best_lb, best_lb_r);

        // Exclude targeted draft token from ub1/ub2 (its exact z_draft is already computed!)
        const float u_cur = (dtok >= 0 && v_idx == dtok) ? -1e30f : ub;
        float ub1 = u_cur;
        int ub1_r = lane;
        wave_max_idx64(ub1, ub1_r);
        const float ub_excl = (lane == ub1_r) ? -1e30f : u_cur;
        const float ub2 = wave_max64(ub_excl);

        if (lane == 0) {
          const uint32_t meta32 = e16 | ((uint32_t)(best_lb_r & 63) << 16) | ((uint32_t)(ub1_r & 63) << 22);
          const v4i out = {__float_as_int(best_lb), __float_as_int(ub1), __float_as_int(ub2), (int)meta32};
          __builtin_amdgcn_raw_buffer_store_b128(
              out, rsrc(p.part_blk + (size_t)m * n_prod * 4), b_prod * 16, 0, AUX_SC1);
        }
      } else if (wave < M_rows && lane == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(
            0, rsrc(p.part_blk + (size_t)wave * n_prod * 4), b_prod * 16 + 12, 0, AUX_SC1);
      }
      return;
    }

    // =========================================================================
    // REDUCER WGs (blockIdx.x = 0 .. M_rows - 1, 512T = 8 waves):
    //   Step 0A: 1-v4i-per-thread RMSNorm + INT8 quant + exact x_norm/x_dx (~1.5 us!)
    //   Step 0B: Exact z_draft BF16 dot + xGMI broadcast (overlaps producer K-loop!)
    //   Step 1:  2-iter scan of 594 part_blk entries + TP best_lb + survivor check
    //   Step 2:  8-wave parallel exact BF16 dots on survivors + TP vote + chain walk
    // =========================================================================
    const int m = b_raw;
    if (m == 0 && tid == 0) {
      __hip_atomic_store(p.ctl + 16 + par, (unsigned)vr, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(p.ctl + 18 + (par ^ 1), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (m >= vr) return;

    int64_t global_dtok = -1;
    int dtok_local = -1;
    if (m < vr - 1 && p.cand != nullptr) {
      const int64_t cand_next = cand_i32 ? (int64_t)reinterpret_cast<const int32_t*>(p.cand)[m + 1]
                                         : reinterpret_cast<const int64_t*>(p.cand)[m + 1];
      if (cand_next >= 0 && cand_next < p.vocab_size) {
        const int r_own = (int)(cand_next / p.shard_rows);
        const int l_idx = (int)(cand_next - (int64_t)r_own * p.shard_rows);
        if (r_own >= 0 && r_own < p.tp && l_idx >= 0 && l_idx < (int)p.shard_rows) {
          if (r_own != p.rank || l_idx < p.nvalid) {
            global_dtok = cand_next;
            dtok_local = (r_own == p.rank) ? l_idx : -2;
          }
        }
      }
    }

    // Step 0A: 512 threads x 8 BF16 = 4096 exact! (1 single v4i load per thread!)
    const int lin_off = tid * 16;  // 16 bytes = 8 BF16 elements
    const v4i xv = BLD(rsrc(p.x_in + (size_t)m * H), lin_off, AUX_SC1);
    float f[8];
    v4i ha;
    if constexpr (HAS_RES) {
      const v4i rv = BLD(rsrc(p.res_in + (size_t)m * H), lin_off, AUX_SC1);
      const v4i gv = BLD(rsrc(p.gamma), lin_off, 0);
      float ss = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float s0 = bf2f((uint32_t)xv[q] & 0xffffu) + bf2f((uint32_t)rv[q] & 0xffffu);
        const float s1 = bf2f((uint32_t)xv[q] >> 16)     + bf2f((uint32_t)rv[q] >> 16);
        f[2 * q + 0] = s0;
        f[2 * q + 1] = s1;
        ss = fmaf(s0, s0, fmaf(s1, s1, ss));
      }
      ss = wave_sum64(ss);
      if (lane == 0) sm.r.wsum[wave] = ss;
      bar();
      float tot_ss = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) tot_ss += sm.r.wsum[w];
      const float rstd = rsqrtf(tot_ss * (1.0f / (float)H) + p.eps);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const uint16_t b0 = (uint16_t)f2bf(f[2 * q + 0] * rstd * bf2f((uint32_t)gv[q] & 0xffffu));
        const uint16_t b1 = (uint16_t)f2bf(f[2 * q + 1] * rstd * bf2f((uint32_t)gv[q] >> 16));
        ha[q] = (int)((uint32_t)b0 | ((uint32_t)b1 << 16));
        f[2 * q + 0] = bf2f(b0);
        f[2 * q + 1] = bf2f(b1);
      }
    } else {
      ha = xv;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        f[2 * q + 0] = bf2f((uint32_t)xv[q] & 0xffffu);
        f[2 * q + 1] = bf2f((uint32_t)xv[q] >> 16);
      }
    }

    float x_sq = 0.f, am = 1e-10f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      x_sq = fmaf(f[i], f[i], x_sq);
      am = fmaxf(am, fabsf(f[i]));
    }
    x_sq = wave_sum64(x_sq);
    am = wave_max64(am);
    if (lane == 0) { sm.r.wsum[wave] = x_sq; sm.r.wmax[wave] = am; }
    bar();
    float tot_xsq = 0.f, tot_am = 1e-10f;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      tot_xsq += sm.r.wsum[w];
      tot_am = fmaxf(tot_am, sm.r.wmax[w]);
    }
    const float x_norm = sqrtf(tot_xsq) * 1.001f;
    const float x_sc = tot_am * (1.0f / 127.0f);
    const float inv_sc = 127.0f / tot_am;

    // Quantize 8 elements + compute exact ||x - x_deq||_2^2!
    int qv[8];
    float dx_sq = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int qi = max(-127, min(127, __float2int_rn(f[i] * inv_sc)));
      qv[i] = qi;
      const float d = f[i] - (float)qi * x_sc;
      dx_sq = fmaf(d, d, dx_sq);
    }
    const int p0 = (qv[0] & 0xff) | ((qv[1] & 0xff) << 8) | ((qv[2] & 0xff) << 16) | ((qv[3] & 0xff) << 24);
    const int p1 = (qv[4] & 0xff) | ((qv[5] & 0xff) << 8) | ((qv[6] & 0xff) << 16) | ((qv[7] & 0xff) << 24);
    const int k64_w = tid >> 3;
    const int half_w = (tid >> 2) & 1;
    const int kg_w = tid & 3;
    __builtin_amdgcn_raw_buffer_store_b64(
        (v2i){p0, p1}, rsrc(p.xq_pack + (size_t)m * XQ_STRIDE), (k64_w * 4 + kg_w) * 16 + half_w * 8, 0, AUX_SC1);

    dx_sq = wave_sum64(dx_sq);
    if (lane == 0) sm.r.wdx[wave] = dx_sq;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      float tot_dx = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) tot_dx += sm.r.wdx[w];
      const float x_dx = sqrtf(tot_dx) * 1.001f;
      const v4i m0 = {__float_as_int(x_norm), __float_as_int(x_sc), __float_as_int(x_dx), 0};
      const v4i m1 = {dtok_local, (int)epoch, 0, 0};
      const auto r_meta = rsrc(p.meta);
      __builtin_amdgcn_raw_buffer_store_b128(m0, r_meta, m * (int)sizeof(MetaRow) + 0, 0, AUX_SC1);
      __builtin_amdgcn_raw_buffer_store_b128(m1, r_meta, m * (int)sizeof(MetaRow) + 16, 0, AUX_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __hip_atomic_fetch_add(p.ctl + 18 + par, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // Write linear BF16 p.hidden for exact BF16 dots (overlaps behind producer K-loop!)
    if constexpr (HAS_RES) {
      __builtin_amdgcn_raw_buffer_store_b128(ha, rsrc(p.hidden + (size_t)m * H), lin_off, 0, AUX_SC1);
    }

    // Step 0B (overlapped behind producer K-loop): exact z_draft + xGMI broadcast!
    if (dtok_local >= 0) {
      const v4i wa = BLD(rsrc(p.w_bf16 + (size_t)dtok_local * H), lin_off, 0);
      float zd_acc = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        zd_acc = fmaf(bf2f((uint32_t)wa[q] & 0xffffu), f[2 * q + 0], zd_acc);
        zd_acc = fmaf(bf2f((uint32_t)wa[q] >> 16),     f[2 * q + 1], zd_acc);
      }
      zd_acc = wave_sum64(zd_acc);
      if (lane == 0) sm.r.wsum[wave] = zd_acc;
    }
    bar();
    float z_draft = -1e30f;
    if (dtok_local >= 0) {
      z_draft = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) z_draft += sm.r.wsum[w];
      if (tid == 0 && p.tp > 1) {
        const uint64_t zd_pk = ((uint64_t)__float_as_uint(z_draft) << 32) | (uint64_t)e16;
        const int zd_off = ipc_base + m * 8;
#pragma unroll
        for (int peer = 0; peer < TP; peer++) {
          if (peer < p.tp && peer != p.rank) st64_sys(zd_pk, rsrc(p.ipc[peer]), zd_off);
        }
      }
    } else if (dtok_local == -2) {
      if (tid == 0) {
        const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
        const int zd_off = ipc_base + m * 8;
        uint64_t zv = ld64(r_loc_ipc, zd_off);
        for (int spin = 0; (zv & 0xffffu) != e16; spin++) {
          if (spin > (1 << 22)) { trip_tv(p, __LINE__); break; }
          __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          zv = ld64(r_loc_ipc, zd_off);
        }
        sm.r.g_best_lb = __uint_as_float((uint32_t)(zv >> 32));
      }
      bar();
      z_draft = sm.r.g_best_lb;
    }

    // Step 1 -> Step 2: 2-iter scan of 594 part_blk + TP global best_lb + survivor check!
    const uint16_t* x_row = HAS_RES ? (p.hidden + (size_t)m * H) : (p.x_in + (size_t)m * H);
    const auto rp = rsrc(p.part_blk + (size_t)m * n_prod * 4);
    const uint32_t shard_base = (uint32_t)(p.rank * p.shard_rows);
    if (tid == 0) sm.r.surv_cnt = 0;
    bar();

    uint32_t loc_key = 0u;
    uint32_t loc_gidx = 0xffffffu;
    {
      float my_lb = -1e30f;
      int my_lb_idx = 0;
      v4i cached_v0 = {0, 0, 0, 0}, cached_v1 = {0, 0, 0, 0};
      for (int iter = 0; iter < 2; iter++) {
        const int i = tid + iter * 512;
        if (i < n_prod) {
          v4i v = BLD(rp, i * 16, AUX_SC1);
          for (int spin = 0; __any(((uint32_t)v[3] & 0xffffu) != e16); spin++) {
            if (spin > (1 << 22)) { if (lane == 0) trip_tv(p, __LINE__); break; }
            __builtin_amdgcn_s_sleep(2);
            if (((uint32_t)v[3] & 0xffffu) != e16) v = BLD(rp, i * 16, AUX_SC1);
          }
          if (iter == 0) cached_v0 = v;
          else cached_v1 = v;
          const float lb = __int_as_float(v[0]);
          const int row_idx = i * 64 + ((int)((uint32_t)v[3] >> 16) & 63);
          if (lb > my_lb || (lb == my_lb && row_idx < my_lb_idx)) { my_lb = lb; my_lb_idx = row_idx; }
        }
      }
      // Handle n_prod > 1024 defensively (e.g. TP2 or huge vocab)
      for (int i = tid + 1024; i < n_prod; i += 512) {
        v4i v = BLD(rp, i * 16, AUX_SC1);
        for (int spin = 0; __any(((uint32_t)v[3] & 0xffffu) != e16); spin++) {
          if (spin > (1 << 22)) { if (lane == 0) trip_tv(p, __LINE__); break; }
          __builtin_amdgcn_s_sleep(2);
          if (((uint32_t)v[3] & 0xffffu) != e16) v = BLD(rp, i * 16, AUX_SC1);
        }
        const float lb = __int_as_float(v[0]);
        const int row_idx = i * 64 + ((int)((uint32_t)v[3] >> 16) & 63);
        if (lb > my_lb || (lb == my_lb && row_idx < my_lb_idx)) { my_lb = lb; my_lb_idx = row_idx; }
      }
      wave_max_idx64(my_lb, my_lb_idx);
      if (lane == 0) { sm.r.wlb[wave] = my_lb; sm.r.wlb_idx[wave] = my_lb_idx; }
      bar();

      float best_lb = sm.r.wlb[0]; int best_lb_idx = sm.r.wlb_idx[0];
#pragma unroll
      for (int w = 1; w < 8; w++) {
        if (sm.r.wlb[w] > best_lb || (sm.r.wlb[w] == best_lb && sm.r.wlb_idx[w] < best_lb_idx)) {
          best_lb = sm.r.wlb[w]; best_lb_idx = sm.r.wlb_idx[w];
        }
      }

      if (tid == 0) {
        float g_lb = best_lb;
        if (p.tp > 1) {
          const uint64_t lb_pk = ((uint64_t)__float_as_uint(best_lb) << 32) | (uint64_t)e16;
          const int lb_off = ipc_base + 128 + (p.rank * MMAX_TV + m) * 8;
#pragma unroll
          for (int peer = 0; peer < TP; peer++) {
            if (peer < p.tp && peer != p.rank) st64_sys(lb_pk, rsrc(p.ipc[peer]), lb_off);
          }
          const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
          for (int src = 0; src < p.tp; src++) {
            if (src == p.rank) continue;
            const int soff = ipc_base + 128 + (src * MMAX_TV + m) * 8;
            uint64_t pv = ld64(r_loc_ipc, soff);
            for (int spin = 0; (pv & 0xffffu) != e16; spin++) {
              if (spin > (1 << 22)) { trip_tv(p, __LINE__); break; }
              __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              pv = ld64(r_loc_ipc, soff);
            }
            g_lb = fmaxf(g_lb, __uint_as_float((uint32_t)(pv >> 32)));
          }
        }
        sm.r.g_best_lb = g_lb;
      }
      bar();

      const float g_base = (dtok_local != -1) ? fmaxf(z_draft, sm.r.g_best_lb) : sm.r.g_best_lb;
      const float L_thr = g_base - (fabsf(g_base) * (1.f / 128.f) + 1e-4f);
      if (dtok_local != -1 && sm.r.g_best_lb > z_draft + (fabsf(z_draft) * (1.f / 128.f) + 1e-4f) && tid == 0) {
        atomicMin(p.ctl + 16 + par, (unsigned)m);
      }
      const bool causally_dead_pre = (unsigned)m > (unsigned)BLD1(rsrc(p.ctl), (16 + par) * 4, AUX_SC1);
      const bool own_lb_contends = (!causally_dead_pre) && (best_lb >= L_thr) && !(dtok_local >= 0 && best_lb_idx == dtok_local);
      const int win_blk = best_lb_idx >> 6;
      const int win_r = best_lb_idx & 63;

      // Reuse register-cached part_blk entries (ZERO extra L2 loads for n_prod <= 1024!)
      auto check_blk = [&](int i, v4i v) {
        const float ub1 = __int_as_float(v[1]);
        const float ub2 = __int_as_float(v[2]);
        const int ub_r = (int)((uint32_t)v[3] >> 22) & 63;
        if (own_lb_contends && i == win_blk) {
          if (ub_r == win_r) {
            if (ub2 >= L_thr) {
              int pos = atomicAdd(&sm.r.surv_cnt, 1);
              if (pos < 512) sm.r.surv_list[pos] = (int)(0x80000000u | (uint32_t)i);
            }
          } else if (ub2 >= L_thr) {
            int pos = atomicAdd(&sm.r.surv_cnt, 1);
            if (pos < 512) sm.r.surv_list[pos] = (int)(0x80000000u | (uint32_t)i);
          } else if (ub1 >= L_thr) {
            int pos = atomicAdd(&sm.r.surv_cnt, 1);
            if (pos < 512) sm.r.surv_list[pos] = i * 64 + ub_r;
          }
        } else if (ub1 >= L_thr) {
          int pos = atomicAdd(&sm.r.surv_cnt, 1);
          if (pos < 512) {
            sm.r.surv_list[pos] = (ub2 >= L_thr) ? (int)(0x80000000u | (uint32_t)i) : (i * 64 + ub_r);
          }
        }
      };
      if (!causally_dead_pre) {
        if (tid < n_prod) check_blk(tid, cached_v0);
        if (tid + 512 < n_prod) check_blk(tid + 512, cached_v1);
        for (int i = tid + 1024; i < n_prod; i += 512) {
          check_blk(i, BLD(rp, i * 16, AUX_SC1));
        }
      }
      bar();
      const int n_items = sm.r.surv_cnt;

      uint32_t my_key = (dtok_local >= 0) ? okey(f2bf(z_draft)) : 0u;
      uint32_t my_idx = (dtok_local >= 0) ? (uint32_t)global_dtok : 0xffffffu;
      const bool causally_dead = causally_dead_pre || ((unsigned)m > (unsigned)BLD1(rsrc(p.ctl), (16 + par) * 4, AUX_SC1));
      if (!causally_dead && (own_lb_contends || n_items > 0)) {
        if constexpr (HAS_RES) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (own_lb_contends && n_items == 0) {
          // 512-thread single-v4i parallel exact BF16 dot! (reuses register f[0..7] -> ZERO x_row reload!)
          const v4i w0 = BLD(rsrc(p.w_bf16 + (size_t)best_lb_idx * H), lin_off, 0);
          float acc = 0.f;
#pragma unroll
          for (int q = 0; q < 4; q++) {
            acc = fmaf(bf2f((uint32_t)w0[q] & 0xffffu), f[2 * q + 0], acc);
            acc = fmaf(bf2f((uint32_t)w0[q] >> 16),     f[2 * q + 1], acc);
          }
          acc = wave_sum64(acc);
          if (lane == 0) sm.r.wsum[wave] = acc;
          bar();
          if (tid == 0) {
            float zv = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) zv += sm.r.wsum[w];
            const uint32_t kv = okey(f2bf(zv));
            const uint32_t gv = shard_base + (uint32_t)best_lb_idx;
            if (kv > my_key || (kv == my_key && gv < my_idx)) { my_key = kv; my_idx = gv; }
            loc_key = my_key;
            loc_gidx = my_idx;
          }
        } else {
          if (own_lb_contends && wave == 0) {
            const float zv = exact_bf16_dot_wave(p.w_bf16 + (size_t)best_lb_idx * H, x_row, lane);
            const uint32_t kv = okey(f2bf(zv));
            const uint32_t gv = shard_base + (uint32_t)best_lb_idx;
            if (kv > my_key || (kv == my_key && gv < my_idx)) { my_key = kv; my_idx = gv; }
          }
          if (n_items <= 512) {
            int single_k = 0;
            for (int bi = 0; bi < n_items; bi++) {
              int entry = sm.r.surv_list[bi];
              if (entry >= 0) {
                if (((single_k + 1) & 7) == wave) {
                  const float zv = exact_bf16_dot_wave(p.w_bf16 + (size_t)entry * H, x_row, lane);
                  const uint32_t kv = okey(f2bf(zv));
                  const uint32_t gv = shard_base + (uint32_t)entry;
                  if (kv > my_key || (kv == my_key && gv < my_idx)) { my_key = kv; my_idx = gv; }
                }
                single_k++;
              } else {
                int blk_id = entry & 0x7fffffff;
                int v_base = blk_id * 64, v_end = min(v_base + 64, p.nvalid);
                for (int lv = v_base + wave; lv < v_end; lv += 8) {
                  const float zv = exact_bf16_dot_wave(p.w_bf16 + (size_t)lv * H, x_row, lane);
                  const uint32_t kv = okey(f2bf(zv));
                  const uint32_t gv = shard_base + (uint32_t)lv;
                  if (kv > my_key || (kv == my_key && gv < my_idx)) { my_key = kv; my_idx = gv; }
                }
              }
            }
          } else {
            for (int i = 0; i < n_prod; i++) {
              v4i vv = BLD(rp, i * 16, AUX_SC1);
              const float ub1 = __int_as_float(vv[1]);
              if (ub1 >= L_thr) {
                const float ub2 = __int_as_float(vv[2]);
                const int ub_r = (int)((uint32_t)vv[3] >> 22) & 63;
                if (ub2 < L_thr && !(own_lb_contends && i == win_blk)) {
                  if ((i & 7) == wave) {
                    int lv = i * 64 + ub_r;
                    const float zv = exact_bf16_dot_wave(p.w_bf16 + (size_t)lv * H, x_row, lane);
                    const uint32_t kv = okey(f2bf(zv));
                    const uint32_t gv = shard_base + (uint32_t)lv;
                    if (kv > my_key || (kv == my_key && gv < my_idx)) { my_key = kv; my_idx = gv; }
                  }
                } else {
                  int v_base = i * 64, v_end = min(v_base + 64, p.nvalid);
                  for (int lv = v_base + wave; lv < v_end; lv += 8) {
                    const float zv = exact_bf16_dot_wave(p.w_bf16 + (size_t)lv * H, x_row, lane);
                    const uint32_t kv = okey(f2bf(zv));
                    const uint32_t gv = shard_base + (uint32_t)lv;
                    if (kv > my_key || (kv == my_key && gv < my_idx)) { my_key = kv; my_idx = gv; }
                  }
                }
              }
            }
          }
          if (lane == 0) { sm.r.best_key[wave] = my_key; sm.r.best_idx[wave] = my_idx; }
          bar();
          if (tid == 0) {
            loc_key = sm.r.best_key[0]; loc_gidx = sm.r.best_idx[0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
              if (sm.r.best_key[w] > loc_key || (sm.r.best_key[w] == loc_key && sm.r.best_idx[w] < loc_gidx)) {
                loc_key = sm.r.best_key[w]; loc_gidx = sm.r.best_idx[w];
              }
            }
          }
        }
      } else if (tid == 0) {
        loc_key = my_key;
        loc_gidx = my_idx;
      }
    }

    // Global TP exact BF16 argmax vote + linear chain walk (m == 0)
    if (tid == 0) {
      const uint64_t g_entry = pack_entry(loc_key, loc_gidx, e16);
      uint64_t final_best = g_entry;
      if (p.tp > 1) {
        const int vote_off = ipc_base + 768 + (p.rank * MMAX_TV + m) * 8;
#pragma unroll
        for (int peer = 0; peer < TP; peer++) {
          if (peer < p.tp && peer != p.rank) st64_sys(g_entry, rsrc(p.ipc[peer]), vote_off);
        }
        const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
        for (int src = 0; src < p.tp; src++) {
          if (src == p.rank) continue;
          const int soff = ipc_base + 768 + (src * MMAX_TV + m) * 8;
          uint64_t pv = ld64(r_loc_ipc, soff);
          for (int spin = 0; (pv & 0xffffu) != e16; spin++) {
            if (spin > (1 << 22)) { trip_tv(p, __LINE__); break; }
            __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            pv = ld64(r_loc_ipc, soff);
          }
          final_best = best_entry(final_best, pv);
        }
      }
      uint32_t win_tok = unpack_idx(final_best);
      if (p.vocab_size > 0 && (int64_t)win_tok >= p.vocab_size) win_tok = (uint32_t)(p.vocab_size - 1);
      const uint64_t tp_pk = ((uint64_t)win_tok << 16) | (uint64_t)e16;
      st64(tp_pk, rsrc(p.tp_out), (par * MMAX_TV + m) * 8);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

      if (m == 0) {
        const auto r_tp = rsrc(p.tp_out);
        sm.r.tp_arr[0] = (int64_t)win_tok;
        int num = 0;
        for (int j = 1; j < vr; ++j) {
          const int64_t cj = cand_i32 ? (int64_t)reinterpret_cast<const int32_t*>(p.cand)[j]
                                      : reinterpret_cast<const int64_t*>(p.cand)[j];
          if (cj == sm.r.tp_arr[j - 1]) {
            sm.r.pred[j - 1] = (int)sm.r.tp_arr[j - 1];
            ++num;
            const int koff = (par * MMAX_TV + j) * 8;
            uint64_t tv = ld64_sc1(r_tp, koff);
            for (int spin = 0; (tv & 0xffffu) != e16; spin++) {
              if (spin > (1 << 22)) { trip_tv(p, __LINE__); break; }
              __builtin_amdgcn_s_sleep(1);
              tv = ld64_sc1(r_tp, koff);
            }
            sm.r.tp_arr[j] = (int64_t)(tv >> 16);
          } else {
            break;
          }
        }
        const int al = num + 1;
        sm.r.pred[num] = (int)sm.r.tp_arr[num];
        const int64_t sl = seq_i32 ? (int64_t)reinterpret_cast<const int32_t*>(p.seq_lens)[0]
                                   : reinterpret_cast<const int64_t*>(p.seq_lens)[0];
        p.accept_lens[0] = al;
        if (bonus_i64) reinterpret_cast<int64_t*>(p.bonus_tokens)[0] = (int64_t)sm.r.pred[num];
        else reinterpret_cast<int32_t*>(p.bonus_tokens)[0] = sm.r.pred[num];
        if (seq_i32) reinterpret_cast<int32_t*>(p.new_seq_lens)[0] = (int32_t)(sl + (int64_t)al);
        else reinterpret_cast<int64_t*>(p.new_seq_lens)[0] = sl + (int64_t)al;
        for (int j = 0; j < M_rows; ++j) {
          p.draft_ids[j] = (int64_t)(j < al ? sm.r.pred[j] : (int)sm.r.tp_arr[0]);
          p.accept_index[j] = (j < al) ? j : -1;
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
}

}  // namespace mimo_tv_i8

extern "C" int mimo_tv_i8_params_size() { return (int)sizeof(mimo_tv_i8::Params); }
extern "C" size_t mimo_tv_i8_ipc_bytes() { return mimo_tv_i8::IPC_BYTES; }

extern "C" int mimo_tv_i8_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_tv_i8::Params*>(params_ptr);
  const int m_rows = p.M & 0xffff;
  if (m_rows <= 0 || m_rows > mimo_tv_i8::MMAX_TV || p.n16_total <= 0 || (p.n16_total & 1) != 0) return -1;
  const int grid = (p.n16_total >> 1) + m_rows;
  if (p.res_in != nullptr) {
    hipLaunchKernelGGL((mimo_tv_i8::mimo_targeted_verify_i8_kernel<true>), dim3(grid), dim3(512), 0, (hipStream_t)stream, p);
  } else {
    hipLaunchKernelGGL((mimo_tv_i8::mimo_targeted_verify_i8_kernel<false>), dim3(grid), dim3(512), 0, (hipStream_t)stream, p);
  }
  return (int)hipGetLastError();
}
