// SPDX-License-Identifier: Apache-2.0
// 2-stage Block-128 Quantized xGMI Reduce-Scatter + All-Gather All-Reduce for large prefill tensors
// on gfx942 (MI325X, 304 CUs, TP4 / TP8).
//
// Cuts unidirectional xGMI wire traffic in HALF compared to BF16 RCCL All-Reduce:
//   - INT8 mode  (mode == 0, default): 1 byte/elem + FP32 blk128 scale (1.03125 B/elem -> ~49.7 MB vs 96.4 MB @ M=7845, H=4096)
//   - INT10 mode (mode == 1):          1.25 bytes/elem (hi8 b128 + lo2 b32) + FP32 blk128 scale (1.28125 B/elem -> ~2.5e-3 L2 rel_err)
//   - FP8 mode   (mode == 2):          1 byte/elem FP8 E4M3FNUZ + FP32 blk128 scale (1.03125 B/elem, native cvt_pk_fp8_f32 / cvt_pk_f32_fp8)
//   - Optional fused residual add + RMSNorm in Stage 2B (zero extra HBM passes for 2D [M, H] tensors with H % 128 == 0).
//
// Critical CDNA3 invariants:
//   - Uniform buffer resource descriptors rsrc(p.ipc[peer]) across every wave (never lane-varying).
//   - 128-bit coalesced A_SYS (aux=17) stores/loads across xGMI; A_SC1 (aux=16) for local LLC.
//   - Zero buffer_wbl2: LLC-scoped global_atomic_add ... off sc0 sc1 for last-WG epoch advance.
//   - 2-parity double-buffering with separate RS and AG banks (zero cross-stage or cross-call race).
//   - No VGPR spills or private scratch on gfx942. Production routes 0/1 also have no scalar spills.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_tp.cuh"
#include "megakernel_tile_guard.cuh"
#define LAMINAR_DSV41_MHC_DEVICE
#include "../../../../include/laminar/models/deepseek_v41/dsv41_gpu_ops.hpp"

namespace mimo_prefill_ar {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "mimo_prefill_ar requires TP4 or TP8");

constexpr int MAX_ELEMS = 8192 * 4096;                   // 33,554,432 elements (max prefill M=8192, H=4096)
constexpr int BLK = 128;                                 // Block-128 quantization granularity
constexpr int MAX_SLICE_ELEMS = MAX_ELEMS / TP;          // 8,388,608 (TP4) or 4,194,304 (TP8)
constexpr int MAX_SLICE_BLKS = MAX_SLICE_ELEMS / BLK;    // 65,536 (TP4) or 32,768 (TP8)
constexpr int MAX_TILES = 304;                           // 304 CUs on MI325X
constexpr int TILE_WGS_DEFAULT = 304;
constexpr int THREADS = 256;                             // 4 waves/WG = 32 blk128/iter = 4096 elems/iter

enum { A_SC1 = 16, A_SYS = 17 };

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float f32x2 __attribute__((ext_vector_type(2)));

constexpr size_t align256(size_t x) { return (x + 255ull) & ~255ull; }

// Per peer slot layout (within one parity bank, one stage):
//   [0 .. Q_OFF+Q_BYTES)       : int8 payload (or hi8 for INT10), MAX_SLICE_ELEMS bytes
//   [SC_OFF .. SC_OFF+SC_BYTES): float32 blk128 scales, MAX_SLICE_BLKS * 4 bytes
//   [LO2_OFF .. LO2_OFF+LO2)   : optional INT10 2-bit LSBs (1 u32 per 16 elems), MAX_SLICE_ELEMS / 4 bytes
//   [FLG_OFF .. FLG_OFF+FLG)   : per-tile 64B-padded flags, MAX_TILES * 64 bytes
constexpr size_t Q_BYTES = align256((size_t)MAX_SLICE_ELEMS);
constexpr size_t SC_OFF = Q_BYTES;
constexpr size_t SC_BYTES = align256((size_t)MAX_SLICE_BLKS * sizeof(float));
constexpr size_t LO2_OFF = SC_OFF + SC_BYTES;
constexpr size_t LO2_BYTES = align256((size_t)(MAX_SLICE_ELEMS / 4));
constexpr size_t FLG_OFF = LO2_OFF + LO2_BYTES;
constexpr size_t FLG_BYTES = align256((size_t)MAX_TILES * 64ull);

constexpr size_t PEER_STRIDE = FLG_OFF + FLG_BYTES;      // ~10.77 MB (TP4) or ~5.39 MB (TP8)
constexpr size_t STAGE_BYTES = (size_t)TP * PEER_STRIDE; // ~43.07 MB (TP4) or ~43.15 MB (TP8)
constexpr size_t BANK_BYTES = 2ull * STAGE_BYTES;        // RS bank + AG bank
constexpr size_t IPC_BYTES = 2ull * BANK_BYTES;          // 2 parity banks (~172 MB total, <0.07% of 256 GB)

struct Params {
  uint8_t* ipc[TP];          // Per-rank HIP IPC base pointers (rank's own allocation at ipc[rank])
  const uint16_t* x;         // Input BF16 tensor [numel]
  uint16_t* out;             // Output BF16 tensor [numel] (or out_norm when fused_norm != 0; may alias x)
  const uint16_t* resid;     // Optional input residual BF16 [M, H] (nullptr = disabled)
  uint16_t* out_resid;       // Optional output residual BF16 [M, H] (may alias resid; nullptr -> write to resid if resid!=null)
  const uint16_t* gamma;     // Optional RMSNorm weight BF16 [H] (nullptr = no RMSNorm)
  unsigned* ctl;             // [64]: epoch, completion count, AID owners [4..7], RS/AG cursors [8..23], guard [63]
  int rank;                  // This rank [0..tp-1]
  int tp;                    // Runtime TP degree (== TP)
  int numel;                 // Total BF16 elements (must be divisible by 128, <= MAX_ELEMS)
  int mode;                  // 0 = INT8 blk128, 1 = INT10 blk128, 2 = FP8 E4M3FNUZ blk128
  int grid_wgs;              // Launch grid size [1..MAX_TILES] (0 -> default TILE_WGS_DEFAULT)
  int hidden;                // Row hidden size H (must be > 0, H % 128 == 0, numel % H == 0 when fused_op != 0)
  float eps;                 // RMSNorm epsilon
  int fused_op;              // 0 = plain AR, 1 = AR + add_residual, 2 = AR + add_residual + rmsnorm,
                             // 3 = AR + (opt resid) + rmsnorm + per-row FP8 (opt BF16 out if out!=null),
                             // 4 = AR + add_residual + rmsnorm + BF16 out + blk128 FP8-eo (out_fp8=xq_eo, out_fp8_s=xs_eo)
  int in_is_f16_x4;          // 0: BF16; 1: consume and clear quarter-scaled FP16; 2 (DSV41 mHC): read-only FP32.
  void* out_fp8;             // fused_op==3: uint8_t[M, H] per-row FP8; fused_op==4: uint32_t[M, H/128, 32] blk128 FP8-eo
  float* out_fp8_s;          // fused_op==3: float[M] per-row scales;   fused_op==4: float[M, H/128] blk128 scales
  int routing_mode;          // 0 = uniform; 1 = AID-first RS; 2 = experimental link-local RS + staged AG
  int xcc_peer_map[8];       // Physical XCC -> remote peer rank (-1 = local AID)
};
static_assert(sizeof(Params) == (TP == 4 ? 176 : 208), "PrefillArParams size mismatch");

using MhcParams = laminar::dsv41::ops::Dsv41PrefillArMhcParams<Params>;
static_assert(sizeof(MhcParams) == sizeof(Params) + 72);
namespace mhc = laminar::dsv41::ops::mhc_device;

__device__ __forceinline__ int rs_cursor_base(unsigned ep) { return 16 + (ep & 1u) * TP; }
__device__ __forceinline__ int ag_cursor_base(unsigned ep) { return rs_cursor_base(ep) + 2 * TP; }

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}

#define BLD4(r, off, aux) __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD1(r, off, aux) __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))
#define BST4(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b128((v), (r), (off), 0, (aux))
#define BST1(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b32((v), (r), (off), 0, (aux))

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }

__device__ __forceinline__ uint32_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}

__device__ __forceinline__ void bar() {
  asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory");
}

// The first two quad-permutations replicate the reduction of lanes [0:3],
// [4:7], ... . Half-row mirror then exchanges those quad reductions.
template <int CTRL>
__device__ __forceinline__ float dpp(float v) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 15, 15, false));
}
__device__ __forceinline__ float dpp_max8_f(float v) {
  v = fmaxf(v, dpp<0xb1>(v));
  v = fmaxf(v, dpp<0x4e>(v));
  v = fmaxf(v, dpp<0x141>(v));
  return v;
}

__device__ __forceinline__ float i8_b0(int w) {
  float f;
  asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0" : "=v"(f) : "v"(w));
  return f;
}
__device__ __forceinline__ float i8_b1(int w) {
  float f;
  asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1" : "=v"(f) : "v"(w));
  return f;
}
__device__ __forceinline__ float i8_b2(int w) {
  float f;
  asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2" : "=v"(f) : "v"(w));
  return f;
}
__device__ __forceinline__ float i8_b3(int w) {
  float f;
  asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3" : "=v"(f) : "v"(w));
  return f;
}
__device__ __forceinline__ int pack4_i8(float f0, float f1, float f2, float f3) {
  int i0 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f0)));
  int i1 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f1)));
  int i2 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f2)));
  int i3 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f3)));
  return (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
}

__device__ __forceinline__ int pack4_fp8(float f0, float f1, float f2, float f3) {
  int lo = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, lo, true);
}

__device__ __forceinline__ float warp_sum64_f(float v) {
  v += dpp<0xb1>(v);
  v += dpp<0x4e>(v);
  v += dpp<0x141>(v);
  v += dpp<0x140>(v);
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
}

__device__ __forceinline__ float warp_max64_f(float v) {
  v = dpp_max8_f(v);
  v = fmaxf(v, dpp<0x140>(v));
  v = fmaxf(v, __shfl_xor(v, 16));
  v = fmaxf(v, __shfl_xor(v, 32));
  return v;
}

// LLC-scoped atomic fetch_add (+1) returning old value with ZERO buffer_wbl2.
__device__ __forceinline__ unsigned atomic_inc_llc(unsigned* ptr) {
  unsigned old;
  unsigned one = 1u;
  asm volatile("global_atomic_add %0, %1, %2, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
               : "=v"(old)
               : "v"(ptr), "v"(one)
               : "memory");
  return old;
}

__device__ __forceinline__ void record_trip(const Params& p, unsigned line) {
  atomicAdd(p.ctl + 63, 1u);
  tile_guard::trip(tile_guard::XGPU, line);
}

__device__ __attribute__((noinline, cold)) void trip(const Params& p, unsigned line) {
  record_trip(p, line);
}

// Partition total_blks cleanly across TP ranks (supports non-multiple-of-TP block counts!).
__device__ __forceinline__ void rank_slice(int total_blks, int tp, int r, int& start_blk, int& n_blks) {
  const int base = total_blks / tp;
  const int rem = total_blks - base * tp;
  n_blks = base + (r < rem ? 1 : 0);
  start_blk = r * base + (r < rem ? r : rem);
}

// Partition a slice's n_blks across n_wgs tiles.
__device__ __forceinline__ void wg_chunk(int n_blks, int n_wgs, int wg, int& b_beg, int& b_end) {
  const int per = (n_blks + n_wgs - 1) / n_wgs;
  b_beg = wg * per;
  b_end = b_beg + per;
  if (b_beg > n_blks) b_beg = n_blks;
  if (b_end > n_blks) b_end = n_blks;
}

// Quantize 16 floats held by one lane (within an 8-lane blk128 group) and write to peer slot.
// MODE: 0 = INT8, 1 = INT10, 2 = FP8 E4M3FNUZ
// Uses a SINGLE rsrc(dst_slot) with byte offsets SC_OFF / LO2_OFF to minimize SGPR pressure!
template <int MODE>
__device__ __forceinline__ void quant_and_store_16(
    const float v[16],
    __amdgpu_buffer_rsrc_t r_dst,
    int loc_blk,
    int lane8) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    am = fmaxf(am, fabsf(v[i]));
  }
  am = dpp_max8_f(am);
  const float am_safe = fmaxf(am, 1e-30f);

  if constexpr (MODE == 0) {
    const float sc = am_safe * (1.f / 127.f);
    const float inv = 127.f / am_safe;
    v4i pk;
    pk.x = pack4_i8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    pk.y = pack4_i8(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    pk.z = pack4_i8(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    pk.w = pack4_i8(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    BST4(pk, r_dst, loc_blk * 128 + lane8 * 16, A_SYS);
    if (lane8 == 0) {
      BST1(__float_as_int(sc), r_dst, (int)SC_OFF + loc_blk * 4, A_SYS);
    }
  } else if constexpr (MODE == 2) {
    const float sc = am_safe * (1.f / 240.f);
    const float inv = 240.f / am_safe;
    v4i pk;
    pk.x = pack4_fp8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    pk.y = pack4_fp8(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    pk.z = pack4_fp8(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    pk.w = pack4_fp8(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    BST4(pk, r_dst, loc_blk * 128 + lane8 * 16, A_SYS);
    if (lane8 == 0) {
      BST1(__float_as_int(sc), r_dst, (int)SC_OFF + loc_blk * 4, A_SYS);
    }
  } else {
    const float sc = am_safe * (1.f / 511.f);
    const float inv = 511.f / am_safe;
    uint32_t hi_w[4] = {0u, 0u, 0u, 0u};
    uint32_t lo_w = 0u;
#pragma unroll
    for (int i = 0; i < 16; i++) {
      int q = __float2int_rn(fminf(511.f, fmaxf(-511.f, v[i] * inv)));
      uint32_t u = (uint32_t)(q + 512);  // [1..1023]
      hi_w[i >> 2] |= ((u >> 2) & 0xffu) << ((i & 3) * 8);
      lo_w |= (u & 3u) << (i * 2);
    }
    v4i pk = {(int)hi_w[0], (int)hi_w[1], (int)hi_w[2], (int)hi_w[3]};
    BST4(pk, r_dst, loc_blk * 128 + lane8 * 16, A_SYS);
    BST1((int)lo_w, r_dst, (int)LO2_OFF + loc_blk * 32 + lane8 * 4, A_SYS);
    if (lane8 == 0) {
      BST1(__float_as_int(sc), r_dst, (int)SC_OFF + loc_blk * 4, A_SYS);
    }
  }
}

// Quantize 16 floats once and broadcast the packed values to ALL remote peers (p != rank).
// Avoids recomputing amax/quantization TP-1 times in Stage 2 (AG)!
template <int MODE>
__device__ __forceinline__ void quant_pack_16(
    const float v[16],
    v4i& pk_out,
    int& lo_out,
    float& sc_out) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    am = fmaxf(am, fabsf(v[i]));
  }
  am = dpp_max8_f(am);
  const float am_safe = fmaxf(am, 1e-30f);

  if constexpr (MODE == 0) {
    sc_out = am_safe * (1.f / 127.f);
    const float inv = 127.f / am_safe;
    pk_out.x = pack4_i8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    pk_out.y = pack4_i8(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    pk_out.z = pack4_i8(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    pk_out.w = pack4_i8(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    lo_out = 0;
  } else if constexpr (MODE == 2) {
    sc_out = am_safe * (1.f / 240.f);
    const float inv = 240.f / am_safe;
    pk_out.x = pack4_fp8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    pk_out.y = pack4_fp8(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    pk_out.z = pack4_fp8(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    pk_out.w = pack4_fp8(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    lo_out = 0;
  } else {
    sc_out = am_safe * (1.f / 511.f);
    const float inv = 511.f / am_safe;
    uint32_t hi_w[4] = {0u, 0u, 0u, 0u};
    uint32_t lo_w = 0u;
#pragma unroll
    for (int i = 0; i < 16; i++) {
      int q = __float2int_rn(fminf(511.f, fmaxf(-511.f, v[i] * inv)));
      uint32_t u = (uint32_t)(q + 512);
      hi_w[i >> 2] |= ((u >> 2) & 0xffu) << ((i & 3) * 8);
      lo_w |= (u & 3u) << (i * 2);
    }
    pk_out = {(int)hi_w[0], (int)hi_w[1], (int)hi_w[2], (int)hi_w[3]};
    lo_out = (int)lo_w;
  }
}

// Dequantize 16 elements from a remote peer slot using a SINGLE rsrc(src_slot).
template <int MODE, bool ADD>
__device__ __forceinline__ void dequant_16(
    float acc[16],
    __amdgpu_buffer_rsrc_t r_src,
    int loc_blk,
    int lane8) {
  const v4i pk = BLD4(r_src, loc_blk * 128 + lane8 * 16, A_SYS);
  const float sc = __int_as_float(BLD1(r_src, (int)SC_OFF + loc_blk * 4, A_SYS));

  if constexpr (MODE == 0) {
    if constexpr (ADD) {
      acc[0]  += i8_b0(pk.x) * sc; acc[1]  += i8_b1(pk.x) * sc;
      acc[2]  += i8_b2(pk.x) * sc; acc[3]  += i8_b3(pk.x) * sc;
      acc[4]  += i8_b0(pk.y) * sc; acc[5]  += i8_b1(pk.y) * sc;
      acc[6]  += i8_b2(pk.y) * sc; acc[7]  += i8_b3(pk.y) * sc;
      acc[8]  += i8_b0(pk.z) * sc; acc[9]  += i8_b1(pk.z) * sc;
      acc[10] += i8_b2(pk.z) * sc; acc[11] += i8_b3(pk.z) * sc;
      acc[12] += i8_b0(pk.w) * sc; acc[13] += i8_b1(pk.w) * sc;
      acc[14] += i8_b2(pk.w) * sc; acc[15] += i8_b3(pk.w) * sc;
    } else {
      acc[0]  = i8_b0(pk.x) * sc; acc[1]  = i8_b1(pk.x) * sc;
      acc[2]  = i8_b2(pk.x) * sc; acc[3]  = i8_b3(pk.x) * sc;
      acc[4]  = i8_b0(pk.y) * sc; acc[5]  = i8_b1(pk.y) * sc;
      acc[6]  = i8_b2(pk.y) * sc; acc[7]  = i8_b3(pk.y) * sc;
      acc[8]  = i8_b0(pk.z) * sc; acc[9]  = i8_b1(pk.z) * sc;
      acc[10] = i8_b2(pk.z) * sc; acc[11] = i8_b3(pk.z) * sc;
      acc[12] = i8_b0(pk.w) * sc; acc[13] = i8_b1(pk.w) * sc;
      acc[14] = i8_b2(pk.w) * sc; acc[15] = i8_b3(pk.w) * sc;
    }
  } else if constexpr (MODE == 2) {
    const uint32_t w0 = (uint32_t)pk.x;
    const uint32_t w1 = (uint32_t)pk.y;
    const uint32_t w2 = (uint32_t)pk.z;
    const uint32_t w3 = (uint32_t)pk.w;
    const f32x2 p0l = __builtin_amdgcn_cvt_pk_f32_fp8(w0, false);
    const f32x2 p0h = __builtin_amdgcn_cvt_pk_f32_fp8(w0, true);
    const f32x2 p1l = __builtin_amdgcn_cvt_pk_f32_fp8(w1, false);
    const f32x2 p1h = __builtin_amdgcn_cvt_pk_f32_fp8(w1, true);
    const f32x2 p2l = __builtin_amdgcn_cvt_pk_f32_fp8(w2, false);
    const f32x2 p2h = __builtin_amdgcn_cvt_pk_f32_fp8(w2, true);
    const f32x2 p3l = __builtin_amdgcn_cvt_pk_f32_fp8(w3, false);
    const f32x2 p3h = __builtin_amdgcn_cvt_pk_f32_fp8(w3, true);
    if constexpr (ADD) {
      acc[0]  += p0l[0] * sc; acc[1]  += p0l[1] * sc;
      acc[2]  += p0h[0] * sc; acc[3]  += p0h[1] * sc;
      acc[4]  += p1l[0] * sc; acc[5]  += p1l[1] * sc;
      acc[6]  += p1h[0] * sc; acc[7]  += p1h[1] * sc;
      acc[8]  += p2l[0] * sc; acc[9]  += p2l[1] * sc;
      acc[10] += p2h[0] * sc; acc[11] += p2h[1] * sc;
      acc[12] += p3l[0] * sc; acc[13] += p3l[1] * sc;
      acc[14] += p3h[0] * sc; acc[15] += p3h[1] * sc;
    } else {
      acc[0]  = p0l[0] * sc; acc[1]  = p0l[1] * sc;
      acc[2]  = p0h[0] * sc; acc[3]  = p0h[1] * sc;
      acc[4]  = p1l[0] * sc; acc[5]  = p1l[1] * sc;
      acc[6]  = p1h[0] * sc; acc[7]  = p1h[1] * sc;
      acc[8]  = p2l[0] * sc; acc[9]  = p2l[1] * sc;
      acc[10] = p2h[0] * sc; acc[11] = p2h[1] * sc;
      acc[12] = p3l[0] * sc; acc[13] = p3l[1] * sc;
      acc[14] = p3h[0] * sc; acc[15] = p3h[1] * sc;
    }
  } else {
    const uint32_t lo_w = (uint32_t)BLD1(r_src, (int)LO2_OFF + loc_blk * 32 + lane8 * 4, A_SYS);
    const uint32_t hw[4] = {(uint32_t)pk.x, (uint32_t)pk.y, (uint32_t)pk.z, (uint32_t)pk.w};
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const uint32_t h = (hw[i >> 2] >> ((i & 3) * 8)) & 0xffu;
      const uint32_t l = (lo_w >> (i * 2)) & 3u;
      const float val = (float)((int)((h << 2) | l) - 512) * sc;
      if constexpr (ADD) acc[i] += val;
      else acc[i] = val;
    }
  }
}

typedef _Float16 v2h __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void load_bf16_16(const uint16_t* base, size_t elem_off, float v[16]) {
  const v4i p0 = *reinterpret_cast<const v4i*>(base + elem_off);
  const v4i p1 = *reinterpret_cast<const v4i*>(base + elem_off + 8);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    v[2 * i]     = bf2f((uint32_t)p0[i] & 0xffffu);
    v[2 * i + 1] = bf2f((uint32_t)p0[i] >> 16);
    v[8 + 2 * i]     = bf2f((uint32_t)p1[i] & 0xffffu);
    v[8 + 2 * i + 1] = bf2f((uint32_t)p1[i] >> 16);
  }
}

template<bool MHC = false>
__device__ __forceinline__ void load_input_16(const uint16_t* base, size_t elem_off, float v[16], int is_f16_x4) {
  if constexpr (MHC) {
    if (is_f16_x4 == 2) {
      const auto* x = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + elem_off);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 q = x[i];
        v[4*i] = q.x; v[4*i+1] = q.y; v[4*i+2] = q.z; v[4*i+3] = q.w;
      }
      return;
    }
  }
  const v4i p0 = *reinterpret_cast<const v4i*>(base + elem_off);
  const v4i p1 = *reinterpret_cast<const v4i*>(base + elem_off + 8);
  if (is_f16_x4) {
    const v4i z = {0, 0, 0, 0};
    // V17 accumulators are rank-local. No system-scope store or per-store wait.
    asm volatile("global_store_dwordx4 %0, %1, off sc0\n\t"
                 "global_store_dwordx4 %0, %1, off offset:16 sc0"
                 :: "v"(base + elem_off), "v"(z) : "memory");
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const v2h h0 = __builtin_bit_cast(v2h, (uint32_t)p0[i]);
      const v2h h1 = __builtin_bit_cast(v2h, (uint32_t)p1[i]);
      v[2 * i]         = (float)h0[0] * 4.f;
      v[2 * i + 1]     = (float)h0[1] * 4.f;
      v[8 + 2 * i]     = (float)h1[0] * 4.f;
      v[8 + 2 * i + 1] = (float)h1[1] * 4.f;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      v[2 * i]     = bf2f((uint32_t)p0[i] & 0xffffu);
      v[2 * i + 1] = bf2f((uint32_t)p0[i] >> 16);
      v[8 + 2 * i]     = bf2f((uint32_t)p1[i] & 0xffffu);
      v[8 + 2 * i + 1] = bf2f((uint32_t)p1[i] >> 16);
    }
  }
}
__device__ __forceinline__ void store_bf16_16(uint16_t* base, size_t elem_off, const float v[16]) {
  v4i p0, p1;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    p0[i] = (int)(f2bf(v[2 * i]) | (f2bf(v[2 * i + 1]) << 16));
    p1[i] = (int)(f2bf(v[8 + 2 * i]) | (f2bf(v[8 + 2 * i + 1]) << 16));
  }
  *reinterpret_cast<v4i*>(base + elem_off) = p0;
  *reinterpret_cast<v4i*>(base + elem_off + 8) = p1;
}

// The monolithic TP8 mHC fallback would otherwise reserve an 80-byte
// private call frame even when the timeout is never taken.
template<bool INLINE_GUARD = false>
__device__ __forceinline__ void poll_peer_flag(
    const Params& p,
    __amdgpu_buffer_rsrc_t r_flg,
    int flg_off,
    unsigned ep,
    unsigned line) {
  unsigned f = (unsigned)BLD1(r_flg, flg_off, A_SYS);
  for (int spin = 0; f != ep; spin++) {
    if (spin > (1 << 23)) {
      if constexpr (INLINE_GUARD) record_trip(p, line);
      else trip(p, line);
      break;
    }
    asm volatile("" ::: "memory");
    if (spin >= 4096) __builtin_amdgcn_s_sleep(16);
    else if (spin >= 256) __builtin_amdgcn_s_sleep(1);
    f = (unsigned)BLD1(r_flg, flg_off, A_SYS);
  }
}

// ============================================================================
// Row-aligned Partitioning Helpers for Fused Add-Residual / RMSNorm
// ============================================================================
// When fused_op == 2 (add_residual + rmsnorm), every row of length H (H % 128 == 0)
// is owned wholly by ONE rank and ONE WG, so all 256 threads cooperate on one row
// at a time (each thread holds 16 elements for H=4096, or loops for larger H)
// with ZERO cross-WG synchronization for RMSNorm!
// For non-4096 H (any H % 128 == 0, e.g. 2048/4096/5120/8192), rows are still
// partitioned cleanly across ranks and WGs.

// Apply fused residual add + RMSNorm on one row of length H == 4096.
// `g0`/`g1` hold the thread's 16 BF16 gamma weights (8 VGPRs total, hoisted once per WG!).
// Uses 1 LDS cross-wave reduction (4 floats) and writes both out_resid and out_norm in 1 pass.
template <int FUSED>
__device__ __forceinline__ void fused_rmsnorm_row_4096(
    float v[16],
    const uint16_t* __restrict__ resid,
    uint16_t* __restrict__ out_resid,
    const v4i& g0,
    const v4i& g1,
    uint16_t* __restrict__ out_norm,
    void* __restrict__ out_fp8,
    float* __restrict__ out_fp8_s,
    size_t row_idx,
    int tid,
    float eps,
    float* smem_slot,
    float* smem_am_slot) {
  const size_t row_base_elem = row_idx * 4096ull;
  const size_t elem_off = row_base_elem + (size_t)tid * 16ull;
  float ss = 0.f;
  v4i o0, o1;
  if (resid != nullptr) {
    const v4i r0 = *reinterpret_cast<const v4i*>(resid + elem_off);
    const v4i r1 = *reinterpret_cast<const v4i*>(resid + elem_off + 8);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float a0 = v[2 * i] + bf2f((uint32_t)r0[i] & 0xffffu);
      const float a1 = v[2 * i + 1] + bf2f((uint32_t)r0[i] >> 16);
      v[2 * i] = a0;
      v[2 * i + 1] = a1;
      ss += a0 * a0 + a1 * a1;
      o0[i] = (int)(f2bf(a0) | (f2bf(a1) << 16));

      const float b0 = v[8 + 2 * i] + bf2f((uint32_t)r1[i] & 0xffffu);
      const float b1 = v[8 + 2 * i + 1] + bf2f((uint32_t)r1[i] >> 16);
      v[8 + 2 * i] = b0;
      v[8 + 2 * i + 1] = b1;
      ss += b0 * b0 + b1 * b1;
      o1[i] = (int)(f2bf(b0) | (f2bf(b1) << 16));
    }
    *reinterpret_cast<v4i*>(out_resid + elem_off) = o0;
    *reinterpret_cast<v4i*>(out_resid + elem_off + 8) = o1;
  } else {
#pragma unroll
    for (int i = 0; i < 16; i++) {
      ss += v[i] * v[i];
    }
  }

  ss = warp_sum64_f(ss);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  if (lane == 0) smem_slot[wave] = ss;
  bar();
  const float total_ss = smem_slot[0] + smem_slot[1] + smem_slot[2] + smem_slot[3];
  const float inv_rms = rsqrtf(total_ss * (1.f / 4096.f) + eps);

  if constexpr (FUSED == 2) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float y0 = v[2 * i] * inv_rms * bf2f((uint32_t)g0[i] & 0xffffu);
      const float y1 = v[2 * i + 1] * inv_rms * bf2f((uint32_t)g0[i] >> 16);
      o0[i] = (int)(f2bf(y0) | (f2bf(y1) << 16));

      const float z0 = v[8 + 2 * i] * inv_rms * bf2f((uint32_t)g1[i] & 0xffffu);
      const float z1 = v[8 + 2 * i + 1] * inv_rms * bf2f((uint32_t)g1[i] >> 16);
      o1[i] = (int)(f2bf(z0) | (f2bf(z1) << 16));
    }
    *reinterpret_cast<v4i*>(out_norm + elem_off) = o0;
    *reinterpret_cast<v4i*>(out_norm + elem_off + 8) = o1;
  } else if constexpr (FUSED == 3) {
    // Fused RMSNorm -> per-row FP8 E4M3FNUZ (+ optional BF16 out_norm when non-null)
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float y0 = v[2 * i] * inv_rms * bf2f((uint32_t)g0[i] & 0xffffu);
      const float y1 = v[2 * i + 1] * inv_rms * bf2f((uint32_t)g0[i] >> 16);
      v[2 * i] = y0;
      v[2 * i + 1] = y1;
      am = fmaxf(am, fmaxf(fabsf(y0), fabsf(y1)));
      if (out_norm != nullptr) o0[i] = (int)(f2bf(y0) | (f2bf(y1) << 16));

      const float z0 = v[8 + 2 * i] * inv_rms * bf2f((uint32_t)g1[i] & 0xffffu);
      const float z1 = v[8 + 2 * i + 1] * inv_rms * bf2f((uint32_t)g1[i] >> 16);
      v[8 + 2 * i] = z0;
      v[8 + 2 * i + 1] = z1;
      am = fmaxf(am, fmaxf(fabsf(z0), fabsf(z1)));
      if (out_norm != nullptr) o1[i] = (int)(f2bf(z0) | (f2bf(z1) << 16));
    }
    if (out_norm != nullptr) {
      *reinterpret_cast<v4i*>(out_norm + elem_off) = o0;
      *reinterpret_cast<v4i*>(out_norm + elem_off + 8) = o1;
    }
    am = warp_max64_f(am);
    if (lane == 0) smem_am_slot[wave] = am;
    bar();
    const float row_am = fmaxf(fmaxf(smem_am_slot[0], smem_am_slot[1]),
                               fmaxf(smem_am_slot[2], smem_am_slot[3]));
    const float am_safe = fmaxf(row_am, 1e-10f);
    const float sc = am_safe * (1.f / 240.f);
    const float inv = 240.f / am_safe;
    if (tid == 0) out_fp8_s[row_idx] = sc;
    v4i pk;
    pk.x = pack4_fp8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    pk.y = pack4_fp8(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    pk.z = pack4_fp8(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    pk.w = pack4_fp8(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    *reinterpret_cast<v4i*>(reinterpret_cast<uint8_t*>(out_fp8) + elem_off) = pk;
  } else if constexpr (FUSED == 4) {
    // Fused RMSNorm -> BF16 out_norm (for MoE router) + blk128 FP8-eo (exact v17_quant_x_eo_kernel layout!)
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float y0 = v[2 * i] * inv_rms * bf2f((uint32_t)g0[i] & 0xffffu);
      const float y1 = v[2 * i + 1] * inv_rms * bf2f((uint32_t)g0[i] >> 16);
      v[2 * i] = y0;
      v[2 * i + 1] = y1;
      am = fmaxf(am, fmaxf(fabsf(y0), fabsf(y1)));
      o0[i] = (int)(f2bf(y0) | (f2bf(y1) << 16));

      const float z0 = v[8 + 2 * i] * inv_rms * bf2f((uint32_t)g1[i] & 0xffffu);
      const float z1 = v[8 + 2 * i + 1] * inv_rms * bf2f((uint32_t)g1[i] >> 16);
      v[8 + 2 * i] = z0;
      v[8 + 2 * i + 1] = z1;
      am = fmaxf(am, fmaxf(fabsf(z0), fabsf(z1)));
      o1[i] = (int)(f2bf(z0) | (f2bf(z1) << 16));
    }
    *reinterpret_cast<v4i*>(out_norm + elem_off) = o0;
    *reinterpret_cast<v4i*>(out_norm + elem_off + 8) = o1;

    // Block-128 amax across 8 consecutive lanes (lane8 = tid & 7, b = tid >> 3)
    const int b = tid >> 3;
    const int lane8 = tid & 7;
    am = dpp_max8_f(am);
    const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
    const float inv = 1.f / sc;
    if (lane8 == 0) out_fp8_s[row_idx * 32ull + (size_t)b] = sc;

    // Pack even/odd FP8-eo matching v17_quant_x_eo_kernel:
    //   lane8 * 16 = kb * 32 + (lane8 & 1) * 16; first 8 elems -> kg0, second 8 elems -> kg0 + 1
    const int kb = lane8 >> 1;
    const int kg0 = (lane8 & 1) << 1;
    const int kg1 = kg0 + 1;
    const uint32_t e0 = (uint32_t)pack4_fp8(v[0] * inv, v[2] * inv, v[4] * inv, v[6] * inv);
    const uint32_t o0_eo = (uint32_t)pack4_fp8(v[1] * inv, v[3] * inv, v[5] * inv, v[7] * inv);
    const uint32_t e1 = (uint32_t)pack4_fp8(v[8] * inv, v[10] * inv, v[12] * inv, v[14] * inv);
    const uint32_t o1_eo = (uint32_t)pack4_fp8(v[9] * inv, v[11] * inv, v[13] * inv, v[15] * inv);
    uint32_t* xq_blk = reinterpret_cast<uint32_t*>(out_fp8) + (row_idx * 32ull + (size_t)b) * 32ull;
    *reinterpret_cast<v2i*>(xq_blk + (kg0 * 4 + kb) * 2) = (v2i){(int)e0, (int)o0_eo};
    *reinterpret_cast<v2i*>(xq_blk + (kg1 * 4 + kb) * 2) = (v2i){(int)e1, (int)o1_eo};
  }
}

// Apply residual add only (16 elements per thread).
__device__ __forceinline__ void store_add_resid_16(
    const float v[16],
    const uint16_t* __restrict__ resid,
    uint16_t* __restrict__ out_resid,
    uint16_t* __restrict__ out,
    size_t g_elem) {
  const v4i r0 = *reinterpret_cast<const v4i*>(resid + g_elem);
  const v4i r1 = *reinterpret_cast<const v4i*>(resid + g_elem + 8);
  v4i o0, o1;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float a0 = v[2 * i] + bf2f((uint32_t)r0[i] & 0xffffu);
    const float a1 = v[2 * i + 1] + bf2f((uint32_t)r0[i] >> 16);
    o0[i] = (int)(f2bf(a0) | (f2bf(a1) << 16));
    const float b0 = v[8 + 2 * i] + bf2f((uint32_t)r1[i] & 0xffffu);
    const float b1 = v[8 + 2 * i + 1] + bf2f((uint32_t)r1[i] >> 16);
    o1[i] = (int)(f2bf(b0) | (f2bf(b1) << 16));
  }
  *reinterpret_cast<v4i*>(out + g_elem) = o0;
  *reinterpret_cast<v4i*>(out + g_elem + 8) = o1;
  if (out_resid != out) {
    *reinterpret_cast<v4i*>(out_resid + g_elem) = o0;
    *reinterpret_cast<v4i*>(out_resid + g_elem + 8) = o1;
  }
}

// Only an admitted WG advertises a link. If an AID has no workgroups
// (e.g. a CU mask), another link may steal; never wait for an absent XCC.
// The claim is uniformly broadcast before any wave enters a tile barrier.
__device__ __forceinline__ int claim(const Params& p, unsigned* cursor, int peer,
                                     bool preferred, volatile int& shared_tile, int cap = 0) {
  if (threadIdx.x == 0) {
    // A small row-aligned slice has tens of claims and hundreds of workers.
    // Once a monotone cursor reaches its cap, a coherent load can decline
    // work without another contended atomic. A stale *low* read is harmless.
    const bool exhausted = cap && int(BLD1(rsrc(cursor), 0, A_SC1)) >= cap;
    shared_tile = exhausted || (!preferred && BLD1(rsrc(p.ctl), (4 + peer) * 4, A_SC1))
                    ? MAX_TILES : (int)atomic_inc_llc(cursor);
  }
  bar();
  return __builtin_amdgcn_readfirstlane(shared_tile);
}

// Issue both rows' reads before packing/forwarding either. Only a tail
// shorter than two WG strips uses N=1. All stores are retired at tile release.
template <int MODE, bool AG, int N, bool MHC>
__device__ __forceinline__ void push_strips(const Params& p,
    __amdgpu_buffer_rsrc_t local, __amdgpu_buffer_rsrc_t dst,
    int start_blk, int lb, int lane8) {
  if constexpr (AG) {
    v4i pk[N];
    int lo[N], sc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const int b = lb + i * 32;
      pk[i] = BLD4(local, b * 128 + lane8 * 16, A_SC1);
      if constexpr (MODE == 1) lo[i] = BLD1(local, (int)LO2_OFF + b * 32 + lane8 * 4, A_SC1);
      if (lane8 == 0) sc[i] = BLD1(local, (int)SC_OFF + b * 4, A_SC1);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const int b = lb + i * 32;
      BST4(pk[i], dst, b * 128 + lane8 * 16, A_SYS);
      if constexpr (MODE == 1) BST1(lo[i], dst, (int)LO2_OFF + b * 32 + lane8 * 4, A_SYS);
      if (lane8 == 0) BST1(sc[i], dst, (int)SC_OFF + b * 4, A_SYS);
    }
  } else {
    float v[N][16];
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const size_t elem = (size_t)(start_blk + lb + i * 32) * BLK + lane8 * 16;
      load_input_16<MHC>(p.x, elem, v[i], p.in_is_f16_x4);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) quant_and_store_16<MODE>(v[i], dst, lb + i * 32, lane8);
  }
}

template <int MODE, bool AG, bool STAGED, bool MHC>
__device__ __forceinline__ void drain_peer(
    const Params& p, int peer, bool preferred, unsigned ep, size_t stage_base,
    int total_units, int blks_per_row, int n_wgs, volatile int& claimed_tile) {
  const int tid = threadIdx.x;
  const int lane8 = tid & 7;
  int start, count;
  rank_slice(total_units, TP, AG ? p.rank : peer, start, count);
  const size_t slot = stage_base + (size_t)p.rank * PEER_STRIDE;
  const auto dst = rsrc(p.ipc[peer] + slot);
  const auto local = rsrc(p.ipc[p.rank] + slot);
  unsigned* cursor = p.ctl + (AG ? ag_cursor_base(ep) : rs_cursor_base(ep)) + peer;
  for (;;) {
    // RS-only scheduling claims adjacent pairs: one cursor op and one
    // release barrier publishes both tiles. The receiver's ABI is unchanged.
    constexpr int batch = STAGED ? 1 : 2;
    const int tile = batch * claim(p, cursor, peer, !STAGED || preferred, claimed_tile,
                                   MHC ? (n_wgs + batch - 1)/batch : 0);
    if (tile >= n_wgs) {
      bar();  // All waves must consume this claim before reusing LDS for another peer.
      break;
    }

    int beg, end;
    wg_chunk(count, n_wgs, tile, beg, end);
    if constexpr (batch == 2) {
      if (tile + 1 < n_wgs) {
        int unused;
        wg_chunk(count, n_wgs, tile + 1, unused, end);
      }
    }
    if constexpr (AG) {
      if (tid == 0) poll_peer_flag(p, local, (int)FLG_OFF + tile * 64, ep, __LINE__);
      bar();
    }
    int lb = beg * blks_per_row + (tid >> 3);
    const int limit = end * blks_per_row;
    for (; lb + 32 < limit; lb += 64)
      push_strips<MODE, AG, 2, MHC>(p, local, dst, start * blks_per_row, lb, lane8);
    if (lb < limit)
      push_strips<MODE, AG, 1, MHC>(p, local, dst, start * blks_per_row, lb, lane8);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();  // All waves' payloads (if any) are visible before publishing the tile.
    if (tid < batch && tile + tid < n_wgs)
      BST1((int)ep, dst, (int)FLG_OFF + (tile + tid) * 64, A_SYS);
  }
}

template <int MODE, bool AG, bool STAGED, bool CAPPED = false>
__device__ __forceinline__ void drain_links(const Params& p, int preferred, unsigned ep,
    size_t stage_base, int total_units, int blks_per_row, int n_wgs, volatile int& tile) {
  const int first = preferred >= 0 ? preferred : (p.rank + 1 + blockIdx.x % (TP - 1)) & (TP - 1);
#pragma unroll 1
  for (int d = 0; d < TP; ++d) {
    const int peer = (first + d) & (TP - 1);
    if (peer != p.rank) drain_peer<MODE, AG, STAGED, CAPPED>(p, peer, peer == preferred, ep,
        stage_base, total_units, blks_per_row, n_wgs, tile);
  }
}

template <int MODE>
__device__ __forceinline__ void store_ag(const Params& p, size_t slot, bool routed,
    int lb, int lane8, v4i pk, int lo, float sc) {
  // Routed reducers stage one local copy in the otherwise unused self-slot.
  // Link workers forward the already packed bytes, never rereading/zeroing x.
  for (int d = routed ? 0 : 1; d < (routed ? 1 : TP); ++d) {
    const int peer = (p.rank + d) & (TP - 1);
    const auto dst = rsrc(p.ipc[peer] + slot);
    BST4(pk, dst, lb * 128 + lane8 * 16, A_SYS);
    if constexpr (MODE == 1) BST1(lo, dst, (int)LO2_OFF + lb * 32 + lane8 * 4, A_SYS);
    if (lane8 == 0) BST1(__float_as_int(sc), dst, (int)SC_OFF + lb * 4, A_SYS);
  }
}

struct MhcRowStorage {
  // Exchange 16-element AR lane packets for the epilogue's 8-element loads.
  alignas(32) uint16_t sub[5120];
  mhc::RowScratch scratch;
};

template<bool STAGED>
__device__ __forceinline__ void publish_ag(const Params& p, size_t slot, int tile, unsigned ep) {
  if (threadIdx.x == 0) {
#pragma unroll 1
    for (int d = STAGED ? 0 : 1; d < (STAGED ? 1 : TP); ++d) {
      const int dst = (p.rank + d) & (TP-1);
      BST1(int(ep), rsrc(p.ipc[dst] + slot), int(FLG_OFF) + tile*64, A_SYS);
    }
  }
}

template<bool OWN, bool STAGED>
__device__ __forceinline__ void reduce_mhc_row(const Params& p, const MhcParams& a,
    MhcRowStorage& local, int row, int slice_row, uint8_t* src_bank, size_t ag_slot,
    int release_tile = -1, unsigned epoch = 0) {
  const int tid = threadIdx.x, lane8 = tid & 7;
  for (int group = tid; group < 320; group += THREADS) {
    const int lb = slice_row * 40 + (group >> 3);
    float acc[16];
    if constexpr (OWN) {
      load_input_16<true>(p.x, size_t(row)*5120 + group*16, acc, p.in_is_f16_x4);
#pragma unroll 1
      for (int d = 1; d < TP; ++d) {
        const int peer = (p.rank + d) & (TP-1);
        dequant_16<2,true>(acc, rsrc(src_bank + size_t(peer)*PEER_STRIDE), lb, lane8);
      }
      v4i pk;
      float sc;
      int lo;
      quant_pack_16<2>(acc, pk, lo, sc);
      store_ag<2>(p, ag_slot, STAGED, lb, lane8, pk, lo, sc);
    } else {
      dequant_16<2,false>(acc, rsrc(src_bank), lb, lane8);
    }
    // Own slice uses the un-requantized sum; remote slices use the gathered
    // FP8. Match the plain collective's BF16 rounding at this boundary.
    store_bf16_16(local.sub, size_t(group)*16, acc);
  }
  if constexpr (OWN) {
    if (release_tile >= 0) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  }
  bar();
  if constexpr (OWN) {
    // Peers consume only the packed AR result; do not put this row's
    // Sinkhorn, normalization or output stores on their critical path.
    if (release_tile >= 0) publish_ag<STAGED>(p,ag_slot,release_tile,epoch);
  }
  const mhc::RowArgs args{p.resid,p.gamma,p.out_resid,p.out,static_cast<uint8_t*>(p.out_fp8),p.out_fp8_s,
      a.res_rsqrt_out,a.xq_eo_out,a.xs_eo_out,a.mixes_raw,a.res_rsqrt_in,a.hc_scale,a.hc_base,
      nullptr,nullptr,nullptr,a.pre_out_save,a.sinkhorn_iters,p.eps,a.hc_eps};
  mhc::row<THREADS>(args,row,5120,reinterpret_cast<const mhc::B8*>(local.sub),local.scratch);
  bar();  // All waves must retire their reads before reusing the LDS row.
}

// No rank sends its own slice to itself. Preserve owner BF16 values in the
// two otherwise unused self payloads, without allocating a BF16 gather.
__device__ __forceinline__ uint16_t* mhc_owner_packet(uint8_t* self_rs, int lb, int lane8) {
  constexpr int half = MAX_SLICE_BLKS/2;
  return reinterpret_cast<uint16_t*>(self_rs + (lb >= half ? STAGE_BYTES : 0))
      + (lb & (half-1))*128 + lane8*16;
}

// ============================================================================
// Single-Launch Fused 2-Stage RS + AG Kernel (Production Multi-GPU Path)
// MODE: 0 = INT8, 1 = INT10, 2 = FP8 E4M3FNUZ
// FUSED: 0 = plain AR, 1 = AR + add_residual, 2 = AR + add_residual + rmsnorm
// ============================================================================
template <int MODE, int FUSED, bool ROUTED, bool STAGED = false, bool MHC_GATHER = false>
__device__ __forceinline__ void rs_ag(const Params& p, const MhcParams* mh = nullptr,
                                      MhcRowStorage* mh_row = nullptr) {
  static_assert(!MHC_GATHER || (MODE == 2 && FUSED == 0 && !STAGED));
  const int tid = threadIdx.x;
  const int wg = blockIdx.x;
  const int blk_in_wg = tid >> 3;  // 0..31 (32 blk128 blocks per WG iteration)
  const int lane8 = tid & 7;       // 0..7  (16 elements per lane -> 128 elements per block)

  __shared__ float smem_wave[8];
  __shared__ float smem_am[8];

  const unsigned ep = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 0, A_SC1));
  const size_t bank_off = (size_t)(ep & 1u) * BANK_BYTES;
  const size_t rs_base = bank_off;
  const size_t ag_base = bank_off + STAGE_BYTES;
  const int total_blks = p.numel >> 7;
  const int rank = p.rank;
  constexpr int tp = TP;  // validated by both launch entry points

  // Row-aligned partitioning when FUSED >= 2 (each row is owned by one rank & one WG).
  const int blks_per_row = FUSED == 5 ? 40 : FUSED >= 3 ? 32 : FUSED == 2 ? (p.hidden >> 7) : 1;
  const int total_units = (FUSED >= 2) ? (total_blks / blks_per_row) : total_blks;
  // FUSED=5 sends only nonempty row tiles. The grid may be much larger
  // than one rank's slice: it is also consuming TP-1 slices in stage 2B.
  const int n_wgs = FUSED == 5 ? min(int(gridDim.x), total_units / tp) : int(gridDim.x);
  uint16_t* const out_res = (p.out_resid != nullptr) ? p.out_resid : const_cast<uint16_t*>(p.resid);
  // --------------------------------------------------------------------------
  // STAGE 1A: Quantize & Push remote peers' slices (RS Scatter)
  // Uniform routing interleaves links; AID routing drains the local link first.
  // --------------------------------------------------------------------------
  __shared__ int claimed_tile;
  int preferred = -1;
#if defined(__gfx942__)
  constexpr bool aid_routing = STAGED;
  if constexpr (ROUTED) {
    unsigned xcc;
    asm volatile("s_getreg_b32 %0, hwreg(20, 0, 4)" : "=s"(xcc));
    const int mapped = xcc < 8 ? p.xcc_peer_map[xcc] : -1;
    if ((unsigned)mapped < (unsigned)TP && mapped != rank) {
      preferred = mapped;
      if constexpr (STAGED) {
        if (tid == 0) BST1(1, rsrc(p.ctl), (4 + preferred) * 4, A_SC1);
      }
    }
    drain_links<MODE, false, STAGED, FUSED == 5 || MHC_GATHER>(p, preferred, ep, rs_base, total_units, blks_per_row, n_wgs, claimed_tile);
  } else
#else
  constexpr bool aid_routing = false;
#endif
  if (FUSED != 5 || wg < n_wgs) {
    const int base_u = total_units / tp;
    const int rem_u = total_units - base_u * tp;
    const int max_s_units = base_u + (rem_u > 0 ? 1 : 0);
    const int max_wg_units = (max_s_units + n_wgs - 1) / n_wgs;
    const int max_len = max_wg_units * blks_per_row;

    for (int step = blk_in_wg; step < max_len; step += 32) {
#pragma unroll 1
      for (int d = 1; d < tp; d++) {
        int peer = rank + d;
        if (peer >= tp) peer -= tp;
        int su_start, su_n, u_beg, u_end;
        rank_slice(total_units, tp, peer, su_start, su_n);
        wg_chunk(su_n, n_wgs, wg, u_beg, u_end);
        const int s_start = su_start * blks_per_row;
        const int b_beg = u_beg * blks_per_row;
        const int b_end = u_end * blks_per_row;
        const int lb = b_beg + step;
        if (lb < b_end) {
          const size_t g_elem = (size_t)(s_start + lb) * 128ull + (size_t)lane8 * 16ull;
          float v[16];
          load_input_16<FUSED == 5 || MHC_GATHER>(p.x, g_elem, v, p.in_is_f16_x4);
          const auto r_dst = rsrc(p.ipc[peer] + rs_base + (size_t)rank * PEER_STRIDE);
          quant_and_store_16<MODE>(v, r_dst, lb, lane8);
        }
      }
    }

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
#pragma unroll 1
      for (int d = 1; d < tp; d++) {
        int peer = rank + d;
        if (peer >= tp) peer -= tp;
        const auto r_dst = rsrc(p.ipc[peer] + rs_base + (size_t)rank * PEER_STRIDE);
        BST1((int)ep, r_dst, (int)FLG_OFF + wg * 64, A_SYS);
      }
    }
  }

  // --------------------------------------------------------------------------
  // STAGE 1B + 2A: Poll local RS flags for `rank`'s slice, Reduce in FP32,
  // Quantize reduced slice & Push to all peers (AG), AND write own slice output
  // (with optional fused residual add / RMSNorm!).
  // --------------------------------------------------------------------------
  const size_t ag_slot = ag_base + (size_t)rank * PEER_STRIDE;
  for (;;) {
    // An advertised RS link has a resident producer that drains it before
    // polling anything. All reduction tiles must in turn be claimed before
    // any AG forwarder can poll the self-slot: no grid-wide rendezvous.
    const int tile = aid_routing ? claim(p, p.ctl + rs_cursor_base(ep) + rank, rank, true, claimed_tile, FUSED == 5 ? n_wgs : 0) : wg;
    if (tile >= n_wgs) {
      bar();
      break;
    }
    int my_u_start, my_u_n, u_beg, u_end;
    rank_slice(total_units, tp, rank, my_u_start, my_u_n);
    wg_chunk(my_u_n, n_wgs, tile, u_beg, u_end);

    const auto r_loc_rs = rsrc(p.ipc[rank] + rs_base);
    if (tid < tp - 1) {
      int src = rank + 1 + tid;
      if (src >= tp) src -= tp;
      const int foff = src * (int)PEER_STRIDE + (int)FLG_OFF + tile * 64;
      poll_peer_flag<FUSED == 5 && TP == 8 && !STAGED>(p, r_loc_rs, foff, ep, __LINE__);
    }
    bar();

    uint8_t* loc_rs_bank = p.ipc[rank] + rs_base;

    if constexpr (FUSED == 5) {
      for (int ur = u_beg; ur < u_end; ++ur)
        reduce_mhc_row<true,STAGED>(p,*mh,*mh_row,my_u_start+ur,ur,loc_rs_bank,ag_slot,
                                   ur+1 == u_end ? tile : -1,ep);
    } else if constexpr (FUSED >= 2) {
      if (FUSED >= 3 || p.hidden == 4096) {
        // Fast path: 1 row = 32 blk128 = 256 threads * 16 elems, all in registers!
        const v4i g0 = *reinterpret_cast<const v4i*>(p.gamma + (size_t)tid * 16ull);
        const v4i g1 = *reinterpret_cast<const v4i*>(p.gamma + (size_t)tid * 16ull + 8ull);
        for (int ur = u_beg; ur < u_end; ur++) {
          const int lb = ur * 32 + blk_in_wg;
          const size_t row_base = (size_t)(my_u_start + ur) * 4096ull;
          const size_t g_elem = row_base + (size_t)tid * 16ull;
          float acc[16];
          load_input_16(p.x, g_elem, acc, p.in_is_f16_x4);
#pragma clang loop unroll_count((MODE == 2 && TP == 4) ? 3 : 1)
          for (int d = 1; d < tp; d++) {
            int src = rank + d;
            if (src >= tp) src -= tp;
            const auto r_src = rsrc(loc_rs_bank + (size_t)src * PEER_STRIDE);
            dequant_16<MODE, true>(acc, r_src, lb, lane8);
          }
          // Push reduced AR values to all peers BEFORE modifying acc with resid/norm!
          v4i pk;
          int lo_w;
          float sc;
          quant_pack_16<MODE>(acc, pk, lo_w, sc);
          store_ag<MODE>(p, ag_slot, aid_routing, lb, lane8, pk, lo_w, sc);
          // Fused residual add + RMSNorm on own slice row in registers!
          fused_rmsnorm_row_4096<FUSED>(
              acc, p.resid, out_res, g0, g1, p.out, p.out_fp8, p.out_fp8_s,
              (size_t)(my_u_start + ur), tid, p.eps,
              smem_wave + ((ur & 1) << 2), smem_am + ((ur & 1) << 2));
        }
      } else {
        // Generic H % 128 == 0 path: reduce + AG push + write resid+acc to out_res, then RMSNorm row.
        const float inv_h = 1.f / (float)p.hidden;
        for (int ur = u_beg; ur < u_end; ur++) {
          const size_t row_base = (size_t)(my_u_start + ur) * (size_t)p.hidden;
          float ss = 0.f;
          for (int b = blk_in_wg; b < blks_per_row; b += 32) {
            const int lb = ur * blks_per_row + b;
            const size_t col = (size_t)b * 128ull + (size_t)lane8 * 16ull;
            const size_t g_elem = row_base + col;
            float acc[16];
            load_input_16(p.x, g_elem, acc, p.in_is_f16_x4);
#pragma unroll 1
            for (int d = 1; d < tp; d++) {
              int src = rank + d;
              if (src >= tp) src -= tp;
              const auto r_src = rsrc(loc_rs_bank + (size_t)src * PEER_STRIDE);
              dequant_16<MODE, true>(acc, r_src, lb, lane8);
            }
            v4i pk;
            int lo_w;
            float sc;
            quant_pack_16<MODE>(acc, pk, lo_w, sc);
            store_ag<MODE>(p, ag_slot, aid_routing, lb, lane8, pk, lo_w, sc);
            float r[16];
            load_bf16_16(p.resid, g_elem, r);
#pragma unroll
            for (int i = 0; i < 16; i++) {
              acc[i] += r[i];
              ss += acc[i] * acc[i];
            }
            store_bf16_16(out_res, g_elem, acc);
          }
          ss = warp_sum64_f(ss);
          if ((tid & 63) == 0) smem_wave[tid >> 6] = ss;
          bar();
          const float inv_rms = rsqrtf((smem_wave[0] + smem_wave[1] + smem_wave[2] + smem_wave[3]) * inv_h + p.eps);
          for (int b = blk_in_wg; b < blks_per_row; b += 32) {
            const size_t col = (size_t)b * 128ull + (size_t)lane8 * 16ull;
            const size_t g_elem = row_base + col;
            float v[16], g[16];
            load_bf16_16(out_res, g_elem, v);
            load_bf16_16(p.gamma, col, g);
#pragma unroll
            for (int i = 0; i < 16; i++) v[i] = v[i] * inv_rms * g[i];
            store_bf16_16(p.out, g_elem, v);
          }
          bar();
        }
      }
    } else {
      const int my_start = my_u_start;
      const int b_beg = u_beg;
      const int b_end = u_end;
      for (int lb = b_beg + blk_in_wg; lb < b_end; lb += 32) {
        const size_t g_elem = (size_t)(my_start + lb) * 128ull + (size_t)lane8 * 16ull;
        float acc[16];
        load_input_16<MHC_GATHER>(p.x, g_elem, acc, p.in_is_f16_x4);

#pragma clang loop unroll_count((MODE == 2 && TP == 4) ? 3 : 1)
        for (int d = 1; d < tp; d++) {
          int src = rank + d;
          if (src >= tp) src -= tp;
          const auto r_src = rsrc(loc_rs_bank + (size_t)src * PEER_STRIDE);
          dequant_16<MODE, true>(acc, r_src, lb, lane8);
        }

        if constexpr (FUSED == 1) {
          store_add_resid_16(acc, p.resid, out_res, p.out, g_elem);
        } else if constexpr (MHC_GATHER) {
          store_bf16_16(mhc_owner_packet(loc_rs_bank + size_t(rank)*PEER_STRIDE,lb,lane8),0,acc);
        } else {
          store_bf16_16(p.out, g_elem, acc);
        }

        v4i pk;
        int lo_w;
        float sc;
        quant_pack_16<MODE>(acc, pk, lo_w, sc);

        store_ag<MODE>(p, ag_slot, aid_routing, lb, lane8, pk, lo_w, sc);
      }
    }

    if constexpr (FUSED != 5) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      publish_ag<aid_routing>(p,ag_slot,tile,ep);
    } else if (u_beg == u_end) {
      publish_ag<aid_routing>(p,ag_slot,tile,ep);
    }
    if (!aid_routing) break;
  }
  if (aid_routing) {
    drain_links<MODE, true, true, FUSED == 5>(p, preferred, ep, ag_base, total_units, blks_per_row, n_wgs, claimed_tile);
  }

  // --------------------------------------------------------------------------
  // STAGE 2B: Poll AG flags & Dequantize remote peers' reduced slices into `out`
  // (with optional fused residual add / RMSNorm!)
  // --------------------------------------------------------------------------
  if constexpr (MHC_GATHER) {
    // The epilogue reads AG directly: wait once per transport tile, not
    // once per output row. Do not materialize any remote BF16 rows.
    if (tid < TP-1) {
      const int src = (rank + tid + 1) & (TP-1);
      poll_peer_flag(p,rsrc(p.ipc[rank]+ag_base),
          int(FLG_OFF) + src*int(PEER_STRIDE) + wg*64,ep,__LINE__);
    }
  } else {
    uint8_t* loc_ag_bank = p.ipc[rank] + ag_base;
    v4i g0 = {0, 0, 0, 0}, g1 = {0, 0, 0, 0};
    if constexpr (FUSED >= 2 && FUSED != 5) {
      if (FUSED >= 3 || p.hidden == 4096) {
        g0 = *reinterpret_cast<const v4i*>(p.gamma + (size_t)tid * 16ull);
        g1 = *reinterpret_cast<const v4i*>(p.gamma + (size_t)tid * 16ull + 8ull);
      }
    }
    // Every gather worker consumes only the tile owned by itself or by a
    // lower-numbered reducer. Never advance to a yet-unadmitted reducer on
    // a spatially constrained grid. Different workers share its TP-1 peers.
    const int tile = FUSED == 5 ? wg % n_wgs : wg;
    const int peers_per_stride = FUSED == 5 ? 1 + (int(gridDim.x)-1-tile)/n_wgs : 1;
#pragma unroll 1
    for (int d = FUSED == 5 ? (wg < n_wgs ? peers_per_stride : wg/n_wgs) : 1;
         d < tp; d += peers_per_stride) {
      int src = rank + d;
      if (src >= tp) src -= tp;
      int su_start, su_n, u_beg, u_end;
      rank_slice(total_units, tp, src, su_start, su_n);
      wg_chunk(su_n, n_wgs, tile, u_beg, u_end);

      const auto r_src = rsrc(loc_ag_bank + (size_t)src * PEER_STRIDE);
      if (tid == 0) {
        poll_peer_flag<FUSED == 5 && TP == 8 && !STAGED>(p, r_src, (int)FLG_OFF + tile * 64, ep, __LINE__);
      }
      bar();

      if constexpr (FUSED == 5) {
        for (int ur = u_beg; ur < u_end; ++ur)
          reduce_mhc_row<false,STAGED>(p,*mh,*mh_row,su_start+ur,ur,loc_ag_bank + size_t(src)*PEER_STRIDE,0);
      } else if constexpr (FUSED >= 2) {
        if (FUSED >= 3 || p.hidden == 4096) {
          for (int ur = u_beg; ur < u_end; ur++) {
            const int lb = ur * 32 + blk_in_wg;
            float v[16];
            dequant_16<MODE, false>(v, r_src, lb, lane8);
            fused_rmsnorm_row_4096<FUSED>(
                v, p.resid, out_res, g0, g1, p.out, p.out_fp8, p.out_fp8_s,
                (size_t)(su_start + ur), tid, p.eps,
                smem_wave + ((ur & 1) << 2), smem_am + ((ur & 1) << 2));
          }
        } else {
          const float inv_h = 1.f / (float)p.hidden;
          for (int ur = u_beg; ur < u_end; ur++) {
            const size_t row_base = (size_t)(su_start + ur) * (size_t)p.hidden;
            float ss = 0.f;
            for (int b = blk_in_wg; b < blks_per_row; b += 32) {
              const int lb = ur * blks_per_row + b;
              const size_t col = (size_t)b * 128ull + (size_t)lane8 * 16ull;
              const size_t g_elem = row_base + col;
              float v[16], r[16];
              dequant_16<MODE, false>(v, r_src, lb, lane8);
              load_bf16_16(p.resid, g_elem, r);
#pragma unroll
              for (int i = 0; i < 16; i++) {
                v[i] += r[i];
                ss += v[i] * v[i];
              }
              store_bf16_16(out_res, g_elem, v);
            }
            ss = warp_sum64_f(ss);
            if ((tid & 63) == 0) smem_wave[tid >> 6] = ss;
            bar();
            const float inv_rms = rsqrtf((smem_wave[0] + smem_wave[1] + smem_wave[2] + smem_wave[3]) * inv_h + p.eps);
            for (int b = blk_in_wg; b < blks_per_row; b += 32) {
              const size_t col = (size_t)b * 128ull + (size_t)lane8 * 16ull;
              const size_t g_elem = row_base + col;
              float v[16], g[16];
              load_bf16_16(out_res, g_elem, v);
              load_bf16_16(p.gamma, col, g);
#pragma unroll
              for (int i = 0; i < 16; i++) v[i] = v[i] * inv_rms * g[i];
              store_bf16_16(p.out, g_elem, v);
            }
            bar();
          }
        }
      } else {
        const int s_start = su_start;
        const int b_beg = u_beg;
        const int b_end = u_end;
        for (int lb = b_beg + blk_in_wg; lb < b_end; lb += 32) {
          const size_t g_elem = (size_t)(s_start + lb) * 128ull + (size_t)lane8 * 16ull;
          float v[16];
          dequant_16<MODE, false>(v, r_src, lb, lane8);
          if constexpr (FUSED == 1) {
            store_add_resid_16(v, p.resid, out_res, p.out, g_elem);
          } else {
            store_bf16_16(p.out, g_elem, v);
          }
        }
      }
    }
  }

  // --------------------------------------------------------------------------
  // Last-WG Epoch Advance (zero buffer_wbl2, HIP-Graph safe)
  // --------------------------------------------------------------------------
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    const unsigned prev = atomic_inc_llc(p.ctl + 1);
    if (prev + 1u == gridDim.x) {
      const auto r_ctl = rsrc(p.ctl);
      BST1(0, r_ctl, 4, A_SC1);
#if defined(__gfx942__)
      if constexpr (ROUTED) {
        const int rsb = rs_cursor_base(ep) * 4;
        BST4(((v4i){0, 0, 0, 0}), r_ctl, rsb, A_SC1);
        if constexpr (TP == 8) BST4(((v4i){0, 0, 0, 0}), r_ctl, rsb + 16, A_SC1);
        if constexpr (STAGED) {
          const int agb = ag_cursor_base(ep) * 4;
          BST4(((v4i){0, 0, 0, 0}), r_ctl, agb, A_SC1);
          if constexpr (TP == 8) BST4(((v4i){0, 0, 0, 0}), r_ctl, agb + 16, A_SC1);
          BST4(((v4i){0, 0, 0, 0}), r_ctl, 4 * 4, A_SC1);
          if constexpr (TP == 8) BST4(((v4i){0, 0, 0, 0}), r_ctl, 8 * 4, A_SC1);
        }
      }
#endif
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      BST1((int)(ep + 1u), r_ctl, 0, A_SC1);
    }
  }
}

template<bool ROUTED, bool STAGED>
__global__ void __launch_bounds__(THREADS) dsv41_ar_mhc_kernel(MhcParams p) {
  __shared__ MhcRowStorage local;
  rs_ag<2,5,ROUTED,STAGED>(p.ar,&p,&local);
}

// One WG on every rank follows the same row through both hops. Adjacent
// WGs rotate the reducing rank (not its arithmetic order), so all links
// have producers even at the start of the grid. No local claim, relay,
// or inter-WG flag is needed. Flags remain in the existing parity bank.
template<int T, bool EARLY>
__device__ __forceinline__ void dsv41_ar_mhc_rows_body(const MhcParams& a) {
  __shared__ MhcRowStorage local;
  const Params& p = a.ar;
  const int tid = threadIdx.x, lane8 = tid & 7;
  const unsigned ep = __builtin_amdgcn_readfirstlane(unsigned(BLD1(rsrc(p.ctl),0,A_SC1)));
  const size_t bank = (ep & 1u) * BANK_BYTES;
  const int id = blockIdx.x;
  const int owner = id & (TP-1), ur = id / TP;
  const int row = owner * (int(gridDim.x) / TP) + ur;
  const size_t off = size_t(row) * 5120;
  const size_t ag = bank + STAGE_BYTES + owner * PEER_STRIDE;
  const int flag = int(FLG_OFF) + ur * 64;
  // For early loads, keep the owner's own input in registers across the RS
  // wait instead of putting a cold HBM load on the critical path to AG.
  constexpr int strips = (320 + T - 1) / T;
  float input[EARLY ? strips : 1][16];
  if constexpr (EARLY) {
    for (int i = 0; i < strips; ++i) {
      const int g = tid + i*T;
      if (g < 320) load_input_16<true>(p.x, off + g*16, input[i], p.in_is_f16_x4);
    }
  }
  if (owner != p.rank) {
    const auto dst = rsrc(p.ipc[owner] + bank + p.rank * PEER_STRIDE);
    for (int i = 0; i < strips; ++i) {
      const int g = tid + i*T;
      if (g >= 320) continue;
      float (&v)[16] = input[EARLY ? i : 0];
      if constexpr (!EARLY)
        load_input_16<true>(p.x, off + g*16, v, p.in_is_f16_x4);
      quant_and_store_16<2>(v, dst, ur*40 + (g>>3), lane8);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (!tid) BST1(int(ep), dst, flag, A_SYS);
  }

  // Sinkhorn depends on the residual, not the collective. Wave 0
  // computes it while wave 1 waits for this row's RS or AG packet.
  if (tid < 16)
    mhc::sinkhorn(a.mixes_raw + row*24, a.res_rsqrt_in[row], a.hc_scale, a.hc_base,
                  local.scratch.hc, a.pre_out_save ? a.pre_out_save + row*4 : nullptr,
                  a.sinkhorn_iters, a.hc_eps);
  if (owner == p.rank) {
    if (tid >= 64 && tid < 64 + TP-1) {
      const int src = (owner + 1 + tid) & (TP-1);
      poll_peer_flag(p, rsrc(p.ipc[owner] + bank), flag + src*int(PEER_STRIDE), ep, __LINE__);
    }
    bar();
    for (int i = 0; i < strips; ++i) {
      const int g = tid + i*T;
      if (g >= 320) continue;
      float (&acc)[16] = input[EARLY ? i : 0];
      const int lb = ur*40 + (g>>3);
      if constexpr (!EARLY)
        load_input_16<true>(p.x, off + g*16, acc, p.in_is_f16_x4);
#pragma clang loop unroll_count((TP == 4) ? 3 : 1)
      for (int d = 1; d < TP; ++d) {
        const int peer = (owner+d) & (TP-1);
        dequant_16<2,true>(acc, rsrc(p.ipc[owner] + bank + peer*PEER_STRIDE), lb, lane8);
      }
      v4i pk;
      int lo;
      float sc;
      quant_pack_16<2>(acc, pk, lo, sc);
      store_ag<2>(p, ag, false, lb, lane8, pk, lo, sc);
      store_bf16_16(local.sub, g*16, acc);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    publish_ag<false>(p, ag, ur, ep);
  } else {
    const auto src = rsrc(p.ipc[p.rank] + ag);
    if (tid == 64) poll_peer_flag(p, src, flag, ep, __LINE__);
    bar();
    for (int g = tid; g < 320; g += T) {
      float v[16];
      dequant_16<2,false>(v, src, ur*40 + (g>>3), lane8);
      store_bf16_16(local.sub, g*16, v);
    }
    bar();
  }

  // Rebase optional outputs so row(0) can use the precomputed LDS
  // pre/post/comb vectors without recomputing or round-tripping them.
  const mhc::RowArgs args{
      p.resid + 4*off, p.gamma, p.out_resid + 4*off, p.out ? p.out + off : nullptr,
      p.out_fp8 ? static_cast<uint8_t*>(p.out_fp8) + off : nullptr,
      p.out_fp8_s ? p.out_fp8_s + row : nullptr,
      a.res_rsqrt_out ? a.res_rsqrt_out + row : nullptr,
      a.xq_eo_out ? a.xq_eo_out + off/4 : nullptr, a.xs_eo_out ? a.xs_eo_out + row*40 : nullptr,
      nullptr, nullptr, nullptr, nullptr, local.scratch.hc+4, local.scratch.hc+8, local.scratch.hc,
      nullptr, 0, p.eps, a.hc_eps};
  mhc::row<T>(args, 0, 5120, reinterpret_cast<const mhc::B8*>(local.sub), local.scratch);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (!tid && atomic_inc_llc(p.ctl+1)+1 == gridDim.x) {
    const auto ctl = rsrc(p.ctl);
    BST1(0,ctl,4,A_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    BST1(int(ep+1),ctl,0,A_SC1);
  }
}

template<int T>
// Four resident 320-thread WGs need five waves/SIMD. Crossing the
// 96-VGPR allocation boundary loses that occupancy on gfx942.
__global__ __attribute__((amdgpu_num_vgpr(96))) void __launch_bounds__(T) dsv41_ar_mhc_rows(MhcParams a) {
  dsv41_ar_mhc_rows_body<T, TP == 8>(a);
}

#if FURNACE_TILE_TP == 8
template<bool ROUTED>
__global__ void __launch_bounds__(THREADS) dsv41_ar_mhc_transport(Params p) {
  rs_ag<2,0,ROUTED,false,true>(p);
}

__global__ void __launch_bounds__(320) dsv41_ar_mhc_gather(MhcParams a) {
  __shared__ MhcRowStorage local;
  const Params& p = a.ar;
  const int row = blockIdx.x, g = threadIdx.x, slice = gridDim.x/TP;
  const int owner = row/slice, lb = (row-owner*slice)*40 + (g>>3);
  // Transport advanced its epoch. Stream order protects the local bank;
  // peers cannot reuse it until all ranks participate in the next RS.
  const unsigned ep = __builtin_amdgcn_readfirstlane(unsigned(BLD1(rsrc(p.ctl),0,A_SC1))) - 1;
  auto* slot = p.ipc[p.rank] + (ep & 1u)*BANK_BYTES + owner*PEER_STRIDE;
  if (owner == p.rank) {
    const auto* v = reinterpret_cast<const v4i*>(mhc_owner_packet(slot,lb,g&7));
    auto* dst = reinterpret_cast<v4i*>(local.sub + g*16);
    dst[0] = v[0]; dst[1] = v[1];
  } else {
    float v[16];
    dequant_16<2,false>(v,rsrc(slot+STAGE_BYTES),lb,g&7);
    store_bf16_16(local.sub,g*16,v);
  }
  bar();
  const mhc::RowArgs args{p.resid,p.gamma,p.out_resid,p.out,static_cast<uint8_t*>(p.out_fp8),p.out_fp8_s,
      a.res_rsqrt_out,a.xq_eo_out,a.xs_eo_out,a.mixes_raw,a.res_rsqrt_in,a.hc_scale,a.hc_base,
      nullptr,nullptr,nullptr,a.pre_out_save,a.sinkhorn_iters,p.eps,a.hc_eps};
  mhc::row<320>(args,row,5120,reinterpret_cast<const mhc::B8*>(local.sub),local.scratch);
}
#endif

template<int T>
__global__ void __launch_bounds__(T) dsv41_ar_mhc_rows_preload(MhcParams a) {
  dsv41_ar_mhc_rows_body<T, true>(a);
}

template <int MODE, int FUSED>
__global__ void __launch_bounds__(THREADS, 4) mimo_prefill_ar_rs_ag_kernel(Params p) {
  rs_ag<MODE, FUSED, false>(p);
}

template <int MODE, int FUSED>
__global__ void __launch_bounds__(THREADS, 4) mimo_prefill_ar_rs_ag_routed_kernel(Params p) {
  rs_ag<MODE, FUSED, true>(p);
}

template <int MODE, int FUSED>
__global__ void __launch_bounds__(THREADS, 3) mimo_prefill_ar_rs_ag_staged_kernel(Params p) {
  rs_ag<MODE, FUSED, true, true>(p);
}

// Short TP4 collectives keep the whole row resident through the epilogue.
// DIRECT broadcasts the original 16-bit words. STRIPED scatters four
// words per lane to each owner, then gathers one four-element FP32 sum
// from each owner, compressed only after reduction. The two parity banks,
// per-sender flags and last-WG epoch advance match large prefill.
template <int rank, bool DIRECT, int FUSED>
__global__ void __launch_bounds__(THREADS) row_ar_kernel(Params p) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int elem = row * 4096 + tid * 16;
  const unsigned ep = __builtin_amdgcn_readfirstlane(BLD1(rsrc(p.ctl), 0, A_SC1));
  const size_t bank = (ep & 1u) * BANK_BYTES;
  constexpr int slot = rank * (int)PEER_STRIDE;
  const int flag = (int)FLG_OFF + row * 64;
  const v4i raw0 = *reinterpret_cast<const v4i*>(p.x + elem);
  const v4i raw1 = *reinterpret_cast<const v4i*>(p.x + elem + 8);
  if (p.in_is_f16_x4) {
    *reinterpret_cast<v4i*>(const_cast<uint16_t*>(p.x) + elem) = {};
    *reinterpret_cast<v4i*>(const_cast<uint16_t*>(p.x) + elem + 8) = {};
  }
  auto decode = [&](uint32_t w) -> f32x2 {
    if (!p.in_is_f16_x4) return {bf2f(w & 0xffff), bf2f(w >> 16)};
    float lo, hi;
    asm("v_cvt_f32_f16 %0, %2\n\tv_cvt_f32_f16_sdwa %1, %2 src0_sel:WORD_1"
        : "=&v"(lo), "=v"(hi) : "v"(w));
    return {lo * 4.f, hi * 4.f};
  };
  float acc[16];
  const int lane = tid & 63;
  // The three independent links issue in flight together; there is no
  // bulk-mode AID work queue. Statically resolving the four ranks keeps
  // the peer descriptors scalar and avoids kernarg loads in the handshake.
#pragma unroll
  for (int d = 1; d < 4; ++d) {
    const int peer = rank ^ d;
    const auto dst = rsrc(p.ipc[peer] + bank);
    if constexpr (DIRECT) {
      BST4(raw0, dst, slot + row * 8192 + tid * 16, A_SYS);
      BST4(raw1, dst, slot + row * 8192 + tid * 16 + 4096, A_SYS);
    } else {
      const v2i vals = peer == 0 ? raw0.xy : peer == 1 ? raw0.zw : peer == 2 ? raw1.xy : raw1.zw;
      __builtin_amdgcn_raw_buffer_store_b64(vals, dst, slot + row * 2048 + tid * 8, 0, A_SYS);
    }
  }
  auto exchange = [&](int stage) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid < 3) {
      const int peer = rank ^ (tid + 1);
      auto* addr = p.ipc[peer] + bank + stage + slot + flag;
      asm volatile("global_store_dword %0, %1, off sc0 sc1" :: "v"(addr), "v"(ep) : "memory");
      const auto local = rsrc(p.ipc[rank] + bank + stage);
      const int peer_flag = peer * (int)PEER_STRIDE + flag;
      for (unsigned spin = 0;; ++spin) {
        asm volatile("" ::: "memory");
        if ((unsigned)BLD1(local, peer_flag, A_SYS) == ep) break;
        if (spin == (1u << 23)) {
          trip(p, __LINE__);
          break;
        }
      }
    }
    bar();
  };
  exchange(0);
  const auto local = rsrc(p.ipc[rank] + bank);
  if constexpr (!DIRECT) {
    const v2i self = rank == 0 ? raw0.xy : rank == 1 ? raw0.zw : rank == 2 ? raw1.xy : raw1.zw;
    f32x2 sum[2];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const v2i v = r == rank ? self : __builtin_amdgcn_raw_buffer_load_b64(local,
          r * (int)PEER_STRIDE + row * 2048 + tid * 8, 0, A_SYS);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const f32x2 y = decode(v[j]);
        sum[j] = r ? sum[j] + y : y;
      }
    }
    // Pack four signed values on a common binary grid; this avoids a
    // second FP8/int8 quantizer and its outlier-dependent rounding error.
    v2i value;
    int exponent = 0;
    if constexpr (FUSED == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j)
        value[j] = f2bf(sum[j].x) | (f2bf(sum[j].y) << 16);
    } else {
      float peak = fmaxf(fmaxf(fabsf(sum[0].x), fabsf(sum[0].y)),
                         fmaxf(fabsf(sum[1].x), fabsf(sum[1].y)));
      // FP8 bin boundaries need extra guard bits. Keep the same 9-byte
      // packet: one lane per eight sends the common exponent; its seven
      // neighbors use that byte for the low two bits of each mantissa.
      if constexpr (FUSED >= 3) peak = dpp_max8_f(peak);
      const bool extra = FUSED >= 3 && (lane & 7) != 0;
      const int precision = extra ? 16 : 14;
      exponent = max((int)(__float_as_uint(peak) >> 23) - precision, 1);
      const float inv = __uint_as_float((254 - exponent) << 23);
      int tails = 0;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int limit = extra ? 131071 : 32767;
        const int a = min(__float2int_rn(sum[j].x * inv), limit);
        const int b = min(__float2int_rn(sum[j].y * inv), limit);
        const int shift = extra ? 2 : 0;
        value[j] = ((a >> shift) & 0xffff) | ((unsigned)(b >> shift) << 16);
        tails |= ((a & 3) | ((b & 3) << 2)) << (4*j);
      }
      if (extra) exponent = tails;
    }
    const int wave = tid >> 6;
    constexpr int stripe = 512 + (FUSED ? 64 : 0);
    const int wave_off = (row * 4 + wave) * stripe;
#pragma unroll
    for (int d = 1; d < 4; ++d) {
      const auto dst = rsrc(p.ipc[rank ^ d] + bank + STAGE_BYTES);
      __builtin_amdgcn_raw_buffer_store_b64(value, dst, slot + wave_off + lane * 8, 0, A_SYS);
      if constexpr (FUSED) __builtin_amdgcn_raw_buffer_store_b8((uint8_t)exponent, dst,
          slot + wave_off + 512 + lane, 0, A_SYS);
    }
    exchange(STAGE_BYTES);
    const auto ag = rsrc(p.ipc[rank] + bank + STAGE_BYTES);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const v2i v = r == rank ? value : __builtin_amdgcn_raw_buffer_load_b64(ag,
          r * (int)PEER_STRIDE + wave_off + lane * 8, 0, A_SYS);
      const bool extra = FUSED >= 3 && (lane & 7) != 0;
      unsigned tag = 0;
      float scale = 1.f;
      if constexpr (FUSED != 0) {
        tag = r == rank ? exponent : (uint8_t)__builtin_amdgcn_raw_buffer_load_b8(ag,
            r * (int)PEER_STRIDE + wave_off + 512 + lane, 0, A_SYS);
        const unsigned ex = FUSED >= 3 ? __shfl(tag, lane & ~7) : tag;
        scale = __uint_as_float((extra ? max((int)ex - 2, 1) : ex) << 23);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if constexpr (FUSED == 0) {
          acc[4*r+2*j] = bf2f((uint32_t)v[j] & 0xffff);
          acc[4*r+2*j+1] = bf2f((uint32_t)v[j] >> 16);
        } else {
          int a = (int16_t)v[j], b = v[j] >> 16;
          if (extra) {
            a = a * 4 + ((tag >> (4*j)) & 3);
            b = b * 4 + ((tag >> (4*j+2)) & 3);
          }
          acc[4*r+2*j] = a * scale;
          acc[4*r+2*j+1] = b * scale;
        }
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int off = r * (int)PEER_STRIDE + row * 8192 + tid * 16;
      const v4i a = r == rank ? raw0 : BLD4(local, off, A_SYS);
      const v4i b = r == rank ? raw1 : BLD4(local, off + 4096, A_SYS);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const f32x2 v = decode((uint32_t)(j < 4 ? a[j] : b[j-4]));
        acc[2*j] = r ? acc[2*j] + v.x : v.x;
        acc[2*j+1] = r ? acc[2*j+1] + v.y : v.y;
      }
    }
  }
  auto* res = p.out_resid ? p.out_resid : const_cast<uint16_t*>(p.resid);
  if constexpr (FUSED >= 2) {
    __shared__ float sums[4], maxima[4];
    const v4i* g = reinterpret_cast<const v4i*>(p.gamma + tid * 16);
    fused_rmsnorm_row_4096<FUSED>(acc, p.resid, res, g[0], g[1], p.out,
        p.out_fp8, p.out_fp8_s, row, tid, p.eps, sums, maxima);
  } else if constexpr (FUSED == 1) {
    store_add_resid_16(acc, p.resid, res, p.out, elem);
  } else {
    store_bf16_16(p.out, elem, acc);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (!tid && atomic_inc_llc(p.ctl + 1) + 1u == (unsigned)(p.numel / 4096)) {
    const auto ctl = rsrc(p.ctl);
    BST1(0, ctl, 4, A_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    BST1(ep + 1u, ctl, 0, A_SC1);
  }
}

// Short TP8 collectives keep the whole row resident through the epilogue.
// DIRECT broadcasts the 16-bit row to all 7 peers (1 round-trip). STRIPED
// scatters 2 elems (1 uint32) per lane to each owner, reduces 8->1 in FP32,
// and all-gathers the 2-elem BF16 or FP32-grid sum (2x less wire traffic!).
template <int rank, bool DIRECT, int FUSED>
__global__ void __launch_bounds__(THREADS) row_ar_tp8_kernel(Params p) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int elem = row * 4096 + tid * 16;
  const unsigned ep = __builtin_amdgcn_readfirstlane(BLD1(rsrc(p.ctl), 0, A_SC1));
  const size_t bank = (ep & 1u) * BANK_BYTES;
  constexpr int slot = rank * (int)PEER_STRIDE;
  const int flag = (int)FLG_OFF + row * 64;
  const v4i raw0 = *reinterpret_cast<const v4i*>(p.x + elem);
  const v4i raw1 = *reinterpret_cast<const v4i*>(p.x + elem + 8);
  if (p.in_is_f16_x4) {
    *reinterpret_cast<v4i*>(const_cast<uint16_t*>(p.x) + elem) = {};
    *reinterpret_cast<v4i*>(const_cast<uint16_t*>(p.x) + elem + 8) = {};
  }
  auto decode = [&](uint32_t w) -> f32x2 {
    if (!p.in_is_f16_x4) return {bf2f(w & 0xffff), bf2f(w >> 16)};
    float lo, hi;
    asm("v_cvt_f32_f16 %0, %2\n\tv_cvt_f32_f16_sdwa %1, %2 src0_sel:WORD_1"
        : "=&v"(lo), "=v"(hi) : "v"(w));
    return {lo * 4.f, hi * 4.f};
  };
  auto pick_word = [&](int idx) -> int {
    switch (idx) {
      case 0: return raw0.x; case 1: return raw0.y; case 2: return raw0.z; case 3: return raw0.w;
      case 4: return raw1.x; case 5: return raw1.y; case 6: return raw1.z; default: return raw1.w;
    }
  };
  float acc[16];
#pragma unroll
  for (int d = 1; d < 8; ++d) {
    const int peer = rank ^ d;
    const auto dst = rsrc(p.ipc[peer] + bank);
    if constexpr (DIRECT) {
      BST4(raw0, dst, slot + row * 8192 + tid * 16, A_SYS);
      BST4(raw1, dst, slot + row * 8192 + tid * 16 + 4096, A_SYS);
    } else {
      BST1(pick_word(peer), dst, slot + row * 1024 + tid * 4, A_SYS);
    }
  }
  auto exchange = [&](int stage) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid < 7) {
      const int peer = rank ^ (tid + 1);
      auto* addr = p.ipc[peer] + bank + stage + slot + flag;
      asm volatile("global_store_dword %0, %1, off sc0 sc1" :: "v"(addr), "v"(ep) : "memory");
      const auto local = rsrc(p.ipc[rank] + bank + stage);
      const int peer_flag = peer * (int)PEER_STRIDE + flag;
      for (unsigned spin = 0;; ++spin) {
        asm volatile("" ::: "memory");
        if ((unsigned)BLD1(local, peer_flag, A_SYS) == ep) break;
        if (spin == (1u << 23)) {
          trip(p, __LINE__);
          break;
        }
      }
    }
    bar();
  };
  exchange(0);
  const auto local = rsrc(p.ipc[rank] + bank);
  if constexpr (!DIRECT) {
    const int self_w = pick_word(rank);
    f32x2 sum = {0.f, 0.f};
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const uint32_t w = (r == rank) ? (uint32_t)self_w
                                     : (uint32_t)BLD1(local, r * (int)PEER_STRIDE + row * 1024 + tid * 4, A_SYS);
      const f32x2 y = decode(w);
      sum = r ? (sum + y) : y;
    }
    const int bf_w = (int)(f2bf(sum.x) | (f2bf(sum.y) << 16));
    const v2i f32_v = {__float_as_int(sum.x), __float_as_int(sum.y)};
#pragma unroll
    for (int d = 1; d < 8; ++d) {
      const auto dst = rsrc(p.ipc[rank ^ d] + bank + STAGE_BYTES);
      if constexpr (FUSED == 0) {
        BST1(bf_w, dst, slot + row * 1024 + tid * 4, A_SYS);
      } else {
        __builtin_amdgcn_raw_buffer_store_b64(f32_v, dst, slot + row * 2048 + tid * 8, 0, A_SYS);
      }
    }
    exchange(STAGE_BYTES);
    const auto ag = rsrc(p.ipc[rank] + bank + STAGE_BYTES);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (FUSED == 0) {
        const uint32_t w = (r == rank) ? (uint32_t)bf_w
                                       : (uint32_t)BLD1(ag, r * (int)PEER_STRIDE + row * 1024 + tid * 4, A_SYS);
        acc[2 * r]     = bf2f(w & 0xffffu);
        acc[2 * r + 1] = bf2f(w >> 16);
      } else {
        const v2i v = (r == rank) ? f32_v
                                  : __builtin_amdgcn_raw_buffer_load_b64(ag, r * (int)PEER_STRIDE + row * 2048 + tid * 8, 0, A_SYS);
        acc[2 * r]     = __int_as_float(v.x);
        acc[2 * r + 1] = __int_as_float(v.y);
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int off = r * (int)PEER_STRIDE + row * 8192 + tid * 16;
      const v4i a = r == rank ? raw0 : BLD4(local, off, A_SYS);
      const v4i b = r == rank ? raw1 : BLD4(local, off + 4096, A_SYS);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const f32x2 v = decode((uint32_t)(j < 4 ? a[j] : b[j - 4]));
        acc[2 * j]     = r ? acc[2 * j] + v.x : v.x;
        acc[2 * j + 1] = r ? acc[2 * j + 1] + v.y : v.y;
      }
    }
  }
  auto* res = p.out_resid ? p.out_resid : const_cast<uint16_t*>(p.resid);
  if constexpr (FUSED >= 2) {
    __shared__ float sums[4], maxima[4];
    const v4i* g = reinterpret_cast<const v4i*>(p.gamma + tid * 16);
    fused_rmsnorm_row_4096<FUSED>(acc, p.resid, res, g[0], g[1], p.out,
        p.out_fp8, p.out_fp8_s, row, tid, p.eps, sums, maxima);
  } else if constexpr (FUSED == 1) {
    store_add_resid_16(acc, p.resid, res, p.out, elem);
  } else {
    store_bf16_16(p.out, elem, acc);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (!tid && atomic_inc_llc(p.ctl + 1) + 1u == (unsigned)(p.numel / 4096)) {
    const auto ctl = rsrc(p.ctl);
    BST1(0, ctl, 4, A_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    BST1(ep + 1u, ctl, 0, A_SC1);
  }
}

// ============================================================================
// Split-Phase Kernels (for single-GPU simulated TP4/TP8 round-trip testing
// without cross-rank live deadlock, using the EXACT same math & IPC layout!)
// ============================================================================
template <int MODE, int FUSED>
__global__ void __launch_bounds__(THREADS, 4) mimo_prefill_ar_phase1_rs_push_kernel(Params p) {
  const int tid = threadIdx.x, wg = blockIdx.x, n_wgs = gridDim.x;
  const int blk_in_wg = tid >> 3, lane8 = tid & 7;
  const unsigned ep = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 0, A_SC1));
  const size_t rs_base = (size_t)(ep & 1u) * BANK_BYTES;
  const int total_blks = p.numel >> 7;
  const int rank = p.rank, tp = p.tp;

  const int blks_per_row = (FUSED >= 2) ? (p.hidden >> 7) : 1;
  const int total_units = (FUSED >= 2) ? (total_blks / blks_per_row) : total_blks;

  const int base_u = total_units / tp;
  const int rem_u = total_units - base_u * tp;
  const int max_s_units = base_u + (rem_u > 0 ? 1 : 0);
  const int max_wg_units = (max_s_units + n_wgs - 1) / n_wgs;
  const int max_len = max_wg_units * blks_per_row;

  for (int step = blk_in_wg; step < max_len; step += 32) {
#pragma unroll 1
    for (int d = 1; d < tp; d++) {
      int peer = rank + d;
      if (peer >= tp) peer -= tp;
      int su_start, su_n, u_beg, u_end;
      rank_slice(total_units, tp, peer, su_start, su_n);
      wg_chunk(su_n, n_wgs, wg, u_beg, u_end);
      const int s_start = su_start * blks_per_row;
      const int b_beg = u_beg * blks_per_row;
      const int b_end = u_end * blks_per_row;
      const int lb = b_beg + step;
      if (lb < b_end) {
        const size_t g_elem = (size_t)(s_start + lb) * 128ull + (size_t)lane8 * 16ull;
        float v[16];
        load_input_16(p.x, g_elem, v, p.in_is_f16_x4);
        const auto r_dst = rsrc(p.ipc[peer] + rs_base + (size_t)rank * PEER_STRIDE);
        quant_and_store_16<MODE>(v, r_dst, lb, lane8);
      }
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
#pragma unroll 1
    for (int d = 1; d < tp; d++) {
      int peer = rank + d;
      if (peer >= tp) peer -= tp;
      const auto r_dst = rsrc(p.ipc[peer] + rs_base + (size_t)rank * PEER_STRIDE);
      BST1((int)ep, r_dst, (int)FLG_OFF + wg * 64, A_SYS);
    }
  }
}

template <int MODE, int FUSED>
__global__ void __launch_bounds__(THREADS, 4) mimo_prefill_ar_phase2_rs_reduce_ag_push_kernel(Params p) {
  const int tid = threadIdx.x, wg = blockIdx.x, n_wgs = gridDim.x;
  const int blk_in_wg = tid >> 3, lane8 = tid & 7;
  __shared__ float smem_wave[8];
  __shared__ float smem_am[8];
  const unsigned ep = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 0, A_SC1));
  const size_t bank_off = (size_t)(ep & 1u) * BANK_BYTES;
  const size_t rs_base = bank_off;
  const size_t ag_base = bank_off + STAGE_BYTES;
  const int total_blks = p.numel >> 7;
  const int rank = p.rank, tp = p.tp;

  const int blks_per_row = (FUSED >= 2) ? (p.hidden >> 7) : 1;
  const int total_units = (FUSED >= 2) ? (total_blks / blks_per_row) : total_blks;
  uint16_t* const out_res = (p.out_resid != nullptr) ? p.out_resid : const_cast<uint16_t*>(p.resid);

  int my_u_start, my_u_n, u_beg, u_end;
  rank_slice(total_units, tp, rank, my_u_start, my_u_n);
  wg_chunk(my_u_n, n_wgs, wg, u_beg, u_end);

  const auto r_loc_rs = rsrc(p.ipc[rank] + rs_base);
  if (tid < tp - 1) {
    int src = rank + 1 + tid;
    if (src >= tp) src -= tp;
    poll_peer_flag(p, r_loc_rs, src * (int)PEER_STRIDE + (int)FLG_OFF + wg * 64, ep, __LINE__);
  }
  bar();

  uint8_t* loc_rs_bank = p.ipc[rank] + rs_base;

  if constexpr (FUSED >= 2) {
    if (FUSED >= 3 || p.hidden == 4096) {
      const v4i g0 = *reinterpret_cast<const v4i*>(p.gamma + (size_t)tid * 16ull);
      const v4i g1 = *reinterpret_cast<const v4i*>(p.gamma + (size_t)tid * 16ull + 8ull);
      for (int ur = u_beg; ur < u_end; ur++) {
        const int lb = ur * 32 + blk_in_wg;
        const size_t row_base = (size_t)(my_u_start + ur) * 4096ull;
        const size_t g_elem = row_base + (size_t)tid * 16ull;
        float acc[16];
        load_input_16(p.x, g_elem, acc, p.in_is_f16_x4);
#pragma unroll 1
        for (int d = 1; d < tp; d++) {
          int src = rank + d;
          if (src >= tp) src -= tp;
          const auto r_src = rsrc(loc_rs_bank + (size_t)src * PEER_STRIDE);
          dequant_16<MODE, true>(acc, r_src, lb, lane8);
        }
        v4i pk;
        int lo_w;
        float sc;
        quant_pack_16<MODE>(acc, pk, lo_w, sc);
#pragma unroll 1
        for (int d = 1; d < tp; d++) {
          int peer = rank + d;
          if (peer >= tp) peer -= tp;
          const auto r_ag = rsrc(p.ipc[peer] + ag_base + (size_t)rank * PEER_STRIDE);
          BST4(pk, r_ag, lb * 128 + lane8 * 16, A_SYS);
          if constexpr (MODE == 1) {
            BST1(lo_w, r_ag, (int)LO2_OFF + lb * 32 + lane8 * 4, A_SYS);
          }
          if (lane8 == 0) {
            BST1(__float_as_int(sc), r_ag, (int)SC_OFF + lb * 4, A_SYS);
          }
        }
        fused_rmsnorm_row_4096<FUSED>(
            acc, p.resid, out_res, g0, g1, p.out, p.out_fp8, p.out_fp8_s,
            (size_t)(my_u_start + ur), tid, p.eps,
            smem_wave + ((ur & 1) << 2), smem_am + ((ur & 1) << 2));
      }
    } else {
      const float inv_h = 1.f / (float)p.hidden;
      for (int ur = u_beg; ur < u_end; ur++) {
        const size_t row_base = (size_t)(my_u_start + ur) * (size_t)p.hidden;
        float ss = 0.f;
        for (int b = blk_in_wg; b < blks_per_row; b += 32) {
          const int lb = ur * blks_per_row + b;
          const size_t col = (size_t)b * 128ull + (size_t)lane8 * 16ull;
          const size_t g_elem = row_base + col;
          float acc[16];
          load_input_16(p.x, g_elem, acc, p.in_is_f16_x4);
#pragma unroll 1
          for (int d = 1; d < tp; d++) {
            int src = rank + d;
            if (src >= tp) src -= tp;
            const auto r_src = rsrc(loc_rs_bank + (size_t)src * PEER_STRIDE);
            dequant_16<MODE, true>(acc, r_src, lb, lane8);
          }
          v4i pk;
          int lo_w;
          float sc;
          quant_pack_16<MODE>(acc, pk, lo_w, sc);
#pragma unroll 1
          for (int d = 1; d < tp; d++) {
            int peer = rank + d;
            if (peer >= tp) peer -= tp;
            const auto r_ag = rsrc(p.ipc[peer] + ag_base + (size_t)rank * PEER_STRIDE);
            BST4(pk, r_ag, lb * 128 + lane8 * 16, A_SYS);
            if constexpr (MODE == 1) {
              BST1(lo_w, r_ag, (int)LO2_OFF + lb * 32 + lane8 * 4, A_SYS);
            }
            if (lane8 == 0) {
              BST1(__float_as_int(sc), r_ag, (int)SC_OFF + lb * 4, A_SYS);
            }
          }
          float r[16];
          load_bf16_16(p.resid, g_elem, r);
#pragma unroll
          for (int i = 0; i < 16; i++) {
            acc[i] += r[i];
            ss += acc[i] * acc[i];
          }
          store_bf16_16(out_res, g_elem, acc);
        }
        ss = warp_sum64_f(ss);
        if ((tid & 63) == 0) smem_wave[tid >> 6] = ss;
        bar();
        const float inv_rms = rsqrtf((smem_wave[0] + smem_wave[1] + smem_wave[2] + smem_wave[3]) * inv_h + p.eps);
        for (int b = blk_in_wg; b < blks_per_row; b += 32) {
          const size_t col = (size_t)b * 128ull + (size_t)lane8 * 16ull;
          const size_t g_elem = row_base + col;
          float v[16], g[16];
          load_bf16_16(out_res, g_elem, v);
          load_bf16_16(p.gamma, col, g);
#pragma unroll
          for (int i = 0; i < 16; i++) v[i] = v[i] * inv_rms * g[i];
          store_bf16_16(p.out, g_elem, v);
        }
        bar();
      }
    }
  } else {
    const int my_start = my_u_start;
    const int b_beg = u_beg;
    const int b_end = u_end;
    for (int lb = b_beg + blk_in_wg; lb < b_end; lb += 32) {
      const size_t g_elem = (size_t)(my_start + lb) * 128ull + (size_t)lane8 * 16ull;
      float acc[16];
      load_input_16(p.x, g_elem, acc, p.in_is_f16_x4);
#pragma unroll 1
      for (int d = 1; d < tp; d++) {
        int src = rank + d;
        if (src >= tp) src -= tp;
        const auto r_src = rsrc(loc_rs_bank + (size_t)src * PEER_STRIDE);
        dequant_16<MODE, true>(acc, r_src, lb, lane8);
      }
      if constexpr (FUSED == 1) {
        store_add_resid_16(acc, p.resid, out_res, p.out, g_elem);
      } else {
        store_bf16_16(p.out, g_elem, acc);
      }

      v4i pk;
      int lo_w;
      float sc;
      quant_pack_16<MODE>(acc, pk, lo_w, sc);
#pragma unroll 1
      for (int d = 1; d < tp; d++) {
        int peer = rank + d;
        if (peer >= tp) peer -= tp;
        const auto r_ag = rsrc(p.ipc[peer] + ag_base + (size_t)rank * PEER_STRIDE);
        BST4(pk, r_ag, lb * 128 + lane8 * 16, A_SYS);
        if constexpr (MODE == 1) {
          BST1(lo_w, r_ag, (int)LO2_OFF + lb * 32 + lane8 * 4, A_SYS);
        }
        if (lane8 == 0) {
          BST1(__float_as_int(sc), r_ag, (int)SC_OFF + lb * 4, A_SYS);
        }
      }
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
#pragma unroll 1
    for (int d = 1; d < tp; d++) {
      int peer = rank + d;
      if (peer >= tp) peer -= tp;
      const auto r_ag = rsrc(p.ipc[peer] + ag_base + (size_t)rank * PEER_STRIDE);
      BST1((int)ep, r_ag, (int)FLG_OFF + wg * 64, A_SYS);
    }
  }
}

template <int MODE, int FUSED>
__global__ void __launch_bounds__(THREADS, 4) mimo_prefill_ar_phase3_ag_pull_kernel(Params p) {
  const int tid = threadIdx.x, wg = blockIdx.x, n_wgs = gridDim.x;
  const int blk_in_wg = tid >> 3, lane8 = tid & 7;
  __shared__ float smem_wave[8];
  __shared__ float smem_am[8];
  const unsigned ep = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 0, A_SC1));
  const size_t ag_base = (size_t)(ep & 1u) * BANK_BYTES + STAGE_BYTES;
  const int total_blks = p.numel >> 7;
  const int rank = p.rank, tp = p.tp;

  const int blks_per_row = (FUSED >= 2) ? (p.hidden >> 7) : 1;
  const int total_units = (FUSED >= 2) ? (total_blks / blks_per_row) : total_blks;
  uint16_t* const out_res = (p.out_resid != nullptr) ? p.out_resid : const_cast<uint16_t*>(p.resid);

  uint8_t* loc_ag_bank = p.ipc[rank] + ag_base;
  v4i g0 = {0, 0, 0, 0}, g1 = {0, 0, 0, 0};
  if constexpr (FUSED >= 2) {
    if (FUSED >= 3 || p.hidden == 4096) {
      g0 = *reinterpret_cast<const v4i*>(p.gamma + (size_t)tid * 16ull);
      g1 = *reinterpret_cast<const v4i*>(p.gamma + (size_t)tid * 16ull + 8ull);
    }
  }
#pragma unroll 1
  for (int d = 1; d < tp; d++) {
    int src = rank + d;
    if (src >= tp) src -= tp;
    int su_start, su_n, u_beg, u_end;
    rank_slice(total_units, tp, src, su_start, su_n);
    wg_chunk(su_n, n_wgs, wg, u_beg, u_end);
    const auto r_src = rsrc(loc_ag_bank + (size_t)src * PEER_STRIDE);
    if (tid == 0) {
      poll_peer_flag(p, r_src, (int)FLG_OFF + wg * 64, ep, __LINE__);
    }
    bar();
    if constexpr (FUSED >= 2) {
      if (FUSED >= 3 || p.hidden == 4096) {
        for (int ur = u_beg; ur < u_end; ur++) {
          const int lb = ur * 32 + blk_in_wg;
          float v[16];
          dequant_16<MODE, false>(v, r_src, lb, lane8);
          fused_rmsnorm_row_4096<FUSED>(
              v, p.resid, out_res, g0, g1, p.out, p.out_fp8, p.out_fp8_s,
              (size_t)(su_start + ur), tid, p.eps,
              smem_wave + ((ur & 1) << 2), smem_am + ((ur & 1) << 2));
        }
      } else {
        const float inv_h = 1.f / (float)p.hidden;
        for (int ur = u_beg; ur < u_end; ur++) {
          const size_t row_base = (size_t)(su_start + ur) * (size_t)p.hidden;
          float ss = 0.f;
          for (int b = blk_in_wg; b < blks_per_row; b += 32) {
            const int lb = ur * blks_per_row + b;
            const size_t col = (size_t)b * 128ull + (size_t)lane8 * 16ull;
            const size_t g_elem = row_base + col;
            float v[16], r[16];
            dequant_16<MODE, false>(v, r_src, lb, lane8);
            load_bf16_16(p.resid, g_elem, r);
#pragma unroll
            for (int i = 0; i < 16; i++) {
              v[i] += r[i];
              ss += v[i] * v[i];
            }
            store_bf16_16(out_res, g_elem, v);
          }
          ss = warp_sum64_f(ss);
          if ((tid & 63) == 0) smem_wave[tid >> 6] = ss;
          bar();
          const float inv_rms = rsqrtf((smem_wave[0] + smem_wave[1] + smem_wave[2] + smem_wave[3]) * inv_h + p.eps);
          for (int b = blk_in_wg; b < blks_per_row; b += 32) {
            const size_t col = (size_t)b * 128ull + (size_t)lane8 * 16ull;
            const size_t g_elem = row_base + col;
            float v[16], g[16];
            load_bf16_16(out_res, g_elem, v);
            load_bf16_16(p.gamma, col, g);
#pragma unroll
            for (int i = 0; i < 16; i++) v[i] = v[i] * inv_rms * g[i];
            store_bf16_16(p.out, g_elem, v);
          }
          bar();
        }
      }
    } else {
      const int s_start = su_start;
      const int b_beg = u_beg;
      const int b_end = u_end;
      for (int lb = b_beg + blk_in_wg; lb < b_end; lb += 32) {
        const size_t g_elem = (size_t)(s_start + lb) * 128ull + (size_t)lane8 * 16ull;
        float v[16];
        dequant_16<MODE, false>(v, r_src, lb, lane8);
        if constexpr (FUSED == 1) {
          store_add_resid_16(v, p.resid, out_res, p.out, g_elem);
        } else {
          store_bf16_16(p.out, g_elem, v);
        }
      }
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    const unsigned prev = atomic_inc_llc(p.ctl + 1);
    if (prev + 1u == (unsigned)n_wgs) {
      const auto r_ctl = rsrc(p.ctl);
      BST1(0, r_ctl, 4, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      BST1((int)(ep + 1u), r_ctl, 0, A_SC1);
    }
  }
}

}  // namespace mimo_prefill_ar

extern "C" int mimo_prefill_ar_params_size() { return (int)sizeof(mimo_prefill_ar::Params); }
extern "C" size_t mimo_prefill_ar_ipc_bytes() { return mimo_prefill_ar::IPC_BYTES; }
extern "C" int mimo_prefill_ar_set_guard(void* record) { return tile_guard::set_record(record); }

static inline int compute_grid_wgs(const mimo_prefill_ar::Params& p) {
  int wgs = (p.grid_wgs > 0) ? p.grid_wgs : mimo_prefill_ar::TILE_WGS_DEFAULT;
  if (wgs > mimo_prefill_ar::MAX_TILES) wgs = mimo_prefill_ar::MAX_TILES;
  if (wgs < 1) wgs = 1;
  return wgs;
}

static inline int validate_params(const mimo_prefill_ar::Params& p) {
  if (p.numel <= 0 || p.numel > mimo_prefill_ar::MAX_ELEMS || (p.numel & 127) != 0) return -1;
  if (p.tp != mimo_prefill_ar::TP || p.rank < 0 || p.rank >= p.tp) return -2;
  if (p.mode < 0 || p.mode > 2) return -3;
  if (p.fused_op < 0 || p.fused_op > 4) return -5;
  if ((p.fused_op == 1 || p.fused_op == 2 || p.fused_op == 4) && p.resid == nullptr) return -6;
  if (p.fused_op >= 2) {
    if (p.gamma == nullptr) return -7;
    if (p.hidden <= 0 || (p.hidden & 127) != 0 || (p.numel % p.hidden) != 0) return -8;
  }
  if (p.fused_op >= 3) {
    if (p.hidden != 4096 || p.out_fp8 == nullptr || p.out_fp8_s == nullptr) return -9;
    if (p.fused_op == 4 && p.out == nullptr) return -10;
  }
  return 0;
}

extern "C" int dsv41_prefill_ar_mhc_params_size() { return sizeof(mimo_prefill_ar::MhcParams); }

extern "C" int dsv41_prefill_ar_mhc_launch(const void* params_ptr, void* stream) {
  using namespace mimo_prefill_ar;
  if (!params_ptr) return -1;
  const auto& a = *static_cast<const MhcParams*>(params_ptr);
  const auto& p = a.ar;
  // Plain AR partitions blocks, not rows. Without this divisibility, some
  // blocks would silently change reducing rank (and FP8 rounding).
  if (p.numel <= 0 || p.numel > MAX_ELEMS || p.numel % (TP*5120) || p.hidden != 5120 ||
      p.tp != TP || unsigned(p.rank) >= TP || p.mode != 2 || p.fused_op != 5) return -2;
  if (!p.ctl || !p.x || !p.resid || !p.out_resid || !a.mixes_raw || !a.res_rsqrt_in ||
      !a.hc_scale || !a.hc_base || bool(p.out_fp8) != bool(p.out_fp8_s) ||
      bool(a.xq_eo_out) != bool(a.xs_eo_out) || ((!p.gamma) && (p.out_fp8 || a.xq_eo_out))) return -3;
  for (auto base : p.ipc) if (!base) return -3;
  const int wgs = compute_grid_wgs(p);
  const bool route = wgs >= TP && (wgs & (TP-1)) == 0;
  (void)hipGetLastError();
  const int rows = p.numel / 5120;
  static_assert(768 / TP <= MAX_TILES, "one flag per row of a rank slice");
  if (p.routing_mode != 2 && wgs >= 256 && rows >= 256 && rows <= 768) {
    // gfx942 fits two 640-thread or four 256/320-thread row WGs per CU
    // (10,464 bytes LDS each). Keep wide WGs for a short grid; TP4 also
    // benefits from the wider epilogue through its second resident row.
    if constexpr (TP == 4) {
      if (rows <= MAX_TILES) {
        dsv41_ar_mhc_rows_preload<640><<<rows,640,0,(hipStream_t)stream>>>(a);
      } else if (rows <= 2*MAX_TILES) {
        dsv41_ar_mhc_rows<640><<<rows,640,0,(hipStream_t)stream>>>(a);
      } else {
        dsv41_ar_mhc_rows<320><<<rows,320,0,(hipStream_t)stream>>>(a);
      }
    } else {
      // Real 8-GPU xGMI sweep: <640> wins M=384/512 (2 WGs/CU), <320> wins M=256 and M>=640 (4 WGs/CU).
      if (rows > MAX_TILES && rows <= 2*MAX_TILES) {
        dsv41_ar_mhc_rows<640><<<rows,640,0,(hipStream_t)stream>>>(a);
      } else {
        dsv41_ar_mhc_rows<320><<<rows,320,0,(hipStream_t)stream>>>(a);
      }
    }
#if FURNACE_TILE_TP == 8
  } else if (p.routing_mode != 2 && wgs >= 256 && rows > 768) {
    // Rate-limit system-scope writes independently of the wide mHC grid.
    // TP8 gfx942: the longer 4K+ routed slices benefit from 128 producers;
    // shorter routed slices and uniform scatter saturate earlier.
    if (p.routing_mode == 1) {
      const int transport_wgs = rows >= 4096 ? 128 : 80;
      dsv41_ar_mhc_transport<true><<<transport_wgs,THREADS,0,(hipStream_t)stream>>>(p);
    } else {
      dsv41_ar_mhc_transport<false><<<80,THREADS,0,(hipStream_t)stream>>>(p);
    }
    const auto rc = hipGetLastError();
    if (rc != hipSuccess) return rc;
    dsv41_ar_mhc_gather<<<rows,320,0,(hipStream_t)stream>>>(a);
#endif
  } else if (route && p.routing_mode == 2)
    dsv41_ar_mhc_kernel<true,true><<<wgs,THREADS,0,(hipStream_t)stream>>>(a);
  else if (route && p.routing_mode == 1)
    dsv41_ar_mhc_kernel<true,false><<<wgs,THREADS,0,(hipStream_t)stream>>>(a);
  else
    dsv41_ar_mhc_kernel<false,false><<<wgs,THREADS,0,(hipStream_t)stream>>>(a);
  return (int)hipGetLastError();
}

#define DISPATCH_MODE_FUSED_ONE(KERNEL_FN, MODE_V, FUSED_C, WGS, STREAM, P)                  \
  do {                                                                                       \
    if ((MODE_V) == 0)                                                                       \
      hipLaunchKernelGGL((KERNEL_FN<0, FUSED_C>), dim3(WGS), dim3(mimo_prefill_ar::THREADS), \
                         0, (hipStream_t)(STREAM), (P));                                     \
    else if ((MODE_V) == 1)                                                                  \
      hipLaunchKernelGGL((KERNEL_FN<1, FUSED_C>), dim3(WGS), dim3(mimo_prefill_ar::THREADS), \
                         0, (hipStream_t)(STREAM), (P));                                     \
    else                                                                                     \
      hipLaunchKernelGGL((KERNEL_FN<2, FUSED_C>), dim3(WGS), dim3(mimo_prefill_ar::THREADS), \
                         0, (hipStream_t)(STREAM), (P));                                     \
  } while (0)

#define DISPATCH_MODE_FUSED(KERNEL_FN, MODE_V, FUSED_V, WGS, STREAM, P)                      \
  do {                                                                                       \
    if ((FUSED_V) == 0)                                                                      \
      DISPATCH_MODE_FUSED_ONE(KERNEL_FN, MODE_V, 0, WGS, STREAM, P);                         \
    else if ((FUSED_V) == 1)                                                                 \
      DISPATCH_MODE_FUSED_ONE(KERNEL_FN, MODE_V, 1, WGS, STREAM, P);                         \
    else if ((FUSED_V) == 2)                                                                 \
      DISPATCH_MODE_FUSED_ONE(KERNEL_FN, MODE_V, 2, WGS, STREAM, P);                         \
    else if ((FUSED_V) == 3)                                                                 \
      DISPATCH_MODE_FUSED_ONE(KERNEL_FN, MODE_V, 3, WGS, STREAM, P);                         \
    else                                                                                     \
      DISPATCH_MODE_FUSED_ONE(KERNEL_FN, MODE_V, 4, WGS, STREAM, P);                         \
  } while (0)

template <int R, bool DIRECT>
static inline void launch_rows(const mimo_prefill_ar::Params& p, void* stream) {
#define ROW_CASE(F) case F: hipLaunchKernelGGL((mimo_prefill_ar::row_ar_kernel<R,DIRECT,F>), \
    dim3(p.numel / 4096), dim3(mimo_prefill_ar::THREADS), 0, (hipStream_t)stream, p); break
  switch (p.fused_op) {
    ROW_CASE(0); ROW_CASE(1); ROW_CASE(2); ROW_CASE(3); ROW_CASE(4);
  }
#undef ROW_CASE
}

template <int R, bool DIRECT>
static inline void launch_rows_tp8_one(const mimo_prefill_ar::Params& p, void* stream) {
#define ROW8_CASE(F) case F: hipLaunchKernelGGL((mimo_prefill_ar::row_ar_tp8_kernel<R,DIRECT,F>), \
    dim3(p.numel / 4096), dim3(mimo_prefill_ar::THREADS), 0, (hipStream_t)stream, p); break
  switch (p.fused_op) {
    ROW8_CASE(0); ROW8_CASE(1); ROW8_CASE(2); ROW8_CASE(3); ROW8_CASE(4);
  }
#undef ROW8_CASE
}

template <bool DIRECT>
static inline void launch_rows_tp4(const mimo_prefill_ar::Params& p, void* stream) {
  switch (p.rank) {
    case 0: launch_rows<0, DIRECT>(p, stream); break;
    case 1: launch_rows<1, DIRECT>(p, stream); break;
    case 2: launch_rows<2, DIRECT>(p, stream); break;
    case 3: launch_rows<3, DIRECT>(p, stream); break;
  }
}

template <bool DIRECT>
static inline void launch_rows_tp8(const mimo_prefill_ar::Params& p, void* stream) {
  switch (p.rank) {
    case 0: launch_rows_tp8_one<0, DIRECT>(p, stream); break;
    case 1: launch_rows_tp8_one<1, DIRECT>(p, stream); break;
    case 2: launch_rows_tp8_one<2, DIRECT>(p, stream); break;
    case 3: launch_rows_tp8_one<3, DIRECT>(p, stream); break;
    case 4: launch_rows_tp8_one<4, DIRECT>(p, stream); break;
    case 5: launch_rows_tp8_one<5, DIRECT>(p, stream); break;
    case 6: launch_rows_tp8_one<6, DIRECT>(p, stream); break;
    case 7: launch_rows_tp8_one<7, DIRECT>(p, stream); break;
  }
}

extern "C" int mimo_prefill_ar_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_prefill_ar::Params*>(params_ptr);
  const int vrc = validate_params(p);
  if (vrc != 0) return vrc;
  (void)hipGetLastError();
  if constexpr (mimo_prefill_ar::TP == 4) {
    if (p.hidden == 4096 && p.numel <= 128 * 4096 && !(p.numel & 4095) &&
        p.mode != 1 && (p.routing_mode == 0 || p.routing_mode == 1)) {
      // Direct saves a rendezvous for short rows; beyond the crossover
      // the three copies of each raw input cost more than a striped AG.
      const int direct_rows = p.fused_op >= 3 ? 24 : 16;
      if (p.numel <= direct_rows * 4096) launch_rows_tp4<true>(p, stream);
      else launch_rows_tp4<false>(p, stream);
      return (int)hipGetLastError();
    }
  } else if constexpr (mimo_prefill_ar::TP == 8) {
    if (p.hidden == 4096 && p.numel <= 256 * 4096 && !(p.numel & 4095) &&
        p.mode != 1 && (p.routing_mode == 0 || p.routing_mode == 1)) {
      // Direct broadcasts raw 16-bit inputs in 1 round-trip for short rows;
      // striped scatters 1/8th per peer then gathers reduced sums up to M=256.
      const int direct_rows = 16;
      if (p.numel <= direct_rows * 4096) launch_rows_tp8<true>(p, stream);
      else launch_rows_tp8<false>(p, stream);
      return (int)hipGetLastError();
    }
  }
  const int wgs = compute_grid_wgs(p);
  const bool can_route = wgs >= mimo_prefill_ar::TP && (wgs & (mimo_prefill_ar::TP - 1)) == 0;
  if (can_route && p.routing_mode == 2) {
    DISPATCH_MODE_FUSED(mimo_prefill_ar::mimo_prefill_ar_rs_ag_staged_kernel, p.mode, p.fused_op, wgs, stream, p);
  } else if (can_route && p.routing_mode == 1) {
    DISPATCH_MODE_FUSED(mimo_prefill_ar::mimo_prefill_ar_rs_ag_routed_kernel, p.mode, p.fused_op, wgs, stream, p);
  } else {
    DISPATCH_MODE_FUSED(mimo_prefill_ar::mimo_prefill_ar_rs_ag_kernel, p.mode, p.fused_op, wgs, stream, p);
  }
  return (int)hipGetLastError();
}

extern "C" int mimo_prefill_ar_phase_launch(const void* params_ptr, int phase, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_prefill_ar::Params*>(params_ptr);
  const int vrc = validate_params(p);
  if (vrc != 0) return vrc;
  (void)hipGetLastError();
  const int wgs = compute_grid_wgs(p);
  if (phase == 1) {
    DISPATCH_MODE_FUSED(mimo_prefill_ar::mimo_prefill_ar_phase1_rs_push_kernel, p.mode, p.fused_op, wgs, stream, p);
  } else if (phase == 2) {
    DISPATCH_MODE_FUSED(mimo_prefill_ar::mimo_prefill_ar_phase2_rs_reduce_ag_push_kernel, p.mode, p.fused_op, wgs, stream, p);
  } else if (phase == 3) {
    DISPATCH_MODE_FUSED(mimo_prefill_ar::mimo_prefill_ar_phase3_ag_pull_kernel, p.mode, p.fused_op, wgs, stream, p);
  } else {
    return -4;
  }
  return (int)hipGetLastError();
}
