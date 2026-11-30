// SPDX-License-Identifier: Apache-2.0
// V4 Optimized Fused BF16 o_proj + xGMI TP all-reduce + residual add + post_attention_layernorm
// (+ optional blk128 FP8-eo quant for V14 MoE) for MiMo-V2.6 on gfx942 (TP4: K=2048, TP8: K=1024; H=4096).
//
// Drop-in replacement for mimo_xgpu_o.hip (identical Params ABI, IPC_BYTES, workspace buffers, and C exports).
// Key V4 fast16 optimizations (bit-exact vs V10 across M=1..16, K=2048/4096/5120):
//   1. 2-deep pipelined weight+activation prefetch loop in producers (60 VGPRs, 0 spills, 8 waves/SIMD!).
//   2. Async producer epoch read (no initial bar() stall; wave 0 reads ctl[0] while all 4 waves issue GEMM).
//   3. Early wave exit for producer waves 1..3 after LDS store+bar() (eliminates 2nd producer bar()).
//   4. Reducer pre-issues cold-HBM resid & gamma loads before s_epoch bar() and defers res_out write past
//      the cross-WG RMS sync barrier (hiding resid/gamma HBM latency behind producer execution).
//   5. 64B cache-line-isolated ss_tag (stride 16 u32 inside existing 2*144*32 ss_tag buffer) + wave-0-only
//      tag polling (cuts cross-XCD L2 polling traffic 4x and eliminates false sharing).
//   6. M<=8 dispatch uses 16 reducer WGs (272 WGs total, 2x fewer ss_tag flags) and M=9..16 uses 32 reducer
//      WGs (288 WGs total, 1-pass per row) — optimal at every batch size M=1..16!
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_tp.cuh"
#include "megakernel_tile_guard.cuh"

namespace mimo_xgpu_o {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "mimo_xgpu_o requires TP4 or TP8");
constexpr int H = SPEC_HIDDEN;                     // 4096
constexpr int KO = SPEC_HEADS * SPEC_VHEAD;        // 2048 (TP4) or 1024 (TP8)
constexpr int I_LOC = SPEC_DENSE_I_TOTAL / TP;
constexpr int TW = 16;                             // cols per o_proj producer WG (1 MFMA N-tile)
constexpr int NTILE = H / TW;                      // 256 producer WGs
constexpr int CW = 128;                            // cols per blk128 chunk (8 producer tiles)
constexpr int NCH = H / CW;                        // 32 blk128 chunks
constexpr int GRID = NTILE + NCH;                  // 288 WGs (M=9..16)
constexpr int GRID_16RED = NTILE + (NCH / 2);      // 272 WGs (M=1..8)
constexpr int MMAX_LEGACY = 144;                   // Legacy M<=16 & sibling-kernel IPC stride (draft_mlp_fp8, persistent_layer)
constexpr int MMAX = 512;                          // High-batch support: bs=1..64, M=1..512
static_assert(H % 128 == 0 && KO % 256 == 0, "mimo_xgpu_o alignment");
static_assert(MMAX_LEGACY * NCH >= NCH * 16, "ss_tag must hold 64B-padded tags");

enum { A_SC1 = 16, A_SYS = 17 };

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef short v4s __attribute__((ext_vector_type(4)));
constexpr int ROUTER_E = 256;
constexpr int ROUTER_TOPK = 8;
// Legacy IPC layout (exact match for M<=16 fast16, mimo_draft_mlp_fp8, and mimo_persistent_layer):
constexpr int PAYLOAD_BYTES = MMAX_LEGACY * H * 2;
constexpr int FLAG_BYTES = NTILE * 4;
constexpr int FAST16_FLAG_OFF = 262144;            // >= 16 * 4096 * 2 (131072 B); 256 * 64B padded flags = 16384 B
constexpr int PEER_STRIDE = PAYLOAD_BYTES + FLAG_BYTES;
constexpr int SLOT_BYTES = TP * PEER_STRIDE;
constexpr size_t LEGACY_IPC_BYTES = 2 * (size_t)SLOT_BYTES;
// High-batch IPC layout appended after legacy region (2x smaller INT8 blk16 payload for M>=64,
// or BF16 payload for M=17..63; supports up to MMAX=512 rows cleanly!).
// Also includes a tiny 1.08 MB local activation-quant scratch at HI_XQ_OFF (for W8A8 Stage 0 -> Stage 1,
// zero extra workspace allocations or Params ABI changes!).
constexpr size_t HI_IPC_OFF = (LEGACY_IPC_BYTES + 255ull) & ~255ull;
constexpr int HI_BF16_BYTES = MMAX * H * 2;                     // 4,194,304 B (512 * 4096 * 2)
constexpr int HI_Q_BYTES = MMAX * H;                            // 2,097,152 B (512 * 4096 * 1)
constexpr int HI_QSC_OFF = HI_Q_BYTES;                          // [MMAX, NTILE] bf16 blk16 scales (262,144 B)
constexpr int HI_FLAG_OFF = HI_BF16_BYTES;                      // 4,194,304 B
constexpr int HI_FLAG_BYTES = NTILE * 64;                       // 256 * 64B = 16,384 B (up to 16 M-blocks x 256 tiles)
constexpr int HI_PEER_STRIDE = HI_FLAG_OFF + HI_FLAG_BYTES;     // 4,210,688 B (64B aligned)
constexpr int HI_SLOT_BYTES = TP * HI_PEER_STRIDE;
constexpr size_t HI_XQ_OFF = HI_IPC_OFF + 2 * (size_t)HI_SLOT_BYTES;
constexpr int HI_XQ_BYTES = MMAX * KO;                          // 1,048,576 B (512 * 2048 int8)
constexpr int HI_XS_BYTES = MMAX * (KO / 128) * 4;              // 32,768 B (512 * 16 fp32)
constexpr size_t IPC_BYTES = HI_XQ_OFF + (size_t)HI_XQ_BYTES + (size_t)HI_XS_BYTES;
static_assert(FAST16_FLAG_OFF >= 16 * H * 2 && FAST16_FLAG_OFF + NTILE * 64 <= PAYLOAD_BYTES,
              "fast16 64B-padded flags must fit cleanly inside PEER_STRIDE");
static_assert(HI_QSC_OFF + MMAX * NTILE * 2 <= HI_FLAG_OFF,
              "quantized IPC payload + blk16 scales must fit before HI_FLAG_OFF");
// TP8 high-batch (M >= 192) 2-stage INT8 Reduce-Scatter + BF16 All-Gather sub-offsets inside HI_PEER_STRIDE:
//   RS INT8 partials: [0 .. 64*4096 = 262,144 B)
//   RS blk16 scales:  [262,144 .. 294,912 B)
//   AG BF16 rows:     [2,621,440 .. 3,145,728 B) (64 owned rows x 4096 x 2 B = 512 KB per owner)
//   AG row flags:     [3,145,728 .. 3,149,824 B) (64 owned rows x 64B cache-line-isolated flags)
//   RS tile flags:    [HI_FLAG_OFF .. HI_PEER_STRIDE) (unchanged!)
constexpr int HI_RS_Q_BYTES = (MMAX / 8) * H;                   // 262,144 B (64 * 4096)
constexpr int HI_RS_QSC_OFF = HI_RS_Q_BYTES;                    // 262,144 B
constexpr int HI_AG_BF16_OFF = 2621440;                         // 2.5 MB (64B aligned)
constexpr int HI_AG_FLAG_OFF = HI_AG_BF16_OFF + (MMAX / 8) * H * 2;  // 3,145,728 B (64B aligned)
static_assert(HI_RS_QSC_OFF + (MMAX / 8) * NTILE * 2 <= HI_AG_BF16_OFF,
              "TP8 RS INT8 payload + scales must fit before HI_AG_BF16_OFF");
static_assert(HI_AG_FLAG_OFF + (MMAX / 8) * 64 <= HI_FLAG_OFF,
              "TP8 AG BF16 payload + flags must fit before HI_FLAG_OFF");
struct Params {
  uint8_t* ipc[TP];           // peer IPC buffers: [2][TP][MMAX*H*2 B payload + NTILE*4 B flags]
  const uint16_t* attn_out;   // [M, KO] bf16
  const uint16_t* w_pack;     // [NTILE=256, KO/64, 2, 4, 16, 8] bf16
  const uint16_t* w_scale;    // optional [NTILE=256, K/128, 16] bf16 block-128 scales for W8A16 (0 = BF16)
  const uint16_t* resid;      // [M, H] bf16
  const uint16_t* gamma;      // [H] bf16
  uint16_t* res_out;          // [M, H] bf16
  uint16_t* norm_out;         // [M, H] bf16
  uint32_t* xq_eo;            // optional [M, 32, 32] uint32 blk128 FP8-eo for V14 MoE (0 = disabled)
  float* xs_eo;               // optional [M, 32] fp32 blk128 scales for V14 MoE
  float* ss_buf;              // [2 * MMAX * NCH] fp32
  unsigned* ss_tag;           // [2 * MMAX * NCH] uint32
  unsigned* ctl;              // [64]: ctl[0]=epoch (init 1), ctl[2]=router_epoch (init 0), ctl[3]=rowpar_rtr_epoch (init 0), ctl[63]=trips
  int rank;
  int tp;
  int M;
  float eps;
};

struct RouterParams {
  Params base;
  const uint16_t* router_w;     // [256, 4096] bf16 (raw or preshuffled [16, 128, 64, 8])
  const float* router_bias;     // [256] fp32
  const int* valid_rows;        // optional [1] int32 (0 = all M rows valid)
  int* ids;                     // [M, 8] int32
  float* tw;                    // [M, 8] fp32
  int* num_grps;                // [1] int32
  int* grp_exp;                 // [128] int32
  int* grp_cnt;                 // [128] int32
  int* grp_slots;               // [128 * 16] int32
  float* router_part;           // [2 * 16 * 256] fp32 (double-buffered by epoch parity, zeroed by consumer)
  unsigned* router_flags;       // [256 * 16] uint32: [0..63]=V5/M16 norm_rdy/cons_rdy, [64..79]=V5/M16 rtr_done, [96..223]=M8 RowPar norm_rdy, [224..255]=M8 RowPar rtr_done
  int router_packed;            // 1 if router_w is preshuffled via mimo_moe_preshuffle_router, else 0
  int _pad;
};
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}
#define BLD(r, off, aux) __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD2(r, off, aux) __builtin_amdgcn_raw_buffer_load_b64((r), (off), 0, (aux))
#define BLD1(r, off, aux) __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ uint32_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ v4s s01(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s s23(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory"); }
__device__ __forceinline__ float wave_sum64(float v) {
  v += __shfl_xor(v, 1); v += __shfl_xor(v, 2); v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8); v += __shfl_xor(v, 16); v += __shfl_xor(v, 32);
  return v;
}
__device__ __forceinline__ float wave_sum32(float v) {
  v += __shfl_xor(v, 1); v += __shfl_xor(v, 2); v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8); v += __shfl_xor(v, 16);
  return v;
}
__device__ __forceinline__ float wave_sum16(float v) {
  v += __shfl_xor(v, 1); v += __shfl_xor(v, 2); v += __shfl_xor(v, 4); v += __shfl_xor(v, 8);
  return v;
}
__device__ __forceinline__ long lo64(v4i v) { return __builtin_bit_cast(long, (v2i){v.x, v.y}); }
__device__ __forceinline__ long hi64(v4i v) { return __builtin_bit_cast(long, (v2i){v.z, v.w}); }
__device__ __forceinline__ int pack4_i8(float f0, float f1, float f2, float f3) {
  int i0 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f0)));
  int i1 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f1)));
  int i2 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f2)));
  int i3 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f3)));
  return (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
}
__device__ __forceinline__ float dpp_max16_f(float v) {
  float r = v;
  asm volatile(
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n"
      : "+v"(r));
  return r;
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
__device__ __attribute__((noinline, cold)) void trip(const Params& p, unsigned line) {
  atomicAdd(p.ctl + 63, 1u);
  tile_guard::trip(tile_guard::XGPU, line);
}

// Signed INT8x4 -> BF16x4 exact register unpack via hardware SDWA sext + v_cvt_f32_i32 + v_perm_b32.
// Every integer in [-127, 127] is 100% bit-exact in BF16 (top 16 bits of FP32).
__device__ __forceinline__ v4s unpack_i8x4_bf16(int w) {
  float f0, f1, f2, f3;
  asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0" : "=v"(f0) : "v"(w));
  asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1" : "=v"(f1) : "v"(w));
  asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2" : "=v"(f2) : "v"(w));
  asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3" : "=v"(f3) : "v"(w));
  const int lo = (int)__builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
  const int hi = (int)__builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
  return __builtin_bit_cast(v4s, (v2i){lo, hi});
}

// V5 Fast-Path (M <= 16, no fused router):
//   - 64B cache-line-isolated IPC flags inside unused PEER_STRIDE tail (FAST16_FLAG_OFF + b * 64)
//   - Eliminates redundant per-lane valid ? a : 0 mask in producer MFMA loop
//   - Overlaps res_out HBM stores with ss_tag cross-WG polling
//   - RED_WGS = 16 for M <= 8 (272 WGs x 256T); RED_WGS = 32 for M = 9..16 (288 WGs x 256T)
template <int KO_T, int X_STRIDE = KO_T, bool HAS_RESID = true, int RED_WGS = 32>
__global__ void __launch_bounds__(256, 2) mimo_xgpu_o_fast16_kernel(Params p) {
  __shared__ union {
    float red[4][16][16];
    float inv_rms[16];
  } sm;
  __shared__ unsigned s_epoch;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;

  if (b < NTILE) {
    unsigned my_epoch = 0;
    if (tid == 0) my_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);

    const int kg = lane >> 4, c = lane & 15;
    constexpr int KW = KO_T / 4, NB = KW / 64, KBLOCKS = KO_T / 64;
    const auto rx = rsrc(p.attn_out);
    const auto rw = rsrc(p.w_pack + ((size_t)b * KBLOCKS + (size_t)(wave * NB)) * 1024);
    const int row_c = (c < p.M) ? c : 0;
    const int x_base = (row_c * X_STRIDE + (HAS_RESID ? 0 : p.rank * KO_T) + wave * KW + kg * 8) * 2;

    v4f acc = {0.f, 0.f, 0.f, 0.f};
    v4i w0[2], w1[2], a0[2], a1[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      w0[j] = BLD(rw, j * 2048 + lane * 16, 2);
      w1[j] = BLD(rw, j * 2048 + 1024 + lane * 16, 2);
      a0[j] = BLD(rx, x_base + j * 128, 0);
      a1[j] = BLD(rx, x_base + j * 128 + 64, 0);
    }
#pragma unroll
    for (int blk = 0; blk < NB; blk++) {
      const int j = blk & 1;
      __builtin_amdgcn_sched_barrier(0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0[j]), s01(w0[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0[j]), s23(w0[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1[j]), s01(w1[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1[j]), s23(w1[j]), acc, 0, 0, 0);
      if (blk + 2 < NB) {
        w0[j] = BLD(rw, (blk + 2) * 2048 + lane * 16, 2);
        w1[j] = BLD(rw, (blk + 2) * 2048 + 1024 + lane * 16, 2);
        a0[j] = BLD(rx, x_base + (blk + 2) * 128, 0);
        a1[j] = BLD(rx, x_base + (blk + 2) * 128 + 64, 0);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) sm.red[wave][kg * 4 + r][c] = acc[r];
    bar();
    if (wave != 0) return;
    const unsigned epoch = __builtin_amdgcn_readfirstlane(my_epoch);
    const int par = (int)(epoch & 1u);
    if (lane < p.M * 2) {
      const int r_loc = lane >> 1, h8 = lane & 1;
      v4i pk;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
        const float s0 = sm.red[0][r_loc][c0] + sm.red[1][r_loc][c0] + sm.red[2][r_loc][c0] + sm.red[3][r_loc][c0];
        const float s1 = sm.red[0][r_loc][c1] + sm.red[1][r_loc][c1] + sm.red[2][r_loc][c1] + sm.red[3][r_loc][c1];
        pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
      }
      const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_loc * H + b * 16 + h8 * 8) * 2;
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp) {
          if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SC1);
          else __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SYS);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) {
      const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + b * 64;
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SYS);
      }
    }
  } else {
    const int c = b - NTILE;
    if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);

    if constexpr (RED_WGS == 16) {
      // M <= 8 fast path: 16 reducer WGs (each handles 2 blk128 chunks = 256 cols, 1-pass for M<=8!)
      const int ch_sub = wave >> 1;      // 0 or 1
      const int c_blk = c * 2 + ch_sub;  // 0..31
      const int w_loc = wave & 1;        // 0 or 1
      const int col8 = lane & 15;
      const int gcol = c_blk * CW + col8 * 8;
      const int sub_row = w_loc * 4 + (lane >> 4); // 0..7

      // Pre-issue cold-HBM resid & gamma loads WHILE s_epoch loads & producers execute!
      v4i res_pk = {0, 0, 0, 0}, gam_pk = {0, 0, 0, 0};
      if (sub_row < p.M) {
        if constexpr (HAS_RESID) res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)sub_row * H + gcol);
        gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
      }
      bar();
      const unsigned epoch = s_epoch;
      const int par = (int)(epoch & 1u);
      const auto r_loc = rsrc(p.ipc[p.rank]);
      const auto r_ss = rsrc(p.ss_buf + par * MMAX * NCH);
      const auto r_tag = rsrc(p.ss_tag + par * MMAX * NCH);

      // TP4: 16 tiles * 4 peers = 64 lanes (exact 1 wave!); TP8: 16 tiles * 8 peers = 128 lanes (2 waves!)
      if (tid < p.tp * 16) {
        const int src = tid >> 4, tl = c * 16 + (tid & 15);
        const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FAST16_FLAG_OFF + tl * 64;
        unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) {
            trip(p, __LINE__);
            break;
          }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(r_loc, foff, A_SYS);
        }
      }
      bar();

      v4i out_res = {0, 0, 0, 0};
      if (sub_row < p.M) {
        float s0[4], s1[4];
        if constexpr (HAS_RESID) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
            s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; i++) { s0[i] = 0.f; s1[i] = 0.f; }
        }
#pragma unroll
        for (int src = 0; src < TP; src++) {
          if (src < p.tp) {
            const int off = par * SLOT_BYTES + src * PEER_STRIDE + (sub_row * H + gcol) * 2;
            const v4i pk = (src == p.rank) ? BLD(r_loc, off, A_SC1) : BLD(r_loc, off, A_SYS);
#pragma unroll
            for (int i = 0; i < 4; i++) {
              s0[i] += bf2f((uint32_t)pk[i] & 0xffffu);
              s1[i] += bf2f((uint32_t)pk[i] >> 16);
            }
          }
        }
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
          out_res[i] = (int)(b0 | (b1 << 16));
          const float f0 = bf2f(b0), f1 = bf2f(b1);
          ss += f0 * f0 + f1 * f1;
        }
        ss = wave_sum16(ss);
        if (col8 == 0) {
          __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ss), r_ss, (sub_row * NCH + c_blk) * 4, 0, A_SC1);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      // 64B cache-line-isolated ss_tag (stride 16 u32) + wave-0-only poll of 16 flags!
      if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_tag, c * 64, 0, A_SC1);
      if (sub_row < p.M) {
        if constexpr (HAS_RESID) {
          *reinterpret_cast<v4i*>(p.res_out + (size_t)sub_row * H + gcol) = out_res;
        }
      }
      if (wave == 0) {
        const int ch16 = lane & 15;
        unsigned tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
        for (int spin = 0; __any(tg != epoch); spin++) {
          if (spin > (1 << 20)) {
            if (lane == 0) trip(p, __LINE__);
            break;
          }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          if (tg != epoch) tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
        }
      }
      bar();
      {
        // All 8 rows (M <= 8) computed in 1 parallel shot (256 threads = 8 rows x 32 chunks)!
        const int r_id = tid >> 5, ch = tid & 31;
        if (r_id < p.M) {
          const float tot = wave_sum32(__int_as_float(BLD1(r_ss, (r_id * NCH + ch) * 4, A_SC1)));
          if (ch == 0) sm.inv_rms[r_id] = rsqrtf(tot / (float)H + p.eps);
        }
      }
      bar();
      if (sub_row < p.M) {
        const float ir = sm.inv_rms[sub_row];
        v4i out_n;
        float nf[8];
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t b0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
          const uint32_t b1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
          out_n[i] = (int)(b0 | (b1 << 16));
          nf[2 * i] = bf2f(b0);
          nf[2 * i + 1] = bf2f(b1);
          am = fmaxf(am, fmaxf(fabsf(nf[2 * i]), fabsf(nf[2 * i + 1])));
        }
        *reinterpret_cast<v4i*>(p.norm_out + (size_t)sub_row * H + gcol) = out_n;
        if (p.xq_eo) {
          am = fmaxf(am, __shfl_xor(am, 1));
          am = fmaxf(am, __shfl_xor(am, 2));
          am = fmaxf(am, __shfl_xor(am, 4));
          am = fmaxf(am, __shfl_xor(am, 8));
          const float sc = fmaxf(am, 1e-10f) / 240.f;
          const float inv = 1.f / sc;
          if (col8 == 0) p.xs_eo[(size_t)sub_row * NCH + c_blk] = sc;
          const int kb = col8 >> 2;
          const int kg_i = col8 & 3;
          uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
          uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
          uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
          uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
          uint32_t* dst = p.xq_eo + ((size_t)sub_row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2;
          *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
        }
      }
      if (c == 0 && tid == 0) {
        __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    } else {
      // M = 9..16 fast path: 32 reducer WGs (1-pass for all 16 rows!)
      const int sub_row = wave * 4 + (lane >> 4), col8 = lane & 15, gcol = c * CW + col8 * 8;
      v4i res_pk = {0, 0, 0, 0}, gam_pk = {0, 0, 0, 0};
      if (sub_row < p.M) {
        if constexpr (HAS_RESID) res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)sub_row * H + gcol);
        gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
      }
      bar();
      const unsigned epoch = s_epoch;
      const int par = (int)(epoch & 1u);
      const auto r_loc = rsrc(p.ipc[p.rank]);
      const auto r_ss = rsrc(p.ss_buf + par * MMAX * NCH);
      const auto r_tag = rsrc(p.ss_tag + par * MMAX * NCH);

      if (wave == 0 && lane < p.tp * 8) {
        const int src = lane >> 3, tl = c * 8 + (lane & 7);
        const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FAST16_FLAG_OFF + tl * 64;
        unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) {
            trip(p, __LINE__);
            break;
          }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(r_loc, foff, A_SYS);
        }
      }
      bar();

      v4i out_res = {0, 0, 0, 0};
      if (sub_row < p.M) {
        float s0[4], s1[4];
        if constexpr (HAS_RESID) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
            s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; i++) { s0[i] = 0.f; s1[i] = 0.f; }
        }
#pragma unroll
        for (int src = 0; src < TP; src++) {
          if (src < p.tp) {
            const int off = par * SLOT_BYTES + src * PEER_STRIDE + (sub_row * H + gcol) * 2;
            const v4i pk = (src == p.rank) ? BLD(r_loc, off, A_SC1) : BLD(r_loc, off, A_SYS);
#pragma unroll
            for (int i = 0; i < 4; i++) {
              s0[i] += bf2f((uint32_t)pk[i] & 0xffffu);
              s1[i] += bf2f((uint32_t)pk[i] >> 16);
            }
          }
        }
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
          out_res[i] = (int)(b0 | (b1 << 16));
          const float f0 = bf2f(b0), f1 = bf2f(b1);
          ss += f0 * f0 + f1 * f1;
        }
        ss = wave_sum16(ss);
        if (col8 == 0) {
          __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ss), r_ss, (sub_row * NCH + c) * 4, 0, A_SC1);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_tag, c * 64, 0, A_SC1);
      if (sub_row < p.M) {
        if constexpr (HAS_RESID) {
          *reinterpret_cast<v4i*>(p.res_out + (size_t)sub_row * H + gcol) = out_res;
        }
      }
      if (wave == 0) {
        const int ch = lane & 31;
        unsigned tg = (unsigned)BLD1(r_tag, ch * 64, A_SC1);
        for (int spin = 0; __any(tg != epoch); spin++) {
          if (spin > (1 << 20)) {
            if (lane == 0) trip(p, __LINE__);
            break;
          }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          if (tg != epoch) tg = (unsigned)BLD1(r_tag, ch * 64, A_SC1);
        }
      }
      bar();
      {
        const int ch = tid & 31;
        for (int m_base = 0; m_base < p.M; m_base += 8) {
          const int r_id = min(m_base + (tid >> 5), p.M - 1);
          const float tot = wave_sum32(__int_as_float(BLD1(r_ss, (r_id * NCH + ch) * 4, A_SC1)));
          if (ch == 0 && (m_base + (tid >> 5)) < p.M) {
            sm.inv_rms[m_base + (tid >> 5)] = rsqrtf(tot / (float)H + p.eps);
          }
        }
      }
      bar();
      if (sub_row < p.M) {
        const float ir = sm.inv_rms[sub_row];
        v4i out_n;
        float nf[8];
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t b0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
          const uint32_t b1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
          out_n[i] = (int)(b0 | (b1 << 16));
          nf[2 * i] = bf2f(b0);
          nf[2 * i + 1] = bf2f(b1);
          am = fmaxf(am, fmaxf(fabsf(nf[2 * i]), fabsf(nf[2 * i + 1])));
        }
        *reinterpret_cast<v4i*>(p.norm_out + (size_t)sub_row * H + gcol) = out_n;
        if (p.xq_eo) {
          am = fmaxf(am, __shfl_xor(am, 1));
          am = fmaxf(am, __shfl_xor(am, 2));
          am = fmaxf(am, __shfl_xor(am, 4));
          am = fmaxf(am, __shfl_xor(am, 8));
          const float sc = fmaxf(am, 1e-10f) / 240.f;
          const float inv = 1.f / sc;
          if (col8 == 0) p.xs_eo[(size_t)sub_row * NCH + c] = sc;
          const int kb = col8 >> 2;
          const int kg_i = col8 & 3;
          uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
          uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
          uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
          uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
          uint32_t* dst = p.xq_eo + ((size_t)sub_row * NCH + c) * 32 + (kg_i * 4 + kb) * 2;
          *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
        }
      }
      if (c == 0 && tid == 0) {
        __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
}

// V5 Fast-Path for M = 9..16 (no router): 272 WGs x 512T (16 reducers x 512T = 1 pass for all 16 rows!)
template <int KO_T, int X_STRIDE = KO_T, bool HAS_RESID = true>
__global__ void __launch_bounds__(512, 2) mimo_xgpu_o_fast16_512t_kernel(Params p) {
  __shared__ union {
    float red[8][16][16];
    float inv_rms[16];
  } sm;
  __shared__ unsigned s_epoch;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;

  if (b < NTILE) {
    unsigned my_epoch = 0;
    if (tid == 0) my_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);

    const int kg = lane >> 4, c = lane & 15;
    constexpr int KW = KO_T / 8, NB = KW / 64, KBLOCKS = KO_T / 64;
    const int row_c = (c < p.M) ? c : 0;
    const auto rx = rsrc(p.attn_out);
    const auto rw = rsrc(p.w_pack + ((size_t)b * KBLOCKS + (size_t)(wave * NB)) * 1024);
    const int x_base = (row_c * X_STRIDE + (HAS_RESID ? 0 : p.rank * KO_T) + wave * KW + kg * 8) * 2;

    v4f acc = {0.f, 0.f, 0.f, 0.f};
    v4i w0[2], w1[2], a0[2], a1[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      w0[j] = BLD(rw, j * 2048 + lane * 16, 2);
      w1[j] = BLD(rw, j * 2048 + 1024 + lane * 16, 2);
      a0[j] = BLD(rx, x_base + j * 128, 0);
      a1[j] = BLD(rx, x_base + j * 128 + 64, 0);
    }
#pragma unroll
    for (int blk = 0; blk < NB; blk++) {
      const int j = blk & 1;
      __builtin_amdgcn_sched_barrier(0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0[j]), s01(w0[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0[j]), s23(w0[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1[j]), s01(w1[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1[j]), s23(w1[j]), acc, 0, 0, 0);
      if (blk + 2 < NB) {
        w0[j] = BLD(rw, (blk + 2) * 2048 + lane * 16, 2);
        w1[j] = BLD(rw, (blk + 2) * 2048 + 1024 + lane * 16, 2);
        a0[j] = BLD(rx, x_base + (blk + 2) * 128, 0);
        a1[j] = BLD(rx, x_base + (blk + 2) * 128 + 64, 0);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) sm.red[wave][kg * 4 + r][c] = acc[r];
    bar();
    if (wave != 0) return;
    const unsigned epoch = __builtin_amdgcn_readfirstlane(my_epoch);
    const int par = (int)(epoch & 1u);
    if (lane < p.M * 2) {
      const int r_loc = lane >> 1, h8 = lane & 1;
      v4i pk;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
        const float s0 = (sm.red[0][r_loc][c0] + sm.red[1][r_loc][c0] + sm.red[2][r_loc][c0] + sm.red[3][r_loc][c0])
                       + (sm.red[4][r_loc][c0] + sm.red[5][r_loc][c0] + sm.red[6][r_loc][c0] + sm.red[7][r_loc][c0]);
        const float s1 = (sm.red[0][r_loc][c1] + sm.red[1][r_loc][c1] + sm.red[2][r_loc][c1] + sm.red[3][r_loc][c1])
                       + (sm.red[4][r_loc][c1] + sm.red[5][r_loc][c1] + sm.red[6][r_loc][c1] + sm.red[7][r_loc][c1]);
        pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
      }
      const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_loc * H + b * 16 + h8 * 8) * 2;
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp) {
          if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SC1);
          else __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SYS);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) {
      const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + b * 64;
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SYS);
      }
    }
  } else {
    const int c = b - NTILE;
    if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);
    const int ch_sub = wave >> 2, c_blk = c * 2 + ch_sub, w_loc = wave & 3;
    const int col8 = lane & 15, gcol = c_blk * CW + col8 * 8, sub_row = w_loc * 4 + (lane >> 4);
    v4i res_pk = {0, 0, 0, 0}, gam_pk = {0, 0, 0, 0};
    if (sub_row < p.M) {
      if constexpr (HAS_RESID) res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)sub_row * H + gcol);
      gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
    }
    bar();
    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);
    const auto r_loc = rsrc(p.ipc[p.rank]);
    const auto r_ss = rsrc(p.ss_buf + par * MMAX * NCH);
    const auto r_tag = rsrc(p.ss_tag + par * MMAX * NCH);
    if (tid < p.tp * 16) {
      const int src = tid >> 4, tl = c * 16 + (tid & 15);
      const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FAST16_FLAG_OFF + tl * 64;
      unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_loc, foff, A_SYS);
      }
    }
    bar();
    v4i out_res = {0, 0, 0, 0};
    if (sub_row < p.M) {
      float s0[4], s1[4];
      if constexpr (HAS_RESID) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
          s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) { s0[i] = 0.f; s1[i] = 0.f; }
      }
#pragma unroll
      for (int src = 0; src < TP; src++) {
        if (src < p.tp) {
          const int off = par * SLOT_BYTES + src * PEER_STRIDE + (sub_row * H + gcol) * 2;
          const v4i pk = (src == p.rank) ? BLD(r_loc, off, A_SC1) : BLD(r_loc, off, A_SYS);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            s0[i] += bf2f((uint32_t)pk[i] & 0xffffu);
            s1[i] += bf2f((uint32_t)pk[i] >> 16);
          }
        }
      }
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
        out_res[i] = (int)(b0 | (b1 << 16));
        const float f0 = bf2f(b0), f1 = bf2f(b1);
        ss += f0 * f0 + f1 * f1;
      }
      ss = wave_sum16(ss);
      if (col8 == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ss), r_ss, (sub_row * NCH + c_blk) * 4, 0, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_tag, c * 64, 0, A_SC1);
    if (sub_row < p.M) {
      if constexpr (HAS_RESID) {
        *reinterpret_cast<v4i*>(p.res_out + (size_t)sub_row * H + gcol) = out_res;
      }
    }
    if (wave == 0) {
      const int ch16 = lane & 15;
      unsigned tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
      for (int spin = 0; __any(tg != epoch); spin++) {
        if (spin > (1 << 20)) {
          if (lane == 0) trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        if (tg != epoch) tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
      }
    }
    bar();
    {
      const int r_id = tid >> 5, ch = tid & 31;
      if (r_id < p.M) {
        const float tot = wave_sum32(__int_as_float(BLD1(r_ss, (r_id * NCH + ch) * 4, A_SC1)));
        if (ch == 0) sm.inv_rms[r_id] = rsqrtf(tot / (float)H + p.eps);
      }
    }
    bar();
    if (sub_row < p.M) {
      const float ir = sm.inv_rms[sub_row];
      v4i out_n;
      float nf[8];
      float am = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
        const uint32_t b1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
        out_n[i] = (int)(b0 | (b1 << 16));
        nf[2 * i] = bf2f(b0);
        nf[2 * i + 1] = bf2f(b1);
        am = fmaxf(am, fmaxf(fabsf(nf[2 * i]), fabsf(nf[2 * i + 1])));
      }
      *reinterpret_cast<v4i*>(p.norm_out + (size_t)sub_row * H + gcol) = out_n;
      if (p.xq_eo) {
        am = fmaxf(am, __shfl_xor(am, 1));
        am = fmaxf(am, __shfl_xor(am, 2));
        am = fmaxf(am, __shfl_xor(am, 4));
        am = fmaxf(am, __shfl_xor(am, 8));
        const float sc = fmaxf(am, 1e-10f) / 240.f;
        const float inv = 1.f / sc;
        if (col8 == 0) p.xs_eo[(size_t)sub_row * NCH + c_blk] = sc;
        const int kb = col8 >> 2;
        const int kg_i = col8 & 3;
        uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
        uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
        uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
        uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
        uint32_t* dst = p.xq_eo + ((size_t)sub_row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2;
        *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
      }
    }
    if (c == 0 && tid == 0) {
      __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

// ============================================================================
// V5 Fused o_proj + xGMI AR + RMSNorm + blk128 FP8-eo + Exact MiMo MoE Router
//   - 272 WGs x 512T (256 producers + 16 reducers), 0 spills!
//   - Idle producer WGs pre-load 2 MB router_w from cold HBM into VGPRs while
//     reducers wait on xGMI + RMSNorm, then execute exact [M,4096]x[4096,256]
//     MFMA on L2-hot norm_out (each split waits ONLY on its matching reducer!).
//   - Exact bit-parity with v15_router_fused_1cons_bf16 (presorted-4 + DPP top-8
//     + 4-wave LDS bucket group-build into ids/tw/num_grps/grp_exp/grp_cnt/grp_slots).
//   - M8_FAST=true  (M<=8):  1 row/wave in reducers + 1 consumer WG (8 waves = 8 rows).
//   - M8_FAST=false (M=9..16): v4i 1-pass reducer + 4 parallel consumer WGs.
// ============================================================================
__device__ __forceinline__ void rtr_fadd_llc(float* ptr, float val) {
  asm volatile("global_atomic_add_f32 %0, %1, off sc1" :: "v"(ptr), "v"(val) : "memory");
}
__device__ __forceinline__ void rtr_inc_llc(unsigned* ptr) {
  unsigned one = 1u;
  asm volatile("global_atomic_add %0, %1, off sc1" :: "v"(ptr), "v"(one) : "memory");
}
__device__ __forceinline__ unsigned rtr_inc_ret_llc(unsigned* ptr) {
  unsigned old_val, one = 1u;
  asm volatile("global_atomic_add %0, %1, %2, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
               : "=v"(old_val) : "v"(ptr), "v"(one) : "memory");
  return old_val;
}
__device__ __forceinline__ unsigned rtr_load_llc(const unsigned* ptr) {
  unsigned val;
  asm volatile("global_load_dword %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)" : "=v"(val) : "v"(ptr) : "memory");
  return val;
}
__device__ __forceinline__ void rtr_store_llc(unsigned* ptr, unsigned val) {
  asm volatile("global_store_dword %0, %1, off sc0 sc1" :: "v"(ptr), "v"(val) : "memory");
}
__device__ __forceinline__ float rtr_wave64_max_dpp(float v) {
  float out = v;
  asm volatile(
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_shr:1 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_shr:2 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_shr:4 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_shr:8 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa\n"
      "s_nop 1\n"
      "v_max_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc\n"
      : "+v"(out));
  return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(out), 63));
}
__device__ __forceinline__ void rtr_cswap(float& a, float& b, int& ia, int& ib, float& ga, float& gb) {
  bool sw = (b > a);
  float ta = sw ? b : a, tb = sw ? a : b;
  int tia = sw ? ib : ia, tib = sw ? ia : ib;
  float tga = sw ? gb : ga, tgb = sw ? ga : gb;
  a = ta; b = tb; ia = tia; ib = tib; ga = tga; gb = tgb;
}
__device__ __forceinline__ void rtr_cswap_nog(float& a, float& b, int& ia, int& ib) {
  bool sw = (b > a);
  float ta = sw ? b : a, tb = sw ? a : b;
  int tia = sw ? ib : ia, tib = sw ? ia : ib;
  a = ta; b = tb; ia = tia; ib = tib;
}
__device__ __forceinline__ void rtr_exact_presort_top8(
    float sc0, float sc1, float sc2, float sc3,
    float g0, float g1, float g2, float g3,
    int lane, int& out_id, float& out_sg, float& total) {
  constexpr float NEG_INF = -3.402823466e+38f;
  int id0 = lane * 4 + 0, id1 = lane * 4 + 1, id2 = lane * 4 + 2, id3 = lane * 4 + 3;
  rtr_cswap(sc0, sc1, id0, id1, g0, g1);
  rtr_cswap(sc2, sc3, id2, id3, g2, g3);
  rtr_cswap(sc0, sc2, id0, id2, g0, g2);
  rtr_cswap(sc1, sc3, id1, id3, g1, g3);
  rtr_cswap(sc1, sc2, id1, id2, g1, g2);
  total = 0.f; out_id = -1; out_sg = 0.f;
#pragma unroll
  for (int slot = 0; slot < ROUTER_TOPK; slot++) {
    float gm = rtr_wave64_max_dpp(sc0);
    int win = __ffsll(__ballot(sc0 == gm)) - 1;
    int win_id = __builtin_amdgcn_readlane(id0, win);
    float win_sg = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(g0), win));
    total += win_sg;
    if (lane == slot) {
      out_id = win_id;
      out_sg = win_sg;
    }
    bool iw = (lane == win);
    sc0 = iw ? sc1 : sc0; sc1 = iw ? sc2 : sc1; sc2 = iw ? sc3 : sc2; sc3 = iw ? NEG_INF : sc3;
    id0 = iw ? id1 : id0; id1 = iw ? id2 : id1; id2 = iw ? id3 : id2;
    g0  = iw ? g1  : g0;  g1  = iw ? g2  : g1;  g2  = iw ? g3  : g2;
  }
}

template <bool M8_FAST, bool ROUTER_PACKED>
__global__ void __launch_bounds__(512, 2) mimo_xgpu_o_fast16_router_kernel(RouterParams rp) {
  constexpr int N_CONS = M8_FAST ? 1 : 4;
  const Params& p = rp.base;
  __shared__ union {
    float red[8][16][16];
    float inv_rms[16];
    struct {
      uint32_t cnt[ROUTER_E];
      uint8_t slots[ROUTER_E][16];
      uint32_t ng_done;
    } grp;
  } sm;
  __shared__ unsigned s_epoch;
  __shared__ unsigned s_next_ep;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;

  if (b < NTILE) {
    unsigned my_epoch = 0;
    if (tid == 0) {
      my_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);
      s_epoch = my_epoch;
    }
    const int kg = lane >> 4, c = lane & 15;
    constexpr int KW = KO / 8, NB = KW / 64, KBLOCKS = KO / 64;
    const int row_c = (c < p.M) ? c : 0;
    const auto rx = rsrc(p.attn_out);
    const auto rw = rsrc(p.w_pack + ((size_t)b * KBLOCKS + (size_t)(wave * NB)) * 1024);
    const int x_base = (row_c * KO + wave * KW + kg * 8) * 2;

    v4f acc = {0.f, 0.f, 0.f, 0.f};
    v4i w0[2], w1[2], a0[2], a1[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      w0[j] = BLD(rw, j * 2048 + lane * 16, 2);
      w1[j] = BLD(rw, j * 2048 + 1024 + lane * 16, 2);
      a0[j] = BLD(rx, x_base + j * 128, 0);
      a1[j] = BLD(rx, x_base + j * 128 + 64, 0);
    }
#pragma unroll
    for (int blk = 0; blk < NB; blk++) {
      const int j = blk & 1;
      __builtin_amdgcn_sched_barrier(0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0[j]), s01(w0[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0[j]), s23(w0[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1[j]), s01(w1[j]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1[j]), s23(w1[j]), acc, 0, 0, 0);
      if (blk + 2 < NB) {
        w0[j] = BLD(rw, (blk + 2) * 2048 + lane * 16, 2);
        w1[j] = BLD(rw, (blk + 2) * 2048 + 1024 + lane * 16, 2);
        a0[j] = BLD(rx, x_base + (blk + 2) * 128, 0);
        a1[j] = BLD(rx, x_base + (blk + 2) * 128 + 64, 0);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) sm.red[wave][kg * 4 + r][c] = acc[r];
    bar();

    if (wave == 0) {
      const unsigned epoch = __builtin_amdgcn_readfirstlane(my_epoch);
      const int par = (int)(epoch & 1u);
      if (lane < p.M * 2) {
        const int r_loc = lane >> 1, h8 = lane & 1;
        v4i pk;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
          const float s0 = (sm.red[0][r_loc][c0] + sm.red[1][r_loc][c0] + sm.red[2][r_loc][c0] + sm.red[3][r_loc][c0])
                         + (sm.red[4][r_loc][c0] + sm.red[5][r_loc][c0] + sm.red[6][r_loc][c0] + sm.red[7][r_loc][c0]);
          const float s1 = (sm.red[0][r_loc][c1] + sm.red[1][r_loc][c1] + sm.red[2][r_loc][c1] + sm.red[3][r_loc][c1])
                         + (sm.red[4][r_loc][c1] + sm.red[5][r_loc][c1] + sm.red[6][r_loc][c1] + sm.red[7][r_loc][c1]);
          pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
        }
        const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_loc * H + b * 16 + h8 * 8) * 2;
#pragma unroll
        for (int peer = 0; peer < TP; peer++) {
          if (peer < p.tp) {
            if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SC1);
            else __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SYS);
          }
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + b * 64;
#pragma unroll
        for (int peer = 0; peer < TP; peer++) {
          if (peer < p.tp) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SYS);
        }
      }
    }

    // Fused router producer: pre-load router_w into VGPRs while waiting on reducer `split`!
    const int split = b & 15, nt = b >> 4;
    const int k0_32 = split * 8 + wave;
    const int k0 = k0_32 * 32 + kg * 8;
    v4i rw0;
    if constexpr (ROUTER_PACKED) {
      const auto rrw = rsrc(rp.router_w + ((size_t)nt * 128 + k0_32) * 64 * 8);
      rw0 = BLD(rrw, lane * 16, 2);
    } else {
      const int expert = nt * 16 + c;
      const auto rrw = rsrc(rp.router_w);
      rw0 = BLD(rrw, ((size_t)expert * H + k0) * 2, 2);
    }

    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);
    const auto r_rflg = rsrc(rp.router_flags + par * 32 * 16);
    if (tid == 0) {
      unsigned nr = (unsigned)BLD1(r_rflg, split * 64, A_SC1);
      for (int spin = 0; nr != epoch; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_s_sleep(8);
        nr = (unsigned)BLD1(r_rflg, split * 64, A_SC1);
      }
    }
    bar();

    const auto rn = rsrc(p.norm_out);
    const v4i na = BLD(rn, (row_c * H + k0) * 2, A_SC1);
    v4f rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(na), s01(rw0), (v4f){0.f, 0.f, 0.f, 0.f}, 0, 0, 0);
    rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(na), s23(rw0), rsum, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < 4; r++) sm.red[wave][kg * 4 + r][c] = rsum[r];
    bar();

    if (wave != 0) return;
    float* rp_par = rp.router_part + par * 16 * ROUTER_E;
    const int col = lane & 15, r_in4 = lane >> 4;
    for (int rb = 0; rb < p.M; rb += 4) {
      const int outrow = rb + r_in4;
      if (outrow < p.M) {
        const float val = (sm.red[0][outrow][col] + sm.red[1][outrow][col] + sm.red[2][outrow][col] + sm.red[3][outrow][col])
                        + (sm.red[4][outrow][col] + sm.red[5][outrow][col] + sm.red[6][outrow][col] + sm.red[7][outrow][col]);
        rtr_fadd_llc(rp_par + (size_t)outrow * ROUTER_E + nt * 16 + col, val);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) rtr_inc_llc(rp.router_flags + 2 * 32 * 16 + nt * 16);
    return;
  }

  // 16 Reducer WGs (c = 0..15)
  const int c = b - NTILE;
  if (tid == 0) {
    s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);
    if (c < N_CONS) s_next_ep = rtr_load_llc(p.ctl + 2) + 1u;
  }
  v4f bias4 = {0.f, 0.f, 0.f, 0.f};
  int vr_val = p.M;
  if (c < N_CONS) {
    bias4 = *reinterpret_cast<const v4f*>(rp.router_bias + lane * 4);
    if (rp.valid_rows) vr_val = rp.valid_rows[0];
  }

  unsigned epoch;
  int par;
  if constexpr (M8_FAST) {
    const int sub_row = wave, gcol = c * 256 + lane * 4, c_blk = c * 2 + (lane >> 5), col4 = lane & 31;
    v2i res_pk = {0, 0}, gam_pk = {0, 0};
    if (sub_row < p.M) {
      res_pk = *reinterpret_cast<const v2i*>(p.resid + (size_t)sub_row * H + gcol);
      gam_pk = *reinterpret_cast<const v2i*>(p.gamma + gcol);
    }
    bar();
    epoch = s_epoch;
    par = (int)(epoch & 1u);
    const auto r_loc = rsrc(p.ipc[p.rank]);
    const auto r_ss = rsrc(p.ss_buf + par * MMAX * NCH);
    const auto r_tag = rsrc(p.ss_tag + par * MMAX * NCH);
    if (tid < p.tp * 16) {
      const int src = tid >> 4, tl = c * 16 + (tid & 15);
      const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FAST16_FLAG_OFF + tl * 64;
      unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_loc, foff, A_SYS);
      }
    }
    bar();
    v2i out_res = {0, 0};
    if (sub_row < p.M) {
      float s0[2], s1[2];
      s0[0] = bf2f((uint32_t)res_pk[0] & 0xffffu); s1[0] = bf2f((uint32_t)res_pk[0] >> 16);
      s0[1] = bf2f((uint32_t)res_pk[1] & 0xffffu); s1[1] = bf2f((uint32_t)res_pk[1] >> 16);
#pragma unroll
      for (int src = 0; src < TP; src++) {
        if (src < p.tp) {
          const int off = par * SLOT_BYTES + src * PEER_STRIDE + (sub_row * H + gcol) * 2;
          const v2i pk = (src == p.rank) ? BLD2(r_loc, off, A_SC1) : BLD2(r_loc, off, A_SYS);
          s0[0] += bf2f((uint32_t)pk[0] & 0xffffu); s1[0] += bf2f((uint32_t)pk[0] >> 16);
          s0[1] += bf2f((uint32_t)pk[1] & 0xffffu); s1[1] += bf2f((uint32_t)pk[1] >> 16);
        }
      }
      const uint32_t b00 = f2bf(s0[0]), b10 = f2bf(s1[0]), b01 = f2bf(s0[1]), b11 = f2bf(s1[1]);
      out_res[0] = (int)(b00 | (b10 << 16));
      out_res[1] = (int)(b01 | (b11 << 16));
      const float f00 = bf2f(b00), f10 = bf2f(b10), f01 = bf2f(b01), f11 = bf2f(b11);
      float ss = wave_sum64(f00 * f00 + f10 * f10 + f01 * f01 + f11 * f11);
      if (lane == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ss), r_ss, (sub_row * 16 + c) * 4, 0, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_tag, c * 64, 0, A_SC1);
    if (sub_row < p.M) *reinterpret_cast<v2i*>(p.res_out + (size_t)sub_row * H + gcol) = out_res;
    if (wave == 0) {
      const int ch16 = lane & 15;
      unsigned tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
      for (int spin = 0; __any(tg != epoch); spin++) {
        if (spin > (1 << 20)) {
          if (lane == 0) trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        if (tg != epoch) tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
      }
    }
    bar();
    if (tid < p.M * 16) {
      const int r_id = tid >> 4, ch16 = tid & 15;
      const float tot = wave_sum16(__int_as_float(BLD1(r_ss, (r_id * 16 + ch16) * 4, A_SC1)));
      if (ch16 == 0) sm.inv_rms[r_id] = rsqrtf(tot / (float)H + p.eps);
    }
    bar();
    float nf[4];
    float am = 0.f;
    if (sub_row < p.M) {
      const float ir = sm.inv_rms[sub_row];
      const uint32_t b00 = f2bf(bf2f((uint32_t)out_res[0] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[0] & 0xffffu));
      const uint32_t b10 = f2bf(bf2f((uint32_t)out_res[0] >> 16) * ir * bf2f((uint32_t)gam_pk[0] >> 16));
      const uint32_t b01 = f2bf(bf2f((uint32_t)out_res[1] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[1] & 0xffffu));
      const uint32_t b11 = f2bf(bf2f((uint32_t)out_res[1] >> 16) * ir * bf2f((uint32_t)gam_pk[1] >> 16));
      const v2i out_n = {(int)(b00 | (b10 << 16)), (int)(b01 | (b11 << 16))};
      nf[0] = bf2f(b00); nf[1] = bf2f(b10); nf[2] = bf2f(b01); nf[3] = bf2f(b11);
      am = fmaxf(fmaxf(fabsf(nf[0]), fabsf(nf[1])), fmaxf(fabsf(nf[2]), fabsf(nf[3])));
      __builtin_amdgcn_raw_buffer_store_b64(out_n, rsrc(p.norm_out), ((size_t)sub_row * H + gcol) * 2, 0, A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(rp.router_flags + par * 32 * 16), c * 64, 0, A_SC1);
    }
    if (sub_row < p.M && p.xq_eo) {
      am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2));
      am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
      am = fmaxf(am, __shfl_xor(am, 16));
      const float sc = fmaxf(am, 1e-10f) / 240.f;
      const float inv = 1.f / sc;
      if (col4 == 0) p.xs_eo[(size_t)sub_row * NCH + c_blk] = sc;
      const uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
      const uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
      const uint32_t e23 = (uint32_t)__shfl_xor((int)e01, 1);
      const uint32_t o23 = (uint32_t)__shfl_xor((int)o01, 1);
      if ((col4 & 1) == 0) {
        const int col8 = col4 >> 1;
        const int kb = col8 >> 2, kg_i = col8 & 3;
        uint32_t* dst = p.xq_eo + ((size_t)sub_row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2;
        *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
      }
    }
  } else {
    const int ch_sub = wave >> 2, c_blk = c * 2 + ch_sub, w_loc = wave & 3;
    const int col8 = lane & 15, gcol = c_blk * CW + col8 * 8, sub_row = w_loc * 4 + (lane >> 4);
    v4i res_pk = {0, 0, 0, 0}, gam_pk = {0, 0, 0, 0};
    if (sub_row < p.M) {
      res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)sub_row * H + gcol);
      gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
    }
    bar();
    epoch = s_epoch;
    par = (int)(epoch & 1u);
    const auto r_loc = rsrc(p.ipc[p.rank]);
    const auto r_ss = rsrc(p.ss_buf + par * MMAX * NCH);
    const auto r_tag = rsrc(p.ss_tag + par * MMAX * NCH);
    if (tid < p.tp * 16) {
      const int src = tid >> 4, tl = c * 16 + (tid & 15);
      const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FAST16_FLAG_OFF + tl * 64;
      unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_loc, foff, A_SYS);
      }
    }
    bar();
    v4i out_res = {0, 0, 0, 0};
    if (sub_row < p.M) {
      float s0[4], s1[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
        s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
      }
#pragma unroll
      for (int src = 0; src < TP; src++) {
        if (src < p.tp) {
          const int off = par * SLOT_BYTES + src * PEER_STRIDE + (sub_row * H + gcol) * 2;
          const v4i pk = (src == p.rank) ? BLD(r_loc, off, A_SC1) : BLD(r_loc, off, A_SYS);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            s0[i] += bf2f((uint32_t)pk[i] & 0xffffu);
            s1[i] += bf2f((uint32_t)pk[i] >> 16);
          }
        }
      }
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
        out_res[i] = (int)(b0 | (b1 << 16));
        const float f0 = bf2f(b0), f1 = bf2f(b1);
        ss += f0 * f0 + f1 * f1;
      }
      ss = wave_sum16(ss);
      if (col8 == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ss), r_ss, (sub_row * NCH + c_blk) * 4, 0, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_tag, c * 64, 0, A_SC1);
    if (sub_row < p.M) *reinterpret_cast<v4i*>(p.res_out + (size_t)sub_row * H + gcol) = out_res;
    if (wave == 0) {
      const int ch16 = lane & 15;
      unsigned tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
      for (int spin = 0; __any(tg != epoch); spin++) {
        if (spin > (1 << 20)) {
          if (lane == 0) trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        if (tg != epoch) tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
      }
    }
    bar();
    {
      const int r_id = tid >> 5, ch = tid & 31;
      if (r_id < p.M) {
        const float tot = wave_sum32(__int_as_float(BLD1(r_ss, (r_id * NCH + ch) * 4, A_SC1)));
        if (ch == 0) sm.inv_rms[r_id] = rsqrtf(tot / (float)H + p.eps);
      }
    }
    bar();
    float nf[8];
    float am = 0.f;
    if (sub_row < p.M) {
      const float ir = sm.inv_rms[sub_row];
      v4i out_n;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
        const uint32_t b1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
        out_n[i] = (int)(b0 | (b1 << 16));
        nf[2 * i] = bf2f(b0);
        nf[2 * i + 1] = bf2f(b1);
        am = fmaxf(am, fmaxf(fabsf(nf[2 * i]), fabsf(nf[2 * i + 1])));
      }
      __builtin_amdgcn_raw_buffer_store_b128(out_n, rsrc(p.norm_out), ((size_t)sub_row * H + gcol) * 2, 0, A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(rp.router_flags + par * 32 * 16), c * 64, 0, A_SC1);
    }
    if (sub_row < p.M && p.xq_eo) {
      am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2));
      am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
      const float sc = fmaxf(am, 1e-10f) / 240.f;
      const float inv = 1.f / sc;
      if (col8 == 0) p.xs_eo[(size_t)sub_row * NCH + c_blk] = sc;
      const int kb = col8 >> 2, kg_i = col8 & 3;
      uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
      uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
      uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
      uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
      uint32_t* dst = p.xq_eo + ((size_t)sub_row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2;
      *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
    }
  }
  if (c == 0 && tid == 0) {
    __hip_atomic_store(p.ctl + 0, epoch + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (c >= N_CONS) return;

  // Fused router consumer phase (c = 0..N_CONS-1)
  bar();
  if (c == 0) {
    if (tid < ROUTER_E) sm.grp.cnt[tid] = 0;
    if (tid == 0) sm.grp.ng_done = 0;
  }
  const unsigned next_ep = s_next_ep;
  const unsigned want = next_ep * 16u;
  if (tid < 16) {
    const unsigned* fptr = rp.router_flags + 2 * 32 * 16 + tid * 16;
    for (int spin = 0; (int)(rtr_load_llc(fptr) - want) < 0; spin++) {
      if (spin > (1 << 22)) {
        trip(p, __LINE__);
        break;
      }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
    }
  }
  bar();

  const auto rp_rsrc = rsrc(rp.router_part + par * 16 * ROUTER_E);
  const int row = wave * N_CONS + c;
  if (row < p.M) {
    const bool valid = row < vr_val;
    const uint32_t off = (uint32_t)(((size_t)row * ROUTER_E + lane * 4) * 4);
    const v4f vals = __builtin_bit_cast(v4f, BLD(rp_rsrc, off, A_SC1));
    __builtin_amdgcn_raw_buffer_store_b128(((v4i){0, 0, 0, 0}), rp_rsrc, off, 0, A_SC1);
    const float g0 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[0] * 1.44269504088896340736f)));
    const float g1 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[1] * 1.44269504088896340736f)));
    const float g2 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[2] * 1.44269504088896340736f)));
    const float g3 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[3] * 1.44269504088896340736f)));
    int my_id;
    float my_sg, total;
    rtr_exact_presort_top8(
        g0 + bias4[0], g1 + bias4[1], g2 + bias4[2], g3 + bias4[3],
        g0, g1, g2, g3, lane, my_id, my_sg, total);
    if (lane < ROUTER_TOPK) {
      const int out_id = valid ? my_id : -1;
      const float out_w = valid ? (my_sg * __builtin_amdgcn_rcpf(total + 1e-20f)) : 0.f;
      const int sidx = row * ROUTER_TOPK + lane;
      if (c == 0) {
        rp.ids[sidx] = out_id;
        if ((unsigned)out_id < (unsigned)ROUTER_E) {
          const uint32_t pos = atomicAdd(&sm.grp.cnt[out_id], 1u);
          sm.grp.slots[out_id][pos] = (uint8_t)sidx;
        }
      } else {
        __builtin_amdgcn_raw_buffer_store_b32(out_id, rsrc(rp.ids), sidx * 4, 0, A_SC1);
      }
      rp.tw[sidx] = out_w;
    }
  }
  if (c > 0) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(rp.router_flags + par * 32 * 16), (16 + c) * 64, 0, A_SC1);
    }
    return;
  }
  if constexpr (N_CONS > 1) {
    if (wave == 0 && lane >= 1 && lane < N_CONS) {
      const auto r_f = rsrc(rp.router_flags + par * 32 * 16);
      unsigned f = (unsigned)BLD1(r_f, (16 + lane) * 64, A_SC1);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 20)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_f, (16 + lane) * 64, A_SC1);
      }
    }
    bar();
    if (tid < p.M * ROUTER_TOPK) {
      const int r_id = tid / ROUTER_TOPK;
      if ((r_id % N_CONS) != 0) {
        const int out_id = BLD1(rsrc(rp.ids), tid * 4, A_SC1);
        if ((unsigned)out_id < (unsigned)ROUTER_E) {
          const uint32_t pos = atomicAdd(&sm.grp.cnt[out_id], 1u);
          sm.grp.slots[out_id][pos] = (uint8_t)tid;
        }
      }
    }
  }
  bar();
  if (tid == 0) rtr_store_llc(p.ctl + 2, next_ep);
  // Exact v15_single_atomic_4w_group into V14Params buffers
  if (tid < ROUTER_E) {
    const uint32_t cnt = sm.grp.cnt[tid];
    const unsigned long long bm = __ballot(cnt > 0);
    const uint32_t wcnt = (uint32_t)__popcll(bm);
    uint32_t woff = 0;
    if (lane == 0) {
      uint32_t prev = atomicAdd(&sm.grp.ng_done, (1u << 16) | wcnt);
      woff = prev & 0xffffu;
      if ((prev >> 16) == 3u) rp.num_grps[0] = (int)(woff + wcnt);
    }
    woff = __builtin_amdgcn_readfirstlane(woff);
    if (cnt > 0) {
      const unsigned long long lower = (lane == 0) ? 0ull : (bm & ((1ull << lane) - 1ull));
      const int g = (int)(woff + (uint32_t)__popcll(lower));
      rp.grp_exp[g] = tid;
      rp.grp_cnt[g] = (int)cnt;
      rp.grp_slots[g * 16 + 0] = (int)sm.grp.slots[tid][0];
      if (cnt > 1) {
#pragma clang loop vectorize(disable) unroll(disable)
        for (uint32_t i = 1; i < cnt; i++) rp.grp_slots[g * 16 + i] = (int)sm.grp.slots[tid][i];
      }
    }
  }
}

// ============================================================================
// W8A16 Fast-Path (M <= 16, no fused router):
//   - Per-row block-128 INT8 o_proj weights (2x smaller HBM: 8.4 MB vs 16.8 MB!)
//     -> SDWA sext+cvt+perm -> v_mfma_f32_16x16x16bf16_1k.
//   - 256 producer WGs (XCD-swizzled N-tiles) + M RowPar reducer WGs (1 WG = 512T = 1 row of 4096 cols).
//   - Zero ss_buf/ss_tag traffic, zero cross-WG sync, single intra-WG LDS barrier for RMSNorm!
// ============================================================================
template <int KO_T, int X_STRIDE = KO_T, bool HAS_RESID = true, bool M8_FAST = true>
__global__ void __launch_bounds__(512, 1) mimo_xgpu_o_fast16_w8a16_kernel(Params p) {
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;

  if (b < NTILE) {
    const int n16 = ((b & 7) << 5) | (b >> 3);  // XCD-balanced N-tile swizzle
    const int kg = lane >> 4, c = lane & 15;
    constexpr int KB_TOT = KO_T / 128;          // 16 (TP4, KO=2048) or 8 (TP8, KO=1024)
    constexpr int KB_W = KB_TOT / 8;            // 2 (TP4) or 1 (TP8)
    const int kb0 = wave * KB_W;

    unsigned my_epoch = 0;
    if (lane == 0) my_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);

    const auto rx = rsrc(p.attn_out);
    const auto rw = rsrc(reinterpret_cast<const int8_t*>(p.w_pack) + (size_t)n16 * KB_TOT * 2048);
    const auto rs = rsrc(p.w_scale + (size_t)n16 * KB_TOT * 16);
    const int row_c = (c < p.M) ? c : 0;

    __shared__ struct {
      v4i a_buf[8][M8_FAST ? 8 : 16][M8_FAST ? 33 : 17];
      float red[8][16][16];
    } sm;

    v4f acc = {0.f, 0.f, 0.f, 0.f};
    if constexpr (KB_W == 2) {
      const v4i w00 = BLD(rw, (kb0 + 0) * 2048 + lane * 16, 2);
      const v4i w10 = BLD(rw, (kb0 + 0) * 2048 + 1024 + lane * 16, 2);
      const v4i w01 = BLD(rw, (kb0 + 1) * 2048 + lane * 16, 2);
      const v4i w11 = BLD(rw, (kb0 + 1) * 2048 + 1024 + lane * 16, 2);
      const uint32_t sc_pk = (uint32_t)BLD1(rs, (wave * 16 + c) * 4, 2);
      const int x_col_base = (HAS_RESID ? 0 : p.rank * KO_T) + kb0 * 128;
      if constexpr (M8_FAST) {
        const int r_in2 = lane >> 5, col8 = lane & 31;
#pragma unroll
        for (int rb = 0; rb < 8; rb += 2) {
          const int rr = (rb + r_in2 < p.M) ? (rb + r_in2) : 0;
          sm.a_buf[wave][rb + r_in2][col8] = BLD(rx, (rr * X_STRIDE + x_col_base + col8 * 8) * 2, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const v4i a0 = sm.a_buf[wave][row_c][kg + 0];
        const v4i a1 = sm.a_buf[wave][row_c][kg + 4];
        const v4i a2 = sm.a_buf[wave][row_c][kg + 8];
        const v4i a3 = sm.a_buf[wave][row_c][kg + 12];
        v4f pd0 = {0.f, 0.f, 0.f, 0.f};
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), unpack_i8x4_bf16(w00.x), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), unpack_i8x4_bf16(w00.y), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), unpack_i8x4_bf16(w00.z), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), unpack_i8x4_bf16(w00.w), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a2), unpack_i8x4_bf16(w10.x), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a2), unpack_i8x4_bf16(w10.y), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a3), unpack_i8x4_bf16(w10.z), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a3), unpack_i8x4_bf16(w10.w), pd0, 0, 0, 0);
        const float ws0 = bf2f(sc_pk & 0xffffu);
        const float ws1 = bf2f(sc_pk >> 16);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[r] = pd0[r] * ws0;
        const v4i b0 = sm.a_buf[wave][row_c][kg + 16];
        const v4i b1 = sm.a_buf[wave][row_c][kg + 20];
        const v4i b2 = sm.a_buf[wave][row_c][kg + 24];
        const v4i b3 = sm.a_buf[wave][row_c][kg + 28];
        v4f pd1 = {0.f, 0.f, 0.f, 0.f};
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b0), unpack_i8x4_bf16(w01.x), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b0), unpack_i8x4_bf16(w01.y), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b1), unpack_i8x4_bf16(w01.z), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b1), unpack_i8x4_bf16(w01.w), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b2), unpack_i8x4_bf16(w11.x), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b2), unpack_i8x4_bf16(w11.y), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b3), unpack_i8x4_bf16(w11.z), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b3), unpack_i8x4_bf16(w11.w), pd1, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[r] += pd1[r] * ws1;
      } else {
        const int r_in4 = lane >> 4, col8 = lane & 15;
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
          const int rr = (rb + r_in4 < p.M) ? (rb + r_in4) : 0;
          sm.a_buf[wave][rb + r_in4][col8] = BLD(rx, (rr * X_STRIDE + x_col_base + col8 * 8) * 2, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const v4i a0 = sm.a_buf[wave][row_c][kg + 0];
        const v4i a1 = sm.a_buf[wave][row_c][kg + 4];
        const v4i a2 = sm.a_buf[wave][row_c][kg + 8];
        const v4i a3 = sm.a_buf[wave][row_c][kg + 12];
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
          const int rr = (rb + r_in4 < p.M) ? (rb + r_in4) : 0;
          sm.a_buf[wave][rb + r_in4][col8] = BLD(rx, (rr * X_STRIDE + x_col_base + 128 + col8 * 8) * 2, 0);
        }
        v4f pd0 = {0.f, 0.f, 0.f, 0.f};
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), unpack_i8x4_bf16(w00.x), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), unpack_i8x4_bf16(w00.y), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), unpack_i8x4_bf16(w00.z), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), unpack_i8x4_bf16(w00.w), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a2), unpack_i8x4_bf16(w10.x), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a2), unpack_i8x4_bf16(w10.y), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a3), unpack_i8x4_bf16(w10.z), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a3), unpack_i8x4_bf16(w10.w), pd0, 0, 0, 0);
        const float ws0 = bf2f(sc_pk & 0xffffu);
        const float ws1 = bf2f(sc_pk >> 16);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[r] = pd0[r] * ws0;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const v4i b0 = sm.a_buf[wave][row_c][kg + 0];
        const v4i b1 = sm.a_buf[wave][row_c][kg + 4];
        const v4i b2 = sm.a_buf[wave][row_c][kg + 8];
        const v4i b3 = sm.a_buf[wave][row_c][kg + 12];
        v4f pd1 = {0.f, 0.f, 0.f, 0.f};
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b0), unpack_i8x4_bf16(w01.x), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b0), unpack_i8x4_bf16(w01.y), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b1), unpack_i8x4_bf16(w01.z), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b1), unpack_i8x4_bf16(w01.w), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b2), unpack_i8x4_bf16(w11.x), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b2), unpack_i8x4_bf16(w11.y), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b3), unpack_i8x4_bf16(w11.z), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b3), unpack_i8x4_bf16(w11.w), pd1, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[r] += pd1[r] * ws1;
      }
    } else {
      const v4i w00 = BLD(rw, kb0 * 2048 + lane * 16, 2);
      const v4i w10 = BLD(rw, kb0 * 2048 + 1024 + lane * 16, 2);
      const float ws0 = bf2f((uint32_t)p.w_scale[(size_t)n16 * KB_TOT * 16 + wave * 16 + c]);
      const int xk0 = (row_c * X_STRIDE + (HAS_RESID ? 0 : p.rank * KO_T) + kb0 * 128 + kg * 8) * 2;
      const v4i a0 = BLD(rx, xk0 + 0, 0);
      const v4i a1 = BLD(rx, xk0 + 64, 0);
      const v4i a2 = BLD(rx, xk0 + 128, 0);
      const v4i a3 = BLD(rx, xk0 + 192, 0);
      v4f pd0 = {0.f, 0.f, 0.f, 0.f};
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), unpack_i8x4_bf16(w00.x), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), unpack_i8x4_bf16(w00.y), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), unpack_i8x4_bf16(w00.z), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), unpack_i8x4_bf16(w00.w), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a2), unpack_i8x4_bf16(w10.x), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a2), unpack_i8x4_bf16(w10.y), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a3), unpack_i8x4_bf16(w10.z), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a3), unpack_i8x4_bf16(w10.w), pd0, 0, 0, 0);
#pragma unroll
      for (int r = 0; r < 4; r++) acc[r] = pd0[r] * ws0;
    }

#pragma unroll
    for (int r = 0; r < 4; r++) sm.red[wave][kg * 4 + r][c] = acc[r];
    bar();
    if (wave != 0) return;

    const unsigned epoch = __builtin_amdgcn_readfirstlane(my_epoch);
    const int par = (int)(epoch & 1u);
    if (lane < p.M * 2) {
      const int r_loc = lane >> 1, h8 = lane & 1;
      v4i pk;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
        const float s0 = (sm.red[0][r_loc][c0] + sm.red[1][r_loc][c0] + sm.red[2][r_loc][c0] + sm.red[3][r_loc][c0])
                       + (sm.red[4][r_loc][c0] + sm.red[5][r_loc][c0] + sm.red[6][r_loc][c0] + sm.red[7][r_loc][c0]);
        const float s1 = (sm.red[0][r_loc][c1] + sm.red[1][r_loc][c1] + sm.red[2][r_loc][c1] + sm.red[3][r_loc][c1])
                       + (sm.red[4][r_loc][c1] + sm.red[5][r_loc][c1] + sm.red[6][r_loc][c1] + sm.red[7][r_loc][c1]);
        pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
      }
      const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_loc * H + n16 * 16 + h8 * 8) * 2;
#pragma unroll
      for (int d = 1; d <= TP; d++) {
        const int peer = (p.rank + d) % TP;
        if (peer < p.tp) {
          if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SC1);
          else __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SYS);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) {
      const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + n16 * 64;
#pragma unroll
      for (int d = 1; d <= TP; d++) {
        const int peer = (p.rank + d) % TP;
        if (peer < p.tp) {
          if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SC1);
          else __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SYS);
        }
      }
    }
    return;
  }

  // b = 256..256+M-1: RowPar Reducer WGs (1 WG = 512T = 1 entire row of 4096 cols, 1 LDS barrier!)
  const int row = b - NTILE;
  __shared__ unsigned s_ep;
  __shared__ float sm_ss[8];
  if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);

  const int gcol = tid * 8;
  v4i res_pk = {0, 0, 0, 0};
  if constexpr (HAS_RESID) res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
  const v4i gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
  bar();

  const unsigned ep = s_ep;
  const int par = (int)(ep & 1u);
  const auto r_loc = rsrc(p.ipc[p.rank]);

  float s0[4], s1[4];
  if constexpr (HAS_RESID) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
      s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; i++) { s0[i] = 0.f; s1[i] = 0.f; }
  }
  // Local rank first (overlapped with remote xGMI), even-lane flag poll halves A_SYS traffic!
  const int my_tl = tid >> 1;
  {
    if ((tid & 1) == 0) {
      const int foff0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + my_tl * 64;
      unsigned f0 = (unsigned)BLD1(r_loc, foff0, A_SC1);
      for (int spin = 0; f0 != ep; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        f0 = (unsigned)BLD1(r_loc, foff0, A_SC1);
      }
    }
    __builtin_amdgcn_wave_barrier();
    const int off0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + (row * H + gcol) * 2;
    const v4i pk0 = BLD(r_loc, off0, A_SC1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] += bf2f((uint32_t)pk0[i] & 0xffffu);
      s1[i] += bf2f((uint32_t)pk0[i] >> 16);
    }
  }
  if (p.tp > 1) {
    if ((tid & 1) == 0) {
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
          const int src = (p.rank + d) % p.tp;
          const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FAST16_FLAG_OFF + my_tl * 64;
          unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
          for (int spin = 0; f != ep; spin++) {
            if (spin > (1 << 22)) {
              trip(p, __LINE__);
              break;
            }
            asm volatile("" ::: "memory");
            if (spin >= 512) __builtin_amdgcn_s_sleep(1);
            f = (unsigned)BLD1(r_loc, foff, A_SYS);
          }
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
    if constexpr (TP <= 4) {
      v4i pkr[TP - 1];
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
          const int src = (p.rank + d) % p.tp;
          const int off = par * SLOT_BYTES + src * PEER_STRIDE + (row * H + gcol) * 2;
          pkr[d - 1] = BLD(r_loc, off, A_SYS);
        }
      }
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            s0[i] += bf2f((uint32_t)pkr[d - 1][i] & 0xffffu);
            s1[i] += bf2f((uint32_t)pkr[d - 1][i] >> 16);
          }
        }
      }
    } else {
      // TP8: 2-deep pipelined remote loads (16 VGPRs vs 28 VGPRs) keeps VGPRs <= 64 -> full occupancy!
      v4i cur = BLD(r_loc, par * SLOT_BYTES + ((p.rank + 1) % p.tp) * PEER_STRIDE + (row * H + gcol) * 2, A_SYS);
      v4i nxt = {0, 0, 0, 0};
      if (2 < p.tp) {
        nxt = BLD(r_loc, par * SLOT_BYTES + ((p.rank + 2) % p.tp) * PEER_STRIDE + (row * H + gcol) * 2, A_SYS);
      }
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
          v4i pk_c = cur;
          cur = nxt;
          if (d + 2 < p.tp) {
            nxt = BLD(r_loc, par * SLOT_BYTES + ((p.rank + d + 2) % p.tp) * PEER_STRIDE + (row * H + gcol) * 2, A_SYS);
          }
#pragma unroll
          for (int i = 0; i < 4; i++) {
            s0[i] += bf2f((uint32_t)pk_c[i] & 0xffffu);
            s1[i] += bf2f((uint32_t)pk_c[i] >> 16);
          }
        }
      }
    }
  }
  v4i out_res;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
    out_res[i] = (int)(b0 | (b1 << 16));
    const float f0 = bf2f(b0), f1 = bf2f(b1);
    ss += f0 * f0 + f1 * f1;
  }
  ss = wave_sum64(ss);
  if (lane == 0) sm_ss[wave] = ss;
  if constexpr (HAS_RESID) {
    *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;
  }
  bar();

  const float tot = (sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3])
                  + (sm_ss[4] + sm_ss[5] + sm_ss[6] + sm_ss[7]);
  const float ir = rsqrtf(tot / (float)H + p.eps);
  v4i out_n;
  float nf[8];
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t nb0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
    const uint32_t nb1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
    out_n[i] = (int)(nb0 | (nb1 << 16));
    nf[2 * i] = bf2f(nb0);
    nf[2 * i + 1] = bf2f(nb1);
    am = fmaxf(am, fmaxf(fabsf(nf[2 * i]), fabsf(nf[2 * i + 1])));
  }
  *reinterpret_cast<v4i*>(p.norm_out + (size_t)row * H + gcol) = out_n;
  if (p.xq_eo) {
    const int c_blk = tid >> 4;
    const int col8 = tid & 15;
    am = fmaxf(am, __shfl_xor(am, 1));
    am = fmaxf(am, __shfl_xor(am, 2));
    am = fmaxf(am, __shfl_xor(am, 4));
    am = fmaxf(am, __shfl_xor(am, 8));
    const float sc = fmaxf(am, 1e-10f) / 240.f;
    const float inv = 1.f / sc;
    if (col8 == 0) p.xs_eo[(size_t)row * NCH + c_blk] = sc;
    const int kb = col8 >> 2;
    const int kg_i = col8 & 3;
    uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
    uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
    uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
    uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
    uint32_t* dst = p.xq_eo + ((size_t)row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2;
    *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
  }
  if (tid == 0) {
    if (rtr_inc_ret_llc(p.ctl + 16) + 1u == (unsigned)p.M) {
      rtr_store_llc(p.ctl + 16, 0u);
      rtr_store_llc(p.ctl + 0, ep + 1u);
    }
  }
}

// ============================================================================
// W8A16 Fused o_proj + xGMI AR + RMSNorm + blk128 FP8-eo + Exact MiMo MoE Router
//   - M8_FAST=true (M<=8): 256+M WGs x 512T RowPar architecture (0 spills, 62 VGPRs, 38 KB LDS):
//       1. Zero ss_buf/ss_tag cross-WG RMS barrier: each RowPar WG reduces 1 full row (4096 cols).
//       2. Zero-barrier per-tile per-peer IPC poll+read: thread tid polls only its own tile (tid>>1)
//          starting from local rank (rank + d) % tp, overlapping o_proj tail & xGMI arrival with sum.
//       3. Zero-barrier per-wave norm_rdy: wave w (0..7) writes cols w*512..w*512+511 and immediately
//          signals norm_rdy[par][w][row] = epoch (no bar()); router split waits only on wave (split>>1).
//       4. Deferred res_out + xq_eo writes after norm_rdy (100% hidden behind router GEMM).
//       5. Bank-conflict-free 4.3 KB red_sep[8][8][17] + 64-lane IPC push (4x fewer LDS reads/lane).
//       6. 2-wave parallel router fadd (wave 0: rows 0..3, wave 1: rows 4..7) into 32 separate
//          rtr_done counters (slots 128..159), cutting per-wave fadd + atomic counter contention 2x.
//       7. Consumer caches sigmoid g[8][256] in LDS so presort+top8 drops all g swaps/shifts.
//   - M8_FAST=false (M=9..16): 272 WGs x 512T (256 W8A16 producers + 16 V5 reducers, 4 consumers).
// ============================================================================
template <bool M8_FAST, bool ROUTER_PACKED>
__global__ void __launch_bounds__(512, 1) mimo_xgpu_o_fast16_router_w8a16_kernel(RouterParams rp) {
  const Params& p = rp.base;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;

  if constexpr (M8_FAST) {
    __shared__ union {
      struct {
        v4i a_m8[8][8][33];
        float red_sep[8][8][17];
      } prod;
      struct {
        float sm_ss[8];
        unsigned s_ep;
        unsigned s_next_ep;
      } r;
      struct {
        float g[8][ROUTER_E];
        uint32_t cnt[ROUTER_E];
        uint8_t slots[ROUTER_E][16];
        uint32_t ng_done;
      } cons;
    } sm;

    if (b < NTILE) {
      unsigned my_epoch = 0;
      if (tid == 0) my_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      const int kg = lane >> 4, c = lane & 15;
      constexpr int KB_TOT = KO / 128;            // 16 (TP4) or 8 (TP8)
      constexpr int KB_W = KB_TOT / 8;            // 2 (TP4) or 1 (TP8)
      const int kb0 = wave * KB_W;
      const int row_c = (c < p.M) ? c : 0;
      const auto rx = rsrc(p.attn_out);
      const auto rw = rsrc(reinterpret_cast<const int8_t*>(p.w_pack) + (size_t)b * KB_TOT * 2048);
      const auto rs = rsrc(p.w_scale + (size_t)b * KB_TOT * 16);

      v4f acc = {0.f, 0.f, 0.f, 0.f};
      if constexpr (KB_W == 2) {
        const v4i w00 = BLD(rw, (kb0 + 0) * 2048 + lane * 16, 2);
        const v4i w10 = BLD(rw, (kb0 + 0) * 2048 + 1024 + lane * 16, 2);
        const v4i w01 = BLD(rw, (kb0 + 1) * 2048 + lane * 16, 2);
        const v4i w11 = BLD(rw, (kb0 + 1) * 2048 + 1024 + lane * 16, 2);
        const uint32_t sc_pk = (uint32_t)BLD1(rs, (wave * 16 + c) * 4, 2);
        const int r_in2 = lane >> 5, col8 = lane & 31;
#pragma unroll
        for (int rb = 0; rb < 8; rb += 2) {
          const int rloc = rb + r_in2;
          const int rr = (rloc < p.M) ? rloc : 0;
          sm.prod.a_m8[wave][rloc][col8] = BLD(rx, (rr * KO + kb0 * 128 + col8 * 8) * 2, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const v4i a0 = sm.prod.a_m8[wave][row_c][kg + 0];
        const v4i a1 = sm.prod.a_m8[wave][row_c][kg + 4];
        const v4i a2 = sm.prod.a_m8[wave][row_c][kg + 8];
        const v4i a3 = sm.prod.a_m8[wave][row_c][kg + 12];
        v4f pd0 = {0.f, 0.f, 0.f, 0.f};
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), unpack_i8x4_bf16(w00.x), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), unpack_i8x4_bf16(w00.y), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), unpack_i8x4_bf16(w00.z), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), unpack_i8x4_bf16(w00.w), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a2), unpack_i8x4_bf16(w10.x), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a2), unpack_i8x4_bf16(w10.y), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a3), unpack_i8x4_bf16(w10.z), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a3), unpack_i8x4_bf16(w10.w), pd0, 0, 0, 0);
        const float ws0 = bf2f(sc_pk & 0xffffu);
        const float ws1 = bf2f(sc_pk >> 16);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[r] = pd0[r] * ws0;
        const v4i b0 = sm.prod.a_m8[wave][row_c][kg + 16];
        const v4i b1 = sm.prod.a_m8[wave][row_c][kg + 20];
        const v4i b2 = sm.prod.a_m8[wave][row_c][kg + 24];
        const v4i b3 = sm.prod.a_m8[wave][row_c][kg + 28];
        v4f pd1 = {0.f, 0.f, 0.f, 0.f};
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b0), unpack_i8x4_bf16(w01.x), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b0), unpack_i8x4_bf16(w01.y), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b1), unpack_i8x4_bf16(w01.z), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b1), unpack_i8x4_bf16(w01.w), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b2), unpack_i8x4_bf16(w11.x), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b2), unpack_i8x4_bf16(w11.y), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b3), unpack_i8x4_bf16(w11.z), pd1, 0, 0, 0);
        pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b3), unpack_i8x4_bf16(w11.w), pd1, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[r] += pd1[r] * ws1;
      } else {
        const v4i w00 = BLD(rw, kb0 * 2048 + lane * 16, 2);
        const v4i w10 = BLD(rw, kb0 * 2048 + 1024 + lane * 16, 2);
        const float ws0 = bf2f((uint32_t)p.w_scale[(size_t)b * KB_TOT * 16 + wave * 16 + c]);
        const int xk0 = (row_c * KO + kb0 * 128 + kg * 8) * 2;
        const v4i a0 = BLD(rx, xk0 + 0, 0);
        const v4i a1 = BLD(rx, xk0 + 64, 0);
        const v4i a2 = BLD(rx, xk0 + 128, 0);
        const v4i a3 = BLD(rx, xk0 + 192, 0);
        v4f pd0 = {0.f, 0.f, 0.f, 0.f};
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), unpack_i8x4_bf16(w00.x), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), unpack_i8x4_bf16(w00.y), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), unpack_i8x4_bf16(w00.z), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), unpack_i8x4_bf16(w00.w), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a2), unpack_i8x4_bf16(w10.x), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a2), unpack_i8x4_bf16(w10.y), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a3), unpack_i8x4_bf16(w10.z), pd0, 0, 0, 0);
        pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a3), unpack_i8x4_bf16(w10.w), pd0, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[r] = pd0[r] * ws0;
      }
      if (kg < 2) {
#pragma unroll
        for (int r = 0; r < 4; r++) sm.prod.red_sep[wave][kg * 4 + r][c] = acc[r];
      }
      bar();

      if (wave == 0) {
        const unsigned epoch = __builtin_amdgcn_readfirstlane(my_epoch);
        const int par = (int)(epoch & 1u);
        // 64-lane IPC push: 4x fewer LDS reads per lane, packed via shfl_xor to b128
        if (lane < p.M * 8) {
          const int r_loc = lane >> 3, cp = (lane & 7) * 2;
          const float s0 = (sm.prod.red_sep[0][r_loc][cp] + sm.prod.red_sep[1][r_loc][cp] + sm.prod.red_sep[2][r_loc][cp] + sm.prod.red_sep[3][r_loc][cp])
                         + (sm.prod.red_sep[4][r_loc][cp] + sm.prod.red_sep[5][r_loc][cp] + sm.prod.red_sep[6][r_loc][cp] + sm.prod.red_sep[7][r_loc][cp]);
          const float s1 = (sm.prod.red_sep[0][r_loc][cp + 1] + sm.prod.red_sep[1][r_loc][cp + 1] + sm.prod.red_sep[2][r_loc][cp + 1] + sm.prod.red_sep[3][r_loc][cp + 1])
                         + (sm.prod.red_sep[4][r_loc][cp + 1] + sm.prod.red_sep[5][r_loc][cp + 1] + sm.prod.red_sep[6][r_loc][cp + 1] + sm.prod.red_sep[7][r_loc][cp + 1]);
          const int p0 = (int)(f2bf(s0) | (f2bf(s1) << 16));
          const int p1 = __shfl_xor(p0, 1);
          const int p2 = __shfl_xor(p0, 2);
          const int p3 = __shfl_xor(p1, 2);
          if ((lane & 3) == 0) {
            const v4i pk = {p0, p1, p2, p3};
            const int h8 = (lane >> 2) & 1;
            const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_loc * H + b * 16 + h8 * 8) * 2;
#pragma unroll
            for (int d = 1; d <= TP; d++) {
              const int peer = (p.rank + d) % TP;
              if (peer < p.tp) {
                if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SC1);
                else __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SYS);
              }
            }
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) {
          const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + b * 64;
#pragma unroll
          for (int d = 1; d <= TP; d++) {
            const int peer = (p.rank + d) % TP;
            if (peer < p.tp) {
              if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SC1);
              else __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SYS);
            }
          }
        }
      }

      // Fused router producer: pre-load 2 MB router_w into VGPRs while waiting on RowPar wave (split >> 1)!
      const int split = b & 15, nt = b >> 4;
      const int k0_32 = split * 8 + wave;
      const int k0 = k0_32 * 32 + kg * 8;
      v4i rw0;
      if constexpr (ROUTER_PACKED) {
        const auto rrw = rsrc(rp.router_w + ((size_t)nt * 128 + k0_32) * 64 * 8);
        rw0 = BLD(rrw, lane * 16, 2);
      } else {
        const int expert = nt * 16 + c;
        const auto rrw = rsrc(rp.router_w);
        rw0 = BLD(rrw, ((size_t)expert * H + k0) * 2, 2);
      }

      // Stash epoch in unused pad slot col 16 so wave 1 can read it without extra LDS
      if (tid == 0) *reinterpret_cast<unsigned*>(&sm.prod.red_sep[0][0][16]) = my_epoch;
      if (wave == 0) {
        const unsigned epoch = __builtin_amdgcn_readfirstlane(my_epoch);
        const int par = (int)(epoch & 1u);
        const auto r_rflg = rsrc(rp.router_flags + (96 + par * 64 + (split >> 1) * 8) * 16);
        if (lane < p.M) {
          unsigned nr = (unsigned)BLD1(r_rflg, lane * 64, A_SC1);
          for (int spin = 0; nr != epoch; spin++) {
            if (spin > (1 << 22)) {
              trip(p, __LINE__);
              break;
            }
            asm volatile("" ::: "memory");
            if (spin >= 2048) __builtin_amdgcn_s_sleep(1);
            nr = (unsigned)BLD1(r_rflg, lane * 64, A_SC1);
          }
        }
      }
      bar();

      const auto rn = rsrc(p.norm_out);
      const v4i na = BLD(rn, (row_c * H + k0) * 2, A_SC1);
      v4f rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(na), s01(rw0), (v4f){0.f, 0.f, 0.f, 0.f}, 0, 0, 0);
      rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(na), s23(rw0), rsum, 0, 0, 0);
      if (kg < 2) {
#pragma unroll
        for (int r = 0; r < 4; r++) sm.prod.red_sep[wave][kg * 4 + r][c] = rsum[r];
      }
      bar();

      // 2-wave parallel fadd + 32-slot rtr_done (wave 0: rows 0..3 -> slots 0..15; wave 1: rows 4..7 -> slots 16..31)
      if (wave >= 2) return;
      const unsigned epoch = *reinterpret_cast<unsigned*>(&sm.prod.red_sep[0][0][16]);
      const int par = (int)(epoch & 1u);
      float* rp_par = rp.router_part + par * 16 * ROUTER_E;
      const int col = lane & 15, outrow = wave * 4 + (lane >> 4);
      if (outrow < p.M) {
        const float val = (sm.prod.red_sep[0][outrow][col] + sm.prod.red_sep[1][outrow][col] + sm.prod.red_sep[2][outrow][col] + sm.prod.red_sep[3][outrow][col])
                        + (sm.prod.red_sep[4][outrow][col] + sm.prod.red_sep[5][outrow][col] + sm.prod.red_sep[6][outrow][col] + sm.prod.red_sep[7][outrow][col]);
        rtr_fadd_llc(rp_par + (size_t)outrow * ROUTER_E + nt * 16 + col, val);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) rtr_inc_llc(rp.router_flags + 224 * 16 + (wave * 16 + nt) * 16);
      return;
    }

    // RowPar Reducers: b = 256 .. 256 + M - 1 (1 WG = 512T = 1 entire row of 4096 cols!)
    const int row = b - NTILE;
    if (tid == 0) {
      sm.r.s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      if (row == 0) sm.r.s_next_ep = (unsigned)BLD1(rsrc(p.ctl), 12, A_SC1) + 16u;
    }
    v4f bias4 = {0.f, 0.f, 0.f, 0.f};
    int vr_val = p.M;
    if (row == 0) {
      bias4 = *reinterpret_cast<const v4f*>(rp.router_bias + lane * 4);
      if (rp.valid_rows) vr_val = rp.valid_rows[0];
    }
    const int gcol = tid * 8;
    const v4i res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
    const v4i gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
    bar();

    const unsigned epoch = sm.r.s_ep;
    const unsigned next_ep = (row == 0) ? sm.r.s_next_ep : 0u;
    const int par = (int)(epoch & 1u);
    const auto r_loc = rsrc(p.ipc[p.rank]);

    float s0[4], s1[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
      s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
    }
    // Local rank first (overlapped with remote xGMI), even-lane flag poll halves A_SYS traffic!
    const int my_tl = tid >> 1;
    {
      if ((tid & 1) == 0) {
        const int foff0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + my_tl * 64;
        unsigned f0 = (unsigned)BLD1(r_loc, foff0, A_SC1);
        for (int spin = 0; f0 != epoch; spin++) {
          if (spin > (1 << 22)) {
            trip(p, __LINE__);
            break;
          }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          f0 = (unsigned)BLD1(r_loc, foff0, A_SC1);
        }
      }
      __builtin_amdgcn_wave_barrier();
      const int off0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + (row * H + gcol) * 2;
      const v4i pk0 = BLD(r_loc, off0, A_SC1);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        s0[i] += bf2f((uint32_t)pk0[i] & 0xffffu);
        s1[i] += bf2f((uint32_t)pk0[i] >> 16);
      }
    }
    if (p.tp > 1) {
      if ((tid & 1) == 0) {
#pragma unroll
        for (int d = 1; d < TP; d++) {
          if (d < p.tp) {
            const int src = (p.rank + d) % p.tp;
            const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FAST16_FLAG_OFF + my_tl * 64;
            unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
            for (int spin = 0; f != epoch; spin++) {
              if (spin > (1 << 22)) {
                trip(p, __LINE__);
                break;
              }
              asm volatile("" ::: "memory");
              if (spin >= 512) __builtin_amdgcn_s_sleep(1);
              f = (unsigned)BLD1(r_loc, foff, A_SYS);
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
      v4i pkr[TP - 1];
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
          const int src = (p.rank + d) % p.tp;
          const int off = par * SLOT_BYTES + src * PEER_STRIDE + (row * H + gcol) * 2;
          pkr[d - 1] = BLD(r_loc, off, A_SYS);
        }
      }
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            s0[i] += bf2f((uint32_t)pkr[d - 1][i] & 0xffffu);
            s1[i] += bf2f((uint32_t)pkr[d - 1][i] >> 16);
          }
        }
      }
    }
    v4i out_res;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
      out_res[i] = (int)(b0 | (b1 << 16));
      const float f0 = bf2f(b0), f1 = bf2f(b1);
      ss += f0 * f0 + f1 * f1;
    }
    ss = wave_sum64(ss);
    if (lane == 0) sm.r.sm_ss[wave] = ss;
    bar();

    const float tot = (sm.r.sm_ss[0] + sm.r.sm_ss[1] + sm.r.sm_ss[2] + sm.r.sm_ss[3])
                    + (sm.r.sm_ss[4] + sm.r.sm_ss[5] + sm.r.sm_ss[6] + sm.r.sm_ss[7]);
    const float ir = rsqrtf(tot / (float)H + p.eps);
    v4i out_n;
    float nf[8];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t nb0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
      const uint32_t nb1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
      out_n[i] = (int)(nb0 | (nb1 << 16));
      nf[2 * i] = bf2f(nb0);
      nf[2 * i + 1] = bf2f(nb1);
      am = fmaxf(am, fmaxf(fabsf(nf[2 * i]), fabsf(nf[2 * i + 1])));
    }
    __builtin_amdgcn_raw_buffer_store_b128(out_n, rsrc(p.norm_out), ((size_t)row * H + gcol) * 2, 0, A_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    // Zero-barrier per-wave norm_rdy: wave `wave` owns cols wave*512..wave*512+511
    if (lane == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(
          (int)epoch, rsrc(rp.router_flags + (96 + par * 64 + wave * 8) * 16), row * 64, 0, A_SC1);
    }
    // Deferred res_out + blk128 FP8-eo (hidden behind router GEMM!)
    *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;
    if (p.xq_eo) {
      const int c_blk = tid >> 4, col8 = tid & 15;
      am = fmaxf(am, __shfl_xor(am, 1));
      am = fmaxf(am, __shfl_xor(am, 2));
      am = fmaxf(am, __shfl_xor(am, 4));
      am = fmaxf(am, __shfl_xor(am, 8));
      const float sc = fmaxf(am, 1e-10f) / 240.f;
      const float inv = 1.f / sc;
      if (col8 == 0) p.xs_eo[(size_t)row * NCH + c_blk] = sc;
      const int kb = col8 >> 2, kg_i = col8 & 3;
      uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
      uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
      uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
      uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
      uint32_t* dst = p.xq_eo + ((size_t)row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2;
      *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
    }
    if (tid == 0) {
      if (rtr_inc_ret_llc(p.ctl + 16) + 1u == (unsigned)p.M) {
        rtr_store_llc(p.ctl + 16, 0u);
        rtr_store_llc(p.ctl + 0, epoch + 1u);
      }
    }
    if (row != 0) return;

    // Fused router consumer (row == 0): 8 waves = 8 rows
    if (tid < ROUTER_E) sm.cons.cnt[tid] = 0;
    if (tid == 0) sm.cons.ng_done = 0;
    const unsigned want = next_ep;
    if (tid < 32) {
      const auto r_done = rsrc(rp.router_flags + 224 * 16);
      unsigned rd = (unsigned)BLD1(r_done, tid * 64, A_SC1);
      for (int spin = 0; (int)(rd - want) < 0; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 2048) __builtin_amdgcn_s_sleep(1);
        rd = (unsigned)BLD1(r_done, tid * 64, A_SC1);
      }
    }
    bar();

    const auto rp_rsrc = rsrc(rp.router_part + par * 16 * ROUTER_E);
    const int r_out = wave;
    if (r_out < p.M) {
      const bool valid = r_out < vr_val;
      const uint32_t off = (uint32_t)(((size_t)r_out * ROUTER_E + lane * 4) * 4);
      const v4f vals = __builtin_bit_cast(v4f, BLD(rp_rsrc, off, A_SC1));
      __builtin_amdgcn_raw_buffer_store_b128(((v4i){0, 0, 0, 0}), rp_rsrc, off, 0, A_SC1);
      const float g0 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[0] * 1.44269504088896340736f)));
      const float g1 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[1] * 1.44269504088896340736f)));
      const float g2 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[2] * 1.44269504088896340736f)));
      const float g3 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[3] * 1.44269504088896340736f)));
      sm.cons.g[wave][lane * 4 + 0] = g0;
      sm.cons.g[wave][lane * 4 + 1] = g1;
      sm.cons.g[wave][lane * 4 + 2] = g2;
      sm.cons.g[wave][lane * 4 + 3] = g3;
      float sc0 = g0 + bias4[0], sc1 = g1 + bias4[1], sc2 = g2 + bias4[2], sc3 = g3 + bias4[3];
      int id0 = lane * 4 + 0, id1 = lane * 4 + 1, id2 = lane * 4 + 2, id3 = lane * 4 + 3;
      rtr_cswap_nog(sc0, sc1, id0, id1);
      rtr_cswap_nog(sc2, sc3, id2, id3);
      rtr_cswap_nog(sc0, sc2, id0, id2);
      rtr_cswap_nog(sc1, sc3, id1, id3);
      rtr_cswap_nog(sc1, sc2, id1, id2);
      constexpr float NEG_INF = -3.402823466e+38f;
      int my_id = -1;
#pragma unroll
      for (int slot = 0; slot < ROUTER_TOPK; slot++) {
        const float gm = rtr_wave64_max_dpp(sc0);
        const int win = __ffsll(__ballot(sc0 == gm)) - 1;
        const int wid = __builtin_amdgcn_readlane(id0, win);
        if (lane == slot) my_id = wid;
        const bool iw = (lane == win);
        sc0 = iw ? sc1 : sc0; sc1 = iw ? sc2 : sc1; sc2 = iw ? sc3 : sc2; sc3 = iw ? NEG_INF : sc3;
        id0 = iw ? id1 : id0; id1 = iw ? id2 : id1; id2 = iw ? id3 : id2;
      }
      if (lane < ROUTER_TOPK) {
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const float my_sg = sm.cons.g[wave][my_id];
        float total = my_sg;
        total += __shfl_xor(total, 1);
        total += __shfl_xor(total, 2);
        total += __shfl_xor(total, 4);
        const int out_id = valid ? my_id : -1;
        const float out_w = valid ? (my_sg * __builtin_amdgcn_rcpf(total + 1e-20f)) : 0.f;
        const int sidx = r_out * ROUTER_TOPK + lane;
        rp.ids[sidx] = out_id;
        if ((unsigned)out_id < (unsigned)ROUTER_E) {
          const uint32_t pos = atomicAdd(&sm.cons.cnt[out_id], 1u);
          sm.cons.slots[out_id][pos] = (uint8_t)sidx;
        }
        rp.tw[sidx] = out_w;
      }
    }
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)next_ep, rsrc(p.ctl), 12, 0, A_SC1);
    // Exact v15_single_atomic_4w_group into V14Params buffers
    if (tid < ROUTER_E) {
      const uint32_t cnt = sm.cons.cnt[tid];
      const unsigned long long bm = __ballot(cnt > 0);
      const uint32_t wcnt = (uint32_t)__popcll(bm);
      uint32_t woff = 0;
      if (lane == 0) {
        uint32_t prev = atomicAdd(&sm.cons.ng_done, (1u << 16) | wcnt);
        woff = prev & 0xffffu;
        if ((prev >> 16) == 3u) rp.num_grps[0] = (int)(woff + wcnt);
      }
      woff = __builtin_amdgcn_readfirstlane(woff);
      if (cnt > 0) {
        const unsigned long long lower = (lane == 0) ? 0ull : (bm & ((1ull << lane) - 1ull));
        const int g = (int)(woff + (uint32_t)__popcll(lower));
        rp.grp_exp[g] = tid;
        rp.grp_cnt[g] = (int)cnt;
        rp.grp_slots[g * 16 + 0] = (int)sm.cons.slots[tid][0];
        if (cnt > 1) {
#pragma clang loop vectorize(disable) unroll(disable)
          for (uint32_t i = 1; i < cnt; i++) rp.grp_slots[g * 16 + i] = (int)sm.cons.slots[tid][i];
        }
      }
    }
    return;
  }

  // M8_FAST == false (M = 9..16): 272 WGs x 512T (256 W8A16 producers + 16 reducers, 4 consumers)
  constexpr int N_CONS = 4;
  __shared__ union {
    struct {
      v4i a_m16[8][16][17];
      float red_sep[8][16][16];
    } prod16;
    struct {
      uint32_t cnt[ROUTER_E];
      uint8_t slots[ROUTER_E][16];
      uint32_t ng_done;
    } grp;
  } sm;
  __shared__ unsigned s_epoch;
  __shared__ unsigned s_next_ep;

  if (b < NTILE) {
    unsigned my_epoch = 0;
    if (tid == 0) {
      my_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      s_epoch = my_epoch;
    }
    const int kg = lane >> 4, c = lane & 15;
    constexpr int KB_TOT = KO / 128;
    constexpr int KB_W = KB_TOT / 8;
    const int kb0 = wave * KB_W;
    const int row_c = (c < p.M) ? c : 0;
    const auto rx = rsrc(p.attn_out);
    const auto rw = rsrc(reinterpret_cast<const int8_t*>(p.w_pack) + (size_t)b * KB_TOT * 2048);
    const auto rs = rsrc(p.w_scale + (size_t)b * KB_TOT * 16);

    v4f acc = {0.f, 0.f, 0.f, 0.f};
    if constexpr (KB_W == 2) {
      const v4i w00 = BLD(rw, (kb0 + 0) * 2048 + lane * 16, 2);
      const v4i w10 = BLD(rw, (kb0 + 0) * 2048 + 1024 + lane * 16, 2);
      const v4i w01 = BLD(rw, (kb0 + 1) * 2048 + lane * 16, 2);
      const v4i w11 = BLD(rw, (kb0 + 1) * 2048 + 1024 + lane * 16, 2);
      const uint32_t sc_pk = (uint32_t)BLD1(rs, (wave * 16 + c) * 4, 2);
      const int r_in4 = lane >> 4, col8 = lane & 15;
#pragma unroll
      for (int rb = 0; rb < 16; rb += 4) {
        const int rr = (rb + r_in4 < p.M) ? (rb + r_in4) : 0;
        sm.prod16.a_m16[wave][rb + r_in4][col8] = BLD(rx, (rr * KO + kb0 * 128 + col8 * 8) * 2, 0);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      const v4i a0 = sm.prod16.a_m16[wave][row_c][kg + 0];
      const v4i a1 = sm.prod16.a_m16[wave][row_c][kg + 4];
      const v4i a2 = sm.prod16.a_m16[wave][row_c][kg + 8];
      const v4i a3 = sm.prod16.a_m16[wave][row_c][kg + 12];
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
      for (int rb = 0; rb < 16; rb += 4) {
        const int rr = (rb + r_in4 < p.M) ? (rb + r_in4) : 0;
        sm.prod16.a_m16[wave][rb + r_in4][col8] = BLD(rx, (rr * KO + kb0 * 128 + 128 + col8 * 8) * 2, 0);
      }
      v4f pd0 = {0.f, 0.f, 0.f, 0.f};
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), unpack_i8x4_bf16(w00.x), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), unpack_i8x4_bf16(w00.y), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), unpack_i8x4_bf16(w00.z), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), unpack_i8x4_bf16(w00.w), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a2), unpack_i8x4_bf16(w10.x), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a2), unpack_i8x4_bf16(w10.y), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a3), unpack_i8x4_bf16(w10.z), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a3), unpack_i8x4_bf16(w10.w), pd0, 0, 0, 0);
      const float ws0 = bf2f(sc_pk & 0xffffu);
      const float ws1 = bf2f(sc_pk >> 16);
#pragma unroll
      for (int r = 0; r < 4; r++) acc[r] = pd0[r] * ws0;
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      const v4i b0 = sm.prod16.a_m16[wave][row_c][kg + 0];
      const v4i b1 = sm.prod16.a_m16[wave][row_c][kg + 4];
      const v4i b2 = sm.prod16.a_m16[wave][row_c][kg + 8];
      const v4i b3 = sm.prod16.a_m16[wave][row_c][kg + 12];
      v4f pd1 = {0.f, 0.f, 0.f, 0.f};
      pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b0), unpack_i8x4_bf16(w01.x), pd1, 0, 0, 0);
      pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b0), unpack_i8x4_bf16(w01.y), pd1, 0, 0, 0);
      pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b1), unpack_i8x4_bf16(w01.z), pd1, 0, 0, 0);
      pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b1), unpack_i8x4_bf16(w01.w), pd1, 0, 0, 0);
      pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b2), unpack_i8x4_bf16(w11.x), pd1, 0, 0, 0);
      pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b2), unpack_i8x4_bf16(w11.y), pd1, 0, 0, 0);
      pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b3), unpack_i8x4_bf16(w11.z), pd1, 0, 0, 0);
      pd1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b3), unpack_i8x4_bf16(w11.w), pd1, 0, 0, 0);
#pragma unroll
      for (int r = 0; r < 4; r++) acc[r] += pd1[r] * ws1;
    } else {
      const v4i w00 = BLD(rw, kb0 * 2048 + lane * 16, 2);
      const v4i w10 = BLD(rw, kb0 * 2048 + 1024 + lane * 16, 2);
      const float ws0 = bf2f((uint32_t)p.w_scale[(size_t)b * KB_TOT * 16 + wave * 16 + c]);
      const int xk0 = (row_c * KO + kb0 * 128 + kg * 8) * 2;
      const v4i a0 = BLD(rx, xk0 + 0, 0);
      const v4i a1 = BLD(rx, xk0 + 64, 0);
      const v4i a2 = BLD(rx, xk0 + 128, 0);
      const v4i a3 = BLD(rx, xk0 + 192, 0);
      v4f pd0 = {0.f, 0.f, 0.f, 0.f};
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), unpack_i8x4_bf16(w00.x), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), unpack_i8x4_bf16(w00.y), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), unpack_i8x4_bf16(w00.z), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), unpack_i8x4_bf16(w00.w), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a2), unpack_i8x4_bf16(w10.x), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a2), unpack_i8x4_bf16(w10.y), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a3), unpack_i8x4_bf16(w10.z), pd0, 0, 0, 0);
      pd0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a3), unpack_i8x4_bf16(w10.w), pd0, 0, 0, 0);
#pragma unroll
      for (int r = 0; r < 4; r++) acc[r] = pd0[r] * ws0;
    }
#pragma unroll
    for (int r = 0; r < 4; r++) sm.prod16.red_sep[wave][kg * 4 + r][c] = acc[r];
    bar();

    if (wave == 0) {
      const unsigned epoch = __builtin_amdgcn_readfirstlane(my_epoch);
      const int par = (int)(epoch & 1u);
      if (lane < p.M * 2) {
        const int r_loc = lane >> 1, h8 = lane & 1;
        v4i pk;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
          const float s0 = (sm.prod16.red_sep[0][r_loc][c0] + sm.prod16.red_sep[1][r_loc][c0] + sm.prod16.red_sep[2][r_loc][c0] + sm.prod16.red_sep[3][r_loc][c0])
                         + (sm.prod16.red_sep[4][r_loc][c0] + sm.prod16.red_sep[5][r_loc][c0] + sm.prod16.red_sep[6][r_loc][c0] + sm.prod16.red_sep[7][r_loc][c0]);
          const float s1 = (sm.prod16.red_sep[0][r_loc][c1] + sm.prod16.red_sep[1][r_loc][c1] + sm.prod16.red_sep[2][r_loc][c1] + sm.prod16.red_sep[3][r_loc][c1])
                         + (sm.prod16.red_sep[4][r_loc][c1] + sm.prod16.red_sep[5][r_loc][c1] + sm.prod16.red_sep[6][r_loc][c1] + sm.prod16.red_sep[7][r_loc][c1]);
          pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
        }
        const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_loc * H + b * 16 + h8 * 8) * 2;
#pragma unroll
        for (int d = 1; d <= TP; d++) {
          const int peer = (p.rank + d) % TP;
          if (peer < p.tp) {
            if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SC1);
            else __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SYS);
          }
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + b * 64;
#pragma unroll
        for (int d = 1; d <= TP; d++) {
          const int peer = (p.rank + d) % TP;
          if (peer < p.tp) {
            if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SC1);
            else __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SYS);
          }
        }
      }
    }

    const int split = b & 15, nt = b >> 4;
    const int k0_32 = split * 8 + wave;
    const int k0 = k0_32 * 32 + kg * 8;
    v4i rw0;
    if constexpr (ROUTER_PACKED) {
      const auto rrw = rsrc(rp.router_w + ((size_t)nt * 128 + k0_32) * 64 * 8);
      rw0 = BLD(rrw, lane * 16, 2);
    } else {
      const int expert = nt * 16 + c;
      const auto rrw = rsrc(rp.router_w);
      rw0 = BLD(rrw, ((size_t)expert * H + k0) * 2, 2);
    }

    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);
    const auto r_rflg = rsrc(rp.router_flags + par * 32 * 16);
    if (tid == 0) {
      unsigned nr = (unsigned)BLD1(r_rflg, split * 64, A_SC1);
      for (int spin = 0; nr != epoch; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 2048) __builtin_amdgcn_s_sleep(1);
        nr = (unsigned)BLD1(r_rflg, split * 64, A_SC1);
      }
    }
    bar();

    const auto rn = rsrc(p.norm_out);
    const v4i na = BLD(rn, (row_c * H + k0) * 2, A_SC1);
    v4f rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(na), s01(rw0), (v4f){0.f, 0.f, 0.f, 0.f}, 0, 0, 0);
    rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(na), s23(rw0), rsum, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < 4; r++) sm.prod16.red_sep[wave][kg * 4 + r][c] = rsum[r];
    bar();

    if (wave != 0) return;
    float* rp_par = rp.router_part + par * 16 * ROUTER_E;
    const int col = lane & 15, r_in4 = lane >> 4;
    for (int rb = 0; rb < p.M; rb += 4) {
      const int outrow = rb + r_in4;
      if (outrow < p.M) {
        const float val = (sm.prod16.red_sep[0][outrow][col] + sm.prod16.red_sep[1][outrow][col] + sm.prod16.red_sep[2][outrow][col] + sm.prod16.red_sep[3][outrow][col])
                        + (sm.prod16.red_sep[4][outrow][col] + sm.prod16.red_sep[5][outrow][col] + sm.prod16.red_sep[6][outrow][col] + sm.prod16.red_sep[7][outrow][col]);
        rtr_fadd_llc(rp_par + (size_t)outrow * ROUTER_E + nt * 16 + col, val);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) rtr_inc_llc(rp.router_flags + 2 * 32 * 16 + nt * 16);
    return;
  }

  // 16 Reducer WGs (c = 0..15) for M = 9..16
  const int c = b - NTILE;
  if (tid == 0) {
    s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
    if (c < N_CONS) s_next_ep = (unsigned)BLD1(rsrc(p.ctl), 8, A_SC1) + 1u;
  }
  v4f bias4 = {0.f, 0.f, 0.f, 0.f};
  int vr_val = p.M;
  if (c < N_CONS) {
    bias4 = *reinterpret_cast<const v4f*>(rp.router_bias + lane * 4);
    if (rp.valid_rows) vr_val = rp.valid_rows[0];
  }
  const int ch_sub = wave >> 2, c_blk = c * 2 + ch_sub, w_loc = wave & 3;
  const int col8 = lane & 15, gcol = c_blk * CW + col8 * 8, sub_row = w_loc * 4 + (lane >> 4);
  v4i res_pk = {0, 0, 0, 0}, gam_pk = {0, 0, 0, 0};
  if (sub_row < p.M) {
    res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)sub_row * H + gcol);
    gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
  }
  bar();
  const unsigned epoch = s_epoch;
  const int par = (int)(epoch & 1u);
  const auto r_loc = rsrc(p.ipc[p.rank]);
  const auto r_ss = rsrc(p.ss_buf + par * MMAX * NCH);
  const auto r_tag = rsrc(p.ss_tag + par * MMAX * NCH);
  if (tid < p.tp * 16) {
    const int src = tid >> 4, tl = c * 16 + (tid & 15);
    const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FAST16_FLAG_OFF + tl * 64;
    unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
    for (int spin = 0; f != epoch; spin++) {
      if (spin > (1 << 22)) {
        trip(p, __LINE__);
        break;
      }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      f = (unsigned)BLD1(r_loc, foff, A_SYS);
    }
  }
  bar();
  v4i out_res = {0, 0, 0, 0};
  if (sub_row < p.M) {
    float s0[4], s1[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
      s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
    }
#pragma unroll
    for (int src = 0; src < TP; src++) {
      if (src < p.tp) {
        const int off = par * SLOT_BYTES + src * PEER_STRIDE + (sub_row * H + gcol) * 2;
        const v4i pk = (src == p.rank) ? BLD(r_loc, off, A_SC1) : BLD(r_loc, off, A_SYS);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          s0[i] += bf2f((uint32_t)pk[i] & 0xffffu);
          s1[i] += bf2f((uint32_t)pk[i] >> 16);
        }
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
      out_res[i] = (int)(b0 | (b1 << 16));
      const float f0 = bf2f(b0), f1 = bf2f(b1);
      ss += f0 * f0 + f1 * f1;
    }
    ss = wave_sum16(ss);
    if (col8 == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ss), r_ss, (sub_row * NCH + c_blk) * 4, 0, A_SC1);
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_tag, c * 64, 0, A_SC1);
  if (sub_row < p.M) *reinterpret_cast<v4i*>(p.res_out + (size_t)sub_row * H + gcol) = out_res;
  if (wave == 0) {
    const int ch16 = lane & 15;
    unsigned tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
    for (int spin = 0; __any(tg != epoch); spin++) {
      if (spin > (1 << 20)) {
        if (lane == 0) trip(p, __LINE__);
        break;
      }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      if (tg != epoch) tg = (unsigned)BLD1(r_tag, ch16 * 64, A_SC1);
    }
  }
  bar();
  float nf[8];
  float am = 0.f;
  if (sub_row < p.M) {
    const float s_lo = __int_as_float(BLD1(r_ss, (sub_row * NCH + col8) * 4, A_SC1));
    const float s_hi = __int_as_float(BLD1(r_ss, (sub_row * NCH + col8 + 16) * 4, A_SC1));
    const float tot = wave_sum16(s_lo + s_hi);
    const float ir = rsqrtf(tot / (float)H + p.eps);
    v4i out_n;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t b0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
      const uint32_t b1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
      out_n[i] = (int)(b0 | (b1 << 16));
      nf[2 * i] = bf2f(b0);
      nf[2 * i + 1] = bf2f(b1);
      am = fmaxf(am, fmaxf(fabsf(nf[2 * i]), fabsf(nf[2 * i + 1])));
    }
    __builtin_amdgcn_raw_buffer_store_b128(out_n, rsrc(p.norm_out), ((size_t)sub_row * H + gcol) * 2, 0, A_SC1);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(rp.router_flags + par * 32 * 16), c * 64, 0, A_SC1);
  }
  if (sub_row < p.M && p.xq_eo) {
    am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2));
    am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
    const float sc = fmaxf(am, 1e-10f) / 240.f;
    const float inv = 1.f / sc;
    if (col8 == 0) p.xs_eo[(size_t)sub_row * NCH + c_blk] = sc;
    const int kb = col8 >> 2, kg_i = col8 & 3;
    uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
    uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
    uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
    uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
    uint32_t* dst = p.xq_eo + ((size_t)sub_row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2;
    *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
  }
  if (tid == 0) {
    if (rtr_inc_ret_llc(p.ctl + 16) + 1u == 16u) {
      rtr_store_llc(p.ctl + 16, 0u);
      rtr_store_llc(p.ctl + 0, epoch + 1u);
    }
  }
  if (c >= N_CONS) return;

  if (c == 0) {
    if (tid < ROUTER_E) sm.grp.cnt[tid] = 0;
    if (tid == 0) sm.grp.ng_done = 0;
  }
  const unsigned next_ep = s_next_ep;
  const unsigned want = next_ep * 16u;
  if (tid < 16) {
    const auto r_done = rsrc(rp.router_flags + 2 * 32 * 16);
    unsigned rd = (unsigned)BLD1(r_done, tid * 64, A_SC1);
    for (int spin = 0; (int)(rd - want) < 0; spin++) {
      if (spin > (1 << 22)) {
        trip(p, __LINE__);
        break;
      }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      rd = (unsigned)BLD1(r_done, tid * 64, A_SC1);
    }
  }
  bar();

  const auto rp_rsrc = rsrc(rp.router_part + par * 16 * ROUTER_E);
  const int row = wave * N_CONS + c;
  if (row < p.M) {
    const bool valid = row < vr_val;
    const uint32_t off = (uint32_t)(((size_t)row * ROUTER_E + lane * 4) * 4);
    const v4f vals = __builtin_bit_cast(v4f, BLD(rp_rsrc, off, A_SC1));
    __builtin_amdgcn_raw_buffer_store_b128(((v4i){0, 0, 0, 0}), rp_rsrc, off, 0, A_SC1);
    const float g0 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[0] * 1.44269504088896340736f)));
    const float g1 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[1] * 1.44269504088896340736f)));
    const float g2 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[2] * 1.44269504088896340736f)));
    const float g3 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[3] * 1.44269504088896340736f)));
    int my_id;
    float my_sg, total;
    rtr_exact_presort_top8(
        g0 + bias4[0], g1 + bias4[1], g2 + bias4[2], g3 + bias4[3],
        g0, g1, g2, g3, lane, my_id, my_sg, total);
    if (lane < ROUTER_TOPK) {
      const int out_id = valid ? my_id : -1;
      const float out_w = valid ? (my_sg * __builtin_amdgcn_rcpf(total + 1e-20f)) : 0.f;
      const int sidx = row * ROUTER_TOPK + lane;
      if (c == 0) {
        rp.ids[sidx] = out_id;
        if ((unsigned)out_id < (unsigned)ROUTER_E) {
          const uint32_t pos = atomicAdd(&sm.grp.cnt[out_id], 1u);
          sm.grp.slots[out_id][pos] = (uint8_t)sidx;
        }
      } else {
        __builtin_amdgcn_raw_buffer_store_b32(out_id, rsrc(rp.ids), sidx * 4, 0, A_SC1);
      }
      rp.tw[sidx] = out_w;
    }
  }
  if (c > 0) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(rp.router_flags + par * 32 * 16), (16 + c) * 64, 0, A_SC1);
    }
    return;
  }
  if (wave == 0 && lane >= 1 && lane < N_CONS) {
    const auto r_f = rsrc(rp.router_flags + par * 32 * 16);
    unsigned f = (unsigned)BLD1(r_f, (16 + lane) * 64, A_SC1);
    for (int spin = 0; f != epoch; spin++) {
      if (spin > (1 << 20)) {
        trip(p, __LINE__);
        break;
      }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      f = (unsigned)BLD1(r_f, (16 + lane) * 64, A_SC1);
    }
  }
  bar();
  if (tid < p.M * ROUTER_TOPK) {
    const int r_id = tid / ROUTER_TOPK;
    if ((r_id % N_CONS) != 0) {
      const int out_id = BLD1(rsrc(rp.ids), tid * 4, A_SC1);
      if ((unsigned)out_id < (unsigned)ROUTER_E) {
        const uint32_t pos = atomicAdd(&sm.grp.cnt[out_id], 1u);
        sm.grp.slots[out_id][pos] = (uint8_t)tid;
      }
    }
  }
  bar();
  if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)next_ep, rsrc(p.ctl), 8, 0, A_SC1);
  if (tid < ROUTER_E) {
    const uint32_t cnt = sm.grp.cnt[tid];
    const unsigned long long bm = __ballot(cnt > 0);
    const uint32_t wcnt = (uint32_t)__popcll(bm);
    uint32_t woff = 0;
    if (lane == 0) {
      uint32_t prev = atomicAdd(&sm.grp.ng_done, (1u << 16) | wcnt);
      woff = prev & 0xffffu;
      if ((prev >> 16) == 3u) rp.num_grps[0] = (int)(woff + wcnt);
    }
    woff = __builtin_amdgcn_readfirstlane(woff);
    if (cnt > 0) {
      const unsigned long long lower = (lane == 0) ? 0ull : (bm & ((1ull << lane) - 1ull));
      const int g = (int)(woff + (uint32_t)__popcll(lower));
      rp.grp_exp[g] = tid;
      rp.grp_cnt[g] = (int)cnt;
      rp.grp_slots[g * 16 + 0] = (int)sm.grp.slots[tid][0];
      if (cnt > 1) {
#pragma clang loop vectorize(disable) unroll(disable)
        for (uint32_t i = 1; i < cnt; i++) rp.grp_slots[g * 16 + i] = (int)sm.grp.slots[tid][i];
      }
    }
  }
}

// ============================================================================
// High-Batch (M = 17..512) Ultra-Fast 3-Stage W8A8 o_proj + xGMI TP AR + Residual + RMSNorm (+ blk128 FP8-eo)
//   Stage 0 (`mimo_xgpu_o_quant_x_kernel`):
//     - Quantizes attn_out [M, KO] BF16 -> per-row blk128 INT8 xq [M, KO] + xs [M, KO/128] FP32
//       into local ipc[rank] + HI_XQ_OFF (1.08 MB, 100% L2-resident, ~1-2 us at M=512!).
//   Stage 1 (`mimo_xgpu_o_w8a8_gemm_kernel<MB, USE_Q_IPC>`):
//     - 2D tiled 4-wave (256T) GEMM: 1 WG computes [MB rows x 64 cols (4x16 N-tiles)]!
//       * MB=32 (M=17..63): 2x2 wave grid (1 M-tile of 16 x 2 N-tiles of 16 per wave)
//       * MB=64 (M=64..512): 2x2 wave grid (2 M-tiles of 16 x 2 N-tiles of 16 per wave)
//       * Full-K per wave (ZERO K-split LDS barriers!), reusing loaded INT8 weights across M-tiles
//         AND loaded INT8 activations across 2 N-tiles in registers!
//       * Native CDNA3 `v_mfma_i32_16x16x32_i8` reusing existing `wo_pack`/`wo_scale` with ZERO repacking!
//       * Direct register-to-IPC store (2x-smaller INT8 blk16 payload + bf16 scales for USE_Q_IPC=true,
//         or lossless BF16 for USE_Q_IPC=false).
//   Stage 2 (`mimo_xgpu_o_hi_reduce_kernel<MB, USE_Q_IPC>`):
//     - 1 WG (512T) per row: zero-barrier per-tile per-peer poll + sum + resid -> res_out
//       + single intra-WG LDS barrier RMSNorm -> norm_out (+ optional blk128 FP8-eo)!
// ============================================================================
__global__ void __launch_bounds__(256, 4) mimo_xgpu_o_quant_x_kernel(Params p) {
  const int tid = threadIdx.x;
  constexpr int NKB = KO / 128;  // 16 (TP4) or 8 (TP8)
  const int grp = tid >> 4;      // 0..15 (16 blocks of 128 cols per WG)
  const int c8 = tid & 15;       // 0..15 (8 bf16s = 16B per lane)
  const int total_blks = p.M * NKB;
  const int blk_id = blockIdx.x * 16 + grp;
  if (blk_id >= total_blks) return;

  const int row = blk_id / NKB;
  const int kb = blk_id - row * NKB;
  const auto rx = rsrc(p.attn_out);
  const v4i xv = BLD(rx, (row * KO + kb * 128 + c8 * 8) * 2, 0);

  float f[8];
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i]     = bf2f((uint32_t)xv[i] & 0xffffu);
    f[2 * i + 1] = bf2f((uint32_t)xv[i] >> 16);
    am = fmaxf(am, fmaxf(fabsf(f[2 * i]), fabsf(f[2 * i + 1])));
  }
  am = dpp_max16_f(am);
  const float am_c = fmaxf(am, 1.e-10f);
  const float sc = am_c * (1.f / 127.f);
  const float inv = 127.f * __builtin_amdgcn_rcpf(am_c);

  const int p0 = pack4_i8(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv);
  const int p1 = pack4_i8(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv);

  uint8_t* xq_base = p.ipc[p.rank] + HI_XQ_OFF;
  float* xs_base = reinterpret_cast<float*>(xq_base + HI_XQ_BYTES);
  __builtin_amdgcn_raw_buffer_store_b64((v2i){p0, p1}, rsrc(xq_base), row * KO + kb * 128 + c8 * 8, 0, A_SC1);
  if (c8 == 0) {
    __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rsrc(xs_base), (row * NKB + kb) * 4, 0, A_SC1);
  }
}

template <int MB, int NB_N16, bool USE_Q_IPC>
__global__ void __launch_bounds__(256, 2) mimo_xgpu_o_w8a8_gemm_kernel(Params p) {
  // High-throughput CDNA3 W8A8 GEMM (v_mfma_i32_16x16x32_i8) with double-buffered LDS xq+xs staging:
  //   4 waves in 2x2 grid: wm = wave >> 1 (0..1), wn = wave & 1 (0..1)
  //   NB_N16=4 -> 64 cols/WG (2 N-tiles/wave); NB_N16=8 -> 128 cols/WG (4 N-tiles/wave)
  //   Double-buffered LDS [2][MB][136B] (padded +8B to eliminate bank conflicts!) cuts activation traffic 4x-8x!
  static_assert(MB == 32 || MB == 64, "MB must be 32 or 64");
  static_assert(NB_N16 == 4 || NB_N16 == 8, "NB_N16 must be 4 or 8");
  constexpr int MW = MB / 2;         // 16 (MB=32) or 32 (MB=64)
  constexpr int MT_W = MW / 16;      // 1 (MB=32) or 2 (MB=64)
  constexpr int NW_T = NB_N16 / 2;   // 2 (64 cols/WG) or 4 (128 cols/WG)
  constexpr int KB_TOT = KO / 128;   // 16 (TP4) or 8 (TP8)
  constexpr int KB_PER_W8 = KB_TOT / 8;

  __shared__ union {
    struct {
      int8_t xq[2][MB][136];
      float xs[2][MB];
    } k;
    struct {
      int8_t q[MB][NB_N16 * 16 + 4];
      uint16_t sc[MB][NB_N16];
    } out_q;
    uint16_t out_bf[MB][NB_N16 * 16 + 2];
  } sm;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int wm = wave >> 1, wn = wave & 1;
  const int kg = lane >> 4, c = lane & 15;

  const int n_grid = H / (NB_N16 * 16);
  const int nb = blockIdx.x;
  const int mb = blockIdx.y;
  const int n_blk = ((nb & 7) * (n_grid >> 3)) | (nb >> 3);
  const int n16_base = n_blk * NB_N16 + wn * NW_T;
  const int m0 = mb * MB;
  if (m0 >= p.M) return;
  const int m_rem = min(MB, p.M - m0);
  const int wm_m0 = m0 + wm * MW;

  const unsigned epoch = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 20, A_SC1)) + 1u;
  const size_t par_off = HI_IPC_OFF + (size_t)(epoch & 1u) * HI_SLOT_BYTES;

  const uint8_t* xq_base = p.ipc[p.rank] + HI_XQ_OFF;
  const float* xs_base = reinterpret_cast<const float*>(xq_base + HI_XQ_BYTES);
  const auto rxq = rsrc(xq_base);
  const auto rxs = rsrc(xs_base);

  __amdgpu_buffer_rsrc_t rw[NW_T];
  const uint16_t* ws_p[NW_T];
#pragma unroll
  for (int nt = 0; nt < NW_T; nt++) {
    rw[nt] = rsrc(reinterpret_cast<const int8_t*>(p.w_pack) + (size_t)(n16_base + nt) * KB_TOT * 2048);
    ws_p[nt] = p.w_scale + (size_t)(n16_base + nt) * KB_TOT * 16;
  }

  v4f acc[MT_W][NW_T];
#pragma unroll
  for (int m = 0; m < MT_W; m++) {
#pragma unroll
    for (int nt = 0; nt < NW_T; nt++) acc[m][nt] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  const int ld_r = tid >> 3;         // 0..31
  const int ld_c16 = (tid & 7) * 16; // 0, 16, ..., 112
  constexpr int X_ROWS_T = MB / 32;  // 1 (MB=32) or 2 (MB=64)
  {
    v4i x0[X_ROWS_T];
#pragma unroll
    for (int i = 0; i < X_ROWS_T; i++) {
      const int rl = i * 32 + ld_r;
      x0[i] = (rl < m_rem) ? BLD(rxq, (m0 + rl) * KO + ld_c16, 0) : (v4i){0, 0, 0, 0};
    }
    const float xs0 = (tid < m_rem) ? __int_as_float(BLD1(rxs, (m0 + tid) * KB_TOT * 4, 0)) : 0.f;
#pragma unroll
    for (int i = 0; i < X_ROWS_T; i++) {
      *reinterpret_cast<v4i*>(&sm.k.xq[0][i * 32 + ld_r][ld_c16]) = x0[i];
    }
    if (tid < MB) sm.k.xs[0][tid] = xs0;
  }
  v4i wa[NW_T], wb[NW_T];
#pragma unroll
  for (int nt = 0; nt < NW_T; nt++) {
    wa[nt] = BLD(rw[nt], lane * 16, 2);
    wb[nt] = BLD(rw[nt], 1024 + lane * 16, 2);
  }
  bar();

#pragma clang loop unroll(disable)
  for (int kb = 0; kb < KB_TOT; kb++) {
    const int buf = kb & 1;
    const int nxt_buf = buf ^ 1;
    const int w8_idx = kb / KB_PER_W8;
    const int sub_s = kb - w8_idx * KB_PER_W8;
    const int ws_off = (w8_idx * 16 + c) * KB_PER_W8 + sub_s;
    float ws[NW_T];
#pragma unroll
    for (int nt = 0; nt < NW_T; nt++) ws[nt] = bf2f((uint32_t)ws_p[nt][ws_off]);

    // Issue next-kb activation + weight loads BEFORE MFMAs so global load latency hides behind MFMA!
    v4i nx[X_ROWS_T];
    float nxs = 0.f;
    v4i nwa[NW_T], nwb[NW_T];
    if (kb + 1 < KB_TOT) {
#pragma unroll
      for (int i = 0; i < X_ROWS_T; i++) {
        const int rl = i * 32 + ld_r;
        nx[i] = (rl < m_rem) ? BLD(rxq, (m0 + rl) * KO + (kb + 1) * 128 + ld_c16, 0) : (v4i){0, 0, 0, 0};
      }
      if (tid < m_rem) {
        nxs = __int_as_float(BLD1(rxs, ((m0 + tid) * KB_TOT + (kb + 1)) * 4, 0));
      }
      const int noff = (kb + 1) * 2048 + lane * 16;
#pragma unroll
      for (int nt = 0; nt < NW_T; nt++) {
        nwa[nt] = BLD(rw[nt], noff, 2);
        nwb[nt] = BLD(rw[nt], noff + 1024, 2);
      }
    }

#pragma unroll
    for (int m = 0; m < MT_W; m++) {
      const int rl = wm * MW + m * 16 + c;
      const long l0 = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][kg * 8]);
      const long l1 = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][32 + kg * 8]);
      const long l2 = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][64 + kg * 8]);
      const long l3 = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][96 + kg * 8]);
      float xsc[4];
#pragma unroll
      for (int r = 0; r < 4; r++) xsc[r] = sm.k.xs[buf][wm * MW + m * 16 + kg * 4 + r];

#pragma unroll
      for (int nt = 0; nt < NW_T; nt++) {
        v4i iacc = {0, 0, 0, 0};
        iacc = __builtin_amdgcn_mfma_i32_16x16x32_i8(l0, lo64(wa[nt]), iacc, 0, 0, 0);
        iacc = __builtin_amdgcn_mfma_i32_16x16x32_i8(l1, hi64(wa[nt]), iacc, 0, 0, 0);
        iacc = __builtin_amdgcn_mfma_i32_16x16x32_i8(l2, lo64(wb[nt]), iacc, 0, 0, 0);
        iacc = __builtin_amdgcn_mfma_i32_16x16x32_i8(l3, hi64(wb[nt]), iacc, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[m][nt][r] += (float)iacc[r] * (xsc[r] * ws[nt]);
      }
    }
    if (kb + 1 < KB_TOT) {
#pragma unroll
      for (int i = 0; i < X_ROWS_T; i++) {
        *reinterpret_cast<v4i*>(&sm.k.xq[nxt_buf][i * 32 + ld_r][ld_c16]) = nx[i];
      }
      if (tid < MB) sm.k.xs[nxt_buf][tid] = nxs;
#pragma unroll
      for (int nt = 0; nt < NW_T; nt++) { wa[nt] = nwa[nt]; wb[nt] = nwb[nt]; }
      bar();
    }
  }

  // Stage quantized (or BF16) WG output tile into dead LDS (sm.out_q / sm.out_bf),
  // then stream coalesced 64B/128B lines + 8B/16B packed scales to peers in ring order!
  bar();
  if constexpr (USE_Q_IPC) {
#pragma unroll
    for (int m = 0; m < MT_W; m++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int rl = wm * MW + m * 16 + kg * 4 + r;
        if (rl < m_rem) {
#pragma unroll
          for (int nt = 0; nt < NW_T; nt++) {
            const float val = acc[m][nt][r];
            const float am = fmaxf(dpp_max16_f(fabsf(val)), 1.e-10f);
            const uint16_t sc_bf = (uint16_t)f2bf(am * (1.f / 127.f));
            const float inv = 127.f * __builtin_amdgcn_rcpf(bf2f(sc_bf) * 127.f);
            const int qv = __float2int_rn(fminf(127.f, fmaxf(-127.f, val * inv))) & 0xff;
            const int b1 = __shfl_xor(qv, 1);
            const int b2 = __shfl_xor(qv, 2);
            const int b3 = __shfl_xor(b1, 2);
            const int lt = wn * NW_T + nt;
            if ((c & 3) == 0) {
              const int pk4 = qv | (b1 << 8) | (b2 << 16) | (b3 << 24);
              *reinterpret_cast<int*>(&sm.out_q.q[rl][lt * 16 + c]) = pk4;
            }
            if (c == 0) sm.out_q.sc[rl][lt] = sc_bf;
          }
        }
      }
    }
    bar();

    // Coalesced 256-thread peer push in ring order (eliminates 7:1 incast & 16x uncoalesced xGMI packets!):
    //   NB_N16=4: 64B/row -> 4 threads/row x b128 (full 64B cache line!); scales: 8B/row -> b64!
    //   NB_N16=8: 128B/row -> 8 threads/row x b128 (2x 64B cache lines!); scales: 16B/row -> b128!
    if constexpr (NB_N16 == 4) {
      const int r_sub = tid >> 2;         // 0..63
      const int c16 = (tid & 3) * 16;     // 0, 16, 32, 48
      const bool valid_q = (r_sub < m_rem);
      const v4i q_val = valid_q ? *reinterpret_cast<const v4i*>(&sm.out_q.q[r_sub][c16]) : (v4i){0, 0, 0, 0};
      const bool valid_s = (tid < m_rem);
      const v2i sc_val = valid_s ? *reinterpret_cast<const v2i*>(&sm.out_q.sc[tid][0]) : (v2i){0, 0};
      const int q_off = p.rank * HI_PEER_STRIDE + (m0 + r_sub) * H + n_blk * 64 + c16;
      const int s_off = p.rank * HI_PEER_STRIDE + HI_QSC_OFF + ((m0 + tid) * NTILE + n_blk * 4) * 2;
      // Push remote peers first in ring order (d=1..TP-1, A_SYS), then local self (A_SC1)!
#pragma unroll
      for (int d = 1; d < TP; d++) {
        const int peer = (p.rank + d) & (TP - 1);
        if (peer < p.tp) {
          const auto rp = rsrc(p.ipc[peer] + par_off);
          if (valid_q) __builtin_amdgcn_raw_buffer_store_b128(q_val, rp, q_off, 0, A_SYS);
          if (valid_s) __builtin_amdgcn_raw_buffer_store_b64(sc_val, rp, s_off, 0, A_SYS);
        }
      }
      {
        const auto rp_self = rsrc(p.ipc[p.rank] + par_off);
        if (valid_q) __builtin_amdgcn_raw_buffer_store_b128(q_val, rp_self, q_off, 0, A_SC1);
        if (valid_s) __builtin_amdgcn_raw_buffer_store_b64(sc_val, rp_self, s_off, 0, A_SC1);
      }
    } else {
      const int r_sub = tid >> 3;         // 0..31
      const int c16 = (tid & 7) * 16;     // 0, 16, ..., 112
      constexpr int Q_ITERS = MB / 32;
      v4i q_val[Q_ITERS];
#pragma unroll
      for (int i = 0; i < Q_ITERS; i++) {
        const int rl = i * 32 + r_sub;
        q_val[i] = (rl < m_rem) ? *reinterpret_cast<const v4i*>(&sm.out_q.q[rl][c16]) : (v4i){0, 0, 0, 0};
      }
      const bool valid_s = (tid < m_rem);
      const v4i sc_val = valid_s ? *reinterpret_cast<const v4i*>(&sm.out_q.sc[tid][0]) : (v4i){0, 0, 0, 0};
      const int s_off = p.rank * HI_PEER_STRIDE + HI_QSC_OFF + ((m0 + tid) * NTILE + n_blk * 8) * 2;
#pragma unroll
      for (int d = 1; d < TP; d++) {
        const int peer = (p.rank + d) & (TP - 1);
        if (peer < p.tp) {
          const auto rp = rsrc(p.ipc[peer] + par_off);
#pragma unroll
          for (int i = 0; i < Q_ITERS; i++) {
            const int rl = i * 32 + r_sub;
            if (rl < m_rem) {
              const int q_off = p.rank * HI_PEER_STRIDE + (m0 + rl) * H + n_blk * 128 + c16;
              __builtin_amdgcn_raw_buffer_store_b128(q_val[i], rp, q_off, 0, A_SYS);
            }
          }
          if (valid_s) __builtin_amdgcn_raw_buffer_store_b128(sc_val, rp, s_off, 0, A_SYS);
        }
      }
      {
        const auto rp_self = rsrc(p.ipc[p.rank] + par_off);
#pragma unroll
        for (int i = 0; i < Q_ITERS; i++) {
          const int rl = i * 32 + r_sub;
          if (rl < m_rem) {
            const int q_off = p.rank * HI_PEER_STRIDE + (m0 + rl) * H + n_blk * 128 + c16;
            __builtin_amdgcn_raw_buffer_store_b128(q_val[i], rp_self, q_off, 0, A_SC1);
          }
        }
        if (valid_s) __builtin_amdgcn_raw_buffer_store_b128(sc_val, rp_self, s_off, 0, A_SC1);
      }
    }
  } else {
#pragma unroll
    for (int m = 0; m < MT_W; m++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int rl = wm * MW + m * 16 + kg * 4 + r;
        if (rl < m_rem) {
#pragma unroll
          for (int nt = 0; nt < NW_T; nt++) {
            const uint32_t bf = f2bf(acc[m][nt][r]);
            const uint32_t bf_odd = __shfl_xor(bf, 1);
            const int lt = wn * NW_T + nt;
            if ((c & 1) == 0) {
              *reinterpret_cast<uint32_t*>(&sm.out_bf[rl][lt * 16 + c]) = bf | (bf_odd << 16);
            }
          }
        }
      }
    }
    bar();
    // Coalesced BF16 peer push: 8 threads/row x 16B = 128B/row (NB_N16=4) or 16 threads/row x 16B = 256B/row (NB_N16=8)
    constexpr int T_PER_ROW = (NB_N16 * 16) / 8;  // 8 (NB_N16=4) or 16 (NB_N16=8)
    constexpr int R_PER_PASS = 256 / T_PER_ROW;   // 32 or 16
    constexpr int N_PASS = MB / R_PER_PASS;       // 1, 2, or 4
    const int r_sub = tid / T_PER_ROW;
    const int c8 = (tid & (T_PER_ROW - 1)) * 8;
    v4i bf_val[N_PASS];
#pragma unroll
    for (int i = 0; i < N_PASS; i++) {
      const int rl = i * R_PER_PASS + r_sub;
      bf_val[i] = (rl < m_rem) ? *reinterpret_cast<const v4i*>(&sm.out_bf[rl][c8]) : (v4i){0, 0, 0, 0};
    }
#pragma unroll
    for (int d = 1; d < TP; d++) {
      const int peer = (p.rank + d) & (TP - 1);
      if (peer < p.tp) {
        const auto rp = rsrc(p.ipc[peer] + par_off);
#pragma unroll
        for (int i = 0; i < N_PASS; i++) {
          const int rl = i * R_PER_PASS + r_sub;
          if (rl < m_rem) {
            const int off = p.rank * HI_PEER_STRIDE + ((m0 + rl) * H + n_blk * (NB_N16 * 16) + c8) * 2;
            __builtin_amdgcn_raw_buffer_store_b128(bf_val[i], rp, off, 0, A_SYS);
          }
        }
      }
    }
    {
      const auto rp_self = rsrc(p.ipc[p.rank] + par_off);
#pragma unroll
      for (int i = 0; i < N_PASS; i++) {
        const int rl = i * R_PER_PASS + r_sub;
        if (rl < m_rem) {
          const int off = p.rank * HI_PEER_STRIDE + ((m0 + rl) * H + n_blk * (NB_N16 * 16) + c8) * 2;
          __builtin_amdgcn_raw_buffer_store_b128(bf_val[i], rp_self, off, 0, A_SC1);
        }
      }
    }
  }

  if (p.tp > 1) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid < NB_N16) {
      const int n16_f = n_blk * NB_N16 + tid;
      const int foff = p.rank * HI_PEER_STRIDE + HI_FLAG_OFF + (mb * NTILE + n16_f) * 4;
#pragma unroll
      for (int d = 1; d < TP; d++) {
        const int peer = (p.rank + d) & (TP - 1);
        if (peer < p.tp) {
          uint8_t* pbase = p.ipc[peer] + par_off;
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(pbase), foff, 0, A_SYS);
        }
      }
    }
  }
}

// High-Batch BF16 2D-Tiled GEMM Producer (when w_scale == nullptr, M = 17..512)
template <int MB, int NB_N16, bool USE_Q_IPC>
__global__ void __launch_bounds__(256, 4) mimo_xgpu_o_bf16_prod_kernel(Params p) {
  static_assert(MB == 32 || MB == 64, "MB must be 32 or 64");
  static_assert(NB_N16 == 2 || NB_N16 == 4, "NB_N16 must be 2 or 4");
  constexpr int MW = MB / 2;
  constexpr int MT_W = MW / 16;
  constexpr int NW_T = NB_N16 / 2;
  constexpr int KBLOCKS = KO / 64;   // 32 (TP4) or 16 (TP8)

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int wm = wave >> 1, wn = wave & 1;
  const int kg = lane >> 4, c = lane & 15;

  const int n_grid = H / (NB_N16 * 16);
  const int nb = blockIdx.x;
  const int mb = blockIdx.y;
  const int n_blk = ((nb & 7) * (n_grid >> 3)) | (nb >> 3);
  const int n16_0 = n_blk * NB_N16 + wn * NW_T;
  const int n16_1 = (NW_T == 2) ? (n16_0 + 1) : n16_0;
  const int m0 = mb * MB;
  if (m0 >= p.M) return;
  const int wm_m0 = m0 + wm * MW;

  const unsigned epoch = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 20, A_SC1)) + 1u;
  const size_t par_off = HI_IPC_OFF + (size_t)(epoch & 1u) * HI_SLOT_BYTES;

  const auto rx = rsrc(p.attn_out);
  const auto rw0 = rsrc(p.w_pack + (size_t)n16_0 * KBLOCKS * 1024);
  const auto rw1 = rsrc(p.w_pack + (size_t)n16_1 * KBLOCKS * 1024);

  int x_base[MT_W];
  bool valid[MT_W];
#pragma unroll
  for (int m = 0; m < MT_W; m++) {
    const int row = wm_m0 + m * 16 + c;
    valid[m] = row < p.M;
    x_base[m] = ((valid[m] ? row : 0) * KO + kg * 8) * 2;
  }

  v4f acc0[MT_W], acc1[MT_W];
#pragma unroll
  for (int m = 0; m < MT_W; m++) {
    acc0[m] = (v4f){0.f, 0.f, 0.f, 0.f};
    if constexpr (NW_T == 2) acc1[m] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  v4i w0a = BLD(rw0, lane * 16, 2);
  v4i w0b = BLD(rw0, 1024 + lane * 16, 2);
  v4i w1a = {0, 0, 0, 0}, w1b = {0, 0, 0, 0};
  if constexpr (NW_T == 2) {
    w1a = BLD(rw1, lane * 16, 2);
    w1b = BLD(rw1, 1024 + lane * 16, 2);
  }

#pragma clang loop unroll(disable)
  for (int blk = 0; blk < KBLOCKS; blk++) {
    v4i nw0a, nw0b, nw1a, nw1b;
    if (blk + 1 < KBLOCKS) {
      const int noff = (blk + 1) * 2048 + lane * 16;
      nw0a = BLD(rw0, noff, 2);
      nw0b = BLD(rw0, noff + 1024, 2);
      if constexpr (NW_T == 2) {
        nw1a = BLD(rw1, noff, 2);
        nw1b = BLD(rw1, noff + 1024, 2);
      }
    }
    const v4s w0_0 = s01(w0a), w0_1 = s23(w0a), w0_2 = s01(w0b), w0_3 = s23(w0b);
#pragma unroll
    for (int m = 0; m < MT_W; m++) {
      const v4i a0 = valid[m] ? BLD(rx, x_base[m] + blk * 128, 0) : (v4i){0, 0, 0, 0};
      const v4i a1 = valid[m] ? BLD(rx, x_base[m] + blk * 128 + 64, 0) : (v4i){0, 0, 0, 0};
      const v4s a0_lo = s01(a0), a0_hi = s23(a0), a1_lo = s01(a1), a1_hi = s23(a1);
      acc0[m] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0_lo, w0_0, acc0[m], 0, 0, 0);
      acc0[m] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0_hi, w0_1, acc0[m], 0, 0, 0);
      acc0[m] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1_lo, w0_2, acc0[m], 0, 0, 0);
      acc0[m] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1_hi, w0_3, acc0[m], 0, 0, 0);
      if constexpr (NW_T == 2) {
        acc1[m] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0_lo, s01(w1a), acc1[m], 0, 0, 0);
        acc1[m] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0_hi, s23(w1a), acc1[m], 0, 0, 0);
        acc1[m] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1_lo, s01(w1b), acc1[m], 0, 0, 0);
        acc1[m] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1_hi, s23(w1b), acc1[m], 0, 0, 0);
      }
    }
    w0a = nw0a; w0b = nw0b;
    if constexpr (NW_T == 2) { w1a = nw1a; w1b = nw1b; }
  }

  auto store_tile = [&](int out_row, int n16_tile, float val) {
    if constexpr (USE_Q_IPC) {
      const float am = fmaxf(dpp_max16_f(fabsf(val)), 1.e-10f);
      const uint16_t sc_bf = (uint16_t)f2bf(am * (1.f / 127.f));
      const float inv = 127.f * __builtin_amdgcn_rcpf(bf2f(sc_bf) * 127.f);
      const int qv = __float2int_rn(fminf(127.f, fmaxf(-127.f, val * inv))) & 0xff;
      const int b1 = __shfl_xor(qv, 1);
      const int b2 = __shfl_xor(qv, 2);
      const int b3 = __shfl_xor(b1, 2);
      const int pk4 = qv | (b1 << 8) | (b2 << 16) | (b3 << 24);
      const int w1 = __shfl_xor(pk4, 4);
      const int w2 = __shfl_xor(pk4, 8);
      const int w3 = __shfl_xor(w1, 8);
      if (c == 0) {
        const v4i pk16 = {pk4, w1, w2, w3};
        const int q_off = p.rank * HI_PEER_STRIDE + out_row * H + n16_tile * 16;
        const int s_off = p.rank * HI_PEER_STRIDE + HI_QSC_OFF + (out_row * NTILE + n16_tile) * 2;
#pragma unroll
        for (int d = 1; d <= TP; d++) {
          const int peer = (p.rank + d) % TP;
          if (peer < p.tp) {
            uint8_t* pbase = p.ipc[peer] + par_off;
            if (peer == p.rank) {
              __builtin_amdgcn_raw_buffer_store_b128(pk16, rsrc(pbase), q_off, 0, A_SC1);
              __builtin_amdgcn_raw_buffer_store_b16((short)sc_bf, rsrc(pbase), s_off, 0, A_SC1);
            } else {
              __builtin_amdgcn_raw_buffer_store_b128(pk16, rsrc(pbase), q_off, 0, A_SYS);
              __builtin_amdgcn_raw_buffer_store_b16((short)sc_bf, rsrc(pbase), s_off, 0, A_SYS);
            }
          }
        }
      }
    } else {
      const uint32_t bf = f2bf(val);
      const uint32_t bf_odd = __shfl_xor(bf, 1);
      const int pk2 = (int)(bf | (bf_odd << 16));
      const int w1 = __shfl_xor(pk2, 2);
      const int w2 = __shfl_xor(pk2, 4);
      const int w3 = __shfl_xor(w1, 4);
      if ((c & 7) == 0) {
        const v4i pk8 = {pk2, w1, w2, w3};
        const int off = p.rank * HI_PEER_STRIDE + (out_row * H + n16_tile * 16 + c) * 2;
#pragma unroll
        for (int d = 1; d <= TP; d++) {
          const int peer = (p.rank + d) % TP;
          if (peer < p.tp) {
            uint8_t* pbase = p.ipc[peer] + par_off;
            if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk8, rsrc(pbase), off, 0, A_SC1);
            else __builtin_amdgcn_raw_buffer_store_b128(pk8, rsrc(pbase), off, 0, A_SYS);
          }
        }
      }
    }
  };

#pragma unroll
  for (int m = 0; m < MT_W; m++) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int out_row = wm_m0 + m * 16 + kg * 4 + r;
      if (out_row < p.M) {
        store_tile(out_row, n16_0, acc0[m][r]);
        if constexpr (NW_T == 2) store_tile(out_row, n16_1, acc1[m][r]);
      }
    }
  }

  if (p.tp > 1) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid < NB_N16) {
      const int n16_f = n_blk * NB_N16 + tid;
      const int foff = p.rank * HI_PEER_STRIDE + HI_FLAG_OFF + (mb * NTILE + n16_f) * 4;
#pragma unroll
      for (int d = 1; d < TP; d++) {
        const int peer = (p.rank + d) % TP;
        if (peer < p.tp) {
          uint8_t* pbase = p.ipc[peer] + par_off;
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(pbase), foff, 0, A_SYS);
        }
      }
    }
  }
}

// Stage 2 High-Batch RowPar Reducer (1 WG = 512T = 1 row of 4096 cols, grid = M WGs!)
// Zero ss_buf/ss_tag cross-WG barriers! Single intra-WG LDS barrier for RMSNorm + optional blk128 FP8-eo!
// Advances ctl[0] epoch only when the LAST reducer WG finishes (via atomic counter ctl[4]) so all WGs read the same epoch!
template <int MB, bool USE_Q_IPC>
__global__ void __launch_bounds__(512, 2) mimo_xgpu_o_hi_reduce_kernel(Params p) {
  const int row = blockIdx.x;
  if (row >= p.M) return;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int mb = row / MB;
  const int my_tl = tid >> 1;  // 0..255 (2 threads/tile = 16 cols)
  const int gcol = tid * 8;

  __shared__ float sm_ss[8];
  const unsigned ep = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 20, A_SC1)) + 1u;
  const size_t par_off = HI_IPC_OFF + (size_t)(ep & 1u) * HI_SLOT_BYTES;
  const auto r_loc = rsrc(p.ipc[p.rank] + par_off);

  // Preload resid and gamma while polling peer flags
  const v4i res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
  const v4i gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);

  // Zero-barrier per-tile per-peer poll + sum (each thread polls ONLY its own tile `my_tl`!)
  float s0[4], s1[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
    s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
  }

  // Local rank first (zero poll, already done on same stream -> overlapped with remote xGMI!),
  // then even-lane A_SYS flag poll (halves polling traffic) + pipelined remote peer loads!
  if constexpr (USE_Q_IPC) {
    const int q_off0 = p.rank * HI_PEER_STRIDE + row * H + gcol;
    const int s_off0 = p.rank * HI_PEER_STRIDE + HI_QSC_OFF + (row * NTILE + my_tl) * 2;
    const v2i qpk0 = BLD2(r_loc, q_off0, A_SC1);
    const uint16_t sc0_u16 = (uint16_t)__builtin_amdgcn_raw_buffer_load_b16(r_loc, s_off0, 0, A_SC1);
    const float sc0 = bf2f((uint32_t)sc0_u16);
    s0[0] += i8_b0(qpk0.x) * sc0;
    s1[0] += i8_b1(qpk0.x) * sc0;
    s0[1] += i8_b2(qpk0.x) * sc0;
    s1[1] += i8_b3(qpk0.x) * sc0;
    s0[2] += i8_b0(qpk0.y) * sc0;
    s1[2] += i8_b1(qpk0.y) * sc0;
    s0[3] += i8_b2(qpk0.y) * sc0;
    s1[3] += i8_b3(qpk0.y) * sc0;
  } else {
    const int off0 = p.rank * HI_PEER_STRIDE + (row * H + gcol) * 2;
    const v4i pk0 = BLD(r_loc, off0, A_SC1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] += bf2f((uint32_t)pk0[i] & 0xffffu);
      s1[i] += bf2f((uint32_t)pk0[i] >> 16);
    }
  }

  if (p.tp > 1) {
    const int flg_base = HI_FLAG_OFF + (mb * NTILE + my_tl) * 4;
    if ((tid & 1) == 0) {
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
          const int src = (p.rank + d) % p.tp;
          const int foff = src * HI_PEER_STRIDE + flg_base;
          unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
          for (int spin = 0; f != ep; spin++) {
            if (spin > (1 << 22)) {
              trip(p, __LINE__);
              break;
            }
            asm volatile("" ::: "memory");
            if (spin >= 4096) __builtin_amdgcn_s_sleep(16);
            else if (spin >= 128) __builtin_amdgcn_s_sleep(1);
            f = (unsigned)BLD1(r_loc, foff, A_SYS);
          }
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
    if constexpr (USE_Q_IPC) {
      v2i qpk_r[TP - 1];
      uint16_t sc_r[TP - 1];
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
          const int src = (p.rank + d) % p.tp;
          const int q_off = src * HI_PEER_STRIDE + row * H + gcol;
          const int s_off = src * HI_PEER_STRIDE + HI_QSC_OFF + (row * NTILE + my_tl) * 2;
          qpk_r[d - 1] = BLD2(r_loc, q_off, A_SYS);
          sc_r[d - 1] = (uint16_t)__builtin_amdgcn_raw_buffer_load_b16(r_loc, s_off, 0, A_SYS);
        }
      }
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
          const v2i qpk = qpk_r[d - 1];
          const float sc = bf2f((uint32_t)sc_r[d - 1]);
          s0[0] += i8_b0(qpk.x) * sc;
          s1[0] += i8_b1(qpk.x) * sc;
          s0[1] += i8_b2(qpk.x) * sc;
          s1[1] += i8_b3(qpk.x) * sc;
          s0[2] += i8_b0(qpk.y) * sc;
          s1[2] += i8_b1(qpk.y) * sc;
          s0[3] += i8_b2(qpk.y) * sc;
          s1[3] += i8_b3(qpk.y) * sc;
        }
      }
    } else {
      if constexpr (TP <= 4) {
        v4i pk_r[TP - 1];
#pragma unroll
        for (int d = 1; d < TP; d++) {
          if (d < p.tp) {
            const int src = (p.rank + d) % p.tp;
            const int off = src * HI_PEER_STRIDE + (row * H + gcol) * 2;
            pk_r[d - 1] = BLD(r_loc, off, A_SYS);
          }
        }
#pragma unroll
        for (int d = 1; d < TP; d++) {
          if (d < p.tp) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
              s0[i] += bf2f((uint32_t)pk_r[d - 1][i] & 0xffffu);
              s1[i] += bf2f((uint32_t)pk_r[d - 1][i] >> 16);
            }
          }
        }
      } else {
        v4i cur = BLD(r_loc, ((p.rank + 1) % p.tp) * HI_PEER_STRIDE + (row * H + gcol) * 2, A_SYS);
        v4i nxt = {0, 0, 0, 0};
        if (2 < p.tp) {
          nxt = BLD(r_loc, ((p.rank + 2) % p.tp) * HI_PEER_STRIDE + (row * H + gcol) * 2, A_SYS);
        }
#pragma unroll
        for (int d = 1; d < TP; d++) {
          if (d < p.tp) {
            v4i pk_c = cur;
            cur = nxt;
            if (d + 2 < p.tp) {
              nxt = BLD(r_loc, ((p.rank + d + 2) % p.tp) * HI_PEER_STRIDE + (row * H + gcol) * 2, A_SYS);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
              s0[i] += bf2f((uint32_t)pk_c[i] & 0xffffu);
              s1[i] += bf2f((uint32_t)pk_c[i] >> 16);
            }
          }
        }
      }
    }
  }

  v4i out_res;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
    out_res[i] = (int)(b0 | (b1 << 16));
    const float f0 = bf2f(b0), f1 = bf2f(b1);
    ss += f0 * f0 + f1 * f1;
  }
  ss = wave_sum64(ss);
  if (lane == 0) sm_ss[wave] = ss;
  *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;
  bar();

  const float tot = (sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3])
                  + (sm_ss[4] + sm_ss[5] + sm_ss[6] + sm_ss[7]);
  const float ir = rsqrtf(tot / (float)H + p.eps);
  v4i out_n;
  float nf[8];
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t nb0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
    const uint32_t nb1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
    out_n[i] = (int)(nb0 | (nb1 << 16));
    nf[2 * i] = bf2f(nb0);
    nf[2 * i + 1] = bf2f(nb1);
    am = fmaxf(am, fmaxf(fabsf(nf[2 * i]), fabsf(nf[2 * i + 1])));
  }
  *reinterpret_cast<v4i*>(p.norm_out + (size_t)row * H + gcol) = out_n;
  if (p.xq_eo) {
    const int c_blk = tid >> 4;
    const int col8 = tid & 15;
    am = dpp_max16_f(am);
    const float sc = fmaxf(am, 1e-10f) / 240.f;
    const float inv = 1.f / sc;
    if (col8 == 0) p.xs_eo[(size_t)row * NCH + c_blk] = sc;
    const int kb = col8 >> 2;
    const int kg_i = col8 & 3;
    uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
    uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
    uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
    uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
    uint32_t* dst = p.xq_eo + ((size_t)row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2;
    *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
  }

  // Ensure all M reducer WGs have read ctl[0] before advancing epoch (last WG advances ctl[0]!)
  if (tid == 0) {
    if (rtr_inc_ret_llc(p.ctl + 4) + 1u == (unsigned)p.M) {
      rtr_store_llc(p.ctl + 4, 0u);
      rtr_store_llc(p.ctl + 5, ep);
    }
  }
}

// ============================================================================
// TP8 High-Batch (M = 192..512) 2-Stage INT8 Reduce-Scatter + BF16 All-Gather
//   Cuts per-GPU xGMI traffic from 14.7 MB (7-peer All-to-All) to 5.52 MB (1.84 MB RS + 3.68 MB AG)!
//   Stage 1 (`mimo_xgpu_o_w8a8_gemm_rs_tp8_kernel<64, 4>`):
//     - Same coalesced LDS-staged W8A8 GEMM + INT8 blk16 quant as `w8a8_gemm_kernel<64, 4, true>`,
//       but pushes each row `r` ONLY to its single owner rank `owner = r & 7`!
//     - Each of the 4 waves handles 2 owners in ring order (wave-uniform `rsrc`, full 64B coalesced stores).
//   Stage 2a (`mimo_xgpu_o_hi_rs_ag_tp8_kernel<64>`):
//     - Grid = `n_owned` WGs (<= 64 WGs x 512T): each rank reduces ONLY its owned rows (`row % 8 == rank`)
//       from the 8 peers' INT8 partials -> FP32 sum -> BF16 -> broadcasts in ring order to all peers'
//       AG buffer + writes 1 cache-line-isolated AG flag per row.
//   Stage 2b (`mimo_xgpu_o_hi_ag_norm_tp8_kernel`):
//     - Grid = `M` WGs x 512T: polls 1 AG flag/WG (remote rows only), reads reduced BF16 row,
//       adds local resid, computes exact RMSNorm + res_out + norm_out + optional xq_eo/xs_eo,
//       and advances `ctl[5]` via zero-wbl2 LLC last-WG barrier on `ctl[4]`.
// ============================================================================
template <int MB, int NB_N16>
__global__ void __launch_bounds__(256, 2) mimo_xgpu_o_w8a8_gemm_rs_tp8_kernel(Params p) {
  static_assert(TP == 8 && MB == 64 && NB_N16 == 4, "TP8 RS GEMM requires TP=8, MB=64, NB_N16=4");
  constexpr int MW = MB / 2;         // 32
  constexpr int MT_W = MW / 16;      // 2
  constexpr int NW_T = NB_N16 / 2;   // 2
  constexpr int KB_TOT = KO / 128;   // 8
  constexpr int KB_PER_W8 = KB_TOT / 8;

  __shared__ union {
    struct {
      int8_t xq[2][MB][136];
      float xs[2][MB];
    } k;
    struct {
      int8_t q[MB][NB_N16 * 16 + 4];
      uint16_t sc[MB][NB_N16];
    } out_q;
  } sm;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int wm = wave >> 1, wn = wave & 1;
  const int kg = lane >> 4, c = lane & 15;

  const int n_grid = H / (NB_N16 * 16);
  const int nb = blockIdx.x;
  const int mb = blockIdx.y;
  const int n_blk = ((nb & 7) * (n_grid >> 3)) | (nb >> 3);
  const int n16_base = n_blk * NB_N16 + wn * NW_T;
  const int m0 = mb * MB;
  if (m0 >= p.M) return;
  const int m_rem = min(MB, p.M - m0);

  const unsigned epoch = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 20, A_SC1)) + 1u;
  const size_t par_off = HI_IPC_OFF + (size_t)(epoch & 1u) * HI_SLOT_BYTES;

  const uint8_t* xq_base = p.ipc[p.rank] + HI_XQ_OFF;
  const float* xs_base = reinterpret_cast<const float*>(xq_base + HI_XQ_BYTES);
  const auto rxq = rsrc(xq_base);
  const auto rxs = rsrc(xs_base);

  __amdgpu_buffer_rsrc_t rw[NW_T];
  const uint16_t* ws_p[NW_T];
#pragma unroll
  for (int nt = 0; nt < NW_T; nt++) {
    rw[nt] = rsrc(reinterpret_cast<const int8_t*>(p.w_pack) + (size_t)(n16_base + nt) * KB_TOT * 2048);
    ws_p[nt] = p.w_scale + (size_t)(n16_base + nt) * KB_TOT * 16;
  }

  v4f acc[MT_W][NW_T];
#pragma unroll
  for (int m = 0; m < MT_W; m++) {
#pragma unroll
    for (int nt = 0; nt < NW_T; nt++) acc[m][nt] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  const int ld_r = tid >> 3;         // 0..31
  const int ld_c16 = (tid & 7) * 16; // 0, 16, ..., 112
  constexpr int X_ROWS_T = MB / 32;  // 2
  {
    v4i x0[X_ROWS_T];
#pragma unroll
    for (int i = 0; i < X_ROWS_T; i++) {
      const int rl = i * 32 + ld_r;
      x0[i] = (rl < m_rem) ? BLD(rxq, (m0 + rl) * KO + ld_c16, 0) : (v4i){0, 0, 0, 0};
    }
    const float xs0 = (tid < m_rem) ? __int_as_float(BLD1(rxs, (m0 + tid) * KB_TOT * 4, 0)) : 0.f;
#pragma unroll
    for (int i = 0; i < X_ROWS_T; i++) {
      *reinterpret_cast<v4i*>(&sm.k.xq[0][i * 32 + ld_r][ld_c16]) = x0[i];
    }
    if (tid < MB) sm.k.xs[0][tid] = xs0;
  }
  v4i wa[NW_T], wb[NW_T];
#pragma unroll
  for (int nt = 0; nt < NW_T; nt++) {
    wa[nt] = BLD(rw[nt], lane * 16, 2);
    wb[nt] = BLD(rw[nt], 1024 + lane * 16, 2);
  }
  bar();

#pragma clang loop unroll(disable)
  for (int kb = 0; kb < KB_TOT; kb++) {
    const int buf = kb & 1;
    const int nxt_buf = buf ^ 1;
    const int w8_idx = kb / KB_PER_W8;
    const int sub_s = kb - w8_idx * KB_PER_W8;
    const int ws_off = (w8_idx * 16 + c) * KB_PER_W8 + sub_s;
    float ws[NW_T];
#pragma unroll
    for (int nt = 0; nt < NW_T; nt++) ws[nt] = bf2f((uint32_t)ws_p[nt][ws_off]);

    v4i nx[X_ROWS_T];
    float nxs = 0.f;
    v4i nwa[NW_T], nwb[NW_T];
    if (kb + 1 < KB_TOT) {
#pragma unroll
      for (int i = 0; i < X_ROWS_T; i++) {
        const int rl = i * 32 + ld_r;
        nx[i] = (rl < m_rem) ? BLD(rxq, (m0 + rl) * KO + (kb + 1) * 128 + ld_c16, 0) : (v4i){0, 0, 0, 0};
      }
      if (tid < m_rem) {
        nxs = __int_as_float(BLD1(rxs, ((m0 + tid) * KB_TOT + (kb + 1)) * 4, 0));
      }
      const int noff = (kb + 1) * 2048 + lane * 16;
#pragma unroll
      for (int nt = 0; nt < NW_T; nt++) {
        nwa[nt] = BLD(rw[nt], noff, 2);
        nwb[nt] = BLD(rw[nt], noff + 1024, 2);
      }
    }

#pragma unroll
    for (int m = 0; m < MT_W; m++) {
      const int rl = wm * MW + m * 16 + c;
      const long l0 = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][kg * 8]);
      const long l1 = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][32 + kg * 8]);
      const long l2 = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][64 + kg * 8]);
      const long l3 = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][96 + kg * 8]);
      float xsc[4];
#pragma unroll
      for (int r = 0; r < 4; r++) xsc[r] = sm.k.xs[buf][wm * MW + m * 16 + kg * 4 + r];

#pragma unroll
      for (int nt = 0; nt < NW_T; nt++) {
        v4i iacc = {0, 0, 0, 0};
        iacc = __builtin_amdgcn_mfma_i32_16x16x32_i8(l0, lo64(wa[nt]), iacc, 0, 0, 0);
        iacc = __builtin_amdgcn_mfma_i32_16x16x32_i8(l1, hi64(wa[nt]), iacc, 0, 0, 0);
        iacc = __builtin_amdgcn_mfma_i32_16x16x32_i8(l2, lo64(wb[nt]), iacc, 0, 0, 0);
        iacc = __builtin_amdgcn_mfma_i32_16x16x32_i8(l3, hi64(wb[nt]), iacc, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[m][nt][r] += (float)iacc[r] * (xsc[r] * ws[nt]);
      }
    }
    if (kb + 1 < KB_TOT) {
#pragma unroll
      for (int i = 0; i < X_ROWS_T; i++) {
        *reinterpret_cast<v4i*>(&sm.k.xq[nxt_buf][i * 32 + ld_r][ld_c16]) = nx[i];
      }
      if (tid < MB) sm.k.xs[nxt_buf][tid] = nxs;
#pragma unroll
      for (int nt = 0; nt < NW_T; nt++) { wa[nt] = nwa[nt]; wb[nt] = nwb[nt]; }
      bar();
    }
  }

  // Quantize [MB=64, 64 cols] into LDS sm.out_q
  bar();
#pragma unroll
  for (int m = 0; m < MT_W; m++) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int rl = wm * MW + m * 16 + kg * 4 + r;
      if (rl < m_rem) {
#pragma unroll
        for (int nt = 0; nt < NW_T; nt++) {
          const float val = acc[m][nt][r];
          const float am = fmaxf(dpp_max16_f(fabsf(val)), 1.e-10f);
          const uint16_t sc_bf = (uint16_t)f2bf(am * (1.f / 127.f));
          const float inv = 127.f * __builtin_amdgcn_rcpf(bf2f(sc_bf) * 127.f);
          const int qv = __float2int_rn(fminf(127.f, fmaxf(-127.f, val * inv))) & 0xff;
          const int b1 = __shfl_xor(qv, 1);
          const int b2 = __shfl_xor(qv, 2);
          const int b3 = __shfl_xor(b1, 2);
          const int lt = wn * NW_T + nt;
          if ((c & 3) == 0) {
            const int pk4 = qv | (b1 << 8) | (b2 << 16) | (b3 << 24);
            *reinterpret_cast<int*>(&sm.out_q.q[rl][lt * 16 + c]) = pk4;
          }
          if (c == 0) sm.out_q.sc[rl][lt] = sc_bf;
        }
      }
    }
  }
  bar();

  // Reduce-Scatter push: each wave handles 2 owners in ring order (wave-uniform `rsrc`!).
  // For each owner (8 rows in MB=64):
  //   lanes 0..31:  8 rows x 4 b128 = 8 full 64B cache lines!
  //   lanes 32..39: 8 rows x 1 b64  = 8 packed blk16 scale rows!
  const int k_q = lane >> 2;
  const int c16 = (lane & 3) * 16;
  const int k_s = lane - 32;
#pragma unroll
  for (int pass = 0; pass < 2; pass++) {
    const int d = 1 + wave + pass * 4;           // 1..4 on pass 0, 5..8 on pass 1 (d=8 -> local self!)
    const int owner = (p.rank + d) & 7;
    const auto rp = rsrc(p.ipc[owner] + par_off);
    const bool is_local = (owner == p.rank);
    if (lane < 32) {
      const int rl = k_q * 8 + owner;
      if (rl < m_rem) {
        const v4i q_val = *reinterpret_cast<const v4i*>(&sm.out_q.q[rl][c16]);
        const int row_idx = (m0 + rl) >> 3;
        const int q_off = p.rank * HI_PEER_STRIDE + row_idx * H + n_blk * 64 + c16;
        if (is_local) __builtin_amdgcn_raw_buffer_store_b128(q_val, rp, q_off, 0, A_SC1);
        else __builtin_amdgcn_raw_buffer_store_b128(q_val, rp, q_off, 0, A_SYS);
      }
    } else if (lane < 40) {
      const int rl = k_s * 8 + owner;
      if (rl < m_rem) {
        const v2i sc_val = *reinterpret_cast<const v2i*>(&sm.out_q.sc[rl][0]);
        const int row_idx = (m0 + rl) >> 3;
        const int s_off = p.rank * HI_PEER_STRIDE + HI_RS_QSC_OFF + (row_idx * NTILE + n_blk * 4) * 2;
        if (is_local) __builtin_amdgcn_raw_buffer_store_b64(sc_val, rp, s_off, 0, A_SC1);
        else __builtin_amdgcn_raw_buffer_store_b64(sc_val, rp, s_off, 0, A_SYS);
      }
    }
  }

  // Ensure all RS payload & scale stores are visible before releasing per-tile RS flags to remote owners!
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if (lane < NB_N16) {
    const int n16_f = n_blk * NB_N16 + lane;
    const int foff = p.rank * HI_PEER_STRIDE + HI_FLAG_OFF + (mb * NTILE + n16_f) * 4;
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      const int d = 1 + wave + pass * 4;
      if (d < 8) {
        const int owner = (p.rank + d) & 7;
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[owner] + par_off), foff, 0, A_SYS);
      }
    }
  }
}

// Stage 2a: Owner INT8 Reduce + Ring BF16 All-Gather (grid = n_owned <= 64 WGs x 512T)
template <int MB>
__global__ void __launch_bounds__(512, 2) mimo_xgpu_o_hi_rs_ag_tp8_kernel(Params p) {
  static_assert(TP == 8 && MB == 64, "TP8 RS-AG requires TP=8, MB=64");
  const int row_idx = blockIdx.x;
  const int row = row_idx * 8 + p.rank;
  if (row >= p.M) return;

  const int tid = threadIdx.x;
  const int mb = row >> 6;
  const int my_tl = tid >> 1;  // 0..255 (2 threads/tile = 16 cols)
  const int gcol = tid * 8;

  const unsigned ep = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 20, A_SC1)) + 1u;
  const size_t par_off = HI_IPC_OFF + (size_t)(ep & 1u) * HI_SLOT_BYTES;
  const auto r_loc = rsrc(p.ipc[p.rank] + par_off);

  // Local rank partial first (zero poll, already done on same stream -> overlapped with remote RS arrival!)
  float s0[4], s1[4];
  {
    const int q_off0 = p.rank * HI_PEER_STRIDE + row_idx * H + gcol;
    const int s_off0 = p.rank * HI_PEER_STRIDE + HI_RS_QSC_OFF + (row_idx * NTILE + my_tl) * 2;
    const v2i qpk0 = BLD2(r_loc, q_off0, A_SC1);
    const uint16_t sc0_u16 = (uint16_t)__builtin_amdgcn_raw_buffer_load_b16(r_loc, s_off0, 0, A_SC1);
    const float sc0 = bf2f((uint32_t)sc0_u16);
    s0[0] = i8_b0(qpk0.x) * sc0;
    s1[0] = i8_b1(qpk0.x) * sc0;
    s0[1] = i8_b2(qpk0.x) * sc0;
    s1[1] = i8_b3(qpk0.x) * sc0;
    s0[2] = i8_b0(qpk0.y) * sc0;
    s1[2] = i8_b1(qpk0.y) * sc0;
    s0[3] = i8_b2(qpk0.y) * sc0;
    s1[3] = i8_b3(qpk0.y) * sc0;
  }

  // Even-lane A_SYS RS flag poll for the 7 remote peers
  const int flg_base = HI_FLAG_OFF + (mb * NTILE + my_tl) * 4;
  if ((tid & 1) == 0) {
#pragma unroll
    for (int d = 1; d < 8; d++) {
      const int src = (p.rank + d) & 7;
      const int foff = src * HI_PEER_STRIDE + flg_base;
      unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 4096) __builtin_amdgcn_s_sleep(16);
        else if (spin >= 128) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_loc, foff, A_SYS);
      }
    }
  }
  __builtin_amdgcn_wave_barrier();

  // Pipelined load of 7 remote peers' INT8 partials + scales
  v2i qpk_r[7];
  uint16_t sc_r[7];
#pragma unroll
  for (int d = 1; d < 8; d++) {
    const int src = (p.rank + d) & 7;
    const int q_off = src * HI_PEER_STRIDE + row_idx * H + gcol;
    const int s_off = src * HI_PEER_STRIDE + HI_RS_QSC_OFF + (row_idx * NTILE + my_tl) * 2;
    qpk_r[d - 1] = BLD2(r_loc, q_off, A_SYS);
    sc_r[d - 1] = (uint16_t)__builtin_amdgcn_raw_buffer_load_b16(r_loc, s_off, 0, A_SYS);
  }
#pragma unroll
  for (int d = 1; d < 8; d++) {
    const v2i qpk = qpk_r[d - 1];
    const float sc = bf2f((uint32_t)sc_r[d - 1]);
    s0[0] += i8_b0(qpk.x) * sc;
    s1[0] += i8_b1(qpk.x) * sc;
    s0[1] += i8_b2(qpk.x) * sc;
    s1[1] += i8_b3(qpk.x) * sc;
    s0[2] += i8_b0(qpk.y) * sc;
    s1[2] += i8_b1(qpk.y) * sc;
    s0[3] += i8_b2(qpk.y) * sc;
    s1[3] += i8_b3(qpk.y) * sc;
  }

  v4i bf_pk;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    bf_pk[i] = (int)(f2bf(s0[i]) | (f2bf(s1[i]) << 16));
  }

  // Broadcast reduced BF16 row in ring order (d=1..7 A_SYS, then local self A_SC1)
  const int ag_off = p.rank * HI_PEER_STRIDE + HI_AG_BF16_OFF + (row_idx * H + gcol) * 2;
#pragma unroll
  for (int d = 1; d < 8; d++) {
    const int peer = (p.rank + d) & 7;
    __builtin_amdgcn_raw_buffer_store_b128(bf_pk, rsrc(p.ipc[peer] + par_off), ag_off, 0, A_SYS);
  }
  __builtin_amdgcn_raw_buffer_store_b128(bf_pk, r_loc, ag_off, 0, A_SC1);

  // Release 1 cache-line-isolated AG ready flag per remote peer for this row
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    const int ag_foff = p.rank * HI_PEER_STRIDE + HI_AG_FLAG_OFF + row_idx * 64;
#pragma unroll
    for (int d = 1; d < 8; d++) {
      const int peer = (p.rank + d) & 7;
      __builtin_amdgcn_raw_buffer_store_b32((int)ep, rsrc(p.ipc[peer] + par_off), ag_foff, 0, A_SYS);
    }
  }
}

// Stage 2b: Local Resid + RMSNorm + optional FP8 xq_eo/xs_eo + LLC epoch advance (grid = M WGs x 512T)
template <int TP_T = TP>
__global__ void __launch_bounds__(512, 2) mimo_xgpu_o_hi_ag_norm_tp8_kernel(Params p) {
  static_assert(TP_T == 8, "TP8 AG-Norm requires TP=8");
  const int row = blockIdx.x;
  if (row >= p.M) return;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int gcol = tid * 8;
  const int owner = row & 7;
  const int row_idx = row >> 3;

  __shared__ float sm_ss[8];
  const unsigned ep = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 20, A_SC1)) + 1u;
  const size_t par_off = HI_IPC_OFF + (size_t)(ep & 1u) * HI_SLOT_BYTES;
  const auto r_loc = rsrc(p.ipc[p.rank] + par_off);

  // Preload resid and gamma while polling the single per-row AG flag
  const v4i res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
  const v4i gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);

  if (owner != p.rank) {
    if (tid == 0) {
      const int ag_foff = owner * HI_PEER_STRIDE + HI_AG_FLAG_OFF + row_idx * 64;
      unsigned f = (unsigned)BLD1(r_loc, ag_foff, A_SYS);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 4096) __builtin_amdgcn_s_sleep(16);
        else if (spin >= 128) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_loc, ag_foff, A_SYS);
      }
    }
    bar();
  }

  const int ag_off = owner * HI_PEER_STRIDE + HI_AG_BF16_OFF + (row_idx * H + gcol) * 2;
  const v4i ag_pk = (owner == p.rank) ? BLD(r_loc, ag_off, A_SC1) : BLD(r_loc, ag_off, A_SYS);

  v4i out_res;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float s0 = bf2f((uint32_t)res_pk[i] & 0xffffu) + bf2f((uint32_t)ag_pk[i] & 0xffffu);
    const float s1 = bf2f((uint32_t)res_pk[i] >> 16) + bf2f((uint32_t)ag_pk[i] >> 16);
    const uint32_t b0 = f2bf(s0), b1 = f2bf(s1);
    out_res[i] = (int)(b0 | (b1 << 16));
    const float f0 = bf2f(b0), f1 = bf2f(b1);
    ss += f0 * f0 + f1 * f1;
  }
  ss = wave_sum64(ss);
  if (lane == 0) sm_ss[wave] = ss;
  *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;
  bar();

  const float tot = (sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3])
                  + (sm_ss[4] + sm_ss[5] + sm_ss[6] + sm_ss[7]);
  const float ir = rsqrtf(tot / (float)H + p.eps);
  v4i out_n;
  float nf[8];
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t nb0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
    const uint32_t nb1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
    out_n[i] = (int)(nb0 | (nb1 << 16));
    nf[2 * i] = bf2f(nb0);
    nf[2 * i + 1] = bf2f(nb1);
    am = fmaxf(am, fmaxf(fabsf(nf[2 * i]), fabsf(nf[2 * i + 1])));
  }
  *reinterpret_cast<v4i*>(p.norm_out + (size_t)row * H + gcol) = out_n;
  if (p.xq_eo) {
    const int c_blk = tid >> 4;
    const int col8 = tid & 15;
    am = dpp_max16_f(am);
    const float sc = fmaxf(am, 1e-10f) / 240.f;
    const float inv = 1.f / sc;
    if (col8 == 0) p.xs_eo[(size_t)row * NCH + c_blk] = sc;
    const int kb = col8 >> 2;
    const int kg_i = col8 & 3;
    uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
    uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
    uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
    uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
    uint32_t* dst = p.xq_eo + ((size_t)row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2;
    *reinterpret_cast<v2i*>(dst) = (v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))};
  }

  // Zero-wbl2 LLC last-WG barrier on ctl[4]: advance ctl[5] only after ALL M WGs finish!
  if (tid == 0) {
    if (rtr_inc_ret_llc(p.ctl + 4) + 1u == (unsigned)p.M) {
      rtr_store_llc(p.ctl + 4, 0u);
      rtr_store_llc(p.ctl + 5, ep);
    }
  }
}

// Upgraded DFlash Draft BF16 helper kernels (GPU 6 swarm winners: 8w rotating prefetch, 0 spills, 8w/SIMD)
__device__ __forceinline__ void fadd_global_sc1(float* addr, float val) {
  asm volatile("global_atomic_add_f32 %0, %1, off sc1" :: "v"(addr), "v"(val) : "memory");
}
__device__ __forceinline__ void bst4_sys(int v, __amdgpu_buffer_rsrc_t r, int off) {
  __builtin_amdgcn_raw_buffer_store_b32(v, r, off, 0, 17);
}

__global__ void __launch_bounds__(512, 2) mimo_draft_gu_silu_bf16_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w13_pack,
    uint16_t* __restrict__ out, int M) {
  const int n16 = blockIdx.x;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int is_up = wave >> 2, ks = wave & 3;
  const int w_n16 = is_up * (I_LOC / 16) + n16;
  const int row_c = (c < M) ? c : 0;
  const int k_start = ks * 16;

  const auto rx = rsrc(x);
  const auto rw = rsrc(w13_pack + ((size_t)w_n16 * 64 + k_start) * 2 * 64 * 8);
  const int x_base = (row_c * 4096 + k_start * 64 + kg * 8) * 2;
  const int w_lane = lane * 16;

  v4f acc = {0.f, 0.f, 0.f, 0.f};
  v4i w0a = BLD(rw, w_lane, 2), w1a = BLD(rw, 1024 + w_lane, 2);
  v4i w0b = BLD(rw, 2048 + w_lane, 2), w1b = BLD(rw, 3072 + w_lane, 2);

#pragma clang loop unroll(disable)
  for (int s = 0; s < 16; s += 2) {
    const v4i a0 = BLD(rx, x_base + s * 128, 0);
    const v4i a1 = BLD(rx, x_base + s * 128 + 64, 0);
    __builtin_amdgcn_sched_barrier(0);
    v4i nw0a, nw1a;
    if (s + 2 < 16) {
      nw0a = BLD(rw, (s + 2) * 2048 + w_lane, 2);
      nw1a = BLD(rw, (s + 2) * 2048 + 1024 + w_lane, 2);
    }
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), s01(w0a), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), s23(w0a), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), s01(w1a), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), s23(w1a), acc, 0, 0, 0);
    w0a = nw0a; w1a = nw1a;

    const v4i b0 = BLD(rx, x_base + (s + 1) * 128, 0);
    const v4i b1 = BLD(rx, x_base + (s + 1) * 128 + 64, 0);
    __builtin_amdgcn_sched_barrier(0);
    v4i nw0b, nw1b;
    if (s + 3 < 16) {
      nw0b = BLD(rw, (s + 3) * 2048 + w_lane, 2);
      nw1b = BLD(rw, (s + 3) * 2048 + 1024 + w_lane, 2);
    }
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b0), s01(w0b), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b0), s23(w0b), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(b1), s01(w1b), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(b1), s23(w1b), acc, 0, 0, 0);
    w0b = nw0b; w1b = nw1b;
  }

  __shared__ float sm[8][16][16];
#pragma unroll
  for (int r = 0; r < 4; r++) sm[wave][kg * 4 + r][c] = acc[r];
  bar();
  if (tid < M * 16) {
    const int m = tid >> 4, col = tid & 15;
    const float gv = sm[0][m][col] + sm[1][m][col] + sm[2][m][col] + sm[3][m][col];
    const float uv = sm[4][m][col] + sm[5][m][col] + sm[6][m][col] + sm[7][m][col];
    const float y = (gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv;
    out[(size_t)m * I_LOC + n16 * 16 + col] = (uint16_t)f2bf(y);
  }
}

__global__ void __launch_bounds__(512, 2) mimo_draft_linear_k4096_bf16_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w_pack,
    uint16_t* __restrict__ out, int M, int N) {
  const int n16 = blockIdx.x;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int row_c = (c < M) ? c : 0;
  const int k_start = wave * 8;

  const auto rx = rsrc(x);
  const auto rw = rsrc(w_pack + ((size_t)n16 * 64 + k_start) * 2 * 64 * 8);
  const int x_base = (row_c * 4096 + k_start * 64 + kg * 8) * 2;
  const int w_lane = lane * 16;

  v4f acc = {0.f, 0.f, 0.f, 0.f};
  v4i w0 = BLD(rw, w_lane, 2), w1 = BLD(rw, 1024 + w_lane, 2);
  v4i a0 = BLD(rx, x_base, 0), a1 = BLD(rx, x_base + 64, 0);
#pragma clang loop unroll(disable)
  for (int s = 0; s < 8; s++) {
    v4i nw0, nw1, na0, na1;
    if (s + 1 < 8) {
      nw0 = BLD(rw, (s + 1) * 2048 + w_lane, 2);
      nw1 = BLD(rw, (s + 1) * 2048 + 1024 + w_lane, 2);
      na0 = BLD(rx, x_base + (s + 1) * 128, 0);
      na1 = BLD(rx, x_base + (s + 1) * 128 + 64, 0);
    }
    __builtin_amdgcn_sched_barrier(0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), s01(w0), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), s23(w0), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), s01(w1), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), s23(w1), acc, 0, 0, 0);
    w0 = nw0; w1 = nw1; a0 = na0; a1 = na1;
  }

  __shared__ float sm[8][16][16];
#pragma unroll
  for (int r = 0; r < 4; r++) sm[wave][kg * 4 + r][c] = acc[r];
  bar();
  if (tid < M * 16) {
    const int m = tid >> 4, col = tid & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) v += sm[w][m][col];
    out[(size_t)m * N + n16 * 16 + col] = (uint16_t)f2bf(v);
  }
}

// 1-barrier FUSED QKV + QK-RMSNorm + Neox RoPE + Contiguous Q + KV Scatter (head_dim=128)
__global__ void __launch_bounds__(512, 2) mimo_draft_qkv_qk_norm_rope_kv_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_pack,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight,
    const void* __restrict__ cos_sin_cache,
    const void* __restrict__ positions,
    const void* __restrict__ kv_loc,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    float* __restrict__ head_buf,
    unsigned* __restrict__ cnt,
    int M, int NHQ, int NHK, int rotary_dim, float eps,
    int64_t q_out_stride_tok, int64_t q_out_stride_head,
    int64_t k_stride_tok, int64_t k_stride_head,
    int64_t v_stride_tok, int64_t v_stride_head,
    int bf16_table, int pos_i64, int loc_i64) {
  constexpr int SK_HEAD = 8;
  constexpr int K_PER_WG = 64 / SK_HEAD;
  const int bid = blockIdx.x;
  const int h = bid / SK_HEAD;
  const int sk = bid % SK_HEAD;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int n16 = h * 8 + wave;
  const int row_c = (c < M) ? c : 0;
  const int k_start = sk * K_PER_WG;

  const auto rx = rsrc(x);
  const auto rw = rsrc(w_pack + ((size_t)n16 * 64 + k_start) * 2 * 64 * 8);
  const int x_base = (row_c * 4096 + k_start * 64 + kg * 8) * 2;
  const int w_lane = lane * 16;

  v4f acc = {0.f, 0.f, 0.f, 0.f};
  v4i w0 = BLD(rw, w_lane, 2), w1 = BLD(rw, 1024 + w_lane, 2);
  v4i a0 = BLD(rx, x_base, 0), a1 = BLD(rx, x_base + 64, 0);
#pragma unroll
  for (int s = 0; s < K_PER_WG; s++) {
    v4i nw0, nw1, na0, na1;
    if (s + 1 < K_PER_WG) {
      nw0 = BLD(rw, (s + 1) * 2048 + w_lane, 2);
      nw1 = BLD(rw, (s + 1) * 2048 + 1024 + w_lane, 2);
      na0 = BLD(rx, x_base + (s + 1) * 128, 0);
      na1 = BLD(rx, x_base + (s + 1) * 128 + 64, 0);
    }
    __builtin_amdgcn_sched_barrier(0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a0), s01(w0), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a0), s23(w0), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(a1), s01(w1), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(a1), s23(w1), acc, 0, 0, 0);
    w0 = nw0; w1 = nw1; a0 = na0; a1 = na1;
  }

  float* hb = head_buf + (size_t)h * 16 * 128;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int m = kg * 4 + r;
    if (m < M) fadd_global_sc1(hb + m * 128 + wave * 16 + c, acc[r]);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __shared__ bool is_last;
  bar();
  if (tid == 0) {
    unsigned prev = __hip_atomic_fetch_add(cnt + h * 32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    is_last = (prev == (unsigned)(SK_HEAD - 1));
    if (is_last) __hip_atomic_store(cnt + h * 32, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  bar();
  if (!is_last) return;

  const auto r_hb = rsrc(hb);
  const int qk_heads = NHQ + NHK;
  auto get_loc = [&](int m) -> int64_t {
    return loc_i64 ? reinterpret_cast<const int64_t*>(kv_loc)[m] : (int64_t)reinterpret_cast<const int32_t*>(kv_loc)[m];
  };
  auto get_pos = [&](int m) -> int64_t {
    return pos_i64 ? reinterpret_cast<const int64_t*>(positions)[m] : (int64_t)reinterpret_cast<const int32_t*>(positions)[m];
  };
  if (h >= qk_heads) {
    const int hv = h - qk_heads;
    for (int m = wave; m < M; m += 8) {
      const int off0 = (m * 128 + lane) * 4, off1 = (m * 128 + lane + 64) * 4;
      const float v0 = __int_as_float(BLD1(r_hb, off0, 17));
      const float v1 = __int_as_float(BLD1(r_hb, off1, 17));
      bst4_sys(0, r_hb, off0);
      bst4_sys(0, r_hb, off1);
      uint16_t* dst = v_cache + get_loc(m) * v_stride_tok + (int64_t)hv * v_stride_head;
      dst[lane] = (uint16_t)f2bf(v0);
      dst[lane + 64] = (uint16_t)f2bf(v1);
    }
    return;
  }

  const bool is_q = h < NHQ;
  const uint16_t* w_norm = is_q ? q_weight : k_weight;
  const float wn0 = bf2f(w_norm[lane]), wn1 = bf2f(w_norm[lane + 64]);
  const int half = rotary_dim >> 1;

  for (int m = wave; m < M; m += 8) {
    const int off0 = (m * 128 + lane) * 4, off1 = (m * 128 + lane + 64) * 4;
    const float x0 = bf2f(f2bf(__int_as_float(BLD1(r_hb, off0, 17))));
    const float x1 = bf2f(f2bf(__int_as_float(BLD1(r_hb, off1, 17))));
    bst4_sys(0, r_hb, off0);
    bst4_sys(0, r_hb, off1);

    float ss = x0 * x0 + x1 * x1;
    ss += __shfl_xor(ss, 1); ss += __shfl_xor(ss, 2); ss += __shfl_xor(ss, 4);
    ss += __shfl_xor(ss, 8); ss += __shfl_xor(ss, 16); ss += __shfl_xor(ss, 32);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    const float nx0 = bf2f(f2bf(x0 * inv * wn0));
    const float nx1 = bf2f(f2bf(x1 * inv * wn1));

    const int64_t pos = get_pos(m);
    uint16_t* dst = is_q
        ? (q_out + (int64_t)m * q_out_stride_tok + (int64_t)h * q_out_stride_head)
        : (k_cache + get_loc(m) * k_stride_tok + (int64_t)(h - NHQ) * k_stride_head);

    if (rotary_dim == 128) {
      if (bf16_table) {
        const uint16_t* tbl = reinterpret_cast<const uint16_t*>(cos_sin_cache) + pos * 128;
        const float cs = bf2f(tbl[lane]), sn = bf2f(tbl[lane + 64]);
        dst[lane]      = (uint16_t)f2bf(bf2f(f2bf(nx0 * cs)) - bf2f(f2bf(nx1 * sn)));
        dst[lane + 64] = (uint16_t)f2bf(bf2f(f2bf(nx1 * cs)) + bf2f(f2bf(nx0 * sn)));
      } else {
        const float* tbl = reinterpret_cast<const float*>(cos_sin_cache) + pos * 128;
        const float cs = tbl[lane], sn = tbl[lane + 64];
        dst[lane]      = (uint16_t)f2bf(nx0 * cs - nx1 * sn);
        dst[lane + 64] = (uint16_t)f2bf(nx1 * cs + nx0 * sn);
      }
    } else {
      const float partner = __shfl_xor(nx0, half);
      const int idx_h = lane & (half - 1);
      float cs = 1.f, sn = 0.f;
      if (lane < rotary_dim) {
        if (bf16_table) {
          const uint16_t* tbl = reinterpret_cast<const uint16_t*>(cos_sin_cache) + pos * rotary_dim;
          cs = bf2f(tbl[idx_h]); sn = bf2f(tbl[idx_h + half]);
        } else {
          const float* tbl = reinterpret_cast<const float*>(cos_sin_cache) + pos * rotary_dim;
          cs = tbl[idx_h]; sn = tbl[idx_h + half];
        }
      }
      dst[lane] = (lane < half) ? (uint16_t)f2bf(nx0 * cs - partner * sn)
                : (lane < rotary_dim) ? (uint16_t)f2bf(nx0 * cs + partner * sn)
                : (uint16_t)f2bf(nx0);
      dst[lane + 64] = (uint16_t)f2bf(nx1);
    }
  }
}

// Multi-WG vectorized uint4 kv_indices copy kernel (drop-in for create_flashinfer_kv_indices_triton, ENTRY_PAGE_SIZE=1).
__device__ __forceinline__ void copy_kv_range_vec4(
    const int32_t* __restrict__ src,
    void* __restrict__ dst_kv,
    int count,
    int kv_idx_i32,
    int sub_wg,
    int num_wgs,
    int tid) {
  if (count <= 0) return;
  const bool src_aligned = (((uintptr_t)src) & 15u) == 0;
  const bool kv_aligned = (((uintptr_t)dst_kv) & 15u) == 0;
  if (src_aligned && kv_aligned) {
    const int n_vec = count >> 2;
    const int stride = num_wgs * 256;
    const int start = sub_wg * 256 + tid;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    if (kv_idx_i32) {
      uint4* kv_v = reinterpret_cast<uint4*>(dst_kv);
      for (int i = start; i < n_vec; i += stride) kv_v[i] = src_v[i];
    } else {
      longlong2* kv64_v = reinterpret_cast<longlong2*>(dst_kv);
      for (int i = start; i < n_vec; i += stride) {
        uint4 v = src_v[i];
        kv64_v[2 * i]     = {(int64_t)(int32_t)v.x, (int64_t)(int32_t)v.y};
        kv64_v[2 * i + 1] = {(int64_t)(int32_t)v.z, (int64_t)(int32_t)v.w};
      }
    }
    if (sub_wg == 0) {
      const int tail_start = n_vec << 2;
      for (int col = tail_start + tid; col < count; col += 256) {
        int32_t slot = src[col];
        if (kv_idx_i32) reinterpret_cast<int32_t*>(dst_kv)[col] = slot;
        else reinterpret_cast<int64_t*>(dst_kv)[col] = (int64_t)slot;
      }
    }
  } else {
    const int stride = num_wgs * 256;
    const int start = sub_wg * 256 + tid;
    for (int col = start; col < count; col += stride) {
      int32_t slot = src[col];
      if (kv_idx_i32) reinterpret_cast<int32_t*>(dst_kv)[col] = slot;
      else reinterpret_cast<int64_t*>(dst_kv)[col] = (int64_t)slot;
    }
  }
}

__global__ void __launch_bounds__(256, 4) fast_kv_indices_copy_kernel(
    const int32_t* __restrict__ req_to_token,
    const void* __restrict__ req_pool_indices,
    const void* __restrict__ page_kernel_lens,
    const void* __restrict__ kv_indptr,
    const void* __restrict__ kv_start_idx,
    void* __restrict__ kv_indices,
    const void* __restrict__ token_mapping,
    int64_t req_to_token_stride,
    int bs,
    int wgs_per_req,
    int flags) {
  const int bid = blockIdx.x;
  const int b = bid / wgs_per_req;
  const int sub = bid % wgs_per_req;
  if (b >= bs) return;
  const int tid = threadIdx.x;
  const int req_i64    = (flags >> 0) & 1;
  const int kv_idx_i32 = (flags >> 1) & 1;
  const int len_i64    = (flags >> 2) & 1;
  const int ind_i64    = (flags >> 3) & 1;
  const int start_i64  = (flags >> 4) & 1;
  const int map_i64    = (flags >> 5) & 1;
  const int64_t req_idx = req_i64
      ? reinterpret_cast<const int64_t*>(req_pool_indices)[b]
      : (int64_t)reinterpret_cast<const int32_t*>(req_pool_indices)[b];
  const int64_t kv_off = ind_i64
      ? reinterpret_cast<const int64_t*>(kv_indptr)[b]
      : (int64_t)reinterpret_cast<const int32_t*>(kv_indptr)[b];
  const int64_t kv_start = !kv_start_idx ? 0
      : (start_i64 ? reinterpret_cast<const int64_t*>(kv_start_idx)[b]
                   : (int64_t)reinterpret_cast<const int32_t*>(kv_start_idx)[b]);
  const int32_t kv_len = len_i64
      ? (int32_t)reinterpret_cast<const int64_t*>(page_kernel_lens)[b]
      : reinterpret_cast<const int32_t*>(page_kernel_lens)[b];
  if (kv_len <= 0) return;
  const int32_t* src = req_to_token + req_idx * req_to_token_stride + kv_start;
  void* dst = kv_idx_i32
      ? (void*)(reinterpret_cast<int32_t*>(kv_indices) + kv_off)
      : (void*)(reinterpret_cast<int64_t*>(kv_indices) + kv_off);
  if (!token_mapping) {
    copy_kv_range_vec4(src, dst, kv_len, kv_idx_i32, sub, wgs_per_req, tid);
  } else {
    const int stride = wgs_per_req * 256;
    const int start = sub * 256 + tid;
    for (int col = start; col < kv_len; col += stride) {
      int32_t v = src[col];
      int64_t mapped = -1;
      if (v >= 0) {
        mapped = map_i64
            ? reinterpret_cast<const int64_t*>(token_mapping)[v]
            : (int64_t)reinterpret_cast<const int32_t*>(token_mapping)[v];
      }
      if (kv_idx_i32) reinterpret_cast<int32_t*>(dst)[col] = (int32_t)mapped;
      else reinterpret_cast<int64_t*>(dst)[col] = mapped;
    }
  }
}

struct DflashPreDraftParams {
  // Inputs
  const void* bonus_tokens;      // [bs] int32 or int64
  const void* prefix_lens;       // [bs] int32 or int64
  const void* req_pool_indices;  // [bs] int32 or int64
  const int32_t* req_to_token;   // [max_bs, req_to_token_stride] int32
  const uint16_t* embed_weight;  // [vocab, hidden_size] bf16
  const void* token_mapping;     // optional full->swa mapping (int32 or int64)
  // Worker outputs (contiguous [bs, W])
  int64_t* block_ids_out;        // [bs * W] int64
  int64_t* positions_out;        // [bs * W] int64
  int64_t* cache_loc_out;        // [bs * W] int64
  // Draft CUDA graph static input buffers
  int64_t* g_input_ids;          // [bs * W] int64
  int64_t* g_positions;          // [bs * W] int64
  void* g_out_cache_loc;         // [bs * W] int32 or int64
  int64_t* g_req_pool_indices;   // [bs] int64
  int64_t* g_seq_lens;           // [bs] int64
  uint16_t* g_input_embeds;      // [bs * W, hidden_size] bf16
  // Draft TritonAttnBackend static metadata buffers
  void* qo_indptr;               // [bs + 1] int32 or int64
  void* kv_indptr;               // optional [bs + 1] int32 or int64
  void* kv_indices;              // optional full kv_indices (int32 or int64)
  void* win_kv_indptr;           // optional [bs + 1] int32 or int64
  void* win_kv_indices;          // optional swa kv_indices (int32 or int64)
  int32_t* win_kv_offsets;       // optional [bs] int32
  int64_t* swa_out_cache_loc;    // optional [swa_out_cap] int64
  // Scalars
  int64_t req_to_token_stride;
  int64_t req_to_token_width;
  int64_t mask_token_id;
  int bs;
  int block_size;
  int hidden_size;
  int swa_size;                  // <= 0 if disabled
  int swa_out_cap;
  int full_wgs_per_req;
  int win_wgs_per_req;
  int flags;
};

// flags bit layout for DflashPreDraftParams / DflashPostDraftParams:
//   bit 0: bonus_i64 (Pre) / draft_next_i64 (Post)
//   bit 1: len_i64
//   bit 2: req_i64
//   bit 3: g_loc_i64
//   bit 4: qo_i64
//   bit 5: kv_ind_i64
//   bit 6: kv_idx_i32
//   bit 7: win_ind_i64
//   bit 8: win_idx_i32
//   bit 9: map_i64
//   bit 11 (Pre): use the trained DFlash 1024-token prefix window

__device__ __forceinline__ int64_t load_i32_or_i64(const void* ptr, int idx, int is_i64) {
  return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[idx]
                : (int64_t)reinterpret_cast<const int32_t*>(ptr)[idx];
}

__device__ __forceinline__ void store_i32_or_i64(void* ptr, int idx, int64_t val, int is_i64) {
  if (is_i64) reinterpret_cast<int64_t*>(ptr)[idx] = val;
  else reinterpret_cast<int32_t*>(ptr)[idx] = (int32_t)val;
}

__global__ void __launch_bounds__(256, 4) dflash_pre_draft_setup_kernel(DflashPreDraftParams p) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int bonus_i64   = (p.flags >> 0) & 1;
  const int len_i64     = (p.flags >> 1) & 1;
  const int req_i64     = (p.flags >> 2) & 1;
  const int g_loc_i64   = (p.flags >> 3) & 1;
  const int qo_i64      = (p.flags >> 4) & 1;
  const int kv_ind_i64  = (p.flags >> 5) & 1;
  const int kv_idx_i32  = (p.flags >> 6) & 1;
  const int win_ind_i64 = (p.flags >> 7) & 1;
  const int win_idx_i32 = (p.flags >> 8) & 1;
  const int map_i64     = (p.flags >> 9) & 1;
  constexpr int kDflashSwa1024 = 1 << 11;
  auto prefix_count = [&](int64_t len) -> int64_t {
    return (p.flags & kDflashSwa1024) && len > 1024 ? 1024 : len;
  };

  const int n_tok = p.bs * p.block_size;
  const int n_embed_wgs = (p.embed_weight && p.g_input_embeds) ? n_tok : 0;
  const int n_full_wgs = (p.kv_indices) ? (p.bs * p.full_wgs_per_req) : 0;

  if (bid == 0) {
    // 1) Per-token metadata: block_ids, positions, out_cache_loc, graph buffers, swa_out_cache_loc
    for (int t = tid; t < n_tok; t += 256) {
      const int b = t / p.block_size;
      const int j = t % p.block_size;
      const int64_t prefix_len = load_i32_or_i64(p.prefix_lens, b, len_i64);
      const int64_t req_idx = load_i32_or_i64(p.req_pool_indices, b, req_i64);
      const int64_t tok_id = (j == 0) ? load_i32_or_i64(p.bonus_tokens, b, bonus_i64) : p.mask_token_id;
      const int64_t pos = prefix_len + (int64_t)j;
      const int64_t slot = (pos >= 0 && pos < p.req_to_token_width)
          ? (int64_t)p.req_to_token[req_idx * p.req_to_token_stride + pos]
          : 0;
      p.block_ids_out[t] = tok_id;
      p.positions_out[t] = pos;
      p.cache_loc_out[t] = slot;
      if (p.g_input_ids) p.g_input_ids[t] = tok_id;
      if (p.g_positions) p.g_positions[t] = pos;
      if (p.g_out_cache_loc) store_i32_or_i64(p.g_out_cache_loc, t, slot, g_loc_i64);
      if (p.swa_out_cache_loc) {
        int64_t swa_slot = -1;
        if (slot >= 0) {
          swa_slot = p.token_mapping ? load_i32_or_i64(p.token_mapping, (int)slot, map_i64) : slot;
        }
        p.swa_out_cache_loc[t] = swa_slot;
      }
    }
    if (p.swa_out_cache_loc) {
      for (int t = n_tok + tid; t < p.swa_out_cap; t += 256) {
        p.swa_out_cache_loc[t] = 0;
      }
    }
    // 2) Per-request metadata + small prefix sums (bs <= 16)
    if (tid == 0) {
      int64_t full_acc = 0;
      int64_t win_acc = 0;
      if (p.qo_indptr) store_i32_or_i64(p.qo_indptr, 0, 0, qo_i64);
      if (p.kv_indptr) store_i32_or_i64(p.kv_indptr, 0, 0, kv_ind_i64);
      if (p.win_kv_indptr) store_i32_or_i64(p.win_kv_indptr, 0, 0, win_ind_i64);
      for (int b = 0; b < p.bs; ++b) {
        const int64_t len = load_i32_or_i64(p.prefix_lens, b, len_i64);
        const int64_t req_idx = load_i32_or_i64(p.req_pool_indices, b, req_i64);
        if (p.g_req_pool_indices) p.g_req_pool_indices[b] = req_idx;
        if (p.g_seq_lens) p.g_seq_lens[b] = len;
        if (p.qo_indptr) store_i32_or_i64(p.qo_indptr, b + 1, (int64_t)(b + 1) * p.block_size, qo_i64);
        full_acc += prefix_count(len);
        if (p.kv_indptr) store_i32_or_i64(p.kv_indptr, b + 1, full_acc, kv_ind_i64);
        if (p.swa_size > 0) {
          const int64_t wlen = (len < (int64_t)p.swa_size) ? len : (int64_t)p.swa_size;
          win_acc += wlen;
          if (p.win_kv_indptr) store_i32_or_i64(p.win_kv_indptr, b + 1, win_acc, win_ind_i64);
          if (p.win_kv_offsets) p.win_kv_offsets[b] = (int32_t)(len - wlen);
        }
      }
    }
    return;
  }

  const int work_bid = bid - 1;
  // 3) Parallel BF16 embedding gather directly into draft graph input_embeds
  if (work_bid < n_embed_wgs) {
    const int t = work_bid;
    const int b = t / p.block_size;
    const int j = t % p.block_size;
    const int64_t tok_id = (j == 0) ? load_i32_or_i64(p.bonus_tokens, b, bonus_i64) : p.mask_token_id;
    const uint16_t* src_row = p.embed_weight + tok_id * (int64_t)p.hidden_size;
    uint16_t* dst_row = p.g_input_embeds + (int64_t)t * (int64_t)p.hidden_size;
    const int n_vec = p.hidden_size >> 3;  // 8 bf16 = 16 bytes = uint4
    const uint4* src_v = reinterpret_cast<const uint4*>(src_row);
    uint4* dst_v = reinterpret_cast<uint4*>(dst_row);
    for (int i = tid; i < n_vec; i += 256) {
      dst_v[i] = src_v[i];
    }
    return;
  }

  // 4) Parallel full KV indices copy
  const int kv_bid = work_bid - n_embed_wgs;
  if (kv_bid < n_full_wgs) {
    const int b = kv_bid / p.full_wgs_per_req;
    const int sub = kv_bid % p.full_wgs_per_req;
    int64_t kv_off = 0;
    for (int i = 0; i < b; ++i) kv_off += prefix_count(load_i32_or_i64(p.prefix_lens, i, len_i64));
    const int64_t pref = load_i32_or_i64(p.prefix_lens, b, len_i64);
    const int32_t kv_len = (int32_t)prefix_count(pref);
    if (kv_len <= 0) return;
    const int64_t req_idx = load_i32_or_i64(p.req_pool_indices, b, req_i64);
    const int32_t* src = p.req_to_token + req_idx * p.req_to_token_stride + (pref - kv_len);
    void* dst = kv_idx_i32
        ? (void*)(reinterpret_cast<int32_t*>(p.kv_indices) + kv_off)
        : (void*)(reinterpret_cast<int64_t*>(p.kv_indices) + kv_off);
    copy_kv_range_vec4(src, dst, kv_len, kv_idx_i32, sub, p.full_wgs_per_req, tid);
    return;
  }

  // 5) Parallel SWA window KV indices copy
  const int win_bid = kv_bid - n_full_wgs;
  if (p.win_kv_indices && p.swa_size > 0 && p.win_wgs_per_req > 0) {
    const int b = win_bid / p.win_wgs_per_req;
    const int sub = win_bid % p.win_wgs_per_req;
    if (b >= p.bs) return;
    int64_t win_off = 0;
    for (int i = 0; i < b; ++i) {
      const int64_t l = load_i32_or_i64(p.prefix_lens, i, len_i64);
      win_off += (l < (int64_t)p.swa_size) ? l : (int64_t)p.swa_size;
    }
    const int64_t len = load_i32_or_i64(p.prefix_lens, b, len_i64);
    const int32_t wlen = (int32_t)((len < (int64_t)p.swa_size) ? len : (int64_t)p.swa_size);
    if (wlen <= 0) return;
    const int64_t wstart = len - (int64_t)wlen;
    const int64_t req_idx = load_i32_or_i64(p.req_pool_indices, b, req_i64);
    const int32_t* src = p.req_to_token + req_idx * p.req_to_token_stride + wstart;
    void* dst = win_idx_i32
        ? (void*)(reinterpret_cast<int32_t*>(p.win_kv_indices) + win_off)
        : (void*)(reinterpret_cast<int64_t*>(p.win_kv_indices) + win_off);
    if (!p.token_mapping) {
      copy_kv_range_vec4(src, dst, wlen, win_idx_i32, sub, p.win_wgs_per_req, tid);
    } else {
      const int stride = p.win_wgs_per_req * 256;
      const int start = sub * 256 + tid;
      for (int col = start; col < wlen; col += stride) {
        int32_t v = src[col];
        int64_t mapped = (v >= 0) ? load_i32_or_i64(p.token_mapping, v, map_i64) : -1;
        if (win_idx_i32) reinterpret_cast<int32_t*>(dst)[col] = (int32_t)mapped;
        else reinterpret_cast<int64_t*>(dst)[col] = mapped;
      }
    }
  }
}

struct DflashPostDraftParams {
  // Inputs
  const int64_t* block_ids;      // [bs, W] int64 (col 0 is bonus token)
  const void* draft_next;        // [bs, W-1] int32 or int64
  const int64_t* positions;      // [bs * W] int64
  const int64_t* out_cache_loc;  // [bs * W] int64
  const void* req_pool_indices;  // [bs] int32 or int64
  const void* prefix_lens;       // [bs] int32 or int64
  const int32_t* req_to_token;   // [max_bs, req_to_token_stride] int32
  const void* token_mapping;     // optional full->swa mapping (int32 or int64)
  // Worker output
  int64_t* draft_tokens_out;     // [bs * W] int64
  // Target CUDA graph static input buffers
  int64_t* g_input_ids;          // [bs * W] int64
  int64_t* g_positions;          // [bs * W] int64
  void* g_out_cache_loc;         // [bs * W] int32 or int64
  int64_t* g_req_pool_indices;   // [bs] int64
  int64_t* g_seq_lens;           // [bs] int64
  // Target TritonAttnBackend static metadata buffers
  void* qo_indptr;               // [bs + 1] int32 or int64
  void* kv_indptr;               // optional [bs + 1] int32 or int64
  void* kv_indices;              // optional full kv_indices (int32 or int64)
  void* win_kv_indptr;           // optional [bs + 1] int32 or int64
  void* win_kv_indices;          // optional swa kv_indices (int32 or int64)
  int32_t* win_kv_offsets;       // optional [bs] int32
  int64_t* swa_out_cache_loc;    // optional [swa_out_cap] int64
  // Scalars
  int64_t req_to_token_stride;
  int bs;
  int block_size;
  int swa_size;                  // <= 0 if disabled
  int swa_out_cap;
  int full_wgs_per_req;
  int win_wgs_per_req;
  int flags;
};

__global__ void __launch_bounds__(256, 4) dflash_post_draft_setup_kernel(DflashPostDraftParams p) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int next_i64    = (p.flags >> 0) & 1;
  const int len_i64     = (p.flags >> 1) & 1;
  const int req_i64     = (p.flags >> 2) & 1;
  const int g_loc_i64   = (p.flags >> 3) & 1;
  const int qo_i64      = (p.flags >> 4) & 1;
  const int kv_ind_i64  = (p.flags >> 5) & 1;
  const int kv_idx_i32  = (p.flags >> 6) & 1;
  const int win_ind_i64 = (p.flags >> 7) & 1;
  const int win_idx_i32 = (p.flags >> 8) & 1;
  const int map_i64     = (p.flags >> 9) & 1;
  // bit 10: SWA circular ring mode! When set, `token_mapping` encodes `(int64_t)swa_ring_stride`,
  // and `req_pool_indices[b]` holds the request's SWA ring base slot `ring_base = ring_slot * stride`
  // (or ring_slot when ring_stride > 0), mapping pos -> ring_base + (pos % swa_ring_stride)!
  const int swa_ring_mode = (p.flags >> 10) & 1;
  const int64_t swa_ring_stride = swa_ring_mode ? (int64_t)reinterpret_cast<uintptr_t>(p.token_mapping) : 0;

  const int n_tok = p.bs * p.block_size;
  const int n_full_wgs = (p.kv_indices) ? (p.bs * p.full_wgs_per_req) : 0;

  if (bid == 0) {
    // 1) Per-token metadata: assemble draft_tokens, copy into target graph buffers, translate swa_out_cache_loc
    for (int t = tid; t < n_tok; t += 256) {
      const int b = t / p.block_size;
      const int j = t % p.block_size;
      const int64_t tok = (j == 0)
          ? p.block_ids[b * p.block_size]
          : load_i32_or_i64(p.draft_next, b * (p.block_size - 1) + (j - 1), next_i64);
      const int64_t pos = p.positions[t];
      const int64_t loc = p.out_cache_loc[t];
      p.draft_tokens_out[t] = tok;
      if (p.g_input_ids && !swa_ring_mode) p.g_input_ids[t] = tok;
      // In swa_ring_mode, `g_input_ids` carries the int64_t Full-Attn `locations` buffer so BOTH
      // `locations` (int64) and `swa_out_cache_loc` (int64 SWA ring locations) are updated every burst step!
      if (p.g_input_ids && swa_ring_mode) p.g_input_ids[t] = loc;
      if (p.g_positions) p.g_positions[t] = pos;
      if (p.g_out_cache_loc) store_i32_or_i64(p.g_out_cache_loc, t, loc, g_loc_i64);
      if (p.swa_out_cache_loc) {
        int64_t swa_loc = -1;
        if (swa_ring_mode && swa_ring_stride > 0) {
          const int64_t ring_base = p.g_seq_lens ? p.g_seq_lens[b] : 0;
          swa_loc = (pos >= 0) ? (ring_base + (pos % swa_ring_stride)) : -1;
        } else if (loc >= 0) {
          swa_loc = p.token_mapping ? load_i32_or_i64(p.token_mapping, (int)loc, map_i64) : loc;
        }
        p.swa_out_cache_loc[t] = swa_loc;
      }
    }
    if (p.swa_out_cache_loc) {
      for (int t = n_tok + tid; t < p.swa_out_cap; t += 256) {
        p.swa_out_cache_loc[t] = 0;
      }
    }
    if (tid == 0) {
      int64_t full_acc = 0;
      int64_t win_acc = 0;
      if (p.qo_indptr) store_i32_or_i64(p.qo_indptr, 0, 0, qo_i64);
      if (p.kv_indptr) store_i32_or_i64(p.kv_indptr, 0, 0, kv_ind_i64);
      if (p.win_kv_indptr) store_i32_or_i64(p.win_kv_indptr, 0, 0, win_ind_i64);
      for (int b = 0; b < p.bs; ++b) {
        const int64_t len = load_i32_or_i64(p.prefix_lens, b, len_i64);
        const int64_t req_idx = load_i32_or_i64(p.req_pool_indices, b, req_i64);
        if (p.g_req_pool_indices) p.g_req_pool_indices[b] = req_idx;
        if (p.g_seq_lens && !swa_ring_mode) p.g_seq_lens[b] = len;
        if (p.qo_indptr) store_i32_or_i64(p.qo_indptr, b + 1, (int64_t)(b + 1) * p.block_size, qo_i64);
        full_acc += len;
        if (p.kv_indptr) store_i32_or_i64(p.kv_indptr, b + 1, full_acc, kv_ind_i64);
        if (p.swa_size > 0) {
          const int64_t wlen = (len < (int64_t)p.swa_size) ? len : (int64_t)p.swa_size;
          win_acc += wlen;
          if (p.win_kv_indptr) store_i32_or_i64(p.win_kv_indptr, b + 1, win_acc, win_ind_i64);
          if (p.win_kv_offsets) p.win_kv_offsets[b] = (int32_t)(len - wlen);
        }
      }
    }
    return;
  }

  const int kv_bid = bid - 1;
  // 3) Parallel full KV indices copy
  if (kv_bid < n_full_wgs) {
    const int b = kv_bid / p.full_wgs_per_req;
    const int sub = kv_bid % p.full_wgs_per_req;
    int64_t kv_off = 0;
    for (int i = 0; i < b; ++i) kv_off += load_i32_or_i64(p.prefix_lens, i, len_i64);
    const int32_t kv_len = (int32_t)load_i32_or_i64(p.prefix_lens, b, len_i64);
    if (kv_len <= 0) return;
    const int64_t req_idx = load_i32_or_i64(p.req_pool_indices, b, req_i64);
    const int32_t* src = p.req_to_token + req_idx * p.req_to_token_stride;
    void* dst = kv_idx_i32
        ? (void*)(reinterpret_cast<int32_t*>(p.kv_indices) + kv_off)
        : (void*)(reinterpret_cast<int64_t*>(p.kv_indices) + kv_off);
    copy_kv_range_vec4(src, dst, kv_len, kv_idx_i32, sub, p.full_wgs_per_req, tid);
    return;
  }

  // 4) Parallel SWA window KV indices copy (with full->swa token mapping)
  const int win_bid = kv_bid - n_full_wgs;
  if (p.win_kv_indices && p.swa_size > 0 && p.win_wgs_per_req > 0) {
    const int b = win_bid / p.win_wgs_per_req;
    const int sub = win_bid % p.win_wgs_per_req;
    if (b >= p.bs) return;
    int64_t win_off = 0;
    for (int i = 0; i < b; ++i) {
      const int64_t l = load_i32_or_i64(p.prefix_lens, i, len_i64);
      win_off += (l < (int64_t)p.swa_size) ? l : (int64_t)p.swa_size;
    }
    const int64_t len = load_i32_or_i64(p.prefix_lens, b, len_i64);
    const int32_t wlen = (int32_t)((len < (int64_t)p.swa_size) ? len : (int64_t)p.swa_size);
    if (wlen <= 0) return;
    const int64_t wstart = len - (int64_t)wlen;
    const int64_t req_idx = load_i32_or_i64(p.req_pool_indices, b, req_i64);
    const int32_t* src = p.req_to_token + req_idx * p.req_to_token_stride + wstart;
    void* dst = win_idx_i32
        ? (void*)(reinterpret_cast<int32_t*>(p.win_kv_indices) + win_off)
        : (void*)(reinterpret_cast<int64_t*>(p.win_kv_indices) + win_off);
    if (swa_ring_mode && swa_ring_stride > 0) {
      const int64_t ring_base = p.g_seq_lens ? p.g_seq_lens[b] : 0;
      const int stride = p.win_wgs_per_req * 256;
      const int start = sub * 256 + tid;
      for (int col = start; col < wlen; col += stride) {
        const int64_t mapped = ring_base + ((wstart + (int64_t)col) % swa_ring_stride);
        if (win_idx_i32) reinterpret_cast<int32_t*>(dst)[col] = (int32_t)mapped;
        else reinterpret_cast<int64_t*>(dst)[col] = mapped;
      }
    } else if (!p.token_mapping) {
      copy_kv_range_vec4(src, dst, wlen, win_idx_i32, sub, p.win_wgs_per_req, tid);
    } else {
      const int stride = p.win_wgs_per_req * 256;
      const int start = sub * 256 + tid;
      for (int col = start; col < wlen; col += stride) {
        int32_t v = src[col];
        int64_t mapped = (v >= 0) ? load_i32_or_i64(p.token_mapping, v, map_i64) : -1;
        if (win_idx_i32) reinterpret_cast<int32_t*>(dst)[col] = (int32_t)mapped;
        else reinterpret_cast<int64_t*>(dst)[col] = mapped;
      }
    }
  }
}

}  // namespace mimo_xgpu_o

extern "C" int mimo_xgpu_o_params_size() { return (int)sizeof(mimo_xgpu_o::Params); }
extern "C" int mimo_xgpu_o_router_params_size() { return (int)sizeof(mimo_xgpu_o::RouterParams); }
extern "C" size_t mimo_xgpu_o_ipc_bytes() { return mimo_xgpu_o::IPC_BYTES; }
extern "C" int mimo_xgpu_o_set_guard(void* record) { return tile_guard::set_record(record); }

extern "C" int mimo_xgpu_o_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_xgpu_o::Params*>(params_ptr);
  if (p.M <= 0 || p.M > mimo_xgpu_o::MMAX) return -1;
  if (p.w_scale != nullptr && p.M <= 8) {
    hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_w8a16_kernel<mimo_xgpu_o::KO, mimo_xgpu_o::KO, true, true>),
                       dim3(mimo_xgpu_o::NTILE + p.M), dim3(512), 0, (hipStream_t)stream, p);
  } else if (p.w_scale != nullptr && p.M <= 16) {
    hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_w8a16_kernel<mimo_xgpu_o::KO, mimo_xgpu_o::KO, true, false>),
                       dim3(mimo_xgpu_o::NTILE + p.M), dim3(512), 0, (hipStream_t)stream, p);
  } else if (p.M <= 8) {
    hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_kernel<mimo_xgpu_o::KO, mimo_xgpu_o::KO, true, 16>),
                       dim3(mimo_xgpu_o::GRID_16RED), dim3(256), 0, (hipStream_t)stream, p);
  } else if (p.M <= 16) {
    hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_512t_kernel<mimo_xgpu_o::KO, mimo_xgpu_o::KO, true>),
                       dim3(mimo_xgpu_o::GRID_16RED), dim3(512), 0, (hipStream_t)stream, p);
  } else if (p.w_scale != nullptr) {
    // High-batch W8A8 (v_mfma_i32_16x16x32_i8): M = 17..512
    constexpr int NKB = mimo_xgpu_o::KO / 128;
    const int q_wgs = (p.M * NKB + 15) >> 4;
    hipLaunchKernelGGL(mimo_xgpu_o::mimo_xgpu_o_quant_x_kernel,
                       dim3(q_wgs), dim3(256), 0, (hipStream_t)stream, p);
    if (p.M < 64) {
      const int nmb = (p.M + 31) >> 5;
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_w8a8_gemm_kernel<32, 4, false>),
                         dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<32, false>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    } else if (p.M <= 128) {
      const int nmb = (p.M + 31) >> 5;
      if (p.tp > 1) {
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_w8a8_gemm_kernel<32, 4, true>),
                           dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<32, true>),
                           dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
      } else {
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_w8a8_gemm_kernel<32, 4, false>),
                           dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<32, false>),
                           dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
      }
    } else if (p.tp > 1) {
      const int nmb = (p.M + 63) >> 6;
      if constexpr (mimo_xgpu_o::TP == 8) {
        if (p.tp == 8 && p.M >= 192) {
          const int n_owned = (p.M - 1 - p.rank) / 8 + 1;
          hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_w8a8_gemm_rs_tp8_kernel<64, 4>),
                             dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
          hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_rs_ag_tp8_kernel<64>),
                             dim3(n_owned), dim3(512), 0, (hipStream_t)stream, p);
          hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_ag_norm_tp8_kernel<8>),
                             dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
          return (int)hipGetLastError();
        }
      }
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_w8a8_gemm_kernel<64, 4, true>),
                         dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<64, true>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    } else {
      const int nmb = (p.M + 63) >> 6;
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_w8a8_gemm_kernel<64, 4, false>),
                         dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<64, false>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    }
  } else {
    // High-batch BF16 (w_scale == nullptr): M = 17..512
    if (p.M < 64) {
      const int nmb = (p.M + 31) >> 5;
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_bf16_prod_kernel<32, 2, false>),
                         dim3(mimo_xgpu_o::H / 32, nmb), dim3(256), 0, (hipStream_t)stream, p);
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<32, false>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    } else if (p.M <= 128) {
      const int nmb = (p.M + 31) >> 5;
      if (p.tp > 1) {
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_bf16_prod_kernel<32, 2, true>),
                           dim3(mimo_xgpu_o::H / 32, nmb), dim3(256), 0, (hipStream_t)stream, p);
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<32, true>),
                           dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
      } else {
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_bf16_prod_kernel<32, 2, false>),
                           dim3(mimo_xgpu_o::H / 32, nmb), dim3(256), 0, (hipStream_t)stream, p);
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<32, false>),
                           dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
      }
    } else if (p.tp > 1) {
      const int nmb = (p.M + 63) >> 6;
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_bf16_prod_kernel<64, 4, true>),
                         dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<64, true>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    } else {
      const int nmb = (p.M + 63) >> 6;
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_bf16_prod_kernel<64, 4, false>),
                         dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<64, false>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    }
  }
  return (int)hipGetLastError();
}

// Stage-split test/profiling launcher for single-GPU 8-rank simulation (zero impact on production path):
//   stage 0: quant_x + Stage 1 (RS GEMM for TP8 M>=192, or baseline A2A GEMM)
//   stage 1: Stage 2a (TP8 RS-AG)
//   stage 2: Stage 2b (TP8 AG-Norm)
//   stage 3: baseline quant_x + A2A GEMM (for before/after comparison on TP8 M>=192)
//   stage 4: baseline hi_reduce<64, true> (for before/after comparison on TP8 M>=192)
extern "C" int mimo_xgpu_o_hi_stage_launch(const void* params_ptr, int stage, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_xgpu_o::Params*>(params_ptr);
  if (p.M < 192 || p.M > mimo_xgpu_o::MMAX || p.w_scale == nullptr) return -1;
  constexpr int NKB = mimo_xgpu_o::KO / 128;
  const int q_wgs = (p.M * NKB + 15) >> 4;
  const int nmb = (p.M + 63) >> 6;
  if constexpr (mimo_xgpu_o::TP == 8) {
    if (stage == 0) {
      hipLaunchKernelGGL(mimo_xgpu_o::mimo_xgpu_o_quant_x_kernel,
                         dim3(q_wgs), dim3(256), 0, (hipStream_t)stream, p);
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_w8a8_gemm_rs_tp8_kernel<64, 4>),
                         dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
    } else if (stage == 1) {
      const int n_owned = (p.M - 1 - p.rank) / 8 + 1;
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_rs_ag_tp8_kernel<64>),
                         dim3(n_owned), dim3(512), 0, (hipStream_t)stream, p);
    } else if (stage == 2) {
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_ag_norm_tp8_kernel<8>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    } else if (stage == 3) {
      hipLaunchKernelGGL(mimo_xgpu_o::mimo_xgpu_o_quant_x_kernel,
                         dim3(q_wgs), dim3(256), 0, (hipStream_t)stream, p);
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_w8a8_gemm_kernel<64, 4, true>),
                         dim3(mimo_xgpu_o::H / 64, nmb), dim3(256), 0, (hipStream_t)stream, p);
    } else if (stage == 4) {
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_hi_reduce_kernel<64, true>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    } else {
      return -2;
    }
    return (int)hipGetLastError();
  }
  return -3;
}

extern "C" int mimo_xgpu_o_router_launch(const void* params_ptr, void* stream) {
  const auto& rp = *reinterpret_cast<const mimo_xgpu_o::RouterParams*>(params_ptr);
  if (rp.base.M <= 0 || rp.base.M > 16) return -1;
  if (rp.base.w_scale != nullptr) {
    if (rp.base.M <= 8) {
      if (rp.router_packed) {
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_router_w8a16_kernel<true, true>),
                           dim3(mimo_xgpu_o::NTILE + rp.base.M), dim3(512), 0, (hipStream_t)stream, rp);
      } else {
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_router_w8a16_kernel<true, false>),
                           dim3(mimo_xgpu_o::NTILE + rp.base.M), dim3(512), 0, (hipStream_t)stream, rp);
      }
    } else {
      if (rp.router_packed) {
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_router_w8a16_kernel<false, true>),
                           dim3(mimo_xgpu_o::GRID_16RED), dim3(512), 0, (hipStream_t)stream, rp);
      } else {
        hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_router_w8a16_kernel<false, false>),
                           dim3(mimo_xgpu_o::GRID_16RED), dim3(512), 0, (hipStream_t)stream, rp);
      }
    }
    return (int)hipGetLastError();
  }
  if (rp.base.M <= 8) {
    if (rp.router_packed) {
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_router_kernel<true, true>),
                         dim3(mimo_xgpu_o::GRID_16RED), dim3(512), 0, (hipStream_t)stream, rp);
    } else {
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_router_kernel<true, false>),
                         dim3(mimo_xgpu_o::GRID_16RED), dim3(512), 0, (hipStream_t)stream, rp);
    }
  } else {
    if (rp.router_packed) {
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_router_kernel<false, true>),
                         dim3(mimo_xgpu_o::GRID_16RED), dim3(512), 0, (hipStream_t)stream, rp);
    } else {
      hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_router_kernel<false, false>),
                         dim3(mimo_xgpu_o::GRID_16RED), dim3(512), 0, (hipStream_t)stream, rp);
    }
  }
  return (int)hipGetLastError();
}

extern "C" int mimo_xgpu_o_k4096_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_xgpu_o::Params*>(params_ptr);
  if (p.M <= 0 || p.M > 16) return -1;
  if (p.M <= 8) {
    hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_kernel<mimo_xgpu_o::I_LOC, mimo_xgpu_o::I_LOC, true, 16>),
                       dim3(mimo_xgpu_o::GRID_16RED), dim3(256), 0, (hipStream_t)stream, p);
  } else {
    hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_kernel<mimo_xgpu_o::I_LOC, mimo_xgpu_o::I_LOC, true, 32>),
                       dim3(mimo_xgpu_o::GRID), dim3(256), 0, (hipStream_t)stream, p);
  }
  return (int)hipGetLastError();
}

extern "C" int mimo_xgpu_o_fc5120_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_xgpu_o::Params*>(params_ptr);
  if (p.M <= 0 || p.M > 16) return -1;
  if (p.M <= 8) {
    hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_kernel<20480 / mimo_xgpu_o::TP, 20480, false, 16>),
                       dim3(mimo_xgpu_o::GRID_16RED), dim3(256), 0, (hipStream_t)stream, p);
  } else {
    hipLaunchKernelGGL((mimo_xgpu_o::mimo_xgpu_o_fast16_kernel<20480 / mimo_xgpu_o::TP, 20480, false, 32>),
                       dim3(mimo_xgpu_o::GRID), dim3(256), 0, (hipStream_t)stream, p);
  }
  return (int)hipGetLastError();
}

extern "C" int mimo_draft_gu_silu_bf16_launch(
    const void* x, const void* w13_pack, void* out, int M, void* stream) {
  if (M <= 0 || M > 16) return -1;
  hipLaunchKernelGGL(
      mimo_xgpu_o::mimo_draft_gu_silu_bf16_kernel, dim3(mimo_xgpu_o::I_LOC / 16), dim3(512), 0, (hipStream_t)stream,
      reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(w13_pack),
      reinterpret_cast<uint16_t*>(out), M);
  return (int)hipGetLastError();
}

extern "C" int mimo_draft_linear_k4096_bf16_launch(
    const void* x, const void* w_pack, void* out, int M, int N, void* stream) {
  if (M <= 0 || M > 16 || N <= 0 || (N % 16) != 0) return -1;
  hipLaunchKernelGGL(
      mimo_xgpu_o::mimo_draft_linear_k4096_bf16_kernel, dim3(N / 16), dim3(512), 0, (hipStream_t)stream,
      reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(w_pack),
      reinterpret_cast<uint16_t*>(out), M, N);
  return (int)hipGetLastError();
}

extern "C" int mimo_draft_qkv_qk_norm_rope_kv_launch(
    const void* x, const void* w_pack, const void* q_weight, const void* k_weight, const void* cos_sin_cache,
    const void* positions, const void* kv_loc, void* q_out, void* k_cache, void* v_cache,
    void* head_buf, void* cnt,
    int M, int NHQ, int NHK, int rotary_dim, float eps,
    int64_t q_stride_tok, int64_t q_stride_head,
    int64_t k_stride_tok, int64_t k_stride_head,
    int64_t v_stride_tok, int64_t v_stride_head,
    int bf16_table, int pos_i64, int loc_i64, void* stream) {
  if (M <= 0 || M > 16) return -1;
  const int nh = NHQ + 2 * NHK;
  hipLaunchKernelGGL(
      mimo_xgpu_o::mimo_draft_qkv_qk_norm_rope_kv_kernel, dim3(nh * 8), dim3(512), 0, (hipStream_t)stream,
      reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(w_pack),
      reinterpret_cast<const uint16_t*>(q_weight), reinterpret_cast<const uint16_t*>(k_weight),
      cos_sin_cache, positions, kv_loc,
      reinterpret_cast<uint16_t*>(q_out), reinterpret_cast<uint16_t*>(k_cache), reinterpret_cast<uint16_t*>(v_cache),
      reinterpret_cast<float*>(head_buf), reinterpret_cast<unsigned*>(cnt),
      M, NHQ, NHK, rotary_dim, eps,
      q_stride_tok, q_stride_head, k_stride_tok, k_stride_head, v_stride_tok, v_stride_head,
      bf16_table, pos_i64, loc_i64);
  return (int)hipGetLastError();
}

extern "C" int mimo_fast_kv_indices_copy_launch(
    const void* req_to_token,
    const void* req_pool_indices,
    const void* page_kernel_lens,
    const void* kv_indptr,
    const void* kv_start_idx,
    void* kv_indices,
    const void* token_mapping,
    int64_t req_to_token_stride,
    int bs,
    int wgs_per_req,
    int flags,
    void* stream) {
  if (bs <= 0 || wgs_per_req <= 0) return -1;
  hipLaunchKernelGGL(
      mimo_xgpu_o::fast_kv_indices_copy_kernel,
      dim3(bs * wgs_per_req), dim3(256), 0, (hipStream_t)stream,
      reinterpret_cast<const int32_t*>(req_to_token),
      req_pool_indices,
      page_kernel_lens,
      kv_indptr,
      kv_start_idx,
      kv_indices,
      token_mapping,
      req_to_token_stride, bs, wgs_per_req, flags);
  return (int)hipGetLastError();
}

extern "C" int mimo_dflash_pre_draft_params_size() {
  return (int)sizeof(mimo_xgpu_o::DflashPreDraftParams);
}

extern "C" int mimo_dflash_post_draft_params_size() {
  return (int)sizeof(mimo_xgpu_o::DflashPostDraftParams);
}

extern "C" int mimo_dflash_pre_draft_setup_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_xgpu_o::DflashPreDraftParams*>(params_ptr);
  if (p.bs <= 0 || p.bs > 16 || p.block_size <= 0) return -1;
  const int n_embed_wgs = (p.embed_weight && p.g_input_embeds) ? (p.bs * p.block_size) : 0;
  const int n_full_wgs = (p.kv_indices && p.full_wgs_per_req > 0) ? (p.bs * p.full_wgs_per_req) : 0;
  const int n_win_wgs = (p.win_kv_indices && p.swa_size > 0 && p.win_wgs_per_req > 0)
      ? (p.bs * p.win_wgs_per_req) : 0;
  const int grid = 1 + n_embed_wgs + n_full_wgs + n_win_wgs;
  hipLaunchKernelGGL(
      mimo_xgpu_o::dflash_pre_draft_setup_kernel,
      dim3(grid), dim3(256), 0, (hipStream_t)stream, p);
  return (int)hipGetLastError();
}

extern "C" int mimo_dflash_post_draft_setup_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_xgpu_o::DflashPostDraftParams*>(params_ptr);
  if (p.bs <= 0 || p.bs > 16 || p.block_size <= 0) return -1;
  const int n_full_wgs = (p.kv_indices && p.full_wgs_per_req > 0) ? (p.bs * p.full_wgs_per_req) : 0;
  const int n_win_wgs = (p.win_kv_indices && p.swa_size > 0 && p.win_wgs_per_req > 0)
      ? (p.bs * p.win_wgs_per_req) : 0;
  const int grid = 1 + n_full_wgs + n_win_wgs;
  hipLaunchKernelGGL(
      mimo_xgpu_o::dflash_post_draft_setup_kernel,
      dim3(grid), dim3(256), 0, (hipStream_t)stream, p);
  return (int)hipGetLastError();
}
