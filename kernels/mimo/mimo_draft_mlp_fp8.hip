// SPDX-License-Identifier: Apache-2.0
// High-Occupancy 2-Launch W8A16 (INT8 Weights + BF16 Activations) Draft SwiGLU MLP +
// xGMI TP All-Reduce + Row-Sharded Zero-CrossWG-Sync Residual + RMSNorm
// for MiMo-V2.6 5-layer DFlash draft model on gfx942 (H = 4096, I_local = 4096, TP4/TP8, M <= 16).
//
// Key architectural upgrades over the 1-launch W8A8 Quant/Bridge kernel:
//   1. W8A16 (per-row block-128 INT8 weights -> register SDWA sext+cvt+perm -> v_mfma_f32_16x16x16bf16_1k):
//      - Identical 50.3 MB/layer INT8 weight HBM footprint (2x smaller than BF16).
//      - Eliminates QuantX WGs, Bridge WGs, rdy_x/rdy_inter/rdy_a MALL polling, and activation quant error
//        (boosts SQNR from ~39.7 dB -> ~43.6 dB vs BF16 reference!).
//   2. 2-launch split (`mimo_draft_gu_silu_w8a16_kernel` -> `mimo_draft_down_xgpu_w8a16_kernel`):
//      - Keeps VGPRs at 63 (GU, 8 waves/SIMD) and 68 (Down+Reducer, 7 waves/SIMD), 0 spills!
//      - Allows L1+L2 cached reads of both `x` and padded-stride `inter` (INTER_STRIDE = 4160 BF16 = 8320 B,
//        breaking the 8192 B 4-way L1 set-aliasing stride at M = 8..16!).
//   3. Row-sharded Reducer (`M` WGs, 512 threads = 1 WG per row covering all 4096 cols in 1 pass):
//      - Eliminates `ss_buf`/`ss_tag` cross-WG reduction traffic and 3 cross-WG barriers; reduces RMSNorm
//        sum-of-squares across all 4096 cols in 1 intra-WG LDS barrier (~0.8 us total reducer tail).
//   4. 64B cache-line-isolated IPC flags (`FAST16_FLAG_OFF = 262144`) inside the shared `XgpuOWorkspace`
//      IPC buffer (`IPC_BYTES` and `ctl[0]` epoch protocol 100% unchanged).
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_tp.cuh"
#include "megakernel_tile_guard.cuh"

namespace mimo_draft_mlp_fp8 {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "mimo_draft_mlp_fp8 requires TP4 or TP8");
constexpr int H = SPEC_HIDDEN;          // 4096
constexpr int I_LOC = (TP == 8) ? 2048 : 4096;  // TP4: 4096, TP8: 2048 local intermediate size
constexpr int INTER_STRIDE = I_LOC + 64;        // breaks 8192 B L1 set aliasing
constexpr int TW = 16;                          // cols per tile
constexpr int NTILE = H / TW;                   // 256 (H output tiles)
constexpr int NTILE_GU = I_LOC / TW;            // 256 (TP4) or 128 (TP8)
constexpr int CW = 128;                         // blk128 chunk width
constexpr int NCH = H / CW;                     // 32 (H K-chunks for gate_up)
constexpr int NCH_DN = I_LOC / CW;              // 32 (TP4) or 16 (TP8) K-chunks for down_proj
constexpr int DN_KB_PER_WAVE = NCH_DN / 8;      // 4 (TP4) or 2 (TP8)
constexpr int MMAX = 144;                       // matches mimo_xgpu_o::MMAX_LEGACY!
constexpr int MMAX_HI = 512;                    // matches mimo_xgpu_o::MMAX for high-batch bs=32..64 (M=129..512)!
static_assert(H == 4096 && (I_LOC == 4096 || I_LOC == 2048), "mimo_draft_mlp_fp8 targets H=4096, I_local in {2048, 4096}");

enum { A_SC0 = 1, A_NT = 2, A_SC1 = 16, A_SYS = 17, A_W = 18 };

// Exact mimo_xgpu_o IPC layout so we reuse XgpuOWorkspace.ipc_ptrs / ss_buf / ss_tag / ctl directly!
constexpr int PAYLOAD_BYTES = MMAX * H * 2;
constexpr int FLAG_BYTES = NTILE * 4;
constexpr int FAST16_FLAG_OFF = 262144; // >= 16 * 4096 * 2 (131072 B); 256 * 64 B padded flags = 16384 B
constexpr int PEER_STRIDE = PAYLOAD_BYTES + FLAG_BYTES;
constexpr int SLOT_BYTES = TP * PEER_STRIDE;
constexpr size_t LEGACY_IPC_BYTES = 2 * (size_t)SLOT_BYTES;
// High-batch IPC layout matching mimo_xgpu_o (HI_IPC_OFF, ctl[4]=counter, ctl[5]=monotonic epoch):
constexpr size_t HI_IPC_OFF = (LEGACY_IPC_BYTES + 255ull) & ~255ull;
constexpr int HI_BF16_BYTES = MMAX_HI * H * 2;                  // 4,194,304 B
constexpr int HI_FLAG_OFF = HI_BF16_BYTES;                      // 4,194,304 B
constexpr int HI_FLAG_BYTES = NTILE * 64;                       // 16,384 B
constexpr int HI_PEER_STRIDE = HI_FLAG_OFF + HI_FLAG_BYTES;     // 4,210,688 B
constexpr int HI_SLOT_BYTES = TP * HI_PEER_STRIDE;
constexpr size_t HI_XQ_OFF = HI_IPC_OFF + 2 * (size_t)HI_SLOT_BYTES;
constexpr int HI_KO_XGPU = (TP == 8) ? 1024 : 2048;
constexpr size_t IPC_BYTES = HI_XQ_OFF + (size_t)MMAX_HI * HI_KO_XGPU + (size_t)MMAX_HI * (HI_KO_XGPU / 128) * 4;
// TP8 RS+AG sub-layout inside each HI_PEER_STRIDE (matches mimo_xgpu_o RS-AG):
//   [0 .. 262144)         : RS INT8 slice [M_slice<=64, 4096]
//   [262144 .. 294912)    : RS BF16 blk16 scales [M_slice<=64, 256]
//   [2621440 .. 3145728)  : AG BF16 slice [M_slice<=64, 4096] (524,288 B)
//   [3145728 .. 3149824)  : AG per-row flags [64] (4B each, padded to 4 KB)
constexpr int RS_M_MAX = MMAX_HI / 8;                           // 64 rows per rank-slice
constexpr int RS_QSC_OFF = RS_M_MAX * H;                        // 262,144 B
constexpr int AG_BUF_OFF = 2621440;                             // 2.5 MB offset (disjoint from RS)
constexpr int AG_FLAG_OFF = AG_BUF_OFF + RS_M_MAX * H * 2;      // 3,145,728 B
static_assert(FAST16_FLAG_OFF >= 16 * H * 2 && FAST16_FLAG_OFF + NTILE * 64 <= PAYLOAD_BYTES,
              "fast16 64B-padded flags must fit cleanly inside PEER_STRIDE");
static_assert(RS_QSC_OFF + RS_M_MAX * NTILE * 2 <= AG_BUF_OFF && AG_FLAG_OFF + 4096 <= HI_FLAG_OFF,
              "RS+AG sub-layout must fit cleanly inside HI_PEER_STRIDE");
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef short v4s __attribute__((ext_vector_type(4)));

struct Params {
  uint8_t* ipc[TP];           // shared mimo_xgpu_o peer IPC buffers
  const uint16_t* x;          // [M, 4096] bf16 input hidden states
  const int8_t* w13_pack;     // [256, 32(NCH), 2(gu), 2(h64), 4(kg), 16(n), 2(k32), 2(h4), 4(k4)] int8
  const uint32_t* s13;        // [256, 32(NCH), 16(n)] uint32: lo16=bf16(s_gate), hi16=bf16(s_up)
  const int8_t* w2_pack;      // [256, 32(NCH), 2(h64), 4(kg), 16(n), 2(k32), 2(h4), 4(k4)] int8
  const uint16_t* s2;         // [256, 8(wave), 16(n), 4(kb_in_wave)] uint16: bf16(s2)
  const uint16_t* resid;      // [M, 4096] bf16 residual
  const uint16_t* gamma;      // [4096] bf16 next RMSNorm weight
  uint16_t* res_out;          // [M, 4096] bf16 residual output
  uint16_t* norm_out;         // [M, 4096] bf16 normed output
  // Kept for ABI compatibility with DraftFp8MlpWorkspace
  int8_t* xq;
  float* xs;
  uint16_t* inter;            // [M, INTER_STRIDE] bf16 (fused) or [M, 4096] bf16 (standalone)
  int8_t* aq;
  float* as;
  unsigned* rdy_x;
  unsigned* rdy_inter;
  unsigned* rdy_a;
  // Shared mimo_xgpu_o reduction/epoch buffers
  float* ss_buf;              // [2 * MMAX * NCH] fp32
  unsigned* ss_tag;           // [2 * MMAX * NCH] uint32
  unsigned* ctl;              // [64]: ctl[0]=epoch (init 1), ctl[63]=trips
  int rank;
  int tp;
  int M;
  float eps;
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
#define BST1(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b32((v), (r), (off), 0, (aux))
#define BST4(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b128((v), (r), (off), 0, (aux))

__device__ __forceinline__ uint32_t inc_ret_llc(unsigned* ptr) {
  uint32_t old_val, one = 1u;
  asm volatile("global_atomic_add %0, %1, %2, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
               : "=v"(old_val) : "v"(ptr), "v"(one) : "memory");
  return old_val;
}
__device__ __forceinline__ void store_llc(unsigned* ptr, uint32_t val) {
  asm volatile("global_store_dword %0, %1, off sc1" :: "v"(ptr), "v"(val) : "memory");
}
__device__ __forceinline__ uint32_t load_llc(const unsigned* ptr) {
  uint32_t val;
  asm volatile("global_load_dword %0, %1, off sc1\n\ts_waitcnt vmcnt(0)" : "=v"(val) : "v"(ptr) : "memory");
  return val;
}
__device__ __forceinline__ void inv_l1() {
  asm volatile("buffer_inv sc0" ::: "memory");
}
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
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xF, 0xF, false));
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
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

__device__ __forceinline__ float dpp_max16_f(float v) {
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xF, 0xF, false)));
  return v;
}
__device__ __forceinline__ int pack4_i8(float a, float b, float c, float d) {
  const int ia = __float2int_rn(fminf(127.f, fmaxf(-127.f, a))) & 0xff;
  const int ib = __float2int_rn(fminf(127.f, fmaxf(-127.f, b))) & 0xff;
  const int ic = __float2int_rn(fminf(127.f, fmaxf(-127.f, c))) & 0xff;
  const int id = __float2int_rn(fminf(127.f, fmaxf(-127.f, d))) & 0xff;
  return ia | (ib << 8) | (ic << 16) | (id << 24);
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
__device__ __forceinline__ long lo64(v4i v) { return __builtin_bit_cast(long, (v2i){v.x, v.y}); }
__device__ __forceinline__ long hi64(v4i v) { return __builtin_bit_cast(long, (v2i){v.z, v.w}); }

// ============================================================================
// 1. W8A16 Gate + Up + SiLU*Up kernel (256 WGs, 512 threads, 63 VGPRs, 8w/SIMD)
//    OUT_STRIDE = INTER_STRIDE (4160) for fused path, H (4096) for standalone.
// ============================================================================
template <int OUT_STRIDE, int MT>
__global__ void __launch_bounds__(512, 1) mimo_draft_gu_silu_w8a16_kernel(Params p) {
  const int raw_n = blockIdx.x;
  constexpr int GU_SHIFT = (NTILE_GU == 128) ? 4 : 5;
  const int n16 = ((raw_n & 7) << GU_SHIFT) | (raw_n >> 3);  // XCD-balanced N-tile swizzle
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int kb0 = wave * 4;

  const auto r_w13 = rsrc(p.w13_pack + (size_t)n16 * NCH * 4096);
  const auto r_s13 = rsrc(p.s13 + (size_t)n16 * NCH * 16);
  const auto r_x   = rsrc(p.x);

  if constexpr (MT == 1) {
    const int rc = (c < p.M) ? c : 0;
    const int x_base = (rc * H + kg * 8) * 2;
    v4i wg0[2], wg1[2], wu0[2], wu1[2];
    // FIFO-ordered pre-issue: w[0] -> x[0]+s[0] -> w[1] so x[0] is never blocked behind w[1]!
    wg0[0] = BLD(r_w13, kb0 * 4096 + lane * 16 + 0, A_W);
    wu0[0] = BLD(r_w13, kb0 * 4096 + lane * 16 + 2048, A_W);
    wg1[0] = BLD(r_w13, kb0 * 4096 + lane * 16 + 1024, A_W);
    wu1[0] = BLD(r_w13, kb0 * 4096 + lane * 16 + 3072, A_W);

    v4i x0 = BLD(r_x, x_base + kb0 * 256 + 0, 0);
    v4i x1 = BLD(r_x, x_base + kb0 * 256 + 64, 0);
    v4i x2 = BLD(r_x, x_base + kb0 * 256 + 128, 0);
    v4i x3 = BLD(r_x, x_base + kb0 * 256 + 192, 0);
    uint32_t sgu = (uint32_t)BLD1(r_s13, (kb0 * 16 + c) * 4, 0);

    wg0[1] = BLD(r_w13, (kb0 + 1) * 4096 + lane * 16 + 0, A_W);
    wu0[1] = BLD(r_w13, (kb0 + 1) * 4096 + lane * 16 + 2048, A_W);
    wg1[1] = BLD(r_w13, (kb0 + 1) * 4096 + lane * 16 + 1024, A_W);
    wu1[1] = BLD(r_w13, (kb0 + 1) * 4096 + lane * 16 + 3072, A_W);

    v4f acc_g = {0.f, 0.f, 0.f, 0.f};
    v4f acc_u = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int kb = kb0 + i;
      const int s = i & 1;
      const float wsg = bf2f(sgu & 0xffffu);
      const float wsu = bf2f(sgu >> 16);
      const int noff = (kb + 2) * 4096 + lane * 16;
      const v4s ax0 = s01(x0), ax1 = s23(x0), ax2 = s01(x1), ax3 = s23(x1);
      const v4s ax4 = s01(x2), ax5 = s23(x2), ax6 = s01(x3), ax7 = s23(x3);
      if (i + 1 < 4) {
        const int nxk = x_base + (kb + 1) * 256;
        x0 = BLD(r_x, nxk + 0, 0);
        x1 = BLD(r_x, nxk + 64, 0);
        x2 = BLD(r_x, nxk + 128, 0);
        x3 = BLD(r_x, nxk + 192, 0);
        sgu = (uint32_t)BLD1(r_s13, ((kb + 1) * 16 + c) * 4, 0);
      }

      v4f pg = {0.f, 0.f, 0.f, 0.f}, pu = {0.f, 0.f, 0.f, 0.f};
      pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax0, unpack_i8x4_bf16(wg0[s].x), pg, 0, 0, 0);
      pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax1, unpack_i8x4_bf16(wg0[s].y), pg, 0, 0, 0);
      pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax2, unpack_i8x4_bf16(wg0[s].z), pg, 0, 0, 0);
      pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax3, unpack_i8x4_bf16(wg0[s].w), pg, 0, 0, 0);
      if (i + 2 < 4) wg0[s] = BLD(r_w13, noff + 0, A_W);

      pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax0, unpack_i8x4_bf16(wu0[s].x), pu, 0, 0, 0);
      pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax1, unpack_i8x4_bf16(wu0[s].y), pu, 0, 0, 0);
      pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax2, unpack_i8x4_bf16(wu0[s].z), pu, 0, 0, 0);
      pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax3, unpack_i8x4_bf16(wu0[s].w), pu, 0, 0, 0);
      if (i + 2 < 4) wu0[s] = BLD(r_w13, noff + 2048, A_W);

      pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax4, unpack_i8x4_bf16(wg1[s].x), pg, 0, 0, 0);
      pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax5, unpack_i8x4_bf16(wg1[s].y), pg, 0, 0, 0);
      pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax6, unpack_i8x4_bf16(wg1[s].z), pg, 0, 0, 0);
      pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax7, unpack_i8x4_bf16(wg1[s].w), pg, 0, 0, 0);
      if (i + 2 < 4) wg1[s] = BLD(r_w13, noff + 1024, A_W);

      pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax4, unpack_i8x4_bf16(wu1[s].x), pu, 0, 0, 0);
      pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax5, unpack_i8x4_bf16(wu1[s].y), pu, 0, 0, 0);
      pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax6, unpack_i8x4_bf16(wu1[s].z), pu, 0, 0, 0);
      pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax7, unpack_i8x4_bf16(wu1[s].w), pu, 0, 0, 0);
      if (i + 2 < 4) wu1[s] = BLD(r_w13, noff + 3072, A_W);

#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc_g[r] += pg[r] * wsg;
        acc_u[r] += pu[r] * wsu;
      }
    }

    __shared__ float red[2][8][16][16];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      red[0][wave][kg * 4 + r][c] = acc_g[r];
      red[1][wave][kg * 4 + r][c] = acc_u[r];
    }
    bar();
    if (tid < p.M * 16) {
      const int m = tid >> 4, col = tid & 15;
      float gv = 0.f, uv = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        gv += red[0][w][m][col];
        uv += red[1][w][m][col];
      }
      const float y = (gv * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(gv * 1.44269504088896340736f)))) * uv;
      p.inter[(size_t)m * OUT_STRIDE + n16 * 16 + col] = (uint16_t)f2bf(y);
    }
    return;
  }

  // Multi-tile path (MT in {2, 4, 8} for M <= 32, 64, 128; loops over 16-row tiles while reusing weights!)
  // On TP8 (NTILE_GU = 128), split MT>=4 across dim3(128, 2) = 256 WGs -> fills 256/304 CUs (2x parallelism)!
  // With PF1 on TP8 MT>=4, MT_BLK=4 processes 64 rows/pass with 0 spills and 2x fewer weight HBM reloads.
  if constexpr (TP == 8 && MT >= 2) {
    constexpr int MT_BLK = MT / 2;  // 1 pass per WG: MT=2 -> 1 tile/WG, MT=4 -> 2 tiles/WG, MT=8 -> 4 tiles/WG!
    const int mt0 = (blockIdx.y > 0) ? (MT / 2) : 0;
    if (mt0 * 16 >= p.M) return;
    __shared__ float red[2][8][16][16];
    v4i wg0, wg1, wu0, wu1;
    {
      const int off = kb0 * 4096 + lane * 16;
      wg0 = BLD(r_w13, off + 0, A_W);
      wg1 = BLD(r_w13, off + 1024, A_W);
      wu0 = BLD(r_w13, off + 2048, A_W);
      wu1 = BLD(r_w13, off + 3072, A_W);
    }
    v4f acc_g[MT_BLK], acc_u[MT_BLK];
#pragma unroll
    for (int t = 0; t < MT_BLK; t++) {
      acc_g[t] = {0.f, 0.f, 0.f, 0.f};
      acc_u[t] = {0.f, 0.f, 0.f, 0.f};
    }
#pragma clang loop unroll(disable)
    for (int i = 0; i < 4; i++) {
      const int kb = kb0 + i;
      const uint32_t sgu = (uint32_t)BLD1(r_s13, (kb * 16 + c) * 4, 0);
      const float wsg = bf2f(sgu & 0xffffu);
      const float wsu = bf2f(sgu >> 16);
      const v4i cwg0 = wg0, cwg1 = wg1, cwu0 = wu0, cwu1 = wu1;
      if (i + 1 < 4) {
        const int noff = (kb + 1) * 4096 + lane * 16;
        wg0 = BLD(r_w13, noff + 0, A_W);
        wg1 = BLD(r_w13, noff + 1024, A_W);
        wu0 = BLD(r_w13, noff + 2048, A_W);
        wu1 = BLD(r_w13, noff + 3072, A_W);
      }
      const v4s g0 = unpack_i8x4_bf16(cwg0.x), g1 = unpack_i8x4_bf16(cwg0.y);
      const v4s g2 = unpack_i8x4_bf16(cwg0.z), g3 = unpack_i8x4_bf16(cwg0.w);
      const v4s g4 = unpack_i8x4_bf16(cwg1.x), g5 = unpack_i8x4_bf16(cwg1.y);
      const v4s g6 = unpack_i8x4_bf16(cwg1.z), g7 = unpack_i8x4_bf16(cwg1.w);
      const v4s u0 = unpack_i8x4_bf16(cwu0.x), u1 = unpack_i8x4_bf16(cwu0.y);
      const v4s u2 = unpack_i8x4_bf16(cwu0.z), u3 = unpack_i8x4_bf16(cwu0.w);
      const v4s u4 = unpack_i8x4_bf16(cwu1.x), u5 = unpack_i8x4_bf16(cwu1.y);
      const v4s u6 = unpack_i8x4_bf16(cwu1.z), u7 = unpack_i8x4_bf16(cwu1.w);
#pragma unroll
      for (int t = 0; t < MT_BLK; t++) {
        const int rm = (mt0 + t) * 16 + c;
        const int rc = (rm < p.M) ? rm : 0;
        const int xk = (rc * H + kg * 8) * 2 + kb * 256;
        const v4i x0 = BLD(r_x, xk + 0, A_SC0);
        const v4i x1 = BLD(r_x, xk + 64, A_SC0);
        const v4i x2 = BLD(r_x, xk + 128, A_SC0);
        const v4i x3 = BLD(r_x, xk + 192, A_SC0);
        v4f pg = {0.f, 0.f, 0.f, 0.f}, pu = {0.f, 0.f, 0.f, 0.f};
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), g0, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), g1, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), g2, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), g3, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), g4, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), g5, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), g6, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), g7, pg, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), u0, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), u1, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), u2, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), u3, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), u4, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), u5, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), u6, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), u7, pu, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc_g[t][r] += pg[r] * wsg;
          acc_u[t][r] += pu[r] * wsu;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < MT_BLK; t++) {
      const int m_base = (mt0 + t) * 16;
      if (m_base >= p.M) break;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        red[0][wave][kg * 4 + r][c] = acc_g[t][r];
        red[1][wave][kg * 4 + r][c] = acc_u[t][r];
      }
      bar();
      if (tid < 256) {
        const int ml = tid >> 4, col = tid & 15;
        const int mg = m_base + ml;
        if (mg < p.M) {
          float gv = 0.f, uv = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) {
            gv += red[0][w][ml][col];
            uv += red[1][w][ml][col];
          }
          const float y = (gv * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(gv * 1.44269504088896340736f)))) * uv;
          p.inter[(size_t)mg * OUT_STRIDE + n16 * 16 + col] = (uint16_t)f2bf(y);
        }
      }
      if (t + 1 < MT_BLK) bar();
    }
    return;
  }
  v4i wg0[2], wg1[2], wu0[2], wu1[2];
#pragma unroll
  for (int s = 0; s < 2; s++) {
    const int off = (kb0 + s) * 4096 + lane * 16;
    wg0[s] = BLD(r_w13, off + 0, A_W);
    wg1[s] = BLD(r_w13, off + 1024, A_W);
    wu0[s] = BLD(r_w13, off + 2048, A_W);
    wu1[s] = BLD(r_w13, off + 3072, A_W);
  }
  constexpr int MT_BLK = 2;  // 2 MT-tiles (32 rows) per pass -> 0 SGPR/VGPR spills across MT=2,4,8!
  __shared__ float red[2][8][16][16];
#pragma clang loop unroll(disable)
  for (int mt0 = 0; mt0 < MT; mt0 += MT_BLK) {
    if (mt0 * 16 >= p.M) break;
    if (mt0 > 0) {
#pragma unroll
      for (int s = 0; s < 2; s++) {
        const int off = (kb0 + s) * 4096 + lane * 16;
        wg0[s] = BLD(r_w13, off + 0, A_W);
        wg1[s] = BLD(r_w13, off + 1024, A_W);
        wu0[s] = BLD(r_w13, off + 2048, A_W);
        wu1[s] = BLD(r_w13, off + 3072, A_W);
      }
    }
    v4f acc_g[MT_BLK], acc_u[MT_BLK];
#pragma unroll
    for (int t = 0; t < MT_BLK; t++) {
      acc_g[t] = {0.f, 0.f, 0.f, 0.f};
      acc_u[t] = {0.f, 0.f, 0.f, 0.f};
    }
#pragma clang loop unroll(disable)
    for (int i = 0; i < 4; i++) {
      const int kb = kb0 + i;
      const int s = i & 1;
      const uint32_t sgu = (uint32_t)BLD1(r_s13, (kb * 16 + c) * 4, 0);
      const float wsg = bf2f(sgu & 0xffffu);
      const float wsu = bf2f(sgu >> 16);
      const int noff = (kb + 2) * 4096 + lane * 16;
      const v4i cwg0 = wg0[s], cwg1 = wg1[s], cwu0 = wu0[s], cwu1 = wu1[s];
      if (i + 2 < 4) {
        wg0[s] = BLD(r_w13, noff + 0, A_W);
        wg1[s] = BLD(r_w13, noff + 1024, A_W);
        wu0[s] = BLD(r_w13, noff + 2048, A_W);
        wu1[s] = BLD(r_w13, noff + 3072, A_W);
      }
      const v4s g0 = unpack_i8x4_bf16(cwg0.x), g1 = unpack_i8x4_bf16(cwg0.y);
      const v4s g2 = unpack_i8x4_bf16(cwg0.z), g3 = unpack_i8x4_bf16(cwg0.w);
      const v4s g4 = unpack_i8x4_bf16(cwg1.x), g5 = unpack_i8x4_bf16(cwg1.y);
      const v4s g6 = unpack_i8x4_bf16(cwg1.z), g7 = unpack_i8x4_bf16(cwg1.w);
      const v4s u0 = unpack_i8x4_bf16(cwu0.x), u1 = unpack_i8x4_bf16(cwu0.y);
      const v4s u2 = unpack_i8x4_bf16(cwu0.z), u3 = unpack_i8x4_bf16(cwu0.w);
      const v4s u4 = unpack_i8x4_bf16(cwu1.x), u5 = unpack_i8x4_bf16(cwu1.y);
      const v4s u6 = unpack_i8x4_bf16(cwu1.z), u7 = unpack_i8x4_bf16(cwu1.w);
#pragma unroll
      for (int t = 0; t < MT_BLK; t++) {
        const int rm = (mt0 + t) * 16 + c;
        const int rc = (rm < p.M) ? rm : 0;
        const int xk = (rc * H + kg * 8) * 2 + kb * 256;
        const v4i x0 = BLD(r_x, xk + 0, A_SC0);
        const v4i x1 = BLD(r_x, xk + 64, A_SC0);
        const v4i x2 = BLD(r_x, xk + 128, A_SC0);
        const v4i x3 = BLD(r_x, xk + 192, A_SC0);
        v4f pg = {0.f, 0.f, 0.f, 0.f}, pu = {0.f, 0.f, 0.f, 0.f};
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), g0, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), g1, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), g2, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), g3, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), g4, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), g5, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), g6, pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), g7, pg, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), u0, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), u1, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), u2, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), u3, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), u4, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), u5, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), u6, pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), u7, pu, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc_g[t][r] += pg[r] * wsg;
          acc_u[t][r] += pu[r] * wsu;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < MT_BLK; t++) {
      const int m_base = (mt0 + t) * 16;
      if (m_base >= p.M) break;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        red[0][wave][kg * 4 + r][c] = acc_g[t][r];
        red[1][wave][kg * 4 + r][c] = acc_u[t][r];
      }
      bar();
      if (tid < 256) {
        const int ml = tid >> 4, col = tid & 15;
        const int mg = m_base + ml;
        if (mg < p.M) {
          float gv = 0.f, uv = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) {
            gv += red[0][w][ml][col];
            uv += red[1][w][ml][col];
          }
          const float y = (gv * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(gv * 1.44269504088896340736f)))) * uv;
          p.inter[(size_t)mg * OUT_STRIDE + n16 * 16 + col] = (uint16_t)f2bf(y);
        }
      }
      bar();
    }
  }
}

// ============================================================================
// 2. W8A16 Down + xGMI TP AR + Row-Sharded Zero-CrossWG-Sync Residual + RMSNorm
//    Grid: 256 + M WGs (264 for M=8, 272 for M=16), Block: 512 threads, 68 VGPRs, 7w/SIMD.
//    IN_STRIDE = INTER_STRIDE (4160) for fused path, H (4096) for standalone.
// ============================================================================
template <int IN_STRIDE, int MT>
__global__ void __launch_bounds__(512, 1) mimo_draft_down_xgpu_w8a16_kernel(Params p) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  // b = 0..255: 256 Down_proj producer WGs (PF2 + FIFO-ordered inter loads -> 64 VGPRs = 8w/SIMD!)
  if (b < NTILE) {
    const int raw_n = b;
    const int n16 = ((raw_n & 7) << 5) | (raw_n >> 3);
    const int kg = lane >> 4, c = lane & 15;
    const int kb0 = wave * DN_KB_PER_WAVE;
    unsigned ep = 0;
    if (lane == 0) ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);

    const auto r_w2  = rsrc(p.w2_pack + (size_t)n16 * NCH_DN * 2048);
    const auto r_s2  = rsrc(p.s2 + (size_t)n16 * 8 * 16 * 4);
    const auto r_int = rsrc(p.inter);
    constexpr int INT_AUX = (IN_STRIDE == I_LOC) ? A_SC0 : 0;

    if constexpr (MT == 1) {
      const int rc = (c < p.M) ? c : 0;
      const int x_base = (rc * IN_STRIDE + kg * 8) * 2;
      v4i w2_0[2], w2_1[2];
      w2_0[0] = BLD(r_w2, (kb0 + 0) * 2048 + lane * 16, A_W);
      w2_1[0] = BLD(r_w2, (kb0 + 0) * 2048 + 1024 + lane * 16, A_W);
      const v2i s2_4 = BLD2(r_s2, (wave * 16 + c) * 8, 0);
      v4i y0 = BLD(r_int, x_base + kb0 * 256 + 0, INT_AUX);
      v4i y1 = BLD(r_int, x_base + kb0 * 256 + 64, INT_AUX);
      v4i y2 = BLD(r_int, x_base + kb0 * 256 + 128, INT_AUX);
      v4i y3 = BLD(r_int, x_base + kb0 * 256 + 192, INT_AUX);
      w2_0[1] = BLD(r_w2, (kb0 + 1) * 2048 + lane * 16, A_W);
      w2_1[1] = BLD(r_w2, (kb0 + 1) * 2048 + 1024 + lane * 16, A_W);

      v4f acc_d = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < DN_KB_PER_WAVE; i++) {
        const int kb = kb0 + i, s = i & 1;
        const uint32_t s2w = (uint32_t)((i < 2) ? s2_4.x : s2_4.y);
        const float ws = bf2f((i & 1) ? (s2w >> 16) : (s2w & 0xffffu));
        const v4s ay0 = s01(y0), ay1 = s23(y0), ay2 = s01(y1), ay3 = s23(y1);
        const v4s ay4 = s01(y2), ay5 = s23(y2), ay6 = s01(y3), ay7 = s23(y3);
        if (i + 1 < DN_KB_PER_WAVE) {
          const int nik = x_base + (kb + 1) * 256;
          y0 = BLD(r_int, nik + 0, INT_AUX);
          y1 = BLD(r_int, nik + 64, INT_AUX);
          y2 = BLD(r_int, nik + 128, INT_AUX);
          y3 = BLD(r_int, nik + 192, INT_AUX);
        }
        v4f pd = {0.f, 0.f, 0.f, 0.f};
        pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay0, unpack_i8x4_bf16(w2_0[s].x), pd, 0, 0, 0);
        pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay1, unpack_i8x4_bf16(w2_0[s].y), pd, 0, 0, 0);
        pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay2, unpack_i8x4_bf16(w2_0[s].z), pd, 0, 0, 0);
        pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay3, unpack_i8x4_bf16(w2_0[s].w), pd, 0, 0, 0);
        if (i + 2 < DN_KB_PER_WAVE) w2_0[s] = BLD(r_w2, (kb + 2) * 2048 + lane * 16, A_W);
        pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay4, unpack_i8x4_bf16(w2_1[s].x), pd, 0, 0, 0);
        pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay5, unpack_i8x4_bf16(w2_1[s].y), pd, 0, 0, 0);
        pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay6, unpack_i8x4_bf16(w2_1[s].z), pd, 0, 0, 0);
        pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay7, unpack_i8x4_bf16(w2_1[s].w), pd, 0, 0, 0);
        if (i + 2 < DN_KB_PER_WAVE) w2_1[s] = BLD(r_w2, (kb + 2) * 2048 + 1024 + lane * 16, A_W);
#pragma unroll
        for (int r = 0; r < 4; r++) acc_d[r] += pd[r] * ws;
      }

      ep = __builtin_amdgcn_readfirstlane(ep);
      const int par = (int)(ep & 1u);

      __shared__ float red[8][16][16];
#pragma unroll
      for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc_d[r];
      bar();
      if (wave != 0) return;
      if (lane < p.M * 2) {
        const int r_loc = lane >> 1, h8 = lane & 1;
        v4i pk;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
          float s0 = 0.f, s1 = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) {
            s0 += red[w][r_loc][c0];
            s1 += red[w][r_loc][c1];
          }
          pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
        }
        const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_loc * H + n16 * 16 + h8 * 8) * 2;
        // Ring-order remote peers FIRST so xGMI DMA starts before local write & avoids rank-0 incast!
#pragma unroll
        for (int d = 1; d < TP; d++) {
          if (d < p.tp) {
            const int peer = (p.rank + d) % p.tp;
            __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SYS);
          }
        }
        __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[p.rank]), off, 0, A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + n16 * 64;
#pragma unroll
        for (int d = 1; d < TP; d++) {
          if (d < p.tp) {
            const int peer = (p.rank + d) % p.tp;
            __builtin_amdgcn_raw_buffer_store_b32((int)ep, rsrc(p.ipc[peer]), foff, 0, A_SYS);
          }
        }
        __builtin_amdgcn_raw_buffer_store_b32((int)ep, rsrc(p.ipc[p.rank]), foff, 0, A_SC1);
      }
      return;
    }

    // Multi-tile Down path (MT in {2, 4, 8} for M <= 32, 64, 128; uses standard PAYLOAD_BYTES + n16*4 flags!)
    const v2i s2_4 = BLD2(r_s2, (wave * 16 + c) * 8, 0);
    ep = __builtin_amdgcn_readfirstlane(ep);
    const int par = (int)(ep & 1u);
    // On TP8 (DN_KB_PER_WAVE == 2), every wave only loads 2 K-chunks of w2:
    // MT_BLK=MT (MT=2 -> 2, MT=4 -> 4, MT=8 -> 8) reads w2 ONLY ONCE per WG with 0 spills!
    constexpr int MT_BLK = (TP == 8) ? MT : 2;
    __shared__ float red[8][16][16];
#pragma clang loop unroll(disable)
    for (int mt0 = 0; mt0 < MT; mt0 += MT_BLK) {
      if (mt0 * 16 >= p.M) break;
      v4i w2_0[2], w2_1[2];
      w2_0[0] = BLD(r_w2, (kb0 + 0) * 2048 + lane * 16, A_W);
      w2_1[0] = BLD(r_w2, (kb0 + 0) * 2048 + 1024 + lane * 16, A_W);
      w2_0[1] = BLD(r_w2, (kb0 + 1) * 2048 + lane * 16, A_W);
      w2_1[1] = BLD(r_w2, (kb0 + 1) * 2048 + 1024 + lane * 16, A_W);
      v4f acc_d[MT_BLK];
#pragma unroll
      for (int t = 0; t < MT_BLK; t++) acc_d[t] = {0.f, 0.f, 0.f, 0.f};
#pragma clang loop unroll(disable)
      for (int i = 0; i < DN_KB_PER_WAVE; i++) {
        const int kb = kb0 + i, s = i & 1;
        const uint32_t s2w = (uint32_t)((i < 2) ? s2_4.x : s2_4.y);
        const float ws = bf2f((i & 1) ? (s2w >> 16) : (s2w & 0xffffu));
        const v4i cw0 = w2_0[s], cw1 = w2_1[s];
        if (i + 2 < DN_KB_PER_WAVE) {
          w2_0[s] = BLD(r_w2, (kb + 2) * 2048 + lane * 16, A_W);
          w2_1[s] = BLD(r_w2, (kb + 2) * 2048 + 1024 + lane * 16, A_W);
        }
        const v4s b0 = unpack_i8x4_bf16(cw0.x), b1 = unpack_i8x4_bf16(cw0.y);
        const v4s b2 = unpack_i8x4_bf16(cw0.z), b3 = unpack_i8x4_bf16(cw0.w);
        const v4s b4 = unpack_i8x4_bf16(cw1.x), b5 = unpack_i8x4_bf16(cw1.y);
        const v4s b6 = unpack_i8x4_bf16(cw1.z), b7 = unpack_i8x4_bf16(cw1.w);
#pragma unroll
        for (int t = 0; t < MT_BLK; t++) {
          const int rm = (mt0 + t) * 16 + c;
          const int rc = (rm < p.M) ? rm : 0;
          const int ik = (rc * IN_STRIDE + kg * 8) * 2 + kb * 256;
          const v4i y0 = BLD(r_int, ik + 0, INT_AUX);
          const v4i y1 = BLD(r_int, ik + 64, INT_AUX);
          const v4i y2 = BLD(r_int, ik + 128, INT_AUX);
          const v4i y3 = BLD(r_int, ik + 192, INT_AUX);
          v4f pd = {0.f, 0.f, 0.f, 0.f};
          pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y0), b0, pd, 0, 0, 0);
          pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y0), b1, pd, 0, 0, 0);
          pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y1), b2, pd, 0, 0, 0);
          pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y1), b3, pd, 0, 0, 0);
          pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y2), b4, pd, 0, 0, 0);
          pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y2), b5, pd, 0, 0, 0);
          pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y3), b6, pd, 0, 0, 0);
          pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y3), b7, pd, 0, 0, 0);
#pragma unroll
          for (int r = 0; r < 4; r++) acc_d[t][r] += pd[r] * ws;
        }
      }
      const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
      const int c0_dpp = (lane & 7) * 2;
#pragma unroll
      for (int t = 0; t < MT_BLK; t++) {
        const int m_base = (mt0 + t) * 16;
        if (m_base >= p.M) break;
#pragma unroll
        for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc_d[t][r];
        bar();
        if (wave < 2) {
          // 2 waves (128 lanes) in parallel: wave 0 handles rows 0..7, wave 1 handles rows 8..15!
          // 64-lane DPP-packed 128-bit ring-order xGMI peer IPC push (4x higher throughput than 1-wave 32-lane!)
          const int r_loc = wave * 8 + (lane >> 3);
          const int r_glob = m_base + r_loc;
          uint32_t pair = 0;
          if (r_glob < p.M) {
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) { s0 += red[w][r_loc][c0_dpp]; s1 += red[w][r_loc][c0_dpp + 1]; }
            pair = f2bf(s0) | (f2bf(s1) << 16);
          }
          const uint32_t p1 = __builtin_amdgcn_mov_dpp(pair, 0x0b1, 0xf, 0xf, true);
          const uint32_t p2 = __builtin_amdgcn_mov_dpp(pair, 0x04e, 0xf, 0xf, true);
          const uint32_t p3 = __builtin_amdgcn_mov_dpp(p1,   0x04e, 0xf, 0xf, true);
          if (r_glob < p.M && (lane & 3) == 0) {
            const v4i pk = {(int)pair, (int)p1, (int)p2, (int)p3};
            const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_glob * H + n16 * 16 + c0_dpp) * 2;
#pragma clang loop unroll(disable)
            for (int d = 1; d < p.tp; d++) {
              const int peer = (p.rank + d) % p.tp;
              BST4(pk, rsrc(p.ipc[peer]), off, A_SYS);
            }
            BST4(pk, r_loc_ipc, off, A_SC1);
          }
        }
        if (t + 1 < MT_BLK || mt0 + MT_BLK < MT) bar();
      }
    }
    if (wave < 2) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      // For M > 16, payload occupies [0..M*8192), which can overlap FAST16_FLAG_OFF (262144 for M>32).
      // Use PAYLOAD_BYTES + n16 * 4 (standard mimo_xgpu_o flag region)!
      const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + PAYLOAD_BYTES + n16 * 4;
      const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
#pragma clang loop unroll(disable)
      for (int d = 1; d < p.tp; d++) {
        const int peer = (p.rank + d) % p.tp;
        __builtin_amdgcn_raw_buffer_store_b32((int)ep, rsrc(p.ipc[peer]), foff, 0, A_SYS);
      }
      __builtin_amdgcn_raw_buffer_store_b32((int)ep, r_loc_ipc, foff, 0, A_SC1);
    }
    return;
  }

  // b = 256..256+N_RED-1: RowPar Reducer WGs (1 WG = 512 threads = 1 entire row of 4096 cols, zero-barrier per-tile IPC poll!)
  // For M <= 16: N_RED = M (1 WG per row, grid = 256+M <= 272 <= 304 CUs).
  // For M > 16: N_RED = 32 (each WG handles rows r = rid, rid+32, ...; grid = 288 <= 304 CUs -> 100% resident!).
  const int rid = b - NTILE;
  const int n_red = (MT == 1) ? p.M : 32;
  __shared__ unsigned s_ep;
  __shared__ float sm_ss[8];
  if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);

  const int gcol = tid * 8;
  const bool do_norm = (p.gamma != nullptr && p.norm_out != nullptr);
  const v4i gam_pk = do_norm ? *reinterpret_cast<const v4i*>(p.gamma + gcol) : (v4i){0, 0, 0, 0};
  v4i res_pk0 = {0, 0, 0, 0};
  if (rid < p.M) res_pk0 = *reinterpret_cast<const v4i*>(p.resid + (size_t)rid * H + gcol);
  bar();

  const unsigned ep = s_ep;
  const int par = (int)(ep & 1u);
  const auto r_loc = rsrc(p.ipc[p.rank]);
  const int my_tl = tid >> 1;
  const int flag_off_tile = (MT == 1) ? (FAST16_FLAG_OFF + my_tl * 64) : (PAYLOAD_BYTES + my_tl * 4);

  // Zero-barrier per-tile per-peer IPC poll (each thread polls ONLY its own tile `my_tl`!).
  // Gentle s_sleep(1) prevents MALL/L2 poll storms from stealing HBM bandwidth from producers!
  if constexpr (MT == 1) {
    float s0[4], s1[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] = bf2f((uint32_t)res_pk0[i] & 0xffffu);
      s1[i] = bf2f((uint32_t)res_pk0[i] >> 16);
    }
    // 1) Wait & accumulate local rank FIRST (hides local load+add behind xGMI RTT!)
    {
      const int foff0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + flag_off_tile;
      if ((tid & 1) == 0) {
        unsigned f0 = (unsigned)BLD1(r_loc, foff0, A_SC1);
        for (int spin = 0; f0 != ep; spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); break; }
          __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f0 = (unsigned)BLD1(r_loc, foff0, A_SC1);
        }
      }
      __builtin_amdgcn_wave_barrier();
      const int off0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + (rid * H + gcol) * 2;
      const v4i pk0 = BLD(r_loc, off0, A_SC1);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        s0[i] += bf2f((uint32_t)pk0[i] & 0xffffu);
        s1[i] += bf2f((uint32_t)pk0[i] >> 16);
      }
    }
    // 2) Poll all remote peers' flags first (even lanes only -> 2x less MALL poll traffic), then pipeline remote payload loads!
    if ((tid & 1) == 0) {
#pragma clang loop unroll(disable)
      for (int d = 1; d < p.tp; d++) {
        const int src = (p.rank + d) % p.tp;
        const int foff = par * SLOT_BYTES + src * PEER_STRIDE + flag_off_tile;
        unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); break; }
          __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_loc, foff, A_SYS);
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
    v4i pk_rem[TP - 1];
#pragma unroll
    for (int d = 1; d < TP; d++) {
      if (d < p.tp) {
        const int src = (p.rank + d) % p.tp;
        const int off = par * SLOT_BYTES + src * PEER_STRIDE + (rid * H + gcol) * 2;
        pk_rem[d - 1] = BLD(r_loc, off, A_SYS);
      }
    }
#pragma unroll
    for (int d = 1; d < TP; d++) {
      if (d < p.tp) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          s0[i] += bf2f((uint32_t)pk_rem[d - 1][i] & 0xffffu);
          s1[i] += bf2f((uint32_t)pk_rem[d - 1][i] >> 16);
        }
      }
    }
    v4i out_res;
    if (do_norm) {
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
      *reinterpret_cast<v4i*>(p.res_out + (size_t)rid * H + gcol) = out_res;
      bar();

      const float tot = (sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3])
                      + (sm_ss[4] + sm_ss[5] + sm_ss[6] + sm_ss[7]);
      const float ir = rsqrtf(tot / (float)H + p.eps);
      v4i out_n;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t nb0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
        const uint32_t nb1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
        out_n[i] = (int)(nb0 | (nb1 << 16));
      }
      *reinterpret_cast<v4i*>(p.norm_out + (size_t)rid * H + gcol) = out_n;
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        out_res[i] = (int)(f2bf(s0[i]) | (f2bf(s1[i]) << 16));
      }
      *reinterpret_cast<v4i*>(p.res_out + (size_t)rid * H + gcol) = out_res;
    }
    if (tid == 0) {
      if (inc_ret_llc(p.ctl + 16) + 1u == (unsigned)p.M) {
        store_llc(p.ctl + 16, 0u);
        store_llc(p.ctl + 0, ep + 1u);
      }
    }
    return;
  }

  // Multi-row reducer (M > 16): wait once for all TP peers on my_tl, then loop over assigned rows!
  if ((tid & 1) == 0) {
#pragma clang loop unroll(disable)
    for (int d = 0; d < p.tp; d++) {
      const int src = (p.rank + d) % p.tp;
      const int foff = par * SLOT_BYTES + src * PEER_STRIDE + flag_off_tile;
      unsigned f = (d == 0) ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) {
          trip(p, __LINE__);
          break;
        }
        __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (d == 0) ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
      }
    }
  }
  __builtin_amdgcn_wave_barrier();
#pragma clang loop unroll(disable)
  for (int row = rid; row < p.M; row += n_red) {
    const v4i res_pk = (row == rid) ? res_pk0 : *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
    float s0[4], s1[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
      s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
    }
#pragma clang loop unroll(disable)
    for (int src = 0; src < p.tp; src++) {
      const int off = par * SLOT_BYTES + src * PEER_STRIDE + (row * H + gcol) * 2;
      const v4i pk = (src == p.rank) ? BLD(r_loc, off, A_SC1) : BLD(r_loc, off, A_SYS);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        s0[i] += bf2f((uint32_t)pk[i] & 0xffffu);
        s1[i] += bf2f((uint32_t)pk[i] >> 16);
      }
    }
    v4i out_res;
    if (do_norm) {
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
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t nb0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
        const uint32_t nb1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
        out_n[i] = (int)(nb0 | (nb1 << 16));
      }
      *reinterpret_cast<v4i*>(p.norm_out + (size_t)row * H + gcol) = out_n;
      bar();
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        out_res[i] = (int)(f2bf(s0[i]) | (f2bf(s1[i]) << 16));
      }
      *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;
    }
  }
  if (tid == 0) {
    if (inc_ret_llc(p.ctl + 16) + 1u == (unsigned)n_red) {
      store_llc(p.ctl + 16, 0u);
      store_llc(p.ctl + 0, ep + 1u);
    }
  }
}

// ============================================================================
// 3. 1-Launch Persistent W8A16 Draft SwiGLU MLP + xGMI TP AR + Residual + RMSNorm
//    for 1 <= M <= 16 (Grid = 256 + M <= 272 <= 304 CUs: 100% 1-wave resident!).
//
//    Key optimizations:
//      1. PF1 1-deep weight prefetch + contiguous LDS-staged activation loads (2x b128 for M<=8,
//         4x b128 for M<=16, 17-vec4 bank-conflict-free row stride) -> eliminates 8192B 4-way L1
//         set-aliasing on `x`, cuts MALL activation transactions 2x for M<=8, keeps VGPRs at ~90 (0 spills!).
//      2. Zero-epilogue-barrier 64-lane/wave DPP-packed 128-bit A_SC1 stores into K128-packed
//         double-buffered `inter_par[32][M_CAP][128]` (stays hot in 256MB LLC/MALL; 100% coherent
//         across all 8 XCDs without expensive `buffer_inv sc1` L2 flushes!).
//      3. 8-chunk XCD-aligned self-resetting LLC sync (`rdy_inter[0..15]*16` parity counters,
//         `rdy_inter[16..23]*16` epoch-tagged ready flags): each XCD produces 1 exact 512-col chunk
//         (32 tiles), waves N_EPI_WAVES..7 immediately prefetch Phase 2 w2_pack + s2 while waves
//         0..N_EPI_WAVES-1 finish Phase 1 epilogue, and each Phase 2 wave `w` waits ONLY on chunk `w`!
//      4. 4x faster 64-lane DPP-packed 128-bit ring-order xGMI peer IPC push + 64B-isolated FAST16 flags.
//      5. RowPar Reducer WGs (b = 256..256+M-1) pre-load `resid` + optional `gamma` at t=0,
//         sleep gently on Phase 1 chunk completion before polling per-tile IPC flags, compute TP AR
//         + residual (+ optional RMSNorm), and advance `ctl[0]` via `store_llc` (zero buffer_wbl2!).
// ============================================================================
template <int M_CAP, bool DO_NORM>
__global__ void __launch_bounds__(512, 1) mimo_draft_mlp_1launch_w8a16_kernel(Params p) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  if (b < NTILE) {
    const int n16 = ((b & 7) << 5) | (b >> 3);  // XCD-balanced N-tile swizzle for Phase 2 (0..255)
    const int my_chunk = b & 7;
    constexpr int GU_SHIFT = (NTILE_GU == 128) ? 4 : 5;
    constexpr int GU_TILES_PER_CHUNK = NTILE_GU / 8;  // 32 (TP4) or 16 (TP8)
    const int n16_gu = ((b & 7) << GU_SHIFT) | (b >> 3);
    const int kg = lane >> 4, c = lane & 15;
    const int kb0 = wave * 4;
    const int rc = (c < p.M) ? c : 0;
    const int lr = lane >> 4, lk = lane & 15;
    constexpr int LDS_ROW_U4 = 17;               // 17 * 16B = 272B (odd -> zero LDS bank conflicts)
    constexpr int N_EPI_WAVES = (M_CAP <= 8) ? 1 : 2;
    constexpr int N_BLD = M_CAP / 4;             // 2 for M<=8, 4 for M<=16

    __shared__ float red[2][8][M_CAP][16];
    __shared__ float red2[8][M_CAP][16];
    __shared__ v4i sx[8][M_CAP][LDS_ROW_U4];
    __shared__ unsigned s_ep;
    if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);

    // ======================== PHASE 1: Gate + Up (W8A16 PF1 + LDS-staged x) ========================
    if (b < NTILE_GU) {
      const auto r_w13 = rsrc(p.w13_pack + (size_t)n16_gu * NCH * 4096);
      const auto r_s13 = rsrc(p.s13 + (size_t)n16_gu * NCH * 16);
      const auto r_x   = rsrc(p.x);

      v4i wg0, wu0, wg1, wu1;
      v4i xb[N_BLD];
      uint32_t sgu;
      if constexpr (M_CAP > 8) {
        // For M_CAP=16 (4x b128 x loads), issue fast L1/L2 x loads before HBM weights for clean FIFO ordering
#pragma unroll
        for (int q = 0; q < N_BLD; q++) {
          const int r = q * 4 + lr;
          xb[q] = BLD(r_x, (((r < p.M) ? r : 0) * H + kb0 * 128 + lk * 8) * 2, 0);
        }
        sgu = (uint32_t)BLD1(r_s13, (kb0 * 16 + c) * 4, 0);
        wg0 = BLD(r_w13, kb0 * 4096 + lane * 16 + 0, A_W);
        wu0 = BLD(r_w13, kb0 * 4096 + lane * 16 + 2048, A_W);
        wg1 = BLD(r_w13, kb0 * 4096 + lane * 16 + 1024, A_W);
        wu1 = BLD(r_w13, kb0 * 4096 + lane * 16 + 3072, A_W);
      } else {
        wg0 = BLD(r_w13, kb0 * 4096 + lane * 16 + 0, A_W);
        wu0 = BLD(r_w13, kb0 * 4096 + lane * 16 + 2048, A_W);
        wg1 = BLD(r_w13, kb0 * 4096 + lane * 16 + 1024, A_W);
        wu1 = BLD(r_w13, kb0 * 4096 + lane * 16 + 3072, A_W);
#pragma unroll
        for (int q = 0; q < N_BLD; q++) {
          const int r = q * 4 + lr;
          xb[q] = BLD(r_x, (((r < p.M) ? r : 0) * H + kb0 * 128 + lk * 8) * 2, 0);
        }
        sgu = (uint32_t)BLD1(r_s13, (kb0 * 16 + c) * 4, 0);
      }

      v4f acc_g = {0.f, 0.f, 0.f, 0.f};
      v4f acc_u = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int kb = kb0 + i;
        const float wsg = bf2f(sgu & 0xffffu);
        const float wsu = bf2f(sgu >> 16);
        const int noff = (kb + 1) * 4096 + lane * 16;
        const bool do_nxt = (i + 1 < 4);

#pragma unroll
        for (int q = 0; q < N_BLD; q++) sx[wave][q * 4 + lr][lk] = xb[q];
        __builtin_amdgcn_wave_barrier();

        const v4i x0 = sx[wave][rc][kg + 0];
        const v4i x1 = sx[wave][rc][kg + 4];
        const v4i x2 = sx[wave][rc][kg + 8];
        const v4i x3 = sx[wave][rc][kg + 12];

        if (do_nxt) {
#pragma unroll
          for (int q = 0; q < N_BLD; q++) {
            const int r = q * 4 + lr;
            xb[q] = BLD(r_x, (((r < p.M) ? r : 0) * H + (kb + 1) * 128 + lk * 8) * 2, 0);
          }
          sgu = (uint32_t)BLD1(r_s13, ((kb + 1) * 16 + c) * 4, 0);
        }
        if constexpr (M_CAP > 8) __builtin_amdgcn_sched_barrier(0);

        const v4s ax0 = s01(x0), ax1 = s23(x0), ax2 = s01(x1), ax3 = s23(x1);
        const v4s ax4 = s01(x2), ax5 = s23(x2), ax6 = s01(x3), ax7 = s23(x3);
        v4f pg = {0.f, 0.f, 0.f, 0.f}, pu = {0.f, 0.f, 0.f, 0.f};
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax0, unpack_i8x4_bf16(wg0.x), pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax1, unpack_i8x4_bf16(wg0.y), pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax2, unpack_i8x4_bf16(wg0.z), pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax3, unpack_i8x4_bf16(wg0.w), pg, 0, 0, 0);
        if (do_nxt) wg0 = BLD(r_w13, noff + 0, A_W);

        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax0, unpack_i8x4_bf16(wu0.x), pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax1, unpack_i8x4_bf16(wu0.y), pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax2, unpack_i8x4_bf16(wu0.z), pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax3, unpack_i8x4_bf16(wu0.w), pu, 0, 0, 0);
        if (do_nxt) wu0 = BLD(r_w13, noff + 2048, A_W);

        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax4, unpack_i8x4_bf16(wg1.x), pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax5, unpack_i8x4_bf16(wg1.y), pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax6, unpack_i8x4_bf16(wg1.z), pg, 0, 0, 0);
        pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax7, unpack_i8x4_bf16(wg1.w), pg, 0, 0, 0);
        if (do_nxt) wg1 = BLD(r_w13, noff + 1024, A_W);

        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax4, unpack_i8x4_bf16(wu1.x), pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax5, unpack_i8x4_bf16(wu1.y), pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax6, unpack_i8x4_bf16(wu1.z), pu, 0, 0, 0);
        pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ax7, unpack_i8x4_bf16(wu1.w), pu, 0, 0, 0);
        if (do_nxt) wu1 = BLD(r_w13, noff + 3072, A_W);

#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc_g[r] += pg[r] * wsg;
          acc_u[r] += pu[r] * wsu;
        }
      }

      if (kg * 4 < M_CAP) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          red[0][wave][kg * 4 + r][c] = acc_g[r];
          red[1][wave][kg * 4 + r][c] = acc_u[r];
        }
      }
      bar();
    } else {
      bar();
    }

    const unsigned ep = s_ep;
    const int par = (int)(ep & 1u);
    // Double-buffered K128-packed inter: [2][NCH=32][M_CAP][128] bf16 (max 256 KB << 1.06 MB inter scratch)
    uint16_t* inter_par = p.inter + (size_t)par * 16 * INTER_STRIDE;
    const auto r_int = rsrc(inter_par);

    // Zero-epilogue-barrier Phase 1 epilogue:
    // Waves 0..N_EPI_WAVES-1 reduce SiLU*up -> DPP-pack -> 128-bit A_SC1 stores -> 8-chunk LLC atomic!
    // Waves N_EPI_WAVES..7 immediately skip to Phase 2 w2_pack + s2 HBM prefetch with zero stall!
    if (b < NTILE_GU && wave < N_EPI_WAVES) {
      const int m = wave * 8 + (lane >> 3);
      const int c0 = (lane & 7) * 2;
      uint32_t pair = 0;
      if (m < p.M) {
        float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
          g0 += red[0][w][m][c0];     u0 += red[1][w][m][c0];
          g1 += red[0][w][m][c0 + 1]; u1 += red[1][w][m][c0 + 1];
        }
        const float y0 = (g0 * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(g0 * 1.44269504088896340736f)))) * u0;
        const float y1 = (g1 * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(g1 * 1.44269504088896340736f)))) * u1;
        pair = f2bf(y0) | (f2bf(y1) << 16);
      }
      const uint32_t p1 = __builtin_amdgcn_mov_dpp(pair, 0x0b1, 0xf, 0xf, true);
      const uint32_t p2 = __builtin_amdgcn_mov_dpp(pair, 0x04e, 0xf, 0xf, true);
      const uint32_t p3 = __builtin_amdgcn_mov_dpp(p1,   0x04e, 0xf, 0xf, true);
      if (m < p.M && (lane & 3) == 0) {
        const v4i pk = {(int)pair, (int)p1, (int)p2, (int)p3};
        const int kb_out = n16_gu >> 3;
        const int c_in_128 = (n16_gu & 7) * 16 + c0;
        BST4(pk, r_int, ((kb_out * M_CAP + m) * 128 + c_in_128) * 2, A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        // 8 XCD-aligned self-resetting chunk counters (64B padded): [0..7]=par0, [8..15]=par1, [16..23]=ready flags
        unsigned* cnt_ptr = p.rdy_inter + (par * 8 + my_chunk) * 16;
        if (inc_ret_llc(cnt_ptr) + 1u == (unsigned)(GU_TILES_PER_CHUNK * N_EPI_WAVES)) {
          store_llc(cnt_ptr, 0u);
          store_llc(p.rdy_inter + (16 + my_chunk) * 16, ep);
        }
      }
    }

    // ======================== PHASE 2: Down_proj W8A16 (PF1 + LDS-staged inter) ========================
    const auto r_w2 = rsrc(p.w2_pack + (size_t)n16 * NCH_DN * 2048);
    const auto r_s2 = rsrc(p.s2 + (size_t)n16 * 8 * 16 * 4);
    const int kb0_dn = wave * DN_KB_PER_WAVE;
    v4i w2_0 = BLD(r_w2, (kb0_dn + 0) * 2048 + lane * 16, A_W);
    v4i w2_1 = BLD(r_w2, (kb0_dn + 0) * 2048 + 1024 + lane * 16, A_W);
    const v2i s2_4 = BLD2(r_s2, (wave * 16 + c) * 8, 0);

    // Each wave waits ONLY on its own 512-col chunk `wave` (no WG bar() before Phase 2!)
    if (lane == 0) {
      const unsigned* fptr = p.rdy_inter + (16 + wave) * 16;
#pragma clang loop unroll(disable)
      for (int spin = 0; load_llc(fptr) != ep; spin++) {
        if (spin > (1 << 22)) { trip(p, __LINE__); break; }
        __builtin_amdgcn_s_sleep(1);
      }
    }
    __builtin_amdgcn_wave_barrier();

    v4i yb[N_BLD];
#pragma unroll
    for (int q = 0; q < N_BLD; q++) {
      const int r = q * 4 + lr;
      yb[q] = BLD(r_int, ((kb0_dn * M_CAP + ((r < p.M) ? r : 0)) * 128 + lk * 8) * 2, A_SC1);
    }

    v4f acc_d = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < DN_KB_PER_WAVE; i++) {
      const int kb = kb0_dn + i;
      const bool do_nxt = (i + 1 < DN_KB_PER_WAVE);
      const uint32_t s2w = (uint32_t)((i < 2) ? s2_4.x : s2_4.y);
      const float ws = bf2f((i & 1) ? (s2w >> 16) : (s2w & 0xffffu));

#pragma unroll
      for (int q = 0; q < N_BLD; q++) sx[wave][q * 4 + lr][lk] = yb[q];
      __builtin_amdgcn_wave_barrier();

      const v4i y0 = sx[wave][rc][kg + 0];
      const v4i y1 = sx[wave][rc][kg + 4];
      const v4i y2 = sx[wave][rc][kg + 8];
      const v4i y3 = sx[wave][rc][kg + 12];

      if (do_nxt) {
#pragma unroll
        for (int q = 0; q < N_BLD; q++) {
          const int r = q * 4 + lr;
          yb[q] = BLD(r_int, (((kb + 1) * M_CAP + ((r < p.M) ? r : 0)) * 128 + lk * 8) * 2, A_SC1);
        }
      }
      if constexpr (M_CAP > 8) __builtin_amdgcn_sched_barrier(0);
      const v4s ay0 = s01(y0), ay1 = s23(y0), ay2 = s01(y1), ay3 = s23(y1);
      const v4s ay4 = s01(y2), ay5 = s23(y2), ay6 = s01(y3), ay7 = s23(y3);
      v4f pd = {0.f, 0.f, 0.f, 0.f};
      pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay0, unpack_i8x4_bf16(w2_0.x), pd, 0, 0, 0);
      pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay1, unpack_i8x4_bf16(w2_0.y), pd, 0, 0, 0);
      pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay2, unpack_i8x4_bf16(w2_0.z), pd, 0, 0, 0);
      pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay3, unpack_i8x4_bf16(w2_0.w), pd, 0, 0, 0);
      if (do_nxt) w2_0 = BLD(r_w2, (kb + 1) * 2048 + lane * 16, A_W);

      pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay4, unpack_i8x4_bf16(w2_1.x), pd, 0, 0, 0);
      pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay5, unpack_i8x4_bf16(w2_1.y), pd, 0, 0, 0);
      pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay6, unpack_i8x4_bf16(w2_1.z), pd, 0, 0, 0);
      pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ay7, unpack_i8x4_bf16(w2_1.w), pd, 0, 0, 0);
      if (do_nxt) w2_1 = BLD(r_w2, (kb + 1) * 2048 + 1024 + lane * 16, A_W);

#pragma unroll
      for (int r = 0; r < 4; r++) acc_d[r] += pd[r] * ws;
    }

    if (kg * 4 < M_CAP) {
#pragma unroll
      for (int r = 0; r < 4; r++) red2[wave][kg * 4 + r][c] = acc_d[r];
    }
    bar();
    if (wave != 0) return;

    // 64-lane DPP-packed 128-bit ring-order xGMI peer IPC push
    const int c0 = (lane & 7) * 2;
    const auto r_loc_ipc = rsrc(p.ipc[p.rank]);
#pragma unroll
    for (int pass = 0; pass < N_EPI_WAVES; pass++) {
      const int r_loc = pass * 8 + (lane >> 3);
      uint32_t pair = 0;
      if (r_loc < p.M) {
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
          s0 += red2[w][r_loc][c0];
          s1 += red2[w][r_loc][c0 + 1];
        }
        pair = f2bf(s0) | (f2bf(s1) << 16);
      }
      const uint32_t p1 = __builtin_amdgcn_mov_dpp(pair, 0x0b1, 0xf, 0xf, true);
      const uint32_t p2 = __builtin_amdgcn_mov_dpp(pair, 0x04e, 0xf, 0xf, true);
      const uint32_t p3 = __builtin_amdgcn_mov_dpp(p1,   0x04e, 0xf, 0xf, true);
      if (r_loc < p.M && (lane & 3) == 0) {
        const v4i pk = {(int)pair, (int)p1, (int)p2, (int)p3};
        const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_loc * H + n16 * 16 + c0) * 2;
#pragma clang loop unroll(disable)
        for (int d = 1; d < p.tp; d++) {
          const int peer = (p.rank + d) % p.tp;
          BST4(pk, rsrc(p.ipc[peer]), off, A_SYS);
        }
        BST4(pk, r_loc_ipc, off, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) {
      const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + n16 * 64;
#pragma clang loop unroll(disable)
      for (int d = 1; d < p.tp; d++) {
        const int peer = (p.rank + d) % p.tp;
        BST1((int)ep, rsrc(p.ipc[peer]), foff, A_SYS);
      }
      BST1((int)ep, r_loc_ipc, foff, A_SC1);
    }
    return;
  }

  // ======================== RowPar Reducer WGs (b = 256..256+M-1) ========================
  const int rid = b - NTILE;
  __shared__ unsigned s_ep;
  __shared__ float sm_ss[8];
  if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);

  const int gcol = tid * 8;
  v4i gam_pk = {0, 0, 0, 0};
  if constexpr (DO_NORM) gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
  const v4i res_pk0 = *reinterpret_cast<const v4i*>(p.resid + (size_t)rid * H + gcol);
  bar();

  const unsigned ep = s_ep;
  const int par = (int)(ep & 1u);
  // Sleep on 1 scalar thread until Phase 1 finishes its chunk so reducer WGs generate ZERO
  // LLC/MALL polling traffic during Phase 1!
  if (tid == 0) {
    const unsigned* p1_fptr = p.rdy_inter + (16 + (rid & 7)) * 16;
#pragma clang loop unroll(disable)
    for (int spin = 0; load_llc(p1_fptr) != ep; spin++) {
      if (spin > (1 << 22)) { trip(p, __LINE__); break; }
      __builtin_amdgcn_s_sleep(8);
    }
  }
  bar();

  const auto r_loc = rsrc(p.ipc[p.rank]);
  const int my_tl = tid >> 1;
  const int flag_off_tile = FAST16_FLAG_OFF + my_tl * 64;

  float s0[4], s1[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    s0[i] = bf2f((uint32_t)res_pk0[i] & 0xffffu);
    s1[i] = bf2f((uint32_t)res_pk0[i] >> 16);
  }
  // 1) Wait & accumulate local rank FIRST (hides local load+add behind xGMI RTT!)
  {
    const int foff0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + flag_off_tile;
    if ((tid & 1) == 0) {
#pragma clang loop unroll(disable)
      for (int spin = 0; ; spin++) {
        unsigned f0;
        asm volatile("buffer_load_dword %0, %1, %2, 0 offen sc1\n\ts_waitcnt vmcnt(0)"
                     : "=v"(f0) : "v"(foff0), "s"(r_loc) : "memory");
        if (f0 == ep) break;
        if (spin > (1 << 22)) { trip(p, __LINE__); break; }
        __builtin_amdgcn_s_sleep(1);
      }
    }
    __builtin_amdgcn_wave_barrier();
    const int off0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + (rid * H + gcol) * 2;
    const v4i pk0 = BLD(r_loc, off0, A_SC1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] += bf2f((uint32_t)pk0[i] & 0xffffu);
      s1[i] += bf2f((uint32_t)pk0[i] >> 16);
    }
  }
  // 2) Poll all remote peers' flags first (even lanes only -> 2x less MALL poll traffic), then stream remote payloads back-to-back
  //    (non-unrolled peer loops keep VGPRs <= 98 across both TP4 and TP8 with 0 spills!)
  if ((tid & 1) == 0) {
#pragma clang loop unroll(disable)
    for (int d = 1; d < p.tp; d++) {
      const int src = (p.rank + d) % p.tp;
      const int foff = par * SLOT_BYTES + src * PEER_STRIDE + flag_off_tile;
#pragma clang loop unroll(disable)
      for (int spin = 0; ; spin++) {
        unsigned f;
        asm volatile("buffer_load_dword %0, %1, %2, 0 offen sc0 sc1\n\ts_waitcnt vmcnt(0)"
                     : "=v"(f) : "v"(foff), "s"(r_loc) : "memory");
        if (f == ep) break;
        if (spin > (1 << 22)) { trip(p, __LINE__); break; }
        __builtin_amdgcn_s_sleep(1);
      }
    }
  }
  __builtin_amdgcn_wave_barrier();
#pragma clang loop unroll(disable)
  for (int d = 1; d < p.tp; d++) {
    const int src = (p.rank + d) % p.tp;
    const int off = par * SLOT_BYTES + src * PEER_STRIDE + (rid * H + gcol) * 2;
    const v4i pk = BLD(r_loc, off, A_SYS);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] += bf2f((uint32_t)pk[i] & 0xffffu);
      s1[i] += bf2f((uint32_t)pk[i] >> 16);
    }
  }

  v4i out_res;
  if constexpr (DO_NORM) {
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
    *reinterpret_cast<v4i*>(p.res_out + (size_t)rid * H + gcol) = out_res;
    bar();

    const float tot = (sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3])
                    + (sm_ss[4] + sm_ss[5] + sm_ss[6] + sm_ss[7]);
    const float ir = rsqrtf(tot / (float)H + p.eps);
    v4i out_n;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t nb0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
      const uint32_t nb1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
      out_n[i] = (int)(nb0 | (nb1 << 16));
    }
    *reinterpret_cast<v4i*>(p.norm_out + (size_t)rid * H + gcol) = out_n;
  } else {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      out_res[i] = (int)(f2bf(s0[i]) | (f2bf(s1[i]) << 16));
    }
    *reinterpret_cast<v4i*>(p.res_out + (size_t)rid * H + gcol) = out_res;
  }
  if (tid == 0) {
    // Advance shared xgpu_o ctl[0] epoch only after all M reducers finish (zero-wbl2 LLC barrier)
    if (inc_ret_llc(p.ctl + 16) + 1u == (unsigned)p.M) {
      store_llc(p.ctl + 16, 0u);
      store_llc(p.ctl + 0, ep + 1u);
    }
  }
}

// ============================================================================
// 4. High-Batch TP8 W8A8 (INT8xINT8 v_mfma_i32_16x16x32_i8) Draft MLP + RS-AG
//    for M = 129..512 (bs = 32..64, TP8 only; templated so TP4 never instantiates):
//      Stage 0: Quantize x [M, 4096] BF16 -> blk128 INT8 p.xq / p.xs
//      Stage 1: 2D Tiled W8A8 Gate+Up + SiLU*Up + Fused blk128 INT8 quant -> p.aq / p.as!
//      Stage 2: 2D Tiled W8A8 Down_proj + Direct 1-peer RS INT8 blk16 push to owner rank!
//      Stage 3: TP8 RS-AG Reducer + Residual + Optional RMSNorm + zero-wbl2 LLC ctl[5] advance!
// ============================================================================
template <int TP_T>
__global__ void __launch_bounds__(256, 4) mimo_draft_hi_quant_x_kernel(Params p) {
  const int tid = threadIdx.x;
  const int grp = tid >> 4;   // 0..15 (16 blk128s per WG)
  const int c8 = tid & 15;    // 0..15 (8 bf16s = 16B per lane)
  const int total_blks = p.M * NCH;
  const int blk_id = blockIdx.x * 16 + grp;
  if (blk_id >= total_blks) return;

  const int row = blk_id / NCH;
  const int kb = blk_id - row * NCH;
  const v4i xv = BLD(rsrc(p.x), (row * H + kb * 128 + c8 * 8) * 2, 0);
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
  __builtin_amdgcn_raw_buffer_store_b64((v2i){p0, p1}, rsrc(p.xq), row * H + kb * 128 + c8 * 8, 0, A_SC1);
  if (c8 == 0) {
    __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rsrc(p.xs), (row * NCH + kb) * 4, 0, A_SC1);
  }
}

// Stage 1: 8-Wave (512T) 2D Tiled W8A8 Gate+Up + SiLU*Up + Fused blk128 INT8 Quant (TP8, I_LOC=2048)
// Wave layout: 2x4 (wm = wave >> 2 in 0..1, wn = wave & 3 in 0..3):
//   - Each WG computes [MB rows x 128 cols (8 N-tiles = 1 exact blk128!)]
//   - Each wave computes ONLY 2 N-tiles (NW_T = 2 -> 32 cols/wave) x (MB/2 rows):
//     * MB=64: wm covers 32 rows (MT_W=2), wn covers 2 N-tiles -> Grid = (16, M/64) = 64..128 WGs, 2x fewer weight HBM loads!
//     * MB=32: wm covers 16 rows (MT_W=1), wn covers 2 N-tiles -> Grid = (16, M/32) = 128..256 WGs, 2x occupancy!
//   - 4x fewer weight loads/wave -> fits comfortably in ~88 VGPRs (0 spills!), 2 WGs/CU, and saturates MFMA!
template <int MB>
__global__ void __launch_bounds__(512, 2) mimo_draft_hi_gu_silu_w8a8_kernel(Params p) {
  static_assert(MB == 32 || MB == 64, "MB must be 32 or 64");
  constexpr int MW = MB / 2;         // 16 (MB=32) or 32 (MB=64)
  constexpr int MT_W = MW / 16;      // 1 (MB=32) or 2 (MB=64)
  constexpr int NW_T = 2;            // 2 N-tiles (32 cols) per wave x 4 wn = 128 cols/WG = 1 exact blk128!
  constexpr int NB_N16 = 8;          // 128 cols/WG

  __shared__ union {
    struct {
      int8_t xq[2][MB][136];
      float xs[2][MB];
    } k;
    float y[MB][132];                // [MB, 128] fp32 SiLU*Up for exact blk128 INT8 quant!
  } sm;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int wm = wave >> 2, wn = wave & 3;
  const int kg = lane >> 4, c = lane & 15;

  const int raw_n = blockIdx.x;      // 0..15
  const int n_blk = ((raw_n & 7) << 1) | (raw_n >> 3);
  const int mb = blockIdx.y;
  const int n16_base = n_blk * NB_N16 + wn * NW_T;
  const int m0 = mb * MB;
  if (m0 >= p.M) return;
  const int m_rem = min(MB, p.M - m0);

  const auto rxq = rsrc(p.xq);
  const auto rxs = rsrc(p.xs);

  __amdgpu_buffer_rsrc_t rw[NW_T];
  const uint32_t* s13_p[NW_T];
#pragma unroll
  for (int nt = 0; nt < NW_T; nt++) {
    rw[nt] = rsrc(p.w13_pack + (size_t)(n16_base + nt) * NCH * 4096);
    s13_p[nt] = p.s13 + (size_t)(n16_base + nt) * NCH * 16;
  }

  v4f acc_g[MT_W][NW_T], acc_u[MT_W][NW_T];
#pragma unroll
  for (int m = 0; m < MT_W; m++) {
#pragma unroll
    for (int nt = 0; nt < NW_T; nt++) {
      acc_g[m][nt] = (v4f){0.f, 0.f, 0.f, 0.f};
      acc_u[m][nt] = (v4f){0.f, 0.f, 0.f, 0.f};
    }
  }

  // 512 threads = 64 rows x 8 lanes (16B each = 128B/row) -> 1 single b128 load per thread for MB=64!
  const int ld_r = tid >> 3;          // 0..63
  const int ld_c16 = (tid & 7) * 16;  // 0, 16, ..., 112
  {
    if (ld_r < MB) {
      const v4i x0 = (ld_r < m_rem) ? BLD(rxq, (m0 + ld_r) * H + ld_c16, 0) : (v4i){0, 0, 0, 0};
      *reinterpret_cast<v4i*>(&sm.k.xq[0][ld_r][ld_c16]) = x0;
    }
    if (tid < MB) {
      sm.k.xs[0][tid] = (tid < m_rem) ? __int_as_float(BLD1(rxs, (m0 + tid) * NCH * 4, 0)) : 0.f;
    }
  }
  v4i wg0 = BLD(rw[0], lane * 16 + 0, A_NT);
  v4i wg1 = BLD(rw[0], lane * 16 + 1024, A_NT);
  v4i wu0 = BLD(rw[0], lane * 16 + 2048, A_NT);
  v4i wu1 = BLD(rw[0], lane * 16 + 3072, A_NT);
  bar();

#pragma clang loop unroll(disable)
  for (int kb = 0; kb < NCH; kb++) {
    const int buf = kb & 1;
    const int nxt_buf = buf ^ 1;
    v4i nx = {0, 0, 0, 0};
    float nxs = 0.f;
    if (kb + 1 < NCH) {
      if (ld_r < m_rem) nx = BLD(rxq, (m0 + ld_r) * H + (kb + 1) * 128 + ld_c16, 0);
      if (tid < m_rem) nxs = __int_as_float(BLD1(rxs, ((m0 + tid) * NCH + (kb + 1)) * 4, 0));
    }

    long al0[MT_W], al1[MT_W], al2[MT_W], al3[MT_W];
    float xsc[MT_W][4];
#pragma unroll
    for (int m = 0; m < MT_W; m++) {
      const int rl = wm * MW + m * 16 + c;
      al0[m] = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][kg * 8]);
      al1[m] = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][32 + kg * 8]);
      al2[m] = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][64 + kg * 8]);
      al3[m] = *reinterpret_cast<const long*>(&sm.k.xq[buf][rl][96 + kg * 8]);
#pragma unroll
      for (int r = 0; r < 4; r++) xsc[m][r] = sm.k.xs[buf][wm * MW + m * 16 + kg * 4 + r];
    }

    const int woff = kb * 4096 + lane * 16;
#pragma unroll
    for (int nt = 0; nt < NW_T; nt++) {
      const uint32_t sgu = s13_p[nt][kb * 16 + c];
      const float wsg = bf2f(sgu & 0xffffu);
      const float wsu = bf2f(sgu >> 16);
      const v4i cwg0 = wg0, cwg1 = wg1, cwu0 = wu0, cwu1 = wu1;
      if (nt + 1 < NW_T) {
        wg0 = BLD(rw[nt + 1], woff + 0, A_NT);
        wg1 = BLD(rw[nt + 1], woff + 1024, A_NT);
        wu0 = BLD(rw[nt + 1], woff + 2048, A_NT);
        wu1 = BLD(rw[nt + 1], woff + 3072, A_NT);
      } else if (kb + 1 < NCH) {
        const int nwoff = (kb + 1) * 4096 + lane * 16;
        wg0 = BLD(rw[0], nwoff + 0, A_NT);
        wg1 = BLD(rw[0], nwoff + 1024, A_NT);
        wu0 = BLD(rw[0], nwoff + 2048, A_NT);
        wu1 = BLD(rw[0], nwoff + 3072, A_NT);
      }
#pragma unroll
      for (int m = 0; m < MT_W; m++) {
        v4i ig = {0, 0, 0, 0};
        ig = __builtin_amdgcn_mfma_i32_16x16x32_i8(al0[m], lo64(cwg0), ig, 0, 0, 0);
        ig = __builtin_amdgcn_mfma_i32_16x16x32_i8(al1[m], hi64(cwg0), ig, 0, 0, 0);
        ig = __builtin_amdgcn_mfma_i32_16x16x32_i8(al2[m], lo64(cwg1), ig, 0, 0, 0);
        ig = __builtin_amdgcn_mfma_i32_16x16x32_i8(al3[m], hi64(cwg1), ig, 0, 0, 0);
        v4i iu = {0, 0, 0, 0};
        iu = __builtin_amdgcn_mfma_i32_16x16x32_i8(al0[m], lo64(cwu0), iu, 0, 0, 0);
        iu = __builtin_amdgcn_mfma_i32_16x16x32_i8(al1[m], hi64(cwu0), iu, 0, 0, 0);
        iu = __builtin_amdgcn_mfma_i32_16x16x32_i8(al2[m], lo64(cwu1), iu, 0, 0, 0);
        iu = __builtin_amdgcn_mfma_i32_16x16x32_i8(al3[m], hi64(cwu1), iu, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc_g[m][nt][r] += (float)ig[r] * (xsc[m][r] * wsg);
          acc_u[m][nt][r] += (float)iu[r] * (xsc[m][r] * wsu);
        }
      }
    }
    if (kb + 1 < NCH) {
      if (ld_r < MB) *reinterpret_cast<v4i*>(&sm.k.xq[nxt_buf][ld_r][ld_c16]) = nx;
      if (tid < MB) sm.k.xs[nxt_buf][tid] = nxs;
      bar();
    }
  }

  bar();
#pragma unroll
  for (int m = 0; m < MT_W; m++) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int rl = wm * MW + m * 16 + kg * 4 + r;
      if (rl < m_rem) {
#pragma unroll
        for (int nt = 0; nt < NW_T; nt++) {
          const float gv = acc_g[m][nt][r];
          const float uv = acc_u[m][nt][r];
          const float yv = (gv * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(gv * 1.44269504088896340736f)))) * uv;
          sm.y[rl][(wn * NW_T + nt) * 16 + c] = yv;
        }
      }
    }
  }
  bar();

  // 512 threads = 32 rows x 16 lanes (8 floats/lane = 128 cols/row) -> 1 pass (MB=32) or 2 passes (MB=64)!
  const int q_grp = tid >> 4;   // 0..31
  const int q_c8 = tid & 15;    // 0..15
  const auto raq = rsrc(p.aq);
  const auto ras = rsrc(p.as);
#pragma unroll
  for (int pass = 0; pass < MB / 32; pass++) {
    const int rl = pass * 32 + q_grp;
    if (rl < m_rem) {
      const v4f v0 = *reinterpret_cast<const v4f*>(&sm.y[rl][q_c8 * 8 + 0]);
      const v4f v1 = *reinterpret_cast<const v4f*>(&sm.y[rl][q_c8 * 8 + 4]);
      float am = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
      am = fmaxf(am, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
      am = dpp_max16_f(am);
      const float am_c = fmaxf(am, 1.e-10f);
      const float sc = am_c * (1.f / 127.f);
      const float inv = 127.f * __builtin_amdgcn_rcpf(am_c);
      const int p0 = pack4_i8(v0[0] * inv, v0[1] * inv, v0[2] * inv, v0[3] * inv);
      const int p1 = pack4_i8(v1[0] * inv, v1[1] * inv, v1[2] * inv, v1[3] * inv);
      const int rg = m0 + rl;
      __builtin_amdgcn_raw_buffer_store_b64((v2i){p0, p1}, raq, rg * I_LOC + n_blk * 128 + q_c8 * 8, 0, A_SC1);
      if (q_c8 == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), ras, (rg * NCH_DN + n_blk) * 4, 0, A_SC1);
      }
    }
  }
}

template <int MB, int NB_N16, int TP_T = TP>
__global__ void __launch_bounds__(256, 2) mimo_draft_hi_down_rs_w8a8_kernel(Params p) {
  static_assert(TP_T == 8, "RS-AG high-batch Down kernel is TP8 only");
  static_assert(MB == 32 || MB == 64, "MB must be 32 or 64");
  static_assert(NB_N16 == 4 || NB_N16 == 8, "NB_N16 must be 4 or 8");
  constexpr int MW = MB / 2;
  constexpr int MT_W = MW / 16;
  constexpr int NW_T = NB_N16 / 2;
  constexpr int KB_TOT = NCH_DN;     // 16 (I_LOC = 2048)

  __shared__ union {
    struct {
      int8_t aq[2][MB][136];
      float as[2][MB];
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
  const int dst_rank = (p.rank + blockIdx.y) & 7;  // ring-staggered owner rank -> 0 incast!
  const int n_blk = ((nb & 7) * (n_grid >> 3)) | (nb >> 3);
  const int n16_base = n_blk * NB_N16 + wn * NW_T;

  const int s_m = (p.M + 7) >> 3;
  const int m0 = dst_rank * s_m;
  const int m_rem = (m0 < p.M) ? min(s_m, p.M - m0) : 0;
  if (m_rem <= 0) return;

  const unsigned epoch = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 20, A_SC1)) + 1u;
  const size_t par_off = HI_IPC_OFF + (size_t)(epoch & 1u) * HI_SLOT_BYTES;

  const auto raq = rsrc(p.aq);
  const auto ras = rsrc(p.as);

  __amdgpu_buffer_rsrc_t rw[NW_T];
  const uint16_t* ws_p[NW_T];
#pragma unroll
  for (int nt = 0; nt < NW_T; nt++) {
    rw[nt] = rsrc(p.w2_pack + (size_t)(n16_base + nt) * KB_TOT * 2048);
    ws_p[nt] = p.s2 + (size_t)(n16_base + nt) * 8 * 16 * 4;
  }

  v4f acc[MT_W][NW_T];
#pragma unroll
  for (int m = 0; m < MT_W; m++) {
#pragma unroll
    for (int nt = 0; nt < NW_T; nt++) acc[m][nt] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  const int ld_r = tid >> 3;
  const int ld_c16 = (tid & 7) * 16;
  constexpr int X_ROWS_T = MB / 32;
  {
    v4i x0[X_ROWS_T];
#pragma unroll
    for (int i = 0; i < X_ROWS_T; i++) {
      const int rl = i * 32 + ld_r;
      x0[i] = (rl < m_rem) ? BLD(raq, (m0 + rl) * I_LOC + ld_c16, 0) : (v4i){0, 0, 0, 0};
    }
    const float xs0 = (tid < m_rem) ? __int_as_float(BLD1(ras, (m0 + tid) * KB_TOT * 4, 0)) : 0.f;
#pragma unroll
    for (int i = 0; i < X_ROWS_T; i++) {
      *reinterpret_cast<v4i*>(&sm.k.aq[0][i * 32 + ld_r][ld_c16]) = x0[i];
    }
    if (tid < MB) sm.k.as[0][tid] = xs0;
  }
  v4i wa[NW_T], wb[NW_T];
#pragma unroll
  for (int nt = 0; nt < NW_T; nt++) {
    wa[nt] = BLD(rw[nt], lane * 16, A_NT);
    wb[nt] = BLD(rw[nt], 1024 + lane * 16, A_NT);
  }
  bar();

#pragma clang loop unroll(disable)
  for (int kb = 0; kb < KB_TOT; kb++) {
    const int buf = kb & 1;
    const int nxt_buf = buf ^ 1;
    const int w8_idx = kb >> 1;
    const int sub_s = kb & 1;
    const int ws_off = (w8_idx * 16 + c) * 4 + sub_s;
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
        nx[i] = (rl < m_rem) ? BLD(raq, (m0 + rl) * I_LOC + (kb + 1) * 128 + ld_c16, 0) : (v4i){0, 0, 0, 0};
      }
      if (tid < m_rem) {
        nxs = __int_as_float(BLD1(ras, ((m0 + tid) * KB_TOT + (kb + 1)) * 4, 0));
      }
      const int noff = (kb + 1) * 2048 + lane * 16;
#pragma unroll
      for (int nt = 0; nt < NW_T; nt++) {
        nwa[nt] = BLD(rw[nt], noff, A_NT);
        nwb[nt] = BLD(rw[nt], noff + 1024, A_NT);
      }
    }

#pragma unroll
    for (int m = 0; m < MT_W; m++) {
      const int rl = wm * MW + m * 16 + c;
      const long l0 = *reinterpret_cast<const long*>(&sm.k.aq[buf][rl][kg * 8]);
      const long l1 = *reinterpret_cast<const long*>(&sm.k.aq[buf][rl][32 + kg * 8]);
      const long l2 = *reinterpret_cast<const long*>(&sm.k.aq[buf][rl][64 + kg * 8]);
      const long l3 = *reinterpret_cast<const long*>(&sm.k.aq[buf][rl][96 + kg * 8]);
      float xsc[4];
#pragma unroll
      for (int r = 0; r < 4; r++) xsc[r] = sm.k.as[buf][wm * MW + m * 16 + kg * 4 + r];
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
        *reinterpret_cast<v4i*>(&sm.k.aq[nxt_buf][i * 32 + ld_r][ld_c16]) = nx[i];
      }
      if (tid < MB) sm.k.as[nxt_buf][tid] = nxs;
#pragma unroll
      for (int nt = 0; nt < NW_T; nt++) { wa[nt] = nwa[nt]; wb[nt] = nwb[nt]; }
      bar();
    }
  }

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
            *reinterpret_cast<int*>(&sm.out_q.q[rl][lt * 16 + c]) = qv | (b1 << 8) | (b2 << 16) | (b3 << 24);
          }
          if (c == 0) sm.out_q.sc[rl][lt] = sc_bf;
        }
      }
    }
  }
  bar();

  const int peer_dst = (dst_rank < p.tp) ? dst_rank : p.rank;
  const bool is_local = (peer_dst == p.rank);
  const auto rp = rsrc(p.ipc[peer_dst] + par_off);
  const int slot_id = (p.tp > 1) ? p.rank : dst_rank;
  if constexpr (NB_N16 == 4) {
    const int r_sub = tid >> 2;
    const int c16 = (tid & 3) * 16;
    if (r_sub < m_rem) {
      const v4i q_val = *reinterpret_cast<const v4i*>(&sm.out_q.q[r_sub][c16]);
      const int q_off = slot_id * HI_PEER_STRIDE + r_sub * H + n_blk * 64 + c16;
      if (is_local) __builtin_amdgcn_raw_buffer_store_b128(q_val, rp, q_off, 0, A_SC1);
      else          __builtin_amdgcn_raw_buffer_store_b128(q_val, rp, q_off, 0, A_SYS);
    }
    if (tid < m_rem) {
      const v2i sc_val = *reinterpret_cast<const v2i*>(&sm.out_q.sc[tid][0]);
      const int s_off = slot_id * HI_PEER_STRIDE + RS_QSC_OFF + (tid * NTILE + n_blk * 4) * 2;
      if (is_local) __builtin_amdgcn_raw_buffer_store_b64(sc_val, rp, s_off, 0, A_SC1);
      else          __builtin_amdgcn_raw_buffer_store_b64(sc_val, rp, s_off, 0, A_SYS);
    }
  } else {
    const int r_sub = tid >> 3;
    const int c16 = (tid & 7) * 16;
    constexpr int Q_ITERS = MB / 32;
#pragma unroll
    for (int i = 0; i < Q_ITERS; i++) {
      const int rl = i * 32 + r_sub;
      if (rl < m_rem) {
        const v4i q_val = *reinterpret_cast<const v4i*>(&sm.out_q.q[rl][c16]);
        const int q_off = slot_id * HI_PEER_STRIDE + rl * H + n_blk * 128 + c16;
        if (is_local) __builtin_amdgcn_raw_buffer_store_b128(q_val, rp, q_off, 0, A_SC1);
        else          __builtin_amdgcn_raw_buffer_store_b128(q_val, rp, q_off, 0, A_SYS);
      }
    }
    if (tid < m_rem) {
      const v4i sc_val = *reinterpret_cast<const v4i*>(&sm.out_q.sc[tid][0]);
      const int s_off = slot_id * HI_PEER_STRIDE + RS_QSC_OFF + (tid * NTILE + n_blk * 8) * 2;
      if (is_local) __builtin_amdgcn_raw_buffer_store_b128(sc_val, rp, s_off, 0, A_SC1);
      else          __builtin_amdgcn_raw_buffer_store_b128(sc_val, rp, s_off, 0, A_SYS);
    }
  }
  if (p.tp > 1 && !is_local) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid < NB_N16) {
      const int n16_f = n_blk * NB_N16 + tid;
      const int foff = p.rank * HI_PEER_STRIDE + HI_FLAG_OFF + n16_f * 4;
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SYS);
    }
  }
}

template <int TP_T = TP>
__global__ void __launch_bounds__(512, 2) mimo_draft_hi_rsag_reduce_kernel(Params p) {
  static_assert(TP_T == 8, "RS-AG reducer is TP8 only");
  const int row = blockIdx.x;
  if (row >= p.M) return;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int my_tl = tid >> 1;  // 0..255
  const int gcol = tid * 8;

  __shared__ float sm_ss[8];
  const unsigned ep = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 20, A_SC1)) + 1u;
  const size_t par_off = HI_IPC_OFF + (size_t)(ep & 1u) * HI_SLOT_BYTES;
  const auto r_loc = rsrc(p.ipc[p.rank] + par_off);

  const int s_m = (p.M + 7) >> 3;
  const int owner = row / s_m;
  const int r_loc_idx = row - owner * s_m;
  const bool do_norm = (p.gamma != nullptr && p.norm_out != nullptr);
  const v4i gam_pk = do_norm ? *reinterpret_cast<const v4i*>(p.gamma + gcol) : (v4i){0, 0, 0, 0};

  v4i out_res;
  if (owner == p.rank || p.tp == 1) {
    const v4i res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
    float s0[4], s1[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
      s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
    }
    {
      const int self_slot = (p.tp > 1) ? p.rank : owner;
      const int q_off0 = self_slot * HI_PEER_STRIDE + r_loc_idx * H + gcol;
      const int s_off0 = self_slot * HI_PEER_STRIDE + RS_QSC_OFF + (r_loc_idx * NTILE + my_tl) * 2;
      const v2i qpk0 = BLD2(r_loc, q_off0, A_SC1);
      const float sc0 = bf2f((uint32_t)(uint16_t)__builtin_amdgcn_raw_buffer_load_b16(r_loc, s_off0, 0, A_SC1));
      s0[0] += i8_b0(qpk0.x) * sc0; s1[0] += i8_b1(qpk0.x) * sc0;
      s0[1] += i8_b2(qpk0.x) * sc0; s1[1] += i8_b3(qpk0.x) * sc0;
      s0[2] += i8_b0(qpk0.y) * sc0; s1[2] += i8_b1(qpk0.y) * sc0;
      s0[3] += i8_b2(qpk0.y) * sc0; s1[3] += i8_b3(qpk0.y) * sc0;
    }
    if (p.tp > 1) {
      if ((tid & 1) == 0) {
#pragma unroll
        for (int d = 1; d < 8; d++) {
          if (d < p.tp) {
            const int src = (p.rank + d) & 7;
            const int foff = src * HI_PEER_STRIDE + HI_FLAG_OFF + my_tl * 4;
            unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
            for (int spin = 0; f != ep; spin++) {
              if (spin > (1 << 22)) { trip(p, __LINE__); break; }
              asm volatile("" ::: "memory");
              if (spin >= 4096) __builtin_amdgcn_s_sleep(16);
              else if (spin >= 128) __builtin_amdgcn_s_sleep(1);
              f = (unsigned)BLD1(r_loc, foff, A_SYS);
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
      v2i qpk_r[7];
      uint16_t sc_r[7];
#pragma unroll
      for (int d = 1; d < 8; d++) {
        if (d < p.tp) {
          const int src = (p.rank + d) & 7;
          const int q_off = src * HI_PEER_STRIDE + r_loc_idx * H + gcol;
          const int s_off = src * HI_PEER_STRIDE + RS_QSC_OFF + (r_loc_idx * NTILE + my_tl) * 2;
          qpk_r[d - 1] = BLD2(r_loc, q_off, A_SYS);
          sc_r[d - 1] = (uint16_t)__builtin_amdgcn_raw_buffer_load_b16(r_loc, s_off, 0, A_SYS);
        }
      }
#pragma unroll
      for (int d = 1; d < 8; d++) {
        if (d < p.tp) {
          const v2i qpk = qpk_r[d - 1];
          const float sc = bf2f((uint32_t)sc_r[d - 1]);
          s0[0] += i8_b0(qpk.x) * sc; s1[0] += i8_b1(qpk.x) * sc;
          s0[1] += i8_b2(qpk.x) * sc; s1[1] += i8_b3(qpk.x) * sc;
          s0[2] += i8_b0(qpk.y) * sc; s1[2] += i8_b1(qpk.y) * sc;
          s0[3] += i8_b2(qpk.y) * sc; s1[3] += i8_b3(qpk.y) * sc;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      out_res[i] = (int)(f2bf(s0[i]) | (f2bf(s1[i]) << 16));
    }
    if (p.tp > 1) {
      const int ag_off = p.rank * HI_PEER_STRIDE + AG_BUF_OFF + (r_loc_idx * H + gcol) * 2;
#pragma unroll
      for (int d = 1; d < 8; d++) {
        if (d < p.tp) {
          const int peer = (p.rank + d) & 7;
          BST4(out_res, rsrc(p.ipc[peer] + par_off), ag_off, A_SYS);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        const int ag_foff = p.rank * HI_PEER_STRIDE + AG_FLAG_OFF + r_loc_idx * 4;
#pragma unroll
        for (int d = 1; d < 8; d++) {
          if (d < p.tp) {
            const int peer = (p.rank + d) & 7;
            BST1((int)ep, rsrc(p.ipc[peer] + par_off), ag_foff, A_SYS);
          }
        }
      }
    }
  } else {
    if (tid == 0) {
      const int ag_foff = owner * HI_PEER_STRIDE + AG_FLAG_OFF + r_loc_idx * 4;
      unsigned f = (unsigned)BLD1(r_loc, ag_foff, A_SYS);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { trip(p, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 4096) __builtin_amdgcn_s_sleep(16);
        else if (spin >= 128) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_loc, ag_foff, A_SYS);
      }
    }
    bar();
    const int ag_off = owner * HI_PEER_STRIDE + AG_BUF_OFF + (r_loc_idx * H + gcol) * 2;
    out_res = BLD(r_loc, ag_off, A_SYS);
  }

  *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;
  if (do_norm) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float f0 = bf2f((uint32_t)out_res[i] & 0xffffu);
      const float f1 = bf2f((uint32_t)out_res[i] >> 16);
      ss += f0 * f0 + f1 * f1;
    }
    ss = wave_sum64(ss);
    if (lane == 0) sm_ss[wave] = ss;
    bar();
    const float tot = (sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3])
                    + (sm_ss[4] + sm_ss[5] + sm_ss[6] + sm_ss[7]);
    const float ir = rsqrtf(tot / (float)H + p.eps);
    v4i out_n;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t nb0 = f2bf(bf2f((uint32_t)out_res[i] & 0xffffu) * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu));
      const uint32_t nb1 = f2bf(bf2f((uint32_t)out_res[i] >> 16) * ir * bf2f((uint32_t)gam_pk[i] >> 16));
      out_n[i] = (int)(nb0 | (nb1 << 16));
    }
    *reinterpret_cast<v4i*>(p.norm_out + (size_t)row * H + gcol) = out_n;
  }
  if (tid == 0) {
    if (inc_ret_llc(p.ctl + 4) + 1u == (unsigned)p.M) {
      store_llc(p.ctl + 4, 0u);
      store_llc(p.ctl + 5, ep);
    }
  }
}

}  // namespace mimo_draft_mlp_fp8

extern "C" int mimo_draft_mlp_fp8_params_size() { return (int)sizeof(mimo_draft_mlp_fp8::Params); }
extern "C" size_t mimo_draft_mlp_fp8_ipc_bytes() { return mimo_draft_mlp_fp8::IPC_BYTES; }
extern "C" int mimo_draft_mlp_fp8_set_guard(void* record) { return tile_guard::set_record(record); }

extern "C" int mimo_draft_mlp_fp8_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_draft_mlp_fp8::Params*>(params_ptr);
  constexpr int MAX_M = (mimo_draft_mlp_fp8::TP == 8) ? mimo_draft_mlp_fp8::MMAX_HI : 128;
  if (p.M <= 0 || p.M > MAX_M) return -1;
  hipStream_t s = (hipStream_t)stream;
  if constexpr (mimo_draft_mlp_fp8::TP == 8) {
    if (p.M > 128) {
      const int qx_wgs = (p.M * mimo_draft_mlp_fp8::NCH + 15) >> 4;
      hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_hi_quant_x_kernel<8>), dim3(qx_wgs), dim3(256), 0, s, p);
      if (p.M <= 256) {
        hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_hi_gu_silu_w8a8_kernel<32>),
                           dim3(mimo_draft_mlp_fp8::NCH_DN, (p.M + 31) >> 5), dim3(512), 0, s, p);
        hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_hi_down_rs_w8a8_kernel<32, 4, 8>),
                           dim3(mimo_draft_mlp_fp8::H / 64, 8), dim3(256), 0, s, p);
      } else {
        hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_hi_gu_silu_w8a8_kernel<32>),
                           dim3(mimo_draft_mlp_fp8::NCH_DN, (p.M + 31) >> 5), dim3(512), 0, s, p);
        hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_hi_down_rs_w8a8_kernel<64, 4, 8>),
                           dim3(mimo_draft_mlp_fp8::H / 64, 8), dim3(256), 0, s, p);
      }
      hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_hi_rsag_reduce_kernel<8>), dim3(p.M), dim3(512), 0, s, p);
      return (int)hipGetLastError();
    }
  }
  constexpr int S = mimo_draft_mlp_fp8::INTER_STRIDE;
  if (p.M <= 16) {
    const bool do_norm = (p.gamma != nullptr && p.norm_out != nullptr);
    if (p.M <= 8) {
      if (do_norm) {
        hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_mlp_1launch_w8a16_kernel<8, true>),
                           dim3(mimo_draft_mlp_fp8::NTILE + p.M), dim3(512), 0, s, p);
      } else {
        hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_mlp_1launch_w8a16_kernel<8, false>),
                           dim3(mimo_draft_mlp_fp8::NTILE + p.M), dim3(512), 0, s, p);
      }
    } else {
      if (do_norm) {
        hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_mlp_1launch_w8a16_kernel<16, true>),
                           dim3(mimo_draft_mlp_fp8::NTILE + p.M), dim3(512), 0, s, p);
      } else {
        hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_mlp_1launch_w8a16_kernel<16, false>),
                           dim3(mimo_draft_mlp_fp8::NTILE + p.M), dim3(512), 0, s, p);
      }
    }
  } else if (p.M <= 32) {
    constexpr int GU_Y = (mimo_draft_mlp_fp8::TP == 8) ? 2 : 1;
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 2>), dim3(mimo_draft_mlp_fp8::NTILE_GU, GU_Y), dim3(512), 0, s, p);
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 2>), dim3(mimo_draft_mlp_fp8::NTILE + 32), dim3(512), 0, s, p);
  } else if (p.M <= 64) {
    constexpr int GU_Y = (mimo_draft_mlp_fp8::TP == 8) ? 2 : 1;
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 4>), dim3(mimo_draft_mlp_fp8::NTILE_GU, GU_Y), dim3(512), 0, s, p);
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 4>), dim3(mimo_draft_mlp_fp8::NTILE + 32), dim3(512), 0, s, p);
  } else {
    constexpr int GU_Y = (mimo_draft_mlp_fp8::TP == 8) ? 2 : 1;
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 8>), dim3(mimo_draft_mlp_fp8::NTILE_GU, GU_Y), dim3(512), 0, s, p);
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 8>), dim3(mimo_draft_mlp_fp8::NTILE + 32), dim3(512), 0, s, p);
  }
  return (int)hipGetLastError();
}

extern "C" int mimo_draft_mlp_fp8_launch_2stage(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_draft_mlp_fp8::Params*>(params_ptr);
  constexpr int MAX_M = (mimo_draft_mlp_fp8::TP == 8) ? mimo_draft_mlp_fp8::MMAX_HI : 128;
  if (p.M <= 0 || p.M > MAX_M) return -1;
  hipStream_t s = (hipStream_t)stream;
  if constexpr (mimo_draft_mlp_fp8::TP == 8) {
    if (p.M > 128) {
      return mimo_draft_mlp_fp8_launch(params_ptr, stream);
    }
  }
  constexpr int S = mimo_draft_mlp_fp8::INTER_STRIDE;
  constexpr int GU_Y = (mimo_draft_mlp_fp8::TP == 8) ? 2 : 1;
  if (p.M <= 16) {
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 1>), dim3(mimo_draft_mlp_fp8::NTILE_GU), dim3(512), 0, s, p);
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 1>), dim3(mimo_draft_mlp_fp8::NTILE + p.M), dim3(512), 0, s, p);
  } else if (p.M <= 32) {
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 2>), dim3(mimo_draft_mlp_fp8::NTILE_GU, GU_Y), dim3(512), 0, s, p);
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 2>), dim3(mimo_draft_mlp_fp8::NTILE + 32), dim3(512), 0, s, p);
  } else if (p.M <= 64) {
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 4>), dim3(mimo_draft_mlp_fp8::NTILE_GU, GU_Y), dim3(512), 0, s, p);
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 4>), dim3(mimo_draft_mlp_fp8::NTILE + 32), dim3(512), 0, s, p);
  } else {
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 8>), dim3(mimo_draft_mlp_fp8::NTILE_GU, GU_Y), dim3(512), 0, s, p);
    hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 8>), dim3(mimo_draft_mlp_fp8::NTILE + 32), dim3(512), 0, s, p);
  }
  return (int)hipGetLastError();
}

extern "C" int mimo_draft_gu_silu_fp8_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_draft_mlp_fp8::Params*>(params_ptr);
  if (p.M <= 0 || p.M > 128) return -1;
  hipStream_t s = (hipStream_t)stream;
  constexpr int S = mimo_draft_mlp_fp8::I_LOC;
  constexpr int GU_Y = (mimo_draft_mlp_fp8::TP == 8) ? 2 : 1;
  if (p.M <= 16) hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 1>), dim3(mimo_draft_mlp_fp8::NTILE_GU), dim3(512), 0, s, p);
  else if (p.M <= 32) hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 2>), dim3(mimo_draft_mlp_fp8::NTILE_GU, GU_Y), dim3(512), 0, s, p);
  else if (p.M <= 64) hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 4>), dim3(mimo_draft_mlp_fp8::NTILE_GU, GU_Y), dim3(512), 0, s, p);
  else hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_gu_silu_w8a16_kernel<S, 8>), dim3(mimo_draft_mlp_fp8::NTILE_GU, GU_Y), dim3(512), 0, s, p);
  return (int)hipGetLastError();
}

extern "C" int mimo_draft_down_xgpu_fp8_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_draft_mlp_fp8::Params*>(params_ptr);
  if (p.M <= 0 || p.M > 128) return -1;
  hipStream_t s = (hipStream_t)stream;
  constexpr int S = mimo_draft_mlp_fp8::I_LOC;
  if (p.M <= 16) hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 1>), dim3(mimo_draft_mlp_fp8::NTILE + p.M), dim3(512), 0, s, p);
  else if (p.M <= 32) hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 2>), dim3(mimo_draft_mlp_fp8::NTILE + 32), dim3(512), 0, s, p);
  else if (p.M <= 64) hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 4>), dim3(mimo_draft_mlp_fp8::NTILE + 32), dim3(512), 0, s, p);
  else hipLaunchKernelGGL((mimo_draft_mlp_fp8::mimo_draft_down_xgpu_w8a16_kernel<S, 8>), dim3(mimo_draft_mlp_fp8::NTILE + 32), dim3(512), 0, s, p);
  return (int)hipGetLastError();
}
