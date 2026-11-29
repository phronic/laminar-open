// SPDX-License-Identifier: Apache-2.0
// 1-Launch Persistent MiMo-V2.6 MoE Layer Kernel (gfx942, 304 CUs, 608 WGs x 512T = 2 WGs/CU, 0 spills!):
//   Fuses the 3-launch MoE layer tail into a SINGLE kernel launch (eliminating 2 host launch barriers/layer):
//     Phase 1 (WGs 0..255 + 256..256+M-1):
//       - W8A16 o_proj (compact 21.8 KB LDS: bank-conflict-free a_m8[8][8][17] + red_sep[8][8][17])
//       - 64-lane IPC push + zero-barrier per-tile per-peer RowPar AR+RMSNorm (no ss_buf/ss_tag sync!)
//       - Zero-barrier per-wave norm_rdy -> 2-wave parallel router fadd -> LDS-cached sigmoid presort top-8
//       - Deferred res_out + blk128 FP8-eo quant (hidden behind router GEMM) + 4-wave bucket group-build
//     Phase 2 (ALL 608 WGs, 1x CU L1 invalidate at gate):
//       - Exact v14_gu_fp8 (512T = 4 k-splits x 2 n16, L1-cached xq_eo/xs_eo/grp_*, 3-tier cnt==1/2/3+)
//       - Per-group completion atomic -> publishes gu_rdy[g] immediately when all 16 GU tiles of group g finish
//     Phase 3 (ALL 608 WGs, Reverse-Order CU-Balanced + LDS-staged inter_q/inter_s):
//       - WGs (n_wgs-1 .. 0) execute DN first so lighter-GU / idle CUs immediately overlap DN of early groups
//         with straggler GU tiles!
//       - Cooperative 1-shot A_SC1 staging of inter_q/inter_s into LDS eliminates per-tile L1 invalidation
//         and cuts L2 activation reads 8x across the 8 waves of each 512T DN WG!
//
// Zero extra VRAM: reuses XgpuOWorkspace (ipc, ctl, _router_part, _router_flags) and
// MimoMoeWorkspace (xq_v14, xs_v14, inter_q_v14, inter_s_v14, down_buf, ids, tw, grp_*, router_done_flag)
// directly, and consumes existing wo_pack/wo_scale, router_w_p, w13_v14, w2_v14!

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_tp.cuh"
#include "megakernel_tile_guard.cuh"
namespace mimo_persistent_layer {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "mimo_persistent_layer requires TP4 or TP8");
constexpr int H = SPEC_HIDDEN;                     // 4096
constexpr int KO = SPEC_HEADS * SPEC_VHEAD;        // 2048 (TP4) or 1024 (TP8)
constexpr int I = SPEC_MOE_I;                      // 512 (TP4) or 256 (TP8)
constexpr int E = SPEC_EXPERTS_ROUTED;             // 256
constexpr int TOPK = SPEC_TOPK;                    // 8
constexpr int TW = 16;
constexpr int NTILE = H / TW;                      // 256 producer WGs
constexpr int CW = 128;
constexpr int NCH = H / CW;                        // 32 blk128 chunks
constexpr int MMAX = 144;
constexpr int NB_H128 = H / 128;                   // 32
constexpr int NB_H256 = H / 256;                   // 16
constexpr int NB_I32 = I / 32;                     // 16 (TP4) or 8 (TP8)
constexpr int NB_I128 = I / 128;                   // 4 (TP4) or 2 (TP8)
constexpr int GU_TILES_PER_GRP = NB_I32;           // 16 (TP4)
constexpr int DN_TILES_PER_GRP = H / 256;          // 16 (512T: 8 waves x 32 cols = 256 cols/WG)
constexpr int PERSISTENT_WGS = 608;                // 2 WGs/CU on MI325X (304 CUs)

static_assert(H == 4096 && (I == 512 || I == 256), "mimo_persistent_layer geometry");
static_assert(E == 256 && TOPK == 8, "mimo_persistent_layer MoE geometry");

// Exact XgpuOWorkspace IPC constants
constexpr int PAYLOAD_BYTES = MMAX * H * 2;
constexpr int FLAG_BYTES = NTILE * 4;
constexpr int FAST16_FLAG_OFF = 262144;
constexpr int PEER_STRIDE = PAYLOAD_BYTES + FLAG_BYTES;
constexpr int SLOT_BYTES = TP * PEER_STRIDE;

// Layout inside MimoMoeWorkspace.router_done_flag (257 * 32 = 8224 uint32s, init 0):
// Double-buffered by (epoch & 1), each parity bank = 4096 uint32s:
//   bank + 32..287:    xq_rdy[16 * 16] (64B-padded per-row xq_eo/xs_eo completion flag, M <= 16)
//   bank + 320..1343:  gu_done[128 * 8] (32B-padded per-group completion count, self-resetting)
//   bank + 1344..2367: gu_rdy[128 * 8]  (32B-padded ready-queue: (epoch << 8) | g)
//   bank + 3328:       rdy_cnt (atomic ready-queue tail, reset by Consumer before P1_DONE)
//   bank + 3584..4095: p1_str[8 * 64]   (8x 256B-strided XCD-striped P1_DONE: (epoch << 8) | ng)
constexpr int PF_BANK_STRIDE = 4096;
constexpr int PF_OFF_XQ_RDY  = 32;
constexpr int PF_OFF_GU_DONE = 320;
constexpr int PF_OFF_GU_RDY  = 1344;
constexpr int PF_OFF_RDY_CNT = 3328;
constexpr int PF_OFF_P1_STR  = 3584;
enum { A_SC1 = 16, A_SYS = 17, A_W = 18 };

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef unsigned int v2u __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

struct Params {
  uint8_t* ipc[TP];
  const uint16_t* attn_out;
  const uint16_t* wo_pack;
  const uint16_t* wo_scale;
  const uint16_t* resid;
  const uint16_t* gamma;
  uint16_t* res_out;
  uint16_t* norm_out;
  float* ss_buf;
  unsigned* ss_tag;
  unsigned* ctl;
  float* router_part;
  unsigned* router_flags;
  const uint16_t* router_w;
  const float* router_bias;
  const int* valid_rows;
  int* ids;
  float* tw;
  uint32_t* xq_eo;
  float* xs_eo;
  const uint8_t* w13_p;
  const uint8_t* w2_p;
  uint32_t* inter_q;
  float* inter_s;
  uint16_t* down;
  int* grp_exp;
  int* grp_cnt;
  int* grp_slots;
  int* num_grps;
  uint32_t* pflags;
  int rank;
  int tp;
  int M;
  float eps;
  int router_packed;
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
#define BST1(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b32((v), (r), (off), 0, (aux))
#define RFL(x) __builtin_amdgcn_readfirstlane(x)

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ uint32_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ v4s s01(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s s23(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory"); }
__device__ __forceinline__ void inv_l1() { asm volatile("buffer_inv sc0" ::: "memory"); }
__device__ __forceinline__ long pack64(int a, int b) { return __builtin_bit_cast(long, (v2i){a, b}); }
__device__ __forceinline__ v4f mfma_fp8(long a, long b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ long decode8_preshuffled(uint32_t w) {
  auto cv = [](uint32_t s) -> int {
    return (int)(__builtin_amdgcn_perm(0x54504c48u, 0x44403800u, s & 0x07070707u) | ((s & 0x08080808u) << 4));
  };
  return __builtin_bit_cast(long, (v2i){cv(w), cv(w >> 4)});
}
__device__ __forceinline__ float e8m0_kb0(uint32_t packed) {
  return fabsf(__uint_as_float(packed << 23));
}
__device__ __forceinline__ float e8m0_fast(uint32_t packed, int kb) {
  return __uint_as_float(((packed >> (kb * 8)) & 0xffu) << 23);
}
__device__ __forceinline__ float wave_sum64(float v) {
  float out = v;
  asm volatile(
      "s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 row_shr:1 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 row_shr:2 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 row_shr:4 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 row_shr:8 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa\n"
      "s_nop 1\n"
      "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc\n"
      : "+v"(out));
  return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(out), 63));
}
__device__ __forceinline__ void trip(const Params& p, unsigned line) {
  atomicAdd(p.ctl + 63, 1u);
  tile_guard::trip(tile_guard::XGPU, line);
}
__device__ __forceinline__ void fadd_llc(float* ptr, float val) {
  asm volatile("global_atomic_add_f32 %0, %1, off sc1" :: "v"(ptr), "v"(val) : "memory");
}
__device__ __forceinline__ void inc_llc(unsigned* ptr) {
  unsigned one = 1u;
  asm volatile("global_atomic_add %0, %1, off sc1" :: "v"(ptr), "v"(one) : "memory");
}
__device__ __forceinline__ uint32_t inc_ret_llc(uint32_t* ptr) {
  uint32_t old_val, one = 1u;
  asm volatile("global_atomic_add %0, %1, %2, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
               : "=v"(old_val) : "v"(ptr), "v"(one) : "memory");
  return old_val;
}
__device__ __forceinline__ uint32_t load_llc(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("global_load_dword %0, %1, off sc1\n\ts_waitcnt vmcnt(0)" : "=v"(val) : "v"(ptr) : "memory");
  return val;
}
__device__ __forceinline__ void store_llc(uint32_t* ptr, uint32_t val) {
  asm volatile("global_store_dword %0, %1, off sc1" :: "v"(ptr), "v"(val) : "memory");
}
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
__device__ __forceinline__ void rtr_cswap_nog(float& a, float& b, int& ia, int& ib) {
  bool sw = (b > a);
  float ta = sw ? b : a, tb = sw ? a : b;
  int tia = sw ? ib : ia, tib = sw ? ia : ib;
  a = ta; b = tb; ia = tia; ib = tib;
}
__device__ __forceinline__ float dpp_max32(float v) {
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x0b1, 0xf, 0xf, true)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x04e, 0xf, 0xf, true)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x101f)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x201f)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x401f)));
  return v;
}
__device__ __forceinline__ uint32_t pack4_fp8_swizzle(uint32_t q8) {
  const uint32_t b2 = __builtin_amdgcn_mov_dpp(q8, 0x04e, 0xf, 0xf, true);
  const uint32_t b02 = q8 | (b2 << 8);
  const uint32_t b46 = __builtin_amdgcn_ds_swizzle(b02, 0x101f);
  return b02 | (b46 << 16);
}
template <int V = 10>
__device__ __forceinline__ void sched_8mfma_valu() {
  __builtin_amdgcn_sched_group_barrier(0x0002, V, 0);
  __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
  __builtin_amdgcn_sched_group_barrier(0x0002, V, 0);
  __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
  __builtin_amdgcn_sched_group_barrier(0x0002, V, 0);
  __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
  __builtin_amdgcn_sched_group_barrier(0x0002, V, 0);
  __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
  __builtin_amdgcn_sched_group_barrier(0x0002, V, 0);
  __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
  __builtin_amdgcn_sched_group_barrier(0x0002, V, 0);
  __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
  __builtin_amdgcn_sched_group_barrier(0x0002, V, 0);
  __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
  __builtin_amdgcn_sched_group_barrier(0x0002, V, 0);
  __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
}
__device__ __forceinline__ void v15_step_cnt1(
    const v4i& wg, const v4i& wu, uint32_t sg, uint32_t su,
    const v4i& a01, const v4i& a23, float xs0, float& g_acc0, float& u_acc0) {
  const long a0 = pack64(a01[0], a01[1]), a1 = pack64(a01[2], a01[3]);
  const long a2 = pack64(a23[0], a23[1]), a3 = pack64(a23[2], a23[3]);
  float cg0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wg[0]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float cu0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wu[0]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float cg1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wg[1]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float cu1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wu[1]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float gb = cg0 * e8m0_kb0(sg);
  float cg2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wg[2]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float ub = cu0 * e8m0_kb0(su);
  float cu2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wu[2]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  gb += cg1 * e8m0_fast(sg, 1);
  float cg3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wg[3]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  ub += cu1 * e8m0_fast(su, 1);
  float cu3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wu[3]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  gb += cg2 * e8m0_fast(sg, 2);
  ub += cu2 * e8m0_fast(su, 2);
  gb += cg3 * e8m0_fast(sg, 3);
  ub += cu3 * e8m0_fast(su, 3);
  g_acc0 += gb * xs0;
  u_acc0 += ub * xs0;
  sched_8mfma_valu<10>();
  __builtin_amdgcn_sched_group_barrier(0x0002, 8, 0);
}
__device__ __forceinline__ void v15_step_cnt1_k256(
    const v4i& wg0, const v4i& wu0, uint32_t sg0, uint32_t su0,
    const v4i& a01, const v4i& a23, float xs0,
    const v4i& wg1, const v4i& wu1, uint32_t sg1, uint32_t su1,
    const v4i& b01, const v4i& b23, float xs1,
    float& g_acc0, float& u_acc0) {
  const long a0 = pack64(a01[0], a01[1]), a1 = pack64(a01[2], a01[3]);
  const long a2 = pack64(a23[0], a23[1]), a3 = pack64(a23[2], a23[3]);
  const long b0 = pack64(b01[0], b01[1]), b1 = pack64(b01[2], b01[3]);
  const long b2 = pack64(b23[0], b23[1]), b3 = pack64(b23[2], b23[3]);
  float cg0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wg0[0]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float cu0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wu0[0]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float cg1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wg0[1]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float cu1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wu0[1]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float gb0 = cg0 * e8m0_kb0(sg0);
  float cg2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wg0[2]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float ub0 = cu0 * e8m0_kb0(su0);
  float cu2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wu0[2]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  gb0 += cg1 * e8m0_fast(sg0, 1);
  float cg3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wg0[3]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  ub0 += cu1 * e8m0_fast(su0, 1);
  float cu3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wu0[3]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  gb0 += cg2 * e8m0_fast(sg0, 2);
  float dg0 = mfma_fp8(b0, decode8_preshuffled((uint32_t)wg1[0]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  ub0 += cu2 * e8m0_fast(su0, 2);
  float du0 = mfma_fp8(b0, decode8_preshuffled((uint32_t)wu1[0]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  gb0 += cg3 * e8m0_fast(sg0, 3);
  float dg1 = mfma_fp8(b1, decode8_preshuffled((uint32_t)wg1[1]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  ub0 += cu3 * e8m0_fast(su0, 3);
  float du1 = mfma_fp8(b1, decode8_preshuffled((uint32_t)wu1[1]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  g_acc0 += gb0 * xs0;
  float gb1 = dg0 * e8m0_kb0(sg1);
  float dg2 = mfma_fp8(b2, decode8_preshuffled((uint32_t)wg1[2]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  u_acc0 += ub0 * xs0;
  float ub1 = du0 * e8m0_kb0(su1);
  float du2 = mfma_fp8(b2, decode8_preshuffled((uint32_t)wu1[2]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  gb1 += dg1 * e8m0_fast(sg1, 1);
  float dg3 = mfma_fp8(b3, decode8_preshuffled((uint32_t)wg1[3]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  ub1 += du1 * e8m0_fast(su1, 1);
  float du3 = mfma_fp8(b3, decode8_preshuffled((uint32_t)wu1[3]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  gb1 += dg2 * e8m0_fast(sg1, 2);
  ub1 += du2 * e8m0_fast(su1, 2);
  gb1 += dg3 * e8m0_fast(sg1, 3);
  ub1 += du3 * e8m0_fast(su1, 3);
  g_acc0 += gb1 * xs1;
  u_acc0 += ub1 * xs1;
}
__device__ __forceinline__ void v15_step_cnt2(
    const v4i& wg, const v4i& wu, uint32_t sg, uint32_t su,
    const v4i& a01, const v4i& a23, v2f xs01, v2f& g_acc, v2f& u_acc) {
  const long a0 = pack64(a01[0], a01[1]), a1 = pack64(a01[2], a01[3]);
  const long a2 = pack64(a23[0], a23[1]), a3 = pack64(a23[2], a23[3]);
  v4f cg0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wg[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cu0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wu[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cg1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wg[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cu1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wu[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v2f gb = (v2f){cg0[0], cg0[1]} * e8m0_kb0(sg);
  v4f cg2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wg[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  v2f ub = (v2f){cu0[0], cu0[1]} * e8m0_kb0(su);
  v4f cu2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wu[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  gb += (v2f){cg1[0], cg1[1]} * e8m0_fast(sg, 1);
  v4f cg3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wg[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  ub += (v2f){cu1[0], cu1[1]} * e8m0_fast(su, 1);
  v4f cu3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wu[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  gb += (v2f){cg2[0], cg2[1]} * e8m0_fast(sg, 2);
  ub += (v2f){cu2[0], cu2[1]} * e8m0_fast(su, 2);
  gb += (v2f){cg3[0], cg3[1]} * e8m0_fast(sg, 3);
  ub += (v2f){cu3[0], cu3[1]} * e8m0_fast(su, 3);
  g_acc += gb * xs01;
  u_acc += ub * xs01;
  sched_8mfma_valu<10>();
  __builtin_amdgcn_sched_group_barrier(0x0002, 8, 0);
}
__device__ __forceinline__ void v15_step_general(
    const v4i& wg, const v4i& wu, uint32_t sg, uint32_t su,
    const v4i& a01, const v4i& a23, float xsl, int kg, v4f& g_acc, v4f& u_acc) {
  const long a0 = pack64(a01[0], a01[1]), a1 = pack64(a01[2], a01[3]);
  const long a2 = pack64(a23[0], a23[1]), a3 = pack64(a23[2], a23[3]);
  v4f cg0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wg[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cu0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wu[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cg1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wg[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f gb = cg0 * e8m0_kb0(sg);
  v4f cu1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wu[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f ub = cu0 * e8m0_kb0(su);
  v4f cg2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wg[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  gb += cg1 * e8m0_fast(sg, 1);
  v4f cu2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wu[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  ub += cu1 * e8m0_fast(su, 1);
  v4f cg3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wg[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  gb += cg2 * e8m0_fast(sg, 2);
  v4f cu3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wu[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  ub += cu2 * e8m0_fast(su, 2);
  v4f xs_v;
#pragma unroll
  for (int r = 0; r < 4; r++) xs_v[r] = __shfl(xsl, kg * 4 + r);
  gb += cg3 * e8m0_fast(sg, 3);
  ub += cu3 * e8m0_fast(su, 3);
  g_acc += gb * xs_v;
  u_acc += ub * xs_v;
  sched_8mfma_valu<10>();
  __builtin_amdgcn_sched_group_barrier(0x0100, 4, 0);
  __builtin_amdgcn_sched_group_barrier(0x0002, 12, 0);
}

// 21,760 B LDS -> fits 2 WGs/CU (43.5 KB <= 64 KB) cleanly!
union PersistentShared {
  struct {
    v4i a_m8[8][8][17];       // 17,408 B (bank-conflict-free compact 2-stage activation buffer)
    float red_sep[8][8][17];  //  4,352 B (bank-conflict-free + col 16 pad)
  } prod;                     // 21,760 B
  struct {
    float sm_ss[8];
    unsigned s_next_ep;
  } r;
  struct {
    float g[8][E];            //  8,192 B (cached sigmoid for fast presort+top8)
    uint32_t cnt[E];          //  1,024 B
    uint8_t slots[E][16];     //  4,096 B
    uint32_t ng_done;         //      4 B
  } cons;                     // 13,316 B
  struct {
    float g[4][8][32];        //  4,096 B
    float u[4][8][32];        //  4,096 B
  } gu;                       //  8,192 B
  struct {
    float g[8][8][16];        //  4,096 B (Zero-Sync 32-tile n16 GU: 8 k-splits x 8 tok x 16 cols)
    float u[8][8][16];        //  4,096 B
  } gu16;                     //  8,192 B
  struct {
    uint32_t iq[8][128];      //  4,096 B (1-shot A_SC1 staged inter_q -> 0 Phase-3 L1 inv!)
    float is[8][16];          //    512 B (1-shot A_SC1 staged inter_s)
    struct {
      v4f r0[4][64];          //  4,096 B (4x2 K-split partial acc0)
      v4f r1[4][64];          //  4,096 B (4x2 K-split partial acc1)
    } red;
    float tw[8];              //     32 B
    int slots[8];             //     32 B
  } dn;                       // 12,864 B (<= 21,760 B -> 0 extra LDS!)
};

template <bool ROUTER_PACKED>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 8)))
mimo_persistent_layer_m8_kernel(Params p, int n_wgs) {
  __shared__ PersistentShared sm;
  __shared__ unsigned s_epoch;
  __shared__ int s_ng;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;
  const int lane16 = lane & 15, kg = lane >> 4;

  unsigned epoch;
  int par;

  // ==========================================================================
  // PHASE 1a: WGs 0..255 (Async-Epoch W8A16 o_proj + 64-lane IPC + 2-wave Router)
  // ==========================================================================
  if (b < NTILE) {
    unsigned my_epoch = 0u;
    if (tid == 0) {
      my_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      s_epoch = my_epoch;
    }
    constexpr int KB_TOT = KO / 128;            // 16 (TP4) or 8 (TP8)
    constexpr int KB_W = KB_TOT / 8;            // 2 (TP4) or 1 (TP8)
    const int kb0 = wave * KB_W;
    const int row_c = (lane16 < p.M) ? lane16 : 0;
    const auto rx = rsrc(p.attn_out);
    const auto rw = rsrc(reinterpret_cast<const int8_t*>(p.wo_pack) + (size_t)b * KB_TOT * 2048);
    const auto rs = rsrc(p.wo_scale + (size_t)b * KB_TOT * 16);

    v4f acc = {0.f, 0.f, 0.f, 0.f};
    if constexpr (KB_W == 2) {
      const v4i w00 = BLD(rw, (kb0 + 0) * 2048 + lane * 16, A_W);
      const v4i w10 = BLD(rw, (kb0 + 0) * 2048 + 1024 + lane * 16, A_W);
      const v4i w01 = BLD(rw, (kb0 + 1) * 2048 + lane * 16, A_W);
      const v4i w11 = BLD(rw, (kb0 + 1) * 2048 + 1024 + lane * 16, A_W);
      const uint32_t sc_pk = (uint32_t)BLD1(rs, (wave * 16 + lane16) * 4, A_W);
      const int r_in4 = lane >> 4, col8 = lane & 15;
#pragma unroll
      for (int rb = 0; rb < 8; rb += 4) {
        const int rr = (rb + r_in4 < p.M) ? (rb + r_in4) : 0;
        sm.prod.a_m8[wave][rb + r_in4][col8] = BLD(rx, (rr * KO + kb0 * 128 + col8 * 8) * 2, 0);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      const v4i a0 = sm.prod.a_m8[wave][row_c][kg + 0];
      const v4i a1 = sm.prod.a_m8[wave][row_c][kg + 4];
      const v4i a2 = sm.prod.a_m8[wave][row_c][kg + 8];
      const v4i a3 = sm.prod.a_m8[wave][row_c][kg + 12];
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
      for (int rb = 0; rb < 8; rb += 4) {
        const int rr = (rb + r_in4 < p.M) ? (rb + r_in4) : 0;
        sm.prod.a_m8[wave][rb + r_in4][col8] = BLD(rx, (rr * KO + (kb0 + 1) * 128 + col8 * 8) * 2, 0);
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
      const v4i b0 = sm.prod.a_m8[wave][row_c][kg + 0];
      const v4i b1 = sm.prod.a_m8[wave][row_c][kg + 4];
      const v4i b2 = sm.prod.a_m8[wave][row_c][kg + 8];
      const v4i b3 = sm.prod.a_m8[wave][row_c][kg + 12];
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
      const v4i w00 = BLD(rw, kb0 * 2048 + lane * 16, A_W);
      const v4i w10 = BLD(rw, kb0 * 2048 + 1024 + lane * 16, A_W);
      const float ws0 = bf2f((uint32_t)p.wo_scale[(size_t)b * KB_TOT * 16 + wave * 16 + lane16]);
      const int xk0 = (row_c * KO + kb0 * 128 + kg * 8) * 2;
      const v4i a0 = BLD(rx, xk0 + 0, 0), a1 = BLD(rx, xk0 + 64, 0);
      const v4i a2 = BLD(rx, xk0 + 128, 0), a3 = BLD(rx, xk0 + 192, 0);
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
      for (int r = 0; r < 4; r++) sm.prod.red_sep[wave][kg * 4 + r][lane16] = acc[r];
    }
    bar();

    epoch = s_epoch;
    par = (int)(epoch & 1u);

    // M-wave parallel IPC push (each wave reduces 1 row in parallel, shfl_xor to b128)
    if (wave < p.M && lane < 8) {
      const int r_loc = wave, cp = lane * 2;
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
    bar();
    if (tid == 0) {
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
    // 128-WG 8-split Router producer (2 b128 preloaded behind xGMI, 2-bank 4-way atomic!)
    if (b < 128) {
      const int split = b & 7, nt = b >> 3;
      const auto r_rw_base = rsrc(p.router_w);
      const auto r_no = rsrc(p.norm_out);
      v4i rw0, rw1;
      const int k0_32 = split * 16 + wave, k1_32 = split * 16 + 8 + wave;
      if constexpr (ROUTER_PACKED) {
        rw0 = BLD(rsrc(p.router_w + ((size_t)nt * 128 + k0_32) * 64 * 8), lane * 16, A_W);
        rw1 = BLD(rsrc(p.router_w + ((size_t)nt * 128 + k1_32) * 64 * 8), lane * 16, A_W);
      } else {
        rw0 = BLD(r_rw_base, ((size_t)(nt * 16 + lane16) * H + k0_32 * 32 + kg * 8) * 2, A_W);
        rw1 = BLD(r_rw_base, ((size_t)(nt * 16 + lane16) * H + k1_32 * 32 + kg * 8) * 2, A_W);
      }
      if (wave == 0 && lane < p.M) {
        const auto r_rflg = rsrc(p.router_flags + (96 + par * 64 + split * 8) * 16);
        unsigned nr = (unsigned)BLD1(r_rflg, lane * 64, A_SC1);
        for (int spin = 0; nr != epoch; spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 2048) __builtin_amdgcn_s_sleep(1);
          nr = (unsigned)BLD1(r_rflg, lane * 64, A_SC1);
        }
      }
      bar();
      const v4i na0 = BLD(r_no, (row_c * H + k0_32 * 32 + kg * 8) * 2, A_SC1);
      const v4i na1 = BLD(r_no, (row_c * H + k1_32 * 32 + kg * 8) * 2, A_SC1);
      v4f rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(na0), s01(rw0), (v4f){0.f, 0.f, 0.f, 0.f}, 0, 0, 0);
      rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(na0), s23(rw0), rsum, 0, 0, 0);
      rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(na1), s01(rw1), rsum, 0, 0, 0);
      rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(na1), s23(rw1), rsum, 0, 0, 0);
      if (kg < 2) {
#pragma unroll
        for (int r = 0; r < 4; r++) sm.prod.red_sep[wave][kg * 4 + r][lane16] = rsum[r];
      }
      bar();
      if (wave < 2) {
        float* rp_par = p.router_part + par * 16 * E;
        const int col = lane & 15, outrow = wave * 4 + (lane >> 4);
        if (outrow < p.M) {
          const float val = (sm.prod.red_sep[0][outrow][col] + sm.prod.red_sep[1][outrow][col] + sm.prod.red_sep[2][outrow][col] + sm.prod.red_sep[3][outrow][col])
                          + (sm.prod.red_sep[4][outrow][col] + sm.prod.red_sep[5][outrow][col] + sm.prod.red_sep[6][outrow][col] + sm.prod.red_sep[7][outrow][col]);
          fadd_llc(rp_par + (size_t)(outrow + ((split >> 2) << 3)) * E + nt * 16 + col, val);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) inc_llc(p.router_flags + 224 * 16 + (wave * 16 + nt) * 16);
      }
    }
  } else if (b < NTILE + p.M) {
    // ========================================================================
    // PHASE 1b: M RowPar Reducers (WGs 256..256+M-1) + Consumer (WG 256)
    // ========================================================================
    const int row = b - NTILE;
    if (tid == 0) {
      s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      if (row == 0) sm.r.s_next_ep = (unsigned)BLD1(rsrc(p.ctl), 12, A_SC1) + 8u;
    }
    v4f bias4 = {0.f, 0.f, 0.f, 0.f};
    int vr_val = p.M;
    if (row == 0) {
      bias4 = *reinterpret_cast<const v4f*>(p.router_bias + lane * 4);
      if (p.valid_rows) vr_val = p.valid_rows[0];
    }
    const int gcol = tid * 8;
    const v4i res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
    const v4i gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
    bar();

    epoch = s_epoch;
    const unsigned next_ep = (row == 0) ? sm.r.s_next_ep : 0u;
    par = (int)(epoch & 1u);
    const auto r_loc = rsrc(p.ipc[p.rank]);

    float s0[4], s1[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
      s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
    }
    // Local rank first (overlapped with remote xGMI), then parallel remote A_SYS payload loads!
    const int my_tl = tid >> 1;
    {
      if ((tid & 1) == 0) {
        const int foff0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + my_tl * 64;
        unsigned f0 = (unsigned)BLD1(r_loc, foff0, A_SC1);
        for (int spin = 0; f0 != epoch; spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); break; }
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
              if (spin > (1 << 22)) { trip(p, __LINE__); break; }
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
    float nf[8], am = 0.f;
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
    // Zero-barrier per-wave norm_rdy -> wakes router producers immediately!
    if (lane == 0) {
      BST1((int)epoch, rsrc(p.router_flags + (96 + par * 64 + wave * 8) * 16), (uint32_t)(row * 64), A_SC1);
    }
    // Deferred res_out + blk128 FP8-eo quant (SC1, hidden behind router GEMM!)
    *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;
    {
      const int c_blk = tid >> 4, col8 = tid & 15;
      am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2));
      am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
      const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
      if (col8 == 0) BST1(__float_as_uint(sc), rsrc(p.xs_eo), (uint32_t)(((size_t)row * NCH + c_blk) * 4), A_SC1);
      const int kb = col8 >> 2, kg_i = col8 & 3;
      const uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
      const uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
      const uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
      const uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
      const uint32_t xq_off = (uint32_t)((((size_t)row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2) * 4);
      __builtin_amdgcn_raw_buffer_store_b64((v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))}, rsrc(p.xq_eo), xq_off, 0, A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    uint32_t* bank = p.pflags + par * PF_BANK_STRIDE;
    if (tid == 0) store_llc(bank + PF_OFF_XQ_RDY + row * 16, epoch);

    if (row == 0) {
      if (tid < E) sm.cons.cnt[tid] = 0;
      if (tid == 0) sm.cons.ng_done = 0;
      const unsigned want = next_ep;
      if (tid < 32) {
        const auto r_done = rsrc(p.router_flags + 224 * 16);
        unsigned rd = (unsigned)BLD1(r_done, tid * 64, A_SC1);
        for (int spin = 0; (int)(rd - want) < 0; spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 2048) __builtin_amdgcn_s_sleep(1);
          rd = (unsigned)BLD1(r_done, tid * 64, A_SC1);
        }
      } else if (tid < 32 + p.M) {
        const int r_i = tid - 32;
        uint32_t* xp = bank + PF_OFF_XQ_RDY + r_i * 16;
        unsigned xf = load_llc(xp);
        for (int spin = 0; xf != epoch; spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 2048) __builtin_amdgcn_s_sleep(1);
          xf = load_llc(xp);
        }
      }
      bar();

      const auto rp_rsrc = rsrc(p.router_part + par * 16 * E);
      const int r_out = wave;
      if (r_out < p.M) {
        const bool valid = r_out < vr_val;
        const uint32_t off0 = (uint32_t)(((size_t)r_out * E + lane * 4) * 4);
        const uint32_t off1 = (uint32_t)(((size_t)(r_out + 8) * E + lane * 4) * 4);
        const v4f vals = __builtin_bit_cast(v4f, BLD(rp_rsrc, off0, A_SC1))
                       + __builtin_bit_cast(v4f, BLD(rp_rsrc, off1, A_SC1));
        float g0 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[0] * 1.44269504088896340736f)));
        float g1 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[1] * 1.44269504088896340736f)));
        float g2 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[2] * 1.44269504088896340736f)));
        float g3 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[3] * 1.44269504088896340736f)));
        float sc0 = g0 + bias4[0], sc1 = g1 + bias4[1], sc2 = g2 + bias4[2], sc3 = g3 + bias4[3];
        int id0 = lane * 4 + 0, id1 = lane * 4 + 1, id2 = lane * 4 + 2, id3 = lane * 4 + 3;
        auto cswap_g = [](float& a, float& b, float& ga, float& gb, int& ia, int& ib) {
          bool sw = (b > a);
          float ta = sw ? b : a, tb = sw ? a : b;
          float tga = sw ? gb : ga, tgb = sw ? ga : gb;
          int tia = sw ? ib : ia, tib = sw ? ia : ib;
          a = ta; b = tb; ga = tga; gb = tgb; ia = tia; ib = tib;
        };
        cswap_g(sc0, sc1, g0, g1, id0, id1);
        cswap_g(sc2, sc3, g2, g3, id2, id3);
        cswap_g(sc0, sc2, g0, g2, id0, id2);
        cswap_g(sc1, sc3, g1, g3, id1, id3);
        cswap_g(sc1, sc2, g1, g2, id1, id2);
        constexpr float NEG_INF = -3.402823466e+38f;
        int my_id = -1;
        unsigned my_sg_u = 0u;
#pragma unroll
        for (int slot = 0; slot < TOPK; slot++) {
          const float gm = rtr_wave64_max_dpp(sc0);
          const int win = __builtin_ctzll(__ballot(sc0 == gm));
          const int wid = __builtin_amdgcn_readlane(id0, win);
          const unsigned wg_u = __builtin_amdgcn_readlane(__float_as_uint(g0), win);
          asm("v_writelane_b32 %0, %1, %2" : "+v"(my_id) : "s"(wid), "n"(slot));
          asm("v_writelane_b32 %0, %1, %2" : "+v"(my_sg_u) : "s"(wg_u), "n"(slot));
          const bool iw = (lane == win);
          sc0 = iw ? sc1 : sc0; sc1 = iw ? sc2 : sc1; sc2 = iw ? sc3 : sc2; sc3 = iw ? NEG_INF : sc3;
          g0 = iw ? g1 : g0; g1 = iw ? g2 : g1; g2 = iw ? g3 : g2;
          id0 = iw ? id1 : id0; id1 = iw ? id2 : id1; id2 = iw ? id3 : id2;
        }
        if (lane < TOPK) {
          const float my_sg = __uint_as_float(my_sg_u);
          float total = my_sg;
          total += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0x0b1, 0xf, 0xf, true));
          total += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0x04e, 0xf, 0xf, true));
          total += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(total), 0x101f));
          const int out_id = valid ? my_id : -1;
          const float out_w = valid ? (my_sg * __builtin_amdgcn_rcpf(total + 1e-20f)) : 0.f;
          const int sidx = r_out * TOPK + lane;
          BST1(out_id, rsrc(p.ids), (uint32_t)(sidx * 4), A_SC1);
          BST1(__float_as_uint(out_w), rsrc(p.tw), (uint32_t)(sidx * 4), A_SC1);
          if ((unsigned)out_id < (unsigned)E) {
            const uint32_t pos = atomicAdd(&sm.cons.cnt[out_id], 1u);
            sm.cons.slots[out_id][pos] = (uint8_t)sidx;
          }
        }
      }
      bar();
      // ctl+12 and num_grps stores deferred until after P1_DONE (off Phase 1 critical path)
      if (tid < E) {
        const uint32_t cnt = sm.cons.cnt[tid];
        const unsigned long long bm = __ballot(cnt > 0);
        const uint32_t wcnt = (uint32_t)__popcll(bm);
        uint32_t woff = 0;
        if (lane == 0) {
          uint32_t prev = atomicAdd(&sm.cons.ng_done, (1u << 16) | wcnt);
          woff = prev & 0xffffu;
          if ((prev >> 16) == 3u) {
            s_ng = (int)(woff + wcnt);
            // num_grps stored after P1_DONE
          }
        }
        woff = RFL(woff);
        if (cnt > 0) {
          const unsigned long long lower = (lane == 0) ? 0ull : (bm & ((1ull << lane) - 1ull));
          const int g = (int)(woff + (uint32_t)__popcll(lower));
          BST1(tid, rsrc(p.grp_exp), (uint32_t)(g * 4), A_SC1);
          BST1((int)cnt, rsrc(p.grp_cnt), (uint32_t)(g * 4), A_SC1);
          const auto r_gs = rsrc(p.grp_slots);
          if (cnt == 1) {
            BST1((int)sm.cons.slots[tid][0], r_gs, (uint32_t)(g * 64), A_SC1);
          } else {
            const v4i v0 = {(int)sm.cons.slots[tid][0], (int)sm.cons.slots[tid][1],
                            (cnt > 2) ? (int)sm.cons.slots[tid][2] : 0, (cnt > 3) ? (int)sm.cons.slots[tid][3] : 0};
            __builtin_amdgcn_raw_buffer_store_b128(v0, r_gs, (uint32_t)(g * 64), 0, A_SC1);
            if (cnt > 4) {
              const v4i v1 = {(int)sm.cons.slots[tid][4], (cnt > 5) ? (int)sm.cons.slots[tid][5] : 0,
                              (cnt > 6) ? (int)sm.cons.slots[tid][6] : 0, (cnt > 7) ? (int)sm.cons.slots[tid][7] : 0};
              __builtin_amdgcn_raw_buffer_store_b128(v1, r_gs, (uint32_t)(g * 64 + 16), 0, A_SC1);
            }
          }
        }
      }
      if (tid == 0) store_llc(bank + PF_OFF_RDY_CNT, 0u);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid < 32) store_llc(bank + PF_OFF_P1_STR + tid * 16, (epoch << 8) | (uint32_t)s_ng);
      if (tid == 0) {
        BST1((int)next_ep, rsrc(p.ctl), 12, A_SC1);
        BST1(s_ng, rsrc(p.num_grps), 0, A_SC1);
      }
      if (wave < p.M) {
        const uint32_t zoff0 = (uint32_t)(((size_t)wave * E + lane * 4) * 4);
        const uint32_t zoff1 = (uint32_t)(((size_t)(wave + 8) * E + lane * 4) * 4);
        __builtin_amdgcn_raw_buffer_store_b128(((v4i){0, 0, 0, 0}), rp_rsrc, zoff0, 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b128(((v4i){0, 0, 0, 0}), rp_rsrc, zoff1, 0, A_SC1);
      }
    }
  } else {
    // Extra persistent WGs (b = 256+M .. n_wgs-1): read epoch once and sleep on Phase 1 gate
    if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
    bar();
    epoch = s_epoch;
    par = (int)(epoch & 1u);
  }

  // ==========================================================================
  // PHASE 1 -> PHASE 2 GATE (ALL 608 WGs, 1x CU L1 invalidate!)
  // ==========================================================================
  uint32_t* bank = p.pflags + par * PF_BANK_STRIDE;
  if (b != NTILE) {
    if (tid == 0) {
      uint32_t* p1ptr = bank + PF_OFF_P1_STR + (b & 31) * 16;
      unsigned f = load_llc(p1ptr);
      for (int spin = 0; (f >> 8) != (epoch & 0x00ffffffu); spin++) {
        if (spin > (1 << 22)) { trip(p, __LINE__); f = 0u; break; }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_s_sleep(1);
        f = load_llc(p1ptr);
      }
      s_ng = (int)(f & 0xffu);
      inv_l1();
    }
  } else {
    if (tid == 0) inv_l1();
  }
  bar();

  const int ng = s_ng;
  if (ng > 0) {

  // ==========================================================================
  // PHASE 2: Adaptive Zero-Sync 32-tile n16 GU (ng in 20..28, BF16 handoff)
  //          / 16-tile n32 GU (A_W=18 NT+SC1, fused k256 cnt==1)
  // ==========================================================================
  const bool use_gu16 = (I == 512 && ng >= 20 && ng <= 28) || (I == 256 && ng <= 38);
  const int total_gu = ng * (use_gu16 ? (I / 16) : GU_TILES_PER_GRP);
  const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
  const auto r_xq = rsrc(p.xq_eo), r_xs = rsrc(p.xs_eo);
  const auto r_is = rsrc(p.inter_s), r_iq = rsrc(p.inter_q);

  if (use_gu16) {
    for (int idx = b; idx < total_gu; idx += n_wgs) {
      constexpr int GU16_TILES = I / 16;
      constexpr int GU16_SHIFT = (I == 256) ? 4 : 5;
      const int g = idx >> GU16_SHIFT, n16 = idx & (GU16_TILES - 1);
      const int ks = wave;  // 8-way K-split: 2 k256 blocks per wave!
      const int e = (int)BLD1(r_ge, (uint32_t)(g * 4), 0);
      const int cnt = (int)BLD1(r_gc, (uint32_t)(g * 4), 0);
      const int tok0 = (int)BLD1(r_gs, (uint32_t)(g * 64), 0) >> 3;
      const auto rws = rsrc(p.w13_p + ((size_t)e * (I / 16) + n16) * NB_H256 * 4352);
      const int k256_start = ks * 2, k256_end = k256_start + 2;
      if (ks < 4) __builtin_amdgcn_s_setprio(1);

      if (cnt == 1) {
        float g_acc0 = 0.f, u_acc0 = 0.f;
#pragma unroll 1
        for (int k256 = k256_start; k256 < k256_end; k256++) {
          const uint32_t blk = (uint32_t)(k256 * 4352), soff = blk + lane16 * 4, woff = blk + lane * 16;
          const v4i wg0 = BLD(rws, woff + 256, A_W), wu0 = BLD(rws, woff + 1280, A_W);
          const uint32_t sg0 = (uint32_t)BLD1(rws, soff, A_W), su0 = (uint32_t)BLD1(rws, soff + 64, A_W);
          const v4i wg1 = BLD(rws, woff + 2304, A_W), wu1 = BLD(rws, woff + 3328, A_W);
          const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, A_W), su1 = (uint32_t)BLD1(rws, soff + 192, A_W);
          const int k128 = k256 * 2;
          const uint32_t aoff0 = (uint32_t)(((tok0 * NB_H128 + k128) * 4 + kg) * 32);
          const uint32_t aoff1 = (uint32_t)(((tok0 * NB_H128 + k128 + 1) * 4 + kg) * 32);
          v15_step_cnt1_k256(
              wg0, wu0, sg0, su0, BLD(r_xq, aoff0, 0), BLD(r_xq, aoff0 + 16, 0),
              __uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128) * 4), 0)),
              wg1, wu1, sg1, su1, BLD(r_xq, aoff1, 0), BLD(r_xq, aoff1 + 16, 0),
              __uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128 + 1) * 4), 0)),
              g_acc0, u_acc0);
        }
        if (kg == 0) { sm.gu16.g[ks][0][lane16] = g_acc0; sm.gu16.u[ks][0][lane16] = u_acc0; }
      } else if (cnt == 2) {
        const int tok1 = (int)BLD1(r_gs, (uint32_t)((g * 16 + 1) * 4), 0) >> 3;
        const int my_tok = (lane16 == 1) ? tok1 : tok0;
        v2f g_acc = {0.f, 0.f}, u_acc = {0.f, 0.f};
#pragma unroll 1
        for (int k256 = k256_start; k256 < k256_end; k256++) {
          const uint32_t blk = (uint32_t)(k256 * 4352), soff = blk + lane16 * 4, woff = blk + lane * 16;
          const v4i wg0 = BLD(rws, woff + 256, A_W), wu0 = BLD(rws, woff + 1280, A_W);
          const uint32_t sg0 = (uint32_t)BLD1(rws, soff, A_W), su0 = (uint32_t)BLD1(rws, soff + 64, A_W);
          const v4i wg1 = BLD(rws, woff + 2304, A_W), wu1 = BLD(rws, woff + 3328, A_W);
          const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, A_W), su1 = (uint32_t)BLD1(rws, soff + 192, A_W);
          const int k128 = k256 * 2;
          uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128) * 4 + kg) * 32);
          v15_step_cnt2(wg0, wu0, sg0, su0, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                        (v2f){__uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128) * 4), 0)),
                              __uint_as_float(BLD1(r_xs, (uint32_t)((tok1 * NB_H128 + k128) * 4), 0))}, g_acc, u_acc);
          aoff = (uint32_t)(((my_tok * NB_H128 + k128 + 1) * 4 + kg) * 32);
          v15_step_cnt2(wg1, wu1, sg1, su1, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                        (v2f){__uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128 + 1) * 4), 0)),
                              __uint_as_float(BLD1(r_xs, (uint32_t)((tok1 * NB_H128 + k128 + 1) * 4), 0))}, g_acc, u_acc);
        }
        if (kg == 0) {
          sm.gu16.g[ks][0][lane16] = g_acc[0]; sm.gu16.u[ks][0][lane16] = u_acc[0];
          sm.gu16.g[ks][1][lane16] = g_acc[1]; sm.gu16.u[ks][1][lane16] = u_acc[1];
        }
      } else {
        const int my_tok = (lane16 < cnt) ? ((int)BLD1(r_gs, (uint32_t)((g * 16 + lane16) * 4), 0) >> 3) : tok0;
        v4f g_acc = {0.f, 0.f, 0.f, 0.f}, u_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int k256 = k256_start; k256 < k256_end; k256++) {
          const uint32_t blk = (uint32_t)(k256 * 4352), soff = blk + lane16 * 4, woff = blk + lane * 16;
          const v4i wg0 = BLD(rws, woff + 256, A_W), wu0 = BLD(rws, woff + 1280, A_W);
          const uint32_t sg0 = (uint32_t)BLD1(rws, soff, A_W), su0 = (uint32_t)BLD1(rws, soff + 64, A_W);
          const v4i wg1 = BLD(rws, woff + 2304, A_W), wu1 = BLD(rws, woff + 3328, A_W);
          const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, A_W), su1 = (uint32_t)BLD1(rws, soff + 192, A_W);
          const int k128 = k256 * 2;
          uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128) * 4 + kg) * 32);
          v15_step_general(wg0, wu0, sg0, su0, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                           __uint_as_float(BLD1(r_xs, (uint32_t)((my_tok * NB_H128 + k128) * 4), 0)), kg, g_acc, u_acc);
          aoff = (uint32_t)(((my_tok * NB_H128 + k128 + 1) * 4 + kg) * 32);
          v15_step_general(wg1, wu1, sg1, su1, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                           __uint_as_float(BLD1(r_xs, (uint32_t)((my_tok * NB_H128 + k128 + 1) * 4), 0)), kg, g_acc, u_acc);
        }
        if (kg < 2) {
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const int tok = kg * 4 + r;
            if (tok < cnt) {
              sm.gu16.g[ks][tok][lane16] = g_acc[r];
              sm.gu16.u[ks][tok][lane16] = u_acc[r];
            }
          }
        }
      }
      __builtin_amdgcn_s_setprio(0);
      bar();
      // Zero-sync epilogue: reduce 8 k-splits, SiLU*up -> BF16, pack pairs via DPP, store into r_iq (64 KB exact fit!)
      const int tok = tid >> 4, col16 = tid & 15;
      if (tok < cnt) {
        const float gv = (sm.gu16.g[0][tok][col16] + sm.gu16.g[1][tok][col16] + sm.gu16.g[2][tok][col16] + sm.gu16.g[3][tok][col16])
                       + (sm.gu16.g[4][tok][col16] + sm.gu16.g[5][tok][col16] + sm.gu16.g[6][tok][col16] + sm.gu16.g[7][tok][col16]);
        const float uv = (sm.gu16.u[0][tok][col16] + sm.gu16.u[1][tok][col16] + sm.gu16.u[2][tok][col16] + sm.gu16.u[3][tok][col16])
                       + (sm.gu16.u[4][tok][col16] + sm.gu16.u[5][tok][col16] + sm.gu16.u[6][tok][col16] + sm.gu16.u[7][tok][col16]);
        const uint32_t bf = f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv);
        const uint32_t bf_hi = __builtin_amdgcn_mov_dpp(bf, 0x0b1, 0xf, 0xf, true);
        if ((col16 & 1) == 0) {
          const int slot = (int)BLD1(r_gs, (uint32_t)((g * 16 + tok) * 4), 0);
          BST1(bf | (bf_hi << 16), r_iq, (uint32_t)(((size_t)slot * (I / 2) + n16 * 8 + (col16 >> 1)) * 4), A_SC1);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        uint32_t* dptr = bank + PF_OFF_GU_DONE + g * 8;
        if (inc_ret_llc(dptr) + 1u == (uint32_t)(I / 16)) {
          store_llc(dptr, 0u);
          uint32_t qslot = inc_ret_llc(bank + PF_OFF_RDY_CNT);
          store_llc(bank + PF_OFF_GU_RDY + qslot * 8, (epoch << 8) | (uint32_t)g);
        }
      }
      if (idx + n_wgs < total_gu) bar();
    }
  } else {
    for (int idx = b; idx < total_gu; idx += n_wgs) {
      const int g = idx / GU_TILES_PER_GRP, n32 = idx - g * GU_TILES_PER_GRP;
      const int ks = wave & 3, w = wave >> 2;
      const int e = (int)BLD1(r_ge, (uint32_t)(g * 4), 0);
      const int cnt = (int)BLD1(r_gc, (uint32_t)(g * 4), 0);
      const int n16 = n32 * 2 + w;
      const int tok0 = (int)BLD1(r_gs, (uint32_t)(g * 64), 0) >> 3;
      const auto rws = rsrc(p.w13_p + ((size_t)e * (I / 16) + n16) * NB_H256 * 4352);
      const int k256_start = ks * 4, k256_end = k256_start + 4;
      if (w == 0) __builtin_amdgcn_s_setprio(1);

      if (cnt == 1) {
        float g_acc0 = 0.f, u_acc0 = 0.f;
#pragma unroll 1
        for (int k256 = k256_start; k256 < k256_end; k256++) {
          const uint32_t blk = (uint32_t)(k256 * 4352), soff = blk + lane16 * 4, woff = blk + lane * 16;
          const v4i wg0 = BLD(rws, woff + 256, A_W), wu0 = BLD(rws, woff + 1280, A_W);
          const uint32_t sg0 = (uint32_t)BLD1(rws, soff, A_W), su0 = (uint32_t)BLD1(rws, soff + 64, A_W);
          const v4i wg1 = BLD(rws, woff + 2304, A_W), wu1 = BLD(rws, woff + 3328, A_W);
          const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, A_W), su1 = (uint32_t)BLD1(rws, soff + 192, A_W);
          const int k128 = k256 * 2;
          const uint32_t aoff0 = (uint32_t)(((tok0 * NB_H128 + k128) * 4 + kg) * 32);
          const uint32_t aoff1 = (uint32_t)(((tok0 * NB_H128 + k128 + 1) * 4 + kg) * 32);
          v15_step_cnt1_k256(
              wg0, wu0, sg0, su0, BLD(r_xq, aoff0, 0), BLD(r_xq, aoff0 + 16, 0),
              __uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128) * 4), 0)),
              wg1, wu1, sg1, su1, BLD(r_xq, aoff1, 0), BLD(r_xq, aoff1 + 16, 0),
              __uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128 + 1) * 4), 0)),
              g_acc0, u_acc0);
        }
        __builtin_amdgcn_s_setprio(0);
        if (kg == 0) { sm.gu.g[ks][0][w * 16 + lane16] = g_acc0; sm.gu.u[ks][0][w * 16 + lane16] = u_acc0; }
      } else if (cnt == 2) {
        const int tok1 = (int)BLD1(r_gs, (uint32_t)((g * 16 + 1) * 4), 0) >> 3;
        const int my_tok = (lane16 == 1) ? tok1 : tok0;
        v2f g_acc = {0.f, 0.f}, u_acc = {0.f, 0.f};
#pragma unroll 1
        for (int k256 = k256_start; k256 < k256_end; k256++) {
          const uint32_t blk = (uint32_t)(k256 * 4352), soff = blk + lane16 * 4, woff = blk + lane * 16;
          const v4i wg0 = BLD(rws, woff + 256, A_W), wu0 = BLD(rws, woff + 1280, A_W);
          const uint32_t sg0 = (uint32_t)BLD1(rws, soff, A_W), su0 = (uint32_t)BLD1(rws, soff + 64, A_W);
          const v4i wg1 = BLD(rws, woff + 2304, A_W), wu1 = BLD(rws, woff + 3328, A_W);
          const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, A_W), su1 = (uint32_t)BLD1(rws, soff + 192, A_W);
          const int k128 = k256 * 2;
          uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128) * 4 + kg) * 32);
          v15_step_cnt2(wg0, wu0, sg0, su0, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                        (v2f){__uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128) * 4), 0)),
                              __uint_as_float(BLD1(r_xs, (uint32_t)((tok1 * NB_H128 + k128) * 4), 0))}, g_acc, u_acc);
          aoff = (uint32_t)(((my_tok * NB_H128 + k128 + 1) * 4 + kg) * 32);
          v15_step_cnt2(wg1, wu1, sg1, su1, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                        (v2f){__uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128 + 1) * 4), 0)),
                              __uint_as_float(BLD1(r_xs, (uint32_t)((tok1 * NB_H128 + k128 + 1) * 4), 0))}, g_acc, u_acc);
        }
        __builtin_amdgcn_s_setprio(0);
        if (kg == 0) {
          const int c0 = w * 16 + lane16;
          sm.gu.g[ks][0][c0] = g_acc[0]; sm.gu.u[ks][0][c0] = u_acc[0];
          sm.gu.g[ks][1][c0] = g_acc[1]; sm.gu.u[ks][1][c0] = u_acc[1];
        }
      } else {
        const int my_tok = (lane16 < cnt) ? ((int)BLD1(r_gs, (uint32_t)((g * 16 + lane16) * 4), 0) >> 3) : tok0;
        v4f g_acc = {0.f, 0.f, 0.f, 0.f}, u_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int k256 = k256_start; k256 < k256_end; k256++) {
          const uint32_t blk = (uint32_t)(k256 * 4352), soff = blk + lane16 * 4, woff = blk + lane * 16;
          const v4i wg0 = BLD(rws, woff + 256, A_W), wu0 = BLD(rws, woff + 1280, A_W);
          const uint32_t sg0 = (uint32_t)BLD1(rws, soff, A_W), su0 = (uint32_t)BLD1(rws, soff + 64, A_W);
          const v4i wg1 = BLD(rws, woff + 2304, A_W), wu1 = BLD(rws, woff + 3328, A_W);
          const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, A_W), su1 = (uint32_t)BLD1(rws, soff + 192, A_W);
          const int k128 = k256 * 2;
          uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128) * 4 + kg) * 32);
          v15_step_general(wg0, wu0, sg0, su0, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                           __uint_as_float(BLD1(r_xs, (uint32_t)((my_tok * NB_H128 + k128) * 4), 0)), kg, g_acc, u_acc);
          aoff = (uint32_t)(((my_tok * NB_H128 + k128 + 1) * 4 + kg) * 32);
          v15_step_general(wg1, wu1, sg1, su1, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                           __uint_as_float(BLD1(r_xs, (uint32_t)((my_tok * NB_H128 + k128 + 1) * 4), 0)), kg, g_acc, u_acc);
        }
        __builtin_amdgcn_s_setprio(0);
        if (kg < 2) {
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const int tok = kg * 4 + r;
            if (tok < cnt) {
              const int csw = (w * 16 + lane16) ^ ((tok & 4) << 2);
              sm.gu.g[ks][tok][csw] = g_acc[r];
              sm.gu.u[ks][tok][csw] = u_acc[r];
            }
          }
        }
      }
      bar();
      const int tok = tid >> 5, col32 = tid & 31;
      if (tok < cnt) {
        const int csw = (cnt <= 2) ? col32 : (col32 ^ ((tok & 4) << 2));
        const float gv = sm.gu.g[0][tok][csw] + sm.gu.g[1][tok][csw] + sm.gu.g[2][tok][csw] + sm.gu.g[3][tok][csw];
        const float uv = sm.gu.u[0][tok][csw] + sm.gu.u[1][tok][csw] + sm.gu.u[2][tok][csw] + sm.gu.u[3][tok][csw];
        const float act = bf2f(f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv));
        const float am = dpp_max32(fabsf(act));
        const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
        const int slot = (int)BLD1(r_gs, (uint32_t)((g * 16 + tok) * 4), 0);
        if (col32 == 0) BST1(__float_as_uint(sc), r_is, (uint32_t)(((size_t)slot * NB_I32 + n32) * 4), A_SC1);
        const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
        const uint32_t pk4 = pack4_fp8_swizzle(q8);
        const int kg_i = col32 >> 3, r8 = col32 & 7;
        if (r8 < 2) BST1(pk4, r_iq, (uint32_t)((((size_t)slot * NB_I128 + (n32 >> 2)) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8) * 4), A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        uint32_t* dptr = bank + PF_OFF_GU_DONE + g * 8;
        if (inc_ret_llc(dptr) + 1u == (uint32_t)GU_TILES_PER_GRP) {
          store_llc(dptr, 0u);
          uint32_t qslot = inc_ret_llc(bank + PF_OFF_RDY_CNT);
          store_llc(bank + PF_OFF_GU_RDY + qslot * 8, (epoch << 8) | (uint32_t)g);
        }
      }
    }
  }

  // ==========================================================================
  // PHASE 3: CU-Aware Ready-Queue + Adaptive 4x2 / 8x1 LDS-staged DN (0 inv_l1!)
  // ==========================================================================
  int b_dn;
  if (total_gu < n_wgs) {
    const int n_idle = n_wgs - total_gu;
    if (b >= total_gu) {
      b_dn = b - total_gu;
    } else if (n_wgs == 608 && total_gu > 304 && total_gu <= 608) {
      const int n_col = total_gu - 304;
      if (b >= n_col && b < 304) b_dn = n_idle + (b - n_col);
      else if (b < n_col) b_dn = n_idle + (304 - n_col) + b;
      else b_dn = n_idle + 304 + (b - 304);
    } else {
      b_dn = n_idle + b;
    }
  } else if (n_wgs == 608 && total_gu > n_wgs && total_gu < n_wgs + 304) {
    const int n_w2 = total_gu - n_wgs;
    const int n_lt = 304 - n_w2;
    const int n_ovf = (n_w2 > 2 * n_lt) ? (n_w2 - 2 * n_lt) : 0;
    if (b >= 304 && b < 304 + n_ovf) b_dn = b - 304;
    else if (b >= 304 + n_w2) b_dn = n_ovf + (b - (304 + n_w2));
    else if (b >= n_w2 && b < 304) b_dn = n_ovf + n_lt + (b - n_w2);
    else if (b >= 304 + n_ovf && b < 304 + n_w2) b_dn = n_ovf + 2 * n_lt + (b - (304 + n_ovf));
    else b_dn = (n_wgs - n_w2) + b;
  } else {
    b_dn = (n_wgs - 1) - b;
  }
  const auto rdst = rsrc(p.down), rtw = rsrc(p.tw);
  const auto rws_base = rsrc(p.w2_p);
  constexpr uint32_t PAIR_BYTES = (uint32_t)(NB_I128 * 2 * (1024 + 64));
  constexpr uint32_t S0_OFF = (uint32_t)(NB_I128 * 2048);
  constexpr uint32_t S1_OFF = (uint32_t)(NB_I128 * 2048 + NB_I128 * 64);
  __shared__ int s_dn_g;

  auto run_dn_phase = [&](auto dn4x2_tag) {
    constexpr bool DN4X2 = decltype(dn4x2_tag)::value;
    constexpr int DN_TILES = DN4X2 ? (H / 128) : DN_TILES_PER_GRP;
    constexpr int K_ITERS = DN4X2 ? (NB_I128 / 2) : NB_I128;
    const int total_dn = ng * DN_TILES;
    const int w4 = wave & 3, dks = wave >> 2;
    const int k_start = DN4X2 ? (dks * K_ITERS) : 0;

    for (int didx = b_dn; didx < total_dn; didx += n_wgs) {
      const int qslot = DN4X2 ? (didx >> 5) : (didx >> 4);
      const int nb = DN4X2 ? (didx & 31) : (didx & 15);
      if (tid == 0) {
        uint32_t* rptr = bank + PF_OFF_GU_RDY + qslot * 8;
        unsigned rf = load_llc(rptr);
        for (int spin = 0; (rf >> 8) != (epoch & 0x00ffffffu); spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); rf = 0xffu; break; }
          asm volatile("" ::: "memory");
          __builtin_amdgcn_s_sleep(1);
          rf = load_llc(rptr);
        }
        s_dn_g = (rf == 0xffu) ? -1 : (int)(rf & 0xffu);
      }
      bar();
      const int g = s_dn_g;
      if (g < 0 || g >= ng) { if (didx + n_wgs < total_dn) bar(); continue; }
      const int e = (int)BLD1(r_ge, (uint32_t)(g * 4), 0);
      const int cnt = (int)BLD1(r_gc, (uint32_t)(g * 4), 0);
      const int n32 = DN4X2 ? (nb * 4 + w4) : (nb * 8 + wave);
      const uint32_t soff = (uint32_t)RFL(e * (H / 32) + n32) * PAIR_BYTES;
      uint32_t s_all0 = 0u, s_all1 = 0u;
      if (NB_I128 == 4 || lane < NB_I128 * 16) {
        s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws_base, S0_OFF + (uint32_t)(lane * 4), soff, A_W);
        s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws_base, S1_OFF + (uint32_t)(lane * 4), soff, A_W);
      }

      // 1-barrier cooperative A_SC1 staging into LDS (on-the-fly BF16->FP8-eo only in DN4X2 when use_gu16!)
      if constexpr (DN4X2) {
        if (use_gu16) {
          if (tid < cnt * (I / 8)) {
            const int t = tid / (I / 8), j = tid - t * (I / 8);
            const int sl = (int)BLD1(r_gs, (uint32_t)((g * 16 + t) * 4), 0);
            if (j == 0) {
              sm.dn.slots[t] = sl;
              sm.dn.tw[t] = __uint_as_float(BLD1(rtw, (uint32_t)(sl * 4), 0));
            }
            const v4i pk = BLD(r_iq, (uint32_t)(((size_t)sl * (I / 2) + j * 4) * 4), A_SC1);
            float f[8], am = 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
              f[2 * k]     = bf2f((uint32_t)pk[k] & 0xffffu);
              f[2 * k + 1] = bf2f((uint32_t)pk[k] >> 16);
              am = fmaxf(am, fmaxf(fabsf(f[2 * k]), fabsf(f[2 * k + 1])));
            }
            am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x0b1, 0xf, 0xf, true)));
            am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x04e, 0xf, 0xf, true)));
            const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
            const int n32_i = j >> 2, kg_i = j & 3;
            if (kg_i == 0) sm.dn.is[t][n32_i] = sc;
            const uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(f[0] * inv, f[2] * inv, 0, false) & 0xffffu;
            const uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(f[4] * inv, f[6] * inv, 0, false) & 0xffffu;
            const uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(f[1] * inv, f[3] * inv, 0, false) & 0xffffu;
            const uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(f[5] * inv, f[7] * inv, 0, false) & 0xffffu;
            const int dst_u32 = (n32_i >> 2) * 32 + (kg_i * 4 + (n32_i & 3)) * 2;
            sm.dn.iq[t][dst_u32 + 0] = e01 | (e23 << 16);
            sm.dn.iq[t][dst_u32 + 1] = o01 | (o23 << 16);
          }
        } else if (tid < cnt * (I / 16)) {
          constexpr int IQ_V4 = I / 16;
          const int t = tid / IQ_V4, j = tid - t * IQ_V4;
          const int sl = (int)BLD1(r_gs, (uint32_t)((g * 16 + t) * 4), 0);
          if (j == 0) {
            sm.dn.slots[t] = sl;
            sm.dn.tw[t] = __uint_as_float(BLD1(rtw, (uint32_t)(sl * 4), 0));
          }
          *reinterpret_cast<v4i*>(&sm.dn.iq[t][j * 4]) = BLD(r_iq, (uint32_t)(((size_t)sl * (I / 4) + j * 4) * 4), A_SC1);
        } else if (tid >= 256 && tid < 256 + cnt * (NB_I32 / 4)) {
          const int k = tid - 256;
          const int t = k / (NB_I32 / 4), j = k - t * (NB_I32 / 4);
          const int sl = (int)BLD1(r_gs, (uint32_t)((g * 16 + t) * 4), 0);
          *reinterpret_cast<v4i*>(&sm.dn.is[t][j * 4]) = BLD(r_is, (uint32_t)(((size_t)sl * NB_I32 + j * 4) * 4), A_SC1);
        }
      } else {
        if (tid < cnt * (I / 16)) {
          constexpr int IQ_V4 = I / 16;
          const int t = tid / IQ_V4, j = tid - t * IQ_V4;
          const int sl = (int)BLD1(r_gs, (uint32_t)((g * 16 + t) * 4), 0);
          if (j == 0) {
            sm.dn.slots[t] = sl;
            sm.dn.tw[t] = __uint_as_float(BLD1(rtw, (uint32_t)(sl * 4), 0));
          }
          *reinterpret_cast<v4i*>(&sm.dn.iq[t][j * 4]) = BLD(r_iq, (uint32_t)(((size_t)sl * (I / 4) + j * 4) * 4), A_SC1);
        } else if (tid >= 256 && tid < 256 + cnt * (NB_I32 / 4)) {
          const int k = tid - 256;
          const int t = k / (NB_I32 / 4), j = k - t * (NB_I32 / 4);
          const int sl = (int)BLD1(r_gs, (uint32_t)((g * 16 + t) * 4), 0);
          *reinterpret_cast<v4i*>(&sm.dn.is[t][j * 4]) = BLD(r_is, (uint32_t)(((size_t)sl * NB_I32 + j * 4) * 4), A_SC1);
        }
      }
      bar();

      if (cnt == 1) {
        const int slot0 = sm.dn.slots[0];
        float accA = 0.f, accB = 0.f;
        if constexpr (DN4X2 && K_ITERS == 2) {
          const uint32_t wb0 = (uint32_t)(k_start * 2048 + lane * 16);
          const v4i wa0 = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wb0, soff, A_W);
          const v4i wb0v = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wb0 + 1024u, soff, A_W);
          const v4i wa1 = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wb0 + 2048u, soff, A_W);
          const v4i wb1v = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wb0 + 3072u, soff, A_W);
#pragma unroll
          for (int ki = 0; ki < 2; ki++) {
            const int k128 = k_start + ki;
            const v4i wa = (ki == 0) ? wa0 : wa1;
            const v4i wb = (ki == 0) ? wb0v : wb1v;
            const int a_idx = (k128 * 4 + kg) * 8;
            const v4i a01 = *reinterpret_cast<const v4i*>(&sm.dn.iq[0][a_idx]);
            const v4i a23 = *reinterpret_cast<const v4i*>(&sm.dn.iq[0][a_idx + 4]);
            const float i0 = sm.dn.is[0][k128 * 4 + 0], i1 = sm.dn.is[0][k128 * 4 + 1];
            const float i2 = sm.dn.is[0][k128 * 4 + 2], i3 = sm.dn.is[0][k128 * 4 + 3];
            const uint32_t sa = (uint32_t)__shfl(s_all0, k128 * 16 + lane16), sb = (uint32_t)__shfl(s_all1, k128 * 16 + lane16);
            const long ak0 = pack64(a01[0], a01[1]), ak1 = pack64(a01[2], a01[3]);
            const long ak2 = pack64(a23[0], a23[1]), ak3 = pack64(a23[2], a23[3]);
            const float ca0 = mfma_fp8(ak0, decode8_preshuffled((uint32_t)wa[0]), (v4f){0,0,0,0})[0];
            const float cb0 = mfma_fp8(ak0, decode8_preshuffled((uint32_t)wb[0]), (v4f){0,0,0,0})[0];
            const float ca1 = mfma_fp8(ak1, decode8_preshuffled((uint32_t)wa[1]), (v4f){0,0,0,0})[0];
            const float cb1 = mfma_fp8(ak1, decode8_preshuffled((uint32_t)wb[1]), (v4f){0,0,0,0})[0];
            const float ca2 = mfma_fp8(ak2, decode8_preshuffled((uint32_t)wa[2]), (v4f){0,0,0,0})[0];
            accA += ca0 * (e8m0_kb0(sa) * i0);
            const float cb2 = mfma_fp8(ak2, decode8_preshuffled((uint32_t)wb[2]), (v4f){0,0,0,0})[0];
            accB += cb0 * (e8m0_kb0(sb) * i0);
            const float ca3 = mfma_fp8(ak3, decode8_preshuffled((uint32_t)wa[3]), (v4f){0,0,0,0})[0];
            accA += ca1 * (e8m0_fast(sa, 1) * i1);
            const float cb3 = mfma_fp8(ak3, decode8_preshuffled((uint32_t)wb[3]), (v4f){0,0,0,0})[0];
            accB += cb1 * (e8m0_fast(sb, 1) * i1);
            accA += ca2 * (e8m0_fast(sa, 2) * i2) + ca3 * (e8m0_fast(sa, 3) * i3);
            accB += cb2 * (e8m0_fast(sb, 2) * i2) + cb3 * (e8m0_fast(sb, 3) * i3);
          }
        } else {
#pragma unroll 1
          for (int ki = 0; ki < K_ITERS; ki++) {
            const int k128 = k_start + ki;
            const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
            const v4i wa = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase, soff, A_W);
            const v4i wb = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase + 1024u, soff, A_W);
            const int a_idx = (k128 * 4 + kg) * 8;
            const v4i a01 = *reinterpret_cast<const v4i*>(&sm.dn.iq[0][a_idx]);
            const v4i a23 = *reinterpret_cast<const v4i*>(&sm.dn.iq[0][a_idx + 4]);
            const float i0 = sm.dn.is[0][k128 * 4 + 0], i1 = sm.dn.is[0][k128 * 4 + 1];
            const float i2 = sm.dn.is[0][k128 * 4 + 2], i3 = sm.dn.is[0][k128 * 4 + 3];
            const uint32_t sa = (uint32_t)__shfl(s_all0, k128 * 16 + lane16), sb = (uint32_t)__shfl(s_all1, k128 * 16 + lane16);
            const long ak0 = pack64(a01[0], a01[1]), ak1 = pack64(a01[2], a01[3]);
            const long ak2 = pack64(a23[0], a23[1]), ak3 = pack64(a23[2], a23[3]);
            const float ca0 = mfma_fp8(ak0, decode8_preshuffled((uint32_t)wa[0]), (v4f){0,0,0,0})[0];
            const float cb0 = mfma_fp8(ak0, decode8_preshuffled((uint32_t)wb[0]), (v4f){0,0,0,0})[0];
            const float ca1 = mfma_fp8(ak1, decode8_preshuffled((uint32_t)wa[1]), (v4f){0,0,0,0})[0];
            const float cb1 = mfma_fp8(ak1, decode8_preshuffled((uint32_t)wb[1]), (v4f){0,0,0,0})[0];
            const float ca2 = mfma_fp8(ak2, decode8_preshuffled((uint32_t)wa[2]), (v4f){0,0,0,0})[0];
            accA += ca0 * (e8m0_kb0(sa) * i0);
            const float cb2 = mfma_fp8(ak2, decode8_preshuffled((uint32_t)wb[2]), (v4f){0,0,0,0})[0];
            accB += cb0 * (e8m0_kb0(sb) * i0);
            const float ca3 = mfma_fp8(ak3, decode8_preshuffled((uint32_t)wa[3]), (v4f){0,0,0,0})[0];
            accA += ca1 * (e8m0_fast(sa, 1) * i1);
            const float cb3 = mfma_fp8(ak3, decode8_preshuffled((uint32_t)wb[3]), (v4f){0,0,0,0})[0];
            accB += cb1 * (e8m0_fast(sb, 1) * i1);
            accA += ca2 * (e8m0_fast(sa, 2) * i2) + ca3 * (e8m0_fast(sa, 3) * i3);
            accB += cb2 * (e8m0_fast(sb, 2) * i2) + cb3 * (e8m0_fast(sb, 3) * i3);
          }
        }
        if constexpr (DN4X2) {
          if (dks == 1 && kg == 0) {
            sm.dn.red.r0[w4][lane16][0] = accA;
            sm.dn.red.r0[w4][lane16][1] = accB;
          }
          bar();
        }
        if ((!DN4X2 || dks == 0) && kg == 0) {
          if constexpr (DN4X2) {
            accA += sm.dn.red.r0[w4][lane16][0];
            accB += sm.dn.red.r0[w4][lane16][1];
          }
          const float rwgt = sm.dn.tw[0];
          const uint32_t ha = f2bf(accA * rwgt), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb = f2bf(accB * rwgt), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
          if ((lane16 & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)slot0 * H + n32 * 32 + lane16) * 2), 0, 2);
            __builtin_amdgcn_raw_buffer_store_b32(hb | (hb_hi << 16), rdst, (uint32_t)(((size_t)slot0 * H + n32 * 32 + 16 + lane16) * 2), 0, 2);
          }
        }
      } else if (cnt == 2) {
        const int sl0 = sm.dn.slots[0], sl1 = sm.dn.slots[1];
        const int my_t = (lane16 == 1) ? 1 : 0;
        float accA0 = 0.f, accA1 = 0.f, accB0 = 0.f, accB1 = 0.f;
#pragma unroll 1
        for (int ki = 0; ki < K_ITERS; ki++) {
          const int k128 = k_start + ki;
          const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
          const v4i wa = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase, soff, A_W);
          const v4i wb = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase + 1024u, soff, A_W);
          const int a_idx = (k128 * 4 + kg) * 8;
          const v4i a01 = *reinterpret_cast<const v4i*>(&sm.dn.iq[my_t][a_idx]);
          const v4i a23 = *reinterpret_cast<const v4i*>(&sm.dn.iq[my_t][a_idx + 4]);
          const long ak[4] = {pack64(a01[0], a01[1]), pack64(a01[2], a01[3]), pack64(a23[0], a23[1]), pack64(a23[2], a23[3])};
          const uint32_t sa = (uint32_t)__shfl(s_all0, k128 * 16 + lane16);
          const uint32_t sb = (uint32_t)__shfl(s_all1, k128 * 16 + lane16);
#pragma unroll
          for (int kb = 0; kb < 4; kb++) {
            const v4f ca = mfma_fp8(ak[kb], decode8_preshuffled((uint32_t)wa[kb]), (v4f){0,0,0,0});
            const v4f cb = mfma_fp8(ak[kb], decode8_preshuffled((uint32_t)wb[kb]), (v4f){0,0,0,0});
            const float fsa = (kb == 0) ? e8m0_kb0(sa) : e8m0_fast(sa, kb);
            const float fsb = (kb == 0) ? e8m0_kb0(sb) : e8m0_fast(sb, kb);
            const float i0 = sm.dn.is[0][k128 * 4 + kb], i1 = sm.dn.is[1][k128 * 4 + kb];
            accA0 += ca[0] * (fsa * i0); accA1 += ca[1] * (fsa * i1);
            accB0 += cb[0] * (fsb * i0); accB1 += cb[1] * (fsb * i1);
          }
        }
        if constexpr (DN4X2) {
          if (dks == 1 && kg == 0) {
            sm.dn.red.r0[w4][lane16] = (v4f){accA0, accA1, accB0, accB1};
          }
          bar();
        }
        if ((!DN4X2 || dks == 0) && kg == 0) {
          if constexpr (DN4X2) {
            const v4f p1 = sm.dn.red.r0[w4][lane16];
            accA0 += p1[0]; accA1 += p1[1]; accB0 += p1[2]; accB1 += p1[3];
          }
          const float rw0 = sm.dn.tw[0], rw1 = sm.dn.tw[1];
          const uint32_t ha0 = f2bf(accA0 * rw0), ha0_hi = __builtin_amdgcn_mov_dpp(ha0, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb0 = f2bf(accB0 * rw0), hb0_hi = __builtin_amdgcn_mov_dpp(hb0, 0x0b1, 0xf, 0xf, true);
          const uint32_t ha1 = f2bf(accA1 * rw1), ha1_hi = __builtin_amdgcn_mov_dpp(ha1, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb1 = f2bf(accB1 * rw1), hb1_hi = __builtin_amdgcn_mov_dpp(hb1, 0x0b1, 0xf, 0xf, true);
          if ((lane16 & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(ha0 | (ha0_hi << 16), rdst, (uint32_t)(((size_t)sl0 * H + n32 * 32 + lane16) * 2), 0, 2);
            __builtin_amdgcn_raw_buffer_store_b32(hb0 | (hb0_hi << 16), rdst, (uint32_t)(((size_t)sl0 * H + n32 * 32 + 16 + lane16) * 2), 0, 2);
            __builtin_amdgcn_raw_buffer_store_b32(ha1 | (ha1_hi << 16), rdst, (uint32_t)(((size_t)sl1 * H + n32 * 32 + lane16) * 2), 0, 2);
            __builtin_amdgcn_raw_buffer_store_b32(hb1 | (hb1_hi << 16), rdst, (uint32_t)(((size_t)sl1 * H + n32 * 32 + 16 + lane16) * 2), 0, 2);
          }
        }
      } else {
        const int my_t = (lane16 < cnt) ? lane16 : 0;
        const int my_slot = (lane16 < cnt) ? sm.dn.slots[lane16] : -1;
        v4f acc0 = {0,0,0,0}, acc1 = {0,0,0,0};
#pragma unroll 1
        for (int ki = 0; ki < K_ITERS; ki++) {
          const int k128 = k_start + ki;
          const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
          const v4i w0 = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase, soff, A_W);
          const v4i w1 = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase + 1024u, soff, A_W);
          const int a_idx = (k128 * 4 + kg) * 8;
          const v4i a01 = *reinterpret_cast<const v4i*>(&sm.dn.iq[my_t][a_idx]);
          const v4i a23 = *reinterpret_cast<const v4i*>(&sm.dn.iq[my_t][a_idx + 4]);
          const float i0 = sm.dn.is[my_t][k128 * 4 + 0], i1 = sm.dn.is[my_t][k128 * 4 + 1];
          const float i2 = sm.dn.is[my_t][k128 * 4 + 2], i3 = sm.dn.is[my_t][k128 * 4 + 3];
          const long ak[4] = {pack64(a01[0], a01[1]), pack64(a01[2], a01[3]), pack64(a23[0], a23[1]), pack64(a23[2], a23[3])};
          const int sbase = k128 * 16 + kg * 4;
          uint32_t su0[4], su1[4];
#pragma unroll
          for (int r = 0; r < 4; r++) { su0[r] = (uint32_t)__shfl(s_all0, sbase + r); su1[r] = (uint32_t)__shfl(s_all1, sbase + r); }
          v4f c0 = mfma_fp8(decode8_preshuffled((uint32_t)w0[0]), ak[0], (v4f){0,0,0,0});
          v4f c1 = mfma_fp8(decode8_preshuffled((uint32_t)w0[1]), ak[1], (v4f){0,0,0,0});
          v4f c2 = mfma_fp8(decode8_preshuffled((uint32_t)w0[2]), ak[2], (v4f){0,0,0,0});
          v4f c3 = mfma_fp8(decode8_preshuffled((uint32_t)w0[3]), ak[3], (v4f){0,0,0,0});
#pragma unroll
          for (int r = 0; r < 4; r++) {
            acc0[r] += c0[r] * (e8m0_kb0(su0[r]) * i0) + c1[r] * (e8m0_fast(su0[r], 1) * i1)
                     + c2[r] * (e8m0_fast(su0[r], 2) * i2) + c3[r] * (e8m0_fast(su0[r], 3) * i3);
          }
          c0 = mfma_fp8(decode8_preshuffled((uint32_t)w1[0]), ak[0], (v4f){0,0,0,0});
          c1 = mfma_fp8(decode8_preshuffled((uint32_t)w1[1]), ak[1], (v4f){0,0,0,0});
          c2 = mfma_fp8(decode8_preshuffled((uint32_t)w1[2]), ak[2], (v4f){0,0,0,0});
          c3 = mfma_fp8(decode8_preshuffled((uint32_t)w1[3]), ak[3], (v4f){0,0,0,0});
#pragma unroll
          for (int r = 0; r < 4; r++) {
            acc1[r] += c0[r] * (e8m0_kb0(su1[r]) * i0) + c1[r] * (e8m0_fast(su1[r], 1) * i1)
                     + c2[r] * (e8m0_fast(su1[r], 2) * i2) + c3[r] * (e8m0_fast(su1[r], 3) * i3);
          }
        }
        if constexpr (DN4X2) {
          if (dks == 1 && my_slot >= 0) {
            sm.dn.red.r0[w4][lane] = acc0;
            sm.dn.red.r1[w4][lane] = acc1;
          }
          bar();
        }
        if ((!DN4X2 || dks == 0) && my_slot >= 0) {
          if constexpr (DN4X2) {
            acc0 += sm.dn.red.r0[w4][lane];
            acc1 += sm.dn.red.r1[w4][lane];
          }
          const float rwgt = sm.dn.tw[my_t];
          const uint32_t p00 = f2bf(acc0[0] * rwgt) | (f2bf(acc0[1] * rwgt) << 16);
          const uint32_t p01 = f2bf(acc0[2] * rwgt) | (f2bf(acc0[3] * rwgt) << 16);
          const uint32_t p10 = f2bf(acc1[0] * rwgt) | (f2bf(acc1[1] * rwgt) << 16);
          const uint32_t p11 = f2bf(acc1[2] * rwgt) | (f2bf(acc1[3] * rwgt) << 16);
          __builtin_amdgcn_raw_buffer_store_b64((v2u){p00, p01}, rdst, (uint32_t)(((size_t)my_slot * H + (n32 * 2) * 16 + kg * 4) * 2), 0, 2);
          __builtin_amdgcn_raw_buffer_store_b64((v2u){p10, p11}, rdst, (uint32_t)(((size_t)my_slot * H + (n32 * 2 + 1) * 16 + kg * 4) * 2), 0, 2);
        }
      }
      if (didx + n_wgs < total_dn) bar();
    }
  };

  if (NB_I128 >= 2 && (ng <= 32 || (I == 256 && ng <= 38))) {
    run_dn_phase(std::true_type{});
  } else {
    run_dn_phase(std::false_type{});
  }
  }
  if (tid == 0) {
    if (inc_ret_llc(p.ctl + 16) + 1u == (unsigned)n_wgs) {
      store_llc(p.ctl + 16, 0u);
      store_llc(p.ctl + 0, epoch + 1u);
    }
  }
}

// ============================================================================
// 1-Launch Persistent MiMo-V2.6 MoE Layer Kernel for M = 9..16 (bs=2 W=8, decode bs=9..16)
// Compact <= 21.8 KB LDS -> 608 WGs x 512T (2 WGs/CU), 0 spills, 0 extra VRAM!
// ============================================================================
union PersistentSharedM16 {
  struct {
    float red_sep[8][16][17];  //  8,704 B (bank-conflict-free)
  } prod;
  struct {
    float sm_ss[8];
    unsigned s_next_ep;
  } r;
  struct {
    float g[8][E];             //  8,192 B (1 pass of 8 rows at a time -> 2 passes for M=9..16)
    uint32_t cnt[E];           //  1,024 B
    uint8_t slots[E][16];      //  4,096 B
    uint32_t ng_done;          //      4 B
  } cons;                      // 13,316 B
  struct {
    float g[4][16][32];        //  8,192 B
    float u[4][16][32];        //  8,192 B
  } gu;                        // 16,384 B
  struct {
    uint32_t iq[16][128];      //  8,192 B
    float is[16][16];          //  1,024 B
    float tw[16];              //     64 B
    int slots[16];             //     64 B
  } dn;                        //  9,344 B
};

template <bool ROUTER_PACKED>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 8)))
mimo_persistent_layer_m16_kernel(Params p, int n_wgs) {
  __shared__ PersistentSharedM16 sm;
  __shared__ unsigned s_epoch;
  __shared__ int s_ng;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;
  const int lane16 = lane & 15, kg = lane >> 4;

  unsigned epoch;
  int par;

  // PHASE 1a: WGs 0..255 (Zero-LDS direct-L1 W8A16 o_proj + 8-wave IPC + 4-wave Router fadd)
  if (b < NTILE) {
    unsigned my_epoch = 0u;
    if (tid == 0) {
      my_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      s_epoch = my_epoch;
    }
    constexpr int KB_TOT = KO / 128;
    constexpr int KB_W = KB_TOT / 8;
    const int kb0 = wave * KB_W;
    const int row_c = (lane16 < p.M) ? lane16 : 0;
    const auto rx = rsrc(p.attn_out);
    const auto rw = rsrc(reinterpret_cast<const int8_t*>(p.wo_pack) + (size_t)b * KB_TOT * 2048);
    const auto rs = rsrc(p.wo_scale + (size_t)b * KB_TOT * 16);

    v4f acc = {0.f, 0.f, 0.f, 0.f};
    if constexpr (KB_W == 2) {
      const v4i w00 = BLD(rw, (kb0 + 0) * 2048 + lane * 16, A_W);
      const v4i w10 = BLD(rw, (kb0 + 0) * 2048 + 1024 + lane * 16, A_W);
      const v4i w01 = BLD(rw, (kb0 + 1) * 2048 + lane * 16, A_W);
      const v4i w11 = BLD(rw, (kb0 + 1) * 2048 + 1024 + lane * 16, A_W);
      const uint32_t sc_pk = (uint32_t)BLD1(rs, (wave * 16 + lane16) * 4, A_W);
      const int xk0 = (row_c * KO + kb0 * 128 + kg * 8) * 2;
      const v4i a0 = BLD(rx, xk0 + 0, 0), a1 = BLD(rx, xk0 + 64, 0);
      const v4i a2 = BLD(rx, xk0 + 128, 0), a3 = BLD(rx, xk0 + 192, 0);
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
      const v4i b0 = BLD(rx, xk0 + 256, 0), b1 = BLD(rx, xk0 + 320, 0);
      const v4i b2 = BLD(rx, xk0 + 384, 0), b3 = BLD(rx, xk0 + 448, 0);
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
      const v4i w00 = BLD(rw, kb0 * 2048 + lane * 16, A_W);
      const v4i w10 = BLD(rw, kb0 * 2048 + 1024 + lane * 16, A_W);
      const float ws0 = bf2f((uint32_t)p.wo_scale[(size_t)b * KB_TOT * 16 + wave * 16 + lane16]);
      const int xk0 = (row_c * KO + kb0 * 128 + kg * 8) * 2;
      const v4i a0 = BLD(rx, xk0 + 0, 0), a1 = BLD(rx, xk0 + 64, 0);
      const v4i a2 = BLD(rx, xk0 + 128, 0), a3 = BLD(rx, xk0 + 192, 0);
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
    for (int r = 0; r < 4; r++) sm.prod.red_sep[wave][kg * 4 + r][lane16] = acc[r];
    bar();

    epoch = s_epoch;
    par = (int)(epoch & 1u);

    // 8-wave parallel IPC push (2 rows/wave for M=9..16!)
    if (lane < 16) {
      const int r_loc = wave * 2 + (lane >> 3), cp = (lane & 7) * 2;
      if (r_loc < p.M) {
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
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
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

    const int split = b & 15, nt = b >> 4;
    const int k0_32 = split * 8 + wave;
    const int k0 = k0_32 * 32 + kg * 8;
    v4i rw0;
    if constexpr (ROUTER_PACKED) {
      rw0 = BLD(rsrc(p.router_w + ((size_t)nt * 128 + k0_32) * 64 * 8), lane * 16, A_W);
    } else {
      rw0 = BLD(rsrc(p.router_w), ((size_t)(nt * 16 + lane16) * H + k0) * 2, A_W);
    }

    // Wait on per-row norm_rdy for ALL M rows (stored in pflags bank + PF_OFF_XQ_RDY + row*16 with (epoch << 1) | 0 for norm_rdy?
    // Even simpler: reuse router_flags[0..255]: for M16, wave 0 polls 16 rows in router_flags[(par*128 + (split>>1)*16 + lane)*16]!)
    // Wait: router_flags has 256*16 slots total!
    // Slots 0..63*16 are free for M16 norm_rdy when using 16 rows? Wait: 2 par * 8 waves * 16 rows = 256 slots (exceeds 128 slots at 96..223)!
    // Instead: RowPar M16 reducers write 1 flag per row (16 flags/parity -> 32 slots total in bank + PF_OFF_XQ_RDY + 128? No: use router_flags[96 + par*16 + row]!)
    // Wait: router_flags[96..223]*16 has 128 slots -> 2 parity * 16 rows = 32 slots (ONLY 1 flag/row after bar(), zero conflict with M8 since M8 uses epoch-checked slots!).
    if (wave == 0 && lane < p.M) {
      const auto r_rflg = rsrc(p.router_flags + (96 + par * 16) * 16);
      unsigned nr = (unsigned)BLD1(r_rflg, lane * 64, A_SC1);
      for (int spin = 0; nr != epoch; spin++) {
        if (spin > (1 << 22)) { trip(p, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 2048) __builtin_amdgcn_s_sleep(1);
        nr = (unsigned)BLD1(r_rflg, lane * 64, A_SC1);
      }
    }
    bar();

    const v4i na = BLD(rsrc(p.norm_out), (row_c * H + k0) * 2, A_SC1);
    v4f rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(na), s01(rw0), (v4f){0.f, 0.f, 0.f, 0.f}, 0, 0, 0);
    rsum = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(na), s23(rw0), rsum, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < 4; r++) sm.prod.red_sep[wave][kg * 4 + r][lane16] = rsum[r];
    bar();

    // 4-wave parallel router fadd (rows 0..15) into 32-slot rtr_done (slots 224..255)
    if (wave < 4) {
      float* rp_par = p.router_part + par * 16 * E;
      const int col = lane & 15, outrow = wave * 4 + (lane >> 4);
      if (outrow < p.M) {
        const float val = (sm.prod.red_sep[0][outrow][col] + sm.prod.red_sep[1][outrow][col] + sm.prod.red_sep[2][outrow][col] + sm.prod.red_sep[3][outrow][col])
                        + (sm.prod.red_sep[4][outrow][col] + sm.prod.red_sep[5][outrow][col] + sm.prod.red_sep[6][outrow][col] + sm.prod.red_sep[7][outrow][col]);
        fadd_llc(rp_par + (size_t)outrow * E + nt * 16 + col, val);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (wave == 0 && lane < 2) inc_llc(p.router_flags + 224 * 16 + (lane * 16 + nt) * 16);
  } else if (b < NTILE + p.M) {
    // PHASE 1b: M RowPar Reducers (WGs 256..256+M-1) + Consumer (WG 256)
    const int row = b - NTILE;
    if (tid == 0) {
      s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      if (row == 0) sm.r.s_next_ep = (unsigned)BLD1(rsrc(p.ctl), 12, A_SC1) + 16u;
    }
    v4f bias4 = {0.f, 0.f, 0.f, 0.f};
    int vr_val = p.M;
    if (row == 0) {
      bias4 = *reinterpret_cast<const v4f*>(p.router_bias + lane * 4);
      if (p.valid_rows) vr_val = p.valid_rows[0];
    }
    const int gcol = tid * 8;
    const v4i res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
    const v4i gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
    bar();

    epoch = s_epoch;
    const unsigned next_ep = (row == 0) ? sm.r.s_next_ep : 0u;
    par = (int)(epoch & 1u);
    const auto r_loc = rsrc(p.ipc[p.rank]);

    float s0[4], s1[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
      s1[i] = bf2f((uint32_t)res_pk[i] >> 16);
    }
    const int my_tl = tid >> 1;
    {
      const int foff0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + FAST16_FLAG_OFF + my_tl * 64;
      unsigned f0 = (unsigned)BLD1(r_loc, foff0, A_SC1);
      for (int spin = 0; f0 != epoch; spin++) {
        if (spin > (1 << 22)) { trip(p, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        f0 = (unsigned)BLD1(r_loc, foff0, A_SC1);
      }
      const int off0 = par * SLOT_BYTES + p.rank * PEER_STRIDE + (row * H + gcol) * 2;
      const v4i pk0 = BLD(r_loc, off0, A_SC1);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        s0[i] += bf2f((uint32_t)pk0[i] & 0xffffu);
        s1[i] += bf2f((uint32_t)pk0[i] >> 16);
      }
    }
    if (p.tp > 1) {
#pragma unroll
      for (int d = 1; d < TP; d++) {
        if (d < p.tp) {
          const int src = (p.rank + d) % p.tp;
          const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FAST16_FLAG_OFF + my_tl * 64;
          unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
          for (int spin = 0; f != epoch; spin++) {
            if (spin > (1 << 22)) { trip(p, __LINE__); break; }
            asm volatile("" ::: "memory");
            if (spin >= 512) __builtin_amdgcn_s_sleep(1);
            f = (unsigned)BLD1(r_loc, foff, A_SYS);
          }
        }
      }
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
    float nf[8], am = 0.f;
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
    bar();
    if (tid == 0) {
      BST1((int)epoch, rsrc(p.router_flags + (96 + par * 16) * 16), (uint32_t)(row * 64), A_SC1);
    }
    *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;
    {
      const int c_blk = tid >> 4, col8 = tid & 15;
      am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2));
      am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
      const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
      if (col8 == 0) BST1(__float_as_uint(sc), rsrc(p.xs_eo), (uint32_t)(((size_t)row * NCH + c_blk) * 4), A_SC1);
      const int kb = col8 >> 2, kg_i = col8 & 3;
      const uint32_t e01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0, false) & 0xffffu;
      const uint32_t e23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, 0, false) & 0xffffu;
      const uint32_t o01 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0, false) & 0xffffu;
      const uint32_t o23 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, 0, false) & 0xffffu;
      const uint32_t xq_off = (uint32_t)((((size_t)row * NCH + c_blk) * 32 + (kg_i * 4 + kb) * 2) * 4);
      __builtin_amdgcn_raw_buffer_store_b64((v2i){(int)(e01 | (e23 << 16)), (int)(o01 | (o23 << 16))}, rsrc(p.xq_eo), xq_off, 0, A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    uint32_t* bank = p.pflags + par * PF_BANK_STRIDE;
    if (tid == 0) store_llc(bank + PF_OFF_XQ_RDY + row * 16, epoch);

    if (row == 0) {
      if (tid < E) sm.cons.cnt[tid] = 0;
      if (tid == 0) sm.cons.ng_done = 0;
      const unsigned want = next_ep;
      if (tid < 32) {
        const auto r_done = rsrc(p.router_flags + 224 * 16);
        unsigned rd = (unsigned)BLD1(r_done, tid * 64, A_SC1);
        for (int spin = 0; (int)(rd - want) < 0; spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 2048) __builtin_amdgcn_s_sleep(1);
          rd = (unsigned)BLD1(r_done, tid * 64, A_SC1);
        }
      } else if (tid < 32 + p.M) {
        const int r_i = tid - 32;
        uint32_t* xp = bank + PF_OFF_XQ_RDY + r_i * 16;
        unsigned xf = load_llc(xp);
        for (int spin = 0; xf != epoch; spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 2048) __builtin_amdgcn_s_sleep(1);
          xf = load_llc(xp);
        }
      }
      bar();

      const auto rp_rsrc = rsrc(p.router_part + par * 16 * E);
      for (int r_out = wave; r_out < p.M; r_out += 8) {
        const bool valid = r_out < vr_val;
        const uint32_t off = (uint32_t)(((size_t)r_out * E + lane * 4) * 4);
        const v4f vals = __builtin_bit_cast(v4f, BLD(rp_rsrc, off, A_SC1));
        float g0 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[0] * 1.44269504088896340736f)));
        float g1 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[1] * 1.44269504088896340736f)));
        float g2 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[2] * 1.44269504088896340736f)));
        float g3 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[3] * 1.44269504088896340736f)));
        float sc0 = g0 + bias4[0], sc1 = g1 + bias4[1], sc2 = g2 + bias4[2], sc3 = g3 + bias4[3];
        int id0 = lane * 4 + 0, id1 = lane * 4 + 1, id2 = lane * 4 + 2, id3 = lane * 4 + 3;
        auto cswap_g = [](float& a, float& b, float& ga, float& gb, int& ia, int& ib) {
          bool sw = (b > a);
          float ta = sw ? b : a, tb = sw ? a : b;
          float tga = sw ? gb : ga, tgb = sw ? ga : gb;
          int tia = sw ? ib : ia, tib = sw ? ia : ib;
          a = ta; b = tb; ga = tga; gb = tgb; ia = tia; ib = tib;
        };
        cswap_g(sc0, sc1, g0, g1, id0, id1);
        cswap_g(sc2, sc3, g2, g3, id2, id3);
        cswap_g(sc0, sc2, g0, g2, id0, id2);
        cswap_g(sc1, sc3, g1, g3, id1, id3);
        cswap_g(sc1, sc2, g1, g2, id1, id2);
        constexpr float NEG_INF = -3.402823466e+38f;
        int my_id = -1;
        unsigned my_sg_u = 0u;
#pragma unroll
        for (int slot = 0; slot < TOPK; slot++) {
          const float gm = rtr_wave64_max_dpp(sc0);
          const int win = __builtin_ctzll(__ballot(sc0 == gm));
          const int wid = __builtin_amdgcn_readlane(id0, win);
          const unsigned wg_u = __builtin_amdgcn_readlane(__float_as_uint(g0), win);
          asm("v_writelane_b32 %0, %1, %2" : "+v"(my_id) : "s"(wid), "n"(slot));
          asm("v_writelane_b32 %0, %1, %2" : "+v"(my_sg_u) : "s"(wg_u), "n"(slot));
          const bool iw = (lane == win);
          sc0 = iw ? sc1 : sc0; sc1 = iw ? sc2 : sc1; sc2 = iw ? sc3 : sc2; sc3 = iw ? NEG_INF : sc3;
          g0 = iw ? g1 : g0; g1 = iw ? g2 : g1; g2 = iw ? g3 : g2;
          id0 = iw ? id1 : id0; id1 = iw ? id2 : id1; id2 = iw ? id3 : id2;
        }
        if (lane < TOPK) {
          const float my_sg = __uint_as_float(my_sg_u);
          float total = my_sg;
          total += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0x0b1, 0xf, 0xf, true));
          total += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0x04e, 0xf, 0xf, true));
          total += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(total), 0x101f));
          const int out_id = valid ? my_id : -1;
          const float out_w = valid ? (my_sg * __builtin_amdgcn_rcpf(total + 1e-20f)) : 0.f;
          const int sidx = r_out * TOPK + lane;
          BST1(out_id, rsrc(p.ids), (uint32_t)(sidx * 4), A_SC1);
          BST1(__float_as_uint(out_w), rsrc(p.tw), (uint32_t)(sidx * 4), A_SC1);
          if ((unsigned)out_id < (unsigned)E) {
            const uint32_t pos = atomicAdd(&sm.cons.cnt[out_id], 1u);
            sm.cons.slots[out_id][pos] = (uint8_t)sidx;
          }
        }
      }
      bar();
      if (tid == 0) BST1((int)next_ep, rsrc(p.ctl), 12, A_SC1);
      if (tid < E) {
        const uint32_t cnt = sm.cons.cnt[tid];
        const unsigned long long bm = __ballot(cnt > 0);
        const uint32_t wcnt = (uint32_t)__popcll(bm);
        uint32_t woff = 0;
        if (lane == 0) {
          uint32_t prev = atomicAdd(&sm.cons.ng_done, (1u << 16) | wcnt);
          woff = prev & 0xffffu;
          if ((prev >> 16) == 3u) {
            BST1((int)(woff + wcnt), rsrc(p.num_grps), 0, A_SC1);
            s_ng = (int)(woff + wcnt);
          }
        }
        woff = RFL(woff);
        if (cnt > 0) {
          const unsigned long long lower = (lane == 0) ? 0ull : (bm & ((1ull << lane) - 1ull));
          const int g = (int)(woff + (uint32_t)__popcll(lower));
          BST1(tid, rsrc(p.grp_exp), (uint32_t)(g * 4), A_SC1);
          BST1((int)cnt, rsrc(p.grp_cnt), (uint32_t)(g * 4), A_SC1);
          const auto r_gs = rsrc(p.grp_slots);
          if (cnt == 1) {
            BST1((int)sm.cons.slots[tid][0], r_gs, (uint32_t)(g * 64), A_SC1);
          } else {
            const v4i v0 = {(int)sm.cons.slots[tid][0], (int)sm.cons.slots[tid][1],
                            (cnt > 2) ? (int)sm.cons.slots[tid][2] : 0, (cnt > 3) ? (int)sm.cons.slots[tid][3] : 0};
            __builtin_amdgcn_raw_buffer_store_b128(v0, r_gs, (uint32_t)(g * 64), 0, A_SC1);
            if (cnt > 4) {
              const v4i v1 = {(int)sm.cons.slots[tid][4], (cnt > 5) ? (int)sm.cons.slots[tid][5] : 0,
                              (cnt > 6) ? (int)sm.cons.slots[tid][6] : 0, (cnt > 7) ? (int)sm.cons.slots[tid][7] : 0};
              __builtin_amdgcn_raw_buffer_store_b128(v1, r_gs, (uint32_t)(g * 64 + 16), 0, A_SC1);
              if (cnt > 8) {
#pragma clang loop vectorize(disable) unroll(disable)
                for (uint32_t i = 8; i < cnt; i++) {
                  BST1((int)sm.cons.slots[tid][i], r_gs, (uint32_t)((g * 16 + i) * 4), A_SC1);
                }
              }
            }
          }
        }
      }
      if (tid == 0) store_llc(bank + PF_OFF_RDY_CNT, 0u);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid < 32) store_llc(bank + PF_OFF_P1_STR + tid * 16, (epoch << 8) | (uint32_t)s_ng);
      for (int rz = wave; rz < p.M; rz += 8) {
        __builtin_amdgcn_raw_buffer_store_b128(((v4i){0, 0, 0, 0}), rp_rsrc, (uint32_t)(((size_t)rz * E + lane * 4) * 4), 0, A_SC1);
      }
    }
  } else {
    if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
    bar();
    epoch = s_epoch;
    par = (int)(epoch & 1u);
  }

  // PHASE 1 -> PHASE 2 GATE
  uint32_t* bank = p.pflags + par * PF_BANK_STRIDE;
  if (b != NTILE) {
    if (tid == 0) {
      uint32_t* p1ptr = bank + PF_OFF_P1_STR + (b & 31) * 16;
      unsigned f = load_llc(p1ptr);
      for (int spin = 0; (f >> 8) != (epoch & 0x00ffffffu); spin++) {
        if (spin > (1 << 22)) { trip(p, __LINE__); break; }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_s_sleep(1);
        f = load_llc(p1ptr);
      }
      s_ng = (int)(f & 0xffu);
      inv_l1();
    }
  } else {
    if (tid == 0) inv_l1();
  }
  bar();

  const int ng = s_ng;
  if (ng > 0) {

  // PHASE 2: v14_gu_fp8 (cnt = 1..16, 16 tiles/group)
  const int total_gu = ng * GU_TILES_PER_GRP;
  const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
  const auto r_xq = rsrc(p.xq_eo), r_xs = rsrc(p.xs_eo);
  const auto r_is = rsrc(p.inter_s), r_iq = rsrc(p.inter_q);

  for (int idx = b; idx < total_gu; idx += n_wgs) {
    const int g = idx / GU_TILES_PER_GRP, n32 = idx - g * GU_TILES_PER_GRP;
    const int ks = wave & 3, w = wave >> 2;
    const int e = (int)BLD1(r_ge, (uint32_t)(g * 4), 0);
    const int cnt = (int)BLD1(r_gc, (uint32_t)(g * 4), 0);
    const int n16 = n32 * 2 + w;
    const int tok0 = (int)BLD1(r_gs, (uint32_t)(g * 64), 0) >> 3;
    const auto rws = rsrc(p.w13_p + ((size_t)e * (I / 16) + n16) * NB_H256 * 4352);
    const int k256_start = ks * 4, k256_end = k256_start + 4;
    if (w == 0) __builtin_amdgcn_s_setprio(1);

    if (cnt == 1) {
      float g_acc0 = 0.f, u_acc0 = 0.f;
#pragma unroll 1
      for (int k256 = k256_start; k256 < k256_end; k256++) {
        const uint32_t blk = (uint32_t)(k256 * 4352), soff = blk + lane16 * 4, woff = blk + lane * 16;
        const v4i wg0 = BLD(rws, woff + 256, A_W), wu0 = BLD(rws, woff + 1280, A_W);
        const uint32_t sg0 = (uint32_t)BLD1(rws, soff, A_W), su0 = (uint32_t)BLD1(rws, soff + 64, A_W);
        const v4i wg1 = BLD(rws, woff + 2304, A_W), wu1 = BLD(rws, woff + 3328, A_W);
        const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, A_W), su1 = (uint32_t)BLD1(rws, soff + 192, A_W);
        const int k128 = k256 * 2;
        const uint32_t aoff0 = (uint32_t)(((tok0 * NB_H128 + k128) * 4 + kg) * 32);
        const uint32_t aoff1 = (uint32_t)(((tok0 * NB_H128 + k128 + 1) * 4 + kg) * 32);
        v15_step_cnt1_k256(
            wg0, wu0, sg0, su0, BLD(r_xq, aoff0, 0), BLD(r_xq, aoff0 + 16, 0),
            __uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128) * 4), 0)),
            wg1, wu1, sg1, su1, BLD(r_xq, aoff1, 0), BLD(r_xq, aoff1 + 16, 0),
            __uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128 + 1) * 4), 0)),
            g_acc0, u_acc0);
      }
      __builtin_amdgcn_s_setprio(0);
      if (kg == 0) { sm.gu.g[ks][0][w * 16 + lane16] = g_acc0; sm.gu.u[ks][0][w * 16 + lane16] = u_acc0; }
    } else if (cnt == 2) {
      const int tok1 = (int)BLD1(r_gs, (uint32_t)((g * 16 + 1) * 4), 0) >> 3;
      const int my_tok = (lane16 == 1) ? tok1 : tok0;
      v2f g_acc = {0.f, 0.f}, u_acc = {0.f, 0.f};
#pragma unroll 1
      for (int k256 = k256_start; k256 < k256_end; k256++) {
        const uint32_t blk = (uint32_t)(k256 * 4352), soff = blk + lane16 * 4, woff = blk + lane * 16;
        const v4i wg0 = BLD(rws, woff + 256, A_W), wu0 = BLD(rws, woff + 1280, A_W);
        const uint32_t sg0 = (uint32_t)BLD1(rws, soff, A_W), su0 = (uint32_t)BLD1(rws, soff + 64, A_W);
        const v4i wg1 = BLD(rws, woff + 2304, A_W), wu1 = BLD(rws, woff + 3328, A_W);
        const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, A_W), su1 = (uint32_t)BLD1(rws, soff + 192, A_W);
        const int k128 = k256 * 2;
        uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128) * 4 + kg) * 32);
        v15_step_cnt2(wg0, wu0, sg0, su0, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                      (v2f){__uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128) * 4), 0)),
                            __uint_as_float(BLD1(r_xs, (uint32_t)((tok1 * NB_H128 + k128) * 4), 0))}, g_acc, u_acc);
        aoff = (uint32_t)(((my_tok * NB_H128 + k128 + 1) * 4 + kg) * 32);
        v15_step_cnt2(wg1, wu1, sg1, su1, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                      (v2f){__uint_as_float(BLD1(r_xs, (uint32_t)((tok0 * NB_H128 + k128 + 1) * 4), 0)),
                            __uint_as_float(BLD1(r_xs, (uint32_t)((tok1 * NB_H128 + k128 + 1) * 4), 0))}, g_acc, u_acc);
      }
      __builtin_amdgcn_s_setprio(0);
      if (kg == 0) {
        const int c0 = w * 16 + lane16;
        sm.gu.g[ks][0][c0] = g_acc[0]; sm.gu.u[ks][0][c0] = u_acc[0];
        sm.gu.g[ks][1][c0] = g_acc[1]; sm.gu.u[ks][1][c0] = u_acc[1];
      }
    } else {
      const int my_tok = (lane16 < cnt) ? ((int)BLD1(r_gs, (uint32_t)((g * 16 + lane16) * 4), 0) >> 3) : tok0;
      v4f g_acc = {0.f, 0.f, 0.f, 0.f}, u_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
      for (int k256 = k256_start; k256 < k256_end; k256++) {
        const uint32_t blk = (uint32_t)(k256 * 4352), soff = blk + lane16 * 4, woff = blk + lane * 16;
        const v4i wg0 = BLD(rws, woff + 256, A_W), wu0 = BLD(rws, woff + 1280, A_W);
        const uint32_t sg0 = (uint32_t)BLD1(rws, soff, A_W), su0 = (uint32_t)BLD1(rws, soff + 64, A_W);
        const v4i wg1 = BLD(rws, woff + 2304, A_W), wu1 = BLD(rws, woff + 3328, A_W);
        const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, A_W), su1 = (uint32_t)BLD1(rws, soff + 192, A_W);
        const int k128 = k256 * 2;
        uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128) * 4 + kg) * 32);
        v15_step_general(wg0, wu0, sg0, su0, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                         __uint_as_float(BLD1(r_xs, (uint32_t)((my_tok * NB_H128 + k128) * 4), 0)), kg, g_acc, u_acc);
        aoff = (uint32_t)(((my_tok * NB_H128 + k128 + 1) * 4 + kg) * 32);
        v15_step_general(wg1, wu1, sg1, su1, BLD(r_xq, aoff, 0), BLD(r_xq, aoff + 16, 0),
                         __uint_as_float(BLD1(r_xs, (uint32_t)((my_tok * NB_H128 + k128 + 1) * 4), 0)), kg, g_acc, u_acc);
      }
      __builtin_amdgcn_s_setprio(0);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int tok = kg * 4 + r;
        if (tok < cnt) {
          const int csw = (w * 16 + lane16) ^ ((tok & 4) << 2);
          sm.gu.g[ks][tok][csw] = g_acc[r];
          sm.gu.u[ks][tok][csw] = u_acc[r];
        }
      }
    }
    bar();
    const int tok = tid >> 5, col32 = tid & 31;  // 512 / 32 = 16 tokens in 1 pass!
    if (tok < cnt) {
      const int csw = (cnt <= 2) ? col32 : (col32 ^ ((tok & 4) << 2));
      const float gv = sm.gu.g[0][tok][csw] + sm.gu.g[1][tok][csw] + sm.gu.g[2][tok][csw] + sm.gu.g[3][tok][csw];
      const float uv = sm.gu.u[0][tok][csw] + sm.gu.u[1][tok][csw] + sm.gu.u[2][tok][csw] + sm.gu.u[3][tok][csw];
      const float act = bf2f(f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv));
      const float am = dpp_max32(fabsf(act));
      const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
      const int slot = (int)BLD1(r_gs, (uint32_t)((g * 16 + tok) * 4), 0);
      if (col32 == 0) BST1(__float_as_uint(sc), r_is, (uint32_t)(((size_t)slot * NB_I32 + n32) * 4), A_SC1);
      const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
      const uint32_t pk4 = pack4_fp8_swizzle(q8);
      const int kg_i = col32 >> 3, r8 = col32 & 7;
      if (r8 < 2) BST1(pk4, r_iq, (uint32_t)((((size_t)slot * NB_I128 + (n32 >> 2)) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8) * 4), A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      uint32_t* dptr = bank + PF_OFF_GU_DONE + g * 8;
      if (inc_ret_llc(dptr) + 1u == (uint32_t)GU_TILES_PER_GRP) {
        store_llc(dptr, 0u);
        uint32_t qslot = inc_ret_llc(bank + PF_OFF_RDY_CNT);
        store_llc(bank + PF_OFF_GU_RDY + qslot * 8, (epoch << 8) | (uint32_t)g);
      }
    }
  }

  // PHASE 3: Ready-Queue LDS-staged DN16 (supports cnt = 1..16!)
  const int total_dn = ng * DN_TILES_PER_GRP;
  int b_dn;
  if (total_gu < n_wgs) {
    const int n_idle = n_wgs - total_gu;
    if (b >= total_gu) b_dn = b - total_gu;
    else b_dn = n_idle + b;
  } else {
    b_dn = (n_wgs - 1) - b;
  }
  const auto rdst = rsrc(p.down), rtw = rsrc(p.tw);
  const auto rws_base = rsrc(p.w2_p);
  constexpr uint32_t PAIR_BYTES = (uint32_t)(NB_I128 * 2 * (1024 + 64));
  constexpr uint32_t S0_OFF = (uint32_t)(NB_I128 * 2048);
  constexpr uint32_t S1_OFF = (uint32_t)(NB_I128 * 2048 + NB_I128 * 64);
  __shared__ int s_dn_g;

  for (int didx = b_dn; didx < total_dn; didx += n_wgs) {
    const int qslot = didx >> 4, nb8 = didx & 15;
    if (tid == 0) {
      uint32_t* rptr = bank + PF_OFF_GU_RDY + qslot * 8;
      unsigned rf = load_llc(rptr);
      for (int spin = 0; (rf >> 8) != (epoch & 0x00ffffffu); spin++) {
        if (spin > (1 << 22)) { trip(p, __LINE__); rf = 0xffu; break; }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_s_sleep(1);
        rf = load_llc(rptr);
      }
      s_dn_g = (rf == 0xffu) ? -1 : (int)(rf & 0xffu);
    }
    bar();
    const int g = s_dn_g;
    if (g < 0 || g >= ng) { if (didx + n_wgs < total_dn) bar(); continue; }
    const int e = (int)BLD1(r_ge, (uint32_t)(g * 4), 0);
    const int cnt = (int)BLD1(r_gc, (uint32_t)(g * 4), 0);
    const int n32 = nb8 * 8 + wave;
    const uint32_t soff = (uint32_t)RFL(e * (H / 32) + n32) * PAIR_BYTES;
    uint32_t s_all0 = 0u, s_all1 = 0u;
    if (NB_I128 == 4 || lane < NB_I128 * 16) {
      s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws_base, S0_OFF + (uint32_t)(lane * 4), soff, A_W);
      s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws_base, S1_OFF + (uint32_t)(lane * 4), soff, A_W);
    }

    // 1-barrier cooperative A_SC1 staging for cnt up to 16 (IQ_V4 = I/16 = 32 TP4 / 16 TP8)
    if (tid < cnt * (I / 16)) {
      constexpr int IQ_V4 = I / 16;
      const int t = tid / IQ_V4, j = tid - t * IQ_V4;
      const int sl = (int)BLD1(r_gs, (uint32_t)((g * 16 + t) * 4), 0);
      if (j == 0) {
        sm.dn.slots[t] = sl;
        sm.dn.tw[t] = __uint_as_float(BLD1(rtw, (uint32_t)(sl * 4), 0));
      }
      *reinterpret_cast<v4i*>(&sm.dn.iq[t][j * 4]) = BLD(r_iq, (uint32_t)(((size_t)sl * (I / 4) + j * 4) * 4), A_SC1);
    }
    if (tid < cnt * (NB_I32 / 4)) {
      const int t = tid / (NB_I32 / 4), j = tid - t * (NB_I32 / 4);
      const int sl = (int)BLD1(r_gs, (uint32_t)((g * 16 + t) * 4), 0);
      *reinterpret_cast<v4i*>(&sm.dn.is[t][j * 4]) = BLD(r_is, (uint32_t)(((size_t)sl * NB_I32 + j * 4) * 4), A_SC1);
    }
    bar();

    if (cnt == 1) {
      const int slot0 = sm.dn.slots[0];
      float accA = 0.f, accB = 0.f;
      v4i p_wa = __builtin_amdgcn_raw_buffer_load_b128(rws_base, (uint32_t)(lane * 16), soff, A_W);
      v4i p_wb = __builtin_amdgcn_raw_buffer_load_b128(rws_base, (uint32_t)(lane * 16) + 1024u, soff, A_W);
#pragma unroll 1
      for (int k128 = 0; k128 < NB_I128; k128++) {
        const v4i wa = p_wa, wb = p_wb;
        if (k128 + 1 < NB_I128) {
          const uint32_t wnext = (uint32_t)((k128 + 1) * 2048 + lane * 16);
          p_wa = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wnext, soff, A_W);
          p_wb = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wnext + 1024u, soff, A_W);
        }
        const int a_idx = (k128 * 4 + kg) * 8;
        const v4i a01 = *reinterpret_cast<const v4i*>(&sm.dn.iq[0][a_idx]);
        const v4i a23 = *reinterpret_cast<const v4i*>(&sm.dn.iq[0][a_idx + 4]);
        const float i0 = sm.dn.is[0][k128 * 4 + 0], i1 = sm.dn.is[0][k128 * 4 + 1];
        const float i2 = sm.dn.is[0][k128 * 4 + 2], i3 = sm.dn.is[0][k128 * 4 + 3];
        const uint32_t sa = (uint32_t)__shfl(s_all0, k128 * 16 + lane16), sb = (uint32_t)__shfl(s_all1, k128 * 16 + lane16);
        const long ak0 = pack64(a01[0], a01[1]), ak1 = pack64(a01[2], a01[3]);
        const long ak2 = pack64(a23[0], a23[1]), ak3 = pack64(a23[2], a23[3]);
        const float ca0 = mfma_fp8(ak0, decode8_preshuffled((uint32_t)wa[0]), (v4f){0,0,0,0})[0];
        const float cb0 = mfma_fp8(ak0, decode8_preshuffled((uint32_t)wb[0]), (v4f){0,0,0,0})[0];
        const float ca1 = mfma_fp8(ak1, decode8_preshuffled((uint32_t)wa[1]), (v4f){0,0,0,0})[0];
        const float cb1 = mfma_fp8(ak1, decode8_preshuffled((uint32_t)wb[1]), (v4f){0,0,0,0})[0];
        const float ca2 = mfma_fp8(ak2, decode8_preshuffled((uint32_t)wa[2]), (v4f){0,0,0,0})[0];
        accA += ca0 * (e8m0_kb0(sa) * i0);
        const float cb2 = mfma_fp8(ak2, decode8_preshuffled((uint32_t)wb[2]), (v4f){0,0,0,0})[0];
        accB += cb0 * (e8m0_kb0(sb) * i0);
        const float ca3 = mfma_fp8(ak3, decode8_preshuffled((uint32_t)wa[3]), (v4f){0,0,0,0})[0];
        accA += ca1 * (e8m0_fast(sa, 1) * i1);
        const float cb3 = mfma_fp8(ak3, decode8_preshuffled((uint32_t)wb[3]), (v4f){0,0,0,0})[0];
        accB += cb1 * (e8m0_fast(sb, 1) * i1);
        accA += ca2 * (e8m0_fast(sa, 2) * i2) + ca3 * (e8m0_fast(sa, 3) * i3);
        accB += cb2 * (e8m0_fast(sb, 2) * i2) + cb3 * (e8m0_fast(sb, 3) * i3);
      }
      if (kg == 0) {
        const float rwgt = sm.dn.tw[0];
        const uint32_t ha = f2bf(accA * rwgt), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
        const uint32_t hb = f2bf(accB * rwgt), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
        if ((lane16 & 1) == 0) {
          __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)slot0 * H + n32 * 32 + lane16) * 2), 0, 2);
          __builtin_amdgcn_raw_buffer_store_b32(hb | (hb_hi << 16), rdst, (uint32_t)(((size_t)slot0 * H + n32 * 32 + 16 + lane16) * 2), 0, 2);
        }
      }
    } else if (cnt == 2) {
      const int sl0 = sm.dn.slots[0], sl1 = sm.dn.slots[1];
      const int my_t = (lane16 == 1) ? 1 : 0;
      float accA0 = 0.f, accA1 = 0.f, accB0 = 0.f, accB1 = 0.f;
#pragma unroll 1
      for (int k128 = 0; k128 < NB_I128; k128++) {
        const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
        const v4i wa = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase, soff, A_W);
        const v4i wb = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase + 1024u, soff, A_W);
        const int a_idx = (k128 * 4 + kg) * 8;
        const v4i a01 = *reinterpret_cast<const v4i*>(&sm.dn.iq[my_t][a_idx]);
        const v4i a23 = *reinterpret_cast<const v4i*>(&sm.dn.iq[my_t][a_idx + 4]);
        const long ak[4] = {pack64(a01[0], a01[1]), pack64(a01[2], a01[3]), pack64(a23[0], a23[1]), pack64(a23[2], a23[3])};
        const uint32_t sa = (uint32_t)__shfl(s_all0, k128 * 16 + lane16);
        const uint32_t sb = (uint32_t)__shfl(s_all1, k128 * 16 + lane16);
#pragma unroll
        for (int kb = 0; kb < 4; kb++) {
          const v4f ca = mfma_fp8(ak[kb], decode8_preshuffled((uint32_t)wa[kb]), (v4f){0,0,0,0});
          const v4f cb = mfma_fp8(ak[kb], decode8_preshuffled((uint32_t)wb[kb]), (v4f){0,0,0,0});
          const float fsa = (kb == 0) ? e8m0_kb0(sa) : e8m0_fast(sa, kb);
          const float fsb = (kb == 0) ? e8m0_kb0(sb) : e8m0_fast(sb, kb);
          const float i0 = sm.dn.is[0][k128 * 4 + kb], i1 = sm.dn.is[1][k128 * 4 + kb];
          accA0 += ca[0] * (fsa * i0); accA1 += ca[1] * (fsa * i1);
          accB0 += cb[0] * (fsb * i0); accB1 += cb[1] * (fsb * i1);
        }
      }
      if (kg == 0) {
        const float rw0 = sm.dn.tw[0], rw1 = sm.dn.tw[1];
        const uint32_t ha0 = f2bf(accA0 * rw0), ha0_hi = __builtin_amdgcn_mov_dpp(ha0, 0x0b1, 0xf, 0xf, true);
        const uint32_t hb0 = f2bf(accB0 * rw0), hb0_hi = __builtin_amdgcn_mov_dpp(hb0, 0x0b1, 0xf, 0xf, true);
        const uint32_t ha1 = f2bf(accA1 * rw1), ha1_hi = __builtin_amdgcn_mov_dpp(ha1, 0x0b1, 0xf, 0xf, true);
        const uint32_t hb1 = f2bf(accB1 * rw1), hb1_hi = __builtin_amdgcn_mov_dpp(hb1, 0x0b1, 0xf, 0xf, true);
        if ((lane16 & 1) == 0) {
          __builtin_amdgcn_raw_buffer_store_b32(ha0 | (ha0_hi << 16), rdst, (uint32_t)(((size_t)sl0 * H + n32 * 32 + lane16) * 2), 0, 2);
          __builtin_amdgcn_raw_buffer_store_b32(hb0 | (hb0_hi << 16), rdst, (uint32_t)(((size_t)sl0 * H + n32 * 32 + 16 + lane16) * 2), 0, 2);
          __builtin_amdgcn_raw_buffer_store_b32(ha1 | (ha1_hi << 16), rdst, (uint32_t)(((size_t)sl1 * H + n32 * 32 + lane16) * 2), 0, 2);
          __builtin_amdgcn_raw_buffer_store_b32(hb1 | (hb1_hi << 16), rdst, (uint32_t)(((size_t)sl1 * H + n32 * 32 + 16 + lane16) * 2), 0, 2);
        }
      }
    } else {
      const int my_t = (lane16 < cnt) ? lane16 : 0;
      const int my_slot = (lane16 < cnt) ? sm.dn.slots[lane16] : -1;
      v4f acc0 = {0,0,0,0}, acc1 = {0,0,0,0};
#pragma unroll 1
      for (int k128 = 0; k128 < NB_I128; k128++) {
        const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
        const v4i w0 = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase, soff, A_W);
        const v4i w1 = __builtin_amdgcn_raw_buffer_load_b128(rws_base, wbase + 1024u, soff, A_W);
        const int a_idx = (k128 * 4 + kg) * 8;
        const v4i a01 = *reinterpret_cast<const v4i*>(&sm.dn.iq[my_t][a_idx]);
        const v4i a23 = *reinterpret_cast<const v4i*>(&sm.dn.iq[my_t][a_idx + 4]);
        const float i0 = sm.dn.is[my_t][k128 * 4 + 0], i1 = sm.dn.is[my_t][k128 * 4 + 1];
        const float i2 = sm.dn.is[my_t][k128 * 4 + 2], i3 = sm.dn.is[my_t][k128 * 4 + 3];
        const long ak[4] = {pack64(a01[0], a01[1]), pack64(a01[2], a01[3]), pack64(a23[0], a23[1]), pack64(a23[2], a23[3])};
        const int sbase = k128 * 16 + kg * 4;
        uint32_t su0[4], su1[4];
#pragma unroll
        for (int r = 0; r < 4; r++) { su0[r] = (uint32_t)__shfl(s_all0, sbase + r); su1[r] = (uint32_t)__shfl(s_all1, sbase + r); }
        v4f c0 = mfma_fp8(decode8_preshuffled((uint32_t)w0[0]), ak[0], (v4f){0,0,0,0});
        v4f c1 = mfma_fp8(decode8_preshuffled((uint32_t)w0[1]), ak[1], (v4f){0,0,0,0});
        v4f c2 = mfma_fp8(decode8_preshuffled((uint32_t)w0[2]), ak[2], (v4f){0,0,0,0});
        v4f c3 = mfma_fp8(decode8_preshuffled((uint32_t)w0[3]), ak[3], (v4f){0,0,0,0});
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc0[r] += c0[r] * (e8m0_kb0(su0[r]) * i0) + c1[r] * (e8m0_fast(su0[r], 1) * i1)
                   + c2[r] * (e8m0_fast(su0[r], 2) * i2) + c3[r] * (e8m0_fast(su0[r], 3) * i3);
        }
        c0 = mfma_fp8(decode8_preshuffled((uint32_t)w1[0]), ak[0], (v4f){0,0,0,0});
        c1 = mfma_fp8(decode8_preshuffled((uint32_t)w1[1]), ak[1], (v4f){0,0,0,0});
        c2 = mfma_fp8(decode8_preshuffled((uint32_t)w1[2]), ak[2], (v4f){0,0,0,0});
        c3 = mfma_fp8(decode8_preshuffled((uint32_t)w1[3]), ak[3], (v4f){0,0,0,0});
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc1[r] += c0[r] * (e8m0_kb0(su1[r]) * i0) + c1[r] * (e8m0_fast(su1[r], 1) * i1)
                   + c2[r] * (e8m0_fast(su1[r], 2) * i2) + c3[r] * (e8m0_fast(su1[r], 3) * i3);
        }
      }
      if (my_slot >= 0) {
        const float rwgt = sm.dn.tw[my_t];
        const uint32_t p00 = f2bf(acc0[0] * rwgt) | (f2bf(acc0[1] * rwgt) << 16);
        const uint32_t p01 = f2bf(acc0[2] * rwgt) | (f2bf(acc0[3] * rwgt) << 16);
        const uint32_t p10 = f2bf(acc1[0] * rwgt) | (f2bf(acc1[1] * rwgt) << 16);
        const uint32_t p11 = f2bf(acc1[2] * rwgt) | (f2bf(acc1[3] * rwgt) << 16);
        __builtin_amdgcn_raw_buffer_store_b64((v2u){p00, p01}, rdst, (uint32_t)(((size_t)my_slot * H + (n32 * 2) * 16 + kg * 4) * 2), 0, 2);
        __builtin_amdgcn_raw_buffer_store_b64((v2u){p10, p11}, rdst, (uint32_t)(((size_t)my_slot * H + (n32 * 2 + 1) * 16 + kg * 4) * 2), 0, 2);
      }
    }
    if (didx + n_wgs < total_dn) bar();
  }
  }
  if (tid == 0) {
    if (inc_ret_llc(p.ctl + 16) + 1u == (unsigned)n_wgs) {
      store_llc(p.ctl + 16, 0u);
      store_llc(p.ctl + 0, epoch + 1u);
    }
  }
}

}  // namespace mimo_persistent_layer

extern "C" int mimo_persistent_layer_params_size() {
  return (int)sizeof(mimo_persistent_layer::Params);
}

extern "C" int mimo_persistent_layer_set_guard(void* record) {
  return tile_guard::set_record(record);
}

extern "C" int mimo_persistent_layer_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_persistent_layer::Params*>(params_ptr);
  if (p.M < 1 || p.M > 16 || p.wo_scale == nullptr) return -1;
  if (p.M <= 8) {
    if (p.router_packed) {
      hipLaunchKernelGGL(
          (mimo_persistent_layer::mimo_persistent_layer_m8_kernel<true>),
          dim3(mimo_persistent_layer::PERSISTENT_WGS), dim3(512), 0, (hipStream_t)stream,
          p, mimo_persistent_layer::PERSISTENT_WGS);
    } else {
      hipLaunchKernelGGL(
          (mimo_persistent_layer::mimo_persistent_layer_m8_kernel<false>),
          dim3(mimo_persistent_layer::PERSISTENT_WGS), dim3(512), 0, (hipStream_t)stream,
          p, mimo_persistent_layer::PERSISTENT_WGS);
    }
  } else {
    if (p.router_packed) {
      hipLaunchKernelGGL(
          (mimo_persistent_layer::mimo_persistent_layer_m16_kernel<true>),
          dim3(mimo_persistent_layer::PERSISTENT_WGS), dim3(512), 0, (hipStream_t)stream,
          p, mimo_persistent_layer::PERSISTENT_WGS);
    } else {
      hipLaunchKernelGGL(
          (mimo_persistent_layer::mimo_persistent_layer_m16_kernel<false>),
          dim3(mimo_persistent_layer::PERSISTENT_WGS), dim3(512), 0, (hipStream_t)stream,
          p, mimo_persistent_layer::PERSISTENT_WGS);
    }
  }
  return (int)hipGetLastError();
}
