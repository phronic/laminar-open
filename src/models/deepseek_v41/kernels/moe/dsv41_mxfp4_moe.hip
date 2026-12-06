// SPDX-License-Identifier: Apache-2.0
// CDNA3 MXFP4 (E2M1 + UE8M0/32) MoE + sqrtsoftplus BF16 MFMA router for DeepSeek-V4.1-Flash-1017.
//
// Supports BOTH:
//   - Target model: E=384, TOPK=6, H=5120, I=576 (TP4)
//   - DSpark draft: E=128, TOPK=3, H=5120, I=576 (TP4)
//
// Paths:
//   1. Router (M=1..144): BF16 16x16x16 MFMA split-K=4 + FP32 sqrtsoftplus + bias + exact top-K +
//      norm * routed_scaling_factor.
//   2. Small-M native GEMV (M=1..8): operates directly on unshuffled checkpoint MXFP4 bytes with
//      exact FP16 fdot2 E2M1 decode and optional SwiGLU clamping (swiglu_limit=10.0).
//   3. Grouped FP8-MFMA (M=2..144): deduplicated expert grouping + preshuffled w13/w2 (w2 zero-padded
//      I=576 -> I_PAD=640 = 5*128 for uniform zero-branch K-128 MFMA tiles) + deterministic top-K reduce.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#include "../attention/megakernel_model_spec.cuh"
#include "../attention/megakernel_tile_guard.cuh"

#ifndef FURNACE_TILE_TP
#define FURNACE_TILE_TP 4
#endif

namespace dsv41_moe {

constexpr int TP_DEG = FURNACE_TILE_TP;
static_assert(TP_DEG == 4 || TP_DEG == 8, "dsv41_mxfp4_moe requires FURNACE_TILE_TP 4 or 8");
constexpr int H = 5120;
constexpr int I = 2304 / TP_DEG;               // 576 (TP4) or 288 (TP8)
constexpr int I_PAD = ((I + 127) / 128) * 128; // 640 (TP4, 5*128) or 384 (TP8, 3*128)
constexpr int NB_H128 = H / 128;               // 40
constexpr int NB_I128 = I_PAD / 128;           // 5 (TP4) or 3 (TP8)
constexpr int FULL_I128 = I / 128;             // 4 (TP4) or 2 (TP8)
constexpr int TAIL_I32 = (I - FULL_I128 * 128) / 32; // 2 (TP4: kb16,17) or 1 (TP8: kb8)
constexpr int NB_I32 = I_PAD / 32;             // 20 (TP4) or 12 (TP8)
constexpr int I_PAD_N16 = (I_PAD - I) / 16;    // 4 (TP4) or 6 (TP8)
constexpr int MAX_ROWS = 4096;
constexpr int RS = 4;                 // router K splits: 5120 / (4 * 4 * 32) = 10 steps
constexpr int MAX_E = 384;
constexpr int MAX_TOPK = 6;
constexpr int PERSISTENT_WGS = 608;   // 2 WGs/CU on MI325X (304 CUs)
constexpr int GU_TILES_PER_GRP = I / 32;      // 18 (TP4) or 9 (TP8)
constexpr int GU_SK2_TILES_PER_GRP = I / 16;  // 36 (TP4) or 18 (TP8)
constexpr int DN_TILES_PER_GRP = H / 256;     // 20 (512T = 8 waves x 32 cols = 256 cols/WG)
constexpr int DN_40_TILES_PER_GRP = H / 128;  // 40 (512T = 8 waves x 16 cols = 128 cols/WG)
constexpr int LT_O_GROUPS = 8 / TP_DEG;       // 2 (TP4: 16 heads) or 1 (TP8: 8 heads)
constexpr int LT_O_D = 4096;                  // 8 heads * 512 head_dim
constexpr int LT_O_R = 1024;                  // o_lora_rank per group
constexpr int LT_O_Z = LT_O_GROUPS * LT_O_R;  // 2048 (TP4) or 1024 (TP8)
constexpr int LT_WOA_WGS = LT_O_GROUPS * 128; // 256 (TP4) or 128 (TP8)
constexpr int LT_WOA_GRP_TILES = LT_O_GROUPS * 8; // 16 (TP4) or 8 (TP8) tiles per ready-flag group
constexpr int LT_NTILE_PROD = H / 32;         // 160 N32 wo_b producer WGs
constexpr int LT_CH_TILES = 16;               // 16 N32 wo_b tiles per 512-col consumer chunk
enum { A_SC1 = 16, A_SYS = 17, A_W = 18 };
constexpr int PF_BANK_STRIDE    = 16384;
constexpr int PF_OFF_RTR_DONE   = 0;     // [1] router WGs completed
constexpr int PF_OFF_XQ_DONE    = 16;    // [1] xq_eo WGs completed
constexpr int PF_OFF_SH_DONE    = 32;    // [1] shared expert GU WGs completed
constexpr int PF_OFF_RDY_CNT    = 48;    // [1] ready-queue tail
constexpr int PF_OFF_FIN_DONE   = 64;    // [1] final column chunks / P4 stripes completed
constexpr int PF_OFF_MIX_DONE   = 80;    // [1] ffn_hc mix_stats WGs completed (target=20)
constexpr int PF_OFF_MIX_RDY    = 96;    // [1] ffn_hc mix_stats + Sinkhorn ready epoch
constexpr int PF_OFF_OBANK_RDY  = 112;   // [1] opposite pflags bank zeroed (== epoch)
constexpr int PF_OFF_P1_STR     = 128;   // [8 * 64] 256B-strided XCD-striped P1_DONE: (ep20 << 12) | ng
constexpr int PF_OFF_GU_Q       = 640;   // [1] dynamic GU work queue
constexpr int PF_OFF_DN_Q       = 656;   // [1] dynamic DN work queue
constexpr int PF_OFF_COL_DONE   = 768;   // [20 * 16] 64B-padded per-col-chunk DN done count
constexpr int PF_OFF_GU_DONE    = 1152;  // [384 * 8] = 3072 u32: 32B-padded per-group GU done count (supports ng <= 384!)
constexpr int PF_OFF_GU_RDY     = 4224;  // [384 * 8] = 3072 u32: 32B-padded ready-queue: (ep20 << 12) | g
// Full-layer-tail Stage 0 flags inside same bank [7296..16383]:
constexpr int PF_OFF_WOA_SK     = 7296;  // [128] wo_a Split-K=2 per-tile done counter
constexpr int PF_OFF_WOA_CNT    = 7424;  // [8 * 16] 64B-striped wo_a group counters
constexpr int PF_OFF_WOA_RDY    = 7552;  // [8 * 16] 64B-striped wo_a group ready epochs
constexpr int PF_OFF_AMIX_DONE  = 7680;  // [1] attn_hc mix_stats WGs completed (target=20)
constexpr int PF_OFF_AMIX_RDY   = 7696;  // [1] attn_hc mix_stats + Sinkhorn ready epoch
constexpr int PF_OFF_ACONS_DONE = 7712;  // [1] attn consumer WGs completed
constexpr int PF_OFF_ATTN_DONE  = 7744;  // [8 * 16] 64B-striped XCD-striped Stage 0 done epoch
constexpr int PF_OFF_GU_PAIR    = 7936;  // [16 * 18] = 288 uint32s
constexpr int PF_OFF_RTR_FLAGS  = 8448;  // [512] per-WG router done flags (== epoch), supports up to 384+ router WGs!
constexpr int PF_OFF_SH_GATE    = PF_OFF_RTR_FLAGS + 384;  // [I/16] paired shared-GU epochs
constexpr int PF_OFF_P4_FLAGS   = 8960;  // [512] per-WG Phase 4 done flags (== epoch), supports M <= 48 (480 WGs)!
static_assert(PF_OFF_SH_GATE + I / 16 <= PF_OFF_P4_FLAGS);
constexpr int PF_OFF_TOPK_FLAGS = 9472;  // [8] per-helper-WG TopK done flags for M > 8 (up to 5 helpers for M<=48)
constexpr int PF_OFF_WOA_M1FLG  = 9600;  // [256] per-WG IS_M1 wo_a done flags (== epoch), ZERO atomics!
constexpr int PF_OFF_AF_QN_DONE_Z = 10704; // cross-layer obank zeroed by all persistent kernels
constexpr int PF_OFF_AF_CLAIM_Z   = 10848;
constexpr int PF_OFF_DN_FIN_Z     = 10912;
constexpr int AR_MAX_ROWS = 48;
constexpr int AR_MIX_SPLITS = 20;
constexpr int AR_HC_K = 20480;
constexpr int AR_HC_OUT = 24;
constexpr int AR_PAYLOAD_BYTES = AR_MAX_ROWS * H * 2;                             // 491,520 B
constexpr int AR_FLAG_OFF = AR_PAYLOAD_BYTES;                                     // 491,520 B (64B-aligned)
constexpr int AR_P4_STRIPES = 10;
constexpr int AR_PEER_STRIDE = AR_FLAG_OFF + AR_MAX_ROWS * AR_P4_STRIPES * 64;    // 522,240 B (64B-aligned, 480 >= 160 wo_b flags!)
constexpr int AR_SLOT_BYTES = TP_DEG * AR_PEER_STRIDE;                            // 2.09 MB (TP4) or 4.18 MB (TP8)
constexpr int AR_IPC_SLOTS = 16;                                                  // 16-slot ring (8 full layers of 2-AR slack!)
constexpr int AR_IPC_SLOT_MASK = AR_IPC_SLOTS - 1;
constexpr size_t AR_IPC_BYTES = (size_t)AR_IPC_SLOTS * (size_t)AR_SLOT_BYTES;     // ~33.42 MB (+16.71 MB over M=24)
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef _Float16 v4h __attribute__((ext_vector_type(4)));
struct __align__(16) eo4_t {
  v2h xe0;  // (e0, e2)
  v2h xe1;  // (e4, e6)
  v2h xo0;  // (o1, o3)
  v2h xo1;  // (o5, o7)
};
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef unsigned int v2u __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

struct Params {
  const uint16_t* x;            // [M, H] bf16
  const uint16_t* router_w;     // [E, H] bf16
  const float* router_bias;     // [E] fp32
  const int* valid_rows;        // optional [1] int32 device scalar
  int* ids;                     // [M, topk] int32
  float* tw;                    // [M, topk] fp32
  float* router_part;           // [RS * M * E] fp32
  const uint8_t* w13;           // [E, 2*I, H/2] uint8 (native unshuffled)
  const uint8_t* s13;           // [E, 2*I, H/32] uint8 (native unshuffled)
  const uint8_t* w2;            // [E, H, I/2] uint8 (native unshuffled)
  const uint8_t* s2;            // [E, H, I/32] uint8 (native unshuffled)
  uint16_t* inter;              // [M * topk, I] bf16
  uint16_t* out;                // [M, H] bf16
  float routed_scaling_factor;  // 1.5f
  float swiglu_limit;           // 10.0f (<=0 disables clamp)
  int M;
  int E;                        // 384 (target) or 128 (draft)
  int topk;                     // 6 (target) or 3 (draft)
  int with_router;
};

struct GroupedParams {
  const uint16_t* x;            // [M, H] bf16
  const uint16_t* router_w;     // [E, H] bf16
  const float* router_bias;     // [E] fp32
  const int* valid_rows;        // optional [1] int32
  int* ids;                     // [M, topk] int32
  float* tw;                    // [M, topk] fp32
  float* router_part;           // [RS * M * E] fp32
  uint32_t* xq_eo;              // [M, H/4] uint32 (packed fp8 eo layout)
  float* xs_eo;                 // [M, H/128] fp32
  const uint8_t* w13_p;         // [E, I/16, H/128, 2*(1024+64)] fused preshuffled
  const uint8_t* w2_p;          // [E, H/32, NB_I128*2*(1024+64)] pair-n32 preshuffled (I_PAD=640)
  uint32_t* inter_q;            // [M*topk, I_PAD/4] uint32
  float* inter_s;               // [M*topk, NB_I32] fp32
  uint16_t* down;               // [M*topk, H] bf16
  uint16_t* out;                // [M, H] bf16
  int* grp_exp;                 // [max_groups] int32
  int* grp_cnt;                 // [max_groups] int32
  int* grp_slots;               // [max_groups * 16] int32
  int* num_grps;                // [1] int32
  float routed_scaling_factor;  // 1.5f
  float swiglu_limit;           // 10.0f
  int M;
  int E;                        // 384 or 128
  int topk;                     // 6 or 3
  int with_router;
  int pre_quantized;            // 1 if xq_eo/xs_eo already computed by fused wo_b+mhc+norm!
  // Optional persistent 1-launch + fused shared expert fields:
  const uint8_t* sh_w13_pack;   // [72, 40, 2048] fp8 or nullptr
  const float* sh_s13_pack;     // [36, 160] fp32 or nullptr
  const uint8_t* sh_w2_pack;    // [320, 5, 2048] fp8 or nullptr
  const float* sh_s2_pack;      // [160, 20] fp32 or nullptr
  uint16_t* sh_inter;           // [MAX_ROWS * 640] bf16
  uint16_t* sh_down;            // [MAX_ROWS * 5120] bf16
  uint32_t* pflags;             // [2 * 4096] uint32 (init 0)
  uint32_t* ctl;                // [64]: ctl[0]=epoch (init 1)
  int add_shared;               // 0/1: normal; -1: GU only; BM64 -2: routed only, -3: finalize only
  int use_persistent;           // 1 to use 1-launch 608-WG persistent kernel when M <= 16
};
struct FusedArMhcParams {
  const uint16_t* residual;     // [M, 4, H] bf16 (res_after_attn)
  const uint16_t* hc_fn_bf16;   // [20, 2, 16, 2, 4, 16, 8] bf16
  const float* hc_scale;        // [3] fp32
  const float* hc_base;         // [24] fp32
  const uint16_t* norm_weight;  // [H] bf16 or nullptr
  uint16_t* res_out;            // [M, 4, H] bf16 (res_after_ffn)
  uint16_t* norm_out;           // [M, H] bf16 or nullptr
  float* pre_out;               // [M, 4] fp32
  float* post_buf;              // [24, 4] fp32 scratch
  float* comb_buf;              // [24, 16] fp32 scratch
  float* part_mix;              // [24, 24, 20] fp32 scratch
  float* part_sq;               // [24, 20] fp32 scratch
  float* ss_buf;                // [2, 24, 20] fp32 scratch
  uint32_t* ss_tag;             // [2, 24, 20 * 16] uint32 scratch (init 0)
  uint8_t* ipc[TP_DEG];         // per-rank IPC buffers (AR_IPC_BYTES each) or nullptr
  int rank;
  int tp;
  int skip_ar;
  int do_combine_norm;
  int sinkhorn_iters;
  float norm_eps;
  float rms_eps;
  float hc_eps;
};
struct LayerTailAttnParams {
  const uint16_t* o;             // [M, 16, 512] bf16
  const void* positions;         // [M] int64 or int32
  const float* freqs_real;       // [max_pos, 64] fp32 (cos, sin interleaved pairs)
  const uint8_t* wo_a_pack;      // [2, 64, 32, 2048] fp8 e4m3fnuz
  const float* wo_a_scale;       // [2, 32, 128] fp32
  const uint8_t* wo_b_pack;      // [320, 16, 2048] fp8 e4m3fnuz
  const float* wo_b_scale;       // [160, 64] fp32
  const uint16_t* residual_in;   // [M, 4, 5120] bf16 (layer input residual)
  const uint16_t* post_attn_nw;  // [5120] bf16 (post_attention_layernorm weight)
  const uint16_t* attn_hc_fn;    // [20, 2, 16, 2, 4, 16, 8] bf16
  const float* attn_hc_scale;    // [3] fp32
  const float* attn_hc_base;     // [24] fp32
  uint16_t* z_buf;               // [24, 2048] bf16 scratch
  float* woa_sk_part;            // [256, 256] fp32 scratch (for M<=16 SK=2)
  float* attn_pre_out;           // [24, 4] fp32 scratch
  float* attn_post_buf;          // [24, 4] fp32 scratch
  float* attn_comb_buf;          // [24, 16] fp32 scratch
  float* attn_part_mix;          // [24, 24, 20] fp32 scratch
  float* attn_part_sq;           // [24, 20] fp32 scratch
  float* attn_ss_buf;            // [2, 24, 10] fp32 scratch
  uint32_t* attn_ss_tag;         // [2, 24, 10 * 16] uint32 scratch (init 0)
  uint16_t* res_after_attn;      // [24, 4, 5120] bf16 scratch (== ap.residual!)
  uint16_t* ffn_in;              // [24, 5120] bf16 scratch (== p.x!)
  int pos_i64;                   // 1 if positions is int64, 0 if int32
  float post_attn_eps;           // post_attention_layernorm eps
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
#define BLD_U16(r, off, aux) __builtin_amdgcn_raw_buffer_load_b16((r), (off), 0, (aux))
#define BLD_U8(r, off, aux) __builtin_amdgcn_raw_buffer_load_b8((r), (off), 0, (aux))

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ uint32_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory"); }
__device__ __forceinline__ void inv_l1() { asm volatile("buffer_inv sc0" ::: "memory"); }
__device__ __forceinline__ float dpp_add_xor1(float v) {
  return v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_add_xor2(float v) {
  return v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_max_xor1(float v) {
  return fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true)));
}
__device__ __forceinline__ float dpp_max_xor2(float v) {
  return fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true)));
}
__device__ __forceinline__ float dpp_add_ror4(float v) {
  return v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_add_ror8(float v) {
  return v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xf, 0xf, true));
}
__device__ __forceinline__ float fast_rcpf(float x) {
  return __builtin_amdgcn_rcpf(x);
}
__device__ __forceinline__ float fast_expf(float x) {
  return __builtin_amdgcn_exp2f(x * 1.44269504088896340736f);
}
__device__ __forceinline__ float dpp_sum16(float v) {
  v = dpp_add_xor1(v);
  v = dpp_add_xor2(v);
  v = dpp_add_ror4(v);
  v = dpp_add_ror8(v);
  return v;
}
__device__ __forceinline__ float dpp_sum32(float v) {
  v = dpp_sum16(v);
  v += __shfl_xor(v, 16, 64);
  return v;
}
__device__ __forceinline__ v4s unpack_fp8x4_bf16(int w) {
  const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, false);
  const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, true);
  const int p0 = (int)__builtin_amdgcn_perm(__float_as_uint(lo.y), __float_as_uint(lo.x), 0x07060302u);
  const int p1 = (int)__builtin_amdgcn_perm(__float_as_uint(hi.y), __float_as_uint(hi.x), 0x07060302u);
  return __builtin_bit_cast(v4s, (v2i){p0, p1});
}
__device__ __forceinline__ v4s lo_bf4(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s hi_bf4(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ v4i apply_inv_rope_v4i(v4i v, const float* freqs_row, int freq_off) {
  const float* fp = freqs_row + freq_off;
  v4i out;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float even = bf2f((uint32_t)v[i] & 0xffffu);
    const float odd  = bf2f((uint32_t)v[i] >> 16);
    const float c_v  = fp[2 * i];
    const float s_v  = fp[2 * i + 1];
    const float re_o = even * c_v + odd * s_v;
    const float im_o = -even * s_v + odd * c_v;
    out[i] = (int)(f2bf(re_o) | (f2bf(im_o) << 16));
  }
  return out;
}
__device__ __forceinline__ v4f mfma_bf16(v4s a, v4s b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ v4f mfma_fp8(long a, long b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ float decode_e8m0(uint32_t e) {
  return (e > 0u) ? __uint_as_float(e << 23) : __uint_as_float(0x00400000u);
}
__device__ __forceinline__ float e8m0_kb0(uint32_t s) {
  return fabsf(__uint_as_float(s << 23));
}
__device__ __forceinline__ float e8m0_fast(uint32_t s, int kb) {
  return __uint_as_float(((s >> (kb * 8)) & 0xffu) << 23);
}
__device__ __forceinline__ long pack64(int a, int b) {
  return __builtin_bit_cast(long, (v2i){a, b});
}
__device__ __forceinline__ long decode8_preshuffled(uint32_t w) {
  auto cv = [](uint32_t s) -> int {
    return (int)(__builtin_amdgcn_perm(0x54504c48u, 0x44403800u, s & 0x07070707u) | ((s & 0x08080808u) << 4));
  };
  return __builtin_bit_cast(long, (v2i){cv(w), cv(w >> 4)});
}
__device__ __forceinline__ uint32_t max4_u8(uint32_t s) {
  return max(max(s & 0xffu, (s >> 8) & 0xffu), max((s >> 16) & 0xffu, s >> 24));
}
__device__ __forceinline__ long decode8_shifted(uint32_t w, uint32_t lhi, uint32_t llo) {
  auto cv = [&](uint32_t s) -> int {
    return (int)(__builtin_amdgcn_perm(lhi, llo, s & 0x07070707u) | ((s & 0x08080808u) << 4));
  };
  return __builtin_bit_cast(long, (v2i){cv(w), cv(w >> 4)});
}
__device__ __forceinline__ long decode8_v17_shift(uint32_t w, uint32_t delta) {
  const uint32_t d = min(delta, 12u);
  const uint32_t hi = 0x7c787470u - d * 0x08080808u;
  const uint32_t lo = (hi & 0xffffff00u) - 0x10101400u;
  return decode8_shifted(d < 12u ? w : 0u, hi, lo);
}
__device__ __forceinline__ float wave_sum64(float v) {
  v = dpp_sum16(v);
  const float s0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
  const float s1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
  const float s2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
  const float s3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
  return (s0 + s1) + (s2 + s3);
}
__device__ __forceinline__ float dpp_max32(float v) {
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x0b1, 0xf, 0xf, true)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x04e, 0xf, 0xf, true)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x101f)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x201f)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x401f)));
  return v;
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
  const bool sw = (b > a);
  const float ta = sw ? b : a, tb = sw ? a : b;
  const int tia = sw ? ib : ia, tib = sw ? ia : ib;
  const float tga = sw ? gb : ga, tgb = sw ? ga : gb;
  a = ta; b = tb; ia = tia; ib = tib; ga = tga; gb = tgb;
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
__device__ __forceinline__ float sqrtsoftplus_f32(float x) {
  // Branchless 8-insn sqrt(softplus(x)) — eliminates 12 divergent exec-mask branches per wave!
  const float xc = fminf(fmaxf(x, -30.0f), 20.0f);
  const float e = __builtin_amdgcn_exp2f(xc * 1.44269504088896340736f);
  float sp = __builtin_amdgcn_logf(1.0f + e) * 0.69314718055994530942f;
  sp = (x > 20.0f) ? x : ((x < -30.0f) ? 0.0f : sp);
  float s;
  asm("v_sqrt_f32 %0, %1" : "=v"(s) : "v"(sp));
  return s;
}
__device__ __forceinline__ float swiglu_act(float gv, float uv, float limit) {
  if (limit > 0.f) {
    gv = fminf(gv, limit);
    uv = fminf(fmaxf(uv, -limit), limit);
  }
  return gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f))) * uv;
}

__device__ __forceinline__ float unpack32_eo_safe(
    const v4i raw[4], v2h xe0[4], v2h xe1[4], v2h xo0[4], v2h xo1[4]) {
  float f[4][8];
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float a = bf2f((uint32_t)raw[j][i] & 0xffffu);
      const float b = bf2f((uint32_t)raw[j][i] >> 16);
      f[j][2 * i] = a;
      f[j][2 * i + 1] = b;
      am = fmaxf(am, fmaxf(fabsf(a), fabsf(b)));
    }
  }
  float inv_s = 1.f, sc = 1.f;
  if (am > 8192.f) {
    int eb = (int)((__float_as_uint(am) >> 23) & 0xffu) - 127;
    int sh = eb - 10;
    if (sh > 115) sh = 115;
    inv_s = __uint_as_float((uint32_t)(127 - sh) << 23);
    sc = __uint_as_float((uint32_t)(127 + sh) << 23);
  }
#pragma unroll
  for (int j = 0; j < 4; j++) {
    xe0[j] = (v2h){(_Float16)(f[j][0] * inv_s), (_Float16)(f[j][2] * inv_s)};
    xe1[j] = (v2h){(_Float16)(f[j][4] * inv_s), (_Float16)(f[j][6] * inv_s)};
    xo0[j] = (v2h){(_Float16)(f[j][1] * inv_s), (_Float16)(f[j][3] * inv_s)};
    xo1[j] = (v2h){(_Float16)(f[j][5] * inv_s), (_Float16)(f[j][7] * inv_s)};
  }
  return sc;
}

__device__ __forceinline__ float dot8_packed_e2m1_fdot2(
    uint32_t u32, v2h xe0, v2h xe1, v2h xo0, v2h xo1, float acc) {
  const unsigned ev = u32;
  const unsigned od = u32 >> 4;
  const unsigned me = ev & 0x07070707u;
  const unsigned hie = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, me) | ((ev & 0x08080808u) << 4);
  const unsigned loe = __builtin_amdgcn_perm(0x00000000u, 0x00000000u, me);
  const uint32_t we02 = (uint32_t)__builtin_amdgcn_perm(hie, loe, 0x05010400u);
  const uint32_t we46 = (uint32_t)__builtin_amdgcn_perm(hie, loe, 0x07030602u);

  const unsigned mo = od & 0x07070707u;
  const unsigned hio = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, mo) | ((od & 0x08080808u) << 4);
  const unsigned loo = __builtin_amdgcn_perm(0x00000000u, 0x00000000u, mo);
  const uint32_t wo13 = (uint32_t)__builtin_amdgcn_perm(hio, loo, 0x05010400u);
  const uint32_t wo57 = (uint32_t)__builtin_amdgcn_perm(hio, loo, 0x07030602u);

  acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, we02), xe0, acc, false);
  acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, we46), xe1, acc, false);
  acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, wo13), xo0, acc, false);
  acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, wo57), xo1, acc, false);
  return acc;
}

// ============================================================================
// Kernel 1a: BF16 MFMA Router GEMM (split-K=4, supports E=384 and E=128)
// ============================================================================
__global__ void __launch_bounds__(512, 2) dsv41_router_gemm_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ router_w,
    float* __restrict__ router_part,
    int M, int E) {
  const int split = blockIdx.x % RS;
  const int nt = blockIdx.x / RS;  // 0..(E/16 - 1)
  const int mt = blockIdx.y;       // 0..ceil(M/16)-1
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, kg = lane >> 4;

  constexpr int KW = H / RS / 8;   // 160 per wave (all 8 waves active!)
  constexpr int STEPS = KW / 32;   // 5

  const int row = min(mt * 16 + (lane & 15), M - 1);
  const int expert = nt * 16 + (lane & 15);
  const int k0 = split * (H / RS) + wave * KW + kg * 8;
  const auto rx = rsrc(x), rw = rsrc(router_w);

  v4i av = BLD(rx, (uint32_t)(((size_t)row * H + k0) * 2), 0);
  v4i wv = BLD(rw, (uint32_t)(((size_t)expert * H + k0) * 2), A_W);
  v4f sum = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < STEPS; s++) {
    v4i av_n, wv_n;
    if (s + 1 < STEPS) {
      av_n = BLD(rx, (uint32_t)(((size_t)row * H + k0 + 32 * (s + 1)) * 2), 0);
      wv_n = BLD(rw, (uint32_t)(((size_t)expert * H + k0 + 32 * (s + 1)) * 2), A_W);
    }
    sum = mfma_bf16(lo_bf4(av), lo_bf4(wv), sum);
    sum = mfma_bf16(hi_bf4(av), hi_bf4(wv), sum);
    av = av_n; wv = wv_n;
  }

  __shared__ float red[8][16][16];
#pragma unroll
  for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][lane & 15] = sum[r];
  bar();
  if (tid < 256) {
    const int r16 = tid >> 4;
    const int c16 = tid & 15;
    const int outrow = mt * 16 + r16;
    if (outrow < M) {
      const float val = red[0][r16][c16] + red[1][r16][c16] + red[2][r16][c16] + red[3][r16][c16]
                      + red[4][r16][c16] + red[5][r16][c16] + red[6][r16][c16] + red[7][r16][c16];
      router_part[(((size_t)outrow * E + nt * 16 + c16) * RS) + split] = val;
    }
  }
}

// ============================================================================
// Kernel 1b: Router Top-K Reduce (1 wave64/token, sqrtsoftplus + bias + topK + norm * scale)
// Supports E=384 (6 experts/lane) and E=128 (2 experts/lane).
// ============================================================================
// Fast wave64 Router Top-K helper (presort + 32-bit DPP max + __ffsll, 0 64-bit shuffles, 0 int div).
// Supports E=384 (per_lane=6, topk=6) and E=128 (per_lane=2, topk=3).
// Inline tile_guard helper (noinline call clobbers all caller-saved SGPRs across persistent loops!)
__device__ __forceinline__ void moe_trip_guard(int line) {
  tile_guard::trip(tile_guard::LAYER, line);
}

// Wave64 min-int reduction using DPP (only invoked on the rare tie path in router_topk_wave64).
__device__ __forceinline__ int rtr_wave64_min_i32(int v) {
  int out = v;
  asm volatile(
      "s_nop 1\n"
      "v_min_i32_dpp %0, %0, %0 row_shr:1 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_min_i32_dpp %0, %0, %0 row_shr:2 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_min_i32_dpp %0, %0, %0 row_shr:4 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_min_i32_dpp %0, %0, %0 row_shr:8 bound_ctrl:0\n"
      "s_nop 1\n"
      "v_min_i32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa\n"
      "s_nop 1\n"
      "v_min_i32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc\n"
      : "+v"(out));
  return __builtin_amdgcn_readlane(out, 63);
}

// Fast coalesced wave64 Router Top-K helper (e = k*64 + lane, fast sqrtsoftplus, presort + DPP max).
// Exact tie-breaking: if multiple lanes tie at gm, lowest expert ID wins (bit-exact with sequential scan).
// Optionally outputs (myid, out_w) to caller via out_id_ptr/out_w_ptr (or direct return via refs) so
// fused callers can build groups directly in LDS without any global ids readback!
template <bool COHERENT_IO, int RS_IN = RS, bool ALLOW_PRUNE = false>
__device__ __forceinline__ void router_topk_wave64_impl(
    const float* __restrict__ router_part,
    const float* __restrict__ router_bias,
    const int* __restrict__ valid_rows,
    int* __restrict__ ids,
    float* __restrict__ tw,
    float routed_scaling_factor,
    int row, int M, int E, int topk, int lane,
    int& out_id,
    const float* pre_bias = nullptr, int prune_cfg = 1) {
  constexpr float NEG_INF = -3.402823466e+38f;
  const auto r_rp = rsrc(router_part);
  const auto r_rb = rsrc(router_bias);
  constexpr int IN_AUX = COHERENT_IO ? A_SC1 : 0;
  float total = 0.f, mine = 0.f;
  int myid = -1;

  if (E == 384) {
    // Coalesced 128-bit v4f loads across 64 lanes: router_part[row, e, 0..RS_IN-1]
    const uint32_t row_base = (uint32_t)(((size_t)row * 384u + (uint32_t)lane) * (uint32_t)(RS_IN * 4));
    constexpr uint32_t E_STRIDE = (uint32_t)(64 * RS_IN * 4);
    const uint32_t b_base = (uint32_t)(lane * 4);
    float l0, l1, l2, l3, l4, l5;
    if constexpr (RS_IN == 10) {
      // SoA layout: router_part[(row * 10 + sp) * 384 + e] -> 100% coalesced 256B loads!
      const uint32_t rbase = (uint32_t)((size_t)row * 10u * 384u * 4u + (uint32_t)lane * 4u);
      l0 = l1 = l2 = l3 = l4 = l5 = 0.f;
#pragma unroll
      for (int sp = 0; sp < 10; sp++) {
        const uint32_t sb = rbase + (uint32_t)(sp * 384 * 4);
        l0 += __int_as_float(BLD1(r_rp, sb + 0u * 256u, IN_AUX));
        l1 += __int_as_float(BLD1(r_rp, sb + 1u * 256u, IN_AUX));
        l2 += __int_as_float(BLD1(r_rp, sb + 2u * 256u, IN_AUX));
        l3 += __int_as_float(BLD1(r_rp, sb + 3u * 256u, IN_AUX));
        l4 += __int_as_float(BLD1(r_rp, sb + 4u * 256u, IN_AUX));
        l5 += __int_as_float(BLD1(r_rp, sb + 5u * 256u, IN_AUX));
      }
    } else if constexpr (RS_IN == 4) {
      const v4f v0 = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 0u * E_STRIDE, IN_AUX));
      const v4f v1 = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 1u * E_STRIDE, IN_AUX));
      const v4f v2 = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 2u * E_STRIDE, IN_AUX));
      const v4f v3 = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 3u * E_STRIDE, IN_AUX));
      const v4f v4 = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 4u * E_STRIDE, IN_AUX));
      const v4f v5 = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 5u * E_STRIDE, IN_AUX));
      l0 = (v0[0] + v0[1]) + (v0[2] + v0[3]);
      l1 = (v1[0] + v1[1]) + (v1[2] + v1[3]);
      l2 = (v2[0] + v2[1]) + (v2[2] + v2[3]);
      l3 = (v3[0] + v3[1]) + (v3[2] + v3[3]);
      l4 = (v4[0] + v4[1]) + (v4[2] + v4[3]);
      l5 = (v5[0] + v5[1]) + (v5[2] + v5[3]);
    } else {
      const v4f v0a = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 0u * E_STRIDE, IN_AUX));
      const v4f v0b = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 0u * E_STRIDE + 16u, IN_AUX));
      const v4f v1a = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 1u * E_STRIDE, IN_AUX));
      const v4f v1b = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 1u * E_STRIDE + 16u, IN_AUX));
      const v4f v2a = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 2u * E_STRIDE, IN_AUX));
      const v4f v2b = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 2u * E_STRIDE + 16u, IN_AUX));
      const v4f v3a = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 3u * E_STRIDE, IN_AUX));
      const v4f v3b = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 3u * E_STRIDE + 16u, IN_AUX));
      const v4f v4a = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 4u * E_STRIDE, IN_AUX));
      const v4f v4b = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 4u * E_STRIDE + 16u, IN_AUX));
      const v4f v5a = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 5u * E_STRIDE, IN_AUX));
      const v4f v5b = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 5u * E_STRIDE + 16u, IN_AUX));
      l0 = ((v0a[0] + v0a[1]) + (v0a[2] + v0a[3])) + ((v0b[0] + v0b[1]) + (v0b[2] + v0b[3]));
      l1 = ((v1a[0] + v1a[1]) + (v1a[2] + v1a[3])) + ((v1b[0] + v1b[1]) + (v1b[2] + v1b[3]));
      l2 = ((v2a[0] + v2a[1]) + (v2a[2] + v2a[3])) + ((v2b[0] + v2b[1]) + (v2b[2] + v2b[3]));
      l3 = ((v3a[0] + v3a[1]) + (v3a[2] + v3a[3])) + ((v3b[0] + v3b[1]) + (v3b[2] + v3b[3]));
      l4 = ((v4a[0] + v4a[1]) + (v4a[2] + v4a[3])) + ((v4b[0] + v4b[1]) + (v4b[2] + v4b[3]));
      l5 = ((v5a[0] + v5a[1]) + (v5a[2] + v5a[3])) + ((v5b[0] + v5b[1]) + (v5b[2] + v5b[3]));
    }
    const float b0 = pre_bias ? pre_bias[0] : __int_as_float(BLD1(r_rb, b_base + 0u * 256u, 0));
    const float b1 = pre_bias ? pre_bias[1] : __int_as_float(BLD1(r_rb, b_base + 1u * 256u, 0));
    const float b2 = pre_bias ? pre_bias[2] : __int_as_float(BLD1(r_rb, b_base + 2u * 256u, 0));
    const float b3 = pre_bias ? pre_bias[3] : __int_as_float(BLD1(r_rb, b_base + 3u * 256u, 0));
    const float b4 = pre_bias ? pre_bias[4] : __int_as_float(BLD1(r_rb, b_base + 4u * 256u, 0));
    const float b5 = pre_bias ? pre_bias[5] : __int_as_float(BLD1(r_rb, b_base + 5u * 256u, 0));

    float g0 = sqrtsoftplus_f32(l0), g1 = sqrtsoftplus_f32(l1), g2 = sqrtsoftplus_f32(l2);
    float g3 = sqrtsoftplus_f32(l3), g4 = sqrtsoftplus_f32(l4), g5 = sqrtsoftplus_f32(l5);
    float sc0 = g0 + b0, sc1 = g1 + b1, sc2 = g2 + b2, sc3 = g3 + b3, sc4 = g4 + b4, sc5 = g5 + b5;
    if (isnan(sc0)) sc0 = NEG_INF; if (isnan(sc1)) sc1 = NEG_INF; if (isnan(sc2)) sc2 = NEG_INF;
    if (isnan(sc3)) sc3 = NEG_INF; if (isnan(sc4)) sc4 = NEG_INF; if (isnan(sc5)) sc5 = NEG_INF;
    int i0 = lane, i1 = lane + 64, i2 = lane + 128, i3 = lane + 192, i4 = lane + 256, i5 = lane + 320;
    // Optimal 12-comparator sorting network for 6 elements (descending, preserves lower id on tie since b > a).
    rtr_cswap(sc0, sc1, i0, i1, g0, g1); rtr_cswap(sc2, sc3, i2, i3, g2, g3); rtr_cswap(sc4, sc5, i4, i5, g4, g5);
    rtr_cswap(sc0, sc2, i0, i2, g0, g2); rtr_cswap(sc1, sc3, i1, i3, g1, g3);
    rtr_cswap(sc0, sc4, i0, i4, g0, g4); rtr_cswap(sc2, sc4, i2, i4, g2, g4);
    rtr_cswap(sc1, sc5, i1, i5, g1, g5); rtr_cswap(sc3, sc5, i3, i5, g3, g5);
    rtr_cswap(sc1, sc2, i1, i2, g1, g2); rtr_cswap(sc3, sc4, i3, i4, g3, g4);
    rtr_cswap(sc2, sc3, i2, i3, g2, g3);
#pragma unroll
    for (int slot = 0; slot < 6; slot++) {
      const float gm = rtr_wave64_max_dpp(sc0);
      const unsigned long long mask = __ballot(sc0 == gm);
      int win;
      if (__builtin_expect((mask & (mask - 1ull)) == 0ull, 1)) {
        win = __ffsll(mask) - 1;
      } else {
        const int min_e = rtr_wave64_min_i32((sc0 == gm) ? i0 : 0x7fffffff);
        win = min_e & 63;
      }
      const int wid = __builtin_amdgcn_readlane(i0, win);
      const float wg = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(g0), win));
      total += wg;
      if (lane == slot) { myid = wid; mine = wg; }
      const bool iw = (lane == win);
      sc0 = iw ? sc1 : sc0; sc1 = iw ? sc2 : sc1; sc2 = iw ? sc3 : sc2;
      sc3 = iw ? sc4 : sc3; sc4 = iw ? sc5 : sc4; sc5 = iw ? NEG_INF : sc5;
      i0 = iw ? i1 : i0; i1 = iw ? i2 : i1; i2 = iw ? i3 : i2;
      i3 = iw ? i4 : i3; i4 = iw ? i5 : i4;
      g0 = iw ? g1 : g0; g1 = iw ? g2 : g1; g2 = iw ? g3 : g2;
      g3 = iw ? g4 : g3; g4 = iw ? g5 : g4;
    }
  } else {
    // E == 128, coalesced 128-bit v4f loads
    const uint32_t row_base = (uint32_t)(((size_t)row * 128u + (uint32_t)lane) * (uint32_t)(RS_IN * 4));
    constexpr uint32_t E_STRIDE = (uint32_t)(64 * RS_IN * 4);
    float l0, l1;
    if constexpr (RS_IN == 10) {
      const uint32_t rbase = (uint32_t)((size_t)row * 10u * 128u * 4u + (uint32_t)lane * 4u);
      l0 = l1 = 0.f;
#pragma unroll
      for (int sp = 0; sp < 10; sp++) {
        const uint32_t sb = rbase + (uint32_t)(sp * 128 * 4);
        l0 += __int_as_float(BLD1(r_rp, sb + 0u * 256u, IN_AUX));
        l1 += __int_as_float(BLD1(r_rp, sb + 1u * 256u, IN_AUX));
      }
    } else if constexpr (RS_IN == 4) {
      const v4f v0 = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 0u, IN_AUX));
      const v4f v1 = __builtin_bit_cast(v4f, BLD(r_rp, row_base + E_STRIDE, IN_AUX));
      l0 = (v0[0] + v0[1]) + (v0[2] + v0[3]);
      l1 = (v1[0] + v1[1]) + (v1[2] + v1[3]);
    } else {
      const v4f v0a = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 0u, IN_AUX));
      const v4f v0b = __builtin_bit_cast(v4f, BLD(r_rp, row_base + 16u, IN_AUX));
      const v4f v1a = __builtin_bit_cast(v4f, BLD(r_rp, row_base + E_STRIDE, IN_AUX));
      const v4f v1b = __builtin_bit_cast(v4f, BLD(r_rp, row_base + E_STRIDE + 16u, IN_AUX));
      l0 = ((v0a[0] + v0a[1]) + (v0a[2] + v0a[3])) + ((v0b[0] + v0b[1]) + (v0b[2] + v0b[3]));
      l1 = ((v1a[0] + v1a[1]) + (v1a[2] + v1a[3])) + ((v1b[0] + v1b[1]) + (v1b[2] + v1b[3]));
    }
    const float b0 = pre_bias ? pre_bias[0] : __int_as_float(BLD1(r_rb, (uint32_t)(lane * 4), 0));
    const float b1 = pre_bias ? pre_bias[1] : __int_as_float(BLD1(r_rb, (uint32_t)(lane * 4 + 256), 0));
    float g0 = sqrtsoftplus_f32(l0), g1 = sqrtsoftplus_f32(l1);
    float sc0 = g0 + b0, sc1 = g1 + b1;
    if (isnan(sc0)) sc0 = NEG_INF; if (isnan(sc1)) sc1 = NEG_INF;
    int i0 = lane, i1 = lane + 64;
    rtr_cswap(sc0, sc1, i0, i1, g0, g1);
    for (int slot = 0; slot < topk; slot++) {
      const float gm = rtr_wave64_max_dpp(sc0);
      const unsigned long long mask = __ballot(sc0 == gm);
      int win;
      if (__builtin_expect((mask & (mask - 1ull)) == 0ull, 1)) {
        win = __ffsll(mask) - 1;
      } else {
        const int min_e = rtr_wave64_min_i32((sc0 == gm) ? i0 : 0x7fffffff);
        win = min_e & 63;
      }
      const int wid = __builtin_amdgcn_readlane(i0, win);
      const float wg = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(g0), win));
      total += wg;
      if (lane == slot) { myid = wid; mine = wg; }
      const bool iw = (lane == win);
      sc0 = iw ? sc1 : sc0; sc1 = iw ? NEG_INF : sc1;
      i0 = iw ? i1 : i0;
      g0 = iw ? g1 : g0;
    }
  }

  out_id = -1;
  if constexpr (ALLOW_PRUNE) {
    const int pc_u = __builtin_amdgcn_readfirstlane(prune_cfg);
    if (__builtin_expect(pc_u > 1 && M > 1 && E == 384 && topk == 6, 0)) {
      const int k_min = (pc_u >> 8) & 0xf;
      const int thr_pct = (pc_u >> 12) & 0xff;
      const float g0 = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(mine), 0));
      if (lane >= k_min && (thr_pct >= 100 || mine < g0 * ((float)thr_pct * 0.01f))) {
        myid = -1;
        mine = 0.f;
      }
      total = (lane < 6) ? mine : 0.f;
      total += __shfl_xor(total, 1);
      total += __shfl_xor(total, 2);
      total += __shfl_xor(total, 4);
    }
  }
  if (lane < topk) {
    float weight = (ALLOW_PRUNE && myid < 0) ? 0.f : ((mine * __builtin_amdgcn_rcpf(total + 1e-20f)) * routed_scaling_factor);
    if (valid_rows) {
      const int vr0 = valid_rows[0];
      bool row_bad = false;
      if (vr0 >= 0) {
        row_bad = (row >= vr0);
      } else {
        const uint64_t mask = (uint64_t)(uint32_t)valid_rows[1] | ((uint64_t)(uint32_t)valid_rows[2] << 32);
        row_bad = (((mask >> row) & 1ull) == 0ull);
      }
      if (row_bad) {
        myid = -1;
        weight = 0.f;
      }
    }
    out_id = myid;
    const uint32_t off = (uint32_t)((row * topk + lane) * 4);
    if constexpr (COHERENT_IO) {
      __builtin_amdgcn_raw_buffer_store_b32(myid, rsrc(ids), off, 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(weight), rsrc(tw), off, 0, A_SC1);
    } else {
      ids[row * topk + lane] = myid;
      tw[row * topk + lane] = weight;
    }
  }
}

template <bool COHERENT_IO, int RS_IN = RS, bool ALLOW_PRUNE = false>
__device__ __forceinline__ int router_topk_wave64(
    const float* __restrict__ router_part,
    const float* __restrict__ router_bias,
    const int* __restrict__ valid_rows,
    int* __restrict__ ids,
    float* __restrict__ tw,
    float routed_scaling_factor,
    int row, int M, int E, int topk, int lane,
    const float* pre_bias = nullptr, int prune_cfg = 1) {
  int out_id = -1;
  router_topk_wave64_impl<COHERENT_IO, RS_IN, ALLOW_PRUNE>(
      router_part, router_bias, valid_rows, ids, tw,
      routed_scaling_factor, row, M, E, topk, lane, out_id, pre_bias, prune_cfg);
  return out_id;
}

__global__ void __launch_bounds__(256, 4) dsv41_router_topk_reduce_kernel(
    const float* __restrict__ router_part,
    const float* __restrict__ router_bias,
    const int* __restrict__ valid_rows,
    int* __restrict__ ids,
    float* __restrict__ tw,
    float routed_scaling_factor,
    int M, int E, int topk) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (row >= M) return;
  router_topk_wave64<false>(router_part, router_bias, valid_rows, ids, tw, routed_scaling_factor, row, M, E, topk, threadIdx.x & 63);
}

// ============================================================================
// Kernel 2: Native unshuffled MXFP4 Gate + Up + SwiGLU wave-GEMV (M <= 8)
// H=5120 = 64 lanes * 80 elements (2.5 scale blocks/lane? No: 5120 / 32 = 160 blocks!)
// Use 32-lane sub-waves? Even cleaner: 64 lanes, each lane handles 2 or 3 blocks of 32:
//   loop b = lane; b < 160; b += 64  (iterations: 3 for lane<32, 2 for lane>=32 -> 160 exact!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) dsv41_mxfp4_gate_up_gemv_kernel(Params p) {
  const int slot_idx = blockIdx.y;
  const int tok = slot_idx / p.topk;
  const int e = p.ids[slot_idx];
  if ((unsigned)e >= (unsigned)p.E) return;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int col0 = blockIdx.x * 16 + wave * 4;
  if (col0 >= I) return;

  constexpr int W_STR = H / 2;   // 2560
  constexpr int S_STR = H / 32;  // 160
  const auto rx = rsrc(p.x + (size_t)tok * H);
  const auto rw = rsrc(p.w13 + (size_t)e * (size_t)(2 * I) * W_STR);
  const auto rs = rsrc(p.s13 + (size_t)e * (size_t)(2 * I) * S_STR);

  // Preload x for this lane's 2..3 blocks of 32 elements (b = lane, lane+64, [lane+128 if lane<32])
  v2h xe0[3][4], xe1[3][4], xo0[3][4], xo1[3][4];
  float xsc[3];
  const int nblk = (lane < 32) ? 3 : 2;
#pragma unroll
  for (int bi = 0; bi < 3; bi++) {
    if (bi < nblk) {
      const int b = lane + bi * 64;
      v4i raw[4];
#pragma unroll
      for (int j = 0; j < 4; j++) raw[j] = BLD(rx, (b * 32 + j * 8) * 2, 0);
      xsc[bi] = unpack32_eo_safe(raw, xe0[bi], xe1[bi], xo0[bi], xo1[bi]);
    }
  }

#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = col0 + k;
    float g_part = 0.f, u_part = 0.f;
#pragma unroll
    for (int bi = 0; bi < 3; bi++) {
      if (bi < nblk) {
        const int b = lane + bi * 64;
        const v4i wg = BLD(rw, c * W_STR + b * 16, 0);
        const v4i wu = BLD(rw, (I + c) * W_STR + b * 16, 0);
        const uint32_t sg = (uint8_t)BLD_U8(rs, c * S_STR + b, 0);
        const uint32_t su = (uint8_t)BLD_U8(rs, (I + c) * S_STR + b, 0);
        float g0 = 0.f, u0 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          g0 = dot8_packed_e2m1_fdot2((uint32_t)wg[j], xe0[bi][j], xe1[bi][j], xo0[bi][j], xo1[bi][j], g0);
          u0 = dot8_packed_e2m1_fdot2((uint32_t)wu[j], xe0[bi][j], xe1[bi][j], xo0[bi][j], xo1[bi][j], u0);
        }
        g_part += g0 * (decode_e8m0(sg) * xsc[bi]);
        u_part += u0 * (decode_e8m0(su) * xsc[bi]);
      }
    }
    const float gv = bf2f(f2bf(wave_sum64(g_part)));
    const float uv = bf2f(f2bf(wave_sum64(u_part)));
    if (lane == 0) {
      const float v = swiglu_act(gv, uv, p.swiglu_limit);
      p.inter[(size_t)slot_idx * I + c] = (uint16_t)f2bf(v);
    }
  }
}

// ============================================================================
// Kernel 3: Native unshuffled MXFP4 Down + deterministic slot-0..topk-1 reduce (M <= 8)
// I=576 -> 18 scale blocks of 32. 1 wave64 per slot (topk waves/block, up to 6 waves = 384 threads).
// Each wave has 64 lanes: 2 groups of 32 lanes (lanes 0..17 active per group -> 2 output cols/iter).
// ============================================================================
__global__ void __launch_bounds__(384, 2) dsv41_mxfp4_down_reduce_gemv_kernel(Params p) {
  const int tok = blockIdx.y;
  const int tid = threadIdx.x;
  const int slot = tid >> 6;
  const int lane = tid & 63;
  const int grp = lane >> 5;       // 0 or 1
  const int lane32 = lane & 31;    // 0..31 (0..17 active for 18 blocks of 32)
  const int tile = blockIdx.x * 16;

  __shared__ float partial[MAX_TOPK][16];

  if (slot < p.topk) {
    const int slot_idx = tok * p.topk + slot;
    const int e = p.ids[slot_idx];
    float weighted[8] = {};
    if ((unsigned)e < (unsigned)p.E) {
      const auto ri = rsrc(p.inter + (size_t)slot_idx * I);
      const auto rw = rsrc(p.w2 + ((size_t)e * H + tile) * (I / 2));
      const auto rs = rsrc(p.s2 + ((size_t)e * H + tile) * (I / 32));
      const float tw = p.tw[slot_idx];

      v2h xe0[4], xe1[4], xo0[4], xo1[4];
      float xsc = 1.f;
      if (lane32 < (I / 32)) {
        v4i raw[4];
#pragma unroll
        for (int j = 0; j < 4; j++) raw[j] = BLD(ri, (lane32 * 32 + j * 8) * 2, 0);
        xsc = unpack32_eo_safe(raw, xe0, xe1, xo0, xo1);
      }

#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int h = r * 2 + grp;
        float d = 0.f;
        if (lane32 < (I / 32)) {
          const v4i w = BLD(rw, h * (I / 2) + lane32 * 16, 0);
          const uint32_t sc = (uint8_t)BLD_U8(rs, h * (I / 32) + lane32, 0);
          float a = 0.f;
#pragma unroll
          for (int j = 0; j < 4; j++) {
            a = dot8_packed_e2m1_fdot2((uint32_t)w[j], xe0[j], xe1[j], xo0[j], xo1[j], a);
          }
          d = a * (decode_e8m0(sc) * xsc);
        }
        // Reduce across 32 lanes
        d += __shfl_xor(d, 1);
        d += __shfl_xor(d, 2);
        d += __shfl_xor(d, 4);
        d += __shfl_xor(d, 8);
        d += __shfl_xor(d, 16);
        weighted[r] = bf2f(f2bf(d * tw));
      }
    }
    if (lane32 == 0) {
#pragma unroll
      for (int r = 0; r < 8; r++) partial[slot][r * 2 + grp] = weighted[r];
    }
  }
  __syncthreads();

  if (tid < 16) {
    float sum = 0.f;
    for (int s = 0; s < p.topk; s++) sum += partial[s][tid];
    p.out[(size_t)tok * H + tile + tid] = (uint16_t)f2bf(sum);
  }
}

// ============================================================================
// Preshuffle kernels for Grouped FP8-MFMA path (2 <= M <= 144)
// ============================================================================

// Preshuffle w13 [E, 2*I, H/2] + s13 [E, 2*I, H/32] ->
//   ws13_out [E, I/16, H/128, 2176] where each k128 block has:
//     [0..63]:    sg (16 x 4B)
//     [64..127]:  su (16 x 4B)
//     [128..1151]: wg (64 lanes x 16B)
//     [1152..2175]: wu (64 lanes x 16B)
__global__ void preshuffle_w13_kernel(
    const uint8_t* __restrict__ w13_in,
    const uint8_t* __restrict__ s13_in,
    uint8_t* __restrict__ ws13_out,
    int E_cnt) {
  const int n16 = blockIdx.x;   // 0..I/16-1 (36)
  const int k128 = blockIdx.y;  // 0..H/128-1 (40)
  const int e = blockIdx.z;     // 0..E_cnt-1
  const int lane = threadIdx.x; // 0..63
  const int lane16 = lane & 15;
  const int kg = lane >> 4;     // 0..3

  constexpr size_t BLK_BYTES = 2176;
  uint8_t* dst = ws13_out + (((size_t)e * (I / 16) + n16) * NB_H128 + k128) * BLK_BYTES;

  auto pack_row = [&](int row, uint8_t* w_dst, uint8_t* s_dst) {
    const uint8_t* w_src = w13_in + ((size_t)e * (2 * I) + row) * (H / 2) + k128 * 64;
    const uint8_t* s_src = s13_in + ((size_t)e * (2 * I) + row) * (H / 32) + k128 * 4;
    uint32_t out_w[4];
#pragma unroll
    for (int kb = 0; kb < 4; kb++) {
      const uint8_t* p8 = w_src + kb * 16 + kg * 4;
      uint32_t ev = 0, od = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint8_t b = p8[i];
        uint8_t lo = b & 0xfu, hi = b >> 4;
        if (lo == 8u) lo = 0u;
        if (hi == 8u) hi = 0u;
        ev |= (uint32_t)lo << (i * 8);
        od |= (uint32_t)hi << (i * 8);
      }
      out_w[kb] = ev | (od << 4);
    }
    *reinterpret_cast<v4i*>(w_dst + lane * 16) = *reinterpret_cast<v4i*>(out_w);
    if (kg == 0) {
      uint32_t sc4 = (uint32_t)s_src[0] | ((uint32_t)s_src[1] << 8) |
                     ((uint32_t)s_src[2] << 16) | ((uint32_t)s_src[3] << 24);
      *reinterpret_cast<uint32_t*>(s_dst + lane16 * 4) = sc4;
    }
  };

  pack_row(n16 * 16 + lane16, dst + 128, dst + 0);
  pack_row(I + n16 * 16 + lane16, dst + 1152, dst + 64);
}

// Unpadded Paired `w2_v4_pair` layout:
//   TP4 (I=576, 9856 B):
//     [0..8191]:    4 full K128 blocks interleaved (n16_even, n16_odd), 2048 B each
//     [8192..9215]: k128=4 paired tail {even_kb16, even_kb17, odd_kb16, odd_kb17} (1024 B -> 1 BLD128!)
//     [9216..9727]: sc_even[0..3] (256 B) + sc_odd[0..3] (256 B) -> 2 BLD128 loads
//     [9728..9855]: {sc_even[4], sc_odd[4]} (128 B) -> 1 BLD64 load
//   TP8 (I=288, 4992 B):
//     [0..4095]:    2 full K128 blocks interleaved (n16_even, n16_odd), 2048 B each
//     [4096..4607]: k128=2 paired tail {even_kb8, odd_kb8} (512 B -> 1 BLD64!)
//     [4608..4863]: {sc_even[0], sc_even[1], sc_odd[0], sc_odd[1]} (256 B -> 1 BLD128!)
//     [4864..4991]: {sc_even[2], sc_odd[2]} (128 B -> 1 BLD64 load)
constexpr size_t W2_V4_TAIL_OFF   = (size_t)FULL_I128 * 2048u;
constexpr size_t W2_V4_TAIL_BYTES = (TP_DEG == 4) ? 1024u : 512u;
constexpr size_t W2_V4_SC_OFF     = W2_V4_TAIL_OFF + W2_V4_TAIL_BYTES;
constexpr size_t W2_V4_SC_TAIL_OFF = W2_V4_SC_OFF + ((TP_DEG == 4) ? 512u : 256u);
constexpr size_t W2_V4_PAIR_BYTES = W2_V4_SC_TAIL_OFF + 128u; // 9856 (TP4) or 4992 (TP8)

__global__ void preshuffle_w2_pair_kernel(
    const uint8_t* __restrict__ w2_in,
    const uint8_t* __restrict__ s2_in,
    uint8_t* __restrict__ ws2_out,
    int E_cnt) {
  const int n32 = blockIdx.x;   // 0..H/32-1 (160)
  const int e = blockIdx.y;     // 0..E_cnt-1
  const int lane = threadIdx.x; // 0..63
  const int lane16 = lane & 15;
  const int kg = lane >> 4;

  uint8_t* dst = ws2_out + ((size_t)e * (H / 32) + n32) * W2_V4_PAIR_BYTES;
  auto pack_n16 = [&](int half, uint32_t tail_out[2], uint32_t sc_out[5]) {
    const int row = (n32 * 2 + half) * 16 + lane16;
    const uint8_t* w_row = w2_in + ((size_t)e * H + row) * (I / 2);
    const uint8_t* s_row = s2_in + ((size_t)e * H + row) * (I / 32);
    auto pack4 = [&](int kb_abs) -> uint32_t {
      const uint8_t* p8 = w_row + kb_abs * 16 + kg * 4;
      uint32_t ev = 0, od = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint8_t b = p8[i];
        uint8_t lo = b & 0xfu, hi = b >> 4;
        if (lo == 8u) lo = 0u;
        if (hi == 8u) hi = 0u;
        ev |= (uint32_t)lo << (i * 8);
        od |= (uint32_t)hi << (i * 8);
      }
      return ev | (od << 4);
    };
    for (int k128 = 0; k128 < FULL_I128; k128++) {
      uint32_t w4[4];
      uint32_t sc4 = 0u;
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        w4[kb] = pack4(k128 * 4 + kb);
        sc4 |= (uint32_t)s_row[k128 * 4 + kb] << (kb * 8);
      }
      *reinterpret_cast<v4i*>(dst + k128 * 2048 + half * 1024 + lane * 16) = *reinterpret_cast<v4i*>(w4);
      sc_out[k128] = sc4;
    }
    if constexpr (TP_DEG == 4) {
      tail_out[0] = pack4(16);
      tail_out[1] = pack4(17);
      sc_out[4] = (uint32_t)s_row[16] | ((uint32_t)s_row[17] << 8);
    } else {
      tail_out[0] = pack4(8);
      tail_out[1] = 0u;
      sc_out[2] = (uint32_t)s_row[8];
    }
  };
  uint32_t ta[2] = {}, tb[2] = {}, sa[5] = {}, sb[5] = {};
  pack_n16(0, ta, sa);
  pack_n16(1, tb, sb);
  if constexpr (TP_DEG == 4) {
    *reinterpret_cast<v4i*>(dst + W2_V4_TAIL_OFF + lane * 16) = (v4i){(int)ta[0], (int)ta[1], (int)tb[0], (int)tb[1]};
    if (kg == 0) {
      *reinterpret_cast<v4i*>(dst + W2_V4_SC_OFF + lane16 * 16) = (v4i){(int)sa[0], (int)sa[1], (int)sa[2], (int)sa[3]};
      *reinterpret_cast<v4i*>(dst + W2_V4_SC_OFF + 256 + lane16 * 16) = (v4i){(int)sb[0], (int)sb[1], (int)sb[2], (int)sb[3]};
      *reinterpret_cast<v2i*>(dst + W2_V4_SC_TAIL_OFF + lane16 * 8) = (v2i){(int)sa[4], (int)sb[4]};
    }
  } else {
    *reinterpret_cast<v2i*>(dst + W2_V4_TAIL_OFF + lane * 8) = (v2i){(int)ta[0], (int)tb[0]};
    if (kg == 0) {
      *reinterpret_cast<v4i*>(dst + W2_V4_SC_OFF + lane16 * 16) = (v4i){(int)sa[0], (int)sa[1], (int)sb[0], (int)sb[1]};
      *reinterpret_cast<v2i*>(dst + W2_V4_SC_TAIL_OFF + lane16 * 8) = (v2i){(int)sa[2], (int)sb[2]};
    }
  }
}

// ============================================================================
// Quantize x [M, H] bf16 -> xq_eo [M, H/4] uint32 + xs_eo [M, H/128] fp32
// ============================================================================
__global__ void __launch_bounds__(64, 8) dsv41_quant_x_eo_kernel(
    const uint16_t* __restrict__ x,
    uint32_t* __restrict__ xq_eo,
    float* __restrict__ xs_eo) {
  const int row = blockIdx.x;
  const int k128 = blockIdx.y;
  const int lane = threadIdx.x;  // 0..63 -> 2 elements per lane
  const int kb = lane >> 4;      // 0..3 (which 32-elem block)
  const int l16 = lane & 15;     // 0..15 (pair index within 32-elem block)

  const uint32_t raw = *reinterpret_cast<const uint32_t*>(x + (size_t)row * H + k128 * 128 + kb * 32 + l16 * 2);
  const float f0 = bf2f(raw & 0xffffu);
  const float f1 = bf2f(raw >> 16);
  float am = fmaxf(fabsf(f0), fabsf(f1));
  am = fmaxf(am, __shfl_xor(am, 1));
  am = fmaxf(am, __shfl_xor(am, 2));
  am = fmaxf(am, __shfl_xor(am, 4));
  am = fmaxf(am, __shfl_xor(am, 8));
  am = fmaxf(am, __shfl_xor(am, 16));
  am = fmaxf(am, __shfl_xor(am, 32));

  const float sc = fmaxf(am, 1e-10f) / 240.f;
  const float inv = 1.f / sc;
  if (lane == 0) xs_eo[(size_t)row * NB_H128 + k128] = sc;

  const uint32_t q_pair = __builtin_amdgcn_cvt_pk_fp8_f32(f0 * inv, f1 * inv, 0, false);
  const uint32_t q_ev = q_pair & 0xffu;
  const uint32_t q_od = (q_pair >> 8) & 0xffu;

  // Pack 4 even bytes and 4 odd bytes across 4 consecutive l16 lanes (kg = l16 >> 2, sub = l16 & 3)
  const int kg = l16 >> 2;
  const int sub = l16 & 3;
  uint32_t ev4 = q_ev << (sub * 8);
  uint32_t od4 = q_od << (sub * 8);
  ev4 |= __shfl_xor(ev4, 1); ev4 |= __shfl_xor(ev4, 2);
  od4 |= __shfl_xor(od4, 1); od4 |= __shfl_xor(od4, 2);

  if (sub == 0) {
    const size_t base = ((size_t)row * NB_H128 + k128) * 32 + (kg * 4 + kb) * 2;
    xq_eo[base + 0] = ev4;
    xq_eo[base + 1] = od4;
  }
}

// 4-wave (256T) quant_x_eo: 4 K128 blocks/WG (10 WGs/row instead of 40 -> 4x fewer WGs, 2.5x faster at M>=64!)
__global__ void __launch_bounds__(256, 4) dsv41_quant_x_eo_4w_kernel(
    const uint16_t* __restrict__ x,
    uint32_t* __restrict__ xq_eo,
    float* __restrict__ xs_eo,
    int M) {
  const int row = blockIdx.x;
  const int wave = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int k128 = blockIdx.y * 4 + wave;
  if (row >= M || k128 >= NB_H128) return;
  const int kb = lane >> 4;
  const int l16 = lane & 15;
  const uint32_t raw = *reinterpret_cast<const uint32_t*>(x + (size_t)row * H + k128 * 128 + kb * 32 + l16 * 2);
  const float f0 = bf2f(raw & 0xffffu);
  const float f1 = bf2f(raw >> 16);
  float am = fmaxf(fabsf(f0), fabsf(f1));
  am = fmaxf(am, __shfl_xor(am, 1));
  am = fmaxf(am, __shfl_xor(am, 2));
  am = fmaxf(am, __shfl_xor(am, 4));
  am = fmaxf(am, __shfl_xor(am, 8));
  am = fmaxf(am, __shfl_xor(am, 16));
  am = fmaxf(am, __shfl_xor(am, 32));
  const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
  const float inv = fast_rcpf(sc);
  if (lane == 0) xs_eo[(size_t)row * NB_H128 + k128] = sc;
  const uint32_t q_pair = __builtin_amdgcn_cvt_pk_fp8_f32(f0 * inv, f1 * inv, 0, false);
  const int kg = l16 >> 2;
  const int sub = l16 & 3;
  uint32_t ev4 = (q_pair & 0xffu) << (sub * 8);
  uint32_t od4 = ((q_pair >> 8) & 0xffu) << (sub * 8);
  ev4 |= __shfl_xor(ev4, 1); ev4 |= __shfl_xor(ev4, 2);
  od4 |= __shfl_xor(od4, 1); od4 |= __shfl_xor(od4, 2);
  if (sub == 0) {
    const size_t base = ((size_t)row * NB_H128 + k128) * 32 + (kg * 4 + kb) * 2;
    xq_eo[base + 0] = ev4;
    xq_eo[base + 1] = od4;
  }
}

// ============================================================================
// Parallel 512T Bucket Group Builder (replaces 24us serial tid==0 loop with ~1.5us parallel scan!)
// Supports M=1..256, E=128 or 384, topk=3 or 6.
// ============================================================================
__device__ __forceinline__ int wave_excl_scan64(int v, int lane) {
  int x = v;
#pragma unroll
  for (int d = 1; d < 64; d <<= 1) {
    int up = __shfl_up(x, d, 64);
    if (lane >= d) x += up;
  }
  return x - v;
}

__global__ void __launch_bounds__(512, 1) dsv41_build_groups_fast_kernel(GroupedParams p) {
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int n_slots = p.M * p.topk;

  __shared__ int sm_cnt[MAX_E];
  __shared__ int sm_off[MAX_E];
  __shared__ int sm_wsum[8];

  if (tid < p.E) sm_cnt[tid] = 0;
  __syncthreads();

  for (int s = tid; s < n_slots; s += 512) {
    const int e = p.ids[s];
    if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm_cnt[e], 1);
  }
  __syncthreads();

  const int c = (tid < p.E) ? sm_cnt[tid] : 0;
  const int chunks = (c + 15) >> 4;
  const int w_excl = wave_excl_scan64(chunks, lane);
  const int w_tot = __shfl(w_excl + chunks, 63, 64);
  if (lane == 0) sm_wsum[wave] = w_tot;
  __syncthreads();

  // Tiny 8-element wave prefix sum
  int base_w = 0;
#pragma unroll
  for (int w = 0; w < 8; w++) {
    if (w < wave) base_w += sm_wsum[w];
  }
  const int g_off = base_w + w_excl;
  if (tid < p.E) {
    sm_off[tid] = g_off;
    if (c > 0) {
      for (int ch = 0; ch < chunks; ch++) {
        const int rem = c - ch * 16;
        p.grp_exp[g_off + ch] = tid;
        p.grp_cnt[g_off + ch] = (rem < 16) ? rem : 16;
      }
    }
    sm_cnt[tid] = 0;
  }
  if (tid == 0) {
    int total_ng = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) total_ng += sm_wsum[w];
    p.num_grps[0] = total_ng;
  }
  __syncthreads();

  for (int s = tid; s < n_slots; s += 512) {
    const int e = p.ids[s];
    if ((unsigned)e < (unsigned)p.E) {
      const int pos = atomicAdd(&sm_cnt[e], 1);
      const int g = sm_off[e] + (pos >> 4);
      p.grp_slots[g * 16 + (pos & 15)] = s;
    }
  }
}

constexpr int BM64_ROUTE_PARTS = TP_DEG == 8 ? 16 : 1;

__device__ __forceinline__ void bm64_histogram(
    const GroupedParams& p, int start, int stop, int* hist) {
  const int tid = threadIdx.x;
  if (tid < p.E) hist[tid] = 0;
  __syncthreads();
  for (int s = start + tid; s < stop; s += 512) {
    const int e = p.ids[s];
    if ((unsigned)e < (unsigned)p.E) atomicAdd(&hist[e], 1);
  }
  __syncthreads();
}

// Use the not-yet-initialized accumulator as transient partition histograms.
// The next dispatch consumes all counts before the BM64 accumulator clear.
template<int PARTS>
__global__ void __launch_bounds__(512) dsv41_bm64_hist_kernel(GroupedParams p) {
  __shared__ int hist[MAX_E];
  const int slots = p.M * p.topk;
  const int span = (slots + PARTS - 1) / PARTS;
  const int start = (int)blockIdx.x * span;
  bm64_histogram(p, start, min(slots, start + span), hist);
  if (threadIdx.x < p.E)
    reinterpret_cast<int*>(p.down)[blockIdx.x * p.E + threadIdx.x] = hist[threadIdx.x];
}

// Assign each partition a disjoint slice of every expert's output slots.
__global__ void __launch_bounds__(512, 1) dsv41_build_groups_bm64_kernel(GroupedParams p) {
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int n_slots = p.M * p.topk;

  __shared__ int sm_cnt[MAX_E];
  __shared__ int sm_off[MAX_E];
  __shared__ int sm_wsum[8];

  const int part = BM64_ROUTE_PARTS == 1 ? 0 : (int)blockIdx.x;
  const int span = (n_slots + BM64_ROUTE_PARTS - 1) / BM64_ROUTE_PARTS;
  const int start = part * span, stop = min(n_slots, start + span);
  int c = 0, before = 0;
  if constexpr (BM64_ROUTE_PARTS == 1) {
    bm64_histogram(p, start, stop, sm_cnt);
    if (tid < p.E) c = sm_cnt[tid];
  } else if (tid < p.E) {
    const int* hist = reinterpret_cast<const int*>(p.down);
#pragma unroll
    for (int b = 0; b < BM64_ROUTE_PARTS; ++b) {
      const int v = hist[b * p.E + tid];
      c += v;
      if (b < part) before += v;
    }
  }
  const int chunks = (c + 63) >> 6;
  const int w_excl = wave_excl_scan64(chunks, lane);
  const int w_tot = __shfl(w_excl + chunks, 63, 64);
  if (lane == 0) sm_wsum[wave] = w_tot;
  __syncthreads();

  int base_w = 0;
#pragma unroll
  for (int w = 0; w < 8; w++) {
    if (w < wave) base_w += sm_wsum[w];
  }
  const int g_off = base_w + w_excl;
  if (tid < p.E) {
    sm_off[tid] = g_off;
    if (part == 0) {
      for (int ch = 0; ch < chunks; ch++) {
        const int rem = c - ch * 64;
        p.grp_exp[g_off + ch] = tid;
        p.grp_cnt[g_off + ch] = (rem < 64) ? rem : 64;
      }
    }
    sm_cnt[tid] = before;
  }
  if (part == 0 && tid == 0) {
    int total_ng = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) total_ng += sm_wsum[w];
    p.num_grps[0] = total_ng;
  }
  __syncthreads();

  for (int s = start + tid; s < stop; s += 512) {
    const int e = p.ids[s];
    if ((unsigned)e < (unsigned)p.E) {
      const int pos = atomicAdd(&sm_cnt[e], 1);
      const int g = sm_off[e] + (pos >> 6);
      p.grp_slots[g * 64 + (pos & 63)] = s;
    }
  }
}

// Fused Router Top-K + 512T Bucket GroupBuild for non-persistent path (eliminates 1 kernel launch + global ids roundtrip!).
__global__ void __launch_bounds__(512, 1) dsv41_router_topk_and_build_groups_kernel(GroupedParams p) {
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  // Direct LDS histogram + slot list for M <= 64 (max 64 rows, at most 64 slots/expert -> uint16_t!)
  // Actually M <= 64 means a single expert can be selected at most M <= 64 times.
  // Using sm_slots[MAX_E][16] only fits cnt <= 16; for M > 16 an expert could have > 16 tokens!
  // So keep sm_ids[64 * 6] (384 ints = 1.5 KB) in LDS so we NEVER read global p.ids back, AND
  // for M <= 16 use 1-pass direct ballot/popcll (0 wave_excl_scan64), for M > 16 use LDS sm_ids!
  __shared__ int sm_cnt[MAX_E];
  __shared__ int sm_off[MAX_E];
  __shared__ int sm_wsum[8];
  __shared__ int sm_ids[64 * MAX_TOPK];

  if (tid < p.E) sm_cnt[tid] = 0;
  __syncthreads();

  for (int row = wave; row < p.M; row += 8) {
    const int e = router_topk_wave64<false>(
        p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
        p.routed_scaling_factor, row, p.M, p.E, p.topk, lane);
    if (lane < p.topk) {
      sm_ids[row * p.topk + lane] = e;
      if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm_cnt[e], 1);
    }
  }
  __syncthreads();

  const int c = (tid < p.E) ? sm_cnt[tid] : 0;
  const int chunks = (c + 15) >> 4;
  // Fast path when all chunks <= 1 (always true for M <= 16, usually true for M <= 64!)
  // Use ballot+popcll when max chunks <= 1? Actually chunks is small, scan is 12 cycles; keeping exact multi-chunk support with LDS sm_ids avoids any global readback!
  const int w_excl = wave_excl_scan64(chunks, lane);
  const int w_tot = __shfl(w_excl + chunks, 63, 64);
  if (lane == 0) sm_wsum[wave] = w_tot;
  __syncthreads();

  int base_w = 0;
#pragma unroll
  for (int w = 0; w < 8; w++) {
    if (w < wave) base_w += sm_wsum[w];
  }
  const int g_off = base_w + w_excl;
  if (tid < p.E) {
    sm_off[tid] = g_off;
    if (c > 0) {
      for (int ch = 0; ch < chunks; ch++) {
        const int rem = c - ch * 16;
        p.grp_exp[g_off + ch] = tid;
        p.grp_cnt[g_off + ch] = (rem < 16) ? rem : 16;
      }
    }
    sm_cnt[tid] = 0;
  }
  if (tid == 0) {
    int total_ng = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) total_ng += sm_wsum[w];
    p.num_grps[0] = total_ng;
  }
  __syncthreads();

  const int n_slots = p.M * p.topk;
  for (int s = tid; s < n_slots; s += 512) {
    const int e = sm_ids[s];
    if ((unsigned)e < (unsigned)p.E) {
      const int pos = atomicAdd(&sm_cnt[e], 1);
      const int g = sm_off[e] + (pos >> 4);
      p.grp_slots[g * 16 + (pos & 15)] = s;
    }
  }
}

// ============================================================================
// Shared GU & DN Device Helpers (512T = 8 waves, 3-tier cnt==1/2/3+, LDS-staged DN!)
// ============================================================================

__device__ __forceinline__ void gu_half_cnt1(
    const v4i& w, uint32_t s, long a0, long a1, long a2, long a3, float xs0, float& acc) {
  float c0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)w[0]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float c1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)w[1]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float b  = c0 * e8m0_kb0(s);
  float c2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)w[2]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  b += c1 * e8m0_fast(s, 1);
  float c3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)w[3]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  b += c2 * e8m0_fast(s, 2);
  b += c3 * e8m0_fast(s, 3);
  acc += b * xs0;
}
__device__ __forceinline__ void gu_half_cnt2(
    const v4i& w, uint32_t s, long a0, long a1, long a2, long a3, v2f xs01, v2f& acc) {
  v4f c0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)w[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f c1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)w[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v2f b  = (v2f){c0[0], c0[1]} * e8m0_kb0(s);
  v4f c2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)w[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  b += (v2f){c1[0], c1[1]} * e8m0_fast(s, 1);
  v4f c3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)w[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  b += (v2f){c2[0], c2[1]} * e8m0_fast(s, 2);
  b += (v2f){c3[0], c3[1]} * e8m0_fast(s, 3);
  acc += b * xs01;
}
__device__ __forceinline__ void gu_half_general(
    const v4i& w, uint32_t s, long a0, long a1, long a2, long a3, v4f xs_v, v4f& acc) {
  v4f c0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)w[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f c1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)w[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f b  = c0 * e8m0_kb0(s);
  v4f c2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)w[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  b += c1 * e8m0_fast(s, 1);
  v4f c3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)w[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  b += c2 * e8m0_fast(s, 2);
  b += c3 * e8m0_fast(s, 3);
  acc += b * xs_v;
}
__device__ __forceinline__ void gu_step_cnt1(
    const v4i& wg, const v4i& wu, uint32_t sg, uint32_t su,
    const v4i& a01, const v4i& a23, float xs0, float& g_acc, float& u_acc) {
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
  g_acc += gb * xs0;
  u_acc += ub * xs0;
  sched_8mfma_valu<10>();
  __builtin_amdgcn_sched_group_barrier(0x0002, 8, 0);
}
__device__ __forceinline__ void gu_step_cnt2(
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
__device__ __forceinline__ void gu_step_general(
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

// A resident cross-tail workgroup can double-buffer a single-row tile, but not
// the four-accumulator multi-row tile. Standalone groups can buffer both.
template <bool PREFETCH, class Load, class Step>
__device__ __forceinline__ void gu_k5(int first, Load load, Step step) {
  if constexpr (PREFETCH) {
    auto current = load(first);
#pragma unroll 2
    for (int k = first + 1; k < first + 5; ++k) {
      auto next = load(k);
      __builtin_amdgcn_sched_barrier(0);
      step(current);
      current = next;
    }
    step(current);
  } else {
#pragma unroll 1
    for (int k = first; k < first + 5; ++k) {
      auto current = load(k);
      if constexpr (TP_DEG == 8) __builtin_amdgcn_sched_barrier(0);
      step(current);
    }
  }
}

// One workgroup for each gate or up tile. Keep the eight K stripes and their
// reduction order; sh_down is dead until every gate/up producer has finished.
template <bool CROSS>
__device__ __forceinline__ void shared_gu_pair(
    const GroupedParams& p, const LayerTailAttnParams& lt, uint32_t* bank, unsigned epoch,
    int tile, int shard, float red[8][16][16]) {
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, kg = lane >> 4;
  const int n16 = tile >> 1, up = tile & 1, n = up * (I / 16) + n16;
  const auto flags = rsrc(bank);
  if (tid == 0) {
    const uint32_t off = (PF_OFF_ATTN_DONE + shard * 16) * 4;
    for (int spin = 0; (unsigned)BLD1(flags, off, A_SC1) != epoch; ++spin) {
      if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
      if (spin >= 8) __builtin_amdgcn_s_sleep(2);
    }
  }
  bar();
  inv_l1();
  const auto rw = rsrc(p.sh_w13_pack + (size_t)n * NB_H128 * 2048);
  const auto rs = rsrc(p.sh_s13_pack + (size_t)(n / 2) * NB_H128 * 4);
  const auto rx = rsrc(lt.ffn_in);
  const unsigned xb = (min(lane & 15, p.M - 1) * H + kg * 8) * 2;
  v4f acc = {};
#pragma unroll 1
  for (int i = 0; i < 5; ++i) {
    const int kb = wave * 5 + i, off = kb * 2048 + lane * 16;
    const v4i weights[2] = {BLD(rw, off, A_W), BLD(rw, off + 1024, A_W)};
    const v4f scale = __builtin_bit_cast(v4f, BLD(rs, kb * 16, 0));
    v4f within = {};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const v4i x = BLD(rx, xb + kb * 256 + q * 64, A_SC1);
      const v4i w = weights[q >> 1];
      v4f part = mfma_bf16(lo_bf4(x), unpack_fp8x4_bf16(w[(q & 1) * 2]), (v4f){});
      part = mfma_bf16(hi_bf4(x), unpack_fp8x4_bf16(w[(q & 1) * 2 + 1]), part);
      if constexpr (CROSS) acc += part * scale[q];
      else if (q == 0) within = part * scale[q];
      else within += part * scale[q];
    }
    if constexpr (!CROSS) acc += within;
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) red[wave][kg * 4 + r][lane & 15] = acc[r];
  bar();
  const int row = tid >> 4, col = tid & 15;
  float value = 0.f;
  if (row < p.M) {
#pragma unroll
    for (int w = 0; w < 8; ++w) value += red[w][row][col];
  }
  const auto tmp = rsrc(p.sh_down);
  const uint32_t off = (row * I + n16 * 16 + col) * sizeof(float);
  const uint32_t flag = (PF_OFF_SH_GATE + n16) * 4;
  if (!up) {
    if (row < p.M) __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(value), tmp, off, 0, A_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, flags, flag, 0, A_SC1);
  } else {
    if (tid == 0) {
      for (int spin = 0; (unsigned)BLD1(flags, flag, A_SC1) != epoch; ++spin) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 16) __builtin_amdgcn_s_sleep(1);
      }
    }
    bar();
    if (row < p.M) {
      const float gate = __int_as_float(BLD1(tmp, off, A_SC1));
      const unsigned v = f2bf(swiglu_act(gate, value, p.swiglu_limit));
      const unsigned hi = __builtin_amdgcn_mov_dpp(v, 0x0b1, 0xf, 0xf, true);
      if (!(col & 1)) {
        const auto out = rsrc(p.sh_inter);
        const uint32_t dst = (row * I_PAD + n16 * 16 + col) * 2;
        __builtin_amdgcn_raw_buffer_store_b32(v | (hi << 16), out, dst, 0, A_SC1);
        if (n16 < I_PAD_N16) __builtin_amdgcn_raw_buffer_store_b32(0, out, dst + I * 2, 0, A_SC1);
      }
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) atomicAdd(bank + PF_OFF_SH_DONE, 1u);
}

// Eight waves split K for one 32-column tile. Publish inter_q with A_SC1 in resident kernels.
// Inputs (xq_eo, xs_eo, grp_*) are read with aux=0 (L1-cached; Phase 1->2 gate already calls inv_l1()!).
template <bool COHERENT_OUT, bool PIPE = false>
__device__ __forceinline__ void run_gu_tile_512t(
    const GroupedParams& p, int g, int n32,
    float sm_g[4][16][32], float sm_u[4][16][32]) {
  int tid = threadIdx.x;
  asm volatile("" : "+v"(tid));  // Rematerialize lane indices here, not across the preceding stage.
  const int wave = tid >> 6, lane = tid & 63, lane16 = lane & 15, kg = lane >> 4;
  // 8-way K-split Dual-N16 (all 8 waves share 1 xq_eo/xs_eo load across 2 n16 tiles, 5 K128/wave!)
  // Single-barrier reduction for cnt <= 8 using sg8[8][8][32] + su8[8][8][32] = 16 KB exact;
  // 2-stage fallback for rare cnt > 8 using sgu[8][16][32] overlay (ZERO extra LDS, 0 spills!).
  float (*sg8)[8][32]  = reinterpret_cast<float (*)[8][32]>(sm_g);
  float (*su8)[8][32]  = reinterpret_cast<float (*)[8][32]>(sm_u);
  float (*sgu)[16][32] = reinterpret_cast<float (*)[16][32]>(sm_g);

  const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
  const int e = __builtin_amdgcn_readfirstlane(BLD1(r_ge, (uint32_t)(g * 4), 0));
  const int cnt = __builtin_amdgcn_readfirstlane(BLD1(r_gc, (uint32_t)(g * 4), 0));
  const int slot0 = __builtin_amdgcn_readfirstlane(BLD1(r_gs, (uint32_t)(g * 16 * 4), 0));
  const int n32_u = __builtin_amdgcn_readfirstlane(n32);

  constexpr size_t BLK_BYTES = 2176;
  const auto ra = rsrc(p.xq_eo);
  const auto rxs = rsrc(p.xs_eo);
  const auto rws0 = rsrc(p.w13_p + ((size_t)e * (I / 16) + n32_u * 2 + 0) * NB_H128 * BLK_BYTES);
  const auto rws1 = rsrc(p.w13_p + ((size_t)e * (I / 16) + n32_u * 2 + 1) * NB_H128 * BLK_BYTES);
  const int k_start = wave * 5;
  auto load_block = [&](int k, int tok, auto load_scale) {
    const uint32_t blk = k * BLK_BYTES;
    const uint32_t soff = blk + lane16 * 4, woff = blk + lane * 16;
    const uint32_t aoff = ((tok * NB_H128 + k) * 4 + kg) * 32;
    struct Block {
      v4i wg0, wu0;
      uint32_t sg0, su0;
      v4i wg1, wu1;
      uint32_t sg1, su1;
      v4i a01, a23;
      decltype(load_scale(k)) xs;
    };
    return Block{BLD(rws0, woff + 128, A_W), BLD(rws0, woff + 1152, A_W),
                 (uint32_t)BLD1(rws0, soff, A_W), (uint32_t)BLD1(rws0, soff + 64, A_W),
                 BLD(rws1, woff + 128, A_W), BLD(rws1, woff + 1152, A_W),
                 (uint32_t)BLD1(rws1, soff, A_W), (uint32_t)BLD1(rws1, soff + 64, A_W),
                 BLD(ra, aoff, 0), BLD(ra, aoff + 16, 0), load_scale(k)};
  };
  auto xscale = [&](int tok, int k) {
    return __uint_as_float(BLD1(rxs, (uint32_t)((tok * NB_H128 + k) * 4), 0));
  };

  float gv = 0.f, uv = 0.f;
  const int sw = tid >> 5;
  const int sl = tid & 31;

  if (cnt == 1) {
    const int tok0 = slot0 / p.topk;
    float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
    auto scale = [&](int k) { return xscale(tok0, k); };
    auto load = [&](int k) { return load_block(k, tok0, scale); };
    gu_k5<PIPE>(k_start, load, [&](const auto& b) {
      gu_step_cnt1(b.wg0, b.wu0, b.sg0, b.su0, b.a01, b.a23, b.xs, g0, u0);
      gu_step_cnt1(b.wg1, b.wu1, b.sg1, b.su1, b.a01, b.a23, b.xs, g1, u1);
    });
    if (kg == 0) {
      sg8[wave][0][lane16] = g0; sg8[wave][0][16 + lane16] = g1;
      su8[wave][0][lane16] = u0; su8[wave][0][16 + lane16] = u1;
    }
    bar();
    if (sw == 0) {
      gv = (sg8[0][0][sl] + sg8[1][0][sl] + sg8[2][0][sl] + sg8[3][0][sl])
         + (sg8[4][0][sl] + sg8[5][0][sl] + sg8[6][0][sl] + sg8[7][0][sl]);
      uv = (su8[0][0][sl] + su8[1][0][sl] + su8[2][0][sl] + su8[3][0][sl])
         + (su8[4][0][sl] + su8[5][0][sl] + su8[6][0][sl] + su8[7][0][sl]);
    }
  } else if (cnt == 2) {
    const int slot1 = __builtin_amdgcn_readfirstlane(BLD1(r_gs, (uint32_t)((g * 16 + 1) * 4), 0));
    const int tok0 = slot0 / p.topk;
    const int tok1 = slot1 / p.topk;
    const int my_tok = (lane16 == 1) ? tok1 : tok0;
    v2f g0 = {0.f, 0.f}, u0 = {0.f, 0.f}, g1 = {0.f, 0.f}, u1 = {0.f, 0.f};
    auto scale = [&](int k) { return v2f{xscale(tok0, k), xscale(tok1, k)}; };
    auto load = [&](int k) { return load_block(k, my_tok, scale); };
    gu_k5<PIPE && !COHERENT_OUT>(k_start, load, [&](const auto& b) {
      gu_step_cnt2(b.wg0, b.wu0, b.sg0, b.su0, b.a01, b.a23, b.xs, g0, u0);
      gu_step_cnt2(b.wg1, b.wu1, b.sg1, b.su1, b.a01, b.a23, b.xs, g1, u1);
    });
    if (kg == 0) {
      sg8[wave][0][lane16] = g0[0]; sg8[wave][0][16 + lane16] = g1[0];
      su8[wave][0][lane16] = u0[0]; su8[wave][0][16 + lane16] = u1[0];
      sg8[wave][1][lane16] = g0[1]; sg8[wave][1][16 + lane16] = g1[1];
      su8[wave][1][lane16] = u0[1]; su8[wave][1][16 + lane16] = u1[1];
    }
    bar();
    if (sw < 2) {
      gv = (sg8[0][sw][sl] + sg8[1][sw][sl] + sg8[2][sw][sl] + sg8[3][sw][sl])
         + (sg8[4][sw][sl] + sg8[5][sw][sl] + sg8[6][sw][sl] + sg8[7][sw][sl]);
      uv = (su8[0][sw][sl] + su8[1][sw][sl] + su8[2][sw][sl] + su8[3][sw][sl])
         + (su8[4][sw][sl] + su8[5][sw][sl] + su8[6][sw][sl] + su8[7][sw][sl]);
    }
  } else {
    int my_tok;
    if constexpr (COHERENT_OUT) {
      const int my_slot = (lane16 < cnt) ? BLD1(r_gs, (uint32_t)((g * 16 + lane16) * 4), 0) : slot0;
      my_tok = my_slot / p.topk;
    } else {
      // Inactive MFMA rows can read the last valid slot. Issue one unmasked
      // gather, then divide by the target/draft top-k without a vector divide.
      const int my_slot = BLD1(r_gs, (uint32_t)((g * 16 + min(lane16, cnt - 1)) * 4), 0);
      my_tok = (p.topk == 6) ? my_slot / 6 : my_slot / 3;
    }
    v4f g0 = {0.f, 0.f, 0.f, 0.f}, u0 = {0.f, 0.f, 0.f, 0.f};
    v4f g1 = {0.f, 0.f, 0.f, 0.f}, u1 = {0.f, 0.f, 0.f, 0.f};
    auto scale = [&](int k) { return xscale(my_tok, k); };
    auto load = [&](int k) { return load_block(k, my_tok, scale); };
    gu_k5<PIPE && !COHERENT_OUT>(k_start, load, [&](const auto& b) {
      gu_step_general(b.wg0, b.wu0, b.sg0, b.su0, b.a01, b.a23, b.xs, kg, g0, u0);
      gu_step_general(b.wg1, b.wu1, b.sg1, b.su1, b.a01, b.a23, b.xs, kg, g1, u1);
    });
    if (cnt <= 8) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row = kg * 4 + r;
        if (row < cnt) {
          sg8[wave][row][lane16] = g0[r]; sg8[wave][row][16 + lane16] = g1[r];
          su8[wave][row][lane16] = u0[r]; su8[wave][row][16 + lane16] = u1[r];
        }
      }
      bar();
      if (sw < cnt) {
        gv = (sg8[0][sw][sl] + sg8[1][sw][sl] + sg8[2][sw][sl] + sg8[3][sw][sl])
           + (sg8[4][sw][sl] + sg8[5][sw][sl] + sg8[6][sw][sl] + sg8[7][sw][sl]);
        uv = (su8[0][sw][sl] + su8[1][sw][sl] + su8[2][sw][sl] + su8[3][sw][sl])
           + (su8[4][sw][sl] + su8[5][sw][sl] + su8[6][sw][sl] + su8[7][sw][sl]);
      }
    } else {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row = kg * 4 + r;
        if (row < cnt) { sgu[wave][row][lane16] = g0[r]; sgu[wave][row][16 + lane16] = g1[r]; }
      }
      bar();
      if (sw < cnt) {
        gv = (sgu[0][sw][sl] + sgu[1][sw][sl] + sgu[2][sw][sl] + sgu[3][sw][sl])
           + (sgu[4][sw][sl] + sgu[5][sw][sl] + sgu[6][sw][sl] + sgu[7][sw][sl]);
      }
      bar();
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row = kg * 4 + r;
        if (row < cnt) { sgu[wave][row][lane16] = u0[r]; sgu[wave][row][16 + lane16] = u1[r]; }
      }
      bar();
      if (sw < cnt) {
        uv = (sgu[0][sw][sl] + sgu[1][sw][sl] + sgu[2][sw][sl] + sgu[3][sw][sl])
           + (sgu[4][sw][sl] + sgu[5][sw][sl] + sgu[6][sw][sl] + sgu[7][sw][sl]);
      }
    }
  }

  // Zero-Quant BF16 Handoff: store 32 bf16 SwiGLU directly into p.inter_q ([slot, I=576] bf16)!
  if (sw < cnt) {
    const int slot = (sw == 0) ? slot0 : BLD1(r_gs, (uint32_t)((g * 16 + sw) * 4), 0);
    const uint32_t b16 = f2bf(swiglu_act(gv, uv, p.swiglu_limit));
    const uint32_t b16_hi = __builtin_amdgcn_mov_dpp(b16, 0x0b1, 0xf, 0xf, true);
    if ((sl & 1) == 0) {
      const auto r_ibf = rsrc(p.inter_q);
      const uint32_t boff = (uint32_t)(((size_t)slot * I + n32_u * 32 + sl) * 2);
      if constexpr (COHERENT_OUT) {
        __builtin_amdgcn_raw_buffer_store_b32(b16 | (b16_hi << 16), r_ibf, boff, 0, A_SC1);
      } else {
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(p.inter_q) + (size_t)slot * I + n32_u * 32 + sl) = b16 | (b16_hi << 16);
      }
    }
  }
}

// 512T Split-K=2 GU for small ng (ng <= 16 -> 36 WGs/group = 216 WGs @ M=1 vs 108 WGs!).
// Each WG computes 1 (group g, n16 = 0..35) with 8 K-splits (5 K128/wave, 2-stage ping-pong!)
// -> writes bf16x2 SwiGLU into p.down[slot, n16*16..+15] (coalesced 32-bit stores, disjoint scratch before DN!)
// -> 2nd WG of each n32 pair (n16 ^ 1) reads partner half with coalesced BLD1, quantizes 32 cols to inter_q/inter_s!
// ZERO extra global buffer allocation (reuses p.down[slot, 0..575] which is dead during GU!).
__device__ __forceinline__ void run_gu_n16_sk2_512t(
    const GroupedParams& p, uint32_t* bank, int g, int n16,
    int tid, int wave, int lane, int lane16, int kg,
    float sm_g[4][16][32], float sm_u[4][16][32]) {
  float (*sg8)[16][16] = reinterpret_cast<float (*)[16][16]>(sm_g);
  float (*su8)[16][16] = reinterpret_cast<float (*)[16][16]>(sm_u);
  const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
  const int e = __builtin_amdgcn_readfirstlane(BLD1(r_ge, (uint32_t)(g * 4), 0));
  const int cnt = __builtin_amdgcn_readfirstlane(BLD1(r_gc, (uint32_t)(g * 4), 0));
  const int slot0 = __builtin_amdgcn_readfirstlane(BLD1(r_gs, (uint32_t)(g * 16 * 4), 0));
  constexpr size_t BLK_BYTES = 2176;
  const auto ra = rsrc(p.xq_eo);
  const auto rxs = rsrc(p.xs_eo);
  const auto rws = rsrc(p.w13_p + ((size_t)e * (I / 16) + n16) * NB_H128 * BLK_BYTES);
  const int k_start = wave * 5;
  const int k_end = k_start + 5;

  const uint32_t blk0 = (uint32_t)(k_start * BLK_BYTES);
  v4i wg = BLD(rws, blk0 + lane * 16 + 128, A_W);
  v4i wu = BLD(rws, blk0 + lane * 16 + 1152, A_W);
  uint32_t sg = (uint32_t)BLD1(rws, blk0 + lane16 * 4, A_W);
  uint32_t su = (uint32_t)BLD1(rws, blk0 + lane16 * 4 + 64, A_W);

  if (cnt == 1) {
    const uint32_t blk1 = (uint32_t)((k_start + 1) * BLK_BYTES);
    v4i wg1 = BLD(rws, blk1 + lane * 16 + 128, A_W);
    v4i wu1 = BLD(rws, blk1 + lane * 16 + 1152, A_W);
    uint32_t sg1 = (uint32_t)BLD1(rws, blk1 + lane16 * 4, A_W);
    uint32_t su1 = (uint32_t)BLD1(rws, blk1 + lane16 * 4 + 64, A_W);
    const int tok0 = slot0 / p.topk;
    float g_acc = 0.f, u_acc = 0.f;
#pragma unroll 1
    for (int k128 = k_start; k128 < k_end; k128++) {
      v4i wg_n, wu_n;
      uint32_t sg_n = 0u, su_n = 0u;
      if (k128 + 2 < k_end) {
        const uint32_t blkn = (uint32_t)((k128 + 2) * BLK_BYTES);
        wg_n = BLD(rws, blkn + lane * 16 + 128, A_W);
        wu_n = BLD(rws, blkn + lane * 16 + 1152, A_W);
        sg_n = (uint32_t)BLD1(rws, blkn + lane16 * 4, A_W);
        su_n = (uint32_t)BLD1(rws, blkn + lane16 * 4 + 64, A_W);
      }
      const uint32_t aoff = (uint32_t)(((tok0 * NB_H128 + k128) * 4 + kg) * 32);
      gu_step_cnt1(wg, wu, sg, su, BLD(ra, aoff, 0), BLD(ra, aoff + 16, 0),
                   __uint_as_float(BLD1(rxs, (uint32_t)((tok0 * NB_H128 + k128) * 4), 0)), g_acc, u_acc);
      wg = wg1; wu = wu1; sg = sg1; su = su1;
      wg1 = wg_n; wu1 = wu_n; sg1 = sg_n; su1 = su_n;
    }
    if (kg == 0) {
      sg8[wave][0][lane16] = g_acc;
      su8[wave][0][lane16] = u_acc;
    }
  } else if (cnt == 2) {
    const int slot1 = BLD1(r_gs, (uint32_t)((g * 16 + 1) * 4), 0);
    const int tok0 = slot0 / p.topk;
    const int tok1 = slot1 / p.topk;
    const int my_tok = (lane16 == 1) ? tok1 : tok0;
    v2f g_acc = {0.f, 0.f}, u_acc = {0.f, 0.f};
#pragma unroll 1
    for (int k128 = k_start; k128 < k_end; k128++) {
      v4i wg_n, wu_n;
      uint32_t sg_n = 0u, su_n = 0u;
      if (k128 + 1 < k_end) {
        const uint32_t blkn = (uint32_t)((k128 + 1) * BLK_BYTES);
        wg_n = BLD(rws, blkn + lane * 16 + 128, A_W);
        wu_n = BLD(rws, blkn + lane * 16 + 1152, A_W);
        sg_n = (uint32_t)BLD1(rws, blkn + lane16 * 4, A_W);
        su_n = (uint32_t)BLD1(rws, blkn + lane16 * 4 + 64, A_W);
      }
      const uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128) * 4 + kg) * 32);
      gu_step_cnt2(wg, wu, sg, su, BLD(ra, aoff, 0), BLD(ra, aoff + 16, 0),
                   (v2f){__uint_as_float(BLD1(rxs, (uint32_t)((tok0 * NB_H128 + k128) * 4), 0)),
                         __uint_as_float(BLD1(rxs, (uint32_t)((tok1 * NB_H128 + k128) * 4), 0))},
                   g_acc, u_acc);
      wg = wg_n; wu = wu_n; sg = sg_n; su = su_n;
    }
    if (kg == 0) {
      sg8[wave][0][lane16] = g_acc[0]; su8[wave][0][lane16] = u_acc[0];
      sg8[wave][1][lane16] = g_acc[1]; su8[wave][1][lane16] = u_acc[1];
    }
  } else {
    const int my_slot = (lane16 < cnt) ? BLD1(r_gs, (uint32_t)((g * 16 + lane16) * 4), 0) : slot0;
    const int my_tok = my_slot / p.topk;
    v4f g_acc = {0.f, 0.f, 0.f, 0.f}, u_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int k128 = k_start; k128 < k_end; k128++) {
      v4i wg_n, wu_n;
      uint32_t sg_n = 0u, su_n = 0u;
      if (k128 + 1 < k_end) {
        const uint32_t blkn = (uint32_t)((k128 + 1) * BLK_BYTES);
        wg_n = BLD(rws, blkn + lane * 16 + 128, A_W);
        wu_n = BLD(rws, blkn + lane * 16 + 1152, A_W);
        sg_n = (uint32_t)BLD1(rws, blkn + lane16 * 4, A_W);
        su_n = (uint32_t)BLD1(rws, blkn + lane16 * 4 + 64, A_W);
      }
      const uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128) * 4 + kg) * 32);
      gu_step_general(wg, wu, sg, su, BLD(ra, aoff, 0), BLD(ra, aoff + 16, 0),
                      __uint_as_float(BLD1(rxs, (uint32_t)((my_tok * NB_H128 + k128) * 4), 0)), kg, g_acc, u_acc);
      wg = wg_n; wu = wu_n; sg = sg_n; su = su_n;
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int row = kg * 4 + r;
      if (row < cnt) {
        sg8[wave][row][lane16] = g_acc[r];
        su8[wave][row][lane16] = u_acc[r];
      }
    }
  }
  bar();

  // ZERO-RENDEZVOUS BF16 HANDOFF: store 16 bf16 SwiGLU directly into p.inter_q ([slot, I=576] bf16)!
  const auto r_scr = rsrc(p.inter_q);
  if (tid < cnt * 16) {
    const int r = tid >> 4;
    const int c = tid & 15;
    const int slot = (r == 0) ? slot0 : BLD1(r_gs, (uint32_t)((g * 16 + r) * 4), 0);
    const float gv = (sg8[0][r][c] + sg8[1][r][c] + sg8[2][r][c] + sg8[3][r][c])
                   + (sg8[4][r][c] + sg8[5][r][c] + sg8[6][r][c] + sg8[7][r][c]);
    const float uv = (su8[0][r][c] + su8[1][r][c] + su8[2][r][c] + su8[3][r][c])
                   + (su8[4][r][c] + su8[5][r][c] + su8[6][r][c] + su8[7][r][c]);
    const uint32_t b16 = f2bf(swiglu_act(gv, uv, p.swiglu_limit));
    const uint32_t b16_hi = __builtin_amdgcn_mov_dpp(b16, 0x0b1, 0xf, 0xf, true);
    if ((c & 1) == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(b16 | (b16_hi << 16), r_scr, (uint32_t)(((size_t)slot * I + n16 * 16 + c) * 2), 0, A_SC1);
    }
  }
}

// 512T LDS-Staged DN for 1 (group g, col-chunk nb256 = 0..19) -> 8 waves x 32 cols = 256 cols/WG!
// Stages inter_q[cnt][160] + inter_s[cnt][20] + tw[cnt] + slots[cnt] into LDS ONCE (cuts L2 reads 8x!).
// 3-tier cnt == 1, cnt == 2, cnt >= 3 specialization!
struct DnLds {
  eo4_t si[8][I / 8];    // 9,216 B (TP4: 72) or 4,608 B (TP8: 36)
  float tw[8];           //    32 B
  int slots[8];          //    32 B
};

__device__ __forceinline__ v4f mfma_f16(v4h a, v4h b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ void decode8_e2m1_to_fp16x2(
    uint32_t u32, v2h& we02, v2h& we46, v2h& wo13, v2h& wo57) {
  const uint32_t me = u32 & 0x07070707u;
  const uint32_t hie = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, me) | ((u32 & 0x08080808u) << 4);
  we02 = __builtin_bit_cast(v2h, (uint32_t)__builtin_amdgcn_perm(hie, 0u, 0x05000400u));
  we46 = __builtin_bit_cast(v2h, (uint32_t)__builtin_amdgcn_perm(hie, 0u, 0x07000600u));
  const uint32_t mo = (u32 >> 4) & 0x07070707u;
  const uint32_t hio = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, mo) | (u32 & 0x80808080u);
  wo13 = __builtin_bit_cast(v2h, (uint32_t)__builtin_amdgcn_perm(hio, 0u, 0x05000400u));
  wo57 = __builtin_bit_cast(v2h, (uint32_t)__builtin_amdgcn_perm(hio, 0u, 0x07000600u));
}

template <bool COHERENT_IO>
__device__ __forceinline__ void stage_bf16_8rows_dn(
    const GroupedParams& p, int g, int r_base, int cnt, int wave, int lane, DnLds& dn) {
  const auto r_gs = rsrc(p.grp_slots), r_tw = rsrc(p.tw), r_bf = rsrc(p.inter_q);
  constexpr int IO_AUX = COHERENT_IO ? A_SC1 : 0;
  if (cnt == 1) {
    const int sl = __builtin_amdgcn_readfirstlane(BLD1(r_gs, (uint32_t)((g * 16 + r_base) * 4), 0));
    if (wave == 0 && lane == 0) {
      dn.slots[0] = sl;
      dn.tw[0] = __int_as_float(BLD1(r_tw, (uint32_t)(sl * 4), 0));
    }
    // 8-wave cooperative staging across all 8 waves
    constexpr int N_CH = I / 8;  // 72 (TP4) or 36 (TP8)
    constexpr int CH_PW = (N_CH + 7) / 8;  // 9 (TP4) or 5 (TP8)
    const int ch = wave * CH_PW + lane;
    if (lane < CH_PW && ch < N_CH) {
      const size_t row_off = (size_t)sl * I;
      const v4i raw = BLD(r_bf, (uint32_t)((row_off + ch * 8) * 2), IO_AUX);
      const _Float16 a0 = (_Float16)bf2f((uint32_t)raw[0] & 0xffffu), a1 = (_Float16)bf2f((uint32_t)raw[0] >> 16);
      const _Float16 a2 = (_Float16)bf2f((uint32_t)raw[1] & 0xffffu), a3 = (_Float16)bf2f((uint32_t)raw[1] >> 16);
      const _Float16 a4 = (_Float16)bf2f((uint32_t)raw[2] & 0xffffu), a5 = (_Float16)bf2f((uint32_t)raw[2] >> 16);
      const _Float16 a6 = (_Float16)bf2f((uint32_t)raw[3] & 0xffffu), a7 = (_Float16)bf2f((uint32_t)raw[3] >> 16);
      dn.si[0][ch] = eo4_t{(v2h){a0, a2}, (v2h){a4, a6}, (v2h){a1, a3}, (v2h){a5, a7}};
    }
  } else if (wave < cnt) {
    const int sl = __builtin_amdgcn_readfirstlane(BLD1(r_gs, (uint32_t)((g * 16 + r_base + wave) * 4), 0));
    if (lane == 0) {
      dn.slots[wave] = sl;
      dn.tw[wave] = __int_as_float(BLD1(r_tw, (uint32_t)(sl * 4), 0));
    }
    constexpr int N_CH = I / 8;  // 72 (TP4) or 36 (TP8)
    const size_t row_off = (size_t)sl * I;
    if (lane < N_CH) {
      const v4i raw = BLD(r_bf, (uint32_t)((row_off + lane * 8) * 2), IO_AUX);
      const _Float16 a0 = (_Float16)bf2f((uint32_t)raw[0] & 0xffffu), a1 = (_Float16)bf2f((uint32_t)raw[0] >> 16);
      const _Float16 a2 = (_Float16)bf2f((uint32_t)raw[1] & 0xffffu), a3 = (_Float16)bf2f((uint32_t)raw[1] >> 16);
      const _Float16 a4 = (_Float16)bf2f((uint32_t)raw[2] & 0xffffu), a5 = (_Float16)bf2f((uint32_t)raw[2] >> 16);
      const _Float16 a6 = (_Float16)bf2f((uint32_t)raw[3] & 0xffffu), a7 = (_Float16)bf2f((uint32_t)raw[3] >> 16);
      dn.si[wave][lane] = eo4_t{(v2h){a0, a2}, (v2h){a4, a6}, (v2h){a1, a3}, (v2h){a5, a7}};
    }
    if constexpr (N_CH > 64) {
      if (lane < (N_CH - 64)) {
        const int ch = 64 + lane;
        const v4i r2 = BLD(r_bf, (uint32_t)((row_off + ch * 8) * 2), IO_AUX);
        const _Float16 b0 = (_Float16)bf2f((uint32_t)r2[0] & 0xffffu), b1 = (_Float16)bf2f((uint32_t)r2[0] >> 16);
        const _Float16 b2 = (_Float16)bf2f((uint32_t)r2[1] & 0xffffu), b3 = (_Float16)bf2f((uint32_t)r2[1] >> 16);
        const _Float16 b4 = (_Float16)bf2f((uint32_t)r2[2] & 0xffffu), b5 = (_Float16)bf2f((uint32_t)r2[2] >> 16);
        const _Float16 b6 = (_Float16)bf2f((uint32_t)r2[3] & 0xffffu), b7 = (_Float16)bf2f((uint32_t)r2[3] >> 16);
        dn.si[wave][ch] = eo4_t{(v2h){b0, b2}, (v2h){b4, b6}, (v2h){b1, b3}, (v2h){b5, b7}};
      }
    }
  }
}

// Zero-Quantization, Zero-Shuffle FP16-MFMA (`v_mfma_f32_16x16x16f16`) DN on Unpadded `w2_v4_pair`!
// Works for ALL M=1..48, ALL cnt=1..16, u4-pair BLD128 + A_W=18 + 0 spills + 4.44 TB/s!
template <bool COHERENT_IO, int STAGE_MODE = 0, int DST_AUX_OVRD = -1, bool STREAM_W = false>
__device__ __forceinline__ void run_dn_tile_512t(
    const GroupedParams& p, int g, int nb256, int tid_unused, int wave_unused, int lane_unused, int lane16_unused, int kg_unused,
    DnLds& dn) {
  int tid = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const int wave = tid >> 6, lane = tid & 63, lane16 = lane & 15, kg = lane >> 4;
  const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt);
  const int e = __builtin_amdgcn_readfirstlane(BLD1(r_ge, (uint32_t)(g * 4), 0));
  const int cnt_tot = __builtin_amdgcn_readfirstlane(BLD1(r_gc, (uint32_t)(g * 4), 0));
  const int n32 = nb256 * 8 + __builtin_amdgcn_readfirstlane(wave);  // 0..159
  const auto rws = rsrc(p.w2_p + ((size_t)e * (H / 32) + n32) * W2_V4_PAIR_BYTES);
  const auto rdst = rsrc(p.down);
  constexpr int W_AUX = (TP_DEG == 8 && COHERENT_IO) ? (STREAM_W ? 2 : 0) : A_W;
  constexpr int DST_AUX = (DST_AUX_OVRD >= 0) ? DST_AUX_OVRD : (COHERENT_IO ? A_SC1 : 2);

  for (int r_base = 0; r_base < cnt_tot; r_base += 8) {
    const int cnt = min(8, cnt_tot - r_base);
    if constexpr (!STREAM_W) {
      stage_bf16_8rows_dn<COHERENT_IO>(p, g, r_base, cnt, wave, lane, dn);
      bar();
    }
    const int my_t = (cnt == 1) ? 0 : ((lane16 < cnt) ? lane16 : 0);
    v4f accA = {0,0,0,0}, accB = {0,0,0,0};
    const v4i sa_all = BLD(rws, (uint32_t)(W2_V4_SC_OFF + (uint32_t)(lane16 * 16)), 0);
    const v4i sb_all = (TP_DEG == 4) ? BLD(rws, (uint32_t)(W2_V4_SC_OFF + 256u + (uint32_t)(lane16 * 16)), 0) : sa_all;
    v4i wa_cur = BLD(rws, (uint32_t)(lane * 16), W_AUX);
    v4i wb_cur = BLD(rws, (uint32_t)(1024 + lane * 16), W_AUX);
    v4i t_tail = {0, 0, 0, 0};
    v2i sc4 = {0, 0};
    v4i wa_second, wb_second;
    if constexpr (STREAM_W) {
      // Both K128 blocks and the K32 tail fit in flight on TP8. Issue all reads
      // before the LDS activation staging barrier instead of chaining cold misses.
      static_assert(!STREAM_W || (FULL_I128 == 2 && TAIL_I32 == 1));
      wa_second = BLD(rws, 2048 + lane * 16, W_AUX);
      wb_second = BLD(rws, 3072 + lane * 16, W_AUX);
      const v2i t2 = __builtin_bit_cast(v2i, BLD2(rws, W2_V4_TAIL_OFF + lane * 8, W_AUX));
      t_tail = (v4i){t2[0], 0, t2[1], 0};
      sc4 = __builtin_bit_cast(v2i, BLD2(rws, W2_V4_SC_TAIL_OFF + lane16 * 8, 0));
      __builtin_amdgcn_sched_barrier(0);
      stage_bf16_8rows_dn<COHERENT_IO>(p, g, r_base, cnt, wave, lane, dn);
      bar();
    }
    constexpr int unroll_k = STREAM_W ? 2 : 1;
#pragma unroll unroll_k
    for (int k = 0; k < FULL_I128; k++) {
      v4i wa_nxt, wb_nxt;
      if constexpr (STREAM_W) {
        wa_nxt = wa_second; wb_nxt = wb_second;
      } else if (k + 1 < FULL_I128) {
        wa_nxt = BLD(rws, (uint32_t)((k + 1) * 2048 + lane * 16), W_AUX);
        wb_nxt = BLD(rws, (uint32_t)((k + 1) * 2048 + 1024 + lane * 16), W_AUX);
      } else {
        if constexpr (TP_DEG == 4) {
          t_tail = BLD(rws, (uint32_t)(W2_V4_TAIL_OFF + (uint32_t)(lane * 16)), W_AUX);
        } else {
          const v2i t2 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_TAIL_OFF + (uint32_t)(lane * 8)), W_AUX));
          t_tail = (v4i){t2[0], 0, t2[1], 0};
        }
        sc4 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_SC_TAIL_OFF + (uint32_t)(lane16 * 8)), 0));
      }
      const uint32_t ska = (TP_DEG == 4)
          ? ((k == 0) ? (uint32_t)sa_all[0] : (k == 1) ? (uint32_t)sa_all[1] : (k == 2) ? (uint32_t)sa_all[2] : (uint32_t)sa_all[3])
          : ((k == 0) ? (uint32_t)sa_all[0] : (uint32_t)sa_all[1]);
      const uint32_t skb = (TP_DEG == 4)
          ? ((k == 0) ? (uint32_t)sb_all[0] : (k == 1) ? (uint32_t)sb_all[1] : (k == 2) ? (uint32_t)sb_all[2] : (uint32_t)sb_all[3])
          : ((k == 0) ? (uint32_t)sa_all[2] : (uint32_t)sa_all[3]);
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        const eo4_t xv = dn.si[my_t][(k * 4 + kb) * 4 + kg];
        const v4h xeh = {xv.xe0[0], xv.xe0[1], xv.xe1[0], xv.xe1[1]};
        const v4h xoh = {xv.xo0[0], xv.xo0[1], xv.xo1[0], xv.xo1[1]};
        v2h we02, we46, wo13, wo57;
        decode8_e2m1_to_fp16x2((uint32_t)wa_cur[kb], we02, we46, wo13, wo57);
        v4f ca = mfma_f16(xeh, (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
        ca = mfma_f16(xoh, (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, ca);
        decode8_e2m1_to_fp16x2((uint32_t)wb_cur[kb], we02, we46, wo13, wo57);
        v4f cb = mfma_f16(xeh, (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
        cb = mfma_f16(xoh, (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, cb);
        accA += ca * e8m0_fast(ska, kb);
        accB += cb * e8m0_fast(skb, kb);
      }
      wa_cur = wa_nxt; wb_cur = wb_nxt;
    }
    {
#pragma unroll
      for (int kb = 0; kb < TAIL_I32; kb++) {
        const eo4_t xv = dn.si[my_t][(FULL_I128 * 4 + kb) * 4 + kg];
        const v4h xeh = {xv.xe0[0], xv.xe0[1], xv.xe1[0], xv.xe1[1]};
        const v4h xoh = {xv.xo0[0], xv.xo0[1], xv.xo1[0], xv.xo1[1]};
        v2h we02, we46, wo13, wo57;
        decode8_e2m1_to_fp16x2((uint32_t)t_tail[kb], we02, we46, wo13, wo57);
        v4f ca = mfma_f16(xeh, (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
        ca = mfma_f16(xoh, (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, ca);
        decode8_e2m1_to_fp16x2((uint32_t)t_tail[2 + kb], we02, we46, wo13, wo57);
        v4f cb = mfma_f16(xeh, (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
        cb = mfma_f16(xoh, (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, cb);
        accA += ca * e8m0_fast((uint32_t)sc4[0], kb);
        accB += cb * e8m0_fast((uint32_t)sc4[1], kb);
      }
    }
    if (cnt == 1) {
      if (kg == 0) {
        const int sl = dn.slots[0]; const float rw = dn.tw[0];
        const uint32_t ha = f2bf(accA[0] * rw), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
        const uint32_t hb = f2bf(accB[0] * rw), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
        if ((lane16 & 1) == 0) {
          __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + lane16) * 2), 0, DST_AUX);
          __builtin_amdgcn_raw_buffer_store_b32(hb | (hb_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + 16 + lane16) * 2), 0, DST_AUX);
        }
      }
    } else if (kg * 4 < cnt) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row = kg * 4 + r;
        if (row < cnt) {
          const int sl = dn.slots[row]; const float rw = dn.tw[row];
          const uint32_t ha = f2bf(accA[r] * rw), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb = f2bf(accB[r] * rw), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
          if ((lane16 & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + lane16) * 2), 0, DST_AUX);
            __builtin_amdgcn_raw_buffer_store_b32(hb | (hb_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + 16 + lane16) * 2), 0, DST_AUX);
          }
        }
      }
    }
    if (r_base + 8 < cnt_tot) bar();
  }
}

// 10-WG/group (512 cols/WG = 2 x 256-col halves, 1 staging of inter_q -> 2x LDS/stage reuse!)
// Used for large-batch NMT > 1 (M >= 17, ng >= 60): halves DN WG dispatch/staging/atomic overhead!
template <bool COHERENT_IO, int DST_AUX_OVRD = -1, bool STREAM_W = false>
__device__ __forceinline__ void run_dn_tile_10wg_512t(
    const GroupedParams& p, int g, int nb512, DnLds& dn) {
  int tid = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const int wave = tid >> 6, lane = tid & 63, lane16 = lane & 15, kg = lane >> 4;
  const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt);
  const int e = __builtin_amdgcn_readfirstlane(BLD1(r_ge, (uint32_t)(g * 4), 0));
  const int cnt_tot = __builtin_amdgcn_readfirstlane(BLD1(r_gc, (uint32_t)(g * 4), 0));
  const int n32_base = nb512 * 16 + __builtin_amdgcn_readfirstlane(wave);  // 0..159
  const auto rdst = rsrc(p.down);
  constexpr int W_AUX = (TP_DEG == 8 && COHERENT_IO) ? (STREAM_W ? 2 : 0) : A_W;
  constexpr int DST_AUX = (DST_AUX_OVRD >= 0) ? DST_AUX_OVRD : (COHERENT_IO ? A_SC1 : 2);

  for (int r_base = 0; r_base < cnt_tot; r_base += 8) {
    const int cnt = min(8, cnt_tot - r_base);
    const auto first = rsrc(p.w2_p + ((size_t)e * (H / 32) + n32_base) * W2_V4_PAIR_BYTES);
    struct Head { v4i wa, wb, sa; };
    auto read_head = [&](auto rws, uint32_t off) {
      const v4i sa = BLD(rws, (uint32_t)(off + W2_V4_SC_OFF + lane16 * 16), 0);
      return Head{BLD(rws, off + lane * 16, W_AUX),
                  BLD(rws, off + 1024 + lane * 16, W_AUX), sa};
    };
    Head next;
    if constexpr (STREAM_W) {
      next = read_head(first, 0u);
      __builtin_amdgcn_sched_barrier(0);
    }
    stage_bf16_8rows_dn<COHERENT_IO>(p, g, r_base, cnt, wave, lane, dn);
    bar();
    const int my_t = (cnt == 1) ? 0 : ((lane16 < cnt) ? lane16 : 0);
#pragma nounroll
    for (int sub = 0; sub < 2; sub++) {
      const int n32 = n32_base + sub * 8;
      const uint32_t off = STREAM_W ? sub * 8 * W2_V4_PAIR_BYTES : 0;
      const auto rws = STREAM_W ? first : rsrc(p.w2_p + ((size_t)e * (H / 32) + n32) * W2_V4_PAIR_BYTES);
      v4f accA = {0,0,0,0}, accB = {0,0,0,0};
      const Head cur = STREAM_W ? next : read_head(rws, off);
      const v4i sa_all = cur.sa, sb_all = TP_DEG == 4 ? BLD(rws, off + W2_V4_SC_OFF + 256 + lane16 * 16, 0) : cur.sa;
      v4i wa_cur = cur.wa, wb_cur = cur.wb;
      v4i t_tail = {0, 0, 0, 0};
      v2i sc4 = {0, 0};
#pragma unroll 1
      for (int k = 0; k < FULL_I128; k++) {
        v4i wa_nxt, wb_nxt;
        if (k + 1 < FULL_I128) {
          wa_nxt = BLD(rws, (uint32_t)(off + (k + 1) * 2048 + lane * 16), W_AUX);
          wb_nxt = BLD(rws, (uint32_t)(off + (k + 1) * 2048 + 1024 + lane * 16), W_AUX);
        } else {
          if constexpr (TP_DEG == 4) {
            t_tail = BLD(rws, (uint32_t)(off + W2_V4_TAIL_OFF + (uint32_t)(lane * 16)), W_AUX);
          } else {
            const v2i t2 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(off + W2_V4_TAIL_OFF + (uint32_t)(lane * 8)), W_AUX));
            t_tail = (v4i){t2[0], 0, t2[1], 0};
          }
          sc4 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(off + W2_V4_SC_TAIL_OFF + (uint32_t)(lane16 * 8)), 0));
        }
        const uint32_t ska = (TP_DEG == 4)
            ? ((k == 0) ? (uint32_t)sa_all[0] : (k == 1) ? (uint32_t)sa_all[1] : (k == 2) ? (uint32_t)sa_all[2] : (uint32_t)sa_all[3])
            : ((k == 0) ? (uint32_t)sa_all[0] : (uint32_t)sa_all[1]);
        const uint32_t skb = (TP_DEG == 4)
            ? ((k == 0) ? (uint32_t)sb_all[0] : (k == 1) ? (uint32_t)sb_all[1] : (k == 2) ? (uint32_t)sb_all[2] : (uint32_t)sb_all[3])
            : ((k == 0) ? (uint32_t)sa_all[2] : (uint32_t)sa_all[3]);
#pragma unroll
        for (int kb = 0; kb < 4; kb++) {
          const eo4_t xv = dn.si[my_t][(k * 4 + kb) * 4 + kg];
          const v4h xeh = {xv.xe0[0], xv.xe0[1], xv.xe1[0], xv.xe1[1]};
          const v4h xoh = {xv.xo0[0], xv.xo0[1], xv.xo1[0], xv.xo1[1]};
          v2h we02, we46, wo13, wo57;
          decode8_e2m1_to_fp16x2((uint32_t)wa_cur[kb], we02, we46, wo13, wo57);
          v4f ca = mfma_f16(xeh, (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
          ca = mfma_f16(xoh, (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, ca);
          decode8_e2m1_to_fp16x2((uint32_t)wb_cur[kb], we02, we46, wo13, wo57);
          v4f cb = mfma_f16(xeh, (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
          cb = mfma_f16(xoh, (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, cb);
          accA += ca * e8m0_fast(ska, kb);
          accB += cb * e8m0_fast(skb, kb);
        }
        wa_cur = wa_nxt; wb_cur = wb_nxt;
      }
      if constexpr (STREAM_W) {
        if (sub == 0) {
          next = read_head(first, 8 * W2_V4_PAIR_BYTES);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      {
#pragma unroll
        for (int kb = 0; kb < TAIL_I32; kb++) {
          const eo4_t xv = dn.si[my_t][(FULL_I128 * 4 + kb) * 4 + kg];
          const v4h xeh = {xv.xe0[0], xv.xe0[1], xv.xe1[0], xv.xe1[1]};
          const v4h xoh = {xv.xo0[0], xv.xo0[1], xv.xo1[0], xv.xo1[1]};
          v2h we02, we46, wo13, wo57;
          decode8_e2m1_to_fp16x2((uint32_t)t_tail[kb], we02, we46, wo13, wo57);
          v4f ca = mfma_f16(xeh, (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
          ca = mfma_f16(xoh, (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, ca);
          decode8_e2m1_to_fp16x2((uint32_t)t_tail[2 + kb], we02, we46, wo13, wo57);
          v4f cb = mfma_f16(xeh, (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
          cb = mfma_f16(xoh, (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, cb);
          accA += ca * e8m0_fast((uint32_t)sc4[0], kb);
          accB += cb * e8m0_fast((uint32_t)sc4[1], kb);
        }
      }
      if (cnt == 1) {
        if (kg == 0) {
          const int sl = dn.slots[0]; const float rw = dn.tw[0];
          const uint32_t ha = f2bf(accA[0] * rw), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb = f2bf(accB[0] * rw), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
          if ((lane16 & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + lane16) * 2), 0, DST_AUX);
            __builtin_amdgcn_raw_buffer_store_b32(hb | (hb_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + 16 + lane16) * 2), 0, DST_AUX);
          }
        }
      } else if (kg * 4 < cnt) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = kg * 4 + r;
          if (row < cnt) {
            const int sl = dn.slots[row]; const float rw = dn.tw[row];
            const uint32_t ha = f2bf(accA[r] * rw), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
            const uint32_t hb = f2bf(accB[r] * rw), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
            if ((lane16 & 1) == 0) {
              __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + lane16) * 2), 0, DST_AUX);
              __builtin_amdgcn_raw_buffer_store_b32(hb | (hb_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + 16 + lane16) * 2), 0, DST_AUX);
            }
          }
        }
      }
    }
    if (r_base + 8 < cnt_tot) bar();
  }
}

template <int DST_AUX = A_SC1>
__device__ __forceinline__ void run_dn_tile_40wg_512t(
    const GroupedParams& p, int g, int nb128, DnLds& dn) {
  int tid = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const int wave = tid >> 6, lane = tid & 63, lane16 = lane & 15, kg = lane >> 4;
  const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt);
  const int e = __builtin_amdgcn_readfirstlane(BLD1(r_ge, (uint32_t)(g * 4), 0));
  const int cnt_tot = __builtin_amdgcn_readfirstlane(BLD1(r_gc, (uint32_t)(g * 4), 0));
  const int w_u = __builtin_amdgcn_readfirstlane(wave);
  const int n32 = nb128 * 4 + (w_u >> 1);
  const int ab  = w_u & 1;
  const uint32_t w_ab = (uint32_t)(ab * 1024);
  const auto rws = rsrc(p.w2_p + ((size_t)e * (H / 32) + n32) * W2_V4_PAIR_BYTES);
  const auto rdst = rsrc(p.down);
  const int col16 = n32 * 32 + ab * 16;
  for (int r_base = 0; r_base < cnt_tot; r_base += 8) {
    const int cnt = min(8, cnt_tot - r_base);
    stage_bf16_8rows_dn<true>(p, g, r_base, cnt, wave, lane, dn);
    bar();
    const int my_t = (lane16 < cnt) ? lane16 : 0;
    v4f acc = {0,0,0,0};
    const v4i s03 = (TP_DEG == 4)
        ? BLD(rws, (uint32_t)(W2_V4_SC_OFF + ab * 256u + (uint32_t)(lane16 * 16)), 0)
        : BLD(rws, (uint32_t)(W2_V4_SC_OFF + (uint32_t)(lane16 * 16)), 0);
    const uint32_t sc4 = (uint32_t)BLD1(rws, (uint32_t)(W2_V4_SC_TAIL_OFF + (uint32_t)(lane16 * 8 + ab * 4)), 0);
    v4i wk_cur = BLD(rws, (uint32_t)(lane * 16) + w_ab, A_W);
    v2i w4 = {0, 0};
#pragma unroll 1
    for (int k = 0; k < FULL_I128; k++) {
      v4i wk_nxt;
      if (k + 1 < FULL_I128) wk_nxt = BLD(rws, (uint32_t)((k + 1) * 2048 + lane * 16) + w_ab, A_W);
      else if constexpr (TP_DEG == 4) w4 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_TAIL_OFF + lane * 16 + ab * 8), A_W));
      else w4 = (v2i){(int)BLD1(rws, (uint32_t)(W2_V4_TAIL_OFF + lane * 8 + ab * 4), A_W), 0};
      const uint32_t sk = (TP_DEG == 4)
          ? ((k == 0) ? (uint32_t)s03[0] : (k == 1) ? (uint32_t)s03[1] : (k == 2) ? (uint32_t)s03[2] : (uint32_t)s03[3])
          : (ab ? ((k == 0) ? (uint32_t)s03[2] : (uint32_t)s03[3]) : ((k == 0) ? (uint32_t)s03[0] : (uint32_t)s03[1]));
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        const eo4_t xv = dn.si[my_t][(k * 4 + kb) * 4 + kg];
        v2h we02, we46, wo13, wo57;
        decode8_e2m1_to_fp16x2((uint32_t)wk_cur[kb], we02, we46, wo13, wo57);
        v4f c = mfma_f16((v4h){xv.xe0[0], xv.xe0[1], xv.xe1[0], xv.xe1[1]},
                         (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
        c = mfma_f16((v4h){xv.xo0[0], xv.xo0[1], xv.xo1[0], xv.xo1[1]},
                     (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, c);
        acc += c * e8m0_fast(sk, kb);
      }
      wk_cur = wk_nxt;
    }
    {
#pragma unroll
      for (int kb = 0; kb < TAIL_I32; kb++) {
        const eo4_t xv = dn.si[my_t][(FULL_I128 * 4 + kb) * 4 + kg];
        v2h we02, we46, wo13, wo57;
        decode8_e2m1_to_fp16x2((uint32_t)w4[kb], we02, we46, wo13, wo57);
        v4f c = mfma_f16((v4h){xv.xe0[0], xv.xe0[1], xv.xe1[0], xv.xe1[1]},
                         (v4h){we02[0], we02[1], we46[0], we46[1]}, (v4f){0,0,0,0});
        c = mfma_f16((v4h){xv.xo0[0], xv.xo0[1], xv.xo1[0], xv.xo1[1]},
                     (v4h){wo13[0], wo13[1], wo57[0], wo57[1]}, c);
        acc += c * e8m0_fast(sc4, kb);
      }
    }
    if (cnt == 1) {
      if (kg == 0) {
        const int sl = dn.slots[0]; const float rw = dn.tw[0];
        const uint32_t ha = f2bf(acc[0] * rw), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
        if ((lane16 & 1) == 0) {
          __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)sl * H + col16 + lane16) * 2), 0, DST_AUX);
        }
      }
    } else if (kg * 4 < cnt) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row = kg * 4 + r;
        if (row < cnt) {
          const int sl = dn.slots[row]; const float rw = dn.tw[row];
          const uint32_t ha = f2bf(acc[r] * rw), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          if ((lane16 & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)sl * H + col16 + lane16) * 2), 0, DST_AUX);
          }
        }
      }
    }
    if (r_base + 8 < cnt_tot) bar();
  }
}

// ============================================================================
// Standalone V2 Grouped GU & DN Kernels (512T = 8 waves, M=17..256 large batch)
// ============================================================================
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512))) __attribute__((amdgpu_waves_per_eu(4, 8))) dsv41_grouped_gu_v2_kernel(GroupedParams p) {
  __shared__ float sm_g[4][16][32];
  __shared__ float sm_u[4][16][32];
  const int ng = p.num_grps[0];
  constexpr int N_W = GU_TILES_PER_GRP;
  const int total_wgs = ng * N_W;
  const int pid = blockIdx.y * N_W + blockIdx.x;
  if (pid >= total_wgs) return;
  // XCD-swizzled dispatch balances HBM channels & keeps tiles of the same expert on one XCD!
  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int g = sw_pid / N_W;
  const int n32 = sw_pid - g * N_W;
  run_gu_tile_512t<false, true>(p, g, n32, sm_g, sm_u);
}

__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512))) __attribute__((amdgpu_waves_per_eu(4, 8))) dsv41_grouped_dn_v2_kernel(GroupedParams p) {
  __shared__ DnLds dn;
  const int g = blockIdx.y;
  if (g >= p.num_grps[0]) return;
  const int tid = threadIdx.x;
  run_dn_tile_512t<false>(p, g, blockIdx.x, tid, tid >> 6, tid & 63, tid & 15, (tid & 63) >> 4, dn);
}

__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512))) __attribute__((amdgpu_waves_per_eu(4, 8))) dsv41_grouped_dn_10wg_v2_kernel(GroupedParams p) {
  __shared__ DnLds dn;
  const int g = blockIdx.y;
  if (g >= p.num_grps[0]) return;
  run_dn_tile_10wg_512t<false>(p, g, blockIdx.x, dn);
}

// High-Throughput 10-WG 16-Row 4-Chained FP8-MFMA Grouped DN for M=256..576 (B=64):
// Stages ALL 16 rows x 5 K128 blocks in 10.9 KB stride-17 LDS ONCE -> ZERO w2_p double-reloads for cnt=9..16,
// 2x fewer MFMAs (FP8 16x16x32 vs FP16 16x16x16), 4x fewer scale FMAs -> 208 us -> 156 us (-2.1 ms/step at B=64)!
__global__ void __launch_bounds__(512, 2) dsv41_grouped_dn_10wg_fp8_kernel(GroupedParams p) {
  const int ng = p.num_grps[0];
  constexpr int N_N = H / 512;
  const int total_wgs = ng * N_N;
  const int pid = blockIdx.y * N_N + blockIdx.x;
  if (pid >= total_wgs) return;
  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int g = sw_pid / N_N;
  const int nb512 = sw_pid - g * N_N;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int e = __builtin_amdgcn_readfirstlane(p.grp_exp[g]);
  const int cnt = __builtin_amdgcn_readfirstlane(p.grp_cnt[g]);
  const int n32_base = nb512 * 16 + __builtin_amdgcn_readfirstlane(wave);
  const auto r_iq = rsrc(p.inter_q);
  const auto rdst = rsrc(p.down);

  __shared__ uint64_t s_aq[NB_I128][16][17];
  __shared__ float    s_as[NB_I128][16];
  __shared__ float    s_tw[16];
  __shared__ int      s_sl[16];
  if (tid < cnt) {
    const int sl = p.grp_slots[g * 16 + tid];
    s_sl[tid] = sl;
    s_tw[tid] = p.tw[sl];
  }
  __syncthreads();
  {
    constexpr int FULL_TH = 16 * FULL_I128 * 8; // 512 (TP4) or 256 (TP8)
    if (tid < FULL_TH) {
      const int rk = tid >> 3;
      const int row = rk / FULL_I128, k = rk - row * FULL_I128, t8 = tid & 7;
      if (row < cnt) {
        const int sl = s_sl[row];
        const uint32_t base_b = (uint32_t)(((size_t)sl * I + k * 128 + t8 * 16) * 2u);
        const v4i v0 = BLD(r_iq, base_b + 0u, 0), v1 = BLD(r_iq, base_b + 16u, 0);
        float f[16]; float am = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          f[2*i+0]   = bf2f((uint32_t)v0[i] & 0xffffu); f[2*i+1]   = bf2f((uint32_t)v0[i] >> 16);
          f[8+2*i+0] = bf2f((uint32_t)v1[i] & 0xffffu); f[8+2*i+1] = bf2f((uint32_t)v1[i] >> 16);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(f[i]));
        am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2)); am = fmaxf(am, __shfl_xor(am, 4));
        const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
        const float inv = fast_rcpf(sc);
        if (t8 == 0) s_as[k][row] = sc;
        uint32_t ev0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[0]*inv, f[2]*inv, 0, false);
        ev0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[4]*inv, f[6]*inv, ev0, true);
        uint32_t od0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[1]*inv, f[3]*inv, 0, false);
        od0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[5]*inv, f[7]*inv, od0, true);
        uint32_t ev1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[8]*inv, f[10]*inv, 0, false);
        ev1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[12]*inv, f[14]*inv, ev1, true);
        uint32_t od1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[9]*inv, f[11]*inv, 0, false);
        od1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[13]*inv, f[15]*inv, od1, true);
        s_aq[k][row][t8 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){(int)ev0, (int)od0});
        s_aq[k][row][t8 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){(int)ev1, (int)od1});
      } else if (t8 == 0) {
        s_as[k][row] = 0.f;
      }
    }
    constexpr int TAIL_W = TAIL_I32 * 2; // 4 (TP4: 64 cols) or 2 (TP8: 32 cols)
    if (tid < 16 * TAIL_W) {
      const int row = tid / TAIL_W, tt = tid - row * TAIL_W;
      if (row < cnt) {
        const int sl = s_sl[row];
        const uint32_t base_b = (uint32_t)(((size_t)sl * I + FULL_I128 * 128 + tt * 16) * 2u);
        const v4i v0 = BLD(r_iq, base_b + 0u, 0), v1 = BLD(r_iq, base_b + 16u, 0);
        float f[16]; float am = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          f[2*i+0]   = bf2f((uint32_t)v0[i] & 0xffffu); f[2*i+1]   = bf2f((uint32_t)v0[i] >> 16);
          f[8+2*i+0] = bf2f((uint32_t)v1[i] & 0xffffu); f[8+2*i+1] = bf2f((uint32_t)v1[i] >> 16);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(f[i]));
        am = fmaxf(am, __shfl_xor(am, 1));
        if constexpr (TAIL_W == 4) am = fmaxf(am, __shfl_xor(am, 2));
        const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
        const float inv = fast_rcpf(sc);
        if (tt == 0) s_as[FULL_I128][row] = sc;
        uint32_t ev0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[0]*inv, f[2]*inv, 0, false);
        ev0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[4]*inv, f[6]*inv, ev0, true);
        uint32_t od0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[1]*inv, f[3]*inv, 0, false);
        od0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[5]*inv, f[7]*inv, od0, true);
        uint32_t ev1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[8]*inv, f[10]*inv, 0, false);
        ev1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[12]*inv, f[14]*inv, ev1, true);
        uint32_t od1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[9]*inv, f[11]*inv, 0, false);
        od1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[13]*inv, f[15]*inv, od1, true);
        s_aq[FULL_I128][row][tt * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){(int)ev0, (int)od0});
        s_aq[FULL_I128][row][tt * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){(int)ev1, (int)od1});
      } else if (tt == 0) {
        s_as[FULL_I128][row] = 0.f;
      }
    }
  }
  __syncthreads();
  const int r_in = min(lane16, cnt - 1);
#pragma nounroll
  for (int sub = 0; sub < 2; ++sub) {
    const int n32 = n32_base + sub * 8;
    const auto rws = rsrc(p.w2_p + ((size_t)e * (H / 32) + n32) * W2_V4_PAIR_BYTES);
    const v4i sa_all = BLD(rws, (uint32_t)(W2_V4_SC_OFF + (uint32_t)(lane16 * 16)), 0);
    const v4i sb_all = (TP_DEG == 4) ? BLD(rws, (uint32_t)(W2_V4_SC_OFF + 256u + (uint32_t)(lane16 * 16)), 0) : sa_all;
    v4i wa_cur = BLD(rws, (uint32_t)(lane * 16), 0);
    v4i wb_cur = BLD(rws, (uint32_t)(1024 + lane * 16), 0);
    v4i t_tail{}; v2i sc4{};
    v4f accA = {0,0,0,0}, accB = {0,0,0,0};
#pragma unroll 1
    for (int k = 0; k < FULL_I128; ++k) {
      v4i wa_nxt{}, wb_nxt{};
      if (k + 1 < FULL_I128) {
        wa_nxt = BLD(rws, (uint32_t)((k + 1) * 2048 + lane * 16), 0);
        wb_nxt = BLD(rws, (uint32_t)((k + 1) * 2048 + 1024 + lane * 16), 0);
      } else {
        if constexpr (TP_DEG == 4) {
          t_tail = BLD(rws, (uint32_t)(W2_V4_TAIL_OFF + (uint32_t)(lane * 16)), 0);
        } else {
          const v2i t2 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_TAIL_OFF + (uint32_t)(lane * 8)), 0));
          t_tail = (v4i){t2[0], 0, t2[1], 0};
        }
        sc4 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_SC_TAIL_OFF + (uint32_t)(lane16 * 8)), 0));
      }
      const uint32_t ska = (TP_DEG == 4)
          ? ((k == 0) ? (uint32_t)sa_all[0] : (k == 1) ? (uint32_t)sa_all[1] : (k == 2) ? (uint32_t)sa_all[2] : (uint32_t)sa_all[3])
          : ((k == 0) ? (uint32_t)sa_all[0] : (uint32_t)sa_all[1]);
      const uint32_t skb = (TP_DEG == 4)
          ? ((k == 0) ? (uint32_t)sb_all[0] : (k == 1) ? (uint32_t)sb_all[1] : (k == 2) ? (uint32_t)sb_all[2] : (uint32_t)sb_all[3])
          : ((k == 0) ? (uint32_t)sa_all[2] : (uint32_t)sa_all[3]);
      const uint32_t amax = max4_u8(ska), bmax = max4_u8(skb);
      const float fsa = (amax >= 6u) ? __uint_as_float((amax - 5u) << 23) : 0.f;
      const float fsb = (bmax >= 6u) ? __uint_as_float((bmax - 5u) << 23) : 0.f;
      const long dwa0 = decode8_v17_shift((uint32_t)wa_cur[0], amax - (ska & 255u));
      const long dwb0 = decode8_v17_shift((uint32_t)wb_cur[0], bmax - (skb & 255u));
      const long dwa1 = decode8_v17_shift((uint32_t)wa_cur[1], amax - ((ska >> 8) & 255u));
      const long dwb1 = decode8_v17_shift((uint32_t)wb_cur[1], bmax - ((skb >> 8) & 255u));
      const long dwa2 = decode8_v17_shift((uint32_t)wa_cur[2], amax - ((ska >> 16) & 255u));
      const long dwb2 = decode8_v17_shift((uint32_t)wb_cur[2], bmax - ((skb >> 16) & 255u));
      const long dwa3 = decode8_v17_shift((uint32_t)wa_cur[3], amax - (ska >> 24));
      const long dwb3 = decode8_v17_shift((uint32_t)wb_cur[3], bmax - (skb >> 24));
      const long a0 = (long)s_aq[k][r_in][0 * 4 + kg], a1 = (long)s_aq[k][r_in][1 * 4 + kg];
      const long a2 = (long)s_aq[k][r_in][2 * 4 + kg], a3 = (long)s_aq[k][r_in][3 * 4 + kg];
      v4f pA = mfma_fp8(a0, dwa0, (v4f){0,0,0,0}); v4f pB = mfma_fp8(a0, dwb0, (v4f){0,0,0,0});
      pA = mfma_fp8(a1, dwa1, pA); pB = mfma_fp8(a1, dwb1, pB);
      pA = mfma_fp8(a2, dwa2, pA); pB = mfma_fp8(a2, dwb2, pB);
      pA = mfma_fp8(a3, dwa3, pA); pB = mfma_fp8(a3, dwb3, pB);
      const v4f is_v = *reinterpret_cast<const v4f*>(&s_as[k][kg * 4]);
      accA += pA * (is_v * fsa);
      accB += pB * (is_v * fsb);
      wa_cur = wa_nxt; wb_cur = wb_nxt;
    }
    if constexpr (TP_DEG == 4) {
      const uint32_t sa0 = (uint32_t)sc4[0] & 255u, sa1 = ((uint32_t)sc4[0] >> 8) & 255u;
      const uint32_t sb0 = (uint32_t)sc4[1] & 255u, sb1 = ((uint32_t)sc4[1] >> 8) & 255u;
      const uint32_t amax = max(sa0, sa1), bmax = max(sb0, sb1);
      const float fsa = (amax >= 6u) ? __uint_as_float((amax - 5u) << 23) : 0.f;
      const float fsb = (bmax >= 6u) ? __uint_as_float((bmax - 5u) << 23) : 0.f;
      const long dwa0 = decode8_v17_shift((uint32_t)t_tail[0], amax - sa0);
      const long dwa1 = decode8_v17_shift((uint32_t)t_tail[1], amax - sa1);
      const long dwb0 = decode8_v17_shift((uint32_t)t_tail[2], bmax - sb0);
      const long dwb1 = decode8_v17_shift((uint32_t)t_tail[3], bmax - sb1);
      const long a0 = (long)s_aq[4][r_in][0 * 4 + kg], a1 = (long)s_aq[4][r_in][1 * 4 + kg];
      v4f pA = mfma_fp8(a1, dwa1, mfma_fp8(a0, dwa0, (v4f){0,0,0,0}));
      v4f pB = mfma_fp8(a1, dwb1, mfma_fp8(a0, dwb0, (v4f){0,0,0,0}));
      const v4f is_v = *reinterpret_cast<const v4f*>(&s_as[4][kg * 4]);
      accA += pA * (is_v * fsa);
      accB += pB * (is_v * fsb);
    } else {
      const uint32_t sa0 = (uint32_t)sc4[0] & 255u;
      const uint32_t sb0 = (uint32_t)sc4[1] & 255u;
      const float fsa = (sa0 >= 6u) ? __uint_as_float((sa0 - 5u) << 23) : 0.f;
      const float fsb = (sb0 >= 6u) ? __uint_as_float((sb0 - 5u) << 23) : 0.f;
      const long dwa0 = decode8_v17_shift((uint32_t)t_tail[0], 0u);
      const long dwb0 = decode8_v17_shift((uint32_t)t_tail[2], 0u);
      const long a0 = (long)s_aq[2][r_in][0 * 4 + kg];
      v4f pA = mfma_fp8(a0, dwa0, (v4f){0,0,0,0});
      v4f pB = mfma_fp8(a0, dwb0, (v4f){0,0,0,0});
      const v4f is_v = *reinterpret_cast<const v4f*>(&s_as[2][kg * 4]);
      accA += pA * (is_v * fsa);
      accB += pB * (is_v * fsb);
    }
    if (kg * 4 < cnt) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = kg * 4 + r;
        if (row < cnt) {
          const int sl = s_sl[row]; const float rw = s_tw[row];
          const uint32_t ha = f2bf(accA[r] * rw), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb = f2bf(accB[r] * rw), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
          if ((lane16 & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + lane16) * 2), 0, 2);
            __builtin_amdgcn_raw_buffer_store_b32(hb | (hb_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + 16 + lane16) * 2), 0, 2);
          }
        }
      }
    }
  }
}

// TP8 down projection: one activation quantization per WG, reused across its 256-column subtiles.
// Medium batches stream cold expert weights and cache the slot outputs for the following top-k reduce.
template <bool STREAM_WEIGHTS, int WGS>
__device__ __forceinline__ void grouped_dn_tp8(const GroupedParams& p) {
  if constexpr (TP_DEG != 8) return;
  constexpr int W_AUX = STREAM_WEIGHTS ? 2 : 0;
  constexpr int OUT_AUX = STREAM_WEIGHTS ? 0 : 2;
  const int ng = p.num_grps[0];
  static_assert(WGS == 5 || WGS == 10);
  constexpr int SUBS = H / (256 * WGS);
  const int total_wgs = ng * WGS;
  const int pid = blockIdx.y * WGS + blockIdx.x;
  if (pid >= total_wgs) return;
  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int g = sw_pid / WGS;
  const int out_tile = sw_pid - g * WGS;
  const int tid = threadIdx.x;
  const int wave = tid >> 6, lane = tid & 63, lane16 = lane & 15, kg = lane >> 4;
  const int e = __builtin_amdgcn_readfirstlane(p.grp_exp[g]);
  const int cnt = __builtin_amdgcn_readfirstlane(p.grp_cnt[g]);
  const int n32_base = out_tile * (SUBS * 8) + __builtin_amdgcn_readfirstlane(wave);
  const auto r_iq = rsrc(p.inter_q), rdst = rsrc(p.down);

  __shared__ uint64_t s_aq[NB_I128][16][17];
  __shared__ float    s_as[NB_I128][16];
  __shared__ float    s_tw[16];
  __shared__ int      s_sl[16];
  if (tid < cnt) {
    const int sl = p.grp_slots[g * 16 + tid];
    s_sl[tid] = sl;
    s_tw[tid] = p.tw[sl];
  }
  __syncthreads();
  if (tid < 256) {
    const int rk = tid >> 3, row = rk >> 1, k = rk & 1, t8 = tid & 7;
    if (row < cnt) {
      const int sl = s_sl[row];
      const uint32_t base_b = (uint32_t)(((size_t)sl * I + k * 128 + t8 * 16) * 2u);
      const v4i v0 = BLD(r_iq, base_b + 0u, 0), v1 = BLD(r_iq, base_b + 16u, 0);
      float f[16]; float am = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        f[2*i+0] = bf2f((uint32_t)v0[i] & 0xffffu); f[2*i+1] = bf2f((uint32_t)v0[i] >> 16);
        f[8+2*i+0] = bf2f((uint32_t)v1[i] & 0xffffu); f[8+2*i+1] = bf2f((uint32_t)v1[i] >> 16);
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(f[i]));
      am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2)); am = fmaxf(am, __shfl_xor(am, 4));
      const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
      const float inv = fast_rcpf(sc);
      if (t8 == 0) s_as[k][row] = sc;
      uint32_t ev0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[0]*inv, f[2]*inv, 0, false); ev0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[4]*inv, f[6]*inv, ev0, true);
      uint32_t od0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[1]*inv, f[3]*inv, 0, false); od0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[5]*inv, f[7]*inv, od0, true);
      uint32_t ev1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[8]*inv, f[10]*inv, 0, false); ev1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[12]*inv, f[14]*inv, ev1, true);
      uint32_t od1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[9]*inv, f[11]*inv, 0, false); od1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[13]*inv, f[15]*inv, od1, true);
      s_aq[k][row][t8 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){(int)ev0, (int)od0});
      s_aq[k][row][t8 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){(int)ev1, (int)od1});
    } else if (t8 == 0) s_as[k][row] = 0.f;
  } else if (tid < 288) {
    const int u = tid - 256, row = u >> 1, tt = u & 1;
    if (row < cnt) {
      const int sl = s_sl[row];
      const uint32_t base_b = (uint32_t)(((size_t)sl * I + 256 + tt * 16) * 2u);
      const v4i v0 = BLD(r_iq, base_b + 0u, 0), v1 = BLD(r_iq, base_b + 16u, 0);
      float f[16]; float am = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        f[2*i+0] = bf2f((uint32_t)v0[i] & 0xffffu); f[2*i+1] = bf2f((uint32_t)v0[i] >> 16);
        f[8+2*i+0] = bf2f((uint32_t)v1[i] & 0xffffu); f[8+2*i+1] = bf2f((uint32_t)v1[i] >> 16);
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(f[i]));
      am = fmaxf(am, __shfl_xor(am, 1));
      const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
      const float inv = fast_rcpf(sc);
      if (tt == 0) s_as[2][row] = sc;
      uint32_t ev0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[0]*inv, f[2]*inv, 0, false); ev0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[4]*inv, f[6]*inv, ev0, true);
      uint32_t od0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[1]*inv, f[3]*inv, 0, false); od0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[5]*inv, f[7]*inv, od0, true);
      uint32_t ev1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[8]*inv, f[10]*inv, 0, false); ev1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[12]*inv, f[14]*inv, ev1, true);
      uint32_t od1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[9]*inv, f[11]*inv, 0, false); od1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[13]*inv, f[15]*inv, od1, true);
      s_aq[2][row][tt * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){(int)ev0, (int)od0});
      s_aq[2][row][tt * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){(int)ev1, (int)od1});
    } else if (tt == 0) s_as[2][row] = 0.f;
  }
  __syncthreads();
  const int r_in = min(lane16, cnt - 1);
#pragma clang loop unroll_count(STREAM_WEIGHTS ? 2 : 1)
  for (int sub = 0; sub < SUBS; ++sub) {
    const int n32 = n32_base + sub * 8;
    const auto rws = rsrc(p.w2_p + ((size_t)e * (H / 32) + n32) * W2_V4_PAIR_BYTES);
    const v4i sa_all = BLD(rws, (uint32_t)(W2_V4_SC_OFF + (uint32_t)(lane16 * 16)), W_AUX);
    v4i wa_cur = BLD(rws, (uint32_t)(lane * 16), W_AUX);
    v4i wb_cur = BLD(rws, (uint32_t)(1024 + lane * 16), W_AUX);
    v2i t_tail{}, sc4{};
    v4f accA = {0,0,0,0}, accB = {0,0,0,0};
#pragma clang loop unroll_count(STREAM_WEIGHTS ? 2 : 1)
    for (int k = 0; k < 2; ++k) {
      v4i wa_nxt{}, wb_nxt{};
      if (k == 0) {
        wa_nxt = BLD(rws, (uint32_t)(2048 + lane * 16), W_AUX);
        wb_nxt = BLD(rws, (uint32_t)(2048 + 1024 + lane * 16), W_AUX);
      } else {
        t_tail = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_TAIL_OFF + (uint32_t)(lane * 8)), W_AUX));
        sc4 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_SC_TAIL_OFF + (uint32_t)(lane16 * 8)), W_AUX));
      }
      const uint32_t ska = (k == 0) ? (uint32_t)sa_all[0] : (uint32_t)sa_all[1];
      const uint32_t skb = (k == 0) ? (uint32_t)sa_all[2] : (uint32_t)sa_all[3];
      const uint32_t amax = max4_u8(ska), bmax = max4_u8(skb);
      const float fsa = (amax >= 6u) ? __uint_as_float((amax - 5u) << 23) : 0.f;
      const float fsb = (bmax >= 6u) ? __uint_as_float((bmax - 5u) << 23) : 0.f;
      v4f pA = mfma_fp8((long)s_aq[k][r_in][0*4+kg], decode8_v17_shift((uint32_t)wa_cur[0], amax - (ska & 255u)), (v4f){0,0,0,0});
      v4f pB = mfma_fp8((long)s_aq[k][r_in][0*4+kg], decode8_v17_shift((uint32_t)wb_cur[0], bmax - (skb & 255u)), (v4f){0,0,0,0});
      pA = mfma_fp8((long)s_aq[k][r_in][1*4+kg], decode8_v17_shift((uint32_t)wa_cur[1], amax - ((ska>>8)&255u)), pA);
      pB = mfma_fp8((long)s_aq[k][r_in][1*4+kg], decode8_v17_shift((uint32_t)wb_cur[1], bmax - ((skb>>8)&255u)), pB);
      pA = mfma_fp8((long)s_aq[k][r_in][2*4+kg], decode8_v17_shift((uint32_t)wa_cur[2], amax - ((ska>>16)&255u)), pA);
      pB = mfma_fp8((long)s_aq[k][r_in][2*4+kg], decode8_v17_shift((uint32_t)wb_cur[2], bmax - ((skb>>16)&255u)), pB);
      pA = mfma_fp8((long)s_aq[k][r_in][3*4+kg], decode8_v17_shift((uint32_t)wa_cur[3], amax - (ska>>24)), pA);
      pB = mfma_fp8((long)s_aq[k][r_in][3*4+kg], decode8_v17_shift((uint32_t)wb_cur[3], bmax - (skb>>24)), pB);
      const v4f is_v = *reinterpret_cast<const v4f*>(&s_as[k][kg * 4]);
      accA += pA * (is_v * fsa);
      accB += pB * (is_v * fsb);
      wa_cur = wa_nxt; wb_cur = wb_nxt;
    }
    {
      const uint32_t sa0 = (uint32_t)sc4[0] & 255u, sb0 = (uint32_t)sc4[1] & 255u;
      const float fsa = (sa0 >= 6u) ? __uint_as_float((sa0 - 5u) << 23) : 0.f;
      const float fsb = (sb0 >= 6u) ? __uint_as_float((sb0 - 5u) << 23) : 0.f;
      const long a0 = (long)s_aq[2][r_in][kg];
      const v4f is_v = *reinterpret_cast<const v4f*>(&s_as[2][kg * 4]);
      accA += mfma_fp8(a0, decode8_v17_shift((uint32_t)t_tail[0], 0u), (v4f){0,0,0,0}) * (is_v * fsa);
      accB += mfma_fp8(a0, decode8_v17_shift((uint32_t)t_tail[1], 0u), (v4f){0,0,0,0}) * (is_v * fsb);
    }
    // Keep the unrolled next subtile out of the packed output epilogue.
    if constexpr (WGS == 10) __builtin_amdgcn_sched_barrier(0);
    if (kg * 4 < cnt) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = kg * 4 + r;
        if (row < cnt) {
          const int sl = s_sl[row]; const float rw = s_tw[row];
          const uint32_t ha = f2bf(accA[r] * rw), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb = f2bf(accB[r] * rw), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
          if ((lane16 & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + lane16) * 2), 0, OUT_AUX);
            __builtin_amdgcn_raw_buffer_store_b32(hb | (hb_hi << 16), rdst, (uint32_t)(((size_t)sl * H + n32 * 32 + 16 + lane16) * 2), 0, OUT_AUX);
          }
        }
      }
    }
  }
}

template <bool STREAM_WEIGHTS>
__global__ void __launch_bounds__(512, 2) dsv41_grouped_dn_5wg_fp8_kernel(GroupedParams p) {
  grouped_dn_tp8<STREAM_WEIGHTS, 5>(p);
}

__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(6, 6))) dsv41_grouped_dn_tp8_stream_10wg_kernel(GroupedParams p) {
  grouped_dn_tp8<true, 10>(p);
}

// BM64 gate/up and down projections use the same packed weights as decode.
// GU's eight waves cover one N128 quantization block (including a padded
// tail). Each group's rows share a double-buffered K128 activation panel.
__global__ void __launch_bounds__(512, 2) dsv41_prefill_gu_bm64_n96_kernel(GroupedParams p) {
  const int ng = p.num_grps[0];
  constexpr int N_N = NB_I128;
  const int total_wgs = ng * N_N;
  const int pid = blockIdx.y * N_N + blockIdx.x;
  if (pid >= total_wgs) return;
  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int g = sw_pid / N_N;
  const int n128 = sw_pid - g * N_N;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;   // 0..7
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int n16 = n128 * 8 + wave;  // 0..39 (valid < 36)
  const bool active_w = (n16 < (I / 16));

  const int e = __builtin_amdgcn_readfirstlane(p.grp_exp[g]);
  const int cnt = __builtin_amdgcn_readfirstlane(p.grp_cnt[g]); // 1..64
  const int n_mt = (cnt + 15) >> 4;
  const int n16_safe = __builtin_amdgcn_readfirstlane(active_w ? n16 : 0);

  __shared__ union {
    struct {
      v4i a[2][64][9];      // 18432 B (stride-9 padded -> zero bank conflicts, zero XOR math)
      float xs[TP_DEG == 8 ? NB_H128 : 2][64];
      int sl[64];           // 256 B
      int tok[64];          // 256 B
    } pipe;
    struct {
      uint16_t act16[4][64][32]; // 16384 B (4 x 32-col blocks = 128 cols)
      float am8[64][8];          // 2048 B (per-wave max across 16 cols -> exact per-K128 max!)
      int sl[64];                // 256 B
    } epi;
  } sm;

  if (tid < 64) {
    const int sl = (tid < cnt) ? p.grp_slots[g * 64 + tid] : p.grp_slots[g * 64];
    sm.pipe.sl[tid] = sl;
    sm.pipe.tok[tid] = sl / p.topk;
  }
  __syncthreads();

  constexpr size_t BLK_BYTES = 2176;
  const auto ra = rsrc(p.xq_eo);
  const auto rxs = rsrc(p.xs_eo);
  const auto rws = rsrc(p.w13_p + ((size_t)e * (I / 16) + n16_safe) * NB_H128 * BLK_BYTES);

  const int load_row = tid >> 3, load_col = tid & 7;
  const uint32_t a_off = sm.pipe.tok[load_row] * H + load_col * 16;
  if (load_row < cnt) sm.pipe.a[0][load_row][load_col] = BLD(ra, a_off, 0);
  if constexpr (TP_DEG == 8) {
    // Gather each token's contiguous scale vector once, not one strided
    // scale per row on the critical path of each of the 40 K iterations.
    for (int j = tid; j < n_mt * 16 * NB_H128; j += 512) {
      const int r = j / NB_H128, k = j % NB_H128;
      sm.pipe.xs[k][r] = p.xs_eo[sm.pipe.tok[r] * NB_H128 + k];
    }
  } else if (tid < 64) {
    sm.pipe.xs[0][tid] = (tid < cnt) ? __uint_as_float(BLD1(rxs, (uint32_t)(((size_t)sm.pipe.tok[tid] * NB_H128) * 4u), 0)) : 0.f;
  }
  v4i wg{}, wu{};
  uint32_t sg = 0u, su = 0u;
  constexpr int weight_aux = TP_DEG == 8 ? A_W : 0;
  if (active_w) {
    wg = BLD(rws, (uint32_t)(lane * 16 + 128), weight_aux);
    wu = BLD(rws, (uint32_t)(lane * 16 + 1152), weight_aux);
    sg = (uint32_t)BLD1(rws, (uint32_t)(lane16 * 4), weight_aux);
    su = (uint32_t)BLD1(rws, (uint32_t)(lane16 * 4 + 64), weight_aux);
  }
  __syncthreads();

  v4f g0[4], u0[4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) { g0[mt] = u0[mt] = (v4f){0.f, 0.f, 0.f, 0.f}; }

#pragma unroll 1
  for (int k128 = 0; k128 < NB_H128; ++k128) {
    const int cur = k128 & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (k128 + 1 < NB_H128);

    v4i a_pf{};
    float xs_pf = 0.f;
    if (has_next) {
      const int nk = k128 + 1;
      if (load_row < cnt) a_pf = BLD(ra, a_off + nk * 128, 0);
      if (TP_DEG == 4 && tid < cnt) {
        xs_pf = __uint_as_float(BLD1(rxs, (uint32_t)(((size_t)sm.pipe.tok[tid] * NB_H128 + nk) * 4u), 0));
      }
    }
    if (active_w) {
      const uint32_t gmax = max4_u8(sg), umax = max4_u8(su);
      const float fsg = (gmax >= 6u) ? __uint_as_float((gmax - 5u) << 23) : 0.f;
      const float fsu = (umax >= 6u) ? __uint_as_float((umax - 5u) << 23) : 0.f;
      const long dg0 = decode8_v17_shift((uint32_t)wg[0], gmax - (sg & 255u));
      const long du0 = decode8_v17_shift((uint32_t)wu[0], umax - (su & 255u));
      const long dg1 = decode8_v17_shift((uint32_t)wg[1], gmax - ((sg >> 8) & 255u));
      const long du1 = decode8_v17_shift((uint32_t)wu[1], umax - ((su >> 8) & 255u));
      const long dg2 = decode8_v17_shift((uint32_t)wg[2], gmax - ((sg >> 16) & 255u));
      const long du2 = decode8_v17_shift((uint32_t)wu[2], umax - ((su >> 16) & 255u));
      const long dg3 = decode8_v17_shift((uint32_t)wg[3], gmax - (sg >> 24));
      const long du3 = decode8_v17_shift((uint32_t)wu[3], umax - (su >> 24));
      if (has_next) {
        const uint32_t nblk = (uint32_t)((k128 + 1) * BLK_BYTES);
        wg = BLD(rws, nblk + (uint32_t)(lane * 16 + 128), weight_aux);
        wu = BLD(rws, nblk + (uint32_t)(lane * 16 + 1152), weight_aux);
        sg = (uint32_t)BLD1(rws, nblk + (uint32_t)(lane16 * 4), weight_aux);
        su = (uint32_t)BLD1(rws, nblk + (uint32_t)(lane16 * 4 + 64), weight_aux);
      }
      for (int mt = 0; mt < n_mt; ++mt) {
        const int r_in = min(mt * 16 + lane16, cnt - 1);
        const v4i a01 = sm.pipe.a[cur][r_in][kg * 2 + 0];
        const v4i a23 = sm.pipe.a[cur][r_in][kg * 2 + 1];
        const long a0 = pack64(a01[0], a01[1]), a1 = pack64(a01[2], a01[3]);
        const long a2 = pack64(a23[0], a23[1]), a3 = pack64(a23[2], a23[3]);
        v4f pg = mfma_fp8(a0, dg0, (v4f){0.f, 0.f, 0.f, 0.f});
        v4f pu = mfma_fp8(a0, du0, (v4f){0.f, 0.f, 0.f, 0.f});
        pg = mfma_fp8(a1, dg1, pg);
        pu = mfma_fp8(a1, du1, pu);
        pg = mfma_fp8(a2, dg2, pg);
        pu = mfma_fp8(a2, du2, pu);
        pg = mfma_fp8(a3, dg3, pg);
        pu = mfma_fp8(a3, du3, pu);
        const v4f xs_v = *reinterpret_cast<const v4f*>(&sm.pipe.xs[TP_DEG == 8 ? k128 : cur][mt * 16 + kg * 4]);
        g0[mt] += pg * (xs_v * fsg);
        u0[mt] += pu * (xs_v * fsu);
      }
    }
    if (has_next) {
      if (load_row < cnt) sm.pipe.a[nxt][load_row][load_col] = a_pf;
      if (TP_DEG == 4 && tid < 64) sm.pipe.xs[nxt][tid] = (tid < cnt) ? xs_pf : 0.f;
      __syncthreads();
    }
  }

  const int my_sl_save = (tid < cnt) ? sm.pipe.sl[tid] : 0;
  __syncthreads();
  if (tid < cnt) sm.epi.sl[tid] = my_sl_save;

  const int pair_id = wave >> 1;  // 0..3
  const int ws_id   = wave & 1;   // 0..1
  const int n32     = n128 * 4 + pair_id;  // 0..19 (valid < 18)
  for (int mt = 0; mt < n_mt; ++mt) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = mt * 16 + kg * 4 + r;
      if (row < cnt) {
        uint16_t bv = 0u;
        float wm = 0.f;
        if (active_w) {
          bv = (uint16_t)f2bf(swiglu_act(g0[mt][r], u0[mt][r], p.swiglu_limit));
          sm.epi.act16[pair_id][row][ws_id * 16 + lane16] = bv;
          wm = fabsf(bf2f(bv));
          wm = fmaxf(wm, __shfl_xor(wm, 1));
          wm = fmaxf(wm, __shfl_xor(wm, 2));
          wm = fmaxf(wm, __shfl_xor(wm, 4));
          wm = fmaxf(wm, __shfl_xor(wm, 8));
        }
        if (lane16 == 0) sm.epi.am8[row][wave] = wm;
      }
    }
  }
  __syncthreads();

  if (!active_w) return;
  const auto r_iq = rsrc(p.inter_q), r_is = rsrc(p.inter_s);
  const int octet = lane & 3;
  for (int chunk = ws_id; chunk < n_mt; chunk += 2) {
    const int row = chunk * 16 + (lane >> 2);
    if (row >= cnt) continue;
    const v4i packed = *reinterpret_cast<const v4i*>(&sm.epi.act16[pair_id][row][octet * 8]);
    float even[4], odd[4], am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      even[i] = bf2f((uint32_t)packed[i] & 0xffffu);
      odd[i]  = bf2f((uint32_t)packed[i] >> 16);
    }
#pragma unroll
    for (int w8 = 0; w8 < 8; ++w8) am = fmaxf(am, sm.epi.am8[row][w8]);
    const float sc = fmaxf(am, 1e-10f) / 240.f;
    const float inv = 1.f / sc;
    const int sl = sm.epi.sl[row];
    if (pair_id == 0 && octet == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(sc), r_is, (uint32_t)(((size_t)sl * NB_I128 + n128) * 4u), 0, 0);
    }
    uint32_t ev = __builtin_amdgcn_cvt_pk_fp8_f32(even[0] * inv, even[1] * inv, 0, false);
    ev = __builtin_amdgcn_cvt_pk_fp8_f32(even[2] * inv, even[3] * inv, ev, true);
    uint32_t od = __builtin_amdgcn_cvt_pk_fp8_f32(odd[0] * inv, odd[1] * inv, 0, false);
    od = __builtin_amdgcn_cvt_pk_fp8_f32(odd[2] * inv, odd[3] * inv, od, true);
    const uint32_t off = (uint32_t)((((size_t)sl * NB_I32 + n32) * 4u + (uint32_t)octet) * 8u);
    __builtin_amdgcn_raw_buffer_store_b64((v2u){ev, od}, r_iq, off, 0, 0);
  }
}

// TP8 fits the whole I=288 tile in LDS, including the K32 tail. Two N256
// subtiles reuse it without another staging barrier. TP4 streams K128 panels.
constexpr int BM64_DN_SUBTILES = TP_DEG == 8 ? 2 : 1;
__global__ void __launch_bounds__(512, 2) dsv41_prefill_dn_bm64_10wg_kernel(GroupedParams p) {
  const int ng = p.num_grps[0];
  constexpr int N_N = H / (256 * BM64_DN_SUBTILES);
  const int total_wgs = ng * N_N;
  const int pid = blockIdx.y * N_N + blockIdx.x;
  if (pid >= total_wgs) return;
  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int g = sw_pid / N_N;
  const int col_tile = sw_pid - g * N_N;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;   // 0..7
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;

  const int e = __builtin_amdgcn_readfirstlane(p.grp_exp[g]);
  const int cnt = __builtin_amdgcn_readfirstlane(p.grp_cnt[g]);  // 1..64
  const int n_mt = (cnt + 15) >> 4;
  const auto r_iq = rsrc(p.inter_q);
  const auto r_is = rsrc(p.inter_s);
  const auto rdst = rsrc(p.down);  // FP16x0.25 atomic accumulator [M, H]

  __shared__ uint64_t s_aq[TP_DEG == 8 ? NB_I128 : 2][64][17];
  __shared__ float s_as[NB_I128][64];   // per-K128!
  __shared__ float s_tw[64];            // 256 B (pre-scaled * 0.25f)
  __shared__ int s_sl[64];              // 256 B
  __shared__ int s_tok[64];             // 256 B

  if (tid < cnt) {
    const int sl = p.grp_slots[g * 64 + tid];
    s_sl[tid] = sl;
    s_tok[tid] = sl / p.topk;
    s_tw[tid] = p.tw[sl] * 0.25f;
  }
  __syncthreads();

  const int n_sc = cnt * NB_I128;
  if (tid < n_sc) {
    const int r = tid / NB_I128;
    const int k = tid - r * NB_I128;
    s_as[k][r] = __uint_as_float(BLD1(r_is, (uint32_t)(((size_t)s_sl[r] * NB_I128 + k) * 4u), 0));
  }
  auto stage = [&](int k, int r, int c16) {
    const uint32_t off = (uint32_t)(((size_t)s_sl[r] * NB_I32 * 2 + k * 8 + c16) * 16);
    const v4i v = BLD(r_iq, off, 0);
    s_aq[k][r][c16 * 2] = __builtin_bit_cast(uint64_t, (v2i){v[0], v[1]});
    s_aq[k][r][c16 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){v[2], v[3]});
  };
  if (tid < cnt * 8) {
    stage(0, tid >> 3, tid & 7);
    if constexpr (TP_DEG == 8) stage(1, tid >> 3, tid & 7);
  }
  if constexpr (TP_DEG == 8) {
    if (tid < cnt * 2) stage(2, tid >> 1, tid & 1);
    __syncthreads();
  }
#pragma unroll 1
  for (int sub = 0; sub < BM64_DN_SUBTILES; ++sub) {
    const int n32 = (col_tile * BM64_DN_SUBTILES + sub) * 8 + __builtin_amdgcn_readfirstlane(wave);
    const auto rws = rsrc(p.w2_p + ((size_t)e * (H / 32) + n32) * W2_V4_PAIR_BYTES);
    const v4i sa_all = BLD(rws, (uint32_t)(W2_V4_SC_OFF + (uint32_t)(lane16 * 16)), 0);
    const v4i sb_all = (TP_DEG == 4) ? BLD(rws, (uint32_t)(W2_V4_SC_OFF + 256u + (uint32_t)(lane16 * 16)), 0) : sa_all;
    v4i wa_cur = BLD(rws, (uint32_t)(lane * 16), 0);
    v4i wb_cur = BLD(rws, (uint32_t)(1024 + lane * 16), 0);
    if constexpr (TP_DEG == 4) __syncthreads();

    v4f accA[4], accB[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) { accA[mt] = accB[mt] = (v4f){0.f, 0.f, 0.f, 0.f}; }

#pragma clang loop unroll_count(TP_DEG == 8 ? FULL_I128 : 1)
    for (int k = 0; k < FULL_I128; ++k) {
      const int cur = k & 1;
      const int nxt = cur ^ 1;
      v4i a_pf{};
      constexpr int TAIL_C16 = TAIL_I32 * 2; // 4 (TP4) or 2 (TP8)
      const int lim_pf = (k + 1 < FULL_I128) ? (cnt * 8) : (cnt * TAIL_C16);
      if (TP_DEG == 4 && tid < lim_pf) {
        const int r = (k + 1 < FULL_I128) ? (tid >> 3) : (tid / TAIL_C16);
        const int c16 = (k + 1 < FULL_I128) ? (tid & 7) : (tid - r * TAIL_C16);
        a_pf = BLD(r_iq, (uint32_t)(((size_t)s_sl[r] * (NB_I32 * 2u) + (uint32_t)((k + 1) * 8 + c16)) * 16u), 0);
      }
      v4i wa_nxt{}, wb_nxt{};
      if (k + 1 < FULL_I128) {
        wa_nxt = BLD(rws, (uint32_t)((k + 1) * 2048 + lane * 16), 0);
        wb_nxt = BLD(rws, (uint32_t)((k + 1) * 2048 + 1024 + lane * 16), 0);
      }
      const uint32_t ska = (TP_DEG == 4)
          ? ((k == 0) ? (uint32_t)sa_all[0] : (k == 1) ? (uint32_t)sa_all[1] : (k == 2) ? (uint32_t)sa_all[2] : (uint32_t)sa_all[3])
          : ((k == 0) ? (uint32_t)sa_all[0] : (uint32_t)sa_all[1]);
      const uint32_t skb = (TP_DEG == 4)
          ? ((k == 0) ? (uint32_t)sb_all[0] : (k == 1) ? (uint32_t)sb_all[1] : (k == 2) ? (uint32_t)sb_all[2] : (uint32_t)sb_all[3])
          : ((k == 0) ? (uint32_t)sa_all[2] : (uint32_t)sa_all[3]);
      const uint32_t amax = max4_u8(ska), bmax = max4_u8(skb);
      const float fsa = (amax >= 6u) ? __uint_as_float((amax - 5u) << 23) : 0.f;
      const float fsb = (bmax >= 6u) ? __uint_as_float((bmax - 5u) << 23) : 0.f;
      const long dwa0 = decode8_v17_shift((uint32_t)wa_cur[0], amax - (ska & 255u));
      const long dwb0 = decode8_v17_shift((uint32_t)wb_cur[0], bmax - (skb & 255u));
      const long dwa1 = decode8_v17_shift((uint32_t)wa_cur[1], amax - ((ska >> 8) & 255u));
      const long dwb1 = decode8_v17_shift((uint32_t)wb_cur[1], bmax - ((skb >> 8) & 255u));
      const long dwa2 = decode8_v17_shift((uint32_t)wa_cur[2], amax - ((ska >> 16) & 255u));
      const long dwb2 = decode8_v17_shift((uint32_t)wb_cur[2], bmax - ((skb >> 16) & 255u));
      const long dwa3 = decode8_v17_shift((uint32_t)wa_cur[3], amax - (ska >> 24));
      const long dwb3 = decode8_v17_shift((uint32_t)wb_cur[3], bmax - (skb >> 24));
      for (int mt = 0; mt < n_mt; ++mt) {
        const int r_in = min(mt * 16 + lane16, cnt - 1);
        const long a0 = (long)s_aq[cur][r_in][0 * 4 + kg];
        const long a1 = (long)s_aq[cur][r_in][1 * 4 + kg];
        const long a2 = (long)s_aq[cur][r_in][2 * 4 + kg];
        const long a3 = (long)s_aq[cur][r_in][3 * 4 + kg];
        v4f pA = mfma_fp8(a0, dwa0, (v4f){0.f, 0.f, 0.f, 0.f});
        v4f pB = mfma_fp8(a0, dwb0, (v4f){0.f, 0.f, 0.f, 0.f});
        pA = mfma_fp8(a1, dwa1, pA);
        pB = mfma_fp8(a1, dwb1, pB);
        pA = mfma_fp8(a2, dwa2, pA);
        pB = mfma_fp8(a2, dwb2, pB);
        pA = mfma_fp8(a3, dwa3, pA);
        pB = mfma_fp8(a3, dwb3, pB);
        const v4f is_v = *reinterpret_cast<const v4f*>(&s_as[k][mt * 16 + kg * 4]);
        accA[mt] += pA * (is_v * fsa);
        accB[mt] += pB * (is_v * fsb);
      }
      if (TP_DEG == 4 && tid < lim_pf) {
        const int r = (k + 1 < FULL_I128) ? (tid >> 3) : (tid / TAIL_C16);
        const int c16 = (k + 1 < FULL_I128) ? (tid & 7) : (tid - r * TAIL_C16);
        s_aq[nxt][r][c16 * 2 + 0] = __builtin_bit_cast(uint64_t, (v2i){a_pf[0], a_pf[1]});
        s_aq[nxt][r][c16 * 2 + 1] = __builtin_bit_cast(uint64_t, (v2i){a_pf[2], a_pf[3]});
      }
      wa_cur = wa_nxt; wb_cur = wb_nxt;
      if constexpr (TP_DEG == 4) __syncthreads();
    }

    if constexpr (TP_DEG == 4) {
      const v4i t_tail = BLD(rws, (uint32_t)(W2_V4_TAIL_OFF + (uint32_t)(lane * 16)), 0);
      const v2i sc4 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_SC_TAIL_OFF + (uint32_t)(lane16 * 8)), 0));
      const uint32_t sa0 = (uint32_t)sc4[0] & 255u, sa1 = ((uint32_t)sc4[0] >> 8) & 255u;
      const uint32_t sb0 = (uint32_t)sc4[1] & 255u, sb1 = ((uint32_t)sc4[1] >> 8) & 255u;
      const uint32_t amax = max(sa0, sa1), bmax = max(sb0, sb1);
      const float fsa = (amax >= 6u) ? __uint_as_float((amax - 5u) << 23) : 0.f;
      const float fsb = (bmax >= 6u) ? __uint_as_float((bmax - 5u) << 23) : 0.f;
      const long dwa0 = decode8_v17_shift((uint32_t)t_tail[0], amax - sa0);
      const long dwa1 = decode8_v17_shift((uint32_t)t_tail[1], amax - sa1);
      const long dwb0 = decode8_v17_shift((uint32_t)t_tail[2], bmax - sb0);
      const long dwb1 = decode8_v17_shift((uint32_t)t_tail[3], bmax - sb1);
      for (int mt = 0; mt < n_mt; ++mt) {
        const int r_in = min(mt * 16 + lane16, cnt - 1);
        const long a0 = (long)s_aq[0][r_in][0 * 4 + kg];
        const long a1 = (long)s_aq[0][r_in][1 * 4 + kg];
        v4f pA = mfma_fp8(a1, dwa1, mfma_fp8(a0, dwa0, (v4f){0.f, 0.f, 0.f, 0.f}));
        v4f pB = mfma_fp8(a1, dwb1, mfma_fp8(a0, dwb0, (v4f){0.f, 0.f, 0.f, 0.f}));
        const v4f is_v = *reinterpret_cast<const v4f*>(&s_as[4][mt * 16 + kg * 4]);
        accA[mt] += pA * (is_v * fsa);
        accB[mt] += pB * (is_v * fsb);
      }
    } else {
      const v2i t_tail = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_TAIL_OFF + (uint32_t)(lane * 8)), 0));
      const v2i sc4 = __builtin_bit_cast(v2i, BLD2(rws, (uint32_t)(W2_V4_SC_TAIL_OFF + (uint32_t)(lane16 * 8)), 0));
      const uint32_t sa0 = (uint32_t)sc4[0] & 255u;
      const uint32_t sb0 = (uint32_t)sc4[1] & 255u;
      const float fsa = (sa0 >= 6u) ? __uint_as_float((sa0 - 5u) << 23) : 0.f;
      const float fsb = (sb0 >= 6u) ? __uint_as_float((sb0 - 5u) << 23) : 0.f;
      const long dwa0 = decode8_v17_shift((uint32_t)t_tail[0], 0u);
      const long dwb0 = decode8_v17_shift((uint32_t)t_tail[1], 0u);
      for (int mt = 0; mt < n_mt; ++mt) {
        const int r_in = min(mt * 16 + lane16, cnt - 1);
        const long a0 = (long)s_aq[2][r_in][kg];
        v4f pA = mfma_fp8(a0, dwa0, (v4f){0.f, 0.f, 0.f, 0.f});
        v4f pB = mfma_fp8(a0, dwb0, (v4f){0.f, 0.f, 0.f, 0.f});
        const v4f is_v = *reinterpret_cast<const v4f*>(&s_as[2][mt * 16 + kg * 4]);
        accA[mt] += pA * (is_v * fsa);
        accB[mt] += pB * (is_v * fsb);
      }
    }
    // Exact `v2f16` atomic_fadd into `[M, H]` FP16 accumulator (reuses `p.down`!)
    // Note: `v_perm_b32(src0=rev, src1=pk, sel)`: bytes 0..3 = pk[0..3], bytes 4..7 = rev[0..3]!
    // Even lane holds {accA_even (bytes 0..1), accB_even (bytes 2..3)}; rev = {accA_odd (4..5), accB_odd (6..7)}:
    //   even writes {accA_even, accA_odd} = sel 0x05040100u at col = n32*32 + (lane16 & ~1)
    //   odd  holds  {accA_odd (0..1), accB_odd (2..3)}; rev = {accA_even (4..5), accB_even (6..7)}:
    //   odd  writes {accB_even, accB_odd} = sel 0x03020706u at col = n32*32 + (lane16 & ~1) + 16
    const bool odd = (lane16 & 1) != 0;
    const uint32_t col_byte = (uint32_t)((n32 * 32 + (lane16 & ~1) + (odd ? 16 : 0)) * 2);
    for (int mt = 0; mt < n_mt; ++mt) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = mt * 16 + kg * 4 + r;
        if (row < cnt) {
          const float rw = s_tw[row];
          const uint32_t pk = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(accA[mt][r] * rw, accB[mt][r] * rw));
          const uint32_t rev = __builtin_amdgcn_mov_dpp(pk, 0x0b1, 0xf, 0xf, true);
          const uint32_t pair = __builtin_amdgcn_perm(rev, pk, odd ? 0x03020706u : 0x05040100u);
          const uint32_t addr = (uint32_t)((size_t)s_tok[row] * (H * 2u)) + col_byte;
          __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_v2f16(__builtin_bit_cast(v2h, pair), rdst, addr, 0, 0);
        }
      }
    }
  }
}

// Zero-overhead FP16x0.25 atomic accumulator finalize + zero-for-next-call + add_shared!
__global__ void __launch_bounds__(256, 4) dsv41_prefill_finalize_f16_acc_kernel(
    uint16_t* __restrict__ acc_f16,
    const uint16_t* __restrict__ add_shared_in,
    uint16_t* __restrict__ out,
    int M) {
  const int tok = blockIdx.y;
  const int col = blockIdx.x * 2048 + threadIdx.x * 8;
  if (col >= H) return;
  const size_t elem_off = (size_t)tok * H + col;
  const uint4 av = *reinterpret_cast<const uint4*>(acc_f16 + elem_off);
  *reinterpret_cast<uint4*>(acc_f16 + elem_off) = make_uint4(0u, 0u, 0u, 0u);
  const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
  float f[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const v2h h2 = __builtin_bit_cast(v2h, aw[i]);
    f[2 * i + 0] = (float)h2[0] * 4.0f;
    f[2 * i + 1] = (float)h2[1] * 4.0f;
  }
  if (add_shared_in != nullptr) {
    const v4i sv = *reinterpret_cast<const v4i*>(add_shared_in + elem_off);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      f[2 * i + 0] += bf2f((uint32_t)sv[i] & 0xffffu);
      f[2 * i + 1] += bf2f((uint32_t)sv[i] >> 16);
    }
  }
  const v4i outv = {
    (int)(f2bf(f[0]) | (f2bf(f[1]) << 16)),
    (int)(f2bf(f[2]) | (f2bf(f[3]) << 16)),
    (int)(f2bf(f[4]) | (f2bf(f[5]) << 16)),
    (int)(f2bf(f[6]) | (f2bf(f[7]) << 16)),
  };
  *reinterpret_cast<v4i*>(out + elem_off) = outv;
}

// ============================================================================
// Top-K Reduce: [M * topk, H] bf16 -> [M, H] bf16 (zeroing invalid slots)
// Vectorized 128-bit (8 BF16/thread) with unrolled topk=6/3 + parallel load issue!
// ============================================================================
__global__ void __launch_bounds__(256, 4) dsv41_topk_reduce_kernel(
    const uint16_t* __restrict__ down,
    const int* __restrict__ ids,
    const uint16_t* __restrict__ add_shared_in,
    uint16_t* __restrict__ out,
    int M, int topk) {
  const int tok = blockIdx.y;
  const int col = blockIdx.x * 2048 + threadIdx.x * 8;
  if (col >= H) return;
  const auto r_dn = rsrc(down);
  const uint32_t col_byte = (uint32_t)(col * 2);
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
  if (add_shared_in != nullptr) {
    const v4i sv = BLD(rsrc(add_shared_in), (uint32_t)((size_t)tok * H * 2) + col_byte, 0);
    s0 = bf2f((uint32_t)sv[0] & 0xffffu); s1 = bf2f((uint32_t)sv[0] >> 16);
    s2 = bf2f((uint32_t)sv[1] & 0xffffu); s3 = bf2f((uint32_t)sv[1] >> 16);
    s4 = bf2f((uint32_t)sv[2] & 0xffffu); s5 = bf2f((uint32_t)sv[2] >> 16);
    s6 = bf2f((uint32_t)sv[3] & 0xffffu); s7 = bf2f((uint32_t)sv[3] >> 16);
  }
  if (topk == 6) {
    v4i bv[6];
#pragma unroll
    for (int k = 0; k < 6; k++) {
      const int sidx = tok * 6 + k;
      bv[k] = (ids[sidx] >= 0) ? BLD(r_dn, (uint32_t)((size_t)sidx * H * 2) + col_byte, 0) : (v4i){0, 0, 0, 0};
    }
#pragma unroll
    for (int k = 0; k < 6; k++) {
      s0 += bf2f((uint32_t)bv[k][0] & 0xffffu); s1 += bf2f((uint32_t)bv[k][0] >> 16);
      s2 += bf2f((uint32_t)bv[k][1] & 0xffffu); s3 += bf2f((uint32_t)bv[k][1] >> 16);
      s4 += bf2f((uint32_t)bv[k][2] & 0xffffu); s5 += bf2f((uint32_t)bv[k][2] >> 16);
      s6 += bf2f((uint32_t)bv[k][3] & 0xffffu); s7 += bf2f((uint32_t)bv[k][3] >> 16);
    }
  } else {
    v4i bv[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
      const int sidx = tok * 3 + k;
      bv[k] = (ids[sidx] >= 0) ? BLD(r_dn, (uint32_t)((size_t)sidx * H * 2) + col_byte, 0) : (v4i){0, 0, 0, 0};
    }
#pragma unroll
    for (int k = 0; k < 3; k++) {
      s0 += bf2f((uint32_t)bv[k][0] & 0xffffu); s1 += bf2f((uint32_t)bv[k][0] >> 16);
      s2 += bf2f((uint32_t)bv[k][1] & 0xffffu); s3 += bf2f((uint32_t)bv[k][1] >> 16);
      s4 += bf2f((uint32_t)bv[k][2] & 0xffffu); s5 += bf2f((uint32_t)bv[k][2] >> 16);
      s6 += bf2f((uint32_t)bv[k][3] & 0xffffu); s7 += bf2f((uint32_t)bv[k][3] >> 16);
    }
  }
  const v4i outv = {
    (int)(f2bf(s0) | (f2bf(s1) << 16)),
    (int)(f2bf(s2) | (f2bf(s3) << 16)),
    (int)(f2bf(s4) | (f2bf(s5) << 16)),
    (int)(f2bf(s6) | (f2bf(s7) << 16)),
  };
  __builtin_amdgcn_raw_buffer_store_b128(outv, rsrc(out), (uint32_t)((size_t)tok * H * 2) + col_byte, 0, 0);
}

// ============================================================================
// 1-LAUNCH PERSISTENT 608-WG MoE + ROUTER + QUANT + GROUP-BUILD + SHARED EXPERT + TOPK-REDUCE!
// Replaces ALL 9 kernel launches per layer for 1 <= M <= 24 (bs=1 M=6, bs=2 M=12, bs=4 M=24)!
// Grid: (608,), Block: 512 (2 WGs/CU on MI325X, 16.6 KB union LDS, 0 spills!)
// ============================================================================
union PersistentMoeShared {
  struct {
    float red[8][16][16];       // 8,192 B (8-wave router GEMM)
  } rtr;
  struct {
    uint32_t cnt[MAX_E];          // 1,536 B
    uint32_t off[MAX_E];          // 1,536 B (group start offset per expert, supports M <= 48!)
    uint16_t slot_exp[48 * 6];    //   576 B (routed expert id per slot, M<=48, topk<=6 -> 288 slots)
    uint32_t ng_done;             //     4 B
  } grp;                          // 3,652 B total (<< 16,384 B)!
  struct {
    float red[2][8][16][16];    // 16,384 B (shared expert GU)
  } sh;
  struct {
    float g[4][16][32];         //  8,192 B
    float u[4][16][32];         //  8,192 B
  } gu;                         // 16,384 B
  struct {
    float red[8][2][16][16];    // 16,384 B (8-wave BF16 MFMA mix_stats)
  } mix;
  struct {
    float s_wave_ss[2][4];
    float s_inv_rms[2];
    float s_post[2][4];
    float s_pre[2][4];
    float s_comb[2][4][4];
  } acons;                      // 136 B (Stage 0 attention consumer scratch)
  DnLds dn;                     //  9,280 B
};

__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 8)))
dsv41_moe_persistent_kernel(GroupedParams p_arg) {
  __shared__ PersistentMoeShared sm;
  __shared__ GroupedParams sp;
  __shared__ unsigned s_epoch;
  __shared__ int s_ng;
  __shared__ int s_g_cur;
  __shared__ int s_col_last;
  __shared__ int s_task;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int b = blockIdx.x;

  // Stage GroupedParams into LDS once (256B = 64 dwords) -> 76 SGPRs, 0 SGPR/VGPR spills!
  if (tid < (int)(sizeof(GroupedParams) / 4)) {
    reinterpret_cast<uint32_t*>(&sp)[tid] = reinterpret_cast<const uint32_t*>(&p_arg)[tid];
  }
  if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p_arg.ctl), 0, A_SC1);
  bar();
  const GroupedParams& p = sp;
  const unsigned epoch = s_epoch;
  // Non-zero 20-bit epoch tag in [1..0xfffff]: avoids permanent (tag >> 12) != epoch deadlock at epoch == 1<<20 (~2 min).
  const unsigned ep20 = (epoch % 0xfffffu) + 1u;
  const int par = (int)(epoch & 1u);
  uint32_t* bank = p.pflags + par * PF_BANK_STRIDE;

  const int nmt       = (p.M + 15) >> 4;                        // 1 (M<=16) or 2 (17<=M<=24)
  const int rtr_per_m = (p.E / 16) * RS;                        // 96 (E=384) or 32 (E=128)
  const int n_rtr_wgs = p.with_router ? (rtr_per_m * nmt) : 0;  // <= 192
  const int n_xq_wgs  = p.pre_quantized ? 0 : p.M;              // 0..24
  const int has_sh    = (p.add_shared && p.sh_w13_pack != nullptr && p.sh_w2_pack != nullptr) ? 1 : 0;
  const int n_sh_wgs  = has_sh ? ((I / 16) * nmt) : 0;          // 36 or 72
  const int coord_wg  = n_rtr_wgs + n_xq_wgs + n_sh_wgs;        // <= 192+24+72 = 288!

  // ==========================================================================
  // PHASE 1: Router GEMM + Quant X + Shared Expert GU + Coordinator (TopK + GroupBuild) ALL IN PARALLEL!
  // ==========================================================================
  if (b < n_rtr_wgs) {
    // 8-wave double-buffered Router GEMM WG (KW = 5120 / 4 / 8 = 160 -> STEPS = 5, 2x faster!)
    const int mt = (nmt == 1) ? 0 : (b / rtr_per_m);
    const int b_loc = (nmt == 1) ? b : (b - mt * rtr_per_m);
    const int split = b_loc % RS;
    const int nt = b_loc / RS;
    constexpr int KW = H / RS / 8;   // 160
    constexpr int STEPS = KW / 32;   // 5
    const int row = min(mt * 16 + lane16, p.M - 1);
    const int expert = nt * 16 + lane16;
    const int k0 = split * (H / RS) + wave * KW + kg * 8;
    const auto rx = rsrc(p.x), rw = rsrc(p.router_w);
    v4i av = BLD(rx, (row * H + k0) * 2, 0);
    v4i wv = BLD(rw, (expert * H + k0) * 2, 0);
    v4f sum = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < STEPS; s++) {
      v4i av_n, wv_n;
      if (s + 1 < STEPS) {
        av_n = BLD(rx, (row * H + k0 + 32 * (s + 1)) * 2, 0);
        wv_n = BLD(rw, (expert * H + k0 + 32 * (s + 1)) * 2, 0);
      }
      sum = mfma_bf16(lo_bf4(av), lo_bf4(wv), sum);
      sum = mfma_bf16(hi_bf4(av), hi_bf4(wv), sum);
      av = av_n; wv = wv_n;
    }
#pragma unroll
    for (int r = 0; r < 4; r++) sm.rtr.red[wave][kg * 4 + r][lane16] = sum[r];
    bar();
    if (tid < 256) {
      const int r16 = tid >> 4;
      const int outrow = mt * 16 + r16;
      const int c16 = tid & 15;
      if (outrow < p.M) {
        float val = sm.rtr.red[0][r16][c16] + sm.rtr.red[1][r16][c16]
                  + sm.rtr.red[2][r16][c16] + sm.rtr.red[3][r16][c16]
                  + sm.rtr.red[4][r16][c16] + sm.rtr.red[5][r16][c16]
                  + sm.rtr.red[6][r16][c16] + sm.rtr.red[7][r16][c16];
        __builtin_amdgcn_raw_buffer_store_b32(
            __float_as_int(val), rsrc(p.router_part),
            (uint32_t)(((((size_t)outrow * p.E + nt * 16 + c16) * RS) + split) * 4), 0, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)((PF_OFF_RTR_FLAGS + b) * 4), 0, A_SC1);
  } else if (b < n_rtr_wgs + n_xq_wgs) {
    // Quant X WG: 1 WG per row (8 waves x 5 k128-blocks = 40 k128-blocks = 5120 exact!)
    const int row = b - n_rtr_wgs;
    const int kb = lane >> 4, l16 = lane & 15, kg_q = l16 >> 2, sub = l16 & 3;
    const auto rxq = rsrc(p.xq_eo);
    const auto rxs = rsrc(p.xs_eo);
#pragma unroll
    for (int bi = 0; bi < 5; bi++) {
      const int k128 = wave * 5 + bi;
      const uint32_t raw = *reinterpret_cast<const uint32_t*>(p.x + (size_t)row * H + k128 * 128 + kb * 32 + l16 * 2);
      const float f0 = bf2f(raw & 0xffffu), f1 = bf2f(raw >> 16);
      float am = fmaxf(fabsf(f0), fabsf(f1));
      am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2));
      am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
      am = fmaxf(am, __shfl_xor(am, 16)); am = fmaxf(am, __shfl_xor(am, 32));
      const float sc = fmaxf(am, 1e-10f) / 240.f;
      const float inv = 1.f / sc;
      if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rxs, (uint32_t)(((size_t)row * NB_H128 + k128) * 4), 0, A_SC1);
      const uint32_t qp = __builtin_amdgcn_cvt_pk_fp8_f32(f0 * inv, f1 * inv, 0, false);
      uint32_t ev4 = (qp & 0xffu) << (sub * 8), od4 = ((qp >> 8) & 0xffu) << (sub * 8);
      ev4 |= __shfl_xor(ev4, 1); ev4 |= __shfl_xor(ev4, 2);
      od4 |= __shfl_xor(od4, 1); od4 |= __shfl_xor(od4, 2);
      if (sub == 0) {
        const size_t base = ((size_t)row * NB_H128 + k128) * 32 + (kg_q * 4 + kb) * 2;
        __builtin_amdgcn_raw_buffer_store_b64((v2u){ev4, od4}, rxq, (uint32_t)(base * 4), 0, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) atomicAdd(bank + PF_OFF_XQ_DONE, 1u);
  } else if (b < n_rtr_wgs + n_xq_wgs + n_sh_wgs) {
    // Shared Expert Gate + Up + SwiGLU (36 * nmt WGs, completely hidden behind Router!)
    const int sh_idx = b - (n_rtr_wgs + n_xq_wgs);
    constexpr int NG = I / 16;  // 36
    const int sh_mt = (nmt == 1) ? 0 : (sh_idx / NG);
    const int n16 = (nmt == 1) ? sh_idx : (sh_idx - sh_mt * NG);
    const int g_n16 = n16, u_n16 = NG + n16;
    const auto r_wg = rsrc(p.sh_w13_pack + (size_t)g_n16 * NB_H128 * 2048);
    const auto r_wu = rsrc(p.sh_w13_pack + (size_t)u_n16 * NB_H128 * 2048);
    const auto r_sg = rsrc(p.sh_s13_pack + (size_t)(g_n16 >> 1) * (NB_H128 * 4));
    const auto r_su = rsrc(p.sh_s13_pack + (size_t)(u_n16 >> 1) * (NB_H128 * 4));
    const auto r_x  = rsrc(p.x);
    const int rc = min(sh_mt * 16 + lane16, p.M - 1);
    const int x_base = (rc * H + kg * 8) * 2;
    v4f acc_g = {0,0,0,0}, acc_u = {0,0,0,0};
#pragma unroll 1
    for (int i = 0; i < 5; i++) {
      const int kb = wave * 5 + i;
      const int woff = kb * 2048 + lane * 16;
      const v4i wg0 = BLD(r_wg, woff, 2), wg1 = BLD(r_wg, woff + 1024, 2);
      const v4i wu0 = BLD(r_wu, woff, 2), wu1 = BLD(r_wu, woff + 1024, 2);
      const v4f wsg = __builtin_bit_cast(v4f, BLD(r_sg, kb * 16, 0));
      const v4f wsu = __builtin_bit_cast(v4f, BLD(r_su, kb * 16, 0));
      const int xk = x_base + kb * 256;
      const v4i x0 = BLD(r_x, xk + 0, 0), x1 = BLD(r_x, xk + 64, 0);
      const v4i x2 = BLD(r_x, xk + 128, 0), x3 = BLD(r_x, xk + 192, 0);
      v4f pg0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wg0.x), (v4f){0,0,0,0});
      pg0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wg0.y), pg0);
      v4f pg1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wg0.z), (v4f){0,0,0,0});
      pg1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wg0.w), pg1);
      v4f pg2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wg1.x), (v4f){0,0,0,0});
      pg2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wg1.y), pg2);
      v4f pg3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wg1.z), (v4f){0,0,0,0});
      pg3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wg1.w), pg3);
      v4f pu0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wu0.x), (v4f){0,0,0,0});
      pu0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wu0.y), pu0);
      v4f pu1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wu0.z), (v4f){0,0,0,0});
      pu1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wu0.w), pu1);
      v4f pu2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wu1.x), (v4f){0,0,0,0});
      pu2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wu1.y), pu2);
      v4f pu3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wu1.z), (v4f){0,0,0,0});
      pu3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wu1.w), pu3);
      acc_g += pg0 * wsg[0] + pg1 * wsg[1] + pg2 * wsg[2] + pg3 * wsg[3];
      acc_u += pu0 * wsu[0] + pu1 * wsu[1] + pu2 * wsu[2] + pu3 * wsu[3];
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
      sm.sh.red[0][wave][kg * 4 + r][lane16] = acc_g[r];
      sm.sh.red[1][wave][kg * 4 + r][lane16] = acc_u[r];
    }
    bar();
    if (tid < 256) {
      const int r16 = tid >> 4, d16 = tid & 15;
      const int row = sh_mt * 16 + r16;
      if (row < p.M) {
        float gv = 0.f, uv = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) { gv += sm.sh.red[0][w][r16][d16]; uv += sm.sh.red[1][w][r16][d16]; }
        const uint16_t bv = (uint16_t)f2bf(swiglu_act(gv, uv, p.swiglu_limit));
        const auto rshi = rsrc(p.sh_inter);
        __builtin_amdgcn_raw_buffer_store_b16(bv, rshi, (uint32_t)(((size_t)row * I_PAD + n16 * 16 + d16) * 2), 0, A_SC1);
        if (n16 < I_PAD_N16) {
          __builtin_amdgcn_raw_buffer_store_b16(0u, rshi, (uint32_t)(((size_t)row * I_PAD + I + n16 * 16 + d16) * 2), 0, A_SC1);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) atomicAdd(bank + PF_OFF_SH_DONE, 1u);
  } else if (b == coord_wg) {
    // Coordinator WG: waits for Router + XQ, runs coalesced TopK + 1-pass ballot/popcll GroupBuild!
    // Zero sm.grp.cnt/ng_done BEFORE spinning on RTR_DONE (hidden behind router GEMM latency!)
    if (tid < p.E) sm.grp.cnt[tid] = 0u;
    if (tid == 0) sm.grp.ng_done = 0u;

    if (p.with_router) {
      if (tid < n_rtr_wgs) {
        const uint32_t off = (uint32_t)((PF_OFF_RTR_FLAGS + tid) * 4);
        unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 256) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
        }
      }
      bar();
      // Coalesced 8-wave Router Top-K directly populates sm.grp.cnt/slot_exp (0 global ids readback!)
      for (int row = wave; row < p.M; row += 8) {
        const int e = router_topk_wave64<true>(
            p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
            p.routed_scaling_factor, row, p.M, p.E, p.topk, lane);
        if (lane < p.topk) {
          const int s = row * p.topk + lane;
          sm.grp.slot_exp[s] = (uint16_t)(((unsigned)e < (unsigned)p.E) ? e : 0xffffu);
          if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm.grp.cnt[e], 1u);
        }
      }
    } else {
      bar();
      const int n_slots = p.M * p.topk;
      const auto r_ids = rsrc(p.ids);
      for (int s = tid; s < n_slots; s += 512) {
        const int e = BLD1(r_ids, (uint32_t)(s * 4), A_SC1);
        sm.grp.slot_exp[s] = (uint16_t)(((unsigned)e < (unsigned)p.E) ? e : 0xffffu);
        if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm.grp.cnt[e], 1u);
      }
    }
    bar();

    // General M <= 48 group build (chunks in {0,1,2,3}, 3-ballot + popcll, 0 wave scan, 0 global ids reload!)
    const uint32_t n_active_waves = (uint32_t)(p.E >> 6);  // 6 (E=384) or 2 (E=128)
    if (tid < p.E) {
      const uint32_t cnt = sm.grp.cnt[tid];
      const unsigned long long bm1 = __ballot(cnt > 0u);
      const unsigned long long bm2 = __ballot(cnt > 16u);
      const unsigned long long bm3 = __ballot(cnt > 32u);
      const uint32_t wcnt = (uint32_t)__popcll(bm1) + (uint32_t)__popcll(bm2) + (uint32_t)__popcll(bm3);
      uint32_t woff = 0u;
      if (lane == 0) {
        const uint32_t prev = atomicAdd(&sm.grp.ng_done, (1u << 16) | wcnt);
        woff = prev & 0xffffu;
        if ((prev >> 16) == (n_active_waves - 1u)) {
          const int tot = (int)(woff + wcnt);
          __builtin_amdgcn_raw_buffer_store_b32(tot, rsrc(p.num_grps), 0u, 0, A_SC1);
          s_ng = tot;
        }
      }
      woff = __builtin_amdgcn_readfirstlane(woff);
      if (cnt > 0u) {
        const unsigned long long mask_lo = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
        const uint32_t g = woff + (uint32_t)__popcll(bm1 & mask_lo) + (uint32_t)__popcll(bm2 & mask_lo) + (uint32_t)__popcll(bm3 & mask_lo);
        sm.grp.off[tid] = g;
        const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt);
        const uint32_t chunks = (cnt + 15u) >> 4;
#pragma clang loop vectorize(disable) unroll(disable)
        for (uint32_t ch = 0u; ch < chunks; ch++) {
          const uint32_t rem = cnt - ch * 16u;
          __builtin_amdgcn_raw_buffer_store_b32(tid, r_ge, (uint32_t)((g + ch) * 4u), 0, A_SC1);
          __builtin_amdgcn_raw_buffer_store_b32((int)((rem < 16u) ? rem : 16u), r_gc, (uint32_t)((g + ch) * 4u), 0, A_SC1);
        }
      }
      sm.grp.cnt[tid] = 0u;
    }
    bar();
    {
      const int n_slots = p.M * p.topk;
      const auto r_gs = rsrc(p.grp_slots);
      if (tid < n_slots) {
        const uint32_t e = (uint32_t)sm.grp.slot_exp[tid];
        if (e < (uint32_t)p.E) {
          const uint32_t pos = atomicAdd(&sm.grp.cnt[e], 1u);
          const uint32_t g = sm.grp.off[e] + (pos >> 4);
          __builtin_amdgcn_raw_buffer_store_b32(tid, r_gs, (uint32_t)((g * 16u + (pos & 15u)) * 4u), 0, A_SC1);
        }
      }
    }
    // Wait for xq_eo WGs if not pre_quantized
    if (n_xq_wgs > 0 && tid == 0) {
      unsigned xdone = (unsigned)BLD1(rsrc(bank), PF_OFF_XQ_DONE * 4, A_SC1);
      for (int spin = 0; xdone < (unsigned)n_xq_wgs; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        __builtin_amdgcn_s_sleep(1);
        xdone = (unsigned)BLD1(rsrc(bank), PF_OFF_XQ_DONE * 4, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid < 8) {
      const uint32_t tag = (ep20 << 12) | ((uint32_t)s_ng & 0xfffu);
      __builtin_amdgcn_raw_buffer_store_b32((int)tag, rsrc(bank), (uint32_t)((PF_OFF_P1_STR + tid * 64) * 4), 0, A_SC1);
    }
  } else if (b == coord_wg + 1) {
    // Parallel obank zeroing at t=0 + PF_OFF_OBANK_RDY handshake!
    const auto r_obank = rsrc(p.pflags + (par ^ 1) * PF_BANK_STRIDE);
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_RTR_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_XQ_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_SH_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_RDY_CNT * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_FIN_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_MIX_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_GU_Q * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_DN_Q * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AMIX_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_ACONS_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AF_QN_DONE_Z * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AF_CLAIM_Z * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_DN_FIN_Z * 4), 0, A_SC1);
    }
    if (tid < DN_TILES_PER_GRP) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_COL_DONE + tid * 16) * 4), 0, A_SC1);
    }
    if (tid < 384) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_GU_DONE + tid * 8) * 4), 0, A_SC1);
    }
    if (tid < 128) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_WOA_SK + tid) * 4), 0, A_SC1);
    }
    if (tid < 8) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_WOA_CNT + tid * 16) * 4), 0, A_SC1);
    }
    if (tid < 16 * GU_TILES_PER_GRP) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_GU_PAIR + tid) * 4), 0, A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), 0, A_SC1);
    }
  }

  // All non-coordinator WGs poll XCD-striped P1_DONE (sleep immediately to avoid flooding MALL during Phase 1!)
  if (b != coord_wg) {
    if (tid == 0) {
      const uint32_t off = (uint32_t)((PF_OFF_P1_STR + (b & 7) * 64) * 4);
      uint32_t tag = (uint32_t)BLD1(rsrc(bank), off, A_SC1);
      for (int spin = 0; (tag >> 12) != ep20; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (b > coord_wg + 1) __builtin_amdgcn_s_sleep(1);
        else __builtin_amdgcn_s_sleep(1);
        tag = (uint32_t)BLD1(rsrc(bank), off, A_SC1);
      }
      s_ng = (int)(tag & 0xfffu);
    }
    bar();
  }
  inv_l1();
  const int ng = s_ng;

  // ==========================================================================
  // PHASE 2: ALL 608 WGs execute 512T GU (18 tiles/group) + Ready Queue!
  // ==========================================================================
  const int total_gu = ng * GU_TILES_PER_GRP;
  int gidx = b;
  while (gidx < total_gu) {
    const int g = gidx / GU_TILES_PER_GRP;
    const int n32 = gidx - g * GU_TILES_PER_GRP;
    run_gu_tile_512t<true>(p, g, n32, sm.gu.g, sm.gu.u);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      const unsigned done = atomicAdd(bank + PF_OFF_GU_DONE + g * 8, 1u) + 1u;
      if (done == (unsigned)GU_TILES_PER_GRP) {
        const unsigned slot = atomicAdd(bank + PF_OFF_RDY_CNT, 1u);
        const uint32_t rtag = (ep20 << 12) | ((uint32_t)g & 0xfffu);
        __builtin_amdgcn_raw_buffer_store_b32((int)rtag, rsrc(bank), (uint32_t)((PF_OFF_GU_RDY + slot * 8) * 4), 0, A_SC1);
      }
    }
    if (total_gu <= PERSISTENT_WGS) break;
    if (tid == 0) s_task = PERSISTENT_WGS + (int)atomicAdd(bank + PF_OFF_GU_Q, 1u);
    bar();
    gidx = s_task;
  }

  // ==========================================================================
  // PHASE 3 + 4: Reverse-Order CU-Balanced LDS-Staged DN + Shared Down + Column-Stripe TopK Reduce!
  // Total DN work = ng * 20 routed tiles + (has_sh ? 20 : 0) shared down tiles!
  // The LAST WG finishing column chunk nb256 (0..19) immediately reduces ALL M rows for cols [nb256*256..+255]!
  // ==========================================================================
  // CU-aware b_dn mapping (MiMo V19): idle WGs (b >= total_gu) grab b_dn = 0..n_idle-1 FIRST
  // so they immediately run Shared Down (g_ord == 0 when has_sh) + early ready DN tiles while GU finishes!
  int b_dn;
  if (total_gu < PERSISTENT_WGS) {
    const int n_idle = PERSISTENT_WGS - total_gu;
    if (b >= total_gu) {
      b_dn = b - total_gu;
    } else if (total_gu > 304 && total_gu <= 608) {
      const int n_col = total_gu - 304;
      if (b >= n_col && b < 304) b_dn = n_idle + (b - n_col);
      else if (b < n_col) b_dn = n_idle + (304 - n_col) + b;
      else b_dn = n_idle + 304 + (b - 304);
    } else {
      b_dn = n_idle + b;
    }
  } else {
    b_dn = (PERSISTENT_WGS - 1) - b;
  }
  const int total_dn = (ng + has_sh) * DN_TILES_PER_GRP;
  const unsigned col_target = (unsigned)(ng + has_sh);

  const bool dyn_dn = (total_dn > PERSISTENT_WGS);
  int didx = b_dn;
  while (didx < total_dn) {
    const int g_ord = didx / DN_TILES_PER_GRP;
    const int nb256 = didx - g_ord * DN_TILES_PER_GRP;  // 0..19

    if (!has_sh || g_ord > 0) {
      const int r_ord = g_ord - has_sh;
      // Poll ready queue slot r_ord
      if (tid == 0) {
        const uint32_t roff = (uint32_t)((PF_OFF_GU_RDY + r_ord * 8) * 4);
        uint32_t rtag = (uint32_t)BLD1(rsrc(bank), roff, A_SC1);
        for (int spin = 0; (rtag >> 12) != ep20; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          __builtin_amdgcn_s_sleep(1);
          rtag = (uint32_t)BLD1(rsrc(bank), roff, A_SC1);
        }
        s_g_cur = (int)(rtag & 0xfffu);
      }
      bar();
      run_dn_tile_512t<true, 0>(p, s_g_cur, nb256, tid, wave, lane, lane16, kg, sm.dn);
    } else {
      // Shared Expert Down Projection for 256 cols (nb256 * 16 .. +15 n16 tiles = 8 waves x 2 n16 tiles!)
      if (tid == 0) {
        unsigned sdone = (unsigned)BLD1(rsrc(bank), PF_OFF_SH_DONE * 4, A_SC1);
        for (int spin = 0; sdone < (unsigned)n_sh_wgs; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          __builtin_amdgcn_s_sleep(1);
          sdone = (unsigned)BLD1(rsrc(bank), PF_OFF_SH_DONE * 4, A_SC1);
        }
      }
      bar();
      inv_l1();
      const auto r_int = rsrc(p.sh_inter);
      const auto r_shd = rsrc(p.sh_down);
      // Wave w (0..7) owns 2 n16 tiles: n16_a = nb256*16 + w*2, n16_b = n16_a + 1 (same s_row = n16_a >> 1!)
      const int n16_a = nb256 * 16 + wave * 2;
      const int n16_b = n16_a + 1;
      const auto r_wa = rsrc(p.sh_w2_pack + (size_t)n16_a * NB_I128 * 2048);
      const auto r_wb = rsrc(p.sh_w2_pack + (size_t)n16_b * NB_I128 * 2048);
      const auto r_s2 = rsrc(p.sh_s2_pack + (size_t)(n16_a >> 1) * (NB_I128 * 4));
      for (int mt = 0; mt < nmt; mt++) {
        const int rc = min(mt * 16 + lane16, p.M - 1);
        v4f acc_a = {0,0,0,0}, acc_b = {0,0,0,0};
#pragma unroll 1
        for (int kb = 0; kb < NB_I128; kb++) {
          const int woff = kb * 2048 + lane * 16;
          const v4i wa0 = BLD(r_wa, woff, 2), wa1 = BLD(r_wa, woff + 1024, 2);
          const v4i wb0 = BLD(r_wb, woff, 2), wb1 = BLD(r_wb, woff + 1024, 2);
          const v4f ws = __builtin_bit_cast(v4f, BLD(r_s2, kb * 16, 0));
          const int ik = (rc * I_PAD + kb * 128 + kg * 8) * 2;
          const v4i y0 = BLD(r_int, ik + 0, A_SC1), y1 = BLD(r_int, ik + 64, A_SC1);
          const v4i y2 = BLD(r_int, ik + 128, A_SC1), y3 = BLD(r_int, ik + 192, A_SC1);
          v4f pa0 = mfma_bf16(lo_bf4(y0), unpack_fp8x4_bf16(wa0.x), (v4f){0,0,0,0});
          pa0 = mfma_bf16(hi_bf4(y0), unpack_fp8x4_bf16(wa0.y), pa0);
          v4f pa1 = mfma_bf16(lo_bf4(y1), unpack_fp8x4_bf16(wa0.z), (v4f){0,0,0,0});
          pa1 = mfma_bf16(hi_bf4(y1), unpack_fp8x4_bf16(wa0.w), pa1);
          v4f pa2 = mfma_bf16(lo_bf4(y2), unpack_fp8x4_bf16(wa1.x), (v4f){0,0,0,0});
          pa2 = mfma_bf16(hi_bf4(y2), unpack_fp8x4_bf16(wa1.y), pa2);
          v4f pa3 = mfma_bf16(lo_bf4(y3), unpack_fp8x4_bf16(wa1.z), (v4f){0,0,0,0});
          pa3 = mfma_bf16(hi_bf4(y3), unpack_fp8x4_bf16(wa1.w), pa3);
          acc_a += pa0 * ws[0] + pa1 * ws[1] + pa2 * ws[2] + pa3 * ws[3];

          v4f pb0 = mfma_bf16(lo_bf4(y0), unpack_fp8x4_bf16(wb0.x), (v4f){0,0,0,0});
          pb0 = mfma_bf16(hi_bf4(y0), unpack_fp8x4_bf16(wb0.y), pb0);
          v4f pb1 = mfma_bf16(lo_bf4(y1), unpack_fp8x4_bf16(wb0.z), (v4f){0,0,0,0});
          pb1 = mfma_bf16(hi_bf4(y1), unpack_fp8x4_bf16(wb0.w), pb1);
          v4f pb2 = mfma_bf16(lo_bf4(y2), unpack_fp8x4_bf16(wb1.x), (v4f){0,0,0,0});
          pb2 = mfma_bf16(hi_bf4(y2), unpack_fp8x4_bf16(wb1.y), pb2);
          v4f pb3 = mfma_bf16(lo_bf4(y3), unpack_fp8x4_bf16(wb1.z), (v4f){0,0,0,0});
          pb3 = mfma_bf16(hi_bf4(y3), unpack_fp8x4_bf16(wb1.w), pb3);
          acc_b += pb0 * ws[0] + pb1 * ws[1] + pb2 * ws[2] + pb3 * ws[3];
        }
        // Vectorized 32-bit paired BF16 stores for sh_down (halves memory transactions vs scalar b16!)
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = mt * 16 + kg * 4 + r;
          const uint32_t ha = f2bf(acc_a[r]);
          const uint32_t ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb = f2bf(acc_b[r]);
          const uint32_t hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
          if (row < p.M && (lane16 & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(
                ha | (ha_hi << 16), r_shd, (uint32_t)(((size_t)row * H + n16_a * 16 + lane16) * 2), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(
                hb | (hb_hi << 16), r_shd, (uint32_t)(((size_t)row * H + n16_b * 16 + lane16) * 2), 0, A_SC1);
          }
        }
      }
    }

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();

    // Column-stripe barrier for nb256: last finishing WG reduces ALL M rows on cols [nb256*256..+255]!
    if (tid == 0) {
      const unsigned cd = atomicAdd(bank + PF_OFF_COL_DONE + nb256 * 16, 1u) + 1u;
      s_col_last = (cd == col_target) ? 1 : 0;
    }
    bar();
    if (s_col_last) {
      // 256 cols = 32 x v4i (8 BF16 each)! 512 threads = 16 rows x 32 threads/row (1 pass for M<=16, 2 for M<=24).
      // p.ids was written in Phase 1 before inv_l1() -> read L1-cached (aux=0)!
      // Issue 3+3 parallel 128-bit MALL loads (overlaps latency with 0 VGPR spills!).
      const int col8 = tid & 31;      // 0..31 -> 8 BF16 cols = 16 bytes!
      for (int tok = tid >> 5; tok < p.M; tok += 16) {
        const auto r_dn = rsrc(p.down);
        const auto r_ids = rsrc(p.ids);
        const uint32_t col_byte = (uint32_t)((nb256 * 256 + col8 * 8) * 2);
        auto add_v4 = [](const v4i& v, float& a0, float& a1, float& a2, float& a3,
                         float& a4, float& a5, float& a6, float& a7) {
          a0 += bf2f((uint32_t)v[0] & 0xffffu); a1 += bf2f((uint32_t)v[0] >> 16);
          a2 += bf2f((uint32_t)v[1] & 0xffffu); a3 += bf2f((uint32_t)v[1] >> 16);
          a4 += bf2f((uint32_t)v[2] & 0xffffu); a5 += bf2f((uint32_t)v[2] >> 16);
          a6 += bf2f((uint32_t)v[3] & 0xffffu); a7 += bf2f((uint32_t)v[3] >> 16);
        };
        v4i sv = {0, 0, 0, 0};
        if (has_sh) {
          sv = BLD(rsrc(p.sh_down), (uint32_t)((size_t)tok * H * 2) + col_byte, A_SC1);
        }
        const int base_s = tok * p.topk;
        const v4i b0 = ((int)BLD1(r_ids, (uint32_t)((base_s + 0) * 4), 0) >= 0) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 0) * H * 2) + col_byte, A_SC1) : (v4i){0, 0, 0, 0};
        const v4i b1 = ((int)BLD1(r_ids, (uint32_t)((base_s + 1) * 4), 0) >= 0) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 1) * H * 2) + col_byte, A_SC1) : (v4i){0, 0, 0, 0};
        const v4i b2 = ((int)BLD1(r_ids, (uint32_t)((base_s + 2) * 4), 0) >= 0) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 2) * H * 2) + col_byte, A_SC1) : (v4i){0, 0, 0, 0};
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
        if (has_sh) add_v4(sv, s0, s1, s2, s3, s4, s5, s6, s7);
        add_v4(b0, s0, s1, s2, s3, s4, s5, s6, s7);
        add_v4(b1, s0, s1, s2, s3, s4, s5, s6, s7);
        add_v4(b2, s0, s1, s2, s3, s4, s5, s6, s7);
        if (p.topk == 6) {
          const v4i b3 = ((int)BLD1(r_ids, (uint32_t)((base_s + 3) * 4), 0) >= 0) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 3) * H * 2) + col_byte, A_SC1) : (v4i){0, 0, 0, 0};
          const v4i b4 = ((int)BLD1(r_ids, (uint32_t)((base_s + 4) * 4), 0) >= 0) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 4) * H * 2) + col_byte, A_SC1) : (v4i){0, 0, 0, 0};
          const v4i b5 = ((int)BLD1(r_ids, (uint32_t)((base_s + 5) * 4), 0) >= 0) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 5) * H * 2) + col_byte, A_SC1) : (v4i){0, 0, 0, 0};
          add_v4(b3, s0, s1, s2, s3, s4, s5, s6, s7);
          add_v4(b4, s0, s1, s2, s3, s4, s5, s6, s7);
          add_v4(b5, s0, s1, s2, s3, s4, s5, s6, s7);
        }
        const v4i outv = {
          (int)(f2bf(s0) | (f2bf(s1) << 16)),
          (int)(f2bf(s2) | (f2bf(s3) << 16)),
          (int)(f2bf(s4) | (f2bf(s5) << 16)),
          (int)(f2bf(s6) | (f2bf(s7) << 16)),
        };
        __builtin_amdgcn_raw_buffer_store_b128(outv, rsrc(p.out), (uint32_t)((size_t)tok * H * 2) + col_byte, 0, A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
    }
    if (!dyn_dn) break;
    if (tid == 0) s_task = PERSISTENT_WGS + (int)atomicAdd(bank + PF_OFF_DN_Q, 1u);
    bar();
    didx = s_task;
  }

  // Edge case: if total_dn == 0 (e.g. all valid_rows == 0 and !has_sh), WG coord_wg+1 zeros out.
  if (total_dn == 0 && b == coord_wg + 1) {
    for (int i = tid; i < p.M * H; i += 512) p.out[i] = 0u;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
  }
  bar();
  if (tid == 0) {
    if (__hip_atomic_fetch_add(p.ctl + 16, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)PERSISTENT_WGS) {
      unsigned obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
      for (int spin = 0; obr != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 256) __builtin_amdgcn_s_sleep(1);
        obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
      }
      __builtin_amdgcn_raw_buffer_store_b32(0, rsrc(p.ctl), 16 * 4, 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(p.ctl), 0, 0, A_SC1);
    }
  }
}

// ============================================================================
// Fused Persistent MoE + Parallel ffn_hc mix_stats/Sinkhorn + Direct xGMI AR + mHC Post/Combine/RMSNorm
// Grid: (608,), Block: 512 (2 WGs/CU on MI325X, 0 spills!)
// ============================================================================
__device__ __forceinline__ void run_mhc_mix_stats_512t(
    const uint16_t* residual,
    const uint16_t* hc_fn_bf16,
    const float* hc_scale,
    const float* hc_base,
    float* part_mix,
    float* part_sq,
    float* pre_out,
    float* post_buf,
    float* comb_buf,
    uint32_t* bank,
    int done_off,
    int rdy_off,
    unsigned epoch,
    int split,
    int M,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps,
    int tid,
    int wave,
    int lane,
    float s_red[8][2][16][16],
    float s_sq_red[8][16],
    int& s_is_last) {
  const int kg = lane >> 4;
  const int c  = lane & 15;
  const int k_start = split * 1024;
  const auto rx = rsrc(residual);
  const auto rw = rsrc(hc_fn_bf16 + (size_t)split * 32768);
  const auto r_psq = rsrc(part_sq);
  const auto r_pmix = rsrc(part_mix);
  const int kb0 = wave * 2;
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int m_rem = min(16, M - m0);
    const int row_c = m0 + c;
    const int rc = (row_c < M) ? row_c : 0;
    const int x_base = (rc * AR_HC_K + k_start + kb0 * 64 + kg * 8) * 2;
    v4f acc0 = {0.f, 0.f, 0.f, 0.f};
    v4f acc1 = {0.f, 0.f, 0.f, 0.f};
    float sq_c = 0.f;
#pragma nounroll
    for (int blk = 0; blk < 2; blk++) {
      const int kb = kb0 + blk;
      const v4i a0 = BLD(rx, x_base + blk * 128 + 0, 0);
      const v4i a1 = BLD(rx, x_base + blk * 128 + 64, 0);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float f0 = bf2f((uint32_t)a0[i] & 0xffffu);
        const float f1 = bf2f((uint32_t)a0[i] >> 16);
        const float f2 = bf2f((uint32_t)a1[i] & 0xffffu);
        const float f3 = bf2f((uint32_t)a1[i] >> 16);
        sq_c += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
      }
      const int w_off = kb * 2048 + lane * 16;
      const v4i w00 = BLD(rw, w_off + 0, 2);
      const v4i w01 = BLD(rw, w_off + 1024, 2);
      const v4i w10 = BLD(rw, w_off + 32768 + 0, 2);
      const v4i w11 = BLD(rw, w_off + 32768 + 1024, 2);
      acc0 = mfma_bf16(lo_bf4(a0), lo_bf4(w00), acc0);
      acc0 = mfma_bf16(hi_bf4(a0), hi_bf4(w00), acc0);
      acc0 = mfma_bf16(lo_bf4(a1), lo_bf4(w01), acc0);
      acc0 = mfma_bf16(hi_bf4(a1), hi_bf4(w01), acc0);
      acc1 = mfma_bf16(lo_bf4(a0), lo_bf4(w10), acc1);
      acc1 = mfma_bf16(hi_bf4(a0), hi_bf4(w10), acc1);
      acc1 = mfma_bf16(lo_bf4(a1), lo_bf4(w11), acc1);
      acc1 = mfma_bf16(hi_bf4(a1), hi_bf4(w11), acc1);
    }
    sq_c += __shfl_xor(sq_c, 16);
    sq_c += __shfl_xor(sq_c, 32);
    if (kg == 0) s_sq_red[wave][c] = sq_c;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      s_red[wave][0][kg * 4 + r][c] = acc0[r];
      s_red[wave][1][kg * 4 + r][c] = acc1[r];
    }
    bar();
    if (tid < m_rem * AR_HC_OUT) {
      const int r_loc = tid / AR_HC_OUT;
      const int hc_r  = tid - r_loc * AR_HC_OUT;
      const int n16_i = hc_r >> 4;
      const int c_loc = hc_r & 15;
      const float v = s_red[0][n16_i][r_loc][c_loc] + s_red[1][n16_i][r_loc][c_loc]
                    + s_red[2][n16_i][r_loc][c_loc] + s_red[3][n16_i][r_loc][c_loc]
                    + s_red[4][n16_i][r_loc][c_loc] + s_red[5][n16_i][r_loc][c_loc]
                    + s_red[6][n16_i][r_loc][c_loc] + s_red[7][n16_i][r_loc][c_loc];
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(v), r_pmix, (uint32_t)((((m0 + r_loc) * AR_HC_OUT + hc_r) * AR_MIX_SPLITS + split) * 4), 0, A_SC1);
    }
    if (tid < m_rem) {
      const float sq_tot = (s_sq_red[0][tid] + s_sq_red[1][tid]) + (s_sq_red[2][tid] + s_sq_red[3][tid])
                         + (s_sq_red[4][tid] + s_sq_red[5][tid]) + (s_sq_red[6][tid] + s_sq_red[7][tid]);
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(sq_tot), r_psq, (uint32_t)(((m0 + tid) * AR_MIX_SPLITS + split) * 4), 0, A_SC1);
    }
    if (m0 + 16 < M) bar();
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    const unsigned prev = atomicAdd(bank + done_off, 1u);
    s_is_last = (prev + 1u == (unsigned)AR_MIX_SPLITS) ? 1 : 0;
  }
  bar();
  if (!s_is_last) return;
  inv_l1();
  const auto r_hcscale = rsrc(hc_scale);
  const auto r_hcbase  = rsrc(hc_base);
  const float eps = hc_eps;
  const float sc0 = __int_as_float(BLD1(r_hcscale, 0u, 0));
  const float sc1 = __int_as_float(BLD1(r_hcscale, 4u, 0));
  const float sc2 = __int_as_float(BLD1(r_hcscale, 8u, 0));
  float* s_base = &s_red[0][0][0][0];  // 24 floats
  if (tid < AR_HC_OUT) s_base[tid] = __int_as_float(BLD1(r_hcbase, (uint32_t)(tid * 4), 0));
  float* s_inv  = &s_red[0][0][2][0];  // up to 48 floats
  float* s_rmix = &s_red[1][0][0][0];  // up to 48 * 24 = 1,152 floats (uses s_red[1..3])
  bar();
  const int r_loc0 = tid >> 4;
  const int l16    = tid & 15;
  for (int r_loc = r_loc0; r_loc < M; r_loc += 32) {
    float sq_acc = __int_as_float(BLD1(r_psq, (uint32_t)((r_loc * AR_MIX_SPLITS + l16) * 4), A_SC1));
    if (l16 + 16 < AR_MIX_SPLITS) {
      sq_acc += __int_as_float(BLD1(r_psq, (uint32_t)((r_loc * AR_MIX_SPLITS + l16 + 16) * 4), A_SC1));
    }
    sq_acc = dpp_sum16(sq_acc);
    if (l16 == 0) s_inv[r_loc] = rsqrtf(sq_acc / (float)AR_HC_K + rms_eps);
  }
  bar();
  const int total_items = M * AR_HC_OUT;
  for (int p_idx = tid; p_idx < total_items; p_idx += 512) {
    const int ml = p_idx / AR_HC_OUT;
    const int hr = p_idx - ml * AR_HC_OUT;
    const uint32_t base_off = (uint32_t)(((ml * AR_HC_OUT + hr) * AR_MIX_SPLITS) * 4);
    const v4i a0 = BLD(r_pmix, base_off + 0,  A_SC1);
    const v4i a1 = BLD(r_pmix, base_off + 16, A_SC1);
    const v4i a2 = BLD(r_pmix, base_off + 32, A_SC1);
    const v4i a3 = BLD(r_pmix, base_off + 48, A_SC1);
    const v4i a4 = BLD(r_pmix, base_off + 64, A_SC1);
    const float sum =
        __int_as_float(a0.x) + __int_as_float(a0.y) + __int_as_float(a0.z) + __int_as_float(a0.w)
      + __int_as_float(a1.x) + __int_as_float(a1.y) + __int_as_float(a1.z) + __int_as_float(a1.w)
      + __int_as_float(a2.x) + __int_as_float(a2.y) + __int_as_float(a2.z) + __int_as_float(a2.w)
      + __int_as_float(a3.x) + __int_as_float(a3.y) + __int_as_float(a3.z) + __int_as_float(a3.w)
      + __int_as_float(a4.x) + __int_as_float(a4.y) + __int_as_float(a4.z) + __int_as_float(a4.w);
    s_rmix[p_idx] = sum * s_inv[ml];
  }
  bar();
  for (int r_loc = r_loc0; r_loc < M; r_loc += 32) {
    const float* rm = &s_rmix[r_loc * AR_HC_OUT];
    if (l16 < 4) {
      const float x_pre = rm[l16] * sc0 + s_base[l16];
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(fast_rcpf(1.f + fast_expf(-x_pre)) + eps),
          rsrc(pre_out), (uint32_t)((r_loc * 4 + l16) * 4), 0, A_SC1);
      const float x_post = rm[4 + l16] * sc1 + s_base[4 + l16];
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(2.f * fast_rcpf(1.f + fast_expf(-x_post))),
          rsrc(post_buf), (uint32_t)((r_loc * 4 + l16) * 4), 0, A_SC1);
    }
    float v = rm[8 + l16] * sc2 + s_base[8 + l16];
    float rmax = dpp_max_xor1(v);
    rmax = dpp_max_xor2(rmax);
    v = fast_expf(v - rmax);
    float rsum = dpp_add_xor1(v);
    rsum = dpp_add_xor2(rsum);
    v = v * fast_rcpf(rsum) + eps;
    float csum = dpp_add_ror4(v);
    csum = dpp_add_ror8(csum);
    v *= fast_rcpf(csum + eps);
#pragma nounroll
    for (int it = 1; it < sinkhorn_iters; it++) {
      float rs = dpp_add_xor1(v);
      rs = dpp_add_xor2(rs);
      v *= fast_rcpf(rs + eps);
      float cs = dpp_add_ror4(v);
      cs = dpp_add_ror8(cs);
      v *= fast_rcpf(cs + eps);
    }
    __builtin_amdgcn_raw_buffer_store_b32(
        __float_as_int(v), rsrc(comb_buf), (uint32_t)((r_loc * 16 + l16) * 4), 0, A_SC1);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)(rdy_off * 4), 0, A_SC1);
  }
}

__device__ __forceinline__ void run_ffn_mix_stats_512t(
    const FusedArMhcParams& ap,
    uint32_t* bank,
    unsigned epoch,
    int split,
    int M,
    int tid,
    int wave,
    int lane,
    float s_red[8][2][16][16],
    float s_sq_red[8][16],
    int& s_is_last) {
  const int kg = lane >> 4;   // 0..3
  const int c  = lane & 15;   // 0..15
  const int k_start = split * 1024;
  const auto rx = rsrc(ap.residual);
  const auto rw = rsrc(ap.hc_fn_bf16 + (size_t)split * 32768);
  const auto r_psq = rsrc(ap.part_sq);
  const auto r_pmix = rsrc(ap.part_mix);

  // 8 waves split 16 k64-blocks: each wave does 2 k64-blocks (128 cols) -> 2x faster!
  const int kb0 = wave * 2;

  for (int m0 = 0; m0 < M; m0 += 16) {
    const int m_rem = min(16, M - m0);
    const int row_c = m0 + c;
    const int rc = (row_c < M) ? row_c : 0;
    const int x_base = (rc * AR_HC_K + k_start + kb0 * 64 + kg * 8) * 2;

    v4f acc0 = {0.f, 0.f, 0.f, 0.f};
    v4f acc1 = {0.f, 0.f, 0.f, 0.f};
    float sq_c = 0.f;

#pragma nounroll
    for (int blk = 0; blk < 2; blk++) {
      const int kb = kb0 + blk;
      const v4i a0 = BLD(rx, x_base + blk * 128 + 0, 0);
      const v4i a1 = BLD(rx, x_base + blk * 128 + 64, 0);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float f0 = bf2f((uint32_t)a0[i] & 0xffffu);
        const float f1 = bf2f((uint32_t)a0[i] >> 16);
        const float f2 = bf2f((uint32_t)a1[i] & 0xffffu);
        const float f3 = bf2f((uint32_t)a1[i] >> 16);
        sq_c += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
      }
      const int w_off = kb * 2048 + lane * 16;
      const v4i w00 = BLD(rw, w_off + 0, 2);
      const v4i w01 = BLD(rw, w_off + 1024, 2);
      const v4i w10 = BLD(rw, w_off + 32768 + 0, 2);
      const v4i w11 = BLD(rw, w_off + 32768 + 1024, 2);

      acc0 = mfma_bf16(lo_bf4(a0), lo_bf4(w00), acc0);
      acc0 = mfma_bf16(hi_bf4(a0), hi_bf4(w00), acc0);
      acc0 = mfma_bf16(lo_bf4(a1), lo_bf4(w01), acc0);
      acc0 = mfma_bf16(hi_bf4(a1), hi_bf4(w01), acc0);

      acc1 = mfma_bf16(lo_bf4(a0), lo_bf4(w10), acc1);
      acc1 = mfma_bf16(hi_bf4(a0), hi_bf4(w10), acc1);
      acc1 = mfma_bf16(lo_bf4(a1), lo_bf4(w11), acc1);
      acc1 = mfma_bf16(hi_bf4(a1), hi_bf4(w11), acc1);
    }

    sq_c += __shfl_xor(sq_c, 16);
    sq_c += __shfl_xor(sq_c, 32);
    if (kg == 0) s_sq_red[wave][c] = sq_c;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      s_red[wave][0][kg * 4 + r][c] = acc0[r];
      s_red[wave][1][kg * 4 + r][c] = acc1[r];
    }
    bar();

    if (tid < m_rem * AR_HC_OUT) {
      const int r_loc = tid / AR_HC_OUT;
      const int hc_r  = tid - r_loc * AR_HC_OUT;
      const int n16_i = hc_r >> 4;
      const int c_loc = hc_r & 15;
      const float v = s_red[0][n16_i][r_loc][c_loc] + s_red[1][n16_i][r_loc][c_loc]
                    + s_red[2][n16_i][r_loc][c_loc] + s_red[3][n16_i][r_loc][c_loc]
                    + s_red[4][n16_i][r_loc][c_loc] + s_red[5][n16_i][r_loc][c_loc]
                    + s_red[6][n16_i][r_loc][c_loc] + s_red[7][n16_i][r_loc][c_loc];
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(v), r_pmix, (uint32_t)((((m0 + r_loc) * AR_HC_OUT + hc_r) * AR_MIX_SPLITS + split) * 4), 0, A_SC1);
    }
    if (tid < m_rem) {
      const float sq_tot = (s_sq_red[0][tid] + s_sq_red[1][tid]) + (s_sq_red[2][tid] + s_sq_red[3][tid])
                         + (s_sq_red[4][tid] + s_sq_red[5][tid]) + (s_sq_red[6][tid] + s_sq_red[7][tid]);
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(sq_tot), r_psq, (uint32_t)(((m0 + tid) * AR_MIX_SPLITS + split) * 4), 0, A_SC1);
    }
    if (m0 + 16 < M) bar();
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  if (tid == 0) {
    const unsigned prev = atomicAdd(bank + PF_OFF_MIX_DONE, 1u);
    s_is_last = (prev + 1u == (unsigned)AR_MIX_SPLITS) ? 1 : 0;
  }
  bar();
  if (!s_is_last) return;

  // Last split WG runs 0-waitcnt DPP + rcpf Sinkhorn for ALL M rows (M <= 48, strided by 32!)
  inv_l1();
  const float eps = ap.hc_eps;
  const float sc0 = ap.hc_scale[0];
  const float sc1 = ap.hc_scale[1];
  const float sc2 = ap.hc_scale[2];
  float* s_base = &s_red[0][0][0][0];  // 24 floats
  if (tid < AR_HC_OUT) s_base[tid] = ap.hc_base[tid];
  float* s_inv  = &s_red[0][0][2][0];  // up to 48 floats
  float* s_rmix = &s_red[1][0][0][0];  // up to 48 * 24 = 1,152 floats (uses s_red[1..3])
  bar();

  const int r_loc0 = tid >> 4;   // 0..31
  const int l16    = tid & 15;   // 0..15
  for (int r_loc = r_loc0; r_loc < M; r_loc += 32) {
    float sq_acc = __int_as_float(BLD1(r_psq, (uint32_t)((r_loc * AR_MIX_SPLITS + l16) * 4), A_SC1));
    if (l16 + 16 < AR_MIX_SPLITS) {
      sq_acc += __int_as_float(BLD1(r_psq, (uint32_t)((r_loc * AR_MIX_SPLITS + l16 + 16) * 4), A_SC1));
    }
    sq_acc = dpp_sum16(sq_acc);
    if (l16 == 0) s_inv[r_loc] = rsqrtf(sq_acc / (float)AR_HC_K + ap.rms_eps);
  }
  bar();

  const int total_items = M * AR_HC_OUT;
  for (int p_idx = tid; p_idx < total_items; p_idx += 512) {
    const int ml = p_idx / AR_HC_OUT;
    const int hr = p_idx - ml * AR_HC_OUT;
    const uint32_t base_off = (uint32_t)(((ml * AR_HC_OUT + hr) * AR_MIX_SPLITS) * 4);
    const v4i a0 = BLD(r_pmix, base_off + 0,  A_SC1);
    const v4i a1 = BLD(r_pmix, base_off + 16, A_SC1);
    const v4i a2 = BLD(r_pmix, base_off + 32, A_SC1);
    const v4i a3 = BLD(r_pmix, base_off + 48, A_SC1);
    const v4i a4 = BLD(r_pmix, base_off + 64, A_SC1);
    const float sum =
        __int_as_float(a0.x) + __int_as_float(a0.y) + __int_as_float(a0.z) + __int_as_float(a0.w)
      + __int_as_float(a1.x) + __int_as_float(a1.y) + __int_as_float(a1.z) + __int_as_float(a1.w)
      + __int_as_float(a2.x) + __int_as_float(a2.y) + __int_as_float(a2.z) + __int_as_float(a2.w)
      + __int_as_float(a3.x) + __int_as_float(a3.y) + __int_as_float(a3.z) + __int_as_float(a3.w)
      + __int_as_float(a4.x) + __int_as_float(a4.y) + __int_as_float(a4.z) + __int_as_float(a4.w);
    s_rmix[p_idx] = sum * s_inv[ml];
  }
  bar();

  for (int r_loc = r_loc0; r_loc < M; r_loc += 32) {
    const float* rm = &s_rmix[r_loc * AR_HC_OUT];
    if (l16 < 4) {
      const float x_pre = rm[l16] * sc0 + s_base[l16];
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(fast_rcpf(1.f + fast_expf(-x_pre)) + eps),
          rsrc(ap.pre_out), (uint32_t)((r_loc * 4 + l16) * 4), 0, A_SC1);
      const float x_post = rm[4 + l16] * sc1 + s_base[4 + l16];
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(2.f * fast_rcpf(1.f + fast_expf(-x_post))),
          rsrc(ap.post_buf), (uint32_t)((r_loc * 4 + l16) * 4), 0, A_SC1);
    }
    float v = rm[8 + l16] * sc2 + s_base[8 + l16];
    float rmax = dpp_max_xor1(v);
    rmax = dpp_max_xor2(rmax);
    v = fast_expf(v - rmax);
    float rsum = dpp_add_xor1(v);
    rsum = dpp_add_xor2(rsum);
    v = v * fast_rcpf(rsum) + eps;

    float csum = dpp_add_ror4(v);
    csum = dpp_add_ror8(csum);
    v *= fast_rcpf(csum + eps);

#pragma nounroll
    for (int it = 1; it < ap.sinkhorn_iters; it++) {
      float rs = dpp_add_xor1(v);
      rs = dpp_add_xor2(rs);
      v *= fast_rcpf(rs + eps);
      float cs = dpp_add_ror4(v);
      cs = dpp_add_ror8(cs);
      v *= fast_rcpf(cs + eps);
    }
    __builtin_amdgcn_raw_buffer_store_b32(
        __float_as_int(v), rsrc(ap.comb_buf), (uint32_t)((r_loc * 16 + l16) * 4), 0, A_SC1);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)(PF_OFF_MIX_RDY * 4), 0, A_SC1);
  }
}

// A 256-column tile is ready for a row as soon as its selected experts (and
// shared expert) are done. Epoch tags need no inter-launch clearing.
constexpr int DN_SHARED_SLOT = 16 * MAX_TOPK;
constexpr int DN_SLOT_STRIDE = DN_SHARED_SLOT + 1;
constexpr int PF_OFF_DN_SLOT = PF_BANK_STRIDE - DN_TILES_PER_GRP * DN_SLOT_STRIDE;

__device__ __forceinline__ void publish_dn_slots(
    const GroupedParams& p, uint32_t* bank, unsigned epoch, int col, bool shared,
    bool two_cols, const int& s_group, int tid) {
  if (tid >= 16) return;
  int slot = DN_SHARED_SLOT;
  if (shared) {
    if (tid != 0) return;
  } else {
    const int g = __builtin_amdgcn_readfirstlane(s_group);
    const int cnt = __builtin_amdgcn_readfirstlane(BLD1(rsrc(p.grp_cnt), g * 4, 0));
    if (tid >= cnt) return;
    slot = BLD1(rsrc(p.grp_slots), (g * 16 + tid) * 4, 0);
  }
  const auto flags = rsrc(bank + PF_OFF_DN_SLOT);
  const uint32_t off = (col * DN_SLOT_STRIDE + slot) * 4;
  __builtin_amdgcn_raw_buffer_store_b32((int)epoch, flags, off, 0, A_SC1);
  if (!shared && two_cols)
    __builtin_amdgcn_raw_buffer_store_b32((int)epoch, flags, off + DN_SLOT_STRIDE * 4, 0, A_SC1);
}

__device__ __forceinline__ void wait_dn_slots(
    uint32_t* bank, unsigned epoch, int stripe, int base, int id_ok, int topk, bool shared, int lane) {
  // Two 256-column tiles per stripe; the first two octets poll one dependency per lane.
  const int k = lane & 7;
  if (lane >= 16 || !((k < topk && (id_ok & (1 << k))) || (k == MAX_TOPK && shared))) return;
  const int slot = k == MAX_TOPK ? DN_SHARED_SLOT : base + k;
  const auto flags = rsrc(bank + PF_OFF_DN_SLOT);
  const uint32_t off = ((stripe * 2 + (lane >> 3)) * DN_SLOT_STRIDE + slot) * 4;
  for (int spin = 0; (unsigned)BLD1(flags, off, A_SC1) != epoch; ++spin) {
    if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
    if (spin >= 32) __builtin_amdgcn_s_sleep(1);
  }
}

__device__ __forceinline__ void run_phase4_5stripe_512t(
    const GroupedParams& p,
    const FusedArMhcParams& ap,
    uint32_t* bank,
    unsigned epoch,
    int par,
    int p4_id,
    int n_p4,
    int rows_per_wg,
    int has_sh,
    int total_dn,
    unsigned col_target,
    bool slot_ready,
    float* s_scratch) {
  constexpr int N_S5 = 5;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int active_waves = rows_per_wg * 2;
  const int rg = p4_id / N_S5;
  const int st5 = p4_id - rg * N_S5;
  const int r_in_wg = wave >> 1;
  const int w_in_row = wave & 1;
  const int tok = rg * rows_per_wg + r_in_wg;
  const int s10 = st5 * 2 + w_in_row;
  const bool active = (wave < active_waves && tok < p.M);
  // s_scratch holds [s_wss[2][2] (4 floats) | s_inv[2] (2 floats)] inside existing s_sq_red[0] (16 floats)!
  float* s_wss = s_scratch;
  float* s_inv = s_scratch + 4;

  const bool do_ar = (ap.skip_ar == 0 && ap.tp > 1);
  float c_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  v4i gw_cached = {0, 0, 0, 0};
  uint32_t col_byte = 0u;

  if (active) {
    col_byte = (uint32_t)((s10 * 512 + lane * 8) * 2);
    const auto r_res_in = rsrc(ap.residual);
    const v4i r0 = BLD(r_res_in, (uint32_t)(((size_t)tok * 4 + 0) * H * 2) + col_byte, 0);
    const v4i r1 = BLD(r_res_in, (uint32_t)(((size_t)tok * 4 + 1) * H * 2) + col_byte, 0);
    const v4i r2 = BLD(r_res_in, (uint32_t)(((size_t)tok * 4 + 2) * H * 2) + col_byte, 0);
    const v4i r3 = BLD(r_res_in, (uint32_t)(((size_t)tok * 4 + 3) * H * 2) + col_byte, 0);
    if (ap.do_combine_norm) gw_cached = BLD(rsrc(ap.norm_weight), col_byte, 0);

    const int base_s = tok * p.topk;
    const auto r_ids = rsrc(p.ids);
    bool all_valid = true;
    if (p.valid_rows != nullptr) {
      const int vr0 = p.valid_rows[0];
      if (vr0 >= 0) {
        all_valid = (tok < vr0);
      } else {
        const uint64_t mask = (uint64_t)(uint32_t)p.valid_rows[1] | ((uint64_t)(uint32_t)p.valid_rows[2] << 32);
        all_valid = (((mask >> tok) & 1ull) != 0ull);
      }
    }
    int id_ok = 0x3f;
    if (!all_valid) {
      id_ok = 0;
#pragma unroll
      for (int k = 0; k < 6; k++) {
        if (k < p.topk && (int)BLD1(r_ids, (uint32_t)((base_s + k) * 4), 0) >= 0) id_ok |= (1 << k);
      }
    }
    if (lane == 0) {
      unsigned mrdy = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_MIX_RDY * 4), A_SC1);
      for (int spin = 0; mrdy != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 4) __builtin_amdgcn_s_sleep(2);
        mrdy = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_MIX_RDY * 4), A_SC1);
      }
    }
    if (slot_ready) {
      wait_dn_slots(bank, epoch, s10, base_s, id_ok, p.topk, has_sh, lane);
    } else if (lane < 2 && total_dn > 0) {
      const int c_chk = s10 * 2 + lane;
      unsigned cd = (unsigned)BLD1(rsrc(bank), (uint32_t)((PF_OFF_COL_DONE + c_chk * 16) * 4), A_SC1);
      for (int spin = 0; cd < col_target; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 4) __builtin_amdgcn_s_sleep(2);
        cd = (unsigned)BLD1(rsrc(bank), (uint32_t)((PF_OFF_COL_DONE + c_chk * 16) * 4), A_SC1);
      }
    }
    __builtin_amdgcn_wave_barrier();
    inv_l1();

    const auto r_comb = rsrc(ap.comb_buf);
    const v4f pv_v  = __builtin_bit_cast(v4f, BLD(rsrc(ap.post_buf), (uint32_t)(tok * 16), 0));
    const v4f prv_v = ap.do_combine_norm ? __builtin_bit_cast(v4f, BLD(rsrc(ap.pre_out), (uint32_t)(tok * 16), 0)) : (v4f){0,0,0,0};
    const v4f c0_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((tok * 16 + 0) * 4), 0));
    const v4f c1_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((tok * 16 + 4) * 4), 0));
    const v4f c2_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((tok * 16 + 8) * 4), 0));
    const v4f c3_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((tok * 16 + 12) * 4), 0));

    const auto r_dn = rsrc(p.down);
    const auto r_shd = has_sh ? rsrc(p.sh_down) : r_dn;
    const v4i sv = has_sh ? BLD(r_shd, (uint32_t)((size_t)tok * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    const v4i b0 = (id_ok & 1) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 0) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    const v4i b1 = (id_ok & 2) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 1) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    const v4i b2 = (id_ok & 4) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 2) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    v4i b3 = {0,0,0,0}, b4 = {0,0,0,0}, b5 = {0,0,0,0};
    if (p.topk == 6) {
      b3 = (id_ok & 8)  ? BLD(r_dn, (uint32_t)((size_t)(base_s + 3) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
      b4 = (id_ok & 16) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 4) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
      b5 = (id_ok & 32) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 5) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    }
    auto add_v4 = [](const v4i& v, float& a0, float& a1, float& a2, float& a3,
                     float& a4, float& a5, float& a6, float& a7) {
      a0 += bf2f((uint32_t)v[0] & 0xffffu); a1 += bf2f((uint32_t)v[0] >> 16);
      a2 += bf2f((uint32_t)v[1] & 0xffffu); a3 += bf2f((uint32_t)v[1] >> 16);
      a4 += bf2f((uint32_t)v[2] & 0xffffu); a5 += bf2f((uint32_t)v[2] >> 16);
      a6 += bf2f((uint32_t)v[3] & 0xffffu); a7 += bf2f((uint32_t)v[3] >> 16);
    };
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
    if (has_sh) add_v4(sv, s0, s1, s2, s3, s4, s5, s6, s7);
    add_v4(b0, s0, s1, s2, s3, s4, s5, s6, s7);
    add_v4(b1, s0, s1, s2, s3, s4, s5, s6, s7);
    add_v4(b2, s0, s1, s2, s3, s4, s5, s6, s7);
    if (p.topk == 6) {
      add_v4(b3, s0, s1, s2, s3, s4, s5, s6, s7);
      add_v4(b4, s0, s1, s2, s3, s4, s5, s6, s7);
      add_v4(b5, s0, s1, s2, s3, s4, s5, s6, s7);
    }
    v4i y_v = {
      (int)(f2bf(s0) | (f2bf(s1) << 16)), (int)(f2bf(s2) | (f2bf(s3) << 16)),
      (int)(f2bf(s4) | (f2bf(s5) << 16)), (int)(f2bf(s6) | (f2bf(s7) << 16)),
    };
    if (do_ar) {
      // Zero-self-IPC AR2: local y_v stays in VGPRs! Send ONLY to remote peers (peer != ap.rank)!
      const int ipc_slot = (int)((epoch * 2u + 1u) & (unsigned)AR_IPC_SLOT_MASK);
      const uint32_t dst_off = (uint32_t)(ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + (size_t)tok * H * 2) + col_byte;
#pragma nounroll
      for (int peer = 0; peer < ap.tp; peer++) {
        if (peer != ap.rank) {
          __builtin_amdgcn_raw_buffer_store_b128(y_v, rsrc(ap.ipc[peer]), dst_off, 0, A_SYS);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const uint32_t flg_off = (uint32_t)(ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + AR_FLAG_OFF + (tok * AR_P4_STRIPES + s10) * 64);
#pragma nounroll
        for (int peer = 0; peer < ap.tp; peer++) {
          if (peer != ap.rank) {
            __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(ap.ipc[peer]), flg_off, 0, A_SYS);
          }
        }
      }
      if (lane < ap.tp && lane != ap.rank) {
        const uint32_t flg_off = (uint32_t)(ipc_slot * AR_SLOT_BYTES + lane * AR_PEER_STRIDE + AR_FLAG_OFF + (tok * AR_P4_STRIPES + s10) * 64);
        const auto r_loc = rsrc(ap.ipc[ap.rank]);
        unsigned tag = (unsigned)BLD1(r_loc, flg_off, A_SYS);
        for (int spin = 0; tag != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 16) __builtin_amdgcn_s_sleep(1);
          tag = (unsigned)BLD1(r_loc, flg_off, A_SYS);
        }
      }
      __builtin_amdgcn_wave_barrier();
      const auto r_loc = rsrc(ap.ipc[ap.rank]);
      const uint32_t base_off = (uint32_t)(ipc_slot * AR_SLOT_BYTES + (size_t)tok * H * 2) + col_byte;
      float yf[8] = {0,0,0,0,0,0,0,0};
      v4i pv_ar[TP_DEG];
#pragma unroll
      for (int si = 0; si < TP_DEG; si++) {
        pv_ar[si] = (si < ap.tp) ? ((si == ap.rank) ? y_v : BLD(r_loc, base_off + (uint32_t)si * AR_PEER_STRIDE, A_SYS)) : (v4i){0,0,0,0};
      }
#pragma unroll
      for (int si = 0; si < TP_DEG; si++) {
        if (si < ap.tp) add_v4(pv_ar[si], yf[0], yf[1], yf[2], yf[3], yf[4], yf[5], yf[6], yf[7]);
      }
      y_v = {
        (int)(f2bf(yf[0]) | (f2bf(yf[1]) << 16)), (int)(f2bf(yf[2]) | (f2bf(yf[3]) << 16)),
        (int)(f2bf(yf[4]) | (f2bf(yf[5]) << 16)), (int)(f2bf(yf[6]) | (f2bf(yf[7]) << 16)),
      };
    }
    const auto r_res_out = rsrc(ap.res_out);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float pv = pv_v[i], prv = prv_v[i];
      const float cv0 = c0_v[i], cv1 = c1_v[i], cv2 = c2_v[i], cv3 = c3_v[i];
      v4i out_r;
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const uint32_t yw = (uint32_t)y_v[w];
        const float v0 = pv * bf2f(yw & 0xffffu) + cv0 * bf2f((uint32_t)r0[w] & 0xffffu) + cv1 * bf2f((uint32_t)r1[w] & 0xffffu) + cv2 * bf2f((uint32_t)r2[w] & 0xffffu) + cv3 * bf2f((uint32_t)r3[w] & 0xffffu);
        const float v1 = pv * bf2f(yw >> 16) + cv0 * bf2f((uint32_t)r0[w] >> 16) + cv1 * bf2f((uint32_t)r1[w] >> 16) + cv2 * bf2f((uint32_t)r2[w] >> 16) + cv3 * bf2f((uint32_t)r3[w] >> 16);
        const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
        out_r[w] = (int)(b0 | (b1 << 16));
        if (ap.do_combine_norm) { c_acc[2 * w] += prv * bf2f(b0); c_acc[2 * w + 1] += prv * bf2f(b1); }
      }
      __builtin_amdgcn_raw_buffer_store_b128(out_r, r_res_out, (uint32_t)(((size_t)tok * 4 + i) * H * 2) + col_byte, 0, A_SC1);
    }
    if (ap.do_combine_norm) {
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) { c_acc[k] = bf2f(f2bf(c_acc[k])); ss += c_acc[k] * c_acc[k]; }
      ss = wave_sum64(ss);
      if (lane == 0) s_wss[r_in_wg * 2 + w_in_row] = ss;
    }
  }
  bar();
  if (ap.do_combine_norm) {
    const auto r_ssb = rsrc(ap.ss_buf), r_sst = rsrc(ap.ss_tag);
    if (active && w_in_row == 0) {
      const int ss_row_off = (par * AR_MAX_ROWS + tok) * AR_P4_STRIPES;
      if (lane == 0) {
        const float st_ss = s_wss[r_in_wg * 2 + 0] + s_wss[r_in_wg * 2 + 1];
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(st_ss), r_ssb, (uint32_t)((ss_row_off + st5) * 4), 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_sst, (uint32_t)((ss_row_off + st5) * 64), 0, A_SC1);
      }
      __builtin_amdgcn_wave_barrier();
      float stripe_ss = 0.f;
      if (lane < N_S5) {
        unsigned tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + lane) * 64), A_SC1);
        for (int spin = 0; tag != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 16) __builtin_amdgcn_s_sleep(1);
          tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + lane) * 64), A_SC1);
        }
        stripe_ss = __int_as_float(BLD1(r_ssb, (uint32_t)((ss_row_off + lane) * 4), A_SC1));
      }
      const float tot = wave_sum64(stripe_ss);
      if (lane == 0) s_inv[r_in_wg] = rsqrtf(tot / (float)H + ap.norm_eps);
    }
    bar();
    if (active) {
      const float inv_rms = s_inv[r_in_wg];
      v4i n_out;
#pragma unroll
      for (int w = 0; w < 4; w++) {
        n_out[w] = (int)(f2bf(c_acc[2 * w] * inv_rms * bf2f((uint32_t)gw_cached[w] & 0xffffu))
                       | (f2bf(c_acc[2 * w + 1] * inv_rms * bf2f((uint32_t)gw_cached[w] >> 16)) << 16));
      }
      __builtin_amdgcn_raw_buffer_store_b128(n_out, rsrc(ap.norm_out), (uint32_t)((size_t)tok * H * 2) + col_byte, 0, A_SC1);
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
}
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 8)))
dsv41_moe_persistent_ar_mhc_kernel(GroupedParams p_arg, FusedArMhcParams ap_arg) {
  __shared__ PersistentMoeShared sm;
  __shared__ GroupedParams sp;
  __shared__ FusedArMhcParams sap;
  __shared__ unsigned s_epoch;
  __shared__ int s_ng;
  __shared__ int s_g_cur;
  __shared__ int s_task;
  __shared__ int s_col_last;
  __shared__ float s_sq_red[8][16];
  __shared__ int s_is_last;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int b = blockIdx.x;

  {
    const uint32_t t0 = threadIdx.x;
    if (t0 < (uint32_t)(sizeof(GroupedParams) / 4)) {
      reinterpret_cast<uint32_t*>(&sp)[t0] = reinterpret_cast<const uint32_t*>(&p_arg)[t0];
    }
    if (t0 < (uint32_t)(sizeof(FusedArMhcParams) / 4)) {
      reinterpret_cast<uint32_t*>(&sap)[t0] = reinterpret_cast<const uint32_t*>(&ap_arg)[t0];
    }
    if (t0 == 0u) s_epoch = (unsigned)BLD1(rsrc(p_arg.ctl), 0, A_SC1);
  }
  bar();
  const GroupedParams& p = sp;
  const FusedArMhcParams& ap = sap;
  const unsigned epoch = __builtin_amdgcn_readfirstlane(s_epoch);
  // Non-zero 20-bit epoch tag in [1..0xfffff]: avoids permanent (tag >> 12) != epoch deadlock at epoch == 1<<20.
  const unsigned ep20 = (epoch % 0xfffffu) + 1u;
  const int par = (int)(epoch & 1u);
  uint32_t* bank = p_arg.pflags + par * PF_BANK_STRIDE;
  const int M_u       = __builtin_amdgcn_readfirstlane(p.M);
  const int E_u       = __builtin_amdgcn_readfirstlane(p.E);
  const int nmt       = (M_u + 15) >> 4;
  // UNIFIED SK=10 MULTI-MT ROUTER FOR ALL M <= 48 (240 WGs for E=384, loads router_w ONCE for all nmt=1..3 M-tiles!)
  constexpr int RTR_SK10 = 10;
  const int n_rtr_wgs = __builtin_amdgcn_readfirstlane(p.with_router) ? ((E_u / 16) * RTR_SK10) : 0;
  const int n_xq_wgs  = __builtin_amdgcn_readfirstlane(p.pre_quantized) ? 0 : M_u;
  const int has_sh    = (__builtin_amdgcn_readfirstlane(p.add_shared) && p.sh_w13_pack != nullptr && p.sh_w2_pack != nullptr) ? 1 : 0;
  const int n_sh_wgs  = has_sh ? (I / 16) : 0;  // 36 WGs for ALL M<=48 (reuses sh_w13_pack in L2/regs, fits < 304 CUs!)
  const int coord_wg  = n_rtr_wgs + n_xq_wgs + n_sh_wgs;        // <= 240 + 48 + 36 = 324!
  const int mix_wg0   = coord_wg + 2;                           // <= 346 << 608!
  // ==========================================================================
  // PHASE 1: Unified SK=10 Multi-MT Router GEMM + Quant X + Shared GU + Coord + Multi-WG TopK + obank + mix_stats!
  // ==========================================================================
  if (b < n_rtr_wgs) {
    const int nt = b / 10;
    const int split = b - nt * 10;
    const int expert = nt * 16 + lane16;
    const int k0 = split * 512 + wave * 64 + kg * 8;
    const auto rx = rsrc(p.x), rw = rsrc(p.router_w);
    const v4i wv0 = BLD(rw, (expert * H + k0) * 2, 2);
    const v4i wv1 = BLD(rw, (expert * H + k0 + 32) * 2, 2);
    const v4s wb0 = lo_bf4(wv0), wb1 = hi_bf4(wv0);
    const v4s wb2 = lo_bf4(wv1), wb3 = hi_bf4(wv1);
#pragma nounroll
    for (int mt = 0; mt < nmt; mt++) {
      if (mt > 0) bar();
      const int row = min(mt * 16 + lane16, p.M - 1);
      const v4i av0 = BLD(rx, (row * H + k0) * 2, 0);
      const v4i av1 = BLD(rx, (row * H + k0 + 32) * 2, 0);
      v4f sum = mfma_bf16(lo_bf4(av0), wb0, (v4f){0.f, 0.f, 0.f, 0.f});
      sum = mfma_bf16(hi_bf4(av0), wb1, sum);
      sum = mfma_bf16(lo_bf4(av1), wb2, sum);
      sum = mfma_bf16(hi_bf4(av1), wb3, sum);
#pragma unroll
      for (int r = 0; r < 4; r++) sm.rtr.red[wave][kg * 4 + r][lane16] = sum[r];
      bar();
      if (tid < 256) {
        const int r16 = tid >> 4, c16 = tid & 15;
        const int outrow = mt * 16 + r16;
        if (outrow < p.M) {
          float val = (sm.rtr.red[0][r16][c16] + sm.rtr.red[1][r16][c16] + sm.rtr.red[2][r16][c16] + sm.rtr.red[3][r16][c16])
                    + (sm.rtr.red[4][r16][c16] + sm.rtr.red[5][r16][c16] + sm.rtr.red[6][r16][c16] + sm.rtr.red[7][r16][c16]);
          __builtin_amdgcn_raw_buffer_store_b32(
              __float_as_int(val), rsrc(p.router_part),
              (uint32_t)((((size_t)outrow * 10u + (size_t)split) * (size_t)p.E + (size_t)(nt * 16 + c16)) * 4u), 0, A_SC1);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)((PF_OFF_RTR_FLAGS + b) * 4), 0, A_SC1);
  } else if (b < n_rtr_wgs + n_xq_wgs) {
    const int row = b - n_rtr_wgs;
    const int kb = lane >> 4, l16 = lane & 15, kg_q = l16 >> 2, sub = l16 & 3;
    const auto rxq = rsrc(p.xq_eo);
    const auto rxs = rsrc(p.xs_eo);
#pragma unroll
    for (int bi = 0; bi < 5; bi++) {
      const int k128 = wave * 5 + bi;
      const uint32_t raw = *reinterpret_cast<const uint32_t*>(p.x + (size_t)row * H + k128 * 128 + kb * 32 + l16 * 2);
      const float f0 = bf2f(raw & 0xffffu), f1 = bf2f(raw >> 16);
      float am = fmaxf(fabsf(f0), fabsf(f1));
      am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2));
      am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
      am = fmaxf(am, __shfl_xor(am, 16)); am = fmaxf(am, __shfl_xor(am, 32));
      const float sc = fmaxf(am, 1e-10f) / 240.f;
      const float inv = 1.f / sc;
      if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rxs, (uint32_t)(((size_t)row * NB_H128 + k128) * 4), 0, A_SC1);
      const uint32_t qp = __builtin_amdgcn_cvt_pk_fp8_f32(f0 * inv, f1 * inv, 0, false);
      uint32_t ev4 = (qp & 0xffu) << (sub * 8), od4 = ((qp >> 8) & 0xffu) << (sub * 8);
      ev4 |= __shfl_xor(ev4, 1); ev4 |= __shfl_xor(ev4, 2);
      od4 |= __shfl_xor(od4, 1); od4 |= __shfl_xor(od4, 2);
      if (sub == 0) {
        const size_t base = ((size_t)row * NB_H128 + k128) * 32 + (kg_q * 4 + kb) * 2;
        __builtin_amdgcn_raw_buffer_store_b64((v2u){ev4, od4}, rxq, (uint32_t)(base * 4), 0, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) atomicAdd(bank + PF_OFF_XQ_DONE, 1u);
  } else if (b < n_rtr_wgs + n_xq_wgs + n_sh_wgs) {
    constexpr int NG = I / 16;
    const int n16 = b - (n_rtr_wgs + n_xq_wgs);
    const int g_n16 = n16, u_n16 = NG + n16;
    const auto r_wg = rsrc(p.sh_w13_pack + (size_t)g_n16 * NB_H128 * 2048);
    const auto r_wu = rsrc(p.sh_w13_pack + (size_t)u_n16 * NB_H128 * 2048);
    const auto r_sg = rsrc(p.sh_s13_pack + (size_t)(g_n16 >> 1) * (NB_H128 * 4));
    const auto r_su = rsrc(p.sh_s13_pack + (size_t)(u_n16 >> 1) * (NB_H128 * 4));
    const auto r_x  = rsrc(p.x);
#pragma nounroll
    for (int sh_mt = 0; sh_mt < nmt; sh_mt++) {
      if (sh_mt > 0) bar();
      const int rc = min(sh_mt * 16 + lane16, p.M - 1);
      const int x_base = (rc * H + kg * 8) * 2;
      v4f acc_g = {0,0,0,0}, acc_u = {0,0,0,0};
#pragma unroll 1
      for (int i = 0; i < 5; i++) {
        const int kb = wave * 5 + i;
        const int woff = kb * 2048 + lane * 16;
        const v4i wg0 = BLD(r_wg, woff, A_W), wg1 = BLD(r_wg, woff + 1024, A_W);
        const v4i wu0 = BLD(r_wu, woff, A_W), wu1 = BLD(r_wu, woff + 1024, A_W);
        const v4f wsg = __builtin_bit_cast(v4f, BLD(r_sg, kb * 16, 0));
        const v4f wsu = __builtin_bit_cast(v4f, BLD(r_su, kb * 16, 0));
        const int xk = x_base + kb * 256;
        const v4i x0 = BLD(r_x, xk + 0, 0), x1 = BLD(r_x, xk + 64, 0);
        const v4i x2 = BLD(r_x, xk + 128, 0), x3 = BLD(r_x, xk + 192, 0);
        v4f pg0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wg0.x), (v4f){0,0,0,0});
        pg0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wg0.y), pg0);
        v4f pg1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wg0.z), (v4f){0,0,0,0});
        pg1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wg0.w), pg1);
        v4f pg2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wg1.x), (v4f){0,0,0,0});
        pg2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wg1.y), pg2);
        v4f pg3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wg1.z), (v4f){0,0,0,0});
        pg3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wg1.w), pg3);
        v4f pu0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wu0.x), (v4f){0,0,0,0});
        pu0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wu0.y), pu0);
        v4f pu1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wu0.z), (v4f){0,0,0,0});
        pu1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wu0.w), pu1);
        v4f pu2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wu1.x), (v4f){0,0,0,0});
        pu2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wu1.y), pu2);
        v4f pu3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wu1.z), (v4f){0,0,0,0});
        pu3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wu1.w), pu3);
        acc_g += pg0 * wsg[0] + pg1 * wsg[1] + pg2 * wsg[2] + pg3 * wsg[3];
        acc_u += pu0 * wsu[0] + pu1 * wsu[1] + pu2 * wsu[2] + pu3 * wsu[3];
      }
#pragma unroll
      for (int r = 0; r < 4; r++) {
        sm.sh.red[0][wave][kg * 4 + r][lane16] = acc_g[r];
        sm.sh.red[1][wave][kg * 4 + r][lane16] = acc_u[r];
      }
      bar();
      if (tid < 256) {
        const int r16 = tid >> 4, d16 = tid & 15;
        const int row = sh_mt * 16 + r16;
        if (row < p.M) {
          float gv = 0.f, uv = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) { gv += sm.sh.red[0][w][r16][d16]; uv += sm.sh.red[1][w][r16][d16]; }
          const uint16_t bv = (uint16_t)f2bf(swiglu_act(gv, uv, p.swiglu_limit));
          const auto rshi = rsrc(p.sh_inter);
          __builtin_amdgcn_raw_buffer_store_b16(bv, rshi, (uint32_t)(((size_t)row * I_PAD + n16 * 16 + d16) * 2), 0, A_SC1);
          if (n16 < I_PAD_N16) {
            __builtin_amdgcn_raw_buffer_store_b16(0u, rshi, (uint32_t)(((size_t)row * I_PAD + I + n16 * 16 + d16) * 2), 0, A_SC1);
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) atomicAdd(bank + PF_OFF_SH_DONE, 1u);
  } else if (b == coord_wg) {
    if (tid < p.E) sm.grp.cnt[tid] = 0u;
    if (tid == 0) sm.grp.ng_done = 0u;
    if (p.with_router) {
      // Preload router_bias into registers BEFORE spinning on RTR_FLAGS (hides cold HBM/L2 latency!)
      float pre_b[6];
      const auto r_rb = rsrc(p.router_bias);
      const uint32_t b_base = (uint32_t)(lane * 4);
      pre_b[0] = __int_as_float(BLD1(r_rb, b_base + 0u * 256u, 0));
      pre_b[1] = __int_as_float(BLD1(r_rb, b_base + 1u * 256u, 0));
      if (p.E == 384) {
        pre_b[2] = __int_as_float(BLD1(r_rb, b_base + 2u * 256u, 0));
        pre_b[3] = __int_as_float(BLD1(r_rb, b_base + 3u * 256u, 0));
        pre_b[4] = __int_as_float(BLD1(r_rb, b_base + 4u * 256u, 0));
        pre_b[5] = __int_as_float(BLD1(r_rb, b_base + 5u * 256u, 0));
      }
      if (tid < n_rtr_wgs) {
        const uint32_t off = (uint32_t)((PF_OFF_RTR_FLAGS + tid) * 4);
        unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 256) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
        }
      }
      bar();
      // Coord WG handles rows 0..min(M,8)-1 (1 row/wave); helper WGs handle rows 8..47 in parallel!
      if (wave < p.M) {
        const int row = wave;
        const int e = router_topk_wave64<true, 10>(
            p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
            p.routed_scaling_factor, row, p.M, p.E, p.topk, lane, pre_b);
        if (lane < p.topk) {
          if (M_u == 1 && (unsigned)e < (unsigned)p.E) {
            const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
            __builtin_amdgcn_raw_buffer_store_b32(e, r_ge, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(1, r_gc, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(lane, r_gs, (uint32_t)((lane * 16) * 4), 0, A_SC1);
            if (lane == 0) {
              __builtin_amdgcn_raw_buffer_store_b32(p.topk, rsrc(p.num_grps), 0u, 0, A_SC1);
              s_ng = p.topk;
            }
          } else if (M_u > 1) {
            const int s = row * p.topk + lane;
            sm.grp.slot_exp[s] = (uint16_t)(((unsigned)e < (unsigned)p.E) ? e : 0xffffu);
            if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm.grp.cnt[e], 1u);
          }
        }
      }
      if (M_u > 8) {
        const int n_helpers = (M_u - 1) >> 3;
        if (tid < n_helpers) {
          const uint32_t off = (uint32_t)((PF_OFF_TOPK_FLAGS + tid) * 4);
          unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
          for (int spin = 0; f != epoch; spin++) {
            if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
            if (spin >= 256) __builtin_amdgcn_s_sleep(1);
            f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
          }
        }
        bar();
        const int start_s = 8 * p.topk;
        const int end_s = p.M * p.topk;
        const auto r_ids = rsrc(p.ids);
        if (tid < end_s - start_s) {
          const int s = start_s + tid;
          const int e = BLD1(r_ids, (uint32_t)(s * 4), A_SC1);
          sm.grp.slot_exp[s] = (uint16_t)(((unsigned)e < (unsigned)p.E) ? e : 0xffffu);
          if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm.grp.cnt[e], 1u);
        }
      }
    } else {
      bar();
      const int n_slots = p.M * p.topk;
      const auto r_ids = rsrc(p.ids);
      for (int s = tid; s < n_slots; s += 512) {
        const int e = BLD1(r_ids, (uint32_t)(s * 4), A_SC1);
        sm.grp.slot_exp[s] = (uint16_t)(((unsigned)e < (unsigned)p.E) ? e : 0xffffu);
        if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm.grp.cnt[e], 1u);
      }
    }
    if (!(p.with_router && M_u == 1 && p.valid_rows == nullptr)) {
      bar();
      const uint32_t n_active_waves = (uint32_t)(p.E >> 6);
      if (tid < p.E) {
        const uint32_t cnt = sm.grp.cnt[tid];
        const unsigned long long bm1 = __ballot(cnt > 0u);
        const unsigned long long bm2 = __ballot(cnt > 16u);
        const unsigned long long bm3 = __ballot(cnt > 32u);
        const uint32_t wcnt = (uint32_t)__popcll(bm1) + (uint32_t)__popcll(bm2) + (uint32_t)__popcll(bm3);
        uint32_t woff = 0u;
        if (lane == 0) {
          const uint32_t prev = atomicAdd(&sm.grp.ng_done, (1u << 16) | wcnt);
          woff = prev & 0xffffu;
          if ((prev >> 16) == (n_active_waves - 1u)) {
            const int tot = (int)(woff + wcnt);
            __builtin_amdgcn_raw_buffer_store_b32(tot, rsrc(p.num_grps), 0u, 0, A_SC1);
            s_ng = tot;
          }
        }
        woff = __builtin_amdgcn_readfirstlane(woff);
        if (cnt > 0u) {
          const unsigned long long mask_lo = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
          const uint32_t g = woff + (uint32_t)__popcll(bm1 & mask_lo) + (uint32_t)__popcll(bm2 & mask_lo) + (uint32_t)__popcll(bm3 & mask_lo);
          sm.grp.off[tid] = g;
          const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt);
          const uint32_t chunks = (cnt + 15u) >> 4;
#pragma clang loop vectorize(disable) unroll(disable)
          for (uint32_t ch = 0u; ch < chunks; ch++) {
            const uint32_t rem = cnt - ch * 16u;
            __builtin_amdgcn_raw_buffer_store_b32(tid, r_ge, (uint32_t)((g + ch) * 4u), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32((int)((rem < 16u) ? rem : 16u), r_gc, (uint32_t)((g + ch) * 4u), 0, A_SC1);
          }
        }
        sm.grp.cnt[tid] = 0u;
      }
      bar();
      const int n_slots = p.M * p.topk;
      const auto r_gs = rsrc(p.grp_slots);
      if (tid < n_slots) {
        const uint32_t e = (uint32_t)sm.grp.slot_exp[tid];
        if (e < (uint32_t)p.E) {
          const uint32_t pos = atomicAdd(&sm.grp.cnt[e], 1u);
          const uint32_t g = sm.grp.off[e] + (pos >> 4);
          __builtin_amdgcn_raw_buffer_store_b32(tid, r_gs, (uint32_t)((g * 16u + (pos & 15u)) * 4u), 0, A_SC1);
        }
      }
    }
    if (n_xq_wgs > 0 && tid == 0) {
      unsigned xdone = (unsigned)BLD1(rsrc(bank), PF_OFF_XQ_DONE * 4, A_SC1);
      for (int spin = 0; xdone < (unsigned)n_xq_wgs; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        __builtin_amdgcn_s_sleep(1);
        xdone = (unsigned)BLD1(rsrc(bank), PF_OFF_XQ_DONE * 4, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid < 8) {
      const uint32_t tag = (ep20 << 12) | ((uint32_t)s_ng & 0xfffu);
      __builtin_amdgcn_raw_buffer_store_b32((int)tag, rsrc(bank), (uint32_t)((PF_OFF_P1_STR + tid * 64) * 4), 0, A_SC1);
    }
  } else if (b == coord_wg + 1) {
    const auto r_obank = rsrc(p.pflags + (par ^ 1) * PF_BANK_STRIDE);
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_RTR_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_XQ_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_SH_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_RDY_CNT * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_FIN_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_MIX_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_GU_Q * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_DN_Q * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AMIX_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_ACONS_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AF_QN_DONE_Z * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AF_CLAIM_Z * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_DN_FIN_Z * 4), 0, A_SC1);
    }
    if (tid < DN_TILES_PER_GRP) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_COL_DONE + tid * 16) * 4), 0, A_SC1);
    }
    if (tid < 384) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_GU_DONE + tid * 8) * 4), 0, A_SC1);
    }
    if (tid < 128) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_WOA_SK + tid) * 4), 0, A_SC1);
    }
    if (tid < 8) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_WOA_CNT + tid * 16) * 4), 0, A_SC1);
    }
    if (tid < 16 * GU_TILES_PER_GRP) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_GU_PAIR + tid) * 4), 0, A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), 0, A_SC1);
    }
  } else if (b >= mix_wg0 && b < mix_wg0 + AR_MIX_SPLITS) {
    // 20 idle WGs run ffn_hc BF16 MFMA mix_stats + DPP/rcpf Sinkhorn IN PARALLEL with Router + Shared GU!
    run_ffn_mix_stats_512t(ap, bank, epoch, b - mix_wg0, p.M, tid, wave, lane, sm.mix.red, s_sq_red, s_is_last);
  } else if (p.with_router && M_u > 8 && b >= mix_wg0 + AR_MIX_SPLITS && b < mix_wg0 + AR_MIX_SPLITS + ((M_u - 1) >> 3)) {
    // Parallel TopK helper WGs for M > 8 (rows 8..15 and 16..23 run in parallel with coord_wg rows 0..7!)
    const int h_id = b - (mix_wg0 + AR_MIX_SPLITS);
    float pre_b[6];
    const auto r_rb = rsrc(p.router_bias);
    const uint32_t b_base = (uint32_t)(lane * 4);
    pre_b[0] = __int_as_float(BLD1(r_rb, b_base + 0u * 256u, 0));
    pre_b[1] = __int_as_float(BLD1(r_rb, b_base + 1u * 256u, 0));
    if (p.E == 384) {
      pre_b[2] = __int_as_float(BLD1(r_rb, b_base + 2u * 256u, 0));
      pre_b[3] = __int_as_float(BLD1(r_rb, b_base + 3u * 256u, 0));
      pre_b[4] = __int_as_float(BLD1(r_rb, b_base + 4u * 256u, 0));
      pre_b[5] = __int_as_float(BLD1(r_rb, b_base + 5u * 256u, 0));
    }
    if (tid < n_rtr_wgs) {
      const uint32_t off = (uint32_t)((PF_OFF_RTR_FLAGS + tid) * 4);
      unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 256) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      }
    }
    bar();
    const int row = (h_id + 1) * 8 + wave;
    if (row < p.M) {
      router_topk_wave64<true, 10>(p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
                                   p.routed_scaling_factor, row, p.M, p.E, p.topk, lane, pre_b);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)((PF_OFF_TOPK_FLAGS + h_id) * 4), 0, A_SC1);
    }
  }

  if (b != coord_wg) {
    if (tid == 0) {
      const uint32_t off = (uint32_t)((PF_OFF_P1_STR + (b & 7) * 64) * 4);
      uint32_t tag = (uint32_t)BLD1(rsrc(bank), off, A_SC1);
      for (int spin = 0; (tag >> 12) != ep20; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (b >= 256) __builtin_amdgcn_s_sleep(4);
        else if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        tag = (uint32_t)BLD1(rsrc(bank), off, A_SC1);
      }
      s_ng = (int)(tag & 0xfffu);
    }
    bar();
  }
  inv_l1();
  const int ng = __builtin_amdgcn_readfirstlane(s_ng);
  // ==========================================================================
  // PHASE 2: Adaptive 512T GU (36 WGs/grp n16 Split-K=2 when ng <= 16, else 18 WGs/grp) + Ready Queue!
  // ==========================================================================
  const bool use_small_ng = (p.M <= 8) && (ng > 0 && ng <= 8);
  const int gu_wpg = use_small_ng ? GU_SK2_TILES_PER_GRP : GU_TILES_PER_GRP;
  const int total_gu = ng * gu_wpg;
  int gidx = b;
  while (gidx < total_gu) {
    const int g = gidx / gu_wpg;
    const int t = gidx - g * gu_wpg;
    const int t_p = threadIdx.x;
    const int w_p = t_p >> 6, l_p = t_p & 63, l16_p = l_p & 15, kg_p = l_p >> 4;
    if (use_small_ng) {
      run_gu_n16_sk2_512t(p, bank, g, t, t_p, w_p, l_p, l16_p, kg_p, sm.gu.g, sm.gu.u);
    } else {
      run_gu_tile_512t<true>(p, g, t, sm.gu.g, sm.gu.u);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (t_p == 0) {
      const unsigned done = atomicAdd(bank + PF_OFF_GU_DONE + g * 8, 1u) + 1u;
      if (done == (unsigned)gu_wpg) {
        const unsigned slot = atomicAdd(bank + PF_OFF_RDY_CNT, 1u);
        const uint32_t rtag = (ep20 << 12) | ((uint32_t)g & 0xfffu);
        __builtin_amdgcn_raw_buffer_store_b32((int)rtag, rsrc(bank), (uint32_t)((PF_OFF_GU_RDY + slot * 8) * 4), 0, A_SC1);
      }
    }
    if (total_gu <= PERSISTENT_WGS) break;
    if (t_p == 0) s_task = PERSISTENT_WGS + (int)atomicAdd(bank + PF_OFF_GU_Q, 1u);
    bar();
    gidx = __builtin_amdgcn_readfirstlane(s_task);
  }
  // ==========================================================================
  // PHASE 3: Adaptive 512T DN (40 WGs/grp all-5 preload when ng <= 16, else 20 WGs/grp) + Shared Down!
  // ==========================================================================
  const int dn_routed_wpg = use_small_ng ? DN_40_TILES_PER_GRP : DN_TILES_PER_GRP;
  const int sh_dn_wgs     = has_sh ? DN_TILES_PER_GRP : 0;
  const int total_dn      = sh_dn_wgs + ng * dn_routed_wpg;
  const unsigned col_target = (unsigned)(has_sh + ng * (use_small_ng ? 2 : 1));
  const int p4_rpw = (M_u <= 24) ? 1 : 2;
  const int n_p4 = ((M_u + p4_rpw - 1) / p4_rpw) * 5;
  const int p4_id = (PERSISTENT_WGS - 1) - b;
  int b_dn;
  if (total_gu < PERSISTENT_WGS) {
    const int n_idle = PERSISTENT_WGS - total_gu;
    if (b >= total_gu) b_dn = b - total_gu;
    else if (total_gu > 304) {
      const int n_col = total_gu - 304;
      if (b >= n_col && b < 304) b_dn = n_idle + (b - n_col);
      else if (b < n_col) b_dn = n_idle + (304 - n_col) + b;
      else b_dn = n_idle + 304 + (b - 304);
    } else b_dn = n_idle + b;
  } else {
    b_dn = (PERSISTENT_WGS - 1) - b;
  }
  const bool dyn_dn = (total_dn > PERSISTENT_WGS);
  int didx = b_dn;
#pragma nounroll
  while (didx < total_dn) {
    int nb256;
    const int t_p = threadIdx.x;
    const int w_p = t_p >> 6, l_p = t_p & 63, l16_p = l_p & 15, kg_p = l_p >> 4;
    if (didx >= sh_dn_wgs) {
      const int r_didx = didx - sh_dn_wgs;
      const int r_ord  = r_didx / dn_routed_wpg;
      const int r_nb   = r_didx - r_ord * dn_routed_wpg;
      nb256 = use_small_ng ? (r_nb >> 1) : r_nb;
      if (t_p == 0) {
        const uint32_t roff = (uint32_t)((PF_OFF_GU_RDY + r_ord * 8) * 4);
        uint32_t rtag = (uint32_t)BLD1(rsrc(bank), roff, A_SC1);
        for (int spin = 0; (rtag >> 12) != ep20; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 256) __builtin_amdgcn_s_sleep(1);
          rtag = (uint32_t)BLD1(rsrc(bank), roff, A_SC1);
        }
        s_g_cur = (int)(rtag & 0xfffu);
      }
      bar();
      const int g_cur = __builtin_amdgcn_readfirstlane(s_g_cur);
      if (use_small_ng) {
        run_dn_tile_40wg_512t(p, g_cur, r_nb, sm.dn);
      } else {
        run_dn_tile_512t<true, 2>(p, g_cur, r_nb, t_p, w_p, l_p, l16_p, kg_p, sm.dn);
      }
    } else {
      nb256 = didx;
      if (t_p == 0) {
        unsigned sdone = (unsigned)BLD1(rsrc(bank), PF_OFF_SH_DONE * 4, A_SC1);
        for (int spin = 0; sdone < (unsigned)n_sh_wgs; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          __builtin_amdgcn_s_sleep(1);
          sdone = (unsigned)BLD1(rsrc(bank), PF_OFF_SH_DONE * 4, A_SC1);
        }
      }
      bar();
      inv_l1();
      const auto r_int = rsrc(p.sh_inter);
      const auto r_shd = rsrc(p.sh_down);
      const int n16_a = nb256 * 16 + w_p * 2;
      const int n16_b = n16_a + 1;
      const auto r_wa = rsrc(p.sh_w2_pack + (size_t)n16_a * NB_I128 * 2048);
      const auto r_wb = rsrc(p.sh_w2_pack + (size_t)n16_b * NB_I128 * 2048);
      const auto r_s2 = rsrc(p.sh_s2_pack + (size_t)(n16_a >> 1) * (NB_I128 * 4));
#pragma nounroll
      for (int mt = 0; mt < nmt; mt++) {
        const int rc = min(mt * 16 + l16_p, p.M - 1);
        v4f acc_a = {0,0,0,0}, acc_b = {0,0,0,0};
#pragma unroll 1
        for (int kb = 0; kb < NB_I128; kb++) {
          const int woff = kb * 2048 + l_p * 16;
          const v4i wa0 = BLD(r_wa, woff, A_W), wa1 = BLD(r_wa, woff + 1024, A_W);
          const v4i wb0 = BLD(r_wb, woff, A_W), wb1 = BLD(r_wb, woff + 1024, A_W);
          const v4f ws = __builtin_bit_cast(v4f, BLD(r_s2, kb * 16, 0));
          const int ik = (rc * I_PAD + kb * 128 + kg_p * 8) * 2;
          const v4i y0 = BLD(r_int, ik + 0, A_SC1), y1 = BLD(r_int, ik + 64, A_SC1);
          const v4i y2 = BLD(r_int, ik + 128, A_SC1), y3 = BLD(r_int, ik + 192, A_SC1);
          v4f pa0 = mfma_bf16(lo_bf4(y0), unpack_fp8x4_bf16(wa0.x), (v4f){0,0,0,0});
          pa0 = mfma_bf16(hi_bf4(y0), unpack_fp8x4_bf16(wa0.y), pa0);
          v4f pa1 = mfma_bf16(lo_bf4(y1), unpack_fp8x4_bf16(wa0.z), (v4f){0,0,0,0});
          pa1 = mfma_bf16(hi_bf4(y1), unpack_fp8x4_bf16(wa0.w), pa1);
          v4f pa2 = mfma_bf16(lo_bf4(y2), unpack_fp8x4_bf16(wa1.x), (v4f){0,0,0,0});
          pa2 = mfma_bf16(hi_bf4(y2), unpack_fp8x4_bf16(wa1.y), pa2);
          v4f pa3 = mfma_bf16(lo_bf4(y3), unpack_fp8x4_bf16(wa1.z), (v4f){0,0,0,0});
          pa3 = mfma_bf16(hi_bf4(y3), unpack_fp8x4_bf16(wa1.w), pa3);
          v4f pb0 = mfma_bf16(lo_bf4(y0), unpack_fp8x4_bf16(wb0.x), (v4f){0,0,0,0});
          pb0 = mfma_bf16(hi_bf4(y0), unpack_fp8x4_bf16(wb0.y), pb0);
          v4f pb1 = mfma_bf16(lo_bf4(y1), unpack_fp8x4_bf16(wb0.z), (v4f){0,0,0,0});
          pb1 = mfma_bf16(hi_bf4(y1), unpack_fp8x4_bf16(wb0.w), pb1);
          v4f pb2 = mfma_bf16(lo_bf4(y2), unpack_fp8x4_bf16(wb1.x), (v4f){0,0,0,0});
          pb2 = mfma_bf16(hi_bf4(y2), unpack_fp8x4_bf16(wb1.y), pb2);
          v4f pb3 = mfma_bf16(lo_bf4(y3), unpack_fp8x4_bf16(wb1.z), (v4f){0,0,0,0});
          pb3 = mfma_bf16(hi_bf4(y3), unpack_fp8x4_bf16(wb1.w), pb3);
          acc_a += pa0 * ws[0] + pa1 * ws[1] + pa2 * ws[2] + pa3 * ws[3];
          acc_b += pb0 * ws[0] + pb1 * ws[1] + pb2 * ws[2] + pb3 * ws[3];
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = mt * 16 + kg_p * 4 + r;
          const uint32_t ha = f2bf(acc_a[r]);
          const uint32_t ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb = f2bf(acc_b[r]);
          const uint32_t hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
          if (row < p.M && (l16_p & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(
                ha | (ha_hi << 16), r_shd, (uint32_t)(((size_t)row * H + n16_a * 16 + l16_p) * 2), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(
                hb | (hb_hi << 16), r_shd, (uint32_t)(((size_t)row * H + n16_b * 16 + l16_p) * 2), 0, A_SC1);
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (t_p == 0) atomicAdd(bank + PF_OFF_COL_DONE + nb256 * 16, 1u);
    if (!dyn_dn || p4_id < n_p4) break;
    if (t_p == 0) s_task = PERSISTENT_WGS + (int)atomicAdd(bank + PF_OFF_DN_Q, 1u);
    bar();
    didx = __builtin_amdgcn_readfirstlane(s_task);
  }

  // ==========================================================================
  // PHASE 4: 5-Stripe 2-Wave-per-Row (5*M <= 120 WGs @ M<=24, 5*ceil(M/2) <= 120 WGs @ M=25..48!)
  // ==========================================================================
  if (p4_id < n_p4) {
    run_phase4_5stripe_512t(p, ap, bank, epoch, par, p4_id, n_p4, p4_rpw, has_sh, total_dn, col_target, false, s_sq_red[0]);
  }
  bar();
  if (tid == 0) {
    if (__hip_atomic_fetch_add(p.ctl + 16, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)PERSISTENT_WGS) {
      unsigned obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
      for (int spin = 0; obr != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 256) __builtin_amdgcn_s_sleep(1);
        obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
      }
      __builtin_amdgcn_raw_buffer_store_b32(0, rsrc(p.ctl), 16 * 4, 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(p.ctl), 0, 0, A_SC1);
    }
  }
}

// ============================================================================
// 1-LAUNCH PERSISTENT 608-WG FULL LAYER TAIL (1 <= M <= 24):
//   Stage 0 (ALL 557 WGs co-resident at t=0 — ZERO barrier serialization + 100% wo_b HBM preload overlap!):
//     - WGs 0..255:   inv_rope + wo_a FP8 b32 (NMT=1 SK=2 or NMT=2 2-M-half) -> z_buf -> PF_OFF_WOA_RDY
//     - WGs 256..275: attn_hc BF16 MFMA mix_stats + Sinkhorn -> PF_OFF_AMIX_RDY
//     - WG  276:      zero opposite pflags bank (obank) -> PF_OFF_OBANK_RDY
//     - WGs 277..436: ALL 160 wo_b producers PRELOAD BOTH K128 weight blocks from HBM at t=0 WHILE wo_a runs!
//                     Spin on PF_OFF_WOA_RDY -> inv_l1() -> wo_b MFMA -> xGMI push (slot = (epoch*2) & 15)
//     - WGs 437..556: min(M,12)*10 <= 120 attn consumer WGs -> mHC post + combine + post_attention_layernorm
//                     + xq_eo/xs_eo (ALL A_SC1!) -> last consumer sets 8-way XCD-striped PF_OFF_ATTN_DONE!
//   Stage 1 (MoE Phase 1 — starts the INSTANT PF_OFF_ATTN_DONE == epoch, pre_quantized = 1!):
//     - Router GEMM (96*nmt WGs, preloads 1st router_w chunk BEFORE spinning on PF_OFF_ATTN_DONE!)
//     - Shared Expert GU (36*nmt WGs)
//     - ffn_hc BF16 MFMA mix_stats + Sinkhorn (20 WGs)
//     - Coordinator WG (TopK + GroupBuild -> PF_OFF_P1_STR)
//   Stage 2/3/4: Adaptive GU (36-WG SK2 for ng<=16 else 18-WG) -> Adaptive DN (40-WG for ng<=16 else 20-WG)
//                + Shared Down -> Row-Parallel TopK + xGMI AR (slot = (epoch*2+1) & 15) + ffn_hc mHC
//                (+ combine + next_input_layernorm) -> wait PF_OFF_OBANK_RDY -> ctl[0] = epoch + 1!
// ============================================================================
template <int NMT, bool IS_M1 = false>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 8)))
dsv41_layer_tail_persistent_kernel(
    LayerTailAttnParams lt_arg, GroupedParams p_arg, FusedArMhcParams ap_arg) {
  __shared__ PersistentMoeShared sm;
  __shared__ uint16_t s_z_m1[IS_M1 ? LT_O_Z : 1];
  __shared__ LayerTailAttnParams slt;
  __shared__ GroupedParams sp;
  __shared__ FusedArMhcParams sap;
  __shared__ unsigned s_epoch;
  __shared__ int s_ng;
  __shared__ int s_g_cur;
  __shared__ int s_task;
  __shared__ float s_sq_red[8][16];
  __shared__ int s_is_last;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int b = blockIdx.x;

  if (tid < (int)(sizeof(LayerTailAttnParams) / 4)) {
    reinterpret_cast<uint32_t*>(&slt)[tid] = reinterpret_cast<const uint32_t*>(&lt_arg)[tid];
  }
  if (tid < (int)(sizeof(GroupedParams) / 4)) {
    reinterpret_cast<uint32_t*>(&sp)[tid] = reinterpret_cast<const uint32_t*>(&p_arg)[tid];
  }
  if (tid < (int)(sizeof(FusedArMhcParams) / 4)) {
    reinterpret_cast<uint32_t*>(&sap)[tid] = reinterpret_cast<const uint32_t*>(&ap_arg)[tid];
  }
  if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p_arg.ctl), 0, A_SC1);
  bar();
  if constexpr (!IS_M1) {
    if (p_arg.valid_rows != nullptr) {
      if (tid == 0) {
        const int vr0 = BLD1(rsrc(p_arg.valid_rows), 0u, A_SC1);
        if (vr0 > 0 && vr0 < p_arg.M) sp.M = vr0;
      }
      bar();
    }
  }
  const LayerTailAttnParams& lt = slt;
  const GroupedParams& p = sp;
  const FusedArMhcParams& ap = sap;
  const unsigned epoch = __builtin_amdgcn_readfirstlane(s_epoch);
  // Non-zero 20-bit epoch tag in [1..0xfffff] and 31-bit non-zero tag for skip_ar: avoids wrap deadlock.
  const unsigned ep20 = (epoch % 0xfffffu) + 1u;
  const unsigned ep31 = 0x80000000u | (epoch & 0x7fffffffu);
  const int par = (int)(epoch & 1u);
  uint32_t* const bank = p_arg.pflags + par * PF_BANK_STRIDE;
  const int M_u = __builtin_amdgcn_readfirstlane(p.M);
  const int E_u = __builtin_amdgcn_readfirstlane(p.E);
  const bool do_ar = (__builtin_amdgcn_readfirstlane(ap.skip_ar) == 0 && __builtin_amdgcn_readfirstlane(ap.tp) > 1);
  const int n_cons_rows = min(M_u, 12);
  const int n_cons_wgs = n_cons_rows * AR_P4_STRIPES;  // <= 120
  const int attn_ipc_slot = (int)((epoch * 2u) & (unsigned)AR_IPC_SLOT_MASK);
  inv_l1();
  // ==========================================================================
  // STAGE 0 (t = 0): ALL 557 Attention-Tail WGs run simultaneously!
  // ==========================================================================
  if (b < LT_WOA_WGS) {
    // WGs 0..LT_WOA_WGS-1 (256 for TP4, 128 for TP8): inv_rope + wo_a FP8 b32
    constexpr int NKB = LT_O_D / 128;  // 32
    if constexpr (IS_M1) {
      // IS_M1: 2-col N32 SK=4 LOOP-FREE (1 K128/wave -> 2x less X/inv_rope/scale traffic, ZERO atomics!)
      const int tile32 = b >> 2;        // 0..63
      const int sk     = b & 3;         // 0..3
      const int g      = tile32 >> 5;   // 0..1
      const int n32    = tile32 & 31;   // 0..31
      const int n16_0  = n32 * 2;
      const int kb     = sk * 8 + wave; // 0..31
      const bool do_irope = ((kb & 3) == 3);
      const auto rx  = rsrc(lt.o);
      const auto rw0 = rsrc(lt.wo_a_pack + ((size_t)g * 64 + (size_t)n16_0) * NKB * 2048);
      const auto rw1 = rsrc(lt.wo_a_pack + ((size_t)g * 64 + (size_t)(n16_0 + 1)) * NKB * 2048);
      const auto rs  = rsrc(lt.wo_a_scale + ((size_t)g * 32 + (size_t)n32) * (LT_O_D / 32));
      const int woff = kb * 2048 + lane * 16;
      const v4i wa0 = BLD(rw0, woff + 0, A_W);
      const v4i wa1 = BLD(rw0, woff + 1024, A_W);
      const v4i wb0 = BLD(rw1, woff + 0, A_W);
      const v4i wb1 = BLD(rw1, woff + 1024, A_W);
      const v4i ws_i = BLD(rs, kb * 16, 0);
      const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
      const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);
      const int xk = (g * LT_O_D + kg * 8) * 2 + kb * 256;
      v4i x0 = BLD(rx, xk + 0, 0), x1 = BLD(rx, xk + 64, 0);
      v4i x2 = BLD(rx, xk + 128, 0), x3 = BLD(rx, xk + 192, 0);
      if (do_irope) {
        const int64_t pos = lt.pos_i64
            ? reinterpret_cast<const int64_t*>(lt.positions)[0]
            : (int64_t)reinterpret_cast<const int32_t*>(lt.positions)[0];
        const float* frow = lt.freqs_real + pos * 64;
        x2 = apply_inv_rope_v4i(x2, frow, kg * 8);
        x3 = apply_inv_rope_v4i(x3, frow, 32 + kg * 8);
      }
      v4f p0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wa0.x), (v4f){0,0,0,0});
      p0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wa0.y), p0);
      v4f p1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wa0.z), (v4f){0,0,0,0});
      p1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wa0.w), p1);
      v4f p2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wa1.x), (v4f){0,0,0,0});
      p2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wa1.y), p2);
      v4f p3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wa1.z), (v4f){0,0,0,0});
      p3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wa1.w), p3);
      const v4f acc0 = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3;
      v4f q0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wb0.x), (v4f){0,0,0,0});
      q0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wb0.y), q0);
      v4f q1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wb0.z), (v4f){0,0,0,0});
      q1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wb0.w), q1);
      v4f q2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wb1.x), (v4f){0,0,0,0});
      q2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wb1.y), q2);
      v4f q3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wb1.z), (v4f){0,0,0,0});
      q3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wb1.w), q3);
      const v4f acc1 = q0 * s0 + q1 * s1 + q2 * s2 + q3 * s3;
      if (kg == 0) {
        sm.mix.red[wave][0][0][lane16] = acc0[0];
        sm.mix.red[wave][1][0][lane16] = acc1[0];
      }
      bar();
      if (wave == 0) {
        if (lane < 8) {
          const int ti = lane >> 2, c4 = (lane & 3) * 4;
          v4i outv;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float sv = (sm.mix.red[0][ti][0][c4 + i] + sm.mix.red[1][ti][0][c4 + i]
                      + sm.mix.red[2][ti][0][c4 + i] + sm.mix.red[3][ti][0][c4 + i])
                     + (sm.mix.red[4][ti][0][c4 + i] + sm.mix.red[5][ti][0][c4 + i]
                      + sm.mix.red[6][ti][0][c4 + i] + sm.mix.red[7][ti][0][c4 + i]);
            outv[i] = __float_as_int(sv);
          }
          const uint32_t off = (uint32_t)(((size_t)sk * LT_O_Z + g * LT_O_R + n32 * 32 + lane * 4) * 4);
          __builtin_amdgcn_raw_buffer_store_b128(outv, rsrc(lt.woa_sk_part), off, 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) {
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_OFF_WOA_M1FLG), (uint32_t)(b * 4), 0, A_SC1);
        }
      }
    } else if constexpr (NMT == 1) {
      const int sk      = b & 1;
      const int tile_id = b >> 1;      // 0..127
      const int n16     = tile_id & 63;
      const int g       = tile_id >> 6;
      constexpr int NC  = 2;
      const int kb0     = (sk * 8 + wave) * NC;
      const int rc = (lane16 < p.M) ? lane16 : 0;
      const int64_t pos = lt.pos_i64
          ? reinterpret_cast<const int64_t*>(lt.positions)[rc]
          : (int64_t)reinterpret_cast<const int32_t*>(lt.positions)[rc];
      const float* freqs_row = lt.freqs_real + pos * 64;
      const auto rx = rsrc(lt.o);
      const auto rw = rsrc(lt.wo_a_pack + ((size_t)g * 64 + (size_t)n16) * NKB * 2048);
      const auto rs = rsrc(lt.wo_a_scale + ((size_t)g * 32 + (size_t)(n16 >> 1)) * (LT_O_D / 32));
      const int x_base = ((rc * LT_O_GROUPS + g) * LT_O_D + kg * 8) * 2;

      v4i w0 = BLD(rw, kb0 * 2048 + lane * 16 + 0, A_W);
      v4i w1 = BLD(rw, kb0 * 2048 + lane * 16 + 1024, A_W);
      v4i ws = BLD(rs, kb0 * 16, 0);
      v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma nounroll
      for (int i = 0; i < NC; i++) {
        const int kb = kb0 + i;
        const int xk = x_base + kb * 256;
        v4i xv0 = BLD(rx, xk + 0, 0), xv1 = BLD(rx, xk + 64, 0);
        v4i xv2 = BLD(rx, xk + 128, 0), xv3 = BLD(rx, xk + 192, 0);
        const float s0 = __int_as_float(ws.x), s1 = __int_as_float(ws.y);
        const float s2 = __int_as_float(ws.z), s3 = __int_as_float(ws.w);
        if (i + 1 < NC) ws = BLD(rs, (kb + 1) * 16, 0);
        v4f p0 = mfma_bf16(lo_bf4(xv0), unpack_fp8x4_bf16(w0.x), (v4f){0,0,0,0});
        p0 = mfma_bf16(hi_bf4(xv0), unpack_fp8x4_bf16(w0.y), p0);
        v4f p1 = mfma_bf16(lo_bf4(xv1), unpack_fp8x4_bf16(w0.z), (v4f){0,0,0,0});
        p1 = mfma_bf16(hi_bf4(xv1), unpack_fp8x4_bf16(w0.w), p1);
        if (i + 1 < NC) w0 = BLD(rw, (kb + 1) * 2048 + lane * 16 + 0, A_W);
        if ((kb & 3) == 3) {
          xv2 = apply_inv_rope_v4i(xv2, freqs_row, kg * 8);
          xv3 = apply_inv_rope_v4i(xv3, freqs_row, 32 + kg * 8);
        }
        v4f p2 = mfma_bf16(lo_bf4(xv2), unpack_fp8x4_bf16(w1.x), (v4f){0,0,0,0});
        p2 = mfma_bf16(hi_bf4(xv2), unpack_fp8x4_bf16(w1.y), p2);
        v4f p3 = mfma_bf16(lo_bf4(xv3), unpack_fp8x4_bf16(w1.z), (v4f){0,0,0,0});
        p3 = mfma_bf16(hi_bf4(xv3), unpack_fp8x4_bf16(w1.w), p3);
        if (i + 1 < NC) w1 = BLD(rw, (kb + 1) * 2048 + lane * 16 + 1024, A_W);
#pragma unroll
        for (int r = 0; r < 4; r++) acc[r] += p0[r] * s0 + p1[r] * s1 + p2[r] * s2 + p3[r] * s3;
      }
#pragma unroll
      for (int r = 0; r < 4; r++) sm.mix.red[wave][0][kg * 4 + r][lane16] = acc[r];
      bar();
      if (wave == 0) {
        const auto rp = rsrc(lt.woa_sk_part);
        v4f my_v = {0.f, 0.f, 0.f, 0.f};
        if (lane < p.M * 4) {
          const int r_loc = lane >> 2, q4 = (lane & 3) * 4;
#pragma unroll
          for (int k = 0; k < 4; k++) {
            my_v[k] = (sm.mix.red[0][0][r_loc][q4 + k] + sm.mix.red[1][0][r_loc][q4 + k]
                     + sm.mix.red[2][0][r_loc][q4 + k] + sm.mix.red[3][0][r_loc][q4 + k])
                    + (sm.mix.red[4][0][r_loc][q4 + k] + sm.mix.red[5][0][r_loc][q4 + k]
                     + sm.mix.red[6][0][r_loc][q4 + k] + sm.mix.red[7][0][r_loc][q4 + k]);
          }
          const v4i pk_f = {__float_as_int(my_v[0]), __float_as_int(my_v[1]),
                            __float_as_int(my_v[2]), __float_as_int(my_v[3])};
          __builtin_amdgcn_raw_buffer_store_b128(
              pk_f, rp, (uint32_t)(((tile_id * 2 + sk) * 256 + lane * 4) * 4), 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        int is_last = 0;
        if (lane == 0) {
          if (atomicAdd(bank + PF_OFF_WOA_SK + tile_id, 1u) == 1u) is_last = 1;
        }
        is_last = __builtin_amdgcn_readfirstlane(is_last);
        if (is_last) {
          if (lane < p.M * 4) {
            const v4i op = BLD(rp, (uint32_t)(((tile_id * 2 + (sk ^ 1)) * 256 + lane * 4) * 4), A_SC1);
            const v2i pk = {
                (int)(f2bf(my_v[0] + __int_as_float(op.x)) | (f2bf(my_v[1] + __int_as_float(op.y)) << 16)),
                (int)(f2bf(my_v[2] + __int_as_float(op.z)) | (f2bf(my_v[3] + __int_as_float(op.w)) << 16))
            };
            const int r_loc = lane >> 2, q4 = (lane & 3) * 4;
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rsrc(lt.z_buf), (uint32_t)((r_loc * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 2), 0, A_SC1);
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          if (lane == 0) {
            const int grp = tile_id & 7;
            if (atomicAdd(bank + PF_OFF_WOA_CNT + grp * 16, 1u) + 1u == (unsigned)LT_WOA_GRP_TILES) {
              __builtin_amdgcn_raw_buffer_store_b32(
                  (int)epoch, rsrc(bank + PF_OFF_WOA_RDY), (uint32_t)(grp * 64), 0, A_SC1);
            }
          }
        }
      }
    } else {
      // NMT == 2 (17 <= M <= 32) or NMT == 3 (33 <= M <= 48): 128 tiles x 2 M-halves (ZERO sk_part!)
      const int m_half  = b & 1;
      const int tile_id = b >> 1;
      const int n16     = tile_id & 63;
      const int g       = tile_id >> 6;
      constexpr int NC  = 4;
      const int kb0     = wave * NC;
      const int m_start = m_half * 16;
      const int m_end   = (m_half == 0) ? 16 : p.M;
      const bool has_m1 = (NMT == 3) && (m_start + 16 < m_end);
      const int rc0 = (m_start + lane16 < p.M) ? (m_start + lane16) : 0;
      const int64_t pos0 = lt.pos_i64
          ? reinterpret_cast<const int64_t*>(lt.positions)[rc0]
          : (int64_t)reinterpret_cast<const int32_t*>(lt.positions)[rc0];
      const float* freqs_row0 = lt.freqs_real + pos0 * 64;
      const auto rx = rsrc(lt.o);
      const auto rw = rsrc(lt.wo_a_pack + ((size_t)g * 64 + (size_t)n16) * NKB * 2048);
      const auto rs = rsrc(lt.wo_a_scale + ((size_t)g * 32 + (size_t)(n16 >> 1)) * (LT_O_D / 32));
      const int xb0 = ((rc0 * LT_O_GROUPS + g) * LT_O_D + kg * 8) * 2;

      if (!has_m1) {
        // 2-stage ping-pong prefetch matching standalone attn_tail (hides cold wo_a HBM latency!)
        v4i w0[2], w1[2], x0[2], x1[2], x2[2], x3[2], ws[2];
#pragma unroll
        for (int s = 0; s < 2; s++) {
          const int kb = kb0 + s;
          const int off = kb * 2048 + lane * 16;
          const int xk = xb0 + kb * 256;
          w0[s] = BLD(rw, off + 0, A_W);
          w1[s] = BLD(rw, off + 1024, A_W);
          x0[s] = BLD(rx, xk + 0, 0);
          x1[s] = BLD(rx, xk + 64, 0);
          x2[s] = BLD(rx, xk + 128, 0);
          x3[s] = BLD(rx, xk + 192, 0);
          ws[s] = BLD(rs, kb * 16, 0);
        }
        v4f acc0 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < NC; i++) {
          const int kb = kb0 + i;
          const int s = i & 1;
          v4i xv0 = x0[s], xv1 = x1[s], xv2 = x2[s], xv3 = x3[s];
          if (i == 3) {
            xv2 = apply_inv_rope_v4i(xv2, freqs_row0, kg * 8);
            xv3 = apply_inv_rope_v4i(xv3, freqs_row0, 32 + kg * 8);
          }
          const float s0 = __int_as_float(ws[s].x), s1 = __int_as_float(ws[s].y);
          const float s2 = __int_as_float(ws[s].z), s3 = __int_as_float(ws[s].w);
          v4f p0 = mfma_bf16(lo_bf4(xv0), unpack_fp8x4_bf16(w0[s].x), (v4f){0,0,0,0});
          p0 = mfma_bf16(hi_bf4(xv0), unpack_fp8x4_bf16(w0[s].y), p0);
          v4f p1 = mfma_bf16(lo_bf4(xv1), unpack_fp8x4_bf16(w0[s].z), (v4f){0,0,0,0});
          p1 = mfma_bf16(hi_bf4(xv1), unpack_fp8x4_bf16(w0[s].w), p1);
          if (i + 2 < NC) {
            const int nxk = xb0 + (kb + 2) * 256;
            w0[s] = BLD(rw, (kb + 2) * 2048 + lane * 16, A_W);
            x0[s] = BLD(rx, nxk + 0, 0);
            x1[s] = BLD(rx, nxk + 64, 0);
            ws[s] = BLD(rs, (kb + 2) * 16, 0);
          }
          v4f p2 = mfma_bf16(lo_bf4(xv2), unpack_fp8x4_bf16(w1[s].x), (v4f){0,0,0,0});
          p2 = mfma_bf16(hi_bf4(xv2), unpack_fp8x4_bf16(w1[s].y), p2);
          v4f p3 = mfma_bf16(lo_bf4(xv3), unpack_fp8x4_bf16(w1[s].z), (v4f){0,0,0,0});
          p3 = mfma_bf16(hi_bf4(xv3), unpack_fp8x4_bf16(w1[s].w), p3);
          if (i + 2 < NC) {
            const int nxk = xb0 + (kb + 2) * 256;
            w1[s] = BLD(rw, (kb + 2) * 2048 + 1024 + lane * 16, A_W);
            x2[s] = BLD(rx, nxk + 128, 0);
            x3[s] = BLD(rx, nxk + 192, 0);
          }
#pragma unroll
          for (int r = 0; r < 4; r++) acc0[r] += p0[r] * s0 + p1[r] * s1 + p2[r] * s2 + p3[r] * s3;
        }
#pragma unroll
        for (int r = 0; r < 4; r++) sm.mix.red[wave][0][kg * 4 + r][lane16] = acc0[r];
        bar();
        if (wave == 0) {
          const auto rz = rsrc(lt.z_buf);
          const int m_rem0 = min(16, m_end - m_start);
          if (lane < m_rem0 * 4) {
            const int r_loc = lane >> 2, q4 = (lane & 3) * 4;
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
              v[k] = (sm.mix.red[0][0][r_loc][q4 + k] + sm.mix.red[1][0][r_loc][q4 + k]
                    + sm.mix.red[2][0][r_loc][q4 + k] + sm.mix.red[3][0][r_loc][q4 + k])
                   + (sm.mix.red[4][0][r_loc][q4 + k] + sm.mix.red[5][0][r_loc][q4 + k]
                    + sm.mix.red[6][0][r_loc][q4 + k] + sm.mix.red[7][0][r_loc][q4 + k]);
            }
            const v2i pk = {
                (int)(f2bf(v[0]) | (f2bf(v[1]) << 16)),
                (int)(f2bf(v[2]) | (f2bf(v[3]) << 16))
            };
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rz, (uint32_t)(((m_start + r_loc) * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 2), 0, A_SC1);
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          if (lane == 0) {
            const int grp = b & 7;
            if (atomicAdd(bank + PF_OFF_WOA_CNT + grp * 16, 1u) + 1u == (unsigned)(LT_WOA_WGS / 8)) {
              __builtin_amdgcn_raw_buffer_store_b32(
                  (int)epoch, rsrc(bank + PF_OFF_WOA_RDY), (uint32_t)(grp * 64), 0, A_SC1);
            }
          }
        }
      } else {
        // NMT == 3, m_half == 1: handles 2 M-tiles (16..31 and 32..47) with 0 spills!
        const int rc1 = (m_start + 16 + lane16 < p.M) ? (m_start + 16 + lane16) : 0;
        const int64_t pos1 = lt.pos_i64
            ? reinterpret_cast<const int64_t*>(lt.positions)[rc1]
            : (int64_t)reinterpret_cast<const int32_t*>(lt.positions)[rc1];
        const float* freqs_row1 = lt.freqs_real + pos1 * 64;
        const int xb1 = ((rc1 * LT_O_GROUPS + g) * LT_O_D + kg * 8) * 2;
        v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
        v4i w0 = BLD(rw, kb0 * 2048 + lane * 16 + 0, A_W);
        v4i w1 = BLD(rw, kb0 * 2048 + lane * 16 + 1024, A_W);
        v4i ws_i = BLD(rs, kb0 * 16, 0);
#pragma nounroll
        for (int i = 0; i < NC; i++) {
          const int kb = kb0 + i;
          const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
          const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);
          if (i + 1 < NC) ws_i = BLD(rs, (kb + 1) * 16, 0);
          {
            const v4i x0 = BLD(rx, xb0 + kb * 256 + 0, 0), x1 = BLD(rx, xb0 + kb * 256 + 64, 0);
            const v4i y0 = BLD(rx, xb1 + kb * 256 + 0, 0), y1 = BLD(rx, xb1 + kb * 256 + 64, 0);
            const v4s bw0 = unpack_fp8x4_bf16(w0.x), bw1 = unpack_fp8x4_bf16(w0.y);
            const v4s bw2 = unpack_fp8x4_bf16(w0.z), bw3 = unpack_fp8x4_bf16(w0.w);
            if (i + 1 < NC) w0 = BLD(rw, (kb + 1) * 2048 + lane * 16 + 0, A_W);
            v4f p0 = mfma_bf16(lo_bf4(x0), bw0, (v4f){0,0,0,0}); p0 = mfma_bf16(hi_bf4(x0), bw1, p0);
            v4f p1 = mfma_bf16(lo_bf4(x1), bw2, (v4f){0,0,0,0}); p1 = mfma_bf16(hi_bf4(x1), bw3, p1);
            acc0 += p0 * s0 + p1 * s1;
            v4f q0 = mfma_bf16(lo_bf4(y0), bw0, (v4f){0,0,0,0}); q0 = mfma_bf16(hi_bf4(y0), bw1, q0);
            v4f q1 = mfma_bf16(lo_bf4(y1), bw2, (v4f){0,0,0,0}); q1 = mfma_bf16(hi_bf4(y1), bw3, q1);
            acc1 += q0 * s0 + q1 * s1;
          }
          {
            v4i x2 = BLD(rx, xb0 + kb * 256 + 128, 0), x3 = BLD(rx, xb0 + kb * 256 + 192, 0);
            v4i y2 = BLD(rx, xb1 + kb * 256 + 128, 0), y3 = BLD(rx, xb1 + kb * 256 + 192, 0);
            if (i == 3) {
              x2 = apply_inv_rope_v4i(x2, freqs_row0, kg * 8);
              x3 = apply_inv_rope_v4i(x3, freqs_row0, 32 + kg * 8);
              y2 = apply_inv_rope_v4i(y2, freqs_row1, kg * 8);
              y3 = apply_inv_rope_v4i(y3, freqs_row1, 32 + kg * 8);
            }
            const v4s cw0 = unpack_fp8x4_bf16(w1.x), cw1 = unpack_fp8x4_bf16(w1.y);
            const v4s cw2 = unpack_fp8x4_bf16(w1.z), cw3 = unpack_fp8x4_bf16(w1.w);
            if (i + 1 < NC) w1 = BLD(rw, (kb + 1) * 2048 + lane * 16 + 1024, 0);
            v4f p2 = mfma_bf16(lo_bf4(x2), cw0, (v4f){0,0,0,0}); p2 = mfma_bf16(hi_bf4(x2), cw1, p2);
            v4f p3 = mfma_bf16(lo_bf4(x3), cw2, (v4f){0,0,0,0}); p3 = mfma_bf16(hi_bf4(x3), cw3, p3);
            acc0 += p2 * s2 + p3 * s3;
            v4f q2 = mfma_bf16(lo_bf4(y2), cw0, (v4f){0,0,0,0}); q2 = mfma_bf16(hi_bf4(y2), cw1, q2);
            v4f q3 = mfma_bf16(lo_bf4(y3), cw2, (v4f){0,0,0,0}); q3 = mfma_bf16(hi_bf4(y3), cw3, q3);
            acc1 += q2 * s2 + q3 * s3;
          }
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
          sm.mix.red[wave][0][kg * 4 + r][lane16] = acc0[r];
          sm.mix.red[wave][1][kg * 4 + r][lane16] = acc1[r];
        }
        bar();
        if (wave == 0) {
          const auto rz = rsrc(lt.z_buf);
          const int m_rem0 = min(16, m_end - m_start);
          if (lane < m_rem0 * 4) {
            const int r_loc = lane >> 2, q4 = (lane & 3) * 4;
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
              v[k] = (sm.mix.red[0][0][r_loc][q4 + k] + sm.mix.red[1][0][r_loc][q4 + k]
                    + sm.mix.red[2][0][r_loc][q4 + k] + sm.mix.red[3][0][r_loc][q4 + k])
                   + (sm.mix.red[4][0][r_loc][q4 + k] + sm.mix.red[5][0][r_loc][q4 + k]
                    + sm.mix.red[6][0][r_loc][q4 + k] + sm.mix.red[7][0][r_loc][q4 + k]);
            }
            const v2i pk = {(int)(f2bf(v[0]) | (f2bf(v[1]) << 16)), (int)(f2bf(v[2]) | (f2bf(v[3]) << 16))};
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rz, (uint32_t)(((m_start + r_loc) * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 2), 0, A_SC1);
          }
          const int m_rem1 = min(16, m_end - (m_start + 16));
          if (lane < m_rem1 * 4) {
            const int r_loc = lane >> 2, q4 = (lane & 3) * 4;
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
              v[k] = (sm.mix.red[0][1][r_loc][q4 + k] + sm.mix.red[1][1][r_loc][q4 + k]
                    + sm.mix.red[2][1][r_loc][q4 + k] + sm.mix.red[3][1][r_loc][q4 + k])
                   + (sm.mix.red[4][1][r_loc][q4 + k] + sm.mix.red[5][1][r_loc][q4 + k]
                    + sm.mix.red[6][1][r_loc][q4 + k] + sm.mix.red[7][1][r_loc][q4 + k]);
            }
            const v2i pk = {(int)(f2bf(v[0]) | (f2bf(v[1]) << 16)), (int)(f2bf(v[2]) | (f2bf(v[3]) << 16))};
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rz, (uint32_t)(((m_start + 16 + r_loc) * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 2), 0, A_SC1);
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          if (lane == 0) {
            const int grp = b & 7;
            if (atomicAdd(bank + PF_OFF_WOA_CNT + grp * 16, 1u) + 1u == (unsigned)(LT_WOA_WGS / 8)) {
              __builtin_amdgcn_raw_buffer_store_b32(
                  (int)epoch, rsrc(bank + PF_OFF_WOA_RDY), (uint32_t)(grp * 64), 0, A_SC1);
            }
          }
        }
      }
    }
    bar();
  } else if (b >= 256 && b < 256 + AR_MIX_SPLITS) {
    // WGs 256..275: attn_hc mix_stats + Sinkhorn IN PARALLEL with wo_a!
    run_mhc_mix_stats_512t(
        lt.residual_in, lt.attn_hc_fn, lt.attn_hc_scale, lt.attn_hc_base,
        lt.attn_part_mix, lt.attn_part_sq,
        lt.attn_pre_out, lt.attn_post_buf, lt.attn_comb_buf,
        bank, PF_OFF_AMIX_DONE, PF_OFF_AMIX_RDY,
        epoch, b - 256, p.M, ap.sinkhorn_iters, ap.rms_eps, ap.hc_eps,
        tid, wave, lane, sm.mix.red, s_sq_red, s_is_last);
    bar();
  } else if (b == (IS_M1 ? 298 : 580)) {
    // Dedicated obank zeroing WG (298 for 304-WG IS_M1, 550 for 608-WG -> ZERO overlap with Stage 0/1 WGs!)
    const auto r_obank = rsrc(p.pflags + (par ^ 1) * PF_BANK_STRIDE);
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_RTR_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_XQ_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_SH_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_RDY_CNT * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_FIN_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_MIX_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_GU_Q * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_DN_Q * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AMIX_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_ACONS_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AF_QN_DONE_Z * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AF_CLAIM_Z * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_DN_FIN_Z * 4), 0, A_SC1);
    }
    if (tid < DN_TILES_PER_GRP) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_COL_DONE + tid * 16) * 4), 0, A_SC1);
    }
    if (tid < 384) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_GU_DONE + tid * 8) * 4), 0, A_SC1);
    }
    if (tid < 128) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_WOA_SK + tid) * 4), 0, A_SC1);
    }
    if (tid < 8) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_WOA_CNT + tid * 16) * 4), 0, A_SC1);
    }
    if (tid < 16 * GU_TILES_PER_GRP) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_GU_PAIR + tid) * 4), 0, A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), 0, A_SC1);
    }
  } else if constexpr (IS_M1) {
    if (b == 299) {
      // Dedicated IS_M1 wo_a barrier WG (299 -> ZERO overlap with mix_wg0=277..296 and obank=298!)
      if (tid < LT_WOA_WGS) {
        const uint32_t foff = (uint32_t)(tid * 4);
        unsigned f = (unsigned)BLD1(rsrc(bank + PF_OFF_WOA_M1FLG), foff, A_SC1);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(rsrc(bank + PF_OFF_WOA_M1FLG), foff, A_SC1);
        }
      }
      bar();
      if (tid < 8) {
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_OFF_WOA_RDY), (uint32_t)(tid * 64), 0, A_SC1);
      }
    }
  }
  if (IS_M1 ? (b < LT_NTILE_PROD) : (b >= 276 && b < 276 + LT_NTILE_PROD)) {
    // Disjoint t=0 Stage 0b: preloads ALL 10.5 MB wo_b_pack into VGPRs IN PARALLEL with wo_a!
    const int tb = IS_M1 ? b : (b - 276);  // 0..159
    constexpr int NKB = LT_O_Z / 128;  // 16
    constexpr int NC  = NKB / 8;       // 2
    const auto rx  = rsrc(lt.z_buf);
    const auto rw0 = rsrc(lt.wo_b_pack + (size_t)(2 * tb + 0) * NKB * 2048);
    const auto rw1 = rsrc(lt.wo_b_pack + (size_t)(2 * tb + 1) * NKB * 2048);
    const auto rs  = rsrc(lt.wo_b_scale + (size_t)tb * (LT_O_Z / 32));
    const int kb0  = wave * NC;

    v4i w00   = BLD(rw0, kb0 * 2048 + lane * 16 + 0, A_W);
    v4i w10   = BLD(rw1, kb0 * 2048 + lane * 16 + 0, A_W);
    v4i w01   = BLD(rw0, kb0 * 2048 + lane * 16 + 1024, A_W);
    v4i w11   = BLD(rw1, kb0 * 2048 + lane * 16 + 1024, A_W);
    v4i w00_1, w10_1, w01_1, w11_1;
    if constexpr (NMT == 1 && NC > 1) {
      w00_1 = BLD(rw0, (kb0 + 1) * 2048 + lane * 16 + 0, A_W);
      w10_1 = BLD(rw1, (kb0 + 1) * 2048 + lane * 16 + 0, A_W);
      w01_1 = BLD(rw0, (kb0 + 1) * 2048 + lane * 16 + 1024, A_W);
      w11_1 = BLD(rw1, (kb0 + 1) * 2048 + lane * 16 + 1024, A_W);
    }
    v4i ws_cur = BLD(rs, kb0 * 16, 0);
    v4i ws_nxt = (NC > 1) ? BLD(rs, (kb0 + 1) * 16, 0) : ws_cur;
    if constexpr (IS_M1) {
      if (tid == 0) {
        const auto r_rdy = rsrc(bank + PF_OFF_WOA_RDY);
        const uint32_t roff = (uint32_t)((tb & 7) * 64);
        unsigned rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        for (int spin = 0; rv != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        }
      }
      bar();
      inv_l1();
      // Wave-aligned in-LDS reduction of SK=4 partials -> s_z_m1[wave*256 .. +255]
      const auto rp = rsrc(lt.woa_sk_part);
      if constexpr (TP_DEG == 4) {
        const int k_idx = wave * 256 + lane * 4;
        v4f sp0 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)0 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp1 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)1 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp2 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)2 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp3 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)3 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sv = (sp0 + sp1) + (sp2 + sp3);
        *reinterpret_cast<v2i*>(&s_z_m1[k_idx]) = (v2i){
            (int)(f2bf(sv[0]) | (f2bf(sv[1]) << 16)),
            (int)(f2bf(sv[2]) | (f2bf(sv[3]) << 16))
        };
      } else if (lane < 32) {
        const int k_idx = wave * 128 + lane * 4;
        v4f sp0 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)0 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp1 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)1 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp2 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)2 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp3 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)3 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sv = (sp0 + sp1) + (sp2 + sp3);
        *reinterpret_cast<v2i*>(&s_z_m1[k_idx]) = (v2i){
            (int)(f2bf(sv[0]) | (f2bf(sv[1]) << 16)),
            (int)(f2bf(sv[2]) | (f2bf(sv[3]) << 16))
        };
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      __builtin_amdgcn_wave_barrier();
    } else {
      // Spin on 8 striped wo_a group ready flags
      if (tid < 8) {
        const auto r_rdy = rsrc(bank + PF_OFF_WOA_RDY);
        const uint32_t roff = (uint32_t)(tid * 64);
        unsigned rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        for (int spin = 0; rv != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        }
      }
      bar();
      inv_l1();
    }

    int xb[NMT];
    v4f acc0[NMT], acc1[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int rc = (t * 16 + lane16 < p.M) ? (t * 16 + lane16) : 0;
      xb[t] = (rc * LT_O_Z + kg * 8) * 2;
      acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }
    if constexpr (NMT == 1) {
#pragma unroll
      for (int i = 0; i < NC; i++) {
        const int kb = kb0 + i;
        v4i x0, x1, x2, x3;
        if constexpr (IS_M1) {
          const int ks = kb * 128 + kg * 8;
          x0 = *reinterpret_cast<const v4i*>(&s_z_m1[ks + 0]);
          x1 = *reinterpret_cast<const v4i*>(&s_z_m1[ks + 32]);
          x2 = *reinterpret_cast<const v4i*>(&s_z_m1[ks + 64]);
          x3 = *reinterpret_cast<const v4i*>(&s_z_m1[ks + 96]);
        } else {
          const int xk = xb[0] + kb * 256;
          x0 = BLD(rx, xk + 0, 0); x1 = BLD(rx, xk + 64, 0);
          x2 = BLD(rx, xk + 128, 0); x3 = BLD(rx, xk + 192, 0);
        }
        const v4i ws_i = (i == 0) ? ws_cur : ws_nxt;
        const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
        const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);
        v4f p0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(w00.x), (v4f){0,0,0,0});
        p0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(w00.y), p0);
        v4f p1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(w00.z), (v4f){0,0,0,0});
        p1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(w00.w), p1);
        if (i + 1 < NC) w00 = w00_1;
        v4f q0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(w10.x), (v4f){0,0,0,0});
        q0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(w10.y), q0);
        v4f q1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(w10.z), (v4f){0,0,0,0});
        q1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(w10.w), q1);
        if (i + 1 < NC) w10 = w10_1;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc0[0][r] += p0[r] * s0 + p1[r] * s1;
          acc1[0][r] += q0[r] * s0 + q1[r] * s1;
        }
        p0 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(w01.x), (v4f){0,0,0,0});
        p0 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(w01.y), p0);
        p1 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(w01.z), (v4f){0,0,0,0});
        p1 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(w01.w), p1);
        if (i + 1 < NC) w01 = w01_1;
        q0 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(w11.x), (v4f){0,0,0,0});
        q0 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(w11.y), q0);
        q1 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(w11.z), (v4f){0,0,0,0});
        q1 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(w11.w), q1);
        if (i + 1 < NC) w11 = w11_1;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc0[0][r] += p0[r] * s2 + p1[r] * s3;
          acc1[0][r] += q0[r] * s2 + q1[r] * s3;
        }
      }
    } else if constexpr (NMT == 3) {
#pragma nounroll
      for (int i = 0; i < NC; i++) {
        const int kb = kb0 + i;
        const v4i ws_i = (i == 0) ? ws_cur : ws_nxt;
        const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
        const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);
        {
          const v4s bw0 = unpack_fp8x4_bf16(w00.x), bw1 = unpack_fp8x4_bf16(w00.y);
          const v4s bw2 = unpack_fp8x4_bf16(w00.z), bw3 = unpack_fp8x4_bf16(w00.w);
          if (i + 1 < NC) w00 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 0, 2);
          const v4s cw0 = unpack_fp8x4_bf16(w10.x), cw1 = unpack_fp8x4_bf16(w10.y);
          const v4s cw2 = unpack_fp8x4_bf16(w10.z), cw3 = unpack_fp8x4_bf16(w10.w);
          if (i + 1 < NC) w10 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 0, 2);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            const v4i x0 = BLD(rx, xb[t] + kb * 256 + 0, 0);
            const v4i x1 = BLD(rx, xb[t] + kb * 256 + 64, 0);
            v4f p0 = mfma_bf16(lo_bf4(x0), bw0, (v4f){0,0,0,0}); p0 = mfma_bf16(hi_bf4(x0), bw1, p0);
            v4f p1 = mfma_bf16(lo_bf4(x1), bw2, (v4f){0,0,0,0}); p1 = mfma_bf16(hi_bf4(x1), bw3, p1);
            acc0[t] += p0 * s0 + p1 * s1;
            v4f q0 = mfma_bf16(lo_bf4(x0), cw0, (v4f){0,0,0,0}); q0 = mfma_bf16(hi_bf4(x0), cw1, q0);
            v4f q1 = mfma_bf16(lo_bf4(x1), cw2, (v4f){0,0,0,0}); q1 = mfma_bf16(hi_bf4(x1), cw3, q1);
            acc1[t] += q0 * s0 + q1 * s1;
          }
        }
        {
          const v4s bw0 = unpack_fp8x4_bf16(w01.x), bw1 = unpack_fp8x4_bf16(w01.y);
          const v4s bw2 = unpack_fp8x4_bf16(w01.z), bw3 = unpack_fp8x4_bf16(w01.w);
          if (i + 1 < NC) w01 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 1024, 2);
          const v4s cw0 = unpack_fp8x4_bf16(w11.x), cw1 = unpack_fp8x4_bf16(w11.y);
          const v4s cw2 = unpack_fp8x4_bf16(w11.z), cw3 = unpack_fp8x4_bf16(w11.w);
          if (i + 1 < NC) w11 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 1024, 2);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            const v4i x2 = BLD(rx, xb[t] + kb * 256 + 128, 0);
            const v4i x3 = BLD(rx, xb[t] + kb * 256 + 192, 0);
            v4f p2 = mfma_bf16(lo_bf4(x2), bw0, (v4f){0,0,0,0}); p2 = mfma_bf16(hi_bf4(x2), bw1, p2);
            v4f p3 = mfma_bf16(lo_bf4(x3), bw2, (v4f){0,0,0,0}); p3 = mfma_bf16(hi_bf4(x3), bw3, p3);
            acc0[t] += p2 * s2 + p3 * s3;
            v4f q2 = mfma_bf16(lo_bf4(x2), cw0, (v4f){0,0,0,0}); q2 = mfma_bf16(hi_bf4(x2), cw1, q2);
            v4f q3 = mfma_bf16(lo_bf4(x3), cw2, (v4f){0,0,0,0}); q3 = mfma_bf16(hi_bf4(x3), cw3, q3);
            acc1[t] += q2 * s2 + q3 * s3;
          }
        }
      }
    } else {
#pragma nounroll
      for (int i = 0; i < NC; i++) {
        const int kb = kb0 + i;
        const v4i ws_i = (i == 0) ? ws_cur : ws_nxt;
        const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
        const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);
        {
          v4i x0_a[NMT], x1_a[NMT];
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            x0_a[t] = BLD(rx, xb[t] + kb * 256 + 0, 0);
            x1_a[t] = BLD(rx, xb[t] + kb * 256 + 64, 0);
          }
          {
            const v4s bw0 = unpack_fp8x4_bf16(w00.x), bw1 = unpack_fp8x4_bf16(w00.y);
            const v4s bw2 = unpack_fp8x4_bf16(w00.z), bw3 = unpack_fp8x4_bf16(w00.w);
            if (i + 1 < NC) w00 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 0, 2);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f p0 = mfma_bf16(lo_bf4(x0_a[t]), bw0, (v4f){0,0,0,0});
              p0 = mfma_bf16(hi_bf4(x0_a[t]), bw1, p0);
              v4f p1 = mfma_bf16(lo_bf4(x1_a[t]), bw2, (v4f){0,0,0,0});
              p1 = mfma_bf16(hi_bf4(x1_a[t]), bw3, p1);
#pragma unroll
              for (int r = 0; r < 4; r++) acc0[t][r] += p0[r] * s0 + p1[r] * s1;
            }
          }
          {
            const v4s cw0 = unpack_fp8x4_bf16(w10.x), cw1 = unpack_fp8x4_bf16(w10.y);
            const v4s cw2 = unpack_fp8x4_bf16(w10.z), cw3 = unpack_fp8x4_bf16(w10.w);
            if (i + 1 < NC) w10 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 0, 2);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f q0 = mfma_bf16(lo_bf4(x0_a[t]), cw0, (v4f){0,0,0,0});
              q0 = mfma_bf16(hi_bf4(x0_a[t]), cw1, q0);
              v4f q1 = mfma_bf16(lo_bf4(x1_a[t]), cw2, (v4f){0,0,0,0});
              q1 = mfma_bf16(hi_bf4(x1_a[t]), cw3, q1);
#pragma unroll
              for (int r = 0; r < 4; r++) acc1[t][r] += q0[r] * s0 + q1[r] * s1;
            }
          }
        }
        {
          v4i x2_a[NMT], x3_a[NMT];
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            x2_a[t] = BLD(rx, xb[t] + kb * 256 + 128, 0);
            x3_a[t] = BLD(rx, xb[t] + kb * 256 + 192, 0);
          }
          {
            const v4s bw0 = unpack_fp8x4_bf16(w01.x), bw1 = unpack_fp8x4_bf16(w01.y);
            const v4s bw2 = unpack_fp8x4_bf16(w01.z), bw3 = unpack_fp8x4_bf16(w01.w);
            if (i + 1 < NC) w01 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 1024, 2);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f p0 = mfma_bf16(lo_bf4(x2_a[t]), bw0, (v4f){0,0,0,0});
              p0 = mfma_bf16(hi_bf4(x2_a[t]), bw1, p0);
              v4f p1 = mfma_bf16(lo_bf4(x3_a[t]), bw2, (v4f){0,0,0,0});
              p1 = mfma_bf16(hi_bf4(x3_a[t]), bw3, p1);
#pragma unroll
              for (int r = 0; r < 4; r++) acc0[t][r] += p0[r] * s2 + p1[r] * s3;
            }
          }
          {
            const v4s cw0 = unpack_fp8x4_bf16(w11.x), cw1 = unpack_fp8x4_bf16(w11.y);
            const v4s cw2 = unpack_fp8x4_bf16(w11.z), cw3 = unpack_fp8x4_bf16(w11.w);
            if (i + 1 < NC) w11 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 1024, 2);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f q0 = mfma_bf16(lo_bf4(x2_a[t]), cw0, (v4f){0,0,0,0});
              q0 = mfma_bf16(hi_bf4(x2_a[t]), cw1, q0);
              v4f q1 = mfma_bf16(lo_bf4(x3_a[t]), cw2, (v4f){0,0,0,0});
              q1 = mfma_bf16(hi_bf4(x3_a[t]), cw3, q1);
#pragma unroll
              for (int r = 0; r < 4; r++) acc1[t][r] += q0[r] * s2 + q1[r] * s3;
            }
          }
        }
      }
    }
    // Write wo_b partials to IPC buffer (or p.out scratch when skip_ar!)
    for (int t = 0; t < NMT; t++) {
      if (t > 0) bar();
      if constexpr (IS_M1) {
        if (kg == 0) {
          sm.mix.red[wave][0][0][lane16] = acc0[0][0];
          sm.mix.red[wave][1][0][lane16] = acc1[0][0];
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          sm.mix.red[wave][0][kg * 4 + r][lane16] = acc0[t][r];
          sm.mix.red[wave][1][kg * 4 + r][lane16] = acc1[t][r];
        }
      }
      bar();
      if constexpr (IS_M1) {
        if (wave == 0 && lane < 4) {
          const int q8 = lane, ti = q8 >> 1, h8 = q8 & 1;
          v4i pk;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
            const float s0 = (sm.mix.red[0][ti][0][c0] + sm.mix.red[1][ti][0][c0]
                            + sm.mix.red[2][ti][0][c0] + sm.mix.red[3][ti][0][c0])
                           + (sm.mix.red[4][ti][0][c0] + sm.mix.red[5][ti][0][c0]
                            + sm.mix.red[6][ti][0][c0] + sm.mix.red[7][ti][0][c0]);
            const float s1 = (sm.mix.red[0][ti][0][c1] + sm.mix.red[1][ti][0][c1]
                            + sm.mix.red[2][ti][0][c1] + sm.mix.red[3][ti][0][c1])
                           + (sm.mix.red[4][ti][0][c1] + sm.mix.red[5][ti][0][c1]
                            + sm.mix.red[6][ti][0][c1] + sm.mix.red[7][ti][0][c1]);
            pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
          }
          if (do_ar) {
            const uint32_t off = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + (tb * 32 + q8 * 8) * 2);
#pragma nounroll
            for (int peer = 0; peer < ap.tp; peer++) {
              const auto rp = rsrc(ap.ipc[peer]);
              if (peer == ap.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SC1);
              else __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SYS);
            }
          } else {
            const uint32_t off = (uint32_t)((tb * 32 + q8 * 8) * 2);
            __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.out), off, 0, A_SC1);
          }
        }
      } else {
        const int m_cur = t * 16;
        const int m_rem = min(16, p.M - m_cur);
        for (int r_loc = wave; r_loc < m_rem; r_loc += 8) {
          if (lane < 4) {
            const int q8 = lane, ti = q8 >> 1, h8 = q8 & 1;
            v4i pk;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
              const float s0 = (sm.mix.red[0][ti][r_loc][c0] + sm.mix.red[1][ti][r_loc][c0]
                              + sm.mix.red[2][ti][r_loc][c0] + sm.mix.red[3][ti][r_loc][c0])
                             + (sm.mix.red[4][ti][r_loc][c0] + sm.mix.red[5][ti][r_loc][c0]
                              + sm.mix.red[6][ti][r_loc][c0] + sm.mix.red[7][ti][r_loc][c0]);
              const float s1 = (sm.mix.red[0][ti][r_loc][c1] + sm.mix.red[1][ti][r_loc][c1]
                              + sm.mix.red[2][ti][r_loc][c1] + sm.mix.red[3][ti][r_loc][c1])
                             + (sm.mix.red[4][ti][r_loc][c1] + sm.mix.red[5][ti][r_loc][c1]
                              + sm.mix.red[6][ti][r_loc][c1] + sm.mix.red[7][ti][r_loc][c1]);
              pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
            }
            if (do_ar) {
              const uint32_t off = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + ((m_cur + r_loc) * H + tb * 32 + q8 * 8) * 2);
#pragma nounroll
              for (int peer = 0; peer < ap.tp; peer++) {
                const auto rp = rsrc(ap.ipc[peer]);
                if (peer == ap.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SC1);
                else __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SYS);
              }
            } else {
              const uint32_t off = (uint32_t)(((m_cur + r_loc) * H + tb * 32 + q8 * 8) * 2);
              __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.out), off, 0, A_SC1);
            }
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      if (do_ar) {
        const uint32_t foff = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + AR_FLAG_OFF + tb * 64);
#pragma nounroll
        for (int peer = 0; peer < ap.tp; peer++) {
          const auto rp = rsrc(ap.ipc[peer]);
          if (peer == ap.rank) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SC1);
          else __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SYS);
        }
      } else {
        __builtin_amdgcn_raw_buffer_store_b32((int)ep31, rsrc(bank), (uint32_t)((PF_OFF_GU_RDY + tb * 8) * 4), 0, A_SC1);
      }
    }
    bar();
  } else if (IS_M1 ? (b >= 160 && b < 200) : (b >= 436 && b < 436 + (min(M_u, 14) * AR_P4_STRIPES))) {
    if constexpr (IS_M1) {
      // IS_M1: 40-chunk consumer on WGs 160..199 (1-WG/CU with wo_b WGs 0..159 -> ZERO deadlock with Stage 1!)
      if (tid < 64) {
        const int ch = b - 160;  // 0..39
        const int col2 = ch * 128 + tid * 2;
        const uint32_t g_pk = *reinterpret_cast<const uint32_t*>(lt.post_attn_nw + col2);
        uint32_t r_pk[4];
#pragma unroll
        for (int j = 0; j < 4; j++) r_pk[j] = *reinterpret_cast<const uint32_t*>(lt.residual_in + (size_t)j * H + col2);
        // Wait on ONLY 4 wo_b tiles (4*tp <= 16 flags!)
        const int n_src = do_ar ? ap.tp : 1;
        const int n_flags = n_src * 4;
        const int tile0 = ch * 4;
        if (tid < n_flags) {
          const int si = tid >> 2;
          const int tl = tile0 + (tid & 3);
          if (do_ar) {
            const bool is_self = (si == ap.rank);
            const uint32_t foff = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + si * AR_PEER_STRIDE + AR_FLAG_OFF + tl * 64);
            const auto r_loc = rsrc(ap.ipc[ap.rank]);
            unsigned f = is_self ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
            for (int spin = 0; f != epoch; spin++) {
              if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
              if (spin >= 128) __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              f = is_self ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
            }
          } else {
            const uint32_t foff = (uint32_t)((PF_OFF_GU_RDY + tl * 8) * 4);
            const unsigned target = ep31;
            unsigned f = (unsigned)BLD1(rsrc(bank), foff, A_SC1);
            for (int spin = 0; f != target; spin++) {
              if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
              if (spin >= 128) __builtin_amdgcn_s_sleep(1);
              f = (unsigned)BLD1(rsrc(bank), foff, A_SC1);
            }
          }
        }
        __builtin_amdgcn_wave_barrier();
        if (tid == 0) {
          unsigned mr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_AMIX_RDY * 4), A_SC1);
          for (int spin = 0; mr != epoch; spin++) {
            if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
            if (spin >= 128) __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            mr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_AMIX_RDY * 4), A_SC1);
          }
        }
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        inv_l1();
        const v4f pv_v  = __builtin_bit_cast(v4f, BLD(rsrc(lt.attn_post_buf), 0u, A_SC1));
        const v4f prv_v = __builtin_bit_cast(v4f, BLD(rsrc(lt.attn_pre_out),  0u, A_SC1));
        const auto r_comb = rsrc(lt.attn_comb_buf);
        const v4f c0_v = __builtin_bit_cast(v4f, BLD(r_comb,  0u, A_SC1));
        const v4f c1_v = __builtin_bit_cast(v4f, BLD(r_comb, 16u, A_SC1));
        const v4f c2_v = __builtin_bit_cast(v4f, BLD(r_comb, 32u, A_SC1));
        const v4f c3_v = __builtin_bit_cast(v4f, BLD(r_comb, 48u, A_SC1));
        float y0 = 0.f, y1 = 0.f;
        if (do_ar) {
          const auto r_loc = rsrc(ap.ipc[ap.rank]);
#pragma nounroll
          for (int si = 0; si < ap.tp; si++) {
            const uint32_t off0 = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + si * AR_PEER_STRIDE + col2 * 2);
            const uint32_t pk = (si == ap.rank) ? (uint32_t)BLD1(r_loc, off0, A_SC1) : (uint32_t)BLD1(r_loc, off0, A_SYS);
            y0 += bf2f(pk & 0xffffu); y1 += bf2f(pk >> 16);
          }
          y0 = bf2f(f2bf(y0)); y1 = bf2f(f2bf(y1));
        } else {
          const uint32_t pk = (uint32_t)BLD1(rsrc(p.out), (uint32_t)(col2 * 2), A_SC1);
          y0 = bf2f(pk & 0xffffu); y1 = bf2f(pk >> 16);
        }
        const float rf00 = bf2f(r_pk[0] & 0xffffu), rf01 = bf2f(r_pk[0] >> 16);
        const float rf10 = bf2f(r_pk[1] & 0xffffu), rf11 = bf2f(r_pk[1] >> 16);
        const float rf20 = bf2f(r_pk[2] & 0xffffu), rf21 = bf2f(r_pk[2] >> 16);
        const float rf30 = bf2f(r_pk[3] & 0xffffu), rf31 = bf2f(r_pk[3] >> 16);
        float c0 = 0.f, c1 = 0.f;
        uint32_t res_out_pk[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float pv = pv_v[i], prv = prv_v[i];
          const float v0 = fmaf(pv, y0, fmaf(c0_v[i], rf00, fmaf(c1_v[i], rf10, fmaf(c2_v[i], rf20, c3_v[i] * rf30))));
          const float v1 = fmaf(pv, y1, fmaf(c0_v[i], rf01, fmaf(c1_v[i], rf11, fmaf(c2_v[i], rf21, c3_v[i] * rf31))));
          const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
          res_out_pk[i] = (b0 | (b1 << 16));
          c0 = fmaf(prv, bf2f(b0), c0); c1 = fmaf(prv, bf2f(b1), c1);
        }
        const float cf0 = bf2f(f2bf(c0)), cf1 = bf2f(f2bf(c1));
        const float ch_ss = wave_sum64(cf0 * cf0 + cf1 * cf1);
        const int ss_row_off = par * AR_MAX_ROWS * AR_P4_STRIPES;
        const auto r_ssb = rsrc(lt.attn_ss_buf);
        const auto r_sst = rsrc(lt.attn_ss_tag);
        if (tid == 0) {
          __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ch_ss), r_ssb, (uint32_t)((ss_row_off + ch) * 4), 0, A_SC1);
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_sst, (uint32_t)((ss_row_off + ch) * 64), 0, A_SC1);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __builtin_amdgcn_raw_buffer_store_b32((int)res_out_pk[i], rsrc(lt.res_after_attn), (uint32_t)(((size_t)i * H + col2) * 2), 0, A_SC1);
        }
        float val = 0.f;
        if (tid < 40) {
          unsigned tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + tid) * 64), A_SC1);
          for (int spin = 0; tag != epoch; spin++) {
            if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
            if (spin >= 128) __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + tid) * 64), A_SC1);
          }
          val = __int_as_float(BLD1(r_ssb, (uint32_t)((ss_row_off + tid) * 4), A_SC1));
        }
        const float inv_rms = rsqrtf(wave_sum64(val) / (float)H + lt.post_attn_eps);
        const uint32_t n0 = f2bf(cf0 * inv_rms * bf2f(g_pk & 0xffffu));
        const uint32_t n1 = f2bf(cf1 * inv_rms * bf2f(g_pk >> 16));
        __builtin_amdgcn_raw_buffer_store_b32((int)(n0 | (n1 << 16)), rsrc(lt.ffn_in), (uint32_t)(col2 * 2), 0, A_SC1);
        const float f0 = bf2f(n0), f1 = bf2f(n1);
        float am = fmaxf(fabsf(f0), fabsf(f1));
        am = dpp_max_xor1(am); am = dpp_max_xor2(am);
        am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
        am = fmaxf(am, __shfl_xor(am, 16)); am = fmaxf(am, __shfl_xor(am, 32));
        const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
        const float inv = fast_rcpf(sc);
        if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rsrc(p.xs_eo), (uint32_t)(ch * 4), 0, A_SC1);
        const uint32_t q_pair = __builtin_amdgcn_cvt_pk_fp8_f32(f0 * inv, f1 * inv, 0, false);
        const int kb_q = tid >> 4, l16_q = tid & 15, kg_q = l16_q >> 2, sub_q = l16_q & 3;
        uint32_t ev4 = (q_pair & 0xffu) << (sub_q * 8), od4 = ((q_pair >> 8) & 0xffu) << (sub_q * 8);
        ev4 |= __shfl_xor(ev4, 1); ev4 |= __shfl_xor(ev4, 2);
        od4 |= __shfl_xor(od4, 1); od4 |= __shfl_xor(od4, 2);
        if (sub_q == 0) {
          const size_t base = (size_t)ch * 32 + (kg_q * 4 + kb_q) * 2;
          __builtin_amdgcn_raw_buffer_store_b64((v2u){ev4, od4}, rsrc(p.xq_eo), (uint32_t)(base * 4), 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        if (tid == 0) {
          if (atomicAdd(bank + PF_OFF_ACONS_DONE, 1u) + 1u == 40u) {
#pragma unroll
            for (int si = 0; si < 8; si++) {
              __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_OFF_ATTN_DONE), (uint32_t)(si * 64), 0, A_SC1);
            }
          }
        }
      }
      bar();
    } else {
    // WGs 160..160+row_step*10-1 (<= 300 < 304 CUs = 100% 1-WG/CU!):
    // MULTI-WAVE PARALLEL ROWS (up to 4 waves/WG = 1 wave64/row, ZERO serial row loop, deferred res_out stores!)
    const int ac_id = b - 436;
    const int row_base = ac_id / AR_P4_STRIPES;
    const int s10   = ac_id - row_base * AR_P4_STRIPES;
    const int row_step = min(M_u, 14);
    const int my_m = row_base + wave * row_step;
    const int n_waves_row = (M_u + row_step - 1) / row_step;
    if (wave < (TP_DEG == 8 ? 2 : 1)) {
      const int n_src = do_ar ? ap.tp : 1;
      const int n_flags = n_src * 16;
      const int tile0 = s10 * 16;
      const int flg_id = wave * 64 + lane;
      if (flg_id < n_flags) {
        const int si = flg_id >> 4;
        const int tl = tile0 + (flg_id & 15);
        if (do_ar) {
          const bool is_self = (si == ap.rank);
          const uint32_t foff = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + si * AR_PEER_STRIDE + AR_FLAG_OFF + tl * 64);
          const auto r_loc = rsrc(ap.ipc[ap.rank]);
          unsigned f = is_self ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
          for (int spin = 0; f != epoch; spin++) {
            if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
            if (spin >= 256) __builtin_amdgcn_s_sleep(1);
            f = is_self ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
          }
        } else {
          const uint32_t foff = (uint32_t)((PF_OFF_GU_RDY + tl * 8) * 4);
          const unsigned target = ep31;
          unsigned f = (unsigned)BLD1(rsrc(bank), foff, A_SC1);
          for (int spin = 0; f != target; spin++) {
            if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
            if (spin >= 256) __builtin_amdgcn_s_sleep(1);
            f = (unsigned)BLD1(rsrc(bank), foff, A_SC1);
          }
        }
      }
      if (wave == 0 && lane == 0) {
        unsigned mr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_AMIX_RDY * 4), A_SC1);
        for (int spin = 0; mr != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 256) __builtin_amdgcn_s_sleep(1);
          mr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_AMIX_RDY * 4), A_SC1);
        }
      }
    }
    bar();
    if (wave < n_waves_row && my_m < M_u) {
      const uint32_t col_byte = (uint32_t)((s10 * 512 + lane * 8) * 2);
      inv_l1();
      const auto r_res_in = rsrc(lt.residual_in);
      const v4i rr0 = BLD(r_res_in, (uint32_t)(((size_t)my_m * 4 + 0) * H * 2) + col_byte, 0);
      const v4i rr1 = BLD(r_res_in, (uint32_t)(((size_t)my_m * 4 + 1) * H * 2) + col_byte, 0);
      const v4i rr2 = BLD(r_res_in, (uint32_t)(((size_t)my_m * 4 + 2) * H * 2) + col_byte, 0);
      const v4i rr3 = BLD(r_res_in, (uint32_t)(((size_t)my_m * 4 + 3) * H * 2) + col_byte, 0);
      const v4f pv_v  = __builtin_bit_cast(v4f, BLD(rsrc(lt.attn_post_buf), (uint32_t)(my_m * 16), A_SC1));
      const v4f prv_v = __builtin_bit_cast(v4f, BLD(rsrc(lt.attn_pre_out),  (uint32_t)(my_m * 16), A_SC1));
      const auto r_comb = rsrc(lt.attn_comb_buf);
      const v4f c0_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((my_m * 16 + 0) * 4), A_SC1));
      const v4f c1_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((my_m * 16 + 4) * 4), A_SC1));
      const v4f c2_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((my_m * 16 + 8) * 4), A_SC1));
      const v4f c3_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((my_m * 16 + 12) * 4), A_SC1));

      v4i y_v;
      if (do_ar) {
        const auto r_loc = rsrc(ap.ipc[ap.rank]);
        const uint32_t base_off = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + (size_t)my_m * H * 2) + col_byte;
        float yf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        auto acc_v = [&](const v4i& v) {
          yf[0] += bf2f((uint32_t)v[0] & 0xffffu); yf[1] += bf2f((uint32_t)v[0] >> 16);
          yf[2] += bf2f((uint32_t)v[1] & 0xffffu); yf[3] += bf2f((uint32_t)v[1] >> 16);
          yf[4] += bf2f((uint32_t)v[2] & 0xffffu); yf[5] += bf2f((uint32_t)v[2] >> 16);
          yf[6] += bf2f((uint32_t)v[3] & 0xffffu); yf[7] += bf2f((uint32_t)v[3] >> 16);
        };
#pragma unroll
        for (int si = 0; si < TP_DEG; si++) {
          if (si < ap.tp) {
            const v4i v = (si == ap.rank)
                ? BLD(r_loc, base_off + (uint32_t)si * AR_PEER_STRIDE, A_SC1)
                : BLD(r_loc, base_off + (uint32_t)si * AR_PEER_STRIDE, A_SYS);
            acc_v(v);
          }
        }
        y_v = {
          (int)(f2bf(yf[0]) | (f2bf(yf[1]) << 16)),
          (int)(f2bf(yf[2]) | (f2bf(yf[3]) << 16)),
          (int)(f2bf(yf[4]) | (f2bf(yf[5]) << 16)),
          (int)(f2bf(yf[6]) | (f2bf(yf[7]) << 16)),
        };
      } else {
        y_v = BLD(rsrc(p.out), (uint32_t)((size_t)my_m * H * 2) + col_byte, A_SC1);
      }

      float c_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma nounroll
      for (int i = 0; i < 4; i++) {
        const float pv = pv_v[i], prv = prv_v[i];
        const float cv0 = c0_v[i], cv1 = c1_v[i], cv2 = c2_v[i], cv3 = c3_v[i];
        v4i out_r;
#pragma unroll
        for (int w = 0; w < 4; w++) {
          const uint32_t yw = (uint32_t)y_v[w];
          const float v0 = pv * bf2f(yw & 0xffffu)
              + cv0 * bf2f((uint32_t)rr0[w] & 0xffffu) + cv1 * bf2f((uint32_t)rr1[w] & 0xffffu)
              + cv2 * bf2f((uint32_t)rr2[w] & 0xffffu) + cv3 * bf2f((uint32_t)rr3[w] & 0xffffu);
          const float v1 = pv * bf2f(yw >> 16)
              + cv0 * bf2f((uint32_t)rr0[w] >> 16) + cv1 * bf2f((uint32_t)rr1[w] >> 16)
              + cv2 * bf2f((uint32_t)rr2[w] >> 16) + cv3 * bf2f((uint32_t)rr3[w] >> 16);
          const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
          out_r[w] = (int)(b0 | (b1 << 16));
          c_acc[2 * w]     += prv * bf2f(b0);
          c_acc[2 * w + 1] += prv * bf2f(b1);
        }
        __builtin_amdgcn_raw_buffer_store_b128(out_r, rsrc(lt.res_after_attn), (uint32_t)(((size_t)my_m * 4 + i) * H * 2) + col_byte, 0, A_SC1);
      }

      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        c_acc[k] = bf2f(f2bf(c_acc[k]));
        ss += c_acc[k] * c_acc[k];
      }
      ss = wave_sum64(ss);
      const auto r_ssb = rsrc(lt.attn_ss_buf);
      const auto r_sst = rsrc(lt.attn_ss_tag);
      const int ss_row_off = (par * AR_MAX_ROWS + my_m) * AR_P4_STRIPES;
      if (lane == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ss), r_ssb, (uint32_t)((ss_row_off + s10) * 4), 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_sst, (uint32_t)((ss_row_off + s10) * 64), 0, A_SC1);
      }
      float stripe_ss = 0.f;
      if (lane < AR_P4_STRIPES) {
        unsigned tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + lane) * 64), A_SC1);
        for (int spin = 0; tag != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 256) __builtin_amdgcn_s_sleep(1);
          tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + lane) * 64), A_SC1);
        }
        stripe_ss = __int_as_float(BLD1(r_ssb, (uint32_t)((ss_row_off + lane) * 4), A_SC1));
      }
      const float tot_ss = wave_sum64(stripe_ss);
      const float inv_rms = rsqrtf(tot_ss / (float)H + lt.post_attn_eps);
      const v4i gw = BLD(rsrc(lt.post_attn_nw), col_byte, 0);
      v4i n_out;
      float nf[8];
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const uint32_t n0 = f2bf(c_acc[2 * w]     * inv_rms * bf2f((uint32_t)gw[w] & 0xffffu));
        const uint32_t n1 = f2bf(c_acc[2 * w + 1] * inv_rms * bf2f((uint32_t)gw[w] >> 16));
        n_out[w] = (int)(n0 | (n1 << 16));
        nf[2 * w] = bf2f(n0);
        nf[2 * w + 1] = bf2f(n1);
      }
      __builtin_amdgcn_raw_buffer_store_b128(n_out, rsrc(lt.ffn_in), (uint32_t)((size_t)my_m * H * 2) + col_byte, 0, A_SC1);
      float am = fmaxf(fmaxf(fabsf(nf[0]), fabsf(nf[1])), fmaxf(fabsf(nf[2]), fabsf(nf[3])));
      am = fmaxf(am, fmaxf(fmaxf(fabsf(nf[4]), fabsf(nf[5])), fmaxf(fabsf(nf[6]), fabsf(nf[7]))));
      am = dpp_max_xor1(am);
      am = dpp_max_xor2(am);
      am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0x124, 0xf, 0xf, true)));
      am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0x128, 0xf, 0xf, true)));
      const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
      const float inv = fast_rcpf(sc);
      const int k128 = s10 * 4 + (lane >> 4);
      if (lane16 == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rsrc(p.xs_eo), (uint32_t)(((size_t)my_m * NB_H128 + k128) * 4), 0, A_SC1);
      }
      const uint32_t q0 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[1] * inv, 0, false);
      const uint32_t q1 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[2] * inv, nf[3] * inv, 0, false);
      const uint32_t q2 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[5] * inv, 0, false);
      const uint32_t q3 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[6] * inv, nf[7] * inv, 0, false);
      const uint32_t ev4 = (q0 & 0xffu) | ((q1 & 0xffu) << 8) | ((q2 & 0xffu) << 16) | ((q3 & 0xffu) << 24);
      const uint32_t od4 = ((q0 >> 8) & 0xffu) | (((q1 >> 8) & 0xffu) << 8) | (((q2 >> 8) & 0xffu) << 16) | (((q3 >> 8) & 0xffu) << 24);
      const size_t base = ((size_t)my_m * NB_H128 + k128) * 32 + ((lane16 & 3) * 4 + (lane16 >> 2)) * 2;
      __builtin_amdgcn_raw_buffer_store_b64((v2u){ev4, od4}, rsrc(p.xq_eo), (uint32_t)(base * 4), 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
    bar();
    if (tid == 0) {
      if (atomicAdd(bank + PF_OFF_ACONS_DONE, 1u) + 1u == (unsigned)(row_step * AR_P4_STRIPES)) {
#pragma unroll
        for (int si = 0; si < 8; si++) {
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_OFF_ATTN_DONE), (uint32_t)(si * 64), 0, A_SC1);
        }
      }
    }
    }
  }

  // ==========================================================================
  // STAGE 0 -> STAGE 1 GATE:
  //   ONLY Stage 1 active WGs (b < stage1_end, <= 285 WGs) wait on PF_OFF_ATTN_DONE!
  //   Router WGs (b < n_rtr_wgs) PRELOAD ALL 5 router_w chunks (3.9 MB) into VGPRs BEFORE spinning
  //   on PF_OFF_ATTN_DONE -> router GEMM finishes in ~1.5 us once ffn_in arrives!
  //   All other 323+ WGs skip PF_OFF_ATTN_DONE and sleep directly on PF_OFF_P1_STR with s_sleep(4)!
  // ==========================================================================
  constexpr int rtr_rs = 10;
  const int n_rtr_wgs = (E_u / 16) * rtr_rs;  // 240 WGs for ALL NMT=1,2,3 (loads router_w ONCE for all M<=48!)
  const int has_sh    = (__builtin_amdgcn_readfirstlane(p.add_shared) && p.sh_w13_pack != nullptr && p.sh_w2_pack != nullptr) ? 1 : 0;
  constexpr bool stream_n1 = TP_DEG == 8 && NMT == 1 && !IS_M1;
  const int n_sh_wgs = has_sh ? (I / 16) * (stream_n1 ? 2 : 1) : 0;
  const int coord_wg  = n_rtr_wgs + n_sh_wgs;
  const int mix_wg0   = coord_wg + 1;
  const int stage1_end = mix_wg0 + AR_MIX_SPLITS;

  // ==========================================================================
  // STAGE 1 (MoE Phase 1 — pre_quantized = 1! Unified SK=10 Multi-MT Router + Shared GU + Coord + ffn_hc mix_stats!)
  // ==========================================================================
  if (b < n_rtr_wgs) {
    const int nt = b / 10;
    const int split = b - nt * 10;
    const int expert = nt * 16 + lane16;
    const int k0 = split * 512 + wave * 64 + kg * 8;
    const auto rx = rsrc(lt.ffn_in), rw = rsrc(p.router_w);
    if constexpr (IS_M1) {
      if (b >= 200 && tid == 0) {
        const uint32_t roff = (uint32_t)((b & 7) * 64);
        unsigned rv = (unsigned)BLD1(rsrc(bank + PF_OFF_WOA_RDY), roff, A_SC1);
        for (int spin = 0; rv != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          rv = (unsigned)BLD1(rsrc(bank + PF_OFF_WOA_RDY), roff, A_SC1);
        }
      }
      if (b >= 200) bar();
    }
    // Preload ALL router_w (ONLY 2 v4i = 8 VGPRs!) BEFORE spinning on PF_OFF_ATTN_DONE -> 100% hidden behind Stage 0!
    const v4i wv0 = BLD(rw, (expert * H + k0) * 2, 2);
    const v4i wv1 = BLD(rw, (expert * H + k0 + 32) * 2, 2);
    if (tid == 0) {
      const uint32_t off = (uint32_t)((b & 7) * 64);
      unsigned ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      for (int spin = 0; ad != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        __builtin_amdgcn_s_sleep(2);
        asm volatile("" ::: "memory");
        ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      }
    }
    bar();
    inv_l1();
#pragma nounroll
    for (int mt = 0; mt < NMT; mt++) {
      if (mt > 0) bar();
      const int row = min(mt * 16 + lane16, p.M - 1);
      const v4i av0 = BLD(rx, (row * H + k0) * 2, A_SC1);
      const v4i av1 = BLD(rx, (row * H + k0 + 32) * 2, A_SC1);
      v4f sum = mfma_bf16(lo_bf4(av0), lo_bf4(wv0), (v4f){0.f, 0.f, 0.f, 0.f});
      sum = mfma_bf16(hi_bf4(av0), hi_bf4(wv0), sum);
      sum = mfma_bf16(lo_bf4(av1), lo_bf4(wv1), sum);
      sum = mfma_bf16(hi_bf4(av1), hi_bf4(wv1), sum);
#pragma unroll
      for (int r = 0; r < 4; r++) sm.rtr.red[wave][kg * 4 + r][lane16] = sum[r];
      bar();
      if constexpr (IS_M1) {
        if (tid < 16) {
          float val = (sm.rtr.red[0][0][tid] + sm.rtr.red[1][0][tid] + sm.rtr.red[2][0][tid] + sm.rtr.red[3][0][tid])
                    + (sm.rtr.red[4][0][tid] + sm.rtr.red[5][0][tid] + sm.rtr.red[6][0][tid] + sm.rtr.red[7][0][tid]);
          __builtin_amdgcn_raw_buffer_store_b32(
              __float_as_int(val), rsrc(p.router_part),
              (uint32_t)(((size_t)split * (size_t)p.E + (size_t)(nt * 16 + tid)) * 4u), 0, A_SC1);
        }
      } else {
        if (tid < 256) {
          const int r16 = tid >> 4, c16 = tid & 15;
          const int outrow = mt * 16 + r16;
          if (outrow < p.M) {
            float val = (sm.rtr.red[0][r16][c16] + sm.rtr.red[1][r16][c16] + sm.rtr.red[2][r16][c16] + sm.rtr.red[3][r16][c16])
                      + (sm.rtr.red[4][r16][c16] + sm.rtr.red[5][r16][c16] + sm.rtr.red[6][r16][c16] + sm.rtr.red[7][r16][c16]);
            __builtin_amdgcn_raw_buffer_store_b32(
                __float_as_int(val), rsrc(p.router_part),
                (uint32_t)((((size_t)outrow * 10u + (size_t)split) * (size_t)p.E + (size_t)(nt * 16 + c16)) * 4u), 0, A_SC1);
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)((PF_OFF_RTR_FLAGS + b) * 4), 0, A_SC1);
  } else if (stream_n1 && b < n_rtr_wgs + n_sh_wgs) {
    shared_gu_pair<false>(p, lt, bank, epoch, b - n_rtr_wgs, b & 7, sm.sh.red[0]);
  } else if (b < n_rtr_wgs + n_sh_wgs) {
    if (tid == 0) {
      const uint32_t off = (uint32_t)((b & 7) * 64);
      unsigned ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      for (int spin = 0; ad != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        __builtin_amdgcn_s_sleep(2);
        asm volatile("" ::: "memory");
        ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      }
    }
    bar();
    inv_l1();
    constexpr int NG = I / 16;
    const int n16 = b - n_rtr_wgs;
    const int g_n16 = n16, u_n16 = NG + n16;
    const auto r_wg = rsrc(p.sh_w13_pack + (size_t)g_n16 * NB_H128 * 2048);
    const auto r_wu = rsrc(p.sh_w13_pack + (size_t)u_n16 * NB_H128 * 2048);
    const auto r_sg = rsrc(p.sh_s13_pack + (size_t)(g_n16 >> 1) * (NB_H128 * 4));
    const auto r_su = rsrc(p.sh_s13_pack + (size_t)(u_n16 >> 1) * (NB_H128 * 4));
    const auto r_x  = rsrc(lt.ffn_in);
#pragma nounroll
    for (int sh_mt = 0; sh_mt < NMT; sh_mt++) {
      if (sh_mt > 0) bar();
      const int rc = min(sh_mt * 16 + lane16, p.M - 1);
      const int x_base = (rc * H + kg * 8) * 2;
      v4f acc_g = {0,0,0,0}, acc_u = {0,0,0,0};
#pragma unroll 1
      for (int i = 0; i < 5; i++) {
        const int kb = wave * 5 + i;
        const int woff = kb * 2048 + lane * 16;
        const v4i wg0 = BLD(r_wg, woff, (NMT == 1) ? A_W : 0), wg1 = BLD(r_wg, woff + 1024, (NMT == 1) ? A_W : 0);
        const v4i wu0 = BLD(r_wu, woff, (NMT == 1) ? A_W : 0), wu1 = BLD(r_wu, woff + 1024, (NMT == 1) ? A_W : 0);
        const v4f wsg = __builtin_bit_cast(v4f, BLD(r_sg, kb * 16, 0));
        const v4f wsu = __builtin_bit_cast(v4f, BLD(r_su, kb * 16, 0));
        const int xk = x_base + kb * 256;
        const v4i x0 = BLD(r_x, xk + 0, A_SC1), x1 = BLD(r_x, xk + 64, A_SC1);
        const v4i x2 = BLD(r_x, xk + 128, A_SC1), x3 = BLD(r_x, xk + 192, A_SC1);
        v4f pg0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wg0.x), (v4f){0,0,0,0});
        pg0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wg0.y), pg0);
        v4f pg1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wg0.z), (v4f){0,0,0,0});
        pg1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wg0.w), pg1);
        v4f pg2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wg1.x), (v4f){0,0,0,0});
        pg2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wg1.y), pg2);
        v4f pg3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wg1.z), (v4f){0,0,0,0});
        pg3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wg1.w), pg3);
        v4f pu0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wu0.x), (v4f){0,0,0,0});
        pu0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wu0.y), pu0);
        v4f pu1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wu0.z), (v4f){0,0,0,0});
        pu1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wu0.w), pu1);
        v4f pu2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wu1.x), (v4f){0,0,0,0});
        pu2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wu1.y), pu2);
        v4f pu3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wu1.z), (v4f){0,0,0,0});
        pu3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wu1.w), pu3);
        acc_g += pg0 * wsg[0] + pg1 * wsg[1] + pg2 * wsg[2] + pg3 * wsg[3];
        acc_u += pu0 * wsu[0] + pu1 * wsu[1] + pu2 * wsu[2] + pu3 * wsu[3];
      }
#pragma unroll
      for (int r = 0; r < 4; r++) {
        sm.sh.red[0][wave][kg * 4 + r][lane16] = acc_g[r];
        sm.sh.red[1][wave][kg * 4 + r][lane16] = acc_u[r];
      }
      bar();
      if (tid < 256) {
        const int r16 = tid >> 4, d16 = tid & 15, row = sh_mt * 16 + r16;
        if (row < p.M) {
          float gv = 0.f, uv = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) { gv += sm.sh.red[0][w][r16][d16]; uv += sm.sh.red[1][w][r16][d16]; }
          const uint16_t bv = (uint16_t)f2bf(swiglu_act(gv, uv, p.swiglu_limit));
          const auto rshi = rsrc(p.sh_inter);
          __builtin_amdgcn_raw_buffer_store_b16(bv, rshi, (uint32_t)(((size_t)row * I_PAD + n16 * 16 + d16) * 2), 0, A_SC1);
          if (n16 < I_PAD_N16) __builtin_amdgcn_raw_buffer_store_b16(0u, rshi, (uint32_t)(((size_t)row * I_PAD + I + n16 * 16 + d16) * 2), 0, A_SC1);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) atomicAdd(bank + PF_OFF_SH_DONE, 1u);
  } else if (b == coord_wg) {
    if (tid < p.E) sm.grp.cnt[tid] = 0u;
    if (tid == 0) sm.grp.ng_done = 0u;
    float pre_b[6];
    {
      const auto r_rb = rsrc(p.router_bias);
      const uint32_t b_base = (uint32_t)(lane * 4);
      pre_b[0] = __int_as_float(BLD1(r_rb, b_base + 0u * 256u, 0));
      pre_b[1] = __int_as_float(BLD1(r_rb, b_base + 1u * 256u, 0));
      if (p.E == 384) {
        pre_b[2] = __int_as_float(BLD1(r_rb, b_base + 2u * 256u, 0));
        pre_b[3] = __int_as_float(BLD1(r_rb, b_base + 3u * 256u, 0));
        pre_b[4] = __int_as_float(BLD1(r_rb, b_base + 4u * 256u, 0));
        pre_b[5] = __int_as_float(BLD1(r_rb, b_base + 5u * 256u, 0));
      }
    }
    if (tid < n_rtr_wgs) {
      const uint32_t off = (uint32_t)((PF_OFF_RTR_FLAGS + tid) * 4);
      unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 8) __builtin_amdgcn_s_sleep(2);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      }
    }
    bar();
    inv_l1();
    // Coord WG handles rows 0..min(M,8)-1 (1 row/wave); helper WGs handle rows 8..47 in parallel!
    if (wave < p.M) {
      const int row = wave;
      const int e = router_topk_wave64<true, 10>(
          p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
          p.routed_scaling_factor, row, p.M, p.E, p.topk, lane, pre_b);
      if (lane < p.topk) {
        if constexpr (IS_M1) {
          if ((unsigned)e < (unsigned)p.E) {
            const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
            __builtin_amdgcn_raw_buffer_store_b32(e, r_ge, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(1, r_gc, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(lane, r_gs, (uint32_t)((lane * 16) * 4), 0, A_SC1);
            if (lane == 0) {
              __builtin_amdgcn_raw_buffer_store_b32(p.topk, rsrc(p.num_grps), 0u, 0, A_SC1);
              s_ng = p.topk;
            }
          }
        } else if (M_u == 1 && (p.valid_rows == nullptr || p.valid_rows[0] >= 1)) {
          if ((unsigned)e < (unsigned)p.E) {
            const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
            __builtin_amdgcn_raw_buffer_store_b32(e, r_ge, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(1, r_gc, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(lane, r_gs, (uint32_t)((lane * 16) * 4), 0, A_SC1);
            if (lane == 0) {
              __builtin_amdgcn_raw_buffer_store_b32(p.topk, rsrc(p.num_grps), 0u, 0, A_SC1);
              s_ng = p.topk;
            }
          }
        } else {
          const int s = row * p.topk + lane;
          sm.grp.slot_exp[s] = (uint16_t)(((unsigned)e < (unsigned)p.E) ? e : 0xffffu);
          if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm.grp.cnt[e], 1u);
        }
      }
      if constexpr (IS_M1) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane < 8) {
          const uint32_t tag = (ep20 << 12) | ((uint32_t)p.topk & 0xfffu);
          __builtin_amdgcn_raw_buffer_store_b32((int)tag, rsrc(bank), (uint32_t)((PF_OFF_P1_STR + lane * 64) * 4), 0, A_SC1);
        }
      }
    }
    if (M_u > 8) {
      const int n_helpers = (M_u - 1) >> 3;
      if (tid < n_helpers) {
        const uint32_t off = (uint32_t)((PF_OFF_TOPK_FLAGS + tid) * 4);
        unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 256) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
        }
      }
      bar();
      const int start_s = 8 * p.topk;
      const int end_s = p.M * p.topk;
      const auto r_ids = rsrc(p.ids);
      if (tid < end_s - start_s) {
        const int s = start_s + tid;
        const int e = BLD1(r_ids, (uint32_t)(s * 4), A_SC1);
        sm.grp.slot_exp[s] = (uint16_t)(((unsigned)e < (unsigned)p.E) ? e : 0xffffu);
        if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm.grp.cnt[e], 1u);
      }
    }
    if (!(M_u == 1 && (p.valid_rows == nullptr || p.valid_rows[0] >= 1))) {
      bar();
      const uint32_t n_active_waves = (uint32_t)(p.E >> 6);
      if (tid < p.E) {
        const uint32_t cnt = sm.grp.cnt[tid];
        const unsigned long long bm1 = __ballot(cnt > 0u);
        const unsigned long long bm2 = __ballot(cnt > 16u);
        const unsigned long long bm3 = __ballot(cnt > 32u);
        const uint32_t wcnt = (uint32_t)__popcll(bm1) + (uint32_t)__popcll(bm2) + (uint32_t)__popcll(bm3);
        uint32_t woff = 0u;
        if (lane == 0) {
          const uint32_t prev = atomicAdd(&sm.grp.ng_done, (1u << 16) | wcnt);
          woff = prev & 0xffffu;
          if ((prev >> 16) == (n_active_waves - 1u)) {
            const int tot = (int)(woff + wcnt);
            __builtin_amdgcn_raw_buffer_store_b32(tot, rsrc(p.num_grps), 0u, 0, A_SC1);
            s_ng = tot;
          }
        }
        woff = __builtin_amdgcn_readfirstlane(woff);
        if (cnt > 0u) {
          const unsigned long long mask_lo = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
          const uint32_t g = woff + (uint32_t)__popcll(bm1 & mask_lo) + (uint32_t)__popcll(bm2 & mask_lo) + (uint32_t)__popcll(bm3 & mask_lo);
          sm.grp.off[tid] = g;
          const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt);
          const uint32_t chunks = (cnt + 15u) >> 4;
#pragma clang loop vectorize(disable) unroll(disable)
          for (uint32_t ch = 0u; ch < chunks; ch++) {
            const uint32_t rem = cnt - ch * 16u;
            __builtin_amdgcn_raw_buffer_store_b32(tid, r_ge, (uint32_t)((g + ch) * 4u), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32((int)((rem < 16u) ? rem : 16u), r_gc, (uint32_t)((g + ch) * 4u), 0, A_SC1);
          }
        }
        sm.grp.cnt[tid] = 0u;
      }
      bar();
      const int n_slots = p.M * p.topk;
      const auto r_gs = rsrc(p.grp_slots);
      if (tid < n_slots) {
        const uint32_t e = (uint32_t)sm.grp.slot_exp[tid];
        if (e < (uint32_t)p.E) {
          const uint32_t pos = atomicAdd(&sm.grp.cnt[e], 1u);
          const uint32_t g = sm.grp.off[e] + (pos >> 4);
          __builtin_amdgcn_raw_buffer_store_b32(tid, r_gs, (uint32_t)((g * 16u + (pos & 15u)) * 4u), 0, A_SC1);
        }
      }
    }
    if constexpr (!IS_M1) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid < 8) {
        const uint32_t tag = (ep20 << 12) | ((uint32_t)s_ng & 0xfffu);
        __builtin_amdgcn_raw_buffer_store_b32((int)tag, rsrc(bank), (uint32_t)((PF_OFF_P1_STR + tid * 64) * 4), 0, A_SC1);
      }
    } else {
      bar();
    }
  } else if (b >= mix_wg0 && b < stage1_end) {
    if (tid == 0) {
      const uint32_t off = (uint32_t)((b & 7) * 64);
      unsigned ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      for (int spin = 0; ad != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        __builtin_amdgcn_s_sleep(2);
        asm volatile("" ::: "memory");
        ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      }
    }
    bar();
    inv_l1();
    run_mhc_mix_stats_512t(
        lt.res_after_attn, ap.hc_fn_bf16, ap.hc_scale, ap.hc_base,
        ap.part_mix, ap.part_sq,
        ap.pre_out, ap.post_buf, ap.comb_buf,
        bank, PF_OFF_MIX_DONE, PF_OFF_MIX_RDY,
        epoch, b - mix_wg0, p.M, ap.sinkhorn_iters, ap.rms_eps, ap.hc_eps,
        tid, wave, lane, sm.mix.red, s_sq_red, s_is_last);
  } else if (M_u > 8 && b >= stage1_end && b < stage1_end + ((M_u - 1) >> 3)) {
    // Parallel TopK helper WGs for M > 8 in layer_tail (rows 8..47 run in parallel with coord_wg!)
    const int h_id = b - stage1_end;
    float pre_b[6];
    {
      const auto r_rb = rsrc(p.router_bias);
      const uint32_t b_base = (uint32_t)(lane * 4);
      pre_b[0] = __int_as_float(BLD1(r_rb, b_base + 0u * 256u, 0));
      pre_b[1] = __int_as_float(BLD1(r_rb, b_base + 1u * 256u, 0));
      if (p.E == 384) {
        pre_b[2] = __int_as_float(BLD1(r_rb, b_base + 2u * 256u, 0));
        pre_b[3] = __int_as_float(BLD1(r_rb, b_base + 3u * 256u, 0));
        pre_b[4] = __int_as_float(BLD1(r_rb, b_base + 4u * 256u, 0));
        pre_b[5] = __int_as_float(BLD1(r_rb, b_base + 5u * 256u, 0));
      }
    }
    if (tid < n_rtr_wgs) {
      const uint32_t off = (uint32_t)((PF_OFF_RTR_FLAGS + tid) * 4);
      unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 256) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      }
    }
    bar();
    inv_l1();
    const int row = (h_id + 1) * 8 + wave;
    if (row < p.M) {
      router_topk_wave64<true, 10>(
          p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
          p.routed_scaling_factor, row, p.M, p.E, p.topk, lane, pre_b);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)((PF_OFF_TOPK_FLAGS + h_id) * 4), 0, A_SC1);
    }
  }

  if (b != coord_wg) {
    if (tid == 0) {
      const uint32_t off = (uint32_t)((PF_OFF_P1_STR + (b & 7) * 64) * 4);
      uint32_t tag = (uint32_t)BLD1(rsrc(bank), off, A_SC1);
      for (int spin = 0; (tag >> 12) != ep20; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (b >= stage1_end) __builtin_amdgcn_s_sleep(4);
        else if (spin >= 8) __builtin_amdgcn_s_sleep(2);
        asm volatile("" ::: "memory");
        tag = (uint32_t)BLD1(rsrc(bank), off, A_SC1);
      }
      s_ng = (int)(tag & 0xfffu);
    }
    bar();
  }
  inv_l1();
  const int ng = __builtin_amdgcn_readfirstlane(s_ng);

  // ==========================================================================
  // STAGE 2: Adaptive 512T GU (36 WGs/grp for ng <= 16, else 18 WGs/grp) + Ready Queue!
  const bool use_small_ng = (NMT == 1) && (p.M <= 16) && (ng > 0 && ng <= 14);
  const bool use_sk2_gu = use_small_ng;
  const int gu_wpg = use_sk2_gu ? GU_SK2_TILES_PER_GRP : GU_TILES_PER_GRP;
  const int total_gu = ng * gu_wpg;
  int gidx = b;
  while (gidx < total_gu) {
    const int g = gidx / gu_wpg;
    const int t = gidx - g * gu_wpg;
    const int t_p = threadIdx.x;
    const int w_p = t_p >> 6, l_p = t_p & 63, l16_p = l_p & 15, kg_p = l_p >> 4;
    if constexpr (NMT == 1) {
      if (use_sk2_gu) {
        run_gu_n16_sk2_512t(p, bank, g, t, t_p, w_p, l_p, l16_p, kg_p, sm.gu.g, sm.gu.u);
      } else {
        run_gu_tile_512t<true, stream_n1>(p, g, t, sm.gu.g, sm.gu.u);
      }
    } else {
      run_gu_tile_512t<true>(p, g, t, sm.gu.g, sm.gu.u);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (t_p == 0) {
      const unsigned done = atomicAdd(bank + PF_OFF_GU_DONE + g * 8, 1u) + 1u;
      if (done == (unsigned)gu_wpg) {
        const unsigned slot = atomicAdd(bank + PF_OFF_RDY_CNT, 1u);
        const uint32_t rtag = (ep20 << 12) | ((uint32_t)g & 0xfffu);
        __builtin_amdgcn_raw_buffer_store_b32((int)rtag, rsrc(bank), (uint32_t)((PF_OFF_GU_RDY + slot * 8) * 4), 0, A_SC1);
      }
    }
    constexpr int GRID_WGS = IS_M1 ? 304 : PERSISTENT_WGS;
    if (total_gu <= GRID_WGS) break;
    if (t_p == 0) s_task = GRID_WGS + (int)atomicAdd(bank + PF_OFF_GU_Q, 1u);
    bar();
    gidx = __builtin_amdgcn_readfirstlane(s_task);
  }

  // ==========================================================================
  // STAGE 3: Adaptive 512T DN (40 WGs/grp for ng <= 16, else 20 WGs/grp) + Shared Down!
  // ==========================================================================
  constexpr int GRID_WGS = IS_M1 ? 304 : PERSISTENT_WGS;
  const bool use_10wg_dn = (NMT == 1) ? (ng >= (stream_n1 ? 48 : 28)) : (ng >= 60);
  // The 40-WG down path has two producers per 256 columns; keep its counted barrier.
  const bool slot_ready = stream_n1 && !use_small_ng && ng > 0;
  const int dn_routed_wpg = use_small_ng ? DN_40_TILES_PER_GRP : (use_10wg_dn ? 10 : DN_TILES_PER_GRP);
  const int sh_dn_wgs     = has_sh ? DN_TILES_PER_GRP : 0;
  const int total_dn      = sh_dn_wgs + ng * dn_routed_wpg;
  const unsigned col_target = (unsigned)(has_sh + ng * (use_small_ng ? 2 : 1));
  // Phase 4 WGs are b in [GRID_WGS - n_p4 .. GRID_WGS - 1].
  const int p4_rpw = (M_u <= 24) ? 1 : 2;
  const int n_p4 = ((M_u + p4_rpw - 1) / p4_rpw) * 5;
  const int p4_id = (GRID_WGS - 1) - b;
  int b_dn;
  if (total_dn <= GRID_WGS - n_p4) {
    if (p4_id < n_p4) {
      b_dn = total_dn;  // dedicated Phase 4 WG: skip DN and jump straight to Stage 4!
    } else if (total_gu < GRID_WGS - n_p4) {
      const int avail = GRID_WGS - n_p4;
      const int n_idle = avail - total_gu;
      if (b >= total_gu) b_dn = b - total_gu;
      else if (total_gu > 304) {
        const int n_col = total_gu - 304;
        if (b >= n_col && b < 304) b_dn = n_idle + (b - n_col);
        else if (b < n_col) b_dn = n_idle + (304 - n_col) + b;
        else b_dn = n_idle + 304 + (b - 304);
      } else b_dn = n_idle + b;
    } else {
      b_dn = b;  // b in [0 .. avail-1] is 1-to-1 bijection!
    }
  } else if (total_gu < GRID_WGS) {
    if (p4_id < n_p4) {
      b_dn = p4_id;  // P4 WGs take earliest DN tiles (0..n_p4-1: Shared Down + group 0)!
    } else {
      const int avail_gu = GRID_WGS - n_p4;
      if (total_gu < avail_gu) {
        const int n_idle = avail_gu - total_gu;
        if (b >= total_gu) b_dn = n_p4 + (b - total_gu);
        else if (total_gu > 304) {
          const int n_col = total_gu - 304;
          if (b >= n_col && b < 304) b_dn = n_p4 + n_idle + (b - n_col);
          else if (b < n_col) b_dn = n_p4 + n_idle + (304 - n_col) + b;
          else b_dn = n_p4 + n_idle + 304 + (b - 304);
        } else b_dn = n_p4 + n_idle + b;
      } else {
        b_dn = n_p4 + b;
      }
    }
  } else {
    b_dn = (GRID_WGS - 1) - b;
  }
  const bool dyn_dn = (total_dn > GRID_WGS);
  int didx = b_dn;
#pragma nounroll
  while (didx < total_dn) {
    int nb256;
    const int t_p = threadIdx.x;
    const int w_p = t_p >> 6, l_p = t_p & 63, l16_p = l_p & 15, kg_p = l_p >> 4;
    if (didx >= sh_dn_wgs) {
      const int r_didx = didx - sh_dn_wgs;
      const int r_ord  = r_didx / dn_routed_wpg;
      const int r_nb   = r_didx - r_ord * dn_routed_wpg;
      nb256 = use_small_ng ? (r_nb >> 1) : (use_10wg_dn ? (r_nb * 2) : r_nb);
      if (t_p == 0) {
        const uint32_t roff = (uint32_t)((PF_OFF_GU_RDY + r_ord * 8) * 4);
        uint32_t rtag = (uint32_t)BLD1(rsrc(bank), roff, A_SC1);
        for (int spin = 0; (rtag >> 12) != ep20; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 16) __builtin_amdgcn_s_sleep(2);
          rtag = (uint32_t)BLD1(rsrc(bank), roff, A_SC1);
        }
        s_g_cur = (int)(rtag & 0xfffu);
      }
      bar();
      const int g_cur = __builtin_amdgcn_readfirstlane(s_g_cur);
      if constexpr (NMT == 1) {
        if (use_small_ng) {
          run_dn_tile_40wg_512t(p, g_cur, r_nb, sm.dn);
        } else if (use_10wg_dn) {
          run_dn_tile_10wg_512t<true, A_SC1, stream_n1>(p, g_cur, r_nb, sm.dn);
        } else {
          run_dn_tile_512t<true, 2, -1, stream_n1>(p, g_cur, r_nb, t_p, w_p, l_p, l16_p, kg_p, sm.dn);
        }
      } else {
        if (use_10wg_dn) {
          run_dn_tile_10wg_512t<true, A_SC1>(p, g_cur, r_nb, sm.dn);
        } else {
          run_dn_tile_512t<true, 2>(p, g_cur, r_nb, t_p, w_p, l_p, l16_p, kg_p, sm.dn);
        }
      }
    } else {
      nb256 = didx;
      if (t_p == 0) {
        unsigned sdone = (unsigned)BLD1(rsrc(bank), PF_OFF_SH_DONE * 4, A_SC1);
        for (int spin = 0; sdone < (unsigned)n_sh_wgs; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          __builtin_amdgcn_s_sleep(1);
          sdone = (unsigned)BLD1(rsrc(bank), PF_OFF_SH_DONE * 4, A_SC1);
        }
      }
      bar();
      inv_l1();
      const auto r_int = rsrc(p.sh_inter);
      const auto r_shd = rsrc(p.sh_down);
      const int n16_a = nb256 * 16 + w_p * 2;
      const int n16_b = n16_a + 1;
      const auto r_wa = rsrc(p.sh_w2_pack + (size_t)n16_a * NB_I128 * 2048);
      const auto r_wb = rsrc(p.sh_w2_pack + (size_t)n16_b * NB_I128 * 2048);
      const auto r_s2 = rsrc(p.sh_s2_pack + (size_t)(n16_a >> 1) * (NB_I128 * 4));
#pragma nounroll
      for (int mt = 0; mt < NMT; mt++) {
        const int rc = min(mt * 16 + l16_p, p.M - 1);
        v4f acc_a = {0,0,0,0}, acc_b = {0,0,0,0};
#pragma unroll 1
        for (int kb = 0; kb < NB_I128; kb++) {
          const int woff = kb * 2048 + l_p * 16;
          const v4i wa0 = BLD(r_wa, woff, (NMT == 1) ? A_W : 0), wa1 = BLD(r_wa, woff + 1024, (NMT == 1) ? A_W : 0);
          const v4i wb0 = BLD(r_wb, woff, (NMT == 1) ? A_W : 0), wb1 = BLD(r_wb, woff + 1024, (NMT == 1) ? A_W : 0);
          const v4f ws = __builtin_bit_cast(v4f, BLD(r_s2, kb * 16, 0));
          const int ik = (rc * I_PAD + kb * 128 + kg_p * 8) * 2;
          const v4i y0 = BLD(r_int, ik + 0, A_SC1), y1 = BLD(r_int, ik + 64, A_SC1);
          const v4i y2 = BLD(r_int, ik + 128, A_SC1), y3 = BLD(r_int, ik + 192, A_SC1);
          v4f pa0 = mfma_bf16(lo_bf4(y0), unpack_fp8x4_bf16(wa0.x), (v4f){0,0,0,0});
          pa0 = mfma_bf16(hi_bf4(y0), unpack_fp8x4_bf16(wa0.y), pa0);
          v4f pa1 = mfma_bf16(lo_bf4(y1), unpack_fp8x4_bf16(wa0.z), (v4f){0,0,0,0});
          pa1 = mfma_bf16(hi_bf4(y1), unpack_fp8x4_bf16(wa0.w), pa1);
          v4f pa2 = mfma_bf16(lo_bf4(y2), unpack_fp8x4_bf16(wa1.x), (v4f){0,0,0,0});
          pa2 = mfma_bf16(hi_bf4(y2), unpack_fp8x4_bf16(wa1.y), pa2);
          v4f pa3 = mfma_bf16(lo_bf4(y3), unpack_fp8x4_bf16(wa1.z), (v4f){0,0,0,0});
          pa3 = mfma_bf16(hi_bf4(y3), unpack_fp8x4_bf16(wa1.w), pa3);
          v4f pb0 = mfma_bf16(lo_bf4(y0), unpack_fp8x4_bf16(wb0.x), (v4f){0,0,0,0});
          pb0 = mfma_bf16(hi_bf4(y0), unpack_fp8x4_bf16(wb0.y), pb0);
          v4f pb1 = mfma_bf16(lo_bf4(y1), unpack_fp8x4_bf16(wb0.z), (v4f){0,0,0,0});
          pb1 = mfma_bf16(hi_bf4(y1), unpack_fp8x4_bf16(wb0.w), pb1);
          v4f pb2 = mfma_bf16(lo_bf4(y2), unpack_fp8x4_bf16(wb1.x), (v4f){0,0,0,0});
          pb2 = mfma_bf16(hi_bf4(y2), unpack_fp8x4_bf16(wb1.y), pb2);
          v4f pb3 = mfma_bf16(lo_bf4(y3), unpack_fp8x4_bf16(wb1.z), (v4f){0,0,0,0});
          pb3 = mfma_bf16(hi_bf4(y3), unpack_fp8x4_bf16(wb1.w), pb3);
          acc_a += pa0 * ws[0] + pa1 * ws[1] + pa2 * ws[2] + pa3 * ws[3];
          acc_b += pb0 * ws[0] + pb1 * ws[1] + pb2 * ws[2] + pb3 * ws[3];
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = mt * 16 + kg_p * 4 + r;
          const uint32_t ha = f2bf(acc_a[r]), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb = f2bf(acc_b[r]), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
          if (row < p.M && (l16_p & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(
                ha | (ha_hi << 16), r_shd, (uint32_t)(((size_t)row * H + n16_a * 16 + l16_p) * 2), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(
                hb | (hb_hi << 16), r_shd, (uint32_t)(((size_t)row * H + n16_b * 16 + l16_p) * 2), 0, A_SC1);
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (slot_ready) {
      const unsigned tag = __builtin_amdgcn_readfirstlane(static_cast<volatile unsigned&>(s_epoch));
      publish_dn_slots(p, bank, tag, nb256, didx < sh_dn_wgs, use_10wg_dn, s_g_cur, t_p);
    } else if (t_p == 0) {
      atomicAdd(bank + PF_OFF_COL_DONE + nb256 * 16, 1u);
      if (use_10wg_dn && didx >= sh_dn_wgs) atomicAdd(bank + PF_OFF_COL_DONE + (nb256 + 1) * 16, 1u);
    }
    if (!dyn_dn || p4_id < n_p4) break;
    if (t_p == 0) s_task = GRID_WGS + (int)atomicAdd(bank + PF_OFF_DN_Q, 1u);
    bar();
    didx = __builtin_amdgcn_readfirstlane(s_task);
  }

  // ==========================================================================
  // STAGE 4: 5-Stripe 2-Wave-per-Row (<= 120 WGs across ALL M=1..48!)
  // ==========================================================================
  if (p4_id < n_p4) {
    run_phase4_5stripe_512t(p, ap, bank, epoch, par, p4_id, n_p4, p4_rpw, has_sh, total_dn, col_target, slot_ready, s_sq_red[0]);
  }
  bar();
  if (tid == 0) {
    if (__hip_atomic_fetch_add(p.ctl + 16, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)GRID_WGS) {
      unsigned obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
      for (int spin = 0; obr != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 256) __builtin_amdgcn_s_sleep(1);
        obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
      }
      __builtin_amdgcn_raw_buffer_store_b32(0, rsrc(p.ctl), 16 * 4, 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(p.ctl), 0, 0, A_SC1);
    }
  }
}

}  // namespace dsv41_moe

extern "C" int dsv41_moe_params_size() { return (int)sizeof(dsv41_moe::Params); }
extern "C" int dsv41_moe_grouped_params_size() { return (int)sizeof(dsv41_moe::GroupedParams); }
extern "C" int dsv41_moe_fused_ar_mhc_params_size() { return (int)sizeof(dsv41_moe::FusedArMhcParams); }
extern "C" size_t dsv41_moe_ar_ipc_bytes() { return dsv41_moe::AR_IPC_BYTES; }
extern "C" size_t dsv41_moe_w2_pair_bytes() { return dsv41_moe::W2_V4_PAIR_BYTES; }
extern "C" int dsv41_layer_tail_params_size() { return (int)sizeof(dsv41_moe::LayerTailAttnParams); }

extern "C" int dsv41_moe_set_guard(void* guard_ptr) {
  return tile_guard::set_record(guard_ptr);
}

extern "C" int dsv41_moe_preshuffle_grouped(
    const void* w13_in, const void* s13_in, void* ws13_out,
    const void* w2_in, const void* s2_in, void* ws2_out,
    int E_cnt, void* stream) {
  hipStream_t s = (hipStream_t)stream;
  hipLaunchKernelGGL(
      dsv41_moe::preshuffle_w13_kernel,
      dim3(dsv41_moe::I / 16, dsv41_moe::NB_H128, E_cnt), dim3(64), 0, s,
      reinterpret_cast<const uint8_t*>(w13_in), reinterpret_cast<const uint8_t*>(s13_in),
      reinterpret_cast<uint8_t*>(ws13_out), E_cnt);
  hipLaunchKernelGGL(
      dsv41_moe::preshuffle_w2_pair_kernel,
      dim3(dsv41_moe::H / 32, E_cnt), dim3(64), 0, s,
      reinterpret_cast<const uint8_t*>(w2_in), reinterpret_cast<const uint8_t*>(s2_in),
      reinterpret_cast<uint8_t*>(ws2_out), E_cnt);
  return (int)hipGetLastError();
}

extern "C" int dsv41_moe_gemv_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_moe::Params*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_moe::MAX_ROWS) return -1;
  if ((p.E != 384 && p.E != 128) || (p.topk != 6 && p.topk != 3)) return -2;
  hipStream_t s = (hipStream_t)stream;
  if (p.with_router) {
    const int nmt = (p.M + 15) / 16;
    hipLaunchKernelGGL(
        dsv41_moe::dsv41_router_gemm_kernel,
        dim3((p.E / 16) * dsv41_moe::RS, nmt), dim3(512), 0, s,
        p.x, p.router_w, p.router_part, p.M, p.E);
    hipLaunchKernelGGL(
        dsv41_moe::dsv41_router_topk_reduce_kernel,
        dim3((p.M + 3) / 4), dim3(256), 0, s,
        p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
        p.routed_scaling_factor, p.M, p.E, p.topk);
  }
  const int n_slots = p.M * p.topk;
  hipLaunchKernelGGL(
      dsv41_moe::dsv41_mxfp4_gate_up_gemv_kernel,
      dim3(dsv41_moe::I / 16, n_slots), dim3(256), 0, s, p);
  hipLaunchKernelGGL(
      dsv41_moe::dsv41_mxfp4_down_reduce_gemv_kernel,
      dim3(dsv41_moe::H / 16, p.M), dim3(p.topk * 64), 0, s, p);
  return (int)hipGetLastError();
}

extern "C" int dsv41_moe_grouped_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_moe::GroupedParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_moe::MAX_ROWS) return -1;
  if ((p.E != 384 && p.E != 128) || (p.topk != 6 && p.topk != 3)) return -2;
  hipStream_t s = (hipStream_t)stream;
  const bool use_bm64 = (p.M >= (dsv41_moe::TP_DEG == 8 ? 1792 : 1280));
  // BM64 shared-expert overlap: -2 leaves routed sums in down; -3 consumes
  // them after the caller's shared-expert completion event.
  const auto finalize_bm64 = [&]() {
    hipLaunchKernelGGL(
        dsv41_moe::dsv41_prefill_finalize_f16_acc_kernel,
        dim3((dsv41_moe::H + 2047) / 2048, p.M), dim3(256), 0, s,
        p.down, p.add_shared ? p.sh_down : nullptr, p.out, p.M);
  };
  if (p.add_shared == -2 || p.add_shared == -3) {
    if (!use_bm64) return -3;
    if (p.add_shared == -3) {
      finalize_bm64();
      return (int)hipGetLastError();
    }
  }

  if (p.use_persistent && p.M <= dsv41_moe::AR_MAX_ROWS && p.pflags != nullptr && p.ctl != nullptr) {
    hipLaunchKernelGGL(
        dsv41_moe::dsv41_moe_persistent_kernel,
        dim3(dsv41_moe::PERSISTENT_WGS), dim3(512), 0, s, p);
    return (int)hipGetLastError();
  }

  if (!p.pre_quantized) {
    if (p.M >= 64) {
      hipLaunchKernelGGL(
          dsv41_moe::dsv41_quant_x_eo_4w_kernel,
          dim3(p.M, dsv41_moe::NB_H128 / 4), dim3(256), 0, s,
          p.x, p.xq_eo, p.xs_eo, p.M);
    } else {
      hipLaunchKernelGGL(
          dsv41_moe::dsv41_quant_x_eo_kernel,
          dim3(p.M, dsv41_moe::NB_H128), dim3(64), 0, s,
          p.x, p.xq_eo, p.xs_eo);
    }
  }
  if (p.with_router) {
    const int nmt = (p.M + 15) / 16;
    hipLaunchKernelGGL(
        dsv41_moe::dsv41_router_gemm_kernel,
        dim3((p.E / 16) * dsv41_moe::RS, nmt), dim3(512), 0, s,
        p.x, p.router_w, p.router_part, p.M, p.E);
    if (p.M <= 64) {
      hipLaunchKernelGGL(
          dsv41_moe::dsv41_router_topk_and_build_groups_kernel,
          dim3(1), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL(
          dsv41_moe::dsv41_router_topk_reduce_kernel,
          dim3((p.M + 3) / 4), dim3(256), 0, s,
          p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
          p.routed_scaling_factor, p.M, p.E, p.topk);
    }
  }
  if (!p.with_router || p.M > 64) {
    if (use_bm64) {
      constexpr int parts = dsv41_moe::BM64_ROUTE_PARTS;
      if constexpr (parts > 1) {
        hipLaunchKernelGGL(dsv41_moe::dsv41_bm64_hist_kernel<parts>, dim3(parts), dim3(512), 0, s, p);
      }
      hipLaunchKernelGGL(dsv41_moe::dsv41_build_groups_bm64_kernel, dim3(parts), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL(dsv41_moe::dsv41_build_groups_fast_kernel, dim3(1), dim3(512), 0, s, p);
    }
  }
  const int n_slots = p.M * p.topk;
  if (use_bm64) {
    const int max_g64 = n_slots < (p.E + n_slots / 64) ? n_slots : (p.E + n_slots / 64);
    // Clear [M, H] FP16 accumulator (40 MB @ 4 TB/s = 10us) so mixed decode/prefill calls never alias dirty p.down!
    (void)hipMemsetAsync(p.down, 0, (size_t)p.M * dsv41_moe::H * sizeof(uint16_t), s);
    hipLaunchKernelGGL(
        dsv41_moe::dsv41_prefill_gu_bm64_n96_kernel,
        dim3(dsv41_moe::NB_I128, max_g64), dim3(512), 0, s, p);
    hipLaunchKernelGGL(
        dsv41_moe::dsv41_prefill_dn_bm64_10wg_kernel,
        dim3(dsv41_moe::H / (256 * dsv41_moe::BM64_DN_SUBTILES), max_g64), dim3(512), 0, s, p);
    if (p.add_shared != -2) finalize_bm64();
    return (int)hipGetLastError();
  } else {
    const int max_g = n_slots < (p.E + n_slots / 16) ? n_slots : (p.E + n_slots / 16);
    hipLaunchKernelGGL(
        dsv41_moe::dsv41_grouped_gu_v2_kernel,
        dim3(dsv41_moe::GU_TILES_PER_GRP, max_g), dim3(512), 0, s, p);
    if (p.add_shared == -1) return (int)hipGetLastError();
    if (dsv41_moe::TP_DEG == 8 && p.M >= 256) {
      if (p.M >= 384 && p.M <= 768) {
        hipLaunchKernelGGL(
            dsv41_moe::dsv41_grouped_dn_tp8_stream_10wg_kernel,
            dim3(10, max_g), dim3(512), 0, s, p);
      } else if (p.M <= 1024) {
        hipLaunchKernelGGL(
            dsv41_moe::dsv41_grouped_dn_5wg_fp8_kernel<true>,
            dim3(dsv41_moe::H / 1024, max_g), dim3(512), 0, s, p);
      } else {
        hipLaunchKernelGGL(
            dsv41_moe::dsv41_grouped_dn_5wg_fp8_kernel<false>,
            dim3(dsv41_moe::H / 1024, max_g), dim3(512), 0, s, p);
      }
    } else if (p.M >= (dsv41_moe::TP_DEG == 8 ? 64 : 256)) {
      hipLaunchKernelGGL(
          dsv41_moe::dsv41_grouped_dn_10wg_fp8_kernel,
          dim3(dsv41_moe::H / 512, max_g), dim3(512), 0, s, p);
    } else if (p.M >= 64) {
      hipLaunchKernelGGL(
          dsv41_moe::dsv41_grouped_dn_10wg_v2_kernel,
          dim3(dsv41_moe::H / 512, max_g), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL(
          dsv41_moe::dsv41_grouped_dn_v2_kernel,
          dim3(dsv41_moe::DN_TILES_PER_GRP, max_g), dim3(512), 0, s, p);
    }
  }
  hipLaunchKernelGGL(
      dsv41_moe::dsv41_topk_reduce_kernel,
      dim3((dsv41_moe::H + 2047) / 2048, p.M), dim3(256), 0, s,
      p.down, p.ids, p.add_shared ? p.sh_down : nullptr, p.out, p.M, p.topk);
  return (int)hipGetLastError();
}

extern "C" int dsv41_moe_fused_ar_mhc_launch(
    const void* gparams_ptr, const void* aparams_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_moe::GroupedParams*>(gparams_ptr);
  const auto& ap = *reinterpret_cast<const dsv41_moe::FusedArMhcParams*>(aparams_ptr);
  if (p.M <= 0 || p.M > dsv41_moe::AR_MAX_ROWS) return -1;
  if ((p.E != 384 && p.E != 128) || (p.topk != 6 && p.topk != 3)) return -2;
  if (p.pflags == nullptr || p.ctl == nullptr) return -3;
  hipStream_t s = (hipStream_t)stream;
  hipLaunchKernelGGL(
      dsv41_moe::dsv41_moe_persistent_ar_mhc_kernel,
      dim3(dsv41_moe::PERSISTENT_WGS), dim3(512), 0, s, p, ap);
  return (int)hipGetLastError();
}

extern "C" int dsv41_layer_tail_persistent_launch(
    const void* ltparams_ptr, const void* gparams_ptr, const void* aparams_ptr, void* stream) {
  const auto& lt = *reinterpret_cast<const dsv41_moe::LayerTailAttnParams*>(ltparams_ptr);
  const auto& p  = *reinterpret_cast<const dsv41_moe::GroupedParams*>(gparams_ptr);
  const auto& ap = *reinterpret_cast<const dsv41_moe::FusedArMhcParams*>(aparams_ptr);
  if (p.M <= 0 || p.M > dsv41_moe::AR_MAX_ROWS) return -1;
  if ((p.E != 384 && p.E != 128) || (p.topk != 6 && p.topk != 3)) return -2;
  if (p.pflags == nullptr || p.ctl == nullptr) return -3;
  hipStream_t s = (hipStream_t)stream;
  if (p.M == 1) {
    hipLaunchKernelGGL(
        (dsv41_moe::dsv41_layer_tail_persistent_kernel<1, true>),
        dim3(304), dim3(512), 0, s, lt, p, ap);
  } else if (p.M <= 16) {
    hipLaunchKernelGGL(
        (dsv41_moe::dsv41_layer_tail_persistent_kernel<1, false>),
        dim3(dsv41_moe::PERSISTENT_WGS), dim3(512), 0, s, lt, p, ap);
  } else if (p.M <= 32) {
    hipLaunchKernelGGL(
        (dsv41_moe::dsv41_layer_tail_persistent_kernel<2, false>),
        dim3(dsv41_moe::PERSISTENT_WGS), dim3(512), 0, s, lt, p, ap);
  } else {
    hipLaunchKernelGGL(
        (dsv41_moe::dsv41_layer_tail_persistent_kernel<3, false>),
        dim3(dsv41_moe::PERSISTENT_WGS), dim3(512), 0, s, lt, p, ap);
  }
  return (int)hipGetLastError();
}

#define CROSS_PREFETCH_WQB_L2 0
#define CROSS_P4_GATE 0
namespace dsv41_cross {

using namespace dsv41_moe;

// Safe unused region of double-buffered pflags bank (mxfp4_moe uses up to 9600+256=9856 < 16384):
constexpr int PF_OFF_NNORM_RDY  = 10240; // [8 * 16] = 128 uint32s (64B-striped next_norm ready == epoch)
constexpr int PF_OFF_AF_Q_DONE  = 10368; // [256] per-WG Q Phase 1 done flags (== epoch)
constexpr int PF_OFF_AF_KV_DONE = 10624; // [80]  per-WG KV Phase 1 done flags (== epoch)
constexpr int PF_OFF_AF_QN_DONE = 10704; // [1]   q_norm WGs finished counter (zeroed in obank!)
constexpr int PF_OFF_AF_WQB_RDY = 10720; // [8 * 16] = 128 uint32s (64B-striped wqb ready == epoch)
constexpr int PF_OFF_AF_CLAIM   = 10848; // [1]   dynamic Stage 5 WG claim counter (zeroed in obank!)
constexpr int PF_OFF_AF_KV_FIN  = 10864; // [48]  spare KV norm_store done flags (== epoch), supports M <= 48!
constexpr int PF_OFF_DN_FIN     = 10912; // [1]   tok=0 P4 stripes past COL_DONE (0..10, zeroed in obank!)
constexpr int PF_OFF_PREF_GO      = 10928; // [8 * 16] = 128 u32 (64B-striped prefetch-go == epoch)
constexpr int PF_OFF_AF_QOUT_DONE = 11056; // [256] per-wqb-WG q_out A_SC1 ready (ZERO relay hop!)
constexpr int PF_OFF_SA_DONE      = 11312; // per-row split epochs: at most 16 rows x 24 splits
constexpr int PF_OFF_AF_ALL_DONE  = PF_OFF_SA_DONE + 16 * 24; // [8 * 16] striped Q + KV completion
constexpr int PF_OFF_GRID_EXIT = PF_OFF_AF_ALL_DONE + 8 * 16; // [32 * 16] modulo departure counts
static_assert(PF_OFF_GRID_EXIT + 32 * 16 <= PF_OFF_DN_SLOT);

struct NextAttnFrontParams {
  const uint8_t* wqkv_w;      // [(qr+512)/16, 40, 2048] fp8
  const float* wqkv_s;        // [(qr+512)/32, 160] fp32
  const uint16_t* q_norm_w;   // [qr] bf16
  const uint16_t* kv_norm_w;  // [512] bf16
  const uint8_t* wqb_w;       // [8192/16, qr/128, 2048] fp8
  const float* wqb_s;         // [8192/32, qr/32] fp32
  const float* freqs_real;    // [max_pos, 64] fp32
  const void* positions;      // [M] int64 or int32
  const int32_t* swa_loc;     // [M] int32
  uint8_t* kv_cache;          // [num_pages, page_stride] uint8
  float* partial;             // [5, MMAX, 2048] fp32 scratch
  uint16_t* q_lora_out;       // [MMAX, 1536] bf16 normed scratch
  uint16_t* q_out;            // [M, 16, 512] bf16 final output
  // Stage 6 Co-Resident SWA + Dual Attention fields (active for 1 <= M <= 16!):
  const int32_t* swa_indices;   // [M, swa_k1] int32 (or nullptr if Stage 6 disabled)
  const int32_t* swa_topk_len;  // [M] int32 (or nullptr)
  const uint8_t* extra_kv_cache;// optional extra KV pool (nullptr for pure-SWA)
  const int32_t* extra_indices; // optional [M, extra_k2] int32
  const int32_t* extra_topk_len;// optional [M] int32
  const float* attn_sink;       // [16] fp32 (or nullptr)
  uint16_t* attn_out;           // [M, 16, 512] bf16 Stage 6 output
  void* sa_part_o;              // [M, 16, S, 512] fp16 scratch
  float* sa_part_lse;           // [M, 16, S] fp32 scratch
  int q_lora_rank;            // 1280
  int page_size;
  int page_stride;
  int extra_page_size;
  int extra_page_stride;
  int pos_i64;
  float eps;
  int enable_next_front;      // 1 = run fused next-layer attn_front, 0 = skip
  int enable_stage6;          // 0=off, 1=SWA, 2=dual; TP8 decode uses the standalone 8+16 split partition
  int swa_k1;                 // stride of swa_indices (128 or 192)
  int extra_k2;               // stride of extra_indices (512)
  float sm_scale;             // 512**-0.5
  int sim_ar_cycles;          // 0 in prod; >0 simulates TP4 xGMI AR latency in Phase 4
};
#define CBST1(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b32((v), (r), (off), 0, (aux))
#define CBST2(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b64((v), (r), (off), 0, (aux))
#define CBST4(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b128((v), (r), (off), 0, (aux))

constexpr int SA_H_LOCAL = 64 / TP_DEG;
constexpr int SA_D_NOPE  = 448;
constexpr int SA_D_TOTAL = 512;
constexpr int SA_BK      = 16;
constexpr int SA_LDS_STR = 520;
constexpr float SA_LOG2E = 1.44269504088896340736f;

struct Stage6SaShared {
  alignas(16) uint16_t s_kv[SA_BK][SA_LDS_STR]; // 16,640 B
  float s_scores[4][16][SA_BK];                 //  4,096 B (16 MFMA rows)
  uint16_t s_p[4][16][SA_BK];                   //  2,048 B -> 22,784 B (2 WGs/CU < 32 KB!)
};

__device__ __forceinline__ v2i sa_decode_fp8x4_sc(uint32_t word, v2f sc2) {
  const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(word, false) * sc2;
  const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(word, true) * sc2;
  const int p0 = (int)__builtin_amdgcn_perm(__float_as_uint(lo.y), __float_as_uint(lo.x), 0x07060302u);
  const int p1 = (int)__builtin_amdgcn_perm(__float_as_uint(hi.y), __float_as_uint(hi.x), 0x07060302u);
  return (v2i){p0, p1};
}
__device__ __forceinline__ float sa_max16(float v) {
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 0xf, 0xf, true)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xf, 0xf, true)));
  return v;
}
__device__ __forceinline__ float sa_sum16(float v) {
  v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
  v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
  v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 0xf, 0xf, true));
  v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xf, 0xf, true));
  return v;
}
__device__ __forceinline__ float sa_wave_max64(float v) {
  v = sa_max16(v);
  const float m0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
  const float m1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
  const float m2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
  const float m3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
  return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}
__device__ __forceinline__ float sa_wave_sum64(float v) {
  v = sa_sum16(v);
  const float s0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
  const float s1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
  const float s2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
  const float s3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
  return (s0 + s1) + (s2 + s3);
}
__device__ __forceinline__ void sa_accum_fp16x4(
    const v2i r, const float w, float& a0, float& a1, float& a2, float& a3) {
  const __half2* h2 = reinterpret_cast<const __half2*>(&r);
  const float2 f0 = __half22float2(h2[0]);
  const float2 f1 = __half22float2(h2[1]);
  a0 = fmaf(f0.x, w, a0); a1 = fmaf(f0.y, w, a1);
  a2 = fmaf(f1.x, w, a2); a3 = fmaf(f1.y, w, a3);
}
__device__ __forceinline__ float sa_sink_scale(
    const float* attn_sink, int h, float max_lse, float sum_exp) {
  if (attn_sink != nullptr) {
    const float sink_log2 = attn_sink[h] * SA_LOG2E;
    if (max_lse >= sink_log2) {
      return __builtin_amdgcn_rcpf(sum_exp + __builtin_amdgcn_exp2f(sink_log2 - max_lse));
    } else {
      const float e = __builtin_amdgcn_exp2f(max_lse - sink_log2);
      return e * __builtin_amdgcn_rcpf(fmaf(sum_exp, e, 1.0f));
    }
  }
  return __builtin_amdgcn_rcpf(sum_exp);
}

template <int KV_AUX>
__device__ __forceinline__ bool sa_load_k_fp8_any(
    const uint8_t* kv_cache, const int32_t* indices, int stride_k, int ps, int pstride,
    int m, int k_pos, int k_end, int d_thr, int lane16, v4i k_v4[4]) {
  const int pos = k_pos + lane16;
  const int32_t slot = (pos < k_end) ? indices[static_cast<int64_t>(m) * stride_k + pos] : -1;
  if (slot < 0) {
    k_v4[0] = k_v4[1] = k_v4[2] = k_v4[3] = (v4i){0, 0, 0, 0};
    return false;
  }
  const bool ps_pow2 = (ps & (ps - 1)) == 0;
  const int blk = ps_pow2 ? (slot >> (__ffs(ps) - 1)) : (slot / ps);
  const int off = ps_pow2 ? (slot & (ps - 1)) : (slot - blk * ps);
  const uint8_t* page_ptr = kv_cache + static_cast<size_t>(blk) * static_cast<size_t>(pstride);
  const size_t row_b = static_cast<size_t>(off) * 576u;
  if (d_thr < SA_D_NOPE) {
    const int blk64 = d_thr >> 6;
    const size_t sc_b = static_cast<size_t>(ps) * 576u + static_cast<size_t>(off) * 8u + static_cast<size_t>(blk64 & ~3);
    const uint8_t* p0 = page_ptr + row_b + static_cast<size_t>(d_thr);
    const uint8_t* p1 = p0 + 16u;
    const uint8_t* ps_ptr = page_ptr + sc_b;
    v4i fp8_0, fp8_1;
    uint32_t scw;
    if constexpr (KV_AUX == A_SC1) {
      asm volatile(
          "global_load_dwordx4 %0, %3, off sc1\n"
          "global_load_dwordx4 %1, %4, off sc1\n"
          "global_load_dword %2, %5, off sc1\n"
          "s_waitcnt vmcnt(0)"
          : "=&v"(fp8_0), "=&v"(fp8_1), "=&v"(scw)
          : "v"(p0), "v"(p1), "v"(ps_ptr)
          : "memory");
    } else {
      fp8_0 = *reinterpret_cast<const v4i*>(p0);
      fp8_1 = *reinterpret_cast<const v4i*>(p1);
      scw = *reinterpret_cast<const uint32_t*>(ps_ptr);
    }
    const uint32_t sc_u8 = (scw >> ((blk64 & 3) * 8)) & 0xFFu;
    if (sc_u8 == 0u) {
      k_v4[0] = k_v4[1] = k_v4[2] = k_v4[3] = (v4i){0, 0, 0, 0};
    } else {
      const float sc = __uint_as_float(sc_u8 << 23);
      const v2f sc2 = {sc, sc};
      const v2i b0 = sa_decode_fp8x4_sc((uint32_t)fp8_0[0], sc2);
      const v2i b1 = sa_decode_fp8x4_sc((uint32_t)fp8_0[1], sc2);
      k_v4[0] = (v4i){b0[0], b0[1], b1[0], b1[1]};
      const v2i b2 = sa_decode_fp8x4_sc((uint32_t)fp8_0[2], sc2);
      const v2i b3 = sa_decode_fp8x4_sc((uint32_t)fp8_0[3], sc2);
      k_v4[1] = (v4i){b2[0], b2[1], b3[0], b3[1]};
      const v2i c0 = sa_decode_fp8x4_sc((uint32_t)fp8_1[0], sc2);
      const v2i c1 = sa_decode_fp8x4_sc((uint32_t)fp8_1[1], sc2);
      k_v4[2] = (v4i){c0[0], c0[1], c1[0], c1[1]};
      const v2i c2 = sa_decode_fp8x4_sc((uint32_t)fp8_1[2], sc2);
      const v2i c3 = sa_decode_fp8x4_sc((uint32_t)fp8_1[3], sc2);
      k_v4[3] = (v4i){c2[0], c2[1], c3[0], c3[1]};
    }
  } else {
    const uint8_t* p_rope = page_ptr + row_b + 448u + static_cast<size_t>(d_thr - SA_D_NOPE) * 2u;
    if constexpr (KV_AUX == A_SC1) {
      asm volatile(
          "global_load_dwordx4 %0, %4, off sc1\n"
          "global_load_dwordx4 %1, %5, off sc1\n"
          "global_load_dwordx4 %2, %6, off sc1\n"
          "global_load_dwordx4 %3, %7, off sc1\n"
          "s_waitcnt vmcnt(0)"
          : "=&v"(k_v4[0]), "=&v"(k_v4[1]), "=&v"(k_v4[2]), "=&v"(k_v4[3])
          : "v"(p_rope + 0u), "v"(p_rope + 16u), "v"(p_rope + 32u), "v"(p_rope + 48u)
          : "memory");
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) k_v4[i] = *reinterpret_cast<const v4i*>(p_rope + static_cast<size_t>(i) * 16u);
    }
  }
  return true;
}

template <bool IS_M1, bool DECODE_DUAL = false>
__device__ __forceinline__ void run_stage6_attention(
    const NextAttnFrontParams& af,
    uint32_t* bank,
    uint32_t* ctl,
    unsigned ep,
    int M,
    int sa_id,
    Stage6SaShared& sa) {
  int tid = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const auto r_bank = rsrc(bank);
  const bool is_dual = DECODE_DUAL || __builtin_amdgcn_readfirstlane(af.enable_stage6) == 2;
  const int S = DECODE_DUAL ? 24 : (is_dual ? 16 : 8);
  // Split-major keeps a token's producers and reducer on the same XCD at M=8.
  const int m = DECODE_DUAL ? sa_id % M : sa_id / S;
  const int split = DECODE_DUAL ? sa_id / M : sa_id % S;
  const bool is_extra = is_dual && split >= (DECODE_DUAL ? 8 : 4);

#if CROSS_P4_GATE > 0
  if constexpr (!IS_M1) {
    if (tid == 0) {
      const uint32_t poff = (uint32_t)((PF_OFF_PREF_GO + (sa_id & 7) * 16) * 4);
      unsigned pf = (unsigned)BLD1(r_bank, poff, A_SC1);
      for (int spin = 0; pf != ep; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        __builtin_amdgcn_s_sleep(2);
        asm volatile("" ::: "memory");
        pf = (unsigned)BLD1(r_bank, poff, A_SC1);
      }
    }
    bar();
  }
#endif

  const uint8_t* kc_ptr = is_extra ? af.extra_kv_cache : af.kv_cache;
  const int32_t* idx_ptr = is_extra ? af.extra_indices : af.swa_indices;
  const int k_stride = DECODE_DUAL ? (is_extra ? 512 : 128) : (is_extra ? af.extra_k2 : af.swa_k1);
  const int k_ps = DECODE_DUAL ? 64 : (is_extra ? af.extra_page_size : af.page_size);
  const int k_pstr = DECODE_DUAL ? 37440 : (is_extra ? af.extra_page_stride : af.page_stride);
  int k_start = 0, k_end = 0;
  if constexpr (DECODE_DUAL) {
    k_start = is_extra ? (split - 8) * 32 : split * 16;
    k_end = k_start + (is_extra ? 32 : 16);
  } else if (is_extra) {
    const int eff_len = (af.extra_topk_len != nullptr) ? min(af.extra_k2, max(0, af.extra_topk_len[m])) : af.extra_k2;
    const int sp2 = split - 4;
    const int bk2 = ((af.extra_k2 + 11) / 12 + 15) & ~15; // 48 for K2=512 (covers 12*48=576 >= 512)
    k_start = sp2 * bk2;
    k_end = min(k_start + bk2, eff_len);
  } else {
    const int eff_len = (af.swa_topk_len != nullptr) ? min(af.swa_k1, max(0, af.swa_topk_len[m])) : af.swa_k1;
    const int bk1 = is_dual ? (((af.swa_k1 + 3) / 4 + 15) & ~15) : (((af.swa_k1 + 7) / 8 + 15) & ~15);
    k_start = split * bk1;
    k_end = min(k_start + bk1, eff_len);
  }

  const int64_t row_m_base = static_cast<int64_t>(m) * SA_H_LOCAL * S;
  const auto r_lse_m = rsrc(af.sa_part_lse + row_m_base);
  const auto r_po_m = rsrc(reinterpret_cast<__half*>(af.sa_part_o) + row_m_base * SA_D_TOTAL);
  const int d_base = wave * 128, d_thr = d_base + kg * 32;

  if (k_start < k_end) {
    bool any_new = DECODE_DUAL;
    if (!DECODE_DUAL && !is_extra) {
      if (wave == 0) {
        bool hit = false;
        for (int pos = k_start + c; pos < k_end; pos += 16) {
          const int32_t my_slot = idx_ptr[static_cast<int64_t>(m) * k_stride + pos];
          if (my_slot >= 0) {
            for (int r = 0; r < M; r++) {
              if (my_slot == af.swa_loc[r]) { hit = true; break; }
            }
          }
          if (hit) break;
        }
        const uint64_t hm = __ballot(hit);
        if (lane == 0) sa.s_p[0][0][0] = (hm != 0ull) ? 1u : 0u;
      }
      bar();
      any_new = (__builtin_amdgcn_readfirstlane((int)sa.s_p[0][0][0]) != 0);
    }

    bool first_kv_valid = false;
    if (any_new) {
      if (!DECODE_DUAL && tid < M) {
        const uint32_t foff = (uint32_t)((PF_OFF_AF_KV_FIN + tid) * 4);
        unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, foff, A_SC1);
        }
      }
      if constexpr (!DECODE_DUAL) bar();
      if (wave < 4) {
        v4i k_v4[4];
        first_kv_valid = sa_load_k_fp8_any<A_SC1>(kc_ptr, idx_ptr, k_stride, k_ps, k_pstr, m, k_start, k_end, d_thr, c, k_v4);
#pragma unroll
        for (int i = 0; i < 4; i++) *reinterpret_cast<v4i*>(&sa.s_kv[c][d_thr + i * 8]) = k_v4[i];
      }
    } else {
      inv_l1();
      if (wave < 4) {
        v4i k_v4[4];
        first_kv_valid = sa_load_k_fp8_any<0>(kc_ptr, idx_ptr, k_stride, k_ps, k_pstr, m, k_start, k_end, d_thr, c, k_v4);
#pragma unroll
        for (int i = 0; i < 4; i++) *reinterpret_cast<v4i*>(&sa.s_kv[c][d_thr + i * 8]) = k_v4[i];
      }
    }

    v4i q_reg[4];
    if (wave < 4) {
      if constexpr (!DECODE_DUAL) {
        const int h_poll = (lane >> 2) % SA_H_LOCAL, t_poll = lane & 3;
        const int wg_poll = h_poll * 16 + wave * 4 + t_poll;
        const uint32_t foff = (uint32_t)((PF_OFF_AF_QOUT_DONE + wg_poll) * 4);
        bool q_rdy = ((unsigned)BLD1(r_bank, foff, A_SC1) == ep);
        for (int spin = 0; __ballot(!q_rdy) != 0ull; spin++) {
          if (spin > (1 << 22)) { if (lane == 0) moe_trip_guard(__LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(2);
          asm volatile("" ::: "memory");
          if (!q_rdy) q_rdy = ((unsigned)BLD1(r_bank, foff, A_SC1) == ep);
        }
      }
      const auto r_q = rsrc(af.q_out + static_cast<size_t>(m) * (size_t)(SA_H_LOCAL * SA_D_TOTAL));
      const uint32_t q_off = static_cast<uint32_t>(((c < SA_H_LOCAL ? c : 0) * SA_D_TOTAL + d_thr) * 2);
#pragma unroll
      for (int i = 0; i < 4; i++) q_reg[i] = BLD(r_q, q_off + static_cast<uint32_t>(i * 16), A_SC1);
    }

    const float sm_scale_log2e = af.sm_scale * SA_LOG2E;
    v4f o_acc[8];
    float m_cur[4], l_cur[4];
#pragma unroll
    for (int t = 0; t < 8; t++) o_acc[t] = (v4f){0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int r = 0; r < 4; r++) { m_cur[r] = -INFINITY; l_cur[r] = 0.f; }

#pragma unroll 1
    for (int k_pos = k_start; k_pos < k_end; k_pos += SA_BK) {
      bool key_valid = first_kv_valid;
      if (k_pos > k_start) {
        bar();
        if (wave < 4) {
          v4i k_v4[4];
          if (any_new) key_valid = sa_load_k_fp8_any<A_SC1>(kc_ptr, idx_ptr, k_stride, k_ps, k_pstr, m, k_pos, k_end, d_thr, c, k_v4);
          else         key_valid = sa_load_k_fp8_any<0>(kc_ptr, idx_ptr, k_stride, k_ps, k_pstr, m, k_pos, k_end, d_thr, c, k_v4);
#pragma unroll
          for (int i = 0; i < 4; i++) *reinterpret_cast<v4i*>(&sa.s_kv[c][d_thr + i * 8]) = k_v4[i];
        }
      }
      if (wave < 4) {
        v4f s_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const v4i kv = *reinterpret_cast<const v4i*>(&sa.s_kv[c][d_thr + i * 8]);
          s_acc = mfma_bf16(lo_bf4(q_reg[i]), lo_bf4(kv), s_acc);
          s_acc = mfma_bf16(hi_bf4(q_reg[i]), hi_bf4(kv), s_acc);
        }
#pragma unroll
        for (int r = 0; r < 4; r++) sa.s_scores[wave][kg * 4 + r][c] = s_acc[r];
      }
      bar();
      if (wave < 4) {
#pragma unroll 1
        for (int r = 0; r < 4; r++) {
          const int h = kg * 4 + r;
          const float s_tot = (sa.s_scores[0][h][c] + sa.s_scores[1][h][c])
                            + (sa.s_scores[2][h][c] + sa.s_scores[3][h][c]);
          const float s_val = key_valid ? (s_tot * sm_scale_log2e) : -INFINITY;
          const float m_tile = sa_max16(s_val);
          const float m_new = fmaxf(m_cur[r], m_tile);
          const float a_r = (m_cur[r] == -INFINITY) ? 0.f : __builtin_amdgcn_exp2f(m_cur[r] - m_new);
          const float p_val = (key_valid && m_new != -INFINITY) ? __builtin_amdgcn_exp2f(s_val - m_new) : 0.f;
          const float l_tile = sa_sum16(p_val);
          l_cur[r] = l_cur[r] * a_r + l_tile;
          m_cur[r] = m_new;
          if (k_pos > k_start) {
#pragma unroll
            for (int t = 0; t < 8; t++) o_acc[t][r] *= a_r;
          }
          sa.s_p[wave][h][c] = f2bf(p_val);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        const v4s p_a = *reinterpret_cast<const v4s*>(&sa.s_p[wave][c][kg * 4]);
#pragma unroll
        for (int t = 0; t < 8; t++) {
          const int col = d_base + t * 16 + c;
          const v4s v_b = {
            (short)sa.s_kv[kg * 4 + 0][col], (short)sa.s_kv[kg * 4 + 1][col],
            (short)sa.s_kv[kg * 4 + 2][col], (short)sa.s_kv[kg * 4 + 3][col],
          };
          o_acc[t] = mfma_bf16(p_a, v_b, o_acc[t]);
        }
      }
    }

    if (wave < 4) {
      float inv_l[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int h = kg * 4 + r;
        inv_l[r] = (l_cur[r] > 0.f) ? __builtin_amdgcn_rcpf(l_cur[r]) : 0.f;
        if (wave == 0 && c == 0 && h < SA_H_LOCAL) {
          CBST1(__float_as_int((l_cur[r] > 0.f) ? (m_cur[r] + log2f(l_cur[r])) : -INFINITY),
                r_lse_m, (h * S + split) * 4, A_SC1);
        }
      }
      __builtin_amdgcn_wave_barrier();
      const int d8_w = d_base + c * 8;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int h = kg * 4 + r;
        const float il = inv_l[r];
#pragma unroll
        for (int t = 0; t < 8; t++) {
          sa.s_kv[h][d_base + t * 16 + c] = __half_as_ushort(__float2half(o_acc[t][r] * il));
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
    bar();
    if (wave < 4) {
      const int d8_w = d_base + c * 8;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int h = i * 4 + kg;
        if (h < SA_H_LOCAL) {
          const bool is_own = is_dual ? (h == split) : ((TP_DEG == 8) ? (h == split) : ((h >> 1) == split));
          if (DECODE_DUAL || !is_own) {
            CBST4(*reinterpret_cast<const v4i*>(&sa.s_kv[h][d8_w]), r_po_m,
                  ((h * S + split) * SA_D_TOTAL + d8_w) * 2, A_SC1);
          }
        }
      }
    }
  } else {
    if (tid < SA_H_LOCAL) CBST1(__float_as_int(-INFINITY), r_lse_m, (tid * S + split) * 4, A_SC1);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  const int sa_row = PF_OFF_SA_DONE + m * (DECODE_DUAL ? 24 : 16);
  if (tid == 0) CBST1((int)ep, r_bank, (sa_row + split) * 4, A_SC1);
  if (DECODE_DUAL && split >= SA_H_LOCAL) return;
  if (wave < 4) {
    const bool is_poll = (lane < S);
    const uint32_t poff = (uint32_t)((sa_row + lane) * 4);
    bool done = !is_poll;
    if (is_poll) done = ((unsigned)BLD1(r_bank, poff, A_SC1) == ep);
    for (int spin = 0; __ballot(!done) != 0ull; spin++) {
      if (spin > (1 << 22)) { if (lane == 0) moe_trip_guard(__LINE__); break; }
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      asm volatile("" ::: "memory");
      if (!done) done = ((unsigned)BLD1(r_bank, poff, A_SC1) == ep);
    }
    const int h = is_dual ? split : ((TP_DEG == 8) ? split : (split * 2 + (wave >> 1)));
    const int d0 = (is_dual || TP_DEG == 8) ? (wave * 128 + lane * 2) : ((wave & 1) * 256 + lane * 4);
    if (h >= SA_H_LOCAL) return;
    const int h_lse_base = h * S;
    const float my_lse = (lane < S) ? __int_as_float(BLD1(r_lse_m, (h_lse_base + lane) * 4, A_SC1)) : -INFINITY;
    const float max_lse = sa_wave_max64(my_lse);
    const auto r_out = rsrc(af.attn_out);
    const uint32_t out_off = (uint32_t)(((static_cast<int64_t>(m) * SA_H_LOCAL + h) * SA_D_TOTAL + d0) * 2);
    if constexpr (DECODE_DUAL) {
      // Match asym_dual<B32,S8>: normalize each split's weight before the
      // ascending FMA chain. The XOR tree is lane-local, not a lane-0 broadcast.
      const float w = my_lse > -INFINITY ? __builtin_amdgcn_exp2f(my_lse - max_lse) : 0.f;
      float sum = sa_sum16(w);
      sum += __shfl_xor(sum, 16);
      sum += __shfl_xor(sum, 32);
      const float ws = max_lse > -INFINITY ? w * sa_sink_scale(af.attn_sink, h, max_lse, sum) : 0.f;
      float a0 = 0.f, a1 = 0.f;
      // Issue all 24 partial loads before consuming any split. Putting the
      // load under the weight predicate serializes L2 traffic.
      uint32_t words[S];
#pragma unroll
      for (int sp = 0; sp < S; ++sp)
        words[sp] = BLD1(r_po_m, ((h_lse_base + sp) * SA_D_TOTAL + d0) * 2, A_SC1);
#pragma unroll
      for (int sp = 0; sp < S; ++sp) {
        const float weight = __shfl(ws, sp);
        const float2 v = __half22float2(__builtin_bit_cast(__half2, weight == 0.f ? 0u : words[sp]));
        a0 = fmaf(v.x, weight, a0);
        a1 = fmaf(v.y, weight, a1);
      }
      CBST1((int)(f2bf(a0) | (f2bf(a1) << 16)), r_out, out_off, A_SC1);
    } else if (is_dual || TP_DEG == 8) {
      if (max_lse == -INFINITY) {
        CBST1(0, r_out, out_off, A_SC1);
      } else {
        const bool my_ok = (my_lse > -INFINITY);
        const float my_w = my_ok ? __builtin_amdgcn_exp2f(my_lse - max_lse) : 0.f;
        const float sum_exp = sa_wave_sum64(my_w);
        const uint64_t ok_mask = __ballot(my_ok);
        float a0 = 0.f, a1 = 0.f;
        if ((ok_mask >> split) & 1ull) {
          const uint32_t own = *reinterpret_cast<const uint32_t*>(&sa.s_kv[h][d0]);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&own));
          const float w_sp = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_w), split));
          a0 = fmaf(f0.x, w_sp, a0); a1 = fmaf(f0.y, w_sp, a1);
        }
#pragma unroll 1
        for (int off = 1; off < S; off++) {
          const int sp = (split + off) & (S - 1);
          if ((ok_mask >> sp) & 1ull) {
            const uint32_t rs = (uint32_t)BLD1(r_po_m, ((h_lse_base + sp) * SA_D_TOTAL + d0) * 2, A_SC1);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&rs));
            const float w_sp = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_w), sp));
            a0 = fmaf(f0.x, w_sp, a0); a1 = fmaf(f0.y, w_sp, a1);
          }
        }
        const float scale = sa_sink_scale(af.attn_sink, h, max_lse, sum_exp);
        CBST1((int)(f2bf(a0 * scale) | (f2bf(a1 * scale) << 16)), r_out, out_off, A_SC1);
      }
    } else {
      if (max_lse == -INFINITY) {
        const v2i z2 = {0, 0};
        CBST2(z2, r_out, out_off, A_SC1);
      } else {
        const bool my_ok = (my_lse > -INFINITY);
        const float my_w = my_ok ? __builtin_amdgcn_exp2f(my_lse - max_lse) : 0.f;
        const float sum_exp = sa_wave_sum64(my_w);
        const uint64_t ok_mask = __ballot(my_ok);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if ((ok_mask >> split) & 1ull) {
          const v2i own = *reinterpret_cast<const v2i*>(&sa.s_kv[h][d0]);
          sa_accum_fp16x4(own, __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_w), split)), a0, a1, a2, a3);
        }
#pragma unroll 1
        for (int off = 1; off < 8; off++) {
          const int sp = (split + off) & 7;
          if ((ok_mask >> sp) & 1ull) {
            const v2i rs = BLD2(r_po_m, ((h_lse_base + sp) * SA_D_TOTAL + d0) * 2, A_SC1);
            sa_accum_fp16x4(rs, __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_w), sp)), a0, a1, a2, a3);
          }
        }
        const float scale = sa_sink_scale(af.attn_sink, h, max_lse, sum_exp);
        uint16_t out4[4] = {(uint16_t)f2bf(a0 * scale), (uint16_t)f2bf(a1 * scale), (uint16_t)f2bf(a2 * scale), (uint16_t)f2bf(a3 * scale)};
        CBST2(*reinterpret_cast<const v2i*>(out4), r_out, out_off, A_SC1);
      }
    }
  }
  if (!DECODE_DUAL && sa_id == 0 && wave == 0) {
    const int tot_sa = S * M;
    for (int idx = lane; idx < tot_sa; idx += 64) {
      const int rm = is_dual ? (idx >> 4) : (idx >> 3);
      const int rs = idx & (S - 1);
      const uint32_t foff = (uint32_t)((PF_OFF_SA_DONE + rm * 16 + rs) * 4);
      unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { if (lane == 0) moe_trip_guard(__LINE__); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, foff, A_SC1);
      }
    }
    if (lane < M) {
      unsigned f = (unsigned)BLD1(r_bank, (PF_OFF_AF_KV_FIN + lane) * 4, A_SC1);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { if (lane == 0) moe_trip_guard(__LINE__); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, (PF_OFF_AF_KV_FIN + lane) * 4, A_SC1);
      }
    }
  }
}
__device__ __forceinline__ uint32_t f2bf2_c(float a, float b) {
  return f2bf(a) | (f2bf(b) << 16);
}

// Both RMS collectives have one 64-byte tag slot per stripe. Publish the sum
// and epoch in one aligned atomic word: readers never see a new epoch paired
// with an old sum, and need no separate payload read or release fence.
__device__ __forceinline__ void publish_rms_stripe(uint32_t* tags, int slot, unsigned epoch, float sum) {
  const uint64_t word = (uint64_t(__float_as_uint(sum)) << 32) | epoch;
  __hip_atomic_store(reinterpret_cast<uint64_t*>(tags + slot * 16), word,
                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float read_rms_stripe(const uint32_t* tags, int slot, unsigned epoch) {
  const auto* addr = reinterpret_cast<const uint64_t*>(tags + slot * 16);
  uint64_t word = __hip_atomic_load(addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  for (int spin = 0; (uint32_t)word != epoch; ++spin) {
    if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
    if (spin >= 32) __builtin_amdgcn_s_sleep(1);
    word = __hip_atomic_load(addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  return __uint_as_float((uint32_t)(word >> 32));
}

__device__ __forceinline__ void run_phase4_cross(
    const GroupedParams& p,
    const FusedArMhcParams& ap,
    uint32_t* bank,
    unsigned epoch,
    int par,
    int p4_id,
    int n_p4,
    int rows_per_wg,
    int has_sh,
    int total_dn,
    unsigned col_target,
    bool slot_ready,
    int enable_next_front,
    float* s_scratch) {
  constexpr int N_S5 = 5;
  int tid = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const int wave = tid >> 6;
  int lane = tid & 63;
  asm volatile("" : "+v"(lane));
  const int active_waves = rows_per_wg * 2;
  const int rg = p4_id / N_S5;
  const int st5 = p4_id - rg * N_S5;
  const int r_in_wg = wave >> 1;
  const int w_in_row = wave & 1;
  const int tok = rg * rows_per_wg + r_in_wg;
  const int s10 = st5 * 2 + w_in_row;
  const bool active = (wave < active_waves && tok < p.M);
  float* s_wss = s_scratch;
  float* s_inv = s_scratch + 4;

  const bool do_ar = (ap.skip_ar == 0 && ap.tp > 1);
  float c_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  v4i gw_cached = {0, 0, 0, 0};
  uint32_t col_byte = 0u;

  if (active) {
    col_byte = (uint32_t)((s10 * 512 + lane * 8) * 2);
    const auto r_res_in = rsrc(ap.residual);
    const v4i r0 = BLD(r_res_in, (uint32_t)(((size_t)tok * 4 + 0) * H * 2) + col_byte, 0);
    const v4i r1 = BLD(r_res_in, (uint32_t)(((size_t)tok * 4 + 1) * H * 2) + col_byte, 0);
    const v4i r2 = BLD(r_res_in, (uint32_t)(((size_t)tok * 4 + 2) * H * 2) + col_byte, 0);
    const v4i r3 = BLD(r_res_in, (uint32_t)(((size_t)tok * 4 + 3) * H * 2) + col_byte, 0);
    if (ap.do_combine_norm) gw_cached = BLD(rsrc(ap.norm_weight), col_byte, 0);

    const int base_s = tok * p.topk;
    const auto r_ids = rsrc(p.ids);
    bool all_valid = true;
    if (p.valid_rows != nullptr) {
      const int vr0 = p.valid_rows[0];
      if (vr0 >= 0) {
        all_valid = (tok < vr0);
      } else {
        const uint64_t mask = (uint64_t)(uint32_t)p.valid_rows[1] | ((uint64_t)(uint32_t)p.valid_rows[2] << 32);
        all_valid = (((mask >> tok) & 1ull) != 0ull);
      }
    }
    int id_ok = 0x3f;
    if (!all_valid || __builtin_amdgcn_readfirstlane(p.with_router) > 1) {
      id_ok = 0;
#pragma unroll
      for (int k = 0; k < 6; k++) {
        if (k < p.topk && (int)BLD1(r_ids, (uint32_t)((base_s + k) * 4), 0) >= 0) id_ok |= (1 << k);
      }
    }
    if (lane == 0) {
      unsigned mrdy = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_MIX_RDY * 4), A_SC1);
      for (int spin = 0; mrdy != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        mrdy = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_MIX_RDY * 4), A_SC1);
      }
    }
    if (slot_ready) {
      wait_dn_slots(bank, epoch, s10, base_s, id_ok, p.topk, has_sh, lane);
    } else if (lane < 2 && total_dn > 0) {
      const int c_chk = s10 * 2 + lane;
      unsigned cd = (unsigned)BLD1(rsrc(bank), (uint32_t)((PF_OFF_COL_DONE + c_chk * 16) * 4), A_SC1);
      for (int spin = 0; cd < col_target; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        cd = (unsigned)BLD1(rsrc(bank), (uint32_t)((PF_OFF_COL_DONE + c_chk * 16) * 4), A_SC1);
      }
    }
    __builtin_amdgcn_wave_barrier();
#if CROSS_P4_GATE > 0
    if (enable_next_front && p.M > 1 && tok == 0 && w_in_row == 0) {
      int fire = 0;
      if (lane == 0) {
        if (__hip_atomic_fetch_add(bank + PF_OFF_DN_FIN, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)CROSS_P4_GATE) {
          fire = 1;
        }
      }
      fire = __builtin_amdgcn_readfirstlane(fire);
      if (fire && lane < 8) {
        CBST1((int)epoch, rsrc(bank), (uint32_t)((PF_OFF_PREF_GO + lane * 16) * 4), A_SC1);
      }
    }
#endif
    inv_l1();

    const auto r_comb = rsrc(ap.comb_buf);
    const v4f pv_v  = __builtin_bit_cast(v4f, BLD(rsrc(ap.post_buf), (uint32_t)(tok * 16), 0));
    const v4f prv_v = ap.do_combine_norm ? __builtin_bit_cast(v4f, BLD(rsrc(ap.pre_out), (uint32_t)(tok * 16), 0)) : (v4f){0,0,0,0};
    const v4f c0_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((tok * 16 + 0) * 4), 0));
    const v4f c1_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((tok * 16 + 4) * 4), 0));
    const v4f c2_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((tok * 16 + 8) * 4), 0));
    const v4f c3_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((tok * 16 + 12) * 4), 0));

    const auto r_dn = rsrc(p.down);
    const auto r_shd = has_sh ? rsrc(p.sh_down) : r_dn;
    const v4i sv = has_sh ? BLD(r_shd, (uint32_t)((size_t)tok * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    const v4i b0 = (id_ok & 1) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 0) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    const v4i b1 = (id_ok & 2) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 1) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    const v4i b2 = (id_ok & 4) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 2) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    v4i b3 = {0,0,0,0}, b4 = {0,0,0,0}, b5 = {0,0,0,0};
    if (p.topk == 6) {
      b3 = (id_ok & 8)  ? BLD(r_dn, (uint32_t)((size_t)(base_s + 3) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
      b4 = (id_ok & 16) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 4) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
      b5 = (id_ok & 32) ? BLD(r_dn, (uint32_t)((size_t)(base_s + 5) * H * 2) + col_byte, 0) : (v4i){0,0,0,0};
    }
    auto add_v4 = [](const v4i& v, float& a0, float& a1, float& a2, float& a3,
                     float& a4, float& a5, float& a6, float& a7) {
      a0 += bf2f((uint32_t)v[0] & 0xffffu); a1 += bf2f((uint32_t)v[0] >> 16);
      a2 += bf2f((uint32_t)v[1] & 0xffffu); a3 += bf2f((uint32_t)v[1] >> 16);
      a4 += bf2f((uint32_t)v[2] & 0xffffu); a5 += bf2f((uint32_t)v[2] >> 16);
      a6 += bf2f((uint32_t)v[3] & 0xffffu); a7 += bf2f((uint32_t)v[3] >> 16);
    };
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
    if (has_sh) add_v4(sv, s0, s1, s2, s3, s4, s5, s6, s7);
    add_v4(b0, s0, s1, s2, s3, s4, s5, s6, s7);
    add_v4(b1, s0, s1, s2, s3, s4, s5, s6, s7);
    add_v4(b2, s0, s1, s2, s3, s4, s5, s6, s7);
    if (p.topk == 6) {
      add_v4(b3, s0, s1, s2, s3, s4, s5, s6, s7);
      add_v4(b4, s0, s1, s2, s3, s4, s5, s6, s7);
      add_v4(b5, s0, s1, s2, s3, s4, s5, s6, s7);
    }
    v4i y_v = {
      (int)(f2bf(s0) | (f2bf(s1) << 16)), (int)(f2bf(s2) | (f2bf(s3) << 16)),
      (int)(f2bf(s4) | (f2bf(s5) << 16)), (int)(f2bf(s6) | (f2bf(s7) << 16)),
    };
    if (do_ar) {
      // Zero-self-IPC AR2: local y_v stays in VGPRs! Send ONLY to remote peers (peer != ap.rank)!
      const int ipc_slot = (int)((epoch * 2u + 1u) & (unsigned)AR_IPC_SLOT_MASK);
      const uint32_t dst_off = (uint32_t)(ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + (size_t)tok * H * 2) + col_byte;
#pragma nounroll
      for (int peer = 0; peer < ap.tp; peer++) {
        if (peer != ap.rank) {
          __builtin_amdgcn_raw_buffer_store_b128(y_v, rsrc(ap.ipc[peer]), dst_off, 0, A_SYS);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const uint32_t flg_off = (uint32_t)(ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + AR_FLAG_OFF + (tok * AR_P4_STRIPES + s10) * 64);
#pragma nounroll
        for (int peer = 0; peer < ap.tp; peer++) {
          if (peer != ap.rank) {
            __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(ap.ipc[peer]), flg_off, 0, A_SYS);
          }
        }
      }
      if (lane < ap.tp && lane != ap.rank) {
        const uint32_t flg_off = (uint32_t)(ipc_slot * AR_SLOT_BYTES + lane * AR_PEER_STRIDE + AR_FLAG_OFF + (tok * AR_P4_STRIPES + s10) * 64);
        const auto r_loc = rsrc(ap.ipc[ap.rank]);
        unsigned tag = (unsigned)BLD1(r_loc, flg_off, A_SYS);
        for (int spin = 0; tag != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 16) __builtin_amdgcn_s_sleep(1);
          tag = (unsigned)BLD1(r_loc, flg_off, A_SYS);
        }
      }
      __builtin_amdgcn_wave_barrier();
      const auto r_loc = rsrc(ap.ipc[ap.rank]);
      const uint32_t base_off = (uint32_t)(ipc_slot * AR_SLOT_BYTES + (size_t)tok * H * 2) + col_byte;
      float yf[8] = {0,0,0,0,0,0,0,0};
      v4i pv_ar[TP_DEG];
#pragma unroll
      for (int si = 0; si < TP_DEG; si++) {
        pv_ar[si] = (si < ap.tp) ? ((si == ap.rank) ? y_v : BLD(r_loc, base_off + (uint32_t)si * AR_PEER_STRIDE, A_SYS)) : (v4i){0,0,0,0};
      }
#pragma unroll
      for (int si = 0; si < TP_DEG; si++) {
        if (si < ap.tp) add_v4(pv_ar[si], yf[0], yf[1], yf[2], yf[3], yf[4], yf[5], yf[6], yf[7]);
      }
      y_v = {
        (int)(f2bf(yf[0]) | (f2bf(yf[1]) << 16)), (int)(f2bf(yf[2]) | (f2bf(yf[3]) << 16)),
        (int)(f2bf(yf[4]) | (f2bf(yf[5]) << 16)), (int)(f2bf(yf[6]) | (f2bf(yf[7]) << 16)),
      };
    }
    const auto r_res_out = rsrc(ap.res_out);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float pv = pv_v[i], prv = prv_v[i];
      const float cv0 = c0_v[i], cv1 = c1_v[i], cv2 = c2_v[i], cv3 = c3_v[i];
      v4i out_r;
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const uint32_t yw = (uint32_t)y_v[w];
        const float v0 = pv * bf2f(yw & 0xffffu) + cv0 * bf2f((uint32_t)r0[w] & 0xffffu) + cv1 * bf2f((uint32_t)r1[w] & 0xffffu) + cv2 * bf2f((uint32_t)r2[w] & 0xffffu) + cv3 * bf2f((uint32_t)r3[w] & 0xffffu);
        const float v1 = pv * bf2f(yw >> 16) + cv0 * bf2f((uint32_t)r0[w] >> 16) + cv1 * bf2f((uint32_t)r1[w] >> 16) + cv2 * bf2f((uint32_t)r2[w] >> 16) + cv3 * bf2f((uint32_t)r3[w] >> 16);
        const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
        out_r[w] = (int)(b0 | (b1 << 16));
        if (ap.do_combine_norm) { c_acc[2 * w] += prv * bf2f(b0); c_acc[2 * w + 1] += prv * bf2f(b1); }
      }
      __builtin_amdgcn_raw_buffer_store_b128(out_r, r_res_out, (uint32_t)(((size_t)tok * 4 + i) * H * 2) + col_byte, 0, A_SC1);
    }
    if (ap.do_combine_norm) {
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) { c_acc[k] = bf2f(f2bf(c_acc[k])); ss += c_acc[k] * c_acc[k]; }
      ss = wave_sum64(ss);
      if (lane == 0) s_wss[r_in_wg * 2 + w_in_row] = ss;
    }
  }
  bar();
  if (ap.do_combine_norm) {
    if (active && w_in_row == 0) {
      const int ss_row_off = (par * AR_MAX_ROWS + tok) * AR_P4_STRIPES;
      if (lane == 0) {
        const float st_ss = s_wss[r_in_wg * 2 + 0] + s_wss[r_in_wg * 2 + 1];
        publish_rms_stripe(ap.ss_tag, ss_row_off + st5, epoch, st_ss);
      }
      __builtin_amdgcn_wave_barrier();
      float stripe_ss = 0.f;
      if (lane < N_S5) {
        stripe_ss = read_rms_stripe(ap.ss_tag, ss_row_off + lane, epoch);
      }
      const float tot = wave_sum64(stripe_ss);
      if (lane == 0) s_inv[r_in_wg] = rsqrtf(tot / (float)H + ap.norm_eps);
    }
    bar();
    if (active) {
      const float inv_rms = s_inv[r_in_wg];
      v4i n_out;
#pragma unroll
      for (int w = 0; w < 4; w++) {
        n_out[w] = (int)(f2bf(c_acc[2 * w] * inv_rms * bf2f((uint32_t)gw_cached[w] & 0xffffu))
                       | (f2bf(c_acc[2 * w + 1] * inv_rms * bf2f((uint32_t)gw_cached[w] >> 16)) << 16));
      }
      __builtin_amdgcn_raw_buffer_store_b128(n_out, rsrc(ap.norm_out), (uint32_t)((size_t)tok * H * 2) + col_byte, 0, A_SC1);
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (enable_next_front) {
    int is_last = 0;
    if (tid == 0) {
      if (__hip_atomic_fetch_add(bank + PF_OFF_FIN_DONE, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)n_p4) {
        is_last = 1;
      }
    }
    is_last = __builtin_amdgcn_readfirstlane(is_last);
    if (is_last && tid < 8) {
      CBST1((int)epoch, rsrc(bank), (uint32_t)((PF_OFF_NNORM_RDY + tid * 16) * 4), A_SC1);
    }
  }
}

template <int NMT, bool IS_M1>
__device__ __forceinline__ void run_next_attn_front_qr1280(
    const NextAttnFrontParams& af,
    const uint16_t* next_x,
    uint32_t* bank,
    uint32_t* ctl,
    unsigned ep,
    int M,
    int af_b,
    float (&red)[8][16][32],
    uint16_t* s_q) {
  constexpr int QR = 1280;
  constexpr int SK = 5;
  constexpr int WAVES_P1 = 8;
  constexpr int WAVES_P2 = 5;
  constexpr int NCH_K1 = 40;
  constexpr int CHUNKS_PER_SK = 8;
  constexpr int Q_TILES = 40;
  constexpr int Q_WGS = 200;
  constexpr int KV_WGS = 80;
  constexpr int N1 = QR + 512;
  constexpr int NCH_K2 = 10;
  constexpr int N2 = (64 / TP_DEG) * 512;  // 8192 (TP4) or 4096 (TP8)

  const int b    = __builtin_amdgcn_readfirstlane(af_b);
  int tid        = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  int lane = tid & 63;
  asm volatile("" : "+v"(lane));
  const int kg   = lane >> 4;
  const int c    = lane & 15;
  const auto r_bank = rsrc(bank);

  // --------------------------------------------------------------------------
  // DEDICATED SPARE WGs (b >= 280):
  //   Sleep QUIETLY on PF_OFF_NNORM_RDY (1 thread/WG, s_sleep(2)) so ZERO L2 traffic
  //   during DN/Phase 4! Wake immediately when next_attn_in arrives!
  // --------------------------------------------------------------------------
  if constexpr (TP_DEG == 8 && NMT == 1 && !IS_M1) {
    if (b >= 320 && b < 320 + (N2 / 32)) {
      if (tid == 0) {
        const uint32_t noff = (uint32_t)((PF_OFF_NNORM_RDY + (b & 7) * 16) * 4);
        unsigned f = (unsigned)BLD1(r_bank, noff, A_SC1);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, noff, A_SC1);
        }
      }
      bar();
      const int n32_2 = b - 320;
      const int n16_2 = n32_2 * 2;
      const auto r_w20 = rsrc(af.wqb_w + (size_t)n16_2 * NCH_K2 * 2048);
      const auto r_w21 = rsrc(af.wqb_w + (size_t)(n16_2 + 1) * NCH_K2 * 2048);
      const auto r_s2  = rsrc(af.wqb_s + (size_t)n32_2 * (NCH_K2 * 4));
      v4i wa0_0, wa1_0, wb0_0, wb1_0, wa0_1, wa1_1, wb0_1, wb1_1;
      v4f ws_0, ws_1;
      if (wave < WAVES_P2) {
        const int woff0 = wave * 2048 + lane * 16;
        wa0_0 = BLD(r_w20, woff0 + 0, A_W); wa1_0 = BLD(r_w20, woff0 + 1024, A_W);
        wb0_0 = BLD(r_w21, woff0 + 0, A_W); wb1_0 = BLD(r_w21, woff0 + 1024, A_W);
        const int kb_hi = wave + WAVES_P2, woff1 = kb_hi * 2048 + lane * 16;
        wa0_1 = BLD(r_w20, woff1 + 0, A_W); wa1_1 = BLD(r_w20, woff1 + 1024, A_W);
        wb0_1 = BLD(r_w21, woff1 + 0, A_W); wb1_1 = BLD(r_w21, woff1 + 1024, A_W);
        ws_0  = __builtin_bit_cast(v4f, BLD(r_s2, wave * 16, 0));
        ws_1  = __builtin_bit_cast(v4f, BLD(r_s2, kb_hi * 16, 0));
      } else if (tid == WAVES_P2 * 64) {
        const int stripe = n32_2 & 7;
        unsigned f = (unsigned)BLD1(r_bank, (PF_OFF_AF_WQB_RDY + stripe * 16) * 4, A_SC1);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, (PF_OFF_AF_WQB_RDY + stripe * 16) * 4, A_SC1);
        }
      }
      bar();
      inv_l1();
      if (wave < WAVES_P2) {
        const auto r_x = rsrc(af.q_lora_out);
        v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
        int kb = wave;
        v4i wa0_c = wa0_0, wa1_c = wa1_0, wb0_c = wb0_0, wb1_c = wb1_0;
        v4f ws_c = ws_0;
#pragma unroll
        for (int it = 0; it < 2; it++) {
          const int k_base = kb * 128 + kg * 8;
          const int rc = (c < M) ? c : 0;
          const int xoff = rc * QR + k_base;
          const v4i x0 = BLD(r_x, (xoff + 0) * 2, 0), x1 = BLD(r_x, (xoff + 32) * 2, 0);
          const v4i x2 = BLD(r_x, (xoff + 64) * 2, 0), x3 = BLD(r_x, (xoff + 96) * 2, 0);
          v4f p0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wa0_c.x), (v4f){0.f, 0.f, 0.f, 0.f}); p0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wa0_c.y), p0);
          v4f p1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wa0_c.z), (v4f){0.f, 0.f, 0.f, 0.f}); p1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wa0_c.w), p1);
          v4f p2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wa1_c.x), (v4f){0.f, 0.f, 0.f, 0.f}); p2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wa1_c.y), p2);
          v4f p3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wa1_c.z), (v4f){0.f, 0.f, 0.f, 0.f}); p3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wa1_c.w), p3);
          acc0 += p0 * ws_c[0] + p1 * ws_c[1] + p2 * ws_c[2] + p3 * ws_c[3];
          v4f q0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wb0_c.x), (v4f){0.f, 0.f, 0.f, 0.f}); q0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wb0_c.y), q0);
          v4f q1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wb0_c.z), (v4f){0.f, 0.f, 0.f, 0.f}); q1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wb0_c.w), q1);
          v4f q2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wb1_c.x), (v4f){0.f, 0.f, 0.f, 0.f}); q2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wb1_c.y), q2);
          v4f q3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wb1_c.z), (v4f){0.f, 0.f, 0.f, 0.f}); q3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wb1_c.w), q3);
          acc1 += q0 * ws_c[0] + q1 * ws_c[1] + q2 * ws_c[2] + q3 * ws_c[3];
          kb += WAVES_P2; wa0_c = wa0_1; wa1_c = wa1_1; wb0_c = wb0_1; wb1_c = wb1_1; ws_c = ws_1;
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
          red[wave][kg * 4 + r][c] = acc0[r];
          red[wave][kg * 4 + r][16 + c] = acc1[r];
        }
      }
      bar();
      if (tid < 64) {
        const int head_tile = n16_2 & 31;
        const int row = tid >> 2;
        const int q   = tid & 3;
        if (row < M) {
          v4i pkt;
          uint32_t* ou = reinterpret_cast<uint32_t*>(&pkt);
          const float* fp = nullptr;
          if (head_tile >= 28) {
            const int64_t pos = af.pos_i64
                ? reinterpret_cast<const int64_t*>(af.positions)[row]
                : (int64_t)reinterpret_cast<const int32_t*>(af.positions)[row];
            fp = af.freqs_real + pos * 64 + (head_tile - 28) * 16 + q * 8;
          }
          v4f s_lo = *reinterpret_cast<const v4f*>(&red[0][row][q * 8 + 0]);
          v4f s_hi = *reinterpret_cast<const v4f*>(&red[0][row][q * 8 + 4]);
#pragma unroll
          for (int w = 1; w < WAVES_P2; w++) {
            s_lo += *reinterpret_cast<const v4f*>(&red[w][row][q * 8 + 0]);
            s_hi += *reinterpret_cast<const v4f*>(&red[w][row][q * 8 + 4]);
          }
          const float vals[8] = {s_lo[0], s_lo[1], s_lo[2], s_lo[3], s_hi[0], s_hi[1], s_hi[2], s_hi[3]};
          if (head_tile < 28) {
#pragma unroll
            for (int i = 0; i < 4; i++) ou[i] = f2bf2_c(vals[i * 2], vals[i * 2 + 1]);
          } else {
#pragma unroll
            for (int i = 0; i < 4; i++) {
              const float xr = bf2f(f2bf(vals[i * 2 + 0]));
              const float xi = bf2f(f2bf(vals[i * 2 + 1]));
              const float fr = fp[i * 2 + 0];
              const float fi = fp[i * 2 + 1];
              ou[i] = f2bf2_c(fmaf(xr, fr, -(xi * fi)), fmaf(xr, fi, xi * fr));
            }
          }
          CBST4(pkt, rsrc(af.q_out), (uint32_t)(((size_t)row * N2 + n16_2 * 16 + q * 8) * 2), A_SC1);
        }
      }
      if (af.enable_stage6) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        bar();
        if (tid == 0) CBST1((int)ep, r_bank, (PF_OFF_AF_QOUT_DONE + n32_2) * 4, A_SC1);
      }
      return;
    }
  }
  if (b >= 280) {
    const int slot = b - 280;
    if (tid == 0) {
      const uint32_t noff = (uint32_t)((PF_OFF_NNORM_RDY + (b & 7) * 16) * 4);
      unsigned f = (unsigned)BLD1(r_bank, noff, A_SC1);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 16) __builtin_amdgcn_s_sleep(2);
        else if (spin >= 8) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, noff, A_SC1);
      }
    }
    bar();

    auto run_kv_norm_store_wave0 = [&](int m_row) {
      const v4i w_raw = *reinterpret_cast<const v4i*>(af.kv_norm_w + lane * 8);
      {
        const uint32_t foff = (uint32_t)((PF_OFF_AF_KV_DONE + lane) * 4);
        unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, foff, A_SC1);
        }
      }
      if (lane + 64 < KV_WGS) {
        const uint32_t foff = (uint32_t)((PF_OFF_AF_KV_DONE + lane + 64) * 4);
        unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, foff, A_SC1);
        }
      }
      const auto r_part = rsrc(af.partial);
      const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w_raw);
      const int32_t loc = af.swa_loc[m_row];
      if (loc >= 0) {
        v4f s0, s1;
        if constexpr (NMT == 1) {
          v4f p0[SK], p1[SK];
#pragma unroll
          for (int s = 0; s < SK; s++) {
            const uint32_t off = (uint32_t)((((size_t)s * M + m_row) * N1 + QR + lane * 8) * 4);
            p0[s] = __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1));
            p1[s] = __builtin_bit_cast(v4f, BLD(r_part, off + 16, A_SC1));
          }
          s0 = p0[0]; s1 = p1[0];
#pragma unroll
          for (int s = 1; s < SK; s++) { s0 += p0[s]; s1 += p1[s]; }
        } else {
          const uint32_t off0 = (uint32_t)(((size_t)m_row * N1 + QR + lane * 8) * 4);
          s0 = __builtin_bit_cast(v4f, BLD(r_part, off0, A_SC1));
          s1 = __builtin_bit_cast(v4f, BLD(r_part, off0 + 16, A_SC1));
#pragma nounroll
          for (int s = 1; s < SK; s++) {
            const uint32_t off = (uint32_t)((((size_t)s * M + m_row) * N1 + QR + lane * 8) * 4);
            s0 += __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1));
            s1 += __builtin_bit_cast(v4f, BLD(r_part, off + 16, A_SC1));
          }
        }
        float xv[8];
        xv[0] = bf2f(f2bf(s0[0])); xv[1] = bf2f(f2bf(s0[1]));
        xv[2] = bf2f(f2bf(s0[2])); xv[3] = bf2f(f2bf(s0[3]));
        xv[4] = bf2f(f2bf(s1[0])); xv[5] = bf2f(f2bf(s1[1]));
        xv[6] = bf2f(f2bf(s1[2])); xv[7] = bf2f(f2bf(s1[3]));
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += xv[i] * xv[i];
        const float inv = rsqrtf(wave_sum64(ss) / 512.f + af.eps);
        float nv[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          nv[i * 2 + 0] = xv[i * 2 + 0] * inv * bf2f(wu[i] & 0xFFFFu);
          nv[i * 2 + 1] = xv[i * 2 + 1] * inv * bf2f(wu[i] >> 16);
        }
        const int page = loc / af.page_size;
        const int off_p = loc - page * af.page_size;
        uint8_t* page_ptr = af.kv_cache + (size_t)page * (size_t)af.page_stride;
        const auto r_pg = rsrc(page_ptr);
        const uint32_t row_b = (uint32_t)(off_p * 576);
        const uint32_t sc_b = (uint32_t)(af.page_size * 576 + off_p * 8);
        const int blk64 = lane >> 3;
        if (blk64 < 7) {
          float amax = fmaxf(
              fmaxf(fmaxf(fabsf(nv[0]), fabsf(nv[1])), fmaxf(fabsf(nv[2]), fabsf(nv[3]))),
              fmaxf(fmaxf(fabsf(nv[4]), fabsf(nv[5])), fmaxf(fabsf(nv[6]), fabsf(nv[7]))));
          amax = dpp_max_xor1(amax);
          amax = dpp_max_xor2(amax);
          amax = fmaxf(amax, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(amax), 0x101f)));
          const float scale_raw = fmaxf(1e-4f, amax) / 224.0f;
          const uint32_t u = __float_as_uint(scale_raw);
          const uint32_t exp_ue8m0 = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
          const float inv_scale = __uint_as_float((254u - exp_ue8m0) << 23);
          uint32_t pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
              fmaxf(fminf(nv[0] * inv_scale, 224.0f), -224.0f),
              fmaxf(fminf(nv[1] * inv_scale, 224.0f), -224.0f), 0u, false);
          pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
              fmaxf(fminf(nv[2] * inv_scale, 224.0f), -224.0f),
              fmaxf(fminf(nv[3] * inv_scale, 224.0f), -224.0f), pk0, true);
          uint32_t pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
              fmaxf(fminf(nv[4] * inv_scale, 224.0f), -224.0f),
              fmaxf(fminf(nv[5] * inv_scale, 224.0f), -224.0f), 0u, false);
          pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
              fmaxf(fminf(nv[6] * inv_scale, 224.0f), -224.0f),
              fmaxf(fminf(nv[7] * inv_scale, 224.0f), -224.0f), pk1, true);
          CBST2(((v2i){(int)pk0, (int)pk1}), r_pg, row_b + (uint32_t)(lane * 8), A_SC1);
          if ((lane & 7) == 0) {
            __builtin_amdgcn_raw_buffer_store_b8((uint8_t)exp_ue8m0, r_pg, sc_b + (uint32_t)blk64, 0, A_SC1);
          }
        } else {
          const int sub = lane & 7;
          const int64_t pos = af.pos_i64
              ? reinterpret_cast<const int64_t*>(af.positions)[m_row]
              : (int64_t)reinterpret_cast<const int32_t*>(af.positions)[m_row];
          const float* fp = af.freqs_real + pos * 64 + sub * 8;
          v4i ov;
          uint32_t* ou = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float fr = fp[i * 2 + 0];
            const float fi = fp[i * 2 + 1];
            ou[i] = f2bf2_c(
                fmaf(nv[i * 2 + 0], fr, -(nv[i * 2 + 1] * fi)),
                fmaf(nv[i * 2 + 0], fi, nv[i * 2 + 1] * fr));
          }
          CBST4(ov, r_pg, row_b + 448u + (uint32_t)(sub * 16), A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      }
      if (lane == 0) CBST1((int)ep, r_bank, (PF_OFF_AF_KV_FIN + m_row) * 4, A_SC1);
    };

    if constexpr (IS_M1) {
      if (slot == 0) {
        // Wave 0 polls all Q_WGS=200 flags (4 flags/lane, wave_barrier only -> ZERO cross-wave stall!)
        // while Wave 1 runs kv_norm+RoPE+V4 store in parallel! Saves 1 WG so 5 Phase 4 WGs stay 100% disjoint!
        if (wave == 0) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int idx = i * 64 + lane;
            if (idx < Q_WGS) {
              const uint32_t foff = (uint32_t)((PF_OFF_AF_Q_DONE + idx) * 4);
              unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
              for (int spin = 0; f != ep; spin++) {
                if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
                if (spin >= 64) __builtin_amdgcn_s_sleep(1);
                asm volatile("" ::: "memory");
                f = (unsigned)BLD1(r_bank, foff, A_SC1);
              }
            }
          }
          __builtin_amdgcn_wave_barrier();
          if (lane < 8) CBST1((int)ep, r_bank, (PF_OFF_AF_WQB_RDY + lane * 16) * 4, A_SC1);
        } else if (wave == 1) {
          run_kv_norm_store_wave0(0);
        }
      }
    } else {
      if (slot < M) {
        constexpr int QN_WAVES = 5;
        const auto r_part = rsrc(af.partial);
        v2i wr = {0, 0};
        if (wave < QN_WAVES) {
          wr = *reinterpret_cast<const v2i*>(af.q_norm_w + tid * 4);
          const int n32_loc = wave * 8 + (lane >> 3);
          const int sub_sk = lane & 7;
          if (sub_sk < SK) {
            const uint32_t foff = (uint32_t)((PF_OFF_AF_Q_DONE + n32_loc * SK + sub_sk) * 4);
            unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
            for (int spin = 0; f != ep; spin++) {
              if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
              if (spin >= 64) __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              f = (unsigned)BLD1(r_bank, foff, A_SC1);
            }
          }
        }
        const auto r_qout = rsrc(af.q_lora_out);
        float fv[4];
        if (wave < QN_WAVES) {
          v4f s0;
          if constexpr (NMT <= 2) {
            v4f pv[SK];
#pragma unroll
            for (int s = 0; s < SK; s++) {
              const uint32_t off = (uint32_t)((((size_t)s * M + slot) * N1 + tid * 4) * 4);
              pv[s] = __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1));
            }
            s0 = pv[0];
#pragma unroll
            for (int s = 1; s < SK; s++) s0 += pv[s];
          } else {
            s0 = __builtin_bit_cast(v4f, BLD(r_part, (uint32_t)(((size_t)slot * N1 + tid * 4) * 4), A_SC1));
#pragma nounroll
            for (int s = 1; s < SK; s++) {
              const uint32_t off = (uint32_t)((((size_t)s * M + slot) * N1 + tid * 4) * 4);
              s0 += __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1));
            }
          }
          fv[0] = bf2f(f2bf(s0[0])); fv[1] = bf2f(f2bf(s0[1]));
          fv[2] = bf2f(f2bf(s0[2])); fv[3] = bf2f(f2bf(s0[3]));
          const float ss = fv[0]*fv[0] + fv[1]*fv[1] + fv[2]*fv[2] + fv[3]*fv[3];
          const float ws_sum = wave_sum64(ss);
          if (lane == 0) red[0][0][wave] = ws_sum;
        }
        bar();
        if (wave < QN_WAVES) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < QN_WAVES; w++) tot += red[0][0][w];
          const float inv = rsqrtf(tot / (float)QR + af.eps);
          const uint32_t w0 = (uint32_t)wr.x, w1 = (uint32_t)wr.y;
          const v2i ov = {
              (int)f2bf2_c(fv[0] * inv * bf2f(w0 & 0xFFFFu),
                           fv[1] * inv * bf2f(w0 >> 16)),
              (int)f2bf2_c(fv[2] * inv * bf2f(w1 & 0xFFFFu),
                           fv[3] * inv * bf2f(w1 >> 16)),
          };
          CBST2(ov, r_qout, (uint32_t)(((size_t)slot * QR + tid * 4) * 2), A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        bar();
        if (wave == 0) {
          int is_last = 0;
          if (lane == 0) {
            if (__hip_atomic_fetch_add(bank + PF_OFF_AF_QN_DONE, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)M) {
              is_last = 1;
            }
          }
          is_last = __builtin_amdgcn_readfirstlane(is_last);
          if (is_last && lane < 8) {
            CBST1((int)ep, r_bank, (PF_OFF_AF_WQB_RDY + lane * 16) * 4, A_SC1);
          }
        }
      } else if (slot < 2 * M && wave == 0) {
        run_kv_norm_store_wave0(slot - M);
      }
    }
    return;
  }

#if CROSS_P4_GATE > 0
  if constexpr (!IS_M1) {
    if (tid == 0) {
      const uint32_t poff = (uint32_t)((PF_OFF_PREF_GO + (b & 7) * 16) * 4);
      unsigned pf = (unsigned)BLD1(r_bank, poff, A_SC1);
      for (int spin = 0; pf != ep; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        __builtin_amdgcn_s_sleep(2);
        asm volatile("" ::: "memory");
        pf = (unsigned)BLD1(r_bank, poff, A_SC1);
      }
    }
    bar();
  }
#endif
  // --------------------------------------------------------------------------
  // Phase 5.1a: PRELOAD wqkv_w (VGPRs) (+ optional wqb_w L2 prefetch!) BEFORE NNORM_RDY!
  // --------------------------------------------------------------------------
  {
    const bool is_q = (b < Q_WGS);
    const int n32_1 = is_q ? (b / SK) : (Q_TILES + (b - Q_WGS) / SK);
    const int sk    = is_q ? (b - (b / SK) * SK) : ((b - Q_WGS) - ((b - Q_WGS) / SK) * SK);
    const int n16_0 = n32_1 * 2;
    const int kb1   = sk * CHUNKS_PER_SK + wave;
    const int woff1 = kb1 * 2048 + lane * 16;

    const auto r_w0 = rsrc(af.wqkv_w + (size_t)n16_0 * NCH_K1 * 2048);
    const auto r_w1 = rsrc(af.wqkv_w + (size_t)(n16_0 + 1) * NCH_K1 * 2048);
    const auto r_s1 = rsrc(af.wqkv_s + (size_t)n32_1 * (NCH_K1 * 4));

    const v4i wa0 = BLD(r_w0, woff1 + 0, A_W);
    const v4i wa1 = BLD(r_w0, woff1 + 1024, A_W);
    const v4i wb0 = BLD(r_w1, woff1 + 0, A_W);
    const v4i wb1 = BLD(r_w1, woff1 + 1024, A_W);
    const v4f ws  = __builtin_bit_cast(v4f, BLD(r_s1, kb1 * 16, 0));

#if CROSS_PREFETCH_WQB_L2
    if (b < (N2 / 32) && wave >= 1 && wave <= 5) {
      const int pw = wave - 1;
      const int col_sel = lane >> 5;
      const int line32  = lane & 31;
      const int kb_p    = pw + ((line32 >> 4) * WAVES_P2);
      const uint32_t off_p = (uint32_t)(((size_t)col_sel * NCH_K2 + kb_p) * 2048u + (uint32_t)((line32 & 15) * 128));
      const auto r_wp = rsrc(af.wqb_w + (size_t)(b * 2) * NCH_K2 * 2048);
      int pf_v = BLD1(r_wp, off_p, 0);
      asm volatile("" : : "v"(pf_v));
    }
#endif

    if (tid == 0) {
      const uint32_t noff = (uint32_t)((PF_OFF_NNORM_RDY + (b & 7) * 16) * 4);
      unsigned f = (unsigned)BLD1(r_bank, noff, A_SC1);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, noff, A_SC1);
      }
    }
    bar();
    inv_l1();

    const auto r_x = rsrc(next_x);
    v4f acc0[NMT], acc1[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }

    if constexpr (NMT == 1) {
      const int rc = (c < M) ? c : 0;
      const int xk = (rc * 5120 + kg * 8) * 2 + kb1 * 256;
      const v4i x0 = BLD(r_x, xk + 0, 0);
      const v4i x1 = BLD(r_x, xk + 64, 0);
      const v4i x2 = BLD(r_x, xk + 128, 0);
      const v4i x3 = BLD(r_x, xk + 192, 0);
      v4f p0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wa0.x), (v4f){0.f, 0.f, 0.f, 0.f});
      p0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wa0.y), p0);
      v4f p1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wa0.z), (v4f){0.f, 0.f, 0.f, 0.f});
      p1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wa0.w), p1);
      v4f p2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wa1.x), (v4f){0.f, 0.f, 0.f, 0.f});
      p2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wa1.y), p2);
      v4f p3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wa1.z), (v4f){0.f, 0.f, 0.f, 0.f});
      p3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wa1.w), p3);
      acc0[0] = p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];

      v4f q0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wb0.x), (v4f){0.f, 0.f, 0.f, 0.f});
      q0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wb0.y), q0);
      v4f q1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wb0.z), (v4f){0.f, 0.f, 0.f, 0.f});
      q1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wb0.w), q1);
      v4f q2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wb1.x), (v4f){0.f, 0.f, 0.f, 0.f});
      q2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wb1.y), q2);
      v4f q3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wb1.z), (v4f){0.f, 0.f, 0.f, 0.f});
      q3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wb1.w), q3);
      acc1[0] = q0 * ws[0] + q1 * ws[1] + q2 * ws[2] + q3 * ws[3];
    } else {
#pragma nounroll
      for (int qk = 0; qk < 4; qk++) {
        const int w_a0 = (qk == 0) ? wa0.x : (qk == 1) ? wa0.z : (qk == 2) ? wa1.x : wa1.z;
        const int w_a1 = (qk == 0) ? wa0.y : (qk == 1) ? wa0.w : (qk == 2) ? wa1.y : wa1.w;
        const int w_b0 = (qk == 0) ? wb0.x : (qk == 1) ? wb0.z : (qk == 2) ? wb1.x : wb1.z;
        const int w_b1 = (qk == 0) ? wb0.y : (qk == 1) ? wb0.w : (qk == 2) ? wb1.y : wb1.w;
        const float wsc = (qk == 0) ? ws[0] : (qk == 1) ? ws[1] : (qk == 2) ? ws[2] : ws[3];
        const v4s a0 = unpack_fp8x4_bf16(w_a0), a1 = unpack_fp8x4_bf16(w_a1);
        const v4s b0 = unpack_fp8x4_bf16(w_b0), b1 = unpack_fp8x4_bf16(w_b1);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          const int rc = (t * 16 + c < M) ? (t * 16 + c) : 0;
          const int xk = (rc * 5120 + kg * 8) * 2 + kb1 * 256 + qk * 64;
          const v4i xv = BLD(r_x, xk, 0);
          v4f p0 = mfma_bf16(lo_bf4(xv), a0, (v4f){0.f, 0.f, 0.f, 0.f}); p0 = mfma_bf16(hi_bf4(xv), a1, p0);
          v4f q0 = mfma_bf16(lo_bf4(xv), b0, (v4f){0.f, 0.f, 0.f, 0.f}); q0 = mfma_bf16(hi_bf4(xv), b1, q0);
          acc0[t] += p0 * wsc;
          acc1[t] += q0 * wsc;
        }
      }
    }

    const auto r_part = rsrc(af.partial);
    if constexpr (NMT == 1) {
      if constexpr (IS_M1) {
        if (kg == 0) {
          red[wave][0][c] = acc0[0][0];
          red[wave][0][16 + c] = acc1[0][0];
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          red[wave][kg * 4 + r][c] = acc0[0][r];
          red[wave][kg * 4 + r][16 + c] = acc1[0][r];
        }
      }
      bar();
      if constexpr (IS_M1) {
        if (wave == 0) {
          if (lane < 8) {
            v4f outv = *reinterpret_cast<const v4f*>(&red[0][0][lane * 4]);
#pragma unroll
            for (int w = 1; w < WAVES_P1; w++) outv += *reinterpret_cast<const v4f*>(&red[w][0][lane * 4]);
            const uint32_t off = (uint32_t)((((size_t)sk * M + 0) * N1 + n16_0 * 16 + lane * 4) * 4);
            CBST4(__builtin_bit_cast(v4i, outv), r_part, off, A_SC1);
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          if (lane == 0) {
            if (is_q) CBST1((int)ep, r_bank, (PF_OFF_AF_Q_DONE + b) * 4, A_SC1);
            else CBST1((int)ep, r_bank, (PF_OFF_AF_KV_DONE + (b - Q_WGS)) * 4, A_SC1);
          }
        }
      } else {
        if (tid < 128) {
          const int row0 = tid >> 3, q = tid & 7;
          if (row0 < M) {
            v4f outv = *reinterpret_cast<const v4f*>(&red[0][row0][q * 4]);
#pragma unroll
            for (int w = 1; w < WAVES_P1; w++) outv += *reinterpret_cast<const v4f*>(&red[w][row0][q * 4]);
            const uint32_t off = (uint32_t)((((size_t)sk * M + row0) * N1 + n16_0 * 16 + q * 4) * 4);
            CBST4(__builtin_bit_cast(v4i, outv), r_part, off, A_SC1);
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        bar();
        if (tid == 0) {
          if (is_q) CBST1((int)ep, r_bank, (PF_OFF_AF_Q_DONE + b) * 4, A_SC1);
          else CBST1((int)ep, r_bank, (PF_OFF_AF_KV_DONE + (b - Q_WGS)) * 4, A_SC1);
        }
      }
    } else {
      for (int t = 0; t < NMT; t++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          red[wave][kg * 4 + r][c] = acc0[t][r];
          red[wave][kg * 4 + r][16 + c] = acc1[t][r];
        }
        bar();
        if (tid < 128) {
          const int row = tid >> 3, q = tid & 7, m = t * 16 + row;
          if (m < M) {
            v4f outv;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              float s = 0.f;
#pragma unroll
              for (int w = 0; w < WAVES_P1; w++) s += red[w][row][q * 4 + i];
              outv[i] = s;
            }
            const uint32_t off = (uint32_t)((((size_t)sk * M + m) * N1 + n16_0 * 16 + q * 4) * 4);
            CBST4(__builtin_bit_cast(v4i, outv), r_part, off, A_SC1);
          }
        }
        if (t + 1 < NMT) bar();
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        if (is_q) CBST1((int)ep, r_bank, (PF_OFF_AF_Q_DONE + b) * 4, A_SC1);
        else CBST1((int)ep, r_bank, (PF_OFF_AF_KV_DONE + (b - Q_WGS)) * 4, A_SC1);
      }
    }
  }

  // TP8 has only 128 WQB column pairs. Give the second row tile its own
  // 128 front WGs rather than serializing both tiles on the first 128.
  if constexpr (TP_DEG == 8 && NMT == 1 && !IS_M1) return;
  constexpr bool ROW_PAIR = TP_DEG == 8 && NMT == 2;
  constexpr int WQB_NMT = ROW_PAIR ? 1 : NMT;
  const int row0 = ROW_PAIR ? (b / (N2 / 32)) * 16 : 0;
  if (b >= (N2 / 32) * (ROW_PAIR ? 2 : 1)) return;

  // --------------------------------------------------------------------------
  // Phase 5.2: wqb_rope_2c (256 WGs, b = 0..255)
  // --------------------------------------------------------------------------
  const int n32_2 = ROW_PAIR ? b % (N2 / 32) : b;
  const int n16_2 = n32_2 * 2;
  const auto r_w20 = rsrc(af.wqb_w + (size_t)n16_2 * NCH_K2 * 2048);
  const auto r_w21 = rsrc(af.wqb_w + (size_t)(n16_2 + 1) * NCH_K2 * 2048);
  const auto r_s2  = rsrc(af.wqb_s + (size_t)n32_2 * (NCH_K2 * 4));
  constexpr int W2_AUX = CROSS_PREFETCH_WQB_L2 ? 0 : (IS_M1 ? 2 : A_W);

  v4i wa0_0, wa1_0, wb0_0, wb1_0;
  v4i wa0_1, wa1_1, wb0_1, wb1_1;
  v4f ws_0, ws_1;
  const int m1_k_idx = ((lane < 32) ? (wave * 128) : ((wave + WAVES_P2) * 128)) + (lane & 31) * 4;
  v2i qn_wr = {0, 0};
  if (wave < WAVES_P2) {
    // Preload ALL wqb_w (both it=0 and it=1) into VGPRs BEFORE WQB_RDY for ALL NMT=1,2,3!
    const int woff0 = wave * 2048 + lane * 16;
    wa0_0 = BLD(r_w20, woff0 + 0, W2_AUX);
    wa1_0 = BLD(r_w20, woff0 + 1024, W2_AUX);
    wb0_0 = BLD(r_w21, woff0 + 0, W2_AUX);
    wb1_0 = BLD(r_w21, woff0 + 1024, W2_AUX);
    const int kb_hi = wave + WAVES_P2;
    const int woff1 = kb_hi * 2048 + lane * 16;
    wa0_1 = BLD(r_w20, woff1 + 0, W2_AUX);
    wa1_1 = BLD(r_w20, woff1 + 1024, W2_AUX);
    wb0_1 = BLD(r_w21, woff1 + 0, W2_AUX);
    wb1_1 = BLD(r_w21, woff1 + 1024, W2_AUX);
    ws_0  = __builtin_bit_cast(v4f, BLD(r_s2, wave * 16, 0));
    ws_1  = __builtin_bit_cast(v4f, BLD(r_s2, kb_hi * 16, 0));
    if constexpr (IS_M1) {
      qn_wr = *reinterpret_cast<const v2i*>(af.q_norm_w + m1_k_idx);
    }
  } else if (tid == WAVES_P2 * 64) {
    const int stripe = b & 7;
    unsigned f = (unsigned)BLD1(r_bank, (PF_OFF_AF_WQB_RDY + stripe * 16) * 4, A_SC1);
    for (int spin = 0; f != ep; spin++) {
      if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
      if (spin >= 32) __builtin_amdgcn_s_sleep(1);
      asm volatile("" ::: "memory");
      f = (unsigned)BLD1(r_bank, (PF_OFF_AF_WQB_RDY + stripe * 16) * 4, A_SC1);
    }
  }
  bar();

  if constexpr (IS_M1) {
    const auto r_part = rsrc(af.partial);
    float fv[4];
    if (wave < WAVES_P2) {
      v4f pv[SK];
#pragma unroll
      for (int s = 0; s < SK; s++) {
        const uint32_t off = (uint32_t)(((size_t)s * N1 + m1_k_idx) * 4);
        pv[s] = __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1));
      }
      v4f s0 = pv[0];
#pragma unroll
      for (int s = 1; s < SK; s++) s0 += pv[s];
      fv[0] = bf2f(f2bf(s0[0])); fv[1] = bf2f(f2bf(s0[1]));
      fv[2] = bf2f(f2bf(s0[2])); fv[3] = bf2f(f2bf(s0[3]));
      const float ss = fv[0]*fv[0] + fv[1]*fv[1] + fv[2]*fv[2] + fv[3]*fv[3];
      const float ws_sum = wave_sum64(ss);
      if (lane == 0) red[0][0][wave] = ws_sum;
    }
    bar();
    if (wave < WAVES_P2) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < WAVES_P2; w++) tot += red[0][0][w];
      const float inv = rsqrtf(tot / (float)QR + af.eps);
      const uint32_t w0 = (uint32_t)qn_wr.x, w1 = (uint32_t)qn_wr.y;
      const v2i qv = {
          (int)f2bf2_c(fv[0] * inv * bf2f(w0 & 0xFFFFu),
                       fv[1] * inv * bf2f(w0 >> 16)),
          (int)f2bf2_c(fv[2] * inv * bf2f(w1 & 0xFFFFu),
                       fv[3] * inv * bf2f(w1 >> 16)),
      };
      *reinterpret_cast<v2i*>(&s_q[m1_k_idx]) = qv;
      if (b == 0) {
        CBST2(qv, rsrc(af.q_lora_out), (uint32_t)(m1_k_idx * 2), A_SC1);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
  } else {
    inv_l1();
  }

  if constexpr (NMT == 1) {
    if (wave < WAVES_P2) {
      const auto r_x = rsrc(af.q_lora_out);
      v4f acc0 = (v4f){0.f, 0.f, 0.f, 0.f};
      v4f acc1 = (v4f){0.f, 0.f, 0.f, 0.f};
      int kb = wave;
      v4i wa0_c = wa0_0, wa1_c = wa1_0, wb0_c = wb0_0, wb1_c = wb1_0;
      v4f ws_c  = ws_0;
#pragma unroll
      for (int it = 0; it < 2; it++) {
        const int k_base = kb * 128 + kg * 8;
        v4i x0, x1, x2, x3;
        if constexpr (IS_M1) {
          x0 = *reinterpret_cast<const v4i*>(&s_q[k_base + 0]);
          x1 = *reinterpret_cast<const v4i*>(&s_q[k_base + 32]);
          x2 = *reinterpret_cast<const v4i*>(&s_q[k_base + 64]);
          x3 = *reinterpret_cast<const v4i*>(&s_q[k_base + 96]);
        } else {
          const int rc = (c < M) ? c : 0;
          const int xoff = rc * QR + k_base;
          x0 = BLD(r_x, (xoff + 0)  * 2, 0);
          x1 = BLD(r_x, (xoff + 32) * 2, 0);
          x2 = BLD(r_x, (xoff + 64) * 2, 0);
          x3 = BLD(r_x, (xoff + 96) * 2, 0);
        }
        v4f p0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wa0_c.x), (v4f){0.f, 0.f, 0.f, 0.f});
        p0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wa0_c.y), p0);
        v4f p1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wa0_c.z), (v4f){0.f, 0.f, 0.f, 0.f});
        p1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wa0_c.w), p1);
        v4f p2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wa1_c.x), (v4f){0.f, 0.f, 0.f, 0.f});
        p2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wa1_c.y), p2);
        v4f p3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wa1_c.z), (v4f){0.f, 0.f, 0.f, 0.f});
        p3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wa1_c.w), p3);
        acc0 += p0 * ws_c[0] + p1 * ws_c[1] + p2 * ws_c[2] + p3 * ws_c[3];

        v4f q0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wb0_c.x), (v4f){0.f, 0.f, 0.f, 0.f});
        q0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wb0_c.y), q0);
        v4f q1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wb0_c.z), (v4f){0.f, 0.f, 0.f, 0.f});
        q1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wb0_c.w), q1);
        v4f q2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wb1_c.x), (v4f){0.f, 0.f, 0.f, 0.f});
        q2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wb1_c.y), q2);
        v4f q3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wb1_c.z), (v4f){0.f, 0.f, 0.f, 0.f});
        q3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wb1_c.w), q3);
        acc1 += q0 * ws_c[0] + q1 * ws_c[1] + q2 * ws_c[2] + q3 * ws_c[3];

        if (it == 0) {
          wa0_c = wa0_1; wa1_c = wa1_1; wb0_c = wb0_1; wb1_c = wb1_1; ws_c = ws_1;
          kb = wave + WAVES_P2;
        }
      }
      if constexpr (IS_M1) {
        if (kg == 0) {
          red[wave][0][c] = acc0[0];
          red[wave][0][16 + c] = acc1[0];
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          red[wave][kg * 4 + r][c] = acc0[r];
          red[wave][kg * 4 + r][16 + c] = acc1[r];
        }
      }
    }
    bar();
    if (tid < (IS_M1 ? 4 : 64)) {
      const int head_tile = n16_2 & 31;
      const int row = IS_M1 ? 0 : (tid >> 2);
      const int q   = tid & 3;
      if (row < M) {
        v4i pkt;
        uint32_t* ou = reinterpret_cast<uint32_t*>(&pkt);
        const float* fp = nullptr;
        if (head_tile >= 28) {
          const int64_t pos = af.pos_i64
              ? reinterpret_cast<const int64_t*>(af.positions)[row]
              : (int64_t)reinterpret_cast<const int32_t*>(af.positions)[row];
          fp = af.freqs_real + pos * 64 + (head_tile - 28) * 16 + q * 8;
        }
        v4f s_lo = *reinterpret_cast<const v4f*>(&red[0][row][q * 8 + 0]);
        v4f s_hi = *reinterpret_cast<const v4f*>(&red[0][row][q * 8 + 4]);
#pragma unroll
        for (int w = 1; w < WAVES_P2; w++) {
          s_lo += *reinterpret_cast<const v4f*>(&red[w][row][q * 8 + 0]);
          s_hi += *reinterpret_cast<const v4f*>(&red[w][row][q * 8 + 4]);
        }
        const float vals[8] = {s_lo[0], s_lo[1], s_lo[2], s_lo[3], s_hi[0], s_hi[1], s_hi[2], s_hi[3]};
        if (head_tile < 28) {
#pragma unroll
          for (int i = 0; i < 4; i++) ou[i] = f2bf2_c(vals[i * 2], vals[i * 2 + 1]);
        } else {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float xr = bf2f(f2bf(vals[i * 2 + 0]));
            const float xi = bf2f(f2bf(vals[i * 2 + 1]));
            const float fr = fp[i * 2 + 0];
            const float fi = fp[i * 2 + 1];
            ou[i] = f2bf2_c(fmaf(xr, fr, -(xi * fi)), fmaf(xr, fi, xi * fr));
          }
        }
        CBST4(pkt, rsrc(af.q_out), (uint32_t)(((size_t)row * N2 + n16_2 * 16 + q * 8) * 2), A_SC1);
      }
    }
    if (af.enable_stage6) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) CBST1((int)ep, r_bank, (PF_OFF_AF_QOUT_DONE + b) * 4, A_SC1);
    }
  } else {
    const auto r_x = rsrc(af.q_lora_out);
    const int head_tile = n16_2 & 31;
    v4f acc0[WQB_NMT], acc1[WQB_NMT];
    if (wave < WAVES_P2) {
#pragma unroll
      for (int t = 0; t < WQB_NMT; t++) {
        acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
        acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      }
#pragma clang loop unroll_count(NMT == 2 ? 2 : 1)
      for (int it = 0; it < 2; it++) {
        const int kb = wave + it * WAVES_P2;
        const int k_base = kb * 128 + kg * 8;
        const v4i la0 = (it == 0) ? wa0_0 : wa0_1;
        const v4i la1 = (it == 0) ? wa1_0 : wa1_1;
        const v4i lb0 = (it == 0) ? wb0_0 : wb0_1;
        const v4i lb1 = (it == 0) ? wb1_0 : wb1_1;
        const v4f lws = (it == 0) ? ws_0  : ws_1;
        for (int qk = 0; qk < 4; qk++) {
          const int w_a0 = (qk == 0) ? la0.x : (qk == 1) ? la0.z : (qk == 2) ? la1.x : la1.z;
          const int w_a1 = (qk == 0) ? la0.y : (qk == 1) ? la0.w : (qk == 2) ? la1.y : la1.w;
          const int w_b0 = (qk == 0) ? lb0.x : (qk == 1) ? lb0.z : (qk == 2) ? lb1.x : lb1.z;
          const int w_b1 = (qk == 0) ? lb0.y : (qk == 1) ? lb0.w : (qk == 2) ? lb1.y : lb1.w;
          const float wsc = (qk == 0) ? lws[0] : (qk == 1) ? lws[1] : (qk == 2) ? lws[2] : lws[3];
          const v4s a0 = unpack_fp8x4_bf16(w_a0), a1 = unpack_fp8x4_bf16(w_a1);
          const v4s b0 = unpack_fp8x4_bf16(w_b0), b1 = unpack_fp8x4_bf16(w_b1);
#pragma unroll
          for (int t = 0; t < WQB_NMT; t++) {
            const int rc = (row0 + t * 16 + c < M) ? (row0 + t * 16 + c) : 0;
            const int xoff = rc * QR + k_base + qk * 32;
            const v4i xv = BLD(r_x, xoff * 2, 0);
            v4f p0 = mfma_bf16(hi_bf4(xv), a1, mfma_bf16(lo_bf4(xv), a0, (v4f){0.f, 0.f, 0.f, 0.f}));
            v4f q0 = mfma_bf16(hi_bf4(xv), b1, mfma_bf16(lo_bf4(xv), b0, (v4f){0.f, 0.f, 0.f, 0.f}));
            acc0[t] += p0 * wsc;
            acc1[t] += q0 * wsc;
          }
        }
      }
    }
#pragma nounroll
    for (int t = 0; t < WQB_NMT; t++) {
      if (wave < WAVES_P2) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          red[wave][kg * 4 + r][c] = acc0[t][r];
          red[wave][kg * 4 + r][16 + c] = acc1[t][r];
        }
      }
      bar();
      if (tid < 64) {
        const int row = tid >> 2;
        const int q   = tid & 3;
        const int m   = row0 + t * 16 + row;
        if (m < M) {
          v4i pkt;
          uint32_t* ou = reinterpret_cast<uint32_t*>(&pkt);
          const float* fp = nullptr;
          if (head_tile >= 28) {
            const int64_t pos = af.pos_i64
                ? reinterpret_cast<const int64_t*>(af.positions)[m]
                : (int64_t)reinterpret_cast<const int32_t*>(af.positions)[m];
            fp = af.freqs_real + pos * 64 + (head_tile - 28) * 16 + q * 8;
          }
#pragma clang loop unroll_count(NMT == 2 ? 4 : 1)
          for (int i = 0; i < 4; i++) {
            float v0 = 0.f, v1 = 0.f;
#pragma unroll
            for (int w = 0; w < WAVES_P2; w++) {
              v0 += red[w][row][q * 8 + i * 2 + 0];
              v1 += red[w][row][q * 8 + i * 2 + 1];
            }
            if (head_tile < 28) {
              ou[i] = f2bf2_c(v0, v1);
            } else {
              const float xr = bf2f(f2bf(v0));
              const float xi = bf2f(f2bf(v1));
              const float fr = fp[i * 2 + 0];
              const float fi = fp[i * 2 + 1];
              ou[i] = f2bf2_c(fmaf(xr, fr, -(xi * fi)), fmaf(xr, fi, xi * fr));
            }
          }
          CBST4(pkt, rsrc(af.q_out), (uint32_t)(((size_t)m * N2 + n16_2 * 16 + q * 8) * 2), A_SC1);
        }
      }
      if (t + 1 < WQB_NMT) bar();
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  }

}


template <int NMT, bool IS_M1 = false>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 8)))
dsv41_tail_plus_next_front_kernel(
    LayerTailAttnParams lt_arg, GroupedParams p_arg, FusedArMhcParams ap_arg, NextAttnFrontParams af_arg) {
  union CrossShared {
    PersistentMoeShared moe;
    struct { float red[8][16][32]; } af;
    Stage6SaShared sa;
  };
  __shared__ CrossShared xsm;
  PersistentMoeShared& sm = xsm.moe;
  __shared__ uint16_t s_z_m1[IS_M1 ? LT_O_Z : 1];
  __shared__ LayerTailAttnParams slt;
  __shared__ GroupedParams sp;
  __shared__ FusedArMhcParams sap;
  __shared__ NextAttnFrontParams saf;
  __shared__ unsigned s_epoch;
  __shared__ int s_ng;
  __shared__ int s_g_cur;
  __shared__ int s_task;
  __shared__ float s_sq_red[8][16];
  __shared__ int s_is_last;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int b = blockIdx.x;

  if (tid < (int)(sizeof(LayerTailAttnParams) / 4)) {
    reinterpret_cast<uint32_t*>(&slt)[tid] = reinterpret_cast<const uint32_t*>(&lt_arg)[tid];
  }
  if (tid < (int)(sizeof(GroupedParams) / 4)) {
    reinterpret_cast<uint32_t*>(&sp)[tid] = reinterpret_cast<const uint32_t*>(&p_arg)[tid];
  }
  if (tid < (int)(sizeof(FusedArMhcParams) / 4)) {
    reinterpret_cast<uint32_t*>(&sap)[tid] = reinterpret_cast<const uint32_t*>(&ap_arg)[tid];
  }
  if (tid < (int)(sizeof(NextAttnFrontParams) / 4)) {
    reinterpret_cast<uint32_t*>(&saf)[tid] = reinterpret_cast<const uint32_t*>(&af_arg)[tid];
  }
  if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p_arg.ctl), 0, A_SC1);
  bar();
  if constexpr (!IS_M1) {
    if (p_arg.valid_rows != nullptr) {
      if (tid == 0) {
        const int vr0 = BLD1(rsrc(p_arg.valid_rows), 0u, A_SC1);
        if (vr0 > 0 && vr0 < p_arg.M) sp.M = vr0;
      }
      bar();
    }
  }
  const LayerTailAttnParams& lt = slt;
  const GroupedParams& p = sp;
  const FusedArMhcParams& ap = sap;
  const NextAttnFrontParams& af = saf;
  const unsigned epoch = __builtin_amdgcn_readfirstlane(s_epoch);
  // Non-zero 20-bit epoch tag in [1..0xfffff] and 31-bit non-zero tag for skip_ar: avoids wrap deadlock.
  const unsigned ep20 = (epoch % 0xfffffu) + 1u;
  const unsigned ep31 = 0x80000000u | (epoch & 0x7fffffffu);
  const int par = (int)(epoch & 1u);
  uint32_t* const bank = p_arg.pflags + par * PF_BANK_STRIDE;
  const int M_u = __builtin_amdgcn_readfirstlane(p.M);
  const int E_u = __builtin_amdgcn_readfirstlane(p.E);
  const bool do_ar = (__builtin_amdgcn_readfirstlane(ap.skip_ar) == 0 && __builtin_amdgcn_readfirstlane(ap.tp) > 1);
  const int n_cons_rows = min(M_u, 12);
  const int n_cons_wgs = n_cons_rows * AR_P4_STRIPES;  // <= 120
  const int attn_ipc_slot = (int)((epoch * 2u) & (unsigned)AR_IPC_SLOT_MASK);
  // ==========================================================================
  inv_l1();
  // STAGE 0 (t = 0): ALL 557 Attention-Tail WGs run simultaneously!
  // ==========================================================================
  // SK=2 eliminates half the atomic SK reduction traffic (-1.26 us/L on TP8 NMT=1, 0 spills).
  constexpr int WOA_SPLITS = 2;
  if (b < LT_WOA_WGS * (WOA_SPLITS / 2)) {
    constexpr int NKB = LT_O_D / 128;  // 32
    if constexpr (IS_M1) {
      // IS_M1: 2-col N32 SK=4 LOOP-FREE (1 K128/wave -> 2x less X/inv_rope/scale traffic, ZERO atomics!)
      const int tile32 = b >> 2;        // 0..63
      const int sk     = b & 3;         // 0..3
      const int g      = tile32 >> 5;   // 0..1
      const int n32    = tile32 & 31;   // 0..31
      const int n16_0  = n32 * 2;
      const int kb     = sk * 8 + wave; // 0..31
      const bool do_irope = ((kb & 3) == 3);
      const auto rx  = rsrc(lt.o);
      const auto rw0 = rsrc(lt.wo_a_pack + ((size_t)g * 64 + (size_t)n16_0) * NKB * 2048);
      const auto rw1 = rsrc(lt.wo_a_pack + ((size_t)g * 64 + (size_t)(n16_0 + 1)) * NKB * 2048);
      const auto rs  = rsrc(lt.wo_a_scale + ((size_t)g * 32 + (size_t)n32) * (LT_O_D / 32));
      const int woff = kb * 2048 + lane * 16;
      const v4i wa0 = BLD(rw0, woff + 0, A_W);
      const v4i wa1 = BLD(rw0, woff + 1024, A_W);
      const v4i wb0 = BLD(rw1, woff + 0, A_W);
      const v4i wb1 = BLD(rw1, woff + 1024, A_W);
      const v4i ws_i = BLD(rs, kb * 16, 0);
      const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
      const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);
      const int xk = (g * LT_O_D + kg * 8) * 2 + kb * 256;
      v4i x0 = BLD(rx, xk + 0, 0), x1 = BLD(rx, xk + 64, 0);
      v4i x2 = BLD(rx, xk + 128, 0), x3 = BLD(rx, xk + 192, 0);
      if (do_irope) {
        const int64_t pos = lt.pos_i64
            ? reinterpret_cast<const int64_t*>(lt.positions)[0]
            : (int64_t)reinterpret_cast<const int32_t*>(lt.positions)[0];
        const float* frow = lt.freqs_real + pos * 64;
        x2 = apply_inv_rope_v4i(x2, frow, kg * 8);
        x3 = apply_inv_rope_v4i(x3, frow, 32 + kg * 8);
      }
      v4f p0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wa0.x), (v4f){0,0,0,0});
      p0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wa0.y), p0);
      v4f p1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wa0.z), (v4f){0,0,0,0});
      p1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wa0.w), p1);
      v4f p2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wa1.x), (v4f){0,0,0,0});
      p2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wa1.y), p2);
      v4f p3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wa1.z), (v4f){0,0,0,0});
      p3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wa1.w), p3);
      const v4f acc0 = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3;
      v4f q0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(wb0.x), (v4f){0,0,0,0});
      q0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(wb0.y), q0);
      v4f q1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(wb0.z), (v4f){0,0,0,0});
      q1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(wb0.w), q1);
      v4f q2 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(wb1.x), (v4f){0,0,0,0});
      q2 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(wb1.y), q2);
      v4f q3 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(wb1.z), (v4f){0,0,0,0});
      q3 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(wb1.w), q3);
      const v4f acc1 = q0 * s0 + q1 * s1 + q2 * s2 + q3 * s3;
      if (kg == 0) {
        sm.mix.red[wave][0][0][lane16] = acc0[0];
        sm.mix.red[wave][1][0][lane16] = acc1[0];
      }
      bar();
      if (wave == 0) {
        if (lane < 8) {
          const int ti = lane >> 2, c4 = (lane & 3) * 4;
          v4i outv;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float sv = (sm.mix.red[0][ti][0][c4 + i] + sm.mix.red[1][ti][0][c4 + i]
                      + sm.mix.red[2][ti][0][c4 + i] + sm.mix.red[3][ti][0][c4 + i])
                     + (sm.mix.red[4][ti][0][c4 + i] + sm.mix.red[5][ti][0][c4 + i]
                      + sm.mix.red[6][ti][0][c4 + i] + sm.mix.red[7][ti][0][c4 + i]);
            outv[i] = __float_as_int(sv);
          }
          const uint32_t off = (uint32_t)(((size_t)sk * LT_O_Z + g * LT_O_R + n32 * 32 + lane * 4) * 4);
          __builtin_amdgcn_raw_buffer_store_b128(outv, rsrc(lt.woa_sk_part), off, 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) {
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_OFF_WOA_M1FLG), (uint32_t)(b * 4), 0, A_SC1);
        }
      }
    } else if constexpr (NMT == 1) {
      const int sk      = b % WOA_SPLITS;
      const int tile_id = b / WOA_SPLITS;
      const int n16     = tile_id & 63;
      const int g       = tile_id >> 6;
      constexpr int NC  = NKB / (8 * WOA_SPLITS);
      const int kb0     = (sk * 8 + wave) * NC;
      const int rc      = (lane16 < p.M) ? lane16 : 0;
      const int64_t pos = lt.pos_i64
          ? reinterpret_cast<const int64_t*>(lt.positions)[rc]
          : (int64_t)reinterpret_cast<const int32_t*>(lt.positions)[rc];
      const float* freqs_row = lt.freqs_real + pos * 64;
      const auto rx = rsrc(lt.o);
      const auto rw = rsrc(lt.wo_a_pack + ((size_t)g * 64 + (size_t)n16) * NKB * 2048);
      const auto rs = rsrc(lt.wo_a_scale + ((size_t)g * 32 + (size_t)(n16 >> 1)) * (LT_O_D / 32));
      const int xb  = ((rc * LT_O_GROUPS + g) * LT_O_D + kg * 8) * 2;
      v4i w0[NC], w1[NC], x0[NC], x1[NC], x2[NC], x3[NC], ws[NC];
#pragma unroll
      for (int s = 0; s < NC; s++) {
        const int kb = kb0 + s;
        const int off = kb * 2048 + lane * 16;
        const int xk  = xb + kb * 256;
        w0[s] = BLD(rw, off + 0, A_W);
        w1[s] = BLD(rw, off + 1024, A_W);
        x0[s] = BLD(rx, xk + 0, 0);
        x1[s] = BLD(rx, xk + 64, 0);
        x2[s] = BLD(rx, xk + 128, 0);
        x3[s] = BLD(rx, xk + 192, 0);
        ws[s] = BLD(rs, kb * 16, 0);
      }
      v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < NC; s++) {
        const int kb = kb0 + s;
        v4i cx2 = x2[s], cx3 = x3[s];
        if ((kb & 3) == 3) {
          cx2 = apply_inv_rope_v4i(cx2, freqs_row, kg * 8);
          cx3 = apply_inv_rope_v4i(cx3, freqs_row, 32 + kg * 8);
        }
        const float s0 = __int_as_float(ws[s].x), s1 = __int_as_float(ws[s].y);
        const float s2 = __int_as_float(ws[s].z), s3 = __int_as_float(ws[s].w);
        v4f p0 = mfma_bf16(lo_bf4(x0[s]), unpack_fp8x4_bf16(w0[s].x), (v4f){0,0,0,0});
        p0 = mfma_bf16(hi_bf4(x0[s]), unpack_fp8x4_bf16(w0[s].y), p0);
        v4f p1 = mfma_bf16(lo_bf4(x1[s]), unpack_fp8x4_bf16(w0[s].z), (v4f){0,0,0,0});
        p1 = mfma_bf16(hi_bf4(x1[s]), unpack_fp8x4_bf16(w0[s].w), p1);
        v4f p2 = mfma_bf16(lo_bf4(cx2), unpack_fp8x4_bf16(w1[s].x), (v4f){0,0,0,0});
        p2 = mfma_bf16(hi_bf4(cx2), unpack_fp8x4_bf16(w1[s].y), p2);
        v4f p3 = mfma_bf16(lo_bf4(cx3), unpack_fp8x4_bf16(w1[s].z), (v4f){0,0,0,0});
        p3 = mfma_bf16(hi_bf4(cx3), unpack_fp8x4_bf16(w1[s].w), p3);
        acc += p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3;
      }
#pragma unroll
      for (int r = 0; r < 4; r++) sm.mix.red[wave][0][kg * 4 + r][lane16] = acc[r];
      bar();
      if (wave == 0) {
        const auto rp = rsrc(lt.woa_sk_part);
        const int r_loc = lane >> 2, q4 = (lane & 3) * 4;
        v4f my_v = {0.f, 0.f, 0.f, 0.f};
        if (r_loc < p.M) {
#pragma unroll
          for (int k = 0; k < 4; k++) {
            // Pair adjacent K128 blocks exactly as in the original SK2 accumulation.
            if constexpr (WOA_SPLITS == 4) {
              const int j = q4 + k;
              my_v[k] = ((sm.mix.red[0][0][r_loc][j] + sm.mix.red[1][0][r_loc][j])
                       + (sm.mix.red[2][0][r_loc][j] + sm.mix.red[3][0][r_loc][j]))
                       + (sm.mix.red[4][0][r_loc][j] + sm.mix.red[5][0][r_loc][j])
                       + (sm.mix.red[6][0][r_loc][j] + sm.mix.red[7][0][r_loc][j]);
            } else {
              my_v[k] = (sm.mix.red[0][0][r_loc][q4 + k] + sm.mix.red[1][0][r_loc][q4 + k]
                     + sm.mix.red[2][0][r_loc][q4 + k] + sm.mix.red[3][0][r_loc][q4 + k])
                    + (sm.mix.red[4][0][r_loc][q4 + k] + sm.mix.red[5][0][r_loc][q4 + k]
                     + sm.mix.red[6][0][r_loc][q4 + k] + sm.mix.red[7][0][r_loc][q4 + k]);
            }
          }
          const uint32_t poff = (uint32_t)(((sk * 16 + r_loc) * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 4);
          __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, my_v), rp, poff, 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        int is_last = 0;
        if (lane == 0) {
          is_last = (atomicAdd(bank + PF_OFF_WOA_SK + tile_id, 1u) == WOA_SPLITS - 1) ? 1 : 0;
        }
        is_last = __builtin_amdgcn_readfirstlane(is_last);
        if (is_last) {
          if (r_loc < p.M) {
            const uint32_t off = (uint32_t)((r_loc * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 4);
            constexpr uint32_t stride = 16 * LT_O_Z * 4;
            v4f tot;
            if constexpr (WOA_SPLITS == 4) {
              const v4f p0 = __builtin_bit_cast(v4f, BLD(rp, off, A_SC1));
              const v4f p1 = __builtin_bit_cast(v4f, BLD(rp, off + stride, A_SC1));
              const v4f p2 = __builtin_bit_cast(v4f, BLD(rp, off + 2 * stride, A_SC1));
              const v4f p3 = __builtin_bit_cast(v4f, BLD(rp, off + 3 * stride, A_SC1));
              tot = (p0 + p1) + (p2 + p3);
            } else {
              tot = my_v + __builtin_bit_cast(v4f, BLD(rp, off + (1 - sk) * stride, A_SC1));
            }
            const v2i pk = {
                (int)(f2bf(tot[0]) | (f2bf(tot[1]) << 16)),
                (int)(f2bf(tot[2]) | (f2bf(tot[3]) << 16)),
            };
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rsrc(lt.z_buf), (uint32_t)((r_loc * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 2), 0, A_SC1);
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          __builtin_amdgcn_wave_barrier();
          if (lane == 0) {
            const int grp = tile_id & 7;
            if (atomicAdd(bank + PF_OFF_WOA_CNT + grp * 16, 1u) + 1u == (unsigned)LT_WOA_GRP_TILES) {
              __builtin_amdgcn_raw_buffer_store_b32(
                  (int)epoch, rsrc(bank + PF_OFF_WOA_RDY), (uint32_t)(grp * 64), 0, A_SC1);
            }
          }
        }
      }
    } else {
      // NMT == 2 (17..32) and NMT == 3 (33..48): 128 tiles x SK=2 (256 WGs = 1-WG/CU!)
      // Reads wo_a_pack ONCE (9.4 MB instead of 18.8/28.2 MB!) and shares FP8->BF16 unpack across ALL NMT M-tiles!
      const int sk      = b & 1;
      const int tile_id = b >> 1;      // 0..127
      const int n16     = tile_id & 63;
      const int g       = tile_id >> 6;
      constexpr int NC  = 2;
      const int kb0     = (sk * 8 + wave) * NC;
      const auto rx = rsrc(lt.o);
      const auto rw = rsrc(lt.wo_a_pack + ((size_t)g * 64 + (size_t)n16) * NKB * 2048);
      const auto rs = rsrc(lt.wo_a_scale + ((size_t)g * 32 + (size_t)(n16 >> 1)) * (LT_O_D / 32));
      int xb[NMT];
      const float* frow[NMT];
      v4f acc[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int rc = (t * 16 + lane16 < p.M) ? (t * 16 + lane16) : 0;
        xb[t] = ((rc * LT_O_GROUPS + g) * LT_O_D + kg * 8) * 2;
        const int64_t pos_t = lt.pos_i64
            ? reinterpret_cast<const int64_t*>(lt.positions)[rc]
            : (int64_t)reinterpret_cast<const int32_t*>(lt.positions)[rc];
        frow[t] = lt.freqs_real + pos_t * 64;
        acc[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      }
      v4i w0 = BLD(rw, kb0 * 2048 + lane * 16 + 0, A_W);
      v4i w1 = BLD(rw, kb0 * 2048 + lane * 16 + 1024, A_W);
      v4i ws = BLD(rs, kb0 * 16, 0);
#pragma nounroll
      for (int s = 0; s < NC; s++) {
        const int kb = kb0 + s;
        const bool do_irope = ((kb & 3) == 3);
        const float s0 = __int_as_float(ws.x), s1 = __int_as_float(ws.y);
        const float s2 = __int_as_float(ws.z), s3 = __int_as_float(ws.w);
        if (s + 1 < NC) ws = BLD(rs, (kb + 1) * 16, 0);
        {
          const v4s bw0 = unpack_fp8x4_bf16(w0.x), bw1 = unpack_fp8x4_bf16(w0.y);
          const v4s bw2 = unpack_fp8x4_bf16(w0.z), bw3 = unpack_fp8x4_bf16(w0.w);
          if (s + 1 < NC) w0 = BLD(rw, (kb + 1) * 2048 + lane * 16 + 0, A_W);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            const v4i x0 = BLD(rx, xb[t] + kb * 256 + 0, 0);
            const v4i x1 = BLD(rx, xb[t] + kb * 256 + 64, 0);
            v4f p0 = mfma_bf16(hi_bf4(x0), bw1, mfma_bf16(lo_bf4(x0), bw0, (v4f){0,0,0,0}));
            v4f p1 = mfma_bf16(hi_bf4(x1), bw3, mfma_bf16(lo_bf4(x1), bw2, (v4f){0,0,0,0}));
            acc[t] += p0 * s0 + p1 * s1;
          }
        }
        {
          const v4s cw0 = unpack_fp8x4_bf16(w1.x), cw1 = unpack_fp8x4_bf16(w1.y);
          const v4s cw2 = unpack_fp8x4_bf16(w1.z), cw3 = unpack_fp8x4_bf16(w1.w);
          if (s + 1 < NC) w1 = BLD(rw, (kb + 1) * 2048 + lane * 16 + 1024, A_W);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4i x2 = BLD(rx, xb[t] + kb * 256 + 128, 0);
            v4i x3 = BLD(rx, xb[t] + kb * 256 + 192, 0);
            if (do_irope) {
              x2 = apply_inv_rope_v4i(x2, frow[t], kg * 8);
              x3 = apply_inv_rope_v4i(x3, frow[t], 32 + kg * 8);
            }
            v4f p2 = mfma_bf16(hi_bf4(x2), cw1, mfma_bf16(lo_bf4(x2), cw0, (v4f){0,0,0,0}));
            v4f p3 = mfma_bf16(hi_bf4(x3), cw3, mfma_bf16(lo_bf4(x3), cw2, (v4f){0,0,0,0}));
            acc[t] += p2 * s2 + p3 * s3;
          }
        }
      }
      const auto rp = rsrc(lt.woa_sk_part);
      const int m_pad = NMT * 16;
      for (int t = 0; t < NMT; t++) {
        if (t > 0) bar();
#pragma unroll
        for (int r = 0; r < 4; r++) sm.mix.red[wave][0][kg * 4 + r][lane16] = acc[t][r];
        bar();
        if (wave == 0) {
          const int r_loc = lane >> 2, q4 = (lane & 3) * 4;
          const int row = t * 16 + r_loc;
          if (row < p.M) {
            v4f my_v;
#pragma unroll
            for (int k = 0; k < 4; k++) {
              my_v[k] = (sm.mix.red[0][0][r_loc][q4 + k] + sm.mix.red[1][0][r_loc][q4 + k]
                       + sm.mix.red[2][0][r_loc][q4 + k] + sm.mix.red[3][0][r_loc][q4 + k])
                      + (sm.mix.red[4][0][r_loc][q4 + k] + sm.mix.red[5][0][r_loc][q4 + k]
                       + sm.mix.red[6][0][r_loc][q4 + k] + sm.mix.red[7][0][r_loc][q4 + k]);
            }
            const uint32_t poff = (uint32_t)(((sk * m_pad + row) * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 4);
            __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, my_v), rp, poff, 0, A_SC1);
          }
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        s_is_last = (atomicAdd(bank + PF_OFF_WOA_SK + tile_id, 1u) == 1u) ? 1 : 0;
      }
      bar();
      if (__builtin_amdgcn_readfirstlane(s_is_last)) {
        // Parallel reduce across all 8 waves: 192 = 48 rows * 4 quads -> 1 single pass across 192 threads!
        if (tid < p.M * 4) {
          const int row = tid >> 2, q4 = (tid & 3) * 4;
          const uint32_t off0 = (uint32_t)(((0 * m_pad + row) * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 4);
          const uint32_t off1 = (uint32_t)(((1 * m_pad + row) * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 4);
          const v4f v0 = __builtin_bit_cast(v4f, BLD(rp, off0, A_SC1));
          const v4f v1 = __builtin_bit_cast(v4f, BLD(rp, off1, A_SC1));
          const v4f tot = v0 + v1;
          const v2i pk = {
              (int)(f2bf(tot[0]) | (f2bf(tot[1]) << 16)),
              (int)(f2bf(tot[2]) | (f2bf(tot[3]) << 16)),
          };
          __builtin_amdgcn_raw_buffer_store_b64(
              pk, rsrc(lt.z_buf), (uint32_t)((row * LT_O_Z + g * LT_O_R + n16 * 16 + q4) * 2), 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        bar();
        if (tid == 0) {
          const int grp = tile_id & 7;
          if (atomicAdd(bank + PF_OFF_WOA_CNT + grp * 16, 1u) + 1u == (unsigned)LT_WOA_GRP_TILES) {
            __builtin_amdgcn_raw_buffer_store_b32(
                (int)epoch, rsrc(bank + PF_OFF_WOA_RDY), (uint32_t)(grp * 64), 0, A_SC1);
          }
        }
      }
    }
    bar();
  } else if (b >= 256 && b < 256 + AR_MIX_SPLITS) {
    // WGs 256..275: attn_hc mix_stats + Sinkhorn IN PARALLEL with wo_a (276 <= 304 CUs = 1-WG/CU!)
    run_mhc_mix_stats_512t(
        lt.residual_in, lt.attn_hc_fn, lt.attn_hc_scale, lt.attn_hc_base,
        lt.attn_part_mix, lt.attn_part_sq,
        lt.attn_pre_out, lt.attn_post_buf, lt.attn_comb_buf,
        bank, PF_OFF_AMIX_DONE, PF_OFF_AMIX_RDY,
        epoch, b - 256, p.M, ap.sinkhorn_iters, ap.rms_eps, ap.hc_eps,
        tid, wave, lane, sm.mix.red, s_sq_red, s_is_last);
    bar();
  } else if (b == (IS_M1 ? 298 : 580)) {
    // Dedicated obank zeroing WG (298 for 304-WG IS_M1, 550 for 608-WG -> ZERO overlap with Stage 0/1 WGs!)
    const auto r_obank = rsrc(p.pflags + (par ^ 1) * PF_BANK_STRIDE);
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_RTR_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_XQ_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_SH_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_RDY_CNT * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_FIN_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_MIX_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_GU_Q * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_DN_Q * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AMIX_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_ACONS_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AF_QN_DONE * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_AF_CLAIM * 4), 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)(PF_OFF_DN_FIN * 4), 0, A_SC1);
    }
    if (tid < DN_TILES_PER_GRP) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_COL_DONE + tid * 16) * 4), 0, A_SC1);
    }
    if (tid < 384) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_GU_DONE + tid * 8) * 4), 0, A_SC1);
    }
    if (tid < 128) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_WOA_SK + tid) * 4), 0, A_SC1);
    }
    if (tid < 8) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_WOA_CNT + tid * 16) * 4), 0, A_SC1);
    }
    if (tid < 16 * GU_TILES_PER_GRP) {
      __builtin_amdgcn_raw_buffer_store_b32(0, r_obank, (uint32_t)((PF_OFF_GU_PAIR + tid) * 4), 0, A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), 0, A_SC1);
    }
  } else if constexpr (IS_M1) {
    if (b == 299) {
      // Dedicated IS_M1 wo_a barrier WG (299 -> ZERO overlap with mix_wg0=277..296 and obank=298!)
      if (tid < LT_WOA_WGS) {
        const uint32_t foff = (uint32_t)(tid * 4);
        unsigned f = (unsigned)BLD1(rsrc(bank + PF_OFF_WOA_M1FLG), foff, A_SC1);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(rsrc(bank + PF_OFF_WOA_M1FLG), foff, A_SC1);
        }
      }
      bar();
      if (tid < 8) {
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_OFF_WOA_RDY), (uint32_t)(tid * 64), 0, A_SC1);
      }
    }
  }
  if (IS_M1 ? (b < LT_NTILE_PROD) : (b >= 276 && b < 276 + LT_NTILE_PROD)) {
    // Disjoint t=0 Stage 0b: preloads ALL 10.5 MB wo_b_pack into VGPRs IN PARALLEL with wo_a!
    const int tb = IS_M1 ? b : (b - 276);  // 0..159
    constexpr int NKB = LT_O_Z / 128;      // 16
    constexpr int NC  = NKB / 8;           // 2
    const auto rx  = rsrc(lt.z_buf);
    const auto rw0 = rsrc(lt.wo_b_pack + (size_t)(2 * tb + 0) * NKB * 2048);
    const auto rw1 = rsrc(lt.wo_b_pack + (size_t)(2 * tb + 1) * NKB * 2048);
    const auto rs  = rsrc(lt.wo_b_scale + (size_t)tb * (LT_O_Z / 32));
    const int kb0  = wave * NC;

    v4i w00   = BLD(rw0, kb0 * 2048 + lane * 16 + 0, A_W);
    v4i w10   = BLD(rw1, kb0 * 2048 + lane * 16 + 0, A_W);
    v4i w01   = BLD(rw0, kb0 * 2048 + lane * 16 + 1024, A_W);
    v4i w11   = BLD(rw1, kb0 * 2048 + lane * 16 + 1024, A_W);
    v4i w00_1, w10_1, w01_1, w11_1;
    if constexpr (NMT == 1 && NC > 1) {
      w00_1 = BLD(rw0, (kb0 + 1) * 2048 + lane * 16 + 0, A_W);
      w10_1 = BLD(rw1, (kb0 + 1) * 2048 + lane * 16 + 0, A_W);
      w01_1 = BLD(rw0, (kb0 + 1) * 2048 + lane * 16 + 1024, A_W);
      w11_1 = BLD(rw1, (kb0 + 1) * 2048 + lane * 16 + 1024, A_W);
    }
    v4i ws_cur = BLD(rs, kb0 * 16, 0);
    v4i ws_nxt = (NC > 1) ? BLD(rs, (kb0 + 1) * 16, 0) : ws_cur;
    if constexpr (IS_M1) {
      if (tid == 0) {
        const auto r_rdy = rsrc(bank + PF_OFF_WOA_RDY);
        const uint32_t roff = (uint32_t)((tb & 7) * 64);
        unsigned rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        for (int spin = 0; rv != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        }
      }
      bar();
      inv_l1();
      // Wave-aligned in-LDS reduction of SK=4 partials -> s_z_m1[wave*256 .. +255]
      const auto rp = rsrc(lt.woa_sk_part);
      if constexpr (TP_DEG == 4) {
        const int k_idx = wave * 256 + lane * 4;
        v4f sp0 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)0 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp1 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)1 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp2 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)2 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp3 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)3 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sv = (sp0 + sp1) + (sp2 + sp3);
        *reinterpret_cast<v2i*>(&s_z_m1[k_idx]) = (v2i){
            (int)(f2bf(sv[0]) | (f2bf(sv[1]) << 16)),
            (int)(f2bf(sv[2]) | (f2bf(sv[3]) << 16))
        };
      } else if (lane < 32) {
        const int k_idx = wave * 128 + lane * 4;
        v4f sp0 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)0 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp1 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)1 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp2 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)2 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sp3 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)3 * LT_O_Z + k_idx) * 4), A_SC1));
        v4f sv = (sp0 + sp1) + (sp2 + sp3);
        *reinterpret_cast<v2i*>(&s_z_m1[k_idx]) = (v2i){
            (int)(f2bf(sv[0]) | (f2bf(sv[1]) << 16)),
            (int)(f2bf(sv[2]) | (f2bf(sv[3]) << 16))
        };
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      __builtin_amdgcn_wave_barrier();
    } else {
      // Spin on 8 striped wo_a group ready flags
      if (tid < 8) {
        const auto r_rdy = rsrc(bank + PF_OFF_WOA_RDY);
        const uint32_t roff = (uint32_t)(tid * 64);
        unsigned rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        for (int spin = 0; rv != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        }
      }
      bar();
      inv_l1();
    }

    int xb[NMT];
    v4f acc0[NMT], acc1[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int rc = (t * 16 + lane16 < p.M) ? (t * 16 + lane16) : 0;
      xb[t] = (rc * LT_O_Z + kg * 8) * 2;
      acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }
    if constexpr (NMT == 1) {
#pragma unroll
      for (int i = 0; i < NC; i++) {
        const int kb = kb0 + i;
        v4i x0, x1, x2, x3;
        if constexpr (IS_M1) {
          const int ks = kb * 128 + kg * 8;
          x0 = *reinterpret_cast<const v4i*>(&s_z_m1[ks + 0]);
          x1 = *reinterpret_cast<const v4i*>(&s_z_m1[ks + 32]);
          x2 = *reinterpret_cast<const v4i*>(&s_z_m1[ks + 64]);
          x3 = *reinterpret_cast<const v4i*>(&s_z_m1[ks + 96]);
        } else {
          const int xk = xb[0] + kb * 256;
          x0 = BLD(rx, xk + 0, 0); x1 = BLD(rx, xk + 64, 0);
          x2 = BLD(rx, xk + 128, 0); x3 = BLD(rx, xk + 192, 0);
        }
        const v4i ws_i = (i == 0) ? ws_cur : ws_nxt;
        const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
        const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);
        v4f p0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(w00.x), (v4f){0,0,0,0});
        p0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(w00.y), p0);
        v4f p1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(w00.z), (v4f){0,0,0,0});
        p1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(w00.w), p1);
        if (i + 1 < NC) w00 = w00_1;
        v4f q0 = mfma_bf16(lo_bf4(x0), unpack_fp8x4_bf16(w10.x), (v4f){0,0,0,0});
        q0 = mfma_bf16(hi_bf4(x0), unpack_fp8x4_bf16(w10.y), q0);
        v4f q1 = mfma_bf16(lo_bf4(x1), unpack_fp8x4_bf16(w10.z), (v4f){0,0,0,0});
        q1 = mfma_bf16(hi_bf4(x1), unpack_fp8x4_bf16(w10.w), q1);
        if (i + 1 < NC) w10 = w10_1;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc0[0][r] += p0[r] * s0 + p1[r] * s1;
          acc1[0][r] += q0[r] * s0 + q1[r] * s1;
        }
        p0 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(w01.x), (v4f){0,0,0,0});
        p0 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(w01.y), p0);
        p1 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(w01.z), (v4f){0,0,0,0});
        p1 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(w01.w), p1);
        if (i + 1 < NC) w01 = w01_1;
        q0 = mfma_bf16(lo_bf4(x2), unpack_fp8x4_bf16(w11.x), (v4f){0,0,0,0});
        q0 = mfma_bf16(hi_bf4(x2), unpack_fp8x4_bf16(w11.y), q0);
        q1 = mfma_bf16(lo_bf4(x3), unpack_fp8x4_bf16(w11.z), (v4f){0,0,0,0});
        q1 = mfma_bf16(hi_bf4(x3), unpack_fp8x4_bf16(w11.w), q1);
        if (i + 1 < NC) w11 = w11_1;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc0[0][r] += p0[r] * s2 + p1[r] * s3;
          acc1[0][r] += q0[r] * s2 + q1[r] * s3;
        }
      }
    } else if constexpr (NMT == 3) {
#pragma nounroll
      for (int i = 0; i < NC; i++) {
        const int kb = kb0 + i;
        const v4i ws_i = (i == 0) ? ws_cur : ws_nxt;
        const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
        const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);
        {
          const v4s bw0 = unpack_fp8x4_bf16(w00.x), bw1 = unpack_fp8x4_bf16(w00.y);
          const v4s bw2 = unpack_fp8x4_bf16(w00.z), bw3 = unpack_fp8x4_bf16(w00.w);
          if (i + 1 < NC) w00 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 0, 2);
          const v4s cw0 = unpack_fp8x4_bf16(w10.x), cw1 = unpack_fp8x4_bf16(w10.y);
          const v4s cw2 = unpack_fp8x4_bf16(w10.z), cw3 = unpack_fp8x4_bf16(w10.w);
          if (i + 1 < NC) w10 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 0, 2);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            const v4i x0 = BLD(rx, xb[t] + kb * 256 + 0, 0);
            const v4i x1 = BLD(rx, xb[t] + kb * 256 + 64, 0);
            v4f p0 = mfma_bf16(lo_bf4(x0), bw0, (v4f){0,0,0,0}); p0 = mfma_bf16(hi_bf4(x0), bw1, p0);
            v4f p1 = mfma_bf16(lo_bf4(x1), bw2, (v4f){0,0,0,0}); p1 = mfma_bf16(hi_bf4(x1), bw3, p1);
            acc0[t] += p0 * s0 + p1 * s1;
            v4f q0 = mfma_bf16(lo_bf4(x0), cw0, (v4f){0,0,0,0}); q0 = mfma_bf16(hi_bf4(x0), cw1, q0);
            v4f q1 = mfma_bf16(lo_bf4(x1), cw2, (v4f){0,0,0,0}); q1 = mfma_bf16(hi_bf4(x1), cw3, q1);
            acc1[t] += q0 * s0 + q1 * s1;
          }
        }
        {
          const v4s bw0 = unpack_fp8x4_bf16(w01.x), bw1 = unpack_fp8x4_bf16(w01.y);
          const v4s bw2 = unpack_fp8x4_bf16(w01.z), bw3 = unpack_fp8x4_bf16(w01.w);
          if (i + 1 < NC) w01 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 1024, 2);
          const v4s cw0 = unpack_fp8x4_bf16(w11.x), cw1 = unpack_fp8x4_bf16(w11.y);
          const v4s cw2 = unpack_fp8x4_bf16(w11.z), cw3 = unpack_fp8x4_bf16(w11.w);
          if (i + 1 < NC) w11 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 1024, 2);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            const v4i x2 = BLD(rx, xb[t] + kb * 256 + 128, 0);
            const v4i x3 = BLD(rx, xb[t] + kb * 256 + 192, 0);
            v4f p2 = mfma_bf16(lo_bf4(x2), bw0, (v4f){0,0,0,0}); p2 = mfma_bf16(hi_bf4(x2), bw1, p2);
            v4f p3 = mfma_bf16(lo_bf4(x3), bw2, (v4f){0,0,0,0}); p3 = mfma_bf16(hi_bf4(x3), bw3, p3);
            acc0[t] += p2 * s2 + p3 * s3;
            v4f q2 = mfma_bf16(lo_bf4(x2), cw0, (v4f){0,0,0,0}); q2 = mfma_bf16(hi_bf4(x2), cw1, q2);
            v4f q3 = mfma_bf16(lo_bf4(x3), cw2, (v4f){0,0,0,0}); q3 = mfma_bf16(hi_bf4(x3), cw3, q3);
            acc1[t] += q2 * s2 + q3 * s3;
          }
        }
      }
    } else {
#pragma nounroll
      for (int i = 0; i < NC; i++) {
        const int kb = kb0 + i;
        const v4i ws_i = (i == 0) ? ws_cur : ws_nxt;
        const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
        const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);
        {
          v4i x0_a[NMT], x1_a[NMT];
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            x0_a[t] = BLD(rx, xb[t] + kb * 256 + 0, 0);
            x1_a[t] = BLD(rx, xb[t] + kb * 256 + 64, 0);
          }
          {
            const v4s bw0 = unpack_fp8x4_bf16(w00.x), bw1 = unpack_fp8x4_bf16(w00.y);
            const v4s bw2 = unpack_fp8x4_bf16(w00.z), bw3 = unpack_fp8x4_bf16(w00.w);
            if (i + 1 < NC) w00 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 0, 2);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f p0 = mfma_bf16(lo_bf4(x0_a[t]), bw0, (v4f){0,0,0,0});
              p0 = mfma_bf16(hi_bf4(x0_a[t]), bw1, p0);
              v4f p1 = mfma_bf16(lo_bf4(x1_a[t]), bw2, (v4f){0,0,0,0});
              p1 = mfma_bf16(hi_bf4(x1_a[t]), bw3, p1);
#pragma unroll
              for (int r = 0; r < 4; r++) acc0[t][r] += p0[r] * s0 + p1[r] * s1;
            }
          }
          {
            const v4s cw0 = unpack_fp8x4_bf16(w10.x), cw1 = unpack_fp8x4_bf16(w10.y);
            const v4s cw2 = unpack_fp8x4_bf16(w10.z), cw3 = unpack_fp8x4_bf16(w10.w);
            if (i + 1 < NC) w10 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 0, 2);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f q0 = mfma_bf16(lo_bf4(x0_a[t]), cw0, (v4f){0,0,0,0});
              q0 = mfma_bf16(hi_bf4(x0_a[t]), cw1, q0);
              v4f q1 = mfma_bf16(lo_bf4(x1_a[t]), cw2, (v4f){0,0,0,0});
              q1 = mfma_bf16(hi_bf4(x1_a[t]), cw3, q1);
#pragma unroll
              for (int r = 0; r < 4; r++) acc1[t][r] += q0[r] * s0 + q1[r] * s1;
            }
          }
        }
        {
          v4i x2_a[NMT], x3_a[NMT];
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            x2_a[t] = BLD(rx, xb[t] + kb * 256 + 128, 0);
            x3_a[t] = BLD(rx, xb[t] + kb * 256 + 192, 0);
          }
          {
            const v4s bw0 = unpack_fp8x4_bf16(w01.x), bw1 = unpack_fp8x4_bf16(w01.y);
            const v4s bw2 = unpack_fp8x4_bf16(w01.z), bw3 = unpack_fp8x4_bf16(w01.w);
            if (i + 1 < NC) w01 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 1024, 2);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f p0 = mfma_bf16(lo_bf4(x2_a[t]), bw0, (v4f){0,0,0,0});
              p0 = mfma_bf16(hi_bf4(x2_a[t]), bw1, p0);
              v4f p1 = mfma_bf16(lo_bf4(x3_a[t]), bw2, (v4f){0,0,0,0});
              p1 = mfma_bf16(hi_bf4(x3_a[t]), bw3, p1);
#pragma unroll
              for (int r = 0; r < 4; r++) acc0[t][r] += p0[r] * s2 + p1[r] * s3;
            }
          }
          {
            const v4s cw0 = unpack_fp8x4_bf16(w11.x), cw1 = unpack_fp8x4_bf16(w11.y);
            const v4s cw2 = unpack_fp8x4_bf16(w11.z), cw3 = unpack_fp8x4_bf16(w11.w);
            if (i + 1 < NC) w11 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 1024, 2);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f q0 = mfma_bf16(lo_bf4(x2_a[t]), cw0, (v4f){0,0,0,0});
              q0 = mfma_bf16(hi_bf4(x2_a[t]), cw1, q0);
              v4f q1 = mfma_bf16(lo_bf4(x3_a[t]), cw2, (v4f){0,0,0,0});
              q1 = mfma_bf16(hi_bf4(x3_a[t]), cw3, q1);
#pragma unroll
              for (int r = 0; r < 4; r++) acc1[t][r] += q0[r] * s2 + q1[r] * s3;
            }
          }
        }
      }
    }
    // Write wo_b partials to IPC buffer (or p.out scratch when skip_ar!)
    for (int t = 0; t < NMT; t++) {
      if (t > 0) bar();
      if constexpr (IS_M1) {
        if (kg == 0) {
          sm.mix.red[wave][0][0][lane16] = acc0[0][0];
          sm.mix.red[wave][1][0][lane16] = acc1[0][0];
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          sm.mix.red[wave][0][kg * 4 + r][lane16] = acc0[t][r];
          sm.mix.red[wave][1][kg * 4 + r][lane16] = acc1[t][r];
        }
      }
      bar();
      if constexpr (IS_M1) {
        if (wave == 0 && lane < 4) {
          const int q8 = lane, ti = q8 >> 1, h8 = q8 & 1;
          v4i pk;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
            const float s0 = (sm.mix.red[0][ti][0][c0] + sm.mix.red[1][ti][0][c0]
                            + sm.mix.red[2][ti][0][c0] + sm.mix.red[3][ti][0][c0])
                           + (sm.mix.red[4][ti][0][c0] + sm.mix.red[5][ti][0][c0]
                            + sm.mix.red[6][ti][0][c0] + sm.mix.red[7][ti][0][c0]);
            const float s1 = (sm.mix.red[0][ti][0][c1] + sm.mix.red[1][ti][0][c1]
                            + sm.mix.red[2][ti][0][c1] + sm.mix.red[3][ti][0][c1])
                           + (sm.mix.red[4][ti][0][c1] + sm.mix.red[5][ti][0][c1]
                            + sm.mix.red[6][ti][0][c1] + sm.mix.red[7][ti][0][c1]);
            pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
          }
          if (do_ar) {
            const uint32_t off = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + (tb * 32 + q8 * 8) * 2);
#pragma nounroll
            for (int peer = 0; peer < ap.tp; peer++) {
              const auto rp = rsrc(ap.ipc[peer]);
              if (peer == ap.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SC1);
              else __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SYS);
            }
          } else {
            const uint32_t off = (uint32_t)((tb * 32 + q8 * 8) * 2);
            __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.out), off, 0, A_SC1);
          }
        }
      } else {
        const int m_cur = t * 16;
        const int m_rem = min(16, p.M - m_cur);
        // IPC: one wave per peer, one lane per 16-byte chunk of a row.
        // Scratch: each wave writes a different row (possibly two per M tile).
        const int q8 = lane & 3;
        const int first_row = do_ar ? lane >> 2 : wave;
        if (do_ar ? wave < ap.tp : lane < 4) {
          for (int r_loc = first_row; r_loc < m_rem; r_loc += do_ar ? 16 : 8) {
            const int ti = q8 >> 1, h8 = q8 & 1;
            v4i pk;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
              const float s0 = (sm.mix.red[0][ti][r_loc][c0] + sm.mix.red[1][ti][r_loc][c0]
                              + sm.mix.red[2][ti][r_loc][c0] + sm.mix.red[3][ti][r_loc][c0])
                             + (sm.mix.red[4][ti][r_loc][c0] + sm.mix.red[5][ti][r_loc][c0]
                              + sm.mix.red[6][ti][r_loc][c0] + sm.mix.red[7][ti][r_loc][c0]);
              const float s1 = (sm.mix.red[0][ti][r_loc][c1] + sm.mix.red[1][ti][r_loc][c1]
                              + sm.mix.red[2][ti][r_loc][c1] + sm.mix.red[3][ti][r_loc][c1])
                             + (sm.mix.red[4][ti][r_loc][c1] + sm.mix.red[5][ti][r_loc][c1]
                              + sm.mix.red[6][ti][r_loc][c1] + sm.mix.red[7][ti][r_loc][c1]);
              pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
            }
            const uint32_t off = ((m_cur + r_loc) * H + tb * 32 + q8 * 8) * 2;
            if (do_ar) {
              const auto dst = rsrc(ap.ipc[wave]);
              const uint32_t peer_off = attn_ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + off;
              if (wave == ap.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, dst, peer_off, 0, A_SC1);
              else __builtin_amdgcn_raw_buffer_store_b128(pk, dst, peer_off, 0, A_SYS);
            } else {
              __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.out), off, 0, A_SC1);
            }
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (IS_M1 || !do_ar) bar();
    if (do_ar) {
      // Every multirow wave drained all payload writes to its own peer above.
      // Single-row sends use wave 0 and need the workgroup barrier.
      if (lane == 0 && wave < ap.tp) {
        const uint32_t foff = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + ap.rank * AR_PEER_STRIDE + AR_FLAG_OFF + tb * 64);
        const auto rp = rsrc(ap.ipc[wave]);
        if (wave == ap.rank) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SC1);
        else __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SYS);
      }
    } else if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)ep31, rsrc(bank), (uint32_t)((PF_OFF_GU_RDY + tb * 8) * 4), 0, A_SC1);
    }
    bar();
  } else if (IS_M1 ? (b >= 160 && b < 200) : (b >= 436 && b < 436 + (min(M_u, 14) * AR_P4_STRIPES))) {
    if constexpr (IS_M1) {
      // IS_M1: 40-chunk consumer on WGs 160..199 (1-WG/CU with wo_b WGs 0..159 -> ZERO deadlock with Stage 1!)
      if (tid < 64) {
        const int ch = b - 160;  // 0..39
        const int col2 = ch * 128 + tid * 2;
        const uint32_t g_pk = *reinterpret_cast<const uint32_t*>(lt.post_attn_nw + col2);
        uint32_t r_pk[4];
#pragma unroll
        for (int j = 0; j < 4; j++) r_pk[j] = *reinterpret_cast<const uint32_t*>(lt.residual_in + (size_t)j * H + col2);
        // Wait on ONLY 4 wo_b tiles (4*tp <= 16 flags!)
        const int n_src = do_ar ? ap.tp : 1;
        const int n_flags = n_src * 4;
        const int tile0 = ch * 4;
        if (tid < n_flags) {
          const int si = tid >> 2;
          const int tl = tile0 + (tid & 3);
          if (do_ar) {
            const bool is_self = (si == ap.rank);
            const uint32_t foff = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + si * AR_PEER_STRIDE + AR_FLAG_OFF + tl * 64);
            const auto r_loc = rsrc(ap.ipc[ap.rank]);
            unsigned f = is_self ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
            for (int spin = 0; f != epoch; spin++) {
              if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
              if (spin >= 128) __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              f = is_self ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
            }
          } else {
            const uint32_t foff = (uint32_t)((PF_OFF_GU_RDY + tl * 8) * 4);
            const unsigned target = ep31;
            unsigned f = (unsigned)BLD1(rsrc(bank), foff, A_SC1);
            for (int spin = 0; f != target; spin++) {
              if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
              if (spin >= 128) __builtin_amdgcn_s_sleep(1);
              f = (unsigned)BLD1(rsrc(bank), foff, A_SC1);
            }
          }
        }
        __builtin_amdgcn_wave_barrier();
        if (tid == 0) {
          unsigned mr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_AMIX_RDY * 4), A_SC1);
          for (int spin = 0; mr != epoch; spin++) {
            if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
            if (spin >= 128) __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            mr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_AMIX_RDY * 4), A_SC1);
          }
        }
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        inv_l1();
        const v4f pv_v  = __builtin_bit_cast(v4f, BLD(rsrc(lt.attn_post_buf), 0u, A_SC1));
        const v4f prv_v = __builtin_bit_cast(v4f, BLD(rsrc(lt.attn_pre_out),  0u, A_SC1));
        const auto r_comb = rsrc(lt.attn_comb_buf);
        const v4f c0_v = __builtin_bit_cast(v4f, BLD(r_comb,  0u, A_SC1));
        const v4f c1_v = __builtin_bit_cast(v4f, BLD(r_comb, 16u, A_SC1));
        const v4f c2_v = __builtin_bit_cast(v4f, BLD(r_comb, 32u, A_SC1));
        const v4f c3_v = __builtin_bit_cast(v4f, BLD(r_comb, 48u, A_SC1));
        float y0 = 0.f, y1 = 0.f;
        if (do_ar) {
          const auto r_loc = rsrc(ap.ipc[ap.rank]);
#pragma nounroll
          for (int si = 0; si < ap.tp; si++) {
            const uint32_t off0 = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + si * AR_PEER_STRIDE + col2 * 2);
            const uint32_t pk = (si == ap.rank) ? (uint32_t)BLD1(r_loc, off0, A_SC1) : (uint32_t)BLD1(r_loc, off0, A_SYS);
            y0 += bf2f(pk & 0xffffu); y1 += bf2f(pk >> 16);
          }
          y0 = bf2f(f2bf(y0)); y1 = bf2f(f2bf(y1));
        } else {
          const uint32_t pk = (uint32_t)BLD1(rsrc(p.out), (uint32_t)(col2 * 2), A_SC1);
          y0 = bf2f(pk & 0xffffu); y1 = bf2f(pk >> 16);
        }
        const float rf00 = bf2f(r_pk[0] & 0xffffu), rf01 = bf2f(r_pk[0] >> 16);
        const float rf10 = bf2f(r_pk[1] & 0xffffu), rf11 = bf2f(r_pk[1] >> 16);
        const float rf20 = bf2f(r_pk[2] & 0xffffu), rf21 = bf2f(r_pk[2] >> 16);
        const float rf30 = bf2f(r_pk[3] & 0xffffu), rf31 = bf2f(r_pk[3] >> 16);
        float c0 = 0.f, c1 = 0.f;
        uint32_t res_out_pk[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float pv = pv_v[i], prv = prv_v[i];
          const float v0 = fmaf(pv, y0, fmaf(c0_v[i], rf00, fmaf(c1_v[i], rf10, fmaf(c2_v[i], rf20, c3_v[i] * rf30))));
          const float v1 = fmaf(pv, y1, fmaf(c0_v[i], rf01, fmaf(c1_v[i], rf11, fmaf(c2_v[i], rf21, c3_v[i] * rf31))));
          const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
          res_out_pk[i] = (b0 | (b1 << 16));
          c0 = fmaf(prv, bf2f(b0), c0); c1 = fmaf(prv, bf2f(b1), c1);
        }
        const float cf0 = bf2f(f2bf(c0)), cf1 = bf2f(f2bf(c1));
        const float ch_ss = wave_sum64(cf0 * cf0 + cf1 * cf1);
        const int ss_row_off = par * AR_MAX_ROWS * AR_P4_STRIPES;
        const auto r_ssb = rsrc(lt.attn_ss_buf);
        const auto r_sst = rsrc(lt.attn_ss_tag);
        if (tid == 0) {
          __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ch_ss), r_ssb, (uint32_t)((ss_row_off + ch) * 4), 0, A_SC1);
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_sst, (uint32_t)((ss_row_off + ch) * 64), 0, A_SC1);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __builtin_amdgcn_raw_buffer_store_b32((int)res_out_pk[i], rsrc(lt.res_after_attn), (uint32_t)(((size_t)i * H + col2) * 2), 0, A_SC1);
        }
        float val = 0.f;
        if (tid < 40) {
          unsigned tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + tid) * 64), A_SC1);
          for (int spin = 0; tag != epoch; spin++) {
            if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
            if (spin >= 128) __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + tid) * 64), A_SC1);
          }
          val = __int_as_float(BLD1(r_ssb, (uint32_t)((ss_row_off + tid) * 4), A_SC1));
        }
        const float inv_rms = rsqrtf(wave_sum64(val) / (float)H + lt.post_attn_eps);
        const uint32_t n0 = f2bf(cf0 * inv_rms * bf2f(g_pk & 0xffffu));
        const uint32_t n1 = f2bf(cf1 * inv_rms * bf2f(g_pk >> 16));
        __builtin_amdgcn_raw_buffer_store_b32((int)(n0 | (n1 << 16)), rsrc(lt.ffn_in), (uint32_t)(col2 * 2), 0, A_SC1);
        const float f0 = bf2f(n0), f1 = bf2f(n1);
        float am = fmaxf(fabsf(f0), fabsf(f1));
        am = dpp_max_xor1(am); am = dpp_max_xor2(am);
        am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
        am = fmaxf(am, __shfl_xor(am, 16)); am = fmaxf(am, __shfl_xor(am, 32));
        const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
        const float inv = fast_rcpf(sc);
        if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rsrc(p.xs_eo), (uint32_t)(ch * 4), 0, A_SC1);
        const uint32_t q_pair = __builtin_amdgcn_cvt_pk_fp8_f32(f0 * inv, f1 * inv, 0, false);
        const int kb_q = tid >> 4, l16_q = tid & 15, kg_q = l16_q >> 2, sub_q = l16_q & 3;
        uint32_t ev4 = (q_pair & 0xffu) << (sub_q * 8), od4 = ((q_pair >> 8) & 0xffu) << (sub_q * 8);
        ev4 |= __shfl_xor(ev4, 1); ev4 |= __shfl_xor(ev4, 2);
        od4 |= __shfl_xor(od4, 1); od4 |= __shfl_xor(od4, 2);
        if (sub_q == 0) {
          const size_t base = (size_t)ch * 32 + (kg_q * 4 + kb_q) * 2;
          __builtin_amdgcn_raw_buffer_store_b64((v2u){ev4, od4}, rsrc(p.xq_eo), (uint32_t)(base * 4), 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        if (tid == 0) {
          if (atomicAdd(bank + PF_OFF_ACONS_DONE, 1u) + 1u == 40u) {
#pragma unroll
            for (int si = 0; si < 8; si++) {
              __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_OFF_ATTN_DONE), (uint32_t)(si * 64), 0, A_SC1);
            }
          }
        }
      }
      bar();
    } else {
    // WGs 160..160+row_step*10-1 (<= 300 < 304 CUs = 100% 1-WG/CU!):
    // MULTI-WAVE PARALLEL ROWS (up to 4 waves/WG = 1 wave64/row, ZERO serial row loop, deferred res_out stores!)
    const int ac_id = b - 436;
    const int row_base = ac_id / AR_P4_STRIPES;
    const int s10   = ac_id - row_base * AR_P4_STRIPES;
    const int row_step = min(M_u, 14);
    const int my_m = row_base + wave * row_step;
    const int n_waves_row = (M_u + row_step - 1) / row_step;
    // Poll one tile flag per source and tile, once per workgroup.
    if (wave < (TP_DEG == 8 ? 2 : 1)) {
      const int n_src = do_ar ? ap.tp : 1;
      const int n_flags = n_src * 16;
      const int tile0 = s10 * 16;
      const int flg_id = wave * 64 + lane;
      if (flg_id < n_flags) {
        const int si = flg_id >> 4;
        const int tl = tile0 + (flg_id & 15);
        if (do_ar) {
          const uint32_t foff = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + si * AR_PEER_STRIDE + AR_FLAG_OFF + tl * 64);
          const auto r_loc = rsrc(ap.ipc[ap.rank]);
          unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
          for (int spin = 0; f != epoch; spin++) {
            if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
            if (spin >= 256) __builtin_amdgcn_s_sleep(1);
            f = (unsigned)BLD1(r_loc, foff, A_SYS);
          }
        } else {
          const uint32_t foff = (uint32_t)((PF_OFF_GU_RDY + tl * 8) * 4);
          const unsigned target = ep31;
          unsigned f = (unsigned)BLD1(rsrc(bank), foff, A_SC1);
          for (int spin = 0; f != target; spin++) {
            if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
            if (spin >= 256) __builtin_amdgcn_s_sleep(1);
            f = (unsigned)BLD1(rsrc(bank), foff, A_SC1);
          }
        }
      }
      if (wave == 0 && lane == 0) {
        unsigned mr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_AMIX_RDY * 4), A_SC1);
        for (int spin = 0; mr != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 256) __builtin_amdgcn_s_sleep(1);
          mr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_AMIX_RDY * 4), A_SC1);
        }
      }
    }
    bar();
    if (wave < n_waves_row && my_m < M_u) {
      const uint32_t col_byte = (uint32_t)((s10 * 512 + lane * 8) * 2);
      inv_l1();
      const auto r_res_in = rsrc(lt.residual_in);
      const v4i rr0 = BLD(r_res_in, (uint32_t)(((size_t)my_m * 4 + 0) * H * 2) + col_byte, 0);
      const v4i rr1 = BLD(r_res_in, (uint32_t)(((size_t)my_m * 4 + 1) * H * 2) + col_byte, 0);
      const v4i rr2 = BLD(r_res_in, (uint32_t)(((size_t)my_m * 4 + 2) * H * 2) + col_byte, 0);
      const v4i rr3 = BLD(r_res_in, (uint32_t)(((size_t)my_m * 4 + 3) * H * 2) + col_byte, 0);
      const v4f pv_v  = __builtin_bit_cast(v4f, BLD(rsrc(lt.attn_post_buf), (uint32_t)(my_m * 16), A_SC1));
      const v4f prv_v = __builtin_bit_cast(v4f, BLD(rsrc(lt.attn_pre_out),  (uint32_t)(my_m * 16), A_SC1));
      const auto r_comb = rsrc(lt.attn_comb_buf);
      const v4f c0_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((my_m * 16 + 0) * 4), A_SC1));
      const v4f c1_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((my_m * 16 + 4) * 4), A_SC1));
      const v4f c2_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((my_m * 16 + 8) * 4), A_SC1));
      const v4f c3_v = __builtin_bit_cast(v4f, BLD(r_comb, (uint32_t)((my_m * 16 + 12) * 4), A_SC1));

      v4i y_v;
      if (do_ar) {
        const auto r_loc = rsrc(ap.ipc[ap.rank]);
        const uint32_t base_off = (uint32_t)(attn_ipc_slot * AR_SLOT_BYTES + (size_t)my_m * H * 2) + col_byte;
        float yf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        auto acc_v = [&](const v4i& v) {
          yf[0] += bf2f((uint32_t)v[0] & 0xffffu); yf[1] += bf2f((uint32_t)v[0] >> 16);
          yf[2] += bf2f((uint32_t)v[1] & 0xffffu); yf[3] += bf2f((uint32_t)v[1] >> 16);
          yf[4] += bf2f((uint32_t)v[2] & 0xffffu); yf[5] += bf2f((uint32_t)v[2] >> 16);
          yf[6] += bf2f((uint32_t)v[3] & 0xffffu); yf[7] += bf2f((uint32_t)v[3] >> 16);
        };
        v4i pv_ar1[TP_DEG];
#pragma unroll
        for (int si = 0; si < TP_DEG; si++) {
          pv_ar1[si] = (si < ap.tp)
              ? BLD(r_loc, base_off + (uint32_t)si * AR_PEER_STRIDE, A_SYS)
              : (v4i){0,0,0,0};
        }
#pragma unroll
        for (int si = 0; si < TP_DEG; si++) {
          if (si < ap.tp) acc_v(pv_ar1[si]);
        }
        y_v = {
          (int)(f2bf(yf[0]) | (f2bf(yf[1]) << 16)),
          (int)(f2bf(yf[2]) | (f2bf(yf[3]) << 16)),
          (int)(f2bf(yf[4]) | (f2bf(yf[5]) << 16)),
          (int)(f2bf(yf[6]) | (f2bf(yf[7]) << 16)),
        };
      } else {
        y_v = BLD(rsrc(p.out), (uint32_t)((size_t)my_m * H * 2) + col_byte, A_SC1);
      }

      float c_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma nounroll
      for (int i = 0; i < 4; i++) {
        const float pv = pv_v[i], prv = prv_v[i];
        const float cv0 = c0_v[i], cv1 = c1_v[i], cv2 = c2_v[i], cv3 = c3_v[i];
        v4i out_r;
#pragma unroll
        for (int w = 0; w < 4; w++) {
          const uint32_t yw = (uint32_t)y_v[w];
          const float v0 = pv * bf2f(yw & 0xffffu)
              + cv0 * bf2f((uint32_t)rr0[w] & 0xffffu) + cv1 * bf2f((uint32_t)rr1[w] & 0xffffu)
              + cv2 * bf2f((uint32_t)rr2[w] & 0xffffu) + cv3 * bf2f((uint32_t)rr3[w] & 0xffffu);
          const float v1 = pv * bf2f(yw >> 16)
              + cv0 * bf2f((uint32_t)rr0[w] >> 16) + cv1 * bf2f((uint32_t)rr1[w] >> 16)
              + cv2 * bf2f((uint32_t)rr2[w] >> 16) + cv3 * bf2f((uint32_t)rr3[w] >> 16);
          const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
          out_r[w] = (int)(b0 | (b1 << 16));
          c_acc[2 * w]     += prv * bf2f(b0);
          c_acc[2 * w + 1] += prv * bf2f(b1);
        }
        __builtin_amdgcn_raw_buffer_store_b128(out_r, rsrc(lt.res_after_attn), (uint32_t)(((size_t)my_m * 4 + i) * H * 2) + col_byte, 0, A_SC1);
      }

      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        c_acc[k] = bf2f(f2bf(c_acc[k]));
        ss += c_acc[k] * c_acc[k];
      }
      ss = wave_sum64(ss);
      const int ss_row_off = (par * AR_MAX_ROWS + my_m) * AR_P4_STRIPES;
      if (lane == 0) {
        publish_rms_stripe(lt.attn_ss_tag, ss_row_off + s10, epoch, ss);
      }
      float stripe_ss = 0.f;
      if (lane < AR_P4_STRIPES) {
        stripe_ss = read_rms_stripe(lt.attn_ss_tag, ss_row_off + lane, epoch);
      }
      const float tot_ss = wave_sum64(stripe_ss);
      const float inv_rms = rsqrtf(tot_ss / (float)H + lt.post_attn_eps);
      const v4i gw = BLD(rsrc(lt.post_attn_nw), col_byte, 0);
      v4i n_out;
      float nf[8];
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const uint32_t n0 = f2bf(c_acc[2 * w]     * inv_rms * bf2f((uint32_t)gw[w] & 0xffffu));
        const uint32_t n1 = f2bf(c_acc[2 * w + 1] * inv_rms * bf2f((uint32_t)gw[w] >> 16));
        n_out[w] = (int)(n0 | (n1 << 16));
        nf[2 * w] = bf2f(n0);
        nf[2 * w + 1] = bf2f(n1);
      }
      __builtin_amdgcn_raw_buffer_store_b128(n_out, rsrc(lt.ffn_in), (uint32_t)((size_t)my_m * H * 2) + col_byte, 0, A_SC1);
      float am = fmaxf(fmaxf(fabsf(nf[0]), fabsf(nf[1])), fmaxf(fabsf(nf[2]), fabsf(nf[3])));
      am = fmaxf(am, fmaxf(fmaxf(fabsf(nf[4]), fabsf(nf[5])), fmaxf(fabsf(nf[6]), fabsf(nf[7]))));
      am = dpp_max_xor1(am);
      am = dpp_max_xor2(am);
      am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0x124, 0xf, 0xf, true)));
      am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0x128, 0xf, 0xf, true)));
      const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
      const float inv = fast_rcpf(sc);
      const int k128 = s10 * 4 + (lane >> 4);
      if (lane16 == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rsrc(p.xs_eo), (uint32_t)(((size_t)my_m * NB_H128 + k128) * 4), 0, A_SC1);
      }
      const uint32_t q0 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[1] * inv, 0, false);
      const uint32_t q1 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[2] * inv, nf[3] * inv, 0, false);
      const uint32_t q2 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[5] * inv, 0, false);
      const uint32_t q3 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[6] * inv, nf[7] * inv, 0, false);
      const uint32_t ev4 = (q0 & 0xffu) | ((q1 & 0xffu) << 8) | ((q2 & 0xffu) << 16) | ((q3 & 0xffu) << 24);
      const uint32_t od4 = ((q0 >> 8) & 0xffu) | (((q1 >> 8) & 0xffu) << 8) | (((q2 >> 8) & 0xffu) << 16) | (((q3 >> 8) & 0xffu) << 24);
      const size_t base = ((size_t)my_m * NB_H128 + k128) * 32 + ((lane16 & 3) * 4 + (lane16 >> 2)) * 2;
      __builtin_amdgcn_raw_buffer_store_b64((v2u){ev4, od4}, rsrc(p.xq_eo), (uint32_t)(base * 4), 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
    bar();
    if (wave == 0) {
      int last = 0;
      if (lane == 0) last = atomicAdd(bank + PF_OFF_ACONS_DONE, 1u) + 1u == (unsigned)(row_step * AR_P4_STRIPES);
      if (__builtin_amdgcn_readfirstlane(last) && lane < 8)
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_OFF_ATTN_DONE), (uint32_t)(lane * 64), 0, A_SC1);
    }
    }
  }

  // ==========================================================================
  // STAGE 0 -> STAGE 1 GATE:
  //   ONLY Stage 1 active WGs (b < stage1_end, <= 285 WGs) wait on PF_OFF_ATTN_DONE!
  //   Router WGs (b < n_rtr_wgs) PRELOAD ALL 5 router_w chunks (3.9 MB) into VGPRs BEFORE spinning
  //   on PF_OFF_ATTN_DONE -> router GEMM finishes in ~1.5 us once ffn_in arrives!
  //   All other 323+ WGs skip PF_OFF_ATTN_DONE and sleep directly on PF_OFF_P1_STR with s_sleep(4)!
  // ==========================================================================
  constexpr int rtr_rs = 10;
  const int n_rtr_wgs = (E_u / 16) * rtr_rs;  // 240 WGs for ALL NMT=1,2,3 (loads router_w ONCE for all M<=48!)
  const int has_sh    = (__builtin_amdgcn_readfirstlane(p.add_shared) && p.sh_w13_pack != nullptr && p.sh_w2_pack != nullptr) ? 1 : 0;
  constexpr bool stream_n1 = TP_DEG == 8 && NMT == 1 && !IS_M1;
  const int n_sh_wgs = has_sh ? (I / 16) * (stream_n1 ? 2 : 1) : 0;
  const int coord_wg  = n_rtr_wgs + n_sh_wgs;
  const int mix_wg0   = coord_wg + 1;
  const int stage1_end = mix_wg0 + AR_MIX_SPLITS;

  // ==========================================================================
  // STAGE 1 (MoE Phase 1 — pre_quantized = 1! Unified SK=10 Multi-MT Router + Shared GU + Coord + ffn_hc mix_stats!)
  // ==========================================================================
  if (b < n_rtr_wgs) {
    const int nt = b / 10;
    const int split = b - nt * 10;
    const int expert = nt * 16 + lane16;
    const int k0 = split * 512 + wave * 64 + kg * 8;
    const auto rx = rsrc(lt.ffn_in), rw = rsrc(p.router_w);
    if constexpr (IS_M1) {
      if (b >= 200 && tid == 0) {
        const uint32_t roff = (uint32_t)((b & 7) * 64);
        unsigned rv = (unsigned)BLD1(rsrc(bank + PF_OFF_WOA_RDY), roff, A_SC1);
        for (int spin = 0; rv != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          rv = (unsigned)BLD1(rsrc(bank + PF_OFF_WOA_RDY), roff, A_SC1);
        }
      }
      if (b >= 200) bar();
    }
    // Preload ALL router_w (ONLY 2 v4i = 8 VGPRs!) BEFORE spinning on PF_OFF_ATTN_DONE -> 100% hidden behind Stage 0!
    const v4i wv0 = BLD(rw, (expert * H + k0) * 2, 2);
    const v4i wv1 = BLD(rw, (expert * H + k0 + 32) * 2, 2);
    if (tid == 0) {
      const uint32_t off = (uint32_t)((b & 7) * 64);
      unsigned ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      for (int spin = 0; ad != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if constexpr (stream_n1) { if (spin >= 64) __builtin_amdgcn_s_sleep(1); } else { __builtin_amdgcn_s_sleep(2); }
        asm volatile("" ::: "memory");
        ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      }
    }
    bar();
    inv_l1();
#pragma nounroll
    for (int mt = 0; mt < NMT; mt++) {
      if (mt > 0) bar();
      const int row = min(mt * 16 + lane16, p.M - 1);
      const v4i av0 = BLD(rx, (row * H + k0) * 2, A_SC1);
      const v4i av1 = BLD(rx, (row * H + k0 + 32) * 2, A_SC1);
      v4f sum = mfma_bf16(lo_bf4(av0), lo_bf4(wv0), (v4f){0.f, 0.f, 0.f, 0.f});
      sum = mfma_bf16(hi_bf4(av0), hi_bf4(wv0), sum);
      sum = mfma_bf16(lo_bf4(av1), lo_bf4(wv1), sum);
      sum = mfma_bf16(hi_bf4(av1), hi_bf4(wv1), sum);
#pragma unroll
      for (int r = 0; r < 4; r++) sm.rtr.red[wave][kg * 4 + r][lane16] = sum[r];
      bar();
      if constexpr (IS_M1) {
        if (tid < 16) {
          float val = (sm.rtr.red[0][0][tid] + sm.rtr.red[1][0][tid] + sm.rtr.red[2][0][tid] + sm.rtr.red[3][0][tid])
                    + (sm.rtr.red[4][0][tid] + sm.rtr.red[5][0][tid] + sm.rtr.red[6][0][tid] + sm.rtr.red[7][0][tid]);
          __builtin_amdgcn_raw_buffer_store_b32(
              __float_as_int(val), rsrc(p.router_part),
              (uint32_t)(((size_t)split * (size_t)p.E + (size_t)(nt * 16 + tid)) * 4u), 0, A_SC1);
        }
      } else {
        if (tid < 256) {
          const int r16 = tid >> 4, c16 = tid & 15;
          const int outrow = mt * 16 + r16;
          if (outrow < p.M) {
            float val = (sm.rtr.red[0][r16][c16] + sm.rtr.red[1][r16][c16] + sm.rtr.red[2][r16][c16] + sm.rtr.red[3][r16][c16])
                      + (sm.rtr.red[4][r16][c16] + sm.rtr.red[5][r16][c16] + sm.rtr.red[6][r16][c16] + sm.rtr.red[7][r16][c16]);
            __builtin_amdgcn_raw_buffer_store_b32(
                __float_as_int(val), rsrc(p.router_part),
                (uint32_t)((((size_t)outrow * 10u + (size_t)split) * (size_t)p.E + (size_t)(nt * 16 + c16)) * 4u), 0, A_SC1);
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)((PF_OFF_RTR_FLAGS + b) * 4), 0, A_SC1);
  } else if (stream_n1 && b < n_rtr_wgs + n_sh_wgs) {
    shared_gu_pair<true>(p, lt, bank, epoch, b - n_rtr_wgs, b & 7, sm.sh.red[0]);
  } else if (b < n_rtr_wgs + n_sh_wgs) {
    constexpr int NG = I / 16;
    const int n16 = b - n_rtr_wgs;
    const int g_n16 = n16, u_n16 = NG + n16;
    const auto r_wg = rsrc(p.sh_w13_pack + (size_t)g_n16 * NB_H128 * 2048);
    const auto r_wu = rsrc(p.sh_w13_pack + (size_t)u_n16 * NB_H128 * 2048);
    const auto r_sg = rsrc(p.sh_s13_pack + (size_t)(g_n16 >> 1) * (NB_H128 * 4));
    const auto r_su = rsrc(p.sh_s13_pack + (size_t)(u_n16 >> 1) * (NB_H128 * 4));
    const auto r_x  = rsrc(lt.ffn_in);
    constexpr int SH_W_AUX = A_W;
    // Preload i=0 shared weights BEFORE spinning on PF_OFF_ATTN_DONE -> hides cold HBM latency behind Stage 0!
    const int kb_init = wave * 5;
    v4i wg0 = BLD(r_wg, kb_init * 2048 + lane * 16, SH_W_AUX), wg1 = BLD(r_wg, kb_init * 2048 + lane * 16 + 1024, SH_W_AUX);
    v4i wu0 = BLD(r_wu, kb_init * 2048 + lane * 16, SH_W_AUX), wu1 = BLD(r_wu, kb_init * 2048 + lane * 16 + 1024, SH_W_AUX);
    v4f wsg = __builtin_bit_cast(v4f, BLD(r_sg, kb_init * 16, 0));
    v4f wsu = __builtin_bit_cast(v4f, BLD(r_su, kb_init * 16, 0));
    if (tid == 0) {
      const uint32_t off = (uint32_t)((b & 7) * 64);
      unsigned ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      for (int spin = 0; ad != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      }
    }
    bar();
    inv_l1();
    // Outer K loop -> reads & unpacks sh_w13_pack ONCE across ALL NMT M-tiles (3x less HBM & VALU @ M=48!)
    v4f acc_g[NMT], acc_u[NMT];
    int x_base[NMT];
#pragma unroll
    for (int mt = 0; mt < NMT; mt++) {
      const int rc = min(mt * 16 + lane16, p.M - 1);
      x_base[mt] = (rc * H + kg * 8) * 2;
      acc_g[mt] = (v4f){0,0,0,0};
      acc_u[mt] = (v4f){0,0,0,0};
    }
#pragma unroll 1
    for (int i = 0; i < 5; i++) {
      const int kb = wave * 5 + i;
      if (i > 0) {
        const int nwoff = kb * 2048 + lane * 16;
        wg0 = BLD(r_wg, nwoff, SH_W_AUX); wg1 = BLD(r_wg, nwoff + 1024, SH_W_AUX);
        wu0 = BLD(r_wu, nwoff, SH_W_AUX); wu1 = BLD(r_wu, nwoff + 1024, SH_W_AUX);
        wsg = __builtin_bit_cast(v4f, BLD(r_sg, kb * 16, 0));
        wsu = __builtin_bit_cast(v4f, BLD(r_su, kb * 16, 0));
      }
#pragma nounroll
      for (int qk = 0; qk < 4; qk++) {
        const int wg_a = (qk == 0) ? wg0.x : (qk == 1) ? wg0.z : (qk == 2) ? wg1.x : wg1.z;
        const int wg_b = (qk == 0) ? wg0.y : (qk == 1) ? wg0.w : (qk == 2) ? wg1.y : wg1.w;
        const int wu_a = (qk == 0) ? wu0.x : (qk == 1) ? wu0.z : (qk == 2) ? wu1.x : wu1.z;
        const int wu_b = (qk == 0) ? wu0.y : (qk == 1) ? wu0.w : (qk == 2) ? wu1.y : wu1.w;
        const float sg = (qk == 0) ? wsg[0] : (qk == 1) ? wsg[1] : (qk == 2) ? wsg[2] : wsg[3];
        const float su = (qk == 0) ? wsu[0] : (qk == 1) ? wsu[1] : (qk == 2) ? wsu[2] : wsu[3];
        const v4s ga = unpack_fp8x4_bf16(wg_a), gb = unpack_fp8x4_bf16(wg_b);
        const v4s ua = unpack_fp8x4_bf16(wu_a), ub = unpack_fp8x4_bf16(wu_b);
#pragma unroll
        for (int mt = 0; mt < NMT; mt++) {
          const v4i xv = BLD(r_x, x_base[mt] + kb * 256 + qk * 64, A_SC1);
          v4f pg = mfma_bf16(hi_bf4(xv), gb, mfma_bf16(lo_bf4(xv), ga, (v4f){0,0,0,0}));
          v4f pu = mfma_bf16(hi_bf4(xv), ub, mfma_bf16(lo_bf4(xv), ua, (v4f){0,0,0,0}));
          acc_g[mt] += pg * sg;
          acc_u[mt] += pu * su;
        }
      }
    }
    for (int sh_mt = 0; sh_mt < NMT; sh_mt++) {
      if (sh_mt > 0) bar();
#pragma unroll
      for (int r = 0; r < 4; r++) {
        sm.sh.red[0][wave][kg * 4 + r][lane16] = acc_g[sh_mt][r];
        sm.sh.red[1][wave][kg * 4 + r][lane16] = acc_u[sh_mt][r];
      }
      bar();
      if (tid < 256) {
        const int r16 = tid >> 4, d16 = tid & 15, row = sh_mt * 16 + r16;
        if (row < p.M) {
          float gv = 0.f, uv = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) { gv += sm.sh.red[0][w][r16][d16]; uv += sm.sh.red[1][w][r16][d16]; }
          const uint32_t bv = f2bf(swiglu_act(gv, uv, p.swiglu_limit));
          const uint32_t bv_hi = __builtin_amdgcn_mov_dpp(bv, 0x0b1, 0xf, 0xf, true);
          if ((d16 & 1) == 0) {
            const auto rshi = rsrc(p.sh_inter);
            __builtin_amdgcn_raw_buffer_store_b32(bv | (bv_hi << 16), rshi, (uint32_t)(((size_t)row * I_PAD + n16 * 16 + d16) * 2), 0, A_SC1);
            if (n16 < I_PAD_N16) __builtin_amdgcn_raw_buffer_store_b32(0u, rshi, (uint32_t)(((size_t)row * I_PAD + I + n16 * 16 + d16) * 2), 0, A_SC1);
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) atomicAdd(bank + PF_OFF_SH_DONE, 1u);
  } else if (b == coord_wg) {
    if (tid < p.E) sm.grp.cnt[tid] = 0u;
    if (tid == 0) sm.grp.ng_done = 0u;
    float pre_b[6];
    {
      const auto r_rb = rsrc(p.router_bias);
      const uint32_t b_base = (uint32_t)(lane * 4);
      pre_b[0] = __int_as_float(BLD1(r_rb, b_base + 0u * 256u, 0));
      pre_b[1] = __int_as_float(BLD1(r_rb, b_base + 1u * 256u, 0));
      if (p.E == 384) {
        pre_b[2] = __int_as_float(BLD1(r_rb, b_base + 2u * 256u, 0));
        pre_b[3] = __int_as_float(BLD1(r_rb, b_base + 3u * 256u, 0));
        pre_b[4] = __int_as_float(BLD1(r_rb, b_base + 4u * 256u, 0));
        pre_b[5] = __int_as_float(BLD1(r_rb, b_base + 5u * 256u, 0));
      }
    }
    if (tid < n_rtr_wgs) {
      const uint32_t off = (uint32_t)((PF_OFF_RTR_FLAGS + tid) * 4);
      unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if constexpr (stream_n1) { if (spin >= 64) __builtin_amdgcn_s_sleep(1); } else if (spin >= 8) { __builtin_amdgcn_s_sleep(2); }
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      }
    }
    bar();
    inv_l1();
    // Coord WG handles rows 0..min(M,8)-1 (1 row/wave); helper WGs handle rows 8..47 in parallel!
    if (wave < p.M) {
      const int row = wave;
      const int e = router_topk_wave64<true, 10, true>(
          p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
          p.routed_scaling_factor, row, p.M, p.E, p.topk, lane, pre_b, p.with_router);
      if (lane < p.topk) {
        if constexpr (IS_M1) {
          if ((unsigned)e < (unsigned)p.E) {
            const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
            __builtin_amdgcn_raw_buffer_store_b32(e, r_ge, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(1, r_gc, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(lane, r_gs, (uint32_t)((lane * 16) * 4), 0, A_SC1);
            if (lane == 0) {
              __builtin_amdgcn_raw_buffer_store_b32(p.topk, rsrc(p.num_grps), 0u, 0, A_SC1);
              s_ng = p.topk;
            }
          }
        } else if (M_u == 1 && (p.valid_rows == nullptr || p.valid_rows[0] >= 1)) {
          if ((unsigned)e < (unsigned)p.E) {
            const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
            __builtin_amdgcn_raw_buffer_store_b32(e, r_ge, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(1, r_gc, (uint32_t)(lane * 4), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(lane, r_gs, (uint32_t)((lane * 16) * 4), 0, A_SC1);
            if (lane == 0) {
              __builtin_amdgcn_raw_buffer_store_b32(p.topk, rsrc(p.num_grps), 0u, 0, A_SC1);
              s_ng = p.topk;
            }
          }
        } else {
          const int s = row * p.topk + lane;
          sm.grp.slot_exp[s] = (uint16_t)(((unsigned)e < (unsigned)p.E) ? e : 0xffffu);
          if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm.grp.cnt[e], 1u);
        }
      }
      if constexpr (IS_M1) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane < 8) {
          const uint32_t tag = (ep20 << 12) | ((uint32_t)p.topk & 0xfffu);
          __builtin_amdgcn_raw_buffer_store_b32((int)tag, rsrc(bank), (uint32_t)((PF_OFF_P1_STR + lane * 64) * 4), 0, A_SC1);
        }
      }
    }
    if (M_u > 8) {
      const int n_helpers = (M_u - 1) >> 3;
      if (tid < n_helpers) {
        const uint32_t off = (uint32_t)((PF_OFF_TOPK_FLAGS + tid) * 4);
        unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 256) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
        }
      }
      bar();
      const int start_s = 8 * p.topk;
      const int end_s = p.M * p.topk;
      const auto r_ids = rsrc(p.ids);
      if (tid < end_s - start_s) {
        const int s = start_s + tid;
        const int e = BLD1(r_ids, (uint32_t)(s * 4), A_SC1);
        sm.grp.slot_exp[s] = (uint16_t)(((unsigned)e < (unsigned)p.E) ? e : 0xffffu);
        if ((unsigned)e < (unsigned)p.E) atomicAdd(&sm.grp.cnt[e], 1u);
      }
    }
    if (!(M_u == 1 && (p.valid_rows == nullptr || p.valid_rows[0] >= 1))) {
      bar();
      const uint32_t n_active_waves = (uint32_t)(p.E >> 6);
      if (tid < p.E) {
        const uint32_t cnt = sm.grp.cnt[tid];
        const unsigned long long bm1 = __ballot(cnt > 0u);
        const unsigned long long bm2 = (TP_DEG == 8 && NMT == 1) ? 0ull : __ballot(cnt > 16u);
        const unsigned long long bm3 = (TP_DEG == 8 && NMT == 1) ? 0ull : __ballot(cnt > 32u);
        const uint32_t wcnt = (uint32_t)__popcll(bm1) + (uint32_t)__popcll(bm2) + (uint32_t)__popcll(bm3);
        uint32_t woff = 0u;
        if (lane == 0) {
          const uint32_t prev = atomicAdd(&sm.grp.ng_done, (1u << 16) | wcnt);
          woff = prev & 0xffffu;
          if ((prev >> 16) == (n_active_waves - 1u)) {
            const int tot = (int)(woff + wcnt);
            __builtin_amdgcn_raw_buffer_store_b32(tot, rsrc(p.num_grps), 0u, 0, A_SC1);
            s_ng = tot;
          }
        }
        woff = __builtin_amdgcn_readfirstlane(woff);
        if (cnt > 0u) {
          const unsigned long long mask_lo = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
          const uint32_t g = woff + (uint32_t)__popcll(bm1 & mask_lo) + (uint32_t)__popcll(bm2 & mask_lo) + (uint32_t)__popcll(bm3 & mask_lo);
          sm.grp.off[tid] = g;
          const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt);
          const uint32_t chunks = (TP_DEG == 8 && NMT == 1) ? 1u : ((cnt + 15u) >> 4);
#pragma clang loop vectorize(disable) unroll(disable)
          for (uint32_t ch = 0u; ch < chunks; ch++) {
            const uint32_t rem = cnt - ch * 16u;
            __builtin_amdgcn_raw_buffer_store_b32(tid, r_ge, (uint32_t)((g + ch) * 4u), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32((int)((rem < 16u) ? rem : 16u), r_gc, (uint32_t)((g + ch) * 4u), 0, A_SC1);
          }
        }
        sm.grp.cnt[tid] = 0u;
      }
      bar();
      const int n_slots = p.M * p.topk;
      const auto r_gs = rsrc(p.grp_slots);
      if (tid < n_slots) {
        const uint32_t e = (uint32_t)sm.grp.slot_exp[tid];
        if (e < (uint32_t)p.E) {
          const uint32_t pos = atomicAdd(&sm.grp.cnt[e], 1u);
          const uint32_t g = sm.grp.off[e] + (pos >> 4);
          __builtin_amdgcn_raw_buffer_store_b32(tid, r_gs, (uint32_t)((g * 16u + (pos & 15u)) * 4u), 0, A_SC1);
        }
      }
    }
    if constexpr (!IS_M1) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid < 8) {
        const uint32_t tag = (ep20 << 12) | ((uint32_t)s_ng & 0xfffu);
        __builtin_amdgcn_raw_buffer_store_b32((int)tag, rsrc(bank), (uint32_t)((PF_OFF_P1_STR + tid * 64) * 4), 0, A_SC1);
      }
    } else {
      bar();
    }
  } else if (b >= mix_wg0 && b < stage1_end) {
    if (tid == 0) {
      const uint32_t off = (uint32_t)((b & 7) * 64);
      unsigned ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      for (int spin = 0; ad != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        __builtin_amdgcn_s_sleep(2);
        asm volatile("" ::: "memory");
        ad = (unsigned)BLD1(rsrc(bank + PF_OFF_ATTN_DONE), off, A_SC1);
      }
    }
    bar();
    inv_l1();
    run_mhc_mix_stats_512t(
        lt.res_after_attn, ap.hc_fn_bf16, ap.hc_scale, ap.hc_base,
        ap.part_mix, ap.part_sq,
        ap.pre_out, ap.post_buf, ap.comb_buf,
        bank, PF_OFF_MIX_DONE, PF_OFF_MIX_RDY,
        epoch, b - mix_wg0, p.M, ap.sinkhorn_iters, ap.rms_eps, ap.hc_eps,
        tid, wave, lane, sm.mix.red, s_sq_red, s_is_last);
  } else if (M_u > 8 && b >= stage1_end && b < stage1_end + ((M_u - 1) >> 3)) {
    // Parallel TopK helper WGs for M > 8 in layer_tail (rows 8..47 run in parallel with coord_wg!)
    const int h_id = b - stage1_end;
    float pre_b[6];
    {
      const auto r_rb = rsrc(p.router_bias);
      const uint32_t b_base = (uint32_t)(lane * 4);
      pre_b[0] = __int_as_float(BLD1(r_rb, b_base + 0u * 256u, 0));
      pre_b[1] = __int_as_float(BLD1(r_rb, b_base + 1u * 256u, 0));
      if (p.E == 384) {
        pre_b[2] = __int_as_float(BLD1(r_rb, b_base + 2u * 256u, 0));
        pre_b[3] = __int_as_float(BLD1(r_rb, b_base + 3u * 256u, 0));
        pre_b[4] = __int_as_float(BLD1(r_rb, b_base + 4u * 256u, 0));
        pre_b[5] = __int_as_float(BLD1(r_rb, b_base + 5u * 256u, 0));
      }
    }
    if (tid < n_rtr_wgs) {
      const uint32_t off = (uint32_t)((PF_OFF_RTR_FLAGS + tid) * 4);
      unsigned f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 256) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(rsrc(bank), off, A_SC1);
      }
    }
    bar();
    inv_l1();
    const int row = (h_id + 1) * 8 + wave;
    if (row < p.M) {
      router_topk_wave64<true, 10, true>(
          p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw,
          p.routed_scaling_factor, row, p.M, p.E, p.topk, lane, pre_b, p.with_router);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank), (uint32_t)((PF_OFF_TOPK_FLAGS + h_id) * 4), 0, A_SC1);
    }
  }

  if (b != coord_wg) {
    if (tid == 0) {
      const uint32_t off = (uint32_t)((PF_OFF_P1_STR + (b & 7) * 64) * 4);
      uint32_t tag = (uint32_t)BLD1(rsrc(bank), off, A_SC1);
      for (int spin = 0; (tag >> 12) != ep20; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if constexpr (IS_M1) {
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        } else {
          if constexpr (stream_n1) {
            if (spin >= 8) __builtin_amdgcn_s_sleep(4);
          } else {
            if (spin >= 16) __builtin_amdgcn_s_sleep(2);
            else if (spin >= 8) __builtin_amdgcn_s_sleep(1);
          }
        }
        tag = (uint32_t)BLD1(rsrc(bank), off, A_SC1);
      }
      s_ng = (int)(tag & 0xfffu);
    }
    bar();
  }
  inv_l1();
  const int ng = __builtin_amdgcn_readfirstlane(s_ng);

  // ==========================================================================
  // STAGE 2: Adaptive 512T GU (36 WGs/grp for ng <= 16, else 18 WGs/grp) + Ready Queue!
  const bool use_small_ng = (NMT == 1) && (p.M <= 16) && (ng > 0 && ng <= 16);
  const bool use_sk2_gu = (NMT == 1) && (p.M <= 16) && (ng > 0 && ng <= 16);
  const int gu_wpg = use_sk2_gu ? GU_SK2_TILES_PER_GRP : GU_TILES_PER_GRP;
  const int total_gu = ng * gu_wpg;
  int gidx = b;
  while (gidx < total_gu) {
    const int q = gidx / GU_TILES_PER_GRP;
    int g = (TP_DEG == 8 && NMT == 1) ? (use_sk2_gu ? (q >> 1) : q) : (gidx / gu_wpg);
    int t = gidx - g * gu_wpg;
    if constexpr (TP_DEG == 8 && NMT == 1 && !IS_M1) {
      // In a near-single-wave grid, distribute the first 32 experts over the XCDs.
      // The short final stripe stays group-major, so every (group, tile) occurs once.
      if (!use_sk2_gu && ng >= 32 && total_gu < PERSISTENT_WGS * 5 / 8 && g < 32) {
        g = gidx & 31;
        t = gidx >> 5;
      }
    }
    const int t_p = threadIdx.x;
    const int w_p = t_p >> 6, l_p = t_p & 63, l16_p = l_p & 15, kg_p = l_p >> 4;
    if constexpr (NMT == 1) {
      if (use_sk2_gu) {
        run_gu_n16_sk2_512t(p, bank, g, t, t_p, w_p, l_p, l16_p, kg_p, sm.gu.g, sm.gu.u);
      } else {
        run_gu_tile_512t<true, (TP_DEG == 8 && !IS_M1)>(p, g, t, sm.gu.g, sm.gu.u);
      }
    } else {
      run_gu_tile_512t<true, (NMT == 2)>(p, g, t, sm.gu.g, sm.gu.u);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (t_p == 0) {
      const unsigned done = atomicAdd(bank + PF_OFF_GU_DONE + g * 8, 1u) + 1u;
      if (done == (unsigned)gu_wpg) {
        const unsigned slot = atomicAdd(bank + PF_OFF_RDY_CNT, 1u);
        const uint32_t rtag = (ep20 << 12) | ((uint32_t)g & 0xfffu);
        __builtin_amdgcn_raw_buffer_store_b32((int)rtag, rsrc(bank), (uint32_t)((PF_OFF_GU_RDY + slot * 8) * 4), 0, A_SC1);
      }
    }
    constexpr int GRID_WGS = IS_M1 ? 304 : PERSISTENT_WGS;
    if (total_gu <= GRID_WGS) break;
    if constexpr (NMT == 2) {
      gidx += GRID_WGS;
    } else {
      if (t_p == 0) s_task = GRID_WGS + (int)atomicAdd(bank + PF_OFF_GU_Q, 1u);
      bar();
      gidx = __builtin_amdgcn_readfirstlane(s_task);
    }
  }

  // ==========================================================================
  // STAGE 3: Adaptive 512T DN (40 WGs/grp for ng <= 16, else 20 WGs/grp) + Shared Down!
  // ==========================================================================
  constexpr int GRID_WGS = IS_M1 ? 304 : PERSISTENT_WGS;
  // Reload the group count after DN rather than reserving an SGPR across two weight tiles.
  auto ten_wg_dn = [&]() {
    if constexpr (stream_n1) return __builtin_amdgcn_readfirstlane(static_cast<volatile int&>(s_ng)) >= 28;
    return ng >= 48;
  };
  // The 40-WG down path has two producers per 256 columns; keep its counted barrier.
  const bool slot_ready = stream_n1 && !use_small_ng && ng > 0;
  const bool use_10wg_dn = ten_wg_dn();
  const int dn_routed_wpg = use_small_ng ? DN_40_TILES_PER_GRP : (use_10wg_dn ? 10 : DN_TILES_PER_GRP);
  const int sh_dn_wgs     = has_sh ? DN_TILES_PER_GRP : 0;
  const int total_dn      = sh_dn_wgs + ng * dn_routed_wpg;
  const unsigned col_target = (unsigned)(has_sh + ng * (use_small_ng ? 2 : 1));
  // Phase 4 WGs are b in [GRID_WGS - n_p4 .. GRID_WGS - 1].
  // Pack two rows in a Phase 4 WG; four active waves still fit the RMS scratch.
  const int p4_rpw = ((!IS_M1 && NMT == 1 && TP_DEG == 8) || M_u > 24) ? 2 : 1;
  const int n_p4 = ((M_u + p4_rpw - 1) / p4_rpw) * 5;
  const int p4_id = (GRID_WGS - 1) - b;
  int b_dn;
  if (total_dn <= GRID_WGS - n_p4) {
    if (p4_id < n_p4) {
      b_dn = total_dn;  // dedicated Phase 4 WG: skip DN and jump straight to Stage 4!
    } else if (total_gu < GRID_WGS - n_p4) {
      const int avail = GRID_WGS - n_p4;
      const int n_idle = avail - total_gu;
      if (b >= total_gu) b_dn = b - total_gu;
      else if (total_gu > 304) {
        const int n_col = total_gu - 304;
        if (b >= n_col && b < 304) b_dn = n_idle + (b - n_col);
        else if (b < n_col) b_dn = n_idle + (304 - n_col) + b;
        else b_dn = n_idle + 304 + (b - 304);
      } else b_dn = n_idle + b;
    } else {
      b_dn = b;  // b in [0 .. avail-1] is 1-to-1 bijection!
    }
  } else if (total_gu < GRID_WGS) {
    if (p4_id < n_p4) {
      b_dn = p4_id;  // P4 WGs take earliest DN tiles (0..n_p4-1: Shared Down + group 0)!
    } else {
      const int avail_gu = GRID_WGS - n_p4;
      if (total_gu < avail_gu) {
        const int n_idle = avail_gu - total_gu;
        if (b >= total_gu) b_dn = n_p4 + (b - total_gu);
        else if (total_gu > 304) {
          const int n_col = total_gu - 304;
          if (b >= n_col && b < 304) b_dn = n_p4 + n_idle + (b - n_col);
          else if (b < n_col) b_dn = n_p4 + n_idle + (304 - n_col) + b;
          else b_dn = n_p4 + n_idle + 304 + (b - 304);
        } else b_dn = n_p4 + n_idle + b;
      } else {
        b_dn = n_p4 + b;
      }
    }
  } else {
    b_dn = (GRID_WGS - 1) - b;
  }
  const bool dyn_dn = (total_dn > GRID_WGS);
  int didx = b_dn;
#pragma nounroll
  while (didx < total_dn) {
    int nb256;
    const int t_p = threadIdx.x;
    const int w_p = t_p >> 6, l_p = t_p & 63, l16_p = l_p & 15, kg_p = l_p >> 4;
    if (didx >= sh_dn_wgs) {
      const int r_didx = didx - sh_dn_wgs;
      const int q10 = r_didx / 10;
      const int r_ord = (TP_DEG == 8 && NMT == 1) ? (q10 >> (use_small_ng ? 2 : (use_10wg_dn ? 0 : 1))) : (r_didx / dn_routed_wpg);
      const int r_nb   = r_didx - r_ord * dn_routed_wpg;
      nb256 = use_small_ng ? (r_nb >> 1) : (use_10wg_dn ? (r_nb * 2) : r_nb);
      if (t_p == 0) {
        const uint32_t roff = (uint32_t)((PF_OFF_GU_RDY + r_ord * 8) * 4);
        uint32_t rtag = (uint32_t)BLD1(rsrc(bank), roff, A_SC1);
        const unsigned ready_epoch = stream_n1
            ? (__builtin_amdgcn_readfirstlane(static_cast<volatile unsigned&>(s_epoch)) % 0xfffffu) + 1u
            : ep20;
        for (int spin = 0; (rtag >> 12) != ready_epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if constexpr (stream_n1) { if (spin >= 64) __builtin_amdgcn_s_sleep(1); } else if (spin >= 16) { __builtin_amdgcn_s_sleep(2); }
          rtag = (uint32_t)BLD1(rsrc(bank), roff, A_SC1);
        }
        s_g_cur = (int)(rtag & 0xfffu);
      }
      bar();
      const int g_cur = __builtin_amdgcn_readfirstlane(s_g_cur);
      if constexpr (NMT == 1) {
        if (use_small_ng) {
          run_dn_tile_40wg_512t(p, g_cur, r_nb, sm.dn);
        } else if (use_10wg_dn) {
          run_dn_tile_10wg_512t<true, A_SC1, stream_n1>(p, g_cur, r_nb, sm.dn);
        } else {
          run_dn_tile_512t<true, 2, -1, stream_n1>(p, g_cur, r_nb, t_p, w_p, l_p, l16_p, kg_p, sm.dn);
        }
      } else {
        if (use_10wg_dn) {
          run_dn_tile_10wg_512t<true, A_SC1, (NMT == 2)>(p, g_cur, r_nb, sm.dn);
        } else {
          run_dn_tile_512t<true, 2>(p, g_cur, r_nb, t_p, w_p, l_p, l16_p, kg_p, sm.dn);
        }
      }
    } else {
      nb256 = didx;
      if (t_p == 0) {
        unsigned sdone = (unsigned)BLD1(rsrc(bank), PF_OFF_SH_DONE * 4, A_SC1);
        for (int spin = 0; sdone < (unsigned)n_sh_wgs; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          __builtin_amdgcn_s_sleep(1);
          sdone = (unsigned)BLD1(rsrc(bank), PF_OFF_SH_DONE * 4, A_SC1);
        }
      }
      bar();
      inv_l1();
      const auto r_int = rsrc(p.sh_inter);
      const auto r_shd = rsrc(p.sh_down);
      const int n16_a = nb256 * 16 + w_p * 2;
      const int n16_b = n16_a + 1;
      const auto r_wa = rsrc(p.sh_w2_pack + (size_t)n16_a * NB_I128 * 2048);
      const auto r_wb = rsrc(p.sh_w2_pack + (size_t)n16_b * NB_I128 * 2048);
      const auto r_s2 = rsrc(p.sh_s2_pack + (size_t)(n16_a >> 1) * (NB_I128 * 4));
      constexpr int SH_W_AUX = A_W;
      // Outer kb loop -> reads & unpacks sh_w2_pack ONCE across ALL NMT M-tiles (3x less HBM & VALU @ M=48!)
      v4f acc_a[NMT], acc_b[NMT];
      int ik_base[NMT];
#pragma unroll
      for (int mt = 0; mt < NMT; mt++) {
        const int rc = min(mt * 16 + l16_p, p.M - 1);
        ik_base[mt] = (rc * I_PAD + kg_p * 8) * 2;
        acc_a[mt] = (v4f){0,0,0,0};
        acc_b[mt] = (v4f){0,0,0,0};
      }
#pragma unroll 1
      for (int kb = 0; kb < NB_I128; kb++) {
        const int woff = kb * 2048 + l_p * 16;
        const v4i wa0 = BLD(r_wa, woff, SH_W_AUX), wa1 = BLD(r_wa, woff + 1024, SH_W_AUX);
        const v4i wb0 = BLD(r_wb, woff, SH_W_AUX), wb1 = BLD(r_wb, woff + 1024, SH_W_AUX);
        const v4f ws = __builtin_bit_cast(v4f, BLD(r_s2, kb * 16, 0));
#pragma nounroll
        for (int qk = 0; qk < 4; qk++) {
          const int a0_i = (qk == 0) ? wa0.x : (qk == 1) ? wa0.z : (qk == 2) ? wa1.x : wa1.z;
          const int a1_i = (qk == 0) ? wa0.y : (qk == 1) ? wa0.w : (qk == 2) ? wa1.y : wa1.w;
          const int b0_i = (qk == 0) ? wb0.x : (qk == 1) ? wb0.z : (qk == 2) ? wb1.x : wb1.z;
          const int b1_i = (qk == 0) ? wb0.y : (qk == 1) ? wb0.w : (qk == 2) ? wb1.y : wb1.w;
          const float wsc = (qk == 0) ? ws[0] : (qk == 1) ? ws[1] : (qk == 2) ? ws[2] : ws[3];
          const v4s aa = unpack_fp8x4_bf16(a0_i), ab = unpack_fp8x4_bf16(a1_i);
          const v4s ba = unpack_fp8x4_bf16(b0_i), bb = unpack_fp8x4_bf16(b1_i);
#pragma unroll
          for (int mt = 0; mt < NMT; mt++) {
            const v4i yv = BLD(r_int, ik_base[mt] + kb * 256 + qk * 64, A_SC1);
            v4f pa = mfma_bf16(hi_bf4(yv), ab, mfma_bf16(lo_bf4(yv), aa, (v4f){0,0,0,0}));
            v4f pb = mfma_bf16(hi_bf4(yv), bb, mfma_bf16(lo_bf4(yv), ba, (v4f){0,0,0,0}));
            acc_a[mt] += pa * wsc;
            acc_b[mt] += pb * wsc;
          }
        }
      }
#pragma nounroll
      for (int mt = 0; mt < NMT; mt++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = mt * 16 + kg_p * 4 + r;
          const uint32_t ha = f2bf(acc_a[mt][r]), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
          const uint32_t hb = f2bf(acc_b[mt][r]), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
          if (row < p.M && (l16_p & 1) == 0) {
            __builtin_amdgcn_raw_buffer_store_b32(
                ha | (ha_hi << 16), r_shd, (uint32_t)(((size_t)row * H + n16_a * 16 + l16_p) * 2), 0, A_SC1);
            __builtin_amdgcn_raw_buffer_store_b32(
                hb | (hb_hi << 16), r_shd, (uint32_t)(((size_t)row * H + n16_b * 16 + l16_p) * 2), 0, A_SC1);
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (slot_ready) {
      const unsigned tag = __builtin_amdgcn_readfirstlane(static_cast<volatile unsigned&>(s_epoch));
      publish_dn_slots(p, bank, tag, nb256, didx < sh_dn_wgs, use_10wg_dn, s_g_cur, t_p);
    } else if (t_p == 0) {
      atomicAdd(bank + PF_OFF_COL_DONE + nb256 * 16, 1u);
      if (ten_wg_dn() && didx >= sh_dn_wgs) atomicAdd(bank + PF_OFF_COL_DONE + (nb256 + 1) * 16, 1u);
    }
    if (!dyn_dn || p4_id < n_p4) break;
    if (t_p == 0) s_task = GRID_WGS + (int)atomicAdd(bank + PF_OFF_DN_Q, 1u);
    bar();
    didx = __builtin_amdgcn_readfirstlane(s_task);
  }

  // Reload after GU/DN so the epoch and its parity need not stay live across both projections.
  const unsigned final_epoch = (TP_DEG == 8 && NMT == 1 && !IS_M1)
      ? __builtin_amdgcn_readfirstlane(static_cast<volatile unsigned&>(s_epoch)) : epoch;
  const int do_nf = __builtin_amdgcn_readfirstlane(af.enable_next_front);
  if (p4_id < n_p4) {
    run_phase4_cross(p, ap, bank, final_epoch, final_epoch & 1u, p4_id, n_p4, p4_rpw, has_sh, total_dn, col_target, slot_ready, do_nf, s_sq_red[0]);
    bar();
  }
  if (do_nf) {
    const int s6_mode = (NMT == 1) ? __builtin_amdgcn_readfirstlane(af.enable_stage6) : 0;
    const int s6_splits = (s6_mode == 2) ? 16 : ((s6_mode == 1) ? 8 : 0);
    const bool tp8_n1 = TP_DEG == 8 && NMT == 1 && !IS_M1;
    const bool decode_dual = tp8_n1 && s6_mode == 2 && M_u <= 12 && af.swa_k1 == 128 && af.extra_k2 == 512 &&
        !af.swa_topk_len && !af.extra_topk_len && af.page_size == 64 && af.extra_page_size == 64 &&
        af.page_stride == 37440 && af.extra_page_stride == 37440;
    const int af_tot = IS_M1 ? 281 : ((tp8_n1 && !s6_mode) ? 448 : (280 + 2 * M_u));
    const bool sequential = decode_dual || (tp8_n1 && s6_mode == 1);
    const bool do_s6 = !sequential && s6_splits > 0 && af_tot + s6_splits * M_u <= GRID_WGS;
    const int s56_tot = af_tot + (do_s6 ? s6_splits * M_u : 0);
    if (p4_id >= n_p4 || (n_p4 + s56_tot > GRID_WGS)) {
      int af_b;
      if (!IS_M1 && n_p4 + s56_tot <= GRID_WGS && p4_id >= n_p4) {
        // Static 1-to-1 WG assignment (0..279 -> wqkv/wqb, 280.. -> qnorm/kvnorm/s6): ZERO atomic claim contention
        // and deterministic 1-WG/CU distribution across 304 CUs for Stage 5!
        af_b = b;
      } else {
        if (threadIdx.x == 0) {
          s_task = (int)__hip_atomic_fetch_add(bank + PF_OFF_AF_CLAIM, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        bar();
        af_b = __builtin_amdgcn_readfirstlane(s_task);
      }
      if (af_b < af_tot) {
        run_next_attn_front_qr1280<NMT, IS_M1>(
            af, ap.norm_out, bank, p.ctl, final_epoch, M_u, af_b, xsm.af.red, s_z_m1);
      } else if constexpr (NMT == 1) {
        if (do_s6 && af_b < s56_tot) {
          run_stage6_attention<IS_M1>(
              af, bank, p.ctl, final_epoch, M_u, af_b - af_tot, xsm.sa);
        }
      }
    }
    if constexpr (TP_DEG == 8 && NMT == 1 && !IS_M1) {
      if (sequential && b < M_u * (decode_dual ? 24 : 8)) {
        // Reuse the front WGs only after every Q and KV producer has retired.
        // One collector polls the entire producer set; the other attention WGs
        // poll one striped epoch instead of contending for 128+M producer flags.
        if (b == 0) {
          if (tid < 128 + M_u) {
            const int slot = tid < 128 ? PF_OFF_AF_QOUT_DONE + tid : PF_OFF_AF_KV_FIN + tid - 128;
            for (int spin = 0; (unsigned)BLD1(rsrc(bank), slot * 4, A_SC1) != final_epoch; ++spin) {
              if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
              if (spin >= 32) __builtin_amdgcn_s_sleep(1);
            }
          }
          bar();
          if (tid < 8) CBST1((int)final_epoch, rsrc(bank), (PF_OFF_AF_ALL_DONE + tid * 16) * 4, A_SC1);
        } else {
          if (tid == 0) {
            const int slot = PF_OFF_AF_ALL_DONE + (b & 7) * 16;
            for (int spin = 0; (unsigned)BLD1(rsrc(bank), slot * 4, A_SC1) != final_epoch; ++spin) {
              if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
              if (spin >= 32) __builtin_amdgcn_s_sleep(1);
            }
          }
          bar();
        }
        if (decode_dual)
          run_stage6_attention<false, true>(af, bank, p.ctl, final_epoch, M_u, b, xsm.sa);
        else
          run_stage6_attention<false>(af, bank, p.ctl, final_epoch, M_u, b, xsm.sa);
      }
    }
  }
  if (do_nf && __builtin_amdgcn_readfirstlane(af.enable_stage6) == 0) {
    if (b == 0 && threadIdx.x == 0) {
      unsigned obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
      for (int spin = 0; obr != final_epoch; spin++) {
        if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
        if (spin >= 256) __builtin_amdgcn_s_sleep(1);
        obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
      }
      __builtin_amdgcn_raw_buffer_store_b32((int)(final_epoch + 1u), rsrc(p.ctl), 0, 0, A_SC1);
    }
  } else {
    bar();
    if (threadIdx.x == 0) {
      constexpr int shards = IS_M1 ? 16 : 32;
      static_assert(GRID_WGS % shards == 0);
      constexpr unsigned last = GRID_WGS / shards - 1;
      const int shard = b & (shards - 1);
      if (atomicInc(bank + PF_OFF_GRID_EXIT + 16 * shard, last) == last &&
          __hip_atomic_fetch_add(p.ctl + 16, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == shards) {
        unsigned obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
        for (int spin = 0; obr != final_epoch; spin++) {
          if (spin > (1 << 22)) { moe_trip_guard(__LINE__); break; }
          if (spin >= 256) __builtin_amdgcn_s_sleep(1);
          obr = (unsigned)BLD1(rsrc(bank), (uint32_t)(PF_OFF_OBANK_RDY * 4), A_SC1);
        }
        __builtin_amdgcn_raw_buffer_store_b32(0, rsrc(p.ctl), 16 * 4, 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_raw_buffer_store_b32((int)(final_epoch + 1u), rsrc(p.ctl), 0, 0, A_SC1);
      }
    }
  }
}


}  // namespace dsv41_cross

extern "C" int dsv41_cross_next_af_params_size() {
  return (int)sizeof(dsv41_cross::NextAttnFrontParams);
}

extern "C" int dsv41_cross_tail_next_front_launch(
    const void* ltparams_ptr,
    const void* gparams_ptr,
    const void* aparams_ptr,
    const void* afparams_ptr,
    void* stream) {
  const auto& lt = *reinterpret_cast<const dsv41_moe::LayerTailAttnParams*>(ltparams_ptr);
  const auto& p  = *reinterpret_cast<const dsv41_moe::GroupedParams*>(gparams_ptr);
  const auto& ap = *reinterpret_cast<const dsv41_moe::FusedArMhcParams*>(aparams_ptr);
  const auto& af = *reinterpret_cast<const dsv41_cross::NextAttnFrontParams*>(afparams_ptr);
  if (p.M <= 0 || p.M > 48) return -1;
  if ((p.E != 384 && p.E != 128) || (p.topk != 6 && p.topk != 3)) return -2;
  if (p.pflags == nullptr || p.ctl == nullptr) return -3;
  if (af.enable_next_front && af.q_lora_rank != 1280) return -4;
  hipStream_t s = (hipStream_t)stream;
  if (p.M == 1) {
    hipLaunchKernelGGL(
        (dsv41_cross::dsv41_tail_plus_next_front_kernel<1, true>),
        dim3(304), dim3(512), 0, s, lt, p, ap, af);
  } else if (p.M <= 16) {
    hipLaunchKernelGGL(
        (dsv41_cross::dsv41_tail_plus_next_front_kernel<1, false>),
        dim3(dsv41_moe::PERSISTENT_WGS), dim3(512), 0, s, lt, p, ap, af);
  } else if (p.M <= 32) {
    hipLaunchKernelGGL(
        (dsv41_cross::dsv41_tail_plus_next_front_kernel<2, false>),
        dim3(dsv41_moe::PERSISTENT_WGS), dim3(512), 0, s, lt, p, ap, af);
  } else {
    hipLaunchKernelGGL(
        (dsv41_cross::dsv41_tail_plus_next_front_kernel<3, false>),
        dim3(dsv41_moe::PERSISTENT_WGS), dim3(512), 0, s, lt, p, ap, af);
  }
  return (int)hipGetLastError();
}
