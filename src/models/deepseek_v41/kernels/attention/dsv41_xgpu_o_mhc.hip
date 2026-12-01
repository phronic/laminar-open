// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash-1017 Furnace Megakernel: Fused Attention Tail (inv_rope + wo_a + wo_b + xGMI AR)
// and Fused xGMI TP All-Reduce + mHC (post / combine / RMSNorm / mix_stats + 20-iter Sinkhorn) on gfx942.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_tp.cuh"
#include "megakernel_tile_guard.cuh"

namespace dsv41_xgpu_o_mhc {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "dsv41_xgpu_o_mhc requires TP4 or TP8");

constexpr int H = 5120;
constexpr int MMAX = 256;
constexpr int O_GROUPS = 2;          // 16 local heads / 8 heads per group
constexpr int O_D = 4096;            // 8 heads * 512 head_dim
constexpr int O_R = 1024;            // o_lora_rank per group (total 2048)
constexpr int O_Z = O_GROUPS * O_R;  // 2048
constexpr int TW = 16;               // cols per MFMA N-tile
constexpr int NTILE = H / TW;        // 320 N16 tiles (legacy wo_b_xgpu_kernel)
constexpr int NTILE_PROD = H / 32;   // 160 N32 producer WGs for wob_mhc_norm
constexpr int CW = 128;              // cols per reducer chunk (8 producer tiles)
constexpr int NCH = H / CW;          // 40 reducer WGs (legacy wo_b_xgpu_kernel)
constexpr int GRID_WOB = NTILE + NCH; // 360 WGs
constexpr int N_CH = 10;             // 10 parallel consumer chunks per row (512 cols/chunk)
constexpr int CH_COLS = H / N_CH;    // 512 cols/chunk = 16 N32 tiles = 4 K128 blocks
constexpr int CH_TILES = CH_COLS / 32; // 16 N32 producer tiles per chunk
constexpr int HC_MULT = 4;
constexpr int HC_K = HC_MULT * H;    // 20480
constexpr int HC_OUT = 24;           // 4 pre + 4 post + 16 comb
constexpr int MIX_SPLITS = 20;       // 20480 / 20 = 1024 elems/split (16 k64-blocks = 4/wave)
constexpr int MIX_SPLITS_FP32 = 40;  // FP32 fallback uses 40 splits (512 elems/split)
constexpr int NB_H128 = H / 128;     // 40
enum { A_SC1 = 16, A_SYS = 17 };

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

// IPC layout: 8-slot ring buffer by (epoch & 7), per-peer payload + 64B-padded flags.
// Eliminates cross-GPU double-buffer IPC overwrite races when fast GPUs lead by >= 2 layers!
constexpr int PAYLOAD_BYTES = MMAX * H * 2;        // 256 * 5120 * 2 = 2,621,440 B
constexpr int FLAG_OFF = PAYLOAD_BYTES;
constexpr int FLAG_BYTES = MMAX * N_CH * 64;       // 256 * 10 * 64 = 163,840 B (>= NTILE * 64)
constexpr int PEER_STRIDE = PAYLOAD_BYTES + FLAG_BYTES;
constexpr int SLOT_BYTES = TP * PEER_STRIDE;
constexpr int IPC_SLOTS = 8;
constexpr int IPC_SLOT_MASK = IPC_SLOTS - 1;
constexpr size_t IPC_BYTES = (size_t)IPC_SLOTS * (size_t)SLOT_BYTES;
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
__device__ __forceinline__ float wave_sum64(float v) {
  v = dpp_add_xor1(v);
  v = dpp_add_xor2(v);
  v = dpp_add_ror4(v);
  v = dpp_add_ror8(v);
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
}
__device__ __forceinline__ float wave_sum32(float v) {
  v = dpp_add_xor1(v);
  v = dpp_add_xor2(v);
  v = dpp_add_ror4(v);
  v = dpp_add_ror8(v);
  v += __shfl_xor(v, 16);
  return v;
}
__device__ __forceinline__ float dpp_sum16(float v) {
  v = dpp_add_xor1(v);
  v = dpp_add_xor2(v);
  v = dpp_add_ror4(v);
  v = dpp_add_ror8(v);
  return v;
}
// Hardware FP8 E4M3FNUZ x4 -> BF16 x4 exact register unpack
__device__ __forceinline__ v4s unpack_fp8x4_bf16(int w) {
  const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, false);
  const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, true);
  const int p0 = (int)__builtin_amdgcn_perm(__float_as_uint(lo.y), __float_as_uint(lo.x), 0x07060302u);
  const int p1 = (int)__builtin_amdgcn_perm(__float_as_uint(hi.y), __float_as_uint(hi.x), 0x07060302u);
  return __builtin_bit_cast(v4s, (v2i){p0, p1});
}

__device__ __attribute__((noinline, cold)) void trip_ctl(unsigned* ctl, unsigned line) {
  if (ctl) atomicAdd(ctl + 63, 1u);
  tile_guard::trip(tile_guard::XGPU, line);
}

// ============================================================================
// Parameter structs
// ============================================================================

struct InvRopeWoAParams {
  const uint16_t* o;          // [M, 16, 512] bf16
  const void* positions;      // [M] int64 or int32
  const float* freqs_real;    // [max_pos, 64] fp32 (cos, sin interleaved pairs)
  const uint16_t* wo_a_pack;  // [2, 64, 64, 2, 4, 16, 8] bf16
  uint16_t* z_out;            // [M, 2048] bf16
  float* sk_part;             // optional [256, 256] fp32 scratch for M<=16 Split-K=2
  unsigned* sk_done;          // optional [128] uint32 self-resetting done counter
  int M;
  int pos_i64;                // 1 if positions is int64, 0 if int32
};

struct WoBXgpuParams {
  uint8_t* ipc[TP];           // peer IPC buffers
  const uint16_t* z;          // [M, 2048] bf16
  const uint8_t* wo_b_pack;   // [320, 16, 2, 4, 16, 2, 2, 4] fp8 e4m3fnuz
  const float* wo_b_scale;    // [160, 64] fp32 (block-32 scales)
  uint16_t* out;              // [M, 5120] bf16
  unsigned* ctl;              // [64]: ctl[0]=epoch (init 1), ctl[1]=done_cnt (init 0), ctl[63]=trips
  int rank;
  int tp;
  int M;
  int skip_ar;
};

struct ArMhcParams {
  uint8_t* ipc[TP];           // peer IPC buffers
  const uint16_t* x_partial;  // [M, 5120] bf16
  const uint16_t* residual;   // [M, 4, 5120] bf16
  const float* post;          // [M, 4] fp32 (or scratch when hc_fn_bf16 != nullptr)
  const float* comb;          // [M, 4, 4] fp32 (or scratch when hc_fn_bf16 != nullptr)
  const float* pre_next;      // optional [M, 4] fp32
  const uint16_t* norm_weight;// optional [5120] bf16
  uint16_t* res_out;          // [M, 4, 5120] bf16
  uint16_t* norm_out;         // optional [M, 5120] bf16
  unsigned* ctl;              // [64]: ctl[0]=epoch, ctl[1]=done_cnt, ctl[2]=mix_rdy_epoch, ctl[63]=trips
  // Optional fused mHC mix_stats (when hc_fn_bf16 != nullptr)
  const uint16_t* hc_fn_bf16; // [MIX_SPLITS, 8, 2, 4, 16, 8] bf16
  const float* hc_scale;      // [3] fp32
  const float* hc_base;       // [24] fp32
  float* part_mix;            // [MMAX, 40, 24] fp32
  float* part_sq;             // [MMAX, 40] fp32
  unsigned* mix_done_cnt;     // [MMAX] uint32
  float* pre_out;             // [M, 4] fp32
  float* post_out;            // [M, 4] fp32
  float* comb_out;            // [M, 16] fp32
  float* ss_buf;              // [2, MMAX, N_CH] fp32
  unsigned* ss_tag;           // [2, MMAX, N_CH * 16] uint32 (64B-strided)
  int rank;
  int tp;
  int M;
  int skip_ar;
  int do_combine_norm;
  int sinkhorn_iters;
  float eps;
  float rms_eps;
  float hc_eps;
};

struct MixStatsParams {
  const uint16_t* residual;   // [M, 4, 5120] bf16
  const float* hc_fn;         // [24, 20480] fp32 (fallback when hc_fn_bf16 == nullptr)
  const uint16_t* hc_fn_bf16; // optional [MIX_SPLITS, 8, 2, 4, 16, 8] bf16
  const float* hc_scale;      // [3] fp32
  const float* hc_base;       // [24] fp32
  float* part_mix;            // [MMAX, 40, 24] fp32
  float* part_sq;             // [MMAX, 40] fp32
  unsigned* done_cnt;         // [MMAX] uint32 (init 0, self-resetting)
  float* pre_out;             // [M, 4] fp32
  float* post_out;            // [M, 4] fp32
  float* comb_out;            // [M, 16] fp32
  int M;
  int sinkhorn_iters;
  float rms_eps;
  float hc_eps;
};

struct InvRopeWoAFp8Params {
  const uint16_t* o;          // [M, 16, 512] bf16
  const void* positions;      // [M] int64 or int32
  const float* freqs_real;    // [max_pos, 64] fp32 (cos, sin interleaved pairs)
  const uint8_t* wo_a_pack;   // [2, 64, 32, 2048] fp8 e4m3fnuz (block-32 packed)
  const float* wo_a_scale;    // [2, 32, 128] fp32 (block-32 scales)
  uint16_t* z_out;            // [M, 2048] bf16
  float* sk_part;             // optional [256, 256] fp32 scratch for M<=16 Split-K=2
  unsigned* sk_done;          // optional [128] uint32 self-resetting done counter
  int M;
  int pos_i64;
};

struct WoBMhcNormParams {
  uint8_t* ipc[TP];           // peer IPC buffers
  const uint16_t* z;          // [M, 2048] bf16
  const uint8_t* wo_b_pack;   // [320, 16, 2048] fp8 e4m3fnuz
  const float* wo_b_scale;    // [160, 64] fp32
  const uint16_t* residual;   // [M, 4, 5120] bf16
  const float* post;          // [M, 4] fp32 (or scratch when hc_fn_bf16 != nullptr)
  const float* comb;          // [M, 4, 4] fp32 (or scratch when hc_fn_bf16 != nullptr)
  const float* pre_next;      // [M, 4] fp32
  const uint16_t* norm_weight;// [5120] bf16
  uint16_t* res_out;          // [M, 4, 5120] bf16
  uint16_t* norm_out;         // [M, 5120] bf16
  uint32_t* xq_eo;            // optional [M, 1280] uint32 (packed fp8-eo for MoE)
  float* xs_eo;               // optional [M, 40] fp32
  unsigned* ctl;              // [64]: ctl[0]=epoch, ctl[1]=done_cnt, ctl[2]=mix_rdy_epoch, ctl[63]=trips
  // Optional fused mHC mix_stats (when hc_fn_bf16 != nullptr)
  const uint16_t* hc_fn_bf16; // [MIX_SPLITS, 8, 2, 4, 16, 8] bf16
  const float* hc_scale;      // [3] fp32
  const float* hc_base;       // [24] fp32
  float* part_mix;            // [MMAX, 40, 24] fp32
  float* part_sq;             // [MMAX, 40] fp32
  unsigned* mix_done_cnt;     // [MMAX] uint32
  float* pre_out;             // [M, 4] fp32
  float* post_out;            // [M, 4] fp32
  float* comb_out;            // [M, 16] fp32
  float* ss_buf;              // [2, MMAX, N_CH] fp32
  unsigned* ss_tag;           // [2, MMAX, N_CH * 16] uint32 (64B-strided)
  int rank;
  int tp;
  int M;
  int skip_ar;
  int do_quant_eo;
  int sinkhorn_iters;
  float eps;
  float rms_eps;
  float hc_eps;
};

// Double-buffered persistent phase flags bank layout (uint32[2][512]):
// Separate private epoch (`p.ctl[4]`) for `p.pflags` banks so kernels that do NOT touch
// `p.pflags` (like `dsv41_ar_mhc_post_combine_norm_kernel`, which increments `p.ctl[0]`) can
// NEVER desynchronize `p.pflags` parity!
constexpr int PF_BANK_STRIDE = 512;
constexpr int PF_SK_DONE     = 0;    // [0..127]: wo_a Split-K=2 per-tile done counter
constexpr int PF_WOA_GRP_CNT = 128;  // [128..255]: 8 x 64B-striped wo_a group counters
constexpr int PF_WOA_GRP_RDY = 256;  // [256..383]: 8 x 64B-striped wo_a group ready epochs
constexpr int PF_MIX_RDY     = 384;  // [384]: mix_stats + Sinkhorn ready epoch
constexpr int PF_OBANK_RDY   = 400;  // [400]: obank zeroing finished (== epoch)
struct AttnTailMhcNormParams {
  uint8_t* ipc[TP];           // peer IPC buffers
  const uint16_t* o;          // [M, 16, 512] bf16
  const void* positions;      // [M] int64 or int32
  const float* freqs_real;    // [max_pos, 64] fp32
  const uint8_t* wo_a_pack;   // [2, 64, 32, 2048] fp8 e4m3fnuz
  const float* wo_a_scale;    // [2, 32, 128] fp32
  uint16_t* z_buf;            // [M, 2048] bf16 (internal scratch)
  float* sk_part;             // [256, 256] fp32 (internal scratch for M<=16 SK2)
  const uint8_t* wo_b_pack;   // [320, 16, 2048] fp8 e4m3fnuz
  const float* wo_b_scale;    // [160, 64] fp32
  const uint16_t* residual;   // [M, 4, 5120] bf16
  const uint16_t* norm_weight;// [5120] bf16
  uint16_t* res_out;          // [M, 4, 5120] bf16
  uint16_t* norm_out;         // [M, 5120] bf16
  uint32_t* xq_eo;            // optional [M, 1280] uint32
  float* xs_eo;               // optional [M, 40] fp32
  unsigned* ctl;              // [64]: ctl[0]=epoch, ctl[1]=done_cnt, ctl[63]=trips
  unsigned* pflags;           // [2, 512] uint32 double-buffered phase flags
  const uint16_t* hc_fn_bf16; // [MIX_SPLITS, 8, 2, 4, 16, 8] bf16
  const float* hc_scale;      // [3] fp32
  const float* hc_base;       // [24] fp32
  float* part_mix;            // [MMAX, 40, 24] fp32
  float* part_sq;             // [MMAX, 40] fp32
  unsigned* mix_done_cnt;     // [MMAX] uint32
  float* pre_out;             // [M, 4] fp32
  float* post_out;            // [M, 4] fp32 (scratch)
  float* comb_out;            // [M, 16] fp32 (scratch)
  float* ss_buf;              // [2, MMAX, N_CH] fp32
  unsigned* ss_tag;           // [2, MMAX, N_CH * 16] uint32
  int rank;
  int tp;
  int M;
  int pos_i64;
  int skip_ar;
  int do_quant_eo;
  int sinkhorn_iters;
  float eps;
  float rms_eps;
  float hc_eps;
};

// ============================================================================
// Kernel 1: Fused Inverse RoPE + Grouped BF16 wo_a GEMM
// Grid: (64, 2, ceil(M/16)), Block: 256 (4 waves, 4-way Split-K over D=4096)
// ============================================================================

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

template <int AUX_W>
__global__ void __launch_bounds__(256, 2) dsv41_inv_rope_wo_a_kernel(InvRopeWoAParams p) {
  __shared__ float red[4][16][16];

  const int n16 = blockIdx.x;   // 0..63
  const int g   = blockIdx.y;   // 0..1
  const int m0  = blockIdx.z * 16;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;    // 0..3
  const int lane = tid & 63;
  const int kg = lane >> 4;     // 0..3
  const int c  = lane & 15;     // 0..15

  const int row_c = m0 + c;
  const int rc = (row_c < p.M) ? row_c : 0;
  const int64_t pos = p.pos_i64
      ? reinterpret_cast<const int64_t*>(p.positions)[rc]
      : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[rc];
  const float* freqs_row = p.freqs_real + pos * 64;

  constexpr int KBLOCKS = O_D / 64;     // 64
  constexpr int NB = KBLOCKS / 4;       // 16 K64-blocks per wave (= 2 heads!)
  const int kb0 = wave * NB;

  const auto rx = rsrc(p.o);
  const auto rw = rsrc(p.wo_a_pack + (((size_t)g * 64 + (size_t)n16) * KBLOCKS + (size_t)kb0) * 1024);
  const int x_base = ((rc * O_GROUPS + g) * O_D + kb0 * 64 + kg * 8) * 2;

  v4f acc = {0.f, 0.f, 0.f, 0.f};
  v4i w0[2], w1[2], a0[2], a1[2];

#pragma unroll
  for (int j = 0; j < 2; j++) {
    w0[j] = BLD(rw, j * 2048 + lane * 16, AUX_W);
    w1[j] = BLD(rw, j * 2048 + 1024 + lane * 16, AUX_W);
    a0[j] = BLD(rx, x_base + j * 128, 0);
    a1[j] = BLD(rx, x_base + j * 128 + 64, 0);
  }

#pragma unroll
  for (int blk = 0; blk < NB; blk++) {
    const int j = blk & 1;
    v4i av0 = a0[j];
    v4i av1 = a1[j];
    if ((blk & 7) == 7) {
      av0 = apply_inv_rope_v4i(av0, freqs_row, kg * 8);
      av1 = apply_inv_rope_v4i(av1, freqs_row, 32 + kg * 8);
    }
    __builtin_amdgcn_sched_barrier(0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(av0), s01(w0[j]), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(av0), s23(w0[j]), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(av1), s01(w1[j]), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(av1), s23(w1[j]), acc, 0, 0, 0);
    if (blk + 2 < NB) {
      w0[j] = BLD(rw, (blk + 2) * 2048 + lane * 16, AUX_W);
      w1[j] = BLD(rw, (blk + 2) * 2048 + 1024 + lane * 16, AUX_W);
      a0[j] = BLD(rx, x_base + (blk + 2) * 128, 0);
      a1[j] = BLD(rx, x_base + (blk + 2) * 128 + 64, 0);
    }
  }

#pragma unroll
  for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[r];
  bar();
  if (wave != 0) return;

  const int m_rem = min(16, p.M - m0);
  if (lane < m_rem * 2) {
    const int r_loc = lane >> 1;
    const int h8 = lane & 1;
    v4i pk;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int c0 = h8 * 8 + i * 2;
      const int c1 = c0 + 1;
      const float s0 = (red[0][r_loc][c0] + red[1][r_loc][c0]) + (red[2][r_loc][c0] + red[3][r_loc][c0]);
      const float s1 = (red[0][r_loc][c1] + red[1][r_loc][c1]) + (red[2][r_loc][c1] + red[3][r_loc][c1]);
      pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
    }
    *reinterpret_cast<v4i*>(p.z_out + (size_t)(m0 + r_loc) * O_Z + g * O_R + n16 * 16 + h8 * 8) = pk;
  }
}

// Kernel 1-sk2: BF16 wo_a Split-K=2 for M<=16 (256 WGs on 304 CUs = 84% CU utilization!)
// Single-wave lockstep Split-K epilogue (ZERO extra barriers, XCD-local bid ordering!).
__global__ void __launch_bounds__(256, 4) dsv41_inv_rope_wo_a_sk2_kernel(InvRopeWoAParams p) {
  __shared__ float red[4][16][16];
  const int bid = blockIdx.x;
  const int sk  = bid & 1;
  const int tile_id = bid >> 1; // 0..127
  const int n16 = tile_id & 63;
  const int g   = tile_id >> 6;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int c  = lane & 15;

  const int rc = (c < p.M) ? c : 0;
  const int64_t pos = p.pos_i64
      ? reinterpret_cast<const int64_t*>(p.positions)[rc]
      : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[rc];
  const float* freqs_row = p.freqs_real + pos * 64;

  constexpr int KBLOCKS = O_D / 64; // 64
  constexpr int NB = KBLOCKS / 8;   // 8 K64-blocks per wave (= 1 head!)
  const int kb0 = (sk * 4 + wave) * NB;

  const auto rx = rsrc(p.o);
  const auto rw = rsrc(p.wo_a_pack + (((size_t)g * 64 + (size_t)n16) * KBLOCKS + (size_t)kb0) * 1024);
  const int x_base = ((rc * O_GROUPS + g) * O_D + kb0 * 64 + kg * 8) * 2;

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
    v4i av0 = a0[j], av1 = a1[j];
    if (blk == 7) {
      av0 = apply_inv_rope_v4i(av0, freqs_row, kg * 8);
      av1 = apply_inv_rope_v4i(av1, freqs_row, 32 + kg * 8);
    }
    __builtin_amdgcn_sched_barrier(0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(av0), s01(w0[j]), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(av0), s23(w0[j]), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(av1), s01(w1[j]), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(av1), s23(w1[j]), acc, 0, 0, 0);
    if (blk + 2 < NB) {
      w0[j] = BLD(rw, (blk + 2) * 2048 + lane * 16, 2);
      w1[j] = BLD(rw, (blk + 2) * 2048 + 1024 + lane * 16, 2);
      a0[j] = BLD(rx, x_base + (blk + 2) * 128, 0);
      a1[j] = BLD(rx, x_base + (blk + 2) * 128 + 64, 0);
    }
  }

#pragma unroll
  for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[r];
  bar();
  if (wave != 0) return;

  const auto rp = rsrc(p.sk_part);
  v4f my_v = {0.f, 0.f, 0.f, 0.f};
  if (lane < p.M * 4) {
    const int r_loc = lane >> 2;
    const int q4 = (lane & 3) * 4;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      my_v[k] = (red[0][r_loc][q4 + k] + red[1][r_loc][q4 + k])
              + (red[2][r_loc][q4 + k] + red[3][r_loc][q4 + k]);
    }
    const v4i pk_f = {__float_as_int(my_v[0]), __float_as_int(my_v[1]),
                      __float_as_int(my_v[2]), __float_as_int(my_v[3])};
    __builtin_amdgcn_raw_buffer_store_b128(pk_f, rp, (uint32_t)(((tile_id * 2 + sk) * 256 + lane * 4) * 4), 0, A_SC1);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  int is_last = 0;
  if (lane == 0) {
    unsigned prev = atomicAdd(p.sk_done + tile_id, 1u);
    if (prev == 1u) {
      __hip_atomic_store(p.sk_done + tile_id, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      is_last = 1;
    }
  }
  is_last = __builtin_amdgcn_readfirstlane(is_last);
  if (!is_last) return;

  if (lane < p.M * 4) {
    const int r_loc = lane >> 2;
    const int q4 = (lane & 3) * 4;
    const v4i oth = BLD(rp, (uint32_t)(((tile_id * 2 + (1 - sk)) * 256 + lane * 4) * 4), A_SC1);
    const v2i pk2 = {
      (int)(f2bf(my_v[0] + __int_as_float(oth.x)) | (f2bf(my_v[1] + __int_as_float(oth.y)) << 16)),
      (int)(f2bf(my_v[2] + __int_as_float(oth.z)) | (f2bf(my_v[3] + __int_as_float(oth.w)) << 16))
    };
    *reinterpret_cast<v2i*>(p.z_out + (size_t)r_loc * O_Z + g * O_R + n16 * 16 + q4) = pk2;
  }
}

// Kernel 1b: Fused Inverse RoPE + Grouped Block-32 FP8 wo_a GEMM (50% less HBM than BF16 wo_a!)
// M > 16 (or no sk_part): Grid (64, 2, ceil(M/16)), Block 256, aux=0 (L2/MALL weight reuse across M-tiles!)
// M <= 16 (with sk_part): Split-K=2 -> 256 WGs on 304 CUs (84% CU utilization) + lockstep wave-0 epilogue!
template <int NTHREADS, int AUX_W>
__global__ void __launch_bounds__(NTHREADS, 2) dsv41_inv_rope_wo_a_fp8_kernel(InvRopeWoAFp8Params p) {
  constexpr int NW = NTHREADS / 64;
  __shared__ float red[NW][16][16];

  const int n16 = blockIdx.x;   // 0..63
  const int g   = blockIdx.y;   // 0..1
  const int m0  = blockIdx.z * 16;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;     // 0..3
  const int c  = lane & 15;     // 0..15

  const int row_c = m0 + c;
  const int rc = (row_c < p.M) ? row_c : 0;
  const int64_t pos = p.pos_i64
      ? reinterpret_cast<const int64_t*>(p.positions)[rc]
      : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[rc];
  const float* freqs_row = p.freqs_real + pos * 64;

  constexpr int NKB = O_D / 128;        // 32 K128-blocks
  constexpr int NC = NKB / NW;
  const int kb0 = wave * NC;

  const auto rx = rsrc(p.o);
  const auto rw = rsrc(p.wo_a_pack + ((size_t)g * 64 + (size_t)n16) * NKB * 2048);
  const auto rs = rsrc(p.wo_a_scale + ((size_t)g * 32 + (size_t)(n16 >> 1)) * (O_D / 32));
  const int x_base = ((rc * O_GROUPS + g) * O_D + kg * 8) * 2;

  v4i w0[2], w1[2];
#pragma unroll
  for (int s = 0; s < 2; s++) {
    const int off = (kb0 + s) * 2048 + lane * 16;
    w0[s] = BLD(rw, off + 0, AUX_W);
    w1[s] = BLD(rw, off + 1024, AUX_W);
  }

  v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int kb = kb0 + i;
    const int s = i & 1;
    const int xk = x_base + kb * 256;
    v4i x0 = BLD(rx, xk + 0, 0);
    v4i x1 = BLD(rx, xk + 64, 0);
    v4i x2 = BLD(rx, xk + 128, 0);
    v4i x3 = BLD(rx, xk + 192, 0);
    if ((kb & 3) == 3) {
      x2 = apply_inv_rope_v4i(x2, freqs_row, kg * 8);
      x3 = apply_inv_rope_v4i(x3, freqs_row, 32 + kg * 8);
    }
    const v4i ws_i = BLD(rs, kb * 16, 0);
    const float s0 = __int_as_float(ws_i.x);
    const float s1 = __int_as_float(ws_i.y);
    const float s2 = __int_as_float(ws_i.z);
    const float s3 = __int_as_float(ws_i.w);

    v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
    v4f p2 = {0.f, 0.f, 0.f, 0.f}, p3 = {0.f, 0.f, 0.f, 0.f};

    p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(w0[s].x), p0, 0, 0, 0);
    p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(w0[s].y), p0, 0, 0, 0);
    p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(w0[s].z), p1, 0, 0, 0);
    p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(w0[s].w), p1, 0, 0, 0);
    if (i + 2 < NC) w0[s] = BLD(rw, (kb + 2) * 2048 + lane * 16, AUX_W);

    p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(w1[s].x), p2, 0, 0, 0);
    p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(w1[s].y), p2, 0, 0, 0);
    p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(w1[s].z), p3, 0, 0, 0);
    p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(w1[s].w), p3, 0, 0, 0);
    if (i + 2 < NC) w1[s] = BLD(rw, (kb + 2) * 2048 + 1024 + lane * 16, AUX_W);

#pragma unroll
    for (int r = 0; r < 4; r++) {
      acc[r] += p0[r] * s0 + p1[r] * s1 + p2[r] * s2 + p3[r] * s3;
    }
  }

#pragma unroll
  for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[r];
  bar();
  if (wave != 0) return;

  const int m_rem = min(16, p.M - m0);
  if (lane < m_rem * 2) {
    const int r_loc = lane >> 1;
    const int h8 = lane & 1;
    v4i pk;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int c0 = h8 * 8 + i * 2;
      const int c1 = c0 + 1;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int w = 0; w < NW; w++) { s0 += red[w][r_loc][c0]; s1 += red[w][r_loc][c1]; }
      pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
    }
    *reinterpret_cast<v4i*>(p.z_out + (size_t)(m0 + r_loc) * O_Z + g * O_R + n16 * 16 + h8 * 8) = pk;
  }
}

// Kernel 1b-sk2: FP8 block-32 wo_a Split-K=2 for M<=16 (256 WGs, 2-stage w+x+s prefetch, lockstep wave-0 epilogue!)
__global__ void __launch_bounds__(256, 2) dsv41_inv_rope_wo_a_fp8_sk2_kernel(InvRopeWoAFp8Params p) {
  __shared__ float red[4][16][16];
  const int bid = blockIdx.x;
  const int sk  = bid & 1;
  const int tile_id = bid >> 1; // 0..127
  const int n16 = tile_id & 63;
  const int g   = tile_id >> 6;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int c  = lane & 15;

  const int rc = (c < p.M) ? c : 0;
  const int64_t pos = p.pos_i64
      ? reinterpret_cast<const int64_t*>(p.positions)[rc]
      : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[rc];
  const float* freqs_row = p.freqs_real + pos * 64;

  constexpr int NKB = O_D / 128; // 32
  constexpr int NC = 4;          // 4 K128-blocks per wave (= 1 head!)
  const int kb0 = (sk * 4 + wave) * NC;

  const auto rx = rsrc(p.o);
  const auto rw = rsrc(p.wo_a_pack + ((size_t)g * 64 + (size_t)n16) * NKB * 2048);
  const auto rs = rsrc(p.wo_a_scale + ((size_t)g * 32 + (size_t)(n16 >> 1)) * (O_D / 32));
  const int x_base = ((rc * O_GROUPS + g) * O_D + kg * 8) * 2;

  v4i w0[2], w1[2], x0[2], x1[2], x2[2], x3[2], ws[2];
#pragma unroll
  for (int s = 0; s < 2; s++) {
    const int kb = kb0 + s;
    const int off = kb * 2048 + lane * 16;
    const int xk = x_base + kb * 256;
    w0[s] = BLD(rw, off + 0, 2);
    w1[s] = BLD(rw, off + 1024, 2);
    x0[s] = BLD(rx, xk + 0, 0);
    x1[s] = BLD(rx, xk + 64, 0);
    x2[s] = BLD(rx, xk + 128, 0);
    x3[s] = BLD(rx, xk + 192, 0);
    ws[s] = BLD(rs, kb * 16, 0);
  }

  v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int kb = kb0 + i;
    const int s = i & 1;
    v4i xv0 = x0[s], xv1 = x1[s], xv2 = x2[s], xv3 = x3[s];
    if (i == 3) {
      xv2 = apply_inv_rope_v4i(xv2, freqs_row, kg * 8);
      xv3 = apply_inv_rope_v4i(xv3, freqs_row, 32 + kg * 8);
    }
    const float s0 = __int_as_float(ws[s].x);
    const float s1 = __int_as_float(ws[s].y);
    const float s2 = __int_as_float(ws[s].z);
    const float s3 = __int_as_float(ws[s].w);

    v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
    v4f p2 = {0.f, 0.f, 0.f, 0.f}, p3 = {0.f, 0.f, 0.f, 0.f};

    p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv0), unpack_fp8x4_bf16(w0[s].x), p0, 0, 0, 0);
    p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv0), unpack_fp8x4_bf16(w0[s].y), p0, 0, 0, 0);
    p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv1), unpack_fp8x4_bf16(w0[s].z), p1, 0, 0, 0);
    p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv1), unpack_fp8x4_bf16(w0[s].w), p1, 0, 0, 0);
    if (i + 2 < NC) {
      const int nxk = x_base + (kb + 2) * 256;
      w0[s] = BLD(rw, (kb + 2) * 2048 + lane * 16, 2);
      x0[s] = BLD(rx, nxk + 0, 0);
      x1[s] = BLD(rx, nxk + 64, 0);
      ws[s] = BLD(rs, (kb + 2) * 16, 0);
    }

    p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv2), unpack_fp8x4_bf16(w1[s].x), p2, 0, 0, 0);
    p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv2), unpack_fp8x4_bf16(w1[s].y), p2, 0, 0, 0);
    p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv3), unpack_fp8x4_bf16(w1[s].z), p3, 0, 0, 0);
    p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv3), unpack_fp8x4_bf16(w1[s].w), p3, 0, 0, 0);
    if (i + 2 < NC) {
      const int nxk = x_base + (kb + 2) * 256;
      w1[s] = BLD(rw, (kb + 2) * 2048 + 1024 + lane * 16, 2);
      x2[s] = BLD(rx, nxk + 128, 0);
      x3[s] = BLD(rx, nxk + 192, 0);
    }

#pragma unroll
    for (int r = 0; r < 4; r++) {
      acc[r] += p0[r] * s0 + p1[r] * s1 + p2[r] * s2 + p3[r] * s3;
    }
  }

#pragma unroll
  for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[r];
  bar();
  if (wave != 0) return;

  const auto rp = rsrc(p.sk_part);
  v4f my_v = {0.f, 0.f, 0.f, 0.f};
  if (lane < p.M * 4) {
    const int r_loc = lane >> 2;
    const int q4 = (lane & 3) * 4;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      my_v[k] = (red[0][r_loc][q4 + k] + red[1][r_loc][q4 + k])
              + (red[2][r_loc][q4 + k] + red[3][r_loc][q4 + k]);
    }
    const v4i pk_f = {__float_as_int(my_v[0]), __float_as_int(my_v[1]),
                      __float_as_int(my_v[2]), __float_as_int(my_v[3])};
    __builtin_amdgcn_raw_buffer_store_b128(pk_f, rp, (uint32_t)(((tile_id * 2 + sk) * 256 + lane * 4) * 4), 0, A_SC1);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  int is_last = 0;
  if (lane == 0) {
    unsigned prev = atomicAdd(p.sk_done + tile_id, 1u);
    if (prev == 1u) {
      __hip_atomic_store(p.sk_done + tile_id, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      is_last = 1;
    }
  }
  is_last = __builtin_amdgcn_readfirstlane(is_last);
  if (!is_last) return;

  if (lane < p.M * 4) {
    const int r_loc = lane >> 2;
    const int q4 = (lane & 3) * 4;
    const v4i oth = BLD(rp, (uint32_t)(((tile_id * 2 + (1 - sk)) * 256 + lane * 4) * 4), A_SC1);
    const v2i pk2 = {
      (int)(f2bf(my_v[0] + __int_as_float(oth.x)) | (f2bf(my_v[1] + __int_as_float(oth.y)) << 16)),
      (int)(f2bf(my_v[2] + __int_as_float(oth.z)) | (f2bf(my_v[3] + __int_as_float(oth.w)) << 16))
    };
    *reinterpret_cast<v2i*>(p.z_out + (size_t)r_loc * O_Z + g * O_R + n16 * 16 + q4) = pk2;
  }
}

// ============================================================================
// Kernel 2: Block-32 FP8 wo_b GEMM + optional xGMI TP4 All-Reduce
// ============================================================================

// Helper: compute one 16-row tile of z[m0..m0+15, 2048] @ wo_b[n16*16..+15, 2048]^T
// using 4 waves (256 threads), 4 K128-blocks per wave (total 16 K128-blocks = 2048).
__device__ __forceinline__ void wob_compute_tile(
    const WoBXgpuParams& p, int n16, int m0, int wave, int lane, float red[4][16][16]) {
  const int kg = lane >> 4;
  const int c  = lane & 15;
  constexpr int NKB = O_Z / 128;  // 16
  constexpr int NC = NKB / 4;     // 4 K128-blocks per wave
  const int kb0 = wave * NC;

  const auto rx = rsrc(p.z);
  const auto rw = rsrc(p.wo_b_pack + (size_t)n16 * NKB * 2048);
  const auto rs = rsrc(p.wo_b_scale + (size_t)(n16 >> 1) * (O_Z / 32));

  const int row_c = m0 + c;
  const int rc = (row_c < p.M) ? row_c : 0;
  const int x_base = (rc * O_Z + kg * 8) * 2;

  v4i w0[2], w1[2];
#pragma unroll
  for (int s = 0; s < 2; s++) {
    const int off = (kb0 + s) * 2048 + lane * 16;
    w0[s] = BLD(rw, off + 0, 2);
    w1[s] = BLD(rw, off + 1024, 2);
  }

  v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int kb = kb0 + i;
    const int s = i & 1;
    const int xk = x_base + kb * 256;
    const v4i x0 = BLD(rx, xk + 0, 0);
    const v4i x1 = BLD(rx, xk + 64, 0);
    const v4i x2 = BLD(rx, xk + 128, 0);
    const v4i x3 = BLD(rx, xk + 192, 0);
    const v4i ws_i = BLD(rs, kb * 16, 0);
    const float s0 = __int_as_float(ws_i.x);
    const float s1 = __int_as_float(ws_i.y);
    const float s2 = __int_as_float(ws_i.z);
    const float s3 = __int_as_float(ws_i.w);

    v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
    v4f p2 = {0.f, 0.f, 0.f, 0.f}, p3 = {0.f, 0.f, 0.f, 0.f};

    p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(w0[s].x), p0, 0, 0, 0);
    p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(w0[s].y), p0, 0, 0, 0);
    p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(w0[s].z), p1, 0, 0, 0);
    p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(w0[s].w), p1, 0, 0, 0);
    if (i + 2 < NC) w0[s] = BLD(rw, (kb + 2) * 2048 + lane * 16, 2);

    p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(w1[s].x), p2, 0, 0, 0);
    p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(w1[s].y), p2, 0, 0, 0);
    p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(w1[s].z), p3, 0, 0, 0);
    p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(w1[s].w), p3, 0, 0, 0);
    if (i + 2 < NC) w1[s] = BLD(rw, (kb + 2) * 2048 + 1024 + lane * 16, 2);

#pragma unroll
    for (int r = 0; r < 4; r++) {
      acc[r] += p0[r] * s0 + p1[r] * s1 + p2[r] * s2 + p3[r] * s3;
    }
  }

#pragma unroll
  for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[r];
}

// Local-only (skip_ar=1 or tp=1) kernel: Grid (320, ceil(M/16)), Block 256
__global__ void __launch_bounds__(256, 2) dsv41_wo_b_local_kernel(WoBXgpuParams p) {
  __shared__ float red[4][16][16];
  const int n16 = blockIdx.x;
  const int m0  = blockIdx.y * 16;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  wob_compute_tile(p, n16, m0, wave, lane, red);
  bar();
  if (wave != 0) return;

  const int m_rem = min(16, p.M - m0);
  if (lane < m_rem * 2) {
    const int r_loc = lane >> 1;
    const int h8 = lane & 1;
    v4i pk;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int c0 = h8 * 8 + i * 2;
      const int c1 = c0 + 1;
      const float s0 = red[0][r_loc][c0] + red[1][r_loc][c0] + red[2][r_loc][c0] + red[3][r_loc][c0];
      const float s1 = red[0][r_loc][c1] + red[1][r_loc][c1] + red[2][r_loc][c1] + red[3][r_loc][c1];
      pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
    }
    *reinterpret_cast<v4i*>(p.out + (size_t)(m0 + r_loc) * H + n16 * 16 + h8 * 8) = pk;
  }
}

// Fused producer-reducer xGMI kernel: Grid (360,), Block 256
__global__ void __launch_bounds__(256, 2) dsv41_wo_b_xgpu_kernel(WoBXgpuParams p) {
  __shared__ float red[4][16][16];
  __shared__ unsigned s_epoch;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int b = blockIdx.x;

  if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);
  bar();
  const unsigned epoch = s_epoch;
  const int par = (int)(epoch & (unsigned)IPC_SLOT_MASK);
  if (b < NTILE) {
    for (int m0 = 0; m0 < p.M; m0 += 16) {
      wob_compute_tile(p, b, m0, wave, lane, red);
      bar();
      if (wave == 0) {
        const int m_rem = min(16, p.M - m0);
        if (lane < m_rem * 2) {
          const int r_loc = lane >> 1;
          const int h8 = lane & 1;
          v4i pk;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int c0 = h8 * 8 + i * 2;
            const int c1 = c0 + 1;
            const float s0 = red[0][r_loc][c0] + red[1][r_loc][c0] + red[2][r_loc][c0] + red[3][r_loc][c0];
            const float s1 = red[0][r_loc][c1] + red[1][r_loc][c1] + red[2][r_loc][c1] + red[3][r_loc][c1];
            pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
          }
          const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + ((m0 + r_loc) * H + b * 16 + h8 * 8) * 2;
#pragma unroll
          for (int peer = 0; peer < TP; peer++) {
            if (peer < p.tp) {
              if (peer == p.rank) {
                __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SC1);
              } else {
                __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[peer]), off, 0, A_SYS);
              }
            }
          }
        }
      }
      if (m0 + 16 < p.M) bar();
    }
    if (wave == 0) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) {
      const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FLAG_OFF + b * 64;
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp) {
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[peer]), foff, 0, A_SYS);
        }
      }
    }
    }
    bar();
  } else {
    const int c = b - NTILE;  // 0..39
    const auto r_loc = rsrc(p.ipc[p.rank]);

    // Poll p.tp * 8 producer tile flags with tile_guard
    if (tid < p.tp * 8) {
      const int src = tid >> 3;
      const int tl = c * 8 + (tid & 7);
      const int foff = par * SLOT_BYTES + src * PEER_STRIDE + FLAG_OFF + tl * 64;
      unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) {
          trip_ctl(p.ctl, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_loc, foff, A_SYS);
      }
    }
    bar();

    const int col8 = lane & 15;
    const int gcol = c * CW + col8 * 8;
    const int sub_r = wave * 4 + (lane >> 4);  // 0..15

    for (int m0 = 0; m0 < p.M; m0 += 16) {
      const int row = m0 + sub_r;
      if (row < p.M) {
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int src = 0; src < TP; src++) {
          if (src < p.tp) {
            const int off = par * SLOT_BYTES + src * PEER_STRIDE + (row * H + gcol) * 2;
            const v4i pk = (src == p.rank) ? BLD(r_loc, off, A_SC1) : BLD(r_loc, off, A_SYS);
#pragma unroll
            for (int i = 0; i < 4; i++) {
              s0[i] += bf2f((uint32_t)pk[i] & 0xffffu);
              s1[i] += bf2f((uint32_t)pk[i] >> 16);
            }
          }
        }
        v4i out_pk;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          out_pk[i] = (int)(f2bf(s0[i]) | (f2bf(s1[i]) << 16));
        }
        *reinterpret_cast<v4i*>(p.out + (size_t)row * H + gcol) = out_pk;
      }
    }
    bar();
  }
  if (tid == 0) {
    if (__hip_atomic_fetch_add(p.ctl + 16, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)GRID_WOB) {
      __builtin_amdgcn_raw_buffer_store_b32(0, rsrc(p.ctl), 16 * 4, 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(p.ctl), 0, 0, A_SC1);
    }
  }
}

// ============================================================================
// Shared Device Helper: Ultra-Fast BF16 MFMA mHC mix_stats + 16-Lane Sinkhorn
// Computes 1 split (512 cols of HC_K=20480) for ALL M rows in 16-row tiles,
// reading hc_fn_bf16 ONCE per 16 rows (12x less HBM traffic than per-row FP32!).
// Layout of hc_fn_bf16: [MIX_SPLITS=40, n16=2, kb=8 (k64), 2 (k32), 4 (kg), 16 (n_loc), 8 (k8)] bf16
// ============================================================================
// Helper: BF16 MFMA mHC mix_stats split (20 splits x 1024 cols = 20480)
// If compute_sinkhorn==true (standalone): last WG reduces + runs DPP/rcpf Sinkhorn.
// If compute_sinkhorn==false (fused): last WG only sets rdy_flag = rdy_val,
// and each consumer WG reduces its own row m in parallel in ~0.7 us!
// ============================================================================
template <int NW>
__device__ __forceinline__ void mhc_mix_stats_bf16_split_all_m(
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ hc_fn_bf16,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* part_mix,
    float* part_sq,
    unsigned* done_cnt,
    float* pre_out,
    float* post_out,
    float* comb_out,
    unsigned* rdy_flag,
    unsigned rdy_val,
    int split,              // 0..19 (MIX_SPLITS = 20)
    int M,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps,
    int tid,
    int wave,               // 0..NW-1
    int lane,
    float s_red[NW][2][16][16],
    float s_sq_red[NW][16],
    int& s_is_last,
    bool compute_sinkhorn) {
  static_assert(NW == 4 || NW == 8, "NW must be 4 or 8");
  const int kg = lane >> 4;   // 0..3
  const int c  = lane & 15;   // 0..15
  const int k_start = split * 1024;
  const auto rx = rsrc(residual);
  // Each split has 2(n16) * 16(kb) * 2(k32) * 4(kg) * 16(n) * 8(k8) = 32768 bf16 = 65536 bytes
  const auto rw = rsrc(hc_fn_bf16 + (size_t)split * 32768);
  const auto r_psq = rsrc(part_sq);
  const auto r_pmix = rsrc(part_mix);

  // NW waves split 16 k64-blocks: 4 k64-blocks/wave (NW=4) or 2 k64-blocks/wave (NW=8)
  constexpr int NB = 16 / NW;
  const int kb0 = wave * NB;

  for (int m0 = 0; m0 < M; m0 += 16) {
    const int m_rem = min(16, M - m0);
    const int row_c = m0 + c;
    const int rc = (row_c < M) ? row_c : 0;
    const int x_base = (rc * HC_K + k_start + kb0 * 64 + kg * 8) * 2;

    v4f acc0 = {0.f, 0.f, 0.f, 0.f};
    v4f acc1 = {0.f, 0.f, 0.f, 0.f};
    float sq_c = 0.f;

    // 2-stage software prefetch of residual + hc_fn_bf16!
    v4i a0[2], a1[2], w00[2], w01[2], w10[2], w11[2];
#pragma unroll
    for (int s = 0; s < 2; s++) {
      const int kb = kb0 + s;
      const int w_off = kb * 2048 + lane * 16;
      a0[s]  = BLD(rx, x_base + s * 128 + 0, 0);
      a1[s]  = BLD(rx, x_base + s * 128 + 64, 0);
      w00[s] = BLD(rw, w_off + 0, 2);
      w01[s] = BLD(rw, w_off + 1024, 2);
      w10[s] = BLD(rw, w_off + 32768 + 0, 2);
      w11[s] = BLD(rw, w_off + 32768 + 1024, 2);
    }

#pragma unroll
    for (int blk = 0; blk < NB; blk++) {
      const int s = blk & 1;
      const v4i av0 = a0[s];
      const v4i av1 = a1[s];
      const v4i v00 = w00[s], v01 = w01[s], v10 = w10[s], v11 = w11[s];

      if (blk + 2 < NB) {
        const int nkb = kb0 + blk + 2;
        const int nw_off = nkb * 2048 + lane * 16;
        a0[s]  = BLD(rx, x_base + (blk + 2) * 128 + 0, 0);
        a1[s]  = BLD(rx, x_base + (blk + 2) * 128 + 64, 0);
        w00[s] = BLD(rw, nw_off + 0, 2);
        w01[s] = BLD(rw, nw_off + 1024, 2);
        w10[s] = BLD(rw, nw_off + 32768 + 0, 2);
        w11[s] = BLD(rw, nw_off + 32768 + 1024, 2);
      }

      acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(av0), s01(v00), acc0, 0, 0, 0);
      acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(av0), s23(v00), acc0, 0, 0, 0);
      acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(av1), s01(v01), acc0, 0, 0, 0);
      acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(av1), s23(v01), acc0, 0, 0, 0);

      acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(av0), s01(v10), acc1, 0, 0, 0);
      acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(av0), s23(v10), acc1, 0, 0, 0);
      acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(av1), s01(v11), acc1, 0, 0, 0);
      acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(av1), s23(v11), acc1, 0, 0, 0);

#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float f0 = bf2f((uint32_t)av0[i] & 0xffffu);
        const float f1 = bf2f((uint32_t)av0[i] >> 16);
        const float f2 = bf2f((uint32_t)av1[i] & 0xffffu);
        const float f3 = bf2f((uint32_t)av1[i] >> 16);
        sq_c += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
      }
    }

    sq_c += __shfl_xor(sq_c, 16);
    sq_c += __shfl_xor(sq_c, 32);
    if (kg == 0) s_sq_red[wave][c] = sq_c;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      s_red[wave][0][kg * 4 + r][c] = acc0[r];
      s_red[wave][1][kg * 4 + r][c] = acc1[r];
    }
    bar(); // Lock-free single barrier (no LDS atomicAdd!)

    for (int idx = tid; idx < m_rem * HC_OUT; idx += NW * 64) {
      const int r_loc = idx / HC_OUT;
      const int hc_r  = idx - r_loc * HC_OUT;
      const int n16_i = hc_r >> 4;
      const int c_loc = hc_r & 15;
      float v = (s_red[0][n16_i][r_loc][c_loc] + s_red[1][n16_i][r_loc][c_loc])
              + (s_red[2][n16_i][r_loc][c_loc] + s_red[3][n16_i][r_loc][c_loc]);
      if constexpr (NW == 8) {
        v += (s_red[4][n16_i][r_loc][c_loc] + s_red[5][n16_i][r_loc][c_loc])
           + (s_red[6][n16_i][r_loc][c_loc] + s_red[7][n16_i][r_loc][c_loc]);
      }
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(v), r_pmix, (uint32_t)((((m0 + r_loc) * HC_OUT + hc_r) * MIX_SPLITS + split) * 4), 0, A_SC1);
    }
    if (tid < m_rem) {
      float sq_tot = (s_sq_red[0][tid] + s_sq_red[1][tid]) + (s_sq_red[2][tid] + s_sq_red[3][tid]);
      if constexpr (NW == 8) {
        sq_tot += (s_sq_red[4][tid] + s_sq_red[5][tid]) + (s_sq_red[6][tid] + s_sq_red[7][tid]);
      }
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(sq_tot), r_psq, (uint32_t)(((m0 + tid) * MIX_SPLITS + split) * 4), 0, A_SC1);
    }
    if (m0 + 16 < M) bar();
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  if (tid == 0) {
    const unsigned prev = atomicAdd(done_cnt, 1u);
    if (prev + 1u == (unsigned)MIX_SPLITS) {
      __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      s_is_last = 1;
    } else {
      s_is_last = 0;
    }
  }
  bar();
  if (!s_is_last) return;

  if (!compute_sinkhorn) {
    if (rdy_flag != nullptr && tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)rdy_val, rsrc(rdy_flag), 0, 0, A_SC1);
    }
    return;
  }

  asm volatile("buffer_inv sc0" ::: "memory");

  const float eps = hc_eps;
  const float sc0 = hc_scale[0];
  const float sc1 = hc_scale[1];
  const float sc2 = hc_scale[2];
  float* s_base = &s_red[0][0][0][0]; // 24 floats
  if (tid < HC_OUT) s_base[tid] = hc_base[tid];
  float* s_rmix = &s_red[1][0][0][0]; // 512 floats (16 rows * 24 = 384)
  bar();

  for (int m0 = 0; m0 < M; m0 += 16) {
    const int m_rem = min(16, M - m0);
    const int r_loc = tid >> 4;   // 0..15 (valid for tid < 256)
    const int l16   = tid & 15;   // 0..15
    if (tid < 256 && r_loc < m_rem) {
      const int m = m0 + r_loc;
      float sq_acc = __int_as_float(BLD1(r_psq, (uint32_t)((m * MIX_SPLITS + l16) * 4), 0));
      if (l16 + 16 < MIX_SPLITS) sq_acc += __int_as_float(BLD1(r_psq, (uint32_t)((m * MIX_SPLITS + l16 + 16) * 4), 0));
      sq_acc = dpp_sum16(sq_acc);
      if (l16 == 0) s_sq_red[0][r_loc] = rsqrtf(sq_acc / (float)HC_K + rms_eps);
    }
    bar();

    const int total_items = m_rem * HC_OUT;
    for (int p_idx = tid; p_idx < total_items; p_idx += NW * 64) {
      const int ml = p_idx / HC_OUT;
      const int hr = p_idx - ml * HC_OUT;
      const int m  = m0 + ml;
      const uint32_t base_off = (uint32_t)(((m * HC_OUT + hr) * MIX_SPLITS) * 4);
      const v4i a0 = BLD(r_pmix, base_off + 0,  0);
      const v4i a1 = BLD(r_pmix, base_off + 16, 0);
      const v4i a2 = BLD(r_pmix, base_off + 32, 0);
      const v4i a3 = BLD(r_pmix, base_off + 48, 0);
      const v4i a4 = BLD(r_pmix, base_off + 64, 0);
      const float sum =
          __int_as_float(a0.x) + __int_as_float(a0.y) + __int_as_float(a0.z) + __int_as_float(a0.w)
        + __int_as_float(a1.x) + __int_as_float(a1.y) + __int_as_float(a1.z) + __int_as_float(a1.w)
        + __int_as_float(a2.x) + __int_as_float(a2.y) + __int_as_float(a2.z) + __int_as_float(a2.w)
        + __int_as_float(a3.x) + __int_as_float(a3.y) + __int_as_float(a3.z) + __int_as_float(a3.w)
        + __int_as_float(a4.x) + __int_as_float(a4.y) + __int_as_float(a4.z) + __int_as_float(a4.w);
      s_rmix[p_idx] = sum * s_sq_red[0][ml];
    }
    bar();

    if (tid < 256 && r_loc < m_rem) {
      const int m = m0 + r_loc;
      const float* rm = &s_rmix[r_loc * HC_OUT];
      if (l16 < 4) {
        const float x_pre = rm[l16] * sc0 + s_base[l16];
        __builtin_amdgcn_raw_buffer_store_b32(
            __float_as_int(fast_rcpf(1.f + fast_expf(-x_pre)) + eps),
            rsrc(pre_out), (uint32_t)((m * 4 + l16) * 4), 0, A_SC1);
        const float x_post = rm[4 + l16] * sc1 + s_base[4 + l16];
        __builtin_amdgcn_raw_buffer_store_b32(
            __float_as_int(2.f * fast_rcpf(1.f + fast_expf(-x_post))),
            rsrc(post_out), (uint32_t)((m * 4 + l16) * 4), 0, A_SC1);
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

#pragma unroll 4
      for (int it = 1; it < sinkhorn_iters; it++) {
        float rs = dpp_add_xor1(v);
        rs = dpp_add_xor2(rs);
        v *= fast_rcpf(rs + eps);
        float cs = dpp_add_ror4(v);
        cs = dpp_add_ror8(cs);
        v *= fast_rcpf(cs + eps);
      }
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(v), rsrc(comb_out), (uint32_t)((m * 16 + l16) * 4), 0, A_SC1);
    }
    if (m0 + 16 < M) bar();
  }
  if (rdy_flag != nullptr) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      __builtin_amdgcn_raw_buffer_store_b32((int)rdy_val, rsrc(rdy_flag), 0, 0, A_SC1);
    }
  }
}

// ============================================================================
// Helper: Lockstep single-wave per-row Sinkhorn (ZERO inner s_barrier!)
// s_row layout (48 floats): [0..3]=pre, [4..7]=post, [8..23]=comb, [24..47]=rmix.
// Runs in lanes 0..31 of the sub-group's wave 0; caller synchronizes with 1 bar().
// ============================================================================
__device__ __attribute__((noinline)) void consumer_reduce_and_sinkhorn_row(
    const float* part_mix,
    const float* part_sq,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* pre_out,
    int m,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps,
    int sub_tid,
    bool write_pre,
    float* s_row) {
  if (sub_tid < 32) {
    const auto r_psq = rsrc(part_sq);
    const auto r_pmix = rsrc(part_mix);
    const int l16 = sub_tid & 15;
    if (sub_tid < 16) {
      float sq_acc = __int_as_float(BLD1(r_psq, (uint32_t)((m * MIX_SPLITS + l16) * 4), 0));
      if (l16 + 16 < MIX_SPLITS) {
        sq_acc += __int_as_float(BLD1(r_psq, (uint32_t)((m * MIX_SPLITS + l16 + 16) * 4), 0));
      }
      sq_acc = dpp_sum16(sq_acc);
      if (l16 == 0) s_row[0] = rsqrtf(sq_acc / (float)HC_K + rms_eps);
    }
    if (sub_tid < HC_OUT) {
      const uint32_t base_off = (uint32_t)(((m * HC_OUT + sub_tid) * MIX_SPLITS) * 4);
      const v4i a0 = BLD(r_pmix, base_off + 0,  0);
      const v4i a1 = BLD(r_pmix, base_off + 16, 0);
      const v4i a2 = BLD(r_pmix, base_off + 32, 0);
      const v4i a3 = BLD(r_pmix, base_off + 48, 0);
      const v4i a4 = BLD(r_pmix, base_off + 64, 0);
      s_row[24 + sub_tid] =
          __int_as_float(a0.x) + __int_as_float(a0.y) + __int_as_float(a0.z) + __int_as_float(a0.w)
        + __int_as_float(a1.x) + __int_as_float(a1.y) + __int_as_float(a1.z) + __int_as_float(a1.w)
        + __int_as_float(a2.x) + __int_as_float(a2.y) + __int_as_float(a2.z) + __int_as_float(a2.w)
        + __int_as_float(a3.x) + __int_as_float(a3.y) + __int_as_float(a3.z) + __int_as_float(a3.w)
        + __int_as_float(a4.x) + __int_as_float(a4.y) + __int_as_float(a4.z) + __int_as_float(a4.w);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    if (sub_tid < 16) {
      const float inv_r = s_row[0];
      const float eps = hc_eps;
      const float sc2 = hc_scale[2];
      if (sub_tid < 4) {
        const float sc0 = hc_scale[0];
        const float sc1 = hc_scale[1];
        const float x_pre = s_row[24 + sub_tid] * inv_r * sc0 + hc_base[sub_tid];
        const float pv_pre = fast_rcpf(1.f + fast_expf(-x_pre)) + eps;
        s_row[sub_tid] = pv_pre;
        if (write_pre && pre_out != nullptr) {
          pre_out[m * 4 + sub_tid] = pv_pre;
        }
        const float x_post = s_row[28 + sub_tid] * inv_r * sc1 + hc_base[4 + sub_tid];
        s_row[4 + sub_tid] = 2.f * fast_rcpf(1.f + fast_expf(-x_post));
      }
      float v = s_row[32 + sub_tid] * inv_r * sc2 + hc_base[8 + sub_tid];
      float rmax = dpp_max_xor1(v);
      rmax = dpp_max_xor2(rmax);
      v = fast_expf(v - rmax);
      float rsum = dpp_add_xor1(v);
      rsum = dpp_add_xor2(rsum);
      v = v * fast_rcpf(rsum) + eps;

      float csum = dpp_add_ror4(v);
      csum = dpp_add_ror8(csum);
      v *= fast_rcpf(csum + eps);

      for (int it = 1; it < sinkhorn_iters; it++) {
        float rs = dpp_add_xor1(v);
        rs = dpp_add_xor2(rs);
        v *= fast_rcpf(rs + eps);
        float cs = dpp_add_ror4(v);
        cs = dpp_add_ror8(cs);
        v *= fast_rcpf(cs + eps);
      }
      s_row[8 + sub_tid] = v;
    }
  }
}

// ============================================================================
// Kernel 2b: 1-Launch 512-Thread Fused wo_b (FP8 b32) + xGMI TP AR
//            + optional mHC mix_stats + mHC post + combine + RMSNorm (+ optional xq_eo/xs_eo)
// Grid: (NTILE_PROD=160 + n_mix=20 + min(M,12)*10 <= 300 WGs <= 304 CUs!), Block: 512 (8 waves!)
//   - Producers: 8 waves, NC=2 K128-blocks/wave, 2-stage weight prefetch + 2-M-tile weight reuse (M>16)!
//   - Mix stats: 8 waves, 2 k64-blocks/wave, 2-stage prefetch + lock-free s_sq_red[8][16]!
//   - Consumers: 2 parallel 256t halves (2 rows/iter at M=24!), Sinkhorn + residual preload
//     overlapped BEFORE polling wo_b producer flags -> 0.0 us Sinkhorn critical path!
// ============================================================================
template <bool TWO_MT, bool DO_MIX>
__global__ void __launch_bounds__(512, 2) dsv41_wo_b_xgpu_mhc_norm_kernel(WoBMhcNormParams p) {
  union SharedMem {
    struct {
      float red[8][2][16][16]; // 16384 B
      unsigned s_epoch;
    } prod;
    struct {
      float s_red[8][2][16][16];
      float s_sq_red[8][16];
      int s_is_last;
      unsigned s_epoch;
    } mix;
    struct {
      float s_wave_ss[2][4];
      float s_inv_rms[2];
      float s_row[2][48];
      unsigned s_epoch;
      int s_n_cons_wgs;
    } cons;
  };
  __shared__ SharedMem smem;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;   // 0..7
  const int lane = tid & 63;
  const int b = blockIdx.x;

  constexpr bool do_mix = DO_MIX;
  constexpr int n_mix = DO_MIX ? MIX_SPLITS : 0;
  const int n_cons_rows = min(p.M, 12);
  const int n_cons_wgs = n_cons_rows * N_CH;

  if (tid == 0) smem.prod.s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);
  bar();
  const unsigned epoch = smem.prod.s_epoch;
  const int par = (int)(epoch & (unsigned)IPC_SLOT_MASK);
  const bool do_ar = (p.skip_ar == 0 && p.tp > 1);
  if (b < NTILE_PROD) {
    const int kg = lane >> 4;
    const int c  = lane & 15;
    constexpr int NKB = O_Z / 128;  // 16
    constexpr int NC = NKB / 8;     // 2 K128-blocks per wave!
    const auto rx = rsrc(p.z);
    const auto rw0 = rsrc(p.wo_b_pack + (size_t)(2 * b + 0) * NKB * 2048);
    const auto rw1 = rsrc(p.wo_b_pack + (size_t)(2 * b + 1) * NKB * 2048);
    const auto rs = rsrc(p.wo_b_scale + (size_t)b * (O_Z / 32));
    const int kb0 = wave * NC;

    if constexpr (!TWO_MT) {
      const int rc = (c < p.M) ? c : 0;
      const int x_base = (rc * O_Z + kg * 8) * 2;
      v4f acc0 = {0.f, 0.f, 0.f, 0.f};
      v4f acc1 = {0.f, 0.f, 0.f, 0.f};

      v4i w00 = BLD(rw0, kb0 * 2048 + lane * 16 + 0, 2);
      v4i w10 = BLD(rw1, kb0 * 2048 + lane * 16 + 0, 2);
      v4i w01 = BLD(rw0, kb0 * 2048 + lane * 16 + 1024, 2);
      v4i w11 = BLD(rw1, kb0 * 2048 + lane * 16 + 1024, 2);

#pragma unroll
      for (int i = 0; i < NC; i++) {
        const int kb = kb0 + i;
        const int xk = x_base + kb * 256;
        const v4i x0 = BLD(rx, xk + 0, 0);
        const v4i x1 = BLD(rx, xk + 64, 0);
        const v4i x2 = BLD(rx, xk + 128, 0);
        const v4i x3 = BLD(rx, xk + 192, 0);
        const v4i ws_i = BLD(rs, kb * 16, 0);
        const float s0 = __int_as_float(ws_i.x);
        const float s1 = __int_as_float(ws_i.y);
        const float s2 = __int_as_float(ws_i.z);
        const float s3 = __int_as_float(ws_i.w);

        v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
        v4f q0 = {0.f, 0.f, 0.f, 0.f}, q1 = {0.f, 0.f, 0.f, 0.f};
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(w00.x), p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(w00.y), p0, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(w00.z), p1, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(w00.w), p1, 0, 0, 0);
        if (i + 1 < NC) w00 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 0, 2);

        q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(w10.x), q0, 0, 0, 0);
        q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(w10.y), q0, 0, 0, 0);
        q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(w10.z), q1, 0, 0, 0);
        q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(w10.w), q1, 0, 0, 0);
        if (i + 1 < NC) w10 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 0, 2);

#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc0[r] += p0[r] * s0 + p1[r] * s1;
          acc1[r] += q0[r] * s0 + q1[r] * s1;
        }

        p0 = {0.f, 0.f, 0.f, 0.f}; p1 = {0.f, 0.f, 0.f, 0.f};
        q0 = {0.f, 0.f, 0.f, 0.f}; q1 = {0.f, 0.f, 0.f, 0.f};
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(w01.x), p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(w01.y), p0, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(w01.z), p1, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(w01.w), p1, 0, 0, 0);
        if (i + 1 < NC) w01 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 1024, 2);

        q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(w11.x), q0, 0, 0, 0);
        q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(w11.y), q0, 0, 0, 0);
        q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(w11.z), q1, 0, 0, 0);
        q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(w11.w), q1, 0, 0, 0);
        if (i + 1 < NC) w11 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 1024, 2);

#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc0[r] += p0[r] * s2 + p1[r] * s3;
          acc1[r] += q0[r] * s2 + q1[r] * s3;
        }
      }

#pragma unroll
      for (int r = 0; r < 4; r++) {
        smem.prod.red[wave][0][kg * 4 + r][c] = acc0[r];
        smem.prod.red[wave][1][kg * 4 + r][c] = acc1[r];
      }
      bar();
      if (wave == 0 && lane < p.M * 4) {
        const int r_loc = lane >> 2;
        const int q8 = lane & 3;
        const int ti = q8 >> 1;
        const int h8 = q8 & 1;
        v4i pk;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int c0 = h8 * 8 + i * 2;
          const int c1 = c0 + 1;
          const float s0 = (smem.prod.red[0][ti][r_loc][c0] + smem.prod.red[1][ti][r_loc][c0]
                          + smem.prod.red[2][ti][r_loc][c0] + smem.prod.red[3][ti][r_loc][c0])
                         + (smem.prod.red[4][ti][r_loc][c0] + smem.prod.red[5][ti][r_loc][c0]
                          + smem.prod.red[6][ti][r_loc][c0] + smem.prod.red[7][ti][r_loc][c0]);
          const float s1 = (smem.prod.red[0][ti][r_loc][c1] + smem.prod.red[1][ti][r_loc][c1]
                          + smem.prod.red[2][ti][r_loc][c1] + smem.prod.red[3][ti][r_loc][c1])
                         + (smem.prod.red[4][ti][r_loc][c1] + smem.prod.red[5][ti][r_loc][c1]
                          + smem.prod.red[6][ti][r_loc][c1] + smem.prod.red[7][ti][r_loc][c1]);
          pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
        }
        const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (r_loc * H + b * 32 + q8 * 8) * 2;
        if (do_ar) {
#pragma nounroll
          for (int peer = 0; peer < p.tp; peer++) {
            const auto rp = rsrc(p.ipc[peer]);
            if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SC1);
            else __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SYS);
          }
        } else {
          __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[p.rank]), off, 0, A_SC1);
        }
      }
    } else {
      // M > 16: 2-M-tile fusion reads 10.5 MB FP8 weights ONCE per 32 rows!
      for (int m0 = 0; m0 < p.M; m0 += 32) {
        const bool has_m1 = (m0 + 16 < p.M);
        const int rc0 = (m0 + c < p.M) ? (m0 + c) : 0;
        const int rc1 = (m0 + 16 + c < p.M) ? (m0 + 16 + c) : 0;
        const int xb0 = (rc0 * O_Z + kg * 8) * 2;
        const int xb1 = (rc1 * O_Z + kg * 8) * 2;

        v4f a00 = {0.f, 0.f, 0.f, 0.f}, a01 = {0.f, 0.f, 0.f, 0.f};
        v4f a10 = {0.f, 0.f, 0.f, 0.f}, a11 = {0.f, 0.f, 0.f, 0.f};

        v4i w00 = BLD(rw0, kb0 * 2048 + lane * 16 + 0, 2);
        v4i w10 = BLD(rw1, kb0 * 2048 + lane * 16 + 0, 2);
        v4i w01 = BLD(rw0, kb0 * 2048 + lane * 16 + 1024, 2);
        v4i w11 = BLD(rw1, kb0 * 2048 + lane * 16 + 1024, 2);

#pragma nounroll
        for (int i = 0; i < NC; i++) {
          const int kb = kb0 + i;
          const v4i ws_i = BLD(rs, kb * 16, 0);
          const float s0 = __int_as_float(ws_i.x), s1 = __int_as_float(ws_i.y);
          const float s2 = __int_as_float(ws_i.z), s3 = __int_as_float(ws_i.w);

          {
            const v4i x0 = BLD(rx, xb0 + kb * 256 + 0, 0), x1 = BLD(rx, xb0 + kb * 256 + 64, 0);
            const v4s bw0 = unpack_fp8x4_bf16(w00.x), bw1 = unpack_fp8x4_bf16(w00.y);
            const v4s bw2 = unpack_fp8x4_bf16(w00.z), bw3 = unpack_fp8x4_bf16(w00.w);
            if (i + 1 < NC) w00 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 0, 2);
            const v4s cw0 = unpack_fp8x4_bf16(w10.x), cw1 = unpack_fp8x4_bf16(w10.y);
            const v4s cw2 = unpack_fp8x4_bf16(w10.z), cw3 = unpack_fp8x4_bf16(w10.w);
            if (i + 1 < NC) w10 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 0, 2);

            v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), bw0, p0, 0, 0, 0);
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), bw1, p0, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), bw2, p1, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), bw3, p1, 0, 0, 0);
#pragma unroll
            for (int r = 0; r < 4; r++) a00[r] += p0[r] * s0 + p1[r] * s1;
            p0 = {0.f, 0.f, 0.f, 0.f}; p1 = {0.f, 0.f, 0.f, 0.f};
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), cw0, p0, 0, 0, 0);
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), cw1, p0, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), cw2, p1, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), cw3, p1, 0, 0, 0);
#pragma unroll
            for (int r = 0; r < 4; r++) a01[r] += p0[r] * s0 + p1[r] * s1;

            if (has_m1) {
              const v4i y0 = BLD(rx, xb1 + kb * 256 + 0, 0), y1 = BLD(rx, xb1 + kb * 256 + 64, 0);
              p0 = {0.f, 0.f, 0.f, 0.f}; p1 = {0.f, 0.f, 0.f, 0.f};
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y0), bw0, p0, 0, 0, 0);
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y0), bw1, p0, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y1), bw2, p1, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y1), bw3, p1, 0, 0, 0);
#pragma unroll
              for (int r = 0; r < 4; r++) a10[r] += p0[r] * s0 + p1[r] * s1;
              p0 = {0.f, 0.f, 0.f, 0.f}; p1 = {0.f, 0.f, 0.f, 0.f};
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y0), cw0, p0, 0, 0, 0);
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y0), cw1, p0, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y1), cw2, p1, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y1), cw3, p1, 0, 0, 0);
#pragma unroll
              for (int r = 0; r < 4; r++) a11[r] += p0[r] * s0 + p1[r] * s1;
            }
          }
          {
            const v4i x2 = BLD(rx, xb0 + kb * 256 + 128, 0), x3 = BLD(rx, xb0 + kb * 256 + 192, 0);
            const v4s bw0 = unpack_fp8x4_bf16(w01.x), bw1 = unpack_fp8x4_bf16(w01.y);
            const v4s bw2 = unpack_fp8x4_bf16(w01.z), bw3 = unpack_fp8x4_bf16(w01.w);
            if (i + 1 < NC) w01 = BLD(rw0, (kb + 1) * 2048 + lane * 16 + 1024, 2);
            const v4s cw0 = unpack_fp8x4_bf16(w11.x), cw1 = unpack_fp8x4_bf16(w11.y);
            const v4s cw2 = unpack_fp8x4_bf16(w11.z), cw3 = unpack_fp8x4_bf16(w11.w);
            if (i + 1 < NC) w11 = BLD(rw1, (kb + 1) * 2048 + lane * 16 + 1024, 2);

            v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), bw0, p0, 0, 0, 0);
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), bw1, p0, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), bw2, p1, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), bw3, p1, 0, 0, 0);
#pragma unroll
            for (int r = 0; r < 4; r++) a00[r] += p0[r] * s2 + p1[r] * s3;
            p0 = {0.f, 0.f, 0.f, 0.f}; p1 = {0.f, 0.f, 0.f, 0.f};
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), cw0, p0, 0, 0, 0);
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), cw1, p0, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), cw2, p1, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), cw3, p1, 0, 0, 0);
#pragma unroll
            for (int r = 0; r < 4; r++) a01[r] += p0[r] * s2 + p1[r] * s3;

            if (has_m1) {
              const v4i y2 = BLD(rx, xb1 + kb * 256 + 128, 0), y3 = BLD(rx, xb1 + kb * 256 + 192, 0);
              p0 = {0.f, 0.f, 0.f, 0.f}; p1 = {0.f, 0.f, 0.f, 0.f};
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y2), bw0, p0, 0, 0, 0);
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y2), bw1, p0, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y3), bw2, p1, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y3), bw3, p1, 0, 0, 0);
#pragma unroll
              for (int r = 0; r < 4; r++) a10[r] += p0[r] * s2 + p1[r] * s3;
              p0 = {0.f, 0.f, 0.f, 0.f}; p1 = {0.f, 0.f, 0.f, 0.f};
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y2), cw0, p0, 0, 0, 0);
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y2), cw1, p0, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y3), cw2, p1, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y3), cw3, p1, 0, 0, 0);
#pragma unroll
              for (int r = 0; r < 4; r++) a11[r] += p0[r] * s2 + p1[r] * s3;
            }
          }
        }

#pragma nounroll
        for (int mt = 0; mt < 2; mt++) {
          if (mt == 1 && !has_m1) break;
          const v4f& ma0 = (mt == 0) ? a00 : a10;
          const v4f& ma1 = (mt == 0) ? a01 : a11;
          if (mt == 1) bar();
#pragma unroll
          for (int r = 0; r < 4; r++) {
            smem.prod.red[wave][0][kg * 4 + r][c] = ma0[r];
            smem.prod.red[wave][1][kg * 4 + r][c] = ma1[r];
          }
          bar();
          if (wave == 0) {
            const int m_cur = m0 + mt * 16;
            const int m_rem = min(16, p.M - m_cur);
            if (lane < m_rem * 4) {
              const int r_loc = lane >> 2, q8 = lane & 3, ti = q8 >> 1, h8 = q8 & 1;
              v4i pk;
#pragma unroll
              for (int i = 0; i < 4; i++) {
                const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
                const float s0 = (smem.prod.red[0][ti][r_loc][c0] + smem.prod.red[1][ti][r_loc][c0]
                                + smem.prod.red[2][ti][r_loc][c0] + smem.prod.red[3][ti][r_loc][c0])
                               + (smem.prod.red[4][ti][r_loc][c0] + smem.prod.red[5][ti][r_loc][c0]
                                + smem.prod.red[6][ti][r_loc][c0] + smem.prod.red[7][ti][r_loc][c0]);
                const float s1 = (smem.prod.red[0][ti][r_loc][c1] + smem.prod.red[1][ti][r_loc][c1]
                                + smem.prod.red[2][ti][r_loc][c1] + smem.prod.red[3][ti][r_loc][c1])
                               + (smem.prod.red[4][ti][r_loc][c1] + smem.prod.red[5][ti][r_loc][c1]
                                + smem.prod.red[6][ti][r_loc][c1] + smem.prod.red[7][ti][r_loc][c1]);
                pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
              }
              const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + ((m_cur + r_loc) * H + b * 32 + q8 * 8) * 2;
              if (do_ar) {
#pragma nounroll
                for (int peer = 0; peer < p.tp; peer++) {
                  const auto rp = rsrc(p.ipc[peer]);
                  if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SC1);
                  else __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SYS);
                }
              } else {
                __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[p.rank]), off, 0, A_SC1);
              }
            }
          }
        }
        if (m0 + 32 < p.M) bar();
      }
    }
    if (wave == 0) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + FLAG_OFF + b * 64;
        if (do_ar) {
#pragma nounroll
          for (int peer = 0; peer < p.tp; peer++) {
            const auto rp = rsrc(p.ipc[peer]);
            if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SC1);
            else __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SYS);
          }
        } else {
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[p.rank]), foff, 0, A_SC1);
        }
      }
    }
  } else if (DO_MIX && b < NTILE_PROD + n_mix) {
    const int split = b - NTILE_PROD;
    mhc_mix_stats_bf16_split_all_m<8>(
        p.residual, p.hc_fn_bf16, p.hc_scale, p.hc_base,
        p.part_mix, p.part_sq, p.mix_done_cnt,
        p.pre_out, p.post_out, p.comb_out,
        p.ctl + 2, epoch,
        split, p.M, p.sinkhorn_iters, p.rms_eps, p.hc_eps,
        tid, wave, lane,
        smem.mix.s_red, smem.mix.s_sq_red, smem.mix.s_is_last,
        /*compute_sinkhorn=*/false);
  } else {
    const int cid = b - NTILE_PROD - n_mix;
    if (cid < n_cons_wgs) {
  if (tid == 0) {
    smem.cons.s_epoch = epoch;
    smem.cons.s_n_cons_wgs = n_cons_wgs;
  }
  bar();
  // CRITICAL OVERLAP: poll mix_rdy FIRST so Sinkhorn runs WHILE wo_b + xGMI finish!
  if constexpr (DO_MIX) {
    if (tid == 0) {
      const unsigned ep = smem.cons.s_epoch;
      const auto r_ctl = rsrc(p.ctl + 2);
      unsigned mr = (unsigned)BLD1(r_ctl, 0, A_SC1);
      for (int spin = 0; mr != ep; spin++) {
        if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        mr = (unsigned)BLD1(r_ctl, 0, A_SC1);
      }
    }
    bar();
    asm volatile("buffer_inv sc0" ::: "memory");
  }

  for (int m_base = cid / N_CH; m_base < p.M; m_base += n_cons_rows * 2) {
    const int ch = cid % N_CH;
    const int half = tid >> 8;
    const int sub_tid = tid & 255;
    const int sub_wave = sub_tid >> 6;
    const int col = ch * CH_COLS + sub_tid * 2;
    const int m = m_base + half * n_cons_rows;
    const bool active = (m < p.M);

    if constexpr (DO_MIX) {
      if (active) {
      consumer_reduce_and_sinkhorn_row(
          p.part_mix, p.part_sq, p.hc_scale, p.hc_base, p.pre_out,
          m, p.sinkhorn_iters, p.rms_eps, p.hc_eps, sub_tid,
          /*write_pre=*/(ch == 0),
          smem.cons.s_row[half]);
      }
    }
    const unsigned ep = smem.cons.s_epoch;
    const int par_c = (int)(ep & 1u);
    const int ipc_slot_c = (int)(ep & (unsigned)IPC_SLOT_MASK);
    const int n_src = do_ar ? p.tp : 1;
    if (m_base == cid / N_CH) {
      const int tile0 = ch * CH_TILES;
      const int n_flags = n_src * CH_TILES;
      if (tid < n_flags) {
        const int si = tid / CH_TILES;
        const int tl = tile0 + (tid % CH_TILES);
        const int src = do_ar ? si : p.rank;
        const bool is_self = (src == p.rank);
        const int foff = ipc_slot_c * SLOT_BYTES + src * PEER_STRIDE + FLAG_OFF + tl * 64;
        unsigned f = is_self ? (unsigned)BLD1(rsrc(p.ipc[p.rank]), foff, A_SC1)
                             : (unsigned)BLD1(rsrc(p.ipc[p.rank]), foff, A_SYS);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          f = is_self ? (unsigned)BLD1(rsrc(p.ipc[p.rank]), foff, A_SC1)
                      : (unsigned)BLD1(rsrc(p.ipc[p.rank]), foff, A_SYS);
        }
      }
      bar(); // Single barrier covers BOTH Sinkhorn LDS writes and producer flags!
    } else if constexpr (DO_MIX) {
      bar();
    }

    float cf0 = 0.f, cf1 = 0.f;
    if (active) {
      float post_v[4], pre_v[4], comb_v[4][4];
      if constexpr (DO_MIX) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          post_v[i] = smem.cons.s_row[half][4 + i];
          pre_v[i]  = (p.pre_next != nullptr) ? p.pre_next[m * 4 + i] : smem.cons.s_row[half][i];
#pragma unroll
          for (int j = 0; j < 4; j++) comb_v[i][j] = smem.cons.s_row[half][8 + i * 4 + j];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          post_v[i] = p.post[m * 4 + i];
          pre_v[i]  = p.pre_next[m * 4 + i];
#pragma unroll
          for (int j = 0; j < 4; j++) comb_v[i][j] = p.comb[m * 16 + i * 4 + j];
        }
      }

      float y0 = 0.f, y1 = 0.f;
#pragma nounroll
      for (int si = 0; si < n_src; si++) {
        const int src = do_ar ? si : p.rank;
        const bool is_self = (src == p.rank);
        const int off0 = ipc_slot_c * SLOT_BYTES + src * PEER_STRIDE + (m * H + col) * 2;
        const uint32_t pk = is_self ? (uint32_t)BLD1(rsrc(p.ipc[p.rank]), off0, A_SC1)
                                    : (uint32_t)BLD1(rsrc(p.ipc[p.rank]), off0, A_SYS);
        y0 += bf2f(pk & 0xffffu);
        y1 += bf2f(pk >> 16);
      }
      if (do_ar) {
        y0 = bf2f(f2bf(y0));
        y1 = bf2f(f2bf(y1));
      }

      uint32_t r_pk[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        r_pk[j] = *reinterpret_cast<const uint32_t*>(p.residual + ((size_t)m * 4 + j) * H + col);
      }
      float c0 = 0.f, c1 = 0.f;
#pragma nounroll
      for (int i = 0; i < 4; i++) {
        const float pv = post_v[i];
        const float cv0 = comb_v[0][i], cv1 = comb_v[1][i], cv2 = comb_v[2][i], cv3 = comb_v[3][i];
        const float prv = pre_v[i];
        const float v0 = pv * y0
            + cv0 * bf2f(r_pk[0] & 0xffffu) + cv1 * bf2f(r_pk[1] & 0xffffu)
            + cv2 * bf2f(r_pk[2] & 0xffffu) + cv3 * bf2f(r_pk[3] & 0xffffu);
        const float v1 = pv * y1
            + cv0 * bf2f(r_pk[0] >> 16) + cv1 * bf2f(r_pk[1] >> 16)
            + cv2 * bf2f(r_pk[2] >> 16) + cv3 * bf2f(r_pk[3] >> 16);
        const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
        *reinterpret_cast<uint32_t*>(p.res_out + ((size_t)m * 4 + i) * H + col) = (b0 | (b1 << 16));
        c0 += prv * bf2f(b0);
        c1 += prv * bf2f(b1);
      }

      const uint32_t cb0 = f2bf(c0), cb1 = f2bf(c1);
      cf0 = bf2f(cb0);
      cf1 = bf2f(cb1);
      float ss = wave_sum64(cf0 * cf0 + cf1 * cf1);
      if (lane == 0) smem.cons.s_wave_ss[half][sub_wave] = ss;
    }
    bar();

    if (active) {
      const int ss_row_off = (par_c * MMAX + m) * N_CH;
      const auto r_ssb = rsrc(p.ss_buf);
      const auto r_sst = rsrc(p.ss_tag);
      if (sub_tid == 0) {
        const float ch_ss = smem.cons.s_wave_ss[half][0] + smem.cons.s_wave_ss[half][1]
                          + smem.cons.s_wave_ss[half][2] + smem.cons.s_wave_ss[half][3];
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ch_ss), r_ssb, (uint32_t)((ss_row_off + ch) * 4), 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_raw_buffer_store_b32((int)ep, r_sst, (uint32_t)((ss_row_off + ch) * 64), 0, A_SC1);
      }
      if (sub_tid < 16) {
        float val = 0.f;
        if (sub_tid < N_CH) {
          unsigned tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + sub_tid) * 64), A_SC1);
          for (int spin = 0; tag != ep; spin++) {
            if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
            asm volatile("" ::: "memory");
            if (spin >= 512) __builtin_amdgcn_s_sleep(1);
            tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + sub_tid) * 64), A_SC1);
          }
          val = __int_as_float(BLD1(r_ssb, (uint32_t)((ss_row_off + sub_tid) * 4), A_SC1));
        }
        const float tot = dpp_sum16(val);
        if (sub_tid == 0) smem.cons.s_inv_rms[half] = rsqrtf(tot / (float)H + p.eps);
      }
    }
    bar();

    if (active) {
      const float inv_rms = smem.cons.s_inv_rms[half];
      const uint32_t g_pk = *reinterpret_cast<const uint32_t*>(p.norm_weight + col);
      const uint32_t n0 = f2bf(cf0 * inv_rms * bf2f(g_pk & 0xffffu));
      const uint32_t n1 = f2bf(cf1 * inv_rms * bf2f(g_pk >> 16));
      *reinterpret_cast<uint32_t*>(p.norm_out + (size_t)m * H + col) = (n0 | (n1 << 16));

      if (p.do_quant_eo && p.xq_eo != nullptr && p.xs_eo != nullptr) {
        const int k128 = ch * 4 + sub_wave;
        const float f0 = bf2f(n0);
        const float f1 = bf2f(n1);
        float am = fmaxf(fabsf(f0), fabsf(f1));
        am = fmaxf(am, dpp_max_xor1(am));
        am = fmaxf(am, dpp_max_xor2(am));
        am = fmaxf(am, __shfl_xor(am, 4));
        am = fmaxf(am, __shfl_xor(am, 8));
        am = fmaxf(am, __shfl_xor(am, 16));
        am = fmaxf(am, __shfl_xor(am, 32));
        const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
        const float inv = fast_rcpf(sc);
        if (lane == 0) p.xs_eo[(size_t)m * NB_H128 + k128] = sc;
        const uint32_t q_pair = __builtin_amdgcn_cvt_pk_fp8_f32(f0 * inv, f1 * inv, 0, false);
        const int kb = lane >> 4;
        const int l16 = lane & 15;
        const int kg = l16 >> 2;
        const int sub = l16 & 3;
        uint32_t ev4 = (q_pair & 0xffu) << (sub * 8);
        uint32_t od4 = ((q_pair >> 8) & 0xffu) << (sub * 8);
        ev4 |= __shfl_xor(ev4, 1); ev4 |= __shfl_xor(ev4, 2);
        od4 |= __shfl_xor(od4, 1); od4 |= __shfl_xor(od4, 2);
        if (sub == 0) {
          const size_t base = ((size_t)m * NB_H128 + k128) * 32 + (kg * 4 + kb) * 2;
          p.xq_eo[base + 0] = ev4;
          p.xq_eo[base + 1] = od4;
        }
      }
    }
    if (m_base + n_cons_rows * 2 < p.M) bar();
  }
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    const unsigned tot = (unsigned)gridDim.x;
    if (__hip_atomic_fetch_add(p.ctl + 16, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == tot) {
      __builtin_amdgcn_raw_buffer_store_b32(0, rsrc(p.ctl), 16 * 4, 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(p.ctl), 0, 0, A_SC1);
    }
  }
}

// ============================================================================
// Kernel 2c: 1-LAUNCH ULTRA-FUSED ATTENTION TAIL (1 <= M <= 48)
//   Phase 1: inv_rope + wo_a (FP8 b32: SK=2 for NMT=1, m_half=0/1 zero-sk_part for NMT=2/3)
//            + 8-way cache-line-striped completion counters (8x less atomic contention!)
//            || attn_hc mix_stats + Sinkhorn (20 WGs, 0.0 us on critical path!)
//   Phase 2: wo_b (FP8 b32, 160 WGs, NMT=1/2/3 single-pass weight reuse, VGPR<=128 @ NMT<=2!)
//            || 10-chunk parallel xGMI consumer (LDS post/pre/comb + preloaded residual & norm_w!)
// Grid: max(276, 160 + n_cons_wgs) <= 280 WGs (<= 304 CUs = 100% 1-wave co-resident!), Block: 512 (8 waves!)
template <int NMT, bool IS_M1>
__global__ void __launch_bounds__(512, 2) dsv41_attn_tail_wo_a_b_mhc_kernel(AttnTailMhcNormParams p) {
  union SharedMem {
    struct {
      float red[8][2][16][16]; // 16384 B
      unsigned s_epoch;
      unsigned s_pf_ep;
    } gemm;
    struct {
      float s_red[8][2][16][16];
      float s_sq_red[8][16];
      int s_is_last;
      unsigned s_epoch;
    } mix;
  };
  __shared__ SharedMem smem;
  // Wave-aligned in-LDS z_buf ONLY allocated for IS_M1 (+4KB LDS -> 21KB total, 0B for M>=2!)
  __shared__ uint16_t s_z[IS_M1 ? O_Z : 1];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;   // 0..7
  const int lane = tid & 63;
  const int b = blockIdx.x;    // 0..279

  const int n_cons_rows = min(p.M, 12);
  const int n_cons_wgs = n_cons_rows * N_CH;
  const bool do_ar = (p.skip_ar == 0 && p.tp > 1);

  if (tid == 0) {
    smem.gemm.s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);
    smem.gemm.s_pf_ep = (unsigned)BLD1(rsrc(p.ctl), 4 * 4, A_SC1);
  }
  bar();
  const unsigned epoch = smem.gemm.s_epoch;
  const unsigned pf_ep = smem.gemm.s_pf_ep;
  const int par = (int)(pf_ep & 1u);
  const int ipc_slot = (int)(epoch & (unsigned)IPC_SLOT_MASK);
  unsigned* const bank = p.pflags + par * PF_BANK_STRIDE;
  unsigned* const obank = p.pflags + (par ^ 1) * PF_BANK_STRIDE;
  const auto r_bank = rsrc(bank);
  constexpr int PF_TAIL_ALIVE = 416; // [416..419] for WGs 276..279

  if (b >= 276 && tid == 0) {
    __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_bank, (uint32_t)((PF_TAIL_ALIVE + (b - 276)) * 4), 0, A_SC1);
  }
  // ALWAYS zero opposite bank's SK_DONE + WOA_GRP_CNT on b == 255 Wave 0 (0 bar()! safe across M=1 <-> M>=2!)
  if (b == 255 && wave == 0) {
    const auto r_ob = rsrc(obank);
    __builtin_amdgcn_raw_buffer_store_b32(0, r_ob, (uint32_t)((PF_SK_DONE + lane) * 4), 0, A_SC1);
    __builtin_amdgcn_raw_buffer_store_b32(0, r_ob, (uint32_t)((PF_SK_DONE + lane + 64) * 4), 0, A_SC1);
    if (lane < 8) __builtin_amdgcn_raw_buffer_store_b32(0, r_ob, (uint32_t)((PF_WOA_GRP_CNT + lane * 16) * 4), 0, A_SC1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_OBANK_RDY), 0, 0, A_SC1);
  }
  // ==========================================================================
  // PHASE 1 (t = 0):
  //   WGs 0..255:   inv_rope + wo_a (FP8 b32)
  //                 - IS_M1:  2-col N32 SK=4 LOOP-FREE (1 K128/wave, 0 atomics, per-WG flags!)
  //                 - !IS_M1: SK=2 (NMT=1) or 2-M-half zero-sk_part (NMT=2/3)
  //   WGs 256..275: attn_hc mix_stats + Sinkhorn (20 splits, 0.0 us on critical path!)
  // ==========================================================================
  if (b >= 256 && b < 256 + MIX_SPLITS) {
    const int split = b - 256;
    mhc_mix_stats_bf16_split_all_m<8>(
        p.residual, p.hc_fn_bf16, p.hc_scale, p.hc_base,
        p.part_mix, p.part_sq, p.mix_done_cnt,
        p.pre_out, p.post_out, p.comb_out,
        bank + PF_MIX_RDY, epoch,
        split, p.M, p.sinkhorn_iters, p.rms_eps, p.hc_eps,
        tid, wave, lane,
        smem.mix.s_red, smem.mix.s_sq_red, smem.mix.s_is_last,
        /*compute_sinkhorn=*/true);
  } else if (b < 256) {
    const int kg = lane >> 4;
    const int c  = lane & 15;
    constexpr int NKB = O_D / 128; // 32

    if constexpr (IS_M1) {
      // M == 1: 2-col N32 SK=4 LOOP-FREE (1 K128/wave -> 2x less X/inv_rope/scale traffic, ZERO atomics!)
      const int tile32 = b >> 2;      // 0..63
      const int sk     = b & 3;       // 0..3
      const int g      = tile32 >> 5; // 0..1
      const int n32    = tile32 & 31; // 0..31
      const int n16_0  = n32 * 2;
      const int kb     = sk * 8 + wave; // 0..31
      const bool do_irope = ((kb & 3) == 3);

      const auto rx  = rsrc(p.o);
      const auto rw0 = rsrc(p.wo_a_pack + ((size_t)g * 64 + (size_t)n16_0) * NKB * 2048);
      const auto rw1 = rsrc(p.wo_a_pack + ((size_t)g * 64 + (size_t)(n16_0 + 1)) * NKB * 2048);
      const auto rs  = rsrc(p.wo_a_scale + ((size_t)g * 32 + (size_t)n32) * (O_D / 32));

      const int woff = kb * 2048 + lane * 16;
      const v4i wa0 = BLD(rw0, woff + 0, 2);
      const v4i wa1 = BLD(rw0, woff + 1024, 2);
      const v4i wb0 = BLD(rw1, woff + 0, 2);
      const v4i wb1 = BLD(rw1, woff + 1024, 2);
      const v4i ws_i = BLD(rs, kb * 16, 0);
      const float s0 = __int_as_float(ws_i.x);
      const float s1 = __int_as_float(ws_i.y);
      const float s2 = __int_as_float(ws_i.z);
      const float s3 = __int_as_float(ws_i.w);

      const int xk = (g * O_D + kg * 8) * 2 + kb * 256;
      v4i x0 = BLD(rx, xk + 0, 0);
      v4i x1 = BLD(rx, xk + 64, 0);
      v4i x2 = BLD(rx, xk + 128, 0);
      v4i x3 = BLD(rx, xk + 192, 0);
      if (do_irope) {
        const int64_t pos = p.pos_i64
            ? reinterpret_cast<const int64_t*>(p.positions)[0]
            : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[0];
        const float* frow = p.freqs_real + pos * 64;
        x2 = apply_inv_rope_v4i(x2, frow, kg * 8);
        x3 = apply_inv_rope_v4i(x3, frow, 32 + kg * 8);
      }

      v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
      v4f p2 = {0.f, 0.f, 0.f, 0.f}, p3 = {0.f, 0.f, 0.f, 0.f};
      p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(wa0.x), p0, 0, 0, 0);
      p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(wa0.y), p0, 0, 0, 0);
      p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(wa0.z), p1, 0, 0, 0);
      p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(wa0.w), p1, 0, 0, 0);
      p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(wa1.x), p2, 0, 0, 0);
      p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(wa1.y), p2, 0, 0, 0);
      p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(wa1.z), p3, 0, 0, 0);
      p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(wa1.w), p3, 0, 0, 0);
      const v4f acc0 = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3;

      v4f q0 = {0.f, 0.f, 0.f, 0.f}, q1 = {0.f, 0.f, 0.f, 0.f};
      v4f q2 = {0.f, 0.f, 0.f, 0.f}, q3 = {0.f, 0.f, 0.f, 0.f};
      q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(wb0.x), q0, 0, 0, 0);
      q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(wb0.y), q0, 0, 0, 0);
      q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(wb0.z), q1, 0, 0, 0);
      q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(wb0.w), q1, 0, 0, 0);
      q2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(wb1.x), q2, 0, 0, 0);
      q2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(wb1.y), q2, 0, 0, 0);
      q3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(wb1.z), q3, 0, 0, 0);
      q3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(wb1.w), q3, 0, 0, 0);
      const v4f acc1 = q0 * s0 + q1 * s1 + q2 * s2 + q3 * s3;

      if (kg == 0) {
        smem.gemm.red[wave][0][0][c] = acc0[0];
        smem.gemm.red[wave][1][0][c] = acc1[0];
      }
      bar();
      if (wave == 0) {
        if (lane < 8) {
          const int ti = lane >> 2;
          const int c4 = (lane & 3) * 4;
          v4i outv;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float sv = (smem.gemm.red[0][ti][0][c4 + i] + smem.gemm.red[1][ti][0][c4 + i]
                      + smem.gemm.red[2][ti][0][c4 + i] + smem.gemm.red[3][ti][0][c4 + i])
                     + (smem.gemm.red[4][ti][0][c4 + i] + smem.gemm.red[5][ti][0][c4 + i]
                      + smem.gemm.red[6][ti][0][c4 + i] + smem.gemm.red[7][ti][0][c4 + i]);
            outv[i] = __float_as_int(sv);
          }
          const uint32_t off = (uint32_t)(((size_t)sk * O_Z + g * O_R + n32 * 32 + lane * 4) * 4);
          __builtin_amdgcn_raw_buffer_store_b128(outv, rsrc(p.sk_part), off, 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) {
          // Store per-WG flag at bank[0..255] (PF_SK_DONE[0..127] + PF_WOA_GRP_CNT[0..127], 0 atomics!)
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_bank, (uint32_t)(b * 4), 0, A_SC1);
        }
      }
    } else if constexpr (NMT == 1) {
      // (IS_M1 branch handled above)
      const int sk      = b & 1;
      const int tile_id = b >> 1;   // 0..127
      const int n16     = tile_id & 63;
      const int g       = tile_id >> 6;
      constexpr int NC  = 2;
      const int kb0     = (sk * 8 + wave) * NC;

      const int rc = (c < p.M) ? c : 0;
      const int64_t pos = p.pos_i64
          ? reinterpret_cast<const int64_t*>(p.positions)[rc]
          : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[rc];
      const float* freqs_row = p.freqs_real + pos * 64;

      const auto rx = rsrc(p.o);
      const auto rw = rsrc(p.wo_a_pack + ((size_t)g * 64 + (size_t)n16) * NKB * 2048);
      const auto rs = rsrc(p.wo_a_scale + ((size_t)g * 32 + (size_t)(n16 >> 1)) * (O_D / 32));
      const int x_base = ((rc * O_GROUPS + g) * O_D + kg * 8) * 2;

      v4i w0[2], w1[2], x0[2], x1[2], x2[2], x3[2], ws[2];
#pragma unroll
      for (int s = 0; s < 2; s++) {
        const int kb = kb0 + s;
        const int off = kb * 2048 + lane * 16;
        const int xk = x_base + kb * 256;
        w0[s] = BLD(rw, off + 0, 2);
        w1[s] = BLD(rw, off + 1024, 2);
        x0[s] = BLD(rx, xk + 0, 0);
        x1[s] = BLD(rx, xk + 64, 0);
        x2[s] = BLD(rx, xk + 128, 0);
        x3[s] = BLD(rx, xk + 192, 0);
        ws[s] = BLD(rs, kb * 16, 0);
      }

      v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < NC; i++) {
        const int kb = kb0 + i;
        v4i xv0 = x0[i], xv1 = x1[i], xv2 = x2[i], xv3 = x3[i];
        if ((kb & 3) == 3) {
          xv2 = apply_inv_rope_v4i(xv2, freqs_row, kg * 8);
          xv3 = apply_inv_rope_v4i(xv3, freqs_row, 32 + kg * 8);
        }
        const float s0 = __int_as_float(ws[i].x);
        const float s1 = __int_as_float(ws[i].y);
        const float s2 = __int_as_float(ws[i].z);
        const float s3 = __int_as_float(ws[i].w);

        v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
        v4f p2 = {0.f, 0.f, 0.f, 0.f}, p3 = {0.f, 0.f, 0.f, 0.f};
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv0), unpack_fp8x4_bf16(w0[i].x), p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv0), unpack_fp8x4_bf16(w0[i].y), p0, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv1), unpack_fp8x4_bf16(w0[i].z), p1, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv1), unpack_fp8x4_bf16(w0[i].w), p1, 0, 0, 0);
        p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv2), unpack_fp8x4_bf16(w1[i].x), p2, 0, 0, 0);
        p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv2), unpack_fp8x4_bf16(w1[i].y), p2, 0, 0, 0);
        p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv3), unpack_fp8x4_bf16(w1[i].z), p3, 0, 0, 0);
        p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv3), unpack_fp8x4_bf16(w1[i].w), p3, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc[r] += p0[r] * s0 + p1[r] * s1 + p2[r] * s2 + p3[r] * s3;
        }
      }

#pragma unroll
      for (int r = 0; r < 4; r++) smem.gemm.red[wave][0][kg * 4 + r][c] = acc[r];
      bar();
      if (wave == 0) {
        const auto rp = rsrc(p.sk_part);
        v4f my_v = {0.f, 0.f, 0.f, 0.f};
        if (lane < p.M * 4) {
          const int r_loc = lane >> 2;
          const int q4 = (lane & 3) * 4;
#pragma unroll
          for (int k = 0; k < 4; k++) {
            my_v[k] = (smem.gemm.red[0][0][r_loc][q4 + k] + smem.gemm.red[1][0][r_loc][q4 + k]
                     + smem.gemm.red[2][0][r_loc][q4 + k] + smem.gemm.red[3][0][r_loc][q4 + k])
                    + (smem.gemm.red[4][0][r_loc][q4 + k] + smem.gemm.red[5][0][r_loc][q4 + k]
                     + smem.gemm.red[6][0][r_loc][q4 + k] + smem.gemm.red[7][0][r_loc][q4 + k]);
          }
          const v4i pk_f = {__float_as_int(my_v[0]), __float_as_int(my_v[1]),
                            __float_as_int(my_v[2]), __float_as_int(my_v[3])};
          __builtin_amdgcn_raw_buffer_store_b128(
              pk_f, rp, (uint32_t)(((tile_id * 2 + sk) * 256 + lane * 4) * 4), 0, A_SC1);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        int is_last = 0;
        if (lane == 0) {
          unsigned prev = atomicAdd(bank + PF_SK_DONE + tile_id, 1u);
          if (prev == 1u) is_last = 1;
        }
        is_last = __builtin_amdgcn_readfirstlane(is_last);
        if (is_last) {
          if (lane < p.M * 4) {
            const v4i op = BLD(rp, (uint32_t)(((tile_id * 2 + (sk ^ 1)) * 256 + lane * 4) * 4), A_SC1);
            const float v0 = my_v[0] + __int_as_float(op.x);
            const float v1 = my_v[1] + __int_as_float(op.y);
            const float v2 = my_v[2] + __int_as_float(op.z);
            const float v3 = my_v[3] + __int_as_float(op.w);
            const v2i pk = {
                (int)(f2bf(v0) | (f2bf(v1) << 16)),
                (int)(f2bf(v2) | (f2bf(v3) << 16))
            };
            const int r_loc = lane >> 2;
            const int q4 = (lane & 3) * 4;
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rsrc(p.z_buf), (uint32_t)((r_loc * O_Z + g * O_R + n16 * 16 + q4) * 2), 0, A_SC1);
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          if (lane == 0) {
            // 8-way cache-line-striped counter (16 WGs/counter instead of 128 -> 8x less atomic contention!)
            const int grp = tile_id & 7;
            if (atomicAdd(bank + PF_WOA_GRP_CNT + grp * 16, 1u) + 1u == 16u) {
              __builtin_amdgcn_raw_buffer_store_b32(
                  (int)epoch, rsrc(bank + PF_WOA_GRP_RDY), (uint32_t)(grp * 64), 0, A_SC1);
            }
          }
        }
      }
    } else {
      // 17 <= M <= 48: 128 tiles x 2 M-halves (ZERO sk_part!)
      // NMT == 2 (17..32): 100% of WGs run fast single-M-tile 2-stage prefetch!
      // NMT == 3 (33..48): m_half=0 runs 1 M-tile (0..15), m_half=1 runs 2 M-tiles (16..47)!
      const int m_half  = b & 1;
      const int tile_id = b >> 1;   // 0..127
      const int n16     = tile_id & 63;
      const int g       = tile_id >> 6;
      constexpr int NC  = 4;
      const int kb0     = wave * NC;
      const int m_start = m_half * 16;
      const int m_end   = (m_half == 0) ? 16 : p.M;
      const bool has_m1 = (NMT == 3) && (m_start + 16 < m_end);

      const int rc0 = (m_start + c < p.M) ? (m_start + c) : 0;
      const int64_t pos0 = p.pos_i64
          ? reinterpret_cast<const int64_t*>(p.positions)[rc0]
          : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[rc0];
      const float* freqs_row0 = p.freqs_real + pos0 * 64;

      const auto rx = rsrc(p.o);
      const auto rw = rsrc(p.wo_a_pack + ((size_t)g * 64 + (size_t)n16) * NKB * 2048);
      const auto rs = rsrc(p.wo_a_scale + ((size_t)g * 32 + (size_t)(n16 >> 1)) * (O_D / 32));
      const int xb0 = ((rc0 * O_GROUPS + g) * O_D + kg * 8) * 2;

      if (!has_m1) {
        v4i w0[2], w1[2], x0[2], x1[2], x2[2], x3[2], ws[2];
#pragma unroll
        for (int s = 0; s < 2; s++) {
          const int kb = kb0 + s;
          const int off = kb * 2048 + lane * 16;
          const int xk = xb0 + kb * 256;
          w0[s] = BLD(rw, off + 0, 0);
          w1[s] = BLD(rw, off + 1024, 0);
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
          const float s0 = __int_as_float(ws[s].x);
          const float s1 = __int_as_float(ws[s].y);
          const float s2 = __int_as_float(ws[s].z);
          const float s3 = __int_as_float(ws[s].w);

          v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
          v4f p2 = {0.f, 0.f, 0.f, 0.f}, p3 = {0.f, 0.f, 0.f, 0.f};
          p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv0), unpack_fp8x4_bf16(w0[s].x), p0, 0, 0, 0);
          p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv0), unpack_fp8x4_bf16(w0[s].y), p0, 0, 0, 0);
          p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv1), unpack_fp8x4_bf16(w0[s].z), p1, 0, 0, 0);
          p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv1), unpack_fp8x4_bf16(w0[s].w), p1, 0, 0, 0);
          if (i + 2 < NC) {
            const int nxk = xb0 + (kb + 2) * 256;
            w0[s] = BLD(rw, (kb + 2) * 2048 + lane * 16, 0);
            x0[s] = BLD(rx, nxk + 0, 0);
            x1[s] = BLD(rx, nxk + 64, 0);
            ws[s] = BLD(rs, (kb + 2) * 16, 0);
          }
          p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv2), unpack_fp8x4_bf16(w1[s].x), p2, 0, 0, 0);
          p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv2), unpack_fp8x4_bf16(w1[s].y), p2, 0, 0, 0);
          p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(xv3), unpack_fp8x4_bf16(w1[s].z), p3, 0, 0, 0);
          p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(xv3), unpack_fp8x4_bf16(w1[s].w), p3, 0, 0, 0);
          if (i + 2 < NC) {
            const int nxk = xb0 + (kb + 2) * 256;
            w1[s] = BLD(rw, (kb + 2) * 2048 + 1024 + lane * 16, 0);
            x2[s] = BLD(rx, nxk + 128, 0);
            x3[s] = BLD(rx, nxk + 192, 0);
          }
#pragma unroll
          for (int r = 0; r < 4; r++) acc0[r] += p0[r] * s0 + p1[r] * s1 + p2[r] * s2 + p3[r] * s3;
        }
#pragma unroll
        for (int r = 0; r < 4; r++) smem.gemm.red[wave][0][kg * 4 + r][c] = acc0[r];
        bar();
        if (wave == 0) {
          const auto rz = rsrc(p.z_buf);
          const int m_rem0 = min(16, m_end - m_start);
          if (lane < m_rem0 * 4) {
            const int r_loc = lane >> 2;
            const int q4 = (lane & 3) * 4;
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
              v[k] = (smem.gemm.red[0][0][r_loc][q4 + k] + smem.gemm.red[1][0][r_loc][q4 + k]
                    + smem.gemm.red[2][0][r_loc][q4 + k] + smem.gemm.red[3][0][r_loc][q4 + k])
                   + (smem.gemm.red[4][0][r_loc][q4 + k] + smem.gemm.red[5][0][r_loc][q4 + k]
                    + smem.gemm.red[6][0][r_loc][q4 + k] + smem.gemm.red[7][0][r_loc][q4 + k]);
            }
            const v2i pk = {
                (int)(f2bf(v[0]) | (f2bf(v[1]) << 16)),
                (int)(f2bf(v[2]) | (f2bf(v[3]) << 16))
            };
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rz, (uint32_t)(((m_start + r_loc) * O_Z + g * O_R + n16 * 16 + q4) * 2), 0, A_SC1);
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          if (lane == 0) {
            const int grp = b & 7;
            if (atomicAdd(bank + PF_WOA_GRP_CNT + grp * 16, 1u) + 1u == 32u) {
              __builtin_amdgcn_raw_buffer_store_b32(
                  (int)epoch, rsrc(bank + PF_WOA_GRP_RDY), (uint32_t)(grp * 64), 0, A_SC1);
            }
          }
        }
      } else {
        const int rc1 = (m_start + 16 + c < p.M) ? (m_start + 16 + c) : 0;
        const int64_t pos1 = p.pos_i64
            ? reinterpret_cast<const int64_t*>(p.positions)[rc1]
            : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[rc1];
        const float* freqs_row1 = p.freqs_real + pos1 * 64;
        const int xb1 = ((rc1 * O_GROUPS + g) * O_D + kg * 8) * 2;

        v4f acc0 = {0.f, 0.f, 0.f, 0.f};
        v4f acc1 = {0.f, 0.f, 0.f, 0.f};
        v4i w0 = BLD(rw, kb0 * 2048 + lane * 16 + 0, 0);
        v4i w1 = BLD(rw, kb0 * 2048 + lane * 16 + 1024, 0);
        v4i ws_i = BLD(rs, kb0 * 16, 0);

#pragma nounroll
        for (int i = 0; i < NC; i++) {
          const int kb = kb0 + i;
          const int xk0 = xb0 + kb * 256;
          v4i x0 = BLD(rx, xk0 + 0, 0), x1 = BLD(rx, xk0 + 64, 0);
          v4i x2 = BLD(rx, xk0 + 128, 0), x3 = BLD(rx, xk0 + 192, 0);
          const float s0 = __int_as_float(ws_i.x);
          const float s1 = __int_as_float(ws_i.y);
          const float s2 = __int_as_float(ws_i.z);
          const float s3 = __int_as_float(ws_i.w);
          if (i + 1 < NC) ws_i = BLD(rs, (kb + 1) * 16, 0);

          const v4s bw0 = unpack_fp8x4_bf16(w0.x), bw1 = unpack_fp8x4_bf16(w0.y);
          const v4s bw2 = unpack_fp8x4_bf16(w0.z), bw3 = unpack_fp8x4_bf16(w0.w);
          if (i + 1 < NC) w0 = BLD(rw, (kb + 1) * 2048 + lane * 16 + 0, 0);
          const v4s cw0 = unpack_fp8x4_bf16(w1.x), cw1 = unpack_fp8x4_bf16(w1.y);
          const v4s cw2 = unpack_fp8x4_bf16(w1.z), cw3 = unpack_fp8x4_bf16(w1.w);
          if (i + 1 < NC) w1 = BLD(rw, (kb + 1) * 2048 + lane * 16 + 1024, 0);

          {
            if (i == 3) {
              x2 = apply_inv_rope_v4i(x2, freqs_row0, kg * 8);
              x3 = apply_inv_rope_v4i(x3, freqs_row0, 32 + kg * 8);
            }
            v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
            v4f p2 = {0.f, 0.f, 0.f, 0.f}, p3 = {0.f, 0.f, 0.f, 0.f};
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), bw0, p0, 0, 0, 0);
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), bw1, p0, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), bw2, p1, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), bw3, p1, 0, 0, 0);
            p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), cw0, p2, 0, 0, 0);
            p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), cw1, p2, 0, 0, 0);
            p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), cw2, p3, 0, 0, 0);
            p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), cw3, p3, 0, 0, 0);
#pragma unroll
            for (int r = 0; r < 4; r++) acc0[r] += p0[r] * s0 + p1[r] * s1 + p2[r] * s2 + p3[r] * s3;
          }
          {
            const int xk = xb1 + kb * 256;
            v4i x0 = BLD(rx, xk + 0, 0), x1 = BLD(rx, xk + 64, 0);
            v4i x2 = BLD(rx, xk + 128, 0), x3 = BLD(rx, xk + 192, 0);
            if (i == 3) {
              x2 = apply_inv_rope_v4i(x2, freqs_row1, kg * 8);
              x3 = apply_inv_rope_v4i(x3, freqs_row1, 32 + kg * 8);
            }
            v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
            v4f p2 = {0.f, 0.f, 0.f, 0.f}, p3 = {0.f, 0.f, 0.f, 0.f};
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), bw0, p0, 0, 0, 0);
            p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), bw1, p0, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), bw2, p1, 0, 0, 0);
            p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), bw3, p1, 0, 0, 0);
            p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), cw0, p2, 0, 0, 0);
            p2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), cw1, p2, 0, 0, 0);
            p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), cw2, p3, 0, 0, 0);
            p3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), cw3, p3, 0, 0, 0);
#pragma unroll
            for (int r = 0; r < 4; r++) acc1[r] += p0[r] * s0 + p1[r] * s1 + p2[r] * s2 + p3[r] * s3;
          }
        }

#pragma unroll
        for (int r = 0; r < 4; r++) {
          smem.gemm.red[wave][0][kg * 4 + r][c] = acc0[r];
          smem.gemm.red[wave][1][kg * 4 + r][c] = acc1[r];
        }
        bar();
        if (wave == 0) {
          const auto rz = rsrc(p.z_buf);
          const int m_rem0 = min(16, m_end - m_start);
          if (lane < m_rem0 * 4) {
            const int r_loc = lane >> 2;
            const int q4 = (lane & 3) * 4;
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
              v[k] = (smem.gemm.red[0][0][r_loc][q4 + k] + smem.gemm.red[1][0][r_loc][q4 + k]
                    + smem.gemm.red[2][0][r_loc][q4 + k] + smem.gemm.red[3][0][r_loc][q4 + k])
                   + (smem.gemm.red[4][0][r_loc][q4 + k] + smem.gemm.red[5][0][r_loc][q4 + k]
                    + smem.gemm.red[6][0][r_loc][q4 + k] + smem.gemm.red[7][0][r_loc][q4 + k]);
            }
            const v2i pk = {
                (int)(f2bf(v[0]) | (f2bf(v[1]) << 16)),
                (int)(f2bf(v[2]) | (f2bf(v[3]) << 16))
            };
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rz, (uint32_t)(((m_start + r_loc) * O_Z + g * O_R + n16 * 16 + q4) * 2), 0, A_SC1);
          }
          const int m_rem1 = min(16, m_end - (m_start + 16));
          if (lane < m_rem1 * 4) {
            const int r_loc = lane >> 2;
            const int q4 = (lane & 3) * 4;
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
              v[k] = (smem.gemm.red[0][1][r_loc][q4 + k] + smem.gemm.red[1][1][r_loc][q4 + k]
                    + smem.gemm.red[2][1][r_loc][q4 + k] + smem.gemm.red[3][1][r_loc][q4 + k])
                   + (smem.gemm.red[4][1][r_loc][q4 + k] + smem.gemm.red[5][1][r_loc][q4 + k]
                    + smem.gemm.red[6][1][r_loc][q4 + k] + smem.gemm.red[7][1][r_loc][q4 + k]);
            }
            const v2i pk = {
                (int)(f2bf(v[0]) | (f2bf(v[1]) << 16)),
                (int)(f2bf(v[2]) | (f2bf(v[3]) << 16))
            };
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rz, (uint32_t)(((m_start + 16 + r_loc) * O_Z + g * O_R + n16 * 16 + q4) * 2), 0, A_SC1);
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          if (lane == 0) {
            const int grp = b & 7;
            if (atomicAdd(bank + PF_WOA_GRP_CNT + grp * 16, 1u) + 1u == 32u) {
              __builtin_amdgcn_raw_buffer_store_b32(
                  (int)epoch, rsrc(bank + PF_WOA_GRP_RDY), (uint32_t)(grp * 64), 0, A_SC1);
            }
          }
        }
      }
    }
  }

  // For IS_M1: WG 160 polls all 256 per-WG WOA_DONE flags (ZERO atomics!) -> broadcasts PF_WOA_GRP_RDY[0..7]!
  if constexpr (IS_M1) {
    if (b == 160) {
      if (tid < 256) {
        unsigned f = (unsigned)BLD1(r_bank, (uint32_t)(tid * 4), A_SC1);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, (uint32_t)(tid * 4), A_SC1);
        }
      }
      bar();
      if (tid < 8) {
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(bank + PF_WOA_GRP_RDY), (uint32_t)(tid * 64), 0, A_SC1);
      }
    }
  }

  // ==========================================================================
  // PHASE 2:
  //   WGs 0..159:               wo_b (FP8 b32, single-pass!) + IS_M1 wave-aligned in-LDS s_z + xGMI push
  //   WGs 160..160+n_cons-1:    IS_M1 40-ch consumer; !IS_M1 10-ch 1-wave64 v4i zero-barrier deferred-res_out consumer!
  // ==========================================================================
  if (b < NTILE_PROD) {
    const int kg = lane >> 4;
    const int c  = lane & 15;
    constexpr int NKB = O_Z / 128;  // 16
    constexpr int NC  = NKB / 8;    // 2 K128-blocks per wave
    const auto rx  = rsrc(p.z_buf);
    const auto rw0 = rsrc(p.wo_b_pack + (size_t)(2 * b + 0) * NKB * 2048);
    const auto rw1 = rsrc(p.wo_b_pack + (size_t)(2 * b + 1) * NKB * 2048);
    const auto rs  = rsrc(p.wo_b_scale + (size_t)b * (O_Z / 32));
    const int kb0  = wave * NC;

    // Pre-issue ALL 10 wo_b weight & scale loads BEFORE spinning on wo_a ready flags!
    v4i w00   = BLD(rw0, kb0 * 2048 + lane * 16 + 0, 2);
    v4i w10   = BLD(rw1, kb0 * 2048 + lane * 16 + 0, 2);
    v4i w01   = BLD(rw0, kb0 * 2048 + lane * 16 + 1024, 2);
    v4i w11   = BLD(rw1, kb0 * 2048 + lane * 16 + 1024, 2);
    v4i w00_1 = BLD(rw0, (kb0 + 1) * 2048 + lane * 16 + 0, 2);
    v4i w10_1 = BLD(rw1, (kb0 + 1) * 2048 + lane * 16 + 0, 2);
    v4i w01_1 = BLD(rw0, (kb0 + 1) * 2048 + lane * 16 + 1024, 2);
    v4i w11_1 = BLD(rw1, (kb0 + 1) * 2048 + lane * 16 + 1024, 2);
    v4i ws_cur = BLD(rs, kb0 * 16, 0);
    v4i ws_nxt = BLD(rs, (kb0 + 1) * 16, 0);

    if constexpr (IS_M1) {
      if (tid == 0) {
        const auto r_rdy = rsrc(bank + PF_WOA_GRP_RDY);
        const uint32_t roff = (uint32_t)((b & 7) * 64);
        unsigned rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        for (int spin = 0; rv != epoch; spin++) {
          if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 32) __builtin_amdgcn_s_sleep(1);
          rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        }
      }
      bar();
      asm volatile("buffer_inv sc0" ::: "memory");
      // Wave-aligned in-LDS reduction of SK=4 partials -> s_z[wave*256 .. +255]
      const auto rp = rsrc(p.sk_part);
      const int k_idx = wave * 256 + lane * 4;
      v4f p0 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)0 * O_Z + k_idx) * 4), A_SC1));
      v4f p1 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)1 * O_Z + k_idx) * 4), A_SC1));
      v4f p2 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)2 * O_Z + k_idx) * 4), A_SC1));
      v4f p3 = __builtin_bit_cast(v4f, BLD(rp, (uint32_t)(((size_t)3 * O_Z + k_idx) * 4), A_SC1));
      v4f sv = (p0 + p1) + (p2 + p3);
      *reinterpret_cast<v2i*>(&s_z[k_idx]) = (v2i){
          (int)(f2bf(sv[0]) | (f2bf(sv[1]) << 16)),
          (int)(f2bf(sv[2]) | (f2bf(sv[3]) << 16))
      };
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      __builtin_amdgcn_wave_barrier();
    } else {
      if (tid < 8) {
        const auto r_rdy = rsrc(bank + PF_WOA_GRP_RDY);
        const uint32_t roff = (uint32_t)(tid * 64);
        unsigned rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        for (int spin = 0; rv != epoch; spin++) {
          if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 16) __builtin_amdgcn_s_sleep(1);
          rv = (unsigned)BLD1(r_rdy, roff, A_SC1);
        }
      }
      bar();
      asm volatile("buffer_inv sc0" ::: "memory");
    }

    int xb[NMT];
    v4f acc0[NMT], acc1[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int rc = (t * 16 + c < p.M) ? (t * 16 + c) : 0;
      xb[t] = (rc * O_Z + kg * 8) * 2;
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
          x0 = *reinterpret_cast<const v4i*>(&s_z[ks + 0]);
          x1 = *reinterpret_cast<const v4i*>(&s_z[ks + 32]);
          x2 = *reinterpret_cast<const v4i*>(&s_z[ks + 64]);
          x3 = *reinterpret_cast<const v4i*>(&s_z[ks + 96]);
        } else {
          const int xk = xb[0] + kb * 256;
          x0 = BLD(rx, xk + 0, 0);
          x1 = BLD(rx, xk + 64, 0);
          x2 = BLD(rx, xk + 128, 0);
          x3 = BLD(rx, xk + 192, 0);
        }
        const v4i ws_i = (i == 0) ? ws_cur : ws_nxt;
        const float s0 = __int_as_float(ws_i.x);
        const float s1 = __int_as_float(ws_i.y);
        const float s2 = __int_as_float(ws_i.z);
        const float s3 = __int_as_float(ws_i.w);

        v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
        v4f q0 = {0.f, 0.f, 0.f, 0.f}, q1 = {0.f, 0.f, 0.f, 0.f};
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(w00.x), p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(w00.y), p0, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(w00.z), p1, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(w00.w), p1, 0, 0, 0);
        if (i + 1 < NC) w00 = w00_1;

        q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(w10.x), q0, 0, 0, 0);
        q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(w10.y), q0, 0, 0, 0);
        q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(w10.z), q1, 0, 0, 0);
        q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(w10.w), q1, 0, 0, 0);
        if (i + 1 < NC) w10 = w10_1;

#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc0[0][r] += p0[r] * s0 + p1[r] * s1;
          acc1[0][r] += q0[r] * s0 + q1[r] * s1;
        }

        p0 = {0.f, 0.f, 0.f, 0.f}; p1 = {0.f, 0.f, 0.f, 0.f};
        q0 = {0.f, 0.f, 0.f, 0.f}; q1 = {0.f, 0.f, 0.f, 0.f};
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(w01.x), p0, 0, 0, 0);
        p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(w01.y), p0, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(w01.z), p1, 0, 0, 0);
        p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(w01.w), p1, 0, 0, 0);
        if (i + 1 < NC) w01 = w01_1;

        q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(w11.x), q0, 0, 0, 0);
        q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(w11.y), q0, 0, 0, 0);
        q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(w11.z), q1, 0, 0, 0);
        q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(w11.w), q1, 0, 0, 0);
        if (i + 1 < NC) w11 = w11_1;

#pragma unroll
        for (int r = 0; r < 4; r++) {
          acc0[0][r] += p0[r] * s2 + p1[r] * s3;
          acc1[0][r] += q0[r] * s2 + q1[r] * s3;
        }
      }
    } else {
      // Multi-MT (NMT = 2 or 3): issue ALL x0/x1 loads BEFORE unpacking w00/w10 so z_buf L2 loads
      // overlap 100% with HBM weights, and unpack bw/cw separately to keep VGPR <= 128 at NMT=2!
#pragma unroll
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
            if (i + 1 < NC) w00 = w00_1;
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0_a[t]), bw0, p0, 0, 0, 0);
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0_a[t]), bw1, p0, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1_a[t]), bw2, p1, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1_a[t]), bw3, p1, 0, 0, 0);
#pragma unroll
              for (int r = 0; r < 4; r++) acc0[t][r] += p0[r] * s0 + p1[r] * s1;
            }
          }
          {
            const v4s cw0 = unpack_fp8x4_bf16(w10.x), cw1 = unpack_fp8x4_bf16(w10.y);
            const v4s cw2 = unpack_fp8x4_bf16(w10.z), cw3 = unpack_fp8x4_bf16(w10.w);
            if (i + 1 < NC) w10 = w10_1;
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f q0 = {0.f, 0.f, 0.f, 0.f}, q1 = {0.f, 0.f, 0.f, 0.f};
              q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0_a[t]), cw0, q0, 0, 0, 0);
              q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0_a[t]), cw1, q0, 0, 0, 0);
              q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1_a[t]), cw2, q1, 0, 0, 0);
              q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1_a[t]), cw3, q1, 0, 0, 0);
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
            if (i + 1 < NC) w01 = w01_1;
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2_a[t]), bw0, p0, 0, 0, 0);
              p0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2_a[t]), bw1, p0, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3_a[t]), bw2, p1, 0, 0, 0);
              p1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3_a[t]), bw3, p1, 0, 0, 0);
#pragma unroll
              for (int r = 0; r < 4; r++) acc0[t][r] += p0[r] * s2 + p1[r] * s3;
            }
          }
          {
            const v4s cw0 = unpack_fp8x4_bf16(w11.x), cw1 = unpack_fp8x4_bf16(w11.y);
            const v4s cw2 = unpack_fp8x4_bf16(w11.z), cw3 = unpack_fp8x4_bf16(w11.w);
            if (i + 1 < NC) w11 = w11_1;
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f q0 = {0.f, 0.f, 0.f, 0.f}, q1 = {0.f, 0.f, 0.f, 0.f};
              q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2_a[t]), cw0, q0, 0, 0, 0);
              q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2_a[t]), cw1, q0, 0, 0, 0);
              q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3_a[t]), cw2, q1, 0, 0, 0);
              q1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3_a[t]), cw3, q1, 0, 0, 0);
#pragma unroll
              for (int r = 0; r < 4; r++) acc1[t][r] += q0[r] * s2 + q1[r] * s3;
            }
          }
        }
      }
    }

    for (int t = 0; t < NMT; t++) {
      if (t > 0) bar();
      if constexpr (IS_M1) {
        if (kg == 0) {
          smem.gemm.red[wave][0][0][c] = acc0[0][0];
          smem.gemm.red[wave][1][0][c] = acc1[0][0];
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          smem.gemm.red[wave][0][kg * 4 + r][c] = acc0[t][r];
          smem.gemm.red[wave][1][kg * 4 + r][c] = acc1[t][r];
        }
      }
      bar();
      if (wave == 0) {
        const int m_cur = t * 16;
        const int m_rem = min(16, p.M - m_cur);
        if (lane < m_rem * 4) {
          const int r_loc = lane >> 2, q8 = lane & 3, ti = q8 >> 1, h8 = q8 & 1;
          v4i pk;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int c0 = h8 * 8 + i * 2, c1 = c0 + 1;
            const float s0 = (smem.gemm.red[0][ti][r_loc][c0] + smem.gemm.red[1][ti][r_loc][c0]
                            + smem.gemm.red[2][ti][r_loc][c0] + smem.gemm.red[3][ti][r_loc][c0])
                           + (smem.gemm.red[4][ti][r_loc][c0] + smem.gemm.red[5][ti][r_loc][c0]
                            + smem.gemm.red[6][ti][r_loc][c0] + smem.gemm.red[7][ti][r_loc][c0]);
            const float s1 = (smem.gemm.red[0][ti][r_loc][c1] + smem.gemm.red[1][ti][r_loc][c1]
                            + smem.gemm.red[2][ti][r_loc][c1] + smem.gemm.red[3][ti][r_loc][c1])
                           + (smem.gemm.red[4][ti][r_loc][c1] + smem.gemm.red[5][ti][r_loc][c1]
                            + smem.gemm.red[6][ti][r_loc][c1] + smem.gemm.red[7][ti][r_loc][c1]);
            pk[i] = (int)(f2bf(s0) | (f2bf(s1) << 16));
          }
          const int off = ipc_slot * SLOT_BYTES + p.rank * PEER_STRIDE + ((m_cur + r_loc) * H + b * 32 + q8 * 8) * 2;
          if (do_ar) {
#pragma nounroll
            for (int peer = 0; peer < p.tp; peer++) {
              const auto rp = rsrc(p.ipc[peer]);
              if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SC1);
              else __builtin_amdgcn_raw_buffer_store_b128(pk, rp, off, 0, A_SYS);
            }
          } else {
            __builtin_amdgcn_raw_buffer_store_b128(pk, rsrc(p.ipc[p.rank]), off, 0, A_SC1);
          }
        }
      }
    }
    if (wave == 0) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const int foff = ipc_slot * SLOT_BYTES + p.rank * PEER_STRIDE + FLAG_OFF + b * 64;
        if (do_ar) {
#pragma nounroll
          for (int peer = 0; peer < p.tp; peer++) {
            const auto rp = rsrc(p.ipc[peer]);
            if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SC1);
            else __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SYS);
          }
        } else {
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(p.ipc[p.rank]), foff, 0, A_SC1);
        }
      }
    }
  } else if constexpr (IS_M1) {
    constexpr int N_CH40 = 40;
    constexpr int CH40_COLS = H / N_CH40;     // 128
    constexpr int CH40_TILES = CH40_COLS / 32; // 4
    const int cid = b - NTILE_PROD;
    if (cid < N_CH40) {
    if (wave == 0) {
      const int ch = cid;
      const int n_src = do_ar ? p.tp : 1;
      const unsigned ep = epoch;
      const int par_c = (int)(ep & 1u);
      const int ipc_slot_c = (int)(ep & (unsigned)IPC_SLOT_MASK);
      const int col2 = ch * CH40_COLS + lane * 2;

      const uint32_t g_pk = *reinterpret_cast<const uint32_t*>(p.norm_weight + col2);
      uint32_t r_pk[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        r_pk[j] = *reinterpret_cast<const uint32_t*>(p.residual + (size_t)j * H + col2);
      }

      if (lane == 0) {
        const auto r_mr = rsrc(bank + PF_MIX_RDY);
        unsigned mr = (unsigned)BLD1(r_mr, 0, A_SC1);
        for (int spin = 0; mr != ep; spin++) {
          if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          mr = (unsigned)BLD1(r_mr, 0, A_SC1);
        }
      }
      __builtin_amdgcn_wave_barrier();
      asm volatile("buffer_inv sc0" ::: "memory");

      const v4i pv_i = BLD(rsrc(p.post_out), 0, A_SC1);
      const v4i pr_i = BLD(rsrc(p.pre_out),  0, A_SC1);
      const float post_v[4] = {__int_as_float(pv_i.x), __int_as_float(pv_i.y), __int_as_float(pv_i.z), __int_as_float(pv_i.w)};
      const float pre_v[4]  = {__int_as_float(pr_i.x), __int_as_float(pr_i.y), __int_as_float(pr_i.z), __int_as_float(pr_i.w)};
      float comb_v[4][4];
#pragma unroll
      for (int ci = 0; ci < 4; ci++) {
        const v4i cv_i = BLD(rsrc(p.comb_out), (uint32_t)(ci * 16), A_SC1);
        comb_v[ci][0] = __int_as_float(cv_i.x); comb_v[ci][1] = __int_as_float(cv_i.y);
        comb_v[ci][2] = __int_as_float(cv_i.z); comb_v[ci][3] = __int_as_float(cv_i.w);
      }

      const auto r_ipc_self = rsrc(p.ipc[p.rank]);
      {
        const int tile0 = ch * CH40_TILES;
        const int n_flags = n_src * CH40_TILES;
        if (lane < n_flags) {
          const int si = lane >> 2;
          const int tl = tile0 + (lane & 3);
          const int src = do_ar ? si : p.rank;
          const bool is_self = (src == p.rank);
          const int foff = ipc_slot_c * SLOT_BYTES + src * PEER_STRIDE + FLAG_OFF + tl * 64;
          unsigned f = is_self ? (unsigned)BLD1(r_ipc_self, foff, A_SC1)
                               : (unsigned)BLD1(r_ipc_self, foff, A_SYS);
          for (int spin = 0; f != ep; spin++) {
            if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
            if (spin >= 64) __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            f = is_self ? (unsigned)BLD1(r_ipc_self, foff, A_SC1)
                        : (unsigned)BLD1(r_ipc_self, foff, A_SYS);
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
      asm volatile("buffer_inv sc0" ::: "memory");
      float y0 = 0.f, y1 = 0.f;
#pragma nounroll
      for (int si = 0; si < n_src; si++) {
        const int src = do_ar ? si : p.rank;
        const bool is_self = (src == p.rank);
        const int off0 = ipc_slot_c * SLOT_BYTES + src * PEER_STRIDE + col2 * 2;
        const uint32_t pk = is_self ? (uint32_t)BLD1(r_ipc_self, off0, A_SC1)
                                    : (uint32_t)BLD1(r_ipc_self, off0, A_SYS);
        y0 += bf2f(pk & 0xffffu);
        y1 += bf2f(pk >> 16);
      }
      if (do_ar) { y0 = bf2f(f2bf(y0)); y1 = bf2f(f2bf(y1)); }

      const float rf00 = bf2f(r_pk[0] & 0xffffu), rf01 = bf2f(r_pk[0] >> 16);
      const float rf10 = bf2f(r_pk[1] & 0xffffu), rf11 = bf2f(r_pk[1] >> 16);
      const float rf20 = bf2f(r_pk[2] & 0xffffu), rf21 = bf2f(r_pk[2] >> 16);
      const float rf30 = bf2f(r_pk[3] & 0xffffu), rf31 = bf2f(r_pk[3] >> 16);

      float c0 = 0.f, c1 = 0.f;
      uint32_t res_out_pk[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float pv = post_v[i], prv = pre_v[i];
        const float cv0 = comb_v[0][i], cv1 = comb_v[1][i], cv2 = comb_v[2][i], cv3 = comb_v[3][i];
        const float v0 = fmaf(pv, y0, fmaf(cv0, rf00, fmaf(cv1, rf10, fmaf(cv2, rf20, cv3 * rf30))));
        const float v1 = fmaf(pv, y1, fmaf(cv0, rf01, fmaf(cv1, rf11, fmaf(cv2, rf21, cv3 * rf31))));
        const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
        res_out_pk[i] = (b0 | (b1 << 16));
        c0 = fmaf(prv, bf2f(b0), c0);
        c1 = fmaf(prv, bf2f(b1), c1);
      }

      const float cf0 = bf2f(f2bf(c0)), cf1 = bf2f(f2bf(c1));
      const float ch_ss = wave_sum64(cf0 * cf0 + cf1 * cf1);

      // Use 40-chunk offset within existing ss_buf [2*256*10] & ss_tag [2*256*10*16] (40 <= 256*10)
      const int ss_row_off = par_c * MMAX * N_CH;
      const auto r_ssb = rsrc(p.ss_buf);
      const auto r_sst = rsrc(p.ss_tag);
      if (lane == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ch_ss), r_ssb, (uint32_t)((ss_row_off + ch) * 4), 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_raw_buffer_store_b32((int)ep, r_sst, (uint32_t)((ss_row_off + ch) * 64), 0, A_SC1);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        *reinterpret_cast<uint32_t*>(p.res_out + (size_t)i * H + col2) = res_out_pk[i];
      }

      float val = 0.f;
      if (lane < N_CH40) {
        unsigned tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + lane) * 64), A_SC1);
        for (int spin = 0; tag != ep; spin++) {
          if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + lane) * 64), A_SC1);
        }
        val = __int_as_float(BLD1(r_ssb, (uint32_t)((ss_row_off + lane) * 4), A_SC1));
      }
      const float inv_rms = rsqrtf(wave_sum64(val) / (float)H + p.eps);

      const uint32_t n0 = f2bf(cf0 * inv_rms * bf2f(g_pk & 0xffffu));
      const uint32_t n1 = f2bf(cf1 * inv_rms * bf2f(g_pk >> 16));
      *reinterpret_cast<uint32_t*>(p.norm_out + col2) = (n0 | (n1 << 16));

      if (p.do_quant_eo && p.xq_eo != nullptr && p.xs_eo != nullptr) {
        const float f0 = bf2f(n0), f1 = bf2f(n1);
        float am = fmaxf(fabsf(f0), fabsf(f1));
        am = fmaxf(am, dpp_max_xor1(am));
        am = fmaxf(am, dpp_max_xor2(am));
        am = fmaxf(am, __shfl_xor(am, 4));
        am = fmaxf(am, __shfl_xor(am, 8));
        am = fmaxf(am, __shfl_xor(am, 16));
        am = fmaxf(am, __shfl_xor(am, 32));
        const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
        const float inv = fast_rcpf(sc);
        if (lane == 0) p.xs_eo[ch] = sc;
        const uint32_t q_pair = __builtin_amdgcn_cvt_pk_fp8_f32(f0 * inv, f1 * inv, 0, false);
        const int kb = lane >> 4;
        const int l16 = lane & 15;
        const int kg = l16 >> 2;
        const int sub = l16 & 3;
        uint32_t ev4 = (q_pair & 0xffu) << (sub * 8);
        uint32_t od4 = ((q_pair >> 8) & 0xffu) << (sub * 8);
        ev4 |= __shfl_xor(ev4, 1); ev4 |= __shfl_xor(ev4, 2);
        od4 |= __shfl_xor(od4, 1); od4 |= __shfl_xor(od4, 2);
        if (sub == 0) {
          const size_t base = (size_t)ch * 32 + (kg * 4 + kb) * 2;
          p.xq_eo[base + 0] = ev4;
          p.xq_eo[base + 1] = od4;
        }
      }
    }
    }
  } else {
    const int cid = b - NTILE_PROD;
    if (cid < n_cons_wgs) {
  const int n_waves_row = (p.M + n_cons_rows - 1) / n_cons_rows; // 1..4
  const int ch = cid % N_CH;
  const int m_row0 = cid / N_CH;
  const int m = m_row0 + wave * n_cons_rows;
  const bool active = (wave < n_waves_row) && (m < p.M);

  const int n_src = do_ar ? p.tp : 1;
  const unsigned ep = epoch;
  const int par_c = (int)(ep & 1u);
  const int ipc_slot_c = (int)(ep & (unsigned)IPC_SLOT_MASK);
  const int col8 = ch * CH_COLS + lane * 8; // 8 BF16 = 16 bytes (128-bit v4i!)

  if (active) {
    const v4i g_v4 = *reinterpret_cast<const v4i*>(p.norm_weight + col8);
    v4i r_v4[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      r_v4[j] = *reinterpret_cast<const v4i*>(p.residual + ((size_t)m * 4 + j) * H + col8);
    }

    if (lane == 0) {
      const auto r_mr = rsrc(bank + PF_MIX_RDY);
      unsigned mr = (unsigned)BLD1(r_mr, 0, A_SC1);
      for (int spin = 0; mr != ep; spin++) {
        if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        mr = (unsigned)BLD1(r_mr, 0, A_SC1);
      }
    }

    const auto r_pre  = rsrc(p.pre_out);
    const auto r_post = rsrc(p.post_out);
    const auto r_comb = rsrc(p.comb_out);
    const v4i pv_i = BLD(r_post, (uint32_t)(m * 16), A_SC1);
    const v4i pr_i = BLD(r_pre,  (uint32_t)(m * 16), A_SC1);
    const float post_v[4] = {__int_as_float(pv_i.x), __int_as_float(pv_i.y), __int_as_float(pv_i.z), __int_as_float(pv_i.w)};
    const float pre_v[4]  = {__int_as_float(pr_i.x), __int_as_float(pr_i.y), __int_as_float(pr_i.z), __int_as_float(pr_i.w)};
    float comb_v[4][4];
#pragma unroll
    for (int ci = 0; ci < 4; ci++) {
      const v4i cv_i = BLD(r_comb, (uint32_t)((m * 4 + ci) * 16), A_SC1);
      comb_v[ci][0] = __int_as_float(cv_i.x);
      comb_v[ci][1] = __int_as_float(cv_i.y);
      comb_v[ci][2] = __int_as_float(cv_i.z);
      comb_v[ci][3] = __int_as_float(cv_i.w);
    }

    {
      const int tile0 = ch * CH_TILES;
      const int n_flags = n_src * CH_TILES;
      if (lane < n_flags) {
        const int si = lane >> 4;
        const int tl = tile0 + (lane & 15);
        const int src = do_ar ? si : p.rank;
        const bool is_self = (src == p.rank);
        const int foff = ipc_slot_c * SLOT_BYTES + src * PEER_STRIDE + FLAG_OFF + tl * 64;
        unsigned f = is_self ? (unsigned)BLD1(rsrc(p.ipc[p.rank]), foff, A_SC1)
                             : (unsigned)BLD1(rsrc(p.ipc[p.rank]), foff, A_SYS);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = is_self ? (unsigned)BLD1(rsrc(p.ipc[p.rank]), foff, A_SC1)
                      : (unsigned)BLD1(rsrc(p.ipc[p.rank]), foff, A_SYS);
        }
      }
    }

    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const auto r_ipc_self = rsrc(p.ipc[p.rank]);
#pragma nounroll
    for (int si = 0; si < n_src; si++) {
      const int src = do_ar ? si : p.rank;
      const bool is_self = (src == p.rank);
      const int off0 = ipc_slot_c * SLOT_BYTES + src * PEER_STRIDE + (m * H + col8) * 2;
      const v4i pk = is_self ? BLD(r_ipc_self, off0, A_SC1) : BLD(r_ipc_self, off0, A_SYS);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint32_t u = (uint32_t)pk[k];
        y[k * 2 + 0] += bf2f(u & 0xffffu);
        y[k * 2 + 1] += bf2f(u >> 16);
      }
    }
    if (do_ar) {
#pragma unroll
      for (int k = 0; k < 8; k++) y[k] = bf2f(f2bf(y[k]));
    }

    float c_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v4i res_pk[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float pv = post_v[i];
      const float cv0 = comb_v[0][i], cv1 = comb_v[1][i], cv2 = comb_v[2][i], cv3 = comb_v[3][i];
      const float prv = pre_v[i];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint32_t r0 = (uint32_t)r_v4[0][k], r1 = (uint32_t)r_v4[1][k];
        const uint32_t r2 = (uint32_t)r_v4[2][k], r3 = (uint32_t)r_v4[3][k];
        const float v0 = fmaf(pv, y[k * 2 + 0], fmaf(cv0, bf2f(r0 & 0xffffu), fmaf(cv1, bf2f(r1 & 0xffffu), fmaf(cv2, bf2f(r2 & 0xffffu), cv3 * bf2f(r3 & 0xffffu)))));
        const float v1 = fmaf(pv, y[k * 2 + 1], fmaf(cv0, bf2f(r0 >> 16),      fmaf(cv1, bf2f(r1 >> 16),      fmaf(cv2, bf2f(r2 >> 16),      cv3 * bf2f(r3 >> 16)))));
        const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
        res_pk[i][k] = (int)(b0 | (b1 << 16));
        c_acc[k * 2 + 0] = fmaf(prv, bf2f(b0), c_acc[k * 2 + 0]);
        c_acc[k * 2 + 1] = fmaf(prv, bf2f(b1), c_acc[k * 2 + 1]);
      }
    }

    float cf[8];
    float ss_loc = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      cf[k] = bf2f(f2bf(c_acc[k]));
      ss_loc = fmaf(cf[k], cf[k], ss_loc);
    }
    const float ch_ss = wave_sum64(ss_loc);

    const int ss_row_off = (par_c * MMAX + m) * N_CH;
    const auto r_ssb = rsrc(p.ss_buf);
    const auto r_sst = rsrc(p.ss_tag);
    if (lane == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ch_ss), r_ssb, (uint32_t)((ss_row_off + ch) * 4), 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __builtin_amdgcn_raw_buffer_store_b32((int)ep, r_sst, (uint32_t)((ss_row_off + ch) * 64), 0, A_SC1);
    }

    // Deferred 4x 128-bit res_out HBM stores -> 100% OVERLAPPED with ss_tag cross-chunk sync!
#pragma unroll
    for (int i = 0; i < 4; i++) {
      *reinterpret_cast<v4i*>(p.res_out + ((size_t)m * 4 + i) * H + col8) = res_pk[i];
    }

    float val = 0.f;
    if (lane < N_CH) {
      unsigned tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + lane) * 64), A_SC1);
      for (int spin = 0; tag != ep; spin++) {
        if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + lane) * 64), A_SC1);
      }
      val = __int_as_float(BLD1(r_ssb, (uint32_t)((ss_row_off + lane) * 4), A_SC1));
    }
    const float tot = dpp_sum16(val);
    const float inv_rms = __shfl(rsqrtf(tot / (float)H + p.eps), 0);

    v4i norm_pk;
    float nf[8];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t gu = (uint32_t)g_v4[k];
      const uint32_t n0 = f2bf(cf[k * 2 + 0] * inv_rms * bf2f(gu & 0xffffu));
      const uint32_t n1 = f2bf(cf[k * 2 + 1] * inv_rms * bf2f(gu >> 16));
      norm_pk[k] = (int)(n0 | (n1 << 16));
      nf[k * 2 + 0] = bf2f(n0);
      nf[k * 2 + 1] = bf2f(n1);
    }
    *reinterpret_cast<v4i*>(p.norm_out + (size_t)m * H + col8) = norm_pk;

    if (p.do_quant_eo && p.xq_eo != nullptr && p.xs_eo != nullptr) {
      const int sub_k128 = lane >> 4;
      const int l16 = lane & 15;
      const int k128 = ch * 4 + sub_k128;
      float am = fmaxf(
          fmaxf(fmaxf(fabsf(nf[0]), fabsf(nf[1])), fmaxf(fabsf(nf[2]), fabsf(nf[3]))),
          fmaxf(fmaxf(fabsf(nf[4]), fabsf(nf[5])), fmaxf(fabsf(nf[6]), fabsf(nf[7]))));
      am = fmaxf(am, dpp_max_xor1(am));
      am = fmaxf(am, dpp_max_xor2(am));
      am = fmaxf(am, __shfl_xor(am, 4));
      am = fmaxf(am, __shfl_xor(am, 8));
      const float sc = fmaxf(am, 1e-10f) * (1.f / 240.f);
      const float inv = fast_rcpf(sc);
      if (l16 == 0) p.xs_eo[(size_t)m * NB_H128 + k128] = sc;

      uint32_t ev4 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[0] * inv, nf[2] * inv, 0u, false);
      ev4 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[4] * inv, nf[6] * inv, ev4, true);
      uint32_t od4 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[1] * inv, nf[3] * inv, 0u, false);
      od4 = __builtin_amdgcn_cvt_pk_fp8_f32(nf[5] * inv, nf[7] * inv, od4, true);
      const int kb = l16 >> 2;
      const int kg = l16 & 3;
      const size_t base = ((size_t)m * NB_H128 + k128) * 32 + (kg * 4 + kb) * 2;
      *reinterpret_cast<v2i*>(p.xq_eo + base) = (v2i){(int)ev4, (int)od4};
    }
  }
    }
  }

  // Zero-wbl2 LLC last-WG barrier across all gridDim.x WGs: proves every WG has
  // read ctl[0]/ctl[4] and finished obank zeroing before advancing epochs.
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    if (__hip_atomic_fetch_add(p.ctl + 16, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)gridDim.x) {
      const auto r_obr = rsrc(bank + PF_OBANK_RDY);
      unsigned obr = (unsigned)BLD1(r_obr, 0, A_SC1);
      for (int spin = 0; obr != epoch; spin++) {
        if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        obr = (unsigned)BLD1(r_obr, 0, A_SC1);
      }
      __builtin_amdgcn_raw_buffer_store_b32(0, rsrc(p.ctl), 16 * 4, 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __builtin_amdgcn_raw_buffer_store_b32((int)(pf_ep + 1u), rsrc(p.ctl), 4 * 4, 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(p.ctl), 0, 0, A_SC1);
    }
  }
}

// Kernel 3: 1-Launch Fused xGMI TP All-Reduce + optional mHC mix_stats (20 splits)
//          + 10-chunk parallel mhc_post + mhc_combine + RMSNorm
// Grid: (n_mix + n_cons_rows * 10), Block: 256 (<= 300 WGs <= 304 CUs!)
// ============================================================================
__global__ void __launch_bounds__(256, 3) dsv41_ar_mhc_post_combine_norm_kernel(ArMhcParams p) {
  union SharedMem {
    struct {
      float s_red[4][2][16][16];
      float s_sq_red[4][16];
      int s_is_last;
      unsigned s_epoch;
    } mix;
    struct {
      float s_wave_ss[4];
      float s_inv_rms;
      float s_row[48];
      unsigned s_epoch;
    } cons;
  };
  __shared__ SharedMem smem;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;   // 0..3
  const int lane = tid & 63;
  const int b = blockIdx.x;

  const bool do_mix = (p.hc_fn_bf16 != nullptr);
  const bool do_ar = (p.skip_ar == 0 && p.tp > 1);
  const int n_mix = do_mix ? MIX_SPLITS : 0;
  const int n_cons_rows = min(p.M, 28);
  const int n_cons_wgs = n_cons_rows * N_CH;

  unsigned epoch = 0;
  int par = 0;
  int ipc_slot = 0;
  if (do_ar || do_mix || p.do_combine_norm) {
    if (tid == 0) smem.cons.s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SYS);
    bar();
    epoch = smem.cons.s_epoch;
    par = (int)(epoch & 1u);
    ipc_slot = (int)(epoch & (unsigned)IPC_SLOT_MASK);
  }
  if (b < n_mix) {
    mhc_mix_stats_bf16_split_all_m<4>(
        p.residual, p.hc_fn_bf16, p.hc_scale, p.hc_base,
        p.part_mix, p.part_sq, p.mix_done_cnt,
        p.pre_out, p.post_out, p.comb_out,
        p.ctl + 2, epoch,
        b, p.M, p.sinkhorn_iters, p.rms_eps, p.hc_eps,
        tid, wave, lane,
        smem.mix.s_red, smem.mix.s_sq_red, smem.mix.s_is_last,
        /*compute_sinkhorn=*/false);
  } else {
    const int cid = b - n_mix;
    if (cid < n_cons_wgs) {
  const int rc = cid / N_CH;
  const int ch = cid % N_CH;
  const int ch_h0 = ch * CH_COLS;
  const int col = ch_h0 + tid * 2;

  // Push ALL rows' x_partial over xGMI FIRST (in parallel with mix_stats WGs!),
  // THEN wait for peer flags AND mix_rdy simultaneously!
  if (do_ar) {
    for (int m = rc; m < p.M; m += n_cons_rows) {
      if (tid < 64) {
        const int h0 = ch_h0 + tid * 8;
        const v4i x0 = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)m * H + h0);
        const int off0 = ipc_slot * SLOT_BYTES + p.rank * PEER_STRIDE + (m * H + h0) * 2;
        for (int peer = 0; peer < p.tp; peer++) {
          const auto rp = rsrc(p.ipc[peer]);
          if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b128(x0, rp, off0, 0, A_SC1);
          else __builtin_amdgcn_raw_buffer_store_b128(x0, rp, off0, 0, A_SYS);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      const int fidx = rc * N_CH + ch;
      const int foff = ipc_slot * SLOT_BYTES + p.rank * PEER_STRIDE + FLAG_OFF + fidx * 64;
      for (int peer = 0; peer < p.tp; peer++) {
        const auto rp = rsrc(p.ipc[peer]);
        if (peer == p.rank) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SC1);
        else __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rp, foff, 0, A_SYS);
      }
    }
    if (tid < p.tp) {
      const auto r_loc = rsrc(p.ipc[p.rank]);
      const int fidx = rc * N_CH + ch;
      const int foff = ipc_slot * SLOT_BYTES + tid * PEER_STRIDE + FLAG_OFF + fidx * 64;
      unsigned f = (tid == p.rank) ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
      for (int spin = 0; f != epoch; spin++) {
        if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        f = (tid == p.rank) ? (unsigned)BLD1(r_loc, foff, A_SC1) : (unsigned)BLD1(r_loc, foff, A_SYS);
      }
    }
  }

  if (do_mix && tid == 0) {
    const auto r_ctl = rsrc(p.ctl + 2);
    unsigned mr = (unsigned)BLD1(r_ctl, 0, A_SC1);
    for (int spin = 0; mr != epoch; spin++) {
      if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      mr = (unsigned)BLD1(r_ctl, 0, A_SC1);
    }
  }
  if (do_ar || do_mix) bar();
  if (do_mix) asm volatile("buffer_inv sc0" ::: "memory");

  for (int m = rc; m < p.M; m += n_cons_rows) {
    float post_v[4], comb_v[4][4], pre_v[4] = {0.f, 0.f, 0.f, 0.f};
    if (do_mix) {
      consumer_reduce_and_sinkhorn_row(
          p.part_mix, p.part_sq, p.hc_scale, p.hc_base, p.pre_out,
          m, p.sinkhorn_iters, p.rms_eps, p.hc_eps, tid,
          /*write_pre=*/(ch == 0),
          smem.cons.s_row);
      bar();
#pragma unroll
      for (int i = 0; i < 4; i++) {
        post_v[i] = smem.cons.s_row[4 + i];
        if (p.do_combine_norm) {
          pre_v[i] = (p.pre_next != nullptr) ? p.pre_next[m * 4 + i] : smem.cons.s_row[i];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) comb_v[i][j] = smem.cons.s_row[8 + i * 4 + j];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        post_v[i] = p.post[m * 4 + i];
        if (p.do_combine_norm) pre_v[i] = p.pre_next[m * 4 + i];
#pragma unroll
        for (int j = 0; j < 4; j++) comb_v[i][j] = p.comb[m * 16 + i * 4 + j];
      }
    }

    float y0 = 0.f, y1 = 0.f;
    if (do_ar) {
      const auto r_loc = rsrc(p.ipc[p.rank]);
#pragma nounroll
      for (int src = 0; src < p.tp; src++) {
        const int off0 = ipc_slot * SLOT_BYTES + src * PEER_STRIDE + (m * H + col) * 2;
        const uint32_t pk = (src == p.rank) ? (uint32_t)BLD1(r_loc, off0, A_SC1) : (uint32_t)BLD1(r_loc, off0, A_SYS);
        y0 += bf2f(pk & 0xffffu);
        y1 += bf2f(pk >> 16);
      }
      y0 = bf2f(f2bf(y0));
      y1 = bf2f(f2bf(y1));
    } else {
      const uint32_t pk = *reinterpret_cast<const uint32_t*>(p.x_partial + (size_t)m * H + col);
      y0 = bf2f(pk & 0xffffu);
      y1 = bf2f(pk >> 16);
    }

    uint32_t r_pk[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      r_pk[j] = *reinterpret_cast<const uint32_t*>(p.residual + ((size_t)m * 4 + j) * H + col);
    }

    float c0 = 0.f, c1 = 0.f;
#pragma nounroll
    for (int i = 0; i < 4; i++) {
      const float pv = post_v[i];
      const float cv0 = comb_v[0][i], cv1 = comb_v[1][i], cv2 = comb_v[2][i], cv3 = comb_v[3][i];
      const float prv = pre_v[i];
      const float v0 = pv * y0
          + cv0 * bf2f(r_pk[0] & 0xffffu) + cv1 * bf2f(r_pk[1] & 0xffffu)
          + cv2 * bf2f(r_pk[2] & 0xffffu) + cv3 * bf2f(r_pk[3] & 0xffffu);
      const float v1 = pv * y1
          + cv0 * bf2f(r_pk[0] >> 16) + cv1 * bf2f(r_pk[1] >> 16)
          + cv2 * bf2f(r_pk[2] >> 16) + cv3 * bf2f(r_pk[3] >> 16);
      const uint32_t b0 = f2bf(v0), b1 = f2bf(v1);
      *reinterpret_cast<uint32_t*>(p.res_out + ((size_t)m * 4 + i) * H + col) = (b0 | (b1 << 16));
      if (p.do_combine_norm) {
        c0 += prv * bf2f(b0);
        c1 += prv * bf2f(b1);
      }
    }

    if (p.do_combine_norm) {
      const uint32_t cb0 = f2bf(c0), cb1 = f2bf(c1);
      const float cf0 = bf2f(cb0), cf1 = bf2f(cb1);
      float ss = wave_sum64(cf0 * cf0 + cf1 * cf1);
      if (lane == 0) smem.cons.s_wave_ss[wave] = ss;
      bar();

      const int ss_row_off = (par * MMAX + m) * N_CH;
      const auto r_ssb = rsrc(p.ss_buf);
      const auto r_sst = rsrc(p.ss_tag);
      if (tid == 0) {
        const float ch_ss = smem.cons.s_wave_ss[0] + smem.cons.s_wave_ss[1]
                          + smem.cons.s_wave_ss[2] + smem.cons.s_wave_ss[3];
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ch_ss), r_ssb, (uint32_t)((ss_row_off + ch) * 4), 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_sst, (uint32_t)((ss_row_off + ch) * 64), 0, A_SC1);
      }
      if (tid < 16) {
        float val = 0.f;
        if (tid < N_CH) {
          unsigned tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + tid) * 64), A_SC1);
          for (int spin = 0; tag != epoch; spin++) {
            if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
            asm volatile("" ::: "memory");
            if (spin >= 512) __builtin_amdgcn_s_sleep(1);
            tag = (unsigned)BLD1(r_sst, (uint32_t)((ss_row_off + tid) * 64), A_SC1);
          }
          val = __int_as_float(BLD1(r_ssb, (uint32_t)((ss_row_off + tid) * 4), A_SC1));
        }
        const float tot = dpp_sum16(val);
        if (tid == 0) smem.cons.s_inv_rms = rsqrtf(tot / (float)H + p.eps);
      }
      bar();
      const float inv_rms = smem.cons.s_inv_rms;

      const uint32_t g_pk = *reinterpret_cast<const uint32_t*>(p.norm_weight + col);
      const uint32_t n0 = f2bf(cf0 * inv_rms * bf2f(g_pk & 0xffffu));
      const uint32_t n1 = f2bf(cf1 * inv_rms * bf2f(g_pk >> 16));
      *reinterpret_cast<uint32_t*>(p.norm_out + (size_t)m * H + col) = (n0 | (n1 << 16));
    }
    if (m + n_cons_rows < p.M) bar();
  }
    }
  }
  if (do_ar || do_mix || p.do_combine_norm) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      if (__hip_atomic_fetch_add(p.ctl + 16, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)gridDim.x) {
        __builtin_amdgcn_raw_buffer_store_b32(0, rsrc(p.ctl), 16 * 4, 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_raw_buffer_store_b32((int)(epoch + 1u), rsrc(p.ctl), 0, 0, A_SC1);
      }
    }
  }
}

// ============================================================================
// Kernel 4a: Standalone Ultra-Fast BF16 MFMA mHC mix_stats + 16-Lane DPP/rcpf Sinkhorn
// Grid: (MIX_SPLITS=20,), Block: 512 (8 waves, 2 k64-blocks/wave, 2-stage prefetch!)
// ============================================================================
__global__ void __launch_bounds__(512, 2) dsv41_mhc_mix_stats_bf16_kernel(MixStatsParams p) {
  __shared__ float s_red[8][2][16][16];
  __shared__ float s_sq_red[8][16];
  __shared__ int s_is_last;
  const int tid = threadIdx.x;
  mhc_mix_stats_bf16_split_all_m<8>(
      p.residual, p.hc_fn_bf16, p.hc_scale, p.hc_base,
      p.part_mix, p.part_sq, p.done_cnt,
      p.pre_out, p.post_out, p.comb_out,
      nullptr, 0u,
      blockIdx.x, p.M, p.sinkhorn_iters, p.rms_eps, p.hc_eps,
      tid, tid >> 6, tid & 63,
      s_red, s_sq_red, s_is_last,
      /*compute_sinkhorn=*/true);
}
// ============================================================================
// Kernel 4b: FP32 Fallback Per-Row 40-Split hc_fn GEMV + 16-Lane Parallel Sinkhorn
// Grid: (MIX_SPLITS=40, M), Block: 256
// ============================================================================
__global__ void __launch_bounds__(256, 4) dsv41_mhc_mix_stats_fused_kernel(MixStatsParams p) {
  __shared__ float s_x[512];
  __shared__ float s_sq;
  __shared__ float s_mix[HC_OUT];
  __shared__ int s_is_last;

  const int split = blockIdx.x;  // 0..39
  const int m = blockIdx.y;      // 0..M-1
  const int tid = threadIdx.x;
  const int wave = tid >> 6;     // 0..3
  const int lane = tid & 63;
  const int k_start = split * 512;

  const auto r_psq = rsrc(p.part_sq);
  const auto r_pmix = rsrc(p.part_mix);

  float sq = 0.f;
  if (tid < 64) {
    const v4i v = *reinterpret_cast<const v4i*>(p.residual + (size_t)m * HC_K + k_start + tid * 8);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float f0 = bf2f((uint32_t)v[i] & 0xffffu);
      const float f1 = bf2f((uint32_t)v[i] >> 16);
      s_x[tid * 8 + i * 2 + 0] = f0;
      s_x[tid * 8 + i * 2 + 1] = f1;
      sq += f0 * f0 + f1 * f1;
    }
    sq = wave_sum64(sq);
    if (lane == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(sq), r_psq, (uint32_t)((m * MIX_SPLITS_FP32 + split) * 4), 0, A_SC1);
    }
  }
  bar();

  const int row0 = wave * 6;
  const v4f x0 = *reinterpret_cast<const v4f*>(&s_x[lane * 4]);
  const v4f x1 = *reinterpret_cast<const v4f*>(&s_x[256 + lane * 4]);
#pragma unroll
  for (int r = 0; r < 6; r++) {
    const int row = row0 + r;
    const float* w_ptr = p.hc_fn + (size_t)row * HC_K + k_start;
    const v4f w0 = *reinterpret_cast<const v4f*>(w_ptr + lane * 4);
    const v4f w1 = *reinterpret_cast<const v4f*>(w_ptr + 256 + lane * 4);
    float acc = x0[0] * w0[0] + x0[1] * w0[1] + x0[2] * w0[2] + x0[3] * w0[3]
              + x1[0] * w1[0] + x1[1] * w1[1] + x1[2] * w1[2] + x1[3] * w1[3];
    acc = wave_sum64(acc);
    if (lane == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_int(acc), r_pmix, (uint32_t)(((m * HC_OUT + row) * MIX_SPLITS_FP32 + split) * 4), 0, A_SC1);
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  if (tid == 0) {
    const unsigned prev = atomicAdd(p.done_cnt + m, 1u);
    if (prev + 1u == (unsigned)MIX_SPLITS_FP32) {
      __hip_atomic_store(p.done_cnt + m, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      s_is_last = 1;
    } else {
      s_is_last = 0;
    }
  }
  bar();
  if (!s_is_last) return;

  asm volatile("buffer_inv sc0" ::: "memory");

  if (wave == 0) {
    float sq_p = (lane < MIX_SPLITS_FP32) ? __int_as_float(BLD1(r_psq, (uint32_t)((m * MIX_SPLITS_FP32 + lane) * 4), A_SC1)) : 0.f;
    const float sq_tot = wave_sum64(sq_p);
    if (lane == 0) s_sq = rsqrtf(sq_tot / (float)HC_K + p.rms_eps);
  }
  bar();
  const float inv_rms = s_sq;

#pragma unroll
  for (int r = 0; r < 6; r++) {
    const int row = row0 + r;
    float v = (lane < MIX_SPLITS_FP32)
        ? __int_as_float(BLD1(r_pmix, (uint32_t)(((m * HC_OUT + row) * MIX_SPLITS_FP32 + lane) * 4), A_SC1))
        : 0.f;
    v = wave_sum64(v) * inv_rms;
    if (lane == 0) s_mix[row] = v;
  }
  bar();

  if (wave != 0) return;
  const float eps = p.hc_eps;
  if (lane < 4) {
    const float x_pre = s_mix[lane] * p.hc_scale[0] + p.hc_base[lane];
    p.pre_out[m * 4 + lane] = (1.f / (1.f + expf(-x_pre))) + eps;
    const float x_post = s_mix[4 + lane] * p.hc_scale[1] + p.hc_base[4 + lane];
    p.post_out[m * 4 + lane] = 2.f / (1.f + expf(-x_post));
  }
  if (lane < 16) {
    float v = s_mix[8 + lane] * p.hc_scale[2] + p.hc_base[8 + lane];
    float rmax = fmaxf(v, __shfl_xor(v, 1));
    rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
    v = expf(v - rmax);
    float rsum = v + __shfl_xor(v, 1);
    rsum += __shfl_xor(rsum, 2);
    v = (v / rsum) + eps;

    float csum = v + __shfl_xor(v, 4);
    csum += __shfl_xor(csum, 8);
    v *= (1.f / (csum + eps));

    for (int it = 1; it < p.sinkhorn_iters; it++) {
      float rs = v + __shfl_xor(v, 1);
      rs += __shfl_xor(rs, 2);
      v *= (1.f / (rs + eps));
      float cs = v + __shfl_xor(v, 4);
      cs += __shfl_xor(cs, 8);
      v *= (1.f / (cs + eps));
    }
    p.comb_out[m * 16 + lane] = v;
  }
}

}  // namespace dsv41_xgpu_o_mhc

// ============================================================================
// C exports
// ============================================================================

extern "C" {

int dsv41_xgpu_o_mhc_inv_rope_params_size() {
  return (int)sizeof(dsv41_xgpu_o_mhc::InvRopeWoAParams);
}
int dsv41_xgpu_o_mhc_inv_rope_fp8_params_size() {
  return (int)sizeof(dsv41_xgpu_o_mhc::InvRopeWoAFp8Params);
}
int dsv41_xgpu_o_mhc_wob_params_size() {
  return (int)sizeof(dsv41_xgpu_o_mhc::WoBXgpuParams);
}
int dsv41_xgpu_o_mhc_wob_mhc_norm_params_size() {
  return (int)sizeof(dsv41_xgpu_o_mhc::WoBMhcNormParams);
}
int dsv41_xgpu_o_mhc_attn_tail_mhc_norm_params_size() {
  return (int)sizeof(dsv41_xgpu_o_mhc::AttnTailMhcNormParams);
}
int dsv41_xgpu_o_mhc_ar_mhc_params_size() {
  return (int)sizeof(dsv41_xgpu_o_mhc::ArMhcParams);
}
int dsv41_xgpu_o_mhc_mix_stats_params_size() {
  return (int)sizeof(dsv41_xgpu_o_mhc::MixStatsParams);
}
size_t dsv41_xgpu_o_mhc_ipc_bytes() {
  return dsv41_xgpu_o_mhc::IPC_BYTES;
}

int dsv41_xgpu_o_mhc_set_guard(void* guard_ptr) {
  return tile_guard::set_record(guard_ptr);
}

int dsv41_xgpu_o_mhc_inv_rope_wo_a_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_xgpu_o_mhc::InvRopeWoAParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_xgpu_o_mhc::MMAX) return -1;
  if (p.M <= 16 && p.sk_part != nullptr && p.sk_done != nullptr) {
    hipLaunchKernelGGL(
        dsv41_xgpu_o_mhc::dsv41_inv_rope_wo_a_sk2_kernel,
        dim3(256), dim3(256), 0, (hipStream_t)stream_ptr, p);
  } else if (p.M > 16) {
    dim3 grid(64, dsv41_xgpu_o_mhc::O_GROUPS, (p.M + 15) / 16);
    hipLaunchKernelGGL(
        (dsv41_xgpu_o_mhc::dsv41_inv_rope_wo_a_kernel<0>),
        grid, dim3(256), 0, (hipStream_t)stream_ptr, p);
  } else {
    dim3 grid(64, dsv41_xgpu_o_mhc::O_GROUPS, 1);
    hipLaunchKernelGGL(
        (dsv41_xgpu_o_mhc::dsv41_inv_rope_wo_a_kernel<2>),
        grid, dim3(256), 0, (hipStream_t)stream_ptr, p);
  }
  return (int)hipGetLastError();
}

int dsv41_xgpu_o_mhc_inv_rope_wo_a_fp8_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_xgpu_o_mhc::InvRopeWoAFp8Params*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_xgpu_o_mhc::MMAX) return -1;
  if (p.M <= 16 && p.sk_part != nullptr && p.sk_done != nullptr) {
    hipLaunchKernelGGL(
        dsv41_xgpu_o_mhc::dsv41_inv_rope_wo_a_fp8_sk2_kernel,
        dim3(256), dim3(256), 0, (hipStream_t)stream_ptr, p);
  } else if (p.M <= 16) {
    dim3 grid(64, dsv41_xgpu_o_mhc::O_GROUPS, 1);
    hipLaunchKernelGGL(
        (dsv41_xgpu_o_mhc::dsv41_inv_rope_wo_a_fp8_kernel<512, 2>),
        grid, dim3(512), 0, (hipStream_t)stream_ptr, p);
  } else {
    dim3 grid(64, dsv41_xgpu_o_mhc::O_GROUPS, (p.M + 15) / 16);
    hipLaunchKernelGGL(
        (dsv41_xgpu_o_mhc::dsv41_inv_rope_wo_a_fp8_kernel<256, 0>),
        grid, dim3(256), 0, (hipStream_t)stream_ptr, p);
  }
  return (int)hipGetLastError();
}

int dsv41_xgpu_o_mhc_wob_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_xgpu_o_mhc::WoBXgpuParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_xgpu_o_mhc::MMAX) return -1;
  if (p.skip_ar != 0 || p.tp <= 1) {
    dim3 grid(dsv41_xgpu_o_mhc::NTILE, (p.M + 15) / 16);
    hipLaunchKernelGGL(
        dsv41_xgpu_o_mhc::dsv41_wo_b_local_kernel,
        grid, dim3(256), 0, (hipStream_t)stream_ptr, p);
  } else {
    hipLaunchKernelGGL(
        dsv41_xgpu_o_mhc::dsv41_wo_b_xgpu_kernel,
        dim3(dsv41_xgpu_o_mhc::GRID_WOB), dim3(256), 0, (hipStream_t)stream_ptr, p);
  }
  return (int)hipGetLastError();
}

int dsv41_xgpu_o_mhc_wob_mhc_norm_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_xgpu_o_mhc::WoBMhcNormParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_xgpu_o_mhc::MMAX) return -1;
  const bool do_mix = (p.hc_fn_bf16 != nullptr);
  const int n_mix = do_mix ? dsv41_xgpu_o_mhc::MIX_SPLITS : 0;
  const int n_cons_rows = (p.M < 12) ? p.M : 12;
  const int n_cons_wgs = n_cons_rows * dsv41_xgpu_o_mhc::N_CH;
  const dim3 grid(dsv41_xgpu_o_mhc::NTILE_PROD + n_mix + n_cons_wgs);
  if (p.M <= 16) {
    if (do_mix) {
      hipLaunchKernelGGL(
          (dsv41_xgpu_o_mhc::dsv41_wo_b_xgpu_mhc_norm_kernel<false, true>),
          grid, dim3(512), 0, (hipStream_t)stream_ptr, p);
    } else {
      hipLaunchKernelGGL(
          (dsv41_xgpu_o_mhc::dsv41_wo_b_xgpu_mhc_norm_kernel<false, false>),
          grid, dim3(512), 0, (hipStream_t)stream_ptr, p);
    }
  } else {
    if (do_mix) {
      hipLaunchKernelGGL(
          (dsv41_xgpu_o_mhc::dsv41_wo_b_xgpu_mhc_norm_kernel<true, true>),
          grid, dim3(512), 0, (hipStream_t)stream_ptr, p);
    } else {
      hipLaunchKernelGGL(
          (dsv41_xgpu_o_mhc::dsv41_wo_b_xgpu_mhc_norm_kernel<true, false>),
          grid, dim3(512), 0, (hipStream_t)stream_ptr, p);
    }
  }
  return (int)hipGetLastError();
}

int dsv41_xgpu_o_mhc_attn_tail_mhc_norm_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_xgpu_o_mhc::AttnTailMhcNormParams*>(params_ptr);
  if (p.M <= 0 || p.M > 48) return -1;
  const int n_cons_rows = (p.M < 12) ? p.M : 12;
  const int grid_n = (276 > dsv41_xgpu_o_mhc::NTILE_PROD + n_cons_rows * dsv41_xgpu_o_mhc::N_CH)
                         ? 276
                         : (dsv41_xgpu_o_mhc::NTILE_PROD + n_cons_rows * dsv41_xgpu_o_mhc::N_CH);
  if (p.M == 1) {
    hipLaunchKernelGGL(
        (dsv41_xgpu_o_mhc::dsv41_attn_tail_wo_a_b_mhc_kernel<1, true>),
        dim3(grid_n), dim3(512), 0, (hipStream_t)stream_ptr, p);
  } else if (p.M <= 16) {
    hipLaunchKernelGGL(
        (dsv41_xgpu_o_mhc::dsv41_attn_tail_wo_a_b_mhc_kernel<1, false>),
        dim3(grid_n), dim3(512), 0, (hipStream_t)stream_ptr, p);
  } else if (p.M <= 32) {
    hipLaunchKernelGGL(
        (dsv41_xgpu_o_mhc::dsv41_attn_tail_wo_a_b_mhc_kernel<2, false>),
        dim3(grid_n), dim3(512), 0, (hipStream_t)stream_ptr, p);
  } else {
    hipLaunchKernelGGL(
        (dsv41_xgpu_o_mhc::dsv41_attn_tail_wo_a_b_mhc_kernel<3, false>),
        dim3(grid_n), dim3(512), 0, (hipStream_t)stream_ptr, p);
  }
  return (int)hipGetLastError();
}

int dsv41_xgpu_o_mhc_ar_mhc_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_xgpu_o_mhc::ArMhcParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_xgpu_o_mhc::MMAX) return -1;
  const int n_mix = (p.hc_fn_bf16 != nullptr) ? dsv41_xgpu_o_mhc::MIX_SPLITS : 0;
  const int n_cons_rows = (p.M < 28) ? p.M : 28;
  const int n_cons_wgs = n_cons_rows * dsv41_xgpu_o_mhc::N_CH;
  hipLaunchKernelGGL(
      dsv41_xgpu_o_mhc::dsv41_ar_mhc_post_combine_norm_kernel,
      dim3(n_mix + n_cons_wgs), dim3(256), 0, (hipStream_t)stream_ptr, p);
  return (int)hipGetLastError();
}

int dsv41_xgpu_o_mhc_mix_stats_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_xgpu_o_mhc::MixStatsParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_xgpu_o_mhc::MMAX) return -1;
  if (p.hc_fn_bf16 != nullptr) {
    hipLaunchKernelGGL(
        dsv41_xgpu_o_mhc::dsv41_mhc_mix_stats_bf16_kernel,
        dim3(dsv41_xgpu_o_mhc::MIX_SPLITS), dim3(512), 0, (hipStream_t)stream_ptr, p);
  } else {
    hipLaunchKernelGGL(
        dsv41_xgpu_o_mhc::dsv41_mhc_mix_stats_fused_kernel,
        dim3(dsv41_xgpu_o_mhc::MIX_SPLITS_FP32, p.M), dim3(256), 0, (hipStream_t)stream_ptr, p);
  }
  return (int)hipGetLastError();
}

}  // extern "C"
