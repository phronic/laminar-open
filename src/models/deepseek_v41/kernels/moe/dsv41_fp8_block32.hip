// SPDX-License-Identifier: Apache-2.0
// W8A16 (FP8 E4M3FNUZ block-32 weights -> hardware cvt_pk_f32_fp8 -> BF16 MFMA)
// General Linear + Fused wqkv_a_norm_store + Fused wq_b_rope + Shared Expert SwiGLU MLP on gfx942.
//
// Block-32 quantization: weight [N, K] float8_e4m3fnuz, scale [N/32, K/32] fp32.
// Each n16 tile (16 output rows) maps to a single scale row s_row = n16 >> 1.
// Each K=128 chunk contains 4 K=32 sub-blocks, each computed by 2x 16x16x16 BF16 MFMAs
// and scaled by s_pack[s_row, kb*4 + k32] (loaded as a single 128-bit v4f).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include "../attention/megakernel_model_spec.cuh"
#include "../attention/megakernel_tile_guard.cuh"

#ifndef FURNACE_TILE_TP
#define FURNACE_TILE_TP SPEC_TP
#endif

namespace dsv41_fp8_b32 {

constexpr int TP_MAX = FURNACE_TILE_TP;
static_assert(TP_MAX == 4 || TP_MAX == 8, "dsv41_fp8_block32 requires TP4 or TP8");
constexpr int MMAX = 256;
constexpr int SH_H = 5120;
constexpr int SH_I = 576;
constexpr int SH_I_PAD = 640;            // 5 * 128 (zero-padded [576..639])
constexpr int SH_NCH_H = SH_H / 128;     // 40
constexpr int SH_NCH_I = SH_I_PAD / 128; // 5

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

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
#define BST2(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b64((v), (r), (off), 0, (aux))
#define BST4(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b128((v), (r), (off), 0, (aux))
constexpr int A_W = 18;  // gfx942 NT + SC1 (bypass L1+L2 for streaming cold weights)
__device__ __forceinline__ void inv_l1() { asm volatile("buffer_inv sc0" ::: "memory"); }
__device__ __forceinline__ float bf2f(uint16_t h) {
  return __uint_as_float((uint32_t)h << 16);
}
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint32_t f2bf2(float a, float b) {
  return (uint32_t)f2bf(a) | ((uint32_t)f2bf(b) << 16);
}
__device__ __forceinline__ v4s s01(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s s23(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory"); }

__device__ __forceinline__ v4s unpack_fp8x4_bf16(int w) {
  const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, false);
  const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, true);
  const int p0 = (int)__builtin_amdgcn_perm(__float_as_uint(lo.y), __float_as_uint(lo.x), 0x07060302u);
  const int p1 = (int)__builtin_amdgcn_perm(__float_as_uint(hi.y), __float_as_uint(hi.x), 0x07060302u);
  return __builtin_bit_cast(v4s, (v2i){p0, p1});
}

__device__ __forceinline__ v4f mfma_bf16(v4s a, v4s b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}

__device__ __forceinline__ float wave_sum64_b32(float v) {
  v += __shfl_xor(v, 1); v += __shfl_xor(v, 2); v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8); v += __shfl_xor(v, 16); v += __shfl_xor(v, 32);
  return v;
}

struct LinearParams {
  const uint16_t* x;        // [M, K] bf16
  const uint8_t* w_pack;    // [N/16, K_pad/128, 2, 4, 16, 2, 2, 4] fp8 e4m3fnuz
  const float* s_pack;      // [N/32, K_pad/32] fp32
  uint16_t* out;            // [M, N] bf16
  float* sk_part;           // optional [SK, M, N] fp32 scratch for wide-K Split-K
  const uint16_t* norm_w;   // optional [N] bf16 RMSNorm weight fused into SK reduce (nullptr = none)
  int M;
  int N;
  int K;
  int K_pad;
  float norm_eps;
};

struct WqBRopeParams {
  const uint16_t* x;        // [M, K] bf16 (q_lora: K=1280 or 1536)
  const uint8_t* w_pack;    // [N/16, K_pad/128, 2048] fp8 (N=8192 = 16 heads * 512)
  const float* s_pack;      // [N/32, K_pad/32] fp32
  const float* freqs_real;  // [max_pos, 64] fp32 (cos, sin interleaved)
  const void* positions;    // [M] int64 or int32
  uint16_t* out;            // [M, 16, 512] bf16
  int M;
  int N;                    // 8192 (16 * 512)
  int K;                    // 1280 or 1536
  int K_pad;                // 1280 or 1536
  int pos_i64;              // 1 if positions is int64, 0 if int32
};

struct WqkvANormStoreParams {
  const uint16_t* x;          // [M, 5120] bf16
  const uint8_t* w_pack;      // [(q_lora_rank+512)/16, 40, 2048] fp8
  const float* s_pack;        // [(q_lora_rank+512)/32, 160] fp32
  const uint16_t* q_norm_w;   // [q_lora_rank] bf16
  const uint16_t* kv_norm_w;  // [512] bf16
  const float* freqs_real;    // [max_pos, 64] fp32 (cos, sin interleaved)
  const void* positions;      // [M] int64 or int32
  const int32_t* swa_loc;     // [M] int32 (negative = skip write)
  uint8_t* kv_cache;          // [num_pages, page_stride] uint8 (KVLayout.V4)
  uint16_t* q_lora_raw;       // [2 * MMAX * 2048] float32 scratch (reused for Split-K=2 partials)
  uint16_t* kv_raw;           // unused in Split-K=2 path (kept for ABI compatibility)
  uint16_t* q_lora_out;       // [M, q_lora_rank] bf16 normed output
  unsigned* done_cnt;         // unused in Split-K=2 path (kept for ABI compatibility)
  int q_lora_rank;            // 1280 (DSV4.1) or 1536
  int page_size;
  int page_stride;            // bytes per page
  int M;
  int pos_i64;
  float eps;
};

struct SharedMlpParams {
  const uint16_t* x;        // [M, 5120] bf16
  const uint8_t* w13_pack;  // [2*576/16=72, 40, 2048] fp8
  const float* s13_pack;    // [2*576/32=36, 160] fp32
  const uint8_t* w2_pack;   // [5120/16=320, 5, 2048] fp8 (zero-padded K=576->640)
  const float* s2_pack;     // [5120/32=160, 20] fp32 (zero-padded K/32=18->20)
  uint16_t* inter;          // [MMAX * 640] bf16
  uint16_t* out;            // [M, 5120] bf16
  float* partial;           // [8 * MMAX * 1152] fp32 scratch for Split-K=8 gate+up
  float swiglu_limit;       // >0 applies clamp (10.0f for DSV4.1), <=0 plain SiLU
  int M;
  int add_to_out;           // 1: out += down, 0: out = down
};

struct Bf16LmHeadParams {
  const uint16_t* x;             // [M, K] bf16
  const uint16_t* w;             // [N, K] bf16 (row-major, zero extra copy!)
  const uint16_t* w_pack_k128n;  // optional pre-swizzled K128N MFMA-native layout [K/128, N/16, 4, 64, 8] bf16
  void* out;                     // [M, N] bf16 or fp32
  int M;
  int N;                         // multiple of 64 (e.g. 32320) or 16
  int K;                         // multiple of 64 (e.g. 5120)
  int out_fp32;                  // 1: fp32 output, 0: bf16 output
};

struct FastArgmaxParams {
  const void* x;            // [M, V] fp32 or bf16
  int64_t* out;             // [M] int64
  float* part_val;          // [M, MAX_SPLITS] fp32 scratch
  int32_t* part_idx;        // [M, MAX_SPLITS] int32 scratch
  unsigned* done_cnt;       // [M] uint32 zero-initialized counter
  int M;
  int V;
  int is_bf16;              // 0: fp32, 1: bf16
  int n_splits;             // number of splits per row (<= 64)
};

struct AttnFrontFusedParams {
  const uint16_t* x;          // [M, 5120] bf16
  const uint8_t* wqkv_w;      // [(q_lora_rank+512)/16, 40, 2048] fp8
  const float* wqkv_s;        // [(q_lora_rank+512)/32, 160] fp32
  const uint16_t* q_norm_w;   // [q_lora_rank] bf16
  const uint16_t* kv_norm_w;  // [512] bf16
  const uint8_t* wqb_w;       // [8192/16, q_lora_rank/128, 2048] fp8
  const float* wqb_s;         // [8192/32, q_lora_rank/32] fp32
  const float* freqs_real;    // [max_pos, 64] fp32 (cos, sin interleaved)
  const void* positions;      // [M] int64 or int32
  const int32_t* swa_loc;     // [M] int32 (negative = skip write)
  uint8_t* kv_cache;          // [num_pages, page_stride] uint8 (KVLayout.V4)
  float* partial;             // [5, MMAX, 2048] fp32 scratch
  uint16_t* q_lora_out;       // [MMAX, 1536] bf16 normed scratch
  uint16_t* q_out;            // [M, 16, 512] bf16 final output
  unsigned* ctl;              // [64] uint32 persistent control (ctl[0] init to 1, ctl[63]=trip)
  unsigned* bank;             // [2 * 256] uint32 double-buffered flags/counters
  int q_lora_rank;            // 1280 or 1536
  int page_size;
  int page_stride;
  int M;                      // 1..48
  int pos_i64;
  float eps;
};

// 1-Launch Fused M=1 Attention Front + Sparse Attention (SWA-128 & Dual TopK-512):
// WGs 0..255 run wqkv_a + wq_b -> q_out; WG 256 polls Q_DONE; WG 257 writes KVLayout.V4;
// WGs 258..258+total_splits-1 (<= 298 <= 304 CUs!) preload ALL KV tiles into LDS IN PARALLEL!
struct AttnFrontSaM1Params {
  AttnFrontFusedParams af;
  const uint32_t* swa_k_cache;
  const int32_t* swa_indices;
  const int32_t* swa_topk_len;
  const uint32_t* extra_k_cache;
  const int32_t* extra_indices;
  const int32_t* extra_topk_len;
  const float* attn_sink;
  uint16_t* out;          // [1, 16, 512] bf16
  void* part_o;           // [16, total_splits, 512] fp16
  float* part_lse;        // [16, total_splits] fp32
  unsigned* sa_bank;      // [2 * 128] uint32 double-buffered flags for fused SA sync
  int K1;                 // 128
  int K2;                 // 0 or 512
  int page_size1;
  int page_stride_u32_1;
  int page_size2;
  int page_stride_u32_2;
  int splits1;            // 8
  int splits2;            // 0 or 32
  float sm_scale;
};

// Fused BF16 LM Head + Optional RMSNorm + In-Register Local Argmax + 8-Slot xGMI TP All-Gather
constexpr int LMH_ARGMAX_MAX_M        = 48;
constexpr int LMH_ARGMAX_IPC_PAYLOAD  = LMH_ARGMAX_MAX_M * 8;   // 384 B (48 * uint64)
constexpr int LMH_ARGMAX_IPC_FLAG_OFF = LMH_ARGMAX_IPC_PAYLOAD; // 384 B
constexpr int LMH_ARGMAX_IPC_PSTRIDE  = 512;                    // 512 B (64B-aligned)
constexpr int LMH_ARGMAX_IPC_SLOT_B   = TP_MAX * LMH_ARGMAX_IPC_PSTRIDE;
constexpr int LMH_ARGMAX_IPC_SLOTS    = 8;
constexpr int LMH_ARGMAX_IPC_MASK     = LMH_ARGMAX_IPC_SLOTS - 1;
constexpr size_t LMH_ARGMAX_IPC_BYTES = (size_t)LMH_ARGMAX_IPC_SLOTS * (size_t)LMH_ARGMAX_IPC_SLOT_B;
constexpr int LMH_ARGMAX_MAX_GRID     = 608;
constexpr int LMH_ARGMAX_M1_GRID      = 1216;
constexpr int LMH_ARGMAX_FLG_STRIDE   = 1536;
constexpr int LMH_ARGMAX_FLG_DONE     = 0;    // [0..1215]: per-WG done epoch
constexpr int LMH_ARGMAX_FLG_NRDY     = 1280; // [1280..1407]: 8 XCD-striped norm ready flags (+s*16)
constexpr int LMH_ARGMAX_FLG_NCNT     = 1440; // [1440]: norm done atomic counter
constexpr int LMH_ARGMAX_FLG_OBRDY    = 1456; // [1456]: obank zeroing complete (== ep)
constexpr int LMH_ARGMAX_FLG_M1CNT    = 1472; // [1472]: M=1 last-WG-finishes atomic counter
struct LmHeadArgmaxXgmiParams {
  uint8_t* ipc[TP_MAX];     // peer IPC buffers (LMH_ARGMAX_IPC_BYTES each)
  const uint16_t* x;        // [M, K] bf16 input (raw if norm_weight!=nullptr, else pre-normed)
  const uint16_t* norm_w;   // optional [K] bf16 RMSNorm weight (nullptr to skip norm)
  uint16_t* x_norm_buf;     // [48, K] bf16 scratch for fused RMSNorm (required if norm_w!=nullptr)
  const uint16_t* w;        // [N, K] bf16 row-major LM head weight
  const uint16_t* w_pack_k128n; // optional pre-swizzled [K/128, N/16, 4, 64, 8] bf16 (nullptr = row-major)
  float* split_part;            // [2, 48, N] fp32 scratch for k128n Split-K=2 (nullptr = unused)
  unsigned long long* best_u64; // [48] uint64 zero-init self-resetting local argmax scratch
  unsigned* done_cnt;           // [48] uint32 zero-init self-resetting atomic finish counter
  void* logits_out;         // optional [M, N] bf16 or fp32 logits output (nullptr = skip HBM write!)
  int64_t* argmax_out;      // [M] int64 global argmax token IDs
  uint64_t* part_buf;       // [2, 48, 608] uint64 per-WG encoded Cand scratch
  unsigned* flags;          // [2, 1024] uint32 double-buffered sync flags
  unsigned* ctl;            // [64] uint32: ctl[0]=epoch (init 1), ctl[63]=trip count
  int M;                    // 1..48
  int N;                    // local vocab shard size (multiple of 16)
  int K;                    // hidden dim (multiple of 128, e.g. 5120)
  int vocab_start;          // global token ID offset of this rank's vocab shard
  int out_fp32;             // 1: fp32 logits_out, 0: bf16 logits_out (if logits_out != nullptr)
  int rank;                 // 0..tp-1
  int tp;                   // 1, 4, or 8
  int skip_ar;              // 1: skip xGMI all-gather (single-GPU / TP=1)
  float eps;                // RMSNorm epsilon (e.g. 1e-6f)
};
// 1. General W8A16 block-32 FP8 Linear: [M, K] bf16 @ [N, K]^T fp8_b32 -> [M, N] bf16
// ============================================================================

// Small-N / high-parallelism path: 1 n16 tile per WG, 8 waves (512 threads), vectorized 128-bit store.
__global__ void __launch_bounds__(512, 2) dsv41_fp8_b32_linear_1c_kernel(LinearParams p) {
  const int n16 = blockIdx.x;
  const int m0 = blockIdx.y * 16;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int nch_k = p.K_pad >> 7;
  const int s_row = n16 >> 1;

  const auto r_w = rsrc(p.w_pack + (size_t)n16 * nch_k * 2048);
  const auto r_s = rsrc(p.s_pack + (size_t)s_row * (nch_k * 4));
  const auto r_x = rsrc(p.x);

  const int row_c = m0 + c;
  const int rc = (row_c < p.M) ? row_c : 0;
  const int x_row_off = rc * p.K;
  v4f acc = {0.f, 0.f, 0.f, 0.f};

  const v4i z = {0, 0, 0, 0};
  for (int kb = wave; kb < nch_k; kb += 8) {
    const int woff = kb * 2048 + lane * 16;
    const v4i w0 = BLD(r_w, woff + 0, A_W);
    const v4i w1 = BLD(r_w, woff + 1024, A_W);
    const v4f ws = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));

    const int k_base = kb * 128 + kg * 8;
    const v4i x0 = (k_base + 0  < p.K) ? BLD(r_x, (x_row_off + k_base + 0)  * 2, 0) : z;
    const v4i x1 = (k_base + 32 < p.K) ? BLD(r_x, (x_row_off + k_base + 32) * 2, 0) : z;
    const v4i x2 = (k_base + 64 < p.K) ? BLD(r_x, (x_row_off + k_base + 64) * 2, 0) : z;
    const v4i x3 = (k_base + 96 < p.K) ? BLD(r_x, (x_row_off + k_base + 96) * 2, 0) : z;

    v4f p0 = mfma_bf16(s01(x0), unpack_fp8x4_bf16(w0.x), (v4f){0.f, 0.f, 0.f, 0.f});
    p0 = mfma_bf16(s23(x0), unpack_fp8x4_bf16(w0.y), p0);
    v4f p1 = mfma_bf16(s01(x1), unpack_fp8x4_bf16(w0.z), (v4f){0.f, 0.f, 0.f, 0.f});
    p1 = mfma_bf16(s23(x1), unpack_fp8x4_bf16(w0.w), p1);
    v4f p2 = mfma_bf16(s01(x2), unpack_fp8x4_bf16(w1.x), (v4f){0.f, 0.f, 0.f, 0.f});
    p2 = mfma_bf16(s23(x2), unpack_fp8x4_bf16(w1.y), p2);
    v4f p3 = mfma_bf16(s01(x3), unpack_fp8x4_bf16(w1.z), (v4f){0.f, 0.f, 0.f, 0.f});
    p3 = mfma_bf16(s23(x3), unpack_fp8x4_bf16(w1.w), p3);

    acc += p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];
  }

  __shared__ float red[8][16][16];
#pragma unroll
  for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[r];
  bar();

  if (tid < 32) {
    const int row = tid >> 1;
    const int half = tid & 1;
    const int m = m0 + row;
    if (m < p.M) {
      float vals[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) s += red[w][row][half * 8 + i];
        vals[i] = s;
      }
      v4i pkt = {
          (int)f2bf2(vals[0], vals[1]),
          (int)f2bf2(vals[2], vals[3]),
          (int)f2bf2(vals[4], vals[5]),
          (int)f2bf2(vals[6], vals[7]),
      };
      *reinterpret_cast<v4i*>(p.out + (size_t)m * p.N + n16 * 16 + half * 8) = pkt;
    }
  }
}

// Multi-column + Multi-MT software-pipelined linear kernel:
// - Reuses weights across NMT M-tiles (up to 48 rows per WG -> 2-3x less HBM traffic at M=24/48!)
// - Reuses X across NCOLS16 n16-tiles (32 or 64 output cols per WG) with 2-stage pair prefetch!
// - Vectorized 128-bit v4i output stores!
template <int NMT, int WAVES, int NCOLS16>
__global__ void __launch_bounds__(WAVES * 64, (WAVES <= 4 && NCOLS16 == 2 && NMT == 1) ? 4 : 2) dsv41_fp8_b32_linear_nc_kernel(LinearParams p) {
  const int blk_n = blockIdx.x;
  const int n16_0 = blk_n * NCOLS16;
  const int n16_tot = p.N >> 4;
  const int mt_base = blockIdx.y * NMT;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int nch_k = p.K_pad >> 7;

  const auto r_x = rsrc(p.x);
  int x_row_off[NMT];
  v4f acc[NCOLS16][NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    const int row_c = (mt_base + t) * 16 + c;
    const int rc = (row_c < p.M) ? row_c : 0;
    x_row_off[t] = rc * p.K;
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) acc[j][t] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  __amdgpu_buffer_rsrc_t rw[NCOLS16];
  __amdgpu_buffer_rsrc_t rs[NCOLS16 / 2];
#pragma unroll
  for (int j = 0; j < NCOLS16; j++) {
    const int n16 = min(n16_0 + j, n16_tot - 1);
    rw[j] = rsrc(p.w_pack + (size_t)n16 * nch_k * 2048);
  }
#pragma unroll
  for (int pr = 0; pr < NCOLS16 / 2; pr++) {
    const int n16 = min(n16_0 + pr * 2, n16_tot - 1);
    rs[pr] = rsrc(p.s_pack + (size_t)(n16 >> 1) * (nch_k * 4));
  }

  const v4i z = {0, 0, 0, 0};
  if constexpr (NCOLS16 == 2) {
    int kb = wave;
    if (kb < nch_k) {
      const int woff0 = kb * 2048 + lane * 16;
      v4f ws_cur = __builtin_bit_cast(v4f, BLD(rs[0], kb * 16, 0));
      v4i wa0 = BLD(rw[0], woff0 + 0, A_W);
      v4i wa1 = BLD(rw[0], woff0 + 1024, A_W);
      v4i wb0 = BLD(rw[1], woff0 + 0, A_W);
      v4i wb1 = BLD(rw[1], woff0 + 1024, A_W);
#pragma unroll 1
      for (; kb < nch_k; kb += WAVES) {
        const int k_base = kb * 128 + kg * 8;
        const int kb_nxt = kb + WAVES;
        v4i xv[NMT][4];
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          xv[t][0] = (k_base + 0  < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 0)  * 2, 0) : z;
          xv[t][1] = (k_base + 32 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 32) * 2, 0) : z;
          xv[t][2] = (k_base + 64 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 64) * 2, 0) : z;
          xv[t][3] = (k_base + 96 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 96) * 2, 0) : z;
        }
        {
          const v4s b0 = unpack_fp8x4_bf16(wa0.x), b1 = unpack_fp8x4_bf16(wa0.y);
          const v4s b2 = unpack_fp8x4_bf16(wa0.z), b3 = unpack_fp8x4_bf16(wa0.w);
          const v4s b4 = unpack_fp8x4_bf16(wa1.x), b5 = unpack_fp8x4_bf16(wa1.y);
          const v4s b6 = unpack_fp8x4_bf16(wa1.z), b7 = unpack_fp8x4_bf16(wa1.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f p0 = mfma_bf16(s23(xv[t][0]), b1, mfma_bf16(s01(xv[t][0]), b0, (v4f){0.f, 0.f, 0.f, 0.f}));
            v4f p1 = mfma_bf16(s23(xv[t][1]), b3, mfma_bf16(s01(xv[t][1]), b2, (v4f){0.f, 0.f, 0.f, 0.f}));
            v4f p2 = mfma_bf16(s23(xv[t][2]), b5, mfma_bf16(s01(xv[t][2]), b4, (v4f){0.f, 0.f, 0.f, 0.f}));
            v4f p3 = mfma_bf16(s23(xv[t][3]), b7, mfma_bf16(s01(xv[t][3]), b6, (v4f){0.f, 0.f, 0.f, 0.f}));
            acc[0][t] += p0 * ws_cur[0] + p1 * ws_cur[1] + p2 * ws_cur[2] + p3 * ws_cur[3];
          }
        }
        if (kb_nxt < nch_k) {
          const int woff_n = kb_nxt * 2048 + lane * 16;
          wa0 = BLD(rw[0], woff_n + 0, A_W);
          wa1 = BLD(rw[0], woff_n + 1024, A_W);
        }
        {
          const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
          const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
          const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
          const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f p0 = mfma_bf16(s23(xv[t][0]), b1, mfma_bf16(s01(xv[t][0]), b0, (v4f){0.f, 0.f, 0.f, 0.f}));
            v4f p1 = mfma_bf16(s23(xv[t][1]), b3, mfma_bf16(s01(xv[t][1]), b2, (v4f){0.f, 0.f, 0.f, 0.f}));
            v4f p2 = mfma_bf16(s23(xv[t][2]), b5, mfma_bf16(s01(xv[t][2]), b4, (v4f){0.f, 0.f, 0.f, 0.f}));
            v4f p3 = mfma_bf16(s23(xv[t][3]), b7, mfma_bf16(s01(xv[t][3]), b6, (v4f){0.f, 0.f, 0.f, 0.f}));
            acc[1][t] += p0 * ws_cur[0] + p1 * ws_cur[1] + p2 * ws_cur[2] + p3 * ws_cur[3];
          }
        }
        if (kb_nxt < nch_k) {
          const int woff_n = kb_nxt * 2048 + lane * 16;
          ws_cur = __builtin_bit_cast(v4f, BLD(rs[0], kb_nxt * 16, 0));
          wb0 = BLD(rw[1], woff_n + 0, A_W);
          wb1 = BLD(rw[1], woff_n + 1024, A_W);
        }
      }
    }
  } else {
    for (int kb = wave; kb < nch_k; kb += WAVES) {
      const int k_base = kb * 128 + kg * 8;
      const int woff = kb * 2048 + lane * 16;

      // Prefetch pair 0 weights & scales first (overlap HBM latency with X loads)
      v4f ws_cur = __builtin_bit_cast(v4f, BLD(rs[0], kb * 16, 0));
      v4i wa0 = BLD(rw[0], woff + 0, A_W);
      v4i wa1 = BLD(rw[0], woff + 1024, A_W);
      v4i wb0 = BLD(rw[1], woff + 0, A_W);
      v4i wb1 = BLD(rw[1], woff + 1024, A_W);

      v4i xv[NMT][4];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        xv[t][0] = (k_base + 0  < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 0)  * 2, 0) : z;
        xv[t][1] = (k_base + 32 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 32) * 2, 0) : z;
        xv[t][2] = (k_base + 64 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 64) * 2, 0) : z;
        xv[t][3] = (k_base + 96 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 96) * 2, 0) : z;
      }

#pragma unroll
      for (int pr = 0; pr < NCOLS16 / 2; pr++) {
        v4f ws_nxt;
        v4i nwa0, nwa1, nwb0, nwb1;
        if (pr + 1 < NCOLS16 / 2) {
          ws_nxt = __builtin_bit_cast(v4f, BLD(rs[pr + 1], kb * 16, 0));
          nwa0 = BLD(rw[(pr + 1) * 2 + 0], woff + 0, A_W);
          nwa1 = BLD(rw[(pr + 1) * 2 + 0], woff + 1024, A_W);
          nwb0 = BLD(rw[(pr + 1) * 2 + 1], woff + 0, A_W);
          nwb1 = BLD(rw[(pr + 1) * 2 + 1], woff + 1024, A_W);
        }

        {
          const v4s b0 = unpack_fp8x4_bf16(wa0.x), b1 = unpack_fp8x4_bf16(wa0.y);
          const v4s b2 = unpack_fp8x4_bf16(wa0.z), b3 = unpack_fp8x4_bf16(wa0.w);
          const v4s b4 = unpack_fp8x4_bf16(wa1.x), b5 = unpack_fp8x4_bf16(wa1.y);
          const v4s b6 = unpack_fp8x4_bf16(wa1.z), b7 = unpack_fp8x4_bf16(wa1.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f p0 = mfma_bf16(s01(xv[t][0]), b0, (v4f){0.f, 0.f, 0.f, 0.f});
            p0 = mfma_bf16(s23(xv[t][0]), b1, p0);
            v4f p1 = mfma_bf16(s01(xv[t][1]), b2, (v4f){0.f, 0.f, 0.f, 0.f});
            p1 = mfma_bf16(s23(xv[t][1]), b3, p1);
            v4f p2 = mfma_bf16(s01(xv[t][2]), b4, (v4f){0.f, 0.f, 0.f, 0.f});
            p2 = mfma_bf16(s23(xv[t][2]), b5, p2);
            v4f p3 = mfma_bf16(s01(xv[t][3]), b6, (v4f){0.f, 0.f, 0.f, 0.f});
            p3 = mfma_bf16(s23(xv[t][3]), b7, p3);
            acc[pr * 2 + 0][t] += p0 * ws_cur[0] + p1 * ws_cur[1] + p2 * ws_cur[2] + p3 * ws_cur[3];
          }
        }
        {
          const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
          const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
          const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
          const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f p0 = mfma_bf16(s01(xv[t][0]), b0, (v4f){0.f, 0.f, 0.f, 0.f});
            p0 = mfma_bf16(s23(xv[t][0]), b1, p0);
            v4f p1 = mfma_bf16(s01(xv[t][1]), b2, (v4f){0.f, 0.f, 0.f, 0.f});
            p1 = mfma_bf16(s23(xv[t][1]), b3, p1);
            v4f p2 = mfma_bf16(s01(xv[t][2]), b4, (v4f){0.f, 0.f, 0.f, 0.f});
            p2 = mfma_bf16(s23(xv[t][2]), b5, p2);
            v4f p3 = mfma_bf16(s01(xv[t][3]), b6, (v4f){0.f, 0.f, 0.f, 0.f});
            p3 = mfma_bf16(s23(xv[t][3]), b7, p3);
            acc[pr * 2 + 1][t] += p0 * ws_cur[0] + p1 * ws_cur[1] + p2 * ws_cur[2] + p3 * ws_cur[3];
          }
        }

        if (pr + 1 < NCOLS16 / 2) {
          ws_cur = ws_nxt;
          wa0 = nwa0; wa1 = nwa1;
          wb0 = nwb0; wb1 = nwb1;
        }
      }
    }
  }

  __shared__ float red[WAVES][16][NCOLS16 * 16];
  for (int t = 0; t < NMT; t++) {
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) {
#pragma unroll
      for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][j * 16 + c] = acc[j][t][r];
    }
    bar();
    constexpr int VPR = NCOLS16 * 2;
    if (tid < 16 * VPR) {
      const int row = tid / VPR;
      const int q   = tid % VPR;
      const int m   = (mt_base + t) * 16 + row;
      const int col = n16_0 * 16 + q * 8;
      if (m < p.M && col < p.N) {
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < WAVES; w++) s += red[w][row][q * 8 + i];
          vals[i] = s;
        }
        v4i pkt = {
            (int)f2bf2(vals[0], vals[1]),
            (int)f2bf2(vals[2], vals[3]),
            (int)f2bf2(vals[4], vals[5]),
            (int)f2bf2(vals[6], vals[7]),
        };
        *reinterpret_cast<v4i*>(p.out + (size_t)m * p.N + col) = pkt;
      }
    }
    if (t + 1 < NMT) bar();
  }
}

// Wide-K Split-K=6 + 4-col BF16 MFMA kernel for wide-K linears (e.g. DSpark main_proj N=5120, K=15360):
// - 80 n64-blocks x SK=6 = 480 WGs (1.58x 304 CUs -> FULL CU saturation, vs 160 WGs = 52% idle CUs!)
// - 4x column reuse on X -> 4x less L1/L2 X traffic!
template <int NMT, int WAVES, int NCOLS16, int SK>
__global__ void __launch_bounds__(WAVES * 64, 2)
dsv41_fp8_b32_linear_sk_nc_kernel(LinearParams p) {
  const int blk_n = blockIdx.x;
  const int sk = blockIdx.y;
  const int n16_0 = blk_n * NCOLS16;
  const int n16_tot = p.N >> 4;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int nch_k = p.K_pad >> 7;
  const int k_per_sk = (nch_k + SK - 1) / SK;
  const int kb_beg = sk * k_per_sk;
  const int kb_end = min(kb_beg + k_per_sk, nch_k);

  const auto r_x = rsrc(p.x);
  int x_row_off[NMT];
  v4f acc[NCOLS16][NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    const int row_c = t * 16 + c;
    const int rc = (row_c < p.M) ? row_c : 0;
    x_row_off[t] = rc * p.K;
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) acc[j][t] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  __amdgpu_buffer_rsrc_t rw[NCOLS16];
  __amdgpu_buffer_rsrc_t rs[NCOLS16 / 2];
#pragma unroll
  for (int j = 0; j < NCOLS16; j++) {
    const int n16 = min(n16_0 + j, n16_tot - 1);
    rw[j] = rsrc(p.w_pack + (size_t)n16 * nch_k * 2048);
  }
#pragma unroll
  for (int pr = 0; pr < NCOLS16 / 2; pr++) {
    const int n16 = min(n16_0 + pr * 2, n16_tot - 1);
    rs[pr] = rsrc(p.s_pack + (size_t)(n16 >> 1) * (nch_k * 4));
  }

  const v4i z = {0, 0, 0, 0};
  int kb = kb_beg + wave;
  if (kb < kb_end) {
    v4f ws0 = __builtin_bit_cast(v4f, BLD(rs[0], kb * 16, 0));
    v4i wa0 = BLD(rw[0], kb * 2048 + lane * 16 + 0,    A_W);
    v4i wa1 = BLD(rw[0], kb * 2048 + lane * 16 + 1024, A_W);
    v4i wb0 = BLD(rw[1], kb * 2048 + lane * 16 + 0,    A_W);
    v4i wb1 = BLD(rw[1], kb * 2048 + lane * 16 + 1024, A_W);
#pragma unroll 1
    for (; kb < kb_end; kb += WAVES) {
      const int k_base = kb * 128 + kg * 8;
      const int woff = kb * 2048 + lane * 16;
      v4i xv[NMT][4];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        xv[t][0] = (k_base + 0  < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 0)  * 2, 0) : z;
        xv[t][1] = (k_base + 32 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 32) * 2, 0) : z;
        xv[t][2] = (k_base + 64 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 64) * 2, 0) : z;
        xv[t][3] = (k_base + 96 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 96) * 2, 0) : z;
      }
      const v4f ws1 = __builtin_bit_cast(v4f, BLD(rs[1], kb * 16, 0));
      const v4i wc0 = BLD(rw[2], woff + 0, A_W), wc1 = BLD(rw[2], woff + 1024, A_W);
      const v4i wd0 = BLD(rw[3], woff + 0, A_W), wd1 = BLD(rw[3], woff + 1024, A_W);
      {
        const v4s b0 = unpack_fp8x4_bf16(wa0.x), b1 = unpack_fp8x4_bf16(wa0.y);
        const v4s b2 = unpack_fp8x4_bf16(wa0.z), b3 = unpack_fp8x4_bf16(wa0.w);
        const v4s b4 = unpack_fp8x4_bf16(wa1.x), b5 = unpack_fp8x4_bf16(wa1.y);
        const v4s b6 = unpack_fp8x4_bf16(wa1.z), b7 = unpack_fp8x4_bf16(wa1.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p0 = mfma_bf16(s23(xv[t][0]), b1, mfma_bf16(s01(xv[t][0]), b0, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p1 = mfma_bf16(s23(xv[t][1]), b3, mfma_bf16(s01(xv[t][1]), b2, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p2 = mfma_bf16(s23(xv[t][2]), b5, mfma_bf16(s01(xv[t][2]), b4, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p3 = mfma_bf16(s23(xv[t][3]), b7, mfma_bf16(s01(xv[t][3]), b6, (v4f){0.f, 0.f, 0.f, 0.f}));
          acc[0][t] += p0 * ws0[0] + p1 * ws0[1] + p2 * ws0[2] + p3 * ws0[3];
        }
      }
      {
        const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
        const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
        const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
        const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p0 = mfma_bf16(s23(xv[t][0]), b1, mfma_bf16(s01(xv[t][0]), b0, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p1 = mfma_bf16(s23(xv[t][1]), b3, mfma_bf16(s01(xv[t][1]), b2, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p2 = mfma_bf16(s23(xv[t][2]), b5, mfma_bf16(s01(xv[t][2]), b4, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p3 = mfma_bf16(s23(xv[t][3]), b7, mfma_bf16(s01(xv[t][3]), b6, (v4f){0.f, 0.f, 0.f, 0.f}));
          acc[1][t] += p0 * ws0[0] + p1 * ws0[1] + p2 * ws0[2] + p3 * ws0[3];
        }
      }
      const int kbn = kb + WAVES;
      if (kbn < kb_end) {
        const int wn = kbn * 2048 + lane * 16;
        ws0 = __builtin_bit_cast(v4f, BLD(rs[0], kbn * 16, 0));
        wa0 = BLD(rw[0], wn + 0, A_W); wa1 = BLD(rw[0], wn + 1024, A_W);
        wb0 = BLD(rw[1], wn + 0, A_W); wb1 = BLD(rw[1], wn + 1024, A_W);
      }
      {
        const v4s b0 = unpack_fp8x4_bf16(wc0.x), b1 = unpack_fp8x4_bf16(wc0.y);
        const v4s b2 = unpack_fp8x4_bf16(wc0.z), b3 = unpack_fp8x4_bf16(wc0.w);
        const v4s b4 = unpack_fp8x4_bf16(wc1.x), b5 = unpack_fp8x4_bf16(wc1.y);
        const v4s b6 = unpack_fp8x4_bf16(wc1.z), b7 = unpack_fp8x4_bf16(wc1.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p0 = mfma_bf16(s23(xv[t][0]), b1, mfma_bf16(s01(xv[t][0]), b0, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p1 = mfma_bf16(s23(xv[t][1]), b3, mfma_bf16(s01(xv[t][1]), b2, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p2 = mfma_bf16(s23(xv[t][2]), b5, mfma_bf16(s01(xv[t][2]), b4, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p3 = mfma_bf16(s23(xv[t][3]), b7, mfma_bf16(s01(xv[t][3]), b6, (v4f){0.f, 0.f, 0.f, 0.f}));
          acc[2][t] += p0 * ws1[0] + p1 * ws1[1] + p2 * ws1[2] + p3 * ws1[3];
        }
      }
      {
        const v4s b0 = unpack_fp8x4_bf16(wd0.x), b1 = unpack_fp8x4_bf16(wd0.y);
        const v4s b2 = unpack_fp8x4_bf16(wd0.z), b3 = unpack_fp8x4_bf16(wd0.w);
        const v4s b4 = unpack_fp8x4_bf16(wd1.x), b5 = unpack_fp8x4_bf16(wd1.y);
        const v4s b6 = unpack_fp8x4_bf16(wd1.z), b7 = unpack_fp8x4_bf16(wd1.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          v4f p0 = mfma_bf16(s23(xv[t][0]), b1, mfma_bf16(s01(xv[t][0]), b0, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p1 = mfma_bf16(s23(xv[t][1]), b3, mfma_bf16(s01(xv[t][1]), b2, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p2 = mfma_bf16(s23(xv[t][2]), b5, mfma_bf16(s01(xv[t][2]), b4, (v4f){0.f, 0.f, 0.f, 0.f}));
          v4f p3 = mfma_bf16(s23(xv[t][3]), b7, mfma_bf16(s01(xv[t][3]), b6, (v4f){0.f, 0.f, 0.f, 0.f}));
          acc[3][t] += p0 * ws1[0] + p1 * ws1[1] + p2 * ws1[2] + p3 * ws1[3];
        }
      }
    }
  }
  __shared__ float red[WAVES][16][NCOLS16 * 16];
  float* const sk_dst = p.sk_part + (size_t)sk * (size_t)p.M * p.N;
  for (int t = 0; t < NMT; t++) {
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) {
#pragma unroll
      for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][j * 16 + c] = acc[j][t][r];
    }
    bar();
    constexpr int VPR = NCOLS16 * 4;
    if (tid < 16 * VPR) {
      const int row = tid / VPR;
      const int q   = tid % VPR;
      const int m   = t * 16 + row;
      const int col = n16_0 * 16 + q * 4;
      if (m < p.M && col < p.N) {
        v4f ov;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < WAVES; w++) s += red[w][row][q * 4 + i];
          ov[i] = s;
        }
        *reinterpret_cast<v4f*>(sk_dst + (size_t)m * p.N + col) = ov;
      }
    }
    if (t + 1 < NMT) bar();
  }
}

template <int SK>
__global__ void __launch_bounds__(256, 4)
dsv41_fp8_b32_linear_sk_reduce_kernel(LinearParams p) {
  const int blk_n = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int col = blk_n * 2048 + tid * 8;
  if (m >= p.M || col >= p.N) return;
  const size_t stride = (size_t)p.M * p.N;
  v4f s0 = {0.f, 0.f, 0.f, 0.f}, s1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < SK; k++) {
    const float* src = p.sk_part + (size_t)k * stride + (size_t)m * p.N + col;
    s0 += *reinterpret_cast<const v4f*>(src + 0);
    s1 += *reinterpret_cast<const v4f*>(src + 4);
  }
  *reinterpret_cast<v4i*>(p.out + (size_t)m * p.N + col) = {
      (int)f2bf2(s0[0], s0[1]), (int)f2bf2(s0[2], s0[3]),
      (int)f2bf2(s1[0], s1[1]), (int)f2bf2(s1[2], s1[3]),
  };
}

// Fused Split-K reduce + RMSNorm for N=5120 (e.g. DSpark main_proj + main_norm):
// Eliminates separate main_norm kernel launch and intermediate [M, 5120] HBM roundtrip!
template <int SK>
__global__ void __launch_bounds__(256, 4)
dsv41_fp8_b32_linear_sk_reduce_norm5120_kernel(LinearParams p) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;  // 256 threads x 20 cols = 5120 exact!
  if (m >= p.M) return;
  const size_t stride = (size_t)p.M * 5120u;
  float vals[20];
  float ss = 0.f;
#pragma unroll
  for (int g = 0; g < 5; g++) {
    const int col = (g * 256 + tid) * 4;
    v4f s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < SK; k++) {
      s += *reinterpret_cast<const v4f*>(p.sk_part + (size_t)k * stride + (size_t)m * 5120u + col);
    }
    vals[g * 4 + 0] = bf2f(f2bf(s[0]));
    vals[g * 4 + 1] = bf2f(f2bf(s[1]));
    vals[g * 4 + 2] = bf2f(f2bf(s[2]));
    vals[g * 4 + 3] = bf2f(f2bf(s[3]));
    ss += vals[g * 4 + 0] * vals[g * 4 + 0] + vals[g * 4 + 1] * vals[g * 4 + 1]
        + vals[g * 4 + 2] * vals[g * 4 + 2] + vals[g * 4 + 3] * vals[g * 4 + 3];
  }
  ss = wave_sum64_b32(ss);
  __shared__ float ws[4];
  if ((tid & 63) == 0) ws[tid >> 6] = ss;
  bar();
  const float inv = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) * (1.f / 5120.f) + p.norm_eps);
#pragma unroll
  for (int g = 0; g < 5; g++) {
    const int col = (g * 256 + tid) * 4;
    const uint64_t wr = *reinterpret_cast<const uint64_t*>(p.norm_w + col);
    uint16_t o4[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      o4[i] = f2bf(vals[g * 4 + i] * inv * bf2f((uint16_t)((wr >> (i * 16)) & 0xFFFFu)));
    }
    *reinterpret_cast<uint64_t*>(p.out + (size_t)m * 5120u + col) = *reinterpret_cast<const uint64_t*>(o4);
  }
}

// ============================================================================
// 2. Fused W8A16 block-32 FP8 wq_b + Q RoPE tail [448..511]
// ============================================================================
// 2 n16 tiles (32 cols) per WG, 6 waves (384 threads), Multi-MT (1/2/3 M-tiles/WG).
// Since 512 = 32 n16 tiles and NoPE = tiles 0..27, RoPE = tiles 28..31 (28 is even!),
// both n16 tiles in a 32-col WG always share the same NoPE vs RoPE classification.
template <int NMT, int WAVES>
__global__ void __launch_bounds__(WAVES * 64, 2) dsv41_fp8_b32_wqb_rope_2c_kernel(WqBRopeParams p) {
  const int n32 = blockIdx.x;
  const int n16_0 = n32 * 2;
  const int mt_base = blockIdx.y * NMT;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int nch_k = p.K_pad >> 7;

  const auto r_w0 = rsrc(p.w_pack + (size_t)n16_0 * nch_k * 2048);
  const auto r_w1 = rsrc(p.w_pack + (size_t)(n16_0 + 1) * nch_k * 2048);
  const auto r_s  = rsrc(p.s_pack + (size_t)n32 * (nch_k * 4));
  const auto r_x  = rsrc(p.x);

  int x_row_off[NMT];
  v4f acc0[NMT], acc1[NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    const int row_c = (mt_base + t) * 16 + c;
    const int rc = (row_c < p.M) ? row_c : 0;
    x_row_off[t] = rc * p.K;
    acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  const v4i z = {0, 0, 0, 0};
  if (wave < nch_k) {
    int kb = wave;
    int woff = kb * 2048 + lane * 16;
    v4i wa0 = BLD(r_w0, woff + 0, 2);
    v4i wa1 = BLD(r_w0, woff + 1024, 2);
    v4i wb0 = BLD(r_w1, woff + 0, 2);
    v4i wb1 = BLD(r_w1, woff + 1024, 2);
    v4f ws  = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));

    for (; kb < nch_k; kb += WAVES) {
      const int kb_nxt = kb + WAVES;
      v4i nwa0, nwa1, nwb0, nwb1;
      v4f nws;
      if (kb_nxt < nch_k) {
        const int woff_n = kb_nxt * 2048 + lane * 16;
        nwa0 = BLD(r_w0, woff_n + 0, 2);
        nwa1 = BLD(r_w0, woff_n + 1024, 2);
        nwb0 = BLD(r_w1, woff_n + 0, 2);
        nwb1 = BLD(r_w1, woff_n + 1024, 2);
        nws  = __builtin_bit_cast(v4f, BLD(r_s, kb_nxt * 16, 0));
      }

      const int k_base = kb * 128 + kg * 8;
      v4i x0_arr[NMT], x1_arr[NMT], x2_arr[NMT], x3_arr[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        x0_arr[t] = (k_base + 0  < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 0)  * 2, 0) : z;
        x1_arr[t] = (k_base + 32 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 32) * 2, 0) : z;
        x2_arr[t] = (k_base + 64 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 64) * 2, 0) : z;
        x3_arr[t] = (k_base + 96 < p.K) ? BLD(r_x, (x_row_off[t] + k_base + 96) * 2, 0) : z;
      }

      const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
      const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
      const v4s a4 = unpack_fp8x4_bf16(wa1.x), a5 = unpack_fp8x4_bf16(wa1.y);
      const v4s a6 = unpack_fp8x4_bf16(wa1.z), a7 = unpack_fp8x4_bf16(wa1.w);
      const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
      const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
      const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
      const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);

#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const v4i x0 = x0_arr[t], x1 = x1_arr[t], x2 = x2_arr[t], x3 = x3_arr[t];
        v4f p0 = mfma_bf16(s01(x0), a0, (v4f){0.f, 0.f, 0.f, 0.f});
        p0 = mfma_bf16(s23(x0), a1, p0);
        v4f p1 = mfma_bf16(s01(x1), a2, (v4f){0.f, 0.f, 0.f, 0.f});
        p1 = mfma_bf16(s23(x1), a3, p1);
        v4f p2 = mfma_bf16(s01(x2), a4, (v4f){0.f, 0.f, 0.f, 0.f});
        p2 = mfma_bf16(s23(x2), a5, p2);
        v4f p3 = mfma_bf16(s01(x3), a6, (v4f){0.f, 0.f, 0.f, 0.f});
        p3 = mfma_bf16(s23(x3), a7, p3);
        acc0[t] += p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];

        v4f q0 = mfma_bf16(s01(x0), b0, (v4f){0.f, 0.f, 0.f, 0.f});
        q0 = mfma_bf16(s23(x0), b1, q0);
        v4f q1 = mfma_bf16(s01(x1), b2, (v4f){0.f, 0.f, 0.f, 0.f});
        q1 = mfma_bf16(s23(x1), b3, q1);
        v4f q2 = mfma_bf16(s01(x2), b4, (v4f){0.f, 0.f, 0.f, 0.f});
        q2 = mfma_bf16(s23(x2), b5, q2);
        v4f q3 = mfma_bf16(s01(x3), b6, (v4f){0.f, 0.f, 0.f, 0.f});
        q3 = mfma_bf16(s23(x3), b7, q3);
        acc1[t] += q0 * ws[0] + q1 * ws[1] + q2 * ws[2] + q3 * ws[3];
      }
      if (kb_nxt < nch_k) { wa0 = nwa0; wa1 = nwa1; wb0 = nwb0; wb1 = nwb1; ws = nws; }
    }
  }

  __shared__ float red[WAVES][16][32];
  const int head_tile = n16_0 & 31;
  for (int t = 0; t < NMT; t++) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      red[wave][kg * 4 + r][c] = acc0[t][r];
      red[wave][kg * 4 + r][16 + c] = acc1[t][r];
    }
    bar();
    if (tid < 64) {
      const int row = tid >> 2;
      const int q   = tid & 3;
      const int m   = (mt_base + t) * 16 + row;
      if (m < p.M) {
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < WAVES; w++) s += red[w][row][q * 8 + i];
          vals[i] = s;
        }
        v4i pkt;
        uint32_t* ou = reinterpret_cast<uint32_t*>(&pkt);
        if (head_tile < 28) {
#pragma unroll
          for (int i = 0; i < 4; i++) ou[i] = f2bf2(vals[i * 2], vals[i * 2 + 1]);
        } else {
          const int64_t pos = p.pos_i64
              ? reinterpret_cast<const int64_t*>(p.positions)[m]
              : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[m];
          const int freq_off = (head_tile - 28) * 16 + q * 8;
          const float* fp = p.freqs_real + pos * 64 + freq_off;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float xr = bf2f(f2bf(vals[i * 2 + 0]));
            const float xi = bf2f(f2bf(vals[i * 2 + 1]));
            const float fr = fp[i * 2 + 0];
            const float fi = fp[i * 2 + 1];
            ou[i] = f2bf2(fmaf(xr, fr, -(xi * fi)), fmaf(xr, fi, xi * fr));
          }
        }
        *reinterpret_cast<v4i*>(p.out + (size_t)m * p.N + n16_0 * 16 + q * 8) = pkt;
      }
    }
    if (t + 1 < NMT) bar();
  }
}

// ============================================================================
// 3. Fused wqkv_a (W8A16 block-32 FP8) + q_norm + kv_norm + RoPE + KVLayout.V4 SWA store
// ============================================================================
// 2-launch Split-K=2 architecture:
//   Launch 1: Split-K=2 GEMM with 8 waves (512t), Multi-MT (1/2/3 M-tiles/WG).
//             Writes fp32 partials to `partial = (float*)p.q_lora_raw` [2, M, q_lora_rank + 512].
//             224..256 WGs saturate all 304 CUs at M<=16 and reuse weights across M=24/48!
//   Launch 2: Parallel wave-per-row norm+RoPE+V4-store (`grid = (2, M), block = 64`).
//             ALL M rows of q_norm and kv_norm+RoPE+V4-store execute in parallel with ZERO
//             barriers, vectorized v4i/v4f loads/stores, and native gfx942 `cvt_pk_fp8_f32`!
//             Works for any q_lora_rank divisible by 64 up to 1536 (e.g. 1280 and 1536),
//             covering both target layers and DSpark draft layers!
// Fallback 1-col Split-K=2 wqkv_a GEMM (used only if q_lora_rank is not divisible by 32).
template <int NMT>
__global__ void __launch_bounds__(512, 2) dsv41_fp8_b32_wqkv_a_sk2_gemm_kernel(WqkvANormStoreParams p) {
  constexpr int NCH_K = 40;
  const int n16 = blockIdx.x;
  const int sk = blockIdx.y;
  const int mt_base = blockIdx.z * NMT;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int s_row = n16 >> 1;

  const auto r_w = rsrc(p.w_pack + (size_t)n16 * NCH_K * 2048);
  const auto r_s = rsrc(p.s_pack + (size_t)s_row * (NCH_K * 4));
  const auto r_x = rsrc(p.x);

  int x_base[NMT];
  v4f acc[NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    const int row_c = (mt_base + t) * 16 + c;
    const int rc = (row_c < p.M) ? row_c : 0;
    x_base[t] = (rc * 5120 + kg * 8) * 2;
    acc[t] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  const int kb_end = sk * 20 + 20;
  int kb = sk * 20 + wave;
  v4i w0 = BLD(r_w, kb * 2048 + lane * 16 + 0, 2);
  v4i w1 = BLD(r_w, kb * 2048 + lane * 16 + 1024, 2);
  v4f ws = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));

  for (; kb < kb_end; kb += 8) {
    const int kb_nxt = kb + 8;
    v4i nw0, nw1;
    v4f nws;
    if (kb_nxt < kb_end) {
      const int woff_n = kb_nxt * 2048 + lane * 16;
      nw0 = BLD(r_w, woff_n + 0, 2);
      nw1 = BLD(r_w, woff_n + 1024, 2);
      nws = __builtin_bit_cast(v4f, BLD(r_s, kb_nxt * 16, 0));
    }
    const v4s b0 = unpack_fp8x4_bf16(w0.x), b1 = unpack_fp8x4_bf16(w0.y);
    const v4s b2 = unpack_fp8x4_bf16(w0.z), b3 = unpack_fp8x4_bf16(w0.w);
    const v4s b4 = unpack_fp8x4_bf16(w1.x), b5 = unpack_fp8x4_bf16(w1.y);
    const v4s b6 = unpack_fp8x4_bf16(w1.z), b7 = unpack_fp8x4_bf16(w1.w);
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int xk = x_base[t] + kb * 256;
      const v4i x0 = BLD(r_x, xk + 0, 0);
      const v4i x1 = BLD(r_x, xk + 64, 0);
      const v4i x2 = BLD(r_x, xk + 128, 0);
      const v4i x3 = BLD(r_x, xk + 192, 0);
      v4f p0 = mfma_bf16(s01(x0), b0, (v4f){0.f, 0.f, 0.f, 0.f});
      p0 = mfma_bf16(s23(x0), b1, p0);
      v4f p1 = mfma_bf16(s01(x1), b2, (v4f){0.f, 0.f, 0.f, 0.f});
      p1 = mfma_bf16(s23(x1), b3, p1);
      v4f p2 = mfma_bf16(s01(x2), b4, (v4f){0.f, 0.f, 0.f, 0.f});
      p2 = mfma_bf16(s23(x2), b5, p2);
      v4f p3 = mfma_bf16(s01(x3), b6, (v4f){0.f, 0.f, 0.f, 0.f});
      p3 = mfma_bf16(s23(x3), b7, p3);
      acc[t] += p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];
    }
    if (kb_nxt < kb_end) { w0 = nw0; w1 = nw1; ws = nws; }
  }

  __shared__ float red[8][16][16];
  const int N = p.q_lora_rank + 512;
  float* partial = reinterpret_cast<float*>(p.q_lora_raw);
  for (int t = 0; t < NMT; t++) {
#pragma unroll
    for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[t][r];
    bar();
    if (tid < 64) {
      const int row = tid >> 2;
      const int q   = tid & 3;
      const int m   = (mt_base + t) * 16 + row;
      if (m < p.M) {
        v4f outv;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) s += red[w][row][q * 4 + i];
          outv[i] = s;
        }
        *reinterpret_cast<v4f*>(partial + ((size_t)sk * p.M + m) * N + n16 * 16 + q * 4) = outv;
      }
    }
    if (t + 1 < NMT) bar();
  }
}

// 2-col (32 output cols/WG) Split-K wqkv_a GEMM:
// - 56 n32-tiles x SK K-splits (SK=4 -> 224 WGs, SK=5 -> 280 WGs -> 92% of 304 CUs!)
// - Exact wave balance (SK=4, W=5 -> 2 iters/wave; SK=5, W=4 -> 2 iters/wave)
// - 2x less X traffic & shared 128-bit scale load across both n16 columns!
template <int NMT, int SK, int WAVES>
__global__ void __launch_bounds__(WAVES * 64, 2) dsv41_fp8_b32_wqkv_a_2c_sk_gemm_kernel(WqkvANormStoreParams p) {
  constexpr int NCH_K = 40;
  constexpr int CHUNKS_PER_SK = NCH_K / SK;
  const int n32 = blockIdx.x;
  const int n16_0 = n32 * 2;
  const int sk = blockIdx.y;
  const int mt_base = blockIdx.z * NMT;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;

  const auto r_w0 = rsrc(p.w_pack + (size_t)n16_0 * NCH_K * 2048);
  const auto r_w1 = rsrc(p.w_pack + (size_t)(n16_0 + 1) * NCH_K * 2048);
  const auto r_s  = rsrc(p.s_pack + (size_t)n32 * (NCH_K * 4));
  const auto r_x  = rsrc(p.x);

  int x_base[NMT];
  v4f acc0[NMT], acc1[NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    const int row_c = (mt_base + t) * 16 + c;
    const int rc = (row_c < p.M) ? row_c : 0;
    x_base[t] = (rc * 5120 + kg * 8) * 2;
    acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  const int kb_end = sk * CHUNKS_PER_SK + CHUNKS_PER_SK;
  if constexpr (CHUNKS_PER_SK == WAVES) {
    const int kb = sk * CHUNKS_PER_SK + wave;
    const int woff = kb * 2048 + lane * 16;
    const v4i wa0 = BLD(r_w0, woff + 0, 2);
    const v4i wa1 = BLD(r_w0, woff + 1024, 2);
    const v4i wb0 = BLD(r_w1, woff + 0, 2);
    const v4i wb1 = BLD(r_w1, woff + 1024, 2);
    const v4f ws  = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));

    v4i x0_arr[NMT], x1_arr[NMT], x2_arr[NMT], x3_arr[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int xk = x_base[t] + kb * 256;
      x0_arr[t] = BLD(r_x, xk + 0, 0);
      x1_arr[t] = BLD(r_x, xk + 64, 0);
      x2_arr[t] = BLD(r_x, xk + 128, 0);
      x3_arr[t] = BLD(r_x, xk + 192, 0);
    }

    const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
    const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
    const v4s a4 = unpack_fp8x4_bf16(wa1.x), a5 = unpack_fp8x4_bf16(wa1.y);
    const v4s a6 = unpack_fp8x4_bf16(wa1.z), a7 = unpack_fp8x4_bf16(wa1.w);
    const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
    const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
    const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
    const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);

#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const v4i x0 = x0_arr[t], x1 = x1_arr[t], x2 = x2_arr[t], x3 = x3_arr[t];
      v4f p0 = mfma_bf16(s01(x0), a0, (v4f){0.f, 0.f, 0.f, 0.f});
      p0 = mfma_bf16(s23(x0), a1, p0);
      v4f p1 = mfma_bf16(s01(x1), a2, (v4f){0.f, 0.f, 0.f, 0.f});
      p1 = mfma_bf16(s23(x1), a3, p1);
      v4f p2 = mfma_bf16(s01(x2), a4, (v4f){0.f, 0.f, 0.f, 0.f});
      p2 = mfma_bf16(s23(x2), a5, p2);
      v4f p3 = mfma_bf16(s01(x3), a6, (v4f){0.f, 0.f, 0.f, 0.f});
      p3 = mfma_bf16(s23(x3), a7, p3);
      acc0[t] += p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];

      v4f q0 = mfma_bf16(s01(x0), b0, (v4f){0.f, 0.f, 0.f, 0.f});
      q0 = mfma_bf16(s23(x0), b1, q0);
      v4f q1 = mfma_bf16(s01(x1), b2, (v4f){0.f, 0.f, 0.f, 0.f});
      q1 = mfma_bf16(s23(x1), b3, q1);
      v4f q2 = mfma_bf16(s01(x2), b4, (v4f){0.f, 0.f, 0.f, 0.f});
      q2 = mfma_bf16(s23(x2), b5, q2);
      v4f q3 = mfma_bf16(s01(x3), b6, (v4f){0.f, 0.f, 0.f, 0.f});
      q3 = mfma_bf16(s23(x3), b7, q3);
      acc1[t] += q0 * ws[0] + q1 * ws[1] + q2 * ws[2] + q3 * ws[3];
    }
  } else {
    int kb = sk * CHUNKS_PER_SK + wave;
    if (kb < kb_end) {
      int woff = kb * 2048 + lane * 16;
      v4i wa0 = BLD(r_w0, woff + 0, 2);
      v4i wa1 = BLD(r_w0, woff + 1024, 2);
      v4i wb0 = BLD(r_w1, woff + 0, 2);
      v4i wb1 = BLD(r_w1, woff + 1024, 2);
      v4f ws  = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));
      for (; kb < kb_end; kb += WAVES) {
        const int kb_nxt = kb + WAVES;
        v4i nwa0, nwa1, nwb0, nwb1;
        v4f nws;
        if (kb_nxt < kb_end) {
          const int woff_n = kb_nxt * 2048 + lane * 16;
          nwa0 = BLD(r_w0, woff_n + 0, 2);
          nwa1 = BLD(r_w0, woff_n + 1024, 2);
          nwb0 = BLD(r_w1, woff_n + 0, 2);
          nwb1 = BLD(r_w1, woff_n + 1024, 2);
          nws  = __builtin_bit_cast(v4f, BLD(r_s, kb_nxt * 16, 0));
        }
        v4i x0_arr[NMT], x1_arr[NMT], x2_arr[NMT], x3_arr[NMT];
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          const int xk = x_base[t] + kb * 256;
          x0_arr[t] = BLD(r_x, xk + 0, 0);
          x1_arr[t] = BLD(r_x, xk + 64, 0);
          x2_arr[t] = BLD(r_x, xk + 128, 0);
          x3_arr[t] = BLD(r_x, xk + 192, 0);
        }
        const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
        const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
        const v4s a4 = unpack_fp8x4_bf16(wa1.x), a5 = unpack_fp8x4_bf16(wa1.y);
        const v4s a6 = unpack_fp8x4_bf16(wa1.z), a7 = unpack_fp8x4_bf16(wa1.w);
        const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
        const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
        const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
        const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          const v4i x0 = x0_arr[t], x1 = x1_arr[t], x2 = x2_arr[t], x3 = x3_arr[t];
          v4f p0 = mfma_bf16(s01(x0), a0, (v4f){0.f, 0.f, 0.f, 0.f});
          p0 = mfma_bf16(s23(x0), a1, p0);
          v4f p1 = mfma_bf16(s01(x1), a2, (v4f){0.f, 0.f, 0.f, 0.f});
          p1 = mfma_bf16(s23(x1), a3, p1);
          v4f p2 = mfma_bf16(s01(x2), a4, (v4f){0.f, 0.f, 0.f, 0.f});
          p2 = mfma_bf16(s23(x2), a5, p2);
          v4f p3 = mfma_bf16(s01(x3), a6, (v4f){0.f, 0.f, 0.f, 0.f});
          p3 = mfma_bf16(s23(x3), a7, p3);
          acc0[t] += p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];

          v4f q0 = mfma_bf16(s01(x0), b0, (v4f){0.f, 0.f, 0.f, 0.f});
          q0 = mfma_bf16(s23(x0), b1, q0);
          v4f q1 = mfma_bf16(s01(x1), b2, (v4f){0.f, 0.f, 0.f, 0.f});
          q1 = mfma_bf16(s23(x1), b3, q1);
          v4f q2 = mfma_bf16(s01(x2), b4, (v4f){0.f, 0.f, 0.f, 0.f});
          q2 = mfma_bf16(s23(x2), b5, q2);
          v4f q3 = mfma_bf16(s01(x3), b6, (v4f){0.f, 0.f, 0.f, 0.f});
          q3 = mfma_bf16(s23(x3), b7, q3);
          acc1[t] += q0 * ws[0] + q1 * ws[1] + q2 * ws[2] + q3 * ws[3];
        }
        if (kb_nxt < kb_end) { wa0 = nwa0; wa1 = nwa1; wb0 = nwb0; wb1 = nwb1; ws = nws; }
      }
    }
  }

  __shared__ float red[WAVES][16][32];
  const int N = p.q_lora_rank + 512;
  float* partial = reinterpret_cast<float*>(p.q_lora_raw);
  for (int t = 0; t < NMT; t++) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      red[wave][kg * 4 + r][c] = acc0[t][r];
      red[wave][kg * 4 + r][16 + c] = acc1[t][r];
    }
    bar();
    if (tid < 128) {
      const int row = tid >> 3;
      const int q   = tid & 7;
      const int m   = (mt_base + t) * 16 + row;
      if (m < p.M) {
        v4f outv;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < WAVES; w++) s += red[w][row][q * 4 + i];
          outv[i] = s;
        }
        *reinterpret_cast<v4f*>(partial + ((size_t)sk * p.M + m) * N + n16_0 * 16 + q * 4) = outv;
      }
    }
    if (t + 1 < NMT) bar();
  }
}

template <int SK>
__global__ void __launch_bounds__(64, 8) dsv41_fp8_b32_wqkv_a_sk_norm_store_kernel(WqkvANormStoreParams p) {
  const int kind = blockIdx.x; // 0 = q_norm, 1 = kv_norm + RoPE + KVLayout.V4 SWA store
  const int m = blockIdx.y;
  const int lane = threadIdx.x;
  const int qr = p.q_lora_rank;
  const int N = qr + 512;
  const float* partial = reinterpret_cast<const float*>(p.q_lora_raw);

  if (kind == 0) {
    const int nvec = qr >> 3;
    float fv[3][8];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 3; k++) {
      const int vi = lane + k * 64;
      if (vi < nvec) {
        v4f s0 = {0.f, 0.f, 0.f, 0.f};
        v4f s1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int sk = 0; sk < SK; sk++) {
          const float* ps = partial + ((size_t)sk * p.M + m) * N + vi * 8;
          s0 += *reinterpret_cast<const v4f*>(ps);
          s1 += *reinterpret_cast<const v4f*>(ps + 4);
        }
        fv[k][0] = bf2f(f2bf(s0[0])); fv[k][1] = bf2f(f2bf(s0[1]));
        fv[k][2] = bf2f(f2bf(s0[2])); fv[k][3] = bf2f(f2bf(s0[3]));
        fv[k][4] = bf2f(f2bf(s1[0])); fv[k][5] = bf2f(f2bf(s1[1]));
        fv[k][6] = bf2f(f2bf(s1[2])); fv[k][7] = bf2f(f2bf(s1[3]));
#pragma unroll
        for (int i = 0; i < 8; i++) ss += fv[k][i] * fv[k][i];
      }
    }
    const float inv = rsqrtf(wave_sum64_b32(ss) / (float)qr + p.eps);
#pragma unroll
    for (int k = 0; k < 3; k++) {
      const int vi = lane + k * 64;
      if (vi < nvec) {
        const v4i wr = *reinterpret_cast<const v4i*>(p.q_norm_w + vi * 8);
        const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wr);
        v4i ov;
        uint32_t* ou = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          ou[i] = f2bf2(
              fv[k][i * 2 + 0] * inv * bf2f((uint16_t)(wu[i] & 0xFFFFu)),
              fv[k][i * 2 + 1] * inv * bf2f((uint16_t)(wu[i] >> 16)));
        }
        *reinterpret_cast<v4i*>(p.q_lora_out + (size_t)m * qr + vi * 8) = ov;
      }
    }
  } else {
    const int32_t loc = p.swa_loc[m];
    if (loc < 0) return;
    v4f s0 = {0.f, 0.f, 0.f, 0.f};
    v4f s1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int sk = 0; sk < SK; sk++) {
      const float* ps = partial + ((size_t)sk * p.M + m) * N + qr + lane * 8;
      s0 += *reinterpret_cast<const v4f*>(ps);
      s1 += *reinterpret_cast<const v4f*>(ps + 4);
    }
    const v4i w_raw = *reinterpret_cast<const v4i*>(p.kv_norm_w + lane * 8);
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w_raw);
    float xv[8];
    xv[0] = bf2f(f2bf(s0[0])); xv[1] = bf2f(f2bf(s0[1]));
    xv[2] = bf2f(f2bf(s0[2])); xv[3] = bf2f(f2bf(s0[3]));
    xv[4] = bf2f(f2bf(s1[0])); xv[5] = bf2f(f2bf(s1[1]));
    xv[6] = bf2f(f2bf(s1[2])); xv[7] = bf2f(f2bf(s1[3]));
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += xv[i] * xv[i];
    const float inv = rsqrtf(wave_sum64_b32(ss) / 512.f + p.eps);
    float nv[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      nv[i * 2 + 0] = xv[i * 2 + 0] * inv * bf2f((uint16_t)(wu[i] & 0xFFFFu));
      nv[i * 2 + 1] = xv[i * 2 + 1] * inv * bf2f((uint16_t)(wu[i] >> 16));
    }

    const int page = loc / p.page_size;
    const int off = loc - page * p.page_size;
    uint8_t* page_ptr = p.kv_cache + (size_t)page * (size_t)p.page_stride;
    uint8_t* row_data = page_ptr + (size_t)off * 576;
    uint8_t* row_scale = page_ptr + (size_t)p.page_size * 576 + (size_t)off * 8;

    const int blk64 = lane >> 3;
    if (blk64 < 7) {
      float amax = fmaxf(
          fmaxf(fmaxf(fabsf(nv[0]), fabsf(nv[1])), fmaxf(fabsf(nv[2]), fabsf(nv[3]))),
          fmaxf(fmaxf(fabsf(nv[4]), fabsf(nv[5])), fmaxf(fabsf(nv[6]), fabsf(nv[7]))));
      amax = fmaxf(amax, __shfl_xor(amax, 1));
      amax = fmaxf(amax, __shfl_xor(amax, 2));
      amax = fmaxf(amax, __shfl_xor(amax, 4));
      const float scale_raw = fmaxf(1e-4f, amax) / 224.0f;
      const uint32_t u = __float_as_uint(scale_raw);
      const int32_t exp_ue8m0 = (int32_t)((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
      const float inv_scale = __uint_as_float((uint32_t)(254 - exp_ue8m0) << 23);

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
      *reinterpret_cast<v2i*>(row_data + lane * 8) = (v2i){(int)pk0, (int)pk1};
      if ((lane & 7) == 0) row_scale[blk64] = (uint8_t)exp_ue8m0;
    } else {
      const int sub = lane & 7;
      const int64_t pos = p.pos_i64
          ? reinterpret_cast<const int64_t*>(p.positions)[m]
          : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[m];
      const float* fp = p.freqs_real + pos * 64 + sub * 8;
      v4i ov;
      uint32_t* ou = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float fr = fp[i * 2 + 0];
        const float fi = fp[i * 2 + 1];
        ou[i] = f2bf2(
            fmaf(nv[i * 2 + 0], fr, -(nv[i * 2 + 1] * fi)),
            fmaf(nv[i * 2 + 0], fi, nv[i * 2 + 1] * fr));
      }
      *reinterpret_cast<v4i*>(row_data + 448 + sub * 16) = ov;
    }
  }
}

// ============================================================================
// 3b. 1-Launch Fused Attention Front (wqkv_a + q_norm + kv_norm/RoPE/V4 store + wqb_rope)
// ============================================================================
// Single 280-WG (qr=1280, SK=5) or 256-WG (qr=1536, SK=4) persistent launch on 304 CUs.
// Zero inter-kernel launch overhead; KV norm+store overlaps with Q GEMM completion.
constexpr int AF_BANK_STRIDE   = 512;
constexpr int AF_OFF_Q_DONE    = 0;   // [256] per-WG Q Phase 1 done flags (== ep), zero atomics!
constexpr int AF_OFF_KV_DONE   = 256; // [80]  per-WG KV Phase 1 done flags (== ep), zero atomics!
constexpr int AF_OFF_SPARE_ALV = 336; // [48]  spare WG alive flags for qr=1536 (== ep)
constexpr int AF_OFF_QN_DONE   = 384; // [1]   q_norm WGs finished counter
constexpr int AF_OFF_WQB_RDY   = 400; // [8 * 12] XCD-striped wqb ready flags (== ep, 400..495 < 512)

__device__ __attribute__((noinline, cold)) void af_trip(const AttnFrontFusedParams& p, unsigned code) {
  __builtin_amdgcn_raw_buffer_store_b32((int)code, rsrc(p.ctl), 63 * 4, 0, 16);
  tile_guard::trip(tile_guard::PRO, (int)code);
}

template <int NMT, int QR, int SK, int WAVES_P1, int WAVES_P2, bool IS_M1>
__global__ void __launch_bounds__(WAVES_P1 * 64, 2) dsv41_fp8_b32_attn_front_1launch_kernel(
    AttnFrontFusedParams p) {
  constexpr int NCH_K1 = 40;
  constexpr int CHUNKS_PER_SK = NCH_K1 / SK;
  constexpr int Q_TILES = QR / 32;          // 40 (qr=1280) or 48 (qr=1536)
  constexpr int KV_TILES = 16;              // 512 / 32
  constexpr int Q_WGS = Q_TILES * SK;       // 200 (qr=1280) or 192 (qr=1536)
  constexpr int KV_WGS = KV_TILES * SK;     // 80 (qr=1280) or 64 (qr=1536)
  constexpr int TOTAL_WGS = Q_WGS + KV_WGS; // 280 (qr=1280) or 256 (qr=1536)
  constexpr int N1 = QR + 512;
  constexpr int NCH_K2 = QR / 128;          // 10 (qr=1280) or 12 (qr=1536)
  constexpr int N2 = (64 / TP_MAX) * 512;   // 8192 (TP4) or 4096 (TP8)
  constexpr int A_SC1_LOC = 16;

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;

  __shared__ unsigned s_ep;
  __shared__ float red[WAVES_P1][16][32];
  // Wave-aligned in-LDS q_lora buffer ONLY allocated for IS_M1 (+2.5KB LDS; 0B for M>=2!)
  __shared__ uint16_t s_q[IS_M1 ? QR : 1];

  if (tid == 0) {
    s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1_LOC);
  }
  bar();
  const unsigned ep = s_ep;
  const int par = (int)(ep & 1u);
  unsigned* const bank = p.bank + par * AF_BANK_STRIDE;
  unsigned* const obank = p.bank + (par ^ 1) * AF_BANK_STRIDE;
  const auto r_bank = rsrc(bank);

  // Zero opposite bank's QN_DONE counter on WG 0 at t=0 (ALWAYS, even on IS_M1, so M=1 -> M>=2 is safe!).
  if (b == 0 && tid == 0) {
    BST1(0, rsrc(obank), AF_OFF_QN_DONE * 4, A_SC1_LOC);
  }
  // Helper: 1-wave zero-barrier KV norm + FP8/RoPE KV-cache store
  auto run_kv_norm_store_wave0 = [&](int m_start, int m_step) {
    const v4i w_raw = *reinterpret_cast<const v4i*>(p.kv_norm_w + lane * 8);
    {
      const uint32_t foff = (uint32_t)((AF_OFF_KV_DONE + lane) * 4);
      unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { af_trip(p, 1u); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
      }
    }
    if constexpr (KV_WGS > 64) {
      if (lane + 64 < KV_WGS) {
        const uint32_t foff = (uint32_t)((AF_OFF_KV_DONE + lane + 64) * 4);
        unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { af_trip(p, 1u); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
        }
      }
    }
    const auto r_part = rsrc(p.partial);
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w_raw);
    for (int m = m_start; m < p.M; m += m_step) {
      const int32_t loc = p.swa_loc[m];
      if (loc >= 0) {
        v4f p0[SK], p1[SK];
#pragma unroll
        for (int s = 0; s < SK; s++) {
          const uint32_t off = (uint32_t)((((size_t)s * p.M + m) * N1 + QR + lane * 8) * 4);
          p0[s] = __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1_LOC));
          p1[s] = __builtin_bit_cast(v4f, BLD(r_part, off + 16, A_SC1_LOC));
        }
        v4f s0 = p0[0], s1 = p1[0];
#pragma unroll
        for (int s = 1; s < SK; s++) { s0 += p0[s]; s1 += p1[s]; }
        float xv[8];
        xv[0] = bf2f(f2bf(s0[0])); xv[1] = bf2f(f2bf(s0[1]));
        xv[2] = bf2f(f2bf(s0[2])); xv[3] = bf2f(f2bf(s0[3]));
        xv[4] = bf2f(f2bf(s1[0])); xv[5] = bf2f(f2bf(s1[1]));
        xv[6] = bf2f(f2bf(s1[2])); xv[7] = bf2f(f2bf(s1[3]));
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += xv[i] * xv[i];
        const float inv = rsqrtf(wave_sum64_b32(ss) / 512.f + p.eps);
        float nv[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          nv[i * 2 + 0] = xv[i * 2 + 0] * inv * bf2f((uint16_t)(wu[i] & 0xFFFFu));
          nv[i * 2 + 1] = xv[i * 2 + 1] * inv * bf2f((uint16_t)(wu[i] >> 16));
        }
        const int page = loc / p.page_size;
        const int off_p = loc - page * p.page_size;
        uint8_t* page_ptr = p.kv_cache + (size_t)page * (size_t)p.page_stride;
        uint8_t* row_data = page_ptr + (size_t)off_p * 576;
        uint8_t* row_scale = page_ptr + (size_t)p.page_size * 576 + (size_t)off_p * 8;
        const int blk64 = lane >> 3;
        if (blk64 < 7) {
          float amax = fmaxf(
              fmaxf(fmaxf(fabsf(nv[0]), fabsf(nv[1])), fmaxf(fabsf(nv[2]), fabsf(nv[3]))),
              fmaxf(fmaxf(fabsf(nv[4]), fabsf(nv[5])), fmaxf(fabsf(nv[6]), fabsf(nv[7]))));
          amax = fmaxf(amax, __shfl_xor(amax, 1));
          amax = fmaxf(amax, __shfl_xor(amax, 2));
          amax = fmaxf(amax, __shfl_xor(amax, 4));
          const float scale_raw = fmaxf(1e-4f, amax) / 224.0f;
          const uint32_t u = __float_as_uint(scale_raw);
          const int32_t exp_ue8m0 = (int32_t)((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
          const float inv_scale = __uint_as_float((uint32_t)(254 - exp_ue8m0) << 23);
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
          *reinterpret_cast<v2i*>(row_data + lane * 8) = (v2i){(int)pk0, (int)pk1};
          if ((lane & 7) == 0) row_scale[blk64] = (uint8_t)exp_ue8m0;
        } else {
          const int sub = lane & 7;
          const int64_t pos = p.pos_i64
              ? reinterpret_cast<const int64_t*>(p.positions)[m]
              : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[m];
          const float* fp = p.freqs_real + pos * 64 + sub * 8;
          v4i ov;
          uint32_t* ou = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float fr = fp[i * 2 + 0];
            const float fi = fp[i * 2 + 1];
            ou[i] = f2bf2(
                fmaf(nv[i * 2 + 0], fr, -(nv[i * 2 + 1] * fi)),
                fmaf(nv[i * 2 + 0], fi, nv[i * 2 + 1] * fr));
          }
          *reinterpret_cast<v4i*>(row_data + 448 + sub * 16) = ov;
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      }
    }
  };

  // Helper: per-wave local-tile-polling q_norm (ZERO bar() before partial load, ZERO inv_l1()!)
  auto run_q_norm = [&](int slot, int n_qn) {
    constexpr int QN_WAVES = (QR >> 2) >> 6; // 5 (qr=1280) or 6 (qr=1536)
    const auto r_part = rsrc(p.partial);
    v2i wr = {0, 0};
    if (wave < QN_WAVES) {
      wr = *reinterpret_cast<const v2i*>(p.q_norm_w + tid * 4);
      const int n32_loc = wave * 8 + (lane >> 3);
      const int sub_sk = lane & 7;
      if (sub_sk < SK) {
        const uint32_t foff = (uint32_t)((AF_OFF_Q_DONE + n32_loc * SK + sub_sk) * 4);
        unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { af_trip(p, 2u); break; }
          if (spin >= 8) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
        }
      }
    }
    const auto r_qout = rsrc(p.q_lora_out);
    for (int m = slot; m < p.M; m += n_qn) {
      float fv[4];
      if (wave < QN_WAVES) {
        v4f pv[SK];
#pragma unroll
        for (int s = 0; s < SK; s++) {
          const uint32_t off = (uint32_t)((((size_t)s * p.M + m) * N1 + tid * 4) * 4);
          pv[s] = __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1_LOC));
        }
        v4f s0 = pv[0];
#pragma unroll
        for (int s = 1; s < SK; s++) s0 += pv[s];
        fv[0] = bf2f(f2bf(s0[0])); fv[1] = bf2f(f2bf(s0[1]));
        fv[2] = bf2f(f2bf(s0[2])); fv[3] = bf2f(f2bf(s0[3]));
        const float ss = fv[0]*fv[0] + fv[1]*fv[1] + fv[2]*fv[2] + fv[3]*fv[3];
        const float ws_sum = wave_sum64_b32(ss);
        if (lane == 0) red[0][0][wave] = ws_sum;
      }
      bar();
      if (wave < QN_WAVES) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < QN_WAVES; w++) tot += red[0][0][w];
        const float inv = rsqrtf(tot / (float)QR + p.eps);
        const uint32_t w0 = (uint32_t)wr.x, w1 = (uint32_t)wr.y;
        const v2i ov = {
            (int)f2bf2(fv[0] * inv * bf2f((uint16_t)(w0 & 0xFFFFu)),
                       fv[1] * inv * bf2f((uint16_t)(w0 >> 16))),
            (int)f2bf2(fv[2] * inv * bf2f((uint16_t)(w1 & 0xFFFFu)),
                       fv[3] * inv * bf2f((uint16_t)(w1 >> 16))),
        };
        BST2(ov, r_qout, (uint32_t)(((size_t)m * QR + tid * 4) * 2), A_SC1_LOC);
      }
      if (m + n_qn < p.M) bar();
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (wave == 0) {
      int is_last = 0;
      if (lane == 0) {
        if (n_qn == 1) is_last = 1;
        else if (__hip_atomic_fetch_add(bank + AF_OFF_QN_DONE, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)n_qn) {
          is_last = 1;
        }
      }
      is_last = __builtin_amdgcn_readfirstlane(is_last);
      if (is_last && lane < 8) {
        BST1((int)ep, r_bank, (AF_OFF_WQB_RDY + lane * 12) * 4, A_SC1_LOC);
      }
    }
  };

  // Dedicated spare WGs (b >= TOTAL_WGS):
  //   - qr=1536 (TOTAL_WGS==256): up to 48 spare CUs (<= 304)
  //   - qr=1280 (TOTAL_WGS==280): up to 24 spare CUs (<= 304), eliminates KV-tile serialization!
  if (b >= TOTAL_WGS) {
    const int slot = b - TOTAL_WGS;
    if (tid == 0) BST1((int)ep, r_bank, (AF_OFF_SPARE_ALV + slot) * 4, A_SC1_LOC);
    if constexpr (IS_M1) {
      if (slot == 0) {
        if (tid < Q_WGS) {
          const uint32_t foff = (uint32_t)((AF_OFF_Q_DONE + tid) * 4);
          unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
          for (int spin = 0; f != ep; spin++) {
            if (spin > (1 << 22)) { af_trip(p, 2u); break; }
            if (spin >= 64) __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
          }
        }
        bar();
        if (tid < 8) BST1((int)ep, r_bank, (AF_OFF_WQB_RDY + tid * 12) * 4, A_SC1_LOC);
      } else if (slot == 1 && wave == 0) {
        run_kv_norm_store_wave0(0, 1);
      }
    } else if constexpr (TOTAL_WGS == 256) {
      const bool split_kv = (p.M <= 24);
      const bool do_q  = (slot < p.M);
      const bool do_kv = split_kv ? (slot >= p.M && slot < 2 * p.M) : (slot < p.M);
      if (do_q) run_q_norm(slot, p.M);
      if (do_kv && wave == 0) run_kv_norm_store_wave0(split_kv ? (slot - p.M) : slot, p.M);
    } else {
      // qr=1280: 24 spare CUs available (n_spare = min(24, 2 * p.M))
      if (p.M <= 12) {
        if (slot < p.M) run_q_norm(slot, p.M);
        else if (slot < 2 * p.M && wave == 0) run_kv_norm_store_wave0(slot - p.M, p.M);
      } else if (p.M < 24) {
        // Dedicate p.M spare WGs to 1-row q_norm and remaining (24 - p.M) spare WGs to KV in parallel!
        const int n_kv_sp = 24 - p.M;
        if (slot < p.M) run_q_norm(slot, p.M);
        else if (wave == 0) run_kv_norm_store_wave0(slot - p.M, n_kv_sp);
      } else {
        run_q_norm(slot, 24);
        if (wave == 0) run_kv_norm_store_wave0(slot, 24);
      }
    }
    return;
  }

  // --------------------------------------------------------------------------
  // Phase 1a: wqkv_a 2-col Split-K GEMM (280 WGs for qr=1280, 256 WGs for qr=1536)
  // --------------------------------------------------------------------------
  const bool is_q = (b < Q_WGS);
  const int n32_1 = is_q ? (b / SK) : (Q_TILES + (b - Q_WGS) / SK);
  const int sk    = is_q ? (b - (b / SK) * SK) : ((b - Q_WGS) - ((b - Q_WGS) / SK) * SK);
  const int n16_0 = n32_1 * 2;

  {
    const auto r_w0 = rsrc(p.wqkv_w + (size_t)n16_0 * NCH_K1 * 2048);
    const auto r_w1 = rsrc(p.wqkv_w + (size_t)(n16_0 + 1) * NCH_K1 * 2048);
    const auto r_s  = rsrc(p.wqkv_s + (size_t)n32_1 * (NCH_K1 * 4));
    const auto r_x  = rsrc(p.x);

    int x_base[NMT];
    v4f acc0[NMT], acc1[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int row_c = t * 16 + c;
      const int rc = (row_c < p.M) ? row_c : 0;
      x_base[t] = (rc * 5120 + kg * 8) * 2;
      acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }

    const int kb_end = sk * CHUNKS_PER_SK + CHUNKS_PER_SK;
    if constexpr (CHUNKS_PER_SK == WAVES_P1) {
      const int kb = sk * CHUNKS_PER_SK + wave;
      const int woff = kb * 2048 + lane * 16;
      const v4i wa0 = BLD(r_w0, woff + 0, A_W);
      const v4i wa1 = BLD(r_w0, woff + 1024, A_W);
      const v4i wb0 = BLD(r_w1, woff + 0, A_W);
      const v4i wb1 = BLD(r_w1, woff + 1024, A_W);
      const v4f ws  = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));

      v4i x0_arr[NMT], x1_arr[NMT], x2_arr[NMT], x3_arr[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        const int xk = x_base[t] + kb * 256;
        x0_arr[t] = BLD(r_x, xk + 0, 0);
        x1_arr[t] = BLD(r_x, xk + 64, 0);
        x2_arr[t] = BLD(r_x, xk + 128, 0);
        x3_arr[t] = BLD(r_x, xk + 192, 0);
      }
      if constexpr (NMT == 1) {
        const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
        const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
        const v4s a4 = unpack_fp8x4_bf16(wa1.x), a5 = unpack_fp8x4_bf16(wa1.y);
        const v4s a6 = unpack_fp8x4_bf16(wa1.z), a7 = unpack_fp8x4_bf16(wa1.w);
        const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
        const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
        const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
        const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
        const v4i x0 = x0_arr[0], x1 = x1_arr[0], x2 = x2_arr[0], x3 = x3_arr[0];
        v4f p0 = mfma_bf16(s01(x0), a0, (v4f){0.f, 0.f, 0.f, 0.f}); p0 = mfma_bf16(s23(x0), a1, p0);
        v4f p1 = mfma_bf16(s01(x1), a2, (v4f){0.f, 0.f, 0.f, 0.f}); p1 = mfma_bf16(s23(x1), a3, p1);
        v4f p2 = mfma_bf16(s01(x2), a4, (v4f){0.f, 0.f, 0.f, 0.f}); p2 = mfma_bf16(s23(x2), a5, p2);
        v4f p3 = mfma_bf16(s01(x3), a6, (v4f){0.f, 0.f, 0.f, 0.f}); p3 = mfma_bf16(s23(x3), a7, p3);
        acc0[0] += p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];

        v4f q0 = mfma_bf16(s01(x0), b0, (v4f){0.f, 0.f, 0.f, 0.f}); q0 = mfma_bf16(s23(x0), b1, q0);
        v4f q1 = mfma_bf16(s01(x1), b2, (v4f){0.f, 0.f, 0.f, 0.f}); q1 = mfma_bf16(s23(x1), b3, q1);
        v4f q2 = mfma_bf16(s01(x2), b4, (v4f){0.f, 0.f, 0.f, 0.f}); q2 = mfma_bf16(s23(x2), b5, q2);
        v4f q3 = mfma_bf16(s01(x3), b6, (v4f){0.f, 0.f, 0.f, 0.f}); q3 = mfma_bf16(s23(x3), b7, q3);
        acc1[0] += q0 * ws[0] + q1 * ws[1] + q2 * ws[2] + q3 * ws[3];
      } else {
        {
          const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
          const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f p0 = mfma_bf16(s01(x0_arr[t]), a0, (v4f){0.f, 0.f, 0.f, 0.f}); p0 = mfma_bf16(s23(x0_arr[t]), a1, p0);
            v4f p1 = mfma_bf16(s01(x1_arr[t]), a2, (v4f){0.f, 0.f, 0.f, 0.f}); p1 = mfma_bf16(s23(x1_arr[t]), a3, p1);
            acc0[t] += p0 * ws[0] + p1 * ws[1];
          }
        }
        {
          const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
          const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f q0 = mfma_bf16(s01(x0_arr[t]), b0, (v4f){0.f, 0.f, 0.f, 0.f}); q0 = mfma_bf16(s23(x0_arr[t]), b1, q0);
            v4f q1 = mfma_bf16(s01(x1_arr[t]), b2, (v4f){0.f, 0.f, 0.f, 0.f}); q1 = mfma_bf16(s23(x1_arr[t]), b3, q1);
            acc1[t] += q0 * ws[0] + q1 * ws[1];
          }
        }
        {
          const v4s a4 = unpack_fp8x4_bf16(wa1.x), a5 = unpack_fp8x4_bf16(wa1.y);
          const v4s a6 = unpack_fp8x4_bf16(wa1.z), a7 = unpack_fp8x4_bf16(wa1.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f p2 = mfma_bf16(s01(x2_arr[t]), a4, (v4f){0.f, 0.f, 0.f, 0.f}); p2 = mfma_bf16(s23(x2_arr[t]), a5, p2);
            v4f p3 = mfma_bf16(s01(x3_arr[t]), a6, (v4f){0.f, 0.f, 0.f, 0.f}); p3 = mfma_bf16(s23(x3_arr[t]), a7, p3);
            acc0[t] += p2 * ws[2] + p3 * ws[3];
          }
        }
        {
          const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
          const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f q2 = mfma_bf16(s01(x2_arr[t]), b4, (v4f){0.f, 0.f, 0.f, 0.f}); q2 = mfma_bf16(s23(x2_arr[t]), b5, q2);
            v4f q3 = mfma_bf16(s01(x3_arr[t]), b6, (v4f){0.f, 0.f, 0.f, 0.f}); q3 = mfma_bf16(s23(x3_arr[t]), b7, q3);
            acc1[t] += q2 * ws[2] + q3 * ws[3];
          }
        }
      }
    } else {
      int kb = sk * CHUNKS_PER_SK + wave;
      if (kb < kb_end) {
        int woff = kb * 2048 + lane * 16;
        v4i wa0 = BLD(r_w0, woff + 0, A_W);
        v4i wa1 = BLD(r_w0, woff + 1024, A_W);
        v4i wb0 = BLD(r_w1, woff + 0, A_W);
        v4i wb1 = BLD(r_w1, woff + 1024, A_W);
        v4f ws  = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));
        for (; kb < kb_end; kb += WAVES_P1) {
          const int kb_nxt = kb + WAVES_P1;
          v4i nwa0, nwa1, nwb0, nwb1;
          v4f nws;
          if (kb_nxt < kb_end) {
            const int woff_n = kb_nxt * 2048 + lane * 16;
            nwa0 = BLD(r_w0, woff_n + 0, A_W);
            nwa1 = BLD(r_w0, woff_n + 1024, A_W);
            nwb0 = BLD(r_w1, woff_n + 0, A_W);
            nwb1 = BLD(r_w1, woff_n + 1024, A_W);
            nws  = __builtin_bit_cast(v4f, BLD(r_s, kb_nxt * 16, 0));
          }
          v4i x0_arr[NMT], x1_arr[NMT], x2_arr[NMT], x3_arr[NMT];
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            const int xk = x_base[t] + kb * 256;
            x0_arr[t] = BLD(r_x, xk + 0, 0);
            x1_arr[t] = BLD(r_x, xk + 64, 0);
            x2_arr[t] = BLD(r_x, xk + 128, 0);
            x3_arr[t] = BLD(r_x, xk + 192, 0);
          }
          {
            const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
            const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f p0 = mfma_bf16(s01(x0_arr[t]), a0, (v4f){0.f, 0.f, 0.f, 0.f}); p0 = mfma_bf16(s23(x0_arr[t]), a1, p0);
              v4f p1 = mfma_bf16(s01(x1_arr[t]), a2, (v4f){0.f, 0.f, 0.f, 0.f}); p1 = mfma_bf16(s23(x1_arr[t]), a3, p1);
              acc0[t] += p0 * ws[0] + p1 * ws[1];
            }
          }
          {
            const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
            const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f q0 = mfma_bf16(s01(x0_arr[t]), b0, (v4f){0.f, 0.f, 0.f, 0.f}); q0 = mfma_bf16(s23(x0_arr[t]), b1, q0);
              v4f q1 = mfma_bf16(s01(x1_arr[t]), b2, (v4f){0.f, 0.f, 0.f, 0.f}); q1 = mfma_bf16(s23(x1_arr[t]), b3, q1);
              acc1[t] += q0 * ws[0] + q1 * ws[1];
            }
          }
          {
            const v4s a4 = unpack_fp8x4_bf16(wa1.x), a5 = unpack_fp8x4_bf16(wa1.y);
            const v4s a6 = unpack_fp8x4_bf16(wa1.z), a7 = unpack_fp8x4_bf16(wa1.w);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f p2 = mfma_bf16(s01(x2_arr[t]), a4, (v4f){0.f, 0.f, 0.f, 0.f}); p2 = mfma_bf16(s23(x2_arr[t]), a5, p2);
              v4f p3 = mfma_bf16(s01(x3_arr[t]), a6, (v4f){0.f, 0.f, 0.f, 0.f}); p3 = mfma_bf16(s23(x3_arr[t]), a7, p3);
              acc0[t] += p2 * ws[2] + p3 * ws[3];
            }
          }
          {
            const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
            const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
#pragma unroll
            for (int t = 0; t < NMT; t++) {
              v4f q2 = mfma_bf16(s01(x2_arr[t]), b4, (v4f){0.f, 0.f, 0.f, 0.f}); q2 = mfma_bf16(s23(x2_arr[t]), b5, q2);
              v4f q3 = mfma_bf16(s01(x3_arr[t]), b6, (v4f){0.f, 0.f, 0.f, 0.f}); q3 = mfma_bf16(s23(x3_arr[t]), b7, q3);
              acc1[t] += q2 * ws[2] + q3 * ws[3];
            }
          }
          if (kb_nxt < kb_end) { wa0 = nwa0; wa1 = nwa1; wb0 = nwb0; wb1 = nwb1; ws = nws; }
        }
      }
    }

    const auto r_part = rsrc(p.partial);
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
      // Wave 0 ALONE writes r_part -> ZERO 2nd bar()! Waves 1..7 immediately start Phase 2 preload!
      if (wave == 0) {
        const int q = lane & 7;
        const int row0 = lane >> 3;
        if (row0 < p.M) {
          v4f outv;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WAVES_P1; w++) s += red[w][row0][q * 4 + i];
            outv[i] = s;
          }
          const uint32_t off = (uint32_t)((((size_t)sk * p.M + row0) * N1 + n16_0 * 16 + q * 4) * 4);
          BST4(__builtin_bit_cast(v4i, outv), r_part, off, A_SC1_LOC);
        }
        if constexpr (!IS_M1) {
          if (p.M > 8 && (row0 + 8) < p.M) {
            const int row1 = row0 + 8;
            v4f outv;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              float s = 0.f;
#pragma unroll
              for (int w = 0; w < WAVES_P1; w++) s += red[w][row1][q * 4 + i];
              outv[i] = s;
            }
            const uint32_t off = (uint32_t)((((size_t)sk * p.M + row1) * N1 + n16_0 * 16 + q * 4) * 4);
            BST4(__builtin_bit_cast(v4i, outv), r_part, off, A_SC1_LOC);
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) {
          if (is_q) BST1((int)ep, r_bank, (AF_OFF_Q_DONE + b) * 4, A_SC1_LOC);
          else BST1((int)ep, r_bank, (AF_OFF_KV_DONE + (b - Q_WGS)) * 4, A_SC1_LOC);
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
          if (m < p.M) {
            v4f outv;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              float s = 0.f;
#pragma unroll
              for (int w = 0; w < WAVES_P1; w++) s += red[w][row][q * 4 + i];
              outv[i] = s;
            }
            const uint32_t off = (uint32_t)((((size_t)sk * p.M + m) * N1 + n16_0 * 16 + q * 4) * 4);
            BST4(__builtin_bit_cast(v4i, outv), r_part, off, A_SC1_LOC);
          }
        }
        if (t + 1 < NMT) bar();
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        if (is_q) BST1((int)ep, r_bank, (AF_OFF_Q_DONE + b) * 4, A_SC1_LOC);
        else BST1((int)ep, r_bank, (AF_OFF_KV_DONE + (b - Q_WGS)) * 4, A_SC1_LOC);
      }
    }
  }

  // WGs 256..279 (qr=1280 KV Phase 1a WGs) exit immediately after publishing KV_DONE
  // (dedicated spare WGs b >= 280 run q_norm & kv_norm_store in parallel!).
  if constexpr (TOTAL_WGS > (N2 / 32)) {
    if (b >= (N2 / 32)) return;
  }

  // --------------------------------------------------------------------------
  // Phase 2: wqb_rope_2c (256 WGs, b = 0..255)
  //   Preload BOTH K128 iterations (NCH_K2/WAVES_P2 == 2) BEFORE spinning on WQB_RDY!
  //   For IS_M1: wave-aligned in-LDS q_norm eliminates global q_lora_out & 2nd barrier!
  // --------------------------------------------------------------------------
  const int n32_2 = b;
  const int n16_2 = n32_2 * 2;
  const auto r_w0 = rsrc(p.wqb_w + (size_t)n16_2 * NCH_K2 * 2048);
  const auto r_w1 = rsrc(p.wqb_w + (size_t)(n16_2 + 1) * NCH_K2 * 2048);
  const auto r_s  = rsrc(p.wqb_s + (size_t)n32_2 * (NCH_K2 * 4));

  static_assert(NCH_K2 / WAVES_P2 == 2, "Expected exactly 2 K128 iters per wave in Phase 2");
  v4i wa0_p2[2], wa1_p2[2], wb0_p2[2], wb1_p2[2];
  v4f ws_p2[2];
  const int m1_k_idx = ((lane < 32) ? (wave * 128) : ((wave + WAVES_P2) * 128)) + (lane & 31) * 4;
  v2i qn_wr = {0, 0};
  if (wave < WAVES_P2) {
    const int woff0 = wave * 2048 + lane * 16;
    wa0_p2[0] = BLD(r_w0, woff0 + 0, A_W);
    wa1_p2[0] = BLD(r_w0, woff0 + 1024, A_W);
    wb0_p2[0] = BLD(r_w1, woff0 + 0, A_W);
    wb1_p2[0] = BLD(r_w1, woff0 + 1024, A_W);
    const int kb1 = wave + WAVES_P2;
    const int woff1 = kb1 * 2048 + lane * 16;
    wa0_p2[1] = BLD(r_w0, woff1 + 0, A_W);
    wa1_p2[1] = BLD(r_w0, woff1 + 1024, A_W);
    wb0_p2[1] = BLD(r_w1, woff1 + 0, A_W);
    wb1_p2[1] = BLD(r_w1, woff1 + 1024, A_W);
    ws_p2[0]  = __builtin_bit_cast(v4f, BLD(r_s, wave * 16, 0));
    ws_p2[1]  = __builtin_bit_cast(v4f, BLD(r_s, kb1 * 16, 0));
    if constexpr (IS_M1) {
      qn_wr = *reinterpret_cast<const v2i*>(p.q_norm_w + m1_k_idx);
    }
  } else if (tid == WAVES_P2 * 64) {
    const int stripe = b & 7;
    unsigned f = (unsigned)BLD1(r_bank, (AF_OFF_WQB_RDY + stripe * 12) * 4, A_SC1_LOC);
    for (int spin = 0; f != ep; spin++) {
      if (spin > (1 << 22)) { af_trip(p, 3u); break; }
      if (spin >= 32) __builtin_amdgcn_s_sleep(2);
      asm volatile("" ::: "memory");
      f = (unsigned)BLD1(r_bank, (AF_OFF_WQB_RDY + stripe * 12) * 4, A_SC1_LOC);
    }
  }
  bar();

  if constexpr (IS_M1) {
    const auto r_part = rsrc(p.partial);
    float fv[4];
    if (wave < WAVES_P2) {
      v4f pv[SK];
#pragma unroll
      for (int s = 0; s < SK; s++) {
        const uint32_t off = (uint32_t)(((size_t)s * N1 + m1_k_idx) * 4);
        pv[s] = __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1_LOC));
      }
      v4f s0 = pv[0];
#pragma unroll
      for (int s = 1; s < SK; s++) s0 += pv[s];
      fv[0] = bf2f(f2bf(s0[0])); fv[1] = bf2f(f2bf(s0[1]));
      fv[2] = bf2f(f2bf(s0[2])); fv[3] = bf2f(f2bf(s0[3]));
      const float ss = fv[0]*fv[0] + fv[1]*fv[1] + fv[2]*fv[2] + fv[3]*fv[3];
      const float ws_sum = wave_sum64_b32(ss);
      if (lane == 0) red[0][0][wave] = ws_sum;
    }
    bar();
    if (wave < WAVES_P2) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < WAVES_P2; w++) tot += red[0][0][w];
      const float inv = rsqrtf(tot / (float)QR + p.eps);
      const uint32_t w0 = (uint32_t)qn_wr.x, w1 = (uint32_t)qn_wr.y;
      const v2i qv = {
          (int)f2bf2(fv[0] * inv * bf2f((uint16_t)(w0 & 0xFFFFu)),
                     fv[1] * inv * bf2f((uint16_t)(w0 >> 16))),
          (int)f2bf2(fv[2] * inv * bf2f((uint16_t)(w1 & 0xFFFFu)),
                     fv[3] * inv * bf2f((uint16_t)(w1 >> 16))),
      };
      *reinterpret_cast<v2i*>(&s_q[m1_k_idx]) = qv;
      if (b == 0) {
        BST2(qv, rsrc(p.q_lora_out), (uint32_t)(m1_k_idx * 2), A_SC1_LOC);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
  } else {
    inv_l1();
  }

  if (wave < WAVES_P2) {
    const auto r_x = rsrc(p.q_lora_out);
    int x_row_off[NMT];
    v4f acc0[NMT], acc1[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int row_c = t * 16 + c;
      const int rc = (row_c < p.M) ? row_c : 0;
      x_row_off[t] = rc * QR;
      acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }

    int kb = wave;
    v4i wa0 = wa0_p2[0], wa1 = wa1_p2[0], wb0 = wb0_p2[0], wb1 = wb1_p2[0];
    v4f ws = ws_p2[0];
#pragma unroll
    for (int it = 0; it < 2; it++) {
      const int k_base = kb * 128 + kg * 8;
      v4i x0_arr[NMT], x1_arr[NMT], x2_arr[NMT], x3_arr[NMT];
      if constexpr (IS_M1) {
        x0_arr[0] = *reinterpret_cast<const v4i*>(&s_q[k_base + 0]);
        x1_arr[0] = *reinterpret_cast<const v4i*>(&s_q[k_base + 32]);
        x2_arr[0] = *reinterpret_cast<const v4i*>(&s_q[k_base + 64]);
        x3_arr[0] = *reinterpret_cast<const v4i*>(&s_q[k_base + 96]);
      } else {
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          x0_arr[t] = BLD(r_x, (x_row_off[t] + k_base + 0)  * 2, 0);
          x1_arr[t] = BLD(r_x, (x_row_off[t] + k_base + 32) * 2, 0);
          x2_arr[t] = BLD(r_x, (x_row_off[t] + k_base + 64) * 2, 0);
          x3_arr[t] = BLD(r_x, (x_row_off[t] + k_base + 96) * 2, 0);
        }
      }
      if constexpr (NMT == 1) {
        const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
        const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
        const v4s a4 = unpack_fp8x4_bf16(wa1.x), a5 = unpack_fp8x4_bf16(wa1.y);
        const v4s a6 = unpack_fp8x4_bf16(wa1.z), a7 = unpack_fp8x4_bf16(wa1.w);
        const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
        const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
        const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
        const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
        const v4i x0 = x0_arr[0], x1 = x1_arr[0], x2 = x2_arr[0], x3 = x3_arr[0];
        v4f p0 = mfma_bf16(s01(x0), a0, (v4f){0.f, 0.f, 0.f, 0.f}); p0 = mfma_bf16(s23(x0), a1, p0);
        v4f p1 = mfma_bf16(s01(x1), a2, (v4f){0.f, 0.f, 0.f, 0.f}); p1 = mfma_bf16(s23(x1), a3, p1);
        v4f p2 = mfma_bf16(s01(x2), a4, (v4f){0.f, 0.f, 0.f, 0.f}); p2 = mfma_bf16(s23(x2), a5, p2);
        v4f p3 = mfma_bf16(s01(x3), a6, (v4f){0.f, 0.f, 0.f, 0.f}); p3 = mfma_bf16(s23(x3), a7, p3);
        acc0[0] += p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];

        v4f q0 = mfma_bf16(s01(x0), b0, (v4f){0.f, 0.f, 0.f, 0.f}); q0 = mfma_bf16(s23(x0), b1, q0);
        v4f q1 = mfma_bf16(s01(x1), b2, (v4f){0.f, 0.f, 0.f, 0.f}); q1 = mfma_bf16(s23(x1), b3, q1);
        v4f q2 = mfma_bf16(s01(x2), b4, (v4f){0.f, 0.f, 0.f, 0.f}); q2 = mfma_bf16(s23(x2), b5, q2);
        v4f q3 = mfma_bf16(s01(x3), b6, (v4f){0.f, 0.f, 0.f, 0.f}); q3 = mfma_bf16(s23(x3), b7, q3);
        acc1[0] += q0 * ws[0] + q1 * ws[1] + q2 * ws[2] + q3 * ws[3];
      } else {
        {
          const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
          const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f p0 = mfma_bf16(s01(x0_arr[t]), a0, (v4f){0.f, 0.f, 0.f, 0.f}); p0 = mfma_bf16(s23(x0_arr[t]), a1, p0);
            v4f p1 = mfma_bf16(s01(x1_arr[t]), a2, (v4f){0.f, 0.f, 0.f, 0.f}); p1 = mfma_bf16(s23(x1_arr[t]), a3, p1);
            acc0[t] += p0 * ws[0] + p1 * ws[1];
          }
        }
        {
          const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
          const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f q0 = mfma_bf16(s01(x0_arr[t]), b0, (v4f){0.f, 0.f, 0.f, 0.f}); q0 = mfma_bf16(s23(x0_arr[t]), b1, q0);
            v4f q1 = mfma_bf16(s01(x1_arr[t]), b2, (v4f){0.f, 0.f, 0.f, 0.f}); q1 = mfma_bf16(s23(x1_arr[t]), b3, q1);
            acc1[t] += q0 * ws[0] + q1 * ws[1];
          }
        }
        {
          const v4s a4 = unpack_fp8x4_bf16(wa1.x), a5 = unpack_fp8x4_bf16(wa1.y);
          const v4s a6 = unpack_fp8x4_bf16(wa1.z), a7 = unpack_fp8x4_bf16(wa1.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f p2 = mfma_bf16(s01(x2_arr[t]), a4, (v4f){0.f, 0.f, 0.f, 0.f}); p2 = mfma_bf16(s23(x2_arr[t]), a5, p2);
            v4f p3 = mfma_bf16(s01(x3_arr[t]), a6, (v4f){0.f, 0.f, 0.f, 0.f}); p3 = mfma_bf16(s23(x3_arr[t]), a7, p3);
            acc0[t] += p2 * ws[2] + p3 * ws[3];
          }
        }
        {
          const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
          const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            v4f q2 = mfma_bf16(s01(x2_arr[t]), b4, (v4f){0.f, 0.f, 0.f, 0.f}); q2 = mfma_bf16(s23(x2_arr[t]), b5, q2);
            v4f q3 = mfma_bf16(s01(x3_arr[t]), b6, (v4f){0.f, 0.f, 0.f, 0.f}); q3 = mfma_bf16(s23(x3_arr[t]), b7, q3);
            acc1[t] += q2 * ws[2] + q3 * ws[3];
          }
        }
      }
      if (it == 0) {
        wa0 = wa0_p2[1]; wa1 = wa1_p2[1]; wb0 = wb0_p2[1]; wb1 = wb1_p2[1]; ws = ws_p2[1];
        kb = wave + WAVES_P2;
      }
    }

    const int head_tile = n16_2 & 31;
    for (int t = 0; t < NMT; t++) {
      if constexpr (IS_M1) {
        if (kg == 0) {
          red[wave][0][c] = acc0[0][0];
          red[wave][0][16 + c] = acc1[0][0];
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          red[wave][kg * 4 + r][c] = acc0[t][r];
          red[wave][kg * 4 + r][16 + c] = acc1[t][r];
        }
      }
      bar();
      if (tid < (IS_M1 ? 4 : 64)) {
        const int row = IS_M1 ? 0 : (tid >> 2);
        const int q   = tid & 3;
        const int m   = t * 16 + row;
        if (m < p.M) {
          float vals[8];
#pragma unroll
          for (int i = 0; i < 8; i++) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WAVES_P2; w++) s += red[w][row][q * 8 + i];
            vals[i] = s;
          }
          v4i pkt;
          uint32_t* ou = reinterpret_cast<uint32_t*>(&pkt);
          if (head_tile < 28) {
#pragma unroll
            for (int i = 0; i < 4; i++) ou[i] = f2bf2(vals[i * 2], vals[i * 2 + 1]);
          } else {
            const int64_t pos = p.pos_i64
                ? reinterpret_cast<const int64_t*>(p.positions)[m]
                : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[m];
            const int freq_off = (head_tile - 28) * 16 + q * 8;
            const float* fp = p.freqs_real + pos * 64 + freq_off;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              const float xr = bf2f(f2bf(vals[i * 2 + 0]));
              const float xi = bf2f(f2bf(vals[i * 2 + 1]));
              const float fr = fp[i * 2 + 0];
              const float fi = fp[i * 2 + 1];
              ou[i] = f2bf2(fmaf(xr, fr, -(xi * fi)), fmaf(xr, fi, xi * fr));
            }
          }
          *reinterpret_cast<v4i*>(p.q_out + (size_t)m * N2 + n16_2 * 16 + q * 8) = pkt;
        }
      }
      if (t + 1 < NMT) bar();
    }
  } else {
    for (int t = 0; t < NMT; t++) {
      bar();
      if (t + 1 < NMT) bar();
    }
  }

  // 100% mathematically race-free epoch advance on WG 0 (0 atomics, ~0.05 us):
  // WG 0 reaches here ONLY AFTER WQB_RDY == ep (proving all Q_WGS read ctl[0]).
  // Checking AF_OFF_KV_DONE[0..KV_WGS-1] (already == ep ~5 us earlier!) and spare alive flags
  // proves EVERY WG in the grid has already read p.ctl[0] before writing p.ctl[0] = ep + 1!
  if (b == 0 && wave == 0) {
    if (lane < KV_WGS) {
      unsigned f = (unsigned)BLD1(r_bank, (AF_OFF_KV_DONE + lane) * 4, A_SC1_LOC);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { af_trip(p, 4u); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, (AF_OFF_KV_DONE + lane) * 4, A_SC1_LOC);
      }
    }
    if constexpr (KV_WGS > 64) {
      if (lane + 64 < KV_WGS) {
        unsigned f = (unsigned)BLD1(r_bank, (AF_OFF_KV_DONE + lane + 64) * 4, A_SC1_LOC);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { af_trip(p, 5u); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, (AF_OFF_KV_DONE + lane + 64) * 4, A_SC1_LOC);
        }
      }
    }
    {
      const int n_spare = (TOTAL_WGS == 256)
          ? ((p.M <= 24) ? (2 * p.M) : p.M)
          : ((2 * p.M < 24) ? (2 * p.M) : 24);
      if (lane < n_spare) {
        unsigned f = (unsigned)BLD1(r_bank, (AF_OFF_SPARE_ALV + lane) * 4, A_SC1_LOC);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { af_trip(p, 6u); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, (AF_OFF_SPARE_ALV + lane) * 4, A_SC1_LOC);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) {
      BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1_LOC);
    }
  }
}

// ============================================================================
// 3c. 1-Launch 298-WG Fused M=1 Attention Front + Sparse Attention (SWA-128 / Dual-640)
// ============================================================================
// Overlaps ALL 8..40 KV-cache reads + FP8 dequant into LDS with wqkv_a + wq_b (9.5 us)!
// Cuts 17.6-18.2 us (2 launches) -> ~12.0 us (1 launch) -> saves ~5.6-6.2 us/layer on 32 layers!
template <int CTRL>
__device__ __forceinline__ float af_dpp_mov(float v) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, true));
}
__device__ __forceinline__ float af_max16(float v) {
  v = fmaxf(v, af_dpp_mov<0xB1>(v));
  v = fmaxf(v, af_dpp_mov<0x4E>(v));
  v = fmaxf(v, af_dpp_mov<0x124>(v));
  v = fmaxf(v, af_dpp_mov<0x128>(v));
  return v;
}
__device__ __forceinline__ float af_sum16(float v) {
  v += af_dpp_mov<0xB1>(v);
  v += af_dpp_mov<0x4E>(v);
  v += af_dpp_mov<0x124>(v);
  v += af_dpp_mov<0x128>(v);
  return v;
}
__device__ __forceinline__ float af_wave_max64(float v) {
  v = fmaxf(v, __shfl_xor(v, 1));
  v = fmaxf(v, __shfl_xor(v, 2));
  v = fmaxf(v, __shfl_xor(v, 4));
  v = fmaxf(v, __shfl_xor(v, 8));
  v = fmaxf(v, __shfl_xor(v, 16));
  v = fmaxf(v, __shfl_xor(v, 32));
  return v;
}
__device__ __forceinline__ v2i af_decode_fp8x4_sc(uint32_t word, v2f sc2) {
  const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(word, false) * sc2;
  const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(word, true) * sc2;
  const int p0 = (int)__builtin_amdgcn_perm(__float_as_uint(lo.y), __float_as_uint(lo.x), 0x07060302u);
  const int p1 = (int)__builtin_amdgcn_perm(__float_as_uint(hi.y), __float_as_uint(hi.x), 0x07060302u);
  return (v2i){p0, p1};
}
__device__ __forceinline__ void af_accum_fp16x8(v4i raw, float w, float acc[8]) {
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
  const float2 f0 = __half22float2(h2[0]);
  const float2 f1 = __half22float2(h2[1]);
  const float2 f2 = __half22float2(h2[2]);
  const float2 f3 = __half22float2(h2[3]);
  acc[0] = fmaf(f0.x, w, acc[0]); acc[1] = fmaf(f0.y, w, acc[1]);
  acc[2] = fmaf(f1.x, w, acc[2]); acc[3] = fmaf(f1.y, w, acc[3]);
  acc[4] = fmaf(f2.x, w, acc[4]); acc[5] = fmaf(f2.y, w, acc[5]);
  acc[6] = fmaf(f3.x, w, acc[6]); acc[7] = fmaf(f3.y, w, acc[7]);
}

// Dedicated 1-WG/CU (<=298 WGs <= 304 CUs) fused M=1 Attn-Front (qr=1280, SK=5) + Sparse-Attn (SWA-128 or Dual-640).
// Uses 100% lock-free monotonic flags in `p.af.bank` & `p.sa_bank` (ZERO global atomics, 0 spills!).
__global__ void __launch_bounds__(512, 2) dsv41_fp8_b32_attn_front_sa_m1_kernel(
    AttnFrontSaM1Params sp) {
  const AttnFrontFusedParams& p = sp.af;
  constexpr int QR = 1280;
  constexpr int SK = 5;
  constexpr int WAVES_P1 = 8;
  constexpr int WAVES_P2 = 5;
  constexpr int Q_TILES = 40;
  constexpr int Q_WGS = 200;
  constexpr int KV_WGS = 80;
  constexpr int N1 = QR + 512;
  constexpr int NCH_K2 = 10;
  constexpr int N2 = 8192;
  constexpr int A_SC1_LOC = 16;
  constexpr int SA_KV_STRIDE = 520;
  constexpr int SA_NOPE_V4 = 28;
  constexpr int SA_PACKED_V4 = 36;
  constexpr int SA_PACKED_U32 = 144;
  constexpr int SA_SCALE_U32 = 2;
  constexpr float LOG2E = 1.4426950408889634f;

  // sa_bank layout per parity bank (128 u32s):
  //   [0..63]  : per-split SA Stage 1 done epoch (== ep)
  //   [64]     : KV_STORED epoch (written by WG 257 after KVLayout.V4 store!)
  //   [65]     : Q_OUT_CNT atomic counter (target 256) — zeroed in obank by WG 0!
  //   [66..73] : 8 XCD-striped Q_OUT_RDY flags (at 66 + s) -> written by last WG of 0..255!
  //   [80..119]: per-split SA alive/done flags for race-free epoch advance
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;

  // Shared memory union: Attn-Front uses ~19 KB; Sparse-Attn uses ~21.5 KB -> 21.5 KB total (0 spills!).
  __shared__ unsigned s_ep;
  __shared__ union {
    struct {
      float red[WAVES_P1][16][32];
      uint16_t s_q[QR];
    } af;
    struct {
      uint16_t s_kv[16][SA_KV_STRIDE];
      float s_scores[4][16][16];
      uint16_t s_p[16][16];
      int64_t s_row_off[16];
      int64_t s_sc_off[16];
      uint8_t s_valid[16];
    } sa;
  } sm;

  if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1_LOC);
  bar();
  const unsigned ep = s_ep;
  const int par = (int)(ep & 1u);
  unsigned* const bank  = p.bank + par * AF_BANK_STRIDE;
  unsigned* const obank = p.bank + (par ^ 1) * AF_BANK_STRIDE;
  unsigned* const sbank  = sp.sa_bank + par * 128;
  unsigned* const sobank = sp.sa_bank + (par ^ 1) * 128;
  const auto r_bank  = rsrc(bank);
  const auto r_sbank = rsrc(sbank);

  if (b == 0 && tid == 0) {
    BST1(0, rsrc(obank), AF_OFF_QN_DONE * 4, A_SC1_LOC);
    BST1(0, rsrc(sobank), 65 * 4, A_SC1_LOC);
  }

  // ========================================================================
  // BRANCH A: Sparse Attention WGs (b >= 258, 8 or 40 WGs on FREE CUs!)
  //   1. Preload ALL KV tiles from HBM into LDS `sm.sa.s_kv` IN PARALLEL with Attn-Front!
  //   2. Wait on Q_OUT_RDY (~9.5 us) -> load q_reg from L2 -> QK MFMA -> Softmax -> PV MFMA -> Stage 2!
  // ========================================================================
  if (b >= 258) {
    // First 24 SA WGs (b=258..281) run the remaining 24 KV tiles (56..79) at t=0 IN PARALLEL
    // with WGs 0..255! Zero Phase-2 delay on b=200..223 and KV finishes in 4us (5.5us before qOut)!
    if (b < 282) {
      const int b2 = b - 2;  // 256..279 -> KV tiles 56..79!
      const int n32_l2 = (b2 - Q_WGS) / SK;
      const int sk2 = (b2 - Q_WGS) - n32_l2 * SK;
      const int n32_2 = Q_TILES + n32_l2;
      const int n16_2a = n32_2 * 2;
      const auto rw0b = rsrc(p.wqkv_w + (size_t)n16_2a * 40 * 2048);
      const auto rw1b = rsrc(p.wqkv_w + (size_t)(n16_2a + 1) * 40 * 2048);
      const auto rsb  = rsrc(p.wqkv_s + (size_t)n32_2 * (40 * 4));
      const auto r_xb = rsrc(p.x);
      const int kb2 = sk2 * 8 + wave;
      const int woff2 = kb2 * 2048 + lane * 16;
      const v4i wa0b = BLD(rw0b, woff2 + 0, 2), wa1b = BLD(rw0b, woff2 + 1024, 2);
      const v4i wb0b = BLD(rw1b, woff2 + 0, 2), wb1b = BLD(rw1b, woff2 + 1024, 2);
      const v4f wsb  = __builtin_bit_cast(v4f, BLD(rsb, kb2 * 16, 0));
      const int xk2 = (kb2 * 128 + kg * 8) * 2;
      const v4i x0b = BLD(r_xb, xk2 + 0, 0), x1b = BLD(r_xb, xk2 + 64, 0);
      const v4i x2b = BLD(r_xb, xk2 + 128, 0), x3b = BLD(r_xb, xk2 + 192, 0);
      v4f p0b = mfma_bf16(s01(x0b), unpack_fp8x4_bf16(wa0b.x), (v4f){0,0,0,0}); p0b = mfma_bf16(s23(x0b), unpack_fp8x4_bf16(wa0b.y), p0b);
      v4f p1b = mfma_bf16(s01(x1b), unpack_fp8x4_bf16(wa0b.z), (v4f){0,0,0,0}); p1b = mfma_bf16(s23(x1b), unpack_fp8x4_bf16(wa0b.w), p1b);
      v4f p2b = mfma_bf16(s01(x2b), unpack_fp8x4_bf16(wa1b.x), (v4f){0,0,0,0}); p2b = mfma_bf16(s23(x2b), unpack_fp8x4_bf16(wa1b.y), p2b);
      v4f p3b = mfma_bf16(s01(x3b), unpack_fp8x4_bf16(wa1b.z), (v4f){0,0,0,0}); p3b = mfma_bf16(s23(x3b), unpack_fp8x4_bf16(wa1b.w), p3b);
      const v4f acc0b = p0b * wsb[0] + p1b * wsb[1] + p2b * wsb[2] + p3b * wsb[3];
      v4f q0b = mfma_bf16(s01(x0b), unpack_fp8x4_bf16(wb0b.x), (v4f){0,0,0,0}); q0b = mfma_bf16(s23(x0b), unpack_fp8x4_bf16(wb0b.y), q0b);
      v4f q1b = mfma_bf16(s01(x1b), unpack_fp8x4_bf16(wb0b.z), (v4f){0,0,0,0}); q1b = mfma_bf16(s23(x1b), unpack_fp8x4_bf16(wb0b.w), q1b);
      v4f q2b = mfma_bf16(s01(x2b), unpack_fp8x4_bf16(wb1b.x), (v4f){0,0,0,0}); q2b = mfma_bf16(s23(x2b), unpack_fp8x4_bf16(wb1b.y), q2b);
      v4f q3b = mfma_bf16(s01(x3b), unpack_fp8x4_bf16(wb1b.z), (v4f){0,0,0,0}); q3b = mfma_bf16(s23(x3b), unpack_fp8x4_bf16(wb1b.w), q3b);
      const v4f acc1b = q0b * wsb[0] + q1b * wsb[1] + q2b * wsb[2] + q3b * wsb[3];
      if (kg == 0) { sm.af.red[wave][0][c] = acc0b[0]; sm.af.red[wave][0][16 + c] = acc1b[0]; }
      bar();
      if (wave == 0) {
        if (lane < 8) {
          v4f outv;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) s += sm.af.red[w][0][lane * 4 + i];
            outv[i] = s;
          }
          const uint32_t off = (uint32_t)(((size_t)sk2 * N1 + n16_2a * 16 + lane * 4) * 4);
          BST4(__builtin_bit_cast(v4i, outv), rsrc(p.partial), off, A_SC1_LOC);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) BST1((int)ep, r_bank, (AF_OFF_KV_DONE + (b2 - Q_WGS)) * 4, A_SC1_LOC);
      }
      bar();
    }
    const int split = b - 258;
    const int total_splits = sp.splits1 + sp.splits2;
    if (split >= total_splits) return;
    const int eff_len1 = (sp.swa_topk_len != nullptr) ? min(sp.K1, max(0, sp.swa_topk_len[0])) : sp.K1;
    const int eff_len2 = (sp.splits2 > 0)
        ? ((sp.extra_topk_len != nullptr) ? min(sp.K2, max(0, sp.extra_topk_len[0])) : sp.K2)
        : 0;
    const int n_act1 = min(sp.splits1, (eff_len1 + 15) >> 4);
    const int n_act2 = min(sp.splits2, (eff_len2 + 15) >> 4);
    const int n_active = n_act1 + n_act2;
    const bool is_extra = (split >= sp.splits1);
    const int local_split = is_extra ? (split - sp.splits1) : split;
    const int eff_len = is_extra ? eff_len2 : eff_len1;
    const int k_start = local_split * 16;
    const int k_end = min(k_start + 16, eff_len);

    const bool boost_empty = (sp.splits1 >= 8) && (n_active > 0) && (n_active < 8);
    const int n_part = boost_empty ? (8 + n_act2) : n_active;
    const int n_red = (n_part >= 16) ? 16 : ((n_part >= 8) ? 8 : ((n_part >= 4) ? 4 : ((n_part >= 2) ? 2 : 1)));
    const uint64_t m1 = (n_act1 > 0) ? ((1ull << n_act1) - 1ull) : 0ull;
    const uint64_t m2 = (n_act2 > 0) ? (((1ull << n_act2) - 1ull) << sp.splits1) : 0ull;
    const uint64_t active_mask = m1 | m2;

    bool has_work = (k_start < k_end);
    bool join_s2 = has_work || (boost_empty && split < 8);
    if (!join_s2) {
      if (n_active == 0 && split == 0) {
        if (wave < 4) {
          v4i* out_v4 = reinterpret_cast<v4i*>(sp.out);
          const v4i z = {0, 0, 0, 0};
#pragma unroll
          for (int i = 0; i < 4; i++) out_v4[i * 256 + tid] = z;
        }
        if (wave < 4) {
          const unsigned tgt = ep | 0x80000000u;
          const uint32_t foff = (uint32_t)((AF_OFF_Q_DONE + tid) * 4);
          unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
          for (int spin = 0; f != tgt; spin++) {
            if (spin > (1 << 22)) { af_trip(p, 18u); break; }
            if (spin >= 64) __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
          }
        }
        if (tid == 0) {
          unsigned kvr = (unsigned)BLD1(r_sbank, 64 * 4, A_SC1_LOC);
          for (int spin = 0; kvr != ep; spin++) {
            if (spin > (1 << 22)) { af_trip(p, 19u); break; }
            if (spin >= 64) __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            kvr = (unsigned)BLD1(r_sbank, 64 * 4, A_SC1_LOC);
          }
        }
        bar();
        if (tid == 0) BST1((int)ep, r_sbank, (80 + split) * 4, A_SC1_LOC);
        if (wave == 0) {
          if (lane < total_splits) {
            unsigned f = (unsigned)BLD1(r_sbank, (uint32_t)((80 + lane) * 4), A_SC1_LOC);
            for (int spin = 0; f != ep; spin++) {
              if (spin > (1 << 22)) { af_trip(p, 20u); break; }
              if (spin >= 64) __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              f = (unsigned)BLD1(r_sbank, (uint32_t)((80 + lane) * 4), A_SC1_LOC);
            }
          }
          if (lane == 0) BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1_LOC);
        }
        return;
      }
      if (tid == 0) BST1((int)ep, r_sbank, (80 + split) * 4, A_SC1_LOC);
      return;
    }
    const auto r_lse_m = rsrc(sp.part_lse);
    const auto r_po_m  = rsrc(reinterpret_cast<__half*>(sp.part_o));
    const int d_base = wave * 128;
    const bool skip_own_heads = (n_red == 8 && n_active == 8 && active_mask == 0xFFull);

    if (has_work) {
      bool has_new_kv = false;
      if (!is_extra) {
        bool hit_new = false;
        if (tid < 16) {
          const int pos = k_start + tid;
          if (pos < k_end && sp.swa_indices[pos] == p.swa_loc[0]) hit_new = true;
        }
        const uint64_t hm = __ballot(hit_new);
        if (wave == 0 && lane == 0) sm.sa.s_p[0][0] = (hm != 0ull) ? 1u : 0u;
        bar();
        has_new_kv = (sm.sa.s_p[0][0] != 0u);
        if (has_new_kv) {
          if (tid == 0) {
            unsigned kvr = (unsigned)BLD1(r_sbank, 64 * 4, A_SC1_LOC);
            for (int spin = 0; kvr != ep; spin++) {
              if (spin > (1 << 22)) { af_trip(p, 10u); break; }
              if (spin >= 64) __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              kvr = (unsigned)BLD1(r_sbank, 64 * 4, A_SC1_LOC);
            }
          }
          bar();
          inv_l1();
        }
      }
      const int32_t* indices_ptr = is_extra ? sp.extra_indices : sp.swa_indices;
      const uint32_t* k_cache = is_extra ? sp.extra_k_cache : sp.swa_k_cache;
      const int page_size = is_extra ? sp.page_size2 : sp.page_size1;
      const int page_stride_u32 = is_extra ? sp.page_stride_u32_2 : sp.page_stride_u32_1;
      const int scale_base_u32 = page_size * SA_PACKED_U32;
      const bool ps_pow2 = (page_size & (page_size - 1)) == 0;
      const int ps_shift = __ffs(page_size) - 1;
      const int ps_mask = page_size - 1;

      if (tid < 16) {
        const int pos = k_start + tid;
        const int32_t slot = (pos < k_end) ? indices_ptr[pos] : -1;
        const bool valid = (slot >= 0);
        sm.sa.s_valid[tid] = valid ? 1u : 0u;
        if (valid) {
          const int blk = ps_pow2 ? (slot >> ps_shift) : (slot / page_size);
          const int off = ps_pow2 ? (slot & ps_mask) : (slot - blk * page_size);
          const int64_t page_off = static_cast<int64_t>(blk) * page_stride_u32;
          sm.sa.s_row_off[tid] = page_off + off * SA_PACKED_U32;
          sm.sa.s_sc_off[tid] = page_off + scale_base_u32 + off * SA_SCALE_U32;
        } else {
          sm.sa.s_row_off[tid] = 0;
          sm.sa.s_sc_off[tid] = 0;
        }
      }
      bar();
      if (wave < 4) {
        const int w_base = wave * 144;
        const int idx0 = w_base + lane;
        const int ki0 = (idx0 * 1821) >> 16;
        const int wi0 = idx0 - ki0 * SA_PACKED_V4;
        const int idx1 = w_base + 64 + lane;
        const int ki1 = (idx1 * 1821) >> 16;
        const int wi1 = idx1 - ki1 * SA_PACKED_V4;
        const bool v0 = (sm.sa.s_valid[ki0] != 0u);
        const bool v1 = (sm.sa.s_valid[ki1] != 0u);
        const uint32_t* p_r0 = k_cache + sm.sa.s_row_off[ki0] + wi0 * 4;
        const uint32_t* p_r1 = k_cache + sm.sa.s_row_off[ki1] + wi1 * 4;
        const int t0 = wi0 >> 2;
        const int t1 = wi1 >> 2;
        const uint32_t* p_s0 = k_cache + sm.sa.s_sc_off[ki0] + (t0 >> 2);
        const uint32_t* p_s1 = k_cache + sm.sa.s_sc_off[ki1] + (t1 >> 2);
        v4i raw0, raw1;
        uint32_t scw0 = 0u, scw1 = 0u;
        if (has_new_kv) {
          asm volatile(
              "global_load_dwordx4 %0, %2, off sc1\n"
              "global_load_dwordx4 %1, %3, off sc1\n"
              : "=&v"(raw0), "=&v"(raw1) : "v"(p_r0), "v"(p_r1) : "memory");
          if (wi0 < SA_NOPE_V4 && v0) asm volatile("global_load_dword %0, %1, off sc1" : "=v"(scw0) : "v"(p_s0) : "memory");
          if (wi1 < SA_NOPE_V4 && v1) asm volatile("global_load_dword %0, %1, off sc1" : "=v"(scw1) : "v"(p_s1) : "memory");
        } else {
          raw0 = *reinterpret_cast<const v4i*>(p_r0);
          raw1 = *reinterpret_cast<const v4i*>(p_r1);
          scw0 = (wi0 < SA_NOPE_V4 && v0) ? *p_s0 : 0u;
          scw1 = (wi1 < SA_NOPE_V4 && v1) ? *p_s1 : 0u;
        }
        v4i raw2 = {0, 0, 0, 0};
        uint32_t scw2 = 0u;
        int ki2 = 0, wi2 = 0, t2 = 0;
        bool v2 = false;
        if (lane < 16) {
          const int idx2 = w_base + 128 + lane;
          ki2 = (idx2 * 1821) >> 16;
          wi2 = idx2 - ki2 * SA_PACKED_V4;
          v2 = (sm.sa.s_valid[ki2] != 0u);
          t2 = wi2 >> 2;
          const uint32_t* p_r2 = k_cache + sm.sa.s_row_off[ki2] + wi2 * 4;
          const uint32_t* p_s2 = k_cache + sm.sa.s_sc_off[ki2] + (t2 >> 2);
          if (has_new_kv) {
            asm volatile("global_load_dwordx4 %0, %1, off sc1" : "=v"(raw2) : "v"(p_r2) : "memory");
            if (wi2 < SA_NOPE_V4 && v2) asm volatile("global_load_dword %0, %1, off sc1" : "=v"(scw2) : "v"(p_s2) : "memory");
          } else {
            raw2 = *reinterpret_cast<const v4i*>(p_r2);
            scw2 = (wi2 < SA_NOPE_V4 && v2) ? *p_s2 : 0u;
          }
        }
        if (has_new_kv) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        auto st_kv = [&](v4i raw, int ki, int wi_v4, bool valid, uint32_t sc_u8) {
          if (wi_v4 < SA_NOPE_V4) {
            const int d0 = wi_v4 * 16;
            if (!valid || sc_u8 == 0u) {
              const v4i z = {0, 0, 0, 0};
              *reinterpret_cast<v4i*>(&sm.sa.s_kv[ki][d0]) = z;
              *reinterpret_cast<v4i*>(&sm.sa.s_kv[ki][d0 + 8]) = z;
              return;
            }
            const float sc = __uint_as_float(sc_u8 << 23);
            const v2f sc2 = {sc, sc};
            const v2i b0 = af_decode_fp8x4_sc((uint32_t)raw[0], sc2);
            const v2i b1 = af_decode_fp8x4_sc((uint32_t)raw[1], sc2);
            *reinterpret_cast<v4i*>(&sm.sa.s_kv[ki][d0]) = (v4i){b0[0], b0[1], b1[0], b1[1]};
            const v2i b2 = af_decode_fp8x4_sc((uint32_t)raw[2], sc2);
            const v2i b3 = af_decode_fp8x4_sc((uint32_t)raw[3], sc2);
            *reinterpret_cast<v4i*>(&sm.sa.s_kv[ki][d0 + 8]) = (v4i){b2[0], b2[1], b3[0], b3[1]};
          } else {
            const int d0 = 448 + (wi_v4 - SA_NOPE_V4) * 8;
            *reinterpret_cast<v4i*>(&sm.sa.s_kv[ki][d0]) = valid ? raw : (v4i){0, 0, 0, 0};
          }
        };
        st_kv(raw0, ki0, wi0, v0, (scw0 >> ((t0 & 3) * 8)) & 0xFFu);
        st_kv(raw1, ki1, wi1, v1, (scw1 >> ((t1 & 3) * 8)) & 0xFFu);
        if (lane < 16) st_kv(raw2, ki2, wi2, v2, (scw2 >> ((t2 & 3) * 8)) & 0xFFu);
      }
      // Each wave w in 0..3 needs ONLY its own D-slice of q_out (d_base=w*128 -> 64 WGs h*16+w*4+{0..3})!
      // Zero WG 256 relay hop! Wait for s_kv LDS store via bar() FIRST (overlapped while waiting on q_out!)
      bar();
      if (wave < 4) {
        const unsigned tgt = ep | 0x80000000u;
        const int h_poll = lane >> 2;  // 0..15
        const int t_poll = lane & 3;   // 0..3
        const int wg_poll = h_poll * 16 + wave * 4 + t_poll;
        const uint32_t foff = (uint32_t)((AF_OFF_Q_DONE + wg_poll) * 4);
        unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
        for (int spin = 0; f != tgt; spin++) {
          if (spin > (1 << 22)) { af_trip(p, 11u); break; }
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
        }
        inv_l1();
        const auto r_q = rsrc(p.q_out);
        const uint32_t q_row_b = (uint32_t)((c * 512 + d_base + kg * 4) * 2);
        v2i q2_arr[8];
#pragma unroll
        for (int t = 0; t < 8; t++) {
          q2_arr[t] = BLD2(r_q, q_row_b + (uint32_t)(t * 32), A_SC1_LOC);
        }
        v4f s_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int t = 0; t < 8; t++) {
          const v4s k_b = *reinterpret_cast<const v4s*>(&sm.sa.s_kv[c][d_base + t * 16 + kg * 4]);
          s_acc = mfma_bf16(__builtin_bit_cast(v4s, q2_arr[t]), k_b, s_acc);
        }
#pragma unroll
        for (int r = 0; r < 4; r++) sm.sa.s_scores[wave][kg * 4 + r][c] = s_acc[r];
      }
      bar();

      float inv_l[4];
      if (wave < 4) {
        const float sm_scale_log2e = sp.sm_scale * LOG2E;
        const bool key_valid = (sm.sa.s_valid[c] != 0u);
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int h = kg * 4 + r;
          const float s_tot = sm.sa.s_scores[0][h][c] + sm.sa.s_scores[1][h][c]
                            + sm.sa.s_scores[2][h][c] + sm.sa.s_scores[3][h][c];
          const float s_val = key_valid ? (s_tot * sm_scale_log2e) : -INFINITY;
          const float m_tile = af_max16(s_val);
          const float p_val = (key_valid && m_tile != -INFINITY) ? __builtin_amdgcn_exp2f(s_val - m_tile) : 0.f;
          const float l_tile = af_sum16(p_val);
          inv_l[r] = (l_tile > 0.f) ? (1.f / l_tile) : 0.f;
          if (wave == 0) {
            sm.sa.s_p[h][c] = f2bf(p_val);
            if (c == 0) {
              const float lse_val = (l_tile > 0.f) ? (m_tile + log2f(l_tile)) : -INFINITY;
              BST1(__float_as_int(lse_val), r_lse_m, (uint32_t)((h * total_splits + split) * 4), A_SC1_LOC);
            }
          }
        }
      }
      bar();

      if (wave < 4) {
        const v4s p_a = *reinterpret_cast<const v4s*>(&sm.sa.s_p[c][kg * 4]);
        v4f o_acc[8];
#pragma unroll
        for (int t = 0; t < 8; t++) {
          const int col = d_base + t * 16 + c;
          const v4s v_b = {
            (short)sm.sa.s_kv[kg * 4 + 0][col], (short)sm.sa.s_kv[kg * 4 + 1][col],
            (short)sm.sa.s_kv[kg * 4 + 2][col], (short)sm.sa.s_kv[kg * 4 + 3][col],
          };
          o_acc[t] = mfma_bf16(p_a, v_b, (v4f){0.f, 0.f, 0.f, 0.f});
        }
        __builtin_amdgcn_wave_barrier();
        const int d8_w = d_base + c * 8;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int h = kg * 4 + r;
          const float il = inv_l[r];
#pragma unroll
          for (int t = 0; t < 8; t++) {
            sm.sa.s_kv[h][d_base + t * 16 + c] = __half_as_ushort(__float2half(o_acc[t][r] * il));
          }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int h = i * 4 + kg;
          if (!skip_own_heads || (h >> 1) != split) {
            const uint32_t byte_off = (uint32_t)(((h * total_splits + split) * 512 + d8_w) * 2);
            BST4(*reinterpret_cast<const v4i*>(&sm.sa.s_kv[h][d8_w]), r_po_m, byte_off, A_SC1_LOC);
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      }
      bar();
    }

    // Lock-free Stage 2 finish (ZERO atomics! Reducers are splits 0..n_red-1!)
    if (tid == 0) BST1((int)ep, r_sbank, (uint32_t)(split * 4), A_SC1_LOC);
    if (split >= n_red) {
      if (tid == 0) BST1((int)ep, r_sbank, (uint32_t)((80 + split) * 4), A_SC1_LOC);
      return;
    }
    if (wave < 4) {
      const bool is_poll = (((active_mask >> lane) & 1ull) != 0ull);
      const uint32_t poff = (uint32_t)(lane * 4);
      bool done = !is_poll;
      if (is_poll) done = ((unsigned)BLD1(r_sbank, poff, A_SC1_LOC) == ep);
      for (int spin = 0; __ballot(!done) != 0ull; spin++) {
        if (spin > (1 << 22)) { af_trip(p, 12u); break; }
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        if (!done) done = ((unsigned)BLD1(r_sbank, poff, A_SC1_LOC) == ep);
      }
    }
    bar();
    inv_l1();

    auto compute_scale = [&](int h, float max_lse, float sum_exp) -> float {
      if (sp.attn_sink != nullptr) {
        const float sink_log2 = sp.attn_sink[h] * LOG2E;
        const float row_lse = max_lse + log2f(sum_exp);
        const float m_tot = fmaxf(row_lse, sink_log2);
        const float denom_lse = m_tot + log2f(__builtin_amdgcn_exp2f(row_lse - m_tot) + __builtin_amdgcn_exp2f(sink_log2 - m_tot));
        return __builtin_amdgcn_exp2f(max_lse - denom_lse);
      }
      return 1.f / sum_exp;
    };

    const int d0 = lane * 8;
    if (n_red == 16) {
      const int h = split;
      const int h_lse_base = h * total_splits;
      v4i* out_v4 = reinterpret_cast<v4i*>(sp.out + h * 512 + d0);
      float max_lse = -INFINITY, sum_exp = 0.f;
      bool all_empty = true;
      float acc[8] = {0,0,0,0,0,0,0,0};
      float* sh = reinterpret_cast<float*>(&sm.sa.s_kv[0][0]);
      if (wave < 4) {
        const bool in_mask = (((active_mask >> lane) & 1ull) != 0ull);
        const float my_lse = in_mask ? __int_as_float(BLD1(r_lse_m, (uint32_t)((h_lse_base + lane) * 4), A_SC1_LOC)) : -INFINITY;
        constexpr uint64_t W0_MASK = 0x1111111111111111ull;
        uint64_t pre_mask = active_mask & (W0_MASK << wave);
        int ps0 = -1, ps1 = -1, ps2 = -1, ps3 = -1;
        v4i pr0 = {0,0,0,0}, pr1 = {0,0,0,0}, pr2 = {0,0,0,0}, pr3 = {0,0,0,0};
        if (pre_mask) { ps0 = __ffsll((long long)pre_mask) - 1; pre_mask &= (pre_mask - 1ull); pr0 = BLD(r_po_m, (uint32_t)(((h_lse_base + ps0) * 512 + d0) * 2), A_SC1_LOC); }
        if (pre_mask) { ps1 = __ffsll((long long)pre_mask) - 1; pre_mask &= (pre_mask - 1ull); pr1 = BLD(r_po_m, (uint32_t)(((h_lse_base + ps1) * 512 + d0) * 2), A_SC1_LOC); }
        if (pre_mask) { ps2 = __ffsll((long long)pre_mask) - 1; pre_mask &= (pre_mask - 1ull); pr2 = BLD(r_po_m, (uint32_t)(((h_lse_base + ps2) * 512 + d0) * 2), A_SC1_LOC); }
        if (pre_mask) { ps3 = __ffsll((long long)pre_mask) - 1; pre_mask &= (pre_mask - 1ull); pr3 = BLD(r_po_m, (uint32_t)(((h_lse_base + ps3) * 512 + d0) * 2), A_SC1_LOC); }
        max_lse = af_wave_max64(my_lse);
        all_empty = (max_lse == -INFINITY);
        const bool my_ok = !all_empty && (my_lse > -INFINITY);
        const float my_w = my_ok ? __builtin_amdgcn_exp2f(my_lse - max_lse) : 0.f;
        sum_exp = all_empty ? 0.f : wave_sum64_b32(my_w);
        const uint64_t full_mask = __ballot(my_ok);
        if (!all_empty) {
          if (ps0 >= 0 && ((full_mask >> ps0) & 1ull)) af_accum_fp16x8(pr0, __shfl(my_w, ps0), acc);
          if (ps1 >= 0 && ((full_mask >> ps1) & 1ull)) af_accum_fp16x8(pr1, __shfl(my_w, ps1), acc);
          if (ps2 >= 0 && ((full_mask >> ps2) & 1ull)) af_accum_fp16x8(pr2, __shfl(my_w, ps2), acc);
          if (ps3 >= 0 && ((full_mask >> ps3) & 1ull)) af_accum_fp16x8(pr3, __shfl(my_w, ps3), acc);
          uint64_t rem = full_mask & pre_mask;
          while (rem != 0ull) {
            const int s0 = __ffsll((long long)rem) - 1; rem &= (rem - 1ull);
            const v4i r0 = BLD(r_po_m, (uint32_t)(((h_lse_base + s0) * 512 + d0) * 2), A_SC1_LOC);
            if (!rem) { af_accum_fp16x8(r0, __shfl(my_w, s0), acc); break; }
            const int s1 = __ffsll((long long)rem) - 1; rem &= (rem - 1ull);
            const v4i r1 = BLD(r_po_m, (uint32_t)(((h_lse_base + s1) * 512 + d0) * 2), A_SC1_LOC);
            if (!rem) { af_accum_fp16x8(r0, __shfl(my_w, s0), acc); af_accum_fp16x8(r1, __shfl(my_w, s1), acc); break; }
            const int s2 = __ffsll((long long)rem) - 1; rem &= (rem - 1ull);
            const v4i r2 = BLD(r_po_m, (uint32_t)(((h_lse_base + s2) * 512 + d0) * 2), A_SC1_LOC);
            if (!rem) { af_accum_fp16x8(r0, __shfl(my_w, s0), acc); af_accum_fp16x8(r1, __shfl(my_w, s1), acc); af_accum_fp16x8(r2, __shfl(my_w, s2), acc); break; }
            const int s3 = __ffsll((long long)rem) - 1; rem &= (rem - 1ull);
            const v4i r3 = BLD(r_po_m, (uint32_t)(((h_lse_base + s3) * 512 + d0) * 2), A_SC1_LOC);
            af_accum_fp16x8(r0, __shfl(my_w, s0), acc); af_accum_fp16x8(r1, __shfl(my_w, s1), acc);
            af_accum_fp16x8(r2, __shfl(my_w, s2), acc); af_accum_fp16x8(r3, __shfl(my_w, s3), acc);
          }
        }
        if (wave > 0) {
          const int bi = ((wave - 1) * 64 + lane) * 8;
#pragma unroll
          for (int k = 0; k < 8; k++) sh[bi + k] = acc[k];
        }
      }
      bar();
      if (wave == 0) {
        if (all_empty) {
          *out_v4 = (v4i){0,0,0,0};
        } else {
#pragma unroll
          for (int w = 0; w < 3; w++) {
            const int bi = (w * 64 + lane) * 8;
#pragma unroll
            for (int k = 0; k < 8; k++) acc[k] += sh[bi + k];
          }
          const float sc = compute_scale(h, max_lse, sum_exp);
          uint16_t o8[8];
#pragma unroll
          for (int k = 0; k < 8; k++) o8[k] = f2bf(acc[k] * sc);
          *out_v4 = *reinterpret_cast<const v4i*>(o8);
        }
      }
    } else if (n_red == 8) {
      if (skip_own_heads && active_mask == 0xFFull) {
        if (wave < 4) {
          const int h_loc = wave >> 1;
          const int half = wave & 1;
          const int h = split * 2 + h_loc;
          const int h_lse_base = h * total_splits;
          const int d0_4 = half * 256 + lane * 4;
          const int s1 = (split + 1) & 7, s2 = (split + 2) & 7, s3 = (split + 3) & 7;
          const int s4 = (split + 4) & 7, s5 = (split + 5) & 7, s6 = (split + 6) & 7, s7 = (split + 7) & 7;
          const float my_lse = (lane < 8) ? __int_as_float(BLD1(r_lse_m, (uint32_t)((h_lse_base + lane) * 4), A_SC1_LOC)) : -INFINITY;
          const v2i r1 = BLD2(r_po_m, (uint32_t)(((h_lse_base + s1) * 512 + d0_4) * 2), A_SC1_LOC);
          const v2i r2 = BLD2(r_po_m, (uint32_t)(((h_lse_base + s2) * 512 + d0_4) * 2), A_SC1_LOC);
          const v2i r3 = BLD2(r_po_m, (uint32_t)(((h_lse_base + s3) * 512 + d0_4) * 2), A_SC1_LOC);
          const v2i r4 = BLD2(r_po_m, (uint32_t)(((h_lse_base + s4) * 512 + d0_4) * 2), A_SC1_LOC);
          const v2i r5 = BLD2(r_po_m, (uint32_t)(((h_lse_base + s5) * 512 + d0_4) * 2), A_SC1_LOC);
          const v2i r6 = BLD2(r_po_m, (uint32_t)(((h_lse_base + s6) * 512 + d0_4) * 2), A_SC1_LOC);
          const v2i r7 = BLD2(r_po_m, (uint32_t)(((h_lse_base + s7) * 512 + d0_4) * 2), A_SC1_LOC);
          const v2i own = *reinterpret_cast<const v2i*>(&sm.sa.s_kv[h][d0_4]);
          const float max_lse = af_wave_max64(my_lse);
          v2i* out_v2 = reinterpret_cast<v2i*>(sp.out + h * 512 + d0_4);
          if (max_lse == -INFINITY) {
            *out_v2 = (v2i){0, 0};
          } else {
            const float my_w = (my_lse > -INFINITY) ? __builtin_amdgcn_exp2f(my_lse - max_lse) : 0.f;
            const float sum_exp = wave_sum64_b32(my_w);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            auto acc4 = [&](v2i r, float w) {
              const __half2* h2 = reinterpret_cast<const __half2*>(&r);
              const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
              a0 = fmaf(f0.x, w, a0); a1 = fmaf(f0.y, w, a1); a2 = fmaf(f1.x, w, a2); a3 = fmaf(f1.y, w, a3);
            };
            acc4(own, __shfl(my_w, split)); acc4(r1, __shfl(my_w, s1)); acc4(r2, __shfl(my_w, s2)); acc4(r3, __shfl(my_w, s3));
            acc4(r4, __shfl(my_w, s4)); acc4(r5, __shfl(my_w, s5)); acc4(r6, __shfl(my_w, s6)); acc4(r7, __shfl(my_w, s7));
            const float sc = compute_scale(h, max_lse, sum_exp);
            uint16_t o4[4] = {f2bf(a0 * sc), f2bf(a1 * sc), f2bf(a2 * sc), f2bf(a3 * sc)};
            *out_v2 = *reinterpret_cast<const v2i*>(o4);
          }
        }
      } else {
        const int h_loc = wave >> 1;
        const int half = wave & 1;
        const int h = split * 2 + h_loc;
        const int h_lse_base = h * total_splits;
        float max_lse = -INFINITY, sum_exp = 0.f;
        bool all_empty = true;
        float acc[8] = {0,0,0,0,0,0,0,0};
        float* sh = reinterpret_cast<float*>(&sm.sa.s_kv[0][0]);
        if (wave < 4) {
          const bool in_mask = (((active_mask >> lane) & 1ull) != 0ull);
          const float my_lse = in_mask ? __int_as_float(BLD1(r_lse_m, (uint32_t)((h_lse_base + lane) * 4), A_SC1_LOC)) : -INFINITY;
          max_lse = af_wave_max64(my_lse);
          all_empty = (max_lse == -INFINITY);
          const bool my_ok = !all_empty && (my_lse > -INFINITY);
          const float my_w = my_ok ? __builtin_amdgcn_exp2f(my_lse - max_lse) : 0.f;
          sum_exp = all_empty ? 0.f : wave_sum64_b32(my_w);
          const uint64_t full_mask = __ballot(my_ok);
          constexpr uint64_t EVEN_MASK = 0x5555555555555555ull;
          uint64_t my_mask = full_mask & (EVEN_MASK << half);
          while (my_mask != 0ull) {
            const int s0 = __ffsll((long long)my_mask) - 1; my_mask &= (my_mask - 1ull);
            const v4i r0 = BLD(r_po_m, (uint32_t)(((h_lse_base + s0) * 512 + d0) * 2), A_SC1_LOC);
            af_accum_fp16x8(r0, __shfl(my_w, s0), acc);
          }
          if (half == 1) {
            const int bi = (h_loc * 64 + lane) * 8;
#pragma unroll
            for (int k = 0; k < 8; k++) sh[bi + k] = acc[k];
          }
        }
        bar();
        if (wave < 4 && half == 0) {
          v4i* out_v4 = reinterpret_cast<v4i*>(sp.out + h * 512 + d0);
          if (all_empty) {
            *out_v4 = (v4i){0,0,0,0};
          } else {
            const int bi = (h_loc * 64 + lane) * 8;
#pragma unroll
            for (int k = 0; k < 8; k++) acc[k] += sh[bi + k];
            const float sc = compute_scale(h, max_lse, sum_exp);
            uint16_t o8[8];
#pragma unroll
            for (int k = 0; k < 8; k++) o8[k] = f2bf(acc[k] * sc);
            *out_v4 = *reinterpret_cast<const v4i*>(o8);
          }
        }
      }
    } else if (wave < 4) {
      const int heads_per_wg = 16 / n_red;
      for (int h_loc = wave; h_loc < heads_per_wg; h_loc += 4) {
        const int h = split * heads_per_wg + h_loc;
        const int h_lse_base = h * total_splits;
        v4i* out_v4 = reinterpret_cast<v4i*>(sp.out + h * 512 + d0);
        const bool in_mask = (((active_mask >> lane) & 1ull) != 0ull);
        const float my_lse = in_mask ? __int_as_float(BLD1(r_lse_m, (uint32_t)((h_lse_base + lane) * 4), A_SC1_LOC)) : -INFINITY;
        const float max_lse = af_wave_max64(my_lse);
        if (max_lse == -INFINITY) { *out_v4 = (v4i){0,0,0,0}; continue; }
        const bool my_ok = (my_lse > -INFINITY);
        const float my_w = my_ok ? __builtin_amdgcn_exp2f(my_lse - max_lse) : 0.f;
        const float sum_exp = wave_sum64_b32(my_w);
        uint64_t my_mask = __ballot(my_ok);
        float acc[8] = {0,0,0,0,0,0,0,0};
        while (my_mask != 0ull) {
          const int s0 = __ffsll((long long)my_mask) - 1; my_mask &= (my_mask - 1ull);
          const v4i r0 = BLD(r_po_m, (uint32_t)(((h_lse_base + s0) * 512 + d0) * 2), A_SC1_LOC);
          af_accum_fp16x8(r0, __shfl(my_w, s0), acc);
        }
        const float sc = compute_scale(h, max_lse, sum_exp);
        uint16_t o8[8];
#pragma unroll
        for (int k = 0; k < 8; k++) o8[k] = f2bf(acc[k] * sc);
        *out_v4 = *reinterpret_cast<const v4i*>(o8);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) BST1((int)ep, r_sbank, (uint32_t)((80 + split) * 4), A_SC1_LOC);
    if (split == 0 && wave == 0) {
      if (lane < total_splits) {
        unsigned f = (unsigned)BLD1(r_sbank, (uint32_t)((80 + lane) * 4), A_SC1_LOC);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { af_trip(p, 20u); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_sbank, (uint32_t)((80 + lane) * 4), A_SC1_LOC);
        }
      }
      if (lane == 0) {
        unsigned kvr = (unsigned)BLD1(r_sbank, 64 * 4, A_SC1_LOC);
        for (int spin = 0; kvr != ep; spin++) {
          if (spin > (1 << 22)) { af_trip(p, 21u); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          kvr = (unsigned)BLD1(r_sbank, 64 * 4, A_SC1_LOC);
        }
        BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1_LOC);
      }
    }
    return;
  }

  // ========================================================================
  // BRANCH B: Attn-Front WGs (b = 0..257, 100% identical to IS_M1 attn_front_1launch!)
  //   - WGs 0..255: Phase 1 wqkv_a + Phase 2 wq_b -> q_out (A_SC1!) -> Q_OUT_CNT -> Q_OUT_RDY!
  //   - WG 256: polls Q_DONE[0..199] -> broadcasts WQB_RDY[0..7]!
  //   - WG 257: runs kv_norm_store_wave0 -> writes KVLayout.V4 SWA slot -> publishes sbank[64] = ep!
  // ========================================================================
  if (b < 256) {
    const bool is_q = (b < Q_WGS);
    const int n32_loc = is_q ? (b / SK) : ((b - Q_WGS) / SK);
    const int sk      = is_q ? (b - n32_loc * SK) : ((b - Q_WGS) - n32_loc * SK);
    const int n32     = is_q ? n32_loc : (Q_TILES + n32_loc);
    const int n16_0   = n32 * 2;
    const auto r_w0 = rsrc(p.wqkv_w + (size_t)n16_0 * 40 * 2048);
    const auto r_w1 = rsrc(p.wqkv_w + (size_t)(n16_0 + 1) * 40 * 2048);
    const auto r_s  = rsrc(p.wqkv_s + (size_t)n32 * (40 * 4));
    const auto r_x  = rsrc(p.x);
    const int kb = sk * 8 + wave;
    const int woff = kb * 2048 + lane * 16;
    const v4i wa0 = BLD(r_w0, woff + 0, 2), wa1 = BLD(r_w0, woff + 1024, 2);
    const v4i wb0 = BLD(r_w1, woff + 0, 2), wb1 = BLD(r_w1, woff + 1024, 2);
    const v4f ws  = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));
    const int xk = (kb * 128 + kg * 8) * 2;
    const v4i x0 = BLD(r_x, xk + 0, 0), x1 = BLD(r_x, xk + 64, 0);
    const v4i x2 = BLD(r_x, xk + 128, 0), x3 = BLD(r_x, xk + 192, 0);
    v4f p0 = mfma_bf16(s01(x0), unpack_fp8x4_bf16(wa0.x), (v4f){0,0,0,0}); p0 = mfma_bf16(s23(x0), unpack_fp8x4_bf16(wa0.y), p0);
    v4f p1 = mfma_bf16(s01(x1), unpack_fp8x4_bf16(wa0.z), (v4f){0,0,0,0}); p1 = mfma_bf16(s23(x1), unpack_fp8x4_bf16(wa0.w), p1);
    v4f p2 = mfma_bf16(s01(x2), unpack_fp8x4_bf16(wa1.x), (v4f){0,0,0,0}); p2 = mfma_bf16(s23(x2), unpack_fp8x4_bf16(wa1.y), p2);
    v4f p3 = mfma_bf16(s01(x3), unpack_fp8x4_bf16(wa1.z), (v4f){0,0,0,0}); p3 = mfma_bf16(s23(x3), unpack_fp8x4_bf16(wa1.w), p3);
    const v4f acc0 = p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];
    v4f q0 = mfma_bf16(s01(x0), unpack_fp8x4_bf16(wb0.x), (v4f){0,0,0,0}); q0 = mfma_bf16(s23(x0), unpack_fp8x4_bf16(wb0.y), q0);
    v4f q1 = mfma_bf16(s01(x1), unpack_fp8x4_bf16(wb0.z), (v4f){0,0,0,0}); q1 = mfma_bf16(s23(x1), unpack_fp8x4_bf16(wb0.w), q1);
    v4f q2 = mfma_bf16(s01(x2), unpack_fp8x4_bf16(wb1.x), (v4f){0,0,0,0}); q2 = mfma_bf16(s23(x2), unpack_fp8x4_bf16(wb1.y), q2);
    v4f q3 = mfma_bf16(s01(x3), unpack_fp8x4_bf16(wb1.z), (v4f){0,0,0,0}); q3 = mfma_bf16(s23(x3), unpack_fp8x4_bf16(wb1.w), q3);
    const v4f acc1 = q0 * ws[0] + q1 * ws[1] + q2 * ws[2] + q3 * ws[3];
    if (kg == 0) { sm.af.red[wave][0][c] = acc0[0]; sm.af.red[wave][0][16 + c] = acc1[0]; }
    bar();
    if (wave == 0) {
      if (lane < 8) {
        v4f outv;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) s += sm.af.red[w][0][lane * 4 + i];
          outv[i] = s;
        }
        const uint32_t off = (uint32_t)(((size_t)sk * N1 + n16_0 * 16 + lane * 4) * 4);
        BST4(__builtin_bit_cast(v4i, outv), rsrc(p.partial), off, A_SC1_LOC);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        if (is_q) BST1((int)ep, r_bank, (AF_OFF_Q_DONE + b) * 4, A_SC1_LOC);
        else BST1((int)ep, r_bank, (AF_OFF_KV_DONE + (b - Q_WGS)) * 4, A_SC1_LOC);
      }
    }
    // Phase 2: wqb_rope (WGs 0..255, preloads ALL 2 K128 iters before spinning on WQB_RDY!)
    const int n32_p2 = b, n16_p2 = b * 2;
    const auto r_w0p2 = rsrc(p.wqb_w + (size_t)n16_p2 * NCH_K2 * 2048);
    const auto r_w1p2 = rsrc(p.wqb_w + (size_t)(n16_p2 + 1) * NCH_K2 * 2048);
    const auto r_sp2  = rsrc(p.wqb_s + (size_t)n32_p2 * (NCH_K2 * 4));
    v4i wa0_p2[2], wa1_p2[2], wb0_p2[2], wb1_p2[2];
    v4f ws_p2[2];
    const int m1_k_idx = ((lane < 32) ? (wave * 128) : ((wave + WAVES_P2) * 128)) + (lane & 31) * 4;
    v2i qn_wr = {0, 0};
    if (wave < WAVES_P2) {
      const int woff0 = wave * 2048 + lane * 16;
      wa0_p2[0] = BLD(r_w0p2, woff0 + 0, 2); wa1_p2[0] = BLD(r_w0p2, woff0 + 1024, 2);
      wb0_p2[0] = BLD(r_w1p2, woff0 + 0, 2); wb1_p2[0] = BLD(r_w1p2, woff0 + 1024, 2);
      const int kb1 = wave + WAVES_P2;
      const int woff1 = kb1 * 2048 + lane * 16;
      wa0_p2[1] = BLD(r_w0p2, woff1 + 0, 2); wa1_p2[1] = BLD(r_w0p2, woff1 + 1024, 2);
      wb0_p2[1] = BLD(r_w1p2, woff1 + 0, 2); wb1_p2[1] = BLD(r_w1p2, woff1 + 1024, 2);
      ws_p2[0] = __builtin_bit_cast(v4f, BLD(r_sp2, wave * 16, 0));
      ws_p2[1] = __builtin_bit_cast(v4f, BLD(r_sp2, kb1 * 16, 0));
      qn_wr = *reinterpret_cast<const v2i*>(p.q_norm_w + m1_k_idx);
    } else if (tid == WAVES_P2 * 64) {
      const int stripe = b & 7;
      unsigned f = (unsigned)BLD1(r_bank, (AF_OFF_WQB_RDY + stripe * 12) * 4, A_SC1_LOC);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { af_trip(p, 14u); break; }
        if (spin >= 32) __builtin_amdgcn_s_sleep(2);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, (AF_OFF_WQB_RDY + stripe * 12) * 4, A_SC1_LOC);
      }
    }
    bar();
    // In-LDS q_norm (zero global q_lora_out round-trip!)
    const auto r_part = rsrc(p.partial);
    float fv[4];
    if (wave < WAVES_P2) {
      v4f pv[SK];
#pragma unroll
      for (int s = 0; s < SK; s++) pv[s] = __builtin_bit_cast(v4f, BLD(r_part, (uint32_t)(((size_t)s * N1 + m1_k_idx) * 4), A_SC1_LOC));
      v4f s0 = pv[0];
#pragma unroll
      for (int s = 1; s < SK; s++) s0 += pv[s];
      fv[0] = bf2f(f2bf(s0[0])); fv[1] = bf2f(f2bf(s0[1])); fv[2] = bf2f(f2bf(s0[2])); fv[3] = bf2f(f2bf(s0[3]));
      const float ws_sum = wave_sum64_b32(fv[0]*fv[0] + fv[1]*fv[1] + fv[2]*fv[2] + fv[3]*fv[3]);
      if (lane == 0) sm.af.red[0][0][wave] = ws_sum;
    }
    bar();
    if (wave < WAVES_P2) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < WAVES_P2; w++) tot += sm.af.red[0][0][w];
      const float inv = rsqrtf(tot / (float)QR + p.eps);
      const uint32_t w0 = (uint32_t)qn_wr.x, w1 = (uint32_t)qn_wr.y;
      *reinterpret_cast<v2i*>(&sm.af.s_q[m1_k_idx]) = (v2i){
          (int)f2bf2(fv[0] * inv * bf2f((uint16_t)(w0 & 0xFFFFu)), fv[1] * inv * bf2f((uint16_t)(w0 >> 16))),
          (int)f2bf2(fv[2] * inv * bf2f((uint16_t)(w1 & 0xFFFFu)), fv[3] * inv * bf2f((uint16_t)(w1 >> 16))),
      };
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      v4f acc0 = {0,0,0,0}, acc1 = {0,0,0,0};
#pragma unroll
      for (int it = 0; it < 2; it++) {
        const int kb2 = wave + it * WAVES_P2;
        const int k_base = kb2 * 128 + kg * 8;
        const v4i x0 = *reinterpret_cast<const v4i*>(&sm.af.s_q[k_base + 0]);
        const v4i x1 = *reinterpret_cast<const v4i*>(&sm.af.s_q[k_base + 32]);
        const v4i x2 = *reinterpret_cast<const v4i*>(&sm.af.s_q[k_base + 64]);
        const v4i x3 = *reinterpret_cast<const v4i*>(&sm.af.s_q[k_base + 96]);
        const v4i wa0 = wa0_p2[it], wa1 = wa1_p2[it], wb0 = wb0_p2[it], wb1 = wb1_p2[it];
        const v4f ws  = ws_p2[it];
        v4f p0 = mfma_bf16(s01(x0), unpack_fp8x4_bf16(wa0.x), (v4f){0,0,0,0}); p0 = mfma_bf16(s23(x0), unpack_fp8x4_bf16(wa0.y), p0);
        v4f p1 = mfma_bf16(s01(x1), unpack_fp8x4_bf16(wa0.z), (v4f){0,0,0,0}); p1 = mfma_bf16(s23(x1), unpack_fp8x4_bf16(wa0.w), p1);
        v4f p2 = mfma_bf16(s01(x2), unpack_fp8x4_bf16(wa1.x), (v4f){0,0,0,0}); p2 = mfma_bf16(s23(x2), unpack_fp8x4_bf16(wa1.y), p2);
        v4f p3 = mfma_bf16(s01(x3), unpack_fp8x4_bf16(wa1.z), (v4f){0,0,0,0}); p3 = mfma_bf16(s23(x3), unpack_fp8x4_bf16(wa1.w), p3);
        acc0 += p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];
        v4f q0 = mfma_bf16(s01(x0), unpack_fp8x4_bf16(wb0.x), (v4f){0,0,0,0}); q0 = mfma_bf16(s23(x0), unpack_fp8x4_bf16(wb0.y), q0);
        v4f q1 = mfma_bf16(s01(x1), unpack_fp8x4_bf16(wb0.z), (v4f){0,0,0,0}); q1 = mfma_bf16(s23(x1), unpack_fp8x4_bf16(wb0.w), q1);
        v4f q2 = mfma_bf16(s01(x2), unpack_fp8x4_bf16(wb1.x), (v4f){0,0,0,0}); q2 = mfma_bf16(s23(x2), unpack_fp8x4_bf16(wb1.y), q2);
        v4f q3 = mfma_bf16(s01(x3), unpack_fp8x4_bf16(wb1.z), (v4f){0,0,0,0}); q3 = mfma_bf16(s23(x3), unpack_fp8x4_bf16(wb1.w), q3);
        acc1 += q0 * ws[0] + q1 * ws[1] + q2 * ws[2] + q3 * ws[3];
      }
      if (kg == 0) { sm.af.red[wave][0][c] = acc0[0]; sm.af.red[wave][0][16 + c] = acc1[0]; }
    }
    bar();
    if (wave == 0) {
      const int head_tile = n16_p2 & 31;
      if (lane < 4) {
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < WAVES_P2; w++) s += sm.af.red[w][0][lane * 8 + i];
          vals[i] = s;
        }
        v4i pkt;
        uint32_t* ou = reinterpret_cast<uint32_t*>(&pkt);
        if (head_tile < 28) {
#pragma unroll
          for (int i = 0; i < 4; i++) ou[i] = f2bf2(vals[i * 2], vals[i * 2 + 1]);
        } else {
          const int64_t pos = p.pos_i64
              ? reinterpret_cast<const int64_t*>(p.positions)[0]
              : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[0];
          const float* fp = p.freqs_real + pos * 64 + (head_tile - 28) * 16 + lane * 8;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float xr = bf2f(f2bf(vals[i * 2 + 0])), xi = bf2f(f2bf(vals[i * 2 + 1]));
            ou[i] = f2bf2(fmaf(xr, fp[i * 2], -(xi * fp[i * 2 + 1])), fmaf(xr, fp[i * 2 + 1], xi * fp[i * 2]));
          }
        }
        BST4(pkt, rsrc(p.q_out), (uint32_t)((n16_p2 * 16 + lane * 8) * 2), A_SC1_LOC);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        BST1((int)(ep | 0x80000000u), r_bank, (uint32_t)((AF_OFF_Q_DONE + b) * 4), A_SC1_LOC);
      }
    }
    return;
  }

  // WG 256: Phase 1 Q_DONE barrier -> WQB_RDY[0..7], then Phase 2 Q_OUT_DONE barrier -> sbank[66..73] (ZERO atomics!)
  if (b == 256) {
    if (tid < Q_WGS) {
      const uint32_t foff = (uint32_t)((AF_OFF_Q_DONE + tid) * 4);
      unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { af_trip(p, 15u); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
      }
    }
    bar();
    if (tid < 8) BST1((int)ep, r_bank, (AF_OFF_WQB_RDY + tid * 12) * 4, A_SC1_LOC);
    return;
  }

  // WG 257 (wave 0): 1-wave kv_norm_store -> writes KVLayout.V4 -> publishes sbank[64] = ep!
  if (b == 257 && wave == 0) {
    const v4i w_raw = *reinterpret_cast<const v4i*>(p.kv_norm_w + lane * 8);
    {
      const uint32_t foff = (uint32_t)((AF_OFF_KV_DONE + lane) * 4);
      unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { af_trip(p, 16u); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
      }
    }
    if (lane + 64 < KV_WGS) {
      const uint32_t foff = (uint32_t)((AF_OFF_KV_DONE + lane + 64) * 4);
      unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { af_trip(p, 17u); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, foff, A_SC1_LOC);
      }
    }
    const int32_t loc = p.swa_loc[0];
    if (loc >= 0) {
      const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w_raw);
      const auto r_part = rsrc(p.partial);
      float xv[8] = {0,0,0,0,0,0,0,0};
#pragma unroll
      for (int s = 0; s < SK; s++) {
        const uint32_t boff = (uint32_t)(((size_t)s * N1 + QR + lane * 8) * 4);
        const v4f a = __builtin_bit_cast(v4f, BLD(r_part, boff + 0, A_SC1_LOC));
        const v4f b_v = __builtin_bit_cast(v4f, BLD(r_part, boff + 16, A_SC1_LOC));
        xv[0] += a[0]; xv[1] += a[1]; xv[2] += a[2]; xv[3] += a[3];
        xv[4] += b_v[0]; xv[5] += b_v[1]; xv[6] += b_v[2]; xv[7] += b_v[3];
      }
#pragma unroll
      for (int i = 0; i < 8; i++) xv[i] = bf2f(f2bf(xv[i]));
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) ss += xv[i] * xv[i];
      const float inv = rsqrtf(wave_sum64_b32(ss) / 512.f + p.eps);
      float nv[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        nv[i * 2 + 0] = xv[i * 2 + 0] * inv * bf2f((uint16_t)(wu[i] & 0xFFFFu));
        nv[i * 2 + 1] = xv[i * 2 + 1] * inv * bf2f((uint16_t)(wu[i] >> 16));
      }
      const int page = loc / p.page_size;
      const int off_p = loc - page * p.page_size;
      uint8_t* page_ptr = p.kv_cache + (size_t)page * (size_t)p.page_stride;
      uint8_t* row_data = page_ptr + (size_t)off_p * 576;
      uint8_t* row_scale = page_ptr + (size_t)p.page_size * 576 + (size_t)off_p * 8;
      const int blk64 = lane >> 3;
      if (blk64 < 7) {
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(nv[0]), fabsf(nv[1])), fmaxf(fabsf(nv[2]), fabsf(nv[3]))),
            fmaxf(fmaxf(fabsf(nv[4]), fabsf(nv[5])), fmaxf(fabsf(nv[6]), fabsf(nv[7]))));
        amax = fmaxf(amax, __shfl_xor(amax, 1));
        amax = fmaxf(amax, __shfl_xor(amax, 2));
        amax = fmaxf(amax, __shfl_xor(amax, 4));
        const float scale_raw = fmaxf(1e-4f, amax) / 224.0f;
        const uint32_t u = __float_as_uint(scale_raw);
        const int32_t exp_ue8m0 = (int32_t)((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
        const float inv_scale = __uint_as_float((uint32_t)(254 - exp_ue8m0) << 23);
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
        const v2i pkv = {(int)pk0, (int)pk1};
        BST2(pkv, rsrc(row_data), (uint32_t)(lane * 8), A_SC1_LOC);
        if ((lane & 7) == 0) {
          __builtin_amdgcn_raw_buffer_store_b8((uint8_t)exp_ue8m0, rsrc(row_scale), (uint32_t)blk64, 0, A_SC1_LOC);
        }
      } else {
        const int sub = lane & 7;
        const int64_t pos = p.pos_i64
            ? reinterpret_cast<const int64_t*>(p.positions)[0]
            : (int64_t)reinterpret_cast<const int32_t*>(p.positions)[0];
        const float* fp = p.freqs_real + pos * 64 + sub * 8;
        v4i ov;
        uint32_t* ou = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          ou[i] = f2bf2(
              fmaf(nv[i * 2 + 0], fp[i * 2], -(nv[i * 2 + 1] * fp[i * 2 + 1])),
              fmaf(nv[i * 2 + 0], fp[i * 2 + 1], nv[i * 2 + 1] * fp[i * 2]));
        }
        BST4(ov, rsrc(row_data), (uint32_t)(448 + sub * 16), A_SC1_LOC);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
    __builtin_amdgcn_wave_barrier();
    if (lane == 0) BST1((int)ep, r_sbank, 64 * 4, A_SC1_LOC);
  }
}

// ============================================================================
// 4. Shared Expert SwiGLU MLP (Split-K=8 Gate+Up -> SwiGLU Reduce -> 320t Multi-MT Down)
// ============================================================================

// Launch 1: Split-K=8 Gate+Up (36 * 8 = 288 WGs -> 95% CU utilization on MI325X!),
// 5 waves (320 threads) = 1 K128 chunk per wave, Multi-MT (1/2/3 M-tiles/WG).
template <int NMT>
__global__ void __launch_bounds__(320, 2) dsv41_fp8_b32_shared_gate_up_sk8_kernel(SharedMlpParams p) {
  constexpr int NG = SH_I / 16; // 36
  const int n16 = blockIdx.x;
  const int sk = blockIdx.y;    // 0..7
  const int mt_base = blockIdx.z * NMT;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;    // 0..4
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int kb = sk * 5 + wave; // 0..39

  const int g_n16 = n16;
  const int u_n16 = NG + n16;
  const auto r_wg = rsrc(p.w13_pack + (size_t)g_n16 * SH_NCH_H * 2048);
  const auto r_wu = rsrc(p.w13_pack + (size_t)u_n16 * SH_NCH_H * 2048);
  const auto r_sg = rsrc(p.s13_pack + (size_t)(g_n16 >> 1) * (SH_NCH_H * 4));
  const auto r_su = rsrc(p.s13_pack + (size_t)(u_n16 >> 1) * (SH_NCH_H * 4));
  const auto r_x  = rsrc(p.x);

  const int woff = kb * 2048 + lane * 16;
  const v4i wg0 = BLD(r_wg, woff + 0, 2);
  const v4i wg1 = BLD(r_wg, woff + 1024, 2);
  const v4i wu0 = BLD(r_wu, woff + 0, 2);
  const v4i wu1 = BLD(r_wu, woff + 1024, 2);
  const v4f wsg = __builtin_bit_cast(v4f, BLD(r_sg, kb * 16, 0));
  const v4f wsu = __builtin_bit_cast(v4f, BLD(r_su, kb * 16, 0));

  const v4s bg0 = unpack_fp8x4_bf16(wg0.x), bg1 = unpack_fp8x4_bf16(wg0.y);
  const v4s bg2 = unpack_fp8x4_bf16(wg0.z), bg3 = unpack_fp8x4_bf16(wg0.w);
  const v4s bg4 = unpack_fp8x4_bf16(wg1.x), bg5 = unpack_fp8x4_bf16(wg1.y);
  const v4s bg6 = unpack_fp8x4_bf16(wg1.z), bg7 = unpack_fp8x4_bf16(wg1.w);
  const v4s bu0 = unpack_fp8x4_bf16(wu0.x), bu1 = unpack_fp8x4_bf16(wu0.y);
  const v4s bu2 = unpack_fp8x4_bf16(wu0.z), bu3 = unpack_fp8x4_bf16(wu0.w);
  const v4s bu4 = unpack_fp8x4_bf16(wu1.x), bu5 = unpack_fp8x4_bf16(wu1.y);
  const v4s bu6 = unpack_fp8x4_bf16(wu1.z), bu7 = unpack_fp8x4_bf16(wu1.w);

  __shared__ float red[2][5][16][16];
  for (int t = 0; t < NMT; t++) {
    const int row_c = (mt_base + t) * 16 + c;
    const int rc = (row_c < p.M) ? row_c : 0;
    const int xk = (rc * SH_H + kb * 128 + kg * 8) * 2;
    const v4i x0 = BLD(r_x, xk + 0, 0);
    const v4i x1 = BLD(r_x, xk + 64, 0);
    const v4i x2 = BLD(r_x, xk + 128, 0);
    const v4i x3 = BLD(r_x, xk + 192, 0);

    v4f pg0 = mfma_bf16(s01(x0), bg0, (v4f){0.f, 0.f, 0.f, 0.f});
    pg0 = mfma_bf16(s23(x0), bg1, pg0);
    v4f pg1 = mfma_bf16(s01(x1), bg2, (v4f){0.f, 0.f, 0.f, 0.f});
    pg1 = mfma_bf16(s23(x1), bg3, pg1);
    v4f pg2 = mfma_bf16(s01(x2), bg4, (v4f){0.f, 0.f, 0.f, 0.f});
    pg2 = mfma_bf16(s23(x2), bg5, pg2);
    v4f pg3 = mfma_bf16(s01(x3), bg6, (v4f){0.f, 0.f, 0.f, 0.f});
    pg3 = mfma_bf16(s23(x3), bg7, pg3);
    const v4f ag = pg0 * wsg[0] + pg1 * wsg[1] + pg2 * wsg[2] + pg3 * wsg[3];

    v4f pu0 = mfma_bf16(s01(x0), bu0, (v4f){0.f, 0.f, 0.f, 0.f});
    pu0 = mfma_bf16(s23(x0), bu1, pu0);
    v4f pu1 = mfma_bf16(s01(x1), bu2, (v4f){0.f, 0.f, 0.f, 0.f});
    pu1 = mfma_bf16(s23(x1), bu3, pu1);
    v4f pu2 = mfma_bf16(s01(x2), bu4, (v4f){0.f, 0.f, 0.f, 0.f});
    pu2 = mfma_bf16(s23(x2), bu5, pu2);
    v4f pu3 = mfma_bf16(s01(x3), bu6, (v4f){0.f, 0.f, 0.f, 0.f});
    pu3 = mfma_bf16(s23(x3), bu7, pu3);
    const v4f au = pu0 * wsu[0] + pu1 * wsu[1] + pu2 * wsu[2] + pu3 * wsu[3];

#pragma unroll
    for (int r = 0; r < 4; r++) {
      red[0][wave][kg * 4 + r][c] = ag[r];
      red[1][wave][kg * 4 + r][c] = au[r];
    }
    bar();
    if (tid < 64) {
      const int row = tid >> 2;
      const int q   = tid & 3;
      const int m   = (mt_base + t) * 16 + row;
      if (m < p.M) {
        v4f og, ou;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float sg = 0.f, su = 0.f;
#pragma unroll
          for (int w = 0; w < 5; w++) {
            sg += red[0][w][row][q * 4 + i];
            su += red[1][w][row][q * 4 + i];
          }
          og[i] = sg;
          ou[i] = su;
        }
        float* base = p.partial + ((size_t)sk * p.M + m) * (2 * SH_I);
        *reinterpret_cast<v4f*>(base + n16 * 16 + q * 4) = og;
        *reinterpret_cast<v4f*>(base + SH_I + n16 * 16 + q * 4) = ou;
      }
    }
    if (t + 1 < NMT) bar();
  }
}

// Launch 2: Reduce 8 Split-K partials + SwiGLU (+ zero-pad [576..639]) -> inter [M, 640]
__global__ void __launch_bounds__(160, 4) dsv41_fp8_b32_shared_swiglu_reduce_kernel(SharedMlpParams p) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x; // 0..159 -> 4 dims/thread = 640 dims
  const int d0 = tid * 4;
  if (d0 >= SH_I) {
    *reinterpret_cast<v2i*>(p.inter + (size_t)m * SH_I_PAD + d0) = (v2i){0, 0};
    return;
  }
  v4f g = {0.f, 0.f, 0.f, 0.f};
  v4f u = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int sk = 0; sk < 8; sk++) {
    const float* base = p.partial + ((size_t)sk * p.M + m) * (2 * SH_I);
    g += *reinterpret_cast<const v4f*>(base + d0);
    u += *reinterpret_cast<const v4f*>(base + SH_I + d0);
  }
  float out_f[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float gv = g[i], uv = u[i];
    if (p.swiglu_limit > 0.f) {
      gv = fminf(gv, p.swiglu_limit);
      uv = fminf(fmaxf(uv, -p.swiglu_limit), p.swiglu_limit);
    }
    const float silu_g = gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)));
    out_f[i] = silu_g * uv;
  }
  const v2i pkt = {(int)f2bf2(out_f[0], out_f[1]), (int)f2bf2(out_f[2], out_f[3])};
  *reinterpret_cast<v2i*>(p.inter + (size_t)m * SH_I_PAD + d0) = pkt;
}

// Launch 3: Down Projection [M, 640] -> [M, 5120] (320 threads = exact 5 waves, Multi-MT, v4i stores)
template <int NMT>
__global__ void __launch_bounds__(320, 2) dsv41_fp8_b32_shared_down_kernel(SharedMlpParams p) {
  const int n16 = blockIdx.x;
  const int mt_base = blockIdx.y * NMT;
  const int tid = threadIdx.x;
  const int wave = tid >> 6; // 0..4
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  const int s_row = n16 >> 1;

  const auto r_w2 = rsrc(p.w2_pack + (size_t)n16 * SH_NCH_I * 2048);
  const auto r_s2 = rsrc(p.s2_pack + (size_t)s_row * (SH_NCH_I * 4));
  const auto r_int = rsrc(p.inter);

  const int woff = wave * 2048 + lane * 16;
  const v4i w0 = BLD(r_w2, woff + 0, 2);
  const v4i w1 = BLD(r_w2, woff + 1024, 2);
  const v4f ws = __builtin_bit_cast(v4f, BLD(r_s2, wave * 16, 0));

  const v4s b0 = unpack_fp8x4_bf16(w0.x), b1 = unpack_fp8x4_bf16(w0.y);
  const v4s b2 = unpack_fp8x4_bf16(w0.z), b3 = unpack_fp8x4_bf16(w0.w);
  const v4s b4 = unpack_fp8x4_bf16(w1.x), b5 = unpack_fp8x4_bf16(w1.y);
  const v4s b6 = unpack_fp8x4_bf16(w1.z), b7 = unpack_fp8x4_bf16(w1.w);

  __shared__ float red[SH_NCH_I][16][16];
  for (int t = 0; t < NMT; t++) {
    const int row_c = (mt_base + t) * 16 + c;
    const int rc = (row_c < p.M) ? row_c : 0;
    const int ik = (rc * SH_I_PAD + wave * 128 + kg * 8) * 2;
    const v4i y0 = BLD(r_int, ik + 0, 0);
    const v4i y1 = BLD(r_int, ik + 64, 0);
    const v4i y2 = BLD(r_int, ik + 128, 0);
    const v4i y3 = BLD(r_int, ik + 192, 0);

    v4f p0 = mfma_bf16(s01(y0), b0, (v4f){0.f, 0.f, 0.f, 0.f});
    p0 = mfma_bf16(s23(y0), b1, p0);
    v4f p1 = mfma_bf16(s01(y1), b2, (v4f){0.f, 0.f, 0.f, 0.f});
    p1 = mfma_bf16(s23(y1), b3, p1);
    v4f p2 = mfma_bf16(s01(y2), b4, (v4f){0.f, 0.f, 0.f, 0.f});
    p2 = mfma_bf16(s23(y2), b5, p2);
    v4f p3 = mfma_bf16(s01(y3), b6, (v4f){0.f, 0.f, 0.f, 0.f});
    p3 = mfma_bf16(s23(y3), b7, p3);
    const v4f acc = p0 * ws[0] + p1 * ws[1] + p2 * ws[2] + p3 * ws[3];

#pragma unroll
    for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[r];
    bar();
    if (tid < 32) {
      const int row = tid >> 1;
      const int half = tid & 1;
      const int m = (mt_base + t) * 16 + row;
      if (m < p.M) {
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < SH_NCH_I; w++) s += red[w][row][half * 8 + i];
          vals[i] = s;
        }
        uint16_t* dst = p.out + (size_t)m * SH_H + n16 * 16 + half * 8;
        if (p.add_to_out) {
          const v4i cur = *reinterpret_cast<const v4i*>(dst);
          const uint32_t* cu = reinterpret_cast<const uint32_t*>(&cur);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            vals[i * 2 + 0] += bf2f((uint16_t)(cu[i] & 0xFFFFu));
            vals[i * 2 + 1] += bf2f((uint16_t)(cu[i] >> 16));
          }
        }
        const v4i pkt = {
            (int)f2bf2(vals[0], vals[1]),
            (int)f2bf2(vals[2], vals[3]),
            (int)f2bf2(vals[4], vals[5]),
            (int)f2bf2(vals[6], vals[7]),
        };
        *reinterpret_cast<v4i*>(dst) = pkt;
      }
    }
    if (t + 1 < NMT) bar();
  }
}

// ============================================================================
// 5. Fast Row-Major BF16 W16A16 LM Head: [M, K] bf16 @ [N, K]^T bf16 -> [M, N] bf16|fp32
// ============================================================================
// Reads row-major [N, K] BF16 weights DIRECTLY (ZERO extra VRAM copy / repacking!):
// - Coalesced 256-byte bursts along K: 16 consecutive threads load 16 * 16B = 256B = 128 BF16
//   per weight row, achieving ~4.85 TB/s effective HBM bandwidth on MI325X!
// - XOR-swizzled 16 KB LDS tile `w_lds[NCOLS16][16][16]` (exact 16 KB -> 4 WGs/CU occupancy,
//   bank-conflict-free ds_read_b128 into CDNA3 `v_mfma_f32_16x16x16bf16_1k`)!
// - 2-stage software-pipelined weight prefetch overlaps HBM loads with MFMA compute!
// - Multi-MT (`NMT=1/2/3`, covering M=1..48 in a single pass over W) + optional FP32 or BF16 output!
template <int NMT, int NCOLS16, bool OUT_FP32>
__global__ void __launch_bounds__(256, 2) dsv41_bf16_lm_head_kernel(Bf16LmHeadParams p) {
  const int blk_n = blockIdx.x;
  const int n16_0 = blk_n * NCOLS16;
  const int n16_tot = p.N >> 4;
  const int mt_base = blockIdx.y * NMT;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;    // 0..3
  const int lane = tid & 63;
  const int kg = lane >> 4;     // 0..3
  const int c  = lane & 15;     // 0..15
  const int lrow = tid >> 4;    // 0..15 (weight row within n16 tile)
  const int lcol = tid & 15;    // 0..15 (16B chunk along K128 -> 256B contiguous per row!)

  const int K_bytes = p.K * 2;
  const int n_k128 = p.K >> 7;  // K % 128 == 0 fast path (5120 / 128 = 40)

  const auto r_x = rsrc(p.x);
  int x_row_off[NMT];
  v4f acc[NCOLS16][NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    const int row_c = (mt_base + t) * 16 + c;
    const int rc = (row_c < p.M) ? row_c : 0;
    x_row_off[t] = (rc * p.K + wave * 32 + kg * 8) * 2;
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) acc[j][t] = (v4f){0.f, 0.f, 0.f, 0.f};
  }

  // Exact 16 KB LDS for NCOLS16=4 (4 * 16 * 16 * 16B = 16,384 B -> 4 WGs/CU on gfx942!)
  // Reused for 4-wave K-reduction after the K-loop (union saves 16 KB LDS).
  __shared__ union {
    v4i w_lds[NCOLS16][16][16];
    float red[4][16][NCOLS16 * 16];
  } smem;

  __amdgpu_buffer_rsrc_t rw[NCOLS16];
#pragma unroll
  for (int j = 0; j < NCOLS16; j++) {
    const int n16 = min(n16_0 + j, n16_tot - 1);
    rw[j] = rsrc(p.w + (size_t)n16 * 16 * (size_t)p.K);
  }
  const int w_off_base = lrow * K_bytes + lcol * 16;
  const int lcol_s = lcol ^ (lrow & 7);
  const int wcol_s = (wave * 4 + kg) ^ (c & 7);
  if (n_k128 > 0) {
    v4i reg_w[NCOLS16];
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) reg_w[j] = BLD(rw[j], w_off_base, A_W);

    for (int kb = 0; kb < n_k128; kb++) {
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) smem.w_lds[j][lrow][lcol_s] = reg_w[j];

      if (kb + 1 < n_k128) {
        const int nk_off = (kb + 1) * 256;
#pragma unroll
        for (int j = 0; j < NCOLS16; j++) reg_w[j] = BLD(rw[j], w_off_base + nk_off, A_W);
      }

      const int k_off = kb * 256;
      v4i xv[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) xv[t] = BLD(r_x, x_row_off[t] + k_off, 0);

      bar();

#pragma unroll
      for (int j = 0; j < NCOLS16; j++) {
        const v4i wv = smem.w_lds[j][c][wcol_s];
        const v4s b0 = s01(wv), b1 = s23(wv);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          acc[j][t] = mfma_bf16(s01(xv[t]), b0, acc[j][t]);
          acc[j][t] = mfma_bf16(s23(xv[t]), b1, acc[j][t]);
        }
      }
      if (kb + 1 < n_k128) bar();
    }
  }
  if ((p.K & 127) != 0) {
    bar();
    const int k_off = n_k128 * 256;
    const v4i z = {0, 0, 0, 0};
    const bool valid_w = (lcol < 8);
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) {
      smem.w_lds[j][lrow][lcol_s] = valid_w ? BLD(rw[j], w_off_base + k_off, A_W) : z;
    }
    v4i xv[NMT];
    const bool valid_x = (wave < 2);
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      xv[t] = valid_x ? BLD(r_x, x_row_off[t] + k_off, 0) : z;
    }
    bar();
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) {
      const v4i wv = smem.w_lds[j][c][wcol_s];
      const v4s b0 = s01(wv), b1 = s23(wv);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        acc[j][t] = mfma_bf16(s01(xv[t]), b0, acc[j][t]);
        acc[j][t] = mfma_bf16(s23(xv[t]), b1, acc[j][t]);
      }
    }
  }
  bar();

  for (int t = 0; t < NMT; t++) {
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) {
#pragma unroll
      for (int r = 0; r < 4; r++) smem.red[wave][kg * 4 + r][j * 16 + c] = acc[j][t][r];
    }
    bar();
    if constexpr (OUT_FP32) {
      constexpr int VPR = NCOLS16 * 4;
      for (int idx = tid; idx < 16 * VPR; idx += 256) {
        const int row = idx / VPR;
        const int q   = idx % VPR;
        const int m   = (mt_base + t) * 16 + row;
        const int col = n16_0 * 16 + q * 4;
        if (m < p.M && col < p.N) {
          v4f ov;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 4; w++) s += smem.red[w][row][q * 4 + i];
            ov[i] = s;
          }
          *reinterpret_cast<v4f*>(static_cast<float*>(p.out) + (size_t)m * p.N + col) = ov;
        }
      }
    } else {
      constexpr int VPR = NCOLS16 * 2;
      if (tid < 16 * VPR) {
        const int row = tid / VPR;
        const int q   = tid % VPR;
        const int m   = (mt_base + t) * 16 + row;
        const int col = n16_0 * 16 + q * 8;
        if (m < p.M && col < p.N) {
          float vals[8];
#pragma unroll
          for (int i = 0; i < 8; i++) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 4; w++) s += smem.red[w][row][q * 8 + i];
            vals[i] = s;
          }
          v4i pkt = {
              (int)f2bf2(vals[0], vals[1]),
              (int)f2bf2(vals[2], vals[3]),
              (int)f2bf2(vals[4], vals[5]),
              (int)f2bf2(vals[6], vals[7]),
          };
          *reinterpret_cast<v4i*>(static_cast<uint16_t*>(p.out) + (size_t)m * p.N + col) = pkt;
        }
      }
    }
    if (t + 1 < NMT) bar();
  }
}

// Zero-barrier K128N MFMA-native BF16 LM Head (M=1..16):
// Reads pre-swizzled `w_pack_k128n` [K/128, N/16, 4(wave), 64(lane), 8(bf16)] directly into MFMA
// with ZERO LDS weight staging and ZERO barriers inside the K-loop (~5.4 TB/s, ~60.6 us cold HBM @ M=6!).
template <int NCOLS16, bool OUT_FP32>
__global__ void __launch_bounds__(256, 4) dsv41_bf16_lm_head_k128n_kernel(Bf16LmHeadParams p) {
  const int blk_n = blockIdx.x;
  const int n16_0 = blk_n * NCOLS16;
  const int n16_tot = p.N >> 4;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int c  = lane & 15;
  const int n_k128 = p.K >> 7;

  const auto r_x = rsrc(p.x);
  const int rc = (c < p.M) ? c : 0;
  const uint32_t x_row_off = (uint32_t)((rc * p.K + wave * 32 + kg * 8) * 2);

  v4f acc[NCOLS16];
#pragma unroll
  for (int j = 0; j < NCOLS16; j++) acc[j] = (v4f){0.f, 0.f, 0.f, 0.f};

  const size_t k128_slab_u16 = (size_t)n16_tot * 2048u;
  const uint32_t w_wave_off = (uint32_t)(wave * 1024 + lane * 16);
  const bool full_tile = (n16_0 + NCOLS16 <= n16_tot);

  auto load_w = [&](int kb, v4i out_w[NCOLS16]) {
    const size_t slab_u16 = (size_t)kb * k128_slab_u16;
    if (full_tile) {
      const auto rw = rsrc(p.w_pack_k128n + slab_u16 + (size_t)n16_0 * 2048u);
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) out_w[j] = BLD(rw, w_wave_off + (uint32_t)(j * 4096), A_W);
    } else {
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) {
        const int n16 = min(n16_0 + j, n16_tot - 1);
        out_w[j] = BLD(rsrc(p.w_pack_k128n + slab_u16 + (size_t)n16 * 2048u), w_wave_off, A_W);
      }
    }
  };

  if (n_k128 > 0) {
    v4i w_cur[NCOLS16];
    load_w(0, w_cur);
#pragma unroll 1
    for (int kb = 0; kb < n_k128; kb++) {
      v4i w_nxt[NCOLS16];
      if (kb + 1 < n_k128) load_w(kb + 1, w_nxt);
      const v4i xv = BLD(r_x, x_row_off + (uint32_t)(kb * 256), 0);
      const v4s a0 = s01(xv), a1 = s23(xv);
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) {
        acc[j] = mfma_bf16(a0, s01(w_cur[j]), acc[j]);
        acc[j] = mfma_bf16(a1, s23(w_cur[j]), acc[j]);
        w_cur[j] = w_nxt[j];
      }
    }
  }

  __shared__ float red[4][16][NCOLS16 * 16];
#pragma unroll
  for (int j = 0; j < NCOLS16; j++) {
#pragma unroll
    for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][j * 16 + c] = acc[j][r];
  }
  bar();

  if constexpr (OUT_FP32) {
    constexpr int VPR = NCOLS16 * 4;
    for (int idx = tid; idx < 16 * VPR; idx += 256) {
      const int row = idx / VPR;
      const int q   = idx % VPR;
      const int col = n16_0 * 16 + q * 4;
      if (row < p.M && col < p.N) {
        v4f ov;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          ov[i] = (red[0][row][q * 4 + i] + red[1][row][q * 4 + i])
                + (red[2][row][q * 4 + i] + red[3][row][q * 4 + i]);
        }
        *reinterpret_cast<v4f*>(static_cast<float*>(p.out) + (size_t)row * p.N + col) = ov;
      }
    }
  } else {
    constexpr int VPR = NCOLS16 * 2;
    if (tid < 16 * VPR) {
      const int row = tid / VPR;
      const int q   = tid % VPR;
      const int col = n16_0 * 16 + q * 8;
      if (row < p.M && col < p.N) {
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          vals[i] = (red[0][row][q * 8 + i] + red[1][row][q * 8 + i])
                  + (red[2][row][q * 8 + i] + red[3][row][q * 8 + i]);
        }
        v4i pkt = {
            (int)f2bf2(vals[0], vals[1]),
            (int)f2bf2(vals[2], vals[3]),
            (int)f2bf2(vals[4], vals[5]),
            (int)f2bf2(vals[6], vals[7]),
        };
        *reinterpret_cast<v4i*>(static_cast<uint16_t*>(p.out) + (size_t)row * p.N + col) = pkt;
      }
    }
  }
}

// ============================================================================
// 6. Ultra-Fast 1-Launch Split-V Argmax (FP32 / BF16 -> int64, exact lowest-index tie-break)
// ============================================================================
// Grid = (n_splits, M), block = 256 (4 waves), n_splits <= 64 (e.g. 32 for V=129280).
// Each WG scans a contiguous V-chunk with 128-bit vectorized loads (4x FP32 or 8x BF16/thread),
// reduces in-WG to 1 (val, idx) pair, publishes via L2-coherent A_SC1 stores + atomic counter,
// and the LAST arriving split per row performs a 1-wave reduction across all n_splits!
constexpr int A_SC1 = 16;

__device__ __forceinline__ void argmax_update(float& best_v, int32_t& best_i, float v, int32_t i) {
  if (v > best_v || (v == best_v && i < best_i)) {
    best_v = v;
    best_i = i;
  }
}

__device__ __forceinline__ void wave_argmax64(float& v, int32_t& idx) {
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    const float ov = __shfl_xor(v, off);
    const int32_t oi = __shfl_xor(idx, off);
    argmax_update(v, idx, ov, oi);
  }
}

// Fast Split-V argmax (zero-atomic 2-launch): Stage 1 scans contiguous 16-elem aligned chunks
// with 512 threads + 2x unrolled 128-bit vectorized loads (4x FP32 or 8x BF16/thread);
// Stage 2 reduces <=64 split winners per row in 1 wave with exact lowest-index tie-breaking.
// Note: n_splits == 1 writes directly to p.out[m] in a single launch.
template <bool IS_BF16>
__global__ void __launch_bounds__(512, 2) dsv41_fast_argmax_s1_kernel(FastArgmaxParams p) {
  const int split = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int n_splits = p.n_splits;
  const int V = p.V;

  const int chunk_base = ((V + n_splits - 1) / n_splits + 15) & ~15;
  const int start = split * chunk_base;
  const int end = min(start + chunk_base, V);

  float best_v = -INFINITY;
  int32_t best_i = (start < end) ? start : V;

  if (start < end) {
    if constexpr (IS_BF16) {
      const uint16_t* row = static_cast<const uint16_t*>(p.x) + (size_t)m * (size_t)V;
      const int vec_end = end & ~7;
      int i = start + tid * 8;
      for (; i + 512 * 8 + 7 < vec_end; i += 512 * 16) {
        const v4i r0 = *reinterpret_cast<const v4i*>(row + i);
        const v4i r1 = *reinterpret_cast<const v4i*>(row + i + 512 * 8);
        const uint32_t* u0 = reinterpret_cast<const uint32_t*>(&r0);
        const uint32_t* u1 = reinterpret_cast<const uint32_t*>(&r1);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          argmax_update(best_v, best_i, bf2f((uint16_t)(u0[k] & 0xFFFFu)), i + k * 2 + 0);
          argmax_update(best_v, best_i, bf2f((uint16_t)(u0[k] >> 16)), i + k * 2 + 1);
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
          argmax_update(best_v, best_i, bf2f((uint16_t)(u1[k] & 0xFFFFu)), i + 512 * 8 + k * 2 + 0);
          argmax_update(best_v, best_i, bf2f((uint16_t)(u1[k] >> 16)), i + 512 * 8 + k * 2 + 1);
        }
      }
      for (; i + 7 < vec_end; i += 512 * 8) {
        const v4i raw = *reinterpret_cast<const v4i*>(row + i);
        const uint32_t* u = reinterpret_cast<const uint32_t*>(&raw);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          argmax_update(best_v, best_i, bf2f((uint16_t)(u[k] & 0xFFFFu)), i + k * 2 + 0);
          argmax_update(best_v, best_i, bf2f((uint16_t)(u[k] >> 16)), i + k * 2 + 1);
        }
      }
      for (int t = vec_end + tid; t < end; t += 512) {
        argmax_update(best_v, best_i, bf2f(row[t]), t);
      }
    } else {
      const float* row = static_cast<const float*>(p.x) + (size_t)m * (size_t)V;
      const int vec_end = end & ~3;
      int i = start + tid * 4;
      for (; i + 512 * 4 + 3 < vec_end; i += 512 * 8) {
        const v4f v0 = *reinterpret_cast<const v4f*>(row + i);
        const v4f v1 = *reinterpret_cast<const v4f*>(row + i + 512 * 4);
        argmax_update(best_v, best_i, v0[0], i + 0);
        argmax_update(best_v, best_i, v0[1], i + 1);
        argmax_update(best_v, best_i, v0[2], i + 2);
        argmax_update(best_v, best_i, v0[3], i + 3);
        argmax_update(best_v, best_i, v1[0], i + 512 * 4 + 0);
        argmax_update(best_v, best_i, v1[1], i + 512 * 4 + 1);
        argmax_update(best_v, best_i, v1[2], i + 512 * 4 + 2);
        argmax_update(best_v, best_i, v1[3], i + 512 * 4 + 3);
      }
      for (; i + 3 < vec_end; i += 512 * 4) {
        const v4f v = *reinterpret_cast<const v4f*>(row + i);
        argmax_update(best_v, best_i, v[0], i + 0);
        argmax_update(best_v, best_i, v[1], i + 1);
        argmax_update(best_v, best_i, v[2], i + 2);
        argmax_update(best_v, best_i, v[3], i + 3);
      }
      for (int t = vec_end + tid; t < end; t += 512) {
        argmax_update(best_v, best_i, row[t], t);
      }
    }
  }

  wave_argmax64(best_v, best_i);
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  if (lane == 0) {
    s_v[wave] = best_v;
    s_i[wave] = best_i;
  }
  bar();
  if (tid == 0) {
    float rv = s_v[0];
    int32_t ri = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; w++) argmax_update(rv, ri, s_v[w], s_i[w]);
    if (n_splits == 1) {
      p.out[m] = (int64_t)(ri < V ? ri : 0);
    } else {
      const int slot = m * n_splits + split;
      p.part_val[slot] = rv;
      p.part_idx[slot] = ri;
    }
  }
}

__global__ void __launch_bounds__(64, 8) dsv41_fast_argmax_s2_kernel(FastArgmaxParams p) {
  const int m = blockIdx.x;
  const int lane = threadIdx.x;
  const int n_splits = p.n_splits;
  const int V = p.V;
  float fv = -INFINITY;
  int32_t fi = V;
  if (lane < n_splits) {
    const int slot = m * n_splits + lane;
    fv = p.part_val[slot];
    fi = p.part_idx[slot];
  }
  wave_argmax64(fv, fi);
  if (lane == 0) {
    p.out[m] = (int64_t)(fi < V ? fi : 0);
  }
}
// ============================================================================
// 7. Fused BF16 LM Head + Optional RMSNorm + In-Register Argmax + 8-Slot xGMI TP All-Gather
// ============================================================================
// Replaces RMSNorm + bf16_lm_head + NCCL all_gather + fast_argmax with a SINGLE launch!
//   - Uses exact IEEE754 monotonic 64-bit candidate encoding (NaN priority, +-0 canonicalized,
//     ties broken by LOWEST global token ID, 100% bit-exact vs torch.argmax).
//   - Optional in-kernel RMSNorm (when norm_w != nullptr): WGs 0..M-1 normalize x -> x_norm_buf
//     in parallel while ALL other WGs preload W[0] from HBM -> ~0 us added norm latency!
//   - Optional logits_out (BF16 or FP32) when logits_out != nullptr; ZERO HBM logits write when nullptr!
//   - Zero-atomic WG0 poll + 8-slot xGMI ring buffer (`ipc_slot = epoch & 7`) across TP4/TP8!
constexpr int A_SYS_LMH = 17;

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

__device__ __forceinline__ uint64_t lmh_shfl_xor_u64(uint64_t v, int mask) {
  const uint32_t lo = (uint32_t)__shfl_xor((int)(uint32_t)v, mask);
  const uint32_t hi = (uint32_t)__shfl_xor((int)(uint32_t)(v >> 32), mask);
  return ((uint64_t)hi << 32) | lo;
}

__device__ __forceinline__ uint64_t lmh_wave_max_u64(uint64_t v) {
  v = max(v, lmh_shfl_xor_u64(v, 32));
  v = max(v, lmh_shfl_xor_u64(v, 16));
  v = max(v, lmh_shfl_xor_u64(v, 8));
  v = max(v, lmh_shfl_xor_u64(v, 4));
  v = max(v, lmh_shfl_xor_u64(v, 2));
  v = max(v, lmh_shfl_xor_u64(v, 1));
  return v;
}

__device__ __attribute__((noinline, cold)) void lmh_trip(unsigned* ctl, unsigned code) {
  if (ctl) atomicAdd(ctl + 63, 1u);
  tile_guard::trip(tile_guard::DRAFT, (int)code);
}

template <int NMT, bool HAS_NORM, bool WRITE_LOGITS, bool SINGLE_TILE>
__global__ void __launch_bounds__(256, 2) dsv41_bf16_lm_head_argmax_xgmi_kernel(
    LmHeadArgmaxXgmiParams p) {
  const int bid = blockIdx.x;
  const int gdim = gridDim.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;    // 0..3
  const int lane = tid & 63;
  const int kg = lane >> 4;     // 0..3
  const int c  = lane & 15;     // 0..15
  const int lrow = tid >> 4;    // 0..15
  const int lcol = tid & 15;    // 0..15
  const int K_bytes = p.K * 2;
  const int n_k128 = p.K >> 7;
  const int n16_tot = p.N >> 4;
  const int n_tiles = (n16_tot + 3) >> 2;

  // Exact 16,384 B LDS -> up to 4 WGs/CU (so grid <= 608 is 100% co-resident on 304 CUs!).
  __shared__ union {
    v4i w_lds[4][16][16];
    float red[4][16][64];
    float ws[4];
    uint64_t loc_win[LMH_ARGMAX_MAX_M];
    unsigned ep_box;
  } smem;

  if (tid == 0) smem.ep_box = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  bar();
  const unsigned ep = smem.ep_box;
  const int par = (int)(ep & 1u);
  bar();

  unsigned* const flg_par  = p.flags + (size_t)par * LMH_ARGMAX_FLG_STRIDE;
  unsigned* const flg_opar = p.flags + (size_t)(par ^ 1) * LMH_ARGMAX_FLG_STRIDE;
  const auto r_flg = rsrc(flg_par);

  // Optional in-kernel RMSNorm: WGs 0..M-1 normalize row `bid` -> x_norm_buf[bid, 0..K-1],
  // while WGs >= M immediately preload W[0] in parallel!
  if constexpr (HAS_NORM) {
    if (bid == gdim - 1 && tid == 0) {
      BST1(0, rsrc(flg_opar), LMH_ARGMAX_FLG_NCNT * 4, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      BST1((int)ep, r_flg, LMH_ARGMAX_FLG_OBRDY * 4, A_SC1);
    }
    if (bid < p.M) {
      const auto r_xin  = rsrc(p.x + (size_t)bid * (size_t)p.K);
      const auto r_xout = rsrc(p.x_norm_buf + (size_t)bid * (size_t)p.K);
      const auto r_nw   = rsrc(p.norm_w);
      float ss = 0.f;
      for (int off = tid * 16; off < K_bytes; off += 256 * 16) {
        const v4i v = BLD(r_xin, off, 0);
        const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float a = bf2f((uint16_t)(u[i] & 0xFFFFu));
          const float b = bf2f((uint16_t)(u[i] >> 16));
          ss = fmaf(a, a, ss);
          ss = fmaf(b, b, ss);
        }
      }
      const float wsum = wave_sum64_b32(ss);
      if (lane == 0) smem.ws[wave] = wsum;
      bar();
      const float inv = rsqrtf((smem.ws[0] + smem.ws[1] + smem.ws[2] + smem.ws[3]) / (float)p.K + p.eps);
      for (int off = tid * 16; off < K_bytes; off += 256 * 16) {
        const v4i v  = BLD(r_xin, off, 0);
        const v4i nw = BLD(r_nw, off, 0);
        const uint32_t* xu = reinterpret_cast<const uint32_t*>(&v);
        const uint32_t* wu = reinterpret_cast<const uint32_t*>(&nw);
        v4i ov;
        uint32_t* ou = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          ou[i] = f2bf2(
              bf2f((uint16_t)(xu[i] & 0xFFFFu)) * inv * bf2f((uint16_t)(wu[i] & 0xFFFFu)),
              bf2f((uint16_t)(xu[i] >> 16))     * inv * bf2f((uint16_t)(wu[i] >> 16)));
        }
        BST4(ov, r_xout, off, A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        if (__hip_atomic_fetch_add(flg_par + LMH_ARGMAX_FLG_NCNT, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)p.M) {
#pragma unroll
          for (int s = 0; s < 8; s++) {
            BST1((int)ep, r_flg, (LMH_ARGMAX_FLG_NRDY + s * 16) * 4, A_SC1);
          }
        }
      }
    }
  }

  const uint16_t* const x_eff = HAS_NORM ? p.x_norm_buf : p.x;
  const auto r_x = rsrc(x_eff);
  int x_row_off[NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    const int row_c = t * 16 + c;
    const int rc = (row_c < p.M) ? row_c : 0;
    x_row_off[t] = (rc * p.K + wave * 32 + kg * 8) * 2;
  }

  const int w_off_base = lrow * K_bytes + lcol * 16;
  const int lcol_s = lcol ^ (lrow & 7);
  const int wcol_s = (wave * 4 + kg) ^ (c & 7);
  uint64_t* const part_par = p.part_buf + (size_t)par * LMH_ARGMAX_MAX_M * LMH_ARGMAX_M1_GRID;
  const auto r_part = rsrc(part_par);
  if constexpr (SINGLE_TILE) {
    const int n16_0 = bid * 4;
    __amdgpu_buffer_rsrc_t rw[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int n16 = min(n16_0 + j, n16_tot - 1);
      rw[j] = rsrc(p.w + (size_t)n16 * 16 * (size_t)p.K);
    }
    v4f acc[4][NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++)
#pragma unroll
      for (int j = 0; j < 4; j++) acc[j][t] = (v4f){0.f, 0.f, 0.f, 0.f};

    v4i reg_w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) reg_w[j] = BLD(rw[j], w_off_base, 2);

    if constexpr (HAS_NORM) {
      if (tid == 0) {
        const int stripe = bid & 7;
        unsigned f = (unsigned)BLD1(r_flg, (LMH_ARGMAX_FLG_NRDY + stripe * 16) * 4, A_SC1);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { lmh_trip(p.ctl, 1u); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_flg, (LMH_ARGMAX_FLG_NRDY + stripe * 16) * 4, A_SC1);
        }
      }
      bar();
      inv_l1();
    }

    for (int kb = 0; kb < n_k128; kb++) {
#pragma unroll
      for (int j = 0; j < 4; j++) smem.w_lds[j][lrow][lcol_s] = reg_w[j];
      if (kb + 1 < n_k128) {
        const int nk = (kb + 1) * 256;
#pragma unroll
        for (int j = 0; j < 4; j++) reg_w[j] = BLD(rw[j], w_off_base + nk, 2);
      }
      const int k_off = kb * 256;
      v4i xv[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) xv[t] = BLD(r_x, x_row_off[t] + k_off, 0);
      bar();
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const v4i wv = smem.w_lds[j][c][wcol_s];
        const v4s b0 = s01(wv), b1 = s23(wv);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          acc[j][t] = mfma_bf16(s01(xv[t]), b0, acc[j][t]);
          acc[j][t] = mfma_bf16(s23(xv[t]), b1, acc[j][t]);
        }
      }
      if (kb + 1 < n_k128) bar();
    }
    bar();

    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int r = 0; r < 4; r++) smem.red[wave][kg * 4 + r][j * 16 + c] = acc[j][t][r];
      bar();
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row = wave * 4 + r;
        const int m = t * 16 + row;
        if (m < p.M) {
          const int col = n16_0 * 16 + lane;
          uint64_t cand = 0ull;
          if (col < p.N) {
            const float s = smem.red[0][row][lane] + smem.red[1][row][lane]
                          + smem.red[2][row][lane] + smem.red[3][row][lane];
            if constexpr (WRITE_LOGITS) {
              if (p.out_fp32) {
                static_cast<float*>(p.logits_out)[(size_t)m * p.N + col] = s;
              } else {
                static_cast<uint16_t*>(p.logits_out)[(size_t)m * p.N + col] = f2bf(s);
              }
            }
            cand = lmh_encode_cand(s, p.vocab_start + col);
          }
          cand = lmh_wave_max_u64(cand);
          if (lane == 0) {
            const v2i pk = {(int)(uint32_t)cand, (int)(uint32_t)(cand >> 32)};
            BST2(pk, r_part, (uint32_t)(((size_t)m * gdim + bid) * 8), A_SC1);
          }
        }
      }
      if (t + 1 < NMT) bar();
    }
  } else {
    uint64_t my_best[NMT][4];
#pragma unroll
    for (int t = 0; t < NMT; t++)
#pragma unroll
      for (int r = 0; r < 4; r++) my_best[t][r] = 0ull;

    bool waited_norm = false;
    for (int tile = bid; tile < n_tiles; tile += gdim) {
      const int n16_0 = tile * 4;
      __amdgpu_buffer_rsrc_t rw[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int n16 = min(n16_0 + j, n16_tot - 1);
        rw[j] = rsrc(p.w + (size_t)n16 * 16 * (size_t)p.K);
      }
      v4f acc[4][NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[j][t] = (v4f){0.f, 0.f, 0.f, 0.f};

      v4i reg_w[4];
#pragma unroll
      for (int j = 0; j < 4; j++) reg_w[j] = BLD(rw[j], w_off_base, 2);

      if constexpr (HAS_NORM) {
        if (!waited_norm) {
          if (tid == 0) {
            const int stripe = bid & 7;
            unsigned f = (unsigned)BLD1(r_flg, (LMH_ARGMAX_FLG_NRDY + stripe * 16) * 4, A_SC1);
            for (int spin = 0; f != ep; spin++) {
              if (spin > (1 << 22)) { lmh_trip(p.ctl, 1u); break; }
              if (spin >= 64) __builtin_amdgcn_s_sleep(1);
              asm volatile("" ::: "memory");
              f = (unsigned)BLD1(r_flg, (LMH_ARGMAX_FLG_NRDY + stripe * 16) * 4, A_SC1);
            }
          }
          bar();
          inv_l1();
          waited_norm = true;
        }
      }

      for (int kb = 0; kb < n_k128; kb++) {
#pragma unroll
        for (int j = 0; j < 4; j++) smem.w_lds[j][lrow][lcol_s] = reg_w[j];
        if (kb + 1 < n_k128) {
          const int nk = (kb + 1) * 256;
#pragma unroll
          for (int j = 0; j < 4; j++) reg_w[j] = BLD(rw[j], w_off_base + nk, 2);
        }
        const int k_off = kb * 256;
        v4i xv[NMT];
#pragma unroll
        for (int t = 0; t < NMT; t++) xv[t] = BLD(r_x, x_row_off[t] + k_off, 0);
        bar();
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const v4i wv = smem.w_lds[j][c][wcol_s];
          const v4s b0 = s01(wv), b1 = s23(wv);
#pragma unroll
          for (int t = 0; t < NMT; t++) {
            acc[j][t] = mfma_bf16(s01(xv[t]), b0, acc[j][t]);
            acc[j][t] = mfma_bf16(s23(xv[t]), b1, acc[j][t]);
          }
        }
        if (kb + 1 < n_k128) bar();
      }
      bar();

      for (int t = 0; t < NMT; t++) {
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int r = 0; r < 4; r++) smem.red[wave][kg * 4 + r][j * 16 + c] = acc[j][t][r];
        bar();
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = wave * 4 + r;
          const int m = t * 16 + row;
          if (m < p.M) {
            const int col = n16_0 * 16 + lane;
            if (col < p.N) {
              const float s = smem.red[0][row][lane] + smem.red[1][row][lane]
                            + smem.red[2][row][lane] + smem.red[3][row][lane];
              if constexpr (WRITE_LOGITS) {
                if (p.out_fp32) {
                  static_cast<float*>(p.logits_out)[(size_t)m * p.N + col] = s;
                } else {
                  static_cast<uint16_t*>(p.logits_out)[(size_t)m * p.N + col] = f2bf(s);
                }
              }
              my_best[t][r] = max(my_best[t][r], lmh_encode_cand(s, p.vocab_start + col));
            }
          }
        }
        if (t + 1 < NMT || tile + gdim < n_tiles) bar();
      }
    }

    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row = wave * 4 + r;
        const int m = t * 16 + row;
        if (m < p.M) {
          const uint64_t cand = lmh_wave_max_u64(my_best[t][r]);
          if (lane == 0) {
            const v2i pk = {(int)(uint32_t)cand, (int)(uint32_t)(cand >> 32)};
            BST2(pk, r_part, (uint32_t)(((size_t)m * gdim + bid) * 8), A_SC1);
          }
        }
      }
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (bid != 0) {
    if (tid == 0) BST1((int)ep, r_flg, (uint32_t)((LMH_ARGMAX_FLG_DONE + bid) * 4), A_SC1);
    return;
  }

  // WG0 polls all other WGs' done flags in parallel (zero atomics!)
  for (int g = tid; g < gdim; g += 256) {
    if (g > 0) {
      unsigned f = (unsigned)BLD1(r_flg, (uint32_t)((LMH_ARGMAX_FLG_DONE + g) * 4), A_SC1);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { lmh_trip(p.ctl, 2u); break; }
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_flg, (uint32_t)((LMH_ARGMAX_FLG_DONE + g) * 4), A_SC1);
      }
    }
  }
  if constexpr (HAS_NORM) {
    if (tid == 0) {
      unsigned obr = (unsigned)BLD1(r_flg, LMH_ARGMAX_FLG_OBRDY * 4, A_SC1);
      for (int spin = 0; obr != ep; spin++) {
        if (spin > (1 << 22)) { lmh_trip(p.ctl, 3u); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        obr = (unsigned)BLD1(r_flg, LMH_ARGMAX_FLG_OBRDY * 4, A_SC1);
      }
    }
  }
  bar();
  inv_l1();

  // Reduce across all gdim WGs in parallel (4 waves)
  for (int m = wave; m < p.M; m += 4) {
    uint64_t mx = 0ull;
    for (int g = lane; g < gdim; g += 64) {
      const v2i pk = BLD2(r_part, (uint32_t)(((size_t)m * gdim + g) * 8), A_SC1);
      mx = max(mx, ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x);
    }
    mx = lmh_wave_max_u64(mx);
    if (lane == 0) smem.loc_win[m] = mx;
  }
  bar();

  // Wave 0 performs 8-byte/row xGMI All-Gather across TP4/TP8 using 8-slot ring buffer (`ep & 7`)
  if (wave == 0) {
    uint64_t glob_win = (lane < p.M) ? smem.loc_win[lane] : 0ull;
    const bool do_ar = (p.skip_ar == 0 && p.tp > 1);
    if (do_ar) {
      const int ipc_slot = (int)(ep & (unsigned)LMH_ARGMAX_IPC_MASK);
      const uint32_t base_off = (uint32_t)(
          ipc_slot * LMH_ARGMAX_IPC_SLOT_B + p.rank * LMH_ARGMAX_IPC_PSTRIDE);
      if (lane < p.M) {
        const v2i pk = {(int)(uint32_t)glob_win, (int)(uint32_t)(glob_win >> 32)};
#pragma nounroll
        for (int peer = 0; peer < p.tp; peer++) {
          if (peer == p.rank) {
            BST2(pk, rsrc(p.ipc[peer]), base_off + (uint32_t)(lane * 8), A_SC1);
          } else {
            BST2(pk, rsrc(p.ipc[peer]), base_off + (uint32_t)(lane * 8), A_SYS_LMH);
          }
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const uint32_t foff = base_off + (uint32_t)LMH_ARGMAX_IPC_FLAG_OFF;
#pragma nounroll
        for (int peer = 0; peer < p.tp; peer++) {
          if (peer == p.rank) {
            BST1((int)ep, rsrc(p.ipc[peer]), foff, A_SC1);
          } else {
            BST1((int)ep, rsrc(p.ipc[peer]), foff, A_SYS_LMH);
          }
        }
      }
      const auto r_self = rsrc(p.ipc[p.rank]);
      if (lane < p.tp && lane != p.rank) {
        const uint32_t foff = (uint32_t)(
            ipc_slot * LMH_ARGMAX_IPC_SLOT_B + lane * LMH_ARGMAX_IPC_PSTRIDE + LMH_ARGMAX_IPC_FLAG_OFF);
        unsigned f = (unsigned)BLD1(r_self, foff, A_SYS_LMH);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { lmh_trip(p.ctl, 4u); break; }
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_self, foff, A_SYS_LMH);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane < p.M) {
        glob_win = 0ull;
#pragma nounroll
        for (int src = 0; src < p.tp; src++) {
          const uint32_t soff = (uint32_t)(
              ipc_slot * LMH_ARGMAX_IPC_SLOT_B + src * LMH_ARGMAX_IPC_PSTRIDE + lane * 8);
          const v2i pk = (src == p.rank)
              ? BLD2(r_self, soff, A_SC1)
              : BLD2(r_self, soff, A_SYS_LMH);
          const uint64_t v = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
          glob_win = max(glob_win, v);
        }
      }
    }
    if (lane < p.M) {
      p.argmax_out[lane] = (int64_t)lmh_decode_idx(glob_win);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) {
      BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1);
    }
  }
}

// Dedicated 4.98 TB/s 256T x 4 WGs/CU (1216 WGs = 16 waves/CU, 40 VGPRs!) M=1 streaming BF16 LM-Head Stage 1.
// Keeps zero IPC/atomic/branch code in hot GEMV so LLVM allocates <=40 VGPRs -> full 4 WGs/CU (~66 us!).
__global__ void __launch_bounds__(256, 4) dsv41_bf16_lm_head_argmax_m1_s1_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint64_t* __restrict__ part_buf,
    int N, int vocab_start) {
  __shared__ uint16_t sx[5120];
  __shared__ uint64_t s_w[4];
  const int bid = blockIdx.x;
  const int gdim = gridDim.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  const auto rx = rsrc(x);
  for (int i = tid; i < 640; i += 256) {
    *reinterpret_cast<v4i*>(&sx[i * 8]) = BLD(rx, i * 16, 0);
  }
  bar();

  uint64_t best = 0ull;
  const int total_waves = gdim * 4;
  const int w_id = bid * 4 + wave;
  const int lane_b = lane * 16;

  for (int row = w_id; row < N; row += total_waves) {
    const auto rw = rsrc(w + (size_t)row * 5120u);
    float acc = 0.f;
    v4i wv = BLD(rw, lane_b, 2);
    v4i wb = BLD(rw, 1024 + lane_b, 2);
#pragma unroll 1
    for (int k = 0; k < 10; k++) {
      v4i wn;
      if (k + 2 < 10) wn = BLD(rw, (k + 2) * 1024 + lane_b, 2);
      const v4i xk = *reinterpret_cast<const v4i*>(&sx[k * 512 + lane * 8]);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        acc = fmaf(bf2f((uint32_t)xk[i] & 0xffffu), bf2f((uint32_t)wv[i] & 0xffffu), acc);
        acc = fmaf(bf2f((uint32_t)xk[i] >> 16),     bf2f((uint32_t)wv[i] >> 16),     acc);
      }
      wv = wb;
      wb = wn;
    }
    const float s = wave_sum64_b32(acc);
    if (lane == 0) best = max(best, lmh_encode_cand(s, vocab_start + row));
  }
  if (lane == 0) s_w[wave] = best;
  bar();
  if (tid == 0) {
    part_buf[bid] = max(max(s_w[0], s_w[1]), max(s_w[2], s_w[3]));
  }
}

// Tiny 1-WG Stage 2 (~3-4 us): reduces 1216 uint64 partials + 8-byte xGMI All-Gather across TP4/TP8.
__global__ void __launch_bounds__(256, 1) dsv41_bf16_lm_head_argmax_m1_s2_xgmi_kernel(
    LmHeadArgmaxXgmiParams p, int gdim) {
  __shared__ uint64_t s_w[4];
  __shared__ unsigned s_ep;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  uint64_t mx = 0ull;
  for (int g = tid; g < gdim; g += 256) {
    mx = max(mx, p.part_buf[g]);
  }
  mx = lmh_wave_max_u64(mx);
  if (lane == 0) s_w[wave] = mx;
  bar();
  if (wave == 0) {
    const unsigned ep = s_ep;
    uint64_t glob_win = max(max(s_w[0], s_w[1]), max(s_w[2], s_w[3]));
    const bool do_ar = (p.skip_ar == 0 && p.tp > 1);
    if (do_ar) {
      const int ipc_slot = (int)(ep & (unsigned)LMH_ARGMAX_IPC_MASK);
      const uint32_t base_off = (uint32_t)(
          ipc_slot * LMH_ARGMAX_IPC_SLOT_B + p.rank * LMH_ARGMAX_IPC_PSTRIDE);
      if (lane == 0) {
        const v2i pk = {(int)(uint32_t)glob_win, (int)(uint32_t)(glob_win >> 32)};
#pragma nounroll
        for (int peer = 0; peer < p.tp; peer++) {
          if (peer == p.rank) BST2(pk, rsrc(p.ipc[peer]), base_off, A_SC1);
          else BST2(pk, rsrc(p.ipc[peer]), base_off, A_SYS_LMH);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        const uint32_t foff = base_off + (uint32_t)LMH_ARGMAX_IPC_FLAG_OFF;
#pragma nounroll
        for (int peer = 0; peer < p.tp; peer++) {
          if (peer == p.rank) BST1((int)ep, rsrc(p.ipc[peer]), foff, A_SC1);
          else BST1((int)ep, rsrc(p.ipc[peer]), foff, A_SYS_LMH);
        }
      }
      const auto r_self = rsrc(p.ipc[p.rank]);
      if (lane < p.tp && lane != p.rank) {
        const uint32_t foff = (uint32_t)(
            ipc_slot * LMH_ARGMAX_IPC_SLOT_B + lane * LMH_ARGMAX_IPC_PSTRIDE + LMH_ARGMAX_IPC_FLAG_OFF);
        unsigned f = (unsigned)BLD1(r_self, foff, A_SYS_LMH);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) { lmh_trip(p.ctl, 6u); break; }
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_self, foff, A_SYS_LMH);
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        glob_win = 0ull;
#pragma nounroll
        for (int src = 0; src < p.tp; src++) {
          const uint32_t soff = (uint32_t)(
              ipc_slot * LMH_ARGMAX_IPC_SLOT_B + src * LMH_ARGMAX_IPC_PSTRIDE);
          const v2i pk = (src == p.rank) ? BLD2(r_self, soff, A_SC1) : BLD2(r_self, soff, A_SYS_LMH);
          glob_win = max(glob_win, ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x);
        }
      }
    }
    if (lane == 0) {
      p.argmax_out[0] = (int64_t)lmh_decode_idx(glob_win);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1);
    }
  }
}

// ============================================================================
// 8. RadLmHeadUltra: Pre-Swizzled MFMA-Native K128N BF16 LM-Head (5.06 TB/s M=1, 83us M=48)
// ============================================================================
__global__ void __launch_bounds__(256, 4) dsv41_pack_bf16_k128n_kernel(
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ w_pack_k128n,
    int N, int K) {
  const int n16 = blockIdx.x;
  const int kb128 = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int c = lane & 15;
  const int n16_tot = N >> 4;
  const size_t src_off = (size_t)(n16 * 16 + c) * (size_t)K + (size_t)(kb128 * 128 + wave * 32 + kg * 8);
  const size_t dst_off = ((size_t)kb128 * n16_tot + n16) * 2048u + (size_t)tid * 8u;
  *reinterpret_cast<v4i*>(w_pack_k128n + dst_off) = *reinterpret_cast<const v4i*>(w + src_off);
}

// M=1 1-Launch K128N MFMA LM-Head (505 WGs, 1 KB LDS, ~58 VGPRs -> 4 WGs/CU, 5.06 TB/s!)
// Writes local winner to best_u64[0]; last WG triggers in-kernel TP4/TP8 xGMI All-Gather & decode!
template <int NCOLS16, bool WRITE_LOGITS, bool OUT_FP32>
__global__ void __launch_bounds__(512, 2) dsv41_lmh_k128n_m1_xgmi_kernel(LmHeadArgmaxXgmiParams p) {
  const int bid = blockIdx.x;
  const int gdim = gridDim.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int wg_k = wave >> 2;
  const int w4 = wave & 3;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int c = lane & 15;

  constexpr int NCOLS = NCOLS16 * 16;
  const int n16_tot = p.N >> 4;
  const int n16_0 = bid * NCOLS16;
  const int n_k128 = p.K >> 7;
  const int k_half = n_k128 >> 1;
  const int kb_beg = wg_k * k_half;
  const int kb_end = (wg_k == 0) ? k_half : n_k128;
  const int lane_b = lane * 16;

  __shared__ float red[8][NCOLS];
  __shared__ uint64_t s_w[8];
  __shared__ unsigned s_last;

  const auto r_x = rsrc(p.x);
  const uint32_t x_base_off = (uint32_t)((w4 * 32 + kg * 8) * 2);
  const size_t k128_slab_u16 = (size_t)n16_tot * 2048u;
  const uint32_t w_wave_off = (uint32_t)(w4 * 1024 + lane_b);
  const bool full_tile = (n16_0 + NCOLS16 <= n16_tot);

  v4f acc[NCOLS16];
#pragma unroll
  for (int j = 0; j < NCOLS16; j++) acc[j] = (v4f){0.f, 0.f, 0.f, 0.f};

  auto load_w = [&](int kb, v4i out_w[NCOLS16]) {
    const size_t slab_u16 = (size_t)kb * k128_slab_u16;
    if (full_tile) {
      const auto rw = rsrc(p.w_pack_k128n + slab_u16 + (size_t)n16_0 * 2048u);
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) out_w[j] = BLD(rw, w_wave_off + (uint32_t)(j * 4096), 2);
    } else {
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) {
        const int n16 = min(n16_0 + j, n16_tot - 1);
        out_w[j] = BLD(rsrc(p.w_pack_k128n + slab_u16 + (size_t)n16 * 2048u), w_wave_off, 2);
      }
    }
  };

  if (kb_beg < kb_end) {
    v4i w_cur[NCOLS16];
    load_w(kb_beg, w_cur);
#pragma unroll 1
    for (int kb = kb_beg; kb < kb_end; kb++) {
      v4i w_nxt[NCOLS16];
      if (kb + 1 < kb_end) load_w(kb + 1, w_nxt);
      const v4i xv = BLD(r_x, x_base_off + (uint32_t)(kb * 256), 0);
      const v4s a0 = s01(xv), a1 = s23(xv);
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) {
        acc[j] = mfma_bf16(a0, s01(w_cur[j]), acc[j]);
        acc[j] = mfma_bf16(a1, s23(w_cur[j]), acc[j]);
        w_cur[j] = w_nxt[j];
      }
    }
  }

  if (kg == 0) {
#pragma unroll
    for (int j = 0; j < NCOLS16; j++) red[wave][j * 16 + c] = acc[j][0];
  }
  bar();

  uint64_t best = 0ull;
  if (tid < NCOLS) {
    const int col = n16_0 * 16 + tid;
    if (col < p.N) {
      const float s = ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]))
                    + ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
      if constexpr (WRITE_LOGITS) {
        if constexpr (OUT_FP32) static_cast<float*>(p.logits_out)[col] = s;
        else static_cast<uint16_t*>(p.logits_out)[col] = f2bf(s);
      }
      best = lmh_encode_cand(s, p.vocab_start + col);
    }
  }
  best = lmh_wave_max_u64(best);
  if (lane == 0) s_w[wave] = best;
  bar();
  if (tid == 0) {
    uint64_t mx = max(max(s_w[0], s_w[1]), max(s_w[2], s_w[3]));
    mx = max(mx, max(max(s_w[4], s_w[5]), max(s_w[6], s_w[7])));
    __hip_atomic_fetch_max(&p.best_u64[0], (unsigned long long)mx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    const unsigned prev = __hip_atomic_fetch_add(&p.done_cnt[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    s_last = (prev + 1u == (unsigned)gdim) ? 1u : 0u;
  }
  bar();
  if (s_last == 0u || wave != 0) return;

  const unsigned ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  const v2i loc_pk = BLD2(rsrc(p.best_u64), 0, A_SC1);
  uint64_t glob_win = ((uint64_t)(uint32_t)loc_pk.y << 32) | (uint32_t)loc_pk.x;
  if (lane == 0) {
    const v2i z2 = {0, 0};
    BST2(z2, rsrc(p.best_u64), 0, A_SC1);
    BST1(0, rsrc(p.done_cnt), 0, A_SC1);
  }
  const bool do_ar = (p.skip_ar == 0 && p.tp > 1);
  if (do_ar) {
    const int ipc_slot = (int)(ep & (unsigned)LMH_ARGMAX_IPC_MASK);
    const uint32_t base_off = (uint32_t)(
        ipc_slot * LMH_ARGMAX_IPC_SLOT_B + p.rank * LMH_ARGMAX_IPC_PSTRIDE);
    if (lane == 0) {
      const v2i pk = {(int)(uint32_t)glob_win, (int)(uint32_t)(glob_win >> 32)};
#pragma nounroll
      for (int peer = 0; peer < p.tp; peer++) {
        if (peer == p.rank) BST2(pk, rsrc(p.ipc[peer]), base_off, A_SC1);
        else BST2(pk, rsrc(p.ipc[peer]), base_off, A_SYS_LMH);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      const uint32_t foff = base_off + (uint32_t)LMH_ARGMAX_IPC_FLAG_OFF;
#pragma nounroll
      for (int peer = 0; peer < p.tp; peer++) {
        if (peer == p.rank) BST1((int)ep, rsrc(p.ipc[peer]), foff, A_SC1);
        else BST1((int)ep, rsrc(p.ipc[peer]), foff, A_SYS_LMH);
      }
    }
    const auto r_self = rsrc(p.ipc[p.rank]);
    if (lane < p.tp && lane != p.rank) {
      const uint32_t foff = (uint32_t)(
          ipc_slot * LMH_ARGMAX_IPC_SLOT_B + lane * LMH_ARGMAX_IPC_PSTRIDE + LMH_ARGMAX_IPC_FLAG_OFF);
      unsigned f = (unsigned)BLD1(r_self, foff, A_SYS_LMH);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { lmh_trip(p.ctl, 7u); break; }
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_self, foff, A_SYS_LMH);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (lane == 0) {
      glob_win = 0ull;
#pragma nounroll
      for (int src = 0; src < p.tp; src++) {
        const uint32_t soff = (uint32_t)(
            ipc_slot * LMH_ARGMAX_IPC_SLOT_B + src * LMH_ARGMAX_IPC_PSTRIDE);
        const v2i pk = (src == p.rank) ? BLD2(r_self, soff, A_SC1) : BLD2(r_self, soff, A_SYS_LMH);
        glob_win = max(glob_win, ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x);
      }
    }
  }
  if (lane == 0) {
    p.argmax_out[0] = (int64_t)lmh_decode_idx(glob_win);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1);
  }
}

// M=2..48 Stage 1: Coalesced-xLDS Split-K=2 K128N MFMA LM-Head (0 spills, 16 KB LDS)
template <int NMT, int NCOLS16, int MAX_WGCU, bool PREFETCH2 = false>
__global__ void __launch_bounds__(256, MAX_WGCU) dsv41_lmh_k128n_sk2_s1_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_pack_k128n,
    float* __restrict__ split_part,
    int M, int N, int K) {
  const int bn = blockIdx.x;
  const int sk = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int c = lane & 15;

  const int n16_tot = N >> 4;
  const int n16_0 = bn * NCOLS16;
  const int n_k128 = K >> 7;
  const int k_half = n_k128 >> 1;
  const int kb_beg = sk * k_half;
  const int kb_end = kb_beg + k_half;
  const int lane_b = lane * 16;

  __shared__ union {
    v4i x_lds[NMT][16][16];
    float red[4][16][64];
  } smem;

  const int lrow = tid >> 4;
  const int lcol = tid & 15;
  const int lcol_s = lcol ^ (lrow & 7);
  const int wcol_s = (wave * 4 + kg) ^ (c & 7);

  const auto r_x = rsrc(x);
  int x_load_off[NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    const int row = t * 16 + lrow;
    x_load_off[t] = (row < M) ? ((row * K + lcol * 8) * 2) : -1;
  }

  v4f acc[NCOLS16][NMT];
#pragma unroll
  for (int j = 0; j < NCOLS16; j++)
#pragma unroll
    for (int t = 0; t < NMT; t++) acc[j][t] = (v4f){0.f, 0.f, 0.f, 0.f};

  const size_t k128_slab_u16 = (size_t)n16_tot * 2048u;
  const uint32_t w_wave_off = (uint32_t)(wave * 1024 + lane_b);
  const bool full_tile = (n16_0 + NCOLS16 <= n16_tot);
  const v4i z = {0, 0, 0, 0};

  auto load_w = [&](int kb, v4i out_w[NCOLS16]) {
    const size_t slab_u16 = (size_t)kb * k128_slab_u16;
    if (full_tile) {
      const auto rw = rsrc(w_pack_k128n + slab_u16 + (size_t)n16_0 * 2048u);
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) out_w[j] = BLD(rw, w_wave_off + (uint32_t)(j * 4096), 2);
    } else {
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) {
        const int n16 = min(n16_0 + j, n16_tot - 1);
        out_w[j] = BLD(rsrc(w_pack_k128n + slab_u16 + (size_t)n16 * 2048u), w_wave_off, 2);
      }
    }
  };

  if constexpr (PREFETCH2) {
    v4i w_cur[NCOLS16];
    load_w(kb_beg, w_cur);
#pragma unroll 1
    for (int kb = kb_beg; kb < kb_end; kb++) {
      v4i w_nxt[NCOLS16];
      if (kb + 1 < kb_end) load_w(kb + 1, w_nxt);
      const uint32_t k_off = (uint32_t)(kb * 256);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        smem.x_lds[t][lrow][lcol_s] = (x_load_off[t] >= 0) ? BLD(r_x, (uint32_t)x_load_off[t] + k_off, 0) : z;
      }
      bar();
      v4i xv[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) xv[t] = smem.x_lds[t][c][wcol_s];
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) {
        const v4s b0 = s01(w_cur[j]), b1 = s23(w_cur[j]);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          acc[j][t] = mfma_bf16(s01(xv[t]), b0, acc[j][t]);
          acc[j][t] = mfma_bf16(s23(xv[t]), b1, acc[j][t]);
        }
        w_cur[j] = w_nxt[j];
      }
      if (kb + 1 < kb_end) bar();
    }
  } else {
#pragma unroll 1
    for (int kb = kb_beg; kb < kb_end; kb++) {
      v4i wv[NCOLS16];
      load_w(kb, wv);
      const uint32_t k_off = (uint32_t)(kb * 256);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        smem.x_lds[t][lrow][lcol_s] = (x_load_off[t] >= 0) ? BLD(r_x, (uint32_t)x_load_off[t] + k_off, 0) : z;
      }
      bar();
      v4i xv[NMT];
#pragma unroll
      for (int t = 0; t < NMT; t++) xv[t] = smem.x_lds[t][c][wcol_s];
#pragma unroll
      for (int j = 0; j < NCOLS16; j++) {
        const v4s b0 = s01(wv[j]), b1 = s23(wv[j]);
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          acc[j][t] = mfma_bf16(s01(xv[t]), b0, acc[j][t]);
          acc[j][t] = mfma_bf16(s23(xv[t]), b1, acc[j][t]);
        }
      }
      if (kb + 1 < kb_end) bar();
    }
  }
  bar();

  float* const out_sk = split_part + (size_t)sk * (size_t)M * (size_t)N;
  for (int t = 0; t < NMT; t++) {
#pragma unroll
    for (int grp = 0; grp < NCOLS16; grp += 4) {
      const int cnt = (grp + 4 <= NCOLS16) ? 4 : (NCOLS16 - grp);
      for (int j = 0; j < cnt; j++)
#pragma unroll
        for (int r = 0; r < 4; r++) smem.red[wave][kg * 4 + r][j * 16 + c] = acc[grp + j][t][r];
      bar();
      const int row = tid >> 4;
      const int q = tid & 15;
      const int m = t * 16 + row;
      const int col = (n16_0 + grp) * 16 + q * 4;
      if (q < cnt * 4 && m < M && col < N) {
        v4f ov;
#pragma unroll
        for (int i = 0; i < 4; i++)
          ov[i] = (smem.red[0][row][q * 4 + i] + smem.red[1][row][q * 4 + i])
                + (smem.red[2][row][q * 4 + i] + smem.red[3][row][q * 4 + i]);
        *reinterpret_cast<v4f*>(out_sk + (size_t)m * N + col) = ov;
      }
      if (grp + 4 < NCOLS16 || t + 1 < NMT) bar();
    }
  }
}

// M=2..48 Stage 2: Full-CU Split-K=2 Reduce + Optional Logits + Self-Resetting Local Argmax + TP4/TP8 xGMI!
template <bool WRITE_LOGITS, bool OUT_FP32>
__global__ void __launch_bounds__(256, 4) dsv41_lmh_k128n_sk2_s2_xgmi_kernel(LmHeadArgmaxXgmiParams p) {
  const int chunk = blockIdx.x;
  const int n_chunks = gridDim.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  const int n_v4 = p.N >> 2;
  const int c_beg = (chunk * n_v4) / n_chunks;
  const int c_end = ((chunk + 1) * n_v4) / n_chunks;
  const size_t sk_stride = (size_t)p.M * (size_t)p.N;
  const size_t row_off = (size_t)m * (size_t)p.N;

  uint64_t best = 0ull;
  for (int q = c_beg + tid; q < c_end; q += 256) {
    const int col = q * 4;
    const v4f s0 = *reinterpret_cast<const v4f*>(p.split_part + row_off + col);
    const v4f s1 = *reinterpret_cast<const v4f*>(p.split_part + sk_stride + row_off + col);
    const v4f s = s0 + s1;
    if constexpr (WRITE_LOGITS) {
      if constexpr (OUT_FP32) {
        *reinterpret_cast<v4f*>(static_cast<float*>(p.logits_out) + row_off + col) = s;
      } else {
        uint16_t b4[4] = {f2bf(s[0]), f2bf(s[1]), f2bf(s[2]), f2bf(s[3])};
        *reinterpret_cast<v2i*>(static_cast<uint16_t*>(p.logits_out) + row_off + col) =
            *reinterpret_cast<const v2i*>(b4);
      }
    }
    best = max(best, lmh_encode_cand(s[0], p.vocab_start + col + 0));
    best = max(best, lmh_encode_cand(s[1], p.vocab_start + col + 1));
    best = max(best, lmh_encode_cand(s[2], p.vocab_start + col + 2));
    best = max(best, lmh_encode_cand(s[3], p.vocab_start + col + 3));
  }

  best = lmh_wave_max_u64(best);
  __shared__ uint64_t s_w[4];
  __shared__ unsigned s_do_xgmi;
  if (lane == 0) s_w[wave] = best;
  bar();
  if (tid == 0) {
    const uint64_t mx = max(max(s_w[0], s_w[1]), max(s_w[2], s_w[3]));
    __hip_atomic_fetch_max(&p.best_u64[m], (unsigned long long)mx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    const unsigned prev = __hip_atomic_fetch_add(&p.done_cnt[m], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned do_xgmi = 0u;
    if (prev + 1u == (unsigned)n_chunks) {
      if (p.skip_ar != 0 || p.tp <= 1) {
        const v2i pk = BLD2(rsrc(p.best_u64), (uint32_t)(m * 8), A_SC1);
        const uint64_t win = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
        p.argmax_out[m] = (int64_t)lmh_decode_idx(win);
        const v2i z2 = {0, 0};
        BST2(z2, rsrc(p.best_u64), (uint32_t)(m * 8), A_SC1);
        BST1(0, rsrc(p.done_cnt), (uint32_t)(m * 4), A_SC1);
      } else {
        const unsigned row_done = __hip_atomic_fetch_add(&p.done_cnt[LMH_ARGMAX_MAX_M], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (row_done + 1u == (unsigned)p.M) do_xgmi = 1u;
      }
    }
    s_do_xgmi = do_xgmi;
  }
  bar();
  if (s_do_xgmi == 0u || wave != 0) return;

  // Last arriving WG across all M rows executes the 8-slot xGMI TP4/TP8 All-Gather for all M rows in 1 wave!
  const unsigned ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  uint64_t glob_win = 0ull;
  if (lane < p.M) {
    const v2i pk = BLD2(rsrc(p.best_u64), (uint32_t)(lane * 8), A_SC1);
    glob_win = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
    const v2i z2 = {0, 0};
    BST2(z2, rsrc(p.best_u64), (uint32_t)(lane * 8), A_SC1);
    BST1(0, rsrc(p.done_cnt), (uint32_t)(lane * 4), A_SC1);
  }
  if (lane == 0) {
    BST1(0, rsrc(p.done_cnt), (uint32_t)(LMH_ARGMAX_MAX_M * 4), A_SC1);
  }
  const int ipc_slot = (int)(ep & (unsigned)LMH_ARGMAX_IPC_MASK);
  const uint32_t base_off = (uint32_t)(
      ipc_slot * LMH_ARGMAX_IPC_SLOT_B + p.rank * LMH_ARGMAX_IPC_PSTRIDE);
  if (lane < p.M) {
    const v2i pk = {(int)(uint32_t)glob_win, (int)(uint32_t)(glob_win >> 32)};
#pragma nounroll
    for (int peer = 0; peer < p.tp; peer++) {
      if (peer == p.rank) BST2(pk, rsrc(p.ipc[peer]), base_off + (uint32_t)(lane * 8), A_SC1);
      else BST2(pk, rsrc(p.ipc[peer]), base_off + (uint32_t)(lane * 8), A_SYS_LMH);
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if (lane == 0) {
    const uint32_t foff = base_off + (uint32_t)LMH_ARGMAX_IPC_FLAG_OFF;
#pragma nounroll
    for (int peer = 0; peer < p.tp; peer++) {
      if (peer == p.rank) BST1((int)ep, rsrc(p.ipc[peer]), foff, A_SC1);
      else BST1((int)ep, rsrc(p.ipc[peer]), foff, A_SYS_LMH);
    }
  }
  const auto r_self = rsrc(p.ipc[p.rank]);
  if (lane < p.tp && lane != p.rank) {
    const uint32_t foff = (uint32_t)(
        ipc_slot * LMH_ARGMAX_IPC_SLOT_B + lane * LMH_ARGMAX_IPC_PSTRIDE + LMH_ARGMAX_IPC_FLAG_OFF);
    unsigned f = (unsigned)BLD1(r_self, foff, A_SYS_LMH);
    for (int spin = 0; f != ep; spin++) {
      if (spin > (1 << 22)) { lmh_trip(p.ctl, 8u); break; }
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      asm volatile("" ::: "memory");
      f = (unsigned)BLD1(r_self, foff, A_SYS_LMH);
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if (lane < p.M) {
    glob_win = 0ull;
#pragma nounroll
    for (int src = 0; src < p.tp; src++) {
      const uint32_t soff = (uint32_t)(
          ipc_slot * LMH_ARGMAX_IPC_SLOT_B + src * LMH_ARGMAX_IPC_PSTRIDE + lane * 8);
      const v2i pk = (src == p.rank) ? BLD2(r_self, soff, A_SC1) : BLD2(r_self, soff, A_SYS_LMH);
      glob_win = max(glob_win, ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x);
    }
    p.argmax_out[lane] = (int64_t)lmh_decode_idx(glob_win);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if (lane == 0) {
    BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1);
  }
}

// ============================================================================
// Fast block-32 FP8 E4M3FNUZ [N, K] + FP32 scale [N/32, K/32] -> BF16 [N, K].
// Each thread converts 16 contiguous FP8 elements (within one 32-col scale block)
// using hardware v_cvt_pk_f32_fp8, storing 2x 128-bit BF16 vectors (coalesced).
// ============================================================================
__global__ void __launch_bounds__(256, 4) dsv41_fp8_b32_dequant_bf16_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    uint16_t* __restrict__ out,
    int N,
    int K) {
  const int tid = threadIdx.x;
  const int row = (int)blockIdx.y * 8 + (tid >> 5);
  const int k16 = (int)blockIdx.x * 32 + (tid & 31);
  const int k_chunks = K >> 4;
  if (row >= N || k16 >= k_chunks) return;

  const int k_blocks = K >> 5;
  const float sc = s[(size_t)(row >> 5) * k_blocks + (k16 >> 1)];
  const v4i w_vec = *reinterpret_cast<const v4i*>(w + (size_t)row * K + (size_t)k16 * 16);

  v4i out0, out1;
  {
    const v2f a = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w_vec.x, false);
    const v2f b = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w_vec.x, true);
    const v2f c = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w_vec.y, false);
    const v2f d = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w_vec.y, true);
    out0.x = (int)f2bf2(a.x * sc, a.y * sc);
    out0.y = (int)f2bf2(b.x * sc, b.y * sc);
    out0.z = (int)f2bf2(c.x * sc, c.y * sc);
    out0.w = (int)f2bf2(d.x * sc, d.y * sc);
  }
  {
    const v2f a = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w_vec.z, false);
    const v2f b = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w_vec.z, true);
    const v2f c = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w_vec.w, false);
    const v2f d = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w_vec.w, true);
    out1.x = (int)f2bf2(a.x * sc, a.y * sc);
    out1.y = (int)f2bf2(b.x * sc, b.y * sc);
    out1.z = (int)f2bf2(c.x * sc, c.y * sc);
    out1.w = (int)f2bf2(d.x * sc, d.y * sc);
  }

  uint16_t* dst = out + (size_t)row * K + (size_t)k16 * 16;
  *reinterpret_cast<v4i*>(dst) = out0;
  *reinterpret_cast<v4i*>(dst + 8) = out1;
}

}  // namespace dsv41_fp8_b32
extern "C" int dsv41_fp8_b32_set_guard(void* guard_ptr) {
  return tile_guard::set_record(guard_ptr);
}
extern "C" int dsv41_fp8_b32_linear_params_size() {
  return (int)sizeof(dsv41_fp8_b32::LinearParams);
}

extern "C" int dsv41_fp8_b32_wqb_rope_params_size() {
  return (int)sizeof(dsv41_fp8_b32::WqBRopeParams);
}

extern "C" int dsv41_fp8_b32_wqkv_a_norm_store_params_size() {
  return (int)sizeof(dsv41_fp8_b32::WqkvANormStoreParams);
}

extern "C" int dsv41_fp8_b32_attn_front_fused_params_size() {
  return (int)sizeof(dsv41_fp8_b32::AttnFrontFusedParams);
}

extern "C" int dsv41_fp8_b32_attn_front_sa_m1_params_size() {
  return (int)sizeof(dsv41_fp8_b32::AttnFrontSaM1Params);
}

extern "C" int dsv41_fp8_b32_attn_front_sa_m1_launch(const void* params_ptr, void* stream) {
  const auto& sp = *reinterpret_cast<const dsv41_fp8_b32::AttnFrontSaM1Params*>(params_ptr);
  const int tot_s = sp.splits1 + sp.splits2;
  if (sp.af.M != 1 || sp.af.q_lora_rank != 1280 || tot_s <= 0 || tot_s > 40) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int grid_n = (tot_s < 24) ? 282 : (258 + tot_s);
  hipLaunchKernelGGL(
      dsv41_fp8_b32::dsv41_fp8_b32_attn_front_sa_m1_kernel,
      dim3(grid_n), dim3(512), 0, s, sp);
  return (int)hipGetLastError();
}

extern "C" int dsv41_fp8_b32_shared_mlp_params_size() {
  return (int)sizeof(dsv41_fp8_b32::SharedMlpParams);
}

extern "C" int dsv41_bf16_lm_head_params_size() {
  return (int)sizeof(dsv41_fp8_b32::Bf16LmHeadParams);
}

extern "C" int dsv41_fast_argmax_params_size() {
  return (int)sizeof(dsv41_fp8_b32::FastArgmaxParams);
}

extern "C" int dsv41_lm_head_argmax_params_size() {
  return (int)sizeof(dsv41_fp8_b32::LmHeadArgmaxXgmiParams);
}

extern "C" size_t dsv41_lm_head_argmax_ipc_bytes() {
  return dsv41_fp8_b32::LMH_ARGMAX_IPC_BYTES;
}

extern "C" int dsv41_bf16_lm_head_pack_k128n(
    const void* w, void* w_pack_k128n, int N, int K, void* stream) {
  if ((N & 15) != 0 || (K & 127) != 0 || N <= 0 || K <= 0) return -1;
  hipLaunchKernelGGL(
      dsv41_fp8_b32::dsv41_pack_bf16_k128n_kernel,
      dim3(N >> 4, K >> 7), dim3(256), 0, (hipStream_t)stream,
      (const uint16_t*)w, (uint16_t*)w_pack_k128n, N, K);
  return (int)hipGetLastError();
}

extern "C" int dsv41_fp8_b32_dequant_bf16(
    const void* w, const void* s, void* out, int N, int K, void* stream) {
  if (N <= 0 || K <= 0 || (N & 31) != 0 || (K & 31) != 0) return -1;
  const int k_chunks = K >> 4;
  dim3 grid((k_chunks + 31) >> 5, (N + 7) >> 3);
  hipLaunchKernelGGL(
      dsv41_fp8_b32::dsv41_fp8_b32_dequant_bf16_kernel,
      grid, dim3(256), 0, (hipStream_t)stream,
      (const uint8_t*)w, (const float*)s, (uint16_t*)out, N, K);
  return (int)hipGetLastError();
}
extern "C" int dsv41_fp8_b32_linear_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_fp8_b32::LinearParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_fp8_b32::MMAX || (p.N & 15) != 0 || (p.K_pad & 127) != 0) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int nmt = (p.M + 15) / 16;

  if (p.N >= 16384 && (p.N & 63) == 0) {
    // Large N:
    //   - Engram wkv (N=25600, K=1536 -> nch_k=12): <1, 4, 2> (800 WGs, 4 WGs/CU, 0 wave imbalance -> 10.0us vs 10.6us!)
    //   - Draft FP8 LM head (N=32320, K=5120 -> nch_k=40): <1, 8, 4> (505 WGs, 4.22 TB/s vs 4.02 TB/s for <1,4,2>!)
    const int nch_k = p.K_pad >> 7;
    if (nmt == 1) {
      if (nch_k < 32 && (nch_k & 3) == 0) {
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_nc_kernel<1, 4, 2>),
                           dim3(p.N / 32, 1), dim3(256), 0, s, p);
      } else if ((nch_k % 6) == 0 && (nch_k % 8) != 0) {
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_nc_kernel<1, 6, 4>),
                           dim3(p.N / 64, 1), dim3(384), 0, s, p);
      } else {
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_nc_kernel<1, 8, 4>),
                           dim3(p.N / 64, 1), dim3(512), 0, s, p);
      }
    } else if (nmt == 2) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_nc_kernel<2, 4, 4>),
                         dim3(p.N / 64, 1), dim3(256), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_nc_kernel<3, 4, 4>),
                         dim3(p.N / 64, (nmt + 2) / 3), dim3(256), 0, s, p);
    }
  } else if (p.sk_part != nullptr && p.N == 5120 && p.K >= 10240 && p.M <= 48) {
    // Wide-K DSpark main_proj (5120 x 15360): SK=6 (480 WGs x 256T -> 3.93 TB/s @ M=6 vs 2.76 TB/s for SK=4!)
    constexpr int SK = 6;
    const int gx = p.N / 64;
    if (nmt == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_sk_nc_kernel<1, 4, 4, SK>),
                         dim3(gx, SK), dim3(256), 0, s, p);
    } else if (nmt == 2) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_sk_nc_kernel<2, 4, 4, SK>),
                         dim3(gx, SK), dim3(256), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_sk_nc_kernel<3, 4, 4, SK>),
                         dim3(gx, SK), dim3(256), 0, s, p);
    }
    if (p.norm_w != nullptr) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_sk_reduce_norm5120_kernel<SK>),
                         dim3(p.M), dim3(256), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_sk_reduce_kernel<SK>),
                         dim3((p.N + 2047) / 2048, p.M), dim3(256), 0, s, p);
    }
  } else if (p.N >= 4096 && (p.N & 31) == 0) {
    const int gx = p.N / 32;
    if (nmt == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_nc_kernel<1, 8, 2>),
                         dim3(gx, 1), dim3(512), 0, s, p);
    } else if (nmt == 2) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_nc_kernel<2, 8, 2>),
                         dim3(gx, 1), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_linear_nc_kernel<3, 8, 2>),
                         dim3(gx, (nmt + 2) / 3), dim3(512), 0, s, p);
    }
  } else {
    // Small N (<= 2048, e.g. wqa, wkv): 1-col (16 cols/WG), 8 waves, v4i stores!
    hipLaunchKernelGGL(
        dsv41_fp8_b32::dsv41_fp8_b32_linear_1c_kernel,
        dim3(p.N / 16, nmt), dim3(512), 0, s, p);
  }
  return (int)hipGetLastError();
}

extern "C" int dsv41_fp8_b32_wqb_rope_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_fp8_b32::WqBRopeParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_fp8_b32::MMAX || (p.N & 511) != 0 || (p.K_pad & 127) != 0) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int nmt = (p.M + 15) / 16;
  const int gx = p.N / 32;
  const int nch_k = p.K_pad >> 7;
  if ((nch_k % 5) == 0 && (nch_k % 6) != 0) {
    // Exact 5-wave balance (e.g. K=1280 -> 10 K128-blocks / 5 waves = 2 exact iters/wave, 0 wave imbalance!)
    if (nmt == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqb_rope_2c_kernel<1, 5>),
                         dim3(gx, 1), dim3(320), 0, s, p);
    } else if (nmt == 2) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqb_rope_2c_kernel<2, 5>),
                         dim3(gx, 1), dim3(320), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqb_rope_2c_kernel<3, 5>),
                         dim3(gx, (nmt + 2) / 3), dim3(320), 0, s, p);
    }
  } else {
    if (nmt == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqb_rope_2c_kernel<1, 6>),
                         dim3(gx, 1), dim3(384), 0, s, p);
    } else if (nmt == 2) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqb_rope_2c_kernel<2, 6>),
                         dim3(gx, 1), dim3(384), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqb_rope_2c_kernel<3, 6>),
                         dim3(gx, (nmt + 2) / 3), dim3(384), 0, s, p);
    }
  }
  return (int)hipGetLastError();
}

extern "C" int dsv41_fp8_b32_wqkv_a_norm_store_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_fp8_b32::WqkvANormStoreParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_fp8_b32::MMAX || (p.q_lora_rank & 15) != 0 || p.q_lora_rank > 1536) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int nmt = (p.M + 15) / 16;
  const int n_tiles = (p.q_lora_rank + 512) / 16;
  if ((n_tiles & 1) == 0) {
    // 2-col (32 cols/WG) Split-K=5, 8-wave (512t) loop-free GEMM:
    // 280 WGs (q_lora=1280) / 320 WGs (1536), exact 1 K128-chunk/wave, 2x less X traffic & shared scales!
    const int n32 = n_tiles >> 1;
    if (nmt == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqkv_a_2c_sk_gemm_kernel<1, 5, 8>),
                         dim3(n32, 5, 1), dim3(512), 0, s, p);
    } else if (nmt == 2) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqkv_a_2c_sk_gemm_kernel<2, 5, 8>),
                         dim3(n32, 5, 1), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqkv_a_2c_sk_gemm_kernel<3, 5, 8>),
                         dim3(n32, 5, (nmt + 2) / 3), dim3(512), 0, s, p);
    }
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqkv_a_sk_norm_store_kernel<5>),
                       dim3(2, p.M), dim3(64), 0, s, p);
  } else {
    if (nmt == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqkv_a_sk2_gemm_kernel<1>),
                         dim3(n_tiles, 2, 1), dim3(512), 0, s, p);
    } else if (nmt == 2) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqkv_a_sk2_gemm_kernel<2>),
                         dim3(n_tiles, 2, 1), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqkv_a_sk2_gemm_kernel<3>),
                         dim3(n_tiles, 2, (nmt + 2) / 3), dim3(512), 0, s, p);
    }
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_wqkv_a_sk_norm_store_kernel<2>),
                       dim3(2, p.M), dim3(64), 0, s, p);
  }
  return (int)hipGetLastError();
}

extern "C" int dsv41_fp8_b32_attn_front_fused_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_fp8_b32::AttnFrontFusedParams*>(params_ptr);
  if (p.M <= 0 || p.M > 48 || (p.q_lora_rank != 1280 && p.q_lora_rank != 1536)) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int nmt = (p.M + 15) / 16;
  if (p.q_lora_rank == 1280) {
    const int n_spare = (2 * p.M < 24) ? (2 * p.M) : 24;
    const int grid_n = 280 + n_spare;
    if (p.M == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_attn_front_1launch_kernel<1, 1280, 5, 8, 5, true>),
                         dim3(grid_n), dim3(512), 0, s, p);
    } else if (nmt == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_attn_front_1launch_kernel<1, 1280, 5, 8, 5, false>),
                         dim3(grid_n), dim3(512), 0, s, p);
    } else if (nmt == 2) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_attn_front_1launch_kernel<2, 1280, 5, 8, 5, false>),
                         dim3(grid_n), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_attn_front_1launch_kernel<3, 1280, 5, 8, 5, false>),
                         dim3(grid_n), dim3(512), 0, s, p);
    }
  } else {
    const int n_spare = (p.M <= 24) ? (2 * p.M) : p.M;
    const int grid_n = 256 + n_spare;
    if (p.M == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_attn_front_1launch_kernel<1, 1536, 4, 8, 6, true>),
                         dim3(grid_n), dim3(512), 0, s, p);
    } else if (nmt == 1) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_attn_front_1launch_kernel<1, 1536, 4, 8, 6, false>),
                         dim3(grid_n), dim3(512), 0, s, p);
    } else if (nmt == 2) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_attn_front_1launch_kernel<2, 1536, 4, 8, 6, false>),
                         dim3(grid_n), dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_attn_front_1launch_kernel<3, 1536, 4, 8, 6, false>),
                         dim3(grid_n), dim3(512), 0, s, p);
    }
  }
  return (int)hipGetLastError();
}

extern "C" int dsv41_fp8_b32_shared_mlp_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_fp8_b32::SharedMlpParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_fp8_b32::MMAX) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int nmt = (p.M + 15) / 16;
  if (nmt == 1) {
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_shared_gate_up_sk8_kernel<1>),
                       dim3(dsv41_fp8_b32::SH_I / 16, 8, 1), dim3(320), 0, s, p);
    hipLaunchKernelGGL(dsv41_fp8_b32::dsv41_fp8_b32_shared_swiglu_reduce_kernel,
                       dim3(p.M), dim3(160), 0, s, p);
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_shared_down_kernel<1>),
                       dim3(dsv41_fp8_b32::SH_H / 16, 1), dim3(320), 0, s, p);
  } else if (nmt == 2) {
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_shared_gate_up_sk8_kernel<2>),
                       dim3(dsv41_fp8_b32::SH_I / 16, 8, 1), dim3(320), 0, s, p);
    hipLaunchKernelGGL(dsv41_fp8_b32::dsv41_fp8_b32_shared_swiglu_reduce_kernel,
                       dim3(p.M), dim3(160), 0, s, p);
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_shared_down_kernel<2>),
                       dim3(dsv41_fp8_b32::SH_H / 16, 1), dim3(320), 0, s, p);
  } else {
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_shared_gate_up_sk8_kernel<3>),
                       dim3(dsv41_fp8_b32::SH_I / 16, 8, (nmt + 2) / 3), dim3(320), 0, s, p);
    hipLaunchKernelGGL(dsv41_fp8_b32::dsv41_fp8_b32_shared_swiglu_reduce_kernel,
                       dim3(p.M), dim3(160), 0, s, p);
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fp8_b32_shared_down_kernel<3>),
                       dim3(dsv41_fp8_b32::SH_H / 16, (nmt + 2) / 3), dim3(320), 0, s, p);
  }
  return (int)hipGetLastError();
}

extern "C" int dsv41_bf16_lm_head_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_fp8_b32::Bf16LmHeadParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_fp8_b32::MMAX || (p.N & 15) != 0 || (p.K & 63) != 0) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int nmt = (p.M + 15) / 16;
  if (p.w_pack_k128n != nullptr && nmt == 1 && (p.K & 127) == 0 && p.N >= 4096 && (p.N & 31) == 0) {
    const int gx = p.N / 32;
    if (p.out_fp32) {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_bf16_lm_head_k128n_kernel<2, true>),
                         dim3(gx), dim3(256), 0, s, p);
    } else {
      hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_bf16_lm_head_k128n_kernel<2, false>),
                         dim3(gx), dim3(256), 0, s, p);
    }
    return (int)hipGetLastError();
  }

#define LAUNCH_LMH(NMT_, NCOLS_, FP32_, GX_, GY_) \
  hipLaunchKernelGGL( \
      (dsv41_fp8_b32::dsv41_bf16_lm_head_kernel<NMT_, NCOLS_, FP32_>), \
      dim3(GX_, GY_), dim3(256), 0, s, p)

  if (p.N >= 4096 && (p.N & 63) == 0) {
    const int gx = p.N / 64;
    if (p.out_fp32) {
      if (nmt == 1)      { LAUNCH_LMH(1, 4, true, gx, 1); }
      else if (nmt == 2) { LAUNCH_LMH(2, 4, true, gx, 1); }
      else               { LAUNCH_LMH(3, 4, true, gx, (nmt + 2) / 3); }
    } else {
      if (nmt == 1)      { LAUNCH_LMH(1, 4, false, gx, 1); }
      else if (nmt == 2) { LAUNCH_LMH(2, 4, false, gx, 1); }
      else               { LAUNCH_LMH(3, 4, false, gx, (nmt + 2) / 3); }
    }
  } else {
    const int gx = p.N / 16;
    if (p.out_fp32) {
      if (nmt == 1)      { LAUNCH_LMH(1, 1, true, gx, 1); }
      else if (nmt == 2) { LAUNCH_LMH(2, 1, true, gx, 1); }
      else               { LAUNCH_LMH(3, 1, true, gx, (nmt + 2) / 3); }
    } else {
      if (nmt == 1)      { LAUNCH_LMH(1, 1, false, gx, 1); }
      else if (nmt == 2) { LAUNCH_LMH(2, 1, false, gx, 1); }
      else               { LAUNCH_LMH(3, 1, false, gx, (nmt + 2) / 3); }
    }
  }
#undef LAUNCH_LMH
  return (int)hipGetLastError();
}

extern "C" int dsv41_fast_argmax_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_fp8_b32::FastArgmaxParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_fp8_b32::MMAX || p.V <= 0 || p.n_splits <= 0 || p.n_splits > 64) {
    return -1;
  }
  hipStream_t s = (hipStream_t)stream;
  dim3 grid(p.n_splits, p.M);
  dim3 block(512);
  if (p.is_bf16) {
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fast_argmax_s1_kernel<true>), grid, block, 0, s, p);
  } else {
    hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_fast_argmax_s1_kernel<false>), grid, block, 0, s, p);
  }
  if (p.n_splits > 1) {
    hipLaunchKernelGGL(dsv41_fp8_b32::dsv41_fast_argmax_s2_kernel, dim3(p.M), dim3(64), 0, s, p);
  }
  return (int)hipGetLastError();
}

extern "C" int dsv41_bf16_lm_head_argmax_xgmi_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const dsv41_fp8_b32::LmHeadArgmaxXgmiParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_fp8_b32::LMH_ARGMAX_MAX_M || (p.N & 15) != 0 || p.N <= 0 || (p.K & 127) != 0 || p.K <= 0) {
    return -1;
  }
  if (p.norm_w != nullptr && p.x_norm_buf == nullptr) return -2;
  hipStream_t s = (hipStream_t)stream;
  const int nmt = (p.M + 15) / 16;
  const int n_tiles = ((p.N >> 4) + 3) >> 2;
  const bool has_norm = (p.norm_w != nullptr);
  const bool write_logits = (p.logits_out != nullptr);
  // Ultra-BW pre-swizzled K128N MFMA path (5.06 TB/s M=1, 68.6us M=6, 83.5us M=48; 0 spills!)
  if (p.w_pack_k128n != nullptr && !has_norm && p.best_u64 != nullptr && p.done_cnt != nullptr) {
    if (p.M == 1) {
      const int gdim = ((p.N >> 4) + 3) / 4;
      if (!write_logits) {
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_lmh_k128n_m1_xgmi_kernel<4, false, false>),
                           dim3(gdim), dim3(512), 0, s, p);
      } else if (p.out_fp32) {
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_lmh_k128n_m1_xgmi_kernel<4, true, true>),
                           dim3(gdim), dim3(512), 0, s, p);
      } else {
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_lmh_k128n_m1_xgmi_kernel<4, true, false>),
                           dim3(gdim), dim3(512), 0, s, p);
      }
      return (int)hipGetLastError();
    }
    if (p.split_part != nullptr && ((p.K >> 7) & 1) == 0) {
      if (nmt == 1) {
        const int bn = ((p.N >> 4) + 7) / 8;
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_lmh_k128n_sk2_s1_kernel<1, 8, 4>),
                           dim3(bn, 2), dim3(256), 0, s,
                           p.x, p.w_pack_k128n, p.split_part, p.M, p.N, p.K);
      } else if (nmt == 2) {
        const int bn = ((p.N >> 4) + 4) / 5;
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_lmh_k128n_sk2_s1_kernel<2, 5, 2, true>),
                           dim3(bn, 2), dim3(256), 0, s,
                           p.x, p.w_pack_k128n, p.split_part, p.M, p.N, p.K);
      } else {
        const int bn = ((p.N >> 4) + 6) / 7;
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_lmh_k128n_sk2_s1_kernel<3, 7, 2>),
                           dim3(bn, 2), dim3(256), 0, s,
                           p.x, p.w_pack_k128n, p.split_part, p.M, p.N, p.K);
      }
      int n_chunks = (304 + p.M - 1) / p.M;
      if (n_chunks < 6) n_chunks = 6;
      if (n_chunks > 32) n_chunks = 32;
      if (!write_logits) {
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_lmh_k128n_sk2_s2_xgmi_kernel<false, false>),
                           dim3(n_chunks, p.M), dim3(256), 0, s, p);
      } else if (p.out_fp32) {
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_lmh_k128n_sk2_s2_xgmi_kernel<true, true>),
                           dim3(n_chunks, p.M), dim3(256), 0, s, p);
      } else {
        hipLaunchKernelGGL((dsv41_fp8_b32::dsv41_lmh_k128n_sk2_s2_xgmi_kernel<true, false>),
                           dim3(n_chunks, p.M), dim3(256), 0, s, p);
      }
      return (int)hipGetLastError();
    }
  }
  if (p.M == 1 && !has_norm && !write_logits && p.K == 5120) {
    hipLaunchKernelGGL(
        dsv41_fp8_b32::dsv41_bf16_lm_head_argmax_m1_s1_kernel,
        dim3(dsv41_fp8_b32::LMH_ARGMAX_M1_GRID), dim3(256), 0, s,
        p.x, p.w, p.part_buf, p.N, p.vocab_start);
    hipLaunchKernelGGL(
        dsv41_fp8_b32::dsv41_bf16_lm_head_argmax_m1_s2_xgmi_kernel,
        dim3(1), dim3(256), 0, s, p, dsv41_fp8_b32::LMH_ARGMAX_M1_GRID);
    return (int)hipGetLastError();
  }
  //   SINGLE_TILE (vgpr <= 108, 16KB LDS, 256T): >= 2 WGs/CU = 608 co-resident WGs.
  //   MULTI_TILE NMT<=2 (vgpr <= 128, 16KB LDS, 256T): >= 2 WGs/CU = 608 co-resident WGs.
  //   MULTI_TILE NMT==3 (vgpr <= 166, 16KB LDS, 256T): 1 WG/CU = 304 co-resident WGs!
  const int max_co_res = (nmt >= 3) ? 304 : dsv41_fp8_b32::LMH_ARGMAX_MAX_GRID;
  const bool single_tile = (n_tiles <= dsv41_fp8_b32::LMH_ARGMAX_MAX_GRID) && (!has_norm || n_tiles >= p.M);
  const int gdim = single_tile ? n_tiles : min(max_co_res, max(n_tiles, has_norm ? p.M : 1));

#define LAUNCH_LMHA(NMT_, HN_, WL_, ST_) \
  hipLaunchKernelGGL( \
      (dsv41_fp8_b32::dsv41_bf16_lm_head_argmax_xgmi_kernel<NMT_, HN_, WL_, ST_>), \
      dim3(gdim), dim3(256), 0, s, p)

  if (single_tile) {
    if (!has_norm && !write_logits) {
      if (nmt == 1)      LAUNCH_LMHA(1, false, false, true);
      else if (nmt == 2) LAUNCH_LMHA(2, false, false, true);
      else               LAUNCH_LMHA(3, false, false, true);
    } else if (has_norm && !write_logits) {
      if (nmt == 1)      LAUNCH_LMHA(1, true,  false, true);
      else if (nmt == 2) LAUNCH_LMHA(2, true,  false, true);
      else               LAUNCH_LMHA(3, true,  false, true);
    } else if (!has_norm && write_logits) {
      if (nmt == 1)      LAUNCH_LMHA(1, false, true,  true);
      else if (nmt == 2) LAUNCH_LMHA(2, false, true,  true);
      else               LAUNCH_LMHA(3, false, true,  true);
    } else {
      if (nmt == 1)      LAUNCH_LMHA(1, true,  true,  true);
      else if (nmt == 2) LAUNCH_LMHA(2, true,  true,  true);
      else               LAUNCH_LMHA(3, true,  true,  true);
    }
  } else {
    if (!has_norm && !write_logits) {
      if (nmt == 1)      LAUNCH_LMHA(1, false, false, false);
      else if (nmt == 2) LAUNCH_LMHA(2, false, false, false);
      else               LAUNCH_LMHA(3, false, false, false);
    } else if (has_norm && !write_logits) {
      if (nmt == 1)      LAUNCH_LMHA(1, true,  false, false);
      else if (nmt == 2) LAUNCH_LMHA(2, true,  false, false);
      else               LAUNCH_LMHA(3, true,  false, false);
    } else if (!has_norm && write_logits) {
      if (nmt == 1)      LAUNCH_LMHA(1, false, true,  false);
      else if (nmt == 2) LAUNCH_LMHA(2, false, true,  false);
      else               LAUNCH_LMHA(3, false, true,  false);
    } else {
      if (nmt == 1)      LAUNCH_LMHA(1, true,  true,  false);
      else if (nmt == 2) LAUNCH_LMHA(2, true,  true,  false);
      else               LAUNCH_LMHA(3, true,  true,  false);
    }
  }
#undef LAUNCH_LMHA
  return (int)hipGetLastError();
}
