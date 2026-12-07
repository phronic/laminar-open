// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash Auxiliary Fused HIP Kernels for gfx942 (MI325X):
//   1. dsv41_embed_xgmi_hc_kernel               : VocabParallelEmbedding + owner-only 8-slot xGMI AR + HC-4x expand + optional RMSNorm
//   2. dsv41_dspark_commit_kv_3stage_kernel     : 1-launch 240-WG 3-stage FP8 block-32 wkv GEMM + kv_norm + RoPE + KVLayout.V4 store
//   3. dsv41_dspark_greedy_accept_from_ids_kernel : 1-WG fused greedy accept + cap + finalize + out_tokens + commit inject layout
//   4. dsv41_engram_gather_xgmi_kernel          : Fused MXFP4/FP8+UE8M0 Engram gather + token-major + 8-slot xGMI TP AR
//   5. dsv41_mhc_combine_rmsnorm_kernel         : Fused mHC stream combine/mean + RMSNorm
//   6. dsv41_engram_gate_xgmi_kernel            : Fused balanced no-self-IPC xGMI AR + Engram gate
//   7. dsv41_dspark_static_epilogue_kernel      : 1-WG fused static verify epilogue (accept + engram commit + future relay + deferred stage)
//   8. dsv41_dspark_sharded_accept_xgmi_kernel  : 1-launch persistent sharded rejection sampling + xGMI All-Gather + optional static epilogue
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#ifndef DSV41_AUX_STANDALONE
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_tp.cuh"
#endif
#include "megakernel_tile_guard.cuh"

#ifndef FURNACE_TILE_TP
#define FURNACE_TILE_TP 4
#endif

namespace dsv41_aux_fused {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "dsv41_aux_fused requires TP4 or TP8");

constexpr int H = 5120;
constexpr int HC_MULT = 4;
constexpr int MMAX_COMMIT = 48;
constexpr int MMAX_IPC = 64;
constexpr int MMAX_ACCEPT = 256;
constexpr int IPC_SLOTS = 8;
constexpr int IPC_SLOT_MASK = IPC_SLOTS - 1;

// Cache coherence aux flags on gfx942
enum { A_SC1 = 16, A_SYS = 17, A_W = 18 };

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

// ----------------------------------------------------------------------------
// 8-slot xGMI IPC ring layout (Embed + Engram share one IPC buffer at distinct offsets)
// ----------------------------------------------------------------------------
constexpr int EMB_PAYLOAD_BYTES = MMAX_IPC * H * 2;          // 64 * 5120 * 2 = 655,360 B
constexpr int EMB_FLAG_OFF      = EMB_PAYLOAD_BYTES;
constexpr int EMB_FLAG_BYTES    = MMAX_IPC * 64;             // 4,096 B (1 cache line per row)
constexpr int EMB_PEER_STRIDE   = EMB_PAYLOAD_BYTES + EMB_FLAG_BYTES;
constexpr int EMB_SLOT_BYTES    = TP * EMB_PEER_STRIDE;
constexpr size_t EMB_IPC_BYTES  = (size_t)IPC_SLOTS * (size_t)EMB_SLOT_BYTES;

constexpr int ENG_MAX_WGS       = 256;                       // covers M<=64 x HC_MULT=4
constexpr int ENG_PAYLOAD_BYTES = 5 * 512 * 1024;            // 2.5 MiB (covers M<=48 x 5*5120*2 = 2.4 MiB)
constexpr int ENG_FLAG_OFF      = ENG_PAYLOAD_BYTES;
constexpr int ENG_FLAG_BYTES    = ENG_MAX_WGS * 64;          // 16,384 B (1 cache line per WG)
constexpr int ENG_PEER_STRIDE   = ENG_PAYLOAD_BYTES + ENG_FLAG_BYTES;
constexpr int ENG_SLOT_BYTES    = TP * ENG_PEER_STRIDE;
constexpr size_t ENG_IPC_OFF    = EMB_IPC_BYTES;
constexpr size_t ENG_IPC_BYTES  = (size_t)IPC_SLOTS * (size_t)ENG_SLOT_BYTES;

constexpr int SACC_MAX_BS       = 16;
constexpr int SACC_MAX_SLOTS    = 9;                         // gamma <= 8 -> slots <= 9
constexpr int SACC_MAX_ROWS     = SACC_MAX_BS * SACC_MAX_SLOTS; // 144
constexpr int SACC_GRID_WGS     = 256;
constexpr int SACC_BLOCK_THREADS = 256;
constexpr int SACC_NUM_WAVES    = 4;
constexpr int SACC_MAX_PARTS    = 256;                       // covers up to 256 WGs
// Phase 1 IPC payload: [SACC_MAX_ROWS, 6] float = 144 * 24 = 3456 B -> pad to 3584 B (64B aligned)
constexpr int SACC_P1_BYTES     = 3584;
constexpr int SACC_P1_FLAG_OFF  = SACC_P1_BYTES;             // 64 B flag cacheline
// Phase 2 IPC payload: [SACC_MAX_BS] uint64_t = 128 B -> aligned at 3648 B
constexpr int SACC_P2_OFF       = SACC_P1_FLAG_OFF + 64;     // 3648
constexpr int SACC_P2_BYTES     = 128;                       // 16 * 8 B
constexpr int SACC_P2_FLAG_OFF  = SACC_P2_OFF + SACC_P2_BYTES; // 3776
constexpr int SACC_PEER_STRIDE  = SACC_P2_FLAG_OFF + 64;     // 3840 B (multiple of 64)
constexpr int SACC_SLOT_BYTES   = TP * SACC_PEER_STRIDE;
constexpr size_t SACC_IPC_OFF   = ENG_IPC_OFF + ENG_IPC_BYTES;
constexpr size_t SACC_IPC_BYTES = (size_t)IPC_SLOTS * (size_t)SACC_SLOT_BYTES;

// Local scratch layouts for Kernel 8 (double-buffered by epoch & 1):
// Partials: [2, SACC_GRID_WGS, 4] f32 for Phase 1 stats, and [2, SACC_MAX_BS, SACC_GRID_WGS, 2] u32 for Phase 3 winners
// Flags:    [2, SACC_FLG_STRIDE] u32
constexpr int SACC_FLG_WG1_DONE  = 0;                        // [0..255] Phase-1 WG done flags (== ep)
constexpr int SACC_FLG_WG3_DONE  = 256;                      // [256..511] Phase-3 WG done flags (== ep)
constexpr int SACC_FLG_RDY_BASE  = 512;                      // 8 XCD-striped ready flags at +k*16 (128 u32)
constexpr int SACC_FLG_BCAST_OFF = 640;                      // [16] accepted + [16*4] f32(t_m,t_s,d_m,d_s) = 80 u32
constexpr int SACC_FLG_STRIDE    = 768;
constexpr int SACC_FLG_TOTAL_U32 = 2 * SACC_FLG_STRIDE;
// Scratch buffer (uint32):
//   Region A (Phase 1 stats partials): [2][SACC_MAX_ROWS][SACC_GRID_WGS][4] -> too large?
//   Wait: each WG only handles a fixed subset of rows! Better: assign each WG a contiguous chunk
//   of one or more rows, OR store [2][SACC_GRID_WGS][4] when n_chunks >= 1 per row!
//   Wait: for bs=16, slots=9 -> 144 rows; 256 WGs -> if we do 1 chunk/row when rows > 128,
//   each WG does at most 1 (r, chunk) pair! Wait: if rows=144 and grid=256, floor(256/144)=1 chunk/row,
//   only 144 WGs active! And for rows<=128, n_chunks = min(32, 256 / rows), so total tasks = rows * n_chunks <= 256!
//   Then EVERY task t in [0..rows*n_chunks-1] is owned by WG t (1:1!), so Phase 1 partial is simply
//   [2][SACC_GRID_WGS][4] f32 = 2 * 256 * 4 = 2048 u32!! Tiny (8 KB, 100% L2-resident)!
//   Region B (Phase 3 winner partials): [2][SACC_MAX_BS][SACC_GRID_WGS][2] u32 = 2 * 16 * 256 * 2 = 16384 u32 (64 KB)!
constexpr int SACC_P1_PART_U32   = SACC_GRID_WGS * 4;        // 1024 u32 per parity
constexpr int SACC_P3_PART_U32   = SACC_MAX_BS * SACC_GRID_WGS * 2; // 8192 u32 per parity
constexpr int SACC_SCRATCH_PAR   = SACC_P1_PART_U32 + SACC_P3_PART_U32; // 9216 u32 per parity
constexpr int SACC_SCRATCH_U32   = 2 * SACC_SCRATCH_PAR;     // 18432 u32 (72 KB total)

constexpr size_t TOTAL_IPC_BYTES = EMB_IPC_BYTES + ENG_IPC_BYTES + SACC_IPC_BYTES;

// ----------------------------------------------------------------------------
// DSpark 3-stage Commit KV persistent bank layout
// ----------------------------------------------------------------------------
constexpr int CKV_STAGES       = 3;
constexpr int CKV_N_TILES      = 16;                         // 512 / 32
constexpr int CKV_SK           = 5;                          // 40 K128 chunks / 5 = 8 chunks/split = 1/wave
constexpr int CKV_STAGE_WGS    = CKV_N_TILES * CKV_SK;       // 80 WGs per stage
constexpr int CKV_TOTAL_WGS    = CKV_STAGES * CKV_STAGE_WGS; // 240 WGs total
constexpr int CKV_OFF_DONE     = 0;                          // [0..239] Phase-1 done flags (epoch equality)
constexpr int CKV_OFF_ALL_DONE = 256;                        // atomic counter for all 240 WGs
constexpr int CKV_OFF_OBANK_RDY = 257;                       // flag: obank zeroed for current epoch
constexpr int CKV_BANK_STRIDE  = 320;
constexpr int CKV_BANK_U32     = 2 * CKV_BANK_STRIDE;
constexpr size_t CKV_PARTIAL_F32 = (size_t)CKV_STAGES * CKV_SK * MMAX_COMMIT * 512;

// ----------------------------------------------------------------------------
// Low-level gfx942 helpers
// ----------------------------------------------------------------------------
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}

#define BLD(r, off, aux)     __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD2(r, off, aux)    __builtin_amdgcn_raw_buffer_load_b64((r), (off), 0, (aux))
#define BLD1(r, off, aux)    __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))
#define BST1(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b32((v), (r), (off), 0, (aux))
#define BST4(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b128((v), (r), (off), 0, (aux))

__device__ __forceinline__ void bar() {
  asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory");
}
__device__ __forceinline__ void inv_l1() {
  asm volatile("buffer_inv sc0" ::: "memory");
}

__device__ __forceinline__ float bf2f(uint32_t h) {
  return __uint_as_float(h << 16);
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

__device__ __forceinline__ float wave_sum64(float v) {
  v += __shfl_xor(v, 1);
  v += __shfl_xor(v, 2);
  v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8);
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
}

__device__ __attribute__((noinline, cold)) void trip_ctl(unsigned* ctl, unsigned line) {
  if (ctl) atomicAdd(ctl + 63, 1u);
  tile_guard::trip(tile_guard::XGPU, line);
}

// ============================================================================
// Parameter structs
// ============================================================================

struct EmbedXgmiHcParams {
  uint8_t* ipc[TP];            // peer IPC buffers (embed uses offset 0)
  const void* input_ids;       // [M] int64 or int32
  const uint16_t* weight;      // [local_vocab, H] bf16
  const uint16_t* norm_w;      // optional [H] bf16 (nullptr to skip RMSNorm)
  uint16_t* res_out;           // [M, 4, H] bf16 (HC-4x expanded; nullptr to skip)
  uint16_t* norm_out;          // optional [M, H] bf16 (RMSNorm output; nullptr to skip)
  uint16_t* embed_out;         // optional [M, H] bf16 (unexpanded embed; nullptr to skip)
  unsigned* ctl;               // [64]: ctl[0]=epoch (init 1), ctl[1]=done_cnt, ctl[63]=trips
  int M;
  int hidden_size;             // 5120
  int org_vocab_start;
  int org_vocab_end;
  int num_org_vocab_padding;
  int added_vocab_start;
  int added_vocab_end;
  int ids_i64;                 // 1 if int64, 0 if int32
  int rank;
  int tp;
  int skip_ar;
  float eps;
};

struct DsparkCommitKv3StageParams {
  const uint16_t* main_x;      // [M, 5120] bf16
  const uint8_t* w_pack[3];    // each [32, 40, 2048] fp8 e4m3fnuz packed
  const float* s_pack[3];      // each [16, 160] fp32 block-32 scales
  const uint16_t* kv_norm_w[3];// each [512] bf16
  uint8_t* kv_cache[3];        // each [num_pages, page_stride] uint8 (KVLayout.V4)
  const float* freqs_real;     // [max_pos, 64] fp32 (cos, sin interleaved)
  const void* positions;       // [M] int64 or int32
  const int32_t* swa_loc;      // [M] int32 (< 0 skips KV write)
  float* partial;              // [3, 5, MMAX_COMMIT, 512] fp32 scratch
  unsigned* ctl;               // [64]: ctl[0]=epoch (init 1), ctl[63]=trips
  unsigned* bank;              // [2 * CKV_BANK_STRIDE] uint32 double-buffered
  int page_size;
  int page_stride;
  int M;                       // 1..48
  int pos_i64;                 // 1 if int64, 0 if int32
  float eps;
};

struct DsparkStoreKv3StageParams {
  const uint16_t* kv_in[3];    // each [M, 512] bf16
  const uint16_t* kv_norm_w[3];// each [512] bf16
  uint8_t* kv_cache[3];        // each [num_pages, page_stride] uint8 (KVLayout.V4)
  const float* freqs_real;     // [max_pos, 64] fp32 (cos, sin interleaved)
  const void* positions;       // [M] int64 or int32
  const int32_t* swa_loc;      // [M] int32 (< 0 skips KV write)
  int page_size;
  int page_stride;
  int M;                       // 1..256
  int pos_i64;                 // 1 if int64, 0 if int32
  float eps;
};

struct DsparkGreedyAcceptParams {
  const int64_t* argmax_ids;       // [bs * stride] or compact [sum(verify_lens)] int64
  const void* candidates;          // [bs * stride] or compact [sum(verify_lens)] int64/int32
  const void* draft_tokens;        // optional [bs * gamma] int64/int32 (nullptr -> candidates[:, 1:])
  const void* seq_lens;            // [bs] int32 or int64
  const void* verify_lens;         // optional [bs] int32 or int64
  const void* req_pool_indices;    // optional [bs] int32 or int64 (for inject layout)
  const void* block_pos_offsets;   // optional [stride] int32 or int64 (nullptr -> 0..stride-1)
  const int32_t* inject_gate;      // optional [1] int32 (nullptr -> 1)
  const void* sim_correct_len;     // optional [1] int32 or int64 (simulated override)
  const void* req_to_token;        // optional [max_reqs, rt_stride] int32/int64 (paged mode)
  const int32_t* full_to_swa_map;  // optional [max_tokens] int32 (paged mode)
  int32_t* correct_len_out;        // [bs] int32
  int64_t* bonus_out;              // [bs] int64
  int32_t* cap_trim_lens_out;      // [bs] int32
  int32_t* commit_lens_out;        // [bs] int32
  void* new_seq_lens_out;          // [bs] same dtype as seq_lens
  int64_t* out_tokens_out;         // [bs, stride] int64
  int32_t* block_accept_lens_out;  // optional [bs] int32 (= commit_lens + cap_trim_lens)
  int32_t* gated_commit_lens_out;  // optional [bs] int32 (= min(commit_lens, verify_lens) * gate)
  int32_t* inject_swa_loc_out;     // optional [bs * stride] int32
  int64_t* inject_positions_out;   // optional [bs * stride] int64
  int bs;
  int gamma;
  int stride;                      // verify_num_draft_tokens (typically gamma + 1)
  int ring_stride;                 // > 0 for ring mode, 0 for paged mode
  int rt_stride;                   // req_to_token.stride(0) (paged mode)
  int compact_inputs;              // 1 if argmax_ids & candidates are compact by verify_lens
  int apply_cutoff;                // 1 to apply CapCorrectLen using verify_lens
  int cand_i64;
  int draft_i64;
  int seq_i64;
  int verify_i64;
  int req_pool_i64;
  int pos_off_i64;
  int sim_i64;
  int rt_i64;
};

struct DsparkStaticEpilogueParams {
  const void* candidates;          // [bs, stride] int32 or int64
  const void* target_predict;      // [bs * stride] int32 or int64
  const void* seq_lens;            // [bs] int32 or int64
  const void* verify_lens;         // [bs] int32 or int64
  const int32_t* gate;             // [1] int32
  const void* sim_correct_len;     // optional [1] int32 or int64 (nullptr if unused)
  const void* req_pool_indices;    // optional [bs] int32 or int64 (needed for engram / relay / stage_state_slot)
  void* correct_len_out;           // [bs] int32 or int64
  int64_t* bonus_out;              // [bs] int64
  int32_t* cap_trim_lens_out;      // [bs] int32
  int32_t* commit_lens_out;        // [bs] int32
  void* new_seq_lens_out;          // [bs] int32 or int64
  int64_t* out_tokens_out;         // [bs, stride] int64
  int32_t* gated_commit_lens_out;  // optional [bs] int32
  void* engram_history;            // optional [num_slots, engram_width] int32 or int64
  void* relay_new_seq_lens;        // optional [req_pool_size] int32 or int64
  int64_t* relay_output_tokens;    // optional [req_pool_size] int64
  const void* stage_cache_loc_src; // optional [bs * stride] int32 or int64
  int64_t* stage_cache_loc_dst;    // optional [max_rows] int64
  const void* stage_positions_src; // optional [bs * stride] int32 or int64
  int64_t* stage_positions_dst;    // optional [max_rows] int64
  int32_t* stage_commit_lens_dst;  // optional [stage_max_bs] int32
  int64_t* stage_state_slot_dst;   // optional [max_rows] int64
  int bs;
  int stride;                      // gamma + 1
  int cand_stride;                 // candidates.stride(0)
  int out_tokens_stride;           // out_tokens_out.stride(0)
  int engram_history_stride;       // engram_history.stride(0)
  int engram_history_width;        // engram_history.shape(1)
  int stage_max_bs;                // stage_commit_lens_dst.shape(0)
  int cand_i64;
  int target_i64;
  int seq_i64;
  int verify_i64;
  int sim_i64;
  int req_pool_i64;
  int correct_out_i64;
  int new_seq_out_i64;
  int engram_i64;
  int relay_seq_i64;
  int stage_loc_i64;
  int stage_pos_i64;
};

struct EngramGatherXgmiParams {
  uint8_t* ipc[TP];            // peer IPC buffers (engram uses offset ENG_IPC_OFF)
  const uint8_t* weight;       // [rows, dim//2] uint8 (mxfp4) or [rows, dim] uint8 (fp8 e4m3fn)
  const uint8_t* scale;        // [rows, dim//block_size] uint8 (ue8m0)
  const void* ids;             // [M, n_cols] (ids_head_major=0) or [n_cols, M] (ids_head_major=1)
  uint16_t* out;               // [M, n_cols, dim] bf16 (always token-major!)
  unsigned* ctl;               // [64]: ctl[0]=epoch (init 1), ctl[1]=done_cnt, ctl[63]=trips
  int64_t row_lo;
  int64_t row_hi;
  int M;
  int n_cols;
  int dim;                     // multiple of 8, multiple of block_size
  int block_size;              // typically 32
  int mxfp4;                   // 1: MXFP4 E2M1, 0: OCP FP8 E4M3FN
  int ids_i64;                 // 1: int64, 0: int32
  int ids_head_major;          // 0: ids[tok, col], 1: ids[col, tok]
  int rank;
  int tp;
  int skip_ar;
  int col_offset;              // starting column in ids when ids_head_major == 0
  int ids_row_stride;          // row stride in ids when ids_head_major == 0 (0 -> n_cols)
};

struct MhcCombineRmsnormParams {
  const uint16_t* residual;    // [M, 4, H] bf16
  const float* pre;            // optional [M, 4] fp32 (nullptr -> uniform 0.25 mean)
  const uint16_t* norm_w;      // optional [H] bf16 (nullptr -> combine only)
  uint16_t* norm_out;          // [M, H] bf16
  uint16_t* combined_out;      // optional [M, H] bf16
  int M;
  int H_dim;                   // multiple of 8 (5120)
  float eps;
};

struct EngramGateXgmiParams {
  uint8_t* ipc[TP];            // peer IPC buffers (uses offset ENG_IPC_OFF)
  const uint16_t* x;           // [M, 4, H] bf16 residual
  const uint16_t* kv;          // [M, 5 * H] bf16 (full if skip_ar, else TP-partial)
  const void* q_weight;        // [4, H] bf16 or fp32
  const void* k_weight;        // [4, H] bf16 or fp32
  const void* input_ids;       // optional [M] int64 or int32 (nullptr to skip image check)
  uint16_t* out;               // [M, 4, H] bf16
  unsigned* ctl;               // [64]: ctl[0]=epoch (init 1), ctl[1]=done_cnt, ctl[63]=trips
  int64_t image_token_id;
  int M;
  int H_dim;                   // 5120
  int qw_fp32;                 // 1 if q_weight is fp32, 0 if bf16
  int kw_fp32;                 // 1 if k_weight is fp32, 0 if bf16
  int ids_i64;                 // 1 if input_ids is int64, 0 if int32
  int rank;
  int tp;
  int skip_ar;
  float eps;
  float clamp_value;
};
struct DsparkShardedAcceptXgmiParams {
  uint8_t* ipc[TP];                // peer IPC buffers (uses offset SACC_IPC_OFF)
  const void* target_logits;       // [bs * slots, target_stride] BF16 or FP32
  const float* draft_logits;       // [bs, gamma, padded] FP32
  const void* candidates;          // [bs, slots] int32 or int64
  const float* temperatures;       // [bs] FP32
  const int64_t* offset_ptr;       // [1] int64 Philox offset
  const void* verify_lens;         // optional [bs] int32 or int64 (for cutoff & epilogue)
  // Core outputs (always written)
  void* correct_len_out;           // [bs] int32 or int64
  int64_t* bonus_out;              // [bs] int64
  int32_t* cap_trim_lens_out;      // [bs] int32
  // Optional fused static epilogue inputs/outputs (active when commit_lens_out != nullptr)
  const void* seq_lens;            // optional [bs] int32 or int64
  const int32_t* gate;             // optional [1] int32 (nullptr -> 1)
  const void* req_pool_indices;    // optional [bs] int32 or int64
  int32_t* commit_lens_out;        // optional [bs] int32 (triggers fused epilogue!)
  void* new_seq_lens_out;          // optional [bs] int32 or int64
  int64_t* out_tokens_out;         // optional [bs, slots] int64
  int32_t* block_accept_lens_out;  // optional [bs] int32 (= commit_lens + cap_trim_lens)
  int32_t* gated_commit_lens_out;  // optional [bs] int32
  void* engram_history;            // optional [num_slots, engram_width] int32 or int64
  void* relay_new_seq_lens;        // optional [req_pool_size] int32 or int64
  int64_t* relay_output_tokens;    // optional [req_pool_size] int64
  const void* stage_cache_loc_src; // optional [bs * slots] int32 or int64
  int64_t* stage_cache_loc_dst;    // optional [max_rows] int64
  const void* stage_positions_src; // optional [bs * slots] int32 or int64
  int64_t* stage_positions_dst;    // optional [max_rows] int64
  int32_t* stage_commit_lens_dst;  // optional [stage_max_bs] int32
  int64_t* stage_state_slot_dst;   // optional [max_rows] int64
  // Workspace buffers
  uint32_t* scratch;               // [SACC_SCRATCH_U32] uint32
  unsigned* flags;                 // [SACC_FLG_TOTAL_U32] uint32
  unsigned* ctl;                   // [64]: ctl[0]=epoch (init 1), ctl[63]=trips
  // Scalars
  uint64_t philox_key;
  int64_t target_stride;
  int64_t target_off;
  int bs;
  int slots;                       // gamma + 1 (<= 9)
  int gamma;                       // <= 8
  int vocab_start;                 // multiple of 4
  int width;                       // local valid vocab width
  int padded;                      // draft_logits last dim
  int cand_stride;                 // candidates.stride(0)
  int out_tokens_stride;           // out_tokens_out.stride(0)
  int engram_history_stride;
  int engram_history_width;
  int stage_max_bs;
  int rank;
  int tp;
  int skip_ar;
  int target_fp32;                 // 1 if target_logits is fp32, 0 if bf16
  int has_cutoff;                  // 1 to cap accepted length using verify_lens
  int cand_i64;
  int seq_i64;
  int verify_i64;
  int req_pool_i64;
  int correct_out_i64;
  int new_seq_out_i64;
  int engram_i64;
  int relay_seq_i64;
  int stage_loc_i64;
  int stage_pos_i64;
};

// ============================================================================
// Kernel 1: Fused VocabParallelEmbedding + 8-slot xGMI AR + HC-4x Expand + RMSNorm
// Grid: (M,), Block: 640 (10 waves, 8 BF16 elements per thread for H=5120)
// ============================================================================

__global__ void __launch_bounds__(640, 1)
dsv41_embed_xgmi_hc_kernel(EmbedXgmiHcParams p) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int col = tid * 8;
  const int H_dim = p.hidden_size;

  const int64_t tok = p.ids_i64
      ? reinterpret_cast<const int64_t*>(p.input_ids)[m]
      : (int64_t)reinterpret_cast<const int32_t*>(p.input_ids)[m];

  const bool in_org = (tok >= (int64_t)p.org_vocab_start) && (tok < (int64_t)p.org_vocab_end);
  const bool in_add = (tok >= (int64_t)p.added_vocab_start) && (tok < (int64_t)p.added_vocab_end);
  const bool owned = in_org || in_add;

  v4i val = {0, 0, 0, 0};
  if (owned && col < H_dim) {
    int64_t local_idx;
    if (in_org) {
      local_idx = tok - (int64_t)p.org_vocab_start;
    } else {
      const int64_t added_offset = (int64_t)p.added_vocab_start
          - (int64_t)(p.org_vocab_end - p.org_vocab_start)
          - (int64_t)p.num_org_vocab_padding;
      local_idx = tok - added_offset;
    }
    val = *reinterpret_cast<const v4i*>(p.weight + (size_t)local_idx * (size_t)H_dim + col);
  }

  __shared__ unsigned s_ep;
  __shared__ int s_owner_rank;
  const bool do_ar = (p.skip_ar == 0 && p.tp > 1);
  unsigned ep = 0u;
  if (do_ar) {
    if (tid == 0) {
      s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      s_owner_rank = -1;
    }
    bar();
    ep = s_ep;
    const int slot = (int)(ep & (unsigned)IPC_SLOT_MASK);

    // Owner-only xGMI push: VocabParallelEmbedding shards vocab disjointly across ranks,
    // so at most 1 rank owns token m. Only the owner pushes 10 KB payload to remote peers
    // (skipping self-IPC write completely!); non-owners send only a 4-byte flag.
    if (owned && col < H_dim) {
      const int off = slot * EMB_SLOT_BYTES + p.rank * EMB_PEER_STRIDE + (m * H_dim + col) * 2;
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp && peer != p.rank) {
          BST4(val, rsrc(p.ipc[peer]), off, A_SYS);
        }
      }
    }
    if (owned) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
    bar();

    const unsigned ep31 = ep & 0x7fffffffu;
    const unsigned flag_val = (ep31 << 1) | (owned ? 1u : 0u);
    if (tid == 0) {
      const int foff = slot * EMB_SLOT_BYTES + p.rank * EMB_PEER_STRIDE + EMB_FLAG_OFF + m * 64;
#pragma nounroll
      for (int peer = 0; peer < p.tp; peer++) {
        if (peer != p.rank) {
          BST1((int)flag_val, rsrc(p.ipc[peer]), foff, A_SYS);
        }
      }
    }
    if (!owned) {
      if (tid < p.tp && tid != p.rank) {
        const auto r_loc = rsrc(p.ipc[p.rank]);
        const int foff = slot * EMB_SLOT_BYTES + tid * EMB_PEER_STRIDE + EMB_FLAG_OFF + m * 64;
        unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
        for (int spin = 0; (f >> 1) != ep31; spin++) {
          if (spin > (1 << 26)) {
            trip_ctl(p.ctl, __LINE__);
            break;
          }
          if (spin >= 64) __builtin_amdgcn_s_sleep(2);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_loc, foff, A_SYS);
        }
        if ((f & 1u) != 0u) {
          s_owner_rank = tid;
        }
      }
      bar();
      inv_l1();

      const int owner = s_owner_rank;
      if (owner >= 0 && col < H_dim) {
        const auto r_loc = rsrc(p.ipc[p.rank]);
        const int off = slot * EMB_SLOT_BYTES + owner * EMB_PEER_STRIDE + (m * H_dim + col) * 2;
        val = BLD(r_loc, off, A_SYS);
      }
    }
  }

  if (col < H_dim) {
    if (p.res_out != nullptr) {
      uint16_t* rbase = p.res_out + (size_t)m * (size_t)(HC_MULT * H_dim) + col;
#pragma unroll
      for (int hc = 0; hc < HC_MULT; hc++) {
        *reinterpret_cast<v4i*>(rbase + (size_t)hc * H_dim) = val;
      }
    }
    if (p.embed_out != nullptr) {
      *reinterpret_cast<v4i*>(p.embed_out + (size_t)m * H_dim + col) = val;
    }
  }

  if (p.norm_w != nullptr && p.norm_out != nullptr) {
    __shared__ float s_wsum[10];
    __shared__ float s_inv;
    float xv[8];
    float ss = 0.f;
    if (col < H_dim) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t u = (uint32_t)val[i];
        xv[i * 2 + 0] = bf2f(u & 0xFFFFu);
        xv[i * 2 + 1] = bf2f(u >> 16);
        ss += xv[i * 2 + 0] * xv[i * 2 + 0] + xv[i * 2 + 1] * xv[i * 2 + 1];
      }
    }
    ss = wave_sum64(ss);
    if ((tid & 63) == 0) s_wsum[wave] = ss;
    bar();
    if (tid == 0) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 10; w++) tot += s_wsum[w];
      s_inv = rsqrtf(tot / (float)H_dim + p.eps);
    }
    bar();
    if (col < H_dim) {
      const float inv = s_inv;
      const v4i w_raw = *reinterpret_cast<const v4i*>(p.norm_w + col);
      v4i ov;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t wu = (uint32_t)w_raw[i];
        const float y0 = xv[i * 2 + 0] * inv * bf2f(wu & 0xFFFFu);
        const float y1 = xv[i * 2 + 1] * inv * bf2f(wu >> 16);
        ov[i] = (int)f2bf2(y0, y1);
      }
      *reinterpret_cast<v4i*>(p.norm_out + (size_t)m * H_dim + col) = ov;
    }
  }

  if (do_ar) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      if (atomicAdd(p.ctl + 1, 1u) + 1u == (unsigned)p.M) {
        __hip_atomic_store(p.ctl + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1);
      }
    }
  }
}

// ============================================================================
// Kernel 2: 1-Launch 240-WG 3-Stage DSpark Commit KV (3x wkv FP8 b32 + 3x kv_norm/RoPE/KVLayout.V4)
// Grid: (240,), Block: 512 (8 waves). NMT in {1, 2, 3} for M <= 16, 32, 48.
// ============================================================================

template <int NMT>
__global__ void __launch_bounds__(512, 2)
dsv41_dspark_commit_kv_3stage_kernel(DsparkCommitKv3StageParams p) {
  constexpr int NCH_K = 40;      // 5120 / 128
  constexpr int CH_PER_SK = 8;   // 40 / 5 = 8 K128 chunks per split = 1 chunk per wave

  const int b = blockIdx.x;      // 0..239
  const int tid = threadIdx.x;   // 0..511
  const int wave = tid >> 6;     // 0..7
  const int lane = tid & 63;     // 0..63
  const int kg = lane >> 4;      // 0..3
  const int c  = lane & 15;      // 0..15

  __shared__ unsigned s_ep;
  if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  bar();
  const unsigned ep = s_ep;
  const int par = (int)(ep & 1u);
  unsigned* const bank  = p.bank + par * CKV_BANK_STRIDE;
  const auto r_bank = rsrc(bank);
  const int st  = b / CKV_STAGE_WGS;               // 0, 1, 2
  const int rem = b - st * CKV_STAGE_WGS;          // 0..79
  const int n32 = rem / CKV_SK;                    // 0..15
  const int sk  = rem - n32 * CKV_SK;              // 0..4
  const int n16_0 = n32 * 2;

  __shared__ float red[8][16][32];

  // Phase 1: 3-stage parallel FP8 block-32 wkv GEMM (1 pass per wave!)
  {
    const auto r_w0 = rsrc(p.w_pack[st] + (size_t)n16_0 * NCH_K * 2048);
    const auto r_w1 = rsrc(p.w_pack[st] + (size_t)(n16_0 + 1) * NCH_K * 2048);
    const auto r_s  = rsrc(p.s_pack[st] + (size_t)n32 * (NCH_K * 4));
    const auto r_x  = rsrc(p.main_x);

    const int kb = sk * CH_PER_SK + wave;
    const int woff = kb * 2048 + lane * 16;
    const v4i wa0 = BLD(r_w0, woff + 0, 2);
    const v4i wa1 = BLD(r_w0, woff + 1024, 2);
    const v4i wb0 = BLD(r_w1, woff + 0, 2);
    const v4i wb1 = BLD(r_w1, woff + 1024, 2);
    const v4f ws  = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));

    v4i x0_arr[NMT], x1_arr[NMT], x2_arr[NMT], x3_arr[NMT];
    v4f acc0[NMT], acc1[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int row_c = t * 16 + c;
      const int rc = (row_c < p.M) ? row_c : 0;
      const int xk = (rc * H + kg * 8) * 2 + kb * 256;
      x0_arr[t] = BLD(r_x, xk + 0, 0);
      x1_arr[t] = BLD(r_x, xk + 64, 0);
      x2_arr[t] = BLD(r_x, xk + 128, 0);
      x3_arr[t] = BLD(r_x, xk + 192, 0);
      acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }

    // Unpack & MFMA in 4 compact scopes to keep VGPRs low (0 spills!)
    {
      const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
      const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        v4f p0 = mfma_bf16(s01(x0_arr[t]), a0, (v4f){0.f, 0.f, 0.f, 0.f});
        p0 = mfma_bf16(s23(x0_arr[t]), a1, p0);
        v4f p1 = mfma_bf16(s01(x1_arr[t]), a2, (v4f){0.f, 0.f, 0.f, 0.f});
        p1 = mfma_bf16(s23(x1_arr[t]), a3, p1);
        acc0[t] += p0 * ws[0] + p1 * ws[1];
      }
    }
    {
      const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
      const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        v4f q0 = mfma_bf16(s01(x0_arr[t]), b0, (v4f){0.f, 0.f, 0.f, 0.f});
        q0 = mfma_bf16(s23(x0_arr[t]), b1, q0);
        v4f q1 = mfma_bf16(s01(x1_arr[t]), b2, (v4f){0.f, 0.f, 0.f, 0.f});
        q1 = mfma_bf16(s23(x1_arr[t]), b3, q1);
        acc1[t] += q0 * ws[0] + q1 * ws[1];
      }
    }
    {
      const v4s a4 = unpack_fp8x4_bf16(wa1.x), a5 = unpack_fp8x4_bf16(wa1.y);
      const v4s a6 = unpack_fp8x4_bf16(wa1.z), a7 = unpack_fp8x4_bf16(wa1.w);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        v4f p2 = mfma_bf16(s01(x2_arr[t]), a4, (v4f){0.f, 0.f, 0.f, 0.f});
        p2 = mfma_bf16(s23(x2_arr[t]), a5, p2);
        v4f p3 = mfma_bf16(s01(x3_arr[t]), a6, (v4f){0.f, 0.f, 0.f, 0.f});
        p3 = mfma_bf16(s23(x3_arr[t]), a7, p3);
        acc0[t] += p2 * ws[2] + p3 * ws[3];
      }
    }
    {
      const v4s b4 = unpack_fp8x4_bf16(wb1.x), b5 = unpack_fp8x4_bf16(wb1.y);
      const v4s b6 = unpack_fp8x4_bf16(wb1.z), b7 = unpack_fp8x4_bf16(wb1.w);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        v4f q2 = mfma_bf16(s01(x2_arr[t]), b4, (v4f){0.f, 0.f, 0.f, 0.f});
        q2 = mfma_bf16(s23(x2_arr[t]), b5, q2);
        v4f q3 = mfma_bf16(s01(x3_arr[t]), b6, (v4f){0.f, 0.f, 0.f, 0.f});
        q3 = mfma_bf16(s23(x3_arr[t]), b7, q3);
        acc1[t] += q2 * ws[2] + q3 * ws[3];
      }
    }

    const auto r_part = rsrc(p.partial);
    const size_t st_base = (size_t)st * (size_t)(CKV_SK * p.M * 512);
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        red[wave][kg * 4 + r][c]      = acc0[t][r];
        red[wave][kg * 4 + r][16 + c] = acc1[t][r];
      }
      bar();
      if (tid < 128) {
        const int row = tid >> 3;
        const int q   = tid & 7;
        const int m   = t * 16 + row;
        if (m < p.M) {
          v4f outv;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) s += red[w][row][q * 4 + i];
            outv[i] = s;
          }
          const uint32_t off = (uint32_t)((st_base + ((size_t)sk * p.M + m) * 512 + n16_0 * 16 + q * 4) * 4);
          BST4(__builtin_bit_cast(v4i, outv), r_part, off, A_SC1);
        }
      }
      if (t + 1 < NMT) bar();
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      BST1((int)ep, r_bank, (CKV_OFF_DONE + b) * 4, A_SC1);
    }
  }

  // Phase 2: 3 * M WGs (rem < p.M in each stage) reduce SK=5 partials + kv_norm + RoPE + KVLayout.V4 store
  if (rem < p.M) {
    if (tid < CKV_STAGE_WGS) {
      const int foff = (CKV_OFF_DONE + st * CKV_STAGE_WGS + tid) * 4;
      unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) {
          trip_ctl(p.ctl, __LINE__);
          break;
        }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, foff, A_SC1);
      }
    }
    bar();
    inv_l1();

    if (wave == 0) {
      const int m = rem;
      const int32_t loc = p.swa_loc[m];
      if (loc >= 0) {
        const auto r_part = rsrc(p.partial);
        const size_t st_base = (size_t)st * (size_t)(CKV_SK * p.M * 512);
        v4f p0[CKV_SK], p1[CKV_SK];
#pragma unroll
        for (int s = 0; s < CKV_SK; s++) {
          const uint32_t off = (uint32_t)((st_base + ((size_t)s * p.M + m) * 512 + lane * 8) * 4);
          p0[s] = __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1));
          p1[s] = __builtin_bit_cast(v4f, BLD(r_part, off + 16, A_SC1));
        }
        const v4i w_raw = *reinterpret_cast<const v4i*>(p.kv_norm_w[st] + lane * 8);
        v4f s0 = p0[0], s1 = p1[0];
#pragma unroll
        for (int s = 1; s < CKV_SK; s++) { s0 += p0[s]; s1 += p1[s]; }

        const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w_raw);
        float xv[8];
        xv[0] = bf2f(f2bf(s0[0])); xv[1] = bf2f(f2bf(s0[1]));
        xv[2] = bf2f(f2bf(s0[2])); xv[3] = bf2f(f2bf(s0[3]));
        xv[4] = bf2f(f2bf(s1[0])); xv[5] = bf2f(f2bf(s1[1]));
        xv[6] = bf2f(f2bf(s1[2])); xv[7] = bf2f(f2bf(s1[3]));

        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) ss += xv[i] * xv[i];
        const float inv = rsqrtf(wave_sum64(ss) / 512.f + p.eps);

        float nv[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          nv[i * 2 + 0] = xv[i * 2 + 0] * inv * bf2f(wu[i] & 0xFFFFu);
          nv[i * 2 + 1] = xv[i * 2 + 1] * inv * bf2f(wu[i] >> 16);
        }

        const int page = loc / p.page_size;
        const int off  = loc - page * p.page_size;
        uint8_t* page_ptr  = p.kv_cache[st] + (size_t)page * (size_t)p.page_stride;
        uint8_t* row_data  = page_ptr + (size_t)off * 576;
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
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      }
    }
  }

  // WG 0 must NOT advance ctl[0] before ALL 240 WGs have started and read ctl[0]!
  // Since every WG sets bank[CKV_OFF_DONE + b] = ep AFTER reading ctl[0], polling all
  // 240 flags in parallel (240 threads, 0 global atomics!) proves all WGs read ctl[0]
  // before WG 0 advances ctl[0] = ep + 1!
  if (b == 0) {
    if (tid < CKV_TOTAL_WGS) {
      const int foff = (CKV_OFF_DONE + tid) * 4;
      unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) {
          trip_ctl(p.ctl, __LINE__);
          break;
        }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, foff, A_SC1);
      }
    }
    bar();
    if (tid == 0) {
      BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1);
    }
  }
}

// ============================================================================
// Kernel 2b: 1-Launch 240-WG 3-Stage DSpark Project KV (3x wkv FP8 b32 -> [3, M, 512] BF16)
// Used by SGLANG_DSPARK_DEFER_CONTEXT_KV project_commit_kv (replaces 3x wkv linear launches!).
// ============================================================================
template <int NMT>
__global__ void __launch_bounds__(512, 2)
dsv41_dspark_project_kv_3stage_kernel(DsparkCommitKv3StageParams p) {
  constexpr int NCH_K = 40;
  constexpr int CH_PER_SK = 8;

  const int b = blockIdx.x;      // 0..239
  const int tid = threadIdx.x;   // 0..511
  const int wave = tid >> 6;     // 0..7
  const int lane = tid & 63;     // 0..63
  const int kg = lane >> 4;      // 0..3
  const int c  = lane & 15;      // 0..15

  __shared__ unsigned s_ep;
  if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  bar();
  const unsigned ep = s_ep;
  const int par = (int)(ep & 1u);
  unsigned* const bank = p.bank + par * CKV_BANK_STRIDE;
  const auto r_bank = rsrc(bank);
  const int st  = b / CKV_STAGE_WGS;
  const int rem = b - st * CKV_STAGE_WGS;
  const int n32 = rem / CKV_SK;
  const int sk  = rem - n32 * CKV_SK;
  const int n16_0 = n32 * 2;

  __shared__ float red[8][16][32];

  // Phase 1: 3-stage parallel FP8 block-32 wkv GEMM
  {
    const auto r_w0 = rsrc(p.w_pack[st] + (size_t)n16_0 * NCH_K * 2048);
    const auto r_w1 = rsrc(p.w_pack[st] + (size_t)(n16_0 + 1) * NCH_K * 2048);
    const auto r_s  = rsrc(p.s_pack[st] + (size_t)n32 * (NCH_K * 4));
    const auto r_x  = rsrc(p.main_x);

    const int kb = sk * CH_PER_SK + wave;
    const int woff = kb * 2048 + lane * 16;
    const v4i wa0 = BLD(r_w0, woff + 0, 2);
    const v4i wa1 = BLD(r_w0, woff + 1024, 2);
    const v4i wb0 = BLD(r_w1, woff + 0, 2);
    const v4i wb1 = BLD(r_w1, woff + 1024, 2);
    const v4f ws  = __builtin_bit_cast(v4f, BLD(r_s, kb * 16, 0));

    v4i x0_arr[NMT], x1_arr[NMT], x2_arr[NMT], x3_arr[NMT];
    v4f acc0[NMT], acc1[NMT];
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      const int row_c = t * 16 + c;
      const int rc = (row_c < p.M) ? row_c : 0;
      const int xk = (rc * H + kg * 8) * 2 + kb * 256;
      x0_arr[t] = BLD(r_x, xk + 0, 0);
      x1_arr[t] = BLD(r_x, xk + 64, 0);
      x2_arr[t] = BLD(r_x, xk + 128, 0);
      x3_arr[t] = BLD(r_x, xk + 192, 0);
      acc0[t] = (v4f){0.f, 0.f, 0.f, 0.f};
      acc1[t] = (v4f){0.f, 0.f, 0.f, 0.f};
    }
    {
      const v4s a0 = unpack_fp8x4_bf16(wa0.x), a1 = unpack_fp8x4_bf16(wa0.y);
      const v4s a2 = unpack_fp8x4_bf16(wa0.z), a3 = unpack_fp8x4_bf16(wa0.w);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        v4f p0 = mfma_bf16(s23(x0_arr[t]), a1, mfma_bf16(s01(x0_arr[t]), a0, (v4f){0,0,0,0}));
        v4f p1 = mfma_bf16(s23(x1_arr[t]), a3, mfma_bf16(s01(x1_arr[t]), a2, (v4f){0,0,0,0}));
        acc0[t] += p0 * ws[0] + p1 * ws[1];
      }
    }
    {
      const v4s a0 = unpack_fp8x4_bf16(wa1.x), a1 = unpack_fp8x4_bf16(wa1.y);
      const v4s a2 = unpack_fp8x4_bf16(wa1.z), a3 = unpack_fp8x4_bf16(wa1.w);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        v4f p2 = mfma_bf16(s23(x2_arr[t]), a1, mfma_bf16(s01(x2_arr[t]), a0, (v4f){0,0,0,0}));
        v4f p3 = mfma_bf16(s23(x3_arr[t]), a3, mfma_bf16(s01(x3_arr[t]), a2, (v4f){0,0,0,0}));
        acc0[t] += p2 * ws[2] + p3 * ws[3];
      }
    }
    {
      const v4s b0 = unpack_fp8x4_bf16(wb0.x), b1 = unpack_fp8x4_bf16(wb0.y);
      const v4s b2 = unpack_fp8x4_bf16(wb0.z), b3 = unpack_fp8x4_bf16(wb0.w);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        v4f q0 = mfma_bf16(s23(x0_arr[t]), b1, mfma_bf16(s01(x0_arr[t]), b0, (v4f){0,0,0,0}));
        v4f q1 = mfma_bf16(s23(x1_arr[t]), b3, mfma_bf16(s01(x1_arr[t]), b2, (v4f){0,0,0,0}));
        acc1[t] += q0 * ws[0] + q1 * ws[1];
      }
    }
    {
      const v4s b0 = unpack_fp8x4_bf16(wb1.x), b1 = unpack_fp8x4_bf16(wb1.y);
      const v4s b2 = unpack_fp8x4_bf16(wb1.z), b3 = unpack_fp8x4_bf16(wb1.w);
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        v4f q2 = mfma_bf16(s23(x2_arr[t]), b1, mfma_bf16(s01(x2_arr[t]), b0, (v4f){0,0,0,0}));
        v4f q3 = mfma_bf16(s23(x3_arr[t]), b3, mfma_bf16(s01(x3_arr[t]), b2, (v4f){0,0,0,0}));
        acc1[t] += q2 * ws[2] + q3 * ws[3];
      }
    }

    const auto r_part = rsrc(p.partial);
    const size_t st_base = (size_t)st * (size_t)(CKV_SK * p.M * 512);
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        red[wave][kg * 4 + r][c]      = acc0[t][r];
        red[wave][kg * 4 + r][16 + c] = acc1[t][r];
      }
      bar();
      if (tid < 128) {
        const int row = tid >> 3;
        const int q   = tid & 7;
        const int m   = t * 16 + row;
        if (m < p.M) {
          v4f outv;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) s += red[w][row][q * 4 + i];
            outv[i] = s;
          }
          const uint32_t off = (uint32_t)((st_base + ((size_t)sk * p.M + m) * 512 + n16_0 * 16 + q * 4) * 4);
          BST4(__builtin_bit_cast(v4i, outv), r_part, off, A_SC1);
        }
      }
      if (t + 1 < NMT) bar();
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) BST1((int)ep, r_bank, (CKV_OFF_DONE + b) * 4, A_SC1);
  }

  // Phase 2: 3 * M WGs reduce SK=5 partials -> BF16 kv_cache[st] (reused as uint16_t* [M, 512] out!)
  if (rem < p.M) {
    if (tid < CKV_STAGE_WGS) {
      const int foff = (CKV_OFF_DONE + st * CKV_STAGE_WGS + tid) * 4;
      unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, foff, A_SC1);
      }
    }
    bar();
    inv_l1();
    if (wave == 0) {
      const int m = rem;
      const auto r_part = rsrc(p.partial);
      const size_t st_base = (size_t)st * (size_t)(CKV_SK * p.M * 512);
      v4f p0[CKV_SK], p1[CKV_SK];
#pragma unroll
      for (int s = 0; s < CKV_SK; s++) {
        const uint32_t off = (uint32_t)((st_base + ((size_t)s * p.M + m) * 512 + lane * 8) * 4);
        p0[s] = __builtin_bit_cast(v4f, BLD(r_part, off, A_SC1));
        p1[s] = __builtin_bit_cast(v4f, BLD(r_part, off + 16, A_SC1));
      }
      v4f s0 = p0[0], s1 = p1[0];
#pragma unroll
      for (int s = 1; s < CKV_SK; s++) { s0 += p0[s]; s1 += p1[s]; }
      v4i ov = {
          (int)f2bf2(s0[0], s0[1]), (int)f2bf2(s0[2], s0[3]),
          (int)f2bf2(s1[0], s1[1]), (int)f2bf2(s1[2], s1[3]),
      };
      uint16_t* dst = reinterpret_cast<uint16_t*>(p.kv_cache[st]);
      *reinterpret_cast<v4i*>(dst + (size_t)m * 512 + lane * 8) = ov;
    }
  }

  if (b == 0) {
    if (tid < CKV_TOTAL_WGS) {
      const int foff = (CKV_OFF_DONE + tid) * 4;
      unsigned f = (unsigned)BLD1(r_bank, foff, A_SC1);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) { trip_ctl(p.ctl, __LINE__); break; }
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
        f = (unsigned)BLD1(r_bank, foff, A_SC1);
      }
    }
    bar();
    if (tid == 0) BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1);
  }
}

// ============================================================================
// Kernel 2c: 1-Launch 3-Stage DSpark Store KV (3x kv_norm + RoPE + FP8 KVLayout.V4 store)
// Grid: (M, 3), Block: 64 (1 wave/row/stage). Replaces 3 stock Triton launches in deferred_commit!
// ============================================================================
__global__ void __launch_bounds__(64, 8)
dsv41_dspark_store_kv_3stage_kernel(DsparkStoreKv3StageParams p) {
  const int m = blockIdx.x;
  const int st = blockIdx.y;
  const int lane = threadIdx.x;  // 0..63 (8 elems/lane = 512)
  if (m >= p.M || st >= 3) return;
  const int32_t loc = p.swa_loc[m];
  if (loc < 0) return;

  const v4i x_raw = *reinterpret_cast<const v4i*>(p.kv_in[st] + (size_t)m * 512 + lane * 8);
  const v4i w_raw = *reinterpret_cast<const v4i*>(p.kv_norm_w[st] + lane * 8);
  const uint32_t* xu = reinterpret_cast<const uint32_t*>(&x_raw);
  const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w_raw);
  float xv[8];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float a = bf2f(xu[i] & 0xFFFFu), b = bf2f(xu[i] >> 16);
    xv[i * 2 + 0] = a; xv[i * 2 + 1] = b;
    ss += a * a + b * b;
  }
  const float inv = rsqrtf(wave_sum64(ss) / 512.f + p.eps);
  float nv[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    nv[i * 2 + 0] = xv[i * 2 + 0] * inv * bf2f(wu[i] & 0xFFFFu);
    nv[i * 2 + 1] = xv[i * 2 + 1] * inv * bf2f(wu[i] >> 16);
  }

  const int page = loc / p.page_size;
  const int off  = loc - page * p.page_size;
  uint8_t* page_ptr  = p.kv_cache[st] + (size_t)page * (size_t)p.page_stride;
  uint8_t* row_data  = page_ptr + (size_t)off * 576;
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

// ============================================================================
// Kernel 3: 1-WG DSpark Fused Greedy Accept + Bookkeeping + Commit Inject Layout
// Grid: (1,), Block: 256 (handles bs <= 256 in a single ~2-3 us launch)
// ============================================================================

__device__ __forceinline__ int64_t load_idx_any(const void* ptr, int64_t idx, int is_i64) {
  return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[idx]
                : (int64_t)reinterpret_cast<const int32_t*>(ptr)[idx];
}

__global__ void __launch_bounds__(256, 4)
dsv41_dspark_greedy_accept_from_ids_kernel(DsparkGreedyAcceptParams p) {
  const int r = threadIdx.x;

  __shared__ int64_t s_row_off[MMAX_ACCEPT];
  if (p.compact_inputs) {
    if (r == 0) {
      int64_t acc = 0;
      for (int i = 0; i < p.bs; i++) {
        s_row_off[i] = acc;
        const int64_t vl = (p.verify_lens != nullptr)
            ? load_idx_any(p.verify_lens, i, p.verify_i64)
            : (int64_t)p.stride;
        acc += vl;
      }
    }
    bar();
  }

  if (r >= p.bs) return;

  const int stride = p.stride;
  const int gamma  = p.gamma;
  const int64_t vlen = (p.verify_lens != nullptr)
      ? load_idx_any(p.verify_lens, r, p.verify_i64)
      : (int64_t)stride;
  const int64_t row_off = p.compact_inputs ? s_row_off[r] : ((int64_t)r * stride);

  auto get_cand = [&](int k) -> int64_t {
    if (p.compact_inputs && (int64_t)k >= vlen) return 0;
    return load_idx_any(p.candidates, row_off + k, p.cand_i64);
  };
  auto get_targ = [&](int k) -> int64_t {
    if (p.compact_inputs && (int64_t)k >= vlen) return 0;
    return p.argmax_ids[row_off + k];
  };

  // 1. AcceptGreedy: consecutive leading matches candidates[r, k+1] == argmax_ids[r, k]
  int32_t num_correct = stride - 1;
  for (int k = 0; k < stride - 1; k++) {
    if (get_cand(k + 1) != get_targ(k)) {
      num_correct = k;
      break;
    }
  }

  // 2. CapCorrectLen when apply_cutoff != 0 && verify_lens != nullptr
  int32_t correct = num_correct;
  int32_t cap_trim = 0;
  if (p.apply_cutoff && p.verify_lens != nullptr) {
    const int32_t ell_r = (int32_t)(vlen - 1);
    const int32_t capped = (num_correct < ell_r) ? num_correct : ell_r;
    cap_trim = num_correct - capped;
    correct = capped;
  }

  // 3. Optional simulated_correct_len override
  if (p.sim_correct_len != nullptr) {
    correct = (int32_t)load_idx_any(p.sim_correct_len, 0, p.sim_i64);
  }

  // 4. Bonus token at index `correct`
  const int64_t bonus = get_targ(correct);

  // 5. FinalizeAcceptLens
  const int32_t commit = correct + 1;
  const int64_t prefix = load_idx_any(p.seq_lens, r, p.seq_i64);
  const int64_t new_seq = prefix + (int64_t)commit;

  p.correct_len_out[r]   = correct;
  p.bonus_out[r]         = bonus;
  p.cap_trim_lens_out[r] = cap_trim;
  p.commit_lens_out[r]   = commit;
  if (p.seq_i64) {
    reinterpret_cast<int64_t*>(p.new_seq_lens_out)[r] = new_seq;
  } else {
    reinterpret_cast<int32_t*>(p.new_seq_lens_out)[r] = (int32_t)new_seq;
  }
  if (p.block_accept_lens_out != nullptr) {
    p.block_accept_lens_out[r] = commit + cap_trim;
  }

  // 6. BuildOutTokens: [bs, stride] int64
  int64_t* out_row = p.out_tokens_out + (size_t)r * stride;
  for (int k = 0; k < stride; k++) {
    int64_t tok;
    if (k == correct) {
      tok = bonus;
    } else if (k < gamma) {
      tok = (p.draft_tokens != nullptr)
          ? load_idx_any(p.draft_tokens, (int64_t)r * gamma + k, p.draft_i64)
          : get_cand(k + 1);
    } else {
      tok = 0;
    }
    out_row[k] = tok;
  }

  // 7. Gated commit lens & Commit Inject Layout
  const int32_t gate = (p.inject_gate != nullptr) ? p.inject_gate[0] : 1;
  const int32_t vlen32 = (int32_t)vlen;
  const int32_t gated_commit = ((commit < vlen32) ? commit : vlen32) * gate;
  if (p.gated_commit_lens_out != nullptr) {
    p.gated_commit_lens_out[r] = gated_commit;
  }

  if (p.inject_swa_loc_out != nullptr && p.inject_positions_out != nullptr) {
    const int64_t req_slot = load_idx_any(p.req_pool_indices, r, p.req_pool_i64);
    int32_t* swa_row = p.inject_swa_loc_out + (size_t)r * stride;
    int64_t* pos_row = p.inject_positions_out + (size_t)r * stride;
    for (int k = 0; k < stride; k++) {
      const int64_t pos_off = (p.block_pos_offsets != nullptr)
          ? load_idx_any(p.block_pos_offsets, k, p.pos_off_i64)
          : (int64_t)k;
      const int64_t pos = prefix + pos_off;
      pos_row[k] = pos;
      if (k < gated_commit) {
        if (p.ring_stride > 0) {
          const int64_t rs = (int64_t)p.ring_stride;
          int64_t rem_p = pos % rs;
          if (rem_p < 0) rem_p += rs;
          swa_row[k] = (int32_t)(req_slot * rs + rem_p);
        } else {
          const int64_t full_loc = load_idx_any(
              p.req_to_token, req_slot * (int64_t)p.rt_stride + pos, p.rt_i64);
          swa_row[k] = p.full_to_swa_map[full_loc];
        }
      } else {
        swa_row[k] = -1;
      }
    }
  }
}

// ============================================================================
// Kernel 7: 1-WG Fused DSpark Static Verify Epilogue
// Replaces 5 sequential launches in DsparkVerifyEpilogue.run_static:
//   1. static_accept_tail (greedy accept + sim override + bookkeeping + out_tokens + gated_commit_lens)
//   2. optional engram_commit_history (gated shift-left ring update)
//   3. optional future_relay scatter (new_seq_lens[req_slot] + output_tokens[req_slot])
//   4. optional deferred_commit.stage (cache_loc, positions, commit_lens+zero-tail, expanded state_slot)
// Grid: (1,), Block: 256 (handles bs <= 256, 0 spills, 0 buffer_wbl2, 0 buffer_inv sc1)
// ============================================================================
__device__ __forceinline__ void store_idx_any(void* ptr, int64_t idx, int64_t val, int is_i64) {
  if (is_i64) {
    reinterpret_cast<int64_t*>(ptr)[idx] = val;
  } else {
    reinterpret_cast<int32_t*>(ptr)[idx] = (int32_t)val;
  }
}

__global__ void __launch_bounds__(256, 4)
dsv41_dspark_static_epilogue_kernel(DsparkStaticEpilogueParams p) {
  const int tid = threadIdx.x;
  const int bs = p.bs;
  const int stride = p.stride;
  const int gamma = stride - 1;

  __shared__ int32_t s_gated_commit[MMAX_ACCEPT];
  __shared__ int64_t s_req_slot[MMAX_ACCEPT];
  const int32_t gate_val = p.gate[0];

  // Stage 1: Per-request static_accept_tail + optional engram_commit_history + optional future_relay
  if (tid < bs) {
    const int64_t cand_row = (int64_t)tid * (int64_t)p.cand_stride;
    const int64_t targ_row = (int64_t)tid * (int64_t)stride;

    int32_t correct;
    if (p.sim_correct_len != nullptr) {
      correct = (int32_t)load_idx_any(p.sim_correct_len, 0, p.sim_i64);
    } else {
      int32_t num_correct = gamma;
      for (int k = 0; k < gamma; k++) {
        const int64_t dk = load_idx_any(p.candidates, cand_row + 1 + k, p.cand_i64);
        const int64_t tk = load_idx_any(p.target_predict, targ_row + k, p.target_i64);
        if (dk != tk) {
          num_correct = k;
          break;
        }
      }
      correct = num_correct;
    }

    const int64_t bonus = load_idx_any(p.target_predict, targ_row + correct, p.target_i64);
    const int32_t commit = correct + 1;
    const int64_t prefix = load_idx_any(p.seq_lens, tid, p.seq_i64);
    const int64_t new_seq = prefix + (int64_t)commit;

    store_idx_any(p.correct_len_out, tid, (int64_t)correct, p.correct_out_i64);
    p.bonus_out[tid] = bonus;
    p.cap_trim_lens_out[tid] = 0;
    p.commit_lens_out[tid] = commit;
    store_idx_any(p.new_seq_lens_out, tid, new_seq, p.new_seq_out_i64);

    int64_t* out_row = p.out_tokens_out + (int64_t)tid * (int64_t)p.out_tokens_stride;
    for (int k = 0; k < stride; k++) {
      int64_t tok;
      if (k == correct) {
        tok = bonus;
      } else if (k < gamma) {
        tok = load_idx_any(p.candidates, cand_row + 1 + k, p.cand_i64);
      } else {
        tok = 0;
      }
      out_row[k] = tok;
    }

    const int64_t vlen = load_idx_any(p.verify_lens, tid, p.verify_i64);
    const int32_t vlen32 = (int32_t)vlen;
    const int32_t gated_commit = ((commit < vlen32) ? commit : vlen32) * gate_val;
    s_gated_commit[tid] = gated_commit;
    if (p.gated_commit_lens_out != nullptr) {
      p.gated_commit_lens_out[tid] = gated_commit;
    }

    int64_t req_slot = 0;
    if (p.req_pool_indices != nullptr) {
      req_slot = load_idx_any(p.req_pool_indices, tid, p.req_pool_i64);
    }
    s_req_slot[tid] = req_slot;

    // Stage 2: Optional engram_commit_history (exact match to engram_hash.py:_engram_commit_history_kernel)
    // Each live row has a distinct req_slot; since commit = correct + 1 >= 1, left-shift in ascending col
    // order strictly reads src_col = commit + col > col (never clobbers an unread slot, 0 local array spills!).
    if (p.engram_history != nullptr && p.engram_history_width > 0) {
      if (vlen != 0 && gate_val != 0) {
        const int w = p.engram_history_width;
        const int64_t h_base = req_slot * (int64_t)p.engram_history_stride;
        for (int col = 0; col < w; col++) {
          const int src_col = commit + col;
          const int64_t val = (src_col < w)
              ? load_idx_any(p.engram_history, h_base + src_col, p.engram_i64)
              : load_idx_any(p.candidates, cand_row + (src_col - w), p.cand_i64);
          store_idx_any(p.engram_history, h_base + col, val, p.engram_i64);
        }
      }
    }

    // Stage 3: Optional future_relay scatter
    if (p.relay_new_seq_lens != nullptr) {
      store_idx_any(p.relay_new_seq_lens, req_slot, new_seq, p.relay_seq_i64);
    }
    if (p.relay_output_tokens != nullptr) {
      p.relay_output_tokens[req_slot] = bonus;
    }
  }

  // Stage 4: Optional deferred_commit.stage (cooperatively across all 256 threads!)
  if (p.stage_cache_loc_dst != nullptr) {
    bar();
    const int n_rows = bs * stride;
    for (int i = tid; i < n_rows; i += 256) {
      p.stage_cache_loc_dst[i] = load_idx_any(p.stage_cache_loc_src, i, p.stage_loc_i64);
      p.stage_positions_dst[i] = load_idx_any(p.stage_positions_src, i, p.stage_pos_i64);
      if (p.stage_state_slot_dst != nullptr) {
        const int row_r = i / stride;
        p.stage_state_slot_dst[i] = s_req_slot[row_r];
      }
    }
    for (int q = tid; q < p.stage_max_bs; q += 256) {
      p.stage_commit_lens_dst[q] = (q < bs) ? s_gated_commit[q] : 0;
    }
  }
}

// ============================================================================
// Kernel 4: Fused Engram Gather (MXFP4 E2M1 / OCP FP8 E4M3FN + UE8M0) + 8-slot xGMI TP AR
// ============================================================================

__device__ __forceinline__ float decode_e2m1_nib(uint32_t nib) {
  const uint32_t m = nib & 7u;
  const uint32_t bits = (m >= 2u) ? ((m + 252u) << 22) : (m * (252u << 22));
  return __uint_as_float(bits | ((nib & 8u) << 28));
}

__device__ __forceinline__ uint16_t engram_fp8_to_bf16(uint32_t b, float sc) {
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t man = b & 0x7u;
  if (exp == 15u && man == 7u) return (uint16_t)0x7FFFu;
  float mag = (exp != 0u)
      ? __uint_as_float(((exp + 120u) << 23) | (man << 20))
      : ((float)man * (1.0f / 512.0f));
  float v = ((b & 0x80u) ? (0.0f - mag) : mag) * sc;
  return f2bf(v);
}

__device__ __forceinline__ float decode_ue8m0(uint32_t e) {
  return (e == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(e << 23);
}

template <bool MXFP4>
__device__ __forceinline__ uint32_t engram_dequant_pair(
    const uint8_t* w_row, const uint8_t* s_row, int col2, int blk_shift) {
  const int c0 = col2 * 2;
  const float sc0 = decode_ue8m0((uint32_t)s_row[c0 >> blk_shift]);
  if constexpr (MXFP4) {
    const uint32_t byte = (uint32_t)w_row[col2];
    const float v0 = decode_e2m1_nib(byte & 0xFu) * sc0;
    const float v1 = decode_e2m1_nib(byte >> 4) * sc0;
    return f2bf2(v0, v1);
  } else {
    const uint16_t b0 = engram_fp8_to_bf16((uint32_t)w_row[c0 + 0], sc0);
    const uint16_t b1 = engram_fp8_to_bf16((uint32_t)w_row[c0 + 1], sc0);
    return (uint32_t)b0 | ((uint32_t)b1 << 16);
  }
}

template <bool MXFP4>
__global__ void __launch_bounds__(128, 4)
dsv41_engram_gather_local_kernel(EngramGatherXgmiParams p) {
  const int row = blockIdx.x;  // 0 .. M*n_cols - 1
  const int tid = threadIdx.x;
  const int tok = row / p.n_cols;
  const int col = row - tok * p.n_cols;
  const int row_stride = (p.ids_row_stride > 0) ? p.ids_row_stride : p.n_cols;
  const int64_t id_off = p.ids_head_major
      ? ((int64_t)col * p.M + tok)
      : ((int64_t)tok * row_stride + p.col_offset + col);
  const int64_t idx = load_idx_any(p.ids, id_off, p.ids_i64);
  const bool owned = (idx >= p.row_lo) && (idx < p.row_hi);
  const int dim = p.dim;
  const int blk_shift = 31 - __clz(p.block_size);

  if constexpr (MXFP4) {
    // Vectorized 8-element (uint32_t = 8 MXFP4 nibbles -> v4i = 8 BF16) per thread!
    // For dim=256 (32 quads) or dim=512 (64 quads), 100% coalesced 16B stores.
    const int n_octs = dim >> 3;
    v4i* out128 = reinterpret_cast<v4i*>(p.out + (size_t)row * (size_t)dim);
    if (!owned) {
      const v4i z = {0, 0, 0, 0};
      for (int o = tid; o < n_octs; o += 128) {
        out128[o] = z;
      }
      return;
    }
    const int64_t local = idx - p.row_lo;
    const size_t w_stride = (size_t)(dim >> 1);
    const size_t s_stride = (size_t)(dim >> blk_shift);
    const uint32_t* w_row32 = reinterpret_cast<const uint32_t*>(p.weight + (size_t)local * w_stride);
    const uint8_t* s_row = p.scale + (size_t)local * s_stride;
    const auto r_w = rsrc(w_row32);
    for (int o = tid; o < n_octs; o += 128) {
      const uint32_t w32 = (uint32_t)BLD1(r_w, o * 4, A_W);
      const float sc = decode_ue8m0((uint32_t)s_row[(o << 3) >> blk_shift]);
      const uint32_t p0 = f2bf2(decode_e2m1_nib(w32 & 0xFu) * sc, decode_e2m1_nib((w32 >> 4) & 0xFu) * sc);
      const uint32_t p1 = f2bf2(decode_e2m1_nib((w32 >> 8) & 0xFu) * sc, decode_e2m1_nib((w32 >> 12) & 0xFu) * sc);
      const uint32_t p2 = f2bf2(decode_e2m1_nib((w32 >> 16) & 0xFu) * sc, decode_e2m1_nib((w32 >> 20) & 0xFu) * sc);
      const uint32_t p3 = f2bf2(decode_e2m1_nib((w32 >> 24) & 0xFu) * sc, decode_e2m1_nib((w32 >> 28) & 0xFu) * sc);
      out128[o] = (v4i){(int)p0, (int)p1, (int)p2, (int)p3};
    }
  } else {
    // Vectorized 4-element (uint32_t = 4 FP8 bytes -> v2i = 4 BF16) per thread!
    // For dim=256 (64 quads) or dim=512 (128 quads), 100% coalesced 8B stores.
    const int n_quads = dim >> 2;
    v2i* out64 = reinterpret_cast<v2i*>(p.out + (size_t)row * (size_t)dim);
    if (!owned) {
      const v2i z = {0, 0};
      for (int q = tid; q < n_quads; q += 128) {
        out64[q] = z;
      }
      return;
    }
    const int64_t local = idx - p.row_lo;
    const size_t w_stride = (size_t)dim;
    const size_t s_stride = (size_t)(dim >> blk_shift);
    const uint32_t* w_row32 = reinterpret_cast<const uint32_t*>(p.weight + (size_t)local * w_stride);
    const uint8_t* s_row = p.scale + (size_t)local * s_stride;
    const auto r_w = rsrc(w_row32);
    for (int q = tid; q < n_quads; q += 128) {
      const uint32_t w32 = (uint32_t)BLD1(r_w, q * 4, A_W);
      const float sc = decode_ue8m0((uint32_t)s_row[(q << 2) >> blk_shift]);
      const uint16_t b0 = engram_fp8_to_bf16(w32 & 0xFFu, sc);
      const uint16_t b1 = engram_fp8_to_bf16((w32 >> 8) & 0xFFu, sc);
      const uint16_t b2 = engram_fp8_to_bf16((w32 >> 16) & 0xFFu, sc);
      const uint16_t b3 = engram_fp8_to_bf16((w32 >> 24) & 0xFFu, sc);
      out64[q] = (v2i){(int)((uint32_t)b0 | ((uint32_t)b1 << 16)),
                       (int)((uint32_t)b2 | ((uint32_t)b3 << 16))};
    }
  }
}

template <bool MXFP4>
__global__ void __launch_bounds__(256, 2)
dsv41_engram_gather_xgmi_kernel(EngramGatherXgmiParams p) {
  const int b = blockIdx.x;
  const int G = gridDim.x;
  const int tid = threadIdx.x;
  const int N_ROWS = p.M * p.n_cols;
  const int dim = p.dim;
  const int n_pairs = dim >> 1;
  const int blk_shift = 31 - __clz(p.block_size);
  const size_t w_stride = MXFP4 ? (size_t)(dim >> 1) : (size_t)dim;
  const size_t s_stride = (size_t)(dim >> blk_shift);

  __shared__ unsigned s_ep;
  if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  bar();
  const unsigned ep = s_ep;
  const int slot = (int)(ep & (unsigned)IPC_SLOT_MASK);

  // Push local shard rows (dequantized or zero) to all peers' IPC buffers
  const int row_stride = (p.ids_row_stride > 0) ? p.ids_row_stride : p.n_cols;
  for (int row = b; row < N_ROWS; row += G) {
    const int tok = row / p.n_cols;
    const int col = row - tok * p.n_cols;
    const int64_t id_off = p.ids_head_major
        ? ((int64_t)col * p.M + tok)
        : ((int64_t)tok * row_stride + p.col_offset + col);
    const int64_t idx = load_idx_any(p.ids, id_off, p.ids_i64);
    const bool owned = (idx >= p.row_lo) && (idx < p.row_hi);
    const uint8_t* w_row = owned ? (p.weight + (size_t)(idx - p.row_lo) * w_stride) : nullptr;
    const uint8_t* s_row = owned ? (p.scale  + (size_t)(idx - p.row_lo) * s_stride) : nullptr;

    const int row_byte_off = slot * ENG_SLOT_BYTES + p.rank * ENG_PEER_STRIDE + row * dim * 2;
    for (int p2 = tid; p2 < n_pairs; p2 += 256) {
      const uint32_t val = owned ? engram_dequant_pair<MXFP4>(w_row, s_row, p2, blk_shift) : 0u;
      const int off = row_byte_off + p2 * 4;
      for (int peer = 0; peer < p.tp; peer++) {
        if (peer == p.rank) {
          BST1((int)val, rsrc(p.ipc[peer] + ENG_IPC_OFF), off, A_SC1);
        } else {
          BST1((int)val, rsrc(p.ipc[peer] + ENG_IPC_OFF), off, A_SYS);
        }
      }
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();

  // Signal flag for WG b to all peers (must be uniform loop — rsrc() uses readfirstlane!)
  if (tid == 0) {
    const int foff = slot * ENG_SLOT_BYTES + p.rank * ENG_PEER_STRIDE + ENG_FLAG_OFF + b * 64;
#pragma nounroll
    for (int peer = 0; peer < p.tp; peer++) {
      if (peer == p.rank) BST1((int)ep, rsrc(p.ipc[peer] + ENG_IPC_OFF), foff, A_SC1);
      else BST1((int)ep, rsrc(p.ipc[peer] + ENG_IPC_OFF), foff, A_SYS);
    }
  }
  if (tid < p.tp) {
    const auto r_loc = rsrc(p.ipc[p.rank] + ENG_IPC_OFF);
    const int foff = slot * ENG_SLOT_BYTES + tid * ENG_PEER_STRIDE + ENG_FLAG_OFF + b * 64;
    unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
    for (int spin = 0; f != ep; spin++) {
      if (spin > (1 << 22)) {
        trip_ctl(p.ctl, __LINE__);
        break;
      }
      if (spin >= 64) __builtin_amdgcn_s_sleep(1);
      asm volatile("" ::: "memory");
      f = (unsigned)BLD1(r_loc, foff, A_SYS);
    }
  }
  bar();
  inv_l1();

  // Exact integer reduction across peers (matches engram.py int32 all_reduce; bit-exact for disjoint shards!)
  const auto r_loc = rsrc(p.ipc[p.rank] + ENG_IPC_OFF);
  for (int row = b; row < N_ROWS; row += G) {
    uint32_t* out32 = reinterpret_cast<uint32_t*>(p.out + (size_t)row * (size_t)dim);
    for (int p2 = tid; p2 < n_pairs; p2 += 256) {
      uint32_t acc = 0u;
#pragma unroll
      for (int src = 0; src < TP; src++) {
        if (src < p.tp) {
          const int off = slot * ENG_SLOT_BYTES + src * ENG_PEER_STRIDE + row * dim * 2 + p2 * 4;
          const uint32_t v = (uint32_t)((src == p.rank) ? BLD1(r_loc, off, A_SC1) : BLD1(r_loc, off, A_SYS));
          acc += v;
        }
      }
      out32[p2] = acc;
    }
  }

  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    if (atomicAdd(p.ctl + 1, 1u) + 1u == (unsigned)G) {
      __hip_atomic_store(p.ctl + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1);
    }
  }
}

// ============================================================================
// Kernel 5: Fused mHC Combine/Mean + RMSNorm
// Grid: (M,), Block: 640 (10 waves, 8 BF16 elements per thread for H=5120)
// ============================================================================

__global__ void __launch_bounds__(640, 1)
dsv41_mhc_combine_rmsnorm_kernel(MhcCombineRmsnormParams p) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int H_dim = p.H_dim;

  float pw[HC_MULT];
  if (p.pre != nullptr) {
    const float* pr = p.pre + (size_t)m * HC_MULT;
#pragma unroll
    for (int k = 0; k < HC_MULT; k++) pw[k] = pr[k];
  } else {
#pragma unroll
    for (int k = 0; k < HC_MULT; k++) pw[k] = 0.25f;
  }

  const uint16_t* rbase = p.residual + (size_t)m * (size_t)(HC_MULT * H_dim);
  const int col = tid * 8;

  // Fast single-pass path when H_dim <= 5120 (standard H=5120: 1 chunk per thread!)
  if (H_dim <= 5120) {
    float xv[8];
    float ss = 0.f;
    v4i comb_pk = {0, 0, 0, 0};
    if (col < H_dim) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < HC_MULT; k++) {
        const v4i rv = *reinterpret_cast<const v4i*>(rbase + (size_t)k * H_dim + col);
        const float w = pw[k];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t u = (uint32_t)rv[i];
          acc[i * 2 + 0] += w * bf2f(u & 0xFFFFu);
          acc[i * 2 + 1] += w * bf2f(u >> 16);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint16_t b0 = f2bf(acc[i * 2 + 0]);
        const uint16_t b1 = f2bf(acc[i * 2 + 1]);
        comb_pk[i] = (int)((uint32_t)b0 | ((uint32_t)b1 << 16));
        xv[i * 2 + 0] = bf2f(b0);
        xv[i * 2 + 1] = bf2f(b1);
        ss += xv[i * 2 + 0] * xv[i * 2 + 0] + xv[i * 2 + 1] * xv[i * 2 + 1];
      }
      if (p.combined_out != nullptr) {
        *reinterpret_cast<v4i*>(p.combined_out + (size_t)m * H_dim + col) = comb_pk;
      }
      if (p.norm_w == nullptr) {
        *reinterpret_cast<v4i*>(p.norm_out + (size_t)m * H_dim + col) = comb_pk;
        return;
      }
    } else if (p.norm_w == nullptr) {
      return;
    }

    __shared__ float s_wsum[10];
    __shared__ float s_inv;
    ss = wave_sum64(ss);
    if ((tid & 63) == 0) s_wsum[wave] = ss;
    bar();
    if (tid == 0) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 10; w++) tot += s_wsum[w];
      s_inv = rsqrtf(tot / (float)H_dim + p.eps);
    }
    bar();
    if (col < H_dim) {
      const float inv = s_inv;
      const v4i w_raw = *reinterpret_cast<const v4i*>(p.norm_w + col);
      v4i ov;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t wu = (uint32_t)w_raw[i];
        ov[i] = (int)f2bf2(
            xv[i * 2 + 0] * inv * bf2f(wu & 0xFFFFu),
            xv[i * 2 + 1] * inv * bf2f(wu >> 16));
      }
      *reinterpret_cast<v4i*>(p.norm_out + (size_t)m * H_dim + col) = ov;
    }
  } else {
    // General fallback for H_dim > 5120
    __shared__ float s_wsum[10];
    __shared__ float s_inv;
    float ss = 0.f;
    for (int c0 = col; c0 < H_dim; c0 += 640 * 8) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < HC_MULT; k++) {
        const v4i rv = *reinterpret_cast<const v4i*>(rbase + (size_t)k * H_dim + c0);
        const float w = pw[k];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t u = (uint32_t)rv[i];
          acc[i * 2 + 0] += w * bf2f(u & 0xFFFFu);
          acc[i * 2 + 1] += w * bf2f(u >> 16);
        }
      }
      v4i comb_pk;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint16_t b0 = f2bf(acc[i * 2 + 0]);
        const uint16_t b1 = f2bf(acc[i * 2 + 1]);
        comb_pk[i] = (int)((uint32_t)b0 | ((uint32_t)b1 << 16));
        const float v0 = bf2f(b0), v1 = bf2f(b1);
        ss += v0 * v0 + v1 * v1;
      }
      if (p.combined_out != nullptr) {
        *reinterpret_cast<v4i*>(p.combined_out + (size_t)m * H_dim + c0) = comb_pk;
      }
      *reinterpret_cast<v4i*>(p.norm_out + (size_t)m * H_dim + c0) = comb_pk;
    }
    if (p.norm_w == nullptr) return;
    ss = wave_sum64(ss);
    if ((tid & 63) == 0) s_wsum[wave] = ss;
    bar();
    if (tid == 0) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 10; w++) tot += s_wsum[w];
      s_inv = rsqrtf(tot / (float)H_dim + p.eps);
    }
    bar();
    const float inv = s_inv;
    for (int c0 = col; c0 < H_dim; c0 += 640 * 8) {
      const v4i xv_pk = *reinterpret_cast<const v4i*>(p.norm_out + (size_t)m * H_dim + c0);
      const v4i w_raw = *reinterpret_cast<const v4i*>(p.norm_w + c0);
      v4i ov;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t xu = (uint32_t)xv_pk[i];
        const uint32_t wu = (uint32_t)w_raw[i];
        ov[i] = (int)f2bf2(
            bf2f(xu & 0xFFFFu) * inv * bf2f(wu & 0xFFFFu),
            bf2f(xu >> 16)     * inv * bf2f(wu >> 16));
      }
      *reinterpret_cast<v4i*>(p.norm_out + (size_t)m * H_dim + c0) = ov;
    }
  }
}

// ============================================================================
// Kernel 6: Fused [xGMI TP AR of kv] + Engram Gate (FP32 RMSNorm + signed-sqrt sigmoid + gated add)
// Grid: (M,), Block: 640 (10 waves, 8 BF16 elements per thread for H=5120)
// Replaces 4-warp Triton engram_gate (17us) and optionally replaces engram.wkv AR!
// ============================================================================

__device__ __forceinline__ void load_weight8(
    const void* ptr, int is_fp32, size_t base_elem, int col, float out8[8]) {
  if (is_fp32) {
    const float* fp = reinterpret_cast<const float*>(ptr) + base_elem + col;
    const v4f a = *reinterpret_cast<const v4f*>(fp);
    const v4f b = *reinterpret_cast<const v4f*>(fp + 4);
    out8[0] = a[0]; out8[1] = a[1]; out8[2] = a[2]; out8[3] = a[3];
    out8[4] = b[0]; out8[5] = b[1]; out8[6] = b[2]; out8[7] = b[3];
  } else {
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(ptr) + base_elem + col;
    const v4i v = *reinterpret_cast<const v4i*>(bp);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t u = (uint32_t)v[i];
      out8[i * 2 + 0] = bf2f(u & 0xFFFFu);
      out8[i * 2 + 1] = bf2f(u >> 16);
    }
  }
}

__global__ void __launch_bounds__(640, 1)
dsv41_engram_gate_xgmi_kernel(EngramGateXgmiParams p) {
  const int m = blockIdx.x;
  const int hc = blockIdx.y;     // 0..3 -> 4x parallelism across CUs!
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int col = tid * 8;
  const int H_dim = p.H_dim;
  const bool active_col = (col < H_dim);
  const bool do_ar = (p.skip_ar == 0 && p.tp > 1);

  const bool is_img = (p.input_ids != nullptr)
      && (load_idx_any(p.input_ids, m, p.ids_i64) == p.image_token_id);

  const uint16_t* kv_m = p.kv + (size_t)m * (size_t)(5 * H_dim);
  const uint16_t* x_m  = p.x  + (size_t)m * (size_t)(HC_MULT * H_dim);
  uint16_t* out_m      = p.out + (size_t)m * (size_t)(HC_MULT * H_dim);

  v4i loc_k = {0, 0, 0, 0};
  v4i loc_v = {0, 0, 0, 0};
  if (active_col) {
    loc_k = *reinterpret_cast<const v4i*>(kv_m + (size_t)hc * H_dim + col);
    loc_v = *reinterpret_cast<const v4i*>(kv_m + (size_t)4 * H_dim + col);
  }

  __shared__ unsigned s_ep;
  unsigned ep = 0u;
  int slot = 0;
  if (do_ar) {
    if (tid == 0) s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
    bar();
    ep = s_ep;
    slot = (int)(ep & (unsigned)IPC_SLOT_MASK);

    // Balanced no-self-IPC push:
    //   - Each WG (m, hc) pushes slice hc (H_dim cols) + its 1/4 quarter of shared value slice 4
    //     (cols [hc*(H_dim/4), (hc+1)*(H_dim/4))) to remote peers ONLY (peer != p.rank)!
    //   - Eliminates self-IPC write/read completely (keep loc_k, loc_v in registers!) and balances
    //     critical-path xGMI push evenly across all 4 hc WGs (6400 cols/WG instead of 10240 vs 5120).
    const int peer_base = slot * ENG_SLOT_BYTES + p.rank * ENG_PEER_STRIDE + m * 5 * H_dim * 2;
    if (active_col) {
      const int off = peer_base + (hc * H_dim + col) * 2;
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp && peer != p.rank) {
          BST4(loc_k, rsrc(p.ipc[peer] + ENG_IPC_OFF), off, A_SYS);
        }
      }
    }
    const int q_cols = ((H_dim >> 3) + HC_MULT - 1) / HC_MULT;  // 160 threads/quarter for H_dim=5120
    if (tid < q_cols) {
      const int col4 = (hc * q_cols + tid) * 8;
      if (col4 < H_dim) {
        const v4i v4 = *reinterpret_cast<const v4i*>(kv_m + (size_t)4 * H_dim + col4);
        const int off4 = peer_base + (4 * H_dim + col4) * 2;
#pragma unroll
        for (int peer = 0; peer < TP; peer++) {
          if (peer < p.tp && peer != p.rank) {
            BST4(v4, rsrc(p.ipc[peer] + ENG_IPC_OFF), off4, A_SYS);
          }
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();

    const int wg_idx = m * HC_MULT + hc;
    if (tid == 0) {
      const int foff = slot * ENG_SLOT_BYTES + p.rank * ENG_PEER_STRIDE + ENG_FLAG_OFF + wg_idx * 64;
#pragma unroll
      for (int peer = 0; peer < TP; peer++) {
        if (peer < p.tp && peer != p.rank) {
          BST1((int)ep, rsrc(p.ipc[peer] + ENG_IPC_OFF), foff, A_SYS);
        }
      }
    }
    if (tid < p.tp * HC_MULT) {
      const int peer = tid >> 2;
      const int wait_hc = tid & 3;
      if (peer != p.rank) {
        const auto r_loc = rsrc(p.ipc[p.rank] + ENG_IPC_OFF);
        const int foff = slot * ENG_SLOT_BYTES + peer * ENG_PEER_STRIDE + ENG_FLAG_OFF + (m * HC_MULT + wait_hc) * 64;
        unsigned f = (unsigned)BLD1(r_loc, foff, A_SYS);
        for (int spin = 0; f != ep; spin++) {
          if (spin > (1 << 22)) {
            trip_ctl(p.ctl, __LINE__);
            break;
          }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          asm volatile("" ::: "memory");
          f = (unsigned)BLD1(r_loc, foff, A_SYS);
        }
      }
    }
    bar();
    inv_l1();
  }

  const auto r_loc = do_ar ? rsrc(p.ipc[p.rank] + ENG_IPC_OFF) : rsrc(p.kv);

  v4i x_raw = {0, 0, 0, 0};
  float xv[8], val8[8];
  float x2 = 0.f, k2 = 0.f, dot = 0.f;

  if (active_col) {
    x_raw = *reinterpret_cast<const v4i*>(x_m + (size_t)hc * H_dim + col);
    if (is_img) {
      *reinterpret_cast<v4i*>(out_m + (size_t)hc * H_dim + col) = x_raw;
    } else {
      float kv8[8];
      if (do_ar) {
        float ks0[4], ks1[4], vs0[4], vs1[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t ku = (uint32_t)loc_k[i];
          const uint32_t vu = (uint32_t)loc_v[i];
          ks0[i] = bf2f(ku & 0xFFFFu);
          ks1[i] = bf2f(ku >> 16);
          vs0[i] = bf2f(vu & 0xFFFFu);
          vs1[i] = bf2f(vu >> 16);
        }
        v4i kpk_all[TP], vpk_all[TP];
#pragma unroll
        for (int src = 0; src < TP; src++) {
          if (src < p.tp && src != p.rank) {
            const int base = slot * ENG_SLOT_BYTES + src * ENG_PEER_STRIDE + m * 5 * H_dim * 2;
            kpk_all[src] = BLD(r_loc, base + (hc * H_dim + col) * 2, A_SYS);
            vpk_all[src] = BLD(r_loc, base + (4 * H_dim + col) * 2, A_SYS);
          }
        }
#pragma unroll
        for (int src = 0; src < TP; src++) {
          if (src < p.tp && src != p.rank) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
              ks0[i] += bf2f((uint32_t)kpk_all[src][i] & 0xFFFFu);
              ks1[i] += bf2f((uint32_t)kpk_all[src][i] >> 16);
              vs0[i] += bf2f((uint32_t)vpk_all[src][i] & 0xFFFFu);
              vs1[i] += bf2f((uint32_t)vpk_all[src][i] >> 16);
            }
          }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          kv8[i * 2 + 0]  = ks0[i]; kv8[i * 2 + 1]  = ks1[i];
          val8[i * 2 + 0] = vs0[i]; val8[i * 2 + 1] = vs1[i];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t ku = (uint32_t)loc_k[i];
          const uint32_t vu = (uint32_t)loc_v[i];
          kv8[i * 2 + 0]  = bf2f(ku & 0xFFFFu); kv8[i * 2 + 1]  = bf2f(ku >> 16);
          val8[i * 2 + 0] = bf2f(vu & 0xFFFFu); val8[i * 2 + 1] = bf2f(vu >> 16);
        }
      }
      float qw8[8], kw8[8];
      load_weight8(p.q_weight, p.qw_fp32, (size_t)hc * H_dim, col, qw8);
      load_weight8(p.k_weight, p.kw_fp32, (size_t)hc * H_dim, col, kw8);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t xu = (uint32_t)x_raw[i];
        const float x0 = bf2f(xu & 0xFFFFu);
        const float x1 = bf2f(xu >> 16);
        xv[i * 2 + 0] = x0;
        xv[i * 2 + 1] = x1;
        const float k0 = kv8[i * 2 + 0];
        const float k1 = kv8[i * 2 + 1];
        x2  = fmaf(x0, x0, x2);
        x2  = fmaf(x1, x1, x2);
        k2  = fmaf(k0, k0, k2);
        k2  = fmaf(k1, k1, k2);
        dot = fmaf(x0 * (qw8[i * 2 + 0] * kw8[i * 2 + 0]), k0, dot);
        dot = fmaf(x1 * (qw8[i * 2 + 1] * kw8[i * 2 + 1]), k1, dot);
      }
    }
  }

  if (!is_img) {
    __shared__ float s_x2[10];
    __shared__ float s_k2[10];
    __shared__ float s_dot[10];
    __shared__ float s_gate;
    x2  = wave_sum64(x2);
    k2  = wave_sum64(k2);
    dot = wave_sum64(dot);
    if (lane == 0) {
      s_x2[wave]  = x2;
      s_k2[wave]  = k2;
      s_dot[wave] = dot;
    }
    bar();
    if (tid == 0) {
      float tx = 0.f, tk = 0.f, td = 0.f;
#pragma unroll
      for (int w = 0; w < 10; w++) {
        tx += s_x2[w];
        tk += s_k2[w];
        td += s_dot[w];
      }
      const float inv_d = 1.0f / (float)H_dim;
      const float rstd = rsqrtf(tx * inv_d + p.eps) * rsqrtf(tk * inv_d + p.eps);
      const float dval = td * rstd * rsqrtf((float)H_dim);
      const float ssqrt = copysignf(sqrtf(fmaxf(fabsf(dval), p.clamp_value)), dval);
      s_gate = 1.0f / (1.0f + expf(-ssqrt));
    }
    bar();
    if (active_col) {
      const float g = s_gate;
      v4i ov;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        ov[i] = (int)f2bf2(
            fmaf(g, val8[i * 2 + 0], xv[i * 2 + 0]),
            fmaf(g, val8[i * 2 + 1], xv[i * 2 + 1]));
      }
      *reinterpret_cast<v4i*>(out_m + (size_t)hc * H_dim + col) = ov;
    }
  }

  if (do_ar) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      if (atomicAdd(p.ctl + 1, 1u) + 1u == (unsigned)(p.M * HC_MULT)) {
        __hip_atomic_store(p.ctl + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        BST1((int)(ep + 1u), rsrc(p.ctl), 0, A_SC1);
      }
    }
  }
}

// ============================================================================
// Kernel 8: 1-Launch Persistent DSpark Sharded Rejection Sampling + xGMI + Optional Static Epilogue
// Replaces 5 Triton kernels + 2-3 NCCL collectives + Python/epilogue ops in 1 launch (~14-18 us)!
// Grid: (SACC_GRID_WGS = 256,), Block: (512,) (8 waves x 64 lanes)
// ============================================================================
constexpr uint32_t SACC_ACCEPT_STEP = 0xFFFFFFFEu;
constexpr uint32_t SACC_BONUS_STEP  = 0xFFFFFFFFu;
constexpr int      SACC_NO_INDEX    = 0x7FFFFFFF;
constexpr float    SACC_UNIFORM_SCALE = 2.3283064365386963e-10f;

__device__ __forceinline__ float wave_max64(float v) {
  v = fmaxf(v, __shfl_xor(v, 1));
  v = fmaxf(v, __shfl_xor(v, 2));
  v = fmaxf(v, __shfl_xor(v, 4));
  v = fmaxf(v, __shfl_xor(v, 8));
  v = fmaxf(v, __shfl_xor(v, 16));
  v = fmaxf(v, __shfl_xor(v, 32));
  return v;
}

__device__ __forceinline__ uint64_t sacc_shfl_xor_u64(uint64_t v, int mask) {
  const uint32_t lo = (uint32_t)__shfl_xor((int)(uint32_t)v, mask);
  const uint32_t hi = (uint32_t)__shfl_xor((int)(uint32_t)(v >> 32), mask);
  return ((uint64_t)hi << 32) | lo;
}

__device__ __forceinline__ uint64_t sacc_wave_max_u64(uint64_t v) {
  v = max(v, sacc_shfl_xor_u64(v, 1));
  v = max(v, sacc_shfl_xor_u64(v, 2));
  v = max(v, sacc_shfl_xor_u64(v, 4));
  v = max(v, sacc_shfl_xor_u64(v, 8));
  v = max(v, sacc_shfl_xor_u64(v, 16));
  v = max(v, sacc_shfl_xor_u64(v, 32));
  return v;
}

__device__ __forceinline__ uint64_t sacc_encode_cand(float val, int global_idx) {
  const uint32_t u = __float_as_uint(val);
  const uint32_t abs_u = u & 0x7fffffffu;
  const uint32_t signed_ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  const uint32_t non_nan_ord = (abs_u == 0u) ? 0x80000000u : signed_ord;
  const uint32_t ord = (abs_u > 0x7f800000u) ? 0xffffffffu : non_nan_ord;
  return ((uint64_t)ord << 32) | (uint32_t)(~global_idx);
}

__device__ __forceinline__ int sacc_decode_idx(uint64_t enc) {
  return (enc == 0ull) ? SACC_NO_INDEX : (int)(~(uint32_t)(enc & 0xffffffffull));
}

// Matches Triton triton/language/random.py:uint_to_uniform_float(uint32) bit-for-bit!
__device__ __forceinline__ float sacc_uint_to_uniform(uint32_t u) {
  int32_t x = (int32_t)u;
  x = (x < 0) ? (-x - 1) : x;
  return (float)x * 4.6566127342e-10f;
}

struct SaccPhilox4 {
  uint32_t w0, w1, w2, w3;
};

__device__ __forceinline__ SaccPhilox4 sacc_philox4x32_10(
    uint64_t key, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) {
  uint32_t k0 = (uint32_t)(key & 0xffffffffull);
  uint32_t k1 = (uint32_t)(key >> 32);
#pragma nounroll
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
  return {c0, c1, c2, c3};
}

__device__ __forceinline__ float sacc_safe_exp_sub(float x, float ref) {
  return (x == -INFINITY) ? 0.0f : expf(x - ref);
}

template <bool TARGET_FP32>
__device__ __forceinline__ float sacc_load_target_scalar(
    const void* __restrict__ target_logits, int64_t row_off, int j) {
  if constexpr (TARGET_FP32) {
    return reinterpret_cast<const float*>(target_logits)[row_off + j];
  } else {
    return bf2f(reinterpret_cast<const uint16_t*>(target_logits)[row_off + j]);
  }
}

// WG0 helper for Phase 2: reduce Phase-1 partials, xGMI All-Gather #1 of stats[rows, 6],
// compute accepted[b]/capped[b]/fixed[b], and broadcast bonus-row stats to all WGs.
template <bool TARGET_FP32>
__device__ __forceinline__ void sacc_wg0_phase2(
    const DsparkShardedAcceptXgmiParams* __restrict__ pp,
    unsigned ep,
    int par,
    int n_chunks,
    int active_p1_wgs,
    int tid,
    int wave,
    int lane,
    uint32_t offset_u32,
    int32_t s_accepted[SACC_MAX_BS],
    int32_t s_capped[SACC_MAX_BS],
    int32_t s_fixed[SACC_MAX_BS],
    float s_b_tm[SACC_MAX_BS],
    float s_b_ts[SACC_MAX_BS],
    float s_b_dm[SACC_MAX_BS],
    float s_b_ds[SACC_MAX_BS],
    float s_loc_stats[SACC_MAX_ROWS][6]) {
  const int bs = pp->bs;
  const int slots = pp->slots;
  const int gamma = pp->gamma;
  const int rows = bs * slots;
  const int tp = pp->tp;
  const int rank = pp->rank;
  const bool do_ar = (pp->skip_ar == 0 && tp > 1);

  unsigned* const flg = pp->flags + (size_t)par * SACC_FLG_STRIDE;
  const auto r_flg = rsrc(flg);
  const float* const p1_part = reinterpret_cast<const float*>(
      pp->scratch + (size_t)par * SACC_SCRATCH_PAR);
  const auto r_p1 = rsrc(p1_part);

  // 1. Poll all Phase-1 WGs (1..active_p1_wgs-1) in parallel
  if (tid > 0 && tid < active_p1_wgs) {
    const uint32_t foff = (uint32_t)((SACC_FLG_WG1_DONE + tid) * 4);
    unsigned f = (unsigned)BLD1(r_flg, foff, A_SC1);
    for (int spin = 0; f != ep; spin++) {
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

  // 2. Online single-pass reduction of chunk partials per row r in [0..rows-1]
  //    (1 A_SC1 load per chunk instead of 2 passes!)
  if (tid < rows) {
    const int r = tid;
    const int b = r / slots;
    const int i = r - b * slots;
    const bool has_x = (i < slots - 1);
    const float inv_t = 1.0f / fmaxf(pp->temperatures[b], 1e-5f);

    float tm = -INFINITY, ts = 0.0f;
    float dm = -INFINITY, ds = 0.0f;
    for (int ch = 0; ch < n_chunks; ch++) {
      const uint32_t off = (uint32_t)(((r * n_chunks + ch) * 4) * 4);
      const v4f pk = __builtin_bit_cast(v4f, BLD(r_p1, off, A_SC1));
      const float ntm = fmaxf(tm, pk.x);
      const float tref = (ntm == -INFINITY) ? 0.0f : ntm;
      ts = ts * sacc_safe_exp_sub(tm, tref) + pk.y * sacc_safe_exp_sub(pk.x, tref);
      tm = ntm;
      if (has_x) {
        const float ndm = fmaxf(dm, pk.z);
        const float dref = (ndm == -INFINITY) ? 0.0f : ndm;
        ds = ds * sacc_safe_exp_sub(dm, dref) + pk.w * sacc_safe_exp_sub(pk.z, dref);
        dm = ndm;
      }
    }
    float tx = -INFINITY;
    float dx = -INFINITY;
    if (has_x) {
      const int64_t cand_id = load_idx_any(
          pp->candidates, (int64_t)b * (int64_t)pp->cand_stride + (i + 1), pp->cand_i64);
      const int64_t x_loc = cand_id - (int64_t)pp->vocab_start;
      if (x_loc >= 0 && x_loc < (int64_t)pp->width) {
        const int64_t t_row = (int64_t)r * pp->target_stride + pp->target_off;
        tx = sacc_load_target_scalar<TARGET_FP32>(pp->target_logits, t_row, (int)x_loc) * inv_t;
        const int64_t d_row = (int64_t)(b * gamma + i) * (int64_t)pp->padded;
        dx = pp->draft_logits[d_row + x_loc] * inv_t;
      }
    }
    s_loc_stats[r][0] = tm;
    s_loc_stats[r][1] = ts;
    s_loc_stats[r][2] = tx;
    s_loc_stats[r][3] = dm;
    s_loc_stats[r][4] = ds;
    s_loc_stats[r][5] = dx;
  }
  bar();

  // 3. xGMI All-Gather #1 of stats[rows, 6] (remote-only, zero self-IPC!)
  const int ipc_slot = (int)(ep & (unsigned)IPC_SLOT_MASK);
  const int n_floats = rows * 6;
  const float* const loc_flat = &s_loc_stats[0][0];
  if (do_ar) {
    const uint32_t base_off = (uint32_t)(
        ipc_slot * SACC_SLOT_BYTES + rank * SACC_PEER_STRIDE);
    // Cooperatively push all rows*6 floats (<= 864 floats) to remote peers across 512 threads!
#pragma nounroll
    for (int peer = 0; peer < tp; peer++) {
      if (peer != rank) {
        const auto r_peer = rsrc(pp->ipc[peer] + SACC_IPC_OFF);
        for (int idx = tid; idx < n_floats; idx += SACC_BLOCK_THREADS) {
          BST1((int)__float_as_uint(loc_flat[idx]), r_peer, base_off + (uint32_t)(idx * 4), A_SYS);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) {
      const uint32_t foff = base_off + (uint32_t)SACC_P1_FLAG_OFF;
#pragma nounroll
      for (int peer = 0; peer < tp; peer++) {
        if (peer != rank) {
          BST1((int)ep, rsrc(pp->ipc[peer] + SACC_IPC_OFF), foff, A_SYS);
        }
      }
    }
    if (tid < tp && tid != rank) {
      const auto r_self = rsrc(pp->ipc[rank] + SACC_IPC_OFF);
      const uint32_t foff = (uint32_t)(
          ipc_slot * SACC_SLOT_BYTES + tid * SACC_PEER_STRIDE + SACC_P1_FLAG_OFF);
      unsigned f = (unsigned)BLD1(r_self, foff, A_SYS);
      for (int spin = 0; f != ep; spin++) {
        if (spin > (1 << 22)) {
          trip_ctl(pp->ctl, __LINE__);
          break;
        }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_self, foff, A_SYS);
      }
    }
    bar();
  }

  // 4. Merge stats across all ranks per row r (tid < rows) -> store merged into s_loc_stats
  //    s_loc_stats[r] = {t_m, t_s, p_x, d_m, d_s, q_x}
  if (tid < rows) {
    const int r = tid;
    float tm_big = -INFINITY, ts_sum = 0.0f;
    float dm_big = -INFINITY, ds_sum = 0.0f;
    float tx_max = -INFINITY;
    float dx_max = -INFINITY;
    const auto r_self = do_ar ? rsrc(pp->ipc[rank] + SACC_IPC_OFF) : rsrc(pp->ctl);
    const int eff_tp = do_ar ? tp : 1;
    for (int src = 0; src < eff_tp; src++) {
      float s0, s1, s2, s3, s4, s5;
      if (!do_ar || src == rank) {
        s0 = s_loc_stats[r][0];
        s1 = s_loc_stats[r][1];
        s2 = s_loc_stats[r][2];
        s3 = s_loc_stats[r][3];
        s4 = s_loc_stats[r][4];
        s5 = s_loc_stats[r][5];
      } else {
        const uint32_t off = (uint32_t)(
            ipc_slot * SACC_SLOT_BYTES + src * SACC_PEER_STRIDE + r * 24);
        const v2i p01 = BLD2(r_self, off + 0, A_SYS);
        const v2i p23 = BLD2(r_self, off + 8, A_SYS);
        const v2i p45 = BLD2(r_self, off + 16, A_SYS);
        s0 = __uint_as_float((uint32_t)p01.x);
        s1 = __uint_as_float((uint32_t)p01.y);
        s2 = __uint_as_float((uint32_t)p23.x);
        s3 = __uint_as_float((uint32_t)p23.y);
        s4 = __uint_as_float((uint32_t)p45.x);
        s5 = __uint_as_float((uint32_t)p45.y);
      }
      const float ntm = fmaxf(tm_big, s0);
      const float tref = (ntm == -INFINITY) ? 0.0f : ntm;
      ts_sum = ts_sum * sacc_safe_exp_sub(tm_big, tref) + s1 * sacc_safe_exp_sub(s0, tref);
      tm_big = ntm;

      const float ndm = fmaxf(dm_big, s3);
      const float dref = (ndm == -INFINITY) ? 0.0f : ndm;
      ds_sum = ds_sum * sacc_safe_exp_sub(dm_big, dref) + s4 * sacc_safe_exp_sub(s3, dref);
      dm_big = ndm;

      tx_max = fmaxf(tx_max, s2);
      dx_max = fmaxf(dx_max, s5);
    }
    const float p_x = sacc_safe_exp_sub(tx_max, tm_big) / ts_sum;
    const float q_x = sacc_safe_exp_sub(dx_max, dm_big) / ds_sum;
    s_loc_stats[r][0] = tm_big;
    s_loc_stats[r][1] = ts_sum;
    s_loc_stats[r][2] = p_x;
    s_loc_stats[r][3] = dm_big;
    s_loc_stats[r][4] = ds_sum;
    s_loc_stats[r][5] = q_x;
  }
  bar();

  // 5. Wave 0: per-request rejection decision + broadcast bonus-row stats to flags[]!
  if (wave == 0) {
    if (lane < bs) {
      const int b = lane;
      int32_t accepted = slots - 1;
      for (int s = 0; s < slots - 1; s++) {
        const int r = b * slots + s;
        const float p_x = s_loc_stats[r][2];
        const float q_x = s_loc_stats[r][5];
        const SaccPhilox4 ph = sacc_philox4x32_10(
            pp->philox_key, (uint32_t)s, (uint32_t)b, SACC_ACCEPT_STEP, offset_u32);
        const float u_f = sacc_uint_to_uniform(ph.w0);
        const bool ok = (q_x > 0.0f) && (u_f * q_x < p_x);
        if (!ok) {
          accepted = s;
          break;
        }
      }
      int32_t capped = accepted;
      if (pp->has_cutoff && pp->verify_lens != nullptr) {
        const int32_t vl_m1 = (int32_t)load_idx_any(pp->verify_lens, b, pp->verify_i64) - 1;
        if (vl_m1 < capped) capped = vl_m1;
      }
      int32_t fixed = -1;
      if (capped < accepted) {
        fixed = (int32_t)load_idx_any(
            pp->candidates, (int64_t)b * (int64_t)pp->cand_stride + (capped + 1), pp->cand_i64);
      }
      s_accepted[b] = accepted;
      s_capped[b] = capped;
      s_fixed[b] = fixed;

      const int r_acc = b * slots + accepted;
      const float tm = s_loc_stats[r_acc][0];
      const float ts = s_loc_stats[r_acc][1];
      const float dm = s_loc_stats[r_acc][3];
      const float ds = s_loc_stats[r_acc][4];
      s_b_tm[b] = tm;
      s_b_ts[b] = ts;
      s_b_dm[b] = dm;
      s_b_ds[b] = ds;

      // Broadcast to other WGs via flg[SACC_FLG_BCAST_OFF..]
      BST1(accepted, r_flg, (uint32_t)((SACC_FLG_BCAST_OFF + b) * 4), A_SC1);
      const int fbase = SACC_FLG_BCAST_OFF + SACC_MAX_BS + b * 4;
      BST1((int)__float_as_uint(tm), r_flg, (uint32_t)((fbase + 0) * 4), A_SC1);
      BST1((int)__float_as_uint(ts), r_flg, (uint32_t)((fbase + 1) * 4), A_SC1);
      BST1((int)__float_as_uint(dm), r_flg, (uint32_t)((fbase + 2) * 4), A_SC1);
      BST1((int)__float_as_uint(ds), r_flg, (uint32_t)((fbase + 3) * 4), A_SC1);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    // Signal 8 XCD-striped ready flags so all other WGs wake up for Phase 3!
    if (lane < 8) {
      BST1((int)ep, r_flg, (uint32_t)((SACC_FLG_RDY_BASE + lane * 16) * 4), A_SC1);
    }
  }
}

// WG0 helper for Phase 4: reduce Phase-3 WG winners, xGMI All-Gather #2 of bs u64 winners,
// write core outputs + optional fused static epilogue, and advance ctl[0]!
__device__ __forceinline__ void sacc_wg0_phase4_and_epilogue(
    const DsparkShardedAcceptXgmiParams* __restrict__ pp,
    unsigned ep,
    int par,
    int active_p3_wgs,
    int p3_chunks,
    int tid,
    int wave,
    int lane,
    const int32_t s_accepted[SACC_MAX_BS],
    const int32_t s_capped[SACC_MAX_BS],
    const int32_t s_fixed[SACC_MAX_BS],
    uint64_t s_loc_win[SACC_MAX_BS]) {
  const int bs = pp->bs;
  const int slots = pp->slots;
  const int gamma = slots - 1;
  const int tp = pp->tp;
  const int rank = pp->rank;
  const bool do_ar = (pp->skip_ar == 0 && tp > 1);

  unsigned* const flg = pp->flags + (size_t)par * SACC_FLG_STRIDE;
  const auto r_flg = rsrc(flg);
  const uint32_t* const p3_part = pp->scratch + (size_t)par * SACC_SCRATCH_PAR + SACC_P1_PART_U32;
  const auto r_p3 = rsrc(p3_part);

  // 1. Poll all Phase-3 WGs (1..active_p3_wgs-1) in parallel
  if (tid > 0 && tid < active_p3_wgs) {
    const uint32_t foff = (uint32_t)((SACC_FLG_WG3_DONE + tid) * 4);
    unsigned f = (unsigned)BLD1(r_flg, foff, A_SC1);
    for (int spin = 0; f != ep; spin++) {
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

  // 2. Parallel per-request reduction across 8 waves (only p3_chunks entries per request!)
  for (int b = wave; b < bs; b += SACC_NUM_WAVES) {
    uint64_t mx = 0ull;
    for (int g = lane; g < p3_chunks; g += 64) {
      const v2i pk = BLD2(r_p3, (uint32_t)((b * SACC_GRID_WGS + g) * 8), A_SC1);
      const uint64_t v = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
      mx = max(mx, v);
    }
    mx = sacc_wave_max_u64(mx);
    if (lane == 0) {
      s_loc_win[b] = mx;
    }
  }
  bar();

  __shared__ int32_t s_gated_commit[SACC_MAX_BS];
  __shared__ int64_t s_req_slot[SACC_MAX_BS];

  // 3. Wave 0: xGMI All-Gather #2 of bs u64 winners + core outputs + Stage 1-3 epilogue
  if (wave == 0) {
    uint64_t glob_win = (lane < bs) ? s_loc_win[lane] : 0ull;
    if (do_ar) {
      const int ipc_slot = (int)(ep & (unsigned)IPC_SLOT_MASK);
      const uint32_t base_off = (uint32_t)(
          ipc_slot * SACC_SLOT_BYTES + rank * SACC_PEER_STRIDE + SACC_P2_OFF);
      if (lane < bs) {
        const v2i pk = {(int)(uint32_t)glob_win, (int)(uint32_t)(glob_win >> 32)};
#pragma nounroll
        for (int peer = 0; peer < tp; peer++) {
          if (peer != rank) {
            __builtin_amdgcn_raw_buffer_store_b64(
                pk, rsrc(pp->ipc[peer] + SACC_IPC_OFF), base_off + (uint32_t)(lane * 8), 0, A_SYS);
          }
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) {
        const uint32_t foff = (uint32_t)(
            ipc_slot * SACC_SLOT_BYTES + rank * SACC_PEER_STRIDE + SACC_P2_FLAG_OFF);
#pragma nounroll
        for (int peer = 0; peer < tp; peer++) {
          if (peer != rank) {
            BST1((int)ep, rsrc(pp->ipc[peer] + SACC_IPC_OFF), foff, A_SYS);
          }
        }
      }
      const auto r_self = rsrc(pp->ipc[rank] + SACC_IPC_OFF);
      if (lane < tp && lane != rank) {
        const uint32_t foff = (uint32_t)(
            ipc_slot * SACC_SLOT_BYTES + lane * SACC_PEER_STRIDE + SACC_P2_FLAG_OFF);
        unsigned f = (unsigned)BLD1(r_self, foff, A_SYS);
        for (int spin = 0; f != ep; spin++) {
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
#pragma nounroll
        for (int src = 0; src < tp; src++) {
          if (src != rank) {
            const uint32_t soff = (uint32_t)(
                ipc_slot * SACC_SLOT_BYTES + src * SACC_PEER_STRIDE + SACC_P2_OFF + lane * 8);
            const v2i pk = BLD2(r_self, soff, A_SYS);
            const uint64_t v = ((uint64_t)(uint32_t)pk.y << 32) | (uint32_t)pk.x;
            glob_win = max(glob_win, v);
          }
        }
      }
    }

    const int32_t gate_val = (pp->gate != nullptr) ? pp->gate[0] : 1;
    if (lane < bs) {
      const int b = lane;
      const int32_t correct = s_capped[b];
      const int32_t cap_trim = s_accepted[b] - correct;
      const int32_t fixed = s_fixed[b];
      const int64_t bonus = (fixed >= 0) ? (int64_t)fixed : (int64_t)sacc_decode_idx(glob_win);

      store_idx_any(pp->correct_len_out, b, (int64_t)correct, pp->correct_out_i64);
      pp->bonus_out[b] = bonus;
      pp->cap_trim_lens_out[b] = cap_trim;

      if (pp->commit_lens_out != nullptr) {
        const int32_t commit = correct + 1;
        const int64_t prefix = load_idx_any(pp->seq_lens, b, pp->seq_i64);
        const int64_t new_seq = prefix + (int64_t)commit;
        const int64_t cand_row = (int64_t)b * (int64_t)pp->cand_stride;

        pp->commit_lens_out[b] = commit;
        store_idx_any(pp->new_seq_lens_out, b, new_seq, pp->new_seq_out_i64);
        if (pp->block_accept_lens_out != nullptr) {
          pp->block_accept_lens_out[b] = commit + cap_trim;
        }
        int64_t* out_row = pp->out_tokens_out + (int64_t)b * (int64_t)pp->out_tokens_stride;
        for (int k = 0; k < slots; k++) {
          int64_t tok;
          if (k == correct) {
            tok = bonus;
          } else if (k < gamma) {
            tok = load_idx_any(pp->candidates, cand_row + 1 + k, pp->cand_i64);
          } else {
            tok = 0;
          }
          out_row[k] = tok;
        }
        const int64_t vlen = (pp->verify_lens != nullptr)
            ? load_idx_any(pp->verify_lens, b, pp->verify_i64)
            : (int64_t)slots;
        const int32_t vlen32 = (int32_t)vlen;
        const int32_t gated_commit = ((commit < vlen32) ? commit : vlen32) * gate_val;
        s_gated_commit[b] = gated_commit;
        if (pp->gated_commit_lens_out != nullptr) {
          pp->gated_commit_lens_out[b] = gated_commit;
        }
        int64_t req_slot = 0;
        if (pp->req_pool_indices != nullptr) {
          req_slot = load_idx_any(pp->req_pool_indices, b, pp->req_pool_i64);
        }
        s_req_slot[b] = req_slot;

        // Optional engram_commit_history
        if (pp->engram_history != nullptr && pp->engram_history_width > 0) {
          if (vlen != 0 && gate_val != 0) {
            const int w = pp->engram_history_width;
            const int64_t h_base = req_slot * (int64_t)pp->engram_history_stride;
            for (int col = 0; col < w; col++) {
              const int src_col = commit + col;
              const int64_t val = (src_col < w)
                  ? load_idx_any(pp->engram_history, h_base + src_col, pp->engram_i64)
                  : load_idx_any(pp->candidates, cand_row + (src_col - w), pp->cand_i64);
              store_idx_any(pp->engram_history, h_base + col, val, pp->engram_i64);
            }
          }
        }
        // Optional future_relay scatter
        if (pp->relay_new_seq_lens != nullptr) {
          store_idx_any(pp->relay_new_seq_lens, req_slot, new_seq, pp->relay_seq_i64);
        }
        if (pp->relay_output_tokens != nullptr) {
          pp->relay_output_tokens[req_slot] = bonus;
        }
      }
    }
  }

  // Stage 4: Optional deferred_commit.stage (cooperatively across all 512 threads)
  if (pp->commit_lens_out != nullptr && pp->stage_cache_loc_dst != nullptr) {
    bar();
    const int n_rows = bs * slots;
    for (int i = tid; i < n_rows; i += SACC_BLOCK_THREADS) {
      pp->stage_cache_loc_dst[i] = load_idx_any(pp->stage_cache_loc_src, i, pp->stage_loc_i64);
      pp->stage_positions_dst[i] = load_idx_any(pp->stage_positions_src, i, pp->stage_pos_i64);
      if (pp->stage_state_slot_dst != nullptr) {
        const int row_r = i / slots;
        pp->stage_state_slot_dst[i] = s_req_slot[row_r];
      }
    }
    for (int q = tid; q < pp->stage_max_bs; q += SACC_BLOCK_THREADS) {
      pp->stage_commit_lens_dst[q] = (q < bs) ? s_gated_commit[q] : 0;
    }
  }

  // Advance ctl[0] epoch only after all stores and all WGs have read ctl[0] (proven by Phase 1+3 flags)
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) {
    BST1((int)(ep + 1u), rsrc(pp->ctl), 0, A_SC1);
  }
}

template <bool TARGET_FP32>
__global__ void __launch_bounds__(SACC_BLOCK_THREADS, 1)
dsv41_dspark_sharded_accept_xgmi_kernel(DsparkShardedAcceptXgmiParams p) {
  __shared__ DsparkShardedAcceptXgmiParams s_p;
  __shared__ unsigned s_ep;
  __shared__ uint32_t s_offset_u32;
  __shared__ float s_w_tm[SACC_NUM_WAVES];
  __shared__ float s_w_ts[SACC_NUM_WAVES];
  __shared__ float s_w_dm[SACC_NUM_WAVES];
  __shared__ float s_w_ds[SACC_NUM_WAVES];
  __shared__ int32_t s_accepted[SACC_MAX_BS];
  __shared__ int32_t s_capped[SACC_MAX_BS];
  __shared__ int32_t s_fixed[SACC_MAX_BS];
  __shared__ float s_b_tm[SACC_MAX_BS];
  __shared__ float s_b_ts[SACC_MAX_BS];
  __shared__ float s_b_dm[SACC_MAX_BS];
  __shared__ float s_b_ds[SACC_MAX_BS];
  __shared__ float s_inv_t[SACC_MAX_BS];
  __shared__ uint64_t s_wbest[SACC_NUM_WAVES][SACC_MAX_BS];
  __shared__ uint64_t s_loc_win[SACC_MAX_BS];
  // Only WG0 uses s_loc_stats (144 * 6 * 4 = 3456 B)
  __shared__ float s_loc_stats[SACC_MAX_ROWS][6];

  const int bid = blockIdx.x;
  const int G = gridDim.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  // Copy params & read epoch + Philox offset into LDS once
  {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(&p);
    uint32_t* dst = reinterpret_cast<uint32_t*>(&s_p);
    constexpr int n_u32 = (int)(sizeof(DsparkShardedAcceptXgmiParams) / 4);
    for (int i = tid; i < n_u32; i += SACC_BLOCK_THREADS) {
      dst[i] = src[i];
    }
    if (tid == 0) {
      s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      s_offset_u32 = (uint32_t)(p.offset_ptr[0] & 0xFFFFFFFFll);
    }
    if (tid < p.bs) {
      s_inv_t[tid] = 1.0f / fmaxf(p.temperatures[tid], 1e-5f);
    }
  }
  bar();

  const unsigned ep = s_ep;
  const int par = (int)(ep & 1u);
  const int bs = s_p.bs;
  const int slots = s_p.slots;
  const int gamma = s_p.gamma;
  const int rows = bs * slots;
  const int width = s_p.width;
  const int padded = s_p.padded;
  const int vocab_start = s_p.vocab_start;
  const int n_quads = (width + 3) >> 2;
  const uint32_t offset_u32 = s_offset_u32;

  unsigned* const flg = s_p.flags + (size_t)par * SACC_FLG_STRIDE;
  const auto r_flg = rsrc(flg);

  // Partition Phase 1 across WGs: n_chunks per row so total active_p1_wgs = rows * n_chunks <= G
  int n_chunks = G / rows;
  if (n_chunks < 1) n_chunks = 1;
  if (n_chunks > 16) n_chunks = 16;
  const int active_p1_wgs = rows * n_chunks;

  // ==========================================================================
  // PHASE 1: Parallel Stats (t_m, t_s, d_m, d_s) over target & draft shards
  // ==========================================================================
  if (bid < active_p1_wgs) {
    const int r = bid / n_chunks;
    const int ch = bid - r * n_chunks;
    const int b = r / slots;
    const int i = r - b * slots;
    const bool has_x = (i < slots - 1);
    const float inv_t = s_inv_t[b];

    const int q_per = (n_quads + n_chunks - 1) / n_chunks;
    const int q_start = ch * q_per;
    const int q_end = min(q_start + q_per, n_quads);
    const int q_len = q_end - q_start;

    const int64_t t_row_off = (int64_t)r * s_p.target_stride + s_p.target_off;
    const int64_t d_row_off = (int64_t)(b * gamma + i) * (int64_t)padded;
    const float* d_ptr = s_p.draft_logits + d_row_off;

    float loc_tm = -INFINITY, loc_ts = 0.0f;
    float loc_dm = -INFINITY, loc_ds = 0.0f;

    const bool fast_q = (q_len > 0) && (((q_end - 1) << 2) + 3 < width);
    if (fast_q && q_len <= SACC_BLOCK_THREADS) {
      if (tid < q_len) {
        const int j0 = (q_start + tid) << 2;
        float t0, t1, t2, t3;
        if constexpr (TARGET_FP32) {
          const v4f pk = *reinterpret_cast<const v4f*>(
              reinterpret_cast<const float*>(s_p.target_logits) + t_row_off + j0);
          t0 = pk.x * inv_t; t1 = pk.y * inv_t; t2 = pk.z * inv_t; t3 = pk.w * inv_t;
        } else {
          const v2i pk = *reinterpret_cast<const v2i*>(
              reinterpret_cast<const uint16_t*>(s_p.target_logits) + t_row_off + j0);
          const uint32_t u0 = (uint32_t)pk.x;
          const uint32_t u1 = (uint32_t)pk.y;
          t0 = bf2f(u0 & 0xFFFFu) * inv_t;
          t1 = bf2f(u0 >> 16) * inv_t;
          t2 = bf2f(u1 & 0xFFFFu) * inv_t;
          t3 = bf2f(u1 >> 16) * inv_t;
        }
        loc_tm = fmaxf(fmaxf(t0, t1), fmaxf(t2, t3));
        const float tref = (loc_tm == -INFINITY) ? 0.0f : loc_tm;
        loc_ts = __expf(t0 - tref) + __expf(t1 - tref) + __expf(t2 - tref) + __expf(t3 - tref);
        if (has_x) {
          const v4f dpk = *reinterpret_cast<const v4f*>(d_ptr + j0);
          const float d0 = dpk.x * inv_t, d1 = dpk.y * inv_t, d2 = dpk.z * inv_t, d3 = dpk.w * inv_t;
          loc_dm = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
          const float dref = (loc_dm == -INFINITY) ? 0.0f : loc_dm;
          loc_ds = __expf(d0 - dref) + __expf(d1 - dref) + __expf(d2 - dref) + __expf(d3 - dref);
        }
      }
    } else if (fast_q) {
      if (q_len <= 2 * SACC_BLOCK_THREADS) {
        const int q0 = q_start + tid;
        const int q1 = q0 + SACC_BLOCK_THREADS;
        float t0 = -INFINITY, t1 = -INFINITY, t2 = -INFINITY, t3 = -INFINITY;
        float t4 = -INFINITY, t5 = -INFINITY, t6 = -INFINITY, t7 = -INFINITY;
        float d0 = -INFINITY, d1 = -INFINITY, d2 = -INFINITY, d3 = -INFINITY;
        float d4 = -INFINITY, d5 = -INFINITY, d6 = -INFINITY, d7 = -INFINITY;
        if (q0 < q_end) {
          const int j0 = q0 << 2;
          if constexpr (TARGET_FP32) {
            const v4f pk = *reinterpret_cast<const v4f*>(
                reinterpret_cast<const float*>(s_p.target_logits) + t_row_off + j0);
            t0 = pk.x * inv_t; t1 = pk.y * inv_t; t2 = pk.z * inv_t; t3 = pk.w * inv_t;
          } else {
            const v2i pk = *reinterpret_cast<const v2i*>(
                reinterpret_cast<const uint16_t*>(s_p.target_logits) + t_row_off + j0);
            const uint32_t u0 = (uint32_t)pk.x, u1 = (uint32_t)pk.y;
            t0 = bf2f(u0 & 0xFFFFu) * inv_t; t1 = bf2f(u0 >> 16) * inv_t;
            t2 = bf2f(u1 & 0xFFFFu) * inv_t; t3 = bf2f(u1 >> 16) * inv_t;
          }
          if (has_x) {
            const v4f dpk = *reinterpret_cast<const v4f*>(d_ptr + j0);
            d0 = dpk.x * inv_t; d1 = dpk.y * inv_t; d2 = dpk.z * inv_t; d3 = dpk.w * inv_t;
          }
        }
        if (q1 < q_end) {
          const int j1 = q1 << 2;
          if constexpr (TARGET_FP32) {
            const v4f pk = *reinterpret_cast<const v4f*>(
                reinterpret_cast<const float*>(s_p.target_logits) + t_row_off + j1);
            t4 = pk.x * inv_t; t5 = pk.y * inv_t; t6 = pk.z * inv_t; t7 = pk.w * inv_t;
          } else {
            const v2i pk = *reinterpret_cast<const v2i*>(
                reinterpret_cast<const uint16_t*>(s_p.target_logits) + t_row_off + j1);
            const uint32_t u0 = (uint32_t)pk.x, u1 = (uint32_t)pk.y;
            t4 = bf2f(u0 & 0xFFFFu) * inv_t; t5 = bf2f(u0 >> 16) * inv_t;
            t6 = bf2f(u1 & 0xFFFFu) * inv_t; t7 = bf2f(u1 >> 16) * inv_t;
          }
          if (has_x) {
            const v4f dpk = *reinterpret_cast<const v4f*>(d_ptr + j1);
            d4 = dpk.x * inv_t; d5 = dpk.y * inv_t; d6 = dpk.z * inv_t; d7 = dpk.w * inv_t;
          }
        }
        loc_tm = fmaxf(fmaxf(fmaxf(t0, t1), fmaxf(t2, t3)), fmaxf(fmaxf(t4, t5), fmaxf(t6, t7)));
        const float tref = (loc_tm == -INFINITY) ? 0.0f : loc_tm;
        if (q0 < q_end) loc_ts += __expf(t0 - tref) + __expf(t1 - tref) + __expf(t2 - tref) + __expf(t3 - tref);
        if (q1 < q_end) loc_ts += __expf(t4 - tref) + __expf(t5 - tref) + __expf(t6 - tref) + __expf(t7 - tref);
        if (has_x) {
          loc_dm = fmaxf(fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)), fmaxf(fmaxf(d4, d5), fmaxf(d6, d7)));
          const float dref = (loc_dm == -INFINITY) ? 0.0f : loc_dm;
          if (q0 < q_end) loc_ds += __expf(d0 - dref) + __expf(d1 - dref) + __expf(d2 - dref) + __expf(d3 - dref);
          if (q1 < q_end) loc_ds += __expf(d4 - dref) + __expf(d5 - dref) + __expf(d6 - dref) + __expf(d7 - dref);
        }
      } else {
        for (int q = q_start + tid; q < q_end; q += SACC_BLOCK_THREADS) {
          const int j0 = q << 2;
          float t0, t1, t2, t3;
          if constexpr (TARGET_FP32) {
            const v4f pk = *reinterpret_cast<const v4f*>(
                reinterpret_cast<const float*>(s_p.target_logits) + t_row_off + j0);
            t0 = pk.x * inv_t; t1 = pk.y * inv_t; t2 = pk.z * inv_t; t3 = pk.w * inv_t;
          } else {
            const v2i pk = *reinterpret_cast<const v2i*>(
                reinterpret_cast<const uint16_t*>(s_p.target_logits) + t_row_off + j0);
            const uint32_t u0 = (uint32_t)pk.x;
            const uint32_t u1 = (uint32_t)pk.y;
            t0 = bf2f(u0 & 0xFFFFu) * inv_t;
            t1 = bf2f(u0 >> 16) * inv_t;
            t2 = bf2f(u1 & 0xFFFFu) * inv_t;
            t3 = bf2f(u1 >> 16) * inv_t;
          }
          const float tm4 = fmaxf(fmaxf(t0, t1), fmaxf(t2, t3));
          const float new_tm = fmaxf(loc_tm, tm4);
          const float tref = (new_tm == -INFINITY) ? 0.0f : new_tm;
          loc_ts = loc_ts * sacc_safe_exp_sub(loc_tm, tref)
                 + expf(t0 - tref) + expf(t1 - tref) + expf(t2 - tref) + expf(t3 - tref);
          loc_tm = new_tm;

          if (has_x) {
            const v4f dpk = *reinterpret_cast<const v4f*>(d_ptr + j0);
            const float d0 = dpk.x * inv_t, d1 = dpk.y * inv_t, d2 = dpk.z * inv_t, d3 = dpk.w * inv_t;
            const float dm4 = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
            const float new_dm = fmaxf(loc_dm, dm4);
            const float dref = (new_dm == -INFINITY) ? 0.0f : new_dm;
            loc_ds = loc_ds * sacc_safe_exp_sub(loc_dm, dref)
                   + expf(d0 - dref) + expf(d1 - dref) + expf(d2 - dref) + expf(d3 - dref);
            loc_dm = new_dm;
          }
        }
      }
    } else {
      for (int q = q_start + tid; q < q_end; q += SACC_BLOCK_THREADS) {
        const int j0 = q << 2;
        float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float dv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (j0 + 3 < width) {
          if constexpr (TARGET_FP32) {
            const v4f pk = *reinterpret_cast<const v4f*>(
                reinterpret_cast<const float*>(s_p.target_logits) + t_row_off + j0);
            tv[0] = pk.x * inv_t; tv[1] = pk.y * inv_t; tv[2] = pk.z * inv_t; tv[3] = pk.w * inv_t;
          } else {
            const v2i pk = *reinterpret_cast<const v2i*>(
                reinterpret_cast<const uint16_t*>(s_p.target_logits) + t_row_off + j0);
            const uint32_t u0 = (uint32_t)pk.x;
            const uint32_t u1 = (uint32_t)pk.y;
            tv[0] = bf2f(u0 & 0xFFFFu) * inv_t;
            tv[1] = bf2f(u0 >> 16) * inv_t;
            tv[2] = bf2f(u1 & 0xFFFFu) * inv_t;
            tv[3] = bf2f(u1 >> 16) * inv_t;
          }
          if (has_x) {
            const v4f dpk = *reinterpret_cast<const v4f*>(d_ptr + j0);
            dv[0] = dpk.x * inv_t; dv[1] = dpk.y * inv_t; dv[2] = dpk.z * inv_t; dv[3] = dpk.w * inv_t;
          }
        } else {
#pragma unroll
          for (int k = 0; k < 4; k++) {
            if (j0 + k < width) {
              tv[k] = sacc_load_target_scalar<TARGET_FP32>(s_p.target_logits, t_row_off, j0 + k) * inv_t;
              if (has_x) dv[k] = d_ptr[j0 + k] * inv_t;
            }
          }
        }
        const float tm4 = fmaxf(fmaxf(tv[0], tv[1]), fmaxf(tv[2], tv[3]));
        const float new_tm = fmaxf(loc_tm, tm4);
        const float tref = (new_tm == -INFINITY) ? 0.0f : new_tm;
        loc_ts = loc_ts * sacc_safe_exp_sub(loc_tm, tref)
               + sacc_safe_exp_sub(tv[0], tref)
               + sacc_safe_exp_sub(tv[1], tref)
               + sacc_safe_exp_sub(tv[2], tref)
               + sacc_safe_exp_sub(tv[3], tref);
        loc_tm = new_tm;
        if (has_x) {
          const float dm4 = fmaxf(fmaxf(dv[0], dv[1]), fmaxf(dv[2], dv[3]));
          const float new_dm = fmaxf(loc_dm, dm4);
          const float dref = (new_dm == -INFINITY) ? 0.0f : new_dm;
          loc_ds = loc_ds * sacc_safe_exp_sub(loc_dm, dref)
                 + sacc_safe_exp_sub(dv[0], dref)
                 + sacc_safe_exp_sub(dv[1], dref)
                 + sacc_safe_exp_sub(dv[2], dref)
                 + sacc_safe_exp_sub(dv[3], dref);
          loc_dm = new_dm;
        }
      }
    }
    // Wave reduction for target & draft (max, sum-exp)
    const float w_tm = wave_max64(loc_tm);
    const float w_tref = (w_tm == -INFINITY) ? 0.0f : w_tm;
    const float w_ts = wave_sum64(loc_ts * sacc_safe_exp_sub(loc_tm, w_tref));

    const float w_dm = has_x ? wave_max64(loc_dm) : -INFINITY;
    const float w_dref = (w_dm == -INFINITY) ? 0.0f : w_dm;
    const float w_ds = has_x ? wave_sum64(loc_ds * sacc_safe_exp_sub(loc_dm, w_dref)) : 0.0f;

    if (lane == 0) {
      s_w_tm[wave] = w_tm;
      s_w_ts[wave] = w_ts;
      s_w_dm[wave] = w_dm;
      s_w_ds[wave] = w_ds;
    }
    bar();

    if (tid == 0) {
      float g_tm = -INFINITY, g_dm = -INFINITY;
#pragma unroll
      for (int w = 0; w < SACC_NUM_WAVES; w++) {
        g_tm = fmaxf(g_tm, s_w_tm[w]);
        g_dm = fmaxf(g_dm, s_w_dm[w]);
      }
      const float gt_ref = (g_tm == -INFINITY) ? 0.0f : g_tm;
      const float gd_ref = (g_dm == -INFINITY) ? 0.0f : g_dm;
      float g_ts = 0.0f, g_ds = 0.0f;
#pragma unroll
      for (int w = 0; w < SACC_NUM_WAVES; w++) {
        g_ts += s_w_ts[w] * sacc_safe_exp_sub(s_w_tm[w], gt_ref);
        g_ds += s_w_ds[w] * sacc_safe_exp_sub(s_w_dm[w], gd_ref);
      }
      float* p1_out = reinterpret_cast<float*>(s_p.scratch + (size_t)par * SACC_SCRATCH_PAR);
      const v4f pk = {g_tm, g_ts, g_dm, g_ds};
      BST4(__builtin_bit_cast(v4i, pk), rsrc(p1_out), (uint32_t)(bid * 16), A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (bid != 0) {
        BST1((int)ep, r_flg, (uint32_t)((SACC_FLG_WG1_DONE + bid) * 4), A_SC1);
      }
    }
  }

  // ==========================================================================
  // PHASE 2: WG0 merges stats + xGMI All-Gather #1 + rejection decision + broadcast
  // ==========================================================================
  if (bid == 0) {
    sacc_wg0_phase2<TARGET_FP32>(
        &s_p, ep, par, n_chunks, active_p1_wgs, tid, wave, lane, offset_u32,
        s_accepted, s_capped, s_fixed, s_b_tm, s_b_ts, s_b_dm, s_b_ds, s_loc_stats);
    bar();
  } else {
    if (tid == 0) {
      const uint32_t roff = (uint32_t)((SACC_FLG_RDY_BASE + (bid & 7) * 16) * 4);
      unsigned rv = (unsigned)BLD1(r_flg, roff, A_SC1);
      for (int spin = 0; rv != ep; spin++) {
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
      s_accepted[tid] = (int32_t)BLD1(r_flg, (uint32_t)((SACC_FLG_BCAST_OFF + tid) * 4), A_SC1);
      const int fbase = SACC_FLG_BCAST_OFF + SACC_MAX_BS + tid * 4;
      s_b_tm[tid] = __uint_as_float((uint32_t)BLD1(r_flg, (uint32_t)((fbase + 0) * 4), A_SC1));
      s_b_ts[tid] = __uint_as_float((uint32_t)BLD1(r_flg, (uint32_t)((fbase + 1) * 4), A_SC1));
      s_b_dm[tid] = __uint_as_float((uint32_t)BLD1(r_flg, (uint32_t)((fbase + 2) * 4), A_SC1));
      s_b_ds[tid] = __uint_as_float((uint32_t)BLD1(r_flg, (uint32_t)((fbase + 3) * 4), A_SC1));
    }
    bar();
  }

  // ==========================================================================
  // PHASE 3: Parallel Bonus Gumbel-Max across all G WGs for row `accepted[b]`
  // ==========================================================================
  // Partition Phase 3 across (b, q_chunk): cap p3_chunks <= 64 so WG0 reduces in 1 wave iteration!
  int p3_chunks = G / bs;
  if (p3_chunks < 1) p3_chunks = 1;
  if (p3_chunks > 64) p3_chunks = 64;
  const int active_p3_wgs = bs * p3_chunks;
  const int quad_base_global = vocab_start >> 2;

  if (bid < active_p3_wgs) {
    const int b = bid / p3_chunks;
    const int ch = bid - b * p3_chunks;
    const int q_per = (n_quads + p3_chunks - 1) / p3_chunks;
    const int q_lo = ch * q_per;
    const int q_hi = min(q_lo + q_per, n_quads);

    const int32_t acc = s_accepted[b];
    const bool residual = (acc < slots - 1);
    const float inv_t = s_inv_t[b];
    const float tm = s_b_tm[b];
    const float inv_ts = 1.0f / s_b_ts[b];
    const float dm = s_b_dm[b];
    const float inv_ds = residual ? (1.0f / s_b_ds[b]) : 0.0f;
    const int64_t t_row_off = (int64_t)(b * slots + acc) * s_p.target_stride + s_p.target_off;
    const int64_t d_row_off = (int64_t)(b * gamma + acc) * (int64_t)padded;
    const float* d_ptr = s_p.draft_logits + d_row_off;

    uint64_t best = 0ull;
    const bool p3_fast = (q_hi > q_lo) && (((q_hi - 1) << 2) + 3 < width);
    if (p3_fast) {
      for (int q = q_lo + tid; q < q_hi; q += SACC_BLOCK_THREADS) {
        const int j0 = q << 2;
        float tv[4];
        if constexpr (TARGET_FP32) {
          const v4f pk = *reinterpret_cast<const v4f*>(
              reinterpret_cast<const float*>(s_p.target_logits) + t_row_off + j0);
          tv[0] = pk.x; tv[1] = pk.y; tv[2] = pk.z; tv[3] = pk.w;
        } else {
          const v2i pk = *reinterpret_cast<const v2i*>(
              reinterpret_cast<const uint16_t*>(s_p.target_logits) + t_row_off + j0);
          const uint32_t u0 = (uint32_t)pk.x, u1 = (uint32_t)pk.y;
          tv[0] = bf2f(u0 & 0xFFFFu); tv[1] = bf2f(u0 >> 16);
          tv[2] = bf2f(u1 & 0xFFFFu); tv[3] = bf2f(u1 >> 16);
        }
        float dv[4];
        if (residual) {
          const v4f dpk = *reinterpret_cast<const v4f*>(d_ptr + j0);
          dv[0] = dpk.x; dv[1] = dpk.y; dv[2] = dpk.z; dv[3] = dpk.w;
        }
        const SaccPhilox4 ph = sacc_philox4x32_10(
            s_p.philox_key, (uint32_t)(quad_base_global + q), (uint32_t)b, SACC_BONUS_STEP, offset_u32);
        const uint32_t pw[4] = {ph.w0, ph.w1, ph.w2, ph.w3};
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const float pv = __expf(tv[k] * inv_t - tm) * inv_ts;
          float mass = pv;
          if (residual) {
            const float qv = __expf(dv[k] * inv_t - dm) * inv_ds;
            mass = fmaxf(pv - qv, 0.0f);
          }
          float key_val = -INFINITY;
          if (mass > 0.0f) {
            const float uniform = ((float)pw[k] + 0.5f) * SACC_UNIFORM_SCALE;
            const float noise = -log1pf(-uniform);
            key_val = __logf(mass) - __logf(noise);
          }
          best = max(best, sacc_encode_cand(key_val, j0 + k + vocab_start));
        }
      }
    } else {
      for (int q = q_lo + tid; q < q_hi; q += SACC_BLOCK_THREADS) {
        const int j0 = q << 2;
        float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float dv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (j0 + 3 < width) {
          if constexpr (TARGET_FP32) {
            const v4f pk = *reinterpret_cast<const v4f*>(
                reinterpret_cast<const float*>(s_p.target_logits) + t_row_off + j0);
            tv[0] = pk.x; tv[1] = pk.y; tv[2] = pk.z; tv[3] = pk.w;
          } else {
            const v2i pk = *reinterpret_cast<const v2i*>(
                reinterpret_cast<const uint16_t*>(s_p.target_logits) + t_row_off + j0);
            const uint32_t u0 = (uint32_t)pk.x, u1 = (uint32_t)pk.y;
            tv[0] = bf2f(u0 & 0xFFFFu); tv[1] = bf2f(u0 >> 16);
            tv[2] = bf2f(u1 & 0xFFFFu); tv[3] = bf2f(u1 >> 16);
          }
          if (residual) {
            const v4f dpk = *reinterpret_cast<const v4f*>(d_ptr + j0);
            dv[0] = dpk.x; dv[1] = dpk.y; dv[2] = dpk.z; dv[3] = dpk.w;
          }
        } else {
#pragma unroll
          for (int k = 0; k < 4; k++) {
            if (j0 + k < width) {
              tv[k] = sacc_load_target_scalar<TARGET_FP32>(s_p.target_logits, t_row_off, j0 + k);
              if (residual) dv[k] = d_ptr[j0 + k];
            }
          }
        }
        const SaccPhilox4 ph = sacc_philox4x32_10(
            s_p.philox_key, (uint32_t)(quad_base_global + q), (uint32_t)b, SACC_BONUS_STEP, offset_u32);
        const uint32_t pw[4] = {ph.w0, ph.w1, ph.w2, ph.w3};
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int j = j0 + k;
          if (j < width) {
            const float pv = __expf(tv[k] * inv_t - tm) * inv_ts;
            float mass = pv;
            if (residual) {
              const float qv = __expf(dv[k] * inv_t - dm) * inv_ds;
              mass = fmaxf(pv - qv, 0.0f);
            }
            float key_val = -INFINITY;
            if (mass > 0.0f) {
              const float uniform = ((float)pw[k] + 0.5f) * SACC_UNIFORM_SCALE;
              const float noise = -log1pf(-uniform);
              key_val = __logf(mass) - __logf(noise);
            }
            best = max(best, sacc_encode_cand(key_val, j + vocab_start));
          }
        }
      }
    }

    best = sacc_wave_max_u64(best);
    if (lane == 0) {
      s_wbest[wave][0] = best;
    }
    bar();

    if (tid == 0) {
      uint64_t wg_best = s_wbest[0][0];
#pragma unroll
      for (int w = 1; w < SACC_NUM_WAVES; w++) {
        wg_best = max(wg_best, s_wbest[w][0]);
      }
      uint32_t* const p3_out = s_p.scratch + (size_t)par * SACC_SCRATCH_PAR + SACC_P1_PART_U32;
      const auto r_p3 = rsrc(p3_out);
      const v2i pk = {(int)(uint32_t)wg_best, (int)(uint32_t)(wg_best >> 32)};
      __builtin_amdgcn_raw_buffer_store_b64(
          pk, r_p3, (uint32_t)((b * SACC_GRID_WGS + ch) * 8), 0, A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (bid != 0) {
        BST1((int)ep, r_flg, (uint32_t)((SACC_FLG_WG3_DONE + bid) * 4), A_SC1);
      }
    }
  }
  // ==========================================================================
  // PHASE 4: WG0 reduces winners + xGMI All-Gather #2 + optional fused epilogue
  // ==========================================================================
  if (bid == 0) {
    sacc_wg0_phase4_and_epilogue(
        &s_p, ep, par, active_p3_wgs, p3_chunks, tid, wave, lane, s_accepted, s_capped, s_fixed, s_loc_win);
  }
}

// ============================================================================
// Kernel 9: 1-Launch Persistent Lossless T>0 Multi-Child Without-Replacement
//           Speculative Tree Rejection Sampler + xGMI All-Gather (B == 1)
// ============================================================================
// Mathematically 100% distribution-exact to sampling directly from target softmax(z/T):
//   - Supports up to W<=16 tree nodes with k<=4 without-replacement children per node.
//   - Fast path on accepted children (0 residual scans); computes exact Z_res^(j)
//     lazily ONLY when a node has another sibling to test after a rejection.
//   - Writes exact verified/bonus tokens to argmax_out[0..W-1] so existing
//     DK_GLUE_TREE_VERIFY_BRIDGE_AND_COMPACT + KV compaction works unchanged!
struct TreeStochAcceptXgmiParams {
  uint8_t* ipc[TP];
  const float* target_logits;
  const float* draft_logits;
  const int32_t* tree_ids;
  const int32_t* tree_par;
  const int32_t* node_dslot;
  const float* dslot_mz;
  const float* temperatures;
  int64_t* offset_ptr;
  int64_t* argmax_out;
  uint32_t* scratch;
  uint32_t* flags;
  uint32_t* ctl;
  uint64_t philox_key;
  int64_t target_stride;
  int W;
  int vocab_start;
  int width;
  int padded;
  int rank;
  int tp;
  int skip_ar;
  int inc_offset;
};

constexpr int TSA_MAX_W = 16;
constexpr int TSA_CMD_DONE = 0;
constexpr int TSA_CMD_RESIDUAL_Z = 1;
constexpr int TSA_CMD_BONUS = 2;
constexpr int TSA_CMD_TOPP_TOP32 = 3;
constexpr int TSA_CMD_TOPP_SUM = 4;

__global__ void __launch_bounds__(SACC_BLOCK_THREADS, 1)
dsv41_tree_stoch_accept_xgmi_kernel(TreeStochAcceptXgmiParams p) {
  __shared__ TreeStochAcceptXgmiParams s_p;
  __shared__ unsigned s_ep;
  __shared__ uint32_t s_offset_u32;
  __shared__ float s_inv_t;
  __shared__ float s_top_p;
  __shared__ int32_t s_ids[TSA_MAX_W];
  __shared__ int32_t s_par[TSA_MAX_W];
  __shared__ int32_t s_dslot[TSA_MAX_W];
  __shared__ float s_tm[TSA_MAX_W], s_ts[TSA_MAX_W], s_dm[TSA_MAX_W], s_ds[TSA_MAX_W];
  __shared__ float s_t_edge[TSA_MAX_W], s_d_edge[TSA_MAX_W];
  __shared__ float s_w_red[SACC_NUM_WAVES][4];
  __shared__ uint64_t s_w_u64[SACC_NUM_WAVES];
  __shared__ uint64_t s_w_fb[SACC_NUM_WAVES];
  __shared__ float s_top32[32 * 8];
  __shared__ uint32_t s_cmd[24];

  const int bid = blockIdx.x;
  const int G = gridDim.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(&p);
    uint32_t* dst = reinterpret_cast<uint32_t*>(&s_p);
    constexpr int n_u32 = (int)(sizeof(TreeStochAcceptXgmiParams) / 4);
    for (int i = tid; i < n_u32; i += SACC_BLOCK_THREADS) dst[i] = src[i];
    if (tid == 0) {
      s_ep = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
      s_offset_u32 = (p.offset_ptr != nullptr) ? (uint32_t)(p.offset_ptr[0] & 0xffffffffull) : 0u;
      s_inv_t = 1.0f / fmaxf((p.temperatures != nullptr ? p.temperatures[0] : 1.0f), 1e-5f);
      const float tp_in = (p.temperatures != nullptr) ? p.temperatures[1] : 1.0f;
      s_top_p = (tp_in > 0.0f && tp_in < 1.0f) ? tp_in : 1.0f;
    }
    if (tid < p.W && tid < TSA_MAX_W) {
      s_ids[tid] = p.tree_ids[tid];
      s_par[tid] = p.tree_par[tid];
      s_dslot[tid] = p.node_dslot[tid];
      const int ds = s_dslot[tid];
      if (ds >= 0 && p.dslot_mz != nullptr) {
        s_dm[tid] = p.dslot_mz[ds * 2 + 0];
        s_ds[tid] = p.dslot_mz[ds * 2 + 1];
      } else {
        s_dm[tid] = -INFINITY;
        s_ds[tid] = 0.0f;
      }
    }
  }
  bar();

  const unsigned ep = s_ep;
  const unsigned tag0 = ep * 64u;
  const int par_buf = (int)(ep & 1u);
  const int W = min(s_p.W, TSA_MAX_W);
  const int width = s_p.width;
  const int padded = s_p.padded;
  const int vocab_start = s_p.vocab_start;
  const int n_quads = (width + 3) >> 2;
  const float inv_t = s_inv_t;
  const int dscale_pct = (s_p.inc_offset >> 8) & 0xfff;
  const float inv_td_cfg = inv_t * ((dscale_pct > 0) ? ((float)dscale_pct * 0.01f) : 1.0f);
  const bool do_inc_off = ((s_p.inc_offset & 0xff) != 0);
  const uint32_t offset_u32 = s_offset_u32;
  const int tp = s_p.tp;
  const int rank = s_p.rank;
  const bool do_ar = (s_p.skip_ar == 0 && tp > 1);

  unsigned* const flg = s_p.flags + (size_t)par_buf * SACC_FLG_STRIDE;
  const auto r_flg = rsrc(flg);
  uint32_t* const scr_base = s_p.scratch + (size_t)par_buf * SACC_SCRATCH_PAR;
  const auto r_p1 = rsrc(scr_base);
  const auto r_p3 = rsrc(scr_base + SACC_P1_PART_U32);

  // ==========================================================================
  // PHASE 1: Parallel target (m_p, Z_p) (+ draft (m_q, Z_q) only if uncached!)
  // ==========================================================================
  int n_chunks = G / max(1, W);
  if (n_chunks < 1) n_chunks = 1;
  if (n_chunks > 16) n_chunks = 16;
  const int active_p1 = W * n_chunks;

  if (bid < active_p1) {
    const int r = bid / n_chunks;
    const int ch = bid - r * n_chunks;
    const bool row_ok = (r == 0) || (s_par[r] >= 0);
    const int dslot = s_dslot[r];
    const bool need_d = row_ok && (dslot >= 0) && (s_ds[r] <= 0.0f);
    float loc_tm = -INFINITY, loc_ts = 0.0f, loc_dm = -INFINITY, loc_ds = 0.0f;
    if (row_ok) {
      const int q_per = (n_quads + n_chunks - 1) / n_chunks;
      const int q_lo = ch * q_per;
      const int q_hi = min(q_lo + q_per, n_quads);
      const float* t_ptr = s_p.target_logits + (int64_t)r * s_p.target_stride;
      const float* d_ptr = need_d ? (s_p.draft_logits + (int64_t)dslot * (int64_t)padded) : nullptr;
      for (int q = q_lo + tid; q < q_hi; q += SACC_BLOCK_THREADS) {
        const int j0 = q << 2;
        if (j0 + 3 < width) {
          const v4f pk = *reinterpret_cast<const v4f*>(t_ptr + j0);
          const float t0 = pk.x * inv_t, t1 = pk.y * inv_t, t2 = pk.z * inv_t, t3 = pk.w * inv_t;
          const float m4 = fmaxf(fmaxf(t0, t1), fmaxf(t2, t3));
          const float nm = fmaxf(loc_tm, m4);
          const float ref = (nm == -INFINITY) ? 0.0f : nm;
          loc_ts = loc_ts * ((loc_tm == -INFINITY) ? 0.0f : __expf(fmaxf(loc_tm - ref, -80.0f)))
                 + (__expf(fmaxf(t0 - ref, -80.0f)) + __expf(fmaxf(t1 - ref, -80.0f))
                  + __expf(fmaxf(t2 - ref, -80.0f)) + __expf(fmaxf(t3 - ref, -80.0f)));
          loc_tm = nm;
          if (need_d) {
            const v4f dpk = *reinterpret_cast<const v4f*>(d_ptr + j0);
            const float d0 = dpk.x * inv_t, d1 = dpk.y * inv_t, d2 = dpk.z * inv_t, d3 = dpk.w * inv_t;
            const float dm4 = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
            const float ndm = fmaxf(loc_dm, dm4);
            const float dref = (ndm == -INFINITY) ? 0.0f : ndm;
            loc_ds = loc_ds * ((loc_dm == -INFINITY) ? 0.0f : __expf(fmaxf(loc_dm - dref, -80.0f)))
                   + (__expf(fmaxf(d0 - dref, -80.0f)) + __expf(fmaxf(d1 - dref, -80.0f))
                    + __expf(fmaxf(d2 - dref, -80.0f)) + __expf(fmaxf(d3 - dref, -80.0f)));
            loc_dm = ndm;
          }
        } else {
          for (int k = 0; k < 4; ++k) {
            if (j0 + k < width) {
              const float tv = t_ptr[j0 + k] * inv_t;
              const float nm = fmaxf(loc_tm, tv);
              const float ref = (nm == -INFINITY) ? 0.0f : nm;
              loc_ts = loc_ts * ((loc_tm == -INFINITY) ? 0.0f : __expf(fmaxf(loc_tm - ref, -80.0f)))
                     + __expf(fmaxf(tv - ref, -80.0f));
              loc_tm = nm;
              if (need_d) {
                const float dv = d_ptr[j0 + k] * inv_t;
                const float ndm = fmaxf(loc_dm, dv);
                const float dref = (ndm == -INFINITY) ? 0.0f : ndm;
                loc_ds = loc_ds * ((loc_dm == -INFINITY) ? 0.0f : __expf(fmaxf(loc_dm - dref, -80.0f)))
                       + __expf(fmaxf(dv - dref, -80.0f));
                loc_dm = ndm;
              }
            }
          }
        }
      }
    }
    // Wave reduction
    const float wtm = wave_max64(loc_tm);
    const float wtref = (wtm == -INFINITY) ? 0.0f : wtm;
    const float wts = wave_sum64(loc_ts * sacc_safe_exp_sub(loc_tm, wtref));
    float wdm = -INFINITY, wds = 0.0f;
    if (need_d) {
      wdm = wave_max64(loc_dm);
      const float wdref = (wdm == -INFINITY) ? 0.0f : wdm;
      wds = wave_sum64(loc_ds * sacc_safe_exp_sub(loc_dm, wdref));
    }
    if (lane == 0) {
      s_w_red[wave][0] = wtm; s_w_red[wave][1] = wts;
      s_w_red[wave][2] = wdm; s_w_red[wave][3] = wds;
    }
    bar();
    if (tid == 0) {
      float bm = s_w_red[0][0], bs = s_w_red[0][1], bdm = s_w_red[0][2], bds = s_w_red[0][3];
#pragma unroll
      for (int w = 1; w < SACC_NUM_WAVES; ++w) {
        const float nm = fmaxf(bm, s_w_red[w][0]);
        const float ref = (nm == -INFINITY) ? 0.0f : nm;
        bs = bs * sacc_safe_exp_sub(bm, ref) + s_w_red[w][1] * sacc_safe_exp_sub(s_w_red[w][0], ref);
        bm = nm;
        if (need_d) {
          const float ndm = fmaxf(bdm, s_w_red[w][2]);
          const float dref = (ndm == -INFINITY) ? 0.0f : ndm;
          bds = bds * sacc_safe_exp_sub(bdm, dref) + s_w_red[w][3] * sacc_safe_exp_sub(s_w_red[w][2], dref);
          bdm = ndm;
        }
      }
      const v4f pk = {bm, bs, bdm, bds};
      BST4(__builtin_bit_cast(v4i, pk), r_p1, (uint32_t)(bid * 16), A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (bid != 0) BST1((int)tag0, r_flg, (uint32_t)((SACC_FLG_WG1_DONE + bid) * 4), A_SC1);
    }
  }

  // ==========================================================================
  // Helper lambdas for WG0 and worker WGs across sub-rounds
  // ==========================================================================
  auto worker_run_cmd = [&](int round) {
    const unsigned rtag = tag0 + 1u + (unsigned)round;
    const int cmd = (int)s_cmd[0];
    const int u = (int)s_cmd[1];
    const int dslot = (int)s_cmd[2];
    const int rej_k = (int)s_cmd[3];
    const float tm = __uint_as_float(s_cmd[4]);
    const float inv_ts = __uint_as_float(s_cmd[5]);
    const float dm = __uint_as_float(s_cmd[6]);
    const float inv_ds = __uint_as_float(s_cmd[7]);
    const int32_t rt0 = (int32_t)s_cmd[8], rt1 = (int32_t)s_cmd[9], rt2 = (int32_t)s_cmd[10], rt3 = (int32_t)s_cmd[11];
    const float iqr0 = __uint_as_float(s_cmd[12]), iqr1 = __uint_as_float(s_cmd[13]),
                iqr2 = __uint_as_float(s_cmd[14]), iqr3 = __uint_as_float(s_cmd[15]);
    const float iz1 = __uint_as_float(s_cmd[17]), iz2 = __uint_as_float(s_cmd[18]), iz3 = __uint_as_float(s_cmd[19]);
    const uint32_t salt = s_cmd[20];
    const float tau_nuc = __uint_as_float(s_cmd[21]);

    const int q_per = (n_quads + G - 1) / G;
    const int q_lo = bid * q_per;
    const int q_hi = min(q_lo + q_per, n_quads);
    const float* t_ptr = s_p.target_logits + (int64_t)u * s_p.target_stride;
    const float* d_ptr = (dslot >= 0) ? (s_p.draft_logits + (int64_t)dslot * (int64_t)padded) : nullptr;
    const bool has_res = (rej_k > 0 && d_ptr != nullptr);
    const bool cached_d_u = (dslot >= 0 && s_p.dslot_mz != nullptr && s_p.dslot_mz[dslot * 2 + 1] > 0.0f);
    const float inv_td_u = cached_d_u ? inv_td_cfg : inv_t;

    auto eval_mass = [&](float tv, float dv, int gtok) -> float {
      const float tsc = tv * inv_t;
      float pv = (tsc >= tau_nuc) ? (__expf(fmaxf(tsc - tm, -80.0f)) * inv_ts) : 0.0f;
      if (!has_res) return pv;
      const float qv = __expf(fmaxf(dv * inv_td_u - dm, -80.0f)) * inv_ds;
      pv = fmaxf(pv - qv * iqr0, 0.0f);
      if (rej_k == 1) return pv;
      pv *= iz1;
      if (gtok != rt0) pv = fmaxf(pv - qv * iqr1, 0.0f);
      if (rej_k == 2) return pv;
      pv *= iz2;
      if (gtok != rt0 && gtok != rt1) pv = fmaxf(pv - qv * iqr2, 0.0f);
      if (rej_k == 3) return pv;
      pv *= iz3;
      if (gtok != rt0 && gtok != rt1 && gtok != rt2) pv = fmaxf(pv - qv * iqr3, 0.0f);
      return pv;
    };

    if (cmd == TSA_CMD_TOPP_TOP32) {
      const float lo_gap = tau_nuc;
      const float inv_step = __uint_as_float(s_cmd[22]);
      const float hi_gap = lo_gap + 32.0f / inv_step;
      if (tid < 32) s_top32[tid] = 0.0f;
      bar();
      for (int q = q_lo + tid; q < q_hi; q += SACC_BLOCK_THREADS) {
        const int j0 = q << 2;
        if (j0 + 3 < width) {
          const v4f pk = *reinterpret_cast<const v4f*>(t_ptr + j0);
          const float vs[4] = {pk.x * inv_t, pk.y * inv_t, pk.z * inv_t, pk.w * inv_t};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float gap = tm - vs[k];
            if (gap >= lo_gap && gap < hi_gap) {
              const int bk = min(31, max(0, (int)((gap - lo_gap) * inv_step)));
              atomicAdd(&s_top32[bk], __expf(fmaxf(-gap, -80.0f)) * inv_ts);
            }
          }
        } else {
          for (int k = 0; k < 4; ++k) if (j0 + k < width) {
            const float gap = tm - t_ptr[j0 + k] * inv_t;
            if (gap >= lo_gap && gap < hi_gap) {
              const int bk = min(31, max(0, (int)((gap - lo_gap) * inv_step)));
              atomicAdd(&s_top32[bk], __expf(fmaxf(-gap, -80.0f)) * inv_ts);
            }
          }
        }
      }
      bar();
      if (tid < 32) {
        BST1(__float_as_int(s_top32[tid]), r_p3, (uint32_t)((bid * 32 + tid) * 4), A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0 && bid != 0) {
        BST1((int)rtag, r_flg, (uint32_t)((SACC_FLG_WG3_DONE + bid) * 4), A_SC1);
      }
    } else if (cmd == TSA_CMD_TOPP_SUM) {
      float zsum = 0.0f;
      for (int q = q_lo + tid; q < q_hi; q += SACC_BLOCK_THREADS) {
        const int j0 = q << 2;
        if (j0 + 3 < width) {
          const v4f pk = *reinterpret_cast<const v4f*>(t_ptr + j0);
          const float vs[4] = {pk.x * inv_t, pk.y * inv_t, pk.z * inv_t, pk.w * inv_t};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (vs[k] >= tau_nuc) zsum += __expf(fmaxf(vs[k] - tm, -80.0f)) * inv_ts;
          }
        } else {
          for (int k = 0; k < 4; ++k) if (j0 + k < width) {
            const float v = t_ptr[j0 + k] * inv_t;
            if (v >= tau_nuc) zsum += __expf(fmaxf(v - tm, -80.0f)) * inv_ts;
          }
        }
      }
      zsum = wave_sum64(zsum);
      if (lane == 0) s_w_red[wave][0] = zsum;
      bar();
      if (tid == 0) {
        const float tot = (s_w_red[0][0] + s_w_red[1][0]) + (s_w_red[2][0] + s_w_red[3][0]);
        BST1(__float_as_int(tot), r_p3, (uint32_t)(bid * 8), A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (bid != 0) BST1((int)rtag, r_flg, (uint32_t)((SACC_FLG_WG3_DONE + bid) * 4), A_SC1);
      }
    } else if (cmd == TSA_CMD_RESIDUAL_Z) {
      float zsum = 0.0f;
      for (int q = q_lo + tid; q < q_hi; q += SACC_BLOCK_THREADS) {
        const int j0 = q << 2;
        if (j0 + 3 < width) {
          const v4f pk = *reinterpret_cast<const v4f*>(t_ptr + j0);
          const v4f dpk = has_res ? *reinterpret_cast<const v4f*>(d_ptr + j0) : (v4f){0, 0, 0, 0};
          zsum += eval_mass(pk.x, dpk.x, j0 + 0 + vocab_start);
          zsum += eval_mass(pk.y, dpk.y, j0 + 1 + vocab_start);
          zsum += eval_mass(pk.z, dpk.z, j0 + 2 + vocab_start);
          zsum += eval_mass(pk.w, dpk.w, j0 + 3 + vocab_start);
        } else {
          for (int k = 0; k < 4; ++k) {
            if (j0 + k < width) {
              zsum += eval_mass(t_ptr[j0 + k], has_res ? d_ptr[j0 + k] : 0.0f, j0 + k + vocab_start);
            }
          }
        }
      }
      zsum = wave_sum64(zsum);
      if (lane == 0) s_w_red[wave][0] = zsum;
      bar();
      if (tid == 0) {
        const float tot = (s_w_red[0][0] + s_w_red[1][0]) + (s_w_red[2][0] + s_w_red[3][0]);
        BST1(__float_as_int(tot), r_p3, (uint32_t)(bid * 8), A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (bid != 0) BST1((int)rtag, r_flg, (uint32_t)((SACC_FLG_WG3_DONE + bid) * 4), A_SC1);
      }
    } else if (cmd == TSA_CMD_BONUS) {
      uint64_t best = 0ull;
      uint64_t fb_best = 0ull;
      const int q_base_g = vocab_start >> 2;
      for (int q = q_lo + tid; q < q_hi; q += SACC_BLOCK_THREADS) {
        const int j0 = q << 2;
        float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float dv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (j0 + 3 < width) {
          const v4f pk = *reinterpret_cast<const v4f*>(t_ptr + j0);
          tv[0] = pk.x; tv[1] = pk.y; tv[2] = pk.z; tv[3] = pk.w;
          if (has_res) {
            const v4f dpk = *reinterpret_cast<const v4f*>(d_ptr + j0);
            dv[0] = dpk.x; dv[1] = dpk.y; dv[2] = dpk.z; dv[3] = dpk.w;
          }
        } else {
          for (int k = 0; k < 4; ++k) {
            if (j0 + k < width) {
              tv[k] = t_ptr[j0 + k];
              if (has_res) dv[k] = d_ptr[j0 + k];
            }
          }
        }
        const SaccPhilox4 ph = sacc_philox4x32_10(
            s_p.philox_key, (uint32_t)(q_base_g + q), salt, SACC_BONUS_STEP, offset_u32);
        const uint32_t pw[4] = {ph.w0, ph.w1, ph.w2, ph.w3};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = j0 + k;
          if (j < width) {
            const int gtok = j + vocab_start;
            const float mass = eval_mass(tv[k], dv[k], gtok);
            if (mass > 0.0f) {
              const float unif = ((float)pw[k] + 0.5f) * SACC_UNIFORM_SCALE;
              const float noise = -log1pf(-unif);
              const float key = __logf(mass) - __logf(noise);
              best = max(best, sacc_encode_cand(key, gtok));
            }
            fb_best = max(fb_best, sacc_encode_cand(tv[k] * inv_t, gtok));
          }
        }
      }
      best = sacc_wave_max_u64(best);
      fb_best = sacc_wave_max_u64(fb_best);
      if (lane == 0) { s_w_u64[wave] = best; s_w_fb[wave] = fb_best; }
      bar();
      if (tid == 0) {
        uint64_t wg_b = max(max(s_w_u64[0], s_w_u64[1]), max(s_w_u64[2], s_w_u64[3]));
        uint64_t wg_f = max(max(s_w_fb[0], s_w_fb[1]), max(s_w_fb[2], s_w_fb[3]));
        const v2i pk0 = {(int)(uint32_t)wg_b, (int)(uint32_t)(wg_b >> 32)};
        const v2i pk1 = {(int)(uint32_t)wg_f, (int)(uint32_t)(wg_f >> 32)};
        __builtin_amdgcn_raw_buffer_store_b64(pk0, r_p3, (uint32_t)(bid * 16 + 0), 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b64(pk1, r_p3, (uint32_t)(bid * 16 + 8), 0, A_SC1);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (bid != 0) BST1((int)rtag, r_flg, (uint32_t)((SACC_FLG_WG3_DONE + bid) * 4), A_SC1);
      }
    }
    bar();
  };

  if (bid == 0) {
    // Wait for Phase-1 WGs
    if (tid > 0 && tid < active_p1) {
      const uint32_t foff = (uint32_t)((SACC_FLG_WG1_DONE + tid) * 4);
      unsigned f = (unsigned)BLD1(r_flg, foff, A_SC1);
      for (int spin = 0; f != tag0; ++spin) {
        if (spin > (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
        if (spin >= 256) __builtin_amdgcn_s_sleep(1);
        f = (unsigned)BLD1(r_flg, foff, A_SC1);
      }
    }
    bar();

    // Reduce Phase-1 stats per row r in [0..W-1] + fetch local edge logits
    if (tid < W) {
      const int r = tid;
      const bool row_ok = (r == 0) || (s_par[r] >= 0);
      const int dslot = s_dslot[r];
      const bool need_d = row_ok && (dslot >= 0) && (s_ds[r] <= 0.0f);
      float tm = -INFINITY, ts = 0.0f, dm = s_dm[r], ds = s_ds[r];
      if (need_d) { dm = -INFINITY; ds = 0.0f; }
      if (row_ok) {
        for (int ch = 0; ch < n_chunks; ++ch) {
          const v4f pk = __builtin_bit_cast(v4f, BLD(r_p1, (uint32_t)((r * n_chunks + ch) * 16), A_SC1));
          const float ntm = fmaxf(tm, pk.x);
          const float tref = (ntm == -INFINITY) ? 0.0f : ntm;
          ts = ts * sacc_safe_exp_sub(tm, tref) + pk.y * sacc_safe_exp_sub(pk.x, tref);
          tm = ntm;
          if (need_d) {
            const float ndm = fmaxf(dm, pk.z);
            const float dref = (ndm == -INFINITY) ? 0.0f : ndm;
            ds = ds * sacc_safe_exp_sub(dm, dref) + pk.w * sacc_safe_exp_sub(pk.z, dref);
            dm = ndm;
          }
        }
      }
      s_tm[r] = tm; s_ts[r] = ts; s_dm[r] = dm; s_ds[r] = ds;

      float te = -INFINITY, de = -INFINITY;
      if (r > 0 && s_par[r] >= 0 && s_par[r] < W) {
        const int par_r = s_par[r];
        const int tok = s_ids[r];
        if (tok >= vocab_start && tok < vocab_start + width) {
          const int loc_v = tok - vocab_start;
          te = s_p.target_logits[(int64_t)par_r * s_p.target_stride + loc_v];
          const int pds = s_dslot[par_r];
          if (pds >= 0) de = s_p.draft_logits[(int64_t)pds * (int64_t)padded + loc_v];
        }
      }
      s_t_edge[r] = te; s_d_edge[r] = de;
    }
    bar();

    // xGMI All-Gather #1: exchange W*6 floats across all ranks
    if (do_ar) {
      const int p1_slot = (int)((ep * 8u) & (unsigned)IPC_SLOT_MASK);
      const uint32_t my_base = (uint32_t)(p1_slot * SACC_SLOT_BYTES + rank * SACC_PEER_STRIDE);
      if (tid < W) {
        const v4f pk0 = {s_tm[tid], s_ts[tid], s_dm[tid], s_ds[tid]};
        const v2i pk1 = {__float_as_int(s_t_edge[tid]), __float_as_int(s_d_edge[tid])};
        for (int peer = 0; peer < TP; ++peer) {
          if (peer < tp && peer != rank) {
            const auto rp = rsrc(s_p.ipc[peer] + SACC_IPC_OFF);
            BST4(__builtin_bit_cast(v4i, pk0), rp, my_base + (uint32_t)(tid * 24 + 0), A_SYS);
            __builtin_amdgcn_raw_buffer_store_b64(pk1, rp, my_base + (uint32_t)(tid * 24 + 16), 0, A_SYS);
          }
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        for (int peer = 0; peer < TP; ++peer) {
          if (peer < tp && peer != rank) {
            BST1((int)tag0, rsrc(s_p.ipc[peer] + SACC_IPC_OFF), my_base + (uint32_t)SACC_P1_FLAG_OFF, A_SYS);
          }
        }
      }
      if (tid < tp && tid != rank) {
        const auto rloc = rsrc(s_p.ipc[rank] + SACC_IPC_OFF);
        const uint32_t foff = (uint32_t)(p1_slot * SACC_SLOT_BYTES + tid * SACC_PEER_STRIDE + SACC_P1_FLAG_OFF);
        unsigned f = (unsigned)BLD1(rloc, foff, A_SYS);
        for (int spin = 0; f != tag0; ++spin) {
          if (spin > (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(rloc, foff, A_SYS);
        }
      }
      bar();
      inv_l1();
      if (tid < W) {
        const auto rloc = rsrc(s_p.ipc[rank] + SACC_IPC_OFF);
        const bool cached_d = (s_dslot[tid] >= 0 && s_p.dslot_mz != nullptr && s_p.dslot_mz[s_dslot[tid] * 2 + 1] > 0.0f);
        float tm = -INFINITY, ts = 0.0f, dm = -INFINITY, ds = 0.0f, te = -INFINITY, de = -INFINITY;
        for (int rr = 0; rr < tp; ++rr) {
          float rtm, rts, rdm, rds, rte, rde;
          if (rr == rank) {
            rtm = s_tm[tid]; rts = s_ts[tid]; rdm = s_dm[tid]; rds = s_ds[tid];
            rte = s_t_edge[tid]; rde = s_d_edge[tid];
          } else {
            const uint32_t roff = (uint32_t)(p1_slot * SACC_SLOT_BYTES + rr * SACC_PEER_STRIDE + tid * 24);
            const v4f pk0 = __builtin_bit_cast(v4f, BLD(rloc, roff + 0, A_SYS));
            const v2i pk1 = BLD2(rloc, roff + 16, A_SYS);
            rtm = pk0.x; rts = pk0.y; rdm = pk0.z; rds = pk0.w;
            rte = __int_as_float(pk1.x); rde = __int_as_float(pk1.y);
          }
          const float ntm = fmaxf(tm, rtm);
          const float tref = (ntm == -INFINITY) ? 0.0f : ntm;
          ts = ts * sacc_safe_exp_sub(tm, tref) + rts * sacc_safe_exp_sub(rtm, tref);
          tm = ntm;
          if (!cached_d) {
            const float ndm = fmaxf(dm, rdm);
            const float dref = (ndm == -INFINITY) ? 0.0f : ndm;
            ds = ds * sacc_safe_exp_sub(dm, dref) + rds * sacc_safe_exp_sub(rdm, dref);
            dm = ndm;
          }
          te = fmaxf(te, rte);
          de = fmaxf(de, rde);
        }
        s_tm[tid] = tm; s_ts[tid] = ts;
        if (!cached_d) { s_dm[tid] = dm; s_ds[tid] = ds; }
        s_t_edge[tid] = te; s_d_edge[tid] = de;
      }
      bar();
    }

    // Helper: dispatch one sub-round command to all 128 WGs and reduce across all 8 GPUs
    int round = 0;
    auto dispatch_cmd = [&](uint32_t cmd_id, int u, int dslot, int rej_k,
                            const int32_t rt[4], const float iqr[4], const float iz[4],
                            float tau_nuc = -INFINITY, float inv_ts_ov = 0.0f, float hist_inv_step = 4.0f,
                            float hist_base_cum = 0.0f) -> uint64_t {
      const unsigned rtag = tag0 + 1u + (unsigned)round;
      if (tid == 0) {
        s_cmd[0] = cmd_id; s_cmd[1] = (uint32_t)u; s_cmd[2] = (uint32_t)dslot; s_cmd[3] = (uint32_t)rej_k;
        s_cmd[4] = __float_as_uint(s_tm[u]);
        s_cmd[5] = __float_as_uint((inv_ts_ov > 0.0f) ? inv_ts_ov : (1.0f / fmaxf(s_ts[u], 1e-30f)));
        s_cmd[6] = __float_as_uint(s_dm[u]);
        s_cmd[7] = __float_as_uint((s_ds[u] > 0.0f) ? (1.0f / s_ds[u]) : 0.0f);
        for (int k = 0; k < 4; ++k) {
          s_cmd[8 + k]  = (uint32_t)rt[k];
          s_cmd[12 + k] = __float_as_uint(iqr[k]);
          s_cmd[16 + k] = __float_as_uint(iz[k]);
        }
        s_cmd[20] = (uint32_t)round;
        s_cmd[21] = __float_as_uint(tau_nuc);
        s_cmd[22] = __float_as_uint(hist_inv_step);
      }
      bar();
      if (tid < 23) BST1((int)s_cmd[tid], r_flg, (uint32_t)((SACC_FLG_BCAST_OFF + tid) * 4), A_SC1);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid < 8) BST1((int)rtag, r_flg, (uint32_t)((SACC_FLG_RDY_BASE + tid * 16) * 4), A_SC1);
      if (cmd_id == TSA_CMD_DONE) {
        ++round;
        return 0ull;
      }
      worker_run_cmd(round);
      if (tid > 0 && tid < G) {
        const uint32_t foff = (uint32_t)((SACC_FLG_WG3_DONE + tid) * 4);
        unsigned f = (unsigned)BLD1(r_flg, foff, A_SC1);
        for (int spin = 0; f != rtag; ++spin) {
          if (spin > (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(r_flg, foff, A_SC1);
        }
      }
      bar();
      uint64_t out_val = 0ull;
      const int r_slot = (int)((ep * 5u + (unsigned)round) & (unsigned)IPC_SLOT_MASK);
      const uint32_t my_p2 = (uint32_t)(r_slot * SACC_SLOT_BYTES + rank * SACC_PEER_STRIDE);
      if (cmd_id == TSA_CMD_TOPP_TOP32) {
        const int bk = tid & 31;
        const int chunk = tid >> 5;
        float bsum = 0.0f;
        for (int g = chunk; g < G; g += 8) {
          bsum += __int_as_float(BLD1(r_p3, (uint32_t)((g * 32 + bk) * 4), A_SC1));
        }
        s_top32[chunk * 32 + bk] = bsum;
        bar();
        float loc_h = 0.0f;
        if (tid < 32) {
#pragma unroll
          for (int ch = 0; ch < 8; ++ch) loc_h += s_top32[ch * 32 + tid];
        }
        bar();
        if (tid < 32) s_top32[rank * 32 + tid] = loc_h;
        bar();
        if (do_ar) {
          if (tid < 8) {
            const v4f pk = {s_top32[rank * 32 + tid * 4 + 0], s_top32[rank * 32 + tid * 4 + 1],
                            s_top32[rank * 32 + tid * 4 + 2], s_top32[rank * 32 + tid * 4 + 3]};
            for (int peer = 0; peer < TP; ++peer) {
              if (peer < tp && peer != rank) {
                BST4(__builtin_bit_cast(v4i, pk), rsrc(s_p.ipc[peer] + SACC_IPC_OFF), my_p2 + (uint32_t)(SACC_P2_OFF + tid * 16), A_SYS);
              }
            }
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          bar();
          if (tid == 0) {
            for (int peer = 0; peer < TP; ++peer) {
              if (peer < tp && peer != rank) {
                BST1((int)rtag, rsrc(s_p.ipc[peer] + SACC_IPC_OFF), my_p2 + (uint32_t)SACC_P2_FLAG_OFF, A_SYS);
              }
            }
          }
          if (tid < tp && tid != rank) {
            const auto rloc = rsrc(s_p.ipc[rank] + SACC_IPC_OFF);
            const uint32_t foff = (uint32_t)(r_slot * SACC_SLOT_BYTES + tid * SACC_PEER_STRIDE + SACC_P2_FLAG_OFF);
            unsigned f = (unsigned)BLD1(rloc, foff, A_SYS);
            for (int spin = 0; f != rtag; ++spin) {
              if (spin > (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
              if (spin >= 32) __builtin_amdgcn_s_sleep(1);
              f = (unsigned)BLD1(rloc, foff, A_SYS);
            }
          }
          bar();
          inv_l1();
          if (tid < tp * 8) {
            const int rr = tid >> 3, q4 = tid & 7;
            if (rr != rank) {
              const auto rloc = rsrc(s_p.ipc[rank] + SACC_IPC_OFF);
              const v4f pk = __builtin_bit_cast(v4f, BLD(rloc, (uint32_t)(r_slot * SACC_SLOT_BYTES + rr * SACC_PEER_STRIDE + SACC_P2_OFF + q4 * 16), A_SYS));
              s_top32[rr * 32 + q4 * 4 + 0] = pk.x; s_top32[rr * 32 + q4 * 4 + 1] = pk.y;
              s_top32[rr * 32 + q4 * 4 + 2] = pk.z; s_top32[rr * 32 + q4 * 4 + 3] = pk.w;
            }
          }
          bar();
        }
        if (tid == 0) {
          float cum = hist_base_cum;
          float cum_before = hist_base_cum;
          int hit_b = 32;
          for (int b = 0; b < 32; ++b) {
            float hb = 0.0f;
            for (int rr = 0; rr < tp; ++rr) hb += s_top32[rr * 32 + b];
            if (cum + hb >= s_top_p) {
              cum_before = cum;
              cum += hb;
              hit_b = b;
              break;
            }
            cum += hb;
          }
          const float ret_f = (hist_inv_step > 8.0f) ? cum : ((hit_b < 32) ? cum_before : cum);
          s_w_u64[0] = ((uint64_t)__float_as_uint(ret_f) << 32) | (uint32_t)hit_b;
        }
        bar();
        out_val = s_w_u64[0];
      } else if (cmd_id == TSA_CMD_RESIDUAL_Z || cmd_id == TSA_CMD_TOPP_SUM) {
        float part = (tid < G) ? __int_as_float(BLD1(r_p3, (uint32_t)(tid * 8), A_SC1)) : 0.0f;
        part = wave_sum64(part);
        if (lane == 0) s_w_red[wave][0] = part;
        bar();
        if (wave == 0) {
          const float loc_z = (s_w_red[0][0] + s_w_red[1][0]) + (s_w_red[2][0] + s_w_red[3][0]);
          float g_z = loc_z;
          if (do_ar) {
            if (lane == 0) {
              for (int peer = 0; peer < TP; ++peer) {
                if (peer < tp && peer != rank) {
                  BST1(__float_as_int(loc_z), rsrc(s_p.ipc[peer] + SACC_IPC_OFF), my_p2 + (uint32_t)SACC_P2_OFF, A_SYS);
                }
              }
              asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
              for (int peer = 0; peer < TP; ++peer) {
                if (peer < tp && peer != rank) {
                  BST1((int)rtag, rsrc(s_p.ipc[peer] + SACC_IPC_OFF), my_p2 + (uint32_t)SACC_P2_FLAG_OFF, A_SYS);
                }
              }
            }
            __builtin_amdgcn_wave_barrier();
            float pv = (lane == rank) ? loc_z : 0.0f;
            if (lane < tp && lane != rank) {
              const auto rloc = rsrc(s_p.ipc[rank] + SACC_IPC_OFF);
              const uint32_t foff = (uint32_t)(r_slot * SACC_SLOT_BYTES + lane * SACC_PEER_STRIDE + SACC_P2_FLAG_OFF);
              unsigned f = (unsigned)BLD1(rloc, foff, A_SYS);
              for (int spin = 0; f != rtag; ++spin) {
                if (spin > (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
                if (spin >= 32) __builtin_amdgcn_s_sleep(1);
                f = (unsigned)BLD1(rloc, foff, A_SYS);
              }
              inv_l1();
              pv = __int_as_float(BLD1(rloc, (uint32_t)(r_slot * SACC_SLOT_BYTES + lane * SACC_PEER_STRIDE + SACC_P2_OFF), A_SYS));
            }
            g_z = 0.0f;
#pragma unroll
            for (int rr = 0; rr < TP; ++rr) {
              const float rv = __shfl(pv, rr);
              if (rr < tp) g_z += rv;
            }
          }
          if (lane == 0) s_w_u64[0] = (uint64_t)__float_as_uint(g_z);
        }
        bar();
        out_val = s_w_u64[0];
      } else {
        uint64_t mb = 0ull, mf = 0ull;
        if (tid < G) {
          const v2i pk0 = BLD2(r_p3, (uint32_t)(tid * 16 + 0), A_SC1);
          const v2i pk1 = BLD2(r_p3, (uint32_t)(tid * 16 + 8), A_SC1);
          mb = ((uint64_t)(uint32_t)pk0.y << 32) | (uint32_t)pk0.x;
          mf = ((uint64_t)(uint32_t)pk1.y << 32) | (uint32_t)pk1.x;
        }
        mb = sacc_wave_max_u64(mb);
        mf = sacc_wave_max_u64(mf);
        if (lane == 0) { s_w_u64[wave] = mb; s_w_fb[wave] = mf; }
        bar();
        if (wave == 0) {
          const uint64_t loc_b = max(max(s_w_u64[0], s_w_u64[1]), max(s_w_u64[2], s_w_u64[3]));
          const uint64_t loc_f = max(max(s_w_fb[0], s_w_fb[1]), max(s_w_fb[2], s_w_fb[3]));
          uint64_t g_b = loc_b, g_f = loc_f;
          if (do_ar) {
            if (lane == 0) {
              const v4i pk = {(int)(uint32_t)loc_b, (int)(uint32_t)(loc_b >> 32),
                              (int)(uint32_t)loc_f, (int)(uint32_t)(loc_f >> 32)};
              for (int peer = 0; peer < TP; ++peer) {
                if (peer < tp && peer != rank) {
                  BST4(pk, rsrc(s_p.ipc[peer] + SACC_IPC_OFF), my_p2 + (uint32_t)SACC_P2_OFF, A_SYS);
                }
              }
              asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
              for (int peer = 0; peer < TP; ++peer) {
                if (peer < tp && peer != rank) {
                  BST1((int)rtag, rsrc(s_p.ipc[peer] + SACC_IPC_OFF), my_p2 + (uint32_t)SACC_P2_FLAG_OFF, A_SYS);
                }
              }
            }
            __builtin_amdgcn_wave_barrier();
            uint64_t pb = (lane == rank) ? loc_b : 0ull;
            uint64_t pf = (lane == rank) ? loc_f : 0ull;
            if (lane < tp && lane != rank) {
              const auto rloc = rsrc(s_p.ipc[rank] + SACC_IPC_OFF);
              const uint32_t foff = (uint32_t)(r_slot * SACC_SLOT_BYTES + lane * SACC_PEER_STRIDE + SACC_P2_FLAG_OFF);
              unsigned f = (unsigned)BLD1(rloc, foff, A_SYS);
              for (int spin = 0; f != rtag; ++spin) {
                if (spin > (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
                if (spin >= 32) __builtin_amdgcn_s_sleep(1);
                f = (unsigned)BLD1(rloc, foff, A_SYS);
              }
              inv_l1();
              const v4i rpk = BLD(rloc, (uint32_t)(r_slot * SACC_SLOT_BYTES + lane * SACC_PEER_STRIDE + SACC_P2_OFF), A_SYS);
              pb = ((uint64_t)(uint32_t)rpk.y << 32) | (uint32_t)rpk.x;
              pf = ((uint64_t)(uint32_t)rpk.w << 32) | (uint32_t)rpk.z;
            }
#pragma unroll
            for (int sh = 1; sh < 8; sh <<= 1) {
              pb = max(pb, sacc_shfl_xor_u64(pb, sh));
              pf = max(pf, sacc_shfl_xor_u64(pf, sh));
            }
            g_b = pb; g_f = pf;
          }
          if (lane == 0) {
            const uint64_t win = (g_b != 0ull) ? g_b : g_f;
            s_w_u64[0] = (uint64_t)(uint32_t)sacc_decode_idx(win);
          }
        }
        bar();
        out_val = s_w_u64[0];
      }
      ++round;
      return out_val;
    };

    // ========================================================================
    // PHASE 2: Exact Multi-Child Without-Replacement Tree Walk (lockstep!)
    // ========================================================================
    int u = 0;
    int32_t out_toks[TSA_MAX_W];
    for (int i = 0; i < TSA_MAX_W; ++i) out_toks[i] = 0;

    for (int depth = 0; depth < W; ++depth) {
      int ch_idx[4];
      int k_ch = 0;
      for (int v = u + 1; v < W && k_ch < 4; ++v) {
        if (s_par[v] == u) ch_idx[k_ch++] = v;
      }
      const int dslot = s_dslot[u];
      int32_t rt[4] = {-1, -1, -1, -1};
      float iqr[4] = {1.0f, 1.0f, 1.0f, 1.0f};
      float iz[4]  = {1.0f, 1.0f, 1.0f, 1.0f};

      float tau_nuc = -INFINITY;
      float inv_ts_u = 1.0f / fmaxf(s_ts[u], 1e-30f);
      if (s_top_p < 1.0f) {
        if (inv_ts_u >= s_top_p) {
          tau_nuc = s_tm[u] - 1e-6f;
          inv_ts_u = 1.0f;
        } else if (round < 54) {
          const uint64_t h1 = dispatch_cmd(TSA_CMD_TOPP_TOP32, u, -1, 0, rt, iqr, iz, 0.0f, 0.0f, 4.0f, 0.0f);
          const int b1 = (int)(uint32_t)(h1 & 0xffffffffull);
          const float c1 = __uint_as_float((uint32_t)(h1 >> 32));
          if (b1 < 32) {
            const float lo1 = (float)b1 * 0.25f;
            const uint64_t h2 = dispatch_cmd(TSA_CMD_TOPP_TOP32, u, -1, 0, rt, iqr, iz, lo1, 0.0f, 128.0f, c1);
            const int b2 = min(31, (int)(uint32_t)(h2 & 0xffffffffull));
            const float c2 = __uint_as_float((uint32_t)(h2 >> 32));
            tau_nuc = s_tm[u] - (lo1 + (float)(b2 + 1) * 0.0078125f);
            inv_ts_u = 1.0f / fmaxf(s_ts[u] * fmaxf(c2, s_top_p), 1e-30f);
          } else {
            const uint64_t h2 = dispatch_cmd(TSA_CMD_TOPP_TOP32, u, -1, 0, rt, iqr, iz, 8.0f, 0.0f, 2.0f, c1);
            const int b2 = (int)(uint32_t)(h2 & 0xffffffffull);
            if (b2 < 32) {
              tau_nuc = s_tm[u] - (8.0f + (float)(b2 + 1) * 0.5f);
              const uint64_t sb = dispatch_cmd(TSA_CMD_TOPP_SUM, u, -1, 0, rt, iqr, iz, tau_nuc);
              const float sm = __uint_as_float((uint32_t)sb);
              inv_ts_u = 1.0f / fmaxf(s_ts[u] * fmaxf(sm, s_top_p), 1e-30f);
            }
          }
        }
      }

      if (k_ch == 0) {
        const int32_t bonus = (int32_t)dispatch_cmd(TSA_CMD_BONUS, u, -1, 0, rt, iqr, iz, tau_nuc, inv_ts_u);
        out_toks[u] = bonus;
        break;
      }
      if (dslot < 0) {
        const int32_t y = (int32_t)dispatch_cmd(TSA_CMD_BONUS, u, -1, 0, rt, iqr, iz, tau_nuc, inv_ts_u);
        out_toks[u] = y;
        int nxt = -1;
        for (int j = 0; j < k_ch; ++j) {
          if (s_ids[ch_idx[j]] == y) { nxt = ch_idx[j]; break; }
        }
        if (nxt < 0 || round >= 56) break;
        u = nxt;
        continue;
      }

      const float tm_u = s_tm[u];
      const float dm_u = s_dm[u], inv_ds_u = (s_ds[u] > 0.0f) ? (1.0f / s_ds[u]) : 0.0f;
      const bool cached_d_u = (dslot >= 0 && s_p.dslot_mz != nullptr && s_p.dslot_mz[dslot * 2 + 1] > 0.0f);
      const float inv_td_u = cached_d_u ? inv_td_cfg : inv_t;
      float q_rem = 1.0f;
      int acc_child = -1;
      int rej_k = 0;
      for (int j = 0; j < k_ch; ++j) {
        const int v = ch_idx[j];
        const float tsc_v = s_t_edge[v] * inv_t;
        const float pv0 = (tsc_v >= tau_nuc) ? (__expf(fmaxf(tsc_v - tm_u, -80.0f)) * inv_ts_u) : 0.0f;
        const float qv0 = __expf(fmaxf(s_d_edge[v] * inv_td_u - dm_u, -80.0f)) * inv_ds_u;
        if (q_rem <= 1e-12f) break;
        iqr[j] = 1.0f / q_rem;
        float pv_cur = pv0;
        for (int s = 0; s < j; ++s) {
          pv_cur = fmaxf(pv_cur - qv0 * iqr[s], 0.0f) * iz[s + 1];
        }
        const float qv_cur = qv0 * iqr[j];
        const SaccPhilox4 ph = sacc_philox4x32_10(
            s_p.philox_key, (uint32_t)u, (uint32_t)j, SACC_ACCEPT_STEP, offset_u32);
        const float r_u = sacc_uint_to_uniform(ph.w0);
        if (r_u * qv_cur < pv_cur) {
          acc_child = v;
          break;
        }
        rt[j] = s_ids[v];
        q_rem = fmaxf(q_rem - qv0, 0.0f);
        rej_k = j + 1;
        if (j + 1 < k_ch && round < 55) {
          const uint64_t zb = dispatch_cmd(TSA_CMD_RESIDUAL_Z, u, dslot, rej_k, rt, iqr, iz, tau_nuc, inv_ts_u);
          const float z_res = __uint_as_float((uint32_t)zb);
          if (z_res <= 1e-30f) break;
          iz[j + 1] = 1.0f / z_res;
        }
      }
      if (acc_child >= 0) {
        out_toks[u] = s_ids[acc_child];
        u = acc_child;
      } else {
        const int32_t bonus = (int32_t)dispatch_cmd(TSA_CMD_BONUS, u, dslot, rej_k, rt, iqr, iz, tau_nuc, inv_ts_u);
        out_toks[u] = bonus;
        break;
      }
    }

    // Write argmax_out[0..W-1] on all ranks identically & signal DONE to workers!
    if (tid < W) s_p.argmax_out[tid] = (int64_t)out_toks[tid];
    int32_t dummy_rt[4] = {-1, -1, -1, -1};
    float dummy_f[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    dispatch_cmd(TSA_CMD_DONE, 0, -1, 0, dummy_rt, dummy_f, dummy_f);
    if (tid == 0) {
      if (s_p.offset_ptr != nullptr && do_inc_off) {
        s_p.offset_ptr[0] = (int64_t)(offset_u32 + 1u);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      BST1((int)(ep + 1u), rsrc(s_p.ctl), 0, A_SC1);
    }
  } else {
    // Worker WGs 1..G-1: poll commands until TSA_CMD_DONE
    for (int round = 0; round < 60; ++round) {
      const unsigned rtag = tag0 + 1u + (unsigned)round;
      if (tid == 0) {
        const uint32_t roff = (uint32_t)((SACC_FLG_RDY_BASE + (bid & 7) * 16) * 4);
        unsigned rv = (unsigned)BLD1(r_flg, roff, A_SC1);
        for (int spin = 0; rv != rtag; ++spin) {
          if (spin > (1 << 22)) { trip_ctl(s_p.ctl, __LINE__); break; }
          if (spin >= 64) __builtin_amdgcn_s_sleep(1);
          rv = (unsigned)BLD1(r_flg, roff, A_SC1);
        }
      }
      bar();
      if (tid < 23) s_cmd[tid] = (uint32_t)BLD1(r_flg, (uint32_t)((SACC_FLG_BCAST_OFF + tid) * 4), A_SC1);
      bar();
      if (s_cmd[0] == (uint32_t)TSA_CMD_DONE) break;
      worker_run_cmd(round);
    }
  }
}

}  // namespace dsv41_aux_fused

// ============================================================================
// C Exports
// ============================================================================
extern "C" {

int dsv41_aux_embed_params_size() {
  return (int)sizeof(dsv41_aux_fused::EmbedXgmiHcParams);
}
int dsv41_aux_commit_kv_params_size() {
  return (int)sizeof(dsv41_aux_fused::DsparkCommitKv3StageParams);
}
int dsv41_aux_store_kv_params_size() {
  return (int)sizeof(dsv41_aux_fused::DsparkStoreKv3StageParams);
}
int dsv41_aux_greedy_accept_params_size() {
  return (int)sizeof(dsv41_aux_fused::DsparkGreedyAcceptParams);
}
int dsv41_aux_static_epilogue_params_size() {
  return (int)sizeof(dsv41_aux_fused::DsparkStaticEpilogueParams);
}
int dsv41_aux_engram_params_size() {
  return (int)sizeof(dsv41_aux_fused::EngramGatherXgmiParams);
}
int dsv41_aux_mhc_combine_rmsnorm_params_size() {
  return (int)sizeof(dsv41_aux_fused::MhcCombineRmsnormParams);
}
int dsv41_aux_engram_gate_params_size() {
  return (int)sizeof(dsv41_aux_fused::EngramGateXgmiParams);
}
int dsv41_aux_sharded_accept_params_size() {
  return (int)sizeof(dsv41_aux_fused::DsparkShardedAcceptXgmiParams);
}
int dsv41_aux_sharded_accept_scratch_u32() {
  return dsv41_aux_fused::SACC_SCRATCH_U32;
}
int dsv41_aux_sharded_accept_flags_u32() {
  return dsv41_aux_fused::SACC_FLG_TOTAL_U32;
}
size_t dsv41_aux_ipc_bytes() {
  return dsv41_aux_fused::TOTAL_IPC_BYTES;
}
size_t dsv41_aux_commit_kv_partial_f32() {
  return dsv41_aux_fused::CKV_PARTIAL_F32;
}
int dsv41_aux_commit_kv_bank_u32() {
  return dsv41_aux_fused::CKV_BANK_U32;
}
int dsv41_aux_set_guard(void* guard_ptr) {
  return tile_guard::set_record(guard_ptr);
}

int dsv41_aux_embed_xgmi_hc_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::EmbedXgmiHcParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_aux_fused::MMAX_IPC) return -1;
  if (p.hidden_size <= 0 || p.hidden_size > 5120 || (p.hidden_size & 7) != 0) return -2;
  hipLaunchKernelGGL(
      dsv41_aux_fused::dsv41_embed_xgmi_hc_kernel,
      dim3(p.M), dim3(640), 0, (hipStream_t)stream_ptr, p);
  return (int)hipGetLastError();
}

int dsv41_aux_dspark_commit_kv_3stage_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::DsparkCommitKv3StageParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_aux_fused::MMAX_COMMIT) return -1;
  hipStream_t s = (hipStream_t)stream_ptr;
  if (p.M <= 16) {
    hipLaunchKernelGGL(
        (dsv41_aux_fused::dsv41_dspark_commit_kv_3stage_kernel<1>),
        dim3(dsv41_aux_fused::CKV_TOTAL_WGS), dim3(512), 0, s, p);
  } else if (p.M <= 32) {
    hipLaunchKernelGGL(
        (dsv41_aux_fused::dsv41_dspark_commit_kv_3stage_kernel<2>),
        dim3(dsv41_aux_fused::CKV_TOTAL_WGS), dim3(512), 0, s, p);
  } else {
    hipLaunchKernelGGL(
        (dsv41_aux_fused::dsv41_dspark_commit_kv_3stage_kernel<3>),
        dim3(dsv41_aux_fused::CKV_TOTAL_WGS), dim3(512), 0, s, p);
  }
  return (int)hipGetLastError();
}

int dsv41_aux_dspark_project_kv_3stage_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::DsparkCommitKv3StageParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_aux_fused::MMAX_COMMIT) return -1;
  hipStream_t s = (hipStream_t)stream_ptr;
  if (p.M <= 16) {
    hipLaunchKernelGGL(
        (dsv41_aux_fused::dsv41_dspark_project_kv_3stage_kernel<1>),
        dim3(dsv41_aux_fused::CKV_TOTAL_WGS), dim3(512), 0, s, p);
  } else if (p.M <= 32) {
    hipLaunchKernelGGL(
        (dsv41_aux_fused::dsv41_dspark_project_kv_3stage_kernel<2>),
        dim3(dsv41_aux_fused::CKV_TOTAL_WGS), dim3(512), 0, s, p);
  } else {
    hipLaunchKernelGGL(
        (dsv41_aux_fused::dsv41_dspark_project_kv_3stage_kernel<3>),
        dim3(dsv41_aux_fused::CKV_TOTAL_WGS), dim3(512), 0, s, p);
  }
  return (int)hipGetLastError();
}

int dsv41_aux_dspark_store_kv_3stage_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::DsparkStoreKv3StageParams*>(params_ptr);
  if (p.M <= 0 || p.M > 256) return -1;
  hipLaunchKernelGGL(
      dsv41_aux_fused::dsv41_dspark_store_kv_3stage_kernel,
      dim3(p.M, 3), dim3(64), 0, (hipStream_t)stream_ptr, p);
  return (int)hipGetLastError();
}

int dsv41_aux_dspark_greedy_accept_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::DsparkGreedyAcceptParams*>(params_ptr);
  if (p.bs <= 0 || p.bs > dsv41_aux_fused::MMAX_ACCEPT) return -1;
  if (p.stride <= 0 || p.gamma < 0) return -2;
  hipLaunchKernelGGL(
      dsv41_aux_fused::dsv41_dspark_greedy_accept_from_ids_kernel,
      dim3(1), dim3(256), 0, (hipStream_t)stream_ptr, p);
  return (int)hipGetLastError();
}

int dsv41_aux_dspark_static_epilogue_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::DsparkStaticEpilogueParams*>(params_ptr);
  if (p.bs <= 0 || p.bs > dsv41_aux_fused::MMAX_ACCEPT) return -1;
  if (p.stride <= 0 || p.cand_stride < p.stride || p.out_tokens_stride < p.stride) return -2;
  hipLaunchKernelGGL(
      dsv41_aux_fused::dsv41_dspark_static_epilogue_kernel,
      dim3(1), dim3(256), 0, (hipStream_t)stream_ptr, p);
  return (int)hipGetLastError();
}

int dsv41_aux_engram_gather_xgmi_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::EngramGatherXgmiParams*>(params_ptr);
  if (p.M <= 0 || p.n_cols <= 0 || p.dim <= 0 || (p.dim & 7) != 0) return -1;
  if (p.block_size <= 0 || (p.block_size & (p.block_size - 1)) != 0 || (p.dim % p.block_size) != 0) return -2;
  const int n_rows = p.M * p.n_cols;
  hipStream_t s = (hipStream_t)stream_ptr;
  if (p.skip_ar != 0 || p.tp <= 1) {
    if (p.mxfp4) {
      hipLaunchKernelGGL(
          (dsv41_aux_fused::dsv41_engram_gather_local_kernel<true>),
          dim3(n_rows), dim3(128), 0, s, p);
    } else {
      hipLaunchKernelGGL(
          (dsv41_aux_fused::dsv41_engram_gather_local_kernel<false>),
          dim3(n_rows), dim3(128), 0, s, p);
    }
  } else {
    if ((size_t)n_rows * (size_t)p.dim * 2u > (size_t)dsv41_aux_fused::ENG_PAYLOAD_BYTES) return -3;
    const int g = (n_rows < dsv41_aux_fused::ENG_MAX_WGS) ? n_rows : dsv41_aux_fused::ENG_MAX_WGS;
    if (p.mxfp4) {
      hipLaunchKernelGGL(
          (dsv41_aux_fused::dsv41_engram_gather_xgmi_kernel<true>),
          dim3(g), dim3(256), 0, s, p);
    } else {
      hipLaunchKernelGGL(
          (dsv41_aux_fused::dsv41_engram_gather_xgmi_kernel<false>),
          dim3(g), dim3(256), 0, s, p);
    }
  }
  return (int)hipGetLastError();
}

int dsv41_aux_mhc_combine_rmsnorm_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::MhcCombineRmsnormParams*>(params_ptr);
  if (p.M <= 0 || p.H_dim <= 0 || (p.H_dim & 7) != 0) return -1;
  hipLaunchKernelGGL(
      dsv41_aux_fused::dsv41_mhc_combine_rmsnorm_kernel,
      dim3(p.M), dim3(640), 0, (hipStream_t)stream_ptr, p);
  return (int)hipGetLastError();
}

int dsv41_aux_engram_gate_xgmi_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::EngramGateXgmiParams*>(params_ptr);
  if (p.M <= 0 || p.M > dsv41_aux_fused::MMAX_IPC) return -1;
  if (p.H_dim <= 0 || p.H_dim > 5120 || (p.H_dim & 7) != 0) return -2;
  if (p.skip_ar == 0 && p.tp > 1) {
    if (p.M * dsv41_aux_fused::HC_MULT > dsv41_aux_fused::ENG_MAX_WGS) return -4;
    if ((size_t)p.M * 5u * (size_t)p.H_dim * 2u > (size_t)dsv41_aux_fused::ENG_PAYLOAD_BYTES) return -3;
  }
  hipLaunchKernelGGL(
      dsv41_aux_fused::dsv41_engram_gate_xgmi_kernel,
      dim3(p.M, dsv41_aux_fused::HC_MULT), dim3(640), 0, (hipStream_t)stream_ptr, p);
  return (int)hipGetLastError();
}

int dsv41_aux_dspark_sharded_accept_xgmi_launch(const void* params_ptr, void* stream_ptr) {
  const auto& p = *reinterpret_cast<const dsv41_aux_fused::DsparkShardedAcceptXgmiParams*>(params_ptr);
  if (p.bs <= 0 || p.bs > dsv41_aux_fused::SACC_MAX_BS) return -1;
  if (p.slots <= 1 || p.slots > dsv41_aux_fused::SACC_MAX_SLOTS) return -2;
  if (p.gamma < p.slots - 1 || p.width <= 0 || p.padded < p.width) return -3;
  if ((p.vocab_start & 3) != 0) return -4;
  if (p.cand_stride < p.slots) return -5;
  if (p.commit_lens_out != nullptr && p.out_tokens_stride < p.slots) return -6;

  // Choose active grid size <= SACC_GRID_WGS (256):
  // With 256 threads/WG and 2 quads/thread = 2048 elems/WG, W=32320 needs 16 WGs/row!
  // bs=1 (6 rows): g=96 (16 chunks/row in P1, 64 chunks in P3 -> 1 wave iter in WG0!)
  // bs=8 (48 rows): g=240 (5 chunks/row in P1, 30 chunks/req in P3!)
  const int rows = p.bs * p.slots;
  const int n_quads = (p.width + 3) >> 2;
  const int q_wgs_per_row = (n_quads + 511) / 512;
  const int p1_pref = rows * q_wgs_per_row;
  const int p3_pref = p.bs * q_wgs_per_row;
  int g = (p1_pref > p3_pref) ? p1_pref : p3_pref;
  if (g < rows) g = rows;
  if (g > dsv41_aux_fused::SACC_GRID_WGS) g = dsv41_aux_fused::SACC_GRID_WGS;
  hipStream_t s = (hipStream_t)stream_ptr;
  if (p.target_fp32) {
    hipLaunchKernelGGL(
        (dsv41_aux_fused::dsv41_dspark_sharded_accept_xgmi_kernel<true>),
        dim3(g), dim3(dsv41_aux_fused::SACC_BLOCK_THREADS), 0, s, p);
  } else {
    hipLaunchKernelGGL(
        (dsv41_aux_fused::dsv41_dspark_sharded_accept_xgmi_kernel<false>),
        dim3(g), dim3(dsv41_aux_fused::SACC_BLOCK_THREADS), 0, s, p);
  }
  return (int)hipGetLastError();
}

}  // extern "C"
