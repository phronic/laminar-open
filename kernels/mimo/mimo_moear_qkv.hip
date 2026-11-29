// SPDX-License-Identifier: Apache-2.0
// V3 High-Occupancy Fused MoE xGMI AR + residual + input_layernorm + block-128 FP8 E4M3FNUZ qkv_proj
// + NeoX RoPE (rotary_dim=64, zero-copy bf16/fp32 cos_sin_cache) + asymmetric K(192)/V(128) KV store.
// Stage A: 32 WGs with 0-barrier 1-pass fast path (wave=row, 2 cols/lane, parallel TP-peer poll, direct pk_fp8).
// Stage B: 196 WGs (TP4 SWA) / 178 WGs (TP4 Full) / 98 WGs (TP8 SWA) with 4-way Split-K + A_SC1 L2-cached intra-GPU reads.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_tp.cuh"
#include "megakernel_tile_guard.cuh"

namespace mimo_moear_qkv {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "mimo_moear_qkv requires TP4 or TP8");
constexpr int H = SPEC_HIDDEN;           // 4096
constexpr int NCH = H / 128;             // 32 block-128 chunks
constexpr int HEAD_DIM = SPEC_HEAD_DIM;  // 192
constexpr float LOG2E = 1.44269504088896340736f;
constexpr int V_DIM = SPEC_VHEAD;        // 128
constexpr int MMAX = 512;
enum { A_SC1 = 16, A_SYS = 17 };

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
constexpr int PAYLOAD_BYTES = MMAX * H * 2;          // 4,194,304 B (512 * 4096 * 2)
constexpr int Q_PAYLOAD_BYTES = MMAX * H;            // 2,097,152 B (2x-smaller INT8 blk128 xGMI payload!)
constexpr int Q_SCALE_OFF = Q_PAYLOAD_BYTES;         // [MMAX, NCH] fp32 scales = 65,536 B
constexpr int FLAG_BYTES = MMAX * 4;                 // 2,048 B (>= NCH*4=128 B for fast16, AND fits 512 per-row flags!)
constexpr int PEER_STRIDE = PAYLOAD_BYTES + FLAG_BYTES;
constexpr int SLOT_BYTES = TP * PEER_STRIDE;
constexpr size_t IPC_BYTES = 2 * (size_t)SLOT_BYTES;
static_assert(Q_SCALE_OFF + MMAX * NCH * 4 <= PAYLOAD_BYTES, "quantized AR payload + scales must fit in PAYLOAD_BYTES");

// TP8 high-batch (M >= 192) 2-stage INT8 Reduce-Scatter + BF16 All-Gather IPC layout (reuses existing IPC_BYTES!):
// Each peer slot (PEER_STRIDE = 4,196,352 B) has PAYLOAD_BYTES = 4,194,304 B:
//   RS INT8 payload:  [0 .. Q_PAYLOAD_BYTES-1]                  (2,097,152 B; each rank only fills owned rows!)
//   RS FP32 scales:   [Q_SCALE_OFF .. Q_SCALE_OFF+65536-1]      (65,536 B)
//   AG BF16 payload:  [AG_PAYLOAD_OFF .. AG_PAYLOAD_OFF+524288-1] (64 owned rows * 4096 * 2 B = 524,288 B per peer!)
//   AG per-row flags: [AG_FLAG_OFF .. AG_FLAG_OFF+256-1]        (64 * 4 B = 256 B per peer!)
//   RS per-row flags: [PAYLOAD_BYTES .. PAYLOAD_BYTES+2048-1]   (512 * 4 B; existing flag region!)
constexpr int RS_MAX_OWN = MMAX / 8;                            // 64 owned rows per rank at MMAX=512
constexpr int AG_PAYLOAD_OFF = Q_SCALE_OFF + MMAX * NCH * 4;    // 2,162,688 B (64KB-aligned)
constexpr int AG_PAYLOAD_BYTES = RS_MAX_OWN * H * 2;            // 524,288 B
constexpr int AG_FLAG_OFF = AG_PAYLOAD_OFF + AG_PAYLOAD_BYTES;  // 2,686,976 B
static_assert(AG_FLAG_OFF + RS_MAX_OWN * 4 <= PAYLOAD_BYTES, "TP8 RS+AG layout must fit in PAYLOAD_BYTES");
struct Params {
  uint8_t* ipc[TP];             // peer IPC buffers: [2][TP][MMAX*H*2 B payload + NCH*4 B flags]
  const uint16_t* x_partial;    // [M, H] bf16 partial (or [M*8, H] down_buf when moe_ids != nullptr)
  const int* moe_ids;           // optional [M, 8] int32; when non-null, Stage A fuses topk-8 reduce!
  const uint16_t* resid;        // [M, H] bf16 pre-MoE residual (or full hidden when skip_ar != 0)
  const uint16_t* gamma;        // [H] bf16 input_layernorm weight
  uint16_t* res_out;            // [M, H] bf16 post-MoE residual
  uint8_t* q_act;               // [2 * MMAX * H] fp8 e4m3fnuz
  float* s_act;                 // [2 * MMAX * NCH] fp32
  float* ss_buf;                // [2 * MMAX * NCH] fp32
  unsigned* ch_ready;           // [2 * NCH] uint32
  const uint8_t* wq_pack;       // [N_QKV/16, NCH, 2, 4, 16, 16] fp8
  const float* sq;              // [ceil(N_QKV/128), NCH] fp32
  const int64_t* positions;     // [M] int64
  const void* cos_sin_cache;    // [max_pos, 64] bf16 or fp32
  const int64_t* locations;     // [M] int64 KV slots (< 0 skips KV write)
  uint16_t* q_out;              // [M, num_q_heads * 192] bf16
  uint16_t* k_cache;            // [num_slots, num_kv_heads, 192] bf16
  uint16_t* v_cache;            // [num_slots, num_kv_heads, 128] bf16
  unsigned* ctl;                // [64]: ctl[0]=epoch (init 1), ctl[1]=done counter, ctl[63]=trips
  int64_t k_stride0;
  int64_t v_stride0;
  int rank;
  int tp;
  int M;
  int num_q_heads;
  int num_kv_heads;
  int skip_ar;
  int cos_sin_bf16;
  float eps;
  float v_scale;
  // Optional fused SWA-128 attention (active when swa_out != nullptr && M <= 16)
  uint16_t* swa_out;            // [M, num_q_heads, 128] bf16 (nullptr disables fused SWA)
  const void* swa_qo_indptr;    // [bs + 1] int32 or int64 (nullptr -> uniform max_q_len)
  const void* swa_kv_indptr;    // [bs + 1] int32 or int64
  const void* swa_kv_indices;   // [total_prefix] int32 or int64
  const void* swa_sinks;        // [num_q_heads] bf16 or fp32 (or nullptr)
  int swa_bs;                   // batch size (1..4)
  int swa_max_q_len;            // max q_len per seq (<= 16)
  int swa_window;               // sliding window size (<= 128)
  int swa_kv_idx_i64;           // bit0=kv_indices_i64, bit1=qo_indptr_i64, bit2=kv_indptr_i64
  int swa_sink_bf16;            // 1 if swa_sinks is bf16, 0 if fp32
  int swa_append_extend_kv;     // 1 for target_verify/draft_extend, 0 when already in kv_indices
  float swa_sm_scale;
  int swa_mode;                 // bit0=preload KV overlap, bit1=KV_FP8 (1=E4M3FNUZ; k_scale=v_scale=1.0)
};
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}
#define BLD(r, off, aux) __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD1(r, off, aux) __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ float load_cs(const void* cs, int64_t idx, int is_bf16) {
  return is_bf16 ? bf2f(reinterpret_cast<const uint16_t*>(cs)[idx])
                 : reinterpret_cast<const float*>(cs)[idx];
}
__device__ __forceinline__ uint32_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ uint32_t f2fp8_u8(float f) {
  f = fminf(240.f, fmaxf(-240.f, f));
  return __builtin_amdgcn_cvt_pk_fp8_f32(f, 0.f, 0, false) & 0xffu;
}
__device__ __forceinline__ void st_u32_sc1(uint32_t* dst, uint32_t val) {
  asm volatile("global_store_dword %0, %1, off sc1" :: "v"(dst), "v"(val) : "memory");
}
__device__ __forceinline__ void load_ext_kv_fp8_sc1(const void* kp0, const void* kp1, const void* vp,
                                                    uint64_t& ek0, uint32_t& ek1, uint64_t& ev) {
  asm volatile(
      "global_load_dwordx2 %0, %3, off sc1\n"
      "global_load_dword %1, %4, off sc1\n"
      "global_load_dwordx2 %2, %5, off sc1\n"
      "s_waitcnt vmcnt(0)"
      : "=&v"(ek0), "=&v"(ek1), "=&v"(ev)
      : "v"(kp0), "v"(kp1), "v"(vp)
      : "memory");
}
__device__ __forceinline__ int pack4_i8(float f0, float f1, float f2, float f3) {
  int i0 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f0)));
  int i1 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f1)));
  int i2 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f2)));
  int i3 = __float2int_rn(fminf(127.f, fmaxf(-127.f, f3)));
  return (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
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
__device__ __forceinline__ v4f mfma_fp8(long a, long b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory"); }
__device__ __forceinline__ float wave_sum64(float v) {
  v += __shfl_xor(v, 1); v += __shfl_xor(v, 2); v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8); v += __shfl_xor(v, 16); v += __shfl_xor(v, 32);
  return v;
}
__device__ __forceinline__ float wave_max64(float v) {
  v = fmaxf(v, __shfl_xor(v, 1)); v = fmaxf(v, __shfl_xor(v, 2)); v = fmaxf(v, __shfl_xor(v, 4));
  v = fmaxf(v, __shfl_xor(v, 8)); v = fmaxf(v, __shfl_xor(v, 16)); v = fmaxf(v, __shfl_xor(v, 32));
  return v;
}
__device__ __forceinline__ float shfl_max16(float v) {
  v = fmaxf(v, __shfl_xor(v, 1));
  v = fmaxf(v, __shfl_xor(v, 2));
  v = fmaxf(v, __shfl_xor(v, 4));
  v = fmaxf(v, __shfl_xor(v, 8));
  return v;
}
__device__ __forceinline__ float wave_sum32(float v) {
  v += __shfl_xor(v, 1); v += __shfl_xor(v, 2); v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8); v += __shfl_xor(v, 16);
  return v;
}
__device__ __forceinline__ void trip(const Params& p, unsigned line) {
  atomicAdd(p.ctl + 63, 1u);
  tile_guard::trip(tile_guard::PRO, line);
}
__device__ __forceinline__ float dpp_sum16(float v) {
  asm volatile("v_add_f32_dpp %0, %1, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v), "v"(v));
  asm volatile("v_add_f32_dpp %0, %1, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v), "v"(v));
  asm volatile("v_add_f32_dpp %0, %1, %2 row_ror:4 row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v), "v"(v));
  asm volatile("v_add_f32_dpp %0, %1, %2 row_ror:8 row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v), "v"(v));
  return v;
}
__device__ __forceinline__ float dpp_max16(float v) {
  asm volatile("v_max_f32_dpp %0, %1, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v), "v"(v));
  asm volatile("v_max_f32_dpp %0, %1, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v), "v"(v));
  asm volatile("v_max_f32_dpp %0, %1, %2 row_ror:4 row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v), "v"(v));
  asm volatile("v_max_f32_dpp %0, %1, %2 row_ror:8 row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v), "v"(v));
  return v;
}
__device__ __forceinline__ float dpp_sum32(float v) {
  v = dpp_sum16(v);
  v += __shfl_xor(v, 16);
  return v;
}
template <int CTRL>
__device__ __forceinline__ float dpp_mov_f(float v) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, true));
}
__device__ __forceinline__ float swa_max16(float v) {
  v = fmaxf(v, dpp_mov_f<0xB1>(v));
  v = fmaxf(v, dpp_mov_f<0x4E>(v));
  v = fmaxf(v, dpp_mov_f<0x124>(v));
  v = fmaxf(v, dpp_mov_f<0x128>(v));
  return v;
}
__device__ __forceinline__ float swa_sum16(float v) {
  v += dpp_mov_f<0xB1>(v);
  v += dpp_mov_f<0x4E>(v);
  v += dpp_mov_f<0x124>(v);
  v += dpp_mov_f<0x128>(v);
  return v;
}
__device__ __forceinline__ float dot12_pk(const v2f q[6], const v2f k[6]) {
  v2f a = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 6; i++) {
    asm("v_pk_fma_f32 %0, %1, %2, %0" : "+v"(a) : "v"(q[i]), "v"(k[i]));
  }
  return a[0] + a[1];
}
__device__ __forceinline__ void dpp_sum16x4(float& a, float& b, float& c, float& d) {
  asm volatile("s_nop 1\n"
               "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %1, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %2, %2, %2 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %3, %3, %3 row_ror:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %1, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %2, %2, %2 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
               "v_add_f32_dpp %3, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
               : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
}
__device__ __forceinline__ float fast_exp2f(float x) { return __builtin_amdgcn_exp2f(x); }
__device__ __forceinline__ float fast_rcpf(float x) { return __builtin_amdgcn_rcpf(x); }
__device__ __forceinline__ float readlane_f(float v, int src) {
  return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), src));
}
__device__ __forceinline__ int64_t load_idx(const void* ptr, int64_t i, int is_i64) {
  return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                : (int64_t)reinterpret_cast<const int32_t*>(ptr)[i];
}
__device__ __forceinline__ float load_sink(const void* sinks, int h, int is_bf16) {
  return is_bf16 ? bf2f(reinterpret_cast<const uint16_t*>(sinks)[h])
                 : reinterpret_cast<const float*>(sinks)[h];
}
__device__ __forceinline__ void st_bf16_sc1(uint16_t* dst, uint16_t val) {
  __hip_atomic_store(dst, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void st_b128_sc1(void* dst, v4i val) {
  asm volatile("global_store_dwordx4 %0, %1, off sc1" :: "v"(dst), "v"(val) : "memory");
}
__device__ __forceinline__ v4i ld_v4i_sc1(const void* base, int byte_off) {
  const auto r = rsrc(base);
  return BLD(r, byte_off, A_SC1);
}
__device__ __forceinline__ v2i ld_v2i_sc1(const void* base, int byte_off) {
  const auto r = rsrc(base);
  return __builtin_amdgcn_raw_buffer_load_b64(r, byte_off, 0, A_SC1);
}
__device__ __forceinline__ void load_ext_kv_sc1(const void* kp0, const void* kp1, const void* vp,
                                                v4i& ek0, v2i& ek1, v4i& ev) {
  asm volatile(
      "global_load_dwordx4 %0, %3, off sc1\n"
      "global_load_dwordx2 %1, %4, off sc1\n"
      "global_load_dwordx4 %2, %5, off sc1\n"
      "s_waitcnt vmcnt(0)"
      : "=&v"(ek0), "=&v"(ek1), "=&v"(ev)
      : "v"(kp0), "v"(kp1), "v"(vp)
      : "memory");
}
__device__ __forceinline__ const void* to_sgpr_ptr(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return (const void*)(((unsigned long long)hi << 32) | lo);
}
__device__ __forceinline__ unsigned inc_ret_llc(unsigned* ptr) {
  unsigned old_val, one = 1u;
  asm volatile("global_atomic_add %0, %1, %2, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
               : "=v"(old_val) : "v"(ptr), "v"(one) : "memory");
  return old_val;
}
__device__ __forceinline__ void store_llc(unsigned* ptr, unsigned val) {
  asm volatile("global_store_dword %0, %1, off sc0 sc1" :: "v"(ptr), "v"(val) : "memory");
}

// V10 High-Occupancy SK16 Paired Fast-Path (M <= 32, template-specialized on SKIP_AR, HAS_MOE, M_LE_8):
//   - 1024 threads/WG (16 waves/WG = 4 waves/SIMD), ~68 VGPRs, 0 VGPR/SGPR spills, 0 scratch.
//   - Stage A: 4-way split (M<=8, 16KB LDS) / 4-way split (M=9..16) / 2-way split (M=17..32) with unconditional
//     v4i topk-8 loads (zero divergence/waitcnt stall), preloaded TP peer IPC descriptors, and fast_rcpf FP8 quant.
//   - Stage B: SK16 (2 chunks/wave -> 16 MFMAs/wave, 2-lane ready poll), zero-bpermute v4f s_act loads,
//     v2f packed LDS reduction, and TP>1 HBM yield so Stage A xGMI fires uncontended.
//   - Supports M = 1..32 (M_LE_8=true for M<=8; M_LE_8=false loops 1..2 M-tiles of 16 reusing weights in registers).
template <bool SKIP_AR, bool HAS_MOE, bool M_LE_8>
__global__ void __launch_bounds__(1024, 1) mimo_moear_qkv_fast16_kernel(Params p) {
  __shared__ union {
    struct {
      v2f red[16][M_LE_8 ? 8 : 16][16];  // 16 KB (M<=8) or 32 KB (M<=32, per M-tile of 16)
      int64_t loc[M_LE_8 ? 8 : 32];
      float cv[M_LE_8 ? 8 : 32][16];
      float sv[M_LE_8 ? 8 : 32][16];
    } qkv;
    struct {
      v4f buf[M_LE_8 ? 3 : 8][8][16][2];  // 12 KB (M<=8) or 32 KB (M<=32)
    } topk;
  } sm;
  __shared__ unsigned s_epoch;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;
  constexpr int RDY_STRIDE_U32 = 32;  // 128B per chunk -> zero false sharing in L2!
  constexpr int KG_STRIDE = M_LE_8 ? 128 : 256;
  constexpr int HALF_STRIDE = KG_STRIDE * 4;
  constexpr int CH_STRIDE = HALF_STRIDE * 2;
  constexpr int MT_QA_STRIDE = NCH * CH_STRIDE;  // 64 KB per M-tile of 16
  constexpr int MT_SA_STRIDE = NCH * 16;         // 512 floats per M-tile of 16

  if (b < NCH) {
    if constexpr (M_LE_8) {
      if (wave >= 8) return;
    }
    if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
    const int c = b;
    const int col8 = lane & 15, gcol = c * 128 + col8 * 8;
    const bool is_gt16 = (!M_LE_8) && (p.M > 16);
    const int sub_row = M_LE_8 ? ((wave & 1) * 4 + (lane >> 4))
                               : (is_gt16 ? ((wave & 7) * 4 + (lane >> 4))
                                          : ((wave & 3) * 4 + (lane >> 4)));
    const bool active_row = M_LE_8 ? (wave < 2 && sub_row < p.M)
                                   : (is_gt16 ? (wave < 8 && sub_row < p.M)
                                              : (wave < 4 && sub_row < p.M));

    v4i res_pk = {0, 0, 0, 0}, gam_pk = {0, 0, 0, 0};
    const bool pre_rg = SKIP_AR || (p.tp <= 1);
    if (pre_rg && active_row) {
      res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)sub_row * H + gcol);
      gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
    }

    v4i self_xp = {0, 0, 0, 0};
    if constexpr (!SKIP_AR) {
      if constexpr (HAS_MOE && M_LE_8) {
        const int grp = wave >> 1;
        const int r_id = (wave & 1) * 4 + (lane >> 4);
        if (r_id < p.M) {
          const v2i ids2 = *reinterpret_cast<const v2i*>(p.moe_ids + r_id * 8 + grp * 2);
          v4i v0 = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(r_id * 8 + grp * 2) * H + gcol);
          v4i v1 = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(r_id * 8 + grp * 2 + 1) * H + gcol);
          if ((unsigned)ids2[0] >= 256u) v0 = (v4i){0, 0, 0, 0};
          if ((unsigned)ids2[1] >= 256u) v1 = (v4i){0, 0, 0, 0};
          const v4f p0 = {
              bf2f((uint32_t)v0[0] & 0xffffu) + bf2f((uint32_t)v1[0] & 0xffffu),
              bf2f((uint32_t)v0[0] >> 16) + bf2f((uint32_t)v1[0] >> 16),
              bf2f((uint32_t)v0[1] & 0xffffu) + bf2f((uint32_t)v1[1] & 0xffffu),
              bf2f((uint32_t)v0[1] >> 16) + bf2f((uint32_t)v1[1] >> 16)};
          const v4f p1 = {
              bf2f((uint32_t)v0[2] & 0xffffu) + bf2f((uint32_t)v1[2] & 0xffffu),
              bf2f((uint32_t)v0[2] >> 16) + bf2f((uint32_t)v1[2] >> 16),
              bf2f((uint32_t)v0[3] & 0xffffu) + bf2f((uint32_t)v1[3] & 0xffffu),
              bf2f((uint32_t)v0[3] >> 16) + bf2f((uint32_t)v1[3] >> 16)};
          if (grp > 0) {
            sm.topk.buf[grp - 1][r_id][col8][0] = p0;
            sm.topk.buf[grp - 1][r_id][col8][1] = p1;
          }
          bar();
          if (grp == 0) {
            const v4f s0 = p0 + sm.topk.buf[0][r_id][col8][0] + sm.topk.buf[1][r_id][col8][0] +
                           sm.topk.buf[2][r_id][col8][0];
            const v4f s1 = p1 + sm.topk.buf[0][r_id][col8][1] + sm.topk.buf[1][r_id][col8][1] +
                           sm.topk.buf[2][r_id][col8][1];
            self_xp[0] = (int)(f2bf(s0[0]) | (f2bf(s0[1]) << 16));
            self_xp[1] = (int)(f2bf(s0[2]) | (f2bf(s0[3]) << 16));
            self_xp[2] = (int)(f2bf(s1[0]) | (f2bf(s1[1]) << 16));
            self_xp[3] = (int)(f2bf(s1[2]) | (f2bf(s1[3]) << 16));
          }
        } else {
          bar();
        }
      } else if constexpr (HAS_MOE) {
        if (!is_gt16) {
          const int grp = wave >> 2;
          if (sub_row < p.M) {
            const v2i ids2 = *reinterpret_cast<const v2i*>(p.moe_ids + sub_row * 8 + grp * 2);
            v4i v0 = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(sub_row * 8 + grp * 2) * H + gcol);
            v4i v1 = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(sub_row * 8 + grp * 2 + 1) * H + gcol);
            if ((unsigned)ids2[0] >= 256u) v0 = (v4i){0, 0, 0, 0};
            if ((unsigned)ids2[1] >= 256u) v1 = (v4i){0, 0, 0, 0};
            const v4f p0 = {
                bf2f((uint32_t)v0[0] & 0xffffu) + bf2f((uint32_t)v1[0] & 0xffffu),
                bf2f((uint32_t)v0[0] >> 16) + bf2f((uint32_t)v1[0] >> 16),
                bf2f((uint32_t)v0[1] & 0xffffu) + bf2f((uint32_t)v1[1] & 0xffffu),
                bf2f((uint32_t)v0[1] >> 16) + bf2f((uint32_t)v1[1] >> 16)};
            const v4f p1 = {
                bf2f((uint32_t)v0[2] & 0xffffu) + bf2f((uint32_t)v1[2] & 0xffffu),
                bf2f((uint32_t)v0[2] >> 16) + bf2f((uint32_t)v1[2] >> 16),
                bf2f((uint32_t)v0[3] & 0xffffu) + bf2f((uint32_t)v1[3] & 0xffffu),
                bf2f((uint32_t)v0[3] >> 16) + bf2f((uint32_t)v1[3] >> 16)};
            if (grp > 0) {
              const int idx_g = (grp - 1) * 2 + (sub_row >> 3);
              sm.topk.buf[idx_g][sub_row & 7][col8][0] = p0;
              sm.topk.buf[idx_g][sub_row & 7][col8][1] = p1;
            }
            bar();
            if (grp == 0) {
              const int hi_r = sub_row >> 3, lo_r = sub_row & 7;
              const v4f s0 = p0 + sm.topk.buf[0 * 2 + hi_r][lo_r][col8][0] +
                             sm.topk.buf[1 * 2 + hi_r][lo_r][col8][0] +
                             sm.topk.buf[2 * 2 + hi_r][lo_r][col8][0];
              const v4f s1 = p1 + sm.topk.buf[0 * 2 + hi_r][lo_r][col8][1] +
                             sm.topk.buf[1 * 2 + hi_r][lo_r][col8][1] +
                             sm.topk.buf[2 * 2 + hi_r][lo_r][col8][1];
              self_xp[0] = (int)(f2bf(s0[0]) | (f2bf(s0[1]) << 16));
              self_xp[1] = (int)(f2bf(s0[2]) | (f2bf(s0[3]) << 16));
              self_xp[2] = (int)(f2bf(s1[0]) | (f2bf(s1[1]) << 16));
              self_xp[3] = (int)(f2bf(s1[2]) | (f2bf(s1[3]) << 16));
            }
          } else {
            bar();
          }
        } else {
          const int grp = wave >> 3;
          if (sub_row < p.M) {
            const v4i id4 = *reinterpret_cast<const v4i*>(p.moe_ids + sub_row * 8 + grp * 4);
            v4i vs[4];
#pragma unroll
            for (int sl = 0; sl < 4; sl++) {
              vs[sl] = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(sub_row * 8 + grp * 4 + sl) * H + gcol);
            }
            v4f p0 = {0.f, 0.f, 0.f, 0.f}, p1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int sl = 0; sl < 4; sl++) {
              if ((unsigned)id4[sl] < 256u) {
                p0[0] += bf2f((uint32_t)vs[sl][0] & 0xffffu); p0[1] += bf2f((uint32_t)vs[sl][0] >> 16);
                p0[2] += bf2f((uint32_t)vs[sl][1] & 0xffffu); p0[3] += bf2f((uint32_t)vs[sl][1] >> 16);
                p1[0] += bf2f((uint32_t)vs[sl][2] & 0xffffu); p1[1] += bf2f((uint32_t)vs[sl][2] >> 16);
                p1[2] += bf2f((uint32_t)vs[sl][3] & 0xffffu); p1[3] += bf2f((uint32_t)vs[sl][3] >> 16);
              }
            }
            if (grp == 1) {
              sm.topk.buf[sub_row >> 3][sub_row & 7][col8][0] = p0;
              sm.topk.buf[sub_row >> 3][sub_row & 7][col8][1] = p1;
            }
            bar();
            if (grp == 0) {
              const v4f s0 = p0 + sm.topk.buf[sub_row >> 3][sub_row & 7][col8][0];
              const v4f s1 = p1 + sm.topk.buf[sub_row >> 3][sub_row & 7][col8][1];
              self_xp[0] = (int)(f2bf(s0[0]) | (f2bf(s0[1]) << 16));
              self_xp[1] = (int)(f2bf(s0[2]) | (f2bf(s0[3]) << 16));
              self_xp[2] = (int)(f2bf(s1[0]) | (f2bf(s1[1]) << 16));
              self_xp[3] = (int)(f2bf(s1[2]) | (f2bf(s1[3]) << 16));
            }
          } else {
            bar();
          }
        }
      } else {
        if (active_row) {
          self_xp = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)sub_row * H + gcol);
        }
        bar();
      }
    } else {
      bar();
    }

    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);
    uint8_t* q_act_p = p.q_act + (size_t)par * (2 * MT_QA_STRIDE);
    float* s_act_p = p.s_act + (size_t)par * (2 * MT_SA_STRIDE);
    float* ss_p = p.ss_buf + (size_t)par * MMAX * NCH;
    unsigned* ready_p = p.ch_ready + (size_t)par * NCH * RDY_STRIDE_U32;

    const auto r_loc = rsrc(p.ipc[p.rank]);
    const auto r_qa = rsrc(q_act_p);
    const auto r_sa = rsrc(s_act_p);
    const auto r_ss = rsrc(ss_p);
    const auto r_rdy = rsrc(ready_p);

    if constexpr (!SKIP_AR) {
      if (p.tp > 1) {
        __amdgpu_buffer_rsrc_t r_peer[TP - 1];
#pragma unroll
        for (int d = 1; d < TP; d++) {
          const int peer = (p.rank + d) & (TP - 1);
          r_peer[d - 1] = rsrc((peer < p.tp) ? p.ipc[peer] : p.ipc[p.rank]);
        }
        if (active_row) {
          const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (sub_row * H + gcol) * 2;
          if (p.tp == TP) {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              __builtin_amdgcn_raw_buffer_store_b128(self_xp, r_peer[d - 1], off, 0, A_SYS);
            }
          } else {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              const int peer = (p.rank + d) & (TP - 1);
              if (peer < p.tp)
                __builtin_amdgcn_raw_buffer_store_b128(self_xp, r_peer[d - 1], off, 0, A_SYS);
            }
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        bar();
        if (tid == 0) {
          const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + PAYLOAD_BYTES + c * 4;
          if (p.tp == TP) {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_peer[d - 1], foff, 0, A_SYS);
            }
          } else {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              const int peer = (p.rank + d) & (TP - 1);
              if (peer < p.tp)
                __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_peer[d - 1], foff, 0, A_SYS);
            }
          }
        }
        if (!pre_rg && active_row) {
          res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)sub_row * H + gcol);
          gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
        }
        if (wave == 0) {
          const bool poll_lane = (lane < p.tp && lane != p.rank);
          const int foff = par * SLOT_BYTES + lane * PEER_STRIDE + PAYLOAD_BYTES + c * 4;
          unsigned f = poll_lane ? (unsigned)BLD1(r_loc, foff, A_SYS) : epoch;
          for (int spin = 0; __any(f != epoch); spin++) {
            if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
            asm volatile("" ::: "memory");
            if (spin >= 512) __builtin_amdgcn_s_sleep(1);
            if (f != epoch) f = (unsigned)BLD1(r_loc, foff, A_SYS);
          }
        }
        bar();
      }
    }

    v4i out_res = {0, 0, 0, 0};
    if (active_row) {
      float h[8], y[8];
      if constexpr (!SKIP_AR) {
        v4i peer_pk[TP - 1];
        if (p.tp > 1) {
          const int base_off = par * SLOT_BYTES + (sub_row * H + gcol) * 2;
          if (p.tp == TP) {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              const int src = (p.rank + d) & (TP - 1);
              peer_pk[d - 1] = BLD(r_loc, base_off + src * PEER_STRIDE, A_SYS);
            }
          } else {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              const int src = (p.rank + d) & (TP - 1);
              if (src < p.tp) peer_pk[d - 1] = BLD(r_loc, base_off + src * PEER_STRIDE, A_SYS);
            }
          }
        }
        float s0[4], s1[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu) + bf2f((uint32_t)self_xp[i] & 0xffffu);
          s1[i] = bf2f((uint32_t)res_pk[i] >> 16) + bf2f((uint32_t)self_xp[i] >> 16);
        }
        if (p.tp > 1) {
          if (p.tp == TP) {
#pragma unroll
            for (int d = 1; d < TP; d++) {
#pragma unroll
              for (int i = 0; i < 4; i++) {
                s0[i] += bf2f((uint32_t)peer_pk[d - 1][i] & 0xffffu);
                s1[i] += bf2f((uint32_t)peer_pk[d - 1][i] >> 16);
              }
            }
          } else {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              const int src = (p.rank + d) & (TP - 1);
              if (src < p.tp) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                  s0[i] += bf2f((uint32_t)peer_pk[d - 1][i] & 0xffffu);
                  s1[i] += bf2f((uint32_t)peer_pk[d - 1][i] >> 16);
                }
              }
            }
          }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
          out_res[i] = (int)(b0 | (b1 << 16));
          h[2 * i] = bf2f(b0);
          h[2 * i + 1] = bf2f(b1);
        }
      } else {
        out_res = res_pk;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          h[2 * i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
          h[2 * i + 1] = bf2f((uint32_t)res_pk[i] >> 16);
        }
      }
      float ss = 0.f, am = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float g0 = bf2f((uint32_t)gam_pk[i] & 0xffffu);
        const float g1 = bf2f((uint32_t)gam_pk[i] >> 16);
        y[2 * i] = h[2 * i] * g0;
        y[2 * i + 1] = h[2 * i + 1] * g1;
        ss += h[2 * i] * h[2 * i] + h[2 * i + 1] * h[2 * i + 1];
        am = fmaxf(am, fmaxf(fabsf(y[2 * i]), fabsf(y[2 * i + 1])));
      }
      ss = dpp_sum16(ss);
      am = dpp_max16(am);
      const float am_c = fmaxf(am, 1.e-10f);
      const float sc = am_c * (1.f / 240.f);
      const float inv_sc = 240.f * fast_rcpf(am_c);
      const uint32_t p0 = (__builtin_amdgcn_cvt_pk_fp8_f32(y[0] * inv_sc, y[1] * inv_sc, 0, false) & 0xffffu) |
                          ((__builtin_amdgcn_cvt_pk_fp8_f32(y[2] * inv_sc, y[3] * inv_sc, 0, false) & 0xffffu) << 16);
      const uint32_t p1 = (__builtin_amdgcn_cvt_pk_fp8_f32(y[4] * inv_sc, y[5] * inv_sc, 0, false) & 0xffffu) |
                          ((__builtin_amdgcn_cvt_pk_fp8_f32(y[6] * inv_sc, y[7] * inv_sc, 0, false) & 0xffffu) << 16);
      const int half_k = col8 >> 3, kg_k = (col8 >> 1) & 3, sub8 = col8 & 1;
      const uint32_t q2 = __shfl_xor(p0, 1);
      const uint32_t q3 = __shfl_xor(p1, 1);
      const int mt = M_LE_8 ? 0 : (sub_row >> 4);
      const int r_in_mt = M_LE_8 ? sub_row : (sub_row & 15);
      if (sub8 == 0) {
        const int qa_off = mt * MT_QA_STRIDE + c * CH_STRIDE + half_k * HALF_STRIDE + kg_k * KG_STRIDE + r_in_mt * 16;
        __builtin_amdgcn_raw_buffer_store_b128((v4i){(int)p0, (int)p1, (int)q2, (int)q3}, r_qa, qa_off, 0, A_SC1);
      }
      if (col8 == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), r_sa, (mt * MT_SA_STRIDE + c * 16 + r_in_mt) * 4, 0, A_SC1);
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ss), r_ss, (sub_row * NCH + c) * 4, 0, A_SC1);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
    if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_rdy, c * (RDY_STRIDE_U32 * 4), 0, A_SC1);
    if (active_row) {
      *reinterpret_cast<v4i*>(p.res_out + (size_t)sub_row * H + gcol) = out_res;
    }
  } else {
    if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);

    const int sb = b - NCH;
    const int q_size = p.num_q_heads * HEAD_DIM, k_size = p.num_kv_heads * HEAD_DIM;
    const int q_wgs = p.num_q_heads * 6, k_wgs = p.num_kv_heads * 6;
    int kind, head_idx, sub, n16_tile, is_rot = 0;
    if (sb < q_wgs) {
      kind = 0; head_idx = sb / 6; const int loc = sb - head_idx * 6;
      if (loc < 2) { is_rot = 1; sub = loc; n16_tile = head_idx * 12 + loc; }
      else { sub = 4 + (loc - 2) * 2; n16_tile = head_idx * 12 + sub; }
    } else if (sb < q_wgs + k_wgs) {
      kind = 1; const int kb_i = sb - q_wgs; head_idx = kb_i / 6; const int loc = kb_i - head_idx * 6;
      if (loc < 2) { is_rot = 1; sub = loc; n16_tile = (q_size / 16) + head_idx * 12 + loc; }
      else { sub = 4 + (loc - 2) * 2; n16_tile = (q_size / 16) + head_idx * 12 + sub; }
    } else {
      kind = 2; const int vb_i = sb - q_wgs - k_wgs; head_idx = vb_i / 4; const int loc = vb_i - head_idx * 4;
      sub = loc * 2; n16_tile = ((q_size + k_size) / 16) + head_idx * 8 + sub;
    }

    const int kb_start = __builtin_amdgcn_readfirstlane(wave * 2);
    const int kg = lane >> 4, c = lane & 15;
    const int n_scale_row = n16_tile >> 3;

    const int n16_2 = is_rot ? (n16_tile + 2) : (n16_tile + 1);
    const auto r_wq = rsrc(p.wq_pack + (size_t)n16_tile * NCH * 2048);
    const auto r_wq2 = rsrc(p.wq_pack + (size_t)n16_2 * NCH * 2048);

    const float* sq_ptr = reinterpret_cast<const float*>(to_sgpr_ptr(p.sq + (size_t)n_scale_row * NCH + kb_start));
    const float ws0 = sq_ptr[0], ws1 = sq_ptr[1];

    if constexpr (!SKIP_AR) {
      if (p.tp > 1) __builtin_amdgcn_s_sleep(16);
    }

    v4i wx0[2], wx1[2], wy0[2], wy1[2];
#pragma unroll
    for (int pk = 0; pk < 2; pk++) {
      wx0[pk] = BLD(r_wq, (kb_start + pk) * 2048 + lane * 16, 2);
      wx1[pk] = BLD(r_wq, (kb_start + pk) * 2048 + 1024 + lane * 16, 2);
      wy0[pk] = BLD(r_wq2, (kb_start + pk) * 2048 + lane * 16, 2);
      wy1[pk] = BLD(r_wq2, (kb_start + pk) * 2048 + 1024 + lane * 16, 2);
    }
    {
      const int r_pre = tid >> 5;
      const int c_pre = lane & 31;
      if (r_pre < p.M) {
        if (kind != 0 && c_pre == 0) sm.qkv.loc[r_pre] = p.locations[r_pre];
        if (is_rot && c_pre < 16) {
          const int d = sub * 16 + c_pre;
          const int64_t cs_base = p.positions[r_pre] * 64;
          sm.qkv.cv[r_pre][c_pre] = load_cs(p.cos_sin_cache, cs_base + d, p.cos_sin_bf16);
          sm.qkv.sv[r_pre][c_pre] = load_cs(p.cos_sin_cache, cs_base + 32 + d, p.cos_sin_bf16);
        }
      }
    }
    bar();
    const unsigned epoch = s_epoch;
    const int par = (int)(epoch & 1u);

    uint8_t* q_act_p = p.q_act + (size_t)par * (2 * MT_QA_STRIDE);
    float* s_act_p = p.s_act + (size_t)par * (2 * MT_SA_STRIDE);
    float* ss_p = p.ss_buf + (size_t)par * MMAX * NCH;
    unsigned* ready_p = p.ch_ready + (size_t)par * NCH * RDY_STRIDE_U32;

    const auto r_ready = rsrc(ready_p);
    const auto r_qa = rsrc(q_act_p);
    const auto r_sa = rsrc(s_act_p);
    const auto r_ss = rsrc(ss_p);

    {
      unsigned tg = (lane < 2) ? (unsigned)BLD1(r_ready, (kb_start + lane) * (RDY_STRIDE_U32 * 4), A_SC1) : epoch;
      for (int spin = 0; __any(tg != epoch); spin++) {
        if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        if (tg != epoch) tg = (unsigned)BLD1(r_ready, (kb_start + lane) * (RDY_STRIDE_U32 * 4), A_SC1);
      }
    }

    const int sa_kg_off = (M_LE_8 ? (kg & 1) : kg) * 16;
    const int n_mt = M_LE_8 ? 1 : ((p.M + 15) >> 4);
    for (int mt = 0; mt < n_mt; mt++) {
      const int m_base = mt * 16;
      const int m_rem = min(16, p.M - m_base);
      const int rc = (c < m_rem) ? c : 0;
      const int qa_lane_off = mt * MT_QA_STRIDE + kg * KG_STRIDE + rc * 16;
      const int sa_mt_off = mt * MT_SA_STRIDE * 4;

      const v4i a0_0 = BLD(r_qa, kb_start * CH_STRIDE + qa_lane_off, A_SC1);
      const v4i a1_0 = BLD(r_qa, kb_start * CH_STRIDE + HALF_STRIDE + qa_lane_off, A_SC1);
      const v4f sa0 = __builtin_bit_cast(v4f, BLD(r_sa, sa_mt_off + kb_start * 64 + sa_kg_off, A_SC1));
      const v4i a0_1 = BLD(r_qa, (kb_start + 1) * CH_STRIDE + qa_lane_off, A_SC1);
      const v4i a1_1 = BLD(r_qa, (kb_start + 1) * CH_STRIDE + HALF_STRIDE + qa_lane_off, A_SC1);
      const v4f sa1 = __builtin_bit_cast(v4f, BLD(r_sa, sa_mt_off + (kb_start + 1) * 64 + sa_kg_off, A_SC1));

      v4f px0 = {0.f, 0.f, 0.f, 0.f}, py0 = {0.f, 0.f, 0.f, 0.f};
      px0 = mfma_fp8(lo64(a0_0), lo64(wx0[0]), px0); px0 = mfma_fp8(hi64(a0_0), hi64(wx0[0]), px0);
      px0 = mfma_fp8(lo64(a1_0), lo64(wx1[0]), px0); px0 = mfma_fp8(hi64(a1_0), hi64(wx1[0]), px0);
      py0 = mfma_fp8(lo64(a0_0), lo64(wy0[0]), py0); py0 = mfma_fp8(hi64(a0_0), hi64(wy0[0]), py0);
      py0 = mfma_fp8(lo64(a1_0), lo64(wy1[0]), py0); py0 = mfma_fp8(hi64(a1_0), hi64(wy1[0]), py0);

      v4f px1 = {0.f, 0.f, 0.f, 0.f}, py1 = {0.f, 0.f, 0.f, 0.f};
      px1 = mfma_fp8(lo64(a0_1), lo64(wx0[1]), px1); px1 = mfma_fp8(hi64(a0_1), hi64(wx0[1]), px1);
      px1 = mfma_fp8(lo64(a1_1), lo64(wx1[1]), px1); px1 = mfma_fp8(hi64(a1_1), hi64(wx1[1]), px1);
      py1 = mfma_fp8(lo64(a0_1), lo64(wy0[1]), py1); py1 = mfma_fp8(hi64(a0_1), hi64(wy0[1]), py1);
      py1 = mfma_fp8(lo64(a1_1), lo64(wy1[1]), py1); py1 = mfma_fp8(hi64(a1_1), hi64(wy1[1]), py1);

      v4f acc_x, acc_y;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float sc0 = sa0[r] * ws0;
        const float sc1 = sa1[r] * ws1;
        acc_x[r] = px0[r] * sc0 + px1[r] * sc1;
        acc_y[r] = py0[r] * sc0 + py1[r] * sc1;
      }

      if (!M_LE_8 || kg < 2) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          sm.qkv.red[wave][kg * 4 + r][c] = (v2f){acc_x[r], acc_y[r]};
        }
      }
      bar();

      const int r_loc = tid >> 5;
      const int ch = lane & 31;
      if (r_loc < m_rem) {
        const int r_id = m_base + r_loc;
        const float ss_v = __int_as_float(BLD1(r_ss, (r_id * NCH + ch) * 4, A_SC1));
        v2f sxy = {0.f, 0.f};
        if (ch < 16) {
#pragma unroll
          for (int w = 0; w < 16; w++) {
            sxy += sm.qkv.red[w][r_loc][ch];
          }
        }
        const float tot = dpp_sum32(ss_v);
        const float ir = rsqrtf(tot / (float)H + p.eps);
        if (ch < 16) {
          const int d16 = ch;
          const float x_raw = sxy[0] * ir, y_raw = sxy[1] * ir;
          const float fx_out = is_rot
              ? (bf2f(f2bf(x_raw)) * sm.qkv.cv[r_id][d16] - bf2f(f2bf(y_raw)) * sm.qkv.sv[r_id][d16])
              : (kind == 2 ? (x_raw * p.v_scale) : x_raw);
          const float fy_out = is_rot
              ? (bf2f(f2bf(y_raw)) * sm.qkv.cv[r_id][d16] + bf2f(f2bf(x_raw)) * sm.qkv.sv[r_id][d16])
              : (kind == 2 ? (y_raw * p.v_scale) : y_raw);
          if (kind == 0) {
            const uint32_t bx = f2bf(fx_out);
            const uint32_t by = f2bf(fy_out);
            const uint32_t p0 = bx | (__shfl_xor(bx, 1) << 16);
            const uint32_t q0 = by | (__shfl_xor(by, 1) << 16);
            if ((d16 & 1) == 0) {
              const int d0 = sub * 16 + d16;
              const int d1 = is_rot ? (32 + d0) : (d0 + 16);
              uint16_t* dst = p.q_out + (size_t)r_id * q_size + (size_t)head_idx * HEAD_DIM;
              *reinterpret_cast<uint32_t*>(dst + d0) = p0;
              *reinterpret_cast<uint32_t*>(dst + d1) = q0;
            }
          } else if ((p.swa_mode & 2) == 0) {
            const uint32_t bx = f2bf(fx_out);
            const uint32_t by = f2bf(fy_out);
            const uint32_t p0 = bx | (__shfl_xor(bx, 1) << 16);
            const uint32_t q0 = by | (__shfl_xor(by, 1) << 16);
            if ((d16 & 1) == 0) {
              const int d0 = sub * 16 + d16;
              const int d1 = is_rot ? (32 + d0) : (d0 + 16);
              const int64_t loc = sm.qkv.loc[r_id];
              if (loc >= 0) {
                if (kind == 1) {
                  uint16_t* dst = p.k_cache + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
                  *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                  *reinterpret_cast<uint32_t*>(dst + d1) = q0;
                } else {
                  uint16_t* dst = p.v_cache + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
                  *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                  *reinterpret_cast<uint32_t*>(dst + d1) = q0;
                }
              }
            }
          } else {
            const uint32_t fx8 = f2fp8_u8(fx_out);
            const uint32_t fy8 = f2fp8_u8(fy_out);
            const uint32_t p01 = fx8 | (__shfl_xor(fx8, 1) << 8);
            const uint32_t p0123 = p01 | (__shfl_xor(p01, 2) << 16);
            const uint32_t q01 = fy8 | (__shfl_xor(fy8, 1) << 8);
            const uint32_t q0123 = q01 | (__shfl_xor(q01, 2) << 16);
            if ((d16 & 3) == 0) {
              const int d0 = sub * 16 + d16;
              const int d1 = is_rot ? (32 + d0) : (d0 + 16);
              const int64_t loc = sm.qkv.loc[r_id];
              if (loc >= 0) {
                if (kind == 1) {
                  uint8_t* dst = reinterpret_cast<uint8_t*>(p.k_cache) + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
                  *reinterpret_cast<uint32_t*>(dst + d0) = p0123;
                  *reinterpret_cast<uint32_t*>(dst + d1) = q0123;
                } else {
                  uint8_t* dst = reinterpret_cast<uint8_t*>(p.v_cache) + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
                  *reinterpret_cast<uint32_t*>(dst + d0) = p0123;
                  *reinterpret_cast<uint32_t*>(dst + d1) = q0123;
                }
              }
            }
          }
        }
      }
      if (!M_LE_8 && mt + 1 < n_mt) bar();
    }
  }
  if (tid == 0) {
    if (inc_ret_llc(p.ctl + 16) + 1u == (unsigned)gridDim.x) {
      store_llc(p.ctl + 16, 0u);
      store_llc(p.ctl + 0, s_epoch + 1u);
    }
  }
}

// =========================================================================
// V10 Fused MoE AR + RMSNorm + FP8 QKV + RoPE + KV Store + SWA-128 Attention (M <= 16, bs <= 16)
//   - 1024 threads/WG (16 waves/WG), 276 WGs <= 304 CUs, 0 VGPR/SGPR spills, 0 scratch!
//   - Stage A: 4-way split (M<=8, 16KB LDS) / 4-way split (M=9..16), unconditional topk-8 loads,
//     preloaded TP peer IPC descriptors, fast_rcpf FP8 quant.
//   - Stage B: SK16 (2 chunks/wave -> 16 MFMAs/wave), zero-bpermute v4f s_act loads, v2f packed LDS red,
//     per-wave Q readiness flags, and TP>1 HBM yield so Stage A xGMI fires uncontended.
//   - Stage C:
//     * M <= 8: 8 active waves/WG (128 WGs), pinned pre-unpacked kf, overlapped KV-check + non-blocking
//       extend K/V loads hidden behind v_pk_fma_f32 prefix Q*K + interleaved dpp_sum16x4!
//     * M = 9..16: 16 active waves/WG (2 rows/WG, 128 WGs -> SINGLE PASS, 0 SGPR spills!).
// =========================================================================
template <bool SKIP_AR, bool HAS_MOE, bool M_LE_8>
__device__ __forceinline__ void swa_stage_a(const Params& p, unsigned* s_epoch_ptr, v4f (*topk_buf)[8][16][2]) {
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, c = blockIdx.x;
  if constexpr (M_LE_8) {
    if (wave >= 8) return;
  }
  constexpr int RDY_STRIDE_U32 = 32;
  constexpr int KG_STRIDE = M_LE_8 ? 128 : 256;
  constexpr int HALF_STRIDE = KG_STRIDE * 4;
  constexpr int CH_STRIDE = HALF_STRIDE * 2;
  if (tid == 0) *s_epoch_ptr = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  const int col8 = lane & 15, gcol = c * 128 + col8 * 8;
  const int sub_row = M_LE_8 ? ((wave & 1) * 4 + (lane >> 4)) : ((wave & 3) * 4 + (lane >> 4));
  const bool active_row = M_LE_8 ? (wave < 2 && sub_row < p.M) : (wave < 4 && sub_row < p.M);

  v4i res_pk = {0, 0, 0, 0}, gam_pk = {0, 0, 0, 0};
  const bool pre_rg = SKIP_AR || (p.tp <= 1);
  if (pre_rg && active_row) {
    res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)sub_row * H + gcol);
    gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
  }

  v4i self_xp = {0, 0, 0, 0};
  if constexpr (!SKIP_AR) {
    if constexpr (HAS_MOE && M_LE_8) {
      const int grp = wave >> 1;
      const int r_id = (wave & 1) * 4 + (lane >> 4);
      if (r_id < p.M) {
        const v2i ids2 = *reinterpret_cast<const v2i*>(p.moe_ids + r_id * 8 + grp * 2);
        v4i v0 = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(r_id * 8 + grp * 2) * H + gcol);
        v4i v1 = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(r_id * 8 + grp * 2 + 1) * H + gcol);
        if ((unsigned)ids2[0] >= 256u) v0 = (v4i){0, 0, 0, 0};
        if ((unsigned)ids2[1] >= 256u) v1 = (v4i){0, 0, 0, 0};
        const v4f p0 = {
            bf2f((uint32_t)v0[0] & 0xffffu) + bf2f((uint32_t)v1[0] & 0xffffu),
            bf2f((uint32_t)v0[0] >> 16) + bf2f((uint32_t)v1[0] >> 16),
            bf2f((uint32_t)v0[1] & 0xffffu) + bf2f((uint32_t)v1[1] & 0xffffu),
            bf2f((uint32_t)v0[1] >> 16) + bf2f((uint32_t)v1[1] >> 16)};
        const v4f p1 = {
            bf2f((uint32_t)v0[2] & 0xffffu) + bf2f((uint32_t)v1[2] & 0xffffu),
            bf2f((uint32_t)v0[2] >> 16) + bf2f((uint32_t)v1[2] >> 16),
            bf2f((uint32_t)v0[3] & 0xffffu) + bf2f((uint32_t)v1[3] & 0xffffu),
            bf2f((uint32_t)v0[3] >> 16) + bf2f((uint32_t)v1[3] >> 16)};
        if (grp > 0) {
          topk_buf[grp - 1][r_id][col8][0] = p0;
          topk_buf[grp - 1][r_id][col8][1] = p1;
        }
        bar();
        if (grp == 0) {
          const v4f s0 = p0 + topk_buf[0][r_id][col8][0] + topk_buf[1][r_id][col8][0] + topk_buf[2][r_id][col8][0];
          const v4f s1 = p1 + topk_buf[0][r_id][col8][1] + topk_buf[1][r_id][col8][1] + topk_buf[2][r_id][col8][1];
          self_xp[0] = (int)(f2bf(s0[0]) | (f2bf(s0[1]) << 16));
          self_xp[1] = (int)(f2bf(s0[2]) | (f2bf(s0[3]) << 16));
          self_xp[2] = (int)(f2bf(s1[0]) | (f2bf(s1[1]) << 16));
          self_xp[3] = (int)(f2bf(s1[2]) | (f2bf(s1[3]) << 16));
        }
      } else {
        bar();
      }
    } else if constexpr (HAS_MOE) {
      const int grp = wave >> 2;
      if (sub_row < p.M) {
        const v2i ids2 = *reinterpret_cast<const v2i*>(p.moe_ids + sub_row * 8 + grp * 2);
        v4i v0 = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(sub_row * 8 + grp * 2) * H + gcol);
        v4i v1 = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(sub_row * 8 + grp * 2 + 1) * H + gcol);
        if ((unsigned)ids2[0] >= 256u) v0 = (v4i){0, 0, 0, 0};
        if ((unsigned)ids2[1] >= 256u) v1 = (v4i){0, 0, 0, 0};
        const v4f p0 = {
            bf2f((uint32_t)v0[0] & 0xffffu) + bf2f((uint32_t)v1[0] & 0xffffu),
            bf2f((uint32_t)v0[0] >> 16) + bf2f((uint32_t)v1[0] >> 16),
            bf2f((uint32_t)v0[1] & 0xffffu) + bf2f((uint32_t)v1[1] & 0xffffu),
            bf2f((uint32_t)v0[1] >> 16) + bf2f((uint32_t)v1[1] >> 16)};
        const v4f p1 = {
            bf2f((uint32_t)v0[2] & 0xffffu) + bf2f((uint32_t)v1[2] & 0xffffu),
            bf2f((uint32_t)v0[2] >> 16) + bf2f((uint32_t)v1[2] >> 16),
            bf2f((uint32_t)v0[3] & 0xffffu) + bf2f((uint32_t)v1[3] & 0xffffu),
            bf2f((uint32_t)v0[3] >> 16) + bf2f((uint32_t)v1[3] >> 16)};
        if (grp > 0) {
          const int idx_g = (grp - 1) * 2 + (sub_row >> 3);
          topk_buf[idx_g][sub_row & 7][col8][0] = p0;
          topk_buf[idx_g][sub_row & 7][col8][1] = p1;
        }
        bar();
        if (grp == 0) {
          const int hi_r = sub_row >> 3, lo_r = sub_row & 7;
          const v4f s0 = p0 + topk_buf[0 * 2 + hi_r][lo_r][col8][0] +
                         topk_buf[1 * 2 + hi_r][lo_r][col8][0] +
                         topk_buf[2 * 2 + hi_r][lo_r][col8][0];
          const v4f s1 = p1 + topk_buf[0 * 2 + hi_r][lo_r][col8][1] +
                         topk_buf[1 * 2 + hi_r][lo_r][col8][1] +
                         topk_buf[2 * 2 + hi_r][lo_r][col8][1];
          self_xp[0] = (int)(f2bf(s0[0]) | (f2bf(s0[1]) << 16));
          self_xp[1] = (int)(f2bf(s0[2]) | (f2bf(s0[3]) << 16));
          self_xp[2] = (int)(f2bf(s1[0]) | (f2bf(s1[1]) << 16));
          self_xp[3] = (int)(f2bf(s1[2]) | (f2bf(s1[3]) << 16));
        }
      } else {
        bar();
      }
    } else {
      if (active_row) self_xp = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)sub_row * H + gcol);
      bar();
    }
  } else {
    bar();
  }

  const unsigned epoch = *s_epoch_ptr;
  const int par = (int)(epoch & 1u);
  const auto r_loc = rsrc(p.ipc[p.rank]);
  const auto r_qa = rsrc(p.q_act + (size_t)par * NCH * 2048);
  const auto r_sa = rsrc(p.s_act + (size_t)par * NCH * 16);
  const auto r_ss = rsrc(p.ss_buf + (size_t)par * MMAX * NCH);
  const auto r_rdy = rsrc(p.ch_ready + (size_t)par * NCH * RDY_STRIDE_U32);

  if constexpr (!SKIP_AR) {
    if (p.tp > 1) {
      __amdgpu_buffer_rsrc_t r_peer[TP - 1];
#pragma unroll
      for (int d = 1; d < TP; d++) {
        const int peer = (p.rank + d) & (TP - 1);
        r_peer[d - 1] = rsrc((peer < p.tp) ? p.ipc[peer] : p.ipc[p.rank]);
      }
      if (active_row) {
        const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (sub_row * H + gcol) * 2;
        if (p.tp == TP) {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            __builtin_amdgcn_raw_buffer_store_b128(self_xp, r_peer[d - 1], off, 0, A_SYS);
          }
        } else {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            const int peer = (p.rank + d) & (TP - 1);
            if (peer < p.tp)
              __builtin_amdgcn_raw_buffer_store_b128(self_xp, r_peer[d - 1], off, 0, A_SYS);
          }
        }
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + PAYLOAD_BYTES + c * 4;
        if (p.tp == TP) {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_peer[d - 1], foff, 0, A_SYS);
          }
        } else {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            const int peer = (p.rank + d) & (TP - 1);
            if (peer < p.tp)
              __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_peer[d - 1], foff, 0, A_SYS);
          }
        }
      }
      if (!pre_rg && active_row) {
        res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)sub_row * H + gcol);
        gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
      }
      if (wave == 0) {
        const bool poll_lane = (lane < p.tp && lane != p.rank);
        const int foff = par * SLOT_BYTES + lane * PEER_STRIDE + PAYLOAD_BYTES + c * 4;
        unsigned f = poll_lane ? (unsigned)BLD1(r_loc, foff, A_SYS) : epoch;
        for (int spin = 0; __any(f != epoch); spin++) {
          if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          if (f != epoch) f = (unsigned)BLD1(r_loc, foff, A_SYS);
        }
      }
      bar();
    }
  }

  v4i out_res = {0, 0, 0, 0};
  if (active_row) {
    float h[8], y[8];
    if constexpr (!SKIP_AR) {
      v4i peer_pk[TP - 1];
      if (p.tp > 1) {
        const int base_off = par * SLOT_BYTES + (sub_row * H + gcol) * 2;
        if (p.tp == TP) {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            const int src = (p.rank + d) & (TP - 1);
            peer_pk[d - 1] = BLD(r_loc, base_off + src * PEER_STRIDE, A_SYS);
          }
        } else {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            const int src = (p.rank + d) & (TP - 1);
            if (src < p.tp) peer_pk[d - 1] = BLD(r_loc, base_off + src * PEER_STRIDE, A_SYS);
          }
        }
      }
      float s0[4], s1[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        s0[i] = bf2f((uint32_t)res_pk[i] & 0xffffu) + bf2f((uint32_t)self_xp[i] & 0xffffu);
        s1[i] = bf2f((uint32_t)res_pk[i] >> 16) + bf2f((uint32_t)self_xp[i] >> 16);
      }
      if (p.tp > 1) {
        if (p.tp == TP) {
#pragma unroll
          for (int d = 1; d < TP; d++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
              s0[i] += bf2f((uint32_t)peer_pk[d - 1][i] & 0xffffu);
              s1[i] += bf2f((uint32_t)peer_pk[d - 1][i] >> 16);
            }
          }
        } else {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            const int src = (p.rank + d) & (TP - 1);
            if (src < p.tp) {
#pragma unroll
              for (int i = 0; i < 4; i++) {
                s0[i] += bf2f((uint32_t)peer_pk[d - 1][i] & 0xffffu);
                s1[i] += bf2f((uint32_t)peer_pk[d - 1][i] >> 16);
              }
            }
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t b0 = f2bf(s0[i]), b1 = f2bf(s1[i]);
        out_res[i] = (int)(b0 | (b1 << 16));
        h[2 * i] = bf2f(b0);
        h[2 * i + 1] = bf2f(b1);
      }
    } else {
      out_res = res_pk;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        h[2 * i] = bf2f((uint32_t)res_pk[i] & 0xffffu);
        h[2 * i + 1] = bf2f((uint32_t)res_pk[i] >> 16);
      }
    }
    float ss = 0.f, am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float g0 = bf2f((uint32_t)gam_pk[i] & 0xffffu);
      const float g1 = bf2f((uint32_t)gam_pk[i] >> 16);
      y[2 * i] = h[2 * i] * g0;
      y[2 * i + 1] = h[2 * i + 1] * g1;
      ss += h[2 * i] * h[2 * i] + h[2 * i + 1] * h[2 * i + 1];
      am = fmaxf(am, fmaxf(fabsf(y[2 * i]), fabsf(y[2 * i + 1])));
    }
    ss = dpp_sum16(ss);
    am = dpp_max16(am);
    const float am_c = fmaxf(am, 1.e-10f);
    const float sc = am_c * (1.f / 240.f);
    const float inv_sc = 240.f * fast_rcpf(am_c);
    const uint32_t p0 = (__builtin_amdgcn_cvt_pk_fp8_f32(y[0] * inv_sc, y[1] * inv_sc, 0, false) & 0xffffu) |
                        ((__builtin_amdgcn_cvt_pk_fp8_f32(y[2] * inv_sc, y[3] * inv_sc, 0, false) & 0xffffu) << 16);
    const uint32_t p1 = (__builtin_amdgcn_cvt_pk_fp8_f32(y[4] * inv_sc, y[5] * inv_sc, 0, false) & 0xffffu) |
                        ((__builtin_amdgcn_cvt_pk_fp8_f32(y[6] * inv_sc, y[7] * inv_sc, 0, false) & 0xffffu) << 16);
    const int half_k = col8 >> 3, kg_k = (col8 >> 1) & 3, sub8 = col8 & 1;
    const uint32_t q2 = __shfl_xor(p0, 1);
    const uint32_t q3 = __shfl_xor(p1, 1);
    if (sub8 == 0) {
      const int qa_off = c * CH_STRIDE + half_k * HALF_STRIDE + kg_k * KG_STRIDE + sub_row * 16;
      __builtin_amdgcn_raw_buffer_store_b128((v4i){(int)p0, (int)p1, (int)q2, (int)q3}, r_qa, qa_off, 0, A_SC1);
    }
    if (col8 == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), r_sa, (c * 16 + sub_row) * 4, 0, A_SC1);
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(ss), r_ss, (sub_row * NCH + c) * 4, 0, A_SC1);
    }
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  bar();
  if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_rdy, c * (RDY_STRIDE_U32 * 4), 0, A_SC1);
  if (active_row) {
    *reinterpret_cast<v4i*>(p.res_out + (size_t)sub_row * H + gcol) = out_res;
  }
}

template <bool SKIP_AR, bool PRELOAD_KV, bool KV_FP8 = false>
__device__ __forceinline__ void swa_stage_c_m8(const Params& p, unsigned* s_epoch_ptr,
                                               float2* s_ml, float (*s_o)[128],
                                               int q_size, int k_wgs, int v_wgs, int stage_b_wgs) {
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;
  if (wave >= 8) return;
  constexpr int RDY_STRIDE_U32 = 32;
  constexpr int SWA_CNT_BASE = 2 * NCH * RDY_STRIDE_U32;

  if (tid == 0) *s_epoch_ptr = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  bar();
  const unsigned epoch = *s_epoch_ptr;
  const int par = (int)(epoch & 1u);
  const int swa_id = b - NCH - stage_b_wgs;
  const int n_slots = p.M;
  const int n_swa_wgs = p.num_q_heads * n_slots;
  if (swa_id >= n_swa_wgs) return;
  const int sub = lane & 15;
  const int grp_in_wave = lane >> 4;
  const float sm_scale_log2 = p.swa_sm_scale * LOG2E;
  const unsigned* sb_rdy = p.ch_ready + SWA_CNT_BASE + (size_t)par * (140 * 32);
  const int r_qh = swa_id / n_slots;
  const int r_row = swa_id - r_qh * n_slots;
  const int kvh = (r_qh * p.num_kv_heads) / p.num_q_heads;

  const int qo_i64 = (p.swa_kv_idx_i64 >> 1) & 1;
  const int kvi_i64 = (p.swa_kv_idx_i64 >> 2) & 1;
  const int kv_idx_i64 = p.swa_kv_idx_i64 & 1;
  int seq = 0, qo_start = 0, q_len = p.M;
  if (p.swa_bs == 1) {
    qo_start = p.swa_qo_indptr ? (int)load_idx(p.swa_qo_indptr, 0, qo_i64) : 0;
    q_len = p.swa_qo_indptr ? ((int)load_idx(p.swa_qo_indptr, 1, qo_i64) - qo_start) : p.swa_max_q_len;
  } else {
    for (int s_i = 0; s_i < p.swa_bs; s_i++) {
      const int qs = p.swa_qo_indptr ? (int)load_idx(p.swa_qo_indptr, s_i, qo_i64) : (s_i * p.swa_max_q_len);
      const int qe = p.swa_qo_indptr ? (int)load_idx(p.swa_qo_indptr, s_i + 1, qo_i64) : ((s_i + 1) * p.swa_max_q_len);
      if (r_row >= qs && r_row < qe) { seq = s_i; qo_start = qs; q_len = qe - qs; break; }
    }
  }
  const int q_m = r_row - qo_start;
  if (r_row < p.M && q_m >= 0 && q_m < q_len) {
    if (wave >= 8) { bar(); bar(); } else {
    const int kv_start = (int)load_idx(p.swa_kv_indptr, seq, kvi_i64);
    const int prefix_len = (int)load_idx(p.swa_kv_indptr, seq + 1, kvi_i64) - kv_start;
    const int total_kv = p.swa_append_extend_kv ? (prefix_len + q_len) : prefix_len;
    const int eff_prefix = p.swa_append_extend_kv ? prefix_len : (prefix_len - q_len);
    const int q_pos = eff_prefix + q_m;
    const int kv_hi = min(total_kv, q_pos + 1);
    const int kv_lo_q = (p.swa_window > 0) ? max(0, q_pos - p.swa_window) : 0;

    const int pre_hi = min(kv_hi, eff_prefix);
    const int n_pre = max(0, pre_hi - kv_lo_q);
    const int ext_lo = max(kv_lo_q, eff_prefix);
    const int n_ext = max(0, kv_hi - ext_lo);

    int64_t my_pre_sl = -1;
    if (lane < 16) {
      const int t = wave * 16 + lane;
      if (t < n_pre) my_pre_sl = load_idx(p.swa_kv_indices, kv_start + kv_lo_q + t, kv_idx_i64);
    }
    int64_t my_ext_sl = -1;
    if (lane >= 16 && lane < 20) {
      const int t = wave * 4 + (lane - 16);
      if (t < n_ext) {
        const int kv_idx = ext_lo + t;
        my_ext_sl = p.swa_append_extend_kv
                        ? p.locations[qo_start + (kv_idx - prefix_len)]
                        : load_idx(p.swa_kv_indices, kv_start + kv_idx, kv_idx_i64);
      }
    }
    const float sink_log2 = p.swa_sinks ? (load_sink(p.swa_sinks, r_qh, p.swa_sink_bf16) * LOG2E) : -1e30f;

    int64_t pre_sl[4];
    const int32_t pre_lo = (int32_t)(uint32_t)my_pre_sl;
    const int32_t pre_hi32 = (int32_t)(uint32_t)((uint64_t)my_pre_sl >> 32);
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const int src = grp_in_wave * 4 + it;
      pre_sl[it] = (int64_t)(((uint64_t)(uint32_t)__shfl(pre_hi32, src) << 32) | (uint32_t)__shfl(pre_lo, src));
    }
    const int64_t ext_sl = (int64_t)(((uint64_t)(uint32_t)__shfl((int32_t)(uint32_t)((uint64_t)my_ext_sl >> 32), 16 + grp_in_wave) << 32) |
                                     (uint32_t)__shfl((int32_t)(uint32_t)my_ext_sl, 16 + grp_in_wave));

    const uint16_t* k_base = p.k_cache + (size_t)kvh * HEAD_DIM;
    const uint16_t* v_base = p.v_cache + (size_t)kvh * V_DIM + sub * 8;
    const uint8_t* k_base8 = reinterpret_cast<const uint8_t*>(p.k_cache) + (size_t)kvh * HEAD_DIM;
    const uint8_t* v_base8 = reinterpret_cast<const uint8_t*>(p.v_cache) + (size_t)kvh * V_DIM + sub * 8;
    constexpr bool kv_is_fp8 = KV_FP8;
    uint32_t pre_mask = 0u;
#pragma unroll
    for (int it = 0; it < 4; it++) pre_mask |= ((pre_sl[it] >= 0) ? (1u << it) : 0u);

    float kf[4][12];
    float vf[4][8];
    if constexpr (PRELOAD_KV) {
      if constexpr (!SKIP_AR) {
        if (p.tp > 1) __builtin_amdgcn_s_sleep(16);
      }
      if constexpr (!kv_is_fp8) {
        v4i kk0[4]; v2i kk1[4]; v4i vv[4];
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint16_t* kp = k_base + sl * p.k_stride0;
          kk0[it] = *reinterpret_cast<const v4i*>(kp + sub * 8);
          kk1[it] = *reinterpret_cast<const v2i*>(kp + 128 + sub * 4);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint16_t* vp = v_base + sl * p.v_stride0;
          vv[it] = *reinterpret_cast<const v4i*>(vp);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            kf[it][i * 2 + 0] = bf2f((uint32_t)kk0[it][i] & 0xffffu);
            kf[it][i * 2 + 1] = bf2f((uint32_t)kk0[it][i] >> 16);
          }
          kf[it][8] = bf2f((uint32_t)kk1[it][0] & 0xffffu);
          kf[it][9] = bf2f((uint32_t)kk1[it][0] >> 16);
          kf[it][10] = bf2f((uint32_t)kk1[it][1] & 0xffffu);
          kf[it][11] = bf2f((uint32_t)kk1[it][1] >> 16);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            vf[it][i * 2 + 0] = bf2f((uint32_t)vv[it][i] & 0xffffu);
            vf[it][i * 2 + 1] = bf2f((uint32_t)vv[it][i] >> 16);
          }
        }
      } else {
        uint64_t kk0_8[4]; uint32_t kk1_8[4]; uint64_t vv_8[4];
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint8_t* kp8 = k_base8 + sl * p.k_stride0;
          kk0_8[it] = *reinterpret_cast<const uint64_t*>(kp8 + sub * 8);
          kk1_8[it] = *reinterpret_cast<const uint32_t*>(kp8 + 128 + sub * 4);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint8_t* vp8 = v_base8 + sl * p.v_stride0;
          vv_8[it] = *reinterpret_cast<const uint64_t*>(vp8);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)kk0_8[it], false);
          const v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)kk0_8[it], true);
          const v2f f2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(kk0_8[it] >> 32), false);
          const v2f f3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(kk0_8[it] >> 32), true);
          const v2f f4 = __builtin_amdgcn_cvt_pk_f32_fp8((int)kk1_8[it], false);
          const v2f f5 = __builtin_amdgcn_cvt_pk_f32_fp8((int)kk1_8[it], true);
          kf[it][0] = f0[0]; kf[it][1] = f0[1]; kf[it][2] = f1[0]; kf[it][3] = f1[1];
          kf[it][4] = f2[0]; kf[it][5] = f2[1]; kf[it][6] = f3[0]; kf[it][7] = f3[1];
          kf[it][8] = f4[0]; kf[it][9] = f4[1]; kf[it][10] = f5[0]; kf[it][11] = f5[1];
          const v2f v0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)vv_8[it], false);
          const v2f v1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)vv_8[it], true);
          const v2f v2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(vv_8[it] >> 32), false);
          const v2f v3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(vv_8[it] >> 32), true);
          vf[it][0] = v0[0]; vf[it][1] = v0[1]; vf[it][2] = v1[0]; vf[it][3] = v1[1];
          vf[it][4] = v2[0]; vf[it][5] = v2[1]; vf[it][6] = v3[0]; vf[it][7] = v3[1];
        }
      }
#pragma unroll
      for (int it = 0; it < 4; it++) {
#pragma unroll
        for (int i = 0; i < 12; i++) asm volatile("" : "+v"(kf[it][i]));
      }
    }

    const auto r_sb = rsrc(sb_rdy);
    if (wave == 0) {
      const int target_sb = k_wgs + v_wgs + r_qh * 6 + lane;
      const int f_off = target_sb * 128 + (r_row >> 1) * 4;
      unsigned f = (lane < 6) ? (unsigned)BLD1(r_sb, f_off, A_SC1) : epoch;
#pragma nounroll
      for (int spin = 0; __any(f != epoch); spin++) {
        if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
        asm volatile("" ::: "memory");
        if (spin >= 512) __builtin_amdgcn_s_sleep(1);
        if (f != epoch) f = (unsigned)BLD1(r_sb, f_off, A_SC1);
      }
    }
    bar();
    asm volatile("" ::: "memory");

    const uint16_t* qp = p.q_out + (size_t)r_row * q_size + (size_t)r_qh * HEAD_DIM;
    const auto r_qp = rsrc(qp);
    const v4i q0 = BLD(r_qp, sub * 16, A_SC1);
    const v2i q1 = __builtin_amdgcn_raw_buffer_load_b64(r_qp, 256 + sub * 8, 0, A_SC1);
    if constexpr (!PRELOAD_KV) {
      if constexpr (!kv_is_fp8) {
        v4i kk0[4]; v2i kk1[4]; v4i vv[4];
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint16_t* kp = k_base + sl * p.k_stride0;
          kk0[it] = *reinterpret_cast<const v4i*>(kp + sub * 8);
          kk1[it] = *reinterpret_cast<const v2i*>(kp + 128 + sub * 4);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint16_t* vp = v_base + sl * p.v_stride0;
          vv[it] = *reinterpret_cast<const v4i*>(vp);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            kf[it][i * 2 + 0] = bf2f((uint32_t)kk0[it][i] & 0xffffu);
            kf[it][i * 2 + 1] = bf2f((uint32_t)kk0[it][i] >> 16);
          }
          kf[it][8] = bf2f((uint32_t)kk1[it][0] & 0xffffu);
          kf[it][9] = bf2f((uint32_t)kk1[it][0] >> 16);
          kf[it][10] = bf2f((uint32_t)kk1[it][1] & 0xffffu);
          kf[it][11] = bf2f((uint32_t)kk1[it][1] >> 16);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            vf[it][i * 2 + 0] = bf2f((uint32_t)vv[it][i] & 0xffffu);
            vf[it][i * 2 + 1] = bf2f((uint32_t)vv[it][i] >> 16);
          }
        }
      } else {
        uint64_t kk0_8[4]; uint32_t kk1_8[4]; uint64_t vv_8[4];
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint8_t* kp8 = k_base8 + sl * p.k_stride0;
          kk0_8[it] = *reinterpret_cast<const uint64_t*>(kp8 + sub * 8);
          kk1_8[it] = *reinterpret_cast<const uint32_t*>(kp8 + 128 + sub * 4);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint8_t* vp8 = v_base8 + sl * p.v_stride0;
          vv_8[it] = *reinterpret_cast<const uint64_t*>(vp8);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)kk0_8[it], false);
          const v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)kk0_8[it], true);
          const v2f f2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(kk0_8[it] >> 32), false);
          const v2f f3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(kk0_8[it] >> 32), true);
          const v2f f4 = __builtin_amdgcn_cvt_pk_f32_fp8((int)kk1_8[it], false);
          const v2f f5 = __builtin_amdgcn_cvt_pk_f32_fp8((int)kk1_8[it], true);
          kf[it][0] = f0[0]; kf[it][1] = f0[1]; kf[it][2] = f1[0]; kf[it][3] = f1[1];
          kf[it][4] = f2[0]; kf[it][5] = f2[1]; kf[it][6] = f3[0]; kf[it][7] = f3[1];
          kf[it][8] = f4[0]; kf[it][9] = f4[1]; kf[it][10] = f5[0]; kf[it][11] = f5[1];
          const v2f v0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)vv_8[it], false);
          const v2f v1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)vv_8[it], true);
          const v2f v2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(vv_8[it] >> 32), false);
          const v2f v3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(vv_8[it] >> 32), true);
          vf[it][0] = v0[0]; vf[it][1] = v0[1]; vf[it][2] = v1[0]; vf[it][3] = v1[1];
          vf[it][4] = v2[0]; vf[it][5] = v2[1]; vf[it][6] = v3[0]; vf[it][7] = v3[1];
        }
      }
    }

    const bool do_ext = (wave < 2 && n_ext > wave * 4);
    const int ext_target_sb = (lane < 6) ? (kvh * 6 + lane) : (k_wgs + kvh * 4 + (lane - 6));
    unsigned kv_f = (do_ext && lane < 10) ? (unsigned)BLD1(r_sb, ext_target_sb * 128, A_SC1) : epoch;
    v4i ek0 = {0, 0, 0, 0};
    v2i ek1 = {0, 0};
    v4i ev = {0, 0, 0, 0};
    uint64_t ek0_8 = 0, ev_8 = 0;
    uint32_t ek1_8 = 0;
    bool ext_loaded = false;
    if (do_ext && !__any(kv_f != epoch)) {
      ext_loaded = true;
      if (ext_sl >= 0) {
        if constexpr (!kv_is_fp8) {
          const uint16_t* kp = k_base + ext_sl * p.k_stride0;
          const uint16_t* vp = v_base + ext_sl * p.v_stride0;
          asm volatile(
              "global_load_dwordx4 %0, %3, off sc1\n"
              "global_load_dwordx2 %1, %4, off sc1\n"
              "global_load_dwordx4 %2, %5, off sc1"
              : "=&v"(ek0), "=&v"(ek1), "=&v"(ev)
              : "v"(kp + sub * 8), "v"(kp + 128 + sub * 4), "v"(vp)
              : "memory");
        } else {
          const uint8_t* kp8 = k_base8 + ext_sl * p.k_stride0;
          const uint8_t* vp8 = v_base8 + ext_sl * p.v_stride0;
          asm volatile(
              "global_load_dwordx2 %0, %3, off sc1\n"
              "global_load_dword %1, %4, off sc1\n"
              "global_load_dwordx2 %2, %5, off sc1"
              : "=&v"(ek0_8), "=&v"(ek1_8), "=&v"(ev_8)
              : "v"(kp8 + sub * 8), "v"(kp8 + 128 + sub * 4), "v"(vp8)
              : "memory");
        }
      }
    }
    v2f qf2[6];
#pragma unroll
    for (int i = 0; i < 4; i++) qf2[i] = (v2f){bf2f((uint32_t)q0[i] & 0xffffu), bf2f((uint32_t)q0[i] >> 16)};
    qf2[4] = (v2f){bf2f((uint32_t)q1[0] & 0xffffu), bf2f((uint32_t)q1[0] >> 16)};
    qf2[5] = (v2f){bf2f((uint32_t)q1[1] & 0xffffu), bf2f((uint32_t)q1[1] >> 16)};

    float dots[4];
#pragma unroll
    for (int it = 0; it < 4; it++) {
      v2f k2[6];
#pragma unroll
      for (int i = 0; i < 6; i++) k2[i] = (v2f){kf[it][i * 2], kf[it][i * 2 + 1]};
      dots[it] = dot12_pk(qf2, k2);
    }
    dpp_sum16x4(dots[0], dots[1], dots[2], dots[3]);
    float scs[4];
    float local_m = -1e30f;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const float sc = ((pre_mask >> it) & 1u) ? (dots[it] * sm_scale_log2) : -1e30f;
      scs[it] = sc;
      local_m = fmaxf(local_m, sc);
    }

    float esc = -1e30f;
    if (do_ext) {
      if (!ext_loaded) {
#pragma nounroll
        for (int spin = 0; __any(kv_f != epoch); spin++) {
          if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          if (kv_f != epoch) kv_f = (unsigned)BLD1(r_sb, ext_target_sb * 128, A_SC1);
        }
        if (ext_sl >= 0) {
          if constexpr (!kv_is_fp8) {
            const uint16_t* kp = k_base + ext_sl * p.k_stride0;
            const uint16_t* vp = v_base + ext_sl * p.v_stride0;
            load_ext_kv_sc1(kp + sub * 8, kp + 128 + sub * 4, vp, ek0, ek1, ev);
          } else {
            const uint8_t* kp8 = k_base8 + ext_sl * p.k_stride0;
            const uint8_t* vp8 = v_base8 + ext_sl * p.v_stride0;
            load_ext_kv_fp8_sc1(kp8 + sub * 8, kp8 + 128 + sub * 4, vp8, ek0_8, ek1_8, ev_8);
          }
        }
      } else {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      }
      v2f ek2[6];
      if constexpr (!kv_is_fp8) {
#pragma unroll
        for (int i = 0; i < 4; i++) ek2[i] = (v2f){bf2f((uint32_t)ek0[i] & 0xffffu), bf2f((uint32_t)ek0[i] >> 16)};
        ek2[4] = (v2f){bf2f((uint32_t)ek1[0] & 0xffffu), bf2f((uint32_t)ek1[0] >> 16)};
        ek2[5] = (v2f){bf2f((uint32_t)ek1[1] & 0xffffu), bf2f((uint32_t)ek1[1] >> 16)};
      } else {
        ek2[0] = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)ek0_8, false);
        ek2[1] = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)ek0_8, true);
        ek2[2] = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(ek0_8 >> 32), false);
        ek2[3] = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(ek0_8 >> 32), true);
        ek2[4] = __builtin_amdgcn_cvt_pk_f32_fp8((int)ek1_8, false);
        ek2[5] = __builtin_amdgcn_cvt_pk_f32_fp8((int)ek1_8, true);
      }
      float dot = dot12_pk(qf2, ek2);
      dot = swa_sum16(dot);
      esc = (ext_sl >= 0) ? (dot * sm_scale_log2) : -1e30f;
      local_m = fmaxf(local_m, esc);
    }

    float wm = fmaxf(local_m, __shfl_xor(local_m, 16));
    wm = fmaxf(wm, __shfl_xor(wm, 32));
    float wl = 0.f;
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const float pf = (((pre_mask >> it) & 1u) && wm > -1e20f) ? fast_exp2f(scs[it] - wm) : 0.f;
      wl += pf;
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] = fmaf(pf, vf[it][i], o[i]);
    }
    if (do_ext) {
      const float pf = (ext_sl >= 0 && wm > -1e20f) ? fast_exp2f(esc - wm) : 0.f;
      wl += pf;
      if constexpr (!kv_is_fp8) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          o[i * 2 + 0] = fmaf(pf, bf2f((uint32_t)ev[i] & 0xffffu), o[i * 2 + 0]);
          o[i * 2 + 1] = fmaf(pf, bf2f((uint32_t)ev[i] >> 16), o[i * 2 + 1]);
        }
      } else {
        const v2f v0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)ev_8, false);
        const v2f v1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)ev_8, true);
        const v2f v2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(ev_8 >> 32), false);
        const v2f v3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(ev_8 >> 32), true);
        o[0] = fmaf(pf, v0[0], o[0]); o[1] = fmaf(pf, v0[1], o[1]);
        o[2] = fmaf(pf, v1[0], o[2]); o[3] = fmaf(pf, v1[1], o[3]);
        o[4] = fmaf(pf, v2[0], o[4]); o[5] = fmaf(pf, v2[1], o[5]);
        o[6] = fmaf(pf, v3[0], o[6]); o[7] = fmaf(pf, v3[1], o[7]);
      }
    }
    wl += __shfl_xor(wl, 16);
    wl += __shfl_xor(wl, 32);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      o[i] += __shfl_xor(o[i], 16);
      o[i] += __shfl_xor(o[i], 32);
    }
    if (lane < 16) {
      if (lane == 0) s_ml[wave] = make_float2(wm, wl);
      const int o_col = lane * 8;
      *reinterpret_cast<v4f*>(&s_o[wave][o_col + 0]) = (v4f){o[0], o[1], o[2], o[3]};
      *reinterpret_cast<v4f*>(&s_o[wave][o_col + 4]) = (v4f){o[4], o[5], o[6], o[7]};
    }
    bar();

    if (wave == 0) {
      const float2 my_ml = (lane < 8) ? s_ml[lane] : make_float2(-1e30f, 0.f);
      float mg = (lane == 8 && p.swa_sinks) ? sink_log2 : my_ml.x;
      mg = swa_max16(mg);
      const float my_ww = ((lane < 8 && my_ml.x > -1e20f) || (lane == 8 && p.swa_sinks))
                              ? fast_exp2f(((lane == 8) ? sink_log2 : my_ml.x) - mg)
                              : 0.f;
      float deno = (lane < 8) ? (my_ml.y * my_ww) : my_ww;
      deno = swa_sum16(deno);
      float num0 = 0.f, num1 = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const float ww = readlane_f(my_ww, w);
        const float2 ov = *reinterpret_cast<const float2*>(&s_o[w][lane * 2]);
        num0 = fmaf(ov.x, ww, num0);
        num1 = fmaf(ov.y, ww, num1);
      }
      const float deno_all = readlane_f(deno, 0);
      const float inv_d = (deno_all > 0.f) ? fast_rcpf(deno_all) : 0.f;
      const uint32_t pair_bf = f2bf(num0 * inv_d) | (f2bf(num1 * inv_d) << 16);
      *reinterpret_cast<uint32_t*>(p.swa_out + ((size_t)r_row * p.num_q_heads + r_qh) * V_DIM + lane * 2) = pair_bf;
    }
    }
  }
  // ctl[0] advanced by zero-wbl2 LLC last-WG barrier in mimo_moear_qkv_swa_kernel
}

template <bool SKIP_AR, bool PRELOAD_KV, bool KV_FP8 = false>
__device__ __forceinline__ void swa_stage_c_m16(const Params& p, unsigned* s_epoch_ptr,
                                                float2 (*s_ml)[8], float (*s_o)[8][128],
                                                int q_size, int k_wgs, int v_wgs, int stage_b_wgs) {
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;
  constexpr int RDY_STRIDE_U32 = 32;
  constexpr int SWA_CNT_BASE = 2 * NCH * RDY_STRIDE_U32;

  if (tid == 0) *s_epoch_ptr = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  bar();
  const unsigned epoch = *s_epoch_ptr;
  const int par = (int)(epoch & 1u);
  const int swa_id = b - NCH - stage_b_wgs;
  const int n_pairs = (p.M + 1) >> 1;
  const int n_swa_wgs = p.num_q_heads * n_pairs;
  if (swa_id >= n_swa_wgs) return;

  const int r_qh = swa_id / n_pairs;
  const int pair_id = swa_id - r_qh * n_pairs;
  const int kvh = (r_qh * p.num_kv_heads) / p.num_q_heads;

  const int half = wave >> 3;
  const int hw = wave & 7;
  const int r_row = pair_id * 2 + half;

  const int sub = lane & 15;
  const int grp_in_wave = lane >> 4;
  const float sm_scale_log2 = p.swa_sm_scale * LOG2E;
  const unsigned* sb_rdy = p.ch_ready + SWA_CNT_BASE + (size_t)par * (140 * 32);

  const int qo_i64 = (p.swa_kv_idx_i64 >> 1) & 1;
  const int kvi_i64 = (p.swa_kv_idx_i64 >> 2) & 1;
  const int kv_idx_i64 = p.swa_kv_idx_i64 & 1;
  const float sink_log2 = p.swa_sinks ? (load_sink(p.swa_sinks, r_qh, p.swa_sink_bf16) * LOG2E) : -1e30f;

  int seq = 0, qo_start = 0, q_len = 0;
  int kv_start = 0, prefix_len = 0, eff_prefix = 0, n_pre = 0, n_ext = 0, kv_lo_q = 0, ext_lo = 0;
  const bool row_active = (r_row < p.M);
  if (row_active) {
    if (p.swa_bs == 1) {
      qo_start = p.swa_qo_indptr ? (int)load_idx(p.swa_qo_indptr, 0, qo_i64) : 0;
      q_len = p.swa_qo_indptr ? ((int)load_idx(p.swa_qo_indptr, 1, qo_i64) - qo_start) : p.swa_max_q_len;
    } else {
      for (int s_i = 0; s_i < p.swa_bs; s_i++) {
        const int qs = p.swa_qo_indptr ? (int)load_idx(p.swa_qo_indptr, s_i, qo_i64) : (s_i * p.swa_max_q_len);
        const int qe = p.swa_qo_indptr ? (int)load_idx(p.swa_qo_indptr, s_i + 1, qo_i64) : ((s_i + 1) * p.swa_max_q_len);
        if (r_row >= qs && r_row < qe) { seq = s_i; qo_start = qs; q_len = qe - qs; break; }
      }
    }
    const int q_m = r_row - qo_start;
    if (q_m >= 0 && q_m < q_len) {
      kv_start = (int)load_idx(p.swa_kv_indptr, seq, kvi_i64);
      prefix_len = (int)load_idx(p.swa_kv_indptr, seq + 1, kvi_i64) - kv_start;
      const int total_kv = p.swa_append_extend_kv ? (prefix_len + q_len) : prefix_len;
      eff_prefix = p.swa_append_extend_kv ? prefix_len : (prefix_len - q_len);
      const int q_pos = eff_prefix + q_m;
      const int kv_hi = min(total_kv, q_pos + 1);
      kv_lo_q = (p.swa_window > 0) ? max(0, q_pos - p.swa_window) : 0;
      const int pre_hi = min(kv_hi, eff_prefix);
      n_pre = max(0, pre_hi - kv_lo_q);
      ext_lo = max(kv_lo_q, eff_prefix);
      n_ext = max(0, kv_hi - ext_lo);
    }
  }
  const bool valid_row = row_active && ((r_row - qo_start) >= 0) && ((r_row - qo_start) < q_len);

  int64_t my_pre_sl = -1;
  if (valid_row && lane < 16) {
    const int t = hw * 16 + lane;
    if (t < n_pre) my_pre_sl = load_idx(p.swa_kv_indices, kv_start + kv_lo_q + t, kv_idx_i64);
  }
  int64_t my_ext_sl = -1;
  if (valid_row && lane >= 16 && lane < 20) {
    const int t = hw * 4 + (lane - 16);
    if (t < n_ext) {
      const int kv_idx = ext_lo + t;
      my_ext_sl = p.swa_append_extend_kv
                      ? p.locations[qo_start + (kv_idx - prefix_len)]
                      : load_idx(p.swa_kv_indices, kv_start + kv_idx, kv_idx_i64);
    }
  }

  int64_t pre_sl[4];
  const int32_t pre_lo = (int32_t)(uint32_t)my_pre_sl;
  const int32_t pre_hi32 = (int32_t)(uint32_t)((uint64_t)my_pre_sl >> 32);
#pragma unroll
  for (int it = 0; it < 4; it++) {
    const int src = grp_in_wave * 4 + it;
    pre_sl[it] = (int64_t)(((uint64_t)(uint32_t)__shfl(pre_hi32, src) << 32) | (uint32_t)__shfl(pre_lo, src));
  }
  const int64_t ext_sl = (int64_t)(((uint64_t)(uint32_t)__shfl((int32_t)(uint32_t)((uint64_t)my_ext_sl >> 32), 16 + grp_in_wave) << 32) |
                                   (uint32_t)__shfl((int32_t)(uint32_t)my_ext_sl, 16 + grp_in_wave));

  const uint16_t* k_base = p.k_cache + (size_t)kvh * HEAD_DIM;
  const uint16_t* v_base = p.v_cache + (size_t)kvh * V_DIM + sub * 8;
  const uint8_t* k_base8 = reinterpret_cast<const uint8_t*>(p.k_cache) + (size_t)kvh * HEAD_DIM;
  const uint8_t* v_base8 = reinterpret_cast<const uint8_t*>(p.v_cache) + (size_t)kvh * V_DIM + sub * 8;
  constexpr bool kv_is_fp8 = KV_FP8;
  uint32_t pre_mask = 0u;
#pragma unroll
  for (int it = 0; it < 4; it++) pre_mask |= ((pre_sl[it] >= 0) ? (1u << it) : 0u);

  float kf[4][12];
  float vf[4][8];
  if constexpr (PRELOAD_KV) {
    if constexpr (!SKIP_AR) {
      if (p.tp > 1) __builtin_amdgcn_s_sleep(16);
    }
    if (valid_row) {
      if constexpr (!kv_is_fp8) {
        v4i kk0[4]; v2i kk1[4]; v4i vv[4];
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint16_t* kp = k_base + sl * p.k_stride0;
          kk0[it] = *reinterpret_cast<const v4i*>(kp + sub * 8);
          kk1[it] = *reinterpret_cast<const v2i*>(kp + 128 + sub * 4);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint16_t* vp = v_base + sl * p.v_stride0;
          vv[it] = *reinterpret_cast<const v4i*>(vp);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            kf[it][i * 2 + 0] = bf2f((uint32_t)kk0[it][i] & 0xffffu);
            kf[it][i * 2 + 1] = bf2f((uint32_t)kk0[it][i] >> 16);
          }
          kf[it][8] = bf2f((uint32_t)kk1[it][0] & 0xffffu);
          kf[it][9] = bf2f((uint32_t)kk1[it][0] >> 16);
          kf[it][10] = bf2f((uint32_t)kk1[it][1] & 0xffffu);
          kf[it][11] = bf2f((uint32_t)kk1[it][1] >> 16);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            vf[it][i * 2 + 0] = bf2f((uint32_t)vv[it][i] & 0xffffu);
            vf[it][i * 2 + 1] = bf2f((uint32_t)vv[it][i] >> 16);
          }
        }
      } else {
        uint64_t kk0_8[4]; uint32_t kk1_8[4]; uint64_t vv_8[4];
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint8_t* kp8 = k_base8 + sl * p.k_stride0;
          kk0_8[it] = *reinterpret_cast<const uint64_t*>(kp8 + sub * 8);
          kk1_8[it] = *reinterpret_cast<const uint32_t*>(kp8 + 128 + sub * 4);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint8_t* vp8 = v_base8 + sl * p.v_stride0;
          vv_8[it] = *reinterpret_cast<const uint64_t*>(vp8);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)kk0_8[it], false);
          const v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)kk0_8[it], true);
          const v2f f2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(kk0_8[it] >> 32), false);
          const v2f f3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(kk0_8[it] >> 32), true);
          const v2f f4 = __builtin_amdgcn_cvt_pk_f32_fp8((int)kk1_8[it], false);
          const v2f f5 = __builtin_amdgcn_cvt_pk_f32_fp8((int)kk1_8[it], true);
          kf[it][0] = f0[0]; kf[it][1] = f0[1]; kf[it][2] = f1[0]; kf[it][3] = f1[1];
          kf[it][4] = f2[0]; kf[it][5] = f2[1]; kf[it][6] = f3[0]; kf[it][7] = f3[1];
          kf[it][8] = f4[0]; kf[it][9] = f4[1]; kf[it][10] = f5[0]; kf[it][11] = f5[1];
          const v2f v0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)vv_8[it], false);
          const v2f v1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)vv_8[it], true);
          const v2f v2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(vv_8[it] >> 32), false);
          const v2f v3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(vv_8[it] >> 32), true);
          vf[it][0] = v0[0]; vf[it][1] = v0[1]; vf[it][2] = v1[0]; vf[it][3] = v1[1];
          vf[it][4] = v2[0]; vf[it][5] = v2[1]; vf[it][6] = v3[0]; vf[it][7] = v3[1];
        }
      }
#pragma unroll
      for (int it = 0; it < 4; it++) {
#pragma unroll
        for (int i = 0; i < 12; i++) asm volatile("" : "+v"(kf[it][i]));
      }
    }
  }

  const auto r_sb = rsrc(sb_rdy);
  if (wave == 0) {
    const int target_sb = k_wgs + v_wgs + r_qh * 6 + lane;
    const int f_off = target_sb * 128 + pair_id * 4;
    unsigned f = (lane < 6) ? (unsigned)BLD1(r_sb, f_off, A_SC1) : epoch;
#pragma nounroll
    for (int spin = 0; __any(f != epoch); spin++) {
      if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      if (f != epoch) f = (unsigned)BLD1(r_sb, f_off, A_SC1);
    }
  }
  bar();

  if (valid_row) {
    asm volatile("" ::: "memory");
    const uint16_t* qp = p.q_out + (size_t)r_row * q_size + (size_t)r_qh * HEAD_DIM;
    const auto r_qp = rsrc(qp);
    const v4i q0 = BLD(r_qp, sub * 16, A_SC1);
    const v2i q1 = __builtin_amdgcn_raw_buffer_load_b64(r_qp, 256 + sub * 8, 0, A_SC1);
    if constexpr (!PRELOAD_KV) {
      if constexpr (!kv_is_fp8) {
        v4i kk0[4]; v2i kk1[4]; v4i vv[4];
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint16_t* kp = k_base + sl * p.k_stride0;
          kk0[it] = *reinterpret_cast<const v4i*>(kp + sub * 8);
          kk1[it] = *reinterpret_cast<const v2i*>(kp + 128 + sub * 4);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint16_t* vp = v_base + sl * p.v_stride0;
          vv[it] = *reinterpret_cast<const v4i*>(vp);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            kf[it][i * 2 + 0] = bf2f((uint32_t)kk0[it][i] & 0xffffu);
            kf[it][i * 2 + 1] = bf2f((uint32_t)kk0[it][i] >> 16);
          }
          kf[it][8] = bf2f((uint32_t)kk1[it][0] & 0xffffu);
          kf[it][9] = bf2f((uint32_t)kk1[it][0] >> 16);
          kf[it][10] = bf2f((uint32_t)kk1[it][1] & 0xffffu);
          kf[it][11] = bf2f((uint32_t)kk1[it][1] >> 16);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            vf[it][i * 2 + 0] = bf2f((uint32_t)vv[it][i] & 0xffffu);
            vf[it][i * 2 + 1] = bf2f((uint32_t)vv[it][i] >> 16);
          }
        }
      } else {
        uint64_t kk0_8[4]; uint32_t kk1_8[4]; uint64_t vv_8[4];
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint8_t* kp8 = k_base8 + sl * p.k_stride0;
          kk0_8[it] = *reinterpret_cast<const uint64_t*>(kp8 + sub * 8);
          kk1_8[it] = *reinterpret_cast<const uint32_t*>(kp8 + 128 + sub * 4);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int64_t sl = (pre_sl[it] >= 0) ? pre_sl[it] : 0;
          const uint8_t* vp8 = v_base8 + sl * p.v_stride0;
          vv_8[it] = *reinterpret_cast<const uint64_t*>(vp8);
        }
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)kk0_8[it], false);
          const v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)kk0_8[it], true);
          const v2f f2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(kk0_8[it] >> 32), false);
          const v2f f3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(kk0_8[it] >> 32), true);
          const v2f f4 = __builtin_amdgcn_cvt_pk_f32_fp8((int)kk1_8[it], false);
          const v2f f5 = __builtin_amdgcn_cvt_pk_f32_fp8((int)kk1_8[it], true);
          kf[it][0] = f0[0]; kf[it][1] = f0[1]; kf[it][2] = f1[0]; kf[it][3] = f1[1];
          kf[it][4] = f2[0]; kf[it][5] = f2[1]; kf[it][6] = f3[0]; kf[it][7] = f3[1];
          kf[it][8] = f4[0]; kf[it][9] = f4[1]; kf[it][10] = f5[0]; kf[it][11] = f5[1];
          const v2f v0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)vv_8[it], false);
          const v2f v1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)vv_8[it], true);
          const v2f v2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(vv_8[it] >> 32), false);
          const v2f v3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(vv_8[it] >> 32), true);
          vf[it][0] = v0[0]; vf[it][1] = v0[1]; vf[it][2] = v1[0]; vf[it][3] = v1[1];
          vf[it][4] = v2[0]; vf[it][5] = v2[1]; vf[it][6] = v3[0]; vf[it][7] = v3[1];
        }
      }
    }

    const bool do_ext = (hw < 4 && n_ext > hw * 4);
    const int ext_target_sb = (lane < 6) ? (kvh * 6 + lane) : (k_wgs + kvh * 4 + (lane - 6));
    unsigned kv_f = (do_ext && lane < 10) ? (unsigned)BLD1(r_sb, ext_target_sb * 128, A_SC1) : epoch;
    v4i ek0 = {0, 0, 0, 0};
    v2i ek1 = {0, 0};
    v4i ev = {0, 0, 0, 0};
    uint64_t ek0_8 = 0, ev_8 = 0;
    uint32_t ek1_8 = 0;
    bool ext_loaded = false;
    if (do_ext && !__any(kv_f != epoch)) {
      ext_loaded = true;
      if (ext_sl >= 0) {
        if constexpr (!kv_is_fp8) {
          const uint16_t* kp = k_base + ext_sl * p.k_stride0;
          const uint16_t* vp = v_base + ext_sl * p.v_stride0;
          asm volatile(
              "global_load_dwordx4 %0, %3, off sc1\n"
              "global_load_dwordx2 %1, %4, off sc1\n"
              "global_load_dwordx4 %2, %5, off sc1"
              : "=&v"(ek0), "=&v"(ek1), "=&v"(ev)
              : "v"(kp + sub * 8), "v"(kp + 128 + sub * 4), "v"(vp)
              : "memory");
        } else {
          const uint8_t* kp8 = k_base8 + ext_sl * p.k_stride0;
          const uint8_t* vp8 = v_base8 + ext_sl * p.v_stride0;
          asm volatile(
              "global_load_dwordx2 %0, %3, off sc1\n"
              "global_load_dword %1, %4, off sc1\n"
              "global_load_dwordx2 %2, %5, off sc1"
              : "=&v"(ek0_8), "=&v"(ek1_8), "=&v"(ev_8)
              : "v"(kp8 + sub * 8), "v"(kp8 + 128 + sub * 4), "v"(vp8)
              : "memory");
        }
      }
    }
    v2f qf2[6];
#pragma unroll
    for (int i = 0; i < 4; i++) qf2[i] = (v2f){bf2f((uint32_t)q0[i] & 0xffffu), bf2f((uint32_t)q0[i] >> 16)};
    qf2[4] = (v2f){bf2f((uint32_t)q1[0] & 0xffffu), bf2f((uint32_t)q1[0] >> 16)};
    qf2[5] = (v2f){bf2f((uint32_t)q1[1] & 0xffffu), bf2f((uint32_t)q1[1] >> 16)};

    float dots[4];
#pragma unroll
    for (int it = 0; it < 4; it++) {
      v2f k2[6];
#pragma unroll
      for (int i = 0; i < 6; i++) k2[i] = (v2f){kf[it][i * 2], kf[it][i * 2 + 1]};
      dots[it] = dot12_pk(qf2, k2);
    }
    dpp_sum16x4(dots[0], dots[1], dots[2], dots[3]);
    float scs[4];
    float local_m = -1e30f;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const float sc = ((pre_mask >> it) & 1u) ? (dots[it] * sm_scale_log2) : -1e30f;
      scs[it] = sc;
      local_m = fmaxf(local_m, sc);
    }

    float esc = -1e30f;
    if (do_ext) {
      if (!ext_loaded) {
#pragma nounroll
        for (int spin = 0; __any(kv_f != epoch); spin++) {
          if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 512) __builtin_amdgcn_s_sleep(1);
          if (kv_f != epoch) kv_f = (unsigned)BLD1(r_sb, ext_target_sb * 128, A_SC1);
        }
        if (ext_sl >= 0) {
          if constexpr (!kv_is_fp8) {
            const uint16_t* kp = k_base + ext_sl * p.k_stride0;
            const uint16_t* vp = v_base + ext_sl * p.v_stride0;
            load_ext_kv_sc1(kp + sub * 8, kp + 128 + sub * 4, vp, ek0, ek1, ev);
          } else {
            const uint8_t* kp8 = k_base8 + ext_sl * p.k_stride0;
            const uint8_t* vp8 = v_base8 + ext_sl * p.v_stride0;
            load_ext_kv_fp8_sc1(kp8 + sub * 8, kp8 + 128 + sub * 4, vp8, ek0_8, ek1_8, ev_8);
          }
        }
      } else {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      }
      v2f ek2[6];
      if constexpr (!kv_is_fp8) {
#pragma unroll
        for (int i = 0; i < 4; i++) ek2[i] = (v2f){bf2f((uint32_t)ek0[i] & 0xffffu), bf2f((uint32_t)ek0[i] >> 16)};
        ek2[4] = (v2f){bf2f((uint32_t)ek1[0] & 0xffffu), bf2f((uint32_t)ek1[0] >> 16)};
        ek2[5] = (v2f){bf2f((uint32_t)ek1[1] & 0xffffu), bf2f((uint32_t)ek1[1] >> 16)};
      } else {
        ek2[0] = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)ek0_8, false);
        ek2[1] = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)ek0_8, true);
        ek2[2] = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(ek0_8 >> 32), false);
        ek2[3] = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(ek0_8 >> 32), true);
        ek2[4] = __builtin_amdgcn_cvt_pk_f32_fp8((int)ek1_8, false);
        ek2[5] = __builtin_amdgcn_cvt_pk_f32_fp8((int)ek1_8, true);
      }
      float dot = dot12_pk(qf2, ek2);
      dot = swa_sum16(dot);
      esc = (ext_sl >= 0) ? (dot * sm_scale_log2) : -1e30f;
      local_m = fmaxf(local_m, esc);
    }

    float wm = fmaxf(local_m, __shfl_xor(local_m, 16));
    wm = fmaxf(wm, __shfl_xor(wm, 32));
    float wl = 0.f;
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const float pf = (((pre_mask >> it) & 1u) && wm > -1e20f) ? fast_exp2f(scs[it] - wm) : 0.f;
      wl += pf;
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] = fmaf(pf, vf[it][i], o[i]);
    }
    if (do_ext) {
      const float pf = (ext_sl >= 0 && wm > -1e20f) ? fast_exp2f(esc - wm) : 0.f;
      wl += pf;
      if constexpr (!kv_is_fp8) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          o[i * 2 + 0] = fmaf(pf, bf2f((uint32_t)ev[i] & 0xffffu), o[i * 2 + 0]);
          o[i * 2 + 1] = fmaf(pf, bf2f((uint32_t)ev[i] >> 16), o[i * 2 + 1]);
        }
      } else {
        const v2f v0 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)ev_8, false);
        const v2f v1 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)ev_8, true);
        const v2f v2 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(ev_8 >> 32), false);
        const v2f v3 = __builtin_amdgcn_cvt_pk_f32_fp8((int)(uint32_t)(ev_8 >> 32), true);
        o[0] = fmaf(pf, v0[0], o[0]); o[1] = fmaf(pf, v0[1], o[1]);
        o[2] = fmaf(pf, v1[0], o[2]); o[3] = fmaf(pf, v1[1], o[3]);
        o[4] = fmaf(pf, v2[0], o[4]); o[5] = fmaf(pf, v2[1], o[5]);
        o[6] = fmaf(pf, v3[0], o[6]); o[7] = fmaf(pf, v3[1], o[7]);
      }
    }
    wl += __shfl_xor(wl, 16);
    wl += __shfl_xor(wl, 32);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      o[i] += __shfl_xor(o[i], 16);
      o[i] += __shfl_xor(o[i], 32);
    }
    if (lane < 16) {
      if (lane == 0) s_ml[half][hw] = make_float2(wm, wl);
      const int o_col = lane * 8;
      *reinterpret_cast<v4f*>(&s_o[half][hw][o_col + 0]) = (v4f){o[0], o[1], o[2], o[3]};
      *reinterpret_cast<v4f*>(&s_o[half][hw][o_col + 4]) = (v4f){o[4], o[5], o[6], o[7]};
    }
  }
  bar();

  if (hw == 0 && valid_row) {
    const float2 my_ml = (lane < 8) ? s_ml[half][lane] : make_float2(-1e30f, 0.f);
    float mg = (lane == 8 && p.swa_sinks) ? sink_log2 : my_ml.x;
    mg = swa_max16(mg);
    const float my_ww = ((lane < 8 && my_ml.x > -1e20f) || (lane == 8 && p.swa_sinks))
                            ? fast_exp2f(((lane == 8) ? sink_log2 : my_ml.x) - mg)
                            : 0.f;
    float deno = (lane < 8) ? (my_ml.y * my_ww) : my_ww;
    deno = swa_sum16(deno);
    float num0 = 0.f, num1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      const float ww = readlane_f(my_ww, w);
      const float2 ov = *reinterpret_cast<const float2*>(&s_o[half][w][lane * 2]);
      num0 = fmaf(ov.x, ww, num0);
      num1 = fmaf(ov.y, ww, num1);
    }
    const float deno_all = readlane_f(deno, 0);
    const float inv_d = (deno_all > 0.f) ? fast_rcpf(deno_all) : 0.f;
    const uint32_t pair_bf = f2bf(num0 * inv_d) | (f2bf(num1 * inv_d) << 16);
    *reinterpret_cast<uint32_t*>(p.swa_out + ((size_t)r_row * p.num_q_heads + r_qh) * V_DIM + lane * 2) = pair_bf;
  }
  // ctl[0] advanced by zero-wbl2 LLC last-WG barrier in mimo_moear_qkv_swa_kernel
}

template <bool SKIP_AR, bool HAS_MOE, bool M_LE_8, bool PRELOAD_KV, bool KV_FP8 = false>
__global__ void __launch_bounds__(1024, 1) mimo_moear_qkv_swa_kernel(Params p) {
  __shared__ union {
    struct {
      v2f red[16][M_LE_8 ? 8 : 16][16];
      int64_t loc[16];
      float cv[M_LE_8 ? 8 : 16][16];
      float sv[M_LE_8 ? 8 : 16][16];
    } qkv;
    struct {
      v4f buf[M_LE_8 ? 3 : 6][8][16][2];
    } topk;
    struct {
      float2 ml[2][8];
      float o[2][8][128];
    } swa;
  } sm;
  __shared__ unsigned s_epoch;

  const int b = blockIdx.x;
  const int q_size = p.num_q_heads * HEAD_DIM;
  const int k_size = p.num_kv_heads * HEAD_DIM;
  const int q_wgs = p.num_q_heads * 6;
  const int k_wgs = p.num_kv_heads * 6;
  const int v_wgs = p.num_kv_heads * 4;
  const int stage_b_wgs = q_wgs + k_wgs + v_wgs;

  if (b < NCH) {
    swa_stage_a<SKIP_AR, HAS_MOE, M_LE_8>(p, &s_epoch, sm.topk.buf);
  } else if (b >= NCH + stage_b_wgs) {
    if constexpr (M_LE_8) {
      swa_stage_c_m8<SKIP_AR, PRELOAD_KV, KV_FP8>(p, &s_epoch, sm.swa.ml[0], sm.swa.o[0], q_size, k_wgs, v_wgs, stage_b_wgs);
    } else {
      swa_stage_c_m16<SKIP_AR, PRELOAD_KV, KV_FP8>(p, &s_epoch, sm.swa.ml, sm.swa.o, q_size, k_wgs, v_wgs, stage_b_wgs);
    }
  } else {

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  constexpr int RDY_STRIDE_U32 = 32;
  constexpr int KG_STRIDE = M_LE_8 ? 128 : 256;
  constexpr int HALF_STRIDE = KG_STRIDE * 4;
  constexpr int CH_STRIDE = HALF_STRIDE * 2;
  constexpr int SWA_CNT_BASE = 2 * NCH * RDY_STRIDE_U32;

  if (tid == 0) s_epoch = (unsigned)BLD1(rsrc(p.ctl), 0, A_SC1);
  const int sb = b - NCH;
  int kind, head_idx, sub, n16_tile, is_rot = 0;
  if (sb < k_wgs) {
    kind = 1; head_idx = sb / 6; const int loc = sb - head_idx * 6;
    if (loc < 2) { is_rot = 1; sub = loc; n16_tile = (q_size / 16) + head_idx * 12 + loc; }
    else { sub = 4 + (loc - 2) * 2; n16_tile = (q_size / 16) + head_idx * 12 + sub; }
  } else if (sb < k_wgs + v_wgs) {
    kind = 2; const int vb_i = sb - k_wgs; head_idx = vb_i / 4; const int loc = vb_i - head_idx * 4;
    sub = loc * 2; n16_tile = ((q_size + k_size) / 16) + head_idx * 8 + sub;
  } else {
    kind = 0; const int qb_i = sb - k_wgs - v_wgs; head_idx = qb_i / 6; const int loc = qb_i - head_idx * 6;
    if (loc < 2) { is_rot = 1; sub = loc; n16_tile = head_idx * 12 + loc; }
    else { sub = 4 + (loc - 2) * 2; n16_tile = head_idx * 12 + sub; }
  }

  const int kb_start = __builtin_amdgcn_readfirstlane(wave * 2);
  const int kg = lane >> 4, c = lane & 15;
  const int n_scale_row = n16_tile >> 3;
  const int rc = (c < p.M) ? c : 0;
  const int qa_lane_off = kg * KG_STRIDE + rc * 16;

  const int n16_2 = is_rot ? (n16_tile + 2) : (n16_tile + 1);
  const auto r_wq = rsrc(p.wq_pack + (size_t)n16_tile * NCH * 2048);
  const auto r_wq2 = rsrc(p.wq_pack + (size_t)n16_2 * NCH * 2048);

  const float* sq_ptr = reinterpret_cast<const float*>(to_sgpr_ptr(p.sq + (size_t)n_scale_row * NCH + kb_start));
  const float ws0 = sq_ptr[0], ws1 = sq_ptr[1];

  if constexpr (!SKIP_AR) {
    if (p.tp > 1) __builtin_amdgcn_s_sleep(16);
  }

  v4i wx0[2], wx1[2], wy0[2], wy1[2];
#pragma unroll
  for (int pk = 0; pk < 2; pk++) {
    wx0[pk] = BLD(r_wq, (kb_start + pk) * 2048 + lane * 16, 2);
    wx1[pk] = BLD(r_wq, (kb_start + pk) * 2048 + 1024 + lane * 16, 2);
    wy0[pk] = BLD(r_wq2, (kb_start + pk) * 2048 + lane * 16, 2);
    wy1[pk] = BLD(r_wq2, (kb_start + pk) * 2048 + 1024 + lane * 16, 2);
  }
  {
    const int r_pre = tid >> 5;
    const int c_pre = lane & 31;
    if (r_pre < p.M) {
      if (kind != 0 && c_pre == 0) sm.qkv.loc[r_pre] = p.locations[r_pre];
      if (is_rot && c_pre < 16) {
        const int d = sub * 16 + c_pre;
        const int64_t cs_base = p.positions[r_pre] * 64;
        sm.qkv.cv[r_pre][c_pre] = load_cs(p.cos_sin_cache, cs_base + d, p.cos_sin_bf16);
        sm.qkv.sv[r_pre][c_pre] = load_cs(p.cos_sin_cache, cs_base + 32 + d, p.cos_sin_bf16);
      }
    }
  }
  bar();
  const unsigned epoch = s_epoch;
  const int par = (int)(epoch & 1u);
  const auto r_ready = rsrc(p.ch_ready + (size_t)par * NCH * RDY_STRIDE_U32);
  const auto r_qa = rsrc(p.q_act + (size_t)par * NCH * 2048);
  const auto r_sa = rsrc(p.s_act + (size_t)par * NCH * 16);
  const auto r_ss = rsrc(p.ss_buf + (size_t)par * MMAX * NCH);

  {
    unsigned tg = (lane < 2) ? (unsigned)BLD1(r_ready, (kb_start + lane) * (RDY_STRIDE_U32 * 4), A_SC1) : epoch;
    for (int spin = 0; __any(tg != epoch); spin++) {
      if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
      asm volatile("" ::: "memory");
      if (spin >= 512) __builtin_amdgcn_s_sleep(1);
      if (tg != epoch) tg = (unsigned)BLD1(r_ready, (kb_start + lane) * (RDY_STRIDE_U32 * 4), A_SC1);
    }
  }

  const int sa_kg_off = (M_LE_8 ? (kg & 1) : kg) * 16;
  const v4i a0_0 = BLD(r_qa, kb_start * CH_STRIDE + qa_lane_off, A_SC1);
  const v4i a1_0 = BLD(r_qa, kb_start * CH_STRIDE + HALF_STRIDE + qa_lane_off, A_SC1);
  const v4f sa0 = __builtin_bit_cast(v4f, BLD(r_sa, kb_start * 64 + sa_kg_off, A_SC1));
  const v4i a0_1 = BLD(r_qa, (kb_start + 1) * CH_STRIDE + qa_lane_off, A_SC1);
  const v4i a1_1 = BLD(r_qa, (kb_start + 1) * CH_STRIDE + HALF_STRIDE + qa_lane_off, A_SC1);
  const v4f sa1 = __builtin_bit_cast(v4f, BLD(r_sa, (kb_start + 1) * 64 + sa_kg_off, A_SC1));

  v4f px0 = {0.f, 0.f, 0.f, 0.f}, py0 = {0.f, 0.f, 0.f, 0.f};
  px0 = mfma_fp8(lo64(a0_0), lo64(wx0[0]), px0); px0 = mfma_fp8(hi64(a0_0), hi64(wx0[0]), px0);
  px0 = mfma_fp8(lo64(a1_0), lo64(wx1[0]), px0); px0 = mfma_fp8(hi64(a1_0), hi64(wx1[0]), px0);
  py0 = mfma_fp8(lo64(a0_0), lo64(wy0[0]), py0); py0 = mfma_fp8(hi64(a0_0), hi64(wy0[0]), py0);
  py0 = mfma_fp8(lo64(a1_0), lo64(wy1[0]), py0); py0 = mfma_fp8(hi64(a1_0), hi64(wy1[0]), py0);

  v4f px1 = {0.f, 0.f, 0.f, 0.f}, py1 = {0.f, 0.f, 0.f, 0.f};
  px1 = mfma_fp8(lo64(a0_1), lo64(wx0[1]), px1); px1 = mfma_fp8(hi64(a0_1), hi64(wx0[1]), px1);
  px1 = mfma_fp8(lo64(a1_1), lo64(wx1[1]), px1); px1 = mfma_fp8(hi64(a1_1), hi64(wx1[1]), px1);
  py1 = mfma_fp8(lo64(a0_1), lo64(wy0[1]), py1); py1 = mfma_fp8(hi64(a0_1), hi64(wy0[1]), py1);
  py1 = mfma_fp8(lo64(a1_1), lo64(wy1[1]), py1); py1 = mfma_fp8(hi64(a1_1), hi64(wy1[1]), py1);

  v4f acc_x, acc_y;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const float sc0 = sa0[r] * ws0;
    const float sc1 = sa1[r] * ws1;
    acc_x[r] = px0[r] * sc0 + px1[r] * sc1;
    acc_y[r] = py0[r] * sc0 + py1[r] * sc1;
  }

  if (!M_LE_8 || kg < 2) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      sm.qkv.red[wave][kg * 4 + r][c] = (v2f){acc_x[r], acc_y[r]};
    }
  }
  bar();

  const int r_id = tid >> 5;
  const int ch = lane & 31;
  if (r_id < p.M) {
    const float ss_v = __int_as_float(BLD1(r_ss, (r_id * NCH + ch) * 4, A_SC1));
    v2f sxy = {0.f, 0.f};
    if (ch < 16) {
#pragma unroll
      for (int w = 0; w < 16; w++) {
        sxy += sm.qkv.red[w][r_id][ch];
      }
    }
    const float tot = dpp_sum32(ss_v);
    const float ir = rsqrtf(tot / (float)H + p.eps);
    if (ch < 16) {
      const int d16 = ch;
      const float x_raw = sxy[0] * ir, y_raw = sxy[1] * ir;
      const float fx_out = is_rot
          ? (bf2f(f2bf(x_raw)) * sm.qkv.cv[r_id][d16] - bf2f(f2bf(y_raw)) * sm.qkv.sv[r_id][d16])
          : (kind == 2 ? (x_raw * p.v_scale) : x_raw);
      const float fy_out = is_rot
          ? (bf2f(f2bf(y_raw)) * sm.qkv.cv[r_id][d16] + bf2f(f2bf(x_raw)) * sm.qkv.sv[r_id][d16])
          : (kind == 2 ? (y_raw * p.v_scale) : y_raw);
      if (kind == 0) {
        const uint32_t bx = f2bf(fx_out);
        const uint32_t by = f2bf(fy_out);
        const uint32_t p0 = bx | (__shfl_xor(bx, 1) << 16);
        const uint32_t q0 = by | (__shfl_xor(by, 1) << 16);
        if ((d16 & 1) == 0) {
          const int d0 = sub * 16 + d16;
          const int d1 = is_rot ? (32 + d0) : (d0 + 16);
          uint16_t* dst = p.q_out + (size_t)r_id * q_size + (size_t)head_idx * HEAD_DIM;
          asm volatile("global_store_dword %0, %1, off sc1" :: "v"(dst + d0), "v"(p0) : "memory");
          asm volatile("global_store_dword %0, %1, off sc1" :: "v"(dst + d1), "v"(q0) : "memory");
        }
      } else if constexpr (!KV_FP8) {
        const uint32_t bx = f2bf(fx_out);
        const uint32_t by = f2bf(fy_out);
        const uint32_t p0 = bx | (__shfl_xor(bx, 1) << 16);
        const uint32_t q0 = by | (__shfl_xor(by, 1) << 16);
        if ((d16 & 1) == 0) {
          const int d0 = sub * 16 + d16;
          const int d1 = is_rot ? (32 + d0) : (d0 + 16);
          const int64_t loc = sm.qkv.loc[r_id];
          if (loc >= 0) {
            if (kind == 1) {
              uint16_t* dst = p.k_cache + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
              asm volatile("global_store_dword %0, %1, off sc1" :: "v"(dst + d0), "v"(p0) : "memory");
              asm volatile("global_store_dword %0, %1, off sc1" :: "v"(dst + d1), "v"(q0) : "memory");
            } else {
              uint16_t* dst = p.v_cache + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
              asm volatile("global_store_dword %0, %1, off sc1" :: "v"(dst + d0), "v"(p0) : "memory");
              asm volatile("global_store_dword %0, %1, off sc1" :: "v"(dst + d1), "v"(q0) : "memory");
            }
          }
        }
      } else {
        const uint32_t fx8 = f2fp8_u8(fx_out);
        const uint32_t fy8 = f2fp8_u8(fy_out);
        const uint32_t p01 = fx8 | (__shfl_xor(fx8, 1) << 8);
        const uint32_t p0123 = p01 | (__shfl_xor(p01, 2) << 16);
        const uint32_t q01 = fy8 | (__shfl_xor(fy8, 1) << 8);
        const uint32_t q0123 = q01 | (__shfl_xor(q01, 2) << 16);
        if ((d16 & 3) == 0) {
          const int d0 = sub * 16 + d16;
          const int d1 = is_rot ? (32 + d0) : (d0 + 16);
          const int64_t loc = sm.qkv.loc[r_id];
          if (loc >= 0) {
            if (kind == 1) {
              uint8_t* dst = reinterpret_cast<uint8_t*>(p.k_cache) + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
              st_u32_sc1(reinterpret_cast<uint32_t*>(dst + d0), p0123);
              st_u32_sc1(reinterpret_cast<uint32_t*>(dst + d1), q0123);
            } else {
              uint8_t* dst = reinterpret_cast<uint8_t*>(p.v_cache) + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
              st_u32_sc1(reinterpret_cast<uint32_t*>(dst + d0), p0123);
              st_u32_sc1(reinterpret_cast<uint32_t*>(dst + d1), q0123);
            }
          }
        }
      }
    }
  }
  {
    unsigned* sb_rdy = p.ch_ready + SWA_CNT_BASE + (size_t)par * (140 * 32);
    if (kind == 0) {
      if (wave < (M_LE_8 ? 4 : 8)) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(sb_rdy), sb * 128 + wave * 4, 0, A_SC1);
      }
    } else {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) __builtin_amdgcn_raw_buffer_store_b32((int)epoch, rsrc(sb_rdy), sb * 128, 0, A_SC1);
    }
  }
  }
  if (threadIdx.x == 0) {
    if (inc_ret_llc(p.ctl + 16) + 1u == (unsigned)gridDim.x) {
      store_llc(p.ctl + 16, 0u);
      store_llc(p.ctl + 0, s_epoch + 1u);
    }
  }
}

// ============================================================================
// High-Batch (M = 33..512) 2-Stage Fused MoE xGMI AR + Residual + RMSNorm + FP8 QKV + NeoX RoPE + KV Store
//   Stage A (`mimo_moear_qkv_hi_stage_a_kernel<SKIP_AR, USE_Q_IPC>`):
//     - Grid = M WGs x 512 threads (1 WG = 1 full row of 4096 cols, 8 waves, 8 cols/thread = v4i!).
//     - Zero cross-WG ss_buf sync! Single intra-WG LDS barrier for exact RMSNorm inv_rms!
//     - When !SKIP_AR && p.tp > 1:
//         * USE_Q_IPC=true (M >= 64): quantizes x_partial to 2x-smaller INT8 blk128 + fp32 scale,
//           pushes to all peers, sets per-row flag at PAYLOAD_BYTES + row*4, polls peers, sums!
//         * USE_Q_IPC=false (M = 33..63): pushes BF16 payload, sets per-row flag, polls peers, sums!
//     - Writes post-MoE residual `res_out[row, :]`, blk128 FP8 E4M3FNUZ `q_act[par][row, :]` (already scaled by inv_rms!),
//       and `s_act[par][row, 0..31]` (incorporating inv_rms so Stage B needs ZERO inv_rms loads!).
//   Stage B (`mimo_moear_qkv_hi_stage_b_kernel<MB>`):
//     - Grid = (stage_b_pair, ceil(M/MB)) x 256 threads (4 waves = 1..4 M-tiles of 16 rows x 2 paired N16 tiles!).
//     - Full-K per wave (ZERO K-split LDS barriers!), double-buffered LDS [2][MB][136B] FP8 activation + [2][MB] scales!
//     - Reuses loaded FP8 weights across MB = 32 or 64 rows in registers -> massive compute efficiency!
//     - Direct register-to-output NeoX RoPE(64) + asymmetric K(192)/V(128) KV store!
// ============================================================================
template <bool SKIP_AR, bool USE_Q_IPC>
__global__ void __launch_bounds__(512, 2) mimo_moear_qkv_hi_stage_a_kernel(Params p) {
  const int row = blockIdx.x;
  if (row >= p.M) return;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int c_blk = tid >> 4;   // 0..31 (16 threads/blk128 chunk)
  const int col8 = tid & 15;    // 0..15 (8 cols/thread = 16B v4i)
  const int gcol = tid * 8;

  __shared__ float sm_ss[8];
  const unsigned epoch = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 0, A_SC1));
  const int par = (int)(epoch & 1u);

  v4i res_pk = {0, 0, 0, 0}, gam_pk = {0, 0, 0, 0};
  const bool pre_rg = SKIP_AR || (p.tp <= 1);
  if (pre_rg) {
    res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
    gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
  }

  float h[8];
  v4i out_res;
  if constexpr (!SKIP_AR) {
    if (p.tp > 1) {
      const v4i xp_pk = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)row * H + gcol);
      const auto r_loc = rsrc(p.ipc[p.rank]);
      __amdgpu_buffer_rsrc_t r_peer[TP - 1];
#pragma unroll
      for (int d = 1; d < TP; d++) {
        const int peer = (p.rank + d) & (TP - 1);
        r_peer[d - 1] = rsrc((peer < p.tp) ? p.ipc[peer] : p.ipc[p.rank]);
      }
      if constexpr (USE_Q_IPC) {
        float xf[8];
        float xam = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          xf[2 * i]     = bf2f((uint32_t)xp_pk[i] & 0xffffu);
          xf[2 * i + 1] = bf2f((uint32_t)xp_pk[i] >> 16);
          xam = fmaxf(xam, fmaxf(fabsf(xf[2 * i]), fabsf(xf[2 * i + 1])));
        }
        xam = shfl_max16(xam);
        const float am_c = fmaxf(xam, 1.e-10f);
        const float xsc = am_c * (1.f / 127.f);
        const float xinv = 127.f * fast_rcpf(am_c);
        const v2i qpk = {
            pack4_i8(xf[0] * xinv, xf[1] * xinv, xf[2] * xinv, xf[3] * xinv),
            pack4_i8(xf[4] * xinv, xf[5] * xinv, xf[6] * xinv, xf[7] * xinv)};
        const int q_off = par * SLOT_BYTES + p.rank * PEER_STRIDE + row * H + gcol;
        const int s_off = par * SLOT_BYTES + p.rank * PEER_STRIDE + Q_SCALE_OFF + (row * NCH + c_blk) * 4;
        // Ring-order peer push: straight-line unrolled stores when p.tp == TP (zero branch per peer!)
        if (p.tp == TP) {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            __builtin_amdgcn_raw_buffer_store_b64(qpk, r_peer[d - 1], q_off, 0, A_SYS);
          }
          if (col8 == 0) {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(xsc), r_peer[d - 1], s_off, 0, A_SYS);
            }
          }
        } else {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            const int peer = (p.rank + d) & (TP - 1);
            if (peer < p.tp) {
              __builtin_amdgcn_raw_buffer_store_b64(qpk, r_peer[d - 1], q_off, 0, A_SYS);
              if (col8 == 0) __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(xsc), r_peer[d - 1], s_off, 0, A_SYS);
            }
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        bar();
        if (tid == 0) {
          const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + PAYLOAD_BYTES + row * 4;
          if (p.tp == TP) {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_peer[d - 1], foff, 0, A_SYS);
            }
          } else {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              const int peer = (p.rank + d) & (TP - 1);
              if (peer < p.tp) {
                __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_peer[d - 1], foff, 0, A_SYS);
              }
            }
          }
        }
        // Overlap resid + gamma HBM loads with peer xGMI flag wait
        res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
        gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
        if (wave == 0) {
          const bool poll_lane = (lane < p.tp && lane != p.rank);
          const int foff = par * SLOT_BYTES + lane * PEER_STRIDE + PAYLOAD_BYTES + row * 4;
          unsigned f = poll_lane ? (unsigned)BLD1(r_loc, foff, A_SYS) : epoch;
          for (int spin = 0; __any(f != epoch); spin++) {
            if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
            asm volatile("" ::: "memory");
            if (spin >= 4096) __builtin_amdgcn_s_sleep(16);
            else if (spin >= 128) __builtin_amdgcn_s_sleep(1);
            if (f != epoch) f = (unsigned)BLD1(r_loc, foff, A_SYS);
          }
        }
        bar();
        // Deterministic src = 0..tp-1 sum using identical INT8 blk128 dequant for self & peers
        // -> 100% bit-identical across all TP ranks (zero cross-rank drift across 48 layers)!
        // Issue all peer INT8 payload loads AND only 1 scale load per 16-lane blk128 group (col8==0 + __shfl)
        // -> cuts scale global traffic 16x and keeps all peer loads pipelined in flight!
        v2i rq_arr[TP];
        float rsc_arr[TP];
        const int src_base_q = par * SLOT_BYTES + row * H + gcol;
        const int src_base_s = par * SLOT_BYTES + Q_SCALE_OFF + (row * NCH + c_blk) * 4;
        if (p.tp == TP) {
#pragma unroll
          for (int src = 0; src < TP; src++) {
            if (src == p.rank) {
              rq_arr[src] = qpk;
              rsc_arr[src] = xsc;
            } else {
              rq_arr[src] = __builtin_amdgcn_raw_buffer_load_b64(r_loc, src_base_q + src * PEER_STRIDE, 0, A_SYS);
              rsc_arr[src] = (col8 == 0)
                  ? __int_as_float(BLD1(r_loc, src_base_s + src * PEER_STRIDE, A_SYS))
                  : 0.f;
            }
          }
        } else {
#pragma unroll
          for (int src = 0; src < TP; src++) {
            if (src < p.tp) {
              if (src == p.rank) {
                rq_arr[src] = qpk;
                rsc_arr[src] = xsc;
              } else {
                rq_arr[src] = __builtin_amdgcn_raw_buffer_load_b64(r_loc, src_base_q + src * PEER_STRIDE, 0, A_SYS);
                rsc_arr[src] = (col8 == 0)
                    ? __int_as_float(BLD1(r_loc, src_base_s + src * PEER_STRIDE, A_SYS))
                    : 0.f;
              }
            }
          }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          h[2 * i]     = bf2f((uint32_t)res_pk[i] & 0xffffu);
          h[2 * i + 1] = bf2f((uint32_t)res_pk[i] >> 16);
        }
#pragma unroll
        for (int src = 0; src < TP; src++) {
          if (src < p.tp) {
            const v2i rq = rq_arr[src];
            const float rsc = (src == p.rank) ? rsc_arr[src] : __shfl(rsc_arr[src], lane & ~15);
            h[0] += i8_b0(rq.x) * rsc; h[1] += i8_b1(rq.x) * rsc;
            h[2] += i8_b2(rq.x) * rsc; h[3] += i8_b3(rq.x) * rsc;
            h[4] += i8_b0(rq.y) * rsc; h[5] += i8_b1(rq.y) * rsc;
            h[6] += i8_b2(rq.y) * rsc; h[7] += i8_b3(rq.y) * rsc;
          }
        }
      } else {
        const int off = par * SLOT_BYTES + p.rank * PEER_STRIDE + (row * H + gcol) * 2;
        if (p.tp == TP) {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            __builtin_amdgcn_raw_buffer_store_b128(xp_pk, r_peer[d - 1], off, 0, A_SYS);
          }
        } else {
#pragma unroll
          for (int d = 1; d < TP; d++) {
            const int peer = (p.rank + d) & (TP - 1);
            if (peer < p.tp) {
              __builtin_amdgcn_raw_buffer_store_b128(xp_pk, r_peer[d - 1], off, 0, A_SYS);
            }
          }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        bar();
        if (tid == 0) {
          const int foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + PAYLOAD_BYTES + row * 4;
          if (p.tp == TP) {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_peer[d - 1], foff, 0, A_SYS);
            }
          } else {
#pragma unroll
            for (int d = 1; d < TP; d++) {
              const int peer = (p.rank + d) & (TP - 1);
              if (peer < p.tp) {
                __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_peer[d - 1], foff, 0, A_SYS);
              }
            }
          }
        }
        res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
        gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);
        if (wave == 0) {
          const bool poll_lane = (lane < p.tp && lane != p.rank);
          const int foff = par * SLOT_BYTES + lane * PEER_STRIDE + PAYLOAD_BYTES + row * 4;
          unsigned f = poll_lane ? (unsigned)BLD1(r_loc, foff, A_SYS) : epoch;
          for (int spin = 0; __any(f != epoch); spin++) {
            if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
            asm volatile("" ::: "memory");
            if (spin >= 128) __builtin_amdgcn_s_sleep(1);
            if (f != epoch) f = (unsigned)BLD1(r_loc, foff, A_SYS);
          }
        }
        bar();
        v4i peer_pk[TP];
#pragma unroll
        for (int src = 0; src < TP; src++) {
          if (src < p.tp && src != p.rank) {
            const int o0 = par * SLOT_BYTES + src * PEER_STRIDE + (row * H + gcol) * 2;
            peer_pk[src] = BLD(r_loc, o0, A_SYS);
          }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          h[2 * i]     = bf2f((uint32_t)xp_pk[i] & 0xffffu) + bf2f((uint32_t)res_pk[i] & 0xffffu);
          h[2 * i + 1] = bf2f((uint32_t)xp_pk[i] >> 16)     + bf2f((uint32_t)res_pk[i] >> 16);
        }
#pragma unroll
        for (int src = 0; src < TP; src++) {
          if (src < p.tp && src != p.rank) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
              h[2 * i]     += bf2f((uint32_t)peer_pk[src][i] & 0xffffu);
              h[2 * i + 1] += bf2f((uint32_t)peer_pk[src][i] >> 16);
            }
          }
        }
      }
    } else {
      const v4i xp_pk = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)row * H + gcol);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        h[2 * i]     = bf2f((uint32_t)xp_pk[i] & 0xffffu) + bf2f((uint32_t)res_pk[i] & 0xffffu);
        h[2 * i + 1] = bf2f((uint32_t)xp_pk[i] >> 16)     + bf2f((uint32_t)res_pk[i] >> 16);
      }
    }
    for (int i = 0; i < 4; i++) {
      const uint32_t b0 = f2bf(h[2 * i]), b1 = f2bf(h[2 * i + 1]);
      out_res[i] = (int)(b0 | (b1 << 16));
      h[2 * i] = bf2f(b0);
      h[2 * i + 1] = bf2f(b1);
    }
  } else {
    out_res = res_pk;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      h[2 * i]     = bf2f((uint32_t)res_pk[i] & 0xffffu);
      h[2 * i + 1] = bf2f((uint32_t)res_pk[i] >> 16);
    }
  }
  *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;

  // Exact single-barrier intra-WG RMSNorm + blk128 FP8 E4M3FNUZ quant!
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += h[i] * h[i];
  ss = wave_sum64(ss);
  if (lane == 0) sm_ss[wave] = ss;
  bar();
  const float tot = (sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3])
                  + (sm_ss[4] + sm_ss[5] + sm_ss[6] + sm_ss[7]);
  const float ir = rsqrtf(tot / (float)H + p.eps);

  float y[8];
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    y[2 * i]     = h[2 * i]     * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu);
    y[2 * i + 1] = h[2 * i + 1] * ir * bf2f((uint32_t)gam_pk[i] >> 16);
    am = fmaxf(am, fmaxf(fabsf(y[2 * i]), fabsf(y[2 * i + 1])));
  }
  am = shfl_max16(am);
  const float am_c = fmaxf(am, 1.e-10f);
  const float sc = am_c * (1.f / 240.f);
  const float inv_sc = 240.f * fast_rcpf(am_c);
  const uint32_t p0 = (__builtin_amdgcn_cvt_pk_fp8_f32(y[0] * inv_sc, y[1] * inv_sc, 0, false) & 0xffffu) |
                      ((__builtin_amdgcn_cvt_pk_fp8_f32(y[2] * inv_sc, y[3] * inv_sc, 0, false) & 0xffffu) << 16);
  const uint32_t p1 = (__builtin_amdgcn_cvt_pk_fp8_f32(y[4] * inv_sc, y[5] * inv_sc, 0, false) & 0xffffu) |
                      ((__builtin_amdgcn_cvt_pk_fp8_f32(y[6] * inv_sc, y[7] * inv_sc, 0, false) & 0xffffu) << 16);

  uint8_t* q_act_p = p.q_act + (size_t)par * MMAX * H;
  float* s_act_p = p.s_act + (size_t)par * MMAX * NCH;
  __builtin_amdgcn_raw_buffer_store_b64((v2i){(int)p0, (int)p1}, rsrc(q_act_p), row * H + gcol, 0, A_SC1);
  if (col8 == 0) {
    __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rsrc(s_act_p), (row * NCH + c_blk) * 4, 0, A_SC1);
  }
}

// ============================================================================
// TP8 High-Batch (M >= 192) 2-Stage INT8 Reduce-Scatter + BF16 All-Gather:
//   Stage A1 (`mimo_moear_qkv_tp8_rs_kernel<HAS_MOE>`):
//     - Grid = M WGs x 512 threads (1 WG/row, 8 cols/thread).
//     - Reduces local topk-8 MoE experts (if HAS_MOE), quantizes row to INT8 blk128 + fp32 scale,
//       and pushes ONLY to its single owner rank `owner = row & 7` (1.84 MB/GPU vs 14.7 MB/GPU!).
//       Uses A_SC1 for self-owner (`owner == p.rank`) and A_SYS for remote owner, + 1 per-row RS flag.
//   Stage A2 (`mimo_moear_qkv_tp8_ag_kernel`):
//     - Grid = M WGs x 512 threads (1 WG/row, 8 cols/thread).
//     - Owned-first WG scheduling: `blockIdx.x < n_own` (<= 64 WGs!) ALWAYS maps to this rank's
//       owned rows (`row = blockIdx.x * 8 + p.rank`), while `blockIdx.x >= n_own` maps bijectively
//       to all non-owned rows for any `p.M`! Because GPU hardware dispatches `blockIdx.x = 0, 1, ...`
//       first, ALL <= 64 owned WGs land on CUs immediately and NEVER starve behind non-owned WGs!
//     - Owned rows wait on 8 peers' RS flags (self `A_SC1`, remote `A_SYS`), deterministically sum
//       INT8 partials src=0..7 in FP32, convert to BF16, and broadcast reduced BF16 row in ring
//       order `(p.rank + d) & 7` (d=1..7, `A_SYS`) + 1 per-row AG flag (3.68 MB/GPU); self-owned
//       row already holds `red_bf16` in registers so it skips local AG IPC store/load!
//     - Non-owned rows wait on owner's AG flag (`A_SYS`) and load reduced BF16.
//     - All M rows add local `resid`, write `res_out`, compute exact RMSNorm + blk128 FP8
//       `q_act`/`s_act` for `mimo_moear_qkv_hi_stage_b_kernel` (unchanged!).
// ============================================================================
template <bool HAS_MOE>
__global__ void __launch_bounds__(512, 2) mimo_moear_qkv_tp8_rs_kernel(Params p) {
  if constexpr (TP == 8) {
    const int row = blockIdx.x;
    if (row >= p.M) return;
    const int tid = threadIdx.x;
    const int c_blk = tid >> 4;   // 0..31 (16 threads/blk128 chunk)
    const int col8 = tid & 15;    // 0..15 (8 cols/thread)
    const int gcol = tid * 8;

    const unsigned epoch = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 0, A_SC1));
    const int par = (int)(epoch & 1u);
    const int owner = row & 7;
    const int own_idx = row >> 3;  // 0..63

    float xf[8];
    if constexpr (HAS_MOE) {
#pragma unroll
      for (int i = 0; i < 8; i++) xf[i] = 0.f;
      const v4i id0 = *reinterpret_cast<const v4i*>(p.moe_ids + row * 8);
      const v4i id1 = *reinterpret_cast<const v4i*>(p.moe_ids + row * 8 + 4);
      const int ids[8] = {id0[0], id0[1], id0[2], id0[3], id1[0], id1[1], id1[2], id1[3]};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        if ((unsigned)ids[k] < 256u) {
          const v4i v = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)(row * 8 + k) * H + gcol);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            xf[2 * i]     += bf2f((uint32_t)v[i] & 0xffffu);
            xf[2 * i + 1] += bf2f((uint32_t)v[i] >> 16);
          }
        }
      }
    } else {
      const v4i xp_pk = *reinterpret_cast<const v4i*>(p.x_partial + (size_t)row * H + gcol);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        xf[2 * i]     = bf2f((uint32_t)xp_pk[i] & 0xffffu);
        xf[2 * i + 1] = bf2f((uint32_t)xp_pk[i] >> 16);
      }
    }

    float xam = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) xam = fmaxf(xam, fabsf(xf[i]));
    xam = shfl_max16(xam);
    const float am_c = fmaxf(xam, 1.e-10f);
    const float xsc = am_c * (1.f / 127.f);
    const float xinv = 127.f * fast_rcpf(am_c);
    const v2i qpk = {
        pack4_i8(xf[0] * xinv, xf[1] * xinv, xf[2] * xinv, xf[3] * xinv),
        pack4_i8(xf[4] * xinv, xf[5] * xinv, xf[6] * xinv, xf[7] * xinv)};

    const auto r_own = rsrc(p.ipc[owner]);
    const int q_off = par * SLOT_BYTES + p.rank * PEER_STRIDE + own_idx * H + gcol;
    const int s_off = par * SLOT_BYTES + p.rank * PEER_STRIDE + Q_SCALE_OFF + (own_idx * NCH + c_blk) * 4;
    const int f_off = par * SLOT_BYTES + p.rank * PEER_STRIDE + PAYLOAD_BYTES + own_idx * 4;

    if (owner == p.rank) {
      __builtin_amdgcn_raw_buffer_store_b64(qpk, r_own, q_off, 0, A_SC1);
      if (col8 == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(xsc), r_own, s_off, 0, A_SC1);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_own, f_off, 0, A_SC1);
      }
    } else {
      __builtin_amdgcn_raw_buffer_store_b64(qpk, r_own, q_off, 0, A_SYS);
      if (col8 == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(xsc), r_own, s_off, 0, A_SYS);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
        __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_own, f_off, 0, A_SYS);
      }
    }
  }
}

__global__ void __launch_bounds__(512, 2) mimo_moear_qkv_tp8_ag_kernel(Params p) {
  if constexpr (TP == 8) {
    const int bid = blockIdx.x;
    if (bid >= p.M) return;
    // Owned-first bijective WG-to-row mapping (works for ANY p.M >= 1):
    //   bid in [0, n_own): owned rows (row & 7) == p.rank -> scheduled FIRST on CUs!
    //   bid in [n_own, p.M): all non-owned rows in ascending order.
    const int n_own = (p.M > p.rank) ? (((p.M - 1 - p.rank) >> 3) + 1) : 0;
    int row, owner, own_idx;
    if (bid < n_own) {
      own_idx = bid;
      owner = p.rank;
      row = (own_idx << 3) + p.rank;
    } else {
      const int rem = bid - n_own;
      const int q = rem / 7;
      const int r = rem - q * 7;
      owner = (r < p.rank) ? r : (r + 1);
      own_idx = q;
      row = (own_idx << 3) + owner;
    }
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int c_blk = tid >> 4;   // 0..31 (16 threads/blk128 chunk)
    const int col8 = tid & 15;    // 0..15 (8 cols/thread)
    const int gcol = tid * 8;

    __shared__ float sm_ss[8];
    const unsigned epoch = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 0, A_SC1));
    const int par = (int)(epoch & 1u);
    const auto r_loc = rsrc(p.ipc[p.rank]);

    // Overlap resid + gamma HBM loads with peer xGMI flag wait
    const v4i res_pk = *reinterpret_cast<const v4i*>(p.resid + (size_t)row * H + gcol);
    const v4i gam_pk = *reinterpret_cast<const v4i*>(p.gamma + gcol);

    v4i red_bf16;
    if (owner == p.rank) {
      // Wait for all 8 peers' RS INT8 partials (own_idx) in local IPC buffer
      if (wave == 0) {
        const bool poll_lane = (lane < 8);
        const int f_off = par * SLOT_BYTES + lane * PEER_STRIDE + PAYLOAD_BYTES + own_idx * 4;
        unsigned f = epoch;
        if (poll_lane) {
          f = (lane == p.rank) ? (unsigned)BLD1(r_loc, f_off, A_SC1)
                               : (unsigned)BLD1(r_loc, f_off, A_SYS);
        }
        for (int spin = 0; __any(f != epoch); spin++) {
          if (spin > (1 << 22)) { if (lane == 0) trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 4096) __builtin_amdgcn_s_sleep(16);
          else if (spin >= 128) __builtin_amdgcn_s_sleep(1);
          if (f != epoch) {
            f = (lane == p.rank) ? (unsigned)BLD1(r_loc, f_off, A_SC1)
                                 : (unsigned)BLD1(r_loc, f_off, A_SYS);
          }
        }
      }
      bar();

      // Deterministic src = 0..7 INT8 blk128 dequant + FP32 sum in 2x4 pipelined groups (low VGPRs -> 2+ WGs/CU!)
      const int src_base_q = par * SLOT_BYTES + own_idx * H + gcol;
      const int src_base_s = par * SLOT_BYTES + Q_SCALE_OFF + (own_idx * NCH + c_blk) * 4;
      float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int grp = 0; grp < 2; grp++) {
        v2i rq_g[4];
        float rsc_g[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int src = grp * 4 + j;
          if (src == p.rank) {
            rq_g[j] = __builtin_amdgcn_raw_buffer_load_b64(r_loc, src_base_q + src * PEER_STRIDE, 0, A_SC1);
            rsc_g[j] = (col8 == 0)
                ? __int_as_float(BLD1(r_loc, src_base_s + src * PEER_STRIDE, A_SC1))
                : 0.f;
          } else {
            rq_g[j] = __builtin_amdgcn_raw_buffer_load_b64(r_loc, src_base_q + src * PEER_STRIDE, 0, A_SYS);
            rsc_g[j] = (col8 == 0)
                ? __int_as_float(BLD1(r_loc, src_base_s + src * PEER_STRIDE, A_SYS))
                : 0.f;
          }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const v2i rq = rq_g[j];
          const float rsc = __shfl(rsc_g[j], lane & ~15);
          sum[0] += i8_b0(rq.x) * rsc; sum[1] += i8_b1(rq.x) * rsc;
          sum[2] += i8_b2(rq.x) * rsc; sum[3] += i8_b3(rq.x) * rsc;
          sum[4] += i8_b0(rq.y) * rsc; sum[5] += i8_b1(rq.y) * rsc;
          sum[6] += i8_b2(rq.y) * rsc; sum[7] += i8_b3(rq.y) * rsc;
        }
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        red_bf16[i] = (int)(f2bf(sum[2 * i]) | (f2bf(sum[2 * i + 1]) << 16));
      }

      // Broadcast reduced BF16 row to all 7 peers in ring order (p.rank + d) & 7 (d=1..7, A_SYS).
      // Owned row already holds `red_bf16` in registers -> skip local AG store/flag roundtrip!
      const int ag_off = par * SLOT_BYTES + p.rank * PEER_STRIDE + AG_PAYLOAD_OFF + (own_idx * H + gcol) * 2;
      const int ag_foff = par * SLOT_BYTES + p.rank * PEER_STRIDE + AG_FLAG_OFF + own_idx * 4;
      __amdgpu_buffer_rsrc_t r_peer[7];
#pragma unroll
      for (int d = 1; d < 8; d++) {
        r_peer[d - 1] = rsrc(p.ipc[(p.rank + d) & 7]);
      }
#pragma unroll
      for (int d = 1; d < 8; d++) {
        __builtin_amdgcn_raw_buffer_store_b128(red_bf16, r_peer[d - 1], ag_off, 0, A_SYS);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      bar();
      if (tid == 0) {
#pragma unroll
        for (int d = 1; d < 8; d++) {
          __builtin_amdgcn_raw_buffer_store_b32((int)epoch, r_peer[d - 1], ag_foff, 0, A_SYS);
        }
      }
    } else {
      // Non-owned row: wait for owner rank's AG BF16 broadcast for own_idx
      if (tid == 0) {
        const int ag_foff = par * SLOT_BYTES + owner * PEER_STRIDE + AG_FLAG_OFF + own_idx * 4;
        unsigned f = (unsigned)BLD1(r_loc, ag_foff, A_SYS);
        for (int spin = 0; f != epoch; spin++) {
          if (spin > (1 << 22)) { trip(p, __LINE__); break; }
          asm volatile("" ::: "memory");
          if (spin >= 4096) __builtin_amdgcn_s_sleep(16);
          else if (spin >= 128) __builtin_amdgcn_s_sleep(1);
          f = (unsigned)BLD1(r_loc, ag_foff, A_SYS);
        }
      }
      bar();
      const int ag_off = par * SLOT_BYTES + owner * PEER_STRIDE + AG_PAYLOAD_OFF + (own_idx * H + gcol) * 2;
      red_bf16 = BLD(r_loc, ag_off, A_SYS);
    }

    // Add local resid -> post-MoE residual `res_out`, exact RMSNorm + blk128 FP8 `q_act`/`s_act`
    float h[8];
    v4i out_res;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float s0 = bf2f((uint32_t)res_pk[i] & 0xffffu) + bf2f((uint32_t)red_bf16[i] & 0xffffu);
      const float s1 = bf2f((uint32_t)res_pk[i] >> 16)     + bf2f((uint32_t)red_bf16[i] >> 16);
      const uint32_t b0 = f2bf(s0), b1 = f2bf(s1);
      out_res[i] = (int)(b0 | (b1 << 16));
      h[2 * i] = bf2f(b0);
      h[2 * i + 1] = bf2f(b1);
    }
    *reinterpret_cast<v4i*>(p.res_out + (size_t)row * H + gcol) = out_res;

    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += h[i] * h[i];
    ss = wave_sum64(ss);
    if (lane == 0) sm_ss[wave] = ss;
    bar();
    const float tot = (sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3])
                    + (sm_ss[4] + sm_ss[5] + sm_ss[6] + sm_ss[7]);
    const float ir = rsqrtf(tot / (float)H + p.eps);

    float y[8];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      y[2 * i]     = h[2 * i]     * ir * bf2f((uint32_t)gam_pk[i] & 0xffffu);
      y[2 * i + 1] = h[2 * i + 1] * ir * bf2f((uint32_t)gam_pk[i] >> 16);
      am = fmaxf(am, fmaxf(fabsf(y[2 * i]), fabsf(y[2 * i + 1])));
    }
    am = shfl_max16(am);
    const float am_c = fmaxf(am, 1.e-10f);
    const float sc = am_c * (1.f / 240.f);
    const float inv_sc = 240.f * fast_rcpf(am_c);
    const uint32_t p0 = (__builtin_amdgcn_cvt_pk_fp8_f32(y[0] * inv_sc, y[1] * inv_sc, 0, false) & 0xffffu) |
                        ((__builtin_amdgcn_cvt_pk_fp8_f32(y[2] * inv_sc, y[3] * inv_sc, 0, false) & 0xffffu) << 16);
    const uint32_t p1 = (__builtin_amdgcn_cvt_pk_fp8_f32(y[4] * inv_sc, y[5] * inv_sc, 0, false) & 0xffffu) |
                        ((__builtin_amdgcn_cvt_pk_fp8_f32(y[6] * inv_sc, y[7] * inv_sc, 0, false) & 0xffffu) << 16);

    uint8_t* q_act_p = p.q_act + (size_t)par * MMAX * H;
    float* s_act_p = p.s_act + (size_t)par * MMAX * NCH;
    __builtin_amdgcn_raw_buffer_store_b64((v2i){(int)p0, (int)p1}, rsrc(q_act_p), row * H + gcol, 0, A_SC1);
    if (col8 == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_int(sc), rsrc(s_act_p), (row * NCH + c_blk) * 4, 0, A_SC1);
    }
  }
}

// Stage B High-Batch Paired FP8 QKV + NeoX RoPE(64) + Asymmetric K(192)/V(128) KV Store
//   - MB=64 (M > 128): 2x2 wave grid: wm = wave >> 1 (32 rows = 2 M-tiles), wn = wave & 1 (1 pair = 2 N16 tiles)!
//     Each WG computes 64 rows x 64 cols (4 N16 tiles), reusing double-buffered LDS [2][64][136B] FP8 across 4 N-tiles!
//   - MB=32 (M = 33..128): 2x2 wave grid: wm = wave >> 1 (16 rows), wk = wave & 1 (2-way K-split, 16 chunks/wave).
template <int MB, int NP = 2>
__global__ void __launch_bounds__(256, 2) mimo_moear_qkv_hi_stage_b_kernel(Params p) {
  static_assert(MB == 32 || MB == 64, "MB must be 32 or 64");
  static_assert(NP == 1 || NP == 2, "NP must be 1 or 2");
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int kg = lane >> 4, c = lane & 15;
  const int mb = blockIdx.y;
  const int m0 = mb * MB;
  if (m0 >= p.M) return;
  const int m_rem = min(MB, p.M - m0);

  const int q_size = p.num_q_heads * HEAD_DIM, k_size = p.num_kv_heads * HEAD_DIM;
  const int q_wgs = p.num_q_heads * 6, k_wgs = p.num_kv_heads * 6;
  const int stage_b_pair = q_wgs + k_wgs + p.num_kv_heads * 4;

  auto decode_sb = [&](int sb_i, int& kind, int& head_idx, int& sub, int& n16_tile, int& is_rot) {
    is_rot = 0;
    if (sb_i < q_wgs) {
      kind = 0; head_idx = sb_i / 6; const int loc = sb_i - head_idx * 6;
      if (loc < 2) { is_rot = 1; sub = loc; n16_tile = head_idx * 12 + loc; }
      else { sub = 4 + (loc - 2) * 2; n16_tile = head_idx * 12 + sub; }
    } else if (sb_i < q_wgs + k_wgs) {
      kind = 1; const int kb_i = sb_i - q_wgs; head_idx = kb_i / 6; const int loc = kb_i - head_idx * 6;
      if (loc < 2) { is_rot = 1; sub = loc; n16_tile = (q_size / 16) + head_idx * 12 + loc; }
      else { sub = 4 + (loc - 2) * 2; n16_tile = (q_size / 16) + head_idx * 12 + sub; }
    } else {
      kind = 2; const int vb_i = sb_i - q_wgs - k_wgs; head_idx = vb_i / 4; const int loc = vb_i - head_idx * 4;
      sub = loc * 2; n16_tile = ((q_size + k_size) / 16) + head_idx * 8 + sub;
    }
  };

  const unsigned epoch = __builtin_amdgcn_readfirstlane((unsigned)BLD1(rsrc(p.ctl), 0, A_SC1));
  const int par = (int)(epoch & 1u);
  uint8_t* q_act_p = p.q_act + (size_t)par * MMAX * H;
  float* s_act_p = p.s_act + (size_t)par * MMAX * NCH;
  const auto r_qa = rsrc(q_act_p);
  const auto r_sa = rsrc(s_act_p);

  if constexpr (MB == 64 && NP == 2) {
    const int wm = wave >> 1, wn = wave & 1;
    const int sb = blockIdx.x * 2 + wn;
    const bool sb_valid = sb < stage_b_pair;
    const int sb_clamped = sb_valid ? sb : 0;
    int kind, head_idx, sub, n16_tile, is_rot;
    decode_sb(sb_clamped, kind, head_idx, sub, n16_tile, is_rot);
    const int n16_2 = is_rot ? (n16_tile + 2) : (n16_tile + 1);
    const int n_scale_1 = n16_tile >> 3;
    const int n_scale_2 = n16_2 >> 3;

    const auto r_wq = rsrc(p.wq_pack + (size_t)n16_tile * NCH * 2048);
    const auto r_wq2 = rsrc(p.wq_pack + (size_t)n16_2 * NCH * 2048);
    const float* sq1_ptr = reinterpret_cast<const float*>(to_sgpr_ptr(p.sq + (size_t)n_scale_1 * NCH));
    const float* sq2_ptr = reinterpret_cast<const float*>(to_sgpr_ptr(p.sq + (size_t)n_scale_2 * NCH));

    __shared__ uint8_t sm_qa[2][64][136];
    __shared__ float sm_sa[2][64];

    const int ld_r = tid >> 3;          // 0..31
    const int ld_c16 = (tid & 7) * 16;  // 0, 16, ..., 112
    const bool ld_v0 = (ld_r < m_rem);
    const bool ld_v1 = (ld_r + 32 < m_rem);
    const bool ld_vs = (tid < m_rem);
    const int qa_off0 = (m0 + ld_r) * H + ld_c16;
    const int qa_off1 = (m0 + ld_r + 32) * H + ld_c16;
    const int sa_off0 = (m0 + tid) * NCH;
    // Pipelined global loads (issue all 3 loads before writing LDS -> zero serial vmcnt(0) stalls!)
    auto issue_qa = [&](int kb, v4i& g0, v4i& g1, float& gs) {
      g0 = ld_v0 ? BLD(r_qa, qa_off0 + kb * 128, 0) : (v4i){0, 0, 0, 0};
      g1 = ld_v1 ? BLD(r_qa, qa_off1 + kb * 128, 0) : (v4i){0, 0, 0, 0};
      if (tid < 64) {
        gs = ld_vs ? __int_as_float(BLD1(r_sa, (sa_off0 + kb) * 4, 0)) : 0.f;
      }
    };
    auto store_qa = [&](int buf, const v4i& g0, const v4i& g1, float gs) {
      *reinterpret_cast<v4i*>(&sm_qa[buf][ld_r][ld_c16]) = g0;
      *reinterpret_cast<v4i*>(&sm_qa[buf][ld_r + 32][ld_c16]) = g1;
      if (tid < 64) sm_sa[buf][tid] = gs;
    };

    v4i ga0, ga1;
    float gsa = 0.f;
    issue_qa(0, ga0, ga1, gsa);
    v4i wx0 = BLD(r_wq, lane * 16, 2), wx1 = BLD(r_wq, 1024 + lane * 16, 2);
    v4i wy0 = BLD(r_wq2, lane * 16, 2), wy1 = BLD(r_wq2, 1024 + lane * 16, 2);
    store_qa(0, ga0, ga1, gsa);
    bar();

    v4f acc_x[2] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    v4f acc_y[2] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int rl_c0 = wm * 32 + c;
    const int rl_c1 = wm * 32 + 16 + c;

    auto do_step_64x64 = [&](int buf, int kb, const v4i& cwx0, const v4i& cwx1, const v4i& cwy0, const v4i& cwy1,
                             bool prefetch, v4i& nwx0, v4i& nwx1, v4i& nwy0, v4i& nwy1) {
      const float ws1 = sq1_ptr[kb];
      const float ws2 = sq2_ptr[kb];
      const v4i a0_m0 = *reinterpret_cast<const v4i*>(&sm_qa[buf][rl_c0][kg * 16]);
      const v4i a1_m0 = *reinterpret_cast<const v4i*>(&sm_qa[buf][rl_c0][64 + kg * 16]);
      const v4i a0_m1 = *reinterpret_cast<const v4i*>(&sm_qa[buf][rl_c1][kg * 16]);
      const v4i a1_m1 = *reinterpret_cast<const v4i*>(&sm_qa[buf][rl_c1][64 + kg * 16]);
      const v4f sa_m0 = *reinterpret_cast<const v4f*>(&sm_sa[buf][wm * 32 + kg * 4]);
      const v4f sa_m1 = *reinterpret_cast<const v4f*>(&sm_sa[buf][wm * 32 + 16 + kg * 4]);

      v4i nga0, nga1;
      float ngsa = 0.f;
      if (prefetch) {
        issue_qa(kb + 1, nga0, nga1, ngsa);
        const int noff = (kb + 1) * 2048 + lane * 16;
        nwx0 = BLD(r_wq, noff, 2);
        nwx1 = BLD(r_wq, noff + 1024, 2);
        nwy0 = BLD(r_wq2, noff, 2);
        nwy1 = BLD(r_wq2, noff + 1024, 2);
      }

      const long wx0_lo = lo64(cwx0), wx0_hi = hi64(cwx0), wx1_lo = lo64(cwx1), wx1_hi = hi64(cwx1);
      const long wy0_lo = lo64(cwy0), wy0_hi = hi64(cwy0), wy1_lo = lo64(cwy1), wy1_hi = hi64(cwy1);
      v4f px0 = {0.f, 0.f, 0.f, 0.f}, py0 = {0.f, 0.f, 0.f, 0.f};
      px0 = mfma_fp8(lo64(a0_m0), wx0_lo, px0); py0 = mfma_fp8(lo64(a0_m0), wy0_lo, py0);
      px0 = mfma_fp8(hi64(a0_m0), wx0_hi, px0); py0 = mfma_fp8(hi64(a0_m0), wy0_hi, py0);
      px0 = mfma_fp8(lo64(a1_m0), wx1_lo, px0); py0 = mfma_fp8(lo64(a1_m0), wy1_lo, py0);
      px0 = mfma_fp8(hi64(a1_m0), wx1_hi, px0); py0 = mfma_fp8(hi64(a1_m0), wy1_hi, py0);

      v4f px1 = {0.f, 0.f, 0.f, 0.f}, py1 = {0.f, 0.f, 0.f, 0.f};
      px1 = mfma_fp8(lo64(a0_m1), wx0_lo, px1); py1 = mfma_fp8(lo64(a0_m1), wy0_lo, py1);
      px1 = mfma_fp8(hi64(a0_m1), wx0_hi, px1); py1 = mfma_fp8(hi64(a0_m1), wy0_hi, py1);
      px1 = mfma_fp8(lo64(a1_m1), wx1_lo, px1); py1 = mfma_fp8(lo64(a1_m1), wy1_lo, py1);
      px1 = mfma_fp8(hi64(a1_m1), wx1_hi, px1); py1 = mfma_fp8(hi64(a1_m1), wy1_hi, py1);

#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc_x[0][r] += px0[r] * (sa_m0[r] * ws1);
        acc_y[0][r] += py0[r] * (sa_m0[r] * ws2);
        acc_x[1][r] += px1[r] * (sa_m1[r] * ws1);
        acc_y[1][r] += py1[r] * (sa_m1[r] * ws2);
      }
      if (prefetch) {
        store_qa(buf ^ 1, nga0, nga1, ngsa);
        bar();
      }
    };

    v4i bwx0, bwx1, bwy0, bwy1;
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < NCH - 2; kb += 2) {
      do_step_64x64(0, kb, wx0, wx1, wy0, wy1, true, bwx0, bwx1, bwy0, bwy1);
      do_step_64x64(1, kb + 1, bwx0, bwx1, bwy0, bwy1, true, wx0, wx1, wy0, wy1);
    }
    do_step_64x64(0, NCH - 2, wx0, wx1, wy0, wy1, true, bwx0, bwx1, bwy0, bwy1);
    do_step_64x64(1, NCH - 1, bwx0, bwx1, bwy0, bwy1, false, wx0, wx1, wy0, wy1);

    if (sb_valid) {
#pragma unroll
      for (int m = 0; m < 2; m++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int r_id = m0 + wm * 32 + m * 16 + kg * 4 + r;
          if (r_id < p.M) {
            float fx_out, fy_out;
            if (is_rot) {
              const float xv = bf2f(f2bf(acc_x[m][r]));
              const float yv = bf2f(f2bf(acc_y[m][r]));
              const int d = sub * 16 + c;
              const int64_t cs_base = p.positions[r_id] * 64;
              const float cv = load_cs(p.cos_sin_cache, cs_base + d, p.cos_sin_bf16);
              const float sv = load_cs(p.cos_sin_cache, cs_base + 32 + d, p.cos_sin_bf16);
              fx_out = xv * cv - yv * sv;
              fy_out = yv * cv + xv * sv;
            } else if (kind == 2) {
              fx_out = acc_x[m][r] * p.v_scale;
              fy_out = acc_y[m][r] * p.v_scale;
            } else {
              fx_out = acc_x[m][r];
              fy_out = acc_y[m][r];
            }
            if (kind == 0 || (p.swa_mode & 2) == 0) {
              const uint32_t bx = f2bf(fx_out), by = f2bf(fy_out);
              const uint32_t p0 = bx | (__shfl_xor(bx, 1) << 16);
              const uint32_t q0 = by | (__shfl_xor(by, 1) << 16);
              if ((c & 1) == 0) {
                const int d0 = sub * 16 + c;
                const int d1 = is_rot ? (32 + d0) : (d0 + 16);
                if (kind == 0) {
                  uint16_t* dst = p.q_out + (size_t)r_id * q_size + (size_t)head_idx * HEAD_DIM;
                  *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                  *reinterpret_cast<uint32_t*>(dst + d1) = q0;
                } else {
                  const int64_t loc = p.locations[r_id];
                  if (loc >= 0) {
                    if (kind == 1) {
                      uint16_t* dst = p.k_cache + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
                      *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                      *reinterpret_cast<uint32_t*>(dst + d1) = q0;
                    } else {
                      uint16_t* dst = p.v_cache + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
                      *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                      *reinterpret_cast<uint32_t*>(dst + d1) = q0;
                    }
                  }
                }
              }
            } else {
              const uint32_t fx8 = f2fp8_u8(fx_out), fy8 = f2fp8_u8(fy_out);
              const uint16_t p0_16 = (uint16_t)(fx8 | (__shfl_xor(fx8, 1) << 8));
              const uint16_t q0_16 = (uint16_t)(fy8 | (__shfl_xor(fy8, 1) << 8));
              if ((c & 1) == 0) {
                const int d0 = sub * 16 + c;
                const int d1 = is_rot ? (32 + d0) : (d0 + 16);
                const int64_t loc = p.locations[r_id];
                if (loc >= 0) {
                  if (kind == 1) {
                    uint8_t* dst = reinterpret_cast<uint8_t*>(p.k_cache) + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
                    *reinterpret_cast<uint16_t*>(dst + d0) = p0_16;
                    *reinterpret_cast<uint16_t*>(dst + d1) = q0_16;
                  } else {
                    uint8_t* dst = reinterpret_cast<uint8_t*>(p.v_cache) + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
                    *reinterpret_cast<uint16_t*>(dst + d0) = p0_16;
                    *reinterpret_cast<uint16_t*>(dst + d1) = q0_16;
                  }
                }
              }
            }
          }
        }
      }
    }
  } else if constexpr (MB == 64 && NP == 1) {
    // 64 rows x 1 paired N32 tile (4 waves = 4 M-tiles of 16 rows, full K=32 chunks):
    // On TP8 (stage_b_pair=58), M=512 launches 58*8 = 464 WGs (1.53 WGs/CU), 17.9 KB LDS (2+ WGs/CU),
    // low VGPRs (~82), ZERO K-split reduction barriers, and 4-wave weight reuse in L1/L2!
    const int sb = blockIdx.x;
    int kind, head_idx, sub, n16_tile, is_rot;
    decode_sb(sb, kind, head_idx, sub, n16_tile, is_rot);
    const int n16_2 = is_rot ? (n16_tile + 2) : (n16_tile + 1);
    const int n_scale_1 = n16_tile >> 3;
    const int n_scale_2 = n16_2 >> 3;

    const auto r_wq = rsrc(p.wq_pack + (size_t)n16_tile * NCH * 2048);
    const auto r_wq2 = rsrc(p.wq_pack + (size_t)n16_2 * NCH * 2048);
    const float* sq1_ptr = reinterpret_cast<const float*>(to_sgpr_ptr(p.sq + (size_t)n_scale_1 * NCH));
    const float* sq2_ptr = reinterpret_cast<const float*>(to_sgpr_ptr(p.sq + (size_t)n_scale_2 * NCH));

    __shared__ uint8_t sm_qa[2][64][136];
    __shared__ float sm_sa[2][64];

    const int ld_r = tid >> 3;          // 0..31
    const int ld_c16 = (tid & 7) * 16;  // 0, 16, ..., 112
    const bool ld_v0 = (ld_r < m_rem);
    const bool ld_v1 = (ld_r + 32 < m_rem);
    const bool ld_vs = (tid < m_rem);
    const int qa_off0 = (m0 + ld_r) * H + ld_c16;
    const int qa_off1 = (m0 + ld_r + 32) * H + ld_c16;
    const int sa_off0 = (m0 + tid) * NCH;
    auto issue_qa = [&](int kb, v4i& g0, v4i& g1, float& gs) {
      g0 = ld_v0 ? BLD(r_qa, qa_off0 + kb * 128, 0) : (v4i){0, 0, 0, 0};
      g1 = ld_v1 ? BLD(r_qa, qa_off1 + kb * 128, 0) : (v4i){0, 0, 0, 0};
      if (tid < 64) {
        gs = ld_vs ? __int_as_float(BLD1(r_sa, (sa_off0 + kb) * 4, 0)) : 0.f;
      }
    };
    auto store_qa = [&](int buf, const v4i& g0, const v4i& g1, float gs) {
      *reinterpret_cast<v4i*>(&sm_qa[buf][ld_r][ld_c16]) = g0;
      *reinterpret_cast<v4i*>(&sm_qa[buf][ld_r + 32][ld_c16]) = g1;
      if (tid < 64) sm_sa[buf][tid] = gs;
    };

    v4i ga0, ga1;
    float gsa = 0.f;
    issue_qa(0, ga0, ga1, gsa);
    v4i wx0 = BLD(r_wq, lane * 16, 2), wx1 = BLD(r_wq, 1024 + lane * 16, 2);
    v4i wy0 = BLD(r_wq2, lane * 16, 2), wy1 = BLD(r_wq2, 1024 + lane * 16, 2);
    store_qa(0, ga0, ga1, gsa);
    bar();

    v4f acc_x = {0.f, 0.f, 0.f, 0.f};
    v4f acc_y = {0.f, 0.f, 0.f, 0.f};
    const int rl_c = wave * 16 + c;

    auto do_step_64x32 = [&](int buf, int kb, const v4i& cwx0, const v4i& cwx1, const v4i& cwy0, const v4i& cwy1,
                             bool prefetch, v4i& nwx0, v4i& nwx1, v4i& nwy0, v4i& nwy1) {
      const float ws1 = sq1_ptr[kb];
      const float ws2 = sq2_ptr[kb];
      const v4i a0 = *reinterpret_cast<const v4i*>(&sm_qa[buf][rl_c][kg * 16]);
      const v4i a1 = *reinterpret_cast<const v4i*>(&sm_qa[buf][rl_c][64 + kg * 16]);
      const v4f sa_v = *reinterpret_cast<const v4f*>(&sm_sa[buf][wave * 16 + kg * 4]);

      v4i nga0, nga1;
      float ngsa = 0.f;
      if (prefetch) {
        issue_qa(kb + 1, nga0, nga1, ngsa);
        const int noff = (kb + 1) * 2048 + lane * 16;
        nwx0 = BLD(r_wq, noff, 2);
        nwx1 = BLD(r_wq, noff + 1024, 2);
        nwy0 = BLD(r_wq2, noff, 2);
        nwy1 = BLD(r_wq2, noff + 1024, 2);
      }

      const long a0_lo = lo64(a0), a0_hi = hi64(a0), a1_lo = lo64(a1), a1_hi = hi64(a1);
      v4f px = {0.f, 0.f, 0.f, 0.f}, py = {0.f, 0.f, 0.f, 0.f};
      px = mfma_fp8(a0_lo, lo64(cwx0), px); py = mfma_fp8(a0_lo, lo64(cwy0), py);
      px = mfma_fp8(a0_hi, hi64(cwx0), px); py = mfma_fp8(a0_hi, hi64(cwy0), py);
      px = mfma_fp8(a1_lo, lo64(cwx1), px); py = mfma_fp8(a1_lo, lo64(cwy1), py);
      px = mfma_fp8(a1_hi, hi64(cwx1), px); py = mfma_fp8(a1_hi, hi64(cwy1), py);

#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc_x[r] += px[r] * (sa_v[r] * ws1);
        acc_y[r] += py[r] * (sa_v[r] * ws2);
      }
      if (prefetch) {
        store_qa(buf ^ 1, nga0, nga1, ngsa);
        bar();
      }
    };

    v4i bwx0, bwx1, bwy0, bwy1;
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < NCH - 2; kb += 2) {
      do_step_64x32(0, kb, wx0, wx1, wy0, wy1, true, bwx0, bwx1, bwy0, bwy1);
      do_step_64x32(1, kb + 1, bwx0, bwx1, bwy0, bwy1, true, wx0, wx1, wy0, wy1);
    }
    do_step_64x32(0, NCH - 2, wx0, wx1, wy0, wy1, true, bwx0, bwx1, bwy0, bwy1);
    do_step_64x32(1, NCH - 1, bwx0, bwx1, bwy0, bwy1, false, wx0, wx1, wy0, wy1);

#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int r_id = m0 + wave * 16 + kg * 4 + r;
      if (r_id < p.M) {
        float fx_out, fy_out;
        if (is_rot) {
          const float xv = bf2f(f2bf(acc_x[r]));
          const float yv = bf2f(f2bf(acc_y[r]));
          const int d = sub * 16 + c;
          const int64_t cs_base = p.positions[r_id] * 64;
          const float cv = load_cs(p.cos_sin_cache, cs_base + d, p.cos_sin_bf16);
          const float sv = load_cs(p.cos_sin_cache, cs_base + 32 + d, p.cos_sin_bf16);
          fx_out = xv * cv - yv * sv;
          fy_out = yv * cv + xv * sv;
        } else if (kind == 2) {
          fx_out = acc_x[r] * p.v_scale;
          fy_out = acc_y[r] * p.v_scale;
        } else {
          fx_out = acc_x[r];
          fy_out = acc_y[r];
        }
        if (kind == 0 || (p.swa_mode & 2) == 0) {
          const uint32_t bx = f2bf(fx_out), by = f2bf(fy_out);
          const uint32_t p0 = bx | (__shfl_xor(bx, 1) << 16);
          const uint32_t q0 = by | (__shfl_xor(by, 1) << 16);
          if ((c & 1) == 0) {
            const int d0 = sub * 16 + c;
            const int d1 = is_rot ? (32 + d0) : (d0 + 16);
            if (kind == 0) {
              uint16_t* dst = p.q_out + (size_t)r_id * q_size + (size_t)head_idx * HEAD_DIM;
              *reinterpret_cast<uint32_t*>(dst + d0) = p0;
              *reinterpret_cast<uint32_t*>(dst + d1) = q0;
            } else {
              const int64_t loc = p.locations[r_id];
              if (loc >= 0) {
                if (kind == 1) {
                  uint16_t* dst = p.k_cache + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
                  *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                  *reinterpret_cast<uint32_t*>(dst + d1) = q0;
                } else {
                  uint16_t* dst = p.v_cache + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
                  *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                  *reinterpret_cast<uint32_t*>(dst + d1) = q0;
                }
              }
            }
          }
        } else {
          const uint32_t fx8 = f2fp8_u8(fx_out), fy8 = f2fp8_u8(fy_out);
          const uint16_t p0_16 = (uint16_t)(fx8 | (__shfl_xor(fx8, 1) << 8));
          const uint16_t q0_16 = (uint16_t)(fy8 | (__shfl_xor(fy8, 1) << 8));
          if ((c & 1) == 0) {
            const int d0 = sub * 16 + c;
            const int d1 = is_rot ? (32 + d0) : (d0 + 16);
            const int64_t loc = p.locations[r_id];
            if (loc >= 0) {
              if (kind == 1) {
                uint8_t* dst = reinterpret_cast<uint8_t*>(p.k_cache) + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
                *reinterpret_cast<uint16_t*>(dst + d0) = p0_16;
                *reinterpret_cast<uint16_t*>(dst + d1) = q0_16;
              } else {
                uint8_t* dst = reinterpret_cast<uint8_t*>(p.v_cache) + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
                *reinterpret_cast<uint16_t*>(dst + d0) = p0_16;
                *reinterpret_cast<uint16_t*>(dst + d1) = q0_16;
              }
            }
          }
        }
      }
    }
  } else {
    const int sb = blockIdx.x;
    int kind, head_idx, sub, n16_tile, is_rot;
    decode_sb(sb, kind, head_idx, sub, n16_tile, is_rot);
    const int n16_2 = is_rot ? (n16_tile + 2) : (n16_tile + 1);
    const int n_scale_1 = n16_tile >> 3;
    const int n_scale_2 = n16_2 >> 3;

    const auto r_wq = rsrc(p.wq_pack + (size_t)n16_tile * NCH * 2048);
    const auto r_wq2 = rsrc(p.wq_pack + (size_t)n16_2 * NCH * 2048);
    const float* sq1_ptr = reinterpret_cast<const float*>(to_sgpr_ptr(p.sq + (size_t)n_scale_1 * NCH));
    const float* sq2_ptr = reinterpret_cast<const float*>(to_sgpr_ptr(p.sq + (size_t)n_scale_2 * NCH));

    __shared__ union {
      struct {
        uint8_t qa[2][2][32][136];
        float sa[2][2][32];
      } st;
      v2f red[2][2][16][16];
    } sm;

    const int wm = wave >> 1, wk = wave & 1;
    const int kb_base = wk * 16;
    const int ld_r = (wm * 64 + lane) >> 3;
    const int ld_c16 = (lane & 7) * 16;
    const bool ld_v0 = (ld_r < m_rem);
    const bool ld_v1 = (ld_r + 16 < m_rem);
    const bool ld_vs = (lane < m_rem);
    const int qa_off0 = (m0 + ld_r) * H + ld_c16;
    const int qa_off1 = (m0 + ld_r + 16) * H + ld_c16;
    const int sa_off0 = (m0 + lane) * NCH;
    auto issue_qa_wk = [&](int kb_local, v4i& g0, v4i& g1, float& gs) {
      const int kb = kb_base + kb_local;
      g0 = ld_v0 ? BLD(r_qa, qa_off0 + kb * 128, 0) : (v4i){0, 0, 0, 0};
      g1 = ld_v1 ? BLD(r_qa, qa_off1 + kb * 128, 0) : (v4i){0, 0, 0, 0};
      if (wm == 0 && lane < 32) {
        gs = ld_vs ? __int_as_float(BLD1(r_sa, (sa_off0 + kb) * 4, 0)) : 0.f;
      }
    };
    auto store_qa_wk = [&](int buf, const v4i& g0, const v4i& g1, float gs) {
      *reinterpret_cast<v4i*>(&sm.st.qa[buf][wk][ld_r][ld_c16]) = g0;
      *reinterpret_cast<v4i*>(&sm.st.qa[buf][wk][ld_r + 16][ld_c16]) = g1;
      if (wm == 0 && lane < 32) sm.st.sa[buf][wk][lane] = gs;
    };

    v4i ga0, ga1;
    float gsa = 0.f;
    issue_qa_wk(0, ga0, ga1, gsa);
    v4i wx0 = BLD(r_wq, kb_base * 2048 + lane * 16, 2);
    v4i wx1 = BLD(r_wq, kb_base * 2048 + 1024 + lane * 16, 2);
    v4i wy0 = BLD(r_wq2, kb_base * 2048 + lane * 16, 2);
    v4i wy1 = BLD(r_wq2, kb_base * 2048 + 1024 + lane * 16, 2);
    store_qa_wk(0, ga0, ga1, gsa);
    bar();

    v4f acc_x = {0.f, 0.f, 0.f, 0.f};
    v4f acc_y = {0.f, 0.f, 0.f, 0.f};
    const int rl_c = wm * 16 + c;

    auto do_step_32 = [&](int buf, int kbl, const v4i& cwx0, const v4i& cwx1, const v4i& cwy0, const v4i& cwy1,
                          bool prefetch, v4i& nwx0, v4i& nwx1, v4i& nwy0, v4i& nwy1) {
      const int kb = kb_base + kbl;
      const float ws1 = sq1_ptr[kb];
      const float ws2 = sq2_ptr[kb];
      const v4i a0 = *reinterpret_cast<const v4i*>(&sm.st.qa[buf][wk][rl_c][kg * 16]);
      const v4i a1 = *reinterpret_cast<const v4i*>(&sm.st.qa[buf][wk][rl_c][64 + kg * 16]);
      const v4f sa_v = *reinterpret_cast<const v4f*>(&sm.st.sa[buf][wk][wm * 16 + kg * 4]);

      v4i nga0, nga1;
      float ngsa = 0.f;
      if (prefetch) {
        issue_qa_wk(kbl + 1, nga0, nga1, ngsa);
        const int noff = (kb + 1) * 2048 + lane * 16;
        nwx0 = BLD(r_wq, noff, 2);
        nwx1 = BLD(r_wq, noff + 1024, 2);
        nwy0 = BLD(r_wq2, noff, 2);
        nwy1 = BLD(r_wq2, noff + 1024, 2);
      }

      const long a0_lo = lo64(a0), a0_hi = hi64(a0), a1_lo = lo64(a1), a1_hi = hi64(a1);
      v4f px = {0.f, 0.f, 0.f, 0.f}, py = {0.f, 0.f, 0.f, 0.f};
      px = mfma_fp8(a0_lo, lo64(cwx0), px); py = mfma_fp8(a0_lo, lo64(cwy0), py);
      px = mfma_fp8(a0_hi, hi64(cwx0), px); py = mfma_fp8(a0_hi, hi64(cwy0), py);
      px = mfma_fp8(a1_lo, lo64(cwx1), px); py = mfma_fp8(a1_lo, lo64(cwy1), py);
      px = mfma_fp8(a1_hi, hi64(cwx1), px); py = mfma_fp8(a1_hi, hi64(cwy1), py);

#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc_x[r] += px[r] * (sa_v[r] * ws1);
        acc_y[r] += py[r] * (sa_v[r] * ws2);
      }
      if (prefetch) {
        store_qa_wk(buf ^ 1, nga0, nga1, ngsa);
        bar();
      }
    };

    v4i bwx0, bwx1, bwy0, bwy1;
#pragma clang loop unroll(disable)
    for (int kbl = 0; kbl < 14; kbl += 2) {
      do_step_32(0, kbl, wx0, wx1, wy0, wy1, true, bwx0, bwx1, bwy0, bwy1);
      do_step_32(1, kbl + 1, bwx0, bwx1, bwy0, bwy1, true, wx0, wx1, wy0, wy1);
    }
    do_step_32(0, 14, wx0, wx1, wy0, wy1, true, bwx0, bwx1, bwy0, bwy1);
    do_step_32(1, 15, bwx0, bwx1, bwy0, bwy1, false, wx0, wx1, wy0, wy1);

    bar();
    for (int r = 0; r < 4; r++) {
      sm.red[wk][wm][kg * 4 + r][c] = (v2f){acc_x[r], acc_y[r]};
    }
    bar();
    if (wk == 0) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int r_id = m0 + wm * 16 + kg * 4 + r;
        if (r_id < p.M) {
          const v2f sxy = sm.red[0][wm][kg * 4 + r][c] + sm.red[1][wm][kg * 4 + r][c];
          float fx_out, fy_out;
          if (is_rot) {
            const float xv = bf2f(f2bf(sxy[0]));
            const float yv = bf2f(f2bf(sxy[1]));
            const int d = sub * 16 + c;
            const int64_t cs_base = p.positions[r_id] * 64;
            const float cv = load_cs(p.cos_sin_cache, cs_base + d, p.cos_sin_bf16);
            const float sv = load_cs(p.cos_sin_cache, cs_base + 32 + d, p.cos_sin_bf16);
            fx_out = xv * cv - yv * sv;
            fy_out = yv * cv + xv * sv;
          } else if (kind == 2) {
            fx_out = sxy[0] * p.v_scale;
            fy_out = sxy[1] * p.v_scale;
          } else {
            fx_out = sxy[0];
            fy_out = sxy[1];
          }
          if (kind == 0 || (p.swa_mode & 2) == 0) {
            const uint32_t bx = f2bf(fx_out), by = f2bf(fy_out);
            const uint32_t p0 = bx | (__shfl_xor(bx, 1) << 16);
            const uint32_t q0 = by | (__shfl_xor(by, 1) << 16);
            if ((c & 1) == 0) {
              const int d0 = sub * 16 + c;
              const int d1 = is_rot ? (32 + d0) : (d0 + 16);
              if (kind == 0) {
                uint16_t* dst = p.q_out + (size_t)r_id * q_size + (size_t)head_idx * HEAD_DIM;
                *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                *reinterpret_cast<uint32_t*>(dst + d1) = q0;
              } else {
                const int64_t loc = p.locations[r_id];
                if (loc >= 0) {
                  if (kind == 1) {
                    uint16_t* dst = p.k_cache + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
                    *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                    *reinterpret_cast<uint32_t*>(dst + d1) = q0;
                  } else {
                    uint16_t* dst = p.v_cache + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
                    *reinterpret_cast<uint32_t*>(dst + d0) = p0;
                    *reinterpret_cast<uint32_t*>(dst + d1) = q0;
                  }
                }
              }
            }
          } else {
            const uint32_t fx8 = f2fp8_u8(fx_out), fy8 = f2fp8_u8(fy_out);
            const uint16_t p0_16 = (uint16_t)(fx8 | (__shfl_xor(fx8, 1) << 8));
            const uint16_t q0_16 = (uint16_t)(fy8 | (__shfl_xor(fy8, 1) << 8));
            if ((c & 1) == 0) {
              const int d0 = sub * 16 + c;
              const int d1 = is_rot ? (32 + d0) : (d0 + 16);
              const int64_t loc = p.locations[r_id];
              if (loc >= 0) {
                if (kind == 1) {
                  uint8_t* dst = reinterpret_cast<uint8_t*>(p.k_cache) + loc * p.k_stride0 + (size_t)head_idx * HEAD_DIM;
                  *reinterpret_cast<uint16_t*>(dst + d0) = p0_16;
                  *reinterpret_cast<uint16_t*>(dst + d1) = q0_16;
                } else {
                  uint8_t* dst = reinterpret_cast<uint8_t*>(p.v_cache) + loc * p.v_stride0 + (size_t)head_idx * V_DIM;
                  *reinterpret_cast<uint16_t*>(dst + d0) = p0_16;
                  *reinterpret_cast<uint16_t*>(dst + d1) = q0_16;
                }
              }
            }
          }
        }
      }
    }
  }

  if (tid == 0) {
    const unsigned total_wgs = (unsigned)gridDim.x * (unsigned)gridDim.y;
    if (inc_ret_llc(p.ctl + 16) + 1u == total_wgs) {
      store_llc(p.ctl + 16, 0u);
      store_llc(p.ctl + 0, epoch + 1u);
    }
  }
}
}  // namespace mimo_moear_qkv

extern "C" int mimo_moear_qkv_params_size() { return (int)sizeof(mimo_moear_qkv::Params); }
extern "C" size_t mimo_moear_qkv_ipc_bytes() { return mimo_moear_qkv::IPC_BYTES; }
extern "C" int mimo_moear_qkv_set_guard(void* record) { return tile_guard::set_record(record); }

extern "C" int mimo_moear_qkv_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_moear_qkv::Params*>(params_ptr);
  if (p.M <= 0 || p.M > mimo_moear_qkv::MMAX) return -1;
  (void)hipGetLastError();
  if (p.M <= 32) {
    const int stage_b_pair = p.num_q_heads * 6 + p.num_kv_heads * 10;
    if (p.swa_out != nullptr) {
      if (p.M > 16 || p.swa_window <= 0 || p.swa_window > 128 || p.swa_bs <= 0 || p.swa_bs > 16) return -2;
      const int n_slots = (p.M <= 8) ? p.M : ((p.M + 1) >> 1);
      const int grid_swa = mimo_moear_qkv::NCH + stage_b_pair + p.num_q_heads * n_slots;
      const bool preload_kv = ((p.swa_mode & 1) != 0);
      const bool kv_fp8 = ((p.swa_mode & 2) != 0);
      auto launch_swa = [&](auto kv_tag) {
        constexpr bool KFP8 = decltype(kv_tag)::value;
        if (p.M <= 8) {
          if (preload_kv) {
            if (p.skip_ar) {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<true, false, true, true, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            } else if (p.moe_ids) {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<false, true, true, true, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            } else {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<false, false, true, true, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            }
          } else {
            if (p.skip_ar) {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<true, false, true, false, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            } else if (p.moe_ids) {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<false, true, true, false, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            } else {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<false, false, true, false, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            }
          }
        } else {
          if (preload_kv) {
            if (p.skip_ar) {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<true, false, false, true, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            } else if (p.moe_ids) {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<false, true, false, true, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            } else {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<false, false, false, true, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            }
          } else {
            if (p.skip_ar) {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<true, false, false, false, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            } else if (p.moe_ids) {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<false, true, false, false, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            } else {
              hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_swa_kernel<false, false, false, false, KFP8>), dim3(grid_swa), dim3(1024), 0, (hipStream_t)stream, p);
            }
          }
        }
      };
      if (kv_fp8) launch_swa(std::true_type{});
      else launch_swa(std::false_type{});
      return (int)hipGetLastError();
    }
    const int grid_pair = mimo_moear_qkv::NCH + stage_b_pair;
    if (p.M <= 8) {
      if (p.skip_ar) {
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_fast16_kernel<true, false, true>),
                           dim3(grid_pair), dim3(1024), 0, (hipStream_t)stream, p);
      } else if (p.moe_ids) {
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_fast16_kernel<false, true, true>),
                           dim3(grid_pair), dim3(1024), 0, (hipStream_t)stream, p);
      } else {
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_fast16_kernel<false, false, true>),
                           dim3(grid_pair), dim3(1024), 0, (hipStream_t)stream, p);
      }
    } else {
      if (p.skip_ar) {
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_fast16_kernel<true, false, false>),
                           dim3(grid_pair), dim3(1024), 0, (hipStream_t)stream, p);
      } else if (p.moe_ids) {
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_fast16_kernel<false, true, false>),
                           dim3(grid_pair), dim3(1024), 0, (hipStream_t)stream, p);
      } else {
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_fast16_kernel<false, false, false>),
                           dim3(grid_pair), dim3(1024), 0, (hipStream_t)stream, p);
      }
    }
  } else {
    // High-batch (M = 33..512): 2-Stage RowPar MoE AR + RMSNorm + FP8 quant -> 2D-Tiled Paired FP8 QKV + RoPE + KV Store!
    // Stage A uses 2x-smaller INT8 blk128 xGMI AR for M >= 64 (when !skip_ar && tp > 1), lossless BF16 for M = 33..63.
    if (p.skip_ar) {
      hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_hi_stage_a_kernel<true, false>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    } else if constexpr (mimo_moear_qkv::TP == 8) {
      if (p.tp == 8 && p.M >= 192) {
        if (p.moe_ids) {
          hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_tp8_rs_kernel<true>),
                             dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
        } else {
          hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_tp8_rs_kernel<false>),
                             dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
        }
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_tp8_ag_kernel),
                           dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
      } else if (p.M >= 64 && p.tp > 1) {
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_hi_stage_a_kernel<false, true>),
                           dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
      } else {
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_hi_stage_a_kernel<false, false>),
                           dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
      }
    } else if (p.M >= 64 && p.tp > 1) {
      hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_hi_stage_a_kernel<false, true>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    } else {
      hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_hi_stage_a_kernel<false, false>),
                         dim3(p.M), dim3(512), 0, (hipStream_t)stream, p);
    }
    const int stage_b_pair = p.num_q_heads * 6 + p.num_kv_heads * 10;
    if (p.M <= 128) {
      const int nmb = (p.M + 31) >> 5;
      hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_hi_stage_b_kernel<32, 1>),
                         dim3(stage_b_pair, nmb), dim3(256), 0, (hipStream_t)stream, p);
    } else if constexpr (mimo_moear_qkv::TP == 8) {
      if (p.M <= 256) {
        const int nmb = (p.M + 31) >> 5;
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_hi_stage_b_kernel<32, 1>),
                           dim3(stage_b_pair, nmb), dim3(256), 0, (hipStream_t)stream, p);
      } else {
        const int nmb = (p.M + 63) >> 6;
        hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_hi_stage_b_kernel<64, 1>),
                           dim3(stage_b_pair, nmb), dim3(256), 0, (hipStream_t)stream, p);
      }
    } else {
      const int nmb = (p.M + 63) >> 6;
      hipLaunchKernelGGL((mimo_moear_qkv::mimo_moear_qkv_hi_stage_b_kernel<64, 2>),
                         dim3((stage_b_pair + 1) >> 1, nmb), dim3(256), 0, (hipStream_t)stream, p);
    }
  }
  return (int)hipGetLastError();
}
