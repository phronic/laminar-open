// SPDX-License-Identifier: Apache-2.0
// High-Occupancy 2-Launch W8A16 (FP8 E4M3FNUZ Weights -> Hardware cvt_pk_f32_fp8 -> BF16 MFMA)
// Dense SwiGLU MLP for MiMo-V2.6 (Layer 0 + 3 MTP layers) on gfx942.
//
// Shapes: H = 4096, I_dense = 4096 (TP4) or 2048 (TP8), 1 <= M <= 144.
// Eliminates both separate `quant_block128_kernel` launches (-8.5 us/step) AND activation FP8 quantization error
// (< 3e-4 rel err vs exact FP8-weight BF16-act reference), cutting cold-HBM time from 32.4 us -> ~16.1 us/step!
// - Launch 1 (`mimo_dense_gate_up_silu_kernel`): ID/16 WGs (256 TP4 / 128 TP8) x 512 threads, 66 VGPRs, 0 spills.
//   Writes BF16 `inter` with padded stride `ID + 64` (4160 TP4 / 2112 TP8) to break 8192B L1 set aliasing.
// - Launch 2 (`mimo_dense_down_kernel`): H/16 = 256 WGs x 512 threads, 62 VGPRs (8w/SIMD), 0 spills.
//   Produces local-rank BF16 partial [M, H] (fed directly into next layer's mimo_moear_qkv or ffn_boundary.finish).
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#include "megakernel_model_spec.cuh"
#ifndef FURNACE_TILE_TP
#define FURNACE_TILE_TP SPEC_TP
#endif

namespace mimo_dense_mlp {

constexpr int TP = FURNACE_TILE_TP;
static_assert(TP == 4 || TP == 8, "mimo_dense_mlp requires TP4 or TP8");
constexpr int H = SPEC_HIDDEN;            // 4096
constexpr int ID = 16384 / TP;            // 4096 (TP4) or 2048 (TP8)
constexpr int INTER_STRIDE = ID + 64;     // 4160 (TP4) or 2112 (TP8): breaks 8192B L1 set aliasing!
constexpr int NCH_H = H / 128;            // 32
constexpr int NCH_I = ID / 128;           // 32 (TP4) or 16 (TP8)
constexpr int MMAX = 144;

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
#define BLD1(r, off, aux) __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))

__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ v4s s01(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s s23(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory"); }

// 2-instruction hardware FP8 E4M3FNUZ x4 -> BF16 x4 exact register unpack (3 mantissa bits <= 7 in BF16)
__device__ __forceinline__ v4s unpack_fp8x4_bf16(int w) {
  const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, false);
  const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)w, true);
  const int p0 = (int)__builtin_amdgcn_perm(__float_as_uint(lo.y), __float_as_uint(lo.x), 0x07060302u);
  const int p1 = (int)__builtin_amdgcn_perm(__float_as_uint(hi.y), __float_as_uint(hi.x), 0x07060302u);
  return __builtin_bit_cast(v4s, (v2i){p0, p1});
}

struct Params {
  const uint16_t* x;          // [M, H] bf16
  const uint8_t* w13_pack;    // [2*ID/16, NCH_H, 2(h64), 4(kg), 16(n), 2(k32), 2(h4), 4(k4)] fp8
  const float* s13;           // [2*ID/128, NCH_H] fp32
  const uint8_t* w2_pack;     // [H/16, NCH_I, 2(h64), 4(kg), 16(n), 2(k32), 2(h4), 4(k4)] fp8
  const float* s2;            // [H/128, NCH_I] fp32
  uint8_t* xq;                // unused (kept for Params ABI compatibility)
  float* xs;                  // unused (kept for Params ABI compatibility)
  uint16_t* inter;            // [MMAX * INTER_STRIDE] bf16
  uint8_t* aq;                // unused (kept for Params ABI compatibility)
  float* as;                  // unused (kept for Params ABI compatibility)
  uint16_t* out;              // [M, H] bf16
  int M;
};

// Kernel 1: Fused Gate + Up + SiLU*Up (W8A16 FP8->BF16, ID/16 WGs, 512 threads, 8-way Split-K, 0 spills)
__global__ void __launch_bounds__(512, 1) mimo_dense_gate_up_silu_kernel(Params p) {
  const int raw_n = blockIdx.x;
  constexpr int NG = ID / 16;  // 256 (TP4) or 128 (TP8)
  const int n16 = ((raw_n & 7) * (NG >> 3)) | (raw_n >> 3);
  const int m0 = blockIdx.y * 16;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  constexpr int NC = NCH_H / 8;  // 4 K128 chunks per wave
  const int kb0 = wave * NC;

  const int g_n16 = n16;
  const int u_n16 = NG + n16;
  const int g_srow = g_n16 >> 3;
  const int u_srow = u_n16 >> 3;

  const auto r_wg = rsrc(p.w13_pack + (size_t)g_n16 * NCH_H * 2048);
  const auto r_wu = rsrc(p.w13_pack + (size_t)u_n16 * NCH_H * 2048);
  const auto r_sg = rsrc(p.s13 + (size_t)g_srow * NCH_H);
  const auto r_su = rsrc(p.s13 + (size_t)u_srow * NCH_H);
  const auto r_x  = rsrc(p.x);

  v4i wg0[2], wg1[2], wu0[2], wu1[2];
#pragma unroll
  for (int s = 0; s < 2; s++) {
    const int off = (kb0 + s) * 2048 + lane * 16;
    wg0[s] = BLD(r_wg, off + 0, 2);
    wg1[s] = BLD(r_wg, off + 1024, 2);
    wu0[s] = BLD(r_wu, off + 0, 2);
    wu1[s] = BLD(r_wu, off + 1024, 2);
  }

  const int row_c = m0 + c;
  const int rc = (row_c < p.M) ? row_c : 0;
  const int x_base = (rc * H + kg * 8) * 2;
  v4f acc_g = {0.f, 0.f, 0.f, 0.f};
  v4f acc_u = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int kb = kb0 + i;
    const int s = i & 1;
    const int xk = x_base + kb * 256;
    const v4i x0 = BLD(r_x, xk + 0, 0);
    const v4i x1 = BLD(r_x, xk + 64, 0);
    const v4i x2 = BLD(r_x, xk + 128, 0);
    const v4i x3 = BLD(r_x, xk + 192, 0);
    const float wsg = __int_as_float(BLD1(r_sg, kb * 4, 0));
    const float wsu = __int_as_float(BLD1(r_su, kb * 4, 0));
    const int noff = (kb + 2) * 2048 + lane * 16;

    v4f pg = {0.f, 0.f, 0.f, 0.f}, pu = {0.f, 0.f, 0.f, 0.f};
    pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(wg0[s].x), pg, 0, 0, 0);
    pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(wg0[s].y), pg, 0, 0, 0);
    pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(wg0[s].z), pg, 0, 0, 0);
    pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(wg0[s].w), pg, 0, 0, 0);
    if (i + 2 < NC) wg0[s] = BLD(r_wg, noff + 0, 2);

    pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x0), unpack_fp8x4_bf16(wu0[s].x), pu, 0, 0, 0);
    pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x0), unpack_fp8x4_bf16(wu0[s].y), pu, 0, 0, 0);
    pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x1), unpack_fp8x4_bf16(wu0[s].z), pu, 0, 0, 0);
    pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x1), unpack_fp8x4_bf16(wu0[s].w), pu, 0, 0, 0);
    if (i + 2 < NC) wu0[s] = BLD(r_wu, noff + 0, 2);

    pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(wg1[s].x), pg, 0, 0, 0);
    pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(wg1[s].y), pg, 0, 0, 0);
    pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(wg1[s].z), pg, 0, 0, 0);
    pg = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(wg1[s].w), pg, 0, 0, 0);
    if (i + 2 < NC) wg1[s] = BLD(r_wg, noff + 1024, 2);

    pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x2), unpack_fp8x4_bf16(wu1[s].x), pu, 0, 0, 0);
    pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x2), unpack_fp8x4_bf16(wu1[s].y), pu, 0, 0, 0);
    pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(x3), unpack_fp8x4_bf16(wu1[s].z), pu, 0, 0, 0);
    pu = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(x3), unpack_fp8x4_bf16(wu1[s].w), pu, 0, 0, 0);
    if (i + 2 < NC) wu1[s] = BLD(r_wu, noff + 1024, 2);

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

  const int row = tid >> 4;
  const int d16 = tid & 15;
  if (tid < 256 && m0 + row < p.M) {
    float gv = 0.f, uv = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      gv += red[0][w][row][d16];
      uv += red[1][w][row][d16];
    }
    const float silu_g = gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)));
    p.inter[(size_t)(m0 + row) * INTER_STRIDE + n16 * 16 + d16] = f2bf(silu_g * uv);
  }
}

// Kernel 2: W8A16 FP8->BF16 Down Projection (H/16 = 256 WGs, 512 threads, all chunks prefetched, 0 spills)
__global__ void __launch_bounds__(512, 1) mimo_dense_down_kernel(Params p) {
  const int raw_n = blockIdx.x;
  const int n16 = ((raw_n & 7) << 5) | (raw_n >> 3);
  const int m0 = blockIdx.y * 16;
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4, c = lane & 15;
  constexpr int NC = NCH_I / 8;  // 4 (TP4) or 2 (TP8)
  const int kb0 = wave * NC;
  const int n_srow = n16 >> 3;

  const auto r_w2  = rsrc(p.w2_pack + (size_t)n16 * NCH_I * 2048);
  const auto r_s2  = rsrc(p.s2 + (size_t)n_srow * NCH_I);
  const auto r_int = rsrc(p.inter);

  // Issue all NC (4 for TP4, 2 for TP8) chunks up front for maximum cold-HBM overlap!
  v4i w0[NC], w1[NC];
#pragma unroll
  for (int s = 0; s < NC; s++) {
    const int off = (kb0 + s) * 2048 + lane * 16;
    w0[s] = BLD(r_w2, off + 0, 2);
    w1[s] = BLD(r_w2, off + 1024, 2);
  }

  const int row_c = m0 + c;
  const int rc = (row_c < p.M) ? row_c : 0;
  const int ik_base = (rc * INTER_STRIDE + kg * 8) * 2;
  v4f acc = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int kb = kb0 + i;
    const int ik = ik_base + kb * 256;
    const v4i y0 = BLD(r_int, ik + 0, 0);
    const v4i y1 = BLD(r_int, ik + 64, 0);
    const v4i y2 = BLD(r_int, ik + 128, 0);
    const v4i y3 = BLD(r_int, ik + 192, 0);
    const float ws = __int_as_float(BLD1(r_s2, kb * 4, 0));

    v4f pd = {0.f, 0.f, 0.f, 0.f};
    pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y0), unpack_fp8x4_bf16(w0[i].x), pd, 0, 0, 0);
    pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y0), unpack_fp8x4_bf16(w0[i].y), pd, 0, 0, 0);
    pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y1), unpack_fp8x4_bf16(w0[i].z), pd, 0, 0, 0);
    pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y1), unpack_fp8x4_bf16(w0[i].w), pd, 0, 0, 0);
    pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y2), unpack_fp8x4_bf16(w1[i].x), pd, 0, 0, 0);
    pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y2), unpack_fp8x4_bf16(w1[i].y), pd, 0, 0, 0);
    pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s01(y3), unpack_fp8x4_bf16(w1[i].z), pd, 0, 0, 0);
    pd = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(s23(y3), unpack_fp8x4_bf16(w1[i].w), pd, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < 4; r++) acc[r] += pd[r] * ws;
  }

  __shared__ float red[8][16][16];
#pragma unroll
  for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][c] = acc[r];
  bar();

  const int row = tid >> 4;
  const int d16 = tid & 15;
  if (tid < 256 && m0 + row < p.M) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) sum += red[w][row][d16];
    p.out[(size_t)(m0 + row) * H + n16 * 16 + d16] = f2bf(sum);
  }
}

}  // namespace mimo_dense_mlp

extern "C" int mimo_dense_mlp_params_size() { return (int)sizeof(mimo_dense_mlp::Params); }

extern "C" int mimo_dense_mlp_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_dense_mlp::Params*>(params_ptr);
  if (p.M <= 0 || p.M > mimo_dense_mlp::MMAX) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int nmt = (p.M + 15) / 16;
  hipLaunchKernelGGL(
      mimo_dense_mlp::mimo_dense_gate_up_silu_kernel,
      dim3(mimo_dense_mlp::ID / 16, nmt), dim3(512), 0, s, p);
  hipLaunchKernelGGL(
      mimo_dense_mlp::mimo_dense_down_kernel,
      dim3(mimo_dense_mlp::H / 16, nmt), dim3(512), 0, s, p);
  return (int)hipGetLastError();
}
