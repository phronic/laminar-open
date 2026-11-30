// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_fp16.h>
// CDNA3 MXFP4 (E2M1 + UE8M0/32) MoE and BF16 MFMA router for MiMo-V2.6.
// Operates DIRECTLY on native unshuffled checkpoint weights (0 bytes extra VRAM!):
//   w13: [256, 2*I, H/2]  uint8,  s13: [256, 2*I, H/32] uint8
//   w2:  [256, H,   I/2]  uint8,  s2:  [256, H,   I/32] uint8
//
// Kernels:
//   1a. mimo_router_gemm_kernel:        (16 * 4, ceil(M/16)) WGs, BF16 16x16x16 MFMA split-K=4 (~4 us!)
//   1b. mimo_router_topk_reduce_kernel: 1 wave64/token -> FP32 sigmoid + bias + exact top-8 + norm (~2.5 us!)
//   2.  mimo_mxfp4_gate_up_kernel:      zero-pack wave-GEMV + BF16 SiLU
//   3.  mimo_mxfp4_down_reduce_kernel:  zero-pack wave-GEMV + deterministic slot-0..7 combine
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "megakernel_model_spec.cuh"
#include "megakernel_tile_guard.cuh"

namespace mimo_moe {

#ifdef FURNACE_MIMO_MOE_I
constexpr int I = FURNACE_MIMO_MOE_I;
#else
constexpr int I = SPEC_MOE_I;           // 512 (TP4), 256 (TP8), or 2048 (EP4/EP8)
#endif
static_assert(SPEC_HIDDEN == 4096 && (I == 256 || I == 512 || I == 2048),
              "MiMo MXFP4 supports H=4096 with I=256 (TP8), I=512 (TP4), or I=2048 (EP4/EP8)");
static_assert(SPEC_EXPERTS_ROUTED == 256 && SPEC_TOPK == 8 && SPEC_SHARED_EXPERTS == 0,
              "MiMo MXFP4 targets 256 experts, top-k 8, 0 shared");

typedef _Float16 v2h __attribute__((ext_vector_type(2)));
constexpr int H = SPEC_HIDDEN;          // 4096
constexpr int E = SPEC_EXPERTS_ROUTED;  // 256
constexpr int TOPK = SPEC_TOPK;         // 8
constexpr int MAX_ROWS = 8192;
constexpr int RS = 4;                   // router K splits: 4096 / (4 * 4 * 32) = 8 steps

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef unsigned int v2u __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));
struct Params {
  const uint16_t* x;            // [M, H] bf16
  const uint16_t* router_w;     // [256, H] bf16
  const float* router_bias;     // [256] fp32
  const int* valid_rows;        // optional [1] int32 device scalar
  int* ids;                     // [M, 8] int32
  float* tw;                    // [M, 8] fp32
  float* router_part;           // [RS * M * 256] fp32
  const uint8_t* w13;           // [256, 2*I, H/2] uint8 (native unshuffled!)
  const uint8_t* s13;           // [256, 2*I, H/32] uint8 (native unshuffled!)
  const uint8_t* w2;            // [256, H,   I/2] uint8 (native unshuffled!)
  const uint8_t* s2;            // [256, H,   I/32] uint8 (native unshuffled!)
  uint16_t* inter;              // [M * 8, I] bf16
  uint16_t* out;                // [M, H] bf16
  int M;
  int with_router;
  int ep_start;
  int ep_end;
};

__device__ __forceinline__ void apply_ep_filter(int& eid, float& w, int ep_start, int ep_end) {
  if (ep_end > ep_start && eid >= 0) {
    if (eid >= ep_start && eid < ep_end) {
      eid -= ep_start;
    } else {
      eid = -1;
      w = 0.f;
    }
  }
}

struct V12Params {
  const uint16_t* x;
  const uint16_t* router_w;
  const float* router_bias;
  const int* valid_rows;
  int* ids;
  float* tw;
  float* router_part;
  uint8_t* xq;
  float* xs;
  const uint8_t* w13_p;   // [E, 2*I/16, H/128, 64, 16B]
  const uint8_t* s13_p;   // [E, 2*I/16, H/128, 16, 4B]
  const uint8_t* w2_p;    // [E, H/16, I/128, 64, 16B]
  const uint8_t* s2_p;    // [E, H/16, I/128, 16, 4B]
  uint8_t* inter_q;       // [M*8, I] fp8
  float* inter_s;         // [M*8, I/32] fp32
  uint16_t* down;         // [M*8, H] bf16
  uint16_t* out;          // [M, H] bf16
  int* sorted_ids;
  int* expert_ids;
  int* num_tiles;
  int M;
  int with_router;
};

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
  const unsigned long long a = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(((unsigned long long)hi << 32) | lo), 0, 0x7fffffff, 0x00020000);
}
#define BLD(r, off, aux) __builtin_amdgcn_raw_buffer_load_b128((r), (off), 0, (aux))
#define BLD2_L(r, off, aux) __builtin_bit_cast(long, __builtin_amdgcn_raw_buffer_load_b64((r), (off), 0, (aux)))
#define BLD1(r, off, aux) __builtin_amdgcn_raw_buffer_load_b32((r), (off), 0, (aux))
#define BLD_U16(r, off, aux) __builtin_amdgcn_raw_buffer_load_b16((r), (off), 0, (aux))
#define BLD_U8(r, off, aux) __builtin_amdgcn_raw_buffer_load_b8((r), (off), 0, (aux))
__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ uint32_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ float lo_bf(uint32_t p) { return bf2f(p & 0xffffu); }
__device__ __forceinline__ float hi_bf(uint32_t p) { return bf2f(p >> 16); }
__device__ __forceinline__ v4s lo_bf4(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s hi_bf4(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ v4f mfma_bf16(v4s a, v4s b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ v4f mfma_fp8(long a, long b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ float decode_e8m0(uint32_t e) {
  return (e > 0u) ? __uint_as_float(e << 23) : __uint_as_float(0x00400000u);
}
__device__ __forceinline__ long decode8_preshuffled(uint32_t w) {
  auto cv = [](uint32_t s) -> int {
    return (int)(__builtin_amdgcn_perm(0x54504c48u, 0x44403800u, s & 0x07070707u) | ((s & 0x08080808u) << 4));
  };
  return __builtin_bit_cast(long, (v2i){cv(w), cv(w >> 4)});
}
__device__ __forceinline__ long decode8_shifted(uint32_t w, uint32_t lhi, uint32_t llo) {
  auto cv = [&](uint32_t s) -> int {
    return (int)(__builtin_amdgcn_perm(lhi, llo, s & 0x07070707u) | ((s & 0x08080808u) << 4));
  };
  return __builtin_bit_cast(long, (v2i){cv(w), cv(w >> 4)});
}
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
__device__ __forceinline__ v2f unpack_bf2(uint32_t p) {
  return (v2f){bf2f(p & 0xffffu), bf2f(p >> 16)};
}
__device__ __forceinline__ v2f dot8_packed_e2m1_v2f(uint32_t u32, const v2f xf[4], v2f acc) {
  const unsigned ev = u32;
  const unsigned od = u32 >> 4;
  const unsigned me = ev & 0x07070707u;
  const unsigned hie = __builtin_amdgcn_perm(0x3f3f3f3fu, 0x3e3e3e00u, me) | ((ev & 0x08080808u) << 4);
  const unsigned loe = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, me);
  const uint32_t we02 = (uint32_t)__builtin_amdgcn_perm(hie, loe, 0x05010400u);
  const uint32_t we46 = (uint32_t)__builtin_amdgcn_perm(hie, loe, 0x07030602u);

  const unsigned mo = od & 0x07070707u;
  const unsigned hio = __builtin_amdgcn_perm(0x3f3f3f3fu, 0x3e3e3e00u, mo) | ((od & 0x08080808u) << 4);
  const unsigned loo = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, mo);
  const uint32_t wo13 = (uint32_t)__builtin_amdgcn_perm(hio, loo, 0x05010400u);
  const uint32_t wo57 = (uint32_t)__builtin_amdgcn_perm(hio, loo, 0x07030602u);

  acc += xf[0] * (v2f){bf2f(we02 & 0xffffu), bf2f(wo13 & 0xffffu)};
  acc += xf[1] * (v2f){bf2f(we02 >> 16),     bf2f(wo13 >> 16)};
  acc += xf[2] * (v2f){bf2f(we46 & 0xffffu), bf2f(wo57 & 0xffffu)};
  acc += xf[3] * (v2f){bf2f(we46 >> 16),     bf2f(wo57 >> 16)};
  return acc;
}
__device__ __forceinline__ v2f dot8_packed_e2m1_bf16_pk(uint32_t u32, v4i xv, v2f acc) {
  const v2f xf[4] = {
      unpack_bf2((uint32_t)xv[0]), unpack_bf2((uint32_t)xv[1]),
      unpack_bf2((uint32_t)xv[2]), unpack_bf2((uint32_t)xv[3]),
  };
  return dot8_packed_e2m1_v2f(u32, xf, acc);
}

__device__ __forceinline__ float dot8_packed_e2m1_bf16(uint32_t u32, v4i xv, float acc) {
  const v2f p = dot8_packed_e2m1_bf16_pk(u32, xv, (v2f){acc, 0.f});
  return p[0] + p[1];
}
__device__ __forceinline__ float decode_e8m0_x4(uint32_t e) {
  return __uint_as_float((e + 2u) << 23);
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
  const unsigned hie = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
  const unsigned hio = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, od & 0x07070707u) | ((od & 0x08080808u) << 4);
  acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, __builtin_amdgcn_perm(hie, 0u, 0x05000400u)), xe0, acc, false);
  acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, __builtin_amdgcn_perm(hie, 0u, 0x07000600u)), xe1, acc, false);
  acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, __builtin_amdgcn_perm(hio, 0u, 0x05000400u)), xo0, acc, false);
  acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, __builtin_amdgcn_perm(hio, 0u, 0x07000600u)), xo1, acc, false);
  return acc;
}

__device__ __forceinline__ unsigned long long router_max64(unsigned long long v) {
#define RSTEP(C) { \
  unsigned lo = __builtin_amdgcn_mov_dpp((int)(unsigned)v, C, 0xf, 0xf, false); \
  unsigned hi = __builtin_amdgcn_mov_dpp((int)(unsigned)(v >> 32), C, 0xf, 0xf, false); \
  unsigned long long u = ((unsigned long long)hi << 32) | lo; v = u > v ? u : v; }
  RSTEP(0xb1) RSTEP(0x4e) RSTEP(0x141) RSTEP(0x140)
#undef RSTEP
  unsigned long long m = 0;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    unsigned lo = __builtin_amdgcn_readlane((int)(unsigned)v, 16 * r);
    unsigned hi = __builtin_amdgcn_readlane((int)(unsigned)(v >> 32), 16 * r);
    unsigned long long u = ((unsigned long long)hi << 32) | lo;
    m = u > m ? u : m;
  }
  return m;
}

// Kernel 1a: 64-WG BF16 MFMA Router GEMM (RS=4 splits x 16 expert tiles x ceil(M/16) row tiles).
// Streams 2 MB router_w across 64+ CUs in ~4 us!
template <typename P>
__device__ __forceinline__ void router_gemm_tile(const P& p) {
  const int split = blockIdx.x % RS;
  const int nt = blockIdx.x / RS;  // 0..15 (16 experts/tile)
  const int mt = blockIdx.y;       // 0..ceil(M/16)-1
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, kg = lane >> 4;

  constexpr int KW = H / RS / 4;   // 256 per wave
  constexpr int STEPS = KW / 32;   // 8
  constexpr int RP = 2;

  const int row = min(mt * 16 + (lane & 15), p.M - 1);
  const int expert = nt * 16 + (lane & 15);
  const int k0 = split * (H / RS) + wave * KW + kg * 8;
  const auto rx = rsrc(p.x), rw = rsrc(p.router_w);

  v4i a[RP], w[RP];
#pragma unroll
  for (int j = 0; j < RP; j++) {
    a[j] = BLD(rx, (row * H + k0 + 32 * j) * 2, 0);
    w[j] = BLD(rw, (expert * H + k0 + 32 * j) * 2, 0);
  }
  v4f sum = {0.f, 0.f, 0.f, 0.f};
  auto body = [&](int j) {
    sum = mfma_bf16(lo_bf4(a[j]), lo_bf4(w[j]), sum);
    sum = mfma_bf16(hi_bf4(a[j]), hi_bf4(w[j]), sum);
  };
#pragma clang loop unroll(disable)
  for (int o = 0; o < STEPS / RP - 1; o++) {
#pragma unroll
    for (int j = 0; j < RP; j++) {
      const int s = o * RP + j;
      body(j);
      a[j] = BLD(rx, (row * H + k0 + 32 * (s + RP)) * 2, 0);
      w[j] = BLD(rw, (expert * H + k0 + 32 * (s + RP)) * 2, 0);
    }
  }
#pragma unroll
  for (int j = 0; j < RP; j++) body(j);

  __shared__ float red[4][16][16];
#pragma unroll
  for (int r = 0; r < 4; r++) red[wave][kg * 4 + r][lane & 15] = sum[r];
  __syncthreads();
  float val = 0.f;
#pragma unroll
  for (int wv = 0; wv < 4; wv++) val += red[wv][tid / 16][tid & 15];
  const int outrow = mt * 16 + tid / 16;
  if (outrow < p.M) {
    p.router_part[((size_t)split * p.M + outrow) * E + nt * 16 + (tid & 15)] = val;
  }
}
__global__ void __launch_bounds__(256, 4) mimo_router_gemm_kernel(Params p) {
  router_gemm_tile(p);
}
// Kernel 1b: 1 wave64 per token -> reduce RS=4 FP32 splits + sigmoid + bias + exact top-8 + renorm (~2.5 us!).
__global__ void __launch_bounds__(256, 4) mimo_router_topk_reduce_kernel(Params p) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (row >= p.M) return;
  const int lane = threadIdx.x & 63;

  v4f logits = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int split = 0; split < RS; split++) {
    const v4f vals = *reinterpret_cast<const v4f*>(p.router_part + ((size_t)split * p.M + row) * E + lane * 4);
    logits += vals;
  }
  const v4f bias = *reinterpret_cast<const v4f*>(p.router_bias + lane * 4);
  float sg[4];
  unsigned long long key[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float exponent = (float)(-1.44269504088896340736 * (double)logits[k]);
    sg[k] = __builtin_amdgcn_rcpf(1.f + exp2f(exponent));
    unsigned bits = __float_as_uint(sg[k] + bias[k]);
    if (bits == 0x80000000u) bits = 0;
    const unsigned ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    key[k] = ((unsigned long long)ordered << 8) | (255u - (unsigned)(lane * 4 + k));
  }
  float total = 0.f, mine = 0.f;
  int myid = -1;
#pragma unroll
  for (int slot = 0; slot < TOPK; slot++) {
    unsigned long long best = key[0];
#pragma unroll
    for (int k = 1; k < 4; k++) best = key[k] > best ? key[k] : best;
    const int picked = 255 - (int)(router_max64(best) & 255u);
    float score = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      if (lane * 4 + k == picked) {
        score = sg[k];
        key[k] = 0;
      }
    }
    score = __shfl(score, picked / 4);
    total += score;
    if (lane == slot) {
      myid = picked;
      mine = score;
    }
  }
  if (lane < TOPK) {
    float weight = mine / (total + 1e-20f);
    if (p.valid_rows && row >= p.valid_rows[0]) {
      myid = -1;
      weight = 0.f;
    }
    apply_ep_filter(myid, weight, p.ep_start, p.ep_end);
    p.ids[row * TOPK + lane] = myid;
    p.tw[row * TOPK + lane] = weight;
  }
}

// Kernel 2: Native unshuffled MXFP4 Gate + Up + BF16-rounded SiLU wave-GEMV using exact FP16 fdot2
// (exact E2M1 -> FP16 decode via 6 perms + 4 v_dot2_f32_f16, overflow-proof power-of-2 block shift,
// overlapped weight prefetch while unpacking x).
__global__ void __launch_bounds__(256, 4) mimo_mxfp4_gate_up_kernel(Params p) {
  const int slot_idx = blockIdx.y;
  const int tok = slot_idx / TOPK;
  const int e = p.ids[slot_idx];
  if ((unsigned)e >= (unsigned)E) return;

  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int col0 = blockIdx.x * 16 + wave * 4;

  const auto rx = rsrc(p.x + (size_t)tok * H);
  v4i raw0[4], raw1[4];
#pragma unroll
  for (int j = 0; j < 4; j++) raw0[j] = BLD(rx, (lane * 64 + j * 8) * 2, 0);
#pragma unroll
  for (int j = 0; j < 4; j++) raw1[j] = BLD(rx, (lane * 64 + 32 + j * 8) * 2, 0);

  constexpr int W_STR = H / 2;
  constexpr int S_STR = H / 32;
  const auto rw = rsrc(p.w13 + (size_t)e * (size_t)(2 * I) * W_STR);
  const auto rs = rsrc(p.s13 + (size_t)e * (size_t)(2 * I) * S_STR);

  auto load_col = [&](int c, v4i& wg0, v4i& wg1, v4i& wu0, v4i& wu1, uint16_t& sg, uint16_t& su) {
    wg0 = BLD(rw, c * W_STR + lane * 32, 0);
    wg1 = BLD(rw, c * W_STR + lane * 32 + 16, 0);
    wu0 = BLD(rw, (I + c) * W_STR + lane * 32, 0);
    wu1 = BLD(rw, (I + c) * W_STR + lane * 32 + 16, 0);
    sg = (uint16_t)BLD_U16(rs, c * S_STR + lane * 2, 0);
    su = (uint16_t)BLD_U16(rs, (I + c) * S_STR + lane * 2, 0);
  };

  v4i wg0_c, wg1_c, wu0_c, wu1_c;
  uint16_t sg_c, su_c;
  load_col(col0, wg0_c, wg1_c, wu0_c, wu1_c, sg_c, su_c);

  v2h xe0_0[4], xe1_0[4], xo0_0[4], xo1_0[4];
  v2h xe0_1[4], xe1_1[4], xo0_1[4], xo1_1[4];
  const float xsc0 = unpack32_eo_safe(raw0, xe0_0, xe1_0, xo0_0, xo1_0);
  const float xsc1 = unpack32_eo_safe(raw1, xe0_1, xe1_1, xo0_1, xo1_1);

#pragma unroll
  for (int k = 0; k < 4; k++) {
    v4i wg0_n, wg1_n, wu0_n, wu1_n;
    uint16_t sg_n = 0, su_n = 0;
    if (k + 1 < 4) load_col(col0 + k + 1, wg0_n, wg1_n, wu0_n, wu1_n, sg_n, su_n);
    __builtin_amdgcn_sched_barrier(0);

    float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      g0 = dot8_packed_e2m1_fdot2((uint32_t)wg0_c[j], xe0_0[j], xe1_0[j], xo0_0[j], xo1_0[j], g0);
      u0 = dot8_packed_e2m1_fdot2((uint32_t)wu0_c[j], xe0_0[j], xe1_0[j], xo0_0[j], xo1_0[j], u0);
      g1 = dot8_packed_e2m1_fdot2((uint32_t)wg1_c[j], xe0_1[j], xe1_1[j], xo0_1[j], xo1_1[j], g1);
      u1 = dot8_packed_e2m1_fdot2((uint32_t)wu1_c[j], xe0_1[j], xe1_1[j], xo0_1[j], xo1_1[j], u1);
    }
    const float g_part = g0 * (decode_e8m0(sg_c & 0xffu) * xsc0) + g1 * (decode_e8m0(sg_c >> 8) * xsc1);
    const float u_part = u0 * (decode_e8m0(su_c & 0xffu) * xsc0) + u1 * (decode_e8m0(su_c >> 8) * xsc1);

    const float gv = bf2f(f2bf(wave_sum64(g_part)));
    const float uv = bf2f(f2bf(wave_sum64(u_part)));
    if (lane == 0) {
      const float v = gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504089f))) * uv;
      p.inter[(size_t)slot_idx * I + (col0 + k)] = (uint16_t)f2bf(v);
    }
    if (k + 1 < 4) {
      wg0_c = wg0_n; wg1_c = wg1_n; wu0_c = wu0_n; wu1_c = wu1_n;
      sg_c = sg_n; su_c = su_n;
    }
  }
}

constexpr int DOWN_THREADS = I == 512 ? TOPK * 64 : 256;
constexpr int DOWN_COLS = 16;

__global__ void __launch_bounds__(DOWN_THREADS, I == 512 ? 2 : 4) mimo_mxfp4_down_reduce_kernel(Params p) {
  const int tok = blockIdx.y;
  const int tid = threadIdx.x;

  if constexpr (I == 512) {
    // One wave per routing slot. For a single token, expose 256 independent
    // blocks instead of serializing all eight experts in just 64 blocks.
    // Each quarter-wave owns a 32-element scale block per lane, as in gate/up.
    const int slot = tid / 64;
    const int slot_idx = tok * TOPK + slot;
    const int group = (tid & 63) / 16;
    const int lane16 = tid & 15;
    const int tile = blockIdx.x * DOWN_COLS;
    const int e = p.ids[slot_idx];
    __shared__ float partial[TOPK][DOWN_COLS];
    float weighted[4] = {};
    if ((unsigned)e < (unsigned)E) {
      const auto ri = rsrc(p.inter + (size_t)slot_idx * I);
      const auto rw = rsrc(p.w2 + ((size_t)e * H + tile) * (I / 2));
      const auto rs = rsrc(p.s2 + ((size_t)e * H + tile) * (I / 32));
      const float tw = p.tw[slot_idx];
      v4i w[4];
      uint32_t sc[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int h = r * 4 + group;
        w[r] = BLD(rw, h * (I / 2) + lane16 * 16, 0);
        sc[r] = (uint8_t)BLD_U8(rs, h * (I / 32) + lane16, 0);
      }
      v4i raw[4];
#pragma unroll
      for (int j = 0; j < 4; j++) raw[j] = BLD(ri, (lane16 * 32 + j * 8) * 2, 0);
      v2h xe0[4], xe1[4], xo0[4], xo1[4];
      const float xsc = unpack32_eo_safe(raw, xe0, xe1, xo0, xo1);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          a = dot8_packed_e2m1_fdot2((uint32_t)w[r][j], xe0[j], xe1[j], xo0[j], xo1[j], a);
        }
        const float d = a * (decode_e8m0(sc[r]) * xsc);
        weighted[r] = bf2f(f2bf(wave_sum16(d) * tw));
      }
    }
    if (lane16 == 0) {
#pragma unroll
      for (int r = 0; r < 4; r++) partial[slot][r * 4 + group] = weighted[r];
    }
    __syncthreads();
    if (tid < DOWN_COLS) {
      float total = 0.f;
#pragma unroll
      for (int sl = 0; sl < TOPK; sl++) total += partial[sl][tid];
      p.out[(size_t)tok * H + tile + tid] = (uint16_t)f2bf(total);
    }
  } else {
    int e_ids[TOPK];
    float tws[TOPK];
#pragma unroll
    for (int sl = 0; sl < TOPK; sl++) {
      e_ids[sl] = p.ids[tok * TOPK + sl];
      tws[sl] = p.tw[tok * TOPK + sl];
    }
    const int lane32 = tid & 31, grp = tid >> 5;
    const int h0 = blockIdx.x * 16 + grp * 2;
    const int scale_idx = lane32 >> 2;
    const size_t w_row_stride = (size_t)(I / 2);
    const size_t s_row_stride = (size_t)(I / 32);
    const size_t e_w_stride = (size_t)H * w_row_stride;
    const size_t e_s_stride = (size_t)H * s_row_stride;

    auto load_slot = [&](int sl, int i256, v4i& xv, uint32_t wu[2], uint32_t sb[2]) {
      const int e = e_ids[sl];
      if ((unsigned)e < (unsigned)E) {
        const int slot_idx = tok * TOPK + sl;
        xv = *reinterpret_cast<const v4i*>(p.inter + (size_t)slot_idx * I + i256 * 256 + lane32 * 8);
        const size_t ew = (size_t)e * e_w_stride + (size_t)h0 * w_row_stride + i256 * 128 + lane32 * 4;
        const size_t es = (size_t)e * e_s_stride + (size_t)h0 * s_row_stride + i256 * 8 + scale_idx;
        wu[0] = *reinterpret_cast<const uint32_t*>(p.w2 + ew);
        wu[1] = *reinterpret_cast<const uint32_t*>(p.w2 + ew + w_row_stride);
        sb[0] = p.s2[es];
        sb[1] = p.s2[es + s_row_stride];
      }
    };

    float total0 = 0.f, total1 = 0.f;
#pragma unroll 1
    for (int sl = 0; sl < TOPK; sl++) {
      if ((unsigned)e_ids[sl] < (unsigned)E) {
        const float tw = tws[sl];
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
        for (int i256 = 0; i256 < I / 256; i256++) {
          v4i xv_c = {0, 0, 0, 0};
          uint32_t wu_c[2] = {0, 0}, sb_c[2] = {0, 0};
          load_slot(sl, i256, xv_c, wu_c, sb_c);
          acc0 += dot8_packed_e2m1_bf16(wu_c[0], xv_c, 0.f) * decode_e8m0_x4(sb_c[0]);
          acc1 += dot8_packed_e2m1_bf16(wu_c[1], xv_c, 0.f) * decode_e8m0_x4(sb_c[1]);
        }
        total0 += bf2f(f2bf(wave_sum32(acc0) * tw));
        total1 += bf2f(f2bf(wave_sum32(acc1) * tw));
      }
    }
    if (lane32 == 0) {
      p.out[(size_t)tok * H + h0 + 0] = (uint16_t)f2bf(total0);
      p.out[(size_t)tok * H + h0 + 1] = (uint16_t)f2bf(total1);
    }
  }
}

// Kernel 4: 1-WG 256-thread block-16 align emitting exact Triton (sorted_ids, expert_ids, num_padded) for ANY M <= 144 (~2 us!).
__global__ void __launch_bounds__(256, 1) mimo_align_block16_kernel(
    const int* __restrict__ ids,
    int* __restrict__ sorted_ids,
    int* __restrict__ expert_ids,
    int* __restrict__ num_padded,
    int n_slots) {
  const int tid = threadIdx.x;
  __shared__ int cnt[E];
  __shared__ int slot_pos[E];
  cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < n_slots; i += 256) {
    const int e = ids[i];
    if ((unsigned)e < (unsigned)E) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < 64) {
    int c[4], tb[4], loc = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      c[k] = cnt[tid * 4 + k];
      tb[k] = (c[k] + 15) >> 4;
      loc += tb[k];
    }
    int v = loc;
    v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x142, 0xa, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x143, 0xc, 0xf, false);
    int run = v - loc;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = tid * 4 + k;
      slot_pos[e] = run * 16;
      for (int t = 0; t < tb[k]; t++) expert_ids[run + t] = e;
      run += tb[k];
    }
    if (tid == 63) num_padded[0] = v * 16;
  }
  __syncthreads();
  const int total_pad = num_padded[0];
  for (int i = tid; i < total_pad; i += 256) sorted_ids[i] = n_slots;
  __syncthreads();
  for (int i = tid; i < n_slots; i += 256) {
    const int e = ids[i];
    if ((unsigned)e < (unsigned)E) {
      const int pos = atomicAdd(&slot_pos[e], 1);
      sorted_ids[pos] = i;
    }
  }
}

// Kernel 5: Fast deterministic slot-0..7 BF16 combine (2 cols/thread, ~2.8 us vs 11.5 us Triton!).
__global__ void __launch_bounds__(256, 4) mimo_topk_reduce_kernel(
    const uint16_t* __restrict__ down,
    const int* __restrict__ ids,
    uint16_t* __restrict__ out,
    int M) {
  const int tok = blockIdx.y;
  const int h = blockIdx.x * 512 + threadIdx.x * 2;
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int sl = 0; sl < TOPK; sl++) {
    if ((unsigned)ids[tok * TOPK + sl] < (unsigned)E) {
      const uint32_t pair = *reinterpret_cast<const uint32_t*>(down + (size_t)(tok * TOPK + sl) * H + h);
      a0 += bf2f(pair & 0xffffu);
      a1 += bf2f(pair >> 16);
    }
  }
  *reinterpret_cast<uint32_t*>(out + (size_t)tok * H + h) = f2bf(a0) | (f2bf(a1) << 16);
}

}  // namespace mimo_moe

extern "C" int mimo_moe_params_size() { return (int)sizeof(mimo_moe::Params); }

extern "C" int mimo_moe_set_guard(void* record) { return tile_guard::set_record(record); }

extern "C" int mimo_router_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_moe::Params*>(params_ptr);
  if (p.M <= 0 || p.M > mimo_moe::MAX_ROWS) return -1;
  hipStream_t s = (hipStream_t)stream;
  const int nmt = (p.M + 15) / 16;
  hipLaunchKernelGGL(mimo_moe::mimo_router_gemm_kernel, dim3(16 * mimo_moe::RS, nmt), dim3(256), 0, s, p);
  hipLaunchKernelGGL(mimo_moe::mimo_router_topk_reduce_kernel, dim3((p.M + 3) / 4), dim3(256), 0, s, p);
  return (int)hipGetLastError();
}

extern "C" int mimo_router_align_launch(
    const void* params_ptr, void* sorted_ids, void* expert_ids, void* num_padded, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_moe::Params*>(params_ptr);
  if (p.M <= 0 || p.M > mimo_moe::MAX_ROWS) return -1;
  hipStream_t s = (hipStream_t)stream;
  if (p.with_router) {
    const int nmt = (p.M + 15) / 16;
    hipLaunchKernelGGL(mimo_moe::mimo_router_gemm_kernel, dim3(16 * mimo_moe::RS, nmt), dim3(256), 0, s, p);
    hipLaunchKernelGGL(mimo_moe::mimo_router_topk_reduce_kernel, dim3((p.M + 3) / 4), dim3(256), 0, s, p);
  }
  hipLaunchKernelGGL(
      mimo_moe::mimo_align_block16_kernel, dim3(1), dim3(256), 0, s,
      p.ids, reinterpret_cast<int*>(sorted_ids), reinterpret_cast<int*>(expert_ids),
      reinterpret_cast<int*>(num_padded), p.M * mimo_moe::TOPK);
  return (int)hipGetLastError();
}

extern "C" int mimo_topk_reduce_launch(
    const void* down, const void* ids, void* out, int M, void* stream) {
  if (M <= 0 || M > mimo_moe::MAX_ROWS) return -1;
  hipLaunchKernelGGL(
      mimo_moe::mimo_topk_reduce_kernel, dim3(mimo_moe::H / 512, M), dim3(256), 0, (hipStream_t)stream,
      reinterpret_cast<const uint16_t*>(down), reinterpret_cast<const int*>(ids),
      reinterpret_cast<uint16_t*>(out), M);
  return (int)hipGetLastError();
}

extern "C" int mimo_moe_launch(const void* params_ptr, void* stream) {
  const auto& p = *reinterpret_cast<const mimo_moe::Params*>(params_ptr);
  if (p.M <= 0 || p.M > mimo_moe::MAX_ROWS) return -1;
  hipStream_t s = (hipStream_t)stream;
  if (p.with_router) {
    int rc = mimo_router_launch(params_ptr, stream);
    if (rc) return rc;
  }
  hipLaunchKernelGGL(
      mimo_moe::mimo_mxfp4_gate_up_kernel, dim3(mimo_moe::I / 16, p.M * mimo_moe::TOPK), dim3(256), 0, s, p);
  hipLaunchKernelGGL(
      mimo_moe::mimo_mxfp4_down_reduce_kernel, dim3(mimo_moe::H / mimo_moe::DOWN_COLS, p.M),
      dim3(mimo_moe::DOWN_THREADS), 0, s, p);
  return (int)hipGetLastError();
}

namespace mimo_moe {

__global__ void preshuffle_128_kernel(
    const uint8_t* __restrict__ w_in, const uint8_t* __restrict__ s_in,
    uint8_t* __restrict__ w_out, uint8_t* __restrict__ s_out,
    int E_cnt, int N, int K) {
  const int n16 = blockIdx.x;
  const int k128 = blockIdx.y;
  const int e = blockIdx.z;
  const int lane = threadIdx.x;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int row = n16 * 16 + col;
  const uint8_t* src_w = w_in + ((size_t)e * N + row) * (K >> 1) + k128 * 64;
  const uint8_t* src_s = s_in + ((size_t)e * N + row) * (K >> 5) + k128 * 4;
  auto pack4 = [](const uint8_t* p4) -> uint32_t {
    uint8_t nib[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint8_t b = p4[i];
      uint8_t lo = b & 0xfu, hi = b >> 4;
      nib[2 * i] = (lo == 8u) ? 0u : lo;
      nib[2 * i + 1] = (hi == 8u) ? 0u : hi;
    }
    uint32_t out = 0u;
#pragma unroll
    for (int j = 0; j < 4; j++) out |= ((uint32_t)nib[j] | ((uint32_t)nib[j + 4] << 4)) << (j * 8);
    return out;
  };
  const size_t tile_idx = ((size_t)e * (N >> 4) + n16) * (K >> 7) + k128;
  uint32_t* dst_w = reinterpret_cast<uint32_t*>(w_out + tile_idx * 1024 + lane * 16);
#pragma unroll
  for (int b = 0; b < 4; b++) dst_w[b] = pack4(src_w + b * 16 + kg * 4);
  if (kg == 0) {
    uint8_t* dst_s = s_out + tile_idx * 64 + col * 4;
#pragma unroll
    for (int b = 0; b < 4; b++) dst_s[b] = src_s[b];
  }
}

__global__ void __launch_bounds__(128, 8) v12_quant_x_blk128(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ xq, float* __restrict__ xs, int M) {
  const int row = blockIdx.x, ch = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 63, wave = tid >> 6;
  __shared__ float sm[2];
  __shared__ uint8_t qb[128];
  const float v = bf2f(x[(size_t)row * H + ch * 128 + tid]);
  float m = fabsf(v);
  m = fmaxf(m, __shfl_xor(m, 1)); m = fmaxf(m, __shfl_xor(m, 2));
  m = fmaxf(m, __shfl_xor(m, 4)); m = fmaxf(m, __shfl_xor(m, 8));
  m = fmaxf(m, __shfl_xor(m, 16)); m = fmaxf(m, __shfl_xor(m, 32));
  if (lane == 0) sm[wave] = m;
  __syncthreads();
  const float sc = fmaxf(fmaxf(sm[0], sm[1]), 1e-10f) / 240.f;
  qb[tid] = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v / sc, 0.f, 0, false) & 0xff);
  if (tid == 0) xs[(size_t)row * (H / 128) + ch] = sc;
  __syncthreads();
  if (tid < 32) reinterpret_cast<int*>(xq + (size_t)row * H + ch * 128)[tid] = reinterpret_cast<const int*>(qb)[tid];
}

__global__ void __launch_bounds__(256, 4) v12_gate_up_kernel(V12Params p) {
  constexpr int WG_N = 32;
  constexpr int N_N = I / WG_N;
  constexpr int K_SPLIT = 2;
  constexpr int NK128 = H / 128;
  constexpr int K_STEPS = NK128 / K_SPLIT;
  const int nt = p.num_tiles[0] >> 4;  // num_padded / 16 = exact tile count!
  const int pid = blockIdx.x;
  const int total_wgs = nt * N_N;
  if (pid >= total_wgs) return;
  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int tile = sw_pid / N_N;
  const int nb   = sw_pid - tile * N_N;
  const int e = p.expert_ids[tile];
  if ((unsigned)e >= (unsigned)E) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int w_grp = wave >> 1;
  const int k_half = wave & 1;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int n_slots = p.M * TOPK;

  __shared__ int s_slots[16];
  __shared__ int s_toks[16];
  __shared__ float s_xs[16][32];
  if (tid < 16) {
    const int sl = p.sorted_ids[tile * 16 + tid];
    s_slots[tid] = sl;
    s_toks[tid] = (sl < n_slots) ? (sl / TOPK) : -1;
  }
  __syncthreads();
  for (int idx = tid; idx < 16 * 32; idx += 256) {
    const int r = idx >> 5, kb = idx & 31;
    const int tk = s_toks[r];
    s_xs[r][kb] = (tk >= 0) ? __int_as_float(BLD1(rsrc(p.xs), (tk * 32 + kb) * 4, 0)) : 0.f;
  }

  const int tok_c = s_toks[col];
  const bool valid_c = tok_c >= 0;
  const int tok_safe = valid_c ? tok_c : 0;

  const int n16_g = nb * 2 + w_grp;
  const int n16_u = (I / 16) + n16_g;
  const int k128_beg = k_half * K_STEPS;

  constexpr size_t N16_W_BYTES = (size_t)NK128 * 1024;
  constexpr size_t N16_S_BYTES = (size_t)NK128 * 64;
  const size_t e_w_base = (size_t)e * (2 * I / 16) * N16_W_BYTES;
  const size_t e_s_base = (size_t)e * (2 * I / 16) * N16_S_BYTES;

  const auto r_wg = rsrc(p.w13_p + e_w_base + (size_t)n16_g * N16_W_BYTES + (size_t)k128_beg * 1024);
  const auto r_wu = rsrc(p.w13_p + e_w_base + (size_t)n16_u * N16_W_BYTES + (size_t)k128_beg * 1024);
  const auto r_sg = rsrc(p.s13_p + e_s_base + (size_t)n16_g * N16_S_BYTES + (size_t)k128_beg * 64);
  const auto r_su = rsrc(p.s13_p + e_s_base + (size_t)n16_u * N16_S_BYTES + (size_t)k128_beg * 64);
  const auto r_xq = rsrc(p.xq);

  constexpr int PF = 4;
  v4i wg_pf[PF], wu_pf[PF];
  uint32_t sg_pf[PF], su_pf[PF];
  auto issue_w = [&](int s, int j) {
    wg_pf[j] = BLD(r_wg, s * 1024 + lane * 16, 2);
    wu_pf[j] = BLD(r_wu, s * 1024 + lane * 16, 2);
    sg_pf[j] = (uint32_t)BLD1(r_sg, s * 64 + col * 4, 2);
    su_pf[j] = (uint32_t)BLD1(r_su, s * 64 + col * 4, 2);
  };
#pragma unroll
  for (int j = 0; j < PF; j++) issue_w(j, j);
  __syncthreads();

  const int xq_base = tok_safe * H + k128_beg * 128 + kg * 8;
  v4f ag = {0.f, 0.f, 0.f, 0.f};
  v4f au = {0.f, 0.f, 0.f, 0.f};

#pragma clang loop unroll(disable)
  for (int s = 0; s < K_STEPS; s++) {
    const int j = s & (PF - 1);
    long a_b[4];
    if (valid_c) {
#pragma unroll
      for (int b = 0; b < 4; b++) a_b[b] = BLD2_L(r_xq, xq_base + s * 128 + b * 32, 0);
    } else {
#pragma unroll
      for (int b = 0; b < 4; b++) a_b[b] = 0;
    }
    __builtin_amdgcn_sched_barrier(0);
    const v4i wg_c = wg_pf[j], wu_c = wu_pf[j];
    const uint32_t sg_c = sg_pf[j], su_c = su_pf[j];

    v4f pg = {0.f, 0.f, 0.f, 0.f};
    v4f pu = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const float wsg = decode_e8m0((sg_c >> (b * 8)) & 0xffu);
      const float wsu = decode_e8m0((su_c >> (b * 8)) & 0xffu);
      pg += mfma_fp8(a_b[b], decode8_preshuffled((uint32_t)wg_c[b]), (v4f){0.f, 0.f, 0.f, 0.f}) * wsg;
      pu += mfma_fp8(a_b[b], decode8_preshuffled((uint32_t)wu_c[b]), (v4f){0.f, 0.f, 0.f, 0.f}) * wsu;
    }
    const int k128 = k128_beg + s;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const float xs_v = s_xs[kg * 4 + r][k128];
      ag[r] += pg[r] * xs_v;
      au[r] += pu[r] * xs_v;
    }
    if (s + PF < K_STEPS) issue_w(s + PF, j);
  }

  __shared__ float s_g[2][16][16];
  __shared__ float s_u[2][16][16];
  __shared__ float s_act[16][32];
  if (k_half == 1) {
#pragma unroll
    for (int r = 0; r < 4; r++) { s_g[w_grp][kg * 4 + r][col] = ag[r]; s_u[w_grp][kg * 4 + r][col] = au[r]; }
  }
  __syncthreads();
  if (k_half == 0) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int row16 = kg * 4 + r;
      const float gv = bf2f(f2bf(ag[r] + s_g[w_grp][row16][col]));
      const float uv = bf2f(f2bf(au[r] + s_u[w_grp][row16][col]));
      s_act[row16][w_grp * 16 + col] = gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504089f))) * uv;
    }
  }
  __syncthreads();

  const int r_loc = tid >> 5;
  const int c32 = tid & 31;
#pragma unroll
  for (int pass = 0; pass < 2; pass++) {
    const int row16 = pass * 8 + r_loc;
    const int out_slot = s_slots[row16];
    if (out_slot < n_slots) {
      const float v = s_act[row16][c32];
      float am = fabsf(v);
      am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2));
      am = fmaxf(am, __shfl_xor(am, 4)); am = fmaxf(am, __shfl_xor(am, 8));
      am = fmaxf(am, __shfl_xor(am, 16));
      const float sc = fmaxf(am, 1e-10f) / 240.f;
      p.inter_q[(size_t)out_slot * I + nb * 32 + c32] =
          (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v / sc, 0.f, 0, false) & 0xff);
      if (c32 == 0) p.inter_s[(size_t)out_slot * (I / 32) + nb] = sc;
    }
  }
}

__global__ void __launch_bounds__(256, 4) v12_down_kernel(V12Params p) {
  constexpr int WG_N = 128;
  constexpr int N_N = H / WG_N;
  constexpr int NK128 = I / 128;
  const int nt = p.num_tiles[0] >> 4;
  const int pid = blockIdx.x;
  const int total_wgs = nt * N_N;
  if (pid >= total_wgs) return;
  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int tile = sw_pid / N_N;
  const int nb   = sw_pid - tile * N_N;
  const int e = p.expert_ids[tile];
  if ((unsigned)e >= (unsigned)E) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int kg = lane >> 4;
  const int col = lane & 15;
  const int n_slots = p.M * TOPK;

  __shared__ int s_slots[16];
  __shared__ float s_as[16][I / 32];
  if (tid < 16) s_slots[tid] = p.sorted_ids[tile * 16 + tid];
  __syncthreads();
  for (int idx = tid; idx < 16 * (I / 32); idx += 256) {
    const int r = idx / (I / 32), sb = idx % (I / 32);
    const int sl = s_slots[r];
    s_as[r][sb] = (sl < n_slots) ? __int_as_float(BLD1(rsrc(p.inter_s), (sl * (I / 32) + sb) * 4, 0)) : 0.f;
  }

  const int n16_0 = nb * 8 + wave * 2;
  const int n16_1 = n16_0 + 1;
  constexpr size_t N16_W_BYTES = (size_t)NK128 * 1024;
  constexpr size_t N16_S_BYTES = (size_t)NK128 * 64;
  const size_t e_w_base = (size_t)e * (H / 16) * N16_W_BYTES;
  const size_t e_s_base = (size_t)e * (H / 16) * N16_S_BYTES;

  const auto r_w0 = rsrc(p.w2_p + e_w_base + (size_t)n16_0 * N16_W_BYTES);
  const auto r_w1 = rsrc(p.w2_p + e_w_base + (size_t)n16_1 * N16_W_BYTES);
  const auto r_s0 = rsrc(p.s2_p + e_s_base + (size_t)n16_0 * N16_S_BYTES);
  const auto r_s1 = rsrc(p.s2_p + e_s_base + (size_t)n16_1 * N16_S_BYTES);
  const auto r_aq = rsrc(p.inter_q);

  v4i w0_pf[2], w1_pf[2];
  uint32_t s0_pf[2], s1_pf[2];
  auto issue_w = [&](int k128, int j) {
    w0_pf[j] = BLD(r_w0, k128 * 1024 + lane * 16, 2);
    w1_pf[j] = BLD(r_w1, k128 * 1024 + lane * 16, 2);
    s0_pf[j] = (uint32_t)BLD1(r_s0, k128 * 64 + col * 4, 2);
    s1_pf[j] = (uint32_t)BLD1(r_s1, k128 * 64 + col * 4, 2);
  };
  issue_w(0, 0);
  if constexpr (NK128 > 1) issue_w(1, 1);
  __syncthreads();

  const int slot_c = s_slots[col];
  const bool valid_c = slot_c < n_slots;
  const int aq_base = (valid_c ? slot_c : 0) * I + kg * 8;
  v4f acc0 = {0.f, 0.f, 0.f, 0.f};
  v4f acc1 = {0.f, 0.f, 0.f, 0.f};

#pragma clang loop unroll(disable)
  for (int k128 = 0; k128 < NK128; k128++) {
    const int j = k128 & 1;
    long a_b[4];
    if (valid_c) {
#pragma unroll
      for (int b = 0; b < 4; b++) a_b[b] = BLD2_L(r_aq, aq_base + k128 * 128 + b * 32, 0);
    } else {
#pragma unroll
      for (int b = 0; b < 4; b++) a_b[b] = 0;
    }
    __builtin_amdgcn_sched_barrier(0);
    const v4i w0_c = w0_pf[j], w1_c = w1_pf[j];
    const uint32_t sc0 = s0_pf[j], sc1 = s1_pf[j];
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const float ws0 = decode_e8m0((sc0 >> (b * 8)) & 0xffu);
      const float ws1 = decode_e8m0((sc1 >> (b * 8)) & 0xffu);
      const v4f p0 = mfma_fp8(a_b[b], decode8_preshuffled((uint32_t)w0_c[b]), (v4f){0.f, 0.f, 0.f, 0.f}) * ws0;
      const v4f p1 = mfma_fp8(a_b[b], decode8_preshuffled((uint32_t)w1_c[b]), (v4f){0.f, 0.f, 0.f, 0.f}) * ws1;
      const int sb = k128 * 4 + b;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float as_v = s_as[kg * 4 + r][sb];
        acc0[r] += p0[r] * as_v;
        acc1[r] += p1[r] * as_v;
      }
    }
    if (k128 + 2 < NK128) issue_w(k128 + 2, j);
  }

  const int h0 = n16_0 * 16 + col;
  const int h1 = n16_1 * 16 + col;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int sl = s_slots[kg * 4 + r];
    if (sl < n_slots) {
      const float tw = p.tw[sl];
      p.down[(size_t)sl * H + h0] = (uint16_t)f2bf(acc0[r] * tw);
      p.down[(size_t)sl * H + h1] = (uint16_t)f2bf(acc1[r] * tw);
    }
  }
}

// ============================================================================
// V14 Interleaved Preshuffled Deduplicated FP8-MFMA MoE (2 <= M <= 16)
// - w13_p: [E, I/16, H/128, 2(g,u), 64, 16B] uint8 (interleaved gate+up, -0 sanitized)
// - s13_p: [E, I/16, H/128, 2(g,u), 16, 4B] uint8 (UE8M0)
// - w2_p:  [E, H/16, I/128, 64, 16B] uint8 (-0 sanitized)
// - s2_p:  [E, H/16, I/128, 16, 4B] uint8 (UE8M0)
// - Fuses router top-8 + expert grouping in 1 WG; supports zero-launch xq_eo from
//   mimo_xgpu_o_fast16 and fused topk_reduce in next layer's mimo_moear_qkv_fast16.
// ============================================================================
struct V14Params {
  const uint16_t* x;
  const uint16_t* router_w;
  const float* router_bias;
  const int* valid_rows;
  int* ids;
  float* tw;
  float* router_part;
  uint32_t* xq_eo;     // [M, 32, 32] uint32 blk128 FP8-eo
  float* xs_eo;        // [M, 32] fp32
  const uint8_t* w13_p;
  const uint8_t* s13_p;
  const uint8_t* w2_p;
  const uint8_t* s2_p;
  uint32_t* inter_q;   // [M*8, I/128, 32] uint32 blk32 FP8-eo
  float* inter_s;      // [M*8, I/32] fp32
  uint16_t* down;      // [M*8, H] bf16
  uint16_t* out;       // [M, H] bf16
  int* grp_exp;        // [128] int32
  int* grp_cnt;        // [128] int32
  int* grp_slots;      // [128 * 16] int32
  int* num_grps;       // [1] int32
  uint32_t* router_done_flag;  // [257 * 32] uint32 (0-init once)
  int M;
  int with_router;
  int xq_ready;
  int skip_topk_reduce;
  int router_ready;
  int router_packed;
  int ep_start;
  int ep_end;
};

__device__ __forceinline__ uint32_t v14_sanitize_fp4(uint32_t v) {
  // Zero out -0.0 nibbles (0x8 -> 0x0) so v_perm_b32 LUT decode is exact.
  uint32_t is_neg0 = (v & 0x88888888u) & ~((v << 1) & 0x88888888u) &
                     ~((v << 2) & 0x88888888u) & ~((v << 3) & 0x88888888u);
  return v & ~is_neg0;
}

typedef unsigned int v2u __attribute__((ext_vector_type(2)));

// GPU 0 winner: k256-fused single-DRAM-row ws13_p (4352 B per [e, n16, k256], exact same size as w13+s13!)
__global__ void preshuffle_v14_w13_kernel(
    const uint8_t* __restrict__ w13_in, const uint8_t* __restrict__ s13_in,
    uint8_t* __restrict__ ws13_out, int E_cnt) {
  const int n16 = blockIdx.x, k128 = blockIdx.y, e = blockIdx.z;
  const int lane = threadIdx.x, row = lane & 15, kg = lane >> 4;
  const int k256 = k128 >> 1, sub = k128 & 1;
  const size_t blk_base = ((size_t)e * (I / 16) + n16) * (H / 256) + k256;
  uint8_t* blk_ptr = ws13_out + blk_base * 4352;
#pragma unroll
  for (int gu = 0; gu < 2; gu++) {
    const int n_row = gu * I + n16 * 16 + row;
    const uint8_t* wbase = w13_in + ((size_t)e * (2 * I) + n_row) * (H / 2) + k128 * 64;
    uint32_t* wdst = reinterpret_cast<uint32_t*>(blk_ptr + 256 + (sub * 2 + gu) * 1024 + lane * 16);
#pragma unroll
    for (int kb = 0; kb < 4; kb++) {
      const uint8_t* wsrc = wbase + kb * 16 + kg * 4;
      const uint32_t lo = wsrc[0] | ((uint32_t)wsrc[1] << 8) |
                          ((uint32_t)wsrc[2] << 16) | ((uint32_t)wsrc[3] << 24);
      wdst[kb] = v14_sanitize_fp4(lo);
    }
    if (kg == 0) {
      const uint8_t* ssrc = s13_in + ((size_t)e * (2 * I) + n_row) * (H / 32) + k128 * 4;
      uint8_t* sdst = blk_ptr + (sub * 2 + gu) * 64 + row * 4;
#pragma unroll
      for (int b = 0; b < 4; b++) sdst[b] = ssrc[b];
    }
  }
}

// GPU 2 winner: direct preshuffle into contiguous ws2_p ([E, H/16, NB_I*1024 + NB_I*64], breaks 4096B camping!)
__global__ void preshuffle_v14_w2_kernel(
    const uint8_t* __restrict__ w2_in, const uint8_t* __restrict__ s2_in,
    uint8_t* __restrict__ ws2_out, int E_cnt) {
  constexpr int NB_I = I / 128;
  constexpr size_t TILE_BYTES = (size_t)NB_I * (1024 + 64);
  const int n16 = blockIdx.x, k128 = blockIdx.y, e = blockIdx.z;
  const int lane = threadIdx.x, row = lane & 15, kg = lane >> 4;
  const int n_row = n16 * 16 + row;
  const uint8_t* wbase = w2_in + ((size_t)e * H + n_row) * (I / 2) + k128 * 64;
  uint8_t* tile_ptr = ws2_out + ((size_t)e * (H / 16) + n16) * TILE_BYTES;
  uint32_t* wdst = reinterpret_cast<uint32_t*>(tile_ptr + k128 * 1024 + lane * 16);
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const uint8_t* wsrc = wbase + kb * 16 + kg * 4;
    const uint32_t lo = wsrc[0] | ((uint32_t)wsrc[1] << 8) |
                        ((uint32_t)wsrc[2] << 16) | ((uint32_t)wsrc[3] << 24);
    wdst[kb] = v14_sanitize_fp4(lo);
  }
  if (kg == 0) {
    const uint8_t* ssrc = s2_in + ((size_t)e * H + n_row) * (I / 32) + k128 * 4;
    uint8_t* sdst = tile_ptr + NB_I * 1024 + (k128 * 16 + row) * 4;
#pragma unroll
    for (int b = 0; b < 4; b++) sdst[b] = ssrc[b];
  }
}

// GPU 3 winner: BF16 router weight preshuffler + 1-Kernel Fused Consumer-WG Router + DPP Top-8 + 4-Wave Grouping
__global__ void preshuffle_router_w_bf16_kernel(
    const uint16_t* __restrict__ w_in, uint16_t* __restrict__ w_out) {
  const int nt = blockIdx.x, k32 = blockIdx.y, lane = threadIdx.x;
  const int expert = nt * 16 + (lane & 15);
  const int k = k32 * 32 + (lane >> 4) * 8;
  *reinterpret_cast<v4i*>(w_out + (((size_t)nt * (H / 32) + k32) * 64 + lane) * 8) =
      *reinterpret_cast<const v4i*>(w_in + (size_t)expert * H + k);
}

__device__ __forceinline__ uint32_t v15_load_llc(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("global_load_dword %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)" : "=v"(val) : "v"(ptr) : "memory");
  return val;
}
__device__ __forceinline__ void v15_store_llc(uint32_t* ptr, uint32_t val) {
  asm volatile("global_store_dword %0, %1, off sc0 sc1" :: "v"(ptr), "v"(val) : "memory");
}
__device__ __forceinline__ void v15_inc_llc(uint32_t* ptr) {
  uint32_t one = 1u;
  asm volatile("global_atomic_add %0, %1, off sc1" :: "v"(ptr), "v"(one) : "memory");
}
__device__ __forceinline__ void v15_fadd_llc(float* ptr, float val) {
  asm volatile("global_atomic_add_f32 %0, %1, off sc1" :: "v"(ptr), "v"(val) : "memory");
}
__device__ __forceinline__ v4s v15_lo_bf4(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.x, v.y}); }
__device__ __forceinline__ v4s v15_hi_bf4(v4i v) { return __builtin_bit_cast(v4s, (v2i){v.z, v.w}); }
__device__ __forceinline__ v4f v15_mfma_bf16(v4s a, v4s b, v4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ float v15_wave64_max_f32(float v) {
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
__device__ __forceinline__ void v15_exact_branchless_top8(
    float sc0, float sc1, float sc2, float sc3,
    float g0, float g1, float g2, float g3,
    int lane, int& out_id, float& out_sg, float& total) {
  constexpr float NEG_INF = -3.402823466e+38f;
  total = 0.f; out_id = -1; out_sg = 0.f;
#pragma unroll
  for (int slot = 0; slot < TOPK; slot++) {
    float lm = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
    float gm = v15_wave64_max_f32(lm);
    int win = __ffsll(__ballot(lm == gm)) - 1;
    bool e0 = (sc0 == gm);
    bool e1 = (!e0) & (sc1 == gm);
    bool e2 = (!e0) & (!e1) & (sc2 == gm);
    int lk = e0 ? 0 : (e1 ? 1 : (e2 ? 2 : 3));
    float lsg = e0 ? g0 : (e1 ? g1 : (e2 ? g2 : g3));
    int win_k = __builtin_amdgcn_readlane(lk, win);
    float win_sg = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(lsg), win));
    total += win_sg;
    if (lane == slot) {
      out_id = (win << 2) | win_k;
      out_sg = win_sg;
    }
    bool iw = (lane == win);
    sc0 = (iw & e0) ? NEG_INF : sc0;
    sc1 = (iw & e1) ? NEG_INF : sc1;
    sc2 = (iw & e2) ? NEG_INF : sc2;
    sc3 = (iw & (!e0 & !e1 & !e2)) ? NEG_INF : sc3;
  }
}
__device__ __forceinline__ void v15_single_atomic_4w_group(
    const V14Params& p, int tid, int lane,
    uint32_t sm_cnt[256], uint8_t sm_slots[256][16], uint32_t* sm_ng_done) {
  if (tid < 256) {
    const uint32_t c = sm_cnt[tid];
    const unsigned long long bm = __ballot(c > 0);
    const uint32_t wcnt = (uint32_t)__popcll(bm);
    uint32_t woff = 0;
    if (lane == 0) {
      uint32_t prev = atomicAdd(sm_ng_done, (1u << 16) | wcnt);
      woff = prev & 0xffffu;
      if ((prev >> 16) == 3u) p.num_grps[0] = (int)(woff + wcnt);
    }
    woff = __builtin_amdgcn_readfirstlane(woff);
    if (c > 0) {
      const unsigned long long lower = (lane == 0) ? 0ull : (bm & ((1ull << lane) - 1ull));
      const int g = (int)(woff + (uint32_t)__popcll(lower));
      p.grp_exp[g] = tid;
      p.grp_cnt[g] = (int)c;
      p.grp_slots[g * 16 + 0] = (int)sm_slots[tid][0];
      if (c > 1) {
#pragma clang loop vectorize(disable) unroll(disable)
        for (uint32_t i = 1; i < c; i++) p.grp_slots[g * 16 + i] = (int)sm_slots[tid][i];
      }
    }
  }
}

template <bool PACKED>
__global__ void __launch_bounds__(512, 2) v15_router_fused_1cons_bf16(V14Params p) {
  constexpr int RS16 = 16;
  constexpr int EPOCH_IDX = 256 * 32;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;

  __shared__ union {
    float red[8][16][16];
    struct {
      uint32_t cnt[256];
      uint8_t slots[256][16];
      uint32_t ng_done;
    } grp;
  } sm;

  if (blockIdx.x > 0) {
    const int prod_id = blockIdx.x - 1;
    const int split = prod_id & 15, nt = prod_id >> 4, kg = lane >> 4;
    const int row = min(lane & 15, p.M - 1);
    const int expert = nt * 16 + (lane & 15);
    const int k0_32 = split * 8 + wave;
    const int k0 = k0_32 * 32 + kg * 8;
    const auto rx = rsrc(p.x);
    const auto rw = PACKED ? rsrc(p.router_w + ((size_t)nt * 128 + k0_32) * 64 * 8) : rsrc(p.router_w);

    const v4i a = BLD(rx, (row * H + k0) * 2, 0);
    const v4i w = PACKED ? BLD(rw, lane * 16, 2) : BLD(rw, (expert * H + k0) * 2, 0);
    v4f sum = v15_mfma_bf16(v15_lo_bf4(a), v15_lo_bf4(w), (v4f){0.f, 0.f, 0.f, 0.f});
    sum = v15_mfma_bf16(v15_hi_bf4(a), v15_hi_bf4(w), sum);

#pragma unroll
    for (int r = 0; r < 4; r++) sm.red[wave][kg * 4 + r][lane & 15] = sum[r];
    __syncthreads();
    if (tid < p.M * 16) {
      const int outrow = tid >> 4, col = tid & 15;
      const float val = sm.red[0][outrow][col] + sm.red[1][outrow][col] + sm.red[2][outrow][col] + sm.red[3][outrow][col] +
                        sm.red[4][outrow][col] + sm.red[5][outrow][col] + sm.red[6][outrow][col] + sm.red[7][outrow][col];
      v15_fadd_llc(p.router_part + (size_t)outrow * E + nt * 16 + col, val);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid == 0) v15_inc_llc(p.router_done_flag + nt * 32);
    return;
  }

  if (tid < 256) sm.grp.cnt[tid] = 0;
  if (tid == 0) sm.grp.ng_done = 0;
  const int vr = p.valid_rows ? p.valid_rows[0] : p.M;
  const v4f bias4 = *reinterpret_cast<const v4f*>(p.router_bias + lane * 4);
  const auto rp_rsrc = rsrc(p.router_part);
  const uint32_t next_ep = v15_load_llc(p.router_done_flag + EPOCH_IDX) + 1u;
  const uint32_t want = next_ep * (uint32_t)RS16;
  if (tid < 16) {
    while ((int32_t)(v15_load_llc(p.router_done_flag + tid * 32) - want) < 0) {}
  }
  __syncthreads();

  for (int row = wave; row < p.M; row += 8) {
    const bool valid = row < vr;
    const uint32_t off = (uint32_t)(((size_t)row * E + lane * 4) * 4);
    const v4f vals = __builtin_bit_cast(v4f, BLD(rp_rsrc, off, 17));
    __builtin_amdgcn_raw_buffer_store_b128(((v4i){0, 0, 0, 0}), rp_rsrc, off, 0, 17);
    const float g0 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[0] * 1.44269504088896340736f)));
    const float g1 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[1] * 1.44269504088896340736f)));
    const float g2 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[2] * 1.44269504088896340736f)));
    const float g3 = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-(vals[3] * 1.44269504088896340736f)));

    int my_id;
    float my_sg, total;
    v15_exact_branchless_top8(
        g0 + bias4[0], g1 + bias4[1], g2 + bias4[2], g3 + bias4[3],
        g0, g1, g2, g3, lane, my_id, my_sg, total);

    if (lane < TOPK) {
      int out_id = valid ? my_id : -1;
      float out_w = valid ? (my_sg * __builtin_amdgcn_rcpf(total + 1e-20f)) : 0.f;
      apply_ep_filter(out_id, out_w, p.ep_start, p.ep_end);
      const int sidx = row * TOPK + lane;
      p.ids[sidx] = out_id;
      p.tw[sidx] = out_w;
      if ((unsigned)out_id < 256u) {
        const uint32_t pos = atomicAdd(&sm.grp.cnt[out_id], 1u);
        sm.grp.slots[out_id][pos] = (uint8_t)sidx;
      }
    }
  }
  __syncthreads();
  if (tid == 0) v15_store_llc(p.router_done_flag + EPOCH_IDX, next_ep);
  v15_single_atomic_4w_group(p, tid, lane, sm.grp.cnt, sm.grp.slots, &sm.grp.ng_done);
}

// O(1) 1-WG (512 threads = 8 waves = 1 row/wave for M<=8): fuses router top-8 reduction AND LDS bucket grouping!
__global__ void __launch_bounds__(512, 2) v14_router_topk_group_kernel(V14Params p) {
  __shared__ int sm_cnt[256];
  __shared__ uint8_t sm_slots[256][16];
  __shared__ int sm_ng;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int vr = p.valid_rows ? p.valid_rows[0] : p.M;
  const float* bias = p.router_bias;
  if (tid < 256) sm_cnt[tid] = 0;
  if (tid == 0) sm_ng = 0;
  __syncthreads();

  for (int row = wave; row < p.M; row += 8) {
    const bool valid = row < vr;
    float vals[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = lane * 4 + k;
      float s = 0.f;
#pragma unroll
      for (int sp = 0; sp < RS; sp++) s += p.router_part[((size_t)sp * p.M + row) * E + e];
      vals[k] = s;
    }
    float sg[4];
    unsigned long long key[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = lane * 4 + k;
      const float ep = __builtin_amdgcn_rcpf(1.f + exp2f(-(vals[k] * 1.44269504088896340736f)));
      sg[k] = ep;
      const float sc = ep + bias[e];
      const uint32_t su = __float_as_uint(sc);
      const uint32_t ord = (su & 0x80000000u) ? ~su : (su ^ 0x80000000u);
      key[k] = ((unsigned long long)ord << 32) | (unsigned long long)(255 - e);
    }
    float total = 0.f, mine = 0.f;
    int my_id = -1;
#pragma unroll
    for (int slot = 0; slot < TOPK; slot++) {
      unsigned long long best = key[0];
#pragma unroll
      for (int k = 1; k < 4; k++) best = key[k] > best ? key[k] : best;
      best = router_max64(best);
      const int picked = 255 - (int)(best & 255u);
      float s_pick = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        if (lane * 4 + k == picked) {
          s_pick = sg[k];
          key[k] = 0ull;
        }
      }
      const float w = __shfl(s_pick, picked >> 2);
      total += w;
      if (lane == slot) {
        my_id = picked;
        mine = w;
      }
    }
    if (lane < TOPK) {
      int out_id = valid ? my_id : -1;
      float out_w = valid ? (mine / (total + 1e-20f)) : 0.f;
      apply_ep_filter(out_id, out_w, p.ep_start, p.ep_end);
      const int sidx = row * TOPK + lane;
      p.ids[sidx] = out_id;
      p.tw[sidx] = out_w;
      if ((unsigned)out_id < 256u) {
        const int pos = atomicAdd(&sm_cnt[out_id], 1);
        sm_slots[out_id][pos] = (uint8_t)sidx;
      }
    }
  }
  __syncthreads();
  if (tid < 256) {
    const int c = sm_cnt[tid];
    if (c > 0) {
      const int g = atomicAdd(&sm_ng, 1);
      p.grp_exp[g] = tid;
      p.grp_cnt[g] = c;
      for (int i = 0; i < c; i++) p.grp_slots[g * 16 + i] = (int)sm_slots[tid][i];
    }
  }
  __syncthreads();
  if (tid == 0) p.num_grps[0] = sm_ng;
}

// O(1) standalone grouping kernel when precomputed ids/tw are supplied (with_router == 0).
__global__ void __launch_bounds__(256, 4) v14_build_groups_kernel(V14Params p) {
  __shared__ int sm_cnt[256];
  __shared__ uint8_t sm_slots[256][16];
  __shared__ int sm_ng;
  const int tid = threadIdx.x;
  const int n_slots = p.M * TOPK;
  sm_cnt[tid] = 0;
  if (tid == 0) sm_ng = 0;
  __syncthreads();
  if (tid < n_slots) {
    const int e = p.ids[tid];
    if ((unsigned)e < 256u) {
      const int pos = atomicAdd(&sm_cnt[e], 1);
      sm_slots[e][pos] = (uint8_t)tid;
    }
  }
  __syncthreads();
  const int c = sm_cnt[tid];
  if (c > 0) {
    const int g = atomicAdd(&sm_ng, 1);
    p.grp_exp[g] = tid;
    p.grp_cnt[g] = c;
    for (int i = 0; i < c; i++) p.grp_slots[g * 16 + i] = (int)sm_slots[tid][i];
  }
  __syncthreads();
  if (tid == 0) p.num_grps[0] = sm_ng;
}

// Standalone blk128 FP8-eo input quantizer (skipped when mimo_xgpu_o_fast16 already wrote xq_eo/xs_eo).
__global__ void __launch_bounds__(64, 8) v14_quant_x_eo_kernel(
    const uint16_t* __restrict__ x, uint32_t* __restrict__ xq_eo, float* __restrict__ xs_eo) {
  const int m = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
  const int kb = lane >> 4, kg = (lane >> 2) & 3, r = lane & 3;
  const int col = b * 128 + kb * 32 + kg * 8 + r * 2;
  const uint32_t pk = *reinterpret_cast<const uint32_t*>(x + (size_t)m * H + col);
  const float fe = bf2f(pk & 0xffffu), fo = bf2f(pk >> 16);
  float am = fmaxf(fabsf(fe), fabsf(fo));
  am = fmaxf(am, __shfl_xor(am, 1));
  am = fmaxf(am, __shfl_xor(am, 2));
  am = fmaxf(am, __shfl_xor(am, 4));
  am = fmaxf(am, __shfl_xor(am, 8));
  am = fmaxf(am, __shfl_xor(am, 16));
  am = fmaxf(am, __shfl_xor(am, 32));
  const float sc = fmaxf(am, 1e-10f) / 240.f;
  const float inv = 1.f / sc;
  if (lane == 0) xs_eo[(size_t)m * (H / 128) + b] = sc;
  const uint32_t pe = __builtin_amdgcn_cvt_pk_fp8_f32(fe * inv, 0.f, 0, false) & 0xffu;
  const uint32_t po = __builtin_amdgcn_cvt_pk_fp8_f32(fo * inv, 0.f, 0, false) & 0xffu;
  const uint32_t e0 = __shfl_xor(pe, 0) | (__shfl_xor(pe, 1) << 8) |
                      (__shfl_xor(pe, 2) << 16) | (__shfl_xor(pe, 3) << 24);
  const uint32_t o0 = __shfl_xor(po, 0) | (__shfl_xor(po, 1) << 8) |
                      (__shfl_xor(po, 2) << 16) | (__shfl_xor(po, 3) << 24);
  if (r == 0) {
    const size_t dst = ((size_t)m * (H / 128) + b) * 32 + (kg * 4 + kb) * 2;
    xq_eo[dst] = e0;
    xq_eo[dst + 1] = o0;
  }
}

__device__ __forceinline__ long v14_pack64(int a, int b) {
  return __builtin_bit_cast(long, (v2i){a, b});
}
__device__ __forceinline__ float v14_e8m0_fast(uint32_t packed, int kb) {
  return __uint_as_float(((packed >> (kb * 8)) & 0xffu) << 23);
}

__device__ __forceinline__ float v15_e8m0_kb0(uint32_t packed) {
  return fabsf(__uint_as_float(packed << 23));
}
__device__ __forceinline__ float v15_dpp_max32(float v) {
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x0b1, 0xf, 0xf, true)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x04e, 0xf, 0xf, true)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x101f)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x201f)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x401f)));
  return v;
}
__device__ __forceinline__ uint32_t v15_pack4_fp8_swizzle(uint32_t q8) {
  const uint32_t b2 = __builtin_amdgcn_mov_dpp(q8, 0x04e, 0xf, 0xf, true);
  const uint32_t b02 = q8 | (b2 << 8);
  const uint32_t b46 = __builtin_amdgcn_ds_swizzle(b02, 0x101f);
  return b02 | (b46 << 16);
}
template <int V = 10>
__device__ __forceinline__ void v15_sched_8mfma_valu() {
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
  const long a0 = v14_pack64(a01[0], a01[1]), a1 = v14_pack64(a01[2], a01[3]);
  const long a2 = v14_pack64(a23[0], a23[1]), a3 = v14_pack64(a23[2], a23[3]);
  float cg0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wg[0]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float cu0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wu[0]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float cg1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wg[1]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float cu1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wu[1]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float gb = cg0 * v15_e8m0_kb0(sg);
  float cg2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wg[2]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  float ub = cu0 * v15_e8m0_kb0(su);
  float cu2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wu[2]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  gb += cg1 * v14_e8m0_fast(sg, 1);
  float cg3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wg[3]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  ub += cu1 * v14_e8m0_fast(su, 1);
  float cu3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wu[3]), (v4f){0.f, 0.f, 0.f, 0.f})[0];
  gb += cg2 * v14_e8m0_fast(sg, 2);
  ub += cu2 * v14_e8m0_fast(su, 2);
  gb += cg3 * v14_e8m0_fast(sg, 3);
  ub += cu3 * v14_e8m0_fast(su, 3);
  g_acc0 += gb * xs0;
  u_acc0 += ub * xs0;
  v15_sched_8mfma_valu<10>();
  __builtin_amdgcn_sched_group_barrier(0x0002, 8, 0);
}
__device__ __forceinline__ void v15_step_cnt2(
    const v4i& wg, const v4i& wu, uint32_t sg, uint32_t su,
    const v4i& a01, const v4i& a23, v2f xs01, v2f& g_acc, v2f& u_acc) {
  const long a0 = v14_pack64(a01[0], a01[1]), a1 = v14_pack64(a01[2], a01[3]);
  const long a2 = v14_pack64(a23[0], a23[1]), a3 = v14_pack64(a23[2], a23[3]);
  v4f cg0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wg[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cu0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wu[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cg1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wg[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cu1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wu[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v2f gb = (v2f){cg0[0], cg0[1]} * v15_e8m0_kb0(sg);
  v4f cg2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wg[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  v2f ub = (v2f){cu0[0], cu0[1]} * v15_e8m0_kb0(su);
  v4f cu2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wu[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  gb += (v2f){cg1[0], cg1[1]} * v14_e8m0_fast(sg, 1);
  v4f cg3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wg[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  ub += (v2f){cu1[0], cu1[1]} * v14_e8m0_fast(su, 1);
  v4f cu3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wu[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  gb += (v2f){cg2[0], cg2[1]} * v14_e8m0_fast(sg, 2);
  ub += (v2f){cu2[0], cu2[1]} * v14_e8m0_fast(su, 2);
  gb += (v2f){cg3[0], cg3[1]} * v14_e8m0_fast(sg, 3);
  ub += (v2f){cu3[0], cu3[1]} * v14_e8m0_fast(su, 3);
  g_acc += gb * xs01;
  u_acc += ub * xs01;
  v15_sched_8mfma_valu<10>();
  __builtin_amdgcn_sched_group_barrier(0x0002, 8, 0);
}
__device__ __forceinline__ void v15_step_general(
    const v4i& wg, const v4i& wu, uint32_t sg, uint32_t su,
    const v4i& a01, const v4i& a23, float xsl, int kg, v4f& g_acc, v4f& u_acc) {
  const long a0 = v14_pack64(a01[0], a01[1]), a1 = v14_pack64(a01[2], a01[3]);
  const long a2 = v14_pack64(a23[0], a23[1]), a3 = v14_pack64(a23[2], a23[3]);
  v4f cg0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wg[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cu0 = mfma_fp8(a0, decode8_preshuffled((uint32_t)wu[0]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f cg1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wg[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f gb = cg0 * v15_e8m0_kb0(sg);
  v4f cu1 = mfma_fp8(a1, decode8_preshuffled((uint32_t)wu[1]), (v4f){0.f, 0.f, 0.f, 0.f});
  v4f ub = cu0 * v15_e8m0_kb0(su);
  v4f cg2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wg[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  gb += cg1 * v14_e8m0_fast(sg, 1);
  v4f cu2 = mfma_fp8(a2, decode8_preshuffled((uint32_t)wu[2]), (v4f){0.f, 0.f, 0.f, 0.f});
  ub += cu1 * v14_e8m0_fast(su, 1);
  v4f cg3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wg[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  gb += cg2 * v14_e8m0_fast(sg, 2);
  v4f cu3 = mfma_fp8(a3, decode8_preshuffled((uint32_t)wu[3]), (v4f){0.f, 0.f, 0.f, 0.f});
  ub += cu2 * v14_e8m0_fast(su, 2);
  v4f xs_v;
#pragma unroll
  for (int r = 0; r < 4; r++) xs_v[r] = __shfl(xsl, kg * 4 + r);
  gb += cg3 * v14_e8m0_fast(sg, 3);
  ub += cu3 * v14_e8m0_fast(su, 3);
  g_acc += gb * xs_v;
  u_acc += ub * xs_v;
  v15_sched_8mfma_valu<10>();
  __builtin_amdgcn_sched_group_barrier(0x0100, 4, 0);
  __builtin_amdgcn_sched_group_barrier(0x0002, 12, 0);
}

// GPU 0 winner: Transposed MFMA + 3-tier cnt==1/2/3+ + k256 fused ws13_p (78 VGPRs, 6w/SIMD = 3 WGs/CU, bit-exact!)
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(6, 8)))
v14_gu_fp8_kernel(V14Params p) {
  const int g = blockIdx.y; if (g >= p.num_grps[0]) return;
  const int n32 = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int ks = wave & 3, w = wave >> 2, lane16 = lane & 15, kg = lane >> 4;
  const int e = p.grp_exp[g], cnt = p.grp_cnt[g], n16 = n32 * 2 + w;
  const int tok0 = p.grp_slots[g * 16] >> 3;
  const auto ra = rsrc(p.xq_eo);
  const auto rws = rsrc(p.w13_p + ((size_t)e * (I / 16) + n16) * (H / 256) * 4352);
  const int k256_start = ks * 4, k256_end = k256_start + 4;

  __shared__ float sm_g[4][16][32], sm_u[4][16][32];
  if (w == 0) __builtin_amdgcn_s_setprio(1);

  if (cnt == 1) {
    const float* xs_p0 = p.xs_eo + (size_t)tok0 * (H / 128);
    float g_acc0 = 0.f, u_acc0 = 0.f;
#pragma unroll 1
    for (int k256 = k256_start; k256 < k256_end; k256++) {
      const uint32_t blk = (uint32_t)(k256 * 4352);
      const uint32_t soff = blk + lane16 * 4;
      const uint32_t woff = blk + lane * 16;
      const v4i wg0 = BLD(rws, woff + 256, 2);
      const v4i wu0 = BLD(rws, woff + 1280, 2);
      const uint32_t sg0 = (uint32_t)BLD1(rws, soff, 2);
      const uint32_t su0 = (uint32_t)BLD1(rws, soff + 64, 2);
      const v4i wg1 = BLD(rws, woff + 2304, 2);
      const v4i wu1 = BLD(rws, woff + 3328, 2);
      const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, 2);
      const uint32_t su1 = (uint32_t)BLD1(rws, soff + 192, 2);
      const v4i wgs[2] = {wg0, wg1}, wus[2] = {wu0, wu1};
      const uint32_t sgs[2] = {sg0, sg1}, sus[2] = {su0, su1};
      const int k128 = k256 * 2;
      const float xsa[2] = {xs_p0[k128], xs_p0[k128 + 1]};
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint32_t aoff = (uint32_t)(((tok0 * (H / 128) + k128 + i) * 4 + kg) * 32);
        const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
        v15_step_cnt1(wgs[i], wus[i], sgs[i], sus[i], a01, a23, xsa[i], g_acc0, u_acc0);
      }
    }
    __builtin_amdgcn_s_setprio(0);
    if (kg == 0) { sm_g[ks][0][w * 16 + lane16] = g_acc0; sm_u[ks][0][w * 16 + lane16] = u_acc0; }
  } else if (cnt == 2) {
    const int tok1 = p.grp_slots[g * 16 + 1] >> 3;
    const int my_tok = (lane16 == 1) ? tok1 : tok0;
    const float* xs_p0 = p.xs_eo + (size_t)tok0 * (H / 128);
    const float* xs_p1 = p.xs_eo + (size_t)tok1 * (H / 128);
    v2f g_acc = {0.f, 0.f}, u_acc = {0.f, 0.f};
#pragma unroll 1
    for (int k256 = k256_start; k256 < k256_end; k256++) {
      const uint32_t blk = (uint32_t)(k256 * 4352);
      const uint32_t soff = blk + lane16 * 4;
      const uint32_t woff = blk + lane * 16;
      const v4i wg0 = BLD(rws, woff + 256, 2);
      const v4i wu0 = BLD(rws, woff + 1280, 2);
      const uint32_t sg0 = (uint32_t)BLD1(rws, soff, 2);
      const uint32_t su0 = (uint32_t)BLD1(rws, soff + 64, 2);
      const v4i wg1 = BLD(rws, woff + 2304, 2);
      const v4i wu1 = BLD(rws, woff + 3328, 2);
      const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, 2);
      const uint32_t su1 = (uint32_t)BLD1(rws, soff + 192, 2);
      const v4i wgs[2] = {wg0, wg1}, wus[2] = {wu0, wu1};
      const uint32_t sgs[2] = {sg0, sg1}, sus[2] = {su0, su1};
      const int k128 = k256 * 2;
      const v2f xsa[2] = {{xs_p0[k128], xs_p1[k128]}, {xs_p0[k128 + 1], xs_p1[k128 + 1]}};
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint32_t aoff = (uint32_t)(((my_tok * (H / 128) + k128 + i) * 4 + kg) * 32);
        const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
        v15_step_cnt2(wgs[i], wus[i], sgs[i], sus[i], a01, a23, xsa[i], g_acc, u_acc);
      }
    }
    __builtin_amdgcn_s_setprio(0);
    if (kg == 0) {
      const int c0 = w * 16 + lane16;
      sm_g[ks][0][c0] = g_acc[0]; sm_u[ks][0][c0] = u_acc[0];
      sm_g[ks][1][c0] = g_acc[1]; sm_u[ks][1][c0] = u_acc[1];
    }
  } else {
    const int my_tok = (lane16 < cnt) ? (p.grp_slots[g * 16 + lane16] >> 3) : tok0;
    const auto rxs = rsrc(p.xs_eo);
    v4f g_acc = {0.f, 0.f, 0.f, 0.f}, u_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int k256 = k256_start; k256 < k256_end; k256++) {
      const uint32_t blk = (uint32_t)(k256 * 4352);
      const uint32_t soff = blk + lane16 * 4;
      const uint32_t woff = blk + lane * 16;
      const v4i wg0 = BLD(rws, woff + 256, 2);
      const v4i wu0 = BLD(rws, woff + 1280, 2);
      const uint32_t sg0 = (uint32_t)BLD1(rws, soff, 2);
      const uint32_t su0 = (uint32_t)BLD1(rws, soff + 64, 2);
      const v4i wg1 = BLD(rws, woff + 2304, 2);
      const v4i wu1 = BLD(rws, woff + 3328, 2);
      const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, 2);
      const uint32_t su1 = (uint32_t)BLD1(rws, soff + 192, 2);
      const int k128 = k256 * 2;
      const v4i wgs[2] = {wg0, wg1}, wus[2] = {wu0, wu1};
      const uint32_t sgs[2] = {sg0, sg1}, sus[2] = {su0, su1};
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint32_t aoff = (uint32_t)(((my_tok * (H / 128) + k128 + i) * 4 + kg) * 32);
        const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
        const float xsl = __uint_as_float(BLD1(rxs, (my_tok * (H / 128) + k128 + i) * 4, 0));
        v15_step_general(wgs[i], wus[i], sgs[i], sus[i], a01, a23, xsl, kg, g_acc, u_acc);
      }
    }
    __builtin_amdgcn_s_setprio(0);
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int tok = kg * 4 + r;
      if (tok < cnt) {
        const int col_sw = (w * 16 + lane16) ^ ((tok & 4) << 2);
        sm_g[ks][tok][col_sw] = g_acc[r];
        sm_u[ks][tok][col_sw] = u_acc[r];
      }
    }
  }
  __syncthreads();
  const int tok = tid >> 5, col32 = tid & 31;
  if (tok < cnt) {
    const int col_sw = col32 ^ ((tok & 4) << 2);
    const float gv = sm_g[0][tok][col_sw] + sm_g[1][tok][col_sw] + sm_g[2][tok][col_sw] + sm_g[3][tok][col_sw];
    const float uv = sm_u[0][tok][col_sw] + sm_u[1][tok][col_sw] + sm_u[2][tok][col_sw] + sm_u[3][tok][col_sw];
    const float act = bf2f(f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv));
    const float am = v15_dpp_max32(fabsf(act));
    const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
    const int slot = p.grp_slots[g * 16 + tok];
    if (col32 == 0) p.inter_s[(size_t)slot * (I / 32) + n32] = sc;
    const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
    const uint32_t pk4 = v15_pack4_fp8_swizzle(q8);
    const int kg_i = col32 >> 3, r8 = col32 & 7;
    if (r8 < 2) p.inter_q[((size_t)slot * (I / 128) + (n32 >> 2)) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8] = pk4;
  }
}

// GPU 2 winner: 1x coalesced 256B s_all + contiguous ws2_p + 32-bit soff + nt store (bit-exact per-32!)
__global__ void __launch_bounds__(256, 4) v14_dn_fp8_kernel(V14Params p) {
  const int g = blockIdx.y;
  if (g >= p.num_grps[0]) return;
  const int n64 = blockIdx.x;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int lane16 = lane & 15, kg = lane >> 4;
  const int e = p.grp_exp[g], cnt = p.grp_cnt[g];
  const int n16 = n64 * 4 + wave;
  const int my_slot = (lane16 < cnt) ? p.grp_slots[g * 16 + lane16] : -1;
  const int safe_slot = (my_slot >= 0) ? my_slot : 0;

  constexpr int NB_I = I / 128;
  constexpr uint32_t TILE_BYTES = (uint32_t)(NB_I * (1024 + 64));
  const auto ra = rsrc(p.inter_q);
  const auto ris = rsrc(p.inter_s);
  const uint32_t tile_idx = (uint32_t)__builtin_amdgcn_readfirstlane(e * (H / 16) + n16);
  const uint32_t soff = tile_idx * TILE_BYTES;
  const auto rws = rsrc(p.w2_p);

  uint32_t s_all = 0u;
  if (NB_I == 4 || lane < NB_I * 16) {
    s_all = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024 + lane * 4), soff, 2);
  }
  v4i ws_a[NB_I];
#pragma unroll
  for (int k128 = 0; k128 < NB_I; k128++) {
    ws_a[k128] = __builtin_amdgcn_raw_buffer_load_b128(rws, (uint32_t)(k128 * 1024 + lane * 16), soff, 2);
  }

  v4f acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k128 = 0; k128 < NB_I; k128++) {
    const uint32_t aoff = (uint32_t)(((safe_slot * NB_I + k128) * 4 + kg) * 32);
    const v4i a01 = BLD(ra, aoff, 0);
    const v4i a23 = BLD(ra, aoff + 16, 0);
    const int sbase = k128 * 16 + kg * 4;
    uint32_t su_r[4];
#pragma unroll
    for (int r = 0; r < 4; r++) su_r[r] = __shfl(s_all, sbase + r);
    const v4f c0 = mfma_fp8(decode8_preshuffled((uint32_t)ws_a[k128][0]), v14_pack64(a01[0], a01[1]), (v4f){0.f, 0.f, 0.f, 0.f});
    const v4f c1 = mfma_fp8(decode8_preshuffled((uint32_t)ws_a[k128][1]), v14_pack64(a01[2], a01[3]), (v4f){0.f, 0.f, 0.f, 0.f});
    const v4f c2 = mfma_fp8(decode8_preshuffled((uint32_t)ws_a[k128][2]), v14_pack64(a23[0], a23[1]), (v4f){0.f, 0.f, 0.f, 0.f});
    const v4f c3 = mfma_fp8(decode8_preshuffled((uint32_t)ws_a[k128][3]), v14_pack64(a23[2], a23[3]), (v4f){0.f, 0.f, 0.f, 0.f});
    const v4i isc_v = BLD(ris, (safe_slot * (I / 32) + k128 * 4) * 4, 0);
    const float i0 = __uint_as_float((uint32_t)isc_v[0]);
    const float i1 = __uint_as_float((uint32_t)isc_v[1]);
    const float i2 = __uint_as_float((uint32_t)isc_v[2]);
    const float i3 = __uint_as_float((uint32_t)isc_v[3]);
#pragma unroll
    for (int r = 0; r < 4; r++) {
      acc[r] += c0[r] * (v14_e8m0_fast(su_r[r], 0) * i0);
      acc[r] += c1[r] * (v14_e8m0_fast(su_r[r], 1) * i1);
      acc[r] += c2[r] * (v14_e8m0_fast(su_r[r], 2) * i2);
      acc[r] += c3[r] * (v14_e8m0_fast(su_r[r], 3) * i3);
    }
  }
  if (my_slot >= 0) {
    const float rwgt = p.tw[my_slot];
    const int base_h = n16 * 16 + kg * 4;
    const uint32_t p0 = f2bf(acc[0] * rwgt) | (f2bf(acc[1] * rwgt) << 16);
    const uint32_t p1 = f2bf(acc[2] * rwgt) | (f2bf(acc[3] * rwgt) << 16);
    const auto rdst = rsrc(p.down);
    __builtin_amdgcn_raw_buffer_store_b64((v2u){p0, p1}, rdst, (uint32_t)(((size_t)my_slot * H + base_h) * 2), 0, 2);
  }
}


// ============================================================================
// V16 Pair-n32 Layout & Hybrid Pair-256T GU / DN / Fused GU+DN (0 spills!)
//   - ws13_v16: [E, I/32, H/128, 4352 B]  (2x n16 paired per k128, exact same size as w13+s13)
//   - ws2_v16:  [E, H/32, NB_I128*2*(1024+64)] (2x n16 paired per tile, exact same size as w2+s2)
//   - v16_gu_pair_256t_kernel: 256T (4 waves, stride-4), 1x coalesced s_all, 2x xq_eo reuse,
//     1-barrier epilogue for cnt<=8 (8 KB LDS -> 6w/SIMD = 6 WGs/CU = 1824 concurrent WGs!)
//   - v16_dn_pair_256t_kernel: 256T (4 waves x 2 n16 = 128 cols/WG, 32 WGs/exp), hybrid
//     transposed cnt==1/2 scalar fast paths + non-transposed cnt>=3 zero-LDS path!
//   - v16_fused_gudn_pair_256t: 2-launch split-grid fused GU+DN (used for M>=9 where ng is large,
//     saving -6 to -7 us/L; 3-launch V16 pair GU+DN used for 2<=M<=8 saving -1 to -3.1 us/L!).
// ============================================================================
constexpr int V16_OFF_GU_DONE = 512;   // [512 .. 2559]:  128 * 16 u32 (64B-aligned, self-resetting)
constexpr int V16_OFF_GU_RDY  = 2560;  // [2560 .. 4607]: 128 * 16 u32 (64B-aligned, self-resetting)
constexpr int V16_OFF_DN_DONE = 4608;  // [4608 .. 6655]: 128 * 16 u32 (64B-aligned, self-resetting)

__device__ __forceinline__ uint32_t v16_inc_ret_llc(uint32_t* ptr) {
  uint32_t old_val, one = 1u;
  asm volatile("global_atomic_add %0, %1, %2, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
               : "=v"(old_val) : "v"(ptr), "v"(one) : "memory");
  return old_val;
}
#define V16_BST1(v, r, off, aux) __builtin_amdgcn_raw_buffer_store_b32((v), (r), (off), 0, (aux))
#define V16_RFL(x) __builtin_amdgcn_readfirstlane(x)

template <int V = 8>
__device__ __forceinline__ void v16_sched_16mfma_valu() {
#pragma unroll
  for (int i = 0; i < 16; i++) {
    __builtin_amdgcn_sched_group_barrier(0x0002, V, 0);
    __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
  }
}

__global__ void preshuffle_v16_w13_pair_kernel(
    const uint8_t* __restrict__ w13_in, const uint8_t* __restrict__ s13_in,
    uint8_t* __restrict__ ws13_out, int E_cnt) {
  const int n16 = blockIdx.x, k128 = blockIdx.y, e = blockIdx.z;
  const int lane = threadIdx.x, row = lane & 15, kg = lane >> 4;
  const int n32 = n16 >> 1, sub = n16 & 1;
  const size_t blk_base = ((size_t)e * (I / 32) + n32) * (H / 128) + k128;
  uint8_t* blk_ptr = ws13_out + blk_base * 4352;
#pragma unroll
  for (int gu = 0; gu < 2; gu++) {
    const int n_row = gu * I + n16 * 16 + row;
    const uint8_t* wbase = w13_in + ((size_t)e * (2 * I) + n_row) * (H / 2) + k128 * 64;
    uint32_t* wdst = reinterpret_cast<uint32_t*>(blk_ptr + 256 + (sub * 2 + gu) * 1024 + lane * 16);
#pragma unroll
    for (int kb = 0; kb < 4; kb++) {
      const uint8_t* wsrc = wbase + kb * 16 + kg * 4;
      const uint32_t lo = wsrc[0] | ((uint32_t)wsrc[1] << 8) |
                          ((uint32_t)wsrc[2] << 16) | ((uint32_t)wsrc[3] << 24);
      wdst[kb] = v14_sanitize_fp4(lo);
    }
    if (kg == 0) {
      const uint8_t* ssrc = s13_in + ((size_t)e * (2 * I) + n_row) * (H / 32) + k128 * 4;
      uint8_t* sdst = blk_ptr + (sub * 2 + gu) * 64 + row * 4;
#pragma unroll
      for (int b = 0; b < 4; b++) sdst[b] = ssrc[b];
    }
  }
}

__global__ void preshuffle_v16_w2_pair_kernel(
    const uint8_t* __restrict__ w2_in, const uint8_t* __restrict__ s2_in,
    uint8_t* __restrict__ ws2_out, int E_cnt) {
  constexpr int NB_I = I / 128;
  constexpr size_t PAIR_BYTES = (size_t)NB_I * 2 * (1024 + 64);
  const int n16 = blockIdx.x, k128 = blockIdx.y, e = blockIdx.z;
  const int lane = threadIdx.x, row = lane & 15, kg = lane >> 4;
  const int n32 = n16 >> 1, sub = n16 & 1;
  const int n_row = n16 * 16 + row;
  const uint8_t* wbase = w2_in + ((size_t)e * H + n_row) * (I / 2) + k128 * 64;
  uint8_t* tile_ptr = ws2_out + ((size_t)e * (H / 32) + n32) * PAIR_BYTES;
  uint32_t* wdst = reinterpret_cast<uint32_t*>(tile_ptr + (k128 * 2 + sub) * 1024 + lane * 16);
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const uint8_t* wsrc = wbase + kb * 16 + kg * 4;
    const uint32_t lo = wsrc[0] | ((uint32_t)wsrc[1] << 8) |
                        ((uint32_t)wsrc[2] << 16) | ((uint32_t)wsrc[3] << 24);
    wdst[kb] = v14_sanitize_fp4(lo);
  }
  if (kg == 0) {
    const uint8_t* ssrc = s2_in + ((size_t)e * H + n_row) * (I / 32) + k128 * 4;
    uint8_t* sdst = tile_ptr + NB_I * 2048 + sub * (NB_I * 64) + (k128 * 16 + row) * 4;
#pragma unroll
    for (int b = 0; b < 4; b++) sdst[b] = ssrc[b];
  }
}

template <int INTER_AUX>
__device__ __forceinline__ void v16_gu_pair_256t_body(
    const V14Params& p, int g, int n32, int tid, int wave, int lane, int lane16, int kg,
    float sm_buf[2][4][8][32]) {
  constexpr int NB_H128 = H / 128;
  constexpr int NB_I32  = I / 32;
  constexpr int NB_I128 = I / 128;
  const int ks = wave;
  const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
  const int e = (int)BLD1(r_ge, (uint32_t)(g * 4), INTER_AUX);
  const int cnt = (int)BLD1(r_gc, (uint32_t)(g * 4), INTER_AUX);
  const int slot0 = (int)BLD1(r_gs, (uint32_t)(g * 64), INTER_AUX);
  const int tok0 = slot0 >> 3;
  const auto ra = rsrc(p.xq_eo);
  const auto rws = rsrc(p.w13_p + ((size_t)e * NB_I32 + n32) * NB_H128 * 4352);
  const auto r_iq = rsrc(p.inter_q), r_is = rsrc(p.inter_s);

  if (cnt == 1) {
    const float* xs_p0 = p.xs_eo + (size_t)tok0 * NB_H128;
    float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
#pragma unroll 1
    for (int it = 0; it < (NB_H128 / 4); it++) {
      const int k128 = ks + it * 4;
      const uint32_t blk = (uint32_t)(k128 * 4352), woff = blk + lane * 16;
      const uint32_t s_all = (uint32_t)BLD1(rws, blk + lane * 4, 2);
      const v4i wg0 = BLD(rws, woff + 256, 2), wu0 = BLD(rws, woff + 1280, 2);
      const v4i wg1 = BLD(rws, woff + 2304, 2), wu1 = BLD(rws, woff + 3328, 2);
      const uint32_t aoff = (uint32_t)(((tok0 * NB_H128 + k128) * 4 + kg) * 32);
      const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
      const float xs0 = xs_p0[k128];
      const long ak[4] = {v14_pack64(a01[0], a01[1]), v14_pack64(a01[2], a01[3]),
                          v14_pack64(a23[0], a23[1]), v14_pack64(a23[2], a23[3])};
      {
        const uint32_t sg = (uint32_t)__shfl(s_all, lane16), su = (uint32_t)__shfl(s_all, 16 + lane16);
        float gb = mfma_fp8(ak[0], decode8_preshuffled((uint32_t)wg0[0]), (v4f){0.f,0.f,0.f,0.f})[0] * v15_e8m0_kb0(sg);
        float ub = mfma_fp8(ak[0], decode8_preshuffled((uint32_t)wu0[0]), (v4f){0.f,0.f,0.f,0.f})[0] * v15_e8m0_kb0(su);
        gb += mfma_fp8(ak[1], decode8_preshuffled((uint32_t)wg0[1]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(sg, 1);
        ub += mfma_fp8(ak[1], decode8_preshuffled((uint32_t)wu0[1]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(su, 1);
        gb += mfma_fp8(ak[2], decode8_preshuffled((uint32_t)wg0[2]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(sg, 2);
        ub += mfma_fp8(ak[2], decode8_preshuffled((uint32_t)wu0[2]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(su, 2);
        gb += mfma_fp8(ak[3], decode8_preshuffled((uint32_t)wg0[3]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(sg, 3);
        ub += mfma_fp8(ak[3], decode8_preshuffled((uint32_t)wu0[3]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(su, 3);
        g0 += gb * xs0; u0 += ub * xs0;
      }
      {
        const uint32_t sg = (uint32_t)__shfl(s_all, 32 + lane16), su = (uint32_t)__shfl(s_all, 48 + lane16);
        float gb = mfma_fp8(ak[0], decode8_preshuffled((uint32_t)wg1[0]), (v4f){0.f,0.f,0.f,0.f})[0] * v15_e8m0_kb0(sg);
        float ub = mfma_fp8(ak[0], decode8_preshuffled((uint32_t)wu1[0]), (v4f){0.f,0.f,0.f,0.f})[0] * v15_e8m0_kb0(su);
        gb += mfma_fp8(ak[1], decode8_preshuffled((uint32_t)wg1[1]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(sg, 1);
        ub += mfma_fp8(ak[1], decode8_preshuffled((uint32_t)wu1[1]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(su, 1);
        gb += mfma_fp8(ak[2], decode8_preshuffled((uint32_t)wg1[2]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(sg, 2);
        ub += mfma_fp8(ak[2], decode8_preshuffled((uint32_t)wu1[2]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(su, 2);
        gb += mfma_fp8(ak[3], decode8_preshuffled((uint32_t)wg1[3]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(sg, 3);
        ub += mfma_fp8(ak[3], decode8_preshuffled((uint32_t)wu1[3]), (v4f){0.f,0.f,0.f,0.f})[0] * v14_e8m0_fast(su, 3);
        g1 += gb * xs0; u1 += ub * xs0;
      }
      v16_sched_16mfma_valu<8>();
    }
    if (kg == 0) {
      sm_buf[0][ks][0][lane16] = g0; sm_buf[0][ks][0][16 + lane16] = g1;
      sm_buf[1][ks][0][lane16] = u0; sm_buf[1][ks][0][16 + lane16] = u1;
    }
    __syncthreads();
    if (tid < 32) {
      const float gv = sm_buf[0][0][0][tid] + sm_buf[0][1][0][tid] + sm_buf[0][2][0][tid] + sm_buf[0][3][0][tid];
      const float uv = sm_buf[1][0][0][tid] + sm_buf[1][1][0][tid] + sm_buf[1][2][0][tid] + sm_buf[1][3][0][tid];
      const float act = bf2f(f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv));
      const float am = v15_dpp_max32(fabsf(act));
      const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
      if (tid == 0) V16_BST1(__float_as_uint(sc), r_is, (uint32_t)(((size_t)slot0 * NB_I32 + n32) * 4), INTER_AUX);
      const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
      const uint32_t pk4 = v15_pack4_fp8_swizzle(q8);
      const int kg_i = tid >> 3, r8 = tid & 7;
      if (r8 < 2) V16_BST1(pk4, r_iq, (uint32_t)((((size_t)slot0 * NB_I128 + (n32 >> 2)) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8) * 4), INTER_AUX);
    }
    return;
  }

  // cnt >= 2: general v4f with 1-barrier epilogue for cnt <= 8 and 2-pass for cnt in 9..16
  const int my_tok = (lane16 < cnt) ? ((int)BLD1(r_gs, (uint32_t)((g * 16 + lane16) * 4), INTER_AUX) >> 3) : tok0;
  const auto rxs = rsrc(p.xs_eo);
  v4f g0 = {0.f,0.f,0.f,0.f}, u0 = {0.f,0.f,0.f,0.f};
  v4f g1 = {0.f,0.f,0.f,0.f}, u1 = {0.f,0.f,0.f,0.f};
#pragma unroll 1
  for (int it = 0; it < (NB_H128 / 4); it++) {
    const int k128 = ks + it * 4;
    const uint32_t blk = (uint32_t)(k128 * 4352), woff = blk + lane * 16;
    const uint32_t s_all = (uint32_t)BLD1(rws, blk + lane * 4, 2);
    const v4i wg0 = BLD(rws, woff + 256, 2), wu0 = BLD(rws, woff + 1280, 2);
    const v4i wg1 = BLD(rws, woff + 2304, 2), wu1 = BLD(rws, woff + 3328, 2);
    const uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128) * 4 + kg) * 32);
    const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
    const float xsl = __uint_as_float(BLD1(rxs, (uint32_t)((my_tok * NB_H128 + k128) * 4), 0));
    v4f xsv;
#pragma unroll
    for (int r = 0; r < 4; r++) xsv[r] = __shfl(xsl, kg * 4 + r);
    const long ak[4] = {v14_pack64(a01[0], a01[1]), v14_pack64(a01[2], a01[3]),
                        v14_pack64(a23[0], a23[1]), v14_pack64(a23[2], a23[3])};
    {
      const uint32_t sg = (uint32_t)__shfl(s_all, lane16), su = (uint32_t)__shfl(s_all, 16 + lane16);
      v4f gb = mfma_fp8(ak[0], decode8_preshuffled((uint32_t)wg0[0]), (v4f){0.f,0.f,0.f,0.f}) * v15_e8m0_kb0(sg);
      v4f ub = mfma_fp8(ak[0], decode8_preshuffled((uint32_t)wu0[0]), (v4f){0.f,0.f,0.f,0.f}) * v15_e8m0_kb0(su);
      gb += mfma_fp8(ak[1], decode8_preshuffled((uint32_t)wg0[1]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(sg, 1);
      ub += mfma_fp8(ak[1], decode8_preshuffled((uint32_t)wu0[1]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(su, 1);
      gb += mfma_fp8(ak[2], decode8_preshuffled((uint32_t)wg0[2]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(sg, 2);
      ub += mfma_fp8(ak[2], decode8_preshuffled((uint32_t)wu0[2]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(su, 2);
      gb += mfma_fp8(ak[3], decode8_preshuffled((uint32_t)wg0[3]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(sg, 3);
      ub += mfma_fp8(ak[3], decode8_preshuffled((uint32_t)wu0[3]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(su, 3);
      g0 += gb * xsv; u0 += ub * xsv;
    }
    {
      const uint32_t sg = (uint32_t)__shfl(s_all, 32 + lane16), su = (uint32_t)__shfl(s_all, 48 + lane16);
      v4f gb = mfma_fp8(ak[0], decode8_preshuffled((uint32_t)wg1[0]), (v4f){0.f,0.f,0.f,0.f}) * v15_e8m0_kb0(sg);
      v4f ub = mfma_fp8(ak[0], decode8_preshuffled((uint32_t)wu1[0]), (v4f){0.f,0.f,0.f,0.f}) * v15_e8m0_kb0(su);
      gb += mfma_fp8(ak[1], decode8_preshuffled((uint32_t)wg1[1]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(sg, 1);
      ub += mfma_fp8(ak[1], decode8_preshuffled((uint32_t)wu1[1]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(su, 1);
      gb += mfma_fp8(ak[2], decode8_preshuffled((uint32_t)wg1[2]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(sg, 2);
      ub += mfma_fp8(ak[2], decode8_preshuffled((uint32_t)wu1[2]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(su, 2);
      gb += mfma_fp8(ak[3], decode8_preshuffled((uint32_t)wg1[3]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(sg, 3);
      ub += mfma_fp8(ak[3], decode8_preshuffled((uint32_t)wu1[3]), (v4f){0.f,0.f,0.f,0.f}) * v14_e8m0_fast(su, 3);
      g1 += gb * xsv; u1 += ub * xsv;
    }
    v16_sched_16mfma_valu<8>();
  }
  if (cnt <= 8) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int tok = kg * 4 + r;
      if (tok < cnt) {
        const int c0 = lane16 ^ ((tok & 4) << 2);
        const int c1 = (16 + lane16) ^ ((tok & 4) << 2);
        sm_buf[0][ks][tok][c0] = g0[r]; sm_buf[0][ks][tok][c1] = g1[r];
        sm_buf[1][ks][tok][c0] = u0[r]; sm_buf[1][ks][tok][c1] = u1[r];
      }
    }
    __syncthreads();
    const int tok = tid >> 5, col32 = tid & 31;
    if (tok < cnt) {
      const int csw = col32 ^ ((tok & 4) << 2);
      const float gv = sm_buf[0][0][tok][csw] + sm_buf[0][1][tok][csw] + sm_buf[0][2][tok][csw] + sm_buf[0][3][tok][csw];
      const float uv = sm_buf[1][0][tok][csw] + sm_buf[1][1][tok][csw] + sm_buf[1][2][tok][csw] + sm_buf[1][3][tok][csw];
      const float act = bf2f(f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv));
      const float am = v15_dpp_max32(fabsf(act));
      const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
      const int slot = (int)BLD1(r_gs, (uint32_t)((g * 16 + tok) * 4), INTER_AUX);
      if (col32 == 0) V16_BST1(__float_as_uint(sc), r_is, (uint32_t)(((size_t)slot * NB_I32 + n32) * 4), INTER_AUX);
      const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
      const uint32_t pk4 = v15_pack4_fp8_swizzle(q8);
      const int kg_i = col32 >> 3, r8 = col32 & 7;
      if (r8 < 2) V16_BST1(pk4, r_iq, (uint32_t)((((size_t)slot * NB_I128 + (n32 >> 2)) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8) * 4), INTER_AUX);
    }
    return;
  }
  float (*sm_red)[16][32] = reinterpret_cast<float (*)[16][32]>(sm_buf);
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int tok = kg * 4 + r;
    if (tok < cnt) {
      sm_red[ks][tok][lane16 ^ ((tok & 4) << 2)] = g0[r];
      sm_red[ks][tok][(16 + lane16) ^ ((tok & 4) << 2)] = g1[r];
    }
  }
  __syncthreads();
  const int col32 = tid & 31, t0 = tid >> 5, t1 = t0 + 8;
  float gv0 = 0.f, gv1 = 0.f;
  if (t0 < cnt) { const int csw = col32 ^ ((t0 & 4) << 2); gv0 = sm_red[0][t0][csw] + sm_red[1][t0][csw] + sm_red[2][t0][csw] + sm_red[3][t0][csw]; }
  if (t1 < cnt) { const int csw = col32 ^ ((t1 & 4) << 2); gv1 = sm_red[0][t1][csw] + sm_red[1][t1][csw] + sm_red[2][t1][csw] + sm_red[3][t1][csw]; }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int tok = kg * 4 + r;
    if (tok < cnt) {
      sm_red[ks][tok][lane16 ^ ((tok & 4) << 2)] = u0[r];
      sm_red[ks][tok][(16 + lane16) ^ ((tok & 4) << 2)] = u1[r];
    }
  }
  __syncthreads();
  auto emit = [&](int tok, float gv) {
    const int csw = col32 ^ ((tok & 4) << 2);
    const float uv = sm_red[0][tok][csw] + sm_red[1][tok][csw] + sm_red[2][tok][csw] + sm_red[3][tok][csw];
    const float act = bf2f(f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv));
    const float am = v15_dpp_max32(fabsf(act));
    const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
    const int slot = (int)BLD1(r_gs, (uint32_t)((g * 16 + tok) * 4), INTER_AUX);
    if (col32 == 0) V16_BST1(__float_as_uint(sc), r_is, (uint32_t)(((size_t)slot * NB_I32 + n32) * 4), INTER_AUX);
    const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
    const uint32_t pk4 = v15_pack4_fp8_swizzle(q8);
    const int kg_i = col32 >> 3, r8 = col32 & 7;
    if (r8 < 2) V16_BST1(pk4, r_iq, (uint32_t)((((size_t)slot * NB_I128 + (n32 >> 2)) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8) * 4), INTER_AUX);
  };
  if (t0 < cnt) emit(t0, gv0);
  if (t1 < cnt) emit(t1, gv1);
}

template <int INTER_AUX>
__device__ __forceinline__ void v16_dn_pair_256t_body(
    const V14Params& p, int g, int nb, int wave, int lane, int lane16, int kg) {
  constexpr int NB_I = I / 128;
  constexpr int NB_I32 = I / 32;
  constexpr uint32_t PAIR_BYTES = (uint32_t)(NB_I * 2 * (1024 + 64));
  constexpr uint32_t S0_OFF = (uint32_t)(NB_I * 2048);
  constexpr uint32_t S1_OFF = (uint32_t)(NB_I * 2048 + NB_I * 64);
  const auto r_ge = rsrc(p.grp_exp), r_gc = rsrc(p.grp_cnt), r_gs = rsrc(p.grp_slots);
  const int e = (int)BLD1(r_ge, (uint32_t)(g * 4), INTER_AUX);
  const int cnt = (int)BLD1(r_gc, (uint32_t)(g * 4), INTER_AUX);
  const int n32 = nb * 4 + wave;
  const auto ra = rsrc(p.inter_q), ris = rsrc(p.inter_s), rws = rsrc(p.w2_p), rdst = rsrc(p.down);
  const uint32_t soff = (uint32_t)V16_RFL(e * (H / 32) + n32) * PAIR_BYTES;
  uint32_t s_all0 = 0u, s_all1 = 0u;
  if constexpr (NB_I <= 4) {
    if (NB_I == 4 || lane < NB_I * 16) {
      s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + (uint32_t)(lane * 4), soff, 0);
      s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + (uint32_t)(lane * 4), soff, 0);
    }
  }

  if (cnt == 1) {
    const int slot0 = (int)BLD1(r_gs, (uint32_t)(g * 64), INTER_AUX);
    float accA = 0.f, accB = 0.f;
#pragma unroll 1
    for (int k128 = 0; k128 < NB_I; k128++) {
      if constexpr (NB_I > 4) {
        if ((k128 & 3) == 0) {
          const uint32_t sgrp = (uint32_t)((k128 >> 2) * 64 + lane) * 4u;
          s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + sgrp, soff, 0);
          s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + sgrp, soff, 0);
        }
      }
      const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
      const v4i wa = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase, soff, 2);
      const v4i wb = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase + 1024u, soff, 2);
      const uint32_t aoff = (uint32_t)(((slot0 * NB_I + k128) * 4 + kg) * 32);
      const v4i a01 = BLD(ra, aoff, INTER_AUX), a23 = BLD(ra, aoff + 16, INTER_AUX);
      const v4i is_raw = BLD(ris, (uint32_t)(((size_t)slot0 * NB_I32 + k128 * 4) * 4), INTER_AUX);
      const long ak[4] = {v14_pack64(a01[0], a01[1]), v14_pack64(a01[2], a01[3]),
                          v14_pack64(a23[0], a23[1]), v14_pack64(a23[2], a23[3])};
      const uint32_t sa = (uint32_t)__shfl(s_all0, (k128 & 3) * 16 + lane16);
      const uint32_t sb = (uint32_t)__shfl(s_all1, (k128 & 3) * 16 + lane16);
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        const float isk = __int_as_float(is_raw[kb]);
        accA += mfma_fp8(ak[kb], decode8_preshuffled((uint32_t)wa[kb]), (v4f){0.f,0.f,0.f,0.f})[0] * (((kb == 0) ? v15_e8m0_kb0(sa) : v14_e8m0_fast(sa, kb)) * isk);
        accB += mfma_fp8(ak[kb], decode8_preshuffled((uint32_t)wb[kb]), (v4f){0.f,0.f,0.f,0.f})[0] * (((kb == 0) ? v15_e8m0_kb0(sb) : v14_e8m0_fast(sb, kb)) * isk);
      }
    }
    if (kg == 0) {
      const float rwgt = __uint_as_float(BLD1(rsrc(p.tw), (uint32_t)(slot0 * 4), INTER_AUX));
      const uint32_t ha = f2bf(accA * rwgt), ha_hi = __builtin_amdgcn_mov_dpp(ha, 0x0b1, 0xf, 0xf, true);
      const uint32_t hb = f2bf(accB * rwgt), hb_hi = __builtin_amdgcn_mov_dpp(hb, 0x0b1, 0xf, 0xf, true);
      if ((lane16 & 1) == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(ha | (ha_hi << 16), rdst, (uint32_t)(((size_t)slot0 * H + n32 * 32 + lane16) * 2), 0, 2);
        __builtin_amdgcn_raw_buffer_store_b32(hb | (hb_hi << 16), rdst, (uint32_t)(((size_t)slot0 * H + n32 * 32 + 16 + lane16) * 2), 0, 2);
      }
    }
    return;
  }

  if (cnt == 2) {
    const int sl0 = (int)BLD1(r_gs, (uint32_t)(g * 64), INTER_AUX);
    const int sl1 = (int)BLD1(r_gs, (uint32_t)(g * 64 + 4), INTER_AUX);
    const int a_slot = (lane16 == 1) ? sl1 : sl0;
    float accA0 = 0.f, accA1 = 0.f, accB0 = 0.f, accB1 = 0.f;
#pragma unroll 1
    for (int k128 = 0; k128 < NB_I; k128++) {
      if constexpr (NB_I > 4) {
        if ((k128 & 3) == 0) {
          const uint32_t sgrp = (uint32_t)((k128 >> 2) * 64 + lane) * 4u;
          s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + sgrp, soff, 0);
          s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + sgrp, soff, 0);
        }
      }
      const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
      const v4i wa = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase, soff, 2);
      const v4i wb = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase + 1024u, soff, 2);
      const uint32_t aoff = (uint32_t)(((a_slot * NB_I + k128) * 4 + kg) * 32);
      const v4i a01 = BLD(ra, aoff, INTER_AUX), a23 = BLD(ra, aoff + 16, INTER_AUX);
      const v4i is0 = BLD(ris, (uint32_t)(((size_t)sl0 * NB_I32 + k128 * 4) * 4), INTER_AUX);
      const v4i is1 = BLD(ris, (uint32_t)(((size_t)sl1 * NB_I32 + k128 * 4) * 4), INTER_AUX);
      const long ak[4] = {v14_pack64(a01[0], a01[1]), v14_pack64(a01[2], a01[3]),
                          v14_pack64(a23[0], a23[1]), v14_pack64(a23[2], a23[3])};
      const uint32_t sa = (uint32_t)__shfl(s_all0, (k128 & 3) * 16 + lane16);
      const uint32_t sb = (uint32_t)__shfl(s_all1, (k128 & 3) * 16 + lane16);
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        const v4f ca = mfma_fp8(ak[kb], decode8_preshuffled((uint32_t)wa[kb]), (v4f){0.f,0.f,0.f,0.f});
        const v4f cb = mfma_fp8(ak[kb], decode8_preshuffled((uint32_t)wb[kb]), (v4f){0.f,0.f,0.f,0.f});
        const float fsa = (kb == 0) ? v15_e8m0_kb0(sa) : v14_e8m0_fast(sa, kb);
        const float fsb = (kb == 0) ? v15_e8m0_kb0(sb) : v14_e8m0_fast(sb, kb);
        const float i0 = __int_as_float(is0[kb]), i1 = __int_as_float(is1[kb]);
        accA0 += ca[0] * (fsa * i0); accA1 += ca[1] * (fsa * i1);
        accB0 += cb[0] * (fsb * i0); accB1 += cb[1] * (fsb * i1);
      }
    }
    if (kg == 0) {
      const auto rtw = rsrc(p.tw);
      const float rw0 = __uint_as_float(BLD1(rtw, (uint32_t)(sl0 * 4), INTER_AUX));
      const float rw1 = __uint_as_float(BLD1(rtw, (uint32_t)(sl1 * 4), INTER_AUX));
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
    return;
  }

  // cnt >= 3: non-transposed zero-LDS path
  const int slot0 = (int)BLD1(r_gs, (uint32_t)(g * 64), INTER_AUX);
  const int my_slot = (lane16 < cnt) ? ((lane16 == 0) ? slot0 : (int)BLD1(r_gs, (uint32_t)((g * 16 + lane16) * 4), INTER_AUX)) : -1;
  const int safe_slot = (my_slot >= 0) ? my_slot : slot0;
  v4f acc0 = {0.f,0.f,0.f,0.f}, acc1 = {0.f,0.f,0.f,0.f};
#pragma unroll 1
  for (int k128 = 0; k128 < NB_I; k128++) {
    if constexpr (NB_I > 4) {
      if ((k128 & 3) == 0) {
        const uint32_t sgrp = (uint32_t)((k128 >> 2) * 64 + lane) * 4u;
        s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + sgrp, soff, 0);
        s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + sgrp, soff, 0);
      }
    }
    const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
    const v4i w0 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase, soff, 2);
    const v4i w1 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase + 1024u, soff, 2);
    const uint32_t aoff = (uint32_t)(((safe_slot * NB_I + k128) * 4 + kg) * 32);
    const v4i a01 = BLD(ra, aoff, INTER_AUX), a23 = BLD(ra, aoff + 16, INTER_AUX);
    const v4i isc_v = BLD(ris, (uint32_t)(((size_t)safe_slot * NB_I32 + k128 * 4) * 4), INTER_AUX);
    const long ak[4] = {v14_pack64(a01[0], a01[1]), v14_pack64(a01[2], a01[3]),
                        v14_pack64(a23[0], a23[1]), v14_pack64(a23[2], a23[3])};
    const float i0 = __int_as_float(isc_v[0]), i1 = __int_as_float(isc_v[1]);
    const float i2 = __int_as_float(isc_v[2]), i3 = __int_as_float(isc_v[3]);
    const int sbase = (k128 & 3) * 16 + kg * 4;
    {
      uint32_t su_r[4];
#pragma unroll
      for (int r = 0; r < 4; r++) su_r[r] = (uint32_t)__shfl(s_all0, sbase + r);
      const v4f c0 = mfma_fp8(decode8_preshuffled((uint32_t)w0[0]), ak[0], (v4f){0.f,0.f,0.f,0.f});
      const v4f c1 = mfma_fp8(decode8_preshuffled((uint32_t)w0[1]), ak[1], (v4f){0.f,0.f,0.f,0.f});
      const v4f c2 = mfma_fp8(decode8_preshuffled((uint32_t)w0[2]), ak[2], (v4f){0.f,0.f,0.f,0.f});
      const v4f c3 = mfma_fp8(decode8_preshuffled((uint32_t)w0[3]), ak[3], (v4f){0.f,0.f,0.f,0.f});
#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc0[r] += c0[r] * (v15_e8m0_kb0(su_r[r]) * i0) + c1[r] * (v14_e8m0_fast(su_r[r], 1) * i1)
                 + c2[r] * (v14_e8m0_fast(su_r[r], 2) * i2) + c3[r] * (v14_e8m0_fast(su_r[r], 3) * i3);
      }
    }
    {
      uint32_t su_r[4];
#pragma unroll
      for (int r = 0; r < 4; r++) su_r[r] = (uint32_t)__shfl(s_all1, sbase + r);
      const v4f c0 = mfma_fp8(decode8_preshuffled((uint32_t)w1[0]), ak[0], (v4f){0.f,0.f,0.f,0.f});
      const v4f c1 = mfma_fp8(decode8_preshuffled((uint32_t)w1[1]), ak[1], (v4f){0.f,0.f,0.f,0.f});
      const v4f c2 = mfma_fp8(decode8_preshuffled((uint32_t)w1[2]), ak[2], (v4f){0.f,0.f,0.f,0.f});
      const v4f c3 = mfma_fp8(decode8_preshuffled((uint32_t)w1[3]), ak[3], (v4f){0.f,0.f,0.f,0.f});
#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc1[r] += c0[r] * (v15_e8m0_kb0(su_r[r]) * i0) + c1[r] * (v14_e8m0_fast(su_r[r], 1) * i1)
                 + c2[r] * (v14_e8m0_fast(su_r[r], 2) * i2) + c3[r] * (v14_e8m0_fast(su_r[r], 3) * i3);
      }
    }
  }
  if (my_slot >= 0) {
    const float rwgt = __uint_as_float(BLD1(rsrc(p.tw), (uint32_t)(my_slot * 4), INTER_AUX));
    const uint32_t p00 = f2bf(acc0[0] * rwgt) | (f2bf(acc0[1] * rwgt) << 16);
    const uint32_t p01 = f2bf(acc0[2] * rwgt) | (f2bf(acc0[3] * rwgt) << 16);
    const uint32_t p10 = f2bf(acc1[0] * rwgt) | (f2bf(acc1[1] * rwgt) << 16);
    const uint32_t p11 = f2bf(acc1[2] * rwgt) | (f2bf(acc1[3] * rwgt) << 16);
    __builtin_amdgcn_raw_buffer_store_b64((v2u){p00, p01}, rdst, (uint32_t)(((size_t)my_slot * H + (n32 * 2) * 16 + kg * 4) * 2), 0, 2);
    __builtin_amdgcn_raw_buffer_store_b64((v2u){p10, p11}, rdst, (uint32_t)(((size_t)my_slot * H + (n32 * 2 + 1) * 16 + kg * 4) * 2), 0, 2);
  }
}

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))
__attribute__((amdgpu_waves_per_eu(6, 7)))
v16_gu_pair_256t_kernel(V14Params p) {
  const int g = blockIdx.y; if (g >= p.num_grps[0]) return;
  __shared__ float sm_buf[2][4][8][32];
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  v16_gu_pair_256t_body<0>(p, g, blockIdx.x, tid, wave, lane, lane & 15, lane >> 4, sm_buf);
}

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))
__attribute__((amdgpu_waves_per_eu(6, 8)))
v16_dn_pair_256t_kernel(V14Params p) {
  const int g = blockIdx.y; if (g >= p.num_grps[0]) return;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  v16_dn_pair_256t_body<0>(p, g, blockIdx.x, wave, lane, lane & 15, lane >> 4);
}

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))
__attribute__((amdgpu_waves_per_eu(6, 7)))
v16_fused_gudn_pair_256t(V14Params p, int max_g) {
  constexpr int DN_TILES = H / 128;  // 32
  constexpr int NB_I32 = I / 32;     // 16 (TP4) or 8 (TP8)
  constexpr int INTER_AUX = 16;
  const int ng = p.num_grps[0];
  const int wid = blockIdx.x;
  const int gu_wgs = NB_I32 * max_g;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int lane16 = lane & 15, kg = lane >> 4;
  uint32_t* fl = p.router_done_flag;

  if (wid < gu_wgs) {
    const int g = wid / NB_I32;
    if (g >= ng) return;
    const int n32 = wid - g * NB_I32;
    __shared__ float sm_buf[2][4][8][32];
    v16_gu_pair_256t_body<INTER_AUX>(p, g, n32, tid, wave, lane, lane16, kg, sm_buf);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      uint32_t* dptr = fl + V16_OFF_GU_DONE + g * 16;
      if (v16_inc_ret_llc(dptr) + 1u == (uint32_t)NB_I32) {
        v15_store_llc(dptr, 0u);
        v15_store_llc(fl + V16_OFF_GU_RDY + g * 16, 1u);
      }
    }
    return;
  }

  const int d = wid - gu_wgs;
  const int g = d / DN_TILES;
  if (g >= ng) return;
  const int nb = d - g * DN_TILES;
  if (tid == 0) {
    while (v15_load_llc(fl + V16_OFF_GU_RDY + g * 16) == 0u) {
      __builtin_amdgcn_s_sleep(4);
    }
  }
  __syncthreads();
  v16_dn_pair_256t_body<INTER_AUX>(p, g, nb, wave, lane, lane16, kg);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    uint32_t* dnptr = fl + V16_OFF_DN_DONE + g * 16;
    if (v16_inc_ret_llc(dnptr) + 1u == (uint32_t)DN_TILES) {
      v15_store_llc(dnptr, 0u);
      v15_store_llc(fl + V16_OFF_GU_RDY + g * 16, 0u);
    }
  }
}
#undef V16_BST1
#undef V16_RFL

// ============================================================================
// V17 High-Batch Grouped MXFP4 -> FP8-MFMA MoE (17 <= M <= 8192)
// Reuses exact existing w13_v14 (preshuffle_v14_w13_kernel) and w2_v14
// (either preshuffle_v16_w2_pair_kernel or preshuffle_v14_w2_kernel).
//
// Layouts:
//   w13_p: [E, I/16, H/256, 4352 B]
//          For each [e, n16, k256]:
//            [0..255]:     scales for (sub=0,g), (sub=0,u), (sub=1,g), (sub=1,u) (64B each = 16 rows x 4B)
//            [256..4351]:  weights for (sub=0,g), (sub=0,u), (sub=1,g), (sub=1,u) (1024B each = 64 lanes x 16B)
//   w2_p (v16_pair=1): [E, H/32, NB_I*2*(1024+64)]
//          For each [e, n32]:
//            weights: (k128*2 + sub) * 1024 + lane * 16
//            scales:  NB_I*2048 + sub*(NB_I*64) + (k128*16 + row)*4
//   w2_p (v16_pair=0): [E, H/16, NB_I*(1024+64)]
//          For each [e, n16]:
//            weights: k128 * 1024 + lane * 16
//            scales:  NB_I*1024 + (k128*16 + row)*4
// ============================================================================
struct V17Params {
  const uint16_t* x;            // [M, H] bf16
  const uint16_t* router_w;     // [256, H] bf16 (unpacked)
  const float* router_bias;     // [256] fp32
  const int* valid_rows;        // optional [1] int32
  int* ids;                     // [M, 8] int32
  float* tw;                    // [M, 8] fp32
  float* router_part;           // [RS * M * 256] fp32
  uint32_t* xq_eo;              // [M, H/128, 32] uint32 blk128 FP8-eo
  float* xs_eo;                 // [M, H/128] fp32
  const uint8_t* w13_p;         // w13_v14
  const uint8_t* w2_p;          // w2_v14
  uint32_t* inter_q;            // [M*8, I/128, 32] uint32 blk32 FP8-eo
  float* inter_s;               // [M*8, I/32] fp32
  uint16_t* down;               // [M*8, H] bf16
  uint16_t* out;                // [M, H] bf16
  int* sorted_slots;            // [M*8] int32 (contiguous expert-sorted slot ids)
  int* tile_exp;                // [max_tiles] int32
  int* tile_beg;                // [max_tiles] int32
  int* tile_cnt;                // [max_tiles] int32
  int* exp_cnt;                 // [256] int32
  int* exp_off;                 // [256] int32
  int* num_tiles;               // [1] int32
  int M;
  int with_router;
  int skip_topk_reduce;
  int v16_pair;
  int max_tiles;
  int ep_start;
  int ep_end;
  int atomic_mode; // 0=down+reduce, 1=Option A (BF16 pk atomic -> out), 2=Option B (FP32 atomic -> acc_f32 + cvt), 3=Option C (FP16 pk atomic -> acc_f16 + cvt)
  float* acc_f32;  // [M, H] fp32 (mode 2) or fp16 (mode 3) scratch (zero-initialized, re-zeroed by cvt epilogue)
  int skip_quant_x; // 1 = xq_eo/xs_eo already populated by fused caller (skip v17_quant_x_eo_kernel)
  int force_m_blk;  // Bits 0..7 = 0(auto)/16/32/64; bit 8 (0x100) = NT/MALL-bypass weight loads for m64 Bulk MoE.
  const uint32_t* yield_flag; // Optional [1] system-coherent decode_active flag: NT m64 WGs yield <25us before HBM loads!
};
static_assert(sizeof(V17Params) == 232, "V17Params size mismatch");
constexpr int V17_AW_STREAM = 2;   // nt (L1-resident within WG, streaming L2/HBM for small-M single-tile experts)
constexpr int V17_AW_CACHED = 0;   // L1+L2 cached (for M_BLK=64 where M-waves share L1 and multi-tile experts share L2!)
constexpr int V17_AW = V17_AW_STREAM;

__device__ __forceinline__ int v17_wave64_excl_scan(int v, int& wave_total) {
  int s = v;
  s += __builtin_amdgcn_update_dpp(0, s, 0x111, 0xf, 0xf, false);
  s += __builtin_amdgcn_update_dpp(0, s, 0x112, 0xf, 0xf, false);
  s += __builtin_amdgcn_update_dpp(0, s, 0x114, 0xf, 0xf, false);
  s += __builtin_amdgcn_update_dpp(0, s, 0x118, 0xf, 0xf, false);
  s += __builtin_amdgcn_update_dpp(0, s, 0x142, 0xa, 0xf, false);
  s += __builtin_amdgcn_update_dpp(0, s, 0x143, 0xc, 0xf, false);
  wave_total = __builtin_amdgcn_readlane(s, 63);
  return s - v;
}

// Stage 1: Zero exp_cnt + parallel histogram across M*8 slots (multi-WG for large M).
__global__ void __launch_bounds__(256, 4) v17_sort_hist_kernel(
    const int* __restrict__ ids, int* __restrict__ exp_cnt, int n_slots) {
  const int tid = threadIdx.x;
  __shared__ int sm_cnt[E];
  sm_cnt[tid] = 0;
  __syncthreads();
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + tid; i < n_slots; i += stride) {
    const int e = ids[i];
    if ((unsigned)e < (unsigned)E) atomicAdd(&sm_cnt[e], 1);
  }
  __syncthreads();
  const int c = sm_cnt[tid];
  if (c > 0) atomicAdd(&exp_cnt[tid], c);
}

// Stage 2: 1-WG prefix sum over 256 experts -> exp_off, tile_exp, tile_beg, tile_cnt, num_tiles.
template <int M_BLK>
__global__ void __launch_bounds__(256, 1) v17_sort_scan_tiles_kernel(
    int* __restrict__ exp_cnt,
    int* __restrict__ exp_off,
    int* __restrict__ tile_exp,
    int* __restrict__ tile_beg,
    int* __restrict__ tile_cnt,
    int* __restrict__ num_tiles) {
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int c = exp_cnt[tid];
  const int nt_e = (c + M_BLK - 1) / M_BLK;

  int w_c_tot = 0, w_t_tot = 0;
  const int c_in_w = v17_wave64_excl_scan(c, w_c_tot);
  const int t_in_w = v17_wave64_excl_scan(nt_e, w_t_tot);

  __shared__ int sm_wc[4], sm_wt[4];
  if (lane == 0) {
    sm_wc[wave] = w_c_tot;
    sm_wt[wave] = w_t_tot;
  }
  __syncthreads();

  int c_base = 0, t_base = 0;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    if (w < wave) {
      c_base += sm_wc[w];
      t_base += sm_wt[w];
    }
  }
  const int off = c_base + c_in_w;
  const int tb = t_base + t_in_w;
  exp_off[tid] = off;
  // Reset exp_cnt to 0 so next call doesn't need hipMemsetAsync!
  exp_cnt[tid] = 0;

  for (int t = 0; t < nt_e; t++) {
    const int rem = c - t * M_BLK;
    tile_exp[tb + t] = tid;
    tile_beg[tb + t] = off + t * M_BLK;
    tile_cnt[tb + t] = rem < M_BLK ? rem : M_BLK;
  }
  if (tid == 255) {
    num_tiles[0] = tb + nt_e;
  }
}

// Stage 3: Multi-WG LDS-batched scatter (1 global atomicAdd per WG per expert -> 256x less contention!).
__global__ void __launch_bounds__(256, 4) v17_sort_scatter_kernel(
    const int* __restrict__ ids,
    int* __restrict__ exp_off,
    int* __restrict__ sorted_slots,
    int n_slots) {
  const int tid = threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  __shared__ int sm_cnt[E];
  __shared__ int sm_base[E];
  sm_cnt[tid] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + tid; i < n_slots; i += stride) {
    const int e = ids[i];
    if ((unsigned)e < (unsigned)E) atomicAdd(&sm_cnt[e], 1);
  }
  __syncthreads();
  const int c = sm_cnt[tid];
  sm_base[tid] = (c > 0) ? atomicAdd(&exp_off[tid], c) : 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + tid; i < n_slots; i += stride) {
    const int e = ids[i];
    if ((unsigned)e < (unsigned)E) {
      const int pos = atomicAdd(&sm_base[e], 1);
      sorted_slots[pos] = i;
    }
  }
}

// Fast 1-WG fused sort for M <= 512 (n_slots <= 4096): hist + scan + scatter in 1 launch!
template <int M_BLK>
__global__ void __launch_bounds__(256, 1) v17_sort_1wg_kernel(
    const int* __restrict__ ids,
    int* __restrict__ sorted_slots,
    int* __restrict__ tile_exp,
    int* __restrict__ tile_beg,
    int* __restrict__ tile_cnt,
    int* __restrict__ num_tiles,
    int n_slots) {
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  __shared__ int sm_cnt[E];
  __shared__ int sm_off[E];
  __shared__ int sm_wc[4], sm_wt[4];
  sm_cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < n_slots; i += 256) {
    const int e = ids[i];
    if ((unsigned)e < (unsigned)E) atomicAdd(&sm_cnt[e], 1);
  }
  __syncthreads();
  const int c = sm_cnt[tid];
  const int nt_e = (c + M_BLK - 1) / M_BLK;
  int w_c_tot = 0, w_t_tot = 0;
  const int c_in_w = v17_wave64_excl_scan(c, w_c_tot);
  const int t_in_w = v17_wave64_excl_scan(nt_e, w_t_tot);
  if (lane == 0) {
    sm_wc[wave] = w_c_tot;
    sm_wt[wave] = w_t_tot;
  }
  __syncthreads();
  int c_base = 0, t_base = 0;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    if (w < wave) {
      c_base += sm_wc[w];
      t_base += sm_wt[w];
    }
  }
  const int off = c_base + c_in_w;
  const int tb = t_base + t_in_w;
  sm_off[tid] = off;
  for (int t = 0; t < nt_e; t++) {
    const int rem = c - t * M_BLK;
    tile_exp[tb + t] = tid;
    tile_beg[tb + t] = off + t * M_BLK;
    tile_cnt[tb + t] = rem < M_BLK ? rem : M_BLK;
  }
  if (tid == 255) num_tiles[0] = tb + nt_e;
  __syncthreads();
  for (int i = tid; i < n_slots; i += 256) {
    const int e = ids[i];
    if ((unsigned)e < (unsigned)E) {
      const int pos = atomicAdd(&sm_off[e], 1);
      sorted_slots[pos] = i;
    }
  }
}

// High-throughput blk128 FP8-eo quantizer for large M: 256T (4 waves/WG), 1 WG/row (each wave does 2x4 blk128s),
// issuing BOTH 128-bit streaming NT loads up front to hide HBM latency and saturate memory bandwidth!
__global__ void __launch_bounds__(256, 4) v17_quant_x_eo_kernel(
    const uint16_t* __restrict__ x, uint32_t* __restrict__ xq_eo, float* __restrict__ xs_eo, int M) {
  const int m = blockIdx.x;
  const int wave = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const auto rx  = rsrc(x);
  const auto rxq = rsrc(xq_eo);
  const auto rxs = rsrc(xs_eo);
  const int sub_b = lane >> 4;        // 0..3
  const int l16   = lane & 15;
  const int kb    = l16 >> 2;         // 0..3
  const int kg    = l16 & 3;          // 0..3
  const int b0    = wave * 4 + sub_b;        // 0..15
  const int b1    = b0 + 16;                 // 16..31
  const int col0  = b0 * 128 + kb * 32 + kg * 8;
  const int col1  = b1 * 128 + kb * 32 + kg * 8;
  const v4i pk0 = __builtin_amdgcn_raw_buffer_load_b128(rx, (uint32_t)(((size_t)m * H + col0) * 2), 0, 2);
  const v4i pk1 = __builtin_amdgcn_raw_buffer_load_b128(rx, (uint32_t)(((size_t)m * H + col1) * 2), 0, 2);
  auto quant_blk = [&](int b, v4i pk4) {
    float fe[4], fo[4];
    float am = 0.f;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const uint32_t u = (uint32_t)pk4[r];
      fe[r] = bf2f(u & 0xffffu);
      fo[r] = bf2f(u >> 16);
      am = fmaxf(am, fmaxf(fabsf(fe[r]), fabsf(fo[r])));
    }
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x0b1, 0xf, 0xf, true)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x04e, 0xf, 0xf, true)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(am), 0x101f)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(am), 0x201f)));
    const float sc = fmaxf(am, 1e-10f) / 240.f;
    const float inv = 1.f / sc;
    if (l16 == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(sc), rxs, (uint32_t)(((size_t)m * (H / 128) + b) * 4), 0, 2);
    }
    uint32_t e03 = __builtin_amdgcn_cvt_pk_fp8_f32(fe[0] * inv, fe[1] * inv, 0, false);
    e03 = __builtin_amdgcn_cvt_pk_fp8_f32(fe[2] * inv, fe[3] * inv, e03, true);
    uint32_t o03 = __builtin_amdgcn_cvt_pk_fp8_f32(fo[0] * inv, fo[1] * inv, 0, false);
    o03 = __builtin_amdgcn_cvt_pk_fp8_f32(fo[2] * inv, fo[3] * inv, o03, true);
    const uint32_t dst_off = (uint32_t)((((size_t)m * (H / 128) + b) * 32 + (kg * 4 + kb) * 2) * 4);
    __builtin_amdgcn_raw_buffer_store_b64((v2u){e03, o03}, rxq, dst_off, 0, 2);
  };
  quant_blk(b0, pk0);
  quant_blk(b1, pk1);
}

// High-batch BF16 MFMA Router GEMM (M_BLK=64, N_BLK=64, K_BLK=64, Split-K=KS_R, LDS-staged, 256T):
// K_BLK=64 cuts __syncthreads() in half and uses 128B contiguous global loads!
template <int KS_R>
__global__ void __launch_bounds__(256, 3) v17_router_gemm_m64_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ router_w,
    float* __restrict__ logits,
    int M) {
  const int split = (KS_R > 1) ? (blockIdx.x % KS_R) : 0;
  const int nt64  = (KS_R > 1) ? (blockIdx.x / KS_R) : blockIdx.x;  // 0..3
  const int mt64  = blockIdx.y;  // 0..ceil(M/64)-1
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int m_w = wave >> 1;    // 0..1 (32 rows/wave)
  const int n_w = wave & 1;     // 0..1 (32 cols/wave)
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;

  constexpr int KSTR = 68;
  __shared__ uint16_t sm_a[64][KSTR];
  __shared__ uint16_t sm_b[64][KSTR];

  const int ld_r = tid >> 3;       // 0..31 (2 passes: ld_r and ld_r+32)
  const int ld_c = (tid & 7) * 8;  // 0, 8, 16, ..., 56 (64 bf16 = 128B contiguous!)
  const int g_row0 = min(mt64 * 64 + ld_r, M - 1);
  const int g_row1 = min(mt64 * 64 + ld_r + 32, M - 1);
  const int g_exp0 = nt64 * 64 + ld_r;
  const int g_exp1 = g_exp0 + 32;
  const auto rx = rsrc(x);
  const auto rw = rsrc(router_w);
  constexpr int K_PER_SPLIT = H / KS_R;
  constexpr int STEPS = K_PER_SPLIT / 64;
  const int k_start = split * K_PER_SPLIT;
  const size_t x_base0 = ((size_t)g_row0 * H + k_start + ld_c) * 2;
  const size_t x_base1 = ((size_t)g_row1 * H + k_start + ld_c) * 2;
  const size_t w_base0 = ((size_t)g_exp0 * H + k_start + ld_c) * 2;
  const size_t w_base1 = ((size_t)g_exp1 * H + k_start + ld_c) * 2;

  v4f c00 = {0.f, 0.f, 0.f, 0.f}, c01 = {0.f, 0.f, 0.f, 0.f};
  v4f c10 = {0.f, 0.f, 0.f, 0.f}, c11 = {0.f, 0.f, 0.f, 0.f};

  v4i a0_r = BLD(rx, (uint32_t)x_base0, 0), a1_r = BLD(rx, (uint32_t)x_base1, 0);
  v4i w0_r = BLD(rw, (uint32_t)w_base0, 0), w1_r = BLD(rw, (uint32_t)w_base1, 0);

#pragma clang loop unroll(disable)
  for (int s = 0; s < STEPS; s++) {
    *reinterpret_cast<v4i*>(&sm_a[ld_r][ld_c])      = a0_r;
    *reinterpret_cast<v4i*>(&sm_a[ld_r + 32][ld_c]) = a1_r;
    *reinterpret_cast<v4i*>(&sm_b[ld_r][ld_c])      = w0_r;
    *reinterpret_cast<v4i*>(&sm_b[ld_r + 32][ld_c]) = w1_r;
    __syncthreads();

    if (s + 1 < STEPS) {
      const uint32_t dk = (uint32_t)((s + 1) * 64 * 2);
      a0_r = BLD(rx, (uint32_t)x_base0 + dk, 0);
      a1_r = BLD(rx, (uint32_t)x_base1 + dk, 0);
      w0_r = BLD(rw, (uint32_t)w_base0 + dk, 0);
      w1_r = BLD(rw, (uint32_t)w_base1 + dk, 0);
    }
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const int kc = ks * 32 + kg * 8;
      const v4i la0 = *reinterpret_cast<const v4i*>(&sm_a[m_w * 32 + lane16][kc]);
      const v4i la1 = *reinterpret_cast<const v4i*>(&sm_a[m_w * 32 + 16 + lane16][kc]);
      const v4i lb0 = *reinterpret_cast<const v4i*>(&sm_b[n_w * 32 + lane16][kc]);
      const v4i lb1 = *reinterpret_cast<const v4i*>(&sm_b[n_w * 32 + 16 + lane16][kc]);
      c00 = mfma_bf16(lo_bf4(la0), lo_bf4(lb0), c00);
      c01 = mfma_bf16(lo_bf4(la0), lo_bf4(lb1), c01);
      c10 = mfma_bf16(lo_bf4(la1), lo_bf4(lb0), c10);
      c11 = mfma_bf16(lo_bf4(la1), lo_bf4(lb1), c11);
      c00 = mfma_bf16(hi_bf4(la0), hi_bf4(lb0), c00);
      c01 = mfma_bf16(hi_bf4(la0), hi_bf4(lb1), c01);
      c10 = mfma_bf16(hi_bf4(la1), hi_bf4(lb0), c10);
      c11 = mfma_bf16(hi_bf4(la1), hi_bf4(lb1), c11);
    }
    __syncthreads();
  }

  const int base_r0 = mt64 * 64 + m_w * 32 + kg * 4;
  const int base_r1 = base_r0 + 16;
  const int col0 = nt64 * 64 + n_w * 32 + lane16;
  const int col1 = col0 + 16;
  const size_t sp_off = (size_t)split * M * E;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    if (base_r0 + r < M) {
      logits[sp_off + (size_t)(base_r0 + r) * E + col0] = c00[r];
      logits[sp_off + (size_t)(base_r0 + r) * E + col1] = c01[r];
    }
    if (base_r1 + r < M) {
      logits[sp_off + (size_t)(base_r1 + r) * E + col0] = c10[r];
      logits[sp_off + (size_t)(base_r1 + r) * E + col1] = c11[r];
    }
  }
}


// One wave owns a row for selection. The bias affects ranking, not the
// normalization; include the expert ID in the key for deterministic ties.
template <bool BALLOT_TIES = false>
__device__ __forceinline__ void v17_router_topk_row(
    v4f logits, const float* router_bias, const int* valid_rows,
    int* ids, float* tw, int row, int ep_start, int ep_end) {
  const int lane = threadIdx.x & 63;
  const v4f bias = *reinterpret_cast<const v4f*>(router_bias + lane * 4);
  float sg[4];
  unsigned long long key[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float exponent = (float)(-1.44269504088896340736 * (double)logits[k]);
    sg[k] = __builtin_amdgcn_rcpf(1.f + exp2f(exponent));
    unsigned bits = __float_as_uint(sg[k] + bias[k]);
    if (bits == 0x80000000u) bits = 0;
    const unsigned ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    if constexpr (BALLOT_TIES) key[k] = ordered;
    else key[k] = ((unsigned long long)ordered << 8) | (255u - (unsigned)(lane * 4 + k));
  }
  float total = 0.f, mine = 0.f;
  int myid = -1;
#pragma unroll
  for (int slot = 0; slot < TOPK; slot++) {
    int picked;
    if constexpr (BALLOT_TIES) {
      // Reduce 32-bit ordered scores first. A ballot picks the lowest
      // expert ID on ties without carrying its bits through the reduction.
      const unsigned b = max(max((unsigned)key[0], (unsigned)key[1]),
                             max((unsigned)key[2], (unsigned)key[3]));
      unsigned hi = b;
#define V17_MAX_STEP(ctl, mask) hi = max(hi, (unsigned)__builtin_amdgcn_update_dpp(0, hi, ctl, mask, 15, false))
      V17_MAX_STEP(0x111, 15); V17_MAX_STEP(0x112, 15);
      V17_MAX_STEP(0x114, 15); V17_MAX_STEP(0x118, 15);
      V17_MAX_STEP(0x142, 10); V17_MAX_STEP(0x143, 12);
#undef V17_MAX_STEP
      hi = __builtin_amdgcn_readlane(hi, 63);
      const int owner = __builtin_ctzll(__ballot(b == hi));
      const int local = key[0] == hi ? 0 : key[1] == hi ? 1 : key[2] == hi ? 2 : 3;
      picked = owner * 4 + __shfl(local, owner);
    } else {
      unsigned long long best = key[0];
#pragma unroll
      for (int k = 1; k < 4; ++k) best = key[k] > best ? key[k] : best;
      picked = 255 - (int)(router_max64(best) & 255u);
    }
    float score = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      if (lane * 4 + k == picked) {
        score = sg[k];
        key[k] = 0;
      }
    }
    score = __shfl(score, picked / 4);
    total += score;
    if (lane == slot) {
      myid = picked;
      mine = score;
    }
  }
  if (lane < TOPK) {
    float weight = mine / (total + 1e-20f);
    if (valid_rows && row >= valid_rows[0]) {
      myid = -1;
      weight = 0.f;
    }
    apply_ep_filter(myid, weight, ep_start, ep_end);
    ids[row * TOPK + lane] = myid;
    tw[row * TOPK + lane] = weight;
  }
}

// Each 32-token tile owns all 256 experts. A 64-token tile at M=8192
// would launch only 128 WGs on 304 CUs. Each of the 16 waves owns 16 experts.
constexpr int V17_ROUTER_M = 32;
constexpr int V17_ROUTER_K = 256;
__global__ void __launch_bounds__(1024) v17_router_fused_m64_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ router_w,
    const float* __restrict__ bias, const int* valid_rows, int* ids, float* tw,
    int M, int ep_start, int ep_end) {
  __shared__ union {
    v4i x[2][V17_ROUTER_M][V17_ROUTER_K / 8];
    float logits[V17_ROUTER_M][E];
  } sm;
  __shared__ v4i slab[16][16][8];  // wave-local 16-expert x 64-K transpose
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int lane16 = lane & 15, kg = lane >> 4;
  constexpr int MV = V17_ROUTER_M / 16, KV = V17_ROUTER_K / 8;
  const int base = blockIdx.x * V17_ROUTER_M;
  const auto rx = rsrc(x);
  const auto rw = rsrc(router_w);
  const int row = tid / KV, col = tid % KV;
  const uint32_t xoff = base + row < M ? ((base + row) * H + col * 8) * 2u : 0x80000000u;
  v4i xp, wp[8];
  auto fetch = [&](int step) {
    xp = BLD(rx, xoff + step * V17_ROUTER_K * 2u, 0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int expert = wave * 16 + (j & 1) * 8 + lane / 8;
      const int k = step * V17_ROUTER_K + (j / 2) * 64 + (lane & 7) * 8;
      wp[j] = BLD(rw, (expert * H + k) * 2, 0);
    }
  };
  v4f acc[MV]{};
  fetch(0);
#pragma unroll 2
  for (int s = 0; s < H / V17_ROUTER_K; ++s) {
    sm.x[s & 1][row][col ^ (row & 15)] = xp;
    v4i w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = wp[j];
    if (s + 1 < H / V17_ROUTER_K) fetch(s + 1);
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int r = (lane / 8) + j * 8;
        slab[wave][r][(lane & 7) ^ ((r ^ (r >> 3)) & 7)] = w[2*h + j];
      }
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int c = 4 * half + kg;
        const v4i b = slab[wave][lane16][c ^ ((lane16 ^ (lane16 >> 3)) & 7)];
#pragma unroll
        for (int m = 0; m < MV; ++m) {
          const v4i a = sm.x[s & 1][m * 16 + lane16][(h * 8 + c) ^ lane16];
          acc[m] = mfma_bf16(lo_bf4(a), lo_bf4(b), acc[m]);
          acc[m] = mfma_bf16(hi_bf4(a), hi_bf4(b), acc[m]);
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < MV; ++m) {
#pragma unroll
    for (int r = 0; r < 4; ++r)
      sm.logits[m * 16 + kg * 4 + r][wave * 16 + lane16] = acc[m][r];
  }
  __syncthreads();
#pragma unroll
  for (int i = wave; i < V17_ROUTER_M; i += 16) {
    if (base + i < M)
      v17_router_topk_row(*reinterpret_cast<const v4f*>(&sm.logits[i][lane * 4]),
                          bias, valid_rows, ids, tw, base + i, ep_start, ep_end);
  }
}

__global__ void __launch_bounds__(256, 4) v17_router_topk_1split_kernel(
    const float* logits, const float* bias, const int* valid_rows,
    int* ids, float* tw, int M, int ep_start, int ep_end) {
  const int row = blockIdx.x * 4 + threadIdx.x / 64;
  if (row < M) {
    const v4f scores = *reinterpret_cast<const v4f*>(logits + row * E + (threadIdx.x & 63) * 4);
    v17_router_topk_row(scores, bias, valid_rows, ids, tw, row, ep_start, ep_end);
  }
}

static inline void launch_v17_router(const V17Params& p, hipStream_t stream, bool router_only) {
  // The standalone path uses split-K=4 even at high batch. Preserve its
  // reduction order and throughput when scratch is supplied. In the full
  // MoE path, fusion beats its single-split baseline above the crossover.
  if (!p.router_part || (!router_only && p.M > 4096)) {
    hipLaunchKernelGGL(v17_router_fused_m64_kernel, dim3((p.M + V17_ROUTER_M - 1) / V17_ROUTER_M),
                       dim3(1024), 0, stream, p.x, p.router_w, p.router_bias, p.valid_rows,
                       p.ids, p.tw, p.M, p.ep_start, p.ep_end);
    return;
  }
  const dim3 topk_grid((p.M + 3) / 4);
  const int mtiles = (p.M + 63) / 64;
  if (!router_only && p.M >= 2048) {
    hipLaunchKernelGGL((v17_router_gemm_m64_kernel<1>), dim3(4, mtiles), dim3(256), 0, stream,
                       p.x, p.router_w, p.router_part, p.M);
    hipLaunchKernelGGL(v17_router_topk_1split_kernel, topk_grid, dim3(256), 0, stream,
                       p.router_part, p.router_bias, p.valid_rows, p.ids, p.tw, p.M, p.ep_start, p.ep_end);
    return;
  }
  Params rp{};
  rp.x = p.x;
  rp.router_w = p.router_w;
  rp.router_bias = p.router_bias;
  rp.valid_rows = p.valid_rows;
  rp.ids = p.ids;
  rp.tw = p.tw;
  rp.router_part = p.router_part;
  rp.M = p.M;
  rp.with_router = 1;
  rp.ep_start = p.ep_start;
  rp.ep_end = p.ep_end;
  if (p.M >= (router_only ? 512 : 256)) {
    hipLaunchKernelGGL((v17_router_gemm_m64_kernel<4>), dim3(16, mtiles), dim3(256), 0, stream,
                       p.x, p.router_w, p.router_part, p.M);
  } else {
    hipLaunchKernelGGL(mimo_router_gemm_kernel, dim3(16 * RS, (p.M + 15) / 16), dim3(256), 0, stream, rp);
  }
  hipLaunchKernelGGL(mimo_router_topk_reduce_kernel, topk_grid, dim3(256), 0, stream, rp);
}

// Vectorized 128-bit streaming BF16 top-8 reduce (8 BF16 cols/thread, 2 WGs/token, NT loads + LDS ids).
__global__ void __launch_bounds__(256, 4) v17_topk_reduce_vec_kernel(
    const uint16_t* __restrict__ down,
    const int* __restrict__ ids,
    uint16_t* __restrict__ out,
    int M) {
  const int tok = blockIdx.y;
  const int h = blockIdx.x * 2048 + threadIdx.x * 8;
  __shared__ int sm_ids[TOPK];
  if (threadIdx.x < TOPK) sm_ids[threadIdx.x] = ids[tok * TOPK + threadIdx.x];
  __syncthreads();
  const auto rdn = rsrc(down);
  const auto rout = rsrc(out);
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int sl = 0; sl < TOPK; sl++) {
    if ((unsigned)sm_ids[sl] < (unsigned)E) {
      const v4i v = __builtin_amdgcn_raw_buffer_load_b128(
          rdn, (uint32_t)(((size_t)(tok * TOPK + sl) * H + h) * 2), 0, 2);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint32_t u = (uint32_t)v[k];
        a[2 * k]     += bf2f(u & 0xffffu);
        a[2 * k + 1] += bf2f(u >> 16);
      }
    }
  }
  v4i dst;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    dst[k] = (int)(f2bf(a[2 * k]) | (f2bf(a[2 * k + 1]) << 16));
  }
  __builtin_amdgcn_raw_buffer_store_b128(dst, rout, (uint32_t)(((size_t)tok * H + h) * 2), 0, 2);
}

// High-batch 4-WG/token streaming BF16 top-8 reduce (128T, 8 BF16/thread, all 8 v4i NT loads issued up front -> 5.05 TB/s!).
__global__ void __launch_bounds__(128, 8) v17_topk_reduce_4wg_kernel(
    const uint16_t* __restrict__ down,
    const int* __restrict__ ids,
    uint16_t* __restrict__ out,
    int M) {
  const int tok = blockIdx.y;
  const int h = blockIdx.x * 1024 + threadIdx.x * 8;
  const int* idp = ids + (size_t)tok * TOPK;
  uint32_t mask = 0u;
#pragma unroll
  for (int sl = 0; sl < TOPK; sl++) {
    if ((unsigned)idp[sl] < (unsigned)E) mask |= (1u << sl);
  }
  const auto rdn = rsrc(down);
  const auto rout = rsrc(out);
  const uint32_t base_off = (uint32_t)(((size_t)(tok * TOPK) * H + h) * 2);
  constexpr uint32_t STRIDE = H * 2;
  v4i v[8];
#pragma unroll
  for (int sl = 0; sl < TOPK; sl++) {
    if (mask & (1u << sl)) {
      v[sl] = __builtin_amdgcn_raw_buffer_load_b128(rdn, base_off + (uint32_t)sl * STRIDE, 0, 2);
    } else {
      v[sl] = (v4i){0, 0, 0, 0};
    }
  }
  v2f a[4] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
  for (int sl = 0; sl < TOPK; sl++) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t u = (uint32_t)v[sl][k];
      a[k] += (v2f){bf2f(u & 0xffffu), bf2f(u >> 16)};
    }
  }
  v4i dst;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    uint32_t u0 = __float_as_uint(a[k][0]), u1 = __float_as_uint(a[k][1]);
    u0 += 0x7fffu + ((u0 >> 16) & 1u);
    u1 += 0x7fffu + ((u1 >> 16) & 1u);
    dst[k] = (int)__builtin_amdgcn_perm(u1, u0, 0x07060302u);
  }
  __builtin_amdgcn_raw_buffer_store_b128(dst, rout, (uint32_t)(((size_t)tok * H + h) * 2), 0, 2);
}

// Option B epilogue: read FP32 [M, H] -> write BF16 [M, H] and zero FP32 buffer in one pass!
__global__ void __launch_bounds__(256, 4) v17_f32_to_bf16_zero_kernel(
    float* __restrict__ acc_f32, uint16_t* __restrict__ out, int M) {
  const int tok = blockIdx.x;
  const int h_base = threadIdx.x * 8;
  const auto rf = rsrc(acc_f32);
  const auto ro = rsrc(out);
  const v4i z = {0, 0, 0, 0};
#pragma unroll
  for (int half = 0; half < 2; half++) {
    const int col = h_base + half * 2048;
    const uint32_t foff = (uint32_t)(((size_t)tok * H + col) * 4);
    const v4i v0 = __builtin_amdgcn_raw_buffer_load_b128(rf, foff, 0, 2);
    const v4i v1 = __builtin_amdgcn_raw_buffer_load_b128(rf, foff + 16u, 0, 2);
    __builtin_amdgcn_raw_buffer_store_b128(z, rf, foff, 0, 2);
    __builtin_amdgcn_raw_buffer_store_b128(z, rf, foff + 16u, 0, 2);
    v4i dst;
    dst[0] = (int)(f2bf(__int_as_float(v0[0])) | (f2bf(__int_as_float(v0[1])) << 16));
    dst[1] = (int)(f2bf(__int_as_float(v0[2])) | (f2bf(__int_as_float(v0[3])) << 16));
    dst[2] = (int)(f2bf(__int_as_float(v1[0])) | (f2bf(__int_as_float(v1[1])) << 16));
    dst[3] = (int)(f2bf(__int_as_float(v1[2])) | (f2bf(__int_as_float(v1[3])) << 16));
    const uint32_t boff = (uint32_t)(((size_t)tok * H + col) * 2);
    __builtin_amdgcn_raw_buffer_store_b128(dst, ro, boff, 0, 2);
  }
}

// Option C epilogue: streaming NT read FP16 [M, H] (64 MB) -> write BF16 [M, H] + zero FP16 scratch (~46 us)!
__global__ void __launch_bounds__(256, 4) v17_f16_to_bf16_zero_kernel(
    uint16_t* __restrict__ acc_f16, uint16_t* __restrict__ out, int M) {
  const int tok = blockIdx.x;
  const int h_base = threadIdx.x * 8;
  const auto rf = rsrc(acc_f16);
  const auto ro = rsrc(out);
  const uint32_t off0 = (uint32_t)(((size_t)tok * H + h_base) * 2);
  const uint32_t off1 = off0 + 2048u * 2u;
  const v4i v0 = __builtin_amdgcn_raw_buffer_load_b128(rf, off0, 0, 2);
  const v4i v1 = __builtin_amdgcn_raw_buffer_load_b128(rf, off1, 0, 2);
  v4i d0, d1;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const v2h h0 = __builtin_bit_cast(v2h, (uint32_t)v0[k]);
    const v2h h1 = __builtin_bit_cast(v2h, (uint32_t)v1[k]);
    uint32_t a0 = __float_as_uint((float)h0[0] * 4.f), a1 = __float_as_uint((float)h0[1] * 4.f);
    uint32_t b0 = __float_as_uint((float)h1[0] * 4.f), b1 = __float_as_uint((float)h1[1] * 4.f);
    a0 += 0x7fffu + ((a0 >> 16) & 1u);
    a1 += 0x7fffu + ((a1 >> 16) & 1u);
    b0 += 0x7fffu + ((b0 >> 16) & 1u);
    b1 += 0x7fffu + ((b1 >> 16) & 1u);
    d0[k] = (int)__builtin_amdgcn_perm(a1, a0, 0x07060302u);
    d1[k] = (int)__builtin_amdgcn_perm(b1, b0, 0x07060302u);
  }
  __builtin_amdgcn_raw_buffer_store_b128(d0, ro, off0, 0, 2);
  __builtin_amdgcn_raw_buffer_store_b128(d1, ro, off1, 0, 2);
  const v4i z = {0, 0, 0, 0};
  __builtin_amdgcn_raw_buffer_store_b128(z, rf, off0, 0, 2);
  __builtin_amdgcn_raw_buffer_store_b128(z, rf, off1, 0, 2);
}

// Split-K router GEMM initializes the arrival counter in stream order. No
// extra allocation or clear launch is needed, even on the first invocation.
__global__ void __launch_bounds__(256, 4) v17_low_route_part_kernel(V17Params p) {
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) *p.num_tiles = 0;
  if (p.valid_rows && (int)blockIdx.y * 16 >= *p.valid_rows) return;
  router_gemm_tile(p);
}

// Four independent router rows per WG. No CTA waits for an unscheduled CTA:
// only the final arrival continues, and sorts all <=1024 slots in one pass
// over ids. Save the old histogram value as each slot's scatter rank.
__global__ void __launch_bounds__(256) v17_low_route_finish_kernel(V17Params p) {
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int row = blockIdx.x * 4 + wave;
  __shared__ int local_ids[4 * TOPK];
  __shared__ int counts[E], wc[4], wt[4], is_last;
  counts[tid] = 0;
  if (row < p.M) {
    if (p.valid_rows && row >= *p.valid_rows) {
      if (lane < TOPK) {
        local_ids[wave * TOPK + lane] = -1;
        p.tw[row * TOPK + lane] = 0.f;
      }
    } else {
      v4f logits = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int split = 0; split < RS; ++split)
        logits += *reinterpret_cast<const v4f*>(p.router_part + ((size_t)split * p.M + row) * E + lane * 4);
      v17_router_topk_row<true>(logits, p.router_bias, nullptr, local_ids,
                          p.tw + blockIdx.x * (4 * TOPK), wave, p.ep_start, p.ep_end);
    }
  }
  __syncthreads();
  const int n = p.M * TOPK;
  const int group_base = blockIdx.x * (4 * TOPK);
  if (tid < 4 * TOPK && group_base + tid < n) {
    __hip_atomic_store(p.ids + group_base + tid, local_ids[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  {
    // Publish every writer to the elected thread before its release RMW.
    // Each arrival acquires its predecessor; the final arrival sees all IDs.
    if (wave == 0) __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int before = __hip_atomic_fetch_add(p.num_tiles, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      is_last = before + 1 == (int)gridDim.x;
    }
    __syncthreads();
    if (!is_last) return;
  }

  constexpr int CHUNKS = 128 * TOPK / 256;
  int expert[CHUNKS], rank[CHUNKS];
#pragma unroll
  for (int j = 0; j < CHUNKS; ++j) {
    const int i = j * 256 + tid;
    int e = -1;
    if (i < n) {
      e = __hip_atomic_load(p.ids + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    expert[j] = e;
    rank[j] = (unsigned)e < (unsigned)E ? atomicAdd(counts + e, 1) : 0;
  }
  __syncthreads();
  const int count = counts[tid], tiles = (count + 15) / 16;
  int ct = 0, tt = 0;
  int off = v17_wave64_excl_scan(count, ct);
  int tile = v17_wave64_excl_scan(tiles, tt);
  if (lane == 0) { wc[wave] = ct; wt[wave] = tt; }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < 3; ++w) if (w < wave) { off += wc[w]; tile += wt[w]; }
  counts[tid] = off;
  for (int t = 0; t < tiles; ++t) {
    p.tile_exp[tile + t] = tid;
    p.tile_beg[tile + t] = off + t * 16;
    p.tile_cnt[tile + t] = min(16, count - t * 16);
  }
  if (tid == E - 1) *p.num_tiles = tile + tiles;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < CHUNKS; ++j)
    if ((unsigned)expert[j] < (unsigned)E)
      p.sorted_slots[counts[expert[j]] + rank[j]] = j * 256 + tid;
}

// TP4/TP8, m_blk=16, v16-paired weights. One wave owns 16 routed rows x 32 columns.
template <bool AT, int NT, int AW>
__global__ __launch_bounds__(NT) void v17_dn_low_kernel(V17Params p) {
  static_assert(NT == 256 || NT == 512, "expected four or eight wave64s");
  constexpr int K128 = I / 128, NW = NT / 64, NB = H / (32 * NW);
  constexpr int C_PER_ROW = K128 * 8, C_SHIFT = (K128 == 2) ? 4 : 5, C_MASK = C_PER_ROW - 1;
  constexpr uint32_t pair_bytes = K128 * (2048 + 128);
  const int total = p.num_tiles[0] * NB;
  const int pid = blockIdx.x;
  if (pid >= total) return;
  const int sw = (pid & 7) * (total >> 3) + min(pid & 7, total & 7) + (pid >> 3);
  const int tile = sw / NB, nb = sw % NB;
  const int beg = p.tile_beg[tile], cnt = p.tile_cnt[tile];
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int col = lane & 15, kg = lane >> 4, n32 = nb * NW + wave;

  const auto ra = rsrc(p.inter_q), ris = rsrc(p.inter_s), rw = rsrc(p.w2_p);
  const uint32_t wbase = (uint32_t)__builtin_amdgcn_readfirstlane(p.tile_exp[tile] * (H / 32) + n32) * pair_bytes;
  const uint32_t wlane = lane * 16u, slane = K128 * 2048u + lane * 4u;
  const uint32_t sa_all = (K128 == 4 || lane < K128 * 16) ? __builtin_amdgcn_raw_buffer_load_b32(rw, slane, wbase, AW) : 0u;
  const uint32_t sb_all = (K128 == 4 || lane < K128 * 16) ? __builtin_amdgcn_raw_buffer_load_b32(rw, slane + K128 * 64u, wbase, AW) : 0u;
  v4i wa = __builtin_amdgcn_raw_buffer_load_b128(rw, wlane, wbase, AW);
  v4i wb = __builtin_amdgcn_raw_buffer_load_b128(rw, wlane + 1024u, wbase, AW);

  __shared__ v4i q[K128][16][8];
  // Four adjacent routed rows form one MFMA accumulator vector; the padding
  // spreads the transposed scale writes while keeping those reads aligned.
  __shared__ __align__(16) float sc[K128 * 4][20];
  __shared__ float route[16];
  __shared__ uint32_t row_byte[16];
#pragma unroll
  for (int off = 0; off < 16 * C_PER_ROW; off += NT) {
    const int idx = tid + off;
    if (idx < 16 * C_PER_ROW) {
      const int row = idx >> C_SHIFT, c = idx & C_MASK;
      const int slot = row < cnt ? p.sorted_slots[beg + row] : 0;
      const uint32_t aq = row < cnt ? (uint32_t)(slot * C_PER_ROW + c) * 16u : 0x80000000u;
      q[c >> 3][row][(c & 7) ^ (row & 7)] = BLD(ra, aq, 0);
      if (c < K128 * 4) {
        const uint32_t is = row < cnt ? (uint32_t)(slot * (K128 * 4) + c) * 4u : 0x80000000u;
        sc[c][row] = __int_as_float(BLD1(ris, is, 0));
      }
      if (c == 0 && row < cnt) {
        row_byte[row] = (uint32_t)(AT ? (slot >> 3) : slot) * (H * 2u);
        const float tw = p.tw[slot];
        route[row] = AT ? tw * 0.25f : tw;
      }
    }
  }
  __syncthreads();
  v4f a{}, b{};
#pragma unroll 1
  for (int k = 0; k < K128; ++k) {
    v4i na{}, nbw{};
    if (k + 1 < K128) {
      const uint32_t next = (k + 1) * 2048u + wlane;
      na = __builtin_amdgcn_raw_buffer_load_b128(rw, next, wbase, AW);
      nbw = __builtin_amdgcn_raw_buffer_load_b128(rw, next + 1024u, wbase, AW);
    }
    const uint32_t sa = __shfl(sa_all, k * 16 + col), sb = __shfl(sb_all, k * 16 + col);
    const v4i lo = q[k][col][(2 * kg) ^ (col & 7)];
    const v4i hi = q[k][col][(2 * kg + 1) ^ (col & 7)];
    const long x[4] = {v14_pack64(lo[0], lo[1]), v14_pack64(lo[2], lo[3]),
                       v14_pack64(hi[0], hi[1]), v14_pack64(hi[2], hi[3])};
    v4f is[4];
#pragma unroll
    for (int g = 0; g < 4; ++g)
      is[g] = *reinterpret_cast<const v4f*>(&sc[k * 4 + g][kg * 4]);
    // inter_s is an unrestricted FP32 scale per row and K32, not per K128.
    // Use the unshifted decode and the same four-term grouping as m16.
    auto dot128 = [&](v4i w, uint32_t s) {
      const v4f t0 = mfma_fp8(x[0], decode8_preshuffled((uint32_t)w[0]), v4f{});
      const v4f t1 = mfma_fp8(x[1], decode8_preshuffled((uint32_t)w[1]), v4f{});
      const v4f t2 = mfma_fp8(x[2], decode8_preshuffled((uint32_t)w[2]), v4f{});
      const v4f t3 = mfma_fp8(x[3], decode8_preshuffled((uint32_t)w[3]), v4f{});
      return t0 * (v15_e8m0_kb0(s) * is[0]) + t1 * (v14_e8m0_fast(s, 1) * is[1])
           + t2 * (v14_e8m0_fast(s, 2) * is[2]) + t3 * (v14_e8m0_fast(s, 3) * is[3]);
    };
    a += dot128(wa, sa);
    b += dot128(wb, sb);
    wa = na;
    wb = nbw;
  }

  const auto dst = rsrc(AT ? (void*)p.acc_f32 : (void*)p.down);
  const bool odd = (col & 1) != 0;
  const uint32_t col_byte = (n32 * 32u + (col & ~1) + (odd ? 16u : 0u)) * 2u;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = kg * 4 + r;
    if (row < cnt) { // uniform within every DPP quad
      const float w = route[row], f0 = a[r] * w, f1 = b[r] * w;
      uint32_t halves;
      if constexpr (AT) halves = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(f0, f1));
      else halves = f2bf(f0) | (f2bf(f1) << 16);
      const uint32_t adj = __builtin_amdgcn_mov_dpp(halves, 0x0b1, 15, 15, true);
      // Even lane writes the two low halves (self, neighbor); odd lane
      // writes the two high halves (neighbor, self) 16 columns later.
      const uint32_t packed = __builtin_amdgcn_perm(adj, halves, odd ? 0x03020706u : 0x05040100u);
      const uint32_t addr = row_byte[row] + col_byte;
      if constexpr (AT) {
        __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_v2f16(__builtin_bit_cast(v2h, packed), dst, addr, 0, 0);
      } else {
        __builtin_amdgcn_raw_buffer_store_b32(packed, dst, addr, 0, 2);
      }
    }
  }
}

template <bool AT>
static inline void launch_v17_dn_low(const V17Params& p, hipStream_t stream) {
  if (p.M <= 32) {
    hipLaunchKernelGGL((v17_dn_low_kernel<AT, 512, V17_AW_STREAM>),
                       dim3(p.max_tiles * (H / 256)), dim3(512), 0, stream, p);
  } else {
    hipLaunchKernelGGL((v17_dn_low_kernel<AT, 256, V17_AW_CACHED>),
                       dim3(p.max_tiles * (H / 128)), dim3(256), 0, stream, p);
  }
}

// A common E8M0 anchor (124) represents the usual MiMo weight range without
// a separate FP32 multiply per K32. With delta=0..11 even the smallest
// nonzero E2M1 value is normal in FNUZ. Wider groups take the original path;
// clamping or zeroing a large delta would silently change the gate.
__device__ __forceinline__ void v17_gu_low_step(v4i wg, v4i wu, unsigned sg, unsigned su,
    v4i a01, v4i a23, float x, int kg, v4f& g, v4f& u) {
  const unsigned dg = 0x7c7c7c7cu - sg, du = 0x7c7c7c7cu - su;
  if (!__all(((sg | su | dg | du | (dg + 0x74747474u) | (du + 0x74747474u)) & 0x80808080u) == 0)) {
    v15_step_general(wg, wu, sg, su, a01, a23, x, kg, g, u);
    return;
  }
  const long a[4] = {v14_pack64(a01.x, a01.y), v14_pack64(a01.z, a01.w),
                     v14_pack64(a23.x, a23.y), v14_pack64(a23.z, a23.w)};
  v4f pg{}, pu{};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    auto decode = [&](unsigned word, unsigned delta) {
      const unsigned sh = __builtin_amdgcn_perm(delta << 3, delta << 3, k * 0x01010101u);
      const unsigned hi = 0x7c787470u - sh;
      return decode8_shifted(word, hi, (hi & 0xffffff00u) - 0x10101400u);
    };
    pg = mfma_fp8(a[k], decode(wg[k], dg), pg);
    pu = mfma_fp8(a[k], decode(wu[k], du), pu);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float xs = __shfl(x, kg * 4 + r) * 0x1p-8f;
    g[r] += pg[r] * xs;
    u[r] += pu[r] * xs;
  }
}

// V17 GU M_BLK=16: 512 threads = 8 waves = 2 N-waves (w=0,1) x 4 K-splits (ks=0..3) -> N_BLK=32!
// Matches v14_gu_fp8_kernel's exact 512T 6w/SIMD occupancy + burst k256 loads (both sub=0 & sub=1
// issued up front per k256 to saturate HBM!) + cnt==1 scalar fast path!
template <bool LOW, int AW>
__device__ __forceinline__ void v17_gu_m16_impl(const V17Params& p,
    float (&sm_g)[4][16][32], float (&sm_u)[4][16][32]) {
  constexpr int NB_H128 = H / 128;   // 32
  constexpr int NB_H256 = H / 256;   // 16
  constexpr int NB_I32  = I / 32;    // 16 (TP4) or 8 (TP8)
  constexpr int NB_I128 = I / 128;   // 4 (TP4) or 2 (TP8)
  constexpr size_t N16_BYTES = (size_t)NB_H256 * 4352;

  const int nt = p.num_tiles[0];
  const int total_wgs = nt * NB_I32;
  const int pid = blockIdx.x;
  if (pid >= total_wgs) return;

  const int xcd = pid & 7, loc = pid >> 3;
  // A clustered routing distribution revisits the same expert on adjacent
  // tiles. Consecutive N blocks on consecutive XCCs keep its stripes local.
  const int sw_pid = LOW ? pid : xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int tile = sw_pid / NB_I32;
  const int n32  = sw_pid - tile * NB_I32;

  const int e   = p.tile_exp[tile];
  const int beg = p.tile_beg[tile];
  const int cnt = p.tile_cnt[tile];

  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int ks = wave & 3, w = wave >> 2, lane16 = lane & 15, kg = lane >> 4;
  const int n16 = n32 * 2 + w;
  const int slot0 = p.sorted_slots[beg];
  const int tok0 = slot0 >> 3;

  const auto ra  = rsrc(p.xq_eo);
  const auto rws = rsrc(p.w13_p + ((size_t)e * (I / 16) + n16) * N16_BYTES);
  const int k256_start = ks * 4, k256_end = k256_start + 4;

  if (w == 0) __builtin_amdgcn_s_setprio(1);

  if (cnt == 1) {
    const float* xs_p0 = p.xs_eo + (size_t)tok0 * NB_H128;
    float g_acc0 = 0.f, u_acc0 = 0.f;
#pragma unroll 1
    for (int k256 = k256_start; k256 < k256_end; k256++) {
      const uint32_t blk = (uint32_t)(k256 * 4352);
      const uint32_t soff = blk + lane16 * 4;
      const uint32_t woff = blk + lane * 16;
      const v4i wg0 = BLD(rws, woff + 256, AW);
      const v4i wu0 = BLD(rws, woff + 1280, AW);
      const uint32_t sg0 = (uint32_t)BLD1(rws, soff, AW);
      const uint32_t su0 = (uint32_t)BLD1(rws, soff + 64, AW);
      const v4i wg1 = BLD(rws, woff + 2304, AW);
      const v4i wu1 = BLD(rws, woff + 3328, AW);
      const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, AW);
      const uint32_t su1 = (uint32_t)BLD1(rws, soff + 192, AW);
      const v4i wgs[2] = {wg0, wg1}, wus[2] = {wu0, wu1};
      const uint32_t sgs[2] = {sg0, sg1}, sus[2] = {su0, su1};
      const int k128 = k256 * 2;
      const float xsa[2] = {xs_p0[k128], xs_p0[k128 + 1]};
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint32_t aoff = (uint32_t)(((tok0 * NB_H128 + k128 + i) * 4 + kg) * 32);
        const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
        v15_step_cnt1(wgs[i], wus[i], sgs[i], sus[i], a01, a23, xsa[i], g_acc0, u_acc0);
      }
    }
    __builtin_amdgcn_s_setprio(0);
    if (kg == 0) {
      sm_g[ks][0][w * 16 + lane16] = g_acc0;
      sm_u[ks][0][w * 16 + lane16] = u_acc0;
    }
  } else {
    const int my_tok = (lane16 < cnt) ? (p.sorted_slots[beg + lane16] >> 3) : tok0;
    const auto rxs = rsrc(p.xs_eo);
    v4f g_acc = {0.f, 0.f, 0.f, 0.f}, u_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int k256 = k256_start; k256 < k256_end; k256++) {
      const uint32_t blk = (uint32_t)(k256 * 4352);
      const uint32_t soff = blk + lane16 * 4;
      const uint32_t woff = blk + lane * 16;
      const v4i wg0 = BLD(rws, woff + 256, AW);
      const v4i wu0 = BLD(rws, woff + 1280, AW);
      const uint32_t sg0 = (uint32_t)BLD1(rws, soff, AW);
      const uint32_t su0 = (uint32_t)BLD1(rws, soff + 64, AW);
      const v4i wg1 = BLD(rws, woff + 2304, AW);
      const v4i wu1 = BLD(rws, woff + 3328, AW);
      const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, AW);
      const uint32_t su1 = (uint32_t)BLD1(rws, soff + 192, AW);
      const int k128 = k256 * 2;
      const v4i wgs[2] = {wg0, wg1}, wus[2] = {wu0, wu1};
      const uint32_t sgs[2] = {sg0, sg1}, sus[2] = {su0, su1};
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128 + i) * 4 + kg) * 32);
        const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
        const float xsl = __uint_as_float(BLD1(rxs, (uint32_t)((my_tok * NB_H128 + k128 + i) * 4), 0));
        if constexpr (LOW) {
          if (cnt == 2) {
            v2f g{g_acc.x, g_acc.y}, u{u_acc.x, u_acc.y};
            const v2f xs{__shfl(xsl, 0), __shfl(xsl, 1)};
            v15_step_cnt2(wgs[i], wus[i], sgs[i], sus[i], a01, a23, xs, g, u);
            g_acc.x = g.x; g_acc.y = g.y; u_acc.x = u.x; u_acc.y = u.y;
          } else {
            v17_gu_low_step(wgs[i], wus[i], sgs[i], sus[i], a01, a23, xsl, kg, g_acc, u_acc);
          }
        } else {
          v15_step_general(wgs[i], wus[i], sgs[i], sus[i], a01, a23, xsl, kg, g_acc, u_acc);
        }
      }
    }
    __builtin_amdgcn_s_setprio(0);
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int tok = kg * 4 + r;
      if (tok < cnt) {
        const int col_sw = (w * 16 + lane16) ^ ((tok & 4) << 2);
        sm_g[ks][tok][col_sw] = g_acc[r];
        sm_u[ks][tok][col_sw] = u_acc[r];
      }
    }
  }
  __syncthreads();
  const int tok = tid >> 5, col32 = tid & 31;
  if (tok < cnt) {
    const int col_sw = col32 ^ ((tok & 4) << 2);
    const float gv = sm_g[0][tok][col_sw] + sm_g[1][tok][col_sw] + sm_g[2][tok][col_sw] + sm_g[3][tok][col_sw];
    const float uv = sm_u[0][tok][col_sw] + sm_u[1][tok][col_sw] + sm_u[2][tok][col_sw] + sm_u[3][tok][col_sw];
    const float act = bf2f(f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv));
    const float am = v15_dpp_max32(fabsf(act));
    const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
    const int slot = p.sorted_slots[beg + tok];
    if (col32 == 0) p.inter_s[(size_t)slot * NB_I32 + n32] = sc;
    const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
    const uint32_t pk4 = v15_pack4_fp8_swizzle(q8);
    const int kg_i = col32 >> 3, r8 = col32 & 7;
    if (r8 < 2) p.inter_q[((size_t)slot * NB_I128 + (n32 >> 2)) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8] = pk4;
  }
}

__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(6, 8))) v17_gu_m16_kernel(V17Params p) {
  __shared__ float sm_g[4][16][32], sm_u[4][16][32];
  v17_gu_m16_impl<false, V17_AW>(p, sm_g, sm_u);
}

__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 8))) v17_gu_low_kernel(V17Params p) {
  __shared__ float sm_g[4][16][32], sm_u[4][16][32];
  // Uniform routing favors the original single-row / general MFMA schedule.
  const int nt = p.num_tiles[0];
  if (nt >= min(p.M * 4, 224)) {
    v17_gu_m16_impl<false, V17_AW_STREAM>(p, sm_g, sm_u);
  } else if (p.M <= 32) {
    v17_gu_m16_impl<true, V17_AW_CACHED>(p, sm_g, sm_u);
  } else {
    v17_gu_m16_impl<true, V17_AW_STREAM>(p, sm_g, sm_u);
  }
}

// V17 GU M_BLK=64, N_BLK=128 (512T = 8 waves = 1 M-wave x 8 N-waves, <=128 VGPRs, 0 spills -> 16 waves/CU!):
// High-throughput prefill design (M > 1024):
//   - Coalesced 128B double-buffered A in XOR-swizzled LDS (16.9 KB -> 2 WGs/CU = 16 waves/CU, 8x A reuse!)
//   - Branchless FP8-exponent-shifted 4-chained MFMA (1:4 decode:MFMA, 4x fewer FP32 scale FMAs!)
//   - Interleaved Gate+Up with LDS-latency hiding (a0/a1 issued before FP4 decode)
//   - XCD-local tile-grouped swizzle (16 tiles/group -> keeps weights + A hot in 4 MB L2)
//   - 2x parallel BF16-staged epilogue with 64-bit coalesced inter_q stores
union V17Gu64Lds {
  struct {
    v4i a[2][64][8];
    float xs[2][64];
  } pipe;
  struct {
    uint16_t act16[4][64][32];
    int slots[64];
    float am8[64][8];
  } epi;
};

// For d=0..11, hi/lo are exactly the original LUT words. For d=12
// select input zero instead: perm selects lo's zero byte for all nibbles.
__device__ __forceinline__ long v17_gu_shift(uint32_t w, uint32_t delta) {
  const uint32_t d = min(delta, 12u);
  const uint32_t hi = 0x7c787470u - d * 0x08080808u;
  const uint32_t lo = (hi & 0xffffff00u) - 0x10101400u;
  return decode8_shifted(d < 12u ? w : 0u, hi, lo);
}

template <int MG, int AW_HINT, bool PER_128 = false>
__device__ __forceinline__ void v17_gu_m64_tile(const V17Params&, V17Gu64Lds&, int, int, int, int);

template <int AW_HINT, bool PER_128 = false>
__device__ __forceinline__ void v17_gu_m64_impl(const V17Params& p) {
  constexpr int NB_I128 = I / 128;   // 4 (TP4), 2 (TP8), 16 (EP4)

  const int nt = p.num_tiles[0];
  const int total_wgs = nt * NB_I128;
  const int pid = blockIdx.x;
  if (pid >= total_wgs) return;

  if constexpr (AW_HINT == V17_AW_STREAM) {
    if (p.yield_flag != nullptr) {
      if (threadIdx.x == 0) {
        uint32_t yv = 0u;
        asm volatile("global_load_dword %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)"
                     : "=v"(yv) : "v"(p.yield_flag) : "memory");
        if (yv != 0u) {
          const uint64_t yt0 = __builtin_amdgcn_s_memrealtime();
          while (yv != 0u && (__builtin_amdgcn_s_memrealtime() - yt0) < 2500000ULL) {
            __builtin_amdgcn_s_sleep(32);
            asm volatile("global_load_dword %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)"
                         : "=v"(yv) : "v"(p.yield_flag) : "memory");
          }
        }
      }
      __syncthreads();
    }
  }

  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  constexpr int GRP = 16;
  const int g_wgs = GRP * NB_I128;
  const int grp = sw_pid / g_wgs;
  const int in_g = sw_pid - grp * g_wgs;
  const int g_t0 = grp * GRP;
  const int g_tc = min(GRP, nt - g_t0);
  const int n128 = in_g / g_tc;
  const int tile = g_t0 + (in_g - n128 * g_tc);

  const int e   = p.tile_exp[tile];
  const int beg = p.tile_beg[tile];
  const int cnt = p.tile_cnt[tile];
  __shared__ V17Gu64Lds sm;
  const int mg = (cnt + 15) >> 4;
  switch (mg) {
    case 1: return v17_gu_m64_tile<1, AW_HINT, PER_128>(p, sm, n128, e, beg, cnt);
    case 2: return v17_gu_m64_tile<2, AW_HINT, PER_128>(p, sm, n128, e, beg, cnt);
    case 3: return v17_gu_m64_tile<3, AW_HINT, PER_128>(p, sm, n128, e, beg, cnt);
    case 4: return v17_gu_m64_tile<4, AW_HINT, PER_128>(p, sm, n128, e, beg, cnt);
  }
}

template <int MG, int AW_HINT, bool PER_128>
__device__ __forceinline__ void v17_gu_m64_tile(const V17Params& p, V17Gu64Lds& sm,
                                               int n128, int e, int beg, int cnt) {
  constexpr int NB_H128 = H / 128, NB_I128 = I / 128, NB_I32 = I / 32;
  constexpr size_t N16_BYTES = (size_t)(H / 256) * 4352;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;         // 0..7 -> owns one n16 = n128*8 + wave
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;

  const int n16 = n128 * 8 + wave;

  const auto ra  = rsrc(p.xq_eo);
  const auto rxs = rsrc(p.xs_eo);
  const size_t e_base = (size_t)e * (I / 16) * N16_BYTES;
  const auto rw = rsrc(p.w13_p + e_base + (size_t)n16 * N16_BYTES);

  const int a_r = tid >> 3;
  const int a_c = tid & 7;
  const int a_tok = a_r < cnt ? p.sorted_slots[beg + a_r] >> 3 : 0;
  // rsrc's 0x7fffffff byte bound makes an out-of-range lane return zero
  // without a memory transaction. Predicate once, outside the K loop.
  const uint32_t a_base_off = a_r < cnt ? (uint32_t)((a_tok * NB_H128 * 8 + a_c) * 16) : 0x80000000u;
  const uint32_t xs_base_off = a_r < cnt ? (uint32_t)(a_tok * NB_H128 * 4) : 0x80000000u;
  const int a_c_swz = a_c ^ (a_r & 7);

  sm.pipe.a[0][a_r][a_c_swz] = BLD(ra, a_base_off, 0);
  if (a_c == 0) sm.pipe.xs[0][a_r] = __uint_as_float(BLD1(rxs, xs_base_off, 0));
  v4i wg = BLD(rw, (uint32_t)(lane * 16 + 256), AW_HINT);
  v4i wu = BLD(rw, (uint32_t)(lane * 16 + 1280), AW_HINT);
  uint32_t sg = (uint32_t)BLD1(rw, (uint32_t)(lane16 * 4), AW_HINT);
  uint32_t su = (uint32_t)BLD1(rw, (uint32_t)(lane16 * 4 + 64), AW_HINT);
  __syncthreads();

  v4f g[MG]{}, u[MG]{};

  auto gu_k128_step = [&](int k128, bool prefetch) {
    const int cur = k128 & 1;
    const int nxt = cur ^ 1;

    v4i a_pf{};
    float xs_pf = 0.f;
    if (prefetch) {
      const uint32_t nk = (uint32_t)(k128 + 1);
      a_pf = BLD(ra, a_base_off + nk * 128u, 0);
      if (a_c == 0) xs_pf = __uint_as_float(BLD1(rxs, xs_base_off + nk * 4u, 0));
    }

    const uint32_t gmax = max(max(sg & 0xffu, (sg >> 8) & 0xffu), max((sg >> 16) & 0xffu, sg >> 24));
    const uint32_t umax = max(max(su & 0xffu, (su >> 8) & 0xffu), max((su >> 16) & 0xffu, su >> 24));
    const float fsg = (gmax >= 6u) ? __uint_as_float((gmax - 5u) << 23) : 0.f;
    const float fsu = (umax >= 6u) ? __uint_as_float((umax - 5u) << 23) : 0.f;

    v4f pg[MG]{}, pu[MG]{};

#pragma unroll
    for (int kh = 0; kh < 2; kh++) {
      const int k = 2 * kh;
      const long dg0 = v17_gu_shift(wg[k], gmax - ((sg >> (k * 8)) & 255u));
      const long du0 = v17_gu_shift(wu[k], umax - ((su >> (k * 8)) & 255u));
      const long dg1 = v17_gu_shift(wg[k+1], gmax - ((sg >> ((k+1) * 8)) & 255u));
      const long du1 = v17_gu_shift(wu[k+1], umax - ((su >> ((k+1) * 8)) & 255u));
      if (kh == 1 && prefetch) {
        const int nk = k128 + 1;
        const uint32_t nblk  = (uint32_t)((nk >> 1) * 4352);
        const uint32_t nwsub = (uint32_t)((nk & 1) * 2048);
        const uint32_t nssub = (uint32_t)((nk & 1) * 128);
        wg = BLD(rw, nblk + nwsub + (uint32_t)(lane * 16 + 256), AW_HINT);
        wu = BLD(rw, nblk + nwsub + (uint32_t)(lane * 16 + 1280), AW_HINT);
        sg = (uint32_t)BLD1(rw, nblk + nssub + (uint32_t)(lane16 * 4), AW_HINT);
        su = (uint32_t)BLD1(rw, nblk + nssub + (uint32_t)(lane16 * 4 + 64), AW_HINT);
      }

#pragma unroll
      for (int m = 0; m < MG; ++m) {
        const v4i a = sm.pipe.a[cur][m * 16 + lane16][(kg * 2 + kh) ^ (lane16 & 7)];
        const long lo = v14_pack64(a[0], a[1]), hi = v14_pack64(a[2], a[3]);
        pg[m] = mfma_fp8(lo, dg0, pg[m]);
        pu[m] = mfma_fp8(lo, du0, pu[m]);
        pg[m] = mfma_fp8(hi, dg1, pg[m]);
        pu[m] = mfma_fp8(hi, du1, pu[m]);
      }
    }

#pragma unroll
    for (int m = 0; m < MG; m++) {
      const v4f xsv = *reinterpret_cast<const v4f*>(&sm.pipe.xs[cur][m * 16 + kg * 4]);
      g[m] += pg[m] * (xsv * fsg);
      u[m] += pu[m] * (xsv * fsu);
    }
    if (prefetch) {
      sm.pipe.a[nxt][a_r][a_c_swz] = a_pf;
      if (a_c == 0) sm.pipe.xs[nxt][a_r] = xs_pf;
      __syncthreads();
    }
  };
#pragma unroll 1
  for (int k128 = 0; k128 < NB_H128 - 1; k128++) {
    gu_k128_step(k128, true);
  }
  gu_k128_step(NB_H128 - 1, false);
  __syncthreads();

  const int pair_id = wave >> 1;
  const int ws_id   = wave & 1;
  const int n32     = n128 * 4 + pair_id;
  if (tid < cnt) sm.epi.slots[tid] = p.sorted_slots[beg + tid];
#pragma unroll
  for (int m = 0; m < MG; m++) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int tok = m * 16 + kg * 4 + r;
      if (tok < cnt) {
        const float gv = g[m][r];
        float ex;
        asm("v_exp_f32 %0, %1" : "=v"(ex) : "v"(-(gv * 1.44269504088896340736f)));
        const uint16_t bv = (uint16_t)f2bf((gv * __builtin_amdgcn_rcpf(1.f + ex)) * u[m][r]);
        sm.epi.act16[pair_id][tok][ws_id * 16 + lane16] = bv;
        if constexpr (PER_128) {
          float wm = fabsf(bf2f(bv));
          wm = fmaxf(wm, __shfl_xor(wm, 1));
          wm = fmaxf(wm, __shfl_xor(wm, 2));
          wm = fmaxf(wm, __shfl_xor(wm, 4));
          wm = fmaxf(wm, __shfl_xor(wm, 8));
          if (lane16 == 0) sm.epi.am8[tok][wave] = wm;
        }
      }
    }
  }
  __syncthreads();

  const auto r_iq = rsrc(p.inter_q), r_is = rsrc(p.inter_s);
  // Four lanes quantize one complete 32-channel row. Each lane reads
  // eight adjacent bf16 and directly packs even/odd bytes for down MFMA.
  const int octet = lane & 3;
#pragma unroll
  for (int chunk = ws_id; chunk < MG; chunk += 2) {
    const int tok = chunk * 16 + (lane >> 2);
    if (tok >= cnt) continue;
    const v4i packed = *reinterpret_cast<const v4i*>(&sm.epi.act16[pair_id][tok][octet * 8]);
    float even[4], odd[4], am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      even[i] = bf2f((uint32_t)packed[i] & 0xffffu);
      odd[i] = bf2f((uint32_t)packed[i] >> 16);
      if constexpr (!PER_128) {
        am = fmaxf(am, fmaxf(fabsf(even[i]), fabsf(odd[i])));
      }
    }
    if constexpr (PER_128) {
#pragma unroll
      for (int w8 = 0; w8 < 8; ++w8) am = fmaxf(am, sm.epi.am8[tok][w8]);
    } else {
      am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x0b1, 15, 15, true)));
      am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x04e, 15, 15, true)));
    }
    const float sc = fmaxf(am, 1e-10f) / 240.f;
    const float inv = 1.f / sc;
    const int slot = sm.epi.slots[tok];
    if constexpr (PER_128) {
      if (pair_id == 0 && octet == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(sc), r_is, (uint32_t)(((size_t)slot * NB_I128 + n128) * 4), 0, 0);
      }
    } else {
      if (octet == 0) {
        __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(sc), r_is, (uint32_t)(((size_t)slot * NB_I32 + n32) * 4), 0, 0);
      }
    }
    uint32_t ev = __builtin_amdgcn_cvt_pk_fp8_f32(even[0]*inv, even[1]*inv, 0, false);
    ev = __builtin_amdgcn_cvt_pk_fp8_f32(even[2]*inv, even[3]*inv, ev, true);
    uint32_t od = __builtin_amdgcn_cvt_pk_fp8_f32(odd[0]*inv, odd[1]*inv, 0, false);
    od = __builtin_amdgcn_cvt_pk_fp8_f32(odd[2]*inv, odd[3]*inv, od, true);
    const uint32_t off = ((slot * NB_I128 + (n32 >> 2)) * 32 + (octet * 4 + (n32 & 3)) * 2) * 4;
    __builtin_amdgcn_raw_buffer_store_b64((v2u){ev, od}, r_iq, off, 0, 0);
  }
}

__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 6)))
v17_gu_m64_kernel(V17Params p) {
  v17_gu_m64_impl<V17_AW_CACHED, false>(p);
}

__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 6)))
v17_gu_m64_nt_kernel(V17Params p) {
  v17_gu_m64_impl<V17_AW_STREAM, false>(p);
}

__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 6)))
v17_gu_m64_p128_cached_kernel(V17Params p) {
  v17_gu_m64_impl<V17_AW_CACHED, true>(p);
}

// V17 GU M_BLK=32, N_BLK=32 (512T = 8 waves = 2 M-waves (16 rows each) x 2 N-waves (16 cols each) x 2 K-splits!):
// High-occupancy burst-k256 design for M=257..1024:
//   - 78 VGPRs -> 6 waves/EU, 0 spills, ZERO __syncthreads inside K-loop!
//   - 2 K-splits cut K-latency in half; burst k256 loads saturate HBM bandwidth!
//   - Both M-waves share w13 in the same CU's L1 cache (aux=0)!
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(6, 8)))
v17_gu_m32_kernel(V17Params p) {
  constexpr int NB_H128 = H / 128;   // 32
  constexpr int NB_H256 = H / 256;   // 16
  constexpr int NB_I32  = I / 32;    // 16 (TP4) or 8 (TP8)
  constexpr int NB_I128 = I / 128;   // 4 (TP4) or 2 (TP8)
  constexpr size_t N16_BYTES = (size_t)NB_H256 * 4352;

  const int nt = p.num_tiles[0];
  const int total_wgs = nt * NB_I32;
  const int pid = blockIdx.x;
  if (pid >= total_wgs) return;

  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int tile = sw_pid / NB_I32;
  const int n32  = sw_pid - tile * NB_I32;

  const int e   = p.tile_exp[tile];
  const int beg = p.tile_beg[tile];
  const int cnt = p.tile_cnt[tile];

  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int ks = wave & 1;           // 0..1 (2 K-splits, 8 k256 blocks each)
  const int w  = (wave >> 1) & 1;    // 0..1 (n16 within n32)
  const int m_w = wave >> 2;         // 0 -> rows 0..15, 1 -> rows 16..31
  const int lane16 = lane & 15, kg = lane >> 4;
  const int n16 = n32 * 2 + w;
  const bool small16 = (cnt <= 16);
  const int row_base = small16 ? 0 : (m_w * 16);

  __shared__ float sm_g[2][32][32], sm_u[2][32][32];

  {
    const int slot0 = p.sorted_slots[beg + row_base];
    const int my_tok = (row_base + lane16 < cnt) ? (p.sorted_slots[beg + row_base + lane16] >> 3) : (slot0 >> 3);
    const auto ra  = rsrc(p.xq_eo);
    const auto rxs = rsrc(p.xs_eo);
    const auto rws = rsrc(p.w13_p + ((size_t)e * (I / 16) + n16) * N16_BYTES);
    const int k256_start = small16 ? (((m_w << 1) | ks) * 4) : (ks * 8);
    const int k256_end   = k256_start + (small16 ? 4 : 8);

    v4f g_acc = {0.f, 0.f, 0.f, 0.f}, u_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int k256 = k256_start; k256 < k256_end; k256++) {
      const uint32_t blk = (uint32_t)(k256 * 4352);
      const uint32_t soff = blk + lane16 * 4;
      const uint32_t woff = blk + lane * 16;
      const v4i wg0 = BLD(rws, woff + 256, V17_AW_CACHED);
      const v4i wu0 = BLD(rws, woff + 1280, V17_AW_CACHED);
      const uint32_t sg0 = (uint32_t)BLD1(rws, soff, V17_AW_CACHED);
      const uint32_t su0 = (uint32_t)BLD1(rws, soff + 64, V17_AW_CACHED);
      const v4i wg1 = BLD(rws, woff + 2304, V17_AW_CACHED);
      const v4i wu1 = BLD(rws, woff + 3328, V17_AW_CACHED);
      const uint32_t sg1 = (uint32_t)BLD1(rws, soff + 128, V17_AW_CACHED);
      const uint32_t su1 = (uint32_t)BLD1(rws, soff + 192, V17_AW_CACHED);
      const int k128 = k256 * 2;
      const v4i wgs[2] = {wg0, wg1}, wus[2] = {wu0, wu1};
      const uint32_t sgs[2] = {sg0, sg1}, sus[2] = {su0, su1};
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint32_t aoff = (uint32_t)(((my_tok * NB_H128 + k128 + i) * 4 + kg) * 32);
        const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
        const float xsl = __uint_as_float(BLD1(rxs, (uint32_t)((my_tok * NB_H128 + k128 + i) * 4), 0));
        v15_step_general(wgs[i], wus[i], sgs[i], sus[i], a01, a23, xsl, kg, g_acc, u_acc);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int tok = row_base + kg * 4 + r;
      if (tok < cnt) {
        const int sm_tok = m_w * 16 + kg * 4 + r;
        const int col_sw = (w * 16 + lane16) ^ ((tok & 4) << 2);
        sm_g[ks][sm_tok][col_sw] = g_acc[r];
        sm_u[ks][sm_tok][col_sw] = u_acc[r];
      }
    }
  }
  __syncthreads();
  const int col32 = tid & 31;
  const int r0 = tid >> 5;
  if (small16) {
    if (r0 < cnt) {
      const int col_sw = col32 ^ ((r0 & 4) << 2);
      const float gv = sm_g[0][r0][col_sw] + sm_g[1][r0][col_sw]
                     + sm_g[0][16 + r0][col_sw] + sm_g[1][16 + r0][col_sw];
      const float uv = sm_u[0][r0][col_sw] + sm_u[1][r0][col_sw]
                     + sm_u[0][16 + r0][col_sw] + sm_u[1][16 + r0][col_sw];
      const float act = bf2f(f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv));
      const float am = v15_dpp_max32(fabsf(act));
      const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
      const int slot = p.sorted_slots[beg + r0];
      if (col32 == 0) p.inter_s[(size_t)slot * NB_I32 + n32] = sc;
      const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
      const uint32_t pk4 = v15_pack4_fp8_swizzle(q8);
      const int kg_i = col32 >> 3, r8 = col32 & 7;
      if (r8 < 2) p.inter_q[((size_t)slot * NB_I128 + (n32 >> 2)) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8] = pk4;
    }
  } else {
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      const int tok = pass * 16 + r0;
      if (tok < cnt) {
        const int col_sw = col32 ^ ((tok & 4) << 2);
        const float gv = sm_g[0][tok][col_sw] + sm_g[1][tok][col_sw];
        const float uv = sm_u[0][tok][col_sw] + sm_u[1][tok][col_sw];
        const float act = bf2f(f2bf((gv * __builtin_amdgcn_rcpf(1.f + exp2f(-(gv * 1.44269504088896340736f)))) * uv));
        const float am = v15_dpp_max32(fabsf(act));
        const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
        const int slot = p.sorted_slots[beg + tok];
        if (col32 == 0) p.inter_s[(size_t)slot * NB_I32 + n32] = sc;
        const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
        const uint32_t pk4 = v15_pack4_fp8_swizzle(q8);
        const int kg_i = col32 >> 3, r8 = col32 & 7;
        if (r8 < 2) p.inter_q[((size_t)slot * NB_I128 + (n32 >> 2)) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8] = pk4;
      }
    }
  }
}

// ============================================================================
// TP8-only (I == 256) M_BLK=32 LDS-Staged GU & DN Kernels (256T, 0 spills):
// On TP8 (I=256, NB_I128=2), v17_gu_m32/v17_dn_m32 read weights twice across
// m_w=0/1 and waste half the waves on cnt<=16 tiles, while v17_gu_m16/v17_dn_m16
// split skewed experts into extra tiles at M=256. These TP8-only 256T kernels:
//   - v17_gu_m32_tp8_lds_kernel: N_BLK=64 (4 N-waves x 1 M-wave -> 4 WGs/tile),
//     12.5 KB double-buffered XOR-swizzled LDS A (4x A reuse, 1 v4i/thread),
//     branchless FP8-exponent-shifted 4-chained MFMA, 1x w13 load reused across
//     m0 & m1, and hoisted cnt<=16 fast path (0 wasted MFMAs).
//   - v17_dn_m32_tp8_lds_kernel: N_BLK=128 (4 N-waves x 1 M-wave -> 32 WGs/tile),
//     9.5 KB LDS preloading BOTH k128=0 & k128=1 inter_q/inter_s (NB_I==2) +
//     slots/tw in ONE barrier, overlapped w2 prefetch, 1x w2 load reused across
//     m0 & m1, and 128-bit coalesced NT down stores.
// ============================================================================
template <bool HAS_M1>
struct Tp8M1Tag { static constexpr bool value = HAS_M1; };

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))
__attribute__((amdgpu_waves_per_eu(4, 6)))
v17_gu_m32_tp8_lds_kernel(V17Params p) {
  constexpr int NB_H128 = H / 128;   // 32
  constexpr int NB_H256 = H / 256;   // 16
  constexpr int NB_I64  = I / 64;    // 4 (TP8)
  constexpr int NB_I32  = I / 32;    // 8 (TP8)
  constexpr int NB_I128 = I / 128;   // 2 (TP8)
  constexpr size_t N16_BYTES = (size_t)NB_H256 * 4352;

  const int nt = p.num_tiles[0];
  const int total_wgs = nt * NB_I64;
  const int pid = blockIdx.x;
  if (pid >= total_wgs) return;

  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int tile = sw_pid / NB_I64;
  const int n64  = sw_pid - tile * NB_I64;

  const int e   = p.tile_exp[tile];
  const int beg = p.tile_beg[tile];
  const int cnt = p.tile_cnt[tile];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;         // 0..3 -> n16 = n64*4 + wave
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int n16 = n64 * 4 + wave;
  const int slot0 = p.sorted_slots[beg];

  const auto ra  = rsrc(p.xq_eo);
  const auto rxs = rsrc(p.xs_eo);
  const auto rw  = rsrc(p.w13_p + ((size_t)e * (I / 16) + n16) * N16_BYTES);

  __shared__ union {
    struct {
      v4i a[2][32][8];         // 8192 B (double-buffered XOR-swizzled)
      float xs[2][32];         // 256 B
      v4i lut[256];            // 4096 B
    } pipe;
    struct {
      uint16_t act16[2][32][32]; // 4096 B
      int slots[32];             // 128 B
    } epi;
  } sm;

  const int a_r = tid >> 3;          // 0..31 (1 v4i/thread)
  const int a_c = tid & 7;
  const bool has_m1 = (cnt > 16);
  const bool load_a = has_m1 || (a_r < 16);
  const int a_tok = ((a_r < cnt) ? p.sorted_slots[beg + a_r] : slot0) >> 3;
  const uint32_t a_off = (uint32_t)((a_tok * NB_H128 * 8 + a_c) * 16);
  const uint32_t xs_off = (uint32_t)((a_tok * NB_H128) * 4);
  const int swz = a_c ^ (a_r & 7);

  if (load_a) {
    sm.pipe.a[0][a_r][swz] = BLD(ra, a_off, 0);
    if (a_c == 0) sm.pipe.xs[0][a_r] = __uint_as_float(BLD1(rxs, xs_off, 0));
  }
  {
    const uint32_t d = (uint32_t)tid;
    sm.pipe.lut[d] = (d <= 11u)
        ? (v4i){(int)(0x7c787470u - d * 0x08080808u), (int)(0x6c686000u - d * 0x08080800u), -1, 0}
        : (v4i){0, 0, 0, 0};
  }
  v4i wg = BLD(rw, (uint32_t)(lane * 16 + 256), V17_AW_CACHED);
  v4i wu = BLD(rw, (uint32_t)(lane * 16 + 1280), V17_AW_CACHED);
  uint32_t sg = (uint32_t)BLD1(rw, (uint32_t)(lane16 * 4), V17_AW_CACHED);
  uint32_t su = (uint32_t)BLD1(rw, (uint32_t)(lane16 * 4 + 64), V17_AW_CACHED);
  __syncthreads();

  v4f g0 = {0.f,0.f,0.f,0.f}, g1 = {0.f,0.f,0.f,0.f};
  v4f u0 = {0.f,0.f,0.f,0.f}, u1 = {0.f,0.f,0.f,0.f};

  auto run_k = [&](auto has_m1_tag) {
    constexpr bool M1 = decltype(has_m1_tag)::value;
    auto step_k128 = [&](int k128, bool prefetch) {
      const int cur = k128 & 1;
      const int nxt = cur ^ 1;
      v4i a_pf;
      float xs_pf = 0.f;
      if (prefetch && (M1 || a_r < 16)) {
        const uint32_t nk = (uint32_t)(k128 + 1);
        a_pf = BLD(ra, a_off + nk * 128u, 0);
        if (a_c == 0) xs_pf = __uint_as_float(BLD1(rxs, xs_off + nk * 4u, 0));
      }
      const uint32_t gmax = max(max(sg & 0xffu, (sg >> 8) & 0xffu), max((sg >> 16) & 0xffu, sg >> 24));
      const uint32_t umax = max(max(su & 0xffu, (su >> 8) & 0xffu), max((su >> 16) & 0xffu, su >> 24));
      const float fsg = (gmax >= 6u) ? __uint_as_float((gmax - 5u) << 23) : 0.f;
      const float fsu = (umax >= 6u) ? __uint_as_float((umax - 5u) << 23) : 0.f;

      v4f pg0 = {0.f,0.f,0.f,0.f}, pu0 = {0.f,0.f,0.f,0.f};
      v4f pg1 = {0.f,0.f,0.f,0.f}, pu1 = {0.f,0.f,0.f,0.f};
#pragma unroll
      for (int kh = 0; kh < 2; kh++) {
        const int r0 = lane16;
        const v4i a0 = sm.pipe.a[cur][r0][(kg * 2 + kh) ^ (r0 & 7)];
        const uint32_t dg_d0 = gmax - ((sg >> ((kh * 2 + 0) * 8)) & 0xffu);
        const v4i gl0 = sm.pipe.lut[dg_d0];
        const long dg0 = decode8_shifted((uint32_t)(wg[kh * 2 + 0] & gl0[2]), (uint32_t)gl0[0], (uint32_t)gl0[1]);
        const uint32_t du_d0 = umax - ((su >> ((kh * 2 + 0) * 8)) & 0xffu);
        const v4i ul0 = sm.pipe.lut[du_d0];
        const long du0 = decode8_shifted((uint32_t)(wu[kh * 2 + 0] & ul0[2]), (uint32_t)ul0[0], (uint32_t)ul0[1]);
        const uint32_t dg_d1 = gmax - ((sg >> ((kh * 2 + 1) * 8)) & 0xffu);
        const v4i gl1 = sm.pipe.lut[dg_d1];
        const long dg1 = decode8_shifted((uint32_t)(wg[kh * 2 + 1] & gl1[2]), (uint32_t)gl1[0], (uint32_t)gl1[1]);
        const uint32_t du_d1 = umax - ((su >> ((kh * 2 + 1) * 8)) & 0xffu);
        const v4i ul1 = sm.pipe.lut[du_d1];
        const long du1 = decode8_shifted((uint32_t)(wu[kh * 2 + 1] & ul1[2]), (uint32_t)ul1[0], (uint32_t)ul1[1]);
        if (kh == 1 && prefetch) {
          const int nk = k128 + 1;
          const uint32_t nblk  = (uint32_t)((nk >> 1) * 4352);
          const uint32_t nwsub = (uint32_t)((nk & 1) * 2048);
          const uint32_t nssub = (uint32_t)((nk & 1) * 128);
          wg = BLD(rw, nblk + nwsub + (uint32_t)(lane * 16 + 256), V17_AW_CACHED);
          wu = BLD(rw, nblk + nwsub + (uint32_t)(lane * 16 + 1280), V17_AW_CACHED);
          sg = (uint32_t)BLD1(rw, nblk + nssub + (uint32_t)(lane16 * 4), V17_AW_CACHED);
          su = (uint32_t)BLD1(rw, nblk + nssub + (uint32_t)(lane16 * 4 + 64), V17_AW_CACHED);
        }
        pg0 = mfma_fp8(v14_pack64(a0[0], a0[1]), dg0, pg0);
        pu0 = mfma_fp8(v14_pack64(a0[0], a0[1]), du0, pu0);
        pg0 = mfma_fp8(v14_pack64(a0[2], a0[3]), dg1, pg0);
        pu0 = mfma_fp8(v14_pack64(a0[2], a0[3]), du1, pu0);
        if constexpr (M1) {
          const int r1 = 16 + lane16;
          const v4i a1 = sm.pipe.a[cur][r1][(kg * 2 + kh) ^ (r1 & 7)];
          pg1 = mfma_fp8(v14_pack64(a1[0], a1[1]), dg0, pg1);
          pu1 = mfma_fp8(v14_pack64(a1[0], a1[1]), du0, pu1);
          pg1 = mfma_fp8(v14_pack64(a1[2], a1[3]), dg1, pg1);
          pu1 = mfma_fp8(v14_pack64(a1[2], a1[3]), du1, pu1);
        }
      }
      const v4f xsv0 = *reinterpret_cast<const v4f*>(&sm.pipe.xs[cur][kg * 4]);
      g0 += pg0 * (xsv0 * fsg);
      u0 += pu0 * (xsv0 * fsu);
      if constexpr (M1) {
        const v4f xsv1 = *reinterpret_cast<const v4f*>(&sm.pipe.xs[cur][16 + kg * 4]);
        g1 += pg1 * (xsv1 * fsg);
        u1 += pu1 * (xsv1 * fsu);
      }
      if (prefetch) {
        if (M1 || a_r < 16) {
          sm.pipe.a[nxt][a_r][swz] = a_pf;
          if (a_c == 0) sm.pipe.xs[nxt][a_r] = xs_pf;
        }
        __syncthreads();
      }
    };
#pragma unroll 1
    for (int k128 = 0; k128 < NB_H128 - 1; k128++) {
      step_k128(k128, true);
    }
    step_k128(NB_H128 - 1, false);
  };
  if (has_m1) {
    run_k(Tp8M1Tag<true>{});
  } else {
    run_k(Tp8M1Tag<false>{});
  }
  __syncthreads();

  const int pair_id = wave >> 1;
  const int ws_id   = wave & 1;
  const int n32     = n64 * 2 + pair_id;
  if (tid < cnt) sm.epi.slots[tid] = p.sorted_slots[beg + tid];
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int tok0 = kg * 4 + r;
    if (tok0 < cnt) {
      const float gv = g0[r];
      float ex;
      asm("v_exp_f32 %0, %1" : "=v"(ex) : "v"(-(gv * 1.44269504088896340736f)));
      sm.epi.act16[pair_id][tok0][ws_id * 16 + lane16] =
          (uint16_t)f2bf((gv * __builtin_amdgcn_rcpf(1.f + ex)) * u0[r]);
    }
    if (has_m1) {
      const int tok1 = 16 + kg * 4 + r;
      if (tok1 < cnt) {
        const float gv = g1[r];
        float ex;
        asm("v_exp_f32 %0, %1" : "=v"(ex) : "v"(-(gv * 1.44269504088896340736f)));
        sm.epi.act16[pair_id][tok1][ws_id * 16 + lane16] =
            (uint16_t)f2bf((gv * __builtin_amdgcn_rcpf(1.f + ex)) * u1[r]);
      }
    }
  }
  __syncthreads();

  const auto r_iq = rsrc(p.inter_q), r_is = rsrc(p.inter_s);
  const int col32 = lane & 31;
  const int half  = lane >> 5;
  const int kg_i  = col32 >> 3;
  const int r8    = col32 & 7;
  const uint32_t iq_col_off = (uint32_t)(((n32 >> 2) * 32 + (kg_i * 4 + (n32 & 3)) * 2 + r8) * 4);
  const int w_row0 = ws_id * 16;
  const int max_r = min(16, cnt - w_row0);

#pragma unroll 1
  for (int it = 0; it < 8; it++) {
    const int tok = it * 2 + half;
    if (tok >= max_r) break;
    const float act = bf2f(sm.epi.act16[pair_id][w_row0 + tok][col32]);
    const float am = v15_dpp_max32(fabsf(act));
    const float sc = fmaxf(am, 1e-10f) / 240.f;
    const float inv = 1.f / sc;
    const int slot = sm.epi.slots[w_row0 + tok];
    if (col32 == 0) {
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(sc), r_is, (uint32_t)(((size_t)slot * NB_I32 + n32) * 4), 0, 0);
    }
    const uint32_t q8 = __builtin_amdgcn_cvt_pk_fp8_f32(act * inv, 0.f, 0, false) & 0xffu;
    const uint32_t pk4 = v15_pack4_fp8_swizzle(q8);
    const uint32_t pk4_odd = __builtin_amdgcn_mov_dpp(pk4, 0x0b1, 0xf, 0xf, true);
    if (r8 == 0) {
      const v2u pk8 = {pk4, pk4_odd};
      __builtin_amdgcn_raw_buffer_store_b64(
          pk8, r_iq,
          (uint32_t)((size_t)slot * (NB_I128 * 32 * 4)) + iq_col_off, 0, 0);
    }
  }
}

template <bool V16_PAIR, int ATOMIC_MODE = 0>
__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))
__attribute__((amdgpu_waves_per_eu(4, 8)))
v17_dn_m32_tp8_lds_kernel(V17Params p) {
  constexpr int NB_I   = I / 128;      // 2 (TP8)
  constexpr int NB_I32 = I / 32;       // 8 (TP8)
  constexpr int N_N    = H / 128;      // 32

  const int nt = p.num_tiles[0];
  const int total_wgs = nt * N_N;
  const int pid = blockIdx.x;
  if (pid >= total_wgs) return;

  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int tile = sw_pid / N_N;
  const int nb   = sw_pid - tile * N_N;
  const int e   = p.tile_exp[tile];
  const int beg = p.tile_beg[tile];
  const int cnt = p.tile_cnt[tile];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;           // 0..3 -> n32 = nb*4 + wave
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int n32 = nb * 4 + wave;
  const int slot0 = p.sorted_slots[beg];

  const auto ra   = rsrc(p.inter_q);
  const auto ris  = rsrc(p.inter_s);
  const auto rws  = rsrc(p.w2_p);
  const auto rdst = rsrc(p.down);

  __shared__ union {
    struct {
      v4i a[2][32][8];         // 8192 B (both k128=0 and k128=1)
      float is[2][4][32];      // 1024 B
    } pipe;
    struct {
      uint16_t out[4][16][32]; // 4096 B
    } epi;
  } sm;
  __shared__ int sm_slots[32];
  __shared__ float sm_tw[32];

  const int a_r = tid >> 3;            // 0..31 (1 v4i/thread)
  const int a_c = tid & 7;
  const bool has_m1 = (cnt > 16);
  const bool load_a = has_m1 || (a_r < 16);
  const int a_sl = (a_r < cnt) ? p.sorted_slots[beg + a_r] : slot0;
  const uint32_t a_off = (uint32_t)((a_sl * NB_I * 8 + a_c) * 16);
  const uint32_t is_off = (uint32_t)(((size_t)a_sl * NB_I32) * 4);
  const int swz = a_c ^ (a_r & 7);

  if (a_c == 0 && a_r < cnt) {
    sm_slots[a_r] = a_sl;
    sm_tw[a_r] = p.tw[a_sl];
  }

  v4i a0_v, a1_v, is0_v, is1_v;
  if (load_a) {
    a0_v = BLD(ra, a_off, 0);
    a1_v = BLD(ra, a_off + 128u, 0);
    if (a_c == 0) {
      is0_v = BLD(ris, is_off, 0);
      is1_v = BLD(ris, is_off + 16u, 0);
    }
  }
  constexpr uint32_t PAIR_BYTES = (uint32_t)(NB_I * 2 * (1024 + 64));
  constexpr uint32_t TILE_BYTES = (uint32_t)(NB_I * (1024 + 64));
  constexpr uint32_t S0_OFF = (uint32_t)(NB_I * 2048);
  constexpr uint32_t S1_OFF = (uint32_t)(NB_I * 2048 + NB_I * 64);
  uint32_t soff0 = 0u, soff1 = 0u;
  if constexpr (V16_PAIR) {
    soff0 = (uint32_t)__builtin_amdgcn_readfirstlane(e * (H / 32) + n32) * PAIR_BYTES;
  } else {
    soff0 = (uint32_t)__builtin_amdgcn_readfirstlane(e * (H / 16) + n32 * 2) * TILE_BYTES;
    soff1 = soff0 + TILE_BYTES;
  }
  v4i w0, w1;
  uint32_t s0, s1;
  if constexpr (V16_PAIR) {
    w0 = __builtin_amdgcn_raw_buffer_load_b128(rws, (uint32_t)(lane * 16), soff0, V17_AW_CACHED);
    w1 = __builtin_amdgcn_raw_buffer_load_b128(rws, (uint32_t)(1024 + lane * 16), soff0, V17_AW_CACHED);
    s0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + (uint32_t)(lane16 * 4), soff0, V17_AW_CACHED);
    s1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + (uint32_t)(lane16 * 4), soff0, V17_AW_CACHED);
  } else {
    w0 = __builtin_amdgcn_raw_buffer_load_b128(rws, (uint32_t)(lane * 16), soff0, V17_AW_CACHED);
    w1 = __builtin_amdgcn_raw_buffer_load_b128(rws, (uint32_t)(lane * 16), soff1, V17_AW_CACHED);
    s0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024 + lane16 * 4), soff0, V17_AW_CACHED);
    s1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024 + lane16 * 4), soff1, V17_AW_CACHED);
  }
  if (load_a) {
    sm.pipe.a[0][a_r][swz] = a0_v;
    sm.pipe.a[1][a_r][swz] = a1_v;
    if (a_c == 0) {
      sm.pipe.is[0][0][a_r] = __int_as_float(is0_v[0]);
      sm.pipe.is[0][1][a_r] = __int_as_float(is0_v[1]);
      sm.pipe.is[0][2][a_r] = __int_as_float(is0_v[2]);
      sm.pipe.is[0][3][a_r] = __int_as_float(is0_v[3]);
      sm.pipe.is[1][0][a_r] = __int_as_float(is1_v[0]);
      sm.pipe.is[1][1][a_r] = __int_as_float(is1_v[1]);
      sm.pipe.is[1][2][a_r] = __int_as_float(is1_v[2]);
      sm.pipe.is[1][3][a_r] = __int_as_float(is1_v[3]);
    }
  }
  __syncthreads();

  v4f c0_0 = {0.f,0.f,0.f,0.f}, c0_1 = {0.f,0.f,0.f,0.f};
  v4f c1_0 = {0.f,0.f,0.f,0.f}, c1_1 = {0.f,0.f,0.f,0.f};

#pragma unroll 1
  for (int k128 = 0; k128 < NB_I; k128++) {
    v4i w0_pf = w0, w1_pf = w1;
    uint32_t s0_pf = s0, s1_pf = s1;
    if (k128 + 1 < NB_I) {
      const uint32_t nk = (uint32_t)(k128 + 1);
      if constexpr (V16_PAIR) {
        w0_pf = __builtin_amdgcn_raw_buffer_load_b128(rws, nk * 2048u + (uint32_t)(lane * 16), soff0, V17_AW_CACHED);
        w1_pf = __builtin_amdgcn_raw_buffer_load_b128(rws, nk * 2048u + 1024u + (uint32_t)(lane * 16), soff0, V17_AW_CACHED);
        s0_pf = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + (nk * 16u + (uint32_t)lane16) * 4u, soff0, V17_AW_CACHED);
        s1_pf = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + (nk * 16u + (uint32_t)lane16) * 4u, soff0, V17_AW_CACHED);
      } else {
        w0_pf = __builtin_amdgcn_raw_buffer_load_b128(rws, nk * 1024u + (uint32_t)(lane * 16), soff0, V17_AW_CACHED);
        w1_pf = __builtin_amdgcn_raw_buffer_load_b128(rws, nk * 1024u + (uint32_t)(lane * 16), soff1, V17_AW_CACHED);
        s0_pf = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024) + (nk * 16u + (uint32_t)lane16) * 4u, soff0, V17_AW_CACHED);
        s1_pf = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024) + (nk * 16u + (uint32_t)lane16) * 4u, soff1, V17_AW_CACHED);
      }
    }
#pragma unroll 1
    for (int kh = 0; kh < 2; kh++) {
      const uint32_t w0_lo = (kh == 0) ? (uint32_t)w0[0] : (uint32_t)w0[2];
      const uint32_t w0_hi = (kh == 0) ? (uint32_t)w0[1] : (uint32_t)w0[3];
      const uint32_t w1_lo = (kh == 0) ? (uint32_t)w1[0] : (uint32_t)w1[2];
      const uint32_t w1_hi = (kh == 0) ? (uint32_t)w1[1] : (uint32_t)w1[3];
      const int kb0 = kh * 2, kb1 = kb0 + 1;
      const float fs0_0 = __uint_as_float(((s0 >> (kb0 * 8)) & 0xffu) << 23);
      const float fs0_1 = __uint_as_float(((s0 >> (kb1 * 8)) & 0xffu) << 23);
      const float fs1_0 = __uint_as_float(((s1 >> (kb0 * 8)) & 0xffu) << 23);
      const float fs1_1 = __uint_as_float(((s1 >> (kb1 * 8)) & 0xffu) << 23);
      const long dw0_0 = decode8_preshuffled(w0_lo);
      const long dw0_1 = decode8_preshuffled(w0_hi);
      const long dw1_0 = decode8_preshuffled(w1_lo);
      const long dw1_1 = decode8_preshuffled(w1_hi);

      const int r0 = lane16;
      const v4i a0 = sm.pipe.a[k128][r0][(kg * 2 + kh) ^ (r0 & 7)];
      const v4f is0_0 = *reinterpret_cast<const v4f*>(&sm.pipe.is[k128][kb0][kg * 4]);
      const v4f is0_1 = *reinterpret_cast<const v4f*>(&sm.pipe.is[k128][kb1][kg * 4]);
      c0_0 += mfma_fp8(v14_pack64(a0[0], a0[1]), dw0_0, (v4f){0.f,0.f,0.f,0.f}) * (is0_0 * fs0_0);
      c1_0 += mfma_fp8(v14_pack64(a0[0], a0[1]), dw1_0, (v4f){0.f,0.f,0.f,0.f}) * (is0_0 * fs1_0);
      c0_0 += mfma_fp8(v14_pack64(a0[2], a0[3]), dw0_1, (v4f){0.f,0.f,0.f,0.f}) * (is0_1 * fs0_1);
      c1_0 += mfma_fp8(v14_pack64(a0[2], a0[3]), dw1_1, (v4f){0.f,0.f,0.f,0.f}) * (is0_1 * fs1_1);
      if (has_m1) {
        const int r1 = 16 + lane16;
        const v4i a1 = sm.pipe.a[k128][r1][(kg * 2 + kh) ^ (r1 & 7)];
        const v4f is1_0 = *reinterpret_cast<const v4f*>(&sm.pipe.is[k128][kb0][16 + kg * 4]);
        const v4f is1_1 = *reinterpret_cast<const v4f*>(&sm.pipe.is[k128][kb1][16 + kg * 4]);
        c0_1 += mfma_fp8(v14_pack64(a1[0], a1[1]), dw0_0, (v4f){0.f,0.f,0.f,0.f}) * (is1_0 * fs0_0);
        c1_1 += mfma_fp8(v14_pack64(a1[0], a1[1]), dw1_0, (v4f){0.f,0.f,0.f,0.f}) * (is1_0 * fs1_0);
        c0_1 += mfma_fp8(v14_pack64(a1[2], a1[3]), dw0_1, (v4f){0.f,0.f,0.f,0.f}) * (is1_1 * fs0_1);
        c1_1 += mfma_fp8(v14_pack64(a1[2], a1[3]), dw1_1, (v4f){0.f,0.f,0.f,0.f}) * (is1_1 * fs1_1);
      }
    }
    w0 = w0_pf; w1 = w1_pf; s0 = s0_pf; s1 = s1_pf;
  }
  __syncthreads();

  const int col_off = n32 * 32;
  const int row16_st = lane >> 2;
  const int grp4_st  = lane & 3;
  const auto racc = rsrc(p.acc_f32);
  auto emit16 = [&](int r_off, v4f a0, v4f a1) {
    if constexpr (ATOMIC_MODE == 3) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row16 = kg * 4 + r;
        if (r_off + row16 < cnt) {
          const float rwgt = sm_tw[r_off + row16] * 0.25f;
          sm.epi.out[wave][row16][lane16]      = __builtin_bit_cast(uint16_t, (_Float16)(a0[r] * rwgt));
          sm.epi.out[wave][row16][16 + lane16] = __builtin_bit_cast(uint16_t, (_Float16)(a1[r] * rwgt));
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      const int col16 = lane & 15;
      const int r_grp = lane >> 4;
      const uint32_t col_byte = (uint32_t)((col_off + col16 * 2) * 2);
#pragma unroll
      for (int it = 0; it < 4; it++) {
        const int row16 = it * 4 + r_grp;
        if (r_off + row16 < cnt) {
          const int tok = sm_slots[r_off + row16] >> 3;
          const v2h pk = *reinterpret_cast<const v2h*>(&sm.epi.out[wave][row16][col16 * 2]);
          __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_v2f16(
              pk, racc, (uint32_t)((size_t)tok * (H * 2)) + col_byte, 0, 0);
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    } else {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row16 = kg * 4 + r;
        if (r_off + row16 < cnt) {
          const float rwgt = sm_tw[r_off + row16];
          sm.epi.out[wave][row16][lane16]      = (uint16_t)f2bf(a0[r] * rwgt);
          sm.epi.out[wave][row16][16 + lane16] = (uint16_t)f2bf(a1[r] * rwgt);
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      if (r_off + row16_st < cnt) {
        const int sl = sm_slots[r_off + row16_st];
        const v4i v = *reinterpret_cast<const v4i*>(&sm.epi.out[wave][row16_st][grp4_st * 8]);
        __builtin_amdgcn_raw_buffer_store_b128(
            v, rdst, (uint32_t)(((size_t)sl * H + (size_t)col_off + grp4_st * 8) * 2), 0, 2);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
  };
  emit16(0,  c0_0, c1_0);
  if (has_m1) emit16(16, c0_1, c1_1);
}

// V17 DN M_BLK=32, N_BLK=128 (512T = 8 waves = 2 M-waves (16 rows each) x 4 N-waves (32 cols each)):
// 80 VGPRs -> 6 waves/EU, 0 spills, ZERO __syncthreads inside K-loop, L1-shared W across both M-waves!
template <bool V16_PAIR, int ATOMIC_MODE>
__device__ __forceinline__ void v17_dn_m32_impl(const V17Params& p) {
  constexpr int NB_I = I / 128;      // 4 (TP4) or 2 (TP8)
  constexpr int NB_I32 = I / 32;     // 16 (TP4) or 8 (TP8)
  constexpr int N_N = H / 128;       // 32

  const int nt = p.num_tiles[0];
  const int total_wgs = nt * N_N;
  const int pid = blockIdx.x;
  if (pid >= total_wgs) return;

  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int tile = sw_pid / N_N;
  const int nb   = sw_pid - tile * N_N;

  const int e   = p.tile_exp[tile];
  const int beg = p.tile_beg[tile];
  const int cnt = p.tile_cnt[tile];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;         // 0..7
  const int m_w  = wave >> 2;        // 0 -> rows 0..15, 1 -> rows 16..31
  const int n_w  = wave & 3;         // 0..3 -> n32 = nb*4 + n_w
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;

  const int row_base = m_w * 16;
  if (row_base >= cnt) return;

  const int slot0 = p.sorted_slots[beg + row_base];
  const int my_sl = (row_base + lane16 < cnt) ? p.sorted_slots[beg + row_base + lane16] : -1;
  const int safe_sl = (my_sl >= 0) ? my_sl : slot0;
  const int n32 = nb * 4 + n_w;

  const auto ra   = rsrc(p.inter_q);
  const auto ris  = rsrc(p.inter_s);
  const auto rws  = rsrc(p.w2_p);

  uint32_t s_all0 = 0u, s_all1 = 0u;
  uint32_t soff0 = 0u, soff1 = 0u;
  if constexpr (V16_PAIR) {
    constexpr uint32_t PAIR_BYTES = (uint32_t)(NB_I * 2 * (1024 + 64));
    constexpr uint32_t S0_OFF = (uint32_t)(NB_I * 2048);
    constexpr uint32_t S1_OFF = (uint32_t)(NB_I * 2048 + NB_I * 64);
    soff0 = (uint32_t)__builtin_amdgcn_readfirstlane(e * (H / 32) + n32) * PAIR_BYTES;
    if constexpr (NB_I <= 4) {
      if (NB_I == 4 || lane < NB_I * 16) {
        s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + (uint32_t)(lane * 4), soff0, V17_AW_CACHED);
        s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + (uint32_t)(lane * 4), soff0, V17_AW_CACHED);
      }
    }
  } else {
    constexpr uint32_t TILE_BYTES = (uint32_t)(NB_I * (1024 + 64));
    soff0 = (uint32_t)__builtin_amdgcn_readfirstlane(e * (H / 16) + n32 * 2) * TILE_BYTES;
    soff1 = soff0 + TILE_BYTES;
    if constexpr (NB_I <= 4) {
      if (NB_I == 4 || lane < NB_I * 16) {
        s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024 + lane * 4), soff0, V17_AW_CACHED);
        s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024 + lane * 4), soff1, V17_AW_CACHED);
      }
    }
  }

  v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int k128 = 0; k128 < NB_I; k128++) {
    if constexpr (NB_I > 4) {
      if ((k128 & 3) == 0) {
        const uint32_t sgrp = (uint32_t)((k128 >> 2) * 64 + lane) * 4u;
        if constexpr (V16_PAIR) {
          s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 2048) + sgrp, soff0, V17_AW_CACHED);
          s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 2048 + NB_I * 64) + sgrp, soff0, V17_AW_CACHED);
        } else {
          s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024) + sgrp, soff0, V17_AW_CACHED);
          s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024) + sgrp, soff1, V17_AW_CACHED);
        }
      }
    }
    v4i w0, w1;
    if constexpr (V16_PAIR) {
      const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
      w0 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase, soff0, V17_AW_CACHED);
      w1 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase + 1024u, soff0, V17_AW_CACHED);
    } else {
      const uint32_t wbase = (uint32_t)(k128 * 1024 + lane * 16);
      w0 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase, soff0, V17_AW_CACHED);
      w1 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase, soff1, V17_AW_CACHED);
    }
    const uint32_t aoff = (uint32_t)(((safe_sl * NB_I + k128) * 4 + kg) * 32);
    const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
    const v4i isc_v = BLD(ris, (uint32_t)(((size_t)safe_sl * NB_I32 + k128 * 4) * 4), 0);
    const long ak[4] = {v14_pack64(a01[0], a01[1]), v14_pack64(a01[2], a01[3]),
                        v14_pack64(a23[0], a23[1]), v14_pack64(a23[2], a23[3])};
    const float i0 = __int_as_float(isc_v[0]), i1 = __int_as_float(isc_v[1]);
    const float i2 = __int_as_float(isc_v[2]), i3 = __int_as_float(isc_v[3]);
    const int sbase = (k128 & 3) * 16 + kg * 4;
    {
      uint32_t su_r[4];
#pragma unroll
      for (int r = 0; r < 4; r++) su_r[r] = (uint32_t)__shfl(s_all0, sbase + r);
      const v4f c0 = mfma_fp8(decode8_preshuffled((uint32_t)w0[0]), ak[0], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c1 = mfma_fp8(decode8_preshuffled((uint32_t)w0[1]), ak[1], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c2 = mfma_fp8(decode8_preshuffled((uint32_t)w0[2]), ak[2], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c3 = mfma_fp8(decode8_preshuffled((uint32_t)w0[3]), ak[3], (v4f){0.f, 0.f, 0.f, 0.f});
#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc0[r] += c0[r] * (v15_e8m0_kb0(su_r[r]) * i0) + c1[r] * (v14_e8m0_fast(su_r[r], 1) * i1)
                 + c2[r] * (v14_e8m0_fast(su_r[r], 2) * i2) + c3[r] * (v14_e8m0_fast(su_r[r], 3) * i3);
      }
    }
    {
      uint32_t su_r[4];
#pragma unroll
      for (int r = 0; r < 4; r++) su_r[r] = (uint32_t)__shfl(s_all1, sbase + r);
      const v4f c0 = mfma_fp8(decode8_preshuffled((uint32_t)w1[0]), ak[0], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c1 = mfma_fp8(decode8_preshuffled((uint32_t)w1[1]), ak[1], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c2 = mfma_fp8(decode8_preshuffled((uint32_t)w1[2]), ak[2], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c3 = mfma_fp8(decode8_preshuffled((uint32_t)w1[3]), ak[3], (v4f){0.f, 0.f, 0.f, 0.f});
#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc1[r] += c0[r] * (v15_e8m0_kb0(su_r[r]) * i0) + c1[r] * (v14_e8m0_fast(su_r[r], 1) * i1)
                 + c2[r] * (v14_e8m0_fast(su_r[r], 2) * i2) + c3[r] * (v14_e8m0_fast(su_r[r], 3) * i3);
      }
    }
  }

  if constexpr (ATOMIC_MODE == 3) {
    // Wave-local LDS transpose to pack contiguous 32 cols per row -> 100% coalesced 4-lane/row atomic_pk_add_f16!
    // Each lane in (grp16 = lane & 15) holds 2 FP16s (cols grp16*2, grp16*2+1) for row = lane >> 4 (4 rows/iter x 4 iters = 16 rows).
    __shared__ v2h sm_f16[8][16][16];
    if (my_sl >= 0) {
      const float rwgt = p.tw[my_sl] * 0.25f;
      sm_f16[wave][lane16][kg * 2 + 0]     = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(acc0[0] * rwgt, acc0[1] * rwgt));
      sm_f16[wave][lane16][kg * 2 + 1]     = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(acc0[2] * rwgt, acc0[3] * rwgt));
      sm_f16[wave][lane16][8 + kg * 2 + 0] = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(acc1[0] * rwgt, acc1[1] * rwgt));
      sm_f16[wave][lane16][8 + kg * 2 + 1] = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(acc1[2] * rwgt, acc1[3] * rwgt));
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const auto racc = rsrc(p.acc_f32);
    const int col16 = lane & 15;
    const int r_grp = lane >> 4;  // 0..3
    const uint32_t col_byte = (uint32_t)((n32 * 32 + col16 * 2) * 2);
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const int row16 = it * 4 + r_grp;
      if (row_base + row16 < cnt) {
        const int tok = p.sorted_slots[beg + row_base + row16] >> 3;
        const v2h pk = sm_f16[wave][row16][col16];
        __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_v2f16(
            pk, racc, (uint32_t)((size_t)tok * (H * 2)) + col_byte, 0, 0);
      }
    }
  } else {
    const auto rdst = rsrc(p.down);
    __shared__ uint32_t sm_out[8][16][16];
    if (my_sl >= 0) {
      const float rwgt = p.tw[my_sl];
      sm_out[wave][lane16][kg * 2 + 0]     = f2bf(acc0[0] * rwgt) | (f2bf(acc0[1] * rwgt) << 16);
      sm_out[wave][lane16][kg * 2 + 1]     = f2bf(acc0[2] * rwgt) | (f2bf(acc0[3] * rwgt) << 16);
      sm_out[wave][lane16][8 + kg * 2 + 0] = f2bf(acc1[0] * rwgt) | (f2bf(acc1[1] * rwgt) << 16);
      sm_out[wave][lane16][8 + kg * 2 + 1] = f2bf(acc1[2] * rwgt) | (f2bf(acc1[3] * rwgt) << 16);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const int row16 = lane >> 2;
    const int grp4  = lane & 3;
    if (row_base + row16 < cnt) {
      const int sl = p.sorted_slots[beg + row_base + row16];
      const v4i v = *reinterpret_cast<const v4i*>(&sm_out[wave][row16][grp4 * 4]);
      __builtin_amdgcn_raw_buffer_store_b128(
          v, rdst, (uint32_t)(((size_t)sl * H + (size_t)n32 * 32 + grp4 * 8) * 2), 0, 2);
    }
  }
}

template <bool V16_PAIR>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 8)))
v17_dn_m32_kernel(V17Params p) {
  v17_dn_m32_impl<V16_PAIR, 0>(p);
}

template <bool V16_PAIR>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 8)))
v17_dn_m32_f16_atomic_kernel(V17Params p) {
  v17_dn_m32_impl<V16_PAIR, 3>(p);
}

// V17 DN M_BLK=16: 256 threads = 4 waves x 2 n16 = 128 output cols per WG (32 WGs per tile).
// Template parameter V16_PAIR selects w2_p layout (1 = v16 pair, 0 = v14 contiguous).
template <bool V16_PAIR, int ATOMIC_MODE>
__device__ __forceinline__ void v17_dn_m16_impl(const V17Params& p) {
  constexpr int NB_I = I / 128;      // 4 (TP4) or 2 (TP8)
  constexpr int NB_I32 = I / 32;     // 16 (TP4) or 8 (TP8)
  constexpr int N_N = H / 128;       // 32

  const int nt = p.num_tiles[0];
  const int total_wgs = nt * N_N;
  const int pid = blockIdx.x;
  if (pid >= total_wgs) return;

  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int tile = sw_pid / N_N;
  const int nb   = sw_pid - tile * N_N;

  const int e   = p.tile_exp[tile];
  const int beg = p.tile_beg[tile];
  const int cnt = p.tile_cnt[tile];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;
  const int n32 = nb * 4 + wave;

  const int slot0 = p.sorted_slots[beg];
  const int my_slot = (lane16 < cnt) ? p.sorted_slots[beg + lane16] : -1;
  const int safe_slot = (my_slot >= 0) ? my_slot : slot0;

  const auto ra   = rsrc(p.inter_q);
  const auto ris  = rsrc(p.inter_s);
  const auto rws  = rsrc(p.w2_p);

  uint32_t s_all0 = 0u, s_all1 = 0u;
  uint32_t soff0 = 0u, soff1 = 0u;
  if constexpr (V16_PAIR) {
    constexpr uint32_t PAIR_BYTES = (uint32_t)(NB_I * 2 * (1024 + 64));
    constexpr uint32_t S0_OFF = (uint32_t)(NB_I * 2048);
    constexpr uint32_t S1_OFF = (uint32_t)(NB_I * 2048 + NB_I * 64);
    soff0 = (uint32_t)__builtin_amdgcn_readfirstlane(e * (H / 32) + n32) * PAIR_BYTES;
    if constexpr (NB_I <= 4) {
      if (NB_I == 4 || lane < NB_I * 16) {
        s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + (uint32_t)(lane * 4), soff0, V17_AW);
        s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + (uint32_t)(lane * 4), soff0, V17_AW);
      }
    }
  } else {
    constexpr uint32_t TILE_BYTES = (uint32_t)(NB_I * (1024 + 64));
    soff0 = (uint32_t)__builtin_amdgcn_readfirstlane(e * (H / 16) + n32 * 2) * TILE_BYTES;
    soff1 = soff0 + TILE_BYTES;
    if constexpr (NB_I <= 4) {
      if (NB_I == 4 || lane < NB_I * 16) {
        s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024 + lane * 4), soff0, V17_AW);
        s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024 + lane * 4), soff1, V17_AW);
      }
    }
  }

  v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int k128 = 0; k128 < NB_I; k128++) {
    if constexpr (NB_I > 4) {
      if ((k128 & 3) == 0) {
        const uint32_t sgrp = (uint32_t)((k128 >> 2) * 64 + lane) * 4u;
        if constexpr (V16_PAIR) {
          s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 2048) + sgrp, soff0, V17_AW);
          s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 2048 + NB_I * 64) + sgrp, soff0, V17_AW);
        } else {
          s_all0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024) + sgrp, soff0, V17_AW);
          s_all1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024) + sgrp, soff1, V17_AW);
        }
      }
    }
    v4i w0, w1;
    if constexpr (V16_PAIR) {
      const uint32_t wbase = (uint32_t)(k128 * 2048 + lane * 16);
      w0 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase, soff0, V17_AW);
      w1 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase + 1024u, soff0, V17_AW);
    } else {
      const uint32_t wbase = (uint32_t)(k128 * 1024 + lane * 16);
      w0 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase, soff0, V17_AW);
      w1 = __builtin_amdgcn_raw_buffer_load_b128(rws, wbase, soff1, V17_AW);
    }
    const uint32_t aoff = (uint32_t)(((safe_slot * NB_I + k128) * 4 + kg) * 32);
    const v4i a01 = BLD(ra, aoff, 0), a23 = BLD(ra, aoff + 16, 0);
    const v4i isc_v = BLD(ris, (uint32_t)(((size_t)safe_slot * NB_I32 + k128 * 4) * 4), 0);
    const long ak[4] = {v14_pack64(a01[0], a01[1]), v14_pack64(a01[2], a01[3]),
                        v14_pack64(a23[0], a23[1]), v14_pack64(a23[2], a23[3])};
    const float i0 = __int_as_float(isc_v[0]), i1 = __int_as_float(isc_v[1]);
    const float i2 = __int_as_float(isc_v[2]), i3 = __int_as_float(isc_v[3]);
    const int sbase = (k128 & 3) * 16 + kg * 4;
    {
      uint32_t su_r[4];
#pragma unroll
      for (int r = 0; r < 4; r++) su_r[r] = (uint32_t)__shfl(s_all0, sbase + r);
      const v4f c0 = mfma_fp8(decode8_preshuffled((uint32_t)w0[0]), ak[0], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c1 = mfma_fp8(decode8_preshuffled((uint32_t)w0[1]), ak[1], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c2 = mfma_fp8(decode8_preshuffled((uint32_t)w0[2]), ak[2], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c3 = mfma_fp8(decode8_preshuffled((uint32_t)w0[3]), ak[3], (v4f){0.f, 0.f, 0.f, 0.f});
#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc0[r] += c0[r] * (v15_e8m0_kb0(su_r[r]) * i0) + c1[r] * (v14_e8m0_fast(su_r[r], 1) * i1)
                 + c2[r] * (v14_e8m0_fast(su_r[r], 2) * i2) + c3[r] * (v14_e8m0_fast(su_r[r], 3) * i3);
      }
    }
    {
      uint32_t su_r[4];
#pragma unroll
      for (int r = 0; r < 4; r++) su_r[r] = (uint32_t)__shfl(s_all1, sbase + r);
      const v4f c0 = mfma_fp8(decode8_preshuffled((uint32_t)w1[0]), ak[0], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c1 = mfma_fp8(decode8_preshuffled((uint32_t)w1[1]), ak[1], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c2 = mfma_fp8(decode8_preshuffled((uint32_t)w1[2]), ak[2], (v4f){0.f, 0.f, 0.f, 0.f});
      const v4f c3 = mfma_fp8(decode8_preshuffled((uint32_t)w1[3]), ak[3], (v4f){0.f, 0.f, 0.f, 0.f});
#pragma unroll
      for (int r = 0; r < 4; r++) {
        acc1[r] += c0[r] * (v15_e8m0_kb0(su_r[r]) * i0) + c1[r] * (v14_e8m0_fast(su_r[r], 1) * i1)
                 + c2[r] * (v14_e8m0_fast(su_r[r], 2) * i2) + c3[r] * (v14_e8m0_fast(su_r[r], 3) * i3);
      }
    }
  }

  if constexpr (ATOMIC_MODE == 3) {
    __shared__ v2h sm_f16[4][16][16];
    if (my_slot >= 0) {
      const float rwgt = p.tw[my_slot] * 0.25f;
      sm_f16[wave][lane16][kg * 2 + 0]     = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(acc0[0] * rwgt, acc0[1] * rwgt));
      sm_f16[wave][lane16][kg * 2 + 1]     = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(acc0[2] * rwgt, acc0[3] * rwgt));
      sm_f16[wave][lane16][8 + kg * 2 + 0] = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(acc1[0] * rwgt, acc1[1] * rwgt));
      sm_f16[wave][lane16][8 + kg * 2 + 1] = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(acc1[2] * rwgt, acc1[3] * rwgt));
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const auto racc = rsrc(p.acc_f32);
    const int col16 = lane & 15;
    const int r_grp = lane >> 4;
    const uint32_t col_byte = (uint32_t)((n32 * 32 + col16 * 2) * 2);
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const int row16 = it * 4 + r_grp;
      if (row16 < cnt) {
        const int tok = p.sorted_slots[beg + row16] >> 3;
        const v2h pk = sm_f16[wave][row16][col16];
        __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_v2f16(
            pk, racc, (uint32_t)((size_t)tok * (H * 2)) + col_byte, 0, 0);
      }
    }
  } else if (my_slot >= 0) {
      const auto rdst = rsrc(p.down);
      const float rwgt = p.tw[my_slot];
      const uint32_t p00 = f2bf(acc0[0] * rwgt) | (f2bf(acc0[1] * rwgt) << 16);
      const uint32_t p01 = f2bf(acc0[2] * rwgt) | (f2bf(acc0[3] * rwgt) << 16);
      const uint32_t p10 = f2bf(acc1[0] * rwgt) | (f2bf(acc1[1] * rwgt) << 16);
      const uint32_t p11 = f2bf(acc1[2] * rwgt) | (f2bf(acc1[3] * rwgt) << 16);
      __builtin_amdgcn_raw_buffer_store_b64((v2u){p00, p01}, rdst, (uint32_t)(((size_t)my_slot * H + (n32 * 2) * 16 + kg * 4) * 2), 0, 2);
      __builtin_amdgcn_raw_buffer_store_b64((v2u){p10, p11}, rdst, (uint32_t)(((size_t)my_slot * H + (n32 * 2 + 1) * 16 + kg * 4) * 2), 0, 2);
    }
}

template <bool V16_PAIR>
__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))
__attribute__((amdgpu_waves_per_eu(6, 8)))
v17_dn_m16_kernel(V17Params p) {
  v17_dn_m16_impl<V16_PAIR, 0>(p);
}

template <bool V16_PAIR>
__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))
__attribute__((amdgpu_waves_per_eu(6, 8)))
v17_dn_m16_f16_atomic_kernel(V17Params p) {
  v17_dn_m16_impl<V16_PAIR, 3>(p);
}

// V17 DN M_BLK=64: 256 threads = 4 waves = 2 M-waves x 2 N-waves!
// Output tile per WG: 64 rows x 64 cols (N_N = 64 WGs per tile -> 2x occupancy!).
// V17 DN M_BLK=64, N_BLK=128 (256T = 4 waves = 2 M-waves (32 rows = 2 m16) x 2 N-waves (64 cols = 4 n16)):
// High-throughput prefill DN design (M > 1024): M_BLK=64, N_BLK=256, 512T (1 M-wave x 8 N-waves, <=128 VGPRs, 0 spills -> 16 waves/CU!):
//   - Coalesced 128B double-buffered inter_q + transposed inter_s[2][4][64] in LDS (18.4 KB -> 2 WGs/CU = 16 waves/CU, 8x A reuse!)
//   - N_BLK=256 cuts WGs/tile in half (16 vs 32 -> 2x less inter_q traffic!)
//   - A*B transposed MFMA: 1 E8M0 scale unpack per (wave, kb) + 1:4 decode:MFMA ratio
//   - Wave-local LDS epilogue transpose + preloaded slots/tw -> 100% coalesced 128-bit streaming stores!
union V17Dn64Lds {
  struct {
    v4i a[2][64][8];
    float is[2][4][64];
  } pipe;
  struct {
    uint16_t out[8][16][32];
    int slots[64];
    float tw_s[64];
  } epi;
};

template <int MG, bool V16_PAIR, int ATOMIC_MODE, int AW_HINT>
__device__ __forceinline__ void v17_dn_m64_tile(const V17Params&, V17Dn64Lds&, int, int, int, int);

template <bool V16_PAIR, int ATOMIC_MODE, int AW_HINT>
__device__ __forceinline__ void v17_dn_m64_impl(const V17Params& p) {
  constexpr int N_N    = H / 256;      // 16

  const int nt = p.num_tiles[0];
  const int total_wgs = nt * N_N;
  const int pid = blockIdx.x;
  if (pid >= total_wgs) return;

  if constexpr (AW_HINT == V17_AW_STREAM) {
    if (p.yield_flag != nullptr) {
      if (threadIdx.x == 0) {
        uint32_t yv = 0u;
        asm volatile("global_load_dword %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)"
                     : "=v"(yv) : "v"(p.yield_flag) : "memory");
        if (yv != 0u) {
          const uint64_t yt0 = __builtin_amdgcn_s_memrealtime();
          while (yv != 0u && (__builtin_amdgcn_s_memrealtime() - yt0) < 2500000ULL) {
            __builtin_amdgcn_s_sleep(32);
            asm volatile("global_load_dword %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)"
                         : "=v"(yv) : "v"(p.yield_flag) : "memory");
          }
        }
      }
      __syncthreads();
    }
  }

  const int xcd = pid & 7, loc = pid >> 3;
  const int sw_pid = xcd * (total_wgs >> 3) + min(xcd, total_wgs & 7) + loc;
  const int tile = sw_pid / N_N;
  const int nb   = sw_pid - tile * N_N;
  const int e   = p.tile_exp[tile];
  const int beg = p.tile_beg[tile];
  const int cnt = p.tile_cnt[tile];
  __shared__ V17Dn64Lds sm;
  const int mg = (cnt + 15) >> 4;
  switch (mg) {
    case 1: return v17_dn_m64_tile<1,V16_PAIR,ATOMIC_MODE,AW_HINT>(p, sm, nb, e, beg, cnt);
    case 2: return v17_dn_m64_tile<2,V16_PAIR,ATOMIC_MODE,AW_HINT>(p, sm, nb, e, beg, cnt);
    case 3: return v17_dn_m64_tile<3,V16_PAIR,ATOMIC_MODE,AW_HINT>(p, sm, nb, e, beg, cnt);
    case 4: return v17_dn_m64_tile<4,V16_PAIR,ATOMIC_MODE,AW_HINT>(p, sm, nb, e, beg, cnt);
  }
}

template <int MG, bool V16_PAIR, int ATOMIC_MODE, int AW_HINT>
__device__ __forceinline__ void v17_dn_m64_tile(const V17Params& p, V17Dn64Lds& sm,
                                               int nb, int e, int beg, int cnt) {
  constexpr int NB_I = I / 128, NB_I32 = I / 32;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;           // 0..7 -> owns one n32 pair = nb*8 + wave
  const int lane = tid & 63;
  const int lane16 = lane & 15;
  const int kg = lane >> 4;

  const int n32 = nb * 8 + wave;

  const auto ra   = rsrc(p.inter_q);
  const auto ris  = rsrc(p.inter_s);
  const auto rws  = rsrc(p.w2_p);
  const auto rdst = rsrc(p.down);

  const int a_r = tid >> 3;
  const int a_c = tid & 7;
  const int a_sl = a_r < cnt ? p.sorted_slots[beg + a_r] : 0;
  const uint32_t a_base_off = a_r < cnt ? (uint32_t)((a_sl * NB_I * 8 + a_c) * 16) : 0x80000000u;
  const uint32_t is_base_off = a_r < cnt ? (uint32_t)(a_sl * NB_I32 * 4) : 0x80000000u;
  const int a_c_swz = a_c ^ (a_r & 7);

  sm.pipe.a[0][a_r][a_c_swz] = BLD(ra, a_base_off, 0);
  if (a_c == 0) {
    const v4i isv = BLD(ris, is_base_off, 0);
    sm.pipe.is[0][0][a_r] = __int_as_float(isv[0]);
    sm.pipe.is[0][1][a_r] = __int_as_float(isv[1]);
    sm.pipe.is[0][2][a_r] = __int_as_float(isv[2]);
    sm.pipe.is[0][3][a_r] = __int_as_float(isv[3]);
  }
  constexpr uint32_t PAIR_BYTES = (uint32_t)(NB_I * 2 * (1024 + 64));
  constexpr uint32_t TILE_BYTES = (uint32_t)(NB_I * (1024 + 64));
  constexpr uint32_t S0_OFF = (uint32_t)(NB_I * 2048);
  constexpr uint32_t S1_OFF = (uint32_t)(NB_I * 2048 + NB_I * 64);
  uint32_t soff0 = 0u, soff1 = 0u;
  if constexpr (V16_PAIR) {
    soff0 = (uint32_t)__builtin_amdgcn_readfirstlane(e * (H / 32) + n32) * PAIR_BYTES;
  } else {
    soff0 = (uint32_t)__builtin_amdgcn_readfirstlane(e * (H / 16) + n32 * 2) * TILE_BYTES;
    soff1 = soff0 + TILE_BYTES;
  }

  v4i w0, w1;
  uint32_t s0, s1;
  if constexpr (V16_PAIR) {
    w0 = __builtin_amdgcn_raw_buffer_load_b128(rws, (uint32_t)(lane * 16), soff0, AW_HINT);
    w1 = __builtin_amdgcn_raw_buffer_load_b128(rws, (uint32_t)(1024 + lane * 16), soff0, AW_HINT);
    s0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + (uint32_t)(lane16 * 4), soff0, AW_HINT);
    s1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + (uint32_t)(lane16 * 4), soff0, AW_HINT);
  } else {
    w0 = __builtin_amdgcn_raw_buffer_load_b128(rws, (uint32_t)(lane * 16), soff0, AW_HINT);
    w1 = __builtin_amdgcn_raw_buffer_load_b128(rws, (uint32_t)(lane * 16), soff1, AW_HINT);
    s0 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024 + lane16 * 4), soff0, AW_HINT);
    s1 = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024 + lane16 * 4), soff1, AW_HINT);
  }
  __syncthreads();

  v4f c0[MG]{}, c1[MG]{};

#pragma unroll 1
  for (int k128 = 0; k128 < NB_I; k128++) {
    const int cur = k128 & 1;
    const int nxt = cur ^ 1;

    v4i a_pf{}, is_pf{};
    v4i w0_pf = w0, w1_pf = w1;
    uint32_t s0_pf = s0, s1_pf = s1;
    if (k128 + 1 < NB_I) {
      const uint32_t nk = (uint32_t)(k128 + 1);
      a_pf = BLD(ra, a_base_off + nk * 128u, 0);
      if (a_c == 0) is_pf = BLD(ris, is_base_off + nk * 16u, 0);
      if constexpr (V16_PAIR) {
        w0_pf = __builtin_amdgcn_raw_buffer_load_b128(rws, nk * 2048u + (uint32_t)(lane * 16), soff0, AW_HINT);
        w1_pf = __builtin_amdgcn_raw_buffer_load_b128(rws, nk * 2048u + 1024u + (uint32_t)(lane * 16), soff0, AW_HINT);
        s0_pf = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S0_OFF + (nk * 16u + (uint32_t)lane16) * 4u, soff0, AW_HINT);
        s1_pf = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, S1_OFF + (nk * 16u + (uint32_t)lane16) * 4u, soff0, AW_HINT);
      } else {
        w0_pf = __builtin_amdgcn_raw_buffer_load_b128(rws, nk * 1024u + (uint32_t)(lane * 16), soff0, AW_HINT);
        w1_pf = __builtin_amdgcn_raw_buffer_load_b128(rws, nk * 1024u + (uint32_t)(lane * 16), soff1, AW_HINT);
        s0_pf = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024) + (nk * 16u + (uint32_t)lane16) * 4u, soff0, AW_HINT);
        s1_pf = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(rws, (uint32_t)(NB_I * 1024) + (nk * 16u + (uint32_t)lane16) * 4u, soff1, AW_HINT);
      }
    }

#pragma unroll
    for (int kh = 0; kh < 2; kh++) {
      const uint32_t w0_lo = (kh == 0) ? (uint32_t)w0[0] : (uint32_t)w0[2];
      const uint32_t w0_hi = (kh == 0) ? (uint32_t)w0[1] : (uint32_t)w0[3];
      const uint32_t w1_lo = (kh == 0) ? (uint32_t)w1[0] : (uint32_t)w1[2];
      const uint32_t w1_hi = (kh == 0) ? (uint32_t)w1[1] : (uint32_t)w1[3];
      const int kb0 = kh * 2, kb1 = kb0 + 1;
      const float fs0_0 = __uint_as_float(((s0 >> (kb0 * 8)) & 0xffu) << 23);
      const float fs0_1 = __uint_as_float(((s0 >> (kb1 * 8)) & 0xffu) << 23);
      const float fs1_0 = __uint_as_float(((s1 >> (kb0 * 8)) & 0xffu) << 23);
      const float fs1_1 = __uint_as_float(((s1 >> (kb1 * 8)) & 0xffu) << 23);
      const long dw0_0 = decode8_preshuffled(w0_lo);
      const long dw0_1 = decode8_preshuffled(w0_hi);
      const long dw1_0 = decode8_preshuffled(w1_lo);
      const long dw1_1 = decode8_preshuffled(w1_hi);

#pragma unroll
      for (int m = 0; m < MG; ++m) {
        const v4i a = sm.pipe.a[cur][m * 16 + lane16][(kg * 2 + kh) ^ (lane16 & 7)];
        const long lo = v14_pack64(a[0], a[1]), hi = v14_pack64(a[2], a[3]);
        const v4f is0 = *reinterpret_cast<const v4f*>(&sm.pipe.is[cur][kb0][m * 16 + kg * 4]);
        const v4f is1 = *reinterpret_cast<const v4f*>(&sm.pipe.is[cur][kb1][m * 16 + kg * 4]);
        c0[m] += mfma_fp8(lo, dw0_0, v4f{}) * (is0 * fs0_0);
        c1[m] += mfma_fp8(lo, dw1_0, v4f{}) * (is0 * fs1_0);
        c0[m] += mfma_fp8(hi, dw0_1, v4f{}) * (is1 * fs0_1);
        c1[m] += mfma_fp8(hi, dw1_1, v4f{}) * (is1 * fs1_1);
        // Retire two m16s before issuing more partial products. This is
        // a compiler dependency only (no ISA fence); it bounds VGPR life
        // without serializing each MFMA with its dependent rescale.
        if ((m & 1) != 0) {
          asm volatile("" : "+v"(c0[m-1]), "+v"(c1[m-1]), "+v"(c0[m]), "+v"(c1[m]) :: "memory");
        } else if (m == MG - 1) {
          asm volatile("" : "+v"(c0[m]), "+v"(c1[m]) :: "memory");
        }
      }
    }

    w0 = w0_pf; w1 = w1_pf; s0 = s0_pf; s1 = s1_pf;
    if (k128 + 1 < NB_I) {
      sm.pipe.a[nxt][a_r][a_c_swz] = a_pf;
      if (a_c == 0) {
        sm.pipe.is[nxt][0][a_r] = __int_as_float(is_pf[0]);
        sm.pipe.is[nxt][1][a_r] = __int_as_float(is_pf[1]);
        sm.pipe.is[nxt][2][a_r] = __int_as_float(is_pf[2]);
        sm.pipe.is[nxt][3][a_r] = __int_as_float(is_pf[3]);
      }
      __syncthreads();
    }
  }
  __syncthreads();

  if (tid < cnt) {
    const int sl = p.sorted_slots[beg + tid];
    sm.epi.slots[tid] = (ATOMIC_MODE == 3) ? (int)((uint32_t)(sl >> 3) * (uint32_t)(H * 2)) : sl;
    sm.epi.tw_s[tid] = (ATOMIC_MODE == 3) ? (p.tw[sl] * 0.25f) : p.tw[sl];
  }
  __syncthreads();

  const int col_off = n32 * 32;
  if constexpr (ATOMIC_MODE == 1) {
    // Option A: LDS-free DPP quad-swap packed BF16 hardware atomic add directly into p.out[tok, col]!
    // Even lane16 (2k) owns cols (2k, 2k+1); odd lane16 (2k+1) owns cols (16+2k, 16+2k+1) -> 64B coalesced!
    typedef __bf16 v2bf16 __attribute__((ext_vector_type(2)));
    const bool is_odd = (lane16 & 1) != 0;
    const int col_dpp = col_off + (is_odd ? (16 + (lane16 & ~1)) : lane16);
    uint16_t* const out_col_base = p.out + col_dpp;
    auto emit16_bf16_atomic = [&](int r_off, v4f a0, v4f a1) {
      if (r_off >= cnt) return;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row16 = kg * 4 + r;
        if (r_off + row16 < cnt) {
          const float rwgt = sm.epi.tw_s[r_off + row16];
          const int tok = sm.epi.slots[r_off + row16] >> 3;
          const v2f p01 = (v2f){a0[r], a1[r]} * (v2f){rwgt, rwgt};
          const uint32_t u0 = __float_as_uint(p01[0]);
          const uint32_t u1 = __float_as_uint(p01[1]);
          const uint32_t send = is_odd ? u0 : u1;
          const uint32_t recv = __builtin_amdgcn_mov_dpp(send, 0x0b1, 0xf, 0xf, true);
          uint32_t ulo = is_odd ? recv : u0;
          uint32_t uhi = is_odd ? u1 : recv;
          ulo += 0x7fffu + ((ulo >> 16) & 1u);
          uhi += 0x7fffu + ((uhi >> 16) & 1u);
          const uint32_t pk = __builtin_amdgcn_perm(uhi, ulo, 0x07060302u);
          v2bf16* dst_p = reinterpret_cast<v2bf16*>(out_col_base + (size_t)tok * H);
          __builtin_amdgcn_global_atomic_fadd_v2bf16(dst_p, __builtin_bit_cast(v2bf16, pk));
        }
      }
    };
#pragma unroll
    for (int m = 0; m < MG; ++m) emit16_bf16_atomic(m * 16, c0[m], c1[m]);
  } else if constexpr (ATOMIC_MODE == 2) {
    // Option B: FP32 atomic add directly into p.acc_f32[tok, col] (no LDS transpose needed!)
    const auto racc = rsrc(p.acc_f32);
    auto emit16_f32_atomic = [&](int r_off, v4f a0, v4f a1) {
      if (r_off >= cnt) return;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row16 = kg * 4 + r;
        if (r_off + row16 < cnt) {
          const float rwgt = sm.epi.tw_s[r_off + row16];
          const int tok = sm.epi.slots[r_off + row16] >> 3;
          const uint32_t base = (uint32_t)(((size_t)tok * H + (size_t)col_off + lane16) * 4);
          __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_f32(a0[r] * rwgt, racc, base, 0, 0);
          __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_f32(a1[r] * rwgt, racc, base + 64u, 0, 0);
        }
      }
    };
#pragma unroll
    for (int m = 0; m < MG; ++m) emit16_f32_atomic(m * 16, c0[m], c1[m]);
  } else if constexpr (ATOMIC_MODE == 3) {
    // Option C: LDS-free DPP quad-swap packed FP16 hardware buffer_atomic_pk_add_f16 into 64 MB acc_f16!
    // 10-bit mantissa -> ~0.0024 rel_err (<< 3e-3!), 32-bit precomputed row_byte, 1x v_cvt_pkrtz_f16_f32!
    const auto racc = rsrc(p.acc_f32);
    const bool is_odd = (lane16 & 1) != 0;
    const uint32_t col_byte = (uint32_t)((col_off + (is_odd ? (16 + (lane16 & ~1)) : lane16)) * 2);
    auto emit16_f16_full = [&](int r_off, v4f a0, v4f a1) {
      const v4f twv = *reinterpret_cast<const v4f*>(&sm.epi.tw_s[r_off + kg * 4]);
      const v4i rowv = *reinterpret_cast<const v4i*>(&sm.epi.slots[r_off + kg * 4]);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const v2f p01 = (v2f){a0[r], a1[r]} * (v2f){twv[r], twv[r]};
        const uint32_t u0 = __float_as_uint(p01[0]);
        const uint32_t u1 = __float_as_uint(p01[1]);
        const uint32_t send = is_odd ? u0 : u1;
        const uint32_t recv = __builtin_amdgcn_mov_dpp(send, 0x0b1, 0xf, 0xf, true);
        const float flo = __uint_as_float(is_odd ? recv : u0);
        const float fhi = __uint_as_float(is_odd ? u1 : recv);
        const v2h pk = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(flo, fhi));
        __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_v2f16(
            pk, racc, (uint32_t)rowv[r] + col_byte, 0, 0);
      }
    };
    auto emit16_f16_part = [&](int r_off, v4f a0, v4f a1) {
      if (r_off >= cnt) return;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row16 = kg * 4 + r;
        if (r_off + row16 < cnt) {
          const float rwgt = sm.epi.tw_s[r_off + row16];
          const uint32_t rbyte = (uint32_t)sm.epi.slots[r_off + row16];
          const v2f p01 = (v2f){a0[r], a1[r]} * (v2f){rwgt, rwgt};
          const uint32_t u0 = __float_as_uint(p01[0]);
          const uint32_t u1 = __float_as_uint(p01[1]);
          const uint32_t send = is_odd ? u0 : u1;
          const uint32_t recv = __builtin_amdgcn_mov_dpp(send, 0x0b1, 0xf, 0xf, true);
          const float flo = __uint_as_float(is_odd ? recv : u0);
          const float fhi = __uint_as_float(is_odd ? u1 : recv);
          const v2h pk = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(flo, fhi));
          __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_v2f16(pk, racc, rbyte + col_byte, 0, 0);
        }
      }
    };
#pragma unroll
    for (int m = 0; m < MG; ++m) {
      if (m < MG - 1 || cnt == MG * 16) emit16_f16_full(m * 16, c0[m], c1[m]);
      else emit16_f16_part(m * 16, c0[m], c1[m]);
    }
  } else {
    const int row16_st = lane >> 2;
    const int grp4_st  = lane & 3;
    auto emit16 = [&](int r_off, v4f a0, v4f a1) {
      if (r_off >= cnt) return;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int row16 = kg * 4 + r;
        if (r_off + row16 < cnt) {
          const float rwgt = sm.epi.tw_s[r_off + row16];
          sm.epi.out[wave][row16][lane16]      = (uint16_t)f2bf(a0[r] * rwgt);
          sm.epi.out[wave][row16][16 + lane16] = (uint16_t)f2bf(a1[r] * rwgt);
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      if (r_off + row16_st < cnt) {
        const int sl = sm.epi.slots[r_off + row16_st];
        const v4i v = *reinterpret_cast<const v4i*>(&sm.epi.out[wave][row16_st][grp4_st * 8]);
        __builtin_amdgcn_raw_buffer_store_b128(
            v, rdst, (uint32_t)(((size_t)sl * H + (size_t)col_off + grp4_st * 8) * 2), 0, 2);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    };
#pragma unroll
    for (int m = 0; m < MG; ++m) emit16(m * 16, c0[m], c1[m]);
  }
}

template <bool V16_PAIR, int ATOMIC_MODE = 0>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 6)))
v17_dn_m64_kernel(V17Params p) {
  v17_dn_m64_impl<V16_PAIR, ATOMIC_MODE, V17_AW_CACHED>(p);
}

template <bool V16_PAIR, int ATOMIC_MODE = 0>
__global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(4, 6)))
v17_dn_m64_nt_kernel(V17Params p) {
  v17_dn_m64_impl<V16_PAIR, ATOMIC_MODE, V17_AW_STREAM>(p);
}

template <int ATOMIC_MODE>
static inline void launch_v17_dn_m64(const V17Params& p, bool nt_weights, hipStream_t s) {
  const dim3 grid(p.max_tiles * (H / 256));
  if (nt_weights) {
    if (p.v16_pair) {
      hipLaunchKernelGGL((v17_dn_m64_nt_kernel<true, ATOMIC_MODE>), grid, dim3(512), 0, s, p);
    } else {
      hipLaunchKernelGGL((v17_dn_m64_nt_kernel<false, ATOMIC_MODE>), grid, dim3(512), 0, s, p);
    }
  } else if (p.v16_pair) {
    hipLaunchKernelGGL((v17_dn_m64_kernel<true, ATOMIC_MODE>), grid, dim3(512), 0, s, p);
  } else {
    hipLaunchKernelGGL((v17_dn_m64_kernel<false, ATOMIC_MODE>), grid, dim3(512), 0, s, p);
  }
}

}  // namespace mimo_moe

extern "C" int mimo_moe_v12_params_size() { return (int)sizeof(mimo_moe::V12Params); }

extern "C" int mimo_moe_preshuffle_128(
    const void* w_in, const void* s_in, void* w_out, void* s_out,
    int E_cnt, int N, int K, void* stream) {
  hipLaunchKernelGGL(
      mimo_moe::preshuffle_128_kernel, dim3(N / 16, K / 128, E_cnt), dim3(64), 0, (hipStream_t)stream,
      reinterpret_cast<const uint8_t*>(w_in), reinterpret_cast<const uint8_t*>(s_in),
      reinterpret_cast<uint8_t*>(w_out), reinterpret_cast<uint8_t*>(s_out), E_cnt, N, K);
  return (int)hipGetLastError();
}

extern "C" int mimo_moe_v12_launch(const void* params_ptr, void* stream) {
  const auto& vp = *reinterpret_cast<const mimo_moe::V12Params*>(params_ptr);
  if (vp.M <= 0 || vp.M > mimo_moe::MAX_ROWS) return -1;
  hipStream_t s = (hipStream_t)stream;
  if (vp.with_router) {
    mimo_moe::Params rp{};
    rp.x = vp.x;
    rp.router_w = vp.router_w;
    rp.router_bias = vp.router_bias;
    rp.valid_rows = vp.valid_rows;
    rp.ids = vp.ids;
    rp.tw = vp.tw;
    rp.router_part = vp.router_part;
    rp.M = vp.M;
    rp.with_router = 1;
    const int nmt = (vp.M + 15) / 16;
    hipLaunchKernelGGL(mimo_moe::mimo_router_gemm_kernel, dim3(16 * mimo_moe::RS, nmt), dim3(256), 0, s, rp);
    hipLaunchKernelGGL(mimo_moe::mimo_router_topk_reduce_kernel, dim3((vp.M + 3) / 4), dim3(256), 0, s, rp);
  }
  const int n_slots = vp.M * mimo_moe::TOPK;
  const int max_tiles = min(n_slots, mimo_moe::E + n_slots / 16);
  hipLaunchKernelGGL(mimo_moe::v12_quant_x_blk128, dim3(vp.M, mimo_moe::H / 128), dim3(128), 0, s, vp.x, vp.xq, vp.xs, vp.M);
  hipLaunchKernelGGL(
      mimo_moe::mimo_align_block16_kernel, dim3(1), dim3(256), 0, s,
      vp.ids, vp.sorted_ids, vp.expert_ids, vp.num_tiles, n_slots);
  hipLaunchKernelGGL(mimo_moe::v12_gate_up_kernel, dim3(max_tiles * (mimo_moe::I / 32)), dim3(256), 0, s, vp);
  hipLaunchKernelGGL(mimo_moe::v12_down_kernel, dim3(max_tiles * (mimo_moe::H / 128)), dim3(256), 0, s, vp);
  hipLaunchKernelGGL(
      mimo_moe::mimo_topk_reduce_kernel, dim3(mimo_moe::H / 512, vp.M), dim3(256), 0, s,
      vp.down, vp.ids, vp.out, vp.M);
  return (int)hipGetLastError();
}

extern "C" int mimo_moe_v14_params_size() { return (int)sizeof(mimo_moe::V14Params); }

extern "C" int mimo_moe_preshuffle_v14(
    const void* w13_in, const void* s13_in, void* ws13_out, void* /*unused_s13*/,
    const void* w2_in, const void* s2_in, void* ws2_out, void* /*unused_s2*/,
    int E_cnt, void* stream) {
  hipStream_t s = (hipStream_t)stream;
  hipLaunchKernelGGL(
      mimo_moe::preshuffle_v14_w13_kernel, dim3(mimo_moe::I / 16, mimo_moe::H / 128, E_cnt), dim3(64), 0, s,
      reinterpret_cast<const uint8_t*>(w13_in), reinterpret_cast<const uint8_t*>(s13_in),
      reinterpret_cast<uint8_t*>(ws13_out), E_cnt);
  hipLaunchKernelGGL(
      mimo_moe::preshuffle_v14_w2_kernel, dim3(mimo_moe::H / 16, mimo_moe::I / 128, E_cnt), dim3(64), 0, s,
      reinterpret_cast<const uint8_t*>(w2_in), reinterpret_cast<const uint8_t*>(s2_in),
      reinterpret_cast<uint8_t*>(ws2_out), E_cnt);
  return (int)hipGetLastError();
}

extern "C" int mimo_moe_preshuffle_router(const void* w_in, void* w_out, void* stream) {
  hipLaunchKernelGGL(
      mimo_moe::preshuffle_router_w_bf16_kernel, dim3(16, mimo_moe::H / 32), dim3(64), 0, (hipStream_t)stream,
      reinterpret_cast<const uint16_t*>(w_in), reinterpret_cast<uint16_t*>(w_out));
  return (int)hipGetLastError();
}

extern "C" int mimo_moe_v14_launch(const void* params_ptr, void* stream) {
  const auto& vp = *reinterpret_cast<const mimo_moe::V14Params*>(params_ptr);
  if (vp.M <= 0 || vp.M > 16) return -1;
  hipStream_t s = (hipStream_t)stream;
  if (!vp.router_ready) {
    if (vp.with_router) {
      if (vp.router_packed) {
        hipLaunchKernelGGL((mimo_moe::v15_router_fused_1cons_bf16<true>), dim3(257), dim3(512), 0, s, vp);
      } else {
        hipLaunchKernelGGL((mimo_moe::v15_router_fused_1cons_bf16<false>), dim3(257), dim3(512), 0, s, vp);
      }
    } else {
      hipLaunchKernelGGL(mimo_moe::v14_build_groups_kernel, dim3(1), dim3(256), 0, s, vp);
    }
  }
  if (!vp.xq_ready) {
    hipLaunchKernelGGL(
        mimo_moe::v14_quant_x_eo_kernel, dim3(vp.M, mimo_moe::H / 128), dim3(64), 0, s,
        vp.x, vp.xq_eo, vp.xs_eo);
  }
  const int max_g = vp.M * mimo_moe::TOPK;
  hipLaunchKernelGGL(mimo_moe::v14_gu_fp8_kernel, dim3(mimo_moe::I / 32, max_g), dim3(512), 0, s, vp);
  hipLaunchKernelGGL(mimo_moe::v14_dn_fp8_kernel, dim3(mimo_moe::H / 64, max_g), dim3(256), 0, s, vp);
  if (!vp.skip_topk_reduce) {
    hipLaunchKernelGGL(
        mimo_moe::mimo_topk_reduce_kernel, dim3(mimo_moe::H / 512, vp.M), dim3(256), 0, s,
        vp.down, vp.ids, vp.out, vp.M);
  }
  return (int)hipGetLastError();
}

extern "C" int mimo_moe_preshuffle_v16_pair(
    const void* w13_in, const void* s13_in, void* ws13_out,
    const void* w2_in, const void* s2_in, void* ws2_out,
    int E_cnt, void* stream) {
  hipStream_t s = (hipStream_t)stream;
  hipLaunchKernelGGL(
      mimo_moe::preshuffle_v14_w13_kernel, dim3(mimo_moe::I / 16, mimo_moe::H / 128, E_cnt), dim3(64), 0, s,
      reinterpret_cast<const uint8_t*>(w13_in), reinterpret_cast<const uint8_t*>(s13_in),
      reinterpret_cast<uint8_t*>(ws13_out), E_cnt);
  hipLaunchKernelGGL(
      mimo_moe::preshuffle_v16_w2_pair_kernel, dim3(mimo_moe::H / 16, mimo_moe::I / 128, E_cnt), dim3(64), 0, s,
      reinterpret_cast<const uint8_t*>(w2_in), reinterpret_cast<const uint8_t*>(s2_in),
      reinterpret_cast<uint8_t*>(ws2_out), E_cnt);
  return (int)hipGetLastError();
}

extern "C" int mimo_moe_v16_launch(const void* params_ptr, int fuse_gudn, void* stream) {
  const auto& vp = *reinterpret_cast<const mimo_moe::V14Params*>(params_ptr);
  if (vp.M <= 0 || vp.M > 16) return -1;
  hipStream_t s = (hipStream_t)stream;
  if (!vp.router_ready) {
    if (vp.with_router) {
      if (vp.router_packed) {
        hipLaunchKernelGGL((mimo_moe::v15_router_fused_1cons_bf16<true>), dim3(257), dim3(512), 0, s, vp);
      } else {
        hipLaunchKernelGGL((mimo_moe::v15_router_fused_1cons_bf16<false>), dim3(257), dim3(512), 0, s, vp);
      }
    } else {
      hipLaunchKernelGGL(mimo_moe::v14_build_groups_kernel, dim3(1), dim3(256), 0, s, vp);
    }
  }
  if (!vp.xq_ready) {
    hipLaunchKernelGGL(
        mimo_moe::v14_quant_x_eo_kernel, dim3(vp.M, mimo_moe::H / 128), dim3(64), 0, s,
        vp.x, vp.xq_eo, vp.xs_eo);
  }
  const int max_g = vp.M * mimo_moe::TOPK;
  // Live TP4 MiMo-V2.6 hybrid: v14_gu_fp8_kernel (512T, 12.9 us/L) + v16_dn_pair_256t_kernel (256T n32 pair, 7.8 us/L).
  (void)fuse_gudn;
  hipLaunchKernelGGL(mimo_moe::v14_gu_fp8_kernel, dim3(mimo_moe::I / 32, max_g), dim3(512), 0, s, vp);
  hipLaunchKernelGGL(mimo_moe::v16_dn_pair_256t_kernel, dim3(mimo_moe::H / 128, max_g), dim3(256), 0, s, vp);
  if (!vp.skip_topk_reduce) {
    hipLaunchKernelGGL(
        mimo_moe::mimo_topk_reduce_kernel, dim3(mimo_moe::H / 512, vp.M), dim3(256), 0, s,
        vp.down, vp.ids, vp.out, vp.M);
  }
  return (int)hipGetLastError();
}
namespace mimo_tp4_fast {
using V4i = int __attribute__((ext_vector_type(4)));
using V2i = int __attribute__((ext_vector_type(2)));
using V4f = float __attribute__((ext_vector_type(4)));
using V2u = unsigned __attribute__((ext_vector_type(2)));
using H2  = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ __amdgpu_buffer_rsrc_t buf_rsrc(const void* p) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), 0, 0x7fffffff, 0x20000);
}
__device__ __forceinline__ long pack_pair(int x, int y) { return __builtin_bit_cast(long, (V2i){x, y}); }
__device__ __forceinline__ unsigned short f_to_bf(float f) {
  unsigned u = __float_as_uint(f);
  return (unsigned short)((u + 32767u + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ unsigned max4_u8(unsigned s) {
  return max(max(s & 255u, (s >> 8) & 255u), max((s >> 16) & 255u, s >> 24));
}
template <bool Safe = false>
__device__ __forceinline__ long decode_shift(unsigned w, unsigned d) {
  const unsigned hi = 0x7c787470u - (Safe ? d : min(d, 12u)) * 0x08080808u;
  const unsigned lo = (hi & 0xffffff00u) - 0x10101400u;
  if constexpr (!Safe) w = (d < 12u) ? w : 0u;
  const unsigned a = w, b = w >> 4;
  return pack_pair(
      __builtin_amdgcn_perm(hi, lo, a & 0x07070707u) | ((a & 0x08080808u) << 4),
      __builtin_amdgcn_perm(hi, lo, b & 0x07070707u) | ((b & 0x08080808u) << 4));
}
__device__ __forceinline__ V4f mfma16_fp8(long a, long b, V4f c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ H2 hpair_rtz(float a, float b) {
  return __builtin_bit_cast(H2, __builtin_amdgcn_cvt_pkrtz(a, b));
}

// 256-thread parallel in-place merge of M64 tiles into M256 tiles (~2 us vs 207 us serial, 0 extra memory!).
__global__ __launch_bounds__(256, 1) void v17_retile_64_to_256_kernel(
    int* __restrict__ tile_exp, int* __restrict__ tile_beg,
    int* __restrict__ tile_cnt, int* __restrict__ num_tiles) {
  __shared__ int s_beg[256];
  __shared__ int s_cnt[256];
  __shared__ int s_wsum[4];
  const int t = threadIdx.x;
  const int n64 = num_tiles[0];
  s_beg[t] = 0x7fffffff;
  s_cnt[t] = 0;
  __syncthreads();
  for (int i = t; i < n64; i += 256) {
    const int e = tile_exp[i];
    atomicMin(&s_beg[e], tile_beg[i]);
    atomicAdd(&s_cnt[e], tile_cnt[i]);
  }
  __syncthreads();
  const int cnt = s_cnt[t];
  const int beg = s_beg[t];
  const int n256 = (cnt + 255) >> 8;
  // Wave64 inclusive scan (4 waves x 64 lanes = 256 experts)
  int x = n256;
  const int lane = t & 63, wave = t >> 6;
#pragma unroll
  for (int off = 1; off < 64; off <<= 1) {
    const int y = __shfl_up(x, off, 64);
    if (lane >= off) x += y;
  }
  if (lane == 63) s_wsum[wave] = x;
  __syncthreads();
  int base = 0;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if (w < wave) base += s_wsum[w];
  }
  const int out_beg = base + x - n256;
  for (int k = 0; k < n256; ++k) {
    tile_exp[out_beg + k] = t;
    tile_beg[out_beg + k] = beg + k * 256;
    tile_cnt[out_beg + k] = min(256, cnt - k * 256);
  }
  if (t == 255) num_tiles[0] = base + x;
}

// Weight-stationary M256 TP4 DN (I=512, N_BLK=256, 512T, 1KB LDS per-K128 scales -> <=128 VGPR, 4 waves/EU, 0 spills!).
template <bool AT, bool AG>
__global__ __launch_bounds__(512, 1)
void v17_dn_m256_p128_kernel(mimo_moe::V17Params p) {
  constexpr int H = 4096, BN = 256, W = 8, SM = 32, BM = 256, B = 2, NB = H / BN, T = W * 64, MG = SM / 16, ROWS = T / 32, STR = SM / ROWS;
  const int pid = blockIdx.x, total = *p.num_tiles * NB;
  if (pid >= total) return;
  const int xcd = pid & 7, sw = xcd * (total >> 3) + min(xcd, total & 7) + (pid >> 3);
  const int tile = sw / NB, nb = sw % NB;
  const int e = p.tile_exp[tile], beg = p.tile_beg[tile], cnt = p.tile_cnt[tile];
  const int t = threadIdx.x, w = t >> 6, l = t & 63, g = l >> 4, n = l & 15;
  __shared__ V4i a[SM][32];
  __shared__ float as[4][BM];
  __shared__ float tw[BM];
  __shared__ int sl[BM];
  __shared__ uint8_t w_mk[W][B][4][16];
  const auto ar = buf_rsrc(p.inter_q), wr = buf_rsrc(p.w2_p), sr = buf_rsrc(p.inter_s);
  long dw[B][4][4];
  if (t < BM) {
    const int s = (t < cnt) ? p.sorted_slots[beg + t] : 0;
    sl[t] = s;
    tw[t] = p.tw[s] * (AT ? 0.25f : 1.f);
    const V4f scales = __builtin_bit_cast(V4f, __builtin_amdgcn_raw_buffer_load_b128(sr, (unsigned)(s * 16), 0, 0));
#pragma unroll
    for (int k = 0; k < 4; ++k) as[k][t] = scales[k];
  }
  __syncthreads();
  V4i pref[STR];
  auto fetch = [&](int off) {
#pragma unroll
    for (int u = 0; u < STR; ++u) {
      const int row = (t >> 5) + u * ROWS, col = t & 31;
      pref[u] = __builtin_amdgcn_raw_buffer_load_b128(ar, (unsigned)((sl[off + row] * 32 + col) * 16), 0, 0);
    }
  };
  auto stage = [&]() {
#pragma unroll
    for (int u = 0; u < STR; ++u) {
      const int row = (t >> 5) + u * ROWS, col = t & 31;
      a[row][col ^ (row & 7)] = pref[u];
    }
  };
  fetch(0);
  stage();
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const int nn = nb * 16 + w * B + b;
    const unsigned base = (unsigned)((e * (H / 32) + (nn >> 1)) * 8704);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const unsigned sc = __builtin_amdgcn_raw_buffer_load_b32(wr, base + 8192u + (unsigned)(((nn & 1) * 4 + k) * 64 + n * 4), 0, 0);
      const V4i raw = __builtin_amdgcn_raw_buffer_load_b128(wr, base + (unsigned)((k * 2 + (nn & 1)) * 1024 + l * 16), 0, 0);
      const unsigned mk = max4_u8(sc);
      if (g == 0) w_mk[w][b][k][n] = (uint8_t)mk;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned ex = (sc >> (8 * j)) & 255u;
        dw[b][k][j] = decode_shift<false>(raw[j], mk - ex);
      }
    }
  }
  __syncthreads();
  for (int off = 0; off < cnt; off += SM) {
    if (off + SM < cnt) fetch(off + SM);
#pragma unroll
    for (int m = 0; m < MG; ++m) {
      if (off + m * 16 >= cnt) break;
      const int rr = m * 16 + n;
      V4f c[B]{};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        V4i ax[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) ax[h] = a[rr][(k * 8 + g * 2 + h) ^ (rr & 7)];
#pragma unroll
        for (int b = 0; b < B; ++b) {
          V4f z{};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const long av = pack_pair(ax[j >> 1][(j & 1) * 2], ax[j >> 1][(j & 1) * 2 + 1]);
            z = mfma16_fp8(av, dw[b][k][j], z);
            if constexpr (AG) {
              if (j == 3) {
                asm("" : "+a"(z));
                __builtin_amdgcn_sched_group_barrier(0x0008, 4, 0);
                __builtin_amdgcn_sched_group_barrier(0x0002, 2, 0);
              }
            }
          }
          const uint32_t mk = w_mk[w][b][k][n];
          const float fsk = (mk >= 6u) ? __uint_as_float((mk - 5u) << 23) : 0.f;
          const V4f sx = *reinterpret_cast<const V4f*>(as[k] + off + m * 16 + g * 4);
          c[b] += z * (sx * fsk);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = off + m * 16 + g * 4 + r;
        if (row < cnt) {
          const unsigned s = (unsigned)sl[row];
          const float rw = tw[row];
          const float x = c[0][r] * rw, y = c[1][r] * rw;
          const bool odd = (n & 1) != 0;
          unsigned pk = AT ? __builtin_bit_cast(unsigned, hpair_rtz(x, y))
                           : ((unsigned)f_to_bf(x) | ((unsigned)f_to_bf(y) << 16));
          const unsigned rev = __builtin_amdgcn_mov_dpp(pk, 0xb1, 0xf, 0xf, true);
          pk = __builtin_amdgcn_perm(rev, pk, odd ? 0x03020706u : 0x05040100u);
          const unsigned col = (unsigned)((nb * 16 + w * 2) * 16 + (n & ~1) + (odd ? 16 : 0));
          if constexpr (AT) {
            __builtin_amdgcn_raw_ptr_buffer_atomic_fadd_v2f16(
                __builtin_bit_cast(H2, pk), buf_rsrc(p.acc_f32), ((s >> 3) * H + col) * 2u, 0, 0);
          } else {
            __builtin_amdgcn_raw_buffer_store_b32(pk, buf_rsrc(p.down), (s * H + col) * 2u, 0, 2);
          }
        }
      }
    }
    __syncthreads();
    if (off + SM < cnt) { stage(); __syncthreads(); }
  }
}
}  // namespace mimo_tp4_fast

extern "C" int mimo_moe_v17_params_size() { return (int)sizeof(mimo_moe::V17Params); }

extern "C" int mimo_moe_v17_launch(const void* params_ptr, void* stream) {
  const auto& vp = *reinterpret_cast<const mimo_moe::V17Params*>(params_ptr);
  if (vp.M <= 0 || vp.M > mimo_moe::MAX_ROWS) return -1;
  hipStream_t s = (hipStream_t)stream;

  const int requested_blk = vp.force_m_blk & 0xff;
  const bool low_m16 = (mimo_moe::I == 512 || mimo_moe::I == 256) && vp.M >= 16 &&
                       vp.M <= (mimo_moe::I == 256 ? 128 : 256) && vp.v16_pair &&
                       requested_blk != 32 && requested_blk != 64;
  const bool route_and_sort = low_m16 && vp.M <= 128 && vp.with_router && vp.router_part && vp.atomic_mode != 3;
  if (route_and_sort) {
    hipLaunchKernelGGL(mimo_moe::v17_low_route_part_kernel, dim3(16 * mimo_moe::RS, (vp.M + 15) / 16), dim3(256), 0, s, vp);
    hipLaunchKernelGGL(mimo_moe::v17_low_route_finish_kernel, dim3((vp.M + 3) / 4), dim3(256), 0, s, vp);
  } else if (vp.with_router) {
    mimo_moe::launch_v17_router(vp, s, false);
  }

  // 2. Quantize input activations X [M, H] BF16 -> blk128 FP8-eo (skip when fused into caller AR+RMSNorm!)
  if (!vp.skip_quant_x) {
    hipLaunchKernelGGL(
        mimo_moe::v17_quant_x_eo_kernel, dim3(vp.M), dim3(256), 0, s,
        vp.x, vp.xq_eo, vp.xs_eo, vp.M);
  }
  // 3. Bucket & tile sort:
  //   - TP4 (I=512): m_blk=16 for M<=512, m_blk=64 for M>512.
  //   - TP8 (I=256): m_blk=16 (low_m16) for M<=96, m_blk=32 for 97..384, m_blk=64 for M>384!
  const int n_slots = vp.M * mimo_moe::TOPK;
  const bool nt_weights = ((vp.force_m_blk & 0x100) != 0);
  const int requested_m_blk = vp.force_m_blk & 0xFF;
  int m_blk = requested_m_blk;
  if (m_blk != 16 && m_blk != 32 && m_blk != 64) {
    if constexpr (mimo_moe::I == 256) {
      m_blk = (vp.M <= 128) ? 16 : ((vp.M <= 384) ? 32 : 64);
    } else {
      m_blk = (vp.M <= 512) ? 16 : 64;
    }
  }
  // atomic_mode: 0=down+reduce, 3=FP16 pk atomic + cvt->out, 4=FP16 pk atomic ONLY (consumer reads acc_f16 directly & zeroes!)
  const int am = (!vp.skip_topk_reduce && vp.acc_f32 != nullptr &&
                  (vp.atomic_mode == 3 || vp.atomic_mode == 4 || (m_blk == 64 && vp.atomic_mode > 0)))
                     ? vp.atomic_mode
                     : 0;
  const bool use_m32_tp8 = (mimo_moe::I == 256) && (m_blk == 32) && (vp.M >= 129) && (vp.M <= 512) &&
                           (am == 0 || am == 3 || am == 4);

  if (use_m32_tp8) {
    if constexpr (mimo_moe::I == 256) {
      if (vp.M <= 512) {
        hipLaunchKernelGGL(
            (mimo_moe::v17_sort_1wg_kernel<32>), dim3(1), dim3(256), 0, s,
            vp.ids, vp.sorted_slots, vp.tile_exp, vp.tile_beg, vp.tile_cnt, vp.num_tiles, n_slots);
      } else {
        const int sort_wgs = min(64, (n_slots + 1023) / 1024);
        hipLaunchKernelGGL(
            mimo_moe::v17_sort_hist_kernel, dim3(sort_wgs), dim3(256), 0, s,
            vp.ids, vp.exp_cnt, n_slots);
        hipLaunchKernelGGL(
            (mimo_moe::v17_sort_scan_tiles_kernel<32>), dim3(1), dim3(256), 0, s,
            vp.exp_cnt, vp.exp_off, vp.tile_exp, vp.tile_beg, vp.tile_cnt, vp.num_tiles);
        hipLaunchKernelGGL(
            mimo_moe::v17_sort_scatter_kernel, dim3(sort_wgs), dim3(256), 0, s,
            vp.ids, vp.exp_off, vp.sorted_slots, n_slots);
      }
      const int max_t = min(vp.max_tiles, min(n_slots, mimo_moe::E + n_slots / 32 + 1));
      hipLaunchKernelGGL(
          mimo_moe::v17_gu_m32_tp8_lds_kernel, dim3(max_t * (mimo_moe::I / 64)), dim3(256), 0, s, vp);
      if (am == 3 || am == 4) {
        if (vp.v16_pair) {
          hipLaunchKernelGGL(
              (mimo_moe::v17_dn_m32_tp8_lds_kernel<true, 3>), dim3(max_t * (mimo_moe::H / 128)), dim3(256), 0, s, vp);
        } else {
          hipLaunchKernelGGL(
              (mimo_moe::v17_dn_m32_tp8_lds_kernel<false, 3>), dim3(max_t * (mimo_moe::H / 128)), dim3(256), 0, s, vp);
        }
        if (am == 3) {
          hipLaunchKernelGGL(
              mimo_moe::v17_f16_to_bf16_zero_kernel, dim3(vp.M), dim3(256), 0, s,
              reinterpret_cast<uint16_t*>(vp.acc_f32), vp.out, vp.M);
        }
      } else if (vp.v16_pair) {
        hipLaunchKernelGGL(
            (mimo_moe::v17_dn_m32_tp8_lds_kernel<true, 0>), dim3(max_t * (mimo_moe::H / 128)), dim3(256), 0, s, vp);
      } else {
        hipLaunchKernelGGL(
            (mimo_moe::v17_dn_m32_tp8_lds_kernel<false, 0>), dim3(max_t * (mimo_moe::H / 128)), dim3(256), 0, s, vp);
      }
    }
  } else if (m_blk == 16) {
    if (vp.M <= 512 && !route_and_sort) {
      hipLaunchKernelGGL(
          (mimo_moe::v17_sort_1wg_kernel<16>), dim3(1), dim3(256), 0, s,
          vp.ids, vp.sorted_slots, vp.tile_exp, vp.tile_beg, vp.tile_cnt, vp.num_tiles, n_slots);
    } else if (vp.M > 512) {
      const int sort_wgs = min(64, (n_slots + 1023) / 1024);
      hipLaunchKernelGGL(
          mimo_moe::v17_sort_hist_kernel, dim3(sort_wgs), dim3(256), 0, s,
          vp.ids, vp.exp_cnt, n_slots);
      hipLaunchKernelGGL(
          (mimo_moe::v17_sort_scan_tiles_kernel<16>), dim3(1), dim3(256), 0, s,
          vp.exp_cnt, vp.exp_off, vp.tile_exp, vp.tile_beg, vp.tile_cnt, vp.num_tiles);
      hipLaunchKernelGGL(
          mimo_moe::v17_sort_scatter_kernel, dim3(sort_wgs), dim3(256), 0, s,
          vp.ids, vp.exp_off, vp.sorted_slots, n_slots);
    }
    const int max_t = vp.max_tiles;
    const dim3 gu_grid(max_t * (mimo_moe::I / 32));
    if (low_m16 && vp.M >= 32) {
      hipLaunchKernelGGL(mimo_moe::v17_gu_low_kernel, gu_grid, dim3(512), 0, s, vp);
    } else {
      hipLaunchKernelGGL(mimo_moe::v17_gu_m16_kernel, gu_grid, dim3(512), 0, s, vp);
    }
    if (am == 3 || am == 4) {
      // Preserve the original FP16 atomic ordering before mode 3's BF16
      // rounding. Mode 4 consumes the FP16 accumulator directly.
      if (low_m16 && am == 4) {
        mimo_moe::launch_v17_dn_low<true>(vp, s);
      } else if (vp.v16_pair) {
        hipLaunchKernelGGL(
            (mimo_moe::v17_dn_m16_f16_atomic_kernel<true>), dim3(max_t * (mimo_moe::H / 128)), dim3(256), 0, s, vp);
      } else {
        hipLaunchKernelGGL(
            (mimo_moe::v17_dn_m16_f16_atomic_kernel<false>), dim3(max_t * (mimo_moe::H / 128)), dim3(256), 0, s, vp);
      }
      if (am == 3) {
        hipLaunchKernelGGL(
            mimo_moe::v17_f16_to_bf16_zero_kernel, dim3(vp.M), dim3(256), 0, s,
            reinterpret_cast<uint16_t*>(vp.acc_f32), vp.out, vp.M);
      }
    } else if (low_m16) {
      mimo_moe::launch_v17_dn_low<false>(vp, s);
    } else if (vp.v16_pair) {
      hipLaunchKernelGGL(
          (mimo_moe::v17_dn_m16_kernel<true>), dim3(max_t * (mimo_moe::H / 128)), dim3(256), 0, s, vp);
    } else {
      hipLaunchKernelGGL(
          (mimo_moe::v17_dn_m16_kernel<false>), dim3(max_t * (mimo_moe::H / 128)), dim3(256), 0, s, vp);
    }
  } else if (m_blk == 32 && !(mimo_moe::I == 2048 && vp.M >= 512 && vp.atomic_mode > 0)) {
    if (vp.M <= 512) {
      hipLaunchKernelGGL(
          (mimo_moe::v17_sort_1wg_kernel<32>), dim3(1), dim3(256), 0, s,
          vp.ids, vp.sorted_slots, vp.tile_exp, vp.tile_beg, vp.tile_cnt, vp.num_tiles, n_slots);
    } else {
      const int sort_wgs = min(64, (n_slots + 1023) / 1024);
      hipLaunchKernelGGL(
          mimo_moe::v17_sort_hist_kernel, dim3(sort_wgs), dim3(256), 0, s,
          vp.ids, vp.exp_cnt, n_slots);
      hipLaunchKernelGGL(
          (mimo_moe::v17_sort_scan_tiles_kernel<32>), dim3(1), dim3(256), 0, s,
          vp.exp_cnt, vp.exp_off, vp.tile_exp, vp.tile_beg, vp.tile_cnt, vp.num_tiles);
      hipLaunchKernelGGL(
          mimo_moe::v17_sort_scatter_kernel, dim3(sort_wgs), dim3(256), 0, s,
          vp.ids, vp.exp_off, vp.sorted_slots, n_slots);
    }
    const int max_t = vp.max_tiles;
    hipLaunchKernelGGL(
        mimo_moe::v17_gu_m32_kernel, dim3(max_t * (mimo_moe::I / 32)), dim3(512), 0, s, vp);
    if (am == 3 || am == 4) {
      if (vp.v16_pair) {
        hipLaunchKernelGGL(
            (mimo_moe::v17_dn_m32_f16_atomic_kernel<true>), dim3(max_t * (mimo_moe::H / 128)), dim3(512), 0, s, vp);
      } else {
        hipLaunchKernelGGL(
            (mimo_moe::v17_dn_m32_f16_atomic_kernel<false>), dim3(max_t * (mimo_moe::H / 128)), dim3(512), 0, s, vp);
      }
      if (am == 3) {
        hipLaunchKernelGGL(
            mimo_moe::v17_f16_to_bf16_zero_kernel, dim3(vp.M), dim3(256), 0, s,
            reinterpret_cast<uint16_t*>(vp.acc_f32), vp.out, vp.M);
      }
    } else if (vp.v16_pair) {
      hipLaunchKernelGGL(
          (mimo_moe::v17_dn_m32_kernel<true>), dim3(max_t * (mimo_moe::H / 128)), dim3(512), 0, s, vp);
    } else {
      hipLaunchKernelGGL(
          (mimo_moe::v17_dn_m32_kernel<false>), dim3(max_t * (mimo_moe::H / 128)), dim3(512), 0, s, vp);
    }
  } else {
    const int sort_wgs = min(64, (n_slots + 1023) / 1024);
    if (vp.M <= 512) {
      hipLaunchKernelGGL(
          (mimo_moe::v17_sort_1wg_kernel<64>), dim3(1), dim3(256), 0, s,
          vp.ids, vp.sorted_slots, vp.tile_exp, vp.tile_beg, vp.tile_cnt, vp.num_tiles, n_slots);
    } else {
      hipLaunchKernelGGL(
          mimo_moe::v17_sort_hist_kernel, dim3(sort_wgs), dim3(256), 0, s,
          vp.ids, vp.exp_cnt, n_slots);
      hipLaunchKernelGGL(
          (mimo_moe::v17_sort_scan_tiles_kernel<64>), dim3(1), dim3(256), 0, s,
          vp.exp_cnt, vp.exp_off, vp.tile_exp, vp.tile_beg, vp.tile_cnt, vp.num_tiles);
      hipLaunchKernelGGL(
          mimo_moe::v17_sort_scatter_kernel, dim3(sort_wgs), dim3(256), 0, s,
          vp.ids, vp.exp_off, vp.sorted_slots, n_slots);
    }
    const int max_t = vp.max_tiles;
    if constexpr (mimo_moe::I == 512) {
      if (!nt_weights && vp.v16_pair && vp.M > 4608 && (am == 0 || am == 3 || am == 4)) {
        const dim3 gu_grid(max_t * (mimo_moe::I / 128));
        hipLaunchKernelGGL(mimo_moe::v17_gu_m64_p128_cached_kernel, gu_grid, dim3(512), 0, s, vp);
        hipLaunchKernelGGL(
            mimo_tp4_fast::v17_retile_64_to_256_kernel, dim3(1), dim3(256), 0, s,
            vp.tile_exp, vp.tile_beg, vp.tile_cnt, vp.num_tiles);
        const int max_t_256 = min(max_t, min(n_slots, mimo_moe::E + n_slots / 256 + 1));
        const dim3 dn_grid(max_t_256 * (mimo_moe::H / 256));
        if (am == 3 || am == 4) {
          hipLaunchKernelGGL((mimo_tp4_fast::v17_dn_m256_p128_kernel<true, true>), dn_grid, dim3(512), 0, s, vp);
          if (am == 3) {
            hipLaunchKernelGGL(
                mimo_moe::v17_f16_to_bf16_zero_kernel, dim3(vp.M), dim3(256), 0, s,
                reinterpret_cast<uint16_t*>(vp.acc_f32), vp.out, vp.M);
          }
        } else {
          hipLaunchKernelGGL((mimo_tp4_fast::v17_dn_m256_p128_kernel<false, true>), dn_grid, dim3(512), 0, s, vp);
        }
        if (!vp.skip_topk_reduce && am == 0) {
          hipLaunchKernelGGL(
              mimo_moe::v17_topk_reduce_4wg_kernel, dim3(mimo_moe::H / 1024, vp.M), dim3(128), 0, s,
              vp.down, vp.ids, vp.out, vp.M);
        }
        return (int)hipGetLastError();
      }
    }
    const dim3 gu_grid(max_t * (mimo_moe::I / 128));
    const bool use_nt_gu = nt_weights || (mimo_moe::I == 512 && vp.M >= 1024 && vp.M <= 4608);
    if (use_nt_gu) {
      hipLaunchKernelGGL(mimo_moe::v17_gu_m64_nt_kernel, gu_grid, dim3(512), 0, s, vp);
    } else {
      hipLaunchKernelGGL(mimo_moe::v17_gu_m64_kernel, gu_grid, dim3(512), 0, s, vp);
    }
    if (am == 1) {
      (void)hipMemsetAsync(vp.out, 0, (size_t)vp.M * mimo_moe::H * sizeof(uint16_t), s);
      mimo_moe::launch_v17_dn_m64<1>(vp, nt_weights, s);
    } else if (am == 2) {
      mimo_moe::launch_v17_dn_m64<2>(vp, nt_weights, s);
      hipLaunchKernelGGL(
          mimo_moe::v17_f32_to_bf16_zero_kernel, dim3(vp.M), dim3(256), 0, s,
          vp.acc_f32, vp.out, vp.M);
    } else if (am == 3 || am == 4) {
      mimo_moe::launch_v17_dn_m64<3>(vp, nt_weights, s);
      if (am == 3) {
        hipLaunchKernelGGL(
            mimo_moe::v17_f16_to_bf16_zero_kernel, dim3(vp.M), dim3(256), 0, s,
            reinterpret_cast<uint16_t*>(vp.acc_f32), vp.out, vp.M);
      }
    } else {
      mimo_moe::launch_v17_dn_m64<0>(vp, nt_weights, s);
    }
  }

  if (!vp.skip_topk_reduce && am == 0) {
    const bool used_m64_path = (m_blk == 64) || (mimo_moe::I == 2048 && vp.M >= 512 && vp.atomic_mode > 0);
    if (used_m64_path) {
      hipLaunchKernelGGL(
          mimo_moe::v17_topk_reduce_4wg_kernel, dim3(mimo_moe::H / 1024, vp.M), dim3(128), 0, s,
          vp.down, vp.ids, vp.out, vp.M);
    } else {
      hipLaunchKernelGGL(
          mimo_moe::v17_topk_reduce_vec_kernel, dim3(mimo_moe::H / 2048, vp.M), dim3(256), 0, s,
          vp.down, vp.ids, vp.out, vp.M);
    }
  }
  return (int)hipGetLastError();
}

// Standalone MFMA router + topk-8 selection (outputs global expert IDs [0..255] + normalized weights)
// Used by DP4+EP4 to route M_local tokens on each DP rank before ep4_xgmi_dispatch_fp8!
extern "C" int mimo_moe_router_only_launch(const void* params_ptr, void* stream) {
  const auto& vp = *reinterpret_cast<const mimo_moe::V17Params*>(params_ptr);
  if (vp.M <= 0 || vp.M > mimo_moe::MAX_ROWS) return -1;
  mimo_moe::launch_v17_router(vp, (hipStream_t)stream, true);
  return (int)hipGetLastError();
}
