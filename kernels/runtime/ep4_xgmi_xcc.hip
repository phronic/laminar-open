// Module 1: 4-GPU Hardware-Auto-Mapped EP4 FP8 Dispatch / BF16 Combine & TP4 All-Reduce
// Branch: exp/xcd-fluid-runtime
//
// Uses RuntimeHwPlan (hw_profiler.hpp) discovered on startup to route peer-specific xGMI traffic
// over each GPU's fastest physical XCC (HW_REG_XCC_ID) with zero buffer_wbl2.
//
// Exported C ABI for both direct C++/AQL dispatch AND Python ctypes verification against
// real Furnace mimo_mxfp4_moe (I=2048 EP4 vs I=512 TP4) on 4x MI325X!

#include "hw_profiler.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr int H_DIM = 4096;
static constexpr int TOPK = 8;
static constexpr int NUM_EXPERTS = 256;
static constexpr int EP_SIZE = 4;
static constexpr int EXP_PER_RANK = NUM_EXPERTS / EP_SIZE; // 64
static constexpr int MAX_LOCAL_M = 512; // up to 2048 global tokens across 4 GPUs (M=512 -> 128/GPU)

// Zero-buffer_wbl2 gfx942 sc0+sc1 system-coherent xGMI load/store helpers (100% cross-GPU coherent!)
__device__ __forceinline__ uint32_t ld_sys32(const void* p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)\n" : "=v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_sys32(void* p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off sc0 sc1\n" : : "v"(p), "v"(v) : "memory");
}
using v4u = uint32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ld_sys128(const void* p) {
    v4u v;
    asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)\n" : "=v"(v) : "v"(p) : "memory");
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void st_sys128(void* p, uint4 val) {
    v4u v = {val.x, val.y, val.z, val.w};
    asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n" : : "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ uint32_t add_agent32(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("global_atomic_add %0, %1, %2, off sc0 sc1\ns_waitcnt vmcnt(0)\n"
                 : "=v"(old) : "v"(p), "v"(v) : "memory");
    return old;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    return __uint_as_float(u);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

// Per-GPU IPC Ring Layout (allocated on each of the 4 GPUs, peer-mapped across all 4!):
//   - dispatch_x[2][4][MAX_LOCAL_M * H_DIM]      (BF16 or FP8+scale? Let's do FP8 blk128 = 2x LESS xGMI BW!)
//       Specifically: fp8_x [2][4][MAX_LOCAL_M * H_DIM] uint8 (4 KB/tok)
//                     fp8_s [2][4][MAX_LOCAL_M * (H_DIM/128)] float (128 B/tok)
//                     ids   [2][4][MAX_LOCAL_M * 8] int32 (32 B/tok)
//                     tw    [2][4][MAX_LOCAL_M * 8] float (32 B/tok)
//   - combine_y[2][4][MAX_LOCAL_M * H_DIM]       uint16 BF16 (8 KB/tok — only rows this rank computed!)
//   - flags[2][4]                                uint32 LLC epoch flags (1 cacheline per peer)
struct Ep4IpcBuf {
    // Dispatch (FP8 blk128 + scales + routes) -> 4.19 KB/tok instead of 8.06 KB/tok!
    uint8_t*  disp_fp8;    // [2 * 4 * MAX_LOCAL_M * H_DIM]
    float*    disp_scale;  // [2 * 4 * MAX_LOCAL_M * 32]
    int32_t*  disp_ids;    // [2 * 4 * MAX_LOCAL_M * 8]
    float*    disp_tw;     // [2 * 4 * MAX_LOCAL_M * 8]
    uint32_t* disp_flags;  // [2 * 4 * 16] (spaced 64B apart)
    // Combine (BF16 AND FP8 blk128 buffers -> 2x less xGMI traffic!)
    uint16_t* comb_bf16;   // [2 * 4 * MAX_LOCAL_M * H_DIM]
    uint8_t*  comb_fp8;    // [2 * 4 * MAX_LOCAL_M * H_DIM]
    float*    comb_scale;  // [2 * 4 * MAX_LOCAL_M * 32]
    uint32_t* comb_flags;  // [2 * 4 * 16]
    // Local WG completion counters
    uint32_t* local_bar;   // [64]
};

struct Ep4Params {
    int rank;
    int M_local;            // local tokens owned by this GPU (e.g. 128 for global M=512)
    uint32_t epoch;
    int fast_bw_xcc[4];     // auto-discovered AID-distinct fastest bulk-BW physical XCC per peer!
    int fast_lat_xcc[4];    // auto-discovered AID-distinct fastest latency physical XCC per peer!
    int xcc_peer_map[8];    // auto-discovered physical XCC -> target peer (-1 = self/local AID)
    int routing_mode;       // 0 = blind/off (uniform WGs), 1 = auto AID-localized XCC routing!
    // Local inputs / outputs
    const uint16_t* x_local;     // [M_local, 4096] bf16
    const int32_t*  ids_local;   // [M_local, 8] int32
    const float*    tw_local;    // [M_local, 8] fp32
    // Unpacked EP4 buffers fed directly into Furnace mimo_mxfp4_moe (M_global = 4 * M_local):
    uint16_t* ep_x_out;          // [4 * M_local, 4096] bf16
    int32_t*  ep_ids_out;        // [4 * M_local, 8] int32 (masked to [rank*64, (rank+1)*64) else -1!)
    float*    ep_tw_out;         // [4 * M_local, 8] fp32
    // Combine input (Furnace mimo_mxfp4_moe output [4 * M_local, 4096]) & final reduced output [M_local, 4096]:
    const uint16_t* ep_y_in;     // [4 * M_local, 4096] bf16
    uint16_t*       y_local_out; // [M_local, 4096] bf16
    // Peer IPC pointers (0..3)
    Ep4IpcBuf ipc[4];
};

struct Ep4FusedParams {
    Ep4Params base;
    uint32_t* ep_xq_eo_out;
    float* ep_xs_eo_out;
    uint16_t* ep_y_f16_inout;
    uint16_t* resid_inout;
    const uint16_t* norm_gamma;
    uint8_t* out_fp8;
    float* out_fp8_s;
    uint16_t* aux_cat;
    int aux_slot;
    float norm_eps;
};
static_assert(sizeof(Ep4Params) == 464 && sizeof(Ep4FusedParams) == 536);

// Helper: within a physical XCC's AID (2 XCCs = n_wgs / 4 WGs), elect a deterministic local WG index
// [0 .. wgs_per_aid-1] so each AID's 2 XCCs partition all rows for their assigned peer cleanly!
__device__ __forceinline__ uint32_t aid_local_wg(const Ep4Params& p, int xcc, int bar_base, int slot) {
    // Pair of XCCs sharing the same xcc_peer_map[xcc] (auto-discovered AID) share 1 atomic counter!
    int my_peer = p.xcc_peer_map[xcc];
    int bucket = (my_peer >= 0) ? my_peer : p.rank;
    __shared__ uint32_t s_lwg;
    if (threadIdx.x == 0) s_lwg = add_agent32(&p.ipc[p.rank].local_bar[bar_base + slot * 4 + bucket], 1u);
    __syncthreads();
    return s_lwg;
}

// Helper: AID-localized peer flag publish & wait (each peer's AID publishes its OWN flag directly over
// its local xGMI PHY as soon as its AID finishes pushing — zero extra cross-AID hop on the flag!)
__device__ __forceinline__ void aid_sync_and_publish(
    const Ep4Params& p, uint32_t ep, int xcc, int n_wgs, int bar_wg_slot, int bar_rel_slot, int bar_aid_base,
    bool is_disp, int ep_counter_slot, bool aid_leaders_only = false) {
    const int rank = p.rank;
    const int slot = ep & 1u;
    const int my_peer = p.xcc_peer_map[xcc];
    const int wgs_per_aid = n_wgs >> 2;
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    int bucket = (my_peer >= 0) ? my_peer : rank;
    uint32_t aid_done = add_agent32(&p.ipc[rank].local_bar[bar_aid_base + slot * 4 + bucket], 1u) + 1u;
    const bool last_in_aid = aid_done == uint32_t(wgs_per_aid);
    if (last_in_aid) {
        st_sys32(&p.ipc[rank].local_bar[bar_aid_base + slot * 4 + bucket], 0u);
        st_sys32(&p.ipc[rank].local_bar[bar_wg_slot + slot * 4 + bucket], 0u);
        if (my_peer >= 0) {
            uint32_t* flg = is_disp
                ? &p.ipc[my_peer].disp_flags[(slot * 4 + rank) * 16]
                : &p.ipc[my_peer].comb_flags[(slot * 4 + rank) * 16];
            st_sys32(flg, ep);
        }
    }
    // Once an AID has drained, its leader represents every WG in that
    // bucket. The fused exchange only needs four rank-counter arrivals.
    if ((!aid_leaders_only || last_in_aid) &&
        add_agent32(&p.ipc[rank].local_bar[bar_rel_slot + slot], 1u) + 1u ==
            (aid_leaders_only ? EP_SIZE : uint32_t(n_wgs))) {
        st_sys32(&p.ipc[rank].local_bar[bar_rel_slot + slot], 0u);
        for (int d = 1; d < 4; ++d) {
            int peer = (rank + d) & 3;
            uint32_t* rx_flg = is_disp
                ? &p.ipc[rank].disp_flags[(slot * 4 + peer) * 16]
                : &p.ipc[rank].comb_flags[(slot * 4 + peer) * 16];
            while (ld_sys32(rx_flg) < ep) __builtin_amdgcn_s_sleep(1);
        }
        if (p.epoch == 0 && ep_counter_slot >= 0) st_sys32(&p.ipc[rank].local_bar[ep_counter_slot], ep);
        st_sys32(&p.ipc[rank].local_bar[bar_rel_slot + 2 + slot], ep);
    }
    while (ld_sys32(&p.ipc[rank].local_bar[bar_rel_slot + 2 + slot]) < ep) {
        __builtin_amdgcn_s_sleep(1);
    }
}

__device__ __forceinline__ uint32_t resolve_ep(const Ep4Params& p, int ep_counter_slot) {
    if (p.epoch != 0u) return p.epoch;
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0) s_ep = ld_sys32(&p.ipc[p.rank].local_bar[ep_counter_slot]) + 1u;
    __syncthreads();
    return s_ep;
}

// ======================================================================================
// KERNEL 1: XCC-AUTO-MAPPED 1-HOP xGMI FP8 EP4 DISPATCH (Zero buffer_wbl2!)
// ======================================================================================
// Grid: 304 WGs × 256 threads (all 8 physical XCCs × 38 CUs)
//   Phase 1 (Push): Each token row quantizes bf16 -> FP8 blk128 ONCE in registers and pushes
//     over 1-hop xGMI to ONLY the remote peer GPUs that own at least 1 of its top-8 experts!
//     (At M_local=128, ~90% of rows hit 2-3 remote peers, 4.19 KB/tok FP8 = 1.9x less BW than BF16!)
//     Self-rank rows copy directly to ep_x_out[rank*M_local + r] (0 xGMI!).
//   Phase 2 (Sync): 1-hop LLC flag wait (no host sync, no RCCL!).
//   Phase 3 (Unpack): Dequant FP8 blk128 -> ep_x_out[peer*M_local + r] and mask ep_ids_out to
//     owned experts [rank*64, (rank+1)*64), setting non-owned slots to -1 for Furnace V17!
extern "C" __global__ void __launch_bounds__(256, 2)
ep4_dispatch_fp8_xcc_kernel(Ep4Params p) {
    const int tid = threadIdx.x; // 0..255
    const int xcc = (int)hw_xcc_id();
    const int gwg = blockIdx.x;
    const int n_wgs = gridDim.x;
    const int rank = p.rank;
    const int Ml = p.M_local;
    const uint32_t ep = resolve_ep(p, 100);
    const int slot = ep & 1u;
    const int ep_lo = rank * EXP_PER_RANK;
    const int ep_hi = ep_lo + EXP_PER_RANK;
    const int blk128 = tid >> 3;     // 0..31
    const int lane8  = tid & 7;      // 0..7

    if (p.routing_mode == 1 && (n_wgs & 3) == 0 && xcc < 8) {
        // === AUTO-PROFILED AID-LOCALIZED XCC ROUTING ===
        // Each of the 3 remote peers is pushed EXCLUSIVELY by its auto-discovered local AID (2 XCCs)!
        // The 4th AID (xcc_peer_map == -1) handles the local self-copy (0 xGMI contention!).
        const int my_peer = p.xcc_peer_map[xcc];
        const int wgs_per_aid = n_wgs >> 2;
        const int lwg = (int)aid_local_wg(p, xcc, 32, slot);

        if (my_peer < 0) {
            // Local AID: copy self-rank rows directly into ep_x_out[rank*Ml + r] (0 xGMI, 0 quant!)
            for (int r = lwg; r < Ml; r += wgs_per_aid) {
                const uint4* src_v = reinterpret_cast<const uint4*>(p.x_local + (size_t)r * H_DIM + blk128 * 128 + lane8 * 16);
                uint4* self_dst = reinterpret_cast<uint4*>(p.ep_x_out + (size_t)(rank * Ml + r) * H_DIM + blk128 * 128 + lane8 * 16);
                self_dst[0] = src_v[0];
                self_dst[1] = src_v[1];
                if (tid < 8) {
                    int32_t eid = p.ids_local[r * 8 + tid];
                    p.ep_ids_out[(rank * Ml + r) * 8 + tid] = (eid >= ep_lo && eid < ep_hi) ? (eid - ep_lo) : -1;
                    p.ep_tw_out[(rank * Ml + r) * 8 + tid]  = p.tw_local[r * 8 + tid];
                }
            }
        } else {
            // Peer-local AID: quantize & push ONLY to `my_peer` over THIS AID's local xGMI PHY!
            const int plo = my_peer * EXP_PER_RANK, phi = plo + EXP_PER_RANK;
            for (int r = lwg; r < Ml; r += wgs_per_aid) {
                __shared__ int s_need;
                __shared__ int32_t s_ids[8];
                __shared__ float   s_tw[8];
                if (tid == 0) s_need = 0;
                if (tid < 8) {
                    int32_t eid = p.ids_local[r * 8 + tid];
                    s_ids[tid] = eid;
                    s_tw[tid]  = p.tw_local[r * 8 + tid];
                }
                __syncthreads();
                if (tid < 8) {
                    int32_t eid = s_ids[tid];
                    int32_t masked = (eid >= plo && eid < phi) ? (eid - plo) : -1;
                    size_t peer_row_base = (size_t)((slot * 4 + rank) * MAX_LOCAL_M + r);
                    st_sys32(&p.ipc[my_peer].disp_ids[peer_row_base * 8 + tid], uint32_t(masked));
                    st_sys32(&p.ipc[my_peer].disp_tw[peer_row_base * 8 + tid], __float_as_uint(s_tw[tid]));
                    if (masked >= 0) atomicOr(&s_need, 1);
                }
                __syncthreads();
                if (!s_need) continue;

                const uint4* src_v = reinterpret_cast<const uint4*>(p.x_local + (size_t)r * H_DIM + blk128 * 128 + lane8 * 16);
                uint4 v0 = src_v[0], v1 = src_v[1];
                uint16_t b[16];
                memcpy(b, &v0, 16); memcpy(b + 8, &v1, 16);
                float f[16], amax = 0.f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) { f[k] = bf16_to_f32(b[k]); amax = fmaxf(amax, fabsf(f[k])); }
                amax = fmaxf(amax, __shfl_xor(amax, 1));
                amax = fmaxf(amax, __shfl_xor(amax, 2));
                amax = fmaxf(amax, __shfl_xor(amax, 4));
                float sc = fmaxf(amax, 1e-10f) / 240.0f;
                float inv = 1.0f / sc;
                uint32_t pk[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(f[k * 4 + 0] * inv, f[k * 4 + 1] * inv, 0, false) & 0xFFFFu;
                    uint32_t hi = __builtin_amdgcn_cvt_pk_fp8_f32(f[k * 4 + 2] * inv, f[k * 4 + 3] * inv, 0, false) & 0xFFFFu;
                    pk[k] = lo | (hi << 16);
                }
                size_t peer_row_base = (size_t)((slot * 4 + rank) * MAX_LOCAL_M + r);
                uint4* dst_fp8 = reinterpret_cast<uint4*>(p.ipc[my_peer].disp_fp8 + peer_row_base * H_DIM + blk128 * 128 + lane8 * 16);
                st_sys128(dst_fp8, make_uint4(pk[0], pk[1], pk[2], pk[3]));
                if (lane8 == 0) st_sys32(&p.ipc[my_peer].disp_scale[peer_row_base * 32 + blk128], __float_as_uint(sc));
            }
        }
        __syncthreads();
        if (tid == 0) aid_sync_and_publish(p, ep, xcc, n_wgs, 32, 0, 40, true, 100);
        __syncthreads();
    } else {
        // === BLIND / UNIFORM BASELINE (routing_mode == 0) ===
        for (int r = gwg; r < Ml; r += n_wgs) {
            __shared__ uint32_t s_peer_mask;
            __shared__ int32_t  s_ids[8];
            __shared__ float    s_tw[8];
            if (tid < 8) {
                s_ids[tid] = p.ids_local[r * 8 + tid];
                s_tw[tid]  = p.tw_local[r * 8 + tid];
            }
            if (tid == 0) s_peer_mask = 0u;
            __syncthreads();
            if (tid < 8) {
                int dst = s_ids[tid] >> 6;
                if (dst >= 0 && dst < 4) atomicOr(&s_peer_mask, 1u << dst);
            }
            __syncthreads();
            uint32_t pmask = s_peer_mask;

            const uint4* src_v = reinterpret_cast<const uint4*>(p.x_local + (size_t)r * H_DIM + blk128 * 128 + lane8 * 16);
            uint4 v0 = src_v[0], v1 = src_v[1];
            uint4* self_dst = reinterpret_cast<uint4*>(p.ep_x_out + (size_t)(rank * Ml + r) * H_DIM + blk128 * 128 + lane8 * 16);
            self_dst[0] = v0; self_dst[1] = v1;
            if (tid < 8) {
                int32_t eid = s_ids[tid];
                p.ep_ids_out[(rank * Ml + r) * 8 + tid] = (eid >= ep_lo && eid < ep_hi) ? (eid - ep_lo) : -1;
                p.ep_tw_out[(rank * Ml + r) * 8 + tid]  = s_tw[tid];
            }
            uint16_t b[16];
            memcpy(b, &v0, 16); memcpy(b + 8, &v1, 16);
            float f[16], amax = 0.f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) { f[k] = bf16_to_f32(b[k]); amax = fmaxf(amax, fabsf(f[k])); }
            amax = fmaxf(amax, __shfl_xor(amax, 1));
            amax = fmaxf(amax, __shfl_xor(amax, 2));
            amax = fmaxf(amax, __shfl_xor(amax, 4));
            float sc = fmaxf(amax, 1e-10f) / 240.0f;
            float inv = 1.0f / sc;
            uint32_t pk[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(f[k * 4 + 0] * inv, f[k * 4 + 1] * inv, 0, false) & 0xFFFFu;
                uint32_t hi = __builtin_amdgcn_cvt_pk_fp8_f32(f[k * 4 + 2] * inv, f[k * 4 + 3] * inv, 0, false) & 0xFFFFu;
                pk[k] = lo | (hi << 16);
            }
            uint4 fp8_v = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            for (int d = 1; d < 4; ++d) {
                int peer = (rank + d) & 3;
                size_t peer_row_base = (size_t)((slot * 4 + rank) * MAX_LOCAL_M + r);
                if (pmask & (1u << peer)) {
                    uint4* dst_fp8 = reinterpret_cast<uint4*>(p.ipc[peer].disp_fp8 + peer_row_base * H_DIM + blk128 * 128 + lane8 * 16);
                    st_sys128(dst_fp8, fp8_v);
                    if (lane8 == 0) st_sys32(&p.ipc[peer].disp_scale[peer_row_base * 32 + blk128], __float_as_uint(sc));
                }
                if (tid < 8) {
                    int32_t eid = s_ids[tid];
                    int plo = peer * EXP_PER_RANK, phi = plo + EXP_PER_RANK;
                    int32_t masked = (eid >= plo && eid < phi) ? (eid - plo) : -1;
                    st_sys32(&p.ipc[peer].disp_ids[peer_row_base * 8 + tid], uint32_t(masked));
                    st_sys32(&p.ipc[peer].disp_tw[peer_row_base * 8 + tid], __float_as_uint(s_tw[tid]));
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            uint32_t done = add_agent32(&p.ipc[rank].local_bar[slot], 1u) + 1u;
            if (done == (uint32_t)n_wgs) {
                st_sys32(&p.ipc[rank].local_bar[slot], 0u);
                for (int d = 1; d < 4; ++d) {
                    int peer = (rank + d) & 3;
                    st_sys32(&p.ipc[peer].disp_flags[(slot * 4 + rank) * 16], ep);
                }
                for (int d = 1; d < 4; ++d) {
                    int peer = (rank + d) & 3;
                    while (ld_sys32(&p.ipc[rank].disp_flags[(slot * 4 + peer) * 16]) < ep) __builtin_amdgcn_s_sleep(1);
                }
                if (p.epoch == 0) st_sys32(&p.ipc[rank].local_bar[100], ep);
                st_sys32(&p.ipc[rank].local_bar[4 + slot], ep);
            }
            while (ld_sys32(&p.ipc[rank].local_bar[4 + slot]) < ep) __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
    }
    // 3. Unpack incoming FP8 rows from 3 peers -> ep_x_out[peer*Ml + r] (skipping unrouted rows!)
    for (int d = 1; d < 4; ++d) {
        int peer = (rank + d) & 3;
        for (int r = gwg; r < Ml; r += n_wgs) {
            size_t rx_row = (size_t)((slot * 4 + peer) * MAX_LOCAL_M + r);
            __shared__ int s_any_owned;
            if (tid == 0) s_any_owned = 0;
            __syncthreads();
            if (tid < 8) {
                int32_t eid = int32_t(ld_sys32(&p.ipc[rank].disp_ids[rx_row * 8 + tid]));
                float   twv = __uint_as_float(ld_sys32(&p.ipc[rank].disp_tw[rx_row * 8 + tid]));
                p.ep_ids_out[(peer * Ml + r) * 8 + tid] = eid;
                p.ep_tw_out[(peer * Ml + r) * 8 + tid]  = twv;
                if (eid >= 0) atomicOr(&s_any_owned, 1);
            }
            __syncthreads();
            if (!s_any_owned) continue;

            float sc = __uint_as_float(ld_sys32(&p.ipc[rank].disp_scale[rx_row * 32 + blk128]));
            const uint4* src_fp8 = reinterpret_cast<const uint4*>(p.ipc[rank].disp_fp8 + rx_row * H_DIM + blk128 * 128 + lane8 * 16);
            uint4 fv = ld_sys128(src_fp8);
            uint32_t pk[4] = {fv.x, fv.y, fv.z, fv.w};
            uint16_t out_b[16];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                // gfx942 hardware FP8 E4M3 -> F32 unpack (2 bytes at a time via cvt_pk_f32_fp8)
                typedef float v2f __attribute__((ext_vector_type(2)));
                v2f f01 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[k], false);
                v2f f23 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[k] >> 16, false);
                out_b[k * 4 + 0] = f32_to_bf16(f01[0] * sc);
                out_b[k * 4 + 1] = f32_to_bf16(f01[1] * sc);
                out_b[k * 4 + 2] = f32_to_bf16(f23[0] * sc);
                out_b[k * 4 + 3] = f32_to_bf16(f23[1] * sc);
            }
            uint4 o0, o1;
            memcpy(&o0, out_b, 16);
            memcpy(&o1, out_b + 8, 16);
            uint4* dst_bf16 = reinterpret_cast<uint4*>(p.ep_x_out + (size_t)(peer * Ml + r) * H_DIM + blk128 * 128 + lane8 * 16);
            dst_bf16[0] = o0;
            dst_bf16[1] = o1;
        }
    }
    (void)xcc;
}

// ======================================================================================
// KERNEL 2: XCC-AUTO-MAPPED 1-HOP xGMI BF16 EP4 COMBINE (Zero buffer_wbl2!)
// ======================================================================================
// Pushes each remote peer's partial MoE output [peer*Ml .. (peer+1)*Ml] back to Home GPU `peer`,
// waits for the 3 peers' partials for our Home rows [0..Ml-1], and sums all 4 -> y_local_out!
extern "C" __global__ void __launch_bounds__(256, 2)
ep4_combine_bf16_xcc_kernel(Ep4Params p) {
    const int tid = threadIdx.x;
    const int xcc = (int)hw_xcc_id();
    const int gwg = blockIdx.x;
    const int n_wgs = gridDim.x;
    const int rank = p.rank;
    const int Ml = p.M_local;
    const uint32_t ep = resolve_ep(p, 101);
    const int slot = ep & 1u;
    const int total_tasks = Ml * 2;

    if (p.routing_mode == 1 && (n_wgs & 3) == 0 && xcc < 8) {
        const int my_peer = p.xcc_peer_map[xcc];
        const int wgs_per_aid = n_wgs >> 2;
        const int lwg = (int)aid_local_wg(p, xcc, 48, slot);
        if (my_peer >= 0) {
            for (int task = lwg; task < total_tasks; task += wgs_per_aid) {
                int r = task >> 1;
                int h_off = (task & 1) * 2048 + tid * 8;
                uint4 v = *reinterpret_cast<const uint4*>(p.ep_y_in + (size_t)(my_peer * Ml + r) * H_DIM + h_off);
                uint4* dst = reinterpret_cast<uint4*>(p.ipc[my_peer].comb_bf16 + (size_t)((slot * 4 + rank) * MAX_LOCAL_M + r) * H_DIM + h_off);
                st_sys128(dst, v);
            }
        }
        __syncthreads();
        if (tid == 0) aid_sync_and_publish(p, ep, xcc, n_wgs, 48, 8, 56, false, 101);
        __syncthreads();
    } else {
        for (int task = gwg; task < total_tasks; task += n_wgs) {
            int r = task >> 1;
            int h_off = (task & 1) * 2048 + tid * 8;
            for (int d = 1; d < 4; ++d) {
                int home = (rank + d) & 3;
                uint4 v = *reinterpret_cast<const uint4*>(p.ep_y_in + (size_t)(home * Ml + r) * H_DIM + h_off);
                uint4* dst = reinterpret_cast<uint4*>(p.ipc[home].comb_bf16 + (size_t)((slot * 4 + rank) * MAX_LOCAL_M + r) * H_DIM + h_off);
                st_sys128(dst, v);
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            uint32_t done = add_agent32(&p.ipc[rank].local_bar[8 + slot], 1u) + 1u;
            if (done == (uint32_t)n_wgs) {
                st_sys32(&p.ipc[rank].local_bar[8 + slot], 0u);
                for (int d = 1; d < 4; ++d) {
                    int home = (rank + d) & 3;
                    st_sys32(&p.ipc[home].comb_flags[(slot * 4 + rank) * 16], ep);
                }
                for (int d = 1; d < 4; ++d) {
                    int peer = (rank + d) & 3;
                    while (ld_sys32(&p.ipc[rank].comb_flags[(slot * 4 + peer) * 16]) < ep) __builtin_amdgcn_s_sleep(1);
                }
                if (p.epoch == 0) st_sys32(&p.ipc[rank].local_bar[101], ep);
                st_sys32(&p.ipc[rank].local_bar[12 + slot], ep);
            }
            while (ld_sys32(&p.ipc[rank].local_bar[12 + slot]) < ep) __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
    }
    for (int task = gwg; task < total_tasks; task += n_wgs) {
        int r = task >> 1;
        int h_off = (task & 1) * 2048 + tid * 8;
        const void* p1 = p.ipc[rank].comb_bf16 + (size_t)((slot * 4 + ((rank + 1) & 3)) * MAX_LOCAL_M + r) * H_DIM + h_off;
        const void* p2 = p.ipc[rank].comb_bf16 + (size_t)((slot * 4 + ((rank + 2) & 3)) * MAX_LOCAL_M + r) * H_DIM + h_off;
        const void* p3 = p.ipc[rank].comb_bf16 + (size_t)((slot * 4 + ((rank + 3) & 3)) * MAX_LOCAL_M + r) * H_DIM + h_off;
        v4u v1, v2, v3;
        asm volatile(
            "global_load_dwordx4 %0, %3, off sc0 sc1\n"
            "global_load_dwordx4 %1, %4, off sc0 sc1\n"
            "global_load_dwordx4 %2, %5, off sc0 sc1\n"
            "s_waitcnt vmcnt(0)\n"
            : "=v"(v1), "=v"(v2), "=v"(v3)
            : "v"(p1), "v"(p2), "v"(p3) : "memory");
        uint4 sv = *reinterpret_cast<const uint4*>(p.ep_y_in + (size_t)(rank * Ml + r) * H_DIM + h_off);
        uint32_t s[4] = {sv.x, sv.y, sv.z, sv.w};
        uint32_t out_u[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a0 = bf16_to_f32(s[k] & 0xFFFFu) + bf16_to_f32(v1[k] & 0xFFFFu)
                     + bf16_to_f32(v2[k] & 0xFFFFu) + bf16_to_f32(v3[k] & 0xFFFFu);
            float a1 = bf16_to_f32(s[k] >> 16)     + bf16_to_f32(v1[k] >> 16)
                     + bf16_to_f32(v2[k] >> 16)     + bf16_to_f32(v3[k] >> 16);
            out_u[k] = uint32_t(f32_to_bf16(a0)) | (uint32_t(f32_to_bf16(a1)) << 16);
        }
        *reinterpret_cast<uint4*>(p.y_local_out + (size_t)r * H_DIM + h_off) = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
    }
}

// ======================================================================================
// KERNEL 3: FAST FP8 BLK128 1-HOP xGMI EP4 COMBINE (2x LESS xGMI TRAFFIC THAN BF16!)
// ======================================================================================
extern "C" __global__ void __launch_bounds__(256, 2)
ep4_combine_fp8_xcc_kernel(Ep4Params p) {
    const int tid = threadIdx.x;
    const int xcc = (int)hw_xcc_id();
    const int gwg = blockIdx.x;
    const int n_wgs = gridDim.x;
    const int rank = p.rank;
    const int Ml = p.M_local;
    const uint32_t ep = resolve_ep(p, 101);
    const int slot = ep & 1u;
    const int blk128 = tid >> 3;
    const int lane8  = tid & 7;

    if (p.routing_mode == 1 && (n_wgs & 3) == 0 && xcc < 8) {
        const int my_peer = p.xcc_peer_map[xcc];
        const int wgs_per_aid = n_wgs >> 2;
        const int lwg = (int)aid_local_wg(p, xcc, 64, slot);
        if (my_peer >= 0) {
            for (int r = lwg; r < Ml; r += wgs_per_aid) {
                const uint4* src = reinterpret_cast<const uint4*>(p.ep_y_in + (size_t)(my_peer * Ml + r) * H_DIM + blk128 * 128 + lane8 * 16);
                uint4 v0 = src[0], v1 = src[1];
                uint16_t b[16];
                memcpy(b, &v0, 16); memcpy(b + 8, &v1, 16);
                float f[16], amax = 0.f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) { f[k] = bf16_to_f32(b[k]); amax = fmaxf(amax, fabsf(f[k])); }
                amax = fmaxf(amax, __shfl_xor(amax, 1));
                amax = fmaxf(amax, __shfl_xor(amax, 2));
                amax = fmaxf(amax, __shfl_xor(amax, 4));
                float sc = fmaxf(amax, 1e-10f) / 240.0f;
                float inv = 1.0f / sc;
                uint32_t pk[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(f[k * 4 + 0] * inv, f[k * 4 + 1] * inv, 0, false) & 0xFFFFu;
                    uint32_t hi = __builtin_amdgcn_cvt_pk_fp8_f32(f[k * 4 + 2] * inv, f[k * 4 + 3] * inv, 0, false) & 0xFFFFu;
                    pk[k] = lo | (hi << 16);
                }
                size_t dst_row = (size_t)((slot * 4 + rank) * MAX_LOCAL_M + r);
                uint4* dst_fp8 = reinterpret_cast<uint4*>(p.ipc[my_peer].comb_fp8 + dst_row * H_DIM + blk128 * 128 + lane8 * 16);
                st_sys128(dst_fp8, make_uint4(pk[0], pk[1], pk[2], pk[3]));
                if (lane8 == 0) st_sys32(&p.ipc[my_peer].comb_scale[dst_row * 32 + blk128], __float_as_uint(sc));
            }
        }
        __syncthreads();
        if (tid == 0) aid_sync_and_publish(p, ep, xcc, n_wgs, 64, 16, 72, false, 101);
        __syncthreads();
    } else {
        for (int d = 1; d < 4; ++d) {
            int home = (rank + d) & 3;
            for (int r = gwg; r < Ml; r += n_wgs) {
                const uint4* src = reinterpret_cast<const uint4*>(p.ep_y_in + (size_t)(home * Ml + r) * H_DIM + blk128 * 128 + lane8 * 16);
                uint4 v0 = src[0], v1 = src[1];
                uint16_t b[16];
                memcpy(b, &v0, 16); memcpy(b + 8, &v1, 16);
                float f[16], amax = 0.f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) { f[k] = bf16_to_f32(b[k]); amax = fmaxf(amax, fabsf(f[k])); }
                amax = fmaxf(amax, __shfl_xor(amax, 1));
                amax = fmaxf(amax, __shfl_xor(amax, 2));
                amax = fmaxf(amax, __shfl_xor(amax, 4));
                float sc = fmaxf(amax, 1e-10f) / 240.0f;
                float inv = 1.0f / sc;
                uint32_t pk[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(f[k * 4 + 0] * inv, f[k * 4 + 1] * inv, 0, false) & 0xFFFFu;
                    uint32_t hi = __builtin_amdgcn_cvt_pk_fp8_f32(f[k * 4 + 2] * inv, f[k * 4 + 3] * inv, 0, false) & 0xFFFFu;
                    pk[k] = lo | (hi << 16);
                }
                size_t dst_row = (size_t)((slot * 4 + rank) * MAX_LOCAL_M + r);
                uint4* dst_fp8 = reinterpret_cast<uint4*>(p.ipc[home].comb_fp8 + dst_row * H_DIM + blk128 * 128 + lane8 * 16);
                st_sys128(dst_fp8, make_uint4(pk[0], pk[1], pk[2], pk[3]));
                if (lane8 == 0) st_sys32(&p.ipc[home].comb_scale[dst_row * 32 + blk128], __float_as_uint(sc));
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            uint32_t done = add_agent32(&p.ipc[rank].local_bar[16 + slot], 1u) + 1u;
            if (done == (uint32_t)n_wgs) {
                st_sys32(&p.ipc[rank].local_bar[16 + slot], 0u);
                for (int d = 1; d < 4; ++d) {
                    int home = (rank + d) & 3;
                    st_sys32(&p.ipc[home].comb_flags[(slot * 4 + rank) * 16], ep);
                }
                for (int d = 1; d < 4; ++d) {
                    int peer = (rank + d) & 3;
                    while (ld_sys32(&p.ipc[rank].comb_flags[(slot * 4 + peer) * 16]) < ep) __builtin_amdgcn_s_sleep(1);
                }
                if (p.epoch == 0) st_sys32(&p.ipc[rank].local_bar[101], ep);
                st_sys32(&p.ipc[rank].local_bar[20 + slot], ep);
            }
            while (ld_sys32(&p.ipc[rank].local_bar[20 + slot]) < ep) __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
    }
    for (int r = gwg; r < Ml; r += n_wgs) {
        int p1 = (rank + 1) & 3, p2 = (rank + 2) & 3, p3 = (rank + 3) & 3;
        size_t r1 = (size_t)((slot * 4 + p1) * MAX_LOCAL_M + r);
        size_t r2 = (size_t)((slot * 4 + p2) * MAX_LOCAL_M + r);
        size_t r3 = (size_t)((slot * 4 + p3) * MAX_LOCAL_M + r);
        const void* a1 = p.ipc[rank].comb_fp8 + r1 * H_DIM + blk128 * 128 + lane8 * 16;
        const void* a2 = p.ipc[rank].comb_fp8 + r2 * H_DIM + blk128 * 128 + lane8 * 16;
        const void* a3 = p.ipc[rank].comb_fp8 + r3 * H_DIM + blk128 * 128 + lane8 * 16;
        v4u f1, f2, f3;
        asm volatile(
            "global_load_dwordx4 %0, %3, off sc0 sc1\n"
            "global_load_dwordx4 %1, %4, off sc0 sc1\n"
            "global_load_dwordx4 %2, %5, off sc0 sc1\n"
            "s_waitcnt vmcnt(0)\n"
            : "=v"(f1), "=v"(f2), "=v"(f3)
            : "v"(a1), "v"(a2), "v"(a3) : "memory");
        float sc1 = __uint_as_float(ld_sys32(&p.ipc[rank].comb_scale[r1 * 32 + blk128]));
        float sc2 = __uint_as_float(ld_sys32(&p.ipc[rank].comb_scale[r2 * 32 + blk128]));
        float sc3 = __uint_as_float(ld_sys32(&p.ipc[rank].comb_scale[r3 * 32 + blk128]));

        const uint4* s_self = reinterpret_cast<const uint4*>(p.ep_y_in + (size_t)(rank * Ml + r) * H_DIM + blk128 * 128 + lane8 * 16);
        uint4 sv0 = s_self[0], sv1 = s_self[1];
        uint16_t bs[16];
        memcpy(bs, &sv0, 16); memcpy(bs + 8, &sv1, 16);
        uint16_t bout[16];
        typedef float v2f __attribute__((ext_vector_type(2)));
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            v2f a10 = __builtin_amdgcn_cvt_pk_f32_fp8(f1[k], false)       * sc1;
            v2f a11 = __builtin_amdgcn_cvt_pk_f32_fp8(f1[k] >> 16, false) * sc1;
            v2f a20 = __builtin_amdgcn_cvt_pk_f32_fp8(f2[k], false)       * sc2;
            v2f a21 = __builtin_amdgcn_cvt_pk_f32_fp8(f2[k] >> 16, false) * sc2;
            v2f a30 = __builtin_amdgcn_cvt_pk_f32_fp8(f3[k], false)       * sc3;
            v2f a31 = __builtin_amdgcn_cvt_pk_f32_fp8(f3[k] >> 16, false) * sc3;
            bout[k*4 + 0] = f32_to_bf16(bf16_to_f32(bs[k*4 + 0]) + a10[0] + a20[0] + a30[0]);
            bout[k*4 + 1] = f32_to_bf16(bf16_to_f32(bs[k*4 + 1]) + a10[1] + a20[1] + a30[1]);
            bout[k*4 + 2] = f32_to_bf16(bf16_to_f32(bs[k*4 + 2]) + a11[0] + a21[0] + a31[0]);
            bout[k*4 + 3] = f32_to_bf16(bf16_to_f32(bs[k*4 + 3]) + a11[1] + a21[1] + a31[1]);
        }
        uint4 ov0, ov1;
        memcpy(&ov0, bout, 16); memcpy(&ov1, bout + 8, 16);
        uint4* dst = reinterpret_cast<uint4*>(p.y_local_out + (size_t)r * H_DIM + blk128 * 128 + lane8 * 16);
        dst[0] = ov0; dst[1] = ov1;
    }
}

// ======================================================================================
// KERNEL 4: 4-GPU TP4 1-HOP xGMI BF16 ALL-REDUCE (apples-to-apples TP4 baseline!)
// ======================================================================================
extern "C" __global__ void __launch_bounds__(256, 2)
tp4_ar_bf16_xcc_kernel(Ep4Params p) {
    const int tid = threadIdx.x;
    const int xcc = (int)hw_xcc_id();
    const int gwg = blockIdx.x;
    const int n_wgs = gridDim.x;
    const int rank = p.rank;
    const int M = p.M_local;
    const uint32_t ep = resolve_ep(p, 101);
    const int slot = ep & 1u;
    const int total_tasks = M * 2;

    if (p.routing_mode == 1 && M > 16 && (n_wgs & 3) == 0 && xcc < 8) {
        const int my_peer = p.xcc_peer_map[xcc];
        const int wgs_per_aid = n_wgs >> 2;
        const int lwg = (int)aid_local_wg(p, xcc, 80, slot);
        if (my_peer >= 0) {
            for (int task = lwg; task < total_tasks; task += wgs_per_aid) {
                int r = task >> 1;
                int h_off = (task & 1) * 2048 + tid * 8;
                uint4 v = *reinterpret_cast<const uint4*>(p.ep_y_in + (size_t)r * H_DIM + h_off);
                uint4* dst = reinterpret_cast<uint4*>(p.ipc[my_peer].comb_bf16 + (size_t)((slot * 4 + rank) * MAX_LOCAL_M + r) * H_DIM + h_off);
                st_sys128(dst, v);
            }
        }
        __syncthreads();
        if (tid == 0) aid_sync_and_publish(p, ep, xcc, n_wgs, 80, 24, 88, false, 101);
        __syncthreads();
    } else {
        for (int task = gwg; task < total_tasks; task += n_wgs) {
            int r = task >> 1;
            int h_off = (task & 1) * 2048 + tid * 8;
            uint4 v = *reinterpret_cast<const uint4*>(p.ep_y_in + (size_t)r * H_DIM + h_off);
            for (int d = 1; d < 4; ++d) {
                int peer = (rank + d) & 3;
                uint4* dst = reinterpret_cast<uint4*>(p.ipc[peer].comb_bf16 + (size_t)((slot * 4 + rank) * MAX_LOCAL_M + r) * H_DIM + h_off);
                st_sys128(dst, v);
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            uint32_t done = add_agent32(&p.ipc[rank].local_bar[24 + slot], 1u) + 1u;
            if (done == (uint32_t)n_wgs) {
                st_sys32(&p.ipc[rank].local_bar[24 + slot], 0u);
                for (int d = 1; d < 4; ++d) {
                    int peer = (rank + d) & 3;
                    st_sys32(&p.ipc[peer].comb_flags[(slot * 4 + rank) * 16], ep);
                }
                for (int d = 1; d < 4; ++d) {
                    int peer = (rank + d) & 3;
                    while (ld_sys32(&p.ipc[rank].comb_flags[(slot * 4 + peer) * 16]) < ep) __builtin_amdgcn_s_sleep(1);
                }
                if (p.epoch == 0) st_sys32(&p.ipc[rank].local_bar[101], ep);
                st_sys32(&p.ipc[rank].local_bar[28 + slot], ep);
            }
            while (ld_sys32(&p.ipc[rank].local_bar[28 + slot]) < ep) __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
    }
    for (int task = gwg; task < total_tasks; task += n_wgs) {
        int r = task >> 1;
        int h_off = (task & 1) * 2048 + tid * 8;
        const void* p1 = p.ipc[rank].comb_bf16 + (size_t)((slot * 4 + ((rank + 1) & 3)) * MAX_LOCAL_M + r) * H_DIM + h_off;
        const void* p2 = p.ipc[rank].comb_bf16 + (size_t)((slot * 4 + ((rank + 2) & 3)) * MAX_LOCAL_M + r) * H_DIM + h_off;
        const void* p3 = p.ipc[rank].comb_bf16 + (size_t)((slot * 4 + ((rank + 3) & 3)) * MAX_LOCAL_M + r) * H_DIM + h_off;
        v4u v1, v2, v3;
        asm volatile(
            "global_load_dwordx4 %0, %3, off sc0 sc1\n"
            "global_load_dwordx4 %1, %4, off sc0 sc1\n"
            "global_load_dwordx4 %2, %5, off sc0 sc1\n"
            "s_waitcnt vmcnt(0)\n"
            : "=v"(v1), "=v"(v2), "=v"(v3)
            : "v"(p1), "v"(p2), "v"(p3) : "memory");
        uint4 sv = *reinterpret_cast<const uint4*>(p.ep_y_in + (size_t)r * H_DIM + h_off);
        uint32_t s[4] = {sv.x, sv.y, sv.z, sv.w};
        uint32_t out_u[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a0 = bf16_to_f32(s[k] & 0xFFFFu) + bf16_to_f32(v1[k] & 0xFFFFu)
                     + bf16_to_f32(v2[k] & 0xFFFFu) + bf16_to_f32(v3[k] & 0xFFFFu);
            float a1 = bf16_to_f32(s[k] >> 16)     + bf16_to_f32(v1[k] >> 16)
                     + bf16_to_f32(v2[k] >> 16)     + bf16_to_f32(v3[k] >> 16);
            out_u[k] = uint32_t(f32_to_bf16(a0)) | (uint32_t(f32_to_bf16(a1)) << 16);
        }
        *reinterpret_cast<uint4*>(p.y_local_out + (size_t)r * H_DIM + h_off) = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
    }
}

// ======================================================================================
// C ABI Wrapper for Python ctypes / PyTorch + Real Furnace mimo_mxfp4_moe Integration
// ======================================================================================
struct Ep4RuntimeCtx {
    RuntimeHwPlan plan;
    Ep4IpcBuf ipc[4];
    uint32_t epoch;
    int routing_mode; // 0 = off (uniform), 1 = auto AID-localized, 2 = anti-profiled worst AIDs!
};

static Ep4RuntimeCtx* g_ctx = nullptr;

static void fill_routing_map(Ep4Params& p, int g, int rmode) {
    p.routing_mode = (rmode == 0) ? 0 : 1;
    for (int q = 0; q < 4; ++q) {
        p.fast_bw_xcc[q]  = g_ctx->plan.fast_bw_xcc[g][q];
        p.fast_lat_xcc[q] = g_ctx->plan.fast_lat_xcc[g][q];
        p.ipc[q] = g_ctx->ipc[q];
    }
    if (rmode == 2) {
        // Anti-profiled worst distinct-AID assignment (assigns peers to HIGHEST latency distinct AIDs!)
        int peers[3], np = 0;
        for (int d = 0; d < 4; ++d) if (d != g) peers[np++] = d;
        int best_w[3] = {0, 1, 2};
        double max_cost = -1.0;
        for (int a0 = 0; a0 < 4; ++a0)
        for (int a1 = 0; a1 < 4; ++a1) if (a1 != a0)
        for (int a2 = 0; a2 < 4; ++a2) if (a2 != a0 && a2 != a1) {
            int as[3] = {a0, a1, a2};
            double c = 0.0;
            for (int i = 0; i < 3; ++i) {
                double ml = 0.0;
                for (int x = 0; x < 8; ++x)
                    if (g_ctx->plan.aid_of_xcc[g][x] == as[i] && g_ctx->plan.lat_ns[g][peers[i]][x] > ml)
                        ml = g_ctx->plan.lat_ns[g][peers[i]][x];
                c += ml;
            }
            if (c > max_cost) { max_cost = c; best_w[0] = a0; best_w[1] = a1; best_w[2] = a2; }
        }
        for (int x = 0; x < 8; ++x) {
            p.xcc_peer_map[x] = -1;
            for (int i = 0; i < 3; ++i)
                if (g_ctx->plan.aid_of_xcc[g][x] == best_w[i]) p.xcc_peer_map[x] = peers[i];
        }
    } else if (rmode == 3) {
        // Naive fixed-XCC mapping (no auto-profiling: blindly maps XCC 0,1->peer0, 2,3->peer1, 4,5->peer2)
        int peers[3], np = 0;
        for (int d = 0; d < 4; ++d) if (d != g) peers[np++] = d;
        for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = (x < 6) ? peers[x >> 1] : -1;
    } else {
        for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = g_ctx->plan.xcc_peer_map[g][x];
    }
}

extern "C" int ep4_rt_init(int num_gpus) {
    if (g_ctx) return 0;
    g_ctx = new Ep4RuntimeCtx();
    g_ctx->plan = run_startup_hw_autoprofile(num_gpus);
    g_ctx->epoch = 0;
    g_ctx->routing_mode = 1; // default: auto AID-localized XCC routing ON!

    for (int g = 0; g < num_gpus; ++g) {
        (void)hipSetDevice(g);
        auto& b = g_ctx->ipc[g];
        (void)hipMalloc(&b.disp_fp8,   2ULL * 4 * MAX_LOCAL_M * H_DIM);
        (void)hipMalloc(&b.disp_scale, 2ULL * 4 * MAX_LOCAL_M * 32 * sizeof(float));
        (void)hipMalloc(&b.disp_ids,   2ULL * 4 * MAX_LOCAL_M * 8 * sizeof(int32_t));
        (void)hipMalloc(&b.disp_tw,    2ULL * 4 * MAX_LOCAL_M * 8 * sizeof(float));
        (void)hipMalloc(&b.disp_flags, 2ULL * 4 * 16 * sizeof(uint32_t));
        (void)hipMalloc(&b.comb_bf16,  2ULL * 4 * MAX_LOCAL_M * H_DIM * sizeof(uint16_t));
        (void)hipMalloc(&b.comb_fp8,   2ULL * 4 * MAX_LOCAL_M * H_DIM);
        (void)hipMalloc(&b.comb_scale, 2ULL * 4 * MAX_LOCAL_M * 32 * sizeof(float));
        (void)hipMalloc(&b.comb_flags, 2ULL * 4 * 16 * sizeof(uint32_t));
        (void)hipMalloc(&b.local_bar,  128 * sizeof(uint32_t));
        (void)hipMemset(b.disp_flags, 0, 2ULL * 4 * 16 * sizeof(uint32_t));
        (void)hipMemset(b.comb_flags, 0, 2ULL * 4 * 16 * sizeof(uint32_t));
        (void)hipMemset(b.local_bar,  0, 128 * sizeof(uint32_t));
        (void)hipStreamSynchronize(nullptr);
    }
    return 0;
}

extern "C" void ep4_rt_set_routing_mode(int mode) { if (g_ctx) g_ctx->routing_mode = mode; }
extern "C" double ep4_rt_profile_ms() { return g_ctx ? g_ctx->plan.profile_ms : 0.0; }

extern "C" int ep4_rt_dispatch_all4(
    int M_local,
    uint64_t* x_local_ptrs, uint64_t* ids_local_ptrs, uint64_t* tw_local_ptrs,
    uint64_t* ep_x_out_ptrs, uint64_t* ep_ids_out_ptrs, uint64_t* ep_tw_out_ptrs,
    uint64_t* streams) {

    uint32_t ep = ++g_ctx->epoch;
    int grid = (M_local <= 32) ? 64 : 128;
    for (int g = 0; g < 4; ++g) {
        (void)hipSetDevice(g);
        Ep4Params p{};
        p.rank = g; p.M_local = M_local; p.epoch = ep;
        fill_routing_map(p, g, g_ctx->routing_mode);
        p.x_local    = reinterpret_cast<const uint16_t*>(x_local_ptrs[g]);
        p.ids_local  = reinterpret_cast<const int32_t*>(ids_local_ptrs[g]);
        p.tw_local   = reinterpret_cast<const float*>(tw_local_ptrs[g]);
        p.ep_x_out   = reinterpret_cast<uint16_t*>(ep_x_out_ptrs[g]);
        p.ep_ids_out = reinterpret_cast<int32_t*>(ep_ids_out_ptrs[g]);
        p.ep_tw_out  = reinterpret_cast<float*>(ep_tw_out_ptrs[g]);
        hipLaunchKernelGGL(ep4_dispatch_fp8_xcc_kernel, dim3(grid), dim3(256), 0, (hipStream_t)streams[g], p);
    }
    return 0;
}

extern "C" int ep4_rt_combine_all4(
    int M_local,
    uint64_t* ep_y_in_ptrs, uint64_t* y_local_out_ptrs,
    uint64_t* streams) {

    uint32_t ep = g_ctx->epoch;
    int grid = (M_local <= 32) ? 64 : 256;
    for (int g = 0; g < 4; ++g) {
        (void)hipSetDevice(g);
        Ep4Params p{};
        p.rank = g; p.M_local = M_local; p.epoch = ep;
        fill_routing_map(p, g, g_ctx->routing_mode);
        p.ep_y_in     = reinterpret_cast<const uint16_t*>(ep_y_in_ptrs[g]);
        p.y_local_out = reinterpret_cast<uint16_t*>(y_local_out_ptrs[g]);
        hipLaunchKernelGGL(ep4_combine_bf16_xcc_kernel, dim3(grid), dim3(256), 0, (hipStream_t)streams[g], p);
    }
    return 0;
}

extern "C" int ep4_rt_combine_fp8_all4(
    int M_local,
    uint64_t* ep_y_in_ptrs, uint64_t* y_local_out_ptrs,
    uint64_t* streams) {

    uint32_t ep = ++g_ctx->epoch;
    int grid = (M_local <= 32) ? 64 : 128;
    for (int g = 0; g < 4; ++g) {
        (void)hipSetDevice(g);
        Ep4Params p{};
        p.rank = g; p.M_local = M_local; p.epoch = ep;
        fill_routing_map(p, g, g_ctx->routing_mode);
        p.ep_y_in     = reinterpret_cast<const uint16_t*>(ep_y_in_ptrs[g]);
        p.y_local_out = reinterpret_cast<uint16_t*>(y_local_out_ptrs[g]);
        hipLaunchKernelGGL(ep4_combine_fp8_xcc_kernel, dim3(grid), dim3(256), 0, (hipStream_t)streams[g], p);
    }
    return 0;
}

extern "C" int ep4_rt_tp4_ar_all4(
    int M_global,
    uint64_t* in_ptrs, uint64_t* out_ptrs,
    uint64_t* streams) {

    uint32_t ep = ++g_ctx->epoch;
    int grid = (M_global <= 32) ? 64 : 256;
    for (int g = 0; g < 4; ++g) {
        (void)hipSetDevice(g);
        Ep4Params p{};
        p.rank = g; p.M_local = M_global; p.epoch = ep;
        fill_routing_map(p, g, g_ctx->routing_mode);
        p.ep_y_in     = reinterpret_cast<const uint16_t*>(in_ptrs[g]);
        p.y_local_out = reinterpret_cast<uint16_t*>(out_ptrs[g]);
        hipLaunchKernelGGL(tp4_ar_bf16_xcc_kernel, dim3(grid), dim3(256), 0, (hipStream_t)streams[g], p);
    }
    return 0;
}

// Direct single-GPU stream launchers for HIP-Graph-capturable DP4+EP4 execution in Laminar
// (caller populates Ep4Params with aql_->ep4_ipcs(), aql_->xcc_peer_map(), and epoch=0 for auto-epoch!).
extern "C" int ep4_xgmi_dispatch_fp8_launch(const void* params_ptr, int grid_wgs, void* stream) {
    const auto& p = *reinterpret_cast<const Ep4Params*>(params_ptr);
    if (p.M_local <= 0 || p.M_local > MAX_LOCAL_M) return -1;
    int grid = (grid_wgs > 0) ? grid_wgs : ((p.M_local <= 32) ? 64 : 128);
    hipLaunchKernelGGL(ep4_dispatch_fp8_xcc_kernel, dim3(grid), dim3(256), 0, (hipStream_t)stream, p);
    return (int)hipGetLastError();
}

extern "C" int ep4_xgmi_combine_bf16_launch(const void* params_ptr, int grid_wgs, void* stream) {
    const auto& p = *reinterpret_cast<const Ep4Params*>(params_ptr);
    if (p.M_local <= 0 || p.M_local > MAX_LOCAL_M) return -1;
    int grid = (grid_wgs > 0) ? grid_wgs : ((p.M_local <= 32) ? 64 : 256);
    hipLaunchKernelGGL(ep4_combine_bf16_xcc_kernel, dim3(grid), dim3(256), 0, (hipStream_t)stream, p);
    return (int)hipGetLastError();
}

extern "C" int ep4_xgmi_combine_fp8_launch(const void* params_ptr, int grid_wgs, void* stream) {
    const auto& p = *reinterpret_cast<const Ep4Params*>(params_ptr);
    if (p.M_local <= 0 || p.M_local > MAX_LOCAL_M) return -1;
    int grid = (grid_wgs > 0) ? grid_wgs : ((p.M_local <= 32) ? 64 : 128);
    hipLaunchKernelGGL(ep4_combine_fp8_xcc_kernel, dim3(grid), dim3(256), 0, (hipStream_t)stream, p);
    return (int)hipGetLastError();
}

namespace fused_ep4 {
constexpr int blocks = H_DIM / 128;
using words2 = uint32_t __attribute__((ext_vector_type(2)));
using halves8 = _Float16 __attribute__((ext_vector_type(8)));
using bits8 = uint16_t __attribute__((ext_vector_type(8)));

// Relaxed system-scope loads compile to sc0 sc1 on gfx942. Unlike a
// waitcnt inside each load, this lets LLVM overlap independent peer reads.
template<typename T>
__device__ __forceinline__ T wire_load(const T* addr) {
    return __hip_atomic_load(addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint32_t pack4(float a, float b, float c, float d) {
    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
}

// The four DPP steps stay inside a 16-lane row. Mirroring a subgroup
// exchanges equal-sized, already-reduced halves (the same XOR sum tree).
template<int Ctrl>
__device__ __forceinline__ float dpp(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), Ctrl, 15, 15, false));
}

template<bool Sum>
__device__ __forceinline__ float merge(float a, float b) {
    return Sum ? a+b : fmaxf(a,b);
}

template<int Width, bool Sum = false>
__device__ __forceinline__ float group_reduce(float v) {
    v = merge<Sum>(v, dpp<0xb1>(v)); // [1,0,3,2]
    v = merge<Sum>(v, dpp<0x4e>(v)); // [2,3,0,1]
    v = merge<Sum>(v, dpp<0x141>(v)); // half-row mirror
    if constexpr (Width >= 16) v = merge<Sum>(v, dpp<0x140>(v)); // row mirror
    if constexpr (Width == 64) {
        v = merge<Sum>(v, __shfl_xor(v, 16));
        v = merge<Sum>(v, __shfl_xor(v, 32));
    }
    return v;
}

__device__ __forceinline__ int wire_row(unsigned epoch, int src, int row) {
    return (((epoch & 1u) * EP_SIZE + src) * MAX_LOCAL_M) + row;
}

// Match the legacy epoch counters, flag indices and per-AID publish protocol.
// Drain every producer wave before its WG leader can announce completion.
template<bool Dispatch>
__device__ __forceinline__ void exchange_barrier(const Ep4Params& p, uint32_t ep, int xcc, bool routed) {
    constexpr int wg_base = Dispatch ? 32 : 64, bar = Dispatch ? 0 : 16;
    constexpr int counter = Dispatch ? 100 : 101;
    const int slot = ep & 1u;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        if (routed) {
            aid_sync_and_publish(p, ep, xcc, gridDim.x, wg_base, bar, wg_base + 8, Dispatch, counter, true);
        } else {
            const auto& local = p.ipc[p.rank];
            if (add_agent32(local.local_bar + bar + slot, 1u) + 1u == gridDim.x) {
                st_sys32(local.local_bar + bar + slot, 0u);
                for (int d = 1; d < EP_SIZE; ++d) {
                    const auto& dest = p.ipc[(p.rank + d) & 3];
                    auto* flags = Dispatch ? dest.disp_flags : dest.comb_flags;
                    st_sys32(flags + (slot * EP_SIZE + p.rank) * 16, ep);
                }
                auto* flags = Dispatch ? local.disp_flags : local.comb_flags;
                for (int d = 1; d < EP_SIZE; ++d) {
                    int src = (p.rank + d) & 3;
                    while (ld_sys32(flags + (slot * EP_SIZE + src) * 16) < ep) __builtin_amdgcn_s_sleep(1);
                }
                if (!p.epoch) st_sys32(local.local_bar + counter, ep);
                st_sys32(local.local_bar + bar + 4 + slot, ep);
            }
            while (ld_sys32(local.local_bar + bar + 4 + slot) < ep) __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
}

// A WG owns one destination on routed grids; on uniform grids it computes
// the EO pair only once and multicasts it to the destinations needing it.
template<bool Routed>
__device__ __forceinline__ void dispatch_rows(const Ep4FusedParams& f, uint32_t ep,
                                              int first, int stride, int peer) {
    const auto& p = f.base;
    const int tid = threadIdx.x, lane8 = tid & 7;
    const int local_base = p.rank * p.M_local;
    const int begin = Routed ? peer : 0, end = Routed ? peer + 1 : EP_SIZE;
    for (int r = first; r < p.M_local; r += stride) {
        const int wire = wire_row(ep, p.rank, r);
        // Each wave reads the same eight IDs. Only wave 0 publishes routes.
        const int id = p.ids_local[r*TOPK + (tid & (TOPK-1))];
        const float wt = tid < TOPK ? p.tw_local[r*TOPK + tid] : 0.f;
        unsigned mask = 0;
        for (int dest = begin; dest < end; ++dest) {
            const bool owned = unsigned(id) / EXP_PER_RANK == unsigned(dest);
            if (__ballot(owned)) mask |= 1u << dest;
            if (tid < TOPK) {
                int masked = owned ? id - dest*EXP_PER_RANK : -1;
                if (dest == p.rank) {
                    p.ep_ids_out[(local_base+r)*TOPK+tid] = masked;
                    p.ep_tw_out[(local_base+r)*TOPK+tid] = wt;
                } else {
                    st_sys32(p.ipc[dest].disp_ids + wire*TOPK + tid, uint32_t(masked));
                    st_sys32(p.ipc[dest].disp_tw + wire*TOPK + tid, __float_as_uint(wt));
                }
            }
        }
        if (!mask) continue;

        // Two adjacent pairs in transposed V17 wire order are four
        // eight-BF16 vectors apart in the input. Combine them in one store.
        const int b = tid >> 3, i0 = (lane8 >> 1) + (lane8 & 1)*8;
        const bits8* x = reinterpret_cast<const bits8*>(p.x_local + r*H_DIM + b*128) + i0;
        const bits8 x0 = x[0], x1 = x[4];
        float a[8], c[8], am = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = bf16_to_f32(x0[i]);
            c[i] = bf16_to_f32(x1[i]);
            am = fmaxf(am, fmaxf(fabsf(a[i]), fabsf(c[i])));
        }
        const float sc = fmaxf(group_reduce<8>(am), 1e-10f) / 240.f, inv = 1.f/sc;
        uint4 q = make_uint4(pack4(a[0]*inv,a[2]*inv,a[4]*inv,a[6]*inv),
                             pack4(a[1]*inv,a[3]*inv,a[5]*inv,a[7]*inv),
                             pack4(c[0]*inv,c[2]*inv,c[4]*inv,c[6]*inv),
                             pack4(c[1]*inv,c[3]*inv,c[5]*inv,c[7]*inv));
        // Do not keep all four peers' data/scale addresses live in VGPRs.
        #pragma clang loop unroll(disable)
        for (int dest = begin; dest < end; ++dest) {
            if (!(mask & (1u << dest))) continue;
            if (dest == p.rank) {
                reinterpret_cast<uint4*>(f.ep_xq_eo_out)[(local_base+r)*(H_DIM/16)+tid] = q;
                if (!lane8) f.ep_xs_eo_out[(local_base+r)*blocks + b] = sc;
            } else {
                st_sys128(p.ipc[dest].disp_fp8 + wire*H_DIM + tid*16, q);
                if (!lane8) st_sys32(p.ipc[dest].disp_scale + wire*blocks + b, __float_as_uint(sc));
            }
        }
    }
}

// The V17 half accumulator stores 1/4 of the actual partial result.
// Each invocation exclusively owns these eight contiguous halves.
__device__ __forceinline__ void take_partial(uint4* ptr, uint4 raw, float* v) {
    if (raw.x | raw.y | raw.z | raw.w)
        *ptr = make_uint4(0, 0, 0, 0);
    halves8 h = __builtin_bit_cast(halves8, raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = float(h[i]) * 4.f;
}

__device__ __forceinline__ void push_partial(const Ep4FusedParams& f, int home, int r, uint32_t ep) {
    const auto& p = f.base;
    const int tid = threadIdx.x, wire = wire_row(ep, p.rank, r);
    const auto& dst = p.ipc[home];
    const int col = tid*16;
    auto* src = reinterpret_cast<uint4*>(f.ep_y_f16_inout + (home*p.M_local + r)*H_DIM + col);
    const uint4 lo = src[0], hi = src[1];
    float a[8], b[8], am = 0.f;
    take_partial(src, lo, a);
    take_partial(src+1, hi, b);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        am = fmaxf(am, fmaxf(fabsf(a[i]), fabsf(b[i])));
    am = group_reduce<8>(am);
    float sc = am == 0.f ? 0.f : fmaxf(am, 1e-10f) / 240.f;
    if (!(tid & 7)) st_sys32(dst.comb_scale + wire*blocks + col/128, __float_as_uint(sc));
    if (sc != 0.f) {
        float inv = 1.f / sc;
        uint4 q = make_uint4(pack4(a[0]*inv,a[1]*inv,a[2]*inv,a[3]*inv),
                             pack4(a[4]*inv,a[5]*inv,a[6]*inv,a[7]*inv),
                             pack4(b[0]*inv,b[1]*inv,b[2]*inv,b[3]*inv),
                             pack4(b[4]*inv,b[5]*inv,b[6]*inv,b[7]*inv));
        st_sys128(dst.comb_fp8 + wire*H_DIM + col, q);
    }
}

__device__ __forceinline__ void reduce_row(const Ep4FusedParams& f, int r, uint32_t ep) {
    const auto& p = f.base;
    const auto& local = p.ipc[p.rank];
    const int tid = threadIdx.x;
    const bool norm = f.resid_inout && f.norm_gamma && f.out_fp8 && f.out_fp8_s;
    float ss = 0.f;
    // Keep each half's three peer reads in flight, but not both halves'
    // decode temporaries. The two-entry shift registers avoid scratch.
    bits8 resid[2] = {}, gamma[2] = {};
    #pragma clang loop unroll(disable)
    for (int half = 0; half < 2; ++half) {
        const int col = half*(H_DIM/2) + tid*8;
        float sum[8];
        auto* self = reinterpret_cast<uint4*>(f.ep_y_f16_inout + (p.rank*p.M_local + r)*H_DIM + col);
        take_partial(self, *self, sum);
        float scale[EP_SIZE-1];
        uint64_t payload[EP_SIZE-1];
        #pragma unroll
        for (int d = 1; d < EP_SIZE; ++d) {
            int wire = wire_row(ep, (p.rank+d)&3, r);
            scale[d-1] = wire_load(local.comb_scale + wire*blocks + col/128);
        }
        #pragma unroll
        for (int d = 1; d < EP_SIZE; ++d) {
            int wire = wire_row(ep, (p.rank+d)&3, r);
            if (scale[d-1] != 0.f)
                payload[d-1] = wire_load(reinterpret_cast<const uint64_t*>(local.comb_fp8 + wire*H_DIM + col));
        }
        #pragma unroll
        for (int d = 1; d < EP_SIZE; ++d) {
            float sc = scale[d-1];
            if (sc != 0.f) {
                words2 pk = __builtin_bit_cast(words2, payload[d-1]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(pk[i], false);
                    auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(pk[i], true);
                    sum[i*4]   += lo[0]*sc; sum[i*4+1] += lo[1]*sc;
                    sum[i*4+2] += hi[0]*sc; sum[i*4+3] += hi[1]*sc;
                }
            }
        }
        if (!f.resid_inout) {
            bits8 out;
            #pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = f32_to_bf16(sum[i]);
            *reinterpret_cast<bits8*>(p.y_local_out + r*H_DIM + col) = out;
        } else {
            bits8* ptr = reinterpret_cast<bits8*>(f.resid_inout + r*H_DIM + col);
            bits8 rv = *ptr;
            #pragma unroll
            for (int i = 0; i < 8; ++i) rv[i] = f32_to_bf16(bf16_to_f32(rv[i]) + sum[i]);
            *ptr = rv;
            if (f.aux_cat && f.aux_slot >= 0)
                *reinterpret_cast<bits8*>(f.aux_cat + (size_t(r)*5 + f.aux_slot)*H_DIM + col) = rv;
            if (norm) {
                resid[0] = resid[1]; resid[1] = rv;
                gamma[0] = gamma[1]; gamma[1] = *reinterpret_cast<const bits8*>(f.norm_gamma + col);
                #pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    float a = bf16_to_f32(rv[i]), b = bf16_to_f32(rv[i+1]);
                    ss += a*a + b*b;
                }
            }
        }
    }
    if (!norm) return;
    // Same thread-to-column mapping, summation tree and two reciprocal
    // expressions as gpu_ops::add_rmsnorm_quant_fp8_fnuz_kernel.
    __shared__ float wave_ss[4], wave_am[4];
    ss = group_reduce<64,true>(ss);
    if (!(tid & 63)) wave_ss[tid >> 6] = ss;
    __syncthreads();
    float inv = rsqrtf((wave_ss[0]+wave_ss[1]+wave_ss[2]+wave_ss[3]) / float(H_DIM) + f.norm_eps);
    float am = 0.f;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float y = bf16_to_f32(resid[half][i]) * inv * bf16_to_f32(gamma[half][i]);
            am = fmaxf(am, fabsf(y));
        }
    }
    am = group_reduce<64>(am);
    if (!(tid & 63)) wave_am[tid >> 6] = am;
    __syncthreads();
    float mx = fmaxf(fmaxf(wave_am[0], wave_am[1]), fmaxf(wave_am[2], wave_am[3]));
    mx = fmaxf(mx, 1e-10f);
    if (!tid) f.out_fp8_s[r] = mx * (1.f / 240.f);
    float qinv = inv * (240.f / mx);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            v[i] = bf16_to_f32(resid[half][i]) * qinv * bf16_to_f32(gamma[half][i]);
        words2 q = {pack4(v[0], v[1], v[2], v[3]), pack4(v[4], v[5], v[6], v[7])};
        *reinterpret_cast<words2*>(f.out_fp8 + r*H_DIM + half*(H_DIM/2) + tid*8) = q;
    }
}
} // namespace fused_ep4

extern "C" __global__ void __launch_bounds__(256, 2)
ep4_dispatch_fp8_eo_xcc_kernel(Ep4FusedParams f) {
    using namespace fused_ep4;
    const auto& p = f.base;
    const int tid = threadIdx.x, xcc = hw_xcc_id();
    const uint32_t ep = resolve_ep(p, 100);
    // Whole rounds over all eight XCCs give two equal WG quotas per AID.
    const bool routed = p.routing_mode == 1 && !(gridDim.x & 7) && xcc < 8;
    if (routed) {
        int peer = p.xcc_peer_map[xcc];
        dispatch_rows<true>(f, ep, aid_local_wg(p, xcc, 32, ep & 1u), gridDim.x/4, peer < 0 ? p.rank : peer);
    } else {
        dispatch_rows<false>(f, ep, blockIdx.x, gridDim.x, 0);
    }
    exchange_barrier<true>(p, ep, xcc, routed);
    const auto& local = p.ipc[p.rank];
    // A wave consumes a whole remote row. Its ID ballot is also its own
    // payload predicate; neither LDS nor a WG-wide rendezvous is needed.
    const int lane = tid & 63;
    for (int job = blockIdx.x*4 + (tid >> 6); job < 3*p.M_local; job += gridDim.x*4) {
        const int r = job/3, src = (p.rank + 1 + job%3) & 3;
        const int wire = wire_row(ep, src, r), row = src*p.M_local + r;
        int id = -1;
        if (lane < TOPK) {
            id = wire_load(local.disp_ids + wire*TOPK + lane);
            p.ep_ids_out[row*TOPK + lane] = id;
            p.ep_tw_out[row*TOPK + lane] = wire_load(local.disp_tw + wire*TOPK + lane);
        }
        if (!__ballot(id >= 0)) continue;
        const void* src_ptr = local.disp_fp8 + wire*H_DIM + lane*16;
        v4u a,b,c,d;
        // Four independent system-coherent loads, one wait instead of four.
        asm volatile("global_load_dwordx4 %0, %4, off sc0 sc1\n"
                     "global_load_dwordx4 %1, %4, off offset:1024 sc0 sc1\n"
                     "global_load_dwordx4 %2, %4, off offset:2048 sc0 sc1\n"
                     "global_load_dwordx4 %3, %4, off offset:3072 sc0 sc1\n"
                     "s_waitcnt vmcnt(0)"
                     : "=&v"(a), "=&v"(b), "=&v"(c), "=v"(d) : "v"(src_ptr) : "memory");
        auto* q = reinterpret_cast<v4u*>(f.ep_xq_eo_out) + row*(H_DIM/16) + lane;
        q[0] = a; q[64] = b; q[128] = c; q[192] = d;
        if (lane < blocks/4)
            reinterpret_cast<uint4*>(f.ep_xs_eo_out)[row*(blocks/4) + lane] =
                ld_sys128(local.disp_scale + wire*blocks + lane*4);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
ep4_combine_f16_fp8_xcc_kernel(Ep4FusedParams f) {
    using namespace fused_ep4;
    const auto& p = f.base;
    const int xcc = hw_xcc_id();
    const uint32_t ep = resolve_ep(p, 101);
    const bool routed = p.routing_mode == 1 && !(gridDim.x & 7) && xcc < 8;
    if (routed) {
        int home = p.xcc_peer_map[xcc], first = aid_local_wg(p, xcc, 64, ep & 1u);
        if (home >= 0 && home != p.rank)
            for (int r = first; r < p.M_local; r += gridDim.x/4) push_partial(f, home, r, ep);
    } else {
        for (int d = 1; d < EP_SIZE; ++d)
            for (int r = blockIdx.x; r < p.M_local; r += gridDim.x)
                push_partial(f, (p.rank+d)&3, r, ep);
    }
    exchange_barrier<false>(p, ep, xcc, routed);
    // Self rows were deliberately excluded above. Global (not AID-local)
    // ownership here covers every remaining accumulator vector exactly once.
    for (int r = blockIdx.x; r < p.M_local; r += gridDim.x) reduce_row(f, r, ep);
}

extern "C" int ep4_xgmi_dispatch_fp8_eo(const Ep4FusedParams* p, int grid_wgs, void* stream) {
    if (p->base.M_local <= 0 || p->base.M_local > MAX_LOCAL_M) return -1;
    int grid = grid_wgs > 0 ? grid_wgs : (p->base.M_local <= 32 ? 64 : 128);
    hipLaunchKernelGGL(ep4_dispatch_fp8_eo_xcc_kernel, dim3(grid), dim3(256), 0, (hipStream_t)stream, *p);
    return (int)hipGetLastError();
}

extern "C" int ep4_xgmi_combine_f16_fp8(const Ep4FusedParams* p, int grid_wgs, void* stream) {
    if (p->base.M_local <= 0 || p->base.M_local > MAX_LOCAL_M) return -1;
    int grid = grid_wgs > 0 ? grid_wgs : (p->base.M_local <= 32 ? 64 : 128);
    hipLaunchKernelGGL(ep4_combine_f16_fp8_xcc_kernel, dim3(grid), dim3(256), 0, (hipStream_t)stream, *p);
    return (int)hipGetLastError();
}
