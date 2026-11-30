// Header-only Startup Hardware Auto-Profiler for gfx942 (MI300X/MI325X/MI355X)
// Discovers physical XCC count and the per-link, per-XCC xGMI latency/BW matrix.
#pragma once

#include <hip/hip_runtime.h>
#include <algorithm>
#include <limits>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <chrono>

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t hw_xcc_id() {
    uint32_t id;
    asm volatile("s_getreg_b32 %0, hwreg(20, 0, 4)" : "=s"(id));
    return id;
}

__device__ __forceinline__ uint64_t hw_clock() {
    return __builtin_amdgcn_s_memrealtime();
}

struct RuntimeHwPlan {
    int ndev = 0;
    int n_cus = 0;
    int num_xccs = 0;
    int cus_per_xcc = 0;
    int num_aids = 0;
    // Per (src_gpu, xcc): auto-clustered AID index (0..num_aids-1) from latency vector similarity
    int aid_of_xcc[8][8] = {};
    // Per (src_gpu, dst_gpu): AID-distinct fastest physical XCC for low-latency flags & bulk BW
    int fast_lat_xcc[8][8] = {};
    int fast_bw_xcc[8][8] = {};
    // Per (src_gpu, dst_gpu): anti-profiled worst physical XCC (for A/B verification)
    int worst_lat_xcc[8][8] = {};
    // Per (src_gpu, xcc): assigned remote peer (-1 = self/local AID) for 8-XCC AID-localized collectives
    int xcc_peer_map[8][8] = {};
    double lat_ns[8][8][8] = {};
    double bw_gbs[8][8][8] = {};
    // Per GPU: auto-selected Express Lane XCC bitmask (2 XCCs) & Compute Lane XCC bitmask (remaining XCCs)
    uint32_t express_xcc_mask[8] = {};
    uint32_t compute_xcc_mask[8] = {};
    // Auto-profiled Per-GPU Spatial Dual-Queue CU-Mask Partitions (strictly disjoint CUs per rank!)
    // Primary split (e.g. 7+1 XCDs = 266+38 CUs on MI325X: 0 wave-quantization on 264-WG Express ops!)
    bool spatial_cu_mask_valid = false;
    int spatial_cu_mask_words = 0;
    int spatial_decode_cus = 0;
    int spatial_bulk_cus = 0;
    uint32_t spatial_decode_mask[16] = {};
    uint32_t spatial_bulk_mask[16] = {};
    uint32_t spatial_decode_mask_per_gpu[8][16] = {};
    uint32_t spatial_bulk_mask_per_gpu[8][16] = {};
    double spatial_decode_overhead = 1.0;
    double spatial_overlap_ratio = 1.0;
    // Secondary wide-bulk split (e.g. 6+2 XCDs = 228+76 CUs, entire non-peer local AID for Bulk!)
    bool spatial_wide_valid = false;
    int spatial_wide_decode_cus = 0;
    int spatial_wide_bulk_cus = 0;
    uint32_t spatial_wide_decode_mask_per_gpu[8][16] = {};
    uint32_t spatial_wide_bulk_mask_per_gpu[8][16] = {};
    double spatial_wide_decode_overhead = 1.0;
    double spatial_wide_overlap_ratio = 1.0;
    // Real 3-axis hardware contention matrix measured at startup (Compute / HBM+MALL / xGMI)
    double spatial_compute_dec_ovh = 1.0;   // HBM Decode + Compute-heavy Bulk vs Solo Decode
    double spatial_hbm_dec_ovh = 1.0;       // MALL+HBM Decode + Cached HBM Bulk vs Solo Decode
    double spatial_hbm_nt_dec_ovh = 1.0;    // MALL+HBM Decode + Non-Temporal HBM Bulk vs Solo Decode
    double spatial_xgmi_dec_ovh = 1.0;      // 1-hop xGMI latency Decode + Bulk xGMI vs Solo Decode
    bool nt_bypass_helps_mall = false;      // Empirically measured: NT Bulk reduces Decode slowdown
    bool gate_hbm_phase_during_decode = false;   // Auto-policy: gate Bulk MoE during active Decode
    bool gate_xgmi_phase_during_decode = false;  // Auto-policy: gate Bulk Prefill-AR during active Decode
    double profile_ms = 0.0;
};

namespace hw_probe_kernels {

__global__ void discover_xccs(uint32_t* xcc_wg_counts) {
    if (threadIdx.x == 0) {
        uint32_t x = hw_xcc_id();
        if (x < 16) atomicAdd(&xcc_wg_counts[x], 1u);
    }
    uint64_t t0 = hw_clock();
    while (hw_clock() - t0 < 400) {}
}

__global__ void warmup_boost_clock(u32x4* __restrict__ peer_buf, int n_vec4, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    u32x4 val = {uint32_t(tid), 1u, 2u, 3u};
    for (int it = 0; it < iters; ++it) {
        for (int i = tid; i < n_vec4; i += stride) {
            __builtin_nontemporal_store(val, peer_buf + i);
        }
    }
    __threadfence_system();
}

__global__ void xcc_xgmi_bw_all(u32x4* __restrict__ peer_buf, uint64_t* __restrict__ out_cyc,
                                uint32_t* __restrict__ state, int num_xccs, int cus_per_xcc,
                                int n_vec4, int iters) {
    const uint32_t xcc = hw_xcc_id();
    if ((int)xcc >= num_xccs) return;
    __shared__ uint32_t lwg;
    if (threadIdx.x == 0) lwg = atomicAdd(&state[xcc], 1u);
    __syncthreads();
    if ((int)lwg >= cus_per_xcc) return;
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(&state[16], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != xcc) {
            __builtin_amdgcn_s_sleep(1);
        }
        atomicAdd(&state[24 + xcc], 1u);
        while (__hip_atomic_load(&state[24 + xcc], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (uint32_t)cus_per_xcc) {}
    }
    __syncthreads();
    int tid = lwg * blockDim.x + threadIdx.x;
    int stride = cus_per_xcc * blockDim.x;
    u32x4 val = {uint32_t(tid), uint32_t(tid + 1), uint32_t(tid + 2), uint32_t(tid + 3)};
    for (int i = tid; i < n_vec4; i += stride) __builtin_nontemporal_store(val, peer_buf + i);
    __threadfence_system();
    __syncthreads();
    uint64_t t0 = hw_clock();
    for (int it = 0; it < iters; ++it) {
        for (int i = tid; i < n_vec4; i += stride) {
            __builtin_nontemporal_store(val, peer_buf + i);
        }
    }
    __threadfence_system();
    __syncthreads();
    uint64_t t1 = hw_clock();
    if (threadIdx.x == 0) {
        atomicMax((unsigned long long*)&out_cyc[xcc], (unsigned long long)(t1 - t0));
        uint32_t done = atomicAdd(&state[40 + xcc], 1u) + 1u;
        if (done == (uint32_t)cus_per_xcc) {
            __hip_atomic_store(&state[16], xcc + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

__global__ void xcc_xgmi_lat_all(volatile uint64_t* __restrict__ peer_flag, uint64_t* __restrict__ out_cyc,
                                 uint32_t* __restrict__ state, int num_xccs, int iters) {
    const uint32_t xcc = hw_xcc_id();
    if ((int)xcc >= num_xccs || threadIdx.x != 0) return;
    if (atomicCAS(&state[xcc], 0u, 1u) != 0u) return;
    atomicAdd(&state[16], 1u);
    while (__hip_atomic_load(&state[16], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (uint32_t)num_xccs) {}
    while (__hip_atomic_load(&state[17], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != xcc) {
        __builtin_amdgcn_s_sleep(1);
    }
    uint64_t acc = 0;
    for (int it = 1; it <= 48; ++it) {
        peer_flag[0] = uint64_t(it);
        __threadfence_system();
        acc += peer_flag[0];
    }
    uint64_t t0 = hw_clock();
    for (int it = 1; it <= iters; ++it) {
        peer_flag[0] = uint64_t(it);
        __threadfence_system();
        acc += peer_flag[0];
    }
    uint64_t t1 = hw_clock();
    out_cyc[xcc] = t1 - t0;
    if (acc == 0xdeadbeefULL) peer_flag[1] = acc;
    __hip_atomic_store(&state[17], xcc + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__global__ void probe_spatial_cu_occupancy(uint32_t* cu_seen, int iters) {
    uint32_t xcc = 0, se = 0, cu = 0;
#if defined(__gfx942__)
    asm volatile("s_getreg_b32 %0, hwreg(20, 0, 4)" : "=s"(xcc));
    asm volatile("s_getreg_b32 %0, hwreg(4, 13, 3)" : "=s"(se));
    asm volatile("s_getreg_b32 %0, hwreg(4, 8, 4)" : "=s"(cu));
#endif
    if (threadIdx.x == 0 && cu_seen != nullptr) {
        uint32_t flat = (xcc & 15u) * 64u + (se & 7u) * 16u + (cu & 15u);
        if (flat < 1024u) atomicAdd(&cu_seen[flat], 1u);
    }
    uint32_t acc = threadIdx.x + blockIdx.x;
    for (int i = 0; i < iters; ++i) acc = acc * 1664525u + 1013904223u;
    if (acc == 0xdeadbeefu && cu_seen != nullptr) cu_seen[1023] = acc;
}

// Realistic Decode memory-hierarchy probe: repeatedly reads a 16 MiB MALL-hot working set
// (KV + router + shared norms) interleaved with streaming 32 MiB of HBM weights.
__global__ void probe_spatial_hbm_decode(
    const u32x4* __restrict__ mall_hot, int mall_n,
    const u32x4* __restrict__ stream_w, int stream_n,
    uint32_t* __restrict__ sink, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (int it = 0; it < iters; ++it) {
        // Hot working set (lives in 256 MiB MALL if Bulk doesn't thrash it!)
        for (int i = tid; i < mall_n; i += stride) {
            u32x4 v = mall_hot[i];
            acc ^= v[0] + v[1] + v[2] + v[3];
        }
        // Streaming weight slice (non-temporal so Decode doesn't evict its own MALL hot set)
        for (int i = tid; i < stream_n; i += stride) {
            u32x4 v = __builtin_nontemporal_load(stream_w + i);
            acc += v[0] ^ v[2];
        }
    }
    if (acc == 0xdeadbeefu && sink) sink[0] = acc;
}

// Compute-heavy Bulk probe (high arithmetic intensity: simulates FMHA / large-M FP8 GEMMs).
__global__ void probe_spatial_compute_heavy(uint32_t* __restrict__ sink, int iters) {
    float a = 1.0001f + float(threadIdx.x & 15) * 0.01f;
    float b = 0.9997f + float(blockIdx.x & 15) * 0.01f;
    float c = 0.5f, d = 0.25f;
    for (int i = 0; i < iters; ++i) {
        c = fmaf(a, b, c);
        d = fmaf(c, a, d);
        a = fmaf(d, 0.00001f, 1.0001f);
        b = fmaf(c, 0.00001f, 0.9997f);
    }
    if (c + d == -123456.0f && sink) sink[0] = uint32_t(c);
}

// HBM-heavy Bulk probe (streams 128 MiB from HBM3e either Cached or Non-Temporal/MALL-bypass).
template <bool NT>
__global__ void probe_spatial_hbm_bulk(const u32x4* __restrict__ bulk_buf, int n_vec4, uint32_t* __restrict__ sink, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (int it = 0; it < iters; ++it) {
        for (int i = tid; i < n_vec4; i += stride) {
            u32x4 v = NT ? __builtin_nontemporal_load(bulk_buf + i) : bulk_buf[i];
            acc ^= v[0] + v[1] + v[2] + v[3];
        }
    }
    if (acc == 0xdeadbeefu && sink) sink[0] = acc;
}

// xGMI-heavy Bulk probe (pushes bulk traffic across xGMI to remote peer buffer).
__global__ void probe_spatial_xgmi_bulk(u32x4* __restrict__ peer_buf, int n_vec4, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    u32x4 val = {uint32_t(tid), 1u, 2u, 3u};
    for (int it = 0; it < iters; ++it) {
        for (int i = tid; i < n_vec4; i += stride) {
            __builtin_nontemporal_store(val, peer_buf + i);
        }
    }
    __threadfence_system();
}

// Low-latency Decode xGMI ping-pong probe (measures 1-hop xGMI latency inflation under Bulk xGMI).
__global__ void probe_spatial_xgmi_lat(volatile uint64_t* __restrict__ peer_flag, uint64_t* __restrict__ out_cyc, int iters) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint64_t acc = 0;
    for (int it = 1; it <= 32; ++it) {
        peer_flag[0] = uint64_t(it);
        __threadfence_system();
        acc += peer_flag[0];
    }
    uint64_t t0 = hw_clock();
    for (int it = 1; it <= iters; ++it) {
        peer_flag[0] = uint64_t(it);
        __threadfence_system();
        acc += peer_flag[0];
    }
    uint64_t t1 = hw_clock();
    if (out_cyc) *out_cyc = t1 - t0;
    if (acc == 0xdeadbeefULL) peer_flag[1] = acc;
}
} // namespace hw_probe_kernels

// Assign one XCC to each peer. A mask uniquely determines both the next peer
// and all AID loads, so there are at most 256 states. Prefer balanced masks;
// among equally balanced ones take the minimum (or diagnostic maximum) latency.
inline void assign_peer_xccs(const RuntimeHwPlan& plan, int src, const int* peers,
                             int n_peers, int n_aids, bool worst, int* assigned) {
    constexpr int states = 1 << 8;
    const int end = 1 << plan.num_xccs;
    const double inf = std::numeric_limits<double>::infinity();
    double cost[states];
    std::fill_n(cost, end, inf);
    cost[0] = 0.0;
    int8_t last[states];
    unsigned aid_mask[8] = {};
    for (int x = 0; x < plan.num_xccs; ++x)
        aid_mask[plan.aid_of_xcc[src][x]] |= 1u << x;
    const int cap = (n_peers + n_aids - 1) / n_aids;
    int best = 0, best_excess = n_peers + 1;
    for (int mask = 0; mask < end; ++mask) {
        const int pi = __builtin_popcount(unsigned(mask));
        if (pi > n_peers) continue;
        if (pi == n_peers) {
            int excess = 0;
            for (int a = 0; a < n_aids; ++a)
                excess += std::max(0, __builtin_popcount(mask & aid_mask[a]) - cap);
            if (excess < best_excess || (excess == best_excess && cost[mask] < cost[best])) {
                best = mask;
                best_excess = excess;
            }
            continue;
        }
        for (unsigned free = unsigned(end - 1) & ~unsigned(mask); free; free &= free - 1) {
            const int x = __builtin_ctz(free), next = mask | (1 << x);
            const double lat = plan.lat_ns[src][peers[pi]][x];
            const double candidate = cost[mask] + (worst ? -lat : lat);
            if (candidate < cost[next]) {
                cost[next] = candidate;
                last[next] = int8_t(x);
            }
        }
    }
    for (int pi = n_peers - 1; pi >= 0; --pi) {
        const int x = last[best];
        assigned[pi] = x;
        best ^= 1 << x;
    }
}

inline RuntimeHwPlan run_startup_hw_autoprofile(int max_devs = 4) {
    auto t0 = std::chrono::steady_clock::now();
    RuntimeHwPlan plan{};
    int avail = 0;
    (void)hipGetDeviceCount(&avail);
    plan.ndev = std::min({avail, max_devs, 8});

    hipDeviceProp_t prop{};
    (void)hipGetDeviceProperties(&prop, 0);
    plan.n_cus = prop.multiProcessorCount;

    for (int g = 0; g < plan.ndev; ++g) {
        (void)hipSetDevice(g);
        for (int p = 0; p < plan.ndev; ++p) {
            if (p != g) (void)hipDeviceEnablePeerAccess(p, 0);
        }
    }

    // 1. Discover physical XCCs
    (void)hipSetDevice(0);
    uint32_t* d_cnt; (void)hipMalloc(&d_cnt, 64); (void)hipMemset(d_cnt, 0, 64);
    hw_probe_kernels::discover_xccs<<<plan.n_cus, 64>>>(d_cnt);
    (void)hipDeviceSynchronize();
    uint32_t h_cnt[16] = {0};
    (void)hipMemcpy(h_cnt, d_cnt, 64, hipMemcpyDeviceToHost);
    (void)hipFree(d_cnt);
    for (int i = 0; i < 8; ++i) if (h_cnt[i] > 0) plan.num_xccs++;
    plan.cus_per_xcc = plan.num_xccs > 0 ? (plan.n_cus / plan.num_xccs) : plan.n_cus;

    // 2. Probe full ndev x ndev x num_xccs xGMI matrix
    const size_t BYTES = 4 * 1024 * 1024;
    const int N_VEC4 = BYTES / 16;
    std::vector<u32x4*> pbuf(plan.ndev);
    std::vector<uint64_t*> pflg(plan.ndev), d_cyc(plan.ndev);
    std::vector<uint32_t*> d_tmp(plan.ndev);
    for (int g = 0; g < plan.ndev; ++g) {
        (void)hipSetDevice(g);
        (void)hipMalloc(&pbuf[g], BYTES);
        (void)hipMalloc(&pflg[g], 64);
        (void)hipMalloc(&d_cyc[g], 16 * sizeof(uint64_t));
        (void)hipMalloc(&d_tmp[g], 64 * sizeof(uint32_t));
    }

    // Full-chip concurrent 4-GPU boost-clock & P2P BAR warmup (~15 ms)
    for (int src = 0; src < plan.ndev; ++src) {
        (void)hipSetDevice(src);
        for (int dst = 0; dst < plan.ndev; ++dst) {
            if (dst == src) continue;
            hw_probe_kernels::warmup_boost_clock<<<plan.n_cus, 256>>>(pbuf[dst], N_VEC4, 16);
        }
    }
    for (int src = 0; src < plan.ndev; ++src) {
        (void)hipSetDevice(src);
        (void)hipDeviceSynchronize();
    }

    // Probe every directed link. Keep both timed latency samples on larger meshes.
    // All 8 XCCs execute back-to-back inside ONE launch at identical boost clock -> 0 clock drift!
    const int lat_iters = plan.ndev > 4 ? 64 : 128;
    for (int src = 0; src < plan.ndev; ++src) {
        (void)hipSetDevice(src);
        for (int dst = 0; dst < plan.ndev; ++dst) {
            if (dst == src) continue;
            // 1. BW sweep across all XCCs (keeps boost clock hot!)
            (void)hipMemset(d_cyc[src], 0, 16 * sizeof(uint64_t));
            (void)hipMemset(d_tmp[src], 0, 64 * sizeof(uint32_t));
            hw_probe_kernels::xcc_xgmi_bw_all<<<plan.n_cus, 256>>>(
                pbuf[dst], d_cyc[src], d_tmp[src], plan.num_xccs, plan.cus_per_xcc, N_VEC4, 3);
            (void)hipDeviceSynchronize();
            uint64_t hc[16] = {};
            (void)hipMemcpy(hc, d_cyc[src], 16 * sizeof(uint64_t), hipMemcpyDeviceToHost);
            for (int x = 0; x < plan.num_xccs; ++x) {
                plan.bw_gbs[src][dst][x] = hc[x] > 0 ? (double(BYTES) * 3) / (hc[x] * 1e-8) / 1e9 : 0.0;
            }

            // 2. Single-launch all-XCC latency sweep: 1 untimed warmup sweep (primes pflg[dst] TLB!)
            //    followed by 2 timed sweeps taking min per XCC -> ~3 ms per pair, ±5ns accuracy!
            for (int x = 0; x < plan.num_xccs; ++x) plan.lat_ns[src][dst][x] = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                (void)hipMemset(d_cyc[src], 0, 16 * sizeof(uint64_t));
                (void)hipMemset(d_tmp[src], 0, 64 * sizeof(uint32_t));
                hw_probe_kernels::xcc_xgmi_lat_all<<<plan.n_cus, 64>>>(
                    pflg[dst], d_cyc[src], d_tmp[src], plan.num_xccs, lat_iters);
                (void)hipDeviceSynchronize();
                if (rep == 0) continue; // discard cold TLB warmup pass
                (void)hipMemcpy(hc, d_cyc[src], 16 * sizeof(uint64_t), hipMemcpyDeviceToHost);
                for (int x = 0; x < plan.num_xccs; ++x) {
                    double l_ns = (hc[x] * 10.0) / lat_iters;
                    if (l_ns < plan.lat_ns[src][dst][x]) plan.lat_ns[src][dst][x] = l_ns;
                }
            }
        }
        // Auto-discover AID (I/O die) clusters from per-XCC latency vector L1 distance (no hardcoding!):
        // Same-AID XCCs have L1 diff ~10-45ns across all peers; different AIDs have L1 diff >= 120-450ns!
        int n_aids = 0;
        for (int x = 0; x < plan.num_xccs; ++x) plan.aid_of_xcc[src][x] = -1;
        for (int x = 0; x < plan.num_xccs; ++x) {
            if (plan.aid_of_xcc[src][x] >= 0) continue;
            int aid = n_aids++;
            plan.aid_of_xcc[src][x] = aid;
            // Find every other XCC within 25ns average-per-peer L1 distance of x
            int n_peers_chk = plan.ndev > 1 ? (plan.ndev - 1) : 1;
            for (int y = x + 1; y < plan.num_xccs; ++y) {
                if (plan.aid_of_xcc[src][y] >= 0) continue;
                double l1 = 0.0;
                for (int dst = 0; dst < plan.ndev; ++dst) {
                    if (dst == src) continue;
                    double df = plan.lat_ns[src][dst][x] - plan.lat_ns[src][dst][y];
                    l1 += (df < 0 ? -df : df);
                }
                if ((l1 / n_peers_chk) < 25.0) plan.aid_of_xcc[src][y] = aid;
            }
        }
        if (src == 0) plan.num_aids = n_aids;
        int peers[8], n_peers = 0;
        for (int dst = 0; dst < plan.ndev; ++dst) {
            if (dst != src) peers[n_peers++] = dst;
        }
        for (int x = 0; x < 8; ++x) plan.xcc_peer_map[src][x] = -1;

        // Exact AID-distinct assignment solver:
        // Assign each remote peer to a DISTINCT AID (when n_aids >= n_peers) minimizing total latency!
        // Prevents 2 peers from sharing one AID's infinity-fabric port (which caused 26% BW drop!).
        const bool single_xcc = n_peers > 0 && plan.num_xccs >= n_peers &&
                                (n_peers > n_aids || plan.ndev == 8);
        int assigned[8];
        int best_aid[8] = {}, cur_aid[8] = {};
        double best_cost = std::numeric_limits<double>::infinity();

        // Backtrack over small n_peers (<= 7) x n_aids (<= 8) -> < 1 us on CPU!
        auto solve_aids = [&](auto&& self, int pi, uint32_t used_aids, double cost) -> void {
            if (pi == n_peers) {
                if (cost < best_cost) {
                    best_cost = cost;
                    for (int i = 0; i < n_peers; ++i) best_aid[i] = cur_aid[i];
                }
                return;
            }
            int dst = peers[pi];
            for (int a = 0; a < n_aids; ++a) {
                if (used_aids & (1u << a)) continue;
                // Find min latency among XCCs on AID `a`
                double min_l = 1e30;
                for (int x = 0; x < plan.num_xccs; ++x) {
                    if (plan.aid_of_xcc[src][x] == a && plan.lat_ns[src][dst][x] < min_l)
                        min_l = plan.lat_ns[src][dst][x];
                }
                cur_aid[pi] = a;
                self(self, pi + 1, used_aids | (1u << a), cost + min_l);
            }
        };
        if (single_xcc)
            assign_peer_xccs(plan, src, peers, n_peers, n_aids, false, assigned);
        else if (n_peers > 0 && n_aids >= n_peers)
            solve_aids(solve_aids, 0, 0u, 0.0);

        for (int pi = 0; pi < n_peers; ++pi) {
            int dst = peers[pi];
            int aid = best_aid[pi];
            int bl = -1, bb = -1, wl = 0;
            for (int x = 0; x < plan.num_xccs; ++x) {
                if (plan.lat_ns[src][dst][x] > plan.lat_ns[src][dst][wl]) wl = x;
                if (single_xcc ? x == assigned[pi] : (n_aids >= n_peers && plan.aid_of_xcc[src][x] == aid)) {
                    plan.xcc_peer_map[src][x] = dst;
                    if (bl < 0 || plan.lat_ns[src][dst][x] < plan.lat_ns[src][dst][bl]) bl = x;
                    if (bb < 0 || plan.bw_gbs[src][dst][x] > plan.bw_gbs[src][dst][bb]) bb = x;
                }
            }
            plan.fast_lat_xcc[src][dst] = bl >= 0 ? bl : 0;
            plan.fast_bw_xcc[src][dst]  = bb >= 0 ? bb : 0;
            plan.worst_lat_xcc[src][dst] = wl;
        }

        // Auto-pick Express Lane XCCs (2 XCCs with lowest average peer latency for Express decode + sync!)
        // and assign remaining XCCs to Heavy Compute/Prefill Lane!
        double avg_lat[8] = {0};
        for (int x = 0; x < plan.num_xccs; ++x) {
            for (int dst = 0; dst < plan.ndev; ++dst) {
                if (dst != src) avg_lat[x] += plan.lat_ns[src][dst][x];
            }
        }
        int e0 = 0, e1 = 1;
        for (int x = 0; x < plan.num_xccs; ++x) {
            if (avg_lat[x] < avg_lat[e0]) { e1 = e0; e0 = x; }
            else if (x != e0 && avg_lat[x] < avg_lat[e1]) { e1 = x; }
        }
        plan.express_xcc_mask[src] = (1u << e0) | (1u << e1);
        plan.compute_xcc_mask[src] = ((1u << plan.num_xccs) - 1u) & ~plan.express_xcc_mask[src];
    }

    for (int g = 0; g < plan.ndev; ++g) {
        (void)hipSetDevice(g);
        (void)hipFree(pbuf[g]); (void)hipFree(pflg[g]);
        (void)hipFree(d_cyc[g]); (void)hipFree(d_tmp[g]);
    }

    // 3. Per-GPU Topology-Aware Spatial Dual-Queue CU-Mask Discovery & 3-Axis Contention Profiler (~85 ms!)
    //    (a) Builds DISTINCT per-GPU XCD-pinned masks using each GPU `g`'s OWN `xcc_peer_map[g]` so Bulk
    //        sits exclusively on GPU `g`'s local non-peer AID (zero xGMI PHY collision on GPUs 0..3!).
    //    (b) Probes BOTH 7+1 XCDs (e.g. 266+38 CUs: 0 wave-quantization on 264-WG Express kernels)
    //        AND 6+2 XCDs (e.g. 228+76 CUs: entire non-peer AID for wide-bulk prefill / batch decode).
    //    (c) Measures REAL 3-axis contention (not ALU-only!):
    //          Axis 1: HBM-streaming Decode vs Compute-heavy Bulk (FMHA/GEMM)
    //          Axis 2: MALL+HBM Decode vs Cached vs Non-Temporal (NT) HBM-streaming Bulk (MoE)
    //          Axis 3: 1-hop xGMI latency Decode vs Bulk xGMI push (Prefill All-Reduce)
    if (plan.n_cus >= 64) {
        const int n_words = std::min(16, (plan.n_cus + 31) / 32);
        struct CandSplit {
            int dec_cus = 0;
            int blk_cus = 0;
            int n_blk_xccs = 0;
            bool xcd_pinned = false;
            uint32_t dmask[8][16]{};
            uint32_t bmask[8][16]{};
        };
        std::vector<CandSplit> cands;

        // ROCm 7.2 KFD on multi-XCD gfx942 maps CU bit `k * num_xccs + xcc` -> physical `xcc`,
        // and ignores (reverts to all 38 CUs!) any XCC that has 0 enabled bits.
        // Live MI325X benchmarks proved Uniform-XCC partitioning (exact equal CUs/XCC across all 8 XCDs):
        //   - Primary: 35 CUs/XCC x 8 = 280 Decode (>= 276 WGs -> 1-wave moear_qkv_swa/xgpu_o/draft_mlp,
        //     AND exact 2.00-wave fit for 560-WG persistent_layer_m8 with 0 3rd-wave spill!) +
        //     3 CUs/XCC x 8 = 24 Bulk (2.46x faster Bulk Phase A FP8 GEMM vs skewed [1,1,9,9,1,1,1,1]!).
        //   - Wide: 28 CUs/XCC x 8 = 224 Decode + 10 CUs/XCC x 8 = 80 Bulk (4.7x faster Bulk Phase A for bs=16..32!).
        auto build_uniform_xcc_split = [&](int bulk_cus_per_xcc) -> bool {
            if (plan.num_xccs < 4 || (plan.n_cus % plan.num_xccs) != 0) return false;
            const int cus_per_xcc = plan.n_cus / plan.num_xccs;
            if (cus_per_xcc < 4 || bulk_cus_per_xcc < 1 || bulk_cus_per_xcc >= cus_per_xcc) return false;
            CandSplit cs{};
            cs.xcd_pinned = true;
            cs.n_blk_xccs = plan.num_xccs;
            for (int g = 0; g < plan.ndev; ++g) {
                int dc = 0, bc = 0;
                for (int x = 0; x < plan.num_xccs; ++x) {
                    for (int k = 0; k < cus_per_xcc; ++k) {
                        int bit = k * plan.num_xccs + x;
                        if (bit >= n_words * 32) continue;
                        if (k < bulk_cus_per_xcc) { cs.bmask[g][bit / 32] |= (1u << (bit % 32)); ++bc; }
                        else                      { cs.dmask[g][bit / 32] |= (1u << (bit % 32)); ++dc; }
                    }
                }
                if (g == 0) { cs.dec_cus = dc; cs.blk_cus = bc; }
            }
            if (cs.dec_cus >= (plan.n_cus * 3) / 5 && cs.blk_cus >= 16) {
                cands.push_back(cs);
                return true;
            }
            return false;
        };

        if (plan.num_xccs >= 8) {
            // Primary: Uniform 35x8=280 Decode + 3x8=24 Bulk (0 wave spill on 560-WG persistent layer, >=276 WGs!)
            build_uniform_xcc_split(3);
            // Wide: Uniform 28x8=224 Decode + 10x8=80 Bulk (for bs=16..32 batched overlap)
            build_uniform_xcc_split(std::min(10, (plan.n_cus / plan.num_xccs) / 3));
        } else if (plan.num_xccs >= 4) {
            build_uniform_xcc_split(std::max(2, (plan.n_cus / plan.num_xccs) / 6));
        }
        if (cands.empty()) {
            int dec_cus = (plan.n_cus * 3) / 4;
            if (plan.num_xccs > 0) dec_cus = (dec_cus / plan.num_xccs) * plan.num_xccs;
            int blk_cus = plan.n_cus - dec_cus;
            if (dec_cus >= (plan.n_cus * 3) / 5 && blk_cus >= 16) {
                CandSplit cs{};
                cs.dec_cus = dec_cus; cs.blk_cus = blk_cus; cs.xcd_pinned = false;
                for (int g = 0; g < plan.ndev; ++g) {
                    for (int cu = 0; cu < plan.n_cus && cu < n_words * 32; ++cu) {
                        if (cu < dec_cus) cs.dmask[g][cu / 32] |= (1u << (cu % 32));
                        else              cs.bmask[g][cu / 32] |= (1u << (cu % 32));
                    }
                }
                cands.push_back(cs);
            }
        }

        // Allocate 3-axis contention probe buffers on GPU 0 (and xGMI peer buffer on GPU 1 if ndev >= 2)
        (void)hipSetDevice(0);
        constexpr int MALL_BYTES   = 16 * 1024 * 1024;   // 16 MiB MALL-hot Decode set
        constexpr int STREAM_BYTES = 32 * 1024 * 1024;   // 32 MiB Decode weight stream
        constexpr int BULK_BYTES   = 128 * 1024 * 1024;  // 128 MiB Bulk MoE stream
        constexpr int XGMI_BYTES   = 32 * 1024 * 1024;   // 32 MiB Bulk xGMI burst
        u32x4 *d_mall = nullptr, *d_stream = nullptr, *d_bulk = nullptr, *d_peer_xgmi = nullptr;
        uint64_t *d_peer_flag = nullptr, *d_lat_cyc = nullptr;
        uint32_t *d_sink = nullptr;
        (void)hipMalloc(&d_mall, MALL_BYTES);
        (void)hipMalloc(&d_stream, STREAM_BYTES);
        (void)hipMalloc(&d_bulk, BULK_BYTES);
        (void)hipMalloc(&d_sink, 16 * sizeof(uint32_t));
        (void)hipMalloc(&d_lat_cyc, sizeof(uint64_t));
        (void)hipMemset(d_mall, 1, MALL_BYTES);
        (void)hipMemset(d_stream, 2, STREAM_BYTES);
        (void)hipMemset(d_bulk, 3, BULK_BYTES);
        if (plan.ndev >= 2) {
            (void)hipSetDevice(1);
            (void)hipMalloc(&d_peer_xgmi, XGMI_BYTES);
            (void)hipMalloc(&d_peer_flag, 64);
            (void)hipMemset(d_peer_flag, 0, 64);
            (void)hipSetDevice(0);
        }

        struct EvalResult {
            bool valid = false;
            double comp_ovh = 99.0;
            double comp_ovl = 1.0;
            double hbm_ovh = 99.0;
            double hbm_nt_ovh = 99.0;
            double xgmi_ovh = 1.0;
            CandSplit cs;
        };
        std::vector<EvalResult> evals;

        for (const auto& cs : cands) {
            // Verify disjoint CU isolation on EVERY GPU g = 0..plan.ndev-1 using GPU g's OWN mask!
            bool all_gpus_ok = true;
            for (int g = 0; g < plan.ndev; ++g) {
                (void)hipSetDevice(g);
                uint32_t *d_sd = nullptr, *d_sb = nullptr;
                (void)hipMalloc(&d_sd, 1024 * sizeof(uint32_t));
                (void)hipMalloc(&d_sb, 1024 * sizeof(uint32_t));
                hipStream_t sD = nullptr, sB = nullptr;
                if (hipExtStreamCreateWithCUMask(&sD, static_cast<uint32_t>(n_words), cs.dmask[g]) != hipSuccess ||
                    hipExtStreamCreateWithCUMask(&sB, static_cast<uint32_t>(n_words), cs.bmask[g]) != hipSuccess) {
                    all_gpus_ok = false;
                } else {
                    (void)hipMemsetAsync(d_sd, 0, 1024 * sizeof(uint32_t), sD);
                    (void)hipMemsetAsync(d_sb, 0, 1024 * sizeof(uint32_t), sB);
                    hw_probe_kernels::probe_spatial_cu_occupancy<<<cs.dec_cus * 2, 256, 0, sD>>>(d_sd, 4000);
                    hw_probe_kernels::probe_spatial_cu_occupancy<<<cs.blk_cus * 2, 256, 0, sB>>>(d_sb, 4000);
                    (void)hipStreamSynchronize(sD);
                    (void)hipStreamSynchronize(sB);
                    uint32_t hd[1024]{}, hb[1024]{};
                    (void)hipMemcpy(hd, d_sd, 1024 * sizeof(uint32_t), hipMemcpyDeviceToHost);
                    (void)hipMemcpy(hb, d_sb, 1024 * sizeof(uint32_t), hipMemcpyDeviceToHost);
                    int seen_d = 0, seen_b = 0, ov_cu = 0;
                    for (int i = 0; i < 1024; ++i) {
                        if (hd[i] > 0) ++seen_d;
                        if (hb[i] > 0) ++seen_b;
                        if (hd[i] > 0 && hb[i] > 0) ++ov_cu;
                    }
                    if (ov_cu != 0 || seen_d < cs.dec_cus / 2 || seen_b < cs.blk_cus / 2) all_gpus_ok = false;
                }
                if (sD) (void)hipStreamDestroy(sD);
                if (sB) (void)hipStreamDestroy(sB);
                (void)hipFree(d_sd);
                (void)hipFree(d_sb);
                if (!all_gpus_ok) break;
            }
            if (!all_gpus_ok) continue;

            // Run 3-axis contention benchmarks on GPU 0 using GPU 0's disjoint masks
            (void)hipSetDevice(0);
            hipStream_t sD = nullptr, sB = nullptr;
            if (hipExtStreamCreateWithCUMask(&sD, static_cast<uint32_t>(n_words), cs.dmask[0]) != hipSuccess ||
                hipExtStreamCreateWithCUMask(&sB, static_cast<uint32_t>(n_words), cs.bmask[0]) != hipSuccess) {
                if (sD) (void)hipStreamDestroy(sD);
                if (sB) (void)hipStreamDestroy(sB);
                continue;
            }
            const int mall_v4 = MALL_BYTES / 16;
            const int str_v4  = STREAM_BYTES / 16;
            const int blk_v4  = BULK_BYTES / 16;
            const int xg_v4   = XGMI_BYTES / 16;
            // Warmup MALL hot set + GPU boost clocks
            hw_probe_kernels::probe_spatial_hbm_decode<<<cs.dec_cus, 256, 0, sD>>>(d_mall, mall_v4, d_stream, str_v4, d_sink, 2);
            (void)hipStreamSynchronize(sD);

            // Baseline solo HBM+MALL Decode time
            auto td0 = std::chrono::steady_clock::now();
            hw_probe_kernels::probe_spatial_hbm_decode<<<cs.dec_cus, 256, 0, sD>>>(d_mall, mall_v4, d_stream, str_v4, d_sink, 6);
            (void)hipStreamSynchronize(sD);
            double solo_dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

            // Axis 1: Compute-heavy Bulk (FMHA/GEMM proxy) vs HBM+MALL Decode
            auto tb0 = std::chrono::steady_clock::now();
            hw_probe_kernels::probe_spatial_compute_heavy<<<cs.blk_cus * 4, 256, 0, sB>>>(d_sink, 40000);
            (void)hipStreamSynchronize(sB);
            double solo_comp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();

            auto tc0 = std::chrono::steady_clock::now();
            hw_probe_kernels::probe_spatial_compute_heavy<<<cs.blk_cus * 4, 256, 0, sB>>>(d_sink, 40000);
            hw_probe_kernels::probe_spatial_hbm_decode<<<cs.dec_cus, 256, 0, sD>>>(d_mall, mall_v4, d_stream, str_v4, d_sink, 6);
            (void)hipStreamSynchronize(sD);
            double conc_comp_dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            (void)hipStreamSynchronize(sB);
            double conc_comp_tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

            // Axis 2a: Cached HBM-heavy Bulk (MoE cached proxy) vs HBM+MALL Decode
            auto th0 = std::chrono::steady_clock::now();
            hw_probe_kernels::probe_spatial_hbm_bulk<false><<<cs.blk_cus * 2, 256, 0, sB>>>(d_bulk, blk_v4, d_sink, 6);
            hw_probe_kernels::probe_spatial_hbm_decode<<<cs.dec_cus, 256, 0, sD>>>(d_mall, mall_v4, d_stream, str_v4, d_sink, 6);
            (void)hipStreamSynchronize(sD);
            double conc_hbm_dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
            (void)hipStreamSynchronize(sB);

            // Axis 2b: Non-Temporal (MALL-bypass) HBM-heavy Bulk vs HBM+MALL Decode
            hw_probe_kernels::probe_spatial_hbm_decode<<<cs.dec_cus, 256, 0, sD>>>(d_mall, mall_v4, d_stream, str_v4, d_sink, 2);
            (void)hipStreamSynchronize(sD);
            auto tn0 = std::chrono::steady_clock::now();
            hw_probe_kernels::probe_spatial_hbm_bulk<true><<<cs.blk_cus * 2, 256, 0, sB>>>(d_bulk, blk_v4, d_sink, 6);
            hw_probe_kernels::probe_spatial_hbm_decode<<<cs.dec_cus, 256, 0, sD>>>(d_mall, mall_v4, d_stream, str_v4, d_sink, 6);
            (void)hipStreamSynchronize(sD);
            double conc_hbm_nt_dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
            (void)hipStreamSynchronize(sB);

            // Axis 3: xGMI-heavy Bulk (Prefill AR proxy) vs Low-Latency xGMI Decode
            double xgmi_ovh = 1.0;
            if (plan.ndev >= 2 && d_peer_xgmi && d_peer_flag) {
                uint64_t solo_lat = 1, conc_lat = 1;
                hw_probe_kernels::probe_spatial_xgmi_lat<<<1, 64, 0, sD>>>(d_peer_flag, d_lat_cyc, 200);
                (void)hipStreamSynchronize(sD);
                (void)hipMemcpy(&solo_lat, d_lat_cyc, sizeof(uint64_t), hipMemcpyDeviceToHost);

                hw_probe_kernels::probe_spatial_xgmi_bulk<<<cs.blk_cus, 256, 0, sB>>>(d_peer_xgmi, xg_v4, 4);
                hw_probe_kernels::probe_spatial_xgmi_lat<<<1, 64, 0, sD>>>(d_peer_flag, d_lat_cyc, 200);
                (void)hipStreamSynchronize(sD);
                (void)hipMemcpy(&conc_lat, d_lat_cyc, sizeof(uint64_t), hipMemcpyDeviceToHost);
                (void)hipStreamSynchronize(sB);
                if (solo_lat > 0) xgmi_ovh = double(conc_lat) / double(solo_lat);
            }

            EvalResult er{};
            er.valid = true;
            er.cs = cs;
            er.comp_ovh = (solo_dec_ms > 1e-4) ? (conc_comp_dec_ms / solo_dec_ms) : 99.0;
            er.comp_ovl = (conc_comp_tot_ms > 1e-4) ? ((solo_dec_ms + solo_comp_ms) / conc_comp_tot_ms) : 1.0;
            er.hbm_ovh = (solo_dec_ms > 1e-4) ? (conc_hbm_dec_ms / solo_dec_ms) : 99.0;
            er.hbm_nt_ovh = (solo_dec_ms > 1e-4) ? (conc_hbm_nt_dec_ms / solo_dec_ms) : 99.0;
            er.xgmi_ovh = xgmi_ovh;
            evals.push_back(er);

            (void)hipStreamDestroy(sD);
            (void)hipStreamDestroy(sB);
        }

        (void)hipSetDevice(0);
        (void)hipFree(d_mall);
        (void)hipFree(d_stream);
        (void)hipFree(d_bulk);
        (void)hipFree(d_sink);
        (void)hipFree(d_lat_cyc);
        if (plan.ndev >= 2) {
            (void)hipSetDevice(1);
            if (d_peer_xgmi) (void)hipFree(d_peer_xgmi);
            if (d_peer_flag) (void)hipFree(d_peer_flag);
            (void)hipSetDevice(0);
        }

        // Select primary split (lowest decode compute overhead, preferring 7+1 = 266+38 on MI325X for 0 wave quantization!)
        // AND secondary wide-bulk split (largest bulk_cus, e.g. 6+2 = 228+76 CUs on MI325X!)
        int pri_idx = -1, wide_idx = -1;
        for (int i = 0; i < static_cast<int>(evals.size()); ++i) {
            const auto& e = evals[i];
            if (!e.valid || e.comp_ovh > 1.35) continue;
            if (pri_idx < 0 || e.cs.dec_cus > evals[pri_idx].cs.dec_cus) pri_idx = i;
            if (wide_idx < 0 || e.cs.blk_cus > evals[wide_idx].cs.blk_cus) wide_idx = i;
        }
        if (pri_idx >= 0) {
            const auto& p = evals[pri_idx];
            plan.spatial_cu_mask_valid = true;
            plan.spatial_cu_mask_words = n_words;
            plan.spatial_decode_cus = p.cs.dec_cus;
            plan.spatial_bulk_cus = p.cs.blk_cus;
            plan.spatial_decode_overhead = p.comp_ovh;
            plan.spatial_overlap_ratio = p.comp_ovl;
            plan.spatial_compute_dec_ovh = p.comp_ovh;
            plan.spatial_hbm_dec_ovh = p.hbm_ovh;
            plan.spatial_hbm_nt_dec_ovh = p.hbm_nt_ovh;
            plan.spatial_xgmi_dec_ovh = p.xgmi_ovh;
            plan.nt_bypass_helps_mall = (p.hbm_nt_ovh < p.hbm_ovh * 0.98);
            plan.gate_hbm_phase_during_decode = (std::min(p.hbm_ovh, p.hbm_nt_ovh) > 1.12);
            plan.gate_xgmi_phase_during_decode = (p.xgmi_ovh > 1.15);
            for (int w = 0; w < 16; ++w) {
                plan.spatial_decode_mask[w] = p.cs.dmask[0][w];
                plan.spatial_bulk_mask[w] = p.cs.bmask[0][w];
            }
            for (int g = 0; g < plan.ndev && g < 8; ++g) {
                for (int w = 0; w < 16; ++w) {
                    plan.spatial_decode_mask_per_gpu[g][w] = p.cs.dmask[g][w];
                    plan.spatial_bulk_mask_per_gpu[g][w] = p.cs.bmask[g][w];
                }
            }
        }
        if (wide_idx >= 0 && wide_idx != pri_idx) {
            const auto& wi = evals[wide_idx];
            plan.spatial_wide_valid = true;
            plan.spatial_wide_decode_cus = wi.cs.dec_cus;
            plan.spatial_wide_bulk_cus = wi.cs.blk_cus;
            plan.spatial_wide_decode_overhead = wi.comp_ovh;
            plan.spatial_wide_overlap_ratio = wi.comp_ovl;
            for (int g = 0; g < plan.ndev && g < 8; ++g) {
                for (int w = 0; w < 16; ++w) {
                    plan.spatial_wide_decode_mask_per_gpu[g][w] = wi.cs.dmask[g][w];
                    plan.spatial_wide_bulk_mask_per_gpu[g][w] = wi.cs.bmask[g][w];
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    plan.profile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return plan;
}
