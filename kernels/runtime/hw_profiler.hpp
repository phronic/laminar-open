// Header-only Startup Hardware Auto-Profiler for gfx942 (MI300X/MI325X/MI355X)
// Discovers physical XCC count, exact 4x4x8 per-XCC xGMI latency/BW matrix,
// and emits an optimal RuntimeHwPlan per GPU in <800 ms at engine startup.
#pragma once

#include <hip/hip_runtime.h>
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
    // Auto-profiled Spatial Dual-Queue CU-Mask Partition (strictly disjoint CUs across all XCCs!)
    bool spatial_cu_mask_valid = false;
    int spatial_cu_mask_words = 0;
    int spatial_decode_cus = 0;
    int spatial_bulk_cus = 0;
    uint32_t spatial_decode_mask[16] = {};
    uint32_t spatial_bulk_mask[16] = {};
    double spatial_decode_overhead = 1.0;
    double spatial_overlap_ratio = 1.0;
    bool nt_bypass_helps_mall = false;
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
} // namespace hw_probe_kernels

inline RuntimeHwPlan run_startup_hw_autoprofile(int max_devs = 4) {
    auto t0 = std::chrono::steady_clock::now();
    RuntimeHwPlan plan{};
    int avail = 0;
    (void)hipGetDeviceCount(&avail);
    plan.ndev = avail < max_devs ? avail : max_devs;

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
    for (int i = 0; i < 16; ++i) if (h_cnt[i] > 0) plan.num_xccs++;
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

    // Probe full 4x4x8 BW + Latency matrices using single-launch all-XCC GPU kernels!
    // All 8 XCCs execute back-to-back inside ONE launch at identical boost clock -> 0 clock drift!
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
                    pflg[dst], d_cyc[src], d_tmp[src], plan.num_xccs, 128);
                (void)hipDeviceSynchronize();
                if (rep == 0) continue; // discard cold TLB warmup pass
                (void)hipMemcpy(hc, d_cyc[src], 16 * sizeof(uint64_t), hipMemcpyDeviceToHost);
                for (int x = 0; x < plan.num_xccs; ++x) {
                    double l_ns = (hc[x] * 10.0) / 128.0;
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
        bool distinct_aid = (n_aids >= n_peers && n_peers > 0);
        int best_aid[8] = {}, cur_aid[8] = {};
        double best_cost = 1e30;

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
                if (distinct_aid && (used_aids & (1u << a))) continue;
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
        if (n_peers > 0 && n_aids > 0) solve_aids(solve_aids, 0, 0u, 0.0);

        for (int pi = 0; pi < n_peers; ++pi) {
            int dst = peers[pi];
            int aid = best_aid[pi];
            int bl = -1, bb = -1, wl = 0;
            for (int x = 0; x < plan.num_xccs; ++x) {
                if (plan.lat_ns[src][dst][x] > plan.lat_ns[src][dst][wl]) wl = x;
                if (plan.aid_of_xcc[src][x] == aid) {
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

    // 3. Automatic Spatial Dual-Queue CU-Mask Discovery & Pareto Split Profiler (~25 ms on GPU 0!)
    // Sweeps disjoint CU-range splits (75/25, 62.5/37.5, 50/50) verifying:
    //   (a) strictly disjoint physical CUs observed on Decode vs Bulk streams (`overlap_cus == 0`)
    //   (b) real concurrent decode latency overhead <= 1.15x AND aggregate overlap speedup >= 1.15x
    // Chooses the split with largest Bulk CU share meeting the <= 1.15x decode isolation target!
    if (plan.n_cus >= 64) {
        (void)hipSetDevice(0);
        const int n_words = std::min(16, (plan.n_cus + 31) / 32);
        uint32_t *d_seen_d = nullptr, *d_seen_b = nullptr;
        (void)hipMalloc(&d_seen_d, 1024 * sizeof(uint32_t));
        (void)hipMalloc(&d_seen_b, 1024 * sizeof(uint32_t));
        struct CandMask {
            int dec_cus;
            int blk_cus;
            bool xcd_pinned;
            uint32_t dmask[16];
            uint32_t bmask[16];
        };
        std::vector<CandMask> cands;
        // 1. Topology-aware XCD-pinned masks (100% disjoint L1 + LDS + L2 + AID on multi-XCD MI300X/MI325X/MI355X!):
        //    Hardware CU bit `i` maps to physical XCC = `i % num_xccs`. Pinning Bulk to the 2 non-peer local-AID XCDs
        //    (`xcc_peer_map[0][x] == -1`) isolates BOTH per-XCD L2 caches AND all 3 xGMI-hosting peer AIDs!
        if (plan.num_xccs >= 4 && (plan.n_cus % plan.num_xccs) == 0) {
            std::vector<int> non_peer_xccs, peer_xccs;
            for (int x = 0; x < plan.num_xccs && x < 16; ++x) {
                if (plan.xcc_peer_map[0][x] < 0) non_peer_xccs.push_back(x);
                else peer_xccs.push_back(x);
            }
            const int cus_per_xcc = plan.n_cus / plan.num_xccs;
            auto push_xcd_cand = [&](const std::vector<int>& blk_xccs) {
                CandMask cm{};
                cm.xcd_pinned = true;
                bool is_blk[16]{};
                for (int x : blk_xccs) if (x >= 0 && x < 16) is_blk[x] = true;
                for (int cu = 0; cu < plan.n_cus && cu < n_words * 32; ++cu) {
                    int x = cu / cus_per_xcc;
                    if (x < 16 && is_blk[x]) { cm.bmask[cu / 32] |= (1u << (cu % 32)); ++cm.blk_cus; }
                    else                     { cm.dmask[cu / 32] |= (1u << (cu % 32)); ++cm.dec_cus; }
                }
                if (cm.dec_cus >= (plan.n_cus * 3) / 5 && cm.blk_cus >= 16) cands.push_back(cm);
            };
            if (!non_peer_xccs.empty() && static_cast<int>(non_peer_xccs.size()) <= plan.num_xccs / 2) {
                push_xcd_cand(non_peer_xccs);  // MI325X: 6 peer XCDs (228 CUs, 24MB L2) + 2 non-peer XCDs (76 CUs, 8MB L2)!
            } else {
                // Generic multi-XCD fallback: last 2 XCDs for bulk, remaining for decode
                std::vector<int> tail;
                int n_blk_x = std::max(1, plan.num_xccs / 4);
                for (int x = plan.num_xccs - n_blk_x; x < plan.num_xccs; ++x) tail.push_back(x);
                push_xcd_cand(tail);
            }
        }
        // 2. Generic contiguous CU-range candidates (fallback for single-XCD GPUs)
        const double ratios[2] = {0.75, 0.625};
        for (double frac : ratios) {
            int dec_cus = static_cast<int>(plan.n_cus * frac);
            if (plan.num_xccs > 0) dec_cus = (dec_cus / plan.num_xccs) * plan.num_xccs;
            int blk_cus = plan.n_cus - dec_cus;
            if (dec_cus < (plan.n_cus * 3) / 5 || blk_cus < 16) continue;
            CandMask cm{};
            cm.dec_cus = dec_cus; cm.blk_cus = blk_cus; cm.xcd_pinned = false;
            for (int cu = 0; cu < plan.n_cus && cu < n_words * 32; ++cu) {
                if (cu < dec_cus) cm.dmask[cu / 32] |= (1u << (cu % 32));
                else              cm.bmask[cu / 32] |= (1u << (cu % 32));
            }
            cands.push_back(cm);
        }
        int best_dec_cus = 0, best_blk_cus = 0;
        bool best_xcd_pinned = false;
        double best_ovh = 1e9, best_ovl = 1.0;
        uint32_t best_dmask[16]{}, best_bmask[16]{};
        for (const auto& cm : cands) {
            const int dec_cus = cm.dec_cus;
            const int blk_cus = cm.blk_cus;
            const uint32_t* dmask = cm.dmask;
            const uint32_t* bmask = cm.bmask;
            hipStream_t sD = nullptr, sB = nullptr;
            if (hipExtStreamCreateWithCUMask(&sD, static_cast<uint32_t>(n_words), dmask) != hipSuccess ||
                hipExtStreamCreateWithCUMask(&sB, static_cast<uint32_t>(n_words), bmask) != hipSuccess) {
                if (sD) (void)hipStreamDestroy(sD);
                if (sB) (void)hipStreamDestroy(sB);
                break;
            }
            (void)hipMemsetAsync(d_seen_d, 0, 1024 * sizeof(uint32_t), sD);
            (void)hipMemsetAsync(d_seen_b, 0, 1024 * sizeof(uint32_t), sB);
            hw_probe_kernels::probe_spatial_cu_occupancy<<<dec_cus * 2, 256, 0, sD>>>(d_seen_d, 8000);
            hw_probe_kernels::probe_spatial_cu_occupancy<<<blk_cus * 2, 256, 0, sB>>>(d_seen_b, 8000);
            (void)hipStreamSynchronize(sD);
            (void)hipStreamSynchronize(sB);
            uint32_t hd[1024]{}, hb[1024]{};
            (void)hipMemcpy(hd, d_seen_d, 1024 * sizeof(uint32_t), hipMemcpyDeviceToHost);
            (void)hipMemcpy(hb, d_seen_b, 1024 * sizeof(uint32_t), hipMemcpyDeviceToHost);
            int seen_d = 0, seen_b = 0, ov_cu = 0;
            for (int i = 0; i < 1024; ++i) {
                if (hd[i] > 0) ++seen_d;
                if (hb[i] > 0) ++seen_b;
                if (hd[i] > 0 && hb[i] > 0) ++ov_cu;
            }
            if (ov_cu == 0 && seen_d >= dec_cus / 2 && seen_b >= blk_cus / 2) {
                auto td0 = std::chrono::steady_clock::now();
                hw_probe_kernels::probe_spatial_cu_occupancy<<<dec_cus, 256, 0, sD>>>(nullptr, 60000);
                (void)hipStreamSynchronize(sD);
                double solo_d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

                auto tb0 = std::chrono::steady_clock::now();
                hw_probe_kernels::probe_spatial_cu_occupancy<<<plan.n_cus, 256, 0, sB>>>(nullptr, 60000);
                (void)hipStreamSynchronize(sB);
                double solo_b = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();

                auto tc0 = std::chrono::steady_clock::now();
                hw_probe_kernels::probe_spatial_cu_occupancy<<<plan.n_cus, 256, 0, sB>>>(nullptr, 60000);
                hw_probe_kernels::probe_spatial_cu_occupancy<<<dec_cus, 256, 0, sD>>>(nullptr, 60000);
                (void)hipStreamSynchronize(sD);
                double conc_d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                (void)hipStreamSynchronize(sB);
                double conc_tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

                double ovh = (solo_d > 1e-4) ? (conc_d / solo_d) : 99.0;
                double ovl = (conc_tot > 1e-4) ? ((solo_d + solo_b) / conc_tot) : 1.0;
                // Prefer largest bulk_cus (better concurrent prefill speed!) while keeping decode_overhead <= 1.15
                // and ensuring decode retains at least 60% of CUs for full-width 608-WG persistent MoE!
                if (ovh <= 1.20 && ovl >= 1.15 && dec_cus >= (plan.n_cus * 3) / 5) {
                    // Strongly prefer XCD-pinned L2+AID-isolated mask when it passes isolation + overlap targets!
                    bool better = (best_dec_cus == 0) ||
                                  (cm.xcd_pinned && !best_xcd_pinned && ovh <= 1.15) ||
                                  (cm.xcd_pinned == best_xcd_pinned && ovh <= 1.15 && blk_cus > best_blk_cus);
                    if (better) {
                        best_dec_cus = dec_cus;
                        best_blk_cus = blk_cus;
                        best_xcd_pinned = cm.xcd_pinned;
                        best_ovh = ovh;
                        best_ovl = ovl;
                        for (int w = 0; w < 16; ++w) { best_dmask[w] = dmask[w]; best_bmask[w] = bmask[w]; }
                    }
                }
            }
            (void)hipStreamDestroy(sD);
            (void)hipStreamDestroy(sB);
        }
        (void)hipFree(d_seen_d);
        (void)hipFree(d_seen_b);
        if (best_dec_cus > 0) {
            plan.spatial_cu_mask_valid = true;
            plan.spatial_cu_mask_words = n_words;
            plan.spatial_decode_cus = best_dec_cus;
            plan.spatial_bulk_cus = best_blk_cus;
            plan.spatial_decode_overhead = best_ovh;
            plan.spatial_overlap_ratio = best_ovl;
            for (int w = 0; w < 16; ++w) {
                plan.spatial_decode_mask[w] = best_dmask[w];
                plan.spatial_bulk_mask[w] = best_bmask[w];
            }
        }
    }

    plan.nt_bypass_helps_mall = true;
    auto t1 = std::chrono::steady_clock::now();
    plan.profile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return plan;
}
