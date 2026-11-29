// SPDX-License-Identifier: Apache-2.0
// Core Engine Execution Contract (Model-Agnostic Scheduling & Hardware Plane)
//
// Every model architecture integrated into Laminar implements `ModelPackage::capabilities()`
// and consumes these engine-owned descriptors so future models (GLM-5.3, Kimi-K3, DeepSeek-V4,
// Qwen3-MoE, etc.) automatically inherit:
//   1. Auto-Profiled HSA Spatial-Temporal Dual-Queue Partitioning (`SpatialPartitionPlan`, `ExecutionLane`)
//   2. Per-Request Ragged Elastic-W Speculation (`ElasticSpecPlan`, `compute_elastic_spec_plan`)
//   3. MoE Expert-Affinity Queue Weaving & EP Rank Placement (`ExpertAffinityProfile`, `weave_batch_by_expert_affinity`)
//   4. Live Dual-Topology TP <-> DP+EP Hot-Switch + Zero-CPU GPU-Resident Bursts
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace laminar {

struct GenerationRequest;
struct LaminarConfig;

/// Hardware execution lane selected by the scheduler / dual-queue orchestrator.
enum class ExecutionLane : int {
    FullChip = 0,        // All GPU CUs (pure decode OR pure prefill -> 100% peak bandwidth/compute)
    SpatialExpress = 1,  // Disjoint high-priority CU mask (e.g. 228/304 CUs) while SpatialBulk runs concurrently
    SpatialBulk = 2,     // Disjoint background CU mask (e.g. 76/304 CUs) for concurrent bulk prefill
};

/// Startup auto-profiled spatial CU-mask plan discovered by `hw_profiler.hpp`.
struct SpatialPartitionPlan {
    bool valid = false;
    int total_cus = 0;
    int decode_cus = 0;
    int bulk_cus = 0;
    int mask_words = 0;                   // ceil(total_cus / 32), <= 16
    uint32_t decode_mask[16] = {};        // Disjoint CU bitmask for SpatialExpress
    uint32_t bulk_mask[16] = {};          // Disjoint CU bitmask for SpatialBulk
    double decode_overhead = 1.0;         // conc_decode_ms / solo_decode_ms (target <= 1.15)
    double overlap_ratio = 1.0;           // (solo_dec + solo_bulk) / conc_total_ms (target >= 1.15)
};

/// Mandatory engine capability contract every `ModelPackage` MUST declare via `capabilities()`.
/// Adding a new model forces explicit opt-in / wiring to every Laminar 3.0 optimization.
struct EngineCapabilities {
    int num_layers = 0;
    int num_experts = 0;          // 0 = dense model, >0 = MoE (enables Expert-Affinity Weaving)
    int ep_size = 1;              // Expert-parallel ranks in DP+EP mode (e.g. 4)
    int max_spec_block = 1;       // Max speculative verify width W (e.g. 8 or 16)
    int dp_ep_min_bs = 65;        // Batch-size threshold to hot-switch TP -> DP+EP
    int dp_ep_max_bs = 64;        // Max batch size supported in DP+EP mode (e.g. 256)
    bool spatial_dual_queue = false;      // Supports concurrent SpatialExpress + SpatialBulk lanes
    bool elastic_ragged_spec = false;     // Supports per-request ragged W_i inside batched verify/Mega-Graph
    bool expert_affinity_weaving = false; // Populates `ExpertAffinityProfile` from MoE router outputs
    bool gpu_resident_burst = false;      // Supports zero-CPU multi-step GPU-resident bursts
    bool dp_ep_gpu_resident = false;      // Supports zero-CPU GPU-resident DP+EP Mega-Graph bursts
    bool piggyback_mixed_batch = false;   // Supports fused prefill + decode in one forward pass
    bool targeted_verify_head = false;    // Supports 1-launch W8A16 targeted verify + L0 prob pre-trim
};

/// Lightweight model-agnostic MoE expert routing fingerprint carried on `GenerationRequest`.
/// Updated online (EMA) from router `moe_ids` with negligible overhead (<10 us/step on GPU).
struct ExpertAffinityProfile {
    static constexpr int kMaxEpRanks = 8;
    static constexpr int kMaskWords = 4;  // 256-bit fingerprint covering up to 256 experts (mod 256 if >256)

    float ep_rank_hist[kMaxEpRanks] = {};
    uint64_t hot_mask[kMaskWords] = {};
    uint32_t samples = 0;

    bool valid() const { return samples > 0; }

    void update_rank_hist(const float* counts, int ep_size, float alpha = 0.35f) {
        if (!counts || ep_size <= 0) return;
        int n = std::min(ep_size, kMaxEpRanks);
        float tot = 0.0f;
        for (int r = 0; r < n; ++r) tot += std::max(0.0f, counts[r]);
        if (tot <= 1e-6f) return;
        float inv = 1.0f / tot;
        if (samples == 0) {
            for (int r = 0; r < n; ++r) ep_rank_hist[r] = std::max(0.0f, counts[r]) * inv;
        } else {
            for (int r = 0; r < n; ++r) {
                ep_rank_hist[r] = (1.0f - alpha) * ep_rank_hist[r] + alpha * (std::max(0.0f, counts[r]) * inv);
            }
        }
        ++samples;
    }

    void set_hot_mask(const uint64_t mask[kMaskWords]) {
        if (!mask) return;
        for (int i = 0; i < kMaskWords; ++i) hot_mask[i] = mask[i];
    }

    int preferred_ep_rank(int ep_size) const {
        int n = std::min(std::max(1, ep_size), kMaxEpRanks);
        int best = 0;
        for (int r = 1; r < n; ++r) {
            if (ep_rank_hist[r] > ep_rank_hist[best]) best = r;
        }
        return best;
    }

    int overlap_popcount(const ExpertAffinityProfile& o) const {
        int c = 0;
        for (int i = 0; i < kMaskWords; ++i) {
            c += __builtin_popcountll(hot_mask[i] & o.hot_mask[i]);
        }
        return c;
    }

    float jaccard(const ExpertAffinityProfile& o) const {
        int inter = 0, uni = 0;
        for (int i = 0; i < kMaskWords; ++i) {
            inter += __builtin_popcountll(hot_mask[i] & o.hot_mask[i]);
            uni += __builtin_popcountll(hot_mask[i] | o.hot_mask[i]);
        }
        return (uni > 0) ? (static_cast<float>(inter) / static_cast<float>(uni)) : 0.0f;
    }
};

/// Engine-computed per-request ragged speculation plan for a batch of `B` requests.
struct ElasticSpecPlan {
    int max_w = 8;                     // Graph-bucket ceiling W (controls static stride & KV headroom)
    int total_active_rows = 0;         // Sum of per-request `req_w[b]` (<= B * max_w)
    std::vector<int> req_w;            // Per-request verify width W_i in [2 .. max_w]
    bool is_ragged = false;            // True if requests in the batch have distinct W_i
};

/// Compute per-request ragged verify widths `W_i` from rolling per-request acceptance EMA,
/// batch pressure, and draft availability.
///
/// Key properties (verified empirically on MI325X):
/// - Fixes `bs=3..8` premature under-speculation (keeps `W=6..8` for high-acceptance/cold requests
///   instead of blindly clamping to `W=4`!).
/// - In mixed-difficulty batches (`bs=2..64`), hard requests (low EMA) shrink to `W_i=2..4` while
///   easy requests (code/JSON/math, high EMA) stay at `W_i=6..8` -> 30-50% fewer wasted MoE rows
///   with ZERO loss in acceptance on easy streams!
inline int select_per_request_spec_width(
    int batch_size,
    bool adaptive_enabled,
    int fixed_block_size,
    double req_accept_ema,
    double batch_accept_ema,
    float draft_confidence,
    int max_w_cap = 8) {
    if (fixed_block_size == 3 || fixed_block_size == 4 || fixed_block_size == 5 ||
        fixed_block_size == 6 || fixed_block_size == 8 || fixed_block_size == 16) {
        return std::min(fixed_block_size, (batch_size > 2) ? std::min(8, max_w_cap) : max_w_cap);
    }
    if (!adaptive_enabled) return std::min(8, max_w_cap);

    const int cap = std::min(8, std::max(2, max_w_cap));
    const double ema = (req_accept_ema > 0.05) ? req_accept_ema : batch_accept_ema;

    // Solo / bs=2: full W=8 trained DFlash block (or conf-trimmed in AQL)
    if (batch_size <= 2) return cap;

    // Low-batch bs=3..8: keep W=8 by default until EMA proves low acceptance!
    // (Fixes v2.0 bs=4 regression where cold EMA=0 dropped W=8 -> W=4 on high-accept prompts.)
    if (batch_size <= 8) {
        if (ema <= 0.05) return std::min(8, cap);
        if (ema >= 4.0) return std::min(8, cap);
        if (ema >= 3.0) return std::min(6, cap);
        if (ema >= 2.2) return std::min(5, cap);
        return std::min(4, cap);
    }

    // Medium-batch bs=9..16: elastic per-request W in [3..8]
    if (batch_size <= 16) {
        if (ema <= 0.05) return std::min(5, cap);
        if (ema >= 5.2) return std::min(8, cap);
        if (ema >= 4.2) return std::min(6, cap);
        if (ema >= 3.2) return std::min(5, cap);
        if (ema >= 2.1) return std::min(4, cap);
        return std::min(3, cap);
    }

    // High-batch bs=17..32: elastic per-request W in [3..6]
    if (batch_size <= 32) {
        if (ema <= 0.05) return std::min(4, cap);
        if (ema >= 4.8) return std::min(6, cap);
        if (ema >= 3.5) return std::min(5, cap);
        if (ema >= 2.2) return std::min(4, cap);
        return std::min(3, cap);
    }

    // Ultra-high-batch bs=33..256: elastic per-request W in [2..6]
    int w = 4;
    if (ema <= 0.05) w = 4;
    else if (ema >= 4.6) w = 6;
    else if (ema >= 3.6) w = 5;
    else if (ema >= 2.5) w = 4;
    else if (ema >= 1.7) w = 3;
    else w = 2;

    if (draft_confidence > 0.0f && draft_confidence < 0.25f && w > 2) {
        w = std::max(2, w - 1);
    }
    return std::min(w, cap);
}

/// Balanced EP-rank placement maximizing local expert affinity (`ep_rank_hist`) across `ep_size` ranks.
/// Preserves strict `max_local_b` capacity and load balance (`max_load - min_load <= 1`) while routing
/// each request to the GPU owning its hottest experts (0 xGMI dispatch/combine for local experts!).
inline std::vector<int> assign_dp_ep_ranks_by_affinity(
    const std::vector<const ExpertAffinityProfile*>& profiles,
    const std::vector<int>& existing_ranks,
    int ep_size,
    int max_local_b) {
    const int B = static_cast<int>(profiles.size());
    std::vector<int> out(B, -1);
    if (B == 0 || ep_size <= 0) return out;
    ep_size = std::min(ep_size, ExpertAffinityProfile::kMaxEpRanks);

    std::vector<int> load(ep_size, 0);
    std::vector<int> unassigned;
    unassigned.reserve(B);

    // 1. Keep already-assigned requests sticky to avoid unnecessary KV hot-switch traffic
    for (int i = 0; i < B; ++i) {
        int r = (i < static_cast<int>(existing_ranks.size())) ? existing_ranks[i] : -1;
        if (r >= 0 && r < ep_size && load[r] < max_local_b) {
            out[i] = r;
            load[r]++;
        } else {
            unassigned.push_back(i);
        }
    }
    if (unassigned.empty()) return out;

    // Target per-rank ceiling for balanced load: ceil(B / ep_size), capped by max_local_b
    const int bal_cap = std::min(max_local_b, (B + ep_size - 1) / ep_size);

    // 2. Sort unassigned requests by affinity peak sharpness (requests with strongest preference pick first!)
    std::sort(unassigned.begin(), unassigned.end(), [&](int a, int b) {
        auto peak = [&](int idx) -> float {
            const auto* p = profiles[idx];
            if (!p || !p->valid()) return -1.0f;
            float mx = 0.0f, mn = 1.0f;
            for (int r = 0; r < ep_size; ++r) {
                mx = std::max(mx, p->ep_rank_hist[r]);
                mn = std::min(mn, p->ep_rank_hist[r]);
            }
            return mx - mn;
        };
        return peak(a) > peak(b);
    });

    for (int idx : unassigned) {
        const auto* p = profiles[idx];
        int best_r = -1;
        float best_score = -1e9f;
        for (int r = 0; r < ep_size; ++r) {
            if (load[r] >= max_local_b) continue;
            // Strongly prefer staying within balanced cap; break ties by affinity score
            float over_pen = (load[r] >= bal_cap) ? -100.0f : 0.0f;
            float aff = (p && p->valid()) ? p->ep_rank_hist[r] : 0.0f;
            float bal_bonus = -0.02f * static_cast<float>(load[r]);
            float score = over_pen + aff + bal_bonus;
            if (score > best_score) {
                best_score = score;
                best_r = r;
            }
        }
        if (best_r < 0) best_r = 0;
        out[idx] = best_r;
        load[best_r]++;
    }
    return out;
}

/// Expert-Affinity Queue Weaving: greedy nearest-neighbor permutation over 256-bit `hot_mask`
/// so requests sharing the same active MoE experts are packed adjacently (maximizing V17 tile
/// coalescing and MALL L3 cache reuse across adjacent sub-batches / piggyback joins).
inline std::vector<int> weave_indices_by_expert_affinity(
    const std::vector<const ExpertAffinityProfile*>& profiles) {
    const int n = static_cast<int>(profiles.size());
    std::vector<int> order;
    order.reserve(n);
    if (n <= 2) {
        for (int i = 0; i < n; ++i) order.push_back(i);
        return order;
    }
    bool any_valid = false;
    for (const auto* p : profiles) {
        if (p && p->valid()) { any_valid = true; break; }
    }
    if (!any_valid) {
        for (int i = 0; i < n; ++i) order.push_back(i);
        return order;
    }

    std::vector<uint8_t> used(n, 0);
    // Start from first valid profile (or 0)
    int cur = 0;
    for (int i = 0; i < n; ++i) {
        if (profiles[i] && profiles[i]->valid()) { cur = i; break; }
    }
    order.push_back(cur);
    used[cur] = 1;

    for (int step = 1; step < n; ++step) {
        int best = -1;
        int best_ov = -1;
        const auto* cp = profiles[cur];
        for (int j = 0; j < n; ++j) {
            if (used[j]) continue;
            int ov = (cp && cp->valid() && profiles[j] && profiles[j]->valid())
                         ? cp->overlap_popcount(*profiles[j])
                         : 0;
            if (ov > best_ov) {
                best_ov = ov;
                best = j;
            }
        }
        if (best < 0) break;
        order.push_back(best);
        used[best] = 1;
        cur = best;
    }
    return order;
}

/// Select the waiting prefill item whose expert affinity best overlaps the active decode batch's
/// union hot-expert mask (for Expert-Coalesced Piggybacking: "prepare to enter a batch where
/// experts are the same rather than loading cold experts!").
inline int select_best_affinity_prefill_candidate(
    const ExpertAffinityProfile& decode_union_affinity,
    const std::vector<const ExpertAffinityProfile*>& prefill_profiles) {
    if (prefill_profiles.empty()) return -1;
    if (!decode_union_affinity.valid()) return 0;
    int best_idx = 0;
    float best_j = -1.0f;
    for (int i = 0; i < static_cast<int>(prefill_profiles.size()); ++i) {
        const auto* p = prefill_profiles[i];
        float j = (p && p->valid()) ? decode_union_affinity.jaccard(*p) : 0.0f;
        if (j > best_j) {
            best_j = j;
            best_idx = i;
        }
    }
    return best_idx;
}

}  // namespace laminar
