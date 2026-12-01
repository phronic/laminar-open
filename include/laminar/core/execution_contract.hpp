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
    FullChip = 0,            // All GPU CUs (pure decode OR pure prefill -> 100% peak bandwidth/compute)
    SpatialExpress = 1,      // Primary disjoint high-priority CU mask (e.g. 266/304 CUs = 7 XCDs: 0 wave quantization!)
    SpatialBulk = 2,         // Primary disjoint background CU mask (e.g. 38/304 CUs = 1 non-peer XCD)
    SpatialExpressWide = 3,  // Wide-bulk disjoint decode CU mask (e.g. 228/304 CUs = 6 peer XCDs)
    SpatialBulkWide = 4,     // Wide-bulk disjoint background CU mask (e.g. 76/304 CUs = full 2-XCD non-peer AID)
};

/// Startup auto-profiled per-GPU spatial CU-mask & 3-axis contention plan from `hw_profiler.hpp`.
struct SpatialPartitionPlan {
    bool valid = false;
    int total_cus = 0;
    int decode_cus = 0;
    int bulk_cus = 0;
    int mask_words = 0;                          // ceil(total_cus / 32), <= 16
    uint32_t decode_mask[16] = {};               // GPU 0 primary mask (backward-compat summary)
    uint32_t bulk_mask[16] = {};
    uint32_t decode_mask_per_gpu[8][16] = {};    // Per-GPU disjoint non-peer AID masks!
    uint32_t bulk_mask_per_gpu[8][16] = {};
    double decode_overhead = 1.0;                // Compute-phase conc_decode_ms / solo_decode_ms
    double overlap_ratio = 1.0;                  // Compute-phase (solo_dec + solo_bulk) / conc_total_ms
    // Secondary wide-bulk split (e.g. 228+76 CUs = 6+2 XCDs)
    bool wide_valid = false;
    int wide_decode_cus = 0;
    int wide_bulk_cus = 0;
    uint32_t wide_decode_mask_per_gpu[8][16] = {};
    uint32_t wide_bulk_mask_per_gpu[8][16] = {};
    double wide_decode_overhead = 1.0;
    double wide_overlap_ratio = 1.0;
    // Real 3-axis contention measurements (Compute / HBM+MALL / xGMI)
    double compute_dec_ovh = 1.0;
    double hbm_dec_ovh = 1.0;
    double hbm_nt_dec_ovh = 1.0;
    double xgmi_dec_ovh = 1.0;
    bool nt_bypass_helps_mall = false;
    bool gate_hbm_phase_during_decode = false;   // Gate Bulk MoE when decode_active == 1
    bool gate_xgmi_phase_during_decode = false;  // Gate Bulk Prefill-AR when decode_active == 1
};

/// Operating mode of the rolling online Dual-Queue Contention Controller.
enum class DualQueueMode : int {
    CooperativeFullChip = 0,     // 304-CU Zero-Save cooperative layer time-slicing
    SpatialPhaseGated = 1,       // Primary 280+24 split + GPU-side phase gate on MoE/AR
    SpatialWidePhaseGated = 2,   // Wide-bulk 224+80 split + GPU-side phase gate on MoE/AR
    SpatialUngated = 3,          // Compute-bound workload: free spatial overlap with zero gating
    SpatialPhaseSplit = 4,       // Zero-xGMI-collision split: Phase A (QKV/FMHA/O) async on Bulk CUs || Decode, Phase B on FullChip!
};

inline const char* dual_queue_mode_name(DualQueueMode m) {
    switch (m) {
        case DualQueueMode::CooperativeFullChip: return "cooperative_fullchip";
        case DualQueueMode::SpatialPhaseGated: return "spatial_phase_gated";
        case DualQueueMode::SpatialWidePhaseGated: return "spatial_wide_phase_gated";
        case DualQueueMode::SpatialUngated: return "spatial_ungated";
        case DualQueueMode::SpatialPhaseSplit: return "spatial_phase_split";
    }
    return "unknown";
}

/// Rolling closed-loop phase-aware Dual-Queue controller (model-agnostic!).
/// Replaces binary permanent throttling with hysteresis + periodic re-probe across
/// solo & batched decode regimes, using real per-step decode latency and startup 3-axis probes.
struct DualQueueController {
    DualQueueMode mode = DualQueueMode::CooperativeFullChip;
    bool initialized = false;
    bool wide_available = false;
    bool startup_needs_gate = true;
    bool xgmi_contended = false;        // True if startup 3-axis profiler measured xGMI cliff (xgmi_dec_ovh > 1.80)
    // Separate EMAs for solo (bs==1) and batched (bs==2..32) so batch step latencies never pollute solo baseline!
    double fullchip_solo_ms = 0.0;
    double spatial_solo_ms = 0.0;
    double fullchip_batch_ms = 0.0;
    double spatial_batch_ms = 0.0;
    double prefill_ms_per_layer_ema = 0.0;
    int spatial_samples_since_switch = 0;
    int coop_steps_since_fallback = 0;
    int mode_switches = 0;
    int reprobe_count = 0;
    static constexpr int kReprobeInterval = 32;  // Re-probe spatial every 32 cooperative mixed steps (when not xGMI-cliffed)

    void init_from_plan(const SpatialPartitionPlan& sp) {
        if (initialized) return;
        initialized = true;
        wide_available = sp.wide_valid;
        startup_needs_gate = sp.gate_hbm_phase_during_decode || sp.gate_xgmi_phase_during_decode;
        // On 4-GPU synchronous TP4 (109 barriers/step), concurrent Bulk HBM/MALL pressure (>1.15x) or xGMI (>1.80x)
        // amplifies cross-GPU barrier skew; start directly in Zero-Save CooperativeFullChip (0 calibration spikes!).
        // Use SpatialPhaseSplit when compute contention is low and HBM/xGMI contention is modest, or SpatialUngated if contention-free.
        xgmi_contended = (sp.xgmi_dec_ovh > 1.80) || (sp.hbm_dec_ovh > 1.15);
        if (!sp.valid || xgmi_contended) {
            mode = DualQueueMode::CooperativeFullChip;
        } else if (startup_needs_gate) {
            mode = (sp.compute_dec_ovh <= 1.25) ? DualQueueMode::SpatialPhaseSplit
                                                : DualQueueMode::CooperativeFullChip;
        } else if (sp.compute_dec_ovh <= 1.20) {
            mode = DualQueueMode::SpatialUngated;
        } else {
            mode = DualQueueMode::SpatialPhaseGated;
        }
    }

    /// Select execution lanes for a mixed Mode 2 step given active decode batch size & bulk token count.
    void select_lanes(
        const SpatialPartitionPlan& sp, int decode_bs, int bulk_rem_tokens,
        ExecutionLane& out_dec_lane, ExecutionLane& out_bulk_lane, bool& out_phase_gate) const {
        if (!sp.valid || mode == DualQueueMode::CooperativeFullChip) {
            out_dec_lane = ExecutionLane::FullChip;
            out_bulk_lane = ExecutionLane::FullChip;
            out_phase_gate = false;
            return;
        }
        out_phase_gate = (mode == DualQueueMode::SpatialPhaseGated || mode == DualQueueMode::SpatialWidePhaseGated);
        // Keep solo & small batches (decode_bs < 16, where M <= 64 invokes 264/276-WG cooperative kernels)
        // strictly on Primary (>= 276 CUs for 1-wave co-residency!); use Wide-Bulk (224+80 CUs) ONLY when
        // wide_decode_cus >= 276 OR decode_bs in [16..32] (where M > 64 uses pure FP8 GEMM + V17 MoE!).
        const bool wide_safe_for_all = (sp.wide_decode_cus >= 276);
        bool use_wide = sp.wide_valid &&
                        ((decode_bs >= 16 && decode_bs <= 32) ||
                         (wide_safe_for_all &&
                          (mode == DualQueueMode::SpatialWidePhaseGated ||
                           (mode == DualQueueMode::SpatialUngated && bulk_rem_tokens >= 4096))));
        out_dec_lane = use_wide ? ExecutionLane::SpatialExpressWide : ExecutionLane::SpatialExpress;
        out_bulk_lane = use_wide ? ExecutionLane::SpatialBulkWide : ExecutionLane::SpatialBulk;
    }

    /// Dynamic Latency-Budget Layer-Slice Controller: keeps every Mode 2 prefill slice within
    /// a tight ITL budget (~5.5 ms solo / ~9.0 ms batched) regardless of prompt length (1K..16K)!
    void observe_prefill_slice(int layers_done, double slice_ms) {
        if (layers_done <= 0 || slice_ms <= 0.05) return;
        const double mpl = slice_ms / static_cast<double>(layers_done);
        prefill_ms_per_layer_ema =
            (prefill_ms_per_layer_ema < 0.02) ? mpl : (0.70 * prefill_ms_per_layer_ema + 0.30 * mpl);
    }

    int compute_budget_slice_layers(int decode_bs, int default_slice_layers, int num_layers) const {
        const int def = std::clamp(default_slice_layers, 1, std::max(1, num_layers));
        if (prefill_ms_per_layer_ema < 0.05) {
            // Cold start before first slice measurement: keep solo extra snappy (2-3 layers)!
            return (decode_bs <= 1) ? std::min(def, 3) : def;
        }
        const double target_ms = (decode_bs <= 1) ? 5.5 : 9.0;
        int est = static_cast<int>(std::lround(target_ms / prefill_ms_per_layer_ema));
        return std::clamp(est, 1, std::min(8, std::max(1, num_layers)));
    }

    /// Observe a completed decode step and adapt mode with hysteresis + periodic re-probe.
    void observe_decode(int decode_bs, ExecutionLane lane, double step_ms, bool bulk_active) {
        if (step_ms <= 0.05) return;
        const bool is_solo = (decode_bs <= 1);
        double& fc_ema = is_solo ? fullchip_solo_ms : fullchip_batch_ms;
        double& sp_ema = is_solo ? spatial_solo_ms : spatial_batch_ms;
        if (lane == ExecutionLane::FullChip) {
            if (!bulk_active) {
                fc_ema = (fc_ema < 0.05) ? step_ms : (0.80 * fc_ema + 0.20 * step_ms);
            } else if (mode == DualQueueMode::CooperativeFullChip && !xgmi_contended) {
                // Periodic re-probe back into spatial mode (skipped when startup profiler proved hardware HBM/xGMI contention!)
                if (++coop_steps_since_fallback >= kReprobeInterval) {
                    coop_steps_since_fallback = 0;
                    spatial_samples_since_switch = 0;
                    sp_ema = 0.0;
                    mode = startup_needs_gate ? DualQueueMode::SpatialPhaseSplit
                                              : DualQueueMode::SpatialPhaseGated;
                    ++reprobe_count;
                    ++mode_switches;
                }
            }
        } else {
            sp_ema = (sp_ema < 0.05) ? step_ms : (0.75 * sp_ema + 0.25 * step_ms);
            ++spatial_samples_since_switch;
            if (spatial_samples_since_switch >= 4 && fc_ema > 0.3) {
                const double ratio = sp_ema / fc_ema;
                if (mode == DualQueueMode::SpatialUngated && ratio > 1.35) {
                    mode = DualQueueMode::SpatialPhaseGated;
                    spatial_samples_since_switch = 0;
                    sp_ema = 0.0;
                    ++mode_switches;
                } else if (mode == DualQueueMode::SpatialPhaseSplit && ratio > 1.30) {
                    // Phase-Split exceeded 1.30x overhead -> fall back cleanly to Cooperative FullChip
                    mode = DualQueueMode::CooperativeFullChip;
                    spatial_samples_since_switch = 0;
                    coop_steps_since_fallback = 0;
                    ++mode_switches;
                } else if ((mode == DualQueueMode::SpatialPhaseGated || mode == DualQueueMode::SpatialWidePhaseGated) &&
                           ratio > 1.50) {
                    mode = DualQueueMode::CooperativeFullChip;
                    spatial_samples_since_switch = 0;
                    coop_steps_since_fallback = 0;
                    ++mode_switches;
                } else if (mode == DualQueueMode::SpatialPhaseGated && wide_available &&
                           ratio <= 1.15 && spatial_samples_since_switch >= 8) {
                    // Headroom available: promote to Wide-Bulk for higher concurrent prefill speed!
                    mode = DualQueueMode::SpatialWidePhaseGated;
                    spatial_samples_since_switch = 0;
                    ++mode_switches;
                }
            }
        }
    }
};
/// Mandatory engine capability contract every `ModelPackage` MUST declare via `capabilities()`.
/// The core scheduler reads ONLY these fields (never architecture-specific constants) to drive:
///   - Speculative decode headroom, draft-token limits, burst sizing, and elastic ragged verify width
///   - Spatial Dual-Queue CU partitioning (`spatial_dual_queue`, `spatial_max_tp_bs`)
///   - MoE Expert-Affinity Queue Weaving & EP placement (`num_experts`, `ep_size`, `expert_affinity_weaving`)
///   - Live Dual-Topology TP <-> DP+EP hot-switching (`dp_ep_min_bs`, `dp_ep_max_bs`, `dp_ep_gpu_resident`)
///   - Fused chunked-prefill + decode piggybacking (`piggyback_mixed_batch`, `piggyback_max_tokens`, `piggyback_max_decode_seqs`)
struct EngineCapabilities {
    int num_layers = 0;
    int num_experts = 0;                  // 0 = dense model, >0 = MoE (enables Expert-Affinity Weaving)
    int ep_size = 1;                      // Expert-parallel ranks in DP+EP mode (e.g. 4 or 8)
    int max_spec_block = 1;               // Max speculative verify width W in batched/solo decode (1 = non-speculative; e.g. 4 for MTP-3, 8 or 16 for DFlash)
    int max_batch_size = 64;              // Max TP batch size supported in `decode_step` / `spec_decode_batch*` (default 64)
    int max_spec_burst_steps = 4;         // Max consecutive GPU-resident steps per burst (1..8)
    int dp_ep_min_bs = 65;                // Batch-size threshold to hot-switch TP -> DP+EP
    int dp_ep_max_bs = 64;                // Max batch size supported in DP+EP mode (e.g. 256 on 4 GPUs, 512 on 8 GPUs)
    int spatial_max_tp_bs = 32;           // Max TP decode batch size eligible for Spatial Dual-Queue overlap
    int piggyback_max_decode_seqs = 64;   // Max active decode batch size supported by `spec_decode_and_prefill_batch`
    int piggyback_max_total_tokens = 2048;// Max combined (decode + prefill) tokens supported by `spec_decode_and_prefill_batch`
    std::vector<int> spec_width_buckets;  // Optional ascending graph-cacheable verify widths W (e.g. {2, 3, 4} or {3, 4, 6, 8}); empty = any W in [2..max_spec_block]
    bool spatial_dual_queue = false;      // Supports concurrent SpatialExpress + SpatialBulk lanes
    bool elastic_ragged_spec = false;     // Supports per-request ragged W_i inside batched verify/Mega-Graph
    bool expert_affinity_weaving = false; // Populates `ExpertAffinityProfile` from MoE router outputs
    bool gpu_resident_burst = false;      // Supports zero-CPU multi-step GPU-resident bursts (`spec_decode_batch_*_async`)
    bool dp_ep_gpu_resident = false;      // Supports zero-CPU GPU-resident DP+EP Mega-Graph bursts
    bool piggyback_mixed_batch = false;   // Supports fused prefill + decode in one forward pass
    bool targeted_verify_head = false;    // Supports fast targeted verify + L0 prob pre-trim
    bool graph_enabled = false;           // Uses CUDA/HIP graphs or GPU-resident AQL decode graphs

    /// Round a requested batch ceiling `w` up to the smallest supported bucket in `spec_width_buckets`,
    /// clamped to `[2, max(2, max_spec_block)]`. When `spec_width_buckets` is empty, returns `w` clamped directly.
    int snap_spec_width_bucket(int w) const {
        const int hi = std::max(2, max_spec_block);
        w = std::clamp(w, 2, hi);
        if (spec_width_buckets.empty()) return w;
        for (int b : spec_width_buckets) {
            if (b >= w && b <= hi) return b;
        }
        return std::min(spec_width_buckets.back(), hi);
    }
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
/// Default heuristic for per-request ragged verify width `W_i` (model packages can override
/// `ModelPackage::plan_elastic_spec()` to plug in architecture-specific Pareto knees!).
inline int select_per_request_spec_width(
    int batch_size,
    bool adaptive_enabled,
    int fixed_block_size,
    double req_accept_ema,
    double batch_accept_ema,
    float draft_confidence,
    int max_w_cap = 8) {
    const int cap = std::max(2, max_w_cap);
    if (fixed_block_size >= 2) {
        return std::min(fixed_block_size, (batch_size > 2) ? std::min(8, cap) : cap);
    }
    if (!adaptive_enabled) return std::min(8, cap);

    const double ema = (req_accept_ema > 0.05) ? req_accept_ema : batch_accept_ema;
    // Solo / bs=2: full W=8 trained DFlash block (or conf-trimmed in AQL)
    if (batch_size <= 2) return cap;

    // Low-batch bs=3..4: M=16 (W=4) lands inside 1-launch persistent_layer_m16 + fused moear_qkv_swa (5.6ms vs 9.0ms),
    // beating W=6/8 by +30-44% across code & creative unless rolling acceptance exceeds 5.5!
    if (batch_size <= 4) {
        if (ema >= 6.2) return std::min(8, cap);
        if (ema >= 5.5) return std::min(6, cap);
        return std::min(4, cap);
    }

    // Low-batch bs=5..8: M=32 (W=4) hits 19.5us Fast16 moear_qkv (9.0ms vs 10.7ms), beating W=6/8 unless ema >= 4.8!
    if (batch_size <= 8) {
        if (ema >= 5.6) return std::min(8, cap);
        if (ema >= 4.8) return std::min(6, cap);
        return std::min(4, cap);
    }

    // Medium-batch bs=9..16: M=64 (W=4) hits 89us Verify BF16 M64 + 64us Draft MLP M64 (10.4-11.9ms)!
    if (batch_size <= 16) {
        if (ema >= 6.0) return std::min(8, cap);
        if (ema >= 5.2) return std::min(6, cap);
        if (ema >= 4.5) return std::min(5, cap);
        if (ema > 0.05 && ema < 1.8) return std::min(3, cap);
        return std::min(4, cap);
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
