// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>
namespace laminar {

struct LaminarConfig {
    std::string model_path;               // Local model directory OR HuggingFace repo ID (`org/repo[@rev]`, `hf://org/repo`)
    std::string served_model_name;
    std::string revision;                 // Optional HuggingFace revision (branch/tag/commit SHA; default "main")
    std::string hf_cache_dir;             // Optional HuggingFace Hub cache dir (default: $HF_HUB_CACHE / $HF_HOME/hub / ~/.cache/huggingface/hub)
    bool hf_offline = false;              // Force offline HF Hub cache lookup only (also honors HF_HUB_OFFLINE=1)
    int hf_download_concurrency = 8;      // Parallel curl workers for HF Hub snapshot downloads
    std::string draft_model_path;         // Optional speculative draft model directory OR HuggingFace repo ID
    std::string kernel_dir;               // Directory holding built .so & .elf modules (defaults to <exe_dir>/kernels)
    std::string model_plugin_dir;         // Directory scanned for `liblaminar_model_*.so` plugins (defaults to <exe_dir>/models)
    std::vector<std::string> model_plugins; // Optional explicit paths to model package plugin `.so` files
    std::string reasoning_parser;         // Empty = model package default; "none" = disabled; else registered parser name
    std::string tool_call_parser;         // Empty = model package default; "none" = disabled; else registered parser name
    int tp_size = 4;
    int dp_size = 1;
    std::string arch = "gfx942";
    int max_seq_len = 131072;
    int max_num_seqs = 64;
    int kv_pool_tokens = 0;               // 0 = auto-size from free VRAM (overrideable via --kv-pool-tokens)
    int kv_page_size = 16;                // Page granularity for shared CPU KV prefix cache
    int64_t cpu_kv_cache_mb = -1;         // Overlapped pinned host RAM KV prefix cache in MiB (-1 = auto 80% available RAM, 0 = disabled)
    double cpu_cache_ram_fraction = 0.80; // Fraction of container/host available RAM used when auto-sizing CPU KV + State caches
    std::string hicache_write_policy = "write_through_selective";  // write_through | write_through_selective | write_back
    int hicache_write_through_threshold = 2;                       // Hit count threshold for selective write-through
    int state_pool_slots = 64;            // GPU state cache slots for hybrid recurrent/linear/SWA models
    int64_t cpu_state_cache_mb = -1;      // Overlapped pinned host RAM state cache in MiB (-1 = auto from RAM budget, 0 = disabled)
    bool swa_ring_pool = true;            // Decouple sliding-window layers into fixed circular ring buffers
    int swa_ring_stride = 256;            // Slots per active request in SWA circular ring (>= sliding_window + 32)
    std::string kv_cache_dtype = "bf16";  // Target KV cache storage dtype: bf16 | fp8
    bool enable_prefix_cache = true;
    int prefill_chunk_size = 16384;
    int prefill_slice_layers = 4;         // Mode 2 layer-slice granularity when decode is active
    int mode2_prefill_chunk_size = 4096;  // Mode 2 bulk prefill chunk size in tokens when decode is active
    bool mode2_concurrent_streams = false;// Legacy unmasked concurrent streams (superseded by auto spatial_partition)
    bool enable_spatial_partition = true; // Auto-profiled HSA CU-Mask spatial concurrent prefill + decode
    int spatial_decode_cus = 0;           // 0 = auto-profiled optimal split; >0 = explicit decode CU count
    bool enable_bulk_phase_gate = true;   // Gate bandwidth-heavy prefill phases during spatial decode
    bool enable_prefill_ar_aid = true;    // AID-aware prefill all-reduce routing
    bool enable_ep4_fp8_combine = true;   // Send FP8 expert outputs during EP combine
    bool enable_elastic_spec = true;      // Per-request ragged Elastic-W speculation inside GPU-Resident Mega-Graph
    bool enable_expert_weaving = true;    // Online MoE expert-affinity DP/EP placement & batch weaving
    bool enable_piggyback = true;         // Piggyback short/medium prefill chunks onto active decode batches
    int piggyback_max_tokens = 1024;      // Max total prefill tokens piggybacked onto a single batched decode step
    int piggyback_max_decode_seqs = 32;   // Max active decode seqs eligible for piggybacking
    int spec_burst_steps = 4;
    float spec_accept_margin = 0.0f;      // Logit margin for tree-aware near-tie spec verify (0 = bit-exact greedy)
    int moe_active_topk = 0;              // 0 = full model topk; 1..5 = keep top-N routed experts (renormalized)
    int moe_prune_threshold = 100;        // 1..99 = keep tail experts >= pct% of top-1 router score; 100 = hard cap at moe_active_topk
    bool enable_speculative = true;       // Enable model package's native speculative decoder (if present)
    bool adaptive_spec = true;            // Dynamically adapt speculative block size K(B)
    int spec_block_size = 0;              // 0 = auto adaptive, or explicit fixed verify width W
    bool enable_dp4_ep4 = true;           // Dual-Topology Hot-Switch: TP <-> DP+EP (applies to 4-GPU & 8-GPU)
    int dp4_ep4_min_bs = 65;              // Batch-size threshold to hot-switch from TP to DP+EP
    bool enable_multimodal = true;
    bool enable_vision = true;
    bool enable_audio = true;
    std::string lam_cache_dir;            // Optional directory for pre-compiled `.lam.r{rank}` GPU weight cache
    bool lam_o_direct = true;             // Use O_DIRECT when streaming `.lam` files (auto-fallback on tmpfs)
    bool lam_write_on_miss = true;        // Automatically save `.lam` files on cache miss when lam_cache_dir is set
    std::string host = "0.0.0.0";
    int port = 8080;
    int http_threads = 16;                // Multi-threaded epoll async reactor count (default 16; multiplexes thousands of conns)
    int max_waiting_requests = 1024;      // Queue backpressure limit (0 = unlimited; excess -> HTTP 503 + Retry-After)
    int default_request_timeout_ms = 0;   // Default per-request deadline in ms (0 = unlimited)
    std::string api_key;
    double log_stats_interval_s = 10.0;   // Periodic Laminar engine telemetry log interval in seconds (<= 0 disables)
    /// Free-form key/value options consumed by individual model packages (e.g. `--model-opt key=value`
    /// or model-specific CLI flags forwarded into `model_options`). Keeps core `LaminarConfig` free of
    /// architecture-specific fields as new models are added.
    std::unordered_map<std::string, std::string> model_options;

    std::string model_opt(const std::string& key, const std::string& fallback = "") const {
        auto it = model_options.find(key);
        return (it != model_options.end()) ? it->second : fallback;
    }

    bool model_opt_bool(const std::string& key, bool fallback) const {
        auto it = model_options.find(key);
        if (it == model_options.end()) return fallback;
        const std::string& v = it->second;
        if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
        if (v == "0" || v == "false" || v == "off" || v == "no") return false;
        return fallback;
    }

    float model_opt_float(const std::string& key, float fallback) const {
        auto it = model_options.find(key);
        if (it == model_options.end()) return fallback;
        try { return std::stof(it->second); } catch (...) { return fallback; }
    }

    std::string resolved_model_name() const {
        if (!served_model_name.empty()) return served_model_name;
        // Preserve `org/repo` verbatim when launched from a HuggingFace repo ID
        if (model_path.rfind("hf://", 0) == 0) {
            std::string s = model_path.substr(5);
            size_t at = s.find('@');
            return (at == std::string::npos) ? s : s.substr(0, at);
        }
        namespace fs = std::filesystem;
        fs::path p(model_path);
        if (p.filename().empty()) p = p.parent_path();
        return p.filename().string();
    }
};

}  // namespace laminar
