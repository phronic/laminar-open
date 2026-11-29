// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace laminar {

struct LaminarConfig {
    std::string model_path;
    std::string served_model_name;
    std::string dflash_path;
    std::string audio_tokenizer_path;
    std::string kernel_dir;  // Directory holding built .so & .elf modules (defaults to <exe_dir>/kernels)
    int tp_size = 4;
    std::string arch = "gfx942";
    int max_seq_len = 32768;
    int max_num_seqs = 64;
    int kv_pool_tokens = 65536;
    int kv_page_size = 16;                // Page granularity for shared CPU KV prefix cache
    int64_t cpu_kv_cache_mb = 4096;       // Overlapped pinned host RAM KV prefix cache in MiB (0 = disabled)
    std::string hicache_write_policy = "write_through_selective";  // write_through | write_through_selective | write_back
    int hicache_write_through_threshold = 2;                       // Hit count threshold for selective write-through
    int state_pool_slots = 64;            // GPU state cache slots for hybrid recurrent/linear models
    int64_t cpu_state_cache_mb = 512;     // Overlapped pinned host RAM state cache in MiB (0 = disabled)
    bool swa_ring_pool = true;            // Decouple SWA-128 layers into fixed circular ring buffers
    int swa_ring_stride = 256;            // Slots per active request in SWA circular ring (>= sliding_window + 32)
    std::string kv_cache_dtype = "bf16";  // Target KV cache storage dtype: bf16 (default, fastest short-ctx) | fp8 (E4M3FNUZ, 2x cap / 1M+ KV)
    bool enable_prefix_cache = true;
    int prefill_chunk_size = 16384;
    int prefill_slice_layers = 4;         // Mode 2 layer-slice granularity when decode is active (48 = full chunk)
    int mode2_prefill_chunk_size = 4096;  // Mode 2 bulk prefill chunk size in tokens when decode is active (optimal 3-4L 2-MB slices!)
    bool mode2_concurrent_streams = false;// Legacy unmasked concurrent streams (superseded by auto spatial_partition)
    bool enable_spatial_partition = true; // Auto-profiled HSA CU-Mask spatial concurrent prefill + decode
    int spatial_decode_cus = 0;           // 0 = auto-profiled optimal split; >0 = explicit decode CU count
    bool enable_bulk_phase_gate = true;   // Gate bandwidth-heavy prefill phases during spatial decode
    bool enable_prefill_ar_aid = true;    // AID-aware prefill all-reduce routing
    bool enable_ep4_fp8_combine = true;   // Send FP8 expert outputs during EP4 combine
    bool enable_elastic_spec = true;      // Per-request ragged Elastic-W speculation inside GPU-Resident Mega-Graph
    bool enable_expert_weaving = true;    // Online MoE expert-affinity DP/EP placement & batch weaving
    float dflash_prob_prune_tau = 0.112f; // L0 DFlash cumulative probability pre-trim threshold (0 = disabled)
    bool enable_targeted_verify_i8 = false;   // Opt-in W8A16 Targeted INT8->BF16 verify head (BF16 head + L0 prob pre-trim avoids 17ms outlier fallback cliff!)
    bool enable_piggyback = true;             // Piggyback short/medium prefill chunks onto active decode batches
    int piggyback_max_tokens = 1024;      // Max total prefill tokens piggybacked onto a single batched decode step
    int piggyback_max_decode_seqs = 32;   // Max active decode seqs eligible for piggybacking
    int spec_burst_steps = 4;
    bool enable_dflash = true;
    bool adaptive_spec = true;
    int spec_block_size = 0;  // 0 = auto (adaptive K(B)), or fixed block_size in {3, 4, 5, 6, 8, 16}
    std::string solo_m16_mode = "auto";  // auto | off | direct16 | chained16 | tree16
    bool enable_dp4_ep4 = true;          // Dual-Topology Hot-Switch: TP4 (bs < min_bs) <-> DP4+EP4 (bs >= min_bs)
    int dp4_ep4_min_bs = 65;             // Crossover: TP4 Mega-Graph+AdaptiveK for bs<=64, DP4+EP4 for bs=65..256 (tunable via --dp4-ep4-min-bs)
    bool enable_multimodal = true;
    bool enable_vision = true;
    bool enable_audio = true;
    std::string lam_cache_dir;            // Optional directory for pre-compiled `.lam.r{0..3}` GPU weight cache
    bool lam_o_direct = true;             // Use O_DIRECT when streaming `.lam` files (auto-fallback on tmpfs)
    bool lam_write_on_miss = true;        // Automatically save `.lam` files on cache miss when lam_cache_dir is set
    std::string host = "0.0.0.0";
    int port = 8080;
    int http_threads = 16;
    std::string api_key;

    std::string resolved_model_name() const {
        if (!served_model_name.empty()) return served_model_name;
        namespace fs = std::filesystem;
        fs::path p(model_path);
        if (p.filename().empty()) p = p.parent_path();
        return p.filename().string();
    }

    std::string resolved_dflash_path() const {
        if (!enable_dflash) return "";
        namespace fs = std::filesystem;
        fs::path p = dflash_path.empty() ? (fs::path(model_path) / "dflash") : fs::path(dflash_path);
        return fs::exists(p / "dflash_draft_model.safetensors") ? p.string() : "";
    }

    std::string resolved_audio_tokenizer_path() const {
        if (!enable_multimodal || !enable_audio) return "";
        namespace fs = std::filesystem;
        fs::path p = audio_tokenizer_path.empty()
                         ? (fs::path(model_path) / "audio_tokenizer")
                         : fs::path(audio_tokenizer_path);
        return fs::exists(p / "model.safetensors") ? p.string() : "";
    }
};

}  // namespace laminar
