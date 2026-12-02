// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/mimo_v2/mimo_model.hpp"

#include "laminar/core/sampler.hpp"
#include "laminar/runtime/gpu_ops.hpp"
#include "laminar/runtime/safetensors.hpp"

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <atomic>
#include <mutex>
#include <thread>

namespace laminar::mimo {

namespace {

constexpr int H_DIM = 4096;
constexpr int NUM_LAYERS = 48;
constexpr int NUM_EXPERTS = 256;
constexpr int TOPK = 8;
constexpr int MOE_INTER_EP4 = 2048;
constexpr int HEAD_DIM = 192;
constexpr int V_HEAD_DIM = 128;
constexpr int NQ_DP4 = 64;
constexpr int NKV_FULL_DP4 = 4;
constexpr int NKV_SWA_DP4 = 8;
constexpr int DP4_MAX_LOCAL_B = 64;     // Per data-parallel rank
constexpr int DP4_MAX_LOCAL_M = 512;    // 64 x 8 = 512 local tokens/GPU
constexpr float EPS = 1e-6f;
constexpr float DFLASH_V_SCALE = 0.612f;
constexpr float SM_SCALE_TARGET = 0.07216878364870322f;  // 1 / sqrt(192)
constexpr float SM_SCALE_DFLASH = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr int64_t MASK_TOKEN_ID = 151675;
constexpr int MAX_BS_X_SPLITS = 608;
constexpr int MAX_PREFILL_CHUNK = 16384;
constexpr int MAX_MOE_V17_ROWS = 8192;
int aux_slot_for_layer(int lid) {
    switch (lid) {
        case 0: return 0;
        case 11: return 1;
        case 23: return 2;
        case 35: return 3;
        case 47: return 4;
        default: return -1;
    }
}

template <typename T>
T* g_alloc(size_t count, std::vector<void*>& pool, bool zero = false, hipStream_t stream = nullptr) {
    T* p = nullptr;
    size_t bytes = std::max<size_t>(1, count) * sizeof(T);
    hipError_t err = hipMalloc(&p, bytes);
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("hipMalloc failed (") + std::to_string(bytes) + "B): " + hipGetErrorString(err));
    }
    if (zero) (void)hipMemsetAsync(p, 0, bytes, stream);
    pool.push_back(p);
    return p;
}

std::string render_value(const Json& val) {
    return val.is_string() ? val.as_string() : val.dump();
}

std::string render_content(const Json& content) {
    if (content.is_string()) return content.as_string();
    if (!content.is_array()) return "";
    std::string out;
    for (const auto& part : content.as_array()) {
        if (!part.is_object()) {
            out += render_value(part);
            continue;
        }
        std::string pt = part.at("type").as_string();
        if (pt == "image" || part.contains("image") || part.contains("image_url")) {
            out += "<|vision_start|><|image_pad|><|vision_end|>";
        } else if (pt == "audio" || pt == "input_audio" || part.contains("audio") || part.contains("audio_url") || part.contains("input_audio")) {
            out += "<|mimo_audio_start|><|audio_pad|><|mimo_audio_end|>";
        } else if (pt == "video" || part.contains("video") || part.contains("video_url")) {
            out += "<|vision_start|><|video_pad|><|vision_end|>";
        } else if (part.contains("text")) {
            out += part.at("text").as_string();
        }
    }
    return out;
}

std::string render_tools(const Json& tools) {
    std::string out = "You are provided with the following tools:\n\n<tools>";
    for (const auto& t : tools.as_array()) {
        out.push_back('\n');
        out += t.dump();
    }
    out += "\n</tools>";
    return out;
}

std::string render_tool_calls(const Json& tcs) {
    std::string out;
    for (const auto& tc_raw : tcs.as_array()) {
        const Json& tc = tc_raw.contains("function") ? tc_raw.at("function")
                         : (tc_raw.contains("custom") ? tc_raw.at("custom") : tc_raw);
        out += "<tool_call><function=" + tc.at("name").as_string() + ">";
        if (tc.contains("input") && tc.at("input").is_string()) {
            out += tc.at("input").as_string();
        } else if (tc.contains("arguments")) {
            const Json& args = tc.at("arguments");
            if (args.is_string()) {
                // If OpenAI client sent arguments as JSON string, decode into <parameter=K>V</parameter>
                bool parsed_ok = false;
                try {
                    Json parsed = Json::parse(args.as_string());
                    if (parsed.is_object()) {
                        for (const auto& [k, v] : parsed.as_object()) {
                            out += "<parameter=" + k + ">" + render_value(v) + "</parameter>";
                        }
                        parsed_ok = true;
                    }
                } catch (...) {
                }
                if (!parsed_ok) out += args.as_string();
            } else if (args.is_object()) {
                for (const auto& [k, v] : args.as_object()) {
                    out += "<parameter=" + k + ">" + render_value(v) + "</parameter>";
                }
            }
        }
        out += "</function></tool_call>";
    }
    return out;
}

}  // namespace

std::string render_mimo_chat_template(
    const Json& messages, const Json& tools, bool enable_thinking, bool add_generation_prompt) {
    std::string out;
    if (tools.is_array() && !tools.empty()) {
        out += "<|im_start|>system\n" + render_tools(tools) + "<|im_end|>";
    }
    if (messages.is_array()) {
        for (const auto& msg : messages.as_array()) {
            std::string role = msg.at("role").as_string();
            if (role == "assistant") {
                std::string content = render_content(msg.at("content"));
                std::string reasoning = msg.at("reasoning_content").is_string()
                                            ? msg.at("reasoning_content").as_string()
                                            : "";
                out += "<|im_start|>assistant\n<think>" + reasoning + "</think>" + content;
                if (msg.at("tool_calls").is_array() && !msg.at("tool_calls").empty()) {
                    out += render_tool_calls(msg.at("tool_calls"));
                }
                out += "<|im_end|>";
            } else {
                std::string body = render_content(msg.at("content"));
                out += "<|im_start|>" + role + "\n" + body;
                if (msg.at("tools").is_array() && !msg.at("tools").empty()) {
                    if (!body.empty()) out += "\n\n";
                    out += render_tools(msg.at("tools"));
                }
                out += "<|im_end|>";
            }
        }
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (!enable_thinking) out += "<think></think>";
    }
    return out;
}

int select_adaptive_block_size(
    int batch_size,
    bool adaptive_enabled,
    int fixed_block_size,
    double avg_accept_ema,
    bool is_solo_aql,
    const std::string& solo_m16_mode) {
    if (fixed_block_size == 3 || fixed_block_size == 4 || fixed_block_size == 5 ||
        fixed_block_size == 6 || fixed_block_size == 8 || fixed_block_size == 16) {
        if (fixed_block_size == 16 && batch_size > 2) return 8;
        return fixed_block_size;
    }
    if (!adaptive_enabled) return 8;

    // Solo / ultra-low batch (bs=1..2):
    // Live MI325X sweep shows trained block_size=8 is the fastest default (~790-906 tok/s @ ~4.0ms/step
    // vs direct16 ~625 tok/s and chained16 ~620 tok/s because DFlash is trained for block_size=8 with
    // loss_decay_gamma=7.0). Explicit --solo-m16-mode direct16|chained16 or --spec-block-size 16 still
    // engages the full M=16 AQL + HIP-graph path!
    if (batch_size <= 1) {
        if (solo_m16_mode == "direct16" || solo_m16_mode == "chained16" || solo_m16_mode == "tree16") {
            return 16;
        }
        (void)is_solo_aql;
        return 8;
    }
    if (batch_size <= 2) {
        return 8;
    }
    // Low-batch bs=3..4: W=4 (M=16) hits 1-launch persistent_layer_m16 + fused moear_qkv_swa (5.6ms -> +30-44% tok/s!).
    if (batch_size <= 4) {
        if (avg_accept_ema >= 6.2) return 8;
        if (avg_accept_ema >= 5.5) return 6;
        return 4;
    }
    // Low-batch bs=5..8: W=4 (M=32) hits 19.5us Fast16 moear_qkv (9.0ms -> beats W=6/8 on both code & creative!).
    if (batch_size <= 8) {
        if (avg_accept_ema >= 5.6) return 8;
        if (avg_accept_ema >= 4.8) return 6;
        return 4;
    }
    // Medium-batch bs=9..16: W=4 (M=64) hits 89us Verify BF16 M64 + 64us Draft MLP M64 (10.4-11.9ms!).
    if (batch_size <= 16) {
        if (avg_accept_ema >= 5.2) return 6;
        if (avg_accept_ema >= 4.5) return 5;
        if (avg_accept_ema > 0.05 && avg_accept_ema < 1.8) return 3;
        return 4;
    }
    // High-batch bs=17..32:
    // Live MI325X Pareto sweep: block_size=4 delivers 5403 unif / 5010 div E2E (+10-12% over W=8)
    // and 6277/5953 steady (+12% over W=8); shrink to 3 if EMA <= 2.3, promote to 5 if EMA >= 3.6.
    if (batch_size <= 32) {
        if (avg_accept_ema >= 3.6) return 5;
        if (avg_accept_ema > 0.1 && avg_accept_ema <= 2.3) return 3;
        return 4;
    }
    // Ultra-high-batch bs=33..64:
    // Live MI325X Pareto sweep:
    //   W=3: 7992 unif / 7503 div E2E, 9306/8805 steady (16.1ms/step!) — +27.9% over W=8!
    //   W=4: 7654 unif / 7487 div E2E, 9178/9072 steady (18.5ms/step!), 8389 stoch steady (+21% over W=8!)
    // Use W=4 as sweet spot when EMA >= 2.75 (wins diverse steady + stochastic steady!) and W=3 when EMA < 2.75!
    // Promote to W=5 only on ultra-high-acceptance streams (EMA >= 3.7).
    if (avg_accept_ema >= 3.7) return 5;
    if (avg_accept_ema >= 2.75) return 4;
    return 3;
}

std::vector<int32_t> walk_greedy_spec_chain(
    const int32_t* pred_ids,
    const int32_t* draft_cands,
    int block_size,
    bool has_draft) {
    std::vector<int32_t> acc;
    if (!pred_ids || block_size <= 0) return acc;
    acc.reserve(static_cast<size_t>(block_size));
    const int K = block_size - 1;
    for (int j = 0; j < K; ++j) {
        int32_t pred = pred_ids[j];
        acc.push_back(pred);
        if (!has_draft || !draft_cands || pred != draft_cands[j]) {
            return acc;
        }
    }
    // All K draft tokens matched -> append bonus token at position K!
    acc.push_back(pred_ids[K]);
    return acc;
}

MiMoV2ModelPackage::MiMoV2ModelPackage(const LaminarConfig& cfg, const Json& hf_config)
    : cfg_(cfg), hf_cfg_(hf_config) {
    namespace fs = std::filesystem;
    vocab_size_ = static_cast<int>(hf_cfg_.at("vocab_size").as_int(152576));
    sliding_window_ = static_cast<int>(hf_cfg_.at("sliding_window").as_int(128));
    v_scale_ = static_cast<float>(hf_cfg_.at("attention_value_scale").as_double(0.707));
    image_token_id_ = static_cast<int32_t>(hf_cfg_.at("image_token_id").as_int(151655));
    video_token_id_ = static_cast<int32_t>(hf_cfg_.at("video_token_id").as_int(151656));
    audio_token_id_ = static_cast<int32_t>(hf_cfg_.at("audio_token_id").as_int(151669));

    kv_fp8_ = (cfg_.kv_cache_dtype != "bf16" && cfg_.kv_cache_dtype != "BF16");
    swa_ring_pool_ = cfg_.swa_ring_pool;
    swa_ring_stride_ = std::max(cfg_.swa_ring_stride, sliding_window_ + 32);
    swa_ring_num_rings_ = std::max(cfg_.state_pool_slots, cfg_.max_num_seqs * 2);
    swa_total_slots_ = swa_ring_pool_ ? (1 + swa_ring_num_rings_ * swa_ring_stride_) : cfg_.kv_pool_tokens;
    const auto& hp = hf_cfg_.at("hybrid_layer_pattern").as_array();
    hybrid_pattern_.resize(NUM_LAYERS, 0);
    int fi = 0, si = 0;
    for (int i = 0; i < NUM_LAYERS; ++i) {
        int v = (static_cast<size_t>(i) < hp.size()) ? static_cast<int>(hp[i].as_int()) : 0;
        hybrid_pattern_[i] = v;
        if (v == 1) swa_layer_map_[i] = si++;
        else full_layer_map_[i] = fi++;
    }

    // Load tokenizer.json immediately (CPU-only, ~0.4s)
    fs::path tok_path = fs::path(cfg_.model_path) / "tokenizer.json";
    if (fs::exists(tok_path)) {
        tokenizer_.load_from_file(tok_path.string());
    }

    // EOS token IDs from generation_config.json
    eos_ids_.insert(151645);  // <|im_end|>
    eos_ids_.insert(151643);  // <|endoftext|>
    fs::path gen_path = fs::path(cfg_.model_path) / "generation_config.json";
    if (fs::exists(gen_path)) {
        Json gc = Json::parse_file(gen_path.string());
        const Json& e = gc.at("eos_token_id");
        if (e.is_int()) eos_ids_.insert(static_cast<int32_t>(e.as_int()));
        else if (e.is_array()) {
            for (const auto& x : e.as_array()) eos_ids_.insert(static_cast<int32_t>(x.as_int()));
        }
    }

    // Processor configs
    const Json& pc = hf_cfg_.at("processor_config");
    if (pc.is_object()) {
        vis_cfg_.patch_size = static_cast<int>(pc.at("patch_size").as_int(16));
        vis_cfg_.merge_size = static_cast<int>(pc.at("merge_size").as_int(2));
        vis_cfg_.temporal_patch_size = static_cast<int>(pc.at("temporal_patch_size").as_int(2));
        vis_cfg_.min_pixels = static_cast<int>(pc.at("image_min_pixels").as_int(8192));
        vis_cfg_.max_pixels = static_cast<int>(std::min<int64_t>(pc.at("image_max_pixels").as_int(2097152), 2097152));
        vid_cfg_ = vis_cfg_;
        vid_cfg_.min_pixels = static_cast<int>(pc.at("video_min_pixels").as_int(8192));
        vid_cfg_.max_pixels = static_cast<int>(std::min<int64_t>(pc.at("video_max_pixels").as_int(524288), 524288));

        aud_cfg_.sample_rate = static_cast<int>(pc.at("audio_sampling_rate").as_int(24000));
        aud_cfg_.n_fft = static_cast<int>(pc.at("audio_nfft").as_int(960));
        aud_cfg_.hop_length = static_cast<int>(pc.at("audio_hop_length").as_int(240));
        aud_cfg_.win_length = static_cast<int>(pc.at("audio_window_size").as_int(960));
        aud_cfg_.n_mels = static_cast<int>(pc.at("audio_n_mels").as_int(128));
        aud_cfg_.kernel_size = static_cast<int>(pc.at("audio_kernel_size").as_int(3));
        aud_cfg_.stride_size = static_cast<int>(pc.at("audio_stride_size").as_int(2));
        aud_cfg_.avg_pooler = static_cast<int>(pc.at("audio_avg_pooler").as_int(2));
        aud_cfg_.group_size = static_cast<int>(pc.at("audio_group_size").as_int(4));
    }

    solo_m16_mode_ = cfg_.model_opt("solo_m16_mode", "auto");
    dflash_prob_prune_tau_ = cfg_.model_opt_float("dflash_prune_tau", 0.112f);
    enable_targeted_verify_i8_ = cfg_.model_opt_bool("targeted_verify_i8", false);
}

std::string MiMoV2ModelPackage::resolved_dflash_path() const {
    if (!cfg_.enable_speculative) return "";
    namespace fs = std::filesystem;
    fs::path p = cfg_.draft_model_path.empty() ? (fs::path(cfg_.model_path) / "dflash") : fs::path(cfg_.draft_model_path);
    return fs::exists(p / "dflash_draft_model.safetensors") ? p.string() : "";
}

std::string MiMoV2ModelPackage::resolved_audio_tokenizer_path() const {
    if (!cfg_.enable_multimodal || !cfg_.enable_audio) return "";
    namespace fs = std::filesystem;
    std::string override_dir = cfg_.model_opt("audio_tokenizer_path");
    fs::path p = override_dir.empty() ? (fs::path(cfg_.model_path) / "audio_tokenizer") : fs::path(override_dir);
    return fs::exists(p / "model.safetensors") ? p.string() : "";
}
namespace {

/// Furnace-modeled multi-GPU HIP L2TransferEngine + Contiguous `layer_first` Pinned Host KV Pool
/// Supports BOTH BF16 (2 B/elem) and FP8 E4M3FNUZ (1 B/elem) KV, AND decoupled SWA ring mode
/// (when `swa_ring_decoupled == true`, SWA layers live in fixed circular rings managed by
/// `MiMoSwaRingStateBackend` so KV L2 only transfers the 9 Full-Attn + 5 DFlash layers!).
class MiMoKVTransferBackend final : public KVTransferBackend {
public:
    static constexpr int RING_SLOTS = 3;

    struct RankSlabs {
        void* k_full[9]{};
        void* v_full[9]{};
        void* k_swa[39]{};
        void* v_swa[39]{};
        uint16_t* df_k[5]{};
        uint16_t* df_v[5]{};
    };

    MiMoKVTransferBackend(const RankSlabs ranks[],
                          const hipStream_t compute_streams[],
                          const std::vector<int>& hybrid_pattern,
                          const int full_layer_map[48],
                          const int swa_layer_map[48],
                          bool has_dflash,
                          bool kv_fp8,
                          bool swa_ring_decoupled,
                          int tp_size, int nkv_swa_tp, int nkv_df_tp)
        : tp_size_(tp_size), full_rep_(tp_size / NKV_FULL_DP4),
          hybrid_pattern_(hybrid_pattern),
          has_dflash_(has_dflash),
          kv_fp8_(kv_fp8),
          swa_ring_decoupled_(swa_ring_decoupled),
          df_slot_bytes_(static_cast<size_t>(nkv_df_tp) * 128 * sizeof(uint16_t)) {
        const size_t elem_b = kv_fp8_ ? 1ULL : 2ULL;
        full_k_slot_bytes_ = HEAD_DIM * elem_b;
        full_v_slot_bytes_ = V_HEAD_DIM * elem_b;
        swa_k_slot_bytes_ = static_cast<size_t>(nkv_swa_tp) * HEAD_DIM * elem_b;
        swa_v_slot_bytes_ = static_cast<size_t>(nkv_swa_tp) * V_HEAD_DIM * elem_b;
        std::memcpy(full_layer_map_, full_layer_map, sizeof(full_layer_map_));
        std::memcpy(swa_layer_map_, swa_layer_map, sizeof(swa_layer_map_));
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r] = ranks[r];
            compute_streams_[r] = compute_streams[r];
            (void)hipSetDevice(r);
            (void)hipStreamCreateWithFlags(&d2h_streams_[r], hipStreamNonBlocking);
            (void)hipStreamCreateWithFlags(&h2d_streams_[r], hipStreamNonBlocking);
            (void)hipEventCreateWithFlags(&d2h_start_ev_[r], hipEventDisableTiming);
            (void)hipEventCreateWithFlags(&h2d_start_ev_[r], hipEventDisableTiming);
            for (int c = 0; c < RING_SLOTS; ++c) {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    (void)hipEventCreateWithFlags(&layer_h2d_ev_[c][r][l], hipEventDisableTiming);
                }
                (void)hipEventCreateWithFlags(&h2d_done_ev_[c][r], hipEventDisableTiming);
            }
        }
        (void)hipSetDevice(0);
    }

    ~MiMoKVTransferBackend() override {
        destroy_host_pool();
        for (auto& [_, evs] : d2h_ack_events_) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (evs[r]) (void)hipEventDestroy(evs[r]);
            }
        }
        d2h_ack_events_.clear();
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            for (int c = 0; c < RING_SLOTS; ++c) {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (layer_h2d_ev_[c][r][l]) (void)hipEventDestroy(layer_h2d_ev_[c][r][l]);
                }
                if (h2d_done_ev_[c][r]) (void)hipEventDestroy(h2d_done_ev_[c][r]);
            }
            if (d2h_start_ev_[r]) (void)hipEventDestroy(d2h_start_ev_[r]);
            if (h2d_start_ev_[r]) (void)hipEventDestroy(h2d_start_ev_[r]);
            if (d2h_streams_[r]) (void)hipStreamDestroy(d2h_streams_[r]);
            if (h2d_streams_[r]) (void)hipStreamDestroy(h2d_streams_[r]);
        }
        (void)hipSetDevice(0);
    }

    void* alloc_pinned(size_t bytes) override {
        if (bytes == 0) return nullptr;
        void* ptr = nullptr;
        (void)hipSetDevice(0);
        if (hipHostMalloc(&ptr, bytes, hipHostMallocDefault) == hipSuccess && ptr) return ptr;
        return KVTransferBackend::alloc_pinned(bytes);
    }

    void free_pinned(void* ptr) override {
        if (!ptr) return;
        if (hipHostFree(ptr) != hipSuccess) KVTransferBackend::free_pinned(ptr);
    }

    bool init_host_pool(int total_host_slots, size_t bytes_per_slot) override {
        destroy_host_pool();
        if (total_host_slots <= 0) return false;
        const size_t total_bytes = static_cast<size_t>(total_host_slots) * bytes_per_slot;
        host_slab_ = static_cast<uint8_t*>(alloc_pinned(total_bytes));
        if (!host_slab_) return false;
        host_cap_slots_ = total_host_slots;
        // Partition into `layer_first` contiguous slabs per [rank][layer] so every layer's
        // slot `h` sits at `slab + h * slot_bytes` -> contiguous host/device runs coalesce 1-to-1!
        size_t off = 0;
        const size_t cap = static_cast<size_t>(host_cap_slots_);
        for (int r = 0; r < tp_size_; ++r) {
            // TP8 ranks 2h and 2h+1 share full-attention head h on the host.
            if (r % full_rep_ == 0) {
                const int h = r / full_rep_;
                for (int l = 0; l < 9; ++l) {
                    h_k_full_[h][l] = host_slab_ + off; off += cap * full_k_slot_bytes_;
                    h_v_full_[h][l] = host_slab_ + off; off += cap * full_v_slot_bytes_;
                }
            }
            if (!swa_ring_decoupled_) {
                for (int l = 0; l < 39; ++l) {
                    h_k_swa_[r][l] = host_slab_ + off; off += cap * swa_k_slot_bytes_;
                    h_v_swa_[r][l] = host_slab_ + off; off += cap * swa_v_slot_bytes_;
                }
            }
            if (has_dflash_) {
                for (int l = 0; l < 5; ++l) {
                    h_df_k_[r][l] = host_slab_ + off; off += cap * df_slot_bytes_;
                    h_df_v_[r][l] = host_slab_ + off; off += cap * df_slot_bytes_;
                }
            }
        }
        return true;
    }

    void destroy_host_pool() override {
        if (host_slab_) {
            free_pinned(host_slab_);
            host_slab_ = nullptr;
        }
        host_cap_slots_ = 0;
    }

    uint64_t submit_d2h_async(const int32_t* gpu_slots, const int32_t* host_slots, int count) override {
        if (!host_slab_ || !gpu_slots || !host_slots || count <= 0) return 0;
        auto runs = coalesce_pairs(gpu_slots, host_slots, count);

        std::array<hipEvent_t, rt::GpuRuntime::kMaxGpus> done_evs{};
        std::lock_guard<std::mutex> lk(mu_);
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = d2h_streams_[r];
            if (compute_streams_[r]) {
                (void)hipEventRecord(d2h_start_ev_[r], compute_streams_[r]);
                (void)hipStreamWaitEvent(st, d2h_start_ev_[r], 0);
            }
            auto d2h_slab = [&](uint8_t* h_slab, void* g_slab, size_t sb) {
                uint8_t* g_u8 = reinterpret_cast<uint8_t*>(g_slab);
                for (const auto& run : runs) {
                    (void)hipMemcpyAsync(
                        h_slab + static_cast<size_t>(run.b_start) * sb,
                        g_u8 + static_cast<size_t>(run.a_start) * sb,
                        static_cast<size_t>(run.len) * sb,
                        hipMemcpyDeviceToHost, st);
                }
            };
            if (r % full_rep_ == 0) {
                const int h = r / full_rep_;
                for (int l = 0; l < 9; ++l) {
                    d2h_slab(h_k_full_[h][l], ranks_[r].k_full[l], full_k_slot_bytes_);
                    d2h_slab(h_v_full_[h][l], ranks_[r].v_full[l], full_v_slot_bytes_);
                }
            }
            if (!swa_ring_decoupled_) {
                for (int l = 0; l < 39; ++l) {
                    d2h_slab(h_k_swa_[r][l], ranks_[r].k_swa[l], swa_k_slot_bytes_);
                    d2h_slab(h_v_swa_[r][l], ranks_[r].v_swa[l], swa_v_slot_bytes_);
                }
            }
            if (has_dflash_) {
                for (int l = 0; l < 5; ++l) {
                    d2h_slab(h_df_k_[r][l], ranks_[r].df_k[l], df_slot_bytes_);
                    d2h_slab(h_df_v_[r][l], ranks_[r].df_v[l], df_slot_bytes_);
                }
            }
            (void)hipEventCreateWithFlags(&done_evs[r], hipEventDisableTiming);
            (void)hipEventRecord(done_evs[r], st);
        }
        (void)hipSetDevice(0);
        uint64_t ack_id = next_ack_.fetch_add(1, std::memory_order_relaxed) + 1;
        d2h_ack_events_.emplace(ack_id, done_evs);
        return ack_id;
    }

    bool poll_d2h_done(uint64_t ack_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = d2h_ack_events_.find(ack_id);
        if (it == d2h_ack_events_.end()) return true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (hipEventQuery(it->second[r]) == hipErrorNotReady) { (void)hipGetLastError(); return false; }
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventDestroy(it->second[r]);
        }
        (void)hipSetDevice(0);
        d2h_ack_events_.erase(it);
        return true;
    }

    void sync_d2h(uint64_t ack_id) override {
        std::array<hipEvent_t, rt::GpuRuntime::kMaxGpus> evs{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = d2h_ack_events_.find(ack_id);
            if (it == d2h_ack_events_.end()) return;
            evs = it->second;
            d2h_ack_events_.erase(it);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventSynchronize(evs[r]);
            (void)hipEventDestroy(evs[r]);
        }
        (void)hipSetDevice(0);
    }

    LayerTransferHandle submit_h2d_layerwise_async(
        const int32_t* host_slots, const int32_t* gpu_slots, int count) override {
        LayerTransferHandle handle;
        if (!host_slab_ || !host_slots || !gpu_slots || count <= 0) return handle;
        auto runs = coalesce_pairs(host_slots, gpu_slots, count);

        std::lock_guard<std::mutex> lk(mu_);
        int cid = (producer_slot_ + 1) % RING_SLOTS;
        // Ensure ring slot's prior H2D finished before reusing its per-layer events (Furnace LayerDoneCounter invariant)
        if (slot_in_use_[cid]) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipEventSynchronize(h2d_done_ev_[cid][r]);
            }
        }
        producer_slot_ = cid;
        slot_in_use_[cid] = true;

        for (int r = 0; r < tp_size_; ++r) {
            const int full_head = r / full_rep_;
            (void)hipSetDevice(r);
            hipStream_t st = h2d_streams_[r];
            // Fence against compute stream so reclaimed GPU KV slots are never overwritten while still in use!
            if (compute_streams_[r]) {
                (void)hipEventRecord(h2d_start_ev_[r], compute_streams_[r]);
                (void)hipStreamWaitEvent(st, h2d_start_ev_[r], 0);
            }
            auto h2d_slab = [&](void* g_slab, uint8_t* h_slab, size_t sb) {
                uint8_t* g_u8 = reinterpret_cast<uint8_t*>(g_slab);
                for (const auto& run : runs) {
                    (void)hipMemcpyAsync(
                        g_u8 + static_cast<size_t>(run.b_start) * sb,
                        h_slab + static_cast<size_t>(run.a_start) * sb,
                        static_cast<size_t>(run.len) * sb,
                        hipMemcpyHostToDevice, st);
                }
            };
            // Submit layer-by-layer 0..47 and record per-layer completion event right after each layer!
            for (int lid = 0; lid < NUM_LAYERS; ++lid) {
                bool is_swa = (hybrid_pattern_[lid] == 1);
                if (is_swa) {
                    if (!swa_ring_decoupled_) {
                        int si = swa_layer_map_[lid];
                        h2d_slab(ranks_[r].k_swa[si], h_k_swa_[r][si], swa_k_slot_bytes_);
                        h2d_slab(ranks_[r].v_swa[si], h_v_swa_[r][si], swa_v_slot_bytes_);
                    }
                } else {
                    int fi = full_layer_map_[lid];
                    h2d_slab(ranks_[r].k_full[fi], h_k_full_[full_head][fi], full_k_slot_bytes_);
                    h2d_slab(ranks_[r].v_full[fi], h_v_full_[full_head][fi], full_v_slot_bytes_);
                }
                (void)hipEventRecord(layer_h2d_ev_[cid][r][lid], st);
            }
            if (has_dflash_) {
                for (int l = 0; l < 5; ++l) {
                    h2d_slab(ranks_[r].df_k[l], h_df_k_[r][l], df_slot_bytes_);
                    h2d_slab(ranks_[r].df_v[l], h_df_v_[r][l], df_slot_bytes_);
                }
            }
            (void)hipEventRecord(h2d_done_ev_[cid][r], st);
        }
        uint64_t fid = next_ack_.fetch_add(1, std::memory_order_relaxed) + 1;
        slot_fence_[cid] = fid;
        handle.consumer_id = cid;
        handle.fence_id = fid;
        return handle;
    }

    void wait_layer_h2d_on_compute(const LayerTransferHandle& handle, int layer_id) override {
        if (handle.consumer_id < 0 || handle.consumer_id >= RING_SLOTS ||
            layer_id < 0 || layer_id >= NUM_LAYERS) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_fence_[handle.consumer_id] != handle.fence_id) return;
        for (int r = 0; r < tp_size_; ++r) {
            if (!compute_streams_[r]) continue;
            (void)hipSetDevice(r);
            // Zero host stall: GPU compute stream waits ONLY for layer `layer_id` DMA event!
            (void)hipStreamWaitEvent(compute_streams_[r], layer_h2d_ev_[handle.consumer_id][r][layer_id], 0);
        }
    }

    bool poll_h2d_done(const LayerTransferHandle& handle) override {
        if (handle.consumer_id < 0 || handle.consumer_id >= RING_SLOTS) return true;
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_fence_[handle.consumer_id] != handle.fence_id) return true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (hipEventQuery(h2d_done_ev_[handle.consumer_id][r]) == hipErrorNotReady) { (void)hipGetLastError(); return false; }
        }
        slot_in_use_[handle.consumer_id] = false;
        return true;
    }

    void sync_h2d(const LayerTransferHandle& handle) override {
        if (handle.consumer_id < 0 || handle.consumer_id >= RING_SLOTS) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_fence_[handle.consumer_id] != handle.fence_id) return;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventSynchronize(h2d_done_ev_[handle.consumer_id][r]);
        }
        slot_in_use_[handle.consumer_id] = false;
    }

private:
    struct PairRun { int32_t a_start; int32_t b_start; int len; };
    static std::vector<PairRun> coalesce_pairs(const int32_t* a, const int32_t* b, int count) {
        std::vector<PairRun> runs;
        runs.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ) {
            int j = i + 1;
            while (j < count && a[j] == a[j - 1] + 1 && b[j] == b[j - 1] + 1) ++j;
            runs.push_back(PairRun{a[i], b[i], j - i});
            i = j;
        }
        return runs;
    }

    const int tp_size_;
    const int full_rep_;
    RankSlabs ranks_[rt::GpuRuntime::kMaxGpus]{};
    hipStream_t compute_streams_[rt::GpuRuntime::kMaxGpus]{};
    std::vector<int> hybrid_pattern_;
    int full_layer_map_[NUM_LAYERS]{};
    int swa_layer_map_[NUM_LAYERS]{};
    bool has_dflash_ = false;
    bool kv_fp8_ = true;
    bool swa_ring_decoupled_ = true;
    const size_t df_slot_bytes_;
    size_t full_k_slot_bytes_ = 0;
    size_t full_v_slot_bytes_ = 0;
    size_t swa_k_slot_bytes_ = 0;
    size_t swa_v_slot_bytes_ = 0;

    uint8_t* host_slab_ = nullptr;
    int host_cap_slots_ = 0;
    uint8_t* h_k_full_[NKV_FULL_DP4][9]{};
    uint8_t* h_v_full_[NKV_FULL_DP4][9]{};
    uint8_t* h_k_swa_[rt::GpuRuntime::kMaxGpus][39]{};
    uint8_t* h_v_swa_[rt::GpuRuntime::kMaxGpus][39]{};
    uint8_t* h_df_k_[rt::GpuRuntime::kMaxGpus][5]{};
    uint8_t* h_df_v_[rt::GpuRuntime::kMaxGpus][5]{};

    hipStream_t d2h_streams_[rt::GpuRuntime::kMaxGpus]{};
    hipStream_t h2d_streams_[rt::GpuRuntime::kMaxGpus]{};
    hipEvent_t d2h_start_ev_[rt::GpuRuntime::kMaxGpus]{};
    hipEvent_t h2d_start_ev_[rt::GpuRuntime::kMaxGpus]{};
    hipEvent_t layer_h2d_ev_[RING_SLOTS][rt::GpuRuntime::kMaxGpus][NUM_LAYERS]{};
    hipEvent_t h2d_done_ev_[RING_SLOTS][rt::GpuRuntime::kMaxGpus]{};
    uint64_t slot_fence_[RING_SLOTS]{};
    bool slot_in_use_[RING_SLOTS]{};
    int producer_slot_ = -1;

    std::unordered_map<uint64_t, std::array<hipEvent_t, rt::GpuRuntime::kMaxGpus>> d2h_ack_events_;
    std::mutex mu_;
    std::atomic<uint64_t> next_ack_{0};
};

/// Decoupled SWA-128 Circular Ring State Transfer Backend (GPU D2D COW + Pinned Host D2H/H2D):
/// Each ring `s` occupies `[1 + s * ring_stride .. 1 + (s+1) * ring_stride)` across all 39 SWA layers on every TP rank.
/// Enables exact prefix-cache hit restoration with ZERO recomputation while keeping SWA VRAM O(max_num_seqs)!
class MiMoSwaRingStateBackend final : public StateTransferBackend {
public:
    struct RankSwaSlabs {
        void* k_swa[39]{};
        void* v_swa[39]{};
    };

    MiMoSwaRingStateBackend(const RankSwaSlabs ranks[],
                            const hipStream_t compute_streams[],
                            int ring_stride,
                            bool kv_fp8, int tp_size, int nkv_swa_tp)
        : tp_size_(tp_size), ring_stride_(ring_stride), kv_fp8_(kv_fp8) {
        const size_t eb = kv_fp8_ ? 1ULL : 2ULL;
        k_ring_bytes_ = static_cast<size_t>(ring_stride_) * nkv_swa_tp * HEAD_DIM * eb;
        v_ring_bytes_ = static_cast<size_t>(ring_stride_) * nkv_swa_tp * V_HEAD_DIM * eb;
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r] = ranks[r];
            compute_streams_[r] = compute_streams[r];
            (void)hipSetDevice(r);
            (void)hipStreamCreateWithFlags(&xfer_streams_[r], hipStreamNonBlocking);
            (void)hipEventCreateWithFlags(&fence_ev_[r], hipEventDisableTiming);
        }
        (void)hipSetDevice(0);
    }

    ~MiMoSwaRingStateBackend() override {
        for (auto& [_, evs] : d2h_evs_) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (evs[r]) (void)hipEventDestroy(evs[r]);
            }
        }
        for (auto& [_, evs] : h2d_evs_) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (evs[r]) (void)hipEventDestroy(evs[r]);
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (fence_ev_[r]) (void)hipEventDestroy(fence_ev_[r]);
            if (xfer_streams_[r]) (void)hipStreamDestroy(xfer_streams_[r]);
        }
        (void)hipSetDevice(0);
    }

    void* alloc_pinned(size_t bytes) override {
        if (bytes == 0) return nullptr;
        void* ptr = nullptr;
        (void)hipSetDevice(0);
        if (hipHostMalloc(&ptr, bytes, hipHostMallocDefault) == hipSuccess && ptr) return ptr;
        return StateTransferBackend::alloc_pinned(bytes);
    }
    void free_pinned(void* ptr) override {
        if (!ptr) return;
        if (hipHostFree(ptr) != hipSuccess) StateTransferBackend::free_pinned(ptr);
    }

    bool copy_state_d2d(int32_t src_slot, int32_t dst_slot) override {
        if (src_slot < 0 || dst_slot < 0 || src_slot == dst_slot) return true;
        const size_t src_k_off = (1ULL + static_cast<size_t>(src_slot) * ring_stride_) * (k_ring_bytes_ / ring_stride_);
        const size_t dst_k_off = (1ULL + static_cast<size_t>(dst_slot) * ring_stride_) * (k_ring_bytes_ / ring_stride_);
        const size_t src_v_off = (1ULL + static_cast<size_t>(src_slot) * ring_stride_) * (v_ring_bytes_ / ring_stride_);
        const size_t dst_v_off = (1ULL + static_cast<size_t>(dst_slot) * ring_stride_) * (v_ring_bytes_ / ring_stride_);
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = compute_streams_[r];
            for (int l = 0; l < 39; ++l) {
                (void)hipMemcpyAsync(static_cast<uint8_t*>(ranks_[r].k_swa[l]) + dst_k_off,
                                     static_cast<const uint8_t*>(ranks_[r].k_swa[l]) + src_k_off,
                                     k_ring_bytes_, hipMemcpyDeviceToDevice, st);
                (void)hipMemcpyAsync(static_cast<uint8_t*>(ranks_[r].v_swa[l]) + dst_v_off,
                                     static_cast<const uint8_t*>(ranks_[r].v_swa[l]) + src_v_off,
                                     v_ring_bytes_, hipMemcpyDeviceToDevice, st);
            }
        }
        (void)hipSetDevice(0);
        return true;
    }

    bool zero_state_gpu(int32_t state_slot) override {
        if (state_slot < 0) return true;
        const size_t k_off = (1ULL + static_cast<size_t>(state_slot) * ring_stride_) * (k_ring_bytes_ / ring_stride_);
        const size_t v_off = (1ULL + static_cast<size_t>(state_slot) * ring_stride_) * (v_ring_bytes_ / ring_stride_);
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = compute_streams_[r];
            for (int l = 0; l < 39; ++l) {
                (void)hipMemsetAsync(static_cast<uint8_t*>(ranks_[r].k_swa[l]) + k_off, 0, k_ring_bytes_, st);
                (void)hipMemsetAsync(static_cast<uint8_t*>(ranks_[r].v_swa[l]) + v_off, 0, v_ring_bytes_, st);
            }
        }
        (void)hipSetDevice(0);
        (void)hipGetLastError();
        return true;
    }

    uint64_t submit_state_d2h_async(int32_t src_slot, void* host_buf) override {
        if (src_slot < 0 || !host_buf) return 0;
        const size_t src_k_off = (1ULL + static_cast<size_t>(src_slot) * ring_stride_) * (k_ring_bytes_ / ring_stride_);
        const size_t src_v_off = (1ULL + static_cast<size_t>(src_slot) * ring_stride_) * (v_ring_bytes_ / ring_stride_);
        uint8_t* dst = static_cast<uint8_t*>(host_buf);
        std::array<hipEvent_t, rt::GpuRuntime::kMaxGpus> evs{};
        std::lock_guard<std::mutex> lk(mu_);
        size_t off = 0;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = xfer_streams_[r];
            if (compute_streams_[r]) {
                (void)hipEventRecord(fence_ev_[r], compute_streams_[r]);
                (void)hipStreamWaitEvent(st, fence_ev_[r], 0);
            }
            for (int l = 0; l < 39; ++l) {
                (void)hipMemcpyAsync(dst + off, static_cast<const uint8_t*>(ranks_[r].k_swa[l]) + src_k_off,
                                     k_ring_bytes_, hipMemcpyDeviceToHost, st);
                off += k_ring_bytes_;
                (void)hipMemcpyAsync(dst + off, static_cast<const uint8_t*>(ranks_[r].v_swa[l]) + src_v_off,
                                     v_ring_bytes_, hipMemcpyDeviceToHost, st);
                off += v_ring_bytes_;
            }
            (void)hipEventCreateWithFlags(&evs[r], hipEventDisableTiming);
            (void)hipEventRecord(evs[r], st);
        }
        (void)hipSetDevice(0);
        uint64_t id = next_ack_.fetch_add(1, std::memory_order_relaxed) + 1;
        d2h_evs_.emplace(id, evs);
        return id;
    }

    bool poll_state_d2h_done(uint64_t ack_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = d2h_evs_.find(ack_id);
        if (it == d2h_evs_.end()) return true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (hipEventQuery(it->second[r]) == hipErrorNotReady) { (void)hipGetLastError(); return false; }
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventDestroy(it->second[r]);
        }
        d2h_evs_.erase(it);
        return true;
    }

    void sync_state_d2h(uint64_t ack_id) override {
        std::array<hipEvent_t, rt::GpuRuntime::kMaxGpus> evs{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = d2h_evs_.find(ack_id);
            if (it == d2h_evs_.end()) return;
            evs = it->second;
            d2h_evs_.erase(it);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventSynchronize(evs[r]);
            (void)hipEventDestroy(evs[r]);
        }
        (void)hipSetDevice(0);
    }

    uint64_t submit_state_h2d_async(const void* host_buf, int32_t dst_slot) override {
        if (dst_slot < 0 || !host_buf) return 0;
        const size_t dst_k_off = (1ULL + static_cast<size_t>(dst_slot) * ring_stride_) * (k_ring_bytes_ / ring_stride_);
        const size_t dst_v_off = (1ULL + static_cast<size_t>(dst_slot) * ring_stride_) * (v_ring_bytes_ / ring_stride_);
        const uint8_t* src = static_cast<const uint8_t*>(host_buf);
        std::array<hipEvent_t, rt::GpuRuntime::kMaxGpus> evs{};
        std::lock_guard<std::mutex> lk(mu_);
        size_t off = 0;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = xfer_streams_[r];
            if (compute_streams_[r]) {
                (void)hipEventRecord(fence_ev_[r], compute_streams_[r]);
                (void)hipStreamWaitEvent(st, fence_ev_[r], 0);
            }
            for (int l = 0; l < 39; ++l) {
                (void)hipMemcpyAsync(static_cast<uint8_t*>(ranks_[r].k_swa[l]) + dst_k_off,
                                     src + off, k_ring_bytes_, hipMemcpyHostToDevice, st);
                off += k_ring_bytes_;
                (void)hipMemcpyAsync(static_cast<uint8_t*>(ranks_[r].v_swa[l]) + dst_v_off,
                                     src + off, v_ring_bytes_, hipMemcpyHostToDevice, st);
                off += v_ring_bytes_;
            }
            (void)hipEventCreateWithFlags(&evs[r], hipEventDisableTiming);
            (void)hipEventRecord(evs[r], st);
        }
        (void)hipSetDevice(0);
        uint64_t id = next_ack_.fetch_add(1, std::memory_order_relaxed) + 1;
        h2d_evs_.emplace(id, evs);
        return id;
    }

    bool poll_state_h2d_done(uint64_t ack_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = h2d_evs_.find(ack_id);
        if (it == h2d_evs_.end()) return true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (hipEventQuery(it->second[r]) == hipErrorNotReady) { (void)hipGetLastError(); return false; }
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventDestroy(it->second[r]);
        }
        h2d_evs_.erase(it);
        return true;
    }

    void sync_state_h2d(uint64_t ack_id) override {
        std::array<hipEvent_t, rt::GpuRuntime::kMaxGpus> evs{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = h2d_evs_.find(ack_id);
            if (it == h2d_evs_.end()) return;
            evs = it->second;
            h2d_evs_.erase(it);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventSynchronize(evs[r]);
            (void)hipEventDestroy(evs[r]);
        }
        (void)hipSetDevice(0);
    }

private:
    const int tp_size_;
    RankSwaSlabs ranks_[rt::GpuRuntime::kMaxGpus]{};
    hipStream_t compute_streams_[rt::GpuRuntime::kMaxGpus]{};
    hipStream_t xfer_streams_[rt::GpuRuntime::kMaxGpus]{};
    hipEvent_t fence_ev_[rt::GpuRuntime::kMaxGpus]{};
    int ring_stride_ = 256;
    bool kv_fp8_ = true;
    size_t k_ring_bytes_ = 0;
    size_t v_ring_bytes_ = 0;
    std::unordered_map<uint64_t, std::array<hipEvent_t, rt::GpuRuntime::kMaxGpus>> d2h_evs_;
    std::unordered_map<uint64_t, std::array<hipEvent_t, rt::GpuRuntime::kMaxGpus>> h2d_evs_;
    std::mutex mu_;
    std::atomic<uint64_t> next_ack_{0};
};

}  // namespace

ModelCacheSpec MiMoV2ModelPackage::cache_spec() const {
    const size_t eb = kv_fp8_ ? 1ULL : 2ULL;
    const size_t full_k_b = static_cast<size_t>(nkv_full_tp_) * HEAD_DIM * eb;
    const size_t full_v_b = static_cast<size_t>(nkv_full_tp_) * V_HEAD_DIM * eb;
    const size_t swa_k_b = static_cast<size_t>(nkv_swa_tp_) * HEAD_DIM * eb;
    const size_t swa_v_b = static_cast<size_t>(nkv_swa_tp_) * V_HEAD_DIM * eb;

    const std::string tp_suffix = "_tp" + std::to_string(tp_size_);
    ModelCacheSpec spec;
    spec.page_size = std::max(1, cfg_.kv_page_size);
    spec.num_transfer_layers = NUM_LAYERS;
    spec.sliding_window = sliding_window_;
    spec.has_full_attention = true;
    spec.has_sliding_window = true;
    spec.has_recurrent_state = swa_ring_pool_;
    spec.swa_ring_decoupled = swa_ring_pool_;
    spec.swa_ring_stride = swa_ring_stride_;
    spec.kv_groups.push_back(KVSlabGroupSpec{
        (kv_fp8_ ? "full_attn_fp8" : "full_attn_bf16") + tp_suffix,
        9, NKV_FULL_DP4 * 9ULL * (full_k_b + full_v_b), -1});
    if (!swa_ring_pool_) {
        spec.kv_groups.push_back(KVSlabGroupSpec{
            (kv_fp8_ ? "swa_128_fp8" : "swa_128_bf16") + tp_suffix,
            39, tp_size_ * 39ULL * (swa_k_b + swa_v_b), sliding_window_});
    } else {
        spec.state_groups.push_back(StateGroupSpec{
            (kv_fp8_ ? "swa_128_ring_fp8" : "swa_128_ring_bf16") + tp_suffix,
            39, tp_size_ * 39ULL * static_cast<size_t>(swa_ring_stride_) * (swa_k_b + swa_v_b),
            std::max(1, cfg_.kv_page_size)});
    }
    if (has_dflash_) {
        spec.kv_groups.push_back(KVSlabGroupSpec{
            "dflash_ctx" + tp_suffix, 5, tp_size_ * 5ULL * 2ULL * nkv_df_tp_ * 128 * sizeof(uint16_t), -1});
    }
    return spec;
}
MiMoV2ModelPackage::~MiMoV2ModelPackage() {
    swa_state_xfer_.reset();
    kv_xfer_.reset();
    if (inflight_batch_.active && inflight_batch_.is_aql && aql_) {
        aql_->prog_wait();
        inflight_batch_.active = false;
    }
    if (aql_) {
        for (auto& [k, pid] : batch_aql_progs_) aql_->prog_destroy(pid);
        batch_aql_progs_.clear();
    }
    for (auto& [k, slot] : verify_graphs_) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    for (auto& [k, slot] : draft_graphs_) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    for (auto& [k, slot] : mega_step_graphs_) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    for (auto& [k, slot] : dp4_verify_graphs_) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    for (auto& [k, slot] : dp4_draft_graphs_) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    for (auto& [k, slot] : dp4_mega_step_graphs_) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    if (pinned_batch_.prefix_lens) (void)hipHostFree(pinned_batch_.prefix_lens);
    if (pinned_batch_.cand_tokens) (void)hipHostFree(pinned_batch_.cand_tokens);
    if (pinned_batch_.sp) (void)hipHostFree(pinned_batch_.sp);
    if (pinned_batch_.swa_ring_bases) (void)hipHostFree(pinned_batch_.swa_ring_bases);
    if (pinned_batch_.active_b) (void)hipHostFree(pinned_batch_.active_b);
    if (pinned_batch_.step_zero) (void)hipHostFree(pinned_batch_.step_zero);
    if (pinned_batch_.slot_stage) (void)hipHostFree(pinned_batch_.slot_stage);
    if (pinned_batch_.ring_acc_lens) (void)hipHostFree(pinned_batch_.ring_acc_lens);
    if (pinned_batch_.ring_tokens) (void)hipHostFree(pinned_batch_.ring_tokens);
    if (pinned_batch_.final_drafts) (void)hipHostFree(pinned_batch_.final_drafts);
    if (pinned_batch_.ep_hist) (void)hipHostFree(pinned_batch_.ep_hist);
    if (pinned_batch_.hot_mask) (void)hipHostFree(pinned_batch_.hot_mask);
    if (pinned_batch_.solo_step_cnt) (void)hipHostFree(pinned_batch_.solo_step_cnt);
    if (pinned_batch_.solo_acc_hist) (void)hipHostFree(pinned_batch_.solo_acc_hist);
    if (pinned_batch_.solo_out_hist) (void)hipHostFree(pinned_batch_.solo_out_hist);
    if (pinned_batch_.solo_draft_next) (void)hipHostFree(pinned_batch_.solo_draft_next);
    if (pinned_batch_.solo_draft_next_2) (void)hipHostFree(pinned_batch_.solo_draft_next_2);
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        auto& g = gpus_[r];
        if (g.ev_oa) (void)hipEventDestroy(g.ev_oa);
        if (g.ev_ob) (void)hipEventDestroy(g.ev_ob);
        if (g.ev_ar_oa) (void)hipEventDestroy(g.ev_ar_oa);
        if (g.ev_ar_ob) (void)hipEventDestroy(g.ev_ar_ob);
        if (g.ev_ma) (void)hipEventDestroy(g.ev_ma);
        if (g.ev_mb) (void)hipEventDestroy(g.ev_mb);
        if (g.ev_ar_ma) (void)hipEventDestroy(g.ev_ar_ma);
        if (g.ev_ar_mb) (void)hipEventDestroy(g.ev_ar_mb);
        if (g.weight_arena) (void)hipFree(g.weight_arena);
        if (g.br_done_ev) (void)hipEventDestroy(g.br_done_ev);
        if (g.ev_bulk_slice_done) (void)hipEventDestroy(g.ev_bulk_slice_done);
        if (g.ev_bulk_phase_a_done) (void)hipEventDestroy(g.ev_bulk_phase_a_done);
        if (g.lt_bitmasks) (void)hipFree(g.lt_bitmasks);
        if (g.lt_pen_ids) (void)hipFree(g.lt_pen_ids);
        if (g.lt_pen_cnts) (void)hipFree(g.lt_pen_cnts);
        if (g.lt_bias_ids) (void)hipFree(g.lt_bias_ids);
        if (g.lt_bias_vals) (void)hipFree(g.lt_bias_vals);
        for (void* p : g.allocs) (void)hipFree(p);
    }
}

EngineCapabilities MiMoV2ModelPackage::capabilities() const {
    EngineCapabilities c{};
    c.num_layers = NUM_LAYERS;
    c.num_experts = NUM_EXPERTS;
    c.ep_size = tp_size_;
    c.max_spec_block = has_dflash_ ? 8 : 1;
    c.max_batch_size = 64;
    c.max_spec_burst_steps = 4;
    c.dp_ep_min_bs = cfg_.dp4_ep4_min_bs;
    c.dp_ep_max_bs = dp4_ep4_ready_ ? (tp_size_ * DP4_MAX_LOCAL_B) : 64;
    c.spatial_max_tp_bs = 32;
    c.piggyback_max_decode_seqs = 64;
    c.piggyback_max_total_tokens = 2048;
    c.spec_width_buckets = has_dflash_ ? std::vector<int>{3, 4, 6, 8} : std::vector<int>{};
    c.spatial_dual_queue = (aql_ && aql_->spatial_cu_mask_valid());
    c.elastic_ragged_spec = has_dflash_;
    c.expert_affinity_weaving = true;
    c.gpu_resident_burst = has_dflash_;
    c.dp_ep_gpu_resident = (has_dflash_ && dp4_ep4_ready_);
    c.piggyback_mixed_batch = has_dflash_;
    c.targeted_verify_head = (has_dflash_ && enable_targeted_verify_i8_);
    c.graph_enabled = (has_dflash_ || express_ready_);
    return c;
}

SpatialPartitionPlan MiMoV2ModelPackage::spatial_plan() const {
    return aql_ ? aql_->spatial_plan() : SpatialPartitionPlan{};
}
std::vector<int32_t> MiMoV2ModelPackage::encode_text(std::string_view text) const {
    return tokenizer_.encode(text);
}

std::string MiMoV2ModelPackage::decode_tokens(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    return tokenizer_.decode(ids, skip_special_tokens);
}

PreparedInputs MiMoV2ModelPackage::prepare_chat_inputs(
    const Json& messages, const Json& tools, bool enable_thinking, bool add_generation_prompt) const {
    PreparedInputs out;
    out.prompt_text = render_mimo_chat_template(messages, tools, enable_thinking, add_generation_prompt);
    auto raw_ids = tokenizer_.encode(out.prompt_text);
    auto media_items = media::extract_media_from_openai_messages(messages);
    if (media_items.empty()) {
        out.prompt_token_ids = std::move(raw_ids);
        return out;
    }

    std::vector<int> img_cnts, vid_cnts, aud_cnts;
    for (const auto& mi : media_items) {
        if (mi.kind == "image") {
            auto vis = media::preprocess_image(mi.source, vis_cfg_);
            img_cnts.push_back(vis.num_tokens);
            out.multimodal.images.push_back(std::move(vis));
        } else if (mi.kind == "video") {
            auto vid = media::preprocess_video(mi.source, vid_cfg_);
            vid_cnts.push_back(vid.num_tokens);
            out.multimodal.videos.push_back(std::move(vid));
        } else if (mi.kind == "audio") {
            auto aud = media::preprocess_audio(mi.source, aud_cfg_);
            aud_cnts.push_back(aud.num_tokens);
            out.multimodal.audios.push_back(std::move(aud));
        }
    }

    size_t ii = 0, vi = 0, ai = 0;
    out.prompt_token_ids.reserve(raw_ids.size() + 256);
    for (int32_t tid : raw_ids) {
        if (tid == image_token_id_ && ii < img_cnts.size()) {
            out.prompt_token_ids.insert(out.prompt_token_ids.end(), img_cnts[ii++], tid);
        } else if (tid == video_token_id_ && vi < vid_cnts.size()) {
            out.prompt_token_ids.insert(out.prompt_token_ids.end(), vid_cnts[vi++], tid);
        } else if (tid == audio_token_id_ && ai < aud_cnts.size()) {
            out.prompt_token_ids.insert(out.prompt_token_ids.end(), aud_cnts[ai++], tid);
        } else {
            out.prompt_token_ids.push_back(tid);
        }
    }
    return out;
}

void MiMoV2ModelPackage::load() {
    if (loaded_) return;
    auto t0 = std::chrono::steady_clock::now();

    aql_ = std::make_unique<MiMoRuntime>();
    aql_->init(cfg_.kernel_dir, tp_size_);
    if (aql_->spatial_cu_mask_valid()) {
        const auto& sp = aql_->spatial_plan();
        std::fprintf(stderr,
                     "[laminar] %d-GPU AQL Switch initialized (Startup XCC/AID + 3-Axis Spatial Auto-Profile = %.1f ms, "
                     "Primary=%d+%d CUs [Wide=%d+%d CUs], comp_ovh=%.2fx, hbm_ovh=%.2fx, hbm_nt=%.2fx, xgmi_ovh=%.2fx, "
                     "nt_mall=%s, gate_hbm=%s, gate_xgmi=%s)\n",
                     tp_size_, aql_->profile_ms(), sp.decode_cus, sp.bulk_cus,
                     sp.wide_valid ? sp.wide_decode_cus : 0, sp.wide_valid ? sp.wide_bulk_cus : 0,
                     sp.compute_dec_ovh, sp.hbm_dec_ovh, sp.hbm_nt_dec_ovh, sp.xgmi_dec_ovh,
                     sp.nt_bypass_helps_mall ? "on" : "off",
                     sp.gate_hbm_phase_during_decode ? "on" : "off",
                     sp.gate_xgmi_phase_during_decode ? "on" : "off");
    } else {
        std::fprintf(stderr, "[laminar] %d-GPU AQL Switch initialized (Startup XCC/AID Auto-Profile = %.1f ms)\n",
                     tp_size_, aql_->profile_ms());
    }

    load_all_48_layers_and_dflash();
    build_express_aql_program();
    {
        MiMoKVTransferBackend::RankSlabs rs[kMaxGpus]{};
        MiMoSwaRingStateBackend::RankSwaSlabs srs[kMaxGpus]{};
        for (int r = 0; r < tp_size_; ++r) {
            for (int l = 0; l < 9; ++l) {
                rs[r].k_full[l] = gpus_[r].k_full[l];
                rs[r].v_full[l] = gpus_[r].v_full[l];
            }
            for (int l = 0; l < 39; ++l) {
                rs[r].k_swa[l] = gpus_[r].k_swa[l];
                rs[r].v_swa[l] = gpus_[r].v_swa[l];
                srs[r].k_swa[l] = gpus_[r].k_swa[l];
                srs[r].v_swa[l] = gpus_[r].v_swa[l];
            }
            for (int l = 0; l < 5; ++l) {
                rs[r].df_k[l] = gpus_[r].df_k[l];
                rs[r].df_v[l] = gpus_[r].df_v[l];
            }
        }
        hipStream_t csts[kMaxGpus]{};
        for (int r = 0; r < tp_size_; ++r) csts[r] = aql_->stream(r);
        kv_xfer_ = std::make_shared<MiMoKVTransferBackend>(
            rs, csts, hybrid_pattern_, full_layer_map_, swa_layer_map_, has_dflash_, kv_fp8_, swa_ring_pool_,
            tp_size_, nkv_swa_tp_, nkv_df_tp_);
        if (swa_ring_pool_) {
            swa_state_xfer_ = std::make_shared<MiMoSwaRingStateBackend>(
                srs, csts, swa_ring_stride_, kv_fp8_, tp_size_, nkv_swa_tp_);
        }
    }
    // Warm hipBLASLt FP8 matmul + rocBLAS BF16 handles on bucketed M shapes at startup!
    // Eliminates ~1-3s one-time Tensile heuristic/JIT stall on the very first cold 8K/16K prefill or piggyback step!
    {
        const int warm_ms[] = {64, 128, 192, 256, 384, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 8192};
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& l0 = g.layers[0];
            const auto& l1 = g.layers[1];
            for (int wm : warm_ms) {
                (void)aql_->gemm_fp8_scaled_nt(r, wm, l0.n_qkv_loc, H_DIM, g.bulk_x_fp8, g.bulk_x_fp8_s, l0.wq_fp8, l0.wq_fp8_s, g.bulk_qkv, st);
                (void)aql_->gemm_fp8_scaled_nt(r, wm, l1.n_qkv_loc, H_DIM, g.bulk_x_fp8, g.bulk_x_fp8_s, l1.wq_fp8, l1.wq_fp8_s, g.bulk_qkv, st);
                (void)aql_->gemm_fp8_scaled_nt(r, wm, H_DIM, o_proj_k_tp_, g.bulk_x_fp8, g.bulk_x_fp8_s, l0.wo_fp8, l0.wo_fp8_s, g.bulk_o_tmp, st);
                (void)aql_->gemm_fp8_scaled_nt(r, wm, 2 * dense_inter_tp_, H_DIM, g.bulk_x_fp8, g.bulk_x_fp8_s, l0.gu_fp8, l0.gu_fp8_s, g.bulk_dense_gu_tmp, st);
                (void)aql_->gemm_fp8_scaled_nt(r, wm, H_DIM, dense_inter_tp_, g.bulk_x_fp8, g.bulk_x_fp8_s, l0.dn_fp8, l0.dn_fp8_s, g.pf_moe_out, st);
                if (has_dflash_) {
                    (void)aql_->gemm_fp8_scaled_nt(r, wm, df_flat_kv_n_tp_, H_DIM, g.bulk_x_fp8, g.bulk_x_fp8_s, g.df_flat_kv_fp8, g.df_flat_kv_fp8_s, g.df_flat_kv, st);
                }
            }
            // Warm rocBLAS BF16 handles on both streams for LM-head & DFlash fc
            gpu::gemm_bf16_to_f32_nt(aql_->bulk_blas(r), 1, g.shard_rows, H_DIM, g.pf_norm0, g.lm_bf16, g.lm_logits_shard);
            gpu::gemm_bf16_to_f32_nt(aql_->blas(r), 1, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_logits_shard);
            if (dp4_ep4_ready_ && r == 0) {
                for (int bm : {128, 256, 384, 512}) {
                    (void)aql_->gemm_bf16_nt(0, bm, vocab_size_, H_DIM, g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_bf16, st);
                }
            }
            if (has_dflash_) {
                const float alpha = 1.0f, beta = 0.0f;
                for (int wm : {512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 8192}) {
                    rocblas_gemm_ex(
                        aql_->bulk_blas(r), rocblas_operation_transpose, rocblas_operation_none,
                        H_DIM, wm, df_fc_k_tp_, &alpha,
                        g.df_fc_bf16, rocblas_datatype_bf16_r, df_fc_k_tp_,
                        g.bulk_aux_cat + r * df_fc_k_tp_, rocblas_datatype_bf16_r, 5 * H_DIM,
                        &beta, g.bulk_o_tmp, rocblas_datatype_bf16_r, H_DIM,
                        g.bulk_o_tmp, rocblas_datatype_bf16_r, H_DIM,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                }
                rocblas_gemm_ex(
                    aql_->blas(r), rocblas_operation_transpose, rocblas_operation_none,
                    H_DIM, 512, df_fc_k_tp_, &alpha,
                    g.df_fc_bf16, rocblas_datatype_bf16_r, df_fc_k_tp_,
                    g.aux_cat + r * df_fc_k_tp_, rocblas_datatype_bf16_r, 5 * H_DIM,
                    &beta, g.dense_out, rocblas_datatype_bf16_r, H_DIM,
                    g.dense_out, rocblas_datatype_bf16_r, H_DIM,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            }
            (void)hipStreamSynchronize(st);
            (void)hipStreamSynchronize(aql_->bulk_stream(r));
        }
        // Pre-capture draft_graphs_[1] (used after prefill before burst starts) and pre-compile
        // interactive batched AQL programs (B=2 W=8, B=4 W=4 on FullChip + Spatial lanes) at startup
        // so the first interactive request never incurs a one-time graph capture or H2D kernarg stall!
        if (has_dflash_) {
            int32_t q_d1[2] = {0, 8}, k_d1[2] = {0, 0}, sel7[7] = {1, 2, 3, 4, 5, 6, 7};
            int64_t z16[16]{};
            int32_t z16i[16]{};
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                (void)hipMemcpyAsync(g.dyn_tok_ids, z16, sizeof(z16), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.dyn_pos, z16, sizeof(z16), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.dyn_loc, z16, sizeof(z16), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.dyn_loc_i32, z16i, sizeof(z16i), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.batch_df_pos, z16, sizeof(z16), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.batch_df_loc, z16, sizeof(z16), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.batch_df_loc_i32, z16i, sizeof(z16i), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.dyn_kv_slots, z16i, sizeof(z16i), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.dyn_q_offsets, q_d1, sizeof(q_d1), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.dyn_kv_offsets, k_d1, sizeof(k_d1), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.batch_df_sel_idx, sel7, sizeof(sel7), hipMemcpyHostToDevice, st);
            }
            capture_or_launch_draft_graph(1, 8);
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(aql_->stream(r));
            }
            reset_general_ipc_state();
            if (can_use_batch_aql(2, 8, 1)) {
                (void)get_or_build_batch_aql_prog(2, 8, ExecutionLane::FullChip);
                (void)get_or_build_batch_aql_prog(4, 4, ExecutionLane::FullChip);
                if (aql_->spatial_cu_mask_valid()) {
                    (void)get_or_build_batch_aql_prog(2, 8, ExecutionLane::SpatialExpress);
                    (void)get_or_build_batch_aql_prog(4, 4, ExecutionLane::SpatialExpress);
                }
                if (aql_->spatial_wide_valid()) {
                    (void)get_or_build_batch_aql_prog(2, 8, ExecutionLane::SpatialExpressWide);
                    (void)get_or_build_batch_aql_prog(4, 4, ExecutionLane::SpatialExpressWide);
                }
            }
        }
        (void)hipSetDevice(0);
    }
    loaded_ = true;
    (void)hipSetDevice(0);
    size_t vfree = 0, vtot = 0;
    if (hipMemGetInfo(&vfree, &vtot) == hipSuccess) {
        vram_total_bytes_gpu0_ = vtot;
        vram_used_bytes_gpu0_ = vtot - vfree;
    }

    size_t vram_free_b = 0, vram_tot_b = 0;
    (void)hipSetDevice(0);
    (void)hipMemGetInfo(&vram_free_b, &vram_tot_b);
    const double vram_used_gb = static_cast<double>(vram_tot_b - vram_free_b) / (1024.0 * 1024.0 * 1024.0);
    const double vram_tot_gb = static_cast<double>(vram_tot_b) / (1024.0 * 1024.0 * 1024.0);
    const size_t elem_b = kv_fp8_ ? 1ULL : 2ULL;
    const size_t dp_elem_b = dp4_ep4_ready_ ? sizeof(uint16_t) : 0;
    constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
    const double full_kv_gb_per_gpu = cfg_.kv_pool_tokens * 9ULL * (HEAD_DIM + V_HEAD_DIM) *
                                      (nkv_full_tp_ * elem_b + NKV_FULL_DP4 * dp_elem_b) / GiB;
    const double swa_kv_gb_per_gpu = swa_total_slots_ * 39ULL * (HEAD_DIM + V_HEAD_DIM) *
                                     (nkv_swa_tp_ * elem_b + NKV_SWA_DP4 * dp_elem_b) / GiB;
    const double df_kv_gb_per_gpu = cfg_.kv_pool_tokens * 5ULL * 2 * 128 *
                                    (nkv_df_tp_ * sizeof(uint16_t) + (has_dflash_ ? 8 * dp_elem_b : 0)) / GiB;

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[laminar] %s C++20/HIP engine ready in %.2fs (48L TP%d%s + KV=%d [%s] + SWA_Ring=%s(%dx%d=%d slots) + KV_VRAM/GPU=%.2fGB [Full=%.2f SWA=%.2f DFlash=%.2f] + VRAM/GPU=%.2f/%.1fGB + DFlash=%s + Vision=%s + Audio=%s)\n",
                 cfg_.resolved_model_name().c_str(),
                 sec, tp_size_, dp4_ep4_ready_ ? (tp_size_ == 8 ? " + DP8+EP8 Hot-Switch" : " + DP4+EP4 Hot-Switch") : "",
                 cfg_.kv_pool_tokens, kv_fp8_ ? "fp8_e4m3fnuz" : "bf16",
                 swa_ring_pool_ ? "ON" : "OFF", swa_ring_num_rings_, swa_ring_stride_, swa_total_slots_,
                 full_kv_gb_per_gpu + swa_kv_gb_per_gpu + df_kv_gb_per_gpu,
                 full_kv_gb_per_gpu, swa_kv_gb_per_gpu, df_kv_gb_per_gpu,
                 vram_used_gb, vram_tot_gb,
                 has_dflash_ ? "true" : "false",
                 supports_vision() ? "true" : "false",
                 supports_audio() ? "true" : "false");
}

namespace {
constexpr uint32_t MIMO_LAM_SCHEMA_TAG = 0x4D494D03u;  // MiMo-V2.6 unified v2.0 single-slab schema (TP4 + optional DP4+EP4)
}  // namespace

void MiMoV2ModelPackage::pack_cache(const std::string& cache_dir) {
    cfg_.lam_cache_dir = cache_dir;
    cfg_.lam_write_on_miss = true;
    cfg_.enable_multimodal = false;
    cfg_.kv_pool_tokens = 256;  // Minimal KV alloc during offline cache packing
    load();
}
void MiMoV2ModelPackage::build_weight_arena_layout(rt::LamArenaLayout& layout, bool with_dflash, bool with_dp4_ep4) const {
    const int shard_rows = vocab_size_ / tp_size_;
    const int nvb = (shard_rows + 127) / 128;

    // Global embeddings, norms, LM-head
    layout.add("embed_w", static_cast<size_t>(vocab_size_) * H_DIM * sizeof(uint16_t));
    layout.add("final_norm", static_cast<size_t>(H_DIM) * sizeof(uint16_t));
    layout.add("lm_bf16", static_cast<size_t>(shard_rows) * H_DIM * sizeof(uint16_t));
    layout.add("lm_bf16_pack", static_cast<size_t>(nvb) * 128 * H_DIM * sizeof(uint16_t));
    layout.add("lm_i8_pack", static_cast<size_t>(nvb) * 128 * H_DIM * sizeof(uint8_t));
    layout.add("lm_i8_scale", static_cast<size_t>(nvb) * 128 * sizeof(float));
    layout.add("lm_fp8", static_cast<size_t>(shard_rows) * H_DIM * sizeof(uint8_t));
    layout.add("lm_fp8_s", static_cast<size_t>(shard_rows) * sizeof(float));

    // 48 Transformer layers
    const size_t w13_v14_bytes = static_cast<size_t>(NUM_EXPERTS) * 2 * moe_inter_tp_ * (2048 + 128);
    const size_t w2_v14_bytes = static_cast<size_t>(NUM_EXPERTS) * H_DIM * (moe_inter_tp_ / 2 + moe_inter_tp_ / 32);
    for (int lid = 0; lid < NUM_LAYERS; ++lid) {
        const bool is_dense = (lid == 0);
        const bool is_swa = (hybrid_pattern_[lid] == 1);
        const int n_qkv_loc = is_swa ? n_qkv_swa_tp_ : n_qkv_full_tp_;
        const int s_rows = (n_qkv_loc + 127) / 128;
        const int s_cols = H_DIM / 128;
        const std::string p = "L" + std::to_string(lid) + ".";

        layout.add(p + "in_norm", static_cast<size_t>(H_DIM) * sizeof(uint16_t));
        layout.add(p + "post_norm", static_cast<size_t>(H_DIM) * sizeof(uint16_t));
        layout.add(p + "wq_p", static_cast<size_t>(n_qkv_loc) * H_DIM * sizeof(uint8_t));
        layout.add(p + "sq", static_cast<size_t>(s_rows) * s_cols * sizeof(float));
        layout.add(p + "wq_fp8", static_cast<size_t>(n_qkv_loc) * H_DIM * sizeof(uint8_t));
        layout.add(p + "wq_fp8_s", static_cast<size_t>(n_qkv_loc) * sizeof(float));
        layout.add(p + "wo_p", static_cast<size_t>(H_DIM) * o_proj_k_tp_ * sizeof(int8_t));
        layout.add(p + "wo_s", static_cast<size_t>(H_DIM) * (o_proj_k_tp_ / 128) * sizeof(uint16_t));
        layout.add(p + "wo_fp8", static_cast<size_t>(H_DIM) * o_proj_k_tp_ * sizeof(uint8_t));
        layout.add(p + "wo_fp8_s", static_cast<size_t>(H_DIM) * sizeof(float));
        if (is_swa) {
            layout.add(p + "sink", static_cast<size_t>(nq_tp_) * sizeof(uint16_t));
        }
        if (is_dense) {
            layout.add(p + "w13_p", (2ULL * dense_inter_tp_) * H_DIM * sizeof(uint8_t));
            layout.add(p + "s13", (2ULL * dense_inter_tp_ / 128) * 32 * sizeof(float));
            layout.add(p + "gu_fp8", (2ULL * dense_inter_tp_) * H_DIM * sizeof(uint8_t));
            layout.add(p + "gu_fp8_s", (2ULL * dense_inter_tp_) * sizeof(float));
            layout.add(p + "w2_p", static_cast<size_t>(H_DIM) * dense_inter_tp_ * sizeof(uint8_t));
            layout.add(p + "s2", 32ULL * (dense_inter_tp_ / 128) * sizeof(float));
            layout.add(p + "dn_fp8", static_cast<size_t>(H_DIM) * dense_inter_tp_ * sizeof(uint8_t));
            layout.add(p + "dn_fp8_s", static_cast<size_t>(H_DIM) * sizeof(float));
        } else {
            layout.add(p + "router_w", static_cast<size_t>(NUM_EXPERTS) * H_DIM * sizeof(uint16_t));
            layout.add(p + "router_w_p", static_cast<size_t>(NUM_EXPERTS) * H_DIM * sizeof(uint16_t));
            layout.add(p + "router_b", static_cast<size_t>(NUM_EXPERTS) * sizeof(float));
            layout.add(p + "w13_v14", w13_v14_bytes);
            layout.add(p + "w2_v14", w2_v14_bytes);
        }
    }

    // 5-layer DFlash speculative draft model
    if (with_dflash) {
        layout.add("df.fc_bf16", static_cast<size_t>(H_DIM) * df_fc_k_tp_ * sizeof(uint16_t));
        layout.add("df.fc_fp8", static_cast<size_t>(H_DIM) * df_fc_k_tp_ * sizeof(uint8_t));
        layout.add("df.fc_fp8_s", static_cast<size_t>(H_DIM) * sizeof(float));
        layout.add("df.fc_p", static_cast<size_t>(H_DIM) * df_fc_k_tp_ * sizeof(uint16_t));
        layout.add("df.hnorm", static_cast<size_t>(H_DIM) * sizeof(uint16_t));
        layout.add("df.norm", static_cast<size_t>(H_DIM) * sizeof(uint16_t));
        layout.add("df.flat_kv_p", static_cast<size_t>(df_flat_kv_n_tp_) * H_DIM * sizeof(uint16_t));
        layout.add("df.flat_kv_fp8", static_cast<size_t>(df_flat_kv_n_tp_) * H_DIM * sizeof(uint8_t));
        layout.add("df.flat_kv_fp8_s", static_cast<size_t>(df_flat_kv_n_tp_) * sizeof(float));
        for (int i = 0; i < 5; ++i) {
            const std::string dp = "DF" + std::to_string(i) + ".";
            layout.add(dp + "in_norm", static_cast<size_t>(H_DIM) * sizeof(uint16_t));
            layout.add(dp + "post_norm", static_cast<size_t>(H_DIM) * sizeof(uint16_t));
            layout.add(dp + "q_norm", 128ULL * sizeof(uint16_t));
            layout.add(dp + "k_norm", 128ULL * sizeof(uint16_t));
            layout.add(dp + "sink", static_cast<size_t>(nq_tp_) * sizeof(uint16_t));
            layout.add(dp + "qkv_p", static_cast<size_t>(df_qkv_n_tp_) * H_DIM * sizeof(uint16_t));
            layout.add(dp + "qkv_fp8", static_cast<size_t>(df_qkv_n_tp_) * H_DIM * sizeof(uint8_t));
            layout.add(dp + "qkv_fp8_s", static_cast<size_t>(df_qkv_n_tp_) * sizeof(float));
            layout.add(dp + "o_p", static_cast<size_t>(H_DIM) * o_proj_k_tp_ * sizeof(int8_t));
            layout.add(dp + "o_s", static_cast<size_t>(H_DIM) * (o_proj_k_tp_ / 128) * sizeof(uint16_t));
            layout.add(dp + "o_fp8", static_cast<size_t>(H_DIM) * o_proj_k_tp_ * sizeof(uint8_t));
            layout.add(dp + "o_fp8_s", static_cast<size_t>(H_DIM) * sizeof(float));
            layout.add(dp + "w13_p", (2ULL * dense_inter_tp_) * H_DIM * sizeof(int8_t));
            layout.add(dp + "s13", static_cast<size_t>(dense_inter_tp_) * 32 * sizeof(uint32_t));
            layout.add(dp + "gu_fp8", (2ULL * dense_inter_tp_) * H_DIM * sizeof(uint8_t));
            layout.add(dp + "gu_fp8_s", (2ULL * dense_inter_tp_) * sizeof(float));
            layout.add(dp + "w2_p", static_cast<size_t>(H_DIM) * dense_inter_tp_ * sizeof(int8_t));
            layout.add(dp + "s2", static_cast<size_t>(H_DIM) * (dense_inter_tp_ / 128) * sizeof(uint16_t));
            layout.add(dp + "dn_fp8", static_cast<size_t>(H_DIM) * dense_inter_tp_ * sizeof(uint8_t));
            layout.add(dp + "dn_fp8_s", static_cast<size_t>(H_DIM) * sizeof(float));
        }
    }
    if (with_dp4_ep4) {
        const size_t ep4_w13_bytes = static_cast<size_t>(ep_experts_per_rank_) * 2 * MOE_INTER_EP4 * (2048 + 128);
        const size_t ep4_w2_bytes = static_cast<size_t>(ep_experts_per_rank_) * H_DIM * (MOE_INTER_EP4 / 2 + MOE_INTER_EP4 / 32);
        layout.add("dp.lm_bf16", static_cast<size_t>(vocab_size_) * H_DIM * sizeof(uint16_t));
        layout.add("dp.lm_fp8", static_cast<size_t>(vocab_size_) * H_DIM * sizeof(uint8_t));
        layout.add("dp.lm_fp8_s", static_cast<size_t>(vocab_size_) * sizeof(float));
        for (int lid = 0; lid < NUM_LAYERS; ++lid) {
            const bool is_dense = (lid == 0);
            const bool is_swa = (hybrid_pattern_[lid] == 1);
            const int n_full = is_swa ? 14848 : 13568;
            const std::string p = "D" + std::to_string(lid) + ".";
            layout.add(p + "wq_fp8", static_cast<size_t>(n_full) * H_DIM * sizeof(uint8_t));
            layout.add(p + "wq_fp8_s", static_cast<size_t>(n_full) * sizeof(float));
            if (is_swa) layout.add(p + "sink", static_cast<size_t>(NQ_DP4) * sizeof(uint16_t));
            layout.add(p + "wo_fp8", static_cast<size_t>(H_DIM) * 8192 * sizeof(uint8_t));
            layout.add(p + "wo_fp8_s", static_cast<size_t>(H_DIM) * sizeof(float));
            if (is_dense) {
                layout.add(p + "gu_fp8", 32768ULL * H_DIM * sizeof(uint8_t));
                layout.add(p + "gu_fp8_s", 32768ULL * sizeof(float));
                layout.add(p + "dn_fp8", static_cast<size_t>(H_DIM) * 16384 * sizeof(uint8_t));
                layout.add(p + "dn_fp8_s", static_cast<size_t>(H_DIM) * sizeof(float));
            } else {
                layout.add(p + "ep4_w13", ep4_w13_bytes);
                layout.add(p + "ep4_w2", ep4_w2_bytes);
            }
        }
        if (with_dflash) {
            layout.add("dp.df_fc_bf16", static_cast<size_t>(H_DIM) * 20480 * sizeof(uint16_t));
            layout.add("dp.df_fkv_fp8", 10240ULL * H_DIM * sizeof(uint8_t));
            layout.add("dp.df_fkv_s", 10240ULL * sizeof(float));
            for (int di = 0; di < 5; ++di) {
                const std::string dp = "DDF" + std::to_string(di) + ".";
                layout.add(dp + "qkv_fp8", 10240ULL * H_DIM * sizeof(uint8_t));
                layout.add(dp + "qkv_s", 10240ULL * sizeof(float));
                layout.add(dp + "o_fp8", static_cast<size_t>(H_DIM) * 8192 * sizeof(uint8_t));
                layout.add(dp + "o_s", static_cast<size_t>(H_DIM) * sizeof(float));
                layout.add(dp + "sink", static_cast<size_t>(NQ_DP4) * sizeof(uint16_t));
                layout.add(dp + "gu_fp8", 32768ULL * H_DIM * sizeof(uint8_t));
                layout.add(dp + "gu_s", 32768ULL * sizeof(float));
                layout.add(dp + "dn_fp8", static_cast<size_t>(H_DIM) * 16384 * sizeof(uint8_t));
                layout.add(dp + "dn_s", static_cast<size_t>(H_DIM) * sizeof(float));
            }
        }
    }
}

void MiMoV2ModelPackage::bind_weight_arena_pointers(
    int r, void* arena_base, const rt::LamArenaLayout& layout, bool with_dflash, bool with_dp4_ep4) {
    auto& g = gpus_[r];
    const int shard_rows = vocab_size_ / tp_size_;
    g.shard_rows = shard_rows;
    g.nvb = (shard_rows + 127) / 128;
    g.n16_total = g.nvb * 4;

    size_t idx = 0;
    auto next_u16 = [&]() { return layout.ptr_at<uint16_t>(arena_base, idx++); };
    auto next_u8  = [&]() { return layout.ptr_at<uint8_t>(arena_base, idx++); };
    auto next_i8  = [&]() { return layout.ptr_at<int8_t>(arena_base, idx++); };
    auto next_f32 = [&]() { return layout.ptr_at<float>(arena_base, idx++); };
    auto next_u32 = [&]() { return layout.ptr_at<uint32_t>(arena_base, idx++); };

    g.embed_w      = next_u16();
    g.final_norm   = next_u16();
    g.lm_bf16      = next_u16();
    g.lm_bf16_pack = next_u16();
    g.lm_i8_pack   = next_u8();
    g.lm_i8_scale  = next_f32();
    g.lm_fp8       = next_u8();
    g.lm_fp8_s     = next_f32();

    g.layers.resize(NUM_LAYERS);
    for (int lid = 0; lid < NUM_LAYERS; ++lid) {
        auto& lw = g.layers[lid];
        lw.is_dense = (lid == 0);
        lw.is_swa = (hybrid_pattern_[lid] == 1);
        lw.n_qkv_loc = lw.is_swa ? n_qkv_swa_tp_ : n_qkv_full_tp_;

        lw.in_norm   = next_u16();
        lw.post_norm = next_u16();
        lw.wq_p      = next_u8();
        lw.sq        = next_f32();
        lw.wq_fp8    = next_u8();
        lw.wq_fp8_s  = next_f32();
        lw.wo_p      = next_i8();
        lw.wo_s      = next_u16();
        lw.wo_fp8    = next_u8();
        lw.wo_fp8_s  = next_f32();
        if (lw.is_swa) {
            lw.sink = next_u16();
        }
        if (lw.is_dense) {
            lw.w13_p    = next_u8();
            lw.s13      = next_f32();
            lw.gu_fp8   = next_u8();
            lw.gu_fp8_s = next_f32();
            lw.w2_p     = next_u8();
            lw.s2       = next_f32();
            lw.dn_fp8   = next_u8();
            lw.dn_fp8_s = next_f32();
        } else {
            lw.router_w   = next_u16();
            lw.router_w_p = next_u16();
            lw.router_b   = next_f32();
            lw.w13_v14    = next_u8();
            lw.w2_v14     = next_u8();
        }
    }

    if (with_dflash) {
        g.df_fc_bf16      = next_u16();
        g.df_fc_fp8       = next_u8();
        g.df_fc_fp8_s     = next_f32();
        g.df_fc_p         = next_u16();
        g.df_hnorm        = next_u16();
        g.df_norm         = next_u16();
        g.df_flat_kv_p    = next_u16();
        g.df_flat_kv_fp8  = next_u8();
        g.df_flat_kv_fp8_s = next_f32();
        g.df_layers.resize(5);
        for (int i = 0; i < 5; ++i) {
            auto& dl = g.df_layers[i];
            dl.in_norm   = next_u16();
            dl.post_norm = next_u16();
            dl.q_norm    = next_u16();
            dl.k_norm    = next_u16();
            dl.sink      = next_u16();
            dl.qkv_p     = next_u16();
            dl.qkv_fp8   = next_u8();
            dl.qkv_fp8_s = next_f32();
            dl.o_p       = next_i8();
            dl.o_s       = next_u16();
            dl.o_fp8     = next_u8();
            dl.o_fp8_s   = next_f32();
            dl.w13_p     = next_i8();
            dl.s13       = next_u32();
            dl.gu_fp8    = next_u8();
            dl.gu_fp8_s  = next_f32();
            dl.w2_p      = next_i8();
            dl.s2        = next_u16();
            dl.dn_fp8    = next_u8();
            dl.dn_fp8_s  = next_f32();
        }
    }
    if (with_dp4_ep4) {
        g.dp_lm_bf16  = next_u16();
        g.dp_lm_fp8   = next_u8();
        g.dp_lm_fp8_s = next_f32();
        for (int lid = 0; lid < NUM_LAYERS; ++lid) {
            auto& lw = g.layers[lid];
            lw.n_qkv_full = lw.is_swa ? 14848 : 13568;
            lw.dp_wq_fp8   = next_u8();
            lw.dp_wq_fp8_s = next_f32();
            if (lw.is_swa) lw.dp_sink = next_u16();
            lw.dp_wo_fp8   = next_u8();
            lw.dp_wo_fp8_s = next_f32();
            if (lw.is_dense) {
                lw.dp_gu_fp8   = next_u8();
                lw.dp_gu_fp8_s = next_f32();
                lw.dp_dn_fp8   = next_u8();
                lw.dp_dn_fp8_s = next_f32();
            } else {
                lw.ep4_w13_v14 = next_u8();
                lw.ep4_w2_v14  = next_u8();
            }
        }
        if (with_dflash) {
            g.dp_df_fc_bf16       = next_u16();
            g.dp_df_flat_kv_fp8   = next_u8();
            g.dp_df_flat_kv_fp8_s = next_f32();
            for (int di = 0; di < 5; ++di) {
                auto& dl = g.df_layers[di];
                dl.dp_qkv_fp8   = next_u8();
                dl.dp_qkv_fp8_s = next_f32();
                dl.dp_o_fp8     = next_u8();
                dl.dp_o_fp8_s   = next_f32();
                dl.dp_sink      = next_u16();
                dl.dp_gu_fp8    = next_u8();
                dl.dp_gu_fp8_s  = next_f32();
                dl.dp_dn_fp8    = next_u8();
                dl.dp_dn_fp8_s  = next_f32();
            }
        }
    }
    if (idx != layout.entries().size()) {
        throw std::runtime_error("LamArenaLayout bind index mismatch");
    }
}

void MiMoV2ModelPackage::allocate_runtime_buffers_and_kv() {
    max_pos_ = std::max(cfg_.max_seq_len + 256, 32768);
    if (cfg_.kv_pool_tokens <= 0) {
        // Auto-size KV token pool from post-weight free VRAM (reserving 24 GiB headroom for runtime scratch/HIP graphs/workspaces).
        size_t min_free = SIZE_MAX, tot_b = 0;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            size_t f = 0, t = 0;
            if (hipMemGetInfo(&f, &t) == hipSuccess) {
                min_free = std::min(min_free, f);
                tot_b = t;
            }
        }
        (void)hipSetDevice(0);
        const size_t kv_elem_b = kv_fp8_ ? 1ULL : 2ULL;
        const bool want_dp = cfg_.enable_dp4_ep4;
        const size_t swa_bytes_fixed = swa_ring_pool_
            ? static_cast<size_t>(swa_total_slots_) * 39ULL * (HEAD_DIM + V_HEAD_DIM) *
                  (nkv_swa_tp_ * kv_elem_b + (want_dp ? static_cast<size_t>(NKV_SWA_DP4) * 2ULL : 0ULL))
            : 0ULL;
        const size_t bytes_per_tok =
            9ULL * (HEAD_DIM + V_HEAD_DIM) * (nkv_full_tp_ * kv_elem_b + (want_dp ? static_cast<size_t>(NKV_FULL_DP4) * 2ULL : 0ULL)) +
            (swa_ring_pool_ ? 0ULL : 39ULL * (HEAD_DIM + V_HEAD_DIM) * (nkv_swa_tp_ * kv_elem_b + (want_dp ? static_cast<size_t>(NKV_SWA_DP4) * 2ULL : 0ULL))) +
            (has_dflash_ ? 5ULL * 2ULL * 128ULL * (nkv_df_tp_ * 2ULL + (want_dp ? 8ULL * 2ULL : 0ULL)) : 0ULL);
        const size_t reserve_b = 28ULL * 1024ULL * 1024ULL * 1024ULL + swa_bytes_fixed;
        const size_t avail_b = (min_free != SIZE_MAX && min_free > reserve_b) ? (min_free - reserve_b) : 0ULL;
        const size_t raw_toks = (bytes_per_tok > 0) ? (avail_b / bytes_per_tok) : 65536ULL;
        const int auto_toks = static_cast<int>(std::clamp<size_t>((raw_toks / 4096ULL) * 4096ULL, 65536ULL, 4194304ULL));
        cfg_.kv_pool_tokens = auto_toks;
        if (!swa_ring_pool_) swa_total_slots_ = auto_toks;
        std::fprintf(stderr, "[laminar] Auto-sized KV pool: %d tokens (%.1f GiB/GPU free post-weights, %zu B/tok, total=%.1f GiB/GPU)\n",
                     auto_toks, (min_free != SIZE_MAX ? min_free : 0ULL) / (1024.0 * 1024.0 * 1024.0),
                     bytes_per_tok, tot_b / (1024.0 * 1024.0 * 1024.0));
    }
    const int kv_cap = cfg_.kv_pool_tokens;
    const int offset_count = std::max(520, cfg_.max_num_seqs + 8);
    const int max_batch = std::max(DP4_MAX_LOCAL_B, cfg_.max_num_seqs);
    const int shard_rows = vocab_size_ / tp_size_;
    const size_t mq_ipc_b = aql_->moear_ipc_bytes();
    const size_t xo_ipc_b = aql_->xgpu_o_ipc_bytes();
    const size_t dh_ipc_b = aql_->draft_head_ipc_bytes();
    const size_t dh_part_b = aql_->draft_head_part_bytes();
    const size_t pfar_ipc_b = aql_->prefill_ar_ipc_bytes();

    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        g.rank = r;

        g.mq_ipc_buf = g_alloc<uint8_t>(mq_ipc_b, g.allocs, true, st);
        g.xo_ipc_buf = g_alloc<uint8_t>(xo_ipc_b, g.allocs, true, st);
        g.dh_ipc_buf = g_alloc<uint8_t>(dh_ipc_b, g.allocs, true, st);
        g.pfar_ipc_buf = g_alloc<uint8_t>(pfar_ipc_b, g.allocs, true, st);
        g.pfar_ctl = g_alloc<uint32_t>(64, g.allocs, true, st);
        g.bulk_pfar_ipc_buf = g_alloc<uint8_t>(pfar_ipc_b, g.allocs, true, st);
        g.bulk_pfar_ctl = g_alloc<uint32_t>(64, g.allocs, true, st);
        mq_ipc_ptrs_[r] = g.mq_ipc_buf;
        xo_ipc_ptrs_[r] = g.xo_ipc_buf;
        dh_ipc_ptrs_[r] = g.dh_ipc_buf;
        pfar_ipc_ptrs_[r] = g.pfar_ipc_buf;
        bulk_pfar_ipc_ptrs_[r] = g.bulk_pfar_ipc_buf;
        // MoearQkv workspace (exact sizes including rotary tail!)
        g.mq_q_act = g_alloc<uint8_t>(2ULL * 512 * H_DIM, g.allocs);
        g.mq_s_act = g_alloc<float>(2ULL * 512 * 32, g.allocs);
        g.mq_ss_buf = g_alloc<float>(2ULL * 512 * 32 + 2ULL * 40 * 512 * 16, g.allocs);
        g.mq_ch_ready = g_alloc<uint32_t>(2 * 32 * 32 + 2 * 140 * 32, g.allocs, true, st);
        g.mq_ctl = g_alloc<uint32_t>(64, g.allocs, true, st);
        uint32_t one = 1;
        (void)hipMemcpyAsync(g.mq_ctl, &one, 4, hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.pfar_ctl, &one, 4, hipMemcpyHostToDevice, st);

        // VerifyAttn workspace
        (void)hipMemcpyAsync(g.bulk_pfar_ctl, &one, 4, hipMemcpyHostToDevice, st);
        g.va_part_o = g_alloc<float>(static_cast<size_t>(MAX_BS_X_SPLITS) * 16 * nq_tp_ * 128, g.allocs);
        g.va_part_ml = g_alloc<float>(static_cast<size_t>(MAX_BS_X_SPLITS) * 16 * nq_tp_ * 2, g.allocs);
        g.va_done_cnt = g_alloc<uint32_t>(4 * 16 * (16 + MAX_BS_X_SPLITS * 16), g.allocs, true);

        // XgpuO workspace
        g.xo_ss_buf = g_alloc<float>(2 * 512 * 32, g.allocs, true);
        g.xo_ss_tag = g_alloc<uint32_t>(2 * 512 * 32, g.allocs, true);
        g.xo_ctl = g_alloc<uint32_t>(64, g.allocs, true, st);
        (void)hipMemcpyAsync(g.xo_ctl, &one, 4, hipMemcpyHostToDevice, st);
        g.xo_qkv_head_buf = g_alloc<float>(64 * 16 * 128, g.allocs, true);
        g.xo_qkv_cnt = g_alloc<uint32_t>(64 * 32, g.allocs, true);
        g.xo_router_part = g_alloc<float>(2 * 16 * 256, g.allocs, true);
        g.xo_router_flags = g_alloc<uint32_t>(256 * 16, g.allocs, true);

        // Dense & Draft MLP workspaces
        g.dm_xq = g_alloc<uint8_t>(16, g.allocs);
        g.dm_xs = g_alloc<float>(16, g.allocs);
        g.dm_inter = g_alloc<uint16_t>(144ULL * (dense_inter_tp_ + 64), g.allocs);
        g.dm_aq = g_alloc<uint8_t>(16, g.allocs);
        g.dm_as = g_alloc<float>(16, g.allocs);

        g.dfm_xq = g_alloc<uint8_t>(16, g.allocs);
        g.dfm_xs = g_alloc<float>(16, g.allocs);
        g.dfm_inter = g_alloc<uint16_t>(128ULL * (dense_inter_tp_ + 64), g.allocs);
        g.dfm_aq = g_alloc<uint8_t>(16, g.allocs);
        g.dfm_as = g_alloc<float>(16, g.allocs);
        g.dfm_rdy_x = g_alloc<uint32_t>(128 * 32, g.allocs, true);
        g.dfm_rdy_inter = g_alloc<uint32_t>(128 * 32, g.allocs, true);
        g.dfm_rdy_a = g_alloc<uint32_t>(128 * 32, g.allocs, true);

        // MXFP4 MoE workspace (sized for M=8192 half-chunks of 16K 2-microbatch overlapped prefill!)
        int ws_rows = MAX_MOE_V17_ROWS;
        int max_t_ws = 256 + (ws_rows * 8) / 16 + 1;
        g.moe_ids = g_alloc<int32_t>(ws_rows * 8, g.allocs);
        g.moe_tw = g_alloc<float>(ws_rows * 8, g.allocs);
        g.moe_router_part = g_alloc<float>(4 * ws_rows * 256, g.allocs);
        g.moe_down_buf = g_alloc<uint16_t>(static_cast<size_t>(1024) * 8 * H_DIM, g.allocs);
        g.moe_out_buf = g_alloc<uint16_t>(static_cast<size_t>(ws_rows) * H_DIM, g.allocs);
        g.moe_xq_v14 = g_alloc<uint32_t>(16 * (H_DIM / 4), g.allocs);
        g.moe_xs_v14 = g_alloc<float>(16 * (H_DIM / 128), g.allocs);
        g.moe_inter_q_v14 = g_alloc<uint32_t>(16 * 8 * (moe_inter_tp_ / 4), g.allocs);
        g.moe_inter_s_v14 = g_alloc<float>(16 * 8 * (moe_inter_tp_ / 32), g.allocs);
        g.moe_grp_exp = g_alloc<int32_t>(256, g.allocs);
        g.moe_grp_cnt = g_alloc<int32_t>(256, g.allocs);
        g.moe_grp_slots = g_alloc<int32_t>(256 * 16, g.allocs);
        g.moe_num_grps = g_alloc<int32_t>(1, g.allocs);
        g.moe_xq_v17 = g_alloc<uint32_t>(static_cast<size_t>(ws_rows) * (H_DIM / 4), g.allocs);
        g.moe_xs_v17 = g_alloc<float>(static_cast<size_t>(ws_rows) * (H_DIM / 128), g.allocs);
        g.moe_xq_v17_b = g_alloc<uint32_t>(static_cast<size_t>(ws_rows) * (H_DIM / 4), g.allocs);
        g.moe_xs_v17_b = g_alloc<float>(static_cast<size_t>(ws_rows) * (H_DIM / 128), g.allocs);
        g.moe_inter_q_v17 = g_alloc<uint32_t>(static_cast<size_t>(ws_rows) * 8 * (moe_inter_tp_ / 4), g.allocs);
        g.moe_inter_s_v17 = g_alloc<float>(static_cast<size_t>(ws_rows) * 8 * (moe_inter_tp_ / 32), g.allocs);
        g.moe_v17_sorted_slots = g_alloc<int32_t>(static_cast<size_t>(ws_rows) * 8, g.allocs);
        g.moe_v17_tile_exp = g_alloc<int32_t>(max_t_ws, g.allocs);
        g.moe_v17_tile_beg = g_alloc<int32_t>(max_t_ws, g.allocs);
        g.moe_v17_tile_cnt = g_alloc<int32_t>(max_t_ws, g.allocs);
        g.moe_v17_exp_cnt = g_alloc<int32_t>(256, g.allocs, true);
        g.moe_v17_exp_off = g_alloc<int32_t>(256, g.allocs);
        g.moe_v17_num_tiles = g_alloc<int32_t>(1, g.allocs);
        g.moe_v17_acc_f32 = g_alloc<float>(static_cast<size_t>(ws_rows) * H_DIM, g.allocs, true);
        g.moe_v17_acc_f32_b = g_alloc<float>(static_cast<size_t>(ws_rows) * H_DIM, g.allocs, true);
        // Dedicated SpatialBulk MoE & DFlash ctx scratch (100% isolated from TP4 bs=2..32 Mega-Graph!)
        g.bulk_moe_ids = g_alloc<int32_t>(ws_rows * 8, g.allocs);
        g.bulk_moe_tw = g_alloc<float>(ws_rows * 8, g.allocs);
        g.bulk_moe_router_part = g_alloc<float>(4 * ws_rows * 256, g.allocs);
        g.bulk_moe_xq_v17 = g_alloc<uint32_t>(static_cast<size_t>(ws_rows) * (H_DIM / 4), g.allocs);
        g.bulk_moe_xs_v17 = g_alloc<float>(static_cast<size_t>(ws_rows) * (H_DIM / 128), g.allocs);
        g.bulk_moe_inter_q_v17 = g_alloc<uint32_t>(static_cast<size_t>(ws_rows) * 8 * (moe_inter_tp_ / 4), g.allocs);
        g.bulk_moe_inter_s_v17 = g_alloc<float>(static_cast<size_t>(ws_rows) * 8 * (moe_inter_tp_ / 32), g.allocs);
        g.bulk_moe_sorted_slots = g_alloc<int32_t>(static_cast<size_t>(ws_rows) * 8, g.allocs);
        g.bulk_moe_tile_exp = g_alloc<int32_t>(max_t_ws, g.allocs);
        g.bulk_moe_tile_beg = g_alloc<int32_t>(max_t_ws, g.allocs);
        g.bulk_moe_tile_cnt = g_alloc<int32_t>(max_t_ws, g.allocs);
        g.bulk_moe_exp_cnt = g_alloc<int32_t>(256, g.allocs, true);
        g.bulk_moe_exp_off = g_alloc<int32_t>(256, g.allocs);
        g.bulk_moe_num_tiles = g_alloc<int32_t>(1, g.allocs);
        g.bulk_moe_acc_f32 = g_alloc<float>(static_cast<size_t>(ws_rows) * H_DIM, g.allocs, true);
        g.bulk_df_flat_kv = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * df_flat_kv_n_tp_, g.allocs);
        g.pflags = g_alloc<uint32_t>(48 * 4096, g.allocs, true);

        g.lm_bf16_logits = g_alloc<uint16_t>(static_cast<size_t>(1024) * shard_rows, g.allocs);
        g.argmax_vals = g_alloc<float>(1024, g.allocs);
        g.argmax_ids = g_alloc<int32_t>(1024, g.allocs);
        g.dh_part = g_alloc<int64_t>(dh_part_b / 8, g.allocs, true);
        g.dh_ctl = g_alloc<uint32_t>(64, g.allocs, true, st);
        (void)hipMemcpyAsync(g.dh_ctl, &one, 4, hipMemcpyHostToDevice, st);
        g.vdh_ipc_buf = g_alloc<uint8_t>(dh_ipc_b, g.allocs, true, st);
        vdh_ipc_ptrs_[r] = g.vdh_ipc_buf;
        g.vdh_part = g_alloc<int64_t>(dh_part_b / 8, g.allocs, true, st);
        g.vdh_ctl = g_alloc<uint32_t>(64, g.allocs, true, st);
        (void)hipMemcpyAsync(g.vdh_ctl, &one, 4, hipMemcpyHostToDevice, st);
        g.stoch_inv_t = g_alloc<float>(1024, g.allocs);
        g.stoch_draft_toks = g_alloc<int32_t>(1024, g.allocs);
        g.stoch_top_vals = g_alloc<float>(1024 * 64, g.allocs);
        g.stoch_top_ids = g_alloc<int32_t>(1024 * 64, g.allocs);
        g.stoch_stats = g_alloc<float>(1024 * 4, g.allocs);
        g.tv_hidden = g_alloc<uint16_t>(16 * H_DIM, g.allocs);
        g.tv_pred_ids = g_alloc<int64_t>(16, g.allocs, true);
        // W8A16 Targeted INT8->BF16 bit-exact verify head + L0 DFlash prob pre-trim buffers
        const int nvb_loc = (shard_rows + 127) / 128;
        const size_t tv_ipc_b = aql_->tv_i8_ipc_bytes();
        g.lm_tv_meta = g_alloc<float>(static_cast<size_t>(nvb_loc) * 128 * 4, g.allocs, true);
        g.tv_ipc_buf = g_alloc<uint8_t>(tv_ipc_b, g.allocs, true);
        tv_ipc_ptrs_[r] = g.tv_ipc_buf;
        g.tv_xq_pack = g_alloc<uint8_t>(8ULL * 4224, g.allocs, true);
        g.tv_meta = g_alloc<uint8_t>(8ULL * 32, g.allocs, true);
        g.tv_part_blk = g_alloc<int32_t>(static_cast<size_t>(8) * (nvb_loc * 2) * 4, g.allocs, true);
        g.tv_tp_out = g_alloc<uint64_t>(16, g.allocs, true);
        g.tv_ctl = g_alloc<uint32_t>(64, g.allocs, true, st);
        (void)hipMemcpyAsync(g.tv_ctl, &one, 4, hipMemcpyHostToDevice, st);
        g.dflash_valid_rows = g_alloc<int32_t>(1, g.allocs, true, st);
        int32_t init_vr = 8;
        (void)hipMemcpyAsync(g.dflash_valid_rows, &init_vr, 4, hipMemcpyHostToDevice, st);
        g.edh_ipc_buf = g_alloc<uint8_t>(dh_ipc_b, g.allocs, true, st);
        edh_ipc_ptrs_[r] = g.edh_ipc_buf;
        g.edh_part = g_alloc<int64_t>(dh_part_b / 8, g.allocs, true, st);
        g.edh_ctl = g_alloc<uint32_t>(64, g.allocs, true, st);
        (void)hipMemcpyAsync(g.edh_ctl, &one, 4, hipMemcpyHostToDevice, st);

        // RoPE tables
        g.cs_full = g_alloc<uint16_t>(static_cast<size_t>(max_pos_) * 64, g.allocs);
        g.cs_swa = g_alloc<uint16_t>(static_cast<size_t>(max_pos_) * 64, g.allocs);
        gpu::build_rope_cache_bf16(g.cs_full, max_pos_, 64, 10000000.0, st);
        gpu::build_rope_cache_bf16(g.cs_swa, max_pos_, 64, 10000.0, st);

        // KV Cache Slabs (9 Full + 39 SWA [fixed circular ring if enabled!] + 5 DFlash)
        const size_t kv_elem_b = kv_fp8_ ? 1ULL : 2ULL;
        for (int i = 0; i < 9; ++i) {
            g.k_full[i] = g_alloc<uint8_t>(static_cast<size_t>(kv_cap) * nkv_full_tp_ * HEAD_DIM * kv_elem_b, g.allocs, true);
            g.v_full[i] = g_alloc<uint8_t>(static_cast<size_t>(kv_cap) * nkv_full_tp_ * V_HEAD_DIM * kv_elem_b, g.allocs, true);
        }
        const size_t swa_slots = static_cast<size_t>(swa_total_slots_);
        for (int i = 0; i < 39; ++i) {
            g.k_swa[i] = g_alloc<uint8_t>(swa_slots * nkv_swa_tp_ * HEAD_DIM * kv_elem_b, g.allocs, true);
            g.v_swa[i] = g_alloc<uint8_t>(swa_slots * nkv_swa_tp_ * V_HEAD_DIM * kv_elem_b, g.allocs, true);
        }
        for (int i = 0; i < 5; ++i) {
            g.df_k[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * nkv_df_tp_ * 128, g.allocs, true);
            g.df_v[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * nkv_df_tp_ * 128, g.allocs, true);
        }
        // Express AQL solo metadata buffers
        g.req_to_token = g_alloc<int32_t>(max_pos_, g.allocs, true);
        g.req_pool_idx = g_alloc<int64_t>(1, g.allocs, true);
        g.prefix_lens = g_alloc<int64_t>(1, g.allocs, true);
        g.new_seq_lens = g_alloc<int64_t>(1, g.allocs, true);
        g.accept_lens = g_alloc<int32_t>(1, g.allocs, true);
        g.accept_index = g_alloc<int32_t>(16, g.allocs, true);
        g.bonus_tokens = g_alloc<int64_t>(1, g.allocs, true);
        g.draft_ids = g_alloc<int64_t>(16, g.allocs, true);
        g.cand_tokens = g_alloc<int64_t>(16, g.allocs, true);
        g.block_ids = g_alloc<int64_t>(16, g.allocs, true);
        g.draft_next = g_alloc<int64_t>(16, g.allocs, true);
        g.positions = g_alloc<int64_t>(16, g.allocs, true);
        g.locations = g_alloc<int64_t>(16, g.allocs, true);
        g.locations_i32 = g_alloc<int32_t>(16, g.allocs, true);
        g.swa_locations = g_alloc<int64_t>(16, g.allocs, true);
        g.swa_ring_base = g_alloc<int64_t>(1, g.allocs, true);
        g.df_pos = g_alloc<int64_t>(16, g.allocs, true);
        g.df_loc = g_alloc<int64_t>(16, g.allocs, true);
        g.df_loc_i32 = g_alloc<int32_t>(16, g.allocs, true);
        g.df_ctx_pos = g_alloc<int64_t>(16, g.allocs, true);
        g.df_ctx_loc = g_alloc<int64_t>(16, g.allocs, true);
        g.qo_indptr = g_alloc<int32_t>(2, g.allocs, true, st);
        int32_t qo_init[2] = {0, 8};
        (void)hipMemcpyAsync(g.qo_indptr, qo_init, 8, hipMemcpyHostToDevice, st);
        g.kv_indptr = g_alloc<int32_t>(2, g.allocs, true);
        g.kv_indices = g_alloc<int32_t>(max_pos_, g.allocs, true);
        g.win_kv_indptr = g_alloc<int32_t>(2, g.allocs, true);
        g.win_kv_indices = g_alloc<int32_t>(256, g.allocs, true);
        g.win_kv_offsets = g_alloc<int32_t>(1, g.allocs, true);
        g.df_kv_indptr = g_alloc<int32_t>(2, g.allocs, true);
        g.df_kv_indices = g_alloc<int32_t>(max_pos_, g.allocs, true);
        g.df_sel_idx = g_alloc<int32_t>(15, g.allocs);
        int32_t sel_init[15] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        (void)hipMemcpyAsync(g.df_sel_idx, sel_init, sizeof(sel_init), hipMemcpyHostToDevice, st);
        g.draft_next_2 = g_alloc<int64_t>(8, g.allocs, true);
        g.block_ids_2 = g_alloc<int64_t>(8, g.allocs, true);
        g.df_pos_2 = g_alloc<int64_t>(8, g.allocs, true);
        g.df_loc_2 = g_alloc<int64_t>(8, g.allocs, true);
        g.df_loc_i32_2 = g_alloc<int32_t>(8, g.allocs, true);
        g.df_qo_indptr = g_alloc<int32_t>(2, g.allocs, true, st);
        int32_t df_qo_init[2] = {0, 8};
        (void)hipMemcpyAsync(g.df_qo_indptr, df_qo_init, 8, hipMemcpyHostToDevice, st);
        g.df_kv_indptr_2 = g_alloc<int32_t>(2, g.allocs, true);
        // Dynamic prefill/decode staging buffers (supports up to 16K prefill AND bs=64 decode!)
        g.dyn_tok_ids = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.dyn_pos = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.dyn_loc = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.dyn_swa_loc = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.dyn_swa_loc_i32 = g_alloc<int32_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.pf_contig_idx = g_alloc<int32_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.pf_prefix_slots = g_alloc<int32_t>(static_cast<size_t>(max_pos_) * 2, g.allocs);
        g.pf_prefix_dst = g_alloc<int32_t>(static_cast<size_t>(max_pos_) * 2, g.allocs);
        g.dyn_kv_slots = g_alloc<int32_t>(static_cast<size_t>(cfg_.max_seq_len) * max_batch, g.allocs);
        g.dyn_kv_offsets = g_alloc<int32_t>(offset_count, g.allocs);
        g.dyn_q_offsets = g_alloc<int32_t>(offset_count, g.allocs);
        g.dyn_swa_slots = g_alloc<int32_t>(static_cast<size_t>(max_batch) * std::max(256, sliding_window_ + 16), g.allocs);
        g.dyn_swa_offsets = g_alloc<int32_t>(offset_count, g.allocs);
        g.dyn_loc_i32 = g_alloc<int32_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.lm_logits_shard = g_alloc<float>(static_cast<size_t>(1024) * shard_rows, g.allocs);
        // Activations (up to 16K prefill + bs=64x8=512 batched DFlash!)
        g.resid_a = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.resid_b = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.norm_buf = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.q_buf = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * nq_tp_ * HEAD_DIM, g.allocs);
        g.attn_out = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * nq_tp_ * V_HEAD_DIM, g.allocs);
        g.dense_out = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.dense_gu_tmp = g_alloc<uint16_t>(static_cast<size_t>(MAX_MOE_V17_ROWS) * 2 * dense_inter_tp_, g.allocs);
        g.aux_cat = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * 5 * H_DIM, g.allocs);
        g.df_ctx_h = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.df_flat_kv = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * df_flat_kv_n_tp_, g.allocs);
        g.df_emb = g_alloc<uint16_t>(512ULL * H_DIM, g.allocs);
        g.df_h = g_alloc<uint16_t>(512ULL * H_DIM, g.allocs);
        g.df_res = g_alloc<uint16_t>(512ULL * H_DIM, g.allocs);
        g.df_qkv_tmp = g_alloc<uint16_t>(512ULL * df_qkv_n_tp_, g.allocs);
        g.df_q = g_alloc<uint16_t>(512ULL * nq_tp_ * 128, g.allocs);
        g.df_attn = g_alloc<uint16_t>(512ULL * nq_tp_ * 128, g.allocs);
        g.out_hist = g_alloc<int64_t>(128 * 16, g.allocs, true);
        g.acc_hist = g_alloc<int32_t>(128, g.allocs, true);
        g.step_cnt = g_alloc<int32_t>(1, g.allocs, true);

        // 16K 2-Microbatch Overlapped Prefill Scratch + Sync Events (5120 width for DFlash fc FP8!)
        g.pf_x_fp8 = g_alloc<uint8_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * std::max(H_DIM, df_fc_k_tp_), g.allocs);
        g.pf_x_fp8_s = g_alloc<float>(MAX_PREFILL_CHUNK, g.allocs);
        g.pf_norm0_fp8 = g_alloc<uint8_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_norm0_fp8_s = g_alloc<float>(MAX_PREFILL_CHUNK, g.allocs);
        g.pf_norm1_fp8 = g_alloc<uint8_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_norm1_fp8_s = g_alloc<float>(MAX_PREFILL_CHUNK, g.allocs);
        g.pf_qkv = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * n_qkv_swa_tp_, g.allocs);
        g.pf_o_tmp = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_res0 = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_res1 = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_norm0 = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_ffn_in = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_res_attn = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_moe_out = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_k_contig = g_alloc<uint16_t>(static_cast<size_t>(max_pos_) * nkv_swa_tp_ * HEAD_DIM, g.allocs);
        g.pf_v_contig = g_alloc<uint16_t>(static_cast<size_t>(max_pos_) * nkv_swa_tp_ * V_HEAD_DIM, g.allocs);
        (void)hipEventCreateWithFlags(&g.ev_oa, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ob, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ar_oa, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ar_ob, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ma, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_mb, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ar_ma, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ar_mb, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_bulk_slice_done, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_bulk_phase_a_done, hipEventDisableTiming);
        // Dedicated Zero-Save Express AQL buffers (~4 MB/GPU, 100% isolated from Bulk Prefill, sized 16 for M16!)
        g.exp_resid_a = g_alloc<uint16_t>(16ULL * H_DIM, g.allocs);
        g.exp_resid_b = g_alloc<uint16_t>(16ULL * H_DIM, g.allocs);
        g.exp_norm_buf = g_alloc<uint16_t>(16ULL * H_DIM, g.allocs);
        g.exp_q_buf = g_alloc<uint16_t>(16ULL * nq_tp_ * HEAD_DIM, g.allocs);
        g.exp_attn_out = g_alloc<uint16_t>(16ULL * nq_tp_ * V_HEAD_DIM, g.allocs);
        g.exp_dense_out = g_alloc<uint16_t>(16ULL * H_DIM, g.allocs);
        g.exp_aux_cat = g_alloc<uint16_t>(16ULL * 5 * H_DIM, g.allocs);
        g.exp_df_ctx_h = g_alloc<uint16_t>(16ULL * H_DIM, g.allocs);
        g.exp_df_flat_kv = g_alloc<uint16_t>(16ULL * df_flat_kv_n_tp_, g.allocs);
        g.exp_df_emb = g_alloc<uint16_t>(16ULL * H_DIM, g.allocs);
        g.exp_df_h = g_alloc<uint16_t>(16ULL * H_DIM, g.allocs);
        g.exp_df_res = g_alloc<uint16_t>(16ULL * H_DIM, g.allocs);
        g.exp_df_q = g_alloc<uint16_t>(16ULL * nq_tp_ * 128, g.allocs);
        g.exp_df_attn = g_alloc<uint16_t>(16ULL * nq_tp_ * 128, g.allocs);
        g.exp_moe_ids = g_alloc<int32_t>(16 * 8, g.allocs);
        g.exp_moe_tw = g_alloc<float>(16 * 8, g.allocs);
        g.exp_moe_down_buf = g_alloc<uint16_t>(16ULL * 8 * H_DIM, g.allocs);
        // Dedicated Bulk Prefill persistent state (isolated from Batched Decode + Express AQL -> ZERO D2D save/restore!)
        g.bulk_q_buf = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * nq_tp_ * HEAD_DIM, g.allocs);
        g.bulk_attn_out = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * nq_tp_ * V_HEAD_DIM, g.allocs);
        g.bulk_aux_cat = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * 5 * H_DIM, g.allocs);
        g.bulk_tok_ids = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.bulk_pos = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.bulk_loc = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.bulk_swa_loc = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.bulk_kv_slots = g_alloc<int32_t>(static_cast<size_t>(cfg_.max_seq_len) * 64, g.allocs);
        g.bulk_q_offsets = g_alloc<int32_t>(offset_count, g.allocs);
        g.bulk_kv_offsets = g_alloc<int32_t>(offset_count, g.allocs);
        g.bulk_x_fp8 = g_alloc<uint8_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * std::max(H_DIM, df_fc_k_tp_), g.allocs);
        g.bulk_x_fp8_s = g_alloc<float>(MAX_PREFILL_CHUNK, g.allocs);
        g.bulk_qkv = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * n_qkv_swa_tp_, g.allocs);
        g.bulk_o_tmp = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.bulk_dense_gu_tmp = g_alloc<uint16_t>(static_cast<size_t>(MAX_MOE_V17_ROWS) * 2 * dense_inter_tp_, g.allocs);
        // Batched DFlash & Piggyback staging buffers
        g.batch_df_sel_idx = g_alloc<int32_t>(512, g.allocs);
        g.batch_df_next = g_alloc<int64_t>(512, g.allocs);
        g.batch_df_pos = g_alloc<int64_t>(512, g.allocs);
        g.batch_df_loc = g_alloc<int64_t>(512, g.allocs);
        g.batch_df_loc_i32 = g_alloc<int32_t>(512, g.allocs);
        // Persistent GPU-Resident Batched Speculative Engine buffers (bs=1..64)
        g.br_req_to_token = g_alloc<int32_t>(static_cast<size_t>(64) * max_pos_, g.allocs, true);
        g.br_prefix_lens = g_alloc<int32_t>(64, g.allocs, true);
        g.br_cand_tokens = g_alloc<int32_t>(64 * 8, g.allocs, true);
        g.br_sp = g_alloc<gpu::GpuSamplingParam>(64, g.allocs, true);
        g.br_active_b = g_alloc<int32_t>(1, g.allocs, true);
        g.br_valid_rows = g_alloc<int32_t>(1, g.allocs, true);
        g.br_swa_ring_bases = g_alloc<int32_t>(64, g.allocs, true);
        g.br_step_idx = g_alloc<int32_t>(1, g.allocs, true);
        g.br_ipc_buf = g_alloc<uint8_t>(gpu::batch_verify_ipc_bytes(tp_size_), g.allocs, true, st);
        br_ipc_ptrs_[r] = g.br_ipc_buf;
        g.br_ctl = g_alloc<uint32_t>(64, g.allocs, true, st);
        uint32_t br_one = 1u;
        (void)hipMemcpyAsync(g.br_ctl, &br_one, 4, hipMemcpyHostToDevice, st);
        g.br_ring_acc_lens = g_alloc<int32_t>(MAX_GPU_BURST * 64, g.allocs, true);
        g.br_ring_tokens = g_alloc<int32_t>(MAX_GPU_BURST * 64 * 8, g.allocs, true);
        g.br_final_drafts = g_alloc<int32_t>(64 * 7, g.allocs, true);
        g.br_ep_hist = g_alloc<float>(64 * kMaxGpus, g.allocs, true);
        g.br_hot_mask = g_alloc<uint64_t>(64 * 4, g.allocs, true);
        (void)hipEventCreateWithFlags(&g.br_done_ev, hipEventDisableTiming);
        const int bm_stride = (vocab_size_ + 31) / 32;
        g.lt_rows = g_alloc<gpu::GpuLogitRowTransform>(1024, g.allocs);
        g.lt_bitmasks_cap = static_cast<size_t>(512) * static_cast<size_t>(bm_stride);
        (void)hipMalloc(&g.lt_bitmasks, g.lt_bitmasks_cap * sizeof(int32_t));
        g.lt_pen_cap = 262144ULL;
        (void)hipMalloc(&g.lt_pen_ids, g.lt_pen_cap * sizeof(int32_t));
        (void)hipMalloc(&g.lt_pen_cnts, g.lt_pen_cap * sizeof(int32_t));
        g.lt_bias_cap = 16384ULL;
        (void)hipMalloc(&g.lt_bias_ids, g.lt_bias_cap * sizeof(int32_t));
        (void)hipMalloc(&g.lt_bias_vals, g.lt_bias_cap * sizeof(float));
        g.pb_pf_kv_slots = g_alloc<int32_t>(static_cast<size_t>(cfg_.max_seq_len) * 16, g.allocs);
        g.pb_pf_q_offsets = g_alloc<int32_t>(64, g.allocs);
        g.pb_pf_kv_offsets = g_alloc<int32_t>(64, g.allocs);
        (void)hipStreamSynchronize(nullptr);
    }
    // Pinned host control & output ring buffers (eliminates ALL pageable hipMemcpyAsync!)
    {
        auto alloc_pinned = [](auto*& ptr, size_t count) {
            void* raw = nullptr;
            if (hipHostMalloc(&raw, count * sizeof(*ptr), hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess || !raw) {
                throw std::runtime_error("hipHostMalloc failed for pinned batch staging buffer");
            }
            ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(raw);
            std::memset(ptr, 0, count * sizeof(*ptr));
        };
        alloc_pinned(pinned_batch_.prefix_lens, tp_size_ * 64);
        alloc_pinned(pinned_batch_.swa_ring_bases, tp_size_ * 64);
        alloc_pinned(pinned_batch_.cand_tokens, tp_size_ * 64 * 8);
        alloc_pinned(pinned_batch_.sp, tp_size_ * 64);
        alloc_pinned(pinned_batch_.active_b, tp_size_);
        alloc_pinned(pinned_batch_.step_zero, 1);
        pinned_batch_.slot_stage_cap = static_cast<size_t>(max_pos_) * tp_size_;
        alloc_pinned(pinned_batch_.slot_stage, pinned_batch_.slot_stage_cap);
        alloc_pinned(pinned_batch_.ring_acc_lens, tp_size_ * static_cast<size_t>(MAX_GPU_BURST) * 64);
        alloc_pinned(pinned_batch_.ring_tokens, tp_size_ * static_cast<size_t>(MAX_GPU_BURST) * 64 * 8);
        alloc_pinned(pinned_batch_.final_drafts, tp_size_ * 64 * 7);
        alloc_pinned(pinned_batch_.ep_hist, tp_size_ * 64 * kMaxGpus);
        alloc_pinned(pinned_batch_.hot_mask, tp_size_ * 64 * 4);
        alloc_pinned(pinned_batch_.solo_step_cnt, 1);
        alloc_pinned(pinned_batch_.solo_acc_hist, 128);
        alloc_pinned(pinned_batch_.solo_out_hist, 128 * 16);
        alloc_pinned(pinned_batch_.solo_draft_next, 16);
        alloc_pinned(pinned_batch_.solo_draft_next_2, 8);
    }
}

void MiMoV2ModelPackage::print_vram_audit(const char* load_mode, double load_sec, double disk_gbs) const {
    const int shard_rows = vocab_size_ / tp_size_;
    const int nvb = (shard_rows + 127) / 128;
    const double MiB = 1024.0 * 1024.0;

    const size_t b_embed = static_cast<size_t>(vocab_size_) * H_DIM * 2 + H_DIM * 2;
    const size_t b_lm = static_cast<size_t>(shard_rows) * H_DIM * 2 +
                        static_cast<size_t>(nvb) * 128 * H_DIM * 2 +
                        static_cast<size_t>(nvb) * 128 * H_DIM +
                        static_cast<size_t>(nvb) * 128 * 4 +
                        static_cast<size_t>(shard_rows) * H_DIM +
                        static_cast<size_t>(shard_rows) * 4;
    size_t b_attn = 0;
    for (int lid = 0; lid < NUM_LAYERS; ++lid) {
        const bool is_swa = (hybrid_pattern_[lid] == 1);
        const size_t nqkv = is_swa ? n_qkv_swa_tp_ : n_qkv_full_tp_;
        b_attn += H_DIM * 4 + nqkv * H_DIM * 2 + ((nqkv + 127) / 128) * 32 * 4 + nqkv * 4 +
                  static_cast<size_t>(H_DIM) * o_proj_k_tp_ * 2 + H_DIM * (o_proj_k_tp_ / 128) * 2 + H_DIM * 4 +
                  (is_swa ? nq_tp_ * 2 : 0);
    }
    const size_t gu_rows = 2ULL * dense_inter_tp_;
    const size_t b_dense = gu_rows * H_DIM * 2 + (gu_rows / 128) * 32 * 4 + gu_rows * 4 +
                           static_cast<size_t>(H_DIM) * dense_inter_tp_ * 2 + 32ULL * (dense_inter_tp_ / 128) * 4 + H_DIM * 4;
    const size_t b_router = 47ULL * (static_cast<size_t>(NUM_EXPERTS) * H_DIM * 4 + NUM_EXPERTS * 4);
    const size_t b_moe = 47ULL * (static_cast<size_t>(NUM_EXPERTS) * 2 * moe_inter_tp_ * (2048 + 128) +
                                  static_cast<size_t>(NUM_EXPERTS) * H_DIM * (moe_inter_tp_ / 2 + moe_inter_tp_ / 32));
    const size_t b_dflash = has_dflash_
        ? (static_cast<size_t>(H_DIM) * df_fc_k_tp_ * 5 + H_DIM * 8 +
           static_cast<size_t>(df_flat_kv_n_tp_) * (H_DIM * 3 + 4) +
           5ULL * (H_DIM * 4 + 256 * 2 + nq_tp_ * 2 + static_cast<size_t>(df_qkv_n_tp_) * (H_DIM * 3 + 4) +
                   static_cast<size_t>(H_DIM) * o_proj_k_tp_ * 2 + H_DIM * (o_proj_k_tp_ / 128) * 2 + H_DIM * 4 +
                   gu_rows * H_DIM * 2 + static_cast<size_t>(dense_inter_tp_ / 16) * 32 * 16 * 4 + gu_rows * 4 +
                   static_cast<size_t>(H_DIM) * dense_inter_tp_ * 2 + 256ULL * 8 * 16 * (dense_inter_tp_ / 1024) * 2 + H_DIM * 4))
        : 0;
    const size_t kv_cap = static_cast<size_t>(cfg_.kv_pool_tokens);
    const size_t kv_elem = kv_fp8_ ? 1 : 2;
    const size_t b_kv = ((kv_cap * 9 * nkv_full_tp_ + static_cast<size_t>(swa_total_slots_) * 39 * nkv_swa_tp_) *
                         (HEAD_DIM + V_HEAD_DIM) * kv_elem + kv_cap * 5 * 2 * nkv_df_tp_ * 128 * sizeof(uint16_t));
    const size_t b_dp_kv = dp4_ep4_ready_ ?
        ((kv_cap * 9 * NKV_FULL_DP4 + static_cast<size_t>(swa_total_slots_) * 39 * NKV_SWA_DP4) *
         (HEAD_DIM + V_HEAD_DIM) + (has_dflash_ ? kv_cap * 5 * 2 * 8 * 128 : 0)) * sizeof(uint16_t) : 0;

    size_t vram_free[kMaxGpus]{}, vram_total[kMaxGpus]{};
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipMemGetInfo(&vram_free[r], &vram_total[r]);
    }
    (void)hipSetDevice(0);

    std::fprintf(stderr,
        "[laminar] VRAM Audit (per-GPU, TP%d, mode=%s, load=%.2fs, disk=%.2f GB/s):\n"
        "  Weights single-slab arena : %8.1f MiB (1 hipMalloc/GPU)\n"
        "    - Embed + FinalNorm     : %8.1f MiB\n"
        "    - LM-Head (bf16/i8/fp8) : %8.1f MiB\n"
        "    - 48L Attn QKV+O+Norms  : %8.1f MiB\n"
        "    - L0 Dense MLP (dedup)  : %8.1f MiB (TP shard)\n"
        "    - 47L MoE Routers       : %8.1f MiB\n"
        "    - 47L MXFP4 Experts     : %8.1f MiB (0 MiB peak staging overhead via layer-stream)\n"
        "    - 5L DFlash Draft (dedup): %7.1f MiB (TP shard)\n"
        "  KV Cache (%d toks)        : %8.1f MiB (TP %.1f + DP %.1f)\n",
        tp_size_, load_mode, load_sec, disk_gbs,
        gpus_[0].weight_arena_bytes / MiB,
        b_embed / MiB, b_lm / MiB, b_attn / MiB, b_dense / MiB,
        b_router / MiB, b_moe / MiB, b_dflash / MiB,
        cfg_.kv_pool_tokens, (b_kv + b_dp_kv) / MiB, b_kv / MiB, b_dp_kv / MiB);
    std::fprintf(stderr, "  Live Driver Used VRAM     :");
    for (int r = 0; r < tp_size_; ++r) {
        std::fprintf(stderr, " GPU%d=%.1f MiB", r, (vram_total[r] - vram_free[r]) / MiB);
    }
    std::fputc('\n', stderr);
}

void MiMoV2ModelPackage::load_weights_from_safetensors(const rt::LamArenaLayout& /*layout*/) {
    namespace fs = std::filesystem;
    fs::path root(cfg_.model_path);
    Json idx_json = Json::parse_file((root / "model.safetensors.index.json").string());
    const Json& wmap = idx_json.at("weight_map");

    SafetensorsFile shard0((root / "model_pp0_ep0_shard0.safetensors").string());

    std::string df_dir = resolved_dflash_path();
    std::unique_ptr<SafetensorsFile> df_sf;
    std::vector<uint8_t> mask_emb_bytes;
    if (has_dflash_) {
        df_sf = std::make_unique<SafetensorsFile>((fs::path(df_dir) / "dflash_draft_model.safetensors").string());
        fs::path me_path = fs::path(df_dir) / "mask_embedding.pt";
        if (fs::exists(me_path)) {
            mask_emb_bytes = read_pt_zip_storage_bytes(me_path.string());
            std::fprintf(stderr, "[laminar] Loaded DFlash mask_embedding.pt (%zu bytes) for embed_tokens[%lld]\n",
                         mask_emb_bytes.size(), static_cast<long long>(MASK_TOKEN_ID));
        }
    }

    const int shard_rows = vocab_size_ / tp_size_;
    auto t_nonexp0 = std::chrono::steady_clock::now();

    // Load embeddings, LM-head, 48L non-expert attention/dense/router weights, and 5L DFlash in parallel across all ranks.
    std::array<std::thread, kMaxGpus> rank_threads;
    std::exception_ptr rank_err[kMaxGpus]{};
    for (int r = 0; r < tp_size_; ++r) {
        rank_threads[r] = std::thread([&, r]() {
            try {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];

                // Embed + mask_embedding patch + final norm
                (void)hipMemcpyAsync(g.embed_w, shard0.data("model.embed_tokens.weight"),
                                     static_cast<size_t>(vocab_size_) * H_DIM * 2, hipMemcpyHostToDevice, st);
                if (mask_emb_bytes.size() == H_DIM * 2) {
                    (void)hipMemcpyAsync(g.embed_w + static_cast<size_t>(MASK_TOKEN_ID) * H_DIM,
                                         mask_emb_bytes.data(), H_DIM * 2, hipMemcpyHostToDevice, st);
                }
                (void)hipMemcpyAsync(g.final_norm, shard0.data("model.norm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);

                // LM-head (bf16, bf16_pack, i8_pack+scale without unused tv_meta, fp8+scale)
                const uint8_t* lm_base = shard0.data("lm_head.weight");
                (void)hipMemcpyAsync(g.lm_bf16, lm_base + static_cast<size_t>(r) * shard_rows * H_DIM * 2,
                                     static_cast<size_t>(shard_rows) * H_DIM * 2, hipMemcpyHostToDevice, st);
                ops::pack_lm_head_bf16_gpu(g.lm_bf16, g.lm_bf16_pack, shard_rows, g.nvb, st);
                ops::pack_lm_head_i8_meta_gpu(g.lm_bf16, g.lm_i8_pack, g.lm_i8_scale, nullptr, shard_rows, g.nvb, st);
                gpu::quant_per_token_fp8_fnuz(g.lm_bf16, g.lm_fp8, g.lm_fp8_s, shard_rows, H_DIM, st);

                // Reusable temporary scratch buffers per GPU (eliminates 200+ hipMalloc/hipFree calls!)
                uint8_t* tmp_w = nullptr;
                uint8_t* tmp_fnuz = nullptr;
                float* tmp_s = nullptr;
                uint16_t* tmp_bf16 = nullptr;
                (void)hipMalloc(&tmp_w, (2ULL * dense_inter_tp_) * H_DIM);
                (void)hipMalloc(&tmp_fnuz, (2ULL * dense_inter_tp_) * H_DIM);
                (void)hipMalloc(&tmp_s, (2ULL * dense_inter_tp_ / 128) * 32 * sizeof(float));
                (void)hipMalloc(&tmp_bf16, (2ULL * dense_inter_tp_) * H_DIM * sizeof(uint16_t));
                std::vector<uint16_t> h_col_bf16(static_cast<size_t>(H_DIM) * (has_dflash_ ? df_fc_k_tp_ : o_proj_k_tp_));

                auto load_qkv_shard = [&](const std::string& prefix, LayerWeights& lw) {
                    if (tp_size_ == 8) {
                        // The checkpoint is four chunks, each laid out as [all Q | all K | all V].
                        constexpr int q = 1536, q_blocks = q / 128, cols = H_DIM / 128;
                        const int p4 = r / 2, sub = r % 2;
                        const int n4 = lw.is_swa ? 3712 : 3392;
                        const int s4 = (n4 + 127) / 128;
                        const uint8_t* w4 = shard0.data(prefix + "qkv_proj.weight") + static_cast<size_t>(p4) * n4 * H_DIM;
                        const float* sq4 = reinterpret_cast<const float*>(shard0.data(prefix + "qkv_proj.weight_scale_inv")) + p4 * s4 * cols;
                        constexpr size_t q_bytes = static_cast<size_t>(q) * H_DIM;
                        constexpr size_t q_scales = q_blocks * cols;
                        if (lw.is_swa) {
                            // K and V straddle source block boundaries. Requantize from the original
                            // chunk once for each output format, never from another requantized output.
                            (void)hipMemcpyAsync(tmp_w, w4, static_cast<size_t>(n4) * H_DIM, hipMemcpyHostToDevice, st);
                            (void)hipMemcpyAsync(tmp_s, sq4, s4 * cols * sizeof(float), hipMemcpyHostToDevice, st);
                            gpu::convert_e4m3fn_to_fnuz(tmp_w, tmp_fnuz, static_cast<size_t>(n4) * H_DIM, st);
                            gpu::scale_f32(tmp_s, tmp_s, 2.0f, s4 * cols, st);
                            (void)hipMemcpyAsync(tmp_w, tmp_fnuz + sub * q_bytes, q_bytes, hipMemcpyDeviceToDevice, st);
                            (void)hipMemcpyAsync(lw.sq, tmp_s + sub * q_scales, q_scales * sizeof(float), hipMemcpyDeviceToDevice, st);
                            gpu::requant_fp8_blk128_to_per_row(tmp_w, lw.sq, lw.wq_fp8, lw.wq_fp8_s, q, H_DIM, st);
                            ops::dequant_requant_swa_kv_tp8_gpu(tmp_fnuz, tmp_s, sub, tmp_w + q_bytes, lw.sq + q_scales,
                                                               lw.wq_fp8 + q_bytes, lw.wq_fp8_s + q, st);
                            ops::pack_fp8_qkv_gpu(tmp_w, lw.wq_p, lw.n_qkv_loc, H_DIM, st);
                        } else {
                            // Both sub-ranks own the same K/V head. Its start is block-aligned.
                            (void)hipMemcpyAsync(tmp_w, w4 + sub * q_bytes, q_bytes, hipMemcpyHostToDevice, st);
                            (void)hipMemcpyAsync(tmp_w + q_bytes, w4 + 2 * q_bytes, 320ULL * H_DIM, hipMemcpyHostToDevice, st);
                            (void)hipMemcpyAsync(tmp_s, sq4 + sub * q_scales, q_scales * sizeof(float), hipMemcpyHostToDevice, st);
                            (void)hipMemcpyAsync(tmp_s + q_scales, sq4 + 2 * q_scales, 3 * cols * sizeof(float), hipMemcpyHostToDevice, st);
                            gpu::convert_e4m3fn_to_fnuz(tmp_w, tmp_fnuz, static_cast<size_t>(lw.n_qkv_loc) * H_DIM, st);
                            gpu::scale_f32(tmp_s, lw.sq, 2.0f, q_scales + 3 * cols, st);
                            ops::pack_fp8_qkv_gpu(tmp_fnuz, lw.wq_p, lw.n_qkv_loc, H_DIM, st);
                            gpu::requant_fp8_blk128_to_per_row(tmp_fnuz, lw.sq, lw.wq_fp8, lw.wq_fp8_s, lw.n_qkv_loc, H_DIM, st);
                        }
                        (void)hipStreamSynchronize(st);
                        return;
                    }
                    const auto& wm = shard0.meta(prefix + "qkv_proj.weight");
                    const auto& sm = shard0.meta(prefix + "qkv_proj.weight_scale_inv");
                    int n_loc = static_cast<int>(wm.shape[0] / 4);
                    int s_rows = static_cast<int>(sm.shape[0] / 4);
                    int s_cols = static_cast<int>(sm.shape[1]);
                    (void)hipMemcpyAsync(tmp_w, shard0.data(prefix + "qkv_proj.weight") + static_cast<size_t>(r) * n_loc * H_DIM,
                                         static_cast<size_t>(n_loc) * H_DIM, hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(tmp_s, shard0.data(prefix + "qkv_proj.weight_scale_inv") + static_cast<size_t>(r) * s_rows * s_cols * 4,
                                         static_cast<size_t>(s_rows) * s_cols * 4, hipMemcpyHostToDevice, st);
                    gpu::convert_e4m3fn_to_fnuz(tmp_w, tmp_fnuz, static_cast<size_t>(n_loc) * H_DIM, st);
                    gpu::scale_f32(tmp_s, lw.sq, 2.0f, static_cast<size_t>(s_rows) * s_cols, st);
                    ops::pack_fp8_qkv_gpu(tmp_fnuz, lw.wq_p, n_loc, H_DIM, st);
                    gpu::requant_fp8_blk128_to_per_row(tmp_fnuz, lw.sq, lw.wq_fp8, lw.wq_fp8_s, n_loc, H_DIM, st);
                    (void)hipStreamSynchronize(st);
                };

                auto load_o_proj_shard = [&](const SafetensorsFile& sf, const std::string& key,
                                             int8_t* wo_p, uint16_t* wo_s,
                                             uint8_t* wo_fp8, float* wo_fp8_s) {
                    const uint16_t* src = reinterpret_cast<const uint16_t*>(sf.data(key));
                    for (int row = 0; row < H_DIM; ++row) {
                        std::memcpy(h_col_bf16.data() + static_cast<size_t>(row) * o_proj_k_tp_,
                                    src + static_cast<size_t>(row) * 8192 + r * o_proj_k_tp_, o_proj_k_tp_ * 2);
                    }
                    (void)hipMemcpyAsync(tmp_bf16, h_col_bf16.data(), static_cast<size_t>(H_DIM) * o_proj_k_tp_ * 2, hipMemcpyHostToDevice, st);
                    ops::pack_o_proj_w8a16_gpu(tmp_bf16, wo_p, wo_s, H_DIM, o_proj_k_tp_, st);
                    gpu::quant_per_token_fp8_fnuz(tmp_bf16, wo_fp8, wo_fp8_s, H_DIM, o_proj_k_tp_, st);
                    (void)hipStreamSynchronize(st);
                };

                for (int lid = 0; lid < NUM_LAYERS; ++lid) {
                    auto& lw = g.layers[lid];
                    std::string lp = "model.layers." + std::to_string(lid) + ".";
                    (void)hipMemcpyAsync(lw.in_norm, shard0.data(lp + "input_layernorm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(lw.post_norm, shard0.data(lp + "post_attention_layernorm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
                    load_qkv_shard(lp + "self_attn.", lw);
                    load_o_proj_shard(shard0, lp + "self_attn.o_proj.weight", lw.wo_p, lw.wo_s, lw.wo_fp8, lw.wo_fp8_s);
                    if (lw.is_swa) {
                        (void)hipMemcpyAsync(lw.sink, shard0.data(lp + "self_attn.attention_sink_bias") + r * nq_tp_ * 2,
                                             nq_tp_ * 2, hipMemcpyHostToDevice, st);
                    }
                    if (lw.is_dense) {
                        const size_t w_elems = static_cast<size_t>(dense_inter_tp_) * H_DIM;
                        const int i_blocks = dense_inter_tp_ / 128;
                        const size_t s_elems = i_blocks * (H_DIM / 128);
                        (void)hipMemcpyAsync(tmp_w, shard0.data(lp + "mlp.gate_proj.weight") + r * w_elems, w_elems, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(tmp_w + w_elems, shard0.data(lp + "mlp.up_proj.weight") + r * w_elems, w_elems, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(tmp_s, shard0.data(lp + "mlp.gate_proj.weight_scale_inv") + r * s_elems * sizeof(float), s_elems * sizeof(float), hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(tmp_s + s_elems, shard0.data(lp + "mlp.up_proj.weight_scale_inv") + r * s_elems * sizeof(float), s_elems * sizeof(float), hipMemcpyHostToDevice, st);
                        gpu::convert_e4m3fn_to_fnuz(tmp_w, tmp_fnuz, 2 * w_elems, st);
                        gpu::scale_f32(tmp_s, lw.s13, 2.0f, 2 * s_elems, st);
                        ops::pack_fp8_dense_gpu(tmp_fnuz, lw.w13_p, 2 * dense_inter_tp_, H_DIM, st);
                        gpu::requant_fp8_blk128_to_per_row(tmp_fnuz, lw.s13, lw.gu_fp8, lw.gu_fp8_s, 2 * dense_inter_tp_, H_DIM, st);
                        (void)hipStreamSynchronize(st);

                        std::vector<uint8_t> h_dn(w_elems);
                        const uint8_t* dn_src = shard0.data(lp + "mlp.down_proj.weight");
                        for (int row = 0; row < H_DIM; ++row) {
                            std::memcpy(h_dn.data() + static_cast<size_t>(row) * dense_inter_tp_,
                                        dn_src + static_cast<size_t>(row) * 16384 + r * dense_inter_tp_, dense_inter_tp_);
                        }
                        std::vector<float> h_dns(s_elems);
                        const float* dns_src = reinterpret_cast<const float*>(shard0.data(lp + "mlp.down_proj.weight_scale_inv"));
                        for (int row = 0; row < 32; ++row) {
                            std::memcpy(h_dns.data() + row * i_blocks, dns_src + row * 128 + r * i_blocks, i_blocks * sizeof(float));
                        }
                        (void)hipMemcpyAsync(tmp_w, h_dn.data(), h_dn.size(), hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(tmp_s, h_dns.data(), h_dns.size() * 4, hipMemcpyHostToDevice, st);
                        gpu::convert_e4m3fn_to_fnuz(tmp_w, tmp_fnuz, h_dn.size(), st);
                        gpu::scale_f32(tmp_s, lw.s2, 2.0f, s_elems, st);
                        ops::pack_fp8_dense_gpu(tmp_fnuz, lw.w2_p, H_DIM, dense_inter_tp_, st);
                        gpu::requant_fp8_blk128_to_per_row(tmp_fnuz, lw.s2, lw.dn_fp8, lw.dn_fp8_s, H_DIM, dense_inter_tp_, st);
                        (void)hipStreamSynchronize(st);
                    } else {
                        (void)hipMemcpyAsync(lw.router_w, shard0.data(lp + "mlp.gate.weight"), NUM_EXPERTS * H_DIM * 2, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(lw.router_b, shard0.data(lp + "mlp.gate.e_score_correction_bias"), NUM_EXPERTS * 4, hipMemcpyHostToDevice, st);
                        if (aql_->preshuffle_moe_router(lw.router_w, lw.router_w_p, st) != 0) {
                            throw std::runtime_error("preshuffle_moe_router failed on lid=" + std::to_string(lid));
                        }
                    }
                }

                if (has_dflash_ && df_sf) {
                    const uint16_t* fc_src = reinterpret_cast<const uint16_t*>(df_sf->data("fc.weight"));
                    for (int row = 0; row < H_DIM; ++row) {
                        std::memcpy(h_col_bf16.data() + static_cast<size_t>(row) * df_fc_k_tp_,
                                    fc_src + static_cast<size_t>(row) * 20480 + r * df_fc_k_tp_, df_fc_k_tp_ * 2);
                    }
                    (void)hipMemcpyAsync(g.df_fc_bf16, h_col_bf16.data(), static_cast<size_t>(H_DIM) * df_fc_k_tp_ * 2, hipMemcpyHostToDevice, st);
                    ops::pack_bf16_mfma_gpu(g.df_fc_bf16, g.df_fc_p, H_DIM, df_fc_k_tp_, st);
                    (void)hipMemcpyAsync(g.df_hnorm, df_sf->data("hidden_norm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(g.df_norm, df_sf->data("norm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
                    gpu::quant_per_token_fp8_fnuz(g.df_fc_bf16, g.df_fc_fp8, g.df_fc_fp8_s, H_DIM, df_fc_k_tp_, st);
                    (void)hipStreamSynchronize(st);

                    std::vector<uint16_t> h_flat_kv(static_cast<size_t>(df_flat_kv_n_tp_) * H_DIM);
                    const size_t q_elems = static_cast<size_t>(nq_tp_) * 128 * H_DIM;
                    const size_t kv_elems = static_cast<size_t>(nkv_df_tp_) * 128 * H_DIM;
                    const size_t w_elems = static_cast<size_t>(dense_inter_tp_) * H_DIM;
                    size_t fk_off = 0;
                    for (int i = 0; i < 5; ++i) {
                        auto& dl = g.df_layers[i];
                        std::string dp = "layers." + std::to_string(i) + ".";
                        (void)hipMemcpyAsync(dl.in_norm, df_sf->data(dp + "input_layernorm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(dl.post_norm, df_sf->data(dp + "post_attention_layernorm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(dl.q_norm, df_sf->data(dp + "self_attn.q_norm.weight"), 128 * 2, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(dl.k_norm, df_sf->data(dp + "self_attn.k_norm.weight"), 128 * 2, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(dl.sink, df_sf->data(dp + "self_attn.attention_sink_bias") + r * nq_tp_ * 2, nq_tp_ * 2, hipMemcpyHostToDevice, st);

                        const uint16_t* qw = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "self_attn.q_proj.weight")) + r * q_elems;
                        const uint16_t* kw = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "self_attn.k_proj.weight")) + r * kv_elems;
                        const uint16_t* vw = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "self_attn.v_proj.weight")) + r * kv_elems;
                        std::memcpy(h_flat_kv.data() + fk_off, kw, kv_elems * 2); fk_off += kv_elems;
                        std::memcpy(h_flat_kv.data() + fk_off, vw, kv_elems * 2); fk_off += kv_elems;

                        (void)hipMemcpyAsync(tmp_bf16, qw, q_elems * 2, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(tmp_bf16 + q_elems, kw, kv_elems * 2, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(tmp_bf16 + q_elems + kv_elems, vw, kv_elems * 2, hipMemcpyHostToDevice, st);
                        gpu::scale_bf16_inplace(tmp_bf16 + q_elems + kv_elems, DFLASH_V_SCALE, kv_elems, st);
                        ops::pack_bf16_mfma_gpu(tmp_bf16, dl.qkv_p, df_qkv_n_tp_, H_DIM, st);
                        gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl.qkv_fp8, dl.qkv_fp8_s, df_qkv_n_tp_, H_DIM, st);
                        (void)hipStreamSynchronize(st);

                        load_o_proj_shard(*df_sf, dp + "self_attn.o_proj.weight", dl.o_p, dl.o_s, dl.o_fp8, dl.o_fp8_s);

                        (void)hipMemcpyAsync(tmp_bf16, df_sf->data(dp + "mlp.gate_proj.weight") + r * w_elems * 2, w_elems * 2, hipMemcpyHostToDevice, st);
                        (void)hipMemcpyAsync(tmp_bf16 + w_elems, df_sf->data(dp + "mlp.up_proj.weight") + r * w_elems * 2, w_elems * 2, hipMemcpyHostToDevice, st);
                        ops::pack_draft_gu_w128_gpu(tmp_bf16, dl.w13_p, dl.s13, dense_inter_tp_, st);
                        gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl.gu_fp8, dl.gu_fp8_s, 2 * dense_inter_tp_, H_DIM, st);
                        (void)hipStreamSynchronize(st);

                        const uint16_t* dn_s = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "mlp.down_proj.weight"));
                        for (int row = 0; row < H_DIM; ++row) {
                            std::memcpy(h_col_bf16.data() + static_cast<size_t>(row) * dense_inter_tp_,
                                        dn_s + static_cast<size_t>(row) * 16384 + r * dense_inter_tp_, dense_inter_tp_ * 2);
                        }
                        (void)hipMemcpyAsync(tmp_bf16, h_col_bf16.data(), w_elems * 2, hipMemcpyHostToDevice, st);
                        ops::pack_draft_down_w128_gpu(tmp_bf16, dl.w2_p, dl.s2, dense_inter_tp_, st);
                        gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl.dn_fp8, dl.dn_fp8_s, H_DIM, dense_inter_tp_, st);
                        (void)hipStreamSynchronize(st);
                    }
                    // Pack flat KV from temporary BF16 buffer (no permanent df_flat_kv_bf16 copy kept!)
                    (void)hipMemcpyAsync(tmp_bf16, h_flat_kv.data(), h_flat_kv.size() * 2, hipMemcpyHostToDevice, st);
                    ops::pack_bf16_mfma_gpu(tmp_bf16, g.df_flat_kv_p, df_flat_kv_n_tp_, H_DIM, st);
                    gpu::quant_per_token_fp8_fnuz(tmp_bf16, g.df_flat_kv_fp8, g.df_flat_kv_fp8_s, df_flat_kv_n_tp_, H_DIM, st);
                    (void)hipStreamSynchronize(st);
                }

                (void)hipStreamSynchronize(st);
                (void)hipFree(tmp_w);
                (void)hipFree(tmp_fnuz);
                (void)hipFree(tmp_s);
                (void)hipFree(tmp_bf16);
            } catch (...) {
                rank_err[r] = std::current_exception();
            }
        });
    }
    for (int r = 0; r < tp_size_; ++r) rank_threads[r].join();
    for (int r = 0; r < tp_size_; ++r) {
        if (rank_err[r]) std::rethrow_exception(rank_err[r]);
    }
    double nonexp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_nonexp0).count();

    // Stream one layer of MXFP4 expert weights at a time.
    auto t_exp0 = std::chrono::steady_clock::now();
    std::unordered_map<std::string, std::vector<int>> shard_experts;
    for (int e = 0; e < NUM_EXPERTS; ++e) {
        std::string key = "model.layers.1.mlp.experts." + std::to_string(e) + ".gate_proj.weight";
        shard_experts[wmap.at(key).as_string()].push_back(e);
    }
    std::vector<std::pair<std::string, std::vector<int>>> tasks(shard_experts.begin(), shard_experts.end());
    std::vector<std::unique_ptr<SafetensorsFile>> open_shards(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i) {
        open_shards[i] = std::make_unique<SafetensorsFile>((root / tasks[i].first).string());
    }

    // Stage TP shards and, when requested, locally owned complete experts.
    const bool want_dp4_ep4 = cfg_.enable_dp4_ep4;
    const int w2_cols = moe_inter_tp_ / 2;
    const int s2_cols = moe_inter_tp_ / 32;
    uint8_t* raw_w13[kMaxGpus]{};
    uint8_t* raw_s13[kMaxGpus]{};
    uint8_t* raw_w2[kMaxGpus]{};
    uint8_t* raw_s2[kMaxGpus]{};
    uint8_t* raw_ep4_w13[kMaxGpus]{};
    uint8_t* raw_ep4_s13[kMaxGpus]{};
    uint8_t* raw_ep4_w2[kMaxGpus]{};
    uint8_t* raw_ep4_s2[kMaxGpus]{};
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipMalloc(&raw_w13[r], static_cast<size_t>(NUM_EXPERTS) * 2 * moe_inter_tp_ * 2048);
        (void)hipMalloc(&raw_s13[r], static_cast<size_t>(NUM_EXPERTS) * 2 * moe_inter_tp_ * 128);
        (void)hipMalloc(&raw_w2[r], static_cast<size_t>(NUM_EXPERTS) * H_DIM * w2_cols);
        (void)hipMalloc(&raw_s2[r], static_cast<size_t>(NUM_EXPERTS) * H_DIM * s2_cols);
        if (want_dp4_ep4) {
            (void)hipMalloc(&raw_ep4_w13[r], static_cast<size_t>(ep_experts_per_rank_) * 2 * MOE_INTER_EP4 * 2048);
            (void)hipMalloc(&raw_ep4_s13[r], static_cast<size_t>(ep_experts_per_rank_) * 2 * MOE_INTER_EP4 * 128);
            (void)hipMalloc(&raw_ep4_w2[r], static_cast<size_t>(ep_experts_per_rank_) * H_DIM * (MOE_INTER_EP4 / 2));
            (void)hipMalloc(&raw_ep4_s2[r], static_cast<size_t>(ep_experts_per_rank_) * H_DIM * (MOE_INTER_EP4 / 32));
        }
    }

    constexpr int kWorkers = 16;
    std::fprintf(stderr, "[laminar] Streaming 47 MXFP4 MoE layers (%zu mmap shards) onto %d GPUs...\n", tasks.size(), tp_size_);
    double shuf_s = 0.0;
    try {
        for (int lid = 1; lid < NUM_LAYERS; ++lid) {
            std::atomic<size_t> next_task{0};
            std::vector<std::thread> workers;
            std::vector<std::exception_ptr> worker_errs(kWorkers);
            workers.reserve(kWorkers);
            for (int wi = 0; wi < kWorkers; ++wi) {
                workers.emplace_back([&, wi]() {
                    try {
                        std::vector<uint8_t> tmp_w2(H_DIM * w2_cols);
                        std::vector<uint8_t> tmp_s2(H_DIM * s2_cols);
                        while (true) {
                            size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= tasks.size()) break;
                            const auto& experts = tasks[idx].second;
                            const SafetensorsFile& sf = *open_shards[idx];
                            for (int e : experts) {
                                std::string ep = "model.layers." + std::to_string(lid) + ".mlp.experts." + std::to_string(e) + ".";
                                const uint8_t* gw = sf.data(ep + "gate_proj.weight");
                                const uint8_t* gs = sf.data(ep + "gate_proj.weight_scale");
                                const uint8_t* uw = sf.data(ep + "up_proj.weight");
                                const uint8_t* us = sf.data(ep + "up_proj.weight_scale");
                                const uint8_t* dw = sf.data(ep + "down_proj.weight");
                                const uint8_t* ds = sf.data(ep + "down_proj.weight_scale");
                                for (int r = 0; r < tp_size_; ++r) {
                                    (void)hipSetDevice(r);
                                    size_t e_off_w13 = static_cast<size_t>(e) * (2 * moe_inter_tp_) * 2048;
                                    size_t e_off_s13 = static_cast<size_t>(e) * (2 * moe_inter_tp_) * 128;
                                    (void)hipMemcpy(raw_w13[r] + e_off_w13,
                                                    gw + static_cast<size_t>(r) * moe_inter_tp_ * 2048,
                                                    static_cast<size_t>(moe_inter_tp_) * 2048, hipMemcpyHostToDevice);
                                    (void)hipMemcpy(raw_w13[r] + e_off_w13 + static_cast<size_t>(moe_inter_tp_) * 2048,
                                                    uw + static_cast<size_t>(r) * moe_inter_tp_ * 2048,
                                                    static_cast<size_t>(moe_inter_tp_) * 2048, hipMemcpyHostToDevice);
                                    (void)hipMemcpy(raw_s13[r] + e_off_s13,
                                                    gs + static_cast<size_t>(r) * moe_inter_tp_ * 128,
                                                    static_cast<size_t>(moe_inter_tp_) * 128, hipMemcpyHostToDevice);
                                    (void)hipMemcpy(raw_s13[r] + e_off_s13 + static_cast<size_t>(moe_inter_tp_) * 128,
                                                    us + static_cast<size_t>(r) * moe_inter_tp_ * 128,
                                                    static_cast<size_t>(moe_inter_tp_) * 128, hipMemcpyHostToDevice);
                                    for (int row = 0; row < H_DIM; ++row) {
                                        std::memcpy(tmp_w2.data() + static_cast<size_t>(row) * w2_cols,
                                                    dw + static_cast<size_t>(row) * 1024 + r * w2_cols, w2_cols);
                                        std::memcpy(tmp_s2.data() + static_cast<size_t>(row) * s2_cols,
                                                    ds + static_cast<size_t>(row) * 64 + r * s2_cols, s2_cols);
                                    }
                                    (void)hipMemcpy(raw_w2[r] + static_cast<size_t>(e) * H_DIM * w2_cols,
                                                    tmp_w2.data(), tmp_w2.size(), hipMemcpyHostToDevice);
                                    (void)hipMemcpy(raw_s2[r] + static_cast<size_t>(e) * H_DIM * s2_cols,
                                                    tmp_s2.data(), tmp_s2.size(), hipMemcpyHostToDevice);
                                }
                                if (want_dp4_ep4) {
                                    const int owner = e / ep_experts_per_rank_;
                                    const int local_e = e % ep_experts_per_rank_;
                                    (void)hipSetDevice(owner);
                                    size_t ep_w13_off = static_cast<size_t>(local_e) * (2 * MOE_INTER_EP4) * 2048;
                                    size_t ep_s13_off = static_cast<size_t>(local_e) * (2 * MOE_INTER_EP4) * 128;
                                    (void)hipMemcpy(raw_ep4_w13[owner] + ep_w13_off,
                                                    gw, static_cast<size_t>(MOE_INTER_EP4) * 2048, hipMemcpyHostToDevice);
                                    (void)hipMemcpy(raw_ep4_w13[owner] + ep_w13_off + static_cast<size_t>(MOE_INTER_EP4) * 2048,
                                                    uw, static_cast<size_t>(MOE_INTER_EP4) * 2048, hipMemcpyHostToDevice);
                                    (void)hipMemcpy(raw_ep4_s13[owner] + ep_s13_off,
                                                    gs, static_cast<size_t>(MOE_INTER_EP4) * 128, hipMemcpyHostToDevice);
                                    (void)hipMemcpy(raw_ep4_s13[owner] + ep_s13_off + static_cast<size_t>(MOE_INTER_EP4) * 128,
                                                    us, static_cast<size_t>(MOE_INTER_EP4) * 128, hipMemcpyHostToDevice);
                                    (void)hipMemcpy(raw_ep4_w2[owner] + static_cast<size_t>(local_e) * H_DIM * (MOE_INTER_EP4 / 2),
                                                    dw, static_cast<size_t>(H_DIM) * (MOE_INTER_EP4 / 2), hipMemcpyHostToDevice);
                                    (void)hipMemcpy(raw_ep4_s2[owner] + static_cast<size_t>(local_e) * H_DIM * (MOE_INTER_EP4 / 32),
                                                    ds, static_cast<size_t>(H_DIM) * (MOE_INTER_EP4 / 32), hipMemcpyHostToDevice);
                                }
                            }
                        }
                    } catch (...) {
                        worker_errs[wi] = std::current_exception();
                    }
                });
            }
            for (auto& th : workers) th.join();
            for (auto& ep : worker_errs) {
                if (ep) std::rethrow_exception(ep);
            }

            auto ts0 = std::chrono::steady_clock::now();
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipGetLastError();
                hipStream_t st = aql_->stream(r);
                auto& lw = gpus_[r].layers[lid];
                int rc = aql_->preshuffle_moe_v16_pair(
                    raw_w13[r], raw_s13[r], lw.w13_v14,
                    raw_w2[r], raw_s2[r], lw.w2_v14, NUM_EXPERTS, st);
                if (rc != 0) {
                    throw std::runtime_error(
                        "preshuffle_moe_v16_pair failed on gpu=" + std::to_string(r) +
                        " lid=" + std::to_string(lid) + " rc=" + std::to_string(rc) +
                        " (" + std::string(hipGetErrorString(static_cast<hipError_t>(rc))) + ")");
                }
                if (want_dp4_ep4) {
                    rc = aql_->preshuffle_ep4_moe_v16_pair(
                        raw_ep4_w13[r], raw_ep4_s13[r], lw.ep4_w13_v14,
                        raw_ep4_w2[r], raw_ep4_s2[r], lw.ep4_w2_v14, ep_experts_per_rank_, st);
                    if (rc != 0) {
                        throw std::runtime_error(
                            "preshuffle_ep4_moe_v16_pair failed on gpu=" + std::to_string(r) +
                            " lid=" + std::to_string(lid) + " rc=" + std::to_string(rc));
                    }
                }
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(aql_->stream(r));
            }
            shuf_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
        }
    } catch (...) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (raw_w13[r]) (void)hipFree(raw_w13[r]);
            if (raw_s13[r]) (void)hipFree(raw_s13[r]);
            if (raw_w2[r]) (void)hipFree(raw_w2[r]);
            if (raw_s2[r]) (void)hipFree(raw_s2[r]);
            if (raw_ep4_w13[r]) (void)hipFree(raw_ep4_w13[r]);
            if (raw_ep4_s13[r]) (void)hipFree(raw_ep4_s13[r]);
            if (raw_ep4_w2[r]) (void)hipFree(raw_ep4_w2[r]);
            if (raw_ep4_s2[r]) (void)hipFree(raw_ep4_s2[r]);
        }
        throw;
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipFree(raw_w13[r]);
        (void)hipFree(raw_s13[r]);
        (void)hipFree(raw_w2[r]);
        (void)hipFree(raw_s2[r]);
        if (raw_ep4_w13[r]) (void)hipFree(raw_ep4_w13[r]);
        if (raw_ep4_s13[r]) (void)hipFree(raw_ep4_s13[r]);
        if (raw_ep4_w2[r]) (void)hipFree(raw_ep4_w2[r]);
        if (raw_ep4_s2[r]) (void)hipFree(raw_ep4_s2[r]);
    }
    (void)hipSetDevice(0);
    double exp_total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count();
    std::fprintf(stderr, "[laminar] Safetensors load: %d-GPU non-expert=%.2fs + 47L MoE stream=%.2fs (preshuffle=%.2fs)\n",
                 tp_size_, nonexp_s, exp_total_s - shuf_s, shuf_s);
    // 3. Populate DP full-head weights directly into the single-slab weight arena (cached by `.lam` on miss!)
    if (want_dp4_ep4) {
        const int sr = gpus_[0].shard_rows;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            auto& g = gpus_[r];
            hipStream_t st = aql_->stream(r);
            for (int p = 0; p < tp_size_; ++p) {
                (void)hipMemcpyPeerAsync(
                    g.dp_lm_bf16 + static_cast<size_t>(p) * sr * H_DIM, r,
                    gpus_[p].lm_bf16, p, static_cast<size_t>(sr) * H_DIM * sizeof(uint16_t), st);
                (void)hipMemcpyPeerAsync(
                    g.dp_lm_fp8 + static_cast<size_t>(p) * sr * H_DIM, r,
                    gpus_[p].lm_fp8, p, static_cast<size_t>(sr) * H_DIM, st);
                (void)hipMemcpyPeerAsync(
                    g.dp_lm_fp8_s + static_cast<size_t>(p) * sr, r,
                    gpus_[p].lm_fp8_s, p, static_cast<size_t>(sr) * sizeof(float), st);
            }
            for (int lid = 0; lid < NUM_LAYERS; ++lid) {
                auto& lw = g.layers[lid];
                const int nkv_tp = lw.is_swa ? nkv_swa_tp_ : nkv_full_tp_;
                const int q_tp = nq_tp_ * HEAD_DIM;
                const int k_tp = nkv_tp * HEAD_DIM;
                const int v_tp = nkv_tp * V_HEAD_DIM;
                const int q_full = tp_size_ * q_tp;
                const int kv_rep = lw.is_swa ? 1 : kv_full_rep_;
                const int kv_shards = tp_size_ / kv_rep;
                const int k_full = kv_shards * k_tp;
                for (int p = 0; p < tp_size_; ++p) {
                    const auto& plw = gpus_[p].layers[lid];
                    (void)hipMemcpyPeerAsync(
                        lw.dp_wq_fp8 + static_cast<size_t>(p * q_tp) * H_DIM, r,
                        plw.wq_fp8, p, static_cast<size_t>(q_tp) * H_DIM, st);
                    (void)hipMemcpyPeerAsync(
                        lw.dp_wq_fp8_s + p * q_tp, r,
                        plw.wq_fp8_s, p, static_cast<size_t>(q_tp) * sizeof(float), st);
                }
                for (int k = 0; k < kv_shards; ++k) {
                    const int p = k * kv_rep;
                    const auto& plw = gpus_[p].layers[lid];
                    (void)hipMemcpyPeerAsync(
                        lw.dp_wq_fp8 + static_cast<size_t>(q_full + k * k_tp) * H_DIM, r,
                        plw.wq_fp8 + static_cast<size_t>(q_tp) * H_DIM, p, static_cast<size_t>(k_tp) * H_DIM, st);
                    (void)hipMemcpyPeerAsync(
                        lw.dp_wq_fp8_s + q_full + k * k_tp, r,
                        plw.wq_fp8_s + q_tp, p, static_cast<size_t>(k_tp) * sizeof(float), st);
                    (void)hipMemcpyPeerAsync(
                        lw.dp_wq_fp8 + static_cast<size_t>(q_full + k_full + k * v_tp) * H_DIM, r,
                        plw.wq_fp8 + static_cast<size_t>(q_tp + k_tp) * H_DIM, p, static_cast<size_t>(v_tp) * H_DIM, st);
                    (void)hipMemcpyPeerAsync(
                        lw.dp_wq_fp8_s + q_full + k_full + k * v_tp, r,
                        plw.wq_fp8_s + q_tp + k_tp, p, static_cast<size_t>(v_tp) * sizeof(float), st);
                }
                if (lw.is_swa) {
                    for (int p = 0; p < tp_size_; ++p) {
                        (void)hipMemcpyPeerAsync(
                            lw.dp_sink + p * nq_tp_, r,
                            gpus_[p].layers[lid].sink, p, static_cast<size_t>(nq_tp_) * sizeof(uint16_t), st);
                    }
                }
            }
            if (has_dflash_) {
                for (int di = 0; di < 5; ++di) {
                    auto& dl = g.df_layers[di];
                    for (int p = 0; p < tp_size_; ++p) {
                        (void)hipMemcpyPeerAsync(
                            dl.dp_sink + p * nq_tp_, r,
                            gpus_[p].df_layers[di].sink, p, nq_tp_ * sizeof(uint16_t), st);
                    }
                }
            }
        }
        (void)hipSetDevice(0);
        hipStream_t st0 = aql_->stream(0);
        uint16_t* tmp_bf16 = nullptr;
        uint8_t* tmp_u8 = nullptr;
        uint8_t* tmp_fnuz = nullptr;
        float* tmp_s = nullptr;
        (void)hipMalloc(&tmp_bf16, static_cast<size_t>(32768) * H_DIM * sizeof(uint16_t));
        (void)hipMalloc(&tmp_u8, static_cast<size_t>(32768) * H_DIM);
        (void)hipMalloc(&tmp_fnuz, static_cast<size_t>(32768) * H_DIM);
        (void)hipMalloc(&tmp_s, static_cast<size_t>(256) * 128 * sizeof(float));
        for (int lid = 0; lid < NUM_LAYERS; ++lid) {
            std::string lp = "model.layers." + std::to_string(lid) + ".";
            auto& lw0 = gpus_[0].layers[lid];
            (void)hipMemcpyAsync(tmp_bf16, shard0.data(lp + "self_attn.o_proj.weight"),
                                 static_cast<size_t>(H_DIM) * 8192 * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            gpu::quant_per_token_fp8_fnuz(tmp_bf16, lw0.dp_wo_fp8, lw0.dp_wo_fp8_s, H_DIM, 8192, st0);
            for (int r = 1; r < tp_size_; ++r) {
                (void)hipMemcpyPeerAsync(gpus_[r].layers[lid].dp_wo_fp8, r, lw0.dp_wo_fp8, 0,
                                         static_cast<size_t>(H_DIM) * 8192, st0);
                (void)hipMemcpyPeerAsync(gpus_[r].layers[lid].dp_wo_fp8_s, r, lw0.dp_wo_fp8_s, 0,
                                         static_cast<size_t>(H_DIM) * sizeof(float), st0);
            }
            if (lw0.is_dense) {
                (void)hipMemcpyAsync(tmp_u8, shard0.data(lp + "mlp.gate_proj.weight"),
                                     static_cast<size_t>(16384) * H_DIM, hipMemcpyHostToDevice, st0);
                (void)hipMemcpyAsync(tmp_u8 + static_cast<size_t>(16384) * H_DIM, shard0.data(lp + "mlp.up_proj.weight"),
                                     static_cast<size_t>(16384) * H_DIM, hipMemcpyHostToDevice, st0);
                (void)hipMemcpyAsync(tmp_s, shard0.data(lp + "mlp.gate_proj.weight_scale_inv"),
                                     static_cast<size_t>(128) * 32 * sizeof(float), hipMemcpyHostToDevice, st0);
                (void)hipMemcpyAsync(tmp_s + static_cast<size_t>(128) * 32, shard0.data(lp + "mlp.up_proj.weight_scale_inv"),
                                     static_cast<size_t>(128) * 32 * sizeof(float), hipMemcpyHostToDevice, st0);
                gpu::convert_e4m3fn_to_fnuz(tmp_u8, tmp_fnuz, static_cast<size_t>(32768) * H_DIM, st0);
                gpu::scale_f32(tmp_s, tmp_s, 2.0f, static_cast<size_t>(256) * 32, st0);
                gpu::requant_fp8_blk128_to_per_row(tmp_fnuz, tmp_s, lw0.dp_gu_fp8, lw0.dp_gu_fp8_s, 32768, H_DIM, st0);
                (void)hipMemcpyAsync(tmp_u8, shard0.data(lp + "mlp.down_proj.weight"),
                                     static_cast<size_t>(H_DIM) * 16384, hipMemcpyHostToDevice, st0);
                (void)hipMemcpyAsync(tmp_s, shard0.data(lp + "mlp.down_proj.weight_scale_inv"),
                                     static_cast<size_t>(32) * 128 * sizeof(float), hipMemcpyHostToDevice, st0);
                gpu::convert_e4m3fn_to_fnuz(tmp_u8, tmp_fnuz, static_cast<size_t>(H_DIM) * 16384, st0);
                gpu::scale_f32(tmp_s, tmp_s, 2.0f, static_cast<size_t>(32) * 128, st0);
                gpu::requant_fp8_blk128_to_per_row(tmp_fnuz, tmp_s, lw0.dp_dn_fp8, lw0.dp_dn_fp8_s, H_DIM, 16384, st0);
                for (int r = 1; r < tp_size_; ++r) {
                    (void)hipMemcpyPeerAsync(gpus_[r].layers[lid].dp_gu_fp8, r, lw0.dp_gu_fp8, 0,
                                             static_cast<size_t>(32768) * H_DIM, st0);
                    (void)hipMemcpyPeerAsync(gpus_[r].layers[lid].dp_gu_fp8_s, r, lw0.dp_gu_fp8_s, 0,
                                             static_cast<size_t>(32768) * sizeof(float), st0);
                    (void)hipMemcpyPeerAsync(gpus_[r].layers[lid].dp_dn_fp8, r, lw0.dp_dn_fp8, 0,
                                             static_cast<size_t>(H_DIM) * 16384, st0);
                    (void)hipMemcpyPeerAsync(gpus_[r].layers[lid].dp_dn_fp8_s, r, lw0.dp_dn_fp8_s, 0,
                                             static_cast<size_t>(H_DIM) * sizeof(float), st0);
                }
            }
        }
        if (has_dflash_ && df_sf) {
            (void)hipMemcpyAsync(gpus_[0].dp_df_fc_bf16, df_sf->data("fc.weight"),
                                 static_cast<size_t>(H_DIM) * 20480 * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            for (int r = 1; r < tp_size_; ++r) {
                (void)hipMemcpyPeerAsync(gpus_[r].dp_df_fc_bf16, r, gpus_[0].dp_df_fc_bf16, 0,
                                         static_cast<size_t>(H_DIM) * 20480 * sizeof(uint16_t), st0);
            }
            std::vector<uint16_t> h_flat_kv_full(static_cast<size_t>(10240) * H_DIM);
            size_t fk_off = 0;
            for (int di = 0; di < 5; ++di) {
                auto& dl0 = gpus_[0].df_layers[di];
                std::string dp = "layers." + std::to_string(di) + ".";
                const uint16_t* qw = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "self_attn.q_proj.weight"));
                const uint16_t* kw = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "self_attn.k_proj.weight"));
                const uint16_t* vw = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "self_attn.v_proj.weight"));
                std::memcpy(h_flat_kv_full.data() + fk_off, kw, static_cast<size_t>(1024) * H_DIM * sizeof(uint16_t));
                fk_off += static_cast<size_t>(1024) * H_DIM;
                std::memcpy(h_flat_kv_full.data() + fk_off, vw, static_cast<size_t>(1024) * H_DIM * sizeof(uint16_t));
                fk_off += static_cast<size_t>(1024) * H_DIM;
                (void)hipMemcpyAsync(tmp_bf16, qw, static_cast<size_t>(8192) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
                (void)hipMemcpyAsync(tmp_bf16 + static_cast<size_t>(8192) * H_DIM, kw,
                                     static_cast<size_t>(1024) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
                (void)hipMemcpyAsync(tmp_bf16 + static_cast<size_t>(9216) * H_DIM, vw,
                                     static_cast<size_t>(1024) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
                gpu::scale_bf16_inplace(tmp_bf16 + static_cast<size_t>(9216) * H_DIM, DFLASH_V_SCALE,
                                        static_cast<size_t>(1024) * H_DIM, st0);
                gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl0.dp_qkv_fp8, dl0.dp_qkv_fp8_s, 10240, H_DIM, st0);
                (void)hipMemcpyAsync(tmp_bf16, df_sf->data(dp + "self_attn.o_proj.weight"),
                                     static_cast<size_t>(H_DIM) * 8192 * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
                gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl0.dp_o_fp8, dl0.dp_o_fp8_s, H_DIM, 8192, st0);
                (void)hipMemcpyAsync(tmp_bf16, df_sf->data(dp + "mlp.gate_proj.weight"),
                                     static_cast<size_t>(16384) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
                (void)hipMemcpyAsync(tmp_bf16 + static_cast<size_t>(16384) * H_DIM, df_sf->data(dp + "mlp.up_proj.weight"),
                                     static_cast<size_t>(16384) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
                gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl0.dp_gu_fp8, dl0.dp_gu_fp8_s, 32768, H_DIM, st0);
                (void)hipMemcpyAsync(tmp_bf16, df_sf->data(dp + "mlp.down_proj.weight"),
                                     static_cast<size_t>(H_DIM) * 16384 * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
                gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl0.dp_dn_fp8, dl0.dp_dn_fp8_s, H_DIM, 16384, st0);
                for (int r = 1; r < tp_size_; ++r) {
                    auto& dlr = gpus_[r].df_layers[di];
                    (void)hipMemcpyPeerAsync(dlr.dp_qkv_fp8, r, dl0.dp_qkv_fp8, 0, static_cast<size_t>(10240) * H_DIM, st0);
                    (void)hipMemcpyPeerAsync(dlr.dp_qkv_fp8_s, r, dl0.dp_qkv_fp8_s, 0, static_cast<size_t>(10240) * sizeof(float), st0);
                    (void)hipMemcpyPeerAsync(dlr.dp_o_fp8, r, dl0.dp_o_fp8, 0, static_cast<size_t>(H_DIM) * 8192, st0);
                    (void)hipMemcpyPeerAsync(dlr.dp_o_fp8_s, r, dl0.dp_o_fp8_s, 0, static_cast<size_t>(H_DIM) * sizeof(float), st0);
                    (void)hipMemcpyPeerAsync(dlr.dp_gu_fp8, r, dl0.dp_gu_fp8, 0, static_cast<size_t>(32768) * H_DIM, st0);
                    (void)hipMemcpyPeerAsync(dlr.dp_gu_fp8_s, r, dl0.dp_gu_fp8_s, 0, static_cast<size_t>(32768) * sizeof(float), st0);
                    (void)hipMemcpyPeerAsync(dlr.dp_dn_fp8, r, dl0.dp_dn_fp8, 0, static_cast<size_t>(H_DIM) * 16384, st0);
                    (void)hipMemcpyPeerAsync(dlr.dp_dn_fp8_s, r, dl0.dp_dn_fp8_s, 0, static_cast<size_t>(H_DIM) * sizeof(float), st0);
                }
            }
            (void)hipMemcpyAsync(tmp_bf16, h_flat_kv_full.data(),
                                 h_flat_kv_full.size() * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            gpu::quant_per_token_fp8_fnuz(tmp_bf16, gpus_[0].dp_df_flat_kv_fp8, gpus_[0].dp_df_flat_kv_fp8_s, 10240, H_DIM, st0);
            for (int r = 1; r < tp_size_; ++r) {
                (void)hipMemcpyPeerAsync(gpus_[r].dp_df_flat_kv_fp8, r, gpus_[0].dp_df_flat_kv_fp8, 0,
                                         static_cast<size_t>(10240) * H_DIM, st0);
                (void)hipMemcpyPeerAsync(gpus_[r].dp_df_flat_kv_fp8_s, r, gpus_[0].dp_df_flat_kv_fp8_s, 0,
                                         static_cast<size_t>(10240) * sizeof(float), st0);
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        (void)hipSetDevice(0);
        (void)hipFree(tmp_bf16);
        (void)hipFree(tmp_u8);
        (void)hipFree(tmp_fnuz);
        (void)hipFree(tmp_s);
    }
}

void MiMoV2ModelPackage::load_all_48_layers_and_dflash() {
    namespace fs = std::filesystem;
    auto t_load0 = std::chrono::steady_clock::now();

    std::string df_dir = resolved_dflash_path();
    has_dflash_ = !df_dir.empty();

    // 1. Build deterministic single-slab GPU weight arena layout (1 hipMalloc per rank — TP + optional DP+EP)
    const bool want_dp4_ep4 = cfg_.enable_dp4_ep4;
    rt::LamArenaLayout layout;
    build_weight_arena_layout(layout, has_dflash_, want_dp4_ep4);
    const size_t arena_bytes = layout.total_bytes();
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        auto& g = gpus_[r];
        g.rank = r;
        hipError_t err = hipMalloc(&g.weight_arena, arena_bytes);
        if (err != hipSuccess) {
            throw std::runtime_error("Single-slab weight arena hipMalloc failed (" +
                                     std::to_string(arena_bytes) + "B): " + hipGetErrorString(err));
        }
        g.weight_arena_bytes = arena_bytes;
        bind_weight_arena_pointers(r, g.weight_arena, layout, has_dflash_, want_dp4_ep4);
    }

    // 2. Launch Multimodal GPU encoder loading asynchronously on a dedicated GPU 0 stream
    //    so Vision + Audio upload overlaps completely with weight DMA on all ranks.
    std::thread mm_thread;
    std::exception_ptr mm_err;
    struct MmJoinGuard {
        std::thread& th;
        ~MmJoinGuard() { if (th.joinable()) th.join(); }
    } mm_guard{mm_thread};
    if (cfg_.enable_multimodal) {
        mm_thread = std::thread([&]() {
            try {
                (void)hipSetDevice(0);
                hipStream_t mm_st = aql_->comm_stream(0);
                SafetensorsFile shard0((fs::path(cfg_.model_path) / "model_pp0_ep0_shard0.safetensors").string());
                mm_enc_ = std::make_unique<MiMoMultimodalEncoders>();
                mm_enc_->load(
                    hf_cfg_, shard0, resolved_audio_tokenizer_path(),
                    cfg_.enable_vision, cfg_.enable_audio, aql_->blas(0), mm_st);
                (void)hipStreamSynchronize(mm_st);
            } catch (...) {
                mm_err = std::current_exception();
            }
        });
    }
    // 3. Allocate runtime workspaces & KV cache slabs (overlaps with mm_thread!)
    allocate_runtime_buffers_and_kv();

    // 4. Attempt Pre-Compiled `.lam` Direct-DMA Binary Cache Hit!
    const uint32_t lam_flags = (has_dflash_ ? rt::LAM_FLAG_HAS_DRAFT : 0u) |
                               (want_dp4_ep4 ? rt::LAM_FLAG_HAS_DP_EP : 0u);
    uint64_t model_hash = 0;
    bool cache_hit = false;
    std::array<fs::path, kMaxGpus> lam_paths{};
    std::array<rt::LamFileHeader, kMaxGpus> lam_hdrs{};

    if (!cfg_.lam_cache_dir.empty()) {
        std::vector<rt::LamFingerprintItem> fp_items = {
            rt::LamFingerprintItem::from_file(fs::path(cfg_.model_path) / "model_pp0_ep0_shard0.safetensors", false),
        };
        if (!df_dir.empty()) {
            fp_items.push_back(rt::LamFingerprintItem::from_tag("dflash:on"));
            fp_items.push_back(rt::LamFingerprintItem::from_file(fs::path(df_dir) / "dflash_draft_model.safetensors", false));
            fp_items.push_back(rt::LamFingerprintItem::from_file(fs::path(df_dir) / "mask_embedding.pt", true));
        } else {
            fp_items.push_back(rt::LamFingerprintItem::from_tag("dflash:off"));
        }
        model_hash = rt::compute_model_fingerprint(
            cfg_.model_path, fp_items, tp_size_, cfg_.arch, MIMO_LAM_SCHEMA_TAG);
        for (int r = 0; r < tp_size_; ++r) {
            lam_paths[r] = rt::lam_rank_file_path(cfg_.lam_cache_dir, "mimo", model_hash, tp_size_, r);
        }
        bool all_valid = true;
        std::string miss_reason;
        for (int r = 0; r < tp_size_; ++r) {
            std::vector<rt::LamTensorEntry> disk_entries;
            if (!rt::read_and_validate_lam_header(
                    lam_paths[r], model_hash, tp_size_, r, lam_flags, lam_hdrs[r], disk_entries, &miss_reason)) {
                all_valid = false;
                break;
            }
            if (lam_hdrs[r].arena_bytes != arena_bytes || !layout.matches(disk_entries, &miss_reason)) {
                all_valid = false;
                break;
            }
        }
        if (all_valid) {
            auto t_dma0 = std::chrono::steady_clock::now();
            std::array<std::thread, kMaxGpus> dma_threads;
            std::array<bool, kMaxGpus> dma_ok{};
            std::array<rt::LamReadStats, kMaxGpus> dma_stats{};
            std::array<std::string, kMaxGpus> dma_errs{};
            for (int r = 0; r < tp_size_; ++r) {
                dma_threads[r] = std::thread([&, r]() {
                    dma_ok[r] = rt::stream_lam_file_to_gpu(
                        lam_paths[r], r, lam_hdrs[r], gpus_[r].weight_arena,
                        cfg_.lam_o_direct, &dma_stats[r], &dma_errs[r]);
                });
            }
            for (int r = 0; r < tp_size_; ++r) dma_threads[r].join();
            double dma_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dma0).count();
            const auto end = dma_ok.begin() + tp_size_;
            const auto failed = std::find(dma_ok.begin(), end, false);
            if (failed == end) {
                size_t total_bytes = 0;
                bool any_direct = false;
                for (int r = 0; r < tp_size_; ++r) {
                    total_bytes += dma_stats[r].bytes_read;
                    any_direct = any_direct || dma_stats[r].used_o_direct;
                }
                cache_hit = true;
                loaded_from_lam_cache_ = true;
                weight_load_sec_ = dma_s;
                lam_disk_gbs_ = (dma_s > 0.0) ? (static_cast<double>(total_bytes) / 1e9 / dma_s) : 0.0;
                std::fprintf(stderr,
                    "[laminar] LAM CACHE HIT! Streamed %.2f GB (%dx %.2f GB single-slab arenas, O_DIRECT=%s) in %.2fs (%.2f GB/s)\n",
                    total_bytes / 1e9, tp_size_, arena_bytes / 1e9, any_direct ? "true" : "false", dma_s, lam_disk_gbs_);
            } else {
                const auto rank = failed - dma_ok.begin();
                std::fprintf(stderr, "[laminar] LAM cache integrity check failed on GPU %d (%s), falling back to safetensors\n",
                             static_cast<int>(rank), dma_errs[rank].c_str());
            }
        } else {
            std::fprintf(stderr, "[laminar] LAM cache miss (%s) -> loading safetensors (hash=%016llx)\n",
                         miss_reason.c_str(), static_cast<unsigned long long>(model_hash));
        }
    }

    // 5. On cache miss (or no cache dir), load from safetensors directly into the single-slab arenas
    if (!cache_hit) {
        auto t_sf0 = std::chrono::steady_clock::now();
        load_weights_from_safetensors(layout);
        weight_load_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sf0).count();
        lam_disk_gbs_ = (weight_load_sec_ > 0.0) ? ((static_cast<double>(tp_size_) * arena_bytes) / 1e9 / weight_load_sec_) : 0.0;

        // Auto-save one .lam file per rank in parallel on miss.
        if (!cfg_.lam_cache_dir.empty() && cfg_.lam_write_on_miss) {
            auto t_pack0 = std::chrono::steady_clock::now();
            std::array<std::thread, kMaxGpus> wr_threads;
            std::exception_ptr wr_err[kMaxGpus]{};
            std::array<rt::LamReadStats, kMaxGpus> wr_stats{};
            for (int r = 0; r < tp_size_; ++r) {
                wr_threads[r] = std::thread([&, r]() {
                    try {
                        rt::write_lam_file_from_gpu(
                            lam_paths[r], r, model_hash, tp_size_, lam_flags,
                            layout.entries(), gpus_[r].weight_arena, arena_bytes,
                            cfg_.lam_o_direct, &wr_stats[r]);
                    } catch (...) {
                        wr_err[r] = std::current_exception();
                    }
                });
            }
            for (int r = 0; r < tp_size_; ++r) wr_threads[r].join();
            for (int r = 0; r < tp_size_; ++r) {
                if (wr_err[r]) std::rethrow_exception(wr_err[r]);
            }
            double pack_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pack0).count();
            size_t total_wr = 0;
            for (int r = 0; r < tp_size_; ++r) total_wr += wr_stats[r].bytes_read;
            std::fprintf(stderr, "[laminar] Saved .lam binary cache (%s, %.2f GB) in %.2fs (%.2f GB/s)\n",
                         cfg_.lam_cache_dir.c_str(), total_wr / 1e9, pack_s,
                         pack_s > 0.0 ? (total_wr / 1e9 / pack_s) : 0.0);
        }
    }
    // 5b. Compute VocabMeta16 (610 KB/GPU, ~0.2 ms) from loaded lm_bf16 on BOTH .lam cache hit & safetensors!
    // Keeps `.lam` schema 100% compatible while enabling W8A16 Targeted INT8->BF16 bit-exact verify head!
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        ops::pack_lm_head_i8_meta_gpu(g.lm_bf16, g.lm_i8_pack, g.lm_i8_scale, g.lm_tv_meta, g.shard_rows, g.nvb, st);
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(aql_->stream(r));
    }

    // 6. Join overlapped Multimodal GPU encoder load
    if (mm_thread.joinable()) {
        mm_thread.join();
        if (mm_err) std::rethrow_exception(mm_err);
        std::fprintf(stderr, "[laminar] Multimodal GPU encoders loaded (overlapped): vision=%s audio=%s\n",
                     mm_enc_->has_vision() ? "true" : "false",
                     mm_enc_->has_audio() ? "true" : "false");
    }
    // 7. Allocate DP+EP runtime KV slabs & activation scratch (works identically on LAM cache hit & safetensors!)
    if (want_dp4_ep4) {
        init_dp4_ep4_runtime_buffers();
    }
    double total_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    print_vram_audit(cache_hit ? "lam_direct_dma" : "safetensors", total_load_s, lam_disk_gbs_);
}

void MiMoV2ModelPackage::init_dp4_ep4_runtime_buffers() {
    auto t0 = std::chrono::steady_clock::now();
    const int kv_cap = cfg_.kv_pool_tokens;
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        auto& g = gpus_[r];
        // DP full-head KV slabs (nkv=4 full, 8 swa [fixed circular ring if enabled!], 8 dflash)
        for (int i = 0; i < 9; ++i) {
            g.dp_k_full[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_FULL_DP4 * HEAD_DIM, g.allocs, true);
            g.dp_v_full[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_FULL_DP4 * V_HEAD_DIM, g.allocs, true);
        }
        for (int i = 0; i < 39; ++i) {
            g.dp_k_swa[i] = g_alloc<uint16_t>(static_cast<size_t>(swa_total_slots_) * NKV_SWA_DP4 * HEAD_DIM, g.allocs, true);
            g.dp_v_swa[i] = g_alloc<uint16_t>(static_cast<size_t>(swa_total_slots_) * NKV_SWA_DP4 * V_HEAD_DIM, g.allocs, true);
        }
        if (has_dflash_) {
            for (int i = 0; i < 5; ++i) {
                g.dp_df_k[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * 8 * 128, g.allocs, true);
                g.dp_df_v[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * 8 * 128, g.allocs, true);
            }
        }
        // DP activations are per owner; EP workspaces below cover all TP-sized dispatch groups.
        g.dp_qkv = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * 14848, g.allocs);
        g.dp_q = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * NQ_DP4 * HEAD_DIM, g.allocs);
        g.dp_attn_out = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * NQ_DP4 * V_HEAD_DIM, g.allocs);
        g.dp_o_out = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * H_DIM, g.allocs);
        g.dp_dense_gu = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * 32768, g.allocs);
        g.dp_x_fp8 = g_alloc<uint8_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * 16384, g.allocs);
        g.dp_x_fp8_s = g_alloc<float>(DP4_MAX_LOCAL_M, g.allocs);
        g.dp_va_part_o = g_alloc<float>(static_cast<size_t>(MAX_BS_X_SPLITS) * 16 * NQ_DP4 * 128, g.allocs);
        g.dp_va_part_ml = g_alloc<float>(static_cast<size_t>(MAX_BS_X_SPLITS) * 16 * NQ_DP4 * 2, g.allocs);
        g.dp_df_flat_kv = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * 10240, g.allocs);
        g.dp_df_qkv_tmp = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * 10240, g.allocs);
        g.dp_df_q = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * NQ_DP4 * 128, g.allocs);
        g.dp_df_attn = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * NQ_DP4 * 128, g.allocs);
        g.dp_lm_logits_f32 = g_alloc<float>(static_cast<size_t>(DP4_MAX_LOCAL_M) * vocab_size_, g.allocs);
        g.dp_lm_logits_bf16 = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * vocab_size_, g.allocs);
        g.dp_sync_slots = g_alloc<int32_t>(max_pos_, g.allocs);
        g.dp_sync_dst_slots = g_alloc<int32_t>(max_pos_, g.allocs);

        const size_t EP_MAX_GLOB_M = static_cast<size_t>(tp_size_) * DP4_MAX_LOCAL_M;
        g.ep4_x_in = g_alloc<uint16_t>(EP_MAX_GLOB_M * H_DIM, g.allocs);
        g.ep4_ids = g_alloc<int32_t>(EP_MAX_GLOB_M * TOPK, g.allocs);
        g.ep4_tw = g_alloc<float>(EP_MAX_GLOB_M * TOPK, g.allocs);
        g.ep4_y_out = g_alloc<uint16_t>(EP_MAX_GLOB_M * H_DIM, g.allocs);
        g.ep4_local_out = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * H_DIM, g.allocs);
        g.ep4_inter_q = g_alloc<uint32_t>(EP_MAX_GLOB_M * TOPK * (MOE_INTER_EP4 / 4), g.allocs);
        g.ep4_inter_s = g_alloc<float>(EP_MAX_GLOB_M * TOPK * (MOE_INTER_EP4 / 32), g.allocs);
        g.ep4_down = g_alloc<uint16_t>(static_cast<size_t>(1024) * TOPK * H_DIM, g.allocs);
        (void)hipStreamSynchronize(nullptr);
    }
    (void)hipSetDevice(0);
    dp4_ep4_ready_ = true;
    dp4_ep4_init_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[laminar] Dual-Topology DP%d+EP%d throughput plane ready in %.2fs (min_bs=%d, max_bs=%d, SWA_slots=%d, AID-XCC=%s)\n",
                 tp_size_, tp_size_, dp4_ep4_init_s_, cfg_.dp4_ep4_min_bs, tp_size_ * DP4_MAX_LOCAL_B,
                 swa_total_slots_, aql_->ep4_aid_routing_valid() ? "on" : "uniform");
}

void MiMoV2ModelPackage::ensure_kv_on_dp4(const std::vector<GenerationRequest*>& reqs) {
    if (!dp4_ep4_ready_) return;
    std::array<std::vector<int32_t>, kMaxGpus> slots_by_rank;
    std::array<std::vector<int32_t>, kMaxGpus> swa_slots_by_rank;
    int synced_reqs = 0;
    for (auto* req : reqs) {
        int r = req->dp_rank;
        if (r < 0 || r >= tp_size_) continue;
        const int need_len = std::max(req->total_len() - 1, req->tp4_kv_valid_len);
        if (req->dp4_kv_valid_len < need_len && req->tp4_kv_valid_len >= need_len) {
            int beg = std::max(0, req->dp4_kv_valid_len);
            const bool use_swa_ring = (swa_ring_pool_ && req->swa_ring_slot >= 0);
            const int32_t rb = use_swa_ring ? (1 + req->swa_ring_slot * swa_ring_stride_) : 0;
            const int swa_beg = use_swa_ring ? std::max(beg, need_len - swa_ring_stride_) : beg;
            for (int p = beg; p < need_len; ++p) {
                slots_by_rank[r].push_back(req->kv_slot_ids[p]);
            }
            for (int p = swa_beg; p < need_len; ++p) {
                swa_slots_by_rank[r].push_back(use_swa_ring ? (rb + (p % swa_ring_stride_)) : req->kv_slot_ids[p]);
            }
            req->dp4_kv_valid_len = need_len;
            ++synced_reqs;
        }
    }
    if (synced_reqs == 0) return;
    kv_hotswitch_tp4_to_dp4_ += synced_reqs;
    // Cross-GPU barrier: ensure all TP ranks' KV writes are visible before peer xGMI gather!
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(aql_->stream(r));
    }
    for (int r = 0; r < tp_size_; ++r) {
        const auto& sl = slots_by_rank[r];
        const auto& swa_sl = swa_slots_by_rank[r];
        if (sl.empty() && swa_sl.empty()) continue;
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        const int tot = static_cast<int>(sl.size());
        for (int off = 0; off < tot; off += max_pos_) {
            const int cnt = std::min(max_pos_, tot - off);
            (void)hipMemcpyAsync(g.dp_sync_slots, sl.data() + off, cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
            for (int i = 0; i < 9; ++i) {
                const uint16_t* kp[NKV_FULL_DP4];
                const uint16_t* vp[NKV_FULL_DP4];
                for (int h = 0; h < NKV_FULL_DP4; ++h) {
                    // Use the owner's local replica for its head; gather other heads from their first rank.
                    const auto& src = gpus_[h == r / kv_full_rep_ ? r : h * kv_full_rep_];
                    kp[h] = static_cast<const uint16_t*>(src.k_full[i]);
                    vp[h] = static_cast<const uint16_t*>(src.v_full[i]);
                }
                gpu::gather_kv_tp_to_dp_bf16(kp, NKV_FULL_DP4, g.dp_k_full[i], g.dp_sync_slots, cnt, nkv_full_tp_, HEAD_DIM, st, nullptr, kv_fp8_);
                gpu::gather_kv_tp_to_dp_bf16(vp, NKV_FULL_DP4, g.dp_v_full[i], g.dp_sync_slots, cnt, nkv_full_tp_, V_HEAD_DIM, st, nullptr, kv_fp8_);
            }
            if (has_dflash_) {
                for (int i = 0; i < 5; ++i) {
                    const uint16_t* kp[kMaxGpus];
                    const uint16_t* vp[kMaxGpus];
                    for (int q = 0; q < tp_size_; ++q) {
                        kp[q] = gpus_[q].df_k[i];
                        vp[q] = gpus_[q].df_v[i];
                    }
                    gpu::gather_kv_tp_to_dp_bf16(kp, tp_size_, g.dp_df_k[i], g.dp_sync_slots, cnt, nkv_df_tp_, 128, st, nullptr, false);
                    gpu::gather_kv_tp_to_dp_bf16(vp, tp_size_, g.dp_df_v[i], g.dp_sync_slots, cnt, nkv_df_tp_, 128, st, nullptr, false);
                }
            }
        }
        const int swa_tot = static_cast<int>(swa_sl.size());
        for (int off = 0; off < swa_tot; off += max_pos_) {
            const int cnt = std::min(max_pos_, swa_tot - off);
            (void)hipMemcpyAsync(g.dp_sync_dst_slots, swa_sl.data() + off, cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
            for (int i = 0; i < 39; ++i) {
                const uint16_t* kp[kMaxGpus];
                const uint16_t* vp[kMaxGpus];
                for (int q = 0; q < tp_size_; ++q) {
                    kp[q] = static_cast<const uint16_t*>(gpus_[q].k_swa[i]);
                    vp[q] = static_cast<const uint16_t*>(gpus_[q].v_swa[i]);
                }
                gpu::gather_kv_tp_to_dp_bf16(kp, tp_size_, g.dp_k_swa[i], g.dp_sync_dst_slots, cnt, nkv_swa_tp_, HEAD_DIM, st, nullptr, kv_fp8_);
                gpu::gather_kv_tp_to_dp_bf16(vp, tp_size_, g.dp_v_swa[i], g.dp_sync_dst_slots, cnt, nkv_swa_tp_, V_HEAD_DIM, st, nullptr, kv_fp8_);
            }
        }
    }
    // Sync before local slots_by_rank / swa_slots_by_rank vectors leave scope (prevents freed-heap DMA!).
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(aql_->stream(r));
    }
}

void MiMoV2ModelPackage::ensure_kv_on_tp4_batch(const std::vector<GenerationRequest*>& reqs) {
    if (!dp4_ep4_ready_) return;
    std::array<std::vector<int32_t>, kMaxGpus> owner_slots;
    std::array<std::vector<int32_t>, kMaxGpus> owner_swa_slots;
    int synced_reqs = 0;
    for (auto* req : reqs) {
        int owner = req->dp_rank;
        if (owner < 0 || owner >= tp_size_) continue;
        const int need_len = std::min(req->dp4_kv_valid_len, static_cast<int>(req->kv_slot_ids.size()));
        if (req->tp4_kv_valid_len < need_len) {
            int beg = std::max(0, req->tp4_kv_valid_len);
            const bool use_swa_ring = (swa_ring_pool_ && req->swa_ring_slot >= 0);
            const int32_t rb = use_swa_ring ? (1 + req->swa_ring_slot * swa_ring_stride_) : 0;
            const int swa_beg = use_swa_ring ? std::max(beg, need_len - swa_ring_stride_) : beg;
            for (int p = beg; p < need_len; ++p) {
                owner_slots[owner].push_back(req->kv_slot_ids[p]);
            }
            for (int p = swa_beg; p < need_len; ++p) {
                owner_swa_slots[owner].push_back(use_swa_ring ? (rb + (p % swa_ring_stride_)) : req->kv_slot_ids[p]);
            }
            req->tp4_kv_valid_len = need_len;
            ++synced_reqs;
        }
    }
    if (synced_reqs == 0) return;
    kv_hotswitch_dp4_to_tp4_ += synced_reqs;
    // Cross-GPU barrier: ensure all DP owners' KV writes are visible before peer xGMI scatter!
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(aql_->stream(r));
    }
    for (int owner = 0; owner < tp_size_; ++owner) {
        const auto& sl = owner_slots[owner];
        const auto& swa_sl = owner_swa_slots[owner];
        if (sl.empty() && swa_sl.empty()) continue;
        const int tot = static_cast<int>(sl.size());
        for (int off = 0; off < tot; off += max_pos_) {
            const int cnt = std::min(max_pos_, tot - off);
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& go = gpus_[owner];
                (void)hipMemcpyAsync(g.dp_sync_slots, sl.data() + off, cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
                for (int i = 0; i < 9; ++i) {
                    gpu::scatter_kv_dp_to_tp_bf16(go.dp_k_full[i], static_cast<uint16_t*>(g.k_full[i]), g.dp_sync_slots, cnt, NKV_FULL_DP4, r / kv_full_rep_, nkv_full_tp_, HEAD_DIM, st, nullptr, kv_fp8_);
                    gpu::scatter_kv_dp_to_tp_bf16(go.dp_v_full[i], static_cast<uint16_t*>(g.v_full[i]), g.dp_sync_slots, cnt, NKV_FULL_DP4, r / kv_full_rep_, nkv_full_tp_, V_HEAD_DIM, st, nullptr, kv_fp8_);
                }
                if (has_dflash_) {
                    for (int i = 0; i < 5; ++i) {
                        gpu::scatter_kv_dp_to_tp_bf16(go.dp_df_k[i], g.df_k[i], g.dp_sync_slots, cnt, tp_size_, r, nkv_df_tp_, 128, st, nullptr, false);
                        gpu::scatter_kv_dp_to_tp_bf16(go.dp_df_v[i], g.df_v[i], g.dp_sync_slots, cnt, tp_size_, r, nkv_df_tp_, 128, st, nullptr, false);
                    }
                }
            }
        }
        const int swa_tot = static_cast<int>(swa_sl.size());
        for (int off = 0; off < swa_tot; off += max_pos_) {
            const int cnt = std::min(max_pos_, swa_tot - off);
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& go = gpus_[owner];
                (void)hipMemcpyAsync(g.dp_sync_dst_slots, swa_sl.data() + off, cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
                for (int i = 0; i < 39; ++i) {
                    gpu::scatter_kv_dp_to_tp_bf16(go.dp_k_swa[i], static_cast<uint16_t*>(g.k_swa[i]), g.dp_sync_dst_slots, cnt, tp_size_, r, nkv_swa_tp_, HEAD_DIM, st, nullptr, kv_fp8_);
                    gpu::scatter_kv_dp_to_tp_bf16(go.dp_v_swa[i], static_cast<uint16_t*>(g.v_swa[i]), g.dp_sync_dst_slots, cnt, tp_size_, r, nkv_swa_tp_, V_HEAD_DIM, st, nullptr, kv_fp8_);
                }
            }
        }
        // Sync per owner so g.dp_sync_slots / g.dp_sync_dst_slots are not overwritten by next owner!
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
    }
}

void MiMoV2ModelPackage::ensure_kv_on_tp4(GenerationRequest& req) {
    std::vector<GenerationRequest*> one = {&req};
    ensure_kv_on_tp4_batch(one);
}

void MiMoV2ModelPackage::on_request_finished(GenerationRequest& req) {
    if (!cfg_.enable_prefix_cache) return;
    if (dp4_ep4_ready_ && req.dp_rank >= 0 && req.tp4_kv_valid_len < req.dp4_kv_valid_len) {
        ensure_kv_on_tp4(req);
    }
}

void MiMoV2ModelPackage::on_requests_finished(const std::vector<GenerationRequest*>& reqs) {
    if (!cfg_.enable_prefix_cache || !dp4_ep4_ready_ || reqs.empty()) return;
    ensure_kv_on_tp4_batch(reqs);
}
void MiMoV2ModelPackage::build_express_aql_program() {
    aql_->reset_programs();
    // Choose solo Express AQL mode:
    //   mode 0 = standard M=8 (block_size=8, K=7)
    //   mode 1 = direct16 (block_size=16, K=15, 1-pass DFlash with 15 MASK tokens)
    //   mode 2 = chained16 (block_size=15, K=14, 2-step chained DFlash 7+7)
    int solo_blk = select_adaptive_block_size(1, cfg_.adaptive_spec, cfg_.spec_block_size, 0.0, true, solo_m16_mode_);
    if (solo_blk == 16) {
        if (solo_m16_mode_ == "direct16") {
            express_mode_ = 1;
            express_block_size_ = 16;
        } else {
            express_mode_ = 2;
            express_block_size_ = 16;
        }
    } else {
        express_mode_ = 0;
        express_block_size_ = 8;
    }
    const int M_tgt = express_block_size_;
    const bool is_m16 = (M_tgt > 8);
    const int swa_n_slots = is_m16 ? ((M_tgt + 1) >> 1) : M_tgt;
    const int full_m16_splits = 68;
    const int df_m16_splits = 68;
    const int moear_cov5 = tp_size_ == 8 ? 336 : 304;
    const int full_qkv_wgs = 32 + nq_tp_ * 6 + nkv_full_tp_ * 10;
    const int swa_qkv_wgs = 32 + nq_tp_ * 6 + nkv_swa_tp_ * 10 + nq_tp_ * swa_n_slots;

    std::fprintf(stderr, "[laminar] Building %d-GPU Express AQL program: mode=%s (M_tgt=%d, K=%d)\n",
                 tp_size_, express_mode_ == 0 ? "M8" : (express_mode_ == 1 ? "direct16" : "chained16"),
                 M_tgt, M_tgt - 1);

    const int sp_dec_cus = aql_->spatial_cu_mask_valid() ? aql_->spatial_plan().decode_cus : 0;
    const int sp_wide_cus = aql_->spatial_wide_valid() ? aql_->spatial_plan().wide_decode_cus : 0;
    const int n_progs = (sp_dec_cus >= 132) ? ((sp_wide_cus >= 132) ? 3 : 2) : 1;
    for (int pi = 0; pi < n_progs; ++pi) {
    const int prog_sel = (pi == 0) ? 0 : ((pi == 1) ? 2 : 3);
    const int active_cus = (pi == 0) ? 304 : ((pi == 1) ? sp_dec_cus : sp_wide_cus);
    // Grid-match persistent MoE (exact 2 waves on 266 / 228 CUs!) & split-KV full attention
    const int pers_wgs = (pi == 0) ? 608 : std::min(608, std::max(264, (active_cus * 2) & ~7));
    const int full_splits = (pi == 0) ? 152 : std::max(32, std::min(152, pers_wgs / (nq_tp_ / 4)));
    for (int r = 0; r < tp_size_; ++r) {
        auto& g = gpus_[r];
        auto add = [&](int kid, const auto& arg, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                       uint16_t wg = 256, int cov5 = 0, bool bar = true,
                       int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT) {
            aql_->add_op(r, kid, &arg, static_cast<int>(sizeof(arg)), gx, gy, gz, wg, prog_sel, cov5, bar,
                         acq, rel);
        };
        auto add_tp = [&](int kid, const auto& arg, uint32_t gx, uint32_t gy, uint32_t gz,
                          uint16_t wg, int cov5 = 0, bool bar = true,
                          int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT) {
            aql_->add_op_tp(r, kid, arg, gx, gy, gz, wg, prog_sel, cov5, bar, acq, rel);
        };
        // On SpatialExpress lanes (prog_sel 2 or 3): flip GPU-side decode_active flag to 1 (<0.4 us)
        // so SpatialBulk's phase gate yields ONLY before HBM/xGMI-heavy MoE & Prefill-AR!
        if (pi > 0 && aql_->decode_gate_flag(r) != nullptr) {
            DecodeGateArgs dg_set{aql_->decode_gate_flag(r), 1u, 0u};
            add(K_GLUE_DECODE_GATE_WRITE, dg_set, 1, 1, 1, 64, 0, false);
        }
        // 0) Embed gather [M_tgt, 4096] into dedicated Express scratch (100% isolated from Bulk Prefill!)
        EmbedGatherArgs eg{g.cand_tokens, g.embed_w, g.exp_resid_a, M_tgt, H_DIM};
        add(K_GLUE_EMBED_GATHER, eg, static_cast<uint32_t>(M_tgt), 1, 1, 256, 32);
        // 1) Layer 0 (Full Attn + Dense MLP)
        const auto& l0 = g.layers[0];
        MoearQkvParams mq0{};
        for (int p = 0; p < tp_size_; ++p) mq0.ipc[p] = mq_ipc_ptrs_[p];
        mq0.resid = g.exp_resid_a; mq0.gamma = l0.in_norm; mq0.res_out = g.exp_resid_b;
        mq0.q_act = g.mq_q_act; mq0.s_act = g.mq_s_act; mq0.ss_buf = g.mq_ss_buf; mq0.ch_ready = g.mq_ch_ready;
        mq0.wq_pack = l0.wq_p; mq0.sq = l0.sq; mq0.positions = g.positions; mq0.cos_sin_cache = g.cs_full;
        mq0.locations = g.locations; mq0.q_out = g.exp_q_buf; mq0.k_cache = g.k_full[0]; mq0.v_cache = g.v_full[0];
        mq0.ctl = g.mq_ctl; mq0.k_stride0 = nkv_full_tp_ * HEAD_DIM; mq0.v_stride0 = nkv_full_tp_ * V_HEAD_DIM;
        mq0.rank = r; mq0.tp = tp_size_; mq0.M = M_tgt; mq0.num_q_heads = nq_tp_; mq0.num_kv_heads = nkv_full_tp_;
        mq0.skip_ar = 1; mq0.cos_sin_bf16 = 1; mq0.eps = EPS; mq0.v_scale = v_scale_;
        mq0.swa_mode = kv_fp8_ ? 2 : 0;
        add_tp(is_m16 ? K_MOEAR_QKV_FAST16_M16_SKIPAR : K_MOEAR_QKV_FAST16_SKIPAR,
            mq0, full_qkv_wgs, 1, 1, 1024, moear_cov5);

        VerifyAttnParams va0{};
        va0.q = g.exp_q_buf; va0.k_cache = g.k_full[0]; va0.v_cache = g.v_full[0];
        va0.qo_indptr = g.qo_indptr; va0.kv_indptr = g.kv_indptr; va0.kv_indices = g.kv_indices;
        va0.cache_loc = g.locations_i32; va0.out = g.exp_attn_out; va0.part_o = g.va_part_o; va0.part_ml = g.va_part_ml;
        va0.k_stride0 = nkv_full_tp_ * HEAD_DIM; va0.v_stride0 = nkv_full_tp_ * V_HEAD_DIM;
        va0.bs = 1; va0.max_q_len = M_tgt; va0.nq = nq_tp_; va0.nkv = nkv_full_tp_; va0.sliding_window = -1;
        va0.num_splits = is_m16 ? full_m16_splits : full_splits;
        va0.append_extend_kv = 1; va0.d_qk = 192; va0.is_causal = 1; va0.sm_scale = SM_SCALE_TARGET;
        va0.kv_fp8 = kv_fp8_ ? 1 : 0;
        va0.k_scale_val = 1.0f; va0.v_scale_val = 1.0f; va0.done_cnt = is_m16 ? nullptr : g.va_done_cnt;
        if (is_m16) {
            add(K_VERIFY_ATTN_FULL_M16_S1, va0, 1, nq_tp_ / 4, static_cast<uint32_t>(full_m16_splits), 256);
            add(K_VERIFY_ATTN_SPLIT_S2, va0, 1, nq_tp_, static_cast<uint32_t>(M_tgt * 2), 256);
        } else {
            add(kv_fp8_ ? K_VERIFY_ATTN_FULL_BS1_1L_FP8 : K_VERIFY_ATTN_FULL_BS1_1L, va0, static_cast<uint32_t>(full_splits * (nq_tp_ / 4)), 1, 1, 256);
        }
        XgpuOParams xo0{};
        for (int p = 0; p < tp_size_; ++p) xo0.ipc[p] = xo_ipc_ptrs_[p];
        xo0.attn_out = g.exp_attn_out; xo0.w_pack = l0.wo_p; xo0.w_scale = l0.wo_s;
        xo0.resid = g.exp_resid_b; xo0.gamma = l0.post_norm; xo0.res_out = g.exp_resid_a; xo0.norm_out = g.exp_norm_buf;
        xo0.ss_buf = g.xo_ss_buf; xo0.ss_tag = g.xo_ss_tag; xo0.ctl = g.xo_ctl;
        xo0.rank = r; xo0.tp = tp_size_; xo0.M = M_tgt; xo0.eps = EPS;
        add_tp(is_m16 ? K_XGPU_O_FAST16_W8A16_M16 : K_XGPU_O_FAST16_W8A16,
            xo0, static_cast<uint32_t>(256 + M_tgt), 1, 1, 512);

        DenseMlpParams dm0{g.exp_norm_buf, l0.w13_p, l0.s13, l0.w2_p, l0.s2,
                               g.dm_xq, g.dm_xs, g.dm_inter, g.dm_aq, g.dm_as, g.exp_dense_out, M_tgt};
        add(K_DENSE_GU_SILU, dm0, dense_inter_tp_ / 16, 1, 1, 512, 96);
        add(K_DENSE_DOWN, dm0, 256, 1, 1, 512, 96);

        // 2) Layers 1..47 (39 SWA-128 + 8 Full-Attn, all 47 MXFP4 MoE via persistent_layer_m8 or m16!)
        for (int lid = 1; lid < NUM_LAYERS; ++lid) {
            const auto& lw = g.layers[lid];
            const bool prev_dense = (lid == 1);
            const void* xp = prev_dense ? static_cast<const void*>(g.exp_dense_out) : static_cast<const void*>(g.exp_moe_down_buf);
            const void* mi = prev_dense ? nullptr : static_cast<const void*>(g.exp_moe_ids);

            if (lw.is_swa) {
                int si = swa_layer_map_[lid];
                MoearQkvParams mq{};
                for (int p = 0; p < tp_size_; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
                mq.x_partial = xp; mq.moe_ids = mi; mq.resid = g.exp_resid_a; mq.gamma = lw.in_norm; mq.res_out = g.exp_resid_b;
                mq.q_act = g.mq_q_act; mq.s_act = g.mq_s_act; mq.ss_buf = g.mq_ss_buf; mq.ch_ready = g.mq_ch_ready;
                mq.wq_pack = lw.wq_p; mq.sq = lw.sq; mq.positions = g.positions; mq.cos_sin_cache = g.cs_swa;
                mq.locations = swa_ring_pool_ ? g.swa_locations : g.locations;
                mq.q_out = g.exp_q_buf; mq.k_cache = g.k_swa[si]; mq.v_cache = g.v_swa[si];
                mq.ctl = g.mq_ctl; mq.k_stride0 = nkv_swa_tp_ * HEAD_DIM; mq.v_stride0 = nkv_swa_tp_ * V_HEAD_DIM;
                mq.rank = r; mq.tp = tp_size_; mq.M = M_tgt; mq.num_q_heads = nq_tp_; mq.num_kv_heads = nkv_swa_tp_;
                mq.skip_ar = 0; mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
                mq.swa_out = g.exp_attn_out; mq.swa_qo_indptr = g.qo_indptr; mq.swa_kv_indptr = g.win_kv_indptr;
                mq.swa_kv_indices = g.win_kv_indices; mq.swa_sinks = lw.sink;
                mq.swa_bs = 1; mq.swa_max_q_len = M_tgt; mq.swa_window = 128; mq.swa_sink_bf16 = 1;
                mq.swa_append_extend_kv = 1; mq.swa_sm_scale = SM_SCALE_TARGET;
                mq.swa_mode = 1 | (kv_fp8_ ? 2 : 0);
                int swa_kid = is_m16
                                  ? (kv_fp8_
                                         ? (prev_dense ? K_MOEAR_QKV_SWA_M16_AR_NOID_FP8 : K_MOEAR_QKV_SWA_M16_AR_IDS_FP8)
                                         : (prev_dense ? K_MOEAR_QKV_SWA_M16_AR_NOID : K_MOEAR_QKV_SWA_M16_AR_IDS))
                                  : (kv_fp8_
                                         ? (prev_dense ? K_MOEAR_QKV_SWA_AR_NOID_FP8 : K_MOEAR_QKV_SWA_AR_IDS_FP8)
                                         : (prev_dense ? K_MOEAR_QKV_SWA_AR_NOID : K_MOEAR_QKV_SWA_AR_IDS));
                const int swa_rel = (aux_slot_for_layer(lid - 1) >= 0) ? HSA_FENCE_AGENT : HSA_FENCE_NONE;
                add_tp(swa_kid, mq, swa_qkv_wgs, 1, 1, 1024, moear_cov5, true, HSA_FENCE_NONE, swa_rel);
            } else {
                int fi = full_layer_map_[lid];
                MoearQkvParams mq{};
                for (int p = 0; p < tp_size_; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
                mq.x_partial = xp; mq.moe_ids = mi; mq.resid = g.exp_resid_a; mq.gamma = lw.in_norm; mq.res_out = g.exp_resid_b;
                mq.q_act = g.mq_q_act; mq.s_act = g.mq_s_act; mq.ss_buf = g.mq_ss_buf; mq.ch_ready = g.mq_ch_ready;
                mq.wq_pack = lw.wq_p; mq.sq = lw.sq; mq.positions = g.positions; mq.cos_sin_cache = g.cs_full;
                mq.locations = g.locations; mq.q_out = g.exp_q_buf; mq.k_cache = g.k_full[fi]; mq.v_cache = g.v_full[fi];
                mq.ctl = g.mq_ctl; mq.k_stride0 = nkv_full_tp_ * HEAD_DIM; mq.v_stride0 = nkv_full_tp_ * V_HEAD_DIM;
                mq.rank = r; mq.tp = tp_size_; mq.M = M_tgt; mq.num_q_heads = nq_tp_; mq.num_kv_heads = nkv_full_tp_;
                mq.skip_ar = 0; mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
                mq.swa_mode = kv_fp8_ ? 2 : 0;
                add_tp(is_m16 ? K_MOEAR_QKV_FAST16_M16_AR_IDS : K_MOEAR_QKV_FAST16_AR_IDS,
                    mq, full_qkv_wgs, 1, 1, 1024, moear_cov5);

                VerifyAttnParams va{};
                va.q = g.exp_q_buf; va.k_cache = g.k_full[fi]; va.v_cache = g.v_full[fi];
                va.qo_indptr = g.qo_indptr; va.kv_indptr = g.kv_indptr; va.kv_indices = g.kv_indices;
                va.cache_loc = g.locations_i32; va.out = g.exp_attn_out; va.part_o = g.va_part_o; va.part_ml = g.va_part_ml;
                va.k_stride0 = nkv_full_tp_ * HEAD_DIM; va.v_stride0 = nkv_full_tp_ * V_HEAD_DIM;
                va.bs = 1; va.max_q_len = M_tgt; va.nq = nq_tp_; va.nkv = nkv_full_tp_; va.sliding_window = -1;
                va.num_splits = is_m16 ? full_m16_splits : full_splits;
                va.append_extend_kv = 1; va.d_qk = 192; va.is_causal = 1; va.sm_scale = SM_SCALE_TARGET;
                va.kv_fp8 = kv_fp8_ ? 1 : 0;
                va.k_scale_val = 1.0f; va.v_scale_val = 1.0f; va.done_cnt = is_m16 ? nullptr : g.va_done_cnt;
                if (is_m16) {
                    add(K_VERIFY_ATTN_FULL_M16_S1, va, 1, nq_tp_ / 4, static_cast<uint32_t>(full_m16_splits), 256);
                    add(K_VERIFY_ATTN_SPLIT_S2, va, 1, nq_tp_, static_cast<uint32_t>(M_tgt * 2), 256);
                } else {
                    add(kv_fp8_ ? K_VERIFY_ATTN_FULL_BS1_1L_FP8 : K_VERIFY_ATTN_FULL_BS1_1L, va, static_cast<uint32_t>(full_splits * (nq_tp_ / 4)), 1, 1, 256);
                }
            }
            if (int slot = aux_slot_for_layer(lid - 1); slot >= 0) {
                AuxCaptureArgs ac{g.exp_resid_b, g.exp_aux_cat, slot, M_tgt};
                add(K_GLUE_AUX_CAPTURE, ac, static_cast<uint32_t>(M_tgt), 1, 1, 256, 24, false);
            }

            PersistentLayerArgs pla{};
            for (int p = 0; p < tp_size_; ++p) pla.p.ipc[p] = xo_ipc_ptrs_[p];
            pla.p.attn_out = g.exp_attn_out; pla.p.wo_pack = lw.wo_p; pla.p.wo_scale = lw.wo_s;
            pla.p.resid = g.exp_resid_b; pla.p.gamma = lw.post_norm; pla.p.res_out = g.exp_resid_a; pla.p.norm_out = g.exp_norm_buf;
            pla.p.ss_buf = g.xo_ss_buf; pla.p.ss_tag = g.xo_ss_tag; pla.p.ctl = g.xo_ctl;
            pla.p.router_part = g.xo_router_part; pla.p.router_flags = g.xo_router_flags;
            pla.p.router_w = lw.router_w_p; pla.p.router_bias = lw.router_b;
            pla.p.ids = g.exp_moe_ids; pla.p.tw = g.exp_moe_tw;
            pla.p.xq_eo = g.moe_xq_v14; pla.p.xs_eo = g.moe_xs_v14;
            pla.p.w13_p = lw.w13_v14; pla.p.w2_p = lw.w2_v14;
            pla.p.inter_q = g.moe_inter_q_v14; pla.p.inter_s = g.moe_inter_s_v14;
            pla.p.down = g.exp_moe_down_buf; pla.p.grp_exp = g.moe_grp_exp; pla.p.grp_cnt = g.moe_grp_cnt;
            pla.p.grp_slots = g.moe_grp_slots; pla.p.num_grps = g.moe_num_grps; pla.p.pflags = g.pflags;
            pla.p.rank = r; pla.p.tp = tp_size_; pla.p.M = M_tgt; pla.p.eps = EPS; pla.p.router_packed = 1;
            pla.p.valid_rows = (!is_m16 && dflash_prob_prune_tau_ > 0.0f) ? g.dflash_valid_rows : nullptr;
            pla.total_wgs = pers_wgs;
            const int pers_acq = (lid == 1) ? HSA_FENCE_AGENT : HSA_FENCE_NONE;
            const int pers_rel = (lid < NUM_LAYERS - 1) ? HSA_FENCE_NONE : HSA_FENCE_AGENT;
            add_tp(is_m16 ? K_PERSISTENT_LAYER_M16 : K_PERSISTENT_LAYER_M8, pla, static_cast<uint32_t>(pers_wgs), 1, 1, 512, 0, true, pers_acq, pers_rel);
        }

        // Final L47 topk_reduce + TP all-reduce + aux slot 4 capture
        TopkReduceArgs tr47{g.exp_moe_down_buf, g.exp_moe_ids, g.exp_dense_out, M_tgt};
        add(K_TP4_V17_TOPK_VEC, tr47, 2, static_cast<uint32_t>(M_tgt), 1, 256);

        Ep4Params ar47{};
        ar47.rank = r; ar47.M_local = M_tgt; ar47.epoch = 0; ar47.routing_mode = 0;
        std::memcpy(ar47.xcc_peer_map, aql_->xcc_peer_map(r), sizeof(ar47.xcc_peer_map));
        ar47.ep_y_in = g.exp_dense_out; ar47.y_local_out = g.exp_norm_buf;
        std::memcpy(ar47.ipc, aql_->ep4_ipcs(), tp_size_ * sizeof(ar47.ipc[0]));
        add_tp(K_XGMI_TP4_AR_BF16, ar47, 64, 1, 1, 256, -1);

        // 3) Exact BF16 MFMA Target Verify LM-Head (also updates g.exp_resid_a += g.exp_norm_buf!)
        AddRmsNormArgs fn_arg{g.exp_norm_buf, g.exp_resid_a, g.final_norm, g.tv_hidden, M_tgt, EPS};
        add(K_GLUE_ADD_RMSNORM, fn_arg, static_cast<uint32_t>(M_tgt), 1, 1, 256, 40);

        AuxCaptureArgs ac4{g.exp_resid_a, g.exp_aux_cat, 4, M_tgt};
        add(K_GLUE_AUX_CAPTURE, ac4, static_cast<uint32_t>(M_tgt), 1, 1, 256, 24, false);

        if (!is_m16 && enable_targeted_verify_i8_) {
            // 1-launch W8A16 Targeted INT8->BF16 Bit-Exact Verify + inline greedy chain walk (~69 us vs ~102 us)!
            TvI8Params tvp{};
            for (int p = 0; p < tp_size_; ++p) tvp.ipc[p] = tv_ipc_ptrs_[p];
            tvp.x_in = g.tv_hidden; tvp.res_in = nullptr; tvp.gamma = g.final_norm;
            tvp.w_i8_pack = g.lm_i8_pack; tvp.w_meta = g.lm_tv_meta; tvp.w_bf16 = g.lm_bf16;
            tvp.cand = g.cand_tokens; tvp.seq_lens = g.prefix_lens;
            tvp.valid_rows = (dflash_prob_prune_tau_ > 0.0f) ? g.dflash_valid_rows : nullptr;
            tvp.hidden = g.tv_hidden; tvp.xq_pack = g.tv_xq_pack; tvp.meta = g.tv_meta;
            tvp.part_blk = g.tv_part_blk; tvp.rowflag = nullptr; tvp.tp_out = g.tv_tp_out; tvp.ctl = g.tv_ctl;
            tvp.draft_ids = g.draft_ids; tvp.accept_lens = g.accept_lens; tvp.accept_index = g.accept_index;
            tvp.bonus_tokens = g.bonus_tokens; tvp.new_seq_lens = g.new_seq_lens;
            tvp.shard_rows = g.shard_rows; tvp.vocab_size = vocab_size_;
            tvp.n16_total = g.nvb * 4; tvp.nvalid = g.shard_rows;
            tvp.rank = r; tvp.tp = tp_size_; tvp.M = M_tgt | (1 << 18); tvp.eps = EPS;
            add_tp(K_TV_I8_VERIFY_NORES, tvp, static_cast<uint32_t>(g.nvb * 2 + M_tgt), 1, 1, 512, 0, true, HSA_FENCE_AGENT);

            StepAdvanceArgs sadv{g.prefix_lens, g.new_seq_lens, g.accept_lens, g.bonus_tokens, g.draft_ids,
            g.out_hist, g.acc_hist, g.step_cnt,
            g.req_to_token, g.df_ctx_pos, g.df_ctx_loc, max_pos_};
            add(K_GLUE_STEP_ADVANCE, sadv, 1, 1, 1, 64, 0, true, HSA_FENCE_AGENT);
        } else {
            DraftHeadParams vhp{};
            for (int p = 0; p < tp_size_; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
            vhp.hidden = g.tv_hidden; vhp.select_index = nullptr;
            vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
            vhp.part = g.vdh_part; vhp.topk_index = g.tv_pred_ids; vhp.ctl = g.vdh_ctl;
            vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
            vhp.rank = r; vhp.tp = tp_size_; vhp.bs = M_tgt; vhp.topk = 1;
            vhp.valid_rows = (!is_m16 && dflash_prob_prune_tau_ > 0.0f) ? g.dflash_valid_rows : nullptr;
            add_tp(K_DRAFT_HEAD_BF16_M8, vhp, 1216, 1, 1, 256);

            // 4) Autonomous GPU greedy chain walk + step advance (capped at valid_rows when L0 prob pre-trim active!)
            VerifyAdvanceArgs va_adv{g.cand_tokens, g.tv_pred_ids, g.prefix_lens, g.new_seq_lens,
            g.accept_lens, g.bonus_tokens, g.draft_ids, g.out_hist, g.acc_hist, g.step_cnt,
            g.req_to_token, g.df_ctx_pos, g.df_ctx_loc, max_pos_, M_tgt,
            (!is_m16 && dflash_prob_prune_tau_ > 0.0f) ? g.dflash_valid_rows : nullptr};
            add(K_GLUE_VERIFY_ADVANCE, va_adv, 1, 1, 1, 64, 0, true, HSA_FENCE_AGENT);
        }

        // 5) 5-Layer DFlash Speculative Draft (100% GPU-resident!)
        if (has_dflash_) {
            const bool overlap_df_pre = (pi == 0 && (express_mode_ == 0 || express_mode_ == 1));
            if (overlap_df_pre) {
                int pre_flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 6) | (1 << 8) | (1 << 11);
                DflashPreDraftParams prep{};
                prep.bonus_tokens = g.bonus_tokens; prep.prefix_lens = g.prefix_lens;
                prep.req_pool_indices = g.req_pool_idx; prep.req_to_token = g.req_to_token;
                prep.embed_weight = g.embed_w; prep.block_ids_out = g.block_ids;
                prep.positions_out = g.df_pos; prep.cache_loc_out = g.df_loc;
                prep.g_out_cache_loc = g.df_loc_i32; prep.g_input_embeds = g.exp_df_emb;
                prep.qo_indptr = g.qo_indptr; prep.kv_indptr = g.df_kv_indptr; prep.kv_indices = g.df_kv_indices;
                prep.req_to_token_stride = max_pos_; prep.req_to_token_width = max_pos_;
                prep.mask_token_id = MASK_TOKEN_ID; prep.bs = 1; prep.block_size = M_tgt; prep.hidden_size = H_DIM;
                prep.full_wgs_per_req = 1; prep.flags = pre_flags;
                add(K_DFLASH_PRE_SETUP, prep, static_cast<uint32_t>(1 + M_tgt + 1), 1, 1, 256);
            }
            // 5a) Materialize target context KV for accepted rows [0..M_tgt) using isolated Express scratch!
            XgpuOParams fcp{};
            for (int p = 0; p < tp_size_; ++p) fcp.ipc[p] = xo_ipc_ptrs_[p];
            fcp.attn_out = g.exp_aux_cat; fcp.w_pack = g.df_fc_p; fcp.gamma = g.df_hnorm;
            fcp.norm_out = g.exp_df_ctx_h; fcp.ss_buf = g.xo_ss_buf; fcp.ss_tag = g.xo_ss_tag; fcp.ctl = g.xo_ctl;
            fcp.rank = r; fcp.tp = tp_size_; fcp.M = M_tgt; fcp.eps = EPS;
            add_tp(is_m16 ? K_XGPU_O_FC5120_M16 : K_XGPU_O_FC5120,
                fcp, is_m16 ? 288u : 272u, 1, 1, 256, 0, !overlap_df_pre);

            DraftLinearK4096Args lka{g.exp_df_ctx_h, g.df_flat_kv_p, g.exp_df_flat_kv, M_tgt, df_flat_kv_n_tp_};
            add(K_DRAFT_LINEAR_K4096, lka, df_flat_kv_n_tp_ / 16, 1, 1, 512);

            if (overlap_df_pre) {
                DraftNormArgs dn0{g.exp_df_emb, g.df_layers[0].in_norm, g.exp_df_h, M_tgt, EPS};
                add(K_GLUE_RMSNORM, dn0, static_cast<uint32_t>(M_tgt), 1, 1, 256, 32, false);
            }

            DraftCtxKvArgs dck{};
            dck.flat_kv = g.exp_df_flat_kv;
            for (int i = 0; i < 5; ++i) {
                dck.k_norm_w[i] = g.df_layers[i].k_norm;
                dck.k_caches[i] = g.df_k[i];
                dck.v_caches[i] = g.df_v[i];
            }
            dck.cos_sin_cache = g.cs_swa; dck.positions = g.df_ctx_pos; dck.kv_loc = g.df_ctx_loc;
            dck.k_stride_tok = nkv_df_tp_ * 128; dck.v_stride_tok = nkv_df_tp_ * 128;
            dck.M = M_tgt; dck.nkv = nkv_df_tp_; dck.rotary_dim = 64; dck.eps = EPS; dck.v_scale = DFLASH_V_SCALE; dck.bf16_table = 1;
            add(K_GLUE_DRAFT_CTX_KV, dck, static_cast<uint32_t>(M_tgt * 5 * nkv_df_tp_), 1, 1, 128);

            auto emit_5l_dflash_pass = [&](int df_M, int32_t* qo_ptr, int32_t* kv_ind_ptr,
                                           int64_t* pos_ptr, int64_t* loc_ptr, int32_t* loc32_ptr,
                                           int64_t* out_next_ptr, bool skip_init_norm = false) {
                const bool df_is_m16 = (df_M > 8);
                if (!skip_init_norm) {
                    DraftNormArgs dn0{g.exp_df_emb, g.df_layers[0].in_norm, g.exp_df_h, df_M, EPS};
                    add(K_GLUE_RMSNORM, dn0, static_cast<uint32_t>(df_M), 1, 1, 256, 32);
                }
                uint16_t* df_res_cur = g.exp_df_emb;
                uint16_t* df_res_alt = g.exp_df_res;
                for (int di = 0; di < 5; ++di) {
                    const auto& dl = g.df_layers[di];
                    DraftQkvArgs dqkv{};
                    dqkv.x = g.exp_df_h; dqkv.w_pack = dl.qkv_p; dqkv.q_weight = dl.q_norm; dqkv.k_weight = dl.k_norm;
                    dqkv.cos_sin_cache = g.cs_swa; dqkv.positions = pos_ptr; dqkv.kv_loc = loc_ptr;
                    dqkv.q_out = g.exp_df_q; dqkv.k_cache = g.df_k[di]; dqkv.v_cache = g.df_v[di];
                    dqkv.head_buf = g.xo_qkv_head_buf; dqkv.cnt = g.xo_qkv_cnt;
                    dqkv.M = df_M; dqkv.NHQ = nq_tp_; dqkv.NHK = nkv_df_tp_; dqkv.rotary_dim = 64; dqkv.eps = EPS;
                    dqkv.q_stride_tok = nq_tp_ * 128; dqkv.q_stride_head = 128;
                    dqkv.k_stride_tok = nkv_df_tp_ * 128; dqkv.k_stride_head = 128;
                    dqkv.v_stride_tok = nkv_df_tp_ * 128; dqkv.v_stride_head = 128;
                    dqkv.bf16_table = 1; dqkv.pos_i64 = 1; dqkv.loc_i64 = 1;
                    add(K_DRAFT_QKV_ROPE_KV, dqkv, (nq_tp_ + 2 * nkv_df_tp_) * 8, 1, 1, 512);

                    VerifyAttnParams dva{};
                    dva.q = g.exp_df_q; dva.k_cache = g.df_k[di]; dva.v_cache = g.df_v[di];
                    dva.qo_indptr = qo_ptr; dva.kv_indptr = kv_ind_ptr; dva.kv_indices = g.df_kv_indices;
                    dva.cache_loc = loc32_ptr; dva.sinks = dl.sink; dva.out = g.exp_df_attn;
                    dva.part_o = g.va_part_o; dva.part_ml = g.va_part_ml;
                    dva.k_stride0 = nkv_df_tp_ * 128; dva.v_stride0 = nkv_df_tp_ * 128;
                    dva.bs = 1; dva.max_q_len = df_M; dva.nq = nq_tp_; dva.nkv = nkv_df_tp_; dva.sliding_window = -1;
                    dva.num_splits = df_is_m16 ? df_m16_splits : 33;
                    dva.sink_bf16 = 1; dva.append_extend_kv = 1; dva.d_qk = 128; dva.is_causal = 0;
                    dva.sm_scale = SM_SCALE_DFLASH; dva.k_scale_val = 1.0f; dva.v_scale_val = 1.0f;
                    dva.done_cnt = df_is_m16 ? nullptr : g.va_done_cnt;
                    if (df_is_m16) {
                        add(K_VERIFY_ATTN_DFLASH_M16_S1, dva, 1, nq_tp_ / 4, static_cast<uint32_t>(df_m16_splits), 256);
                        add(K_VERIFY_ATTN_SPLIT_S2, dva, 1, nq_tp_, static_cast<uint32_t>(df_M * 2), 256);
                    } else {
                        add(K_VERIFY_ATTN_DFLASH_1L, dva, 33 * (nq_tp_ / 2), 1, 1, 128);
                    }

                    XgpuOParams dxo{};
                    for (int p = 0; p < tp_size_; ++p) dxo.ipc[p] = xo_ipc_ptrs_[p];
                    dxo.attn_out = g.exp_df_attn; dxo.w_pack = dl.o_p; dxo.w_scale = dl.o_s;
                    dxo.resid = df_res_cur; dxo.gamma = dl.post_norm; dxo.res_out = df_res_alt; dxo.norm_out = g.exp_df_h;
                    dxo.ss_buf = g.xo_ss_buf; dxo.ss_tag = g.xo_ss_tag; dxo.ctl = g.xo_ctl;
                    dxo.rank = r; dxo.tp = tp_size_; dxo.M = df_M; dxo.eps = EPS;
                    add_tp(df_is_m16 ? K_XGPU_O_FAST16_W8A16_M16 : K_XGPU_O_FAST16_W8A16,
                        dxo, static_cast<uint32_t>(256 + df_M), 1, 1, 512);

                    bool has_next = (di < 4);
                    DraftMlpFp8Params dfm{};
                    for (int p = 0; p < tp_size_; ++p) dfm.ipc[p] = xo_ipc_ptrs_[p];
                    dfm.x = g.exp_df_h; dfm.w13_pack = dl.w13_p; dfm.s13 = dl.s13; dfm.w2_pack = dl.w2_p; dfm.s2 = dl.s2;
                    dfm.resid = df_res_alt; dfm.gamma = has_next ? g.df_layers[di + 1].in_norm : nullptr;
                    dfm.res_out = df_res_cur; dfm.norm_out = has_next ? g.exp_df_h : nullptr;
                    dfm.xq = g.dfm_xq; dfm.xs = g.dfm_xs; dfm.inter = g.dfm_inter; dfm.aq = g.dfm_aq; dfm.as_ = g.dfm_as;
                    dfm.rdy_x = g.dfm_rdy_x; dfm.rdy_inter = g.dfm_rdy_inter; dfm.rdy_a = g.dfm_rdy_a;
                    dfm.ss_buf = g.xo_ss_buf; dfm.ss_tag = g.xo_ss_tag; dfm.ctl = g.xo_ctl;
                    dfm.rank = r; dfm.tp = tp_size_; dfm.M = df_M; dfm.eps = EPS;
                    int mlp_kid = df_is_m16
                                      ? (has_next ? K_DRAFT_MLP_1L_M16_NORM : K_DRAFT_MLP_1L_M16_NONORM)
                                      : (has_next ? K_DRAFT_MLP_1L_NORM : K_DRAFT_MLP_1L_NONORM);
                    add_tp(mlp_kid, dfm, static_cast<uint32_t>(256 + df_M), 1, 1, 512);
                }

                if (!df_is_m16) {
                    // 1-launch fused RMSNorm + INT8 Draft Head + online exact softmax L0 prob pre-trim (~45 us)!
                    DraftHeadParams dhp{};
                    for (int p = 0; p < tp_size_; ++p) dhp.ipc[p] = edh_ipc_ptrs_[p];
                    dhp.hidden = df_res_cur; dhp.select_index = g.df_sel_idx;
                    dhp.w_pack = g.lm_i8_pack; dhp.w_scale = g.lm_i8_scale;
                    dhp.part = g.edh_part; dhp.topk_index = out_next_ptr; dhp.ctl = g.edh_ctl;
                    dhp.shard_rows = g.shard_rows; dhp.nvb = g.nvb; dhp.nvalid = g.shard_rows;
                    dhp.rank = r; dhp.tp = tp_size_; dhp.bs = df_M - 1; dhp.topk = 1;
                    dhp.norm_w = g.df_norm; dhp.norm_eps = EPS;
                    dhp.valid_rows = (dflash_prob_prune_tau_ > 0.0f) ? g.dflash_valid_rows : nullptr;
                    dhp.prune_tau = dflash_prob_prune_tau_;
                    add_tp(K_DRAFT_HEAD_I8_1K_V2, dhp, static_cast<uint32_t>(g.nvb * 2), 1, 1, 512, 0, true, HSA_FENCE_AGENT);
                } else {
                    DraftNormArgs dfn_f{df_res_cur, g.df_norm, g.exp_df_h, df_M, EPS};
                    add(K_GLUE_RMSNORM, dfn_f, static_cast<uint32_t>(df_M), 1, 1, 256, 32);

                    DraftHeadParams dhp{};
                    for (int p = 0; p < tp_size_; ++p) dhp.ipc[p] = vdh_ipc_ptrs_[p];
                    dhp.hidden = g.exp_df_h; dhp.select_index = g.df_sel_idx;
                    dhp.w_pack = g.lm_bf16_pack; dhp.w_scale = nullptr;
                    dhp.part = g.vdh_part; dhp.topk_index = out_next_ptr; dhp.ctl = g.vdh_ctl;
                    dhp.shard_rows = g.shard_rows; dhp.nvb = g.nvb; dhp.nvalid = g.shard_rows;
                    dhp.rank = r; dhp.tp = tp_size_; dhp.bs = df_M - 1; dhp.topk = 1;
                    add_tp(K_DRAFT_HEAD_BF16_M8, dhp, 1216, 1, 1, 256);
                }
            };

            if (express_mode_ == 0 || express_mode_ == 1) {
                if (!overlap_df_pre) {
                    int pre_flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 6) | (1 << 8) | (1 << 11);
                    DflashPreDraftParams prep{};
                    prep.bonus_tokens = g.bonus_tokens; prep.prefix_lens = g.prefix_lens;
                    prep.req_pool_indices = g.req_pool_idx; prep.req_to_token = g.req_to_token;
                    prep.embed_weight = g.embed_w; prep.block_ids_out = g.block_ids;
                    prep.positions_out = g.df_pos; prep.cache_loc_out = g.df_loc;
                    prep.g_out_cache_loc = g.df_loc_i32; prep.g_input_embeds = g.exp_df_emb;
                    prep.qo_indptr = g.qo_indptr; prep.kv_indptr = g.df_kv_indptr; prep.kv_indices = g.df_kv_indices;
                    prep.req_to_token_stride = max_pos_; prep.req_to_token_width = max_pos_;
                    prep.mask_token_id = MASK_TOKEN_ID; prep.bs = 1; prep.block_size = M_tgt; prep.hidden_size = H_DIM;
                    prep.full_wgs_per_req = 1; prep.flags = pre_flags;
                    add(K_DFLASH_PRE_SETUP, prep, static_cast<uint32_t>(1 + M_tgt + 1), 1, 1, 256);
                }

                emit_5l_dflash_pass(M_tgt, g.qo_indptr, g.df_kv_indptr, g.df_pos, g.df_loc, g.df_loc_i32, g.draft_next, overlap_df_pre);
                int post_flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 6) | (1 << 8);
                if (swa_ring_pool_) post_flags |= (1 << 10);
                DflashPostDraftParams postp{};
                postp.block_ids = g.block_ids; postp.draft_next = g.draft_next;
                postp.positions = g.df_pos; postp.out_cache_loc = g.df_loc;
                postp.req_pool_indices = g.req_pool_idx; postp.prefix_lens = g.prefix_lens;
                postp.req_to_token = g.req_to_token;
                postp.token_mapping = swa_ring_pool_ ? reinterpret_cast<const void*>(static_cast<uintptr_t>(swa_ring_stride_)) : nullptr;
                postp.draft_tokens_out = g.cand_tokens;
                postp.g_input_ids = swa_ring_pool_ ? g.locations : nullptr;
                postp.g_positions = g.positions;
                postp.g_out_cache_loc = g.locations_i32;
                postp.g_seq_lens = swa_ring_pool_ ? g.swa_ring_base : nullptr;
                postp.qo_indptr = g.qo_indptr; postp.kv_indptr = g.kv_indptr; postp.kv_indices = g.kv_indices;
                postp.win_kv_indptr = g.win_kv_indptr; postp.win_kv_indices = g.win_kv_indices;
                postp.win_kv_offsets = g.win_kv_offsets;
                postp.swa_out_cache_loc = swa_ring_pool_ ? g.swa_locations : g.locations;
                postp.req_to_token_stride = max_pos_; postp.bs = 1; postp.block_size = M_tgt;
                postp.swa_size = 128; postp.swa_out_cap = M_tgt; postp.full_wgs_per_req = 1; postp.win_wgs_per_req = 1;
                postp.flags = post_flags;
                add(K_DFLASH_POST_SETUP, postp, 1 + 1 + 1, 1, 1, 256);
            } else {
                int pre_flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 6) | (1 << 8);
                DflashPreDraftParams prep{};
                prep.bonus_tokens = g.bonus_tokens; prep.prefix_lens = g.prefix_lens;
                prep.req_pool_indices = g.req_pool_idx; prep.req_to_token = g.req_to_token;
                prep.embed_weight = g.embed_w; prep.block_ids_out = g.block_ids;
                prep.positions_out = g.df_pos; prep.cache_loc_out = g.df_loc;
                prep.g_out_cache_loc = g.df_loc_i32; prep.g_input_embeds = g.exp_df_emb;
                prep.qo_indptr = g.df_qo_indptr; prep.kv_indptr = g.df_kv_indptr; prep.kv_indices = g.df_kv_indices;
                prep.req_to_token_stride = max_pos_; prep.req_to_token_width = max_pos_;
                prep.mask_token_id = MASK_TOKEN_ID; prep.bs = 1; prep.block_size = 8; prep.hidden_size = H_DIM;
                prep.full_wgs_per_req = 1; prep.flags = pre_flags;
                add(K_DFLASH_PRE_SETUP, prep, 1 + 8 + 1, 1, 1, 256);

                emit_5l_dflash_pass(8, g.df_qo_indptr, g.df_kv_indptr, g.df_pos, g.df_loc, g.df_loc_i32, g.draft_next);

                Chain16Stage2PreArgs s2pre{};
                s2pre.draft_next_1 = g.draft_next; s2pre.prefix_lens = g.prefix_lens;
                s2pre.req_to_token = g.req_to_token; s2pre.embed_w = g.embed_w;
                s2pre.block_ids_2 = g.block_ids_2; s2pre.df_pos_2 = g.df_pos_2;
                s2pre.df_loc_2 = g.df_loc_2; s2pre.df_loc_i32_2 = g.df_loc_i32_2;
                s2pre.df_emb_out = g.exp_df_emb; s2pre.df_kv_indptr_2 = g.df_kv_indptr_2;
                s2pre.df_kv_indices = g.df_kv_indices;
                s2pre.mask_token_id = MASK_TOKEN_ID; s2pre.max_seq = max_pos_; s2pre.hidden_size = H_DIM;
                add(K_GLUE_CHAIN16_STAGE2_PRE, s2pre, 9, 1, 1, 256, static_cast<int>(sizeof(s2pre)));

                emit_5l_dflash_pass(8, g.df_qo_indptr, g.df_kv_indptr_2, g.df_pos_2, g.df_loc_2, g.df_loc_i32_2, g.draft_next_2);

                Chain16CombineArgs comb{};
                comb.bonus_tokens = g.bonus_tokens; comb.draft_next_1 = g.draft_next;
                comb.draft_next_2 = g.draft_next_2; comb.prefix_lens = g.prefix_lens;
                comb.req_to_token = g.req_to_token; comb.cand_tokens_out = g.cand_tokens;
                comb.positions_out = g.positions; comb.locations_out = g.locations;
                comb.locations_i32_out = g.locations_i32; comb.qo_indptr_out = g.qo_indptr;
                comb.kv_indptr_out = g.kv_indptr; comb.kv_indices_out = g.kv_indices;
                comb.win_kv_indptr_out = g.win_kv_indptr; comb.win_kv_indices_out = g.win_kv_indices;
                comb.win_kv_offsets_out = g.win_kv_offsets;
                comb.max_seq = max_pos_; comb.target_block_size = M_tgt; comb.swa_size = 128;
                add(K_GLUE_CHAIN16_COMBINE, comb, 3, 1, 1, 256, static_cast<int>(sizeof(comb)));
            }
        }
        if (pi > 0 && aql_->decode_gate_flag(r) != nullptr) {
            DecodeGateArgs dg_clr{aql_->decode_gate_flag(r), 0u, 0u};
            add(K_GLUE_DECODE_GATE_WRITE, dg_clr, 1, 1, 1, 64, 0, true);
        }
    }
    }  // end pi (FullChip + SpatialExpress)
    aql_->finalize_programs();
    express_ready_ = true;
}

void MiMoV2ModelPackage::reset_general_ipc_state() {
    invalidate_gpu_resident_batch_state();
    const size_t dh_ipc_b = aql_->draft_head_ipc_bytes();
    const size_t dh_part_b = aql_->draft_head_part_bytes();
    const size_t va_done_u32 = 4 * nq_tp_ * (16 + MAX_BS_X_SPLITS * 16);
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        ops::reset_ipc_flags_fast(
            static_cast<uint8_t*>(g.mq_ipc_buf), static_cast<uint8_t*>(g.xo_ipc_buf),
            static_cast<uint8_t*>(g.vdh_ipc_buf), dh_ipc_b,
            g.vdh_part, dh_part_b,
            g.mq_ctl, g.xo_ctl, g.vdh_ctl,
            g.mq_ch_ready, g.xo_ss_tag,
            g.xo_router_flags, g.xo_qkv_cnt,
            g.dfm_rdy_x, g.dfm_rdy_inter, g.dfm_rdy_a,
            g.pflags, g.va_done_cnt, va_done_u32, st, tp_size_);
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(aql_->stream(r));
    }
}

void MiMoV2ModelPackage::run_layers_fused(
    int lid_start, int lid_end,
    int M, int bs, int max_q_len,
    const int32_t* kv_slots_host, int total_kv_slots,
    const int32_t* kv_offsets_host, const int32_t* q_offsets_host,
    const int32_t* swa_slots_host, int total_swa_slots,
    const int32_t* swa_offsets_host,
    const LayerTransferHandle* h2d_handle,
    bool& pending_partial_in_dense,
    bool& pending_partial_in_moe,
    bool reduce_final_layer,
    bool skip_kv_upload) {

    const bool use_fast_verify_attn = (max_q_len <= 8 && bs <= 64 && swa_slots_host != nullptr);

    if (!skip_kv_upload) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            if (total_kv_slots > 0) {
                (void)hipMemcpyAsync(g.dyn_kv_slots, kv_slots_host, total_kv_slots * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
            (void)hipMemcpyAsync(g.dyn_kv_offsets, kv_offsets_host, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.dyn_q_offsets, q_offsets_host, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            if (swa_slots_host && swa_offsets_host) {
                if (total_swa_slots > 0) {
                    (void)hipMemcpyAsync(g.dyn_swa_slots, swa_slots_host, total_swa_slots * sizeof(int32_t), hipMemcpyHostToDevice, st);
                }
                (void)hipMemcpyAsync(g.dyn_swa_offsets, swa_offsets_host, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
        }
    }

    const int ns = M * TOPK;
    const int m_blk = (M <= 512) ? 16 : 64;
    const int max_t = std::min(ns, NUM_EXPERTS + ns / m_blk + 1);
    for (int lid = lid_start; lid < lid_end; ++lid) {
        // Furnace LayerDoneCounter overlap: wait ONLY on layer `lid` H2D event right before layer `lid`!
        if (h2d_handle && h2d_handle->consumer_id >= 0 && kv_xfer_) {
            kv_xfer_->wait_layer_h2d_on_compute(*h2d_handle, lid);
        }

        const bool is_dense = (lid == 0);
        const bool is_swa = (hybrid_pattern_[lid] == 1);
        const int nkv = is_swa ? nkv_swa_tp_ : nkv_full_tp_;
        const bool has_pending_ar = (pending_partial_in_dense || pending_partial_in_moe);
        const int prev_aux_slot = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;

        // Stage 1 + 2: Fused [Previous Layer's MoE/Dense xGMI AR + Residual Add] + Input RMSNorm +
        //              FP8 QKV + RoPE + KV Store -> Fast VerifyAttn (decode/verify) or MFMA FlashAttn (prefill)!
        // Eliminates 47 separate host-synchronized TP AllReduce barriers + 47 add_bf16 kernels per forward pass!
        // Stage 1: Launch collective launch_moear_qkv across all TP ranks back-to-back first (zero cross-GPU skew!)
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            void* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
            void* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

            MoearQkvParams mq{};
            for (int p = 0; p < tp_size_; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
            if (has_pending_ar) {
                mq.x_partial = pending_partial_in_dense
                                   ? static_cast<const void*>(g.dense_out)
                                   : static_cast<const void*>(g.moe_out_buf);
                mq.moe_ids = nullptr;
                mq.skip_ar = 0;
            } else {
                mq.skip_ar = 1;
            }
            mq.resid = g.resid_a; mq.gamma = lw.in_norm; mq.res_out = g.resid_b;
            mq.q_act = g.mq_q_act; mq.s_act = g.mq_s_act; mq.ss_buf = g.mq_ss_buf; mq.ch_ready = g.mq_ch_ready;
            mq.wq_pack = lw.wq_p; mq.sq = lw.sq; mq.positions = g.dyn_pos;
            mq.cos_sin_cache = is_swa ? g.cs_swa : g.cs_full;
            mq.locations = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc : g.dyn_loc;
            mq.q_out = g.q_buf; mq.k_cache = kc; mq.v_cache = vc; mq.ctl = g.mq_ctl;
            mq.k_stride0 = nkv * HEAD_DIM; mq.v_stride0 = nkv * V_HEAD_DIM;
            mq.rank = r; mq.tp = tp_size_; mq.M = M; mq.num_q_heads = nq_tp_; mq.num_kv_heads = nkv;
            mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
            mq.swa_mode = kv_fp8_ ? 2 : 0;
            int rc = aql_->launch_moear_qkv(mq, st);
            if (rc != 0) throw std::runtime_error("launch_moear_qkv failed (lid=" + std::to_string(lid) + " r=" + std::to_string(r) + " M=" + std::to_string(M) + " rc=" + std::to_string(rc) + ")");
        }

        // Stage 2: Aux hidden capture + Fast VerifyAttn (decode/verify) or Zero-Sync MFMA FlashAttn (prefill)!
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            void* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
            void* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

            if (prev_aux_slot >= 0) {
                ops::capture_aux_slot(g.resid_b, g.aux_cat, prev_aux_slot, M, H_DIM, st);
            }

            if (use_fast_verify_attn) {
                VerifyAttnParams va{};
                va.q = g.q_buf; va.k_cache = kc; va.v_cache = vc;
                va.qo_indptr = g.dyn_q_offsets;
                va.kv_indptr = is_swa ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                va.kv_indices = is_swa ? g.dyn_swa_slots : g.dyn_kv_slots;
                va.cache_loc = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc_i32 : g.dyn_loc_i32;
                va.sinks = is_swa ? lw.sink : nullptr;
                va.out = g.attn_out;
                va.part_o = g.va_part_o; va.part_ml = g.va_part_ml;
                va.k_stride0 = nkv * HEAD_DIM; va.v_stride0 = nkv * V_HEAD_DIM;
                va.bs = bs; va.max_q_len = max_q_len; va.nq = nq_tp_; va.nkv = nkv;
                va.sliding_window = is_swa ? sliding_window_ : -1;
                va.num_splits = is_swa ? 1 : (bs <= 4 ? 152 : 304);
                va.sink_bf16 = 1; va.append_extend_kv = 0; va.d_qk = HEAD_DIM; va.is_causal = 1;
                va.sm_scale = SM_SCALE_TARGET;
                va.kv_fp8 = kv_fp8_ ? 1 : 0;
                va.k_scale_val = 1.0f; va.v_scale_val = 1.0f;
                va.done_cnt = (bs <= 4) ? g.va_done_cnt : nullptr;
                int vrc = aql_->launch_verify_attn(va, st);
                if (vrc != 0) throw std::runtime_error("launch_verify_attn failed (rc=" + std::to_string(vrc) + ")");
            } else if (bs == 1 && M >= 32 && total_kv_slots > 0 && total_kv_slots <= max_pos_ &&
                       !(is_swa && swa_ring_pool_ && M > swa_ring_stride_)) {
                const int32_t* eff_slots_h = (is_swa && swa_ring_pool_ && swa_slots_host) ? swa_slots_host : kv_slots_host;
                const int eff_total_kv = (is_swa && swa_ring_pool_ && swa_slots_host) ? total_swa_slots : total_kv_slots;
                const int32_t* eff_slots_d = (is_swa && swa_ring_pool_ && swa_slots_host) ? g.dyn_swa_slots : g.dyn_kv_slots;
                const int32_t* eff_offs_d = (is_swa && swa_ring_pool_ && swa_offsets_host) ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                bool contig = (!kv_fp8_ && eff_slots_h != nullptr && eff_total_kv > 0 && eff_slots_h[0] >= 0);
                if (contig) {
                    int32_t s0 = eff_slots_h[0];
                    for (int i = 1; i < eff_total_kv; ++i) {
                        if (eff_slots_h[i] != s0 + i) { contig = false; break; }
                    }
                }
                const uint16_t* k_use = contig ? (static_cast<const uint16_t*>(kc) + static_cast<size_t>(eff_slots_h[0]) * nkv * HEAD_DIM) : g.pf_k_contig;
                const uint16_t* v_use = contig ? (static_cast<const uint16_t*>(vc) + static_cast<size_t>(eff_slots_h[0]) * nkv * V_HEAD_DIM) : g.pf_v_contig;
                if (!contig) {
                    if (kv_fp8_) {
                        gpu::gather_kv_contiguous_fp8_fnuz_to_bf16(
                            static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc),
                            eff_slots_d, g.pf_k_contig, g.pf_v_contig,
                            eff_total_kv, nkv, HEAD_DIM, V_HEAD_DIM, 1.0f, 1.0f, st);
                    } else {
                        gpu::gather_kv_contiguous_bf16(
                            static_cast<const uint16_t*>(kc), static_cast<const uint16_t*>(vc),
                            eff_slots_d, g.pf_k_contig, g.pf_v_contig,
                            eff_total_kv, nkv, HEAD_DIM, V_HEAD_DIM, st);
                    }
                }
                if (is_swa) {
                    SwaPrefillParams sp{};
                    sp.q = g.q_buf; sp.k = k_use; sp.v = v_use;
                    sp.cu_seqlens_q = g.dyn_q_offsets; sp.cu_seqlens_k = eff_offs_d;
                    sp.sinks = lw.sink; sp.out = g.attn_out;
                    sp.q_stride0 = static_cast<int64_t>(nq_tp_) * HEAD_DIM;
                    sp.k_stride0 = static_cast<int64_t>(nkv) * HEAD_DIM;
                    sp.v_stride0 = static_cast<int64_t>(nkv) * V_HEAD_DIM;
                    sp.out_stride0 = static_cast<int64_t>(nq_tp_) * V_HEAD_DIM;
                    sp.bs = 1; sp.max_seqlen_q = M; sp.nq = nq_tp_; sp.nkv = nkv;
                    sp.window_size = sliding_window_; sp.cu_i64 = 0; sp.sink_bf16 = 1;
                    sp.sm_scale = SM_SCALE_TARGET;
                    if (aql_->launch_swa128_prefill(sp, st) != 0) throw std::runtime_error("launch_swa128_prefill failed");
                } else if (aql_->has_fmha_v3()) {
                    if (aql_->launch_fmha_v3_causal_group(
                            r, g.q_buf, k_use, v_use, g.attn_out, g.dyn_q_offsets, eff_offs_d,
                            1, M, eff_total_kv, nq_tp_, nkv, SM_SCALE_TARGET, st) != 0) {
                        throw std::runtime_error("launch_fmha_v3_causal_group failed");
                    }
                } else if (kv_fp8_) {
                    gpu::paged_attention_fp8_fnuz(
                        g.q_buf, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc),
                        eff_slots_d, eff_offs_d, g.dyn_q_offsets,
                        lw.sink, g.attn_out, bs, nq_tp_, nkv, HEAD_DIM, V_HEAD_DIM,
                        -1, SM_SCALE_TARGET, 1.0f, 1.0f, st, M);
                } else {
                    gpu::paged_attention_bf16(
                        g.q_buf, static_cast<const uint16_t*>(kc), static_cast<const uint16_t*>(vc),
                        eff_slots_d, eff_offs_d, g.dyn_q_offsets,
                        lw.sink, g.attn_out, bs, nq_tp_, nkv, HEAD_DIM, V_HEAD_DIM,
                        -1, SM_SCALE_TARGET, st, M);
                }
            } else {
                const int32_t* eff_slots_d = (is_swa && swa_ring_pool_ && swa_slots_host) ? g.dyn_swa_slots : g.dyn_kv_slots;
                const int32_t* eff_offs_d = (is_swa && swa_ring_pool_ && swa_offsets_host) ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                if (kv_fp8_) {
                    gpu::paged_attention_fp8_fnuz(
                        g.q_buf, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc),
                        eff_slots_d, eff_offs_d, g.dyn_q_offsets,
                        lw.sink, g.attn_out, bs, nq_tp_, nkv, HEAD_DIM, V_HEAD_DIM,
                        is_swa ? sliding_window_ : -1, SM_SCALE_TARGET, 1.0f, 1.0f, st, M);
                } else {
                    gpu::paged_attention_bf16(
                        g.q_buf, static_cast<const uint16_t*>(kc), static_cast<const uint16_t*>(vc),
                        eff_slots_d, eff_offs_d, g.dyn_q_offsets,
                        lw.sink, g.attn_out, bs, nq_tp_, nkv, HEAD_DIM, V_HEAD_DIM,
                        is_swa ? sliding_window_ : -1, SM_SCALE_TARGET, st, M);
                }
            }
        }
        pending_partial_in_dense = false;
        pending_partial_in_moe = false;

        // Stage 3: Fused o_proj + xGMI TP All-Reduce + Residual + Post-Attn RMSNorm
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            XgpuOParams xo{};
            for (int p = 0; p < tp_size_; ++p) xo.ipc[p] = xo_ipc_ptrs_[p];
            xo.attn_out = g.attn_out; xo.w_pack = lw.wo_p; xo.w_scale = lw.wo_s;
            xo.resid = g.resid_b; xo.gamma = lw.post_norm; xo.res_out = g.resid_a; xo.norm_out = g.norm_buf;
            xo.ss_buf = g.xo_ss_buf; xo.ss_tag = g.xo_ss_tag; xo.ctl = g.xo_ctl;
            xo.rank = r; xo.tp = tp_size_; xo.M = M; xo.eps = EPS;
            int rc = aql_->launch_xgpu_o(xo, st);
            if (rc != 0) throw std::runtime_error("launch_xgpu_o failed");
        }

        // Stage 4: Dense MLP (L0) or Fused V17 MXFP4 MoE (L1..L47) — leave unreduced partial in
        // dense_out / moe_out_buf so layer `lid+1`'s `launch_moear_qkv(skip_ar=0)` fuses the xGMI AR
        // + residual add + RMSNorm + QKV with ZERO host sync!
        if (is_dense) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& l0 = g.layers[0];
                if (M <= 144) {
                    DenseMlpParams dm{g.norm_buf, l0.w13_p, l0.s13, l0.w2_p, l0.s2,
                                          g.dm_xq, g.dm_xs, g.dm_inter, g.dm_aq, g.dm_as, g.dense_out, M};
                    int rc = aql_->launch_dense_mlp(dm, st);
                    if (rc != 0) throw std::runtime_error("launch_dense_mlp failed");
                } else {
                    gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 l0.gu_fp8, l0.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
                        throw std::runtime_error("gemm_fp8_scaled_nt (dense gu) failed");
                    }
                    gpu::silu_mul_to_fp8_fnuz(g.dense_gu_tmp, g.pf_x_fp8, g.pf_x_fp8_s, M, dense_inter_tp_, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 l0.dn_fp8, l0.dn_fp8_s, g.dense_out, st) != 0) {
                        throw std::runtime_error("gemm_fp8_scaled_nt (dense dn) failed");
                    }
                }
            }
            pending_partial_in_dense = true;
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& lw = g.layers[lid];
                // Use Furnace fused in-kernel MFMA router (`with_router = 1`) — eliminates rocBLAS + scalar topk!
                V17MoeParams v17{};
                v17.x = g.norm_buf;
                v17.router_w = lw.router_w;
                v17.router_bias = lw.router_b;
                v17.ids = g.moe_ids; v17.tw = g.moe_tw; v17.router_part = g.moe_router_part;
                v17.xq_eo = g.moe_xq_v17; v17.xs_eo = g.moe_xs_v17;
                v17.w13_p = lw.w13_v14; v17.w2_p = lw.w2_v14;
                v17.inter_q = g.moe_inter_q_v17; v17.inter_s = g.moe_inter_s_v17;
                v17.down = g.moe_down_buf; v17.out = g.moe_out_buf;
                v17.sorted_slots = g.moe_v17_sorted_slots; v17.tile_exp = g.moe_v17_tile_exp;
                v17.tile_beg = g.moe_v17_tile_beg; v17.tile_cnt = g.moe_v17_tile_cnt;
                v17.exp_cnt = g.moe_v17_exp_cnt; v17.exp_off = g.moe_v17_exp_off; v17.num_tiles = g.moe_v17_num_tiles;
                v17.M = M; v17.with_router = 1; v17.v16_pair = 1; v17.max_tiles = max_t;
                v17.ep_start = 0; v17.ep_end = NUM_EXPERTS;
                int rc = aql_->launch_moe_v17(v17, st);
                if (rc != 0) throw std::runtime_error("launch_moe_v17 failed");
            }
            pending_partial_in_moe = true;
        }
    }

    // Only reduce the final layer (L47) via xGMI TP all-reduce!
    // (Intermediate layers L0..L46 were fused straight into next layer's launch_moear_qkv(skip_ar=0)!)
    // Pure GPU-stream final layer (L47) AR + residual add + aux capture via mimo_prefill_ar (0 host sync, HIP-Graph safe!)
    if (reduce_final_layer && (pending_partial_in_dense || pending_partial_in_moe)) {
        const int final_aux = (lid_end == NUM_LAYERS) ? aux_slot_for_layer(NUM_LAYERS - 1) : -1;
        const int ar_wgs = (M <= 16) ? 16 : (M <= 128 ? 32 : 64);
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            PrefillArParams p{};
            for (int q = 0; q < tp_size_; ++q) p.ipc[q] = pfar_ipc_ptrs_[q];
            p.x = pending_partial_in_dense ? g.dense_out : g.moe_out_buf;
            p.out = g.resid_a;
            p.resid = g.resid_a;
            p.out_resid = g.resid_a;
            p.gamma = nullptr;
            p.ctl = g.pfar_ctl; p.rank = r; p.tp = tp_size_; p.numel = M * H_DIM;
            p.mode = 0; p.grid_wgs = ar_wgs; p.hidden = H_DIM; p.eps = EPS; p.fused_op = 1;
            if (aql_->launch_prefill_ar(p, st) != 0) {
                throw std::runtime_error("launch_prefill_ar (final layer) failed");
            }
            if (final_aux >= 0) {
                ops::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M, H_DIM, st);
            }
        }
        pending_partial_in_dense = false;
        pending_partial_in_moe = false;
    }
}

bool MiMoV2ModelPackage::is_bulk_slice_running() const {
    if (!bulk_slice_inflight_) return false;
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        if (hipEventQuery(gpus_[r].ev_bulk_slice_done) == hipErrorNotReady) return true;
    }
    return false;
}

void MiMoV2ModelPackage::sync_bulk_slice() {
    if (!bulk_slice_inflight_) return;
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipEventSynchronize(gpus_[r].ev_bulk_slice_done);
    }
    bulk_slice_inflight_ = false;
}

void MiMoV2ModelPackage::run_prefill_2mb_overlapped(
    int M, int chunk_start, int chunk_end,
    const int32_t* kv_slots_host,
    const int32_t* swa_slots_host,
    const LayerTransferHandle* h2d_handle,
    int bs,
    const int32_t* q_offsets_host,
    const int32_t* kv_offsets_host,
    int max_q_len,
    int max_kv_len,
    const int32_t* swa_offsets_host,
    const int32_t* pf_contig_idx_host,
    const int32_t* pf_prefix_slots_host,
    const int32_t* pf_prefix_dst_host,
    int pf_prefix_count,
    const int32_t* pf_swa_prefix_slots_host,
    const int32_t* pf_swa_prefix_dst_host,
    int pf_swa_prefix_count,
    int lid_start,
    int lid_end,
    bool use_bulk_streams,
    bool skip_init_upload,
    ExecutionLane lane,
    bool enable_phase_gate,
    bool stop_after_phase_a,
    bool resume_from_phase_b) {
    static const int env_pf_2mb = []() {
        const char* s = std::getenv("LAMINAR_PREFILL_2MB");
        return s ? std::atoi(s) : 1;
    }();
    const bool is_spatial_wide = (lane == ExecutionLane::SpatialBulkWide && aql_->spatial_wide_valid());
    const bool is_spatial_pri = (lane == ExecutionLane::SpatialBulk && aql_->spatial_cu_mask_valid());
    const bool is_spatial_bulk = is_spatial_wide || is_spatial_pri;
    const int m0_raw = (M >= 1024) ? ((M / 2) & ~511) : ((M / 2) & ~127);
    const int m0 = std::min(MAX_MOE_V17_ROWS, std::max(M - MAX_MOE_V17_ROWS, m0_raw));
    const int m1 = M - m0;
    // Disable dual-stream 2-MB inside narrow spatial bulk CU masks (38/76 CUs): avoids AR/MoE CU fighting
    // AND yields a crisp Compute-Phase (QKV/FMHA/O-proj) -> Gate -> BW/xGMI-Phase (O-AR/MoE/MoE-AR) boundary!
    const bool use_2mb = (!is_spatial_bulk) && (env_pf_2mb != 0) &&
                         (M >= 2048 && m0 >= 128 && m1 >= 128 && m0 <= MAX_MOE_V17_ROWS && m1 <= MAX_MOE_V17_ROWS);
    const bool use_bulk_ws = use_bulk_streams || is_spatial_bulk;
    const int bulk_lane_cus = is_spatial_wide ? aql_->spatial_plan().wide_bulk_cus
                                              : (is_spatial_pri ? aql_->spatial_plan().bulk_cus : 304);
    // Cap cooperative prefill_ar grid to <= bulk CUs when running on spatially partitioned bulk lane (deadlock-free!)
    const int max_spatial_ar = is_spatial_bulk ? std::max(16, std::min(64, (bulk_lane_cus & ~3))) : 128;
    const int ar_wgs = std::min(max_spatial_ar, (M >= 4096) ? 128 : 64);
    const int ar_mode = 2;  // Hardware FP8 blk128 RS+AG (~256 us @ 4K, ~497 us @ 8K)
    const bool use_aid_ar = (!is_spatial_bulk && cfg_.enable_prefill_ar_aid && aql_->ep4_aid_routing_valid());
    const bool use_nt_moe = (is_spatial_bulk && aql_->spatial_plan().nt_bypass_helps_mall);
    const bool do_phase_gate = (is_spatial_bulk && enable_phase_gate && cfg_.enable_bulk_phase_gate);
    static const bool prof_pf = (std::getenv("LAMINAR_PROFILE_PF") != nullptr);
    auto pf_t0 = std::chrono::steady_clock::now();
    const int total_kv = (bs == 1) ? chunk_end : kv_offsets_host[bs];
    const int eff_max_q = (max_q_len > 0) ? max_q_len : M;
    const int eff_max_kv = (max_kv_len > 0) ? max_kv_len : total_kv;
    const bool is_final_slice = (lid_end >= NUM_LAYERS);
    const bool is_first_slice = (lid_start == 0);

    auto get_comp = [&](int r) {
        if (is_spatial_bulk) return aql_->lane_stream(r, lane);
        return use_bulk_streams ? aql_->bulk_stream(r) : aql_->stream(r);
    };
    auto get_comm = [&](int r) {
        if (is_spatial_bulk) return aql_->lane_comm_stream(r, lane);
        return use_bulk_streams ? aql_->bulk_comm_stream(r) : aql_->comm_stream(r);
    };
    // Direct BF16 contiguous K/V scratch mode: ALWAYS used when kv_fp8_ OR swa_ring_pool_!
    // Freshly computed K/V are written directly to pf_k_contig/pf_v_contig in BF16 alongside
    // quantized FP8 (or BF16) cache writes, and ONLY cached prefix tokens are gathered+dequantized!
    const bool use_direct_contig = (kv_fp8_ || swa_ring_pool_) && (total_kv > 0 && total_kv <= max_pos_);

    bool contiguous_kv = (!use_direct_contig && bs == 1 && total_kv > 0 && kv_slots_host[0] >= 0);
    if (contiguous_kv) {
        int32_t s0 = kv_slots_host[0];
        for (int i = 1; i < total_kv; ++i) {
            if (kv_slots_host[i] != s0 + i) { contiguous_kv = false; break; }
        }
    }
    const int32_t base_slot = contiguous_kv ? kv_slots_host[0] : 0;
    const bool can_gather_fast = (!use_direct_contig && !contiguous_kv && total_kv > 0 && total_kv <= max_pos_);

    int32_t h_q_offs_1[2] = {0, M};
    int32_t h_kv_offs_1[2] = {0, total_kv};
    const int32_t* q_offs_ptr = (bs == 1 || !q_offsets_host) ? h_q_offs_1 : q_offsets_host;
    const int32_t* kv_offs_ptr = (bs == 1 || !kv_offsets_host) ? h_kv_offs_1 : kv_offsets_host;
    (void)swa_slots_host;
    (void)swa_offsets_host;
    if (!skip_init_upload) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = get_comp(r);
            auto& g = gpus_[r];
            if (!use_direct_contig && !contiguous_kv && total_kv > 0) {
                (void)hipMemcpyAsync(g.bulk_kv_slots, kv_slots_host, total_kv * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
            if (use_direct_contig) {
                if (pf_contig_idx_host) {
                    (void)hipMemcpyAsync(g.pf_contig_idx, pf_contig_idx_host, M * sizeof(int32_t), hipMemcpyHostToDevice, st);
                }
                if (pf_prefix_count > 0 && pf_prefix_slots_host && pf_prefix_dst_host) {
                    (void)hipMemcpyAsync(g.pf_prefix_slots, pf_prefix_slots_host, pf_prefix_count * sizeof(int32_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(g.pf_prefix_dst, pf_prefix_dst_host, pf_prefix_count * sizeof(int32_t), hipMemcpyHostToDevice, st);
                }
                if (pf_swa_prefix_count > 0 && pf_swa_prefix_slots_host && pf_swa_prefix_dst_host) {
                    (void)hipMemcpyAsync(g.pf_prefix_slots + pf_prefix_count, pf_swa_prefix_slots_host, pf_swa_prefix_count * sizeof(int32_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(g.pf_prefix_dst + pf_prefix_count, pf_swa_prefix_dst_host, pf_swa_prefix_count * sizeof(int32_t), hipMemcpyHostToDevice, st);
                }
            }
            (void)hipMemcpyAsync(g.bulk_q_offsets, q_offs_ptr, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.bulk_kv_offsets, kv_offs_ptr, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
    }
    auto launch_pfar = [&](int r, const uint16_t* x_in, uint16_t* out_norm_or_ar,
                           const uint16_t* resid_in, uint16_t* out_res,
                           const uint16_t* gamma, int rows, int fused_op,
                           void* out_fp8, float* out_fp8_s, hipStream_t st, int in_is_f16_x4 = 0) {
        PrefillArParams p{};
        for (int q = 0; q < tp_size_; ++q) p.ipc[q] = bulk_pfar_ipc_ptrs_[q];
        p.x = x_in; p.out = out_norm_or_ar; p.resid = resid_in; p.out_resid = out_res; p.gamma = gamma;
        p.ctl = gpus_[r].bulk_pfar_ctl; p.rank = r; p.tp = tp_size_; p.numel = rows * H_DIM;
        p.mode = ar_mode; p.grid_wgs = ar_wgs; p.hidden = H_DIM; p.eps = EPS;
        p.fused_op = fused_op; p.in_is_f16_x4 = in_is_f16_x4;
        p.out_fp8 = out_fp8; p.out_fp8_s = out_fp8_s;
        if (use_aid_ar) {
            p.routing_mode = 1;
            for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
        }
        int rc = aql_->launch_prefill_ar(p, st);
        if (rc != 0) throw std::runtime_error("launch_prefill_ar failed (rc=" + std::to_string(rc) + ")");
    };

    auto run_moe_slice = [&](int r, int lid, const uint16_t* x_in, uint16_t* out_buf, int rows,
                             uint32_t* xq_buf, float* xs_buf, bool skip_quant_x,
                             float* acc_buf, int atomic_mode_override, hipStream_t st) {
        auto& g = gpus_[r];
        const auto& lw = g.layers[lid];
        const int ns = rows * TOPK;
        const int m_blk = (rows <= 512) ? 16 : 64;
        const int max_t = std::min(ns, NUM_EXPERTS + ns / m_blk + 1);
        V17MoeParams v17{};
        v17.x = x_in; v17.router_w = lw.router_w; v17.router_bias = lw.router_b;
        v17.ids = is_spatial_bulk ? g.bulk_moe_ids : g.moe_ids;
        v17.tw = is_spatial_bulk ? g.bulk_moe_tw : g.moe_tw;
        v17.router_part = is_spatial_bulk ? g.bulk_moe_router_part : g.moe_router_part;
        v17.xq_eo = xq_buf; v17.xs_eo = xs_buf;
        v17.w13_p = lw.w13_v14; v17.w2_p = lw.w2_v14;
        v17.inter_q = is_spatial_bulk ? g.bulk_moe_inter_q_v17 : g.moe_inter_q_v17;
        v17.inter_s = is_spatial_bulk ? g.bulk_moe_inter_s_v17 : g.moe_inter_s_v17;
        v17.down = g.moe_down_buf; v17.out = out_buf;
        v17.sorted_slots = is_spatial_bulk ? g.bulk_moe_sorted_slots : g.moe_v17_sorted_slots;
        v17.tile_exp = is_spatial_bulk ? g.bulk_moe_tile_exp : g.moe_v17_tile_exp;
        v17.tile_beg = is_spatial_bulk ? g.bulk_moe_tile_beg : g.moe_v17_tile_beg;
        v17.tile_cnt = is_spatial_bulk ? g.bulk_moe_tile_cnt : g.moe_v17_tile_cnt;
        v17.exp_cnt = is_spatial_bulk ? g.bulk_moe_exp_cnt : g.moe_v17_exp_cnt;
        v17.exp_off = is_spatial_bulk ? g.bulk_moe_exp_off : g.moe_v17_exp_off;
        v17.num_tiles = is_spatial_bulk ? g.bulk_moe_num_tiles : g.moe_v17_num_tiles;
        v17.M = rows; v17.with_router = 1; v17.v16_pair = 1; v17.max_tiles = max_t;
        v17.ep_start = 0; v17.ep_end = NUM_EXPERTS;
        v17.atomic_mode = (atomic_mode_override >= 0) ? atomic_mode_override : ((rows >= 256) ? 4 : 0);
        v17.acc_f32 = acc_buf ? acc_buf : (is_spatial_bulk ? g.bulk_moe_acc_f32 : g.moe_v17_acc_f32);
        v17.skip_quant_x = skip_quant_x ? 1 : 0;
        // Non-temporal (NT) weight loads bypass MALL + wave-granular in-kernel yield pauses Bulk MoE within ~25us of Express Decode!
        v17.force_m_blk = (use_nt_moe || do_phase_gate) ? 0x100 : 0;
        v17.yield_flag = do_phase_gate ? aql_->decode_gate_flag(r) : nullptr;
        if (aql_->launch_moe_v17(v17, st) != 0) throw std::runtime_error("launch_moe_v17 (2mb prefill) failed");
    };

    auto pad_gemm_m = [](int rows, int cap_rows) -> int {
        if (rows >= 512 && rows <= cap_rows) {
            const int align = (rows >= 2048) ? 512 : 128;
            int p = (rows + align - 1) & ~(align - 1);
            if (p <= cap_rows) return p;
        }
        return rows;
    };

    auto run_dense_slice = [&](int r, const uint16_t* x_in, const uint8_t* x_fp8, const float* x_fp8_s,
                               uint16_t* out_buf, int rows, hipStream_t st, int out_cap) {
        auto& g = gpus_[r];
        const auto& l0 = g.layers[0];
        const int m_gemm = pad_gemm_m(rows, std::min(MAX_MOE_V17_ROWS, out_cap));
        const uint8_t* use_fp8 = x_fp8;
        const float* use_fp8_s = x_fp8_s;
        if (!use_fp8) {
            gpu::quant_per_token_fp8_fnuz(x_in, g.bulk_x_fp8, g.bulk_x_fp8_s, rows, H_DIM, st);
            use_fp8 = g.bulk_x_fp8;
            use_fp8_s = g.bulk_x_fp8_s;
        }
        if (aql_->gemm_fp8_scaled_nt(r, m_gemm, 2 * dense_inter_tp_, H_DIM, use_fp8, use_fp8_s,
                                     l0.gu_fp8, l0.gu_fp8_s, g.bulk_dense_gu_tmp, st, use_bulk_ws) != 0) {
            throw std::runtime_error("gemm_fp8_scaled_nt (2mb dense gu) failed");
        }
        gpu::silu_mul_to_fp8_fnuz(g.bulk_dense_gu_tmp, g.bulk_x_fp8, g.bulk_x_fp8_s, rows, dense_inter_tp_, st);
        if (aql_->gemm_fp8_scaled_nt(r, m_gemm, H_DIM, dense_inter_tp_, g.bulk_x_fp8, g.bulk_x_fp8_s,
                                     l0.dn_fp8, l0.dn_fp8_s, out_buf, st, use_bulk_ws) != 0) {
            throw std::runtime_error("gemm_fp8_scaled_nt (2mb dense dn) failed");
        }
    };

    auto run_qkv_fp8_slice = [&](int r, int lid, const uint8_t* x_fp8, const float* x_fp8_s,
                                 uint16_t* qkv_out, int rows, hipStream_t st, int out_cap) {
        const auto& lw = gpus_[r].layers[lid];
        const int m_gemm = pad_gemm_m(rows, out_cap);
        if (aql_->gemm_fp8_scaled_nt(r, m_gemm, lw.n_qkv_loc, H_DIM, x_fp8, x_fp8_s,
                                     lw.wq_fp8, lw.wq_fp8_s, qkv_out, st, use_bulk_ws) != 0) {
            throw std::runtime_error("gemm_fp8_scaled_nt (qkv prefill) failed");
        }
    };

    auto run_oproj_slice = [&](int r, int lid, const uint16_t* attn_in, uint16_t* o_out, int rows, hipStream_t st, int out_cap) {
        auto& g = gpus_[r];
        const auto& lw = g.layers[lid];
        const int m_gemm = pad_gemm_m(rows, out_cap);
        gpu::quant_per_token_fp8_fnuz(attn_in, g.bulk_x_fp8, g.bulk_x_fp8_s, rows, o_proj_k_tp_, st);
        if (aql_->gemm_fp8_scaled_nt(r, m_gemm, H_DIM, o_proj_k_tp_, g.bulk_x_fp8, g.bulk_x_fp8_s,
                                     lw.wo_fp8, lw.wo_fp8_s, o_out, st, use_bulk_ws) != 0) {
            throw std::runtime_error("gemm_fp8_scaled_nt (o_proj prefill) failed");
        }
    };
    if (is_first_slice && !resume_from_phase_b) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            auto& g = gpus_[r];
            gpu::rmsnorm_to_fp8_fnuz(g.pf_res0, g.layers[0].in_norm, g.pf_norm0_fp8, g.pf_norm0_fp8_s,
                                     M, H_DIM, EPS, get_comp(r));
        }
    }

    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipGetLastError();
    }
    bool has_ovl_pending = false;
    for (int lid = lid_start; lid < lid_end; ++lid) {
        if (h2d_handle && h2d_handle->consumer_id >= 0 && kv_xfer_) {
            kv_xfer_->wait_layer_h2d_on_compute(*h2d_handle, lid);
        }
        const bool is_dense = (lid == 0);
        const bool is_swa = (hybrid_pattern_[lid] == 1);
        const int nkv = is_swa ? nkv_swa_tp_ : nkv_full_tp_;
        const int par = lid & 1;
        const int prev_aux = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;
        const bool skip_phase_a = (resume_from_phase_b && lid == lid_start);
        const bool stop_phase_a = (stop_after_phase_a && lid == lid_end - 1);

        if (!skip_phase_a) for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t s_comp = get_comp(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            uint16_t* cur_res = (par == 0) ? g.pf_res0 : g.pf_res1;
            uint8_t* cur_norm_fp8 = (par == 0) ? g.pf_norm0_fp8 : g.pf_norm1_fp8;
            float* cur_norm_fp8_s = (par == 0) ? g.pf_norm0_fp8_s : g.pf_norm1_fp8_s;
            void* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
            void* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

            const int64_t* cache_locs_d = (is_swa && swa_ring_pool_) ? g.bulk_swa_loc : g.bulk_loc;
            if (has_ovl_pending) {
                (void)hipStreamWaitEvent(s_comp, g.ev_ar_ma, 0);
                if (prev_aux >= 0) {
                    ops::capture_aux_slot(cur_res, g.bulk_aux_cat, prev_aux, m0, H_DIM, s_comp);
                }
                run_qkv_fp8_slice(r, lid, cur_norm_fp8, cur_norm_fp8_s, g.bulk_qkv, m0, s_comp, m0);
                // Overlap RoPE+KV of MB-A with MoE AR of MB-B on s_comm!
                if (aql_->launch_rope_kv_ex(
                        g.bulk_qkv, g.bulk_pos, is_swa ? g.cs_swa : g.cs_full, cache_locs_d,
                        g.bulk_q_buf, kc, vc,
                        use_direct_contig ? g.pf_k_contig : nullptr,
                        use_direct_contig ? g.pf_v_contig : nullptr,
                        (use_direct_contig && pf_contig_idx_host) ? g.pf_contig_idx : nullptr,
                        m0, nq_tp_, nkv, 64,
                        static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                        v_scale_, 1, kv_fp8_ ? 1 : 0, 1.0f, 1.0f, s_comp) != 0) {
                    throw std::runtime_error("launch_rope_kv_ex (mb_a) failed");
                }
                (void)hipStreamWaitEvent(s_comp, g.ev_ar_mb, 0);
                if (prev_aux >= 0) {
                    ops::capture_aux_slot(cur_res + static_cast<size_t>(m0) * H_DIM,
                                          g.bulk_aux_cat + static_cast<size_t>(m0) * (5 * H_DIM),
                                          prev_aux, m1, H_DIM, s_comp);
                }
                run_qkv_fp8_slice(r, lid,
                                  cur_norm_fp8 + static_cast<size_t>(m0) * H_DIM,
                                  cur_norm_fp8_s + m0,
                                  g.bulk_qkv + static_cast<size_t>(m0) * lw.n_qkv_loc, m1, s_comp, MAX_PREFILL_CHUNK - m0);
                uint16_t* k_con_b = use_direct_contig
                                        ? (pf_contig_idx_host ? g.pf_k_contig : (g.pf_k_contig + static_cast<size_t>(m0) * nkv * HEAD_DIM))
                                        : nullptr;
                uint16_t* v_con_b = use_direct_contig
                                        ? (pf_contig_idx_host ? g.pf_v_contig : (g.pf_v_contig + static_cast<size_t>(m0) * nkv * V_HEAD_DIM))
                                        : nullptr;
                const int32_t* cidx_b = (use_direct_contig && pf_contig_idx_host) ? (g.pf_contig_idx + m0) : nullptr;
                if (aql_->launch_rope_kv_ex(
                        g.bulk_qkv + static_cast<size_t>(m0) * lw.n_qkv_loc,
                        g.bulk_pos + m0, is_swa ? g.cs_swa : g.cs_full, cache_locs_d + m0,
                        g.bulk_q_buf + static_cast<size_t>(m0) * nq_tp_ * HEAD_DIM,
                        kc, vc, k_con_b, v_con_b, cidx_b,
                        m1, nq_tp_, nkv, 64,
                        static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                        v_scale_, 1, kv_fp8_ ? 1 : 0, 1.0f, 1.0f, s_comp) != 0) {
                    throw std::runtime_error("launch_rope_kv_ex (mb_b) failed");
                }
            } else {
                if (prev_aux >= 0) {
                    ops::capture_aux_slot(cur_res, g.bulk_aux_cat, prev_aux, M, H_DIM, s_comp);
                }
                run_qkv_fp8_slice(r, lid, cur_norm_fp8, cur_norm_fp8_s, g.bulk_qkv, M, s_comp, MAX_PREFILL_CHUNK);
                if (!use_direct_contig) {
                    if (aql_->launch_rope_kv_ex(
                            g.bulk_qkv, g.bulk_pos, is_swa ? g.cs_swa : g.cs_full, cache_locs_d,
                            g.bulk_q_buf, kc, vc, nullptr, nullptr, nullptr, M, nq_tp_, nkv, 64,
                            static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                            v_scale_, 1, kv_fp8_ ? 1 : 0, 1.0f, 1.0f, s_comp) != 0) {
                        throw std::runtime_error("launch_rope_kv_ex failed");
                    }
                }
            }

            if (use_direct_contig) {
                if (!has_ovl_pending) {
                    int rkv_rc = aql_->launch_rope_kv_ex(
                            g.bulk_qkv, g.bulk_pos, is_swa ? g.cs_swa : g.cs_full, cache_locs_d,
                            g.bulk_q_buf, kc, vc,
                            g.pf_k_contig, g.pf_v_contig, pf_contig_idx_host ? g.pf_contig_idx : nullptr,
                            M, nq_tp_, nkv, 64,
                            static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                            v_scale_, 1, kv_fp8_ ? 1 : 0, 1.0f, 1.0f, s_comp);
                    if (rkv_rc != 0) {
                        throw std::runtime_error("launch_rope_kv_ex (direct contig) failed lid=" + std::to_string(lid) +
                                                 " r=" + std::to_string(r) + " M=" + std::to_string(M) +
                                                 " rc=" + std::to_string(rkv_rc));
                    }
                }
                const int pfx_cnt = is_swa ? pf_swa_prefix_count : pf_prefix_count;
                if (pfx_cnt > 0) {
                    const int32_t* pfx_sl = is_swa ? (g.pf_prefix_slots + pf_prefix_count) : g.pf_prefix_slots;
                    const int32_t* pfx_dst = is_swa ? (g.pf_prefix_dst + pf_prefix_count) : g.pf_prefix_dst;
                    if (kv_fp8_) {
                        gpu::gather_kv_contiguous_fp8_fnuz_to_bf16(
                            static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc),
                            pfx_sl, g.pf_k_contig, g.pf_v_contig,
                            pfx_cnt, nkv, HEAD_DIM, V_HEAD_DIM, 1.0f, 1.0f, s_comp, pfx_dst);
                    } else {
                        gpu::gather_kv_contiguous_bf16(
                            static_cast<const uint16_t*>(kc), static_cast<const uint16_t*>(vc),
                            pfx_sl, g.pf_k_contig, g.pf_v_contig,
                            pfx_cnt, nkv, HEAD_DIM, V_HEAD_DIM, s_comp, pfx_dst);
                    }
                }
                if (is_swa) {
                    SwaPrefillParams sp{};
                    sp.q = g.bulk_q_buf; sp.k = g.pf_k_contig; sp.v = g.pf_v_contig;
                    sp.cu_seqlens_q = g.bulk_q_offsets;
                    if (bs == 1 && chunk_start > 0 && pf_swa_prefix_count == 0) {
                        sp.k = g.pf_k_contig + static_cast<size_t>(chunk_start) * nkv * HEAD_DIM;
                        sp.v = g.pf_v_contig + static_cast<size_t>(chunk_start) * nkv * V_HEAD_DIM;
                        sp.cu_seqlens_k = g.bulk_q_offsets;
                    } else {
                        sp.cu_seqlens_k = g.bulk_kv_offsets;
                    }
                    sp.sinks = lw.sink; sp.out = g.bulk_attn_out;
                    sp.q_stride0 = static_cast<int64_t>(nq_tp_) * HEAD_DIM;
                    sp.k_stride0 = static_cast<int64_t>(nkv) * HEAD_DIM;
                    sp.v_stride0 = static_cast<int64_t>(nkv) * V_HEAD_DIM;
                    sp.out_stride0 = static_cast<int64_t>(nq_tp_) * V_HEAD_DIM;
                    sp.bs = bs; sp.max_seqlen_q = eff_max_q; sp.nq = nq_tp_; sp.nkv = nkv;
                    sp.window_size = sliding_window_; sp.cu_i64 = 0; sp.sink_bf16 = 1;
                    sp.sm_scale = SM_SCALE_TARGET;
                    if (aql_->launch_swa128_prefill(sp, s_comp) != 0) {
                        throw std::runtime_error("launch_swa128_prefill (direct contig) failed");
                    }
                } else if (aql_->has_fmha_v3()) {
                    if (aql_->launch_fmha_v3_causal_group(
                            r, g.bulk_q_buf, g.pf_k_contig, g.pf_v_contig, g.bulk_attn_out, g.bulk_q_offsets, g.bulk_kv_offsets,
                            bs, eff_max_q, eff_max_kv, nq_tp_, nkv, SM_SCALE_TARGET, s_comp) != 0) {
                        throw std::runtime_error("launch_fmha_v3_causal_group (direct contig) failed");
                    }
                } else {
                    gpu::paged_attention_fp8_fnuz(
                        g.bulk_q_buf, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc),
                        g.bulk_kv_slots, g.bulk_kv_offsets, g.bulk_q_offsets,
                        lw.sink, g.bulk_attn_out, bs, nq_tp_, nkv, HEAD_DIM, V_HEAD_DIM,
                        -1, SM_SCALE_TARGET, 1.0f, 1.0f, s_comp, M);
                }
            } else {
                if (contiguous_kv || can_gather_fast) {
                    const uint16_t* k_use = contiguous_kv ? (static_cast<const uint16_t*>(kc) + static_cast<size_t>(base_slot) * nkv * HEAD_DIM) : g.pf_k_contig;
                    const uint16_t* v_use = contiguous_kv ? (static_cast<const uint16_t*>(vc) + static_cast<size_t>(base_slot) * nkv * V_HEAD_DIM) : g.pf_v_contig;
                    if (!contiguous_kv) {
                        gpu::gather_kv_contiguous_bf16(
                            static_cast<const uint16_t*>(kc), static_cast<const uint16_t*>(vc),
                            g.bulk_kv_slots, g.pf_k_contig, g.pf_v_contig,
                            total_kv, nkv, HEAD_DIM, V_HEAD_DIM, s_comp);
                    }
                    if (is_swa) {
                        SwaPrefillParams sp{};
                        sp.q = g.bulk_q_buf; sp.k = k_use; sp.v = v_use;
                        sp.cu_seqlens_q = g.bulk_q_offsets; sp.cu_seqlens_k = g.bulk_kv_offsets;
                        sp.sinks = lw.sink; sp.out = g.bulk_attn_out;
                        sp.q_stride0 = static_cast<int64_t>(nq_tp_) * HEAD_DIM;
                        sp.k_stride0 = static_cast<int64_t>(nkv) * HEAD_DIM;
                        sp.v_stride0 = static_cast<int64_t>(nkv) * V_HEAD_DIM;
                        sp.out_stride0 = static_cast<int64_t>(nq_tp_) * V_HEAD_DIM;
                        sp.bs = bs; sp.max_seqlen_q = eff_max_q; sp.nq = nq_tp_; sp.nkv = nkv;
                        sp.window_size = sliding_window_; sp.cu_i64 = 0; sp.sink_bf16 = 1;
                        sp.sm_scale = SM_SCALE_TARGET;
                        if (aql_->launch_swa128_prefill(sp, s_comp) != 0) {
                            throw std::runtime_error("launch_swa128_prefill (16K/batch) failed");
                        }
                    } else if (aql_->has_fmha_v3()) {
                        if (aql_->launch_fmha_v3_causal_group(
                                r, g.bulk_q_buf, k_use, v_use, g.bulk_attn_out, g.bulk_q_offsets, g.bulk_kv_offsets,
                                bs, eff_max_q, eff_max_kv, nq_tp_, nkv, SM_SCALE_TARGET, s_comp) != 0) {
                            throw std::runtime_error("launch_fmha_v3_causal_group (16K/batch) failed");
                        }
                    } else {
                        gpu::paged_attention_bf16(
                            g.bulk_q_buf, static_cast<const uint16_t*>(kc), static_cast<const uint16_t*>(vc),
                            g.bulk_kv_slots, g.bulk_kv_offsets, g.bulk_q_offsets,
                            lw.sink, g.bulk_attn_out, bs, nq_tp_, nkv, HEAD_DIM, V_HEAD_DIM,
                            -1, SM_SCALE_TARGET, s_comp, M);
                    }
                } else {
                    gpu::paged_attention_bf16(
                        g.bulk_q_buf, static_cast<const uint16_t*>(kc), static_cast<const uint16_t*>(vc),
                        g.bulk_kv_slots, g.bulk_kv_offsets, g.bulk_q_offsets,
                        lw.sink, g.bulk_attn_out, bs, nq_tp_, nkv, HEAD_DIM, V_HEAD_DIM,
                        is_swa ? sliding_window_ : -1, SM_SCALE_TARGET, s_comp, M);
                }
            }
        }
        has_ovl_pending = false;
        if (stop_phase_a) {
            // Zero-xGMI-Collision Phase-Split Spatial Overlap: finish compute-only O-proj on SpatialBulk,
            // record ev_bulk_phase_a_done, and stop BEFORE O-AR + MoE + MoE-AR!
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comp = get_comp(r);
                run_oproj_slice(r, lid, g.bulk_attn_out, g.bulk_o_tmp, M, s_comp, MAX_PREFILL_CHUNK);
                (void)hipEventRecord(g.ev_bulk_phase_a_done, s_comp);
                (void)hipEventRecord(g.ev_bulk_slice_done, s_comp);
            }
            break;
        }

        if (use_2mb) {
            if (!skip_phase_a) {
                for (int r = 0; r < tp_size_; ++r) {
                    (void)hipSetDevice(r);
                    auto& g = gpus_[r];
                    hipStream_t s_comp = get_comp(r);
                    run_oproj_slice(r, lid, g.bulk_attn_out, g.bulk_o_tmp, m0, s_comp, m0);
                    (void)hipEventRecord(g.ev_oa, s_comp);
                }
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comm = get_comm(r);
                uint16_t* cur_res = (par == 0) ? g.pf_res0 : g.pf_res1;
                (void)hipStreamWaitEvent(s_comm, skip_phase_a ? g.ev_bulk_phase_a_done : g.ev_oa, 0);
                if (is_dense) {
                    launch_pfar(r, g.bulk_o_tmp, g.pf_ffn_in, cur_res, g.pf_res_attn,
                                g.layers[lid].post_norm, m0, 3, g.pf_norm0_fp8, g.pf_norm0_fp8_s, s_comm);
                } else {
                    launch_pfar(r, g.bulk_o_tmp, g.pf_ffn_in, cur_res, g.pf_res_attn,
                                g.layers[lid].post_norm, m0, 4, g.moe_xq_v17, g.moe_xs_v17, s_comm);
                }
                (void)hipEventRecord(g.ev_ar_oa, s_comm);
            }
            if (!skip_phase_a) {
                for (int r = 0; r < tp_size_; ++r) {
                    (void)hipSetDevice(r);
                    auto& g = gpus_[r];
                    hipStream_t s_comp = get_comp(r);
                    run_oproj_slice(r, lid, g.bulk_attn_out + static_cast<size_t>(m0) * o_proj_k_tp_,
                                    g.bulk_o_tmp + static_cast<size_t>(m0) * H_DIM, m1, s_comp, MAX_PREFILL_CHUNK - m0);
                    (void)hipEventRecord(g.ev_ob, s_comp);
                }
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comm = get_comm(r);
                uint16_t* cur_res = (par == 0) ? g.pf_res0 : g.pf_res1;
                if (!skip_phase_a) (void)hipStreamWaitEvent(s_comm, g.ev_ob, 0);
                if (is_dense) {
                    launch_pfar(r, g.bulk_o_tmp + static_cast<size_t>(m0) * H_DIM,
                                g.pf_ffn_in + static_cast<size_t>(m0) * H_DIM,
                                cur_res + static_cast<size_t>(m0) * H_DIM,
                                g.pf_res_attn + static_cast<size_t>(m0) * H_DIM,
                                g.layers[lid].post_norm, m1, 3,
                                g.pf_norm0_fp8 + static_cast<size_t>(m0) * H_DIM, g.pf_norm0_fp8_s + m0, s_comm);
                } else {
                    launch_pfar(r, g.bulk_o_tmp + static_cast<size_t>(m0) * H_DIM,
                                g.pf_ffn_in + static_cast<size_t>(m0) * H_DIM,
                                cur_res + static_cast<size_t>(m0) * H_DIM,
                                g.pf_res_attn + static_cast<size_t>(m0) * H_DIM,
                                g.layers[lid].post_norm, m1, 4, g.moe_xq_v17_b, g.moe_xs_v17_b, s_comm);
                }
                (void)hipEventRecord(g.ev_ar_ob, s_comm);
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comp = get_comp(r);
                (void)hipStreamWaitEvent(s_comp, g.ev_ar_oa, 0);
                if (is_dense) {
                    run_dense_slice(r, g.pf_ffn_in, g.pf_norm0_fp8, g.pf_norm0_fp8_s, g.pf_moe_out, m0, s_comp, m0);
                } else {
                    run_moe_slice(r, lid, g.pf_ffn_in, g.pf_moe_out, m0, g.moe_xq_v17, g.moe_xs_v17, true,
                                  g.moe_v17_acc_f32, 4, s_comp);
                }
                (void)hipEventRecord(g.ev_ma, s_comp);
            }
            const bool has_next_layer = (lid + 1 < NUM_LAYERS);
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comm = get_comm(r);
                uint16_t* nxt_res = (par == 0) ? g.pf_res1 : g.pf_res0;
                uint8_t* nxt_norm_fp8 = (par == 0) ? g.pf_norm1_fp8 : g.pf_norm0_fp8;
                float* nxt_norm_fp8_s = (par == 0) ? g.pf_norm1_fp8_s : g.pf_norm0_fp8_s;
                const uint16_t* ar_src = is_dense ? g.pf_moe_out : reinterpret_cast<const uint16_t*>(g.moe_v17_acc_f32);
                const int ar_f16 = is_dense ? 0 : 1;
                (void)hipStreamWaitEvent(s_comm, g.ev_ma, 0);
                if (has_next_layer) {
                    launch_pfar(r, ar_src, nullptr, g.pf_res_attn, nxt_res,
                                g.layers[lid + 1].in_norm, m0, 3, nxt_norm_fp8, nxt_norm_fp8_s, s_comm, ar_f16);
                } else {
                    launch_pfar(r, ar_src, g.pf_res0, g.pf_res_attn, g.pf_res0,
                                nullptr, m0, 1, nullptr, nullptr, s_comm, ar_f16);
                }
                (void)hipEventRecord(g.ev_ar_ma, s_comm);
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comp = get_comp(r);
                (void)hipStreamWaitEvent(s_comp, g.ev_ar_ob, 0);
                if (is_dense) {
                    run_dense_slice(r, g.pf_ffn_in + static_cast<size_t>(m0) * H_DIM,
                                    g.pf_norm0_fp8 + static_cast<size_t>(m0) * H_DIM,
                                    g.pf_norm0_fp8_s + m0,
                                    g.pf_moe_out + static_cast<size_t>(m0) * H_DIM, m1, s_comp, MAX_PREFILL_CHUNK - m0);
                } else {
                    run_moe_slice(r, lid, g.pf_ffn_in + static_cast<size_t>(m0) * H_DIM,
                                  g.pf_moe_out + static_cast<size_t>(m0) * H_DIM, m1,
                                  g.moe_xq_v17_b, g.moe_xs_v17_b, true, g.moe_v17_acc_f32_b, 4, s_comp);
                }
                (void)hipEventRecord(g.ev_mb, s_comp);
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comm = get_comm(r);
                uint16_t* nxt_res = (par == 0) ? g.pf_res1 : g.pf_res0;
                uint8_t* nxt_norm_fp8 = (par == 0) ? g.pf_norm1_fp8 : g.pf_norm0_fp8;
                float* nxt_norm_fp8_s = (par == 0) ? g.pf_norm1_fp8_s : g.pf_norm0_fp8_s;
                const uint16_t* ar_src = is_dense
                    ? (g.pf_moe_out + static_cast<size_t>(m0) * H_DIM)
                    : reinterpret_cast<const uint16_t*>(g.moe_v17_acc_f32_b);
                const int ar_f16 = is_dense ? 0 : 1;
                (void)hipStreamWaitEvent(s_comm, g.ev_mb, 0);
                if (has_next_layer) {
                    launch_pfar(r, ar_src, nullptr,
                                g.pf_res_attn + static_cast<size_t>(m0) * H_DIM,
                                nxt_res + static_cast<size_t>(m0) * H_DIM,
                                g.layers[lid + 1].in_norm, m1, 3,
                                nxt_norm_fp8 + static_cast<size_t>(m0) * H_DIM,
                                nxt_norm_fp8_s + m0, s_comm, ar_f16);
                } else {
                    launch_pfar(r, ar_src,
                                g.pf_res0 + static_cast<size_t>(m0) * H_DIM,
                                g.pf_res_attn + static_cast<size_t>(m0) * H_DIM,
                                g.pf_res0 + static_cast<size_t>(m0) * H_DIM,
                                nullptr, m1, 1, nullptr, nullptr, s_comm, ar_f16);
                }
                (void)hipEventRecord(g.ev_ar_mb, s_comm);
            }
            has_ovl_pending = (lid + 1 < lid_end);
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comp = get_comp(r);
                uint16_t* cur_res = (par == 0) ? g.pf_res0 : g.pf_res1;
                // Phase A end: compute-bound O-proj GEMM (already done when resuming from Phase B!)
                if (skip_phase_a) {
                    (void)hipStreamWaitEvent(s_comp, g.ev_bulk_phase_a_done, 0);
                } else {
                    run_oproj_slice(r, lid, g.bulk_attn_out, g.bulk_o_tmp, M, s_comp, MAX_PREFILL_CHUNK);
                }
                // GPU-Side Phase Gate: yield ONLY before HBM+xGMI-heavy (O-AR + MoE + MoE-AR) while Decode is active!
                if (do_phase_gate) {
                    gpu::bulk_phase_gate_wait(aql_->decode_gate_flag(r), 25000u, aql_->decode_gate_stats(r), s_comp);
                }
                const bool use_f16_direct = (!is_dense && M >= 256);
                uint32_t* xq_b = is_spatial_bulk ? g.bulk_moe_xq_v17 : g.moe_xq_v17;
                float* xs_b = is_spatial_bulk ? g.bulk_moe_xs_v17 : g.moe_xs_v17;
                float* acc_b = is_spatial_bulk ? g.bulk_moe_acc_f32 : g.moe_v17_acc_f32;
                if (is_dense) {
                    launch_pfar(r, g.bulk_o_tmp, g.pf_ffn_in, cur_res, g.pf_res_attn,
                                g.layers[lid].post_norm, M, 3, g.pf_norm0_fp8, g.pf_norm0_fp8_s, s_comp);
                    run_dense_slice(r, g.pf_ffn_in, g.pf_norm0_fp8, g.pf_norm0_fp8_s, g.pf_moe_out, M, s_comp, MAX_PREFILL_CHUNK);
                } else {
                    launch_pfar(r, g.bulk_o_tmp, g.pf_ffn_in, cur_res, g.pf_res_attn,
                                g.layers[lid].post_norm, M, 4, xq_b, xs_b, s_comp);
                    run_moe_slice(r, lid, g.pf_ffn_in, g.pf_moe_out, M, xq_b, xs_b, true,
                                  acc_b, use_f16_direct ? 4 : 0, s_comp);
                }
                uint16_t* nxt_res = (par == 0) ? g.pf_res1 : g.pf_res0;
                uint8_t* nxt_norm_fp8 = (par == 0) ? g.pf_norm1_fp8 : g.pf_norm0_fp8;
                float* nxt_norm_fp8_s = (par == 0) ? g.pf_norm1_fp8_s : g.pf_norm0_fp8_s;
                const uint16_t* ar_src = use_f16_direct ? reinterpret_cast<const uint16_t*>(acc_b) : g.pf_moe_out;
                if (do_phase_gate) {
                    gpu::bulk_phase_gate_wait(aql_->decode_gate_flag(r), 25000u, aql_->decode_gate_stats(r), s_comp);
                }
                if (lid + 1 < NUM_LAYERS) {
                    launch_pfar(r, ar_src, nullptr, g.pf_res_attn, nxt_res,
                                g.layers[lid + 1].in_norm, M, 3, nxt_norm_fp8, nxt_norm_fp8_s, s_comp, use_f16_direct ? 1 : 0);
                } else {
                    launch_pfar(r, ar_src, g.pf_res0, g.pf_res_attn, g.pf_res0,
                                nullptr, M, 1, nullptr, nullptr, s_comp, use_f16_direct ? 1 : 0);
                }
            }
        }
    }

    if (stop_after_phase_a) return;
    const int final_aux = is_final_slice ? aux_slot_for_layer(NUM_LAYERS - 1) : -1;
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t s_comp = get_comp(r);
        auto& g = gpus_[r];
        if (use_2mb) {
            (void)hipStreamWaitEvent(s_comp, g.ev_ar_ma, 0);
            (void)hipStreamWaitEvent(s_comp, g.ev_ar_mb, 0);
        }
        if (final_aux >= 0) {
            ops::capture_aux_slot(g.pf_res0, g.bulk_aux_cat, final_aux, M, H_DIM, s_comp);
        }
        if (use_bulk_ws) {
            (void)hipEventRecord(g.ev_bulk_slice_done, s_comp);
        }
    }
    if (prof_pf) {
        for (int r = 0; r < tp_size_; ++r) { (void)hipSetDevice(r); (void)hipStreamSynchronize(aql_->stream(r)); }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_t0).count();
        std::fprintf(stderr, "[prof-pf] run_prefill_2mb_overlapped M=%d (m0=%d m1=%d 2mb=%d): %.2f ms (%.2fK tok/s)\n",
                     M, m0, m1, use_2mb ? 1 : 0, ms, (M / (ms / 1000.0)) / 1000.0);
    }
}

void MiMoV2ModelPackage::materialize_dflash_ctx_kv(int M, bool sync_after, bool from_bulk, int stream_sel) {
    if (!has_dflash_ || M <= 0) return;
    static const bool prof_pf = (std::getenv("LAMINAR_PROFILE_PF") != nullptr);
    auto df_t0 = std::chrono::steady_clock::now();
    const bool use_bulk_st = (stream_sel < 0) ? from_bulk : (stream_sel != 0);
    auto get_st = [&](int r) { return use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r); };
    auto get_bl = [&](int r) { return use_bulk_st ? aql_->bulk_blas(r) : aql_->blas(r); };

    if (M <= 16 && !from_bulk) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            XgpuOParams fcp{};
            for (int p = 0; p < tp_size_; ++p) fcp.ipc[p] = xo_ipc_ptrs_[p];
            fcp.attn_out = g.aux_cat; fcp.w_pack = g.df_fc_p; fcp.gamma = g.df_hnorm;
            fcp.norm_out = g.df_ctx_h; fcp.ss_buf = g.xo_ss_buf; fcp.ss_tag = g.xo_ss_tag; fcp.ctl = g.xo_ctl;
            fcp.rank = r; fcp.tp = tp_size_; fcp.M = M; fcp.eps = EPS;
            int rc = aql_->launch_fc5120(fcp, st);
            if (rc != 0) throw std::runtime_error("launch_fc5120 failed");
            rc = aql_->launch_draft_linear_k4096(g.df_ctx_h, g.df_flat_kv_p, g.df_flat_kv, M, df_flat_kv_n_tp_, st);
            if (rc != 0) throw std::runtime_error("launch_draft_linear_k4096 failed");
        }
    } else if (M > 512) {
        // 16K Prefill DFlash ctx materialization: hipBLASLt FP8 fc + fused AR+RMSNorm->FP8 + hipBLASLt FP8 flat_kv!
        for (int c0 = 0; c0 < M; c0 += MAX_MOE_V17_ROWS) {
            int cm = std::min(MAX_MOE_V17_ROWS, M - c0);
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = get_st(r);
                auto& g = gpus_[r];
                const uint16_t* aux_src = from_bulk ? g.bulk_aux_cat : g.aux_cat;
                uint16_t* tmp_out = from_bulk ? g.bulk_o_tmp : g.dense_out;
                uint8_t* xfp8 = from_bulk ? g.bulk_x_fp8 : g.pf_x_fp8;
                float* xfp8s = from_bulk ? g.bulk_x_fp8_s : g.pf_x_fp8_s;
                const int align_c = (cm >= 2048) ? 512 : 128;
                int cm_pad = (cm >= 512 && ((cm + align_c - 1) & ~(align_c - 1)) <= (MAX_PREFILL_CHUNK - c0)) ? ((cm + align_c - 1) & ~(align_c - 1)) : cm;
                gpu::quant_per_token_fp8_fnuz_strided(
                    aux_src + static_cast<size_t>(c0) * (5 * H_DIM) + r * df_fc_k_tp_,
                    5 * H_DIM, xfp8, xfp8s, cm, df_fc_k_tp_, st);
                if (aql_->gemm_fp8_scaled_nt(r, cm_pad, H_DIM, df_fc_k_tp_, xfp8, xfp8s,
                                             g.df_fc_fp8, g.df_fc_fp8_s,
                                             tmp_out + static_cast<size_t>(c0) * H_DIM, st, use_bulk_st) != 0) {
                    const float alpha = 1.0f, beta = 0.0f;
                    rocblas_gemm_ex(
                        get_bl(r), rocblas_operation_transpose, rocblas_operation_none,
                        H_DIM, cm_pad, df_fc_k_tp_, &alpha,
                        g.df_fc_bf16, rocblas_datatype_bf16_r, df_fc_k_tp_,
                        aux_src + static_cast<size_t>(c0) * (5 * H_DIM) + r * df_fc_k_tp_, rocblas_datatype_bf16_r, 5 * H_DIM,
                        &beta,
                        tmp_out + static_cast<size_t>(c0) * H_DIM, rocblas_datatype_bf16_r, H_DIM,
                        tmp_out + static_cast<size_t>(c0) * H_DIM, rocblas_datatype_bf16_r, H_DIM,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                }
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = get_st(r);
                auto& g = gpus_[r];
                uint16_t* tmp_out = from_bulk ? g.bulk_o_tmp : g.dense_out;
                uint8_t* xfp8 = from_bulk ? g.bulk_x_fp8 : g.pf_x_fp8;
                float* xfp8s = from_bulk ? g.bulk_x_fp8_s : g.pf_x_fp8_s;
                PrefillArParams p{};
                for (int q = 0; q < tp_size_; ++q) p.ipc[q] = from_bulk ? bulk_pfar_ipc_ptrs_[q] : pfar_ipc_ptrs_[q];
                p.x = tmp_out + static_cast<size_t>(c0) * H_DIM;
                p.out = nullptr;
                p.resid = nullptr;
                p.out_resid = nullptr;
                p.gamma = g.df_hnorm;
                p.ctl = from_bulk ? g.bulk_pfar_ctl : g.pfar_ctl; p.rank = r; p.tp = tp_size_; p.numel = cm * H_DIM;
                p.mode = 2; p.grid_wgs = 128; p.hidden = H_DIM; p.eps = EPS; p.fused_op = 3;
                p.out_fp8 = xfp8; p.out_fp8_s = xfp8s;
                if (cfg_.enable_prefill_ar_aid && aql_->ep4_aid_routing_valid()) {
                    p.routing_mode = 1;
                    for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
                }
                if (aql_->launch_prefill_ar(p, st) != 0) throw std::runtime_error("launch_prefill_ar (dflash fc) failed");
                const int align_c = (cm >= 2048) ? 512 : 128;
                int cm_pad = (cm >= 512 && ((cm + align_c - 1) & ~(align_c - 1)) <= (MAX_PREFILL_CHUNK - c0)) ? ((cm + align_c - 1) & ~(align_c - 1)) : cm;
                uint16_t* fk_dst = from_bulk ? g.bulk_df_flat_kv : g.df_flat_kv;
                if (aql_->gemm_fp8_scaled_nt(r, cm_pad, df_flat_kv_n_tp_, H_DIM, xfp8, xfp8s,
                                             g.df_flat_kv_fp8, g.df_flat_kv_fp8_s,
                                             fk_dst + static_cast<size_t>(c0) * df_flat_kv_n_tp_, st, use_bulk_st) != 0) {
                    throw std::runtime_error("gemm_fp8_scaled_nt (dflash flat_kv) failed");
                }
            }
        }
    } else {
        const int ar_wgs = (M <= 128) ? 32 : 64;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = get_st(r);
            auto& g = gpus_[r];
            const uint16_t* aux_src = from_bulk ? g.bulk_aux_cat : g.aux_cat;
            uint16_t* tmp_out = from_bulk ? g.bulk_o_tmp : g.dense_out;
            uint8_t* xfp8 = from_bulk ? g.bulk_x_fp8 : g.pf_x_fp8;
            float* xfp8s = from_bulk ? g.bulk_x_fp8_s : g.pf_x_fp8_s;
            if (M >= 64) {
                gpu::quant_per_token_fp8_fnuz_strided(
                    aux_src + r * df_fc_k_tp_, 5 * H_DIM, xfp8, xfp8s, M, df_fc_k_tp_, st);
                if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, df_fc_k_tp_, xfp8, xfp8s,
                                             g.df_fc_fp8, g.df_fc_fp8_s, tmp_out, st, use_bulk_st) != 0) {
                    const float alpha = 1.0f, beta = 0.0f;
                    rocblas_gemm_ex(
                        get_bl(r), rocblas_operation_transpose, rocblas_operation_none,
                        H_DIM, M, df_fc_k_tp_, &alpha,
                        g.df_fc_bf16, rocblas_datatype_bf16_r, df_fc_k_tp_,
                        aux_src + r * df_fc_k_tp_, rocblas_datatype_bf16_r, 5 * H_DIM,
                        &beta, tmp_out, rocblas_datatype_bf16_r, H_DIM,
                        tmp_out, rocblas_datatype_bf16_r, H_DIM,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                }
            } else {
                const float alpha = 1.0f, beta = 0.0f;
                rocblas_gemm_ex(
                    get_bl(r), rocblas_operation_transpose, rocblas_operation_none,
                    H_DIM, M, df_fc_k_tp_, &alpha,
                    g.df_fc_bf16, rocblas_datatype_bf16_r, df_fc_k_tp_,
                    aux_src + r * df_fc_k_tp_, rocblas_datatype_bf16_r, 5 * H_DIM,
                    &beta, tmp_out, rocblas_datatype_bf16_r, H_DIM,
                    tmp_out, rocblas_datatype_bf16_r, H_DIM,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = get_st(r);
            auto& g = gpus_[r];
            uint16_t* tmp_out = from_bulk ? g.bulk_o_tmp : g.dense_out;
            uint8_t* xfp8 = from_bulk ? g.bulk_x_fp8 : g.pf_x_fp8;
            float* xfp8s = from_bulk ? g.bulk_x_fp8_s : g.pf_x_fp8_s;
            PrefillArParams p{};
            for (int q = 0; q < tp_size_; ++q) p.ipc[q] = from_bulk ? bulk_pfar_ipc_ptrs_[q] : pfar_ipc_ptrs_[q];
            p.x = tmp_out; p.out = nullptr; p.resid = nullptr; p.out_resid = nullptr; p.gamma = g.df_hnorm;
            p.ctl = from_bulk ? g.bulk_pfar_ctl : g.pfar_ctl; p.rank = r; p.tp = tp_size_; p.numel = M * H_DIM;
            p.mode = (M >= 64) ? 2 : 0; p.grid_wgs = ar_wgs; p.hidden = H_DIM; p.eps = EPS; p.fused_op = 3;
            p.out_fp8 = xfp8; p.out_fp8_s = xfp8s;
            if (cfg_.enable_prefill_ar_aid && aql_->ep4_aid_routing_valid()) {
                p.routing_mode = 1;
                for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
            }
            if (aql_->launch_prefill_ar(p, st) != 0) throw std::runtime_error("launch_prefill_ar (dflash fc medium) failed");
            int m_pad = (M <= 128) ? 128 : ((M <= 256) ? 256 : 512);
            if (m_pad > MAX_PREFILL_CHUNK) m_pad = M;
            uint16_t* fk_dst = from_bulk ? g.bulk_df_flat_kv : g.df_flat_kv;
            if (aql_->gemm_fp8_scaled_nt(r, from_bulk ? m_pad : M, df_flat_kv_n_tp_, H_DIM, xfp8, xfp8s,
                                         g.df_flat_kv_fp8, g.df_flat_kv_fp8_s, fk_dst, st, use_bulk_st) != 0) {
                throw std::runtime_error("gemm_fp8_scaled_nt (dflash flat_kv medium) failed");
            }
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = get_st(r);
        auto& g = gpus_[r];
        const uint16_t* kn5[5];
        uint16_t* kc5[5];
        uint16_t* vc5[5];
        for (int i = 0; i < 5; ++i) {
            kn5[i] = g.df_layers[i].k_norm;
            kc5[i] = g.df_k[i];
            vc5[i] = g.df_v[i];
        }
        ops::dflash_ctx_kv_scatter(
            from_bulk ? g.bulk_df_flat_kv : g.df_flat_kv, kn5, g.cs_swa, from_bulk ? g.bulk_pos : g.dyn_pos,
            from_bulk ? g.bulk_loc : g.dyn_loc, kc5, vc5,
            nkv_df_tp_ * 128, nkv_df_tp_ * 128, M, EPS, DFLASH_V_SCALE, st, nkv_df_tp_);
    }
    if (sync_after || prof_pf) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(get_st(r));
        }
        if (prof_pf && M >= 1024) {
            double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - df_t0).count();
            std::fprintf(stderr, "[prof-pf] materialize_dflash_ctx_kv M=%d: %.2f ms\n", M, dms);
        }
    }
}


void MiMoV2ModelPackage::sample_rows_gpu_zero_d2h(
    const std::vector<GpuRowSampleJob>& jobs,
    int total_rows,
    bool compute_lm_head,
    bool from_bulk,
    int stream_sel,
    int dp_local_rank,
    std::vector<std::vector<int32_t>>& out_accepted,
    std::vector<std::vector<TokenLogprobInfo>>& out_logprobs,
    const int32_t* hidden_row_indices) {
    const int N_jobs = static_cast<int>(jobs.size());
    out_accepted.assign(static_cast<size_t>(N_jobs), {});
    out_logprobs.assign(static_cast<size_t>(N_jobs), {});
    if (N_jobs <= 0 || total_rows <= 0) return;

    const bool use_bulk_st = (stream_sel < 0) ? from_bulk : (stream_sel != 0);
    const int r_begin = (dp_local_rank >= 0) ? dp_local_rank : 0;
    const int r_end = (dp_local_rank >= 0) ? (dp_local_rank + 1) : tp_size_;
    const int bm_stride = (vocab_size_ + 31) / 32;

    if (compute_lm_head) {
        for (int r = r_begin; r < r_end; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r);
            auto& g = gpus_[r];
            const uint16_t* src_res = from_bulk ? g.pf_res0 : g.resid_a;
            uint16_t* tmp_norm = from_bulk ? g.pf_norm0 : g.norm_buf;
            if (hidden_row_indices != nullptr) {
                for (int m = 0; m < total_rows; ++m) {
                    gpu::rmsnorm_bf16(
                        src_res + static_cast<size_t>(hidden_row_indices[m]) * H_DIM,
                        g.final_norm, tmp_norm + static_cast<size_t>(m) * H_DIM, 1, H_DIM, EPS, st);
                }
            } else {
                gpu::rmsnorm_bf16(src_res, g.final_norm, tmp_norm, total_rows, H_DIM, EPS, st);
            }
            const int sr = (dp_local_rank >= 0) ? vocab_size_ : g.shard_rows;
            const uint16_t* lm_w = (dp_local_rank >= 0) ? g.dp_lm_bf16 : g.lm_bf16;
            float* lm_out = (dp_local_rank >= 0) ? g.dp_lm_logits_f32 : g.lm_logits_shard;
            gpu::gemm_bf16_to_f32_nt(use_bulk_st ? aql_->bulk_blas(r) : aql_->blas(r), total_rows, sr, H_DIM, tmp_norm, lm_w, lm_out);
        }
    }

    std::vector<gpu::GpuLogitRowTransform> h_rows(static_cast<size_t>(total_rows));
    for (auto& tr : h_rows) {
        tr.rep_penalty = 1.0f;
        tr.pres_penalty = 0.0f;
        tr.freq_penalty = 0.0f;
        tr.bitmask_row = -1;
        tr.pen_offset = 0;
        tr.pen_count = 0;
        tr.bias_offset = 0;
        tr.bias_count = 0;
    }
    std::vector<int32_t> h_bitmasks;
    std::vector<int32_t> h_pen_ids, h_pen_cnts, h_bias_ids;
    std::vector<float> h_bias_vals;
    std::vector<float> h_unit(static_cast<size_t>(total_rows), 1.0f);
    std::vector<float> h_inv_t(static_cast<size_t>(total_rows), 1.0f);
    std::vector<int> grammar_valid_len(static_cast<size_t>(N_jobs), 0);
    std::vector<int32_t> bm_scratch;

    int num_bm_rows = 0;
    bool any_transform = false;
    bool need_scaled_z = false;
    for (int ji = 0; ji < N_jobs; ++ji) {
        const auto& job = jobs[ji];
        auto* req = job.req;
        const auto& sp = req->sampling;
        const int W = std::max(1, job.block_size);
        const int K = W - 1;
        const bool need_pen = sp.has_penalties();
        const float row_inv_t = sp.is_greedy() ? 1.0f : (1.0f / std::max(sp.temperature, 1e-5f));

        // Prompt tokens only affect repetition_penalty (cnt=0); output tokens apply all penalties (cnt>=1).
        std::unordered_map<int32_t, int> base_counts;
        if (need_pen) {
            base_counts.reserve(req->prompt_token_ids.size() + req->output_token_ids.size() + static_cast<size_t>(W));
            if (sp.repetition_penalty != 1.0f) {
                for (int32_t t : req->prompt_token_ids) {
                    if (t >= 0 && t < vocab_size_) base_counts.emplace(t, 0);
                }
            }
            for (int32_t t : req->output_token_ids) {
                if (t >= 0 && t < vocab_size_) base_counts[t] += 1;
            }
        }
        std::unordered_map<int32_t, float> dedup_biases;
        for (const auto& [tid, bv] : sp.logit_bias) {
            if (tid >= 0 && tid < vocab_size_ && std::isfinite(bv)) dedup_biases[tid] += bv;
        }
        std::unordered_set<int32_t> min_tok_suppressed;
        if (sp.min_tokens > 0) {
            if (!sp.ignore_eos) {
                for (int32_t eid : eos_ids_) {
                    if (eid >= 0 && eid < vocab_size_) min_tok_suppressed.insert(eid);
                }
            }
            for (int32_t sid : sp.stop_token_ids) {
                if (sid >= 0 && sid < vocab_size_) min_tok_suppressed.insert(sid);
            }
        }

        RequestGrammarMatcher* gm = req->grammar_matcher.get();
        int gm_pushed = 0;
        int g_valid = W;

        for (int j = 0; j < W; ++j) {
            const int row = job.row_start + j;
            if (row < 0 || row >= total_rows) break;
            h_inv_t[row] = row_inv_t;
            need_scaled_z |= (!sp.is_greedy() && row_inv_t != 1.0f && sp.top_k <= 0);

            auto& tr = h_rows[row];
            if (need_pen) {
                tr.rep_penalty = sp.repetition_penalty;
                tr.pres_penalty = sp.presence_penalty;
                tr.freq_penalty = sp.frequency_penalty;
                if (j > 0 && job.has_draft && job.draft_cands) {
                    const int32_t prev_d = job.draft_cands[j - 1];
                    if (prev_d >= 0 && prev_d < vocab_size_) base_counts[prev_d] += 1;
                }
                tr.pen_offset = static_cast<int32_t>(h_pen_ids.size());
                for (const auto& [tid, cnt] : base_counts) {
                    h_pen_ids.push_back(tid);
                    h_pen_cnts.push_back(cnt);
                }
                tr.pen_count = static_cast<int32_t>(h_pen_ids.size()) - tr.pen_offset;
                if (tr.pen_count > 0) any_transform = true;
            }

            const bool suppress_stop = (sp.min_tokens > 0 && (job.generated_base + j) < sp.min_tokens && !min_tok_suppressed.empty());
            if (!dedup_biases.empty() || suppress_stop) {
                tr.bias_offset = static_cast<int32_t>(h_bias_ids.size());
                for (const auto& [tid, bv] : dedup_biases) {
                    if (!suppress_stop || !min_tok_suppressed.count(tid)) {
                        h_bias_ids.push_back(tid);
                        h_bias_vals.push_back(bv);
                    }
                }
                if (suppress_stop) {
                    for (int32_t sid : min_tok_suppressed) {
                        h_bias_ids.push_back(sid);
                        h_bias_vals.push_back(-1e30f);
                    }
                }
                tr.bias_count = static_cast<int32_t>(h_bias_ids.size()) - tr.bias_offset;
                if (tr.bias_count > 0) any_transform = true;
            }

            if (gm && !gm->is_terminated()) {
                if (gm->fill_next_token_bitmask(bm_scratch)) {
                    tr.bitmask_row = num_bm_rows++;
                    h_bitmasks.insert(h_bitmasks.end(), bm_scratch.begin(), bm_scratch.end());
                    any_transform = true;
                }
                if (j < K) {
                    if (job.has_draft && job.draft_cands && gm->accept_token(job.draft_cands[j])) {
                        ++gm_pushed;
                    } else {
                        g_valid = j + 1;
                        break;
                    }
                }
            }
        }
        if (gm && gm_pushed > 0) {
            gm->rollback(gm_pushed);
        }
        grammar_valid_len[ji] = g_valid;
    }

    auto ensure_lt_cap = [&](auto*& ptr, size_t& cap, size_t need) {
        if (need <= cap) return;
        if (ptr) (void)hipFree(ptr);
        size_t new_cap = std::max(need, cap ? (cap * 2) : need);
        if (hipMalloc(&ptr, new_cap * sizeof(*ptr)) != hipSuccess) {
            ptr = nullptr;
            cap = 0;
            throw std::runtime_error("hipMalloc failed growing MiMo logit transform buffer");
        }
        cap = new_cap;
    };

    std::vector<float> s_vals[kMaxGpus], s_stats[kMaxGpus], s_scaled_stats[kMaxGpus];
    std::vector<int32_t> s_ids[kMaxGpus];
    for (int r = r_begin; r < r_end; ++r) {
        s_vals[r].resize(static_cast<size_t>(total_rows) * 64);
        s_ids[r].resize(static_cast<size_t>(total_rows) * 64);
        s_stats[r].resize(static_cast<size_t>(total_rows) * 4);
        if (need_scaled_z) s_scaled_stats[r].resize(static_cast<size_t>(total_rows) * 4);
        (void)hipSetDevice(r);
        hipStream_t st = use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r);
        auto& g = gpus_[r];
        const int sr = (dp_local_rank >= 0) ? vocab_size_ : g.shard_rows;
        const int soff = (dp_local_rank >= 0) ? 0 : (r * g.shard_rows);
        float* lm_out = (dp_local_rank >= 0) ? g.dp_lm_logits_f32 : g.lm_logits_shard;

        if (any_transform) {
            if (!h_bitmasks.empty()) ensure_lt_cap(g.lt_bitmasks, g.lt_bitmasks_cap, h_bitmasks.size());
            if (!h_pen_ids.empty()) {
                size_t prev_cap = g.lt_pen_cap;
                if (h_pen_ids.size() > prev_cap) {
                    size_t tmp_cap = prev_cap;
                    ensure_lt_cap(g.lt_pen_ids, tmp_cap, h_pen_ids.size());
                    ensure_lt_cap(g.lt_pen_cnts, g.lt_pen_cap, h_pen_ids.size());
                }
            }
            if (!h_bias_ids.empty()) {
                size_t prev_cap = g.lt_bias_cap;
                if (h_bias_ids.size() > prev_cap) {
                    size_t tmp_cap = prev_cap;
                    ensure_lt_cap(g.lt_bias_ids, tmp_cap, h_bias_ids.size());
                    ensure_lt_cap(g.lt_bias_vals, g.lt_bias_cap, h_bias_ids.size());
                }
            }
            (void)hipMemcpyAsync(g.lt_rows, h_rows.data(), static_cast<size_t>(total_rows) * sizeof(gpu::GpuLogitRowTransform), hipMemcpyHostToDevice, st);
            if (!h_bitmasks.empty()) {
                (void)hipMemcpyAsync(g.lt_bitmasks, h_bitmasks.data(), h_bitmasks.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
            if (!h_pen_ids.empty()) {
                (void)hipMemcpyAsync(g.lt_pen_ids, h_pen_ids.data(), h_pen_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.lt_pen_cnts, h_pen_cnts.data(), h_pen_cnts.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
            if (!h_bias_ids.empty()) {
                (void)hipMemcpyAsync(g.lt_bias_ids, h_bias_ids.data(), h_bias_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.lt_bias_vals, h_bias_vals.data(), h_bias_vals.size() * sizeof(float), hipMemcpyHostToDevice, st);
            }
            gpu::apply_logit_transforms_f32(
                lm_out, g.lt_rows,
                h_bitmasks.empty() ? nullptr : g.lt_bitmasks, bm_stride,
                h_pen_ids.empty() ? nullptr : g.lt_pen_ids,
                h_pen_cnts.empty() ? nullptr : g.lt_pen_cnts,
                h_bias_ids.empty() ? nullptr : g.lt_bias_ids,
                h_bias_vals.empty() ? nullptr : g.lt_bias_vals,
                soff, sr, total_rows, st);
        }
        if (need_scaled_z) {
            (void)hipMemcpyAsync(g.stoch_inv_t, h_inv_t.data(), static_cast<size_t>(total_rows) * sizeof(float), hipMemcpyHostToDevice, st);
            gpu::shard_topk64_lse_f32(
                lm_out, g.stoch_inv_t, nullptr, soff, sr, total_rows,
                g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats, st);
            (void)hipMemcpyAsync(s_scaled_stats[r].data(), g.stoch_stats, s_scaled_stats[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
        }
        // Raw pass with draft_toks=nullptr yields exact unseen_ub in stats[2] (stats[3] == 2.0f) for exact refinement.
        (void)hipMemcpyAsync(g.stoch_inv_t, h_unit.data(), static_cast<size_t>(total_rows) * sizeof(float), hipMemcpyHostToDevice, st);
        gpu::shard_topk64_lse_f32(
            lm_out, g.stoch_inv_t, nullptr, soff, sr, total_rows,
            g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats, st);
        (void)hipMemcpyAsync(s_vals[r].data(), g.stoch_top_vals, s_vals[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
        (void)hipMemcpyAsync(s_ids[r].data(), g.stoch_top_ids, s_ids[r].size() * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void)hipMemcpyAsync(s_stats[r].data(), g.stoch_stats, s_stats[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
    }
    for (int r = r_begin; r < r_end; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r));
    }

    thread_local std::mt19937_64 tl_rng(std::random_device{}());
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    using Cand = std::pair<float, int32_t>;
    auto cand_higher = [](const Cand& a, const Cand& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    auto sample_merged_row = [&](int row, const SamplingParams& sp, int32_t dtok, bool do_reject,
                                 std::mt19937_64& rng, bool& accepted_draft,
                                 TokenLogprobInfo* out_lp) -> int32_t {
        accepted_draft = false;
        const int top_lp = out_lp ? std::clamp(sp.top_logprobs, 0, 20) : 0;
        double raw_gmax = -1e30;
        for (int r = r_begin; r < r_end; ++r) {
            raw_gmax = std::max(raw_gmax, static_cast<double>(s_stats[r][row * 4 + 0]));
        }
        if (raw_gmax <= -1e29) {
            if (out_lp) { out_lp->token_id = 0; out_lp->logprob = 0.0f; out_lp->top_logprobs.clear(); }
            return 0;
        }
        const double scale = sp.is_greedy() ? 1.0 : (1.0 / std::max<double>(sp.temperature, 1e-5));
        double raw_total_z = 0.0;
        double scaled_total_z = 0.0;
        for (int r = r_begin; r < r_end; ++r) {
            const float rm = s_stats[r][row * 4 + 0];
            const float rs = s_stats[r][row * 4 + 1];
            if (rs > 0.0f && rm > -1e29f) {
                raw_total_z += static_cast<double>(rs) * std::exp(static_cast<double>(rm) - raw_gmax);
            }
            const float* ss = (need_scaled_z && !sp.is_greedy() && scale != 1.0)
                                  ? (s_scaled_stats[r].data() + static_cast<size_t>(row) * 4)
                                  : (s_stats[r].data() + static_cast<size_t>(row) * 4);
            if (ss[1] > 0.0f && ss[0] > -1e29f) {
                scaled_total_z += static_cast<double>(ss[1]) * std::exp(static_cast<double>(ss[0]) - raw_gmax * scale);
            }
        }
        auto logit_mass = [&](float v) { return std::exp((static_cast<double>(v) - raw_gmax) * scale); };

        std::array<std::array<float, 64>, kMaxGpus> last_vals{};
        std::array<std::array<int32_t, 64>, kMaxGpus> last_ids{};
        std::array<float, kMaxGpus> upper{};
        upper.fill(-1e30f);
        std::vector<Cand> cand;
        cand.reserve(static_cast<size_t>((r_end - r_begin) * 64));
        for (int r = r_begin; r < r_end; ++r) {
            const float* vp = s_vals[r].data() + static_cast<size_t>(row) * 64;
            const int32_t* ip = s_ids[r].data() + static_cast<size_t>(row) * 64;
            std::copy_n(vp, 64, last_vals[r].data());
            std::copy_n(ip, 64, last_ids[r].data());
            for (int k = 0; k < 64 && ip[k] >= 0; ++k) cand.emplace_back(vp[k], ip[k]);
            upper[r] = (s_stats[r][row * 4 + 3] > 1.5f) ? s_stats[r][row * 4 + 2] : s_stats[r][row * 4 + 0];
        }

        const double u_accept = (do_reject && dtok >= 0 && !sp.is_greedy()) ? u01(rng) : 0.0;
        const double u_sample = sp.is_greedy() ? 0.0 : u01(rng);
        int keep = 0;
        double kept_z = 0.0;
        bool unrestricted_prefix = false;
        while (true) {
            std::sort(cand.begin(), cand.end(), cand_higher);
            if (cand.empty()) {
                if (out_lp) { out_lp->token_id = 0; out_lp->logprob = 0.0f; out_lp->top_logprobs.clear(); }
                return 0;
            }
            float unseen = -1e30f;
            for (int r = r_begin; r < r_end; ++r) unseen = std::max(unseen, upper[r]);
            const bool exhausted = (unseen <= -1e29f);
            const int guaranteed = exhausted
                ? static_cast<int>(cand.size())
                : static_cast<int>(std::lower_bound(cand.begin(), cand.end(), unseen,
                    [](const Cand& c, float bound) { return c.first > bound; }) - cand.begin());

            const int bound = (sp.top_k > 0) ? std::min(sp.top_k, static_cast<int>(cand.size()))
                                             : static_cast<int>(cand.size());
            keep = bound;
            kept_z = 0.0;
            unrestricted_prefix = false;
            if (sp.is_greedy()) {
                keep = 1;
                kept_z = 1.0;
            } else {
                double denom = scaled_total_z;
                if (sp.top_k > 0) {
                    denom = 0.0;
                    for (int i = 0; i < bound; ++i) denom += logit_mass(cand[i].first);
                }
                for (int i = 0; i < bound; ++i) {
                    double p = logit_mass(cand[i].first);
                    if (i > 0 && sp.min_p > 0.0f && p < static_cast<double>(sp.min_p)) { keep = i; break; }
                    kept_z += p;
                    if (sp.top_p < 1.0f && kept_z >= denom * static_cast<double>(sp.top_p)) { keep = i + 1; break; }
                }
            }
            const bool k_known = (sp.top_k <= 0) || (guaranteed >= sp.top_k) || exhausted;
            bool enough = sp.is_greedy()
                ? (guaranteed >= 1)
                : (k_known && (exhausted ||
                    (sp.top_k > 0 && guaranteed >= sp.top_k) ||
                    (keep <= guaranteed && sp.top_p < 1.0f && kept_z >= static_cast<double>(sp.top_p) * scaled_total_z) ||
                    (keep <= guaranteed && sp.min_p > 0.0f && logit_mass(unseen) < static_cast<double>(sp.min_p))));
            if (!sp.is_greedy() && sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f) {
                double p_pref = 0.0;
                bool dtok_resolved = !(do_reject && dtok >= 0);
                for (int i = 0; i < guaranteed; ++i) {
                    p_pref += logit_mass(cand[i].first);
                    if (cand[i].second == dtok) dtok_resolved = true;
                }
                if (exhausted || (p_pref > u_sample * scaled_total_z && (dtok_resolved || logit_mass(unseen) / std::max(scaled_total_z, 1e-30) <= u_accept))) {
                    keep = guaranteed;
                    kept_z = exhausted ? p_pref : scaled_total_z;
                    unrestricted_prefix = !exhausted;
                    enough = true;
                }
            }
            if (enough && (guaranteed >= top_lp || exhausted)) break;

            // Exact GPU refinement: mask previously returned top-64 IDs to -inf and pull next 64/shard.
            std::array<float, 64> off_bias;
            off_bias.fill(-1e30f);
            for (int r = r_begin; r < r_end; ++r) {
                if (upper[r] <= -1e29f) continue;
                int n = 0;
                while (n < 64 && last_ids[r][n] >= 0) ++n;
                if (n == 0) { upper[r] = -1e30f; continue; }
                (void)hipSetDevice(r);
                hipStream_t st = use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r);
                auto& g = gpus_[r];
                const int sr = (dp_local_rank >= 0) ? vocab_size_ : g.shard_rows;
                const int soff = (dp_local_rank >= 0) ? 0 : (r * g.shard_rows);
                float* row_logits = ((dp_local_rank >= 0) ? g.dp_lm_logits_f32 : g.lm_logits_shard)
                                    + static_cast<size_t>(row) * sr;
                gpu::GpuLogitRowTransform tr{1.0f, 0.0f, 0.0f, -1, 0, 0, 0, n};
                (void)hipMemcpyAsync(g.lt_rows, &tr, sizeof(tr), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.lt_bias_ids, last_ids[r].data(), static_cast<size_t>(n) * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.lt_bias_vals, off_bias.data(), static_cast<size_t>(n) * sizeof(float), hipMemcpyHostToDevice, st);
                gpu::apply_logit_transforms_f32(
                    row_logits, g.lt_rows, nullptr, bm_stride, nullptr, nullptr,
                    g.lt_bias_ids, g.lt_bias_vals, soff, sr, 1, st);
                gpu::shard_topk64_lse_f32(
                    row_logits, g.stoch_inv_t, nullptr, soff, sr, 1,
                    g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats, st);
                std::array<float, 4> st4{};
                (void)hipMemcpyAsync(last_vals[r].data(), g.stoch_top_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(last_ids[r].data(), g.stoch_top_ids, 64 * sizeof(int32_t), hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(st4.data(), g.stoch_stats, 4 * sizeof(float), hipMemcpyDeviceToHost, st);
                (void)hipStreamSynchronize(st);
                upper[r] = (st4[3] > 1.5f) ? st4[2] : st4[0];
                for (int k = 0; k < 64 && last_ids[r][k] >= 0; ++k) cand.emplace_back(last_vals[r][k], last_ids[r][k]);
            }
        }

        auto fill_logprob = [&](int32_t chosen_tok, float chosen_raw_val) {
            if (!out_lp) return;
            const double lse = raw_gmax + std::log(std::max(raw_total_z, 1e-30));
            out_lp->token_id = chosen_tok;
            out_lp->logprob = static_cast<float>(static_cast<double>(chosen_raw_val) - lse);
            out_lp->top_logprobs.clear();
            const int tk = std::min(top_lp, static_cast<int>(cand.size()));
            out_lp->top_logprobs.reserve(static_cast<size_t>(tk));
            for (int i = 0; i < tk; ++i) {
                out_lp->top_logprobs.push_back(TopLogprobEntry{
                    cand[i].second, static_cast<float>(static_cast<double>(cand[i].first) - lse)});
            }
        };

        if (sp.is_greedy()) {
            const int32_t bi = cand[0].second;
            if (do_reject && dtok >= 0 && bi == dtok) accepted_draft = true;
            fill_logprob(bi, cand[0].first);
            return bi;
        }

        std::vector<double> probs(static_cast<size_t>(keep));
        const double inv_z = (kept_z > 0.0) ? (1.0 / kept_z) : 1.0;
        for (int i = 0; i < keep; ++i) probs[i] = logit_mass(cand[i].first) * inv_z;

        if (do_reject && dtok >= 0) {
            int didx = -1;
            double pd = 0.0;
            for (int i = 0; i < keep; ++i) {
                if (cand[i].second == dtok) { didx = i; pd = probs[i]; break; }
            }
            if (didx >= 0 && u_accept < pd) {
                accepted_draft = true;
                fill_logprob(dtok, cand[didx].first);
                return dtok;
            }
            if (didx >= 0 && keep > 1 && !unrestricted_prefix) {
                probs[didx] = 0.0;
                double rem = 0.0;
                for (int i = 0; i < keep; ++i) rem += probs[i];
                if (rem <= 1e-12) probs[didx] = 1.0;
            }
        }
        double tot = unrestricted_prefix ? 1.0 : 0.0;
        if (!unrestricted_prefix) {
            for (int i = 0; i < keep; ++i) tot += probs[i];
        }
        double u = u_sample * tot;
        double acc_p = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc_p += probs[i];
            if (u <= acc_p) {
                fill_logprob(cand[i].second, cand[i].first);
                return cand[i].second;
            }
        }
        fill_logprob(cand[keep - 1].second, cand[keep - 1].first);
        return cand[keep - 1].second;
    };

    for (int ji = 0; ji < N_jobs; ++ji) {
        const auto& job = jobs[ji];
        auto* req = job.req;
        const auto& sp = req->sampling;
        const int W = std::max(1, job.block_size);
        const int K = std::min(W - 1, std::max(0, grammar_valid_len[ji] - 1));
        const bool need_lp = (sp.logprobs || sp.top_logprobs > 0);
        RequestGrammarMatcher* gm = req->grammar_matcher.get();

        std::mt19937_64 seeded_rng;
        auto rng_for_pos = [&](int j) -> std::mt19937_64& {
            if (sp.seed.has_value()) {
                seeded_rng.seed(*sp.seed ^ (static_cast<uint64_t>(job.generated_base + j) * 0x9e3779b97f4a7c15ULL));
                return seeded_rng;
            }
            return tl_rng;
        };

        auto& acc = out_accepted[ji];
        auto& lps = out_logprobs[ji];
        acc.reserve(static_cast<size_t>(W));
        if (need_lp) lps.reserve(static_cast<size_t>(W));

        bool all_acc = true;
        for (int j = 0; j < K; ++j) {
            if (gm && gm->is_terminated()) { all_acc = false; break; }
            bool hit = false;
            TokenLogprobInfo lp_tmp;
            const bool do_rej = (job.has_draft && job.draft_cands != nullptr);
            int32_t tok = sample_merged_row(
                job.row_start + j, sp, do_rej ? job.draft_cands[j] : -1, do_rej, rng_for_pos(j), hit, need_lp ? &lp_tmp : nullptr);
            if (gm) (void)gm->accept_token(tok);
            acc.push_back(tok);
            if (need_lp) lps.push_back(std::move(lp_tmp));
            if (!do_rej || !hit || (gm && gm->is_terminated())) { all_acc = false; break; }
        }
        if (all_acc && (!gm || !gm->is_terminated())) {
            bool dummy = false;
            TokenLogprobInfo lp_tmp;
            int32_t tok = sample_merged_row(
                job.row_start + K, sp, -1, false, rng_for_pos(K), dummy, need_lp ? &lp_tmp : nullptr);
            if (gm) (void)gm->accept_token(tok);
            acc.push_back(tok);
            if (need_lp) lps.push_back(std::move(lp_tmp));
        }
        if (acc.empty()) {
            // Safety fallback: never return 0 tokens (e.g. if grammar already terminated prior to step)
            int32_t eos = eos_ids_.empty() ? 0 : *eos_ids_.begin();
            acc.push_back(eos);
            if (need_lp) {
                TokenLogprobInfo lp_tmp; lp_tmp.token_id = eos; lp_tmp.logprob = 0.0f;
                lps.push_back(std::move(lp_tmp));
            }
        }
    }
}

StepOutput MiMoV2ModelPackage::prefill_chunk(
    GenerationRequest& req, int chunk_start, int chunk_end, bool is_last_chunk, bool /*use_bulk_priority*/) {
    req.prefill_layer_cursor = 0;
    auto [done, out] = prefill_chunk_sliced(req, chunk_start, chunk_end, is_last_chunk, NUM_LAYERS);
    (void)done;
    return out;
}

std::pair<bool, StepOutput> MiMoV2ModelPackage::prefill_chunk_sliced(
    GenerationRequest& req, int chunk_start, int chunk_end, bool is_last_chunk, int max_layers,
    ExecutionLane lane, bool enable_phase_gate) {
    auto t0 = std::chrono::steady_clock::now();
    sync_bulk_slice();  // Ensure any previously launched async bulk slice finished before starting next slice

    const int M = chunk_end - chunk_start;
    const int lid_start = std::clamp(req.prefill_layer_cursor, 0, NUM_LAYERS);
    const int lid_end = std::min(NUM_LAYERS, lid_start + std::max(1, max_layers));
    const bool is_chunk_done = (lid_end >= NUM_LAYERS);
    const bool is_spatial_bulk =
        (lane == ExecutionLane::SpatialBulk && aql_->spatial_cu_mask_valid()) ||
        (lane == ExecutionLane::SpatialBulkWide && aql_->spatial_wide_valid());
    const bool is_phase_split = (is_spatial_bulk && !enable_phase_gate &&
                                 req.h2d_layer_consumer_id < 0 && max_layers < NUM_LAYERS);
    const bool same_chunk = (bulk_active_rid_ == req.request_id &&
                             bulk_active_chunk_start_ == chunk_start &&
                             bulk_active_chunk_end_ == chunk_end);
    if (!same_chunk) {
        bulk_phase_a_pending_ = false;
        bulk_phase_a_lid_ = -1;
    }
    const bool resuming = ((lid_start > 0 || bulk_phase_a_pending_) && same_chunk);
    const bool use_bulk_st = (!is_chunk_done || resuming || is_spatial_bulk);
    auto get_pf_st = [&](int r) {
        if (is_spatial_bulk) return aql_->lane_stream(r, lane);
        return use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r);
    };
    if (!resuming) {
        // Fresh chunk start (lid_start == 0): encode multimodal inputs + embed lookup straight into pf_res0!
        if (!req.multimodal.empty() && !req.multimodal.encoded && mm_enc_) {
            if (!req.multimodal.images.empty()) {
                req.multimodal.encoded_bf16_host[image_token_id_] = mm_enc_->encode_visual(req.multimodal.images);
            }
            if (!req.multimodal.videos.empty()) {
                req.multimodal.encoded_bf16_host[video_token_id_] = mm_enc_->encode_visual(req.multimodal.videos);
            }
            if (!req.multimodal.audios.empty()) {
                req.multimodal.encoded_bf16_host[audio_token_id_] = mm_enc_->encode_audio(req.multimodal.audios);
            }
            req.multimodal.encoded = true;
        }

        const bool use_swa_ring = (swa_ring_pool_ && req.swa_ring_slot >= 0);
        const int64_t ring_base = use_swa_ring ? (1LL + static_cast<int64_t>(req.swa_ring_slot) * swa_ring_stride_) : 0;
        // All chunks run through run_prefill_2mb_overlapped (direct BF16 pf_k_contig/pf_v_contig),
        // so only the final `swa_ring_stride_` tokens need to persist in the circular ring!
        const int swa_persist_from = use_swa_ring ? std::max(chunk_start, chunk_end - swa_ring_stride_) : chunk_start;
        bulk_h_tids_.resize(M); bulk_h_pos_.resize(M); bulk_h_loc_.resize(M); bulk_h_swa_loc_.resize(M);
        for (int i = 0; i < M; ++i) {
            int pos = chunk_start + i;
            bulk_h_tids_[i] = req.prompt_token_ids[pos];
            bulk_h_pos_[i] = pos;
            bulk_h_loc_[i] = req.kv_slot_ids[pos];
            if (use_swa_ring) {
                bulk_h_swa_loc_[i] = (pos >= swa_persist_from) ? (ring_base + (pos % swa_ring_stride_)) : -1;
            } else {
                bulk_h_swa_loc_[i] = bulk_h_loc_[i];
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = get_pf_st(r);
            auto& g = gpus_[r];
            (void)hipMemcpyAsync(g.bulk_tok_ids, bulk_h_tids_.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.bulk_pos, bulk_h_pos_.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.bulk_loc, bulk_h_loc_.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.bulk_swa_loc, bulk_h_swa_loc_.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
            gpu::embed_lookup_bf16(g.bulk_tok_ids, g.embed_w, g.pf_res0, M, H_DIM, st);
        }
        if (!req.multimodal.encoded_bf16_host.empty()) {
            for (const auto& [mtid, emb_vec] : req.multimodal.encoded_bf16_host) {
                int global_occ = 0;
                for (int p = 0; p < chunk_start; ++p) {
                    if (req.prompt_token_ids[p] == mtid) ++global_occ;
                }
                for (int i = 0; i < M; ++i) {
                    if (req.prompt_token_ids[chunk_start + i] == mtid) {
                        const uint16_t* src = emb_vec.data() + static_cast<size_t>(global_occ) * H_DIM;
                        for (int r = 0; r < tp_size_; ++r) {
                            (void)hipSetDevice(r);
                            hipStream_t st = get_pf_st(r);
                            (void)hipMemcpyAsync(gpus_[r].pf_res0 + static_cast<size_t>(i) * H_DIM,
                                                 src, H_DIM * 2, hipMemcpyHostToDevice, st);
                        }
                        ++global_occ;
                    }
                }
            }
        }
        bulk_active_rid_ = req.request_id;
        bulk_active_M_ = M;
        bulk_active_chunk_start_ = chunk_start;
        bulk_active_chunk_end_ = chunk_end;
        bulk_kv_slots_host_.assign(req.kv_slot_ids.begin(), req.kv_slot_ids.begin() + chunk_end);
        bulk_kv_offs_[0] = 0; bulk_kv_offs_[1] = chunk_end;
        bulk_q_offs_[0] = 0; bulk_q_offs_[1] = M;
        if (swa_ring_pool_ && req.swa_ring_slot >= 0) {
            const int32_t rb = 1 + req.swa_ring_slot * swa_ring_stride_;
            const int swa_beg = (req.state_cached_prefix_len > 0 || chunk_start > req.cached_prefix_len)
                                    ? std::max(0, chunk_start - sliding_window_)
                                    : chunk_start;
            bulk_swa_slots_host_.resize(static_cast<size_t>(chunk_end - swa_beg));
            for (int p = swa_beg; p < chunk_end; ++p) {
                bulk_swa_slots_host_[static_cast<size_t>(p - swa_beg)] = rb + (p % swa_ring_stride_);
            }
            bulk_swa_offs_[0] = 0;
            bulk_swa_offs_[1] = chunk_end - swa_beg;
        } else {
            bulk_swa_slots_host_.clear();
            bulk_swa_offs_[0] = 0; bulk_swa_offs_[1] = 0;
        }
    }
    // ZERO-SAVE RESUME: when `resuming == true`, pf_res0/pf_res1, pf_norm0/pf_norm1, bulk_aux_cat,
    // bulk_pos, bulk_loc, bulk_kv_slots, bulk_q_offsets, bulk_kv_offsets are ALREADY intact in HBM!
    // ZERO D2D save/restore copies, ZERO reset_general_ipc_state() needed (bulk_pfar_ctl is isolated)!

    LayerTransferHandle h2d_handle{req.h2d_layer_consumer_id, req.h2d_layer_fence_id};
    if (!resuming && (kv_fp8_ || swa_ring_pool_)) {
        bulk_pf_contig_idx_.resize(M);
        for (int i = 0; i < M; ++i) bulk_pf_contig_idx_[i] = chunk_start + i;
        bulk_pf_pfx_slots_.clear(); bulk_pf_pfx_dst_.clear();
        bulk_pf_swa_pfx_slots_.clear(); bulk_pf_swa_pfx_dst_.clear();
        if (chunk_start > 0) {
            bulk_pf_pfx_slots_.resize(chunk_start);
            bulk_pf_pfx_dst_.resize(chunk_start);
            for (int p = 0; p < chunk_start; ++p) {
                bulk_pf_pfx_slots_[p] = req.kv_slot_ids[p];
                bulk_pf_pfx_dst_[p] = p;
            }
            if (!swa_ring_pool_ || req.state_cached_prefix_len > 0 || chunk_start > req.cached_prefix_len) {
                const int swa_pfx_beg = std::max(0, chunk_start - sliding_window_);
                const int swa_pfx_cnt = chunk_start - swa_pfx_beg;
                bulk_pf_swa_pfx_slots_.resize(swa_pfx_cnt);
                bulk_pf_swa_pfx_dst_.resize(swa_pfx_cnt);
                const int32_t rb = (swa_ring_pool_ && req.swa_ring_slot >= 0) ? (1 + req.swa_ring_slot * swa_ring_stride_) : 0;
                for (int p = swa_pfx_beg; p < chunk_start; ++p) {
                    bulk_pf_swa_pfx_slots_[p - swa_pfx_beg] = (swa_ring_pool_ && req.swa_ring_slot >= 0)
                                                                  ? (rb + (p % swa_ring_stride_))
                                                                  : req.kv_slot_ids[p];
                    bulk_pf_swa_pfx_dst_[p - swa_pfx_beg] = p;
                }
            }
        }
        bulk_pf_prefix_count_ = static_cast<int>(bulk_pf_pfx_slots_.size());
        bulk_pf_swa_prefix_count_ = static_cast<int>(bulk_pf_swa_pfx_slots_.size());
    }
    const int32_t* cidx_ptr = (kv_fp8_ || swa_ring_pool_)
        ? (bulk_pf_contig_idx_.empty() ? reinterpret_cast<const int32_t*>(1) : bulk_pf_contig_idx_.data())
        : nullptr;
    const int32_t* swa_sl_ptr = bulk_swa_slots_host_.empty() ? nullptr : bulk_swa_slots_host_.data();
    const int32_t* swa_of_ptr = bulk_swa_slots_host_.empty() ? nullptr : bulk_swa_offs_;
    const int32_t* pfx_sl_ptr = bulk_pf_pfx_slots_.empty() ? nullptr : bulk_pf_pfx_slots_.data();
    const int32_t* pfx_ds_ptr = bulk_pf_pfx_dst_.empty() ? nullptr : bulk_pf_pfx_dst_.data();
    const int32_t* spfx_sl_ptr = bulk_pf_swa_pfx_slots_.empty() ? nullptr : bulk_pf_swa_pfx_slots_.data();
    const int32_t* spfx_ds_ptr = bulk_pf_swa_pfx_dst_.empty() ? nullptr : bulk_pf_swa_pfx_dst_.data();
    const int pfx_cnt_arg = (kv_fp8_ || swa_ring_pool_) ? bulk_pf_prefix_count_ : 0;
    const int spfx_cnt_arg = (kv_fp8_ || swa_ring_pool_) ? bulk_pf_swa_prefix_count_ : 0;

    if (is_phase_split && lid_start < NUM_LAYERS) {
        if (!bulk_phase_a_pending_ || bulk_phase_a_lid_ != lid_start) {
            // Turn 0 of chunk: launch Layer `lid_start` Phase A (QKV+RoPE+FMHA/SWA+O-proj, ZERO xGMI!)
            // asynchronously on Uniform Bulk CUs and yield IMMEDIATELY to Express Decode!
            run_prefill_2mb_overlapped(
                M, chunk_start, chunk_end, bulk_kv_slots_host_.data(), swa_sl_ptr, nullptr,
                /*bs=*/1, nullptr, nullptr, M, chunk_end, swa_of_ptr, cidx_ptr,
                pfx_sl_ptr, pfx_ds_ptr, pfx_cnt_arg, spfx_sl_ptr, spfx_ds_ptr, spfx_cnt_arg,
                /*lid_start=*/lid_start, /*lid_end=*/lid_start + 1,
                /*use_bulk_streams=*/true, /*skip_init_upload=*/resuming,
                /*lane=*/lane, /*enable_phase_gate=*/false,
                /*stop_after_phase_a=*/true, /*resume_from_phase_b=*/false);
            bulk_phase_a_pending_ = true;
            bulk_phase_a_lid_ = lid_start;
            bulk_slice_inflight_ = true;
            bulk_slice_lane_ = lane;
            StepOutput partial;
            partial.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return {false, partial};
        }
        // Phase A of Layer `lid_start` ran in parallel with Express Decode and is now complete (synced at entry).
        // Run Phase B (O-AR + Dense/V17 MoE + MoE-AR) at 100% FullChip 304-CU 2-MB speed with ZERO xGMI collision!
        run_prefill_2mb_overlapped(
            M, chunk_start, chunk_end, bulk_kv_slots_host_.data(), swa_sl_ptr, nullptr,
            /*bs=*/1, nullptr, nullptr, M, chunk_end, swa_of_ptr, cidx_ptr,
            pfx_sl_ptr, pfx_ds_ptr, pfx_cnt_arg, spfx_sl_ptr, spfx_ds_ptr, spfx_cnt_arg,
            /*lid_start=*/lid_start, /*lid_end=*/lid_start + 1,
            /*use_bulk_streams=*/true, /*skip_init_upload=*/true,
            /*lane=*/ExecutionLane::FullChip, /*enable_phase_gate=*/false,
            /*stop_after_phase_a=*/false, /*resume_from_phase_b=*/true);
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventSynchronize(gpus_[r].ev_bulk_slice_done);
        }
        bulk_phase_a_pending_ = false;
        bulk_phase_a_lid_ = -1;
        bulk_slice_inflight_ = false;
        const int next_lid = lid_start + 1;
        req.prefill_layer_cursor = next_lid;
        if (next_lid < NUM_LAYERS) {
            // Immediately fire Layer `next_lid` Phase A asynchronously on Uniform Bulk CUs so next Decode overlaps it!
            run_prefill_2mb_overlapped(
                M, chunk_start, chunk_end, bulk_kv_slots_host_.data(), swa_sl_ptr, nullptr,
                /*bs=*/1, nullptr, nullptr, M, chunk_end, swa_of_ptr, cidx_ptr,
                pfx_sl_ptr, pfx_ds_ptr, pfx_cnt_arg, spfx_sl_ptr, spfx_ds_ptr, spfx_cnt_arg,
                /*lid_start=*/next_lid, /*lid_end=*/next_lid + 1,
                /*use_bulk_streams=*/true, /*skip_init_upload=*/true,
                /*lane=*/lane, /*enable_phase_gate=*/false,
                /*stop_after_phase_a=*/true, /*resume_from_phase_b=*/false);
            bulk_phase_a_pending_ = true;
            bulk_phase_a_lid_ = next_lid;
            bulk_slice_inflight_ = true;
            bulk_slice_lane_ = lane;
            StepOutput partial;
            partial.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return {false, partial};
        }
        if (has_dflash_ && M >= 1024) {
            StepOutput partial;
            partial.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return {false, partial};
        }
    } else {
        const bool resume_b = (bulk_phase_a_pending_ && bulk_phase_a_lid_ == lid_start);
        bulk_phase_a_pending_ = false;
        bulk_phase_a_lid_ = -1;
        const bool split_dflash_tail =
            (lid_start < NUM_LAYERS && is_chunk_done && max_layers < NUM_LAYERS && has_dflash_ && M >= 1024);
        if (lid_start < NUM_LAYERS) {
            run_prefill_2mb_overlapped(
                M, chunk_start, chunk_end, bulk_kv_slots_host_.data(), swa_sl_ptr,
                (h2d_handle.consumer_id >= 0) ? &h2d_handle : nullptr,
                /*bs=*/1, nullptr, nullptr, M, chunk_end, swa_of_ptr, cidx_ptr,
                pfx_sl_ptr, pfx_ds_ptr, pfx_cnt_arg, spfx_sl_ptr, spfx_ds_ptr, spfx_cnt_arg,
                /*lid_start=*/lid_start, /*lid_end=*/lid_end,
                /*use_bulk_streams=*/use_bulk_st, /*skip_init_upload=*/resuming,
                /*lane=*/lane, /*enable_phase_gate=*/enable_phase_gate,
                /*stop_after_phase_a=*/false, /*resume_from_phase_b=*/resume_b);
        }

        if (!is_chunk_done || split_dflash_tail) {
            req.prefill_layer_cursor = lid_end;  // == NUM_LAYERS when yielding right before DFlash ctx KV tail!
            if (is_spatial_bulk || (cfg_.mode2_concurrent_streams && use_bulk_st)) {
                bulk_slice_inflight_ = true;
                bulk_slice_lane_ = is_spatial_bulk ? lane : ExecutionLane::FullChip;
            } else {
                for (int r = 0; r < tp_size_; ++r) {
                    (void)hipSetDevice(r);
                    (void)hipEventSynchronize(gpus_[r].ev_bulk_slice_done);
                }
            }
            StepOutput partial;
            partial.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return {false, partial};
        }
    }

    req.prefill_layer_cursor = 0;
    bulk_active_rid_.clear();
    bulk_active_M_ = 0;

    if (is_spatial_bulk) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamWaitEvent(use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r), gpus_[r].ev_bulk_slice_done, 0);
        }
    }
    if (has_dflash_) {
        if (h2d_handle.consumer_id >= 0 && kv_xfer_) kv_xfer_->sync_h2d(h2d_handle);
        materialize_dflash_ctx_kv(M, /*sync_after=*/!is_last_chunk, /*from_bulk=*/true, /*stream_sel=*/use_bulk_st ? 1 : 0);
    } else if (!is_last_chunk) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r));
        }
    }
    req.tp4_kv_valid_len = std::max(req.tp4_kv_valid_len, chunk_end);

    StepOutput out;
    out.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!is_last_chunk) return {true, out};

    int32_t tok = 0;
    const bool fast_greedy_head = (req.sampling.is_greedy() && !req.needs_slow_sampling());
    if (fast_greedy_head) {
        solo_res_synced_ = false;
        // 72us exact BF16 MFMA TP argmax head (eliminates ~5ms host logits D2H + rocBLAS!)
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r);
            auto& g = gpus_[r];
            gpu::rmsnorm_bf16(g.pf_res0 + static_cast<size_t>(M - 1) * H_DIM, g.final_norm, g.pf_norm0, 1, H_DIM, EPS, st);
            DraftHeadParams vhp{};
            for (int p = 0; p < tp_size_; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
            vhp.hidden = g.pf_norm0; vhp.select_index = nullptr;
            vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
            vhp.part = g.vdh_part; vhp.topk_index = g.batch_df_next; vhp.ctl = g.vdh_ctl;
            vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
            vhp.rank = r; vhp.tp = tp_size_; vhp.bs = 1; vhp.topk = 1;
            if (aql_->launch_draft_head(vhp, st) != 0) throw std::runtime_error("launch_draft_head (prefill_chunk) failed");
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(use_bulk_st ? aql_->bulk_stream(r) : aql_->stream(r));
        }
        int64_t pred64 = 0;
        (void)hipSetDevice(0);
        (void)hipMemcpy(&pred64, gpus_[0].batch_df_next, sizeof(int64_t), hipMemcpyDeviceToHost);
        tok = static_cast<int32_t>(pred64);
    } else {
        std::vector<GpuRowSampleJob> jobs(1);
        jobs[0].req = &req;
        jobs[0].block_size = 1;
        jobs[0].row_start = 0;
        jobs[0].generated_base = 0;
        int32_t row_idx = M - 1;
        std::vector<std::vector<int32_t>> acc;
        std::vector<std::vector<TokenLogprobInfo>> lps;
        sample_rows_gpu_zero_d2h(
            jobs, 1, /*compute_lm_head=*/true, /*from_bulk=*/true, /*stream_sel=*/use_bulk_st ? 1 : 0,
            /*dp_local_rank=*/-1, acc, lps, &row_idx);
        tok = acc[0][0];
        out.token_logprobs = std::move(lps[0]);
    }
    out.next_token_ids = {tok};
    out.accepted_count = 1;
    const int init_blk = select_adaptive_block_size(1, cfg_.adaptive_spec, cfg_.spec_block_size, 0.0, req.sampling.is_greedy(), solo_m16_mode_);
    const int init_need = (init_blk > 8) ? 16 : init_blk;
    if (has_dflash_ && static_cast<int>(req.kv_slot_ids.size()) >= chunk_end + init_need) {
        std::vector<GenerationRequest*> one_req = {&req};
        std::vector<int32_t> one_bonus = {tok};
        std::vector<int> one_pref = {chunk_end};
        std::vector<std::vector<int32_t>> drafts;
        if (init_blk == 16 && solo_m16_mode_ != "direct16") {
            run_dflash_draft_chained16_batch(one_req, one_bonus, one_pref, drafts);
        } else {
            run_dflash_draft_batch(one_req, one_bonus, one_pref, init_blk, drafts);
        }
        if (!drafts.empty() && !drafts[0].empty()) {
            out.draft_next_tokens = std::move(drafts[0]);
        }
    }
    return {true, out};
}
namespace { int pick_graph_bucket(int B); }

std::unordered_map<std::string, StepOutput> MiMoV2ModelPackage::prefill_batch(
    const std::vector<GenerationRequest*>& reqs) {
    std::unordered_map<std::string, StepOutput> out;
    const int B = static_cast<int>(reqs.size());
    if (B == 0) return out;
    solo_res_synced_ = false;
    if (B == 1) {
        auto* r = reqs[0];
        out.emplace(r->request_id, prefill_chunk(*r, r->prefill_cursor, r->prompt_len(), true, false));
        return out;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int64_t> h_tids, h_pos, h_loc, h_swa_loc;
    std::vector<int32_t> h_kv_slots, pf_contig_idx;
    std::vector<int32_t> pf_pfx_slots, pf_pfx_dst, pf_swa_pfx_slots, pf_swa_pfx_dst;
    std::vector<int32_t> h_q_offs(B + 1, 0), h_kv_offs(B + 1, 0);
    std::vector<int> last_row_idx(B, 0);
    int max_q = 0, max_kv = 0;
    for (int b = 0; b < B; ++b) {
        auto* r = reqs[b];
        int c0 = r->prefill_cursor;
        int c1 = r->prompt_len();
        int m = c1 - c0;
        max_q = std::max(max_q, m);
        max_kv = std::max(max_kv, c1);
        const int kv_base_row = static_cast<int>(h_kv_slots.size());
        const bool use_swa_ring = (swa_ring_pool_ && r->swa_ring_slot >= 0);
        const int64_t rb = use_swa_ring ? (1LL + static_cast<int64_t>(r->swa_ring_slot) * swa_ring_stride_) : 0;
        const int swa_persist_from = use_swa_ring ? std::max(c0, c1 - swa_ring_stride_) : c0;
        for (int p = 0; p < c0; ++p) {
            pf_pfx_slots.push_back(r->kv_slot_ids[p]);
            pf_pfx_dst.push_back(kv_base_row + p);
        }
        if (c0 > 0) {
            int swa_pfx_beg = std::max(0, c0 - sliding_window_);
            for (int p = swa_pfx_beg; p < c0; ++p) {
                pf_swa_pfx_slots.push_back(use_swa_ring ? static_cast<int32_t>(rb + (p % swa_ring_stride_)) : r->kv_slot_ids[p]);
                pf_swa_pfx_dst.push_back(kv_base_row + p);
            }
        }
        for (int i = 0; i < m; ++i) {
            int pos = c0 + i;
            h_tids.push_back(r->prompt_token_ids[pos]);
            h_pos.push_back(pos);
            h_loc.push_back(r->kv_slot_ids[pos]);
            h_swa_loc.push_back(use_swa_ring ? ((pos >= swa_persist_from) ? (rb + (pos % swa_ring_stride_)) : -1) : r->kv_slot_ids[pos]);
            pf_contig_idx.push_back(kv_base_row + pos);
        }
        h_kv_slots.insert(h_kv_slots.end(), r->kv_slot_ids.begin(), r->kv_slot_ids.begin() + c1);
        h_q_offs[b + 1] = static_cast<int32_t>(h_tids.size());
        h_kv_offs[b + 1] = static_cast<int32_t>(h_kv_slots.size());
        last_row_idx[b] = h_q_offs[b + 1] - 1;
    }
    const int M = static_cast<int>(h_tids.size());
    if (M <= 0 || M > MAX_PREFILL_CHUNK || static_cast<int>(h_kv_slots.size()) > max_pos_) {
        for (auto* r : reqs) out.emplace(r->request_id, prefill_chunk(*r, r->prefill_cursor, r->prompt_len(), true, false));
        return out;
    }
    sync_bulk_slice();
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.bulk_tok_ids, h_tids.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.bulk_pos, h_pos.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.bulk_loc, h_loc.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.bulk_swa_loc, h_swa_loc.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
        gpu::embed_lookup_bf16(g.bulk_tok_ids, g.embed_w, g.pf_res0, M, H_DIM, st);
    }

    run_prefill_2mb_overlapped(
        M, 0, static_cast<int>(h_kv_slots.size()),
        h_kv_slots.data(), nullptr, nullptr, B,
        h_q_offs.data(), h_kv_offs.data(), max_q, max_kv, nullptr,
        pf_contig_idx.data(),
        pf_pfx_slots.empty() ? nullptr : pf_pfx_slots.data(),
        pf_pfx_dst.empty() ? nullptr : pf_pfx_dst.data(),
        static_cast<int>(pf_pfx_slots.size()),
        pf_swa_pfx_slots.empty() ? nullptr : pf_swa_pfx_slots.data(),
        pf_swa_pfx_dst.empty() ? nullptr : pf_swa_pfx_dst.data(),
        static_cast<int>(pf_swa_pfx_slots.size()),
        0, NUM_LAYERS, /*use_bulk_streams=*/false, /*skip_init_upload=*/false);
    if (has_dflash_) {
        materialize_dflash_ctx_kv(M, /*sync_after=*/false, /*from_bulk=*/true, /*stream_sel=*/0);
    }

    bool all_greedy = true;
    for (auto* r : reqs) {
        if (!r->sampling.is_greedy() || r->needs_slow_sampling()) {
            all_greedy = false; break;
        }
    }
    std::vector<int32_t> first_toks(B, 0);
    std::vector<std::vector<TokenLogprobInfo>> first_lps(B);
    std::vector<int> new_prefs(B, 0);
    if (all_greedy && B <= 64) {
        std::vector<int32_t> h_sel(B);
        for (int b = 0; b < B; ++b) h_sel[b] = last_row_idx[b];
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            (void)hipMemcpyAsync(g.batch_df_sel_idx, h_sel.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, st);
            gpu::rmsnorm_bf16(g.pf_res0, g.final_norm, g.norm_buf, M, H_DIM, EPS, st);
            DraftHeadParams vhp{};
            for (int p = 0; p < tp_size_; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
            vhp.hidden = g.norm_buf; vhp.select_index = g.batch_df_sel_idx;
            vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
            vhp.part = g.vdh_part; vhp.topk_index = g.batch_df_next; vhp.ctl = g.vdh_ctl;
            vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
            vhp.rank = r; vhp.tp = tp_size_; vhp.bs = B; vhp.topk = 1;
            if (aql_->launch_draft_head(vhp, st) != 0) throw std::runtime_error("launch_draft_head (prefill_batch) failed");
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        std::vector<int64_t> h_preds(B, 0);
        (void)hipSetDevice(0);
        (void)hipMemcpy(h_preds.data(), gpus_[0].batch_df_next, B * sizeof(int64_t), hipMemcpyDeviceToHost);
        for (int b = 0; b < B; ++b) {
            first_toks[b] = static_cast<int32_t>(h_preds[b]);
            new_prefs[b] = reqs[b]->prompt_len();
        }
    } else if (all_greedy && dp4_ep4_ready_ && B <= DP4_MAX_LOCAL_M) {
        // Fast batched greedy LM-head for B=65..256 on GPU 0 (1 batched GEMM + GPU argmax, <2ms vs 500ms serial!)
        (void)hipSetDevice(0);
        hipStream_t st = aql_->stream(0);
        auto& g0 = gpus_[0];
        for (int b = 0; b < B; ++b) {
            (void)hipMemcpyAsync(g0.dp_o_out + static_cast<size_t>(b) * H_DIM,
                                 g0.pf_res0 + static_cast<size_t>(last_row_idx[b]) * H_DIM,
                                 H_DIM * sizeof(uint16_t), hipMemcpyDeviceToDevice, st);
        }
        const int B_lm_pad = (B <= 128) ? 128 : ((B <= 256) ? 256 : ((B <= 384) ? 384 : 512));
        gpu::rmsnorm_bf16(g0.dp_o_out, g0.final_norm, g0.norm_buf, B, H_DIM, EPS, st);
        if (aql_->gemm_bf16_nt(0, B_lm_pad, vocab_size_, H_DIM, g0.norm_buf, g0.dp_lm_bf16, g0.dp_lm_logits_bf16, st) != 0)
            gpu::gemm_bf16_nt(aql_->blas(0), B_lm_pad, vocab_size_, H_DIM, g0.norm_buf, g0.dp_lm_bf16, g0.dp_lm_logits_bf16);
        gpu::shard_argmax_bf16(g0.dp_lm_logits_bf16, 0, vocab_size_, B, g0.argmax_vals, g0.argmax_ids, st);
        (void)hipMemcpyAsync(first_toks.data(), g0.argmax_ids, B * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void)hipStreamSynchronize(st);
        for (int b = 0; b < B; ++b) new_prefs[b] = reqs[b]->prompt_len();
    } else {
        // Batched 1-GEMM zero-D2H GPU sampling across all B prompts (chunks of <=512 so lt_bitmasks fits!)
        for (int b0 = 0; b0 < B; b0 += 512) {
            const int b1 = std::min(B, b0 + 512);
            const int bn = b1 - b0;
            std::vector<GpuRowSampleJob> jobs(static_cast<size_t>(bn));
            std::vector<int32_t> h_idx(static_cast<size_t>(bn));
            for (int i = 0; i < bn; ++i) {
                jobs[i].req = reqs[b0 + i];
                jobs[i].block_size = 1;
                jobs[i].row_start = i;
                jobs[i].generated_base = 0;
                h_idx[i] = last_row_idx[b0 + i];
            }
            std::vector<std::vector<int32_t>> acc;
            std::vector<std::vector<TokenLogprobInfo>> lps;
            sample_rows_gpu_zero_d2h(
                jobs, bn, /*compute_lm_head=*/true, /*from_bulk=*/true, /*stream_sel=*/0,
                /*dp_local_rank=*/-1, acc, lps, h_idx.data());
            for (int i = 0; i < bn; ++i) {
                first_toks[b0 + i] = acc[i][0];
                first_lps[b0 + i] = std::move(lps[i]);
                new_prefs[b0 + i] = reqs[b0 + i]->prompt_len();
            }
        }
    }
    std::vector<std::vector<int32_t>> drafts;
    for (int b = 0; b < B; ++b) {
        reqs[b]->tp4_kv_valid_len = std::max(reqs[b]->tp4_kv_valid_len, reqs[b]->prompt_len());
    }
    const int init_batch_blk = choose_batch_block_size(reqs);
    if (has_dflash_) {
        if (init_batch_blk == 16 && solo_m16_mode_ != "direct16" && B <= 2) {
            run_dflash_draft_chained16_batch(reqs, first_toks, new_prefs, drafts);
        } else if (dp4_ep4_ready_ && B >= cfg_.dp4_ep4_min_bs && B <= tp_size_ * DP4_MAX_LOCAL_B) {
            // Draft the batch across DP ranks and warm their local KV caches.
            std::array<std::vector<GenerationRequest*>, kMaxGpus> rank_reqs;
            std::array<std::vector<int32_t>, kMaxGpus> rank_bonus;
            std::array<std::vector<int>, kMaxGpus> rank_prefs;
            std::array<std::vector<int>, kMaxGpus> rank_orig_idx;
            bool all_have_room = true;
            for (int b = 0; b < B; ++b) {
                if (static_cast<int>(reqs[b]->kv_slot_ids.size()) < new_prefs[b] + 8) { all_have_room = false; break; }
                int rr = (reqs[b]->dp_rank >= 0 && reqs[b]->dp_rank < tp_size_ &&
                          static_cast<int>(rank_reqs[reqs[b]->dp_rank].size()) < DP4_MAX_LOCAL_B)
                             ? reqs[b]->dp_rank
                             : (b % tp_size_);
                while (static_cast<int>(rank_reqs[rr].size()) >= DP4_MAX_LOCAL_B) {
                    rr = (rr + 1) % tp_size_;
                }
                reqs[b]->dp_rank = rr;
                rank_reqs[rr].push_back(reqs[b]);
                rank_bonus[rr].push_back(first_toks[b]);
                rank_prefs[rr].push_back(new_prefs[b]);
                rank_orig_idx[rr].push_back(b);
            }
            if (all_have_room) {
                ensure_kv_on_dp4(reqs);
                int max_lb = 1;
                for (int r = 0; r < tp_size_; ++r) max_lb = std::max(max_lb, static_cast<int>(rank_reqs[r].size()));
                const int B_lp = pick_graph_bucket(max_lb);
                std::array<std::vector<std::vector<int32_t>>, kMaxGpus> rank_drafts;
                run_dp4_dflash_draft_batch(rank_reqs, rank_bonus, rank_prefs, B_lp, rank_drafts);
                drafts.resize(B);
                for (int r = 0; r < tp_size_; ++r) {
                    for (size_t i = 0; i < rank_orig_idx[r].size(); ++i) {
                        drafts[rank_orig_idx[r][i]] = std::move(rank_drafts[r][i]);
                    }
                }
            } else {
                for (int b0 = 0; b0 < B; b0 += 64) {
                    int b1 = std::min(B, b0 + 64);
                    std::vector<GenerationRequest*> sub_reqs(reqs.begin() + b0, reqs.begin() + b1);
                    std::vector<int32_t> sub_toks(first_toks.begin() + b0, first_toks.begin() + b1);
                    std::vector<int> sub_prefs(new_prefs.begin() + b0, new_prefs.begin() + b1);
                    std::vector<std::vector<int32_t>> sub_drafts;
                    run_dflash_draft_batch(sub_reqs, sub_toks, sub_prefs, 8, sub_drafts);
                    for (auto& d : sub_drafts) drafts.push_back(std::move(d));
                }
            }
        } else {
            for (int b0 = 0; b0 < B; b0 += 64) {
                int b1 = std::min(B, b0 + 64);
                std::vector<GenerationRequest*> sub_reqs(reqs.begin() + b0, reqs.begin() + b1);
                std::vector<int32_t> sub_toks(first_toks.begin() + b0, first_toks.begin() + b1);
                std::vector<int> sub_prefs(new_prefs.begin() + b0, new_prefs.begin() + b1);
                std::vector<std::vector<int32_t>> sub_drafts;
                run_dflash_draft_batch(sub_reqs, sub_toks, sub_prefs, (B > 64) ? 8 : init_batch_blk, sub_drafts);
                for (auto& d : sub_drafts) drafts.push_back(std::move(d));
            }
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (int b = 0; b < B; ++b) {
        StepOutput so;
        so.next_token_ids = {first_toks[b]};
        so.token_logprobs = std::move(first_lps[b]);
        so.accepted_count = 1;
        so.step_ms = ms;
        if (b < static_cast<int>(drafts.size()) && !drafts[b].empty()) {
            so.draft_next_tokens = std::move(drafts[b]);
        }
        out.emplace(reqs[b]->request_id, std::move(so));
    }
    return out;
}

int MiMoV2ModelPackage::choose_batch_block_size(const std::vector<GenerationRequest*>& reqs) const {
    const int B = static_cast<int>(reqs.size());
    double ema = batch_accept_ema_;
    double req_ema_sum = 0.0;
    int req_ema_cnt = 0;
    for (auto* r : reqs) {
        if (r->accept_ema > 0.1) {
            req_ema_sum += r->accept_ema;
            ++req_ema_cnt;
        }
    }
    if (req_ema_cnt > 0) ema = req_ema_sum / static_cast<double>(req_ema_cnt);
    return select_adaptive_block_size(B, cfg_.adaptive_spec, cfg_.spec_block_size, ema, false, solo_m16_mode_);
}

void MiMoV2ModelPackage::capture_or_launch_verify_graph(int B, int block_size, int head_mode) {
    const int M = B * block_size;
    const int key = (B * 32 + block_size) * 4 + head_mode;
    auto& slot = verify_graphs_[key];
    auto emit_body = [&](int r_only) {
        const int r0 = (r_only >= 0) ? r_only : 0;
        const int r1 = (r_only >= 0) ? (r_only + 1) : tp_size_;
        const int ns = M * TOPK;
        const int m_blk = (M <= 512) ? 16 : 64;
        const int max_t = std::min(ns, NUM_EXPERTS + ns / m_blk + 1);
        for (int r = r0; r < r1; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, M, H_DIM, st);

                bool pend_dense = false, pend_moe = false, pend_moe_down = false, pend_moe_f16 = false;
                const bool use_persistent_b = (M <= 16);
                static const int env_fp8_min = []() {
                    const char* s = std::getenv("LAMINAR_FP8_HI_MIN");
                    return s ? std::atoi(s) : 32;
                }();
                // The persistent layer leaves per-expert down outputs for fused Moear QKV (M <= 16).
                const bool use_fp8_hi = (!use_persistent_b && M >= env_fp8_min);
                const int pf_ar_wgs = (M <= 128) ? 32 : 64;
                for (int lid = 0; lid < NUM_LAYERS; ++lid) {
                    const bool is_dense = (lid == 0);
                    const bool is_swa = (hybrid_pattern_[lid] == 1);
                    const int nkv = is_swa ? nkv_swa_tp_ : nkv_full_tp_;
                    const bool has_pending_ar = (pend_dense || pend_moe || pend_moe_down || pend_moe_f16);
                    const int prev_aux_slot = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;
                    const auto& lw = g.layers[lid];
                    void* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
                    void* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

                    const bool fuse_swa = (use_persistent_b && is_swa);
                    if (use_fp8_hi) {
                        if (has_pending_ar) {
                            PrefillArParams pf{};
                            for (int q = 0; q < tp_size_; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
                            pf.x = pend_dense ? g.dense_out
                                              : (pend_moe_f16 ? reinterpret_cast<const uint16_t*>(g.moe_v17_acc_f32) : g.moe_out_buf);
                            pf.out = nullptr; pf.resid = g.resid_a; pf.out_resid = g.resid_b; pf.gamma = lw.in_norm;
                            pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = tp_size_; pf.numel = M * H_DIM;
                            pf.mode = 2; pf.grid_wgs = pf_ar_wgs; pf.hidden = H_DIM; pf.eps = EPS;
                            pf.fused_op = 3; pf.in_is_f16_x4 = pend_moe_f16 ? 1 : 0;
                            pf.out_fp8 = g.pf_x_fp8; pf.out_fp8_s = g.pf_x_fp8_s;
                            if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("graph fp8_hi moear failed");
                        } else {
                            (void)hipMemcpyAsync(g.resid_b, g.resid_a, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
                            gpu::rmsnorm_to_fp8_fnuz(g.resid_b, lw.in_norm, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, EPS, st);
                        }
                        if (prev_aux_slot >= 0) ops::capture_aux_slot(g.resid_b, g.aux_cat, prev_aux_slot, M, H_DIM, st);
                        if (aql_->gemm_fp8_scaled_nt(r, M, lw.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                     lw.wq_fp8, lw.wq_fp8_s, g.pf_qkv, st) != 0) {
                            throw std::runtime_error("graph fp8_hi qkv failed");
                        }
                        if (aql_->launch_rope_kv_ex(
                                g.pf_qkv, g.dyn_pos, is_swa ? g.cs_swa : g.cs_full,
                                (is_swa && swa_ring_pool_) ? g.dyn_swa_loc : g.dyn_loc,
                                g.q_buf, kc, vc, nullptr, nullptr, nullptr, M, nq_tp_, nkv, 64,
                                static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                                v_scale_, 1, kv_fp8_ ? 1 : 0, 1.0f, 1.0f, st) != 0) {
                            throw std::runtime_error("graph fp8_hi rope_kv failed");
                        }
                    } else {
                        MoearQkvParams mq{};
                        for (int p = 0; p < tp_size_; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
                        if (has_pending_ar) {
                            mq.x_partial = pend_dense ? static_cast<const void*>(g.dense_out)
                                                      : (pend_moe_down ? static_cast<const void*>(g.moe_down_buf)
                                                                       : static_cast<const void*>(g.moe_out_buf));
                            mq.moe_ids = pend_moe_down ? static_cast<const void*>(g.moe_ids) : nullptr;
                            mq.skip_ar = 0;
                        } else {
                            mq.skip_ar = 1;
                        }
                        mq.resid = g.resid_a; mq.gamma = lw.in_norm; mq.res_out = g.resid_b;
                        mq.q_act = g.mq_q_act; mq.s_act = g.mq_s_act; mq.ss_buf = g.mq_ss_buf; mq.ch_ready = g.mq_ch_ready;
                        mq.wq_pack = lw.wq_p; mq.sq = lw.sq; mq.positions = g.dyn_pos;
                        mq.cos_sin_cache = is_swa ? g.cs_swa : g.cs_full;
                        mq.locations = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc : g.dyn_loc;
                        mq.q_out = g.q_buf; mq.k_cache = kc; mq.v_cache = vc; mq.ctl = g.mq_ctl;
                        mq.k_stride0 = nkv * HEAD_DIM; mq.v_stride0 = nkv * V_HEAD_DIM;
                        mq.rank = r; mq.tp = tp_size_; mq.M = M; mq.num_q_heads = nq_tp_; mq.num_kv_heads = nkv;
                        mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
                        mq.swa_mode = kv_fp8_ ? 2 : 0;
                        if (fuse_swa) {
                            mq.swa_out = g.attn_out; mq.swa_qo_indptr = g.dyn_q_offsets;
                            mq.swa_kv_indptr = g.dyn_swa_offsets; mq.swa_kv_indices = g.dyn_swa_slots;
                            mq.swa_sinks = lw.sink; mq.swa_bs = B; mq.swa_max_q_len = block_size;
                            mq.swa_window = sliding_window_; mq.swa_sink_bf16 = 1;
                            mq.swa_append_extend_kv = 0; mq.swa_sm_scale = SM_SCALE_TARGET;
                            mq.swa_mode = 1 | (kv_fp8_ ? 2 : 0);
                        }
                        if (aql_->launch_moear_qkv(mq, st) != 0) throw std::runtime_error("graph moear_qkv failed");
                        if (prev_aux_slot >= 0) ops::capture_aux_slot(g.resid_b, g.aux_cat, prev_aux_slot, M, H_DIM, st);
                    }

                    if (!fuse_swa) {
                        VerifyAttnParams va{};
                        va.q = g.q_buf; va.k_cache = kc; va.v_cache = vc;
                        va.qo_indptr = g.dyn_q_offsets;
                        va.kv_indptr = is_swa ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                        va.kv_indices = is_swa ? g.dyn_swa_slots : g.dyn_kv_slots;
                        va.cache_loc = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc_i32 : g.dyn_loc_i32;
                        va.sinks = is_swa ? lw.sink : nullptr;
                        va.out = g.attn_out;
                        va.part_o = g.va_part_o; va.part_ml = g.va_part_ml;
                        va.k_stride0 = nkv * HEAD_DIM; va.v_stride0 = nkv * V_HEAD_DIM;
                        va.bs = B; va.max_q_len = block_size; va.nq = nq_tp_; va.nkv = nkv;
                        va.sliding_window = is_swa ? sliding_window_ : -1;
                        va.num_splits = is_swa ? 1 : (block_size > 8 ? 68 : (B <= 4 ? 152 : 304));
                        va.sink_bf16 = 1; va.append_extend_kv = 0; va.d_qk = HEAD_DIM; va.is_causal = 1;
                        va.sm_scale = SM_SCALE_TARGET; va.kv_fp8 = kv_fp8_ ? 1 : 0; va.k_scale_val = 1.0f; va.v_scale_val = 1.0f;
                        va.done_cnt = (B <= 4 && block_size <= 8) ? g.va_done_cnt : nullptr;
                        if (aql_->launch_verify_attn(va, st) != 0) throw std::runtime_error("graph verify_attn failed");
                    }

                    if (!is_dense && use_persistent_b) {
                        PersistentLayerParams pl{};
                        for (int p = 0; p < tp_size_; ++p) pl.ipc[p] = xo_ipc_ptrs_[p];
                        pl.attn_out = g.attn_out; pl.wo_pack = lw.wo_p; pl.wo_scale = lw.wo_s;
                        pl.resid = g.resid_b; pl.gamma = lw.post_norm; pl.res_out = g.resid_a; pl.norm_out = g.norm_buf;
                        pl.ss_buf = g.xo_ss_buf; pl.ss_tag = g.xo_ss_tag; pl.ctl = g.xo_ctl;
                        pl.router_part = g.xo_router_part; pl.router_flags = g.xo_router_flags;
                        pl.router_w = lw.router_w_p; pl.router_bias = lw.router_b;
                        pl.ids = g.moe_ids; pl.tw = g.moe_tw;
                        pl.xq_eo = g.moe_xq_v14; pl.xs_eo = g.moe_xs_v14;
                        pl.w13_p = lw.w13_v14; pl.w2_p = lw.w2_v14;
                        pl.inter_q = g.moe_inter_q_v14; pl.inter_s = g.moe_inter_s_v14;
                        pl.down = g.moe_down_buf; pl.grp_exp = g.moe_grp_exp; pl.grp_cnt = g.moe_grp_cnt;
                        pl.grp_slots = g.moe_grp_slots; pl.num_grps = g.moe_num_grps; pl.pflags = g.pflags;
                        pl.rank = r; pl.tp = tp_size_; pl.M = M; pl.eps = EPS; pl.router_packed = 1;
                        if (aql_->launch_persistent_layer(pl, st) != 0) throw std::runtime_error("graph persistent_layer failed");
                        pend_dense = false; pend_moe = false; pend_moe_down = true;
                    } else {
                        bool moe_xq_ready = false;
                        bool dense_fp8_ready = false;
                        if (use_fp8_hi) {
                                gpu::quant_per_token_fp8_fnuz(g.attn_out, g.pf_x_fp8, g.pf_x_fp8_s, M, o_proj_k_tp_, st);
                                if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, o_proj_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                             lw.wo_fp8, lw.wo_fp8_s, g.pf_o_tmp, st) != 0) {
                                    throw std::runtime_error("graph fp8_hi o_proj failed");
                                }
                                PrefillArParams pf{};
                                for (int q = 0; q < tp_size_; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
                                pf.x = g.pf_o_tmp; pf.out = g.norm_buf; pf.resid = g.resid_b; pf.out_resid = g.resid_a;
                                pf.gamma = lw.post_norm; pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = tp_size_; pf.numel = M * H_DIM;
                                pf.mode = 2; pf.grid_wgs = pf_ar_wgs; pf.hidden = H_DIM; pf.eps = EPS;
                                if (is_dense && M > 144) {
                                    pf.fused_op = 3; pf.out_fp8 = g.pf_x_fp8; pf.out_fp8_s = g.pf_x_fp8_s;
                                    dense_fp8_ready = true;
                                } else if (!is_dense) {
                                    pf.fused_op = 4; pf.out_fp8 = g.moe_xq_v17; pf.out_fp8_s = g.moe_xs_v17;
                                    moe_xq_ready = true;
                                } else {
                                    pf.fused_op = 2;
                                }
                                if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("graph fp8_hi o_ar failed");
                        } else {
                            XgpuOParams xo{};
                            for (int p = 0; p < tp_size_; ++p) xo.ipc[p] = xo_ipc_ptrs_[p];
                            xo.attn_out = g.attn_out; xo.w_pack = lw.wo_p; xo.w_scale = lw.wo_s;
                            xo.resid = g.resid_b; xo.gamma = lw.post_norm; xo.res_out = g.resid_a; xo.norm_out = g.norm_buf;
                            xo.ss_buf = g.xo_ss_buf; xo.ss_tag = g.xo_ss_tag; xo.ctl = g.xo_ctl;
                            xo.rank = r; xo.tp = tp_size_; xo.M = M; xo.eps = EPS;
                            if (aql_->launch_xgpu_o(xo, st) != 0) throw std::runtime_error("graph xgpu_o failed");
                        }

                        if (is_dense) {
                            if (M <= 144) {
                                DenseMlpParams dm{g.norm_buf, lw.w13_p, lw.s13, lw.w2_p, lw.s2,
                                                      g.dm_xq, g.dm_xs, g.dm_inter, g.dm_aq, g.dm_as, g.dense_out, M};
                                if (aql_->launch_dense_mlp(dm, st) != 0) throw std::runtime_error("graph dense_mlp failed");
                            } else {
                                if (!dense_fp8_ready) {
                                    gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, st);
                                }
                                if (aql_->gemm_fp8_scaled_nt(r, M, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                             lw.gu_fp8, lw.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
                                    throw std::runtime_error("gemm_fp8_scaled_nt (graph dense gu) failed");
                                }
                                gpu::silu_mul_to_fp8_fnuz(g.dense_gu_tmp, g.pf_x_fp8, g.pf_x_fp8_s, M, dense_inter_tp_, st);
                                if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                             lw.dn_fp8, lw.dn_fp8_s, g.dense_out, st) != 0) {
                                    throw std::runtime_error("gemm_fp8_scaled_nt (graph dense dn) failed");
                                }
                            }
                            pend_dense = true; pend_moe = false; pend_moe_down = false;
                        } else {
                            V17MoeParams v17{};
                            v17.x = g.norm_buf; v17.router_w = lw.router_w; v17.router_bias = lw.router_b;
                            v17.ids = g.moe_ids; v17.tw = g.moe_tw; v17.router_part = g.moe_router_part;
                            v17.xq_eo = g.moe_xq_v17; v17.xs_eo = g.moe_xs_v17;
                            v17.w13_p = lw.w13_v14; v17.w2_p = lw.w2_v14;
                            v17.inter_q = g.moe_inter_q_v17; v17.inter_s = g.moe_inter_s_v17;
                            v17.down = g.moe_down_buf; v17.out = g.moe_out_buf;
                            v17.sorted_slots = g.moe_v17_sorted_slots; v17.tile_exp = g.moe_v17_tile_exp;
                            v17.tile_beg = g.moe_v17_tile_beg; v17.tile_cnt = g.moe_v17_tile_cnt;
                            v17.exp_cnt = g.moe_v17_exp_cnt; v17.exp_off = g.moe_v17_exp_off; v17.num_tiles = g.moe_v17_num_tiles;
                            v17.M = M; v17.with_router = 1; v17.v16_pair = 1; v17.max_tiles = max_t;
                            v17.ep_start = 0; v17.ep_end = NUM_EXPERTS;
                            const bool use_f16_direct = (use_fp8_hi && M >= 128);
                            v17.atomic_mode = use_f16_direct ? 4 : ((M >= 128) ? 3 : 0);
                            v17.acc_f32 = g.moe_v17_acc_f32;
                            v17.skip_quant_x = moe_xq_ready ? 1 : 0;
                            if (aql_->launch_moe_v17(v17, st) != 0) throw std::runtime_error("graph moe_v17 failed");
                            pend_dense = false; pend_moe = !use_f16_direct; pend_moe_down = false; pend_moe_f16 = use_f16_direct;
                        }
                    }
                }
                if (pend_moe_down) {
                    gpu::moe_topk8_reduce_bf16(g.moe_down_buf, g.moe_ids, g.moe_out_buf, M, H_DIM, st);
                }
                const int ar_wgs = (M <= 16) ? 16 : (M <= 128 ? 32 : 64);
                PrefillArParams pf{};
                for (int q = 0; q < tp_size_; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
                pf.x = pend_moe_f16 ? reinterpret_cast<const uint16_t*>(g.moe_v17_acc_f32) : g.moe_out_buf;
                pf.out = g.resid_a; pf.resid = g.resid_a; pf.out_resid = g.resid_a;
                pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = tp_size_; pf.numel = M * H_DIM;
                pf.mode = 0; pf.grid_wgs = ar_wgs; pf.hidden = H_DIM; pf.eps = EPS;
                pf.fused_op = 1; pf.in_is_f16_x4 = pend_moe_f16 ? 1 : 0;
                if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("graph final prefill_ar failed");
                const int final_aux = aux_slot_for_layer(NUM_LAYERS - 1);
                if (final_aux >= 0) ops::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M, H_DIM, st);

            if (head_mode == 1) {
                gpu::rmsnorm_bf16(g.resid_a, g.final_norm, g.norm_buf, M, H_DIM, EPS, st);
                if (M <= 64) {
                    DraftHeadParams vhp{};
                    for (int p = 0; p < tp_size_; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
                    vhp.hidden = g.norm_buf; vhp.select_index = nullptr;
                    vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
                    vhp.part = g.vdh_part; vhp.topk_index = g.batch_df_next; vhp.ctl = g.vdh_ctl;
                    vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
                    vhp.rank = r; vhp.tp = tp_size_; vhp.bs = M; vhp.topk = 1;
                    if (aql_->launch_draft_head(vhp, st) != 0) throw std::runtime_error("graph verify draft_head failed");
                } else {
                    gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_logits_shard);
                    gpu::shard_argmax_f32(g.lm_logits_shard, r * g.shard_rows, g.shard_rows, M,
                                          g.argmax_vals, g.argmax_ids, st);
                }
            } else if (head_mode == 2) {
                gpu::rmsnorm_bf16(g.resid_a, g.final_norm, g.norm_buf, M, H_DIM, EPS, st);
                gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_logits_shard);
                gpu::shard_topk64_lse_f32(
                    g.lm_logits_shard, g.stoch_inv_t, g.stoch_draft_toks,
                    r * g.shard_rows, g.shard_rows, M,
                    g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats, st);
            }
        }
    };

    if (!slot.captured) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& l0 = g.layers[0];
            const auto& l1 = g.layers[1];
            auto warmup_fp8 = [&](int rows) {
                (void)aql_->gemm_fp8_scaled_nt(r, rows, l0.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l0.wq_fp8, l0.wq_fp8_s, g.pf_qkv, st);
                (void)aql_->gemm_fp8_scaled_nt(r, rows, l1.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l1.wq_fp8, l1.wq_fp8_s, g.pf_qkv, st);
                (void)aql_->gemm_fp8_scaled_nt(r, rows, H_DIM, o_proj_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s, l0.wo_fp8, l0.wo_fp8_s, g.pf_o_tmp, st);
                (void)aql_->gemm_fp8_scaled_nt(r, rows, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l0.gu_fp8, l0.gu_fp8_s, g.dense_gu_tmp, st);
                (void)aql_->gemm_fp8_scaled_nt(r, rows, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s, l0.dn_fp8, l0.dn_fp8_s, g.dense_out, st);
            };
            if (M >= 32) warmup_fp8(M);
            if (head_mode == 2 || (head_mode == 1 && M > 64)) {
                gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_logits_shard);
            }
            (void)hipStreamSynchronize(st);
        }
        bool ok = true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipStreamSynchronize(st);
            (void)hipStreamSynchronize(aql_->comm_stream(r));
            if (hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed) != hipSuccess) { ok = false; break; }
            emit_body(r);
            hipError_t e_end = hipStreamEndCapture(st, &slot.graph[r]);
            hipError_t e_inst = (e_end == hipSuccess && slot.graph[r])
                                    ? hipGraphInstantiate(&slot.exec[r], slot.graph[r], nullptr, nullptr, 0)
                                    : hipErrorUnknown;
            if (e_end != hipSuccess || !slot.graph[r] || e_inst != hipSuccess) {
                std::fprintf(stderr, "[laminar] verify graph capture err r=%d B=%d end=%d inst=%d\n",
                             r, B, static_cast<int>(e_end), static_cast<int>(e_inst));
                ok = false; break;
            }
        }
        if (ok) {
            slot.captured = true;
        } else {
            std::fprintf(stderr, "[laminar] WARN: verify graph capture failed for B=%d head=%d, falling back to eager\n",
                         B, head_mode);
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipGraphLaunch(slot.exec[r], aql_->stream(r));
    }
}

void MiMoV2ModelPackage::capture_or_launch_draft_graph(int B, int draft_block_size) {
    const int M_tot = B * draft_block_size;
    const int n_sel = B * (draft_block_size - 1);
    const int key = B * 32 + draft_block_size;
    auto& slot = draft_graphs_[key];
    auto emit_body = [&](int r_only) {
        const int r0 = (r_only >= 0) ? r_only : 0;
        const int r1 = (r_only >= 0) ? (r_only + 1) : tp_size_;
        for (int r = r0; r < r1; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.df_emb, M_tot, H_DIM, st);
            if (M_tot > 16) {
                gpu::rmsnorm_to_fp8_fnuz(g.df_emb, g.df_layers[0].in_norm, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, H_DIM, EPS, st);
            } else {
                gpu::rmsnorm_bf16(g.df_emb, g.df_layers[0].in_norm, g.df_h, M_tot, H_DIM, EPS, st);
            }
            for (int di = 0; di < 5; ++di) {
                const auto& dl = g.df_layers[di];
                if (M_tot <= 16) {
                    DraftQkvArgs dqkv{};
                    dqkv.x = g.df_h; dqkv.w_pack = dl.qkv_p; dqkv.q_weight = dl.q_norm; dqkv.k_weight = dl.k_norm;
                    dqkv.cos_sin_cache = g.cs_swa; dqkv.positions = g.batch_df_pos; dqkv.kv_loc = g.batch_df_loc;
                    dqkv.q_out = g.df_q; dqkv.k_cache = g.df_k[di]; dqkv.v_cache = g.df_v[di];
                    dqkv.head_buf = g.xo_qkv_head_buf; dqkv.cnt = g.xo_qkv_cnt;
                    dqkv.M = M_tot; dqkv.NHQ = nq_tp_; dqkv.NHK = nkv_df_tp_; dqkv.rotary_dim = 64; dqkv.eps = EPS;
                    dqkv.q_stride_tok = nq_tp_ * 128; dqkv.q_stride_head = 128;
                    dqkv.k_stride_tok = nkv_df_tp_ * 128; dqkv.k_stride_head = 128;
                    dqkv.v_stride_tok = nkv_df_tp_ * 128; dqkv.v_stride_head = 128;
                    dqkv.bf16_table = 1; dqkv.pos_i64 = 1; dqkv.loc_i64 = 1;
                    if (aql_->launch_draft_qkv_rope_kv(dqkv, st) != 0) throw std::runtime_error("graph draft_qkv failed");
                } else {
                    // For di==0 or M_tot>64, pf_x_fp8/pf_x_fp8_s already holds fused FP8 input norm!
                    if (di > 0 && M_tot <= 64) {
                        gpu::quant_per_token_fp8_fnuz(g.df_h, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, H_DIM, st);
                    }
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, df_qkv_n_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.qkv_fp8, dl.qkv_fp8_s, g.df_qkv_tmp, st) != 0) {
                        throw std::runtime_error("graph dflash qkv fp8 failed");
                    }
                    ops::dflash_qkv_norm_rope_kv(
                        g.df_qkv_tmp, dl.q_norm, dl.k_norm, g.cs_swa,
                        g.batch_df_pos, g.batch_df_loc, g.df_q, g.df_k[di], g.df_v[di],
                        M_tot, nq_tp_, nkv_df_tp_, EPS, 1.0f, st);
                }
                VerifyAttnParams dva{};
                dva.q = g.df_q; dva.k_cache = g.df_k[di]; dva.v_cache = g.df_v[di];
                dva.qo_indptr = g.dyn_q_offsets; dva.kv_indptr = g.dyn_kv_offsets; dva.kv_indices = g.dyn_kv_slots;
                dva.cache_loc = g.batch_df_loc_i32; dva.sinks = dl.sink; dva.out = g.df_attn;
                dva.part_o = g.va_part_o; dva.part_ml = g.va_part_ml;
                dva.k_stride0 = nkv_df_tp_ * 128; dva.v_stride0 = nkv_df_tp_ * 128;
                dva.bs = B; dva.max_q_len = draft_block_size; dva.nq = nq_tp_; dva.nkv = nkv_df_tp_; dva.sliding_window = -1;
                dva.num_splits = (draft_block_size > 8)
                                     ? 68
                                     : ((B == 1) ? 33 : (B <= 4 ? B * 17 : (B <= 8 ? B * 9 : 304)));
                dva.sink_bf16 = 1; dva.append_extend_kv = 1; dva.d_qk = 128; dva.is_causal = 0;
                dva.sm_scale = SM_SCALE_DFLASH; dva.k_scale_val = 1.0f; dva.v_scale_val = 1.0f;
                dva.done_cnt = (B <= 4 && draft_block_size <= 8) ? g.va_done_cnt : nullptr;
                if (aql_->launch_verify_attn(dva, st) != 0) throw std::runtime_error("graph dflash verify_attn failed");

                if (M_tot >= 64) {
                    gpu::quant_per_token_fp8_fnuz(g.df_attn, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, o_proj_k_tp_, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, H_DIM, o_proj_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.o_fp8, dl.o_fp8_s, g.pf_o_tmp, st) != 0) {
                        throw std::runtime_error("graph dflash o_proj fp8 failed");
                    }
                    PrefillArParams po{};
                    for (int q = 0; q < tp_size_; ++q) po.ipc[q] = pfar_ipc_ptrs_[q];
                    po.x = g.pf_o_tmp; po.resid = g.df_emb; po.out_resid = g.df_res;
                    po.gamma = dl.post_norm; po.ctl = g.pfar_ctl; po.rank = r; po.tp = tp_size_; po.numel = M_tot * H_DIM;
                    po.mode = 2; po.grid_wgs = (M_tot <= 128) ? 32 : 64; po.hidden = H_DIM; po.eps = EPS;
                    if (M_tot > 64) {
                        po.out = nullptr; po.fused_op = 3; po.out_fp8 = g.pf_x_fp8; po.out_fp8_s = g.pf_x_fp8_s;
                    } else {
                        po.out = g.df_h; po.fused_op = 2;
                    }
                    if (aql_->launch_prefill_ar(po, st) != 0) throw std::runtime_error("graph dflash o_ar failed");
                } else {
                    XgpuOParams dxo{};
                    for (int p = 0; p < tp_size_; ++p) dxo.ipc[p] = xo_ipc_ptrs_[p];
                    dxo.attn_out = g.df_attn; dxo.w_pack = dl.o_p; dxo.w_scale = dl.o_s;
                    dxo.resid = g.df_emb; dxo.gamma = dl.post_norm; dxo.res_out = g.df_res; dxo.norm_out = g.df_h;
                    dxo.ss_buf = g.xo_ss_buf; dxo.ss_tag = g.xo_ss_tag; dxo.ctl = g.xo_ctl;
                    dxo.rank = r; dxo.tp = tp_size_; dxo.M = M_tot; dxo.eps = EPS;
                    if (aql_->launch_xgpu_o(dxo, st) != 0) throw std::runtime_error("graph dflash xgpu_o failed");
                }

                const bool has_next = (di < 4);
                if (M_tot <= 64) {
                    DraftMlpFp8Params dfm{};
                    for (int p = 0; p < tp_size_; ++p) dfm.ipc[p] = xo_ipc_ptrs_[p];
                    dfm.x = g.df_h; dfm.w13_pack = dl.w13_p; dfm.s13 = dl.s13; dfm.w2_pack = dl.w2_p; dfm.s2 = dl.s2;
                    dfm.resid = g.df_res; dfm.gamma = has_next ? g.df_layers[di + 1].in_norm : nullptr;
                    dfm.res_out = g.df_emb; dfm.norm_out = has_next ? g.df_h : nullptr;
                    dfm.xq = g.dfm_xq; dfm.xs = g.dfm_xs; dfm.inter = g.dfm_inter; dfm.aq = g.dfm_aq; dfm.as_ = g.dfm_as;
                    dfm.rdy_x = g.dfm_rdy_x; dfm.rdy_inter = g.dfm_rdy_inter; dfm.rdy_a = g.dfm_rdy_a;
                    dfm.ss_buf = g.xo_ss_buf; dfm.ss_tag = g.xo_ss_tag; dfm.ctl = g.xo_ctl;
                    dfm.rank = r; dfm.tp = tp_size_; dfm.M = M_tot; dfm.eps = EPS;
                    if (aql_->launch_draft_mlp_fp8(dfm, st) != 0) throw std::runtime_error("graph draft_mlp_fp8 failed");
                } else {
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.gu_fp8, dl.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
                        throw std::runtime_error("graph dflash gu fp8 failed");
                    }
                    gpu::silu_mul_to_fp8_fnuz(g.dense_gu_tmp, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, dense_inter_tp_, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.dn_fp8, dl.dn_fp8_s, g.pf_o_tmp, st) != 0) {
                        throw std::runtime_error("graph dflash dn fp8 failed");
                    }
                    PrefillArParams p{};
                    for (int q = 0; q < tp_size_; ++q) p.ipc[q] = pfar_ipc_ptrs_[q];
                    p.x = g.pf_o_tmp; p.resid = g.df_res; p.out_resid = g.df_emb;
                    p.gamma = has_next ? g.df_layers[di + 1].in_norm : g.df_norm;
                    p.ctl = g.pfar_ctl; p.rank = r; p.tp = tp_size_; p.numel = M_tot * H_DIM;
                    p.mode = 2; p.grid_wgs = (M_tot <= 128) ? 32 : 64; p.hidden = H_DIM; p.eps = EPS;
                    if (has_next || n_sel > 96) {
                        p.out = nullptr; p.fused_op = 3; p.out_fp8 = g.pf_x_fp8; p.out_fp8_s = g.pf_x_fp8_s;
                    } else {
                        p.out = g.df_h; p.fused_op = 2;
                    }
                    if (aql_->launch_prefill_ar(p, st) != 0) throw std::runtime_error("graph dflash prefill_ar failed");
                }
            }
            if (M_tot <= 64) {
                gpu::rmsnorm_bf16(g.df_emb, g.df_norm, g.df_h, M_tot, H_DIM, EPS, st);
            }
            if (n_sel <= 96) {
                DraftHeadParams dhp{};
                for (int p = 0; p < tp_size_; ++p) dhp.ipc[p] = dh_ipc_ptrs_[p];
                dhp.hidden = g.df_h; dhp.select_index = g.batch_df_sel_idx;
                dhp.w_pack = g.lm_i8_pack; dhp.w_scale = g.lm_i8_scale;
                dhp.part = g.dh_part; dhp.topk_index = g.batch_df_next; dhp.ctl = g.dh_ctl;
                dhp.shard_rows = g.shard_rows; dhp.nvb = g.nvb; dhp.nvalid = g.shard_rows;
                dhp.rank = r; dhp.tp = tp_size_; dhp.bs = n_sel; dhp.topk = 1;
                if (aql_->launch_draft_head(dhp, st) != 0) throw std::runtime_error("graph draft_head failed");
            } else {
                // pf_x_fp8/pf_x_fp8_s already populated by di==4 fused AR+df_norm->FP8!
                if (aql_->gemm_fp8_scaled_nt(r, M_tot, g.shard_rows, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                             g.lm_fp8, g.lm_fp8_s, g.lm_bf16_logits, st) != 0) {
                    throw std::runtime_error("graph dflash fp8 lm_head failed");
                }
                gpu::shard_argmax_bf16(g.lm_bf16_logits, r * g.shard_rows, g.shard_rows, M_tot,
                                       g.argmax_vals, g.argmax_ids, st);
            }
        }
    };

    if (!slot.captured) {
        if (M_tot > 16) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& dl = g.df_layers[0];
                (void)aql_->gemm_fp8_scaled_nt(r, M_tot, df_qkv_n_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, dl.qkv_fp8, dl.qkv_fp8_s, g.df_qkv_tmp, st);
                if (M_tot >= 64) {
                    (void)aql_->gemm_fp8_scaled_nt(r, M_tot, H_DIM, o_proj_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s, dl.o_fp8, dl.o_fp8_s, g.pf_o_tmp, st);
                }
                if (M_tot > 64) {
                    (void)aql_->gemm_fp8_scaled_nt(r, M_tot, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, dl.gu_fp8, dl.gu_fp8_s, g.dense_gu_tmp, st);
                    (void)aql_->gemm_fp8_scaled_nt(r, M_tot, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s, dl.dn_fp8, dl.dn_fp8_s, g.pf_o_tmp, st);
                }
                if (n_sel > 96) {
                    (void)aql_->gemm_fp8_scaled_nt(r, M_tot, g.shard_rows, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, g.lm_fp8, g.lm_fp8_s, g.lm_bf16_logits, st);
                }
                (void)hipStreamSynchronize(st);
            }
        }
        bool ok = true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipStreamSynchronize(st);
            if (hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed) != hipSuccess) { ok = false; break; }
            emit_body(r);
            if (hipStreamEndCapture(st, &slot.graph[r]) != hipSuccess || !slot.graph[r] ||
                hipGraphInstantiate(&slot.exec[r], slot.graph[r], nullptr, nullptr, 0) != hipSuccess) {
                ok = false; break;
            }
        }
        if (ok) {
            slot.captured = true;
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipGraphLaunch(slot.exec[r], aql_->stream(r));
    }
}

namespace {
int pick_graph_bucket(int B) {
    if (B <= 1) return 1;
    if (B <= 2) return 2;
    if (B <= 4) return 4;
    if (B <= 8) return 8;
    if (B <= 16) return 16;
    if (B <= 24) return 24;
    if (B <= 32) return 32;
    if (B <= 48) return 48;
    return 64;
}
}  // namespace

void MiMoV2ModelPackage::run_dflash_draft_batch(
    const std::vector<GenerationRequest*>& reqs,
    const std::vector<int32_t>& bonus_tokens,
    const std::vector<int>& new_prefix_lens,
    int draft_block_size,
    std::vector<std::vector<int32_t>>& out_drafts) {
    const int B = static_cast<int>(reqs.size());
    out_drafts.assign(static_cast<size_t>(B), {});
    if (!has_dflash_ || B <= 0 || B > 64) return;
    solo_res_synced_ = false;
    const int W = std::clamp(draft_block_size, 2, 16);
    const int K = W - 1;

    const int B_pad = pick_graph_bucket(B);
    const int M_tot = B_pad * W;
    std::vector<int64_t> h_tids(M_tot, MASK_TOKEN_ID), h_pos(M_tot, 0), h_loc(M_tot, 0);
    std::vector<int32_t> h_loc32(M_tot, 0), h_q_offs(B_pad + 1, 0), h_kv_offs(B_pad + 1, 0), h_kv_slots;
    std::vector<int32_t> h_sel(B_pad * K, 0);

    for (int b = 0; b < B; ++b) {
        auto* req = reqs[b];
        const int pref = new_prefix_lens[b];
        if (static_cast<int>(req->kv_slot_ids.size()) < pref + W) return;
        const int df_beg = std::max(0, pref - 1024);
        h_kv_slots.insert(h_kv_slots.end(), req->kv_slot_ids.begin() + df_beg, req->kv_slot_ids.begin() + pref);
        h_kv_offs[b + 1] = static_cast<int32_t>(h_kv_slots.size());
        h_q_offs[b + 1] = (b + 1) * W;

        h_tids[b * W + 0] = bonus_tokens[b];
        for (int j = 1; j < W; ++j) h_tids[b * W + j] = MASK_TOKEN_ID;
        for (int j = 0; j < W; ++j) {
            h_pos[b * W + j] = pref + j;
            h_loc[b * W + j] = req->kv_slot_ids[pref + j];
            h_loc32[b * W + j] = req->kv_slot_ids[pref + j];
        }
        for (int j = 0; j < K; ++j) h_sel[b * K + j] = b * W + j + 1;
    }
    // Dummy pad requests [B..B_pad) safely write to reserved dummy slot 0 with 0 prefix KV!
    for (int b = B; b < B_pad; ++b) {
        h_kv_offs[b + 1] = h_kv_offs[b];
        h_q_offs[b + 1] = (b + 1) * W;
        for (int j = 0; j < K; ++j) h_sel[b * K + j] = b * W + j + 1;
    }

    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), M_tot * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.batch_df_pos, h_pos.data(), M_tot * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.batch_df_loc, h_loc.data(), M_tot * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.batch_df_loc_i32, h_loc32.data(), M_tot * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_q_offsets, h_q_offs.data(), (B_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_kv_offsets, h_kv_offs.data(), (B_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (!h_kv_slots.empty()) {
            (void)hipMemcpyAsync(g.dyn_kv_slots, h_kv_slots.data(), h_kv_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.batch_df_sel_idx, h_sel.data(), h_sel.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
    }

    capture_or_launch_draft_graph(B_pad, W);

    const int n_sel_pad = B_pad * K;
    if (n_sel_pad <= 96) {
        std::vector<int64_t> h_next(B * K, 0);
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        (void)hipSetDevice(0);
        (void)hipMemcpy(h_next.data(), gpus_[0].batch_df_next, B * K * sizeof(int64_t), hipMemcpyDeviceToHost);
        for (int b = 0; b < B; ++b) {
            out_drafts[b].resize(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) out_drafts[b][j] = static_cast<int32_t>(h_next[b * K + j]);
        }
    } else {
        // Merge the per-shard winners without copying full logits.
        std::vector<float> av[kMaxGpus];
        std::vector<int32_t> ai[kMaxGpus];
        for (int r = 0; r < tp_size_; ++r) {
            av[r].resize(static_cast<size_t>(B * W));
            ai[r].resize(static_cast<size_t>(B * W));
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipMemcpyAsync(av[r].data(), gpus_[r].argmax_vals, B * W * sizeof(float), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(ai[r].data(), gpus_[r].argmax_ids, B * W * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        for (int b = 0; b < B; ++b) {
            out_drafts[b].resize(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) {
                int row = b * W + j + 1;
                float bv = av[0][row]; int32_t bi = ai[0][row];
                for (int r = 1; r < tp_size_; ++r) {
                    if (av[r][row] > bv || (av[r][row] == bv && ai[r][row] < bi)) { bv = av[r][row]; bi = ai[r][row]; }
                }
                out_drafts[b][j] = bi;
            }
        }
    }
}

void MiMoV2ModelPackage::run_dflash_draft_chained16_batch(
    const std::vector<GenerationRequest*>& reqs,
    const std::vector<int32_t>& bonus_tokens,
    const std::vector<int>& new_prefix_lens,
    std::vector<std::vector<int32_t>>& out_drafts) {
    const int B = static_cast<int>(reqs.size());
    out_drafts.assign(static_cast<size_t>(B), {});
    if (!has_dflash_ || B <= 0 || B > 2) return;
    for (int b = 0; b < B; ++b) {
        if (static_cast<int>(reqs[b]->kv_slot_ids.size()) < new_prefix_lens[b] + 16) return;
    }
    // Stage 1: draft 7 tokens using trained block_size=8 (also writes draft KV at [pref..pref+7])
    std::vector<std::vector<int32_t>> d1;
    run_dflash_draft_batch(reqs, bonus_tokens, new_prefix_lens, 8, d1);
    if (static_cast<int>(d1.size()) != B) return;
    std::vector<int32_t> bonus2(B);
    std::vector<int> pref2(B);
    for (int b = 0; b < B; ++b) {
        if (d1[b].size() != 7) return;
        bonus2[b] = d1[b][6];
        pref2[b] = new_prefix_lens[b] + 7;
    }
    // Stage 2: feed 7th draft token as bonus + 7 MASK tokens (attending to prefix + stage-1 KV!)
    std::vector<std::vector<int32_t>> d2;
    run_dflash_draft_batch(reqs, bonus2, pref2, 8, d2);
    for (int b = 0; b < B; ++b) {
        if (d2[b].size() == 7) {
            out_drafts[b].reserve(15);
            out_drafts[b].insert(out_drafts[b].end(), d1[b].begin(), d1[b].end());
            out_drafts[b].insert(out_drafts[b].end(), d2[b].begin(), d2[b].end());
            out_drafts[b].push_back(static_cast<int32_t>(MASK_TOKEN_ID));
        } else {
            out_drafts[b] = std::move(d1[b]);
        }
    }
}

void MiMoV2ModelPackage::invalidate_gpu_resident_batch_state() {
    resident_active_b_ = 0;
    for (int b = 0; b < 64; ++b) {
        resident_slots_[b].request_id.clear();
        resident_slots_[b].uploaded_kv_slots = 0;
        resident_slots_[b].gpu_synced = false;
    }
    for (int r = 0; r < tp_size_; ++r) {
        dp4_resident_active_b_[r] = 0;
        for (int b = 0; b < 64; ++b) {
            dp4_resident_slots_[r][b].request_id.clear();
            dp4_resident_slots_[r][b].uploaded_kv_slots = 0;
            dp4_resident_slots_[r][b].gpu_synced = false;
        }
    }
}

bool MiMoV2ModelPackage::supports_gpu_resident_batch(const std::vector<GenerationRequest*>& reqs) const {
    if (!has_dflash_ || reqs.empty()) return false;
    const int B = static_cast<int>(reqs.size());
    const bool use_dp4 = (dp4_ep4_ready_ && B >= cfg_.dp4_ep4_min_bs && B <= tp_size_ * DP4_MAX_LOCAL_B);
    if (!use_dp4 && B > 64) return false;
    if (!use_dp4 && choose_batch_block_size(reqs) > 8) return false;
    for (auto* req : reqs) {
        if (req->needs_slow_sampling()) {
            return false;
        }
        // GPU-resident top-64/shard sampling is exact for greedy or top_k <= 64; wide top_k > 64 routes to exact refinement.
        if (!req->sampling.is_greedy() && req->sampling.top_k > 64) {
            return false;
        }
        int pref = req->total_len() - 1;
        if (pref < 0 || static_cast<int>(req->kv_slot_ids.size()) < pref + 16) {
            return false;
        }
    }
    return true;
}

void MiMoV2ModelPackage::sync_gpu_resident_batch_state(
    const std::vector<GenerationRequest*>& reqs, const ElasticSpecPlan* elastic_plan, ExecutionLane lane) {
    const int B = static_cast<int>(reqs.size());
    bool need_meta_upload = (B != resident_active_b_);
    std::vector<int> slots_to_upload_b;
    std::vector<int> slots_to_upload_off;
    std::vector<int> slots_to_upload_len;
    slots_to_upload_b.reserve(B);
    slots_to_upload_off.reserve(B);
    slots_to_upload_len.reserve(B);

    for (int b = 0; b < B; ++b) {
        auto* req = reqs[b];
        auto& slot = resident_slots_[b];
        const int pref = req->total_len() - 1;
        const int32_t last_tok = req->output_token_ids.back();
        const int kv_len = std::min(max_pos_, static_cast<int>(req->kv_slot_ids.size()));
        const bool same_req = (slot.request_id == req->request_id);

        if (!same_req) {
            slot.request_id = req->request_id;
            slot.uploaded_kv_slots = 0;
            slot.gpu_synced = false;
            uint64_t seed_val = req->sampling.seed.value_or(
                (0x9E3779B97F4A7C15ULL * (next_rng_stream_id_++)) ^
                static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
            slot.rng_key0 = static_cast<uint32_t>(seed_val & 0xffffffffu);
            slot.rng_key1 = static_cast<uint32_t>(seed_val >> 32);
            slot.rng_ctr = 0u;
        }

        // Incremental KV page-table upload: ONLY upload newly allocated tail blocks!
        if (kv_len > slot.uploaded_kv_slots) {
            slots_to_upload_b.push_back(b);
            slots_to_upload_off.push_back(slot.uploaded_kv_slots);
            slots_to_upload_len.push_back(kv_len - slot.uploaded_kv_slots);
            slot.uploaded_kv_slots = kv_len;
        }

        // Check whether GPU's resident prefix_lens / cand_tokens / sp already match this step
        if (!slot.gpu_synced || slot.expected_prefix_len != pref || slot.expected_last_tok != last_tok) {
            need_meta_upload = true;
        }

        pinned_batch_.prefix_lens[b] = pref;
        pinned_batch_.swa_ring_bases[b] =
            (swa_ring_pool_ && req->swa_ring_slot >= 0) ? (1 + req->swa_ring_slot * swa_ring_stride_) : -1;
        pinned_batch_.cand_tokens[b * 8 + 0] = last_tok;
        const int avail_d = static_cast<int>(req->pending_draft_tokens.size());
        const bool has_draft = (avail_d >= 1);
        for (int j = 0; j < 7; ++j) {
            pinned_batch_.cand_tokens[b * 8 + 1 + j] =
                (j < avail_d) ? req->pending_draft_tokens[j] : static_cast<int32_t>(MASK_TOKEN_ID);
        }
        gpu::GpuSamplingParam gp{};
        gp.inv_temp = req->sampling.is_greedy() ? 1.0f : (1.0f / std::max(req->sampling.temperature, 1e-5f));
        gp.top_p = req->sampling.top_p;
        gp.min_p = req->sampling.min_p;
        gp.top_k = req->sampling.top_k;
        gp.rng_key0 = slot.rng_key0;
        gp.rng_key1 = slot.rng_key1;
        gp.rng_ctr = slot.rng_ctr;
        uint32_t req_w_bits = 0u;
        if (cfg_.enable_elastic_spec && elastic_plan && b < static_cast<int>(elastic_plan->req_w.size())) {
            int rw = std::clamp(elastic_plan->req_w[b], 2, 8);
            req_w_bits = (static_cast<uint32_t>(rw) << 8) | 4u;
        }
        gp.flags = (req->sampling.is_greedy() ? 1u : 0u) | (has_draft ? 2u : 0u) | req_w_bits;
        pinned_batch_.sp[b] = gp;
    }
    for (int b = B; b < 64; ++b) {
        resident_slots_[b].request_id.clear();
        resident_slots_[b].uploaded_kv_slots = 0;
        resident_slots_[b].gpu_synced = false;
    }

    *pinned_batch_.active_b = B;
    *pinned_batch_.step_zero = 0;
    resident_active_b_ = B;

    // Upload ONLY newly appended KV page-table slices using pinned host scratch with ZERO intermediate syncs!
    size_t stage_off = 0;
    for (size_t idx = 0; idx < slots_to_upload_b.size(); ++idx) {
        const int b = slots_to_upload_b[idx];
        const int off = slots_to_upload_off[idx];
        const int len = slots_to_upload_len[idx];
        if (stage_off + static_cast<size_t>(len) > pinned_batch_.slot_stage_cap) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(aql_->lane_stream(r, lane));
            }
            stage_off = 0;
        }
        int32_t* dst_stage = pinned_batch_.slot_stage + stage_off;
        std::memcpy(dst_stage, reqs[b]->kv_slot_ids.data() + off, static_cast<size_t>(len) * sizeof(int32_t));
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->lane_stream(r, lane);
            (void)hipMemcpyAsync(
                gpus_[r].br_req_to_token + static_cast<size_t>(b) * max_pos_ + off,
                dst_stage,
                static_cast<size_t>(len) * sizeof(int32_t),
                hipMemcpyHostToDevice, st);
        }
        stage_off += static_cast<size_t>(len);
    }
    // Upload tiny pinned control arrays (skip prefix/cand/sp completely on steady-state continuation!)
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->lane_stream(r, lane);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.br_step_idx, pinned_batch_.step_zero, sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (need_meta_upload) {
            (void)hipMemcpyAsync(g.br_active_b, pinned_batch_.active_b, sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.br_prefix_lens, pinned_batch_.prefix_lens, static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.br_swa_ring_bases, pinned_batch_.swa_ring_bases, static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.br_cand_tokens, pinned_batch_.cand_tokens, static_cast<size_t>(B) * 8 * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.br_sp, pinned_batch_.sp, static_cast<size_t>(B) * sizeof(gpu::GpuSamplingParam), hipMemcpyHostToDevice, st);
        }
    }
}

bool MiMoV2ModelPackage::can_use_batch_aql(int B_pad, int W, int head_mode) const {
    static const bool disable_batch_aql = []() {
        const char* s = std::getenv("LAMINAR_MIMO_BATCH_AQL");
        return s && std::atoi(s) == 0;
    }();
    if (disable_batch_aql || !has_dflash_ || head_mode != 1) return false;
    const int M = B_pad * W;
    return (B_pad >= 1 && B_pad <= 4 && W >= 2 && W <= 8 && M <= 16);
}

int MiMoV2ModelPackage::get_or_build_batch_aql_prog(int B_pad, int W, ExecutionLane lane) {
    const int K = W - 1;
    const int M = B_pad * W;
    const int n_sel = B_pad * K;
    const bool is_sp_wide = (lane == ExecutionLane::SpatialExpressWide && aql_->spatial_wide_valid());
    const bool is_sp_pri  = (lane == ExecutionLane::SpatialExpress && aql_->spatial_cu_mask_valid());
    const bool is_spatial_exp = is_sp_wide || is_sp_pri;
    const int lane_k = is_sp_wide ? 2 : (is_sp_pri ? 1 : 0);
    const int key = (B_pad * 32 + W) * 4 + lane_k;
    if (auto it = batch_aql_progs_.find(key); it != batch_aql_progs_.end()) return it->second;

    const int pid = aql_->prog_create();
    const bool is_m16 = (M > 8);
    const int moear_cov5 = (tp_size_ == 8) ? 336 : 304;
    const int swa_n_slots = is_m16 ? ((M + 1) >> 1) : M;
    const int full_qkv_wgs = 32 + nq_tp_ * 6 + nkv_full_tp_ * 10;
    const int swa_qkv_wgs = 32 + nq_tp_ * 6 + nkv_swa_tp_ * 10 + nq_tp_ * swa_n_slots;
    const int sp_dec_cus = aql_->spatial_cu_mask_valid() ? aql_->spatial_plan().decode_cus : 0;
    const int sp_wide_cus = aql_->spatial_wide_valid() ? aql_->spatial_plan().wide_decode_cus : 0;
    const int active_cus = (lane_k == 0) ? 304 : ((lane_k == 1) ? sp_dec_cus : sp_wide_cus);
    const int pers_wgs = (lane_k == 0) ? 608 : std::min(608, std::max(264, (active_cus * 2) & ~7));
    const int full_splits = 152;
    const int df_splits = (B_pad == 1) ? 33 : (B_pad * 17);

    for (int r = 0; r < tp_size_; ++r) {
        auto& g = gpus_[r];
        auto add = [&](int kid, const auto& arg, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                       uint16_t wg = 256, int cov5 = 0, bool bar = true,
                       int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT) {
            aql_->prog_add_op(pid, r, kid, &arg, static_cast<int>(sizeof(arg)), gx, gy, gz, wg, cov5, bar, acq, rel);
        };
        auto add_tp = [&](int kid, const auto& arg, uint32_t gx, uint32_t gy, uint32_t gz,
                          uint16_t wg, int cov5 = 0, bool bar = true,
                          int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT) {
            aql_->prog_add_op_tp(pid, r, kid, arg, gx, gy, gz, wg, cov5, bar, acq, rel);
        };

        // Optional GPU-side phase gate open on SpatialExpress lanes
        if (is_spatial_exp && aql_->decode_gate_flag(r) != nullptr) {
            DecodeGateArgs dg_set{aql_->decode_gate_flag(r), 1u, 0u};
            add(K_GLUE_DECODE_GATE_WRITE, dg_set, 1, 1, 1, 64, 0, false, HSA_FENCE_NONE, HSA_FENCE_NONE);
        }

        // STAGE 0: Build verify inputs on GPU (SWA Ring + Elastic-W)
        BatchBuildVerifyMetaArgs bvm{};
        bvm.req_to_token = g.br_req_to_token;
        bvm.prefix_lens = g.br_prefix_lens;
        bvm.cand_tokens = g.br_cand_tokens;
        bvm.sp = g.br_sp;
        bvm.active_b_ptr = g.br_active_b;
        bvm.swa_ring_bases = swa_ring_pool_ ? g.br_swa_ring_bases : nullptr;
        bvm.dyn_tok_ids = g.dyn_tok_ids;
        bvm.dyn_pos = g.dyn_pos;
        bvm.dyn_loc = g.dyn_loc;
        bvm.dyn_loc_i32 = g.dyn_loc_i32;
        bvm.dyn_swa_loc = swa_ring_pool_ ? g.dyn_swa_loc : nullptr;
        bvm.dyn_swa_loc_i32 = swa_ring_pool_ ? g.dyn_swa_loc_i32 : nullptr;
        bvm.dyn_kv_offsets = g.dyn_kv_offsets;
        bvm.dyn_swa_offsets = g.dyn_swa_offsets;
        bvm.dyn_q_offsets = g.dyn_q_offsets;
        bvm.out_valid_rows = g.br_valid_rows;
        bvm.pad_token_id = MASK_TOKEN_ID;
        bvm.max_pos_stride = max_pos_;
        bvm.B_pad = B_pad;
        bvm.W = W;
        bvm.sliding_window = sliding_window_;
        bvm.swa_ring_stride = swa_ring_stride_;
        add(K_GLUE_BATCH_BUILD_VERIFY_META, bvm, 1, 1, 1, 256, 0, true, HSA_FENCE_SYSTEM, HSA_FENCE_AGENT);

        // Overlap KV slot copy (B_pad WGs) with Embed lookup (M WGs) — disjoint outputs!
        BatchCopyVerifyKvArgs bcv{};
        bcv.req_to_token = g.br_req_to_token;
        bcv.prefix_lens = g.br_prefix_lens;
        bcv.active_b_ptr = g.br_active_b;
        bcv.dyn_q_offsets = g.dyn_q_offsets;
        bcv.swa_ring_bases = swa_ring_pool_ ? g.br_swa_ring_bases : nullptr;
        bcv.dyn_kv_offsets = g.dyn_kv_offsets;
        bcv.dyn_swa_offsets = g.dyn_swa_offsets;
        bcv.dyn_kv_slots = g.dyn_kv_slots;
        bcv.dyn_swa_slots = g.dyn_swa_slots;
        bcv.max_pos_stride = max_pos_;
        bcv.sliding_window = sliding_window_;
        bcv.swa_ring_stride = swa_ring_stride_;
        add(K_GLUE_BATCH_COPY_VERIFY_KV, bcv, static_cast<uint32_t>(B_pad), 1, 1, 256, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        EmbedGatherArgs eg{g.dyn_tok_ids, g.embed_w, g.resid_a, M, H_DIM};
        add(K_GLUE_EMBED_GATHER, eg, static_cast<uint32_t>(M), 1, 1, 256, 32, false, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        // STAGE 1: 48-Layer Target Verify Forward (0 hipBLASLt, 100% HSACO AQL!)
        // Layer 0 (Full Attn + Dense MLP)
        {
            const auto& l0 = g.layers[0];
            MoearQkvParams mq0{};
            for (int p = 0; p < tp_size_; ++p) mq0.ipc[p] = mq_ipc_ptrs_[p];
            mq0.resid = g.resid_a; mq0.gamma = l0.in_norm; mq0.res_out = g.resid_b;
            mq0.q_act = g.mq_q_act; mq0.s_act = g.mq_s_act; mq0.ss_buf = g.mq_ss_buf; mq0.ch_ready = g.mq_ch_ready;
            mq0.wq_pack = l0.wq_p; mq0.sq = l0.sq; mq0.positions = g.dyn_pos; mq0.cos_sin_cache = g.cs_full;
            mq0.locations = g.dyn_loc; mq0.q_out = g.q_buf; mq0.k_cache = g.k_full[0]; mq0.v_cache = g.v_full[0];
            mq0.ctl = g.mq_ctl; mq0.k_stride0 = nkv_full_tp_ * HEAD_DIM; mq0.v_stride0 = nkv_full_tp_ * V_HEAD_DIM;
            mq0.rank = r; mq0.tp = tp_size_; mq0.M = M; mq0.num_q_heads = nq_tp_; mq0.num_kv_heads = nkv_full_tp_;
            mq0.skip_ar = 1; mq0.cos_sin_bf16 = 1; mq0.eps = EPS; mq0.v_scale = v_scale_;
            mq0.swa_mode = kv_fp8_ ? 2 : 0;
            add_tp(is_m16 ? K_MOEAR_QKV_FAST16_M16_SKIPAR : K_MOEAR_QKV_FAST16_SKIPAR,
                   mq0, full_qkv_wgs, 1, 1, 1024, moear_cov5, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);
            VerifyAttnParams va0{};
            va0.q = g.q_buf; va0.k_cache = g.k_full[0]; va0.v_cache = g.v_full[0];
            va0.qo_indptr = g.dyn_q_offsets; va0.kv_indptr = g.dyn_kv_offsets; va0.kv_indices = g.dyn_kv_slots;
            va0.cache_loc = g.dyn_loc_i32; va0.sinks = nullptr; va0.out = g.attn_out;
            va0.part_o = g.va_part_o; va0.part_ml = g.va_part_ml;
            va0.k_stride0 = nkv_full_tp_ * HEAD_DIM; va0.v_stride0 = nkv_full_tp_ * V_HEAD_DIM;
            va0.bs = B_pad; va0.max_q_len = W; va0.nq = nq_tp_; va0.nkv = nkv_full_tp_; va0.sliding_window = -1;
            va0.num_splits = full_splits; va0.sink_bf16 = 1; va0.append_extend_kv = 0; va0.d_qk = HEAD_DIM;
            va0.is_causal = 1; va0.sm_scale = SM_SCALE_TARGET; va0.kv_fp8 = kv_fp8_ ? 1 : 0;
            va0.k_scale_val = 1.0f; va0.v_scale_val = 1.0f; va0.done_cnt = g.va_done_cnt;
            const int va0_kid = (B_pad == 1)
                                    ? (kv_fp8_ ? K_VERIFY_ATTN_FULL_BS1_1L_FP8 : K_VERIFY_ATTN_FULL_BS1_1L)
                                    : (kv_fp8_ ? K_VERIFY_ATTN_FULL_B4_1L_FP8 : K_VERIFY_ATTN_FULL_B4_1L);
            add(va0_kid, va0, static_cast<uint32_t>(full_splits * (nq_tp_ / 4)), 1, 1, 256, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

            XgpuOParams xo0{};
            for (int p = 0; p < tp_size_; ++p) xo0.ipc[p] = xo_ipc_ptrs_[p];
            xo0.attn_out = g.attn_out; xo0.w_pack = l0.wo_p; xo0.w_scale = l0.wo_s;
            xo0.resid = g.resid_b; xo0.gamma = l0.post_norm; xo0.res_out = g.resid_a; xo0.norm_out = g.norm_buf;
            xo0.ss_buf = g.xo_ss_buf; xo0.ss_tag = g.xo_ss_tag; xo0.ctl = g.xo_ctl;
            xo0.rank = r; xo0.tp = tp_size_; xo0.M = M; xo0.eps = EPS;
            add_tp(is_m16 ? K_XGPU_O_FAST16_W8A16_M16 : K_XGPU_O_FAST16_W8A16,
                   xo0, static_cast<uint32_t>(256 + M), 1, 1, 512, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

            DenseMlpParams dm0{g.norm_buf, l0.w13_p, l0.s13, l0.w2_p, l0.s2,
                               g.dm_xq, g.dm_xs, g.dm_inter, g.dm_aq, g.dm_as, g.dense_out, M};
            add(K_DENSE_GU_SILU, dm0, dense_inter_tp_ / 16, 1, 1, 512, 96, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);
            add(K_DENSE_DOWN, dm0, 256, 1, 1, 512, 96, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);
        }

        // Layers 1..47 (39 SWA-128 + 8 Full-Attn, all 47 MXFP4 MoE via persistent_layer_m8/m16!)
        for (int lid = 1; lid < NUM_LAYERS; ++lid) {
            const auto& lw = g.layers[lid];
            const bool prev_dense = (lid == 1);
            const void* xp = prev_dense ? static_cast<const void*>(g.dense_out) : static_cast<const void*>(g.moe_down_buf);
            const void* mi = prev_dense ? nullptr : static_cast<const void*>(g.moe_ids);
            const int prev_aux = aux_slot_for_layer(lid - 1);

            if (lw.is_swa) {
                int si = swa_layer_map_[lid];
                MoearQkvParams mq{};
                for (int p = 0; p < tp_size_; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
                mq.x_partial = xp; mq.moe_ids = mi; mq.resid = g.resid_a; mq.gamma = lw.in_norm; mq.res_out = g.resid_b;
                mq.q_act = g.mq_q_act; mq.s_act = g.mq_s_act; mq.ss_buf = g.mq_ss_buf; mq.ch_ready = g.mq_ch_ready;
                mq.wq_pack = lw.wq_p; mq.sq = lw.sq; mq.positions = g.dyn_pos; mq.cos_sin_cache = g.cs_swa;
                mq.locations = swa_ring_pool_ ? g.dyn_swa_loc : g.dyn_loc;
                mq.q_out = g.q_buf; mq.k_cache = g.k_swa[si]; mq.v_cache = g.v_swa[si];
                mq.ctl = g.mq_ctl; mq.k_stride0 = nkv_swa_tp_ * HEAD_DIM; mq.v_stride0 = nkv_swa_tp_ * V_HEAD_DIM;
                mq.rank = r; mq.tp = tp_size_; mq.M = M; mq.num_q_heads = nq_tp_; mq.num_kv_heads = nkv_swa_tp_;
                mq.skip_ar = 0; mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
                mq.swa_out = g.attn_out; mq.swa_qo_indptr = g.dyn_q_offsets; mq.swa_kv_indptr = g.dyn_swa_offsets;
                mq.swa_kv_indices = g.dyn_swa_slots; mq.swa_sinks = lw.sink;
                mq.swa_bs = B_pad; mq.swa_max_q_len = W; mq.swa_window = sliding_window_; mq.swa_sink_bf16 = 1;
                mq.swa_append_extend_kv = 0; mq.swa_sm_scale = SM_SCALE_TARGET;
                mq.swa_mode = 1 | (kv_fp8_ ? 2 : 0);
                const int swa_kid = is_m16
                    ? (kv_fp8_ ? (prev_dense ? K_MOEAR_QKV_SWA_M16_AR_NOID_FP8 : K_MOEAR_QKV_SWA_M16_AR_IDS_FP8)
                               : (prev_dense ? K_MOEAR_QKV_SWA_M16_AR_NOID     : K_MOEAR_QKV_SWA_M16_AR_IDS))
                    : (kv_fp8_ ? (prev_dense ? K_MOEAR_QKV_SWA_AR_NOID_FP8     : K_MOEAR_QKV_SWA_AR_IDS_FP8)
                               : (prev_dense ? K_MOEAR_QKV_SWA_AR_NOID         : K_MOEAR_QKV_SWA_AR_IDS));
                const int swa_rel = (prev_aux >= 0) ? HSA_FENCE_AGENT : HSA_FENCE_NONE;
                add_tp(swa_kid, mq, swa_qkv_wgs, 1, 1, 1024, moear_cov5, true, HSA_FENCE_NONE, swa_rel);
            } else {
                int fi = full_layer_map_[lid];
                MoearQkvParams mq{};
                for (int p = 0; p < tp_size_; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
                mq.x_partial = xp; mq.moe_ids = mi; mq.resid = g.resid_a; mq.gamma = lw.in_norm; mq.res_out = g.resid_b;
                mq.q_act = g.mq_q_act; mq.s_act = g.mq_s_act; mq.ss_buf = g.mq_ss_buf; mq.ch_ready = g.mq_ch_ready;
                mq.wq_pack = lw.wq_p; mq.sq = lw.sq; mq.positions = g.dyn_pos; mq.cos_sin_cache = g.cs_full;
                mq.locations = g.dyn_loc; mq.q_out = g.q_buf; mq.k_cache = g.k_full[fi]; mq.v_cache = g.v_full[fi];
                mq.ctl = g.mq_ctl; mq.k_stride0 = nkv_full_tp_ * HEAD_DIM; mq.v_stride0 = nkv_full_tp_ * V_HEAD_DIM;
                mq.rank = r; mq.tp = tp_size_; mq.M = M; mq.num_q_heads = nq_tp_; mq.num_kv_heads = nkv_full_tp_;
                mq.skip_ar = 0; mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
                mq.swa_mode = kv_fp8_ ? 2 : 0;
                add_tp(is_m16 ? K_MOEAR_QKV_FAST16_M16_AR_IDS : K_MOEAR_QKV_FAST16_AR_IDS,
                       mq, full_qkv_wgs, 1, 1, 1024, moear_cov5, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

                VerifyAttnParams va{};
                va.q = g.q_buf; va.k_cache = g.k_full[fi]; va.v_cache = g.v_full[fi];
                va.qo_indptr = g.dyn_q_offsets; va.kv_indptr = g.dyn_kv_offsets; va.kv_indices = g.dyn_kv_slots;
                va.cache_loc = g.dyn_loc_i32; va.sinks = nullptr; va.out = g.attn_out;
                va.part_o = g.va_part_o; va.part_ml = g.va_part_ml;
                va.k_stride0 = nkv_full_tp_ * HEAD_DIM; va.v_stride0 = nkv_full_tp_ * V_HEAD_DIM;
                va.bs = B_pad; va.max_q_len = W; va.nq = nq_tp_; va.nkv = nkv_full_tp_; va.sliding_window = -1;
                va.num_splits = full_splits; va.sink_bf16 = 1; va.append_extend_kv = 0; va.d_qk = HEAD_DIM;
                va.is_causal = 1; va.sm_scale = SM_SCALE_TARGET; va.kv_fp8 = kv_fp8_ ? 1 : 0;
                va.k_scale_val = 1.0f; va.v_scale_val = 1.0f; va.done_cnt = g.va_done_cnt;
                const int va_kid = (B_pad == 1)
                                       ? (kv_fp8_ ? K_VERIFY_ATTN_FULL_BS1_1L_FP8 : K_VERIFY_ATTN_FULL_BS1_1L)
                                       : (kv_fp8_ ? K_VERIFY_ATTN_FULL_B4_1L_FP8 : K_VERIFY_ATTN_FULL_B4_1L);
                add(va_kid, va, static_cast<uint32_t>(full_splits * (nq_tp_ / 4)), 1, 1, 256, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);
            }

            if (prev_aux >= 0) {
                AuxCaptureArgs ac{g.resid_b, g.aux_cat, prev_aux, M};
                add(K_GLUE_AUX_CAPTURE, ac, static_cast<uint32_t>(M), 1, 1, 256, 24, false, HSA_FENCE_NONE, HSA_FENCE_NONE);
            }

            PersistentLayerArgs pla{};
            for (int p = 0; p < tp_size_; ++p) pla.p.ipc[p] = xo_ipc_ptrs_[p];
            pla.p.attn_out = g.attn_out; pla.p.wo_pack = lw.wo_p; pla.p.wo_scale = lw.wo_s;
            pla.p.resid = g.resid_b; pla.p.gamma = lw.post_norm; pla.p.res_out = g.resid_a; pla.p.norm_out = g.norm_buf;
            pla.p.ss_buf = g.xo_ss_buf; pla.p.ss_tag = g.xo_ss_tag; pla.p.ctl = g.xo_ctl;
            pla.p.router_part = g.xo_router_part; pla.p.router_flags = g.xo_router_flags;
            pla.p.router_w = lw.router_w_p; pla.p.router_bias = lw.router_b;
            pla.p.ids = g.moe_ids; pla.p.tw = g.moe_tw;
            pla.p.xq_eo = g.moe_xq_v14; pla.p.xs_eo = g.moe_xs_v14;
            pla.p.w13_p = lw.w13_v14; pla.p.w2_p = lw.w2_v14;
            pla.p.inter_q = g.moe_inter_q_v14; pla.p.inter_s = g.moe_inter_s_v14;
            pla.p.down = g.moe_down_buf; pla.p.grp_exp = g.moe_grp_exp; pla.p.grp_cnt = g.moe_grp_cnt;
            pla.p.grp_slots = g.moe_grp_slots; pla.p.num_grps = g.moe_num_grps; pla.p.pflags = g.pflags;
            pla.p.rank = r; pla.p.tp = tp_size_; pla.p.M = M; pla.p.eps = EPS; pla.p.router_packed = 1;
            pla.p.valid_rows = g.br_valid_rows;
            pla.total_wgs = pers_wgs;
            const int pers_acq = (lid == 1) ? HSA_FENCE_AGENT : HSA_FENCE_NONE;
            const int pers_rel = (lid < NUM_LAYERS - 1) ? HSA_FENCE_NONE : HSA_FENCE_AGENT;
            add_tp(is_m16 ? K_PERSISTENT_LAYER_M16 : K_PERSISTENT_LAYER_M8,
                   pla, static_cast<uint32_t>(pers_wgs), 1, 1, 512, 0, true, pers_acq, pers_rel);
        }

        // Final L47 topk reduce + 1-hop xGMI TP AR + fused add+RMSNorm + aux slot 4 + expert affinity telemetry!
        TopkReduceArgs tr47{g.moe_down_buf, g.moe_ids, g.moe_out_buf, M};
        add(K_TP4_V17_TOPK_VEC, tr47, 2, static_cast<uint32_t>(M), 1, 256, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);
        {
            BatchAccumAffinityArgs af{g.moe_ids, g.dyn_q_offsets,
                                      (r == 0) ? pinned_batch_.ep_hist : nullptr,
                                      (r == 0) ? pinned_batch_.hot_mask : nullptr,
                                      B_pad, W, TOPK, NUM_EXPERTS, tp_size_};
            add(K_GLUE_BATCH_ACCUM_AFFINITY, af, static_cast<uint32_t>(B_pad), 1, 1, 64, 0, false, HSA_FENCE_NONE, HSA_FENCE_SYSTEM);
        }

        Ep4Params ar47{};
        ar47.rank = r; ar47.M_local = M; ar47.epoch = 0; ar47.routing_mode = 0;
        std::memcpy(ar47.xcc_peer_map, aql_->xcc_peer_map(r), sizeof(ar47.xcc_peer_map));
        ar47.ep_y_in = g.moe_out_buf; ar47.y_local_out = g.dense_out;
        std::memcpy(ar47.ipc, aql_->ep4_ipcs(), tp_size_ * sizeof(ar47.ipc[0]));
        add_tp(K_XGMI_TP4_AR_BF16, ar47, 64, 1, 1, 256, -1, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        AddRmsNormArgs fn_arg{g.dense_out, g.resid_a, g.final_norm, g.norm_buf, M, EPS};
        add(K_GLUE_ADD_RMSNORM, fn_arg, static_cast<uint32_t>(M), 1, 1, 256, 40, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        if (const int final_aux = aux_slot_for_layer(NUM_LAYERS - 1); final_aux >= 0) {
            AuxCaptureArgs ac4{g.resid_a, g.aux_cat, final_aux, M};
            add(K_GLUE_AUX_CAPTURE, ac4, static_cast<uint32_t>(M), 1, 1, 256, 24, false, HSA_FENCE_NONE, HSA_FENCE_AGENT);
        }

        // Exact BF16 TP LM-Head argmax (M <= 16 -> 1-launch mimo_draft_head_kernel<1>)
        DraftHeadParams vhp{};
        for (int p = 0; p < tp_size_; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
        vhp.hidden = g.norm_buf; vhp.select_index = nullptr;
        vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
        vhp.part = g.vdh_part; vhp.topk_index = g.batch_df_next; vhp.ctl = g.vdh_ctl;
        vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
        vhp.rank = r; vhp.tp = tp_size_; vhp.bs = M; vhp.topk = 1;
        add_tp(K_DRAFT_HEAD_BF16_M8, vhp, 1216, 1, 1, 256, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);
        // STAGE 2: Batched GPU Greedy Verify + Advance (updates prefix_lens, cand_tokens, Elastic-W, ring output!)
        BatchGreedyVerifyAdvanceArgs bva{};
        bva.active_b_ptr = g.br_active_b;
        bva.pred_ids_i64 = g.batch_df_next;
        bva.req_to_token = g.br_req_to_token;
        bva.dyn_q_offsets = g.dyn_q_offsets;
        bva.step_idx_ptr = (r == 0) ? pinned_batch_.step_zero : g.br_step_idx;
        bva.prefix_lens = g.br_prefix_lens;
        bva.cand_tokens = g.br_cand_tokens;
        bva.sp_arr = g.br_sp;
        bva.out_ctx_pos = g.dyn_pos;
        bva.out_ctx_loc = g.dyn_loc;
        bva.out_df_pos = g.batch_df_pos;
        bva.out_df_loc = g.batch_df_loc;
        bva.out_df_loc_i32 = g.batch_df_loc_i32;
        bva.out_df_sel_idx = g.batch_df_sel_idx;
        bva.out_ring_acc_lens = (r == 0) ? pinned_batch_.ring_acc_lens : nullptr;
        bva.out_ring_tokens = (r == 0) ? pinned_batch_.ring_tokens : nullptr;
        bva.max_pos_stride = max_pos_;
        bva.B_pad = B_pad;
        bva.W = W;
        add(K_GLUE_BATCH_GREEDY_VERIFY_ADVANCE, bva, static_cast<uint32_t>(B_pad), 1, 1, 256, 0, true, HSA_FENCE_AGENT, HSA_FENCE_AGENT);

        // STAGE 3: Materialize DFlash Context KV (overlapped with Stage 4 Draft metadata build!)
        BatchBuildDraftMetaArgs bdm{};
        bdm.prefix_lens = g.br_prefix_lens;
        bdm.cand_tokens = g.br_cand_tokens;
        bdm.active_b_ptr = g.br_active_b;
        bdm.dyn_tok_ids = g.dyn_tok_ids;
        bdm.dyn_kv_offsets = g.dyn_kv_offsets;
        bdm.dyn_q_offsets = g.dyn_q_offsets;
        bdm.mask_token_id = MASK_TOKEN_ID;
        bdm.B_pad = B_pad;
        bdm.W = W;
        bdm.draft_sliding_window = 1024;
        add(K_GLUE_BATCH_BUILD_DRAFT_META, bdm, 1, 1, 1, 256, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        // Overlap fc5120 (aux_cat -> df_ctx_h) with build_draft_meta!
        XgpuOParams fcp{};
        for (int p = 0; p < tp_size_; ++p) fcp.ipc[p] = xo_ipc_ptrs_[p];
        fcp.attn_out = g.aux_cat; fcp.w_pack = g.df_fc_p; fcp.gamma = g.df_hnorm;
        fcp.norm_out = g.df_ctx_h; fcp.ss_buf = g.xo_ss_buf; fcp.ss_tag = g.xo_ss_tag; fcp.ctl = g.xo_ctl;
        fcp.rank = r; fcp.tp = tp_size_; fcp.M = M; fcp.eps = EPS;
        add_tp(is_m16 ? K_XGPU_O_FC5120_M16 : K_XGPU_O_FC5120,
               fcp, is_m16 ? 288u : 272u, 1, 1, 256, 0, false, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        DraftLinearK4096Args lka{g.df_ctx_h, g.df_flat_kv_p, g.df_flat_kv, M, df_flat_kv_n_tp_};
        add(K_DRAFT_LINEAR_K4096, lka, df_flat_kv_n_tp_ / 16, 1, 1, 512, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        // Overlap draft KV slot copy + draft embed lookup with draft_linear_k4096!
        BatchCopyDraftKvArgs bcd{};
        bcd.req_to_token = g.br_req_to_token;
        bcd.prefix_lens = g.br_prefix_lens;
        bcd.active_b_ptr = g.br_active_b;
        bcd.dyn_kv_offsets = g.dyn_kv_offsets;
        bcd.dyn_kv_slots = g.dyn_kv_slots;
        bcd.max_pos_stride = max_pos_;
        add(K_GLUE_BATCH_COPY_DRAFT_KV, bcd, static_cast<uint32_t>(B_pad), 1, 1, 256, 0, false, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        EmbedGatherArgs deg{g.dyn_tok_ids, g.embed_w, g.df_emb, M, H_DIM};
        add(K_GLUE_EMBED_GATHER, deg, static_cast<uint32_t>(M), 1, 1, 256, 32, false, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        DraftCtxKvArgs dck{};
        dck.flat_kv = g.df_flat_kv;
        for (int i = 0; i < 5; ++i) {
            dck.k_norm_w[i] = g.df_layers[i].k_norm;
            dck.k_caches[i] = g.df_k[i];
            dck.v_caches[i] = g.df_v[i];
        }
        dck.cos_sin_cache = g.cs_swa; dck.positions = g.dyn_pos; dck.kv_loc = g.dyn_loc;
        dck.k_stride_tok = nkv_df_tp_ * 128; dck.v_stride_tok = nkv_df_tp_ * 128;
        dck.M = M; dck.nkv = nkv_df_tp_; dck.rotary_dim = 64; dck.eps = EPS; dck.v_scale = DFLASH_V_SCALE; dck.bf16_table = 1;
        add(K_GLUE_DRAFT_CTX_KV, dck, static_cast<uint32_t>(M * 5 * nkv_df_tp_), 1, 1, 128, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

        // Overlap L0 draft RMSNorm with draft_ctx_kv_scatter!
        DraftNormArgs dn0{g.df_emb, g.df_layers[0].in_norm, g.df_h, M, EPS};
        add(K_GLUE_RMSNORM, dn0, static_cast<uint32_t>(M), 1, 1, 256, 32, false, HSA_FENCE_NONE, HSA_FENCE_AGENT);
        // STAGE 4: 5-Layer DFlash Draft Forward
        for (int di = 0; di < 5; ++di) {
            const auto& dl = g.df_layers[di];
            DraftQkvArgs dqkv{};
            dqkv.x = g.df_h; dqkv.w_pack = dl.qkv_p; dqkv.q_weight = dl.q_norm; dqkv.k_weight = dl.k_norm;
            dqkv.cos_sin_cache = g.cs_swa; dqkv.positions = g.batch_df_pos; dqkv.kv_loc = g.batch_df_loc;
            dqkv.q_out = g.df_q; dqkv.k_cache = g.df_k[di]; dqkv.v_cache = g.df_v[di];
            dqkv.head_buf = g.xo_qkv_head_buf; dqkv.cnt = g.xo_qkv_cnt;
            dqkv.M = M; dqkv.NHQ = nq_tp_; dqkv.NHK = nkv_df_tp_; dqkv.rotary_dim = 64; dqkv.eps = EPS;
            dqkv.q_stride_tok = nq_tp_ * 128; dqkv.q_stride_head = 128;
            dqkv.k_stride_tok = nkv_df_tp_ * 128; dqkv.k_stride_head = 128;
            dqkv.v_stride_tok = nkv_df_tp_ * 128; dqkv.v_stride_head = 128;
            dqkv.bf16_table = 1; dqkv.pos_i64 = 1; dqkv.loc_i64 = 1;
            add(K_DRAFT_QKV_ROPE_KV, dqkv, (nq_tp_ + 2 * nkv_df_tp_) * 8, 1, 1, 512, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

            VerifyAttnParams dva{};
            dva.q = g.df_q; dva.k_cache = g.df_k[di]; dva.v_cache = g.df_v[di];
            dva.qo_indptr = g.dyn_q_offsets; dva.kv_indptr = g.dyn_kv_offsets; dva.kv_indices = g.dyn_kv_slots;
            dva.cache_loc = g.batch_df_loc_i32; dva.sinks = dl.sink; dva.out = g.df_attn;
            dva.part_o = g.va_part_o; dva.part_ml = g.va_part_ml;
            dva.k_stride0 = nkv_df_tp_ * 128; dva.v_stride0 = nkv_df_tp_ * 128;
            dva.bs = B_pad; dva.max_q_len = W; dva.nq = nq_tp_; dva.nkv = nkv_df_tp_; dva.sliding_window = -1;
            dva.num_splits = df_splits; dva.sink_bf16 = 1; dva.append_extend_kv = 1; dva.d_qk = 128;
            dva.is_causal = 0; dva.sm_scale = SM_SCALE_DFLASH; dva.k_scale_val = 1.0f; dva.v_scale_val = 1.0f;
            dva.done_cnt = g.va_done_cnt;
            if (B_pad == 1) {
                add(K_VERIFY_ATTN_DFLASH_1L, dva, static_cast<uint32_t>(df_splits * (nq_tp_ / 2)), 1, 1, 128, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);
            } else {
                add(K_VERIFY_ATTN_DFLASH_B4_1L, dva, static_cast<uint32_t>(df_splits * (nq_tp_ / 2)), 1, 1, 256, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);
            }

            XgpuOParams dxo{};
            for (int p = 0; p < tp_size_; ++p) dxo.ipc[p] = xo_ipc_ptrs_[p];
            dxo.attn_out = g.df_attn; dxo.w_pack = dl.o_p; dxo.w_scale = dl.o_s;
            dxo.resid = g.df_emb; dxo.gamma = dl.post_norm; dxo.res_out = g.df_res; dxo.norm_out = g.df_h;
            dxo.ss_buf = g.xo_ss_buf; dxo.ss_tag = g.xo_ss_tag; dxo.ctl = g.xo_ctl;
            dxo.rank = r; dxo.tp = tp_size_; dxo.M = M; dxo.eps = EPS;
            add_tp(is_m16 ? K_XGPU_O_FAST16_W8A16_M16 : K_XGPU_O_FAST16_W8A16,
                   dxo, static_cast<uint32_t>(256 + M), 1, 1, 512, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);

            const bool has_next = (di < 4);
            DraftMlpFp8Params dfm{};
            for (int p = 0; p < tp_size_; ++p) dfm.ipc[p] = xo_ipc_ptrs_[p];
            dfm.x = g.df_h; dfm.w13_pack = dl.w13_p; dfm.s13 = dl.s13; dfm.w2_pack = dl.w2_p; dfm.s2 = dl.s2;
            dfm.resid = g.df_res; dfm.gamma = has_next ? g.df_layers[di + 1].in_norm : nullptr;
            dfm.res_out = g.df_emb; dfm.norm_out = has_next ? g.df_h : nullptr;
            dfm.xq = g.dfm_xq; dfm.xs = g.dfm_xs; dfm.inter = g.dfm_inter; dfm.aq = g.dfm_aq; dfm.as_ = g.dfm_as;
            dfm.rdy_x = g.dfm_rdy_x; dfm.rdy_inter = g.dfm_rdy_inter; dfm.rdy_a = g.dfm_rdy_a;
            dfm.ss_buf = g.xo_ss_buf; dfm.ss_tag = g.xo_ss_tag; dfm.ctl = g.xo_ctl;
            dfm.rank = r; dfm.tp = tp_size_; dfm.M = M; dfm.eps = EPS;
            const int dfm_kid = is_m16
                ? (has_next ? K_DRAFT_MLP_1L_M16_NORM : K_DRAFT_MLP_1L_M16_NONORM)
                : (has_next ? K_DRAFT_MLP_1L_NORM     : K_DRAFT_MLP_1L_NONORM);
            add_tp(dfm_kid, dfm, static_cast<uint32_t>(256 + M), 1, 1, 512, 0, true, HSA_FENCE_NONE, HSA_FENCE_AGENT);
        }

        // Fused df_norm + INT8 Draft Head (zero separate RMSNorm kernel!)
        DraftHeadParams dhp{};
        for (int p = 0; p < tp_size_; ++p) dhp.ipc[p] = dh_ipc_ptrs_[p];
        dhp.hidden = g.df_emb; dhp.select_index = g.batch_df_sel_idx;
        dhp.w_pack = g.lm_i8_pack; dhp.w_scale = g.lm_i8_scale;
        dhp.part = g.dh_part; dhp.topk_index = g.batch_df_next; dhp.ctl = g.dh_ctl;
        dhp.shard_rows = g.shard_rows; dhp.nvb = g.nvb; dhp.nvalid = g.shard_rows;
        dhp.rank = r; dhp.tp = tp_size_; dhp.bs = n_sel; dhp.topk = 1;
        dhp.norm_w = g.df_norm; dhp.norm_eps = EPS;
        if (n_sel <= 8) {
            add_tp(K_DRAFT_HEAD_I8_1K, dhp, static_cast<uint32_t>(g.nvb * 2), 1, 1, 512, 0, true, HSA_FENCE_AGENT, HSA_FENCE_AGENT);
        } else {
            const uint32_t dh_grid = static_cast<uint32_t>(((n_sel + 7) >> 3) + g.nvb * 2);
            add_tp(K_DRAFT_HEAD_I8_1K_V2_M16, dhp, dh_grid, 1, 1, 512, 0, true, HSA_FENCE_AGENT, HSA_FENCE_AGENT);
        }

        // STAGE 5: Post-draft advance cand_tokens[b, 1..W-1] + increment step_idx
        BatchDraftPostAdvanceArgs bpa{};
        bpa.active_b_ptr = g.br_active_b;
        bpa.draft_next_i64 = g.batch_df_next;
        bpa.cand_tokens = g.br_cand_tokens;
        bpa.sp_arr = g.br_sp;
        bpa.step_idx_ptr = (r == 0) ? pinned_batch_.step_zero : g.br_step_idx;
        bpa.out_final_drafts = (r == 0) ? pinned_batch_.final_drafts : nullptr;
        bpa.B_pad = B_pad;
        bpa.W = W;
        add(K_GLUE_BATCH_DRAFT_POST_ADVANCE, bpa, static_cast<uint32_t>(B_pad), 1, 1, 64, 0, true, HSA_FENCE_AGENT, HSA_FENCE_AGENT);

        if (is_spatial_exp && aql_->decode_gate_flag(r) != nullptr) {
            DecodeGateArgs dg_clr{aql_->decode_gate_flag(r), 0u, 0u};
            add(K_GLUE_DECODE_GATE_WRITE, dg_clr, 1, 1, 1, 64, 0, true, HSA_FENCE_NONE, HSA_FENCE_SYSTEM);
        }
    }

    aql_->prog_finalize(pid);
    batch_aql_progs_[key] = pid;
    return pid;
}

void MiMoV2ModelPackage::capture_or_launch_mega_step_graph(
    int B_pad, int block_size, int head_mode, ExecutionLane lane) {
    const int W = std::clamp(block_size, 2, 8);
    const int K = W - 1;
    const int M = B_pad * W;
    const int n_sel = B_pad * K;
    const bool is_sp_wide = (lane == ExecutionLane::SpatialExpressWide && aql_->spatial_wide_valid());
    const bool is_sp_pri  = (lane == ExecutionLane::SpatialExpress && aql_->spatial_cu_mask_valid());
    const bool is_spatial_exp = is_sp_wide || is_sp_pri;
    const ExecutionLane eff_lane = is_sp_wide ? ExecutionLane::SpatialExpressWide
                                              : (is_sp_pri ? ExecutionLane::SpatialExpress : ExecutionLane::FullChip);
    const int lane_k = is_sp_wide ? 2 : (is_sp_pri ? 1 : 0);
    const int key = ((B_pad * 32 + W) * 4 + head_mode) * 4 + lane_k;
    auto& slot = mega_step_graphs_[key];
    const bool use_aid_ar = (!is_spatial_exp && cfg_.enable_prefill_ar_aid && aql_->ep4_aid_routing_valid());

    static const int env_fp8_min = []() {
        const char* s = std::getenv("LAMINAR_FP8_HI_MIN");
        return s ? std::atoi(s) : 24;
    }();
    static const int env_fp8_qkv_min = []() {
        const char* s = std::getenv("LAMINAR_FP8_QKV_MIN");
        return s ? std::atoi(s) : 33;
    }();

    auto emit_body = [&](int r_only) {
        const int r0 = (r_only >= 0) ? r_only : 0;
        const int r1 = (r_only >= 0) ? (r_only + 1) : tp_size_;
        const int ns = M * TOPK;
        const int m_blk = (tp_size_ == 8) ? ((M <= 128) ? 16 : ((M <= 384) ? 32 : 64))
                                          : ((M <= 512) ? 16 : 64);
        const int max_t = std::min(ns, NUM_EXPERTS + ns / m_blk + 1);
        const bool use_persistent_b = (M <= 16);
        const bool use_fp8_hi_o = (M >= env_fp8_min);
        // The persistent layer leaves per-expert down outputs for fused Moear QKV (M <= 16).
        const bool use_fp8_hi_qkv = (!use_persistent_b && M >= env_fp8_qkv_min);
        const int pf_ar_wgs = (M <= 128) ? 32 : 64;

        for (int r = r0; r < r1; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->lane_stream(r, eff_lane);
            auto& g = gpus_[r];
            if (is_spatial_exp && aql_->decode_gate_flag(r) != nullptr) {
                gpu::decode_gate_set(aql_->decode_gate_flag(r), 1u, st);
            }

            // ================================================================
            // STAGE 0: Build Verify Inputs on GPU (SWA Ring + Dynamic W!)
            // ================================================================
            gpu::batch_build_verify_inputs_gpu(
                g.br_req_to_token, max_pos_, g.br_prefix_lens, g.br_cand_tokens,
                g.br_sp, g.br_active_b, B_pad, W, sliding_window_,
                swa_ring_pool_ ? g.br_swa_ring_bases : nullptr, swa_ring_stride_,
                g.dyn_tok_ids, g.dyn_pos, g.dyn_loc, g.dyn_loc_i32,
                swa_ring_pool_ ? g.dyn_swa_loc : nullptr,
                swa_ring_pool_ ? g.dyn_swa_loc_i32 : nullptr,
                g.dyn_kv_slots, g.dyn_kv_offsets, g.dyn_swa_slots, g.dyn_swa_offsets,
                g.dyn_q_offsets,
                (head_mode == 2) ? g.stoch_inv_t : nullptr,
                (head_mode == 2) ? g.stoch_draft_toks : nullptr,
                st, g.br_valid_rows, MASK_TOKEN_ID);

            // ================================================================
            // STAGE 1: 48-Layer Target Verify Forward (Wt5 Fused FP8-AR + Atomic V17 MoE + Wt4 SWA/FP8 KV!)
            // ================================================================
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, M, H_DIM, st);
            bool pend_dense = false, pend_moe = false, pend_moe_down = false, pend_moe_f16 = false;
            for (int lid = 0; lid < NUM_LAYERS; ++lid) {
                const bool is_dense = (lid == 0);
                const bool is_swa = (hybrid_pattern_[lid] == 1);
                const int nkv = is_swa ? nkv_swa_tp_ : nkv_full_tp_;
                const bool has_pending_ar = (pend_dense || pend_moe || pend_moe_down || pend_moe_f16);
                const int prev_aux_slot = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;
                const auto& lw = g.layers[lid];
                void* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
                void* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

                const bool fuse_swa = (use_persistent_b && is_swa);
                if (use_fp8_hi_qkv) {
                    if (has_pending_ar) {
                        PrefillArParams pf{};
                        for (int q = 0; q < tp_size_; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
                        pf.x = pend_dense ? g.dense_out
                                          : (pend_moe_f16 ? reinterpret_cast<const uint16_t*>(g.moe_v17_acc_f32) : g.moe_out_buf);
                        pf.out = nullptr; pf.resid = g.resid_a; pf.out_resid = g.resid_b; pf.gamma = lw.in_norm;
                        pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = tp_size_; pf.numel = M * H_DIM;
                        pf.mode = 2; pf.grid_wgs = pf_ar_wgs; pf.hidden = H_DIM; pf.eps = EPS;
                        pf.fused_op = 3; pf.in_is_f16_x4 = pend_moe_f16 ? 1 : 0;
                        pf.out_fp8 = g.pf_x_fp8; pf.out_fp8_s = g.pf_x_fp8_s;
                        if (use_aid_ar) { pf.routing_mode = 1; for (int x = 0; x < 8; ++x) pf.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x]; }
                        if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("mega fp8_hi moear failed");
                    } else {
                        (void)hipMemcpyAsync(g.resid_b, g.resid_a, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
                        gpu::rmsnorm_to_fp8_fnuz(g.resid_b, lw.in_norm, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, EPS, st);
                    }
                    if (prev_aux_slot >= 0) ops::capture_aux_slot(g.resid_b, g.aux_cat, prev_aux_slot, M, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M, lw.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 lw.wq_fp8, lw.wq_fp8_s, g.pf_qkv, st) != 0) {
                        throw std::runtime_error("mega fp8_hi qkv failed");
                    }
                    if (aql_->launch_rope_kv_ex(
                            g.pf_qkv, g.dyn_pos, is_swa ? g.cs_swa : g.cs_full,
                            (is_swa && swa_ring_pool_) ? g.dyn_swa_loc : g.dyn_loc,
                            g.q_buf, kc, vc, nullptr, nullptr, nullptr, M, nq_tp_, nkv, 64,
                            static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                            v_scale_, 1, kv_fp8_ ? 1 : 0, 1.0f, 1.0f, st) != 0) {
                        throw std::runtime_error("mega fp8_hi rope_kv failed");
                    }
                } else {
                    MoearQkvParams mq{};
                    for (int p = 0; p < tp_size_; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
                    if (has_pending_ar) {
                        mq.x_partial = pend_dense ? static_cast<const void*>(g.dense_out)
                                                  : (pend_moe_down ? static_cast<const void*>(g.moe_down_buf)
                                                                   : static_cast<const void*>(g.moe_out_buf));
                        mq.moe_ids = pend_moe_down ? static_cast<const void*>(g.moe_ids) : nullptr;
                        mq.skip_ar = 0;
                    } else {
                        mq.skip_ar = 1;
                    }
                    mq.resid = g.resid_a; mq.gamma = lw.in_norm; mq.res_out = g.resid_b;
                    mq.q_act = g.mq_q_act; mq.s_act = g.mq_s_act; mq.ss_buf = g.mq_ss_buf; mq.ch_ready = g.mq_ch_ready;
                    mq.wq_pack = lw.wq_p; mq.sq = lw.sq; mq.positions = g.dyn_pos;
                    mq.cos_sin_cache = is_swa ? g.cs_swa : g.cs_full;
                    mq.locations = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc : g.dyn_loc;
                    mq.q_out = g.q_buf; mq.k_cache = kc; mq.v_cache = vc; mq.ctl = g.mq_ctl;
                    mq.k_stride0 = nkv * HEAD_DIM; mq.v_stride0 = nkv * V_HEAD_DIM;
                    mq.rank = r; mq.tp = tp_size_; mq.M = M; mq.num_q_heads = nq_tp_; mq.num_kv_heads = nkv;
                    mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
                    mq.swa_mode = kv_fp8_ ? 2 : 0;
                    if (fuse_swa) {
                        mq.swa_out = g.attn_out; mq.swa_qo_indptr = g.dyn_q_offsets;
                        mq.swa_kv_indptr = g.dyn_swa_offsets; mq.swa_kv_indices = g.dyn_swa_slots;
                        mq.swa_sinks = lw.sink; mq.swa_bs = B_pad; mq.swa_max_q_len = W;
                        mq.swa_window = sliding_window_; mq.swa_sink_bf16 = 1;
                        mq.swa_append_extend_kv = 0; mq.swa_sm_scale = SM_SCALE_TARGET;
                        mq.swa_mode = 1 | (kv_fp8_ ? 2 : 0);
                    }
                    if (aql_->launch_moear_qkv(mq, st) != 0) throw std::runtime_error("mega moear_qkv failed");
                    if (prev_aux_slot >= 0) ops::capture_aux_slot(g.resid_b, g.aux_cat, prev_aux_slot, M, H_DIM, st);
                }

                if (!fuse_swa) {
                    VerifyAttnParams va{};
                    va.q = g.q_buf; va.k_cache = kc; va.v_cache = vc;
                    va.qo_indptr = g.dyn_q_offsets;
                    va.kv_indptr = is_swa ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                    va.kv_indices = is_swa ? g.dyn_swa_slots : g.dyn_kv_slots;
                    va.cache_loc = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc_i32 : g.dyn_loc_i32;
                    va.sinks = is_swa ? lw.sink : nullptr;
                    va.out = g.attn_out;
                    va.part_o = g.va_part_o; va.part_ml = g.va_part_ml;
                    va.k_stride0 = nkv * HEAD_DIM; va.v_stride0 = nkv * V_HEAD_DIM;
                    va.bs = B_pad; va.max_q_len = W; va.nq = nq_tp_; va.nkv = nkv;
                    va.sliding_window = is_swa ? sliding_window_ : -1;
                    va.num_splits = is_swa ? 1 : (B_pad <= 4 ? 152 : 304);
                    va.sink_bf16 = 1; va.append_extend_kv = 0; va.d_qk = HEAD_DIM; va.is_causal = 1;
                    va.sm_scale = SM_SCALE_TARGET; va.kv_fp8 = kv_fp8_ ? 1 : 0; va.k_scale_val = 1.0f; va.v_scale_val = 1.0f;
                    va.done_cnt = (B_pad <= 4) ? g.va_done_cnt : nullptr;
                    if (aql_->launch_verify_attn(va, st) != 0) throw std::runtime_error("mega verify_attn failed");
                }

                if (!is_dense && use_persistent_b) {
                    PersistentLayerParams pl{};
                    for (int p = 0; p < tp_size_; ++p) pl.ipc[p] = xo_ipc_ptrs_[p];
                    pl.attn_out = g.attn_out; pl.wo_pack = lw.wo_p; pl.wo_scale = lw.wo_s;
                    pl.resid = g.resid_b; pl.gamma = lw.post_norm; pl.res_out = g.resid_a; pl.norm_out = g.norm_buf;
                    pl.ss_buf = g.xo_ss_buf; pl.ss_tag = g.xo_ss_tag; pl.ctl = g.xo_ctl;
                    pl.router_part = g.xo_router_part; pl.router_flags = g.xo_router_flags;
                    pl.router_w = lw.router_w_p; pl.router_bias = lw.router_b;
                    pl.ids = g.moe_ids; pl.tw = g.moe_tw;
                    pl.xq_eo = g.moe_xq_v14; pl.xs_eo = g.moe_xs_v14;
                    pl.w13_p = lw.w13_v14; pl.w2_p = lw.w2_v14;
                    pl.inter_q = g.moe_inter_q_v14; pl.inter_s = g.moe_inter_s_v14;
                    pl.down = g.moe_down_buf; pl.grp_exp = g.moe_grp_exp; pl.grp_cnt = g.moe_grp_cnt;
                    pl.grp_slots = g.moe_grp_slots; pl.num_grps = g.moe_num_grps; pl.pflags = g.pflags;
                    pl.rank = r; pl.tp = tp_size_; pl.M = M; pl.eps = EPS; pl.router_packed = 1;
                    pl.valid_rows = g.br_valid_rows;
                    if (aql_->launch_persistent_layer(pl, st) != 0) throw std::runtime_error("mega persistent_layer failed");
                    pend_dense = false; pend_moe = false; pend_moe_down = true; pend_moe_f16 = false;
                } else {
                    bool moe_xq_ready = false;
                    bool dense_fp8_ready = false;
                    if (use_fp8_hi_o) {
                        gpu::quant_per_token_fp8_fnuz(g.attn_out, g.pf_x_fp8, g.pf_x_fp8_s, M, o_proj_k_tp_, st);
                        if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, o_proj_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                     lw.wo_fp8, lw.wo_fp8_s, g.pf_o_tmp, st) != 0) {
                            throw std::runtime_error("mega fp8_hi o_proj failed");
                        }
                        PrefillArParams pf{};
                        for (int q = 0; q < tp_size_; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
                        pf.x = g.pf_o_tmp; pf.out = g.norm_buf; pf.resid = g.resid_b; pf.out_resid = g.resid_a;
                        pf.gamma = lw.post_norm; pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = tp_size_; pf.numel = M * H_DIM;
                        pf.mode = 2; pf.grid_wgs = pf_ar_wgs; pf.hidden = H_DIM; pf.eps = EPS;
                        if (is_dense && M > 144) {
                            pf.fused_op = 3; pf.out_fp8 = g.pf_x_fp8; pf.out_fp8_s = g.pf_x_fp8_s;
                            dense_fp8_ready = true;
                        } else if (!is_dense) {
                            pf.fused_op = 4; pf.out_fp8 = g.moe_xq_v17; pf.out_fp8_s = g.moe_xs_v17;
                            moe_xq_ready = true;
                        } else {
                            pf.fused_op = 2;
                        }
                        if (use_aid_ar) { pf.routing_mode = 1; for (int x = 0; x < 8; ++x) pf.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x]; }
                        if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("mega fp8_hi o_ar failed");
                    } else {
                        XgpuOParams xo{};
                        for (int p = 0; p < tp_size_; ++p) xo.ipc[p] = xo_ipc_ptrs_[p];
                        xo.attn_out = g.attn_out; xo.w_pack = lw.wo_p; xo.w_scale = lw.wo_s;
                        xo.resid = g.resid_b; xo.gamma = lw.post_norm; xo.res_out = g.resid_a; xo.norm_out = g.norm_buf;
                        xo.ss_buf = g.xo_ss_buf; xo.ss_tag = g.xo_ss_tag; xo.ctl = g.xo_ctl;
                        xo.rank = r; xo.tp = tp_size_; xo.M = M; xo.eps = EPS;
                        if (aql_->launch_xgpu_o(xo, st) != 0) throw std::runtime_error("mega xgpu_o failed");
                    }

                    if (is_dense) {
                        if (M <= 144) {
                            DenseMlpParams dm{g.norm_buf, lw.w13_p, lw.s13, lw.w2_p, lw.s2,
                                                  g.dm_xq, g.dm_xs, g.dm_inter, g.dm_aq, g.dm_as, g.dense_out, M};
                            if (aql_->launch_dense_mlp(dm, st) != 0) throw std::runtime_error("mega dense_mlp failed");
                        } else {
                            if (!dense_fp8_ready) {
                                gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, st);
                            }
                            if (aql_->gemm_fp8_scaled_nt(r, M, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                         lw.gu_fp8, lw.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
                                throw std::runtime_error("mega dense gu fp8 failed");
                            }
                            gpu::silu_mul_to_fp8_fnuz(g.dense_gu_tmp, g.pf_x_fp8, g.pf_x_fp8_s, M, dense_inter_tp_, st);
                            if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                         lw.dn_fp8, lw.dn_fp8_s, g.dense_out, st) != 0) {
                                throw std::runtime_error("mega dense dn fp8 failed");
                            }
                        }
                        pend_dense = true; pend_moe = false; pend_moe_down = false; pend_moe_f16 = false;
                    } else {
                        V17MoeParams v17{};
                        v17.x = g.norm_buf; v17.router_w = lw.router_w; v17.router_bias = lw.router_b;
                        v17.ids = g.moe_ids; v17.tw = g.moe_tw; v17.router_part = g.moe_router_part;
                        v17.xq_eo = g.moe_xq_v17; v17.xs_eo = g.moe_xs_v17;
                        v17.w13_p = lw.w13_v14; v17.w2_p = lw.w2_v14;
                        v17.inter_q = g.moe_inter_q_v17; v17.inter_s = g.moe_inter_s_v17;
                        v17.down = g.moe_down_buf; v17.out = g.moe_out_buf;
                        v17.sorted_slots = g.moe_v17_sorted_slots; v17.tile_exp = g.moe_v17_tile_exp;
                        v17.tile_beg = g.moe_v17_tile_beg; v17.tile_cnt = g.moe_v17_tile_cnt;
                        v17.exp_cnt = g.moe_v17_exp_cnt; v17.exp_off = g.moe_v17_exp_off; v17.num_tiles = g.moe_v17_num_tiles;
                        v17.M = M; v17.with_router = 1; v17.v16_pair = 1; v17.max_tiles = max_t;
                        v17.ep_start = 0; v17.ep_end = NUM_EXPERTS;
                        const bool use_f16_direct = (use_fp8_hi_qkv && M >= 24);
                        v17.atomic_mode = use_f16_direct ? 4 : ((M >= 24) ? 3 : 0);
                        v17.acc_f32 = g.moe_v17_acc_f32;
                        v17.skip_quant_x = moe_xq_ready ? 1 : 0;
                        v17.valid_rows = g.br_valid_rows;
                        if (aql_->launch_moe_v17(v17, st) != 0) throw std::runtime_error("mega moe_v17 failed");
                        if (lid == NUM_LAYERS - 1 && r == 0) {
                            gpu::accumulate_expert_affinity_gpu(
                                g.moe_ids, g.dyn_q_offsets, B_pad, W, TOPK, NUM_EXPERTS,
                                /*ep_size=*/tp_size_, g.br_ep_hist, g.br_hot_mask, st);
                        }
                        pend_dense = false; pend_moe = !use_f16_direct; pend_moe_down = false; pend_moe_f16 = use_f16_direct;
                    }
                }
            }
            if (pend_moe_down) {
                gpu::moe_topk8_reduce_bf16(g.moe_down_buf, g.moe_ids, g.moe_out_buf, M, H_DIM, st);
            }
            const int ar_wgs = (M <= 16) ? 16 : (M <= 128 ? 32 : 64);
            PrefillArParams pf{};
            for (int q = 0; q < tp_size_; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
            pf.x = pend_moe_f16 ? reinterpret_cast<const uint16_t*>(g.moe_v17_acc_f32) : g.moe_out_buf;
            pf.out = g.resid_a; pf.resid = g.resid_a; pf.out_resid = g.resid_a;
            pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = tp_size_; pf.numel = M * H_DIM;
            pf.mode = 0; pf.grid_wgs = ar_wgs; pf.hidden = H_DIM; pf.eps = EPS;
            pf.fused_op = 1; pf.in_is_f16_x4 = pend_moe_f16 ? 1 : 0;
            if (use_aid_ar) { pf.routing_mode = 1; for (int x = 0; x < 8; ++x) pf.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x]; }
            if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("mega final prefill_ar failed");
            const int final_aux = aux_slot_for_layer(NUM_LAYERS - 1);
            if (final_aux >= 0) ops::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M, H_DIM, st);
            gpu::rmsnorm_bf16(g.resid_a, g.final_norm, g.norm_buf, M, H_DIM, EPS, st);
            if (head_mode == 1) {
                if (M <= 64) {
                    DraftHeadParams vhp{};
                    for (int p = 0; p < tp_size_; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
                    vhp.hidden = g.norm_buf; vhp.select_index = nullptr;
                    vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
                    vhp.part = g.vdh_part; vhp.topk_index = g.batch_df_next; vhp.ctl = g.vdh_ctl;
                    vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
                    vhp.rank = r; vhp.tp = tp_size_; vhp.bs = M; vhp.topk = 1;
                    if (aql_->launch_draft_head(vhp, st) != 0) throw std::runtime_error("mega verify draft_head failed");
                } else {
                    if (aql_->gemm_bf16_nt(r, M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_bf16_logits, st) != 0)
                        gpu::gemm_bf16_nt(aql_->lane_blas(r, eff_lane), M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_bf16_logits);
                    gpu::shard_argmax_bf16(g.lm_bf16_logits, r * g.shard_rows, g.shard_rows, M,
                                           g.argmax_vals, g.argmax_ids, st);
                }
            } else {
                if (aql_->gemm_bf16_nt(r, M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_bf16_logits, st) != 0)
                    gpu::gemm_bf16_nt(aql_->lane_blas(r, eff_lane), M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_bf16_logits);
                gpu::shard_topk64_lse_bf16(
                    g.lm_bf16_logits, g.stoch_inv_t, g.stoch_draft_toks,
                    r * g.shard_rows, g.shard_rows, M,
                    g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats, st);
            }

            // ================================================================
            // STAGE 2: GPU-Side TP Verify / Stochastic Rejection Sampling + Advance
            // ================================================================
            gpu::tp_verify_reject_advance_gpu(
                br_ipc_ptrs_, tp_size_,
                g.br_ctl, r, B_pad, W, head_mode, g.br_active_b,
                g.batch_df_next, g.argmax_vals, g.argmax_ids,
                g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats,
                g.br_req_to_token, max_pos_, g.br_prefix_lens, g.br_cand_tokens, g.br_sp,
                g.dyn_pos, g.dyn_loc,
                g.batch_df_pos, g.batch_df_loc, g.batch_df_loc_i32, g.batch_df_sel_idx,
                g.br_step_idx, g.br_ring_acc_lens, g.br_ring_tokens, st, g.dyn_q_offsets);

            // ================================================================
            // STAGE 3: Captured In-Graph Materialize DFlash Context KV (Wt5 FP8 + fused_op=3!)
            // ================================================================
            if (M <= 16) {
                XgpuOParams fcp{};
                for (int p = 0; p < tp_size_; ++p) fcp.ipc[p] = xo_ipc_ptrs_[p];
                fcp.attn_out = g.aux_cat; fcp.w_pack = g.df_fc_p; fcp.gamma = g.df_hnorm;
                fcp.norm_out = g.df_ctx_h; fcp.ss_buf = g.xo_ss_buf; fcp.ss_tag = g.xo_ss_tag; fcp.ctl = g.xo_ctl;
                fcp.rank = r; fcp.tp = tp_size_; fcp.M = M; fcp.eps = EPS;
                if (aql_->launch_fc5120(fcp, st) != 0) throw std::runtime_error("mega launch_fc5120 failed");
                if (aql_->launch_draft_linear_k4096(g.df_ctx_h, g.df_flat_kv_p, g.df_flat_kv, M, df_flat_kv_n_tp_, st) != 0) {
                    throw std::runtime_error("mega launch_draft_linear_k4096 failed");
                }
            } else {
                if (M >= 24) {
                    gpu::quant_per_token_fp8_fnuz_strided(
                        g.aux_cat + r * df_fc_k_tp_, 5 * H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, M, df_fc_k_tp_, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, df_fc_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 g.df_fc_fp8, g.df_fc_fp8_s, g.dense_out, st) != 0) {
                        throw std::runtime_error("mega dflash fc fp8 failed");
                    }
                } else {
                    const float alpha = 1.0f, beta = 0.0f;
                    rocblas_gemm_ex(
                        aql_->lane_blas(r, eff_lane), rocblas_operation_transpose, rocblas_operation_none,
                        H_DIM, M, df_fc_k_tp_, &alpha,
                        g.df_fc_bf16, rocblas_datatype_bf16_r, df_fc_k_tp_,
                        g.aux_cat + r * df_fc_k_tp_, rocblas_datatype_bf16_r, 5 * H_DIM,
                        &beta,
                        g.dense_out, rocblas_datatype_bf16_r, H_DIM,
                        g.dense_out, rocblas_datatype_bf16_r, H_DIM,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                }
                PrefillArParams par{};
                for (int q = 0; q < tp_size_; ++q) par.ipc[q] = pfar_ipc_ptrs_[q];
                par.x = g.dense_out; par.out = nullptr; par.resid = nullptr; par.out_resid = nullptr;
                par.gamma = g.df_hnorm;
                par.ctl = g.pfar_ctl; par.rank = r; par.tp = tp_size_; par.numel = M * H_DIM;
                par.mode = (M >= 64) ? 2 : 0; par.grid_wgs = pf_ar_wgs; par.hidden = H_DIM; par.eps = EPS;
                par.fused_op = 3; par.out_fp8 = g.pf_x_fp8; par.out_fp8_s = g.pf_x_fp8_s;
                if (use_aid_ar) { par.routing_mode = 1; for (int x = 0; x < 8; ++x) par.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x]; }
                if (aql_->launch_prefill_ar(par, st) != 0) throw std::runtime_error("mega dflash fc ar failed");
                if (aql_->gemm_fp8_scaled_nt(r, M, df_flat_kv_n_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                             g.df_flat_kv_fp8, g.df_flat_kv_fp8_s, g.df_flat_kv, st) != 0) {
                    throw std::runtime_error("mega dflash flat_kv fp8 failed");
                }
            }
            {
                const uint16_t* kn5[5];
                uint16_t* kc5[5];
                uint16_t* vc5[5];
                for (int i = 0; i < 5; ++i) {
                    kn5[i] = g.df_layers[i].k_norm;
                    kc5[i] = g.df_k[i];
                    vc5[i] = g.df_v[i];
                }
                ops::dflash_ctx_kv_scatter(
                    g.df_flat_kv, kn5, g.cs_swa, g.dyn_pos, g.dyn_loc, kc5, vc5,
                    nkv_df_tp_ * 128, nkv_df_tp_ * 128, M, EPS, DFLASH_V_SCALE, st, nkv_df_tp_);
            }

            // ================================================================
            // STAGE 4: Build DFlash Inputs + 5-Layer DFlash Draft Forward (Wt5 Fused FP8!)
            // ================================================================
            gpu::batch_build_draft_inputs_gpu(
                g.br_req_to_token, max_pos_, g.br_prefix_lens, g.br_cand_tokens,
                g.br_active_b, B_pad, W, MASK_TOKEN_ID,
                g.dyn_tok_ids, g.dyn_kv_slots, g.dyn_kv_offsets, g.dyn_q_offsets, st);

            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.df_emb, M, H_DIM, st);
            bool df_h_fp8_ready = false;
            if (M <= 16) {
                gpu::rmsnorm_bf16(g.df_emb, g.df_layers[0].in_norm, g.df_h, M, H_DIM, EPS, st);
            } else {
                gpu::rmsnorm_to_fp8_fnuz(g.df_emb, g.df_layers[0].in_norm, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, EPS, st);
                df_h_fp8_ready = true;
            }
            for (int di = 0; di < 5; ++di) {
                const auto& dl = g.df_layers[di];
                if (M <= 16) {
                    DraftQkvArgs dqkv{};
                    dqkv.x = g.df_h; dqkv.w_pack = dl.qkv_p; dqkv.q_weight = dl.q_norm; dqkv.k_weight = dl.k_norm;
                    dqkv.cos_sin_cache = g.cs_swa; dqkv.positions = g.batch_df_pos; dqkv.kv_loc = g.batch_df_loc;
                    dqkv.q_out = g.df_q; dqkv.k_cache = g.df_k[di]; dqkv.v_cache = g.df_v[di];
                    dqkv.head_buf = g.xo_qkv_head_buf; dqkv.cnt = g.xo_qkv_cnt;
                    dqkv.M = M; dqkv.NHQ = nq_tp_; dqkv.NHK = nkv_df_tp_; dqkv.rotary_dim = 64; dqkv.eps = EPS;
                    dqkv.q_stride_tok = nq_tp_ * 128; dqkv.q_stride_head = 128;
                    dqkv.k_stride_tok = nkv_df_tp_ * 128; dqkv.k_stride_head = 128;
                    dqkv.v_stride_tok = nkv_df_tp_ * 128; dqkv.v_stride_head = 128;
                    dqkv.bf16_table = 1; dqkv.pos_i64 = 1; dqkv.loc_i64 = 1;
                    if (aql_->launch_draft_qkv_rope_kv(dqkv, st) != 0) throw std::runtime_error("mega draft_qkv failed");
                } else {
                    if (!df_h_fp8_ready) {
                        gpu::quant_per_token_fp8_fnuz(g.df_h, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, st);
                    }
                    if (aql_->gemm_fp8_scaled_nt(r, M, df_qkv_n_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.qkv_fp8, dl.qkv_fp8_s, g.df_qkv_tmp, st) != 0) {
                        throw std::runtime_error("mega dflash qkv fp8 failed");
                    }
                    ops::dflash_qkv_norm_rope_kv(
                        g.df_qkv_tmp, dl.q_norm, dl.k_norm, g.cs_swa,
                        g.batch_df_pos, g.batch_df_loc, g.df_q, g.df_k[di], g.df_v[di],
                        M, nq_tp_, nkv_df_tp_, EPS, 1.0f, st);
                }
                df_h_fp8_ready = false;

                VerifyAttnParams dva{};
                dva.q = g.df_q; dva.k_cache = g.df_k[di]; dva.v_cache = g.df_v[di];
                dva.qo_indptr = g.dyn_q_offsets; dva.kv_indptr = g.dyn_kv_offsets; dva.kv_indices = g.dyn_kv_slots;
                dva.cache_loc = g.batch_df_loc_i32; dva.sinks = dl.sink; dva.out = g.df_attn;
                dva.part_o = g.va_part_o; dva.part_ml = g.va_part_ml;
                dva.k_stride0 = nkv_df_tp_ * 128; dva.v_stride0 = nkv_df_tp_ * 128;
                dva.bs = B_pad; dva.max_q_len = W; dva.nq = nq_tp_; dva.nkv = nkv_df_tp_; dva.sliding_window = -1;
                dva.num_splits = (B_pad == 1) ? 33 : (B_pad <= 4 ? B_pad * 17 : (B_pad <= 8 ? B_pad * 9 : 304));
                dva.sink_bf16 = 1; dva.append_extend_kv = 1; dva.d_qk = 128; dva.is_causal = 0;
                dva.sm_scale = SM_SCALE_DFLASH; dva.k_scale_val = 1.0f; dva.v_scale_val = 1.0f;
                dva.done_cnt = (B_pad <= 4) ? g.va_done_cnt : nullptr;
                if (aql_->launch_verify_attn(dva, st) != 0) throw std::runtime_error("mega dflash verify_attn failed");

                bool df_mlp_fp8_ready = false;
                if (M >= 64) {
                    gpu::quant_per_token_fp8_fnuz(g.df_attn, g.pf_x_fp8, g.pf_x_fp8_s, M, o_proj_k_tp_, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, o_proj_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.o_fp8, dl.o_fp8_s, g.pf_o_tmp, st) != 0) {
                        throw std::runtime_error("mega dflash o_proj fp8 failed");
                    }
                    PrefillArParams po{};
                    for (int q = 0; q < tp_size_; ++q) po.ipc[q] = pfar_ipc_ptrs_[q];
                    po.x = g.pf_o_tmp; po.out = (M > 64) ? nullptr : g.df_h;
                    po.resid = g.df_emb; po.out_resid = g.df_res;
                    po.gamma = dl.post_norm; po.ctl = g.pfar_ctl; po.rank = r; po.tp = tp_size_; po.numel = M * H_DIM;
                    po.mode = 2; po.grid_wgs = pf_ar_wgs; po.hidden = H_DIM; po.eps = EPS;
                    if (M > 64) {
                        po.fused_op = 3; po.out_fp8 = g.pf_x_fp8; po.out_fp8_s = g.pf_x_fp8_s;
                        df_mlp_fp8_ready = true;
                    } else {
                        po.fused_op = 2;
                    }
                    if (use_aid_ar) { po.routing_mode = 1; for (int x = 0; x < 8; ++x) po.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x]; }
                    if (aql_->launch_prefill_ar(po, st) != 0) throw std::runtime_error("mega dflash o_ar failed");
                } else {
                    XgpuOParams dxo{};
                    for (int p = 0; p < tp_size_; ++p) dxo.ipc[p] = xo_ipc_ptrs_[p];
                    dxo.attn_out = g.df_attn; dxo.w_pack = dl.o_p; dxo.w_scale = dl.o_s;
                    dxo.resid = g.df_emb; dxo.gamma = dl.post_norm; dxo.res_out = g.df_res; dxo.norm_out = g.df_h;
                    dxo.ss_buf = g.xo_ss_buf; dxo.ss_tag = g.xo_ss_tag; dxo.ctl = g.xo_ctl;
                    dxo.rank = r; dxo.tp = tp_size_; dxo.M = M; dxo.eps = EPS;
                    if (aql_->launch_xgpu_o(dxo, st) != 0) throw std::runtime_error("mega dflash xgpu_o failed");
                }

                const bool has_next = (di < 4);
                if (M <= 64) {
                    DraftMlpFp8Params dfm{};
                    for (int p = 0; p < tp_size_; ++p) dfm.ipc[p] = xo_ipc_ptrs_[p];
                    dfm.x = g.df_h; dfm.w13_pack = dl.w13_p; dfm.s13 = dl.s13; dfm.w2_pack = dl.w2_p; dfm.s2 = dl.s2;
                    dfm.resid = g.df_res; dfm.gamma = has_next ? g.df_layers[di + 1].in_norm : nullptr;
                    dfm.res_out = g.df_emb; dfm.norm_out = has_next ? g.df_h : nullptr;
                    dfm.xq = g.dfm_xq; dfm.xs = g.dfm_xs; dfm.inter = g.dfm_inter; dfm.aq = g.dfm_aq; dfm.as_ = g.dfm_as;
                    dfm.rdy_x = g.dfm_rdy_x; dfm.rdy_inter = g.dfm_rdy_inter; dfm.rdy_a = g.dfm_rdy_a;
                    dfm.ss_buf = g.xo_ss_buf; dfm.ss_tag = g.xo_ss_tag; dfm.ctl = g.xo_ctl;
                    dfm.rank = r; dfm.tp = tp_size_; dfm.M = M; dfm.eps = EPS;
                    if (aql_->launch_draft_mlp_fp8(dfm, st) != 0) throw std::runtime_error("mega draft_mlp_fp8 failed");
                } else {
                    if (!df_mlp_fp8_ready) {
                        gpu::quant_per_token_fp8_fnuz(g.df_h, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, st);
                    }
                    if (aql_->gemm_fp8_scaled_nt(r, M, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.gu_fp8, dl.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
                        throw std::runtime_error("mega dflash gu fp8 failed");
                    }
                    gpu::silu_mul_to_fp8_fnuz(g.dense_gu_tmp, g.pf_x_fp8, g.pf_x_fp8_s, M, dense_inter_tp_, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.dn_fp8, dl.dn_fp8_s, g.pf_o_tmp, st) != 0) {
                        throw std::runtime_error("mega dflash dn fp8 failed");
                    }
                    PrefillArParams p{};
                    for (int q = 0; q < tp_size_; ++q) p.ipc[q] = pfar_ipc_ptrs_[q];
                    p.x = g.pf_o_tmp; p.out = has_next ? nullptr : g.df_emb;
                    p.resid = g.df_res; p.out_resid = g.df_emb;
                    p.gamma = has_next ? g.df_layers[di + 1].in_norm : nullptr;
                    p.ctl = g.pfar_ctl; p.rank = r; p.tp = tp_size_; p.numel = M * H_DIM;
                    p.mode = 2; p.grid_wgs = pf_ar_wgs; p.hidden = H_DIM; p.eps = EPS;
                    if (has_next) {
                        p.fused_op = 3; p.out_fp8 = g.pf_x_fp8; p.out_fp8_s = g.pf_x_fp8_s;
                        df_h_fp8_ready = true;
                    } else {
                        p.fused_op = 1;
                    }
                    if (use_aid_ar) { p.routing_mode = 1; for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x]; }
                    if (aql_->launch_prefill_ar(p, st) != 0) throw std::runtime_error("mega dflash prefill_ar failed");
                }
            }
            if (n_sel <= 96) {
                gpu::rmsnorm_bf16(g.df_emb, g.df_norm, g.df_h, M, H_DIM, EPS, st);
                DraftHeadParams dhp{};
                for (int p = 0; p < tp_size_; ++p) dhp.ipc[p] = dh_ipc_ptrs_[p];
                dhp.hidden = g.df_h; dhp.select_index = g.batch_df_sel_idx;
                dhp.w_pack = g.lm_i8_pack; dhp.w_scale = g.lm_i8_scale;
                dhp.part = g.dh_part; dhp.topk_index = g.batch_df_next; dhp.ctl = g.dh_ctl;
                dhp.shard_rows = g.shard_rows; dhp.nvb = g.nvb; dhp.nvalid = g.shard_rows;
                dhp.rank = r; dhp.tp = tp_size_; dhp.bs = n_sel; dhp.topk = 1;
                if (aql_->launch_draft_head(dhp, st) != 0) throw std::runtime_error("mega draft_head failed");
            } else {
                gpu::rmsnorm_to_fp8_fnuz(g.df_emb, g.df_norm, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, EPS, st);
                if (aql_->gemm_fp8_scaled_nt(r, M, g.shard_rows, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                             g.lm_fp8, g.lm_fp8_s, g.lm_bf16_logits, st) != 0) {
                    throw std::runtime_error("mega dflash fp8 lm_head failed");
                }
                gpu::shard_argmax_bf16(g.lm_bf16_logits, r * g.shard_rows, g.shard_rows, M,
                                       g.argmax_vals, g.argmax_ids, st);
            }

            // ================================================================
            // STAGE 5: GPU-Side Post-Draft Merge + Advance cand_tokens for step t+1!
            // ================================================================
            gpu::tp_draft_post_advance_gpu(
                br_ipc_ptrs_, tp_size_,
                g.br_ctl, r, B_pad, W, (n_sel <= 96), g.br_active_b,
                g.batch_df_next, g.argmax_vals, g.argmax_ids,
                g.br_cand_tokens, g.br_sp, g.br_step_idx, g.br_final_drafts, st);
            if (is_spatial_exp && aql_->decode_gate_flag(r) != nullptr) {
                gpu::decode_gate_set(aql_->decode_gate_flag(r), 0u, st);
            }
        }
    };

    if (!slot.captured) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->lane_stream(r, eff_lane);
            auto& g = gpus_[r];
            const auto& l0 = g.layers[0];
            const auto& l1 = g.layers[1];
            const auto& dl = g.df_layers[0];
            if (M >= env_fp8_qkv_min) {
                (void)aql_->gemm_fp8_scaled_nt(r, M, l0.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l0.wq_fp8, l0.wq_fp8_s, g.pf_qkv, st);
                (void)aql_->gemm_fp8_scaled_nt(r, M, l1.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l1.wq_fp8, l1.wq_fp8_s, g.pf_qkv, st);
            }
            if (M >= env_fp8_min) {
                (void)aql_->gemm_fp8_scaled_nt(r, M, H_DIM, o_proj_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s, l0.wo_fp8, l0.wo_fp8_s, g.pf_o_tmp, st);
            }
            if (M > 144) {
                (void)aql_->gemm_fp8_scaled_nt(r, M, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l0.gu_fp8, l0.gu_fp8_s, g.dense_gu_tmp, st);
                (void)aql_->gemm_fp8_scaled_nt(r, M, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s, l0.dn_fp8, l0.dn_fp8_s, g.dense_out, st);
            }
            if (head_mode == 2 || (head_mode == 1 && M > 64)) {
                if (aql_->gemm_bf16_nt(r, M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_bf16_logits, st) != 0)
                    gpu::gemm_bf16_nt(aql_->lane_blas(r, eff_lane), M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_bf16_logits);
            }
            if (M > 16) {
                if (M >= 24) {
                    (void)aql_->gemm_fp8_scaled_nt(r, M, H_DIM, df_fc_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s, g.df_fc_fp8, g.df_fc_fp8_s, g.dense_out, st);
                } else {
                    const float alpha = 1.0f, beta = 0.0f;
                    rocblas_gemm_ex(
                        aql_->lane_blas(r, eff_lane), rocblas_operation_transpose, rocblas_operation_none,
                        H_DIM, M, df_fc_k_tp_, &alpha,
                        g.df_fc_bf16, rocblas_datatype_bf16_r, df_fc_k_tp_,
                        g.aux_cat + r * df_fc_k_tp_, rocblas_datatype_bf16_r, 5 * H_DIM,
                        &beta,
                        g.dense_out, rocblas_datatype_bf16_r, H_DIM,
                        g.dense_out, rocblas_datatype_bf16_r, H_DIM,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                }
                (void)aql_->gemm_fp8_scaled_nt(r, M, df_flat_kv_n_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, g.df_flat_kv_fp8, g.df_flat_kv_fp8_s, g.df_flat_kv, st);
                (void)aql_->gemm_fp8_scaled_nt(r, M, df_qkv_n_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, dl.qkv_fp8, dl.qkv_fp8_s, g.df_qkv_tmp, st);
            }
            if (M >= 64) {
                (void)aql_->gemm_fp8_scaled_nt(r, M, H_DIM, o_proj_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s, dl.o_fp8, dl.o_fp8_s, g.pf_o_tmp, st);
            }
            if (M > 64) {
                (void)aql_->gemm_fp8_scaled_nt(r, M, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, dl.gu_fp8, dl.gu_fp8_s, g.dense_gu_tmp, st);
                (void)aql_->gemm_fp8_scaled_nt(r, M, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s, dl.dn_fp8, dl.dn_fp8_s, g.pf_o_tmp, st);
            }
            if (n_sel > 96) {
                (void)aql_->gemm_fp8_scaled_nt(r, M, g.shard_rows, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, g.lm_fp8, g.lm_fp8_s, g.lm_bf16_logits, st);
            }
            (void)hipStreamSynchronize(st);
        }
        bool ok = true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->lane_stream(r, eff_lane);
            (void)hipStreamSynchronize(st);
            hipError_t e_beg = hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed);
            if (e_beg != hipSuccess) {
                std::fprintf(stderr, "[laminar] MEGA capture begin failed B=%d W=%d M=%d hm=%d r=%d: %s\n",
                             B_pad, W, M, head_mode, r, hipGetErrorString(e_beg));
                ok = false; break;
            }
            emit_body(r);
            hipError_t e_end = hipStreamEndCapture(st, &slot.graph[r]);
            hipError_t e_ins = (e_end == hipSuccess && slot.graph[r])
                                   ? hipGraphInstantiate(&slot.exec[r], slot.graph[r], nullptr, nullptr, 0)
                                   : e_end;
            if (e_end != hipSuccess || !slot.graph[r] || e_ins != hipSuccess) {
                std::fprintf(stderr, "[laminar] MEGA capture end/inst failed B=%d W=%d M=%d hm=%d r=%d: end=%s inst=%s\n",
                             B_pad, W, M, head_mode, r, hipGetErrorString(e_end), hipGetErrorString(e_ins));
                ok = false; break;
            }
        }
        if (ok) {
            slot.captured = true;
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipGraphLaunch(slot.exec[r], aql_->lane_stream(r, eff_lane));
    }
}

void MiMoV2ModelPackage::sync_dp4_resident_batch_state(
    const std::array<std::vector<GenerationRequest*>, kMaxGpus>& rank_reqs,
    const ElasticSpecPlan* elastic_plan,
    const std::unordered_map<const GenerationRequest*, int>& req_to_idx) {
    *pinned_batch_.step_zero = 0;
    for (int r = 0; r < tp_size_; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        bool need_meta_upload = (Br != dp4_resident_active_b_[r]);
        std::vector<int> up_b, up_off, up_len;
        up_b.reserve(Br); up_off.reserve(Br); up_len.reserve(Br);

        int32_t* p_pref = pinned_batch_.prefix_lens + r * 64;
        int32_t* p_swa = pinned_batch_.swa_ring_bases + r * 64;
        int32_t* p_cand = pinned_batch_.cand_tokens + r * 64 * 8;
        gpu::GpuSamplingParam* p_sp = pinned_batch_.sp + r * 64;

        for (int b = 0; b < Br; ++b) {
            auto* req = rank_reqs[r][b];
            auto& slot = dp4_resident_slots_[r][b];
            const int pref = req->total_len() - 1;
            const int32_t last_tok = req->output_token_ids.back();
            const int kv_len = std::min(max_pos_, static_cast<int>(req->kv_slot_ids.size()));
            const bool same_req = (slot.request_id == req->request_id);
            if (!same_req) {
                slot.request_id = req->request_id;
                slot.uploaded_kv_slots = 0;
                slot.gpu_synced = false;
                uint64_t seed_val = req->sampling.seed.value_or(
                    (0x9E3779B97F4A7C15ULL * (next_rng_stream_id_++)) ^
                    static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
                slot.rng_key0 = static_cast<uint32_t>(seed_val & 0xffffffffu);
                slot.rng_key1 = static_cast<uint32_t>(seed_val >> 32);
                slot.rng_ctr = 0u;
            }
            if (kv_len > slot.uploaded_kv_slots) {
                up_b.push_back(b);
                up_off.push_back(slot.uploaded_kv_slots);
                up_len.push_back(kv_len - slot.uploaded_kv_slots);
                slot.uploaded_kv_slots = kv_len;
            }
            if (!slot.gpu_synced || slot.expected_prefix_len != pref || slot.expected_last_tok != last_tok) {
                need_meta_upload = true;
            }
            p_pref[b] = pref;
            p_swa[b] = (swa_ring_pool_ && req->swa_ring_slot >= 0) ? (1 + req->swa_ring_slot * swa_ring_stride_) : -1;
            p_cand[b * 8 + 0] = last_tok;
            const int avail_d = static_cast<int>(req->pending_draft_tokens.size());
            const bool has_draft = (avail_d >= 1);
            for (int j = 0; j < 7; ++j) {
                p_cand[b * 8 + 1 + j] = (j < avail_d) ? req->pending_draft_tokens[j] : static_cast<int32_t>(MASK_TOKEN_ID);
            }
            gpu::GpuSamplingParam gp{};
            gp.inv_temp = req->sampling.is_greedy() ? 1.0f : (1.0f / std::max(req->sampling.temperature, 1e-5f));
            gp.top_p = req->sampling.top_p;
            gp.min_p = req->sampling.min_p;
            gp.top_k = req->sampling.top_k;
            gp.rng_key0 = slot.rng_key0;
            gp.rng_key1 = slot.rng_key1;
            gp.rng_ctr = slot.rng_ctr;
            uint32_t req_w_bits = 0u;
            if (cfg_.enable_elastic_spec && elastic_plan) {
                auto it = req_to_idx.find(req);
                if (it != req_to_idx.end() && it->second < static_cast<int>(elastic_plan->req_w.size())) {
                    int rw = std::clamp(elastic_plan->req_w[it->second], 2, 8);
                    req_w_bits = (static_cast<uint32_t>(rw) << 8) | 4u;
                }
            }
            gp.flags = (req->sampling.is_greedy() ? 1u : 0u) | (has_draft ? 2u : 0u) | req_w_bits;
            p_sp[b] = gp;
        }
        for (int b = Br; b < 64; ++b) {
            dp4_resident_slots_[r][b].request_id.clear();
            dp4_resident_slots_[r][b].uploaded_kv_slots = 0;
            dp4_resident_slots_[r][b].gpu_synced = false;
        }
        pinned_batch_.active_b[r] = Br;
        dp4_resident_active_b_[r] = Br;

        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        const size_t stage_cap_r = pinned_batch_.slot_stage_cap / tp_size_;
        const size_t stage_base = static_cast<size_t>(r) * stage_cap_r;
        size_t stage_off = 0;
        for (size_t idx = 0; idx < up_b.size(); ++idx) {
            const int b = up_b[idx];
            const int off = up_off[idx];
            const int len = up_len[idx];
            if (stage_off + static_cast<size_t>(len) > stage_cap_r) {
                (void)hipStreamSynchronize(st);
                stage_off = 0;
            }
            int32_t* dst_stage = pinned_batch_.slot_stage + stage_base + stage_off;
            std::memcpy(dst_stage, rank_reqs[r][b]->kv_slot_ids.data() + off, static_cast<size_t>(len) * sizeof(int32_t));
            (void)hipMemcpyAsync(
                g.br_req_to_token + static_cast<size_t>(b) * max_pos_ + off,
                dst_stage, static_cast<size_t>(len) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            stage_off += static_cast<size_t>(len);
        }
        (void)hipMemcpyAsync(g.br_step_idx, pinned_batch_.step_zero, sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (need_meta_upload) {
            (void)hipMemcpyAsync(g.br_active_b, pinned_batch_.active_b + r, sizeof(int32_t), hipMemcpyHostToDevice, st);
            if (Br > 0) {
                (void)hipMemcpyAsync(g.br_prefix_lens, p_pref, static_cast<size_t>(Br) * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.br_swa_ring_bases, p_swa, static_cast<size_t>(Br) * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.br_cand_tokens, p_cand, static_cast<size_t>(Br) * 8 * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.br_sp, p_sp, static_cast<size_t>(Br) * sizeof(gpu::GpuSamplingParam), hipMemcpyHostToDevice, st);
            }
        }
    }
}

void MiMoV2ModelPackage::capture_or_launch_dp4_mega_step_graph(int B_local_pad, int block_size, int head_mode) {
    const int W = std::clamp(block_size, 2, 8);
    const int M_local = B_local_pad * W;
    const int M_global = tp_size_ * M_local;
    const int key = (B_local_pad * 32 + W) * 4 + head_mode;
    auto& slot = dp4_mega_step_graphs_[key];
    const int rmode = aql_->ep4_aid_routing_valid() ? 1 : 0;
    const int disp_grid = (tp_size_ == 8)
        ? ((M_local >= 192) ? 256 : 128)
        : std::min(256, tp_size_ * (M_local <= 32 ? 16 : (M_local >= 128 ? 64 : 32)));
    const int ep_ns = M_global * TOPK;
    const bool use_atomic_down = (M_global >= 512);  // Avoid per-slot ep4_down (only 1024 rows) for large batches.
    const bool use_fused_ep4 = (cfg_.enable_ep4_fp8_combine && M_global >= 256);
    const int ep_m_blk = (M_global >= 384) ? 64 : 16;
    const int ep_max_t = std::min(ep_ns, ep_experts_per_rank_ + ep_ns / ep_m_blk + 1);
    auto emit_body = [&](int r_only) {
        const int r0 = (r_only >= 0) ? r_only : 0;
        const int r1 = (r_only >= 0) ? (r_only + 1) : tp_size_;
        for (int r = r0; r < r1; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];

            gpu::batch_build_verify_inputs_gpu(
                g.br_req_to_token, max_pos_, g.br_prefix_lens, g.br_cand_tokens,
                g.br_sp, g.br_active_b, B_local_pad, W, sliding_window_,
                swa_ring_pool_ ? g.br_swa_ring_bases : nullptr, swa_ring_stride_,
                g.dyn_tok_ids, g.dyn_pos, g.dyn_loc, g.dyn_loc_i32,
                swa_ring_pool_ ? g.dyn_swa_loc : nullptr,
                swa_ring_pool_ ? g.dyn_swa_loc_i32 : nullptr,
                g.dyn_kv_slots, g.dyn_kv_offsets, g.dyn_swa_slots, g.dyn_swa_offsets,
                g.dyn_q_offsets,
                (head_mode == 2) ? g.stoch_inv_t : nullptr,
                (head_mode == 2) ? g.stoch_draft_toks : nullptr,
                st, g.br_valid_rows, MASK_TOKEN_ID);

            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, M_local, H_DIM, st);
            for (int lid = 0; lid < NUM_LAYERS; ++lid) {
                const bool is_dense = (lid == 0);
                const bool is_swa = (hybrid_pattern_[lid] == 1);
                const int nkv = is_swa ? NKV_SWA_DP4 : NKV_FULL_DP4;
                const int prev_aux = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;
                const auto& lw = g.layers[lid];
                uint16_t* kc = is_swa ? g.dp_k_swa[swa_layer_map_[lid]] : g.dp_k_full[full_layer_map_[lid]];
                uint16_t* vc = is_swa ? g.dp_v_swa[swa_layer_map_[lid]] : g.dp_v_full[full_layer_map_[lid]];
                const int64_t* loc_d = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc : g.dyn_loc;
                const int32_t* loc32_d = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc_i32 : g.dyn_loc_i32;

                if (lid == 0) {
                    gpu::rmsnorm_quant_fp8_fnuz(g.resid_a, lw.in_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
                } else if (lid == 1 || !use_fused_ep4) {
                    const uint16_t* prev_mlp = (lid == 1) ? g.dp_o_out : g.ep4_local_out;
                    gpu::add_rmsnorm_quant_fp8_fnuz(prev_mlp, g.resid_a, lw.in_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
                    if (prev_aux >= 0) {
                        ops::capture_aux_slot(g.resid_a, g.aux_cat, prev_aux, M_local, H_DIM, st);
                    }
                }
                if (aql_->gemm_fp8_scaled_nt(r, M_local, lw.n_qkv_full, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                             lw.dp_wq_fp8, lw.dp_wq_fp8_s, g.dp_qkv, st) != 0) {
                    throw std::runtime_error("dp4 mega qkv fp8 failed");
                }
                if (aql_->launch_rope_kv(
                        g.dp_qkv, g.dyn_pos, is_swa ? g.cs_swa : g.cs_full, loc_d,
                        g.dp_q, kc, vc, M_local, NQ_DP4, nkv, 64,
                        static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                        v_scale_, 1, st) != 0) {
                    throw std::runtime_error("dp4 mega rope_kv failed");
                }
                VerifyAttnParams va{};
                va.q = g.dp_q; va.k_cache = kc; va.v_cache = vc;
                va.qo_indptr = g.dyn_q_offsets;
                va.kv_indptr = is_swa ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                va.kv_indices = is_swa ? g.dyn_swa_slots : g.dyn_kv_slots;
                va.cache_loc = loc32_d; va.sinks = is_swa ? lw.dp_sink : nullptr;
                va.out = g.dp_attn_out; va.part_o = g.dp_va_part_o; va.part_ml = g.dp_va_part_ml;
                va.k_stride0 = static_cast<int64_t>(nkv) * HEAD_DIM;
                va.v_stride0 = static_cast<int64_t>(nkv) * V_HEAD_DIM;
                va.bs = B_local_pad; va.max_q_len = W; va.nq = NQ_DP4; va.nkv = nkv;
                va.sliding_window = is_swa ? sliding_window_ : -1;
                va.num_splits = is_swa ? 1 : 304;
                va.sink_bf16 = 1; va.append_extend_kv = 0; va.d_qk = HEAD_DIM; va.is_causal = 1;
                va.sm_scale = SM_SCALE_TARGET; va.k_scale_val = 1.0f; va.v_scale_val = 1.0f;
                va.done_cnt = nullptr;
                if (aql_->launch_verify_attn(va, st) != 0) throw std::runtime_error("dp4 mega verify_attn failed");

                gpu::quant_per_token_fp8_fnuz(g.dp_attn_out, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 8192, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 8192, g.dp_x_fp8, g.dp_x_fp8_s,
                                             lw.dp_wo_fp8, lw.dp_wo_fp8_s, g.dp_o_out, st) != 0) {
                    throw std::runtime_error("dp4 mega o_proj fp8 failed");
                }
                gpu::add_rmsnorm_bf16(g.dp_o_out, g.resid_a, lw.post_norm, g.norm_buf, M_local, H_DIM, EPS, st);

                if (is_dense) {
                    gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_local, 32768, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                                 lw.dp_gu_fp8, lw.dp_gu_fp8_s, g.dp_dense_gu, st) != 0) {
                        throw std::runtime_error("dp4 mega dense gu fp8 failed");
                    }
                    gpu::silu_mul_to_fp8_fnuz(g.dp_dense_gu, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 16384, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s,
                                                 lw.dp_dn_fp8, lw.dp_dn_fp8_s, g.dp_o_out, st) != 0) {
                        throw std::runtime_error("dp4 mega dense dn fp8 failed");
                    }
                } else {
                    V17MoeParams rp{};
                    rp.x = g.norm_buf; rp.router_w = lw.router_w; rp.router_bias = lw.router_b;
                    rp.ids = g.moe_ids; rp.tw = g.moe_tw; rp.router_part = g.moe_router_part;
                    rp.M = M_local; rp.with_router = 1; rp.ep_start = 0; rp.ep_end = 0;
                    rp.valid_rows = g.br_valid_rows;
                    if (aql_->launch_moe_router_only(rp, st) != 0) throw std::runtime_error("dp4 mega router failed");
                    if (lid == NUM_LAYERS - 1) {
                        gpu::accumulate_expert_affinity_gpu(
                            g.moe_ids, g.dyn_q_offsets, B_local_pad, W, TOPK, NUM_EXPERTS,
                            tp_size_, g.br_ep_hist, g.br_hot_mask, st);
                    }

                    if (use_fused_ep4) {
                        // Zero-Roundtrip Fused EP Pipeline:
                        // 1) ep4_dispatch_fp8_eo -> writes V17 blk128 FP8-eo DIRECTLY (skips BF16 ep4_x_in + v17_quant_x_eo!)
                        Ep4FusedParams ep_d{};
                        ep_d.base.rank = r; ep_d.base.M_local = M_local; ep_d.base.epoch = 0u; ep_d.base.routing_mode = rmode;
                        for (int q = 0; q < tp_size_; ++q) ep_d.base.ipc[q] = aql_->ep4_ipcs()[q];
                        for (int x = 0; x < 8; ++x) ep_d.base.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
                        ep_d.base.x_local = g.norm_buf; ep_d.base.ids_local = g.moe_ids; ep_d.base.tw_local = g.moe_tw;
                        ep_d.base.ep_x_out = nullptr; ep_d.base.ep_ids_out = g.ep4_ids; ep_d.base.ep_tw_out = g.ep4_tw;
                        ep_d.ep_xq_eo_out = g.moe_xq_v17; ep_d.ep_xs_eo_out = g.moe_xs_v17;
                        if (aql_->launch_ep4_dispatch_fp8_eo(ep_d, disp_grid, st) != 0) {
                            throw std::runtime_error("dp4 mega ep4_dispatch_fp8_eo failed");
                        }

                        // 2) V17 EP MoE (skip_quant_x=1, atomic_mode=4 -> leaves packed FP16x4 in acc_f32!)
                        V17MoeParams v17{};
                        v17.x = nullptr; v17.ids = g.ep4_ids; v17.tw = g.ep4_tw;
                        v17.xq_eo = g.moe_xq_v17; v17.xs_eo = g.moe_xs_v17;
                        v17.w13_p = lw.ep4_w13_v14; v17.w2_p = lw.ep4_w2_v14;
                        v17.inter_q = g.ep4_inter_q; v17.inter_s = g.ep4_inter_s;
                        v17.down = g.ep4_down; v17.out = g.ep4_y_out;
                        v17.sorted_slots = g.moe_v17_sorted_slots; v17.tile_exp = g.moe_v17_tile_exp;
                        v17.tile_beg = g.moe_v17_tile_beg; v17.tile_cnt = g.moe_v17_tile_cnt;
                        v17.exp_cnt = g.moe_v17_exp_cnt; v17.exp_off = g.moe_v17_exp_off; v17.num_tiles = g.moe_v17_num_tiles;
                        v17.M = M_global; v17.with_router = 0; v17.v16_pair = 1; v17.max_tiles = ep_max_t;
                        v17.ep_start = 0; v17.ep_end = ep_experts_per_rank_;  // Dispatch returns rank-local expert IDs.
                        v17.atomic_mode = 4;
                        v17.acc_f32 = g.moe_v17_acc_f32;
                        v17.skip_quant_x = 1;
                        v17.force_m_blk = ep_m_blk | 0x100;  // NT weight streaming keeps xq_eo + acc_f16 in MALL!
                        if (aql_->launch_ep4_moe_v17(v17, st) != 0) throw std::runtime_error("dp4 mega ep4_moe_v17 failed");

                        // 3) ep4_combine_f16_fp8 -> reads+zeroes acc_f32 directly, AND fuses next layer's
                        //    resid_a += y_local + capture_aux_slot + rmsnorm->dp_x_fp8 (kills 144 kernels/step!)
                        Ep4FusedParams ep_c{};
                        ep_c.base.rank = r; ep_c.base.M_local = M_local; ep_c.base.epoch = 0u; ep_c.base.routing_mode = rmode;
                        for (int q = 0; q < tp_size_; ++q) ep_c.base.ipc[q] = aql_->ep4_ipcs()[q];
                        for (int x = 0; x < 8; ++x) ep_c.base.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
                        ep_c.base.ids_local = g.moe_ids;
                        ep_c.base.y_local_out = g.ep4_local_out;
                        ep_c.ep_y_f16_inout = reinterpret_cast<uint16_t*>(g.moe_v17_acc_f32);
                        if (lid + 1 < NUM_LAYERS) {
                            ep_c.resid_inout = g.resid_a;
                            ep_c.norm_gamma = g.layers[lid + 1].in_norm;
                            ep_c.out_fp8 = g.dp_x_fp8;
                            ep_c.out_fp8_s = g.dp_x_fp8_s;
                            ep_c.aux_cat = g.aux_cat;
                            ep_c.aux_slot = aux_slot_for_layer(lid);
                            ep_c.norm_eps = EPS;
                        } else {
                            ep_c.resid_inout = nullptr;
                            ep_c.aux_slot = -1;
                        }
                        if (aql_->launch_ep4_combine_f16_fp8(ep_c, disp_grid, st) != 0) {
                            throw std::runtime_error("dp4 mega ep4_combine_f16_fp8 failed");
                        }
                    } else {
                        Ep4Params ep_d{};
                        ep_d.rank = r; ep_d.M_local = M_local; ep_d.epoch = 0u; ep_d.routing_mode = rmode;
                        for (int q = 0; q < tp_size_; ++q) ep_d.ipc[q] = aql_->ep4_ipcs()[q];
                        for (int x = 0; x < 8; ++x) ep_d.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
                        ep_d.x_local = g.norm_buf; ep_d.ids_local = g.moe_ids; ep_d.tw_local = g.moe_tw;
                        ep_d.ep_x_out = g.ep4_x_in; ep_d.ep_ids_out = g.ep4_ids; ep_d.ep_tw_out = g.ep4_tw;
                        if (aql_->launch_ep4_dispatch_fp8(ep_d, disp_grid, st) != 0) {
                            throw std::runtime_error("dp4 mega ep4_dispatch_fp8 failed");
                        }

                        V17MoeParams v17{};
                        v17.x = g.ep4_x_in; v17.ids = g.ep4_ids; v17.tw = g.ep4_tw;
                        v17.xq_eo = g.moe_xq_v17; v17.xs_eo = g.moe_xs_v17;
                        v17.w13_p = lw.ep4_w13_v14; v17.w2_p = lw.ep4_w2_v14;
                        v17.inter_q = g.ep4_inter_q; v17.inter_s = g.ep4_inter_s;
                        v17.down = g.ep4_down; v17.out = g.ep4_y_out;
                        v17.sorted_slots = g.moe_v17_sorted_slots; v17.tile_exp = g.moe_v17_tile_exp;
                        v17.tile_beg = g.moe_v17_tile_beg; v17.tile_cnt = g.moe_v17_tile_cnt;
                        v17.exp_cnt = g.moe_v17_exp_cnt; v17.exp_off = g.moe_v17_exp_off; v17.num_tiles = g.moe_v17_num_tiles;
                        v17.M = M_global; v17.with_router = 0; v17.v16_pair = 1; v17.max_tiles = ep_max_t;
                        v17.ep_start = 0; v17.ep_end = ep_experts_per_rank_;
                        v17.atomic_mode = use_atomic_down ? 3 : 0;
                        v17.force_m_blk = ep_m_blk;
                        v17.acc_f32 = g.moe_v17_acc_f32;
                        if (aql_->launch_ep4_moe_v17(v17, st) != 0) throw std::runtime_error("dp4 mega ep4_moe_v17 failed");

                        Ep4Params ep_c{};
                        ep_c.rank = r; ep_c.M_local = M_local; ep_c.epoch = 0u; ep_c.routing_mode = rmode;
                        for (int q = 0; q < tp_size_; ++q) ep_c.ipc[q] = aql_->ep4_ipcs()[q];
                        for (int x = 0; x < 8; ++x) ep_c.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
                        ep_c.ep_y_in = g.ep4_y_out; ep_c.ids_local = g.moe_ids; ep_c.y_local_out = g.ep4_local_out;
                        if (cfg_.enable_ep4_fp8_combine) {
                            if (aql_->launch_ep4_combine_fp8(ep_c, disp_grid, st) != 0) {
                                throw std::runtime_error("dp4 mega ep4_combine_fp8 failed");
                            }
                        } else {
                            if (aql_->launch_ep4_combine_bf16(ep_c, disp_grid, st) != 0) {
                                throw std::runtime_error("dp4 mega ep4_combine_bf16 failed");
                            }
                        }
                    }
                }
            }

            gpu::add_rmsnorm_bf16(g.ep4_local_out, g.resid_a, g.final_norm, g.norm_buf, M_local, H_DIM, EPS, st);
            const int final_aux = aux_slot_for_layer(NUM_LAYERS - 1);
            if (final_aux >= 0) ops::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M_local, H_DIM, st);
            if (head_mode == 1) {
                if (aql_->gemm_bf16_nt(r, M_local, vocab_size_, H_DIM, g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_bf16, st) != 0)
                    gpu::gemm_bf16_nt(aql_->blas(r), M_local, vocab_size_, H_DIM, g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_bf16);
                gpu::shard_argmax_bf16(g.dp_lm_logits_bf16, 0, vocab_size_, M_local,
                                       g.argmax_vals, g.argmax_ids, st);
            } else {
                gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M_local, vocab_size_, H_DIM,
                                         g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_f32);
                gpu::shard_topk64_lse_f32(
                    g.dp_lm_logits_f32, g.stoch_inv_t, g.stoch_draft_toks,
                    0, vocab_size_, M_local,
                    g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats, st);
            }

            gpu::dp4_verify_reject_advance_gpu(
                B_local_pad, W, head_mode, g.br_active_b,
                g.argmax_ids, g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats,
                g.br_req_to_token, max_pos_, g.br_prefix_lens, g.br_cand_tokens, g.br_sp,
                g.dyn_pos, g.dyn_loc,
                g.batch_df_pos, g.batch_df_loc, g.batch_df_loc_i32, g.batch_df_sel_idx,
                g.br_step_idx, g.br_ring_acc_lens, g.br_ring_tokens, g.dyn_q_offsets, st);

            if (aql_->gemm_bf16_nt(r, M_local, H_DIM, 5 * H_DIM, g.aux_cat, g.dp_df_fc_bf16, g.dp_o_out, st) != 0)
                gpu::gemm_bf16_nt(aql_->blas(r), M_local, H_DIM, 5 * H_DIM, g.aux_cat, g.dp_df_fc_bf16, g.dp_o_out);
            gpu::rmsnorm_quant_fp8_fnuz(g.dp_o_out, g.df_hnorm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
            if (aql_->gemm_fp8_scaled_nt(r, M_local, 10240, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                         g.dp_df_flat_kv_fp8, g.dp_df_flat_kv_fp8_s, g.dp_df_flat_kv, st) != 0) {
                throw std::runtime_error("dp4 mega dflash_ctx_kv fp8 failed");
            }
            const uint16_t* kn5[5];
            uint16_t* kc5[5];
            uint16_t* vc5[5];
            for (int i = 0; i < 5; ++i) {
                kn5[i] = g.df_layers[i].k_norm;
                kc5[i] = g.dp_df_k[i];
                vc5[i] = g.dp_df_v[i];
            }
            ops::dflash_ctx_kv_scatter(
                g.dp_df_flat_kv, kn5, g.cs_swa, g.dyn_pos, g.dyn_loc, kc5, vc5,
                8 * 128, 8 * 128, M_local, EPS, DFLASH_V_SCALE, st, /*nkv=*/8);

            gpu::batch_build_draft_inputs_gpu(
                g.br_req_to_token, max_pos_, g.br_prefix_lens, g.br_cand_tokens,
                g.br_active_b, B_local_pad, W, MASK_TOKEN_ID,
                g.dyn_tok_ids, g.dyn_kv_slots, g.dyn_kv_offsets, g.dyn_q_offsets, st);
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.df_emb, M_local, H_DIM, st);
            gpu::rmsnorm_quant_fp8_fnuz(g.df_emb, g.df_layers[0].in_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
            for (int di = 0; di < 5; ++di) {
                const auto& dl = g.df_layers[di];
                if (aql_->gemm_fp8_scaled_nt(r, M_local, 10240, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_qkv_fp8, dl.dp_qkv_fp8_s, g.dp_df_qkv_tmp, st) != 0) {
                    throw std::runtime_error("dp4 mega draft qkv fp8 failed");
                }
                ops::dflash_qkv_norm_rope_kv(
                    g.dp_df_qkv_tmp, dl.q_norm, dl.k_norm, g.cs_swa,
                    g.batch_df_pos, g.batch_df_loc, g.dp_df_q, g.dp_df_k[di], g.dp_df_v[di],
                    M_local, NQ_DP4, 8, EPS, 1.0f, st);
                VerifyAttnParams dva{};
                dva.q = g.dp_df_q; dva.k_cache = g.dp_df_k[di]; dva.v_cache = g.dp_df_v[di];
                dva.qo_indptr = g.dyn_q_offsets; dva.kv_indptr = g.dyn_kv_offsets; dva.kv_indices = g.dyn_kv_slots;
                dva.cache_loc = g.batch_df_loc_i32; dva.sinks = dl.dp_sink; dva.out = g.dp_df_attn;
                dva.part_o = g.dp_va_part_o; dva.part_ml = g.dp_va_part_ml;
                dva.k_stride0 = 8 * 128; dva.v_stride0 = 8 * 128;
                dva.bs = B_local_pad; dva.max_q_len = W; dva.nq = NQ_DP4; dva.nkv = 8; dva.sliding_window = -1;
                dva.num_splits = (B_local_pad == 1) ? 33 : (B_local_pad <= 4 ? B_local_pad * 17 : (B_local_pad <= 8 ? B_local_pad * 9 : 304));
                dva.sink_bf16 = 1; dva.append_extend_kv = 1; dva.d_qk = 128; dva.is_causal = 0;
                dva.sm_scale = SM_SCALE_DFLASH; dva.k_scale_val = 1.0f; dva.v_scale_val = 1.0f;
                dva.done_cnt = nullptr;
                if (aql_->launch_verify_attn(dva, st) != 0) throw std::runtime_error("dp4 mega draft verify_attn failed");

                gpu::quant_per_token_fp8_fnuz(g.dp_df_attn, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 8192, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 8192, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_o_fp8, dl.dp_o_fp8_s, g.dp_o_out, st) != 0) {
                    throw std::runtime_error("dp4 mega draft o_proj fp8 failed");
                }
                gpu::add_rmsnorm_quant_fp8_fnuz(g.dp_o_out, g.df_emb, dl.post_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, 32768, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_gu_fp8, dl.dp_gu_fp8_s, g.dp_dense_gu, st) != 0) {
                    throw std::runtime_error("dp4 mega draft gu fp8 failed");
                }
                gpu::silu_mul_to_fp8_fnuz(g.dp_dense_gu, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 16384, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_dn_fp8, dl.dp_dn_fp8_s, g.dp_o_out, st) != 0) {
                    throw std::runtime_error("dp4 mega draft dn fp8 failed");
                }
                const uint16_t* next_norm = (di < 4) ? g.df_layers[di + 1].in_norm : g.df_norm;
                gpu::add_rmsnorm_quant_fp8_fnuz(g.dp_o_out, g.df_emb, next_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
            }
            if (aql_->gemm_fp8_scaled_nt(r, M_local, vocab_size_, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                         g.dp_lm_fp8, g.dp_lm_fp8_s, g.dp_lm_logits_bf16, st) != 0) {
                throw std::runtime_error("dp4 mega draft lm_head fp8 failed");
            }
            gpu::shard_argmax_bf16(g.dp_lm_logits_bf16, 0, vocab_size_, M_local,
                                   g.argmax_vals, g.argmax_ids, st);

            gpu::dp4_draft_post_advance_gpu(
                B_local_pad, W, g.br_active_b, g.argmax_ids,
                g.br_cand_tokens, g.br_sp, g.br_step_idx, g.br_final_drafts, st);
        }
    };

    if (!slot.captured) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& l0 = g.layers[0];
            const auto& l1 = g.layers[1];
            const auto& dl = g.df_layers[0];
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, l0.n_qkv_full, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, l0.dp_wq_fp8, l0.dp_wq_fp8_s, g.dp_qkv, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, l1.n_qkv_full, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, l1.dp_wq_fp8, l1.dp_wq_fp8_s, g.dp_qkv, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 8192, g.dp_x_fp8, g.dp_x_fp8_s, l0.dp_wo_fp8, l0.dp_wo_fp8_s, g.dp_o_out, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, 32768, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, l0.dp_gu_fp8, l0.dp_gu_fp8_s, g.dp_dense_gu, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s, l0.dp_dn_fp8, l0.dp_dn_fp8_s, g.dp_o_out, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, 10240, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, g.dp_df_flat_kv_fp8, g.dp_df_flat_kv_fp8_s, g.dp_df_flat_kv, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, 10240, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, dl.dp_qkv_fp8, dl.dp_qkv_fp8_s, g.dp_df_qkv_tmp, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 8192, g.dp_x_fp8, g.dp_x_fp8_s, dl.dp_o_fp8, dl.dp_o_fp8_s, g.dp_o_out, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, 32768, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, dl.dp_gu_fp8, dl.dp_gu_fp8_s, g.dp_dense_gu, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s, dl.dp_dn_fp8, dl.dp_dn_fp8_s, g.dp_o_out, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, vocab_size_, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, g.dp_lm_fp8, g.dp_lm_fp8_s, g.dp_lm_logits_bf16, st);
            (void)aql_->gemm_bf16_nt(r, M_local, H_DIM, 5 * H_DIM, g.aux_cat, g.dp_df_fc_bf16, g.dp_o_out, st);
            if (head_mode == 1) {
                (void)aql_->gemm_bf16_nt(r, M_local, vocab_size_, H_DIM, g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_bf16, st);
            } else {
                gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M_local, vocab_size_, H_DIM, g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_f32);
            }
            (void)hipStreamSynchronize(st);
        }
        bool ok = true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipStreamSynchronize(st);
            if (hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed) != hipSuccess) { ok = false; break; }
            emit_body(r);
            if (hipStreamEndCapture(st, &slot.graph[r]) != hipSuccess || !slot.graph[r] ||
                hipGraphInstantiate(&slot.exec[r], slot.graph[r], nullptr, nullptr, 0) != hipSuccess) {
                ok = false; break;
            }
        }
        if (ok) {
            slot.captured = true;
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipGraphLaunch(slot.exec[r], aql_->stream(r));
    }
}

bool MiMoV2ModelPackage::spec_decode_batch_launch_async(
    const std::vector<GenerationRequest*>& reqs, int burst_steps,
    const ElasticSpecPlan* elastic_plan, ExecutionLane lane) {
    if (inflight_batch_.active) return false;
    solo_res_synced_ = false;
    const int B = static_cast<int>(reqs.size());
    burst_steps = std::clamp(burst_steps, 1, MAX_GPU_BURST);
    if (!supports_gpu_resident_batch(reqs)) {
        sync_bulk_slice();
        return false;
    }

    // Keep the DP placement down to B=33 while finishing a wave to avoid mid-wave KV migrations.
    const int dp4_stay_min = std::min(cfg_.dp4_ep4_min_bs, 33);
    const bool use_dp4 = dp4_ep4_ready_ && B <= tp_size_ * DP4_MAX_LOCAL_B &&
                         (B >= cfg_.dp4_ep4_min_bs || (inflight_batch_.last_is_dp4 && B >= dp4_stay_min));
    ExecutionLane eff_lane = ExecutionLane::FullChip;
    if (!use_dp4 && B <= 32) {
        if (lane == ExecutionLane::SpatialExpressWide && aql_->spatial_wide_valid()) {
            eff_lane = ExecutionLane::SpatialExpressWide;
        } else if (lane == ExecutionLane::SpatialExpress && aql_->spatial_cu_mask_valid()) {
            eff_lane = ExecutionLane::SpatialExpress;
        }
    }
    // Strict spatial CU-mask pairing invariant: SpatialExpress pairs ONLY with SpatialBulk,
    // SpatialExpressWide pairs ONLY with SpatialBulkWide; drain bulk before any FullChip or mismatch!
    const bool bulk_pairs_ok =
        (eff_lane == ExecutionLane::SpatialExpress && bulk_slice_lane_ == ExecutionLane::SpatialBulk) ||
        (eff_lane == ExecutionLane::SpatialExpressWide && bulk_slice_lane_ == ExecutionLane::SpatialBulkWide);
    if (eff_lane == ExecutionLane::FullChip || (bulk_slice_inflight_ && !bulk_pairs_ok)) {
        sync_bulk_slice();
    }
    int W = (elastic_plan && elastic_plan->max_w >= 2)
                ? std::clamp(elastic_plan->max_w, 2, 8)
                : std::clamp(choose_batch_block_size(reqs), 3, 8);
    int min_avail_draft = 7;
    bool any_has_draft = false;
    for (auto* req : reqs) {
        if (!req->pending_draft_tokens.empty()) {
            any_has_draft = true;
            min_avail_draft = std::min(min_avail_draft, static_cast<int>(req->pending_draft_tokens.size()));
        }
    }
    if (any_has_draft && W > min_avail_draft + 1) {
        W = std::clamp(min_avail_draft + 1, 3, 8);
    }

    for (auto* req : reqs) {
        int pref = req->total_len() - 1;
        if (static_cast<int>(req->kv_slot_ids.size()) < pref + W * (burst_steps + 1)) {
            return false;
        }
    }
    bool all_greedy = true;
    for (auto* req : reqs) {
        if (!req->sampling.is_greedy()) { all_greedy = false; break; }
    }
    const int head_mode = all_greedy ? 1 : 2;
    auto t0 = std::chrono::steady_clock::now();

    if (use_dp4 != inflight_batch_.last_is_dp4) {
        // TP and DP mega-graphs share g.br_req_to_token/prefix_lens/cand_tokens/sp on each GPU:
        // force clean full page-table + metadata re-sync on every topology hot-switch!
        invalidate_gpu_resident_batch_state();
    }
    if (use_dp4) {
        std::unordered_map<const GenerationRequest*, int> req_to_idx;
        req_to_idx.reserve(reqs.size());
        for (int i = 0; i < B; ++i) req_to_idx[reqs[i]] = i;

        std::array<std::vector<GenerationRequest*>, kMaxGpus> rank_reqs;
        if (cfg_.enable_expert_weaving) {
            std::vector<const ExpertAffinityProfile*> profs;
            std::vector<int> existing;
            profs.reserve(B); existing.reserve(B);
            for (auto* req : reqs) {
                profs.push_back(&req->expert_affinity);
                existing.push_back(req->dp_rank);
            }
            auto rank_for = assign_dp_ep_ranks_by_affinity(profs, existing, tp_size_, DP4_MAX_LOCAL_B);
            for (int i = 0; i < B; ++i) {
                int rr = std::clamp(rank_for[i], 0, tp_size_ - 1);
                rank_reqs[rr].push_back(reqs[i]);
            }
        } else {
            std::vector<GenerationRequest*> unassigned;
            for (auto* req : reqs) {
                if (req->dp_rank >= 0 && req->dp_rank < tp_size_ &&
                    static_cast<int>(rank_reqs[req->dp_rank].size()) < DP4_MAX_LOCAL_B) {
                    rank_reqs[req->dp_rank].push_back(req);
                } else {
                    if (req->dp_rank >= 0) {
                        ensure_kv_on_tp4(*req);
                        req->dp_rank = -1;
                        req->dp4_kv_valid_len = 0;
                    }
                    unassigned.push_back(req);
                }
            }
            for (auto* req : unassigned) {
                int best_r = 0;
                for (int r = 1; r < tp_size_; ++r) {
                    if (rank_reqs[r].size() < rank_reqs[best_r].size()) best_r = r;
                }
                rank_reqs[best_r].push_back(req);
            }
        }
        int max_local_b = 1;
        for (int r = 0; r < tp_size_; ++r) {
            max_local_b = std::max(max_local_b, static_cast<int>(rank_reqs[r].size()));
            for (auto* req : rank_reqs[r]) {
                if (req->dp_rank != r) {
                    if (req->dp_rank >= 0) {
                        ensure_kv_on_tp4(*req);
                        req->dp4_kv_valid_len = 0;
                    }
                    req->dp_rank = r;
                }
            }
        }
        ensure_kv_on_dp4(reqs);
        const int B_local_pad = pick_graph_bucket(max_local_b);
        ++dp4_ep4_steps_total_;
        ++dp4_mega_steps_total_;
        sync_dp4_resident_batch_state(rank_reqs, elastic_plan, req_to_idx);
        for (int s = 0; s < burst_steps; ++s) {
            capture_or_launch_dp4_mega_step_graph(B_local_pad, W, head_mode);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const int Br = static_cast<int>(rank_reqs[r].size());
            if (Br > 0) {
                (void)hipMemcpyAsync(
                    pinned_batch_.ring_acc_lens + static_cast<size_t>(r) * MAX_GPU_BURST * 64,
                    g.br_ring_acc_lens, static_cast<size_t>(burst_steps) * 64 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.ring_tokens + static_cast<size_t>(r) * MAX_GPU_BURST * 64 * 8,
                    g.br_ring_tokens, static_cast<size_t>(burst_steps) * 64 * 8 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.final_drafts + static_cast<size_t>(r) * 64 * 7,
                    g.br_final_drafts, static_cast<size_t>(Br) * 7 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.ep_hist + static_cast<size_t>(r) * DP4_MAX_LOCAL_B * kMaxGpus,
                    g.br_ep_hist, static_cast<size_t>(Br) * tp_size_ * sizeof(float),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.hot_mask + static_cast<size_t>(r) * 64 * 4,
                    g.br_hot_mask, static_cast<size_t>(Br) * 4 * sizeof(uint64_t),
                    hipMemcpyDeviceToHost, st);
            }
            (void)hipEventRecord(g.br_done_ev, st);
        }
        inflight_batch_.active = true;
        inflight_batch_.is_dp4 = true;
        inflight_batch_.B = B;
        inflight_batch_.B_pad = B_local_pad;
        inflight_batch_.burst_steps = burst_steps;
        inflight_batch_.block_size = W;
        inflight_batch_.head_mode = head_mode;
        inflight_batch_.t0 = t0;
        inflight_batch_.req_ids.clear();
        inflight_batch_.req_ptrs.clear();
        inflight_batch_.start_prefix_lens.clear();
        for (int r = 0; r < tp_size_; ++r) {
            inflight_batch_.dp4_req_ids[r].resize(rank_reqs[r].size());
            inflight_batch_.dp4_req_ptrs[r].resize(rank_reqs[r].size());
            inflight_batch_.dp4_start_prefix_lens[r].resize(rank_reqs[r].size());
            for (size_t b = 0; b < rank_reqs[r].size(); ++b) {
                inflight_batch_.dp4_req_ids[r][b] = rank_reqs[r][b]->request_id;
                inflight_batch_.dp4_req_ptrs[r][b] = rank_reqs[r][b];
                inflight_batch_.dp4_start_prefix_lens[r][b] = rank_reqs[r][b]->total_len() - 1;
            }
        }
        return true;
    }

    const int B_pad = pick_graph_bucket(B);
    ensure_kv_on_tp4_batch(reqs);
    ++tp4_batch_steps_total_;
    sync_gpu_resident_batch_state(reqs, elastic_plan, eff_lane);

    const bool use_batch_aql = can_use_batch_aql(B_pad, W, head_mode);
    if (use_batch_aql) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->lane_stream(r, eff_lane));
        }
        *pinned_batch_.step_zero = 0;
        const int pid = get_or_build_batch_aql_prog(B_pad, W, eff_lane);
        aql_->prog_launch_async(pid, burst_steps, eff_lane);
    } else {
        for (int s = 0; s < burst_steps; ++s) {
            capture_or_launch_mega_step_graph(B_pad, W, head_mode, eff_lane);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->lane_stream(r, eff_lane);
            auto& g = gpus_[r];
            if (r == 0) {
                (void)hipMemcpyAsync(
                    pinned_batch_.ring_acc_lens, g.br_ring_acc_lens,
                    static_cast<size_t>(burst_steps) * 64 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.ring_tokens, g.br_ring_tokens,
                    static_cast<size_t>(burst_steps) * 64 * 8 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.final_drafts, g.br_final_drafts,
                    static_cast<size_t>(B) * 7 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.ep_hist, g.br_ep_hist,
                    static_cast<size_t>(B) * tp_size_ * sizeof(float),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.hot_mask, g.br_hot_mask,
                    static_cast<size_t>(B) * 4 * sizeof(uint64_t),
                    hipMemcpyDeviceToHost, st);
            }
            (void)hipEventRecord(g.br_done_ev, st);
        }
    }

    inflight_batch_.active = true;
    inflight_batch_.is_dp4 = false;
    inflight_batch_.is_aql = use_batch_aql;
    inflight_batch_.lane = eff_lane;
    inflight_batch_.B = B;
    inflight_batch_.B_pad = B_pad;
    inflight_batch_.burst_steps = burst_steps;
    inflight_batch_.block_size = W;
    inflight_batch_.head_mode = head_mode;
    inflight_batch_.t0 = t0;
    inflight_batch_.req_ids.resize(B);
    inflight_batch_.req_ptrs.resize(B);
    inflight_batch_.start_prefix_lens.resize(B);
    for (int b = 0; b < B; ++b) {
        inflight_batch_.req_ids[b] = reqs[b]->request_id;
        inflight_batch_.req_ptrs[b] = reqs[b];
        inflight_batch_.start_prefix_lens[b] = reqs[b]->total_len() - 1;
    }
    return true;
}

std::unordered_map<std::string, StepOutput> MiMoV2ModelPackage::spec_decode_batch_collect_async() {
    std::unordered_map<std::string, StepOutput> results;
    if (!inflight_batch_.active) return results;

    if (inflight_batch_.is_aql) {
        aql_->prog_wait();
    } else {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventSynchronize(gpus_[r].br_done_ev);
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - inflight_batch_.t0).count();
    const int B = inflight_batch_.B;
    const int burst_steps = inflight_batch_.burst_steps;
    const int W = inflight_batch_.block_size;
    const int K = W - 1;
    const int head_mode = inflight_batch_.head_mode;
    const double per_step_ms = ms / static_cast<double>(std::max(1, burst_steps));

    auto update_req_affinity = [this](GenerationRequest* req, const float* hist, const uint64_t* mask) {
        if (!req) return;
        auto& af = req->expert_affinity;
        const float alpha = (af.samples == 0) ? 1.0f : 0.35f;
        for (int e = 0; e < tp_size_; ++e) {
            af.ep_rank_hist[e] = (1.0f - alpha) * af.ep_rank_hist[e] + alpha * hist[e];
        }
        af.set_hot_mask(mask);
        af.samples += 1;
    };

    double batch_acc_sum = 0.0;
    if (inflight_batch_.is_dp4) {
        for (int r = 0; r < tp_size_; ++r) {
            const int Br = static_cast<int>(inflight_batch_.dp4_req_ids[r].size());
            const int32_t* r_acc = pinned_batch_.ring_acc_lens + static_cast<size_t>(r) * MAX_GPU_BURST * 64;
            const int32_t* r_tok = pinned_batch_.ring_tokens + static_cast<size_t>(r) * MAX_GPU_BURST * 64 * 8;
            const int32_t* r_drf = pinned_batch_.final_drafts + static_cast<size_t>(r) * 64 * 7;
            const float* r_hist = pinned_batch_.ep_hist + static_cast<size_t>(r) * DP4_MAX_LOCAL_B * kMaxGpus;
            const uint64_t* r_mask = pinned_batch_.hot_mask + static_cast<size_t>(r) * 64 * 4;
            inflight_batch_.dp4_last_end_prefix_lens[r].resize(Br);
            for (int b = 0; b < Br; ++b) {
                StepOutput so;
                so.used_aql_switch = true;
                so.spec_steps_executed = burst_steps;
                so.spec_draft_tokens_proposed = burst_steps * K;
                so.step_ms = per_step_ms;
                so.next_token_ids.reserve(static_cast<size_t>(burst_steps) * W);
                int total_acc = 0;
                for (int s = 0; s < burst_steps; ++s) {
                    int al = std::clamp(r_acc[s * 64 + b], 1, W);
                    total_acc += al;
                    for (int j = 0; j < al; ++j) {
                        so.next_token_ids.push_back(r_tok[(s * 64 + b) * 8 + j]);
                    }
                }
                batch_acc_sum += static_cast<double>(total_acc) / static_cast<double>(std::max(1, burst_steps));
                so.accepted_count = total_acc;
                so.draft_next_tokens.resize(static_cast<size_t>(K));
                for (int j = 0; j < K; ++j) so.draft_next_tokens[j] = r_drf[b * 7 + j];

                auto& slot = dp4_resident_slots_[r][b];
                slot.expected_prefix_len = inflight_batch_.dp4_start_prefix_lens[r][b] + total_acc;
                slot.expected_last_tok = so.next_token_ids.back();
                if (head_mode == 2) slot.rng_ctr += static_cast<uint32_t>(burst_steps);
                slot.gpu_synced = true;
                inflight_batch_.dp4_last_end_prefix_lens[r][b] = slot.expected_prefix_len;
                if (auto* rp = inflight_batch_.dp4_req_ptrs[r][b]) {
                    rp->dp4_kv_valid_len = std::max(rp->dp4_kv_valid_len, slot.expected_prefix_len);
                    update_req_affinity(rp, r_hist + b * tp_size_, r_mask + b * 4);
                }
                results.emplace(inflight_batch_.dp4_req_ids[r][b], std::move(so));
            }
            inflight_batch_.dp4_last_req_ids[r] = inflight_batch_.dp4_req_ids[r];
            inflight_batch_.dp4_last_req_ptrs[r] = inflight_batch_.dp4_req_ptrs[r];
        }
        if (B > 0) {
            const double step_avg_acc = batch_acc_sum / static_cast<double>(B);
            batch_accept_ema_ = (batch_accept_ema_ < 0.1) ? step_avg_acc : (0.75 * batch_accept_ema_ + 0.25 * step_avg_acc);
        }
        inflight_batch_.active = false;
        inflight_batch_.is_aql = false;
        inflight_batch_.last_is_dp4 = true;
        inflight_batch_.last_is_aql = false;
        inflight_batch_.last_B = B;
        inflight_batch_.last_B_pad = inflight_batch_.B_pad;
        inflight_batch_.last_head_mode = head_mode;
        inflight_batch_.last_block_size = W;
        return results;
    }

    for (int b = 0; b < B; ++b) {
        StepOutput so;
        so.used_aql_switch = true;
        so.spec_steps_executed = burst_steps;
        so.spec_draft_tokens_proposed = burst_steps * K;
        so.step_ms = per_step_ms;
        so.next_token_ids.reserve(static_cast<size_t>(burst_steps) * W);
        int total_acc = 0;
        for (int s = 0; s < burst_steps; ++s) {
            int al = std::clamp(pinned_batch_.ring_acc_lens[s * 64 + b], 1, W);
            total_acc += al;
            for (int j = 0; j < al; ++j) {
                so.next_token_ids.push_back(pinned_batch_.ring_tokens[(s * 64 + b) * 8 + j]);
            }
        }
        batch_acc_sum += static_cast<double>(total_acc) / static_cast<double>(std::max(1, burst_steps));
        so.accepted_count = total_acc;
        so.draft_next_tokens.resize(static_cast<size_t>(K));
        for (int j = 0; j < K; ++j) {
            so.draft_next_tokens[j] = pinned_batch_.final_drafts[b * 7 + j];
        }

        auto& slot = resident_slots_[b];
        slot.expected_prefix_len = inflight_batch_.start_prefix_lens[b] + total_acc;
        slot.expected_last_tok = so.next_token_ids.back();
        if (head_mode == 2) {
            slot.rng_ctr += static_cast<uint32_t>(burst_steps);
        }
        slot.gpu_synced = true;
        if (b < static_cast<int>(inflight_batch_.req_ptrs.size()) && inflight_batch_.req_ptrs[b]) {
            inflight_batch_.req_ptrs[b]->tp4_kv_valid_len =
                std::max(inflight_batch_.req_ptrs[b]->tp4_kv_valid_len, slot.expected_prefix_len);
            update_req_affinity(inflight_batch_.req_ptrs[b],
                                pinned_batch_.ep_hist + b * tp_size_,
                                pinned_batch_.hot_mask + b * 4);
        }

        results.emplace(inflight_batch_.req_ids[b], std::move(so));
    }
    if (B > 0) {
        const double step_avg_acc = batch_acc_sum / static_cast<double>(B);
        batch_accept_ema_ = (batch_accept_ema_ < 0.1) ? step_avg_acc : (0.75 * batch_accept_ema_ + 0.25 * step_avg_acc);
    }
    inflight_batch_.active = false;
    inflight_batch_.last_is_dp4 = false;
    inflight_batch_.last_is_aql = inflight_batch_.is_aql;
    inflight_batch_.is_aql = false;
    inflight_batch_.last_lane = inflight_batch_.lane;
    inflight_batch_.last_B = B;
    inflight_batch_.last_B_pad = inflight_batch_.B_pad;
    inflight_batch_.last_head_mode = head_mode;
    inflight_batch_.last_block_size = W;
    inflight_batch_.last_req_ids = inflight_batch_.req_ids;
    inflight_batch_.last_req_ptrs = inflight_batch_.req_ptrs;
    inflight_batch_.last_end_prefix_lens.resize(B);
    for (int b = 0; b < B; ++b) {
        inflight_batch_.last_end_prefix_lens[b] = resident_slots_[b].expected_prefix_len;
    }
    return results;
}

bool MiMoV2ModelPackage::spec_decode_batch_continue_async(int burst_steps) {
    if (inflight_batch_.active || inflight_batch_.last_B <= 0) return false;
    const int B = inflight_batch_.last_B;
    const int B_pad = inflight_batch_.last_B_pad;
    const int head_mode = inflight_batch_.last_head_mode;
    const int W = inflight_batch_.last_block_size;
    burst_steps = std::clamp(burst_steps, 1, MAX_GPU_BURST);
    auto t0 = std::chrono::steady_clock::now();

    if (inflight_batch_.last_is_dp4) {
        for (int r = 0; r < tp_size_; ++r) {
            const int Br = static_cast<int>(inflight_batch_.dp4_last_req_ids[r].size());
            for (int b = 0; b < Br; ++b) {
                if (!dp4_resident_slots_[r][b].gpu_synced) return false;
                if (dp4_resident_slots_[r][b].uploaded_kv_slots <
                    inflight_batch_.dp4_last_end_prefix_lens[r][b] + W * (burst_steps + 1)) {
                    return false;
                }
            }
        }
        ++dp4_ep4_steps_total_;
        ++dp4_mega_steps_total_;
        *pinned_batch_.step_zero = 0;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipMemcpyAsync(gpus_[r].br_step_idx, pinned_batch_.step_zero, sizeof(int32_t), hipMemcpyHostToDevice, aql_->stream(r));
        }
        for (int s = 0; s < burst_steps; ++s) {
            capture_or_launch_dp4_mega_step_graph(B_pad, W, head_mode);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const int Br = static_cast<int>(inflight_batch_.dp4_last_req_ids[r].size());
            if (Br > 0) {
                (void)hipMemcpyAsync(
                    pinned_batch_.ring_acc_lens + static_cast<size_t>(r) * MAX_GPU_BURST * 64,
                    g.br_ring_acc_lens, static_cast<size_t>(burst_steps) * 64 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.ring_tokens + static_cast<size_t>(r) * MAX_GPU_BURST * 64 * 8,
                    g.br_ring_tokens, static_cast<size_t>(burst_steps) * 64 * 8 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.final_drafts + static_cast<size_t>(r) * 64 * 7,
                    g.br_final_drafts, static_cast<size_t>(Br) * 7 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.ep_hist + static_cast<size_t>(r) * DP4_MAX_LOCAL_B * kMaxGpus,
                    g.br_ep_hist, static_cast<size_t>(Br) * tp_size_ * sizeof(float),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.hot_mask + static_cast<size_t>(r) * 64 * 4,
                    g.br_hot_mask, static_cast<size_t>(Br) * 4 * sizeof(uint64_t),
                    hipMemcpyDeviceToHost, st);
            }
            (void)hipEventRecord(g.br_done_ev, st);
        }
        inflight_batch_.active = true;
        inflight_batch_.is_dp4 = true;
        inflight_batch_.is_aql = false;
        inflight_batch_.B = B;
        inflight_batch_.B_pad = B_pad;
        inflight_batch_.burst_steps = burst_steps;
        inflight_batch_.block_size = W;
        inflight_batch_.head_mode = head_mode;
        inflight_batch_.t0 = t0;
        inflight_batch_.dp4_req_ids = inflight_batch_.dp4_last_req_ids;
        inflight_batch_.dp4_req_ptrs = inflight_batch_.dp4_last_req_ptrs;
        inflight_batch_.dp4_start_prefix_lens = inflight_batch_.dp4_last_end_prefix_lens;
        return true;
    }

    const ExecutionLane cont_lane = inflight_batch_.last_lane;
    // Re-enter full scheduler lane selection whenever bulk state changes around spatial batches!
    if (cont_lane != ExecutionLane::FullChip || is_bulk_slice_running()) return false;
    for (int b = 0; b < B; ++b) {
        if (!resident_slots_[b].gpu_synced) return false;
        if (resident_slots_[b].uploaded_kv_slots < inflight_batch_.last_end_prefix_lens[b] + W * (burst_steps + 1)) {
            return false;
        }
    }
    ++tp4_batch_steps_total_;

    const bool use_batch_aql = can_use_batch_aql(B_pad, W, head_mode);
    if (use_batch_aql) {
        *pinned_batch_.step_zero = 0;
        const int pid = get_or_build_batch_aql_prog(B_pad, W, ExecutionLane::FullChip);
        aql_->prog_launch_async(pid, burst_steps, ExecutionLane::FullChip);
    } else {
        *pinned_batch_.step_zero = 0;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipMemcpyAsync(gpus_[r].br_step_idx, pinned_batch_.step_zero, sizeof(int32_t), hipMemcpyHostToDevice, aql_->stream(r));
        }
        for (int s = 0; s < burst_steps; ++s) {
            capture_or_launch_mega_step_graph(B_pad, W, head_mode, ExecutionLane::FullChip);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            if (r == 0) {
                (void)hipMemcpyAsync(
                    pinned_batch_.ring_acc_lens, g.br_ring_acc_lens,
                    static_cast<size_t>(burst_steps) * 64 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.ring_tokens, g.br_ring_tokens,
                    static_cast<size_t>(burst_steps) * 64 * 8 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.final_drafts, g.br_final_drafts,
                    static_cast<size_t>(B) * 7 * sizeof(int32_t),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.ep_hist, g.br_ep_hist,
                    static_cast<size_t>(B) * tp_size_ * sizeof(float),
                    hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(
                    pinned_batch_.hot_mask, g.br_hot_mask,
                    static_cast<size_t>(B) * 4 * sizeof(uint64_t),
                    hipMemcpyDeviceToHost, st);
            }
            (void)hipEventRecord(g.br_done_ev, st);
        }
    }

    inflight_batch_.active = true;
    inflight_batch_.is_dp4 = false;
    inflight_batch_.is_aql = use_batch_aql;
    inflight_batch_.B = B;
    inflight_batch_.B_pad = B_pad;
    inflight_batch_.burst_steps = burst_steps;
    inflight_batch_.block_size = W;
    inflight_batch_.head_mode = head_mode;
    inflight_batch_.t0 = t0;
    inflight_batch_.req_ids = inflight_batch_.last_req_ids;
    inflight_batch_.req_ptrs = inflight_batch_.last_req_ptrs;
    inflight_batch_.start_prefix_lens = inflight_batch_.last_end_prefix_lens;
    return true;
}

std::unordered_map<std::string, StepOutput> MiMoV2ModelPackage::spec_decode_batch_burst(
    const std::vector<GenerationRequest*>& reqs, int burst_steps) {
    if (spec_decode_batch_launch_async(reqs, burst_steps)) {
        return spec_decode_batch_collect_async();
    }
    return spec_decode_batch(reqs);
}
void MiMoV2ModelPackage::capture_or_launch_dp4_verify_graph(int B_local_pad, int head_mode) {
    const int M_local = B_local_pad * 8;
    const int M_global = tp_size_ * M_local;
    const int key = B_local_pad * 4 + head_mode;
    auto& slot = dp4_verify_graphs_[key];
    const int rmode = aql_->ep4_aid_routing_valid() ? 1 : 0;
    const int disp_grid = tp_size_ * (M_local <= 32 ? 16 : 32);
    const int ep_ns = M_global * TOPK;
    const bool use_atomic_down = (M_global >= 512);  // Avoid per-slot ep4_down (only 1024 rows) for large batches.
    const int ep_m_blk = (M_global <= 512) ? 16 : 64;
    const int ep_max_t = std::min(ep_ns, ep_experts_per_rank_ + ep_ns / ep_m_blk + 1);
    auto emit_body = [&](int r_only) {
        const int r0 = (r_only >= 0) ? r_only : 0;
        const int r1 = (r_only >= 0) ? (r_only + 1) : tp_size_;
        for (int r = r0; r < r1; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];

            // 0) Local embed lookup [M_local, 4096]
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, M_local, H_DIM, st);

            for (int lid = 0; lid < NUM_LAYERS; ++lid) {
                const bool is_dense = (lid == 0);
                const bool is_swa = (hybrid_pattern_[lid] == 1);
                const int nkv = is_swa ? NKV_SWA_DP4 : NKV_FULL_DP4;
                const int prev_aux = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;
                const auto& lw = g.layers[lid];
                uint16_t* kc = is_swa ? g.dp_k_swa[swa_layer_map_[lid]] : g.dp_k_full[full_layer_map_[lid]];
                uint16_t* vc = is_swa ? g.dp_v_swa[swa_layer_map_[lid]] : g.dp_v_full[full_layer_map_[lid]];
                const int64_t* loc_d = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc : g.dyn_loc;
                const int32_t* loc32_d = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc_i32 : g.dyn_loc_i32;

                // 1) Fused [prev MLP residual add] + Input RMSNorm + Per-Token FP8 Quant
                if (lid == 0) {
                    gpu::rmsnorm_quant_fp8_fnuz(g.resid_a, lw.in_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
                } else {
                    const uint16_t* prev_mlp = (lid == 1) ? g.dp_o_out : g.ep4_local_out;
                    gpu::add_rmsnorm_quant_fp8_fnuz(prev_mlp, g.resid_a, lw.in_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
                    if (prev_aux >= 0) {
                        ops::capture_aux_slot(g.resid_a, g.aux_cat, prev_aux, M_local, H_DIM, st);
                    }
                }

                // 2) Local full-head QKV GEMM (FP8 hipBLASLt, N=13568 full / 14848 SWA) + RoPE + local KV store
                if (aql_->gemm_fp8_scaled_nt(r, M_local, lw.n_qkv_full, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                             lw.dp_wq_fp8, lw.dp_wq_fp8_s, g.dp_qkv, st) != 0) {
                    throw std::runtime_error("dp4 graph qkv fp8 failed");
                }
                if (aql_->launch_rope_kv(
                        g.dp_qkv, g.dyn_pos, is_swa ? g.cs_swa : g.cs_full, loc_d,
                        g.dp_q, kc, vc, M_local, NQ_DP4, nkv, 64,
                        static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                        v_scale_, 1, st) != 0) {
                    throw std::runtime_error("dp4 graph rope_kv failed");
                }

                // 3) Local full-head Attention (nq=64, nkv=4 full / 8 SWA, B_local_pad sequences!)
                VerifyAttnParams va{};
                va.q = g.dp_q; va.k_cache = kc; va.v_cache = vc;
                va.qo_indptr = g.dyn_q_offsets;
                va.kv_indptr = is_swa ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                va.kv_indices = is_swa ? g.dyn_swa_slots : g.dyn_kv_slots;
                va.cache_loc = loc32_d;
                va.sinks = is_swa ? lw.dp_sink : nullptr;
                va.out = g.dp_attn_out;
                va.part_o = g.dp_va_part_o; va.part_ml = g.dp_va_part_ml;
                va.k_stride0 = static_cast<int64_t>(nkv) * HEAD_DIM;
                va.v_stride0 = static_cast<int64_t>(nkv) * V_HEAD_DIM;
                va.bs = B_local_pad; va.max_q_len = 8; va.nq = NQ_DP4; va.nkv = nkv;
                va.sliding_window = is_swa ? sliding_window_ : -1;
                va.num_splits = is_swa ? 1 : 304;
                va.sink_bf16 = 1; va.append_extend_kv = 0; va.d_qk = HEAD_DIM; va.is_causal = 1;
                va.sm_scale = SM_SCALE_TARGET; va.k_scale_val = 1.0f; va.v_scale_val = 1.0f;
                va.done_cnt = nullptr;
                if (aql_->launch_verify_attn(va, st) != 0) throw std::runtime_error("dp4 graph verify_attn failed");

                // 4) Local full O-proj + Fused Residual Add + Post-Attn RMSNorm (ZERO AR!)
                gpu::quant_per_token_fp8_fnuz(g.dp_attn_out, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 8192, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 8192, g.dp_x_fp8, g.dp_x_fp8_s,
                                             lw.dp_wo_fp8, lw.dp_wo_fp8_s, g.dp_o_out, st) != 0) {
                    throw std::runtime_error("dp4 graph o_proj fp8 failed");
                }
                gpu::add_rmsnorm_bf16(g.dp_o_out, g.resid_a, lw.post_norm, g.norm_buf, M_local, H_DIM, EPS, st);

                // 5) Dense MLP (L0, 100% local) OR EP MoE (L1..47: router -> xGMI FP8 disp -> full I=2048 -> xGMI comb)
                if (is_dense) {
                    gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_local, 32768, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                                 lw.dp_gu_fp8, lw.dp_gu_fp8_s, g.dp_dense_gu, st) != 0) {
                        throw std::runtime_error("dp4 graph dense gu fp8 failed");
                    }
                    gpu::silu_mul_to_fp8_fnuz(g.dp_dense_gu, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 16384, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s,
                                                 lw.dp_dn_fp8, lw.dp_dn_fp8_s, g.dp_o_out, st) != 0) {
                        throw std::runtime_error("dp4 graph dense dn fp8 failed");
                    }
                } else {
                    V17MoeParams rp{};
                    rp.x = g.norm_buf; rp.router_w = lw.router_w; rp.router_bias = lw.router_b;
                    rp.ids = g.moe_ids; rp.tw = g.moe_tw; rp.router_part = g.moe_router_part;
                    rp.M = M_local; rp.with_router = 1; rp.ep_start = 0; rp.ep_end = 0;
                    if (aql_->launch_moe_router_only(rp, st) != 0) throw std::runtime_error("dp4 graph router failed");

                    Ep4Params ep_d{};
                    ep_d.rank = r; ep_d.M_local = M_local; ep_d.epoch = 0u;
                    ep_d.routing_mode = rmode;
                    for (int q = 0; q < tp_size_; ++q) ep_d.ipc[q] = aql_->ep4_ipcs()[q];
                    for (int x = 0; x < 8; ++x) ep_d.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
                    ep_d.x_local = g.norm_buf;
                    ep_d.ids_local = g.moe_ids;
                    ep_d.tw_local = g.moe_tw;
                    ep_d.ep_x_out = g.ep4_x_in;
                    ep_d.ep_ids_out = g.ep4_ids;
                    ep_d.ep_tw_out = g.ep4_tw;
                    if (aql_->launch_ep4_dispatch_fp8(ep_d, disp_grid, st) != 0) {
                        throw std::runtime_error("dp4 graph ep4_dispatch_fp8 failed");
                    }

                    V17MoeParams v17{};
                    v17.x = g.ep4_x_in;
                    v17.ids = g.ep4_ids; v17.tw = g.ep4_tw;
                    v17.xq_eo = g.moe_xq_v17; v17.xs_eo = g.moe_xs_v17;
                    v17.w13_p = lw.ep4_w13_v14; v17.w2_p = lw.ep4_w2_v14;
                    v17.inter_q = g.ep4_inter_q; v17.inter_s = g.ep4_inter_s;
                    v17.down = g.ep4_down; v17.out = g.ep4_y_out;
                    v17.sorted_slots = g.moe_v17_sorted_slots; v17.tile_exp = g.moe_v17_tile_exp;
                    v17.tile_beg = g.moe_v17_tile_beg; v17.tile_cnt = g.moe_v17_tile_cnt;
                    v17.exp_cnt = g.moe_v17_exp_cnt; v17.exp_off = g.moe_v17_exp_off; v17.num_tiles = g.moe_v17_num_tiles;
                    v17.M = M_global; v17.with_router = 0; v17.v16_pair = 1; v17.max_tiles = ep_max_t;
                    v17.ep_start = 0; v17.ep_end = ep_experts_per_rank_;  // Dispatch returns rank-local expert IDs.
                    v17.atomic_mode = use_atomic_down ? 3 : 0;
                    v17.force_m_blk = ep_m_blk;
                    v17.acc_f32 = g.moe_v17_acc_f32;
                    if (aql_->launch_ep4_moe_v17(v17, st) != 0) throw std::runtime_error("dp4 graph ep4_moe_v17 failed");

                    Ep4Params ep_c{};
                    ep_c.rank = r; ep_c.M_local = M_local; ep_c.epoch = 0u;
                    ep_c.routing_mode = rmode;
                    for (int q = 0; q < tp_size_; ++q) ep_c.ipc[q] = aql_->ep4_ipcs()[q];
                    for (int x = 0; x < 8; ++x) ep_c.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
                    ep_c.ep_y_in = g.ep4_y_out;
                    ep_c.y_local_out = g.ep4_local_out;
                    if (aql_->launch_ep4_combine_fp8(ep_c, disp_grid, st) != 0) {
                        throw std::runtime_error("dp4 graph ep4_combine_fp8 failed");
                    }
                }
            }

            // 6) Final L47 residual add + Final RMSNorm + aux capture + 100% LOCAL Full-Vocab LM-Head
            gpu::add_rmsnorm_bf16(g.ep4_local_out, g.resid_a, g.final_norm, g.norm_buf, M_local, H_DIM, EPS, st);
            const int final_aux = aux_slot_for_layer(NUM_LAYERS - 1);
            if (final_aux >= 0) {
                ops::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M_local, H_DIM, st);
            }
            if (head_mode == 1) {
                gpu::gemm_bf16_nt(aql_->blas(r), M_local, vocab_size_, H_DIM,
                                  g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_bf16);
                gpu::shard_argmax_bf16(g.dp_lm_logits_bf16, 0, vocab_size_, M_local,
                                       g.argmax_vals, g.argmax_ids, st);
            } else if (head_mode == 2) {
                gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M_local, vocab_size_, H_DIM,
                                         g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_f32);
                gpu::shard_topk64_lse_f32(
                    g.dp_lm_logits_f32, g.stoch_inv_t, g.stoch_draft_toks,
                    0, vocab_size_, M_local,
                    g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats, st);
            } else {
                gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M_local, vocab_size_, H_DIM,
                                         g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_f32);
            }
        }
    };

    if (!slot.captured) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& l0 = g.layers[0];
            const auto& l1 = g.layers[1];
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, l0.n_qkv_full, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, l0.dp_wq_fp8, l0.dp_wq_fp8_s, g.dp_qkv, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, l1.n_qkv_full, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, l1.dp_wq_fp8, l1.dp_wq_fp8_s, g.dp_qkv, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 8192, g.dp_x_fp8, g.dp_x_fp8_s, l0.dp_wo_fp8, l0.dp_wo_fp8_s, g.dp_o_out, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, 32768, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, l0.dp_gu_fp8, l0.dp_gu_fp8_s, g.dp_dense_gu, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s, l0.dp_dn_fp8, l0.dp_dn_fp8_s, g.dp_o_out, st);
            if (head_mode == 1) {
                gpu::gemm_bf16_nt(aql_->blas(r), M_local, vocab_size_, H_DIM, g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_bf16);
            } else {
                gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M_local, vocab_size_, H_DIM, g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_f32);
            }
            (void)hipStreamSynchronize(st);
        }
        bool ok = true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipStreamSynchronize(st);
            if (hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed) != hipSuccess) { ok = false; break; }
            emit_body(r);
            if (hipStreamEndCapture(st, &slot.graph[r]) != hipSuccess || !slot.graph[r] ||
                hipGraphInstantiate(&slot.exec[r], slot.graph[r], nullptr, nullptr, 0) != hipSuccess) {
                ok = false; break;
            }
        }
        if (ok) {
            slot.captured = true;
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipGraphLaunch(slot.exec[r], aql_->stream(r));
    }
}

void MiMoV2ModelPackage::materialize_dp4_dflash_ctx_kv(int M_local, bool sync_after) {
    if (!has_dflash_ || M_local <= 0) return;
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        gpu::gemm_bf16_nt(aql_->blas(r), M_local, H_DIM, 5 * H_DIM, g.aux_cat, g.dp_df_fc_bf16, g.dp_o_out);
        gpu::rmsnorm_quant_fp8_fnuz(g.dp_o_out, g.df_hnorm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
        if (aql_->gemm_fp8_scaled_nt(r, M_local, 10240, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                     g.dp_df_flat_kv_fp8, g.dp_df_flat_kv_fp8_s, g.dp_df_flat_kv, st) != 0) {
            throw std::runtime_error("dp4 materialize_dp4_dflash_ctx_kv fp8 failed");
        }
        const uint16_t* kn5[5];
        uint16_t* kc5[5];
        uint16_t* vc5[5];
        for (int i = 0; i < 5; ++i) {
            kn5[i] = g.df_layers[i].k_norm;
            kc5[i] = g.dp_df_k[i];
            vc5[i] = g.dp_df_v[i];
        }
        ops::dflash_ctx_kv_scatter(
            g.dp_df_flat_kv, kn5, g.cs_swa, g.dyn_pos, g.dyn_loc, kc5, vc5,
            8 * 128, 8 * 128, M_local, EPS, DFLASH_V_SCALE, st, /*nkv=*/8);
    }
    if (sync_after) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
    }
}

void MiMoV2ModelPackage::capture_or_launch_dp4_draft_graph(int B_local_pad) {
    const int M_local = B_local_pad * 8;
    auto& slot = dp4_draft_graphs_[B_local_pad];
    auto emit_body = [&](int r_only) {
        const int r0 = (r_only >= 0) ? r_only : 0;
        const int r1 = (r_only >= 0) ? (r_only + 1) : tp_size_;
        for (int r = r0; r < r1; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.df_emb, M_local, H_DIM, st);
            gpu::rmsnorm_quant_fp8_fnuz(g.df_emb, g.df_layers[0].in_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
            for (int di = 0; di < 5; ++di) {
                const auto& dl = g.df_layers[di];
                if (aql_->gemm_fp8_scaled_nt(r, M_local, 10240, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_qkv_fp8, dl.dp_qkv_fp8_s, g.dp_df_qkv_tmp, st) != 0) {
                    throw std::runtime_error("dp4 draft qkv fp8 failed");
                }
                ops::dflash_qkv_norm_rope_kv(
                    g.dp_df_qkv_tmp, dl.q_norm, dl.k_norm, g.cs_swa,
                    g.batch_df_pos, g.batch_df_loc, g.dp_df_q, g.dp_df_k[di], g.dp_df_v[di],
                    M_local, NQ_DP4, 8, EPS, 1.0f, st);

                VerifyAttnParams dva{};
                dva.q = g.dp_df_q; dva.k_cache = g.dp_df_k[di]; dva.v_cache = g.dp_df_v[di];
                dva.qo_indptr = g.dyn_q_offsets; dva.kv_indptr = g.dyn_kv_offsets; dva.kv_indices = g.dyn_kv_slots;
                dva.cache_loc = g.batch_df_loc_i32; dva.sinks = dl.dp_sink; dva.out = g.dp_df_attn;
                dva.part_o = g.dp_va_part_o; dva.part_ml = g.dp_va_part_ml;
                dva.k_stride0 = 8 * 128; dva.v_stride0 = 8 * 128;
                dva.bs = B_local_pad; dva.max_q_len = 8; dva.nq = NQ_DP4; dva.nkv = 8; dva.sliding_window = -1;
                dva.num_splits = (B_local_pad == 1) ? 33 : (B_local_pad <= 4 ? B_local_pad * 17 : (B_local_pad <= 8 ? B_local_pad * 9 : 304));
                dva.sink_bf16 = 1; dva.append_extend_kv = 1; dva.d_qk = 128; dva.is_causal = 0;
                dva.sm_scale = SM_SCALE_DFLASH; dva.k_scale_val = 1.0f; dva.v_scale_val = 1.0f;
                dva.done_cnt = nullptr;
                if (aql_->launch_verify_attn(dva, st) != 0) throw std::runtime_error("dp4 draft verify_attn failed");

                gpu::quant_per_token_fp8_fnuz(g.dp_df_attn, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 8192, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 8192, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_o_fp8, dl.dp_o_fp8_s, g.dp_o_out, st) != 0) {
                    throw std::runtime_error("dp4 draft o_proj fp8 failed");
                }
                gpu::add_rmsnorm_quant_fp8_fnuz(g.dp_o_out, g.df_emb, dl.post_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, 32768, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_gu_fp8, dl.dp_gu_fp8_s, g.dp_dense_gu, st) != 0) {
                    throw std::runtime_error("dp4 draft gu fp8 failed");
                }
                gpu::silu_mul_to_fp8_fnuz(g.dp_dense_gu, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 16384, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_dn_fp8, dl.dp_dn_fp8_s, g.dp_o_out, st) != 0) {
                    throw std::runtime_error("dp4 draft dn fp8 failed");
                }
                const uint16_t* next_norm = (di < 4) ? g.df_layers[di + 1].in_norm : g.df_norm;
                gpu::add_rmsnorm_quant_fp8_fnuz(g.dp_o_out, g.df_emb, next_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
            }
            if (aql_->gemm_fp8_scaled_nt(r, M_local, vocab_size_, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                         g.dp_lm_fp8, g.dp_lm_fp8_s, g.dp_lm_logits_bf16, st) != 0) {
                throw std::runtime_error("dp4 draft lm_head fp8 failed");
            }
            gpu::shard_argmax_bf16(g.dp_lm_logits_bf16, 0, vocab_size_, M_local,
                                   g.argmax_vals, g.argmax_ids, st);
        }
    };

    if (!slot.captured) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& dl = g.df_layers[0];
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, 10240, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, dl.dp_qkv_fp8, dl.dp_qkv_fp8_s, g.dp_df_qkv_tmp, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 8192, g.dp_x_fp8, g.dp_x_fp8_s, dl.dp_o_fp8, dl.dp_o_fp8_s, g.dp_o_out, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, 32768, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, dl.dp_gu_fp8, dl.dp_gu_fp8_s, g.dp_dense_gu, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s, dl.dp_dn_fp8, dl.dp_dn_fp8_s, g.dp_o_out, st);
            (void)aql_->gemm_fp8_scaled_nt(r, M_local, vocab_size_, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s, g.dp_lm_fp8, g.dp_lm_fp8_s, g.dp_lm_logits_bf16, st);
            (void)hipStreamSynchronize(st);
        }
        bool ok = true;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipStreamSynchronize(st);
            if (hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed) != hipSuccess) { ok = false; break; }
            emit_body(r);
            if (hipStreamEndCapture(st, &slot.graph[r]) != hipSuccess || !slot.graph[r] ||
                hipGraphInstantiate(&slot.exec[r], slot.graph[r], nullptr, nullptr, 0) != hipSuccess) {
                ok = false; break;
            }
        }
        if (ok) {
            slot.captured = true;
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipGraphLaunch(slot.exec[r], aql_->stream(r));
    }
}

void MiMoV2ModelPackage::run_dp4_dflash_draft_batch(
    const std::array<std::vector<GenerationRequest*>, kMaxGpus>& rank_reqs,
    const std::array<std::vector<int32_t>, kMaxGpus>& rank_bonus,
    const std::array<std::vector<int>, kMaxGpus>& rank_new_prefs,
    int B_local_pad,
    std::array<std::vector<std::vector<int32_t>>, kMaxGpus>& out_drafts) {
    const int M_local = B_local_pad * 8;
    for (int r = 0; r < tp_size_; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        out_drafts[r].assign(static_cast<size_t>(Br), {});
        std::vector<int64_t> h_tids(M_local, MASK_TOKEN_ID), h_pos(M_local, 0), h_loc(M_local, 0);
        std::vector<int32_t> h_loc32(M_local, 0), h_q_offs(B_local_pad + 1, 0), h_kv_offs(B_local_pad + 1, 0), h_kv_slots;
        for (int b = 0; b < Br; ++b) {
            auto* req = rank_reqs[r][b];
            const int pref = rank_new_prefs[r][b];
            const int df_beg = std::max(0, pref - 1024);
            h_kv_slots.insert(h_kv_slots.end(), req->kv_slot_ids.begin() + df_beg, req->kv_slot_ids.begin() + pref);
            h_kv_offs[b + 1] = static_cast<int32_t>(h_kv_slots.size());
            h_q_offs[b + 1] = (b + 1) * 8;
            h_tids[b * 8 + 0] = rank_bonus[r][b];
            for (int j = 1; j < 8; ++j) h_tids[b * 8 + j] = MASK_TOKEN_ID;
            for (int j = 0; j < 8; ++j) {
                h_pos[b * 8 + j] = pref + j;
                h_loc[b * 8 + j] = req->kv_slot_ids[pref + j];
                h_loc32[b * 8 + j] = req->kv_slot_ids[pref + j];
            }
        }
        for (int b = Br; b < B_local_pad; ++b) {
            h_kv_offs[b + 1] = h_kv_offs[b];
            h_q_offs[b + 1] = (b + 1) * 8;
        }
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.batch_df_pos, h_pos.data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.batch_df_loc, h_loc.data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.batch_df_loc_i32, h_loc32.data(), M_local * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_q_offsets, h_q_offs.data(), (B_local_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_kv_offsets, h_kv_offs.data(), (B_local_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (!h_kv_slots.empty()) {
            (void)hipMemcpyAsync(g.dyn_kv_slots, h_kv_slots.data(), h_kv_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
    }

    capture_or_launch_dp4_draft_graph(B_local_pad);

    std::array<std::vector<int32_t>, kMaxGpus> ai;
    for (int r = 0; r < tp_size_; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        if (Br <= 0) continue;
        ai[r].resize(Br * 8);
        (void)hipSetDevice(r);
        (void)hipMemcpyAsync(ai[r].data(), gpus_[r].argmax_ids, Br * 8 * sizeof(int32_t),
                             hipMemcpyDeviceToHost, aql_->stream(r));
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(aql_->stream(r));
        const int Br = static_cast<int>(rank_reqs[r].size());
        for (int b = 0; b < Br; ++b) {
            out_drafts[r][b].resize(7);
            for (int j = 0; j < 7; ++j) out_drafts[r][b][j] = ai[r][b * 8 + j + 1];
        }
    }
}

std::unordered_map<std::string, StepOutput> MiMoV2ModelPackage::spec_decode_batch_dp4_ep4(
    const std::vector<GenerationRequest*>& reqs) {
    sync_bulk_slice();
    solo_res_synced_ = false;
    invalidate_gpu_resident_batch_state();
    auto t0 = std::chrono::steady_clock::now();
    const int B = static_cast<int>(reqs.size());
    ++dp4_ep4_steps_total_;

    std::array<std::vector<GenerationRequest*>, kMaxGpus> rank_reqs;
    std::vector<GenerationRequest*> unassigned;
    for (auto* req : reqs) {
        if (req->dp_rank >= 0 && req->dp_rank < tp_size_ &&
            static_cast<int>(rank_reqs[req->dp_rank].size()) < DP4_MAX_LOCAL_B) {
            rank_reqs[req->dp_rank].push_back(req);
        } else {
            if (req->dp_rank >= 0) {
                ensure_kv_on_tp4(*req);
                req->dp_rank = -1;
                req->dp4_kv_valid_len = 0;
            }
            unassigned.push_back(req);
        }
    }
    for (auto* req : unassigned) {
        int best_r = 0;
        for (int r = 1; r < tp_size_; ++r) {
            if (rank_reqs[r].size() < rank_reqs[best_r].size()) best_r = r;
        }
        req->dp_rank = best_r;
        req->dp4_kv_valid_len = 0;
        rank_reqs[best_r].push_back(req);
    }

    ensure_kv_on_dp4(reqs);

    int max_br = 1;
    for (int r = 0; r < tp_size_; ++r) max_br = std::max(max_br, static_cast<int>(rank_reqs[r].size()));
    const int B_local_pad = pick_graph_bucket(max_br);
    const int M_local = B_local_pad * 8;

    bool all_greedy_no_pen = true;
    bool any_exact_sample = false;
    for (auto* req : reqs) {
        const auto& sp = req->sampling;
        const bool need_exact = req->needs_slow_sampling() || (!sp.is_greedy() && (sp.top_k > 64 || sp.seed.has_value()));
        if (need_exact) any_exact_sample = true;
        if (!sp.is_greedy() || need_exact) all_greedy_no_pen = false;
    }
    const int head_mode = all_greedy_no_pen ? 1 : (!any_exact_sample ? 2 : 0);
    std::array<std::vector<std::array<int32_t, 7>>, kMaxGpus> rank_draft_cands;
    for (int r = 0; r < tp_size_; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        rank_draft_cands[r].resize(Br);
        std::vector<int64_t> h_tids(M_local, MASK_TOKEN_ID), h_pos(M_local, 0), h_loc(M_local, 0), h_swa_loc(M_local, 0);
        std::vector<int32_t> h_loc32(M_local, 0), h_swa_loc32(M_local, 0);
        std::vector<int32_t> kv_slots_flat, swa_slots_flat;
        std::vector<int32_t> kv_offs(B_local_pad + 1, 0), swa_offs(B_local_pad + 1, 0), q_offs(B_local_pad + 1, 0);
        std::vector<float> h_inv_t;
        std::vector<int32_t> h_dtoks;
        if (head_mode == 2) {
            h_inv_t.assign(M_local, 1.0f);
            h_dtoks.assign(M_local, -1);
        }
        for (int b = 0; b < Br; ++b) {
            auto* req = rank_reqs[r][b];
            const int pref = req->total_len() - 1;
            const bool use_swa_ring = (swa_ring_pool_ && req->swa_ring_slot >= 0);
            const int32_t rb = use_swa_ring ? (1 + req->swa_ring_slot * swa_ring_stride_) : 0;
            const bool hd = (req->pending_draft_tokens.size() >= 7);
            h_tids[b * 8 + 0] = req->output_token_ids.back();
            for (int j = 0; j < 7; ++j) {
                int32_t dt = hd ? req->pending_draft_tokens[j] : static_cast<int32_t>(MASK_TOKEN_ID);
                rank_draft_cands[r][b][j] = dt;
                h_tids[b * 8 + 1 + j] = dt;
            }
            for (int j = 0; j < 8; ++j) {
                const int pos = pref + j;
                h_pos[b * 8 + j] = pos;
                h_loc[b * 8 + j] = req->kv_slot_ids[pos];
                h_loc32[b * 8 + j] = req->kv_slot_ids[pos];
                const int32_t sl = use_swa_ring ? (rb + (pos % swa_ring_stride_)) : req->kv_slot_ids[pos];
                h_swa_loc[b * 8 + j] = sl;
                h_swa_loc32[b * 8 + j] = sl;
            }
            int total_kv_b = pref + 8;
            kv_slots_flat.insert(kv_slots_flat.end(), req->kv_slot_ids.begin(), req->kv_slot_ids.begin() + total_kv_b);
            kv_offs[b + 1] = static_cast<int32_t>(kv_slots_flat.size());
            int swa_start = std::max(0, pref - sliding_window_);
            if (use_swa_ring) {
                for (int p = swa_start; p < total_kv_b; ++p) {
                    swa_slots_flat.push_back(rb + (p % swa_ring_stride_));
                }
            } else {
                swa_slots_flat.insert(swa_slots_flat.end(),
                                      req->kv_slot_ids.begin() + swa_start,
                                      req->kv_slot_ids.begin() + total_kv_b);
            }
            swa_offs[b + 1] = static_cast<int32_t>(swa_slots_flat.size());
            q_offs[b + 1] = (b + 1) * 8;
            if (head_mode == 2) {
                float it = req->sampling.is_greedy() ? 1.0f : (1.0f / std::max(req->sampling.temperature, 1e-5f));
                for (int j = 0; j < 8; ++j) {
                    h_inv_t[b * 8 + j] = it;
                    h_dtoks[b * 8 + j] = (hd && j < 7) ? rank_draft_cands[r][b][j] : -1;
                }
            }
        }
        for (int b = Br; b < B_local_pad; ++b) {
            for (int j = 0; j < 8; ++j) {
                kv_slots_flat.push_back(0);
                swa_slots_flat.push_back(0);
            }
            kv_offs[b + 1] = static_cast<int32_t>(kv_slots_flat.size());
            swa_offs[b + 1] = static_cast<int32_t>(swa_slots_flat.size());
            q_offs[b + 1] = (b + 1) * 8;
        }

        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_pos, h_pos.data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, h_loc.data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc_i32, h_loc32.data(), M_local * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_swa_loc, h_swa_loc.data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_swa_loc_i32, h_swa_loc32.data(), M_local * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (!kv_slots_flat.empty()) {
            (void)hipMemcpyAsync(g.dyn_kv_slots, kv_slots_flat.data(), kv_slots_flat.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.dyn_kv_offsets, kv_offs.data(), (B_local_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_q_offsets, q_offs.data(), (B_local_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (!swa_slots_flat.empty()) {
            (void)hipMemcpyAsync(g.dyn_swa_slots, swa_slots_flat.data(), swa_slots_flat.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.dyn_swa_offsets, swa_offs.data(), (B_local_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (head_mode == 2) {
            (void)hipMemcpyAsync(g.stoch_inv_t, h_inv_t.data(), M_local * sizeof(float), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.stoch_draft_toks, h_dtoks.data(), M_local * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
    }

    auto t_ver0 = std::chrono::steady_clock::now();
    capture_or_launch_dp4_verify_graph(B_local_pad, head_mode);
    std::array<std::vector<std::vector<int32_t>>, kMaxGpus> rank_accepted;
    std::array<std::vector<std::vector<TokenLogprobInfo>>, kMaxGpus> rank_logprobs;
    std::array<std::vector<int32_t>, kMaxGpus> rank_bonus;
    std::array<std::vector<int>, kMaxGpus> rank_new_prefs;
    std::array<std::vector<int64_t>, kMaxGpus> rank_ctx_pos, rank_ctx_loc;
    for (int r = 0; r < tp_size_; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        rank_accepted[r].resize(Br);
        rank_logprobs[r].resize(Br);
        rank_bonus[r].assign(Br, 0);
        rank_new_prefs[r].assign(Br, 0);
        rank_ctx_pos[r].assign(M_local, 0);
        rank_ctx_loc[r].assign(M_local, -1);
    }
    if (head_mode == 1) {
        std::array<std::vector<int32_t>, kMaxGpus> preds;
        for (int r = 0; r < tp_size_; ++r) {
            const int Br = static_cast<int>(rank_reqs[r].size());
            if (Br <= 0) continue;
            preds[r].resize(Br * 8);
            (void)hipSetDevice(r);
            (void)hipMemcpyAsync(preds[r].data(), gpus_[r].argmax_ids, Br * 8 * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, aql_->stream(r));
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
            const int Br = static_cast<int>(rank_reqs[r].size());
            for (int b = 0; b < Br; ++b) {
                auto* req = rank_reqs[r][b];
                std::vector<int32_t> acc;
                acc.reserve(8);
                const bool hd = (req->pending_draft_tokens.size() >= 7);
                for (int j = 0; j < 7; ++j) {
                    int32_t pred = preds[r][b * 8 + j];
                    acc.push_back(pred);
                    if (!hd || pred != rank_draft_cands[r][b][j]) break;
                    if (j == 6) acc.push_back(preds[r][b * 8 + 7]);
                }
                int al = std::clamp(static_cast<int>(acc.size()), 1, 8);
                int pref = req->total_len() - 1;
                rank_bonus[r][b] = acc.back();
                rank_new_prefs[r][b] = pref + al;
                req->dp4_kv_valid_len = pref + al;
                for (int j = 0; j < al; ++j) {
                    rank_ctx_pos[r][b * 8 + j] = pref + j;
                    rank_ctx_loc[r][b * 8 + j] = req->kv_slot_ids[pref + j];
                }
                rank_accepted[r][b] = std::move(acc);
            }
        }
    } else if (head_mode == 2) {
        std::array<std::vector<float>, kMaxGpus> s_vals, s_stats;
        std::array<std::vector<int32_t>, kMaxGpus> s_ids;
        for (int r = 0; r < tp_size_; ++r) {
            const int Br = static_cast<int>(rank_reqs[r].size());
            if (Br <= 0) continue;
            s_vals[r].resize(static_cast<size_t>(Br * 8) * 64);
            s_ids[r].resize(static_cast<size_t>(Br * 8) * 64);
            s_stats[r].resize(static_cast<size_t>(Br * 8) * 4);
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipMemcpyAsync(s_vals[r].data(), gpus_[r].stoch_top_vals, s_vals[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(s_ids[r].data(), gpus_[r].stoch_top_ids, s_ids[r].size() * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(s_stats[r].data(), gpus_[r].stoch_stats, s_stats[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        thread_local std::mt19937_64 rng(std::random_device{}());
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        auto sample_local_row = [&](int r, int row, const SamplingParams& sp, int32_t dtok, bool do_reject, bool& accepted_draft) -> int32_t {
            accepted_draft = false;
            float gmax = s_stats[r][row * 4 + 0];
            if (sp.is_greedy()) {
                int32_t bi = s_ids[r][row * 64];
                if (do_reject && dtok >= 0 && bi == dtok) accepted_draft = true;
                return bi;
            }
            double total_z = static_cast<double>(s_stats[r][row * 4 + 1]);
            float dtok_val = s_stats[r][row * 4 + 2];
            bool has_dtok_val = (s_stats[r][row * 4 + 3] > 0.5f);
            std::pair<float, int32_t> cand[65];
            int nc = 0;
            bool dtok_in_cand = false;
            const float* vp = s_vals[r].data() + static_cast<size_t>(row) * 64;
            const int32_t* ip = s_ids[r].data() + static_cast<size_t>(row) * 64;
            for (int k = 0; k < 64; ++k) {
                if (ip[k] < 0) break;
                cand[nc++] = {vp[k], ip[k]};
                if (ip[k] == dtok) dtok_in_cand = true;
            }
            if (do_reject && dtok >= 0 && has_dtok_val && !dtok_in_cand) {
                cand[nc++] = {dtok_val, dtok};
            }
            if (nc == 0) return 0;
            std::sort(cand, cand + nc, [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            int k_lim = (sp.top_k > 0 && sp.top_k < nc) ? sp.top_k : nc;
            double probs[65];
            double top_z = 0.0;
            for (int i = 0; i < k_lim; ++i) {
                double p = std::exp(static_cast<double>(cand[i].first - gmax));
                probs[i] = p;
                top_z += p;
            }
            double denom = (sp.top_k > 0 && sp.top_k < nc) ? top_z : std::max(total_z, top_z);
            for (int i = 0; i < k_lim; ++i) probs[i] /= denom;
            int keep = k_lim;
            if (sp.min_p > 0.0f) {
                double thr = probs[0] * static_cast<double>(sp.min_p);
                int c = 0;
                while (c < keep && probs[c] >= thr) ++c;
                keep = std::max(1, c);
            }
            if (sp.top_p < 1.0f) {
                double cum = 0.0;
                int c = 0;
                for (; c < keep; ++c) {
                    cum += probs[c];
                    if (cum >= static_cast<double>(sp.top_p)) { ++c; break; }
                }
                keep = std::max(1, c);
            }
            double renorm = 0.0;
            for (int i = 0; i < keep; ++i) renorm += probs[i];
            if (renorm > 0.0) {
                for (int i = 0; i < keep; ++i) probs[i] /= renorm;
            }
            if (do_reject && dtok >= 0) {
                int didx = -1;
                double pd = 0.0;
                for (int i = 0; i < keep; ++i) {
                    if (cand[i].second == dtok) { didx = i; pd = probs[i]; break; }
                }
                if (didx >= 0 && u01(rng) < pd) {
                    accepted_draft = true;
                    return dtok;
                }
                if (didx >= 0 && keep > 1) {
                    probs[didx] = 0.0;
                    double rem = 0.0;
                    for (int i = 0; i < keep; ++i) rem += probs[i];
                    if (rem <= 1e-12) probs[didx] = 1.0;
                }
            }
            double tot = 0.0;
            for (int i = 0; i < keep; ++i) tot += probs[i];
            double u = u01(rng) * tot;
            double acc_p = 0.0;
            for (int i = 0; i < keep; ++i) {
                acc_p += probs[i];
                if (u <= acc_p) return cand[i].second;
            }
            return cand[keep - 1].second;
        };

        for (int r = 0; r < tp_size_; ++r) {
            const int Br = static_cast<int>(rank_reqs[r].size());
            for (int b = 0; b < Br; ++b) {
                auto* req = rank_reqs[r][b];
                const bool hd = (req->pending_draft_tokens.size() >= 7);
                std::vector<int32_t> acc;
                acc.reserve(8);
                bool all_acc = true;
                for (int j = 0; j < 7; ++j) {
                    bool hit = false;
                    int32_t tok = sample_local_row(r, b * 8 + j, req->sampling, hd ? rank_draft_cands[r][b][j] : -1, hd, hit);
                    acc.push_back(tok);
                    if (!hd || !hit) { all_acc = false; break; }
                }
                if (all_acc) {
                    bool dummy = false;
                    acc.push_back(sample_local_row(r, b * 8 + 7, req->sampling, -1, false, dummy));
                }
                int al = std::clamp(static_cast<int>(acc.size()), 1, 8);
                int pref = req->total_len() - 1;
                rank_bonus[r][b] = acc.back();
                rank_new_prefs[r][b] = pref + al;
                req->dp4_kv_valid_len = pref + al;
                for (int j = 0; j < al; ++j) {
                    rank_ctx_pos[r][b * 8 + j] = pref + j;
                    rank_ctx_loc[r][b * 8 + j] = req->kv_slot_ids[pref + j];
                }
                rank_accepted[r][b] = std::move(acc);
            }
        }
    } else {
        for (int r = 0; r < tp_size_; ++r) {
            const int Br = static_cast<int>(rank_reqs[r].size());
            if (Br <= 0) continue;
            std::vector<GpuRowSampleJob> jobs(static_cast<size_t>(Br));
            for (int b = 0; b < Br; ++b) {
                auto* req = rank_reqs[r][b];
                jobs[b].req = req;
                jobs[b].block_size = 8;
                jobs[b].row_start = b * 8;
                jobs[b].has_draft = (req->pending_draft_tokens.size() >= 7);
                jobs[b].draft_cands = jobs[b].has_draft ? rank_draft_cands[r][b].data() : nullptr;
                jobs[b].generated_base = static_cast<int>(req->output_token_ids.size());
            }
            sample_rows_gpu_zero_d2h(
                jobs, Br * 8, /*compute_lm_head=*/false, /*from_bulk=*/false, /*stream_sel=*/0,
                /*dp_local_rank=*/r, rank_accepted[r], rank_logprobs[r]);
            for (int b = 0; b < Br; ++b) {
                auto* req = rank_reqs[r][b];
                auto& acc = rank_accepted[r][b];
                int al = std::clamp(static_cast<int>(acc.size()), 1, 8);
                int pref = req->total_len() - 1;
                rank_bonus[r][b] = acc.back();
                rank_new_prefs[r][b] = pref + al;
                req->dp4_kv_valid_len = pref + al;
                for (int j = 0; j < al; ++j) {
                    rank_ctx_pos[r][b * 8 + j] = pref + j;
                    rank_ctx_loc[r][b * 8 + j] = req->kv_slot_ids[pref + j];
                }
            }
        }
    }

    auto t_ver1 = std::chrono::steady_clock::now();
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_pos, rank_ctx_pos[r].data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, rank_ctx_loc[r].data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
    }
    materialize_dp4_dflash_ctx_kv(M_local, /*sync_after=*/!dp4_draft_graphs_[B_local_pad].captured);
    auto t_ctx1 = std::chrono::steady_clock::now();

    std::array<std::vector<std::vector<int32_t>>, kMaxGpus> next_drafts;
    run_dp4_dflash_draft_batch(rank_reqs, rank_bonus, rank_new_prefs, B_local_pad, next_drafts);
    auto t_end = std::chrono::steady_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    static const bool prof_dp4 = (std::getenv("LAMINAR_DP4_PROF") != nullptr);
    if (prof_dp4 && (dp4_ep4_steps_total_ <= 15 || (dp4_ep4_steps_total_ % 25 == 0))) {
        double prep_ms = std::chrono::duration<double, std::milli>(t_ver0 - t0).count();
        double ver_ms = std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();
        double ctx_ms = std::chrono::duration<double, std::milli>(t_ctx1 - t_ver1).count();
        double df_ms = std::chrono::duration<double, std::milli>(t_end - t_ctx1).count();
        std::fprintf(stderr, "[DP%d PROF] step=%lld B=%d Blp=%d hm=%d tot=%.2fms (prep=%.2f ver=%.2f ctx=%.2f df=%.2f)\n",
                     tp_size_, static_cast<long long>(dp4_ep4_steps_total_), B, B_local_pad, head_mode,
                     ms, prep_ms, ver_ms, ctx_ms, df_ms);
    }
    std::unordered_map<std::string, StepOutput> results;
    results.reserve(static_cast<size_t>(B));
    for (int r = 0; r < tp_size_; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        for (int b = 0; b < Br; ++b) {
            StepOutput so;
            so.next_token_ids = std::move(rank_accepted[r][b]);
            so.token_logprobs = std::move(rank_logprobs[r][b]);
            so.accepted_count = static_cast<int>(so.next_token_ids.size());
            so.spec_steps_executed = 1;
            so.spec_draft_tokens_proposed = (rank_reqs[r][b]->pending_draft_tokens.size() >= 7) ? 7 : 0;
            so.draft_next_tokens = std::move(next_drafts[r][b]);
            so.step_ms = ms;
            so.used_aql_switch = true;
            results.emplace(rank_reqs[r][b]->request_id, std::move(so));
        }
    }
    return results;
}

std::unordered_map<std::string, StepOutput> MiMoV2ModelPackage::spec_decode_batch(
    const std::vector<GenerationRequest*>& reqs) {
    solo_res_synced_ = false;
    const int B = static_cast<int>(reqs.size());
    if (!has_dflash_ || B <= 0) return decode_step(reqs);
    const bool can_dp4 = (dp4_ep4_ready_ && B >= cfg_.dp4_ep4_min_bs && B <= tp_size_ * DP4_MAX_LOCAL_B);
    if (can_dp4) {
        for (auto* req : reqs) {
            int pref = req->total_len() - 1;
            if (static_cast<int>(req->kv_slot_ids.size()) < pref + 16) {
                return decode_step(reqs);
            }
        }
        return spec_decode_batch_dp4_ep4(reqs);
    }
    if (supports_gpu_resident_batch(reqs)) {
        return spec_decode_batch_burst(reqs, 1);
    }
    if (B > 64) {
        std::unordered_map<std::string, StepOutput> merged;
        merged.reserve(static_cast<size_t>(B));
        for (int b0 = 0; b0 < B; b0 += 64) {
            int b1 = std::min(B, b0 + 64);
            std::vector<GenerationRequest*> sub(reqs.begin() + b0, reqs.begin() + b1);
            auto part = spec_decode_batch(sub);
            for (auto& [k, v] : part) merged.emplace(k, std::move(v));
        }
        return merged;
    }
    sync_bulk_slice();
    ensure_kv_on_tp4_batch(reqs);
    ++tp4_batch_steps_total_;

    // Determine desired adaptive block_size W for this batch and check available draft length.
    const int next_target_blk = choose_batch_block_size(reqs);
    int W = next_target_blk;
    // Keep verify W in {4, 5, 6, 8, 16} (note: persistent_layer_m16 requires even M=16 when M>8!).
    int min_avail_draft = 15;
    bool any_has_draft = false;
    for (auto* req : reqs) {
        if (!req->pending_draft_tokens.empty()) {
            any_has_draft = true;
            min_avail_draft = std::min(min_avail_draft, static_cast<int>(req->pending_draft_tokens.size()));
        }
    }
    if (any_has_draft && W > min_avail_draft + 1) {
        W = std::max(3, min_avail_draft + 1);
        // Keep W in our discrete graph-cacheable set {3, 4, 5, 6, 8, 16}
        if (W > 8 && W < 16) W = 8;
        else if (W == 7) W = 6;
    }
    const int K = W - 1;
    const int need_extra = std::max(16, W * 2);
    for (auto* req : reqs) {
        int pref = req->total_len() - 1;
        if (static_cast<int>(req->kv_slot_ids.size()) < pref + need_extra) {
            return decode_step(reqs);
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    const int B_pad = pick_graph_bucket(B);
    const int M = B * W;
    const int M_pad = B_pad * W;
    std::vector<int64_t> h_tids(M_pad, MASK_TOKEN_ID), h_pos(M_pad, 0), h_loc(M_pad, 0), h_swa_loc(M_pad, 0);
    std::vector<int32_t> h_loc32(M_pad, 0), h_swa_loc32(M_pad, 0);
    std::vector<int32_t> kv_slots_flat, swa_slots_flat;
    std::vector<int32_t> kv_offs(B_pad + 1, 0), swa_offs(B_pad + 1, 0), q_offs(B_pad + 1, 0);
    std::vector<std::array<int32_t, 15>> draft_cands(B);
    std::vector<uint8_t> req_has_draft(B, 0);

    for (int b = 0; b < B; ++b) {
        auto* req = reqs[b];
        int pref = req->total_len() - 1;
        const bool use_swa_ring = (swa_ring_pool_ && req->swa_ring_slot >= 0);
        const int32_t rb = use_swa_ring ? (1 + req->swa_ring_slot * swa_ring_stride_) : 0;
        const bool hd = (static_cast<int>(req->pending_draft_tokens.size()) >= K);
        req_has_draft[b] = hd ? 1 : 0;
        h_tids[b * W + 0] = req->output_token_ids.back();
        for (int j = 0; j < K; ++j) {
            int32_t dt = hd ? req->pending_draft_tokens[j] : static_cast<int32_t>(MASK_TOKEN_ID);
            draft_cands[b][j] = dt;
            h_tids[b * W + 1 + j] = dt;
        }
        for (int j = 0; j < W; ++j) {
            int pos = pref + j;
            h_pos[b * W + j] = pos;
            h_loc[b * W + j] = req->kv_slot_ids[pos];
            h_loc32[b * W + j] = req->kv_slot_ids[pos];
            int32_t sl = use_swa_ring ? (rb + (pos % swa_ring_stride_)) : req->kv_slot_ids[pos];
            h_swa_loc[b * W + j] = sl;
            h_swa_loc32[b * W + j] = sl;
        }
        int total_kv_b = pref + W;
        kv_slots_flat.insert(kv_slots_flat.end(), req->kv_slot_ids.begin(), req->kv_slot_ids.begin() + total_kv_b);
        kv_offs[b + 1] = static_cast<int32_t>(kv_slots_flat.size());
        int swa_start = std::max(0, pref - sliding_window_);
        if (use_swa_ring) {
            for (int p = swa_start; p < total_kv_b; ++p) {
                swa_slots_flat.push_back(rb + (p % swa_ring_stride_));
            }
        } else {
            swa_slots_flat.insert(swa_slots_flat.end(),
                                  req->kv_slot_ids.begin() + swa_start,
                                  req->kv_slot_ids.begin() + total_kv_b);
        }
        swa_offs[b + 1] = static_cast<int32_t>(swa_slots_flat.size());
        q_offs[b + 1] = (b + 1) * W;
    }
    for (int b = B; b < B_pad; ++b) {
        for (int j = 0; j < W; ++j) {
            kv_slots_flat.push_back(0);
            swa_slots_flat.push_back(0);
        }
        kv_offs[b + 1] = static_cast<int32_t>(kv_slots_flat.size());
        swa_offs[b + 1] = static_cast<int32_t>(swa_slots_flat.size());
        q_offs[b + 1] = (b + 1) * W;
    }

    bool all_greedy_no_pen = true;
    bool any_penalties = false;
    for (auto* req : reqs) {
        const auto& sp = req->sampling;
        const bool has_slow = req->needs_slow_sampling() || (!sp.is_greedy() && (sp.top_k > 64 || sp.seed.has_value()));
        if (has_slow) any_penalties = true;
        if (!sp.is_greedy() || has_slow) all_greedy_no_pen = false;
    }
    std::vector<float> h_inv_t;
    std::vector<int32_t> h_dtoks;
    if (!all_greedy_no_pen && !any_penalties) {
        h_inv_t.resize(M_pad, 1.0f);
        h_dtoks.resize(M_pad, -1);
        for (int b = 0; b < B; ++b) {
            auto* req = reqs[b];
            float it = req->sampling.is_greedy() ? 1.0f : (1.0f / std::max(req->sampling.temperature, 1e-5f));
            bool hd = (req_has_draft[b] != 0);
            for (int j = 0; j < W; ++j) {
                h_inv_t[b * W + j] = it;
                h_dtoks[b * W + j] = (hd && j < K) ? draft_cands[b][j] : -1;
            }
        }
    }
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), M_pad * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_pos, h_pos.data(), M_pad * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, h_loc.data(), M_pad * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc_i32, h_loc32.data(), M_pad * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_swa_loc, h_swa_loc.data(), M_pad * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_swa_loc_i32, h_swa_loc32.data(), M_pad * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (!kv_slots_flat.empty()) {
            (void)hipMemcpyAsync(g.dyn_kv_slots, kv_slots_flat.data(), kv_slots_flat.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.dyn_kv_offsets, kv_offs.data(), (B_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_q_offsets, q_offs.data(), (B_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (!swa_slots_flat.empty()) {
            (void)hipMemcpyAsync(g.dyn_swa_slots, swa_slots_flat.data(), swa_slots_flat.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.dyn_swa_offsets, swa_offs.data(), (B_pad + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (!all_greedy_no_pen && !any_penalties) {
            (void)hipMemcpyAsync(g.stoch_inv_t, h_inv_t.data(), M_pad * sizeof(float), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.stoch_draft_toks, h_dtoks.data(), M_pad * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
    }

    // 1. 4-GPU Bucketed HIP Graph Replay of all 48 target verify layers + final L47 AR + fused argmax/top-64 LSE!
    const int head_mode = all_greedy_no_pen ? 1 : (!any_penalties ? 2 : 0);
    capture_or_launch_verify_graph(B_pad, W, head_mode);
    std::vector<std::vector<int32_t>> all_accepted(B);
    std::vector<std::vector<TokenLogprobInfo>> all_logprobs(B);
    std::vector<int32_t> bonus_tokens(B, 0);
    std::vector<int> new_prefix_lens(B, 0);
    std::vector<int64_t> ctx_pos_masked(M, 0);
    std::vector<int64_t> ctx_loc_masked(M, -1);
    if (all_greedy_no_pen) {
        std::vector<int32_t> h_preds32(M, 0);
        if (M_pad <= 64) {
            std::vector<int64_t> h_preds(M, 0);
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(aql_->stream(r));
            }
            (void)hipSetDevice(0);
            (void)hipMemcpy(h_preds.data(), gpus_[0].batch_df_next, M * sizeof(int64_t), hipMemcpyDeviceToHost);
            for (int i = 0; i < M; ++i) h_preds32[i] = static_cast<int32_t>(h_preds[i]);
        } else {
            std::vector<float> av[kMaxGpus];
            std::vector<int32_t> ai[kMaxGpus];
            for (int r = 0; r < tp_size_; ++r) {
                av[r].resize(M);
                ai[r].resize(M);
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                (void)hipMemcpyAsync(av[r].data(), gpus_[r].argmax_vals, M * sizeof(float), hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(ai[r].data(), gpus_[r].argmax_ids, M * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(aql_->stream(r));
            }
            for (int i = 0; i < M; ++i) {
                float bv = av[0][i]; int32_t bi = ai[0][i];
                for (int r = 1; r < tp_size_; ++r) {
                    if (av[r][i] > bv || (av[r][i] == bv && ai[r][i] < bi)) { bv = av[r][i]; bi = ai[r][i]; }
                }
                h_preds32[i] = bi;
            }
        }
        for (int b = 0; b < B; ++b) {
            auto* req = reqs[b];
            auto acc = walk_greedy_spec_chain(
                h_preds32.data() + b * W,
                draft_cands[b].data(),
                W,
                req_has_draft[b] != 0);
            int al = std::clamp(static_cast<int>(acc.size()), 1, W);
            int pref = req->total_len() - 1;
            bonus_tokens[b] = acc.back();
            new_prefix_lens[b] = pref + al;
            for (int j = 0; j < al; ++j) {
                ctx_pos_masked[b * W + j] = pref + j;
                ctx_loc_masked[b * W + j] = req->kv_slot_ids[pref + j];
            }
            all_accepted[b] = std::move(acc);
        }
    } else if (!any_penalties) {
        // Ultra-fast GPU-accelerated exact TP4 Top-64 + full-vocab LSE stochastic rejection sampling!
        // Only transfers 260 KB per GPU instead of 300 MB -> ~0.3ms vs ~320ms at bs=64!
        std::vector<float> s_vals[kMaxGpus], s_stats[kMaxGpus];
        std::vector<int32_t> s_ids[kMaxGpus];
        for (int r = 0; r < tp_size_; ++r) {
            s_vals[r].resize(static_cast<size_t>(M) * 64);
            s_ids[r].resize(static_cast<size_t>(M) * 64);
            s_stats[r].resize(static_cast<size_t>(M) * 4);
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipMemcpyAsync(s_vals[r].data(), gpus_[r].stoch_top_vals, s_vals[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(s_ids[r].data(), gpus_[r].stoch_top_ids, s_ids[r].size() * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(s_stats[r].data(), gpus_[r].stoch_stats, s_stats[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }

        thread_local std::mt19937_64 rng(std::random_device{}());
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        auto sample_merged_row = [&](int row, const SamplingParams& sp, int32_t dtok, bool do_reject, bool& accepted_draft) -> int32_t {
            accepted_draft = false;
            // Merge 4 shards' exact (max, sum_exp) + top-64 candidates (256 total!)
            float gmax = -1e30f;
            for (int r = 0; r < tp_size_; ++r) gmax = std::max(gmax, s_stats[r][row * 4 + 0]);
            if (sp.is_greedy()) {
                float bv = -1e30f; int32_t bi = 0;
                for (int r = 0; r < tp_size_; ++r) {
                    float v = s_vals[r][row * 64];
                    int32_t id = s_ids[r][row * 64];
                    if (id >= 0 && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
                }
                if (do_reject && dtok >= 0 && bi == dtok) accepted_draft = true;
                return bi;
            }
            double total_z = 0.0;
            float dtok_val = -1e30f;
            bool has_dtok_val = false;
            for (int r = 0; r < tp_size_; ++r) {
                float rm = s_stats[r][row * 4 + 0];
                float rs = s_stats[r][row * 4 + 1];
                if (rs > 0.0f && rm > -1e29f) total_z += static_cast<double>(rs) * std::exp(static_cast<double>(rm - gmax));
                if (s_stats[r][row * 4 + 3] > 0.5f) {
                    dtok_val = s_stats[r][row * 4 + 2];
                    has_dtok_val = true;
                }
            }
            std::pair<float, int32_t> cand[kMaxGpus * 64 + 1];
            int nc = 0;
            bool dtok_in_cand = false;
            for (int r = 0; r < tp_size_; ++r) {
                const float* vp = s_vals[r].data() + static_cast<size_t>(row) * 64;
                const int32_t* ip = s_ids[r].data() + static_cast<size_t>(row) * 64;
                for (int k = 0; k < 64; ++k) {
                    if (ip[k] < 0) break;
                    cand[nc++] = {vp[k], ip[k]};
                    if (ip[k] == dtok) dtok_in_cand = true;
                }
            }
            if (do_reject && dtok >= 0 && has_dtok_val && !dtok_in_cand) {
                cand[nc++] = {dtok_val, dtok};
            }
            if (nc == 0) return 0;
            std::sort(cand, cand + nc, [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            int k_lim = (sp.top_k > 0 && sp.top_k < nc) ? sp.top_k : nc;
            double probs[kMaxGpus * 64 + 1];
            double top_z = 0.0;
            for (int i = 0; i < k_lim; ++i) {
                double p = std::exp(static_cast<double>(cand[i].first - gmax));
                probs[i] = p;
                top_z += p;
            }
            double denom = (sp.top_k > 0 && sp.top_k < nc) ? top_z : std::max(total_z, top_z);
            for (int i = 0; i < k_lim; ++i) probs[i] /= denom;
            int keep = k_lim;
            if (sp.min_p > 0.0f) {
                double thr = probs[0] * static_cast<double>(sp.min_p);
                int c = 0;
                while (c < keep && probs[c] >= thr) ++c;
                keep = std::max(1, c);
            }
            if (sp.top_p < 1.0f) {
                double cum = 0.0;
                int c = 0;
                for (; c < keep; ++c) {
                    cum += probs[c];
                    if (cum >= static_cast<double>(sp.top_p)) { ++c; break; }
                }
                keep = std::max(1, c);
            }
            double renorm = 0.0;
            for (int i = 0; i < keep; ++i) renorm += probs[i];
            if (renorm > 0.0) {
                for (int i = 0; i < keep; ++i) probs[i] /= renorm;
            }
            if (do_reject && dtok >= 0) {
                int didx = -1;
                double pd = 0.0;
                for (int i = 0; i < keep; ++i) {
                    if (cand[i].second == dtok) { didx = i; pd = probs[i]; break; }
                }
                if (didx >= 0 && u01(rng) < pd) {
                    accepted_draft = true;
                    return dtok;
                }
                if (didx >= 0 && keep > 1) {
                    probs[didx] = 0.0;
                    double rem = 0.0;
                    for (int i = 0; i < keep; ++i) rem += probs[i];
                    if (rem <= 1e-12) probs[didx] = 1.0;
                }
            }
            double tot = 0.0;
            for (int i = 0; i < keep; ++i) tot += probs[i];
            double u = u01(rng) * tot;
            double acc_p = 0.0;
            for (int i = 0; i < keep; ++i) {
                acc_p += probs[i];
                if (u <= acc_p) return cand[i].second;
            }
            return cand[keep - 1].second;
        };

        for (int b = 0; b < B; ++b) {
            auto* req = reqs[b];
            const bool has_draft = (req_has_draft[b] != 0);
            std::vector<int32_t> acc;
            acc.reserve(static_cast<size_t>(W));
            bool all_acc = true;
            for (int j = 0; j < K; ++j) {
                bool hit = false;
                int32_t tok = sample_merged_row(b * W + j, req->sampling, has_draft ? draft_cands[b][j] : -1, has_draft, hit);
                acc.push_back(tok);
                if (!has_draft || !hit) { all_acc = false; break; }
            }
            if (all_acc) {
                bool dummy = false;
                acc.push_back(sample_merged_row(b * W + K, req->sampling, -1, false, dummy));
            }
            int al = std::clamp(static_cast<int>(acc.size()), 1, W);
            int pref = req->total_len() - 1;
            bonus_tokens[b] = acc.back();
            new_prefix_lens[b] = pref + al;
            for (int j = 0; j < al; ++j) {
                ctx_pos_masked[b * W + j] = pref + j;
                ctx_loc_masked[b * W + j] = req->kv_slot_ids[pref + j];
            }
            all_accepted[b] = std::move(acc);
        }
    } else {
        std::vector<GpuRowSampleJob> jobs(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            auto* req = reqs[b];
            jobs[b].req = req;
            jobs[b].block_size = W;
            jobs[b].row_start = b * W;
            jobs[b].has_draft = (req_has_draft[b] != 0);
            jobs[b].draft_cands = jobs[b].has_draft ? draft_cands[b].data() : nullptr;
            jobs[b].generated_base = static_cast<int>(req->output_token_ids.size());
        }
        sample_rows_gpu_zero_d2h(
            jobs, M, /*compute_lm_head=*/true, /*from_bulk=*/false, /*stream_sel=*/0,
            /*dp_local_rank=*/-1, all_accepted, all_logprobs);
        for (int b = 0; b < B; ++b) {
            auto* req = reqs[b];
            auto& acc = all_accepted[b];
            int al = std::clamp(static_cast<int>(acc.size()), 1, W);
            int pref = req->total_len() - 1;
            bonus_tokens[b] = acc.back();
            new_prefix_lens[b] = pref + al;
            for (int j = 0; j < al; ++j) {
                ctx_pos_masked[b * W + j] = pref + j;
                ctx_loc_masked[b * W + j] = req->kv_slot_ids[pref + j];
            }
        }
    }
    // Update live rolling acceptance EMA per request & batch (alpha = 0.2) for adaptive K(B)
    double step_acc_sum = 0.0;
    for (int b = 0; b < B; ++b) {
        double al = static_cast<double>(all_accepted[b].size());
        step_acc_sum += al;
        auto* req = reqs[b];
        req->accept_ema = (req->accept_ema <= 0.01) ? al : (0.8 * req->accept_ema + 0.2 * al);
    }
    double step_avg_acc = step_acc_sum / static_cast<double>(B);
    batch_accept_ema_ = (batch_accept_ema_ <= 0.01) ? step_avg_acc : (0.8 * batch_accept_ema_ + 0.2 * step_avg_acc);

    // Choose draft block size for next step using updated EMA!
    const int next_draft_blk = choose_batch_block_size(reqs);
    const bool next_chained16 = (next_draft_blk == 16 && solo_m16_mode_ != "direct16" && B <= 2);
    const int next_draft_graph_W = next_chained16 ? 8 : next_draft_blk;
    const int next_draft_key = B_pad * 32 + next_draft_graph_W;

    // 3. Scatter ONLY accepted positions' DFlash context KV (unaccepted rows have loc = -1 -> skipped!)
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_pos, ctx_pos_masked.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, ctx_loc_masked.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
    }
    materialize_dflash_ctx_kv(M, /*sync_after=*/!draft_graphs_[next_draft_key].captured);

    // 4. Batched 5-Layer DFlash draft proposal for next step across all B requests!
    std::vector<std::vector<int32_t>> next_drafts;
    if (next_chained16) {
        run_dflash_draft_chained16_batch(reqs, bonus_tokens, new_prefix_lens, next_drafts);
    } else {
        run_dflash_draft_batch(reqs, bonus_tokens, new_prefix_lens, next_draft_blk, next_drafts);
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    static const bool prof_step = (std::getenv("LAMINAR_PROFILE_STEP") != nullptr);
    if (prof_step) {
        int acc_sum = 0;
        for (int b = 0; b < B; ++b) acc_sum += static_cast<int>(all_accepted[b].size());
        std::fprintf(stderr, "[prof-step] B=%2d (pad=%2d) head=%d step=%.2fms acc=%.2f steady=%.0f tok/s\n",
                     B, B_pad, head_mode, ms, (double)acc_sum / B, (acc_sum / (ms / 1000.0)));
    }
    std::unordered_map<std::string, StepOutput> results;
    for (int b = 0; b < B; ++b) {
        reqs[b]->tp4_kv_valid_len = std::max(reqs[b]->tp4_kv_valid_len, new_prefix_lens[b]);
        StepOutput so;
        so.next_token_ids = std::move(all_accepted[b]);
        so.token_logprobs = std::move(all_logprobs[b]);
        so.accepted_count = static_cast<int>(so.next_token_ids.size());
        so.spec_steps_executed = 1;
        so.spec_draft_tokens_proposed = req_has_draft[b] ? K : 0;
        so.draft_next_tokens = std::move(next_drafts[b]);
        so.step_ms = ms;
        so.used_aql_switch = true;
        results.emplace(reqs[b]->request_id, std::move(so));
    }
    return results;
}

std::unordered_map<std::string, StepOutput> MiMoV2ModelPackage::spec_decode_and_prefill_batch(
    const std::vector<GenerationRequest*>& decode_reqs,
    const std::vector<PiggybackPrefillItem>& prefill_items) {
    if (prefill_items.empty()) return spec_decode_batch(decode_reqs);
    if (decode_reqs.empty()) {
        std::unordered_map<std::string, StepOutput> out;
        for (const auto& item : prefill_items) {
            if (!item.req) continue;
            out.emplace(item.req->request_id, prefill_chunk(*item.req, item.chunk_start, item.chunk_end, item.is_last_chunk, false));
        }
        return out;
    }
    sync_bulk_slice();
    solo_res_synced_ = false;
    invalidate_gpu_resident_batch_state();
    ensure_kv_on_tp4_batch(decode_reqs);

    const int B_dec = static_cast<int>(decode_reqs.size());
    const int B_pf = static_cast<int>(prefill_items.size());
    if (!has_dflash_ || B_dec > 64) {
        auto out = decode_step(decode_reqs);
        for (const auto& item : prefill_items) {
            if (!item.req) continue;
            out.emplace(item.req->request_id, prefill_chunk(*item.req, item.chunk_start, item.chunk_end, item.is_last_chunk, false));
        }
        return out;
    }
    for (auto* req : decode_reqs) {
        int pref = req->total_len() - 1;
        if (static_cast<int>(req->kv_slot_ids.size()) < pref + 16) {
            auto out = decode_step(decode_reqs);
            for (const auto& item : prefill_items) {
                if (!item.req) continue;
                out.emplace(item.req->request_id, prefill_chunk(*item.req, item.chunk_start, item.chunk_end, item.is_last_chunk, false));
            }
            return out;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    const int M_dec = B_dec * 8;
    int M_pf = 0;
    int pf_max_q = 0, pf_max_kv = 0;
    for (const auto& item : prefill_items) {
        int m = item.chunk_end - item.chunk_start;
        M_pf += m;
        pf_max_q = std::max(pf_max_q, m);
        pf_max_kv = std::max(pf_max_kv, item.chunk_end);
    }
    const int M_tot = M_dec + M_pf;
    int est_pf_kv = 0;
    for (const auto& item : prefill_items) est_pf_kv += item.chunk_end;
    if (M_pf <= 0 || M_tot > 2048 || B_pf > 32 || est_pf_kv > cfg_.max_seq_len * 16) {
        auto out = spec_decode_batch(decode_reqs);
        for (const auto& item : prefill_items) {
            if (!item.req) continue;
            out.emplace(item.req->request_id, prefill_chunk(*item.req, item.chunk_start, item.chunk_end, item.is_last_chunk, false));
        }
        return out;
    }

    // 1. Pack Decode rows [0 .. M_dec) and Prefill rows [M_dec .. M_tot) into ONE ragged batch
    //    (fully compatible with SWA-128 ring pool AND BF16/FP8 E4M3FNUZ KV cache!)
    std::vector<int64_t> h_tids(M_tot, MASK_TOKEN_ID), h_pos(M_tot, 0), h_loc(M_tot, 0), h_swa_loc(M_tot, 0);
    std::vector<int32_t> h_loc32(M_dec, 0), h_swa_loc32(M_dec, 0);
    std::vector<int32_t> dec_kv_slots, dec_swa_slots;
    std::vector<int32_t> dec_kv_offs(B_dec + 1, 0), dec_swa_offs(B_dec + 1, 0), dec_q_offs(B_dec + 1, 0);
    std::vector<std::array<int32_t, 7>> draft_cands(B_dec);
    std::vector<int> dec_avail_drafts(B_dec, 0);

    for (int b = 0; b < B_dec; ++b) {
        auto* req = decode_reqs[b];
        int pref = req->total_len() - 1;
        const bool use_swa_ring = (swa_ring_pool_ && req->swa_ring_slot >= 0);
        const int32_t rb = use_swa_ring ? (1 + req->swa_ring_slot * swa_ring_stride_) : 0;
        h_tids[b * 8 + 0] = req->output_token_ids.back();
        const int av = std::min(7, static_cast<int>(req->pending_draft_tokens.size()));
        dec_avail_drafts[b] = av;
        for (int j = 0; j < 7; ++j) {
            int32_t dt = (j < av) ? req->pending_draft_tokens[j] : static_cast<int32_t>(MASK_TOKEN_ID);
            draft_cands[b][j] = dt;
            h_tids[b * 8 + 1 + j] = dt;
        }
        for (int j = 0; j < 8; ++j) {
            int pos = pref + j;
            h_pos[b * 8 + j] = pos;
            h_loc[b * 8 + j] = req->kv_slot_ids[pos];
            h_loc32[b * 8 + j] = req->kv_slot_ids[pos];
            int32_t sl = use_swa_ring ? (rb + (pos % swa_ring_stride_)) : req->kv_slot_ids[pos];
            h_swa_loc[b * 8 + j] = sl;
            h_swa_loc32[b * 8 + j] = sl;
        }
        int total_kv_b = pref + 8;
        dec_kv_slots.insert(dec_kv_slots.end(), req->kv_slot_ids.begin(), req->kv_slot_ids.begin() + total_kv_b);
        dec_kv_offs[b + 1] = static_cast<int32_t>(dec_kv_slots.size());
        int swa_start = std::max(0, pref - sliding_window_);
        if (use_swa_ring) {
            for (int p = swa_start; p < total_kv_b; ++p) {
                dec_swa_slots.push_back(rb + (p % swa_ring_stride_));
            }
        } else {
            dec_swa_slots.insert(dec_swa_slots.end(),
                                 req->kv_slot_ids.begin() + swa_start,
                                 req->kv_slot_ids.begin() + total_kv_b);
        }
        dec_swa_offs[b + 1] = static_cast<int32_t>(dec_swa_slots.size());
        dec_q_offs[b + 1] = (b + 1) * 8;
    }

    std::vector<int32_t> pf_kv_slots;
    std::vector<int32_t> pf_q_offs(B_pf + 1, 0), pf_kv_offs(B_pf + 1, 0);
    std::vector<int32_t> pf_contig_idx(M_pf, 0);
    std::vector<int32_t> pf_pfx_slots, pf_pfx_dst;
    std::vector<int32_t> pf_swa_pfx_slots, pf_swa_pfx_dst;
    std::vector<int> pf_last_row(B_pf, 0);
    int pf_cur = 0;
    for (int p = 0; p < B_pf; ++p) {
        const auto& it = prefill_items[p];
        auto* r = it.req;
        int m = it.chunk_end - it.chunk_start;
        const int kv_base = static_cast<int>(pf_kv_slots.size());
        const bool use_swa_ring = (swa_ring_pool_ && r->swa_ring_slot >= 0);
        const int32_t rb = use_swa_ring ? (1 + r->swa_ring_slot * swa_ring_stride_) : 0;
        const int swa_tail_start = std::max(it.chunk_start, it.chunk_end - swa_ring_stride_);
        if (it.chunk_start > 0) {
            for (int q = 0; q < it.chunk_start; ++q) {
                pf_pfx_slots.push_back(r->kv_slot_ids[q]);
                pf_pfx_dst.push_back(kv_base + q);
            }
            if (!use_swa_ring || r->state_cached_prefix_len > 0 || it.chunk_start > r->cached_prefix_len) {
                const int swa_beg = std::max(0, it.chunk_start - sliding_window_);
                for (int q = swa_beg; q < it.chunk_start; ++q) {
                    pf_swa_pfx_slots.push_back(use_swa_ring ? (rb + (q % swa_ring_stride_)) : r->kv_slot_ids[q]);
                    pf_swa_pfx_dst.push_back(kv_base + q);
                }
            }
        }
        for (int i = 0; i < m; ++i) {
            int row = M_dec + pf_cur + i;
            int pos = it.chunk_start + i;
            h_tids[row] = r->prompt_token_ids[pos];
            h_pos[row] = pos;
            h_loc[row] = r->kv_slot_ids[pos];
            h_swa_loc[row] = use_swa_ring ? ((pos >= swa_tail_start) ? (rb + (pos % swa_ring_stride_)) : -1)
                                          : r->kv_slot_ids[pos];
            pf_contig_idx[pf_cur + i] = kv_base + pos;
        }
        pf_kv_slots.insert(pf_kv_slots.end(), r->kv_slot_ids.begin(), r->kv_slot_ids.begin() + it.chunk_end);
        pf_cur += m;
        pf_q_offs[p + 1] = pf_cur;
        pf_kv_offs[p + 1] = static_cast<int32_t>(pf_kv_slots.size());
        pf_last_row[p] = M_dec + pf_cur - 1;
    }
    const int pf_total_kv = static_cast<int>(pf_kv_slots.size());
    const bool pf_use_direct = (pf_total_kv > 0 && pf_total_kv <= max_pos_);
    const int pf_pfx_cnt = static_cast<int>(pf_pfx_slots.size());
    const int pf_swa_pfx_cnt = static_cast<int>(pf_swa_pfx_slots.size());

    bool all_greedy_no_pen = true;
    bool any_penalties = false;
    auto check_sampling = [&](GenerationRequest* req) {
        const auto& sp = req->sampling;
        const bool has_slow = req->needs_slow_sampling() || (!sp.is_greedy() && (sp.top_k > 64 || sp.seed.has_value()));
        if (has_slow) any_penalties = true;
        if (!sp.is_greedy() || has_slow) all_greedy_no_pen = false;
    };
    for (auto* req : decode_reqs) check_sampling(req);
    for (const auto& item : prefill_items) {
        if (item.is_last_chunk) check_sampling(item.req);
    }

    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), M_tot * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_pos, h_pos.data(), M_tot * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, h_loc.data(), M_tot * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc_i32, h_loc32.data(), M_dec * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_swa_loc, h_swa_loc.data(), M_tot * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_swa_loc_i32, h_swa_loc32.data(), M_dec * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (!dec_kv_slots.empty()) {
            (void)hipMemcpyAsync(g.dyn_kv_slots, dec_kv_slots.data(), dec_kv_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.dyn_kv_offsets, dec_kv_offs.data(), (B_dec + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_q_offsets, dec_q_offs.data(), (B_dec + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (!dec_swa_slots.empty()) {
            (void)hipMemcpyAsync(g.dyn_swa_slots, dec_swa_slots.data(), dec_swa_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.dyn_swa_offsets, dec_swa_offs.data(), (B_dec + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (pf_total_kv > 0) {
            (void)hipMemcpyAsync(g.pb_pf_kv_slots, pf_kv_slots.data(), pf_total_kv * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
        if (pf_use_direct) {
            (void)hipMemcpyAsync(g.pf_contig_idx, pf_contig_idx.data(), M_pf * sizeof(int32_t), hipMemcpyHostToDevice, st);
            if (pf_pfx_cnt > 0) {
                (void)hipMemcpyAsync(g.pf_prefix_slots, pf_pfx_slots.data(), pf_pfx_cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.pf_prefix_dst, pf_pfx_dst.data(), pf_pfx_cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
            if (pf_swa_pfx_cnt > 0) {
                (void)hipMemcpyAsync(g.pf_prefix_slots + pf_pfx_cnt, pf_swa_pfx_slots.data(), pf_swa_pfx_cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.pf_prefix_dst + pf_pfx_cnt, pf_swa_pfx_dst.data(), pf_swa_pfx_cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
        }
        (void)hipMemcpyAsync(g.pb_pf_q_offsets, pf_q_offs.data(), (B_pf + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.pb_pf_kv_offsets, pf_kv_offs.data(), (B_pf + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, M_tot, H_DIM, st);
    }

    const int ar_wgs = (M_tot >= 1024) ? 128 : ((M_tot <= 128) ? 32 : 64);
    const int ns = M_tot * TOPK;
    const int m_blk = (M_tot <= 512) ? 16 : 64;
    const int max_t = std::min(ns, NUM_EXPERTS + ns / m_blk + 1);
    const int M_gemm_pb = (M_tot <= 128) ? 128 : ((M_tot + 127) & ~127);
    const bool pb_use_aid_ar = (cfg_.enable_prefill_ar_aid && aql_->ep4_aid_routing_valid());
    const bool pb_f16_direct = (M_tot >= 256);
    bool pend_dense = false, pend_moe = false;
    for (int lid = 0; lid < NUM_LAYERS; ++lid) {
        const bool is_dense = (lid == 0);
        const bool is_swa = (hybrid_pattern_[lid] == 1);
        const int nkv = is_swa ? nkv_swa_tp_ : nkv_full_tp_;
        const bool has_pending_ar = (pend_dense || pend_moe);
        const int prev_aux_slot = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;

        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            void* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
            void* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];
            const int64_t* loc_d = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc : g.dyn_loc;

            if (has_pending_ar) {
                PrefillArParams pf{};
                for (int q = 0; q < tp_size_; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
                const bool f16_in = (pend_moe && pb_f16_direct);
                pf.x = pend_dense ? g.dense_out : (f16_in ? reinterpret_cast<const uint16_t*>(g.moe_v17_acc_f32) : g.moe_out_buf);
                pf.out = nullptr; pf.resid = g.resid_a; pf.out_resid = g.resid_b; pf.gamma = lw.in_norm;
                pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = tp_size_; pf.numel = M_tot * H_DIM;
                pf.mode = 2; pf.grid_wgs = ar_wgs; pf.hidden = H_DIM; pf.eps = EPS;
                pf.fused_op = 3; pf.in_is_f16_x4 = f16_in ? 1 : 0;
                pf.out_fp8 = g.pf_x_fp8; pf.out_fp8_s = g.pf_x_fp8_s;
                if (pb_use_aid_ar) {
                    pf.routing_mode = 1;
                    for (int x = 0; x < 8; ++x) pf.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
                }
                if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("piggyback prefill_ar (moear) failed");
            } else {
                (void)hipMemcpyAsync(g.resid_b, g.resid_a, static_cast<size_t>(M_tot) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
                gpu::rmsnorm_to_fp8_fnuz(g.resid_b, lw.in_norm, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, H_DIM, EPS, st);
            }
            if (prev_aux_slot >= 0) {
                ops::capture_aux_slot(g.resid_b, g.aux_cat, prev_aux_slot, M_tot, H_DIM, st);
            }
            if (aql_->gemm_fp8_scaled_nt(r, M_gemm_pb, lw.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                         lw.wq_fp8, lw.wq_fp8_s, g.pf_qkv, st) != 0) {
                throw std::runtime_error("piggyback fp8 qkv failed");
            }
            // Decode rows [0..M_dec): RoPE + KV cache write (FP8/BF16, SWA ring aware)
            if (aql_->launch_rope_kv_ex(
                    g.pf_qkv, g.dyn_pos, is_swa ? g.cs_swa : g.cs_full, loc_d,
                    g.q_buf, kc, vc, nullptr, nullptr, nullptr, M_dec, nq_tp_, nkv, 64,
                    static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                    v_scale_, 1, kv_fp8_ ? 1 : 0, 1.0f, 1.0f, st) != 0) {
                throw std::runtime_error("piggyback rope_kv (dec) failed");
            }
            // Prefill rows [M_dec..M_tot): RoPE + KV cache write + direct BF16 contig scatter for FMHA/SWA!
            if (aql_->launch_rope_kv_ex(
                    g.pf_qkv + static_cast<size_t>(M_dec) * lw.n_qkv_loc,
                    g.dyn_pos + M_dec, is_swa ? g.cs_swa : g.cs_full, loc_d + M_dec,
                    g.q_buf + static_cast<size_t>(M_dec) * nq_tp_ * HEAD_DIM,
                    kc, vc,
                    pf_use_direct ? g.pf_k_contig : nullptr,
                    pf_use_direct ? g.pf_v_contig : nullptr,
                    pf_use_direct ? g.pf_contig_idx : nullptr,
                    M_pf, nq_tp_, nkv, 64,
                    static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                    v_scale_, 1, kv_fp8_ ? 1 : 0, 1.0f, 1.0f, st) != 0) {
                throw std::runtime_error("piggyback rope_kv (pf) failed");
            }
        }

        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            void* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
            void* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

            // 2a) Decode rows [0 .. M_dec)
            VerifyAttnParams va{};
            va.q = g.q_buf; va.k_cache = kc; va.v_cache = vc;
            va.qo_indptr = g.dyn_q_offsets;
            va.kv_indptr = is_swa ? g.dyn_swa_offsets : g.dyn_kv_offsets;
            va.kv_indices = is_swa ? g.dyn_swa_slots : g.dyn_kv_slots;
            va.cache_loc = (is_swa && swa_ring_pool_) ? g.dyn_swa_loc_i32 : g.dyn_loc_i32;
            va.sinks = is_swa ? lw.sink : nullptr;
            va.out = g.attn_out;
            va.part_o = g.va_part_o; va.part_ml = g.va_part_ml;
            va.k_stride0 = nkv * HEAD_DIM; va.v_stride0 = nkv * V_HEAD_DIM;
            va.bs = B_dec; va.max_q_len = 8; va.nq = nq_tp_; va.nkv = nkv;
            va.sliding_window = is_swa ? sliding_window_ : -1;
            va.num_splits = is_swa ? 1 : (B_dec <= 4 ? 152 : 304);
            va.sink_bf16 = 1; va.append_extend_kv = 0; va.d_qk = HEAD_DIM; va.is_causal = 1;
            va.sm_scale = SM_SCALE_TARGET; va.kv_fp8 = kv_fp8_ ? 1 : 0; va.k_scale_val = 1.0f; va.v_scale_val = 1.0f;
            va.done_cnt = (B_dec <= 4) ? g.va_done_cnt : nullptr;
            if (aql_->launch_verify_attn(va, st) != 0) throw std::runtime_error("piggyback verify_attn failed");

            // 2b) Prefill rows [M_dec .. M_tot)
            const uint16_t* pf_q = g.q_buf + static_cast<size_t>(M_dec) * nq_tp_ * HEAD_DIM;
            uint16_t* pf_out = g.attn_out + static_cast<size_t>(M_dec) * nq_tp_ * V_HEAD_DIM;
            if (pf_use_direct && (is_swa || aql_->has_fmha_v3())) {
                const int pfx_cnt = is_swa ? pf_swa_pfx_cnt : pf_pfx_cnt;
                if (pfx_cnt > 0) {
                    const int32_t* pfx_sl = is_swa ? (g.pf_prefix_slots + pf_pfx_cnt) : g.pf_prefix_slots;
                    const int32_t* pfx_dst = is_swa ? (g.pf_prefix_dst + pf_pfx_cnt) : g.pf_prefix_dst;
                    if (kv_fp8_) {
                        gpu::gather_kv_contiguous_fp8_fnuz_to_bf16(
                            static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc),
                            pfx_sl, g.pf_k_contig, g.pf_v_contig,
                            pfx_cnt, nkv, HEAD_DIM, V_HEAD_DIM, 1.0f, 1.0f, st, pfx_dst);
                    } else {
                        gpu::gather_kv_contiguous_bf16(
                            static_cast<const uint16_t*>(kc), static_cast<const uint16_t*>(vc),
                            pfx_sl, g.pf_k_contig, g.pf_v_contig,
                            pfx_cnt, nkv, HEAD_DIM, V_HEAD_DIM, st, pfx_dst);
                    }
                }
                if (is_swa) {
                    SwaPrefillParams sp{};
                    sp.q = pf_q; sp.k = g.pf_k_contig; sp.v = g.pf_v_contig;
                    sp.cu_seqlens_q = g.pb_pf_q_offsets; sp.cu_seqlens_k = g.pb_pf_kv_offsets;
                    sp.sinks = lw.sink; sp.out = pf_out;
                    sp.q_stride0 = static_cast<int64_t>(nq_tp_) * HEAD_DIM;
                    sp.k_stride0 = static_cast<int64_t>(nkv) * HEAD_DIM;
                    sp.v_stride0 = static_cast<int64_t>(nkv) * V_HEAD_DIM;
                    sp.out_stride0 = static_cast<int64_t>(nq_tp_) * V_HEAD_DIM;
                    sp.bs = B_pf; sp.max_seqlen_q = pf_max_q; sp.nq = nq_tp_; sp.nkv = nkv;
                    sp.window_size = sliding_window_; sp.cu_i64 = 0; sp.sink_bf16 = 1;
                    sp.sm_scale = SM_SCALE_TARGET;
                    if (aql_->launch_swa128_prefill(sp, st) != 0) {
                        throw std::runtime_error("piggyback swa128_prefill failed");
                    }
                } else {
                    if (aql_->launch_fmha_v3_causal_group(
                            r, pf_q, g.pf_k_contig, g.pf_v_contig, pf_out,
                            g.pb_pf_q_offsets, g.pb_pf_kv_offsets,
                            B_pf, pf_max_q, pf_max_kv, nq_tp_, nkv, SM_SCALE_TARGET, st) != 0) {
                        throw std::runtime_error("piggyback fmha_v3_causal_group failed");
                    }
                }
            } else if (kv_fp8_) {
                gpu::paged_attention_fp8_fnuz(
                    pf_q, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc),
                    g.pb_pf_kv_slots, g.pb_pf_kv_offsets, g.pb_pf_q_offsets,
                    lw.sink, pf_out, B_pf, nq_tp_, nkv, HEAD_DIM, V_HEAD_DIM,
                    is_swa ? sliding_window_ : -1, SM_SCALE_TARGET, 1.0f, 1.0f, st, M_pf);
            } else {
                gpu::paged_attention_bf16(
                    pf_q, static_cast<const uint16_t*>(kc), static_cast<const uint16_t*>(vc),
                    g.pb_pf_kv_slots, g.pb_pf_kv_offsets, g.pb_pf_q_offsets,
                    lw.sink, pf_out, B_pf, nq_tp_, nkv, HEAD_DIM, V_HEAD_DIM,
                    is_swa ? sliding_window_ : -1, SM_SCALE_TARGET, st, M_pf);
            }
        }

        // Stage 3: Shared FP8 O-proj + Fused FP8 RS+AG AR + Post-Attn RMSNorm (+ blk128 FP8-eo for MoE!)
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            gpu::quant_per_token_fp8_fnuz(g.attn_out, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, o_proj_k_tp_, st);
            if (aql_->gemm_fp8_scaled_nt(r, M_gemm_pb, H_DIM, o_proj_k_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                         lw.wo_fp8, lw.wo_fp8_s, g.pf_o_tmp, st) != 0) {
                throw std::runtime_error("piggyback fp8 o_proj failed");
            }
            PrefillArParams pf{};
            for (int q = 0; q < tp_size_; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
            pf.x = g.pf_o_tmp; pf.out = g.norm_buf; pf.resid = g.resid_b; pf.out_resid = g.resid_a;
            pf.gamma = lw.post_norm; pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = tp_size_; pf.numel = M_tot * H_DIM;
            pf.mode = 2; pf.grid_wgs = ar_wgs; pf.hidden = H_DIM; pf.eps = EPS;
            if (!is_dense) {
                pf.fused_op = 4; pf.out_fp8 = g.moe_xq_v17; pf.out_fp8_s = g.moe_xs_v17;
            } else {
                pf.fused_op = 2;
            }
            if (pb_use_aid_ar) {
                pf.routing_mode = 1;
                for (int x = 0; x < 8; ++x) pf.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
            }
            if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("piggyback o_ar failed");
        }

        // Stage 4: ONE Shared Dense MLP (L0) or V17 MXFP4 MoE (L1..L47) across all M_tot = M_dec + M_pf tokens!
        if (is_dense) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& l0 = g.layers[0];
                if (M_tot <= 144) {
                    DenseMlpParams dm{g.norm_buf, l0.w13_p, l0.s13, l0.w2_p, l0.s2,
                                          g.dm_xq, g.dm_xs, g.dm_inter, g.dm_aq, g.dm_as, g.dense_out, M_tot};
                    if (aql_->launch_dense_mlp(dm, st) != 0) throw std::runtime_error("piggyback dense_mlp failed");
                } else {
                    gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, 2 * dense_inter_tp_, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 l0.gu_fp8, l0.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
                        throw std::runtime_error("piggyback dense gu fp8 failed");
                    }
                    gpu::silu_mul_to_fp8_fnuz(g.dense_gu_tmp, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, dense_inter_tp_, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, H_DIM, dense_inter_tp_, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 l0.dn_fp8, l0.dn_fp8_s, g.dense_out, st) != 0) {
                        throw std::runtime_error("piggyback dense dn fp8 failed");
                    }
                }
            }
            pend_dense = true; pend_moe = false;
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& lw = g.layers[lid];
                V17MoeParams v17{};
                v17.x = g.norm_buf; v17.router_w = lw.router_w; v17.router_bias = lw.router_b;
                v17.ids = g.moe_ids; v17.tw = g.moe_tw; v17.router_part = g.moe_router_part;
                v17.xq_eo = g.moe_xq_v17; v17.xs_eo = g.moe_xs_v17;
                v17.w13_p = lw.w13_v14; v17.w2_p = lw.w2_v14;
                v17.inter_q = g.moe_inter_q_v17; v17.inter_s = g.moe_inter_s_v17;
                v17.down = g.moe_down_buf; v17.out = g.moe_out_buf;
                v17.sorted_slots = g.moe_v17_sorted_slots; v17.tile_exp = g.moe_v17_tile_exp;
                v17.tile_beg = g.moe_v17_tile_beg; v17.tile_cnt = g.moe_v17_tile_cnt;
                v17.exp_cnt = g.moe_v17_exp_cnt; v17.exp_off = g.moe_v17_exp_off; v17.num_tiles = g.moe_v17_num_tiles;
                v17.M = M_tot; v17.with_router = 1; v17.v16_pair = 1; v17.max_tiles = max_t;
                v17.ep_start = 0; v17.ep_end = NUM_EXPERTS;
                v17.atomic_mode = pb_f16_direct ? 4 : ((M_tot >= 128) ? 3 : 0);
                v17.acc_f32 = g.moe_v17_acc_f32;
                v17.skip_quant_x = 1;
                if (aql_->launch_moe_v17(v17, st) != 0) throw std::runtime_error("piggyback moe_v17 failed");
            }
            pend_dense = false; pend_moe = true;
        }
    }

    // Final L47 AR + residual add + aux slot 4 capture for all M_tot rows
    const int final_aux = aux_slot_for_layer(NUM_LAYERS - 1);
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        PrefillArParams pf{};
        for (int q = 0; q < tp_size_; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
        pf.x = pb_f16_direct ? reinterpret_cast<const uint16_t*>(g.moe_v17_acc_f32) : g.moe_out_buf;
        pf.out = g.resid_a; pf.resid = g.resid_a; pf.out_resid = g.resid_a;
        pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = tp_size_; pf.numel = M_tot * H_DIM;
        pf.mode = pb_f16_direct ? 2 : 0; pf.grid_wgs = ar_wgs; pf.hidden = H_DIM; pf.eps = EPS;
        pf.fused_op = 1; pf.in_is_f16_x4 = pb_f16_direct ? 1 : 0;
        if (pb_use_aid_ar) {
            pf.routing_mode = 1;
            for (int x = 0; x < 8; ++x) pf.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
        }
        if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("piggyback final prefill_ar failed");
        if (final_aux >= 0) ops::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M_tot, H_DIM, st);
    }

    // 3. Split Head Evaluation: compute logits ONLY for decode rows [0..M_dec) + last-chunk prefill rows!
    std::vector<int> pf_last_indices;
    std::vector<int> pf_last_rows;
    for (int p = 0; p < B_pf; ++p) {
        if (prefill_items[p].is_last_chunk) {
            pf_last_indices.push_back(p);
            pf_last_rows.push_back(pf_last_row[p]);
        }
    }
    const int N_pf_head = static_cast<int>(pf_last_rows.size());
    const int M_head = M_dec + N_pf_head;

    std::vector<std::vector<int32_t>> dec_accepted(B_dec);
    std::vector<std::vector<TokenLogprobInfo>> dec_logprobs(B_dec);
    std::vector<int32_t> draft_bonus_toks;
    std::vector<int> draft_new_prefs;
    std::vector<GenerationRequest*> draft_reqs;
    std::vector<int32_t> pf_first_tok(B_pf, -1);
    std::vector<std::vector<TokenLogprobInfo>> pf_first_lps(B_pf);
    std::vector<int64_t> ctx_pos_masked(M_tot, 0);
    std::vector<int64_t> ctx_loc_masked(M_tot, -1);
    // All prefill tokens scatter into DFlash ctx KV!
    for (int i = M_dec; i < M_tot; ++i) {
        ctx_pos_masked[i] = h_pos[i];
        ctx_loc_masked[i] = h_loc[i];
    }

    // Gather the M_head hidden states into g.norm_buf[0..M_head) via RMSNorm!
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        gpu::rmsnorm_bf16(g.resid_a, g.final_norm, g.norm_buf, M_dec, H_DIM, EPS, st);
        for (int k = 0; k < N_pf_head; ++k) {
            gpu::rmsnorm_bf16(g.resid_a + static_cast<size_t>(pf_last_rows[k]) * H_DIM,
                              g.final_norm,
                              g.norm_buf + static_cast<size_t>(M_dec + k) * H_DIM,
                              1, H_DIM, EPS, st);
        }
    }

    if (all_greedy_no_pen) {
        std::vector<int32_t> h_preds32(M_head, 0);
        if (M_head <= 64) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                DraftHeadParams vhp{};
                for (int p = 0; p < tp_size_; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
                vhp.hidden = g.norm_buf; vhp.select_index = nullptr;
                vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
                vhp.part = g.vdh_part; vhp.topk_index = g.batch_df_next; vhp.ctl = g.vdh_ctl;
                vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
                vhp.rank = r; vhp.tp = tp_size_; vhp.bs = M_head; vhp.topk = 1;
                if (aql_->launch_draft_head(vhp, st) != 0) throw std::runtime_error("piggyback verify draft_head failed");
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(aql_->stream(r));
            }
            std::vector<int64_t> h_preds(M_head, 0);
            (void)hipSetDevice(0);
            (void)hipMemcpy(h_preds.data(), gpus_[0].batch_df_next, M_head * sizeof(int64_t), hipMemcpyDeviceToHost);
            for (int i = 0; i < M_head; ++i) h_preds32[i] = static_cast<int32_t>(h_preds[i]);
        } else {
            std::vector<float> av[kMaxGpus];
            std::vector<int32_t> ai[kMaxGpus];
            for (int r = 0; r < tp_size_; ++r) {
                av[r].resize(M_head);
                ai[r].resize(M_head);
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M_head, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_logits_shard);
                gpu::shard_argmax_f32(g.lm_logits_shard, r * g.shard_rows, g.shard_rows, M_head,
                                      g.argmax_vals, g.argmax_ids, st);
                (void)hipMemcpyAsync(av[r].data(), g.argmax_vals, M_head * sizeof(float), hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(ai[r].data(), g.argmax_ids, M_head * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(aql_->stream(r));
            }
            for (int i = 0; i < M_head; ++i) {
                float bv = av[0][i]; int32_t bi = ai[0][i];
                for (int r = 1; r < tp_size_; ++r) {
                    if (av[r][i] > bv || (av[r][i] == bv && ai[r][i] < bi)) { bv = av[r][i]; bi = ai[r][i]; }
                }
                h_preds32[i] = bi;
            }
        }
        for (int b = 0; b < B_dec; ++b) {
            auto* req = decode_reqs[b];
            std::vector<int32_t> acc;
            acc.reserve(8);
            const int av = dec_avail_drafts[b];
            for (int j = 0; j < 7; ++j) {
                int32_t pred = h_preds32[b * 8 + j];
                acc.push_back(pred);
                if (j >= av || pred != draft_cands[b][j]) break;
                if (j == 6) acc.push_back(h_preds32[b * 8 + 7]);
            }
            int al = std::clamp(static_cast<int>(acc.size()), 1, 8);
            int pref = req->total_len() - 1;
            draft_reqs.push_back(req);
            draft_bonus_toks.push_back(acc.back());
            draft_new_prefs.push_back(pref + al);
            for (int j = 0; j < al; ++j) {
                ctx_pos_masked[b * 8 + j] = pref + j;
                ctx_loc_masked[b * 8 + j] = req->kv_slot_ids[pref + j];
            }
            dec_accepted[b] = std::move(acc);
        }
        for (int k = 0; k < N_pf_head; ++k) {
            int p = pf_last_indices[k];
            pf_first_tok[p] = h_preds32[M_dec + k];
        }
    } else if (!any_penalties) {
        std::vector<float> h_inv_t(M_head, 1.0f);
        std::vector<int32_t> h_dtoks(M_head, -1);
        for (int b = 0; b < B_dec; ++b) {
            auto* req = decode_reqs[b];
            float it = req->sampling.is_greedy() ? 1.0f : (1.0f / std::max(req->sampling.temperature, 1e-5f));
            const int av = dec_avail_drafts[b];
            std::fill_n(h_inv_t.data() + b * 8, 8, it);
            std::copy_n(draft_cands[b].data(), av, h_dtoks.data() + b * 8);
        }
        for (int k = 0; k < N_pf_head; ++k) {
            auto* req = prefill_items[pf_last_indices[k]].req;
            h_inv_t[M_dec + k] = req->sampling.is_greedy() ? 1.0f : (1.0f / std::max(req->sampling.temperature, 1e-5f));
            h_dtoks[M_dec + k] = -1;
        }
        std::vector<float> s_vals[kMaxGpus], s_stats[kMaxGpus];
        std::vector<int32_t> s_ids[kMaxGpus];
        for (int r = 0; r < tp_size_; ++r) {
            s_vals[r].resize(static_cast<size_t>(M_head) * 64);
            s_ids[r].resize(static_cast<size_t>(M_head) * 64);
            s_stats[r].resize(static_cast<size_t>(M_head) * 4);
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            (void)hipMemcpyAsync(g.stoch_inv_t, h_inv_t.data(), M_head * sizeof(float), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.stoch_draft_toks, h_dtoks.data(), M_head * sizeof(int32_t), hipMemcpyHostToDevice, st);
            gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M_head, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_logits_shard);
            gpu::shard_topk64_lse_f32(
                g.lm_logits_shard, g.stoch_inv_t, g.stoch_draft_toks,
                r * g.shard_rows, g.shard_rows, M_head,
                g.stoch_top_vals, g.stoch_top_ids, g.stoch_stats, st);
            (void)hipMemcpyAsync(s_vals[r].data(), g.stoch_top_vals, s_vals[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(s_ids[r].data(), g.stoch_top_ids, s_ids[r].size() * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(s_stats[r].data(), g.stoch_stats, s_stats[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        thread_local std::mt19937_64 rng(std::random_device{}());
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        auto sample_merged_row = [&](int row, const SamplingParams& sp, int32_t dtok, bool do_reject, bool& accepted_draft) -> int32_t {
            accepted_draft = false;
            float gmax = -1e30f;
            for (int r = 0; r < tp_size_; ++r) gmax = std::max(gmax, s_stats[r][row * 4 + 0]);
            if (sp.is_greedy()) {
                float bv = -1e30f; int32_t bi = 0;
                for (int r = 0; r < tp_size_; ++r) {
                    float v = s_vals[r][row * 64];
                    int32_t id = s_ids[r][row * 64];
                    if (id >= 0 && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
                }
                if (do_reject && dtok >= 0 && bi == dtok) accepted_draft = true;
                return bi;
            }
            double total_z = 0.0;
            float dtok_val = -1e30f;
            bool has_dtok_val = false;
            for (int r = 0; r < tp_size_; ++r) {
                float rm = s_stats[r][row * 4 + 0];
                float rs = s_stats[r][row * 4 + 1];
                if (rs > 0.0f && rm > -1e29f) total_z += static_cast<double>(rs) * std::exp(static_cast<double>(rm - gmax));
                if (s_stats[r][row * 4 + 3] > 0.5f) { dtok_val = s_stats[r][row * 4 + 2]; has_dtok_val = true; }
            }
            std::pair<float, int32_t> cand[kMaxGpus * 64 + 1];
            int nc = 0;
            bool dtok_in_cand = false;
            for (int r = 0; r < tp_size_; ++r) {
                const float* vp = s_vals[r].data() + static_cast<size_t>(row) * 64;
                const int32_t* ip = s_ids[r].data() + static_cast<size_t>(row) * 64;
                for (int k = 0; k < 64; ++k) {
                    if (ip[k] < 0) break;
                    cand[nc++] = {vp[k], ip[k]};
                    if (ip[k] == dtok) dtok_in_cand = true;
                }
            }
            if (do_reject && dtok >= 0 && has_dtok_val && !dtok_in_cand) cand[nc++] = {dtok_val, dtok};
            if (nc == 0) return 0;
            std::sort(cand, cand + nc, [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            int k_lim = (sp.top_k > 0 && sp.top_k < nc) ? sp.top_k : nc;
            double probs[kMaxGpus * 64 + 1];
            double top_z = 0.0;
            for (int i = 0; i < k_lim; ++i) {
                double p = std::exp(static_cast<double>(cand[i].first - gmax));
                probs[i] = p; top_z += p;
            }
            double denom = (sp.top_k > 0 && sp.top_k < nc) ? top_z : std::max(total_z, top_z);
            for (int i = 0; i < k_lim; ++i) probs[i] /= denom;
            int keep = k_lim;
            if (sp.min_p > 0.0f) {
                double thr = probs[0] * static_cast<double>(sp.min_p);
                int c = 0;
                while (c < keep && probs[c] >= thr) ++c;
                keep = std::max(1, c);
            }
            if (sp.top_p < 1.0f) {
                double cum = 0.0; int c = 0;
                for (; c < keep; ++c) { cum += probs[c]; if (cum >= static_cast<double>(sp.top_p)) { ++c; break; } }
                keep = std::max(1, c);
            }
            double renorm = 0.0;
            for (int i = 0; i < keep; ++i) renorm += probs[i];
            if (renorm > 0.0) for (int i = 0; i < keep; ++i) probs[i] /= renorm;
            if (do_reject && dtok >= 0) {
                int didx = -1; double pd = 0.0;
                for (int i = 0; i < keep; ++i) if (cand[i].second == dtok) { didx = i; pd = probs[i]; break; }
                if (didx >= 0 && u01(rng) < pd) { accepted_draft = true; return dtok; }
                if (didx >= 0 && keep > 1) {
                    probs[didx] = 0.0;
                    double rem = 0.0;
                    for (int i = 0; i < keep; ++i) rem += probs[i];
                    if (rem <= 1e-12) probs[didx] = 1.0;
                }
            }
            double tot = 0.0;
            for (int i = 0; i < keep; ++i) tot += probs[i];
            double u = u01(rng) * tot, acc_p = 0.0;
            for (int i = 0; i < keep; ++i) { acc_p += probs[i]; if (u <= acc_p) return cand[i].second; }
            return cand[keep - 1].second;
        };
        for (int b = 0; b < B_dec; ++b) {
            auto* req = decode_reqs[b];
            const int av = dec_avail_drafts[b];
            std::vector<int32_t> acc;
            acc.reserve(8);
            bool all_acc = (av == 7);
            for (int j = 0; j < 7; ++j) {
                bool hit = false;
                const bool do_rej = (j < av);
                int32_t tok = sample_merged_row(b * 8 + j, req->sampling, do_rej ? draft_cands[b][j] : -1, do_rej, hit);
                acc.push_back(tok);
                if (!do_rej || !hit) { all_acc = false; break; }
            }
            if (all_acc) {
                bool dummy = false;
                acc.push_back(sample_merged_row(b * 8 + 7, req->sampling, -1, false, dummy));
            }
            int al = std::clamp(static_cast<int>(acc.size()), 1, 8);
            int pref = req->total_len() - 1;
            draft_reqs.push_back(req);
            draft_bonus_toks.push_back(acc.back());
            draft_new_prefs.push_back(pref + al);
            for (int j = 0; j < al; ++j) {
                ctx_pos_masked[b * 8 + j] = pref + j;
                ctx_loc_masked[b * 8 + j] = req->kv_slot_ids[pref + j];
            }
            dec_accepted[b] = std::move(acc);
        }
        for (int k = 0; k < N_pf_head; ++k) {
            int p = pf_last_indices[k];
            bool dummy = false;
            pf_first_tok[p] = sample_merged_row(M_dec + k, prefill_items[p].req->sampling, -1, false, dummy);
        }
    } else {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            auto& g = gpus_[r];
            gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M_head, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_logits_shard);
        }
        std::vector<GpuRowSampleJob> jobs;
        jobs.reserve(static_cast<size_t>(B_dec + N_pf_head));
        for (int b = 0; b < B_dec; ++b) {
            auto* req = decode_reqs[b];
            GpuRowSampleJob j{};
            j.req = req;
            j.block_size = 8;
            j.row_start = b * 8;
            j.has_draft = (req->pending_draft_tokens.size() == 7);
            j.draft_cands = j.has_draft ? draft_cands[b].data() : nullptr;
            j.generated_base = static_cast<int>(req->output_token_ids.size());
            jobs.push_back(j);
        }
        for (int k = 0; k < N_pf_head; ++k) {
            GpuRowSampleJob j{};
            j.req = prefill_items[pf_last_indices[k]].req;
            j.block_size = 1;
            j.row_start = M_dec + k;
            j.generated_base = 0;
            jobs.push_back(j);
        }
        std::vector<std::vector<int32_t>> merged_acc;
        std::vector<std::vector<TokenLogprobInfo>> merged_lps;
        sample_rows_gpu_zero_d2h(
            jobs, M_head, /*compute_lm_head=*/false, /*from_bulk=*/false, /*stream_sel=*/0,
            /*dp_local_rank=*/-1, merged_acc, merged_lps);
        for (int b = 0; b < B_dec; ++b) {
            auto* req = decode_reqs[b];
            auto& acc = merged_acc[b];
            int al = std::clamp(static_cast<int>(acc.size()), 1, 8);
            int pref = req->total_len() - 1;
            draft_reqs.push_back(req);
            draft_bonus_toks.push_back(acc.back());
            draft_new_prefs.push_back(pref + al);
            for (int j = 0; j < al; ++j) {
                ctx_pos_masked[b * 8 + j] = pref + j;
                ctx_loc_masked[b * 8 + j] = req->kv_slot_ids[pref + j];
            }
            dec_accepted[b] = std::move(acc);
            dec_logprobs[b] = std::move(merged_lps[b]);
        }
        for (int k = 0; k < N_pf_head; ++k) {
            int p = pf_last_indices[k];
            pf_first_tok[p] = merged_acc[B_dec + k][0];
            pf_first_lps[p] = std::move(merged_lps[B_dec + k]);
        }
    }

    // 4. Materialize DFlash context KV for BOTH accepted decode tokens AND all prefill tokens in ONE sweep!
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_pos, ctx_pos_masked.data(), M_tot * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, ctx_loc_masked.data(), M_tot * sizeof(int64_t), hipMemcpyHostToDevice, st);
    }
    materialize_dflash_ctx_kv(M_tot, /*sync_after=*/false, /*from_bulk=*/false);

    // 5. Generate 7 DFlash drafts for ALL active decode requests + finished prefill requests in ONE batched pass!
    std::vector<int> pf_draft_idx(B_pf, -1);
    for (int k = 0; k < N_pf_head; ++k) {
        int p = pf_last_indices[k];
        const auto& it = prefill_items[p];
        if (static_cast<int>(draft_reqs.size()) < 64 &&
            static_cast<int>(it.req->kv_slot_ids.size()) >= it.chunk_end + 8) {
            pf_draft_idx[p] = static_cast<int>(draft_reqs.size());
            draft_reqs.push_back(it.req);
            draft_bonus_toks.push_back(pf_first_tok[p]);
            draft_new_prefs.push_back(it.chunk_end);
        }
    }
    std::vector<std::vector<int32_t>> next_drafts;
    if (!draft_reqs.empty()) {
        run_dflash_draft_batch(draft_reqs, draft_bonus_toks, draft_new_prefs, 8, next_drafts);
    } else {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::unordered_map<std::string, StepOutput> results;
    for (int b = 0; b < B_dec; ++b) {
        decode_reqs[b]->tp4_kv_valid_len =
            std::max(decode_reqs[b]->tp4_kv_valid_len, decode_reqs[b]->total_len() - 1 + static_cast<int>(dec_accepted[b].size()));
        StepOutput so;
        so.next_token_ids = std::move(dec_accepted[b]);
        so.token_logprobs = std::move(dec_logprobs[b]);
        so.accepted_count = static_cast<int>(so.next_token_ids.size());
        so.spec_steps_executed = 1;
        so.spec_draft_tokens_proposed = dec_avail_drafts[b];
        if (b < static_cast<int>(next_drafts.size()) && next_drafts[b].size() == 7) {
            so.draft_next_tokens = std::move(next_drafts[b]);
        }
        so.step_ms = ms;
        so.used_aql_switch = true;
        results.emplace(decode_reqs[b]->request_id, std::move(so));
    }
    for (int p = 0; p < B_pf; ++p) {
        const auto& it = prefill_items[p];
        it.req->tp4_kv_valid_len = std::max(it.req->tp4_kv_valid_len, it.chunk_end);
        StepOutput so;
        so.step_ms = ms;
        if (it.is_last_chunk) {
            so.next_token_ids = {pf_first_tok[p]};
            so.token_logprobs = std::move(pf_first_lps[p]);
            so.accepted_count = 1;
            int di = pf_draft_idx[p];
            if (di >= 0 && di < static_cast<int>(next_drafts.size()) && next_drafts[di].size() == 7) {
                so.draft_next_tokens = std::move(next_drafts[di]);
            }
        }
        results.emplace(it.req->request_id, std::move(so));
    }
    return results;
}
std::unordered_map<std::string, StepOutput> MiMoV2ModelPackage::decode_step(
    const std::vector<GenerationRequest*>& reqs) {
    int B = static_cast<int>(reqs.size());
    if (B <= 0) return {};
    // Chunk >64 safely so TP4 fused buffers (sized for B<=64) never overflow under high concurrency!
    if (B > 64) {
        std::unordered_map<std::string, StepOutput> merged;
        merged.reserve(static_cast<size_t>(B));
        for (int b0 = 0; b0 < B; b0 += 64) {
            int b1 = std::min(B, b0 + 64);
            std::vector<GenerationRequest*> sub(reqs.begin() + b0, reqs.begin() + b1);
            auto part = decode_step(sub);
            for (auto& [k, v] : part) merged.emplace(k, std::move(v));
        }
        return merged;
    }
    sync_bulk_slice();
    solo_res_synced_ = false;
    ensure_kv_on_tp4_batch(reqs);
    auto t0 = std::chrono::steady_clock::now();

    std::vector<int64_t> h_tids(B), h_pos(B), h_loc(B), h_swa_loc(B);
    std::vector<int32_t> h_loc32(B), h_swa_loc32(B);
    std::vector<int32_t> kv_slots_flat, swa_slots_flat;
    std::vector<int32_t> kv_offs(B + 1, 0), swa_offs(B + 1, 0), q_offs(B + 1, 0);

    for (int i = 0; i < B; ++i) {
        auto* req = reqs[i];
        int cur_pos = req->total_len() - 1;
        const bool use_swa_ring = (swa_ring_pool_ && req->swa_ring_slot >= 0);
        const int32_t rb = use_swa_ring ? (1 + req->swa_ring_slot * swa_ring_stride_) : 0;
        h_tids[i] = req->output_token_ids.back();
        h_pos[i] = cur_pos;
        h_loc[i] = req->kv_slot_ids[cur_pos];
        h_loc32[i] = req->kv_slot_ids[cur_pos];
        int32_t sl = use_swa_ring ? (rb + (cur_pos % swa_ring_stride_)) : req->kv_slot_ids[cur_pos];
        h_swa_loc[i] = sl;
        h_swa_loc32[i] = sl;
        kv_slots_flat.insert(kv_slots_flat.end(), req->kv_slot_ids.begin(), req->kv_slot_ids.begin() + req->total_len());
        kv_offs[i + 1] = static_cast<int32_t>(kv_slots_flat.size());
        int swa_start = std::max(0, cur_pos - sliding_window_);
        if (use_swa_ring) {
            for (int p = swa_start; p < req->total_len(); ++p) {
                swa_slots_flat.push_back(rb + (p % swa_ring_stride_));
            }
        } else {
            swa_slots_flat.insert(swa_slots_flat.end(),
                                  req->kv_slot_ids.begin() + swa_start,
                                  req->kv_slot_ids.begin() + req->total_len());
        }
        swa_offs[i + 1] = static_cast<int32_t>(swa_slots_flat.size());
        q_offs[i + 1] = i + 1;
    }

    reset_general_ipc_state();
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), B * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_pos, h_pos.data(), B * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, h_loc.data(), B * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc_i32, h_loc32.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_swa_loc, h_swa_loc.data(), B * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_swa_loc_i32, h_swa_loc32.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, st);
        gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, B, H_DIM, st);
    }
    bool pend_dense = false, pend_moe = false;
    run_layers_fused(
        0, NUM_LAYERS, B, B, 1,
        kv_slots_flat.data(), static_cast<int>(kv_slots_flat.size()), kv_offs.data(), q_offs.data(),
        swa_slots_flat.data(), static_cast<int>(swa_slots_flat.size()), swa_offs.data(),
        nullptr, pend_dense, pend_moe, /*reduce_final_layer=*/true);

    if (has_dflash_) materialize_dflash_ctx_kv(B);

    std::vector<GpuRowSampleJob> jobs(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
        jobs[i].req = reqs[i];
        jobs[i].block_size = 1;
        jobs[i].row_start = i;
        jobs[i].generated_base = static_cast<int>(reqs[i]->output_token_ids.size());
    }
    std::vector<std::vector<int32_t>> dec_acc;
    std::vector<std::vector<TokenLogprobInfo>> dec_lps;
    sample_rows_gpu_zero_d2h(
        jobs, B, /*compute_lm_head=*/true, /*from_bulk=*/false, /*stream_sel=*/0,
        /*dp_local_rank=*/-1, dec_acc, dec_lps);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::unordered_map<std::string, StepOutput> results;
    for (int i = 0; i < B; ++i) {
        auto* req = reqs[i];
        req->tp4_kv_valid_len = std::max(req->tp4_kv_valid_len, req->total_len());
        StepOutput so;
        so.next_token_ids = std::move(dec_acc[i]);
        so.token_logprobs = std::move(dec_lps[i]);
        so.accepted_count = static_cast<int>(so.next_token_ids.size());
        so.step_ms = ms;
        results.emplace(req->request_id, std::move(so));
    }
    return results;
}

StepOutput MiMoV2ModelPackage::spec_decode_step(GenerationRequest& req, int burst_steps, ExecutionLane lane) {
    invalidate_gpu_resident_batch_state();
    ensure_kv_on_tp4(req);
    const int M_tgt = express_block_size_;
    const int K_tgt = M_tgt - 1;
    int cur_len = req.total_len();
    int prefix_len = cur_len - 1;
    int max_avail_burst = (static_cast<int>(req.kv_slot_ids.size()) - prefix_len) / M_tgt - 1;
    if (max_avail_burst < burst_steps) burst_steps = max_avail_burst;
    int needed_slots = prefix_len + M_tgt * (std::max(1, burst_steps) + 1);
    if (!has_dflash_ || !express_ready_ || burst_steps < 1 || static_cast<int>(req.kv_slot_ids.size()) < needed_slots) {
        std::vector<GenerationRequest*> one = {&req};
        return decode_step(one).at(req.request_id);
    }

    int64_t cands[16];
    for (int i = 0; i < 16; ++i) cands[i] = MASK_TOKEN_ID;
    cands[0] = req.output_token_ids.back();
    const int avail_draft = std::min(K_tgt, static_cast<int>(req.pending_draft_tokens.size()));
    for (int i = 0; i < avail_draft; ++i) cands[i + 1] = req.pending_draft_tokens[i];

    const bool use_swa_ring = (swa_ring_pool_ && req.swa_ring_slot >= 0);
    const int64_t ring_base64 = use_swa_ring ? (1LL + static_cast<int64_t>(req.swa_ring_slot) * swa_ring_stride_) : 0;
    int win_len = std::min(sliding_window_, prefix_len);
    int64_t pos_b[16]{}, loc_b[16]{}, swa_loc_b[16]{};
    int32_t loc_i32[16]{};
    for (int i = 0; i < M_tgt; ++i) {
        int pos = prefix_len + i;
        pos_b[i] = pos;
        loc_b[i] = req.kv_slot_ids[pos];
        loc_i32[i] = req.kv_slot_ids[pos];
        swa_loc_b[i] = use_swa_ring ? (ring_base64 + (pos % swa_ring_stride_)) : loc_b[i];
    }
    std::vector<int32_t> h_win_slots(win_len);
    if (win_len > 0) {
        int wstart = prefix_len - win_len;
        for (int i = 0; i < win_len; ++i) {
            h_win_slots[i] = use_swa_ring
                                 ? static_cast<int32_t>(ring_base64 + ((wstart + i) % swa_ring_stride_))
                                 : req.kv_slot_ids[wstart + i];
        }
    }
    int32_t qo_ind[2] = {0, M_tgt};
    int32_t kv_ind[2] = {0, prefix_len};
    int32_t win_ind[2] = {0, win_len};
    int32_t win_off = std::max(0, prefix_len - sliding_window_);
    int64_t pref64 = prefix_len;
    const size_t dh_ipc_b = aql_->draft_head_ipc_bytes();
    const size_t dh_part_b = aql_->draft_head_part_bytes();
    const size_t va_done_u32 = 4 * 16 * (16 + MAX_BS_X_SPLITS * 16);
    // Resolve Express lane & enforce strict disjoint CU-mask pairing with any in-flight SpatialBulk slice!
    ExecutionLane eff_lane = ExecutionLane::FullChip;
    if (lane == ExecutionLane::SpatialExpressWide && aql_->spatial_wide_valid()) {
        eff_lane = ExecutionLane::SpatialExpressWide;
    } else if ((lane == ExecutionLane::SpatialExpress || lane == ExecutionLane::SpatialExpressWide) &&
               aql_->spatial_cu_mask_valid()) {
        eff_lane = ExecutionLane::SpatialExpress;
    }
    const bool bulk_pairs_ok =
        (eff_lane == ExecutionLane::SpatialExpress && bulk_slice_lane_ == ExecutionLane::SpatialBulk) ||
        (eff_lane == ExecutionLane::SpatialExpressWide && bulk_slice_lane_ == ExecutionLane::SpatialBulkWide);
    if (eff_lane == ExecutionLane::FullChip || (bulk_slice_inflight_ && !bulk_pairs_ok)) {
        sync_bulk_slice();
    }
    const bool use_spatial_exp = (eff_lane != ExecutionLane::FullChip);
    const int n_copy_slots = static_cast<int>(std::min<size_t>(req.kv_slot_ids.size(), static_cast<size_t>(max_pos_)));
    const bool solo_res_hit =
        solo_res_synced_ &&
        solo_res_req_id_ == req.request_id &&
        prefix_len == solo_res_expected_prefix_ &&
        req.output_token_ids.back() == solo_res_expected_last_tok_ &&
        avail_draft == K_tgt &&
        express_mode_ == 0 &&
        !enable_targeted_verify_i8_;
    if (solo_res_hit) {
        // Zero-Copy Resident Solo Express Burst: dflash_post_draft_setup ALREADY updated cand_tokens,
        // positions, locations, swa_locations, kv_indices, win_kv_indices, prefix_lens, & dflash_valid_rows!
        // Only upload newly extended kv_slot_ids tail (usually 0 B!) and zero 4-byte step_cnt!
        const int tail_off = std::clamp(solo_res_uploaded_slots_, 0, n_copy_slots);
        const int tail_len = n_copy_slots - tail_off;
        if (tail_len > 0) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = use_spatial_exp ? aql_->lane_stream(r, eff_lane) : aql_->exp_stream(r);
                auto& g = gpus_[r];
                (void)hipMemcpyAsync(g.req_to_token + tail_off, req.kv_slot_ids.data() + tail_off,
                                     static_cast<size_t>(tail_len) * 4, hipMemcpyHostToDevice, st);
            }
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(use_spatial_exp ? aql_->lane_stream(r, eff_lane) : aql_->exp_stream(r));
            }
        }
    } else {
        // Drain all 4 primary streams before resetting shared IPC flags on exp_stream(r)!
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        const uint32_t init_one = 1;
        const int32_t init_vr = M_tgt;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = use_spatial_exp ? aql_->lane_stream(r, eff_lane) : aql_->exp_stream(r);
            auto& g = gpus_[r];
            // 1-launch (~15 us) flag-only IPC + dh_part reset on dedicated HIGH-prio Express stream!
            ops::reset_ipc_flags_fast(
                static_cast<uint8_t*>(g.mq_ipc_buf), static_cast<uint8_t*>(g.xo_ipc_buf),
                static_cast<uint8_t*>(g.vdh_ipc_buf), dh_ipc_b,
                g.vdh_part, dh_part_b,
                g.mq_ctl, g.xo_ctl, g.vdh_ctl,
                g.mq_ch_ready, g.xo_ss_tag,
                g.xo_router_flags, g.xo_qkv_cnt,
                g.dfm_rdy_x, g.dfm_rdy_inter, g.dfm_rdy_a,
                g.pflags, g.va_done_cnt, va_done_u32, st, tp_size_);
            // Reset Targeted Verify I8 & Express Draft Head I8 state + full valid_rows for step 0 of burst!
            (void)hipMemcpyAsync(g.dflash_valid_rows, &init_vr, sizeof(int32_t), hipMemcpyHostToDevice, st);
            if (enable_targeted_verify_i8_) {
                (void)hipMemsetAsync(g.tv_ipc_buf, 0, aql_->tv_i8_ipc_bytes(), st);
                (void)hipMemsetAsync(g.tv_part_blk, 0, static_cast<size_t>(8) * (g.nvb * 2) * 4 * sizeof(int32_t), st);
                (void)hipMemsetAsync(g.tv_tp_out, 0, 16 * sizeof(uint64_t), st);
                (void)hipMemsetAsync(g.tv_ctl, 0, 64 * sizeof(uint32_t), st);
                (void)hipMemcpyAsync(g.tv_ctl, &init_one, sizeof(uint32_t), hipMemcpyHostToDevice, st);
            }
            (void)hipMemsetAsync(g.edh_ipc_buf, 0, dh_ipc_b, st);
            (void)hipMemsetAsync(g.edh_part, 0, dh_part_b, st);
            (void)hipMemsetAsync(g.edh_ctl, 0, 64 * sizeof(uint32_t), st);
            (void)hipMemcpyAsync(g.edh_ctl, &init_one, sizeof(uint32_t), hipMemcpyHostToDevice, st);
            (void)hipMemsetAsync(g.out_hist, 0, 128 * 16 * sizeof(int64_t), st);
            (void)hipMemsetAsync(g.acc_hist, 0, 128 * 4, st);
            (void)hipMemsetAsync(g.step_cnt, 0, 4, st);
            (void)hipMemcpyAsync(g.req_to_token, req.kv_slot_ids.data(), static_cast<size_t>(n_copy_slots) * 4, hipMemcpyHostToDevice, st);
            int32_t df_qo[2] = {0, 8};
            (void)hipMemcpyAsync(g.df_qo_indptr, df_qo, 8, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.prefix_lens, &pref64, 8, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.new_seq_lens, &pref64, 8, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.cand_tokens, cands, M_tgt * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.draft_ids, cands, M_tgt * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.positions, pos_b, M_tgt * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.locations, loc_b, M_tgt * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.locations_i32, loc_i32, M_tgt * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.qo_indptr, qo_ind, 8, hipMemcpyHostToDevice, st);
            if (use_swa_ring) {
                (void)hipMemcpyAsync(g.swa_locations, swa_loc_b, M_tgt * sizeof(int64_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(g.swa_ring_base, &ring_base64, 8, hipMemcpyHostToDevice, st);
            }
            (void)hipMemcpyAsync(g.kv_indptr, kv_ind, 8, hipMemcpyHostToDevice, st);
            const int df_pref_beg = (express_mode_ != 2) ? std::max(0, prefix_len - 1024) : 0;
            const int df_pref_len = prefix_len - df_pref_beg;
            int32_t df_kv_ind[2] = {0, df_pref_len};
            (void)hipMemcpyAsync(g.df_kv_indptr, df_kv_ind, 8, hipMemcpyHostToDevice, st);
            if (prefix_len > 0) {
                (void)hipMemcpyAsync(g.kv_indices, req.kv_slot_ids.data(), prefix_len * 4, hipMemcpyHostToDevice, st);
                if (df_pref_len > 0) {
                    (void)hipMemcpyAsync(g.df_kv_indices, req.kv_slot_ids.data() + df_pref_beg, df_pref_len * 4, hipMemcpyHostToDevice, st);
                }
            }
            (void)hipMemcpyAsync(g.win_kv_indptr, win_ind, 8, hipMemcpyHostToDevice, st);
            if (win_len > 0) {
                (void)hipMemcpyAsync(g.win_kv_indices, h_win_slots.data(), win_len * 4, hipMemcpyHostToDevice, st);
            }
            (void)hipMemcpyAsync(g.win_kv_offsets, &win_off, 4, hipMemcpyHostToDevice, st);
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(use_spatial_exp ? aql_->lane_stream(r, eff_lane) : aql_->exp_stream(r));
        }
    }
    // Fire 4-GPU Zero-CU HSA/AQL Packet Switch Burst on FullChip (304), SpatialExpress (266), or SpatialExpressWide (228)!
    const int step_base = solo_res_hit ? solo_res_step_base_ : 0;
    double elapsed_ms = aql_->run_express_burst(burst_steps, eff_lane);
    (void)hipSetDevice(0);
    hipStream_t st0 = use_spatial_exp ? aql_->lane_stream(0, eff_lane) : aql_->exp_stream(0);
    const int max_hist_steps = std::clamp(burst_steps, 1, 128);
    const int slot_start = step_base & 127;
    (void)hipMemcpyAsync(pinned_batch_.solo_step_cnt, gpus_[0].step_cnt, sizeof(int32_t), hipMemcpyDeviceToHost, st0);
    if (slot_start + max_hist_steps <= 128) {
        (void)hipMemcpyAsync(pinned_batch_.solo_acc_hist + slot_start, gpus_[0].acc_hist + slot_start,
                             static_cast<size_t>(max_hist_steps) * sizeof(int32_t), hipMemcpyDeviceToHost, st0);
        (void)hipMemcpyAsync(pinned_batch_.solo_out_hist + slot_start * 16, gpus_[0].out_hist + slot_start * 16,
                             static_cast<size_t>(max_hist_steps) * 16 * sizeof(int64_t), hipMemcpyDeviceToHost, st0);
    } else {
        const int first_n = 128 - slot_start;
        const int wrap_n = max_hist_steps - first_n;
        (void)hipMemcpyAsync(pinned_batch_.solo_acc_hist + slot_start, gpus_[0].acc_hist + slot_start,
                             static_cast<size_t>(first_n) * sizeof(int32_t), hipMemcpyDeviceToHost, st0);
        (void)hipMemcpyAsync(pinned_batch_.solo_acc_hist, gpus_[0].acc_hist,
                             static_cast<size_t>(wrap_n) * sizeof(int32_t), hipMemcpyDeviceToHost, st0);
        (void)hipMemcpyAsync(pinned_batch_.solo_out_hist + slot_start * 16, gpus_[0].out_hist + slot_start * 16,
                             static_cast<size_t>(first_n) * 16 * sizeof(int64_t), hipMemcpyDeviceToHost, st0);
        (void)hipMemcpyAsync(pinned_batch_.solo_out_hist, gpus_[0].out_hist,
                             static_cast<size_t>(wrap_n) * 16 * sizeof(int64_t), hipMemcpyDeviceToHost, st0);
    }
    if (express_mode_ == 2) {
        (void)hipMemcpyAsync(pinned_batch_.solo_draft_next, gpus_[0].draft_next, 7 * sizeof(int64_t), hipMemcpyDeviceToHost, st0);
        (void)hipMemcpyAsync(pinned_batch_.solo_draft_next_2, gpus_[0].draft_next_2, 7 * sizeof(int64_t), hipMemcpyDeviceToHost, st0);
    } else {
        (void)hipMemcpyAsync(pinned_batch_.solo_draft_next, gpus_[0].draft_next,
                             static_cast<size_t>(K_tgt) * sizeof(int64_t), hipMemcpyDeviceToHost, st0);
    }
    (void)hipStreamSynchronize(st0);
    const int32_t step_end = *pinned_batch_.solo_step_cnt;
    const int32_t steps_done = std::clamp(step_end - step_base, 0, max_hist_steps);
    const int32_t* acc_hist = pinned_batch_.solo_acc_hist;
    const int64_t* out_hist = pinned_batch_.solo_out_hist;
    const int64_t* next_draft_1 = pinned_batch_.solo_draft_next;
    const int64_t* next_draft_2 = pinned_batch_.solo_draft_next_2;

    StepOutput out;
    out.used_aql_switch = true;
    out.spec_steps_executed = steps_done;
    out.spec_draft_tokens_proposed = (steps_done > 0) ? (avail_draft + (steps_done - 1) * K_tgt) : 0;
    out.step_ms = (steps_done > 0) ? (elapsed_ms / static_cast<double>(steps_done)) : elapsed_ms;
    out.accepted_count = 0;
    for (int s = 0; s < steps_done; ++s) {
        const int slot = (step_base + s) & 127;
        int acc = std::clamp(acc_hist[slot], 1, M_tgt);
        out.accepted_count += acc;
        for (int j = 0; j < acc; ++j) {
            out.next_token_ids.push_back(static_cast<int32_t>(out_hist[slot * 16 + j]));
        }
    }
    req.tp4_kv_valid_len = std::max(req.tp4_kv_valid_len, prefix_len + out.accepted_count);
    if (steps_done > 0 && !out.next_token_ids.empty() && express_mode_ == 0) {
        solo_res_synced_ = true;
        solo_res_req_id_ = req.request_id;
        solo_res_uploaded_slots_ = n_copy_slots;
        solo_res_expected_prefix_ = prefix_len + out.accepted_count;
        solo_res_expected_last_tok_ = out.next_token_ids.back();
        solo_res_step_base_ = step_end;
    } else {
        solo_res_synced_ = false;
        solo_res_step_base_ = 0;
    }
    out.draft_next_tokens.reserve(static_cast<size_t>(K_tgt));
    if (express_mode_ == 2) {
        for (int i = 0; i < 7; ++i) out.draft_next_tokens.push_back(static_cast<int32_t>(next_draft_1[i]));
        for (int i = 0; i < 7; ++i) out.draft_next_tokens.push_back(static_cast<int32_t>(next_draft_2[i]));
        out.draft_next_tokens.push_back(static_cast<int32_t>(MASK_TOKEN_ID));
    } else {
        for (int i = 0; i < K_tgt; ++i) out.draft_next_tokens.push_back(static_cast<int32_t>(next_draft_1[i]));
    }
    return out;
}
Json MiMoV2ModelPackage::runtime_info() const {
    Json j = ModelPackage::runtime_info();
    j["num_layers"] = NUM_LAYERS;
    j["tp_size"] = tp_size_;
    j["ep_size"] = tp_size_;
    j["express_aql_program_ready"] = express_ready_;
    j["loaded_from_lam_cache"] = loaded_from_lam_cache_;
    j["weight_arena_bytes_per_gpu"] = static_cast<int64_t>(gpus_[0].weight_arena_bytes);
    j["weight_load_sec"] = weight_load_sec_;
    j["lam_disk_gbs"] = lam_disk_gbs_;
    j["kv_cache_dtype"] = kv_fp8_ ? "fp8_e4m3fnuz" : "bf16";
    j["swa_ring_pool"] = swa_ring_pool_;
    j["swa_ring_stride"] = swa_ring_stride_;
    j["swa_ring_num_rings"] = swa_ring_num_rings_;
    j["swa_total_slots"] = swa_total_slots_;
    j["kv_pool_tokens"] = cfg_.kv_pool_tokens;
    j["adaptive_spec"] = cfg_.adaptive_spec;
    j["spec_block_size_override"] = cfg_.spec_block_size;
    j["solo_m16_mode"] = solo_m16_mode_;
    j["express_block_size"] = express_block_size_;
    j["express_mode"] = express_mode_ == 0 ? "M8" : (express_mode_ == 1 ? "direct16" : "chained16");
    j["batch_accept_ema"] = batch_accept_ema_;
    j["dp4_ep4_ready"] = dp4_ep4_ready_;
    j["dp4_ep4_min_bs"] = cfg_.dp4_ep4_min_bs;
    j["dp4_ep4_init_s"] = dp4_ep4_init_s_;
    j["dp4_ep4_steps_total"] = dp4_ep4_steps_total_;
    j["dp4_mega_steps_total"] = dp4_mega_steps_total_;
    j["tp4_batch_steps_total"] = tp4_batch_steps_total_;
    j["kv_hotswitch_tp4_to_dp4"] = kv_hotswitch_tp4_to_dp4_;
    j["kv_hotswitch_dp4_to_tp4"] = kv_hotswitch_dp4_to_tp4_;
    j["enable_spatial_partition"] = cfg_.enable_spatial_partition;
    j["enable_bulk_phase_gate"] = cfg_.enable_bulk_phase_gate;
    j["enable_prefill_ar_aid"] = cfg_.enable_prefill_ar_aid;
    j["enable_ep4_fp8_combine"] = cfg_.enable_ep4_fp8_combine;
    j["enable_elastic_spec"] = cfg_.enable_elastic_spec;
    j["enable_expert_weaving"] = cfg_.enable_expert_weaving;
    j["enable_targeted_verify_i8"] = enable_targeted_verify_i8_;
    j["dflash_prob_prune_tau"] = dflash_prob_prune_tau_;
    j["vram_used_gb_gpu0"] = static_cast<double>(vram_used_bytes_gpu0_) / (1024.0 * 1024.0 * 1024.0);
    j["vram_total_gb_gpu0"] = static_cast<double>(vram_total_bytes_gpu0_) / (1024.0 * 1024.0 * 1024.0);
    if (aql_) {
        j["aql_profile_ms"] = aql_->profile_ms();
        j["ep4_aid_routing_valid"] = aql_->ep4_aid_routing_valid();
        const auto sp = aql_->spatial_plan();
        j["spatial_cu_mask_valid"] = sp.valid;
        j["spatial_total_cus"] = sp.total_cus;
        j["spatial_decode_cus"] = sp.decode_cus;
        j["spatial_bulk_cus"] = sp.bulk_cus;
        j["spatial_decode_overhead"] = sp.decode_overhead;
        j["spatial_overlap_ratio"] = sp.overlap_ratio;
        j["spatial_wide_valid"] = sp.wide_valid;
        j["spatial_wide_decode_cus"] = sp.wide_decode_cus;
        j["spatial_wide_bulk_cus"] = sp.wide_bulk_cus;
        j["spatial_wide_decode_overhead"] = sp.wide_decode_overhead;
        j["spatial_wide_overlap_ratio"] = sp.wide_overlap_ratio;
        j["spatial_compute_dec_ovh"] = sp.compute_dec_ovh;
        j["spatial_hbm_dec_ovh"] = sp.hbm_dec_ovh;
        j["spatial_hbm_nt_dec_ovh"] = sp.hbm_nt_dec_ovh;
        j["spatial_xgmi_dec_ovh"] = sp.xgmi_dec_ovh;
        j["spatial_nt_bypass_helps_mall"] = sp.nt_bypass_helps_mall;
        j["spatial_gate_hbm_phase"] = sp.gate_hbm_phase_during_decode;
        j["spatial_gate_xgmi_phase"] = sp.gate_xgmi_phase_during_decode;
        if (aql_->decode_gate_stats(0) != nullptr) {
            uint64_t gs[4]{};
            (void)hipSetDevice(0);
            (void)hipMemcpy(gs, aql_->decode_gate_stats(0), sizeof(gs), hipMemcpyDeviceToHost);
            j["bulk_gate_waits"] = static_cast<int64_t>(gs[0]);
            j["bulk_gate_wait_ms"] = static_cast<double>(gs[1]) / 100000.0;  // 100 MHz s_memrealtime -> ms
            j["bulk_gate_timeouts"] = static_cast<int64_t>(gs[2]);
            j["bulk_gate_fast_passes"] = static_cast<int64_t>(gs[3]);
        }
        Json::Array maps;
        maps.reserve(tp_size_);
        for (int g = 0; g < tp_size_; ++g) {
            const int* peers = aql_->xcc_peer_map(g);
            maps.emplace_back(Json::Array(peers, peers + 8));
        }
        j["xcc_peer_maps"] = std::move(maps);
    }
    return j;
}
}  // namespace laminar::mimo

namespace laminar::mimo {

void register_mimo_v2_package(ModelRegistry& registry) {
    ModelPackageRegistration reg;
    reg.name = "mimo_v2";
    reg.hf_architectures = {"MiMoV2ForCausalLM"};
    reg.hf_model_types = {"mimo_v2"};
    reg.supported_tp_sizes = {4, 8};
    reg.create = [](const LaminarConfig& cfg, const Json& hf) -> std::unique_ptr<ModelPackage> {
        return std::make_unique<MiMoV2ModelPackage>(cfg, hf);
    };
    registry.register_package(std::move(reg));
}

}  // namespace laminar::mimo

LAMINAR_EXPORT_MODEL_PLUGIN(::laminar::mimo::register_mimo_v2_package)
