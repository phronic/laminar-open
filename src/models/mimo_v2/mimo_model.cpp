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
constexpr int MOE_INTER_TP4 = 512;
constexpr int MOE_INTER_EP4 = 2048;
constexpr int EP4_EXPERTS_PER_RANK = NUM_EXPERTS / 4;  // 64
constexpr int HEAD_DIM = 192;
constexpr int V_HEAD_DIM = 128;
constexpr int NQ_TP4 = 16;
constexpr int NQ_DP4 = 64;
constexpr int NKV_FULL_TP4 = 1;
constexpr int NKV_SWA_TP4 = 2;
constexpr int NKV_FULL_DP4 = 4;
constexpr int NKV_SWA_DP4 = 8;
constexpr int DP4_MAX_LOCAL_B = 64;     // 4 x 64 = 256 max concurrent requests in DP4+EP4!
constexpr int DP4_MAX_LOCAL_M = 512;    // 64 x 8 = 512 local tokens/GPU -> M_global = 2048
constexpr float EPS = 1e-6f;
constexpr float DFLASH_V_SCALE = 0.612f;
constexpr float SM_SCALE_TARGET = 0.07216878364870322f;  // 1 / sqrt(192)
constexpr float SM_SCALE_DFLASH = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr int64_t MASK_TOKEN_ID = 151675;
constexpr int MAX_BS_X_SPLITS = 608;
constexpr int MAX_PREFILL_CHUNK = 16384;
constexpr int MAX_MODE2_SLICE_CHUNK = 512;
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
T* g_alloc(size_t count, std::vector<void*>& pool, bool zero = false) {
    T* p = nullptr;
    size_t bytes = std::max<size_t>(1, count) * sizeof(T);
    hipError_t err = hipMalloc(&p, bytes);
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("hipMalloc failed (") + std::to_string(bytes) + "B): " + hipGetErrorString(err));
    }
    if (zero) (void)hipMemset(p, 0, bytes);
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

MiMoV2ModelPackage::MiMoV2ModelPackage(const LaminarConfig& cfg, const Json& hf_config)
    : cfg_(cfg), hf_cfg_(hf_config) {
    namespace fs = std::filesystem;
    vocab_size_ = static_cast<int>(hf_cfg_.at("vocab_size").as_int(152576));
    sliding_window_ = static_cast<int>(hf_cfg_.at("sliding_window").as_int(128));
    v_scale_ = static_cast<float>(hf_cfg_.at("attention_value_scale").as_double(0.707));
    image_token_id_ = static_cast<int32_t>(hf_cfg_.at("image_token_id").as_int(151655));
    video_token_id_ = static_cast<int32_t>(hf_cfg_.at("video_token_id").as_int(151656));
    audio_token_id_ = static_cast<int32_t>(hf_cfg_.at("audio_token_id").as_int(151669));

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
}

namespace {

constexpr size_t FULL_K_SLOT_BYTES = static_cast<size_t>(NKV_FULL_TP4) * HEAD_DIM * 2;
constexpr size_t FULL_V_SLOT_BYTES = static_cast<size_t>(NKV_FULL_TP4) * V_HEAD_DIM * 2;
constexpr size_t SWA_K_SLOT_BYTES = static_cast<size_t>(NKV_SWA_TP4) * HEAD_DIM * 2;
constexpr size_t SWA_V_SLOT_BYTES = static_cast<size_t>(NKV_SWA_TP4) * V_HEAD_DIM * 2;
constexpr size_t DFLASH_KV_SLOT_BYTES = static_cast<size_t>(2) * 128 * 2;

/// Furnace-modeled 4-GPU HIP L2TransferEngine + Contiguous `layer_first` Pinned Host KV Pool
/// (`MiMo-V2.6`: 9 Full-Attn + 39 SWA-128 + optional 5 DFlash draft KV across TP4).
///
/// Mirrors Furnace's `L2TransferEngine` + `LayerDoneCounter` (3-slot ring of 48 per-layer events):
/// - Pre-allocates ONE contiguous pinned host slab per layer (`layer_first`) so contiguous slot runs
///   coalesce into single PCIe DMA ops.
/// - `submit_d2h_async`: records compute-stream fence event, submits ALL-layer D2H on dedicated
///   non-blocking `d2h_streams_[0..3]`, records per-op `hipEvent_t` -> returns `ack_id` immediately!
/// - `submit_h2d_layerwise_async`: submits PER-layer H2D on `h2d_streams_[0..3]` in layer order
///   `0..47` (plus DFlash layers after L47), recording `layer_events_[slot][r][lid]` after each layer
///   so `wait_layer_h2d_on_compute(handle, lid)` issues a zero-CPU-stall `hipStreamWaitEvent` on
///   `compute_streams_[r]` right before layer `lid` attention while layers `lid+1..47` DMA in parallel!
class MiMoKVTransferBackend final : public KVTransferBackend {
public:
    static constexpr int RING_SLOTS = 3;

    struct RankSlabs {
        uint16_t* k_full[9]{};
        uint16_t* v_full[9]{};
        uint16_t* k_swa[39]{};
        uint16_t* v_swa[39]{};
        uint16_t* df_k[5]{};
        uint16_t* df_v[5]{};
    };

    MiMoKVTransferBackend(const RankSlabs ranks[4],
                          const hipStream_t compute_streams[4],
                          const std::vector<int>& hybrid_pattern,
                          const int full_layer_map[48],
                          const int swa_layer_map[48],
                          bool has_dflash)
        : hybrid_pattern_(hybrid_pattern), has_dflash_(has_dflash) {
        std::memcpy(full_layer_map_, full_layer_map, sizeof(full_layer_map_));
        std::memcpy(swa_layer_map_, swa_layer_map, sizeof(swa_layer_map_));
        for (int r = 0; r < 4; ++r) {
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
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                if (evs[r]) (void)hipEventDestroy(evs[r]);
            }
        }
        d2h_ack_events_.clear();
        for (int r = 0; r < 4; ++r) {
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

    bool init_host_pool(int total_host_slots, size_t /*bytes_per_slot*/) override {
        destroy_host_pool();
        if (total_host_slots <= 0) return false;
        const size_t total_bytes = static_cast<size_t>(total_host_slots) * 4ULL * bytes_per_rank_slot();
        host_slab_ = static_cast<uint8_t*>(alloc_pinned(total_bytes));
        if (!host_slab_) return false;
        host_cap_slots_ = total_host_slots;
        // Partition into `layer_first` contiguous slabs per [rank][layer] so every layer's
        // slot `h` sits at `slab + h * slot_bytes` -> contiguous host/device runs coalesce 1-to-1!
        size_t off = 0;
        const size_t cap = static_cast<size_t>(host_cap_slots_);
        for (int r = 0; r < 4; ++r) {
            for (int l = 0; l < 9; ++l) {
                h_k_full_[r][l] = host_slab_ + off; off += cap * FULL_K_SLOT_BYTES;
                h_v_full_[r][l] = host_slab_ + off; off += cap * FULL_V_SLOT_BYTES;
            }
            for (int l = 0; l < 39; ++l) {
                h_k_swa_[r][l] = host_slab_ + off; off += cap * SWA_K_SLOT_BYTES;
                h_v_swa_[r][l] = host_slab_ + off; off += cap * SWA_V_SLOT_BYTES;
            }
            if (has_dflash_) {
                for (int l = 0; l < 5; ++l) {
                    h_df_k_[r][l] = host_slab_ + off; off += cap * DFLASH_KV_SLOT_BYTES;
                    h_df_v_[r][l] = host_slab_ + off; off += cap * DFLASH_KV_SLOT_BYTES;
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

        std::array<hipEvent_t, 4> done_evs{};
        std::lock_guard<std::mutex> lk(mu_);
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = d2h_streams_[r];
            if (compute_streams_[r]) {
                (void)hipEventRecord(d2h_start_ev_[r], compute_streams_[r]);
                (void)hipStreamWaitEvent(st, d2h_start_ev_[r], 0);
            }
            auto d2h_slab = [&](uint8_t* h_slab, uint16_t* g_slab, size_t sb) {
                uint8_t* g_u8 = reinterpret_cast<uint8_t*>(g_slab);
                for (const auto& run : runs) {
                    (void)hipMemcpyAsync(
                        h_slab + static_cast<size_t>(run.b_start) * sb,
                        g_u8 + static_cast<size_t>(run.a_start) * sb,
                        static_cast<size_t>(run.len) * sb,
                        hipMemcpyDeviceToHost, st);
                }
            };
            for (int l = 0; l < 9; ++l) {
                d2h_slab(h_k_full_[r][l], ranks_[r].k_full[l], FULL_K_SLOT_BYTES);
                d2h_slab(h_v_full_[r][l], ranks_[r].v_full[l], FULL_V_SLOT_BYTES);
            }
            for (int l = 0; l < 39; ++l) {
                d2h_slab(h_k_swa_[r][l], ranks_[r].k_swa[l], SWA_K_SLOT_BYTES);
                d2h_slab(h_v_swa_[r][l], ranks_[r].v_swa[l], SWA_V_SLOT_BYTES);
            }
            if (has_dflash_) {
                for (int l = 0; l < 5; ++l) {
                    d2h_slab(h_df_k_[r][l], ranks_[r].df_k[l], DFLASH_KV_SLOT_BYTES);
                    d2h_slab(h_df_v_[r][l], ranks_[r].df_v[l], DFLASH_KV_SLOT_BYTES);
                }
            }
            (void)hipEventCreateWithFlags(&done_evs[r], hipEventDisableTiming);
            (void)hipEventRecord(done_evs[r], st);
        }
        uint64_t ack_id = next_ack_.fetch_add(1, std::memory_order_relaxed) + 1;
        d2h_ack_events_.emplace(ack_id, done_evs);
        return ack_id;
    }

    bool poll_d2h_done(uint64_t ack_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = d2h_ack_events_.find(ack_id);
        if (it == d2h_ack_events_.end()) return true;
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            if (hipEventQuery(it->second[r]) == hipErrorNotReady) return false;
        }
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventDestroy(it->second[r]);
        }
        d2h_ack_events_.erase(it);
        return true;
    }

    void sync_d2h(uint64_t ack_id) override {
        std::array<hipEvent_t, 4> evs{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = d2h_ack_events_.find(ack_id);
            if (it == d2h_ack_events_.end()) return;
            evs = it->second;
            d2h_ack_events_.erase(it);
        }
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventSynchronize(evs[r]);
            (void)hipEventDestroy(evs[r]);
        }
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
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                (void)hipEventSynchronize(h2d_done_ev_[cid][r]);
            }
        }
        producer_slot_ = cid;
        slot_in_use_[cid] = true;

        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = h2d_streams_[r];
            // Fence against compute stream so reclaimed GPU KV slots are never overwritten while still in use!
            if (compute_streams_[r]) {
                (void)hipEventRecord(h2d_start_ev_[r], compute_streams_[r]);
                (void)hipStreamWaitEvent(st, h2d_start_ev_[r], 0);
            }
            auto h2d_slab = [&](uint16_t* g_slab, uint8_t* h_slab, size_t sb) {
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
                    int si = swa_layer_map_[lid];
                    h2d_slab(ranks_[r].k_swa[si], h_k_swa_[r][si], SWA_K_SLOT_BYTES);
                    h2d_slab(ranks_[r].v_swa[si], h_v_swa_[r][si], SWA_V_SLOT_BYTES);
                } else {
                    int fi = full_layer_map_[lid];
                    h2d_slab(ranks_[r].k_full[fi], h_k_full_[r][fi], FULL_K_SLOT_BYTES);
                    h2d_slab(ranks_[r].v_full[fi], h_v_full_[r][fi], FULL_V_SLOT_BYTES);
                }
                (void)hipEventRecord(layer_h2d_ev_[cid][r][lid], st);
            }
            if (has_dflash_) {
                for (int l = 0; l < 5; ++l) {
                    h2d_slab(ranks_[r].df_k[l], h_df_k_[r][l], DFLASH_KV_SLOT_BYTES);
                    h2d_slab(ranks_[r].df_v[l], h_df_v_[r][l], DFLASH_KV_SLOT_BYTES);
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
        for (int r = 0; r < 4; ++r) {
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
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            if (hipEventQuery(h2d_done_ev_[handle.consumer_id][r]) == hipErrorNotReady) return false;
        }
        slot_in_use_[handle.consumer_id] = false;
        return true;
    }

    void sync_h2d(const LayerTransferHandle& handle) override {
        if (handle.consumer_id < 0 || handle.consumer_id >= RING_SLOTS) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_fence_[handle.consumer_id] != handle.fence_id) return;
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipEventSynchronize(h2d_done_ev_[handle.consumer_id][r]);
        }
        slot_in_use_[handle.consumer_id] = false;
    }

    size_t bytes_per_rank_slot() const {
        size_t b = 9ULL * (FULL_K_SLOT_BYTES + FULL_V_SLOT_BYTES) +
                   39ULL * (SWA_K_SLOT_BYTES + SWA_V_SLOT_BYTES);
        if (has_dflash_) b += 5ULL * 2ULL * DFLASH_KV_SLOT_BYTES;
        return b;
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

    RankSlabs ranks_[4]{};
    hipStream_t compute_streams_[4]{};
    std::vector<int> hybrid_pattern_;
    int full_layer_map_[NUM_LAYERS]{};
    int swa_layer_map_[NUM_LAYERS]{};
    bool has_dflash_ = false;

    uint8_t* host_slab_ = nullptr;
    int host_cap_slots_ = 0;
    uint8_t* h_k_full_[4][9]{};
    uint8_t* h_v_full_[4][9]{};
    uint8_t* h_k_swa_[4][39]{};
    uint8_t* h_v_swa_[4][39]{};
    uint8_t* h_df_k_[4][5]{};
    uint8_t* h_df_v_[4][5]{};

    hipStream_t d2h_streams_[4]{};
    hipStream_t h2d_streams_[4]{};
    hipEvent_t d2h_start_ev_[4]{};
    hipEvent_t h2d_start_ev_[4]{};
    hipEvent_t layer_h2d_ev_[RING_SLOTS][4][NUM_LAYERS]{};
    hipEvent_t h2d_done_ev_[RING_SLOTS][4]{};
    uint64_t slot_fence_[RING_SLOTS]{};
    bool slot_in_use_[RING_SLOTS]{};
    int producer_slot_ = -1;

    std::unordered_map<uint64_t, std::array<hipEvent_t, 4>> d2h_ack_events_;
    std::mutex mu_;
    std::atomic<uint64_t> next_ack_{0};
};

}  // namespace

ModelCacheSpec MiMoV2ModelPackage::cache_spec() const {
    ModelCacheSpec spec;
    spec.page_size = std::max(1, cfg_.kv_page_size);
    spec.num_transfer_layers = NUM_LAYERS;
    spec.sliding_window = sliding_window_;
    spec.has_full_attention = true;
    spec.has_sliding_window = true;
    spec.has_recurrent_state = false;
    spec.kv_groups.push_back(KVSlabGroupSpec{
        "full_attn_tp4", 9, 4ULL * 9ULL * (FULL_K_SLOT_BYTES + FULL_V_SLOT_BYTES), -1});
    spec.kv_groups.push_back(KVSlabGroupSpec{
        "swa_128_tp4", 39, 4ULL * 39ULL * (SWA_K_SLOT_BYTES + SWA_V_SLOT_BYTES), sliding_window_});
    if (has_dflash_) {
        spec.kv_groups.push_back(KVSlabGroupSpec{
            "dflash_ctx_tp4", 5, 4ULL * 5ULL * 2ULL * DFLASH_KV_SLOT_BYTES, -1});
    }
    return spec;
}

MiMoV2ModelPackage::~MiMoV2ModelPackage() {
    kv_xfer_.reset();
    for (auto& [k, slot] : verify_graphs_) {
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    for (auto& [k, slot] : draft_graphs_) {
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    for (auto& [k, slot] : dp4_verify_graphs_) {
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    for (auto& [k, slot] : dp4_draft_graphs_) {
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            if (slot.exec[r]) (void)hipGraphExecDestroy(slot.exec[r]);
            if (slot.graph[r]) (void)hipGraphDestroy(slot.graph[r]);
        }
    }
    for (int r = 0; r < 4; ++r) {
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
        for (void* p : g.allocs) (void)hipFree(p);
    }
}

std::unique_ptr<ReasoningParser> MiMoV2ModelPackage::create_reasoning_parser(bool /*enable_thinking*/) const {
    return std::make_unique<ThinkTagReasoningParser>("<think>", "</think>", false, true);
}

std::unique_ptr<ToolCallParser> MiMoV2ModelPackage::create_tool_call_parser() const {
    return std::make_unique<MiMoToolCallParser>(true);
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

    aql_ = std::make_unique<rt::AqlRuntime>();
    aql_->init(cfg_.kernel_dir);
    std::fprintf(stderr, "[laminar] 4-GPU AQL Switch initialized (Startup XCC/AID Auto-Profile = %.1f ms)\n",
                 aql_->profile_ms());

    load_all_48_layers_and_dflash();
    build_express_aql_program();
    {
        MiMoKVTransferBackend::RankSlabs rs[4]{};
        for (int r = 0; r < 4; ++r) {
            for (int l = 0; l < 9; ++l) {
                rs[r].k_full[l] = gpus_[r].k_full[l];
                rs[r].v_full[l] = gpus_[r].v_full[l];
            }
            for (int l = 0; l < 39; ++l) {
                rs[r].k_swa[l] = gpus_[r].k_swa[l];
                rs[r].v_swa[l] = gpus_[r].v_swa[l];
            }
            for (int l = 0; l < 5; ++l) {
                rs[r].df_k[l] = gpus_[r].df_k[l];
                rs[r].df_v[l] = gpus_[r].df_v[l];
            }
        }
        hipStream_t csts[4] = {aql_->stream(0), aql_->stream(1), aql_->stream(2), aql_->stream(3)};
        kv_xfer_ = std::make_shared<MiMoKVTransferBackend>(
            rs, csts, hybrid_pattern_, full_layer_map_, swa_layer_map_, has_dflash_);
    }
    loaded_ = true;
    (void)hipSetDevice(0);
    size_t vfree = 0, vtot = 0;
    if (hipMemGetInfo(&vfree, &vtot) == hipSuccess) {
        vram_total_bytes_gpu0_ = vtot;
        vram_used_bytes_gpu0_ = vtot - vfree;
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[laminar] MiMo-V2.6-Flash-RL C++20/HIP engine ready in %.2fs "
                 "(48L TP4%s + KV=%d + DFlash=%s + Vision=%s + Audio=%s + VRAM=%.1f/%.1f GB/GPU)\n",
                 sec,
                 dp4_ep4_ready_ ? " + DP4+EP4 Hot-Switch" : "",
                 cfg_.kv_pool_tokens,
                 has_dflash_ ? "true" : "false",
                 supports_vision() ? "true" : "false",
                 supports_audio() ? "true" : "false",
                 static_cast<double>(vram_used_bytes_gpu0_) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(vram_total_bytes_gpu0_) / (1024.0 * 1024.0 * 1024.0));
}

void MiMoV2ModelPackage::load_all_48_layers_and_dflash() {
    namespace fs = std::filesystem;
    fs::path root(cfg_.model_path);
    Json idx_json = Json::parse_file((root / "model.safetensors.index.json").string());
    const Json& wmap = idx_json.at("weight_map");

    SafetensorsFile shard0((root / "model_pp0_ep0_shard0.safetensors").string());

    // Load Vision + Audio multimodal encoders on GPU 0 first
    if (cfg_.enable_multimodal) {
        mm_enc_ = std::make_unique<MiMoMultimodalEncoders>();
        mm_enc_->load(
            hf_cfg_, shard0, cfg_.resolved_audio_tokenizer_path(),
            cfg_.enable_vision, cfg_.enable_audio, aql_->blas(0), aql_->stream(0));
        std::fprintf(stderr, "[laminar] Multimodal GPU encoders loaded: vision=%s audio=%s\n",
                     mm_enc_->has_vision() ? "true" : "false",
                     mm_enc_->has_audio() ? "true" : "false");
    }

    std::string df_dir = cfg_.resolved_dflash_path();
    has_dflash_ = !df_dir.empty();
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

    max_pos_ = std::max(cfg_.max_seq_len + 256, 32768);
    int kv_cap = cfg_.kv_pool_tokens;
    int shard_rows = vocab_size_ / 4;
    size_t mq_ipc_b = aql_->moear_ipc_bytes();
    size_t xo_ipc_b = aql_->xgpu_o_ipc_bytes();
    size_t dh_ipc_b = aql_->draft_head_ipc_bytes();
    size_t dh_part_b = aql_->draft_head_part_bytes();
    size_t tv_ipc_b = aql_->tv_i8_ipc_bytes();
    size_t pfar_ipc_b = aql_->prefill_ar_ipc_bytes();

    // 1. Allocate IPC rings, workspaces, KV caches, embed/LM-head, non-expert layers, and DFlash across 4 GPUs
    // Staging raw MXFP4 buffers for parallel shard streaming (TP4 I=512x256E + optional EP4 I=2048x64E!)
    const bool want_dp4_ep4 = cfg_.enable_dp4_ep4;
    uint8_t* raw_w13[4][NUM_LAYERS - 1]{};
    uint8_t* raw_s13[4][NUM_LAYERS - 1]{};
    uint8_t* raw_w2[4][NUM_LAYERS - 1]{};
    uint8_t* raw_s2[4][NUM_LAYERS - 1]{};
    uint8_t* raw_ep4_w13[4][NUM_LAYERS - 1]{};
    uint8_t* raw_ep4_s13[4][NUM_LAYERS - 1]{};
    uint8_t* raw_ep4_w2[4][NUM_LAYERS - 1]{};
    uint8_t* raw_ep4_s2[4][NUM_LAYERS - 1]{};

    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        g.rank = r;

        g.mq_ipc_buf = g_alloc<uint8_t>(mq_ipc_b, g.allocs, true);
        g.xo_ipc_buf = g_alloc<uint8_t>(xo_ipc_b, g.allocs, true);
        g.dh_ipc_buf = g_alloc<uint8_t>(dh_ipc_b, g.allocs, true);
        g.tv_ipc_buf = g_alloc<uint8_t>(tv_ipc_b, g.allocs, true);
        g.pfar_ipc_buf = g_alloc<uint8_t>(pfar_ipc_b, g.allocs, true);
        g.pfar_ctl = g_alloc<uint32_t>(64, g.allocs, true);
        mq_ipc_ptrs_[r] = g.mq_ipc_buf;
        xo_ipc_ptrs_[r] = g.xo_ipc_buf;
        dh_ipc_ptrs_[r] = g.dh_ipc_buf;
        tv_ipc_ptrs_[r] = g.tv_ipc_buf;
        pfar_ipc_ptrs_[r] = g.pfar_ipc_buf;
        // MoearQkv workspace (exact sizes including rotary tail!)
        g.mq_q_act = g_alloc<uint8_t>(2ULL * 512 * H_DIM, g.allocs);
        g.mq_s_act = g_alloc<float>(2ULL * 512 * 32, g.allocs);
        g.mq_ss_buf = g_alloc<float>(2ULL * 512 * 32 + 2ULL * 40 * 512 * 16, g.allocs);
        g.mq_ch_ready = g_alloc<uint32_t>(2 * 32 * 32 + 2 * 140 * 32, g.allocs, true);
        g.mq_ctl = g_alloc<uint32_t>(64, g.allocs, true);
        uint32_t one = 1;
        (void)hipMemcpyAsync(g.mq_ctl, &one, 4, hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.pfar_ctl, &one, 4, hipMemcpyHostToDevice, st);
        // VerifyAttn workspace
        g.va_part_o = g_alloc<float>(static_cast<size_t>(MAX_BS_X_SPLITS) * 16 * NQ_TP4 * 128, g.allocs);
        g.va_part_ml = g_alloc<float>(static_cast<size_t>(MAX_BS_X_SPLITS) * 16 * NQ_TP4 * 2, g.allocs);
        g.va_done_cnt = g_alloc<uint32_t>(4 * 16 * (16 + MAX_BS_X_SPLITS * 16), g.allocs, true);

        // XgpuO workspace
        g.xo_ss_buf = g_alloc<float>(2 * 512 * 32, g.allocs, true);
        g.xo_ss_tag = g_alloc<uint32_t>(2 * 512 * 32, g.allocs, true);
        g.xo_ctl = g_alloc<uint32_t>(64, g.allocs, true);
        (void)hipMemcpyAsync(g.xo_ctl, &one, 4, hipMemcpyHostToDevice, st);
        g.xo_qkv_head_buf = g_alloc<float>(64 * 16 * 128, g.allocs, true);
        g.xo_qkv_cnt = g_alloc<uint32_t>(64 * 32, g.allocs, true);
        g.xo_router_part = g_alloc<float>(2 * 16 * 256, g.allocs, true);
        g.xo_router_flags = g_alloc<uint32_t>(256 * 16, g.allocs, true);

        // Dense & Draft MLP workspaces
        g.dm_xq = g_alloc<uint8_t>(16, g.allocs);
        g.dm_xs = g_alloc<float>(16, g.allocs);
        g.dm_inter = g_alloc<uint16_t>(144ULL * (4096 + 64), g.allocs);
        g.dm_aq = g_alloc<uint8_t>(16, g.allocs);
        g.dm_as = g_alloc<float>(16, g.allocs);

        g.dfm_xq = g_alloc<uint8_t>(16, g.allocs);
        g.dfm_xs = g_alloc<float>(16, g.allocs);
        g.dfm_inter = g_alloc<uint16_t>(128ULL * (4096 + 64), g.allocs);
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
        g.moe_router_logits = g_alloc<float>(1024 * 256, g.allocs);
        g.moe_router_part = g_alloc<float>(4 * ws_rows * 256, g.allocs);
        // moe_down_buf only used for M<=1024 (M>1024 uses atomic_mode=3 FP16 atomic into moe_v17_acc_f32!)
        g.moe_down_buf = g_alloc<uint16_t>(static_cast<size_t>(1024) * 8 * H_DIM, g.allocs);
        g.moe_out_buf = g_alloc<uint16_t>(static_cast<size_t>(ws_rows) * H_DIM, g.allocs);
        g.moe_xq_v14 = g_alloc<uint32_t>(16 * (H_DIM / 4), g.allocs);
        g.moe_xs_v14 = g_alloc<float>(16 * (H_DIM / 128), g.allocs);
        g.moe_inter_q_v14 = g_alloc<uint32_t>(16 * 8 * (MOE_INTER_TP4 / 4), g.allocs);
        g.moe_inter_s_v14 = g_alloc<float>(16 * 8 * (MOE_INTER_TP4 / 32), g.allocs);
        g.moe_grp_exp = g_alloc<int32_t>(128, g.allocs);
        g.moe_grp_cnt = g_alloc<int32_t>(128, g.allocs);
        g.moe_grp_slots = g_alloc<int32_t>(128 * 16, g.allocs);
        g.moe_num_grps = g_alloc<int32_t>(1, g.allocs);
        g.moe_xq_v17 = g_alloc<uint32_t>(static_cast<size_t>(ws_rows) * (H_DIM / 4), g.allocs);
        g.moe_xs_v17 = g_alloc<float>(static_cast<size_t>(ws_rows) * (H_DIM / 128), g.allocs);
        g.moe_inter_q_v17 = g_alloc<uint32_t>(static_cast<size_t>(ws_rows) * 8 * (MOE_INTER_TP4 / 4), g.allocs);
        g.moe_inter_s_v17 = g_alloc<float>(static_cast<size_t>(ws_rows) * 8 * (MOE_INTER_TP4 / 32), g.allocs);
        g.moe_v17_sorted_slots = g_alloc<int32_t>(static_cast<size_t>(ws_rows) * 8, g.allocs);
        g.moe_v17_tile_exp = g_alloc<int32_t>(max_t_ws, g.allocs);
        g.moe_v17_tile_beg = g_alloc<int32_t>(max_t_ws, g.allocs);
        g.moe_v17_tile_cnt = g_alloc<int32_t>(max_t_ws, g.allocs);
        g.moe_v17_exp_cnt = g_alloc<int32_t>(256, g.allocs, true);
        g.moe_v17_exp_off = g_alloc<int32_t>(256, g.allocs);
        g.moe_v17_num_tiles = g_alloc<int32_t>(1, g.allocs);
        g.moe_v17_acc_f32 = g_alloc<float>(static_cast<size_t>(ws_rows) * H_DIM, g.allocs, true);
        g.pflags = g_alloc<uint32_t>(48 * 4096, g.allocs, true);
        // Embeddings + trained DFlash mask_embedding patch + final norm + LM head
        g.embed_w = g_alloc<uint16_t>(static_cast<size_t>(vocab_size_) * H_DIM, g.allocs);
        (void)hipMemcpyAsync(g.embed_w, shard0.data("model.embed_tokens.weight"),
                             static_cast<size_t>(vocab_size_) * H_DIM * 2, hipMemcpyHostToDevice, st);
        if (mask_emb_bytes.size() == H_DIM * 2) {
            (void)hipMemcpyAsync(g.embed_w + static_cast<size_t>(MASK_TOKEN_ID) * H_DIM,
                                 mask_emb_bytes.data(), H_DIM * 2, hipMemcpyHostToDevice, st);
        }
        g.final_norm = g_alloc<uint16_t>(H_DIM, g.allocs);
        (void)hipMemcpyAsync(g.final_norm, shard0.data("model.norm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);

        g.shard_rows = shard_rows;
        g.nvb = (shard_rows + 127) / 128;
        g.n16_total = g.nvb * 4;
        g.lm_bf16 = g_alloc<uint16_t>(static_cast<size_t>(shard_rows) * H_DIM, g.allocs);
        const uint8_t* lm_base = shard0.data("lm_head.weight");
        (void)hipMemcpyAsync(g.lm_bf16, lm_base + static_cast<size_t>(r) * shard_rows * H_DIM * 2,
                             static_cast<size_t>(shard_rows) * H_DIM * 2, hipMemcpyHostToDevice, st);
        g.lm_bf16_pack = g_alloc<uint16_t>(static_cast<size_t>(g.nvb) * 128 * H_DIM, g.allocs);
        gpu::pack_lm_head_bf16_gpu(g.lm_bf16, g.lm_bf16_pack, shard_rows, g.nvb, st);
        g.lm_i8_pack = g_alloc<uint8_t>(static_cast<size_t>(g.nvb) * 128 * H_DIM, g.allocs);
        g.lm_i8_scale = g_alloc<float>(static_cast<size_t>(g.nvb) * 128, g.allocs);
        g.tv_meta = g_alloc<float>(static_cast<size_t>(g.nvb) * 128 * 4, g.allocs);
        gpu::pack_lm_head_i8_meta_gpu(g.lm_bf16, g.lm_i8_pack, g.lm_i8_scale, g.tv_meta, shard_rows, g.nvb, st);
        g.lm_fp8 = g_alloc<uint8_t>(static_cast<size_t>(shard_rows) * H_DIM, g.allocs);
        g.lm_fp8_s = g_alloc<float>(shard_rows, g.allocs);
        gpu::quant_per_token_fp8_fnuz(g.lm_bf16, g.lm_fp8, g.lm_fp8_s, shard_rows, H_DIM, st);
        g.lm_bf16_logits = g_alloc<uint16_t>(static_cast<size_t>(512) * shard_rows, g.allocs);
        g.argmax_vals = g_alloc<float>(512, g.allocs);
        g.argmax_ids = g_alloc<int32_t>(512, g.allocs);

        g.dh_part = g_alloc<int64_t>(dh_part_b / 8, g.allocs, true);
        g.dh_ctl = g_alloc<uint32_t>(64, g.allocs, true);
        (void)hipMemcpyAsync(g.dh_ctl, &one, 4, hipMemcpyHostToDevice, st);
        g.vdh_ipc_buf = g_alloc<uint8_t>(dh_ipc_b, g.allocs, true);
        vdh_ipc_ptrs_[r] = g.vdh_ipc_buf;
        g.vdh_part = g_alloc<int64_t>(dh_part_b / 8, g.allocs, true);
        g.vdh_ctl = g_alloc<uint32_t>(64, g.allocs, true);
        (void)hipMemcpyAsync(g.vdh_ctl, &one, 4, hipMemcpyHostToDevice, st);
        g.stoch_inv_t = g_alloc<float>(512, g.allocs);
        g.stoch_draft_toks = g_alloc<int32_t>(512, g.allocs);
        g.stoch_top_vals = g_alloc<float>(512 * 64, g.allocs);
        g.stoch_top_ids = g_alloc<int32_t>(512 * 64, g.allocs);
        g.stoch_stats = g_alloc<float>(512 * 4, g.allocs);
        g.tv_hidden = g_alloc<uint16_t>(8 * H_DIM, g.allocs);
        g.tv_pred_ids = g_alloc<int64_t>(8, g.allocs, true);
        g.tv_xq_pack = g_alloc<uint8_t>(8 * 4224, g.allocs);
        g.tv_meta_row = g_alloc<uint32_t>(8 * 8, g.allocs, true);
        g.tv_part_blk = g_alloc<int32_t>(8 * (g.nvb * 2) * 4, g.allocs, true);
        g.tv_rowflag = g_alloc<uint32_t>(8 * 16, g.allocs, true);
        g.tv_tp_out = g_alloc<int32_t>(16 * 2, g.allocs, true);
        g.tv_ctl = g_alloc<uint32_t>(64, g.allocs, true);
        (void)hipMemcpyAsync(g.tv_ctl, &one, 4, hipMemcpyHostToDevice, st);

        // RoPE tables
        g.cs_full = g_alloc<uint16_t>(static_cast<size_t>(max_pos_) * 64, g.allocs);
        g.cs_swa = g_alloc<uint16_t>(static_cast<size_t>(max_pos_) * 64, g.allocs);
        gpu::build_rope_cache_bf16(g.cs_full, max_pos_, 64, 10000000.0, st);
        gpu::build_rope_cache_bf16(g.cs_swa, max_pos_, 64, 10000.0, st);

        // Helper to upload & shard a TP4 row-split FP8 QKV projection
        auto load_qkv_shard = [&](const std::string& prefix, LayerWeights& lw) {
            const auto& wm = shard0.meta(prefix + "qkv_proj.weight");
            const auto& sm = shard0.meta(prefix + "qkv_proj.weight_scale_inv");
            int n_loc = static_cast<int>(wm.shape[0] / 4);
            int s_rows = static_cast<int>(sm.shape[0] / 4);
            int s_cols = static_cast<int>(sm.shape[1]);
            uint8_t* tmp_w = nullptr;
            uint8_t* tmp_fnuz = nullptr;
            float* tmp_s = nullptr;
            (void)hipMalloc(&tmp_w, static_cast<size_t>(n_loc) * H_DIM);
            (void)hipMalloc(&tmp_fnuz, static_cast<size_t>(n_loc) * H_DIM);
            (void)hipMalloc(&tmp_s, static_cast<size_t>(s_rows) * s_cols * sizeof(float));
            (void)hipMemcpyAsync(tmp_w, shard0.data(prefix + "qkv_proj.weight") + static_cast<size_t>(r) * n_loc * H_DIM,
                                 static_cast<size_t>(n_loc) * H_DIM, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(tmp_s, shard0.data(prefix + "qkv_proj.weight_scale_inv") + static_cast<size_t>(r) * s_rows * s_cols * 4,
                                 static_cast<size_t>(s_rows) * s_cols * 4, hipMemcpyHostToDevice, st);
            lw.wq_p = g_alloc<uint8_t>(static_cast<size_t>(n_loc) * H_DIM, g.allocs);
            lw.sq = g_alloc<float>(static_cast<size_t>(s_rows) * s_cols, g.allocs);
            lw.wq_fp8 = g_alloc<uint8_t>(static_cast<size_t>(n_loc) * H_DIM, g.allocs);
            lw.wq_fp8_s = g_alloc<float>(n_loc, g.allocs);
            lw.n_qkv_loc = n_loc;
            gpu::convert_e4m3fn_to_fnuz(tmp_w, tmp_fnuz, static_cast<size_t>(n_loc) * H_DIM, st);
            gpu::scale_f32(tmp_s, lw.sq, 2.0f, static_cast<size_t>(s_rows) * s_cols, st);
            gpu::pack_fp8_qkv_gpu(tmp_fnuz, lw.wq_p, n_loc, H_DIM, st);
            gpu::requant_fp8_blk128_to_per_row(tmp_fnuz, lw.sq, lw.wq_fp8, lw.wq_fp8_s, n_loc, H_DIM, st);
            (void)hipStreamSynchronize(st);
            (void)hipFree(tmp_w);
            (void)hipFree(tmp_fnuz);
            (void)hipFree(tmp_s);
        };

        auto load_o_proj_shard = [&](const SafetensorsFile& sf, const std::string& key,
                                     int8_t*& wo_p, uint16_t*& wo_s,
                                     uint8_t** wo_fp8_out = nullptr, float** wo_fp8_s_out = nullptr) {
            // o_proj: [4096, 8192] BF16 -> column shard [4096, 2048]
            const uint16_t* src = reinterpret_cast<const uint16_t*>(sf.data(key));
            std::vector<uint16_t> h_sh(static_cast<size_t>(H_DIM) * 2048);
            for (int row = 0; row < H_DIM; ++row) {
                std::memcpy(h_sh.data() + static_cast<size_t>(row) * 2048,
                            src + static_cast<size_t>(row) * 8192 + r * 2048, 2048 * 2);
            }
            uint16_t* d_sh = nullptr;
            (void)hipMalloc(&d_sh, h_sh.size() * 2);
            (void)hipMemcpyAsync(d_sh, h_sh.data(), h_sh.size() * 2, hipMemcpyHostToDevice, st);
            wo_p = g_alloc<int8_t>(static_cast<size_t>(H_DIM) * 2048, g.allocs);
            wo_s = g_alloc<uint16_t>(static_cast<size_t>(H_DIM) * 16, g.allocs);
            gpu::pack_o_proj_w8a16_gpu(d_sh, wo_p, wo_s, H_DIM, 2048, st);
            if (wo_fp8_out && wo_fp8_s_out) {
                *wo_fp8_out = g_alloc<uint8_t>(static_cast<size_t>(H_DIM) * 2048, g.allocs);
                *wo_fp8_s_out = g_alloc<float>(H_DIM, g.allocs);
                gpu::quant_per_token_fp8_fnuz(d_sh, *wo_fp8_out, *wo_fp8_s_out, H_DIM, 2048, st);
            }
            (void)hipStreamSynchronize(st);
            (void)hipFree(d_sh);
        };
        // Load all 48 layers' non-expert weights
        g.layers.resize(NUM_LAYERS);
        for (int lid = 0; lid < NUM_LAYERS; ++lid) {
            auto& lw = g.layers[lid];
            lw.is_dense = (lid == 0);
            lw.is_swa = (hybrid_pattern_[lid] == 1);
            std::string lp = "model.layers." + std::to_string(lid) + ".";

            lw.in_norm = g_alloc<uint16_t>(H_DIM, g.allocs);
            lw.post_norm = g_alloc<uint16_t>(H_DIM, g.allocs);
            (void)hipMemcpyAsync(lw.in_norm, shard0.data(lp + "input_layernorm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(lw.post_norm, shard0.data(lp + "post_attention_layernorm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
            load_qkv_shard(lp + "self_attn.", lw);
            load_o_proj_shard(shard0, lp + "self_attn.o_proj.weight", lw.wo_p, lw.wo_s, &lw.wo_fp8, &lw.wo_fp8_s);
            if (lw.is_swa) {
                lw.sink = g_alloc<uint16_t>(NQ_TP4, g.allocs);
                (void)hipMemcpyAsync(lw.sink, shard0.data(lp + "self_attn.attention_sink_bias") + r * NQ_TP4 * 2,
                                     NQ_TP4 * 2, hipMemcpyHostToDevice, st);
            }

            if (lw.is_dense) {
                // Layer 0 Dense MLP (gate/up row-sharded [8192, 4096], down col-sharded [4096, 4096])
                uint8_t* tmp_gu = nullptr; uint8_t* tmp_gu_f = nullptr; float* tmp_gus = nullptr;
                (void)hipMalloc(&tmp_gu, 8192ULL * H_DIM);
                (void)hipMalloc(&tmp_gu_f, 8192ULL * H_DIM);
                (void)hipMalloc(&tmp_gus, 64ULL * 32 * 4);
                (void)hipMemcpyAsync(tmp_gu, shard0.data(lp + "mlp.gate_proj.weight") + static_cast<size_t>(r) * 4096 * H_DIM, 4096ULL * H_DIM, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(tmp_gu + 4096ULL * H_DIM, shard0.data(lp + "mlp.up_proj.weight") + static_cast<size_t>(r) * 4096 * H_DIM, 4096ULL * H_DIM, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(tmp_gus, shard0.data(lp + "mlp.gate_proj.weight_scale_inv") + static_cast<size_t>(r) * 32 * 32 * 4, 32ULL * 32 * 4, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(tmp_gus + 32ULL * 32, shard0.data(lp + "mlp.up_proj.weight_scale_inv") + static_cast<size_t>(r) * 32 * 32 * 4, 32ULL * 32 * 4, hipMemcpyHostToDevice, st);
                lw.w13_p = g_alloc<uint8_t>(8192ULL * H_DIM, g.allocs);
                lw.s13 = g_alloc<float>(64ULL * 32, g.allocs);
                lw.gu_bf16 = g_alloc<uint16_t>(8192ULL * H_DIM, g.allocs);
                lw.gu_fp8 = g_alloc<uint8_t>(8192ULL * H_DIM, g.allocs);
                lw.gu_fp8_s = g_alloc<float>(8192, g.allocs);
                gpu::convert_e4m3fn_to_fnuz(tmp_gu, tmp_gu_f, 8192ULL * H_DIM, st);
                gpu::scale_f32(tmp_gus, lw.s13, 2.0f, 64ULL * 32, st);
                gpu::pack_fp8_dense_gpu(tmp_gu_f, lw.w13_p, 8192, H_DIM, st);
                gpu::dequant_fp8_blk128_to_bf16(tmp_gu_f, lw.s13, lw.gu_bf16, 8192, H_DIM, st);
                gpu::requant_fp8_blk128_to_per_row(tmp_gu_f, lw.s13, lw.gu_fp8, lw.gu_fp8_s, 8192, H_DIM, st);
                // Down proj [4096, 16384] -> col shard [4096, 4096], scale [32, 128] -> [32, 32]
                std::vector<uint8_t> h_dn(4096ULL * 4096);
                const uint8_t* dn_src = shard0.data(lp + "mlp.down_proj.weight");
                for (int row = 0; row < 4096; ++row) {
                    std::memcpy(h_dn.data() + static_cast<size_t>(row) * 4096,
                                dn_src + static_cast<size_t>(row) * 16384 + r * 4096, 4096);
                }
                std::vector<float> h_dns(32 * 32);
                const float* dns_src = reinterpret_cast<const float*>(shard0.data(lp + "mlp.down_proj.weight_scale_inv"));
                for (int row = 0; row < 32; ++row) {
                    std::memcpy(h_dns.data() + row * 32, dns_src + row * 128 + r * 32, 32 * 4);
                }
                uint8_t* tmp_dn = nullptr; uint8_t* tmp_dn_f = nullptr; float* tmp_dns = nullptr;
                (void)hipMalloc(&tmp_dn, h_dn.size());
                (void)hipMalloc(&tmp_dn_f, h_dn.size());
                (void)hipMalloc(&tmp_dns, h_dns.size() * 4);
                (void)hipMemcpyAsync(tmp_dn, h_dn.data(), h_dn.size(), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(tmp_dns, h_dns.data(), h_dns.size() * 4, hipMemcpyHostToDevice, st);
                lw.w2_p = g_alloc<uint8_t>(4096ULL * 4096, g.allocs);
                lw.s2 = g_alloc<float>(32 * 32, g.allocs);
                lw.dn_bf16 = g_alloc<uint16_t>(4096ULL * 4096, g.allocs);
                lw.dn_fp8 = g_alloc<uint8_t>(4096ULL * 4096, g.allocs);
                lw.dn_fp8_s = g_alloc<float>(4096, g.allocs);
                gpu::convert_e4m3fn_to_fnuz(tmp_dn, tmp_dn_f, h_dn.size(), st);
                gpu::scale_f32(tmp_dns, lw.s2, 2.0f, 32 * 32, st);
                gpu::pack_fp8_dense_gpu(tmp_dn_f, lw.w2_p, 4096, 4096, st);
                gpu::dequant_fp8_blk128_to_bf16(tmp_dn_f, lw.s2, lw.dn_bf16, 4096, 4096, st);
                gpu::requant_fp8_blk128_to_per_row(tmp_dn_f, lw.s2, lw.dn_fp8, lw.dn_fp8_s, 4096, 4096, st);
                (void)hipStreamSynchronize(st);
                (void)hipFree(tmp_gu); (void)hipFree(tmp_gu_f); (void)hipFree(tmp_gus);
                (void)hipFree(tmp_dn); (void)hipFree(tmp_dn_f); (void)hipFree(tmp_dns);
            } else {
                lw.router_w = g_alloc<uint16_t>(NUM_EXPERTS * H_DIM, g.allocs);
                lw.router_w_p = g_alloc<uint16_t>(NUM_EXPERTS * H_DIM, g.allocs);
                lw.router_b = g_alloc<float>(NUM_EXPERTS, g.allocs);
                (void)hipMemcpyAsync(lw.router_w, shard0.data(lp + "mlp.gate.weight"), NUM_EXPERTS * H_DIM * 2, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(lw.router_b, shard0.data(lp + "mlp.gate.e_score_correction_bias"), NUM_EXPERTS * 4, hipMemcpyHostToDevice, st);
                (void)hipMalloc(&raw_w13[r][lid - 1], static_cast<size_t>(NUM_EXPERTS) * 2 * MOE_INTER_TP4 * 2048);
                (void)hipMalloc(&raw_s13[r][lid - 1], static_cast<size_t>(NUM_EXPERTS) * 2 * MOE_INTER_TP4 * 128);
                (void)hipMalloc(&raw_w2[r][lid - 1], static_cast<size_t>(NUM_EXPERTS) * H_DIM * (MOE_INTER_TP4 / 2));
                (void)hipMalloc(&raw_s2[r][lid - 1], static_cast<size_t>(NUM_EXPERTS) * H_DIM * (MOE_INTER_TP4 / 32));
                if (want_dp4_ep4) {
                    (void)hipMalloc(&raw_ep4_w13[r][lid - 1], static_cast<size_t>(EP4_EXPERTS_PER_RANK) * 2 * MOE_INTER_EP4 * 2048);
                    (void)hipMalloc(&raw_ep4_s13[r][lid - 1], static_cast<size_t>(EP4_EXPERTS_PER_RANK) * 2 * MOE_INTER_EP4 * 128);
                    (void)hipMalloc(&raw_ep4_w2[r][lid - 1], static_cast<size_t>(EP4_EXPERTS_PER_RANK) * H_DIM * (MOE_INTER_EP4 / 2));
                    (void)hipMalloc(&raw_ep4_s2[r][lid - 1], static_cast<size_t>(EP4_EXPERTS_PER_RANK) * H_DIM * (MOE_INTER_EP4 / 32));
                }
            }
        }

        // Load DFlash 5-layer weights
        if (has_dflash_ && df_sf) {
            // fc: [4096, 20480] -> col shard [4096, 5120]
            const uint16_t* fc_src = reinterpret_cast<const uint16_t*>(df_sf->data("fc.weight"));
            std::vector<uint16_t> h_fc(static_cast<size_t>(H_DIM) * 5120);
            for (int row = 0; row < H_DIM; ++row) {
                std::memcpy(h_fc.data() + static_cast<size_t>(row) * 5120,
                            fc_src + static_cast<size_t>(row) * 20480 + r * 5120, 5120 * 2);
            }
            g.df_fc_bf16 = g_alloc<uint16_t>(h_fc.size(), g.allocs);
            (void)hipMemcpyAsync(g.df_fc_bf16, h_fc.data(), h_fc.size() * 2, hipMemcpyHostToDevice, st);
            g.df_fc_p = g_alloc<uint16_t>(h_fc.size(), g.allocs);
            gpu::pack_bf16_mfma_gpu(g.df_fc_bf16, g.df_fc_p, H_DIM, 5120, st);
            g.df_fc_fp8 = g_alloc<uint8_t>(h_fc.size(), g.allocs);
            g.df_fc_fp8_s = g_alloc<float>(H_DIM, g.allocs);
            gpu::quant_per_token_fp8_fnuz(g.df_fc_bf16, g.df_fc_fp8, g.df_fc_fp8_s, H_DIM, 5120, st);
            (void)hipStreamSynchronize(st);
            g.df_hnorm = g_alloc<uint16_t>(H_DIM, g.allocs);
            g.df_norm = g_alloc<uint16_t>(H_DIM, g.allocs);
            (void)hipMemcpyAsync(g.df_hnorm, df_sf->data("hidden_norm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.df_norm, df_sf->data("norm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);

            g.df_layers.resize(5);
            std::vector<uint16_t> h_flat_kv(static_cast<size_t>(2560) * H_DIM);
            size_t fk_off = 0;
            for (int i = 0; i < 5; ++i) {
                auto& dl = g.df_layers[i];
                std::string dp = "layers." + std::to_string(i) + ".";
                dl.in_norm = g_alloc<uint16_t>(H_DIM, g.allocs);
                dl.post_norm = g_alloc<uint16_t>(H_DIM, g.allocs);
                dl.q_norm = g_alloc<uint16_t>(128, g.allocs);
                dl.k_norm = g_alloc<uint16_t>(128, g.allocs);
                dl.sink = g_alloc<uint16_t>(16, g.allocs);
                (void)hipMemcpyAsync(dl.in_norm, df_sf->data(dp + "input_layernorm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(dl.post_norm, df_sf->data(dp + "post_attention_layernorm.weight"), H_DIM * 2, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(dl.q_norm, df_sf->data(dp + "self_attn.q_norm.weight"), 128 * 2, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(dl.k_norm, df_sf->data(dp + "self_attn.k_norm.weight"), 128 * 2, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(dl.sink, df_sf->data(dp + "self_attn.attention_sink_bias") + r * 16 * 2, 16 * 2, hipMemcpyHostToDevice, st);

                // Q[2048, 4096], K[256, 4096], V[256, 4096]
                const uint16_t* qw = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "self_attn.q_proj.weight")) + static_cast<size_t>(r) * 2048 * H_DIM;
                const uint16_t* kw = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "self_attn.k_proj.weight")) + static_cast<size_t>(r) * 256 * H_DIM;
                const uint16_t* vw = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "self_attn.v_proj.weight")) + static_cast<size_t>(r) * 256 * H_DIM;
                std::memcpy(h_flat_kv.data() + fk_off, kw, 256ULL * H_DIM * 2); fk_off += 256ULL * H_DIM;
                std::memcpy(h_flat_kv.data() + fk_off, vw, 256ULL * H_DIM * 2); fk_off += 256ULL * H_DIM;

                uint16_t* d_qkv = nullptr;
                (void)hipMalloc(&d_qkv, 2560ULL * H_DIM * 2);
                (void)hipMemcpyAsync(d_qkv, qw, 2048ULL * H_DIM * 2, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(d_qkv + 2048ULL * H_DIM, kw, 256ULL * H_DIM * 2, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(d_qkv + 2304ULL * H_DIM, vw, 256ULL * H_DIM * 2, hipMemcpyHostToDevice, st);
                gpu::scale_bf16_inplace(d_qkv + 2304ULL * H_DIM, DFLASH_V_SCALE, 256ULL * H_DIM, st);
                dl.qkv_p = g_alloc<uint16_t>(2560ULL * H_DIM, g.allocs);
                gpu::pack_bf16_mfma_gpu(d_qkv, dl.qkv_p, 2560, H_DIM, st);
                dl.qkv_fp8 = g_alloc<uint8_t>(2560ULL * H_DIM, g.allocs);
                dl.qkv_fp8_s = g_alloc<float>(2560, g.allocs);
                gpu::quant_per_token_fp8_fnuz(d_qkv, dl.qkv_fp8, dl.qkv_fp8_s, 2560, H_DIM, st);
                (void)hipStreamSynchronize(st);
                (void)hipFree(d_qkv);

                load_o_proj_shard(*df_sf, dp + "self_attn.o_proj.weight", dl.o_p, dl.o_s, &dl.o_fp8, &dl.o_fp8_s);

                // Draft MLP gate_up [8192, 4096] & down [4096, 4096]
                uint16_t* d_gu = nullptr;
                (void)hipMalloc(&d_gu, 8192ULL * H_DIM * 2);
                (void)hipMemcpyAsync(d_gu, df_sf->data(dp + "mlp.gate_proj.weight") + static_cast<size_t>(r) * 4096 * H_DIM * 2, 4096ULL * H_DIM * 2, hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(d_gu + 4096ULL * H_DIM, df_sf->data(dp + "mlp.up_proj.weight") + static_cast<size_t>(r) * 4096 * H_DIM * 2, 4096ULL * H_DIM * 2, hipMemcpyHostToDevice, st);
                dl.w13_p = g_alloc<int8_t>(8192ULL * H_DIM, g.allocs);
                dl.s13 = g_alloc<uint32_t>(256ULL * 32 * 16, g.allocs);
                gpu::pack_draft_gu_w128_gpu(d_gu, dl.w13_p, dl.s13, 4096, st);
                dl.gu_fp8 = g_alloc<uint8_t>(8192ULL * H_DIM, g.allocs);
                dl.gu_fp8_s = g_alloc<float>(8192, g.allocs);
                gpu::quant_per_token_fp8_fnuz(d_gu, dl.gu_fp8, dl.gu_fp8_s, 8192, H_DIM, st);

                std::vector<uint16_t> h_dn(4096ULL * 4096);
                const uint16_t* dn_s = reinterpret_cast<const uint16_t*>(df_sf->data(dp + "mlp.down_proj.weight"));
                for (int row = 0; row < 4096; ++row) {
                    std::memcpy(h_dn.data() + static_cast<size_t>(row) * 4096,
                                dn_s + static_cast<size_t>(row) * 16384 + r * 4096, 4096 * 2);
                }
                uint16_t* d_dn = nullptr;
                (void)hipMalloc(&d_dn, h_dn.size() * 2);
                (void)hipMemcpyAsync(d_dn, h_dn.data(), h_dn.size() * 2, hipMemcpyHostToDevice, st);
                dl.w2_p = g_alloc<int8_t>(4096ULL * 4096, g.allocs);
                dl.s2 = g_alloc<uint16_t>(256ULL * 8 * 16 * 4, g.allocs);
                gpu::pack_draft_down_w128_gpu(d_dn, dl.w2_p, dl.s2, 4096, st);
                dl.dn_fp8 = g_alloc<uint8_t>(4096ULL * 4096, g.allocs);
                dl.dn_fp8_s = g_alloc<float>(4096, g.allocs);
                gpu::quant_per_token_fp8_fnuz(d_dn, dl.dn_fp8, dl.dn_fp8_s, 4096, 4096, st);
                (void)hipStreamSynchronize(st);
                (void)hipFree(d_gu);
                (void)hipFree(d_dn);
            }
            g.df_flat_kv_bf16 = g_alloc<uint16_t>(h_flat_kv.size(), g.allocs);
            (void)hipMemcpyAsync(g.df_flat_kv_bf16, h_flat_kv.data(), h_flat_kv.size() * 2, hipMemcpyHostToDevice, st);
            g.df_flat_kv_p = g_alloc<uint16_t>(h_flat_kv.size(), g.allocs);
            gpu::pack_bf16_mfma_gpu(g.df_flat_kv_bf16, g.df_flat_kv_p, 2560, H_DIM, st);
            g.df_flat_kv_fp8 = g_alloc<uint8_t>(h_flat_kv.size(), g.allocs);
            g.df_flat_kv_fp8_s = g_alloc<float>(2560, g.allocs);
            gpu::quant_per_token_fp8_fnuz(g.df_flat_kv_bf16, g.df_flat_kv_fp8, g.df_flat_kv_fp8_s, 2560, H_DIM, st);
            (void)hipStreamSynchronize(st);
        }
        // KV Cache Slabs (9 Full + 39 SWA + 5 DFlash)
        for (int i = 0; i < 9; ++i) {
            g.k_full[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_FULL_TP4 * HEAD_DIM, g.allocs, true);
            g.v_full[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_FULL_TP4 * V_HEAD_DIM, g.allocs, true);
        }
        for (int i = 0; i < 39; ++i) {
            g.k_swa[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_SWA_TP4 * HEAD_DIM, g.allocs, true);
            g.v_swa[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_SWA_TP4 * V_HEAD_DIM, g.allocs, true);
        }
        for (int i = 0; i < 5; ++i) {
            g.df_k[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * 2 * 128, g.allocs, true);
            g.df_v[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * 2 * 128, g.allocs, true);
        }

        // Express AQL solo metadata buffers
        g.req_to_token = g_alloc<int32_t>(max_pos_, g.allocs, true);
        g.req_pool_idx = g_alloc<int64_t>(1, g.allocs, true);
        g.prefix_lens = g_alloc<int64_t>(1, g.allocs, true);
        g.new_seq_lens = g_alloc<int64_t>(1, g.allocs, true);
        g.accept_lens = g_alloc<int32_t>(1, g.allocs, true);
        g.accept_index = g_alloc<int32_t>(8, g.allocs, true);
        g.bonus_tokens = g_alloc<int64_t>(1, g.allocs, true);
        g.draft_ids = g_alloc<int64_t>(8, g.allocs, true);
        g.cand_tokens = g_alloc<int64_t>(8, g.allocs, true);
        g.block_ids = g_alloc<int64_t>(8, g.allocs, true);
        g.draft_next = g_alloc<int64_t>(7, g.allocs, true);
        g.positions = g_alloc<int64_t>(8, g.allocs, true);
        g.locations = g_alloc<int64_t>(8, g.allocs, true);
        g.locations_i32 = g_alloc<int32_t>(8, g.allocs, true);
        g.df_pos = g_alloc<int64_t>(8, g.allocs, true);
        g.df_loc = g_alloc<int64_t>(8, g.allocs, true);
        g.df_loc_i32 = g_alloc<int32_t>(8, g.allocs, true);
        g.df_ctx_pos = g_alloc<int64_t>(8, g.allocs, true);
        g.df_ctx_loc = g_alloc<int64_t>(8, g.allocs, true);
        g.qo_indptr = g_alloc<int32_t>(2, g.allocs, true);
        int32_t qo_init[2] = {0, 8};
        (void)hipMemcpyAsync(g.qo_indptr, qo_init, 8, hipMemcpyHostToDevice, st);
        g.kv_indptr = g_alloc<int32_t>(2, g.allocs, true);
        g.kv_indices = g_alloc<int32_t>(max_pos_, g.allocs, true);
        g.win_kv_indptr = g_alloc<int32_t>(2, g.allocs, true);
        g.win_kv_indices = g_alloc<int32_t>(256, g.allocs, true);
        g.win_kv_offsets = g_alloc<int32_t>(1, g.allocs, true);
        g.df_kv_indptr = g_alloc<int32_t>(2, g.allocs, true);
        g.df_kv_indices = g_alloc<int32_t>(max_pos_, g.allocs, true);
        g.df_sel_idx = g_alloc<int32_t>(7, g.allocs);
        int32_t sel_init[7] = {1, 2, 3, 4, 5, 6, 7};
        (void)hipMemcpyAsync(g.df_sel_idx, sel_init, sizeof(sel_init), hipMemcpyHostToDevice, st);

        // Dynamic prefill/decode staging buffers (supports up to 16K prefill AND bs=64 decode!)
        g.dyn_tok_ids = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.dyn_pos = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.dyn_loc = g_alloc<int64_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.dyn_kv_slots = g_alloc<int32_t>(static_cast<size_t>(cfg_.max_seq_len) * 64, g.allocs);
        g.dyn_kv_offsets = g_alloc<int32_t>(260, g.allocs);
        g.dyn_q_offsets = g_alloc<int32_t>(260, g.allocs);
        g.dyn_swa_slots = g_alloc<int32_t>(static_cast<size_t>(64) * 256, g.allocs);
        g.dyn_swa_offsets = g_alloc<int32_t>(260, g.allocs);
        g.dyn_loc_i32 = g_alloc<int32_t>(MAX_PREFILL_CHUNK, g.allocs);
        g.lm_logits_shard = g_alloc<float>(static_cast<size_t>(512) * shard_rows, g.allocs);

        // Activations (up to 16K prefill + bs=64x8=512 batched DFlash!)
        g.resid_a = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.resid_b = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.norm_buf = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.q_buf = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * NQ_TP4 * HEAD_DIM, g.allocs);
        g.attn_out = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * NQ_TP4 * V_HEAD_DIM, g.allocs);
        g.dense_out = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.dense_gu_tmp = g_alloc<uint16_t>(static_cast<size_t>(MAX_MOE_V17_ROWS) * 8192, g.allocs);
        g.dense_act_tmp = g_alloc<uint16_t>(static_cast<size_t>(MAX_MOE_V17_ROWS) * 4096, g.allocs);
        g.aux_cat = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * 5 * H_DIM, g.allocs);
        g.df_ctx_h = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.df_flat_kv = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * 2560, g.allocs);
        g.df_emb = g_alloc<uint16_t>(512ULL * H_DIM, g.allocs);
        g.df_h = g_alloc<uint16_t>(512ULL * H_DIM, g.allocs);
        g.df_res = g_alloc<uint16_t>(512ULL * H_DIM, g.allocs);
        g.df_qkv_tmp = g_alloc<uint16_t>(512ULL * 2560, g.allocs);
        g.df_q = g_alloc<uint16_t>(512ULL * 16 * 128, g.allocs);
        g.df_attn = g_alloc<uint16_t>(512ULL * 16 * 128, g.allocs);
        g.out_hist = g_alloc<int64_t>(128 * 8, g.allocs, true);
        g.acc_hist = g_alloc<int32_t>(128, g.allocs, true);
        g.step_cnt = g_alloc<int32_t>(1, g.allocs, true);
        if (r == 0) {
            g.ar_scratch = g_alloc<uint16_t>(static_cast<size_t>(3) * 1024 * H_DIM, g.allocs);
        }
        // 16K 2-Microbatch Overlapped Prefill Scratch + Sync Events (zero per-layer alloc!)
        g.pf_x_fp8 = g_alloc<uint8_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_x_fp8_s = g_alloc<float>(MAX_PREFILL_CHUNK, g.allocs);
        g.pf_qkv = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * 3712, g.allocs);
        g.pf_o_tmp = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_res0 = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_res1 = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_norm0 = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_norm1 = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_ffn_in = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_res_attn = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_moe_out = g_alloc<uint16_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * H_DIM, g.allocs);
        g.pf_k_contig = g_alloc<uint16_t>(static_cast<size_t>(max_pos_) * NKV_SWA_TP4 * HEAD_DIM, g.allocs);
        g.pf_v_contig = g_alloc<uint16_t>(static_cast<size_t>(max_pos_) * NKV_SWA_TP4 * V_HEAD_DIM, g.allocs);
        (void)hipEventCreateWithFlags(&g.ev_oa, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ob, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ar_oa, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ar_ob, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ma, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_mb, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ar_ma, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g.ev_ar_mb, hipEventDisableTiming);
        // Mode 2 Preemptive Layer-Sliced Prefill Save Buffers (<=512 tokens) + Batched DFlash staging (bs=64x8=512!)
        g.bulk_resid_save = g_alloc<uint16_t>(static_cast<size_t>(MAX_MODE2_SLICE_CHUNK) * H_DIM, g.allocs);
        g.bulk_pending_save = g_alloc<uint16_t>(static_cast<size_t>(MAX_MODE2_SLICE_CHUNK) * H_DIM, g.allocs);
        g.bulk_aux_save = g_alloc<uint16_t>(static_cast<size_t>(MAX_MODE2_SLICE_CHUNK) * 5 * H_DIM, g.allocs);
        g.bulk_pos_save = g_alloc<int64_t>(MAX_MODE2_SLICE_CHUNK, g.allocs);
        g.bulk_loc_save = g_alloc<int64_t>(MAX_MODE2_SLICE_CHUNK, g.allocs);
        g.batch_df_sel_idx = g_alloc<int32_t>(512, g.allocs);
        g.batch_df_next = g_alloc<int64_t>(512, g.allocs);
        g.batch_df_pos = g_alloc<int64_t>(512, g.allocs);
        g.batch_df_loc = g_alloc<int64_t>(512, g.allocs);
        g.batch_df_loc_i32 = g_alloc<int32_t>(512, g.allocs);
        (void)hipStreamSynchronize(st);
    }

    // 2. Parallel 16-thread mmap streaming of ALL 64 MXFP4 expert shards (47 layers x 256 experts -> 4 GPUs!)
    auto t_exp0 = std::chrono::steady_clock::now();
    std::unordered_map<std::string, std::vector<int>> shard_experts;
    for (int e = 0; e < NUM_EXPERTS; ++e) {
        std::string key = "model.layers.1.mlp.experts." + std::to_string(e) + ".gate_proj.weight";
        shard_experts[wmap.at(key).as_string()].push_back(e);
    }
    std::vector<std::pair<std::string, std::vector<int>>> tasks(shard_experts.begin(), shard_experts.end());
    std::atomic<size_t> next_task{0};
    constexpr int kWorkers = 16;

    std::fprintf(stderr, "[laminar] Streaming 47 MXFP4 MoE layers (256 experts x %zu mmap shards) onto 4x MI325X...\n", tasks.size());
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int wi = 0; wi < kWorkers; ++wi) {
        workers.emplace_back([&]() {
            std::vector<uint8_t> tmp_w2(H_DIM * 256);
            std::vector<uint8_t> tmp_s2(H_DIM * 16);
            while (true) {
                size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
                if (idx >= tasks.size()) break;
                const auto& [fn, experts] = tasks[idx];
                SafetensorsFile sf((root / fn).string());
                for (int lid = 1; lid < NUM_LAYERS; ++lid) {
                    int li = lid - 1;
                    for (int e : experts) {
                        std::string ep = "model.layers." + std::to_string(lid) + ".mlp.experts." + std::to_string(e) + ".";
                        const uint8_t* gw = sf.data(ep + "gate_proj.weight");
                        const uint8_t* gs = sf.data(ep + "gate_proj.weight_scale");
                        const uint8_t* uw = sf.data(ep + "up_proj.weight");
                        const uint8_t* us = sf.data(ep + "up_proj.weight_scale");
                        const uint8_t* dw = sf.data(ep + "down_proj.weight");
                        const uint8_t* ds = sf.data(ep + "down_proj.weight_scale");
                        for (int r = 0; r < 4; ++r) {
                            (void)hipSetDevice(r);
                            size_t e_off_w13 = static_cast<size_t>(e) * (2 * MOE_INTER_TP4) * 2048;
                            size_t e_off_s13 = static_cast<size_t>(e) * (2 * MOE_INTER_TP4) * 128;
                            (void)hipMemcpy(raw_w13[r][li] + e_off_w13,
                                            gw + static_cast<size_t>(r) * MOE_INTER_TP4 * 2048,
                                            static_cast<size_t>(MOE_INTER_TP4) * 2048, hipMemcpyHostToDevice);
                            (void)hipMemcpy(raw_w13[r][li] + e_off_w13 + static_cast<size_t>(MOE_INTER_TP4) * 2048,
                                            uw + static_cast<size_t>(r) * MOE_INTER_TP4 * 2048,
                                            static_cast<size_t>(MOE_INTER_TP4) * 2048, hipMemcpyHostToDevice);
                            (void)hipMemcpy(raw_s13[r][li] + e_off_s13,
                                            gs + static_cast<size_t>(r) * MOE_INTER_TP4 * 128,
                                            static_cast<size_t>(MOE_INTER_TP4) * 128, hipMemcpyHostToDevice);
                            (void)hipMemcpy(raw_s13[r][li] + e_off_s13 + static_cast<size_t>(MOE_INTER_TP4) * 128,
                                            us + static_cast<size_t>(r) * MOE_INTER_TP4 * 128,
                                            static_cast<size_t>(MOE_INTER_TP4) * 128, hipMemcpyHostToDevice);

                            for (int row = 0; row < H_DIM; ++row) {
                                std::memcpy(tmp_w2.data() + static_cast<size_t>(row) * 256,
                                            dw + static_cast<size_t>(row) * 1024 + r * 256, 256);
                                std::memcpy(tmp_s2.data() + static_cast<size_t>(row) * 16,
                                            ds + static_cast<size_t>(row) * 64 + r * 16, 16);
                            }
                            (void)hipMemcpy(raw_w2[r][li] + static_cast<size_t>(e) * H_DIM * 256,
                                            tmp_w2.data(), tmp_w2.size(), hipMemcpyHostToDevice);
                            (void)hipMemcpy(raw_s2[r][li] + static_cast<size_t>(e) * H_DIM * 16,
                                            tmp_s2.data(), tmp_s2.size(), hipMemcpyHostToDevice);
                        }
                        if (want_dp4_ep4) {
                            const int owner = e / EP4_EXPERTS_PER_RANK;
                            const int local_e = e - owner * EP4_EXPERTS_PER_RANK;
                            (void)hipSetDevice(owner);
                            size_t ep_w13_off = static_cast<size_t>(local_e) * (2 * MOE_INTER_EP4) * 2048;
                            size_t ep_s13_off = static_cast<size_t>(local_e) * (2 * MOE_INTER_EP4) * 128;
                            (void)hipMemcpy(raw_ep4_w13[owner][li] + ep_w13_off,
                                            gw, static_cast<size_t>(MOE_INTER_EP4) * 2048, hipMemcpyHostToDevice);
                            (void)hipMemcpy(raw_ep4_w13[owner][li] + ep_w13_off + static_cast<size_t>(MOE_INTER_EP4) * 2048,
                                            uw, static_cast<size_t>(MOE_INTER_EP4) * 2048, hipMemcpyHostToDevice);
                            (void)hipMemcpy(raw_ep4_s13[owner][li] + ep_s13_off,
                                            gs, static_cast<size_t>(MOE_INTER_EP4) * 128, hipMemcpyHostToDevice);
                            (void)hipMemcpy(raw_ep4_s13[owner][li] + ep_s13_off + static_cast<size_t>(MOE_INTER_EP4) * 128,
                                            us, static_cast<size_t>(MOE_INTER_EP4) * 128, hipMemcpyHostToDevice);
                            (void)hipMemcpy(raw_ep4_w2[owner][li] + static_cast<size_t>(local_e) * H_DIM * (MOE_INTER_EP4 / 2),
                                            dw, static_cast<size_t>(H_DIM) * (MOE_INTER_EP4 / 2), hipMemcpyHostToDevice);
                            (void)hipMemcpy(raw_ep4_s2[owner][li] + static_cast<size_t>(local_e) * H_DIM * (MOE_INTER_EP4 / 32),
                                            ds, static_cast<size_t>(H_DIM) * (MOE_INTER_EP4 / 32), hipMemcpyHostToDevice);
                        }
                    }
                }
            }
        });
    }
    for (auto& th : workers) th.join();
    double exp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count();

    // 3. GPU V16-pair preshuffle on all 4 GPUs + free raw staging buffers immediately
    auto t_shuf0 = std::chrono::steady_clock::now();
    size_t w13_v14_bytes = static_cast<size_t>(NUM_EXPERTS) * 2 * MOE_INTER_TP4 * (2048 + 128);
    size_t w2_v14_bytes = static_cast<size_t>(NUM_EXPERTS) * H_DIM * (256 + 16);
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        (void)hipGetLastError();
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        for (int lid = 1; lid < NUM_LAYERS; ++lid) {
            int li = lid - 1;
            auto& lw = g.layers[lid];
            lw.w13_v14 = g_alloc<uint8_t>(w13_v14_bytes, g.allocs);
            lw.w2_v14 = g_alloc<uint8_t>(w2_v14_bytes, g.allocs);
            int rc = aql_->preshuffle_moe_v16_pair(
                raw_w13[r][li], raw_s13[r][li], lw.w13_v14,
                raw_w2[r][li], raw_s2[r][li], lw.w2_v14, NUM_EXPERTS, st);
            if (rc != 0) {
                throw std::runtime_error(
                    "preshuffle_moe_v16_pair failed on gpu=" + std::to_string(r) +
                    " lid=" + std::to_string(lid) + " rc=" + std::to_string(rc) +
                    " (" + std::string(hipGetErrorString(static_cast<hipError_t>(rc))) + ")");
            }
            rc = aql_->preshuffle_moe_router(lw.router_w, lw.router_w_p, st);
            if (rc != 0) {
                throw std::runtime_error(
                    "preshuffle_moe_router failed on gpu=" + std::to_string(r) +
                    " lid=" + std::to_string(lid) + " rc=" + std::to_string(rc) +
                    " (" + std::string(hipGetErrorString(static_cast<hipError_t>(rc))) + ")");
            }
            if (want_dp4_ep4) {
                const size_t ep4_w13_bytes = static_cast<size_t>(EP4_EXPERTS_PER_RANK) * 2 * MOE_INTER_EP4 * (2048 + 128);
                const size_t ep4_w2_bytes = static_cast<size_t>(EP4_EXPERTS_PER_RANK) * H_DIM * (MOE_INTER_EP4 / 2 + MOE_INTER_EP4 / 32);
                lw.ep4_w13_v14 = g_alloc<uint8_t>(ep4_w13_bytes, g.allocs);
                lw.ep4_w2_v14 = g_alloc<uint8_t>(ep4_w2_bytes, g.allocs);
                rc = aql_->preshuffle_ep4_moe_v16_pair(
                    raw_ep4_w13[r][li], raw_ep4_s13[r][li], lw.ep4_w13_v14,
                    raw_ep4_w2[r][li], raw_ep4_s2[r][li], lw.ep4_w2_v14, EP4_EXPERTS_PER_RANK, st);
                if (rc != 0) {
                    throw std::runtime_error(
                        "preshuffle_ep4_moe_v16_pair failed on gpu=" + std::to_string(r) +
                        " lid=" + std::to_string(lid) + " rc=" + std::to_string(rc));
                }
            }
            (void)hipStreamSynchronize(st);
            (void)hipFree(raw_w13[r][li]);
            (void)hipFree(raw_s13[r][li]);
            (void)hipFree(raw_w2[r][li]);
            (void)hipFree(raw_s2[r][li]);
            if (want_dp4_ep4) {
                (void)hipFree(raw_ep4_w13[r][li]);
                (void)hipFree(raw_ep4_s13[r][li]);
                (void)hipFree(raw_ep4_w2[r][li]);
                (void)hipFree(raw_ep4_s2[r][li]);
            }
        }
    }
    (void)hipSetDevice(0);
    double shuf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_shuf0).count();
    std::fprintf(stderr, "[laminar] Streamed 47 MXFP4 layers in %.2fs + V16-pair preshuffle in %.2fs\n", exp_s, shuf_s);

    if (want_dp4_ep4) {
        init_dp4_ep4_weights_and_buffers(shard0, df_sf.get());
    }
}

void MiMoV2ModelPackage::init_dp4_ep4_weights_and_buffers(
    const SafetensorsFile& shard0,
    const SafetensorsFile* df_sf) {
    auto t0 = std::chrono::steady_clock::now();
    const int kv_cap = cfg_.kv_pool_tokens;
    const int sr = gpus_[0].shard_rows;

    // 1. Replicate & assemble full-head DP4 weights on all 4 GPUs directly from TP4 shards (xGMI P2P) + shard0/df_sf!
    //    - Full LM-Head (BF16 + FP8): assembled via 4-way xGMI P2P copy from already-loaded TP4 shards (0 disk I/O!)
    //    - Full QKV (per-row FP8): assembled via 4-way xGMI P2P copy from TP4 wq_fp8 shards, reordering
    //      rank-interleaved [Q_r, K_r, V_r] into contiguous [Q_0..3, K_0..3, V_0..3] for standard nq=64 rope_kv!
    //    - Full O-proj / Dense-L0 / DFlash weights: uploaded & FP8-quantized cleanly on GPU 0, then xGMI P2P broadcast to GPUs 1..3!
    //    - Dedicated DP4 full-head KV slabs (nkv=4 full, 8 swa, 8 dflash) + EP4 I=2048 workspaces (up to B_local=64 -> B=256!)
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        auto& g = gpus_[r];
        hipStream_t st = aql_->stream(r);

        // Replicated full LM-head [vocab_size, 4096] BF16 + FP8 via P2P from TP4 shards
        g.dp_lm_bf16 = g_alloc<uint16_t>(static_cast<size_t>(vocab_size_) * H_DIM, g.allocs);
        g.dp_lm_fp8 = g_alloc<uint8_t>(static_cast<size_t>(vocab_size_) * H_DIM, g.allocs);
        g.dp_lm_fp8_s = g_alloc<float>(vocab_size_, g.allocs);
        for (int p = 0; p < 4; ++p) {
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

        // Per-layer full QKV [Q_0..3, K_0..3, V_0..3] + SWA sink via P2P from TP4 shards (0 disk I/O!)
        for (int lid = 0; lid < NUM_LAYERS; ++lid) {
            auto& lw = g.layers[lid];
            const int nkv_tp = lw.is_swa ? NKV_SWA_TP4 : NKV_FULL_TP4;
            const int q_tp = NQ_TP4 * HEAD_DIM;      // 3072
            const int k_tp = nkv_tp * HEAD_DIM;      // 192 or 384
            const int v_tp = nkv_tp * V_HEAD_DIM;    // 128 or 256
            const int q_full = 4 * q_tp;             // 12288
            const int k_full = 4 * k_tp;             // 768 or 1536
            const int n_full = 4 * lw.n_qkv_loc;     // 13568 or 14848
            lw.n_qkv_full = n_full;
            lw.dp_wq_fp8 = g_alloc<uint8_t>(static_cast<size_t>(n_full) * H_DIM, g.allocs);
            lw.dp_wq_fp8_s = g_alloc<float>(n_full, g.allocs);
            for (int p = 0; p < 4; ++p) {
                const auto& plw = gpus_[p].layers[lid];
                // Q slice
                (void)hipMemcpyPeerAsync(
                    lw.dp_wq_fp8 + static_cast<size_t>(p * q_tp) * H_DIM, r,
                    plw.wq_fp8, p, static_cast<size_t>(q_tp) * H_DIM, st);
                (void)hipMemcpyPeerAsync(
                    lw.dp_wq_fp8_s + p * q_tp, r,
                    plw.wq_fp8_s, p, static_cast<size_t>(q_tp) * sizeof(float), st);
                // K slice
                (void)hipMemcpyPeerAsync(
                    lw.dp_wq_fp8 + static_cast<size_t>(q_full + p * k_tp) * H_DIM, r,
                    plw.wq_fp8 + static_cast<size_t>(q_tp) * H_DIM, p, static_cast<size_t>(k_tp) * H_DIM, st);
                (void)hipMemcpyPeerAsync(
                    lw.dp_wq_fp8_s + q_full + p * k_tp, r,
                    plw.wq_fp8_s + q_tp, p, static_cast<size_t>(k_tp) * sizeof(float), st);
                // V slice
                (void)hipMemcpyPeerAsync(
                    lw.dp_wq_fp8 + static_cast<size_t>(q_full + k_full + p * v_tp) * H_DIM, r,
                    plw.wq_fp8 + static_cast<size_t>(q_tp + k_tp) * H_DIM, p, static_cast<size_t>(v_tp) * H_DIM, st);
                (void)hipMemcpyPeerAsync(
                    lw.dp_wq_fp8_s + q_full + k_full + p * v_tp, r,
                    plw.wq_fp8_s + q_tp + k_tp, p, static_cast<size_t>(v_tp) * sizeof(float), st);
            }
            if (lw.is_swa) {
                lw.dp_sink = g_alloc<uint16_t>(NQ_DP4, g.allocs);
                for (int p = 0; p < 4; ++p) {
                    (void)hipMemcpyPeerAsync(
                        lw.dp_sink + p * NQ_TP4, r,
                        gpus_[p].layers[lid].sink, p, static_cast<size_t>(NQ_TP4) * sizeof(uint16_t), st);
                }
            }
            lw.dp_wo_fp8 = g_alloc<uint8_t>(static_cast<size_t>(H_DIM) * 8192, g.allocs);
            lw.dp_wo_fp8_s = g_alloc<float>(H_DIM, g.allocs);
            if (lw.is_dense) {
                lw.dp_gu_fp8 = g_alloc<uint8_t>(static_cast<size_t>(32768) * H_DIM, g.allocs);
                lw.dp_gu_fp8_s = g_alloc<float>(32768, g.allocs);
                lw.dp_dn_fp8 = g_alloc<uint8_t>(static_cast<size_t>(H_DIM) * 16384, g.allocs);
                lw.dp_dn_fp8_s = g_alloc<float>(H_DIM, g.allocs);
            }
        }

        // DP4 full-head KV slabs (nkv=4 full, 8 swa, 8 dflash)
        for (int i = 0; i < 9; ++i) {
            g.dp_k_full[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_FULL_DP4 * HEAD_DIM, g.allocs, true);
            g.dp_v_full[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_FULL_DP4 * V_HEAD_DIM, g.allocs, true);
        }
        for (int i = 0; i < 39; ++i) {
            g.dp_k_swa[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_SWA_DP4 * HEAD_DIM, g.allocs, true);
            g.dp_v_swa[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * NKV_SWA_DP4 * V_HEAD_DIM, g.allocs, true);
        }
        if (has_dflash_) {
            for (int i = 0; i < 5; ++i) {
                g.dp_df_k[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * 8 * 128, g.allocs, true);
                g.dp_df_v[i] = g_alloc<uint16_t>(static_cast<size_t>(kv_cap) * 8 * 128, g.allocs, true);
            }
            g.dp_df_fc_bf16 = g_alloc<uint16_t>(static_cast<size_t>(H_DIM) * 20480, g.allocs);
            g.dp_df_flat_kv_fp8 = g_alloc<uint8_t>(static_cast<size_t>(10240) * H_DIM, g.allocs);
            g.dp_df_flat_kv_fp8_s = g_alloc<float>(10240, g.allocs);
            for (int di = 0; di < 5; ++di) {
                auto& dl = g.df_layers[di];
                dl.dp_qkv_fp8 = g_alloc<uint8_t>(static_cast<size_t>(10240) * H_DIM, g.allocs);
                dl.dp_qkv_fp8_s = g_alloc<float>(10240, g.allocs);
                dl.dp_o_fp8 = g_alloc<uint8_t>(static_cast<size_t>(H_DIM) * 8192, g.allocs);
                dl.dp_o_fp8_s = g_alloc<float>(H_DIM, g.allocs);
                dl.dp_sink = g_alloc<uint16_t>(NQ_DP4, g.allocs);
                dl.dp_gu_fp8 = g_alloc<uint8_t>(static_cast<size_t>(32768) * H_DIM, g.allocs);
                dl.dp_gu_fp8_s = g_alloc<float>(32768, g.allocs);
                dl.dp_dn_fp8 = g_alloc<uint8_t>(static_cast<size_t>(H_DIM) * 16384, g.allocs);
                dl.dp_dn_fp8_s = g_alloc<float>(H_DIM, g.allocs);
                for (int p = 0; p < 4; ++p) {
                    (void)hipMemcpyPeerAsync(
                        dl.dp_sink + p * 16, r,
                        gpus_[p].df_layers[di].sink, p, 16 * sizeof(uint16_t), st);
                }
            }
        }

        // DP4+EP4 activation & EP4 MoE buffers (sized for B_local=64 -> M_local=512 -> M_global=2048!)
        g.dp_qkv = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * 14848, g.allocs);
        g.dp_q = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * NQ_DP4 * HEAD_DIM, g.allocs);
        g.dp_attn_out = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * NQ_DP4 * V_HEAD_DIM, g.allocs);
        g.dp_o_out = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * H_DIM, g.allocs);
        g.dp_dense_gu = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * 32768, g.allocs);
        g.dp_dense_act = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * 16384, g.allocs);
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

        constexpr int EP4_MAX_GLOB_M = 4 * DP4_MAX_LOCAL_M;  // 2048
        g.ep4_x_in = g_alloc<uint16_t>(static_cast<size_t>(EP4_MAX_GLOB_M) * H_DIM, g.allocs);
        g.ep4_ids = g_alloc<int32_t>(static_cast<size_t>(EP4_MAX_GLOB_M) * TOPK, g.allocs);
        g.ep4_tw = g_alloc<float>(static_cast<size_t>(EP4_MAX_GLOB_M) * TOPK, g.allocs);
        g.ep4_y_out = g_alloc<uint16_t>(static_cast<size_t>(EP4_MAX_GLOB_M) * H_DIM, g.allocs);
        g.ep4_local_out = g_alloc<uint16_t>(static_cast<size_t>(DP4_MAX_LOCAL_M) * H_DIM, g.allocs);
        g.ep4_inter_q = g_alloc<uint32_t>(static_cast<size_t>(EP4_MAX_GLOB_M) * TOPK * (MOE_INTER_EP4 / 4), g.allocs);
        g.ep4_inter_s = g_alloc<float>(static_cast<size_t>(EP4_MAX_GLOB_M) * TOPK * (MOE_INTER_EP4 / 32), g.allocs);
        g.ep4_down = g_alloc<uint16_t>(static_cast<size_t>(1024) * TOPK * H_DIM, g.allocs);
    }

    // 2. Quantize full-width O-proj (all 48L), Dense-L0 (gate/up/down), and 5L DFlash weights ONCE on GPU 0,
    //    then broadcast over high-BW xGMI P2P to GPUs 1..3 (zero redundant PCIe H2D or quantization!)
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
        // Full o_proj [4096, 8192] BF16 -> per-row FP8 on GPU 0 -> broadcast to GPUs 1..3
        (void)hipMemcpyAsync(tmp_bf16, shard0.data(lp + "self_attn.o_proj.weight"),
                             static_cast<size_t>(H_DIM) * 8192 * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
        gpu::quant_per_token_fp8_fnuz(tmp_bf16, lw0.dp_wo_fp8, lw0.dp_wo_fp8_s, H_DIM, 8192, st0);
        for (int r = 1; r < 4; ++r) {
            (void)hipMemcpyPeerAsync(gpus_[r].layers[lid].dp_wo_fp8, r, lw0.dp_wo_fp8, 0,
                                     static_cast<size_t>(H_DIM) * 8192, st0);
            (void)hipMemcpyPeerAsync(gpus_[r].layers[lid].dp_wo_fp8_s, r, lw0.dp_wo_fp8_s, 0,
                                     static_cast<size_t>(H_DIM) * sizeof(float), st0);
        }
        if (lw0.is_dense) {
            // Dense L0 gate_up: concat [gate 16384, up 16384] -> [32768, 4096] per-row FP8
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

            // Dense L0 down_proj [4096, 16384] per-row FP8
            (void)hipMemcpyAsync(tmp_u8, shard0.data(lp + "mlp.down_proj.weight"),
                                 static_cast<size_t>(H_DIM) * 16384, hipMemcpyHostToDevice, st0);
            (void)hipMemcpyAsync(tmp_s, shard0.data(lp + "mlp.down_proj.weight_scale_inv"),
                                 static_cast<size_t>(32) * 128 * sizeof(float), hipMemcpyHostToDevice, st0);
            gpu::convert_e4m3fn_to_fnuz(tmp_u8, tmp_fnuz, static_cast<size_t>(H_DIM) * 16384, st0);
            gpu::scale_f32(tmp_s, tmp_s, 2.0f, static_cast<size_t>(32) * 128, st0);
            gpu::requant_fp8_blk128_to_per_row(tmp_fnuz, tmp_s, lw0.dp_dn_fp8, lw0.dp_dn_fp8_s, H_DIM, 16384, st0);

            for (int r = 1; r < 4; ++r) {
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
        // Full fc.weight [4096, 20480] BF16 -> GPU 0 -> broadcast to GPUs 1..3
        (void)hipMemcpyAsync(gpus_[0].dp_df_fc_bf16, df_sf->data("fc.weight"),
                             static_cast<size_t>(H_DIM) * 20480 * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
        for (int r = 1; r < 4; ++r) {
            (void)hipMemcpyPeerAsync(gpus_[r].dp_df_fc_bf16, r, gpus_[0].dp_df_fc_bf16, 0,
                                     static_cast<size_t>(H_DIM) * 20480 * sizeof(uint16_t), st0);
        }

        // Full 5L DFlash flat_kv [5 x (K=1024, V=1024), 4096] + per-layer QKV/O/GU/DN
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

            // QKV [10240, 4096] with V pre-scaled by DFLASH_V_SCALE
            (void)hipMemcpyAsync(tmp_bf16, qw, static_cast<size_t>(8192) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            (void)hipMemcpyAsync(tmp_bf16 + static_cast<size_t>(8192) * H_DIM, kw,
                                 static_cast<size_t>(1024) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            (void)hipMemcpyAsync(tmp_bf16 + static_cast<size_t>(9216) * H_DIM, vw,
                                 static_cast<size_t>(1024) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            gpu::scale_bf16_inplace(tmp_bf16 + static_cast<size_t>(9216) * H_DIM, DFLASH_V_SCALE,
                                    static_cast<size_t>(1024) * H_DIM, st0);
            gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl0.dp_qkv_fp8, dl0.dp_qkv_fp8_s, 10240, H_DIM, st0);

            // O-proj [4096, 8192]
            (void)hipMemcpyAsync(tmp_bf16, df_sf->data(dp + "self_attn.o_proj.weight"),
                                 static_cast<size_t>(H_DIM) * 8192 * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl0.dp_o_fp8, dl0.dp_o_fp8_s, H_DIM, 8192, st0);

            // MLP gate_up [32768, 4096]
            (void)hipMemcpyAsync(tmp_bf16, df_sf->data(dp + "mlp.gate_proj.weight"),
                                 static_cast<size_t>(16384) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            (void)hipMemcpyAsync(tmp_bf16 + static_cast<size_t>(16384) * H_DIM, df_sf->data(dp + "mlp.up_proj.weight"),
                                 static_cast<size_t>(16384) * H_DIM * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl0.dp_gu_fp8, dl0.dp_gu_fp8_s, 32768, H_DIM, st0);

            // MLP down [4096, 16384]
            (void)hipMemcpyAsync(tmp_bf16, df_sf->data(dp + "mlp.down_proj.weight"),
                                 static_cast<size_t>(H_DIM) * 16384 * sizeof(uint16_t), hipMemcpyHostToDevice, st0);
            gpu::quant_per_token_fp8_fnuz(tmp_bf16, dl0.dp_dn_fp8, dl0.dp_dn_fp8_s, H_DIM, 16384, st0);

            for (int r = 1; r < 4; ++r) {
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
        for (int r = 1; r < 4; ++r) {
            (void)hipMemcpyPeerAsync(gpus_[r].dp_df_flat_kv_fp8, r, gpus_[0].dp_df_flat_kv_fp8, 0,
                                     static_cast<size_t>(10240) * H_DIM, st0);
            (void)hipMemcpyPeerAsync(gpus_[r].dp_df_flat_kv_fp8_s, r, gpus_[0].dp_df_flat_kv_fp8_s, 0,
                                     static_cast<size_t>(10240) * sizeof(float), st0);
        }
    }

    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(aql_->stream(r));
    }
    (void)hipSetDevice(0);
    (void)hipFree(tmp_bf16);
    (void)hipFree(tmp_u8);
    (void)hipFree(tmp_fnuz);
    (void)hipFree(tmp_s);

    dp4_ep4_ready_ = true;
    dp4_ep4_init_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[laminar] Dual-Topology DP4+EP4 throughput plane ready in %.2fs (min_bs=%d, max_bs=256, AID-XCC=%s)\n",
                 dp4_ep4_init_s_, cfg_.dp4_ep4_min_bs, aql_->ep4_aid_routing_valid() ? "on" : "uniform");
}

void MiMoV2ModelPackage::ensure_kv_on_dp4(const std::vector<GenerationRequest*>& reqs) {
    if (!dp4_ep4_ready_) return;
    std::array<std::vector<int32_t>, 4> slots_by_rank;
    int synced_reqs = 0;
    for (auto* req : reqs) {
        int r = req->dp_rank;
        if (r < 0 || r >= 4) continue;
        const int need_len = req->total_len() - 1;
        if (req->dp4_kv_valid_len < need_len && req->tp4_kv_valid_len >= need_len) {
            int beg = std::max(0, req->dp4_kv_valid_len);
            for (int p = beg; p < need_len; ++p) {
                slots_by_rank[r].push_back(req->kv_slot_ids[p]);
            }
            req->dp4_kv_valid_len = need_len;
            ++synced_reqs;
        }
    }
    if (synced_reqs == 0) return;
    kv_hotswitch_tp4_to_dp4_ += synced_reqs;
    for (int r = 0; r < 4; ++r) {
        const auto& sl = slots_by_rank[r];
        if (sl.empty()) continue;
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        const int tot = static_cast<int>(sl.size());
        for (int off = 0; off < tot; off += max_pos_) {
            const int cnt = std::min(max_pos_, tot - off);
            (void)hipMemcpyAsync(g.dp_sync_slots, sl.data() + off, cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
            for (int i = 0; i < 9; ++i) {
                const uint16_t* kp[4] = {gpus_[0].k_full[i], gpus_[1].k_full[i], gpus_[2].k_full[i], gpus_[3].k_full[i]};
                const uint16_t* vp[4] = {gpus_[0].v_full[i], gpus_[1].v_full[i], gpus_[2].v_full[i], gpus_[3].v_full[i]};
                gpu::gather_kv_tp4_to_dp4_bf16(kp, g.dp_k_full[i], g.dp_sync_slots, cnt, NKV_FULL_TP4, HEAD_DIM, st);
                gpu::gather_kv_tp4_to_dp4_bf16(vp, g.dp_v_full[i], g.dp_sync_slots, cnt, NKV_FULL_TP4, V_HEAD_DIM, st);
            }
            for (int i = 0; i < 39; ++i) {
                const uint16_t* kp[4] = {gpus_[0].k_swa[i], gpus_[1].k_swa[i], gpus_[2].k_swa[i], gpus_[3].k_swa[i]};
                const uint16_t* vp[4] = {gpus_[0].v_swa[i], gpus_[1].v_swa[i], gpus_[2].v_swa[i], gpus_[3].v_swa[i]};
                gpu::gather_kv_tp4_to_dp4_bf16(kp, g.dp_k_swa[i], g.dp_sync_slots, cnt, NKV_SWA_TP4, HEAD_DIM, st);
                gpu::gather_kv_tp4_to_dp4_bf16(vp, g.dp_v_swa[i], g.dp_sync_slots, cnt, NKV_SWA_TP4, V_HEAD_DIM, st);
            }
            if (has_dflash_) {
                for (int i = 0; i < 5; ++i) {
                    const uint16_t* kp[4] = {gpus_[0].df_k[i], gpus_[1].df_k[i], gpus_[2].df_k[i], gpus_[3].df_k[i]};
                    const uint16_t* vp[4] = {gpus_[0].df_v[i], gpus_[1].df_v[i], gpus_[2].df_v[i], gpus_[3].df_v[i]};
                    gpu::gather_kv_tp4_to_dp4_bf16(kp, g.dp_df_k[i], g.dp_sync_slots, cnt, 2, 128, st);
                    gpu::gather_kv_tp4_to_dp4_bf16(vp, g.dp_df_v[i], g.dp_sync_slots, cnt, 2, 128, st);
                }
            }
        }
    }
}

void MiMoV2ModelPackage::ensure_kv_on_tp4_batch(const std::vector<GenerationRequest*>& reqs) {
    if (!dp4_ep4_ready_) return;
    std::array<std::vector<int32_t>, 4> owner_slots;
    int synced_reqs = 0;
    for (auto* req : reqs) {
        int owner = req->dp_rank;
        if (owner < 0 || owner >= 4) continue;
        const int need_len = std::min(req->dp4_kv_valid_len, static_cast<int>(req->kv_slot_ids.size()));
        if (req->tp4_kv_valid_len < need_len) {
            int beg = std::max(0, req->tp4_kv_valid_len);
            for (int p = beg; p < need_len; ++p) {
                owner_slots[owner].push_back(req->kv_slot_ids[p]);
            }
            req->tp4_kv_valid_len = need_len;
            ++synced_reqs;
        }
    }
    if (synced_reqs == 0) return;
    kv_hotswitch_dp4_to_tp4_ += synced_reqs;
    for (int owner = 0; owner < 4; ++owner) {
        const auto& sl = owner_slots[owner];
        if (sl.empty()) continue;
        const int tot = static_cast<int>(sl.size());
        for (int off = 0; off < tot; off += max_pos_) {
            const int cnt = std::min(max_pos_, tot - off);
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& go = gpus_[owner];
                (void)hipMemcpyAsync(g.dp_sync_slots, sl.data() + off, cnt * sizeof(int32_t), hipMemcpyHostToDevice, st);
                for (int i = 0; i < 9; ++i) {
                    gpu::scatter_kv_dp4_to_tp4_bf16(go.dp_k_full[i], g.k_full[i], g.dp_sync_slots, cnt, r, NKV_FULL_TP4, HEAD_DIM, st);
                    gpu::scatter_kv_dp4_to_tp4_bf16(go.dp_v_full[i], g.v_full[i], g.dp_sync_slots, cnt, r, NKV_FULL_TP4, V_HEAD_DIM, st);
                }
                for (int i = 0; i < 39; ++i) {
                    gpu::scatter_kv_dp4_to_tp4_bf16(go.dp_k_swa[i], g.k_swa[i], g.dp_sync_slots, cnt, r, NKV_SWA_TP4, HEAD_DIM, st);
                    gpu::scatter_kv_dp4_to_tp4_bf16(go.dp_v_swa[i], g.v_swa[i], g.dp_sync_slots, cnt, r, NKV_SWA_TP4, V_HEAD_DIM, st);
                }
                if (has_dflash_) {
                    for (int i = 0; i < 5; ++i) {
                        gpu::scatter_kv_dp4_to_tp4_bf16(go.dp_df_k[i], g.df_k[i], g.dp_sync_slots, cnt, r, 2, 128, st);
                        gpu::scatter_kv_dp4_to_tp4_bf16(go.dp_df_v[i], g.df_v[i], g.dp_sync_slots, cnt, r, 2, 128, st);
                    }
                }
            }
        }
    }
}

void MiMoV2ModelPackage::ensure_kv_on_tp4(GenerationRequest& req) {
    std::vector<GenerationRequest*> one = {&req};
    ensure_kv_on_tp4_batch(one);
}

void MiMoV2ModelPackage::on_request_finished(GenerationRequest& req) {
    if (dp4_ep4_ready_ && req.dp_rank >= 0 && req.tp4_kv_valid_len < req.dp4_kv_valid_len) {
        ensure_kv_on_tp4(req);
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
    }
}
void MiMoV2ModelPackage::build_express_aql_program() {
    aql_->reset_programs();
    for (int r = 0; r < 4; ++r) {
        auto& g = gpus_[r];
        auto add = [&](int kid, const auto& arg, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                       uint16_t wg = 256, int cov5 = 0, bool bar = true) {
            aql_->add_op(r, kid, &arg, static_cast<int>(sizeof(arg)), gx, gy, gz, wg, false, cov5, bar,
                         rt::HSA_FENCE_NONE, rt::HSA_FENCE_AGENT);
        };

        // 0) Embed gather [8, 4096]
        rt::EmbedGatherArgs eg{g.cand_tokens, g.embed_w, g.resid_a, 8, H_DIM};
        add(rt::K_GLUE_EMBED_GATHER, eg, 8, 1, 1, 256, 32);

        // 1) Layer 0 (Full Attn + Dense MLP)
        const auto& l0 = g.layers[0];
        rt::MoearQkvParams mq0{};
        for (int p = 0; p < 4; ++p) mq0.ipc[p] = mq_ipc_ptrs_[p];
        mq0.resid = g.resid_a; mq0.gamma = l0.in_norm; mq0.res_out = g.resid_b;
        mq0.q_act = g.mq_q_act; mq0.s_act = g.mq_s_act; mq0.ss_buf = g.mq_ss_buf; mq0.ch_ready = g.mq_ch_ready;
        mq0.wq_pack = l0.wq_p; mq0.sq = l0.sq; mq0.positions = g.positions; mq0.cos_sin_cache = g.cs_full;
        mq0.locations = g.locations; mq0.q_out = g.q_buf; mq0.k_cache = g.k_full[0]; mq0.v_cache = g.v_full[0];
        mq0.ctl = g.mq_ctl; mq0.k_stride0 = NKV_FULL_TP4 * HEAD_DIM; mq0.v_stride0 = NKV_FULL_TP4 * V_HEAD_DIM;
        mq0.rank = r; mq0.tp = 4; mq0.M = 8; mq0.num_q_heads = 16; mq0.num_kv_heads = 1;
        mq0.skip_ar = 1; mq0.cos_sin_bf16 = 1; mq0.eps = EPS; mq0.v_scale = v_scale_;
        add(rt::K_MOEAR_QKV_FAST16_SKIPAR, mq0, 32 + 16 * 6 + 10, 1, 1, 1024, 304);

        rt::VerifyAttnParams va0{};
        va0.q = g.q_buf; va0.k_cache = g.k_full[0]; va0.v_cache = g.v_full[0];
        va0.qo_indptr = g.qo_indptr; va0.kv_indptr = g.kv_indptr; va0.kv_indices = g.kv_indices;
        va0.cache_loc = g.locations_i32; va0.out = g.attn_out; va0.part_o = g.va_part_o; va0.part_ml = g.va_part_ml;
        va0.k_stride0 = NKV_FULL_TP4 * HEAD_DIM; va0.v_stride0 = NKV_FULL_TP4 * V_HEAD_DIM;
        va0.bs = 1; va0.max_q_len = 8; va0.nq = 16; va0.nkv = 1; va0.sliding_window = -1; va0.num_splits = 152;
        va0.append_extend_kv = 1; va0.d_qk = 192; va0.is_causal = 1; va0.sm_scale = SM_SCALE_TARGET;
        va0.k_scale_val = 1.0f; va0.v_scale_val = 1.0f; va0.done_cnt = g.va_done_cnt;
        add(rt::K_VERIFY_ATTN_FULL_BS1_1L, va0, 152 * 4, 1, 1, 256);

        rt::XgpuOParams xo0{};
        for (int p = 0; p < 4; ++p) xo0.ipc[p] = xo_ipc_ptrs_[p];
        xo0.attn_out = g.attn_out; xo0.w_pack = l0.wo_p; xo0.w_scale = l0.wo_s;
        xo0.resid = g.resid_b; xo0.gamma = l0.post_norm; xo0.res_out = g.resid_a; xo0.norm_out = g.norm_buf;
        xo0.ss_buf = g.xo_ss_buf; xo0.ss_tag = g.xo_ss_tag; xo0.ctl = g.xo_ctl;
        xo0.rank = r; xo0.tp = 4; xo0.M = 8; xo0.eps = EPS;
        add(rt::K_XGPU_O_FAST16_W8A16, xo0, 256 + 8, 1, 1, 512);

        rt::DenseMlpParams dm0{g.norm_buf, l0.w13_p, l0.s13, l0.w2_p, l0.s2,
                               g.dm_xq, g.dm_xs, g.dm_inter, g.dm_aq, g.dm_as, g.dense_out, 8};
        add(rt::K_DENSE_GU_SILU, dm0, 256, 1, 1, 512, 96);
        add(rt::K_DENSE_DOWN, dm0, 256, 1, 1, 512, 96);

        // 2) Layers 1..47 (39 SWA-128 + 8 Full-Attn, all 47 MXFP4 MoE via persistent_layer_m8!)
        for (int lid = 1; lid < NUM_LAYERS; ++lid) {
            const auto& lw = g.layers[lid];
            const bool prev_dense = (lid == 1);
            const void* xp = prev_dense ? static_cast<const void*>(g.dense_out) : static_cast<const void*>(g.moe_down_buf);
            const void* mi = prev_dense ? nullptr : static_cast<const void*>(g.moe_ids);

            if (lw.is_swa) {
                int si = swa_layer_map_[lid];
                rt::MoearQkvParams mq{};
                for (int p = 0; p < 4; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
                mq.x_partial = xp; mq.moe_ids = mi; mq.resid = g.resid_a; mq.gamma = lw.in_norm; mq.res_out = g.resid_b;
                mq.q_act = g.mq_q_act; mq.s_act = g.mq_s_act; mq.ss_buf = g.mq_ss_buf; mq.ch_ready = g.mq_ch_ready;
                mq.wq_pack = lw.wq_p; mq.sq = lw.sq; mq.positions = g.positions; mq.cos_sin_cache = g.cs_swa;
                mq.locations = g.locations; mq.q_out = g.q_buf; mq.k_cache = g.k_swa[si]; mq.v_cache = g.v_swa[si];
                mq.ctl = g.mq_ctl; mq.k_stride0 = NKV_SWA_TP4 * HEAD_DIM; mq.v_stride0 = NKV_SWA_TP4 * V_HEAD_DIM;
                mq.rank = r; mq.tp = 4; mq.M = 8; mq.num_q_heads = 16; mq.num_kv_heads = 2;
                mq.skip_ar = 0; mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
                mq.swa_out = g.attn_out; mq.swa_qo_indptr = g.qo_indptr; mq.swa_kv_indptr = g.win_kv_indptr;
                mq.swa_kv_indices = g.win_kv_indices; mq.swa_sinks = lw.sink;
                mq.swa_bs = 1; mq.swa_max_q_len = 8; mq.swa_window = 128; mq.swa_sink_bf16 = 1;
                mq.swa_append_extend_kv = 1; mq.swa_sm_scale = SM_SCALE_TARGET; mq.swa_mode = 1;
                add(prev_dense ? rt::K_MOEAR_QKV_SWA_AR_NOID : rt::K_MOEAR_QKV_SWA_AR_IDS,
                    mq, 32 + 16 * 6 + 2 * 10 + 16 * 8, 1, 1, 1024, 304);
            } else {
                int fi = full_layer_map_[lid];
                rt::MoearQkvParams mq{};
                for (int p = 0; p < 4; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
                mq.x_partial = xp; mq.moe_ids = mi; mq.resid = g.resid_a; mq.gamma = lw.in_norm; mq.res_out = g.resid_b;
                mq.q_act = g.mq_q_act; mq.s_act = g.mq_s_act; mq.ss_buf = g.mq_ss_buf; mq.ch_ready = g.mq_ch_ready;
                mq.wq_pack = lw.wq_p; mq.sq = lw.sq; mq.positions = g.positions; mq.cos_sin_cache = g.cs_full;
                mq.locations = g.locations; mq.q_out = g.q_buf; mq.k_cache = g.k_full[fi]; mq.v_cache = g.v_full[fi];
                mq.ctl = g.mq_ctl; mq.k_stride0 = NKV_FULL_TP4 * HEAD_DIM; mq.v_stride0 = NKV_FULL_TP4 * V_HEAD_DIM;
                mq.rank = r; mq.tp = 4; mq.M = 8; mq.num_q_heads = 16; mq.num_kv_heads = 1;
                mq.skip_ar = 0; mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
                add(rt::K_MOEAR_QKV_FAST16_AR_IDS, mq, 32 + 16 * 6 + 10, 1, 1, 1024, 304);

                rt::VerifyAttnParams va{};
                va.q = g.q_buf; va.k_cache = g.k_full[fi]; va.v_cache = g.v_full[fi];
                va.qo_indptr = g.qo_indptr; va.kv_indptr = g.kv_indptr; va.kv_indices = g.kv_indices;
                va.cache_loc = g.locations_i32; va.out = g.attn_out; va.part_o = g.va_part_o; va.part_ml = g.va_part_ml;
                va.k_stride0 = NKV_FULL_TP4 * HEAD_DIM; va.v_stride0 = NKV_FULL_TP4 * V_HEAD_DIM;
                va.bs = 1; va.max_q_len = 8; va.nq = 16; va.nkv = 1; va.sliding_window = -1; va.num_splits = 152;
                va.append_extend_kv = 1; va.d_qk = 192; va.is_causal = 1; va.sm_scale = SM_SCALE_TARGET;
                va.k_scale_val = 1.0f; va.v_scale_val = 1.0f; va.done_cnt = g.va_done_cnt;
                add(rt::K_VERIFY_ATTN_FULL_BS1_1L, va, 152 * 4, 1, 1, 256);
            }

            if (int slot = aux_slot_for_layer(lid - 1); slot >= 0) {
                rt::AuxCaptureArgs ac{g.resid_b, g.aux_cat, slot, 8};
                add(rt::K_GLUE_AUX_CAPTURE, ac, 8, 1, 1, 256, 24, false);
            }

            rt::PersistentLayerArgs pla{};
            for (int p = 0; p < 4; ++p) pla.p.ipc[p] = xo_ipc_ptrs_[p];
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
            pla.p.rank = r; pla.p.tp = 4; pla.p.M = 8; pla.p.eps = EPS; pla.p.router_packed = 1;
            pla.total_wgs = 608;
            add(rt::K_PERSISTENT_LAYER_M8, pla, 608, 1, 1, 512);
        }

        // Final L47 topk_reduce + 4-GPU AID-localized TP4 AR + aux slot 4 capture
        rt::TopkReduceArgs tr47{g.moe_down_buf, g.moe_ids, g.dense_out, 8};
        add(rt::K_TP4_V17_TOPK_VEC, tr47, 2, 8, 1, 256);

        rt::Ep4Params ar47{};
        ar47.rank = r; ar47.M_local = 8; ar47.epoch = 0; ar47.routing_mode = 0;
        std::memcpy(ar47.xcc_peer_map, aql_->xcc_peer_map(r), sizeof(ar47.xcc_peer_map));
        ar47.ep_y_in = g.dense_out; ar47.y_local_out = g.norm_buf;
        std::memcpy(ar47.ipc, aql_->ep4_ipcs(), sizeof(ar47.ipc));
        add(rt::K_XGMI_TP4_AR_BF16, ar47, 64, 1, 1, 256, 464);

        // 3) Exact 72us BF16 MFMA Target Verify LM-Head (also updates g.resid_a += g.norm_buf for exact aux slot 4!)
        rt::AddRmsNormArgs fn_arg{g.norm_buf, g.resid_a, g.final_norm, g.tv_hidden, 8, EPS};
        add(rt::K_GLUE_ADD_RMSNORM, fn_arg, 8, 1, 1, 256, 40);

        rt::AuxCaptureArgs ac4{g.resid_a, g.aux_cat, 4, 8};
        add(rt::K_GLUE_AUX_CAPTURE, ac4, 8, 1, 1, 256, 24, false);

        rt::DraftHeadParams vhp{};
        for (int p = 0; p < 4; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
        vhp.hidden = g.tv_hidden; vhp.select_index = nullptr;
        vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
        vhp.part = g.vdh_part; vhp.topk_index = g.tv_pred_ids; vhp.ctl = g.vdh_ctl;
        vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
        vhp.rank = r; vhp.tp = 4; vhp.bs = 8; vhp.topk = 1;
        add(rt::K_DRAFT_HEAD_BF16_M8, vhp, 1216, 1, 1, 256);
        // 4) Autonomous GPU greedy chain walk + step advance (zero CPU sync!)
        rt::VerifyAdvanceArgs va_adv{
            g.cand_tokens, g.tv_pred_ids, g.prefix_lens, g.new_seq_lens,
            g.accept_lens, g.bonus_tokens, g.draft_ids, g.out_hist, g.acc_hist, g.step_cnt,
            g.req_to_token, g.df_ctx_pos, g.df_ctx_loc, max_pos_, 8};
        add(rt::K_GLUE_VERIFY_ADVANCE, va_adv, 1, 1, 1, 64);

        // 5) 5-Layer DFlash Speculative Draft (100% GPU-resident!)
        if (has_dflash_) {
            int pre_flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 6) | (1 << 8);
            rt::DflashPreDraftParams prep{};
            prep.bonus_tokens = g.bonus_tokens; prep.prefix_lens = g.prefix_lens;
            prep.req_pool_indices = g.req_pool_idx; prep.req_to_token = g.req_to_token;
            prep.embed_weight = g.embed_w; prep.block_ids_out = g.block_ids;
            prep.positions_out = g.df_pos; prep.cache_loc_out = g.df_loc;
            prep.g_out_cache_loc = g.df_loc_i32; prep.g_input_embeds = g.df_emb;
            prep.qo_indptr = g.qo_indptr; prep.kv_indptr = g.df_kv_indptr; prep.kv_indices = g.df_kv_indices;
            prep.req_to_token_stride = max_pos_; prep.req_to_token_width = max_pos_;
            prep.mask_token_id = MASK_TOKEN_ID; prep.bs = 1; prep.block_size = 8; prep.hidden_size = H_DIM;
            prep.full_wgs_per_req = 1; prep.flags = pre_flags;
            add(rt::K_DFLASH_PRE_SETUP, prep, 1 + 8 + 1, 1, 1, 256);

            rt::XgpuOParams fcp{};
            for (int p = 0; p < 4; ++p) fcp.ipc[p] = xo_ipc_ptrs_[p];
            fcp.attn_out = g.aux_cat; fcp.w_pack = g.df_fc_p; fcp.gamma = g.df_hnorm;
            fcp.norm_out = g.df_ctx_h; fcp.ss_buf = g.xo_ss_buf; fcp.ss_tag = g.xo_ss_tag; fcp.ctl = g.xo_ctl;
            fcp.rank = r; fcp.tp = 4; fcp.M = 8; fcp.eps = EPS;
            add(rt::K_XGPU_O_FC5120, fcp, 272, 1, 1, 256);

            rt::DraftLinearK4096Args lka{g.df_ctx_h, g.df_flat_kv_p, g.df_flat_kv, 8, 2560};
            add(rt::K_DRAFT_LINEAR_K4096, lka, 2560 / 16, 1, 1, 512);

            rt::DraftCtxKvArgs dck{};
            dck.flat_kv = g.df_flat_kv;
            for (int i = 0; i < 5; ++i) {
                dck.k_norm_w[i] = g.df_layers[i].k_norm;
                dck.k_caches[i] = g.df_k[i];
                dck.v_caches[i] = g.df_v[i];
            }
            dck.cos_sin_cache = g.cs_swa; dck.positions = g.df_ctx_pos; dck.kv_loc = g.df_ctx_loc;
            dck.k_stride_tok = 2 * 128; dck.v_stride_tok = 2 * 128;
            dck.M = 8; dck.nkv = 2; dck.rotary_dim = 64; dck.eps = EPS; dck.v_scale = DFLASH_V_SCALE; dck.bf16_table = 1;
            add(rt::K_GLUE_DRAFT_CTX_KV, dck, 8 * 5 * 2, 1, 1, 128);

            rt::DraftNormArgs dn0{g.df_emb, g.df_layers[0].in_norm, g.df_h, 8, EPS};
            add(rt::K_GLUE_RMSNORM, dn0, 8, 1, 1, 256, 32);

            uint16_t* df_res_cur = g.df_emb;
            uint16_t* df_res_alt = g.df_res;
            for (int di = 0; di < 5; ++di) {
                const auto& dl = g.df_layers[di];
                rt::DraftQkvArgs dqkv{};
                dqkv.x = g.df_h; dqkv.w_pack = dl.qkv_p; dqkv.q_weight = dl.q_norm; dqkv.k_weight = dl.k_norm;
                dqkv.cos_sin_cache = g.cs_swa; dqkv.positions = g.df_pos; dqkv.kv_loc = g.df_loc;
                dqkv.q_out = g.df_q; dqkv.k_cache = g.df_k[di]; dqkv.v_cache = g.df_v[di];
                dqkv.head_buf = g.xo_qkv_head_buf; dqkv.cnt = g.xo_qkv_cnt;
                dqkv.M = 8; dqkv.NHQ = 16; dqkv.NHK = 2; dqkv.rotary_dim = 64; dqkv.eps = EPS;
                dqkv.q_stride_tok = 16 * 128; dqkv.q_stride_head = 128;
                dqkv.k_stride_tok = 2 * 128; dqkv.k_stride_head = 128;
                dqkv.v_stride_tok = 2 * 128; dqkv.v_stride_head = 128;
                dqkv.bf16_table = 1; dqkv.pos_i64 = 1; dqkv.loc_i64 = 1;
                add(rt::K_DRAFT_QKV_ROPE_KV, dqkv, (16 + 4) * 8, 1, 1, 512);

                rt::VerifyAttnParams dva{};
                dva.q = g.df_q; dva.k_cache = g.df_k[di]; dva.v_cache = g.df_v[di];
                dva.qo_indptr = g.qo_indptr; dva.kv_indptr = g.df_kv_indptr; dva.kv_indices = g.df_kv_indices;
                dva.cache_loc = g.df_loc_i32; dva.sinks = dl.sink; dva.out = g.df_attn;
                dva.part_o = g.va_part_o; dva.part_ml = g.va_part_ml;
                dva.k_stride0 = 2 * 128; dva.v_stride0 = 2 * 128;
                dva.bs = 1; dva.max_q_len = 8; dva.nq = 16; dva.nkv = 2; dva.sliding_window = -1; dva.num_splits = 33;
                dva.sink_bf16 = 1; dva.append_extend_kv = 1; dva.d_qk = 128; dva.is_causal = 0;
                dva.sm_scale = SM_SCALE_DFLASH; dva.k_scale_val = 1.0f; dva.v_scale_val = 1.0f; dva.done_cnt = g.va_done_cnt;
                add(rt::K_VERIFY_ATTN_DFLASH_1L, dva, 33 * 8, 1, 1, 128);

                rt::XgpuOParams dxo{};
                for (int p = 0; p < 4; ++p) dxo.ipc[p] = xo_ipc_ptrs_[p];
                dxo.attn_out = g.df_attn; dxo.w_pack = dl.o_p; dxo.w_scale = dl.o_s;
                dxo.resid = df_res_cur; dxo.gamma = dl.post_norm; dxo.res_out = df_res_alt; dxo.norm_out = g.df_h;
                dxo.ss_buf = g.xo_ss_buf; dxo.ss_tag = g.xo_ss_tag; dxo.ctl = g.xo_ctl;
                dxo.rank = r; dxo.tp = 4; dxo.M = 8; dxo.eps = EPS;
                add(rt::K_XGPU_O_FAST16_W8A16, dxo, 256 + 8, 1, 1, 512);

                bool has_next = (di < 4);
                rt::DraftMlpFp8Params dfm{};
                for (int p = 0; p < 4; ++p) dfm.ipc[p] = xo_ipc_ptrs_[p];
                dfm.x = g.df_h; dfm.w13_pack = dl.w13_p; dfm.s13 = dl.s13; dfm.w2_pack = dl.w2_p; dfm.s2 = dl.s2;
                dfm.resid = df_res_alt; dfm.gamma = has_next ? g.df_layers[di + 1].in_norm : nullptr;
                dfm.res_out = df_res_cur; dfm.norm_out = has_next ? g.df_h : nullptr;
                dfm.xq = g.dfm_xq; dfm.xs = g.dfm_xs; dfm.inter = g.dfm_inter; dfm.aq = g.dfm_aq; dfm.as_ = g.dfm_as;
                dfm.rdy_x = g.dfm_rdy_x; dfm.rdy_inter = g.dfm_rdy_inter; dfm.rdy_a = g.dfm_rdy_a;
                dfm.ss_buf = g.xo_ss_buf; dfm.ss_tag = g.xo_ss_tag; dfm.ctl = g.xo_ctl;
                dfm.rank = r; dfm.tp = 4; dfm.M = 8; dfm.eps = EPS;
                add(has_next ? rt::K_DRAFT_MLP_1L_NORM : rt::K_DRAFT_MLP_1L_NONORM, dfm, 256 + 8, 1, 1, 512);
            }

            rt::DraftNormArgs dfn_f{df_res_cur, g.df_norm, g.df_h, 8, EPS};
            add(rt::K_GLUE_RMSNORM, dfn_f, 8, 1, 1, 256, 32);

            rt::DraftHeadParams dhp{};
            for (int p = 0; p < 4; ++p) dhp.ipc[p] = vdh_ipc_ptrs_[p];
            dhp.hidden = g.df_h; dhp.select_index = g.df_sel_idx;
            dhp.w_pack = g.lm_bf16_pack; dhp.w_scale = nullptr;
            dhp.part = g.vdh_part; dhp.topk_index = g.draft_next; dhp.ctl = g.vdh_ctl;
            dhp.shard_rows = g.shard_rows; dhp.nvb = g.nvb; dhp.nvalid = g.shard_rows;
            dhp.rank = r; dhp.tp = 4; dhp.bs = 7; dhp.topk = 1;
            add(rt::K_DRAFT_HEAD_BF16_M8, dhp, 1216, 1, 1, 256);
            int post_flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 6) | (1 << 8);
            rt::DflashPostDraftParams postp{};
            postp.block_ids = g.block_ids; postp.draft_next = g.draft_next;
            postp.positions = g.df_pos; postp.out_cache_loc = g.df_loc;
            postp.req_pool_indices = g.req_pool_idx; postp.prefix_lens = g.prefix_lens;
            postp.req_to_token = g.req_to_token; postp.draft_tokens_out = g.cand_tokens;
            postp.g_positions = g.positions; postp.g_out_cache_loc = g.locations_i32;
            postp.qo_indptr = g.qo_indptr; postp.kv_indptr = g.kv_indptr; postp.kv_indices = g.kv_indices;
            postp.win_kv_indptr = g.win_kv_indptr; postp.win_kv_indices = g.win_kv_indices;
            postp.win_kv_offsets = g.win_kv_offsets; postp.swa_out_cache_loc = g.locations;
            postp.req_to_token_stride = max_pos_; postp.bs = 1; postp.block_size = 8;
            postp.swa_size = 128; postp.swa_out_cap = 8; postp.full_wgs_per_req = 1; postp.win_wgs_per_req = 1;
            postp.flags = post_flags;
            add(rt::K_DFLASH_POST_SETUP, postp, 1 + 1 + 1, 1, 1, 256);
        }
    }
    aql_->finalize_programs();
    express_ready_ = true;
}

void MiMoV2ModelPackage::reset_general_ipc_state() {
    const size_t dh_ipc_b = aql_->draft_head_ipc_bytes();
    const size_t dh_part_b = aql_->draft_head_part_bytes();
    const size_t va_done_u32 = 4 * 16 * (16 + MAX_BS_X_SPLITS * 16);
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        gpu::reset_ipc_flags_fast(
            static_cast<uint8_t*>(g.mq_ipc_buf), static_cast<uint8_t*>(g.xo_ipc_buf),
            static_cast<uint8_t*>(g.vdh_ipc_buf), dh_ipc_b,
            g.vdh_part, dh_part_b,
            g.mq_ctl, g.xo_ctl, g.vdh_ctl,
            g.mq_ch_ready, g.xo_ss_tag,
            g.xo_router_flags, g.xo_qkv_cnt,
            g.dfm_rdy_x, g.dfm_rdy_inter, g.dfm_rdy_a,
            g.pflags, g.va_done_cnt, va_done_u32, st);
    }
    for (int r = 0; r < 4; ++r) {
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
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            if (total_kv_slots > 0) {
                (void)hipMemcpyAsync(g.dyn_kv_slots, kv_slots_host, total_kv_slots * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
            (void)hipMemcpyAsync(g.dyn_kv_offsets, kv_offsets_host, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.dyn_q_offsets, q_offsets_host, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            if (use_fast_verify_attn && swa_offsets_host) {
                if (total_swa_slots > 0) {
                    (void)hipMemcpyAsync(g.dyn_swa_slots, swa_slots_host, total_swa_slots * sizeof(int32_t), hipMemcpyHostToDevice, st);
                }
                (void)hipMemcpyAsync(g.dyn_swa_offsets, swa_offsets_host, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            }
        }
    }

    const int ns = M * TOPK;
    const int m_blk = (M <= 256) ? 16 : (M <= 1024 ? 32 : 64);
    const int max_t = std::min(ns, NUM_EXPERTS + ns / m_blk + 1);
    for (int lid = lid_start; lid < lid_end; ++lid) {
        // Furnace LayerDoneCounter overlap: wait ONLY on layer `lid` H2D event right before layer `lid`!
        if (h2d_handle && h2d_handle->consumer_id >= 0 && kv_xfer_) {
            kv_xfer_->wait_layer_h2d_on_compute(*h2d_handle, lid);
        }

        const bool is_dense = (lid == 0);
        const bool is_swa = (hybrid_pattern_[lid] == 1);
        const int nkv = is_swa ? NKV_SWA_TP4 : NKV_FULL_TP4;
        const bool has_pending_ar = (pending_partial_in_dense || pending_partial_in_moe);
        const int prev_aux_slot = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;

        // Stage 1 + 2: Fused [Previous Layer's MoE/Dense xGMI AR + Residual Add] + Input RMSNorm +
        //              FP8 QKV + RoPE + KV Store -> Fast VerifyAttn (decode/verify) or MFMA FlashAttn (prefill)!
        // Eliminates 47 separate host-synchronized TP4 AllReduce barriers + 47 add_bf16 kernels per forward pass!
        // Stage 1: Launch collective launch_moear_qkv across ALL 4 GPUs back-to-back first (zero cross-GPU skew!)
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            uint16_t* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
            uint16_t* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

            rt::MoearQkvParams mq{};
            for (int p = 0; p < 4; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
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
            mq.locations = g.dyn_loc; mq.q_out = g.q_buf; mq.k_cache = kc; mq.v_cache = vc; mq.ctl = g.mq_ctl;
            mq.k_stride0 = nkv * HEAD_DIM; mq.v_stride0 = nkv * V_HEAD_DIM;
            mq.rank = r; mq.tp = 4; mq.M = M; mq.num_q_heads = NQ_TP4; mq.num_kv_heads = nkv;
            mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
            int rc = aql_->launch_moear_qkv(mq, st);
            if (rc != 0) throw std::runtime_error("launch_moear_qkv failed (lid=" + std::to_string(lid) + ")");
        }

        // Stage 2: Aux hidden capture + Fast VerifyAttn (decode/verify) or Zero-Sync MFMA FlashAttn (prefill)!
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            uint16_t* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
            uint16_t* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

            if (prev_aux_slot >= 0) {
                gpu::capture_aux_slot(g.resid_b, g.aux_cat, prev_aux_slot, M, H_DIM, st);
            }

            if (use_fast_verify_attn) {
                rt::VerifyAttnParams va{};
                va.q = g.q_buf; va.k_cache = kc; va.v_cache = vc;
                va.qo_indptr = g.dyn_q_offsets;
                va.kv_indptr = is_swa ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                va.kv_indices = is_swa ? g.dyn_swa_slots : g.dyn_kv_slots;
                va.cache_loc = g.dyn_loc_i32;
                va.sinks = is_swa ? lw.sink : nullptr;
                va.out = g.attn_out;
                va.part_o = g.va_part_o; va.part_ml = g.va_part_ml;
                va.k_stride0 = nkv * HEAD_DIM; va.v_stride0 = nkv * V_HEAD_DIM;
                va.bs = bs; va.max_q_len = max_q_len; va.nq = NQ_TP4; va.nkv = nkv;
                va.sliding_window = is_swa ? sliding_window_ : -1;
                va.num_splits = is_swa ? 1 : (bs <= 4 ? 152 : 304);
                va.sink_bf16 = 1; va.append_extend_kv = 0; va.d_qk = HEAD_DIM; va.is_causal = 1;
                va.sm_scale = SM_SCALE_TARGET; va.k_scale_val = 1.0f; va.v_scale_val = 1.0f;
                va.done_cnt = (bs <= 4) ? g.va_done_cnt : nullptr;
                int vrc = aql_->launch_verify_attn(va, st);
                if (vrc != 0) throw std::runtime_error("launch_verify_attn failed (rc=" + std::to_string(vrc) + ")");
            } else if (bs == 1 && M >= 32 && total_kv_slots > 0 && total_kv_slots <= max_pos_) {
                bool contig = (kv_slots_host != nullptr && kv_slots_host[0] >= 0);
                if (contig) {
                    int32_t s0 = kv_slots_host[0];
                    for (int i = 1; i < total_kv_slots; ++i) {
                        if (kv_slots_host[i] != s0 + i) { contig = false; break; }
                    }
                }
                const uint16_t* k_use = contig ? (kc + static_cast<size_t>(kv_slots_host[0]) * nkv * HEAD_DIM) : g.pf_k_contig;
                const uint16_t* v_use = contig ? (vc + static_cast<size_t>(kv_slots_host[0]) * nkv * V_HEAD_DIM) : g.pf_v_contig;
                if (!contig) {
                    gpu::gather_kv_contiguous_bf16(kc, vc, g.dyn_kv_slots, g.pf_k_contig, g.pf_v_contig,
                                                   total_kv_slots, nkv, HEAD_DIM, V_HEAD_DIM, st);
                }
                if (is_swa) {
                    rt::SwaPrefillParams sp{};
                    sp.q = g.q_buf; sp.k = k_use; sp.v = v_use;
                    sp.cu_seqlens_q = g.dyn_q_offsets; sp.cu_seqlens_k = g.dyn_kv_offsets;
                    sp.sinks = lw.sink; sp.out = g.attn_out;
                    sp.q_stride0 = static_cast<int64_t>(NQ_TP4) * HEAD_DIM;
                    sp.k_stride0 = static_cast<int64_t>(nkv) * HEAD_DIM;
                    sp.v_stride0 = static_cast<int64_t>(nkv) * V_HEAD_DIM;
                    sp.out_stride0 = static_cast<int64_t>(NQ_TP4) * V_HEAD_DIM;
                    sp.bs = 1; sp.max_seqlen_q = M; sp.nq = NQ_TP4; sp.nkv = nkv;
                    sp.window_size = sliding_window_; sp.cu_i64 = 0; sp.sink_bf16 = 1;
                    sp.sm_scale = SM_SCALE_TARGET;
                    if (aql_->launch_swa128_prefill(sp, st) != 0) throw std::runtime_error("launch_swa128_prefill failed");
                } else if (aql_->has_fmha_v3()) {
                    if (aql_->launch_fmha_v3_causal_group(
                            r, g.q_buf, k_use, v_use, g.attn_out, g.dyn_q_offsets, g.dyn_kv_offsets,
                            1, M, total_kv_slots, NQ_TP4, nkv, SM_SCALE_TARGET, st) != 0) {
                        throw std::runtime_error("launch_fmha_v3_causal_group failed");
                    }
                } else {
                    gpu::paged_attention_bf16(
                        g.q_buf, kc, vc, g.dyn_kv_slots, g.dyn_kv_offsets, g.dyn_q_offsets,
                        lw.sink, g.attn_out, bs, NQ_TP4, nkv, HEAD_DIM, V_HEAD_DIM,
                        -1, SM_SCALE_TARGET, st, M);
                }
            } else {
                gpu::paged_attention_bf16(
                    g.q_buf, kc, vc, g.dyn_kv_slots, g.dyn_kv_offsets, g.dyn_q_offsets,
                    lw.sink, g.attn_out, bs, NQ_TP4, nkv, HEAD_DIM, V_HEAD_DIM,
                    is_swa ? sliding_window_ : -1, SM_SCALE_TARGET, st, M);
            }
        }
        pending_partial_in_dense = false;
        pending_partial_in_moe = false;

        // Stage 3: Fused o_proj + xGMI TP4 All-Reduce + Residual + Post-Attn RMSNorm
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            rt::XgpuOParams xo{};
            for (int p = 0; p < 4; ++p) xo.ipc[p] = xo_ipc_ptrs_[p];
            xo.attn_out = g.attn_out; xo.w_pack = lw.wo_p; xo.w_scale = lw.wo_s;
            xo.resid = g.resid_b; xo.gamma = lw.post_norm; xo.res_out = g.resid_a; xo.norm_out = g.norm_buf;
            xo.ss_buf = g.xo_ss_buf; xo.ss_tag = g.xo_ss_tag; xo.ctl = g.xo_ctl;
            xo.rank = r; xo.tp = 4; xo.M = M; xo.eps = EPS;
            int rc = aql_->launch_xgpu_o(xo, st);
            if (rc != 0) throw std::runtime_error("launch_xgpu_o failed");
        }

        // Stage 4: Dense MLP (L0) or Fused V17 MXFP4 MoE (L1..L47) — leave unreduced partial in
        // dense_out / moe_out_buf so layer `lid+1`'s `launch_moear_qkv(skip_ar=0)` fuses the xGMI AR
        // + residual add + RMSNorm + QKV with ZERO host sync!
        if (is_dense) {
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& l0 = g.layers[0];
                if (M <= 144) {
                    rt::DenseMlpParams dm{g.norm_buf, l0.w13_p, l0.s13, l0.w2_p, l0.s2,
                                          g.dm_xq, g.dm_xs, g.dm_inter, g.dm_aq, g.dm_as, g.dense_out, M};
                    int rc = aql_->launch_dense_mlp(dm, st);
                    if (rc != 0) throw std::runtime_error("launch_dense_mlp failed");
                } else {
                    gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M, 8192, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 l0.gu_fp8, l0.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
                        gpu::gemm_bf16_nt(aql_->blas(r), M, 8192, H_DIM, g.norm_buf, l0.gu_bf16, g.dense_gu_tmp);
                    }
                    gpu::silu_mul_bf16(g.dense_gu_tmp, g.dense_act_tmp, M, 4096, st);
                    gpu::quant_per_token_fp8_fnuz(g.dense_act_tmp, g.pf_x_fp8, g.pf_x_fp8_s, M, 4096, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, 4096, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 l0.dn_fp8, l0.dn_fp8_s, g.dense_out, st) != 0) {
                        gpu::gemm_bf16_nt(aql_->blas(r), M, H_DIM, 4096, g.dense_act_tmp, l0.dn_bf16, g.dense_out);
                    }
                }
            }
            pending_partial_in_dense = true;
        } else {
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& lw = g.layers[lid];
                // Use Furnace fused in-kernel MFMA router (`with_router = 1`) — eliminates rocBLAS + scalar topk!
                rt::V17MoeParams v17{};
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

    // Only reduce the final layer (L47) via 1-hop AID-localized xGMI TP4 AR!
    // (Intermediate layers L0..L46 were fused straight into next layer's launch_moear_qkv(skip_ar=0)!)
    // Pure GPU-stream final layer (L47) AR + residual add + aux capture via mimo_prefill_ar (0 host sync, HIP-Graph safe!)
    if (reduce_final_layer && (pending_partial_in_dense || pending_partial_in_moe)) {
        const int final_aux = (lid_end == NUM_LAYERS) ? aux_slot_for_layer(NUM_LAYERS - 1) : -1;
        const int ar_wgs = (M <= 16) ? 16 : (M <= 128 ? 32 : 64);
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            rt::PrefillArParams p{};
            for (int q = 0; q < 4; ++q) p.ipc[q] = pfar_ipc_ptrs_[q];
            p.x = pending_partial_in_dense ? g.dense_out : g.moe_out_buf;
            p.out = g.resid_a;
            p.resid = g.resid_a;
            p.out_resid = g.resid_a;
            p.gamma = nullptr;
            p.ctl = g.pfar_ctl; p.rank = r; p.tp = 4; p.numel = M * H_DIM;
            p.mode = 0; p.grid_wgs = ar_wgs; p.hidden = H_DIM; p.eps = EPS; p.fused_op = 1;
            if (aql_->launch_prefill_ar(p, st) != 0) {
                throw std::runtime_error("launch_prefill_ar (final layer) failed");
            }
            if (final_aux >= 0) {
                gpu::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M, H_DIM, st);
            }
        }
        pending_partial_in_dense = false;
        pending_partial_in_moe = false;
    }
}

void MiMoV2ModelPackage::run_prefill_2mb_overlapped(
    int M, int chunk_start, int chunk_end,
    const int32_t* kv_slots_host,
    const LayerTransferHandle* h2d_handle,
    int bs,
    const int32_t* q_offsets_host,
    const int32_t* kv_offsets_host,
    int max_q_len,
    int max_kv_len) {
    const int m0 = std::min(MAX_MOE_V17_ROWS, std::max(M - MAX_MOE_V17_ROWS, (M / 2) & ~127));
    const int m1 = M - m0;
    const bool use_2mb = (m0 >= 128 && m1 >= 128 && m0 <= MAX_MOE_V17_ROWS && m1 <= MAX_MOE_V17_ROWS);
    const int ar_wgs = (M >= 4096) ? 128 : 64;
    const int ar_mode = 2;  // Hardware FP8 blk128 RS+AG (~256 us @ 4K, ~497 us @ 8K)
    const int total_kv = (bs == 1) ? chunk_end : kv_offsets_host[bs];
    const int eff_max_q = (max_q_len > 0) ? max_q_len : M;
    const int eff_max_kv = (max_kv_len > 0) ? max_kv_len : total_kv;

    bool contiguous_kv = (bs == 1 && total_kv > 0 && kv_slots_host[0] >= 0);
    if (contiguous_kv) {
        int32_t s0 = kv_slots_host[0];
        for (int i = 1; i < total_kv; ++i) {
            if (kv_slots_host[i] != s0 + i) { contiguous_kv = false; break; }
        }
    }
    const int32_t base_slot = contiguous_kv ? kv_slots_host[0] : 0;
    const bool can_gather_fast = (!contiguous_kv && total_kv > 0 && total_kv <= max_pos_);

    int32_t h_q_offs_1[2] = {0, M};
    int32_t h_kv_offs_1[2] = {0, total_kv};
    const int32_t* q_offs_ptr = (bs == 1 || !q_offsets_host) ? h_q_offs_1 : q_offsets_host;
    const int32_t* kv_offs_ptr = (bs == 1 || !kv_offsets_host) ? h_kv_offs_1 : kv_offsets_host;
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        if (!contiguous_kv && total_kv > 0) {
            (void)hipMemcpyAsync(g.dyn_kv_slots, kv_slots_host, total_kv * sizeof(int32_t), hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.dyn_q_offsets, q_offs_ptr, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_kv_offsets, kv_offs_ptr, (bs + 1) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.pf_res0, g.resid_a, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
    }
    auto launch_pfar = [&](int r, const uint16_t* x_in, uint16_t* out_norm_or_ar,
                           const uint16_t* resid_in, uint16_t* out_res,
                           const uint16_t* gamma, int rows, int fused_op, hipStream_t st) {
        rt::PrefillArParams p{};
        for (int q = 0; q < 4; ++q) p.ipc[q] = pfar_ipc_ptrs_[q];
        p.x = x_in; p.out = out_norm_or_ar; p.resid = resid_in; p.out_resid = out_res; p.gamma = gamma;
        p.ctl = gpus_[r].pfar_ctl; p.rank = r; p.tp = 4; p.numel = rows * H_DIM;
        p.mode = ar_mode; p.grid_wgs = ar_wgs; p.hidden = H_DIM; p.eps = EPS; p.fused_op = fused_op;
        int rc = aql_->launch_prefill_ar(p, st);
        if (rc != 0) throw std::runtime_error("launch_prefill_ar failed (rc=" + std::to_string(rc) + ")");
    };

    auto run_moe_slice = [&](int r, int lid, const uint16_t* x_in, uint16_t* out_buf, int rows, hipStream_t st) {
        auto& g = gpus_[r];
        const auto& lw = g.layers[lid];
        const int ns = rows * TOPK;
        const int m_blk = (rows <= 256) ? 16 : (rows <= 1024 ? 32 : 64);
        const int max_t = std::min(ns, NUM_EXPERTS + ns / m_blk + 1);
        rt::V17MoeParams v17{};
        v17.x = x_in; v17.router_w = lw.router_w; v17.router_bias = lw.router_b;
        v17.ids = g.moe_ids; v17.tw = g.moe_tw; v17.router_part = g.moe_router_part;
        v17.xq_eo = g.moe_xq_v17; v17.xs_eo = g.moe_xs_v17;
        v17.w13_p = lw.w13_v14; v17.w2_p = lw.w2_v14;
        v17.inter_q = g.moe_inter_q_v17; v17.inter_s = g.moe_inter_s_v17;
        v17.down = g.moe_down_buf; v17.out = out_buf;
        v17.sorted_slots = g.moe_v17_sorted_slots; v17.tile_exp = g.moe_v17_tile_exp;
        v17.tile_beg = g.moe_v17_tile_beg; v17.tile_cnt = g.moe_v17_tile_cnt;
        v17.exp_cnt = g.moe_v17_exp_cnt; v17.exp_off = g.moe_v17_exp_off; v17.num_tiles = g.moe_v17_num_tiles;
        v17.M = rows; v17.with_router = 1; v17.v16_pair = 1; v17.max_tiles = max_t;
        v17.ep_start = 0; v17.ep_end = NUM_EXPERTS;
        v17.atomic_mode = (rows > 1024) ? 3 : 0;
        v17.acc_f32 = g.moe_v17_acc_f32;
        if (aql_->launch_moe_v17(v17, st) != 0) throw std::runtime_error("launch_moe_v17 (2mb prefill) failed");
    };

    auto run_dense_slice = [&](int r, const uint16_t* x_in, uint16_t* out_buf, int rows, hipStream_t st) {
        auto& g = gpus_[r];
        const auto& l0 = g.layers[0];
        gpu::quant_per_token_fp8_fnuz(x_in, g.pf_x_fp8, g.pf_x_fp8_s, rows, H_DIM, st);
        if (aql_->gemm_fp8_scaled_nt(r, rows, 8192, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                     l0.gu_fp8, l0.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
            gpu::gemm_bf16_nt(aql_->blas(r), rows, 8192, H_DIM, x_in, l0.gu_bf16, g.dense_gu_tmp);
        }
        gpu::silu_mul_bf16(g.dense_gu_tmp, g.dense_act_tmp, rows, 4096, st);
        gpu::quant_per_token_fp8_fnuz(g.dense_act_tmp, g.pf_x_fp8, g.pf_x_fp8_s, rows, 4096, st);
        if (aql_->gemm_fp8_scaled_nt(r, rows, H_DIM, 4096, g.pf_x_fp8, g.pf_x_fp8_s,
                                     l0.dn_fp8, l0.dn_fp8_s, out_buf, st) != 0) {
            gpu::gemm_bf16_nt(aql_->blas(r), rows, H_DIM, 4096, g.dense_act_tmp, l0.dn_bf16, out_buf);
        }
    };

    auto run_qkv_slice = [&](int r, int lid, const uint16_t* norm_in, uint16_t* qkv_out, int rows, hipStream_t st) {
        auto& g = gpus_[r];
        const auto& lw = g.layers[lid];
        gpu::quant_per_token_fp8_fnuz(norm_in, g.pf_x_fp8, g.pf_x_fp8_s, rows, H_DIM, st);
        if (aql_->gemm_fp8_scaled_nt(r, rows, lw.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                     lw.wq_fp8, lw.wq_fp8_s, qkv_out, st) != 0) {
            throw std::runtime_error("gemm_fp8_scaled_nt (qkv prefill) failed");
        }
    };

    auto run_oproj_slice = [&](int r, int lid, const uint16_t* attn_in, uint16_t* o_out, int rows, hipStream_t st) {
        auto& g = gpus_[r];
        const auto& lw = g.layers[lid];
        gpu::quant_per_token_fp8_fnuz(attn_in, g.pf_x_fp8, g.pf_x_fp8_s, rows, 2048, st);
        if (aql_->gemm_fp8_scaled_nt(r, rows, H_DIM, 2048, g.pf_x_fp8, g.pf_x_fp8_s,
                                     lw.wo_fp8, lw.wo_fp8_s, o_out, st) != 0) {
            throw std::runtime_error("gemm_fp8_scaled_nt (o_proj prefill) failed");
        }
    };

    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        gpu::rmsnorm_bf16(gpus_[r].pf_res0, gpus_[r].layers[0].in_norm, gpus_[r].pf_norm0, M, H_DIM, EPS, aql_->stream(r));
    }

    bool has_ovl_pending = false;
    for (int lid = 0; lid < NUM_LAYERS; ++lid) {
        if (h2d_handle && h2d_handle->consumer_id >= 0 && kv_xfer_) {
            kv_xfer_->wait_layer_h2d_on_compute(*h2d_handle, lid);
        }
        const bool is_dense = (lid == 0);
        const bool is_swa = (hybrid_pattern_[lid] == 1);
        const int nkv = is_swa ? NKV_SWA_TP4 : NKV_FULL_TP4;
        const int par = lid & 1;
        const int prev_aux = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;

        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t s_comp = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& lw = g.layers[lid];
            uint16_t* cur_res = (par == 0) ? g.pf_res0 : g.pf_res1;
            uint16_t* cur_norm = (par == 0) ? g.pf_norm0 : g.pf_norm1;
            uint16_t* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
            uint16_t* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

            if (has_ovl_pending) {
                (void)hipStreamWaitEvent(s_comp, g.ev_ar_ma, 0);
                run_qkv_slice(r, lid, cur_norm, g.pf_qkv, m0, s_comp);
                (void)hipStreamWaitEvent(s_comp, g.ev_ar_mb, 0);
                if (prev_aux >= 0) {
                    gpu::capture_aux_slot(cur_res, g.aux_cat, prev_aux, M, H_DIM, s_comp);
                }
                run_qkv_slice(r, lid, cur_norm + static_cast<size_t>(m0) * H_DIM,
                              g.pf_qkv + static_cast<size_t>(m0) * lw.n_qkv_loc, m1, s_comp);
            } else {
                if (prev_aux >= 0) {
                    gpu::capture_aux_slot(cur_res, g.aux_cat, prev_aux, M, H_DIM, s_comp);
                }
                run_qkv_slice(r, lid, cur_norm, g.pf_qkv, M, s_comp);
            }

            if (aql_->launch_rope_kv(
                    g.pf_qkv, g.dyn_pos, is_swa ? g.cs_swa : g.cs_full, g.dyn_loc,
                    g.q_buf, kc, vc, M, NQ_TP4, nkv, 64,
                    static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                    v_scale_, 1, s_comp) != 0) {
                throw std::runtime_error("launch_rope_kv failed");
            }

            if (contiguous_kv || can_gather_fast) {
                const uint16_t* k_use = contiguous_kv ? (kc + static_cast<size_t>(base_slot) * nkv * HEAD_DIM) : g.pf_k_contig;
                const uint16_t* v_use = contiguous_kv ? (vc + static_cast<size_t>(base_slot) * nkv * V_HEAD_DIM) : g.pf_v_contig;
                if (!contiguous_kv) {
                    gpu::gather_kv_contiguous_bf16(kc, vc, g.dyn_kv_slots, g.pf_k_contig, g.pf_v_contig,
                                                   total_kv, nkv, HEAD_DIM, V_HEAD_DIM, s_comp);
                }
                if (is_swa) {
                    rt::SwaPrefillParams sp{};
                    sp.q = g.q_buf; sp.k = k_use; sp.v = v_use;
                    sp.cu_seqlens_q = g.dyn_q_offsets; sp.cu_seqlens_k = g.dyn_kv_offsets;
                    sp.sinks = lw.sink; sp.out = g.attn_out;
                    sp.q_stride0 = static_cast<int64_t>(NQ_TP4) * HEAD_DIM;
                    sp.k_stride0 = static_cast<int64_t>(nkv) * HEAD_DIM;
                    sp.v_stride0 = static_cast<int64_t>(nkv) * V_HEAD_DIM;
                    sp.out_stride0 = static_cast<int64_t>(NQ_TP4) * V_HEAD_DIM;
                    sp.bs = bs; sp.max_seqlen_q = eff_max_q; sp.nq = NQ_TP4; sp.nkv = nkv;
                    sp.window_size = sliding_window_; sp.cu_i64 = 0; sp.sink_bf16 = 1;
                    sp.sm_scale = SM_SCALE_TARGET;
                    if (aql_->launch_swa128_prefill(sp, s_comp) != 0) {
                        throw std::runtime_error("launch_swa128_prefill (16K/batch) failed");
                    }
                } else if (aql_->has_fmha_v3()) {
                    if (aql_->launch_fmha_v3_causal_group(
                            r, g.q_buf, k_use, v_use, g.attn_out, g.dyn_q_offsets, g.dyn_kv_offsets,
                            bs, eff_max_q, eff_max_kv, NQ_TP4, nkv, SM_SCALE_TARGET, s_comp) != 0) {
                        throw std::runtime_error("launch_fmha_v3_causal_group (16K/batch) failed");
                    }
                } else {
                    gpu::paged_attention_bf16(
                        g.q_buf, kc, vc, g.dyn_kv_slots, g.dyn_kv_offsets, g.dyn_q_offsets,
                        lw.sink, g.attn_out, bs, NQ_TP4, nkv, HEAD_DIM, V_HEAD_DIM,
                        -1, SM_SCALE_TARGET, s_comp, M);
                }
            } else {
                gpu::paged_attention_bf16(
                    g.q_buf, kc, vc, g.dyn_kv_slots, g.dyn_kv_offsets, g.dyn_q_offsets,
                    lw.sink, g.attn_out, bs, NQ_TP4, nkv, HEAD_DIM, V_HEAD_DIM,
                    is_swa ? sliding_window_ : -1, SM_SCALE_TARGET, s_comp, M);
            }
        }
        has_ovl_pending = false;

        if (use_2mb) {
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                run_oproj_slice(r, lid, g.attn_out, g.pf_o_tmp, m0, aql_->stream(r));
                (void)hipEventRecord(g.ev_oa, aql_->stream(r));
            }
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comm = aql_->comm_stream(r);
                uint16_t* cur_res = (par == 0) ? g.pf_res0 : g.pf_res1;
                (void)hipStreamWaitEvent(s_comm, g.ev_oa, 0);
                launch_pfar(r, g.pf_o_tmp, g.pf_ffn_in, cur_res, g.pf_res_attn,
                            g.layers[lid].post_norm, m0, 2, s_comm);
                (void)hipEventRecord(g.ev_ar_oa, s_comm);
            }
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                run_oproj_slice(r, lid, g.attn_out + static_cast<size_t>(m0) * 2048,
                                g.pf_o_tmp + static_cast<size_t>(m0) * H_DIM, m1, aql_->stream(r));
                (void)hipEventRecord(g.ev_ob, aql_->stream(r));
            }
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comm = aql_->comm_stream(r);
                uint16_t* cur_res = (par == 0) ? g.pf_res0 : g.pf_res1;
                (void)hipStreamWaitEvent(s_comm, g.ev_ob, 0);
                launch_pfar(r, g.pf_o_tmp + static_cast<size_t>(m0) * H_DIM,
                            g.pf_ffn_in + static_cast<size_t>(m0) * H_DIM,
                            cur_res + static_cast<size_t>(m0) * H_DIM,
                            g.pf_res_attn + static_cast<size_t>(m0) * H_DIM,
                            g.layers[lid].post_norm, m1, 2, s_comm);
                (void)hipEventRecord(g.ev_ar_ob, s_comm);
            }
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comp = aql_->stream(r);
                (void)hipStreamWaitEvent(s_comp, g.ev_ar_oa, 0);
                if (is_dense) run_dense_slice(r, g.pf_ffn_in, g.pf_moe_out, m0, s_comp);
                else run_moe_slice(r, lid, g.pf_ffn_in, g.pf_moe_out, m0, s_comp);
                (void)hipEventRecord(g.ev_ma, s_comp);
            }
            const bool has_next = (lid + 1 < NUM_LAYERS);
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comm = aql_->comm_stream(r);
                uint16_t* nxt_res = (par == 0) ? g.pf_res1 : g.pf_res0;
                uint16_t* nxt_norm = (par == 0) ? g.pf_norm1 : g.pf_norm0;
                (void)hipStreamWaitEvent(s_comm, g.ev_ma, 0);
                if (has_next) {
                    launch_pfar(r, g.pf_moe_out, nxt_norm, g.pf_res_attn, nxt_res,
                                g.layers[lid + 1].in_norm, m0, 2, s_comm);
                } else {
                    launch_pfar(r, g.pf_moe_out, g.resid_a, g.pf_res_attn, g.resid_a,
                                nullptr, m0, 1, s_comm);
                }
                (void)hipEventRecord(g.ev_ar_ma, s_comm);
            }
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comp = aql_->stream(r);
                (void)hipStreamWaitEvent(s_comp, g.ev_ar_ob, 0);
                if (is_dense) {
                    run_dense_slice(r, g.pf_ffn_in + static_cast<size_t>(m0) * H_DIM,
                                    g.pf_moe_out + static_cast<size_t>(m0) * H_DIM, m1, s_comp);
                } else {
                    run_moe_slice(r, lid, g.pf_ffn_in + static_cast<size_t>(m0) * H_DIM,
                                  g.pf_moe_out + static_cast<size_t>(m0) * H_DIM, m1, s_comp);
                }
                (void)hipEventRecord(g.ev_mb, s_comp);
            }
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comm = aql_->comm_stream(r);
                uint16_t* nxt_res = (par == 0) ? g.pf_res1 : g.pf_res0;
                uint16_t* nxt_norm = (par == 0) ? g.pf_norm1 : g.pf_norm0;
                (void)hipStreamWaitEvent(s_comm, g.ev_mb, 0);
                if (has_next) {
                    launch_pfar(r, g.pf_moe_out + static_cast<size_t>(m0) * H_DIM,
                                nxt_norm + static_cast<size_t>(m0) * H_DIM,
                                g.pf_res_attn + static_cast<size_t>(m0) * H_DIM,
                                nxt_res + static_cast<size_t>(m0) * H_DIM,
                                g.layers[lid + 1].in_norm, m1, 2, s_comm);
                } else {
                    launch_pfar(r, g.pf_moe_out + static_cast<size_t>(m0) * H_DIM,
                                g.resid_a + static_cast<size_t>(m0) * H_DIM,
                                g.pf_res_attn + static_cast<size_t>(m0) * H_DIM,
                                g.resid_a + static_cast<size_t>(m0) * H_DIM,
                                nullptr, m1, 1, s_comm);
                }
                (void)hipEventRecord(g.ev_ar_mb, s_comm);
            }
            has_ovl_pending = has_next;
        } else {
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                hipStream_t s_comp = aql_->stream(r);
                uint16_t* cur_res = (par == 0) ? g.pf_res0 : g.pf_res1;
                run_oproj_slice(r, lid, g.attn_out, g.pf_o_tmp, M, s_comp);
                launch_pfar(r, g.pf_o_tmp, g.pf_ffn_in, cur_res, g.pf_res_attn,
                            g.layers[lid].post_norm, M, 2, s_comp);
                if (is_dense) run_dense_slice(r, g.pf_ffn_in, g.pf_moe_out, M, s_comp);
                else run_moe_slice(r, lid, g.pf_ffn_in, g.pf_moe_out, M, s_comp);
                uint16_t* nxt_res = (par == 0) ? g.pf_res1 : g.pf_res0;
                uint16_t* nxt_norm = (par == 0) ? g.pf_norm1 : g.pf_norm0;
                if (lid + 1 < NUM_LAYERS) {
                    launch_pfar(r, g.pf_moe_out, nxt_norm, g.pf_res_attn, nxt_res,
                                g.layers[lid + 1].in_norm, M, 2, s_comp);
                } else {
                    launch_pfar(r, g.pf_moe_out, g.resid_a, g.pf_res_attn, g.resid_a,
                                nullptr, M, 1, s_comp);
                }
            }
        }
    }

    const int final_aux = aux_slot_for_layer(NUM_LAYERS - 1);
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t s_comp = aql_->stream(r);
        auto& g = gpus_[r];
        if (use_2mb) {
            (void)hipStreamWaitEvent(s_comp, g.ev_ar_ma, 0);
            (void)hipStreamWaitEvent(s_comp, g.ev_ar_mb, 0);
        }
        if (final_aux >= 0) {
            gpu::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M, H_DIM, s_comp);
        }
    }
}

void MiMoV2ModelPackage::materialize_dflash_ctx_kv(int M, bool sync_after) {
    if (!has_dflash_ || M <= 0) return;

    if (M <= 16) {
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            rt::XgpuOParams fcp{};
            for (int p = 0; p < 4; ++p) fcp.ipc[p] = xo_ipc_ptrs_[p];
            fcp.attn_out = g.aux_cat; fcp.w_pack = g.df_fc_p; fcp.gamma = g.df_hnorm;
            fcp.norm_out = g.df_ctx_h; fcp.ss_buf = g.xo_ss_buf; fcp.ss_tag = g.xo_ss_tag; fcp.ctl = g.xo_ctl;
            fcp.rank = r; fcp.tp = 4; fcp.M = M; fcp.eps = EPS;
            int rc = aql_->launch_fc5120(fcp, st);
            if (rc != 0) throw std::runtime_error("launch_fc5120 failed");
            rc = aql_->launch_draft_linear_k4096(g.df_ctx_h, g.df_flat_kv_p, g.df_flat_kv, M, 2560, st);
            if (rc != 0) throw std::runtime_error("launch_draft_linear_k4096 failed");
        }
    } else if (M > 512) {
        // 16K Prefill DFlash ctx materialization: tile in <=8192 slices via mimo_prefill_ar + hipBLASLt FP8!
        for (int c0 = 0; c0 < M; c0 += MAX_MOE_V17_ROWS) {
            int cm = std::min(MAX_MOE_V17_ROWS, M - c0);
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                auto& g = gpus_[r];
                const float alpha = 1.0f, beta = 0.0f;
                rocblas_gemm_ex(
                    aql_->blas(r), rocblas_operation_transpose, rocblas_operation_none,
                    H_DIM, cm, 5120, &alpha,
                    g.df_fc_bf16, rocblas_datatype_bf16_r, 5120,
                    g.aux_cat + static_cast<size_t>(c0) * (5 * H_DIM) + r * 5120, rocblas_datatype_bf16_r, 5 * H_DIM,
                    &beta,
                    g.dense_out + static_cast<size_t>(c0) * H_DIM, rocblas_datatype_bf16_r, H_DIM,
                    g.dense_out + static_cast<size_t>(c0) * H_DIM, rocblas_datatype_bf16_r, H_DIM,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            }
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                rt::PrefillArParams p{};
                for (int q = 0; q < 4; ++q) p.ipc[q] = pfar_ipc_ptrs_[q];
                p.x = g.dense_out + static_cast<size_t>(c0) * H_DIM;
                p.out = g.dense_out + static_cast<size_t>(c0) * H_DIM;
                p.ctl = g.pfar_ctl; p.rank = r; p.tp = 4; p.numel = cm * H_DIM;
                p.mode = 2; p.grid_wgs = 128; p.hidden = H_DIM; p.eps = EPS; p.fused_op = 0;
                if (aql_->launch_prefill_ar(p, st) != 0) throw std::runtime_error("launch_prefill_ar (dflash fc) failed");
                gpu::rmsnorm_bf16(g.dense_out + static_cast<size_t>(c0) * H_DIM, g.df_hnorm,
                                  g.df_ctx_h + static_cast<size_t>(c0) * H_DIM, cm, H_DIM, EPS, st);
                gpu::quant_per_token_fp8_fnuz(g.df_ctx_h + static_cast<size_t>(c0) * H_DIM,
                                              g.pf_x_fp8, g.pf_x_fp8_s, cm, H_DIM, st);
                if (aql_->gemm_fp8_scaled_nt(r, cm, 2560, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                             g.df_flat_kv_fp8, g.df_flat_kv_fp8_s,
                                             g.df_flat_kv + static_cast<size_t>(c0) * 2560, st) != 0) {
                    gpu::gemm_bf16_nt(aql_->blas(r), cm, 2560, H_DIM,
                                      g.df_ctx_h + static_cast<size_t>(c0) * H_DIM,
                                      g.df_flat_kv_bf16, g.df_flat_kv + static_cast<size_t>(c0) * 2560);
                }
            }
        }
    } else {
        const int ar_wgs = (M <= 128) ? 32 : 64;
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            auto& g = gpus_[r];
            const float alpha = 1.0f, beta = 0.0f;
            rocblas_gemm_ex(
                aql_->blas(r), rocblas_operation_transpose, rocblas_operation_none,
                H_DIM, M, 5120, &alpha,
                g.df_fc_bf16, rocblas_datatype_bf16_r, 5120,
                g.aux_cat + r * 5120, rocblas_datatype_bf16_r, 5 * H_DIM,
                &beta,
                g.dense_out, rocblas_datatype_bf16_r, H_DIM,
                g.dense_out, rocblas_datatype_bf16_r, H_DIM,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        }
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            rt::PrefillArParams p{};
            for (int q = 0; q < 4; ++q) p.ipc[q] = pfar_ipc_ptrs_[q];
            p.x = g.dense_out; p.out = g.dense_out;
            p.ctl = g.pfar_ctl; p.rank = r; p.tp = 4; p.numel = M * H_DIM;
            p.mode = 0; p.grid_wgs = ar_wgs; p.hidden = H_DIM; p.eps = EPS; p.fused_op = 0;
            if (aql_->launch_prefill_ar(p, st) != 0) throw std::runtime_error("launch_prefill_ar (dflash fc medium) failed");
            gpu::rmsnorm_bf16(g.dense_out, g.df_hnorm, g.df_ctx_h, M, H_DIM, EPS, st);
            gpu::quant_per_token_fp8_fnuz(g.df_ctx_h, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, st);
            if (aql_->gemm_fp8_scaled_nt(r, M, 2560, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                         g.df_flat_kv_fp8, g.df_flat_kv_fp8_s, g.df_flat_kv, st) != 0) {
                gpu::gemm_bf16_nt(aql_->blas(r), M, 2560, H_DIM, g.df_ctx_h, g.df_flat_kv_bf16, g.df_flat_kv);
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        const uint16_t* kn5[5];
        uint16_t* kc5[5];
        uint16_t* vc5[5];
        for (int i = 0; i < 5; ++i) {
            kn5[i] = g.df_layers[i].k_norm;
            kc5[i] = g.df_k[i];
            vc5[i] = g.df_v[i];
        }
        gpu::dflash_ctx_kv_scatter(
            g.df_flat_kv, kn5, g.cs_swa, g.dyn_pos, g.dyn_loc, kc5, vc5,
            2 * 128, 2 * 128, M, EPS, DFLASH_V_SCALE, st);
    }
    if (sync_after) {
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
    }
}

std::vector<float> MiMoV2ModelPackage::compute_tp4_logits(int B, int row_offset) {
    int sr = gpus_[0].shard_rows;
    std::vector<float> logits(static_cast<size_t>(B) * vocab_size_);
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        gpu::rmsnorm_bf16(g.resid_a + static_cast<size_t>(row_offset) * H_DIM, g.final_norm, g.norm_buf, B, H_DIM, EPS, st);
        gpu::gemm_bf16_to_f32_nt(aql_->blas(r), B, sr, H_DIM, g.norm_buf, g.lm_bf16, g.lm_logits_shard);
    }
    std::vector<std::vector<float>> tmp(4, std::vector<float>(static_cast<size_t>(B) * sr));
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        (void)hipMemcpyAsync(tmp[r].data(), gpus_[r].lm_logits_shard, tmp[r].size() * sizeof(float),
                             hipMemcpyDeviceToHost, aql_->stream(r));
    }
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(aql_->stream(r));
        for (int b = 0; b < B; ++b) {
            std::memcpy(logits.data() + static_cast<size_t>(b) * vocab_size_ + r * sr,
                        tmp[r].data() + static_cast<size_t>(b) * sr, sr * sizeof(float));
        }
    }
    return logits;
}

StepOutput MiMoV2ModelPackage::prefill_chunk(
    GenerationRequest& req, int chunk_start, int chunk_end, bool is_last_chunk, bool /*use_bulk_priority*/) {
    req.prefill_layer_cursor = 0;
    auto [done, out] = prefill_chunk_sliced(req, chunk_start, chunk_end, is_last_chunk, NUM_LAYERS);
    (void)done;
    return out;
}

std::pair<bool, StepOutput> MiMoV2ModelPackage::prefill_chunk_sliced(
    GenerationRequest& req, int chunk_start, int chunk_end, bool is_last_chunk, int max_layers) {
    auto t0 = std::chrono::steady_clock::now();
    const int M = chunk_end - chunk_start;
    const int lid_start = std::clamp(req.prefill_layer_cursor, 0, NUM_LAYERS);
    const int lid_end = std::min(NUM_LAYERS, lid_start + std::max(1, max_layers));
    const bool is_chunk_done = (lid_end >= NUM_LAYERS);
    const bool resuming = (lid_start > 0 && bulk_active_rid_ == req.request_id);

    reset_general_ipc_state();

    if (!resuming) {
        // Fresh chunk start (lid_start == 0): encode multimodal inputs + embed lookup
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

        std::vector<int64_t> h_tids(M), h_pos(M), h_loc(M);
        for (int i = 0; i < M; ++i) {
            h_tids[i] = req.prompt_token_ids[chunk_start + i];
            h_pos[i] = chunk_start + i;
            h_loc[i] = req.kv_slot_ids[chunk_start + i];
        }
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.dyn_pos, h_pos.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.dyn_loc, h_loc.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, M, H_DIM, st);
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
                        for (int r = 0; r < 4; ++r) {
                            (void)hipSetDevice(r);
                            (void)hipMemcpyAsync(gpus_[r].resid_a + static_cast<size_t>(i) * H_DIM,
                                                 src, H_DIM * 2, hipMemcpyHostToDevice, aql_->stream(r));
                        }
                        ++global_occ;
                    }
                }
            }
        }
        bulk_active_rid_ = req.request_id;
        bulk_pending_dense_ = false;
        bulk_pending_moe_ = false;
        bulk_kv_slots_host_.assign(req.kv_slot_ids.begin(), req.kv_slot_ids.begin() + chunk_end);
        bulk_kv_offs_[0] = 0; bulk_kv_offs_[1] = chunk_end;
        bulk_q_offs_[0] = 0; bulk_q_offs_[1] = M;
    } else {
        // Mode 2 Resume: restore saved bulk prefill hidden state, pending partial & aux_cat from GPU D2D save slots!
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            (void)hipMemcpyAsync(g.resid_a, g.bulk_resid_save, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
            if (bulk_pending_dense_) {
                (void)hipMemcpyAsync(g.dense_out, g.bulk_pending_save, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
            } else if (bulk_pending_moe_) {
                (void)hipMemcpyAsync(g.moe_out_buf, g.bulk_pending_save, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
            }
            (void)hipMemcpyAsync(g.aux_cat, g.bulk_aux_save, static_cast<size_t>(M) * 5 * H_DIM * 2, hipMemcpyDeviceToDevice, st);
            (void)hipMemcpyAsync(g.dyn_pos, g.bulk_pos_save, static_cast<size_t>(M) * sizeof(int64_t), hipMemcpyDeviceToDevice, st);
            (void)hipMemcpyAsync(g.dyn_loc, g.bulk_loc_save, static_cast<size_t>(M) * sizeof(int64_t), hipMemcpyDeviceToDevice, st);
        }
    }

    LayerTransferHandle h2d_handle{req.h2d_layer_consumer_id, req.h2d_layer_fence_id};
    if (M > MAX_MODE2_SLICE_CHUNK && lid_start == 0 && is_chunk_done) {
        // Full-Speed 16K 2-Microbatch Overlapped Prefill (>50K tok/s target!)
        run_prefill_2mb_overlapped(
            M, chunk_start, chunk_end, bulk_kv_slots_host_.data(),
            (h2d_handle.consumer_id >= 0) ? &h2d_handle : nullptr);
    } else {
        run_layers_fused(
            lid_start, lid_end, M, 1, M,
            bulk_kv_slots_host_.data(), chunk_end, bulk_kv_offs_, bulk_q_offs_,
            nullptr, 0, nullptr,
            (h2d_handle.consumer_id >= 0) ? &h2d_handle : nullptr,
            bulk_pending_dense_, bulk_pending_moe_,
            /*reduce_final_layer=*/is_chunk_done);
    }
    if (!is_chunk_done) {
        // Mode 2 Preemption Checkpoint: D2D save intermediate layer activations so Express AQL bursts can preempt cleanly!
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            (void)hipMemcpyAsync(g.bulk_resid_save, g.resid_a, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
            if (bulk_pending_dense_) {
                (void)hipMemcpyAsync(g.bulk_pending_save, g.dense_out, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
            } else if (bulk_pending_moe_) {
                (void)hipMemcpyAsync(g.bulk_pending_save, g.moe_out_buf, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
            }
            (void)hipMemcpyAsync(g.bulk_aux_save, g.aux_cat, static_cast<size_t>(M) * 5 * H_DIM * 2, hipMemcpyDeviceToDevice, st);
            (void)hipMemcpyAsync(g.bulk_pos_save, g.dyn_pos, static_cast<size_t>(M) * sizeof(int64_t), hipMemcpyDeviceToDevice, st);
            (void)hipMemcpyAsync(g.bulk_loc_save, g.dyn_loc, static_cast<size_t>(M) * sizeof(int64_t), hipMemcpyDeviceToDevice, st);
        }
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        req.prefill_layer_cursor = lid_end;
        StepOutput partial;
        partial.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return {false, partial};
    }

    req.prefill_layer_cursor = 0;
    bulk_active_rid_.clear();

    if (has_dflash_) {
        if (h2d_handle.consumer_id >= 0 && kv_xfer_) kv_xfer_->sync_h2d(h2d_handle);
        materialize_dflash_ctx_kv(M);
    } else {
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
    }
    req.tp4_kv_valid_len = std::max(req.tp4_kv_valid_len, chunk_end);

    StepOutput out;
    out.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!is_last_chunk) return {true, out};
    auto logits = compute_tp4_logits(1, M - 1);
    int32_t tok = sample_next_token(logits.data(), vocab_size_, req.sampling, &req.prompt_token_ids);
    out.next_token_ids = {tok};
    out.accepted_count = 1;
    out.logits = std::move(logits);
    // Immediately generate 7 DFlash draft tokens for step 1 so the very first decode step has real drafts!
    if (has_dflash_ && static_cast<int>(req.kv_slot_ids.size()) >= chunk_end + 8) {
        std::vector<GenerationRequest*> one_req = {&req};
        std::vector<int32_t> one_bonus = {tok};
        std::vector<int> one_pref = {chunk_end};
        std::vector<std::vector<int32_t>> drafts;
        run_dflash_draft_batch(one_req, one_bonus, one_pref, drafts);
        if (!drafts.empty() && drafts[0].size() == 7) {
            out.draft_next_tokens = std::move(drafts[0]);
        }
    }
    return {true, out};
}

std::unordered_map<std::string, StepOutput> MiMoV2ModelPackage::prefill_batch(
    const std::vector<GenerationRequest*>& reqs) {
    std::unordered_map<std::string, StepOutput> out;
    const int B = static_cast<int>(reqs.size());
    if (B == 0) return out;
    if (B == 1) {
        auto* r = reqs[0];
        out.emplace(r->request_id, prefill_chunk(*r, r->prefill_cursor, r->prompt_len(), true, false));
        return out;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int64_t> h_tids, h_pos, h_loc;
    std::vector<int32_t> h_kv_slots;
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
        for (int i = 0; i < m; ++i) {
            h_tids.push_back(r->prompt_token_ids[c0 + i]);
            h_pos.push_back(c0 + i);
            h_loc.push_back(r->kv_slot_ids[c0 + i]);
        }
        h_kv_slots.insert(h_kv_slots.end(), r->kv_slot_ids.begin(), r->kv_slot_ids.begin() + c1);
        h_q_offs[b + 1] = static_cast<int32_t>(h_tids.size());
        h_kv_offs[b + 1] = static_cast<int32_t>(h_kv_slots.size());
        last_row_idx[b] = h_q_offs[b + 1] - 1;
    }
    const int M = static_cast<int>(h_tids.size());
    if (M <= 0 || M > MAX_PREFILL_CHUNK) {
        for (auto* r : reqs) out.emplace(r->request_id, prefill_chunk(*r, r->prefill_cursor, r->prompt_len(), true, false));
        return out;
    }

    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_pos, h_pos.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, h_loc.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
        gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, M, H_DIM, st);
    }

    run_prefill_2mb_overlapped(
        M, 0, static_cast<int>(h_kv_slots.size()),
        h_kv_slots.data(), nullptr, B,
        h_q_offs.data(), h_kv_offs.data(), max_q, max_kv);

    if (has_dflash_) {
        materialize_dflash_ctx_kv(M, /*sync_after=*/true);
    } else {
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
    }

    bool all_greedy = true;
    for (auto* r : reqs) {
        if (!r->sampling.is_greedy() || r->sampling.repetition_penalty != 1.0f ||
            r->sampling.presence_penalty != 0.0f || r->sampling.frequency_penalty != 0.0f) {
            all_greedy = false; break;
        }
    }
    std::vector<int32_t> first_toks(B, 0);
    std::vector<int> new_prefs(B, 0);
    if (all_greedy && B <= 64) {
        std::vector<int32_t> h_sel(B);
        for (int b = 0; b < B; ++b) h_sel[b] = last_row_idx[b];
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            (void)hipMemcpyAsync(g.batch_df_sel_idx, h_sel.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, st);
            gpu::rmsnorm_bf16(g.resid_a, g.final_norm, g.norm_buf, M, H_DIM, EPS, st);
            rt::DraftHeadParams vhp{};
            for (int p = 0; p < 4; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
            vhp.hidden = g.norm_buf; vhp.select_index = g.batch_df_sel_idx;
            vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
            vhp.part = g.vdh_part; vhp.topk_index = g.batch_df_next; vhp.ctl = g.vdh_ctl;
            vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
            vhp.rank = r; vhp.tp = 4; vhp.bs = B; vhp.topk = 1;
            if (aql_->launch_draft_head(vhp, st) != 0) throw std::runtime_error("launch_draft_head (prefill_batch) failed");
        }
        for (int r = 0; r < 4; ++r) {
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
                                 g0.resid_a + static_cast<size_t>(last_row_idx[b]) * H_DIM,
                                 H_DIM * sizeof(uint16_t), hipMemcpyDeviceToDevice, st);
        }
        gpu::rmsnorm_bf16(g0.dp_o_out, g0.final_norm, g0.norm_buf, B, H_DIM, EPS, st);
        gpu::gemm_bf16_to_f32_nt(aql_->blas(0), B, vocab_size_, H_DIM, g0.norm_buf, g0.dp_lm_bf16, g0.dp_lm_logits_f32);
        gpu::shard_argmax_f32(g0.dp_lm_logits_f32, 0, vocab_size_, B, g0.argmax_vals, g0.argmax_ids, st);
        (void)hipMemcpyAsync(first_toks.data(), g0.argmax_ids, B * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void)hipStreamSynchronize(st);
        for (int b = 0; b < B; ++b) new_prefs[b] = reqs[b]->prompt_len();
    } else {
        for (int b = 0; b < B; ++b) {
            auto logits = compute_tp4_logits(1, last_row_idx[b]);
            first_toks[b] = sample_next_token(logits.data(), vocab_size_, reqs[b]->sampling, &reqs[b]->prompt_token_ids);
            new_prefs[b] = reqs[b]->prompt_len();
        }
    }
    std::vector<std::vector<int32_t>> drafts;
    for (int b = 0; b < B; ++b) {
        reqs[b]->tp4_kv_valid_len = std::max(reqs[b]->tp4_kv_valid_len, reqs[b]->prompt_len());
    }
    if (has_dflash_) {
        for (int b0 = 0; b0 < B; b0 += 64) {
            int b1 = std::min(B, b0 + 64);
            std::vector<GenerationRequest*> sub_reqs(reqs.begin() + b0, reqs.begin() + b1);
            std::vector<int32_t> sub_toks(first_toks.begin() + b0, first_toks.begin() + b1);
            std::vector<int> sub_prefs(new_prefs.begin() + b0, new_prefs.begin() + b1);
            std::vector<std::vector<int32_t>> sub_drafts;
            run_dflash_draft_batch(sub_reqs, sub_toks, sub_prefs, sub_drafts);
            for (auto& d : sub_drafts) drafts.push_back(std::move(d));
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (int b = 0; b < B; ++b) {
        StepOutput so;
        so.next_token_ids = {first_toks[b]};
        so.accepted_count = 1;
        so.step_ms = ms;
        if (b < static_cast<int>(drafts.size()) && drafts[b].size() == 7) {
            so.draft_next_tokens = std::move(drafts[b]);
        }
        out.emplace(reqs[b]->request_id, std::move(so));
    }
    return out;
}

void MiMoV2ModelPackage::capture_or_launch_verify_graph(int B, int head_mode) {
    const int M = B * 8;
    const int key = B * 4 + head_mode;
    auto& slot = verify_graphs_[key];
    auto emit_body = [&](int r_only) {
        const int r0 = (r_only >= 0) ? r_only : 0;
        const int r1 = (r_only >= 0) ? (r_only + 1) : 4;
        const int ns = M * TOPK;
        const int m_blk = (M <= 256) ? 16 : (M <= 1024 ? 32 : 64);
        const int max_t = std::min(ns, NUM_EXPERTS + ns / m_blk + 1);
        for (int r = r0; r < r1; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, M, H_DIM, st);
            bool pend_dense = false, pend_moe = false, pend_moe_down = false;
            const bool use_persistent_b = (M <= 16);
            // HUGE MI325X SPEEDUP: for M >= 64 (bs >= 8), hipBLASLt FP8 QKV/O-proj + mimo_prefill_ar FP8 RS+AG
            // runs 2.6x faster than xgpu_o W8A8 & 1.5x faster than moear_qkv (cuts ~10.6ms off bs=64 -> ~22-24ms/step!).
            const bool use_fp8_hi = (M >= 64);
            const int pf_ar_wgs = (M <= 128) ? 32 : 64;
            for (int lid = 0; lid < NUM_LAYERS; ++lid) {
                const bool is_dense = (lid == 0);
                const bool is_swa = (hybrid_pattern_[lid] == 1);
                const int nkv = is_swa ? NKV_SWA_TP4 : NKV_FULL_TP4;
                const bool has_pending_ar = (pend_dense || pend_moe || pend_moe_down);
                const int prev_aux_slot = (lid > 0) ? aux_slot_for_layer(lid - 1) : -1;
                const auto& lw = g.layers[lid];
                uint16_t* kc = is_swa ? g.k_swa[swa_layer_map_[lid]] : g.k_full[full_layer_map_[lid]];
                uint16_t* vc = is_swa ? g.v_swa[swa_layer_map_[lid]] : g.v_full[full_layer_map_[lid]];

                const bool fuse_swa = (use_persistent_b && is_swa);
                if (use_fp8_hi) {
                    if (has_pending_ar) {
                        rt::PrefillArParams pf{};
                        for (int q = 0; q < 4; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
                        pf.x = pend_dense ? g.dense_out : g.moe_out_buf;
                        pf.out = g.norm_buf; pf.resid = g.resid_a; pf.out_resid = g.resid_b; pf.gamma = lw.in_norm;
                        pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = 4; pf.numel = M * H_DIM;
                        pf.mode = 2; pf.grid_wgs = pf_ar_wgs; pf.hidden = H_DIM; pf.eps = EPS; pf.fused_op = 2;
                        if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("graph fp8_hi moear failed");
                    } else {
                        (void)hipMemcpyAsync(g.resid_b, g.resid_a, static_cast<size_t>(M) * H_DIM * 2, hipMemcpyDeviceToDevice, st);
                        gpu::rmsnorm_bf16(g.resid_b, lw.in_norm, g.norm_buf, M, H_DIM, EPS, st);
                    }
                    if (prev_aux_slot >= 0) gpu::capture_aux_slot(g.resid_b, g.aux_cat, prev_aux_slot, M, H_DIM, st);
                    gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M, lw.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 lw.wq_fp8, lw.wq_fp8_s, g.pf_qkv, st) != 0) {
                        throw std::runtime_error("graph fp8_hi qkv failed");
                    }
                    if (aql_->launch_rope_kv(
                            g.pf_qkv, g.dyn_pos, is_swa ? g.cs_swa : g.cs_full, g.dyn_loc,
                            g.q_buf, kc, vc, M, NQ_TP4, nkv, 64,
                            static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                            v_scale_, 1, st) != 0) {
                        throw std::runtime_error("graph fp8_hi rope_kv failed");
                    }
                } else {
                    rt::MoearQkvParams mq{};
                    for (int p = 0; p < 4; ++p) mq.ipc[p] = mq_ipc_ptrs_[p];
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
                    mq.locations = g.dyn_loc; mq.q_out = g.q_buf; mq.k_cache = kc; mq.v_cache = vc; mq.ctl = g.mq_ctl;
                    mq.k_stride0 = nkv * HEAD_DIM; mq.v_stride0 = nkv * V_HEAD_DIM;
                    mq.rank = r; mq.tp = 4; mq.M = M; mq.num_q_heads = NQ_TP4; mq.num_kv_heads = nkv;
                    mq.cos_sin_bf16 = 1; mq.eps = EPS; mq.v_scale = v_scale_;
                    if (fuse_swa) {
                        mq.swa_out = g.attn_out; mq.swa_qo_indptr = g.dyn_q_offsets;
                        mq.swa_kv_indptr = g.dyn_swa_offsets; mq.swa_kv_indices = g.dyn_swa_slots;
                        mq.swa_sinks = lw.sink; mq.swa_bs = B; mq.swa_max_q_len = 8;
                        mq.swa_window = sliding_window_; mq.swa_sink_bf16 = 1;
                        mq.swa_append_extend_kv = 0; mq.swa_sm_scale = SM_SCALE_TARGET; mq.swa_mode = 1;
                    }
                    if (aql_->launch_moear_qkv(mq, st) != 0) throw std::runtime_error("graph moear_qkv failed");
                    if (prev_aux_slot >= 0) gpu::capture_aux_slot(g.resid_b, g.aux_cat, prev_aux_slot, M, H_DIM, st);
                }

                if (!fuse_swa) {
                    rt::VerifyAttnParams va{};
                    va.q = g.q_buf; va.k_cache = kc; va.v_cache = vc;
                    va.qo_indptr = g.dyn_q_offsets;
                    va.kv_indptr = is_swa ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                    va.kv_indices = is_swa ? g.dyn_swa_slots : g.dyn_kv_slots;
                    va.cache_loc = g.dyn_loc_i32;
                    va.sinks = is_swa ? lw.sink : nullptr;
                    va.out = g.attn_out;
                    va.part_o = g.va_part_o; va.part_ml = g.va_part_ml;
                    va.k_stride0 = nkv * HEAD_DIM; va.v_stride0 = nkv * V_HEAD_DIM;
                    va.bs = B; va.max_q_len = 8; va.nq = NQ_TP4; va.nkv = nkv;
                    va.sliding_window = is_swa ? sliding_window_ : -1;
                    va.num_splits = is_swa ? 1 : (B <= 4 ? 152 : 304);
                    va.sink_bf16 = 1; va.append_extend_kv = 0; va.d_qk = HEAD_DIM; va.is_causal = 1;
                    va.sm_scale = SM_SCALE_TARGET; va.k_scale_val = 1.0f; va.v_scale_val = 1.0f;
                    va.done_cnt = (B <= 4) ? g.va_done_cnt : nullptr;
                    if (aql_->launch_verify_attn(va, st) != 0) throw std::runtime_error("graph verify_attn failed");
                }

                if (!is_dense && use_persistent_b) {
                    rt::PersistentLayerParams pl{};
                    for (int p = 0; p < 4; ++p) pl.ipc[p] = xo_ipc_ptrs_[p];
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
                    pl.rank = r; pl.tp = 4; pl.M = M; pl.eps = EPS; pl.router_packed = 1;
                    if (aql_->launch_persistent_layer(pl, st) != 0) throw std::runtime_error("graph persistent_layer failed");
                    pend_dense = false; pend_moe = false; pend_moe_down = true;
                } else {
                    if (use_fp8_hi) {
                        gpu::quant_per_token_fp8_fnuz(g.attn_out, g.pf_x_fp8, g.pf_x_fp8_s, M, 2048, st);
                        if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, 2048, g.pf_x_fp8, g.pf_x_fp8_s,
                                                     lw.wo_fp8, lw.wo_fp8_s, g.pf_o_tmp, st) != 0) {
                            throw std::runtime_error("graph fp8_hi o_proj failed");
                        }
                        rt::PrefillArParams pf{};
                        for (int q = 0; q < 4; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
                        pf.x = g.pf_o_tmp; pf.out = g.norm_buf; pf.resid = g.resid_b; pf.out_resid = g.resid_a;
                        pf.gamma = lw.post_norm; pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = 4; pf.numel = M * H_DIM;
                        pf.mode = 2; pf.grid_wgs = pf_ar_wgs; pf.hidden = H_DIM; pf.eps = EPS; pf.fused_op = 2;
                        if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("graph fp8_hi o_ar failed");
                    } else {
                        rt::XgpuOParams xo{};
                        for (int p = 0; p < 4; ++p) xo.ipc[p] = xo_ipc_ptrs_[p];
                        xo.attn_out = g.attn_out; xo.w_pack = lw.wo_p; xo.w_scale = lw.wo_s;
                        xo.resid = g.resid_b; xo.gamma = lw.post_norm; xo.res_out = g.resid_a; xo.norm_out = g.norm_buf;
                        xo.ss_buf = g.xo_ss_buf; xo.ss_tag = g.xo_ss_tag; xo.ctl = g.xo_ctl;
                        xo.rank = r; xo.tp = 4; xo.M = M; xo.eps = EPS;
                        if (aql_->launch_xgpu_o(xo, st) != 0) throw std::runtime_error("graph xgpu_o failed");
                    }

                    if (is_dense) {
                        if (M <= 144) {
                            rt::DenseMlpParams dm{g.norm_buf, lw.w13_p, lw.s13, lw.w2_p, lw.s2,
                                                  g.dm_xq, g.dm_xs, g.dm_inter, g.dm_aq, g.dm_as, g.dense_out, M};
                            if (aql_->launch_dense_mlp(dm, st) != 0) throw std::runtime_error("graph dense_mlp failed");
                        } else {
                            gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, M, H_DIM, st);
                            if (aql_->gemm_fp8_scaled_nt(r, M, 8192, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                         lw.gu_fp8, lw.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
                                gpu::gemm_bf16_nt(aql_->blas(r), M, 8192, H_DIM, g.norm_buf, lw.gu_bf16, g.dense_gu_tmp);
                            }
                            gpu::silu_mul_bf16(g.dense_gu_tmp, g.dense_act_tmp, M, 4096, st);
                            gpu::quant_per_token_fp8_fnuz(g.dense_act_tmp, g.pf_x_fp8, g.pf_x_fp8_s, M, 4096, st);
                            if (aql_->gemm_fp8_scaled_nt(r, M, H_DIM, 4096, g.pf_x_fp8, g.pf_x_fp8_s,
                                                         lw.dn_fp8, lw.dn_fp8_s, g.dense_out, st) != 0) {
                                gpu::gemm_bf16_nt(aql_->blas(r), M, H_DIM, 4096, g.dense_act_tmp, lw.dn_bf16, g.dense_out);
                            }
                        }
                        pend_dense = true; pend_moe = false; pend_moe_down = false;
                    } else {
                        rt::V17MoeParams v17{};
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
                        if (aql_->launch_moe_v17(v17, st) != 0) throw std::runtime_error("graph moe_v17 failed");
                        pend_dense = false; pend_moe = true; pend_moe_down = false;
                    }
                }
            }
            if (pend_moe_down) {
                gpu::moe_topk8_reduce_bf16(g.moe_down_buf, g.moe_ids, g.moe_out_buf, M, H_DIM, st);
            }
            const int ar_wgs = (M <= 16) ? 16 : (M <= 128 ? 32 : 64);
            rt::PrefillArParams pf{};
            for (int q = 0; q < 4; ++q) pf.ipc[q] = pfar_ipc_ptrs_[q];
            pf.x = g.moe_out_buf; pf.out = g.resid_a; pf.resid = g.resid_a; pf.out_resid = g.resid_a;
            pf.ctl = g.pfar_ctl; pf.rank = r; pf.tp = 4; pf.numel = M * H_DIM;
            pf.mode = 0; pf.grid_wgs = ar_wgs; pf.hidden = H_DIM; pf.eps = EPS; pf.fused_op = 1;
            if (aql_->launch_prefill_ar(pf, st) != 0) throw std::runtime_error("graph final prefill_ar failed");
            const int final_aux = aux_slot_for_layer(NUM_LAYERS - 1);
            if (final_aux >= 0) gpu::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M, H_DIM, st);
            if (head_mode == 1) {
                gpu::rmsnorm_bf16(g.resid_a, g.final_norm, g.norm_buf, M, H_DIM, EPS, st);
                if (M <= 64) {
                    rt::DraftHeadParams vhp{};
                    for (int p = 0; p < 4; ++p) vhp.ipc[p] = vdh_ipc_ptrs_[p];
                    vhp.hidden = g.norm_buf; vhp.select_index = nullptr;
                    vhp.w_pack = g.lm_bf16_pack; vhp.w_scale = nullptr;
                    vhp.part = g.vdh_part; vhp.topk_index = g.batch_df_next; vhp.ctl = g.vdh_ctl;
                    vhp.shard_rows = g.shard_rows; vhp.nvb = g.nvb; vhp.nvalid = g.shard_rows;
                    vhp.rank = r; vhp.tp = 4; vhp.bs = M; vhp.topk = 1;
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
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            const auto& l0 = g.layers[0];
            const auto& l1 = g.layers[1];
            if (M >= 64) {
                (void)aql_->gemm_fp8_scaled_nt(r, M, l0.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l0.wq_fp8, l0.wq_fp8_s, g.pf_qkv, st);
                (void)aql_->gemm_fp8_scaled_nt(r, M, l1.n_qkv_loc, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l1.wq_fp8, l1.wq_fp8_s, g.pf_qkv, st);
                (void)aql_->gemm_fp8_scaled_nt(r, M, H_DIM, 2048, g.pf_x_fp8, g.pf_x_fp8_s, l0.wo_fp8, l0.wo_fp8_s, g.pf_o_tmp, st);
            }
            if (M > 144) {
                (void)aql_->gemm_fp8_scaled_nt(r, M, 8192, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l0.gu_fp8, l0.gu_fp8_s, g.dense_gu_tmp, st);
                (void)aql_->gemm_fp8_scaled_nt(r, M, H_DIM, 4096, g.pf_x_fp8, g.pf_x_fp8_s, l0.dn_fp8, l0.dn_fp8_s, g.dense_out, st);
            }
            if (head_mode == 2 || (head_mode == 1 && M > 64)) {
                gpu::gemm_bf16_to_f32_nt(aql_->blas(r), M, g.shard_rows, H_DIM, g.norm_buf, g.lm_bf16, g.lm_logits_shard);
            }
            (void)hipStreamSynchronize(st);
        }
        bool ok = true;
        for (int r = 0; r < 4; ++r) {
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
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        (void)hipGraphLaunch(slot.exec[r], aql_->stream(r));
    }
}

void MiMoV2ModelPackage::capture_or_launch_draft_graph(int B) {
    const int M_tot = B * 8;
    const int n_sel = B * 7;
    auto& slot = draft_graphs_[B];
    auto emit_body = [&](int r_only) {
        const int r0 = (r_only >= 0) ? r_only : 0;
        const int r1 = (r_only >= 0) ? (r_only + 1) : 4;
        for (int r = r0; r < r1; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.df_emb, M_tot, H_DIM, st);
            gpu::rmsnorm_bf16(g.df_emb, g.df_layers[0].in_norm, g.df_h, M_tot, H_DIM, EPS, st);
            for (int di = 0; di < 5; ++di) {
                const auto& dl = g.df_layers[di];
                if (M_tot <= 16) {
                    rt::DraftQkvArgs dqkv{};
                    dqkv.x = g.df_h; dqkv.w_pack = dl.qkv_p; dqkv.q_weight = dl.q_norm; dqkv.k_weight = dl.k_norm;
                    dqkv.cos_sin_cache = g.cs_swa; dqkv.positions = g.batch_df_pos; dqkv.kv_loc = g.batch_df_loc;
                    dqkv.q_out = g.df_q; dqkv.k_cache = g.df_k[di]; dqkv.v_cache = g.df_v[di];
                    dqkv.head_buf = g.xo_qkv_head_buf; dqkv.cnt = g.xo_qkv_cnt;
                    dqkv.M = M_tot; dqkv.NHQ = 16; dqkv.NHK = 2; dqkv.rotary_dim = 64; dqkv.eps = EPS;
                    dqkv.q_stride_tok = 16 * 128; dqkv.q_stride_head = 128;
                    dqkv.k_stride_tok = 2 * 128; dqkv.k_stride_head = 128;
                    dqkv.v_stride_tok = 2 * 128; dqkv.v_stride_head = 128;
                    dqkv.bf16_table = 1; dqkv.pos_i64 = 1; dqkv.loc_i64 = 1;
                    if (aql_->launch_draft_qkv_rope_kv(dqkv, st) != 0) throw std::runtime_error("graph draft_qkv failed");
                } else {
                    gpu::quant_per_token_fp8_fnuz(g.df_h, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, 2560, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.qkv_fp8, dl.qkv_fp8_s, g.df_qkv_tmp, st) != 0) {
                        throw std::runtime_error("graph dflash qkv fp8 failed");
                    }
                    gpu::dflash_qkv_norm_rope_kv(
                        g.df_qkv_tmp, dl.q_norm, dl.k_norm, g.cs_swa,
                        g.batch_df_pos, g.batch_df_loc, g.df_q, g.df_k[di], g.df_v[di],
                        M_tot, 16, 2, EPS, 1.0f, st);
                }
                rt::VerifyAttnParams dva{};
                dva.q = g.df_q; dva.k_cache = g.df_k[di]; dva.v_cache = g.df_v[di];
                dva.qo_indptr = g.dyn_q_offsets; dva.kv_indptr = g.dyn_kv_offsets; dva.kv_indices = g.dyn_kv_slots;
                dva.cache_loc = g.batch_df_loc_i32; dva.sinks = dl.sink; dva.out = g.df_attn;
                dva.part_o = g.va_part_o; dva.part_ml = g.va_part_ml;
                dva.k_stride0 = 2 * 128; dva.v_stride0 = 2 * 128;
                dva.bs = B; dva.max_q_len = 8; dva.nq = 16; dva.nkv = 2; dva.sliding_window = -1;
                dva.num_splits = (B == 1) ? 33 : (B <= 4 ? B * 17 : (B <= 8 ? B * 9 : 304));
                dva.sink_bf16 = 1; dva.append_extend_kv = 1; dva.d_qk = 128; dva.is_causal = 0;
                dva.sm_scale = SM_SCALE_DFLASH; dva.k_scale_val = 1.0f; dva.v_scale_val = 1.0f;
                dva.done_cnt = (B <= 4) ? g.va_done_cnt : nullptr;
                if (aql_->launch_verify_attn(dva, st) != 0) throw std::runtime_error("graph dflash verify_attn failed");

                if (M_tot >= 64) {
                    gpu::quant_per_token_fp8_fnuz(g.df_attn, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, 2048, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, H_DIM, 2048, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.o_fp8, dl.o_fp8_s, g.pf_o_tmp, st) != 0) {
                        throw std::runtime_error("graph dflash o_proj fp8 failed");
                    }
                    rt::PrefillArParams po{};
                    for (int q = 0; q < 4; ++q) po.ipc[q] = pfar_ipc_ptrs_[q];
                    po.x = g.pf_o_tmp; po.out = g.df_h; po.resid = g.df_emb; po.out_resid = g.df_res;
                    po.gamma = dl.post_norm; po.ctl = g.pfar_ctl; po.rank = r; po.tp = 4; po.numel = M_tot * H_DIM;
                    po.mode = 2; po.grid_wgs = (M_tot <= 128) ? 32 : 64; po.hidden = H_DIM; po.eps = EPS; po.fused_op = 2;
                    if (aql_->launch_prefill_ar(po, st) != 0) throw std::runtime_error("graph dflash o_ar failed");
                } else {
                    rt::XgpuOParams dxo{};
                    for (int p = 0; p < 4; ++p) dxo.ipc[p] = xo_ipc_ptrs_[p];
                    dxo.attn_out = g.df_attn; dxo.w_pack = dl.o_p; dxo.w_scale = dl.o_s;
                    dxo.resid = g.df_emb; dxo.gamma = dl.post_norm; dxo.res_out = g.df_res; dxo.norm_out = g.df_h;
                    dxo.ss_buf = g.xo_ss_buf; dxo.ss_tag = g.xo_ss_tag; dxo.ctl = g.xo_ctl;
                    dxo.rank = r; dxo.tp = 4; dxo.M = M_tot; dxo.eps = EPS;
                    if (aql_->launch_xgpu_o(dxo, st) != 0) throw std::runtime_error("graph dflash xgpu_o failed");
                }

                const bool has_next = (di < 4);
                if (M_tot <= 64) {
                    rt::DraftMlpFp8Params dfm{};
                    for (int p = 0; p < 4; ++p) dfm.ipc[p] = xo_ipc_ptrs_[p];
                    dfm.x = g.df_h; dfm.w13_pack = dl.w13_p; dfm.s13 = dl.s13; dfm.w2_pack = dl.w2_p; dfm.s2 = dl.s2;
                    dfm.resid = g.df_res; dfm.gamma = has_next ? g.df_layers[di + 1].in_norm : nullptr;
                    dfm.res_out = g.df_emb; dfm.norm_out = has_next ? g.df_h : nullptr;
                    dfm.xq = g.dfm_xq; dfm.xs = g.dfm_xs; dfm.inter = g.dfm_inter; dfm.aq = g.dfm_aq; dfm.as_ = g.dfm_as;
                    dfm.rdy_x = g.dfm_rdy_x; dfm.rdy_inter = g.dfm_rdy_inter; dfm.rdy_a = g.dfm_rdy_a;
                    dfm.ss_buf = g.xo_ss_buf; dfm.ss_tag = g.xo_ss_tag; dfm.ctl = g.xo_ctl;
                    dfm.rank = r; dfm.tp = 4; dfm.M = M_tot; dfm.eps = EPS;
                    if (aql_->launch_draft_mlp_fp8(dfm, st) != 0) throw std::runtime_error("graph draft_mlp_fp8 failed");
                } else {
                    gpu::quant_per_token_fp8_fnuz(g.df_h, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, 8192, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.gu_fp8, dl.gu_fp8_s, g.dense_gu_tmp, st) != 0) {
                        throw std::runtime_error("graph dflash gu fp8 failed");
                    }
                    gpu::silu_mul_bf16(g.dense_gu_tmp, g.dense_act_tmp, M_tot, 4096, st);
                    gpu::quant_per_token_fp8_fnuz(g.dense_act_tmp, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, 4096, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_tot, H_DIM, 4096, g.pf_x_fp8, g.pf_x_fp8_s,
                                                 dl.dn_fp8, dl.dn_fp8_s, g.pf_o_tmp, st) != 0) {
                        throw std::runtime_error("graph dflash dn fp8 failed");
                    }
                    rt::PrefillArParams p{};
                    for (int q = 0; q < 4; ++q) p.ipc[q] = pfar_ipc_ptrs_[q];
                    p.x = g.pf_o_tmp; p.out = has_next ? g.df_h : g.df_emb;
                    p.resid = g.df_res; p.out_resid = g.df_emb;
                    p.gamma = has_next ? g.df_layers[di + 1].in_norm : nullptr;
                    p.ctl = g.pfar_ctl; p.rank = r; p.tp = 4; p.numel = M_tot * H_DIM;
                    p.mode = 2; p.grid_wgs = (M_tot <= 128) ? 32 : 64; p.hidden = H_DIM; p.eps = EPS; p.fused_op = has_next ? 2 : 1;
                    if (aql_->launch_prefill_ar(p, st) != 0) throw std::runtime_error("graph dflash prefill_ar failed");
                }
            }
            gpu::rmsnorm_bf16(g.df_emb, g.df_norm, g.df_h, M_tot, H_DIM, EPS, st);
            if (n_sel <= 96) {
                rt::DraftHeadParams dhp{};
                for (int p = 0; p < 4; ++p) dhp.ipc[p] = dh_ipc_ptrs_[p];
                dhp.hidden = g.df_h; dhp.select_index = g.batch_df_sel_idx;
                dhp.w_pack = g.lm_i8_pack; dhp.w_scale = g.lm_i8_scale;
                dhp.part = g.dh_part; dhp.topk_index = g.batch_df_next; dhp.ctl = g.dh_ctl;
                dhp.shard_rows = g.shard_rows; dhp.nvb = g.nvb; dhp.nvalid = g.shard_rows;
                dhp.rank = r; dhp.tp = 4; dhp.bs = n_sel; dhp.topk = 1;
                if (aql_->launch_draft_head(dhp, st) != 0) throw std::runtime_error("graph draft_head failed");
            } else {
                gpu::quant_per_token_fp8_fnuz(g.df_h, g.pf_x_fp8, g.pf_x_fp8_s, M_tot, H_DIM, st);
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
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                auto& g = gpus_[r];
                const auto& dl = g.df_layers[0];
                (void)aql_->gemm_fp8_scaled_nt(r, M_tot, 2560, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, dl.qkv_fp8, dl.qkv_fp8_s, g.df_qkv_tmp, st);
                if (M_tot >= 64) {
                    (void)aql_->gemm_fp8_scaled_nt(r, M_tot, H_DIM, 2048, g.pf_x_fp8, g.pf_x_fp8_s, dl.o_fp8, dl.o_fp8_s, g.pf_o_tmp, st);
                }
                if (M_tot > 64) {
                    (void)aql_->gemm_fp8_scaled_nt(r, M_tot, 8192, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, dl.gu_fp8, dl.gu_fp8_s, g.dense_gu_tmp, st);
                    (void)aql_->gemm_fp8_scaled_nt(r, M_tot, H_DIM, 4096, g.pf_x_fp8, g.pf_x_fp8_s, dl.dn_fp8, dl.dn_fp8_s, g.pf_o_tmp, st);
                }
                if (n_sel > 96) {
                    (void)aql_->gemm_fp8_scaled_nt(r, M_tot, g.shard_rows, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, g.lm_fp8, g.lm_fp8_s, g.lm_bf16_logits, st);
                }
                (void)hipStreamSynchronize(st);
            }
        }
        bool ok = true;
        for (int r = 0; r < 4; ++r) {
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
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < 4; ++r) {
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
    std::vector<std::vector<int32_t>>& out_drafts) {
    const int B = static_cast<int>(reqs.size());
    out_drafts.assign(static_cast<size_t>(B), {});
    if (!has_dflash_ || B <= 0 || B > 64) return;

    const int B_pad = pick_graph_bucket(B);
    const int M_tot = B_pad * 8;
    std::vector<int64_t> h_tids(M_tot, MASK_TOKEN_ID), h_pos(M_tot, 0), h_loc(M_tot, 0);
    std::vector<int32_t> h_loc32(M_tot, 0), h_q_offs(B_pad + 1, 0), h_kv_offs(B_pad + 1, 0), h_kv_slots;
    std::vector<int32_t> h_sel(B_pad * 7, 0);

    for (int b = 0; b < B; ++b) {
        auto* req = reqs[b];
        const int pref = new_prefix_lens[b];
        if (static_cast<int>(req->kv_slot_ids.size()) < pref + 8) return;
        h_kv_slots.insert(h_kv_slots.end(), req->kv_slot_ids.begin(), req->kv_slot_ids.begin() + pref);
        h_kv_offs[b + 1] = static_cast<int32_t>(h_kv_slots.size());
        h_q_offs[b + 1] = (b + 1) * 8;

        h_tids[b * 8 + 0] = bonus_tokens[b];
        for (int j = 1; j < 8; ++j) h_tids[b * 8 + j] = MASK_TOKEN_ID;
        for (int j = 0; j < 8; ++j) {
            h_pos[b * 8 + j] = pref + j;
            h_loc[b * 8 + j] = req->kv_slot_ids[pref + j];
            h_loc32[b * 8 + j] = req->kv_slot_ids[pref + j];
        }
        for (int j = 0; j < 7; ++j) h_sel[b * 7 + j] = b * 8 + j + 1;
    }
    // Dummy pad requests [B..B_pad) safely write to reserved dummy slot 0 with 0 prefix KV!
    for (int b = B; b < B_pad; ++b) {
        h_kv_offs[b + 1] = h_kv_offs[b];
        h_q_offs[b + 1] = (b + 1) * 8;
        for (int j = 0; j < 7; ++j) h_sel[b * 7 + j] = b * 8 + j + 1;
    }

    for (int r = 0; r < 4; ++r) {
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

    capture_or_launch_draft_graph(B_pad);

    const int n_sel_pad = B_pad * 7;
    if (n_sel_pad <= 96) {
        std::vector<int64_t> h_next(B * 7, 0);
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        (void)hipSetDevice(0);
        (void)hipMemcpy(h_next.data(), gpus_[0].batch_df_next, B * 7 * sizeof(int64_t), hipMemcpyDeviceToHost);
        for (int b = 0; b < B; ++b) {
            out_drafts[b].resize(7);
            for (int j = 0; j < 7; ++j) out_drafts[b][j] = static_cast<int32_t>(h_next[b * 7 + j]);
        }
    } else {
        // Ultra-fast 4-GPU argmax merge (only 2 KB per GPU -> ~15 us total!)
        std::vector<float> av[4];
        std::vector<int32_t> ai[4];
        for (int r = 0; r < 4; ++r) {
            av[r].resize(B * 8);
            ai[r].resize(B * 8);
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipMemcpyAsync(av[r].data(), gpus_[r].argmax_vals, B * 8 * sizeof(float), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(ai[r].data(), gpus_[r].argmax_ids, B * 8 * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }
        for (int b = 0; b < B; ++b) {
            out_drafts[b].resize(7);
            for (int j = 0; j < 7; ++j) {
                int row = b * 8 + j + 1;
                float bv = av[0][row]; int32_t bi = ai[0][row];
                for (int r = 1; r < 4; ++r) {
                    if (av[r][row] > bv || (av[r][row] == bv && ai[r][row] < bi)) { bv = av[r][row]; bi = ai[r][row]; }
                }
                out_drafts[b][j] = bi;
            }
        }
    }
}

// ============================================================================
// Dual-Topology Throughput Plane: Attention-DP4 + MoE-EP4 (bs >= min_bs .. 256)
// ============================================================================
void MiMoV2ModelPackage::capture_or_launch_dp4_verify_graph(int B_local_pad, int head_mode) {
    const int M_local = B_local_pad * 8;
    const int M_global = 4 * M_local;
    const int key = B_local_pad * 4 + head_mode;
    auto& slot = dp4_verify_graphs_[key];
    const int rmode = aql_->ep4_aid_routing_valid() ? 1 : 0;
    const int disp_grid = (M_local <= 32) ? 64 : 128;
    const int ep_ns = M_global * TOPK;
    const bool use_ep4_m64 = (M_global >= 512);
    const int ep_m_blk = (M_global <= 256) ? 16 : (use_ep4_m64 ? 64 : 32);
    const int ep_max_t = std::min(ep_ns, EP4_EXPERTS_PER_RANK + ep_ns / ep_m_blk + 1);
    auto emit_body = [&](int r_only) {
        const int r0 = (r_only >= 0) ? r_only : 0;
        const int r1 = (r_only >= 0) ? (r_only + 1) : 4;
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

                // 1) Fused [prev MLP residual add] + Input RMSNorm + Per-Token FP8 Quant (eliminates 2 kernels/layer!)
                if (lid == 0) {
                    gpu::rmsnorm_quant_fp8_fnuz(g.resid_a, lw.in_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
                } else {
                    const uint16_t* prev_mlp = (lid == 1) ? g.dp_o_out : g.ep4_local_out;
                    gpu::add_rmsnorm_quant_fp8_fnuz(prev_mlp, g.resid_a, lw.in_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
                    if (prev_aux >= 0) {
                        gpu::capture_aux_slot(g.resid_a, g.aux_cat, prev_aux, M_local, H_DIM, st);
                    }
                }

                // 2) Local full-head QKV GEMM (FP8 hipBLASLt, N=13568 full / 14848 SWA) + RoPE + DP4 KV store
                if (aql_->gemm_fp8_scaled_nt(r, M_local, lw.n_qkv_full, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                             lw.dp_wq_fp8, lw.dp_wq_fp8_s, g.dp_qkv, st) != 0) {
                    throw std::runtime_error("dp4 graph qkv fp8 failed");
                }
                if (aql_->launch_rope_kv(
                        g.dp_qkv, g.dyn_pos, is_swa ? g.cs_swa : g.cs_full, g.dyn_loc,
                        g.dp_q, kc, vc, M_local, NQ_DP4, nkv, 64,
                        static_cast<int64_t>(nkv) * HEAD_DIM, static_cast<int64_t>(nkv) * V_HEAD_DIM,
                        v_scale_, 1, st) != 0) {
                    throw std::runtime_error("dp4 graph rope_kv failed");
                }

                // 3) Local full-head Attention (nq=64, nkv=4 full / 8 SWA, B_local_pad sequences!)
                rt::VerifyAttnParams va{};
                va.q = g.dp_q; va.k_cache = kc; va.v_cache = vc;
                va.qo_indptr = g.dyn_q_offsets;
                va.kv_indptr = is_swa ? g.dyn_swa_offsets : g.dyn_kv_offsets;
                va.kv_indices = is_swa ? g.dyn_swa_slots : g.dyn_kv_slots;
                va.cache_loc = g.dyn_loc_i32;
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
                va.done_cnt = nullptr;  // Always 2-stage split-KV for nq=64 (never collides with TP4 done_cnt!)
                if (aql_->launch_verify_attn(va, st) != 0) throw std::runtime_error("dp4 graph verify_attn failed");

                // 4) Local full O-proj [M_local, 8192] x [4096, 8192]^T + Fused Residual Add + Post-Attn RMSNorm (ZERO AR!)
                gpu::quant_per_token_fp8_fnuz(g.dp_attn_out, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 8192, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 8192, g.dp_x_fp8, g.dp_x_fp8_s,
                                             lw.dp_wo_fp8, lw.dp_wo_fp8_s, g.dp_o_out, st) != 0) {
                    throw std::runtime_error("dp4 graph o_proj fp8 failed");
                }
                gpu::add_rmsnorm_bf16(g.dp_o_out, g.resid_a, lw.post_norm, g.norm_buf, M_local, H_DIM, EPS, st);

                // 5) Dense MLP (L0, 100% local — ZERO AR!) OR EP4 MoE (L1..47: router -> xGMI FP8 disp -> EP4 I=2048 -> xGMI comb)
                if (is_dense) {
                    gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_local, 32768, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                                 lw.dp_gu_fp8, lw.dp_gu_fp8_s, g.dp_dense_gu, st) != 0) {
                        throw std::runtime_error("dp4 graph dense gu fp8 failed");
                    }
                    gpu::silu_mul_bf16(g.dp_dense_gu, g.dp_dense_act, M_local, 16384, st);
                    gpu::quant_per_token_fp8_fnuz(g.dp_dense_act, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 16384, st);
                    if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s,
                                                 lw.dp_dn_fp8, lw.dp_dn_fp8_s, g.dp_o_out, st) != 0) {
                        throw std::runtime_error("dp4 graph dense dn fp8 failed");
                    }
                    // Leave dense output in g.dp_o_out -> fused into layer 1 add_rmsnorm_quant_fp8_fnuz!
                } else {
                    // 5a) Local MFMA router -> global expert IDs [0..255] + normalized top-8 weights for M_local rows
                    rt::V17MoeParams rp{};
                    rp.x = g.norm_buf; rp.router_w = lw.router_w; rp.router_bias = lw.router_b;
                    rp.ids = g.moe_ids; rp.tw = g.moe_tw; rp.router_part = g.moe_router_part;
                    rp.M = M_local; rp.with_router = 1; rp.ep_start = 0; rp.ep_end = 0;
                    if (aql_->launch_moe_router_only(rp, st) != 0) throw std::runtime_error("dp4 graph router failed");

                    // 5b) 4-GPU AID-localized 1-hop xGMI FP8 EP4 dispatch (auto-epoch=0 via local_bar[100]!)
                    rt::Ep4Params ep_d{};
                    ep_d.rank = r; ep_d.M_local = M_local; ep_d.epoch = 0u;
                    ep_d.routing_mode = rmode;
                    for (int q = 0; q < 4; ++q) ep_d.ipc[q] = aql_->ep4_ipcs()[q];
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

                    // 5c) Local EP4 I=2048 64-expert MXFP4 V17 MoE on M_global = 4 * M_local tokens!
                    rt::V17MoeParams v17{};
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
                    v17.ep_start = 0; v17.ep_end = 0;
                    v17.atomic_mode = use_ep4_m64 ? 3 : 0;
                    v17.acc_f32 = g.moe_v17_acc_f32;
                    if (aql_->launch_ep4_moe_v17(v17, st) != 0) throw std::runtime_error("dp4 graph ep4_moe_v17 failed");

                    // 5d) 4-GPU AID-localized 1-hop xGMI FP8 blk128 EP4 combine (auto-epoch=0 via local_bar[101]!)
                    rt::Ep4Params ep_c{};
                    ep_c.rank = r; ep_c.M_local = M_local; ep_c.epoch = 0u;
                    ep_c.routing_mode = rmode;
                    for (int q = 0; q < 4; ++q) ep_c.ipc[q] = aql_->ep4_ipcs()[q];
                    for (int x = 0; x < 8; ++x) ep_c.xcc_peer_map[x] = aql_->xcc_peer_map(r)[x];
                    ep_c.ep_y_in = g.ep4_y_out;
                    ep_c.y_local_out = g.ep4_local_out;
                    if (aql_->launch_ep4_combine_fp8(ep_c, disp_grid, st) != 0) {
                        throw std::runtime_error("dp4 graph ep4_combine_fp8 failed");
                    }
                    // Leave EP4 combine output in g.ep4_local_out -> fused into next layer's add_rmsnorm_quant_fp8_fnuz!
                }
            }

            // 6) Final L47 residual add + Final RMSNorm + aux capture + 100% LOCAL Full-Vocab LM-Head (ZERO TP4 AR!)
            gpu::add_rmsnorm_bf16(g.ep4_local_out, g.resid_a, g.final_norm, g.norm_buf, M_local, H_DIM, EPS, st);
            const int final_aux = aux_slot_for_layer(NUM_LAYERS - 1);
            if (final_aux >= 0) {
                gpu::capture_aux_slot(g.resid_a, g.aux_cat, final_aux, M_local, H_DIM, st);
            }
            if (head_mode == 1) {
                // Exact BF16->BF16 full-vocab GEMM (FP32 accumulate, 2x less logit HBM bandwidth than FP32!) + GPU argmax
                gpu::gemm_bf16_nt(aql_->blas(r), M_local, vocab_size_, H_DIM,
                                  g.norm_buf, g.dp_lm_bf16, g.dp_lm_logits_bf16);
                gpu::shard_argmax_bf16(g.dp_lm_logits_bf16, 0, vocab_size_, M_local,
                                       g.argmax_vals, g.argmax_ids, st);
            } else if (head_mode == 2) {
                // Exact BF16->FP32 full-vocab GEMM + single-GPU top-64 + full-vocab LSE!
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
        // Warmup hipBLASLt & rocBLAS heuristics outside graph capture
        for (int r = 0; r < 4; ++r) {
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
        for (int r = 0; r < 4; ++r) {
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
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        (void)hipGraphLaunch(slot.exec[r], aql_->stream(r));
    }
}

void MiMoV2ModelPackage::materialize_dp4_dflash_ctx_kv(int M_local, bool sync_after) {
    if (!has_dflash_ || M_local <= 0) return;
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        // 100% LOCAL fc [M_local, 20480] x [4096, 20480]^T -> hidden_norm -> flat_kv [M_local, 10240] (ZERO AR!)
        gpu::gemm_bf16_nt(aql_->blas(r), M_local, H_DIM, 5 * H_DIM, g.aux_cat, g.dp_df_fc_bf16, g.dp_o_out);
        gpu::rmsnorm_bf16(g.dp_o_out, g.df_hnorm, g.df_ctx_h, M_local, H_DIM, EPS, st);
        gpu::quant_per_token_fp8_fnuz(g.df_ctx_h, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, st);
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
        gpu::dflash_ctx_kv_scatter(
            g.dp_df_flat_kv, kn5, g.cs_swa, g.dyn_pos, g.dyn_loc, kc5, vc5,
            8 * 128, 8 * 128, M_local, EPS, DFLASH_V_SCALE, st, /*nkv=*/8);
    }
    if (sync_after) {
        for (int r = 0; r < 4; ++r) {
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
        const int r1 = (r_only >= 0) ? (r_only + 1) : 4;
        for (int r = r0; r < r1; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            auto& g = gpus_[r];
            gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.df_emb, M_local, H_DIM, st);
            gpu::rmsnorm_quant_fp8_fnuz(g.df_emb, g.df_layers[0].in_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
            // All 5 DFlash layers + LM-head run 100% LOCALLY per DP rank — ZERO cross-GPU communication!
            for (int di = 0; di < 5; ++di) {
                const auto& dl = g.df_layers[di];
                if (aql_->gemm_fp8_scaled_nt(r, M_local, 10240, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_qkv_fp8, dl.dp_qkv_fp8_s, g.dp_df_qkv_tmp, st) != 0) {
                    throw std::runtime_error("dp4 draft qkv fp8 failed");
                }
                gpu::dflash_qkv_norm_rope_kv(
                    g.dp_df_qkv_tmp, dl.q_norm, dl.k_norm, g.cs_swa,
                    g.batch_df_pos, g.batch_df_loc, g.dp_df_q, g.dp_df_k[di], g.dp_df_v[di],
                    M_local, NQ_DP4, 8, EPS, 1.0f, st);

                rt::VerifyAttnParams dva{};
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
                gpu::silu_mul_bf16(g.dp_dense_gu, g.dp_dense_act, M_local, 16384, st);
                gpu::quant_per_token_fp8_fnuz(g.dp_dense_act, g.dp_x_fp8, g.dp_x_fp8_s, M_local, 16384, st);
                if (aql_->gemm_fp8_scaled_nt(r, M_local, H_DIM, 16384, g.dp_x_fp8, g.dp_x_fp8_s,
                                             dl.dp_dn_fp8, dl.dp_dn_fp8_s, g.dp_o_out, st) != 0) {
                    throw std::runtime_error("dp4 draft dn fp8 failed");
                }
                const uint16_t* next_norm = (di < 4) ? g.df_layers[di + 1].in_norm : g.df_norm;
                gpu::add_rmsnorm_quant_fp8_fnuz(g.dp_o_out, g.df_emb, next_norm, g.dp_x_fp8, g.dp_x_fp8_s, M_local, H_DIM, EPS, st);
            }
            // Local full-vocab FP8 LM-head + local argmax (ZERO TP4 AR!)
            if (aql_->gemm_fp8_scaled_nt(r, M_local, vocab_size_, H_DIM, g.dp_x_fp8, g.dp_x_fp8_s,
                                         g.dp_lm_fp8, g.dp_lm_fp8_s, g.dp_lm_logits_bf16, st) != 0) {
                throw std::runtime_error("dp4 draft lm_head fp8 failed");
            }
            gpu::shard_argmax_bf16(g.dp_lm_logits_bf16, 0, vocab_size_, M_local,
                                   g.argmax_vals, g.argmax_ids, st);
        }
    };

    if (!slot.captured) {
        for (int r = 0; r < 4; ++r) {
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
        for (int r = 0; r < 4; ++r) {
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
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                if (slot.exec[r]) { (void)hipGraphExecDestroy(slot.exec[r]); slot.exec[r] = nullptr; }
                if (slot.graph[r]) { (void)hipGraphDestroy(slot.graph[r]); slot.graph[r] = nullptr; }
            }
            emit_body(-1);
            return;
        }
    }
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        (void)hipGraphLaunch(slot.exec[r], aql_->stream(r));
    }
}

void MiMoV2ModelPackage::run_dp4_dflash_draft_batch(
    const std::array<std::vector<GenerationRequest*>, 4>& rank_reqs,
    const std::array<std::vector<int32_t>, 4>& rank_bonus,
    const std::array<std::vector<int>, 4>& rank_new_prefs,
    int B_local_pad,
    std::array<std::vector<std::vector<int32_t>>, 4>& out_drafts) {
    const int M_local = B_local_pad * 8;
    for (int r = 0; r < 4; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        out_drafts[r].assign(static_cast<size_t>(Br), {});
        std::vector<int64_t> h_tids(M_local, MASK_TOKEN_ID), h_pos(M_local, 0), h_loc(M_local, 0);
        std::vector<int32_t> h_loc32(M_local, 0), h_q_offs(B_local_pad + 1, 0), h_kv_offs(B_local_pad + 1, 0), h_kv_slots;
        for (int b = 0; b < Br; ++b) {
            auto* req = rank_reqs[r][b];
            const int pref = rank_new_prefs[r][b];
            h_kv_slots.insert(h_kv_slots.end(), req->kv_slot_ids.begin(), req->kv_slot_ids.begin() + pref);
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

    std::array<std::vector<int32_t>, 4> ai;
    for (int r = 0; r < 4; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        if (Br <= 0) continue;
        ai[r].resize(Br * 8);
        (void)hipSetDevice(r);
        (void)hipMemcpyAsync(ai[r].data(), gpus_[r].argmax_ids, Br * 8 * sizeof(int32_t),
                             hipMemcpyDeviceToHost, aql_->stream(r));
    }
    for (int r = 0; r < 4; ++r) {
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
    auto t0 = std::chrono::steady_clock::now();
    const int B = static_cast<int>(reqs.size());
    ++dp4_ep4_steps_total_;

    // 1. Sticky balanced DP rank assignment: keep already-assigned requests on their DP rank;
    //    assign newly entering requests to the least-loaded DP rank (max DP4_MAX_LOCAL_B per rank!).
    std::array<std::vector<GenerationRequest*>, 4> rank_reqs;
    std::vector<GenerationRequest*> unassigned;
    for (auto* req : reqs) {
        if (req->dp_rank >= 0 && req->dp_rank < 4 &&
            static_cast<int>(rank_reqs[req->dp_rank].size()) < DP4_MAX_LOCAL_B) {
            rank_reqs[req->dp_rank].push_back(req);
        } else {
            // If a rank overflowed (rare edge case) or unassigned, re-assign cleanly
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
        for (int r = 1; r < 4; ++r) {
            if (rank_reqs[r].size() < rank_reqs[best_r].size()) best_r = r;
        }
        req->dp_rank = best_r;
        req->dp4_kv_valid_len = 0;
        rank_reqs[best_r].push_back(req);
    }

    // 2. Seamless TP4 -> DP4 KV hot-switch (P2P xGMI head gather for any newly entering requests!)
    ensure_kv_on_dp4(reqs);

    int max_br = 1;
    for (int r = 0; r < 4; ++r) max_br = std::max(max_br, static_cast<int>(rank_reqs[r].size()));
    const int B_local_pad = pick_graph_bucket(max_br);
    const int M_local = B_local_pad * 8;

    bool all_greedy_no_pen = true;
    bool any_penalties = false;
    for (auto* req : reqs) {
        const bool has_pen = (req->sampling.repetition_penalty != 1.0f ||
                              req->sampling.presence_penalty != 0.0f ||
                              req->sampling.frequency_penalty != 0.0f);
        if (has_pen) any_penalties = true;
        if (!req->sampling.is_greedy() || has_pen) all_greedy_no_pen = false;
    }
    const int head_mode = all_greedy_no_pen ? 1 : (!any_penalties ? 2 : 0);

    std::array<std::vector<std::array<int32_t, 7>>, 4> rank_draft_cands;
    for (int r = 0; r < 4; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        rank_draft_cands[r].resize(Br);
        std::vector<int64_t> h_tids(M_local, MASK_TOKEN_ID), h_pos(M_local, 0), h_loc(M_local, 0);
        std::vector<int32_t> h_loc32(M_local, 0);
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
            const bool hd = (req->pending_draft_tokens.size() == 7);
            h_tids[b * 8 + 0] = req->output_token_ids.back();
            for (int j = 0; j < 7; ++j) {
                int32_t dt = hd ? req->pending_draft_tokens[j] : static_cast<int32_t>(MASK_TOKEN_ID);
                rank_draft_cands[r][b][j] = dt;
                h_tids[b * 8 + 1 + j] = dt;
            }
            for (int j = 0; j < 8; ++j) {
                h_pos[b * 8 + j] = pref + j;
                h_loc[b * 8 + j] = req->kv_slot_ids[pref + j];
                h_loc32[b * 8 + j] = req->kv_slot_ids[pref + j];
            }
            int total_kv_b = pref + 8;
            kv_slots_flat.insert(kv_slots_flat.end(), req->kv_slot_ids.begin(), req->kv_slot_ids.begin() + total_kv_b);
            kv_offs[b + 1] = static_cast<int32_t>(kv_slots_flat.size());
            int swa_start = std::max(0, pref - sliding_window_);
            swa_slots_flat.insert(swa_slots_flat.end(),
                                  req->kv_slot_ids.begin() + swa_start,
                                  req->kv_slot_ids.begin() + total_kv_b);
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
        // Dummy pad requests [Br..B_local_pad) safely reference reserved slot 0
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

    // 3. Fire 4-GPU HIP-Graph Replay of Attention-DP4 + MoE-EP4 (48 layers + local LM-Head)!
    auto t_ver0 = std::chrono::steady_clock::now();
    capture_or_launch_dp4_verify_graph(B_local_pad, head_mode);
    std::array<std::vector<std::vector<int32_t>>, 4> rank_accepted;
    std::array<std::vector<int32_t>, 4> rank_bonus;
    std::array<std::vector<int>, 4> rank_new_prefs;
    std::array<std::vector<int64_t>, 4> rank_ctx_pos, rank_ctx_loc;
    for (int r = 0; r < 4; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        rank_accepted[r].resize(Br);
        rank_bonus[r].assign(Br, 0);
        rank_new_prefs[r].assign(Br, 0);
        rank_ctx_pos[r].assign(M_local, 0);
        rank_ctx_loc[r].assign(M_local, -1);
    }

    if (head_mode == 1) {
        std::array<std::vector<int32_t>, 4> preds;
        for (int r = 0; r < 4; ++r) {
            const int Br = static_cast<int>(rank_reqs[r].size());
            if (Br <= 0) continue;
            preds[r].resize(Br * 8);
            (void)hipSetDevice(r);
            (void)hipMemcpyAsync(preds[r].data(), gpus_[r].argmax_ids, Br * 8 * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, aql_->stream(r));
        }
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
            const int Br = static_cast<int>(rank_reqs[r].size());
            for (int b = 0; b < Br; ++b) {
                auto* req = rank_reqs[r][b];
                std::vector<int32_t> acc;
                acc.reserve(8);
                const bool hd = (req->pending_draft_tokens.size() == 7);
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
        std::array<std::vector<float>, 4> s_vals, s_stats;
        std::array<std::vector<int32_t>, 4> s_ids;
        for (int r = 0; r < 4; ++r) {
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
        for (int r = 0; r < 4; ++r) {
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

        for (int r = 0; r < 4; ++r) {
            const int Br = static_cast<int>(rank_reqs[r].size());
            for (int b = 0; b < Br; ++b) {
                auto* req = rank_reqs[r][b];
                const bool hd = (req->pending_draft_tokens.size() == 7);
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
        // Full logits path when penalties are requested
        for (int r = 0; r < 4; ++r) {
            const int Br = static_cast<int>(rank_reqs[r].size());
            if (Br <= 0) continue;
            std::vector<float> logits(static_cast<size_t>(Br * 8) * vocab_size_);
            (void)hipSetDevice(r);
            (void)hipMemcpyAsync(logits.data(), gpus_[r].dp_lm_logits_f32, logits.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, aql_->stream(r));
            (void)hipStreamSynchronize(aql_->stream(r));
            for (int b = 0; b < Br; ++b) {
                auto* req = rank_reqs[r][b];
                std::vector<int32_t> past = req->prompt_token_ids;
                past.insert(past.end(), req->output_token_ids.begin(), req->output_token_ids.end());
                const float* block_logits = logits.data() + static_cast<size_t>(b * 8) * vocab_size_;
                auto acc = verify_and_sample_spec_block(
                    block_logits, 8, vocab_size_,
                    (req->pending_draft_tokens.size() == 7) ? rank_draft_cands[r][b].data() : nullptr,
                    req->sampling, &past);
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
    }

    auto t_ver1 = std::chrono::steady_clock::now();
    // 4. Scatter ONLY accepted positions' DP4 DFlash context KV (100% local per GPU!)
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_pos, rank_ctx_pos[r].data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, rank_ctx_loc[r].data(), M_local * sizeof(int64_t), hipMemcpyHostToDevice, st);
    }
    materialize_dp4_dflash_ctx_kv(M_local, /*sync_after=*/!dp4_draft_graphs_[B_local_pad].captured);
    auto t_ctx1 = std::chrono::steady_clock::now();

    // 5. Local 5-Layer DP4 DFlash draft proposal on each GPU (ZERO TP4 AR!)
    std::array<std::vector<std::vector<int32_t>>, 4> next_drafts;
    run_dp4_dflash_draft_batch(rank_reqs, rank_bonus, rank_new_prefs, B_local_pad, next_drafts);
    auto t_end = std::chrono::steady_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    static const bool prof_dp4 = (std::getenv("LAMINAR_DP4_PROF") != nullptr);
    if (prof_dp4 && (dp4_ep4_steps_total_ <= 15 || (dp4_ep4_steps_total_ % 25 == 0))) {
        double prep_ms = std::chrono::duration<double, std::milli>(t_ver0 - t0).count();
        double ver_ms = std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();
        double ctx_ms = std::chrono::duration<double, std::milli>(t_ctx1 - t_ver1).count();
        double df_ms = std::chrono::duration<double, std::milli>(t_end - t_ctx1).count();
        std::fprintf(stderr, "[DP4 PROF] step=%lld B=%d Blp=%d hm=%d tot=%.2fms (prep=%.2f ver=%.2f ctx=%.2f df=%.2f)\n",
                     static_cast<long long>(dp4_ep4_steps_total_), B, B_local_pad, head_mode,
                     ms, prep_ms, ver_ms, ctx_ms, df_ms);
    }
    std::unordered_map<std::string, StepOutput> results;
    results.reserve(static_cast<size_t>(B));
    for (int r = 0; r < 4; ++r) {
        const int Br = static_cast<int>(rank_reqs[r].size());
        for (int b = 0; b < Br; ++b) {
            StepOutput so;
            so.next_token_ids = std::move(rank_accepted[r][b]);
            so.accepted_count = static_cast<int>(so.next_token_ids.size());
            so.spec_steps_executed = 1;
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
    const int B = static_cast<int>(reqs.size());
    if (!has_dflash_ || B <= 0) return decode_step(reqs);
    const bool can_dp4 = (dp4_ep4_ready_ && B >= cfg_.dp4_ep4_min_bs && B <= 4 * DP4_MAX_LOCAL_B);
    if (!can_dp4 && B > 64) return decode_step(reqs);
    for (auto* req : reqs) {
        int pref = req->total_len() - 1;
        if (static_cast<int>(req->kv_slot_ids.size()) < pref + 16) {
            return decode_step(reqs);
        }
    }
    if (can_dp4) {
        return spec_decode_batch_dp4_ep4(reqs);
    }
    // TP4 latency plane (bs < dp4_ep4_min_bs): seamlessly sync back any request that previously decoded in DP4!
    ensure_kv_on_tp4_batch(reqs);
    ++tp4_batch_steps_total_;

    auto t0 = std::chrono::steady_clock::now();
    const int B_pad = pick_graph_bucket(B);
    const int M = B * 8;
    const int M_pad = B_pad * 8;
    std::vector<int64_t> h_tids(M_pad, MASK_TOKEN_ID), h_pos(M_pad, 0), h_loc(M_pad, 0);
    std::vector<int32_t> h_loc32(M_pad, 0);
    std::vector<int32_t> kv_slots_flat, swa_slots_flat;
    std::vector<int32_t> kv_offs(B_pad + 1, 0), swa_offs(B_pad + 1, 0), q_offs(B_pad + 1, 0);
    std::vector<std::array<int32_t, 7>> draft_cands(B);

    for (int b = 0; b < B; ++b) {
        auto* req = reqs[b];
        int pref = req->total_len() - 1;
        h_tids[b * 8 + 0] = req->output_token_ids.back();
        for (int j = 0; j < 7; ++j) {
            int32_t dt = (req->pending_draft_tokens.size() == 7) ? req->pending_draft_tokens[j] : static_cast<int32_t>(MASK_TOKEN_ID);
            draft_cands[b][j] = dt;
            h_tids[b * 8 + 1 + j] = dt;
        }
        for (int j = 0; j < 8; ++j) {
            h_pos[b * 8 + j] = pref + j;
            h_loc[b * 8 + j] = req->kv_slot_ids[pref + j];
            h_loc32[b * 8 + j] = req->kv_slot_ids[pref + j];
        }
        int total_kv_b = pref + 8;
        kv_slots_flat.insert(kv_slots_flat.end(), req->kv_slot_ids.begin(), req->kv_slot_ids.begin() + total_kv_b);
        kv_offs[b + 1] = static_cast<int32_t>(kv_slots_flat.size());
        int swa_start = std::max(0, pref - sliding_window_);
        swa_slots_flat.insert(swa_slots_flat.end(),
                              req->kv_slot_ids.begin() + swa_start,
                              req->kv_slot_ids.begin() + total_kv_b);
        swa_offs[b + 1] = static_cast<int32_t>(swa_slots_flat.size());
        q_offs[b + 1] = (b + 1) * 8;
    }
    // Dummy pad requests [B..B_pad) safely reference reserved dummy slot 0 (never allocated to real requests)!
    for (int b = B; b < B_pad; ++b) {
        for (int j = 0; j < 8; ++j) {
            kv_slots_flat.push_back(0);
            swa_slots_flat.push_back(0);
        }
        kv_offs[b + 1] = static_cast<int32_t>(kv_slots_flat.size());
        swa_offs[b + 1] = static_cast<int32_t>(swa_slots_flat.size());
        q_offs[b + 1] = (b + 1) * 8;
    }

    bool all_greedy_no_pen = true;
    bool any_penalties = false;
    for (auto* req : reqs) {
        const bool has_pen = (req->sampling.repetition_penalty != 1.0f ||
                              req->sampling.presence_penalty != 0.0f ||
                              req->sampling.frequency_penalty != 0.0f);
        if (has_pen) any_penalties = true;
        if (!req->sampling.is_greedy() || has_pen) all_greedy_no_pen = false;
    }
    std::vector<float> h_inv_t;
    std::vector<int32_t> h_dtoks;
    if (!all_greedy_no_pen && !any_penalties) {
        h_inv_t.resize(M_pad, 1.0f);
        h_dtoks.resize(M_pad, -1);
        for (int b = 0; b < B; ++b) {
            auto* req = reqs[b];
            float it = req->sampling.is_greedy() ? 1.0f : (1.0f / std::max(req->sampling.temperature, 1e-5f));
            bool hd = (req->pending_draft_tokens.size() == 7);
            for (int j = 0; j < 8; ++j) {
                h_inv_t[b * 8 + j] = it;
                h_dtoks[b * 8 + j] = (hd && j < 7) ? draft_cands[b][j] : -1;
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), M_pad * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_pos, h_pos.data(), M_pad * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, h_loc.data(), M_pad * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc_i32, h_loc32.data(), M_pad * sizeof(int32_t), hipMemcpyHostToDevice, st);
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
    capture_or_launch_verify_graph(B_pad, head_mode);
    std::vector<std::vector<int32_t>> all_accepted(B);
    std::vector<int32_t> bonus_tokens(B, 0);
    std::vector<int> new_prefix_lens(B, 0);
    std::vector<int64_t> ctx_pos_masked(M, 0);
    std::vector<int64_t> ctx_loc_masked(M, -1);

    if (all_greedy_no_pen) {
        std::vector<int32_t> h_preds32(M, 0);
        if (M_pad <= 64) {
            std::vector<int64_t> h_preds(M, 0);
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(aql_->stream(r));
            }
            (void)hipSetDevice(0);
            (void)hipMemcpy(h_preds.data(), gpus_[0].batch_df_next, M * sizeof(int64_t), hipMemcpyDeviceToHost);
            for (int i = 0; i < M; ++i) h_preds32[i] = static_cast<int32_t>(h_preds[i]);
        } else {
            std::vector<float> av[4];
            std::vector<int32_t> ai[4];
            for (int r = 0; r < 4; ++r) {
                av[r].resize(M);
                ai[r].resize(M);
                (void)hipSetDevice(r);
                hipStream_t st = aql_->stream(r);
                (void)hipMemcpyAsync(av[r].data(), gpus_[r].argmax_vals, M * sizeof(float), hipMemcpyDeviceToHost, st);
                (void)hipMemcpyAsync(ai[r].data(), gpus_[r].argmax_ids, M * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            }
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                (void)hipStreamSynchronize(aql_->stream(r));
            }
            for (int i = 0; i < M; ++i) {
                float bv = av[0][i]; int32_t bi = ai[0][i];
                for (int r = 1; r < 4; ++r) {
                    if (av[r][i] > bv || (av[r][i] == bv && ai[r][i] < bi)) { bv = av[r][i]; bi = ai[r][i]; }
                }
                h_preds32[i] = bi;
            }
        }
        for (int b = 0; b < B; ++b) {
            auto* req = reqs[b];
            std::vector<int32_t> acc;
            acc.reserve(8);
            bool has_draft = (req->pending_draft_tokens.size() == 7);
            for (int j = 0; j < 7; ++j) {
                int32_t pred = h_preds32[b * 8 + j];
                acc.push_back(pred);
                if (!has_draft || pred != draft_cands[b][j]) break;
                if (j == 6) acc.push_back(h_preds32[b * 8 + 7]);
            }
            int al = std::clamp(static_cast<int>(acc.size()), 1, 8);
            int pref = req->total_len() - 1;
            bonus_tokens[b] = acc.back();
            new_prefix_lens[b] = pref + al;
            for (int j = 0; j < al; ++j) {
                ctx_pos_masked[b * 8 + j] = pref + j;
                ctx_loc_masked[b * 8 + j] = req->kv_slot_ids[pref + j];
            }
            all_accepted[b] = std::move(acc);
        }
    } else if (!any_penalties) {
        // Ultra-fast GPU-accelerated exact TP4 Top-64 + full-vocab LSE stochastic rejection sampling!
        // Only transfers 260 KB per GPU instead of 300 MB -> ~0.3ms vs ~320ms at bs=64!
        std::vector<float> s_vals[4], s_stats[4];
        std::vector<int32_t> s_ids[4];
        for (int r = 0; r < 4; ++r) {
            s_vals[r].resize(static_cast<size_t>(M) * 64);
            s_ids[r].resize(static_cast<size_t>(M) * 64);
            s_stats[r].resize(static_cast<size_t>(M) * 4);
            (void)hipSetDevice(r);
            hipStream_t st = aql_->stream(r);
            (void)hipMemcpyAsync(s_vals[r].data(), gpus_[r].stoch_top_vals, s_vals[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(s_ids[r].data(), gpus_[r].stoch_top_ids, s_ids[r].size() * sizeof(int32_t), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(s_stats[r].data(), gpus_[r].stoch_stats, s_stats[r].size() * sizeof(float), hipMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < 4; ++r) {
            (void)hipSetDevice(r);
            (void)hipStreamSynchronize(aql_->stream(r));
        }

        thread_local std::mt19937_64 rng(std::random_device{}());
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        auto sample_merged_row = [&](int row, const SamplingParams& sp, int32_t dtok, bool do_reject, bool& accepted_draft) -> int32_t {
            accepted_draft = false;
            // Merge 4 shards' exact (max, sum_exp) + top-64 candidates (256 total!)
            float gmax = -1e30f;
            for (int r = 0; r < 4; ++r) gmax = std::max(gmax, s_stats[r][row * 4 + 0]);
            if (sp.is_greedy()) {
                float bv = -1e30f; int32_t bi = 0;
                for (int r = 0; r < 4; ++r) {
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
            for (int r = 0; r < 4; ++r) {
                float rm = s_stats[r][row * 4 + 0];
                float rs = s_stats[r][row * 4 + 1];
                if (rs > 0.0f && rm > -1e29f) total_z += static_cast<double>(rs) * std::exp(static_cast<double>(rm - gmax));
                if (s_stats[r][row * 4 + 3] > 0.5f) {
                    dtok_val = s_stats[r][row * 4 + 2];
                    has_dtok_val = true;
                }
            }
            std::pair<float, int32_t> cand[257];
            int nc = 0;
            bool dtok_in_cand = false;
            for (int r = 0; r < 4; ++r) {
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
            double probs[257];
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
            const bool has_draft = (req->pending_draft_tokens.size() == 7);
            std::vector<int32_t> acc;
            acc.reserve(8);
            bool all_acc = true;
            for (int j = 0; j < 7; ++j) {
                bool hit = false;
                int32_t tok = sample_merged_row(b * 8 + j, req->sampling, has_draft ? draft_cands[b][j] : -1, has_draft, hit);
                acc.push_back(tok);
                if (!has_draft || !hit) { all_acc = false; break; }
            }
            if (all_acc) {
                bool dummy = false;
                acc.push_back(sample_merged_row(b * 8 + 7, req->sampling, -1, false, dummy));
            }
            int al = std::clamp(static_cast<int>(acc.size()), 1, 8);
            int pref = req->total_len() - 1;
            bonus_tokens[b] = acc.back();
            new_prefix_lens[b] = pref + al;
            for (int j = 0; j < al; ++j) {
                ctx_pos_masked[b * 8 + j] = pref + j;
                ctx_loc_masked[b * 8 + j] = req->kv_slot_ids[pref + j];
            }
            all_accepted[b] = std::move(acc);
        }
    } else {
        auto logits_all = compute_tp4_logits(M, 0);
        for (int b = 0; b < B; ++b) {
            auto* req = reqs[b];
            std::vector<int32_t> past = req->prompt_token_ids;
            past.insert(past.end(), req->output_token_ids.begin(), req->output_token_ids.end());
            const float* block_logits = logits_all.data() + static_cast<size_t>(b * 8) * vocab_size_;
            auto acc = verify_and_sample_spec_block(
                block_logits, 8, vocab_size_,
                (req->pending_draft_tokens.size() == 7) ? draft_cands[b].data() : nullptr,
                req->sampling, &past);
            int al = std::clamp(static_cast<int>(acc.size()), 1, 8);
            int pref = req->total_len() - 1;
            bonus_tokens[b] = acc.back();
            new_prefix_lens[b] = pref + al;
            for (int j = 0; j < al; ++j) {
                ctx_pos_masked[b * 8 + j] = pref + j;
                ctx_loc_masked[b * 8 + j] = req->kv_slot_ids[pref + j];
            }
            all_accepted[b] = std::move(acc);
        }
    }
    // 3. Scatter ONLY accepted positions' DFlash context KV (unaccepted rows have loc = -1 -> skipped!)
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_pos, ctx_pos_masked.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, ctx_loc_masked.data(), M * sizeof(int64_t), hipMemcpyHostToDevice, st);
    }
    materialize_dflash_ctx_kv(M, /*sync_after=*/!draft_graphs_[B_pad].captured);
    // 4. Batched 5-Layer DFlash draft proposal for next step across all B requests!
    std::vector<std::vector<int32_t>> next_drafts;
    run_dflash_draft_batch(reqs, bonus_tokens, new_prefix_lens, next_drafts);

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::unordered_map<std::string, StepOutput> results;
    for (int b = 0; b < B; ++b) {
        reqs[b]->tp4_kv_valid_len = std::max(reqs[b]->tp4_kv_valid_len, new_prefix_lens[b]);
        StepOutput so;
        so.next_token_ids = std::move(all_accepted[b]);
        so.accepted_count = static_cast<int>(so.next_token_ids.size());
        so.spec_steps_executed = 1;
        so.draft_next_tokens = std::move(next_drafts[b]);
        so.step_ms = ms;
        so.used_aql_switch = true;
        results.emplace(reqs[b]->request_id, std::move(so));
    }
    return results;
}

std::unordered_map<std::string, StepOutput> MiMoV2ModelPackage::decode_step(
    const std::vector<GenerationRequest*>& reqs) {
    ensure_kv_on_tp4_batch(reqs);
    auto t0 = std::chrono::steady_clock::now();
    int B = static_cast<int>(reqs.size());
    std::vector<int64_t> h_tids(B), h_pos(B), h_loc(B);
    std::vector<int32_t> h_loc32(B);
    std::vector<int32_t> kv_slots_flat, swa_slots_flat;
    std::vector<int32_t> kv_offs(B + 1, 0), swa_offs(B + 1, 0), q_offs(B + 1, 0);

    for (int i = 0; i < B; ++i) {
        auto* req = reqs[i];
        int cur_pos = req->total_len() - 1;
        h_tids[i] = req->output_token_ids.back();
        h_pos[i] = cur_pos;
        h_loc[i] = req->kv_slot_ids[cur_pos];
        h_loc32[i] = req->kv_slot_ids[cur_pos];
        kv_slots_flat.insert(kv_slots_flat.end(), req->kv_slot_ids.begin(), req->kv_slot_ids.begin() + req->total_len());
        kv_offs[i + 1] = static_cast<int32_t>(kv_slots_flat.size());
        int swa_start = std::max(0, cur_pos - sliding_window_);
        swa_slots_flat.insert(swa_slots_flat.end(),
                              req->kv_slot_ids.begin() + swa_start,
                              req->kv_slot_ids.begin() + req->total_len());
        swa_offs[i + 1] = static_cast<int32_t>(swa_slots_flat.size());
        q_offs[i + 1] = i + 1;
    }

    reset_general_ipc_state();
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        (void)hipMemcpyAsync(g.dyn_tok_ids, h_tids.data(), B * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_pos, h_pos.data(), B * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc, h_loc.data(), B * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.dyn_loc_i32, h_loc32.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, st);
        gpu::embed_lookup_bf16(g.dyn_tok_ids, g.embed_w, g.resid_a, B, H_DIM, st);
    }

    bool pend_dense = false, pend_moe = false;
    run_layers_fused(
        0, NUM_LAYERS, B, B, 1,
        kv_slots_flat.data(), static_cast<int>(kv_slots_flat.size()), kv_offs.data(), q_offs.data(),
        swa_slots_flat.data(), static_cast<int>(swa_slots_flat.size()), swa_offs.data(),
        nullptr, pend_dense, pend_moe, /*reduce_final_layer=*/true);

    if (has_dflash_) materialize_dflash_ctx_kv(B);

    auto logits_all = compute_tp4_logits(B, 0);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::unordered_map<std::string, StepOutput> results;
    for (int i = 0; i < B; ++i) {
        auto* req = reqs[i];
        req->tp4_kv_valid_len = std::max(req->tp4_kv_valid_len, req->total_len());
        std::vector<int32_t> past = req->prompt_token_ids;
        past.insert(past.end(), req->output_token_ids.begin(), req->output_token_ids.end());
        int32_t tok = sample_next_token(logits_all.data() + static_cast<size_t>(i) * vocab_size_,
                                        vocab_size_, req->sampling, &past);
        StepOutput so;
        so.next_token_ids = {tok};
        so.accepted_count = 1;
        so.step_ms = ms;
        results.emplace(req->request_id, std::move(so));
    }
    return results;
}

StepOutput MiMoV2ModelPackage::spec_decode_step(GenerationRequest& req, int burst_steps) {
    ensure_kv_on_tp4(req);
    int cur_len = req.total_len();
    int prefix_len = cur_len - 1;
    int needed_slots = prefix_len + 8 * (burst_steps + 1);
    if (!has_dflash_ || !express_ready_ || static_cast<int>(req.kv_slot_ids.size()) < needed_slots) {
        std::vector<GenerationRequest*> one = {&req};
        return decode_step(one).at(req.request_id);
    }
    int64_t cands[8];
    cands[0] = req.output_token_ids.back();
    if (req.pending_draft_tokens.size() == 7) {
        for (int i = 0; i < 7; ++i) cands[i + 1] = req.pending_draft_tokens[i];
    } else {
        for (int i = 0; i < 7; ++i) cands[i + 1] = MASK_TOKEN_ID;
    }

    int win_len = std::min(sliding_window_, prefix_len);
    int64_t pos8[8], loc8[8];
    int32_t loc8_i32[8];
    for (int i = 0; i < 8; ++i) {
        pos8[i] = prefix_len + i;
        loc8[i] = req.kv_slot_ids[prefix_len + i];
        loc8_i32[i] = req.kv_slot_ids[prefix_len + i];
    }
    int32_t kv_ind[2] = {0, prefix_len};
    int32_t win_ind[2] = {0, win_len};
    int32_t win_off = std::max(0, prefix_len - sliding_window_);
    int64_t pref64 = prefix_len;
    const size_t dh_ipc_b = aql_->draft_head_ipc_bytes();
    const size_t dh_part_b = aql_->draft_head_part_bytes();
    const size_t va_done_u32 = 4 * 16 * (16 + MAX_BS_X_SPLITS * 16);
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        hipStream_t st = aql_->stream(r);
        auto& g = gpus_[r];
        // 1-launch (~15 us) flag-only IPC + dh_part reset across all 4 GPUs + tiny 9KB output ring clear!
        gpu::reset_ipc_flags_fast(
            static_cast<uint8_t*>(g.mq_ipc_buf), static_cast<uint8_t*>(g.xo_ipc_buf),
            static_cast<uint8_t*>(g.vdh_ipc_buf), dh_ipc_b,
            g.vdh_part, dh_part_b,
            g.mq_ctl, g.xo_ctl, g.vdh_ctl,
            g.mq_ch_ready, g.xo_ss_tag,
            g.xo_router_flags, g.xo_qkv_cnt,
            g.dfm_rdy_x, g.dfm_rdy_inter, g.dfm_rdy_a,
            g.pflags, g.va_done_cnt, va_done_u32, st);
        (void)hipMemsetAsync(g.out_hist, 0, 128 * 8 * 8, st);
        (void)hipMemsetAsync(g.acc_hist, 0, 128 * 4, st);
        (void)hipMemsetAsync(g.step_cnt, 0, 4, st);
        (void)hipMemcpyAsync(g.req_to_token, req.kv_slot_ids.data(), needed_slots * 4, hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.prefix_lens, &pref64, 8, hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.new_seq_lens, &pref64, 8, hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.cand_tokens, cands, sizeof(cands), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.draft_ids, cands, sizeof(cands), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.positions, pos8, sizeof(pos8), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.locations, loc8, sizeof(loc8), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.locations_i32, loc8_i32, sizeof(loc8_i32), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.kv_indptr, kv_ind, 8, hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(g.df_kv_indptr, kv_ind, 8, hipMemcpyHostToDevice, st);
        if (prefix_len > 0) {
            (void)hipMemcpyAsync(g.kv_indices, req.kv_slot_ids.data(), prefix_len * 4, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(g.df_kv_indices, req.kv_slot_ids.data(), prefix_len * 4, hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.win_kv_indptr, win_ind, 8, hipMemcpyHostToDevice, st);
        if (win_len > 0) {
            (void)hipMemcpyAsync(g.win_kv_indices, req.kv_slot_ids.data() + (prefix_len - win_len), win_len * 4, hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(g.win_kv_offsets, &win_off, 4, hipMemcpyHostToDevice, st);
    }
    for (int r = 0; r < 4; ++r) {
        (void)hipSetDevice(r);
        (void)hipStreamSynchronize(aql_->stream(r));
    }

    // Fire 4-GPU Zero-CU HSA/AQL Packet Switch Burst!
    double elapsed_ms = aql_->run_express_burst(burst_steps);

    (void)hipSetDevice(0);
    int32_t steps_done = 0;
    (void)hipMemcpy(&steps_done, gpus_[0].step_cnt, 4, hipMemcpyDeviceToHost);
    steps_done = std::clamp(steps_done, 0, 128);
    std::vector<int32_t> acc_hist(steps_done);
    std::vector<int64_t> out_hist(static_cast<size_t>(steps_done) * 8);
    int64_t next_draft[7]{};
    if (steps_done > 0) {
        (void)hipMemcpy(acc_hist.data(), gpus_[0].acc_hist, steps_done * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(out_hist.data(), gpus_[0].out_hist, steps_done * 8 * 8, hipMemcpyDeviceToHost);
    }
    (void)hipMemcpy(next_draft, gpus_[0].draft_next, sizeof(next_draft), hipMemcpyDeviceToHost);

    StepOutput out;
    out.used_aql_switch = true;
    out.spec_steps_executed = steps_done;
    out.step_ms = elapsed_ms;
    out.accepted_count = 0;
    for (int s = 0; s < steps_done; ++s) {
        int acc = std::clamp(acc_hist[s], 1, 8);
        out.accepted_count += acc;
        for (int j = 0; j < acc; ++j) {
            out.next_token_ids.push_back(static_cast<int32_t>(out_hist[s * 8 + j]));
        }
    }
    req.tp4_kv_valid_len = std::max(req.tp4_kv_valid_len, prefix_len + out.accepted_count);
    out.draft_next_tokens.reserve(7);
    for (int i = 0; i < 7; ++i) out.draft_next_tokens.push_back(static_cast<int32_t>(next_draft[i]));
    return out;
}
Json MiMoV2ModelPackage::runtime_info() const {
    Json j = ModelPackage::runtime_info();
    j["num_layers"] = NUM_LAYERS;
    j["tp_size"] = 4;
    j["express_aql_program_ready"] = express_ready_;
    j["dp4_ep4_ready"] = dp4_ep4_ready_;
    j["dp4_ep4_min_bs"] = cfg_.dp4_ep4_min_bs;
    j["dp4_ep4_init_s"] = dp4_ep4_init_s_;
    j["dp4_ep4_steps_total"] = dp4_ep4_steps_total_;
    j["tp4_batch_steps_total"] = tp4_batch_steps_total_;
    j["kv_hotswitch_tp4_to_dp4"] = kv_hotswitch_tp4_to_dp4_;
    j["kv_hotswitch_dp4_to_tp4"] = kv_hotswitch_dp4_to_tp4_;
    j["vram_used_gb_gpu0"] = static_cast<double>(vram_used_bytes_gpu0_) / (1024.0 * 1024.0 * 1024.0);
    j["vram_total_gb_gpu0"] = static_cast<double>(vram_total_bytes_gpu0_) / (1024.0 * 1024.0 * 1024.0);
    if (aql_) {
        j["aql_profile_ms"] = aql_->profile_ms();
        j["ep4_aid_routing_valid"] = aql_->ep4_aid_routing_valid();
        Json maps = Json::array();
        for (int g = 0; g < 4; ++g) {
            Json row = Json::array();
            for (int x = 0; x < 8; ++x) row.push_back(aql_->xcc_peer_map(g)[x]);
            maps.push_back(std::move(row));
        }
        j["xcc_peer_maps"] = std::move(maps);
    }
    return j;
}
}  // namespace laminar::mimo

namespace laminar {

void register_mimo_v2_package() {
    ModelRegistry::instance().register_package({
        "mimo_v2",
        [](const Json& hf) {
            if (hf.at("model_type").as_string() == "mimo_v2") return true;
            for (const auto& a : hf.at("architectures").as_array()) {
                if (a.as_string() == "MiMoV2ForCausalLM") return true;
            }
            return false;
        },
        [](const LaminarConfig& cfg, const Json& hf) -> std::unique_ptr<ModelPackage> {
            return std::make_unique<mimo::MiMoV2ModelPackage>(cfg, hf);
        },
    });
}

}  // namespace laminar
