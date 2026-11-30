// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/execution_contract.hpp"
#include "laminar/core/json.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace laminar {

enum class FinishReason {
    None,
    Stop,
    Length,
    ToolCalls,
    Aborted,
};

inline const char* finish_reason_str(FinishReason r) {
    switch (r) {
        case FinishReason::Stop: return "stop";
        case FinishReason::Length: return "length";
        case FinishReason::ToolCalls: return "tool_calls";
        case FinishReason::Aborted: return "aborted";
        default: return "";
    }
}

enum class RequestState {
    Waiting,
    Prefilling,
    Decoding,
    Finished,
};

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.95f;
    int top_k = -1;
    float min_p = 0.0f;
    int max_tokens = 0;  // <= 0: default to remaining context window (max_cap - prompt_len)
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    std::vector<std::string> stop;
    std::vector<int32_t> stop_token_ids;
    std::optional<uint64_t> seed;
    bool ignore_eos = false;
    bool skip_special_tokens = true;
    bool enable_thinking = true;

    bool is_greedy() const { return temperature <= 1e-5f || top_k == 1; }
};

struct ToolCallDelta {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments;
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;  // JSON string

    Json to_openai() const {
        Json fn = Json::object();
        fn["name"] = name;
        fn["arguments"] = arguments;
        Json tc = Json::object();
        tc["id"] = id;
        tc["type"] = "function";
        tc["function"] = std::move(fn);
        return tc;
    }
};

struct PreprocessedVisual {
    std::vector<float> flat_patches;  // [T*H*W, C*tp*ps*ps]
    int grid_t = 0;
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0;
};

struct PreprocessedAudio {
    std::vector<float> log_mel;  // [T_mel, n_mels] row-major
    int mel_frames = 0;
    int n_mels = 128;
    int num_tokens = 0;
};

struct MultimodalPayload {
    std::vector<PreprocessedVisual> images;
    std::vector<PreprocessedVisual> videos;
    std::vector<PreprocessedAudio> audios;

    // Optional model-specific encoded embeddings cache (token_id -> BF16 [N, H] host/device cache)
    std::unordered_map<int32_t, std::vector<uint16_t>> encoded_bf16_host;
    bool encoded = false;

    bool empty() const { return images.empty() && videos.empty() && audios.empty(); }
};

struct PreparedInputs {
    std::vector<int32_t> prompt_token_ids;
    MultimodalPayload multimodal;
    std::string prompt_text;
};

struct EngineOutputDelta {
    std::string request_id;
    std::vector<int32_t> new_token_ids;
    std::string text;
    std::string reasoning_content;
    std::vector<ToolCallDelta> tool_calls;
    FinishReason finish_reason = FinishReason::None;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int cached_tokens = 0;
    int accepted_spec_tokens = 0;
    int spec_steps = 0;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
};

struct StepOutput {
    std::vector<int32_t> next_token_ids;
    std::vector<float> logits;  // Optional host FP32 logits when sampling needs them
    int accepted_count = 1;
    int spec_steps_executed = 0;
    std::vector<int32_t> draft_next_tokens;
    double step_ms = 0.0;
    bool used_aql_switch = false;
};

using DeltaCallback = std::function<void(const EngineOutputDelta& delta, bool done)>;

struct GenerationRequest {
    std::string request_id;
    std::vector<int32_t> prompt_token_ids;
    SamplingParams sampling;
    MultimodalPayload multimodal;
    Json tools = Json::array();
    Json tool_choice = Json("auto");
    bool parse_chat = true;
    DeltaCallback on_delta;

    // Runtime state managed by Scheduler
    RequestState state = RequestState::Waiting;
    std::vector<int32_t> kv_slot_ids;
    int prefill_cursor = 0;
    int cached_prefix_len = 0;
    int gpu_cached_prefix_len = 0;
    int cpu_restored_prefix_len = 0;
    int32_t active_state_slot = -1;
    int32_t swa_ring_slot = -1;         // Decoupled SWA circular ring slot index (-1 = legacy monolithic KV)
    int state_cached_prefix_len = 0;
    int h2d_layer_consumer_id = -1;     // Furnace LayerDoneCounter consumer slot (-1 = no layer-wise H2D in flight)
    uint64_t h2d_layer_fence_id = 0;    // Non-zero when async layer-wise Host->GPU KV load-back is in flight
    int prefill_layer_cursor = 0;       // Mode 2 layer-sliced prefill resumption cursor (0..num_layers)
    int prefill_slice_chunk_start = 0;
    int prefill_slice_chunk_end = 0;
    int dp_rank = -1;                   // Assigned DP rank (0..3) when active in DP4+EP4 mode (-1 = unassigned)
    int tp4_kv_valid_len = 0;           // Prefix length whose KV is up-to-date in TP4 KV slabs across GPUs 0..3
    int dp4_kv_valid_len = 0;           // Prefix length whose KV is up-to-date in DP4 KV slab on GPU `dp_rank`
    std::vector<int32_t> output_token_ids;
    std::vector<int32_t> pending_draft_tokens;
    FinishReason finish_reason = FinishReason::None;
    int spec_accepted_total = 0;
    int spec_steps_total = 0;
    double accept_ema = 0.0;            // Live rolling EMA of accepted tokens/step for elastic K(B)
    int target_spec_width = 8;          // Engine-assigned per-request ragged verify width W_i in [2..8]
    float draft_confidence = 1.0f;      // Live DFlash confidence signal for elastic width trimming
    ExpertAffinityProfile expert_affinity; // Online MoE router affinity fingerprint for DP/EP placement & weaving
    std::chrono::steady_clock::time_point created_at = std::chrono::steady_clock::now();
    std::optional<std::chrono::steady_clock::time_point> first_token_at;
    std::atomic<bool> aborted{false};

    int prompt_len() const { return static_cast<int>(prompt_token_ids.size()); }
    int total_len() const { return static_cast<int>(prompt_token_ids.size() + output_token_ids.size()); }
};

}  // namespace laminar
