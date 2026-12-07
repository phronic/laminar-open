// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/execution_contract.hpp"
#include "laminar/core/grammar.hpp"
#include "laminar/core/json.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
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

struct TopLogprobEntry {
    int32_t token_id = 0;
    float logprob = 0.0f;
};

struct TokenLogprobInfo {
    int32_t token_id = 0;
    float logprob = 0.0f;
    std::vector<TopLogprobEntry> top_logprobs;
};

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 1.0f;
    int top_k = -1;
    float min_p = 0.0f;
    int max_tokens = 0;  // <= 0: default to remaining context window (max_cap - prompt_len)
    int min_tokens = 0;  // Minimum generated tokens before EOS is allowed
    int n = 1;           // Number of independent completion choices to generate
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    std::vector<std::pair<int32_t, float>> logit_bias;  // Sparse (token_id, bias) additions
    std::vector<std::string> stop;
    std::vector<int32_t> stop_token_ids;
    std::optional<uint64_t> seed;
    bool ignore_eos = false;
    bool skip_special_tokens = true;
    bool enable_thinking = true;
    bool parallel_tool_calls = true;
    bool logprobs = false;
    int top_logprobs = 0;     // 0..20 top alternative logprobs per generated token
    bool echo = false;        // /v1/completions: echo prompt text in response
    bool include_stop_str_in_output = false;

    bool is_greedy() const { return temperature <= 1e-5f || top_k == 1; }
    bool has_penalties() const {
        return repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f;
    }
    bool has_special_sampling() const {
        return has_penalties() || !logit_bias.empty() || logprobs || top_logprobs > 0 || min_tokens > 0;
    }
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
    std::vector<int32_t> cache_token_ids;  // Optional radix/state cache keys (same len as prompt_token_ids; empty => use prompt_token_ids)
    MultimodalPayload multimodal;
    std::string prompt_text;
};

struct EngineOutputDelta {
    std::string request_id;
    std::vector<int32_t> new_token_ids;
    std::vector<TokenLogprobInfo> token_logprobs;
    std::string text;
    std::string reasoning_content;
    std::vector<ToolCallDelta> tool_calls;
    FinishReason finish_reason = FinishReason::None;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int reasoning_tokens = 0;
    int cached_tokens = 0;
    int accepted_spec_tokens = 0;
    int spec_steps = 0;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    double e2e_ms = 0.0;
};

/// Result returned by a single model forward/verify/decode call (`prefill_chunk`, `decode_step`,
/// `spec_decode_step`, `spec_decode_batch*`, `prefill_batch`).
///
/// CONTRACT:
/// - `prefill_chunk(..., is_last_chunk=false)`: leave `next_token_ids` EMPTY.
/// - `prefill_chunk(..., is_last_chunk=true)` & `prefill_batch`: emit 1 first generated token in `next_token_ids`
///   (and optional initial speculative `draft_next_tokens` of length `<= max_spec_block - 1`).
/// - `decode_step`: emit 1 generated token per request in `next_token_ids`.
/// - `spec_decode_*`: emit `1 .. (burst_steps * W)` accepted tokens in `next_token_ids`, set
///   `used_spec_decode = true` (or legacy alias `used_aql_switch = true`), set `spec_steps_executed`
///   to the number of verify steps executed (`>= 1`), and populate `draft_next_tokens` (length `<= max_spec_block - 1`).
struct StepOutput {
    std::vector<int32_t> next_token_ids;          // Model -> Scheduler: newly generated/accepted token IDs
    std::vector<TokenLogprobInfo> token_logprobs; // Model -> Scheduler: optional per-token logprobs (parallel to next_token_ids)
    std::vector<float> logits;                    // Model -> Scheduler (optional): host FP32 logits if host sampling used
    int accepted_count = 1;                       // Model -> Scheduler: count of accepted tokens (= next_token_ids.size())
    int spec_steps_executed = 0;                  // Model -> Scheduler: verify steps executed (>0 for speculative decode)
    std::vector<int32_t> draft_next_tokens;       // Model -> Scheduler: next step's draft tokens (len <= max_spec_block - 1)
    double step_ms = 0.0;                         // Model -> Scheduler: per-step GPU latency in ms (drives DualQueueController)
    bool used_spec_decode = false;                // Model -> Scheduler: true when speculative verify ran (drives spec telemetry)
    bool used_aql_switch = false;                 // Legacy alias for `used_spec_decode` (either flag enables spec telemetry)
    int spec_draft_tokens_proposed = -1;          // Actual draft proposals verified over all steps (-1: legacy package)
};

using DeltaCallback = std::function<void(const EngineOutputDelta& delta, bool done)>;

/// Per-request state shared between `LaminarScheduler` and `ModelPackage`.
///
/// EXACT FIELD READ/WRITE OWNERSHIP CONTRACT:
///   [S->M] Scheduler writes before calling ModelPackage; ModelPackage MUST treat as read-only:
///     - `request_id`, `prompt_token_ids`, `sampling`, `tools`, `tool_choice`, `parse_chat`, `aborted`
///     - `kv_slot_ids`: physical KV slot ID per logical position `[0 .. kv_slot_ids.size())`.
///       INVARIANT: slot `0` is ALWAYS reserved as a safe dummy/padding slot (never allocated to real tokens!).
///       Guaranteed `kv_slot_ids.size() >= total_len() + max_spec_block` before every decode/verify call.
///     - `prefill_cursor`: tokens already prefilled `[0 .. prefill_cursor)` (advanced by Scheduler after chunk completes).
///     - `cached_prefix_len`, `gpu_cached_prefix_len`, `cpu_restored_prefix_len`, `state_cached_prefix_len`
///     - `active_state_slot`: allocated GPU state slot index `[0 .. effective_state_pool_slots())` (or -1 if stateless).
///     - `swa_ring_slot`: equals `active_state_slot` when `cache_spec().swa_ring_decoupled == true` (else -1).
///       Physical SWA ring base slot for position `p` is `1 + swa_ring_slot * swa_ring_stride + (p % swa_ring_stride)`.
///     - `h2d_layer_consumer_id`, `h2d_layer_fence_id`: active layer-wise HiCache H2D handle (`consumer_id >= 0` -> call
///       `kv_transfer_backend()->wait_layer_h2d_on_compute({consumer_id, fence_id}, lid)` before attention on layer `lid`).
///     - `output_token_ids`: tokens already committed by Scheduler (last generated token is `output_token_ids.back()`).
///       NOTE: during `spec_decode_batch_continue_async()`, Scheduler calls `continue_async()` BEFORE appending the
///       just-collected burst's tokens into `output_token_ids` so CPU detokenize overlaps GPU execution!
///     - `pending_draft_tokens`: draft tokens from prior step's `StepOutput::draft_next_tokens` (0..max_spec_block-1).
///     - `accept_ema`, `target_spec_width`: rolling acceptance EMA & Scheduler-selected elastic verify width.
///   [M<->S] ModelPackage writes, Scheduler reads (and resets/forwards cleanly):
///     - `multimodal`: ModelPackage may cache encoded embeddings (`encoded_bf16_host`, `encoded`) during first prefill.
///     - `prefill_layer_cursor`: ModelPackage advances `0 -> lid_end` across `prefill_chunk_sliced()` calls and MUST
///       reset to `0` when returning `chunk_done == true`.
///     - `dp_rank`, `tp4_kv_valid_len`, `dp4_kv_valid_len`: ModelPackage owns DP+EP placement & KV sync watermarks
///       (Scheduler resets none of them and invokes `on_request_finished()`/`on_requests_finished()` before radix commit).
///     - `draft_confidence`, `expert_affinity`: ModelPackage updates online to feed Elastic-W and Expert-Affinity Weaving.
struct GenerationRequest {
    std::string request_id;
    std::vector<int32_t> prompt_token_ids;
    std::vector<int32_t> cache_token_ids;  // Content-hashed radix/state keys for multimodal prompts (empty => prompt_token_ids)
    SamplingParams sampling;
    MultimodalPayload multimodal;
    Json tools = Json::array();
    Json tool_choice = Json("auto");
    bool parse_chat = true;
    bool is_streaming = false;
    std::shared_ptr<RequestGrammarMatcher> grammar_matcher;  // Optional per-request XGrammar matcher
    std::string cache_salt;                                  // Optional tenant isolation key for KV prefix cache
    bool disable_prefix_cache = false;                       // Per-request bypass of KV prefix cache lookup & commit
    int priority = 0;                                        // Higher priority admitted earlier from waiting_ (default 0)
    int timeout_ms = 0;                                      // Per-request timeout in ms (0 = server default / unlimited)
    DeltaCallback on_delta;

    bool needs_slow_sampling() const {
        return sampling.has_special_sampling() || (grammar_matcher != nullptr);
    }
    RequestState state = RequestState::Waiting;
    std::vector<int32_t> kv_slot_ids;
    int prefill_cursor = 0;
    int cached_prefix_len = 0;
    int gpu_cached_prefix_len = 0;
    int cpu_restored_prefix_len = 0;
    int32_t active_state_slot = -1;
    int32_t swa_ring_slot = -1;         // Decoupled SWA circular ring slot index (-1 = non-SWA / monolithic KV)
    int state_cached_prefix_len = 0;
    int h2d_layer_consumer_id = -1;     // LayerDoneCounter consumer slot (-1 = no layer-wise H2D in flight)
    uint64_t h2d_layer_fence_id = 0;    // Non-zero when async layer-wise Host->GPU KV load-back is in flight
    int prefill_layer_cursor = 0;       // Mode 2 layer-sliced prefill resumption cursor (0..num_layers)
    int prefill_slice_chunk_end = 0;
    int dp_rank = -1;                   // Assigned DP rank (0..tp_size-1) when active in DP+EP mode (-1 = unassigned)
    int tp4_kv_valid_len = 0;           // Prefix length whose KV is up-to-date in TP KV slabs across all ranks
    int dp4_kv_valid_len = 0;           // Prefix length whose KV is up-to-date in DP KV slab on GPU `dp_rank`
    std::vector<int32_t> output_token_ids;
    std::vector<int32_t> pending_draft_tokens;
    FinishReason finish_reason = FinishReason::None;
    int spec_accepted_total = 0;
    int spec_steps_total = 0;
    double accept_ema = 0.0;            // Live rolling EMA of accepted tokens/step for elastic K(B)
    int target_spec_width = 8;          // Engine-assigned per-request ragged verify width W_i in [2..max_spec_block]
    float draft_confidence = 1.0f;      // Live draft confidence signal [0..1] for elastic width trimming
    ExpertAffinityProfile expert_affinity; // Online MoE router affinity fingerprint for DP/EP placement & weaving
    std::chrono::steady_clock::time_point created_at = std::chrono::steady_clock::now();
    std::optional<std::chrono::steady_clock::time_point> first_token_at;
    std::atomic<bool> aborted{false};

    int prompt_len() const { return static_cast<int>(prompt_token_ids.size()); }
    int total_len() const { return static_cast<int>(prompt_token_ids.size() + output_token_ids.size()); }
};

}  // namespace laminar
