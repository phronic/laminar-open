// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/json.hpp"
#include "laminar/core/kv_cache.hpp"
#include "laminar/core/types.hpp"
#include "laminar/parsers/parsers.hpp"

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace laminar {

/// Modular model package base interface.
///
/// Adding a new model architecture to Laminar (e.g., GLM-5.3, Kimi-K3, Qwen3, DeepSeek-V3)
/// requires ONLY implementing this interface in `src/models/<arch>/` and registering a factory
/// with `ModelRegistry::instance().register_package(...)`. Core scheduler, KV cache, media I/O,
/// and HTTP/SSE server never contain model-specific branches!
struct PiggybackPrefillItem {
    GenerationRequest* req = nullptr;
    int chunk_start = 0;
    int chunk_end = 0;
    bool is_last_chunk = false;
};

class ModelPackage {
public:
    virtual ~ModelPackage() = default;

    /// Canonical model_type string (e.g. "mimo_v2").
    virtual std::string model_type() const = 0;

    /// Vocabulary size and EOS token IDs.
    virtual int vocab_size() const = 0;
    virtual const std::unordered_set<int32_t>& eos_token_ids() const = 0;

    /// Capability flags advertised in `/v1/models` and `/health`.
    virtual bool supports_dflash() const { return false; }
    virtual bool supports_piggyback() const { return false; }
    virtual bool supports_vision() const { return false; }
    virtual bool supports_audio() const { return false; }
    /// Advertise KV / SWA / Recurrent-State layout for generic PagedKVCacheManager + TandemStateCacheManager.
    virtual ModelCacheSpec cache_spec() const { return ModelCacheSpec{}; }

    /// Optional GPU <-> Host pinned DMA transfer backend for overlapped shared CPU KV prefix cache.
    virtual std::shared_ptr<KVTransferBackend> kv_transfer_backend() const { return nullptr; }

    /// Optional GPU <-> Host state backend for tandem hybrid recurrent/linear state caching.
    virtual std::shared_ptr<StateTransferBackend> state_transfer_backend() const { return nullptr; }

    /// Load kernels, initialize GPUs/AQL switch, stream weights & multimodal encoders onto GPUs.
    virtual void load() = 0;

    /// Instantiate per-request streaming parsers owned by this model package.
    virtual std::unique_ptr<ReasoningParser> create_reasoning_parser(bool enable_thinking) const = 0;
    virtual std::unique_ptr<ToolCallParser> create_tool_call_parser() const = 0;

    /// Tokenize & detokenize text.
    virtual std::vector<int32_t> encode_text(std::string_view text) const = 0;
    virtual std::string decode_tokens(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const = 0;

    /// Render chat template + preprocess image/video/audio media + expand multimodal placeholder tokens.
    virtual PreparedInputs prepare_chat_inputs(
        const Json& messages,
        const Json& tools,
        bool enable_thinking,
        bool add_generation_prompt = true) const = 0;

    /// Run one prefill chunk `[chunk_start, chunk_end)` writing KV cache slots.
    /// Returns populated StepOutput (with first next token) when `is_last_chunk == true`.
    virtual StepOutput prefill_chunk(
        GenerationRequest& req,
        int chunk_start,
        int chunk_end,
        bool is_last_chunk,
        bool use_bulk_priority = false) = 0;

    /// Mode 2 Preemptive Non-Batching Layer-Sliced Prefill:
    /// Advances `[chunk_start, chunk_end)` by up to `max_layers` transformer layers (saving intermediate
    /// activations across preemptions so Express AQL decode bursts preempt long prefill every few layers
    /// with <6 ms tail ITL!). Returns `(chunk_finished, StepOutput)`.
    virtual std::pair<bool, StepOutput> prefill_chunk_sliced(
        GenerationRequest& req,
        int chunk_start,
        int chunk_end,
        bool is_last_chunk,
        int max_layers) {
        (void)max_layers;
        req.prefill_layer_cursor = 0;
        return {true, prefill_chunk(req, chunk_start, chunk_end, is_last_chunk, true)};
    }

    /// True if an asynchronous low-priority bulk prefill slice is currently running on GPU.
    virtual bool is_bulk_slice_running() const { return false; }

    /// Wait for any in-flight asynchronous bulk prefill slice to finish (no-op if none).
    virtual void sync_bulk_slice() {}

    /// Optional batched prefill across multiple short-prompt waiting requests in a single GPU sweep
    /// (lets concurrent bs=8..64 bursts prefill all prompts together in ~25-40ms instead of 64 serial sweeps!).
    virtual std::unordered_map<std::string, StepOutput> prefill_batch(
        const std::vector<GenerationRequest*>& reqs) {
        std::unordered_map<std::string, StepOutput> out;
        for (auto* r : reqs) {
            out.emplace(r->request_id, prefill_chunk(*r, r->prefill_cursor, r->prompt_len(), true, false));
        }
        return out;
    }

    /// Batched speculative verify + DFlash draft across `bs >= 1` requests (supports BOTH greedy AND
    /// non-greedy stochastic rejection sampling with temperature / top-p / top-k / min-p / penalties!).
    virtual std::unordered_map<std::string, StepOutput> spec_decode_batch(
        const std::vector<GenerationRequest*>& reqs) {
        return decode_step(reqs);
    }

    /// Fused Chunked-Prefill + Speculative Decode Piggybacking:
    /// Packs active decode requests (`M_dec = B * 8`) and waiting prefill chunks (`M_pf <= 512`)
    /// into ONE ragged batch sharing a single 48-layer FP8 QKV/O-proj + V17 MXFP4 MoE pass.
    virtual std::unordered_map<std::string, StepOutput> spec_decode_and_prefill_batch(
        const std::vector<GenerationRequest*>& decode_reqs,
        const std::vector<PiggybackPrefillItem>& prefill_items) {
        std::unordered_map<std::string, StepOutput> out =
            decode_reqs.empty() ? std::unordered_map<std::string, StepOutput>{} : spec_decode_batch(decode_reqs);
        for (const auto& item : prefill_items) {
            if (!item.req) continue;
            auto so = prefill_chunk(*item.req, item.chunk_start, item.chunk_end, item.is_last_chunk, false);
            out.emplace(item.req->request_id, std::move(so));
        }
        return out;
    }
    /// Run one autoregressive decode step across a batch of active requests.
    virtual std::unordered_map<std::string, StepOutput> decode_step(
        const std::vector<GenerationRequest*>& reqs) = 0;

    /// Optional GPU-resident HSA/AQL speculative verify+draft burst for solo greedy requests.
    virtual StepOutput spec_decode_step(GenerationRequest& req, int burst_steps = 1) {
        std::vector<GenerationRequest*> one = {&req};
        return decode_step(one).at(req.request_id);
    }

    /// Runtime diagnostics surfaced by `/health` and `/v1/metrics.json`.
    virtual Json runtime_info() const {
        Json j = Json::object();
        j["model_type"] = model_type();
        j["vocab_size"] = vocab_size();
        j["supports_dflash"] = supports_dflash();
        j["supports_vision"] = supports_vision();
        j["supports_audio"] = supports_audio();
        return j;
    }
};

struct ModelPackageRegistration {
    std::string name;
    std::function<bool(const Json& hf_config)> matches;
    std::function<std::unique_ptr<ModelPackage>(const LaminarConfig&, const Json& hf_config)> create;
};

/// Global modular model package registry (auto-populated by linked model packages).
class ModelRegistry {
public:
    static ModelRegistry& instance();

    void register_package(ModelPackageRegistration reg);
    std::vector<std::string> list_packages() const;
    std::unique_ptr<ModelPackage> create(const LaminarConfig& cfg) const;

private:
    std::vector<ModelPackageRegistration> regs_;
};

/// Explicitly register all compiled built-in model packages (safe across static libraries).
void register_builtin_model_packages();

}  // namespace laminar
