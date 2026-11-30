// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/execution_contract.hpp"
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

// ============================================================================
// LAMINAR MODEL PACKAGE CONTRACT (ABI v1) — DEVELOPER IMPLEMENTATION GUIDE
// ============================================================================
//
// The core Laminar engine (`liblaminar_core.so` + `laminar` binary) has ZERO
// compile-time or link-time dependencies on any concrete model architecture.
// Every model lives in its own self-contained package under `src/models/<pkg>/`
// and builds as a standalone dynamic plugin loaded lazily by HF architecture:
//
//     src/models/<pkg>/
//       manifest.json          <- HF `architectures[]`, `model_types[]`, `supported_tp_sizes`
//       package.mk             <- auto-discovered by top-level Makefile (`make model-<pkg>`)
//       kernels/               <- model-specific .hip / .cuh / .co kernels -> build/kernels/<pkg>/
//       <pkg>_model.cpp        <- implements `ModelPackage` + `LAMINAR_EXPORT_MODEL_PLUGIN(...)`
//
// MANDATORY IMPLEMENTATION INSTRUCTIONS FOR EVERY NEW MODEL PACKAGE:
//   1. Multi-GPU Topology Policy (ENFORCED at runtime by `validate_model_package_contract()`):
//      - EVERY model package MUST support 8 GPUs (`8` in `topology_spec().supported_tp_sizes`).
//      - If the model fits on 4 GPUs (`topology_spec().fits_on_4_gpus == true`), it MUST ALSO
//        support 4 GPUs (`4` in `topology_spec().supported_tp_sizes`) — e.g. TP4 + DP4+EP4 and
//        TP8 + DP8+EP8.
//      - ONLY when weights + minimal KV cannot fit on 4 GPUs (`fits_on_4_gpus == false`) may a
//        package omit 4-GPU support; in that case it MUST provide a non-empty
//        `tp4_unavailable_reason` and accurate `min_vram_gb_total`.
//   2. HuggingFace Architecture Lookup:
//      - Ship `manifest.json` listing exact HF `config.json` `architectures[]` and fallback
//        `model_types[]` plus `supported_tp_sizes`. The engine indexes manifests without `dlopen`
//        and lazy-loads ONLY the matching `.so`.
//   3. Kernel & Core Isolation:
//      - Keep all model-specific HIP/HSA kernels inside `src/models/<pkg>/kernels/`.
//      - Reuse shared core primitives (`GpuRuntime`, `gpu_ops.hpp`, `safetensors.hpp`,
//        `lam_cache.hpp`, `hf_hub.hpp`, `bpe_tokenizer.hpp`, `parsers.hpp`, `kv_cache.hpp`).
//      - Never leak concrete model symbols into `liblaminar_core.so` or `build/laminar`.
//   4. Execution & KV/State Contract:
//      - Report exact `cache_spec()` and `capabilities()` so core radix prefix caching,
//        CPU HiCache L2 offload, SWA/recurrent state checkpoints, Spatial Dual-Queue, Elastic-W,
//        and DP+EP hot-switching work generically without model-specific scheduler branches.
//      - Validate requested `cfg.tp_size` and honor `on_request_finished()` /
//        `on_requests_finished()` before radix prefix commit.
//
// CONTRACT SURFACE SUMMARY:
//   A. REQUIRED (`= 0` pure virtuals on `ModelPackage`):
//      - Identity & Geometry : `model_type()`, `hf_architecture()`, `vocab_size()`,
//                              `eos_token_ids()`, `num_layers()`, `hidden_size()`,
//                              `max_position_embeddings()`
//      - Topology & Hardware : `topology_spec()` [ENFORCED 4+8 or 8-only policy!],
//                              `capabilities()`, `cache_spec()`
//      - Lifecycle & Cache   : `load()`
//      - Tokenization & Chat : `default_reasoning_parser()`, `default_tool_call_parser()`,
//                              `encode_text()`, `decode_tokens()`, `prepare_chat_inputs()`
//      - Core Execution      : `prefill_chunk()`, `decode_step()`
//
//   B. HIGH-PERFORMANCE ACCELERATION HOOKS (override to unlock full Laminar speed):
//      - Fast Weight DMA     : `pack_cache()` (`.lam` direct-DMA pre-packing for TP4 & TP8)
//      - HiCache L2 Offload  : `kv_transfer_backend()`, `state_transfer_backend()`
//      - Speculative Decode  : `supports_speculative()`, `spec_decode_step()`,
//                              `spec_decode_batch()`, `spec_decode_batch_burst()`,
//                              `supports_gpu_resident_batch()`, `spec_decode_batch_launch_async()`,
//                              `spec_decode_batch_continue_async()`, `spec_decode_batch_collect_async()`,
//                              `has_inflight_batch()`
//      - Preemptive / Mixed  : `prefill_chunk_sliced()`, `is_bulk_slice_running()`,
//                              `sync_bulk_slice()`, `prefill_batch()`,
//                              `spec_decode_and_prefill_batch()`, `spatial_plan()`
//      - Multimodal & Sync   : `supports_vision()`, `supports_audio()`,
//                              `on_request_finished()`, `on_requests_finished()`, `runtime_info()`
//
//   C. DYNAMIC PLUGIN ENTRYPOINT (exported by `liblaminar_model_<pkg>.so`):
//      - Implement `LAMINAR_EXPORT_MODEL_PLUGIN(register_fn)` exporting
//        `extern "C" int laminar_model_plugin_init(ModelRegistry*, uint32_t abi_ver)`.
// ============================================================================

constexpr uint32_t MODEL_PACKAGE_ABI_VERSION = 1u;
constexpr const char* MODEL_PLUGIN_INIT_SYMBOL = "laminar_model_plugin_init";

/// Mandatory multi-GPU topology & memory sizing contract declared by every `ModelPackage`.
struct ModelTopologySpec {
    /// Supported tensor-parallel GPU counts (e.g. `{4, 8}` or `{8}`).
    /// Enforced policy: `8` is ALWAYS required; `4` is ALSO required whenever `fits_on_4_gpus == true`.
    std::vector<int> supported_tp_sizes;
    /// True if weights + minimal KV fit in 4-GPU VRAM (e.g. 4x MI325X / 1 TiB aggregate).
    /// When false, `supported_tp_sizes` may be `{8}` alone, and `min_vram_gb_total` +
    /// `tp4_unavailable_reason` MUST be populated.
    bool fits_on_4_gpus = true;
    /// Minimum aggregate VRAM (GiB across all GPUs) required for weights + minimal KV.
    int min_vram_gb_total = 0;
    /// True if package implements live Dual-Topology TP <-> DP+EP hot-switching.
    bool supports_dp_ep_hotswitch = false;
    /// Required human-readable justification when `fits_on_4_gpus == false`.
    std::string tp4_unavailable_reason;

    bool supports_tp(int tp) const {
        for (int v : supported_tp_sizes) if (v == tp) return true;
        return false;
    }
};

struct PiggybackPrefillItem {
    GenerationRequest* req = nullptr;
    int chunk_start = 0;
    int chunk_end = 0;
    bool is_last_chunk = false;
};

class ModelPackage {
public:
    virtual ~ModelPackage() = default;

    // -----------------------------------------------------------------------
    // 1. REQUIRED: Model Identity, Architecture & Geometry
    // -----------------------------------------------------------------------
    /// Canonical package/model_type string (e.g. "mimo_v2").
    virtual std::string model_type() const = 0;

    /// Primary HuggingFace `config.json` architecture class name (e.g. "MiMoV2ForCausalLM").
    virtual std::string hf_architecture() const = 0;

    /// Vocabulary size, EOS token set, and core transformer/recurrent geometry.
    virtual int vocab_size() const = 0;
    virtual const std::unordered_set<int32_t>& eos_token_ids() const = 0;
    virtual int num_layers() const = 0;
    virtual int hidden_size() const = 0;
    virtual int max_position_embeddings() const = 0;

    // -----------------------------------------------------------------------
    // 2. REQUIRED: Multi-GPU Topology, Execution Capabilities & KV Cache Spec
    // -----------------------------------------------------------------------
    /// Mandatory 4-/8-GPU topology contract validated before `load()`.
    virtual ModelTopologySpec topology_spec() const = 0;

    /// Mandatory engine execution contract driving Spatial Dual-Queue, Elastic-W,
    /// Expert-Affinity Weaving, and Dual-Topology DP+EP Hot-Switch generically.
    virtual EngineCapabilities capabilities() const = 0;

    /// Mandatory KV/state cache geometry driving radix prefix caching & CPU HiCache.
    virtual ModelCacheSpec cache_spec() const = 0;

    /// Effective GPU KV token pool capacity (populated after `load()`; returns 0 if unchanged from config).
    virtual int effective_kv_pool_tokens() const { return 0; }

    /// Startup auto-profiled spatial CU-mask hardware plan (populated after `load()`).
    virtual SpatialPartitionPlan spatial_plan() const { return SpatialPartitionPlan{}; }

    /// Capability flags advertised in `/v1/models` and `/health`.
    virtual bool supports_speculative() const { return capabilities().max_spec_block > 1; }
    virtual bool supports_piggyback() const { return capabilities().piggyback_mixed_batch; }
    virtual bool supports_vision() const { return false; }
    virtual bool supports_audio() const { return false; }

    /// Optional GPU <-> Host pinned DMA transfer backend for overlapped shared CPU KV prefix cache.
    virtual std::shared_ptr<KVTransferBackend> kv_transfer_backend() const { return nullptr; }

    /// Optional GPU <-> Host state backend for tandem hybrid recurrent/linear state caching.
    virtual std::shared_ptr<StateTransferBackend> state_transfer_backend() const { return nullptr; }

    // -----------------------------------------------------------------------
    // 3. REQUIRED: Lifecycle & Weight Loading
    // -----------------------------------------------------------------------
    /// Load kernels, initialize GPUs/runtime, stream weights & multimodal encoders onto GPUs.
    virtual void load() = 0;

    /// Optional pre-compilation hook (`laminar pack --lam-cache-dir <DIR>`).
    virtual void pack_cache(const std::string& /*cache_dir*/) {
        load();
    }
    /// Named default parsers advertised by this model package (decoupled via `ReasoningParserRegistry`
    /// and `ToolCallParserRegistry`). Return `""` or `"none"` if the model does not emit structured
    /// reasoning or tool calls. Users can override either via `--reasoning-parser` / `--tool-call-parser`.
    virtual std::string default_reasoning_parser() const = 0;
    virtual std::string default_tool_call_parser() const = 0;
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
        int max_layers,
        ExecutionLane lane = ExecutionLane::FullChip,
        bool enable_phase_gate = false) {
        (void)max_layers;
        (void)lane;
        (void)enable_phase_gate;
        req.prefill_layer_cursor = 0;
        return {true, prefill_chunk(req, chunk_start, chunk_end, is_last_chunk, true)};
    }

    /// True if an asynchronous spatial/bulk prefill slice is currently executing on GPU.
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

    /// Optional multi-step GPU-resident batched speculative decode (bs=1..64, greedy & stochastic).
    /// Runs up to `burst_steps` consecutive Verify -> GPU Reject -> Materialize -> Draft steps
    /// inside a single unbroken 4-GPU Mega-Graph with zero CPU sync between steps.
    virtual std::unordered_map<std::string, StepOutput> spec_decode_batch_burst(
        const std::vector<GenerationRequest*>& reqs, int burst_steps) {
        (void)burst_steps;
        return spec_decode_batch(reqs);
    }

    /// Async 1-step-ahead shadow streaming interface for continuous zero-CPU-bubble overlap:
    /// Launch `burst_steps` of GPU-resident batched decode asynchronously (returns immediately after
    /// GPU graph launch; returns false if fallback to synchronous path is required, e.g. penalties).
    virtual bool spec_decode_batch_launch_async(
        const std::vector<GenerationRequest*>& reqs, int burst_steps,
        const ElasticSpecPlan* elastic_plan = nullptr,
        ExecutionLane lane = ExecutionLane::FullChip) {
        (void)reqs; (void)burst_steps; (void)elastic_plan; (void)lane;
        return false;
    }

    /// Launch the next GPU-resident step IMMEDIATELY after `spec_decode_batch_collect_async()` when
    /// the exact same active batch continues without joins/leaves/reallocs — skips host metadata check
    /// and lets CPU detokenize + emit SSE for step `t` WHILE GPU executes step `t+1`!
    virtual bool spec_decode_batch_continue_async(int burst_steps) {
        (void)burst_steps;
        return false;
    }
    /// Synchronize and collect results of the in-flight `spec_decode_batch_launch_async` call.
    virtual std::unordered_map<std::string, StepOutput> spec_decode_batch_collect_async() {
        return {};
    }

    /// Check whether a GPU-resident async batch is currently in flight.
    virtual bool has_inflight_batch() const { return false; }

    /// Returns true if this model supports fast GPU-resident batched decode for `reqs` (no penalties).
    virtual bool supports_gpu_resident_batch(const std::vector<GenerationRequest*>& reqs) const {
        (void)reqs;
        return false;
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
    virtual StepOutput spec_decode_step(
        GenerationRequest& req, int burst_steps = 1,
        ExecutionLane lane = ExecutionLane::FullChip) {
        (void)lane;
        std::vector<GenerationRequest*> one = {&req};
        return decode_step(one).at(req.request_id);
    }

    /// Optional hook called before committing a finished request's KV slots into the radix prefix cache
    /// (used by Dual-Topology DP4+EP4 to ensure TP4 KV slabs are synced before radix commit).
    virtual void on_request_finished(GenerationRequest& req) { (void)req; }
    /// Batched variant called when multiple requests finish on the same decode burst (avoids N serial GPU syncs!).
    virtual void on_requests_finished(const std::vector<GenerationRequest*>& reqs) {
        for (auto* r : reqs) if (r) on_request_finished(*r);
    }
    virtual Json runtime_info() const {
        Json j = Json::object();
        j["model_type"] = model_type();
        j["hf_architecture"] = hf_architecture();
        j["vocab_size"] = vocab_size();
        j["num_layers"] = num_layers();
        j["hidden_size"] = hidden_size();
        j["max_position_embeddings"] = max_position_embeddings();
        j["supports_speculative"] = supports_speculative();
        j["supports_vision"] = supports_vision();
        j["supports_audio"] = supports_audio();
        j["default_reasoning_parser"] = default_reasoning_parser();
        j["default_tool_call_parser"] = default_tool_call_parser();
        const auto topo = topology_spec();
        Json tps = Json::array();
        for (int tp : topo.supported_tp_sizes) tps.push_back(tp);
        j["supported_tp_sizes"] = std::move(tps);
        j["fits_on_4_gpus"] = topo.fits_on_4_gpus;
        j["min_vram_gb_total"] = topo.min_vram_gb_total;
        j["supports_dp_ep_hotswitch"] = topo.supports_dp_ep_hotswitch;
        return j;
    }
};

/// Enforces the Laminar ModelPackage contract & 4-/8-GPU topology policy:
///   - Required identity/geometry fields are valid (`model_type`, `hf_architecture`, `vocab_size`,
///     `num_layers`, `hidden_size`, `max_position_embeddings`).
///   - `8` GPUs MUST always be in `topology_spec().supported_tp_sizes`.
///   - If `topology_spec().fits_on_4_gpus == true`, `4` GPUs MUST ALSO be in `supported_tp_sizes`.
///   - If `topology_spec().fits_on_4_gpus == false`, `min_vram_gb_total > 0` and
///     `tp4_unavailable_reason` MUST be non-empty.
///   - If `requested_tp_size > 0`, it MUST be supported by `topology_spec()`.
/// Throws `std::runtime_error` with an actionable diagnostic on any contract violation.
void validate_model_package_contract(const ModelPackage& pkg, int requested_tp_size = 0);

struct ModelPackageRegistration {
    std::string name;                          // Canonical package ID (e.g. "mimo_v2")
    std::vector<std::string> hf_architectures; // Primary lookup keys: HF `config.json` `architectures[]` (e.g. "MiMoV2ForCausalLM")
    std::vector<std::string> hf_model_types;   // Fallback lookup keys: HF `config.json` `model_type` (e.g. "mimo_v2")
    std::vector<int> supported_tp_sizes;       // Advertised supported GPU counts (e.g. {4, 8} or {8})
    std::function<std::unique_ptr<ModelPackage>(const LaminarConfig&, const Json& hf_config)> create;
    std::function<bool(const Json& hf_config)> matches;  // Optional custom disambiguator predicate
    std::string plugin_path;                   // Empty if statically linked; populated when loaded via dlopen
};

/// Lightweight manifest entry parsed from `<plugin_dir>/<pkg>.manifest.json` so the engine can
/// map HuggingFace `architectures[]` -> plugin `.so` and lazy-load ONLY the matching package!
struct ModelPluginManifest {
    std::string name;
    std::string plugin_path;
    uint32_t abi_version = MODEL_PACKAGE_ABI_VERSION;
    std::vector<std::string> hf_architectures;
    std::vector<std::string> hf_model_types;
    std::vector<int> supported_tp_sizes;
    bool fits_on_4_gpus = true;
};
struct ModelPackageResolution {
    std::string package_name;
    std::string matched_by;    // e.g. "architecture:MiMoV2ForCausalLM" or "model_type:mimo_v2"
    std::string plugin_path;
    const ModelPackageRegistration* registration = nullptr;
};

/// Global modular model package registry keyed by HuggingFace architecture name (`architectures[]`)
/// with `model_type` fallback and lazy manifest-driven plugin loading.
class ModelRegistry {
public:
    static ModelRegistry& instance();

    /// Register a package and index its `hf_architectures` and `hf_model_types` into O(1) lookup tables.
    void register_package(ModelPackageRegistration reg);
    bool has_package(const std::string& name) const;
    std::vector<std::string> list_packages() const;
    const std::vector<ModelPackageRegistration>& registrations() const { return regs_; }
    const std::unordered_map<std::string, std::string>& architecture_table() const { return arch_to_pkg_; }
    const std::unordered_map<std::string, std::string>& model_type_table() const { return model_type_to_pkg_; }
    const std::vector<ModelPluginManifest>& manifests() const { return manifests_; }

    /// Index `<dir>/*.manifest.json` files into the HF architecture -> plugin `.so` lookup table
    /// WITHOUT calling `dlopen` yet. If a directory has `liblaminar_model_*.so` plugins without a
    /// manifest, `load_plugins_from_dir()` can still eagerly load them.
    int index_manifests_from_dir(const std::string& dir);

    /// Load a single standalone model package shared library (`liblaminar_model_<arch>.so`).
    /// Verifies `MODEL_PACKAGE_ABI_VERSION` and invokes its `laminar_model_plugin_init` symbol.
    /// Returns the number of newly registered packages (0 if already loaded).
    int load_plugin(const std::string& so_path);

    /// Scan `dir` for `*.manifest.json` (indexed lazily) and any un-manifested `liblaminar_model_*.so`
    /// (loaded eagerly). Pass `eager = true` to `dlopen` all discovered plugins immediately.
    int load_plugins_from_dir(const std::string& dir, bool eager = false);

    /// Resolve a HuggingFace `config.json` via the lookup table:
    ///   1. Exact `architectures[]` match in loaded packages
    ///   2. Exact `architectures[]` match in indexed manifests -> lazy `dlopen` ONLY that plugin!
    ///   3. Exact `model_type` match in loaded packages or indexed manifests (lazy `dlopen`)
    ///   4. Optional custom `matches(hf_config)` fallback
    ModelPackageResolution resolve(const Json& hf_cfg);

    /// Parse `<cfg.model_path>/config.json`, resolve via HF architecture lookup table (lazy-loading
    /// the matching plugin if needed), and instantiate the `ModelPackage`.
    std::unique_ptr<ModelPackage> create(const LaminarConfig& cfg);

private:
    const ModelPackageRegistration* find_package_by_name(const std::string& name) const;
    const ModelPluginManifest* find_manifest_for_arch(const std::string& arch) const;
    const ModelPluginManifest* find_manifest_for_model_type(const std::string& mt) const;

    std::vector<ModelPackageRegistration> regs_;
    std::unordered_map<std::string, std::string> arch_to_pkg_;        // HF architecture -> package name
    std::unordered_map<std::string, std::string> model_type_to_pkg_;  // HF model_type   -> package name
    std::vector<ModelPluginManifest> manifests_;
    std::unordered_map<std::string, size_t> arch_to_manifest_;        // HF architecture -> manifest index
    std::unordered_map<std::string, size_t> model_type_to_manifest_;  // HF model_type   -> manifest index
    std::unordered_set<std::string> loaded_plugin_paths_;
    std::vector<void*> dl_handles_;
};

/// C entrypoint signature exported by every standalone `liblaminar_model_<arch>.so` plugin.
/// Returns 0 on success, non-zero on ABI mismatch or registration failure.
using ModelPluginInitFn = int (*)(ModelRegistry* registry, uint32_t engine_abi_version);

/// Convenience macro for model packages to export the versioned plugin entrypoint.
/// Example:
///   LAMINAR_EXPORT_MODEL_PLUGIN(register_my_arch_package)
#define LAMINAR_EXPORT_MODEL_PLUGIN(register_fn)                                                    \
    extern "C" __attribute__((visibility("default"))) int laminar_model_plugin_init(                \
        ::laminar::ModelRegistry* registry, uint32_t engine_abi_version) {                          \
        if (!registry || engine_abi_version != ::laminar::MODEL_PACKAGE_ABI_VERSION) return -1;     \
        register_fn(*registry);                                                                     \
        return 0;                                                                                   \
    }

/// Discover model package manifests/plugins from `plugin_dir` (defaults to `<exe_dir>/models`
/// when empty, plus any paths in `LAMINAR_MODEL_PLUGIN_DIR`).
int load_default_model_plugins(const std::string& plugin_dir = "", bool eager = false);

}  // namespace laminar
