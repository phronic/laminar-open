// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/model_package.hpp"
#include "laminar/runtime/hf_hub.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

namespace laminar {

ModelRegistry& ModelRegistry::instance() {
    static ModelRegistry reg;
    return reg;
}

void ModelRegistry::register_package(ModelPackageRegistration reg) {
    for (const auto& existing : regs_) {
        if (existing.name == reg.name) return;
    }
    const std::string pkg_name = reg.name;
    for (const auto& arch : reg.hf_architectures) {
        if (!arch.empty()) arch_to_pkg_[arch] = pkg_name;
    }
    for (const auto& mt : reg.hf_model_types) {
        if (!mt.empty()) model_type_to_pkg_[mt] = pkg_name;
    }
    regs_.push_back(std::move(reg));
}

bool ModelRegistry::has_package(const std::string& name) const {
    return find_package_by_name(name) != nullptr;
}

const ModelPackageRegistration* ModelRegistry::find_package_by_name(const std::string& name) const {
    for (const auto& r : regs_) {
        if (r.name == name) return &r;
    }
    return nullptr;
}

const ModelPluginManifest* ModelRegistry::find_manifest_for_arch(const std::string& arch) const {
    auto it = arch_to_manifest_.find(arch);
    if (it == arch_to_manifest_.end() || it->second >= manifests_.size()) return nullptr;
    return &manifests_[it->second];
}

const ModelPluginManifest* ModelRegistry::find_manifest_for_model_type(const std::string& mt) const {
    auto it = model_type_to_manifest_.find(mt);
    if (it == model_type_to_manifest_.end() || it->second >= manifests_.size()) return nullptr;
    return &manifests_[it->second];
}

std::vector<std::string> ModelRegistry::list_packages() const {
    std::vector<std::string> names;
    names.reserve(regs_.size());
    for (const auto& r : regs_) names.push_back(r.name);
    return names;
}

int ModelRegistry::index_manifests_from_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    if (dir.empty()) return 0;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return 0;

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) && !entry.is_symlink(ec)) continue;
        std::string fname = entry.path().filename().string();
        constexpr const char* kSuffix = ".manifest.json";
        const size_t slen = std::strlen(kSuffix);
        if (fname.size() > slen && fname.compare(fname.size() - slen, slen, kSuffix) == 0) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    int indexed = 0;
    for (const auto& mf_path : files) {
        Json j = Json::parse_file(mf_path.string());
        if (!j.is_object()) continue;
        ModelPluginManifest m;
        m.name = j.contains("name") ? j.at("name").as_string() : "";
        std::string plugin_rel = j.contains("plugin") ? j.at("plugin").as_string() : "";
        if (m.name.empty() || plugin_rel.empty()) continue;
        fs::path so_path = fs::path(plugin_rel).is_absolute()
                               ? fs::path(plugin_rel)
                               : (mf_path.parent_path() / plugin_rel);
        fs::path canon = fs::weakly_canonical(so_path, ec);
        m.plugin_path = ec ? so_path.string() : canon.string();
        if (j.contains("abi_version")) {
            m.abi_version = static_cast<uint32_t>(j.at("abi_version").as_int(MODEL_PACKAGE_ABI_VERSION));
        }
        if (j.contains("architectures") && j.at("architectures").is_array()) {
            for (const auto& a : j.at("architectures").as_array()) {
                if (a.is_string() && !a.as_string().empty()) m.hf_architectures.push_back(a.as_string());
            }
        }
        if (j.contains("model_types") && j.at("model_types").is_array()) {
            for (const auto& mt : j.at("model_types").as_array()) {
                if (mt.is_string() && !mt.as_string().empty()) m.hf_model_types.push_back(mt.as_string());
            }
        }
        if (j.contains("supported_tp_sizes") && j.at("supported_tp_sizes").is_array()) {
            for (const auto& tp : j.at("supported_tp_sizes").as_array()) {
                int v = static_cast<int>(tp.as_int(0));
                if (v > 0) m.supported_tp_sizes.push_back(v);
            }
        }
        if (j.contains("fits_on_4_gpus")) {
            m.fits_on_4_gpus = j.at("fits_on_4_gpus").as_bool(true);
        }
        bool dup = false;
        for (const auto& ex : manifests_) {
            if (ex.name == m.name) { dup = true; break; }
        }
        if (dup) continue;
        const size_t idx = manifests_.size();
        for (const auto& a : m.hf_architectures) arch_to_manifest_[a] = idx;
        for (const auto& mt : m.hf_model_types) model_type_to_manifest_[mt] = idx;
        manifests_.push_back(std::move(m));
        ++indexed;
    }
    return indexed;
}

int ModelRegistry::load_plugin(const std::string& so_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p = fs::weakly_canonical(fs::path(so_path), ec);
    std::string canon = ec ? so_path : p.string();
    if (loaded_plugin_paths_.count(canon)) return 0;

    void* handle = dlopen(canon.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        throw std::runtime_error("Failed to load model package plugin '" + canon + "': " +
                                 std::string(dlerror() ? dlerror() : "unknown dlopen error"));
    }
    auto init_fn = reinterpret_cast<ModelPluginInitFn>(dlsym(handle, MODEL_PLUGIN_INIT_SYMBOL));
    if (!init_fn) {
        dlclose(handle);
        throw std::runtime_error("Model package plugin '" + canon + "' missing required C symbol '" +
                                 std::string(MODEL_PLUGIN_INIT_SYMBOL) + "'");
    }

    const size_t before = regs_.size();
    int rc = init_fn(this, MODEL_PACKAGE_ABI_VERSION);
    if (rc != 0) {
        dlclose(handle);
        throw std::runtime_error("Model package plugin '" + canon + "' init failed (rc=" +
                                 std::to_string(rc) + ", engine ABI v" +
                                 std::to_string(MODEL_PACKAGE_ABI_VERSION) + ")");
    }
    for (size_t i = before; i < regs_.size(); ++i) {
        regs_[i].plugin_path = canon;
    }
    loaded_plugin_paths_.insert(canon);
    dl_handles_.push_back(handle);
    return static_cast<int>(regs_.size() - before);
}

int ModelRegistry::load_plugins_from_dir(const std::string& dir, bool eager) {
    namespace fs = std::filesystem;
    if (dir.empty()) return 0;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return 0;

    int indexed = index_manifests_from_dir(dir);

    std::unordered_set<std::string> manifested_plugins;
    for (const auto& m : manifests_) manifested_plugins.insert(m.plugin_path);

    std::vector<fs::path> plugins;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) && !entry.is_symlink(ec)) continue;
        std::string fname = entry.path().filename().string();
        if (fname.rfind("liblaminar_model_", 0) == 0 &&
            fname.size() > 3 && fname.substr(fname.size() - 3) == ".so") {
            plugins.push_back(entry.path());
        }
    }
    std::sort(plugins.begin(), plugins.end());

    int loaded = 0;
    for (const auto& so : plugins) {
        fs::path canon = fs::weakly_canonical(so, ec);
        std::string cpath = ec ? so.string() : canon.string();
        if (eager || !manifested_plugins.count(cpath)) {
            loaded += load_plugin(cpath);
        }
    }
    return indexed + loaded;
}

ModelPackageResolution ModelRegistry::resolve(const Json& hf_cfg) {
    std::vector<std::string> archs;
    if (hf_cfg.contains("architectures") && hf_cfg.at("architectures").is_array()) {
        for (const auto& a : hf_cfg.at("architectures").as_array()) {
            if (a.is_string() && !a.as_string().empty()) archs.push_back(a.as_string());
        }
    }
    std::string mt = hf_cfg.contains("model_type") ? hf_cfg.at("model_type").as_string() : "";

    // 1. Primary lookup: HuggingFace `architectures[]` in already-loaded packages
    for (const auto& arch : archs) {
        auto it = arch_to_pkg_.find(arch);
        if (it != arch_to_pkg_.end()) {
            if (const auto* r = find_package_by_name(it->second)) {
                return {r->name, "architecture:" + arch, r->plugin_path, r};
            }
        }
    }
    // 2. Primary lookup (lazy): HuggingFace `architectures[]` in manifest lookup table -> dlopen ONLY that plugin!
    for (const auto& arch : archs) {
        if (const auto* mf = find_manifest_for_arch(arch)) {
            load_plugin(mf->plugin_path);
            if (const auto* r = find_package_by_name(mf->name)) {
                return {r->name, "architecture:" + arch, r->plugin_path, r};
            }
            auto it = arch_to_pkg_.find(arch);
            if (it != arch_to_pkg_.end()) {
                if (const auto* r = find_package_by_name(it->second)) {
                    return {r->name, "architecture:" + arch, r->plugin_path, r};
                }
            }
        }
    }
    // 3. Fallback lookup: HuggingFace `model_type` in loaded packages or indexed manifests
    if (!mt.empty()) {
        auto it = model_type_to_pkg_.find(mt);
        if (it != model_type_to_pkg_.end()) {
            if (const auto* r = find_package_by_name(it->second)) {
                return {r->name, "model_type:" + mt, r->plugin_path, r};
            }
        }
        if (const auto* mf = find_manifest_for_model_type(mt)) {
            load_plugin(mf->plugin_path);
            if (const auto* r = find_package_by_name(mf->name)) {
                return {r->name, "model_type:" + mt, r->plugin_path, r};
            }
        }
    }
    // 4. Optional custom predicate fallback (for packages with disambiguation beyond arch/model_type)
    for (const auto& r : regs_) {
        if (r.matches && r.matches(hf_cfg)) {
            return {r.name, "custom_matcher", r.plugin_path, &r};
        }
    }

    std::string arch_str = "[";
    for (size_t i = 0; i < archs.size(); ++i) {
        if (i > 0) arch_str += ", ";
        arch_str += archs[i];
    }
    arch_str += "]";
    std::string known;
    std::unordered_set<std::string> seen;
    for (const auto& [a, p] : arch_to_pkg_) {
        if (seen.insert(a).second) known += (known.empty() ? "" : ", ") + a + "->" + p;
    }
    for (const auto& [a, idx] : arch_to_manifest_) {
        if (seen.insert(a).second) known += (known.empty() ? "" : ", ") + a + "->" + manifests_[idx].name;
    }
    throw std::runtime_error(
        "No Laminar model package matched HF architectures=" + arch_str +
        " model_type='" + mt + "' (known lookup table: [" + known + "])");
}
void validate_model_package_contract(const ModelPackage& pkg, int requested_tp_size) {
    const std::string name = pkg.model_type();
    if (name.empty()) {
        throw std::runtime_error("ModelPackage contract violation: model_type() must be non-empty");
    }
    if (pkg.hf_architecture().empty()) {
        throw std::runtime_error("ModelPackage contract violation (" + name + "): hf_architecture() must be non-empty");
    }
    if (pkg.vocab_size() <= 0 || pkg.num_layers() <= 0 || pkg.hidden_size() <= 0 || pkg.max_position_embeddings() <= 0) {
        throw std::runtime_error("ModelPackage contract violation (" + name +
                                 "): vocab_size, num_layers, hidden_size, and max_position_embeddings must be > 0");
    }
    const ModelTopologySpec topo = pkg.topology_spec();
    if (topo.supported_tp_sizes.empty()) {
        throw std::runtime_error("ModelPackage contract violation (" + name +
                                 "): topology_spec().supported_tp_sizes must be non-empty");
    }
    // Policy rule 1: 8 GPUs MUST ALWAYS be supported.
    if (!topo.supports_tp(8)) {
        throw std::runtime_error("ModelPackage contract violation (" + name +
                                 "): every Laminar model package MUST support 8 GPUs (tp_size=8)");
    }
    // Policy rule 2: 4 GPUs MUST ALSO be supported whenever the model fits on 4 GPUs.
    if (topo.fits_on_4_gpus) {
        if (!topo.supports_tp(4)) {
            throw std::runtime_error("ModelPackage contract violation (" + name +
                                     "): model fits on 4 GPUs (fits_on_4_gpus=true), so it MUST support BOTH 4 and 8 GPUs");
        }
    } else {
        if (topo.min_vram_gb_total <= 0 || topo.tp4_unavailable_reason.empty()) {
            throw std::runtime_error("ModelPackage contract violation (" + name +
                                     "): 8-GPU-only package (fits_on_4_gpus=false) MUST declare min_vram_gb_total > 0 and tp4_unavailable_reason");
        }
    }
    // Policy rule 3: requested tp_size must be supported by this package.
    if (requested_tp_size > 0 && !topo.supports_tp(requested_tp_size)) {
        std::string tps;
        for (size_t i = 0; i < topo.supported_tp_sizes.size(); ++i) {
            if (i) tps += ",";
            tps += std::to_string(topo.supported_tp_sizes[i]);
        }
        std::string reason = (requested_tp_size == 4 && !topo.fits_on_4_gpus && !topo.tp4_unavailable_reason.empty())
                                 ? ("; reason: " + topo.tp4_unavailable_reason)
                                 : "";
        throw std::runtime_error("Model package '" + name + "' does not support --tp-size " +
                                 std::to_string(requested_tp_size) + " (supported: [" + tps + "]" + reason + ")");
    }
}

void run_model_package_conformance_tests(ModelPackage& pkg, int requested_tp_size) {
    const std::string tag = "ModelPackage conformance (" + pkg.model_type() + "): ";
    auto check = [&](bool cond, const std::string& msg) {
        if (!cond) throw std::runtime_error(tag + msg);
    };

    // 1. Metadata, 4-/8-GPU topology contract & capability sanity
    validate_model_package_contract(pkg, requested_tp_size);
    const EngineCapabilities caps = pkg.capabilities();
    const ModelCacheSpec cspec = pkg.cache_spec();
    check(caps.max_spec_block >= 1, "capabilities().max_spec_block must be >= 1");
    check(caps.max_batch_size >= 1, "capabilities().max_batch_size must be >= 1");
    check(caps.max_spec_burst_steps >= 1 && caps.max_spec_burst_steps <= 8,
          "capabilities().max_spec_burst_steps must be in [1..8]");
    check(pkg.supports_speculative() == (caps.max_spec_block > 1),
          "supports_speculative() must match (capabilities().max_spec_block > 1)");
    if (!caps.spec_width_buckets.empty()) {
        int prev = 1;
        for (int b : caps.spec_width_buckets) {
            check(b > prev && b <= caps.max_spec_block,
                  "capabilities().spec_width_buckets must be strictly ascending in [2..max_spec_block]");
            prev = b;
        }
    }
    if (cspec.swa_ring_decoupled) {
        check(cspec.sliding_window > 0 && cspec.swa_ring_stride >= cspec.sliding_window,
              "cache_spec() with swa_ring_decoupled=true requires sliding_window > 0 and swa_ring_stride >= sliding_window");
    }

    // 2. Tokenizer & chat-template round-trip
    auto toks = pkg.encode_text("hello world");
    check(!toks.empty(), "encode_text(\"hello world\") returned empty token vector");
    for (int32_t t : toks) {
        check(t >= 0 && t < pkg.vocab_size(), "encode_text() produced token ID outside [0, vocab_size)");
    }
    (void)pkg.decode_tokens(toks, true);

    Json msgs = Json::array();
    Json u = Json::object();
    u["role"] = Json("user");
    u["content"] = Json("ping");
    msgs.push_back(std::move(u));
    auto prep = pkg.prepare_chat_inputs(msgs, Json::array(), false, true);
    check(!prep.prompt_token_ids.empty(), "prepare_chat_inputs() returned empty prompt_token_ids");

    // Helper to build a contract-compliant request with slot 0 reserved (real slots start at 1)
    int next_slot = 1;
    int next_state_slot = 0;
    const int state_cap = (pkg.effective_state_pool_slots() > 0) ? pkg.effective_state_pool_slots() : 16;
    auto make_req = [&](const std::string& id, int prompt_len, int max_tokens) {
        auto req = std::make_unique<GenerationRequest>();
        req->request_id = id;
        req->prompt_token_ids.reserve(static_cast<size_t>(prompt_len));
        for (int i = 0; i < prompt_len; ++i) {
            req->prompt_token_ids.push_back(prep.prompt_token_ids[i % prep.prompt_token_ids.size()]);
        }
        req->sampling.temperature = 0.0f;
        req->sampling.max_tokens = max_tokens;
        const int reserve = prompt_len + std::max(32, caps.max_spec_block * 4);
        req->kv_slot_ids.reserve(static_cast<size_t>(reserve));
        for (int i = 0; i < reserve; ++i) {
            req->kv_slot_ids.push_back(next_slot++);
            check(req->kv_slot_ids.back() >= 1, "internal test error: slot 0 reserved");
        }
        if (cspec.swa_ring_decoupled || cspec.has_recurrent_state) {
            req->active_state_slot = (next_state_slot++) % std::max(1, state_cap);
            if (cspec.swa_ring_decoupled) req->swa_ring_slot = req->active_state_slot;
        }
        req->state = RequestState::Prefilling;
        return req;
    };

    // 3. Partial + final prefill_chunk protocol invariants
    auto r1 = make_req("conf-prefill-1", 12, 16);
    StepOutput p_mid = pkg.prefill_chunk(*r1, 0, 6, /*is_last_chunk=*/false, /*use_bulk_priority=*/false);
    check(p_mid.next_token_ids.empty(),
          "prefill_chunk(..., is_last_chunk=false) MUST return empty next_token_ids");
    r1->prefill_cursor = 6;
    StepOutput p_end = pkg.prefill_chunk(*r1, 6, 12, /*is_last_chunk=*/true, /*use_bulk_priority=*/false);
    check(p_end.next_token_ids.size() == 1,
          "prefill_chunk(..., is_last_chunk=true) MUST return exactly 1 first token in next_token_ids");
    check(p_end.next_token_ids[0] >= 0 && p_end.next_token_ids[0] < pkg.vocab_size(),
          "prefill_chunk() returned token ID out of vocab range");
    check(static_cast<int>(p_end.draft_next_tokens.size()) <= std::max(0, caps.max_spec_block - 1),
          "prefill_chunk() draft_next_tokens length exceeds max_spec_block - 1");
    r1->prefill_cursor = 12;
    r1->output_token_ids.push_back(p_end.next_token_ids[0]);
    r1->pending_draft_tokens = p_end.draft_next_tokens;
    r1->state = RequestState::Decoding;

    // 4. Preemptive layer-sliced prefill cursor progression & reset invariant
    auto r2 = make_req("conf-sliced-2", 8, 16);
    const int slice_layers = std::max(1, pkg.num_layers() / 2);
    bool chunk_done = false;
    StepOutput s_out{};
    int guard_iters = 0;
    while (!chunk_done) {
        check(++guard_iters <= pkg.num_layers() + 4,
              "prefill_chunk_sliced() failed to reach chunk_done=true within num_layers+4 iterations");
        auto [done, out] = pkg.prefill_chunk_sliced(
            *r2, 0, 8, /*is_last_chunk=*/true, slice_layers, ExecutionLane::FullChip);
        if (pkg.is_bulk_slice_running()) {
            pkg.sync_bulk_slice();
        }
        chunk_done = done;
        s_out = std::move(out);
        if (!chunk_done) {
            check(s_out.next_token_ids.empty(),
                  "prefill_chunk_sliced() returned non-empty next_token_ids while chunk_done=false");
        }
    }
    check(r2->prefill_layer_cursor == 0,
          "prefill_chunk_sliced() MUST reset req.prefill_layer_cursor to 0 upon returning chunk_done=true");
    check(s_out.next_token_ids.size() == 1,
          "prefill_chunk_sliced(..., is_last_chunk=true) MUST emit 1 token when chunk_done=true");
    r2->prefill_cursor = 8;
    r2->output_token_ids.push_back(s_out.next_token_ids[0]);
    r2->pending_draft_tokens = s_out.draft_next_tokens;
    r2->state = RequestState::Decoding;

    // 5. Core decode_step invariant (always works as fallback)
    std::vector<GenerationRequest*> batch = {r1.get(), r2.get()};
    auto dec_outs = pkg.decode_step(batch);
    check(dec_outs.size() == batch.size(), "decode_step() must return one StepOutput per input request");
    for (auto* r : batch) {
        auto it = dec_outs.find(r->request_id);
        check(it != dec_outs.end(), "decode_step() missing output entry for request " + r->request_id);
        check(it->second.next_token_ids.size() == 1,
              "decode_step() must emit exactly 1 token per request");
        r->output_token_ids.push_back(it->second.next_token_ids[0]);
    }

    // 6. Speculative decode + async shadow-streaming order invariant
    if (pkg.supports_speculative()) {
        StepOutput solo = pkg.spec_decode_step(*r1, /*burst_steps=*/1, ExecutionLane::FullChip);
        check(!solo.next_token_ids.empty(), "spec_decode_step() must emit >= 1 accepted token");
        check(static_cast<int>(solo.next_token_ids.size()) <= caps.max_spec_block,
              "spec_decode_step(burst=1) emitted more tokens than capabilities().max_spec_block");
        check(solo.used_spec_decode || solo.used_aql_switch,
              "spec_decode_step() MUST set StepOutput::used_spec_decode=true (or legacy used_aql_switch=true)");
        check(solo.spec_steps_executed >= 1,
              "spec_decode_step() MUST set spec_steps_executed >= 1");
        check(static_cast<int>(solo.draft_next_tokens.size()) <= caps.max_spec_block - 1,
              "spec_decode_step() draft_next_tokens length exceeds max_spec_block - 1");
        for (int32_t t : solo.next_token_ids) r1->output_token_ids.push_back(t);
        r1->pending_draft_tokens = solo.draft_next_tokens;
        ElasticSpecPlan plan{};
        if (!pkg.plan_elastic_spec(batch, LaminarConfig{}, /*batch_accept_ema=*/2.0, plan)) {
            int w = caps.snap_spec_width_bucket(std::min(4, caps.max_spec_block));
            plan.req_w.assign(batch.size(), w);
            plan.max_w = w;
            plan.total_active_rows = w * static_cast<int>(batch.size());
            plan.is_ragged = false;
        }
        if (pkg.supports_gpu_resident_batch(batch) &&
            pkg.spec_decode_batch_launch_async(batch, /*burst_steps=*/1, &plan, ExecutionLane::FullChip)) {
            auto first = pkg.spec_decode_batch_collect_async();
            check(first.size() == batch.size(),
                  "spec_decode_batch_collect_async() must return outputs for all requests in the batch");
            // Exact shadow-streaming order: call continue_async() BEFORE committing `first` to output_token_ids!
            bool continued = pkg.spec_decode_batch_continue_async(/*burst_steps=*/1);
            for (auto* r : batch) {
                auto it = first.find(r->request_id);
                check(it != first.end() && !it->second.next_token_ids.empty(),
                      "spec_decode_batch_collect_async() returned empty tokens for " + r->request_id);
                check(it->second.used_spec_decode || it->second.used_aql_switch,
                      "spec_decode_batch_collect_async() MUST set used_spec_decode=true");
                check(static_cast<int>(it->second.draft_next_tokens.size()) <= caps.max_spec_block - 1,
                      "spec_decode_batch_collect_async() draft_next_tokens exceeds max_spec_block - 1");
                for (int32_t t : it->second.next_token_ids) r->output_token_ids.push_back(t);
                r->pending_draft_tokens = it->second.draft_next_tokens;
            }
            if (continued) {
                auto second = pkg.spec_decode_batch_collect_async();
                check(second.size() == batch.size(),
                      "spec_decode_batch_continue_async() follow-up collect missed batch requests");
                for (auto* r : batch) {
                    auto it = second.find(r->request_id);
                    check(it != second.end() && !it->second.next_token_ids.empty(),
                          "shadow-continued batch step emitted empty tokens for " + r->request_id);
                    for (int32_t t : it->second.next_token_ids) r->output_token_ids.push_back(t);
                }
            }
        }
    }

    // 7. Request completion hooks & runtime_info() JSON object
    pkg.on_requests_finished(batch);
    Json info = pkg.runtime_info();
    check(info.is_object(), "runtime_info() must return a JSON object");
}

std::unique_ptr<ModelPackage> ModelRegistry::create(const LaminarConfig& cfg) {
    namespace fs = std::filesystem;
    LaminarConfig resolved_cfg = cfg;
    HfHubOptions hf_opts;
    hf_opts.revision = cfg.revision;
    hf_opts.cache_dir = cfg.hf_cache_dir;
    hf_opts.offline = cfg.hf_offline;
    hf_opts.max_concurrency = cfg.hf_download_concurrency;

    HfResolvedRepo hf_repo;
    bool is_hf = is_hf_repo_spec(cfg.model_path);
    if (is_hf) {
        if (resolved_cfg.served_model_name.empty()) {
            resolved_cfg.served_model_name = parse_hf_repo_spec(cfg.model_path, cfg.revision.empty() ? "main" : cfg.revision).repo_id;
        }
        hf_repo = hf_resolve_config_only(cfg.model_path, hf_opts);
        resolved_cfg.model_path = hf_repo.snapshot_dir;
    }

    fs::path cfg_path = fs::path(resolved_cfg.model_path) / "config.json";
    if (!fs::exists(cfg_path)) {
        throw std::runtime_error("Model config.json not found: " + cfg_path.string());
    }
    Json hf_cfg = Json::parse_file(cfg_path.string());

    ModelPackageResolution res = resolve(hf_cfg);
    std::fprintf(stderr, "[laminar] Selected model package '%s' via %s (%s)\n",
                 res.package_name.c_str(), res.matched_by.c_str(),
                 res.plugin_path.empty() ? "static" : res.plugin_path.c_str());

    if (!res.registration->supported_tp_sizes.empty()) {
        bool ok = false;
        for (int tp : res.registration->supported_tp_sizes) if (tp == resolved_cfg.tp_size) ok = true;
        if (!ok) {
            std::string tps;
            for (size_t i = 0; i < res.registration->supported_tp_sizes.size(); ++i) {
                if (i) tps += ",";
                tps += std::to_string(res.registration->supported_tp_sizes[i]);
            }
            throw std::runtime_error("Model package '" + res.package_name + "' does not support --tp-size " +
                                     std::to_string(resolved_cfg.tp_size) + " (supported: [" + tps + "])");
        }
    }

    if (is_hf) {
        hf_download_snapshot_files(hf_repo, hf_opts);
    }
    if (!resolved_cfg.draft_model_path.empty() && is_hf_repo_spec(resolved_cfg.draft_model_path)) {
        resolved_cfg.draft_model_path = resolve_model_path_or_hf(resolved_cfg.draft_model_path, hf_opts);
    }

    auto pkg = res.registration->create(resolved_cfg, hf_cfg);
    validate_model_package_contract(*pkg, resolved_cfg.tp_size);
    return pkg;
}
int load_default_model_plugins(const std::string& plugin_dir, bool eager) {
    namespace fs = std::filesystem;
    int loaded = 0;
    if (!plugin_dir.empty()) {
        loaded += ModelRegistry::instance().load_plugins_from_dir(plugin_dir, eager);
    } else {
        // Resolve `<exe_dir>/models` via /proc/self/exe (works regardless of cwd!)
        char exe_buf[4096];
        ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (n > 0) {
            exe_buf[n] = '\0';
            fs::path exe_models = fs::path(exe_buf).parent_path() / "models";
            loaded += ModelRegistry::instance().load_plugins_from_dir(exe_models.string(), eager);
        }
    }
    if (const char* env_dir = std::getenv("LAMINAR_MODEL_PLUGIN_DIR"); env_dir && env_dir[0] != '\0') {
        loaded += ModelRegistry::instance().load_plugins_from_dir(env_dir, eager);
    }
    return loaded;
}

}  // namespace laminar
