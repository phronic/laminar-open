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
