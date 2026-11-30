// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/model_package.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
    regs_.push_back(std::move(reg));
}

bool ModelRegistry::has_package(const std::string& name) const {
    for (const auto& r : regs_) {
        if (r.name == name) return true;
    }
    return false;
}

std::vector<std::string> ModelRegistry::list_packages() const {
    std::vector<std::string> names;
    names.reserve(regs_.size());
    for (const auto& r : regs_) names.push_back(r.name);
    return names;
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

int ModelRegistry::load_plugins_from_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    if (dir.empty()) return 0;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return 0;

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

    int total = 0;
    for (const auto& so : plugins) {
        total += load_plugin(so.string());
    }
    return total;
}

std::unique_ptr<ModelPackage> ModelRegistry::create(const LaminarConfig& cfg) const {
    namespace fs = std::filesystem;
    fs::path cfg_path = fs::path(cfg.model_path) / "config.json";
    if (!fs::exists(cfg_path)) {
        throw std::runtime_error("Model config.json not found: " + cfg_path.string());
    }
    Json hf_cfg = Json::parse_file(cfg_path.string());
    for (const auto& r : regs_) {
        if (r.matches(hf_cfg)) {
            return r.create(cfg, hf_cfg);
        }
    }
    std::string avail;
    for (size_t i = 0; i < regs_.size(); ++i) {
        if (i > 0) avail += ", ";
        avail += regs_[i].name;
    }
    throw std::runtime_error(
        "No registered Laminar model package matched model_type='" +
        hf_cfg.at("model_type").as_string() + "' (loaded packages: [" + avail + "])");
}

int load_default_model_plugins(const std::string& plugin_dir) {
    namespace fs = std::filesystem;
    int loaded = 0;
    if (!plugin_dir.empty()) {
        loaded += ModelRegistry::instance().load_plugins_from_dir(plugin_dir);
    } else {
        // Resolve `<exe_dir>/models` via /proc/self/exe (works regardless of cwd!)
        char exe_buf[4096];
        ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (n > 0) {
            exe_buf[n] = '\0';
            fs::path exe_models = fs::path(exe_buf).parent_path() / "models";
            loaded += ModelRegistry::instance().load_plugins_from_dir(exe_models.string());
        }
    }
    if (const char* env_dir = std::getenv("LAMINAR_MODEL_PLUGIN_DIR"); env_dir && env_dir[0] != '\0') {
        loaded += ModelRegistry::instance().load_plugins_from_dir(env_dir);
    }
    return loaded;
}

}  // namespace laminar
