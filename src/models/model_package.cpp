// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/model_package.hpp"

#include <filesystem>
#include <stdexcept>

namespace laminar {

// Forward declaration for built-in packages (add 1 line here when adding a new model package!)
void register_mimo_v2_package();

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

std::vector<std::string> ModelRegistry::list_packages() const {
    std::vector<std::string> names;
    names.reserve(regs_.size());
    for (const auto& r : regs_) names.push_back(r.name);
    return names;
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
    throw std::runtime_error(
        "No registered Laminar C++ model package matched model_type='" +
        hf_cfg.at("model_type").as_string() + "'");
}

void register_builtin_model_packages() {
    register_mimo_v2_package();
}

}  // namespace laminar
