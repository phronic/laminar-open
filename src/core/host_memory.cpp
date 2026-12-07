// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/host_memory.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace laminar {
namespace {

constexpr uint64_t kUnboundedThreshold = (1ULL << 58);  // >256 PiB sentinel used by cgroup v1/v2

bool read_u64_line(const std::string& path, uint64_t& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string tok;
    if (!(f >> tok)) return false;
    if (tok == "max" || tok == "unlimited" || tok == "-1") return false;
    try {
        size_t pos = 0;
        uint64_t v = std::stoull(tok, &pos);
        if (pos != tok.size()) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

uint64_t read_key_u64(const std::string& path, const std::string& key, bool is_kb) {
    std::ifstream f(path);
    if (!f) return 0;
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() < key.size()) continue;
        if (line.compare(0, key.size(), key) != 0) continue;
        char sep = (line.size() > key.size()) ? line[key.size()] : '\0';
        if (sep != ' ' && sep != '\t' && sep != ':') continue;
        size_t off = key.size() + (sep == ':' ? 1 : 0);
        std::istringstream iss(line.substr(off));
        uint64_t v = 0;
        if (iss >> v) return is_kb ? (v * 1024ULL) : v;
    }
    return 0;
}

// Parse `/proc/self/cgroup` to locate the process's actual cgroup v2 or v1 memory directory
// when not running at the root of `/sys/fs/cgroup`.
void detect_process_cgroup_dirs(std::string& v2_dir, std::string& v1_dir) {
    std::ifstream f("/proc/self/cgroup");
    std::string line;
    while (std::getline(f, line)) {
        size_t c1 = line.find(':');
        if (c1 == std::string::npos) continue;
        size_t c2 = line.find(':', c1 + 1);
        if (c2 == std::string::npos) continue;
        std::string ctrl = line.substr(c1 + 1, c2 - c1 - 1);
        std::string rel = line.substr(c2 + 1);
        if (rel.empty() || rel[0] != '/') rel = "/" + rel;
        if (ctrl.empty()) {
            // cgroup v2 unified hierarchy
            std::string cand = "/sys/fs/cgroup" + (rel == "/" ? "" : rel);
            if (std::filesystem::exists(cand + "/memory.current")) {
                v2_dir = cand;
            } else if (std::filesystem::exists("/sys/fs/cgroup/memory.current")) {
                v2_dir = "/sys/fs/cgroup";
            }
        } else {
            // cgroup v1: check if `memory` is one of the comma-separated controllers
            size_t p = 0;
            bool is_mem = false;
            while (p <= ctrl.size()) {
                size_t cm = ctrl.find(',', p);
                std::string tok = (cm == std::string::npos) ? ctrl.substr(p) : ctrl.substr(p, cm - p);
                if (tok == "memory") { is_mem = true; break; }
                if (cm == std::string::npos) break;
                p = cm + 1;
            }
            if (is_mem) {
                std::string cand = "/sys/fs/cgroup/memory" + (rel == "/" ? "" : rel);
                if (std::filesystem::exists(cand + "/memory.limit_in_bytes")) {
                    v1_dir = cand;
                } else if (std::filesystem::exists("/sys/fs/cgroup/memory/memory.limit_in_bytes")) {
                    v1_dir = "/sys/fs/cgroup/memory";
                }
            }
        }
    }
    if (v2_dir.empty() && std::filesystem::exists("/sys/fs/cgroup/memory.current")) {
        v2_dir = "/sys/fs/cgroup";
    }
    if (v1_dir.empty() && std::filesystem::exists("/sys/fs/cgroup/memory/memory.limit_in_bytes")) {
        v1_dir = "/sys/fs/cgroup/memory";
    }
}

// Walk ancestor cgroup directories up to `root_dir` to find the tightest memory limit and available headroom
// (critical in nested Kubernetes/systemd slices where the pod limit is set on a parent cgroup!).
bool probe_cgroup_v2(const std::string& leaf_dir, const std::string& stop_root, HostMemoryInfo& out) {
    if (leaf_dir.empty() || !std::filesystem::exists(leaf_dir + "/memory.current")) return false;
    namespace fs = std::filesystem;
    fs::path cur = fs::path(leaf_dir).lexically_normal();
    fs::path stop = stop_root.empty() ? cur : fs::path(stop_root).lexically_normal();

    uint64_t best_limit = std::numeric_limits<uint64_t>::max();
    uint64_t best_avail = std::numeric_limits<uint64_t>::max();
    uint64_t best_used = 0;
    bool found_limit = false;

    for (int depth = 0; depth < 32; ++depth) {
        const std::string dir = cur.string();
        uint64_t cur_bytes = 0;
        if (read_u64_line(dir + "/memory.current", cur_bytes)) {
            uint64_t lim = std::numeric_limits<uint64_t>::max();
            uint64_t v = 0;
            if (read_u64_line(dir + "/memory.max", v) && v > 0 && v < kUnboundedThreshold) lim = std::min(lim, v);
            if (read_u64_line(dir + "/memory.high", v) && v > 0 && v < kUnboundedThreshold) lim = std::min(lim, v);
            if (lim < std::numeric_limits<uint64_t>::max()) {
                const std::string stat_path = dir + "/memory.stat";
                const uint64_t file_b = read_key_u64(stat_path, "file", false);
                const uint64_t shmem_b = read_key_u64(stat_path, "shmem", false);
                const uint64_t inact_file = read_key_u64(stat_path, "inactive_file", false);
                const uint64_t act_file = read_key_u64(stat_path, "active_file", false);
                const uint64_t slab_recl = read_key_u64(stat_path, "slab_reclaimable", false);
                // Reclaimable file page cache excludes tmpfs/shmem (which cannot be dropped without swap).
                const uint64_t file_recl = (file_b > shmem_b) ? (file_b - shmem_b) : (inact_file + act_file);
                const uint64_t reclaimable = file_recl + slab_recl;
                const uint64_t non_recl = (cur_bytes > reclaimable) ? (cur_bytes - reclaimable) : 0ULL;
                const uint64_t avail = (lim > non_recl) ? (lim - non_recl) : 0ULL;
                if (!found_limit || avail < best_avail) {
                    found_limit = true;
                    best_limit = lim;
                    best_used = non_recl;
                    best_avail = avail;
                }
            }
        }
        if (cur == stop || !cur.has_parent_path() || cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }
    if (!found_limit) return false;
    out.cgroup_limited = true;
    out.cgroup_limit_bytes = best_limit;
    out.cgroup_used_bytes = best_used;
    out.cgroup_available_bytes = best_avail;
    out.cgroup_source = "cgroupv2";
    return true;
}

bool probe_cgroup_v1(const std::string& leaf_dir, const std::string& stop_root, HostMemoryInfo& out) {
    if (leaf_dir.empty() || !std::filesystem::exists(leaf_dir + "/memory.limit_in_bytes")) return false;
    namespace fs = std::filesystem;
    fs::path cur = fs::path(leaf_dir).lexically_normal();
    fs::path stop = stop_root.empty() ? cur : fs::path(stop_root).lexically_normal();

    uint64_t best_limit = std::numeric_limits<uint64_t>::max();
    uint64_t best_avail = std::numeric_limits<uint64_t>::max();
    uint64_t best_used = 0;
    bool found_limit = false;

    for (int depth = 0; depth < 32; ++depth) {
        const std::string dir = cur.string();
        uint64_t lim = 0, usage = 0;
        if (read_u64_line(dir + "/memory.limit_in_bytes", lim) &&
            read_u64_line(dir + "/memory.usage_in_bytes", usage) &&
            lim > 0 && lim < kUnboundedThreshold) {
            const std::string stat_path = dir + "/memory.stat";
            // In cgroup v1, `hierarchical_memory_limit` captures parent limits even when leaf is unbounded.
            uint64_t hier_lim = read_key_u64(stat_path, "hierarchical_memory_limit", false);
            if (hier_lim > 0 && hier_lim < kUnboundedThreshold) lim = std::min(lim, hier_lim);
            const uint64_t total_inact_file = read_key_u64(stat_path, "total_inactive_file", false);
            const uint64_t total_act_file = read_key_u64(stat_path, "total_active_file", false);
            const uint64_t inact_file = read_key_u64(stat_path, "inactive_file", false);
            const uint64_t act_file = read_key_u64(stat_path, "active_file", false);
            const uint64_t file_recl = (total_inact_file + total_act_file > 0)
                                           ? (total_inact_file + total_act_file)
                                           : (inact_file + act_file);
            const uint64_t non_recl = (usage > file_recl) ? (usage - file_recl) : 0ULL;
            const uint64_t avail = (lim > non_recl) ? (lim - non_recl) : 0ULL;
            if (!found_limit || avail < best_avail) {
                found_limit = true;
                best_limit = lim;
                best_used = non_recl;
                best_avail = avail;
            }
        }
        if (cur == stop || !cur.has_parent_path() || cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }
    if (!found_limit) return false;
    out.cgroup_limited = true;
    out.cgroup_limit_bytes = best_limit;
    out.cgroup_used_bytes = best_used;
    out.cgroup_available_bytes = best_avail;
    out.cgroup_source = "cgroupv1";
    return true;
}

}  // namespace

HostMemoryInfo probe_host_memory(const std::string& meminfo_path,
                                 const std::string& cgroup_v2_dir,
                                 const std::string& cgroup_v1_dir) {
    HostMemoryInfo info;
    info.cgroup_source = "host";
    info.host_total_bytes = read_key_u64(meminfo_path, "MemTotal", /*is_kb=*/true);
    info.host_available_bytes = read_key_u64(meminfo_path, "MemAvailable", /*is_kb=*/true);
    if (info.host_available_bytes == 0 && info.host_total_bytes > 0) {
        const uint64_t mem_free = read_key_u64(meminfo_path, "MemFree", /*is_kb=*/true);
        const uint64_t buffers = read_key_u64(meminfo_path, "Buffers", /*is_kb=*/true);
        const uint64_t cached = read_key_u64(meminfo_path, "Cached", /*is_kb=*/true);
        const uint64_t shmem = read_key_u64(meminfo_path, "Shmem", /*is_kb=*/true);
        const uint64_t reclaim = (cached > shmem) ? (cached - shmem) : 0ULL;
        info.host_available_bytes = mem_free + buffers + reclaim;
    }

    std::string v2 = cgroup_v2_dir;
    std::string v1 = cgroup_v1_dir;
    const bool explicit_test_dirs = (!cgroup_v2_dir.empty() || !cgroup_v1_dir.empty());
    if (!explicit_test_dirs) {
        detect_process_cgroup_dirs(v2, v1);
    }

    const std::string v2_stop = explicit_test_dirs ? v2 : "/sys/fs/cgroup";
    const std::string v1_stop = explicit_test_dirs ? v1 : "/sys/fs/cgroup/memory";

    if (!probe_cgroup_v2(v2, v2_stop, info)) {
        (void)probe_cgroup_v1(v1, v1_stop, info);
    }

    // Ignore cgroup limits that exceed physical host RAM (common on default Docker setups).
    if (info.cgroup_limited && info.host_total_bytes > 0 && info.cgroup_limit_bytes >= info.host_total_bytes) {
        if (info.cgroup_available_bytes >= info.host_available_bytes) {
            info.cgroup_limited = false;
            info.cgroup_source = "host";
        }
    }

    if (info.cgroup_limited) {
        info.effective_available_bytes = (info.host_available_bytes > 0)
                                             ? std::min(info.host_available_bytes, info.cgroup_available_bytes)
                                             : info.cgroup_available_bytes;
    } else {
        info.effective_available_bytes = info.host_available_bytes;
    }
    return info;
}

AutoRamCacheBudget resolve_ram_cache_budget(int64_t cpu_kv_cache_mb,
                                            int64_t cpu_state_cache_mb,
                                            double target_fraction,
                                            bool has_kv_backend,
                                            bool has_state_cache,
                                            size_t state_bytes_per_slot,
                                            int dp_replicas,
                                            const HostMemoryInfo* override_mem) {
    AutoRamCacheBudget out;
    out.target_fraction = std::clamp(target_fraction, 0.05, 0.95);
    out.dp_replicas = std::max(1, dp_replicas);
    if (const char* dp_env = std::getenv("LAMINAR_DP_REPLICAS"); dp_env && *dp_env) {
        int env_dp = std::atoi(dp_env);
        if (env_dp > 0) out.dp_replicas = std::max(out.dp_replicas, env_dp);
    }

    const bool auto_kv = (cpu_kv_cache_mb < 0) && has_kv_backend;
    const bool auto_state = (cpu_state_cache_mb < 0) && has_state_cache;

    if (cpu_kv_cache_mb > 0 && has_kv_backend) {
        out.kv_cache_bytes = static_cast<size_t>(cpu_kv_cache_mb) * 1024ULL * 1024ULL;
    }
    if (cpu_state_cache_mb > 0 && has_state_cache) {
        out.state_cache_bytes = static_cast<size_t>(cpu_state_cache_mb) * 1024ULL * 1024ULL;
    }

    if (!auto_kv && !auto_state) return out;

    out.mem = override_mem ? *override_mem : probe_host_memory();
    const uint64_t eff_avail = out.mem.effective_available_bytes;
    if (eff_avail == 0) return out;

    // Reserve OS/runtime safety headroom (at least 4 GiB, or 20% when eff_avail <= 20 GiB).
    const uint64_t min_headroom = std::min<uint64_t>(4ULL * 1024 * 1024 * 1024, eff_avail / 5);
    const uint64_t max_safe = (eff_avail > min_headroom) ? (eff_avail - min_headroom) : 0ULL;
    uint64_t total_budget = std::min<uint64_t>(
        max_safe,
        static_cast<uint64_t>(static_cast<double>(eff_avail) * out.target_fraction));
    total_budget /= static_cast<uint64_t>(out.dp_replicas);

    // Subtract any explicit user-pinned counterpart from the shared per-replica RAM pool.
    uint64_t remaining = total_budget;
    if (!auto_kv && out.kv_cache_bytes > 0) {
        remaining = (remaining > out.kv_cache_bytes) ? (remaining - out.kv_cache_bytes) : 0ULL;
    }
    if (!auto_state && out.state_cache_bytes > 0) {
        remaining = (remaining > out.state_cache_bytes) ? (remaining - out.state_cache_bytes) : 0ULL;
    }

    constexpr uint64_t kAlignBytes = 64ULL * 1024 * 1024;  // 64 MiB alignment
    if (auto_state) {
        // Allocate ~8% of the RAM budget to recurrent/SWA-ring state checkpoints (min 512 MiB,
        // capped at 32 GiB or 4096 checkpoints when state_bytes_per_slot is known) so long multi-turn
        // sessions hold thousands of SWA checkpoints while >92% of RAM stays available for KV tokens.
        uint64_t st_target = auto_kv ? (remaining / 12) : remaining;
        uint64_t st_cap = 32ULL * 1024 * 1024 * 1024;
        if (state_bytes_per_slot > 0) {
            const uint64_t max_ckpts_bytes = static_cast<uint64_t>(state_bytes_per_slot) * 4096ULL;
            st_cap = std::min(st_cap, std::max<uint64_t>(512ULL * 1024 * 1024, max_ckpts_bytes));
        }
        if (auto_kv) {
            st_target = std::clamp<uint64_t>(st_target,
                                             std::min<uint64_t>(512ULL * 1024 * 1024, remaining / 4),
                                             std::min<uint64_t>(st_cap, remaining / 2));
        }
        st_target = (st_target / kAlignBytes) * kAlignBytes;
        if (st_target == 0 && state_bytes_per_slot > 0 && remaining >= state_bytes_per_slot) {
            st_target = state_bytes_per_slot;
        }
        out.state_cache_bytes = static_cast<size_t>(st_target);
        remaining = (remaining > st_target) ? (remaining - st_target) : 0ULL;
    }

    if (auto_kv) {
        uint64_t kv_target = (remaining / kAlignBytes) * kAlignBytes;
        if (kv_target == 0) kv_target = remaining;
        out.kv_cache_bytes = static_cast<size_t>(kv_target);
    }

    return out;
}

}  // namespace laminar
