// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>

namespace laminar {

/// Container-aware (Docker / Kubernetes cgroup v2 & v1 + `/proc/meminfo`) host RAM probe.
struct HostMemoryInfo {
    uint64_t host_total_bytes = 0;       // `/proc/meminfo` MemTotal
    uint64_t host_available_bytes = 0;   // `/proc/meminfo` MemAvailable
    uint64_t cgroup_limit_bytes = 0;     // 0 if unbounded / bare-metal
    uint64_t cgroup_used_bytes = 0;      // Non-reclaimable cgroup memory in use
    uint64_t cgroup_available_bytes = 0; // cgroup_limit_bytes - cgroup_used_bytes (0 if unbounded)
    uint64_t effective_available_bytes = 0;
    bool cgroup_limited = false;
    std::string cgroup_source;           // "cgroupv2", "cgroupv1", or "host"
};

/// Result of auto-sizing CPU RAM L2 KV and State caches.
struct AutoRamCacheBudget {
    HostMemoryInfo mem;
    size_t kv_cache_bytes = 0;
    size_t state_cache_bytes = 0;
    double target_fraction = 0.80;
    int dp_replicas = 1;
};

/// Probe available RAM respecting Docker/Kubernetes cgroup v2 (`memory.max`, `memory.high`,
/// `memory.current`, `memory.stat`) and cgroup v1 (`memory.limit_in_bytes`, `memory.usage_in_bytes`,
/// `memory.stat`) limits as well as `/proc/meminfo`.
/// Optional overrides (`cgroup_v2_dir`, `cgroup_v1_dir`, `meminfo_path`) exist for deterministic testing.
HostMemoryInfo probe_host_memory(const std::string& meminfo_path = "/proc/meminfo",
                                 const std::string& cgroup_v2_dir = "",
                                 const std::string& cgroup_v1_dir = "");

/// Compute automatic CPU L2 KV + State cache sizes from `target_fraction` (default 0.80) of
/// container-aware available RAM, dividing cleanly across `dp_replicas` when `--dp-size > 1`.
/// - `cpu_kv_cache_mb < 0`  -> auto-size KV cache
/// - `cpu_kv_cache_mb == 0` -> KV cache disabled
/// - `cpu_kv_cache_mb > 0`  -> explicit MiB override
/// - Same semantics for `cpu_state_cache_mb` (auto-sized only when `has_state_cache` is true).
AutoRamCacheBudget resolve_ram_cache_budget(int64_t cpu_kv_cache_mb,
                                            int64_t cpu_state_cache_mb,
                                            double target_fraction,
                                            bool has_kv_backend,
                                            bool has_state_cache,
                                            size_t state_bytes_per_slot,
                                            int dp_replicas = 1,
                                            const HostMemoryInfo* override_mem = nullptr);

}  // namespace laminar
