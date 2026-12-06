// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"

#include <atomic>
#include <string>
#include <vector>

namespace laminar {

/// Native multi-replica Data-Parallel (DP x TP) supervisor + prefix-aware / load-balanced
/// HTTP/SSE reverse proxy (e.g. `--dp-size 2 --tp-size 4` on 8x MI325X).
///
/// Spawns `cfg.dp_size` isolated `laminar serve --dp-size 1 --tp-size <tp>` worker processes,
/// partitioning `ROCR_VISIBLE_DEVICES` (or `0..dp*tp-1`) cleanly into disjoint GPU groups so
/// every replica owns dedicated HSA/AQL queues, hipBLASLt plans, and radix KV pools with zero
/// cross-replica contention, exposed on a single OpenAI-compatible `--host:--port` endpoint.
class DpProxyServer {
public:
    DpProxyServer(const LaminarConfig& cfg, std::string exe_path, std::vector<std::string> raw_args);
    ~DpProxyServer();

    DpProxyServer(const DpProxyServer&) = delete;
    DpProxyServer& operator=(const DpProxyServer&) = delete;

    /// Spawn workers, wait for readiness, then relay requests on nonblocking epoll reactors.
    int run();

    /// Signal graceful shutdown (also safe to invoke from SIGINT/SIGTERM handler).
    void stop();

private:
    LaminarConfig cfg_;
    std::string exe_path_;
    std::vector<std::string> raw_args_;
    std::atomic<bool> stop_{false};
    const int wake_fd_;  // Latched shutdown event shared by all reactors; valid until destruction.
};

}  // namespace laminar
