// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/json.hpp"
#include "laminar/core/kv_cache.hpp"
#include "laminar/core/types.hpp"
#include "laminar/models/model_package.hpp"
#include "laminar/parsers/parsers.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace laminar {

/// Non-batching preemptive continuous scheduler running in a dedicated C++ worker thread.
/// Express Decode preempts between bounded prefill chunks so long prompts never stall ITL;
/// solo greedy decode routes straight to the 4-GPU Zero-CU HSA/AQL Packet Switch burst!
class LaminarScheduler {
public:
    LaminarScheduler(const LaminarConfig& cfg, ModelPackage& model);
    ~LaminarScheduler();

    LaminarScheduler(const LaminarScheduler&) = delete;
    LaminarScheduler& operator=(const LaminarScheduler&) = delete;

    void start();
    void stop();

    /// Submit a request (takes shared ownership). Callback `req->on_delta` is invoked on each step and on completion.
    void submit(std::shared_ptr<GenerationRequest> req);

    /// Abort an in-flight request (e.g. client HTTP disconnect).
    void abort(const std::string& request_id);

    /// Snapshot live Prometheus/JSON scheduler & KV-cache metrics.
    Json snapshot_metrics() const;

private:
    struct ActiveState {
        std::shared_ptr<GenerationRequest> req;
        std::unique_ptr<ChatResponseParser> parser;
        RequestCacheAllocation cache_alloc;
        bool cache_restore_pending = false;
        size_t emitted_text_len = 0;
        std::string decoded_bytes;       // Incremental raw decoded byte buffer (O(accepted) per step, never O(L)!)
        bool seen_tool_calls = false;
    };

    void worker_loop();
    bool step_once();
    void admit_waiting();
    void handle_new_tokens(const std::string& rid, const StepOutput& out);
    void finalize_request_locked(const std::string& rid, FinishReason reason);

    LaminarConfig cfg_;
    ModelPackage& model_;
    PagedKVCacheManager kv_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::thread worker_;

    std::deque<std::string> waiting_;
    std::deque<std::string> prefilling_;
    std::vector<std::string> decoding_;
    std::unordered_map<std::string, ActiveState> active_;
    int decode_turns_since_prefill_ = 0;

    // Metrics
    std::chrono::steady_clock::time_point started_at_ = std::chrono::steady_clock::now();
    int64_t requests_total_ = 0;
    int64_t requests_completed_ = 0;
    int64_t requests_aborted_ = 0;
    int64_t prompt_tokens_total_ = 0;
    int64_t cached_prompt_tokens_total_ = 0;
    int64_t completion_tokens_total_ = 0;
    int64_t spec_steps_total_ = 0;
    int64_t spec_accepted_tokens_total_ = 0;
    int64_t aql_burst_steps_total_ = 0;
    int64_t prefill_chunks_total_ = 0;
    int64_t preemptions_total_ = 0;
    int64_t piggyback_steps_total_ = 0;
    int64_t piggyback_prefill_tokens_total_ = 0;
    double last_decode_step_ms_ = 0.0;
    double last_prefill_chunk_ms_ = 0.0;
    // Online closed-loop memory-hierarchy contention controller for Spatial Dual-Queue:
    // compares real `spatial_dec_ms_ema_` vs `fullchip_dec_ms_ema_` and auto-switches
    // to Zero-Save Cooperative Full-Chip slicing if HBM3e/xGMI bandwidth saturates!
    double fullchip_dec_ms_ema_ = 0.0;
    double spatial_dec_ms_ema_ = 0.0;
    int spatial_probe_samples_ = 0;
    bool spatial_throttled_by_hbm_ = false;
    std::vector<std::string> last_woven_batch_ids_;
};

}  // namespace laminar
