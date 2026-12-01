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
    /// Fixed-bucket latency histogram for Prometheus exposition (TTFT, ITL, E2E).
    struct LatencyHistogram {
        static constexpr int kNumBuckets = 12;
        double bounds_ms[kNumBuckets] = {};
        uint64_t bucket_counts[kNumBuckets + 1] = {};  // [0..kNumBuckets-1] <= bound, [kNumBuckets] = +Inf
        double sum_ms = 0.0;
        uint64_t count = 0;

        void init(const std::initializer_list<double>& b) {
            int i = 0;
            for (double v : b) if (i < kNumBuckets) bounds_ms[i++] = v;
        }
        void observe(double ms) {
            if (ms < 0.0) ms = 0.0;
            sum_ms += ms;
            ++count;
            for (int i = 0; i < kNumBuckets; ++i) {
                if (ms <= bounds_ms[i]) ++bucket_counts[i];
            }
            ++bucket_counts[kNumBuckets];
        }
    };

    LaminarScheduler(const LaminarConfig& cfg, ModelPackage& model);
    ~LaminarScheduler();

    LaminarScheduler(const LaminarScheduler&) = delete;
    LaminarScheduler& operator=(const LaminarScheduler&) = delete;

    void start();
    void stop();

    /// Submit a request (takes shared ownership). Callback `req->on_delta` is invoked on each step and on completion.
    /// Always enqueues regardless of `max_waiting_requests` (use `try_submit()` for HTTP 503 backpressure!).
    void submit(std::shared_ptr<GenerationRequest> req);

    /// Enqueue a request if `waiting_` is below `cfg.max_waiting_requests` (0 = unlimited).
    /// Returns `false` immediately on overload so the HTTP layer can return HTTP 503 + `Retry-After`.
    bool try_submit(std::shared_ptr<GenerationRequest> req);

    /// Abort an in-flight request (e.g. client HTTP disconnect or `/abort_request`).
    /// Returns `true` if the request was found and marked aborted.
    bool abort(const std::string& request_id);

    /// Evict all unlocked GPU/CPU KV prefix cache + tandem state checkpoints (`/flush_cache`).
    /// Returns number of GPU KV token slots reclaimed.
    int flush_cache();

    /// Wait until active requests drain or `timeout_ms` elapses (used during graceful SIGTERM shutdown).
    void drain(int timeout_ms);

    /// Snapshot live Prometheus/JSON scheduler, KV-cache, and latency histogram metrics.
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
        int reasoning_tokens = 0;
        std::chrono::steady_clock::time_point last_token_at{};
        bool has_last_token_at = false;
    };

    void worker_loop();
    bool step_once();
    void maybe_log_stats();
    void admit_waiting();
    void handle_new_tokens(const std::string& rid, const StepOutput& out);
    void finalize_request_locked(const std::string& rid, FinishReason reason);
    bool enqueue_request(std::shared_ptr<GenerationRequest> req, bool enforce_backpressure);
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
    int prefill_turns_since_decode_ = 0;
    int piggyback_turns_since_long_prefill_ = 0;
    int prefill_batch_skips_head_ = 0;
    int fast_turns_since_slow_decode_ = 0;
    ExecutionLane active_bulk_lane_ = ExecutionLane::FullChip;
    int active_bulk_tokens_ = 0;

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
    std::chrono::steady_clock::time_point last_log_at_ = std::chrono::steady_clock::now();
    int64_t last_log_prompt_tokens_ = 0;
    int64_t last_log_cached_prompt_tokens_ = 0;
    int64_t last_log_completion_tokens_ = 0;
    int64_t last_log_spec_steps_ = 0;
    int64_t last_log_spec_accepted_ = 0;
    int64_t last_log_aql_steps_ = 0;
    double log_gen_hist_[6]{};
    int log_gen_hist_n_ = 0;
    bool last_log_was_idle_ = true;
    DualQueueController dq_ctrl_;
    int64_t requests_rejected_503_ = 0;
    int64_t requests_timed_out_ = 0;
    LatencyHistogram ttft_hist_;
    LatencyHistogram itl_hist_;
    LatencyHistogram e2e_hist_;
    std::vector<std::string> last_woven_batch_ids_;
};

}  // namespace laminar
