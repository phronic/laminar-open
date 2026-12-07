// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/json.hpp"
#include "laminar/core/kv_cache.hpp"
#include "laminar/core/types.hpp"
#include "laminar/models/model_package.hpp"
#include "laminar/parsers/parsers.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace laminar {

/// Disjoint finite buckets on the observation path; snapshots expose cumulative counts.
struct PromHistogram {
    explicit PromHistogram(std::initializer_list<double> boundaries);
    void observe(double value, uint64_t weight = 1);
    Json snapshot(bool milliseconds = false) const;

    std::vector<double> bounds;
    std::vector<uint64_t> bucket_counts;
    double sum = 0.0;
    uint64_t count = 0;
};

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
    struct LoadsSnapshot {
        int waiting = 0;
        int prefilling = 0;
        int decoding = 0;
        int kv_free_slots = 0;
        int kv_active_slots = 0;
        int kv_total_slots = 0;
    };
    LoadsSnapshot snapshot_loads() const;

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
    struct StepContext;
    bool try_run_decode_step(const StepContext& sc);
    bool try_run_prefill_batch_step(const StepContext& sc, bool& split_wave_body);
    bool run_single_prefill_chunk_step(const StepContext& sc, bool split_wave_body);
    void maybe_log_stats();
    void admit_waiting();
    void poll_pending_restores();
    void handle_new_tokens(const std::string& rid, const StepOutput& out);
    void finalize_request_locked(const std::string& rid, FinishReason reason, EngineOutputDelta* merged_delta = nullptr);
    void flush_deferred_finals();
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
    void sync_queue_atomics_locked() {
        atomic_waiting_.store(static_cast<int>(waiting_.size()) + intake_pending_.load(std::memory_order_relaxed),
                              std::memory_order_relaxed);
        atomic_prefilling_.store(static_cast<int>(prefilling_.size()), std::memory_order_relaxed);
        atomic_decoding_.store(static_cast<int>(decoding_.size()), std::memory_order_relaxed);
    }
    std::atomic<int> atomic_waiting_{0};
    std::atomic<int> atomic_prefilling_{0};
    std::atomic<int> atomic_decoding_{0};
    std::atomic<uint64_t> work_seq_{0};
    std::atomic<bool> worker_sleeping_{false};
    // Lock-decoupled MPSC intake queue: 16 HTTP reactors push here in ~15ns without contending on mu_ or KV cache!
    mutable std::mutex intake_mu_;
    std::vector<ActiveState> intake_q_;
    std::vector<ActiveState> intake_local_;
    std::atomic<int> intake_pending_{0};
    int active_timeout_reqs_ = 0;
    struct DeferredFinal {
        std::shared_ptr<GenerationRequest> req;
        EngineOutputDelta delta;
    };
    std::vector<DeferredFinal> deferred_finals_;
    std::vector<int32_t> scratch_committed_;
    std::string cached_rp_name_;
    std::string cached_tp_name_;
    bool has_rp_ = false;
    bool has_tp_ = false;
    std::unordered_map<std::string, ActiveState> active_;
    int decode_turns_since_prefill_ = 0;
    uint64_t stats_check_tick_ = 0;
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
    PromHistogram ttft_hist_{5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000};
    PromHistogram itl_hist_{1, 2, 5, 10, 20, 35, 50, 100, 250, 500, 1000, 5000};
    PromHistogram e2e_hist_{25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000, 120000};

    struct RequestMetrics {
        RequestMetrics();
        int64_t completed = 0;
        int64_t prompt_tokens = 0;
        int64_t generation_tokens = 0;
        PromHistogram ttft, tpot, e2e;
    };
    std::array<RequestMetrics, 2> stream_metrics_; // Non-streaming, streaming.
    PromHistogram sgl_itl_, sgl_prompt_, sgl_uncached_prompt_, sgl_generation_;
    PromHistogram sgl_queue_{0, .001, .005, .01, .05, .1, .2, .5, 1, 2, 5, 10, 30, 60, 120, 300, 600};
    int64_t finished_device_hits_ = 0;
    int64_t finished_host_hits_ = 0;
    int64_t admitted_device_hits_ = 0;
    int64_t admitted_host_hits_ = 0;
    int64_t prefill_computed_tokens_ = 0;
    int64_t structured_requests_completed_ = 0;
    int64_t spec_draft_tokens_proposed_ = 0;
    int64_t scheduler_iterations_ = 0;
    double scheduler_idle_seconds_ = 0.0;
    double forward_extend_seconds_ = 0.0;
    double forward_decode_seconds_ = 0.0;
    bool graph_enabled_ = false;
    int spec_width_ = 0;

    // Ten 100ms bins keep the rolling generation rate independent of stats logging.
    struct GenerationBin { int64_t tick = -1; int64_t tokens = 0; };
    std::array<GenerationBin, 10> generation_window_{};
    std::vector<std::string> last_woven_batch_ids_;
};

}  // namespace laminar
