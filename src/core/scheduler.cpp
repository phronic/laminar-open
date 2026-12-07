// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/scheduler.hpp"

#include "laminar/core/sampler.hpp"
#include "laminar/core/host_memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <unistd.h>
namespace laminar {

namespace {

/// Strip incomplete trailing UTF-8 multibyte sequence so streaming deltas never split a codepoint.
size_t utf8_safe_prefix_len(const std::string& s) {
    if (s.empty()) return 0;
    // Check last up to 3 bytes for incomplete UTF-8 lead byte
    size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0x80) == 0) return n;  // ASCII -> complete
        if ((c & 0xC0) == 0xC0) {       // Found lead byte
            size_t need = 1;
            if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            return (back < need) ? (n - back) : n;
        }
    }
    return n;
}

/// Replace any lone/invalid UTF-8 byte sequences with U+FFFD so JSON responses are always valid UTF-8.
void sanitize_utf8_inplace(std::string& s) {
    const size_t n = s.size();
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    size_t i = 0;
    while (i < n && p[i] < 0x80) ++i;
    if (i == n) return;  // Zero-alloc fast path for pure ASCII!
    std::string out;
    out.reserve(n);
    out.append(s.data(), i);
    while (i < n) {
        unsigned char c = p[i];
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n && (p[i + 1] & 0xC0) == 0x80 && c >= 0xC2) {
            out.append(s.data() + i, 2);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n && (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80) {
            out.append(s.data() + i, 3);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n && c <= 0xF4 &&
                   (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80 && (p[i + 3] & 0xC0) == 0x80) {
            out.append(s.data() + i, 4);
            i += 4;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }
    s.swap(out);
}

}  // namespace

namespace {

constexpr std::initializer_list<double> kInterTokenSeconds{
    .002, .004, .006, .008, .01, .015, .02, .025, .03, .035, .04, .06, .08, .1, .2, .4, .6, .8, 1, 2, 4, 6, 8};
constexpr std::initializer_list<double> kTokenLengths{
    100, 300, 500, 700, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 15000, 20000, 30000,
    40000, 60000, 80000, 100000, 200000};

int64_t generation_tick(std::chrono::steady_clock::time_point now) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() / 100;
}

double forward_seconds(const StepOutput& out) {
    // Native burst execution reports a per-verify-step mean, not elapsed time for the whole burst.
    return out.step_ms * .001 * std::max(1, out.spec_steps_executed);
}

ModelCacheSpec build_effective_cache_spec(const LaminarConfig& cfg, const ModelPackage& model) {
    ModelCacheSpec spec = model.cache_spec();
    if (cfg.kv_page_size > 0) spec.page_size = cfg.kv_page_size;
    return spec;
}

PagedKVCacheManager build_kv_cache_manager(const LaminarConfig& cfg, ModelPackage& model) {
    const ModelCacheSpec spec = build_effective_cache_spec(cfg, model);
    const int kv_slots =
        model.effective_kv_pool_tokens() > 0 ? model.effective_kv_pool_tokens() : std::max(256, cfg.kv_pool_tokens);
    const int state_slots = model.effective_state_pool_slots() > 0
        ? model.effective_state_pool_slots()
        : (cfg.swa_ring_pool ? std::max(cfg.state_pool_slots, cfg.max_num_seqs * 2) : cfg.state_pool_slots);
    auto kv_be = model.kv_transfer_backend();
    auto st_be = model.state_transfer_backend();
    const bool has_state_cache = spec.has_recurrent_state && state_slots > 0 && st_be != nullptr;
    const AutoRamCacheBudget budget = resolve_ram_cache_budget(
        cfg.cpu_kv_cache_mb,
        cfg.cpu_state_cache_mb,
        cfg.cpu_cache_ram_fraction,
        kv_be != nullptr,
        has_state_cache,
        spec.total_state_bytes(),
        std::max(1, cfg.dp_size));
    if ((cfg.cpu_kv_cache_mb < 0 && budget.kv_cache_bytes > 0) ||
        (cfg.cpu_state_cache_mb < 0 && budget.state_cache_bytes > 0)) {
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        if (budget.mem.cgroup_limited) {
            std::fprintf(stderr,
                         "[laminar] Auto-sized RAM L2 cache (%.0f%% of %.1f GiB available via %s, limit %.1f GiB, dp=%d): "
                         "KV=%.1f GiB, State=%.1f GiB\n",
                         budget.target_fraction * 100.0,
                         static_cast<double>(budget.mem.effective_available_bytes) / kGiB,
                         budget.mem.cgroup_source.c_str(),
                         static_cast<double>(budget.mem.cgroup_limit_bytes) / kGiB,
                         budget.dp_replicas,
                         static_cast<double>(budget.kv_cache_bytes) / kGiB,
                         static_cast<double>(budget.state_cache_bytes) / kGiB);
        } else {
            std::fprintf(stderr,
                         "[laminar] Auto-sized RAM L2 cache (%.0f%% of %.1f GiB available host RAM, dp=%d): "
                         "KV=%.1f GiB, State=%.1f GiB\n",
                         budget.target_fraction * 100.0,
                         static_cast<double>(budget.mem.effective_available_bytes) / kGiB,
                         budget.dp_replicas,
                         static_cast<double>(budget.kv_cache_bytes) / kGiB,
                         static_cast<double>(budget.state_cache_bytes) / kGiB);
        }
    }
    return PagedKVCacheManager(
        kv_slots,
        cfg.enable_prefix_cache,
        spec,
        budget.kv_cache_bytes,
        std::move(kv_be),
        parse_write_policy(cfg.hicache_write_policy),
        cfg.hicache_write_through_threshold,
        state_slots,
        budget.state_cache_bytes,
        std::move(st_be));
}
}  // namespace

PromHistogram::PromHistogram(std::initializer_list<double> boundaries)
    : bounds(boundaries), bucket_counts(bounds.size()) {}

void PromHistogram::observe(double value, uint64_t weight) {
    value = std::max(0.0, value);
    auto it = std::lower_bound(bounds.begin(), bounds.end(), value);
    if (it != bounds.end()) bucket_counts[it - bounds.begin()] += weight;
    sum += value * static_cast<double>(weight);
    count += weight;
}

Json PromHistogram::snapshot(bool milliseconds) const {
    Json::Array limits, counts;
    limits.reserve(bounds.size());
    counts.reserve(bounds.size() + 1);
    uint64_t cumulative = 0;
    for (size_t i = 0; i < bounds.size(); ++i) {
        limits.emplace_back(bounds[i]);
        cumulative += bucket_counts[i];
        counts.emplace_back(cumulative);
    }
    counts.emplace_back(count); // +Inf
    Json h = Json::object();
    h[milliseconds ? "bounds_ms" : "bounds"] = std::move(limits);
    h["counts"] = std::move(counts);
    h[milliseconds ? "sum_ms" : "sum"] = sum;
    h["count"] = count;
    return h;
}

LaminarScheduler::RequestMetrics::RequestMetrics()
    : ttft{.005, .01, .025, .05, .1, .2, .4, .6, .8, 1, 2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200, 400},
      tpot(kInterTokenSeconds),
      e2e{.1, .2, .4, .6, .8, 1, 2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200, 400, 600, 1200, 1800, 2400} {}

LaminarScheduler::LaminarScheduler(const LaminarConfig& cfg, ModelPackage& model)
    : cfg_(cfg),
      model_(model),
      kv_(build_kv_cache_manager(cfg, model)),
      sgl_itl_(kInterTokenSeconds), sgl_prompt_(kTokenLengths), sgl_uncached_prompt_(kTokenLengths),
      sgl_generation_(kTokenLengths) {
    active_.reserve(1024);
    cached_rp_name_ = cfg_.reasoning_parser.empty() ? model_.default_reasoning_parser() : cfg_.reasoning_parser;
    cached_tp_name_ = cfg_.tool_call_parser.empty() ? model_.default_tool_call_parser() : cfg_.tool_call_parser;
    has_rp_ = (!cached_rp_name_.empty() && cached_rp_name_ != "none");
    has_tp_ = (!cached_tp_name_.empty() && cached_tp_name_ != "none");
    register_builtin_parsers();
    const auto caps = model.capabilities();
    graph_enabled_ = caps.graph_enabled;
    if (cfg.enable_speculative && model.supports_speculative()) spec_width_ = caps.max_spec_block;
}
LaminarScheduler::~LaminarScheduler() { stop(); }

void LaminarScheduler::start() {
    if (worker_.joinable()) return;
    stop_.store(false);
    started_at_ = std::chrono::steady_clock::now();
    last_log_at_ = started_at_;
    last_log_was_idle_ = true;
    worker_ = std::thread(&LaminarScheduler::worker_loop, this);
}

void LaminarScheduler::stop() {
    stop_.store(true);
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

bool LaminarScheduler::enqueue_request(std::shared_ptr<GenerationRequest> req, bool enforce_backpressure) {
    ActiveState st;
    st.req = req;
    if (req->parse_chat && (has_rp_ || has_tp_)) {
        std::unique_ptr<ReasoningParser> rp;
        if (has_rp_) rp = ReasoningParserRegistry::instance().create(cached_rp_name_, req->sampling.enable_thinking);
        std::unique_ptr<ToolCallParser> tp;
        const bool tc_is_none = (req->tool_choice.is_string() && req->tool_choice.as_string() == "none");
        const bool parse_tools = has_tp_ && !tc_is_none &&
                                 ((req->tools.is_array() && !req->tools.empty()) ||
                                  (req->tool_choice.is_string() && req->tool_choice.as_string() != "none"));
        if (parse_tools) tp = ToolCallParserRegistry::instance().create(cached_tp_name_);
        if (rp || tp) {
            st.parser = std::make_unique<ChatResponseParser>(std::move(rp), std::move(tp), rp != nullptr, tp != nullptr);
        }
    }
    {
        std::lock_guard<std::mutex> ilk(intake_mu_);
        if (enforce_backpressure && cfg_.max_waiting_requests > 0) {
            const int cur_waiting = atomic_waiting_.load(std::memory_order_relaxed);
            if (cur_waiting >= cfg_.max_waiting_requests) {
                std::lock_guard<std::mutex> lk(mu_);
                const int exact_waiting = static_cast<int>(waiting_.size() + intake_q_.size());
                if (exact_waiting >= cfg_.max_waiting_requests) {
                    requests_rejected_503_ += 1;
                    return false;
                }
            }
        }
        intake_q_.push_back(std::move(st));
        intake_pending_.fetch_add(1, std::memory_order_release);
        atomic_waiting_.fetch_add(1, std::memory_order_relaxed);
        work_seq_.fetch_add(1, std::memory_order_seq_cst);
    }
    if (worker_sleeping_.load(std::memory_order_seq_cst)) cv_.notify_one();
    return true;
}

void LaminarScheduler::submit(std::shared_ptr<GenerationRequest> req) {
    (void)enqueue_request(std::move(req), /*enforce_backpressure=*/false);
}

bool LaminarScheduler::try_submit(std::shared_ptr<GenerationRequest> req) {
    return enqueue_request(std::move(req), /*enforce_backpressure=*/true);
}

bool LaminarScheduler::abort(const std::string& request_id) {
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = active_.find(request_id);
        if (it != active_.end()) {
            it->second.req->aborted.store(true);
            found = true;
            work_seq_.fetch_add(1, std::memory_order_seq_cst);
        }
    }
    if (!found && intake_pending_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> ilk(intake_mu_);
        for (auto& st : intake_q_) {
            if (st.req && st.req->request_id == request_id) {
                st.req->aborted.store(true);
                found = true;
                work_seq_.fetch_add(1, std::memory_order_seq_cst);
                break;
            }
        }
    }
    if (found && worker_sleeping_.load(std::memory_order_seq_cst)) cv_.notify_one();
    return found;
}

int LaminarScheduler::flush_cache() {
    return kv_.clear_prefix_cache();
}

void LaminarScheduler::drain(int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
    while (std::chrono::steady_clock::now() < deadline) {
        if (intake_pending_.load(std::memory_order_acquire) == 0) {
            std::lock_guard<std::mutex> lk(mu_);
            if (intake_pending_.load(std::memory_order_acquire) == 0 &&
                waiting_.empty() && prefilling_.empty() && decoding_.empty()) return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void LaminarScheduler::flush_deferred_finals() {
    if (deferred_finals_.empty()) return;
    for (auto& df : deferred_finals_) {
        if (df.req && df.req->on_delta) df.req->on_delta(df.delta, true);
    }
    deferred_finals_.clear();
}

void LaminarScheduler::admit_waiting() {
    if (intake_pending_.load(std::memory_order_acquire) > 0) {
        intake_local_.clear();
        {
            std::lock_guard<std::mutex> ilk(intake_mu_);
            intake_local_.swap(intake_q_);
            intake_pending_.store(0, std::memory_order_release);
        }
        // Drain intake_local_ + admit waiting under ONE single mu_ lock!
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!intake_local_.empty()) {
            for (auto& st : intake_local_) {
                if (!st.req) continue;
                std::string rid = st.req->request_id;
                const int prio = st.req->priority;
                if (st.req->timeout_ms > 0) ++active_timeout_reqs_;
                active_.emplace(rid, std::move(st));
                if (prio == 0 || waiting_.empty()) {
                    waiting_.push_back(std::move(rid));
                } else {
                    auto ins_it = waiting_.end();
                    for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
                        auto ait = active_.find(*it);
                        int other_prio = (ait != active_.end()) ? ait->second.req->priority : 0;
                        if (prio > other_prio) { ins_it = it; break; }
                    }
                    waiting_.insert(ins_it, std::move(rid));
                }
                requests_total_ += 1;
            }
            intake_local_.clear();
        }
        if (waiting_.empty()) { sync_queue_atomics_locked(); return; }
        const bool check_tmo = (cfg_.default_request_timeout_ms > 0 || active_timeout_reqs_ > 0);
        const auto now = check_tmo ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (auto wit = waiting_.begin(); wit != waiting_.end(); ) {
            auto ait = active_.find(*wit);
            bool expired = false;
            if (check_tmo && ait != active_.end()) {
                int tmo = ait->second.req->timeout_ms > 0 ? ait->second.req->timeout_ms : cfg_.default_request_timeout_ms;
                if (tmo > 0) {
                    double elapsed_ms = std::chrono::duration<double, std::milli>(now - ait->second.req->created_at).count();
                    if (elapsed_ms >= static_cast<double>(tmo)) expired = true;
                }
            }
            if (ait == active_.end() || ait->second.req->aborted.load(std::memory_order_relaxed) || expired) {
                std::string dead = *wit;
                wit = waiting_.erase(wit);
                if (expired) requests_timed_out_ += 1;
                if (ait != active_.end()) finalize_request_locked(dead, FinishReason::Aborted);
            } else {
                ++wit;
            }
        }

        const auto admit_now = std::chrono::steady_clock::now();
        while (!waiting_.empty() &&
               static_cast<int>(prefilling_.size() + decoding_.size()) < cfg_.max_num_seqs) {
            std::string rid = waiting_.front();
            auto it = active_.find(rid);
            if (it == active_.end() || it->second.req->aborted.load(std::memory_order_relaxed)) {
                waiting_.pop_front();
                if (it != active_.end()) finalize_request_locked(rid, FinishReason::Aborted);
                continue;
            }
            auto& req = *it->second.req;
            if (req.prompt_len() <= 0) {
                waiting_.pop_front();
                finalize_request_locked(rid, FinishReason::Aborted);
                continue;
            }
            int need_slots = req.prompt_len() + 16;
            if (need_slots > kv_.total_usable_slots() || req.prompt_len() >= cfg_.max_seq_len) {
                waiting_.pop_front();
                std::fprintf(stderr, "[laminar] Request %s needs %d KV slots > pool %d / max_seq %d; aborting\n",
                             rid.c_str(), need_slots, kv_.total_usable_slots(), cfg_.max_seq_len);
                finalize_request_locked(rid, FinishReason::Aborted);
                continue;
            }
            if (req.sampling.max_tokens <= 0) {
                int cap = std::min(cfg_.max_seq_len, std::max(1, kv_.total_usable_slots() - 16));
                req.sampling.max_tokens = std::max(1, cap - req.prompt_len());
            }
            if (!kv_.has_available_slots(need_slots)) break;

            waiting_.pop_front();
            const bool mm_cacheable = req.multimodal.empty() ||
                (req.cache_token_ids.size() == req.prompt_token_ids.size() && !req.cache_token_ids.empty());
            const bool allow_cache = mm_cacheable && !req.disable_prefix_cache;
            const auto& cache_keys =
                (req.cache_token_ids.size() == req.prompt_token_ids.size() && !req.cache_token_ids.empty())
                    ? req.cache_token_ids
                    : req.prompt_token_ids;
            RequestCacheAllocation alloc = kv_.allocate_hybrid_for_request(
                rid, cache_keys, 16, allow_cache, req.cache_salt);
            req.kv_slot_ids = std::move(alloc.kv_slots);
            req.cached_prefix_len = alloc.cached_prefix_len;
            req.gpu_cached_prefix_len = alloc.gpu_cached_prefix_len;
            req.cpu_restored_prefix_len = alloc.cpu_restored_prefix_len;
            req.active_state_slot = alloc.state.active_state_slot;
            req.swa_ring_slot = kv_.spec().swa_ring_decoupled ? alloc.state.active_state_slot : -1;
            req.state_cached_prefix_len = alloc.state.matched_prefix_len;
            req.h2d_layer_consumer_id = alloc.kv_load_handle.consumer_id;
            req.h2d_layer_fence_id = alloc.kv_load_handle.fence_id;
            req.prefill_cursor = alloc.cached_prefix_len;
            req.state = RequestState::Prefilling;
            it->second.cache_restore_pending =
                (alloc.kv_load_handle.fence_id != 0 || alloc.state.pending_h2d_ack != 0 || alloc.state.restored_hash != 0);
            it->second.cache_alloc = std::move(alloc);
            prompt_tokens_total_ += req.prompt_len();
            cached_prompt_tokens_total_ += req.cached_prefix_len;
            admitted_device_hits_ += req.gpu_cached_prefix_len;
            admitted_host_hits_ += req.cpu_restored_prefix_len;
            sgl_queue_.observe(std::chrono::duration<double>(admit_now - req.created_at).count());
            prefilling_.push_back(std::move(rid));
        }
        sync_queue_atomics_locked();
    }
    flush_deferred_finals();
}

void LaminarScheduler::poll_pending_restores() {
    std::vector<std::pair<std::string, RequestCacheAllocation>> to_poll;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& prid : prefilling_) {
            auto it = active_.find(prid);
            if (it == active_.end() || !it->second.cache_restore_pending) continue;
            to_poll.emplace_back(prid, std::move(it->second.cache_alloc));
        }
    }
    if (to_poll.empty()) return;
    std::vector<std::pair<std::string, RequestCacheAllocation>> still_pending;
    std::vector<std::string> became_ready;
    for (auto& [prid, alloc] : to_poll) {
        if (kv_.poll_allocation_ready(alloc)) {
            became_ready.push_back(prid);
        } else {
            still_pending.emplace_back(prid, std::move(alloc));
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& prid : became_ready) {
        auto it = active_.find(prid);
        if (it == active_.end()) continue;
        it->second.cache_restore_pending = false;
        it->second.req->h2d_layer_consumer_id = -1;
        it->second.req->h2d_layer_fence_id = 0;
    }
    for (auto& [prid, alloc] : still_pending) {
        auto it = active_.find(prid);
        if (it != active_.end()) {
            it->second.cache_alloc = std::move(alloc);
        } else {
            // Request vanished while polling; ensure pins are released cleanly.
            kv_.wait_allocation_ready(alloc);
        }
    }
}

void LaminarScheduler::finalize_request_locked(const std::string& rid, FinishReason reason, EngineOutputDelta* merged_delta) {
    auto it = active_.find(rid);
    if (it == active_.end()) return;
    ActiveState st = std::move(it->second);
    active_.erase(it);
    if (st.req && st.req->timeout_ms > 0 && active_timeout_reqs_ > 0) --active_timeout_reqs_;

    decoding_.erase(std::remove(decoding_.begin(), decoding_.end(), rid), decoding_.end());
    prefilling_.erase(std::remove(prefilling_.begin(), prefilling_.end(), rid), prefilling_.end());
    sync_queue_atomics_locked();
    auto& req = *st.req;
    req.state = RequestState::Finished;
    req.finish_reason = reason;

    EngineOutputDelta final_delta = merged_delta ? std::move(*merged_delta) : EngineOutputDelta{};
    if (final_delta.request_id.empty()) final_delta.request_id = rid;
    if (reason != FinishReason::Aborted) {
        std::string tail_raw;
        if (st.emitted_text_len < st.decoded_bytes.size()) {
            sanitize_utf8_inplace(st.decoded_bytes);
            if (!req.sampling.stop.empty()) {
                auto [stopped, trimmed] = check_stop_strings(
                    st.decoded_bytes, req.sampling.stop, req.sampling.include_stop_str_in_output);
                if (stopped) st.decoded_bytes = std::move(trimmed);
            }
            if (st.emitted_text_len < st.decoded_bytes.size()) {
                tail_raw = st.decoded_bytes.substr(st.emitted_text_len);
                st.emitted_text_len = st.decoded_bytes.size();
            }
        }
        if (st.parser) {
            if (!tail_raw.empty()) {
                auto pf = st.parser->feed(tail_raw, req.tools);
                final_delta.text += pf.content;
                final_delta.reasoning_content += pf.reasoning_content;
                for (auto& td : pf.tool_deltas) final_delta.tool_calls.push_back(std::move(td));
                if (!pf.tool_calls.empty()) st.seen_tool_calls = true;
            }
            auto fl = st.parser->flush(req.tools);
            final_delta.text += fl.content;
            final_delta.reasoning_content += fl.reasoning_content;
            for (auto& td : fl.tool_deltas) final_delta.tool_calls.push_back(std::move(td));
            if (!fl.tool_calls.empty()) st.seen_tool_calls = true;
        } else if (!tail_raw.empty()) {
            if (final_delta.text.empty()) final_delta.text = std::move(tail_raw);
            else final_delta.text += tail_raw;
        }
    }
    FinishReason out_reason = reason;
    if (out_reason == FinishReason::Stop && st.seen_tool_calls) {
        out_reason = FinishReason::ToolCalls;
    }

    if (st.cache_restore_pending) {
        kv_.wait_allocation_ready(st.cache_alloc);
        st.cache_restore_pending = false;
    }
    model_.on_request_finished(req);
    const bool mm_cacheable = req.multimodal.empty() ||
        (req.cache_token_ids.size() == req.prompt_token_ids.size() && !req.cache_token_ids.empty());
    if (reason != FinishReason::Aborted && mm_cacheable && !req.disable_prefix_cache) {
        const auto& cache_keys =
            (req.cache_token_ids.size() == req.prompt_token_ids.size() && !req.cache_token_ids.empty())
                ? req.cache_token_ids
                : req.prompt_token_ids;
        // Never publish the last generated token into radix/state caches because the forward pass
        // never wrote its KV entry (only prompt + output[0..N-2] have committed KV/SWA state!).
        const size_t committed_out = req.output_token_ids.empty() ? 0 : (req.output_token_ids.size() - 1);
        scratch_committed_.clear();
        scratch_committed_.reserve(cache_keys.size() + committed_out);
        scratch_committed_.insert(scratch_committed_.end(), cache_keys.begin(), cache_keys.end());
        scratch_committed_.insert(scratch_committed_.end(), req.output_token_ids.begin(),
                                  req.output_token_ids.begin() + static_cast<ptrdiff_t>(committed_out));
        kv_.release_request(rid, &scratch_committed_, true, req.cache_salt);
    } else {
        kv_.release_request(rid, nullptr, false, req.cache_salt);
    }
    if (reason == FinishReason::Aborted) requests_aborted_ += 1;
    else requests_completed_ += 1;
    const auto now = std::chrono::steady_clock::now();
    const double e2e_ms = std::chrono::duration<double, std::milli>(now - req.created_at).count();
    if (reason != FinishReason::Aborted) {
        e2e_hist_.observe(e2e_ms);
        const auto generated = static_cast<int64_t>(req.output_token_ids.size());
        auto& metrics = stream_metrics_[req.is_streaming];
        ++metrics.completed;
        metrics.prompt_tokens += req.prompt_len();
        metrics.generation_tokens += generated;
        finished_device_hits_ += req.gpu_cached_prefix_len;
        finished_host_hits_ += req.cpu_restored_prefix_len;
        if (req.grammar_matcher) ++structured_requests_completed_;
        metrics.e2e.observe(e2e_ms * .001);
        if (generated > 1 && req.first_token_at) {
            metrics.tpot.observe(std::chrono::duration<double>(now - *req.first_token_at).count() / (generated - 1));
        }
        sgl_prompt_.observe(req.prompt_len());
        sgl_uncached_prompt_.observe(req.prompt_len() - req.cached_prefix_len);
        sgl_generation_.observe(static_cast<double>(generated));
    }

    final_delta.finish_reason = out_reason;
    final_delta.prompt_tokens = req.prompt_len();
    final_delta.completion_tokens = static_cast<int>(req.output_token_ids.size());
    final_delta.reasoning_tokens = st.reasoning_tokens;
    final_delta.cached_tokens = req.cached_prefix_len;
    final_delta.accepted_spec_tokens = req.spec_accepted_total;
    final_delta.spec_steps = req.spec_steps_total;
    final_delta.e2e_ms = e2e_ms;
    if (req.first_token_at) {
        final_delta.ttft_ms = std::chrono::duration<double, std::milli>(*req.first_token_at - req.created_at).count();
    }
    if (req.on_delta) {
        deferred_finals_.push_back(DeferredFinal{std::move(st.req), std::move(final_delta)});
    }
}

void LaminarScheduler::handle_new_tokens(const std::string& rid, const StepOutput& out) {
    std::shared_ptr<GenerationRequest> req_sp;
    ChatResponseParser* parser_ptr = nullptr;
    size_t prev_emitted = 0;
    std::string* decoded_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = active_.find(rid);
        if (it == active_.end()) return;
        req_sp = it->second.req;
        if (req_sp->aborted.load(std::memory_order_relaxed)) {
            finalize_request_locked(rid, FinishReason::Aborted);
            goto flush_out;
        }
        parser_ptr = it->second.parser.get();
        prev_emitted = it->second.emitted_text_len;
        decoded_ptr = &it->second.decoded_bytes;
    }
    {
        auto& req = *req_sp;
        const auto& model_eos = model_.eos_token_ids();
        std::vector<int32_t> accepted;
        accepted.reserve(out.next_token_ids.size());
        std::vector<TokenLogprobInfo> accepted_lps;
        const auto committed_before = req.output_token_ids.size();
        auto is_stop_id = [&](int32_t tid) {
            if (req.sampling.min_tokens > 0 && static_cast<int>(committed_before + accepted.size()) < req.sampling.min_tokens) {
                return false;
            }
            if (!req.sampling.ignore_eos && model_eos.count(tid)) return true;
            for (int32_t s : req.sampling.stop_token_ids) {
                if (s == tid) return true;
            }
            return false;
        };

        FinishReason finish = FinishReason::None;
        const bool has_lps = (out.token_logprobs.size() == out.next_token_ids.size());
        if (has_lps) accepted_lps.reserve(out.next_token_ids.size());
        for (size_t i = 0; i < out.next_token_ids.size(); ++i) {
            int32_t tid = out.next_token_ids[i];
            if (is_stop_id(tid)) {
                finish = FinishReason::Stop;
                break;
            }
            accepted.push_back(tid);
            if (has_lps) accepted_lps.push_back(out.token_logprobs[i]);
            if (static_cast<int>(committed_before + accepted.size()) >= req.sampling.max_tokens) {
                finish = FinishReason::Length;
                break;
            }
        }
        if (finish == FinishReason::None && req.grammar_matcher && req.grammar_matcher->is_terminated()) {
            finish = FinishReason::Stop;
        }
        const auto now_tok = std::chrono::steady_clock::now();
        if (!req.first_token_at && (!accepted.empty() || finish != FinishReason::None)) {
            req.first_token_at = now_tok;
        }

        const int max_draft_len = std::max(0, model_.capabilities().max_spec_block - 1);
        const auto previous_drafts = static_cast<int64_t>(req.pending_draft_tokens.size());
        if (!out.draft_next_tokens.empty() &&
            static_cast<int>(out.draft_next_tokens.size()) <= std::max(15, max_draft_len)) {
            req.pending_draft_tokens = out.draft_next_tokens;
        } else if (!req.pending_draft_tokens.empty()) {
            req.pending_draft_tokens.clear();
        }

        // O(accepted) incremental detokenization outside mu_
        if (!accepted.empty()) {
            *decoded_ptr += model_.decode_tokens(accepted, req.sampling.skip_special_tokens);
        }
        size_t safe_end = (finish == FinishReason::None) ? utf8_safe_prefix_len(*decoded_ptr) : decoded_ptr->size();
        if (finish != FinishReason::None) {
            sanitize_utf8_inplace(*decoded_ptr);
            safe_end = decoded_ptr->size();
        }

        size_t emit_end = safe_end;
        if (!req.sampling.stop.empty()) {
            auto [stopped, trimmed] = check_stop_strings(
                decoded_ptr->substr(0, safe_end), req.sampling.stop, req.sampling.include_stop_str_in_output);
            if (stopped) {
                *decoded_ptr = std::move(trimmed);
                safe_end = decoded_ptr->size();
                emit_end = safe_end;
                finish = FinishReason::Stop;
            } else if (finish == FinishReason::None) {
                const size_t hold = stop_string_holdback_len(
                    std::string_view(decoded_ptr->data(), safe_end), req.sampling.stop);
                emit_end = (safe_end > hold) ? (safe_end - hold) : 0;
                if (emit_end < prev_emitted) emit_end = prev_emitted;
            }
        }

        EngineOutputDelta delta;
        delta.request_id = rid;
        delta.token_logprobs = std::move(accepted_lps);
        bool got_tools = false;
        if (emit_end > prev_emitted) {
            if (parser_ptr) {
                std::string raw_delta = decoded_ptr->substr(prev_emitted, emit_end - prev_emitted);
                auto p = parser_ptr->feed(raw_delta, req.tools);
                delta.text = std::move(p.content);
                delta.reasoning_content = std::move(p.reasoning_content);
                delta.tool_calls = std::move(p.tool_deltas);
                got_tools = !p.tool_calls.empty();
            } else {
                delta.text.assign(decoded_ptr->data() + prev_emitted, emit_end - prev_emitted);
            }
        }
        int req_reasoning_toks = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            req.output_token_ids.insert(req.output_token_ids.end(), accepted.begin(), accepted.end());
            if (out.used_spec_decode || out.used_aql_switch) {
                int acc_n = std::max(1, static_cast<int>(accepted.size()));
                int s_cnt = std::max(1, out.spec_steps_executed);
                req.spec_accepted_total += acc_n;
                req.spec_steps_total += s_cnt;
                spec_steps_total_ += s_cnt;
                spec_accepted_tokens_total_ += acc_n;
                spec_draft_tokens_proposed_ += out.spec_draft_tokens_proposed >= 0 ? out.spec_draft_tokens_proposed :
                    (s_cnt == 1 ? previous_drafts : static_cast<int64_t>(s_cnt) * std::max(1, max_draft_len));
                if (out.used_aql_switch) {
                    graph_enabled_ = true;
                    aql_burst_steps_total_ += s_cnt;
                }
            }
            completion_tokens_total_ += static_cast<int64_t>(accepted.size());
            auto it = active_.find(rid);
            if (it != active_.end()) {
                it->second.emitted_text_len = std::max(it->second.emitted_text_len, emit_end);
                if (got_tools) it->second.seen_tool_calls = true;
                if (!delta.reasoning_content.empty() && delta.text.empty() && delta.tool_calls.empty()) {
                    it->second.reasoning_tokens += static_cast<int>(accepted.size());
                }
                req_reasoning_toks = it->second.reasoning_tokens;
                if (!accepted.empty()) {
                    const int64_t tick = generation_tick(now_tok);
                    auto& bin = generation_window_[static_cast<size_t>(tick) % generation_window_.size()];
                    if (bin.tick != tick) bin = {tick, 0};
                    bin.tokens += static_cast<int64_t>(accepted.size());
                    if (!it->second.has_last_token_at) {
                        double ttft = std::chrono::duration<double, std::milli>(now_tok - req.created_at).count();
                        ttft_hist_.observe(ttft);
                        stream_metrics_[req.is_streaming].ttft.observe(
                            std::chrono::duration<double>(*req.first_token_at - req.created_at).count());
                        it->second.has_last_token_at = true;
                    } else {
                        double step_gap = std::chrono::duration<double, std::milli>(now_tok - it->second.last_token_at).count();
                        double per_tok_itl = step_gap / static_cast<double>(std::max<size_t>(1, accepted.size()));
                        itl_hist_.observe(per_tok_itl);
                        sgl_itl_.observe(per_tok_itl * .001, accepted.size());
                    }
                    it->second.last_token_at = now_tok;
                }
            }
            delta.new_token_ids = std::move(accepted);
            delta.decode_ms = out.step_ms;
            if (finish != FinishReason::None) {
                // Merge final step's tokens/text directly into finalize delta: 1 on_delta callback instead of 2!
                finalize_request_locked(rid, finish, &delta);
                goto flush_out;
            }
        }

        if (!delta.new_token_ids.empty() || !delta.text.empty() || !delta.reasoning_content.empty() || !delta.tool_calls.empty()) {
            delta.prompt_tokens = req.prompt_len();
            delta.completion_tokens = static_cast<int>(req.output_token_ids.size());
            delta.reasoning_tokens = req_reasoning_toks;
            delta.cached_tokens = req.cached_prefix_len;
            delta.accepted_spec_tokens = req.spec_accepted_total;
            delta.spec_steps = req.spec_steps_total;
            if (req.first_token_at) {
                delta.ttft_ms = std::chrono::duration<double, std::milli>(*req.first_token_at - req.created_at).count();
            }
            if (req.on_delta) req.on_delta(delta, false);
        }
    }
flush_out:
    flush_deferred_finals();
}

bool LaminarScheduler::step_once() {
    // Furnace `check_hicache_events()` polled every scheduler tick (zero background threads!)
    kv_.check_hicache_events();
    admit_waiting();

    bool has_decode = false, has_prefill = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const bool check_tmo = (cfg_.default_request_timeout_ms > 0 || active_timeout_reqs_ > 0);
        const auto now_chk = check_tmo ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto is_timed_out = [&](const GenerationRequest& r) {
            if (!check_tmo) return false;
            int tmo = r.timeout_ms > 0 ? r.timeout_ms : cfg_.default_request_timeout_ms;
            if (tmo <= 0) return false;
            return std::chrono::duration<double, std::milli>(now_chk - r.created_at).count() >= static_cast<double>(tmo);
        };
        for (size_t i = 0; i < decoding_.size(); ) {
            auto it = active_.find(decoding_[i]);
            if (it == active_.end()) { decoding_.erase(decoding_.begin() + static_cast<ptrdiff_t>(i)); continue; }
            const bool ab = it->second.req->aborted.load(std::memory_order_relaxed);
            if (ab || is_timed_out(*it->second.req)) {
                std::string rid = decoding_[i];
                if (!ab) requests_timed_out_ += 1;
                finalize_request_locked(rid, FinishReason::Aborted);
            } else {
                ++i;
            }
        }
        for (size_t i = 0; i < prefilling_.size(); ) {
            auto it = active_.find(prefilling_[i]);
            if (it == active_.end()) { prefilling_.erase(prefilling_.begin() + static_cast<ptrdiff_t>(i)); continue; }
            const bool ab = it->second.req->aborted.load(std::memory_order_relaxed);
            if (ab || is_timed_out(*it->second.req)) {
                std::string rid = prefilling_[i];
                if (!ab) requests_timed_out_ += 1;
                finalize_request_locked(rid, FinishReason::Aborted);
            } else {
                ++i;
            }
        }
        has_decode = !decoding_.empty();
        has_prefill = !prefilling_.empty();
        if (has_decode || has_prefill) ++scheduler_iterations_;
    }
    flush_deferred_finals();
    if (!has_decode && !has_prefill) return false;
    // Non-blocking poll of ALL in-flight CPU->GPU KV & State H2D restores!
    // Zero CPU stall: transfers that finished during the previous step flip ready immediately so
    // the request enters prefill/piggyback/prefill_batch with 0 wait; still-in-flight transfers keep
    // running asynchronously on SDMA engines while active decode steps continue uninterrupted!
    if (has_prefill) {
        poll_pending_restores();
    }

    // Check whether piggybacking eligible short/medium prefill chunks onto active decode is available,
    // OR whether a pure-prefill batch of short prompts should coalesce!
    bool has_batchable_short_prefill = false;
    bool has_piggyback_eligible_prefill = false;
    int active_dec_count = 0;
    const EngineCapabilities caps = model_.capabilities();
    const SpatialPartitionPlan sp_plan = cfg_.enable_spatial_partition && caps.spatial_dual_queue
                                             ? model_.spatial_plan() : SpatialPartitionPlan{};
    const bool spatial_enabled = cfg_.enable_spatial_partition && caps.spatial_dual_queue && sp_plan.valid;
    const int max_spatial_tp_bs = std::max(2, caps.spatial_max_tp_bs);
    const auto spatial_tp_batch = [&](int n) {
        return n >= 2 && n <= max_spatial_tp_bs &&
               !(caps.dp_ep_gpu_resident && n >= caps.dp_ep_min_bs && n <= caps.dp_ep_max_bs);
    };
    bool has_non_pb_prefill = false;
    bool has_ready_prefill = false;
    bool has_established_decode = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        dq_ctrl_.init_from_plan(sp_plan);
        active_dec_count = static_cast<int>(decoding_.size());
        if (active_dec_count >= 1) {
            for (const auto& drid : decoding_) {
                auto dit = active_.find(drid);
                if (dit != active_.end() && dit->second.req->output_token_ids.size() > 1) {
                    has_established_decode = true;
                    break;
                }
            }
        }
        if (has_prefill) {
            int short_cnt = 0;
            int batch_wave_cnt = 0;
            int pb_max_tok = std::clamp(cfg_.piggyback_max_tokens, 64, 2048);
            bool solo_greedy_dec = false;
            bool fresh_wave_dec = (active_dec_count >= 1 && !has_established_decode);
            if (active_dec_count == 1) {
                auto dit = active_.find(decoding_[0]);
                if (dit != active_.end() && dit->second.req->sampling.is_greedy()) solo_greedy_dec = true;
            }
            int pb_solo_cap = std::min(pb_max_tok, 512);
            int pb_rem_cap = solo_greedy_dec ? pb_solo_cap : ((active_dec_count >= 2) ? 4096 : std::max(pb_max_tok * 2, 2048));
            for (const auto& prid : prefilling_) {
                auto it = active_.find(prid);
                if (it == active_.end()) continue;
                auto& pr = *it->second.req;
                int rem = pr.prompt_len() - pr.prefill_cursor;
                if (it->second.cache_restore_pending) {
                    // H2D load-back still streaming on SDMA: defer behind active decode so the
                    // current decode step runs with ZERO stall and KV arrives ready for next step!
                    continue;
                }
                if (rem > 0) has_ready_prefill = true;
                if (pr.prefill_layer_cursor == 0 && pr.multimodal.empty() && rem > 0) {
                    if (rem <= 512) ++short_cnt;
                    if (rem >= 1024 && rem <= 3584) ++batch_wave_cnt;
                    // Exact same eligibility predicate as pb_items collection below so run_decode never livelocks!
                    if (rem <= pb_rem_cap && (!solo_greedy_dec || pr.prompt_len() <= pb_solo_cap)) {
                        has_piggyback_eligible_prefill = true;
                    } else {
                        has_non_pb_prefill = true;
                    }
                } else if (rem > 0) {
                    has_non_pb_prefill = true;
                }
            }
            // Coalesce simultaneous cold batch waves (e.g., 2..64 prompts of <=3.5K tokens arriving together
            // before existing streams are established) via fast 16K prefill_batch instead of serial piggybacking.
            // Never let repeated prefill_batch waves starve established decoders for seconds!
            const bool cold_wave_burst =
                (!has_decode && batch_wave_cnt >= 2) ||
                (fresh_wave_dec && (short_cnt >= 16 || batch_wave_cnt >= 2)) ||
                (!has_established_decode && (short_cnt >= 32 || batch_wave_cnt >= 3));
            // When long/heavy prompts (>4K) are also waiting, cap consecutive piggyback turns so they never starve.
            const bool long_prefill_due = (has_non_pb_prefill && piggyback_turns_since_long_prefill_ >= 3);
            bool can_piggyback_now = cfg_.enable_piggyback && model_.supports_piggyback() &&
                                     has_decode && has_piggyback_eligible_prefill &&
                                     !cold_wave_burst && !long_prefill_due &&
                                    active_dec_count >= 1 &&
                                    active_dec_count <= std::clamp(cfg_.piggyback_max_decode_seqs, 1, std::max(1, caps.piggyback_max_decode_seqs)) &&
                                    !model_.is_bulk_slice_running();
            // Established decoders ALWAYS interleave with prefill_batch (never starve decoders behind endless prefill waves!)
            const bool decode_due = has_established_decode && (prefill_turns_since_decode_ >= 1);
            has_batchable_short_prefill = (!can_piggyback_now) && !decode_due &&
                                          (cold_wave_burst || (short_cnt >= 2) || (!has_decode && short_cnt >= 1));
        }
    }
    const bool phase_split_mode = spatial_enabled && dq_ctrl_.mode == DualQueueMode::SpatialPhaseSplit;
    const bool spatial_mode = spatial_enabled && dq_ctrl_.mode != DualQueueMode::CooperativeFullChip;
    const bool bulk_running = model_.is_bulk_slice_running();
    const int max_dec_turns = (!phase_split_mode && (spatial_mode || cfg_.mode2_concurrent_streams) && bulk_running) ? 4 : 1;
    const bool long_prefill_due = (has_non_pb_prefill && piggyback_turns_since_long_prefill_ >= 3);
    const bool decode_due_after_prefill =
        has_decode && has_prefill && (prefill_turns_since_decode_ >= (has_established_decode ? 1 : 2));
    bool run_decode = has_decode &&
                      (!has_prefill ||
                       !has_ready_prefill ||
                       decode_due_after_prefill ||
                       (spatial_mode && !phase_split_mode && bulk_running) ||
                       (!has_batchable_short_prefill && !long_prefill_due && cfg_.enable_piggyback && model_.supports_piggyback() &&
                       has_piggyback_eligible_prefill &&
                       active_dec_count <= std::clamp(cfg_.piggyback_max_decode_seqs, 1, std::max(1, caps.piggyback_max_decode_seqs))) ||
                      (!has_batchable_short_prefill && !long_prefill_due && decode_turns_since_prefill_ < max_dec_turns));
    if (run_decode) {
        std::vector<std::shared_ptr<GenerationRequest>> reqs_sp;
        std::vector<GenerationRequest*> reqs_raw;
        const int cap_max_blk = std::max(1, caps.max_spec_block);
        const int cap_max_burst = std::clamp(caps.max_spec_burst_steps, 1, 8);
        const int max_blk_reserve =
            (cfg_.spec_block_size >= 2)
                ? std::max(cap_max_blk, cfg_.spec_block_size)
                : ((cfg_.adaptive_spec && cfg_.spec_block_size == 0 && cap_max_blk >= 8)
                       ? std::max(16, cap_max_blk)
                       : std::max(cap_max_blk, 2));
        std::vector<std::shared_ptr<GenerationRequest>> pb_sp;
        std::vector<PiggybackPrefillItem> pb_items;
        int pb_total_toks = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& rid : decoding_) {
                auto it = active_.find(rid);
                if (it != active_.end()) {
                    reqs_sp.push_back(it->second.req);
                    reqs_raw.push_back(it->second.req.get());
                }
            }
            // Reserve generous KV headroom (up to 256 tokens ahead, capped by remaining max_tokens + 16)
            // so GPU-resident page tables stay untouched across many consecutive shadow-streamed steps!
            int extra_reserve = std::max(128, max_blk_reserve * (std::clamp(cfg_.spec_burst_steps, 1, 8) + 2));
            std::vector<GenerationRequest*> runnable_raw;
            runnable_raw.reserve(reqs_raw.size());
            for (auto* r : reqs_raw) {
                if (r->total_len() >= cfg_.max_seq_len) {
                    finalize_request_locked(r->request_id, FinishReason::Length);
                    continue;
                }
                const int min_headroom = max_blk_reserve * (std::clamp(cfg_.spec_burst_steps, 1, 8) + 2);
                int rem_gen = std::max(min_headroom, r->sampling.max_tokens - static_cast<int>(r->output_token_ids.size()) + min_headroom);
                int target_reserve = std::min(std::max(extra_reserve, 256), rem_gen);
                int need = std::min(cfg_.max_seq_len, r->total_len() + target_reserve);
                int cur = static_cast<int>(r->kv_slot_ids.size());
                if (cur < r->total_len() + min_headroom) {
                    int delta = need - cur;
                    if (delta > 0 && kv_.has_available_slots(delta)) {
                        auto extra = kv_.extend_request(r->request_id, delta);
                        r->kv_slot_ids.insert(r->kv_slot_ids.end(), extra.begin(), extra.end());
                    } else if (cur < r->total_len() + max_blk_reserve && kv_.has_available_slots(r->total_len() + max_blk_reserve - cur)) {
                        auto extra = kv_.extend_request(r->request_id, r->total_len() + max_blk_reserve - cur);
                        r->kv_slot_ids.insert(r->kv_slot_ids.end(), extra.begin(), extra.end());
                    } else if (cur < r->total_len() + 1 && kv_.has_available_slots(1)) {
                        auto extra = kv_.extend_request(r->request_id, 1);
                        r->kv_slot_ids.insert(r->kv_slot_ids.end(), extra.begin(), extra.end());
                    } else if (cur <= r->total_len()) {
                        finalize_request_locked(r->request_id, FinishReason::Length);
                        continue;
                    }
                }
                kv_.trim_expired_swa_slots(r->request_id, r->kv_slot_ids, r->total_len());
                runnable_raw.push_back(r);
            }
            reqs_raw.swap(runnable_raw);

            // Collect piggybackable short/medium prefill chunks onto this decode batch!
            const int dec_n = static_cast<int>(reqs_raw.size());
            const int pb_max_dec = std::clamp(cfg_.piggyback_max_decode_seqs, 1, std::max(1, caps.piggyback_max_decode_seqs));
            const int pb_max_tok_cap = std::max(64, caps.piggyback_max_total_tokens);
            const int pb_cfg_tok = std::clamp(cfg_.piggyback_max_tokens, 64, pb_max_tok_cap);
            const bool solo_greedy_pb = (dec_n == 1 && reqs_raw[0]->sampling.is_greedy());
            const int pb_solo_cap = std::min(pb_cfg_tok, 512);
            const int pb_tok_budget = std::min(solo_greedy_pb ? pb_solo_cap : pb_cfg_tok,
                                               std::max(0, pb_max_tok_cap - dec_n * cap_max_blk));
            if (cfg_.enable_piggyback && model_.supports_piggyback() && has_prefill && !long_prefill_due &&
                dec_n >= 1 && dec_n <= pb_max_dec && pb_tok_budget >= 1 && !bulk_running) {
                std::vector<std::shared_ptr<GenerationRequest>> pb_cand_sp;
                std::vector<const ExpertAffinityProfile*> pb_cand_prof;
                for (const auto& prid : prefilling_) {
                    auto it = active_.find(prid);
                    if (it == active_.end() || it->second.req->aborted.load()) continue;
                    auto& pr = *it->second.req;
                    int rem = pr.prompt_len() - pr.prefill_cursor;
                    if (pr.prefill_layer_cursor != 0 || it->second.cache_restore_pending ||
                        !pr.multimodal.empty() || rem <= 0) {
                        continue;
                    }
                    if (solo_greedy_pb) {
                        if (rem > pb_solo_cap || pr.prompt_len() > pb_solo_cap) continue;
                    } else if (dec_n >= 2 && rem > 4096) {
                        continue;
                    } else if (dec_n == 1 && rem > std::max(pb_cfg_tok * 2, 2048)) {
                        continue;
                    }
                    pb_cand_sp.push_back(it->second.req);
                    pb_cand_prof.push_back(&pr.expert_affinity);
                }
                if (!pb_cand_sp.empty()) {
                    ExpertAffinityProfile dec_union;
                    if (cfg_.enable_expert_weaving && caps.expert_affinity_weaving) {
                        for (auto* dr : reqs_raw) {
                            if (!dr->expert_affinity.valid()) continue;
                            for (int w = 0; w < ExpertAffinityProfile::kMaskWords; ++w) {
                                dec_union.hot_mask[w] |= dr->expert_affinity.hot_mask[w];
                            }
                            dec_union.samples += dr->expert_affinity.samples;
                        }
                    }
                    std::vector<uint8_t> picked(pb_cand_sp.size(), 0);
                    for (size_t step = 0; step < pb_cand_sp.size(); ++step) {
                        int avail_budget = pb_tok_budget - pb_total_toks;
                        if (avail_budget <= 0 || static_cast<int>(pb_items.size()) >= 32) break;
                        int pick_idx = -1;
                        if (dec_union.valid()) {
                            std::vector<const ExpertAffinityProfile*> rem_profs;
                            std::vector<int> rem_map;
                            for (size_t i = 0; i < pb_cand_sp.size(); ++i) {
                                if (!picked[i]) { rem_profs.push_back(pb_cand_prof[i]); rem_map.push_back(static_cast<int>(i)); }
                            }
                            int rel = select_best_affinity_prefill_candidate(dec_union, rem_profs);
                            if (rel >= 0) pick_idx = rem_map[rel];
                        } else {
                            for (size_t i = 0; i < pb_cand_sp.size(); ++i) {
                                if (!picked[i]) { pick_idx = static_cast<int>(i); break; }
                            }
                        }
                        if (pick_idx < 0) break;
                        picked[pick_idx] = 1;
                        auto& pr = *pb_cand_sp[pick_idx];
                        int rem = pr.prompt_len() - pr.prefill_cursor;
                        int take = std::min(rem, avail_budget);
                        int c0 = pr.prefill_cursor;
                        int c1 = c0 + take;
                        bool is_last = (c1 >= pr.prompt_len());
                        pb_sp.push_back(pb_cand_sp[pick_idx]);
                        pb_items.push_back(PiggybackPrefillItem{pb_cand_sp[pick_idx].get(), c0, c1, is_last});
                        pb_total_toks += take;
                    }
                }
            }
        }
        flush_deferred_finals();
        if (reqs_raw.empty()) return true;
        if (!pb_items.empty()) {
            // Fused Chunked-Prefill + Speculative Decode Piggybacking (ONE shared 48L MoE pass!)
            auto outputs = model_.spec_decode_and_prefill_batch(reqs_raw, pb_items);
            if (!outputs.empty()) {
                // This mixed batch is one forward containing extend rows; never charge it to both categories.
                std::lock_guard<std::mutex> lk(mu_);
                forward_extend_seconds_ += forward_seconds(outputs.begin()->second);
                prefill_computed_tokens_ += pb_total_toks;
            }
            for (auto* r : reqs_raw) {
                auto oit = outputs.find(r->request_id);
                if (oit != outputs.end()) {
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        last_decode_step_ms_ = oit->second.step_ms;
                    }
                    handle_new_tokens(r->request_id, oit->second);
                }
            }
            for (const auto& item : pb_items) {
                auto* pr = item.req;
                const std::string prid = pr->request_id;
                pr->h2d_layer_consumer_id = -1;
                pr->h2d_layer_fence_id = 0;
                pr->prefill_cursor = item.chunk_end;
                const bool pr_mm_ok = pr->multimodal.empty() ||
                    (pr->cache_token_ids.size() == pr->prompt_token_ids.size() && !pr->cache_token_ids.empty());
                if (pr_mm_ok && !pr->disable_prefix_cache && item.chunk_end > item.chunk_start) {
                    const auto& pr_keys =
                        (pr->cache_token_ids.size() == pr->prompt_token_ids.size() && !pr->cache_token_ids.empty())
                            ? pr->cache_token_ids
                            : pr->prompt_token_ids;
                    kv_.checkpoint_request_state(prid, pr_keys, item.chunk_end);
                }
                auto oit = outputs.find(prid);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    prefill_chunks_total_ += 1;
                    if (oit != outputs.end()) last_prefill_chunk_ms_ = oit->second.step_ms;
                    if (item.is_last_chunk) {
                        auto pit = std::find(prefilling_.begin(), prefilling_.end(), prid);
                        if (pit != prefilling_.end()) prefilling_.erase(pit);
                        pr->state = RequestState::Decoding;
                        if (std::find(decoding_.begin(), decoding_.end(), prid) == decoding_.end()) {
                            decoding_.push_back(prid);
                        }
                    }
                    sync_queue_atomics_locked();
                }
                if (item.is_last_chunk && oit != outputs.end()) {
                    handle_new_tokens(prid, oit->second);
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                piggyback_steps_total_ += 1;
                piggyback_prefill_tokens_total_ += pb_total_toks;
            }
            decode_turns_since_prefill_ = 0;
            prefill_turns_since_decode_ = 0;
            piggyback_turns_since_long_prefill_ = has_non_pb_prefill ? (piggyback_turns_since_long_prefill_ + 1) : 0;
            return true;
        }

        // Anti-Poisoning Decode Partitioning:
        // Never let 1 penalty / grammar / logprobs / logit_bias request poison a 64..256 fast GPU-resident batch!
        // When BOTH fast and slow-sampling requests are active in `decoding_`, run the fast GPU-resident batch
        // at full speed and interleave the isolated slow-sampling sub-batch every few turns (zero starvation!).
        bool has_deferred_slow = false;
        {
            std::vector<GenerationRequest*> fast_reqs, slow_reqs;
            fast_reqs.reserve(reqs_raw.size());
            for (auto* r : reqs_raw) {
                if (r->needs_slow_sampling()) slow_reqs.push_back(r);
                else fast_reqs.push_back(r);
            }
            if (!fast_reqs.empty() && !slow_reqs.empty()) {
                const int slow_cadence = (fast_reqs.size() >= 16) ? 3 : 2;
                if (fast_turns_since_slow_decode_ >= slow_cadence) {
                    fast_turns_since_slow_decode_ = 0;
                    reqs_raw.swap(slow_reqs);
                } else {
                    fast_turns_since_slow_decode_ += 1;
                    reqs_raw.swap(fast_reqs);
                    has_deferred_slow = true;
                }
            } else {
                fast_turns_since_slow_decode_ = 0;
            }
        }

        // 1) Solo greedy (no penalties/grammar/logprobs) + DFlash -> Zero-CU 4-GPU AQL Packet Switch Multi-Step Burst
        // 2) Solo non-greedy OR Batched bs=2..max_spec_batch ->
        //    Zero-CPU GPU-Resident Mega-Graph Multi-Step Burst + 1-Step-Ahead Async Shadow Streaming!
        const int dec_n = static_cast<int>(reqs_raw.size());
        const int max_spec_batch = std::max(std::max(1, caps.max_batch_size), caps.dp_ep_max_bs);
        // When the model supports GPU-resident async shadow-streaming bursts (e.g., DeepSeek-V4.1 AQL Tree/Ragged),
        // route B=1 greedy through the same shadow-continue path so GPU-resident Tree/N-gram state persists across
        // consecutive bursts with ZERO per-burst H2D resets and ZERO CPU detok/SSE bubbles!
        const bool solo_gpu_stream =
            (dec_n == 1 && !has_prefill && caps.gpu_resident_burst && !caps.spatial_dual_queue &&
             model_.supports_speculative() && model_.supports_gpu_resident_batch(reqs_raw));
        const bool solo_greedy_aql =
            (!solo_gpu_stream && dec_n == 1 && reqs_raw[0]->sampling.is_greedy() &&
             !reqs_raw[0]->needs_slow_sampling() && model_.supports_speculative());
        const bool gpu_batch = !solo_greedy_aql && model_.supports_speculative() && dec_n <= max_spec_batch &&
                               model_.supports_gpu_resident_batch(reqs_raw);
        ExecutionLane dec_lane = ExecutionLane::FullChip;
        if (spatial_enabled && bulk_running && (solo_greedy_aql || (gpu_batch && spatial_tp_batch(dec_n)))) {
            ExecutionLane bulk_lane;
            bool phase_gate;
            dq_ctrl_.select_lanes(sp_plan, dec_n, solo_greedy_aql ? active_bulk_tokens_ : 0,
                                  dec_lane, bulk_lane, phase_gate);
            // A promotion or batch-size change takes effect at the *next* bulk slice.
            if (bulk_lane != active_bulk_lane_ && dec_lane != ExecutionLane::FullChip) {
                if (active_bulk_lane_ == ExecutionLane::SpatialBulkWide) dec_lane = ExecutionLane::SpatialExpressWide;
                else if (active_bulk_lane_ == ExecutionLane::SpatialBulk) dec_lane = ExecutionLane::SpatialExpress;
                else dec_lane = ExecutionLane::FullChip;
            }
        }
        if (bulk_running && dec_lane == ExecutionLane::FullChip) {
            model_.sync_bulk_slice();
        }
        // Cooperative slices finish synchronously; pending prefill still counts as mixed for the re-probe timer.
        const bool mixed_decode = bulk_running ||
            (spatial_enabled && dq_ctrl_.mode == DualQueueMode::CooperativeFullChip && has_prefill);

        auto finish_decode_batch = [&](const auto& outputs) {
            if (!outputs.empty()) {
                const auto& first_out = outputs.begin()->second;
                std::lock_guard<std::mutex> lk(mu_);
                last_decode_step_ms_ = first_out.step_ms;
                forward_decode_seconds_ += forward_seconds(first_out);
            }
            for (const auto& [rid, out] : outputs) {
                handle_new_tokens(rid, out);
            }
        };

        if (solo_greedy_aql) {
            auto* req = reqs_raw[0];
            int burst = std::clamp(cfg_.spec_burst_steps, 1, cap_max_burst);
            if (has_prefill) burst = 1;  // Fine cadence while bulk prefill is active (or spatial concurrent!)
            int rem = req->sampling.max_tokens - static_cast<int>(req->output_token_ids.size());
            if (rem <= max_blk_reserve) burst = 1;
            StepOutput out = model_.spec_decode_step(*req, burst, dec_lane);
            {
                std::lock_guard<std::mutex> lk(mu_);
                last_decode_step_ms_ = out.step_ms;
                forward_decode_seconds_ += forward_seconds(out);
                if (spatial_enabled || !bulk_running) dq_ctrl_.observe_decode(1, dec_lane, out.step_ms, mixed_decode);
            }
            handle_new_tokens(req->request_id, out);
        } else if (model_.supports_speculative() && dec_n <= max_spec_batch) {
            // Engine-Owned Slot-Sticky Expert-Affinity Queue Weaving:
            // Re-order ONLY when batch membership changes so steady-state GPU-resident page tables stay 100% zero-copy!
            if (cfg_.enable_expert_weaving && caps.expert_affinity_weaving &&
                reqs_raw.size() >= 3 && static_cast<int>(reqs_raw.size()) <= std::max(1, caps.max_batch_size)) {
                bool same_set = (reqs_raw.size() == last_woven_batch_ids_.size());
                if (same_set) {
                    std::unordered_set<std::string> prev_set(last_woven_batch_ids_.begin(), last_woven_batch_ids_.end());
                    for (auto* r : reqs_raw) {
                        if (!prev_set.count(r->request_id)) { same_set = false; break; }
                    }
                }
                if (same_set) {
                    // Preserve exact GPU-resident slot order for zero page-table re-uploads!
                    std::unordered_map<std::string, GenerationRequest*> by_id;
                    by_id.reserve(reqs_raw.size());
                    for (auto* r : reqs_raw) by_id[r->request_id] = r;
                    std::vector<GenerationRequest*> sticky;
                    sticky.reserve(reqs_raw.size());
                    for (const auto& id : last_woven_batch_ids_) {
                        auto it = by_id.find(id);
                        if (it != by_id.end()) sticky.push_back(it->second);
                    }
                    if (sticky.size() == reqs_raw.size()) reqs_raw.swap(sticky);
                } else {
                    std::vector<const ExpertAffinityProfile*> profs;
                    profs.reserve(reqs_raw.size());
                    for (auto* r : reqs_raw) profs.push_back(&r->expert_affinity);
                    auto order = weave_indices_by_expert_affinity(profs);
                    std::vector<GenerationRequest*> woven;
                    woven.reserve(reqs_raw.size());
                    last_woven_batch_ids_.clear();
                    last_woven_batch_ids_.reserve(reqs_raw.size());
                    for (int idx : order) {
                        woven.push_back(reqs_raw[idx]);
                        last_woven_batch_ids_.push_back(reqs_raw[idx]->request_id);
                    }
                    reqs_raw.swap(woven);
                }
            }

            // Engine-Owned Per-Request Ragged Elastic-W Plan (unified across TP4 bs=2..64 AND DP4+EP4 bs=65..256!):
            ElasticSpecPlan elastic_plan;
            const ElasticSpecPlan* elastic_ptr = nullptr;
            if (cfg_.enable_elastic_spec && caps.elastic_ragged_spec && dec_n <= max_spec_batch) {
                const int B = static_cast<int>(reqs_raw.size());
                double batch_ema_sum = 0.0;
                int batch_ema_cnt = 0;
                for (auto* r : reqs_raw) {
                    if (r->accept_ema > 0.05) { batch_ema_sum += r->accept_ema; ++batch_ema_cnt; }
                }
                double batch_ema = (batch_ema_cnt > 0) ? (batch_ema_sum / batch_ema_cnt) : 0.0;
                if (model_.plan_elastic_spec(reqs_raw, cfg_, batch_ema, elastic_plan) &&
                    static_cast<int>(elastic_plan.req_w.size()) == B) {
                    int min_w = std::max(2, cap_max_blk), max_w = 2, total_rows = 0;
                    for (int b = 0; b < B; ++b) {
                        int w = std::clamp(elastic_plan.req_w[b], 2, std::max(2, cap_max_blk));
                        if (!reqs_raw[b]->pending_draft_tokens.empty()) {
                            w = std::min(w, static_cast<int>(reqs_raw[b]->pending_draft_tokens.size()) + 1);
                        }
                        w = std::clamp(w, 2, std::max(2, cap_max_blk));
                        reqs_raw[b]->target_spec_width = w;
                        elastic_plan.req_w[b] = w;
                        total_rows += w;
                        max_w = std::max(max_w, w);
                        min_w = std::min(min_w, w);
                    }
                    elastic_plan.total_active_rows = total_rows;
                    elastic_plan.max_w = caps.snap_spec_width_bucket(
                        elastic_plan.max_w >= max_w ? elastic_plan.max_w : max_w);
                    elastic_plan.is_ragged = (min_w < elastic_plan.max_w);
                    elastic_ptr = &elastic_plan;
                } else {
                    const int max_spec_cap = std::max(2, cap_max_blk);
                    elastic_plan.req_w.resize(B, max_spec_cap);
                    // For high-batch (B >= 32), anchor the padded graph bucket ceiling `bucket_cap` on `batch_ema`
                    // (not the single loudest outlier out of 256 requests, which previously dragged W=4 -> W=6 = +50% cost!).
                    int bucket_cap = max_spec_cap;
                    if (B >= 3 && cfg_.spec_block_size == 0 && cfg_.adaptive_spec) {
                        int bw = select_per_request_spec_width(
                            B, cfg_.adaptive_spec, cfg_.spec_block_size,
                            batch_ema, batch_ema, 0.0f, bucket_cap);
                        // Promote high-batch DP+EP from W=4 -> W=6 only when whole-batch acceptance truly exceeds 3.75!
                        if (caps.dp_ep_gpu_resident && B >= caps.dp_ep_min_bs && batch_ema >= 3.75) {
                            bw = std::max(bw, std::min(6, bucket_cap));
                        }
                        bucket_cap = std::clamp(bw, 2, bucket_cap);
                    }
                    int max_w = 2, min_w = bucket_cap;
                    for (int b = 0; b < B; ++b) {
                        int w = select_per_request_spec_width(
                            B, cfg_.adaptive_spec, cfg_.spec_block_size,
                            reqs_raw[b]->accept_ema, batch_ema, reqs_raw[b]->draft_confidence,
                            bucket_cap);
                        if (!reqs_raw[b]->pending_draft_tokens.empty()) {
                            w = std::min(w, static_cast<int>(reqs_raw[b]->pending_draft_tokens.size()) + 1);
                        }
                        w = std::clamp(w, 2, bucket_cap);
                        reqs_raw[b]->target_spec_width = w;
                        elastic_plan.req_w[b] = w;
                        elastic_plan.total_active_rows += w;
                        max_w = std::max(max_w, w);
                        min_w = std::min(min_w, w);
                    }
                    elastic_plan.max_w = caps.snap_spec_width_bucket(max_w);
                    elastic_plan.is_ragged = (min_w < elastic_plan.max_w);
                    elastic_ptr = &elastic_plan;
                }
            }

            const int step_stride = std::max(1, elastic_ptr ? elastic_ptr->max_w : cap_max_blk);
            auto compute_safe_burst = [&](const std::vector<GenerationRequest*>& batch, bool prefill_pending) -> int {
                if (prefill_pending) return 1;
                int max_b = std::clamp(cfg_.spec_burst_steps, 1, cap_max_burst);
                const bool is_dp4_b = (caps.dp_ep_gpu_resident && static_cast<int>(batch.size()) >= caps.dp_ep_min_bs);
                int target = (batch.size() <= 16) ? max_b : std::min(max_b, is_dp4_b ? 2 : 2);
                int min_rem = 1000000;
                for (auto* r : batch) {
                    int rem = r->sampling.max_tokens - static_cast<int>(r->output_token_ids.size());
                    min_rem = std::min(min_rem, rem);
                    int kv_headroom = static_cast<int>(r->kv_slot_ids.size()) - (r->total_len() - 1);
                    int max_by_kv = std::max(1, (kv_headroom / step_stride) - 1);
                    target = std::min(target, max_by_kv);
                }
                int max_by_rem = std::max(1, min_rem / step_stride);
                return std::clamp(std::min(target, max_by_rem), 1, max_b);
            };

            if (gpu_batch) {
                int burst = compute_safe_burst(reqs_raw, has_prefill);
                if (model_.spec_decode_batch_launch_async(reqs_raw, burst, elastic_ptr, dec_lane)) {
                    const int max_shadow_rounds = has_deferred_slow ? 3 : 32;
                    for (int round = 0; round < max_shadow_rounds; ++round) {
                        auto outputs = model_.spec_decode_batch_collect_async();

                        bool can_shadow_continue = false;
                        int next_burst = 1;
                        if (!bulk_running && !stop_.load() && round + 1 < max_shadow_rounds) {
                            // Async next-step prefetch: while the current decode burst just finished,
                            // immediately admit newly arrived requests to kick off their 0-CU SDMA H2D
                            // load-back in the background, and ONLY break shadow-streaming once at least
                            // one prefill request is ACTUALLY ready (H2D complete)!
                            if (intake_pending_.load(std::memory_order_acquire) > 0) {
                                admit_waiting();
                            }
                            bool has_ready_new_work = false;
                            {
                                std::lock_guard<std::mutex> lk(mu_);
                                if (!waiting_.empty()) {
                                    has_ready_new_work = true;
                                } else if (!prefilling_.empty()) {
                                    for (const auto& prid : prefilling_) {
                                        auto pit = active_.find(prid);
                                        if (pit != active_.end() && !pit->second.cache_restore_pending) {
                                            has_ready_new_work = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (!has_ready_new_work && !prefilling_.empty()) {
                                poll_pending_restores();
                                std::lock_guard<std::mutex> lk(mu_);
                                for (const auto& prid : prefilling_) {
                                    auto pit = active_.find(prid);
                                    if (pit != active_.end() && !pit->second.cache_restore_pending) {
                                        has_ready_new_work = true;
                                        break;
                                    }
                                }
                            }
                            if (!has_ready_new_work) {
                                const auto& model_eos = model_.eos_token_ids();
                                bool all_will_continue = true;
                                int min_rem_after = 1000000;
                                for (auto* r : reqs_raw) {
                                    if (r->aborted.load()) { all_will_continue = false; break; }
                                    auto oit = outputs.find(r->request_id);
                                    if (oit == outputs.end()) { all_will_continue = false; break; }
                                    const auto& toks = oit->second.next_token_ids;
                                    if (!r->sampling.stop.empty()) { all_will_continue = false; break; }
                                    int cur_out = static_cast<int>(r->output_token_ids.size());
                                    for (int32_t tid : toks) {
                                        const bool allow_stop =
                                            (r->sampling.min_tokens <= 0 || cur_out >= r->sampling.min_tokens);
                                        if (allow_stop) {
                                            if (!r->sampling.ignore_eos && model_eos.count(tid)) {
                                                all_will_continue = false; break;
                                            }
                                            for (int32_t s : r->sampling.stop_token_ids) {
                                                if (s == tid) { all_will_continue = false; break; }
                                            }
                                            if (!all_will_continue) break;
                                        }
                                        ++cur_out;
                                        if (cur_out >= r->sampling.max_tokens) { all_will_continue = false; break; }
                                    }
                                    if (!all_will_continue) break;
                                    int rem_after = r->sampling.max_tokens - cur_out;
                                    int total_after = r->prompt_len() + cur_out;
                                    if (total_after >= cfg_.max_seq_len) { all_will_continue = false; break; }
                                    min_rem_after = std::min(min_rem_after, rem_after);
                                    if (static_cast<int>(r->kv_slot_ids.size()) < total_after + std::max(2 * step_stride, 16)) {
                                        all_will_continue = false; break;
                                    }
                                }
                                if (all_will_continue) {
                                    bool has_loading_prefill = false;
                                    {
                                        std::lock_guard<std::mutex> lk(mu_);
                                        has_loading_prefill = !prefilling_.empty();
                                    }
                                    if (has_loading_prefill) {
                                        // Keep decode stepping 1 burst step (~5ms) at a time while async SDMA H2D
                                        // streams in the background, so the prefill runs on the very next step!
                                        next_burst = 1;
                                    } else {
                                        int max_b = std::clamp(cfg_.spec_burst_steps, 1, cap_max_burst);
                                        const bool is_dp4_b = (caps.dp_ep_gpu_resident && static_cast<int>(reqs_raw.size()) >= caps.dp_ep_min_bs);
                                        int tgt = (reqs_raw.size() <= 16 && !is_dp4_b) ? max_b : std::min(max_b, 2);
                                        int max_by_rem = std::max(1, min_rem_after / step_stride);
                                        next_burst = std::clamp(std::min(tgt, max_by_rem), 1, max_b);
                                    }
                                    can_shadow_continue = model_.spec_decode_batch_continue_async(next_burst);
                                }
                            }
                        }

                        // A collected burst reports the same per-step latency for every request.
                        // Count it once, against the lane used by this launch and its shadow continuations.
                        if (!outputs.empty()) {
                            const double step_ms = outputs.begin()->second.step_ms;
                            std::lock_guard<std::mutex> lk(mu_);
                            last_decode_step_ms_ = step_ms;
                            forward_decode_seconds_ += forward_seconds(outputs.begin()->second);
                            if (spatial_tp_batch(dec_n) && (spatial_enabled || !bulk_running)) {
                                dq_ctrl_.observe_decode(dec_n, dec_lane, step_ms, mixed_decode);
                            }
                        }
                        // Batch-sync KV of all finishing requests in ONE call (eliminates 256 serial DP4->TP4 syncs!)
                        if (outputs.size() >= 2) {
                            const auto& model_eos = model_.eos_token_ids();
                            std::vector<GenerationRequest*> finishing_reqs;
                            for (auto* r : reqs_raw) {
                                if (!r || r->aborted.load() || !r->multimodal.empty()) continue;
                                auto oit = outputs.find(r->request_id);
                                if (oit == outputs.end()) continue;
                                int cur_out = static_cast<int>(r->output_token_ids.size());
                                bool will_fin = false;
                                for (int32_t tid : oit->second.next_token_ids) {
                                    const bool allow_stop =
                                        (r->sampling.min_tokens <= 0 || cur_out >= r->sampling.min_tokens);
                                    if (allow_stop) {
                                        if (!r->sampling.ignore_eos && model_eos.count(tid)) {
                                            will_fin = true; break;
                                        }
                                        for (int32_t s : r->sampling.stop_token_ids) {
                                            if (s == tid) { will_fin = true; break; }
                                        }
                                        if (will_fin) break;
                                    }
                                    ++cur_out;
                                    if (cur_out >= r->sampling.max_tokens) { will_fin = true; break; }
                                }
                                if (will_fin) finishing_reqs.push_back(r);
                            }
                            if (finishing_reqs.size() >= 2) {
                                model_.on_requests_finished(finishing_reqs);
                            }
                        }
                        for (const auto& [rid, out] : outputs) {
                            handle_new_tokens(rid, out);
                        }

                        if (!can_shadow_continue) break;
                    }
                } else {
                    if (dec_lane != ExecutionLane::FullChip) model_.sync_bulk_slice();
                    finish_decode_batch(model_.spec_decode_batch(reqs_raw));
                }
            } else {
                finish_decode_batch(model_.spec_decode_batch(reqs_raw));
            }
        } else {
            finish_decode_batch(model_.decode_step(reqs_raw));
        }

        prefill_turns_since_decode_ = 0;
        if (has_prefill) {
            decode_turns_since_prefill_ += 1;
            std::lock_guard<std::mutex> lk(mu_);
            preemptions_total_ += 1;
        } else {
            decode_turns_since_prefill_ = 0;
            piggyback_turns_since_long_prefill_ = 0;
        }
        return true;
    }
    // Run ONE bounded prefill chunk/batch of waiting prefill requests
    decode_turns_since_prefill_ = 0;
    prefill_turns_since_decode_ += 1;
    piggyback_turns_since_long_prefill_ = 0;
    // DeepSeek splits larger forwards recursively at this physical row limit.
    // Those internal boundaries are otherwise invisible to the scheduler.
    constexpr int kDeepSeekTileRows = 4096;
    const bool c2_prefill = model_.model_type() == "deepseek_v41";
    const int wave_rows = std::min(kDeepSeekTileRows, has_decode
        ? std::min(cfg_.mode2_prefill_chunk_size, cfg_.prefill_chunk_size)
        : cfg_.prefill_chunk_size);
    bool split_wave_body = false;
    // prefilling_ with zero mid-layer checkpoint and zero pending CPU restore, prefill them in ONE
    // batched 2-MB overlapped GPU forward sweep so concurrent bs=2..64 waves enter decoding_ together!
    {
        std::vector<std::shared_ptr<GenerationRequest>> batch_sp;
        std::vector<GenerationRequest*> batch_raw;
        std::vector<std::string> batch_rids;
        int sum_toks = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            // When prefilling_ has a backlog (>=4 waiting), coalesce up to 16K tokens (including 6K..8K prompts!)
            // in one 2-MB overlapped sweep (~175ms for 16K = 92K tok/s) instead of 4-layer serial slicing!
            const bool heavy_pf_backlog = (prefilling_.size() >= 4 && has_established_decode);
            // Keep per-turn prefill_batch token budget aligned with cfg_.prefill_chunk_size when
            // active decoders are running (prevents 600ms+ decode stalls when packing 8K-16K tokens
            // across 2+ consecutive 4K internal sweeps inside prefill_batch!).
            const int pf_batch_tok_cap = has_decode
                ? std::max(cfg_.prefill_chunk_size, 4096)
                : ((!has_established_decode || heavy_pf_backlog) ? 16384 : 8192);
            int pf_batch_rem_cap =
                heavy_pf_backlog
                    ? std::min(8192, pf_batch_tok_cap)
                    : ((!has_decode || prefilling_.size() >= 3 || (prefilling_.size() >= 2 && has_batchable_short_prefill))
                           ? 3584
                           : 512);
            // Gather tails that fit one physical tile before sampling. Only
            // bypass a ready tail for a same-priority peer that can join it
            // after exactly one body, never for an unrelated long prompt.
            if (c2_prefill && wave_rows > 1 && prefilling_.size() >= 2 && !long_prefill_due) {
                auto body = prefilling_.end();
                const int tail_budget = std::min(kDeepSeekTileRows, pf_batch_tok_cap);
                // The mixed-load 512-row cap is for fresh short requests, not
                // the final two prepared tails when their sum fits one tile.
                const int tail_cap = std::min(kDeepSeekTileRows, std::max(3584, pf_batch_rem_cap));
                int members = 0, ready_count = 0, tail_rows = 0, priority = 0;
                for (auto p = prefilling_.begin(); p != prefilling_.end(); ++p) {
                    auto it = active_.find(*p);
                    if (it == active_.end()) break;
                    const auto& r = *it->second.req;
                    if (r.aborted.load() || r.prefill_layer_cursor || !r.multimodal.empty() ||
                        (members && r.priority != priority)) break;
                    priority = r.priority;
                    const bool fresh = r.prefill_cursor == r.cached_prefix_len;
                    const int start = r.prefill_cursor;
                    const int tile_start = fresh ? start - (start & 1) : start;
                    const bool needs_body = r.prompt_len() - tile_start > wave_rows;
                    const int tail_start = needs_body ? tile_start + wave_rows : start;
                    // prefill_batch reserves one extra row for any odd start.
                    const int tail = r.prompt_len() - tail_start + (tail_start & 1);
                    if (tail <= 0 || tail > tail_cap ||
                        tail > tail_budget - tail_rows ||
                        (!needs_body && (it->second.cache_restore_pending || (fresh && has_decode)))) break;
                    if (needs_body) {
                        if (body == prefilling_.end()) body = p;
                    } else {
                        ++ready_count;
                    }
                    tail_rows += tail;
                    ++members;
                }
                const int min_pack = has_decode ? 2 : 4;
                if (members >= 2 && body != prefilling_.end() && ready_count < min_pack) {
                    if (body != prefilling_.begin())
                        std::rotate(prefilling_.begin(), body, body + 1);
                    split_wave_body = true;
                } else if (ready_count >= 2) {
                    pf_batch_rem_cap = std::max(pf_batch_rem_cap, tail_cap);
                }
            }
            const bool head_mid_slice = (!prefilling_.empty() && active_.count(prefilling_.front()) &&
                                         active_.at(prefilling_.front()).req->prefill_layer_cursor > 0);
            const bool head_is_long = (!prefilling_.empty() && active_.count(prefilling_.front()) &&
                                       (active_.at(prefilling_.front()).req->prompt_len() -
                                        active_.at(prefilling_.front()).req->prefill_cursor) > pf_batch_rem_cap);
            const bool force_head_long = head_is_long && (long_prefill_due || prefill_batch_skips_head_ >= 1);
            if (!split_wave_body && !head_mid_slice && !force_head_long) {
                for (const auto& prid : prefilling_) {
                    auto it = active_.find(prid);
                    if (it == active_.end() || it->second.req->aborted.load()) continue;
                    auto& pr = *it->second.req;
                    int rem = pr.prompt_len() - pr.prefill_cursor;
                    if (pr.prefill_layer_cursor != 0 || it->second.cache_restore_pending ||
                        !pr.multimodal.empty() || rem <= 0 || rem > pf_batch_rem_cap ||
                        (c2_prefill && rem + (pr.prefill_cursor & 1) > kDeepSeekTileRows)) {
                        if (!batch_raw.empty()) continue;
                        if (head_is_long) continue;
                        break;
                    }
                    int max_pf_batch = std::clamp(cfg_.max_num_seqs, 64, std::max(256, model_.capabilities().dp_ep_max_bs));
                    if (static_cast<int>(batch_raw.size()) >= max_pf_batch) break;
                    if (sum_toks + rem > pf_batch_tok_cap) {
                        if (batch_raw.size() >= 2) break;
                        continue;
                    }
                    batch_sp.push_back(it->second.req);
                    batch_raw.push_back(it->second.req.get());
                    batch_rids.push_back(prid);
                    sum_toks += rem;
                }
            }
            if (batch_raw.size() >= 2) {
                prefill_batch_skips_head_ = head_is_long ? (prefill_batch_skips_head_ + 1) : 0;
            } else {
                prefill_batch_skips_head_ = 0;
            }
        }
        if (batch_raw.size() >= 2) {
            auto outs = model_.prefill_batch(batch_raw);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!outs.empty()) {
                    forward_extend_seconds_ += forward_seconds(outs.begin()->second);
                    prefill_computed_tokens_ += sum_toks;
                }
                for (size_t i = 0; i < batch_rids.size(); ++i) {
                    const auto& brid = batch_rids[i];
                    auto* br = batch_raw[i];
                    br->h2d_layer_consumer_id = -1;
                    br->h2d_layer_fence_id = 0;
                    br->prefill_cursor = br->prompt_len();
                    auto pit = std::find(prefilling_.begin(), prefilling_.end(), brid);
                    if (pit != prefilling_.end()) prefilling_.erase(pit);
                    br->state = RequestState::Decoding;
                    if (std::find(decoding_.begin(), decoding_.end(), brid) == decoding_.end()) {
                        decoding_.push_back(brid);
                    }
                    prefill_chunks_total_ += 1;
                    auto oit = outs.find(brid);
                    if (oit != outs.end()) last_prefill_chunk_ms_ = oit->second.step_ms;
                }
                sync_queue_atomics_locked();
            }
            for (size_t i = 0; i < batch_rids.size(); ++i) {
                const auto& brid = batch_rids[i];
                auto* br = batch_raw[i];
                const bool br_mm_ok = br->multimodal.empty() ||
                    (br->cache_token_ids.size() == br->prompt_token_ids.size() && !br->cache_token_ids.empty());
                if (br_mm_ok && !br->disable_prefix_cache && br->prompt_len() > 0 &&
                    (kv_.spec().swa_ring_require_exact_ckpt || br->prompt_len() > kv_.spec().sliding_window)) {
                    const auto& br_keys =
                        (br->cache_token_ids.size() == br->prompt_token_ids.size() && !br->cache_token_ids.empty())
                            ? br->cache_token_ids
                            : br->prompt_token_ids;
                    kv_.checkpoint_request_state(brid, br_keys, br->prompt_len());
                }
                auto oit = outs.find(brid);
                if (oit != outs.end()) handle_new_tokens(brid, oit->second);
            }
            return true;
        }
    }
    std::string rid;
    std::shared_ptr<GenerationRequest> req_sp;
    RequestCacheAllocation pending_restore;
    bool need_wait_restore = false;
    bool aborted_head = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (prefilling_.empty()) return true;
        // Prefer the earliest prefill request whose async H2D restore is already ready (zero stall!),
        // rotating it ahead of still-loading requests unless every waiting prefill is still loading.
        auto ready_it = prefilling_.end();
        for (auto pit = prefilling_.begin(); pit != prefilling_.end(); ++pit) {
            auto ait = active_.find(*pit);
            if (ait != active_.end() && !ait->second.req->aborted.load() && !ait->second.cache_restore_pending) {
                ready_it = pit;
                break;
            }
        }
        if (ready_it != prefilling_.end() && ready_it != prefilling_.begin()) {
            std::rotate(prefilling_.begin(), ready_it, ready_it + 1);
        }
        rid = prefilling_.front();
        auto it = active_.find(rid);
        if (it == active_.end() || it->second.req->aborted.load()) {
            prefilling_.pop_front();
            finalize_request_locked(rid, FinishReason::Aborted);
            sync_queue_atomics_locked();
            aborted_head = true;
        } else {
            req_sp = it->second.req;
            if (it->second.cache_restore_pending) {
                pending_restore = std::move(it->second.cache_alloc);
                it->second.cache_restore_pending = false;
                need_wait_restore = true;
            }
        }
    }
    if (aborted_head) {
        flush_deferred_finals();
        return true;
    }

    // Wait on tandem recurrent State H2D (if any). For KV H2D, if the model supports per-layer
    // Furnace `LayerDoneCounter` overlap (`consumer_id >= 0`), the model waits per-layer on GPU
    // compute stream (`wait_layer_h2d_on_compute(lid)`) with ZERO host stall; otherwise sync here!
    if (need_wait_restore) {
        if (pending_restore.state.pending_h2d_ack != 0 || pending_restore.state.restored_hash != 0) {
            if (kv_.state_cache()) kv_.state_cache()->wait_restore(pending_restore.state);
        }
        if (pending_restore.kv_load_handle.fence_id != 0 && pending_restore.kv_load_handle.consumer_id < 0) {
            kv_.wait_allocation_ready(pending_restore);
        }
    }

    int c0 = req_sp->prefill_cursor;
    // Adaptive chunk size:
    // - Pure prefill (no active decode): up to cfg_.prefill_chunk_size (default 16384) via 2-MB overlapped prefill.
    // - Mode 2 mixed load (decode active): Zero-Save 2-MB Overlapped Prefill at cfg_.mode2_prefill_chunk_size
    //   (default 4096 tokens) sliced every cfg_.prefill_slice_layers (default 4 layers -> ~5-8 ms/slice!),
    //   eliminating ALL bulk_*_save D2D copies while delivering 2-3x faster concurrent 8K/16K prefill!
    int active_dec_n = 0;
    int waiting_pf_n = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_dec_n = static_cast<int>(decoding_.size());
        waiting_pf_n = static_cast<int>(prefilling_.size());
    }
    int eff_chunk = split_wave_body ? wave_rows : cfg_.prefill_chunk_size;
    if (req_sp->prefill_slice_chunk_end > c0) {
        eff_chunk = req_sp->prefill_slice_chunk_end - c0;
    } else if (has_decode) {
        int base_m2 = std::clamp(cfg_.mode2_prefill_chunk_size, 512, cfg_.prefill_chunk_size);
        int m2_chunk = (waiting_pf_n >= 4 || active_dec_n >= 32)
                           ? cfg_.prefill_chunk_size
                           : ((active_dec_n >= 2) ? std::min(cfg_.prefill_chunk_size, base_m2 * 2) : base_m2);
        eff_chunk = std::min(eff_chunk, m2_chunk);
    }
    // On an odd cache hit DeepSeek must replay the even predecessor. Count
    // it inside the first non-final chunk's budget, keeping subsequent cuts
    // pair-aligned for even chunk sizes. Never shorten a resumed layer slice.
    if (c2_prefill && req_sp->prefill_slice_chunk_end <= c0 && c0 == req_sp->cached_prefix_len &&
        (c0 & 1) && eff_chunk > 1 && (split_wave_body || req_sp->prompt_len() - c0 > eff_chunk)) {
        --eff_chunk;
    }
    int c1 = std::min(req_sp->prompt_len(), c0 + eff_chunk);
    req_sp->prefill_slice_chunk_end = c1;
    bool is_last = (c1 >= req_sp->prompt_len());
    const int model_layers = (caps.num_layers > 0) ? caps.num_layers : 48;
    // Under heavy prefill backlog (>=4 queued) or DP+EP high-batch, run 24-48 layer slices (~70-150ms)
    // so 6K-16K prompts finish in 1-2 turns at 90K tok/s instead of 12x serial 4-layer slices (which
    // blew TTFT to 15-30s!), while preserving fine 4-layer slicing for interactive solo/low-batch!
    int slice_layers = model_layers;
    if (has_decode && cfg_.prefill_slice_layers > 0 && cfg_.prefill_slice_layers < model_layers) {
        if (waiting_pf_n >= 4 || (caps.dp_ep_gpu_resident && active_dec_n >= caps.dp_ep_min_bs)) {
            slice_layers = (c2_prefill && waiting_pf_n >= 4 && (c1 - c0) <= kDeepSeekTileRows)
                               ? model_layers
                               : std::min(model_layers, std::max(cfg_.prefill_slice_layers, 24));
        } else if (active_dec_n >= 32) {
            slice_layers = std::min(model_layers, std::max(cfg_.prefill_slice_layers, 12));
        } else {
            slice_layers = dq_ctrl_.compute_budget_slice_layers(active_dec_n, cfg_.prefill_slice_layers, model_layers);
        }
    }
    ExecutionLane pf_lane = ExecutionLane::FullChip;
    bool phase_gate = false;
    if (has_decode && spatial_enabled && slice_layers < model_layers && model_.supports_speculative()) {
        std::lock_guard<std::mutex> lk(mu_);
        const int dec_n = static_cast<int>(decoding_.size());
        const bool spatial_eligible = (dec_n == 1 || spatial_tp_batch(dec_n)) &&
            std::all_of(decoding_.begin(), decoding_.end(), [&](const std::string& id) {
                const auto it = active_.find(id);
                if (it == active_.end()) return false;
                const auto& r = *it->second.req;
                return !r.needs_slow_sampling() && (dec_n != 1 || r.sampling.is_greedy());
            });
        if (spatial_eligible) {
            ExecutionLane dec_lane;
            dq_ctrl_.select_lanes(sp_plan, dec_n, c1 - c0, dec_lane, pf_lane, phase_gate);
            phase_gate = phase_gate && cfg_.enable_bulk_phase_gate;
        }
    }
    const int prev_layer_cursor = req_sp->prefill_layer_cursor;
    auto [chunk_done, out] = model_.prefill_chunk_sliced(*req_sp, c0, c1, is_last, slice_layers, pf_lane, phase_gate);
    active_bulk_lane_ = pf_lane;
    active_bulk_tokens_ = c1 - c0;
    const int layers_adv = req_sp->prefill_layer_cursor - prev_layer_cursor;
    if (pf_lane == ExecutionLane::FullChip && layers_adv > 0) {
        dq_ctrl_.observe_prefill_slice(layers_adv, out.step_ms);
    }
    if (!chunk_done) {
        // Intermediate layer slice completed -> yield back to step_once() so Express Decode preempts immediately!
        std::lock_guard<std::mutex> lk(mu_);
        last_prefill_chunk_ms_ = out.step_ms;
        forward_extend_seconds_ += forward_seconds(out);
        return true;
    }
    req_sp->h2d_layer_consumer_id = -1;
    req_sp->h2d_layer_fence_id = 0;
    req_sp->prefill_cursor = c1;
    req_sp->prefill_slice_chunk_end = 0;
    // Tandem recurrent/SWA-ring state checkpointing at exact prefill chunk boundaries
    const bool sp_mm_ok = req_sp->multimodal.empty() ||
        (req_sp->cache_token_ids.size() == req_sp->prompt_token_ids.size() && !req_sp->cache_token_ids.empty());
    if (sp_mm_ok && !req_sp->disable_prefix_cache && c1 > 0 &&
        (kv_.spec().swa_ring_require_exact_ckpt || c1 > kv_.spec().sliding_window)) {
        const auto& sp_keys =
            (req_sp->cache_token_ids.size() == req_sp->prompt_token_ids.size() && !req_sp->cache_token_ids.empty())
                ? req_sp->cache_token_ids
                : req_sp->prompt_token_ids;
        kv_.checkpoint_request_state(rid, sp_keys, c1);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        prefill_chunks_total_ += 1;
        last_prefill_chunk_ms_ = out.step_ms;
        forward_extend_seconds_ += forward_seconds(out);
        prefill_computed_tokens_ += c1 - c0;
        if (is_last) {
            if (!prefilling_.empty() && prefilling_.front() == rid) prefilling_.pop_front();
            req_sp->state = RequestState::Decoding;
            if (std::find(decoding_.begin(), decoding_.end(), rid) == decoding_.end()) {
                decoding_.push_back(rid);
            }
        }
        sync_queue_atomics_locked();
    }
    if (is_last) handle_new_tokens(rid, out);
    return true;
}

namespace {

std::string fmt_count(int64_t n) {
    char b[32];
    if (n >= 1000000) std::snprintf(b, sizeof(b), "%.2fM", static_cast<double>(n) / 1e6);
    else if (n >= 1000) std::snprintf(b, sizeof(b), "%.1fk", static_cast<double>(n) / 1e3);
    else std::snprintf(b, sizeof(b), "%lld", static_cast<long long>(n));
    return b;
}

std::string fmt_rate(double r) {
    char b[32];
    if (r >= 10000.0) std::snprintf(b, sizeof(b), "%5.1fk", r / 1e3);
    else if (r >= 100.0) std::snprintf(b, sizeof(b), "%5.0f", r);
    else if (r >= 0.05) std::snprintf(b, sizeof(b), "%5.1f", r);
    else std::snprintf(b, sizeof(b), "    0");
    return b;
}

std::string mini_bar(double pct, int width = 6) {
    static constexpr const char* kFull = "\xE2\x96\xB0";  // ▰
    static constexpr const char* kEmpty = "\xE2\x96\xB1"; // ▱
    double clamped = std::clamp(pct, 0.0, 100.0);
    int filled = static_cast<int>(std::lround((clamped / 100.0) * static_cast<double>(width)));
    if (clamped > 0.1 && filled == 0) filled = 1;
    std::string out;
    out.reserve(static_cast<size_t>(width) * 3);
    for (int i = 0; i < width; ++i) out += (i < filled) ? kFull : kEmpty;
    return out;
}

std::string sparkline(const double* hist, int n, int slots = 6) {
    static constexpr const char* kBars[] = {
        "\xE2\x96\x81", "\xE2\x96\x82", "\xE2\x96\x83", "\xE2\x96\x84",
        "\xE2\x96\x85", "\xE2\x96\x86", "\xE2\x96\x87", "\xE2\x96\x88"
    };
    double hi = 1.0;
    for (int i = 0; i < n; ++i) hi = std::max(hi, hist[i]);
    std::string out;
    out.reserve(static_cast<size_t>(slots) * 3);
    int pad = std::max(0, slots - n);
    for (int i = 0; i < pad; ++i) out += "\xC2\xB7";  // ·
    for (int i = 0; i < n; ++i) {
        if (hist[i] <= 0.05) {
            out += kBars[0];
        } else {
            int idx = static_cast<int>(std::lround((hist[i] / hi) * 7.0));
            out += kBars[std::clamp(idx, 1, 7)];
        }
    }
    return out;
}

}  // namespace

void LaminarScheduler::maybe_log_stats() {
    if (cfg_.log_stats_interval_s <= 0.0) return;
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - last_log_at_).count();
    if (dt < cfg_.log_stats_interval_s) return;

    int dec_n = 0, pf_n = 0, wait_n = 0;
    int64_t d_prompt = 0, d_cached = 0, d_comp = 0, d_spec_steps = 0, d_spec_acc = 0, d_aql_steps = 0;
    int64_t total_prompt = 0, total_cached = 0;
    double step_ms = 0.0;
    DualQueueMode dq_mode = DualQueueMode::CooperativeFullChip;
    KVCacheStats kvs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        dec_n = static_cast<int>(decoding_.size());
        pf_n = static_cast<int>(prefilling_.size());
        wait_n = static_cast<int>(waiting_.size());
        d_prompt = prompt_tokens_total_ - last_log_prompt_tokens_;
        d_cached = cached_prompt_tokens_total_ - last_log_cached_prompt_tokens_;
        d_comp = completion_tokens_total_ - last_log_completion_tokens_;
        d_spec_steps = spec_steps_total_ - last_log_spec_steps_;
        d_spec_acc = spec_accepted_tokens_total_ - last_log_spec_accepted_;
        d_aql_steps = aql_burst_steps_total_ - last_log_aql_steps_;
        total_prompt = prompt_tokens_total_;
        total_cached = cached_prompt_tokens_total_;
        step_ms = last_decode_step_ms_;
        dq_mode = dq_ctrl_.mode;

        last_log_at_ = now;
        last_log_prompt_tokens_ = prompt_tokens_total_;
        last_log_cached_prompt_tokens_ = cached_prompt_tokens_total_;
        last_log_completion_tokens_ = completion_tokens_total_;
        last_log_spec_steps_ = spec_steps_total_;
        last_log_spec_accepted_ = spec_accepted_tokens_total_;
        last_log_aql_steps_ = aql_burst_steps_total_;
        kvs = kv_.stats();
    }

    const int running = dec_n + pf_n;
    const bool is_idle = (running == 0 && wait_n == 0 && d_prompt == 0 && d_comp == 0);
    if (is_idle && last_log_was_idle_) return;
    last_log_was_idle_ = is_idle;

    const double prompt_tps = static_cast<double>(d_prompt) / dt;
    const double gen_tps = static_cast<double>(d_comp) / dt;
    if (log_gen_hist_n_ < 6) {
        log_gen_hist_[log_gen_hist_n_++] = gen_tps;
    } else {
        for (int i = 0; i < 5; ++i) log_gen_hist_[i] = log_gen_hist_[i + 1];
        log_gen_hist_[5] = gen_tps;
    }

    const double gpu_kv_pct = (kvs.total_slots > 0)
        ? (100.0 * static_cast<double>(kvs.total_slots - kvs.free_slots) / static_cast<double>(kvs.total_slots))
        : 0.0;
    const double hit_pct = (d_prompt > 0)
        ? (100.0 * static_cast<double>(d_cached) / static_cast<double>(d_prompt))
        : (total_prompt > 0 ? (100.0 * static_cast<double>(total_cached) / static_cast<double>(total_prompt)) : 0.0);

    const auto caps_log = model_.capabilities();
    const bool is_tp8 = (cfg_.tp_size == 8) || (caps_log.ep_size == 8);
    const bool is_dp_active = caps_log.dp_ep_gpu_resident && dec_n >= caps_log.dp_ep_min_bs;
    const char* mode_tag = "IDLE";
    if (!is_idle) {
        if (dq_mode != DualQueueMode::CooperativeFullChip && pf_n > 0 && dec_n > 0) mode_tag = "DUAL";
        else if (is_dp_active) mode_tag = is_tp8 ? "DP8 " : "DP4 ";
        else if (dec_n >= 2) mode_tag = is_tp8 ? "TP8 " : "TP4 ";
        else if (d_aql_steps > 0 && d_aql_steps * 2 >= d_spec_steps) mode_tag = "AQL ";
        else if (d_comp > 0 || dec_n > 0) mode_tag = is_tp8 ? "TP8 " : "TP4 ";
        else mode_tag = "FILL";
    }

    std::time_t tt = std::time(nullptr);
    std::tm tm_now{};
    localtime_r(&tt, &tm_now);
    char ts[16];
    std::strftime(ts, sizeof(ts), "%H:%M:%S", &tm_now);

    static const bool use_color = (::isatty(STDERR_FILENO) != 0) && (std::getenv("NO_COLOR") == nullptr);
    const char* C_RST  = use_color ? "\x1b[0m"            : "";
    const char* C_DIM  = use_color ? "\x1b[38;5;242m"     : "";
    const char* C_CYN  = use_color ? "\x1b[1;38;5;45m"    : "";  // electric cyan
    const char* C_BADG = use_color ? "\x1b[1;38;5;159m"   : "";  // ice highlight
    const char* C_IN   = use_color ? "\x1b[38;5;75m"      : "";  // sky blue
    const char* C_OUT  = use_color ? "\x1b[1;38;5;85m"    : "";  // mint aqua
    const char* C_SPK  = use_color ? "\x1b[38;5;43m"      : "";  // teal spark
    const char* C_SPEC = use_color ? "\x1b[1;38;5;177m"   : "";  // orchid
    const char* C_KV   = use_color ? (gpu_kv_pct >= 85.0 ? "\x1b[38;5;203m" : (gpu_kv_pct >= 60.0 ? "\x1b[38;5;221m" : "\x1b[38;5;81m")) : "";
    const char* C_HIT  = use_color ? (hit_pct >= 50.0 ? "\x1b[1;38;5;85m" : "\x1b[38;5;221m") : "";
    const char* C_L2   = use_color ? "\x1b[38;5;111m"     : "";

    std::string line;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "%s%s%s %s\xE2\x89\x8B laminar%s %s[%s]%s %s\xC2\xB7%s "
                  "%s%s%s\xE2\x86\x93 %s%s%s\xE2\x86\x91 t/s %s%s%s %s\xC2\xB7%s "
                  "%2dd\xC2\xB7%dp\xC2\xB7%dw",
                  C_DIM, ts, C_RST,
                  C_CYN, C_RST,
                  C_BADG, mode_tag, C_RST,
                  C_DIM, C_RST,
                  C_IN, fmt_rate(prompt_tps).c_str(), C_RST,
                  C_OUT, fmt_rate(gen_tps).c_str(), C_RST,
                  C_SPK, sparkline(log_gen_hist_, log_gen_hist_n_).c_str(), C_RST,
                  C_DIM, C_RST,
                  dec_n, pf_n, wait_n);
    line += buf;

    if (d_spec_steps > 0) {
        const double mean_acc = static_cast<double>(d_spec_acc) / static_cast<double>(d_spec_steps);
        std::snprintf(buf, sizeof(buf),
                      " %s\xC2\xB7%s %s\xE2\x9A\xA1%.2fx%s %5.2fms",
                      C_DIM, C_RST, C_SPEC, mean_acc, C_RST, step_ms);
        line += buf;
    } else {
        std::snprintf(buf, sizeof(buf),
                      " %s\xC2\xB7%s %s\xE2\x9A\xA1  --    --  %s",
                      C_DIM, C_RST, C_DIM, C_RST);
        line += buf;
    }

    std::snprintf(buf, sizeof(buf),
                  " %s\xC2\xB7%s kv %s%s%s %4.1f%% %s%5.1f%%hit%s",
                  C_DIM, C_RST,
                  C_KV, mini_bar(gpu_kv_pct).c_str(), C_RST,
                  gpu_kv_pct,
                  C_HIT, hit_pct, C_RST);
    line += buf;

    if (kvs.cpu_cache.enabled && kvs.cpu_cache.total_host_slots > 0) {
        const double cpu_pct = 100.0 * static_cast<double>(kvs.cpu_cache.used_host_slots) /
                               static_cast<double>(kvs.cpu_cache.total_host_slots);
        const int64_t offloaded = kvs.cpu_cache.write_through_tokens + kvs.cpu_cache.write_back_demoted_tokens;
        std::snprintf(buf, sizeof(buf),
                      " %s\xC2\xB7%s l2 %s%4.1f%%%s %s\xE2\x86\x93/%s\xE2\x86\x91",
                      C_DIM, C_RST, C_L2, cpu_pct, C_RST,
                      fmt_count(offloaded).c_str(),
                      fmt_count(kvs.cpu_cache.load_back_tokens).c_str());
        line += buf;
    }

    if (kvs.state_cache.enabled) {
        std::snprintf(buf, sizeof(buf),
                      " %s\xC2\xB7%s st %d+%d/%d (%lld\xE2\x9C\x93)",
                      C_DIM, C_RST,
                      kvs.state_cache.gpu_cached_checkpoints,
                      kvs.state_cache.cpu_cached_checkpoints,
                      kvs.state_cache.gpu_total_slots,
                      static_cast<long long>(kvs.state_cache.gpu_checkpoint_hits + kvs.state_cache.cpu_checkpoint_hits));
        line += buf;
    }

    line += '\n';
    std::fputs(line.c_str(), stderr);
    std::fflush(stderr);
}

void LaminarScheduler::worker_loop() {
    while (!stop_.load()) {
        bool did_work = false;
        try {
            did_work = step_once();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[laminar] Scheduler exception: %s\n", e.what());
            {
                std::lock_guard<std::mutex> lk(mu_);
                std::vector<std::string> rids;
                for (const auto& [k, _] : active_) rids.push_back(k);
                for (const auto& rid : rids) finalize_request_locked(rid, FinishReason::Aborted);
            }
            flush_deferred_finals();
        }
        if ((++stats_check_tick_ & 63u) == 0u || !did_work) maybe_log_stats();
        if (!did_work) {
            // Hybrid short spin (~200us) avoids kernel futex wake latency on interactive/back-to-back TTFT
            // while sleeping cleanly at 0% CPU when truly idle.
            const uint64_t seq0 = work_seq_.load(std::memory_order_acquire);
            const auto spin_deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
            bool woke = false;
            while (!stop_.load(std::memory_order_relaxed)) {
                if (work_seq_.load(std::memory_order_acquire) != seq0) { woke = true; break; }
                for (int k = 0; k < 32; ++k) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
                if (std::chrono::steady_clock::now() >= spin_deadline) break;
            }
            if (!woke && !stop_.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lk(mu_);
                const auto idle_start = std::chrono::steady_clock::now();
                worker_sleeping_.store(true, std::memory_order_seq_cst);
                cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return stop_.load() || work_seq_.load(std::memory_order_seq_cst) != seq0 ||
                           intake_pending_.load(std::memory_order_acquire) > 0 ||
                           !waiting_.empty() || !prefilling_.empty() || !decoding_.empty();
                });
                worker_sleeping_.store(false, std::memory_order_relaxed);
                scheduler_idle_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - idle_start).count();
            }
        }
    }
}

LaminarScheduler::LoadsSnapshot LaminarScheduler::snapshot_loads() const {
    const KVSlotCounts kv = kv_.fast_slot_counts();
    return {atomic_waiting_.load(std::memory_order_relaxed),
            atomic_prefilling_.load(std::memory_order_relaxed),
            atomic_decoding_.load(std::memory_order_relaxed),
            kv.free_slots,
            kv.active_slots,
            kv.total_slots};
}

Json LaminarScheduler::snapshot_metrics() const {
    std::lock_guard<std::mutex> lk(mu_);
    KVCacheStats kvs = kv_.stats();
    double uptime = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at_).count();

    Json kvj = Json::object();
    kvj["total_slots"] = kvs.total_slots;
    kvj["free_slots"] = kvs.free_slots;
    kvj["active_slots"] = kvs.active_slots;
    kvj["cached_evictable_slots"] = kvs.cached_evictable_slots;
    kvj["swa_reclaimed_slots"] = kvs.swa_reclaimed_slots;
    kvj["swa_ring_decoupled"] = kvs.swa_ring_decoupled;
    kvj["swa_ring_stride"] = kvs.swa_ring_stride;
    kvj["prefix_hit_rate"] = kvs.prefix_hit_rate;

    Json cpuj = Json::object();
    cpuj["enabled"] = kvs.cpu_cache.enabled;
    cpuj["write_policy"] = kvs.cpu_cache.write_policy;
    cpuj["write_through_threshold"] = kvs.cpu_cache.write_through_threshold;
    cpuj["capacity_bytes"] = static_cast<int64_t>(kvs.cpu_cache.capacity_bytes);
    cpuj["used_bytes"] = static_cast<int64_t>(kvs.cpu_cache.used_bytes);
    cpuj["total_host_slots"] = kvs.cpu_cache.total_host_slots;
    cpuj["used_host_slots"] = kvs.cpu_cache.used_host_slots;
    cpuj["free_host_slots"] = kvs.cpu_cache.free_host_slots;
    cpuj["ongoing_write_throughs"] = kvs.cpu_cache.ongoing_write_throughs;
    cpuj["ongoing_load_backs"] = kvs.cpu_cache.ongoing_load_backs;
    cpuj["host_duplicate_nodes"] = kvs.cpu_cache.host_duplicate_nodes;
    cpuj["write_through_tokens"] = kvs.cpu_cache.write_through_tokens;
    cpuj["write_back_demoted_tokens"] = kvs.cpu_cache.write_back_demoted_tokens;
    cpuj["load_back_tokens"] = kvs.cpu_cache.load_back_tokens;
    cpuj["host_evicted_tokens"] = kvs.cpu_cache.host_evicted_tokens;
    cpuj["duplicate_reclaimed_tokens"] = kvs.cpu_cache.duplicate_reclaimed_tokens;
    kvj["cpu_cache"] = std::move(cpuj);

    Json stj = Json::object();
    stj["enabled"] = kvs.state_cache.enabled;
    stj["gpu_total_slots"] = kvs.state_cache.gpu_total_slots;
    stj["gpu_free_slots"] = kvs.state_cache.gpu_free_slots;
    stj["gpu_active_slots"] = kvs.state_cache.gpu_active_slots;
    stj["gpu_cached_checkpoints"] = kvs.state_cache.gpu_cached_checkpoints;
    stj["cpu_cached_checkpoints"] = kvs.state_cache.cpu_cached_checkpoints;
    stj["ongoing_d2h_offloads"] = kvs.state_cache.ongoing_d2h_offloads;
    stj["gpu_checkpoint_hits"] = kvs.state_cache.gpu_checkpoint_hits;
    stj["cpu_checkpoint_hits"] = kvs.state_cache.cpu_checkpoint_hits;
    stj["checkpoint_commits"] = kvs.state_cache.checkpoint_commits;
    stj["evictions"] = kvs.state_cache.evictions;
    kvj["state_cache"] = std::move(stj);
    Json j = Json::object();
    j["requests_total"] = requests_total_;
    j["requests_completed"] = requests_completed_;
    j["requests_aborted"] = requests_aborted_;
    j["requests_rejected_503"] = requests_rejected_503_;
    j["requests_timed_out"] = requests_timed_out_;
    j["prompt_tokens_total"] = prompt_tokens_total_;
    j["cached_prompt_tokens_total"] = cached_prompt_tokens_total_;
    j["completion_tokens_total"] = completion_tokens_total_;
    j["spec_steps_total"] = spec_steps_total_;
    j["spec_accepted_tokens_total"] = spec_accepted_tokens_total_;
    j["aql_burst_steps_total"] = aql_burst_steps_total_;
    j["prefill_chunks_total"] = prefill_chunks_total_;
    j["preemptions_total"] = preemptions_total_;
    j["piggyback_steps_total"] = piggyback_steps_total_;
    j["piggyback_prefill_tokens_total"] = piggyback_prefill_tokens_total_;
    j["last_decode_step_ms"] = last_decode_step_ms_;
    j["last_prefill_chunk_ms"] = last_prefill_chunk_ms_;
    j["dual_queue_mode"] = dual_queue_mode_name(dq_ctrl_.mode);
    j["dual_queue_switches"] = dq_ctrl_.mode_switches;
    j["dual_queue_reprobes"] = dq_ctrl_.reprobe_count;
    j["fullchip_solo_ms"] = dq_ctrl_.fullchip_solo_ms;
    j["spatial_solo_ms"] = dq_ctrl_.spatial_solo_ms;
    j["fullchip_batch_ms"] = dq_ctrl_.fullchip_batch_ms;
    j["spatial_batch_ms"] = dq_ctrl_.spatial_batch_ms;
    j["dual_queue_xgmi_contended"] = dq_ctrl_.xgmi_contended;
    j["prefill_ms_per_layer_ema"] = dq_ctrl_.prefill_ms_per_layer_ema;
    j["queue_waiting"] = waiting_.size();
    j["queue_prefilling"] = prefilling_.size();
    j["queue_decoding"] = decoding_.size();
    j["avg_accept_len"] = spec_steps_total_ > 0
                              ? static_cast<double>(spec_accepted_tokens_total_) / static_cast<double>(spec_steps_total_)
                              : 0.0;
    j["uptime_s"] = uptime;
    j["ttft_ms_hist"] = ttft_hist_.snapshot(true);
    j["itl_ms_hist"] = itl_hist_.snapshot(true);
    j["e2e_ms_hist"] = e2e_hist_.snapshot(true);

    Json s = Json::object();
    const auto running = prefilling_.size() + decoding_.size();
    const double usage = std::clamp(static_cast<double>(kvs.active_slots) / std::max(1, kvs.total_slots), 0.0, 1.0);
    const int64_t tick = generation_tick(std::chrono::steady_clock::now());
    int64_t recent_tokens = 0, decode_lengths = 0;
    for (const auto& bin : generation_window_) {
        if (bin.tick >= 0 && tick - bin.tick < static_cast<int64_t>(generation_window_.size())) recent_tokens += bin.tokens;
    }
    for (const auto& id : decoding_) decode_lengths += active_.at(id).req->total_len();
    s["num_running_reqs"] = running;
    s["num_queue_reqs"] = waiting_.size();
    s["num_grammar_queue_reqs"] = 0;
    s["gen_throughput"] = static_cast<double>(recent_tokens); // Tokens in the last one-second window.
    s["cache_hit_rate"] = kvs.prefix_hit_rate;
    s["decode_sum_seq_lens"] = decode_lengths;
    s["token_usage"] = usage;
    s["num_used_tokens"] = kvs.total_slots - kvs.free_slots;
    s["kv_available_tokens"] = kvs.free_slots;
    s["kv_evictable_tokens"] = kvs.cached_evictable_slots;
    s["kv_used_tokens"] = kvs.active_slots;
    s["spec_accept_length"] = j.at("avg_accept_len");
    s["spec_accept_rate"] = spec_steps_total_ == 0 ? 0.0 : std::clamp(
        static_cast<double>(spec_accepted_tokens_total_ - spec_steps_total_) /
            std::max<int64_t>(1, spec_draft_tokens_proposed_), 0.0, 1.0);
    s["spec_num_steps"] = std::max(0, spec_width_ - 1);
    s["spec_num_draft_tokens"] = spec_width_;
    s["utilization"] = std::min(1.0, std::max(static_cast<double>(running) / std::max(1, cfg_.max_num_seqs), usage / .9));
    s["is_cuda_graph"] = graph_enabled_ ? 1 : 0;
    s["num_retracted_reqs"] = 0;
    s["num_paused_reqs"] = 0;
    s["max_total_num_tokens"] = kvs.total_slots;
    s["page_size"] = kv_.spec().page_size;
    s["num_pages"] = kvs.total_slots / std::max(1, kv_.spec().page_size);
    s["context_len"] = cfg_.max_seq_len;
    if (kvs.cpu_cache.enabled) {
        s["hicache_host_used_tokens"] = kvs.cpu_cache.used_host_slots;
        s["hicache_host_total_tokens"] = kvs.cpu_cache.total_host_slots;
        s["hicache_host_used_bytes"] = kvs.cpu_cache.used_bytes;
        s["hicache_host_total_bytes"] = kvs.cpu_cache.capacity_bytes;
    }

    for (size_t i = 0; i < stream_metrics_.size(); ++i) {
        const auto& group = stream_metrics_[i];
        const char* label = i == 0 ? "false" : "true";
        s["num_requests_total"][label] = group.completed;
        s["prompt_tokens_total"][label] = group.prompt_tokens;
        s["generation_tokens_total"][label] = group.generation_tokens;
        s["time_to_first_token_seconds"][label] = group.ttft.snapshot();
        s["request_time_per_output_token_seconds"][label] = group.tpot.snapshot();
        s["e2e_request_latency_seconds"][label] = group.e2e.snapshot();
    }
    s["num_aborted_requests_total"] = requests_aborted_;
    s["num_so_requests_total"] = structured_requests_completed_;
    s["spec_verify_calls_total"] = spec_steps_total_;
    s["cached_tokens_total"]["device"] = finished_device_hits_;
    s["cached_tokens_total"]["host"] = finished_host_hits_;
    s["realtime_tokens_total"]["prefill_compute"] = prefill_computed_tokens_;
    s["realtime_tokens_total"]["prefill_cache"] = cached_prompt_tokens_total_;
    s["realtime_tokens_total"]["decode"] = completion_tokens_total_;
    s["prefill_effective_tokens_total"]["input"] = prefill_computed_tokens_;
    s["prefill_effective_tokens_total"]["device_hit"] = admitted_device_hits_;
    s["prefill_effective_tokens_total"]["host_hit"] = admitted_host_hits_;
    s["prefill_effective_tokens_total"]["storage_hit"] = 0;
    s["scheduler_iterations_total"] = scheduler_iterations_;
    s["scheduler_idle_seconds_total"] = scheduler_idle_seconds_;
    s["num_retracted_requests_total"] = 0;
    s["forward_execution_seconds_total"]["extend"] = forward_extend_seconds_;
    s["forward_execution_seconds_total"]["decode"] = forward_decode_seconds_;
    s["inter_token_latency_seconds"] = sgl_itl_.snapshot();
    s["queue_time_seconds"] = sgl_queue_.snapshot();
    s["prompt_tokens_histogram"] = sgl_prompt_.snapshot();
    s["uncached_prompt_tokens_histogram"] = sgl_uncached_prompt_.snapshot();
    s["generation_tokens_histogram"] = sgl_generation_.snapshot();
    j["sglang"] = std::move(s);
    j["kv_cache"] = std::move(kvj);
    return j;
}
}  // namespace laminar
