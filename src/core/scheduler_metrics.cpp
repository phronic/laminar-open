// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

namespace laminar {
namespace {

constexpr std::initializer_list<double> kInterTokenSeconds{
    .002, .004, .006, .008, .01, .015, .02, .025, .03, .035, .04, .06, .08, .1, .2, .4, .6, .8, 1, 2, 4, 6, 8};

int64_t generation_tick_ms100(std::chrono::steady_clock::time_point now) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() / 100;
}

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
    counts.emplace_back(count);  // +Inf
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
    const int64_t tick = generation_tick_ms100(std::chrono::steady_clock::now());
    int64_t recent_tokens = 0, decode_lengths = 0;
    for (const auto& bin : generation_window_) {
        if (bin.tick >= 0 && tick - bin.tick < static_cast<int64_t>(generation_window_.size())) recent_tokens += bin.tokens;
    }
    for (const auto& id : decoding_) decode_lengths += active_.at(id).req->total_len();
    s["num_running_reqs"] = running;
    s["num_queue_reqs"] = waiting_.size();
    s["num_grammar_queue_reqs"] = 0;
    s["gen_throughput"] = static_cast<double>(recent_tokens);  // Tokens in the last one-second window.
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
