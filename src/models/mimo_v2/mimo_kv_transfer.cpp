// SPDX-License-Identifier: Apache-2.0
#include "mimo_kv_transfer.hpp"
#include "laminar/runtime/gpu_runtime.hpp"
#include "laminar/runtime/hsa_sdma.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace laminar::mimo {
namespace {

constexpr int NUM_LAYERS = 48;
constexpr int HEAD_DIM = 192;
constexpr int V_HEAD_DIM = 128;
constexpr int NKV_FULL_DP4 = 4;

struct SlotRun {
    int32_t g_slot;
    int32_t h_slot;
    int len;
};

std::vector<SlotRun> coalesce_slot_runs(
    const int32_t* gpu_slots, const int32_t* host_slots, int count, int chunk_slots) {
    std::vector<SlotRun> runs;
    runs.reserve(static_cast<size_t>(std::min(count, 4096)));
    for (int i = 0; i < count; ) {
        int j = i + 1;
        const int ch0 = host_slots[i] / chunk_slots;
        while (j < count &&
               gpu_slots[j] == gpu_slots[j - 1] + 1 &&
               host_slots[j] == host_slots[j - 1] + 1 &&
               (host_slots[j] / chunk_slots) == ch0) {
            ++j;
        }
        runs.push_back(SlotRun{gpu_slots[i], host_slots[i], j - i});
        i = j;
    }
    return runs;
}

/// Zero-CU Multi-GPU HSA SDMA L2 KV Transfer Backend for MiMo-V2.6-Flash:
/// - 100% HSA SDMA (`hsa_amd_memory_async_copy`): 0 GPU compute shaders / 0 blit kernels!
/// - Lazy chunk-locked host slabs (`mmap` + `hsa_amd_memory_lock` per ~128 MiB chunk) ->
///   instant <1 ms startup with 0 MiB pre-committed RSS even on 500+ GiB RAM caches!
/// - Supports BF16 & FP8 E4M3FNUZ KV, TP4 & TP8 (with deduplicated Full-Attn host heads on TP8),
///   DFlash 5-layer KV, and decoupled SWA-128 circular ring mode.
/// - Background DMA worker thread prioritizes H2D load-backs ahead of background D2H backups
///   and supports zero-stall per-layer `wait_layer_h2d_on_compute` synchronization.
class MiMoKVTransferBackend final : public KVTransferBackend {
public:
    static constexpr int RING_SLOTS = 3;

    MiMoKVTransferBackend(const MiMoKvRankSlabs ranks[],
                          const hipStream_t compute_streams[],
                          const std::vector<int>& hybrid_pattern,
                          const int full_layer_map[48],
                          const int swa_layer_map[48],
                          bool has_dflash,
                          bool kv_fp8,
                          bool swa_ring_decoupled,
                          int tp_size,
                          int nkv_swa_tp,
                          int nkv_df_tp)
        : tp_size_(tp_size),
          full_rep_(std::max(1, tp_size / NKV_FULL_DP4)),
          hybrid_pattern_(hybrid_pattern),
          has_dflash_(has_dflash),
          kv_fp8_(kv_fp8),
          swa_ring_decoupled_(swa_ring_decoupled),
          df_slot_bytes_(static_cast<size_t>(nkv_df_tp) * 128 * sizeof(uint16_t)) {
        const size_t elem_b = kv_fp8_ ? 1ULL : 2ULL;
        full_k_slot_bytes_ = HEAD_DIM * elem_b;
        full_v_slot_bytes_ = V_HEAD_DIM * elem_b;
        swa_k_slot_bytes_ = static_cast<size_t>(nkv_swa_tp) * HEAD_DIM * elem_b;
        swa_v_slot_bytes_ = static_cast<size_t>(nkv_swa_tp) * V_HEAD_DIM * elem_b;
        std::memcpy(full_layer_map_, full_layer_map, sizeof(full_layer_map_));
        std::memcpy(swa_layer_map_, swa_layer_map, sizeof(swa_layer_map_));

        const void* probe[rt::HsaSdmaContext::kMaxGpus]{};
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r] = ranks[r];
            compute_streams_[r] = compute_streams[r];
            probe[r] = ranks[r].k_full[0];
        }
        (void)hsa_.init(tp_size_, probe);
        if (hsa_.valid) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hsa_signal_create(0, 0, nullptr, &sdma_sigs_[r]);
            }
            for (int c = 0; c < RING_SLOTS; ++c) {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    (void)hsa_signal_create(0, 0, nullptr, &layer_sigs_[c][l]);
                }
            }
        }
        worker_ = std::thread(&MiMoKVTransferBackend::worker_loop, this);
    }

    ~MiMoKVTransferBackend() override {
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            stop_ = true;
        }
        job_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        destroy_host_pool();
        if (hsa_.valid) {
            for (int r = 0; r < tp_size_; ++r) {
                if (sdma_sigs_[r].handle) (void)hsa_signal_destroy(sdma_sigs_[r]);
            }
            for (int c = 0; c < RING_SLOTS; ++c) {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (layer_sigs_[c][l].handle) (void)hsa_signal_destroy(layer_sigs_[c][l]);
                }
            }
        }
    }

    void* alloc_pinned(size_t bytes) override {
        if (bytes == 0) return nullptr;
        void* ptr = nullptr;
        (void)hipSetDevice(0);
        if (hipHostMalloc(&ptr, bytes, hipHostMallocDefault) == hipSuccess && ptr) return ptr;
        return KVTransferBackend::alloc_pinned(bytes);
    }

    void free_pinned(void* ptr) override {
        if (!ptr) return;
        if (hipHostFree(ptr) != hipSuccess) KVTransferBackend::free_pinned(ptr);
    }

    bool init_host_pool(int total_host_slots, size_t bytes_per_slot) override {
        destroy_host_pool();
        if (total_host_slots <= 0 || !hsa_.valid) return false;
        host_cap_slots_ = total_host_slots;

        // Compute exact per-slot byte layout matching `cache_spec()`:
        // - 4 unique full-attention KV heads (TP8 shares heads 2h and 2h+1 on host)
        // - Optional 39 SWA layers per rank when not decoupled into SWA ring pool
        // - Optional 5 DFlash KV layers per rank
        const int n_full_heads = std::min(tp_size_, NKV_FULL_DP4);
        size_t slot_total = static_cast<size_t>(n_full_heads) * 9 * (full_k_slot_bytes_ + full_v_slot_bytes_);
        if (!swa_ring_decoupled_) {
            slot_total += static_cast<size_t>(tp_size_) * 39 * (swa_k_slot_bytes_ + swa_v_slot_bytes_);
        }
        if (has_dflash_) {
            slot_total += static_cast<size_t>(tp_size_) * 5 * 2 * df_slot_bytes_;
        }
        if (slot_total == 0) slot_total = std::max<size_t>(bytes_per_slot, 64);

        // Target ~128 MiB per lazy mmap + hsa_amd_memory_lock chunk (aligned to 64 slots)
        constexpr size_t kTargetChunkBytes = 128ULL * 1024ULL * 1024ULL;
        int raw_chunk_slots = static_cast<int>(std::max<size_t>(64ULL, kTargetChunkBytes / slot_total));
        raw_chunk_slots = std::min(host_cap_slots_, ((raw_chunk_slots + 63) / 64) * 64);
        chunk_slots_ = std::max(64, raw_chunk_slots);
        num_chunks_ = (host_cap_slots_ + chunk_slots_ - 1) / chunk_slots_;

        // Precompute slab offsets within a chunk of `chunk_slots_` slots
        size_t off = 0;
        const size_t cs = static_cast<size_t>(chunk_slots_);
        for (int h = 0; h < n_full_heads; ++h) {
            for (int l = 0; l < 9; ++l) {
                off_k_full_[h][l] = off; off += cs * full_k_slot_bytes_;
                off_v_full_[h][l] = off; off += cs * full_v_slot_bytes_;
            }
        }
        if (!swa_ring_decoupled_) {
            for (int r = 0; r < tp_size_; ++r) {
                for (int l = 0; l < 39; ++l) {
                    off_k_swa_[r][l] = off; off += cs * swa_k_slot_bytes_;
                    off_v_swa_[r][l] = off; off += cs * swa_v_slot_bytes_;
                }
            }
        }
        if (has_dflash_) {
            for (int r = 0; r < tp_size_; ++r) {
                for (int l = 0; l < 5; ++l) {
                    off_df_k_[r][l] = off; off += cs * df_slot_bytes_;
                    off_df_v_[r][l] = off; off += cs * df_slot_bytes_;
                }
            }
        }
        chunk_bytes_ = (off + 4095ULL) & ~4095ULL;
        chunks_.assign(static_cast<size_t>(num_chunks_), HostChunk{});

        std::fprintf(stderr,
                     "[laminar] MiMo-V2 RAM L2 KV cache: %d tokens (%.1f GiB capacity, lazy 0-CU HSA SDMA in %d x %.1f MiB chunks, %zu B/tok)\n",
                     host_cap_slots_,
                     static_cast<double>(static_cast<uint64_t>(num_chunks_) * chunk_bytes_) / (1024.0 * 1024.0 * 1024.0),
                     num_chunks_,
                     static_cast<double>(chunk_bytes_) / (1024.0 * 1024.0),
                     slot_total);
        return true;
    }

    void destroy_host_pool() override {
        drain_all_jobs();
        std::lock_guard<std::mutex> lk(chunk_mu_);
        for (auto& ch : chunks_) {
            if (ch.host_ptr) {
                hsa_.unlock_host(ch.host_ptr);
                ::munmap(ch.host_ptr, ch.bytes);
                ch.host_ptr = nullptr;
                ch.dev_ptr = nullptr;
            }
        }
        chunks_.clear();
        host_cap_slots_ = 0;
        num_chunks_ = 0;
    }

    uint64_t submit_d2h_async(const int32_t* gpu_slots, const int32_t* host_slots, int count) override {
        if (chunks_.empty() || !gpu_slots || !host_slots || count <= 0) return 0;
        auto job = std::make_shared<XferJob>();
        job->is_h2d = false;
        job->ack_id = next_ack_.fetch_add(1, std::memory_order_relaxed) + 1;
        job->gpu_slots.assign(gpu_slots, gpu_slots + count);
        job->host_slots.assign(host_slots, host_slots + count);
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            d2h_jobs_.emplace(job->ack_id, job);
            queue_.push_back(job);
        }
        job_cv_.notify_one();
        return job->ack_id;
    }

    bool poll_d2h_done(uint64_t ack_id) override {
        std::lock_guard<std::mutex> lk(job_mu_);
        auto it = d2h_jobs_.find(ack_id);
        if (it == d2h_jobs_.end()) return true;
        if (!it->second->done.load(std::memory_order_acquire)) return false;
        d2h_jobs_.erase(it);
        return true;
    }

    void sync_d2h(uint64_t ack_id) override {
        std::shared_ptr<XferJob> job;
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            auto it = d2h_jobs_.find(ack_id);
            if (it == d2h_jobs_.end()) return;
            job = it->second;
        }
        wait_job(job);
        std::lock_guard<std::mutex> lk(job_mu_);
        d2h_jobs_.erase(ack_id);
    }

    LayerTransferHandle submit_h2d_layerwise_async(
        const int32_t* host_slots, const int32_t* gpu_slots, int count) override {
        LayerTransferHandle handle;
        if (chunks_.empty() || !host_slots || !gpu_slots || count <= 0) return handle;
        std::shared_ptr<XferJob> prev_slot_job;
        int cid = 0;
        uint64_t fid = 0;
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            cid = (producer_slot_ + 1) % RING_SLOTS;
            prev_slot_job = slot_jobs_[cid];
            producer_slot_ = cid;
        }
        if (prev_slot_job) wait_job(prev_slot_job);

        auto job = std::make_shared<XferJob>();
        job->is_h2d = true;
        job->cid = cid;
        fid = next_ack_.fetch_add(1, std::memory_order_relaxed) + 1;
        job->ack_id = fid;
        job->host_slots.assign(host_slots, host_slots + count);
        job->gpu_slots.assign(gpu_slots, gpu_slots + count);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            hsa_signal_store_screlease(layer_sigs_[cid][l], 1);
        }
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            slot_fence_[cid] = fid;
            slot_jobs_[cid] = job;
            h2d_jobs_.emplace(fid, job);
            queue_.push_front(job);  // Prioritize H2D ahead of background D2H backups
        }
        job_cv_.notify_one();
        handle.consumer_id = cid;
        handle.fence_id = fid;
        return handle;
    }

    void wait_layer_h2d_on_compute(const LayerTransferHandle& handle, int layer_id) override {
        if (handle.consumer_id < 0 || handle.consumer_id >= RING_SLOTS ||
            layer_id < 0 || layer_id >= NUM_LAYERS) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            if (slot_fence_[handle.consumer_id] != handle.fence_id) return;
        }
        rt::HsaSdmaContext::wait_signal(layer_sigs_[handle.consumer_id][layer_id]);
    }

    void wait_layer_h2d_on_rank(const LayerTransferHandle& handle, int layer_id, int /*rank*/) override {
        wait_layer_h2d_on_compute(handle, layer_id);
    }

    bool poll_h2d_done(const LayerTransferHandle& handle) override {
        if (handle.fence_id == 0) return true;
        std::lock_guard<std::mutex> lk(job_mu_);
        auto it = h2d_jobs_.find(handle.fence_id);
        if (it == h2d_jobs_.end()) return true;
        if (!it->second->done.load(std::memory_order_acquire)) return false;
        h2d_jobs_.erase(it);
        return true;
    }

    void sync_h2d(const LayerTransferHandle& handle) override {
        if (handle.fence_id == 0) return;
        std::shared_ptr<XferJob> job;
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            auto it = h2d_jobs_.find(handle.fence_id);
            if (it == h2d_jobs_.end()) return;
            job = it->second;
        }
        wait_job(job);
        std::lock_guard<std::mutex> lk(job_mu_);
        h2d_jobs_.erase(handle.fence_id);
    }

private:
    struct HostChunk {
        uint8_t* host_ptr = nullptr;
        uint8_t* dev_ptr = nullptr;
        size_t bytes = 0;
    };

    struct XferJob {
        bool is_h2d = false;
        int cid = -1;
        uint64_t ack_id = 0;
        std::vector<int32_t> gpu_slots;
        std::vector<int32_t> host_slots;
        std::atomic<bool> done{false};
    };

    HostChunk* ensure_chunk_locked(int cid) {
        if (cid < 0 || cid >= num_chunks_) return nullptr;
        auto& ch = chunks_[static_cast<size_t>(cid)];
        if (ch.dev_ptr) return &ch;
        void* p = ::mmap(nullptr, chunk_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        void* dp = hsa_.lock_host(p, chunk_bytes_);
        if (!dp) {
            ::munmap(p, chunk_bytes_);
            return nullptr;
        }
        ch.host_ptr = static_cast<uint8_t*>(p);
        ch.dev_ptr = static_cast<uint8_t*>(dp);
        ch.bytes = chunk_bytes_;
        return &ch;
    }

    void wait_job(const std::shared_ptr<XferJob>& job) {
        if (!job || job->done.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, [&]() { return job->done.load(std::memory_order_acquire); });
    }

    void drain_all_jobs() {
        std::vector<std::shared_ptr<XferJob>> pending;
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            for (auto& [_, j] : d2h_jobs_) pending.push_back(j);
            for (auto& [_, j] : h2d_jobs_) pending.push_back(j);
        }
        for (auto& j : pending) wait_job(j);
        std::lock_guard<std::mutex> lk(job_mu_);
        d2h_jobs_.clear();
        h2d_jobs_.clear();
        for (int c = 0; c < RING_SLOTS; ++c) slot_jobs_[c].reset();
    }

    void sync_compute_streams() {
        for (int r = 0; r < tp_size_; ++r) {
            rt::HsaSdmaContext::sync_stream_if_busy(r, compute_streams_[r]);
        }
    }

    void exec_d2h(const XferJob& job) {
        sync_compute_streams();
        auto runs = coalesce_slot_runs(job.gpu_slots.data(), job.host_slots.data(),
                                       static_cast<int>(job.gpu_slots.size()), chunk_slots_);
        std::lock_guard<std::mutex> clk(chunk_mu_);
        // Submit all ranks concurrently per slab group via HSA SDMA
        const int n_full_heads = std::min(tp_size_, NKV_FULL_DP4);
        for (int l = 0; l < 9; ++l) {
            for (int h = 0; h < n_full_heads; ++h) {
                const int r = h * full_rep_;
                const size_t ops = runs.size() * 2;
                hsa_signal_store_screlease(sdma_sigs_[r], static_cast<hsa_signal_value_t>(ops));
                auto* gk = static_cast<uint8_t*>(ranks_[r].k_full[l]);
                auto* gv = static_cast<uint8_t*>(ranks_[r].v_full[l]);
                for (const auto& run : runs) {
                    HostChunk* ch = ensure_chunk_locked(run.h_slot / chunk_slots_);
                    if (!ch) { hsa_signal_subtract_screlease(sdma_sigs_[r], 2); continue; }
                    const size_t h_rel = static_cast<size_t>(run.h_slot % chunk_slots_);
                    (void)hsa_amd_memory_async_copy(
                        ch->dev_ptr + off_k_full_[h][l] + h_rel * full_k_slot_bytes_, hsa_.cpu_agent,
                        gk + static_cast<size_t>(run.g_slot) * full_k_slot_bytes_, hsa_.gpu_agents[r],
                        static_cast<size_t>(run.len) * full_k_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                    (void)hsa_amd_memory_async_copy(
                        ch->dev_ptr + off_v_full_[h][l] + h_rel * full_v_slot_bytes_, hsa_.cpu_agent,
                        gv + static_cast<size_t>(run.g_slot) * full_v_slot_bytes_, hsa_.gpu_agents[r],
                        static_cast<size_t>(run.len) * full_v_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                }
            }
            for (int h = 0; h < n_full_heads; ++h) {
                rt::HsaSdmaContext::wait_signal(sdma_sigs_[h * full_rep_]);
            }
        }
        if (!swa_ring_decoupled_) {
            for (int l = 0; l < 39; ++l) {
                for (int r = 0; r < tp_size_; ++r) {
                    const size_t ops = runs.size() * 2;
                    hsa_signal_store_screlease(sdma_sigs_[r], static_cast<hsa_signal_value_t>(ops));
                    auto* gk = static_cast<uint8_t*>(ranks_[r].k_swa[l]);
                    auto* gv = static_cast<uint8_t*>(ranks_[r].v_swa[l]);
                    for (const auto& run : runs) {
                        HostChunk* ch = ensure_chunk_locked(run.h_slot / chunk_slots_);
                        if (!ch) { hsa_signal_subtract_screlease(sdma_sigs_[r], 2); continue; }
                        const size_t h_rel = static_cast<size_t>(run.h_slot % chunk_slots_);
                        (void)hsa_amd_memory_async_copy(
                            ch->dev_ptr + off_k_swa_[r][l] + h_rel * swa_k_slot_bytes_, hsa_.cpu_agent,
                            gk + static_cast<size_t>(run.g_slot) * swa_k_slot_bytes_, hsa_.gpu_agents[r],
                            static_cast<size_t>(run.len) * swa_k_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                        (void)hsa_amd_memory_async_copy(
                            ch->dev_ptr + off_v_swa_[r][l] + h_rel * swa_v_slot_bytes_, hsa_.cpu_agent,
                            gv + static_cast<size_t>(run.g_slot) * swa_v_slot_bytes_, hsa_.gpu_agents[r],
                            static_cast<size_t>(run.len) * swa_v_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                    }
                }
                for (int r = 0; r < tp_size_; ++r) rt::HsaSdmaContext::wait_signal(sdma_sigs_[r]);
            }
        }
        if (has_dflash_) {
            for (int l = 0; l < 5; ++l) {
                for (int r = 0; r < tp_size_; ++r) {
                    const size_t ops = runs.size() * 2;
                    hsa_signal_store_screlease(sdma_sigs_[r], static_cast<hsa_signal_value_t>(ops));
                    auto* gk = reinterpret_cast<uint8_t*>(ranks_[r].df_k[l]);
                    auto* gv = reinterpret_cast<uint8_t*>(ranks_[r].df_v[l]);
                    for (const auto& run : runs) {
                        HostChunk* ch = ensure_chunk_locked(run.h_slot / chunk_slots_);
                        if (!ch) { hsa_signal_subtract_screlease(sdma_sigs_[r], 2); continue; }
                        const size_t h_rel = static_cast<size_t>(run.h_slot % chunk_slots_);
                        (void)hsa_amd_memory_async_copy(
                            ch->dev_ptr + off_df_k_[r][l] + h_rel * df_slot_bytes_, hsa_.cpu_agent,
                            gk + static_cast<size_t>(run.g_slot) * df_slot_bytes_, hsa_.gpu_agents[r],
                            static_cast<size_t>(run.len) * df_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                        (void)hsa_amd_memory_async_copy(
                            ch->dev_ptr + off_df_v_[r][l] + h_rel * df_slot_bytes_, hsa_.cpu_agent,
                            gv + static_cast<size_t>(run.g_slot) * df_slot_bytes_, hsa_.gpu_agents[r],
                            static_cast<size_t>(run.len) * df_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                    }
                }
                for (int r = 0; r < tp_size_; ++r) rt::HsaSdmaContext::wait_signal(sdma_sigs_[r]);
            }
        }
    }

    void exec_h2d(const XferJob& job) {
        sync_compute_streams();
        auto runs = coalesce_slot_runs(job.gpu_slots.data(), job.host_slots.data(),
                                       static_cast<int>(job.gpu_slots.size()), chunk_slots_);
        std::lock_guard<std::mutex> clk(chunk_mu_);
        // Stream layers 0..47 across all ranks in parallel, releasing `layer_sigs_[cid][lid]`
        // immediately after each layer completes!
        for (int lid = 0; lid < NUM_LAYERS; ++lid) {
            const bool is_swa = (lid < static_cast<int>(hybrid_pattern_.size()) && hybrid_pattern_[lid] == 1);
            if (is_swa) {
                if (!swa_ring_decoupled_) {
                    const int si = swa_layer_map_[lid];
                    for (int r = 0; r < tp_size_; ++r) {
                        hsa_signal_store_screlease(sdma_sigs_[r], static_cast<hsa_signal_value_t>(runs.size() * 2));
                        auto* gk = static_cast<uint8_t*>(ranks_[r].k_swa[si]);
                        auto* gv = static_cast<uint8_t*>(ranks_[r].v_swa[si]);
                        for (const auto& run : runs) {
                            HostChunk* ch = ensure_chunk_locked(run.h_slot / chunk_slots_);
                            if (!ch) { hsa_signal_subtract_screlease(sdma_sigs_[r], 2); continue; }
                            const size_t h_rel = static_cast<size_t>(run.h_slot % chunk_slots_);
                            (void)hsa_amd_memory_async_copy(
                                gk + static_cast<size_t>(run.g_slot) * swa_k_slot_bytes_, hsa_.gpu_agents[r],
                                ch->dev_ptr + off_k_swa_[r][si] + h_rel * swa_k_slot_bytes_, hsa_.cpu_agent,
                                static_cast<size_t>(run.len) * swa_k_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                            (void)hsa_amd_memory_async_copy(
                                gv + static_cast<size_t>(run.g_slot) * swa_v_slot_bytes_, hsa_.gpu_agents[r],
                                ch->dev_ptr + off_v_swa_[r][si] + h_rel * swa_v_slot_bytes_, hsa_.cpu_agent,
                                static_cast<size_t>(run.len) * swa_v_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                        }
                    }
                    for (int r = 0; r < tp_size_; ++r) rt::HsaSdmaContext::wait_signal(sdma_sigs_[r]);
                }
            } else {
                const int fi = full_layer_map_[lid];
                for (int r = 0; r < tp_size_; ++r) {
                    const int h = r / full_rep_;
                    hsa_signal_store_screlease(sdma_sigs_[r], static_cast<hsa_signal_value_t>(runs.size() * 2));
                    auto* gk = static_cast<uint8_t*>(ranks_[r].k_full[fi]);
                    auto* gv = static_cast<uint8_t*>(ranks_[r].v_full[fi]);
                    for (const auto& run : runs) {
                        HostChunk* ch = ensure_chunk_locked(run.h_slot / chunk_slots_);
                        if (!ch) { hsa_signal_subtract_screlease(sdma_sigs_[r], 2); continue; }
                        const size_t h_rel = static_cast<size_t>(run.h_slot % chunk_slots_);
                        (void)hsa_amd_memory_async_copy(
                            gk + static_cast<size_t>(run.g_slot) * full_k_slot_bytes_, hsa_.gpu_agents[r],
                            ch->dev_ptr + off_k_full_[h][fi] + h_rel * full_k_slot_bytes_, hsa_.cpu_agent,
                            static_cast<size_t>(run.len) * full_k_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                        (void)hsa_amd_memory_async_copy(
                            gv + static_cast<size_t>(run.g_slot) * full_v_slot_bytes_, hsa_.gpu_agents[r],
                            ch->dev_ptr + off_v_full_[h][fi] + h_rel * full_v_slot_bytes_, hsa_.cpu_agent,
                            static_cast<size_t>(run.len) * full_v_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                    }
                }
                for (int r = 0; r < tp_size_; ++r) rt::HsaSdmaContext::wait_signal(sdma_sigs_[r]);
            }
            if (job.cid >= 0 && job.cid < RING_SLOTS) {
                hsa_signal_store_screlease(layer_sigs_[job.cid][lid], 0);
            }
        }
        if (has_dflash_) {
            for (int l = 0; l < 5; ++l) {
                for (int r = 0; r < tp_size_; ++r) {
                    hsa_signal_store_screlease(sdma_sigs_[r], static_cast<hsa_signal_value_t>(runs.size() * 2));
                    auto* gk = reinterpret_cast<uint8_t*>(ranks_[r].df_k[l]);
                    auto* gv = reinterpret_cast<uint8_t*>(ranks_[r].df_v[l]);
                    for (const auto& run : runs) {
                        HostChunk* ch = ensure_chunk_locked(run.h_slot / chunk_slots_);
                        if (!ch) { hsa_signal_subtract_screlease(sdma_sigs_[r], 2); continue; }
                        const size_t h_rel = static_cast<size_t>(run.h_slot % chunk_slots_);
                        (void)hsa_amd_memory_async_copy(
                            gk + static_cast<size_t>(run.g_slot) * df_slot_bytes_, hsa_.gpu_agents[r],
                            ch->dev_ptr + off_df_k_[r][l] + h_rel * df_slot_bytes_, hsa_.cpu_agent,
                            static_cast<size_t>(run.len) * df_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                        (void)hsa_amd_memory_async_copy(
                            gv + static_cast<size_t>(run.g_slot) * df_slot_bytes_, hsa_.gpu_agents[r],
                            ch->dev_ptr + off_df_v_[r][l] + h_rel * df_slot_bytes_, hsa_.cpu_agent,
                            static_cast<size_t>(run.len) * df_slot_bytes_, 0, nullptr, sdma_sigs_[r]);
                    }
                }
                for (int r = 0; r < tp_size_; ++r) rt::HsaSdmaContext::wait_signal(sdma_sigs_[r]);
            }
        }
    }

    void worker_loop() {
        for (;;) {
            std::shared_ptr<XferJob> job;
            {
                std::unique_lock<std::mutex> lk(job_mu_);
                job_cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            if (job->is_h2d) {
                exec_h2d(*job);
            } else {
                exec_d2h(*job);
            }
            job->done.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(done_mu_);
            }
            done_cv_.notify_all();
        }
    }

    const int tp_size_;
    const int full_rep_;
    MiMoKvRankSlabs ranks_[rt::GpuRuntime::kMaxGpus]{};
    hipStream_t compute_streams_[rt::GpuRuntime::kMaxGpus]{};
    std::vector<int> hybrid_pattern_;
    int full_layer_map_[NUM_LAYERS]{};
    int swa_layer_map_[NUM_LAYERS]{};
    bool has_dflash_ = false;
    bool kv_fp8_ = true;
    bool swa_ring_decoupled_ = true;
    const size_t df_slot_bytes_;
    size_t full_k_slot_bytes_ = 0;
    size_t full_v_slot_bytes_ = 0;
    size_t swa_k_slot_bytes_ = 0;
    size_t swa_v_slot_bytes_ = 0;

    rt::HsaSdmaContext hsa_;
    hsa_signal_t sdma_sigs_[rt::GpuRuntime::kMaxGpus]{};
    hsa_signal_t layer_sigs_[RING_SLOTS][NUM_LAYERS]{};

    std::mutex chunk_mu_;
    std::vector<HostChunk> chunks_;
    int host_cap_slots_ = 0;
    int chunk_slots_ = 0;
    int num_chunks_ = 0;
    size_t chunk_bytes_ = 0;
    size_t off_k_full_[NKV_FULL_DP4][9]{};
    size_t off_v_full_[NKV_FULL_DP4][9]{};
    size_t off_k_swa_[rt::GpuRuntime::kMaxGpus][39]{};
    size_t off_v_swa_[rt::GpuRuntime::kMaxGpus][39]{};
    size_t off_df_k_[rt::GpuRuntime::kMaxGpus][5]{};
    size_t off_df_v_[rt::GpuRuntime::kMaxGpus][5]{};

    std::mutex job_mu_;
    std::condition_variable job_cv_;
    std::deque<std::shared_ptr<XferJob>> queue_;
    std::unordered_map<uint64_t, std::shared_ptr<XferJob>> d2h_jobs_;
    std::unordered_map<uint64_t, std::shared_ptr<XferJob>> h2d_jobs_;
    uint64_t slot_fence_[RING_SLOTS]{};
    std::shared_ptr<XferJob> slot_jobs_[RING_SLOTS];
    int producer_slot_ = -1;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    std::thread worker_;
    std::atomic<uint64_t> next_ack_{0};
};

/// Zero-CU HSA SDMA Decoupled SWA-128 Circular Ring State Transfer Backend for MiMo-V2.6-Flash:
/// - GPU D2D COW, GPU zeroing, and RAM D2H/H2D all run on pure 0-CU HSA SDMA (`hsa_amd_memory_async_copy`)!
/// - Zero compute shaders / zero HIP stream contention against full-chip AQL bursts!
class MiMoSwaRingStateBackend final : public StateTransferBackend {
public:
    MiMoSwaRingStateBackend(const MiMoSwaRankSlabs ranks[],
                            const hipStream_t compute_streams[],
                            int ring_stride,
                            bool kv_fp8,
                            int tp_size,
                            int nkv_swa_tp)
        : tp_size_(tp_size), ring_stride_(ring_stride) {
        const size_t eb = kv_fp8 ? 1ULL : 2ULL;
        k_slot_bytes_ = static_cast<size_t>(nkv_swa_tp) * HEAD_DIM * eb;
        v_slot_bytes_ = static_cast<size_t>(nkv_swa_tp) * V_HEAD_DIM * eb;
        k_ring_bytes_ = static_cast<size_t>(ring_stride_) * k_slot_bytes_;
        v_ring_bytes_ = static_cast<size_t>(ring_stride_) * v_slot_bytes_;
        const size_t max_ring = std::max(k_ring_bytes_, v_ring_bytes_);

        const void* probe[rt::HsaSdmaContext::kMaxGpus]{};
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r] = ranks[r];
            compute_streams_[r] = compute_streams[r];
            probe[r] = ranks[r].k_swa[0];
        }
        (void)hsa_.init(tp_size_, probe);
        if (hsa_.valid) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hsa_signal_create(0, 0, nullptr, &sdma_sigs_[r]);
                (void)hsa_signal_create(0, 0, nullptr, &d2d_sigs_[r]);
                (void)hipSetDevice(r);
                (void)hipMalloc(&d_zero_ring_[r], max_ring);
                if (d_zero_ring_[r]) (void)hipMemset(d_zero_ring_[r], 0, max_ring);
            }
            (void)hipSetDevice(0);
        }
        worker_ = std::thread(&MiMoSwaRingStateBackend::worker_loop, this);
    }

    ~MiMoSwaRingStateBackend() override {
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            stop_ = true;
        }
        job_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        if (hsa_.valid) {
            for (int r = 0; r < tp_size_; ++r) {
                if (sdma_sigs_[r].handle) (void)hsa_signal_destroy(sdma_sigs_[r]);
                if (d2d_sigs_[r].handle) (void)hsa_signal_destroy(d2d_sigs_[r]);
                if (d_zero_ring_[r]) {
                    (void)hipSetDevice(r);
                    (void)hipFree(d_zero_ring_[r]);
                    d_zero_ring_[r] = nullptr;
                }
            }
            (void)hipSetDevice(0);
        }
        std::lock_guard<std::mutex> lk(alloc_mu_);
        for (auto& [ptr, rec] : pinned_allocs_) {
            hsa_.unlock_host(ptr);
            ::munmap(ptr, rec.bytes);
        }
        pinned_allocs_.clear();
    }

    void* alloc_pinned(size_t bytes) override {
        if (bytes == 0) return nullptr;
        const size_t aligned = (bytes + 4095ULL) & ~4095ULL;
        void* hp = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (hp == MAP_FAILED) return nullptr;
        void* dp = hsa_.lock_host(hp, aligned);
        if (!dp) {
            ::munmap(hp, aligned);
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(alloc_mu_);
        pinned_allocs_.emplace(hp, PinnedRec{dp, aligned});
        return hp;
    }

    void free_pinned(void* ptr) override {
        if (!ptr) return;
        std::lock_guard<std::mutex> lk(alloc_mu_);
        auto it = pinned_allocs_.find(ptr);
        if (it == pinned_allocs_.end()) return;
        hsa_.unlock_host(ptr);
        ::munmap(ptr, it->second.bytes);
        pinned_allocs_.erase(it);
    }

    bool copy_state_d2d(int32_t src_slot, int32_t dst_slot) override {
        if (src_slot < 0 || dst_slot < 0 || src_slot == dst_slot) return true;
        const size_t src_k_off = (1ULL + static_cast<size_t>(src_slot) * ring_stride_) * k_slot_bytes_;
        const size_t dst_k_off = (1ULL + static_cast<size_t>(dst_slot) * ring_stride_) * k_slot_bytes_;
        const size_t src_v_off = (1ULL + static_cast<size_t>(src_slot) * ring_stride_) * v_slot_bytes_;
        const size_t dst_v_off = (1ULL + static_cast<size_t>(dst_slot) * ring_stride_) * v_slot_bytes_;
        if (hsa_.valid) {
            for (int r = 0; r < tp_size_; ++r) {
                rt::HsaSdmaContext::sync_stream_if_busy(r, compute_streams_[r]);
                hsa_signal_store_screlease(d2d_sigs_[r], 39 * 2);
                for (int l = 0; l < 39; ++l) {
                    (void)hsa_amd_memory_async_copy(
                        static_cast<uint8_t*>(ranks_[r].k_swa[l]) + dst_k_off, hsa_.gpu_agents[r],
                        static_cast<uint8_t*>(ranks_[r].k_swa[l]) + src_k_off, hsa_.gpu_agents[r],
                        k_ring_bytes_, 0, nullptr, d2d_sigs_[r]);
                    (void)hsa_amd_memory_async_copy(
                        static_cast<uint8_t*>(ranks_[r].v_swa[l]) + dst_v_off, hsa_.gpu_agents[r],
                        static_cast<uint8_t*>(ranks_[r].v_swa[l]) + src_v_off, hsa_.gpu_agents[r],
                        v_ring_bytes_, 0, nullptr, d2d_sigs_[r]);
                }
            }
            for (int r = 0; r < tp_size_; ++r) rt::HsaSdmaContext::wait_signal(d2d_sigs_[r]);
            return true;
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = compute_streams_[r];
            for (int l = 0; l < 39; ++l) {
                (void)hipMemcpyAsync(static_cast<uint8_t*>(ranks_[r].k_swa[l]) + dst_k_off,
                                     static_cast<const uint8_t*>(ranks_[r].k_swa[l]) + src_k_off,
                                     k_ring_bytes_, hipMemcpyDeviceToDevice, st);
                (void)hipMemcpyAsync(static_cast<uint8_t*>(ranks_[r].v_swa[l]) + dst_v_off,
                                     static_cast<const uint8_t*>(ranks_[r].v_swa[l]) + src_v_off,
                                     v_ring_bytes_, hipMemcpyDeviceToDevice, st);
            }
        }
        (void)hipSetDevice(0);
        return true;
    }

    bool zero_state_gpu(int32_t state_slot) override {
        if (state_slot < 0) return true;
        const size_t k_off = (1ULL + static_cast<size_t>(state_slot) * ring_stride_) * k_slot_bytes_;
        const size_t v_off = (1ULL + static_cast<size_t>(state_slot) * ring_stride_) * v_slot_bytes_;
        if (hsa_.valid && d_zero_ring_[0]) {
            for (int r = 0; r < tp_size_; ++r) {
                rt::HsaSdmaContext::sync_stream_if_busy(r, compute_streams_[r]);
                hsa_signal_store_screlease(d2d_sigs_[r], 39 * 2);
                for (int l = 0; l < 39; ++l) {
                    (void)hsa_amd_memory_async_copy(
                        static_cast<uint8_t*>(ranks_[r].k_swa[l]) + k_off, hsa_.gpu_agents[r],
                        d_zero_ring_[r], hsa_.gpu_agents[r],
                        k_ring_bytes_, 0, nullptr, d2d_sigs_[r]);
                    (void)hsa_amd_memory_async_copy(
                        static_cast<uint8_t*>(ranks_[r].v_swa[l]) + v_off, hsa_.gpu_agents[r],
                        d_zero_ring_[r], hsa_.gpu_agents[r],
                        v_ring_bytes_, 0, nullptr, d2d_sigs_[r]);
                }
            }
            for (int r = 0; r < tp_size_; ++r) rt::HsaSdmaContext::wait_signal(d2d_sigs_[r]);
            return true;
        }
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            hipStream_t st = compute_streams_[r];
            for (int l = 0; l < 39; ++l) {
                (void)hipMemsetAsync(static_cast<uint8_t*>(ranks_[r].k_swa[l]) + k_off, 0, k_ring_bytes_, st);
                (void)hipMemsetAsync(static_cast<uint8_t*>(ranks_[r].v_swa[l]) + v_off, 0, v_ring_bytes_, st);
            }
        }
        (void)hipSetDevice(0);
        (void)hipGetLastError();
        return true;
    }

    uint64_t submit_state_d2h_async(int32_t src_slot, void* host_buf) override {
        if (src_slot < 0 || !host_buf || !hsa_.valid) return 0;
        void* dev_ptr = lookup_dev_ptr(host_buf);
        if (!dev_ptr) return 0;
        auto job = std::make_shared<StateJob>();
        job->is_h2d = false;
        job->ack_id = next_ack_.fetch_add(1, std::memory_order_relaxed) + 1;
        job->slot = src_slot;
        job->host_dev_ptr = static_cast<uint8_t*>(dev_ptr);
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            d2h_jobs_.emplace(job->ack_id, job);
            queue_.push_back(job);
        }
        job_cv_.notify_one();
        return job->ack_id;
    }

    bool poll_state_d2h_done(uint64_t ack_id) override {
        std::lock_guard<std::mutex> lk(job_mu_);
        auto it = d2h_jobs_.find(ack_id);
        if (it == d2h_jobs_.end()) return true;
        if (!it->second->done.load(std::memory_order_acquire)) return false;
        d2h_jobs_.erase(it);
        return true;
    }

    void sync_state_d2h(uint64_t ack_id) override {
        std::shared_ptr<StateJob> job;
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            auto it = d2h_jobs_.find(ack_id);
            if (it == d2h_jobs_.end()) return;
            job = it->second;
        }
        wait_job(job);
        std::lock_guard<std::mutex> lk(job_mu_);
        d2h_jobs_.erase(ack_id);
    }

    uint64_t submit_state_h2d_async(const void* host_buf, int32_t dst_slot) override {
        if (dst_slot < 0 || !host_buf || !hsa_.valid) return 0;
        void* dev_ptr = lookup_dev_ptr(host_buf);
        if (!dev_ptr) return 0;
        auto job = std::make_shared<StateJob>();
        job->is_h2d = true;
        job->ack_id = next_ack_.fetch_add(1, std::memory_order_relaxed) + 1;
        job->slot = dst_slot;
        job->host_dev_ptr = static_cast<uint8_t*>(dev_ptr);
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            h2d_jobs_.emplace(job->ack_id, job);
            queue_.push_front(job);  // Prioritize H2D ahead of background D2H
        }
        job_cv_.notify_one();
        return job->ack_id;
    }

    bool poll_state_h2d_done(uint64_t ack_id) override {
        std::lock_guard<std::mutex> lk(job_mu_);
        auto it = h2d_jobs_.find(ack_id);
        if (it == h2d_jobs_.end()) return true;
        if (!it->second->done.load(std::memory_order_acquire)) return false;
        h2d_jobs_.erase(it);
        return true;
    }

    void sync_state_h2d(uint64_t ack_id) override {
        std::shared_ptr<StateJob> job;
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            auto it = h2d_jobs_.find(ack_id);
            if (it == h2d_jobs_.end()) return;
            job = it->second;
        }
        wait_job(job);
        std::lock_guard<std::mutex> lk(job_mu_);
        h2d_jobs_.erase(ack_id);
    }

private:
    struct PinnedRec { void* dev_ptr; size_t bytes; };
    struct StateJob {
        bool is_h2d = false;
        uint64_t ack_id = 0;
        int32_t slot = 0;
        uint8_t* host_dev_ptr = nullptr;
        std::atomic<bool> done{false};
    };

    void* lookup_dev_ptr(const void* hp) {
        std::lock_guard<std::mutex> lk(alloc_mu_);
        auto it = pinned_allocs_.find(const_cast<void*>(hp));
        return it == pinned_allocs_.end() ? nullptr : it->second.dev_ptr;
    }

    void wait_job(const std::shared_ptr<StateJob>& job) {
        if (!job || job->done.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, [&]() { return job->done.load(std::memory_order_acquire); });
    }

    void worker_loop() {
        const size_t rank_stride = 39ULL * (k_ring_bytes_ + v_ring_bytes_);
        for (;;) {
            std::shared_ptr<StateJob> job;
            {
                std::unique_lock<std::mutex> lk(job_mu_);
                job_cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            const size_t k_off = (1ULL + static_cast<size_t>(job->slot) * ring_stride_) * k_slot_bytes_;
            const size_t v_off = (1ULL + static_cast<size_t>(job->slot) * ring_stride_) * v_slot_bytes_;
            for (int r = 0; r < tp_size_; ++r) {
                rt::HsaSdmaContext::sync_stream_if_busy(r, compute_streams_[r]);
                hsa_signal_store_screlease(sdma_sigs_[r], 39 * 2);
                size_t hoff = static_cast<size_t>(r) * rank_stride;
                for (int l = 0; l < 39; ++l) {
                    uint8_t* gk = static_cast<uint8_t*>(ranks_[r].k_swa[l]) + k_off;
                    uint8_t* gv = static_cast<uint8_t*>(ranks_[r].v_swa[l]) + v_off;
                    if (job->is_h2d) {
                        (void)hsa_amd_memory_async_copy(gk, hsa_.gpu_agents[r], job->host_dev_ptr + hoff, hsa_.cpu_agent,
                                                        k_ring_bytes_, 0, nullptr, sdma_sigs_[r]);
                        hoff += k_ring_bytes_;
                        (void)hsa_amd_memory_async_copy(gv, hsa_.gpu_agents[r], job->host_dev_ptr + hoff, hsa_.cpu_agent,
                                                        v_ring_bytes_, 0, nullptr, sdma_sigs_[r]);
                        hoff += v_ring_bytes_;
                    } else {
                        (void)hsa_amd_memory_async_copy(job->host_dev_ptr + hoff, hsa_.cpu_agent, gk, hsa_.gpu_agents[r],
                                                        k_ring_bytes_, 0, nullptr, sdma_sigs_[r]);
                        hoff += k_ring_bytes_;
                        (void)hsa_amd_memory_async_copy(job->host_dev_ptr + hoff, hsa_.cpu_agent, gv, hsa_.gpu_agents[r],
                                                        v_ring_bytes_, 0, nullptr, sdma_sigs_[r]);
                        hoff += v_ring_bytes_;
                    }
                }
            }
            for (int r = 0; r < tp_size_; ++r) rt::HsaSdmaContext::wait_signal(sdma_sigs_[r]);
            job->done.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(done_mu_);
            }
            done_cv_.notify_all();
        }
    }

    const int tp_size_;
    MiMoSwaRankSlabs ranks_[rt::GpuRuntime::kMaxGpus]{};
    hipStream_t compute_streams_[rt::GpuRuntime::kMaxGpus]{};
    int ring_stride_ = 256;
    size_t k_slot_bytes_ = 0;
    size_t v_slot_bytes_ = 0;
    size_t k_ring_bytes_ = 0;
    size_t v_ring_bytes_ = 0;

    rt::HsaSdmaContext hsa_;
    hsa_signal_t sdma_sigs_[rt::GpuRuntime::kMaxGpus]{};
    hsa_signal_t d2d_sigs_[rt::GpuRuntime::kMaxGpus]{};
    uint8_t* d_zero_ring_[rt::GpuRuntime::kMaxGpus]{};

    std::mutex alloc_mu_;
    std::unordered_map<void*, PinnedRec> pinned_allocs_;

    std::mutex job_mu_;
    std::condition_variable job_cv_;
    std::deque<std::shared_ptr<StateJob>> queue_;
    std::unordered_map<uint64_t, std::shared_ptr<StateJob>> d2h_jobs_;
    std::unordered_map<uint64_t, std::shared_ptr<StateJob>> h2d_jobs_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    std::thread worker_;
    std::atomic<uint64_t> next_ack_{0};
};

}  // namespace

std::shared_ptr<KVTransferBackend> make_mimo_kv_transfer_backend(
    const MiMoKvRankSlabs ranks[],
    const hipStream_t compute_streams[],
    const std::vector<int>& hybrid_pattern,
    const int full_layer_map[48],
    const int swa_layer_map[48],
    bool has_dflash,
    bool kv_fp8,
    bool swa_ring_decoupled,
    int tp_size,
    int nkv_swa_tp,
    int nkv_df_tp) {
    return std::make_shared<MiMoKVTransferBackend>(
        ranks, compute_streams, hybrid_pattern, full_layer_map, swa_layer_map,
        has_dflash, kv_fp8, swa_ring_decoupled, tp_size, nkv_swa_tp, nkv_df_tp);
}

std::shared_ptr<StateTransferBackend> make_mimo_swa_state_backend(
    const MiMoSwaRankSlabs ranks[],
    const hipStream_t compute_streams[],
    int ring_stride,
    bool kv_fp8,
    int tp_size,
    int nkv_swa_tp) {
    return std::make_shared<MiMoSwaRingStateBackend>(
        ranks, compute_streams, ring_stride, kv_fp8, tp_size, nkv_swa_tp);
}

}  // namespace laminar::mimo
