// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/kv_cache.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace laminar {

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace

// ============================================================================
// Default Host Memory Helpers for Transfer Backends
// ============================================================================

void* KVTransferBackend::alloc_pinned(size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t aligned = ((bytes + 63) / 64) * 64;
    return std::aligned_alloc(64, aligned);
}

void KVTransferBackend::free_pinned(void* ptr) {
    std::free(ptr);
}

bool KVTransferBackend::init_host_pool(int total_host_slots, size_t bytes_per_slot) {
    destroy_host_pool();
    if (total_host_slots <= 0 || bytes_per_slot == 0) return false;
    default_host_pool_ = alloc_pinned(static_cast<size_t>(total_host_slots) * bytes_per_slot);
    if (!default_host_pool_) return false;
    default_slot_bytes_ = bytes_per_slot;
    default_host_cap_ = total_host_slots;
    return true;
}

void KVTransferBackend::destroy_host_pool() {
    if (default_host_pool_) {
        free_pinned(default_host_pool_);
        default_host_pool_ = nullptr;
    }
    default_slot_bytes_ = 0;
    default_host_cap_ = 0;
}

void* StateTransferBackend::alloc_pinned(size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t aligned = ((bytes + 63) / 64) * 64;
    return std::aligned_alloc(64, aligned);
}

void StateTransferBackend::free_pinned(void* ptr) {
    std::free(ptr);
}

// ============================================================================
// Content-Addressed Prefix Hash
// ============================================================================

uint64_t hash_prefix_block(uint64_t parent_hash, const int32_t* tokens, size_t count) {
    uint64_t h = splitmix64(parent_hash ^ (static_cast<uint64_t>(count) * 0x517cc1b727220a95ULL));
    for (size_t i = 0; i < count; ++i) {
        uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h = splitmix64(h ^ (t + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
    }
    return h == 0 ? 1ULL : h;
}

// ============================================================================
// Furnace-Modeled Contiguous Pinned Host KV Pool Allocator
// ============================================================================

HostKVPoolAllocator::HostKVPoolAllocator(int total_host_slots, int page_size)
    : page_size_(std::max(1, page_size)) {
    total_slots_ = (std::max(0, total_host_slots) / page_size_) * page_size_;
    // O(1) lazy bump allocation: hands out 0, 1, 2, ... in ascending contiguous order without
    // pre-allocating gigabytes of freelist vectors for 500 GiB+ auto-sized RAM pools!
}

std::vector<int32_t> HostKVPoolAllocator::alloc(int count) {
    if (count <= 0) return {};
    if (available_slots() < count) return {};
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(count));
    // Prefer contiguous fresh bump range when available so large node offloads coalesce into 1 SDMA op.
    const int fresh_avail = total_slots_ - next_fresh_;
    if (fresh_avail >= count) {
        const int base = next_fresh_;
        next_fresh_ += count;
        for (int i = 0; i < count; ++i) out.push_back(static_cast<int32_t>(base + i));
        return out;
    }
    // Mix recycled free_slots_ + remaining fresh tail.
    while (static_cast<int>(out.size()) < count && !free_slots_.empty()) {
        int32_t s = free_slots_.back();
        free_slots_.pop_back();
        const size_t byte_idx = static_cast<size_t>(s) >> 3;
        if (byte_idx < allocated_.size()) allocated_[byte_idx] &= static_cast<uint8_t>(~(1u << (s & 7)));
        out.push_back(s);
    }
    while (static_cast<int>(out.size()) < count && next_fresh_ < total_slots_) {
        out.push_back(static_cast<int32_t>(next_fresh_++));
    }
    return out;
}

void HostKVPoolAllocator::free(const std::vector<int32_t>& slots) {
    if (slots.empty()) return;
    const size_t need_bytes = (static_cast<size_t>(next_fresh_) + 7) >> 3;
    if (allocated_.size() < need_bytes) allocated_.resize(need_bytes, 0);
    for (int32_t s : slots) {
        if (s < 0 || s >= next_fresh_) continue;
        const size_t byte_idx = static_cast<size_t>(s) >> 3;
        const uint8_t bit = static_cast<uint8_t>(1u << (s & 7));
        if ((allocated_[byte_idx] & bit) == 0) {
            allocated_[byte_idx] |= bit;  // bit=1 marks slot currently present in free_slots_
            free_slots_.push_back(s);
        }
    }
}
// ============================================================================
// Separate Tandem State Cache Manager (Furnace Event-Driven Hybrid State Tier)
// ============================================================================

TandemStateCacheManager::TandemStateCacheManager(
    int num_gpu_state_slots,
    size_t state_bytes,
    size_t cpu_capacity_bytes,
    int checkpoint_stride,
    HiCacheWritePolicy write_policy,
    int write_through_threshold,
    std::shared_ptr<StateTransferBackend> backend)
    : num_gpu_slots_(std::max(0, num_gpu_state_slots)),
      state_bytes_(state_bytes),
      cpu_capacity_bytes_(cpu_capacity_bytes),
      checkpoint_stride_(std::max(1, checkpoint_stride)),
      write_policy_(write_policy),
      write_through_threshold_(std::max(1, write_through_threshold)),
      backend_(std::move(backend)) {
    for (int32_t s = 0; s < num_gpu_slots_; ++s) {
        free_gpu_slots_.push_back(s);
    }
    if (cpu_capacity_bytes_ > 0 && state_bytes_ > 0 && backend_) {
        max_cpu_slots_ = static_cast<int>(cpu_capacity_bytes_ / state_bytes_);
    }
}

TandemStateCacheManager::~TandemStateCacheManager() {
    check_events(/*blocking=*/true);
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& [_, e] : cpu_ckpts_) {
        if (e.pinned_buf && backend_) {
            backend_->free_pinned(e.pinned_buf);
            e.pinned_buf = nullptr;
        }
    }
    cpu_ckpts_.clear();
    cpu_lru_.clear();
}

int32_t TandemStateCacheManager::alloc_gpu_slot_locked() {
    if (!free_gpu_slots_.empty()) {
        int32_t s = free_gpu_slots_.front();
        free_gpu_slots_.pop_front();
        return s;
    }
    // Popularity-aware (LFU+LRU) eviction:
    // 1. Prefer the least-popular (`hit_count`, tie-broken by oldest LRU) unlocked GPU state checkpoint
    //    that is ALREADY mirrored in CPU RAM -> instant O(1) zero-stall eviction!
    // 2. Otherwise fall back to the least-popular unbacked checkpoint (syncing D2H only under WriteBack).
    auto evict_entry = [&](uint64_t hash) -> int32_t {
        auto it = gpu_ckpts_.find(hash);
        if (it == gpu_ckpts_.end() || it->second.pin_count != 0 || it->second.pending_d2h_ack != 0) return -1;
        if (write_policy_ == HiCacheWritePolicy::WriteBack &&
            max_cpu_slots_ > 0 && backend_ && !cpu_ckpts_.count(it->first)) {
            if (start_state_d2h_locked(it->second)) {
                while (!ack_write_queue_.empty()) {
                    auto ack = ack_write_queue_.front();
                    ack_write_queue_.pop_front();
                    backend_->sync_state_d2h(ack.ack_id);
                    auto git = gpu_ckpts_.find(ack.hash);
                    if (git != gpu_ckpts_.end()) {
                        git->second.pending_d2h_ack = 0;
                        if (git->second.pin_count > 0) git->second.pin_count -= 1;
                    }
                    if (ack.dst_buf && !cpu_ckpts_.count(ack.hash)) {
                        cpu_lru_.push_front(ack.hash);
                        CpuStateEntry ce;
                        ce.hash = ack.hash;
                        ce.pinned_buf = ack.dst_buf;
                        ce.prefix_len = ack.prefix_len;
                        ce.pin_count = 0;
                        ce.ready = true;
                        ce.lru_it = cpu_lru_.begin();
                        cpu_ckpts_.emplace(ack.hash, ce);
                    } else if (ack.dst_buf) {
                        backend_->free_pinned(ack.dst_buf);
                    }
                }
            }
        }
        int32_t s = it->second.slot;
        gpu_lru_.erase(it->second.lru_it);
        gpu_ckpts_.erase(it);
        evictions_ += 1;
        return s;
    };
    uint64_t best_mirrored = 0;
    int best_mirrored_hits = std::numeric_limits<int>::max();
    uint64_t best_any = 0;
    int best_any_hits = std::numeric_limits<int>::max();
    // Scan oldest -> newest so ties in `hit_count` pick the oldest LRU entry.
    for (auto rit = gpu_lru_.rbegin(); rit != gpu_lru_.rend(); ++rit) {
        auto it = gpu_ckpts_.find(*rit);
        if (it == gpu_ckpts_.end() || it->second.pin_count != 0 || it->second.pending_d2h_ack != 0) continue;
        const int hits = it->second.hit_count;
        if (hits < best_any_hits) {
            best_any_hits = hits;
            best_any = it->first;
        }
        if (cpu_ckpts_.count(it->first) && hits < best_mirrored_hits) {
            best_mirrored_hits = hits;
            best_mirrored = it->first;
        }
    }
    const bool prefer_mirrored =
        (best_mirrored != 0) &&
        (write_policy_ == HiCacheWritePolicy::WriteBack ||
         best_any == 0 ||
         best_mirrored_hits <= best_any_hits);
    if (prefer_mirrored) {
        int32_t s = evict_entry(best_mirrored);
        if (s >= 0) return s;
    }
    if (best_any != 0) {
        int32_t s = evict_entry(best_any);
        if (s >= 0) return s;
    }
    return -1;
}

void TandemStateCacheManager::proactive_backup_cold_tail_locked() {
    if (!backend_ || max_cpu_slots_ <= 0 || num_gpu_slots_ <= 0) return;
    if (write_policy_ == HiCacheWritePolicy::WriteThrough) return;
    // Once GPU state pool occupancy exceeds 70% (free < 30%), proactively mirror the least-popular
    // (lowest hit_count, then oldest LRU) GPU checkpoints into RAM over async 0-CU SDMA so >= 25%
    // of the GPU state pool is pre-mirrored and ready for instant O(1) zero-stall eviction!
    const int free_n = static_cast<int>(free_gpu_slots_.size());
    const int high_free_thresh = std::max(4, (num_gpu_slots_ * 30) / 100);
    if (free_n >= high_free_thresh) return;

    constexpr int kMaxInflight = 4;
    if (static_cast<int>(ack_write_queue_.size()) >= kMaxInflight) return;

    const int target_runway = std::max(4, num_gpu_slots_ / 4);
    int runway_ready_or_inflight = 0;
    std::vector<std::pair<int, uint64_t>> unbacked_candidates;  // (hit_count, hash), LRU oldest-first order preserved
    for (auto rit = gpu_lru_.rbegin(); rit != gpu_lru_.rend(); ++rit) {
        auto it = gpu_ckpts_.find(*rit);
        if (it == gpu_ckpts_.end()) continue;
        if (it->second.pin_count == 0 && it->second.pending_d2h_ack == 0 && cpu_ckpts_.count(it->first)) {
            ++runway_ready_or_inflight;
        } else if (it->second.pending_d2h_ack != 0) {
            ++runway_ready_or_inflight;
        } else if (it->second.pin_count == 0 && !cpu_ckpts_.count(it->first)) {
            unbacked_candidates.emplace_back(it->second.hit_count, it->first);
        }
    }
    if (runway_ready_or_inflight >= target_runway || unbacked_candidates.empty()) return;

    // Stable sort by popularity ascending (lowest hit_count first; ties keep oldest LRU order!).
    std::stable_sort(unbacked_candidates.begin(), unbacked_candidates.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });

    for (const auto& [_, hash] : unbacked_candidates) {
        if (runway_ready_or_inflight >= target_runway) break;
        if (static_cast<int>(ack_write_queue_.size()) >= kMaxInflight) break;
        auto it = gpu_ckpts_.find(hash);
        if (it == gpu_ckpts_.end() || it->second.pin_count != 0 || it->second.pending_d2h_ack != 0 ||
            cpu_ckpts_.count(hash)) {
            continue;
        }
        if (start_state_d2h_locked(it->second)) {
            ++runway_ready_or_inflight;
        } else {
            break;
        }
    }
}

void* TandemStateCacheManager::alloc_cpu_buf_locked() {
    if (static_cast<int>(cpu_ckpts_.size()) < max_cpu_slots_) {
        return backend_->alloc_pinned(state_bytes_);
    }
    for (auto rit = cpu_lru_.rbegin(); rit != cpu_lru_.rend(); ++rit) {
        auto it = cpu_ckpts_.find(*rit);
        if (it != cpu_ckpts_.end() && it->second.pin_count == 0) {
            void* buf = it->second.pinned_buf;
            auto fwd_it = std::next(rit).base();
            cpu_lru_.erase(fwd_it);
            cpu_ckpts_.erase(it);
            evictions_ += 1;
            return buf;
        }
    }
    return nullptr;
}

bool TandemStateCacheManager::start_state_d2h_locked(GpuStateEntry& entry) {
    if (max_cpu_slots_ <= 0 || !backend_) return false;
    if (cpu_ckpts_.count(entry.hash) || entry.pending_d2h_ack != 0) return false;
    void* dst_buf = alloc_cpu_buf_locked();
    if (!dst_buf) return false;

    uint64_t ack_id = backend_->submit_state_d2h_async(entry.slot, dst_buf);
    if (ack_id == 0) {
        backend_->free_pinned(dst_buf);
        return false;
    }
    entry.pin_count += 1;  // Pin GPU state slot until D2H event fires!
    entry.pending_d2h_ack = ack_id;
    ack_write_queue_.push_back(PendingStateWriteAck{ack_id, entry.hash, dst_buf, entry.prefix_len});
    return true;
}

int TandemStateCacheManager::longest_cached_checkpoint_len(
    const std::vector<int32_t>& prompt_token_ids, int max_prefix_len) const {
    if (!enabled() || max_prefix_len <= 0 || prompt_token_ids.empty()) return 0;
    int lim = std::min<int>(max_prefix_len, static_cast<int>(prompt_token_ids.size()));

    std::vector<int> probe_lens;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (gpu_ckpts_.empty() && cpu_ckpts_.empty()) return 0;
        probe_lens.reserve(known_ckpt_lens_.size());
        for (int l : known_ckpt_lens_) {
            if (l > 0 && l <= lim) probe_lens.push_back(l);
        }
    }
    if (probe_lens.empty()) return 0;
    std::sort(probe_lens.begin(), probe_lens.end());

    std::vector<std::pair<int, uint64_t>> candidates;
    candidates.reserve(probe_lens.size());
    uint64_t h = 0x57a7ecac4e123456ULL;
    int pos = 0;
    size_t pi = 0;
    while (pos < lim && pi < probe_lens.size()) {
        int target = probe_lens[pi];
        while (pos < target) {
            uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>(prompt_token_ids[pos]));
            h = splitmix64(h ^ (t + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
            ++pos;
        }
        candidates.emplace_back(target, h == 0 ? 1ULL : h);
        ++pi;
    }

    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
        if (gpu_ckpts_.count(it->second)) return it->first;
        auto cit = cpu_ckpts_.find(it->second);
        if (cit != cpu_ckpts_.end() && cit->second.ready) return it->first;
    }
    return 0;
}

StateMatchResult TandemStateCacheManager::acquire_for_request(
    const std::string& request_id,
    const std::vector<int32_t>& prompt_token_ids,
    int target_prefix_len) {
    StateMatchResult res;
    if (!enabled()) return res;

    uint64_t target_hash = 0;
    if (target_prefix_len > 0 && target_prefix_len <= static_cast<int>(prompt_token_ids.size())) {
        uint64_t h = 0x57a7ecac4e123456ULL;
        for (int pos = 0; pos < target_prefix_len; ++pos) {
            uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>(prompt_token_ids[pos]));
            h = splitmix64(h ^ (t + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
        }
        target_hash = (h == 0) ? 1ULL : h;
    }
    int32_t dst_slot = -1;
    int32_t src_gpu_slot = -1;
    const void* src_cpu_buf = nullptr;

    {
        std::lock_guard<std::mutex> lk(mu_);
        dst_slot = alloc_gpu_slot_locked();
        if (dst_slot < 0) {
            throw std::runtime_error("TandemStateCacheManager: GPU state pool exhausted");
        }
        active_req_slot_[request_id] = dst_slot;
        res.active_state_slot = dst_slot;

        if (target_hash != 0) {
            auto git = gpu_ckpts_.find(target_hash);
            if (git != gpu_ckpts_.end()) {
                src_gpu_slot = git->second.slot;
                git->second.hit_count += 1;
                gpu_lru_.splice(gpu_lru_.begin(), gpu_lru_, git->second.lru_it);
                // Furnace WriteThroughSelective: offload GPU state checkpoint once hit_count reaches threshold!
                if (write_policy_ == HiCacheWritePolicy::WriteThroughSelective &&
                    git->second.hit_count >= write_through_threshold_) {
                    start_state_d2h_locked(git->second);
                }
                res.matched_prefix_len = target_prefix_len;
                res.hit_gpu = true;
                gpu_hits_ += 1;
            } else {
                auto cit = cpu_ckpts_.find(target_hash);
                if (cit != cpu_ckpts_.end() && cit->second.ready && cit->second.pinned_buf) {
                    cit->second.pin_count += 1;
                    cpu_lru_.splice(cpu_lru_.begin(), cpu_lru_, cit->second.lru_it);
                    src_cpu_buf = cit->second.pinned_buf;
                    res.matched_prefix_len = target_prefix_len;
                    res.hit_cpu = true;
                    res.restored_hash = target_hash;
                    cpu_hits_ += 1;
                }
            }
        }
    }

    if (backend_) {
        if (src_gpu_slot >= 0) {
            backend_->copy_state_d2d(src_gpu_slot, dst_slot);
        } else if (src_cpu_buf != nullptr) {
            res.pending_h2d_ack = backend_->submit_state_h2d_async(src_cpu_buf, dst_slot);
        } else {
            backend_->zero_state_gpu(dst_slot);
        }
    }
    return res;
}

void TandemStateCacheManager::wait_restore(StateMatchResult& res) {
    if (res.pending_h2d_ack != 0 && backend_) {
        backend_->sync_state_h2d(res.pending_h2d_ack);
        res.pending_h2d_ack = 0;
    }
    if (res.restored_hash != 0) {
        std::lock_guard<std::mutex> lk(mu_);
        auto cit = cpu_ckpts_.find(res.restored_hash);
        if (cit != cpu_ckpts_.end() && cit->second.pin_count > 0) {
            cit->second.pin_count -= 1;
        }
        res.restored_hash = 0;
    }
}

bool TandemStateCacheManager::poll_restore(StateMatchResult& res) {
    if (res.pending_h2d_ack != 0 && backend_) {
        if (!backend_->poll_state_h2d_done(res.pending_h2d_ack)) return false;
        res.pending_h2d_ack = 0;
    }
    if (res.restored_hash != 0) {
        std::lock_guard<std::mutex> lk(mu_);
        auto cit = cpu_ckpts_.find(res.restored_hash);
        if (cit != cpu_ckpts_.end() && cit->second.pin_count > 0) {
            cit->second.pin_count -= 1;
        }
        res.restored_hash = 0;
    }
    return true;
}

bool TandemStateCacheManager::save_checkpoint(
    const std::string& request_id,
    const std::vector<int32_t>& committed_tokens,
    int prefix_len) {
    if (!enabled() || prefix_len <= 0 || prefix_len > static_cast<int>(committed_tokens.size())) {
        return false;
    }

    uint64_t h = 0x57a7ecac4e123456ULL;
    for (int pos = 0; pos < prefix_len; ++pos) {
        uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>(committed_tokens[pos]));
        h = splitmix64(h ^ (t + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
    }
    if (h == 0) h = 1ULL;
    int32_t active_slot = -1;
    int32_t ckpt_slot = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto ait = active_req_slot_.find(request_id);
        if (ait == active_req_slot_.end()) return false;
        active_slot = ait->second;
        auto git = gpu_ckpts_.find(h);
        if (git != gpu_ckpts_.end()) {
            git->second.hit_count += 1;
            gpu_lru_.splice(gpu_lru_.begin(), gpu_lru_, git->second.lru_it);
            if (write_policy_ == HiCacheWritePolicy::WriteThroughSelective &&
                git->second.hit_count >= write_through_threshold_) {
                start_state_d2h_locked(git->second);
            }
            return true;
        }
        ckpt_slot = alloc_gpu_slot_locked();
        if (ckpt_slot < 0) return false;
    }

    if (backend_) {
        if (!backend_->copy_state_d2d(active_slot, ckpt_slot)) {
            std::lock_guard<std::mutex> lk(mu_);
            free_gpu_slots_.push_back(ckpt_slot);
            return false;
        }
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (gpu_ckpts_.count(h)) {
            free_gpu_slots_.push_back(ckpt_slot);
            return true;
        }
        gpu_lru_.push_front(h);
        GpuStateEntry e;
        e.hash = h;
        e.slot = ckpt_slot;
        e.prefix_len = prefix_len;
        e.hit_count = 1;
        e.pin_count = 0;
        e.lru_it = gpu_lru_.begin();
        auto [ins_it, _] = gpu_ckpts_.emplace(h, e);
        commits_ += 1;
        known_ckpt_lens_.insert(prefix_len);

        if (write_policy_ == HiCacheWritePolicy::WriteThrough ||
            (write_policy_ == HiCacheWritePolicy::WriteThroughSelective &&
             ins_it->second.hit_count >= write_through_threshold_)) {
            start_state_d2h_locked(ins_it->second);
        }
    }
    return true;
}

void TandemStateCacheManager::release_request(
    const std::string& request_id,
    const std::vector<int32_t>* committed_tokens,
    bool save_final_checkpoint) {
    if (!enabled()) return;

    int32_t active_slot = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto ait = active_req_slot_.find(request_id);
        if (ait == active_req_slot_.end()) return;
        active_slot = ait->second;
        active_req_slot_.erase(ait);
    }

    if (save_final_checkpoint && committed_tokens && !committed_tokens->empty()) {
        int len = static_cast<int>(committed_tokens->size());
        uint64_t h = 0x57a7ecac4e123456ULL;
        for (int pos = 0; pos < len; ++pos) {
            uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>((*committed_tokens)[pos]));
            h = splitmix64(h ^ (t + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
        }
        if (h == 0) h = 1ULL;
        std::lock_guard<std::mutex> lk(mu_);
        auto git = gpu_ckpts_.find(h);
        if (git == gpu_ckpts_.end()) {
            gpu_lru_.push_front(h);
            GpuStateEntry e;
            e.hash = h;
            e.slot = active_slot;
            e.prefix_len = len;
            e.hit_count = 1;
            e.pin_count = 0;
            e.lru_it = gpu_lru_.begin();
            auto [ins_it, _] = gpu_ckpts_.emplace(h, e);
            commits_ += 1;
            known_ckpt_lens_.insert(len);
            if (write_policy_ == HiCacheWritePolicy::WriteThrough ||
                (write_policy_ == HiCacheWritePolicy::WriteThroughSelective &&
                 ins_it->second.hit_count >= write_through_threshold_)) {
                start_state_d2h_locked(ins_it->second);
            }
            return;
        } else {
            git->second.hit_count += 1;
            if (write_policy_ == HiCacheWritePolicy::WriteThroughSelective &&
                git->second.hit_count >= write_through_threshold_) {
                start_state_d2h_locked(git->second);
            }
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    free_gpu_slots_.push_back(active_slot);
}

void TandemStateCacheManager::check_events(bool blocking) {
    if (!backend_) return;
    std::lock_guard<std::mutex> lk(mu_);
    while (!ack_write_queue_.empty()) {
        auto& front = ack_write_queue_.front();
        if (blocking) {
            backend_->sync_state_d2h(front.ack_id);
        } else if (!backend_->poll_state_d2h_done(front.ack_id)) {
            break;
        }
        PendingStateWriteAck ack = front;
        ack_write_queue_.pop_front();

        auto git = gpu_ckpts_.find(ack.hash);
        if (git != gpu_ckpts_.end()) {
            if (git->second.pending_d2h_ack == ack.ack_id) git->second.pending_d2h_ack = 0;
            if (git->second.pin_count > 0) git->second.pin_count -= 1;
        }
        if (ack.dst_buf && !cpu_ckpts_.count(ack.hash)) {
            cpu_lru_.push_front(ack.hash);
            CpuStateEntry ce;
            ce.hash = ack.hash;
            ce.pinned_buf = ack.dst_buf;
            ce.prefix_len = ack.prefix_len;
            ce.pin_count = 0;
            ce.ready = true;
            ce.lru_it = cpu_lru_.begin();
            cpu_ckpts_.emplace(ack.hash, ce);
        } else if (ack.dst_buf) {
            backend_->free_pinned(ack.dst_buf);
        }
    }
    if (!blocking) {
        proactive_backup_cold_tail_locked();
    }
}

int TandemStateCacheManager::clear_cache() {
    check_events(/*blocking=*/true);
    std::lock_guard<std::mutex> lk(mu_);
    int cleared = 0;
    for (auto it = gpu_ckpts_.begin(); it != gpu_ckpts_.end(); ) {
        if (it->second.pin_count == 0 && it->second.pending_d2h_ack == 0) {
            gpu_lru_.erase(it->second.lru_it);
            if (it->second.slot >= 0) free_gpu_slots_.push_back(it->second.slot);
            it = gpu_ckpts_.erase(it);
            ++cleared;
        } else {
            ++it;
        }
    }
    for (auto it = cpu_ckpts_.begin(); it != cpu_ckpts_.end(); ) {
        if (it->second.pin_count == 0) {
            cpu_lru_.erase(it->second.lru_it);
            if (it->second.pinned_buf && backend_) backend_->free_pinned(it->second.pinned_buf);
            it = cpu_ckpts_.erase(it);
            ++cleared;
        } else {
            ++it;
        }
    }
    known_ckpt_lens_.clear();
    for (const auto& [_, e] : gpu_ckpts_) known_ckpt_lens_.insert(e.prefix_len);
    for (const auto& [_, e] : cpu_ckpts_) known_ckpt_lens_.insert(e.prefix_len);
    return cleared;
}

StateCacheStats TandemStateCacheManager::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    StateCacheStats s;
    s.enabled = enabled();
    s.gpu_total_slots = num_gpu_slots_;
    s.gpu_free_slots = static_cast<int>(free_gpu_slots_.size());
    s.gpu_active_slots = static_cast<int>(active_req_slot_.size());
    s.gpu_cached_checkpoints = static_cast<int>(gpu_ckpts_.size());
    s.cpu_cached_checkpoints = static_cast<int>(cpu_ckpts_.size());
    s.ongoing_d2h_offloads = static_cast<int>(ack_write_queue_.size());
    s.gpu_checkpoint_hits = gpu_hits_;
    s.cpu_checkpoint_hits = cpu_hits_;
    s.checkpoint_commits = commits_;
    s.evictions = evictions_;
    return s;
}

// ============================================================================
// Furnace-Modeled Unified Dual-Tier Radix KV Cache (GPU L1 + Pinned Host L2)
// ============================================================================

PagedKVCacheManager::PagedKVCacheManager(int num_slots, bool enable_prefix_cache)
    : PagedKVCacheManager(num_slots, enable_prefix_cache, ModelCacheSpec{},
                          0, nullptr, HiCacheWritePolicy::WriteThroughSelective, 2,
                          0, 0, nullptr) {}

PagedKVCacheManager::PagedKVCacheManager(
    int num_slots,
    bool enable_prefix_cache,
    const ModelCacheSpec& spec,
    size_t cpu_kv_cache_bytes,
    std::shared_ptr<KVTransferBackend> kv_backend,
    HiCacheWritePolicy write_policy,
    int write_through_threshold,
    int num_gpu_state_slots,
    size_t cpu_state_cache_bytes,
    std::shared_ptr<StateTransferBackend> state_backend)
    : num_slots_(num_slots),
      enable_prefix_cache_(enable_prefix_cache),
      spec_(spec),
      write_policy_(write_policy),
      write_through_threshold_(std::max(1, write_through_threshold)),
      root_(std::make_unique<RadixNode>()),
      kv_backend_(std::move(kv_backend)) {
    if (num_slots < 64) {
        throw std::invalid_argument("PagedKVCacheManager: num_slots must be >= 64");
    }
    if (spec_.page_size < 1) spec_.page_size = 16;
    if (write_policy_ == HiCacheWritePolicy::WriteThrough) {
        write_through_threshold_ = 1;
    }

    root_->id = 0;
    free_.reserve(static_cast<size_t>(num_slots_));
    in_free_set_.assign(static_cast<size_t>(num_slots_), 0);
    slot_refcount_.assign(static_cast<size_t>(num_slots_), 0);
    tree_slot_refcount_.assign(static_cast<size_t>(num_slots_), 0);
    active_reqs_.reserve(1024);
    pinned_nodes_.reserve(1024);
    // Order free list so page-aligned pages [page_size .. num_slots_-1] pop FIRST in ascending order
    // (matching host slot alignment 0, 1, 2, ... for 1-op full-page SDMA!), while page-0 tail slots
    // [1 .. page_size-1] remain usable at the bottom of the stack without losing usable slot capacity.
    const int ps = std::min(spec_.page_size, num_slots_);
    for (int32_t s = ps - 1; s >= 1; --s) {
        free_.push_back(s);
        in_free_set_[static_cast<size_t>(s)] = 1;
    }
    for (int32_t s = num_slots_ - 1; s >= ps; --s) {
        free_.push_back(s);
        in_free_set_[static_cast<size_t>(s)] = 1;
    }
    sync_slot_atomics_locked();

    // Initialize Furnace-modeled pre-allocated contiguous pinned Host KV Pool!
    const size_t bytes_per_slot = spec_.total_kv_bytes_per_slot();
    if (cpu_kv_cache_bytes > 0 && bytes_per_slot > 0 && kv_backend_) {
        const uint64_t raw_u64 = cpu_kv_cache_bytes / bytes_per_slot;
        const int max_slots = (std::numeric_limits<int>::max() / spec_.page_size) * spec_.page_size;
        int raw_slots = static_cast<int>(std::min<uint64_t>(raw_u64, static_cast<uint64_t>(max_slots)));
        int aligned_slots = (raw_slots / spec_.page_size) * spec_.page_size;
        if (aligned_slots >= spec_.page_size && kv_backend_->init_host_pool(aligned_slots, bytes_per_slot)) {
            host_alloc_ = std::make_unique<HostKVPoolAllocator>(aligned_slots, spec_.page_size);
        }
    }

    // Initialize Separate Tandem State Cache Manager for hybrid recurrent/linear/SWA models!
    if (spec_.has_recurrent_state && num_gpu_state_slots > 0) {
        int stride = 64;
        if (!spec_.state_groups.empty() && spec_.state_groups[0].checkpoint_stride > 0) {
            stride = spec_.state_groups[0].checkpoint_stride;
        }
        state_mgr_ = std::make_unique<TandemStateCacheManager>(
            num_gpu_state_slots,
            spec_.total_state_bytes(),
            cpu_state_cache_bytes,
            stride,
            write_policy_,
            write_through_threshold_,
            std::move(state_backend));
    }
}

PagedKVCacheManager::~PagedKVCacheManager() {
    flush_async_offloads();
    if (kv_backend_) {
        kv_backend_->destroy_host_pool();
    }
    state_mgr_.reset();
}

PagedKVCacheManager::RadixNode* PagedKVCacheManager::make_node() {
    auto n = new RadixNode();
    n->id = next_node_id_++;
    n->last_access_tick = access_clock_++;
    return n;
}

bool PagedKVCacheManager::is_device_leaf(const RadixNode* node) const {
    if (!node || node == root_.get() || !node->has_device()) return false;
    for (const auto& [_, child] : node->children) {
        if (child->has_device()) return false;
    }
    return true;
}

bool PagedKVCacheManager::is_host_leaf(const RadixNode* node) const {
    if (!node || node == root_.get() || !node->has_host()) return false;
    for (const auto& [_, child] : node->children) {
        if (child->has_host()) return false;
    }
    return true;
}

void PagedKVCacheManager::maybe_return_slot_locked(int32_t slot) {
    if (slot <= 0 || slot >= num_slots_) return;
    const size_t idx = static_cast<size_t>(slot);
    if (slot_refcount_[idx] > 0 || tree_slot_refcount_[idx] > 0) return;
    if (!in_free_set_[idx]) {
        in_free_set_[idx] = 1;
        free_.push_back(slot);
    }
}

int PagedKVCacheManager::count_evictable_rec(const RadixNode* node) const {
    // Accurate Furnace-consistent evictable accounting: only count a node's GPU slots if
    // the node AND its entire GPU-resident subtree are unlocked (i.e. can actually be evicted!).
    auto subtree_evictable = [&](auto& self, const RadixNode* n, int& out_slots) -> bool {
        bool all_children_evictable = true;
        for (const auto& [_, ch] : n->children) {
            if (!self(self, ch.get(), out_slots)) {
                all_children_evictable = false;
            }
        }
        if (n == root_.get()) return all_children_evictable;
        if (!n->has_device()) return all_children_evictable;
        bool can_evict_self = all_children_evictable &&
                              n->device_lock_ref == 0 &&
                              n->write_through_pending_id == 0;
        if (can_evict_self) {
            for (int32_t s : n->device_slots) {
                if (s > 0 && s < num_slots_ && slot_refcount_[static_cast<size_t>(s)] == 0) ++out_slots;
            }
        }
        return can_evict_self;
    };
    int total = 0;
    subtree_evictable(subtree_evictable, node, total);
    return total;
}

int PagedKVCacheManager::count_host_duplicates_rec(const RadixNode* node) const {
    int total = 0;
    for (const auto& [_, child] : node->children) {
        if (child->is_settled_host_duplicate()) ++total;
        total += count_host_duplicates_rec(child.get());
    }
    return total;
}

int PagedKVCacheManager::num_cached_slots() const {
    std::lock_guard<std::mutex> lk(mu_);
    int total = count_evictable_rec(root_.get());
    for (const auto& [_, sr] : salted_roots_) total += count_evictable_rec(sr.get());
    return total;
}

PagedKVCacheManager::RadixNode* PagedKVCacheManager::get_salt_root_locked(
    const std::string& cache_salt, bool create) {
    if (cache_salt.empty()) return root_.get();
    auto it = salted_roots_.find(cache_salt);
    if (it != salted_roots_.end()) return it->second.get();
    if (!create) return nullptr;
    std::unique_ptr<RadixNode> nr(make_node());
    RadixNode* raw = nr.get();
    salted_roots_.emplace(cache_salt, std::move(nr));
    return raw;
}

PagedKVCacheManager::RadixNode* PagedKVCacheManager::split_node(RadixNode* node, size_t split_at) {
    RadixNode* parent = node->parent;
    int32_t first_tok = node->tokens[0];
    auto owned = std::move(parent->children.at(first_tok));

    std::unique_ptr<RadixNode> prefix(make_node());
    prefix->tokens.assign(owned->tokens.begin(), owned->tokens.begin() + static_cast<ptrdiff_t>(split_at));
    if (owned->has_device()) {
        prefix->device_slots.assign(owned->device_slots.begin(),
                                    owned->device_slots.begin() + static_cast<ptrdiff_t>(split_at));
        owned->device_slots.erase(owned->device_slots.begin(),
                                  owned->device_slots.begin() + static_cast<ptrdiff_t>(split_at));
    }
    if (owned->has_host()) {
        prefix->host_slots.assign(owned->host_slots.begin(),
                                  owned->host_slots.begin() + static_cast<ptrdiff_t>(split_at));
        owned->host_slots.erase(owned->host_slots.begin(),
                                owned->host_slots.begin() + static_cast<ptrdiff_t>(split_at));
    }
    owned->tokens.erase(owned->tokens.begin(), owned->tokens.begin() + static_cast<ptrdiff_t>(split_at));

    prefix->parent = parent;
    prefix->device_lock_ref = owned->device_lock_ref;
    prefix->host_lock_ref = owned->host_lock_ref;
    prefix->hit_count = owned->hit_count;
    prefix->write_through_pending_id = owned->write_through_pending_id;
    prefix->load_back_pending_id = owned->load_back_pending_id;
    prefix->last_access_tick = owned->last_access_tick;

    owned->parent = prefix.get();
    int32_t suffix_tok = owned->tokens[0];
    RadixNode* raw_suffix = owned.get();
    prefix->children[suffix_tok] = std::move(owned);

    RadixNode* raw_prefix = prefix.get();
    parent->children[first_tok] = std::move(prefix);

    // Furnace `ReplaceWriteThroughOnNodeSplit` & active/load-back path propagation!
    // Every holder referencing `raw_suffix` must now also track `raw_prefix` so lock decrements stay balanced.
    if (raw_prefix->device_lock_ref > 0) {
        for (auto& [_, pvec] : pinned_nodes_) {
            for (size_t i = 0; i < pvec.size(); ++i) {
                if (pvec[i] == raw_suffix) {
                    pvec.insert(pvec.begin() + static_cast<ptrdiff_t>(i), raw_prefix);
                    ++i;
                }
            }
        }
    }
    if (raw_prefix->write_through_pending_id != 0) {
        for (auto& wt : ack_write_queue_) {
            if (wt.op_id == raw_prefix->write_through_pending_id) {
                for (size_t i = 0; i < wt.nodes.size(); ++i) {
                    if (wt.nodes[i] == raw_suffix) {
                        wt.nodes.insert(wt.nodes.begin() + static_cast<ptrdiff_t>(i), raw_prefix);
                        ++i;
                    }
                }
            }
        }
    }
    if (raw_prefix->load_back_pending_id != 0) {
        for (auto& lb : ack_load_queue_) {
            if (lb.op_id == raw_prefix->load_back_pending_id) {
                for (size_t i = 0; i < lb.loaded_nodes.size(); ++i) {
                    if (lb.loaded_nodes[i] == raw_suffix) {
                        lb.loaded_nodes.insert(lb.loaded_nodes.begin() + static_cast<ptrdiff_t>(i), raw_prefix);
                        ++i;
                    }
                }
                for (size_t i = 0; i < lb.locked_path.size(); ++i) {
                    if (lb.locked_path[i] == raw_suffix) {
                        lb.locked_path.insert(lb.locked_path.begin() + static_cast<ptrdiff_t>(i), raw_prefix);
                        ++i;
                    }
                }
            }
        }
    }
    return raw_prefix;
}

PagedKVCacheManager::DualMatch PagedKVCacheManager::match_prefix_dual(
    const std::vector<int32_t>& token_ids,
    size_t max_match,
    bool allow_host_tier,
    RadixNode* start_root) {
    DualMatch dm;
    if (!enable_prefix_cache_ || max_match == 0) return dm;

    RadixNode* node = start_root ? start_root : root_.get();
    size_t pos = 0;
    bool in_host_tail = false;

    while (pos < max_match) {
        auto it = node->children.find(token_ids[pos]);
        if (it == node->children.end()) break;
        RadixNode* child = it->second.get();

        // Check whether this node has usable KV on device L1 or (if allowed) host L2
        if (!child->has_device()) {
            if (!allow_host_tier || !host_cache_enabled() || !child->has_host()) break;
            in_host_tail = true;
        }
        size_t lim = std::min(child->tokens.size(), max_match - pos);
        size_t k = 0;
        while (k < lim && child->tokens[k] == token_ids[pos + k]) ++k;
        if (k == 0) break;
        if (k < child->tokens.size()) {
            child = split_node(child, k);
        }
        child->last_access_tick = access_clock_++;
        dm.path_nodes.push_back(child);
        dm.total_matched_tokens += static_cast<int>(k);
        if (!in_host_tail && child->has_device()) {
            dm.device_contiguous_tokens += static_cast<int>(k);
        } else {
            dm.host_only_tokens += static_cast<int>(k);
        }
        pos += k;
        node = child;
    }
    return dm;
}

// ============================================================================
// Furnace-Modeled Host Eviction (Pass 1: Duplicate Reclaim, Pass 2: H-Leaf LRU)
// ============================================================================

int PagedKVCacheManager::reclaim_host_duplicates(int needed) {
    if (!host_alloc_ || needed <= 0) return 0;
    int freed = 0;

    // Collect all settled host-duplicate nodes (present on BOTH GPU L1 and Host L2, zero DMA/host lock)
    std::vector<RadixNode*> dups;
    std::vector<RadixNode*> stack;
    for (auto& [_, c] : root_->children) stack.push_back(c.get());
    for (auto& [_, sr] : salted_roots_) {
        for (auto& [_, c] : sr->children) stack.push_back(c.get());
    }
    while (!stack.empty()) {
        RadixNode* n = stack.back();
        stack.pop_back();
        if (n->is_settled_host_duplicate() && n->host_lock_ref == 0) {
            dups.push_back(n);
        }
        for (auto& [_, c] : n->children) stack.push_back(c.get());
    }

    // Furnace 2-pass rule: pass 1 spares imminent GPU D-leaves (about to demote for free!), pass 2 takes them.
    for (int pass = 0; pass < 2 && freed < needed; ++pass) {
        bool spare_d_leaves = (pass == 0);
        for (RadixNode* n : dups) {
            if (freed >= needed) break;
            if (!n->has_host() || n->host_lock_ref > 0) continue;
            if (spare_d_leaves && is_device_leaf(n)) continue;
            // Only reclaim host copy if no descendant is host-only (preserves host-prefix contiguity!)
            bool has_host_only_child = false;
            for (const auto& [_, ch] : n->children) {
                if (ch->has_host() && !ch->has_device()) {
                    has_host_only_child = true;
                    break;
                }
            }
            if (has_host_only_child) continue;

            int n_tok = static_cast<int>(n->host_slots.size());
            host_alloc_->free(n->host_slots);
            n->host_slots.clear();
            freed += n_tok;
            duplicate_reclaimed_tokens_ += n_tok;
        }
    }
    return freed;
}

int PagedKVCacheManager::evict_host_lru(int needed) {
    if (!host_alloc_ || needed <= 0) return 0;
    int freed = 0;

    // Under WriteBack (or whenever host is full), first reclaim redundant host duplicates (Furnace rule!)
    if (write_policy_ == HiCacheWritePolicy::WriteBack) {
        freed += reclaim_host_duplicates(needed - freed);
    }

    // Evict LRU unlocked H-leaves (host leaves with host_lock_ref == 0 && no in-flight DMA)
    while (freed < needed) {
        RadixNode* best_hleaf = nullptr;
        std::vector<RadixNode*> stack;
        for (auto& [_, c] : root_->children) stack.push_back(c.get());
        for (auto& [_, sr] : salted_roots_) {
            for (auto& [_, c] : sr->children) stack.push_back(c.get());
        }
        while (!stack.empty()) {
            RadixNode* n = stack.back();
            stack.pop_back();
            if (is_host_leaf(n) && n->host_lock_ref == 0 &&
                n->write_through_pending_id == 0 && n->load_back_pending_id == 0) {
                if (!best_hleaf || n->last_access_tick < best_hleaf->last_access_tick) {
                    best_hleaf = n;
                }
            }
            for (auto& [_, c] : n->children) stack.push_back(c.get());
        }
        if (!best_hleaf) break;

        int n_tok = static_cast<int>(best_hleaf->host_slots.size());
        host_alloc_->free(best_hleaf->host_slots);
        best_hleaf->host_slots.clear();
        freed += n_tok;
        host_evicted_tokens_ += n_tok;

        // If node has neither GPU nor Host KV and no children, prune it & empty ancestors!
        RadixNode* cur = best_hleaf;
        while (cur && cur != root_.get() && cur->children.empty() &&
               !cur->has_device() && !cur->has_host() &&
               cur->device_lock_ref == 0 && cur->host_lock_ref == 0) {
            RadixNode* par = cur->parent;
            int32_t key_tok = cur->tokens[0];
            par->children.erase(key_tok);
            cur = par;
        }
    }
    return freed;
}

// ============================================================================
// Furnace-Modeled Async D->H Backup (`write_through` / `selective` / `write_back`)
// ============================================================================

bool PagedKVCacheManager::should_backup_node(const RadixNode* node) const {
    if (!host_cache_enabled() || !node || node == root_.get()) return false;
    if (!node->has_device() || node->has_host() || node->write_through_pending_id != 0) return false;
    if (write_policy_ == HiCacheWritePolicy::WriteBack) return false;
    return node->hit_count >= write_through_threshold_;
}

bool PagedKVCacheManager::execute_node_backup_d2h(RadixNode* node, bool is_write_back) {
    if (!host_cache_enabled() || !node || !node->has_device() || node->has_host()) return false;
    if (node->write_through_pending_id != 0) return false;

    const int n_tok = static_cast<int>(node->device_slots.size());
    if (n_tok <= 0) return false;
    // Skip nodes with reclaimed null slots (pure-SWA trimmed prefix)
    for (int32_t s : node->device_slots) {
        if (s <= 0) return false;
    }

    if (host_alloc_->available_slots() < n_tok) {
        evict_host_lru(n_tok - host_alloc_->available_slots());
    }
    std::vector<int32_t> h_slots = host_alloc_->alloc(n_tok);
    if (h_slots.empty()) return false;

    uint64_t ack_id = kv_backend_->submit_d2h_async(node->device_slots.data(), h_slots.data(), n_tok);
    if (ack_id == 0) {
        host_alloc_->free(h_slots);
        return false;
    }

    // Commit host_slots onto node immediately + pin both device & host lock_refs until DMA ack!
    node->host_slots = std::move(h_slots);
    uint64_t op_id = next_op_id_++;
    node->write_through_pending_id = op_id;
    node->device_lock_ref += 1;
    node->host_lock_ref += 1;

    OngoingWriteThrough wt;
    wt.ack_id = ack_id;
    wt.op_id = op_id;
    wt.nodes = {node};
    wt.num_tokens = n_tok;
    wt.is_write_back = is_write_back;
    ack_write_queue_.push_back(std::move(wt));
    return true;
}

void PagedKVCacheManager::maybe_trigger_backup_chain(RadixNode* leaf) {
    if (!host_cache_enabled() || !leaf || leaf == root_.get()) return;
    if (write_policy_ == HiCacheWritePolicy::WriteBack) return;

    // Furnace rule: increment hit_count along path and check trigger!
    // Backup ancestors first (top-down) so host-backed subtree is ALWAYS prefix-contiguous from root!
    std::vector<RadixNode*> chain;
    RadixNode* cur = leaf;
    while (cur && cur != root_.get()) {
        if (should_backup_node(cur)) {
            chain.push_back(cur);
        }
        cur = cur->parent;
    }
    if (chain.empty()) return;

    // Also include any unbacked ancestors above the deepest triggered node (Furnace `_build_backup_kv_action`)
    RadixNode* top = chain.back()->parent;
    while (top && top != root_.get() && top->has_device() && !top->has_host() && top->write_through_pending_id == 0) {
        chain.push_back(top);
        top = top->parent;
    }
    std::reverse(chain.begin(), chain.end());  // Ancestors first!

    for (RadixNode* n : chain) {
        if (!execute_node_backup_d2h(n, /*is_write_back=*/false)) {
            break;  // Stop at first host-memory failure to preserve top-down contiguity invariant!
        }
    }
}

void PagedKVCacheManager::proactive_backup_cold_tail_locked() {
    if (!host_cache_enabled() || !kv_backend_) return;
    if (write_policy_ == HiCacheWritePolicy::WriteThrough) return;
    // Once GPU KV pool occupancy crosses 75% (free < 25%), proactively mirror the LEAST-POPULAR
    // GPU D-leaves (lowest `hit_count`, tie-broken by oldest `last_access_tick`) + any unbacked
    // ancestors into CPU RAM over async 0-CU HSA SDMA until >= 20% of GPU capacity is pre-mirrored
    // and ready for instant O(1) zero-stall eviction!
    // Result: hot/popular prefixes stay undisturbed in VRAM, while cold eviction victims are
    // already overlapped in RAM before VRAM fills up.
    const int usable = num_slots_ - 1;
    if (usable <= 0) return;
    const int free_n = static_cast<int>(free_.size());
    const int high_free_thresh = usable / 4;  // trigger at >= 75% VRAM occupancy
    if (free_n >= high_free_thresh) return;

    // Bound concurrent background D2H ops so next-step H2D load-backs always get instant priority.
    constexpr size_t kMaxBgWriteQueue = 2;
    if (ack_write_queue_.size() >= kMaxBgWriteQueue) return;

    std::vector<RadixNode*> unbacked_dleaves;
    int ready_or_inflight_tokens = 0;
    std::vector<RadixNode*> stack;
    for (auto& [_, c] : root_->children) stack.push_back(c.get());
    for (auto& [_, sr] : salted_roots_) {
        for (auto& [_, c] : sr->children) stack.push_back(c.get());
    }
    while (!stack.empty()) {
        RadixNode* n = stack.back();
        stack.pop_back();
        if (is_device_leaf(n)) {
            if (n->has_host() && n->write_through_pending_id == 0 && n->device_lock_ref == 0) {
                ready_or_inflight_tokens += static_cast<int>(n->device_slots.size());
            } else if (n->write_through_pending_id != 0) {
                ready_or_inflight_tokens += static_cast<int>(n->device_slots.size());
            } else if (!n->has_host() && n->device_lock_ref == 0 && !n->device_slots.empty()) {
                unbacked_dleaves.push_back(n);
            }
        }
        for (auto& [_, c] : n->children) stack.push_back(c.get());
    }

    const int target_runway_tokens = std::max(spec_.page_size, usable / 5);  // 20% instant-evict runway
    if (ready_or_inflight_tokens >= target_runway_tokens || unbacked_dleaves.empty()) return;

    // Rank eviction candidates: LEAST popular (`hit_count` ascending) first, then oldest LRU (`last_access_tick`).
    std::sort(unbacked_dleaves.begin(), unbacked_dleaves.end(), [](const RadixNode* a, const RadixNode* b) {
        if (a->hit_count != b->hit_count) return a->hit_count < b->hit_count;
        return a->last_access_tick < b->last_access_tick;
    });

    for (RadixNode* leaf : unbacked_dleaves) {
        if (ready_or_inflight_tokens >= target_runway_tokens) break;
        if (ack_write_queue_.size() >= kMaxBgWriteQueue) break;
        if (!leaf->has_device() || leaf->has_host() || leaf->write_through_pending_id != 0 || leaf->device_lock_ref != 0) {
            continue;
        }
        // Preserve top-down host contiguity invariant: back up any unbacked ancestors from root -> leaf!
        std::vector<RadixNode*> chain;
        RadixNode* cur = leaf;
        while (cur && cur != root_.get() && cur->parent != nullptr && cur->has_device() &&
               !cur->has_host() && cur->write_through_pending_id == 0) {
            chain.push_back(cur);
            cur = cur->parent;
        }
        std::reverse(chain.begin(), chain.end());
        bool chain_ok = true;
        for (RadixNode* n : chain) {
            if (!execute_node_backup_d2h(n, /*is_write_back=*/(write_policy_ == HiCacheWritePolicy::WriteBack))) {
                chain_ok = false;
                break;
            }
        }
        if (!chain_ok) break;
        ready_or_inflight_tokens += static_cast<int>(leaf->device_slots.size());
    }
}

void PagedKVCacheManager::writing_check_locked(bool blocking) {
    if (!kv_backend_) return;
    while (!ack_write_queue_.empty()) {
        auto& front = ack_write_queue_.front();
        if (blocking) {
            kv_backend_->sync_d2h(front.ack_id);
        } else if (!kv_backend_->poll_d2h_done(front.ack_id)) {
            break;
        }
        OngoingWriteThrough wt = std::move(front);
        ack_write_queue_.pop_front();

        for (RadixNode* n : wt.nodes) {
            if (n->write_through_pending_id == wt.op_id) {
                n->write_through_pending_id = 0;
            }
            n->device_lock_ref = std::max(0, n->device_lock_ref - 1);
            n->host_lock_ref = std::max(0, n->host_lock_ref - 1);
        }
        if (wt.is_write_back) write_back_demoted_tokens_ += wt.num_tokens;
        else write_through_tokens_ += wt.num_tokens;
    }
}

void PagedKVCacheManager::loading_check_locked(bool blocking) {
    if (!kv_backend_) return;
    while (!ack_load_queue_.empty()) {
        auto& front = ack_load_queue_.front();
        if (blocking) {
            kv_backend_->sync_h2d(front.handle);
        } else if (!kv_backend_->poll_h2d_done(front.handle)) {
            break;
        }
        OngoingLoadBack lb = std::move(front);
        ack_load_queue_.pop_front();

        for (RadixNode* n : lb.loaded_nodes) {
            if (n->load_back_pending_id == lb.op_id) {
                n->load_back_pending_id = 0;
            }
        }
        for (RadixNode* n : lb.locked_path) {
            n->device_lock_ref = std::max(0, n->device_lock_ref - 1);
            n->host_lock_ref = std::max(0, n->host_lock_ref - 1);
        }
    }
}

// ============================================================================
// Furnace-Modeled GPU L1 Eviction (Demote to H-Leaf / Write-Back / Delete)
// ============================================================================

void PagedKVCacheManager::demote_device_leaf(RadixNode* node, int& freed_tokens) {
    // Free GPU L1 device_slots while KEEPING `node` and its `host_slots` in the radix tree!
    std::vector<int32_t> dev = std::move(node->device_slots);
    node->device_slots.clear();
    for (int32_t s : dev) {
        if (s <= 0 || s >= num_slots_) continue;
        const size_t idx = static_cast<size_t>(s);
        remove_tree_slot_ref(s);
        if (slot_refcount_[idx] == 0 && tree_slot_refcount_[idx] == 0 && !in_free_set_[idx]) {
            in_free_set_[idx] = 1;
            free_.push_back(s);
            ++freed_tokens;
        }
    }
}

void PagedKVCacheManager::delete_unbacked_leaf_and_prune(RadixNode* node, int& freed_tokens) {
    // Drop GPU L1 slots (and any unlocked host-only descendants if write_back failed under pressure)
    std::vector<int32_t> dev = std::move(node->device_slots);
    node->device_slots.clear();
    for (int32_t s : dev) {
        if (s <= 0 || s >= num_slots_) continue;
        const size_t idx = static_cast<size_t>(s);
        remove_tree_slot_ref(s);
        if (slot_refcount_[idx] == 0 && tree_slot_refcount_[idx] == 0 && !in_free_set_[idx]) {
            in_free_set_[idx] = 1;
            free_.push_back(s);
            ++freed_tokens;
        }
    }
    // If node has host-only descendants under an unbacked node, drop them too (Furnace `drop_subtree_no_host`)
    std::vector<RadixNode*> stack;
    for (auto& [_, ch] : node->children) stack.push_back(ch.get());
    while (!stack.empty()) {
        RadixNode* d = stack.back();
        stack.pop_back();
        if (d->has_host() && host_alloc_) {
            host_alloc_->free(d->host_slots);
            d->host_slots.clear();
        }
        for (auto& [_, ch] : d->children) stack.push_back(ch.get());
    }
    node->children.clear();

    RadixNode* cur = node;
    while (cur && cur->parent != nullptr && cur->children.empty() &&
           !cur->has_device() && !cur->has_host() &&
           cur->device_lock_ref == 0 && cur->host_lock_ref == 0) {
        RadixNode* par = cur->parent;
        int32_t key_tok = cur->tokens[0];
        par->children.erase(key_tok);
        cur = par;
    }
}

int PagedKVCacheManager::evict_device_lru(int needed) {
    int freed = 0;
    // Drain any already-completed async write-through/load-back acks first so their locks are released!
    writing_check_locked(/*blocking=*/false);
    loading_check_locked(/*blocking=*/false);

    auto colder_victim = [](const RadixNode* cand, const RadixNode* best) {
        if (!best) return true;
        if (cand->hit_count != best->hit_count) return cand->hit_count < best->hit_count;
        return cand->last_access_tick < best->last_access_tick;
    };
    while (freed < needed) {
        RadixNode* best_backed_dleaf = nullptr;
        RadixNode* best_any_dleaf = nullptr;
        std::vector<RadixNode*> stack;
        for (auto& [_, c] : root_->children) stack.push_back(c.get());
        for (auto& [_, sr] : salted_roots_) {
            for (auto& [_, c] : sr->children) stack.push_back(c.get());
        }
        while (!stack.empty()) {
            RadixNode* n = stack.back();
            stack.pop_back();
            if (is_device_leaf(n) && n->device_lock_ref == 0 && n->write_through_pending_id == 0) {
                if (colder_victim(n, best_any_dleaf)) {
                    best_any_dleaf = n;
                }
                if (n->has_host() && colder_victim(n, best_backed_dleaf)) {
                    best_backed_dleaf = n;
                }
            }
            for (auto& [_, c] : n->children) stack.push_back(c.get());
        }
        // Prefer an already RAM-mirrored cold D-leaf for instant O(1) zero-stall demotion when its
        // popularity is not strictly hotter than the coldest unbacked leaf (or always under WriteBack
        // so eviction never blocks on synchronous D2H when a mirrored runway exists!).
        RadixNode* best_dleaf = best_any_dleaf;
        if (best_backed_dleaf &&
            (write_policy_ == HiCacheWritePolicy::WriteBack ||
             !best_any_dleaf ||
             best_backed_dleaf->hit_count <= best_any_dleaf->hit_count)) {
            best_dleaf = best_backed_dleaf;
        }
        if (!best_dleaf) {
            // If write-throughs/load-backs are pinning otherwise-evictable leaves, sync once and retry!
            if (!ack_write_queue_.empty() || !ack_load_queue_.empty()) {
                writing_check_locked(/*blocking=*/true);
                loading_check_locked(/*blocking=*/true);
                continue;
            }
            break;
        }

        if (best_dleaf->has_host()) {
            // Instant O(1) demote: already mirrored in CPU Host L2 -> free GPU slots immediately, keep H-leaf!
            demote_device_leaf(best_dleaf, freed);
        } else if (write_policy_ == HiCacheWritePolicy::WriteBack && host_cache_enabled()) {
            // Emergency fallback only when a sudden spike outran the proactive mirrored runway:
            // backup D-leaf -> Host L2 right now, wait for D2H, then demote!
            if (execute_node_backup_d2h(best_dleaf, /*is_write_back=*/true)) {
                writing_check_locked(/*blocking=*/true);
                demote_device_leaf(best_dleaf, freed);
            } else {
                // Host pool completely locked/full -> fallback drop_subtree_no_host so GPU eviction makes progress
                delete_unbacked_leaf_and_prune(best_dleaf, freed);
            }
        } else {
            // Unbacked leaf under write_through / write_through_selective -> delete from tree!
            delete_unbacked_leaf_and_prune(best_dleaf, freed);
        }
    }
    return freed;
}

std::vector<int32_t> PagedKVCacheManager::alloc_raw(int count) {
    if (count <= 0) return {};
    if (static_cast<int>(free_.size()) < count) {
        evict_device_lru(count - static_cast<int>(free_.size()));
    }
    if (static_cast<int>(free_.size()) < count) {
        throw std::runtime_error("KV pool exhausted");
    }
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        int32_t s = free_.back();
        free_.pop_back();
        in_free_set_[static_cast<size_t>(s)] = 0;
        inc_slot_ref(s);
        out.push_back(s);
    }
    return out;
}

// ============================================================================
// Furnace-Modeled Unified Admission (L1 Match + L2 Layer-Wise Load-Back + State)
// ============================================================================

RequestCacheAllocation PagedKVCacheManager::allocate_hybrid_for_request(
    const std::string& request_id,
    const std::vector<int32_t>& prompt_token_ids,
    int reserve_extra,
    bool allow_prefix_cache,
    const std::string& cache_salt) {
    RequestCacheAllocation alloc;
    const size_t prompt_len = prompt_token_ids.size();
    const size_t max_match = (prompt_len > 1) ? (prompt_len - 1) : 0;

    int target_joint_len = 0;
    bool swa_exact_ckpt_hit = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        SlotAtomicSync slot_sync{*this};
        if (kv_backend_) {
            writing_check_locked(/*blocking=*/false);
            loading_check_locked(/*blocking=*/false);
        }
        RadixNode* salt_root = get_salt_root_locked(cache_salt, /*create=*/false);
        DualMatch dm;
        if (allow_prefix_cache && enable_prefix_cache_ && max_match > 0 && salt_root != nullptr) {
            prefix_queries_tokens_ += static_cast<int64_t>(max_match);
            dm = match_prefix_dual(prompt_token_ids, max_match, /*allow_host_tier=*/true, salt_root);
        }
        // Tandem State alignment:
        // - For true recurrent/SSM models (`has_recurrent_state && !swa_ring_decoupled`), clamp matched
        //   prefix strictly to deepest cached Markov state checkpoint `P_joint <= dm.total_matched_tokens`.
        // - For decoupled SWA-128 circular ring models (`swa_ring_decoupled`), check if an exact SWA ring
        //   checkpoint matches `dm.total_matched_tokens`; if so, restore it with 0 recomputation!
        //   Otherwise (arbitrary mid-prefix split!), STILL keep Full-Attn KV prefix hit by rolling back
        //   `prefill_cursor` by `sliding_window` tokens (`P_joint = max(0, dm.total_matched_tokens - W)`)
        //   so the last `W` tokens re-populate the fresh SWA circular ring cleanly!
        target_joint_len = dm.total_matched_tokens;
        if (state_mgr_ && state_mgr_->enabled()) {
            if (allow_prefix_cache && dm.total_matched_tokens > 0) {
                int ckpt_len = state_mgr_->longest_cached_checkpoint_len(
                    prompt_token_ids, dm.total_matched_tokens);
                if (spec_.swa_ring_decoupled) {
                    if (spec_.swa_ring_require_exact_ckpt) {
                        target_joint_len = ckpt_len;
                        swa_exact_ckpt_hit = (ckpt_len > 0);
                    } else {
                        int swa_w = std::max(0, spec_.sliding_window);
                        int fallback_len = std::max(0, dm.total_matched_tokens - swa_w);
                        if (ckpt_len >= fallback_len && ckpt_len > 0) {
                            target_joint_len = ckpt_len;
                            swa_exact_ckpt_hit = true;
                        } else {
                            target_joint_len = fallback_len;
                        }
                    }
                } else {
                    target_joint_len = ckpt_len;
                }
            } else {
                target_joint_len = 0;
            }
        }

        // Re-walk if state alignment shortened the matched prefix so node splits & locks are exact
        if (target_joint_len < dm.total_matched_tokens) {
            dm = (target_joint_len > 0 && salt_root != nullptr)
                     ? match_prefix_dual(prompt_token_ids, static_cast<size_t>(target_joint_len), true, salt_root)
                     : DualMatch{};
        }
        // Pin matched device-resident nodes first so GPU eviction during load-back cannot evict them!
        std::vector<RadixNode*> host_only_nodes;
        int host_tokens_to_load = 0;
        for (RadixNode* n : dm.path_nodes) {
            n->device_lock_ref += 1;
            n->hit_count += 1;
            if (!n->has_device() && n->has_host()) {
                host_only_nodes.push_back(n);
                host_tokens_to_load += static_cast<int>(n->host_slots.size());
            }
        }
        // Pin host_lock_ref across the entire matched path before alloc_raw() so WriteBack
        // eviction triggered during load_back can NEVER reclaim or prune any host-backed node we need!
        if (!host_only_nodes.empty()) {
            for (RadixNode* n : dm.path_nodes) {
                n->host_lock_ref += 1;
            }
        }

        // Execute Furnace `load_back` for any matched CPU L2 host-only nodes!
        if (!host_only_nodes.empty() && host_cache_enabled()) {
            // Check no conflicting in-flight load-back on any node in chain
            bool conflict = false;
            for (RadixNode* n : host_only_nodes) {
                if (n->load_back_pending_id != 0) {
                    conflict = true;
                    break;
                }
            }
            std::vector<int32_t> load_gpu_slots;
            std::vector<int32_t> load_host_slots;
            if (!conflict) {
                // Allocate GPU L1 slots for all promoted L2 nodes in one coalesced batch!
                load_host_slots.reserve(static_cast<size_t>(host_tokens_to_load));
                try {
                    load_gpu_slots = alloc_raw(host_tokens_to_load);
                } catch (...) {
                    load_gpu_slots.clear();
                }
            }
            // Release temporary host_lock_ref held across alloc_raw() (OngoingLoadBack pins dm.path_nodes below!)
            for (RadixNode* n : dm.path_nodes) {
                n->host_lock_ref = std::max(0, n->host_lock_ref - 1);
            }
            if (!conflict && static_cast<int>(load_gpu_slots.size()) == host_tokens_to_load) {
                    // Release alloc_raw's temporary active-req ref; we'll add clean active-req + tree refs below
                    for (int32_t s : load_gpu_slots) dec_slot_ref(s);

                    uint64_t op_id = next_op_id_++;
                    size_t off = 0;
                    for (RadixNode* n : host_only_nodes) {
                        size_t len = n->host_slots.size();
                        n->device_slots.assign(
                            load_gpu_slots.begin() + static_cast<ptrdiff_t>(off),
                            load_gpu_slots.begin() + static_cast<ptrdiff_t>(off + len));
                        for (int32_t s : n->device_slots) {
                            if (s > 0 && s < num_slots_) tree_slot_refcount_[static_cast<size_t>(s)] += 1;
                        }
                        n->load_back_pending_id = op_id;
                        load_host_slots.insert(load_host_slots.end(), n->host_slots.begin(), n->host_slots.end());
                        off += len;
                    }

                    // Pin device + host lock refs along loaded path until async H2D finishes (Furnace `_OngoingLoadBack`)
                    for (RadixNode* n : dm.path_nodes) {
                        n->device_lock_ref += 1;
                        n->host_lock_ref += 1;
                    }

                    // Submit Furnace layer-wise overlapped H2D DMA (returns LayerTransferHandle immediately!)
                    LayerTransferHandle h = kv_backend_->submit_h2d_layerwise_async(
                        load_host_slots.data(), load_gpu_slots.data(), host_tokens_to_load);

                    OngoingLoadBack lb;
                    lb.op_id = op_id;
                    lb.handle = h;
                    lb.loaded_nodes = host_only_nodes;
                    lb.locked_path = dm.path_nodes;
                    lb.num_tokens = host_tokens_to_load;
                    ack_load_queue_.push_back(std::move(lb));

                    alloc.kv_load_handle = h;
                    alloc.cpu_restored_prefix_len = host_tokens_to_load;
                    load_back_tokens_ += host_tokens_to_load;
                } else {
                    // Could not allocate GPU slots for host tail -> truncate back to GPU-only prefix
                    while (!dm.path_nodes.empty() && !dm.path_nodes.back()->has_device()) {
                        dm.path_nodes.back()->device_lock_ref =
                            std::max(0, dm.path_nodes.back()->device_lock_ref - 1);
                        dm.total_matched_tokens -= static_cast<int>(dm.path_nodes.back()->tokens.size());
                        dm.path_nodes.pop_back();
                    }
                    target_joint_len = dm.total_matched_tokens;
                }
        }

        // Collect all GPU KV slots for the matched (L1 + promoted L2) prefix
        std::vector<int32_t> matched_gpu_slots;
        matched_gpu_slots.reserve(static_cast<size_t>(dm.total_matched_tokens));
        for (RadixNode* n : dm.path_nodes) {
            for (int32_t s : n->device_slots) {
                matched_gpu_slots.push_back(s);
                inc_slot_ref(s);
            }
        }

        // Also check if a GPU L1 hit crossed Furnace's `write_through_selective` hit threshold!
        if (!dm.path_nodes.empty() && write_policy_ == HiCacheWritePolicy::WriteThroughSelective) {
            maybe_trigger_backup_chain(dm.path_nodes.back());
        }

        int cached_total = static_cast<int>(matched_gpu_slots.size());
        int uncached_n = static_cast<int>(prompt_len) - cached_total + reserve_extra;
        std::vector<int32_t> fresh;
        try {
            fresh = alloc_raw(uncached_n);
        } catch (...) {
            for (int32_t s : matched_gpu_slots) dec_slot_ref(s);
            for (RadixNode* n : dm.path_nodes) {
                n->device_lock_ref = std::max(0, n->device_lock_ref - 1);
            }
            throw;
        }
        std::vector<int32_t> all = std::move(matched_gpu_slots);
        all.insert(all.end(), fresh.begin(), fresh.end());

        active_reqs_[request_id] = all;
        if (!dm.path_nodes.empty()) pinned_nodes_[request_id] = std::move(dm.path_nodes);
        prefix_hits_tokens_ += static_cast<int64_t>(cached_total);

        alloc.kv_slots = std::move(all);
        alloc.cached_prefix_len = cached_total;
        alloc.gpu_cached_prefix_len = cached_total - alloc.cpu_restored_prefix_len;
    }

    // Acquire tandem recurrent/hybrid GPU state slot (COW GPU or async CPU H2D!)
    // In decoupled SWA-ring mode when falling back to tail-W re-prefill (no exact checkpoint),
    // acquire a fresh SWA ring slot (`target_prefix_len = 0`) while keeping the Full-Attn KV hit!
    if (state_mgr_ && state_mgr_->enabled()) {
        int state_target = (spec_.swa_ring_decoupled && !swa_exact_ckpt_hit) ? 0 : alloc.cached_prefix_len;
        alloc.state = state_mgr_->acquire_for_request(request_id, prompt_token_ids, state_target);
    }

    return alloc;
}

void PagedKVCacheManager::wait_allocation_ready(RequestCacheAllocation& alloc) {
    if (alloc.kv_load_handle.fence_id != 0 && kv_backend_) {
        kv_backend_->sync_h2d(alloc.kv_load_handle);
        alloc.kv_load_handle = LayerTransferHandle{};
        std::lock_guard<std::mutex> lk(mu_);
        SlotAtomicSync slot_sync{*this};
        loading_check_locked(/*blocking=*/false);
    }
    if (state_mgr_ && state_mgr_->enabled()) {
        state_mgr_->wait_restore(alloc.state);
    }
}

bool PagedKVCacheManager::poll_allocation_ready(RequestCacheAllocation& alloc) {
    bool kv_ready = true;
    if (alloc.kv_load_handle.fence_id != 0 && kv_backend_) {
        if (kv_backend_->poll_h2d_done(alloc.kv_load_handle)) {
            alloc.kv_load_handle = LayerTransferHandle{};
            std::lock_guard<std::mutex> lk(mu_);
            SlotAtomicSync slot_sync{*this};
            loading_check_locked(/*blocking=*/false);
        } else {
            kv_ready = false;
        }
    }
    bool state_ready = true;
    if (state_mgr_ && state_mgr_->enabled()) {
        if (alloc.state.pending_h2d_ack != 0 || alloc.state.restored_hash != 0) {
            state_ready = state_mgr_->poll_restore(alloc.state);
        }
    }
    return kv_ready && state_ready;
}

std::pair<std::vector<int32_t>, int> PagedKVCacheManager::allocate_for_request(
    const std::string& request_id,
    const std::vector<int32_t>& prompt_token_ids,
    int reserve_extra,
    bool allow_prefix_cache,
    const std::string& cache_salt) {
    auto alloc = allocate_hybrid_for_request(request_id, prompt_token_ids, reserve_extra, allow_prefix_cache, cache_salt);
    wait_allocation_ready(alloc);
    return {std::move(alloc.kv_slots), alloc.cached_prefix_len};
}

std::vector<int32_t> PagedKVCacheManager::extend_request(const std::string& request_id, int extra_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    SlotAtomicSync slot_sync{*this};
    auto fresh = alloc_raw(extra_tokens);
    auto& dst = active_reqs_[request_id];
    dst.insert(dst.end(), fresh.begin(), fresh.end());
    return fresh;
}

int PagedKVCacheManager::trim_expired_swa_slots(
    const std::string& request_id,
    std::vector<int32_t>& req_slots,
    int active_seq_len,
    int safety_margin) {
    // Only reclaim expired KV slots when NO full-attention layers exist (pure-SWA or SWA+State hybrid)!
    if (spec_.has_full_attention || !spec_.has_sliding_window || spec_.sliding_window <= 0) {
        return 0;
    }
    int expire_before = active_seq_len - spec_.sliding_window - std::max(0, safety_margin);
    if (expire_before <= 0) return 0;

    std::lock_guard<std::mutex> lk(mu_);
    SlotAtomicSync slot_sync{*this};
    auto ait = active_reqs_.find(request_id);
    if (ait == active_reqs_.end()) return 0;

    int limit = std::min<int>(expire_before, static_cast<int>(std::min(req_slots.size(), ait->second.size())));
    int reclaimed = 0;
    for (int i = 0; i < limit; ++i) {
        int32_t s = ait->second[i];
        if (s <= 0) continue;
        ait->second[i] = 0;
        req_slots[i] = 0;
        dec_slot_ref(s);
        const size_t idx = static_cast<size_t>(s);
        if (s > 0 && s < num_slots_ && slot_refcount_[idx] == 0 && tree_slot_refcount_[idx] == 0 && !in_free_set_[idx]) {
            in_free_set_[idx] = 1;
            free_.push_back(s);
            ++reclaimed;
            ++swa_reclaimed_slots_;
        }
    }
    return reclaimed;
}

bool PagedKVCacheManager::checkpoint_request_state(
    const std::string& request_id,
    const std::vector<int32_t>& committed_tokens,
    int prefix_len) {
    if (!state_mgr_ || !state_mgr_->enabled()) return false;
    return state_mgr_->save_checkpoint(request_id, committed_tokens, prefix_len);
}

PagedKVCacheManager::RadixNode* PagedKVCacheManager::insert_radix(
    const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots, size_t count, RadixNode* start_root) {
    if (!enable_prefix_cache_ || count == 0) return nullptr;

    // Pure-SWA models with trimmed/null slots cannot cache positions whose KV slot was reclaimed (0)
    size_t valid_count = count;
    for (size_t i = 0; i < count; ++i) {
        if (slots[i] <= 0) {
            valid_count = i;
            break;
        }
    }
    if (valid_count == 0) return nullptr;

    RadixNode* node = start_root ? start_root : root_.get();
    size_t pos = 0;
    while (pos < valid_count) {
        int32_t tok = tokens[pos];
        auto it = node->children.find(tok);
        if (it == node->children.end()) {
            std::unique_ptr<RadixNode> leaf(make_node());
            leaf->tokens.assign(tokens.begin() + static_cast<ptrdiff_t>(pos),
                                tokens.begin() + static_cast<ptrdiff_t>(valid_count));
            leaf->device_slots.assign(slots.begin() + static_cast<ptrdiff_t>(pos),
                                      slots.begin() + static_cast<ptrdiff_t>(valid_count));
            leaf->parent = node;
            leaf->hit_count = 1;
            for (int32_t s : leaf->device_slots) {
                if (s > 0 && s < num_slots_) tree_slot_refcount_[static_cast<size_t>(s)] += 1;
            }
            RadixNode* raw = leaf.get();
            node->children[tok] = std::move(leaf);
            return raw;
        }
        RadixNode* child = it->second.get();
        size_t lim = std::min(child->tokens.size(), valid_count - pos);
        size_t k = 0;
        while (k < lim && child->tokens[k] == tokens[pos + k]) ++k;
        if (k < child->tokens.size()) {
            child = split_node(child, k);
        }
        // Furnace `_unevict_node_on_insert`: if an existing host-only node was recomputed, restore its GPU slots!
        if (!child->has_device()) {
            child->device_slots.assign(slots.begin() + static_cast<ptrdiff_t>(pos),
                                       slots.begin() + static_cast<ptrdiff_t>(pos + k));
            for (int32_t s : child->device_slots) {
                if (s > 0 && s < num_slots_) tree_slot_refcount_[static_cast<size_t>(s)] += 1;
            }
        }
        child->hit_count += 1;
        child->last_access_tick = access_clock_++;
        pos += k;
        node = child;
    }
    return node;
}

void PagedKVCacheManager::release_request(
    const std::string& request_id,
    const std::vector<int32_t>* committed_token_ids,
    bool cache_prefix,
    const std::string& cache_salt) {
    if (state_mgr_ && state_mgr_->enabled()) {
        state_mgr_->release_request(request_id, committed_token_ids, cache_prefix);
    }

    std::lock_guard<std::mutex> lk(mu_);
    SlotAtomicSync slot_sync{*this};
    if (!pinned_nodes_.empty()) {
        auto pit = pinned_nodes_.find(request_id);
        if (pit != pinned_nodes_.end()) {
            for (RadixNode* n : pit->second) {
                n->device_lock_ref = std::max(0, n->device_lock_ref - 1);
                n->last_access_tick = access_clock_++;
            }
            pinned_nodes_.erase(pit);
        }
    }
    auto ait = active_reqs_.find(request_id);
    if (ait == active_reqs_.end()) return;
    std::vector<int32_t> slots = std::move(ait->second);
    active_reqs_.erase(ait);

    for (int32_t s : slots) dec_slot_ref(s);

    if (cache_prefix && enable_prefix_cache_ && committed_token_ids && !committed_token_ids->empty()) {
        size_t keep = std::min(committed_token_ids->size(), slots.size());
        // Furnace page-aligned insert for HiCache stability when host pool is enabled
        // (preserve exact tail when swa_ring_require_exact_ckpt is set so the final SWA ring checkpoint is never orphaned).
        if (host_cache_enabled() && spec_.page_size > 1 && !spec_.swa_ring_require_exact_ckpt) {
            size_t aligned = (keep / static_cast<size_t>(spec_.page_size)) * static_cast<size_t>(spec_.page_size);
            if (aligned > 0) keep = aligned;
        }
        RadixNode* salt_root = get_salt_root_locked(cache_salt, /*create=*/true);
        RadixNode* leaf = insert_radix(*committed_token_ids, slots, keep, salt_root);
        if (leaf) {
            // Furnace `BackupKV` write-through / write-through-selective trigger!
            maybe_trigger_backup_chain(leaf);
        }
    }

    for (int32_t s : slots) {
        maybe_return_slot_locked(s);
    }
}

void PagedKVCacheManager::check_hicache_events() {
    if (!kv_backend_ && !state_mgr_) return;
    if (kv_backend_) {
        std::lock_guard<std::mutex> lk(mu_);
        SlotAtomicSync slot_sync{*this};
        writing_check_locked(/*blocking=*/false);
        loading_check_locked(/*blocking=*/false);
        proactive_backup_cold_tail_locked();
    }
    if (state_mgr_) {
        state_mgr_->check_events(/*blocking=*/false);
    }
}

void PagedKVCacheManager::flush_async_offloads() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        SlotAtomicSync slot_sync{*this};
        writing_check_locked(/*blocking=*/true);
        loading_check_locked(/*blocking=*/true);
    }
    if (state_mgr_) {
        state_mgr_->check_events(/*blocking=*/true);
    }
}

int PagedKVCacheManager::clear_prefix_cache() {
    int freed_gpu = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        SlotAtomicSync slot_sync{*this};
        writing_check_locked(/*blocking=*/true);
        loading_check_locked(/*blocking=*/true);

        auto evict_tree = [&](RadixNode* r) {
            bool progress = true;
            while (progress) {
                progress = false;
                std::vector<RadixNode*> leaves;
                std::vector<RadixNode*> stack;
                for (auto& [_, c] : r->children) stack.push_back(c.get());
                while (!stack.empty()) {
                    RadixNode* n = stack.back();
                    stack.pop_back();
                    if (n->children.empty() && n->device_lock_ref == 0 && n->host_lock_ref == 0 &&
                        n->write_through_pending_id == 0 && n->load_back_pending_id == 0) {
                        leaves.push_back(n);
                    } else {
                        for (auto& [_, c] : n->children) stack.push_back(c.get());
                    }
                }
                for (RadixNode* leaf : leaves) {
                    if (leaf->has_host() && host_alloc_) {
                        host_alloc_->free(leaf->host_slots);
                        leaf->host_slots.clear();
                    }
                    delete_unbacked_leaf_and_prune(leaf, freed_gpu);
                    progress = true;
                }
            }
        };
        evict_tree(root_.get());
        for (auto it = salted_roots_.begin(); it != salted_roots_.end(); ) {
            evict_tree(it->second.get());
            if (it->second->children.empty()) it = salted_roots_.erase(it);
            else ++it;
        }
    }
    if (state_mgr_) {
        (void)state_mgr_->clear_cache();
    }
    return freed_gpu;
}

KVCacheStats PagedKVCacheManager::stats() const {
    KVCacheStats st;
    {
        std::lock_guard<std::mutex> lk(mu_);
        st.total_slots = num_slots_ - 1;
        st.free_slots = static_cast<int>(free_.size());
        st.active_slots = active_slot_count_;
        st.cached_evictable_slots = count_evictable_rec(root_.get());
        for (const auto& [_, sr] : salted_roots_) {
            st.cached_evictable_slots += count_evictable_rec(sr.get());
        }
        st.swa_reclaimed_slots = static_cast<int>(swa_reclaimed_slots_);
        st.swa_ring_decoupled = spec_.swa_ring_decoupled;
        st.swa_ring_stride = spec_.swa_ring_decoupled ? spec_.swa_ring_stride : 0;
        st.prefix_hit_rate = prefix_queries_tokens_ > 0
                                 ? static_cast<double>(prefix_hits_tokens_) / static_cast<double>(prefix_queries_tokens_)
                                 : 0.0;

        st.cpu_cache.enabled = host_cache_enabled();
        st.cpu_cache.write_policy = write_policy_str(write_policy_);
        st.cpu_cache.write_through_threshold = write_through_threshold_;
        if (host_alloc_) {
            const size_t bps = spec_.total_kv_bytes_per_slot();
            st.cpu_cache.total_host_slots = host_alloc_->total_slots();
            st.cpu_cache.used_host_slots = host_alloc_->used_slots();
            st.cpu_cache.free_host_slots = host_alloc_->available_slots();
            st.cpu_cache.capacity_bytes = static_cast<size_t>(host_alloc_->total_slots()) * bps;
            st.cpu_cache.used_bytes = static_cast<size_t>(host_alloc_->used_slots()) * bps;
        }
        st.cpu_cache.ongoing_write_throughs = static_cast<int>(ack_write_queue_.size());
        st.cpu_cache.ongoing_load_backs = static_cast<int>(ack_load_queue_.size());
        st.cpu_cache.host_duplicate_nodes = count_host_duplicates_rec(root_.get());
        st.cpu_cache.write_through_tokens = write_through_tokens_;
        st.cpu_cache.write_back_demoted_tokens = write_back_demoted_tokens_;
        st.cpu_cache.load_back_tokens = load_back_tokens_;
        st.cpu_cache.host_evicted_tokens = host_evicted_tokens_;
        st.cpu_cache.duplicate_reclaimed_tokens = duplicate_reclaimed_tokens_;
    }
    if (state_mgr_) st.state_cache = state_mgr_->stats();
    return st;
}

}  // namespace laminar
