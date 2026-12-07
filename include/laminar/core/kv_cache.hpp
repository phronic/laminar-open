// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace laminar {

// ============================================================================
// Furnace-Modeled HiCache Write Policy & Generic Hybrid Cache Specification
// ============================================================================

/// Exact mirror of Furnace's `HiCacheController` write policies:
/// - WriteThrough: immediately backup every committed node D->H (threshold = 1).
/// - WriteThroughSelective (Furnace default): track `hit_count` per radix node;
///   only offload D->H once `hit_count >= write_through_threshold` (default 2),
///   eliminating PCIe bandwidth waste on one-shot prompts!
/// - WriteBack: defer D->H backup until GPU eviction pressure hits a D-leaf,
///   then demote D-leaf -> H-leaf (freeing GPU slots while preserving host slots),
///   with lazy duplicate host-copy reclamation under host pressure!
enum class HiCacheWritePolicy {
    WriteThrough,
    WriteThroughSelective,
    WriteBack,
};

inline const char* write_policy_str(HiCacheWritePolicy p) {
    switch (p) {
        case HiCacheWritePolicy::WriteThrough: return "write_through";
        case HiCacheWritePolicy::WriteThroughSelective: return "write_through_selective";
        case HiCacheWritePolicy::WriteBack: return "write_back";
    }
    return "write_through_selective";
}

inline HiCacheWritePolicy parse_write_policy(const std::string& s) {
    if (s == "write_through") return HiCacheWritePolicy::WriteThrough;
    if (s == "write_back") return HiCacheWritePolicy::WriteBack;
    return HiCacheWritePolicy::WriteThroughSelective;
}

/// Describes one KV slab group managed by a ModelPackage (e.g. Full-Attn layers,
/// SWA layers with window W, or DFlash draft KV layers).
struct KVSlabGroupSpec {
    std::string name;                  // e.g. "full_attn", "swa_128", "dflash_ctx"
    int num_layers = 0;                // Number of layers in this slab group
    size_t bytes_per_slot_total = 0;   // Total serialized bytes per token slot across all layers & shards
    int sliding_window = -1;           // <= 0 for full attention, > 0 for sliding window size W
};

/// Describes the recurrent/linear/conv state footprint for hybrid models
/// (e.g. Mamba/SSM, DeltaNet/KDA, RWKV, Linear Attention) managed in tandem with KV.
struct StateGroupSpec {
    std::string name;                  // e.g. "deltanet_ssm", "mamba_conv_ssm", "rwkv_wkv"
    int num_layers = 0;                // Number of recurrent/stateful layers
    size_t bytes_per_state_total = 0;  // Serialized bytes per checkpoint snapshot across all layers & shards
    int checkpoint_stride = 64;        // Checkpoint state every N tokens (page-aligned recommended)
};

/// Full cache layout specification advertised by a ModelPackage.
struct ModelCacheSpec {
    int page_size = 16;                // Block/page granularity for Host Pool & prefix sharing
    int num_transfer_layers = 48;      // Total logical layers for Furnace LayerDoneCounter H2D overlap
    int sliding_window = -1;           // Effective sliding window (<= 0 if pure full attention)
    bool has_full_attention = true;
    bool has_sliding_window = false;
    bool has_recurrent_state = false;
    bool swa_ring_decoupled = false;   // SWA layers use fixed per-request circular ring (decoupled from kv_pool_tokens)
    bool swa_ring_require_exact_ckpt = false; // Require exact SWA ring checkpoint on hit (no approximate -W rollback)
    int swa_ring_stride = 256;         // Slots per request in SWA circular ring (>= sliding_window + 32)
    std::vector<KVSlabGroupSpec> kv_groups;
    std::vector<StateGroupSpec> state_groups;

    size_t total_kv_bytes_per_slot() const {
        size_t s = 0;
        for (const auto& g : kv_groups) s += g.bytes_per_slot_total;
        return s;
    }
    size_t total_kv_bytes_per_page() const {
        return total_kv_bytes_per_slot() * static_cast<size_t>(page_size);
    }
    size_t total_state_bytes() const {
        size_t s = 0;
        for (const auto& g : state_groups) s += g.bytes_per_state_total;
        return s;
    }
};

// ============================================================================
// Furnace-Modeled Layer-Wise Transfer Counter (Zero-Stall H2D Compute Overlap)
// ============================================================================

/// Mirrors Furnace's `LayerDoneCounter` (3-slot ring of per-layer completion events):
/// While the dedicated H2D DMA stream copies layer `L` from pinned Host KV pool -> GPU,
/// the compute stream calls `wait_layer_ready(consumer_idx, L)` right before layer `L`
/// attention runs — so layer `L+1..N-1` H2D transfers overlap completely with layer `0..L`
/// GPU compute!
struct LayerTransferHandle {
    int consumer_id = -1;     // Ring slot index (0..2), or -1 when no H2D load is active
    uint64_t fence_id = 0;    // Backend completion fence for full-transfer ack polling
};

// ============================================================================
// Device-Agnostic Transfer Hooks (Modeled on Furnace L2TransferEngine + HostPool)
// ============================================================================

/// Furnace-modeled GPU <-> Pinned Host Pool transfer backend (`L2TransferEngine` analog).
///
/// Key Furnace properties:
/// - **Pre-allocated page-aligned pinned Host KV Pool** (`host_pool_init` / `host_pool_destroy`):
///   Slots live in a contiguous pinned host slab indexed by `host_slot_id`, eliminating
///   per-block `hipHostMalloc` fragmentation and enabling coalesced layer-wise DMA!
/// - **Dedicated non-blocking D2H and H2D streams** (`device_to_host_stream`, `host_to_device_stream`):
///   - `submit_d2h_async`: records compute-stream start event, submits ALL-layer D2H on
///     `d2h_stream`, records completion event -> returns `ack_id` immediately (zero CPU stall!).
///   - `submit_h2d_layerwise_async`: submits PER-layer H2D on `h2d_stream`, recording a
///     per-layer `hipEvent_t` after each layer `0..num_layers-1` so compute stream can
///     `wait_layer_h2d_on_compute(handle, layer_id)` with ZERO host blocking!
///   - `poll_transfer_done(ack_id)`: non-blocking `hipEventQuery()` used by Furnace-style
///     `check_hicache_events()` (`writing_check` / `loading_check`) every scheduler step!
class KVTransferBackend {
public:
    virtual ~KVTransferBackend() = default;

    /// Allocate/free page-locked (pinned) host memory.
    virtual void* alloc_pinned(size_t bytes);
    virtual void free_pinned(void* ptr);

    /// Initialize contiguous pinned host KV pool holding `total_host_slots` token slots.
    /// Default implementation uses `alloc_pinned(total_host_slots * bytes_per_slot)`.
    virtual bool init_host_pool(int total_host_slots, size_t bytes_per_slot);
    virtual void destroy_host_pool();

    /// Submit non-blocking D2H backup: `gpu_slots[0..count-1]` -> `host_slots[0..count-1]`.
    /// Records event on compute stream first so D2H never races in-flight compute writes.
    /// Returns non-zero `ack_id` for `poll_d2h_done()` / `sync_d2h()`, or 0 on failure.
    virtual uint64_t submit_d2h_async(const int32_t* gpu_slots,
                                      const int32_t* host_slots,
                                      int count) = 0;

    /// Non-blocking query (`hipEventQuery`) whether D2H `ack_id` finished on GPU/DMA engine.
    virtual bool poll_d2h_done(uint64_t ack_id) = 0;

    /// Blocking sync on D2H `ack_id` (used by `write_back` eviction and flush).
    virtual void sync_d2h(uint64_t ack_id) = 0;

    /// Submit non-blocking layer-wise H2D load-back: `host_slots[0..count-1]` -> `gpu_slots[0..count-1]`.
    /// Records per-layer events so compute stream can overlap layer `L` compute with layer `L+1..` DMA!
    virtual LayerTransferHandle submit_h2d_layerwise_async(const int32_t* host_slots,
                                                           const int32_t* gpu_slots,
                                                           int count) = 0;

    /// Enqueue GPU-side `hipStreamWaitEvent(compute_stream, load_events[layer_id])` — ZERO host stall!
    /// Called by `ModelPackage` right before attention on layer `layer_id`.
    virtual void wait_layer_h2d_on_compute(const LayerTransferHandle& handle, int layer_id) = 0;
    /// Per-rank variant for parallel_ranks() loops (avoids cross-thread hipSetDevice races!).
    virtual void wait_layer_h2d_on_rank(const LayerTransferHandle& handle, int layer_id, int rank) {
        if (rank == 0) wait_layer_h2d_on_compute(handle, layer_id);
    }

    /// Non-blocking query whether entire H2D `handle` finished (used by `loading_check()`).
    virtual bool poll_h2d_done(const LayerTransferHandle& handle) = 0;

    /// Blocking host sync for full H2D `handle` (fallback when model doesn't use per-layer waits).
    virtual void sync_h2d(const LayerTransferHandle& handle) = 0;

protected:
    void* default_host_pool_ = nullptr;
    size_t default_slot_bytes_ = 0;
    int default_host_cap_ = 0;
};

/// Device-agnostic state slot & snapshot backend for recurrent/linear/SWA-hybrid models.
/// Mirrors Furnace's `MambaPool` + `MambaPoolHost` (GPU D2D COW + pinned Host D2H/H2D).
class StateTransferBackend {
public:
    virtual ~StateTransferBackend() = default;

    virtual void* alloc_pinned(size_t bytes);
    virtual void free_pinned(void* ptr);

    /// GPU-to-GPU copy-on-write clone of a recurrent state slot (cached checkpoint -> active request slot).
    virtual bool copy_state_d2d(int32_t src_state_slot, int32_t dst_state_slot) = 0;

    /// Zero/reset an active GPU state slot (fresh sequence start).
    virtual bool zero_state_gpu(int32_t state_slot) = 0;

    /// Async GPU -> Host pinned offload of a state slot. Returns non-zero ack_id (or 0 on fail).
    virtual uint64_t submit_state_d2h_async(int32_t src_state_slot, void* host_buf) = 0;
    virtual bool poll_state_d2h_done(uint64_t ack_id) = 0;
    virtual void sync_state_d2h(uint64_t ack_id) = 0;

    /// Async Host pinned -> GPU load-back of a state slot.
    virtual uint64_t submit_state_h2d_async(const void* host_buf, int32_t dst_state_slot) = 0;
    virtual bool poll_state_h2d_done(uint64_t ack_id) = 0;
    virtual void sync_state_h2d(uint64_t ack_id) = 0;
};

// ============================================================================
// Content-Addressed Prefix Hash (Shared across GPU KV, CPU KV & State Caches)
// ============================================================================

uint64_t hash_prefix_block(uint64_t parent_hash, const int32_t* tokens, size_t count);

// ============================================================================
// Furnace-Modeled Contiguous Pinned Host KV Pool Allocator (`HostKVCache` analog)
// ============================================================================

/// Page-aligned slot allocator over the pinned Host KV slab (mirrors Furnace's `HostKVCache`
/// with lazy release batching and O(1) page alloc/free).
class HostKVPoolAllocator {
public:
    HostKVPoolAllocator(int total_host_slots, int page_size);

    int page_size() const { return page_size_; }
    int total_slots() const { return total_slots_; }
    int available_slots() const { return (total_slots_ - next_fresh_) + static_cast<int>(free_slots_.size()); }
    int used_slots() const { return total_slots_ - available_slots(); }

    /// Allocate `count` host slots (returns empty vector if insufficient).
    std::vector<int32_t> alloc(int count);

    /// Return host slots to the pool.
    void free(const std::vector<int32_t>& slots);

private:
    int total_slots_ = 0;
    int page_size_ = 16;
    int next_fresh_ = 0;                 // Lazy bump cursor (O(1) startup even for 500M+ host slots!)
    std::vector<int32_t> free_slots_;    // Recycled slots only (zero startup allocation!)
    std::vector<uint8_t> allocated_;     // Bit-packed or lazily grown allocation tracker for freed slots
};
// ============================================================================
// Separate Tandem State Cache Manager (Hybrid Recurrent / Linear / SWA States)
// ============================================================================

struct StateCacheStats {
    bool enabled = false;
    int gpu_total_slots = 0;
    int gpu_free_slots = 0;
    int gpu_active_slots = 0;
    int gpu_cached_checkpoints = 0;
    int cpu_cached_checkpoints = 0;
    int ongoing_d2h_offloads = 0;
    int64_t gpu_checkpoint_hits = 0;
    int64_t cpu_checkpoint_hits = 0;
    int64_t checkpoint_commits = 0;
    int64_t evictions = 0;
};

/// Result of matching a request's recurrent/linear/hybrid state against the TandemStateCacheManager.
struct StateMatchResult {
    int32_t active_state_slot = -1;  // Allocated mutable GPU state slot (COW'd from checkpoint or zeroed)
    int matched_prefix_len = 0;      // Exact token position whose recurrent state was restored
    bool hit_gpu = false;
    bool hit_cpu = false;
    uint64_t pending_h2d_ack = 0;    // Non-zero when async CPU->GPU state H2D is in flight
    uint64_t restored_hash = 0;      // CPU checkpoint hash pinned until wait_restore()
};

/// Separate, independent State Cache Manager operating in lockstep tandem with
/// `PagedKVCacheManager` for hybrid models (Full-Attn + SWA + Mamba/DeltaNet/KDA/RWKV)!
///
/// Mirrors Furnace's `MambaComponent` semantics as an orthogonal tandem manager:
/// - Copy-on-Write (COW) GPU state fork on prefix match (active request gets its own mutable
///   state slot cloned from the immutable checkpoint slot!).
/// - Non-truncatable Markov checkpoints indexed at exact checkpoint positions (`P = k * stride`
///   and sequence ends), supporting BOTH GPU state pool AND pinned Host CPU state cache.
/// - Furnace-style **event-driven async D2H write-through / write-back** (`check_events()`
///   polls non-blocking `poll_state_d2h_done()` and unpins GPU checkpoint slots on ack!).
/// - Coordinates with `PagedKVCacheManager` during admission to compute the exact deepest
///   joint resumable prefix `P_joint <= min(P_kv, P_state)`.
class TandemStateCacheManager {
public:
    TandemStateCacheManager(int num_gpu_state_slots,
                            size_t state_bytes,
                            size_t cpu_capacity_bytes = 0,
                            int checkpoint_stride = 64,
                            HiCacheWritePolicy write_policy = HiCacheWritePolicy::WriteThroughSelective,
                            int write_through_threshold = 2,
                            std::shared_ptr<StateTransferBackend> backend = nullptr);
    ~TandemStateCacheManager();

    TandemStateCacheManager(const TandemStateCacheManager&) = delete;
    TandemStateCacheManager& operator=(const TandemStateCacheManager&) = delete;

    bool enabled() const { return num_gpu_slots_ > 0; }
    int checkpoint_stride() const { return checkpoint_stride_; }

    /// Probe deepest checkpoint position `P <= max_prefix_len` resident on GPU or CPU.
    int longest_cached_checkpoint_len(const std::vector<int32_t>& prompt_token_ids,
                                      int max_prefix_len) const;

    /// Allocate active mutable GPU state slot via COW (GPU D2D) or async CPU H2D load-back.
    StateMatchResult acquire_for_request(const std::string& request_id,
                                         const std::vector<int32_t>& prompt_token_ids,
                                         int target_prefix_len);

    /// Synchronize any pending async H2D state restore before running GPU compute.
    void wait_restore(StateMatchResult& res);
    /// Non-blocking poll whether an async H2D state restore has completed (unpins CPU slot once ready).
    bool poll_restore(StateMatchResult& res);


    /// Save an immutable GPU checkpoint of `request_id`'s current active state at `prefix_len`.
    /// Respects Furnace `write_policy` (selective hit_count vs immediate write_through vs write_back).
    bool save_checkpoint(const std::string& request_id,
                         const std::vector<int32_t>& committed_tokens,
                         int prefix_len);

    /// Release `request_id`'s active mutable GPU state slot (optionally transferring as final checkpoint).
    void release_request(const std::string& request_id,
                         const std::vector<int32_t>* committed_tokens = nullptr,
                         bool save_final_checkpoint = true);

    /// Furnace-style non-blocking event polling: drains completed D2H state offload acks!
    void check_events(bool blocking = false);

    /// Evict all unlocked cached GPU & CPU state checkpoints (used by `/flush_cache`).
    int clear_cache();

    StateCacheStats stats() const;
private:
    struct GpuStateEntry {
        uint64_t hash = 0;
        int32_t slot = -1;
        int prefix_len = 0;
        int hit_count = 0;
        int pin_count = 0;
        uint64_t pending_d2h_ack = 0;
        std::list<uint64_t>::iterator lru_it;
    };

    struct CpuStateEntry {
        uint64_t hash = 0;
        void* pinned_buf = nullptr;
        int prefix_len = 0;
        int pin_count = 0;
        bool ready = false;
        std::list<uint64_t>::iterator lru_it;
    };

    struct PendingStateWriteAck {
        uint64_t ack_id = 0;
        uint64_t hash = 0;
        void* dst_buf = nullptr;
        int prefix_len = 0;
    };

    int32_t alloc_gpu_slot_locked();
    void* alloc_cpu_buf_locked();
    bool start_state_d2h_locked(GpuStateEntry& entry);
    void proactive_backup_cold_tail_locked();

    int num_gpu_slots_ = 0;
    size_t state_bytes_ = 0;
    size_t cpu_capacity_bytes_ = 0;
    int max_cpu_slots_ = 0;
    int checkpoint_stride_ = 64;
    HiCacheWritePolicy write_policy_ = HiCacheWritePolicy::WriteThroughSelective;
    int write_through_threshold_ = 2;
    std::shared_ptr<StateTransferBackend> backend_;

    mutable std::mutex mu_;
    std::deque<int32_t> free_gpu_slots_;
    std::unordered_map<std::string, int32_t> active_req_slot_;
    std::unordered_map<uint64_t, GpuStateEntry> gpu_ckpts_;
    std::list<uint64_t> gpu_lru_;

    std::unordered_map<uint64_t, CpuStateEntry> cpu_ckpts_;
    std::list<uint64_t> cpu_lru_;
    std::deque<PendingStateWriteAck> ack_write_queue_;

    int64_t gpu_hits_ = 0;
    int64_t cpu_hits_ = 0;
    int64_t commits_ = 0;
    int64_t evictions_ = 0;
    std::unordered_set<int> known_ckpt_lens_;  // Exact lengths where checkpoints were committed (e.g. prompt_len-1, prompt_len)
};

// ============================================================================
// Furnace-Modeled Unified Dual-Tier Radix KV Cache (GPU L1 + Pinned Host L2)
// ============================================================================

struct CpuKVCacheStats {
    bool enabled = false;
    std::string write_policy = "write_through_selective";
    int write_through_threshold = 2;
    size_t capacity_bytes = 0;
    size_t used_bytes = 0;
    int total_host_slots = 0;
    int used_host_slots = 0;
    int free_host_slots = 0;
    int ongoing_write_throughs = 0;
    int ongoing_load_backs = 0;
    int host_duplicate_nodes = 0;
    int64_t write_through_tokens = 0;
    int64_t write_back_demoted_tokens = 0;
    int64_t load_back_tokens = 0;
    int64_t host_evicted_tokens = 0;
    int64_t duplicate_reclaimed_tokens = 0;
};

struct KVCacheStats {
    int total_slots = 0;
    int free_slots = 0;
    int active_slots = 0;
    int cached_evictable_slots = 0;
    int swa_reclaimed_slots = 0;
    bool swa_ring_decoupled = false;
    int swa_ring_stride = 0;
    double prefix_hit_rate = 0.0;
    CpuKVCacheStats cpu_cache;
    StateCacheStats state_cache;
};
struct KVSlotCounts {
    int total_slots = 0;
    int free_slots = 0;
    int active_slots = 0;
};

/// Result of allocating KV (GPU L1 + optional Furnace layer-wise H2D L2 load-back)
/// + optional tandem recurrent/hybrid State for a request.
struct RequestCacheAllocation {
    std::vector<int32_t> kv_slots;            // GPU KV slot table (slot 0 = trimmed pure-SWA outside window)
    int cached_prefix_len = 0;                // Joint valid cached prefix length (GPU + Host load-back + State)
    int gpu_cached_prefix_len = 0;            // Prefix tokens already resident on GPU L1
    int cpu_restored_prefix_len = 0;          // Additional prefix tokens loading H2D from Host L2
    LayerTransferHandle kv_load_handle;       // Per-layer Furnace H2D overlap handle (wait layer L before attn L!)
    StateMatchResult state;                   // Tandem recurrent/hybrid state slot & async H2D handle
};

/// Generic Furnace-Modeled Paged KV Cache Manager:
///
/// Directly models Furnace's `UnifiedRadixCache` + `HiCacheController` + `L2TransferEngine`:
/// 1. **Single Unified Dual-Tier Radix Tree (`device_slots` + `host_slots` on every `RadixNode`)**:
///    - Every radix node holds BOTH GPU `device_slots` (L1) and optional CPU pinned `host_slots` (L2),
///      with independent `device_lock_ref` and `host_lock_ref`, `hit_count`, `write_through_pending_id`,
///      and `load_back_pending_id`!
///    - Zero separate CPU hash-table duplication: concurrent requests sharing any GPU or Host prefix
///      traverse the exact same shared radix nodes (`host_slots` are shared across all readers)!
///    - Demoting a GPU leaf (`device_slots` freed, `host_slots` kept -> H-leaf) preserves the node in
///      the radix tree so future requests seamlessly match through L1 into L2!
/// 2. **Exact Furnace HiCache Write Policies (`write_through` / `write_through_selective` / `write_back`)**:
///    - `WriteThroughSelective` (default): increments `node->hit_count` on match/insert; triggers
///      non-blocking ancestor-first D2H backup (`BackupKV` chain) once `hit_count >= threshold`!
///    - `WriteThrough`: backs up every committed node immediately asynchronously on D2H stream.
///    - `WriteBack`: backs up D-leaves lazily on GPU eviction pressure, demoting D-leaf -> H-leaf,
///      plus Furnace's two-pass `_reclaim_full_host_duplicates()` (reclaims redundant host copies
///      of GPU-resident nodes before evicting host-only H-leaves)!
/// 3. **Furnace Event-Driven Zero-Stall Overlap (`check_hicache_events()` + `LayerTransferHandle`)**:
///    - D2H write-throughs pin `device_lock_ref` + `host_lock_ref` and push an `OngoingWriteThrough`
///      ack onto `ack_write_queue_`; scheduler calls `check_hicache_events()` every step to
///      poll `poll_d2h_done()` and release pins with zero background CPU threads!
///    - H2D load-backs allocate GPU slots, submit **per-layer** H2D transfers (`submit_h2d_layerwise_async`),
///      commit GPU slots onto the demoted radix nodes immediately (so concurrent requests share the
///      promoted GPU slots right away!), and hand a `LayerTransferHandle` to the model so layer `L`
///      compute waits ONLY on layer `L` H2D event while layers `L+1..N-1` DMA in parallel!
/// 4. **SWA Window-Aware Caching & Reclamation** + **Tandem State Cache Manager**:
///    - Hybrid Full+SWA models retain full radix prefix sharing + SWA window bounds (`[P-W, P)`).
///    - Pure-SWA models reclaim expired out-of-window slots (`trim_expired_swa_slots()`).
///    - Hybrid KV+State models negotiate exact joint resumable prefix `P_joint <= min(P_kv, P_state)`
///      with `TandemStateCacheManager`!
class PagedKVCacheManager {
public:
    /// Backward-compatible constructor (pure GPU paged KV cache, no CPU offload or state cache).
    explicit PagedKVCacheManager(int num_slots, bool enable_prefix_cache = true);

    /// Full Furnace-modeled hybrid constructor.
    PagedKVCacheManager(int num_slots,
                        bool enable_prefix_cache,
                        const ModelCacheSpec& spec,
                        size_t cpu_kv_cache_bytes = 0,
                        std::shared_ptr<KVTransferBackend> kv_backend = nullptr,
                        HiCacheWritePolicy write_policy = HiCacheWritePolicy::WriteThroughSelective,
                        int write_through_threshold = 2,
                        int num_gpu_state_slots = 0,
                        size_t cpu_state_cache_bytes = 0,
                        std::shared_ptr<StateTransferBackend> state_backend = nullptr);

    ~PagedKVCacheManager();

    const ModelCacheSpec& spec() const { return spec_; }
    int page_size() const { return spec_.page_size; }
    HiCacheWritePolicy write_policy() const { return write_policy_; }
    int total_usable_slots() const { return num_slots_ - 1; }
    int num_free_slots() const { return static_cast<int>(free_.size()); }
    KVSlotCounts fast_slot_counts() const {
        return {num_slots_ - 1,
                atomic_free_slots_.load(std::memory_order_relaxed),
                atomic_active_slots_.load(std::memory_order_relaxed)};
    }
    int num_cached_slots() const;
    int available_slots() const { return num_free_slots() + num_cached_slots(); }
    bool has_available_slots(int needed) const {
        if (needed <= 0) return true;
        if (atomic_free_slots_.load(std::memory_order_relaxed) >= needed) return true;
        return available_slots() >= needed;
    }
    bool host_cache_enabled() const { return host_alloc_ != nullptr && kv_backend_ != nullptr; }
    KVTransferBackend* kv_backend() const { return kv_backend_.get(); }
    TandemStateCacheManager* state_cache() { return state_mgr_.get(); }
    const TandemStateCacheManager* state_cache() const { return state_mgr_.get(); }

    /// Furnace-modeled hybrid admission:
    /// 1. Walks unified dual-tier radix tree matching GPU L1 (`device_slots`) AND seamlessly
    ///    continuing into CPU Host L2 (`host_slots`) up to `prompt_len - 1`.
    /// 2. If tandem `TandemStateCacheManager` is enabled, negotiates exact joint prefix
    ///    `P_joint <= min(P_kv_l1_l2, P_state)` where both KV and State exist.
    /// 3. If `P_joint` extends into Host L2 nodes, executes Furnace `load_back`: allocates GPU
    ///    slots (evicting GPU leaves if needed), commits them onto the radix nodes (sharing them
    ///    with all subsequent requests!), pins `device_lock_ref` + `host_lock_ref`, and kicks off
    ///    **non-blocking per-layer H2D DMA** returning `LayerTransferHandle`!
    /// 4. Acquires tandem recurrent GPU state slot via COW (GPU) or async H2D (CPU).
    RequestCacheAllocation allocate_hybrid_for_request(
        const std::string& request_id,
        const std::vector<int32_t>& prompt_token_ids,
        int reserve_extra = 0,
        bool allow_prefix_cache = true,
        const std::string& cache_salt = "");

    /// Synchronize full H2D transfer (fallback for callers not using per-layer compute-stream wait).
    void wait_allocation_ready(RequestCacheAllocation& alloc);
    /// Non-blocking poll whether both KV H2D and tandem State H2D restores have completed.
    /// Releases completed pins immediately without stalling the scheduler thread!
    bool poll_allocation_ready(RequestCacheAllocation& alloc);


    /// Simple backward-compatible allocation (synchronously waits if Host load-back occurred).
    std::pair<std::vector<int32_t>, int> allocate_for_request(
        const std::string& request_id,
        const std::vector<int32_t>& prompt_token_ids,
        int reserve_extra = 0,
        bool allow_prefix_cache = true,
        const std::string& cache_salt = "");
    std::vector<int32_t> extend_request(const std::string& request_id, int extra_tokens);

    /// Pure-SWA window reclamation: for models with `!has_full_attention && sliding_window > 0`,
    /// reclaims KV slots strictly older than `active_seq_len - sliding_window - margin`.
    int trim_expired_swa_slots(const std::string& request_id,
                               std::vector<int32_t>& req_slots,
                               int active_seq_len,
                               int safety_margin = 16);

    /// Trigger periodic recurrent state checkpointing in tandem with KV.
    bool checkpoint_request_state(const std::string& request_id,
                                  const std::vector<int32_t>& committed_tokens,
                                  int prefix_len);

    /// Release request slots & tandem state, inserting committed prefix into unified radix tree
    /// and firing Furnace `BackupKV` write-through / selective D2H backup if policy triggers!
    void release_request(
        const std::string& request_id,
        const std::vector<int32_t>* committed_token_ids = nullptr,
        bool cache_prefix = true,
        const std::string& cache_salt = "");

    /// Furnace `check_hicache_events()` analog: called every scheduler step to poll non-blocking
    /// D2H `writing_check()` and H2D `loading_check()` events + tandem state offload acks!
    void check_hicache_events();

    /// Blocking drain of all in-flight D2H/H2D transfers (useful for shutdown & deterministic tests).
    void flush_async_offloads();

    /// Evict all unlocked GPU & CPU radix prefix cache entries + tandem state checkpoints (`/flush_cache`).
    /// Returns total GPU KV token slots reclaimed. Active in-flight requests remain untouched.
    int clear_prefix_cache();

    KVCacheStats stats() const;
private:
    struct RadixNode {
        uint64_t id = 0;
        std::vector<int32_t> tokens;
        std::vector<int32_t> device_slots;    // Non-empty when GPU L1 resident (empty = evicted / host-only H-node)
        std::vector<int32_t> host_slots;      // Non-empty when CPU L2 backed up (`backuped`)
        std::unordered_map<int32_t, std::unique_ptr<RadixNode>> children;
        RadixNode* parent = nullptr;

        int device_lock_ref = 0;              // Protects GPU L1 slots (active reqs + in-flight D2H/H2D)
        int host_lock_ref = 0;                // Protects CPU L2 slots (in-flight D2H/H2D)
        int hit_count = 0;                    // Furnace selective write-through hit counter
        uint64_t write_through_pending_id = 0;// Non-zero while D2H DMA is reading device_slots -> host_slots
        uint64_t load_back_pending_id = 0;    // Non-zero while H2D DMA is reading host_slots -> device_slots
        uint64_t last_access_tick = 0;

        bool has_device() const { return !device_slots.empty(); }
        bool has_host() const { return !host_slots.empty(); }
        bool is_settled_host_duplicate() const {
            return parent != nullptr && has_device() && has_host() &&
                   write_through_pending_id == 0 && load_back_pending_id == 0;
        }
    };

    struct OngoingWriteThrough {
        uint64_t ack_id = 0;
        uint64_t op_id = 0;
        std::vector<RadixNode*> nodes;  // Ancestors first; split fragments updated via ReplaceWriteThroughOnNodeSplit!
        int num_tokens = 0;
        bool is_write_back = false;
    };

    struct OngoingLoadBack {
        uint64_t op_id = 0;
        LayerTransferHandle handle;
        std::vector<RadixNode*> loaded_nodes;  // Nodes promoted H->D
        std::vector<RadixNode*> locked_path;   // Full path device+host locked until H2D finishes
        int num_tokens = 0;
    };

    RadixNode* make_node();
    RadixNode* split_node(RadixNode* node, size_t split_at);
    bool is_device_leaf(const RadixNode* node) const;
    bool is_host_leaf(const RadixNode* node) const;

    /// Walk unified dual-tier tree matching both L1 (device) and L2 (host) nodes.
    struct DualMatch {
        std::vector<RadixNode*> path_nodes;   // All matched nodes from root downward
        int total_matched_tokens = 0;
        int device_contiguous_tokens = 0;     // Prefix length already resident on GPU L1
        int host_only_tokens = 0;             // Evicted nodes resident on CPU L2 needing load-back
    };
    DualMatch match_prefix_dual(const std::vector<int32_t>& token_ids,
                                size_t max_match,
                                bool allow_host_tier,
                                RadixNode* start_root = nullptr);
    // Furnace-modeled D->H backup & write-policy helpers
    bool should_backup_node(const RadixNode* node) const;
    void maybe_trigger_backup_chain(RadixNode* leaf);
    bool execute_node_backup_d2h(RadixNode* node, bool is_write_back);
    void writing_check_locked(bool blocking);
    void loading_check_locked(bool blocking);
    void proactive_backup_cold_tail_locked();

    // Furnace-modeled L1 GPU eviction (demote to H-leaf if backed up, or write_back backup -> demote)
    int evict_device_lru(int needed);
    void demote_device_leaf(RadixNode* node, int& freed_tokens);
    void delete_unbacked_leaf_and_prune(RadixNode* node, int& freed_tokens);

    // Furnace-modeled L2 Host eviction (2-pass duplicate reclamation first, then LRU H-leaf eviction)
    int evict_host_lru(int needed);
    int reclaim_host_duplicates(int needed);

    std::vector<int32_t> alloc_raw(int count);
    RadixNode* get_salt_root_locked(const std::string& cache_salt, bool create);
    RadixNode* insert_radix(const std::vector<int32_t>& tokens,
                            const std::vector<int32_t>& slots,
                            size_t count,
                            RadixNode* start_root = nullptr);
    int count_evictable_rec(const RadixNode* node) const;
    template <class Fn>
    void for_each_radix_node_locked(Fn&& fn) const {
        std::vector<RadixNode*> stack;
        for (const auto& [_, c] : root_->children) stack.push_back(c.get());
        for (const auto& [_, sr] : salted_roots_) {
            for (const auto& [_, c] : sr->children) stack.push_back(c.get());
        }
        while (!stack.empty()) {
            RadixNode* n = stack.back();
            stack.pop_back();
            fn(n);
            for (const auto& [_, c] : n->children) stack.push_back(c.get());
        }
    }
    inline void inc_slot_ref(int32_t s) {
        if (s > 0 && s < num_slots_) {
            if (slot_refcount_[static_cast<size_t>(s)]++ == 0) ++active_slot_count_;
        }
    }
    inline void dec_slot_ref(int32_t s) {
        if (s > 0 && s < num_slots_) {
            auto& rc = slot_refcount_[static_cast<size_t>(s)];
            if (rc > 0 && --rc == 0) --active_slot_count_;
        }
    }
    inline void remove_tree_slot_ref(int32_t slot) {
        if (slot > 0 && slot < num_slots_) {
            auto& rc = tree_slot_refcount_[static_cast<size_t>(slot)];
            if (rc > 0) --rc;
        }
    }
    void maybe_return_slot_locked(int32_t slot);
    int num_slots_ = 0;
    bool enable_prefix_cache_ = true;
    ModelCacheSpec spec_;
    HiCacheWritePolicy write_policy_ = HiCacheWritePolicy::WriteThroughSelective;
    int write_through_threshold_ = 2;

    mutable std::mutex mu_;
    uint64_t next_node_id_ = 1;
    uint64_t next_op_id_ = 1;
    uint64_t access_clock_ = 1;

    std::vector<int32_t> free_;
    std::vector<uint8_t> in_free_set_;
    std::unique_ptr<RadixNode> root_;
    std::unordered_map<std::string, std::unique_ptr<RadixNode>> salted_roots_;
    std::unordered_map<std::string, std::vector<int32_t>> active_reqs_;
    std::unordered_map<std::string, std::vector<RadixNode*>> pinned_nodes_;
    std::vector<int32_t> slot_refcount_;      // O(1) flat active request GPU slot refcounts
    std::vector<int32_t> tree_slot_refcount_; // O(1) flat radix tree GPU slot refcounts
    int active_slot_count_ = 0;
    // Furnace-modeled L2 Host Pool + Async Transfer Ack Queues (zero extra background threads!)
    std::shared_ptr<KVTransferBackend> kv_backend_;
    std::unique_ptr<HostKVPoolAllocator> host_alloc_;
    std::deque<OngoingWriteThrough> ack_write_queue_;
    std::deque<OngoingLoadBack> ack_load_queue_;

    // Separate Tandem State Cache Manager for hybrid recurrent/linear/SWA models
    std::unique_ptr<TandemStateCacheManager> state_mgr_;

    // Counters
    int64_t prefix_hits_tokens_ = 0;
    int64_t prefix_queries_tokens_ = 0;
    int64_t swa_reclaimed_slots_ = 0;
    int64_t write_through_tokens_ = 0;
    int64_t write_back_demoted_tokens_ = 0;
    int64_t load_back_tokens_ = 0;
    int64_t host_evicted_tokens_ = 0;
    int64_t duplicate_reclaimed_tokens_ = 0;
    void sync_slot_atomics_locked() {
        atomic_free_slots_.store(static_cast<int>(free_.size()), std::memory_order_relaxed);
        atomic_active_slots_.store(active_slot_count_, std::memory_order_relaxed);
    }
    struct SlotAtomicSync {
        PagedKVCacheManager& mgr;
        ~SlotAtomicSync() { mgr.sync_slot_atomics_locked(); }
    };
    std::atomic<int> atomic_free_slots_{0};
    std::atomic<int> atomic_active_slots_{0};
};

}  // namespace laminar
