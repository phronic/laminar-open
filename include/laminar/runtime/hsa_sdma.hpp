// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace laminar::rt {

/// Shared Zero-CU HSA SDMA transfer context across multi-GPU TP ranks.
///
/// Wraps `hsa_amd_memory_lock` / `hsa_amd_memory_async_copy` + `hsa_signal_t` so
/// model KV and recurrent/SWA state backends perform D2H, H2D, and D2D transfers
/// strictly on dedicated hardware SDMA engines with **0 compute shaders / 0 CUs**,
/// preventing CU-starvation deadlocks against 608-WG full-chip persistent AQL kernels.
struct HsaSdmaContext {
    static constexpr int kMaxGpus = 8;

    hsa_agent_t cpu_agent{};
    std::array<hsa_agent_t, kMaxGpus> gpu_agents{};
    int tp_size = 0;
    bool valid = false;

    /// Discover the host CPU HSA agent and the GPU HSA agents owning `gpu_probe_ptrs[0..tp-1]`.
    bool init(int tp, const void* const gpu_probe_ptrs[]);

    /// Lock a host virtual range (`mmap` buffer) for zero-copy SDMA access by all `tp_size` GPUs.
    /// Returns the HSA device-accessible alias pointer (`dev_ptr`) or `nullptr` on failure.
    void* lock_host(void* host_ptr, size_t bytes) const;

    /// Unlock a host virtual range previously locked with `lock_host`.
    static void unlock_host(void* host_ptr);

    /// Resolve a `hipHostMalloc`-allocated pointer for HSA SDMA (returns `host_buf` if HSA-known, else nullptr).
    static void* lookup_registered_ptr(void* host_buf);

    /// Wait until an HSA completion signal reaches 0 using low-CPU blocked polling.
    static void wait_signal(hsa_signal_t sig);

    /// Capture an event on `stream` ONLY if work is actually in flight (`hipStreamQuery == hipErrorNotReady`).
    /// Returns `nullptr` with zero event-alloc overhead when the stream is idle.
    static hipEvent_t capture_stream_fence_if_busy(int device_id, hipStream_t stream);

    /// Synchronize and destroy a non-null event returned by `capture_stream_fence_if_busy`.
    static void wait_and_destroy_fence(int device_id, hipEvent_t& ev);

    /// Drain `stream` on `device_id` only if non-idle (~0.5 us no-op when idle).
    static void sync_stream_if_busy(int device_id, hipStream_t stream);
};

}  // namespace laminar::rt
