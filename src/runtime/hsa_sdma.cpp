// SPDX-License-Identifier: Apache-2.0
#include "laminar/runtime/hsa_sdma.hpp"

namespace laminar::rt {
namespace {

hsa_status_t find_cpu_agent_cb(hsa_agent_t agent, void* data) {
    auto* out = static_cast<hsa_agent_t*>(data);
    if (out->handle != 0) return HSA_STATUS_SUCCESS;
    hsa_device_type_t dt{};
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dt) == HSA_STATUS_SUCCESS &&
        dt == HSA_DEVICE_TYPE_CPU) {
        *out = agent;
    }
    return HSA_STATUS_SUCCESS;
}

}  // namespace

bool HsaSdmaContext::init(int tp, const void* const gpu_probe_ptrs[]) {
    valid = false;
    if (tp <= 0 || tp > kMaxGpus || !gpu_probe_ptrs) return false;
    tp_size = tp;
    cpu_agent.handle = 0;
    if (hsa_iterate_agents(find_cpu_agent_cb, &cpu_agent) != HSA_STATUS_SUCCESS || cpu_agent.handle == 0) {
        return false;
    }
    for (int r = 0; r < tp; ++r) {
        if (!gpu_probe_ptrs[r]) return false;
        hsa_amd_pointer_info_t info{};
        info.size = sizeof(info);
        if (hsa_amd_pointer_info(gpu_probe_ptrs[r], &info, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS ||
            info.agentOwner.handle == 0) {
            return false;
        }
        gpu_agents[r] = info.agentOwner;
    }
    valid = true;
    return true;
}

void* HsaSdmaContext::lock_host(void* host_ptr, size_t bytes) const {
    if (!valid || !host_ptr || bytes == 0) return nullptr;
    void* dev_ptr = nullptr;
    if (hsa_amd_memory_lock(host_ptr, bytes, const_cast<hsa_agent_t*>(gpu_agents.data()),
                            tp_size, &dev_ptr) == HSA_STATUS_SUCCESS &&
        dev_ptr) {
        return dev_ptr;
    }
    return nullptr;
}

void HsaSdmaContext::unlock_host(void* host_ptr) {
    if (host_ptr) (void)hsa_amd_memory_unlock(host_ptr);
}

void* HsaSdmaContext::lookup_registered_ptr(void* host_buf) {
    if (!host_buf) return nullptr;
    hsa_amd_pointer_info_t info{};
    info.size = sizeof(info);
    if (hsa_amd_pointer_info(host_buf, &info, nullptr, nullptr, nullptr) == HSA_STATUS_SUCCESS &&
        info.type != HSA_EXT_POINTER_TYPE_UNKNOWN) {
        return host_buf;
    }
    return nullptr;
}

void HsaSdmaContext::wait_signal(hsa_signal_t sig) {
    while (hsa_signal_load_scacquire(sig) > 0) {
        hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, 100000ULL, HSA_WAIT_STATE_BLOCKED);
    }
}

hipEvent_t HsaSdmaContext::capture_stream_fence_if_busy(int device_id, hipStream_t stream) {
    if (!stream) return nullptr;
    (void)hipSetDevice(device_id);
    if (hipStreamQuery(stream) == hipErrorNotReady) {
        hipEvent_t ev = nullptr;
        (void)hipEventCreateWithFlags(&ev, hipEventDisableTiming);
        (void)hipEventRecord(ev, stream);
        return ev;
    }
    (void)hipGetLastError();
    return nullptr;
}

void HsaSdmaContext::wait_and_destroy_fence(int device_id, hipEvent_t& ev) {
    if (!ev) return;
    (void)hipSetDevice(device_id);
    (void)hipEventSynchronize(ev);
    (void)hipEventDestroy(ev);
    ev = nullptr;
}

void HsaSdmaContext::sync_stream_if_busy(int device_id, hipStream_t stream) {
    if (!stream) return;
    (void)hipSetDevice(device_id);
    if (hipStreamQuery(stream) == hipErrorNotReady) {
        (void)hipStreamSynchronize(stream);
    } else {
        (void)hipGetLastError();
    }
}

}  // namespace laminar::rt
