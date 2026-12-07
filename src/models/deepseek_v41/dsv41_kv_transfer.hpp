// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/kv_cache.hpp"
#include "laminar/models/deepseek_v41/dsv41_model.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>

namespace laminar::dsv41 {

struct Dsv41KvRankSlabs {
    uint8_t* comp[4]{};
    uint8_t* idx[4]{};
    uint8_t* swa[DeepSeekV41ModelPackage::NUM_LAYERS]{};
    uint8_t* mtp[DeepSeekV41ModelPackage::NUM_MTP]{};
};

struct Dsv41SwaRankSlabs {
    uint8_t* swa[DeepSeekV41ModelPackage::NUM_LAYERS]{};
    uint8_t* mtp[DeepSeekV41ModelPackage::NUM_MTP]{};
};

/// Construct the Zero-CU HSA SDMA replicated Host RAM L2 KV transfer backend for DeepSeek-V4.1.
std::shared_ptr<KVTransferBackend> make_dsv41_kv_transfer_backend(
    const Dsv41KvRankSlabs ranks[],
    const hipStream_t compute_streams[],
    const int kv_src_layers[4],
    bool swa_ring_decoupled,
    bool dspark_enabled,
    int tp_size,
    int kv_page_size, int kv_page_stride,
    int idx_page_size, int idx_page_stride);

/// Construct the Zero-CU HSA SDMA decoupled SWA-128 circular ring state backend for DeepSeek-V4.1.
std::shared_ptr<StateTransferBackend> make_dsv41_swa_state_backend(
    const Dsv41SwaRankSlabs ranks[],
    const hipStream_t compute_streams[],
    int ring_stride,
    bool dspark_enabled,
    int tp_size);

}  // namespace laminar::dsv41
