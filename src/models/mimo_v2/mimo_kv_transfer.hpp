// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/kv_cache.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace laminar::mimo {

struct MiMoKvRankSlabs {
    void* k_full[9]{};
    void* v_full[9]{};
    void* k_swa[39]{};
    void* v_swa[39]{};
    uint16_t* df_k[5]{};
    uint16_t* df_v[5]{};
};

struct MiMoSwaRankSlabs {
    void* k_swa[39]{};
    void* v_swa[39]{};
};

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
    int nkv_df_tp);

std::shared_ptr<StateTransferBackend> make_mimo_swa_state_backend(
    const MiMoSwaRankSlabs ranks[],
    const hipStream_t compute_streams[],
    int ring_stride,
    bool kv_fp8,
    int tp_size,
    int nkv_swa_tp);

}  // namespace laminar::mimo
