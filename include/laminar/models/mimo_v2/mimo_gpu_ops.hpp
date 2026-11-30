// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace laminar::mimo::ops {

/// MiMo-V2.6 + DFlash-5L model-specific GPU kernels (weight packing, sigmoid+bias MoE router,
/// 5-layer DFlash context KV scatter/QKV/RoPE, auxiliary hidden capture, and MiMo IPC flag reset).

// Exact MiMo MoE router top-K selection (sigmoid + e_score_correction_bias + normalized topk probs)
void mimo_router_topk(
    const float* logits_f32, const float* bias_f32,
    int32_t* out_ids, float* out_tw,
    int M, int E, int topk, hipStream_t stream);

// 5-layer DFlash context KV scatter (K-RMSNorm + rotary_dim=64 RoPE + V * v_scale across 5 layers)
void dflash_ctx_kv_scatter(
    const uint16_t* flat_kv,             // [M, 5 * 2 * nkv * 128]
    const uint16_t* const k_norm_w[5],   // 5 x [128] BF16
    const uint16_t* cos_sin_swa,         // [max_pos, 64] BF16
    const int64_t* positions,            // [M]
    const int64_t* kv_locs,              // [M]
    uint16_t* const k_caches[5],         // 5 x [kv_cap, nkv, 128]
    uint16_t* const v_caches[5],         // 5 x [kv_cap, nkv, 128]
    int64_t k_stride_tok, int64_t v_stride_tok,
    int M, float eps, float v_scale, hipStream_t stream, int nkv = 2);

// Copy `[M, H]` into slot `slot_idx` of `[M, 5*H]` DFlash aux concat buffer
void capture_aux_slot(
    const uint16_t* resid, uint16_t* aux_cat, int slot_idx, int M, int H, hipStream_t stream);

// Batched DFlash QK-RMSNorm + RoPE(rotary_dim=64) + KV cache scatter
void dflash_qkv_norm_rope_kv(
    const uint16_t* qkv,          // [M, (nq + 2*nkv) * 128] BF16
    const uint16_t* q_norm_w,     // [128]
    const uint16_t* k_norm_w,     // [128]
    const uint16_t* cos_sin_swa,  // [max_pos, 64]
    const int64_t* positions,     // [M]
    const int64_t* kv_locs,       // [M]
    uint16_t* q_out,              // [M, nq * 128]
    uint16_t* k_cache,            // [kv_cap, nkv, 128]
    uint16_t* v_cache,            // [kv_cap, nkv, 128]
    int M, int nq, int nkv, float eps, float v_scale, hipStream_t stream);

// Extract TP8 SWA K[192] and V[128] rows from TP4 QKV for sub-rank 0 or 1.
// Both FP8 outputs are [320,4096]; their FP32 dequant scales are [3,32] and [320].
void dequant_requant_swa_kv_tp8_gpu(
    const uint8_t* tp4_fp8, const float* tp4_sq, int sub,
    uint8_t* out_fp8_blk128, float* out_sq_blk128,
    uint8_t* out_fp8_per_row, float* out_scale_per_row, hipStream_t stream);

// MiMo-V2 MFMA / W8A16 / INT8 weight packing kernels (matching src/models/mimo_v2/kernels/* layouts)
void pack_fp8_qkv_gpu(const uint8_t* src, uint8_t* dst, int N, int K, hipStream_t stream);
void pack_fp8_dense_gpu(const uint8_t* src, uint8_t* dst, int N, int K, hipStream_t stream);
void pack_bf16_mfma_gpu(const uint16_t* src, uint16_t* dst, int N, int K, hipStream_t stream);
void pack_o_proj_w8a16_gpu(const uint16_t* w_bf16, int8_t* w_pack, uint16_t* s_pack, int N, int K, hipStream_t stream);
void pack_draft_gu_w128_gpu(const uint16_t* w13_bf16, int8_t* w_pack, uint32_t* s_pack, int I_loc, hipStream_t stream);
void pack_draft_down_w128_gpu(const uint16_t* w2_bf16, int8_t* w_pack, uint16_t* s_pack, int I_loc, hipStream_t stream);
void pack_lm_head_i8_meta_gpu(
    const uint16_t* w_bf16, uint8_t* w_pack, float* w_scale, float* tv_meta,
    int nvalid, int nvb, hipStream_t stream);
void pack_lm_head_bf16_gpu(const uint16_t* w_bf16, uint16_t* w_pack, int nvalid, int nvb, hipStream_t stream);

// Fast 1-launch GPU flag-only IPC reset for MiMo's moear_qkv / xgpu_o / draft_head / persistent_layer buffers
void reset_ipc_flags_fast(
    uint8_t* mq_ipc, uint8_t* xo_ipc, uint8_t* dh_ipc, size_t dh_ipc_bytes,
    void* dh_part, size_t dh_part_bytes,
    uint32_t* mq_ctl, uint32_t* xo_ctl, uint32_t* dh_ctl,
    uint32_t* mq_ch_ready, uint32_t* xo_ss_tag,
    uint32_t* xo_router_flags, uint32_t* xo_qkv_cnt,
    uint32_t* dfm_rdy_x, uint32_t* dfm_rdy_inter, uint32_t* dfm_rdy_a,
    uint32_t* pflags, uint32_t* va_done_cnt, size_t va_done_u32,
    hipStream_t stream, int tp = 4);

}  // namespace laminar::mimo::ops
