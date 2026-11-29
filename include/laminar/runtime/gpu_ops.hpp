// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

namespace laminar::gpu {

/// Pure HIP/rocBLAS GPU math primitives used across modular model packages
/// (embeddings, RMSNorm, LayerNorm, RoPE, paged Full & SWA-sink attention,
///  sigmoid+bias MoE router, SwiGLU/GELU, Conv1d/Conv3d, FP8/W8A16/INT8 weight packing,
///  and 4-GPU P2P BF16 all-reduce).

// Linear GEMM: C[M, N] = A[M, K] * B[N, K]^T  (all row-major BF16, FP32 accumulate via rocBLAS)
void gemm_bf16_nt(
    rocblas_handle handle,
    int M, int N, int K,
    const uint16_t* A, const uint16_t* B, uint16_t* C,
    float alpha = 1.0f, float beta = 0.0f);

// Linear GEMM with FP32 output: C[M, N] = A[M, K] * B[N, K]^T (row-major BF16 inputs -> FP32 output)
void gemm_bf16_to_f32_nt(
    rocblas_handle handle,
    int M, int N, int K,
    const uint16_t* A, const uint16_t* B, float* C);

// Embedding lookup: out[M, H] = embed_w[ids[m]]
void embed_lookup_bf16(
    const int64_t* ids, const uint16_t* embed_w, uint16_t* out,
    int M, int H, hipStream_t stream);

// RMSNorm: out[M, D] = rmsnorm(x[M, D], w[D], eps)
void rmsnorm_bf16(
    const uint16_t* x, const uint16_t* w, uint16_t* out,
    int M, int D, float eps, hipStream_t stream);

// Fused Residual Add + RMSNorm: resid[M, D] += x[M, D]; out[M, D] = rmsnorm(resid[M, D], w[D], eps)
void add_rmsnorm_bf16(
    const uint16_t* x, uint16_t* resid, const uint16_t* w, uint16_t* out,
    int M, int D, float eps, hipStream_t stream);
// Fused Residual Add + RMSNorm + Per-Token FP8 E4M3FNUZ Quant (eliminates 2 kernels + HBM roundtrip per layer!)
void add_rmsnorm_quant_fp8_fnuz(
    const uint16_t* x, uint16_t* resid, const uint16_t* w,
    uint8_t* out_fp8, float* out_scale,
    int M, int D, float eps, hipStream_t stream);
// Fused RMSNorm + Per-Token FP8 E4M3FNUZ Quant (when x == nullptr, no residual add)
void rmsnorm_quant_fp8_fnuz(
    const uint16_t* x, const uint16_t* w,
    uint8_t* out_fp8, float* out_scale,
    int M, int D, float eps, hipStream_t stream);
// LayerNorm with optional bias: out[M, D] = layernorm(x[M, D], w[D], b[D], eps)
void layernorm_bf16(
    const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* out,
    int M, int D, float eps, hipStream_t stream);

// Elementwise helpers
void add_bf16_inplace(uint16_t* dst, const uint16_t* src, size_t n, hipStream_t stream);
void add_bias_bf16_inplace(uint16_t* dst, const uint16_t* bias, int M, int D, hipStream_t stream);
void silu_mul_bf16(const uint16_t* gate_up, uint16_t* out, int M, int inter, hipStream_t stream);
void gelu_bf16_inplace(uint16_t* x, size_t n, hipStream_t stream);
void scale_bf16_inplace(uint16_t* x, float scale, size_t n, hipStream_t stream);

// Exact MiMo paged causal Full & SWA-128 attention with optional learned attention_sink_bias
// q: [total_q, nq, head_dim] BF16, k_cache: [kv_cap, nkv, head_dim] BF16, v_cache: [kv_cap, nkv, v_dim] BF16
// out: [total_q, nq, v_dim] BF16
void paged_attention_bf16(
    const uint16_t* q,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const int32_t* kv_slots,       // flattened KV slots for all sequences in batch
    const int32_t* kv_offsets,     // [bs + 1] start/end inside kv_slots
    const int32_t* q_offsets,      // [bs + 1] start/end inside q / out
    const uint16_t* sinks,         // optional [nq] BF16 attention_sink_bias (nullptr for Full attn)
    uint16_t* out,
    int bs, int nq, int nkv, int head_dim, int v_dim,
    int sliding_window,            // <= 0 for full causal attention
    float sm_scale,
    hipStream_t stream,
    int total_q = -1);             // Pass M directly to avoid host readback / stream sync!
void paged_attention_fp8_fnuz(
    const uint16_t* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int32_t* kv_slots,
    const int32_t* kv_offsets,
    const int32_t* q_offsets,
    const uint16_t* sinks,
    uint16_t* out,
    int bs, int nq, int nkv, int head_dim, int v_dim,
    int sliding_window,
    float sm_scale,
    float k_scale, float v_scale,
    hipStream_t stream,
    int total_q = -1);

// Exact MiMo MoE router top-8 selection (sigmoid + e_score_correction_bias + normalized topk probs)
// logits_f32: [M, E], bias_f32: [E] -> out_ids: [M, topk] int32, out_tw: [M, topk] fp32
void mimo_router_topk(
    const float* logits_f32, const float* bias_f32,
    int32_t* out_ids, float* out_tw,
    int M, int E, int topk, hipStream_t stream);

// Build `[max_pos, rotary_dim]` BF16 `[cos, sin]` table on GPU
void build_rope_cache_bf16(
    uint16_t* out, int max_pos, int rotary_dim, double theta, hipStream_t stream);

// DFlash context KV scatter (K-RMSNorm + rotary_dim=64 RoPE + V * 0.612 across 5 layers)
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
// Copy `[M, H]` into slot `slot_idx` of `[M, 5*H]` aux concat buffer
void capture_aux_slot(
    const uint16_t* resid, uint16_t* aux_cat, int slot_idx, int M, int H, hipStream_t stream);

// GPU weight packing kernels (fast, zero-CPU-bottleneck weight conversion at model load!)
// 1. E4M3FN -> E4M3FNUZ + 2x scale
void convert_e4m3fn_to_fnuz(const uint8_t* src, uint8_t* dst, size_t n, hipStream_t stream);
void scale_f32(const float* src, float* dst, float mult, size_t n, hipStream_t stream);
// 2. Dequant block-128 FP8 E4M3FNUZ [N, K] + scale [ceil(N/128), ceil(K/128)] -> BF16 [N, K]
void dequant_fp8_blk128_to_bf16(
    const uint8_t* w_fnuz, const float* s_2x, uint16_t* out_bf16,
    int N, int K, hipStream_t stream);
// 3. Pack FP8 QKV [N, 4096] -> [N/16, 32, 2, 4, 16, 16]
void pack_fp8_qkv_gpu(const uint8_t* src, uint8_t* dst, int N, int K, hipStream_t stream);
// 4. Pack FP8 Dense Linear [N, K] -> [N/16, K/128, 2, 4, 16, 2, 2, 4]
void pack_fp8_dense_gpu(const uint8_t* src, uint8_t* dst, int N, int K, hipStream_t stream);
// 5. Pack BF16 MFMA [N, K] -> [N/16, K/64, 2, 4, 16, 8]
void pack_bf16_mfma_gpu(const uint16_t* src, uint16_t* dst, int N, int K, hipStream_t stream);
// 6. Quantize & pack BF16 o_proj [N, K] -> blk128 INT8 w_pack + bf16 s_pack
void pack_o_proj_w8a16_gpu(const uint16_t* w_bf16, int8_t* w_pack, uint16_t* s_pack, int N, int K, hipStream_t stream);
// 7. Quantize & pack DFlash gate_up [2*I, 4096] -> interleaved blk128 INT8 + packed u32 scales
void pack_draft_gu_w128_gpu(const uint16_t* w13_bf16, int8_t* w_pack, uint32_t* s_pack, int I_loc, hipStream_t stream);
// 8. Quantize & pack DFlash down [4096, I] -> blk128 INT8 + bf16 scales
void pack_draft_down_w128_gpu(const uint16_t* w2_bf16, int8_t* w_pack, uint16_t* s_pack, int I_loc, hipStream_t stream);
// 9. Quantize & pack LM-head shard [nvalid, 4096] -> shared INT8 pack + f32 scale + VocabMeta16 [n_pad, 4]
void pack_lm_head_i8_meta_gpu(
    const uint16_t* w_bf16, uint8_t* w_pack, float* w_scale, float* tv_meta,
    int nvalid, int nvb, hipStream_t stream);
// 10. Pack BF16 LM-head shard [nvalid, 4096] -> [nvb, 4, 128(NK32), 2, 64, 16B] for exact BF16 MFMA LM-head (~72 us!)
void pack_lm_head_bf16_gpu(const uint16_t* w_bf16, uint16_t* w_pack, int nvalid, int nvb, hipStream_t stream);
// 11. Per-row FP8 E4M3FNUZ dynamic quantization: x_bf16[M, K] -> x_fp8[M, K] + scale_f32[M]
void quant_per_token_fp8_fnuz(
    const uint16_t* x_bf16, uint8_t* x_fp8, float* scale_f32,
    int M, int K, hipStream_t stream);
// 11b. Strided per-row FP8 quantization: x_bf16[M, stride] (taking cols [0..K)) -> x_fp8[M, K] + scale_f32[M]
void quant_per_token_fp8_fnuz_strided(
    const uint16_t* x_bf16, int stride_elems, uint8_t* x_fp8, float* scale_f32,
    int M, int K, hipStream_t stream);
// 11c. Fused RMSNorm -> per-row FP8 E4M3FNUZ (eliminates intermediate BF16 round-trip!)
void rmsnorm_to_fp8_fnuz(
    const uint16_t* x_bf16, const uint16_t* w_bf16,
    uint8_t* out_fp8, float* scale_f32,
    int M, int D, float eps, hipStream_t stream);
// 11d. Fused SiLU(gate)*up -> per-row FP8 E4M3FNUZ (for Dense MLP & DFlash MLP!)
void silu_mul_to_fp8_fnuz(
    const uint16_t* gate_up_bf16, uint8_t* out_fp8, float* scale_f32,
    int M, int inter, hipStream_t stream);
void requant_fp8_blk128_to_per_row(
    const uint8_t* w_blk, const float* s_blk, uint8_t* w_row, float* s_row,
    int N, int K, hipStream_t stream);
// 13. Batched DFlash QK-RMSNorm + RoPE(rotary_dim=64) + KV cache scatter for arbitrary M (bs=1..64 -> M=8..512!)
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
// 14. Fast GPU-side greedy verify chain walk for batched DFlash (B requests x 8 slots)
void batch_greedy_verify_advance_gpu(
    const int64_t* pred_ids, const int32_t* draft_cands, const uint8_t* has_draft,
    const int32_t* old_prefs, const int32_t* kv_slot_table, int slot_stride,
    int32_t* out_acc_lens, int32_t* out_tokens, int32_t* out_bonus,
    int32_t* out_new_prefs, int64_t* out_ctx_pos, int64_t* out_ctx_loc,
    int B, hipStream_t stream);
// 15. Fast GPU KV gather from fragmented paged slots into contiguous [total_kv, nkv, D] buffer
//     (lets FMHA v3 ASM & banded SWA-128 MFMA run at full 52K+ tok/s even after Radix LRU eviction!)
void gather_kv_contiguous_bf16(
    const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* kv_slots,
    uint16_t* k_contig, uint16_t* v_contig,
    int total_kv, int nkv, int head_dim, int v_dim,
    hipStream_t stream,
    const int32_t* dst_indices = nullptr);
// Fast GPU FP8 E4M3FNUZ KV gather + native v_cvt_pk_f32_fp8 dequant into contiguous BF16 [total_kv, nkv, D]
void gather_kv_contiguous_fp8_fnuz_to_bf16(
    const uint8_t* k_cache, const uint8_t* v_cache,
    const int32_t* kv_slots,
    uint16_t* k_contig, uint16_t* v_contig,
    int total_kv, int nkv, int head_dim, int v_dim,
    float k_scale, float v_scale,
    hipStream_t stream,
    const int32_t* dst_indices = nullptr);
// 16. GPU-side per-shard Top-K (K=64) + exact full-shard (max, sum_exp) + draft-token logit extraction
//     Eliminates 300 MB PCIe D2H logits copy on non-greedy batched DFlash (bs=1..64: 360ms -> ~36ms, 10x faster!).
void shard_topk64_lse_f32(
    const float* logits_shard,    // [M, shard_rows] FP32
    const float* inv_temps,       // [M] FP32 (1.0f / max(temp, 1e-5f))
    const int32_t* draft_toks,    // [M] global token ID to probe (-1 if none)
    int shard_offset,             // rank * shard_rows
    int shard_rows,
    int M,
    float* out_vals,              // [M, 64] FP32 scaled top-64 logits (val * inv_t), sorted desc
    int32_t* out_ids,             // [M, 64] global token IDs
    float* out_stats,             // [M, 4]: [shard_max, shard_sum_exp, draft_scaled_logit, has_draft]
    hipStream_t stream);
void shard_topk64_lse_bf16(
    const uint16_t* logits_shard, // [M, shard_rows] BF16
    const float* inv_temps,       // [M] FP32
    const int32_t* draft_toks,    // [M] global token ID to probe (-1 if none)
    int shard_offset,
    int shard_rows,
    int M,
    float* out_vals,              // [M, 64] FP32
    int32_t* out_ids,             // [M, 64]
    float* out_stats,             // [M, 4]
    hipStream_t stream);
// 17. Fast GPU TopK-8 MoE down-slot reduction [M, 8, H] -> [M, H] (for persistent_layer_m8/m16 final layer L47!)
void moe_topk8_reduce_bf16(
    const uint16_t* down, const int32_t* ids, uint16_t* out,
    int M, int H, hipStream_t stream);
// 18. Ultra-fast GPU per-shard argmax on [M, shard_rows] FP32 or BF16 logits (~25 us @ M=512!)
void shard_argmax_f32(
    const float* logits_shard, int shard_offset, int shard_rows, int M,
    float* out_vals, int32_t* out_ids, hipStream_t stream);
void shard_argmax_bf16(
    const uint16_t* logits_shard, int shard_offset, int shard_rows, int M,
    float* out_vals, int32_t* out_ids, hipStream_t stream);


// ---------------------------------------------------------------------------
// Zero-CPU GPU-Resident Batched Speculative Engine (bs=1..64, Greedy & Stochastic)
// ---------------------------------------------------------------------------
struct alignas(16) GpuSamplingParam {
    float inv_temp;     // 1.0f / max(temperature, 1e-5f)
    float top_p;        // (0, 1]
    float min_p;        // [0, 1]
    int32_t top_k;      // <=0 means disabled
    uint32_t rng_key0;  // Philox4x32 key low
    uint32_t rng_key1;  // Philox4x32 key high
    uint32_t rng_ctr;   // Philox4x32 monotonic counter (incremented on GPU each step)
    uint32_t flags;     // bit0=is_greedy, bit1=has_draft, bit2=active, bit3=elastic_adapt, bits8..15=req_w (0->W_max)
};
static_assert(sizeof(GpuSamplingParam) == 32, "GpuSamplingParam must be 32 bytes");

// IPC byte size per GPU for tp4_verify_reject_advance / tp4_draft_post_advance (2 parity banks x 4 ranks)
size_t batch_verify_ipc_bytes();

// Build all target-verify metadata buffers on GPU from persistent GPU-resident page table & batch state.
void batch_build_verify_inputs_gpu(
    const int32_t* req_to_token,     // [64, max_pos_stride]
    int max_pos_stride,
    const int32_t* prefix_lens,      // [64]
    const int32_t* cand_tokens,      // [64, 8]
    const GpuSamplingParam* sp,      // [64]
    const int32_t* active_b_ptr,     // [1] real active batch size B <= B_pad
    int B_pad,
    int block_size,                  // dynamic W in [2..8]
    int sliding_window,
    const int32_t* swa_ring_bases,   // [64] >=0 ring base else -1 monolithic (nullptr -> monolithic)
    int swa_ring_stride,
    int64_t* dyn_tok_ids,            // [B_pad * W]
    int64_t* dyn_pos,                // [B_pad * W]
    int64_t* dyn_loc,                // [B_pad * W]
    int32_t* dyn_loc_i32,            // [B_pad * W]
    int64_t* dyn_swa_loc,            // [B_pad * W] (may be nullptr if monolithic)
    int32_t* dyn_swa_loc_i32,        // [B_pad * W] (may be nullptr if monolithic)
    int32_t* dyn_kv_slots,           // flattened
    int32_t* dyn_kv_offsets,         // [B_pad + 1]
    int32_t* dyn_swa_slots,          // flattened
    int32_t* dyn_swa_offsets,        // [B_pad + 1]
    int32_t* dyn_q_offsets,          // [B_pad + 1]
    float* stoch_inv_t,              // [B_pad * W]
    int32_t* stoch_draft_toks,       // [B_pad * W]
    hipStream_t stream,
    int32_t* out_valid_rows = nullptr);  // optional [1] int32 active compacted row count M_active for V17 MoE
// Cross-GPU TP4 Verify + Greedy/Stochastic Philox4x32 Rejection Sampling + DFlash Context Prep (single launch!).
// head_mode: 1 = greedy (if M_pad<=64 reads pre-reduced pred_ids_i64; else xGMI reduces shard_argmax_vals/ids),
//            2 = stochastic (xGMI reduces shard top-64 + exact LSE + dtok_logit, runs Philox4x32 rejection sampling).
void tp4_verify_reject_advance_gpu(
    uint8_t* ipc_0, uint8_t* ipc_1, uint8_t* ipc_2, uint8_t* ipc_3,
    uint32_t* ctl,                   // [64]: ctl[0]=epoch (init 1), ctl[1]=done_cnt
    int rank,
    int B_pad,
    int block_size,                  // dynamic W in [2..8]
    int head_mode,                   // 1=greedy, 2=stochastic
    const int32_t* active_b_ptr,     // [1]
    const int64_t* pred_ids_i64,     // [M_pad] (used when head_mode==1 && M_pad<=64)
    const float* argmax_vals,        // [M_pad] (used when head_mode==1 && M_pad>64)
    const int32_t* argmax_ids,       // [M_pad] (used when head_mode==1 && M_pad>64)
    const float* stoch_top_vals,     // [M_pad * 64] (used when head_mode==2)
    const int32_t* stoch_top_ids,    // [M_pad * 64] (used when head_mode==2)
    const float* stoch_stats,        // [M_pad * 4]  (used when head_mode==2)
    const int32_t* req_to_token,     // [64, max_pos_stride]
    int max_pos_stride,
    int32_t* prefix_lens,            // [64] in/out
    int32_t* cand_tokens,            // [64, 8] in/out (cand_tokens[b*8+0] updated to bonus!)
    GpuSamplingParam* sp,            // [64] in/out (rng_ctr incremented)
    int64_t* out_ctx_pos,            // [B_pad * W] (written to dyn_pos for materialize_dflash_ctx_kv)
    int64_t* out_ctx_loc,            // [B_pad * W] (written to dyn_loc; -1 for unaccepted!)
    int64_t* out_df_pos,             // [B_pad * W]
    int64_t* out_df_loc,             // [B_pad * W]
    int32_t* out_df_loc_i32,         // [B_pad * W]
    int32_t* out_df_sel_idx,         // [B_pad * (W-1)]
    const int32_t* step_idx_ptr,     // [1] burst step index 0..MAX_BURST-1 (rank 0 output ring)
    int32_t* out_ring_acc_lens,      // [MAX_BURST * 64] (non-null on rank 0)
    int32_t* out_ring_tokens,        // [MAX_BURST * 64 * 8] (non-null on rank 0)
    hipStream_t stream,
    const int32_t* dyn_q_offsets = nullptr);  // optional [B_pad+1] ragged verify row offsets for Elastic-W
// Build 5L DFlash Draft inputs on GPU right after materialize_dflash_ctx_kv.
void batch_build_draft_inputs_gpu(
    const int32_t* req_to_token,     // [64, max_pos_stride]
    int max_pos_stride,
    const int32_t* prefix_lens,      // [64] (already advanced by verify!)
    const int32_t* cand_tokens,      // [64, 8] (slot 0 holds bonus token!)
    const int32_t* active_b_ptr,     // [1]
    int B_pad,
    int block_size,                  // dynamic W in [2..8]
    int64_t mask_token_id,
    int64_t* dyn_tok_ids,            // [B_pad * W]
    int32_t* dyn_kv_slots,           // flattened prefix KV slots for DFlash
    int32_t* dyn_kv_offsets,         // [B_pad + 1]
    int32_t* dyn_q_offsets,          // [B_pad + 1]
    hipStream_t stream,
    int dflash_sliding_window = 1024);  // nonpositive keeps the entire prefix

// Cross-GPU TP4 Post-Draft argmax merge + update cand_tokens[b, 1..W-1] + advance burst step counter.
void tp4_draft_post_advance_gpu(
    uint8_t* ipc_0, uint8_t* ipc_1, uint8_t* ipc_2, uint8_t* ipc_3,
    uint32_t* ctl,                   // [64]: ctl[0]=epoch (init 1), ctl[1]=done_cnt
    int rank,
    int B_pad,
    int block_size,                  // dynamic W in [2..8]
    bool use_pre_reduced_i64,        // true when B_pad*(W-1) <= 96 (uses draft_next_i64), false -> xGMI merge argmax_vals/ids
    const int32_t* active_b_ptr,     // [1]
    const int64_t* draft_next_i64,   // [B_pad * (W-1)]
    const float* argmax_vals,        // [B_pad * W]
    const int32_t* argmax_ids,       // [B_pad * W]
    int32_t* cand_tokens,            // [64, 8] in/out (updates slots 1..W-1!)
    GpuSamplingParam* sp,            // [64] in/out (sets has_draft bit)
    int32_t* step_idx_ptr,           // [1] incremented on all ranks (or rank 0)
    int32_t* out_final_drafts,       // [64 * 7] (non-null on rank 0)
    hipStream_t stream);

// Single-GPU Local DP4+EP4 Verify + Greedy/Stochastic Philox4x32 Rejection Sampling + Advance (ZERO xGMI IPC!).
void dp4_verify_reject_advance_gpu(
    int B_pad,
    int block_size,
    int head_mode,                   // 1=greedy (argmax_ids), 2=stochastic (stoch_top_vals/ids/stats)
    const int32_t* active_b_ptr,
    const int32_t* argmax_ids,
    const float* stoch_top_vals,
    const int32_t* stoch_top_ids,
    const float* stoch_stats,
    const int32_t* req_to_token,
    int max_pos_stride,
    int32_t* prefix_lens,
    int32_t* cand_tokens,
    GpuSamplingParam* sp,
    int64_t* out_ctx_pos,
    int64_t* out_ctx_loc,
    int64_t* out_df_pos,
    int64_t* out_df_loc,
    int32_t* out_df_loc_i32,
    int32_t* out_df_sel_idx,
    const int32_t* step_idx_ptr,
    int32_t* out_ring_acc_lens,
    int32_t* out_ring_tokens,
    const int32_t* dyn_q_offsets,
    hipStream_t stream);

// Single-GPU Local DP4+EP4 Post-Draft Advance (ZERO xGMI IPC!).
void dp4_draft_post_advance_gpu(
    int B_pad,
    int block_size,
    const int32_t* active_b_ptr,
    const int32_t* argmax_ids,       // [B_pad * W] full-vocab argmax per draft token
    int32_t* cand_tokens,            // [64, 8] in/out
    GpuSamplingParam* sp,            // [64] in/out
    int32_t* step_idx_ptr,           // [1] incremented on this GPU
    int32_t* out_final_drafts,       // [64 * 7]
    hipStream_t stream);

// Online GPU MoE Expert-Affinity Telemetry: reduces router `moe_ids [M, topk]` into per-request
// EP-rank routing histograms [B, ep_size] and 256-bit hot-expert masks [B, 4] in ~4 us!
void accumulate_expert_affinity_gpu(
    const int32_t* moe_ids,          // [M, topk] expert IDs
    const int32_t* q_offsets,        // [B+1] ragged row offsets (nullptr -> uniform stride `default_w`)
    int B,
    int default_w,
    int topk,
    int num_experts,
    int ep_size,
    float* out_ep_hist,              // [B, 4] float counts per EP rank (overwritten per call)
    uint64_t* out_hot_mask,          // [B, 4] 256-bit hot-expert mask (overwritten per call)
    hipStream_t stream);
void test_gpu_verify_sampler_single_gpu(
    int B,
    int head_mode,
    const float* top_vals_4x,        // [4, B*8, 64]
    const int32_t* top_ids_4x,       // [4, B*8, 64]
    const float* stats_4x,           // [4, B*8, 4]
    const int32_t* cand_tokens_in,   // [B, 8]
    GpuSamplingParam* sp_inout,      // [B]
    int32_t* out_acc_lens,           // [B]
    int32_t* out_tokens,             // [B, 8]
    hipStream_t stream);
// Vision & Audio multimodal GPU helpers
void vision_conv3d_patch_embed(
    const float* flat_patches, const uint16_t* weight, uint16_t* out,
    int N_patches, int patch_dim, int embed_dim, rocblas_handle handle, hipStream_t stream);
void vision_rope_and_attn(
    const uint16_t* qkv, const float* cos_tab, const float* sin_tab,
    const uint16_t* sinks, uint16_t* out,
    int seq_len, int n_heads, int n_kv, int head_dim, int window_size, bool full_attn,
    hipStream_t stream);
void vision_permute_merge_units(
    const uint16_t* in, uint16_t* out, const int32_t* index,
    int num_groups, int unit_size, int dim, hipStream_t stream);
void conv1d_bf16(
    const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* out,
    int L_in, int C_in, int C_out, int K, int stride, int pad, bool apply_gelu, hipStream_t stream);
void audio_attn_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* cos_tab, const float* sin_tab, uint16_t* out,
    int B, int L, int n_heads, int head_dim, int window_size, bool causal, hipStream_t stream);
void rvq_encode_step(
    float* residual, const float* codebook, int32_t* out_codes,
    int T, int dim, int bins, hipStream_t stream);

// 4-GPU P2P BF16 All-Reduce (sums 4 rank buffers on GPU0 and broadcasts back via xGMI P2P!)
void tp4_p2p_allreduce_bf16(
    uint16_t* ptrs[4], uint16_t* scratch_g0, size_t num_elems, hipStream_t streams[4]);

// P2P xGMI KV head gather/scatter for seamless TP4 <-> DP4 hot-switching (runs on owning GPU!)
// Gather: copies [count] slots from 4 peer TP4 KV slabs [kv_cap, nkv_tp4, D] -> local DP4 slab [kv_cap, 4*nkv_tp4, D]
void gather_kv_tp4_to_dp4_bf16(
    const uint16_t* const src_peers[4], uint16_t* dst_dp4,
    const int32_t* slots, int count, int nkv_tp4, int head_dim, hipStream_t stream,
    const int32_t* src_slots = nullptr, bool src_is_fp8 = false);
// Scatter: copies head slice `dst_rank` from owner's DP4 KV slab [kv_cap, 4*nkv_tp4, D] -> local TP4 slab [kv_cap, nkv_tp4, D]
void scatter_kv_dp4_to_tp4_bf16(
    const uint16_t* src_dp4, uint16_t* dst_tp4,
    const int32_t* slots, int count, int dst_rank, int nkv_tp4, int head_dim, hipStream_t stream,
    const int32_t* dst_slots = nullptr, bool dst_is_fp8 = false);
// Fast 1-launch GPU flag-only IPC reset (~12 us vs ~5 ms for 280MB hipMemsetAsync!)
// Clears ONLY the small flag tails in mq_ipc_buf, xo_ipc_buf (legacy+HI), dh_ipc_buf,
// plus ctl/tag/rdy/done_cnt/pflags buffers, and sets mq_ctl[0]=xo_ctl[0]=dh_ctl[0]=1.
void reset_ipc_flags_fast(
    uint8_t* mq_ipc, uint8_t* xo_ipc, uint8_t* dh_ipc, size_t dh_ipc_bytes,
    void* dh_part, size_t dh_part_bytes,
    uint32_t* mq_ctl, uint32_t* xo_ctl, uint32_t* dh_ctl,
    uint32_t* mq_ch_ready, uint32_t* xo_ss_tag,
    uint32_t* xo_router_flags, uint32_t* xo_qkv_cnt,
    uint32_t* dfm_rdy_x, uint32_t* dfm_rdy_inter, uint32_t* dfm_rdy_a,
    uint32_t* pflags, uint32_t* va_done_cnt, size_t va_done_u32,
    hipStream_t stream);

// GPU-side Phase-Aware Dual-Queue Gate (zero host sync, system-coherent sc0+sc1):
//   - `decode_gate_set`: Express stream sets *flag=1 at step entry, 0 at exit (<0.5 us).
//   - `bulk_phase_gate_wait`: SpatialBulk stream waits ONLY before BW/xGMI-heavy phases (MoE/AR)
//     while *flag!=0 (bounded by `max_spin_us` safety timeout); compute-bound FMHA/GEMMs skip gating!
//   - `gate_stats`: optional [4] uint64_t telemetry: [0]=waits, [1]=wait_cycles(100MHz), [2]=timeouts, [3]=fast_passes.
void decode_gate_set(uint32_t* flag, uint32_t value, hipStream_t stream);
void bulk_phase_gate_wait(
    const uint32_t* decode_active_flag, uint32_t max_spin_us, uint64_t* gate_stats, hipStream_t stream);

}  // namespace laminar::gpu
