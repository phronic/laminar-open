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

// Generic paged causal Full & Sliding-Window attention with optional learned attention_sink_bias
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

// Build `[max_pos, rotary_dim]` BF16 `[cos, sin]` table on GPU
void build_rope_cache_bf16(
    uint16_t* out, int max_pos, int rotary_dim, double theta, hipStream_t stream);

// Generic FP8 weight conversion helpers
// 1. E4M3FN -> E4M3FNUZ + scale
void convert_e4m3fn_to_fnuz(const uint8_t* src, uint8_t* dst, size_t n, hipStream_t stream);
void scale_f32(const float* src, float* dst, float mult, size_t n, hipStream_t stream);
// 2. Dequant block-128 FP8 E4M3FNUZ [N, K] + scale [ceil(N/128), ceil(K/128)] -> BF16 [N, K]
void dequant_fp8_blk128_to_bf16(
    const uint8_t* w_fnuz, const float* s_2x, uint16_t* out_bf16,
    int N, int K, hipStream_t stream);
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
// 15b. GPU-side fused logit transforms (XGrammar bitmask + sparse penalties + sparse logit_bias + min_tokens EOS mask)
//      Applied in-place to sharded/local FP32 logits [M, shard_rows] BEFORE `shard_topk64_lse_f32` so constrained,
//      penalized, biased, and logprob requests NEVER download 300 MB of FP32 logits over PCIe!
struct alignas(16) GpuLogitRowTransform {
    float rep_penalty;      // 1.0f = off
    float pres_penalty;     // 0.0f = off
    float freq_penalty;     // 0.0f = off
    int32_t bitmask_row;    // >=0 -> row index into `bitmasks [num_mask_rows, bitmask_stride]`, -1 = no grammar mask
    int32_t pen_offset;     // Start index into `pen_tok_ids` / `pen_tok_counts`
    int32_t pen_count;      // Number of unique past tokens for this row
    int32_t bias_offset;    // Start index into `bias_tok_ids` / `bias_vals`
    int32_t bias_count;     // Number of sparse logit_bias entries (incl. -inf EOS suppression for min_tokens!)
};
static_assert(sizeof(GpuLogitRowTransform) == 32, "GpuLogitRowTransform must be 32 bytes");

void apply_logit_transforms_f32(
    float* logits_shard,                  // [M, shard_rows] FP32 (modified in-place!)
    const GpuLogitRowTransform* rows,     // [M] per-row transform descriptors
    const int32_t* bitmasks,              // [num_mask_rows, bitmask_stride] int32 bitmask (nullable)
    int bitmask_stride,                   // int32 words per row ((vocab_size + 31) / 32)
    const int32_t* pen_tok_ids,           // Flattened unique history token IDs (nullable)
    const int32_t* pen_tok_counts,        // Output-only counts parallel to pen_tok_ids (0 = prompt-only: rep_penalty only; >0 = rep + pres + freq*cnt)
    const int32_t* bias_tok_ids,          // Flattened sparse bias/EOS-suppress token IDs (nullable)
    const float* bias_vals,               // Flattened bias values (-1e30f or -inf for hard suppress) (nullable)
    int shard_offset,                     // rank * shard_rows
    int shard_rows,
    int M,
    hipStream_t stream);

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

// IPC byte size per GPU for tp_verify_reject_advance / tp_draft_post_advance (2 parity banks x tp ranks)
size_t batch_verify_ipc_bytes(int tp = 4);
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
    int32_t* out_valid_rows = nullptr,  // optional [1] int32 active compacted row count M_active
    int64_t pad_token_id = 0);          // safe token ID for inactive padded rows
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

// Generalized TP4/TP8 Zero-CPU Verify + Greedy/Stochastic Philox4x32 Rejection Sampling + Advance
void tp_verify_reject_advance_gpu(
    uint8_t* const* ipc_ptrs,        // [tp] peer IPC buffers (tp = 4 or 8)
    int tp,
    uint32_t* ctl,
    int rank,
    int B_pad,
    int block_size,
    int head_mode,
    const int32_t* active_b_ptr,
    const int64_t* pred_ids_i64,
    const float* argmax_vals,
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
    hipStream_t stream,
    const int32_t* dyn_q_offsets = nullptr);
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
    int draft_sliding_window = 1024);  // nonpositive keeps the entire prefix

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

// Generalized TP4/TP8 Post-Draft argmax merge + update cand_tokens[b, 1..W-1] + advance burst step counter.
void tp_draft_post_advance_gpu(
    uint8_t* const* ipc_ptrs,        // [tp] peer IPC buffers (tp = 4 or 8)
    int tp,
    uint32_t* ctl,
    int rank,
    int B_pad,
    int block_size,
    bool use_pre_reduced_i64,
    const int32_t* active_b_ptr,
    const int64_t* draft_next_i64,
    const float* argmax_vals,
    const int32_t* argmax_ids,
    int32_t* cand_tokens,
    GpuSamplingParam* sp,
    int32_t* step_idx_ptr,
    int32_t* out_final_drafts,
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
    float* out_ep_hist,              // [B, ep_size] float counts per EP rank (overwritten per call)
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

// Multi-GPU (TP4 or TP8) P2P BF16 All-Reduce (sums tp_size rank buffers on GPU0 and broadcasts back via xGMI P2P!)
void tp_p2p_allreduce_bf16(
    uint16_t* const* ptrs, int tp_size, uint16_t* scratch_g0, size_t num_elems, const hipStream_t* streams);
void tp4_p2p_allreduce_bf16(
    uint16_t* ptrs[4], uint16_t* scratch_g0, size_t num_elems, hipStream_t streams[4]);

// P2P xGMI KV head gather/scatter for seamless TP <-> DP hot-switching (runs on owning GPU!)
// Generalized Gather: copies [count] slots from `num_peers` (4 or 8) TP KV slabs [kv_cap, nkv_per_peer, D]
// into local DP slab [kv_cap, num_peers*nkv_per_peer, D].
// (For TP8 Full-Attn with 2x replicated KV heads, pass the 4 canonical peer pointers with num_peers=4.)
void gather_kv_tp_to_dp_bf16(
    const uint16_t* const* src_peers, int num_peers, uint16_t* dst_dp,
    const int32_t* slots, int count, int nkv_per_peer, int head_dim, hipStream_t stream,
    const int32_t* src_slots = nullptr, bool src_is_fp8 = false);
void gather_kv_tp4_to_dp4_bf16(
    const uint16_t* const src_peers[4], uint16_t* dst_dp4,
    const int32_t* slots, int count, int nkv_tp4, int head_dim, hipStream_t stream,
    const int32_t* src_slots = nullptr, bool src_is_fp8 = false);
// Generalized Scatter: copies head slice `src_slice_idx` (0..num_slices-1) from owner's DP KV slab
// [kv_cap, num_slices*nkv_dst, D] into local TP slab [kv_cap, nkv_dst, D].
// (For TP8 Full-Attn, pass num_slices=4, src_slice_idx=rank/2; for TP8 SWA/DFlash, pass num_slices=8, src_slice_idx=rank.)
void scatter_kv_dp_to_tp_bf16(
    const uint16_t* src_dp, uint16_t* dst_tp,
    const int32_t* slots, int count, int num_slices, int src_slice_idx, int nkv_dst, int head_dim, hipStream_t stream,
    const int32_t* dst_slots = nullptr, bool dst_is_fp8 = false);
void scatter_kv_dp4_to_tp4_bf16(
    const uint16_t* src_dp4, uint16_t* dst_tp4,
    const int32_t* slots, int count, int dst_rank, int nkv_tp4, int head_dim, hipStream_t stream,
    const int32_t* dst_slots = nullptr, bool dst_is_fp8 = false);
//   - `decode_gate_set`: Express stream sets *flag=1 at step entry, 0 at exit (<0.5 us).
//   - `bulk_phase_gate_wait`: SpatialBulk stream waits ONLY before BW/xGMI-heavy phases (MoE/AR)
//     while *flag!=0 (bounded by `max_spin_us` safety timeout); compute-bound FMHA/GEMMs skip gating!
//   - `gate_stats`: optional [4] uint64_t telemetry: [0]=waits, [1]=wait_cycles(100MHz), [2]=timeouts, [3]=fast_passes.
void decode_gate_set(uint32_t* flag, uint32_t value, hipStream_t stream);
void bulk_phase_gate_wait(
    const uint32_t* decode_active_flag, uint32_t max_spin_us, uint64_t* gate_stats, hipStream_t stream);

}  // namespace laminar::gpu
