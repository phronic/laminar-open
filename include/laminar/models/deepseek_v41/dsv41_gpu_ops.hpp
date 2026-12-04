// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace laminar::dsv41::ops {

/// Convert OCP FP8 E4M3FN weights `[N, K]` + UE8M0 scales `[N/32, K/32]` into
/// gfx942 FP8 E4M3FNUZ (`bias=8`, `0x80->0x00`) + FP32 scales (`2 * 2^(e-127)`)
/// and pack directly into `dsv41_fp8_block32` layout `[N/16, K_pad/128, 2, 4, 16, 2, 2, 4]`!
void pack_ocp_fp8_to_fnuz_b32(
    const uint8_t* w_ocp,        // [N, K] OCP E4M3FN
    const uint8_t* s_ue8m0,      // [N/32, K/32] UE8M0
    uint8_t* w_pack_out,         // [N/16, K_pad/128, 2048] E4M3FNUZ packed
    float* s_pack_out,           // [N/32, K_pad/32] FP32
    int N, int K, int K_pad,
    hipStream_t stream);

/// Pack OCP FP8 E4M3FN `[2048, 4096]` + UE8M0 `[64, 128]` into `dsv41_xgpu_o_mhc` `wo_a_fp8` layout:
/// `w_pack[2, 64, 32, 2048]`, `s_pack[2, 32, 128]` FP32.
void pack_ocp_wo_a_to_fnuz_b32(
    const uint8_t* w_ocp,        // [2048, 4096] OCP E4M3FN (rank's local 2 groups)
    const uint8_t* s_ue8m0,      // [64, 128] UE8M0
    uint8_t* w_pack_out,         // [2, 64, 32, 2048] E4M3FNUZ packed
    float* s_pack_out,           // [2, 32, 128] FP32
    hipStream_t stream);

/// Unpack block-32 FNUZ weights and their already-doubled FP32 scales to row-major
/// BF16 `[N, K]`. K is a multiple of 32; K_pad is the packed stride rounded up to 128.
void dequant_fnuz_b32_pack_to_bf16(
    const uint8_t* w_pack, const float* s_pack, uint16_t* out_bf16,
    int N, int K, int K_pad, hipStream_t stream);
/// Requantize block-32 OCP FP8 `[N, K]` + UE8M0 `[N/32, K/32]` into row-major per-row E4M3FNUZ `[N, K]` + FP32 `[N]`.
/// Enables native MI325X FP8 hipBLASLt GEMMs (2x TFLOPs vs BF16, zero per-layer dequant!).
void requant_ocp_b32_to_per_row_fp8(
    const uint8_t* w_ocp, const uint8_t* s_ue8m0,
    uint8_t* w_row_fp8, float* s_row_f32,
    int N, int K, hipStream_t stream);

/// Fused prefill `wqkv_a` split `[M, QR+D]` -> `q_lora_norm` (BF16 + optional per-row FP8) + `kv_norm+RoPE+V4_store`!
/// Replaces 7 separate kernels per layer (280 kernel launches per prefill chunk) with ONE pass!
void prefill_qkv_split_norm_rope_store_v4(
    const uint16_t* qkv_in,       // [M, QR + D] BF16
    const uint16_t* q_norm_w,     // [QR] BF16
    const uint16_t* kv_norm_w,    // [D] BF16
    const float* freqs_real,      // [max_pos, 64] FP32
    const int32_t* positions,     // [M]
    const int32_t* slots,         // [M]
    uint16_t* q_lora_bf16_out,    // [M, QR] BF16
    uint8_t* q_lora_fp8_out,      // optional [M, QR] E4M3FNUZ
    float* q_lora_fp8_s_out,      // optional [M] FP32
    uint8_t* swa_kv_cache,        // KVLayout.V4
    int M, int QR, int D, int page_size, int page_stride, float eps,
    hipStream_t stream);

/// Fused clamped SwiGLU `[M, 2*I]` -> per-row E4M3FNUZ `[M, I]` + `[M]` scale (eliminates intermediate BF16 round-trip!).
void clamped_swiglu_to_fp8(
    const uint16_t* gate_up, uint8_t* out_fp8, float* out_scale,
    int M, int I, float limit, hipStream_t stream);

/// Fused inverse RoPE on `attn_out[M, 16, 512]` + per-row E4M3FNUZ quant for each of 2 groups `[M, 4096]`!
void inv_rope_and_quant_woa_fp8(
    const uint16_t* attn_out, const float* freqs_real, const int32_t* positions,
    uint8_t* g0_fp8, float* g0_s, uint8_t* g1_fp8, float* g1_s,
    int M, hipStream_t stream);
/// Concatenate `[M, 1024]` + `[M, 1024]` BF16 -> per-row E4M3FNUZ `[M, 2048]` + `[M]` scale in ONE pass!
void concat_quant_2x1024_to_fp8(
    const uint16_t* z0, const uint16_t* z1,
    uint8_t* out_fp8, float* out_scale, int M, hipStream_t stream);


/// Fused mHC `post` + `pre_norm` + optional per-row E4M3FNUZ quant of `norm_out` + optional next `res_rsqrt`!
void mhc_post_pre_norm_quant_fp8(
    const uint16_t* sub_out, const uint16_t* res_in,
    const float* post, const float* comb,
    const float* pre_next, const uint16_t* norm_w,
    uint16_t* res_out, uint16_t* norm_out,
    uint8_t* norm_fp8_out, float* norm_fp8_s_out,
    int M, int H, float eps, hipStream_t stream,
    float* res_rsqrt_out = nullptr);

/// Fast 1-wave64 `rcpf` Sinkhorn(20) using pre-computed `res_rsqrt[M]` (eliminates 168 MB residual re-read!).
void mhc_mix_sinkhorn_from_rsqrt_f32(
    const float* mixes_raw, const float* res_rsqrt,
    const float* hc_scale, const float* hc_base,
    float* pre_out, float* post_out, float* comb_out,
    int M, int sinkhorn_iters, float hc_eps, hipStream_t stream);
/// Pack BF16 `[N, K]` (`N%16==0, K%64==0`) into `dsv41_compress_index` MFMA layout `[N/16, K/64, 2, 4, 16, 8]`.
void pack_bf16_mfma(
    const uint16_t* w_bf16,
    uint16_t* w_pack_out,
    int N, int K,
    hipStream_t stream);

/// Pack FP32 `hc_fn[24, 20480]` -> BF16 `[20, 2, 16, 2, 4, 16, 8]` for `dsv41_xgpu_o_mhc` & `dsv41_mxfp4_moe`.
void pack_hc_fn_f32_to_bf16(
    const float* hc_fn_f32,
    uint16_t* hc_fn_bf16_pack,
    hipStream_t stream);

/// Pack BF16 `markov_w2[width, 256]` -> `[ceil(width/16), 8, 4, 16, 2, 4]` BF16 for `dsv41_markov_draft`.
void pack_markov_w2_bf16(
    const uint16_t* w2_bf16,
    uint16_t* w2_pack_out,
    int width,
    hipStream_t stream);

/// Quantize BF16 LM head `[N, 5120]` -> `dsv41_tv_w8a16` per-row INT8 `[n64, 80, 4, 4, 16, 4, 4]` + `meta[n64*64, 2]` FP32.
void pack_lm_head_w8a16(
    const uint16_t* w_bf16,
    uint8_t* w_i8_pack_out,
    float* meta_out,
    int N,
    hipStream_t stream);

/// GPU-side prefill helpers (handling arbitrary M > 256 seamlessly!)
void rmsnorm_bf16_f32w(
    const uint16_t* x, const void* w, bool w_is_f32,
    uint16_t* out, int M, int H, float eps, hipStream_t stream);

void apply_rope_interleaved_bf16(
    uint16_t* x, int stride_elems, int n_heads, int head_dim, int rope_dim,
    const float* freqs_real, const int32_t* positions, int M, bool inverse,
    hipStream_t stream);

/// Write `[M, 512]` post-norm post-RoPE BF16 KV into paged `KVLayout.V4` cache (448 E4M3FNUZ + 64 BF16 + 7 UE8M0 + 1 pad).
void store_kv_v4_bf16(
    const uint16_t* kv_bf16,     // [M, 512]
    const int32_t* slots,        // [M] (< 0 skips)
    uint8_t* kv_cache,           // [num_pages, page_stride]
    int M, int page_size, int page_stride,
    bool fake_quant_fp4_e4m3,    // true for C1/C2 compressed KV, false for SWA KV
    hipStream_t stream);

/// Write `[M, 128]` post-norm post-RoPE BF16 index K into paged FP4 `index_k_cache` (64B E2M1 + 4B UE8M0).
void store_index_k_fp4_bf16(
    const uint16_t* k_bf16,      // [M, 128]
    const int32_t* slots,        // [M] (<= 0 skips)
    uint8_t* index_k_cache,      // [num_pages, idx_page_stride]
    int M, int idx_page_size, int idx_page_stride,
    hipStream_t stream);

/// Exact mHC `mix_stats + Sinkhorn(20)` for arbitrary M (prefill chunks of any size):
/// `x_hc[M, 4, 5120]` BF16, `hc_fn[24, 20480]` FP32, `hc_scale[3]` FP32, `hc_base[24]` FP32 ->
/// `pre[M, 4]`, `post[M, 4]`, `comb[M, 4, 4]` FP32.
void mhc_mix_sinkhorn_f32(
    const float* mixes_raw,      // [M, 24] FP32 (= F.linear(x_flat, hc_fn) * rsqrt)
    const float* hc_scale,       // [3]
    const float* hc_base,        // [24]
    float* pre_out,              // [M, 4]
    float* post_out,             // [M, 4]
    float* comb_out,             // [M, 4, 4]
    int M, int sinkhorn_iters, float hc_eps, hipStream_t stream);

/// Compute per-token rsqrt of flattened `[M, 20480]` BF16 residual and multiply `mixes_raw[M, 24]` in-place.
void mhc_scale_mixes_by_rsqrt(
    const uint16_t* x_hc, float* mixes_raw, int M, int hc_dim, float norm_eps, hipStream_t stream);
void mhc_scale_mixes_bf16_to_f32_rsqrt(
    const uint16_t* x_hc, const uint16_t* mixes_bf16, float* mixes_f32_out,
    int M, int hc_dim, float norm_eps, hipStream_t stream);
/// Fused rsqrt(x_hc) * mixes_raw + Sinkhorn(iters) -> pre/post/comb in ONE launch (saves 80 launches/40L!).
void mhc_rsqrt_sinkhorn_f32(
    const uint16_t* x_hc, const float* mixes_raw,
    const float* hc_scale, const float* hc_base,
    float* pre_out, float* post_out, float* comb_out,
    int M, int hc_dim, int sinkhorn_iters, float norm_eps, float hc_eps, hipStream_t stream);
/// mHC `hc_pre`: `y[M, H] = sum_k pre[M, k] * x[M, k, H]` + optional RMSNorm (`norm_w` nullable).
void mhc_pre_norm_bf16(
    const uint16_t* x_hc, const float* pre, const uint16_t* norm_w,
    uint16_t* out, int M, int H, float eps, hipStream_t stream);

/// mHC `hc_post`: `y[M, 4, H] = post[M, c] * sub[M, H] + sum_k comb[M, c, k] * res[M, k, H]`.
void mhc_post_bf16(
    const uint16_t* sub_out, const uint16_t* res_in,
    const float* post, const float* comb,
    uint16_t* res_out, int M, int H, hipStream_t stream);

/// Stream mean for DSpark target feature capture: `out[M, H] = 0.25 * sum_k x_hc[M, k, H]`.
void mhc_stream_mean_bf16(
    const uint16_t* x_hc, uint16_t* out, int M, int H, hipStream_t stream);

/// Expand `[M, H]` BF16 -> `[M, 4, H]` BF16 (`x.unsqueeze(1).repeat(1, 4, 1)`).
void expand_hc4_bf16(
    const uint16_t* in, uint16_t* out_hc, int M, int H, hipStream_t stream);

/// Exact `sqrtsoftplus` + `noaux_tc` router top-K supporting per-token VL `bias_vl`!
void dsv41_router_topk_vl(
    const float* logits,         // [M, E] FP32
    const float* bias_text,      // [E] FP32
    const float* bias_vl,        // [E] FP32 (nullable -> use bias_text)
    const int32_t* input_ids,    // [M] int32 (nullable -> text only)
    int32_t image_token_id,
    int32_t* out_ids,            // [M, topk]
    float* out_tw,               // [M, topk]
    float route_scale,
    int M, int E, int topk,
    hipStream_t stream);

/// Dequantize one routed MXFP4 expert (`w13` or `w2`) `[N, K/2]` + `[N, K/32]` UE8M0 -> BF16 `[N, K]` (prefill MoE).
void dequant_mxfp4_to_bf16(
    const uint8_t* w_fp4, const uint8_t* s_ue8m0,
    uint16_t* out_bf16, int N, int K, hipStream_t stream);

/// One TP4 expert: packed `[36, 40, 2176]` -> row-major `[1152, 5120]` (gate, then up).
void dequant_preshuffled_w13_to_bf16(
    const uint8_t* w13_p_expert, uint16_t* out_bf16, hipStream_t stream);

/// One TP4 expert: paired `[160, 9856]` -> row-major `[5120, 576]`.
void dequant_preshuffled_w2_to_bf16(
    const uint8_t* w2_p_expert, uint16_t* out_bf16, hipStream_t stream);

/// Clamped SwiGLU (`gate = min(g, limit)`, `up = clamp(u, -limit, limit)`), optional per-row weight `tw`.
void clamped_swiglu_bf16(
    const uint16_t* gate_up,     // [M, 2*I] or separate gate/up
    const uint16_t* up_opt,      // if non-null, gate_up is [M, I] gate and up_opt is [M, I] up
    const float* tw_opt,         // optional [M] scaling weight
    uint16_t* out,               // [M, I]
    int M, int I, float limit, hipStream_t stream);

/// Scatter-add weighted expert outputs into FP32 accumulator: `acc[tok_idx[r]] += expert_out[r]`.
void scatter_add_bf16_to_f32(
    const uint16_t* src, const int32_t* tok_idx, float* dst_f32,
    int rows, int H, hipStream_t stream);

/// Add BF16 vector into FP32 accumulator and write BF16 output: `out = bf16(acc_f32 + add_bf16)`.
void add_f32_bf16_to_bf16(
    const float* acc_f32, const uint16_t* add_bf16, uint16_t* out_bf16,
    int total_elems, hipStream_t stream);

/// Vision ViT GPU ops: 2D half-split RoPE (NeoX), exact GELU, 3x3 unfold aligner, bidirectional SDPA!
void vision_apply_2d_rope_bf16(
    uint16_t* q, uint16_t* k, const float* cos_tbl, const float* sin_tbl,
    int N, int n_heads, int head_dim, hipStream_t stream);

void vision_bidirectional_attn_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int N, int n_heads, int head_dim, hipStream_t stream);

void vision_unfold_3x3_bf16(
    const uint16_t* in_nhwc, uint16_t* out_unfold,
    int n_vit_h, int n_vit_w, int dim, int ds, hipStream_t stream);

void gelu_bias_bf16(
    uint16_t* x, const uint16_t* bias, int M, int D, hipStream_t stream);

void add_bias_bf16(
    uint16_t* x, const uint16_t* bias, int M, int D, hipStream_t stream);

void vision_swiglu_bf16(
    const uint16_t* gate_up, uint16_t* out, int M, int inter_dim, hipStream_t stream);

/// Overwrite image spans in `[M, H]` BF16 token embeddings with learned delimiters + aligner outputs.
void scatter_vision_span_bf16(
    uint16_t* h_tokens,          // [M, H]
    int span_start,
    const int8_t* types,         // [span_len] Dsv41TokenType
    int span_len,
    const uint16_t* img_start_w, // [H]
    const uint16_t* img_end_w,   // [H]
    const uint16_t* img_nl_w,    // [H]
    const uint16_t* aligned_img, // [n_img_tokens, H]
    int H, hipStream_t stream);

/// Engram gate for arbitrary M (prefill chunks > 64): exact signed-sqrt sigmoid gate + image bypass!
void engram_gate_bf16(
    const uint16_t* x_hc,        // [M, 4, H]
    const uint16_t* kv,          // [M, 5 * H] (first 4*H = keys, last H = value)
    const uint16_t* q_weight,    // [4, H]
    const uint16_t* k_weight,    // [4, H]
    const int32_t* input_ids,    // [M] (nullable)
    int32_t image_token_id,
    uint16_t* out_hc,            // [M, 4, H]
    int M, int H, float eps, hipStream_t stream);

/// Build SWA-128 causal indices `[M, 128]` for prefill/decode directly on GPU.
void build_swa_indices_i32(
    const int32_t* req_slots,    // [M] req row in req_to_token
    const int32_t* positions,    // [M]
    const int32_t* req_to_token, // [max_reqs, req_stride]
    int32_t* out_indices,        // [M, K1]
    int M, int K1, int window_size, int req_stride,
    hipStream_t stream);

/// C2 pair pooling for arbitrary prefill chunk `[M, 512]` (kv) & `[M, 512]` (score) -> pooled odd positions.
void c2_prefill_pool_store(
    const uint16_t* kv_bf16,     // [M, 512]
    const uint16_t* score_bf16,  // [M, 512]
    const float* norm_w_f32,     // [512] FP32
    const int32_t* positions,    // [M]
    const int32_t* req_ids,      // [M]
    float* state_kv_score,       // [max_reqs, ring_size, 1024] FP32
    uint16_t* out_latent_bf16,   // [M, 512] (valid at odd positions)
    int32_t* out_valid_mask,     // [M] (1 at odd pos, 0 at even pos)
    int M, int ring_size, float eps,
    hipStream_t stream);

/// 1-launch C2 pair pooling for arbitrary prefill chunk `[M, 1024]` interleaved (kv[512], score[512]):
/// eliminates 2 strided row copies + 546 serialized 15-token ring launches!
void c2_prefill_pool_fast(
    const uint16_t* kv_score_interleaved, // [M, 1024] BF16 (row i: [kv(512), score(512)])
    const float* norm_w_f32,              // [512] FP32
    const int32_t* positions,             // [M]
    const int32_t* req_ids,               // [M]
    float* state_kv_score,                // [max_reqs, ring_size, 1024] FP32
    uint16_t* out_latent_bf16,            // [M, 512] (valid at odd positions)
    int32_t* out_valid_mask,              // [M] (1 at odd pos, 0 at even pos)
    int M, int ring_size, float eps,
    hipStream_t stream);

/// Prefill RAD Q RoPE + per-32 FP4 fake-quant `[M, 32, 128]` BF16 in-place (replaces 86 serialized decode loops!).
void rad_prefill_q_rope_fq4_bf16(
    uint16_t* q_bf16,                     // [M, 32, 128] BF16 in-place
    const float* freqs_real,              // [max_pos, 64] FP32
    const int32_t* positions,             // [M]
    int M, int max_pos, hipStream_t stream);

/// Prefill RAD weights_proj scale `w_bf16[M, 32] *= head_weight_scale` in-place.
void scale_bf16_inplace(
    uint16_t* x, int n, float scale, hipStream_t stream);

/// Fused mHC `post` + `pre_norm` (eliminates writing and re-reading [M, 4, H] res_hc twice per sublayer!).
void mhc_post_pre_norm_bf16(
    const uint16_t* sub_out, const uint16_t* res_in,
    const float* post, const float* comb,
    const float* pre_next, const uint16_t* norm_w,
    uint16_t* res_out, uint16_t* norm_out,
    int M, int H, float eps, hipStream_t stream);

/// Build DSpark bidirectional draft block SWA indices `[B*5, 136]` (up to 128 window + 5 draft block tokens).
void build_dspark_draft_swa_indices_i32(
    const int32_t* req_slots,    // [B]
    const int32_t* anchor_pos,   // [B] last committed position in window (next draft pos = anchor_pos + 1..5)
    const int32_t* draft_slots,  // [B, 5] temporary KV slots holding the 5 draft block tokens
    const int32_t* req_to_token, // [max_reqs, req_stride]
    int32_t* out_indices,        // [B*5, K1]
    int B, int block_size, int K1, int window_size, int req_stride,
    hipStream_t stream);
/// Simple row-copy / residual add / cast helpers.
void residual_add_bf16(uint16_t* dst, const uint16_t* src, int n, hipStream_t stream);
void fp32_to_bf16(const float* src, uint16_t* dst, int n, hipStream_t stream);
void embed_lookup_shard_bf16(
    const int32_t* ids, const uint16_t* w_shard, uint16_t* out,
    int M, int H, int vocab_start, int vocab_end, hipStream_t stream);
void p2p_allreduce_bf16_tp4(
    uint16_t* const peer_ptrs[4], uint16_t* out_local, int total_elems, hipStream_t stream);
void xgmi_allreduce_bf16_tp4_prefill(
    uint16_t* const in_ptrs[4], uint16_t* const out_ptrs[4],
    uint32_t* const flg_ptrs[4], int rank, int total_elems, uint32_t epoch, hipStream_t stream);
void xgmi_allgather_i32_tp4_prefill(
    int32_t* const idx_ptrs[4], int32_t* const cand_ptrs[4],
    uint32_t* const flg_ptrs[4], int rank, int M, int slice_m,
    int idx_cols, int cand_cols, uint32_t epoch, hipStream_t stream);
void gather_rows_bf16(
    const uint16_t* src, const int32_t* indices, uint16_t* out, int rows, int H, hipStream_t stream);
void p2p_allreduce_bf16_tp8(
    uint16_t* const peer_ptrs[8], uint16_t* out_local, int total_elems, hipStream_t stream);
void copy_strided_rows_bf16(
    const uint16_t* src, int src_stride, uint16_t* dst, int dst_stride, int rows, int width, hipStream_t stream);
void dspark_cat3_copy_bf16(
    const uint16_t* src_row_mean, uint16_t* dst_3x, int slot_idx, int M, int H, hipStream_t stream);
void fill_i32(int32_t* dst, int32_t val, int n, hipStream_t stream);
void build_prefill_comp_indices_short(
    const int32_t* req_slots, const int32_t* positions, const int32_t* req_to_token,
    int32_t* out_indices, int M, int topk, int ratio, int req_stride, hipStream_t stream);

/// Exact per-shard BF16 logit argmax across `[M, shard_rows]` -> writes local max value & global vocab ID (tie: lowest ID).
void shard_argmax_bf16_rows(
    const uint16_t* logits_bf16, int M, int shard_rows, int vocab_start,
    float* out_val, int32_t* out_idx, hipStream_t stream);

/// Batched GPU Engram n-gram hasher for arbitrary `B * W` verify rows (bit-for-bit identical to Dsv41EngramHasher::hash_single).
void compute_engram_hashes_batch(
    const int32_t* verify_ids, const int32_t* verify_pos, const int32_t* engram_hist_b4,
    const int32_t* token_map, const int64_t* multipliers, const int64_t* primes, const int64_t* offsets,
    int64_t* out_l0, int64_t* out_l1,
    int B, int W, int vocab_size, int pad_token_id, int pad_comp_id, int image_token_id,
    hipStream_t stream);

}  // namespace laminar::dsv41::ops
