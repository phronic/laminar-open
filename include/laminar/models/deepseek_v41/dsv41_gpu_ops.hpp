// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace laminar::dsv41::ops {

/// Accumulate routed expert contributions into an initialized FP32 shared-expert
/// output [M,5120]. inter_q is BF16 [M*topk,2304/tp]; w2_p uses the grouped
/// W2 V4 layout for tp=4 or 8. Slots in each group (stride 16) are token*topk+k.
/// Activation quantization is internal; no scale buffer or workspace is required.
void dsv41_grouped_dn_10wg_f32_atomic(
    const uint16_t* inter_q, const uint8_t* w2_p, const float* tw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots,
    const int32_t* num_grps, float* out_f32, int M, int topk, int tp, hipStream_t stream);

/// Bit-exact BF16 -> FP32 widening of n elements, including an incomplete vector tail.
void copy_bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, size_t n, hipStream_t stream);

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
/// Fused inverse RoPE on `attn_out[M, 8, 512]` + per-row E4M3FNUZ quant for TP8's 1 local group `[M, 4096]`!
void inv_rope_and_quant_woa_fp8_tp8(
    const uint16_t* attn_out, const float* freqs_real, const int32_t* positions,
    uint8_t* g0_fp8, float* g0_s, int M, hipStream_t stream);

/// Quantize contiguous BF16 [M,1024] to E4M3FNUZ with one FP32 scale per row.
/// Input and output have at least 16- and 8-byte alignment, respectively.
void quant_per_token_fp8_fnuz_fast(const uint16_t* x, uint8_t* out, float* scale, int M, hipStream_t stream);

/// Concatenate `[M, 1024]` + `[M, 1024]` BF16 -> per-row E4M3FNUZ `[M, 2048]` + `[M]` scale in ONE pass!
void concat_quant_2x1024_to_fp8(
    const uint16_t* z0, const uint16_t* z1,
    uint8_t* out_fp8, float* out_scale, int M, hipStream_t stream);


// res[M,20480] * fn[24,20480]^T -> raw[M,24], optionally also computing
// rsqrt(mean(res^2)+eps) per row. Workspace is caller-owned, nonaliasing;
// this capacity covers all M <= max_rows (including unaligned tail batches).
constexpr size_t mhc_mix_workspace_floats(int max_rows) { return size_t(max_rows) * 40 * 25; }
void mhc_mix_gemm_bf16_f32(const uint16_t* res, const uint16_t* fn,
    float* raw, float* workspace, float* res_rsqrt_out, int M, float eps, hipStream_t stream);

// Append-only extension of the MiMo prefill AR argument block, not a change
// to its ABI. resid/out_resid are the four-channel residuals; out, gamma,
// out_fp8 and out_fp8_s describe the optional normalized outputs. Requires
// mode=2, fused_op=5, H=5120 and M divisible by the compiled TP. Raw mixes,
// input rsqrt, scales, bases and both residual pointers are mandatory.
// pre_out_save, res_rsqrt_out and the paired EO outputs are optional;
// res_rsqrt_in and res_rsqrt_out may alias.
template<class ArParams>
struct Dsv41PrefillArMhcParams {
    ArParams ar;
    const float *mixes_raw, *res_rsqrt_in, *hc_scale, *hc_base;
    float *pre_out_save, *res_rsqrt_out;
    uint32_t* xq_eo_out;
    float* xs_eo_out;
    int sinkhorn_iters;
    float hc_eps;
};

/// Fused mHC `post` + `pre_norm` + optional per-row E4M3FNUZ quant of `norm_out` + optional next `res_rsqrt`!
void mhc_post_pre_norm_quant_fp8(
    const uint16_t* sub_out, const uint16_t* res_in,
    const float* post, const float* comb,
    const float* pre_next, const uint16_t* norm_w,
    uint16_t* res_out, uint16_t* norm_out,
    uint8_t* norm_fp8_out, float* norm_fp8_s_out,
    int M, int H, float eps, hipStream_t stream,
    float* res_rsqrt_out = nullptr,
    uint32_t* xq_eo_out = nullptr,
    float* xs_eo_out = nullptr,
    const float* mixes_raw = nullptr,
    const float* res_rsqrt_in = nullptr,
    const float* hc_scale = nullptr,
    const float* hc_base = nullptr,
    float* pre_out_save = nullptr,
    int sinkhorn_iters = 20,
    float hc_eps = 1e-6f);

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

/// Normalize and rotate idx_k[M,128] and rotate latent[M,512] in place, then
/// store index FP4 (slot > 0) and compressed V4 (slot >= 0) in one launch.
void kv_src_norm_rope_store_v4_fp4(uint16_t* idx_k, const float* idx_norm_w,
    uint16_t* latent, const float* freqs, const int32_t* pos, const int32_t* slots,
    uint8_t* idx_cache, uint8_t* kv_cache, int M, int idx_page_size, int idx_page_stride,
    int page_size, int page_stride, float eps, hipStream_t stream);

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
    hipStream_t stream,
    const int32_t* req_swa_ring = nullptr,
    int swa_ring_stride = 0,
    const int32_t* req_chunk_start = nullptr,
    const int32_t* req_tmp_base = nullptr);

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
    hipStream_t stream,
    const int32_t* req_swa_ring = nullptr,
    int swa_ring_stride = 0);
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
void xgmi_allreduce_bf16_tp8_prefill(
    uint16_t* const in_ptrs[8], uint16_t* const out_ptrs[8],
    uint32_t* const flg_ptrs[8], int rank, int total_elems, uint32_t epoch, hipStream_t stream);
void xgmi_allgather_i32_tp8_prefill(
    int32_t* const idx_ptrs[8], int32_t* const cand_ptrs[8],
    uint32_t* const flg_ptrs[8], int rank, int M, int slice_m,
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

/// Fixed-width verify trees: row b*W+j has a request-local parent (-1 for root).
/// Prefix indices come from the request table; speculative indices only from ancestors.
void build_hb_tree_swa_indices_i32(
    const int32_t* req_ids, const int32_t* positions, const int32_t* verify_loc,
    const int32_t* tree_parent, const int32_t* req_to_token, int32_t* out_indices,
    int B, int W, int topk, int window_size, int req_stride, hipStream_t stream,
    const int32_t* req_swa_ring = nullptr, int swa_ring_stride = 0);
void build_hb_tree_comp_idx_short_i32(
    const int32_t* req_ids, const int32_t* positions, const int32_t* verify_loc,
    const int32_t* tree_parent, const int32_t* req_to_tbl, int32_t* out_indices,
    int B, int W, int topk, int ratio, int req_stride, hipStream_t stream);
void compute_hb_tree_engram_hashes(
    const int32_t* verify_ids, const int32_t* verify_pos, const int32_t* tree_parent,
    const int32_t* engram_hist_b4, const int32_t* token_map, const int64_t* mult,
    const int64_t* primes, const int64_t* offsets, int64_t* out_l1, int64_t* out_l14,
    int B, int W, int vocab_size, int pad_id, int comp_pad_id, int image_token_id, hipStream_t stream);

/// Stage every node's [kv(512), score(512)] in FP32 without modifying committed ring state.
void c2_prefill_pool_tree_fast(
    const uint16_t* kv_score, const float* norm_w_f32, const int32_t* positions,
    const int32_t* req_ids, const int32_t* tree_parent, const float* state_kv_score,
    float* c2_scratch_out, uint16_t* out_latent, int32_t* out_valid,
    int B, int W, int ring_size, float eps, hipStream_t stream);

/// Packed verify trees launch M_total rows. row_base[m] is the flat root row
/// and tree_parent[m] is local to that root. For Engram, row_req_idx[m] indexes
/// the batch's B history records (it is not a cache request ID).
/// Passing null row_base selects the original B * W layout.
void build_hb_tree_swa_indices_i32(
    const int32_t* req_ids, const int32_t* positions, const int32_t* verify_loc,
    const int32_t* tree_parent, const int32_t* req_to_token, int32_t* out_indices,
    int B, int W, int topk, int window_size, int req_stride, hipStream_t stream,
    const int32_t* row_base, int M_total,
    const int32_t* req_swa_ring = nullptr, int swa_ring_stride = 0);
void build_hb_tree_comp_idx_short_i32(
    const int32_t* req_ids, const int32_t* positions, const int32_t* verify_loc,
    const int32_t* tree_parent, const int32_t* req_to_tbl, int32_t* out_indices,
    int B, int W, int topk, int ratio, int req_stride, hipStream_t stream,
    const int32_t* row_base, int M_total);
void compute_hb_tree_engram_hashes(
    const int32_t* verify_ids, const int32_t* verify_pos, const int32_t* tree_parent,
    const int32_t* engram_hist_b4, const int32_t* token_map, const int64_t* mult,
    const int64_t* primes, const int64_t* offsets, int64_t* out_l1, int64_t* out_l14,
    int B, int W, int vocab_size, int pad_id, int comp_pad_id, int image_token_id, hipStream_t stream,
    const int32_t* row_base, const int32_t* row_req_idx, int M_total);
void c2_prefill_pool_tree_fast(
    const uint16_t* kv_score, const float* norm_w_f32, const int32_t* positions,
    const int32_t* req_ids, const int32_t* tree_parent, const float* state_kv_score,
    float* c2_scratch_out, uint16_t* out_latent, int32_t* out_valid,
    int B, int W, int ring_size, float eps, hipStream_t stream,
    const int32_t* row_base, int M_total);

struct HbTreeCompactPools {
    uint8_t* swa[40];
    uint8_t* comp[4];
    uint8_t* idx[4];
    float* c2_state[3];
    const float* c2_scratch[3];
};

/// keep_* describe accepted rows in commit order; later rows win on state-ring wrap.
/// Slots refer to disjoint scratch/canonical physical slots (unshifted, matching store_kv_v4/store_index_k).
void compact_hb_tree_kv_batch(
    const HbTreeCompactPools& pools, const int32_t* keep_row, const int32_t* keep_src_slot,
    const int32_t* keep_dst_slot, const int32_t* keep_pos, const int32_t* keep_req,
    int n_keep, int kv_page_size, int kv_page_stride, int idx_page_size, int idx_page_stride,
    int c2_ring_size, hipStream_t stream,
    const int32_t* keep_swa_src_slot = nullptr, const int32_t* keep_swa_dst_slot = nullptr);

/// Copy `n_slots` KVLayout.V4 slots from `src_slots[i]` -> `dst_slots[i]` across `num_pools` pools in 1 launch.
void copy_swa_slots_batch(
    uint8_t* const* pools_dev, int num_pools,
    const int32_t* src_slots, const int32_t* dst_slots, int n_slots,
    int page_size, int page_stride, hipStream_t stream);

/// Pack/unpack arbitrary KVLayout.V4 (584 B/slot) and Index-K FP4 (68 B/slot) GPU slots <-> contiguous flat buffer.
void gather_kv_v4_slots_to_flat(
    const uint8_t* pool, const int32_t* slots, uint8_t* flat_out, int n_slots,
    int page_size, int page_stride, hipStream_t stream);
void scatter_flat_to_kv_v4_slots(
    const uint8_t* flat_in, const int32_t* slots, uint8_t* pool, int n_slots,
    int page_size, int page_stride, hipStream_t stream);
void gather_idxk_slots_to_flat(
    const uint8_t* pool, const int32_t* slots, uint8_t* flat_out, int n_slots,
    int page_size, int page_stride, hipStream_t stream);
void scatter_flat_to_idxk_slots(
    const uint8_t* flat_in, const int32_t* slots, uint8_t* pool, int n_slots,
    int page_size, int page_stride, hipStream_t stream);
}  // namespace laminar::dsv41::ops

#if defined(LAMINAR_DSV41_MHC_DEVICE)
// Shared by the standalone epilogue and the in-collective LDS row consumer.
namespace laminar::dsv41::ops::mhc_device {
using B8 = uint16_t __attribute__((ext_vector_type(8)));
__device__ __forceinline__ float unpack(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ __forceinline__ uint16_t pack(float x) {
    uint32_t u = __float_as_uint(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// Use DPP quad broadcasts for row sums; only column broadcasts cross quads.
template<int Mask, int Index>
__device__ __forceinline__ float broadcast(float x) {
    if constexpr (Mask == 28)
        return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), Index*0x55, 15, 15, false));
    else
        return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), Mask | (Index << 5)));
}
__device__ __forceinline__ void sinkhorn(const float* raw, float rsq, const float* scale,
    const float* base, float* hc, float* pre_save, int iters, float eps) {
    const int lane = threadIdx.x;
    if (lane < 8) {
        const float v = __builtin_amdgcn_rcpf(1.f + __expf(-(scale[lane >> 2] * (raw[lane] * rsq) + base[lane])));
        hc[lane] = lane < 4 ? v : 2.f * v;
        if (pre_save && lane < 4) pre_save[lane] = v;
    }
    if (lane < 16) {
        float v = __expf(scale[2] * (raw[8 + lane] * rsq) + base[8 + lane]);
        float ir = __builtin_amdgcn_rcpf(eps + broadcast<28,0>(v) + broadcast<28,1>(v)
                                           + broadcast<28,2>(v) + broadcast<28,3>(v));
        for (int i = 0;;) {
            // In the scalar reference clang contracts the normalized column
            // sum as three FMAs, seeded by its second row's rounded product.
            const float r = v * ir;
            float sum = fmaf(broadcast<19,0>(v), broadcast<19,0>(ir), broadcast<19,4>(r));
            sum = fmaf(broadcast<19,8>(v), broadcast<19,8>(ir), sum);
            sum = fmaf(broadcast<19,12>(v), broadcast<19,12>(ir), sum);
            const float prev = v;
            v = r * __builtin_amdgcn_rcpf(sum + eps);
            if (++i >= iters || (i > 1 && !__ballot(v != prev))) break;
            ir = __builtin_amdgcn_rcpf(broadcast<28,0>(v) + broadcast<28,1>(v)
                                     + broadcast<28,2>(v) + broadcast<28,3>(v) + eps);
        }
        hc[8 + lane] = v;
    }
}

struct RowScratch { float hc[24], sq[10], rsq[10], amax[10]; };
struct RowArgs {
    const uint16_t *res, *gamma;
    uint16_t *res_out, *norm;
    uint8_t* fp8;
    float *fp8_s, *rsqrt_out;
    uint32_t* eo;
    float* eo_s;
    const float *raw, *rsqrt_in, *scale, *base, *post, *comb, *pre;
    float* pre_save;
    int iters;
    float eps, hc_eps;
};

// One WG owns all 5120 columns. AR supplies its local BF16-rounded row
// through LDS, while the separate launch supplies a pointer into global sub.
template<int T>
__device__ __forceinline__ void row(const RowArgs& a, int m, int H, const B8* sub, RowScratch& s) {
    constexpr int Iter = (640 + T - 1) / T;
    const int tid = threadIdx.x, n8 = H / 8;
    const size_t row8 = size_t(m) * n8;
    // Issue the first payload reads before wave 0 enters Sinkhorn. The other
    // waves otherwise arrive at the barrier without an outstanding HBM load.
    B8 first_sub{}, first_res[4]{};
    if (tid < n8) {
        first_sub = sub[tid];
#pragma unroll
        for (int h = 0; h < 4; ++h)
            first_res[h] = reinterpret_cast<const B8*>(a.res)[4*row8 + h*n8 + tid];
    }
    if (a.raw) {
        if (tid < 16)
            sinkhorn(a.raw + m * 24, a.rsqrt_in[m], a.scale, a.base, s.hc,
                     a.pre_save ? a.pre_save + m * 4 : nullptr, a.iters, a.hc_eps);
    } else if (tid < 24) {
        s.hc[tid] = tid < 4 ? (a.pre ? a.pre[m * 4 + tid] : float(tid == 0))
                  : tid < 8 ? a.post[m * 4 + tid - 4] : a.comb[m * 16 + tid - 8];
    }
    __syncthreads();
    B8 cached[Iter];
    // Fixed logical 512-column sums make AR+epilogue and the standalone
    // epilogue bit-identical even when launched with different WG sizes.
#pragma unroll
    for (int t = 0; t < Iter; ++t) {
        const int i = tid + T * t;
        float sq = 0, channel_sq[4]{};
        if (i < n8) {
            B8 rv[4], y[4], cb;
            const B8 sv = t == 0 ? first_sub : sub[i];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                rv[h] = t == 0 ? first_res[h] : reinterpret_cast<const B8*>(a.res)[4 * row8 + h * n8 + i];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f[4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    y[h][k] = pack(s.hc[4+h] * unpack(sv[k]) + s.hc[8+h] * unpack(rv[0][k])
                        + s.hc[12+h] * unpack(rv[1][k]) + s.hc[16+h] * unpack(rv[2][k]) + s.hc[20+h] * unpack(rv[3][k]));
                    f[h] = unpack(y[h][k]);
                    if (a.rsqrt_out) channel_sq[h] = fmaf(f[h], f[h], channel_sq[h]);
                }
                cb[k] = pack(s.hc[0]*f[0] + s.hc[1]*f[1] + s.hc[2]*f[2] + s.hc[3]*f[3]);
                sq = fmaf(unpack(cb[k]), unpack(cb[k]), sq);
            }
#pragma unroll
            for (int h = 0; h < 4; ++h)
                reinterpret_cast<B8*>(a.res_out)[4 * row8 + h * n8 + i] = y[h];
            cached[t] = cb;
        }
        float rsq = (channel_sq[0] + channel_sq[1]) + (channel_sq[2] + channel_sq[3]);
#pragma unroll
        for (int d = 32; d; d >>= 1) {
            sq += __shfl_xor(sq, d);
            if (a.rsqrt_out) rsq += __shfl_xor(rsq, d);
        }
        if (!(tid & 63) && i < 640) { s.sq[i >> 6] = sq; s.rsq[i >> 6] = rsq; }
    }
    __syncthreads();
    float sum = 0, rsum = 0;
#pragma unroll
    for (int w = 0; w < 10; ++w) {
        sum += s.sq[w];
        if (a.rsqrt_out) rsum += s.rsq[w];
    }
    if (!tid && a.rsqrt_out) a.rsqrt_out[m] = rsqrtf(rsum / float(4 * H) + a.eps);
    const float inv = rsqrtf(sum / float(H) + a.eps);
    float am = 0;
#pragma unroll
    for (int t = 0; t < Iter; ++t) {
        const int i = tid + T * t;
        if (i < n8) {
            B8 y = cached[t];
            if (a.gamma) {
                const B8 w = reinterpret_cast<const B8*>(a.gamma)[i];
                float kam = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    y[k] = pack(unpack(y[k]) * inv * unpack(w[k]));
                    kam = fmaxf(kam, fabsf(unpack(y[k])));
                }
                am = fmaxf(am, kam);
                cached[t] = y;
                if (a.eo) {
#pragma unroll
                    for (int d = 1; d < 16; d <<= 1) kam = fmaxf(kam, __shfl_xor(kam,d));
                    const float scale = fmaxf(kam, 1e-10f) * (1.f / 240.f);
                    const int l = i & 15;
                    if (!l) a.eo_s[(row8 + i) >> 4] = scale;
                    const float ki = __builtin_amdgcn_rcpf(scale);
                    uint32_t even = 0, odd = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint32_t q = __builtin_amdgcn_cvt_pk_fp8_f32(unpack(y[2*k])*ki, unpack(y[2*k+1])*ki, 0, false);
                        even |= (q & 255) << (8*k); odd |= ((q >> 8) & 255) << (8*k);
                    }
                    reinterpret_cast<uint2*>(a.eo)[row8 + (i & ~15) + (l & 3)*4 + (l >> 2)] = make_uint2(even,odd);
                }
            }
            if (a.norm) reinterpret_cast<B8*>(a.norm)[row8 + i] = y;
        }
    }
    if (a.fp8 && a.gamma) {
#pragma unroll
        for (int d = 32; d; d >>= 1) am = fmaxf(am, __shfl_xor(am,d));
        if (!(tid & 63)) s.amax[tid >> 6] = am;
        __syncthreads();
        am = 1e-10f;
#pragma unroll
        for (int w = 0; w < T/64; ++w) am = fmaxf(am, s.amax[w]);
        if (!tid) a.fp8_s[m] = am * (1.f / 240.f);
        const float qi = 240.f / am;
#pragma unroll
        for (int t = 0; t < Iter; ++t) {
            const int i = tid + T*t;
            if (i < n8) {
                const B8 y = cached[t];
                uint32_t q[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    int lo = __builtin_amdgcn_cvt_pk_fp8_f32(unpack(y[k*4])*qi,unpack(y[k*4+1])*qi,0,false);
                    q[k] = __builtin_amdgcn_cvt_pk_fp8_f32(unpack(y[k*4+2])*qi,unpack(y[k*4+3])*qi,lo,true);
                }
                reinterpret_cast<uint2*>(a.fp8)[row8 + i] = make_uint2(q[0],q[1]);
            }
        }
    }
}
} // namespace laminar::dsv41::ops::mhc_device
#endif
