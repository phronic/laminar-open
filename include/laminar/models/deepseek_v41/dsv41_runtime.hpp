// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/runtime/gpu_runtime.hpp"
#include "laminar/models/deepseek_v41/dsv41_aql_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <string>

namespace laminar::dsv41 {

// ============================================================================
// Exact C ABI Parameter Structs matching the 7 Furnace DeepSeek-V4.1 HIP libs
// Verified against each library's `*_params_size()` at `dlopen` time!
// ============================================================================

struct Fp8B32LinearParams {
    const void* x;
    const void* w_pack;
    const void* s_pack;
    void* out;
    void* sk_part;
    const void* norm_w;
    int M, N, K, K_pad;
    float norm_eps;
};

struct Fp8B32WqBRopeParams {
    const void* x;
    const void* w_pack;
    const void* s_pack;
    const void* freqs_real;
    const void* positions;
    void* out;
    int M, N, K, K_pad, pos_i64;
};

struct Fp8B32AttnFrontFusedParams {
    const void* x;
    const void* wqkv_w;
    const void* wqkv_s;
    const void* q_norm_w;
    const void* kv_norm_w;
    const void* wqb_w;
    const void* wqb_s;
    const void* freqs_real;
    const void* positions;
    const void* swa_loc;
    void* kv_cache;
    void* partial;
    void* q_lora_out;
    void* q_out;
    void* ctl;
    void* bank;
    int q_lora_rank, page_size, page_stride, M, pos_i64;
    float eps;
};


struct Fp8B32Bf16LmHeadParams {
    const void* x;
    const void* w;
    const void* w_pack_k128n;
    void* out;
    int M, N, K, out_fp32;
};

struct SparseAttnParams {
    const void* q;
    const void* swa_k_cache;
    const void* swa_indices;
    const void* swa_topk_len;
    const void* extra_k_cache;
    const void* extra_indices;
    const void* extra_topk_len;
    const void* attn_sink;
    void* out;
    void* part_o;
    void* part_lse;
    void* split_done;
    int M, seq_len, K1, K2, page_size1, page_stride_u32_1, page_size2, page_stride_u32_2;
    int splits1, splits2, bk_per_split, bk2_per_split, fused_stage2;
    float sm_scale;
};

struct SparseAttnQuadFusedParams {
    SparseAttnParams base;
    const float* freqs_real;   // [max_pos, 64] interleaved cos/sin
    const int32_t* positions;  // [M] token positions
    uint8_t* out_fp8;          // [M, 4096] E4M3FNUZ output (TP8 1 group)
    float* out_fp8_s;          // [M] per-token FP32 scale
    int apply_q_rope;          // 1: apply forward RoPE to Q[448..511] on load
    int fuse_woa_fp8;          // 1: apply inv-RoPE on O[448..511] + write out_fp8/out_fp8_s
};

struct MoeGroupedParams {
    const void* x;
    const void* router_w;
    const void* router_bias;
    const void* valid_rows;
    void* ids;
    void* tw;
    void* router_part;
    void* xq_eo;
    void* xs_eo;
    const void* w13_p;
    const void* w2_p;
    void* inter_q;
    void* inter_s;
    void* down;
    void* out;
    void* grp_exp;
    void* grp_cnt;
    void* grp_slots;
    void* num_grps;
    float routed_scaling_factor;
    float swiglu_limit;
    int M, E, topk, with_router, pre_quantized;
    const void* sh_w13_pack;
    const void* sh_s13_pack;
    const void* sh_w2_pack;
    const void* sh_s2_pack;
    void* sh_inter;
    void* sh_down;
    void* pflags;
    void* ctl;
    int add_shared, use_persistent;
};

struct MoeFusedArMhcParams {
    const void* residual;
    const void* hc_fn_bf16;
    const void* hc_scale;
    const void* hc_base;
    const void* norm_weight;
    void* res_out;
    void* norm_out;
    void* pre_out;
    void* post_buf;
    void* comb_buf;
    void* part_mix;
    void* part_sq;
    void* ss_buf;
    void* ss_tag;
    void* ipc[4];
    int rank, tp, skip_ar, do_combine_norm, sinkhorn_iters;
    float norm_eps, rms_eps, hc_eps;
};
struct MoeFusedArMhcParams8 {
    const void* residual;
    const void* hc_fn_bf16;
    const void* hc_scale;
    const void* hc_base;
    const void* norm_weight;
    void* res_out;
    void* norm_out;
    void* pre_out;
    void* post_buf;
    void* comb_buf;
    void* part_mix;
    void* part_sq;
    void* ss_buf;
    void* ss_tag;
    void* ipc[8];
    int rank, tp, skip_ar, do_combine_norm, sinkhorn_iters;
    float norm_eps, rms_eps, hc_eps;
};


struct MoeLayerTailAttnParams {
    const void* o;
    const void* positions;
    const void* freqs_real;
    const void* wo_a_pack;
    const void* wo_a_scale;
    const void* wo_b_pack;
    const void* wo_b_scale;
    const void* residual_in;
    const void* post_attn_nw;
    const void* attn_hc_fn;
    const void* attn_hc_scale;
    const void* attn_hc_base;
    void* z_buf;
    void* woa_sk_part;
    void* attn_pre_out;
    void* attn_post_buf;
    void* attn_comb_buf;
    void* attn_part_mix;
    void* attn_part_sq;
    void* attn_ss_buf;
    void* attn_ss_tag;
    void* res_after_attn;
    void* ffn_in;
    int pos_i64;
    float post_attn_eps;
};

struct MoeNextAttnFrontParams {
    const void* wqkv_w;
    const void* wqkv_s;
    const void* q_norm_w;
    const void* kv_norm_w;
    const void* wqb_w;
    const void* wqb_s;
    const void* freqs_real;
    const void* positions;
    const void* swa_loc;
    void* kv_cache;
    void* partial;
    void* q_lora_out;
    void* q_out;
    const void* swa_indices;
    const void* swa_topk_len;
    const void* extra_kv_cache;
    const void* extra_indices;
    const void* extra_topk_len;
    const void* attn_sink;
    void* attn_out;
    void* sa_part_o;
    void* sa_part_lse;
    int q_lora_rank, page_size, page_stride, extra_page_size, extra_page_stride, pos_i64;
    float eps;
    int enable_next_front, enable_stage6, swa_k1, extra_k2;
    float sm_scale;
    int sim_ar_cycles;
};


struct C1Params {
    const void* x;
    const void* wkv_w;
    const void* norm_w;
    const void* wk_w;
    const void* k_norm_w;
    const void* freqs_real;
    const void* pos;
    const void* c1_out_loc;
    void* kv_scratch;
    void* kv_cache;
    void* index_k_cache;
    int64_t kv_page_stride;
    int64_t idx_page_stride;
    int M, max_pos, kv_page_size, idx_page_size, has_indexer_k, rne, pos_i64, loc_i64;
    float eps;
};

struct C2Params {
    const void* x;
    const void* wkv_gate_w;
    const void* norm_w;
    const void* wk_w;
    const void* k_norm_w;
    const void* freqs_real;
    const void* req;
    const void* pos;
    const void* raw_out_loc;
    const void* c2_out_loc;
    void* kv_score_scratch;
    void* state_kv_score;
    void* sk_partial;
    void* kv_cache;
    void* index_k_cache;
    int64_t kv_page_stride;
    int64_t idx_page_stride;
    int M, max_pos, ring_size, total_state_rows, kv_page_size, idx_page_size;
    int has_indexer_k, rne, req_i64, pos_i64, raw_loc_i64, c2_loc_i64;
    float eps;
};

struct C1FusedParams { C1Params base; void* ctl; void* pflags; };
struct C2FusedParams { C2Params base; void* ctl; void* pflags; };


struct RadIdxWqbQwParams {
    const void* q_lora;
    const void* wqb_w_pack;
    const void* wqb_s_pack;
    const void* x;
    const void* weights_proj_w;
    const void* freqs_real;
    const void* req;
    const void* pos;
    const void* req_to_token;
    void* q_out;
    void* w_out;
    void* w_partial;
    void* w_done_cnt;
    void* out_page_indices;
    void* cand_blocks_out;
    int M, max_pos, lmax, ratio, req_stride, out_stride, topk, topk_blocks, block_size, req_i64, pos_i64;
    float head_weight_scale;
    int32_t row_off = 0;
};

struct RadIdxLogitsParams {
    const void* q;
    const void* w;
    const void* req;
    const void* pos;
    const void* req_to_token;
    const void* index_k_cache;
    const void* cand_blocks;
    void* out_scores;
    void* block_max_out;
    int64_t idx_page_stride;
    int M, lmax, ratio, req_stride, idx_page_size, cand_n_blocks, block_size;
    int out_stride, block_max_stride, topk, req_i64, pos_i64, tiles_per_wg, q_group_size;
    const int32_t* tree_loc = nullptr;
    const int32_t* tree_parent = nullptr;
    const int32_t* tree_row_base = nullptr;
    int32_t tree_w = 0;
    int32_t row_off = 0;
};

struct RadParallelTopKV3Params {
    const void* scores;
    const void* block_max;
    const void* req;
    const void* pos;
    const void* req_to_token;
    const void* cand_blocks_in;
    void* out_page_indices;
    void* cand_blocks_out;
    void* hist_sum;
    void* rt_bank;
    void* gt_buf;
    void* eq_buf;
    void* ctl;
    int M, lmax, ratio, req_stride, score_stride, block_max_stride, out_stride;
    int topk, topk_blocks, cand_n_blocks, block_size, req_i64, pos_i64, n_splits;
    const int32_t* tree_loc = nullptr;
    const int32_t* tree_parent = nullptr;
    const int32_t* tree_row_base = nullptr;
    int32_t tree_w = 0;
    int32_t row_off = 0;
};

struct RadIdx1LaunchParams {
    const void* q_lora;
    const void* wqb_w_pack;
    const void* wqb_s_pack;
    const void* x;
    const void* weights_proj_w;
    const void* freqs_real;
    const void* req;
    const void* pos;
    const void* req_to_token;
    const void* index_k_cache;
    void* q_out;
    void* w_out;
    void* w_partial;
    void* out_scores;
    void* out_page_indices;
    void* pflags;
    void* ctl;
    int64_t idx_page_stride;
    int M, max_pos, lmax, ratio, req_stride, idx_page_size, score_stride, out_stride, topk, req_i64, pos_i64;
    float head_weight_scale;
    const int32_t* tree_loc = nullptr;
    const int32_t* tree_parent = nullptr;
    const int32_t* tree_row_base = nullptr;
    int32_t tree_w = 0;
    int32_t row_off = 0;
};

struct TvW8A16Params {
    void* ipc[8];
    const void* x_in;
    const void* res_in;
    const void* gamma;
    const void* w_i8_pack;
    const void* w_meta;
    const void* w_bf16;
    const void* cand;
    void* hidden;
    void* meta;
    void* part_blk;
    void* ctl;
    void* argmax_out;
    void* dbg_surv;
    const void* run_gate;
    int64_t shard_rows;
    int64_t vocab_size;
    int n16_total, nvalid, vocab_start, rank, tp, M, skip_ar, cand_shift;
    float eps;
    float accept_margin = 0.0f;
    const void* tree_parent = nullptr;
    const void* tree_ids = nullptr;
    int tree_w = 0;
};

struct AuxEmbedXgmiHcParams4 {
    void* ipc[4];
    const void* input_ids;
    const void* weight;
    const void* norm_w;
    void* res_out;
    void* norm_out;
    void* embed_out;
    void* ctl;
    int M, hidden_size, org_vocab_start, org_vocab_end, num_org_vocab_padding;
    int added_vocab_start, added_vocab_end, ids_i64, rank, tp, skip_ar;
    float eps;
};

struct AuxEngramGatherXgmiParams4 {
    void* ipc[4];
    const void* weight;
    const void* scale;
    const void* ids;
    void* out;
    void* ctl;
    int64_t row_lo;
    int64_t row_hi;
    int M, n_cols, dim, block_size, mxfp4, ids_i64, ids_head_major, rank, tp, skip_ar, col_offset, ids_row_stride;
};

struct AuxEngramGateXgmiParams4 {
    void* ipc[4];
    const void* x;
    const void* kv;
    const void* q_weight;
    const void* k_weight;
    const void* input_ids;
    void* out;
    void* ctl;
    int64_t image_token_id;
    int M, H_dim, qw_fp32, kw_fp32, ids_i64, rank, tp, skip_ar;
    float eps, clamp_value;
};

struct AuxMhcCombineRmsnormParams {
    const void* residual;
    const void* pre;
    const void* norm_w;
    void* norm_out;
    void* combined_out;
    int M, H_dim;
    float eps;
};

struct AuxDsparkCommitKv3StageParams {
    const void* main_x;
    const void* w_pack[3];
    const void* s_pack[3];
    const void* kv_norm_w[3];
    void* kv_cache[3];
    const void* freqs_real;
    const void* positions;
    const void* swa_loc;
    void* partial;
    void* ctl;
    void* bank;
    int page_size, page_stride, M, pos_i64;
    float eps;
};

struct AuxDsparkShardedAcceptXgmiParams4 {
    void* ipc[4];
    const void* target_logits;
    const float* draft_logits;
    const void* candidates;
    const float* temperatures;
    const int64_t* offset_ptr;
    const void* verify_lens;
    void* correct_len_out;
    int64_t* bonus_out;
    int32_t* cap_trim_lens_out;
    const void* seq_lens;
    const int32_t* gate;
    const void* req_pool_indices;
    int32_t* commit_lens_out;
    void* new_seq_lens_out;
    int64_t* out_tokens_out;
    int32_t* block_accept_lens_out;
    int32_t* gated_commit_lens_out;
    void* engram_history;
    void* relay_new_seq_lens;
    int64_t* relay_output_tokens;
    const void* stage_cache_loc_src;
    int64_t* stage_cache_loc_dst;
    const void* stage_positions_src;
    int64_t* stage_positions_dst;
    int32_t* stage_commit_lens_dst;
    int64_t* stage_state_slot_dst;
    uint32_t* scratch;
    uint32_t* flags;
    uint32_t* ctl;
    uint64_t philox_key;
    int64_t target_stride;
    int64_t target_off;
    int bs;
    int slots;
    int gamma;
    int vocab_start;
    int width;
    int padded;
    int cand_stride;
    int out_tokens_stride;
    int engram_history_stride;
    int engram_history_width;
    int stage_max_bs;
    int rank;
    int tp;
    int skip_ar;
    int target_fp32;
    int has_cutoff;
    int cand_i64;
    int seq_i64;
    int verify_i64;
    int req_pool_i64;
    int correct_out_i64;
    int new_seq_out_i64;
    int engram_i64;
    int relay_seq_i64;
    int stage_loc_i64;
    int stage_pos_i64;
};
struct AuxTreeStochAcceptParams4 {
    void* ipc[4];
    const float* target_logits;
    const float* draft_logits;
    const int32_t* tree_ids;
    const int32_t* tree_par;
    const int32_t* node_dslot;
    const float* dslot_mz;
    const float* temperatures;
    int64_t* offset_ptr;
    int64_t* argmax_out;
    uint32_t* scratch;
    uint32_t* flags;
    uint32_t* ctl;
    uint64_t philox_key;
    int64_t target_stride;
    int W;
    int vocab_start;
    int width;
    int padded;
    int rank;
    int tp;
    int skip_ar;
    int inc_offset;
};


struct MarkovDraftParams4 {
    void* ipc[4];
    const void* base_logits;
    const void* anchor_tokens;
    const void* markov_w1;
    const void* markov_w2;
    const void* temperatures;
    void* offset_ptr;
    void* draft_tokens_out;
    void* logits_out;
    void* verify_ids_out;
    void* part_buf;
    void* flags;
    void* ctl;
    uint64_t philox_key;
    int bs, gamma, vocab_start, width, padded_width, base_is_fp32, has_sampled_rows, inc_offset, rank, tp, skip_ar;
};

struct DraftLmhW8A16Params {
    const void* x_in;
    const void* w_i8_pack;
    const void* w_meta;
    void* logits_out;
    int M, n16_total, nvalid, out_stride;
};
static_assert(sizeof(DraftLmhW8A16Params) == 48, "DraftLmhW8A16Params ABI mismatch");
struct DraftLmhW8A8Params {
    const void* x_in;
    void* x_i8;
    void* x_sc;
    const void* w_i8_pack;
    const void* w_meta;
    void* logits_out;
    int M, n16_total, nvalid, out_stride;
};
static_assert(sizeof(DraftLmhW8A8Params) == 64, "DraftLmhW8A8Params ABI mismatch");

// Block-128 INT8/FP8 AID-routed xGMI Reduce-Scatter + All-Gather prefill All-Reduce (mimo_prefill_ar ABI, TP4)
struct PrefillArParams4 {
    uint8_t* ipc[4];
    const uint16_t* x;
    uint16_t* out;
    const uint16_t* resid;
    uint16_t* out_resid;
    const uint16_t* gamma;
    uint32_t* ctl;
    int rank;
    int tp;
    int numel;
    int mode;           // 0=INT8 blk128, 1=INT10, 2=FP8 E4M3FNUZ blk128
    int grid_wgs;       // 0 -> 304 CUs
    int hidden;
    float eps;
    int fused_op;       // 0 = plain AR
    int in_is_f16_x4;
    void* out_fp8;
    float* out_fp8_s;
    int routing_mode;   // 0=uniform, 1=AID-first RS
    int xcc_peer_map[8];
};
static_assert(sizeof(PrefillArParams4) == 176, "PrefillArParams4 ABI mismatch");
struct PrefillArParams8 {
    uint8_t* ipc[8];
    const uint16_t* x;
    uint16_t* out;
    const uint16_t* resid;
    uint16_t* out_resid;
    const uint16_t* gamma;
    uint32_t* ctl;
    int rank;
    int tp;
    int numel;
    int mode;
    int grid_wgs;
    int hidden;
    float eps;
    int fused_op;
    int in_is_f16_x4;
    void* out_fp8;
    float* out_fp8_s;
    int routing_mode;
    int xcc_peer_map[8];
};
static_assert(sizeof(PrefillArParams8) == 208, "PrefillArParams8 ABI mismatch");


// ============================================================================
// DeepSeekV41Runtime: dlopen loader + ABI verifier for all 8 Furnace HIP libs
// ============================================================================
class DeepSeekV41Runtime {
public:
    DeepSeekV41Runtime() = default;
    ~DeepSeekV41Runtime();

    DeepSeekV41Runtime(const DeepSeekV41Runtime&) = delete;
    DeepSeekV41Runtime& operator=(const DeepSeekV41Runtime&) = delete;

    /// Load all 8 Furnace DeepSeek-V4.1 HIP kernel libraries from `<kernel_dir>/deepseek_v41/`,
    /// verify every C ABI `*_params_size()`, and register the host-pinned tile_guard record.
    void init(const std::string& kernel_dir, int tp_size);
    bool initialized() const { return initialized_; }
    int tp_size() const { return tp_size_; }

    /// Set the pinned host `uint32_t[32]` guard record on all guard-enabled libraries.
    void set_guard_record(void* pinned_guard_u32_32);
    /// Initialize the zero-graph 4-GPU HSA/AQL packet engine (TP4 only).
    /// Loads all 8 HSACO `.elf` code objects and binds `pinned_guard_u32_32` into each ELF.
    bool init_aql(const std::string& kernel_dir, void* pinned_guard_u32_32);
    void shutdown_aql();
    bool aql_initialized() const { return aql_initialized_; }

    // IPC byte requirements (per GPU)
    size_t moe_ar_ipc_bytes() const { return moe_ar_ipc_bytes_; }
    size_t moe_w2_pair_bytes() const { return moe_w2_pair_bytes_; }
    size_t aux_ipc_bytes() const { return aux_ipc_bytes_; }
    size_t tv_w8a16_ipc_bytes() const { return tv_w8a16_ipc_bytes_; }
    size_t markov_ipc_bytes() const { return markov_ipc_bytes_; }
    int markov_part_u32() const { return markov_part_u32_; }
    int markov_flags_u32() const { return markov_flags_u32_; }
    size_t commit_kv_partial_f32() const { return commit_kv_partial_f32_; }
    int commit_kv_bank_u32() const { return commit_kv_bank_u32_; }
    int sharded_accept_scratch_u32() const { return sharded_accept_scratch_u32_; }
    int sharded_accept_flags_u32() const { return sharded_accept_flags_u32_; }
    size_t prefill_ar_ipc_bytes() const { return prefill_ar_ipc_bytes_; }

    // Function pointers (direct C calls, zero overhead)
    using Launch1Fn = int (*)(const void*, void*);
    using Launch1IntFn = int (*)(const void*, int, void*);
    using Launch3Fn = int (*)(const void*, const void*, const void*, void*);
    using Launch4Fn = int (*)(const void*, const void*, const void*, const void*, void*);
    using PreshuffleMoeFn = int (*)(const void*, const void*, void*, const void*, const void*, void*, int, void*);
    using PackLmK128Fn = int (*)(const void*, void*, int, int, void*);

    // 1. dsv41_fp8_block32
    Launch1Fn fp8_b32_linear = nullptr;
    Launch1Fn fp8_b32_wqb_rope = nullptr;
    Launch1Fn fp8_b32_attn_front_fused = nullptr;
    Launch1Fn bf16_lm_head = nullptr;
    PackLmK128Fn bf16_lm_head_pack_k128n = nullptr;

    // 2. dsv41_mxfp4_moe
    PreshuffleMoeFn moe_preshuffle_grouped = nullptr;
    Launch1Fn moe_grouped = nullptr;
    Launch3Fn moe_layer_tail_persistent = nullptr;
    Launch4Fn moe_cross_tail_next_front = nullptr;

    // 3. dsv41_sparse_attn
    Launch1Fn sparse_attn = nullptr;
    Launch1Fn sparse_attn_quad_fused = nullptr;

    // 5. dsv41_compress_index
    Launch1Fn c1_compress_1launch = nullptr;
    Launch1Fn c2_compress_1launch = nullptr;
    Launch1Fn rad_idx_wqb_qw = nullptr;
    Launch1Fn rad_idx_logits = nullptr;
    Launch1Fn rad_idx_topk = nullptr;
    Launch1Fn rad_idx_1launch = nullptr;

    // 6. dsv41_tv_w8a16
    Launch1Fn tv_w8a16 = nullptr;

    // 7. dsv41_aux_fused
    Launch1Fn aux_embed_xgmi_hc = nullptr;
    Launch1Fn aux_dspark_commit_kv_3stage = nullptr;
    Launch1Fn aux_engram_gather_xgmi = nullptr;
    Launch1Fn aux_engram_gate_xgmi = nullptr;
    Launch1Fn aux_mhc_combine_rmsnorm = nullptr;
    Launch1Fn aux_dspark_sharded_accept_xgmi = nullptr;

    // 8. dsv41_markov_draft
    Launch1Fn markov_draft = nullptr;
    Launch1Fn markov_draft_hb = nullptr;
    Launch1IntFn markov_tree_k2_hb = nullptr;
    // 8b. Compressed AID-routed xGMI Prefill All-Reduce (liblaminar_prefill_ar.so)
    Launch1Fn prefill_ar = nullptr;
    Launch1Fn prefill_ar_mhc = nullptr;
    // 9. Zero-Graph 4-GPU HSA/AQL packet engine (libdsv41_aql_switch.so)
    using AqlInitTpFn = int (*)(int, const char*, const char*, const char*, const char*,
                                const char*, const char*, const char*, const char*, void*);
    using AqlShutdownFn = void (*)();
    using AqlProgCreateFn = int (*)();
    using AqlProgDestroyFn = void (*)(int);
    using AqlProgAddOpFn = int (*)(int, int, int, const void*, int, uint32_t, uint32_t, uint32_t, uint16_t, int, int, int);
    using AqlProgFinalizeFn = int (*)(int);
    using AqlProgLaunchAsyncFn = int (*)(int, int);
    using AqlWaitFn = int (*)();
    using AqlProgRunFn = int (*)(int, int, double*);

    AqlInitTpFn aql_init_tp_fn = nullptr;
    AqlShutdownFn aql_shutdown_fn = nullptr;
    AqlProgCreateFn aql_prog_create = nullptr;
    AqlProgDestroyFn aql_prog_destroy = nullptr;
    AqlProgAddOpFn aql_prog_add_op = nullptr;
    AqlProgFinalizeFn aql_prog_finalize = nullptr;
    AqlProgLaunchAsyncFn aql_prog_launch_async = nullptr;
    AqlWaitFn aql_wait = nullptr;
    AqlProgRunFn aql_prog_run = nullptr;

    /// Helper: compute optimal Split-KV parameters matching Furnace `dsv41_sparse_attn._choose_splits`.
    static void choose_sparse_attn_splits(
        int M, int K1, int K2, bool has_extra,
        int& bk1, int& bk2, int& splits1, int& splits2, int& fused_stage2);

private:
    bool initialized_ = false;
    int tp_size_ = 4;
    void* h_fp8_b32_ = nullptr;
    void* h_moe_ = nullptr;
    void* h_sparse_attn_ = nullptr;
    void* h_compress_ = nullptr;
    void* h_tv_w8a16_ = nullptr;
    void* h_aux_ = nullptr;
    void* h_markov_ = nullptr;
    void* h_aql_ = nullptr;
    void* h_prefill_ar_ = nullptr;
    bool aql_initialized_ = false;

    using SetGuardFn = int (*)(void*);
    SetGuardFn guard_fns_[7] = {};
    int num_guard_fns_ = 0;
    size_t moe_ar_ipc_bytes_ = 0;
    size_t moe_w2_pair_bytes_ = 9856;
    size_t aux_ipc_bytes_ = 0;
    size_t tv_w8a16_ipc_bytes_ = 0;
    size_t markov_ipc_bytes_ = 0;
    int markov_part_u32_ = 0;
    int markov_flags_u32_ = 0;
    size_t commit_kv_partial_f32_ = 0;
    int commit_kv_bank_u32_ = 0;
    int sharded_accept_scratch_u32_ = 0;
    int sharded_accept_flags_u32_ = 0;
    size_t prefill_ar_ipc_bytes_ = 0;
};

}  // namespace laminar::dsv41
