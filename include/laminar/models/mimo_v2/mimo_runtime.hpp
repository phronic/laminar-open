// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/execution_contract.hpp"
#include "laminar/runtime/gpu_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <string>

namespace laminar::mimo {

// HSA fence scopes
constexpr int HSA_FENCE_NONE = 0;
constexpr int HSA_FENCE_AGENT = 1;
constexpr int HSA_FENCE_SYSTEM = 2;

// Exact 1-to-1 match with `enum FluidKernelId` in `src/models/mimo_v2/kernels/aql_full_mimo_4gpu.hip`
enum KernelId : int {
    K_MOEAR_QKV_FAST16_SKIPAR = 0,
    K_MOEAR_QKV_FAST16_AR_NOID = 1,
    K_MOEAR_QKV_FAST16_AR_IDS = 2,
    K_MOEAR_QKV_SWA_AR_NOID = 3,
    K_MOEAR_QKV_SWA_AR_IDS = 4,
    K_VERIFY_ATTN_FULL_BS1_1L = 5,
    K_XGPU_O_FAST16_W8A16 = 6,
    K_DENSE_GU_SILU = 7,
    K_DENSE_DOWN = 8,
    K_PERSISTENT_LAYER_M8 = 9,
    K_TV_I8_VERIFY = 10,
    K_DFLASH_PRE_SETUP = 11,
    K_DFLASH_POST_SETUP = 12,
    K_XGPU_O_FC5120 = 13,
    K_DRAFT_LINEAR_K4096 = 14,
    K_DRAFT_QKV_ROPE_KV = 15,
    K_VERIFY_ATTN_DFLASH_1L = 16,
    K_DRAFT_MLP_1L_NORM = 17,
    K_DRAFT_MLP_1L_NONORM = 18,
    K_DRAFT_HEAD_I8_1K = 19,
    K_MOEAR_QKV_HI_SA_SKIPAR = 20,
    K_MOEAR_QKV_HI_SA_AR = 21,
    K_MOEAR_QKV_HI_SB_M64 = 22,
    K_MOEAR_QKV_HI_SB_M32 = 23,
    K_VERIFY_ATTN_HI_S1 = 24,
    K_VERIFY_ATTN_HI_S2 = 25,
    K_VERIFY_ATTN_SWA_HI = 26,
    K_XGPU_O_QUANT_X = 27,
    K_XGPU_O_W8A8_GEMM_TP4 = 28,
    K_XGPU_O_W8A8_GEMM_DP4 = 29,
    K_XGPU_O_HI_RED_TP4 = 30,
    K_XGPU_O_HI_RED_DP4 = 31,
    K_TP4_V17_QUANT_X = 32,
    K_TP4_V17_SORT_1WG = 33,
    K_TP4_V17_SORT_HIST = 34,
    K_TP4_V17_SORT_SCAN = 35,
    K_TP4_V17_SORT_SCATTER = 36,
    K_TP4_V17_GU_M32 = 37,
    K_TP4_V17_DN_M32 = 38,
    K_TP4_V17_GU_M64 = 39,
    K_TP4_V17_DN_M64 = 40,
    K_TP4_V17_TOPK_VEC = 41,
    K_TP4_V17_TOPK_4WG = 42,
    K_EP4_V17_GU_M32 = 43,
    K_EP4_V17_DN_M32 = 44,
    K_EP4_V17_TOPK_VEC = 45,
    K_SWA128_PREFILL = 46,
    K_XGMI_EP4_DISP_FP8 = 47,
    K_XGMI_EP4_COMB_BF16 = 48,
    K_XGMI_EP4_COMB_FP8 = 49,
    K_XGMI_TP4_AR_BF16 = 50,
    K_GLUE_EMBED_GATHER = 51,
    K_GLUE_AUX_CAPTURE = 52,
    K_GLUE_RMSNORM = 53,
    K_GLUE_DRAFT_CTX_KV = 54,
    K_GLUE_STEP_ADVANCE = 55,
    K_DRAFT_HEAD_BF16_M8 = 56,
    K_GLUE_ADD_RMSNORM = 57,
    K_GLUE_VERIFY_ADVANCE = 58,
    K_VERIFY_ATTN_FULL_BS1_1L_FP8 = 59,
    // Solo M=16 super-speculation kernels (direct16 & chained16!)
    K_MOEAR_QKV_FAST16_M16_SKIPAR = 60,
    K_MOEAR_QKV_FAST16_M16_AR_NOID = 61,
    K_MOEAR_QKV_FAST16_M16_AR_IDS = 62,
    K_MOEAR_QKV_SWA_M16_AR_NOID = 63,
    K_MOEAR_QKV_SWA_M16_AR_IDS = 64,
    K_XGPU_O_FAST16_W8A16_M16 = 65,
    K_PERSISTENT_LAYER_M16 = 66,
    K_XGPU_O_FC5120_M16 = 67,
    K_DRAFT_MLP_1L_M16_NORM = 68,
    K_DRAFT_MLP_1L_M16_NONORM = 69,
    K_VERIFY_ATTN_FULL_M16_S1 = 70,
    K_VERIFY_ATTN_DFLASH_M16_S1 = 71,
    K_VERIFY_ATTN_SPLIT_S2 = 72,
    K_GLUE_CHAIN16_STAGE2_PRE = 73,
    K_GLUE_CHAIN16_COMBINE = 74,
    K_MOEAR_QKV_SWA_AR_NOID_FP8 = 75,
    K_MOEAR_QKV_SWA_AR_IDS_FP8 = 76,
    K_MOEAR_QKV_SWA_M16_AR_NOID_FP8 = 77,
    K_MOEAR_QKV_SWA_M16_AR_IDS_FP8 = 78,
    K_DRAFT_HEAD_I8_1K_V2 = 79,
    K_TV_I8_VERIFY_NORES = 80,
    K_GLUE_DECODE_GATE_WRITE = 81,
    // Interactive batched AQL (B=2..4, M<=16) kernels
    K_VERIFY_ATTN_FULL_B4_1L = 82,
    K_VERIFY_ATTN_FULL_B4_1L_FP8 = 83,
    K_VERIFY_ATTN_DFLASH_B4_1L = 84,
    K_DRAFT_HEAD_I8_1K_V2_M16 = 85,
    K_GLUE_BATCH_BUILD_VERIFY_META = 86,
    K_GLUE_BATCH_COPY_VERIFY_KV = 87,
    K_GLUE_BATCH_GREEDY_VERIFY_ADVANCE = 88,
    K_GLUE_BATCH_BUILD_DRAFT_META = 89,
    K_GLUE_BATCH_COPY_DRAFT_KV = 90,
    K_GLUE_BATCH_DRAFT_POST_ADVANCE = 91,
    K_GLUE_BATCH_ACCUM_AFFINITY = 92,
};

// ---------------------------------------------------------------------------
// Exact MiMo-V2 Kernel Parameter ABI Structs (TP4 & TP8 verified at compile time!)
//
// Host callers construct the `TP=8` capacity aliases (`MoearQkvParams`, `XgpuOParams`, ...),
// populating `ipc[0..tp-1]`. `MiMoRuntime` passes them directly when `tp == 8`, or
// packs the exact `TP=4` ABI layout on the stack when `tp == 4`.
// ---------------------------------------------------------------------------
template <int TP>
struct MoearQkvParamsT {
    void* ipc[TP];
    const void* x_partial;
    const void* moe_ids;
    const void* resid;
    const void* gamma;
    void* res_out;
    void* q_act;
    void* s_act;
    void* ss_buf;
    void* ch_ready;
    const void* wq_pack;
    const void* sq;
    const void* positions;
    const void* cos_sin_cache;
    const void* locations;
    void* q_out;
    void* k_cache;
    void* v_cache;
    void* ctl;
    int64_t k_stride0;
    int64_t v_stride0;
    int rank, tp, M, num_q_heads, num_kv_heads, skip_ar, cos_sin_bf16;
    float eps, v_scale;
    void* swa_out;
    const void* swa_qo_indptr;
    const void* swa_kv_indptr;
    const void* swa_kv_indices;
    const void* swa_sinks;
    int swa_bs, swa_max_q_len, swa_window, swa_kv_idx_i64, swa_sink_bf16, swa_append_extend_kv;
    float swa_sm_scale;
    int swa_mode;
};
using MoearQkvParams4 = MoearQkvParamsT<4>;
using MoearQkvParams8 = MoearQkvParamsT<8>;
using MoearQkvParams = MoearQkvParamsT<8>;
static_assert(sizeof(MoearQkvParams4) == 304 && sizeof(MoearQkvParams8) == 336);

struct VerifyAttnParams {
    const void* q;
    const void* k_cache;
    const void* v_cache;
    const void* qo_indptr;
    const void* kv_indptr;
    const void* kv_indices;
    const void* cache_loc;
    const void* sinks;
    void* out;
    void* part_o;
    void* part_ml;
    int64_t k_stride0;
    int64_t v_stride0;
    int bs, max_q_len, nq, nkv, sliding_window, num_splits;
    int kv_idx_i64, loc_i64, sink_bf16, append_extend_kv, d_qk, is_causal;
    float sm_scale;
    int kv_fp8;
    const void* k_scale;
    const void* v_scale;
    float k_scale_val, v_scale_val;
    int k_scale_per_head, v_scale_per_head;
    void* done_cnt;
};
static_assert(sizeof(VerifyAttnParams) == 200);

struct SwaPrefillParams {
    const void* q;
    const void* k;
    const void* v;
    const void* cu_seqlens_q;
    const void* cu_seqlens_k;
    const void* sinks;
    void* out;
    int64_t q_stride0, k_stride0, v_stride0, out_stride0;
    int bs, max_seqlen_q, nq, nkv, window_size, cu_i64, sink_bf16;
    float sm_scale;
};
static_assert(sizeof(SwaPrefillParams) == 120);

template <int TP>
struct XgpuOParamsT {
    void* ipc[TP];
    const void* attn_out;
    const void* w_pack;
    const void* w_scale;
    const void* resid;
    const void* gamma;
    void* res_out;
    void* norm_out;
    void* xq_eo;
    void* xs_eo;
    void* ss_buf;
    void* ss_tag;
    void* ctl;
    int rank, tp, M;
    float eps;
};
using XgpuOParams4 = XgpuOParamsT<4>;
using XgpuOParams8 = XgpuOParamsT<8>;
using XgpuOParams = XgpuOParamsT<8>;
static_assert(sizeof(XgpuOParams4) == 144 && sizeof(XgpuOParams8) == 176);

struct DenseMlpParams {
    const void* x;
    const void* w13_pack;
    const void* s13;
    const void* w2_pack;
    const void* s2;
    void* xq;
    void* xs;
    void* inter;
    void* aq;
    void* as_;
    void* out;
    int M;
};
static_assert(sizeof(DenseMlpParams) == 96);

template <int TP>
struct PersistentLayerParamsT {
    void* ipc[TP];
    const void* attn_out;
    const void* wo_pack;
    const void* wo_scale;
    const void* resid;
    const void* gamma;
    void* res_out;
    void* norm_out;
    void* ss_buf;
    void* ss_tag;
    void* ctl;
    void* router_part;
    void* router_flags;
    const void* router_w;
    const void* router_bias;
    const void* valid_rows;
    void* ids;
    void* tw;
    void* xq_eo;
    void* xs_eo;
    const void* w13_p;
    const void* w2_p;
    void* inter_q;
    void* inter_s;
    void* down;
    void* grp_exp;
    void* grp_cnt;
    void* grp_slots;
    void* num_grps;
    void* pflags;
    int rank, tp, M;
    float eps;
    int router_packed, _pad;
};
using PersistentLayerParams4 = PersistentLayerParamsT<4>;
using PersistentLayerParams8 = PersistentLayerParamsT<8>;
using PersistentLayerParams = PersistentLayerParamsT<8>;
static_assert(sizeof(PersistentLayerParams4) == 288 && sizeof(PersistentLayerParams8) == 320);

template <int TP>
struct PersistentLayerArgsT {
    PersistentLayerParamsT<TP> p;
    int total_wgs;
    int _pad_tail;
};
using PersistentLayerArgs4 = PersistentLayerArgsT<4>;
using PersistentLayerArgs8 = PersistentLayerArgsT<8>;
using PersistentLayerArgs = PersistentLayerArgsT<8>;
static_assert(sizeof(PersistentLayerArgs4) == 296 && sizeof(PersistentLayerArgs8) == 328);

template <int TP>
struct DraftMlpFp8ParamsT {
    void* ipc[TP];
    const void* x;
    const void* w13_pack;
    const void* s13;
    const void* w2_pack;
    const void* s2;
    const void* resid;
    const void* gamma;
    void* res_out;
    void* norm_out;
    void* xq;
    void* xs;
    void* inter;
    void* aq;
    void* as_;
    void* rdy_x;
    void* rdy_inter;
    void* rdy_a;
    void* ss_buf;
    void* ss_tag;
    void* ctl;
    int rank, tp, M;
    float eps;
};
using DraftMlpFp8Params4 = DraftMlpFp8ParamsT<4>;
using DraftMlpFp8Params8 = DraftMlpFp8ParamsT<8>;
using DraftMlpFp8Params = DraftMlpFp8ParamsT<8>;
static_assert(sizeof(DraftMlpFp8Params4) == 208 && sizeof(DraftMlpFp8Params8) == 240);

template <int TP>
struct DraftHeadParamsT {
    void* ipc[TP];
    const void* hidden;
    const void* select_index;
    const void* w_pack;
    const void* w_scale;
    void* part;
    void* topk_p;
    void* topk_index;
    void* ctl;
    int64_t shard_rows;
    int nvb, nvalid, rank, tp, bs, sel_i64;
    void* valid_rows;
    float prune_tau;
    int topk;
    const void* norm_w;
    float norm_eps;
};
using DraftHeadParams4 = DraftHeadParamsT<4>;
using DraftHeadParams8 = DraftHeadParamsT<8>;
using DraftHeadParams = DraftHeadParamsT<8>;
static_assert(sizeof(DraftHeadParams4) == 160 && sizeof(DraftHeadParams8) == 192);

template <int TP>
struct TvI8ParamsT {
    void* ipc[TP];
    const void* x_in;
    const void* res_in;
    const void* gamma;
    const void* w_i8_pack;
    const void* w_meta;
    const void* w_bf16;
    const void* cand;
    const void* seq_lens;
    const void* valid_rows;
    void* hidden;
    void* xq_pack;
    void* meta;
    void* part_blk;
    void* rowflag;
    void* tp_out;
    void* ctl;
    void* draft_ids;
    void* accept_lens;
    void* accept_index;
    void* bonus_tokens;
    void* new_seq_lens;
    int64_t shard_rows;
    int64_t vocab_size;
    int n16_total, nvalid, rank, tp, M;
    float eps;
};
using TvI8Params4 = TvI8ParamsT<4>;
using TvI8Params8 = TvI8ParamsT<8>;
using TvI8Params = TvI8ParamsT<8>;
static_assert(sizeof(TvI8Params4) == 240 && sizeof(TvI8Params8) == 272);
struct DflashPreDraftParams {
    const void* bonus_tokens;
    const void* prefix_lens;
    const void* req_pool_indices;
    const void* req_to_token;
    const void* embed_weight;
    const void* token_mapping;
    void* block_ids_out;
    void* positions_out;
    void* cache_loc_out;
    void* g_input_ids;
    void* g_positions;
    void* g_out_cache_loc;
    void* g_req_pool_indices;
    void* g_seq_lens;
    void* g_input_embeds;
    void* qo_indptr;
    void* kv_indptr;
    void* kv_indices;
    void* win_kv_indptr;
    void* win_kv_indices;
    void* win_kv_offsets;
    void* swa_out_cache_loc;
    int64_t req_to_token_stride;
    int64_t req_to_token_width;
    int64_t mask_token_id;
    int bs, block_size, hidden_size, swa_size, swa_out_cap, full_wgs_per_req, win_wgs_per_req, flags;
};

struct DflashPostDraftParams {
    const void* block_ids;
    const void* draft_next;
    const void* positions;
    const void* out_cache_loc;
    const void* req_pool_indices;
    const void* prefix_lens;
    void* req_to_token;
    const void* token_mapping;
    void* draft_tokens_out;
    void* g_input_ids;
    void* g_positions;
    void* g_out_cache_loc;
    void* g_req_pool_indices;
    void* g_seq_lens;
    void* qo_indptr;
    void* kv_indptr;
    void* kv_indices;
    void* win_kv_indptr;
    void* win_kv_indices;
    void* win_kv_offsets;
    void* swa_out_cache_loc;
    int64_t req_to_token_stride;
    int bs, block_size, swa_size, swa_out_cap, full_wgs_per_req, win_wgs_per_req, flags;
};

struct DraftQkvArgs {
    const void* x;
    const void* w_pack;
    const void* q_weight;
    const void* k_weight;
    const void* cos_sin_cache;
    const void* positions;
    const void* kv_loc;
    void* q_out;
    void* k_cache;
    void* v_cache;
    void* head_buf;
    void* cnt;
    int M, NHQ, NHK, rotary_dim;
    float eps;
    int _pad0;
    int64_t q_stride_tok, q_stride_head;
    int64_t k_stride_tok, k_stride_head;
    int64_t v_stride_tok, v_stride_head;
    int bf16_table, pos_i64, loc_i64, _pad1;
};
static_assert(sizeof(DraftQkvArgs) == 184);

struct DraftLinearK4096Args {
    const void* x;
    const void* w_pack;
    void* out;
    int M, N;
};
static_assert(sizeof(DraftLinearK4096Args) == 32);

struct V17MoeParams {
    const uint16_t* x;
    const uint16_t* router_w;
    const float* router_bias;
    const int* valid_rows;
    int* ids;
    float* tw;
    float* router_part;
    uint32_t* xq_eo;
    float* xs_eo;
    const uint8_t* w13_p;
    const uint8_t* w2_p;
    uint32_t* inter_q;
    float* inter_s;
    uint16_t* down;
    uint16_t* out;
    int* sorted_slots;
    int* tile_exp;
    int* tile_beg;
    int* tile_cnt;
    int* exp_cnt;
    int* exp_off;
    int* num_tiles;
    int M, with_router, skip_topk_reduce, v16_pair, max_tiles, ep_start, ep_end, atomic_mode;
    float* acc_f32;
    int skip_quant_x;
    int force_m_blk;
    const uint32_t* yield_flag;
};
static_assert(sizeof(V17MoeParams) == 232);

template <int TP>
struct PrefillArParamsT {
    uint8_t* ipc[TP];
    const uint16_t* x;
    uint16_t* out;
    const uint16_t* resid;
    uint16_t* out_resid;
    const uint16_t* gamma;
    unsigned* ctl;
    int rank, tp, numel, mode, grid_wgs, hidden;
    float eps;
    int fused_op, in_is_f16_x4;
    void* out_fp8;
    float* out_fp8_s;
    int routing_mode;
    int xcc_peer_map[8];
};
using PrefillArParams4 = PrefillArParamsT<4>;
using PrefillArParams8 = PrefillArParamsT<8>;
using PrefillArParams = PrefillArParamsT<8>;
static_assert(sizeof(PrefillArParams4) == 176 && sizeof(PrefillArParams8) == 208);

struct DecodeGateArgs {
    uint32_t* flag;
    uint32_t value;
    uint32_t _pad;
};
static_assert(sizeof(DecodeGateArgs) == 16);

struct Ep4IpcBuf {
    uint8_t* disp_fp8;
    float* disp_scale;
    int32_t* disp_ids;
    float* disp_tw;
    uint32_t* disp_flags;
    uint16_t* comb_bf16;
    uint8_t* comb_fp8;
    float* comb_scale;
    uint32_t* comb_flags;
    uint32_t* local_bar;
};
static_assert(sizeof(Ep4IpcBuf) == 80);

template <int EP>
struct EpParamsT {
    int rank;
    int M_local;
    uint32_t epoch;
    int fast_bw_xcc[EP];
    int fast_lat_xcc[EP];
    int xcc_peer_map[8];
    int routing_mode;
    const uint16_t* x_local;
    const int32_t* ids_local;
    const float* tw_local;
    uint16_t* ep_x_out;
    int32_t* ep_ids_out;
    float* ep_tw_out;
    const uint16_t* ep_y_in;
    uint16_t* y_local_out;
    Ep4IpcBuf ipc[EP];
};
using Ep4Params4 = EpParamsT<4>;
using Ep8Params8 = EpParamsT<8>;
using Ep4Params = EpParamsT<8>;
static_assert(sizeof(Ep4Params4) == 464 && sizeof(Ep8Params8) == 816);
constexpr int EP4_MAX_LOCAL_M = 512;

template <int EP>
struct EpFusedParamsT {
    EpParamsT<EP> base;
    uint32_t* ep_xq_eo_out;
    float*    ep_xs_eo_out;
    uint16_t* ep_y_f16_inout;
    uint16_t* resid_inout;
    const uint16_t* norm_gamma;
    uint8_t*  out_fp8;
    float*    out_fp8_s;
    uint16_t* aux_cat;
    int       aux_slot;
    float     norm_eps;
};
using Ep4FusedParams4 = EpFusedParamsT<4>;
using Ep8FusedParams8 = EpFusedParamsT<8>;
using Ep4FusedParams = EpFusedParamsT<8>;
static_assert(sizeof(Ep4FusedParams4) == 536 && sizeof(Ep8FusedParams8) == 888);
struct EmbedGatherArgs { const int64_t* token_ids; const uint16_t* embed_w; uint16_t* out; int M; int H; };
struct AuxCaptureArgs { const uint16_t* resid; uint16_t* aux_concat; int slot_idx; int M; };
struct DraftNormArgs { const uint16_t* x; const uint16_t* gamma; uint16_t* out; int M; float eps; };
struct AddRmsNormArgs {
    const uint16_t* x;
    uint16_t* resid;
    const uint16_t* gamma;
    uint16_t* out;
    int M;
    float eps;
};
struct VerifyAdvanceArgs {
    const int64_t* cand;
    const int64_t* pred;
    int64_t* prefix_lens;
    int64_t* new_seq_lens;
    int32_t* accept_lens;
    int64_t* bonus_tokens;
    int64_t* draft_ids;
    int64_t* out_history;
    int32_t* out_accept_hist;
    int32_t* step_counter;
    int32_t* req_to_token;
    int64_t* draft_ctx_pos;
    int64_t* draft_ctx_loc;
    int max_seq;
    int M;
    const int32_t* valid_rows;
};
struct Chain16Stage2PreArgs {
    const int64_t* draft_next_1;
    const int64_t* prefix_lens;
    const int32_t* req_to_token;
    const uint16_t* embed_w;
    int64_t* block_ids_2;
    int64_t* df_pos_2;
    int64_t* df_loc_2;
    int32_t* df_loc_i32_2;
    uint16_t* df_emb_out;
    int32_t* df_kv_indptr_2;
    int32_t* df_kv_indices;
    int64_t mask_token_id;
    int max_seq;
    int hidden_size;
};
struct Chain16CombineArgs {
    const int64_t* bonus_tokens;
    const int64_t* draft_next_1;
    const int64_t* draft_next_2;
    const int64_t* prefix_lens;
    const int32_t* req_to_token;
    int64_t* cand_tokens_out;
    int64_t* positions_out;
    int64_t* locations_out;
    int32_t* locations_i32_out;
    int32_t* qo_indptr_out;
    int32_t* kv_indptr_out;
    int32_t* kv_indices_out;
    int32_t* win_kv_indptr_out;
    int32_t* win_kv_indices_out;
    int32_t* win_kv_offsets_out;
    int max_seq;
    int target_block_size;
    int swa_size;
};
struct TopkReduceArgs { const uint16_t* down; const int32_t* ids; uint16_t* out; int32_t M; };

struct DraftCtxKvArgs {
    const uint16_t* flat_kv;
    const uint16_t* k_norm_w[5];
    const void* cos_sin_cache;
    const int64_t* positions;
    const int64_t* kv_loc;
    uint16_t* k_caches[5];
    uint16_t* v_caches[5];
    int64_t k_stride_tok;
    int64_t v_stride_tok;
    int M, nkv, rotary_dim;
    float eps, v_scale;
    int bf16_table;
};

struct StepAdvanceArgs {
    int64_t* prefix_lens;
    const int64_t* new_seq_lens;
    const int32_t* accept_lens;
    const int64_t* bonus_tokens;
    const int64_t* draft_ids;
    int64_t* out_history;
    int32_t* out_accept_hist;
    int32_t* step_counter;
    int32_t* req_to_token;
    int64_t* draft_ctx_pos;
    int64_t* draft_ctx_loc;
    int max_seq;
};

// Interactive batched AQL glue kernel arg structs (exact match with aql_full_mimo_4gpu.hip)
struct BatchBuildVerifyMetaArgs {
    const int32_t* req_to_token;
    const int32_t* prefix_lens;
    const int32_t* cand_tokens;
    const void* sp;
    const int32_t* active_b_ptr;
    const int32_t* swa_ring_bases;
    int64_t* dyn_tok_ids;
    int64_t* dyn_pos;
    int64_t* dyn_loc;
    int32_t* dyn_loc_i32;
    int64_t* dyn_swa_loc;
    int32_t* dyn_swa_loc_i32;
    int32_t* dyn_kv_offsets;
    int32_t* dyn_swa_offsets;
    int32_t* dyn_q_offsets;
    int32_t* out_valid_rows;
    int64_t pad_token_id;
    int max_pos_stride;
    int B_pad;
    int W;
    int sliding_window;
    int swa_ring_stride;
};
static_assert(sizeof(BatchBuildVerifyMetaArgs) == 160);

struct BatchCopyVerifyKvArgs {
    const int32_t* req_to_token;
    const int32_t* prefix_lens;
    const int32_t* active_b_ptr;
    const int32_t* dyn_q_offsets;
    const int32_t* swa_ring_bases;
    const int32_t* dyn_kv_offsets;
    const int32_t* dyn_swa_offsets;
    int32_t* dyn_kv_slots;
    int32_t* dyn_swa_slots;
    int max_pos_stride;
    int sliding_window;
    int swa_ring_stride;
};
static_assert(sizeof(BatchCopyVerifyKvArgs) == 88);

struct BatchGreedyVerifyAdvanceArgs {
    const int32_t* active_b_ptr;
    const int64_t* pred_ids_i64;
    const int32_t* req_to_token;
    const int32_t* dyn_q_offsets;
    const int32_t* step_idx_ptr;
    int32_t* prefix_lens;
    int32_t* cand_tokens;
    void* sp_arr;
    int64_t* out_ctx_pos;
    int64_t* out_ctx_loc;
    int64_t* out_df_pos;
    int64_t* out_df_loc;
    int32_t* out_df_loc_i32;
    int32_t* out_df_sel_idx;
    int32_t* out_ring_acc_lens;
    int32_t* out_ring_tokens;
    int max_pos_stride;
    int B_pad;
    int W;
};
static_assert(sizeof(BatchGreedyVerifyAdvanceArgs) == 144);

struct BatchBuildDraftMetaArgs {
    const int32_t* prefix_lens;
    const int32_t* cand_tokens;
    const int32_t* active_b_ptr;
    int64_t* dyn_tok_ids;
    int32_t* dyn_kv_offsets;
    int32_t* dyn_q_offsets;
    int64_t mask_token_id;
    int B_pad;
    int W;
    int draft_sliding_window;
};
static_assert(sizeof(BatchBuildDraftMetaArgs) == 72);

struct BatchCopyDraftKvArgs {
    const int32_t* req_to_token;
    const int32_t* prefix_lens;
    const int32_t* active_b_ptr;
    const int32_t* dyn_kv_offsets;
    int32_t* dyn_kv_slots;
    int max_pos_stride;
};
static_assert(sizeof(BatchCopyDraftKvArgs) == 48);

struct BatchDraftPostAdvanceArgs {
    const int32_t* active_b_ptr;
    const int64_t* draft_next_i64;
    int32_t* cand_tokens;
    void* sp_arr;
    int32_t* step_idx_ptr;
    int32_t* out_final_drafts;
    int B_pad;
    int W;
};
static_assert(sizeof(BatchDraftPostAdvanceArgs) == 56);

struct BatchAccumAffinityArgs {
    const int32_t* moe_ids;
    const int32_t* q_offsets;
    float* out_ep_hist;
    uint64_t* out_hot_mask;
    int B;
    int default_w;
    int topk;
    int num_experts;
    int ep_size;
};
static_assert(sizeof(BatchAccumAffinityArgs) == 56);

/// MiMo-V2 model-specific kernel & multi-GPU (TP4 / TP8) HSA/AQL packet-switch runtime built on top of `GpuRuntime`.
class MiMoRuntime final : public rt::GpuRuntime {
public:
    MiMoRuntime() = default;
    ~MiMoRuntime() override;

    MiMoRuntime(const MiMoRuntime&) = delete;
    MiMoRuntime& operator=(const MiMoRuntime&) = delete;

    /// Initialize `tp_size` (4 or 8) GPUs, dlopen MiMo-V2 `.so`/`.elf` modules, and boot HSA/AQL Switch.
    void init(const std::string& kernel_dir, int tp_size = 4);

    int tp_size() const { return tp_size_; }
    double profile_ms() const { return profile_ms_; }
    const Ep4IpcBuf* ep4_ipcs() const { return ep4_ipcs_; }
    const int* xcc_peer_map(int gpu) const { return xcc_maps_[gpu]; }
    bool ep4_aid_routing_valid() const { return ep4_aid_routing_valid_; }
    uint32_t* decode_gate_flag(int gpu) const { return d_decode_active_[gpu]; }
    uint64_t* decode_gate_stats(int gpu) const { return d_gate_stats_[gpu]; }

    void reset_programs();
    void add_op(
        int gpu, int kid, const void* arg_ptr, int arg_bytes,
        uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256,
        int prog_sel = 0, int cov5_off = 0, bool barrier = true,
        int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    // Typed AQL add_op overloads for TP-dependent ABI structs (auto-packs TP4 vs TP8 layout!)
    void add_op_tp(int gpu, int kid, const MoearQkvParams& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int prog_sel = 0, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void add_op_tp(int gpu, int kid, const XgpuOParams& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int prog_sel = 0, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void add_op_tp(int gpu, int kid, const PersistentLayerArgs& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int prog_sel = 0, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void add_op_tp(int gpu, int kid, const DraftMlpFp8Params& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int prog_sel = 0, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void add_op_tp(int gpu, int kid, const DraftHeadParams& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int prog_sel = 0, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void add_op_tp(int gpu, int kid, const TvI8Params& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int prog_sel = 0, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void add_op_tp(int gpu, int kid, const Ep4Params& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int prog_sel = 0, int cov5_off = -1, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void finalize_programs();
    double run_express_burst(int n_steps = 1, ExecutionLane lane = ExecutionLane::FullChip);
    // Multi-program zero-graph HSA/AQL API (for interactive batched B=2..4, M<=16!)
    int prog_create();
    void prog_destroy(int prog_id);
    void prog_add_op(
        int prog_id, int gpu, int kid, const void* arg_ptr, int arg_bytes,
        uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256,
        int cov5_off = 0, bool barrier = true,
        int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void prog_add_op_tp(int prog_id, int gpu, int kid, const MoearQkvParams& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void prog_add_op_tp(int prog_id, int gpu, int kid, const XgpuOParams& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void prog_add_op_tp(int prog_id, int gpu, int kid, const PersistentLayerArgs& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void prog_add_op_tp(int prog_id, int gpu, int kid, const DraftMlpFp8Params& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void prog_add_op_tp(int prog_id, int gpu, int kid, const DraftHeadParams& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int cov5_off = 0, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void prog_add_op_tp(int prog_id, int gpu, int kid, const Ep4Params& p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256, int cov5_off = -1, bool barrier = true, int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void prog_finalize(int prog_id);
    void prog_lower_graph(int prog_id, int gpu, hipGraph_t graph, hipStream_t stream);
    void prog_launch_async(int prog_id, int n_steps, ExecutionLane lane = ExecutionLane::FullChip);
    void prog_wait();
    size_t moear_ipc_bytes() const;
    size_t xgpu_o_ipc_bytes() const;
    size_t draft_head_ipc_bytes() const;
    size_t draft_head_part_bytes() const;
    size_t tv_i8_ipc_bytes() const;
    size_t prefill_ar_ipc_bytes() const;
    bool has_fmha_v3() const { return fmha_v3_ready_; }

    int launch_moear_qkv(const MoearQkvParams& p, hipStream_t s) const;
    int launch_verify_attn(const VerifyAttnParams& p, hipStream_t s) const;
    int launch_swa128_prefill(const SwaPrefillParams& p, hipStream_t s) const;
    int launch_xgpu_o(const XgpuOParams& p, hipStream_t s) const;
    int launch_persistent_layer(const PersistentLayerParams& p, hipStream_t s) const;
    int launch_fc5120(const XgpuOParams& p, hipStream_t s) const;
    int launch_draft_linear_k4096(const void* x, const void* w_pack, void* out, int M, int N, hipStream_t s) const;
    int launch_draft_qkv_rope_kv(const DraftQkvArgs& a, hipStream_t s) const;
    int launch_draft_mlp_fp8(const DraftMlpFp8Params& p, hipStream_t s) const;
    int launch_draft_head(const DraftHeadParams& p, hipStream_t s) const;
    int launch_dense_mlp(const DenseMlpParams& p, hipStream_t s) const;
    int launch_moe_v17(const V17MoeParams& p, hipStream_t s) const;
    int launch_moe_router_only(const V17MoeParams& p, hipStream_t s) const;
    int launch_ep4_moe_v17(const V17MoeParams& p, hipStream_t s) const;
    int preshuffle_moe_v16_pair(
        const void* w13, const void* s13, void* w13_v14,
        const void* w2, const void* s2, void* w2_v14, int E_cnt, hipStream_t s) const;
    int preshuffle_ep4_moe_v16_pair(
        const void* w13, const void* s13, void* w13_v14,
        const void* w2, const void* s2, void* w2_v14, int E_cnt, hipStream_t s) const;
    int preshuffle_moe_router(const void* rw, void* rwp, hipStream_t s) const;
    int launch_ep4_dispatch_fp8(const Ep4Params& p, int grid_wgs, hipStream_t s) const;
    int launch_ep4_combine_bf16(const Ep4Params& p, int grid_wgs, hipStream_t s) const;
    int launch_ep4_combine_fp8(const Ep4Params& p, int grid_wgs, hipStream_t s) const;
    int launch_ep4_dispatch_fp8_eo(const Ep4FusedParams& p, int grid_wgs, hipStream_t s) const;
    int launch_ep4_combine_f16_fp8(const Ep4FusedParams& p, int grid_wgs, hipStream_t s) const;
    int launch_prefill_ar(const PrefillArParams& p, hipStream_t s) const;
    int launch_rope_kv(
        const void* qkv, const void* positions, const void* cos_sin_cache, const void* locations,
        void* q_out, void* k_cache, void* v_cache,
        int M, int num_q_heads, int num_kv_heads, int rotary_dim,
        int64_t k_stride0, int64_t v_stride0, float v_scale, int cos_sin_bf16, hipStream_t s) const;
    int launch_rope_kv_ex(
        const void* qkv, const void* positions, const void* cos_sin_cache, const void* locations,
        void* q_out, void* k_cache, void* v_cache,
        void* k_contig_out, void* v_contig_out, const void* contig_indices,
        int M, int num_q_heads, int num_kv_heads, int rotary_dim,
        int64_t k_stride0, int64_t v_stride0, float v_scale, int cos_sin_bf16,
        int kv_fp8, float k_inv_scale, float v_inv_scale, hipStream_t s) const;
    int launch_fmha_v3_causal_group(
        int gpu,
        const void* q, const void* k, const void* v, void* out,
        const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_k,
        int bs, int max_seqlen_q, int max_seqlen_k, int nq, int nkv,
        float sm_scale, hipStream_t s) const;

private:
    void* h_aql_ = nullptr;
    void* h_mq_ = nullptr;
    void* h_va_ = nullptr;
    void* h_xo_ = nullptr;
    void* h_dm_ = nullptr;
    void* h_dh_ = nullptr;
    void* h_dfm_ = nullptr;
    void* h_moe_ = nullptr;
    void* h_ep4_moe_ = nullptr;
    void* h_xgmi_ = nullptr;
    void* h_pfar_ = nullptr;
    void* h_rkv_ = nullptr;
    void* h_pl_ = nullptr;
    int (*fn_full4g_init_)(const char*, const char*, const char*, const char*, const char*,
                           const char*, const char*, const char*, const char*, const char*, const char*) = nullptr;
    double (*fn_full4g_profile_ms_)() = nullptr;
    void (*fn_full4g_get_ep4_ipc_)(int, Ep4IpcBuf*) = nullptr;
    void (*fn_full4g_get_xcc_peer_map_)(int, int*) = nullptr;
    void (*fn_full4g_get_spatial_plan_)(void*) = nullptr;
    void (*fn_full4g_get_decode_gate_ptrs_)(uint32_t**, uint64_t**) = nullptr;
    void (*fn_full4g_reset_)() = nullptr;
    int (*fn_full4g_add_op_)(int, int, int, const void*, int, int, uint32_t, uint32_t, uint32_t, uint16_t, int, int, int) = nullptr;
    int (*fn_full4g_finalize_)() = nullptr;
    int (*fn_full4g_run_express_burst_ex_)(int, int, double*) = nullptr;
    int (*fn_full4g_prog_create_)() = nullptr;
    void (*fn_full4g_prog_destroy_)(int) = nullptr;
    int (*fn_full4g_prog_add_op_)(int, int, int, const void*, int, int, uint32_t, uint32_t, uint32_t, uint16_t, int, int, int) = nullptr;
    int (*fn_full4g_prog_lower_graph_)(int, int, void*, void*) = nullptr;
    int (*fn_full4g_prog_finalize_)(int) = nullptr;
    int (*fn_full4g_prog_launch_async_)(int, int, int) = nullptr;
    int (*fn_full4g_prog_wait_)() = nullptr;
    size_t (*fn_mq_ipc_)() = nullptr;
    int (*fn_mq_launch_)(const void*, void*) = nullptr;
    int (*fn_va_launch_)(const void*, void*) = nullptr;
    int (*fn_swa_prefill_launch_)(const void*, void*) = nullptr;
    size_t (*fn_xo_ipc_)() = nullptr;
    int (*fn_xo_launch_)(const void*, void*) = nullptr;
    int (*fn_pl_launch_)(const void*, void*) = nullptr;
    int (*fn_fc5120_launch_)(const void*, void*) = nullptr;
    int (*fn_linear_k4096_launch_)(const void*, const void*, void*, int, int, void*) = nullptr;
    int (*fn_draft_qkv_launch_)(
        const void*, const void*, const void*, const void*, const void*,
        const void*, const void*, void*, void*, void*, void*, void*,
        int, int, int, int, float, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
        int, int, int, void*) = nullptr;
    int (*fn_draft_mlp_launch_)(const void*, void*) = nullptr;
    int (*fn_draft_head_launch_)(const void*, void*) = nullptr;
    int (*fn_dm_launch_)(const void*, void*) = nullptr;
    size_t (*fn_dh_ipc_)() = nullptr;
    size_t (*fn_dh_part_)() = nullptr;
    size_t (*fn_tv_ipc_)() = nullptr;
    int (*fn_moe_v17_launch_)(const void*, void*) = nullptr;
    int (*fn_moe_router_only_launch_)(const void*, void*) = nullptr;
    int (*fn_moe_preshuffle_v16_)(const void*, const void*, void*, const void*, const void*, void*, int, void*) = nullptr;
    int (*fn_moe_preshuffle_router_)(const void*, void*, void*) = nullptr;
    int (*fn_ep4_moe_v17_launch_)(const void*, void*) = nullptr;
    int (*fn_ep4_moe_preshuffle_v16_)(const void*, const void*, void*, const void*, const void*, void*, int, void*) = nullptr;
    int (*fn_ep4_disp_fp8_launch_)(const void*, int, void*) = nullptr;
    int (*fn_ep4_comb_bf16_launch_)(const void*, int, void*) = nullptr;
    int (*fn_ep4_comb_fp8_launch_)(const void*, int, void*) = nullptr;
    int (*fn_ep4_disp_fp8_eo_launch_)(const void*, int, void*) = nullptr;
    int (*fn_ep4_comb_f16_fp8_launch_)(const void*, int, void*) = nullptr;
    size_t (*fn_pfar_ipc_)() = nullptr;
    int (*fn_pfar_launch_)(const void*, void*) = nullptr;
    int (*fn_rkv_launch_)(
        const void*, const void*, const void*, const void*,
        void*, void*, void*, int, int, int, int, int64_t, int64_t, float, int, void*) = nullptr;
    int (*fn_rkv_launch_ex_)(
        const void*, const void*, const void*, const void*,
        void*, void*, void*, void*, void*, const void*,
        int, int, int, int, int64_t, int64_t, float, int, int, float, float, void*) = nullptr;
    int tp_size_ = 4;
    double profile_ms_ = 0.0;
    Ep4IpcBuf ep4_ipcs_[kMaxGpus]{};
    int xcc_maps_[kMaxGpus][8]{};
    bool ep4_aid_routing_valid_ = false;
    uint32_t* d_decode_active_[kMaxGpus]{};
    uint64_t* d_gate_stats_[kMaxGpus]{};
    hipModule_t fmha_v3_mod_[kMaxGpus]{};
    hipFunction_t fmha_v3_fn_[kMaxGpus]{};
    bool fmha_v3_ready_ = false;
    bool initialized_ = false;
};

}  // namespace laminar::mimo
