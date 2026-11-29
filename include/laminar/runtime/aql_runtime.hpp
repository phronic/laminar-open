// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/execution_contract.hpp"

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <rocblas/rocblas.h>
#include <mutex>
#include <string>
#include <unordered_map>
namespace laminar::rt {

// HSA fence scopes
constexpr int HSA_FENCE_NONE = 0;
constexpr int HSA_FENCE_AGENT = 1;
constexpr int HSA_FENCE_SYSTEM = 2;

// Exact 1-to-1 match with `enum FluidKernelId` in `kernels/runtime/aql_full_mimo_4gpu.hip`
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
};

// ---------------------------------------------------------------------------
// Exact Kernel Parameter ABI Structs (static_assert verified at compile time!)
// ---------------------------------------------------------------------------
struct MoearQkvParams {
    void* ipc[4];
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
static_assert(sizeof(MoearQkvParams) == 304);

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

struct XgpuOParams {
    void* ipc[4];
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
static_assert(sizeof(XgpuOParams) == 144);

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

struct PersistentLayerParams {
    void* ipc[4];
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
static_assert(sizeof(PersistentLayerParams) == 288);

struct PersistentLayerArgs {
    PersistentLayerParams p;
    int total_wgs;
    int _pad_tail;
};

struct DraftMlpFp8Params {
    void* ipc[4];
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
static_assert(sizeof(DraftMlpFp8Params) == 208);

struct DraftHeadParams {
    void* ipc[4];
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
static_assert(sizeof(DraftHeadParams) == 160);

struct TvI8Params {
    void* ipc[4];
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
static_assert(sizeof(TvI8Params) == 240);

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

struct PrefillArParams {
    uint8_t* ipc[4];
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
    int routing_mode;       // 0 = uniform, 1 = AID-localized XCC Stage-1 RS push (FullChip only!)
    int xcc_peer_map[8];    // Per-GPU physical XCC -> peer rank (-1 = local AID)
};
static_assert(sizeof(PrefillArParams) == 176);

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

struct Ep4Params {
    int rank;
    int M_local;
    uint32_t epoch;
    int fast_bw_xcc[4];
    int fast_lat_xcc[4];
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
    Ep4IpcBuf ipc[4];
};
static_assert(sizeof(Ep4IpcBuf) == 80);
static_assert(sizeof(Ep4Params) == 464);
constexpr int EP4_MAX_LOCAL_M = 512;
constexpr int EP4_COV5_OFF = static_cast<int>(sizeof(Ep4Params));

struct Ep4FusedParams {
    Ep4Params base;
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
static_assert(sizeof(Ep4FusedParams) == 536);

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
    const int64_t* draft_next_1;     // [7] stage-1 drafts (slot 6 = 7th draft token -> stage-2 bonus!)
    const int64_t* prefix_lens;      // [1] prefix_len (after verify)
    const int32_t* req_to_token;     // [max_seq]
    const uint16_t* embed_w;         // [vocab, H]
    int64_t* block_ids_2;            // [8]
    int64_t* df_pos_2;               // [8]
    int64_t* df_loc_2;               // [8]
    int32_t* df_loc_i32_2;           // [8]
    uint16_t* df_emb_out;            // [8, H]
    int32_t* df_kv_indptr_2;         // [2] (0, prefix_len + 7)
    int32_t* df_kv_indices;          // [max_pos] (writes slots [prefix_len .. prefix_len + 7)!)
    int64_t mask_token_id;
    int max_seq;
    int hidden_size;
};
struct Chain16CombineArgs {
    const int64_t* bonus_tokens;     // [1]
    const int64_t* draft_next_1;     // [7]
    const int64_t* draft_next_2;     // [7]
    const int64_t* prefix_lens;      // [1]
    const int32_t* req_to_token;     // [max_seq]
    int64_t* cand_tokens_out;        // [15] (or [16])
    int64_t* positions_out;          // [15]
    int64_t* locations_out;          // [15]
    int32_t* locations_i32_out;      // [15]
    int32_t* qo_indptr_out;          // [2] = {0, target_block_size}
    int32_t* kv_indptr_out;          // [2] = {0, prefix_len}
    int32_t* kv_indices_out;         // [max_pos]
    int32_t* win_kv_indptr_out;      // [2] = {0, min(swa, prefix_len)}
    int32_t* win_kv_indices_out;     // [256]
    int32_t* win_kv_offsets_out;     // [1]
    int max_seq;
    int target_block_size;           // 15 (1 bonus + 7 + 7)
    int swa_size;                    // 128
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

/// C++ wrapper owning the `dlopen`-loaded HIP kernel libraries, 4-GPU HSA/AQL Packet Switch,
/// rocBLAS handles, HIP streams, and AID-localized xGMI topology profile.
class AqlRuntime {
public:
    AqlRuntime() = default;
    ~AqlRuntime();

    AqlRuntime(const AqlRuntime&) = delete;
    AqlRuntime& operator=(const AqlRuntime&) = delete;

    /// Load all 11 pre-built `.so` and `.elf` modules from `kernel_dir` and initialize 4-GPU HSA/AQL Switch.
    void init(const std::string& kernel_dir);

    double profile_ms() const { return profile_ms_; }
    const Ep4IpcBuf* ep4_ipcs() const { return ep4_ipcs_; }
    const int* xcc_peer_map(int gpu) const { return xcc_maps_[gpu]; }
    bool ep4_aid_routing_valid() const { return ep4_aid_routing_valid_; }
    const SpatialPartitionPlan& spatial_plan() const { return spatial_plan_; }
    bool spatial_cu_mask_valid() const { return spatial_plan_.valid; }
    bool spatial_wide_valid() const { return spatial_plan_.wide_valid; }
    uint32_t* decode_gate_flag(int gpu) const { return d_decode_active_[gpu]; }
    uint64_t* decode_gate_stats(int gpu) const { return d_gate_stats_[gpu]; }
    hipStream_t stream(int gpu) const { return streams_[gpu]; }
    hipStream_t comm_stream(int gpu) const { return comm_streams_[gpu]; }
    hipStream_t exp_stream(int gpu) const { return exp_streams_[gpu]; }
    hipStream_t bulk_stream(int gpu) const { return bulk_streams_[gpu]; }
    hipStream_t bulk_comm_stream(int gpu) const { return bulk_comm_streams_[gpu]; }
    hipStream_t lane_stream(int gpu, ExecutionLane lane) const {
        if (lane == ExecutionLane::SpatialBulkWide && spatial_wide_bulk_streams_[gpu]) return spatial_wide_bulk_streams_[gpu];
        if (lane == ExecutionLane::SpatialExpressWide && spatial_wide_exp_streams_[gpu]) return spatial_wide_exp_streams_[gpu];
        if (lane == ExecutionLane::SpatialBulk && spatial_bulk_streams_[gpu]) return spatial_bulk_streams_[gpu];
        if (lane == ExecutionLane::SpatialExpress && spatial_exp_streams_[gpu]) return spatial_exp_streams_[gpu];
        if (lane == ExecutionLane::SpatialBulk || lane == ExecutionLane::SpatialBulkWide) return bulk_streams_[gpu];
        return streams_[gpu];
    }
    hipStream_t lane_comm_stream(int gpu, ExecutionLane lane) const {
        if (lane == ExecutionLane::SpatialBulkWide && spatial_wide_bulk_comm_streams_[gpu]) return spatial_wide_bulk_comm_streams_[gpu];
        if (lane == ExecutionLane::SpatialBulk && spatial_bulk_comm_streams_[gpu]) return spatial_bulk_comm_streams_[gpu];
        if (lane == ExecutionLane::SpatialBulk || lane == ExecutionLane::SpatialBulkWide) return bulk_comm_streams_[gpu];
        return comm_streams_[gpu];
    }
    rocblas_handle blas(int gpu) const { return blas_[gpu]; }
    rocblas_handle bulk_blas(int gpu) const { return bulk_blas_[gpu]; }
    rocblas_handle lane_blas(int gpu, ExecutionLane lane) const {
        if (lane == ExecutionLane::SpatialBulkWide && spatial_wide_bulk_blas_[gpu]) return spatial_wide_bulk_blas_[gpu];
        if (lane == ExecutionLane::SpatialExpressWide && spatial_wide_exp_blas_[gpu]) return spatial_wide_exp_blas_[gpu];
        if (lane == ExecutionLane::SpatialBulk && spatial_bulk_blas_[gpu]) return spatial_bulk_blas_[gpu];
        if (lane == ExecutionLane::SpatialExpress && spatial_exp_blas_[gpu]) return spatial_exp_blas_[gpu];
        if (lane == ExecutionLane::SpatialBulk || lane == ExecutionLane::SpatialBulkWide) return bulk_blas_[gpu];
        return blas_[gpu];
    }
    void* lt_workspace(int gpu) const { return lt_ws_[gpu]; }
    size_t lt_workspace_bytes() const { return lt_ws_bytes_; }
    void reset_programs();
    void add_op(
        int gpu, int kid, const void* arg_ptr, int arg_bytes,
        uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, uint16_t wg = 256,
        int prog_sel = 0, int cov5_off = 0, bool barrier = true,
        int acq = HSA_FENCE_NONE, int rel = HSA_FENCE_AGENT);
    void finalize_programs();
    double run_express_burst(int n_steps = 1, ExecutionLane lane = ExecutionLane::FullChip);
    void update_op_karg(
        int gpu, int op_idx, const void* arg_ptr, int arg_bytes,
        bool is_bulk = false, int cov5_off = 0);
    void submit_bulk_async();
    bool bulk_done() const;
    void wait_bulk();

    /// 4-GPU 1-hop AID-localized xGMI BF16 All-Reduce ([M, 4096] per GPU, in-place or out-of-place).
    /// Synchronizes `streams[0..3]` (when non-null; defaults to internal `stream(0..3)` if `streams == nullptr`)
    /// and runs `tp4_ar_bf16_xcc_kernel` directly on the pre-initialized HSA/AQL queues using
    /// `ep4_ipcs()` + monotonic `local_bar[101]` auto-epoch (safe to interleave with Express AQL bursts;
    /// automatically chunks `M > EP4_MAX_LOCAL_M`).
    int launch_tp4_ar_bf16(
        int M, uint16_t* const in_ptrs[4], uint16_t* const out_ptrs[4],
        hipStream_t const streams[4] = nullptr) const;

    /// Convenience alias matching `launch_tp4_ar_bf16` using the runtime's internal `streams_[0..3]`.
    int run_tp4_ar_bf16(int M, uint16_t* const in_ptrs[4], uint16_t* const out_ptrs[4]) const;

    // Direct C kernel dispatchers (used for chunked prefill, multi-req decode, and weight preshuffle)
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
    /// Pure C++/HIP MI300 FMHA v3 ASM causal attention (head_dim=192, v_dim=128, BF16, zero Python/AITER runtime!)
    int launch_fmha_v3_causal_group(
        int gpu,
        const void* q, const void* k, const void* v, void* out,
        const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_k,
        int bs, int max_seqlen_q, int max_seqlen_k, int nq, int nkv,
        float sm_scale, hipStream_t s) const;
    /// High-throughput hipBLASLt FP8 (E4M3_FNUZ) outer-vec scaled GEMM:
    /// C_row[M, N] (BF16) = (A_row[M, K] * scale_a[M]) * (B_row[N, K] * scale_b[N])^T
    int gemm_fp8_scaled_nt(
        int gpu, int M, int N, int K,
        const uint8_t* A_fp8, const float* scale_a,
        const uint8_t* B_fp8, const float* scale_b,
        uint16_t* C_bf16, hipStream_t s, bool use_bulk_ws = false) const;
    /// BF16 row-major A[M,K] * B[N,K]^T, accumulated in FP32.
    int gemm_bf16_nt(
        int gpu, int M, int N, int K,
        const uint16_t* A_bf16, const uint16_t* B_bf16,
        uint16_t* C_bf16, hipStream_t s, bool use_bulk_ws = false) const;

private:
    int gemm_lt_nt(int gpu, int M, int N, int K, hipDataType dtype,
                   const void* A, const float* scale_a, const void* B, const float* scale_b,
                   uint16_t* C, hipStream_t s, bool use_bulk_ws) const;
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
    int (*fn_full4g_run_express_burst_)(int, double*) = nullptr;
    int (*fn_full4g_run_express_burst_ex_)(int, int, double*) = nullptr;
    int (*fn_full4g_update_op_karg_)(int, int, int, const void*, int, int) = nullptr;
    int (*fn_full4g_submit_bulk_async_)() = nullptr;
    int (*fn_full4g_bulk_done_)() = nullptr;
    int (*fn_full4g_wait_bulk_)() = nullptr;
    int (*fn_full4g_run_tp4_ar_bf16_)(int, const uint64_t*, const uint64_t*) = nullptr;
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
    double profile_ms_ = 0.0;
    Ep4IpcBuf ep4_ipcs_[4]{};
    int xcc_maps_[4][8]{};
    bool ep4_aid_routing_valid_ = false;
    SpatialPartitionPlan spatial_plan_{};
    hipStream_t streams_[4]{};
    hipStream_t comm_streams_[4]{};
    hipStream_t exp_streams_[4]{};
    hipStream_t bulk_streams_[4]{};
    hipStream_t bulk_comm_streams_[4]{};
    uint32_t* d_decode_active_[4]{};
    uint64_t* d_gate_stats_[4]{};
    hipStream_t spatial_exp_streams_[4]{};
    hipStream_t spatial_bulk_streams_[4]{};
    hipStream_t spatial_bulk_comm_streams_[4]{};
    hipStream_t spatial_wide_exp_streams_[4]{};
    hipStream_t spatial_wide_bulk_streams_[4]{};
    hipStream_t spatial_wide_bulk_comm_streams_[4]{};
    rocblas_handle blas_[4]{};
    rocblas_handle bulk_blas_[4]{};
    rocblas_handle spatial_exp_blas_[4]{};
    rocblas_handle spatial_bulk_blas_[4]{};
    rocblas_handle spatial_wide_exp_blas_[4]{};
    rocblas_handle spatial_wide_bulk_blas_[4]{};
    hipblasLtHandle_t blaslt_[4]{};
    void* lt_ws_[4]{};
    void* bulk_lt_ws_[4]{};
    size_t lt_ws_bytes_ = 128 * 1024 * 1024;
    hipModule_t fmha_v3_mod_[4]{};
    hipFunction_t fmha_v3_fn_[4]{};
    struct LtPlan {
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr;
        hipblasLtMatrixLayout_t layB = nullptr;
        hipblasLtMatrixLayout_t layC = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        bool has_algo = false;  // May be a capture-only heuristic; retry tuning outside capture.
        bool tuned = false;
        ~LtPlan();
    };
    mutable std::unordered_map<uint64_t, LtPlan> lt_plan_cache_[4];
    mutable std::mutex lt_plan_mu_[4];  // Protects descriptors through submission (scale pointers vary).
    mutable std::mutex lt_tune_mu_;     // Cold path only; all four ranks share a winner.
    mutable std::unordered_map<uint64_t, hipblasLtMatmulAlgo_t> lt_best_algo_cache_;
    bool fmha_v3_ready_ = false;
    bool initialized_ = false;
};

}  // namespace laminar::rt
