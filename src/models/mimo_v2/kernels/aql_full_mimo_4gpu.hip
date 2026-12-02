// ======================================================================================
// MI325X END-TO-END 48-LAYER ATTENTION + KV + MoE + DFLASH GPU AQL PACKET SWITCH
// Branch: exp/xcd-fluid-runtime
//
// ZERO CUDA GRAPHS. ZERO PYTHON LOOP. ZERO HOST SYNC BETWEEN TARGET VERIFY & DFLASH DRAFT!
// One single GPU-resident HSA AQL Packet Switch across all TP ranks dispatches the COMPLETE
// MiMo-V2.6-Flash-RL 48-layer hybrid transformer + 5-layer DFlash speculative engine directly
// into MI325X hardware Command Processor queues (HSA_AMD_QUEUE_PRIORITY_HIGH / _LOW):
//
//   1. Full 48-Layer Target Forward (bs=1 M=8 DFlash Verify — 100% real Furnace HSACO ELFs!):
//        - Layer 0 (Full Attn + Dense MLP):
//            embed_gather -> moear_qkv_fast16 (skip_ar, Full QKV + RoPE + KV write)
//            -> verify_attn_gqa_q8_32x32_bs1_1launch (Full causal Split-KV attention)
//            -> xgpu_o_fast16_w8a16 (o_proj + xGMI AR + resid + post_norm)
//            -> dense_gate_up_silu + dense_down (16384/TP local Dense SwiGLU MLP width)
//        - Layers 1..47 (39 SWA-128 layers + 8 Full-Attn layers, all 47 MXFP4 MoE):
//            * SWA layers (pattern==1):
//                moear_qkv_swa (1-launch MoE AR + RMSNorm + QKV + RoPE + KV write + SWA-128 Attn!)
//                -> persistent_layer_m8 (1-launch o_proj + AR + Norm + Router + MXFP4 GU + DN!)
//              (ONLY 2 AQL PACKETS PER SWA LAYER!)
//            * Full layers (pattern==0: L5,11,17,23,29,35,41,47):
//                moear_qkv_fast16 (MoE AR + RMSNorm + QKV + RoPE + KV write)
//                -> verify_attn_gqa_q8_32x32_bs1_1launch (Full causal Split-KV attention)
//                -> persistent_layer_m8 (1-launch o_proj + AR + Norm + Router + MXFP4 GU + DN!)
//              (ONLY 3 AQL PACKETS PER FULL LAYER!)
//        - Target Hidden Capture (at layers {0, 11, 23, 35, 47} -> 5×4096 = 20480 DFlash ctx!)
//        - Final Verification Head:
//            mimo_targeted_verify_i8 (1-launch exact BF16 LM-head + TP argmax + greedy chain walk
//                                     -> outputs accept_lens, bonus_tokens, new_seq_lens on GPU!)
//
//   2. Full 5-Layer DFlash Speculative Draft (100% GPU-resident, zero CPU round-trip!):
//        - dflash_pre_draft_setup (updates req_to_token, KV indices, embeds [bonus, MASK×7])
//        - fc5120 (TP-sharded [M, 20480] -> [M, 4096] + xGMI AR + hidden_norm)
//        - DFlash Context KV Materialization (projects target_hidden into all 5 draft KV slabs)
//        - 5× DFlash Decoder Layers (each layer = 3 AQL packets!):
//            * draft_qkv_qk_norm_rope_kv (QKV + QK-RMSNorm + RoPE + KV scatter)
//            * verify_attn_dflash_2w_tpar32_1launch (Bidirectional SWA-1024 draft attention)
//            * xgpu_o_fast16_w8a16 (o_proj + xGMI AR + resid + post_norm)
//            * draft_mlp_1launch_w8a16 (1-launch W8A16 SwiGLU MLP + xGMI AR + resid + next norm!)
//        - draft_head_i8_1k_inwg (1-launch TP LM-head argmax -> 7 draft next tokens!)
//        - dflash_post_draft_setup (assembles next 8 candidate tokens + updates Full & SWA KV metadata!)
//
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>
//
//   4. Live Mixed 16K Prefill + Full 48L+DFlash Decode Non-Batching Hardware Preemption:
//        - HIGH-priority Express queue runs the COMPLETE 48-layer + 5-layer DFlash cycle (~5 ms)
//        - LOW-priority Bulk queue runs 16K prefill chunks (SWA128 Prefill + V17 M=2048 MoE) concurrently!
// ======================================================================================

#include "hw_profiler.hpp"
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <elf.h>
#include <dlfcn.h>
#include <string>
#include <unordered_set>
#include <memory>
#include <unordered_map>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

#ifndef SPEC_TP
#define SPEC_TP 4
#endif
static constexpr int NGPU = SPEC_TP;
static_assert(NGPU == 4 || NGPU == 8, "MiMo AQL supports TP4 and TP8");
static constexpr int H_DIM = 4096;
static constexpr int MAX_LOCAL_M = 512;

// ======================================================================================
// Exact C Parameter Structs (static_assert verified against Furnace Python ctypes sizes!)
// ======================================================================================
struct MoearQkvParams {
    void* ipc[NGPU];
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
    int rank;
    int tp;
    int M;
    int num_q_heads;
    int num_kv_heads;
    int skip_ar;
    int cos_sin_bf16;
    float eps;
    float v_scale;
    void* swa_out;
    const void* swa_qo_indptr;
    const void* swa_kv_indptr;
    const void* swa_kv_indices;
    const void* swa_sinks;
    int swa_bs;
    int swa_max_q_len;
    int swa_window;
    int swa_kv_idx_i64;
    int swa_sink_bf16;
    int swa_append_extend_kv;
    float swa_sm_scale;
    int swa_mode;
};
static_assert(sizeof(MoearQkvParams) == (NGPU == 4 ? 304 : 336), "MoearQkvParams size mismatch");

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
    int bs;
    int max_q_len;
    int nq;
    int nkv;
    int sliding_window;
    int num_splits;
    int kv_idx_i64;
    int loc_i64;
    int sink_bf16;
    int append_extend_kv;
    int d_qk;
    int is_causal;
    float sm_scale;
    int kv_fp8;
    const void* k_scale;
    const void* v_scale;
    float k_scale_val;
    float v_scale_val;
    int k_scale_per_head;
    int v_scale_per_head;
    void* done_cnt;
};
static_assert(sizeof(VerifyAttnParams) == 200, "VerifyAttnParams size mismatch");

struct SwaPrefillParams {
    const void* q;
    const void* k;
    const void* v;
    const void* cu_seqlens_q;
    const void* cu_seqlens_k;
    const void* sinks;
    void* out;
    int64_t q_stride0;
    int64_t k_stride0;
    int64_t v_stride0;
    int64_t out_stride0;
    int bs;
    int max_seqlen_q;
    int nq;
    int nkv;
    int window_size;
    int cu_i64;
    int sink_bf16;
    float sm_scale;
};
static_assert(sizeof(SwaPrefillParams) == 120, "SwaPrefillParams size mismatch");

struct XgpuOParams {
    void* ipc[NGPU];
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
    int rank;
    int tp;
    int M;
    float eps;
};
static_assert(sizeof(XgpuOParams) == (NGPU == 4 ? 144 : 176), "XgpuOParams size mismatch");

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
static_assert(sizeof(DenseMlpParams) == 96, "DenseMlpParams size mismatch");

struct PersistentLayerParams {
    void* ipc[NGPU];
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
    int rank;
    int tp;
    int M;
    float eps;
    int router_packed;
    int _pad;
};
static_assert(sizeof(PersistentLayerParams) == (NGPU == 4 ? 288 : 320), "PersistentLayerParams size mismatch");

struct PersistentLayerArgs {
    PersistentLayerParams p;
    int total_wgs;
    int _pad_tail;
};
static_assert(offsetof(PersistentLayerArgs, total_wgs) == sizeof(PersistentLayerParams), "PersistentLayerArgs offset mismatch");
struct DraftMlpFp8Params {
    void* ipc[NGPU];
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
    int rank;
    int tp;
    int M;
    float eps;
};
static_assert(sizeof(DraftMlpFp8Params) == (NGPU == 4 ? 208 : 240), "DraftMlpFp8Params size mismatch");

struct DraftHeadParams {
    void* ipc[NGPU];
    const void* hidden;
    const void* select_index;
    const void* w_pack;
    const void* w_scale;
    void* part;
    void* topk_p;
    void* topk_index;
    void* ctl;
    int64_t shard_rows;
    int nvb;
    int nvalid;
    int rank;
    int tp;
    int bs;
    int sel_i64;
    void* valid_rows;
    float prune_tau;
    int topk;
    const void* norm_w;
    float norm_eps;
};
static_assert(sizeof(DraftHeadParams) == (NGPU == 4 ? 160 : 192), "DraftHeadParams size mismatch");

struct TvI8Params {
    void* ipc[NGPU];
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
    int n16_total;
    int nvalid;
    int rank;
    int tp;
    int M;
    float eps;
};
static_assert(sizeof(TvI8Params) == (NGPU == 4 ? 240 : 272), "TvI8Params size mismatch");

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
    int bs;
    int block_size;
    int hidden_size;
    int swa_size;
    int swa_out_cap;
    int full_wgs_per_req;
    int win_wgs_per_req;
    int flags;
};
static_assert(sizeof(DflashPreDraftParams) == 232, "DflashPreDraftParams size mismatch");

struct DflashPostDraftParams {
    const void* block_ids;
    const void* draft_next;
    const void* positions;
    const void* out_cache_loc;
    const void* req_pool_indices;
    const void* prefix_lens;
    const void* req_to_token;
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
    int bs;
    int block_size;
    int swa_size;
    int swa_out_cap;
    int full_wgs_per_req;
    int win_wgs_per_req;
    int flags;
};
static_assert(sizeof(DflashPostDraftParams) == 208, "DflashPostDraftParams size mismatch");

// Exact flattened argument layout for mimo_draft_qkv_qk_norm_rope_kv_kernel (180 bytes!)
struct DraftQkvArgs {
    const void* x;               // off 0
    const void* w_pack;          // off 8
    const void* q_weight;        // off 16
    const void* k_weight;        // off 24
    const void* cos_sin_cache;   // off 32
    const void* positions;       // off 40
    const void* kv_loc;          // off 48
    void* q_out;                 // off 56
    void* k_cache;               // off 64
    void* v_cache;               // off 72
    void* head_buf;              // off 80
    void* cnt;                   // off 88
    int M;                       // off 96
    int NHQ;                     // off 100
    int NHK;                     // off 104
    int rotary_dim;              // off 108
    float eps;                   // off 112
    int _pad0;                   // off 116 (alignment to 120)
    int64_t q_stride_tok;        // off 120
    int64_t q_stride_head;       // off 128
    int64_t k_stride_tok;        // off 136
    int64_t k_stride_head;       // off 144
    int64_t v_stride_tok;        // off 152
    int64_t v_stride_head;       // off 160
    int bf16_table;              // off 168
    int pos_i64;                 // off 172
    int loc_i64;                 // off 176
};
static_assert(sizeof(DraftQkvArgs) == 184 && offsetof(DraftQkvArgs, loc_i64) == 176, "DraftQkvArgs layout mismatch");

// Flattened args for mimo_draft_linear_k4096_bf16_kernel (32 bytes)
struct DraftLinearK4096Args {
    const void* x;
    const void* w_pack;
    void* out;
    int M;
    int N;
};
static_assert(sizeof(DraftLinearK4096Args) == 32, "DraftLinearK4096Args size mismatch");

// V17Params (for bs=64 M=512 MoE & 16K prefill chunks)
struct V17Params {
    const uint16_t* x;
    const uint16_t* router_w;
    const float* router_bias;
    const int32_t* valid_rows;
    int32_t* ids;
    float* tw;
    const uint8_t* w13_p;
    const uint8_t* w2_p;
    uint32_t* xq_eo;
    float* xs_eo;
    uint32_t* inter_q;
    float* inter_s;
    uint16_t* down;
    uint16_t* out;
    int32_t* sorted_slots;
    int32_t* tile_exp;
    int32_t* tile_beg;
    int32_t* tile_cnt;
    int32_t* num_tiles;
    int32_t* exp_cnt;
    int32_t* exp_off;
    uint32_t* vp_exp;
    uint32_t* vp_off;
    uint32_t* vp_tile_exp;
    uint32_t* vp_tile_beg;
    uint32_t* vp_tile_cnt;
    uint32_t* vp_num_tiles;
    int32_t M;
    int32_t xq_ready;
    int32_t skip_topk_reduce;
    int32_t router_ready;
    int32_t ep_start;
    int32_t ep_end;
};
static_assert(sizeof(V17Params) == 240, "V17Params size mismatch");
struct QuantV17Args   { const uint16_t* x; uint32_t* xq; float* xs; int32_t M; };
struct TopkReduceArgs { const uint16_t* down; const int32_t* ids; uint16_t* out; int32_t M; };
struct Sort1WgArgs    { const int32_t* ids; int32_t* ss; int32_t* te; int32_t* tb; int32_t* tc; int32_t* nt; int32_t ns; };
struct SortHistArgs   { const int32_t* ids; int32_t* exp_cnt; int32_t n_slots; int32_t _pad; };
struct SortScanArgs   { const int32_t* exp_cnt; int32_t* exp_off; int32_t* tile_exp; int32_t* tile_beg; int32_t* tile_cnt; int32_t* num_tiles; };
struct SortScatterArgs{ const int32_t* ids; int32_t* exp_off; int32_t* sorted_slots; int32_t n_slots; int32_t _pad; };

struct Ep4IpcBuf {
    uint8_t*  disp_fp8;
    float*    disp_scale;
    int32_t*  disp_ids;
    float*    disp_tw;
    uint32_t* disp_flags;
    uint16_t* comb_bf16;
    uint8_t*  comb_fp8;
    float*    comb_scale;
    uint32_t* comb_flags;
    uint32_t* local_bar;
};

struct Ep4Params {
    int rank;
    int M_local;
    uint32_t epoch;
    int fast_bw_xcc[NGPU];
    int fast_lat_xcc[NGPU];
    int xcc_peer_map[8];
    int routing_mode;
    const uint16_t* x_local;
    const int32_t*  ids_local;
    const float*    tw_local;
    uint16_t* ep_x_out;
    int32_t*  ep_ids_out;
    float*    ep_tw_out;
    const uint16_t* ep_y_in;
    uint16_t*       y_local_out;
    Ep4IpcBuf ipc[NGPU];
};
static_assert(sizeof(Ep4Params) == (NGPU == 4 ? 464 : 816), "Ep4Params size mismatch");

// AMDGPU cov5 implicit hidden kernargs (written right after explicit args where required!)
struct Cov5HiddenArgs {
    uint32_t block_count_x, block_count_y, block_count_z;
    uint16_t group_size_x, group_size_y, group_size_z;
    uint16_t rem_x, rem_y, rem_z;
    uint32_t pad[4];
    uint64_t off_x, off_y, off_z;
    uint16_t grid_dims;
};

// Custom lightweight GPU helper kernels (compiled right into THIS .so and dispatched via AQL too!)
//   1. Target token embed gather + aux-hidden capture
//   2. Target hidden concat capture [M, 4096] -> aux_buf[M, 5*4096] at layers {0, 11, 23, 35, 47}
//   3. DFlash context KV scatter (projects flat KV output [M, 5*2*nkv*128] + k_norm + RoPE -> draft k/v cache!)
//   4. Advance seq_lens / KV pointers between multi-step decode iterations inside 1 host launch!
struct EmbedGatherArgs {
    const int64_t* token_ids;
    const uint16_t* embed_w;
    uint16_t* out;
    int M;
    int H;
};

struct AuxCaptureArgs {
    const uint16_t* resid;      // [M, 4096] (after layer l)
    uint16_t* aux_concat;       // [M, 20480]
    int slot_idx;               // 0..4 for layers {0, 11, 23, 35, 47}
    int M;
};

struct StepAdvanceArgs {
    int64_t* prefix_lens;       // [1] -> updated from new_seq_lens
    const int64_t* new_seq_lens;// [1] (written by mimo_targeted_verify_i8)
    const int32_t* accept_lens; // [1]
    const int64_t* bonus_tokens;// [1]
    const int64_t* draft_ids;   // [8] (accepted tokens + bonus)
    int64_t* out_history;       // [max_steps * 8] ring log of accepted tokens
    int32_t* out_accept_hist;   // [max_steps]
    int32_t* step_counter;      // [1]
    int32_t* req_to_token;      // [1, max_seq]
    int64_t* draft_ctx_pos;     // [8] positions of the newly verified accepted tokens for DFlash ctx KV
    int64_t* draft_ctx_loc;     // [8] KV locations for DFlash ctx KV
    int max_seq;
};

struct DraftCtxKvArgs {
    const uint16_t* flat_kv;    // [M, 5 * 2 * 2 * 128] = [M, 2560] on TP4 (or [M, 10*256])
    const uint16_t* k_norm_w[5];// 5 layers' k_norm weights [128]
    const void* cos_sin_cache;  // bf16 [max_pos, 64] (rotary_dim=64 -> 32 cos + 32 sin)
    const int64_t* positions;   // [M]
    const int64_t* kv_loc;      // [M]
    uint16_t* k_caches[5];      // [max_tok, nkv, 128]
    uint16_t* v_caches[5];      // [max_tok, nkv, 128]
    int64_t k_stride_tok;
    int64_t v_stride_tok;
    int M;
    int nkv;                    // 2 on TP4
    int rotary_dim;             // 64
    float eps;
    float v_scale;              // 0.612 for MiMo DFlash!
    int bf16_table;
};

struct DraftNormArgs {
    const uint16_t* x;          // [M, 4096]
    const uint16_t* gamma;      // [4096]
    uint16_t* out;              // [M, 4096]
    int M;
    float eps;
};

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

// ======================================================================================
// Device Helper Kernels (compiled into libaql_full_mimo_4gpu.so, loaded via HSA!)
// ======================================================================================
extern "C" __global__ void __launch_bounds__(256, 2)
fluid_embed_gather_kernel(EmbedGatherArgs a) {
    int m = blockIdx.x;
    if (m >= a.M) return;
    int64_t tid_tok = a.token_ids[m];
    const uint4* src = reinterpret_cast<const uint4*>(a.embed_w + tid_tok * (int64_t)a.H);
    uint4* dst = reinterpret_cast<uint4*>(a.out + (int64_t)m * a.H);
    int n_vec = a.H >> 3; // 8 bf16 = 16B
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) dst[i] = src[i];
}

extern "C" __global__ void __launch_bounds__(256, 2)
fluid_aux_capture_kernel(AuxCaptureArgs a) {
    int m = blockIdx.x;
    if (m >= a.M) return;
    const uint4* src = reinterpret_cast<const uint4*>(a.resid + (int64_t)m * H_DIM);
    uint4* dst = reinterpret_cast<uint4*>(a.aux_concat + (int64_t)m * (5 * H_DIM) + (int64_t)a.slot_idx * H_DIM);
    for (int i = threadIdx.x; i < (H_DIM >> 3); i += blockDim.x) dst[i] = src[i];
}

__device__ __forceinline__ float bf_to_f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ __forceinline__ uint16_t f_to_bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

extern "C" __global__ void __launch_bounds__(256, 2)
fluid_rmsnorm_kernel(DraftNormArgs a) {
    int m = blockIdx.x;
    if (m >= a.M) return;
    const uint16_t* xr = a.x + (int64_t)m * H_DIM;
    uint16_t* yr = a.out + (int64_t)m * H_DIM;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H_DIM; i += blockDim.x) {
        float v = bf_to_f(xr[i]);
        ss += v * v;
    }
    __shared__ float sm[4];
    for (int sh = 1; sh < 64; sh <<= 1) ss += __shfl_xor(ss, sh);
    if ((threadIdx.x & 63) == 0) sm[threadIdx.x >> 6] = ss;
    __syncthreads();
    if (threadIdx.x == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(H_DIM) + a.eps);
    __syncthreads();
    float inv = sm[0];
    for (int i = threadIdx.x; i < H_DIM; i += blockDim.x) {
        yr[i] = f_to_bf(bf_to_f(xr[i]) * inv * bf_to_f(a.gamma[i]));
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
fluid_add_rmsnorm_kernel(AddRmsNormArgs a) {
    int m = blockIdx.x;
    if (m >= a.M) return;
    const uint16_t* xr = a.x + (int64_t)m * H_DIM;
    uint16_t* rr = a.resid + (int64_t)m * H_DIM;
    uint16_t* yr = a.out + (int64_t)m * H_DIM;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H_DIM; i += blockDim.x) {
        float v = bf_to_f(xr[i]) + bf_to_f(rr[i]);
        rr[i] = f_to_bf(v);
        ss += v * v;
    }
    __shared__ float sm[4];
    for (int sh = 1; sh < 64; sh <<= 1) ss += __shfl_xor(ss, sh);
    if ((threadIdx.x & 63) == 0) sm[threadIdx.x >> 6] = ss;
    __syncthreads();
    if (threadIdx.x == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(H_DIM) + a.eps);
    __syncthreads();
    float inv = sm[0];
    for (int i = threadIdx.x; i < H_DIM; i += blockDim.x) {
        yr[i] = f_to_bf(bf_to_f(rr[i]) * inv * bf_to_f(a.gamma[i]));
    }
}

extern "C" __global__ void __launch_bounds__(64, 1)
fluid_verify_advance_kernel(VerifyAdvanceArgs a) {
    if (threadIdx.x != 0) return;
    const int M_full = (a.M > 0 && a.M <= 16) ? a.M : 8;
    int M_blk = M_full;
    if (a.valid_rows != nullptr) {
        int vr = a.valid_rows[0];
        if (vr >= 1 && vr < M_blk) M_blk = vr;
    }
    int num = 0;
    int64_t out_toks[16];
    for (int j = 1; j < M_blk; ++j) {
        if (a.cand[j] == a.pred[j - 1]) {
            out_toks[num++] = a.pred[j - 1];
        } else {
            break;
        }
    }
    out_toks[num] = a.pred[num];
    int al = num + 1;
    const int step = a.step_counter[0];
    const int slot = step & 127;
    int64_t old_len = a.prefix_lens[0];
    int64_t new_len = old_len + int64_t(al);
    if (new_len >= a.max_seq - 32) new_len = old_len;
    a.accept_lens[0] = al;
    a.bonus_tokens[0] = out_toks[num];
    a.new_seq_lens[0] = new_len;
    a.out_accept_hist[slot] = al;
    for (int j = 0; j < al; ++j) {
        a.draft_ids[j] = out_toks[j];
        a.out_history[slot * 16 + j] = out_toks[j];
    }
    for (int j = 0; j < M_full; ++j) {
        if (j < al) {
            int64_t p = old_len + j;
            if (p >= a.max_seq - 1) p = a.max_seq - 1;
            a.draft_ctx_pos[j] = p;
            a.draft_ctx_loc[j] = (int64_t)a.req_to_token[p];
        } else {
            a.draft_ctx_pos[j] = 0;
            a.draft_ctx_loc[j] = -1;  // skip scatter for unaccepted draft positions!
        }
    }
    a.prefix_lens[0] = new_len;
    a.step_counter[0] = step + 1;
}

// Stage-2 preparation for 2-step chained DFlash (bs=1):
// Grid = 9 WGs x 256T: WG 0 updates metadata + appends stage-1's 7 KV slots to df_kv_indices,
// WGs 1..8 embed [draft_next_1[6], MASK x 7] into df_emb_out!
extern "C" __global__ void __launch_bounds__(256, 2)
fluid_chain16_stage2_pre_kernel(Chain16Stage2PreArgs a) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t pref = a.prefix_lens[0];
    const int64_t pref2 = pref + 7;
    if (bid == 0) {
        if (tid < 8) {
            int64_t tok = (tid == 0) ? a.draft_next_1[6] : a.mask_token_id;
            if (tok < 0 || tok >= 152576) tok = a.mask_token_id;
            const int64_t pos = pref2 + tid;
            const int64_t slot = (pos >= 0 && pos < a.max_seq) ? (int64_t)a.req_to_token[pos] : 0;
            a.block_ids_2[tid] = tok;
            a.df_pos_2[tid] = pos;
            a.df_loc_2[tid] = slot;
            a.df_loc_i32_2[tid] = (int32_t)slot;
        }
        if (tid < 7) {
            const int64_t p = pref + tid;
            if (p >= 0 && p < a.max_seq) {
                a.df_kv_indices[p] = a.req_to_token[p];
            }
        }
        if (tid == 0) {
            a.df_kv_indptr_2[0] = 0;
            a.df_kv_indptr_2[1] = (int32_t)pref2;
        }
        return;
    }
    const int m = bid - 1;
    if (m >= 8) return;
    int64_t tok = (m == 0) ? a.draft_next_1[6] : a.mask_token_id;
    if (tok < 0 || tok >= 152576) tok = a.mask_token_id;
    const uint4* src = reinterpret_cast<const uint4*>(a.embed_w + tok * (int64_t)a.hidden_size);
    uint4* dst = reinterpret_cast<uint4*>(a.df_emb_out + (int64_t)m * a.hidden_size);
    const int n_vec = a.hidden_size >> 3;
    for (int i = tid; i < n_vec; i += 256) dst[i] = src[i];
}

// Combine stage-1 [bonus, d1[0..6]] + stage-2 [d2[0..6]] -> 15-token target verify block + KV metadata!
// Grid = 3 WGs x 256T: WG 0 metadata, WG 1 full kv_indices copy, WG 2 SWA win_kv_indices copy.
extern "C" __global__ void __launch_bounds__(256, 2)
fluid_chain16_combine_kernel(Chain16CombineArgs a) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t pref = a.prefix_lens[0];
    const int W = a.target_block_size;
    if (bid == 0) {
        if (tid < W) {
            int64_t tok = a.bonus_tokens[0];
            if (tid >= 1 && tid <= 7) tok = a.draft_next_1[tid - 1];
            else if (tid >= 8 && tid <= 14) tok = a.draft_next_2[tid - 8];
            else if (tid >= 15) tok = 151675;
            if (tok < 0 || tok >= 152576) tok = 151675;
            const int64_t pos = pref + tid;
            const int64_t slot = (pos >= 0 && pos < a.max_seq) ? (int64_t)a.req_to_token[pos] : 0;
            a.cand_tokens_out[tid] = tok;
            a.positions_out[tid] = pos;
            a.locations_out[tid] = slot;
            a.locations_i32_out[tid] = (int32_t)slot;
        }
        if (tid == 0) {
            const int32_t wlen = (pref < a.swa_size) ? (int32_t)pref : a.swa_size;
            a.qo_indptr_out[0] = 0;
            a.qo_indptr_out[1] = W;
            a.kv_indptr_out[0] = 0;
            a.kv_indptr_out[1] = (int32_t)pref;
            a.win_kv_indptr_out[0] = 0;
            a.win_kv_indptr_out[1] = wlen;
            a.win_kv_offsets_out[0] = (int32_t)(pref - wlen);
        }
        return;
    }
    if (bid == 1) {
        const int32_t n = (int32_t)pref;
        for (int i = tid; i < n; i += 256) a.kv_indices_out[i] = a.req_to_token[i];
        return;
    }
    if (bid == 2) {
        const int32_t wlen = (pref < a.swa_size) ? (int32_t)pref : a.swa_size;
        const int32_t wstart = (int32_t)pref - wlen;
        for (int i = tid; i < wlen; i += 256) a.win_kv_indices_out[i] = a.req_to_token[wstart + i];
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
fluid_draft_ctx_kv_scatter_kernel(DraftCtxKvArgs a) {
    // Grid: (M * 5 * nkv), 128 threads = head_dim=128
    int bid = blockIdx.x;
    int h = bid % a.nkv;
    int t = bid / a.nkv;
    int l = t % 5;
    int m = t / 5;
    if (m >= a.M) return;
    int d = threadIdx.x; // 0..127
    int64_t loc = a.kv_loc[m];
    int64_t pos = a.positions[m];
    if (loc < 0) return;

    // flat_kv layout: [M, 5 layers, 2 (K,V), nkv, 128]
    size_t row_stride = (size_t)5 * 2 * a.nkv * 128;
    size_t k_off = (size_t)m * row_stride + ((size_t)l * 2 * a.nkv + h) * 128 + d;
    size_t v_off = (size_t)m * row_stride + (((size_t)l * 2 + 1) * a.nkv + h) * 128 + d;

    float kv = bf_to_f(a.flat_kv[k_off]);
    float vv = bf_to_f(a.flat_kv[v_off]) * a.v_scale;

    // K RMSNorm across 128 dims
    float sq = kv * kv;
    for (int sh = 1; sh < 64; sh <<= 1) sq += __shfl_xor(sq, sh);
    __shared__ float sk[2];
    if ((d & 63) == 0) sk[d >> 6] = sq;
    __syncthreads();
    float rstd = rsqrtf((sk[0] + sk[1]) * (1.0f / 128.0f) + a.eps);
    float kn = kv * rstd * bf_to_f(a.k_norm_w[l][d]);

    // Partial Neox RoPE (rotary_dim = 64 -> half = 32)
    __shared__ float skn[128];
    skn[d] = kn;
    __syncthreads();
    int half = a.rotary_dim >> 1;
    float k_rot = kn;
    if (d < a.rotary_dim) {
        int pair = (d < half) ? (d + half) : (d - half);
        int cidx = (d < half) ? d : (d - half);
        float cval, sval;
        if (a.bf16_table) {
            const uint16_t* cs = reinterpret_cast<const uint16_t*>(a.cos_sin_cache) + pos * a.rotary_dim;
            cval = bf_to_f(cs[cidx]);
            sval = bf_to_f(cs[half + cidx]);
        } else {
            const float* cs = reinterpret_cast<const float*>(a.cos_sin_cache) + pos * a.rotary_dim;
            cval = cs[cidx];
            sval = cs[half + cidx];
        }
        k_rot = (d < half) ? (kn * cval - skn[pair] * sval) : (kn * cval + skn[pair] * sval);
    }

    a.k_caches[l][loc * a.k_stride_tok + (int64_t)h * 128 + d] = f_to_bf(k_rot);
    a.v_caches[l][loc * a.v_stride_tok + (int64_t)h * 128 + d] = f_to_bf(vv);
}

extern "C" __global__ void __launch_bounds__(64, 1)
fluid_step_advance_kernel(StepAdvanceArgs a) {
    if (threadIdx.x != 0) return;
    int step = a.step_counter[0];
    int al = a.accept_lens[0];
    if (al < 1) al = 1;
    if (al > 8) al = 8;
    int64_t old_len = a.prefix_lens[0];
    int64_t new_len = a.new_seq_lens[0];
    if (new_len >= a.max_seq - 16) new_len = old_len; // clamp safety in long bench loops
    a.out_accept_hist[step] = al;
    for (int j = 0; j < al; ++j) {
        a.out_history[step * 16 + j] = a.draft_ids[j];
    }
    // Prepare draft context positions/locations for ONLY the verified accepted positions!
    for (int j = 0; j < 8; ++j) {
        if (j < al) {
            int64_t p = old_len + j;
            if (p >= a.max_seq - 1) p = a.max_seq - 1;
            a.draft_ctx_pos[j] = p;
            a.draft_ctx_loc[j] = (int64_t)a.req_to_token[p];
        } else {
            a.draft_ctx_pos[j] = 0;
            a.draft_ctx_loc[j] = -1;
        }
    }
    a.prefix_lens[0] = new_len;
    a.step_counter[0] = step + 1;
}

// GPU-side Phase Gate Writer (<0.4 us, 1 WG x 64T, zero buffer_wbl2, system-coherent sc0+sc1).
// Express AQL programs write 1u at start and 0u at end so SpatialBulk's phase gate yields ONLY
// before HBM/xGMI-heavy phases (MoE, Prefill AR) while compute-bound FMHA/GEMMs overlap freely!
struct DecodeGateArgs {
    uint32_t* flag;
    uint32_t value;
    uint32_t _pad;
};
extern "C" __global__ void __launch_bounds__(64, 1)
fluid_decode_gate_write_kernel(DecodeGateArgs a) {
    if (threadIdx.x == 0 && a.flag != nullptr) {
        asm volatile("global_store_dword %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)\n"
                     : : "v"(a.flag), "v"(a.value) : "memory");
    }
}

// ======================================================================================
// GPU-Resident Batched Speculative Glue Kernels (B=1..8, M<=16 interactive AQL tier)
// Exact parity with gpu_ops.hip batch_build_verify/draft + greedy verify/draft advance +
// expert-affinity telemetry — compiled directly into laminar_aql_switch[_tp8].elf!
// ======================================================================================
struct alignas(16) AqlBatchSamplingParam {
    float inv_temp;
    float top_p;
    float min_p;
    int32_t top_k;
    uint32_t rng_key0;
    uint32_t rng_key1;
    uint32_t rng_ctr;
    uint32_t flags;
};
static_assert(sizeof(AqlBatchSamplingParam) == 32, "AqlBatchSamplingParam must match GpuSamplingParam (32B)");

__device__ __forceinline__ int aql_bv_req_w(const AqlBatchSamplingParam& sp, int W_max) {
    int rw = static_cast<int>((sp.flags >> 8) & 0xFFu);
    if (rw < 2 || rw > W_max) rw = W_max;
    return rw;
}
__device__ __forceinline__ uint32_t aql_bv_adapt_req_w_flags(uint32_t flags, int al, int cur_w, int W_max) {
    if ((flags & 8u) == 0u) return flags;
    int next_w = cur_w;
    if (al >= cur_w && cur_w < W_max) next_w = min(W_max, cur_w + 1);
    else if (al <= 1 && cur_w > 2) next_w = max(2, cur_w - 1);
    return (flags & ~0xFF00u) | (static_cast<uint32_t>(next_w & 0xFF) << 8);
}

struct BatchBuildVerifyMetaArgs {
    const int32_t* req_to_token;
    const int32_t* prefix_lens;
    const int32_t* cand_tokens;
    const AqlBatchSamplingParam* sp;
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
extern "C" __global__ void __launch_bounds__(256, 1)
fluid_batch_build_verify_meta_kernel(BatchBuildVerifyMetaArgs a) {
    const int tid = threadIdx.x;
    const int active_b = *a.active_b_ptr;
    const int M_pad = a.B_pad * a.W;
    __shared__ int32_t sm_qo[65];
    if (tid == 0) {
        int32_t kv_acc = 0, swa_acc = 0, q_acc = 0;
        a.dyn_kv_offsets[0] = 0;
        a.dyn_swa_offsets[0] = 0;
        a.dyn_q_offsets[0] = 0;
        sm_qo[0] = 0;
        for (int b = 0; b < a.B_pad; ++b) {
            if (b < active_b) {
                const int wb = aql_bv_req_w(a.sp[b], a.W);
                const int pref = a.prefix_lens[b];
                const int total_kv = pref + wb;
                const int swa_start = (pref > a.sliding_window) ? (pref - a.sliding_window) : 0;
                kv_acc += total_kv;
                swa_acc += (total_kv - swa_start);
                q_acc += wb;
            } else {
                const int wp = (q_acc < M_pad) ? 1 : 0;
                kv_acc += wp;
                swa_acc += wp;
                q_acc += wp;
            }
            a.dyn_kv_offsets[b + 1] = kv_acc;
            a.dyn_swa_offsets[b + 1] = swa_acc;
            a.dyn_q_offsets[b + 1] = q_acc;
            sm_qo[b + 1] = q_acc;
        }
        if (a.out_valid_rows) {
            const int act_rows = (active_b > 0 && active_b <= a.B_pad) ? sm_qo[active_b] : 0;
            a.out_valid_rows[0] = max(1, act_rows);
        }
    }
    __syncthreads();
    for (int idx = tid; idx < M_pad; idx += 256) {
        a.dyn_tok_ids[idx] = a.pad_token_id;
        a.dyn_pos[idx] = 0ll;
        a.dyn_loc[idx] = 0ll;
        a.dyn_loc_i32[idx] = 0;
        if (a.dyn_swa_loc && a.dyn_swa_loc_i32) {
            a.dyn_swa_loc[idx] = 0ll;
            a.dyn_swa_loc_i32[idx] = 0;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < active_b * a.W; idx += 256) {
        const int b = idx / a.W;
        const int j = idx - b * a.W;
        const int qo = sm_qo[b];
        const int wb = sm_qo[b + 1] - qo;
        if (j < wb) {
            const int dst = qo + j;
            const int pref = a.prefix_lens[b];
            const int pos = pref + j;
            const int32_t tok = a.cand_tokens[b * 8 + j];
            const int32_t slot = a.req_to_token[static_cast<size_t>(b) * a.max_pos_stride + pos];
            a.dyn_tok_ids[dst] = static_cast<int64_t>(tok);
            a.dyn_pos[dst] = static_cast<int64_t>(pos);
            a.dyn_loc[dst] = static_cast<int64_t>(slot);
            a.dyn_loc_i32[dst] = slot;
            if (a.dyn_swa_loc && a.dyn_swa_loc_i32) {
                const int32_t rb = (a.swa_ring_bases && a.swa_ring_stride > 0) ? a.swa_ring_bases[b] : -1;
                const int32_t sl = (rb >= 0) ? (rb + (pos % a.swa_ring_stride)) : slot;
                a.dyn_swa_loc[dst] = static_cast<int64_t>(sl);
                a.dyn_swa_loc_i32[dst] = sl;
            }
        }
    }
}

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
extern "C" __global__ void __launch_bounds__(256, 2)
fluid_batch_copy_verify_kv_kernel(BatchCopyVerifyKvArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int active_b = *a.active_b_ptr;
    const int kv_off = a.dyn_kv_offsets[b];
    const int swa_off = a.dyn_swa_offsets[b];
    const int wb = a.dyn_q_offsets[b + 1] - a.dyn_q_offsets[b];
    if (b < active_b) {
        const int pref = a.prefix_lens[b];
        const int total_kv = pref + wb;
        const int32_t* src = a.req_to_token + static_cast<size_t>(b) * a.max_pos_stride;
        for (int i = tid; i < total_kv; i += 256) a.dyn_kv_slots[kv_off + i] = src[i];
        const int swa_start = (pref > a.sliding_window) ? (pref - a.sliding_window) : 0;
        const int swa_len = total_kv - swa_start;
        const int32_t rb = (a.swa_ring_bases && a.swa_ring_stride > 0) ? a.swa_ring_bases[b] : -1;
        if (rb >= 0) {
            for (int i = tid; i < swa_len; i += 256) a.dyn_swa_slots[swa_off + i] = rb + ((swa_start + i) % a.swa_ring_stride);
        } else {
            for (int i = tid; i < swa_len; i += 256) a.dyn_swa_slots[swa_off + i] = src[swa_start + i];
        }
    } else if (tid < wb) {
        a.dyn_kv_slots[kv_off + tid] = 0;
        a.dyn_swa_slots[swa_off + tid] = 0;
    }
}

struct BatchGreedyVerifyAdvanceArgs {
    const int32_t* active_b_ptr;
    const int64_t* pred_ids_i64;
    const int32_t* req_to_token;
    const int32_t* dyn_q_offsets;
    const int32_t* step_idx_ptr;
    int32_t* prefix_lens;
    int32_t* cand_tokens;
    AqlBatchSamplingParam* sp_arr;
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
extern "C" __global__ void __launch_bounds__(256, 2)
fluid_batch_greedy_verify_advance_kernel(BatchGreedyVerifyAdvanceArgs a) {
    const int b = blockIdx.x;
    if (b >= a.B_pad) return;
    const int tid = threadIdx.x;
    const int active_b = *a.active_b_ptr;
    const int qo_b = a.dyn_q_offsets ? a.dyn_q_offsets[b] : (b * a.W);
    const int wb = a.dyn_q_offsets ? (a.dyn_q_offsets[b + 1] - qo_b) : a.W;
    const int Kb = max(0, wb - 1);
    const int K = a.W - 1;
    if (b == 0 && a.dyn_q_offsets != nullptr) {
        const int tail_beg = a.dyn_q_offsets[a.B_pad];
        const int M_pad = a.B_pad * a.W;
        for (int idx = tail_beg + tid; idx < M_pad; idx += 256) {
            a.out_ctx_pos[idx] = 0ll;
            a.out_ctx_loc[idx] = -1ll;
        }
    }
    if (b >= active_b) {
        if (tid < wb) { a.out_ctx_pos[qo_b + tid] = 0ll; a.out_ctx_loc[qo_b + tid] = -1ll; }
        if (tid < a.W) { a.out_df_pos[b * a.W + tid] = 0ll; a.out_df_loc[b * a.W + tid] = 0ll; a.out_df_loc_i32[b * a.W + tid] = 0; }
        if (tid < K) a.out_df_sel_idx[b * K + tid] = b * a.W + tid + 1;
        return;
    }
    if (tid == 0) {
        int32_t preds[8];
        for (int j = 0; j < wb; ++j) preds[j] = static_cast<int32_t>(a.pred_ids_i64[qo_b + j]);
        const AqlBatchSamplingParam sp = a.sp_arr[b];
        const bool has_draft = ((sp.flags & 2u) != 0u);
        int32_t acc[8];
        int al = 0;
        for (int j = 0; j < Kb; ++j) {
            acc[al++] = preds[j];
            if (!has_draft || preds[j] != a.cand_tokens[b * 8 + 1 + j]) break;
            if (j == Kb - 1) acc[al++] = preds[Kb];
        }
        if (al < 1) al = 1;
        if (al > wb) al = wb;
        const int32_t old_pref = a.prefix_lens[b];
        const int32_t new_pref = old_pref + al;
        a.prefix_lens[b] = new_pref;
        a.cand_tokens[b * 8 + 0] = acc[al - 1];
        a.sp_arr[b].flags = aql_bv_adapt_req_w_flags(sp.flags, al, wb, a.W);
        const int32_t* slots = a.req_to_token + static_cast<size_t>(b) * a.max_pos_stride;
        for (int j = 0; j < wb; ++j) {
            if (j < al) {
                a.out_ctx_pos[qo_b + j] = static_cast<int64_t>(old_pref + j);
                a.out_ctx_loc[qo_b + j] = static_cast<int64_t>(slots[old_pref + j]);
            } else {
                a.out_ctx_pos[qo_b + j] = 0ll;
                a.out_ctx_loc[qo_b + j] = -1ll;
            }
        }
        for (int j = 0; j < a.W; ++j) {
            const int32_t df_s = slots[new_pref + j];
            a.out_df_pos[b * a.W + j] = static_cast<int64_t>(new_pref + j);
            a.out_df_loc[b * a.W + j] = static_cast<int64_t>(df_s);
            a.out_df_loc_i32[b * a.W + j] = df_s;
        }
        for (int j = 0; j < K; ++j) a.out_df_sel_idx[b * K + j] = b * a.W + j + 1;
        if (a.out_ring_acc_lens && a.out_ring_tokens) {
            const int s = a.step_idx_ptr ? ((*a.step_idx_ptr) & 7) : 0;
            a.out_ring_acc_lens[s * 64 + b] = al;
            for (int j = 0; j < 8; ++j) a.out_ring_tokens[(s * 64 + b) * 8 + j] = (j < al) ? acc[j] : 0;
        }
    }
}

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
extern "C" __global__ void __launch_bounds__(256, 1)
fluid_batch_build_draft_meta_kernel(BatchBuildDraftMetaArgs a) {
    const int tid = threadIdx.x;
    const int active_b = *a.active_b_ptr;
    if (tid == 0) {
        int32_t kv_acc = 0;
        a.dyn_kv_offsets[0] = 0;
        a.dyn_q_offsets[0] = 0;
        for (int b = 0; b < a.B_pad; ++b) {
            if (b < active_b) {
                const int pref = a.prefix_lens[b];
                kv_acc += (a.draft_sliding_window > 0) ? min(pref, a.draft_sliding_window) : pref;
            }
            a.dyn_kv_offsets[b + 1] = kv_acc;
            a.dyn_q_offsets[b + 1] = (b + 1) * a.W;
        }
    }
    const int M_pad = a.B_pad * a.W;
    for (int idx = tid; idx < M_pad; idx += 256) {
        const int b = idx / a.W;
        const int j = idx - b * a.W;
        a.dyn_tok_ids[idx] = (b < active_b && j == 0) ? static_cast<int64_t>(a.cand_tokens[b * 8 + 0]) : a.mask_token_id;
    }
}

struct BatchCopyDraftKvArgs {
    const int32_t* req_to_token;
    const int32_t* prefix_lens;
    const int32_t* active_b_ptr;
    const int32_t* dyn_kv_offsets;
    int32_t* dyn_kv_slots;
    int max_pos_stride;
};
extern "C" __global__ void __launch_bounds__(256, 2)
fluid_batch_copy_draft_kv_kernel(BatchCopyDraftKvArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int active_b = *a.active_b_ptr;
    if (b >= active_b) return;
    const int pref = a.prefix_lens[b];
    const int kv_off = a.dyn_kv_offsets[b];
    const int len = a.dyn_kv_offsets[b + 1] - kv_off;
    const int32_t* src = a.req_to_token + static_cast<size_t>(b) * a.max_pos_stride + (pref - len);
    for (int i = tid; i < len; i += 256) a.dyn_kv_slots[kv_off + i] = src[i];
}

struct BatchDraftPostAdvanceArgs {
    const int32_t* active_b_ptr;
    const int64_t* draft_next_i64;
    int32_t* cand_tokens;
    AqlBatchSamplingParam* sp_arr;
    int32_t* step_idx_ptr;
    int32_t* out_final_drafts;
    int B_pad;
    int W;
};
extern "C" __global__ void __launch_bounds__(64, 1)
fluid_batch_draft_post_advance_kernel(BatchDraftPostAdvanceArgs a) {
    const int b = blockIdx.x;
    if (b >= a.B_pad) return;
    const int tid = threadIdx.x;
    const int active_b = *a.active_b_ptr;
    const int K = a.W - 1;
    if (b < active_b && tid < K) {
        const int32_t dt = static_cast<int32_t>(a.draft_next_i64[b * K + tid]);
        a.cand_tokens[b * 8 + 1 + tid] = dt;
        if (a.out_final_drafts) a.out_final_drafts[b * 7 + tid] = dt;
        if (tid == 0) a.sp_arr[b].flags |= 2u;
    }
    if (b == 0 && tid == 0 && a.step_idx_ptr) *a.step_idx_ptr = ((*a.step_idx_ptr) + 1) & 7;
}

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
extern "C" __global__ void __launch_bounds__(64, 1)
fluid_batch_accum_affinity_kernel(BatchAccumAffinityArgs a) {
    if (!a.out_ep_hist || !a.out_hot_mask) return;
    const int b = blockIdx.x;
    if (b >= a.B) return;
    const int tid = threadIdx.x;
    const int r_beg = a.q_offsets ? a.q_offsets[b] : (b * a.default_w);
    const int r_end = a.q_offsets ? a.q_offsets[b + 1] : ((b + 1) * a.default_w);
    const int n_slots = max(0, r_end - r_beg) * a.topk;
    const int exp_per_rank = max(1, a.num_experts / max(1, a.ep_size));
    __shared__ uint32_t sm_rcnt[8];
    __shared__ unsigned long long sm_mask[4];
    if (tid < 8) sm_rcnt[tid] = 0u;
    if (tid < 4) sm_mask[tid] = 0ull;
    __syncthreads();
    for (int i = tid; i < n_slots; i += 64) {
        const int row = r_beg + (i / a.topk);
        const int k = i % a.topk;
        const int32_t eid = a.moe_ids[row * a.topk + k];
        if (eid >= 0 && eid < a.num_experts) {
            const int ep_r = min(a.ep_size - 1, eid / exp_per_rank);
            if (ep_r >= 0 && ep_r < 8) atomicAdd(&sm_rcnt[ep_r], 1u);
            const uint32_t e256 = static_cast<uint32_t>(eid) & 255u;
            atomicOr(&sm_mask[e256 >> 6], 1ull << (e256 & 63u));
        }
    }
    __syncthreads();
    const int ep_n = min(8, max(1, a.ep_size));
    if (tid < ep_n) a.out_ep_hist[b * ep_n + tid] = static_cast<float>(sm_rcnt[tid]);
    if (tid < 4) a.out_hot_mask[b * 4 + tid] = static_cast<uint64_t>(sm_mask[tid]);
}

// ======================================================================================
// Low-level HSA AQL Queue & Wave64-Parallel Packet Emission Infrastructure
// ======================================================================================
struct KernelDesc { uint64_t obj; uint32_t grp; uint32_t prv; uint32_t arg_sz; };


struct alignas(64) KernArgSlot { uint8_t bytes[1024]; };

// Complete Kernel Descriptor Table (loaded from all 8 compiled HSACO ELFs on each GPU!)
struct FullMimoKernelTable {
    // Target 48-layer Express (bs=1 M=8) kernels:
    KernelDesc moear_qkv_fast16_skipar;     // L0: skip_ar=true, moe_ids=false, M<=8
    KernelDesc moear_qkv_fast16_ar_noid;    // L1 (after Dense L0): skip_ar=false, moe_ids=false, M<=8
    KernelDesc moear_qkv_fast16_ar_ids;     // Full L5..L47 (after MoE): skip_ar=false, moe_ids=true, M<=8
    KernelDesc moear_qkv_swa_ar_noid;       // SWA L1 (after Dense L0): skip_ar=false, moe_ids=false, M<=8, preload=true
    KernelDesc moear_qkv_swa_ar_ids;        // SWA L2..L46 (after MoE): skip_ar=false, moe_ids=true, M<=8, preload=true
    KernelDesc moear_qkv_swa_ar_noid_fp8;   // SWA L1 FP8 KV
    KernelDesc moear_qkv_swa_ar_ids_fp8;    // SWA L2..L46 FP8 KV
    KernelDesc verify_attn_full_bs1_1l;     // 1-launch fused 32x32x8 bs=1 Full Attn (d=192, causal, fast_i32, fused_s2)
    KernelDesc verify_attn_full_bs1_1l_fp8; // 1-launch fused 32x32x8 bs=1 Full Attn FP8 E4M3FNUZ KV!
    KernelDesc xgpu_o_fast16_w8a16;         // L0 + DFlash o_proj (W8A16 + xGMI AR + resid + norm)
    KernelDesc dense_gu_silu;               // L0 Dense MLP gate_up + SiLU
    KernelDesc dense_down;                  // L0 Dense MLP down
    KernelDesc persistent_layer_m8;         // L1..L47 1-launch o_proj + AR + Norm + Router + MXFP4 GU + DN!
    KernelDesc tv_i8_verify;                // 1-launch TP4 exact BF16 LM-head (with res_in) + greedy chain walk!
    KernelDesc tv_i8_verify_nores;          // 1-launch TP4 exact BF16 LM-head (no res_in) + greedy chain walk!
    // 5-Layer DFlash Draft kernels:
    KernelDesc dflash_pre_setup;            // dflash_pre_draft_setup_kernel
    KernelDesc dflash_post_setup;           // dflash_post_draft_setup_kernel
    KernelDesc xgpu_o_fc5120;               // DFlash target_hidden [M,20480]->[M,4096] + xGMI AR + hidden_norm
    KernelDesc draft_linear_k4096;          // DFlash flat context KV projection [M,4096]->[M,2560]
    KernelDesc draft_qkv_rope_kv;           // DFlash QKV + QK-RMSNorm + RoPE + KV write (1-launch!)
    KernelDesc verify_attn_dflash_1l;       // DFlash 1-launch bidirectional SWA-1024 attention!
    KernelDesc draft_mlp_1l_norm;           // DFlash L0..L3 1-launch W8A16 MLP + xGMI AR + resid + next norm!
    KernelDesc draft_mlp_1l_nonorm;         // DFlash L4 1-launch W8A16 MLP + xGMI AR + resid!
    KernelDesc draft_head_i8_1k;            // DFlash 1-launch TP4 INT8 LM-head argmax!
    KernelDesc draft_head_i8_1k_v2;         // DFlash 1-launch TP4 INT8 LM-head + online (max,sum_exp) L0 prob pre-trim!
    // High-Batch (bs=64, M_glob=512) & 16K Prefill kernels (Dual-Residency TP4 <-> DP4+EP4!):
    KernelDesc moear_qkv_hi_sa_skipar;      // DP4 local QKV stage A (skip_ar=true, 0 MoE AR!)
    KernelDesc moear_qkv_hi_sa_ar;          // TP4 QKV stage A (with INT8 MoE AR!)
    KernelDesc moear_qkv_hi_sb_m64;         // TP4 QKV stage B (M=512 -> 64x2)
    KernelDesc moear_qkv_hi_sb_m32;         // DP4 QKV stage B (M=128 -> 32x1)
    KernelDesc verify_attn_hi_s1;           // Full Attn M=512/128 Stage 1 (32x32 1xHBM)
    KernelDesc verify_attn_hi_s2;           // Full Attn M=512/128 Stage 2
    KernelDesc verify_attn_swa_hi;          // SWA-128 Attn M=512/128 1-pass
    KernelDesc xgpu_o_quant_x;              // W8A8 o_proj quant_x
    KernelDesc xgpu_o_w8a8_gemm_tp4;        // TP4 o_proj W8A8 GEMM (with xGMI AR)
    KernelDesc xgpu_o_w8a8_gemm_dp4;        // DP4 o_proj W8A8 GEMM (local, 0 AR!)
    KernelDesc xgpu_o_hi_red_tp4;           // TP4 o_proj reduce + resid + norm
    KernelDesc xgpu_o_hi_red_dp4;           // DP4 o_proj reduce + resid + norm (0 AR!)
    KernelDesc tp4_v17_quant_x;             // V17 M=512/2048 MoE quant
    KernelDesc tp4_v17_sort_1wg;            // V17 M=512 MoE sort (1 WG)
    KernelDesc tp4_v17_sort_hist;           // V17 M=2048 MoE sort hist
    KernelDesc tp4_v17_sort_scan;           // V17 M=2048 MoE sort scan
    KernelDesc tp4_v17_sort_scatter;        // V17 M=2048 MoE sort scatter
    KernelDesc tp4_v17_gu_m32;              // TP4 I=512 V17 M32 GU
    KernelDesc tp4_v17_dn_m32;              // TP4 I=512 V17 M32 DN
    KernelDesc tp4_v17_gu_m64;              // TP4 I=512 V17 M64 GU (prefill 2048)
    KernelDesc tp4_v17_dn_m64;              // TP4 I=512 V17 M64 DN (prefill 2048)
    KernelDesc tp4_v17_topk_vec;            // TP4 V17 topk reduce
    KernelDesc tp4_v17_topk_4wg;            // TP4 V17 4WG topk reduce (prefill 2048)
    KernelDesc ep4_v17_gu_m32;              // EP4 I=2048 64E V17 M32 GU
    KernelDesc ep4_v17_dn_m32;              // EP4 I=2048 64E V17 M32 DN
    KernelDesc ep4_v17_topk_vec;            // EP4 V17 topk reduce
    KernelDesc swa128_prefill;              // SWA-128 Prefill kernel (for real 16K prefill chunks!)
    KernelDesc xgmi_ep4_disp_fp8;           // AID-localized EP4 FP8 dispatch
    KernelDesc xgmi_ep4_comb_bf16;          // AID-localized EP4 BF16 combine
    KernelDesc xgmi_ep4_comb_fp8;           // AID-localized EP4 FP8 combine
    KernelDesc xgmi_tp4_ar_bf16;            // AID-localized TP4 BF16 AR

    // Lightweight GPU Glue Kernels (from our own .so):
    KernelDesc glue_embed_gather;
    KernelDesc glue_aux_capture;
    KernelDesc glue_rmsnorm;
    KernelDesc glue_draft_ctx_kv;
    KernelDesc glue_step_advance;
    KernelDesc draft_head_bf16_m8;
    KernelDesc glue_add_rmsnorm;
    KernelDesc glue_verify_advance;
    // Solo M=16 super-speculation kernels (direct16 & chained16!)
    KernelDesc moear_qkv_fast16_m16_skipar;
    KernelDesc moear_qkv_fast16_m16_ar_noid;
    KernelDesc moear_qkv_fast16_m16_ar_ids;
    KernelDesc moear_qkv_swa_m16_ar_noid_fp8;
    KernelDesc moear_qkv_swa_m16_ar_ids_fp8;
    KernelDesc moear_qkv_swa_m16_ar_noid;
    KernelDesc moear_qkv_swa_m16_ar_ids;
    KernelDesc xgpu_o_fast16_w8a16_m16;
    KernelDesc persistent_layer_m16;
    KernelDesc xgpu_o_fc5120_m16;
    KernelDesc draft_mlp_1l_m16_norm;
    KernelDesc draft_mlp_1l_m16_nonorm;
    KernelDesc verify_attn_full_m16_s1;
    KernelDesc verify_attn_dflash_m16_s1;
    KernelDesc verify_attn_split_s2;
    KernelDesc glue_chain16_stage2_pre;
    KernelDesc glue_chain16_combine;
    KernelDesc glue_decode_gate_write;
    // Interactive batched AQL (B=2..4, M<=16) kernels:
    KernelDesc verify_attn_full_b4_1l;      // B=2..4 1-launch fused 32x32x8 Full Attn BF16 KV
    KernelDesc verify_attn_full_b4_1l_fp8;  // B=2..4 1-launch fused 32x32x8 Full Attn FP8 KV
    KernelDesc verify_attn_dflash_b4_1l;    // B=2..4 1-launch 4w tpar64 2buf DFlash Attn
    KernelDesc draft_head_i8_1k_v2_m16;     // bs=9..16 INT8 draft head (v2 MT=1)
    KernelDesc glue_batch_build_verify_meta;
    KernelDesc glue_batch_copy_verify_kv;
    KernelDesc glue_batch_greedy_verify_advance;
    KernelDesc glue_batch_build_draft_meta;
    KernelDesc glue_batch_copy_draft_kv;
    KernelDesc glue_batch_draft_post_advance;
    KernelDesc glue_batch_accum_affinity;
};

// Static Packet Descriptor (compiled once at init into HBM3e — GPU controller blasts the ENTIRE
// 48-layer + 5-layer DFlash program in ONE wave64-parallel loop in ~5 µs with 0 branches!)
struct alignas(16) AqlOpDesc {
    uint64_t kobj;
    uint64_t karg;
    uint32_t gx, gy, gz;
    uint16_t wg_x, wg_y, wg_z, dims;
    uint32_t prv, grp;
    uint16_t barrier;       // 1 = barrier before dispatch
    uint16_t rel_scope;     // HSA_FENCE_SCOPE_NONE / AGENT / SYSTEM
    uint16_t acq_scope;     // HSA_FENCE_SCOPE_NONE / AGENT / SYSTEM
    uint16_t flags;         // bit0 = wait-signal boundary
};


// ======================================================================================
// HSA ELF Loader & C ABI Runtime (Supports Arbitrary Multi-Kernel 48L+KV+DFlash Programs!)
// ======================================================================================
struct HsaGpus { std::vector<hsa_agent_t> devs; };
static hsa_status_t find_gpu_cb(hsa_agent_t a, void* data) {
    hsa_device_type_t t;
    hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU) reinterpret_cast<HsaGpus*>(data)->devs.push_back(a);
    return HSA_STATUS_SUCCESS;
}

static hsa_executable_t load_elf(hsa_agent_t gpu, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FATAL: cannot open ELF %s\n", path); return {0}; }
    fseek(f, 0, SEEK_END); size_t sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(sz);
    if (fread(buf.data(), 1, sz, f) != sz) { fclose(f); return {0}; }
    fclose(f);
    hsa_code_object_reader_t rdr;
    hsa_code_object_reader_create_from_memory(buf.data(), buf.size(), &rdr);
    hsa_executable_t exe;
    hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &exe);
    hsa_status_t st = hsa_executable_load_agent_code_object(exe, gpu, rdr, nullptr, nullptr);
    if (st != HSA_STATUS_SUCCESS) fprintf(stderr, "FATAL: load_agent_code_object %s failed %d\n", path, (int)st);
    hsa_executable_freeze(exe, nullptr);
    return exe;
}

static KernelDesc load_kd(hsa_executable_t exe, hsa_agent_t gpu, const char* sym_name) {
    hsa_executable_symbol_t sym;
    hsa_status_t st = hsa_executable_get_symbol_by_name(exe, sym_name, &gpu, &sym);
    if (st != HSA_STATUS_SUCCESS) {
        return {};
    }
    KernelDesc kd{};
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kd.obj);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &kd.grp);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &kd.prv);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kd.arg_sz);
    return kd;
}

struct FullMimoSwitchCtx {
    RuntimeHwPlan plan;
    hsa_agent_t gpu[NGPU];
    hsa_queue_t *q_exp[NGPU], *q_exp_spatial[NGPU], *q_exp_spatial_wide[NGPU];
    hsa_signal_t sig_exp[NGPU], sig_exp_spatial[NGPU], sig_exp_spatial_wide[NGPU];
    bool spatial_q_valid = false;
    bool spatial_wide_q_valid = false;
    uint32_t* d_decode_active[NGPU]{};  // Per-GPU [1] uint32 system-coherent decode-active flag
    uint64_t* d_gate_stats[NGPU]{};     // Per-GPU [4] uint64: [0]=waits, [1]=wait_cyc, [2]=timeouts, [3]=passes
    FullMimoKernelTable kt[NGPU];
    KernArgSlot* d_ka_pool[NGPU];       // 4096 slots per GPU for solo Express AQL
    int ka_used[NGPU];
    std::vector<AqlOpDesc> h_exp_ops[NGPU];
    std::vector<AqlOpDesc> h_sp_exp_ops[NGPU];
    std::vector<AqlOpDesc> h_sp_exp_wide_ops[NGPU];
    Ep4IpcBuf ep4_ipc[NGPU];
    // Multi-program AQL registry (zero-graph interactive batched decode programs, each with own HBM3e kernarg slab!)
    struct CompiledProg {
        std::vector<AqlOpDesc> h_ops[NGPU];
        std::vector<KernArgSlot> h_ka[NGPU];
        KernArgSlot* d_ka[NGPU]{};
        std::vector<uint8_t> h_ka_dyn[NGPU];  // Variable-stride 64B-aligned kernarg arena for lowered ops
        uint8_t* d_ka_dyn[NGPU]{};
        bool finalized = false;
    };
    // Universal Stream-to-AQL Lowering Cache (official hsa_ven_amd_loader + AMDGPU MsgPack .note metadata)
    struct LowerKernelMeta {
        struct Arg { uint32_t off, sz; };
        uint32_t ksz = 0;
        std::vector<Arg> args;
        int bcx = -1, bcy = -1, bcz = -1;
        int gsx = -1, gsy = -1, gsz = -1;
        int remx = -1, remy = -1, remz = -1;
        int gd = -1;
    };
    struct LowerKernelInfo {
        uint64_t kobj = 0;
        uint32_t grp = 0, prv = 0, ksz = 0;
        LowerKernelMeta meta;
        bool has_meta = false;
    };
    hsa_ven_amd_loader_1_03_pfn_t amd_loader{};
    bool amd_loader_ok = false;
    const char* (*fn_hip_kname_ref)(const hipFunction_t) = nullptr;
    const char* (*fn_hip_kname_by_ptr)(const void*, hipStream_t) = nullptr;
    std::unordered_set<uint64_t> parsed_lcos;
    std::unordered_map<uint64_t, void*> exec_fbase;  // hsa_executable handle -> dladdr dli_fbase of its .so
    std::unordered_map<uint64_t, std::unordered_map<std::string, LowerKernelMeta>> exec_metas;
    std::unordered_map<std::string, LowerKernelMeta> lco_metas;
    std::unordered_map<uint64_t, LowerKernelInfo> lower_kcache[NGPU];
    int next_prog_id = 1;
    std::unordered_map<int, std::unique_ptr<CompiledProg>> progs;
    int active_async_lane = 0;  // 0=FullChip, 1=SpatialExpress, 2=SpatialExpressWide
};

static FullMimoSwitchCtx* gf = nullptr;

// Kernel ID enum for Python/C++ program builder (maps cleanly to FullMimoKernelTable!)
enum FluidKernelId : int {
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
static KernelDesc get_kd_by_id(const FullMimoKernelTable& kt, int kid) {
    switch (kid) {
        case K_MOEAR_QKV_FAST16_SKIPAR:  return kt.moear_qkv_fast16_skipar;
        case K_MOEAR_QKV_FAST16_AR_NOID: return kt.moear_qkv_fast16_ar_noid;
        case K_MOEAR_QKV_FAST16_AR_IDS:  return kt.moear_qkv_fast16_ar_ids;
        case K_MOEAR_QKV_SWA_AR_NOID:    return kt.moear_qkv_swa_ar_noid;
        case K_MOEAR_QKV_SWA_AR_IDS:     return kt.moear_qkv_swa_ar_ids;
        case K_VERIFY_ATTN_FULL_BS1_1L:  return kt.verify_attn_full_bs1_1l;
        case K_XGPU_O_FAST16_W8A16:      return kt.xgpu_o_fast16_w8a16;
        case K_DENSE_GU_SILU:            return kt.dense_gu_silu;
        case K_DENSE_DOWN:               return kt.dense_down;
        case K_PERSISTENT_LAYER_M8:      return kt.persistent_layer_m8;
        case K_TV_I8_VERIFY:             return kt.tv_i8_verify;
        case K_DFLASH_PRE_SETUP:         return kt.dflash_pre_setup;
        case K_DFLASH_POST_SETUP:        return kt.dflash_post_setup;
        case K_XGPU_O_FC5120:            return kt.xgpu_o_fc5120;
        case K_DRAFT_LINEAR_K4096:       return kt.draft_linear_k4096;
        case K_DRAFT_QKV_ROPE_KV:        return kt.draft_qkv_rope_kv;
        case K_VERIFY_ATTN_DFLASH_1L:    return kt.verify_attn_dflash_1l;
        case K_DRAFT_MLP_1L_NORM:        return kt.draft_mlp_1l_norm;
        case K_DRAFT_MLP_1L_NONORM:      return kt.draft_mlp_1l_nonorm;
        case K_DRAFT_HEAD_I8_1K:         return kt.draft_head_i8_1k;
        case K_MOEAR_QKV_HI_SA_SKIPAR:   return kt.moear_qkv_hi_sa_skipar;
        case K_MOEAR_QKV_HI_SA_AR:       return kt.moear_qkv_hi_sa_ar;
        case K_MOEAR_QKV_HI_SB_M64:      return kt.moear_qkv_hi_sb_m64;
        case K_MOEAR_QKV_HI_SB_M32:      return kt.moear_qkv_hi_sb_m32;
        case K_VERIFY_ATTN_HI_S1:        return kt.verify_attn_hi_s1;
        case K_VERIFY_ATTN_HI_S2:        return kt.verify_attn_hi_s2;
        case K_VERIFY_ATTN_SWA_HI:       return kt.verify_attn_swa_hi;
        case K_XGPU_O_QUANT_X:           return kt.xgpu_o_quant_x;
        case K_XGPU_O_W8A8_GEMM_TP4:     return kt.xgpu_o_w8a8_gemm_tp4;
        case K_XGPU_O_W8A8_GEMM_DP4:     return kt.xgpu_o_w8a8_gemm_dp4;
        case K_XGPU_O_HI_RED_TP4:        return kt.xgpu_o_hi_red_tp4;
        case K_XGPU_O_HI_RED_DP4:        return kt.xgpu_o_hi_red_dp4;
        case K_TP4_V17_QUANT_X:          return kt.tp4_v17_quant_x;
        case K_TP4_V17_SORT_1WG:         return kt.tp4_v17_sort_1wg;
        case K_TP4_V17_SORT_HIST:        return kt.tp4_v17_sort_hist;
        case K_TP4_V17_SORT_SCAN:        return kt.tp4_v17_sort_scan;
        case K_TP4_V17_SORT_SCATTER:     return kt.tp4_v17_sort_scatter;
        case K_TP4_V17_GU_M32:           return kt.tp4_v17_gu_m32;
        case K_TP4_V17_DN_M32:           return kt.tp4_v17_dn_m32;
        case K_TP4_V17_GU_M64:           return kt.tp4_v17_gu_m64;
        case K_TP4_V17_DN_M64:           return kt.tp4_v17_dn_m64;
        case K_TP4_V17_TOPK_VEC:         return kt.tp4_v17_topk_vec;
        case K_TP4_V17_TOPK_4WG:         return kt.tp4_v17_topk_4wg;
        case K_EP4_V17_GU_M32:           return kt.ep4_v17_gu_m32;
        case K_EP4_V17_DN_M32:           return kt.ep4_v17_dn_m32;
        case K_EP4_V17_TOPK_VEC:         return kt.ep4_v17_topk_vec;
        case K_SWA128_PREFILL:           return kt.swa128_prefill;
        case K_XGMI_EP4_DISP_FP8:        return kt.xgmi_ep4_disp_fp8;
        case K_XGMI_EP4_COMB_BF16:       return kt.xgmi_ep4_comb_bf16;
        case K_XGMI_EP4_COMB_FP8:        return kt.xgmi_ep4_comb_fp8;
        case K_XGMI_TP4_AR_BF16:         return kt.xgmi_tp4_ar_bf16;
        case K_GLUE_EMBED_GATHER:        return kt.glue_embed_gather;
        case K_GLUE_AUX_CAPTURE:         return kt.glue_aux_capture;
        case K_GLUE_RMSNORM:             return kt.glue_rmsnorm;
        case K_GLUE_DRAFT_CTX_KV:        return kt.glue_draft_ctx_kv;
        case K_GLUE_STEP_ADVANCE:        return kt.glue_step_advance;
        case K_DRAFT_HEAD_BF16_M8:       return kt.draft_head_bf16_m8;
        case K_GLUE_ADD_RMSNORM:         return kt.glue_add_rmsnorm;
        case K_GLUE_VERIFY_ADVANCE:      return kt.glue_verify_advance;
        case K_VERIFY_ATTN_FULL_BS1_1L_FP8: return kt.verify_attn_full_bs1_1l_fp8;
        case K_MOEAR_QKV_FAST16_M16_SKIPAR:  return kt.moear_qkv_fast16_m16_skipar;
        case K_MOEAR_QKV_FAST16_M16_AR_NOID: return kt.moear_qkv_fast16_m16_ar_noid;
        case K_MOEAR_QKV_FAST16_M16_AR_IDS:  return kt.moear_qkv_fast16_m16_ar_ids;
        case K_MOEAR_QKV_SWA_M16_AR_NOID:    return kt.moear_qkv_swa_m16_ar_noid;
        case K_MOEAR_QKV_SWA_M16_AR_IDS:     return kt.moear_qkv_swa_m16_ar_ids;
        case K_XGPU_O_FAST16_W8A16_M16:      return kt.xgpu_o_fast16_w8a16_m16;
        case K_PERSISTENT_LAYER_M16:         return kt.persistent_layer_m16;
        case K_XGPU_O_FC5120_M16:            return kt.xgpu_o_fc5120_m16;
        case K_DRAFT_MLP_1L_M16_NORM:        return kt.draft_mlp_1l_m16_norm;
        case K_DRAFT_MLP_1L_M16_NONORM:      return kt.draft_mlp_1l_m16_nonorm;
        case K_VERIFY_ATTN_FULL_M16_S1:      return kt.verify_attn_full_m16_s1;
        case K_VERIFY_ATTN_DFLASH_M16_S1:    return kt.verify_attn_dflash_m16_s1;
        case K_VERIFY_ATTN_SPLIT_S2:         return kt.verify_attn_split_s2;
        case K_GLUE_CHAIN16_STAGE2_PRE:      return kt.glue_chain16_stage2_pre;
        case K_GLUE_CHAIN16_COMBINE:         return kt.glue_chain16_combine;
        case K_MOEAR_QKV_SWA_AR_NOID_FP8:     return kt.moear_qkv_swa_ar_noid_fp8;
        case K_MOEAR_QKV_SWA_AR_IDS_FP8:      return kt.moear_qkv_swa_ar_ids_fp8;
        case K_MOEAR_QKV_SWA_M16_AR_NOID_FP8: return kt.moear_qkv_swa_m16_ar_noid_fp8;
        case K_MOEAR_QKV_SWA_M16_AR_IDS_FP8:  return kt.moear_qkv_swa_m16_ar_ids_fp8;
        case K_DRAFT_HEAD_I8_1K_V2:           return kt.draft_head_i8_1k_v2;
        case K_TV_I8_VERIFY_NORES:            return kt.tv_i8_verify_nores;
        case K_GLUE_DECODE_GATE_WRITE:        return kt.glue_decode_gate_write;
        case K_VERIFY_ATTN_FULL_B4_1L:          return kt.verify_attn_full_b4_1l;
        case K_VERIFY_ATTN_FULL_B4_1L_FP8:      return kt.verify_attn_full_b4_1l_fp8;
        case K_VERIFY_ATTN_DFLASH_B4_1L:        return kt.verify_attn_dflash_b4_1l;
        case K_DRAFT_HEAD_I8_1K_V2_M16:         return kt.draft_head_i8_1k_v2_m16;
        case K_GLUE_BATCH_BUILD_VERIFY_META:    return kt.glue_batch_build_verify_meta;
        case K_GLUE_BATCH_COPY_VERIFY_KV:       return kt.glue_batch_copy_verify_kv;
        case K_GLUE_BATCH_GREEDY_VERIFY_ADVANCE:return kt.glue_batch_greedy_verify_advance;
        case K_GLUE_BATCH_BUILD_DRAFT_META:     return kt.glue_batch_build_draft_meta;
        case K_GLUE_BATCH_COPY_DRAFT_KV:        return kt.glue_batch_copy_draft_kv;
        case K_GLUE_BATCH_DRAFT_POST_ADVANCE:   return kt.glue_batch_draft_post_advance;
        case K_GLUE_BATCH_ACCUM_AFFINITY:       return kt.glue_batch_accum_affinity;
        default: return {};
    }
}

extern "C" int full4g_init(
    const char* moear_qkv_elf,
    const char* verify_attn_elf,
    const char* xgpu_o_elf,
    const char* dense_mlp_elf,
    const char* persistent_elf,
    const char* draft_mlp_elf,
    const char* draft_head_elf,
    const char* tp4_moe_elf,
    const char* ep4_moe_elf,
    const char* xgmi_elf,
    const char* self_glue_elf) {

    if (gf) return 0;
    gf = new FullMimoSwitchCtx();
    gf->plan = run_startup_hw_autoprofile(NGPU);

    hsa_init();
    if (hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(gf->amd_loader), &gf->amd_loader) == HSA_STATUS_SUCCESS &&
        gf->amd_loader.hsa_ven_amd_loader_iterate_executables != nullptr) {
        gf->amd_loader_ok = true;
    }
    if (void* h_hip = dlopen("libamdhip64.so", RTLD_NOW | RTLD_NOLOAD)) {
        gf->fn_hip_kname_ref = reinterpret_cast<const char* (*)(const hipFunction_t)>(dlsym(h_hip, "hipKernelNameRef"));
        gf->fn_hip_kname_by_ptr = reinterpret_cast<const char* (*)(const void*, hipStream_t)>(dlsym(h_hip, "hipKernelNameRefByPtr"));
    }
    HsaGpus gpus;
    hsa_iterate_agents(find_gpu_cb, &gpus);
    if ((int)gpus.devs.size() < NGPU) {
        fprintf(stderr, "FATAL: need %d GPUs, found %zu\n", NGPU, gpus.devs.size());
        return -1;
    }

    auto make_q = [](hsa_agent_t dev, hsa_queue_t** qout, hsa_signal_t* sigout, hsa_amd_queue_priority_t prio) {
        hsa_queue_create(dev, 8192, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, UINT32_MAX, UINT32_MAX, qout);
        hsa_amd_queue_set_priority(*qout, prio);
        hsa_signal_create(0, 0, nullptr, sigout);
    };

    for (int g = 0; g < NGPU; ++g) {
        (void)hipSetDevice(g);
        gf->gpu[g] = gpus.devs[g];
        make_q(gf->gpu[g], &gf->q_exp[g], &gf->sig_exp[g], HSA_AMD_QUEUE_PRIORITY_HIGH);
        make_q(gf->gpu[g], &gf->q_exp_spatial[g], &gf->sig_exp_spatial[g], HSA_AMD_QUEUE_PRIORITY_HIGH);
        make_q(gf->gpu[g], &gf->q_exp_spatial_wide[g], &gf->sig_exp_spatial_wide[g], HSA_AMD_QUEUE_PRIORITY_HIGH);
        (void)hipMalloc(&gf->d_decode_active[g], 64);
        (void)hipMemset(gf->d_decode_active[g], 0, 64);
        (void)hipMalloc(&gf->d_gate_stats[g], 64);
        (void)hipMemset(gf->d_gate_stats[g], 0, 64);
        if (gf->plan.spatial_cu_mask_valid && gf->plan.spatial_cu_mask_words > 0) {
            // Apply GPU g's OWN per-rank non-peer AID mask (zero cross-rank xGMI PHY collision!)
            hsa_status_t st_e = hsa_amd_queue_cu_set_mask(
                gf->q_exp_spatial[g],
                static_cast<uint32_t>(gf->plan.spatial_cu_mask_words * 32),
                gf->plan.spatial_decode_mask_per_gpu[g]);
            if (g == 0) gf->spatial_q_valid = (st_e == HSA_STATUS_SUCCESS);
            else gf->spatial_q_valid = gf->spatial_q_valid && (st_e == HSA_STATUS_SUCCESS);
        }
        if (gf->plan.spatial_wide_valid && gf->plan.spatial_cu_mask_words > 0) {
            hsa_status_t st_w = hsa_amd_queue_cu_set_mask(
                gf->q_exp_spatial_wide[g],
                static_cast<uint32_t>(gf->plan.spatial_cu_mask_words * 32),
                gf->plan.spatial_wide_decode_mask_per_gpu[g]);
            if (g == 0) gf->spatial_wide_q_valid = (st_w == HSA_STATUS_SUCCESS);
            else gf->spatial_wide_q_valid = gf->spatial_wide_q_valid && (st_w == HSA_STATUS_SUCCESS);
        }
        hsa_executable_t e_mq   = load_elf(gf->gpu[g], moear_qkv_elf);
        hsa_executable_t e_va   = load_elf(gf->gpu[g], verify_attn_elf);
        hsa_executable_t e_xo   = load_elf(gf->gpu[g], xgpu_o_elf);
        hsa_executable_t e_dm   = load_elf(gf->gpu[g], dense_mlp_elf);
        hsa_executable_t e_pl   = load_elf(gf->gpu[g], persistent_elf);
        hsa_executable_t e_dfm  = load_elf(gf->gpu[g], draft_mlp_elf);
        hsa_executable_t e_dh   = load_elf(gf->gpu[g], draft_head_elf);
        hsa_executable_t e_tp4  = load_elf(gf->gpu[g], tp4_moe_elf);
        hsa_executable_t e_ep4  = load_elf(gf->gpu[g], ep4_moe_elf);
        hsa_executable_t e_xg   = load_elf(gf->gpu[g], xgmi_elf);
        hsa_executable_t e_glue = load_elf(gf->gpu[g], self_glue_elf);

        auto& kt = gf->kt[g];
        auto lk = [&](hsa_executable_t e, const char* s) { return load_kd(e, gf->gpu[g], s); };

        // These mangled template arguments depend on the per-rank shard geometry.
        if constexpr (NGPU == 4) {
            kt.xgpu_o_fast16_w8a16     = lk(e_xo, "_ZN11mimo_xgpu_o31mimo_xgpu_o_fast16_w8a16_kernelILi2048ELi2048ELb1ELb1EEEvNS_6ParamsE.kd");
            kt.xgpu_o_fast16_w8a16_m16 = lk(e_xo, "_ZN11mimo_xgpu_o31mimo_xgpu_o_fast16_w8a16_kernelILi2048ELi2048ELb1ELb0EEEvNS_6ParamsE.kd");
            kt.xgpu_o_fc5120           = lk(e_xo, "_ZN11mimo_xgpu_o25mimo_xgpu_o_fast16_kernelILi5120ELi20480ELb0ELi16EEEvNS_6ParamsE.kd");
            kt.xgpu_o_fc5120_m16       = lk(e_xo, "_ZN11mimo_xgpu_o25mimo_xgpu_o_fast16_kernelILi5120ELi20480ELb0ELi32EEEvNS_6ParamsE.kd");
            kt.verify_attn_hi_s1       = lk(e_va, "_ZN16mimo_verify_attn40mimo_verify_attn_flat_32x32_1xhbm_stage1ILi8ELb1ELb1ELi0ELi16ELi192EEEvNS_6ParamsE.kd");
            kt.moear_qkv_hi_sb_m64     = lk(e_mq, "_ZN14mimo_moear_qkv32mimo_moear_qkv_hi_stage_b_kernelILi64ELi2EEEvNS_6ParamsE.kd");
        } else {
            kt.xgpu_o_fast16_w8a16     = lk(e_xo, "_ZN11mimo_xgpu_o31mimo_xgpu_o_fast16_w8a16_kernelILi1024ELi1024ELb1ELb1EEEvNS_6ParamsE.kd");
            kt.xgpu_o_fast16_w8a16_m16 = lk(e_xo, "_ZN11mimo_xgpu_o31mimo_xgpu_o_fast16_w8a16_kernelILi1024ELi1024ELb1ELb0EEEvNS_6ParamsE.kd");
            kt.xgpu_o_fc5120           = lk(e_xo, "_ZN11mimo_xgpu_o25mimo_xgpu_o_fast16_kernelILi2560ELi20480ELb0ELi16EEEvNS_6ParamsE.kd");
            kt.xgpu_o_fc5120_m16       = lk(e_xo, "_ZN11mimo_xgpu_o25mimo_xgpu_o_fast16_kernelILi2560ELi20480ELb0ELi32EEEvNS_6ParamsE.kd");
            kt.verify_attn_hi_s1       = lk(e_va, "_ZN16mimo_verify_attn40mimo_verify_attn_flat_32x32_1xhbm_stage1ILi8ELb1ELb1ELi0ELi8ELi192EEEvNS_6ParamsE.kd");
            kt.moear_qkv_hi_sb_m64     = lk(e_mq, "_ZN14mimo_moear_qkv32mimo_moear_qkv_hi_stage_b_kernelILi64ELi1EEEvNS_6ParamsE.kd");
        }

        // Target Express (bs=1 M=8)
        kt.moear_qkv_fast16_skipar  = lk(e_mq, "_ZN14mimo_moear_qkv28mimo_moear_qkv_fast16_kernelILb1ELb0ELb1EEEvNS_6ParamsE.kd");
        kt.moear_qkv_fast16_ar_noid = lk(e_mq, "_ZN14mimo_moear_qkv28mimo_moear_qkv_fast16_kernelILb0ELb0ELb1EEEvNS_6ParamsE.kd");
        kt.moear_qkv_fast16_ar_ids  = lk(e_mq, "_ZN14mimo_moear_qkv28mimo_moear_qkv_fast16_kernelILb0ELb1ELb1EEEvNS_6ParamsE.kd");
        kt.moear_qkv_swa_ar_noid     = lk(e_mq, "_ZN14mimo_moear_qkv25mimo_moear_qkv_swa_kernelILb0ELb0ELb1ELb1ELb0EEEvNS_6ParamsE.kd");
        kt.moear_qkv_swa_ar_ids      = lk(e_mq, "_ZN14mimo_moear_qkv25mimo_moear_qkv_swa_kernelILb0ELb1ELb1ELb1ELb0EEEvNS_6ParamsE.kd");
        kt.moear_qkv_swa_ar_noid_fp8 = lk(e_mq, "_ZN14mimo_moear_qkv25mimo_moear_qkv_swa_kernelILb0ELb0ELb1ELb1ELb1EEEvNS_6ParamsE.kd");
        kt.moear_qkv_swa_ar_ids_fp8  = lk(e_mq, "_ZN14mimo_moear_qkv25mimo_moear_qkv_swa_kernelILb0ELb1ELb1ELb1ELb1EEEvNS_6ParamsE.kd");
        kt.verify_attn_full_bs1_1l  = lk(e_va, "_ZN16mimo_verify_attn40mimo_verify_attn_gqa_q8_32x32_bs1_stage1ILi192ELi4ELi8ELb1ELb1ELi0ELb1EEEvNS_6ParamsE.kd");
        kt.verify_attn_full_bs1_1l_fp8 = lk(e_va, "_ZN16mimo_verify_attn40mimo_verify_attn_gqa_q8_32x32_bs1_stage1ILi192ELi4ELi8ELb1ELb1ELi1ELb1EEEvNS_6ParamsE.kd");
        kt.dense_gu_silu            = lk(e_dm, "_ZN14mimo_dense_mlp30mimo_dense_gate_up_silu_kernelENS_6ParamsE.kd");
        kt.dense_down               = lk(e_dm, "_ZN14mimo_dense_mlp22mimo_dense_down_kernelENS_6ParamsE.kd");
        kt.persistent_layer_m8      = lk(e_pl, "_ZN21mimo_persistent_layer31mimo_persistent_layer_m8_kernelILb1EEEvNS_6ParamsEi.kd");
        kt.tv_i8_verify             = lk(e_dh, "_ZN10mimo_tv_i830mimo_targeted_verify_i8_kernelILb1EEEvNS_6ParamsE.kd");
        kt.tv_i8_verify_nores       = lk(e_dh, "_ZN10mimo_tv_i830mimo_targeted_verify_i8_kernelILb0EEEvNS_6ParamsE.kd");
        // DFlash Draft (5-layer)
        kt.dflash_pre_setup         = lk(e_xo, "_ZN11mimo_xgpu_o29dflash_pre_draft_setup_kernelENS_20DflashPreDraftParamsE.kd");
        kt.dflash_post_setup        = lk(e_xo, "_ZN11mimo_xgpu_o30dflash_post_draft_setup_kernelENS_21DflashPostDraftParamsE.kd");
        kt.draft_linear_k4096       = lk(e_xo, "_ZN11mimo_xgpu_o35mimo_draft_linear_k4096_bf16_kernelEPKtS1_Ptii.kd");
        kt.draft_qkv_rope_kv        = lk(e_xo, "_ZN11mimo_xgpu_o37mimo_draft_qkv_qk_norm_rope_kv_kernelEPKtS1_S1_S1_PKvS3_S3_PtS4_S4_PfPjiiiiflllllliii.kd");
        kt.verify_attn_dflash_1l    = lk(e_va, "_ZN16mimo_verify_attn40mimo_verify_attn_dflash_2w_tpar32_stage1ILb1ELb1EEEvNS_6ParamsE.kd");
        kt.draft_mlp_1l_norm        = lk(e_dfm,"_ZN18mimo_draft_mlp_fp835mimo_draft_mlp_1launch_w8a16_kernelILi8ELb1EEEvNS_6ParamsE.kd");
        kt.draft_mlp_1l_nonorm      = lk(e_dfm,"_ZN18mimo_draft_mlp_fp835mimo_draft_mlp_1launch_w8a16_kernelILi8ELb0EEEvNS_6ParamsE.kd");
        kt.draft_head_i8_1k         = lk(e_dh, "_ZN15mimo_draft_head33mimo_draft_head_i8_1k_inwg_kernelILb0EEEvNS_6ParamsE.kd");
        kt.draft_head_i8_1k_v2      = lk(e_dh, "_ZN15mimo_draft_head33mimo_draft_head_i8_1k_inwg_kernelILb1EEEvNS_6ParamsE.kd");
        // High-Batch (bs=64 M=512) & 16K Prefill
        kt.moear_qkv_hi_sa_skipar   = lk(e_mq, "_ZN14mimo_moear_qkv32mimo_moear_qkv_hi_stage_a_kernelILb1ELb0EEEvNS_6ParamsE.kd");
        kt.moear_qkv_hi_sa_ar       = lk(e_mq, "_ZN14mimo_moear_qkv32mimo_moear_qkv_hi_stage_a_kernelILb0ELb1EEEvNS_6ParamsE.kd");
        kt.moear_qkv_hi_sb_m32      = lk(e_mq, "_ZN14mimo_moear_qkv32mimo_moear_qkv_hi_stage_b_kernelILi32ELi1EEEvNS_6ParamsE.kd");
        kt.verify_attn_hi_s2        = lk(e_va, "_ZN16mimo_verify_attn31mimo_verify_attn_flat_q8_stage2ILi5ELi128ELi1ELb1EEEvNS_6ParamsE.kd");
        kt.verify_attn_swa_hi       = lk(e_va, "_ZN16mimo_verify_attn29mimo_verify_attn_swa_1pass_dvILi2ELi8ELi64ELi9EEEvNS_6ParamsE.kd");
        kt.xgpu_o_quant_x           = lk(e_xo, "_ZN11mimo_xgpu_o26mimo_xgpu_o_quant_x_kernelENS_6ParamsE.kd");
        kt.xgpu_o_w8a8_gemm_tp4     = lk(e_xo, "_ZN11mimo_xgpu_o28mimo_xgpu_o_w8a8_gemm_kernelILi64ELi4ELb1EEEvNS_6ParamsE.kd");
        kt.xgpu_o_w8a8_gemm_dp4     = lk(e_xo, "_ZN11mimo_xgpu_o28mimo_xgpu_o_w8a8_gemm_kernelILi32ELi4ELb0EEEvNS_6ParamsE.kd");
        kt.xgpu_o_hi_red_tp4        = lk(e_xo, "_ZN11mimo_xgpu_o28mimo_xgpu_o_hi_reduce_kernelILi64ELb1EEEvNS_6ParamsE.kd");
        kt.xgpu_o_hi_red_dp4        = lk(e_xo, "_ZN11mimo_xgpu_o28mimo_xgpu_o_hi_reduce_kernelILi32ELb0EEEvNS_6ParamsE.kd");
        kt.tp4_v17_quant_x          = lk(e_tp4,"_ZN8mimo_moe21v17_quant_x_eo_kernelEPKtPjPfi.kd");
        kt.tp4_v17_sort_1wg         = lk(e_tp4,"_ZN8mimo_moe19v17_sort_1wg_kernelILi32EEEvPKiPiS3_S3_S3_S3_i.kd");
        kt.tp4_v17_sort_hist        = lk(e_tp4,"_ZN8mimo_moe20v17_sort_hist_kernelEPKiPii.kd");
        kt.tp4_v17_sort_scan        = lk(e_tp4,"_ZN8mimo_moe26v17_sort_scan_tiles_kernelILi64EEEvPiS1_S1_S1_S1_S1_.kd");
        kt.tp4_v17_sort_scatter     = lk(e_tp4,"_ZN8mimo_moe23v17_sort_scatter_kernelEPKiPiS2_i.kd");
        kt.tp4_v17_gu_m32           = lk(e_tp4,"_ZN8mimo_moe17v17_gu_m32_kernelENS_9V17ParamsE.kd");
        kt.tp4_v17_dn_m32           = lk(e_tp4,"_ZN8mimo_moe17v17_dn_m32_kernelILb1EEEvNS_9V17ParamsE.kd");
        kt.tp4_v17_gu_m64           = lk(e_tp4,"_ZN8mimo_moe17v17_gu_m64_kernelENS_9V17ParamsE.kd");
        kt.tp4_v17_dn_m64           = lk(e_tp4,"_ZN8mimo_moe17v17_dn_m64_kernelILb1ELi0EEEvNS_9V17ParamsE.kd");
        kt.tp4_v17_topk_vec         = lk(e_tp4,"_ZN8mimo_moe26v17_topk_reduce_vec_kernelEPKtPKiPti.kd");
        kt.tp4_v17_topk_4wg         = lk(e_tp4,"_ZN8mimo_moe26v17_topk_reduce_4wg_kernelEPKtPKiPti.kd");
        kt.ep4_v17_gu_m32           = lk(e_ep4,"_ZN8mimo_moe17v17_gu_m32_kernelENS_9V17ParamsE.kd");
        kt.ep4_v17_dn_m32           = lk(e_ep4,"_ZN8mimo_moe17v17_dn_m32_kernelILb1EEEvNS_9V17ParamsE.kd");
        kt.ep4_v17_topk_vec         = lk(e_ep4,"_ZN8mimo_moe26v17_topk_reduce_vec_kernelEPKtPKiPti.kd");
        kt.swa128_prefill           = lk(e_va, "_ZN16mimo_verify_attn26mimo_swa128_prefill_kernelILi4ELb1EEEvNS_16SwaPrefillParamsE.kd");
        kt.xgmi_ep4_disp_fp8        = lk(e_xg, "ep4_dispatch_fp8_xcc_kernel.kd");
        kt.xgmi_ep4_comb_bf16       = lk(e_xg, "ep4_combine_bf16_xcc_kernel.kd");
        kt.xgmi_ep4_comb_fp8        = lk(e_xg, "ep4_combine_fp8_xcc_kernel.kd");
        kt.xgmi_tp4_ar_bf16         = lk(e_xg, "tp4_ar_bf16_xcc_kernel.kd");

        // Our GPU glue kernels
        kt.glue_embed_gather        = lk(e_glue, "fluid_embed_gather_kernel.kd");
        kt.glue_aux_capture         = lk(e_glue, "fluid_aux_capture_kernel.kd");
        kt.glue_rmsnorm             = lk(e_glue, "fluid_rmsnorm_kernel.kd");
        kt.glue_draft_ctx_kv        = lk(e_glue, "fluid_draft_ctx_kv_scatter_kernel.kd");
        kt.glue_step_advance        = lk(e_glue, "fluid_step_advance_kernel.kd");
        kt.draft_head_bf16_m8       = lk(e_dh,   "_ZN15mimo_draft_head22mimo_draft_head_kernelILi1EEEvNS_6ParamsE.kd");
        kt.glue_add_rmsnorm         = lk(e_glue, "fluid_add_rmsnorm_kernel.kd");
        kt.glue_verify_advance      = lk(e_glue, "fluid_verify_advance_kernel.kd");

        // Solo M=16 super-speculation kernels (direct16 & chained16)
        kt.moear_qkv_fast16_m16_skipar  = lk(e_mq, "_ZN14mimo_moear_qkv28mimo_moear_qkv_fast16_kernelILb1ELb0ELb0EEEvNS_6ParamsE.kd");
        kt.moear_qkv_fast16_m16_ar_noid = lk(e_mq, "_ZN14mimo_moear_qkv28mimo_moear_qkv_fast16_kernelILb0ELb0ELb0EEEvNS_6ParamsE.kd");
        kt.moear_qkv_fast16_m16_ar_ids  = lk(e_mq, "_ZN14mimo_moear_qkv28mimo_moear_qkv_fast16_kernelILb0ELb1ELb0EEEvNS_6ParamsE.kd");
        kt.moear_qkv_swa_m16_ar_noid     = lk(e_mq, "_ZN14mimo_moear_qkv25mimo_moear_qkv_swa_kernelILb0ELb0ELb0ELb1ELb0EEEvNS_6ParamsE.kd");
        kt.moear_qkv_swa_m16_ar_ids      = lk(e_mq, "_ZN14mimo_moear_qkv25mimo_moear_qkv_swa_kernelILb0ELb1ELb0ELb1ELb0EEEvNS_6ParamsE.kd");
        kt.moear_qkv_swa_m16_ar_noid_fp8 = lk(e_mq, "_ZN14mimo_moear_qkv25mimo_moear_qkv_swa_kernelILb0ELb0ELb0ELb1ELb1EEEvNS_6ParamsE.kd");
        kt.moear_qkv_swa_m16_ar_ids_fp8  = lk(e_mq, "_ZN14mimo_moear_qkv25mimo_moear_qkv_swa_kernelILb0ELb1ELb0ELb1ELb1EEEvNS_6ParamsE.kd");
        kt.persistent_layer_m16         = lk(e_pl, "_ZN21mimo_persistent_layer32mimo_persistent_layer_m16_kernelILb1EEEvNS_6ParamsEi.kd");
        kt.draft_mlp_1l_m16_norm        = lk(e_dfm,"_ZN18mimo_draft_mlp_fp835mimo_draft_mlp_1launch_w8a16_kernelILi16ELb1EEEvNS_6ParamsE.kd");
        kt.draft_mlp_1l_m16_nonorm      = lk(e_dfm,"_ZN18mimo_draft_mlp_fp835mimo_draft_mlp_1launch_w8a16_kernelILi16ELb0EEEvNS_6ParamsE.kd");
        kt.verify_attn_full_m16_s1      = lk(e_va, "_ZN16mimo_verify_attn29mimo_verify_attn_split_stage1ILi1ELi16ELi192ELi4ELb1EEEvNS_6ParamsE.kd");
        kt.verify_attn_dflash_m16_s1    = lk(e_va, "_ZN16mimo_verify_attn29mimo_verify_attn_split_stage1ILi1ELi16ELi128ELi4ELb0EEEvNS_6ParamsE.kd");
        kt.verify_attn_split_s2         = lk(e_va, "_ZN16mimo_verify_attn29mimo_verify_attn_split_stage2ENS_6ParamsE.kd");
        kt.glue_chain16_stage2_pre      = lk(e_glue, "fluid_chain16_stage2_pre_kernel.kd");
        kt.glue_chain16_combine         = lk(e_glue, "fluid_chain16_combine_kernel.kd");
        kt.glue_decode_gate_write       = lk(e_glue, "fluid_decode_gate_write_kernel.kd");
        // Interactive batched AQL (B=2..4, M<=16) kernels
        kt.verify_attn_full_b4_1l     = lk(e_va, "_ZN16mimo_verify_attn36mimo_verify_attn_gqa_q8_32x32_stage1ILi192ELi4ELi8ELb1ELb1ELi0ELb1EEEvNS_6ParamsE.kd");
        kt.verify_attn_full_b4_1l_fp8 = lk(e_va, "_ZN16mimo_verify_attn36mimo_verify_attn_gqa_q8_32x32_stage1ILi192ELi4ELi8ELb1ELb1ELi1ELb1EEEvNS_6ParamsE.kd");
        kt.verify_attn_dflash_b4_1l   = lk(e_va, "_ZN16mimo_verify_attn45mimo_verify_attn_dflash_4w_tpar64_2buf_stage1ILb1ELb1EEEvNS_6ParamsE.kd");
        kt.draft_head_i8_1k_v2_m16    = lk(e_dh, "_ZN15mimo_draft_head31mimo_draft_head_i8_1k_v2_kernelILi1ELb0EEEvNS_6ParamsE.kd");
        kt.glue_batch_build_verify_meta     = lk(e_glue, "fluid_batch_build_verify_meta_kernel.kd");
        kt.glue_batch_copy_verify_kv        = lk(e_glue, "fluid_batch_copy_verify_kv_kernel.kd");
        kt.glue_batch_greedy_verify_advance = lk(e_glue, "fluid_batch_greedy_verify_advance_kernel.kd");
        kt.glue_batch_build_draft_meta      = lk(e_glue, "fluid_batch_build_draft_meta_kernel.kd");
        kt.glue_batch_copy_draft_kv         = lk(e_glue, "fluid_batch_copy_draft_kv_kernel.kd");
        kt.glue_batch_draft_post_advance    = lk(e_glue, "fluid_batch_draft_post_advance_kernel.kd");
        kt.glue_batch_accum_affinity        = lk(e_glue, "fluid_batch_accum_affinity_kernel.kd");

        // Allocate HBM3e kernarg pool for solo Express AQL.
        (void)hipMalloc(&gf->d_ka_pool[g], 4096 * sizeof(KernArgSlot));
        (void)hipMemset(gf->d_ka_pool[g], 0, 4096 * sizeof(KernArgSlot));
        // Allocate two IPC ring slots per rank for expert dispatch and combine.
        auto& b = gf->ep4_ipc[g];
        (void)hipMalloc(&b.disp_fp8,   2ULL * NGPU * MAX_LOCAL_M * H_DIM);
        (void)hipMalloc(&b.disp_scale, 2ULL * NGPU * MAX_LOCAL_M * 32 * sizeof(float));
        (void)hipMalloc(&b.disp_ids,   2ULL * NGPU * MAX_LOCAL_M * 8 * sizeof(int32_t));
        (void)hipMalloc(&b.disp_tw,    2ULL * NGPU * MAX_LOCAL_M * 8 * sizeof(float));
        (void)hipMalloc(&b.disp_flags, 2ULL * NGPU * 16 * sizeof(uint32_t));
        (void)hipMalloc(&b.comb_bf16,  2ULL * NGPU * MAX_LOCAL_M * H_DIM * sizeof(uint16_t));
        (void)hipMalloc(&b.comb_fp8,   2ULL * NGPU * MAX_LOCAL_M * H_DIM);
        (void)hipMalloc(&b.comb_scale, 2ULL * NGPU * MAX_LOCAL_M * 32 * sizeof(float));
        (void)hipMalloc(&b.comb_flags, 2ULL * NGPU * 16 * sizeof(uint32_t));
        (void)hipMalloc(&b.local_bar,  256 * sizeof(uint32_t));
        (void)hipMemset(b.disp_flags, 0, 2ULL * NGPU * 16 * sizeof(uint32_t));
        (void)hipMemset(b.comb_flags, 0, 2ULL * NGPU * 16 * sizeof(uint32_t));
        (void)hipMemset(b.local_bar,  0, 256 * sizeof(uint32_t));

        gf->ka_used[g] = 0;
        (void)hipStreamSynchronize(nullptr);
    }
    return 0;
}

extern "C" double full4g_profile_ms() { return gf ? gf->plan.profile_ms : 0.0; }

extern "C" void full4g_get_ep4_ipc(int gpu_id, Ep4IpcBuf* out_ipc) {
    if (gf && gpu_id >= 0 && gpu_id < NGPU) *out_ipc = gf->ep4_ipc[gpu_id];
}

extern "C" void full4g_get_xcc_peer_map(int gpu_id, int* out_map8) {
    if (gf && gpu_id >= 0 && gpu_id < NGPU) {
        for (int x = 0; x < 8; ++x) out_map8[x] = gf->plan.xcc_peer_map[gpu_id][x];
    }
}

struct SpatialPlanAbi {
    int valid;
    int total_cus;
    int decode_cus;
    int bulk_cus;
    int mask_words;
    uint32_t decode_mask[16];
    uint32_t bulk_mask[16];
    uint32_t decode_mask_per_gpu[8][16];
    uint32_t bulk_mask_per_gpu[8][16];
    double decode_overhead;
    double overlap_ratio;
    int wide_valid;
    int wide_decode_cus;
    int wide_bulk_cus;
    uint32_t wide_decode_mask_per_gpu[8][16];
    uint32_t wide_bulk_mask_per_gpu[8][16];
    double wide_decode_overhead;
    double wide_overlap_ratio;
    double compute_dec_ovh;
    double hbm_dec_ovh;
    double hbm_nt_dec_ovh;
    double xgmi_dec_ovh;
    int nt_bypass_helps_mall;
    int gate_hbm_phase_during_decode;
    int gate_xgmi_phase_during_decode;
};

extern "C" void full4g_get_spatial_plan(SpatialPlanAbi* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!gf) return;
    out->valid = (gf->plan.spatial_cu_mask_valid && gf->spatial_q_valid) ? 1 : 0;
    out->total_cus = gf->plan.n_cus;
    out->decode_cus = gf->plan.spatial_decode_cus;
    out->bulk_cus = gf->plan.spatial_bulk_cus;
    out->mask_words = gf->plan.spatial_cu_mask_words;
    for (int w = 0; w < 16; ++w) {
        out->decode_mask[w] = gf->plan.spatial_decode_mask[w];
        out->bulk_mask[w] = gf->plan.spatial_bulk_mask[w];
    }
    for (int g = 0; g < 8; ++g) {
        for (int w = 0; w < 16; ++w) {
            out->decode_mask_per_gpu[g][w] = gf->plan.spatial_decode_mask_per_gpu[g][w];
            out->bulk_mask_per_gpu[g][w] = gf->plan.spatial_bulk_mask_per_gpu[g][w];
            out->wide_decode_mask_per_gpu[g][w] = gf->plan.spatial_wide_decode_mask_per_gpu[g][w];
            out->wide_bulk_mask_per_gpu[g][w] = gf->plan.spatial_wide_bulk_mask_per_gpu[g][w];
        }
    }
    out->decode_overhead = gf->plan.spatial_decode_overhead;
    out->overlap_ratio = gf->plan.spatial_overlap_ratio;
    out->wide_valid = (gf->plan.spatial_wide_valid && gf->spatial_wide_q_valid) ? 1 : 0;
    out->wide_decode_cus = gf->plan.spatial_wide_decode_cus;
    out->wide_bulk_cus = gf->plan.spatial_wide_bulk_cus;
    out->wide_decode_overhead = gf->plan.spatial_wide_decode_overhead;
    out->wide_overlap_ratio = gf->plan.spatial_wide_overlap_ratio;
    out->compute_dec_ovh = gf->plan.spatial_compute_dec_ovh;
    out->hbm_dec_ovh = gf->plan.spatial_hbm_dec_ovh;
    out->hbm_nt_dec_ovh = gf->plan.spatial_hbm_nt_dec_ovh;
    out->xgmi_dec_ovh = gf->plan.spatial_xgmi_dec_ovh;
    out->nt_bypass_helps_mall = gf->plan.nt_bypass_helps_mall ? 1 : 0;
    out->gate_hbm_phase_during_decode = gf->plan.gate_hbm_phase_during_decode ? 1 : 0;
    out->gate_xgmi_phase_during_decode = gf->plan.gate_xgmi_phase_during_decode ? 1 : 0;
}

extern "C" void full4g_get_decode_gate_ptrs(uint32_t** out_flags, uint64_t** out_stats) {
    if (!gf) return;
    for (int g = 0; g < NGPU; ++g) {
        if (out_flags) out_flags[g] = gf->d_decode_active[g];
        if (out_stats) out_stats[g] = gf->d_gate_stats[g];
    }
}

extern "C" void full4g_reset_programs() {
    if (!gf) return;
    for (int g = 0; g < NGPU; ++g) {
        gf->h_exp_ops[g].clear();
        gf->h_sp_exp_ops[g].clear();
        gf->h_sp_exp_wide_ops[g].clear();
        gf->ka_used[g] = 0;
    }
}

// Add one AQL op to Express (is_blk==0) or Bulk (is_blk==1) program on GPU `g`.
// Automatically copies kernargs into HBM3e `d_ka_pool[g]` + writes cov5 hidden args at `cov5_off` if > 0!
extern "C" int full4g_add_op(
    int g, int is_blk, int kid,
    const void* karg_data, int karg_bytes, int cov5_off,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
    int barrier, int acq_scope, int rel_scope) {

    if (!gf || g < 0 || g >= NGPU || karg_bytes > 960 || gf->ka_used[g] >= 4096) return -1;
    KernelDesc kd = get_kd_by_id(gf->kt[g], kid);
    if (kd.obj == 0) {
        fprintf(stderr, "FATAL: kernel id %d not loaded on GPU %d\n", kid, g);
        return -2;
    }
    int slot = gf->ka_used[g]++;
    KernArgSlot host_slot{};
    if (karg_data && karg_bytes > 0) memcpy(host_slot.bytes, karg_data, karg_bytes);
    uint16_t dims = (gz > 1) ? 3u : ((gy > 1) ? 2u : 1u);
    if (cov5_off > 0 && static_cast<size_t>(cov5_off) + sizeof(Cov5HiddenArgs) <= sizeof(KernArgSlot)) {
        Cov5HiddenArgs h{};
        h.block_count_x = gx; h.block_count_y = gy; h.block_count_z = gz;
        h.group_size_x = wg_x; h.group_size_y = 1u; h.group_size_z = 1u;
        h.grid_dims = dims;
        memcpy(host_slot.bytes + cov5_off, &h, sizeof(Cov5HiddenArgs));
    }
    (void)hipSetDevice(g);
    (void)hipMemcpy(gf->d_ka_pool[g] + slot, &host_slot, sizeof(KernArgSlot), hipMemcpyHostToDevice);

    AqlOpDesc op{};
    op.kobj = kd.obj;
    op.karg = reinterpret_cast<uint64_t>(gf->d_ka_pool[g] + slot);
    op.gx = gx; op.gy = gy; op.gz = gz;
    op.wg_x = wg_x; op.wg_y = 1u; op.wg_z = 1u; op.dims = dims;
    op.prv = kd.prv; op.grp = kd.grp;
    op.barrier = uint16_t(barrier ? 1 : 0);
    op.acq_scope = uint16_t(acq_scope);
    op.rel_scope = uint16_t(rel_scope);
    if (is_blk == 2) gf->h_sp_exp_ops[g].push_back(op);
    else if (is_blk == 3) gf->h_sp_exp_wide_ops[g].push_back(op);
    else gf->h_exp_ops[g].push_back(op);
    return 0;
}

extern "C" int full4g_finalize_programs() {
    return gf ? 0 : -1;
}

static void host_emit_aql_program(
    hsa_queue_t* q, hsa_signal_t comp_sig, const AqlOpDesc* ops, size_t n_ops, int n_steps) {
    if (!ops || n_ops == 0 || n_steps <= 0) return;
    const uint64_t total_pkts = uint64_t(n_ops) * uint64_t(n_steps);
    const uint64_t mask = uint64_t(q->size) - 1ULL;
    hsa_kernel_dispatch_packet_t* ring = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(q->base_address);
    hsa_signal_store_screlease(comp_sig, 1);
    const uint64_t base = hsa_queue_add_write_index_relaxed(q, total_pkts);
    // Wait if the ring would wrap over unread packets
    while (base + total_pkts - hsa_queue_load_read_index_scacquire(q) >= q->size) {
        __builtin_ia32_pause();
    }
    uint64_t idx = base;
    for (int s = 0; s < n_steps; ++s) {
        for (size_t i = 0; i < n_ops; ++i) {
            const AqlOpDesc& op = ops[i];
            const bool is_last = (s == n_steps - 1) && (i + 1 == n_ops);
            hsa_kernel_dispatch_packet_t* pkt = &ring[idx & mask];
            pkt->setup = uint16_t(op.dims) << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
            pkt->workgroup_size_x = op.wg_x;
            pkt->workgroup_size_y = op.wg_y;
            pkt->workgroup_size_z = op.wg_z;
            pkt->reserved0 = 0;
            pkt->grid_size_x = op.gx * uint32_t(op.wg_x);
            pkt->grid_size_y = op.gy * uint32_t(op.wg_y);
            pkt->grid_size_z = op.gz * uint32_t(op.wg_z);
            pkt->private_segment_size = op.prv;
            pkt->group_segment_size = op.grp;
            pkt->kernel_object = op.kobj;
            pkt->kernarg_address = reinterpret_cast<void*>(op.karg);
            pkt->reserved2 = 0;
            pkt->completion_signal = is_last ? comp_sig : hsa_signal_t{0};
            uint16_t rel = is_last ? uint16_t(HSA_FENCE_SCOPE_SYSTEM) : op.rel_scope;
            uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
                         | ((op.barrier ? 1u : 0u) << HSA_PACKET_HEADER_BARRIER)
                         | (op.acq_scope << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
                         | (rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
            __atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);
            ++idx;
        }
    }
    hsa_signal_store_screlease(q->doorbell_signal, int64_t(base + total_pkts - 1ULL));
}

static void host_emit_aql_program(
    hsa_queue_t* q, hsa_signal_t comp_sig, const std::vector<AqlOpDesc>& ops, int n_steps) {
    host_emit_aql_program(q, comp_sig, ops.data(), ops.size(), n_steps);
}

extern "C" int full4g_run_express_burst_ex(int n_steps, int use_spatial, double* out_elapsed_ms) {
    if (!gf || n_steps <= 0) return -1;
    const bool sp_wide = (use_spatial == 2 && gf->spatial_wide_q_valid);
    const bool sp_pri  = ((use_spatial == 1 || (use_spatial == 2 && !sp_wide)) && gf->spatial_q_valid);
    hsa_queue_t** qs = sp_wide ? gf->q_exp_spatial_wide : (sp_pri ? gf->q_exp_spatial : gf->q_exp);
    hsa_signal_t* sigs = sp_wide ? gf->sig_exp_spatial_wide : (sp_pri ? gf->sig_exp_spatial : gf->sig_exp);
    static const bool prof = (std::getenv("LAMINAR_PROFILE_AQL") != nullptr);
    if (__builtin_expect(prof && n_steps == 1, 0)) {
        const auto& ops0 = (sp_wide && !gf->h_sp_exp_wide_ops[0].empty()) ? gf->h_sp_exp_wide_ops[0] :
                           (sp_pri && !gf->h_sp_exp_ops[0].empty())       ? gf->h_sp_exp_ops[0] :
                                                                            gf->h_exp_ops[0];
        const size_t n_ops = ops0.size();
        std::vector<std::pair<double, int>> times;
        times.reserve(n_ops);
        for (size_t i = 0; i < n_ops; ++i) {
            auto ts0 = std::chrono::steady_clock::now();
            for (int g = 0; g < NGPU; ++g) {
                const auto& gops = (sp_wide && !gf->h_sp_exp_wide_ops[g].empty()) ? gf->h_sp_exp_wide_ops[g] :
                                   (sp_pri && !gf->h_sp_exp_ops[g].empty())       ? gf->h_sp_exp_ops[g] :
                                                                                    gf->h_exp_ops[g];
                host_emit_aql_program(qs[g], sigs[g], &gops[i], 1, 1);
            }
            for (int g = 0; g < NGPU; ++g) {
                hsa_signal_wait_scacquire(sigs[g], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            times.push_back({ms, static_cast<int>(i)});
        }
        if (std::getenv("LAMINAR_PROFILE_AQL_ALL") != nullptr) {
            for (size_t i = 0; i < n_ops; ++i) {
                std::fprintf(stderr, "  op[%3zu]=%.3fms (gx=%u wg=%u)\n", i, times[i].first, ops0[i].gx, ops0[i].wg_x);
            }
        }
        std::sort(times.begin(), times.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double sum = 0.0;
        for (const auto& [m, _] : times) sum += m;
        std::fprintf(stderr, "[AQL PROF] n_ops=%zu sum=%.2fms top-10:", n_ops, sum);
        for (int k = 0; k < 10 && k < static_cast<int>(times.size()); ++k) {
            std::fprintf(stderr, " op[%d]=%.3fms", times[k].second, times[k].first);
        }
        std::fprintf(stderr, "\n");
        return 0;
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int g = 0; g < NGPU; ++g) {
        const std::vector<AqlOpDesc>& ops =
            (sp_wide && !gf->h_sp_exp_wide_ops[g].empty()) ? gf->h_sp_exp_wide_ops[g] :
            (sp_pri && !gf->h_sp_exp_ops[g].empty())       ? gf->h_sp_exp_ops[g] :
                                                             gf->h_exp_ops[g];
        host_emit_aql_program(qs[g], sigs[g], ops, n_steps);
    }
    for (int g = 0; g < NGPU; ++g) {
        hsa_signal_wait_scacquire(sigs[g], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
    }
    auto t1 = std::chrono::steady_clock::now();
    if (out_elapsed_ms) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
}


// ---------------------------------------------------------------------------
// Multi-Program Zero-Graph HSA/AQL API (for interactive batched B=2..4, M<=16)
// Each compiled program owns its own HBM3e kernarg slab (zero collision with
// solo Express AQL pool), supports async launch + wait for 1-step-ahead shadow
// streaming, and runs on FullChip / SpatialExpress / SpatialExpressWide queues!
// ---------------------------------------------------------------------------
extern "C" int full4g_prog_create() {
    if (!gf) return -1;
    int id = gf->next_prog_id++;
    gf->progs.emplace(id, std::make_unique<FullMimoSwitchCtx::CompiledProg>());
    return id;
}

extern "C" void full4g_prog_destroy(int prog_id) {
    if (!gf) return;
    auto it = gf->progs.find(prog_id);
    if (it == gf->progs.end()) return;
    for (int g = 0; g < NGPU; ++g) {
        if (it->second->d_ka[g]) {
            (void)hipSetDevice(g);
            (void)hipFree(it->second->d_ka[g]);
            it->second->d_ka[g] = nullptr;
        }
        if (it->second->d_ka_dyn[g]) {
            (void)hipSetDevice(g);
            (void)hipFree(it->second->d_ka_dyn[g]);
            it->second->d_ka_dyn[g] = nullptr;
        }
    }
    gf->progs.erase(it);
}

extern "C" int full4g_prog_add_op(
    int prog_id, int g, int kid,
    const void* karg_data, int karg_bytes, int cov5_off,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
    int barrier, int acq_scope, int rel_scope) {
    if (!gf || g < 0 || g >= NGPU || karg_bytes > 960) return -1;
    auto it = gf->progs.find(prog_id);
    if (it == gf->progs.end() || it->second->finalized) return -2;
    KernelDesc kd = get_kd_by_id(gf->kt[g], kid);
    if (kd.obj == 0) {
        fprintf(stderr, "FATAL: full4g_prog_add_op kernel id %d not loaded on GPU %d\n", kid, g);
        return -3;
    }
    auto& prog = *it->second;
    KernArgSlot host_slot{};
    if (karg_data && karg_bytes > 0) memcpy(host_slot.bytes, karg_data, karg_bytes);
    uint16_t dims = (gz > 1) ? 3u : ((gy > 1) ? 2u : 1u);
    if (cov5_off > 0 && static_cast<size_t>(cov5_off) + sizeof(Cov5HiddenArgs) <= sizeof(KernArgSlot)) {
        Cov5HiddenArgs h{};
        h.block_count_x = gx; h.block_count_y = gy; h.block_count_z = gz;
        h.group_size_x = wg_x; h.group_size_y = 1u; h.group_size_z = 1u;
        h.grid_dims = dims;
        memcpy(host_slot.bytes + cov5_off, &h, sizeof(Cov5HiddenArgs));
    }
    const size_t slot_idx = prog.h_ka[g].size();
    prog.h_ka[g].push_back(host_slot);

    AqlOpDesc op{};
    op.kobj = kd.obj;
    op.karg = slot_idx;  // patched to device address in full4g_prog_finalize()
    op.gx = gx; op.gy = gy; op.gz = gz;
    op.wg_x = wg_x; op.wg_y = 1u; op.wg_z = 1u; op.dims = dims;
    op.prv = kd.prv; op.grp = kd.grp;
    op.barrier = uint16_t(barrier ? 1 : 0);
    op.acq_scope = uint16_t(acq_scope);
    op.rel_scope = uint16_t(rel_scope);
    prog.h_ops[g].push_back(op);
    return 0;
}

// ---------------------------------------------------------------------------
// Universal Stream-to-AQL Compiler:
// Lowers ANY captured HIP stream graph (hipBLASLt FP8/BF16, rocBLAS, V17 MoE,
// Verify Attn, EP4 xGMI, Prefill AR, custom HIP C++ kernels) directly into
// raw HSA AQL dispatch packets + HBM3e kernargs via official ROCm
// `hsa_ven_amd_loader` ELF `.note` metadata + `hsa_executable_get_symbol_by_name`.
// Zero `hipGraphInstantiate` and zero `hipGraphLaunch`!
// ---------------------------------------------------------------------------
namespace {
struct AqlMpReader {
    const uint8_t* p;
    const uint8_t* end;
    uint8_t u8() { return p < end ? *p++ : 0; }
    uint16_t u16() { uint16_t hi = u8(); return uint16_t((hi << 8) | u8()); }
    uint32_t u32() { uint32_t hi = u16(); return (hi << 16) | u16(); }
    uint64_t u64() { uint64_t hi = u32(); return (hi << 32) | u32(); }
    bool read_uint(uint64_t& out) {
        if (p >= end) return false;
        uint8_t b = *p++;
        if (b <= 0x7f) { out = b; return true; }
        if (b == 0xcc) { out = u8(); return true; }
        if (b == 0xcd) { out = u16(); return true; }
        if (b == 0xce) { out = u32(); return true; }
        if (b == 0xcf) { out = u64(); return true; }
        if (b == 0xd0) { out = uint64_t(int64_t(int8_t(u8()))); return true; }
        if (b == 0xd1) { out = uint64_t(int64_t(int16_t(u16()))); return true; }
        if (b == 0xd2) { out = uint64_t(int64_t(int32_t(u32()))); return true; }
        if (b == 0xd3) { out = uint64_t(int64_t(u64())); return true; }
        if (b >= 0xe0) { out = uint64_t(int64_t(int8_t(b))); return true; }
        return false;
    }
    bool read_str(std::string& out) {
        if (p >= end) return false;
        uint8_t b = *p++;
        size_t len = 0;
        if ((b & 0xe0) == 0xa0) len = b & 0x1f;
        else if (b == 0xd9) len = u8();
        else if (b == 0xda) len = u16();
        else if (b == 0xdb) len = u32();
        else return false;
        if (p + len > end) return false;
        out.assign(reinterpret_cast<const char*>(p), len);
        p += len;
        return true;
    }
    bool read_map_len(size_t& out) {
        if (p >= end) return false;
        uint8_t b = *p++;
        if ((b & 0xf0) == 0x80) { out = b & 0x0f; return true; }
        if (b == 0xde) { out = u16(); return true; }
        if (b == 0xdf) { out = u32(); return true; }
        return false;
    }
    bool read_arr_len(size_t& out) {
        if (p >= end) return false;
        uint8_t b = *p++;
        if ((b & 0xf0) == 0x90) { out = b & 0x0f; return true; }
        if (b == 0xdc) { out = u16(); return true; }
        if (b == 0xdd) { out = u32(); return true; }
        return false;
    }
    void skip() {
        if (p >= end) return;
        uint8_t b = *p++;
        if (b <= 0x7f || b >= 0xe0) return;
        if ((b & 0xe0) == 0xa0) { p += (b & 0x1f); return; }
        if ((b & 0xf0) == 0x90) { size_t n = b & 0x0f; while (n--) skip(); return; }
        if ((b & 0xf0) == 0x80) { size_t n = b & 0x0f; while (n--) { skip(); skip(); } return; }
        switch (b) {
            case 0xc0: case 0xc2: case 0xc3: return;
            case 0xc4: p += u8(); return;
            case 0xc5: p += u16(); return;
            case 0xc6: p += u32(); return;
            case 0xca: p += 4; return;
            case 0xcb: p += 8; return;
            case 0xcc: case 0xd0: p += 1; return;
            case 0xcd: case 0xd1: p += 2; return;
            case 0xce: case 0xd2: p += 4; return;
            case 0xcf: case 0xd3: p += 8; return;
            case 0xd4: p += 2; return;
            case 0xd5: p += 3; return;
            case 0xd6: p += 5; return;
            case 0xd7: p += 9; return;
            case 0xd8: p += 17; return;
            case 0xd9: p += u8(); return;
            case 0xda: p += u16(); return;
            case 0xdb: p += u32(); return;
            case 0xdc: { size_t n = u16(); while (n--) skip(); return; }
            case 0xdd: { size_t n = u32(); while (n--) skip(); return; }
            case 0xde: { size_t n = u16(); while (n--) { skip(); skip(); } return; }
            case 0xdf: { size_t n = u32(); while (n--) { skip(); skip(); } return; }
            case 0xc7: { size_t n = u8(); p += 1 + n; return; }
            case 0xc8: { size_t n = u16(); p += 1 + n; return; }
            case 0xc9: { size_t n = u32(); p += 1 + n; return; }
        }
    }
};

static void parse_amdgpu_elf_notes(
    const uint8_t* elf, size_t sz,
    std::unordered_map<std::string, FullMimoSwitchCtx::LowerKernelMeta>& out) {
    if (!elf || sz < sizeof(Elf64_Ehdr) || memcmp(elf, ELFMAG, SELFMAG) != 0) return;
    const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(elf);
    if (eh->e_phoff + size_t(eh->e_phnum) * eh->e_phentsize > sz) return;
    for (int i = 0; i < eh->e_phnum; ++i) {
        const auto* ph = reinterpret_cast<const Elf64_Phdr*>(elf + eh->e_phoff + size_t(i) * eh->e_phentsize);
        if (ph->p_type != PT_NOTE || ph->p_offset + ph->p_filesz > sz) continue;
        size_t pos = ph->p_offset, end = ph->p_offset + ph->p_filesz;
        while (pos + sizeof(Elf64_Nhdr) <= end) {
            const auto* nh = reinterpret_cast<const Elf64_Nhdr*>(elf + pos);
            pos += sizeof(Elf64_Nhdr);
            const char* nn = reinterpret_cast<const char*>(elf + pos);
            pos += (nh->n_namesz + 3u) & ~3u;
            const uint8_t* desc = elf + pos;
            pos += (nh->n_descsz + 3u) & ~3u;
            if (pos > end) break;
            if (nh->n_type == 32 && nh->n_namesz >= 6 && memcmp(nn, "AMDGPU", 6) == 0) {
                AqlMpReader r{desc, desc + nh->n_descsz};
                size_t tn = 0;
                if (!r.read_map_len(tn)) continue;
                for (size_t ti = 0; ti < tn; ++ti) {
                    std::string tk;
                    if (!r.read_str(tk)) break;
                    if (tk != "amdhsa.kernels") { r.skip(); continue; }
                    size_t kn = 0;
                    if (!r.read_arr_len(kn)) break;
                    for (size_t ki = 0; ki < kn; ++ki) {
                        size_t mn = 0;
                        if (!r.read_map_len(mn)) break;
                        std::string kname;
                        FullMimoSwitchCtx::LowerKernelMeta km{};
                        for (size_t mi = 0; mi < mn; ++mi) {
                            std::string mk;
                            if (!r.read_str(mk)) break;
                            if (mk == ".name") r.read_str(kname);
                            else if (mk == ".kernarg_segment_size") { uint64_t v = 0; r.read_uint(v); km.ksz = uint32_t(v); }
                            else if (mk == ".args") {
                                size_t an = 0;
                                if (!r.read_arr_len(an)) break;
                                for (size_t ai = 0; ai < an; ++ai) {
                                    size_t am = 0;
                                    if (!r.read_map_len(am)) break;
                                    uint32_t off = 0, asz = 0;
                                    std::string vk;
                                    for (size_t aj = 0; aj < am; ++aj) {
                                        std::string ak;
                                        if (!r.read_str(ak)) break;
                                        if (ak == ".offset") { uint64_t v = 0; r.read_uint(v); off = uint32_t(v); }
                                        else if (ak == ".size") { uint64_t v = 0; r.read_uint(v); asz = uint32_t(v); }
                                        else if (ak == ".value_kind") r.read_str(vk);
                                        else r.skip();
                                    }
                                    if (vk == "by_value" || vk == "global_buffer") km.args.push_back({off, asz});
                                    else if (vk == "hidden_block_count_x") km.bcx = int(off);
                                    else if (vk == "hidden_block_count_y") km.bcy = int(off);
                                    else if (vk == "hidden_block_count_z") km.bcz = int(off);
                                    else if (vk == "hidden_group_size_x") km.gsx = int(off);
                                    else if (vk == "hidden_group_size_y") km.gsy = int(off);
                                    else if (vk == "hidden_group_size_z") km.gsz = int(off);
                                    else if (vk == "hidden_remainder_x") km.remx = int(off);
                                    else if (vk == "hidden_remainder_y") km.remy = int(off);
                                    else if (vk == "hidden_remainder_z") km.remz = int(off);
                                    else if (vk == "hidden_grid_dims") km.gd = int(off);
                                }
                            } else {
                                r.skip();
                            }
                        }
                        if (!kname.empty()) out[kname] = std::move(km);
                    }
                }
            }
        }
    }
}

static void refresh_lco_metadata(FullMimoSwitchCtx* ctx) {
    if (!ctx->amd_loader_ok) return;
    ctx->amd_loader.hsa_ven_amd_loader_iterate_executables(
        [](hsa_executable_t ex, void* d) -> hsa_status_t {
            auto* c = reinterpret_cast<FullMimoSwitchCtx*>(d);
            c->amd_loader.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
                ex,
                [](hsa_executable_t e, hsa_loaded_code_object_t lco, void* d2) -> hsa_status_t {
                    auto* c2 = reinterpret_cast<FullMimoSwitchCtx*>(d2);
                    if (c2->parsed_lcos.count(lco.handle)) return HSA_STATUS_SUCCESS;
                    c2->parsed_lcos.insert(lco.handle);
                    uint32_t stype = 0;
                    c2->amd_loader.hsa_ven_amd_loader_loaded_code_object_get_info(
                        lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_TYPE, &stype);
                    if (stype == HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_MEMORY) {
                        uint64_t base = 0, sz = 0;
                        c2->amd_loader.hsa_ven_amd_loader_loaded_code_object_get_info(
                            lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_BASE, &base);
                        c2->amd_loader.hsa_ven_amd_loader_loaded_code_object_get_info(
                            lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_SIZE, &sz);
                        if (base && sz) {
                            Dl_info mdi{};
                            if (dladdr(reinterpret_cast<void*>(base), &mdi) && mdi.dli_fbase) {
                                c2->exec_fbase[e.handle] = mdi.dli_fbase;
                            }
                            auto& em = c2->exec_metas[e.handle];
                            parse_amdgpu_elf_notes(reinterpret_cast<const uint8_t*>(base), size_t(sz), em);
                            for (const auto& [k, v] : em) {
                                c2->lco_metas.try_emplace(k, v);
                            }
                        }
                    }
                    return HSA_STATUS_SUCCESS;
                },
                c);
            return HSA_STATUS_SUCCESS;
        },
        ctx);
}

static bool resolve_lowered_kernel(
    FullMimoSwitchCtx* ctx, int g, const void* func_ptr, bool is_extra, hipStream_t stream,
    FullMimoSwitchCtx::LowerKernelInfo& out) {
    const uint64_t fkey = (reinterpret_cast<uint64_t>(func_ptr) << 1) | (is_extra ? 1ull : 0ull);
    if (auto it = ctx->lower_kcache[g].find(fkey); it != ctx->lower_kcache[g].end()) {
        out = it->second;
        return true;
    }
    const char* kname = is_extra
        ? (ctx->fn_hip_kname_ref ? ctx->fn_hip_kname_ref(reinterpret_cast<const hipFunction_t>(const_cast<void*>(func_ptr))) : nullptr)
        : (ctx->fn_hip_kname_by_ptr ? ctx->fn_hip_kname_by_ptr(func_ptr, stream) : nullptr);
    if (!kname || !kname[0]) return false;

    void* want_fbase = nullptr;
    if (!is_extra && func_ptr) {
        Dl_info fdi{};
        if (dladdr(func_ptr, &fdi)) want_fbase = fdi.dli_fbase;
    }

    auto find_in_execs = [&](bool require_fbase_match) -> std::pair<FullMimoSwitchCtx::LowerKernelInfo, uint64_t> {
        struct FindSym {
            FullMimoSwitchCtx* ctx;
            hsa_agent_t gpu;
            std::string kd;
            void* want_fbase;
            bool req_match;
            FullMimoSwitchCtx::LowerKernelInfo info{};
            uint64_t ex_handle = 0;
        } fs{ctx, ctx->gpu[g], std::string(kname) + ".kd", want_fbase, require_fbase_match, {}, 0};
        ctx->amd_loader.hsa_ven_amd_loader_iterate_executables(
            [](hsa_executable_t ex, void* d) -> hsa_status_t {
                auto* s = reinterpret_cast<FindSym*>(d);
                if (s->info.kobj) return HSA_STATUS_SUCCESS;
                if (s->req_match && s->want_fbase) {
                    auto fit = s->ctx->exec_fbase.find(ex.handle);
                    if (fit == s->ctx->exec_fbase.end() || fit->second != s->want_fbase) {
                        return HSA_STATUS_SUCCESS;
                    }
                }
                hsa_executable_symbol_t sym{};
                if (hsa_executable_get_symbol_by_name(ex, s->kd.c_str(), &s->gpu, &sym) == HSA_STATUS_SUCCESS) {
                    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &s->info.kobj);
                    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &s->info.grp);
                    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &s->info.prv);
                    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &s->info.ksz);
                    s->ex_handle = ex.handle;
                }
                return HSA_STATUS_SUCCESS;
            },
            &fs);
        return {fs.info, fs.ex_handle};
    };

    if (!is_extra && want_fbase) {
        // Ensure exec_fbase table includes any freshly loaded .so executables
        bool has_fbase = false;
        for (const auto& [eh, fb] : ctx->exec_fbase) {
            if (fb == want_fbase) { has_fbase = true; break; }
        }
        if (!has_fbase) refresh_lco_metadata(ctx);
    }

    auto [info, ex_handle] = find_in_execs(/*require_fbase_match=*/(!is_extra && want_fbase != nullptr));
    if (!info.kobj) {
        refresh_lco_metadata(ctx);
        std::tie(info, ex_handle) = find_in_execs(/*require_fbase_match=*/(!is_extra && want_fbase != nullptr));
    }
    if (!info.kobj && !is_extra && want_fbase != nullptr) {
        // Fallback if executable was loaded from heap buffer instead of mapped .so
        std::tie(info, ex_handle) = find_in_execs(/*require_fbase_match=*/false);
    }
    if (!info.kobj) return false;

    if (!is_extra) {
        const FullMimoSwitchCtx::LowerKernelMeta* mptr = nullptr;
        if (auto eit = ctx->exec_metas.find(ex_handle); eit != ctx->exec_metas.end()) {
            if (auto mit = eit->second.find(kname); mit != eit->second.end()) mptr = &mit->second;
        }
        if (!mptr) {
            refresh_lco_metadata(ctx);
            if (auto eit = ctx->exec_metas.find(ex_handle); eit != ctx->exec_metas.end()) {
                if (auto mit = eit->second.find(kname); mit != eit->second.end()) mptr = &mit->second;
            }
        }
        if (!mptr) {
            if (auto mit = ctx->lco_metas.find(kname); mit != ctx->lco_metas.end()) mptr = &mit->second;
        }
        if (!mptr) return false;
        info.meta = *mptr;
        info.has_meta = true;
    }
    ctx->lower_kcache[g].emplace(fkey, info);
    out = std::move(info);
    return true;
}
}  // namespace

extern "C" int full4g_prog_lower_graph(int prog_id, int g, void* hip_graph_ptr, void* hip_stream_ptr) {
    if (!gf || g < 0 || g >= NGPU || !hip_graph_ptr || !gf->amd_loader_ok) return -1;
    auto it = gf->progs.find(prog_id);
    if (it == gf->progs.end() || it->second->finalized) return -2;
    auto& prog = *it->second;
    hipGraph_t graph = reinterpret_cast<hipGraph_t>(hip_graph_ptr);
    hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream_ptr);

    size_t nn = 0, ne = 0;
    if (hipGraphGetNodes(graph, nullptr, &nn) != hipSuccess || nn == 0) return -3;
    if (hipGraphGetEdges(graph, nullptr, nullptr, &ne) != hipSuccess) return -4;
    std::vector<hipGraphNode_t> nodes(nn), ef(ne), et(ne);
    if (hipGraphGetNodes(graph, nodes.data(), &nn) != hipSuccess) return -5;
    if (ne > 0 && hipGraphGetEdges(graph, ef.data(), et.data(), &ne) != hipSuccess) return -6;

    std::unordered_map<hipGraphNode_t, int> idx_of;
    idx_of.reserve(nn * 2);
    for (size_t i = 0; i < nn; ++i) idx_of[nodes[i]] = int(i);
    std::vector<int> indeg(nn, 0);
    std::vector<std::vector<int>> adj(nn);
    for (size_t e = 0; e < ne; ++e) {
        auto iu = idx_of.find(ef[e]);
        auto iv = idx_of.find(et[e]);
        if (iu != idx_of.end() && iv != idx_of.end()) {
            adj[iu->second].push_back(iv->second);
            indeg[iv->second]++;
        }
    }
    std::vector<int> order;
    order.reserve(nn);
    for (size_t i = 0; i < nn; ++i) if (indeg[i] == 0) order.push_back(int(i));
    for (size_t q = 0; q < order.size(); ++q) {
        for (int v : adj[order[q]]) {
            if (--indeg[v] == 0) order.push_back(v);
        }
    }
    if (order.size() != nn) return -7;

    auto& dyn = prog.h_ka_dyn[g];
    const bool first_in_prog = prog.h_ops[g].empty();
    for (size_t oi = 0; oi < order.size(); ++oi) {
        hipGraphNode_t node = nodes[order[oi]];
        hipGraphNodeType nt{};
        if (hipGraphNodeGetType(node, &nt) != hipSuccess) return -8;
        if (nt == hipGraphNodeTypeEmpty) continue;
        if (nt != hipGraphNodeTypeKernel) {
            fprintf(stderr, "FATAL: full4g_prog_lower_graph unsupported non-kernel node type=%d at op %zu/%zu on GPU %d\n",
                    int(nt), oi, order.size(), g);
            return -9;
        }
        hipKernelNodeParams kp{};
        if (hipGraphKernelNodeGetParams(node, &kp) != hipSuccess) return -10;
        const bool is_extra = (kp.extra != nullptr);
        FullMimoSwitchCtx::LowerKernelInfo ki{};
        if (!resolve_lowered_kernel(gf, g, kp.func, is_extra, stream, ki)) {
            fprintf(stderr, "FATAL: full4g_prog_lower_graph failed to resolve kernel at op %zu/%zu (extra=%d) on GPU %d\n",
                    oi, order.size(), is_extra ? 1 : 0, g);
            return -11;
        }
        size_t req_bytes = std::max<size_t>(ki.ksz, 256);
        void* extra_src = nullptr;
        size_t extra_sz = 0;
        if (is_extra) {
            for (int k = 0; kp.extra[k] != HIP_LAUNCH_PARAM_END; k += 2) {
                if (kp.extra[k] == HIP_LAUNCH_PARAM_BUFFER_POINTER) extra_src = kp.extra[k + 1];
                else if (kp.extra[k] == HIP_LAUNCH_PARAM_BUFFER_SIZE) extra_sz = *reinterpret_cast<size_t*>(kp.extra[k + 1]);
            }
            if (!extra_src || extra_sz == 0) return -12;
            req_bytes = std::max(req_bytes, extra_sz);
        } else {
            req_bytes = std::max<size_t>(req_bytes, ki.meta.ksz);
        }
        const size_t aligned_bytes = (req_bytes + 63u) & ~size_t(63u);
        const size_t dyn_off = dyn.size();
        dyn.resize(dyn_off + aligned_bytes, 0);
        uint8_t* dst = dyn.data() + dyn_off;

        const uint16_t dims = (kp.gridDim.z > 1 || kp.blockDim.z > 1) ? 3u
                            : ((kp.gridDim.y > 1 || kp.blockDim.y > 1) ? 2u : 1u);
        if (is_extra) {
            memcpy(dst, extra_src, extra_sz);
        } else {
            if (!kp.kernelParams && !ki.meta.args.empty()) return -13;
            for (size_t a = 0; a < ki.meta.args.size(); ++a) {
                const auto& ad = ki.meta.args[a];
                if (size_t(ad.off) + ad.sz > aligned_bytes) return -14;
                memcpy(dst + ad.off, kp.kernelParams[a], ad.sz);
            }
            if (ki.meta.bcx >= 0) memcpy(dst + ki.meta.bcx, &kp.gridDim.x, 4);
            if (ki.meta.bcy >= 0) memcpy(dst + ki.meta.bcy, &kp.gridDim.y, 4);
            if (ki.meta.bcz >= 0) memcpy(dst + ki.meta.bcz, &kp.gridDim.z, 4);
            const uint16_t bdx = uint16_t(kp.blockDim.x), bdy = uint16_t(kp.blockDim.y), bdz = uint16_t(kp.blockDim.z);
            if (ki.meta.gsx >= 0) memcpy(dst + ki.meta.gsx, &bdx, 2);
            if (ki.meta.gsy >= 0) memcpy(dst + ki.meta.gsy, &bdy, 2);
            if (ki.meta.gsz >= 0) memcpy(dst + ki.meta.gsz, &bdz, 2);
            if (ki.meta.gd  >= 0) memcpy(dst + ki.meta.gd,  &dims, 2);
        }

        AqlOpDesc op{};
        op.kobj = ki.kobj;
        op.karg = dyn_off;
        op.gx = kp.gridDim.x; op.gy = kp.gridDim.y; op.gz = kp.gridDim.z;
        op.wg_x = uint16_t(kp.blockDim.x);
        op.wg_y = uint16_t(kp.blockDim.y);
        op.wg_z = uint16_t(kp.blockDim.z);
        op.dims = dims;
        op.prv = ki.prv;
        op.grp = std::max(ki.grp, kp.sharedMemBytes);
        op.barrier = 1u;
        // First op acquires SYSTEM (sees host pinned writes / H2D state sync);
        // subsequent ops use AGENT acquire + AGENT release (matches HIP graph L2 coherence across XCDs).
        op.acq_scope = (first_in_prog && oi == 0) ? uint16_t(HSA_FENCE_SCOPE_SYSTEM) : uint16_t(HSA_FENCE_SCOPE_AGENT);
        op.rel_scope = uint16_t(HSA_FENCE_SCOPE_AGENT);
        op.flags = 2u;  // bit1 = karg is offset in d_ka_dyn[g]
        prog.h_ops[g].push_back(op);
    }
    return 0;
}

extern "C" int full4g_prog_finalize(int prog_id) {
    if (!gf) return -1;
    auto it = gf->progs.find(prog_id);
    if (it == gf->progs.end()) return -2;
    auto& prog = *it->second;
    if (prog.finalized) return 0;
    for (int g = 0; g < NGPU; ++g) {
        (void)hipSetDevice(g);
        const size_t n = prog.h_ka[g].size();
        if (n > 0) {
            if (hipMalloc(&prog.d_ka[g], n * sizeof(KernArgSlot)) != hipSuccess) return -3;
            if (hipMemcpy(prog.d_ka[g], prog.h_ka[g].data(), n * sizeof(KernArgSlot), hipMemcpyHostToDevice) != hipSuccess) return -4;
        }
        const size_t dyn_b = prog.h_ka_dyn[g].size();
        if (dyn_b > 0) {
            if (hipMalloc(&prog.d_ka_dyn[g], dyn_b) != hipSuccess) return -5;
            if (hipMemcpy(prog.d_ka_dyn[g], prog.h_ka_dyn[g].data(), dyn_b, hipMemcpyHostToDevice) != hipSuccess) return -6;
        }
        for (auto& op : prog.h_ops[g]) {
            if (op.flags & 2u) {
                op.karg = reinterpret_cast<uint64_t>(prog.d_ka_dyn[g] + op.karg);
                op.flags &= ~2u;
            } else {
                op.karg = reinterpret_cast<uint64_t>(prog.d_ka[g] + op.karg);
            }
        }
        prog.h_ka[g].clear();
        prog.h_ka[g].shrink_to_fit();
        prog.h_ka_dyn[g].clear();
        prog.h_ka_dyn[g].shrink_to_fit();
    }
    prog.finalized = true;
    return 0;
}

extern "C" int full4g_prog_launch_async(int prog_id, int n_steps, int use_spatial) {
    if (!gf || n_steps <= 0) return -1;
    auto it = gf->progs.find(prog_id);
    if (it == gf->progs.end() || !it->second->finalized) return -2;
    const bool sp_wide = (use_spatial == 2 && gf->spatial_wide_q_valid);
    const bool sp_pri  = ((use_spatial == 1 || (use_spatial == 2 && !sp_wide)) && gf->spatial_q_valid);
    hsa_queue_t** qs = sp_wide ? gf->q_exp_spatial_wide : (sp_pri ? gf->q_exp_spatial : gf->q_exp);
    hsa_signal_t* sigs = sp_wide ? gf->sig_exp_spatial_wide : (sp_pri ? gf->sig_exp_spatial : gf->sig_exp);
    gf->active_async_lane = sp_wide ? 2 : (sp_pri ? 1 : 0);
    const auto& prog = *it->second;
    static const bool prof = (std::getenv("LAMINAR_PROFILE_BATCH_AQL") != nullptr);
    static int prof_done = 0;
    if (__builtin_expect(prof && prof_done < 2, 0)) {
        ++prof_done;
        const size_t n_ops = prog.h_ops[0].size();
        std::vector<std::pair<double, int>> times;
        times.reserve(n_ops);
        for (int s = 0; s < n_steps; ++s) {
            for (size_t i = 0; i < n_ops; ++i) {
                auto ts0 = std::chrono::steady_clock::now();
                for (int g = 0; g < NGPU; ++g) {
                    host_emit_aql_program(qs[g], sigs[g], &prog.h_ops[g][i], 1, 1);
                }
                for (int g = 0; g < NGPU; ++g) {
                    hsa_signal_wait_scacquire(sigs[g], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
                }
                if (s == 0) {
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                    times.push_back({ms, static_cast<int>(i)});
                }
            }
        }
        double sum = 0.0;
        for (const auto& [m, _] : times) sum += m;
        std::sort(times.begin(), times.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::fprintf(stderr, "[BATCH AQL PROF] prog=%d n_ops=%zu sum=%.2fms top-12:", prog_id, n_ops, sum);
        for (int k = 0; k < 12 && k < static_cast<int>(times.size()); ++k) {
            int oi = times[k].second;
            std::fprintf(stderr, " op[%d]=%.3fms(gx=%u)", oi, times[k].first, prog.h_ops[0][oi].gx);
        }
        std::fprintf(stderr, "\n");
        return 0;
    }
    for (int g = 0; g < NGPU; ++g) {
        host_emit_aql_program(qs[g], sigs[g], prog.h_ops[g], n_steps);
    }
    return 0;
}

extern "C" int full4g_prog_wait() {
    if (!gf) return -1;
    const int lane = gf->active_async_lane;
    hsa_signal_t* sigs = (lane == 2) ? gf->sig_exp_spatial_wide : ((lane == 1) ? gf->sig_exp_spatial : gf->sig_exp);
    for (int g = 0; g < NGPU; ++g) {
        hsa_signal_wait_scacquire(sigs[g], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
    }
    return 0;
}
