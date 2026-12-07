// SPDX-License-Identifier: Apache-2.0
// Zero-Graph 4-GPU HSA/AQL Packet Engine for DeepSeek-V4.1 (MI325X gfx942).
//
// Drives ALL 40 target layers + Engram + C1/C2 compression + RAD v3 indexer +
// Sparse/Shared-KV Attention + persistent MXFP4 MoE + cross-layer tail+next_front +
// Targeted-Verify W8A16 / BF16 LM-Head / Sharded-Accept + 3-stage DSpark Commit-KV +
// 3-stage DSpark Draft + Markov Draft directly via raw hardware HSA AQL queues
// with ZERO hipGraphCreate / hipGraphInstantiate / hipGraphLaunch anywhere!
#pragma once

#include <cstddef>
#include <cstdint>

namespace laminar::dsv41 {

static constexpr int DSV41_AQL_MAX_GPUS = 8;
static constexpr int DSV41_AQL_MAX_BURST_STEPS = 8;
static constexpr int DSV41_AQL_MAX_BATCH = 16;       // up to B=16 (W=3 -> M=48), B=8 (W=3..6), B=4 (W=4..6), B=1 (W=8 Tree)
static constexpr int DSV41_AQL_MAX_VERIFY_ROWS = 48; // B * W <= 48
static constexpr int DSV41_AQL_DRAFT_BLOCK = 5;
static constexpr int DSV41_AQL_VERIFY_W = 6;
static constexpr int DSV41_AQL_MAX_ACC_STRIDE = 16;  // supports Tree + N-gram suffix extension up to depth 15!
static constexpr int DSV41_AQL_NGRAM_CAP = 16384;    // 16K per-request GPU token ring (covers full 12K prompts!)
static constexpr int DSV41_AQL_ENGRAM_COLS = 24;
static constexpr int DSV41_AQL_ENGRAM_LAYERS = 2;
// Exact kernel IDs loaded from the 8 HSACO .elf modules (7 Furnace kernels + self glue .elf).
enum Dsv41AqlKernelId : int {
    // 1. dsv41_aux_fused.elf
    DK_AUX_EMBED_XGMI_HC = 0,
    DK_AUX_ENGRAM_GATHER_LOCAL_FP8,
    DK_AUX_ENGRAM_GATHER_LOCAL_FP4,
    DK_AUX_ENGRAM_GATHER_XGMI_FP8,
    DK_AUX_ENGRAM_GATHER_XGMI_FP4,
    DK_AUX_ENGRAM_GATE_XGMI,
    DK_AUX_MHC_COMBINE_RMSNORM,
    DK_AUX_DSPARK_COMMIT_KV_M1,
    DK_AUX_DSPARK_COMMIT_KV_M2,
    DK_AUX_DSPARK_COMMIT_KV_M3,
    DK_AUX_DSPARK_SHARDED_ACCEPT_F32,
    DK_AUX_DSPARK_SHARDED_ACCEPT_BF16,
    DK_AUX_TREE_STOCH_ACCEPT_XGMI,

    // 2. dsv41_compress_index.elf
    DK_C1_COMPRESS_M1,
    DK_C1_COMPRESS_M2,
    DK_C1_COMPRESS_M3,
    DK_C2_COMPRESS_M1,
    DK_C2_COMPRESS_M2,
    DK_C2_COMPRESS_M3,
    DK_RAD_1LAUNCH_M1,
    DK_RAD_WQB_QW_M1,
    DK_RAD_WQB_QW_M2,
    DK_RAD_WQB_QW_M3,
    DK_RAD_LOGITS_FULL_G1,
    DK_RAD_LOGITS_FULL_G2,
    DK_RAD_LOGITS_FULL_G3,
    DK_RAD_LOGITS_FULL_G6,
    DK_RAD_LOGITS_CAND_G1,
    DK_RAD_TOPK_FULL_S1,
    DK_RAD_TOPK_CAND_S1,
    DK_RAD_TOPK_FULL_SM,
    DK_RAD_TOPK_CAND_SM,

    // 3. dsv41_fp8_block32.elf
    DK_FP8_ATTN_FRONT_1280_M1,
    DK_FP8_ATTN_FRONT_1280_N1,
    DK_FP8_ATTN_FRONT_1280_N2,
    DK_FP8_ATTN_FRONT_1280_N3,
    DK_FP8_LINEAR_NC_1_4_2,
    DK_FP8_LINEAR_NC_1_6_4,
    DK_FP8_LINEAR_NC_1_8_4,
    DK_FP8_LINEAR_NC_2_4_4,
    DK_FP8_LINEAR_NC_3_4_4,
    DK_FP8_LINEAR_SK6_N1,
    DK_FP8_LINEAR_SK6_N2,
    DK_FP8_LINEAR_SK6_N3,
    DK_FP8_LINEAR_SK6_RED_NORM,
    DK_FP8_LINEAR_SK6_RED,
    DK_FP8_LINEAR_NC_1_8_2,
    DK_FP8_LINEAR_NC_2_8_2,
    DK_FP8_LINEAR_NC_3_8_2,
    DK_BF16_LMH_K128N_F32,
    DK_BF16_LMH_K128N_BF16,
    DK_BF16_LMH_N1_C4_F32,
    DK_BF16_LMH_N2_C4_F32,
    DK_BF16_LMH_N3_C4_F32,
    DK_BF16_LMH_N1_C4_BF16,
    DK_BF16_LMH_N2_C4_BF16,
    DK_BF16_LMH_N3_C4_BF16,
    DK_BF16_LMH_N1_C1_F32,
    DK_BF16_LMH_N2_C1_F32,
    DK_BF16_LMH_N3_C1_F32,
    DK_BF16_LMH_N1_C1_BF16,
    DK_BF16_LMH_N2_C1_BF16,
    DK_BF16_LMH_N3_C1_BF16,

    // 4. dsv41_mxfp4_moe.elf
    DK_MOE_TAIL_M1,
    DK_MOE_TAIL_N1,
    DK_MOE_TAIL_N2,
    DK_MOE_TAIL_N3,
    DK_MOE_CROSS_TAIL_M1,
    DK_MOE_CROSS_TAIL_N1,
    DK_MOE_CROSS_TAIL_N2,
    DK_MOE_CROSS_TAIL_N3,

    // 5. dsv41_sparse_attn.elf
    DK_SA_SHARED_KV_DRAFT,   // G=5, WAVES=12, CAUSAL_SHIFT=false
    DK_SA_SHARED_KV_VERIFY,  // G=6, WAVES=9, CAUSAL_SHIFT=true
    DK_SA_DUAL_1PASS,
    DK_SA_MAIN_1SPLIT,
    DK_SA_SWA128_4S_P2,
    DK_SA_SWA128_4S_P3,
    DK_SA_ASYM_DUAL_B32_S4,
    DK_SA_ASYM_DUAL_B16_S8,
    DK_SA_ASYM_DUAL_B32_S8,
    DK_SA_B1_TREE,
    DK_SA_SWA_1TILE_S8,
    DK_SA_SWA_1TILE_S12,
    DK_SA_TILE16_FUSED_S8,
    DK_SA_TILE16_FUSED_S16,
    DK_SA_TILE16_FUSED_S0,
    DK_SA_MAIN_FUSED_S16,
    DK_SA_MAIN_FUSED_S8,
    DK_SA_MAIN_FUSED_S0,
    DK_SA_TILE16_UNFUSED,
    DK_SA_MAIN_UNFUSED,
    DK_SA_STAGE2,

    // 6. dsv41_tv_w8a16.elf
    DK_TV_FUSED_M8_NONORM,
    DK_TV_FUSED_M16_NONORM,
    DK_TV_S1_M24_NONORM,
    DK_TV_S1_M32_NONORM,
    DK_TV_S1_M48_NONORM,
    DK_TV_S2_NONORM,
    DK_DRAFT_LMH_W8A16_N1,
    DK_DRAFT_LMH_W8A16_N2,
    DK_DRAFT_LMH_W8A16_N3,
    DK_DRAFT_LMH_QUANT_I8,
    DK_DRAFT_LMH_W8A8_N2,
    DK_DRAFT_LMH_W8A8_N3,

    // 7. dsv41_markov_draft.elf
    DK_MARKOV_BF16_GREEDY_NOSTORE_S1,
    DK_MARKOV_BF16_GREEDY_STORE_S1,
    DK_MARKOV_BF16_SAMP_NOSTORE_S1,
    DK_MARKOV_BF16_SAMP_STORE_S1,
    DK_MARKOV_BF16_GREEDY_NOSTORE_SM,
    DK_MARKOV_BF16_GREEDY_STORE_SM,
    DK_MARKOV_BF16_SAMP_NOSTORE_SM,
    DK_MARKOV_BF16_SAMP_STORE_SM,
    DK_MARKOV_TREE_K2_W6,
    DK_MARKOV_TREE_K2_W8,
    DK_MARKOV_TREE_K2_W12,
    DK_MARKOV_TREE_K2_W16,
    DK_MARKOV_TREE_K4_W8,
    DK_MARKOV_TREE_K4_W12,
    DK_MARKOV_TREE_K4_W16,
    DK_MARKOV_TREE_K4_STOCH_W12,
    DK_MARKOV_TREE_K4_STOCH_W16,
    // 8. dsv41_aql_switch.elf (GPU-resident glue kernels)
    DK_GLUE_BUILD_SWA_IDX,
    DK_GLUE_BUILD_COMP_IDX_SHORT,
    DK_GLUE_BUILD_DSPARK_DRAFT_SWA_IDX,
    DK_GLUE_MHC_STREAM_MEAN_CAT3,
    DK_GLUE_GREEDY_VERIFY_BRIDGE_DIRECT,
    DK_GLUE_BURST_STEP_ADVANCE,
    DK_GLUE_COMPUTE_ENGRAM_HASHES,
    // Tree speculative verification glue kernels (100% lossless exact greedy tree!)
    DK_GLUE_TREE_BUILD_SWA_IDX,
    DK_GLUE_TREE_BUILD_COMP_IDX_SHORT,
    DK_GLUE_TREE_VERIFY_BRIDGE_AND_COMPACT,
    DK_GLUE_TREE_BURST_ADVANCE,
    DK_GLUE_TREE_COMPUTE_ENGRAM_HASHES,
    DK_GLUE_XGMI_ALLGATHER_RAD_TP8,
    DK_RAD_LOGITS_FULL_G12,
    DK_RAD_LOGITS_FULL_G16,

    DK_KERNEL_COUNT
};
// Glue kernel parameter structs (all passed by_value at offset 0 -> zero hidden args!).
struct Dsv41GlueBuildSwaIdxArgs {
    const int32_t* req_slots;
    const int32_t* positions;
    const int32_t* req_to_token;
    int32_t* out_indices;
    const int32_t* verify_loc;  // optional [M]: loc < 0 skips row (all -1 -> sparse_attn fast-skip!)
    const int32_t* req_swa_ring; // optional [MAX_BATCH]: decoupled SWA circular ring slot per req
    int M, K1, window_size, req_stride, swa_ring_stride, _pad;
};

struct Dsv41GlueBuildCompIdxShortArgs {
    const int32_t* req_slots;
    const int32_t* positions;
    const int32_t* req_to_token;
    int32_t* out_indices;
    const int32_t* verify_loc;  // optional [M]: loc < 0 skips row (all -1 -> sparse_attn fast-skip!)
    int M, topk, ratio, req_stride;
};
struct Dsv41GlueBuildDraftSwaIdxArgs {
    const int32_t* req_slots;
    const int32_t* anchor_pos;
    const int32_t* draft_slots;
    const int32_t* req_to_token;
    int32_t* out_indices;
    const int32_t* req_swa_ring; // optional [MAX_BATCH]
    int B, block_size, K1, window_size, req_stride, swa_ring_stride;
};

struct Dsv41GlueMhcStreamMeanCat3Args {
    const uint16_t* x_hc;       // [M, 4, H]
    uint16_t* dst_3x;           // [M, 3, H]
    int slot_idx, M, H, _pad;
};

struct Dsv41GlueVerifyBridgeArgs {
    const int32_t* verify_ids;       // [B * W]
    const int32_t* verify_pos;       // [B * W]
    const int32_t* verify_loc;       // [B * W]
    const int32_t* verify_req;       // [B * W]
    const int64_t* target_argmax;    // [B * W]
    int32_t* commit_loc_out;         // [B * W] (masked to -1 for rejected rows)
    int32_t* draft_ids_out;          // [B * draft_block] (written to disjoint draft buffer!)
    int32_t* draft_pos_out;          // [B * draft_block]
    int32_t* draft_loc_out;          // [B * draft_block]
    int32_t* draft_req_slots_out;    // [B]
    int32_t* draft_anchor_pos_out;   // [B]
    int64_t* markov_anchors_out;     // [B]
    // Optional burst recording (nullable when single-step!):
    int32_t* burst_step_idx;         // [1] current burst step (0..max_steps-1)
    int32_t* burst_acc_counts;       // [MAX_BURST_STEPS * B]
    int32_t* burst_acc_tokens;       // [MAX_BURST_STEPS * B * W]
    int32_t* engram_hist_dev;        // [B * 4] oldest-first 3 preds + pad (updated in-place when non-null)
    const int32_t* active_w_dev;     // optional [B] active verified rows (1..6) per req (nullptr -> W)
    const int32_t* req_row_start_dev;// optional [B] ragged row start offset in [0..B*W-1] (nullptr -> b * W)
    int32_t* ngram_ring;             // optional [B * NGRAM_CAP] recent committed token history per req
    int32_t* ngram_len;              // optional [B] valid token count in ngram_ring
    const int32_t* verify_swa_loc;   // optional [B * W] (decoupled SWA ring commit slots; nullptr -> verify_loc)
    int B, W, draft_block, noise_tok, draft_tmp_base, acc_stride;
    int swa_draft_tmp_base, _pad_vb; // decoupled MTP SWA draft tmp base (<=0 -> draft_tmp_base)
};
struct Dsv41GlueBurstAdvanceArgs {
    // Reads previous step's verify results (recorded by VerifyBridge) + markov_draft_out [B * 5],
    // builds NEXT step's verify_ids, verify_pos, verify_loc, verify_req, c2_loc, tv_cand,
    // and computes NEXT step's exact Engram hashes directly on GPU!
    const int64_t* markov_draft_out; // [B * 5]
    const int32_t* draft_anchor_pos; // [B] (pos of anchor token = accepted[-1])
    const int64_t* markov_anchors;   // [B] (anchor token = accepted[-1])
    const int32_t* draft_req_slots;  // [B]
    const int32_t* req_to_token;     // [MAX_BATCH, req_stride]
    int32_t* burst_step_idx;         // [1] incremented in-place
    int32_t* verify_ids;             // [B * W]
    int32_t* verify_pos;             // [B * W]
    int32_t* verify_loc;             // [B * W]
    int32_t* verify_req;             // [B * W]
    int32_t* verify_c2_loc;          // [B * W]
    int64_t* tv_cand;                // [B * W]
    int32_t* engram_hist_dev;        // [B * 4] (oldest-first 3 tokens BEFORE anchor_pos)
    // Engram hash tables (GPU-resident):
    const int32_t* eng_token_map;    // [vocab_size]
    const int64_t* eng_multipliers;  // [2 * 4]
    const int64_t* eng_primes;       // [2 * 24]
    const int64_t* eng_offsets;      // [2 * 24]
    int64_t* eng_h0_out;             // [B * W * 24]
    int64_t* eng_h1_out;             // [B * W * 24]
    // Optional GPU-resident confidence-gated per-row MoE pruning (100% lossless!):
    const float* markov_margins;     // [B * draft_block] exact top1-top2 logit margins from Markov draft
    int32_t* valid_rows_mask_out;    // [4] int32: {-1, mask_lo, mask_hi, 0} read by MoE router/phase4
    int32_t* active_w_out;           // [B] int32: active verified rows per request (1..max_w_per_req)
    int32_t* req_row_start_out;      // optional [B] int32: ragged row start offset (non-null -> Batch-Wide Best-First Ragged!)
    const int32_t* ngram_ring;       // optional [B * NGRAM_CAP] recent token history for lossless N-gram extension
    const int32_t* ngram_len;        // optional [B] valid token count in ngram_ring
    float conf_prune_thresh;         // cumulative calibrated acceptance threshold (<=0 disables pruning)
    int B, W, draft_block, req_stride;
    int vocab_size, pad_token_id, pad_comp_id, image_token_id;
    int max_req_w, swa_ring_stride;  // max_req_w: 6 normally, up to 12 with N-gram suffix extension!
    const int32_t* req_swa_ring;     // optional [MAX_BATCH]
    int32_t* verify_swa_loc;         // optional [B * W] (decoupled SWA ring slots!)
};
struct Dsv41GlueComputeEngramHashesArgs {
    const int32_t* verify_ids;       // [B * W]
    const int32_t* verify_pos;       // [B * W]
    const int32_t* engram_hist_dev;  // [B * 4] oldest-first 3 preds before row 0 of each req
    const int32_t* eng_token_map;    // [vocab_size]
    const int64_t* eng_multipliers;  // [2 * 4]
    const int64_t* eng_primes;       // [2 * 24]
    const int64_t* eng_offsets;      // [2 * 24]
    int64_t* eng_h0_out;             // [B * W * 24]
    int64_t* eng_h1_out;             // [B * W * 24]
    const int32_t* req_row_start_dev;// optional [B] ragged row start (nullptr -> b * W)
    const int32_t* active_w_dev;     // optional [B] ragged row len   (nullptr -> W)
    int B, W, vocab_size, pad_token_id, pad_comp_id, image_token_id;
};
// Tree speculative verification glue structs (node 0 = anchor at depth 0, nodes 1..W-1 = tree drafts).
struct Dsv41GlueTreeBuildSwaIdxArgs {
    const int32_t* req_slots;     // [M]
    const int32_t* positions;     // [M]
    const int32_t* verify_loc;    // [M] (scratch SWA KV slots of all tree nodes)
    const int32_t* tree_parent;   // [M] (-1 for root, 0..act_w-1 local parent index)
    const int32_t* req_to_token;  // [MAX_BATCH, req_stride]
    int32_t* out_indices;         // [M, K1]
    const int32_t* req_row_start; // optional [B] ragged tree row start (nullptr -> uniform b * W)
    const int32_t* active_w;      // optional [B] ragged tree row len   (nullptr -> uniform W)
    const int32_t* req_swa_ring;  // optional [MAX_BATCH]
    int B, W, K1, window_size, req_stride, swa_ring_stride;
};

struct Dsv41GlueTreeBuildCompIdxShortArgs {
    const int32_t* req_slots;     // [M]
    const int32_t* positions;     // [M]
    const int32_t* verify_loc;    // [M] (for ratio==1 C1 tree ancestor slots!)
    const int32_t* tree_parent;   // [M]
    const int32_t* req_to_token;  // [MAX_BATCH, req_stride] (req_to_token for C1, req_to_c2 for C2)
    int32_t* out_indices;         // [M, topk]
    const int32_t* req_row_start; // optional [B] ragged tree row start (nullptr -> uniform b * W)
    const int32_t* active_w;      // optional [B] ragged tree row len   (nullptr -> uniform W)
    int B, W, topk, ratio, req_stride, _pad;
};

struct Dsv41GlueTreeVerifyBridgeArgs {
    const int32_t* verify_ids;       // [B * W]
    const int32_t* verify_pos;       // [B * W]
    const int32_t* verify_loc;       // [B * W] (scratch KV slots written during target verify)
    const int32_t* verify_req;       // [B * W]
    const int32_t* tree_parent;      // [B * W] (-1 for root, 0..W-1 local parent)
    const int64_t* target_argmax;    // [B * W]
    const int32_t* req_to_token;     // [MAX_BATCH, req_stride] (canonical SWA/C1 slots!)
    const int32_t* req_to_c2;        // [MAX_BATCH, req_stride] (canonical C2 slots!)
    int32_t* commit_loc_out;         // [B * W] (canonical slots for winning path, -1 for rejected!)
    int32_t* draft_ids_out;          // [B * draft_block]
    int32_t* draft_pos_out;          // [B * draft_block]
    int32_t* draft_loc_out;          // [B * draft_block]
    int32_t* draft_req_slots_out;    // [B]
    int32_t* draft_anchor_pos_out;   // [B]
    int64_t* markov_anchors_out;     // [B]
    int32_t* burst_step_idx;         // [1]
    int32_t* burst_acc_counts;       // [MAX_BURST_STEPS * B]
    int32_t* burst_acc_tokens;       // [MAX_BURST_STEPS * B * 6] (always stride 6!)
    int32_t* engram_hist_dev;        // [B * 4]
    // KV cache pools to compact directly (40 SWA + 4 comp_kv + 4 idx_k + 3 c2_state_pool)!
    uint8_t* const* swa_kv_ptrs;     // [40] device pointer array of SWA KV pools
    uint8_t* const* comp_kv_ptrs;    // [4] device pointer array: comp_kv_cache[0..2]=C2, [3]=C1
    uint8_t* const* idx_k_ptrs;      // [4] device pointer array: idx_k_cache[0..2]=C2, [3]=C1
    float* const* c2_state_ptrs;     // [3] device pointer array: c2_state_pool[0..2]
    const float* const* c2_scratch_ptrs; // [3] device pointer array: c2_kv_score_tree[0..2] ([B*W, 1024])
    int32_t* ngram_ring;             // optional [B * NGRAM_CAP] recent committed token history per req
    int32_t* ngram_len;              // optional [B] valid token count in ngram_ring
    const int32_t* req_row_start;    // optional [B] ragged tree row start (nullptr -> uniform b * W)
    const int32_t* active_w;         // optional [B] ragged tree row len   (nullptr -> uniform W)
    int64_t kv_page_stride;
    int64_t idx_page_stride;
    int B, W, draft_block, noise_tok, draft_tmp_base, req_stride;
    int kv_page_size, idx_page_size, c2_ring_size, acc_stride;
    const int32_t* verify_swa_loc;   // optional [B * W] (decoupled SWA scratch slots; nullptr -> verify_loc)
    const int32_t* req_swa_ring;     // optional [MAX_BATCH]
    int swa_ring_stride, swa_draft_tmp_base;
};

struct Dsv41GlueTreeBurstAdvanceArgs {
    int32_t* tree_out;               // [B * 4 * pool_w]: per req {tok[pw], parent[pw], depth[pw], prob_or_dslot[pw]}
    const int32_t* draft_anchor_pos; // [B]
    const int64_t* markov_anchors;   // [B]
    const int32_t* draft_req_slots;  // [B]
    int32_t* burst_step_idx;         // [1]
    int32_t* verify_ids;             // [B * W]
    int32_t* verify_pos;             // [B * W]
    int32_t* verify_loc;             // [B * W] (disjoint tree scratch slots!)
    int32_t* verify_req;             // [B * W]
    int32_t* verify_c2_loc;          // [B * W] (packed ((global_par+1)<<24) | slot for odd pos, else 0!)
    int32_t* tree_parent_out;        // [B * W] (-2 => pruned, never accepted!)
    int64_t* tv_cand;                // [B * W] (first child of each node for tv_w8a16 fast path!)
    int32_t* valid_rows_mask_out;    // [4] {M_active_or_-1, mask_lo, mask_hi, 0} GPU-resident MoE active row count/mask
    const int32_t* ngram_ring;       // optional [B * NGRAM_CAP] recent token history for Zero-Cost N-Gram Tree Extension
    const int32_t* ngram_len;        // optional [B] valid token count in ngram_ring
    int32_t* req_row_start_out;      // optional [B] ragged tree global row start (nullptr -> uniform b * W)
    int32_t* active_w_out;           // optional [B] ragged tree active len       (nullptr -> uniform W)
    float prune_thr;                 // ragged tree global min prob threshold (0 => disabled)
    int pool_w;                      // per-request candidate tree stride from markov_tree_k2/k4 (e.g. 8 or 12)
    int B, W, tree_tmp_base, max_tree_acc;
    int32_t* row_base_out = nullptr; // optional [B * W] per-row base offset for ragged tree RAD
    int32_t* verify_swa_loc = nullptr; // optional [B * W] decoupled SWA tree scratch slots
    int swa_tree_tmp_base = 0;
    int _pad_tba = 0;
};
struct Dsv41GlueTreeComputeEngramHashesArgs {
    const int32_t* verify_ids;       // [B * W]
    const int32_t* verify_pos;       // [B * W]
    const int32_t* tree_parent;      // [B * W]
    const int32_t* engram_hist_dev;  // [B * 4]
    const int32_t* eng_token_map;    // [vocab_size]
    const int64_t* eng_multipliers;  // [2 * 4]
    const int64_t* eng_primes;       // [2 * 24]
    const int64_t* eng_offsets;      // [2 * 24]
    int64_t* eng_h0_out;             // [B * W * 24]
    int64_t* eng_h1_out;             // [B * W * 24]
    const int32_t* req_row_start;    // optional [B] ragged tree row start
    const int32_t* active_w;         // optional [B] ragged tree row len
    int B, W, vocab_size, pad_token_id, pad_comp_id, image_token_id;
};
struct Dsv41GlueXgmiAllgatherRadTp8Args {
    int32_t* idx_peers[8];           // [8] gpus_[r].idx_page_indices
    int32_t* cand_peers[8];          // [8] gpus_[r].idx_cand_blocks (or nullptr when cand_cols == 0)
    uint32_t* flg_peers[8];          // [8] dedicated peer-visible 136 uint32_t zero-init flags per rank
    int32_t rank, M, idx_cols, cand_cols;
};

// HSA fence scopes (matches hsa_fence_scope_t without pulling <hsa/hsa.h> into model headers)
static constexpr int DSV41_FENCE_NONE   = 0;
static constexpr int DSV41_FENCE_AGENT  = 1;
static constexpr int DSV41_FENCE_SYSTEM = 2;

// C ABI exported by libdsv41_aql_switch.so (loaded via dlopen or linked directly)
extern "C" {

// Initialize 4-GPU HSA queues, load all 8 HSACO .elf code objects on each GPU,
// resolve all kernel descriptors, and bind `pinned_guard_u32_32` into every loaded
// code object's `_ZN10tile_guardL5g_recE` global symbol!
int dsv41_aql_init_tp(
    int num_gpus,
    const char* aux_fused_elf,
    const char* compress_index_elf,
    const char* fp8_block32_elf,
    const char* mxfp4_moe_elf,
    const char* sparse_attn_elf,
    const char* tv_w8a16_elf,
    const char* markov_draft_elf,
    const char* self_glue_elf,
    void* pinned_guard_u32_32);

int dsv41_aql_init(
    const char* aux_fused_elf,
    const char* compress_index_elf,
    const char* fp8_block32_elf,
    const char* mxfp4_moe_elf,
    const char* sparse_attn_elf,
    const char* tv_w8a16_elf,
    const char* markov_draft_elf,
    const char* self_glue_elf,
    void* pinned_guard_u32_32);

void dsv41_aql_shutdown();
int  dsv41_aql_is_initialized();
int  dsv41_aql_num_gpus();
// Program lifecycle (supports arbitrary cached programs by opaque handle >= 0!):
//   - Create a cached program handle; ops & kernargs live in persistent HBM3e slots.
//   - Zero hipGraph capture, zero warmup pass — ready on the very first step!
int dsv41_aql_prog_create();
void dsv41_aql_prog_destroy(int prog_id);

// Append one kernel dispatch packet to `prog_id` on GPU `g` (0..3).
// For kernels with cov5 hidden args, automatically fills Cov5HiddenArgs at the exact
// compiler-emitted offset queried from AMDGPU metadata / kernel table.
int dsv41_aql_prog_add_op(
    int prog_id, int g, int kid,
    const void* karg_data, int karg_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
    int barrier, int acq_scope, int rel_scope);

// Finalize program (flushes host-staged kernarg batch into HBM3e once per GPU).
int dsv41_aql_prog_finalize(int prog_id);

// Submit `n_steps` back-to-back iterations of `prog_id` across all 4 GPUs asynchronously
// (direct host AQL ring write + single hardware doorbell per GPU; ~3 us total).
int dsv41_aql_prog_launch_async(int prog_id, int n_steps);

// Wait for all 4 GPUs' AQL completion signals (active-wait HSA signal; zero HIP stream sync).
int dsv41_aql_wait();

// Convenience: launch_async + wait, returning wall elapsed ms if non-null.
int dsv41_aql_prog_run(int prog_id, int n_steps, double* out_elapsed_ms);


}  // extern "C"

}  // namespace laminar::dsv41
