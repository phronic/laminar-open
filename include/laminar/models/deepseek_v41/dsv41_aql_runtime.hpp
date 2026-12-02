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

static constexpr int DSV41_AQL_MAX_GPUS = 4;
static constexpr int DSV41_AQL_MAX_BURST_STEPS = 8;
static constexpr int DSV41_AQL_MAX_BATCH = 8;        // max B for W=6 (M <= 48)
static constexpr int DSV41_AQL_MAX_VERIFY_ROWS = 48; // B * 6 <= 48
static constexpr int DSV41_AQL_DRAFT_BLOCK = 5;
static constexpr int DSV41_AQL_VERIFY_W = 6;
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

    // 7. dsv41_markov_draft.elf
    DK_MARKOV_BF16_GREEDY_NOSTORE_S1,
    DK_MARKOV_BF16_GREEDY_STORE_S1,
    DK_MARKOV_BF16_SAMP_NOSTORE_S1,
    DK_MARKOV_BF16_SAMP_STORE_S1,
    DK_MARKOV_BF16_GREEDY_NOSTORE_SM,
    DK_MARKOV_BF16_GREEDY_STORE_SM,
    DK_MARKOV_BF16_SAMP_NOSTORE_SM,
    DK_MARKOV_BF16_SAMP_STORE_SM,

    // 8. dsv41_aql_switch.elf (GPU-resident glue kernels)
    DK_GLUE_BUILD_SWA_IDX,
    DK_GLUE_BUILD_COMP_IDX_SHORT,
    DK_GLUE_BUILD_DSPARK_DRAFT_SWA_IDX,
    DK_GLUE_MHC_STREAM_MEAN_CAT3,
    DK_GLUE_GREEDY_VERIFY_BRIDGE_DIRECT,
    DK_GLUE_BURST_STEP_ADVANCE,
    DK_GLUE_COMPUTE_ENGRAM_HASHES,

    DK_KERNEL_COUNT
};

// Glue kernel parameter structs (all passed by_value at offset 0 -> zero hidden args!).
struct Dsv41GlueBuildSwaIdxArgs {
    const int32_t* req_slots;
    const int32_t* positions;
    const int32_t* req_to_token;
    int32_t* out_indices;
    int M, K1, window_size, req_stride;
};

struct Dsv41GlueBuildCompIdxShortArgs {
    const int32_t* req_slots;
    const int32_t* positions;
    const int32_t* req_to_token;
    int32_t* out_indices;
    int M, topk, ratio, req_stride;
};

struct Dsv41GlueBuildDraftSwaIdxArgs {
    const int32_t* req_slots;
    const int32_t* anchor_pos;
    const int32_t* draft_slots;
    const int32_t* req_to_token;
    int32_t* out_indices;
    int B, block_size, K1, window_size, req_stride;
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
    int32_t* burst_anchor_pos_hist;  // [MAX_BURST_STEPS * B]
    int32_t* engram_hist_dev;        // [B * 4] oldest-first 3 preds + pad (updated in-place when non-null)
    int B, W, draft_block, noise_tok, draft_tmp_base, _pad;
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
    int B, W, draft_block, req_stride;
    int vocab_size, pad_token_id, pad_comp_id, image_token_id;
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
    int B, W, vocab_size, pad_token_id, pad_comp_id, image_token_id;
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

// Non-blocking poll (returns 1 if all 4 GPUs done, 0 if in flight).
int dsv41_aql_is_done();

// Return the number of ops compiled into `prog_id` on GPU 0 (for diagnostics/telemetry).
int dsv41_aql_prog_num_ops(int prog_id);

}  // extern "C"

}  // namespace laminar::dsv41
