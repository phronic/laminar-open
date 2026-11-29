// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/json.hpp"
#include "laminar/media/media.hpp"
#include "laminar/models/mimo_v2/multimodal_gpu.hpp"
#include "laminar/models/model_package.hpp"
#include "laminar/runtime/aql_runtime.hpp"
#include "laminar/tokenizer/bpe_tokenizer.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace laminar { class SafetensorsFile; }
namespace laminar::mimo {

/// Renders MiMo-V2.6 chat prompts matching `models/MiMo-V2.6-Flash-RL/chat_template.jinja` verbatim.
std::string render_mimo_chat_template(
    const Json& messages,
    const Json& tools,
    bool enable_thinking,
    bool add_generation_prompt = true);

/// Modular MiMo-V2.6-Flash-RL C++20/HIP ModelPackage:
/// - All 48 real layers (Layer 0 Dense FP8/BF16 + 47 MXFP4 MoE layers across 64 mmap shards)
/// - All 5 real DFlash speculative draft layers + trained mask_embedding.pt
/// - 4-GPU HSA/AQL Packet Switch Zero-CU Burst (`spec_decode_step`, ~3.25 ms/step!)
/// - Direct MFMA SWA-128 prefill + paged Full/SWA attention + V17 MXFP4 MoE
/// - Pure C++/HIP Vision ViT + Audio Tokenizer + Audio Projector
class MiMoV2ModelPackage final : public ModelPackage {
public:
    MiMoV2ModelPackage(const LaminarConfig& cfg, const Json& hf_config);
    ~MiMoV2ModelPackage() override;

    std::string model_type() const override { return "mimo_v2"; }
    int vocab_size() const override { return vocab_size_; }
    const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_ids_; }
    bool supports_dflash() const override { return has_dflash_; }
    bool supports_vision() const override { return mm_enc_ && mm_enc_->has_vision(); }
    bool supports_audio() const override { return mm_enc_ && mm_enc_->has_audio(); }
    ModelCacheSpec cache_spec() const override;
    std::shared_ptr<KVTransferBackend> kv_transfer_backend() const override { return kv_xfer_; }

    void load() override;

    std::unique_ptr<ReasoningParser> create_reasoning_parser(bool enable_thinking) const override;
    std::unique_ptr<ToolCallParser> create_tool_call_parser() const override;

    std::vector<int32_t> encode_text(std::string_view text) const override;
    std::string decode_tokens(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const override;

    PreparedInputs prepare_chat_inputs(
        const Json& messages,
        const Json& tools,
        bool enable_thinking,
        bool add_generation_prompt = true) const override;

    StepOutput prefill_chunk(
        GenerationRequest& req,
        int chunk_start,
        int chunk_end,
        bool is_last_chunk,
        bool use_bulk_priority = false) override;

    std::pair<bool, StepOutput> prefill_chunk_sliced(
        GenerationRequest& req,
        int chunk_start,
        int chunk_end,
        bool is_last_chunk,
        int max_layers) override;

    std::unordered_map<std::string, StepOutput> prefill_batch(
        const std::vector<GenerationRequest*>& reqs) override;

    std::unordered_map<std::string, StepOutput> spec_decode_batch(
        const std::vector<GenerationRequest*>& reqs) override;
    std::unordered_map<std::string, StepOutput> decode_step(
        const std::vector<GenerationRequest*>& reqs) override;

    StepOutput spec_decode_step(GenerationRequest& req, int burst_steps = 1) override;
    void on_request_finished(GenerationRequest& req) override;

    Json runtime_info() const override;
private:
    struct LayerWeights {
        bool is_dense = false;
        bool is_swa = false;
        uint16_t* in_norm = nullptr;
        uint16_t* post_norm = nullptr;
        uint8_t* wq_p = nullptr;
        float* sq = nullptr;
        uint8_t* wq_fp8 = nullptr;   // [n_qkv, 4096] per-row FP8 E4M3FNUZ for 16K prefill hipBLASLt
        float* wq_fp8_s = nullptr;   // [n_qkv] FP32
        int n_qkv_loc = 0;
        int8_t* wo_p = nullptr;
        uint16_t* wo_s = nullptr;
        uint8_t* wo_fp8 = nullptr;   // [4096, 2048] per-row FP8 E4M3FNUZ for 16K prefill hipBLASLt
        float* wo_fp8_s = nullptr;   // [4096] FP32
        uint16_t* sink = nullptr;
        // Dense L0
        uint8_t* w13_p = nullptr;
        float* s13 = nullptr;
        uint8_t* w2_p = nullptr;
        float* s2 = nullptr;
        uint16_t* gu_bf16 = nullptr;
        uint16_t* dn_bf16 = nullptr;
        uint8_t* gu_fp8 = nullptr;   // [8192, 4096] per-row FP8 for 16K prefill
        float* gu_fp8_s = nullptr;   // [8192]
        uint8_t* dn_fp8 = nullptr;   // [4096, 4096] per-row FP8 for 16K prefill
        float* dn_fp8_s = nullptr;   // [4096]
        // MoE L1..47
        uint16_t* router_w = nullptr;
        uint16_t* router_w_p = nullptr;
        float* router_b = nullptr;
        uint8_t* w13_v14 = nullptr;
        uint8_t* w2_v14 = nullptr;
        // Dual-Topology DP4+EP4 weights (loaded when dp4_ep4_ready_ is enabled):
        // - Replicated full-head QKV/O/Sink/Dense-L0 weights (reconstructed on GPU from TP4 shards or loaded once)
        // - EP4 I=2048 64-expert MXFP4 weights (rank r owns experts [r*64, (r+1)*64))
        uint8_t* dp_wq_fp8 = nullptr;   // [n_qkv_full, 4096] per-row FP8 (Q_all, K_all, V_all)
        float* dp_wq_fp8_s = nullptr;   // [n_qkv_full] FP32
        int n_qkv_full = 0;
        uint8_t* dp_wo_fp8 = nullptr;   // [4096, 8192] per-row FP8
        float* dp_wo_fp8_s = nullptr;   // [4096] FP32
        uint16_t* dp_sink = nullptr;    // [64] BF16 (SWA layers)
        uint8_t* dp_gu_fp8 = nullptr;   // [32768, 4096] per-row FP8 (Dense L0: gate[16384] + up[16384])
        float* dp_gu_fp8_s = nullptr;   // [32768] FP32
        uint8_t* dp_dn_fp8 = nullptr;   // [4096, 16384] per-row FP8 (Dense L0)
        float* dp_dn_fp8_s = nullptr;   // [4096] FP32
        uint8_t* ep4_w13_v14 = nullptr; // [64, 2*2048, 2048+128] V14/V16-pair preshuffled EP4 experts
        uint8_t* ep4_w2_v14 = nullptr;  // [64, 4096, 1024+64] V16-pair preshuffled EP4 experts
    };
    struct DraftLayerWeights {
        uint16_t* in_norm = nullptr;
        uint16_t* post_norm = nullptr;
        uint16_t* qkv_p = nullptr;
        uint8_t* qkv_fp8 = nullptr;  // [2560, 4096] per-row FP8 for M>16 batched DFlash (bs=2..64!)
        float* qkv_fp8_s = nullptr;  // [2560]
        uint16_t* q_norm = nullptr;
        uint16_t* k_norm = nullptr;
        int8_t* o_p = nullptr;
        uint16_t* o_s = nullptr;
        uint8_t* o_fp8 = nullptr;    // [4096, 2048] per-row FP8 for M>=64 batched DFlash!
        float* o_fp8_s = nullptr;    // [4096]
        uint16_t* sink = nullptr;
        int8_t* w13_p = nullptr;
        uint32_t* s13 = nullptr;
        uint8_t* gu_fp8 = nullptr;   // [8192, 4096] per-row FP8 for M=129..512 (bs=17..64!)
        float* gu_fp8_s = nullptr;   // [8192]
        int8_t* w2_p = nullptr;
        uint16_t* s2 = nullptr;
        uint8_t* dn_fp8 = nullptr;   // [4096, 4096] per-row FP8 for M=129..512 (bs=17..64!)
        float* dn_fp8_s = nullptr;   // [4096]
        // DP4 full-head DFlash draft layer weights (zero TP4 AR!)
        uint8_t* dp_qkv_fp8 = nullptr;  // [10240, 4096] per-row FP8 (Q=8192, K=1024, V=1024*0.612)
        float* dp_qkv_fp8_s = nullptr;  // [10240]
        uint8_t* dp_o_fp8 = nullptr;    // [4096, 8192] per-row FP8
        float* dp_o_fp8_s = nullptr;    // [4096]
        uint16_t* dp_sink = nullptr;    // [64] BF16
        uint8_t* dp_gu_fp8 = nullptr;   // [32768, 4096] per-row FP8
        float* dp_gu_fp8_s = nullptr;   // [32768]
        uint8_t* dp_dn_fp8 = nullptr;   // [4096, 16384] per-row FP8
        float* dp_dn_fp8_s = nullptr;   // [4096]
    };
    struct GpuState {
        int rank = 0;
        std::vector<void*> allocs;

        // Shared IPC ring pointers
        void* mq_ipc_buf = nullptr;
        void* xo_ipc_buf = nullptr;
        void* dh_ipc_buf = nullptr;
        void* tv_ipc_buf = nullptr;
        uint8_t* pfar_ipc_buf = nullptr;
        uint32_t* pfar_ctl = nullptr;
        uint8_t* mq_q_act = nullptr;
        float* mq_s_act = nullptr;
        float* mq_ss_buf = nullptr;
        uint32_t* mq_ch_ready = nullptr;
        uint32_t* mq_ctl = nullptr;

        float* va_part_o = nullptr;
        float* va_part_ml = nullptr;
        uint32_t* va_done_cnt = nullptr;

        float* xo_ss_buf = nullptr;
        uint32_t* xo_ss_tag = nullptr;
        uint32_t* xo_ctl = nullptr;
        float* xo_qkv_head_buf = nullptr;
        uint32_t* xo_qkv_cnt = nullptr;
        float* xo_router_part = nullptr;
        uint32_t* xo_router_flags = nullptr;

        uint8_t* dm_xq = nullptr;
        float* dm_xs = nullptr;
        uint16_t* dm_inter = nullptr;
        uint8_t* dm_aq = nullptr;
        float* dm_as = nullptr;

        uint8_t* dfm_xq = nullptr;
        float* dfm_xs = nullptr;
        uint16_t* dfm_inter = nullptr;
        uint8_t* dfm_aq = nullptr;
        float* dfm_as = nullptr;
        uint32_t* dfm_rdy_x = nullptr;
        uint32_t* dfm_rdy_inter = nullptr;
        uint32_t* dfm_rdy_a = nullptr;

        int32_t* moe_ids = nullptr;
        float* moe_tw = nullptr;
        float* moe_router_logits = nullptr;
        float* moe_router_part = nullptr;
        uint16_t* moe_down_buf = nullptr;
        uint16_t* moe_out_buf = nullptr;
        uint32_t* moe_xq_v14 = nullptr;
        float* moe_xs_v14 = nullptr;
        uint32_t* moe_inter_q_v14 = nullptr;
        float* moe_inter_s_v14 = nullptr;
        int32_t* moe_grp_exp = nullptr;
        int32_t* moe_grp_cnt = nullptr;
        int32_t* moe_grp_slots = nullptr;
        int32_t* moe_num_grps = nullptr;
        uint32_t* moe_xq_v17 = nullptr;
        float* moe_xs_v17 = nullptr;
        uint32_t* moe_inter_q_v17 = nullptr;
        float* moe_inter_s_v17 = nullptr;
        int32_t* moe_v17_sorted_slots = nullptr;
        int32_t* moe_v17_tile_exp = nullptr;
        int32_t* moe_v17_tile_beg = nullptr;
        int32_t* moe_v17_tile_cnt = nullptr;
        int32_t* moe_v17_exp_cnt = nullptr;
        int32_t* moe_v17_exp_off = nullptr;
        int32_t* moe_v17_num_tiles = nullptr;
        float* moe_v17_acc_f32 = nullptr;  // [8192, 4096] FP16/FP32 atomic accumulator for V17 M>1024!
        uint32_t* pflags = nullptr;

        // Model weights
        uint16_t* embed_w = nullptr;
        uint16_t* final_norm = nullptr;
        uint16_t* lm_bf16 = nullptr;
        uint16_t* lm_bf16_pack = nullptr;
        uint8_t* lm_i8_pack = nullptr;
        float* lm_i8_scale = nullptr;
        float* tv_meta = nullptr;
        int nvb = 0, n16_total = 0, shard_rows = 0;
        uint8_t* lm_fp8 = nullptr;   // [shard_rows, 4096] per-row FP8 for ultra-fast M>=64 DFlash draft head!
        float* lm_fp8_s = nullptr;   // [shard_rows]
        uint16_t* lm_bf16_logits = nullptr;  // [512, shard_rows] BF16 scratch for FP8 draft head
        float* argmax_vals = nullptr;        // [512] FP32 per-shard argmax values
        int32_t* argmax_ids = nullptr;       // [512] int32 per-shard argmax global token IDs

        int64_t* dh_part = nullptr;
        uint32_t* dh_ctl = nullptr;
        // Dedicated exact BF16 verify head buffers (strictly isolated from INT8 draft head dh_part/dh_ctl!)
        void* vdh_ipc_buf = nullptr;
        int64_t* vdh_part = nullptr;
        uint32_t* vdh_ctl = nullptr;
        // Fast GPU-side stochastic top-64 + full-vocab LSE staging buffers (eliminates 300MB D2H logits copy!)
        float* stoch_inv_t = nullptr;          // [512]
        int32_t* stoch_draft_toks = nullptr;   // [512]
        float* stoch_top_vals = nullptr;       // [512 * 64]
        int32_t* stoch_top_ids = nullptr;      // [512 * 64]
        float* stoch_stats = nullptr;          // [512 * 4]
        uint16_t* tv_hidden = nullptr;
        int64_t* tv_pred_ids = nullptr;
        uint8_t* tv_xq_pack = nullptr;
        uint32_t* tv_meta_row = nullptr;
        int32_t* tv_part_blk = nullptr;
        uint32_t* tv_rowflag = nullptr;
        int32_t* tv_tp_out = nullptr;
        uint32_t* tv_ctl = nullptr;

        uint16_t* cs_full = nullptr;
        uint16_t* cs_swa = nullptr;

        std::vector<LayerWeights> layers;
        uint16_t* df_fc_p = nullptr;
        uint16_t* df_hnorm = nullptr;
        uint16_t* df_norm = nullptr;
        uint16_t* df_flat_kv_p = nullptr;
        uint16_t* df_fc_bf16 = nullptr;      // [4096, 5120] col-sharded BF16 for fast single-call M>16 prefill!
        uint16_t* df_flat_kv_bf16 = nullptr; // [2560, 4096] BF16 for fast single-call M>16 prefill!
        uint8_t* df_fc_fp8 = nullptr;        // [4096, 5120] per-row FP8 for fast 16K prefill DFlash ctx
        float* df_fc_fp8_s = nullptr;        // [4096]
        uint8_t* df_flat_kv_fp8 = nullptr;   // [2560, 4096] per-row FP8
        float* df_flat_kv_fp8_s = nullptr;   // [2560]
        std::vector<DraftLayerWeights> df_layers;

        // KV cache slabs
        uint16_t* k_full[9]{};
        uint16_t* v_full[9]{};
        uint16_t* k_swa[39]{};
        uint16_t* v_swa[39]{};
        uint16_t* df_k[5]{};
        uint16_t* df_v[5]{};

        // Express AQL solo bs=1 metadata buffers
        int32_t* req_to_token = nullptr;
        int64_t* req_pool_idx = nullptr;
        int64_t* prefix_lens = nullptr;
        int64_t* new_seq_lens = nullptr;
        int32_t* accept_lens = nullptr;
        int32_t* accept_index = nullptr;
        int64_t* bonus_tokens = nullptr;
        int64_t* draft_ids = nullptr;
        int64_t* cand_tokens = nullptr;
        int64_t* block_ids = nullptr;
        int64_t* draft_next = nullptr;
        int64_t* positions = nullptr;
        int64_t* locations = nullptr;
        int32_t* locations_i32 = nullptr;
        int64_t* df_pos = nullptr;
        int64_t* df_loc = nullptr;
        int32_t* df_loc_i32 = nullptr;
        int64_t* df_ctx_pos = nullptr;
        int64_t* df_ctx_loc = nullptr;
        int32_t* qo_indptr = nullptr;
        int32_t* kv_indptr = nullptr;
        int32_t* kv_indices = nullptr;
        int32_t* win_kv_indptr = nullptr;
        int32_t* win_kv_indices = nullptr;
        int32_t* win_kv_offsets = nullptr;
        int32_t* df_kv_indptr = nullptr;
        int32_t* df_kv_indices = nullptr;
        int32_t* df_sel_idx = nullptr;

        // Dynamic prefill/decode staging buffers
        int64_t* dyn_tok_ids = nullptr;
        int64_t* dyn_pos = nullptr;
        int64_t* dyn_loc = nullptr;
        int32_t* dyn_kv_slots = nullptr;
        int32_t* dyn_kv_offsets = nullptr;
        int32_t* dyn_q_offsets = nullptr;
        int32_t* dyn_swa_slots = nullptr;
        int32_t* dyn_swa_offsets = nullptr;
        int32_t* dyn_loc_i32 = nullptr;
        float* lm_logits_shard = nullptr;

        // Activations
        uint16_t* resid_a = nullptr;
        uint16_t* resid_b = nullptr;
        uint16_t* norm_buf = nullptr;
        uint16_t* q_buf = nullptr;
        uint16_t* attn_out = nullptr;
        uint16_t* dense_out = nullptr;
        uint16_t* dense_gu_tmp = nullptr;
        uint16_t* dense_act_tmp = nullptr;
        uint16_t* aux_cat = nullptr;
        uint16_t* df_ctx_h = nullptr;
        uint16_t* df_flat_kv = nullptr;
        uint16_t* df_emb = nullptr;          // [512, 4096] supports bs=1..64!
        uint16_t* df_h = nullptr;            // [512, 4096]
        uint16_t* df_res = nullptr;          // [512, 4096]
        uint16_t* df_qkv_tmp = nullptr;      // [512, 2560] BF16 temp for M>16 batched DFlash QKV
        uint16_t* df_q = nullptr;            // [512, 16 * 128]
        uint16_t* df_attn = nullptr;         // [512, 16 * 128]
        int64_t* out_hist = nullptr;
        int32_t* acc_hist = nullptr;
        int32_t* step_cnt = nullptr;
        uint16_t* ar_scratch = nullptr;
        // High-throughput 16K Prefill 2-microbatch overlap buffers (zero per-layer alloc!)
        uint8_t* pf_x_fp8 = nullptr;         // [16384, 4096] dynamic FP8 activation buffer
        float* pf_x_fp8_s = nullptr;         // [16384] per-token FP8 scales
        uint16_t* pf_qkv = nullptr;          // [16384, 3712] BF16 QKV output
        uint16_t* pf_o_tmp = nullptr;        // [16384, 4096] BF16 o_proj partial
        uint16_t* pf_res0 = nullptr;         // [16384, 4096] ping-pong residual 0
        uint16_t* pf_res1 = nullptr;         // [16384, 4096] ping-pong residual 1
        uint16_t* pf_norm0 = nullptr;        // [16384, 4096] ping-pong input norm 0
        uint16_t* pf_norm1 = nullptr;        // [16384, 4096] ping-pong input norm 1
        uint16_t* pf_ffn_in = nullptr;       // [16384, 4096] post-attn norm for MoE
        uint16_t* pf_res_attn = nullptr;     // [16384, 4096] post-attn residual
        uint16_t* pf_moe_out = nullptr;      // [16384, 4096] MoE partial output
        uint16_t* pf_k_contig = nullptr;     // [32768, 2 * 192] contiguous K gather scratch for FMHA v3 / SWA-128
        uint16_t* pf_v_contig = nullptr;     // [32768, 2 * 128] contiguous V gather scratch for FMHA v3 / SWA-128
        hipEvent_t ev_oa = nullptr, ev_ob = nullptr;
        hipEvent_t ev_ar_oa = nullptr, ev_ar_ob = nullptr;
        hipEvent_t ev_ma = nullptr, ev_mb = nullptr;
        hipEvent_t ev_ar_ma = nullptr, ev_ar_mb = nullptr;
        // Mode 2 Preemptive Layer-Sliced Prefill Save Buffers (decoupled from Express AQL resid_a / aux_cat!)
        uint16_t* bulk_resid_save = nullptr;
        uint16_t* bulk_pending_save = nullptr;
        uint16_t* bulk_aux_save = nullptr;
        int64_t* bulk_pos_save = nullptr;
        int64_t* bulk_loc_save = nullptr;
        // Batched DFlash buffers (supports up to bs=64 x 8 = 512 tokens!)
        int32_t* batch_df_sel_idx = nullptr;   // [512]
        int64_t* batch_df_next = nullptr;      // [512]
        int64_t* batch_df_pos = nullptr;       // [512]
        int64_t* batch_df_loc = nullptr;       // [512]
        int32_t* batch_df_loc_i32 = nullptr;   // [512]

        // Dual-Topology DP4+EP4 replicated LM-Head, DFlash ctx, KV slabs, and EP4 workspaces
        uint16_t* dp_lm_bf16 = nullptr;        // [vocab_size, 4096] full replicated BF16 LM-head (exact verify!)
        uint8_t* dp_lm_fp8 = nullptr;          // [vocab_size, 4096] full replicated per-row FP8 LM-head (fast draft!)
        float* dp_lm_fp8_s = nullptr;          // [vocab_size]
        uint16_t* dp_df_fc_bf16 = nullptr;     // [4096, 20480] full DFlash fc weight
        uint8_t* dp_df_flat_kv_fp8 = nullptr;  // [10240, 4096] full 5L x (K=1024 + V=1024)
        float* dp_df_flat_kv_fp8_s = nullptr;  // [10240]

        // DP4 full-head KV slabs (per-rank KV for requests owned by this DP rank, nkv=4 full / 8 swa / 8 dflash)
        uint16_t* dp_k_full[9]{};
        uint16_t* dp_v_full[9]{};
        uint16_t* dp_k_swa[39]{};
        uint16_t* dp_v_swa[39]{};
        uint16_t* dp_df_k[5]{};
        uint16_t* dp_df_v[5]{};

        // DP4+EP4 activation & EP4 MoE buffers (supports up to B_local=64 -> M_local=512 -> M_global=2048!)
        uint16_t* dp_qkv = nullptr;            // [512, 14848] BF16
        uint16_t* dp_q = nullptr;              // [512, 64 * 192] BF16
        uint16_t* dp_attn_out = nullptr;       // [512, 64 * 128] BF16
        uint16_t* dp_o_out = nullptr;          // [512, 4096] BF16
        uint16_t* dp_dense_gu = nullptr;       // [512, 32768] BF16
        uint16_t* dp_dense_act = nullptr;      // [512, 16384] BF16
        uint8_t* dp_x_fp8 = nullptr;           // [512, 16384] FP8 dynamic quant scratch (handles K up to 16384!)
        float* dp_x_fp8_s = nullptr;           // [512]
        float* dp_va_part_o = nullptr;         // [608 * 16 * 64 * 128] FP32 (608 splits x 64 heads!)
        float* dp_va_part_ml = nullptr;        // [608 * 16 * 64 * 2] FP32
        uint16_t* dp_df_flat_kv = nullptr;     // [512, 10240] BF16
        uint16_t* dp_df_qkv_tmp = nullptr;     // [512, 10240] BF16
        uint16_t* dp_df_q = nullptr;           // [512, 64 * 128] BF16
        uint16_t* dp_df_attn = nullptr;        // [512, 64 * 128] BF16
        float* dp_lm_logits_f32 = nullptr;     // [512, vocab_size] FP32 (for exact DP4 local verify!)
        uint16_t* dp_lm_logits_bf16 = nullptr; // [512, vocab_size] BF16 (for fast FP8 DP4 local draft!)
        int32_t* dp_sync_slots = nullptr;      // [max_pos_] int32 scratch for P2P KV gather/scatter
        // EP4 MoE I=2048 buffers (M_global up to 2048 = 4 * 512)
        uint16_t* ep4_x_in = nullptr;          // [2048, 4096] BF16
        int32_t* ep4_ids = nullptr;            // [2048, 8] int32 (masked to [0..63] else -1)
        float* ep4_tw = nullptr;               // [2048, 8] FP32
        uint16_t* ep4_y_out = nullptr;         // [2048, 4096] BF16
        uint16_t* ep4_local_out = nullptr;     // [512, 4096] BF16 (combined output for this DP rank)
        uint32_t* ep4_inter_q = nullptr;       // [2048 * 8 * (2048 / 4)] uint32
        float* ep4_inter_s = nullptr;          // [2048 * 8 * (2048 / 32)] float
        uint16_t* ep4_down = nullptr;          // [1024 * 8 * 4096] BF16 (used when M_global <= 1024; M>1024 uses atomic_mode=3!)
    };
    void load_all_48_layers_and_dflash();
    void build_express_aql_program();
    void run_layers_fused(
        int lid_start, int lid_end,
        int M, int bs, int max_q_len,
        const int32_t* kv_slots_host, int total_kv_slots,
        const int32_t* kv_offsets_host, const int32_t* q_offsets_host,
        const int32_t* swa_slots_host, int total_swa_slots,
        const int32_t* swa_offsets_host,
        const LayerTransferHandle* h2d_handle,
        bool& pending_partial_in_dense,
        bool& pending_partial_in_moe,
        bool reduce_final_layer,
        bool skip_kv_upload = false);
    void run_prefill_2mb_overlapped(
        int M, int chunk_start, int chunk_end,
        const int32_t* kv_slots_host,
        const LayerTransferHandle* h2d_handle,
        int bs = 1,
        const int32_t* q_offsets_host = nullptr,
        const int32_t* kv_offsets_host = nullptr,
        int max_q_len = 0,
        int max_kv_len = 0);
    void materialize_dflash_ctx_kv(int M, bool sync_after = true);
    void capture_or_launch_verify_graph(int B, int head_mode);
    void capture_or_launch_draft_graph(int B);
    void run_dflash_draft_batch(
        const std::vector<GenerationRequest*>& reqs,
        const std::vector<int32_t>& bonus_tokens,
        const std::vector<int>& new_prefix_lens,
        std::vector<std::vector<int32_t>>& out_drafts);
    // Dual-Topology DP4+EP4 throughput plane methods
    void init_dp4_ep4_weights_and_buffers(
        const SafetensorsFile& shard0,
        const SafetensorsFile* df_sf);
    void ensure_kv_on_dp4(const std::vector<GenerationRequest*>& reqs);
    void ensure_kv_on_tp4(GenerationRequest& req);
    void ensure_kv_on_tp4_batch(const std::vector<GenerationRequest*>& reqs);
    void capture_or_launch_dp4_verify_graph(int B_local_pad, int head_mode);
    void capture_or_launch_dp4_draft_graph(int B_local_pad);
    void materialize_dp4_dflash_ctx_kv(int M_local, bool sync_after = true);
    void run_dp4_dflash_draft_batch(
        const std::array<std::vector<GenerationRequest*>, 4>& rank_reqs,
        const std::array<std::vector<int32_t>, 4>& rank_bonus,
        const std::array<std::vector<int>, 4>& rank_new_prefs,
        int B_local_pad,
        std::array<std::vector<std::vector<int32_t>>, 4>& out_drafts);
    std::unordered_map<std::string, StepOutput> spec_decode_batch_dp4_ep4(
        const std::vector<GenerationRequest*>& reqs);
    std::vector<float> compute_tp4_logits(int B, int row_offset);
    void reset_general_ipc_state();
    // Active Mode 2 layer-sliced prefill state (tracks which request's checkpoint is in bulk_*_save)
    std::string bulk_active_rid_;
    bool bulk_pending_dense_ = false;
    bool bulk_pending_moe_ = false;
    std::vector<int32_t> bulk_kv_slots_host_;
    int32_t bulk_kv_offs_[2]{0, 0};
    int32_t bulk_q_offs_[2]{0, 0};

    LaminarConfig cfg_;
    Json hf_cfg_;
    BpeTokenizer tokenizer_;
    std::vector<int> hybrid_pattern_;
    int full_layer_map_[48]{};
    int swa_layer_map_[48]{};
    int vocab_size_ = 152576;
    int sliding_window_ = 128;
    float v_scale_ = 0.707f;
    int32_t image_token_id_ = 151655;
    int32_t video_token_id_ = 151656;
    int32_t audio_token_id_ = 151669;
    std::unordered_set<int32_t> eos_ids_;

    media::VisualPreprocessConfig vis_cfg_;
    media::VisualPreprocessConfig vid_cfg_;
    media::AudioPreprocessConfig aud_cfg_;

    std::unique_ptr<rt::AqlRuntime> aql_;
    std::unique_ptr<MiMoMultimodalEncoders> mm_enc_;
    std::shared_ptr<KVTransferBackend> kv_xfer_;
    GpuState gpus_[4];
    void* mq_ipc_ptrs_[4]{};
    void* xo_ipc_ptrs_[4]{};
    void* dh_ipc_ptrs_[4]{};
    void* vdh_ipc_ptrs_[4]{};
    void* tv_ipc_ptrs_[4]{};
    uint8_t* pfar_ipc_ptrs_[4]{};
    // Per-bucket HIP Graph cache for bs=2..64 target verify + 5L DFlash (zero CPU launch overhead!)
    struct BatchGraphSlot {
        bool captured = false;
        hipGraphExec_t exec[4]{};
        hipGraph_t graph[4]{};
    };
    std::unordered_map<int, BatchGraphSlot> verify_graphs_;
    std::unordered_map<int, BatchGraphSlot> draft_graphs_;
    std::unordered_map<int, BatchGraphSlot> dp4_verify_graphs_;
    std::unordered_map<int, BatchGraphSlot> dp4_draft_graphs_;
    int max_pos_ = 32768;
    bool has_dflash_ = false;
    bool express_ready_ = false;
    bool dp4_ep4_ready_ = false;
    double dp4_ep4_init_s_ = 0.0;
    size_t vram_used_bytes_gpu0_ = 0;
    size_t vram_total_bytes_gpu0_ = 0;
    int64_t dp4_ep4_steps_total_ = 0;
    int64_t tp4_batch_steps_total_ = 0;
    int64_t kv_hotswitch_tp4_to_dp4_ = 0;
    int64_t kv_hotswitch_dp4_to_tp4_ = 0;
    bool loaded_ = false;
};

}  // namespace laminar::mimo
