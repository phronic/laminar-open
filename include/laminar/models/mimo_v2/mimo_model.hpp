// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/json.hpp"
#include "laminar/media/media.hpp"
#include "laminar/models/mimo_v2/mimo_gpu_ops.hpp"
#include "laminar/models/mimo_v2/mimo_runtime.hpp"
#include "laminar/models/mimo_v2/multimodal_gpu.hpp"
#include "laminar/models/model_package.hpp"
#include "laminar/runtime/gpu_ops.hpp"
#include "laminar/runtime/lam_cache.hpp"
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

/// Adaptive speculation length selector: chooses block_size = 1 + K in {4, 5, 6, 8, 16}
/// given batch size B, config overrides, and live rolling acceptance EMA.
int select_adaptive_block_size(
    int batch_size,
    bool adaptive_enabled,
    int fixed_block_size,
    double avg_accept_ema,
    bool is_solo_aql,
    const std::string& solo_m16_mode);

/// Pure CPU greedy/chain verify walk for arbitrary block_size (1..16).
/// Returns accepted tokens (1..block_size).
std::vector<int32_t> walk_greedy_spec_chain(
    const int32_t* pred_ids,
    const int32_t* draft_cands,
    int block_size,
    bool has_draft);

/// Modular MiMo-V2.6-Flash-RL C++20/HIP ModelPackage:
/// - All 48 real layers (Layer 0 Dense FP8/BF16 + 47 MXFP4 MoE layers across 64 mmap shards)
/// - All 5 real DFlash speculative draft layers + trained mask_embedding.pt
/// - 4-/8-GPU HSA/AQL Packet Switch Zero-CU Burst (`spec_decode_step`, ~3.25 ms/step!)
/// - Direct MFMA SWA-128 prefill + paged Full/SWA attention + V17 MXFP4 MoE
/// - Pure C++/HIP Vision ViT + Audio Tokenizer + Audio Projector
class MiMoV2ModelPackage final : public ModelPackage {
public:
    MiMoV2ModelPackage(const LaminarConfig& cfg, const Json& hf_config);
    ~MiMoV2ModelPackage() override;

    std::string model_type() const override { return "mimo_v2"; }
    std::string hf_architecture() const override { return "MiMoV2ForCausalLM"; }
    int vocab_size() const override { return vocab_size_; }
    const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_ids_; }
    int num_layers() const override { return 48; }
    int hidden_size() const override { return 4096; }
    int max_position_embeddings() const override { return max_pos_; }
    ModelTopologySpec topology_spec() const override {
        return ModelTopologySpec{
            /*supported_tp_sizes=*/{4, 8},
            /*fits_on_4_gpus=*/true,
            /*min_vram_gb_total=*/360,
            /*supports_dp_ep_hotswitch=*/true,
            /*tp4_unavailable_reason=*/"",
        };
    }
    EngineCapabilities capabilities() const override;
    SpatialPartitionPlan spatial_plan() const override;
    bool supports_speculative() const override { return has_dflash_; }
    bool supports_piggyback() const override { return has_dflash_; }
    bool supports_vision() const override { return mm_enc_ && mm_enc_->has_vision(); }
    bool supports_audio() const override { return mm_enc_ && mm_enc_->has_audio(); }
    ModelCacheSpec cache_spec() const override;
    int effective_kv_pool_tokens() const override { return cfg_.kv_pool_tokens; }
    int effective_state_pool_slots() const override { return swa_ring_num_rings_; }
    std::shared_ptr<StateTransferBackend> state_transfer_backend() const override { return swa_state_xfer_; }

    void load() override;
    void pack_cache(const std::string& cache_dir) override;

    std::string default_reasoning_parser() const override { return "think_tag"; }
    std::string default_tool_call_parser() const override { return "mimo_xml"; }

    std::vector<int32_t> encode_text(std::string_view text) const override;
    std::string decode_tokens(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const override;
    std::vector<std::string> encoded_vocab() const override { return tokenizer_.encoded_vocab(); }
    bool vocab_is_byte_level() const override { return true; }
    std::string token_bytes(int32_t id) const override { return tokenizer_.id_to_raw_bytes(id); }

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
        int max_layers,
        ExecutionLane lane = ExecutionLane::FullChip,
        bool enable_phase_gate = false) override;

    bool is_bulk_slice_running() const override;
    void sync_bulk_slice() override;

    std::unordered_map<std::string, StepOutput> prefill_batch(
        const std::vector<GenerationRequest*>& reqs) override;

    std::unordered_map<std::string, StepOutput> spec_decode_batch(
        const std::vector<GenerationRequest*>& reqs) override;
    std::unordered_map<std::string, StepOutput> spec_decode_batch_burst(
        const std::vector<GenerationRequest*>& reqs, int burst_steps) override;
    bool spec_decode_batch_launch_async(
        const std::vector<GenerationRequest*>& reqs, int burst_steps,
        const ElasticSpecPlan* elastic_plan = nullptr,
        ExecutionLane lane = ExecutionLane::FullChip) override;
    std::unordered_map<std::string, StepOutput> spec_decode_batch_collect_async() override;
    bool spec_decode_batch_continue_async(int burst_steps) override;
    bool has_inflight_batch() const override { return inflight_batch_.active; }
    bool supports_gpu_resident_batch(const std::vector<GenerationRequest*>& reqs) const override;
    std::unordered_map<std::string, StepOutput> spec_decode_and_prefill_batch(
        const std::vector<GenerationRequest*>& decode_reqs,
        const std::vector<PiggybackPrefillItem>& prefill_items) override;
    std::unordered_map<std::string, StepOutput> decode_step(
        const std::vector<GenerationRequest*>& reqs) override;

    StepOutput spec_decode_step(
        GenerationRequest& req, int burst_steps = 1,
        ExecutionLane lane = ExecutionLane::FullChip) override;
    void on_request_finished(GenerationRequest& req) override;
    void on_requests_finished(const std::vector<GenerationRequest*>& reqs) override;

    Json runtime_info() const override;
private:
    static constexpr int kMaxGpus = 8;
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
        uint8_t* wo_fp8 = nullptr;   // [4096, o_proj_k_tp] per-row FP8 E4M3FNUZ for 16K prefill hipBLASLt
        float* wo_fp8_s = nullptr;   // [4096] FP32
        uint16_t* sink = nullptr;
        // Dense L0
        uint8_t* w13_p = nullptr;
        float* s13 = nullptr;
        uint8_t* w2_p = nullptr;
        float* s2 = nullptr;
        uint8_t* gu_fp8 = nullptr;   // [2*dense_inter_tp, 4096] per-row FP8 for 16K prefill
        float* gu_fp8_s = nullptr;   // [2*dense_inter_tp]
        uint8_t* dn_fp8 = nullptr;   // [4096, dense_inter_tp] per-row FP8 for 16K prefill
        float* dn_fp8_s = nullptr;   // [4096]
        // MoE L1..47
        uint16_t* router_w = nullptr;
        uint16_t* router_w_p = nullptr;
        float* router_b = nullptr;
        uint8_t* w13_v14 = nullptr;
        uint8_t* w2_v14 = nullptr;
        // Dual-Topology DP4+EP4 weights (loaded when dp4_ep4_ready_ is enabled):
        // - Replicated full-head QKV/O/Sink/Dense-L0 weights (reconstructed on GPU from TP4 shards or loaded once)
        // - EP I=2048 MXFP4 weights, contiguous 256 / tp_size experts per rank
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
        uint8_t* ep4_w13_v14 = nullptr; // [ep_experts_per_rank, 2*2048, 2048+128] V14/V16-pair preshuffled EP4 experts
        uint8_t* ep4_w2_v14 = nullptr;  // [ep_experts_per_rank, 4096, 1024+64] V16-pair preshuffled EP4 experts
    };
    struct DraftLayerWeights {
        uint16_t* in_norm = nullptr;
        uint16_t* post_norm = nullptr;
        uint16_t* qkv_p = nullptr;
        uint8_t* qkv_fp8 = nullptr;  // [df_qkv_n_tp, 4096] per-row FP8 for M>16 batched DFlash (bs=2..64!)
        float* qkv_fp8_s = nullptr;  // [df_qkv_n_tp]
        uint16_t* q_norm = nullptr;
        uint16_t* k_norm = nullptr;
        int8_t* o_p = nullptr;
        uint16_t* o_s = nullptr;
        uint8_t* o_fp8 = nullptr;    // [4096, o_proj_k_tp] per-row FP8 for M>=64 batched DFlash!
        float* o_fp8_s = nullptr;    // [4096]
        uint16_t* sink = nullptr;
        int8_t* w13_p = nullptr;
        uint32_t* s13 = nullptr;
        uint8_t* gu_fp8 = nullptr;   // [2*dense_inter_tp, 4096] per-row FP8 for M=129..512 (bs=17..64!)
        float* gu_fp8_s = nullptr;   // [2*dense_inter_tp]
        int8_t* w2_p = nullptr;
        uint16_t* s2 = nullptr;
        uint8_t* dn_fp8 = nullptr;   // [4096, dense_inter_tp] per-row FP8 for M=129..512 (bs=17..64!)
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
        void* weight_arena = nullptr;
        size_t weight_arena_bytes = 0;

        // Shared IPC ring pointers
        void* mq_ipc_buf = nullptr;
        void* xo_ipc_buf = nullptr;
        void* dh_ipc_buf = nullptr;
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
        uint32_t* moe_xq_v17_b = nullptr;  // second microbatch blk128 FP8-eo buffer for 2-MB overlap
        float* moe_xs_v17_b = nullptr;
        uint32_t* moe_inter_q_v17 = nullptr;
        float* moe_inter_s_v17 = nullptr;
        int32_t* moe_v17_sorted_slots = nullptr;
        int32_t* moe_v17_tile_exp = nullptr;
        int32_t* moe_v17_tile_beg = nullptr;
        int32_t* moe_v17_tile_cnt = nullptr;
        int32_t* moe_v17_exp_cnt = nullptr;
        int32_t* moe_v17_exp_off = nullptr;
        int32_t* moe_v17_num_tiles = nullptr;
        float* moe_v17_acc_f32 = nullptr;   // [8192, 4096] FP16/FP32 atomic accumulator (MB-A / full-M)
        float* moe_v17_acc_f32_b = nullptr; // [8192, 4096] second FP16 atomic accumulator for 2-MB overlap
        // Dedicated SpatialBulk MoE & DFlash ctx scratch (isolated from TP4 bs=2..32 Mega-Graph!)
        int32_t* bulk_moe_ids = nullptr;
        float* bulk_moe_tw = nullptr;
        float* bulk_moe_router_part = nullptr;
        uint32_t* bulk_moe_xq_v17 = nullptr;
        float* bulk_moe_xs_v17 = nullptr;
        uint32_t* bulk_moe_inter_q_v17 = nullptr;
        float* bulk_moe_inter_s_v17 = nullptr;
        int32_t* bulk_moe_sorted_slots = nullptr;
        int32_t* bulk_moe_tile_exp = nullptr;
        int32_t* bulk_moe_tile_beg = nullptr;
        int32_t* bulk_moe_tile_cnt = nullptr;
        int32_t* bulk_moe_exp_cnt = nullptr;
        int32_t* bulk_moe_exp_off = nullptr;
        int32_t* bulk_moe_num_tiles = nullptr;
        float* bulk_moe_acc_f32 = nullptr;
        uint16_t* bulk_df_flat_kv = nullptr;
        uint32_t* pflags = nullptr;

        // Model weights
        uint16_t* embed_w = nullptr;
        uint16_t* final_norm = nullptr;
        uint16_t* lm_bf16 = nullptr;
        uint16_t* lm_bf16_pack = nullptr;
        uint8_t* lm_i8_pack = nullptr;
        float* lm_i8_scale = nullptr;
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
        // W8A16 Targeted INT8->BF16 bit-exact verify head + L0 DFlash prob pre-trim buffers
        float* lm_tv_meta = nullptr;           // [nvb * 128 * 4] VocabMeta16 (610 KB/GPU, derived from lm_bf16!)
        uint8_t* tv_ipc_buf = nullptr;         // 4 KB/GPU
        uint8_t* tv_xq_pack = nullptr;         // [8 * 4224]
        uint8_t* tv_meta = nullptr;            // [8 * 32] MetaRow
        int32_t* tv_part_blk = nullptr;        // [8 * n_prod * 4]
        uint64_t* tv_tp_out = nullptr;         // [16]
        uint32_t* tv_ctl = nullptr;            // [64]
        int32_t* dflash_valid_rows = nullptr;  // [1] L0 cum_prod_prob pre-trim cap (1..8)
        // Separate INT8 draft head IPC/part/ctl for Express AQL (isolated from BF16 vdh_*!)
        uint8_t* edh_ipc_buf = nullptr;
        int64_t* edh_part = nullptr;
        uint32_t* edh_ctl = nullptr;

        uint16_t* cs_full = nullptr;
        uint16_t* cs_swa = nullptr;
        std::vector<LayerWeights> layers;
        uint16_t* df_fc_p = nullptr;
        uint16_t* df_hnorm = nullptr;
        uint16_t* df_norm = nullptr;
        uint16_t* df_flat_kv_p = nullptr;
        uint16_t* df_fc_bf16 = nullptr;      // [4096, df_fc_k_tp] col-sharded BF16 for fast single-call M>16 prefill!
        uint8_t* df_fc_fp8 = nullptr;        // [4096, df_fc_k_tp] per-row FP8 for fast M>=64 / 16K prefill!
        float* df_fc_fp8_s = nullptr;        // [4096]
        uint8_t* df_flat_kv_fp8 = nullptr;   // [df_flat_kv_n_tp, 4096] per-row FP8
        float* df_flat_kv_fp8_s = nullptr;   // [df_flat_kv_n_tp]
        std::vector<DraftLayerWeights> df_layers;

        // KV cache slabs (void* because target KV may be BF16 uint16_t* or FP8 E4M3FNUZ uint8_t*!)
        void* k_full[9]{};
        void* v_full[9]{};
        void* k_swa[39]{};
        void* v_swa[39]{};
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
        int64_t* swa_locations = nullptr;    // [8] SWA circular ring write locations for Express AQL
        int64_t* swa_ring_base = nullptr;    // [1] ring_slot * swa_ring_stride for Express AQL post-setup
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
        int64_t* draft_next_2 = nullptr;       // [8] stage-2 drafts for chained16
        int64_t* block_ids_2 = nullptr;        // [8] stage-2 block_ids for chained16
        int64_t* df_pos_2 = nullptr;           // [8]
        int64_t* df_loc_2 = nullptr;           // [8]
        int32_t* df_loc_i32_2 = nullptr;       // [8]
        int32_t* df_qo_indptr = nullptr;       // [2] = {0, 8} for chained16 stage1/2 draft attn
        int32_t* df_kv_indptr_2 = nullptr;     // [2] = {0, prefix_len + 7} for chained16 stage2

        // Dynamic prefill/decode staging buffers
        int64_t* dyn_tok_ids = nullptr;
        int64_t* dyn_pos = nullptr;
        int64_t* dyn_loc = nullptr;
        int64_t* dyn_swa_loc = nullptr;      // [MAX_PREFILL_CHUNK] SWA ring write locations (or same as dyn_loc)
        int32_t* dyn_swa_loc_i32 = nullptr;  // [MAX_PREFILL_CHUNK]
        int32_t* pf_contig_idx = nullptr;    // [MAX_PREFILL_CHUNK] target row index in pf_k_contig/pf_v_contig
        int32_t* pf_prefix_slots = nullptr;  // [max_pos_] cached prefix KV slots for partial FP8 gather
        int32_t* pf_prefix_dst = nullptr;    // [max_pos_] target row index in pf_k_contig/pf_v_contig for cached prefix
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
        uint16_t* df_qkv_tmp = nullptr;      // [512, df_qkv_n_tp] BF16 temp for M>16 batched DFlash QKV
        uint16_t* df_q = nullptr;            // [512, nq_tp * 128]
        uint16_t* df_attn = nullptr;         // [512, nq_tp * 128]
        int64_t* out_hist = nullptr;
        int32_t* acc_hist = nullptr;
        int32_t* step_cnt = nullptr;
        // High-throughput 16K Prefill 2-microbatch overlap buffers (zero per-layer alloc!)
        uint8_t* pf_x_fp8 = nullptr;         // [16384, max(H_DIM, df_fc_k_tp)]
        float* pf_x_fp8_s = nullptr;         // [16384] per-token FP8 scales
        uint8_t* pf_norm0_fp8 = nullptr;     // [16384, 4096] ping-pong fused FP8 input norm 0
        float* pf_norm0_fp8_s = nullptr;     // [16384]
        uint8_t* pf_norm1_fp8 = nullptr;     // [16384, 4096] ping-pong fused FP8 input norm 1
        float* pf_norm1_fp8_s = nullptr;     // [16384]
        uint16_t* pf_qkv = nullptr;          // [16384, n_qkv_swa_tp] BF16 QKV output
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
        hipEvent_t ev_bulk_slice_done = nullptr;
        hipEvent_t ev_bulk_phase_a_done = nullptr;
        // Dedicated Zero-Save Express Decode buffers (isolated from Bulk Prefill pf_* / dyn_* / aux_cat!)
        // Eliminates ALL bulk_*_save D2D copies on Mode 2 preemption and allows concurrent HIGH/LOW streams.
        uint16_t* exp_resid_a = nullptr;     // [16, 4096]
        uint16_t* exp_resid_b = nullptr;     // [16, 4096]
        uint16_t* exp_norm_buf = nullptr;    // [16, 4096]
        uint16_t* exp_q_buf = nullptr;       // [16, nq_tp * 192]
        uint16_t* exp_attn_out = nullptr;    // [16, nq_tp * 128]
        uint16_t* exp_dense_out = nullptr;   // [16, 4096]
        uint16_t* exp_aux_cat = nullptr;     // [16, 5 * 4096]
        uint16_t* exp_df_ctx_h = nullptr;    // [16, 4096]
        uint16_t* exp_df_flat_kv = nullptr;  // [16, df_flat_kv_n_tp]
        uint16_t* exp_df_emb = nullptr;      // [16, 4096]
        uint16_t* exp_df_h = nullptr;        // [16, 4096]
        uint16_t* exp_df_res = nullptr;      // [16, 4096]
        uint16_t* exp_df_q = nullptr;        // [16, nq_tp * 128]
        uint16_t* exp_df_attn = nullptr;     // [16, nq_tp * 128]
        int32_t* exp_moe_ids = nullptr;      // [16 * 8]
        float* exp_moe_tw = nullptr;         // [16 * 8]
        uint16_t* exp_moe_down_buf = nullptr;// [16 * 8, 4096]
        // Dedicated Bulk Prefill persistent state (isolated from batched spec_decode_batch!)
        uint16_t* bulk_q_buf = nullptr;      // [MAX_PREFILL_CHUNK, nq_tp * 192]
        uint16_t* bulk_attn_out = nullptr;   // [MAX_PREFILL_CHUNK, nq_tp * 128]
        uint16_t* bulk_aux_cat = nullptr;    // [MAX_PREFILL_CHUNK, 5 * 4096]
        int64_t* bulk_tok_ids = nullptr;     // [MAX_PREFILL_CHUNK]
        int64_t* bulk_pos = nullptr;         // [MAX_PREFILL_CHUNK]
        int64_t* bulk_loc = nullptr;         // [MAX_PREFILL_CHUNK]
        int64_t* bulk_swa_loc = nullptr;     // [MAX_PREFILL_CHUNK] SWA ring slots for zero-save bulk prefill!
        int32_t* bulk_kv_slots = nullptr;    // [max_seq_len * 64]
        int32_t* bulk_q_offsets = nullptr;   // [128]
        int32_t* bulk_kv_offsets = nullptr;  // [128]
        uint8_t* bulk_pfar_ipc_buf = nullptr;// Dedicated Bulk Prefill AR IPC ring
        uint32_t* bulk_pfar_ctl = nullptr;   // Dedicated Bulk Prefill AR ctl
        uint8_t* bulk_x_fp8 = nullptr;       // [MAX_PREFILL_CHUNK, max(H_DIM, df_fc_k_tp)]
        float* bulk_x_fp8_s = nullptr;       // [MAX_PREFILL_CHUNK]
        uint16_t* bulk_qkv = nullptr;        // [MAX_PREFILL_CHUNK, n_qkv_swa_tp]
        uint16_t* bulk_o_tmp = nullptr;      // [MAX_PREFILL_CHUNK, 4096]
        uint16_t* bulk_dense_gu_tmp = nullptr;  // [MAX_MOE_V17_ROWS, 2*dense_inter_tp]
        uint16_t* bulk_dense_act_tmp = nullptr; // [MAX_MOE_V17_ROWS, dense_inter_tp]
        // Batched DFlash & Piggyback buffers (supports up to bs=64x8=512 + piggyback up to 1024 total tokens!)
        int32_t* batch_df_sel_idx = nullptr;   // [512]
        int64_t* batch_df_next = nullptr;      // [512]
        int64_t* batch_df_pos = nullptr;       // [512]
        int64_t* batch_df_loc = nullptr;       // [512]
        int32_t* batch_df_loc_i32 = nullptr;   // [512]
        // Persistent GPU-Resident Batched Engine state (bs=1..64, zero per-step H2D page table copies!)
        int32_t* br_req_to_token = nullptr;      // [64, max_pos_] persistent GPU page table
        int32_t* br_prefix_lens = nullptr;       // [64] GPU-resident prefix lengths
        int32_t* br_swa_ring_bases = nullptr;    // [64] SWA ring base per slot (>=0 active ring, -1 monolithic)
        int32_t* br_cand_tokens = nullptr;       // [64, 8] GPU-resident candidate block tokens
        gpu::GpuSamplingParam* br_sp = nullptr;  // [64] GPU-resident sampling params + Philox RNG state
        int32_t* br_active_b = nullptr;          // [1] active real batch size B
        int32_t* br_valid_rows = nullptr;        // [1] Elastic-W compacted active verify rows M_active
        int32_t* br_step_idx = nullptr;          // [1] burst step index 0..MAX_BURST-1
        uint8_t* br_ipc_buf = nullptr;           // xGMI IPC buffer for tp4_verify_reject_advance + tp4_draft_post_advance
        uint32_t* br_ctl = nullptr;              // [64] epoch ctl for br_ipc_buf
        int32_t* br_ring_acc_lens = nullptr;     // [8 * 64] GPU output ring (per DP rank)
        int32_t* br_ring_tokens = nullptr;       // [8 * 64 * 8] GPU output ring (per DP rank)
        int32_t* br_final_drafts = nullptr;      // [64 * 7] GPU final drafts (per DP rank)
        float* br_ep_hist = nullptr;             // [64 * kMaxGpus] online MoE EP-rank affinity histogram
        uint64_t* br_hot_mask = nullptr;         // [64 * 4] online MoE 256-bit hot-expert mask
        hipEvent_t br_done_ev = nullptr;         // Completion event for async shadow streaming
        // GPU-side logit transform buffers (bitmask + sparse penalties + sparse logit_bias -> zero 300MB D2H!)
        gpu::GpuLogitRowTransform* lt_rows = nullptr;  // [1024]
        int32_t* lt_bitmasks = nullptr;                // dynamic [lt_bitmasks_cap]
        size_t lt_bitmasks_cap = 0;
        int32_t* lt_pen_ids = nullptr;                 // dynamic [lt_pen_cap]
        int32_t* lt_pen_cnts = nullptr;                // dynamic [lt_pen_cap]
        size_t lt_pen_cap = 0;
        int32_t* lt_bias_ids = nullptr;                // dynamic [lt_bias_cap]
        float* lt_bias_vals = nullptr;                 // dynamic [lt_bias_cap]
        size_t lt_bias_cap = 0;
        // Piggyback prefill metadata buffers
        int32_t* pb_pf_kv_slots = nullptr;       // [max_seq_len * 16]
        int32_t* pb_pf_q_offsets = nullptr;      // [64]
        int32_t* pb_pf_kv_offsets = nullptr;     // [64]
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
        int32_t* dp_sync_dst_slots = nullptr;  // [max_pos_] int32 scratch for SWA ring <-> DP4 gather/scatter
        // EP MoE I=2048 buffers (M_global up to tp_size * 512)
        uint16_t* ep4_x_in = nullptr;          // [M_global, 4096] BF16
        int32_t* ep4_ids = nullptr;            // [M_global, 8] int32 (masked to rank-local IDs, else -1)
        float* ep4_tw = nullptr;               // [M_global, 8] FP32
        uint16_t* ep4_y_out = nullptr;         // [M_global, 4096] BF16
        uint16_t* ep4_local_out = nullptr;     // [512, 4096] BF16 (combined output for this DP rank)
        uint32_t* ep4_inter_q = nullptr;       // [M_global * 8 * (2048 / 4)] uint32
        float* ep4_inter_s = nullptr;          // [M_global * 8 * (2048 / 32)] float
        uint16_t* ep4_down = nullptr;          // [1024 * 8 * 4096] BF16 (used when M_global <= 1024; larger batches use atomic accumulation)
    };

    void build_weight_arena_layout(rt::LamArenaLayout& layout, bool with_dflash, bool with_dp4_ep4) const;
    void bind_weight_arena_pointers(int r, void* arena_base, const rt::LamArenaLayout& layout, bool with_dflash, bool with_dp4_ep4);
    void allocate_runtime_buffers_and_kv();
    void print_vram_audit(const char* load_mode, double load_sec, double disk_gbs) const;
    void load_all_48_layers_and_dflash();
    void load_weights_from_safetensors(const rt::LamArenaLayout& layout);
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
        const int32_t* swa_slots_host,
        const LayerTransferHandle* h2d_handle,
        int bs = 1,
        const int32_t* q_offsets_host = nullptr,
        const int32_t* kv_offsets_host = nullptr,
        int max_q_len = 0,
        int max_kv_len = 0,
        const int32_t* swa_offsets_host = nullptr,
        const int32_t* pf_contig_idx_host = nullptr,
        const int32_t* pf_prefix_slots_host = nullptr,
        const int32_t* pf_prefix_dst_host = nullptr,
        int pf_prefix_count = 0,
        const int32_t* pf_swa_prefix_slots_host = nullptr,
        const int32_t* pf_swa_prefix_dst_host = nullptr,
        int pf_swa_prefix_count = 0,
        int lid_start = 0,
        int lid_end = 48,
        bool use_bulk_streams = false,
        bool skip_init_upload = false,
        ExecutionLane lane = ExecutionLane::FullChip,
        bool enable_phase_gate = false,
        bool stop_after_phase_a = false,
        bool resume_from_phase_b = false);
    void materialize_dflash_ctx_kv(int M, bool sync_after = true, bool from_bulk = false, int stream_sel = -1);
    int choose_batch_block_size(const std::vector<GenerationRequest*>& reqs) const;
    void capture_or_launch_verify_graph(int B, int block_size, int head_mode);
    void capture_or_launch_draft_graph(int B, int draft_block_size);
    void capture_or_launch_mega_step_graph(int B_pad, int block_size, int head_mode, ExecutionLane lane = ExecutionLane::FullChip);
    void sync_gpu_resident_batch_state(const std::vector<GenerationRequest*>& reqs, const ElasticSpecPlan* elastic_plan = nullptr, ExecutionLane lane = ExecutionLane::FullChip);
    void invalidate_gpu_resident_batch_state();
    void run_dflash_draft_batch(
        const std::vector<GenerationRequest*>& reqs,
        const std::vector<int32_t>& bonus_tokens,
        const std::vector<int>& new_prefix_lens,
        int draft_block_size,
        std::vector<std::vector<int32_t>>& out_drafts);
    void run_dflash_draft_chained16_batch(
        const std::vector<GenerationRequest*>& reqs,
        const std::vector<int32_t>& bonus_tokens,
        const std::vector<int>& new_prefix_lens,
        std::vector<std::vector<int32_t>>& out_drafts);
    // Dual-Topology DP4+EP4 throughput plane methods (including Zero-CPU GPU-Resident DP4 Mega-Graph!)
    void init_dp4_ep4_runtime_buffers();
    void ensure_kv_on_dp4(const std::vector<GenerationRequest*>& reqs);
    void ensure_kv_on_tp4(GenerationRequest& req);
    void ensure_kv_on_tp4_batch(const std::vector<GenerationRequest*>& reqs);
    void capture_or_launch_dp4_verify_graph(int B_local_pad, int head_mode);
    void capture_or_launch_dp4_draft_graph(int B_local_pad);
    void capture_or_launch_dp4_mega_step_graph(int B_local_pad, int block_size, int head_mode);
    void materialize_dp4_dflash_ctx_kv(int M_local, bool sync_after = true);
    void run_dp4_dflash_draft_batch(
        const std::array<std::vector<GenerationRequest*>, kMaxGpus>& rank_reqs,
        const std::array<std::vector<int32_t>, kMaxGpus>& rank_bonus,
        const std::array<std::vector<int>, kMaxGpus>& rank_new_prefs,
        int B_local_pad,
        std::array<std::vector<std::vector<int32_t>>, kMaxGpus>& out_drafts);
    void sync_dp4_resident_batch_state(
        const std::array<std::vector<GenerationRequest*>, kMaxGpus>& rank_reqs,
        const ElasticSpecPlan* elastic_plan,
        const std::unordered_map<const GenerationRequest*, int>& req_to_idx);
    std::unordered_map<std::string, StepOutput> spec_decode_batch_dp4_ep4(
        const std::vector<GenerationRequest*>& reqs);
    std::vector<float> compute_tp4_logits(int B, int row_offset, bool from_bulk = false, int stream_sel = -1);
    /// Zero-D2H-logits GPU-side sampling + grammar bitmask + penalties + logit_bias + exact logprobs!
    struct GpuRowSampleJob {
        GenerationRequest* req = nullptr;
        int block_size = 1;                       // 1 (single token) or W in [2..16] (speculative block)
        int row_start = 0;                        // Starting row index in hidden/logits buffer
        bool has_draft = false;
        const int32_t* draft_cands = nullptr;     // [block_size - 1]
        int generated_base = 0;                   // req->output_token_ids.size() before this step
    };
    void sample_rows_gpu_zero_d2h(
        const std::vector<GpuRowSampleJob>& jobs,
        int total_rows,
        bool compute_lm_head,
        bool from_bulk,
        int stream_sel,
        int dp_local_rank,                        // -1 = TP sharded across all tp_size_ GPUs; >=0 = single DP rank local full vocab
        std::vector<std::vector<int32_t>>& out_accepted,
        std::vector<std::vector<TokenLogprobInfo>>& out_logprobs,
        const int32_t* hidden_row_indices = nullptr);
    void reset_general_ipc_state();

    // Active Mode 2 zero-save layer-sliced prefill state (hidden state stays in bulk pf_res0/1 + bulk_aux_cat!)
    std::string bulk_active_rid_;
    int bulk_active_M_ = 0;
    int bulk_active_chunk_start_ = 0;
    int bulk_active_chunk_end_ = 0;
    bool bulk_slice_inflight_ = false;
    ExecutionLane bulk_slice_lane_ = ExecutionLane::FullChip;
    int bulk_pf_prefix_count_ = 0;
    int bulk_pf_swa_prefix_count_ = 0;
    std::vector<int64_t> bulk_h_tids_, bulk_h_pos_, bulk_h_loc_, bulk_h_swa_loc_;
    std::vector<int32_t> bulk_pf_contig_idx_, bulk_pf_pfx_slots_, bulk_pf_pfx_dst_;
    std::vector<int32_t> bulk_pf_swa_pfx_slots_, bulk_pf_swa_pfx_dst_;
    std::vector<int32_t> bulk_kv_slots_host_;
    int32_t bulk_kv_offs_[2]{0, 0};
    int32_t bulk_q_offs_[2]{0, 0};
    std::vector<int32_t> bulk_swa_slots_host_;
    int32_t bulk_swa_offs_[2]{0, 0};
    LaminarConfig cfg_;
    Json hf_cfg_;
    // Full attention replicates its four KV heads on adjacent rank pairs in TP8.
    const int tp_size_ = cfg_.tp_size == 8 ? 8 : 4;
    const int nq_tp_ = 64 / tp_size_;
    const int nkv_full_tp_ = 1;
    const int kv_full_rep_ = tp_size_ / 4;
    const int nkv_swa_tp_ = 8 / tp_size_;
    const int nkv_df_tp_ = 8 / tp_size_;
    const int n_qkv_full_tp_ = nq_tp_ * 192 + nkv_full_tp_ * (192 + 128);
    const int n_qkv_swa_tp_ = nq_tp_ * 192 + nkv_swa_tp_ * (192 + 128);
    const int o_proj_k_tp_ = 8192 / tp_size_;
    const int dense_inter_tp_ = 16384 / tp_size_;
    const int moe_inter_tp_ = 2048 / tp_size_;
    const int ep_experts_per_rank_ = 256 / tp_size_;
    const int df_fc_k_tp_ = 20480 / tp_size_;
    const int df_flat_kv_n_tp_ = 5 * 2 * nkv_df_tp_ * 128;
    const int df_qkv_n_tp_ = (nq_tp_ + 2 * nkv_df_tp_) * 128;
    BpeTokenizer tokenizer_;
    std::vector<int> hybrid_pattern_;
    int full_layer_map_[48]{};
    int swa_layer_map_[48]{};
    int vocab_size_ = 152576;
    int sliding_window_ = 128;
    float v_scale_ = 0.707f;
    bool kv_fp8_ = true;
    bool swa_ring_pool_ = true;
    int swa_ring_stride_ = 256;
    int swa_ring_num_rings_ = 128;
    int swa_total_slots_ = 0;
    int32_t image_token_id_ = 151655;
    int32_t video_token_id_ = 151656;
    int32_t audio_token_id_ = 151669;
    std::unordered_set<int32_t> eos_ids_;

    media::VisualPreprocessConfig vis_cfg_;
    media::VisualPreprocessConfig vid_cfg_;
    media::AudioPreprocessConfig aud_cfg_;
    std::string resolved_dflash_path() const;
    std::string resolved_audio_tokenizer_path() const;

    std::string solo_m16_mode_ = "auto";
    float dflash_prob_prune_tau_ = 0.112f;
    bool enable_targeted_verify_i8_ = false;
    std::unique_ptr<MiMoRuntime> aql_;
    std::unique_ptr<MiMoMultimodalEncoders> mm_enc_;
    std::shared_ptr<KVTransferBackend> kv_xfer_;
    std::shared_ptr<StateTransferBackend> swa_state_xfer_;
    GpuState gpus_[kMaxGpus];
    void* mq_ipc_ptrs_[kMaxGpus]{};
    void* xo_ipc_ptrs_[kMaxGpus]{};
    void* dh_ipc_ptrs_[kMaxGpus]{};
    void* vdh_ipc_ptrs_[kMaxGpus]{};
    void* edh_ipc_ptrs_[kMaxGpus]{};
    void* tv_ipc_ptrs_[kMaxGpus]{};
    uint8_t* pfar_ipc_ptrs_[kMaxGpus]{};
    uint8_t* br_ipc_ptrs_[kMaxGpus]{};
    uint8_t* bulk_pfar_ipc_ptrs_[kMaxGpus]{};
    // Per-bucket HIP Graph cache for bs=2..64 target verify + 5L DFlash (zero CPU launch overhead!)
    struct BatchGraphSlot {
        bool captured = false;
        hipGraphExec_t exec[kMaxGpus]{};
        hipGraph_t graph[kMaxGpus]{};
    };
    std::unordered_map<int, BatchGraphSlot> verify_graphs_;
    std::unordered_map<int, BatchGraphSlot> draft_graphs_;
    std::unordered_map<int, BatchGraphSlot> mega_step_graphs_;
    std::unordered_map<int, BatchGraphSlot> dp4_verify_graphs_;
    std::unordered_map<int, BatchGraphSlot> dp4_draft_graphs_;
    std::unordered_map<int, BatchGraphSlot> dp4_mega_step_graphs_;

    // Pinned host staging & output buffers (zero pageable hipMemcpyAsync!)
    static constexpr int MAX_GPU_BURST = 8;
    struct PinnedBatchHostBuf {
        int32_t* prefix_lens = nullptr;      // [tp_size * 64] (per-rank for DP4 Mega-Graph!)
        int32_t* swa_ring_bases = nullptr;   // [tp_size * 64]
        int32_t* cand_tokens = nullptr;      // [tp_size * 64 * 8]
        gpu::GpuSamplingParam* sp = nullptr; // [tp_size * 64]
        int32_t* active_b = nullptr;         // [tp_size]
        int32_t* step_zero = nullptr;        // [1]
        int32_t* slot_stage = nullptr;       // [tp_size * max_pos_] pinned scratch for zero-sync batched KV slot uploads
        size_t slot_stage_cap = 0;
        int32_t* ring_acc_lens = nullptr;    // [tp_size * MAX_GPU_BURST * 64]
        int32_t* ring_tokens = nullptr;      // [tp_size * MAX_GPU_BURST * 64 * 8]
        int32_t* final_drafts = nullptr;     // [tp_size * 64 * 7]
        float* ep_hist = nullptr;            // [tp_size * 64 * kMaxGpus]
        uint64_t* hot_mask = nullptr;        // [tp_size * 64 * 4]
        // Pinned host output buffers for Solo Express AQL bursts (zero pageable sync copies!)
        int32_t* solo_step_cnt = nullptr;    // [1]
        int32_t* solo_acc_hist = nullptr;    // [128]
        int64_t* solo_out_hist = nullptr;    // [128 * 16]
        int64_t* solo_draft_next = nullptr;  // [16]
        int64_t* solo_draft_next_2 = nullptr;// [8]
    } pinned_batch_;
    // Persistent host-side mirror tracking what is currently resident in GPU slots [0..63]
    struct ResidentSlotMeta {
        std::string request_id;
        int uploaded_kv_slots = 0;   // Number of kv_slot_ids entries already synced into br_req_to_token[b]
        int expected_prefix_len = -1;
        int32_t expected_last_tok = -1;
        uint32_t rng_key0 = 0;
        uint32_t rng_key1 = 0;
        uint32_t rng_ctr = 0;
        bool gpu_synced = false;     // True if GPU prefix_lens/cand_tokens/sp already match this request!
    };
    ResidentSlotMeta resident_slots_[64];
    int resident_active_b_ = 0;
    ResidentSlotMeta dp4_resident_slots_[kMaxGpus][64];
    int dp4_resident_active_b_[kMaxGpus]{};
    uint64_t next_rng_stream_id_ = 1;
    // Zero-copy resident state for Solo Express AQL bursts (eliminates per-burst H2D + sync bubbles!)
    bool solo_res_synced_ = false;
    std::string solo_res_req_id_;
    int solo_res_uploaded_slots_ = 0;
    int solo_res_expected_prefix_ = -1;
    int32_t solo_res_expected_last_tok_ = -1;
    int solo_res_step_base_ = 0;
    bool bulk_phase_a_pending_ = false;
    int bulk_phase_a_lid_ = -1;

    // State of an in-flight async GPU-resident batch (for 1-step-ahead shadow streaming in scheduler)
    struct InflightBatch {
        bool active = false;
        bool is_dp4 = false;
        bool last_is_dp4 = false;
        ExecutionLane lane = ExecutionLane::FullChip;
        ExecutionLane last_lane = ExecutionLane::FullChip;
        int B = 0;
        int B_pad = 0;
        int burst_steps = 0;
        int block_size = 8;
        int head_mode = 1;
        std::vector<std::string> req_ids;
        std::vector<GenerationRequest*> req_ptrs;
        std::vector<int> start_prefix_lens;
        std::array<std::vector<std::string>, kMaxGpus> dp4_req_ids;
        std::array<std::vector<GenerationRequest*>, kMaxGpus> dp4_req_ptrs;
        std::array<std::vector<int>, kMaxGpus> dp4_start_prefix_lens;
        std::chrono::steady_clock::time_point t0;
        std::vector<int> last_end_prefix_lens;
        std::array<std::vector<int>, kMaxGpus> dp4_last_end_prefix_lens;
        int last_B = 0;
        int last_B_pad = 0;
        int last_head_mode = 1;
        int last_block_size = 8;
        std::vector<std::string> last_req_ids;
        std::vector<GenerationRequest*> last_req_ptrs;
        std::array<std::vector<std::string>, kMaxGpus> dp4_last_req_ids;
        std::array<std::vector<GenerationRequest*>, kMaxGpus> dp4_last_req_ptrs;
    } inflight_batch_;
    int max_pos_ = 32768;
    bool has_dflash_ = false;
    bool express_ready_ = false;
    bool loaded_from_lam_cache_ = false;
    double weight_load_sec_ = 0.0;
    double lam_disk_gbs_ = 0.0;
    int express_block_size_ = 8;
    int express_mode_ = 0;  // 0=M8, 1=direct16, 2=chained16
    double batch_accept_ema_ = 0.0;
    bool dp4_ep4_ready_ = false;
    double dp4_ep4_init_s_ = 0.0;
    size_t vram_used_bytes_gpu0_ = 0;
    size_t vram_total_bytes_gpu0_ = 0;
    int64_t dp4_ep4_steps_total_ = 0;
    int64_t dp4_mega_steps_total_ = 0;
    int64_t tp4_batch_steps_total_ = 0;
    int64_t kv_hotswitch_tp4_to_dp4_ = 0;
    int64_t kv_hotswitch_dp4_to_tp4_ = 0;
    bool loaded_ = false;
};

}  // namespace laminar::mimo
