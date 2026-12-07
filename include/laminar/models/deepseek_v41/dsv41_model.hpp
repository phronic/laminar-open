// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/json.hpp"
#include "laminar/core/kv_cache.hpp"
#include "laminar/core/types.hpp"
#include "laminar/models/deepseek_v41/dsv41_frontend.hpp"
#include "laminar/models/deepseek_v41/dsv41_runtime.hpp"
#include "laminar/models/deepseek_v41/dsv41_vision_gpu.hpp"
#include "laminar/models/model_package.hpp"
#include "laminar/runtime/gpu_ops.hpp"
#include "laminar/runtime/gpu_runtime.hpp"
#include "laminar/tokenizer/bpe_tokenizer.hpp"

#include <cstdint>
#include <hip/hip_runtime.h>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace laminar::dsv41 {

/// Standalone Laminar ModelPackage plugin for `DeepSeek-V4.1-Flash-1017` (`DeepseekV41ForCausalLM`).
///
/// Full-featured native C++20/HIP implementation integrating Furnace's 8 optimized CDNA3/gfx942 HIP
/// megakernel libraries:
///   - 40 target layers: MQA (64Q / 1KV, head_dim=512 = 448 NoPE + 64 RoPE), q_lora=1280,
///     grouped wo_a (8 groups x 1024), wo_b, attn_sink, predecessor-pre 4-stream mHC (Sinkhorn-20),
///     384 routed MXFP4 experts (top-6, sqrtsoftplus, noaux_tc + VL bias_vl, swiglu_limit=10) +
///     1 block-32 FP8 shared expert.
///   - Dual-Cache Sparse Attention (`KVLayout.V4`): SWA-128 + Ratio-2 compressed KV (`[2,8,14]`)
///     + Ratio-1 compressed KV (`[20]`) + FP4 RAD v3 Indexer (`[2,8,14,20,24,28,32,36]`, top-512)
///     + Layer-20 Candidate Block Pre-Filter (block_size=8, top-2048 blocks).
///   - Zero-copy HIP K-sharded CPU Engram Host Tables at layers `[1, 14]` (`~197 GB` pinned host RAM
///     mapped via `hipHostRegister` + `hipHostGetDevicePointer`, exact 99092-token ICU normalizer +
///     NumPy PCG64 hash multipliers + Miller-Rabin primes).
///   - 3-Stage DSpark Speculative Decoding (`mtp.0..2`, 128E top-3, `main_proj` from L37/38/39,
///     `dspark_block_size=5`, Markov rank-256 draft head + `dsv41_markov_draft` + `dsv41_tv_w8a16`
///     exact greedy argmax + GPU zero-D2H sampled/grammar/penalties/logprobs).
///   - Native GPU Vision Tower (`vision.blocks.0..31` 2D-RoPE ViT + 3x3 Aligner + VL routing).
///   - DeepSeek-V4.1 `<think>`/`</think>` reasoning, `<｜DSML｜ calls>` streaming tool parser,
///     XGrammar structured outputs, logprobs, penalties, prefix caching, and OpenAI/vLLM API parity.
class DeepSeekV41ModelPackage final : public ModelPackage {
public:
    static constexpr int kMaxGpus = 8;
    static constexpr int H_DIM = 5120;
    static constexpr int NUM_LAYERS = 40;
    static constexpr int NUM_MTP = 3;
    static constexpr int Q_LORA = 1280;
    static constexpr int HEAD_DIM = 512;
    static constexpr int ROPE_DIM = 64;
    static constexpr int NUM_HEADS_TOTAL = 64;
    static constexpr int O_GROUPS_TOTAL = 8;
    static constexpr int O_LORA = 1024;
    static constexpr int MOE_INTER_TOTAL = 2304;
    static constexpr int NUM_EXPERTS = 384;
    static constexpr int TOP_K = 6;
    static constexpr int DSPARK_EXPERTS = 128;
    static constexpr int DSPARK_TOPK = 3;
    static constexpr int DSPARK_BLOCK = 5;
    static constexpr int DSPARK_VERIFY_W = 6;
    static constexpr int MARKOV_RANK = 256;
    static constexpr int WINDOW_SIZE = 128;
    static constexpr int INDEX_HEADS = 32;
    static constexpr int INDEX_DIM = 128;
    static constexpr int INDEX_TOPK = 512;
    static constexpr int CAND_BLOCK_SIZE = 8;
    static constexpr int CAND_TOPK_BLOCKS = 2048;
    static constexpr int HC_MULT = 4;
    static constexpr int KV_PAGE_SIZE = 64;
    static constexpr int KV_PAGE_STRIDE = 37440;     // KVLayout.V4 page_bytes(64) = ceil(64*584/576)*576
    static constexpr int IDX_PAGE_SIZE = 64;
    static constexpr int IDX_PAGE_STRIDE = 4352;     // 64 * 68 bytes
    static constexpr int MAX_BATCH = 256;
    static constexpr int MAX_VERIFY_ROWS = 48;       // up to B=8 * 6 = 48 for fused megakernel verify
    static constexpr int MAX_PREFILL_CHUNK = 4096;
    static constexpr int MAX_PREFILL_MOE_TILE = 4096; // matches dsv41_mxfp4_moe::MAX_ROWS (BM=64 single-sweep!)
    static constexpr int ENGRAM_HEAD_DIM = 256;
    static constexpr int ENGRAM_HASH_COLS = 24;

    DeepSeekV41ModelPackage(const LaminarConfig& cfg, const Json& hf_cfg);
    ~DeepSeekV41ModelPackage() override;

    // 1. Model Identity & Geometry
    std::string model_type() const override { return "deepseek_v41"; }
    std::string hf_architecture() const override { return "DeepseekV41ForCausalLM"; }
    int vocab_size() const override { return vocab_size_; }
    const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_ids_; }
    int num_layers() const override { return num_layers_; }
    int hidden_size() const override { return H_DIM; }
    int max_position_embeddings() const override { return max_pos_embed_; }

    // 2. Topology, Execution Contract & Cache Spec
    ModelTopologySpec topology_spec() const override {
        ModelTopologySpec t;
        t.supported_tp_sizes = {4, 8};
        t.fits_on_4_gpus = true;
        t.min_vram_gb_total = 350;
        t.supports_dp_ep_hotswitch = false;
        return t;
    }

    EngineCapabilities capabilities() const override {
        EngineCapabilities c;
        c.num_layers = num_layers_;
        c.num_experts = NUM_EXPERTS;
        c.ep_size = 1;
        c.max_spec_block = dspark_enabled_ ? DSPARK_VERIFY_W : 1;
        c.max_batch_size = MAX_BATCH;
        c.max_spec_burst_steps = (dspark_enabled_ && (tp_size_ == 4 || tp_size_ == 8)) ? DSV41_AQL_MAX_BURST_STEPS : 1;
        c.spec_width_buckets = dspark_enabled_ ? std::vector<int>{DSPARK_VERIFY_W} : std::vector<int>{};
        c.spatial_dual_queue = false;
        c.piggyback_mixed_batch = false;
        c.elastic_ragged_spec = false;
        c.expert_affinity_weaving = false;
        c.gpu_resident_burst = (dspark_enabled_ && (tp_size_ == 4 || tp_size_ == 8));
        c.targeted_verify_head = true;
        c.graph_enabled = false;
        return c;
    }

    ModelCacheSpec cache_spec() const override {
        ModelCacheSpec s;
        s.page_size = KV_PAGE_SIZE;
        s.num_transfer_layers = num_layers_;
        s.sliding_window = WINDOW_SIZE;
        s.has_full_attention = true;
        s.has_sliding_window = true;
        s.has_recurrent_state = swa_ring_pool_;
        s.swa_ring_decoupled = swa_ring_pool_;
        s.swa_ring_require_exact_ckpt = swa_ring_pool_;
        s.swa_ring_stride = swa_ring_stride_;
        s.kv_groups.push_back({"dsv41_v4_comp", 4, 4ULL * 584ULL, -1});
        s.kv_groups.push_back({"dsv41_fp4_idxk", 4, 4ULL * 68ULL, -1});
        if (!swa_ring_pool_) {
            s.kv_groups.push_back({"dsv41_v4_swa", num_layers_, static_cast<size_t>(num_layers_) * 584ULL, WINDOW_SIZE});
            if (dspark_enabled_) {
                s.kv_groups.push_back({"dsv41_v4_mtp_swa", NUM_MTP, static_cast<size_t>(NUM_MTP) * 584ULL, WINDOW_SIZE});
            }
        } else {
            const int n_swa = num_layers_ + (dspark_enabled_ ? NUM_MTP : 0);
            const size_t pages_per_ring = static_cast<size_t>(swa_ring_stride_) / KV_PAGE_SIZE;
            s.state_groups.push_back(StateGroupSpec{
                "dsv41_v4_swa_ring",
                n_swa,
                static_cast<size_t>(n_swa) * pages_per_ring * KV_PAGE_STRIDE,
                std::max(1, cfg_.kv_page_size)});
        }
        return s;
    }

    int effective_kv_pool_tokens() const override { return kv_pool_tokens_; }
    int effective_state_pool_slots() const override { return swa_ring_pool_ ? swa_ring_num_rings_ : 0; }
    std::shared_ptr<KVTransferBackend> kv_transfer_backend() const override { return kv_xfer_; }
    std::shared_ptr<StateTransferBackend> state_transfer_backend() const override { return swa_state_xfer_; }
    bool supports_speculative() const override { return dspark_enabled_; }
    bool supports_vision() const override { return vision_gpu_.enabled(); }
    bool supports_audio() const override { return false; }
    // 3. Lifecycle & Parsers
    void load() override;
    std::string default_reasoning_parser() const override { return "deepseek_v41"; }
    std::string default_tool_call_parser() const override { return "deepseek_v41_dsml"; }
    std::vector<int32_t> encode_text(std::string_view text) const override { return tokenizer_.encode(text); }
    std::string decode_tokens(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const override {
        return tokenizer_.decode(ids, skip_special_tokens);
    }
    std::vector<std::string> encoded_vocab() const override { return tokenizer_.encoded_vocab(); }
    bool vocab_is_byte_level() const override { return true; }
    std::string token_bytes(int32_t id) const override { return tokenizer_.id_to_raw_bytes(id); }

    PreparedInputs prepare_chat_inputs(
        const Json& messages, const Json& tools, bool enable_thinking, bool add_generation_prompt = true) const override;

    // 4. Execution
    StepOutput prefill_chunk(
        GenerationRequest& req, int chunk_start, int chunk_end, bool is_last_chunk, bool use_bulk_priority = false) override;
    std::pair<bool, StepOutput> prefill_chunk_sliced(
        GenerationRequest& req, int chunk_start, int chunk_end, bool is_last_chunk,
        int max_layers, ExecutionLane lane = ExecutionLane::FullChip, bool enable_phase_gate = false) override;
    std::unordered_map<std::string, StepOutput> prefill_batch(
        const std::vector<GenerationRequest*>& reqs) override;

    std::unordered_map<std::string, StepOutput> decode_step(
        const std::vector<GenerationRequest*>& reqs) override;

    std::unordered_map<std::string, StepOutput> spec_decode_batch(
        const std::vector<GenerationRequest*>& reqs) override;

    std::unordered_map<std::string, StepOutput> spec_decode_batch_burst(
        const std::vector<GenerationRequest*>& reqs, int burst_steps) override;

    bool supports_gpu_resident_batch(const std::vector<GenerationRequest*>& reqs) const override;
    bool spec_decode_batch_launch_async(
        const std::vector<GenerationRequest*>& reqs, int burst_steps,
        const ElasticSpecPlan* elastic_plan = nullptr,
        ExecutionLane lane = ExecutionLane::FullChip) override;
    bool spec_decode_batch_continue_async(int burst_steps) override;
    std::unordered_map<std::string, StepOutput> spec_decode_batch_collect_async() override;
    bool has_inflight_batch() const override { return inflight_.active; }

    StepOutput spec_decode_step(
        GenerationRequest& req, int burst_steps = 1, ExecutionLane lane = ExecutionLane::FullChip) override;
    void on_request_finished(GenerationRequest& req) override;
    Json runtime_info() const override;

private:
    struct LayerWeights {
        // Attention
        uint16_t* attn_norm = nullptr;           // [5120] BF16
        uint16_t* q_norm = nullptr;              // [1280] BF16
        uint16_t* kv_norm = nullptr;             // [512] BF16
        float* attn_sink = nullptr;              // [16] FP32 (TP4 local)
        uint8_t* wqkv_a_pack = nullptr;          // packed FNUZ [1792, 5120] (wq_a 1280 + wkv 512)
        float* wqkv_a_scale = nullptr;           // FP32 [56, 160]
        uint8_t* wq_b_pack = nullptr;            // packed FNUZ [8192, 1280] (local heads)
        float* wq_b_scale = nullptr;             // FP32 [256, 40]
        uint8_t* wo_a_pack = nullptr;            // packed FNUZ [2048, 4096]
        float* wo_a_scale = nullptr;             // FP32 [64, 128]
        uint8_t* wo_b_pack = nullptr;            // packed FNUZ [5120, 2048]
        float* wo_b_scale = nullptr;             // FP32 [160, 64]
        // Per-row E4M3FNUZ prefill weights (zero per-layer dequant, native MI325X FP8 hipBLASLt GEMMs!)
        uint8_t* wqkv_a_fp8 = nullptr;           // [1792, 5120] E4M3FNUZ
        float* wqkv_a_fp8_s = nullptr;           // [1792] FP32
        uint8_t* wq_b_fp8 = nullptr;             // [8192, 1280] E4M3FNUZ
        float* wq_b_fp8_s = nullptr;             // [8192] FP32
        uint8_t* wo_a_fp8 = nullptr;             // [2048, 4096] E4M3FNUZ (2 x [1024, 4096])
        float* wo_a_fp8_s = nullptr;             // [2048] FP32
        uint8_t* wo_b_fp8 = nullptr;             // [5120, 2048] E4M3FNUZ
        float* wo_b_fp8_s = nullptr;             // [5120] FP32

        // mHC (attn & ffn)
        uint16_t* hc_attn_fn_bf16 = nullptr;     // [24, 20480] BF16 (fast MFMA prefill)
        uint16_t* hc_attn_fn_pack = nullptr;     // packed BF16 MFMA (decode)
        float* hc_attn_base = nullptr;           // [24] FP32
        float* hc_attn_scale = nullptr;          // [3] FP32
        uint16_t* hc_ffn_fn_bf16 = nullptr;      // [24, 20480] BF16 (fast MFMA prefill)
        uint16_t* hc_ffn_fn_pack = nullptr;      // packed BF16 MFMA
        float* hc_ffn_base = nullptr;            // [24] FP32
        float* hc_ffn_scale = nullptr;           // [3] FP32

        // MoE
        uint16_t* ffn_norm = nullptr;            // [5120] BF16
        uint16_t* gate_w = nullptr;              // [E, 5120] BF16
        float* gate_bias = nullptr;              // [E] FP32
        float* gate_bias_vl = nullptr;           // [E] FP32 (nullable)
        uint8_t* w13_raw = nullptr;              // [E, 2*576, 2560] u8 (for prefill dequant)
        uint8_t* s13_raw = nullptr;              // [E, 2*576, 160] u8
        uint8_t* w2_raw = nullptr;               // [E, 5120, 288] u8
        uint8_t* s2_raw = nullptr;               // [E, 5120, 18] u8
        uint8_t* w13_p = nullptr;                // preshuffled MXFP4 grouped (decode)
        uint8_t* w2_p = nullptr;                 // preshuffled MXFP4 grouped (decode)
        uint8_t* sh_w13_pack = nullptr;          // shared expert gate+up packed FNUZ [1152, 5120]
        float* sh_s13_pack = nullptr;            // FP32 [36, 160]
        uint8_t* sh_w2_pack = nullptr;           // shared expert down packed FNUZ [5120, 576 -> K_pad=640]
        float* sh_s2_pack = nullptr;             // FP32 [160, 20]
        uint8_t* sh_w13_fp8 = nullptr;           // [1152, 5120] E4M3FNUZ
        float* sh_s13_fp8 = nullptr;             // [1152] FP32
        uint8_t* sh_w2_fp8 = nullptr;            // [5120, 576] E4M3FNUZ
        float* sh_s2_fp8 = nullptr;              // [5120] FP32

        // Compressor (kv_source_layer_ids: 2, 8, 14, 20)
        int compress_ratio = 0;
        bool is_kv_source = false;
        bool is_index_source = false;
        int kv_src_idx = -1;                     // 0..3 -> which compressed KV & index-K pool to read
        float* comp_norm = nullptr;              // [512] FP32 (required by dsv41_compress_index)
        uint16_t* comp_wkv_raw = nullptr;        // [512, 5120] BF16 (or [1024, 5120] cat(wkv, wgate) for ratio=2)
        uint16_t* comp_wkv_pack = nullptr;       // packed BF16 MFMA

        // Indexer (index_source_layer_ids: 2, 8, 14, 20, 24, 28, 32, 36)
        uint8_t* idx_wqb_pack = nullptr;         // packed FNUZ [4096, 1280]
        float* idx_wqb_scale = nullptr;          // FP32 [128, 40]
        uint8_t* idx_wqb_fp8 = nullptr;          // [4096, 1280] E4M3FNUZ
        float* idx_wqb_fp8_s = nullptr;          // [4096] FP32
        uint16_t* idx_wk_raw = nullptr;          // [128, 512] BF16 (kv_source only)
        uint16_t* idx_wk_pack = nullptr;
        float* idx_k_norm = nullptr;             // [128] FP32 (required by dsv41_compress_index)
        uint16_t* idx_weights_proj_pack = nullptr;
        uint16_t* idx_weights_proj_raw = nullptr; // [32, 5120] BF16 for fast BLAS prefill RAD weights_proj

        // Engram (layers 1, 14): K-sharded wkv slice `[25600, 1536]` on GPU!
        int engram_idx = -1;                     // 0 for L1, 1 for L14
        uint8_t* eng_wkv_pack = nullptr;         // packed FNUZ [25600, 1536] (rank's 6-col K-slice!)
        float* eng_wkv_scale = nullptr;          // FP32 [800, 48]
        uint8_t* eng_wkv_fp8 = nullptr;          // [25600, 1536] E4M3FNUZ
        float* eng_wkv_fp8_s = nullptr;          // [25600] FP32
        uint16_t* eng_q_w = nullptr;             // [4, 5120] BF16
        uint16_t* eng_k_w = nullptr;             // [4, 5120] BF16

        // DSpark stage-only extras
        uint16_t* mtp_main_norm = nullptr;       // stage 0: [5120] BF16
        uint8_t* mtp_main_proj_pack = nullptr;   // stage 0: [5120, 15360] FNUZ packed
        float* mtp_main_proj_scale = nullptr;    // stage 0: [160, 480] FP32
        uint8_t* mtp_main_proj_fp8 = nullptr;    // stage 0: [5120, 15360] per-row E4M3FNUZ
        float* mtp_main_proj_fp8_s = nullptr;    // stage 0: [5120] FP32
        uint8_t* mtp_wkv_only_pack = nullptr;    // all 3 stages: [512, 5120] FNUZ packed (for commit_kv_3stage)
        float* mtp_wkv_only_scale = nullptr;     // [16, 160] FP32
        uint8_t* mtp_wkv_only_fp8 = nullptr;     // all 3 stages: [512, 5120] per-row E4M3FNUZ
        float* mtp_wkv_only_fp8_s = nullptr;     // [512] FP32
    };

    struct PerGpuState {
        int rank = 0;
        int shard_rows = 0;                      // vocab_size / tp_size (32320 on TP4)
        int vocab_start = 0;

        uint16_t* embed_w = nullptr;             // [shard_rows, 5120] BF16
        uint16_t* final_norm_w = nullptr;        // [5120] BF16
        uint16_t* lm_head_w = nullptr;           // [shard_rows, 5120] BF16
        uint16_t* lm_head_k128n = nullptr;       // pre-swizzled BF16 LM head
        uint8_t* lm_head_i8_pack = nullptr;      // tv_w8a16 INT8 packed
        float* lm_head_meta = nullptr;           // tv_w8a16 VocabMeta8 [n_pad, 2]

        // DSpark stage 2 heads
        uint16_t* mtp_final_norm = nullptr;      // [5120] BF16
        uint16_t* markov_w1 = nullptr;           // [129280, 256] BF16 (replicated)
        uint16_t* markov_w2_pack = nullptr;      // [ceil(shard_rows/16), 8, 4, 16, 2, 4] BF16

        // RoPE cos/sin tables [max_pos, 64] FP32 interleaved (cos, sin)
        float* freqs_swa = nullptr;              // base=10000, unscaled (SWA & DSpark)
        float* freqs_comp = nullptr;             // base=160000, YaRN factor=16 (compressed layers)

        std::vector<LayerWeights> layers;        // 40 target layers
        std::vector<LayerWeights> mtp_layers;    // 3 DSpark draft stages

        // KV Caches (`KVLayout.V4` block-split pages)
        std::vector<uint8_t*> swa_kv_cache;      // [40] each [num_pages, KV_PAGE_STRIDE]
        std::vector<uint8_t*> comp_kv_cache;     // [4] for layers [2, 8, 14, 20]
        std::vector<uint8_t*> idx_k_cache;       // [4] for layers [2, 8, 14, 20]
        std::vector<uint8_t*> mtp_swa_kv_cache;  // [3] for DSpark stages 0..2
        std::vector<float*> c2_state_pool;       // [3] for layers [2, 8, 14]: [MAX_REQS, ring_size, 1024] FP32

        // xGMI IPC buffers (opened across peers via hipIpc/P2P pointers!)
        uint8_t* ipc_moe_ar = nullptr;
        uint8_t* ipc_aux = nullptr;
        uint8_t* ipc_tv_w8a16 = nullptr;
        uint8_t* ipc_markov = nullptr;
        uint8_t* ipc_prefill_ar = nullptr;
        uint32_t* ctl_prefill_ar = nullptr;      // [64] ctl[0]=1

        // Megakernel control/scratch workspaces (decode/verify M <= 48 + prefill M <= 4096)
        uint32_t* ctl_af = nullptr;              // [64] ctl[0]=1
        uint32_t* bank_af = nullptr;             // [2 * 512]
        uint32_t* ctl_moe = nullptr;             // [64] ctl[0]=1
        uint32_t* pflags_moe = nullptr;          // [2 * 16384]
        uint32_t* ctl_aux_emb = nullptr;         // [64] ctl[0]=1
        uint32_t* ctl_aux_eng = nullptr;         // [64] ctl[0]=1
        uint32_t* ctl_aux_ckv = nullptr;         // [64] ctl[0]=1
        uint32_t* ctl_aux_sacc = nullptr;        // [64] ctl[0]=1
        uint32_t* ctl_tv = nullptr;              // [64] ctl[0]=1
        uint32_t* ctl_markov = nullptr;          // [64] ctl[0]=1
        uint32_t* ctl_c1 = nullptr;              // [64] ctl[0]=0
        uint32_t* pflags_c1 = nullptr;           // [2 * 512]
        uint32_t* ctl_c2 = nullptr;              // [64] ctl[0]=0
        uint32_t* pflags_c2 = nullptr;           // [2 * 512]
        uint32_t* ctl_rad_tk = nullptr;          // [64] ctl[0]=1
        uint32_t* ctl_rad_1l = nullptr;          // [64] ctl[0]=1
        uint32_t* pflags_rad_1l = nullptr;       // [2 * 512]

        // Activation & Scratch buffers
        uint16_t* res_hc_a = nullptr;            // [MAX_PREFILL_CHUNK, 4, 5120] BF16
        uint16_t* res_hc_b = nullptr;            // [MAX_PREFILL_CHUNK, 4, 5120] BF16
        uint16_t* norm_buf = nullptr;            // [MAX_PREFILL_CHUNK, 5120] BF16
        uint16_t* q_lora_buf = nullptr;          // [MAX_PREFILL_CHUNK, 1280] BF16
        uint16_t* q_buf = nullptr;               // [MAX_PREFILL_CHUNK, 16, 512] BF16
        uint16_t* attn_out = nullptr;            // [MAX_PREFILL_CHUNK, 16, 512] BF16
        uint16_t* z_buf = nullptr;               // [MAX_PREFILL_CHUNK, 2048] BF16
        uint16_t* sub_out = nullptr;             // [MAX_PREFILL_CHUNK, 5120] BF16
        uint16_t* dspark_feat = nullptr;         // [MAX_PREFILL_CHUNK, 3 * 5120] BF16 (L37/38/39 stream means)
        uint16_t* dspark_main_x = nullptr;       // [MAX_PREFILL_CHUNK, 5120] BF16
        uint16_t* dequant_scratch = nullptr;     // [48 MiB BF16] reusable prefill FP8/MXFP4 dequant scratch
        float* f32_scratch = nullptr;            // [MAX_PREFILL_CHUNK * 5120] FP32 scratch (mHC/MoE accum)
        float* lm_logits_f32 = nullptr;          // [MAX_VERIFY_ROWS, shard_rows] FP32
        uint16_t* draft_logits_bf16 = nullptr;   // [MAX_BATCH * DSPARK_BLOCK, shard_rows] BF16 (high-batch DSpark!)
        float* draft_logits_f32 = nullptr;       // [MAX_VERIFY_ROWS, shard_rows] FP32
        float* hb_argmax_val = nullptr;          // [MAX_BATCH * DSPARK_VERIFY_W] FP32 per-shard max logit
        int32_t* hb_argmax_idx = nullptr;        // [MAX_BATCH * DSPARK_VERIFY_W] int32 per-shard winning global vocab id

        // mHC per-sublayer buffers
        float* pre_buf_a = nullptr;              // [MAX_PREFILL_CHUNK, 4]
        float* pre_buf_b = nullptr;              // [MAX_PREFILL_CHUNK, 4]
        float* post_buf = nullptr;               // [MAX_PREFILL_CHUNK, 4]
        float* comb_buf = nullptr;               // [MAX_PREFILL_CHUNK, 16]
        float* part_mix = nullptr;               // [20 * MAX_VERIFY_ROWS * 24]
        float* part_sq = nullptr;                // [20 * MAX_VERIFY_ROWS]
        float* ss_buf = nullptr;                 // [MAX_VERIFY_ROWS * 48]
        uint32_t* ss_tag = nullptr;              // [MAX_VERIFY_ROWS * 16]

        // Attention front / SparseAttn / MoE / Compressor / Indexer / Engram / TV / Markov scratch
        float* af_partial = nullptr;             // [5, MAX_VERIFY_ROWS, 2048]
        float* woa_sk_part = nullptr;            // [2, MAX_VERIFY_ROWS, 2048]
        uint16_t* sa_part_o = nullptr;           // [MAX_VERIFY_ROWS * 40, 16, 512] FP16
        float* sa_part_lse = nullptr;            // [MAX_VERIFY_ROWS * 40, 16] FP32
        int32_t* sa_split_done = nullptr;        // [MAX_VERIFY_ROWS * 96]
        uint16_t* lt_z_buf = nullptr;            // [MAX_VERIFY_ROWS, 2048]
        float* lt_woa_sk_part = nullptr;         // [4, 16, 2048]
        float* lt_attn_pre = nullptr;            // [MAX_VERIFY_ROWS, 4]
        float* lt_attn_post = nullptr;           // [MAX_VERIFY_ROWS, 4]
        float* lt_attn_comb = nullptr;           // [MAX_VERIFY_ROWS, 16]
        float* lt_attn_part_mix = nullptr;       // [MAX_VERIFY_ROWS, 24, 20]
        float* lt_attn_part_sq = nullptr;        // [MAX_VERIFY_ROWS, 20]
        float* lt_attn_ss_buf = nullptr;         // [2, MAX_VERIFY_ROWS, 10]
        uint32_t* lt_attn_ss_tag = nullptr;      // [2, MAX_VERIFY_ROWS, 160]
        uint16_t* lt_res_after_attn = nullptr;   // [MAX_VERIFY_ROWS, 4, 5120]
        uint16_t* lt_ffn_in = nullptr;           // [MAX_VERIFY_ROWS, 5120]
        float* c2_kv_score = nullptr;            // [MAX_VERIFY_ROWS, 1024]
        float* idx_cand_scores = nullptr;        // [MAX_VERIFY_ROWS, 2048 * 8]
        int32_t* dyn_dspark_swa_idx = nullptr;   // [16 * 5, 192]
        uint16_t* moe_out = nullptr;             // [MAX_VERIFY_ROWS, 5120]
        float* prefill_hc_mixes = nullptr;       // [MAX_PREFILL_CHUNK, 24]
        float* prefill_router_logits = nullptr;  // [MAX_PREFILL_CHUNK, 384]
        uint16_t* prefill_moe_inter = nullptr;   // [MAX_PREFILL_CHUNK, 2304]
        uint16_t* prefill_moe_in = nullptr;      // [MAX_PREFILL_CHUNK, 5120]
        uint16_t* prefill_moe_out = nullptr;     // [MAX_PREFILL_CHUNK, 5120]
        uint16_t* prefill_sh_up = nullptr;       // [MAX_PREFILL_CHUNK, 1152]
        uint16_t* prefill_comp_kv = nullptr;     // [MAX_PREFILL_CHUNK, 1024]
        int32_t* prefill_tok_idx = nullptr;      // [MAX_PREFILL_CHUNK]
        uint16_t* prefill_ar_peer = nullptr;     // [MAX_PREFILL_CHUNK, 25600]
        uint8_t* pf_x_fp8 = nullptr;             // [MAX_PREFILL_CHUNK, 8192] E4M3FNUZ (reusable activation scratch)
        float* pf_x_fp8_s = nullptr;             // [MAX_PREFILL_CHUNK * 2] FP32 per-row scales (g0 + g1)
        float* prefill_res_rsqrt = nullptr;      // [MAX_PREFILL_CHUNK] cached rsqrt(mean(res_hc^2)+eps)

        // MoE scratch
        int32_t* moe_ids = nullptr;              // [MAX_PREFILL_CHUNK, 6]
        float* moe_tw = nullptr;                 // [MAX_PREFILL_CHUNK, 6]
        float* moe_router_part = nullptr;        // [10, MAX_VERIFY_ROWS, 384]
        uint8_t* moe_xq_eo = nullptr;            // [MAX_VERIFY_ROWS, 5120]
        uint8_t* moe_xs_eo = nullptr;            // [MAX_VERIFY_ROWS, 160]
        uint8_t* moe_inter_q = nullptr;          // [MAX_VERIFY_ROWS * 6, 640]
        uint8_t* moe_inter_s = nullptr;          // [MAX_VERIFY_ROWS * 6, 20]
        uint16_t* moe_down = nullptr;            // [MAX_VERIFY_ROWS * 6, 5120]
        int32_t* moe_grp_exp = nullptr;          // [512]
        int32_t* moe_grp_cnt = nullptr;          // [512]
        int32_t* moe_grp_slots = nullptr;        // [512 * 16]
        int32_t* moe_num_grps = nullptr;         // [4]
        uint16_t* sh_inter = nullptr;            // [MAX_VERIFY_ROWS, 640]
        uint16_t* sh_down = nullptr;             // [MAX_VERIFY_ROWS, 5120]

        // Compressor & RAD Indexer scratch
        float* comp_scratch = nullptr;           // [8, MAX_VERIFY_ROWS, 1024]
        float* c2_sk_partial = nullptr;          // [4, MAX_VERIFY_ROWS, 1024]
        uint16_t* idx_q_buf = nullptr;           // [MAX_PREFILL_CHUNK, 32, 128]
        uint16_t* idx_w_buf = nullptr;           // [MAX_PREFILL_CHUNK, 32]
        float* idx_w_partial = nullptr;          // [16, MAX_VERIFY_ROWS, 32]
        uint32_t* idx_w_done = nullptr;          // [64]
        float* idx_scores = nullptr;             // [MAX_VERIFY_ROWS, 65536] (dynamic cap)
        int idx_scores_cap = 0;
        float* idx_block_max = nullptr;          // [MAX_VERIFY_ROWS, 8192]
        int32_t* idx_page_indices = nullptr;     // [MAX_PREFILL_CHUNK, 512]
        int32_t* idx_cand_blocks = nullptr;      // [MAX_PREFILL_CHUNK, 2048]
        uint32_t* rad_hist_sum = nullptr;        // [128 * 2 * 2 * 256]
        uint32_t* rad_rt_bank = nullptr;         // [128 * 2 * 16]
        int32_t* rad_gt_buf = nullptr;           // [128 * 2048]
        int32_t* rad_eq_buf = nullptr;           // [128 * 2048]

        // Engram local K-sharded buffers (zero xGMI gather!)
        int64_t* eng_hash_ids = nullptr;         // [MAX_PREFILL_CHUNK, 24]
        int64_t* eng_hash_ids_l14 = nullptr;     // [MAX_PREFILL_CHUNK, 24] (layer 14 hashes)
        uint16_t* eng_emb_local = nullptr;       // [MAX_PREFILL_CHUNK, 6, 256] (rank's 6 owned cols!)
        uint16_t* eng_kv_part = nullptr;         // [MAX_PREFILL_CHUNK, 25600] (5 * 5120)
        float* eng_linear_sk = nullptr;          // [6, MAX_VERIFY_ROWS, 5120]

        // TV W8A16 & Markov & CommitKV scratch
        uint16_t* tv_hidden = nullptr;           // [2 * MAX_VERIFY_ROWS, 5120]
        int32_t* tv_meta = nullptr;              // [MAX_VERIFY_ROWS, 4]
        int32_t* tv_part_blk = nullptr;          // [MAX_VERIFY_ROWS * 512, 4]
        int64_t* tv_argmax_out = nullptr;        // [MAX_VERIFY_ROWS]
        uint32_t* markov_part = nullptr;
        uint32_t* markov_flags = nullptr;
        int64_t* markov_draft_out = nullptr;     // [16, 8]
        int64_t* markov_offset = nullptr;        // [1]
        float* markov_temps = nullptr;           // [16]
        int64_t* markov_anchors = nullptr;       // [16] anchor token IDs
        int32_t* draft_req_slots = nullptr;      // [16]
        int32_t* draft_anchor_pos = nullptr;     // [16]
        int64_t* tv_cand_ids = nullptr;          // [MAX_VERIFY_ROWS] optional draft candidates for tv_w8a16
        float* ckv_partial = nullptr;
        uint32_t* ckv_bank = nullptr;
        uint32_t* sacc_scratch = nullptr;        // [sharded_accept_scratch_u32]
        uint32_t* sacc_flags = nullptr;          // [sharded_accept_flags_u32]
        int32_t* sacc_candidates = nullptr;      // [16 * 6]
        float* sacc_temps = nullptr;             // [16]
        int64_t* sacc_offset = nullptr;          // [1]
        int32_t* sacc_correct_out = nullptr;     // [16]
        int64_t* sacc_bonus_out = nullptr;       // [16]
        int32_t* sacc_cap_trim_out = nullptr;    // [16]
        float* draft_logits_cache = nullptr;     // [MAX_BATCH, DSPARK_BLOCK, shard_rows] FP32
        // Dedicated slice checkpoint buffers so prefill_chunk_sliced survives interleaved decode/verify!
        uint16_t* slice_res_hc = nullptr;        // [MAX_PREFILL_CHUNK, 4, 5120]
        uint16_t* slice_norm = nullptr;          // [MAX_PREFILL_CHUNK, 5120]
        float* slice_pre_a = nullptr;            // [MAX_PREFILL_CHUNK, 4]
        uint16_t* slice_dspark_feat = nullptr;   // [MAX_PREFILL_CHUNK, 3 * 5120]
        int32_t* slice_ids = nullptr;            // [MAX_PREFILL_CHUNK]
        int32_t* slice_pos = nullptr;            // [MAX_PREFILL_CHUNK]
        int32_t* slice_loc = nullptr;            // [MAX_PREFILL_CHUNK]
        int32_t* slice_swa_loc = nullptr;        // [MAX_PREFILL_CHUNK]
        int32_t* slice_req = nullptr;            // [MAX_PREFILL_CHUNK]
        int32_t* slice_pos_c2 = nullptr;         // [MAX_PREFILL_CHUNK]
        int32_t* slice_idx_k_slots = nullptr;    // [MAX_PREFILL_CHUNK]
        hipEvent_t ar_ready_ev = nullptr;        // GPU-side prefill AR input ready event
        hipEvent_t ar_done_ev = nullptr;         // GPU-side prefill AR reduce done event
        uint32_t* ar_xgmi_flags = nullptr;       // [256] cross-GPU xGMI prefill AR epoch flags

        // Per-step dynamic metadata buffers
        int32_t* dyn_ids = nullptr;              // [MAX_PREFILL_CHUNK]
        int32_t* dyn_pos = nullptr;              // [MAX_PREFILL_CHUNK]
        int32_t* dyn_loc = nullptr;              // [MAX_PREFILL_CHUNK]
        int32_t* dyn_swa_loc = nullptr;          // [MAX_PREFILL_CHUNK] decoupled SWA write slots
        int32_t* dyn_c2_loc = nullptr;           // [MAX_PREFILL_CHUNK]
        int32_t* dyn_req = nullptr;              // [MAX_PREFILL_CHUNK]
        int32_t* dyn_swa_idx = nullptr;          // [MAX_PREFILL_CHUNK, 192]
        int32_t* req_to_token = nullptr;         // [MAX_BATCH, max_req_stride] global comp/idx KV slots
        int32_t* req_to_c2 = nullptr;            // [MAX_BATCH, max_req_stride / 2 + 1] ratio=2 compressed KV slots
        int32_t* req_swa_ring = nullptr;         // [MAX_BATCH] decoupled SWA circular ring slot per request
        int32_t* pf_req_chunk_start = nullptr;   // [MAX_BATCH] prefill chunk start pos per request
        int32_t* pf_req_tmp_base = nullptr;      // [MAX_BATCH] prefill SWA scratch base slot per request
        int32_t* swa_copy_src = nullptr;         // [MAX_PREFILL_CHUNK] scratch -> ring tail copy src slots
        int32_t* swa_copy_dst = nullptr;         // [MAX_PREFILL_CHUNK] scratch -> ring tail copy dst slots
        int max_req_stride = 0;
        int32_t* dyn_valid_mask = nullptr;       // [MAX_PREFILL_CHUNK] C2 odd-position mask
        uint16_t* c2_latent_tmp = nullptr;       // [MAX_PREFILL_CHUNK, 512] C2 pooled latent scratch
        uint16_t* prefill_idx_k = nullptr;       // [MAX_PREFILL_CHUNK, 128] index-K prefill scratch
        int32_t* prefill_pos_c2 = nullptr;       // [MAX_PREFILL_CHUNK] pos-1 for C2 RoPE

        // Zero-D2H GPU logit transforms + top-64 LSE sampling buffers
        gpu::GpuLogitRowTransform* lt_rows = nullptr;
        int32_t* lt_bitmasks = nullptr;
        int32_t* lt_pen_ids = nullptr;
        int32_t* lt_pen_cnts = nullptr;
        int32_t* lt_bias_ids = nullptr;
        float* lt_bias_vals = nullptr;
        float* stoch_inv_t = nullptr;
        int32_t* stoch_draft_toks = nullptr;
        float* stoch_top_vals = nullptr;
        int32_t* stoch_top_ids = nullptr;
        float* stoch_stats = nullptr;

        std::vector<void*> allocs;
        uint16_t* img_start_dev = nullptr;       // [5120] BF16
        uint16_t* img_end_dev = nullptr;         // [5120] BF16
        uint16_t* img_nl_dev = nullptr;          // [5120] BF16
        uint16_t* prefill_vis_emb = nullptr;     // [4096, 5120] BF16 temporary aligned image buffer
        int32_t* prefill_idx_k_slots = nullptr;  // [MAX_PREFILL_CHUNK]
        // Disjoint GPU-resident DSpark draft input buffers (eliminates D2D copies in AQL path!)
        int32_t* aql_draft_ids = nullptr;        // [16 * 5]
        int32_t* aql_draft_pos = nullptr;        // [16 * 5]
        int32_t* aql_draft_loc = nullptr;        // [16 * 5]
        // GPU-resident Engram hash tables & multi-step AQL burst state
        int32_t* eng_token_map_dev = nullptr;    // [vocab_size]
        int64_t* eng_mult_dev = nullptr;         // [2 * 4]
        int64_t* eng_primes_dev = nullptr;       // [2 * 24]
        int64_t* eng_offsets_dev = nullptr;      // [2 * 24]
        int32_t* aql_engram_hist = nullptr;      // [DSV41_AQL_MAX_BATCH * 4]
        int32_t* aql_burst_step_idx = nullptr;   // [1]
        int32_t* aql_burst_acc_counts = nullptr; // [DSV41_AQL_MAX_BURST_STEPS * DSV41_AQL_MAX_BATCH]
        int32_t* aql_burst_acc_tokens = nullptr; // [DSV41_AQL_MAX_BURST_STEPS * DSV41_AQL_MAX_BATCH * DSV41_AQL_MAX_ACC_STRIDE]
        float* aql_markov_margins = nullptr;     // [DSV41_AQL_MAX_BATCH * DSPARK_BLOCK] exact top1-top2 logit margins
        int32_t* aql_valid_rows_mask = nullptr;  // [4] {M_active_or_-1, mask_lo, mask_hi, 0} GPU-resident MoE compaction/mask
        int32_t* aql_active_w = nullptr;         // [DSV41_AQL_MAX_BATCH] active verified rows per request (1..12)
        int32_t* aql_req_row_start = nullptr;    // [DSV41_AQL_MAX_BATCH] ragged row start offset per request
        int32_t* aql_ngram_ring = nullptr;       // [DSV41_AQL_MAX_BATCH * DSV41_AQL_NGRAM_CAP] GPU token ring for N-gram suffix extension
        int32_t* aql_ngram_len = nullptr;        // [DSV41_AQL_MAX_BATCH] valid token count in aql_ngram_ring
        // GPU-resident Tree Speculative Verification buffers (B=1..2, W=8/12/16, 100% lossless!)
        int32_t* aql_tree_out = nullptr;         // [2 * 3 * 16] {tok[W], parent[W], depth[W]} per req from Markov tree
        int32_t* aql_tree_parent = nullptr;      // [2 * 16] active verify rows' local parent indices
        uint32_t* aql_rad_ag_flags = nullptr;    // [136] peer-visible zero-init flags for TP8 AQL RAD All-Gather
        float* c2_kv_score_tree[3]{};            // [3] x [32 * 1024] per-C2-source scratch for race-free tree state compaction
        uint8_t** d_swa_kv_ptrs = nullptr;       // [40] device pointer table for parallel KV compaction
        uint8_t** d_mtp_swa_kv_ptrs = nullptr;   // [3] device pointer table for MTP SWA tail copy
        uint8_t** d_comp_kv_ptrs = nullptr;      // [4] device pointer table: comp_kv_cache[0..3]
        uint8_t** d_idx_k_ptrs = nullptr;        // [4] device pointer table: idx_k_cache[0..3]
        float** d_c2_state_ptrs = nullptr;       // [3] device pointer table: c2_state_pool[0..2]
        const float** d_c2_scratch_ptrs = nullptr; // [3] device pointer table: c2_kv_score_tree[0..2]
        float* sub_out_f32 = nullptr;            // [MAX_PREFILL_MOE_TILE, H_DIM] FP32 sh_w2 + routed atomicAdd
        int32_t* hb_row_base = nullptr;          // [HB_VERIFY_ROWS] ragged tree root row index per batch row
        int32_t* hb_row_req_idx = nullptr;       // [HB_VERIFY_ROWS] ragged tree request index [0..B-1] per batch row
        hipEvent_t ev_hb_main = nullptr;         // Dual-stream overlap: main->aux handoff event
        hipEvent_t ev_hb_sh = nullptr;           // Dual-stream overlap: shared expert sub_out_f32 ready event
        hipEvent_t ev_hb_mix = nullptr;          // Dual-stream overlap: mhc_mix_gemm prefill_hc_mixes ready event
    };
    struct HostEngramTable {
        int layer_id = -1;
        int64_t total_rows = 0;
        bool use_gpu_zerocopy = false;
        struct RankShard {
            int64_t row_lo = 0;
            int64_t row_hi = 0;
            const uint8_t* weight_host = nullptr;
            size_t weight_bytes = 0;
            void* weight_dev_ptr = nullptr;
            const uint8_t* scale_host = nullptr;
            size_t scale_bytes = 0;
            void* scale_dev_ptr = nullptr;
            bool registered_w = false;
            void* anon_buf = nullptr;
            size_t anon_bytes = 0;
        };
        RankShard shards[kMaxGpus];
    };
    std::vector<std::unique_ptr<SafetensorsFile>> persistent_engram_sfs_;
    void host_engram_gather_upload(int eng_idx, int M, const int64_t* h_hashes, hipStream_t streams[kMaxGpus]);

    // Zero-Graph 4-GPU HSA/AQL Compiled Program Caches (zero hipGraphCreate / hipGraphLaunch!)
    // Programs are compiled directly to HBM3e kernarg slabs + AqlOpDesc arrays in <0.2 ms.
    std::unordered_map<int64_t, int> aql_target_progs_;
    std::unordered_map<int64_t, int> aql_draft_progs_;
    std::unordered_map<int64_t, int> aql_fused_spec_progs_;  // single-step & multi-step burst!
    bool aql_enabled_ = false;

    // Pinned host staging buffer for zero-overhead H2D/D2H on verify/draft/burst steps
    struct PinnedStepStaging {
        static constexpr int kMaxHbRows = MAX_BATCH * DSPARK_VERIFY_W;  // 1536
        int32_t ids[MAX_VERIFY_ROWS];
        int32_t pos[MAX_VERIFY_ROWS];
        int32_t loc[MAX_VERIFY_ROWS];
        int32_t swa_loc[MAX_VERIFY_ROWS];
        int32_t req[MAX_VERIFY_ROWS];
        int32_t c2_loc[MAX_VERIFY_ROWS];
        int64_t tv_cand[MAX_VERIFY_ROWS];
        int32_t engram_hist[DSV41_AQL_MAX_BATCH * 4];
        int32_t burst_step_init[2];
        int32_t valid_rows_all[4];
        int32_t active_w_all[DSV41_AQL_MAX_BATCH];
        int32_t req_row_start_all[DSV41_AQL_MAX_BATCH];
        int32_t tree_parent[MAX_VERIFY_ROWS];
        int32_t ngram_ring[DSV41_AQL_MAX_BATCH * DSV41_AQL_NGRAM_CAP];
        int32_t ngram_len[DSV41_AQL_MAX_BATCH];
        int32_t burst_acc_counts[DSV41_AQL_MAX_BURST_STEPS * DSV41_AQL_MAX_BATCH];
        int32_t burst_acc_tokens[DSV41_AQL_MAX_BURST_STEPS * DSV41_AQL_MAX_BATCH * DSV41_AQL_MAX_ACC_STRIDE];
        int64_t argmax_out[MAX_VERIFY_ROWS];
        int64_t draft_out[MAX_BATCH * 8];
        // Pinned staging for High-Batch TP4 (B=9..256, zero pageable H2D/D2H stalls!)
        int32_t hb_ids[kMaxHbRows];
        int32_t hb_pos[kMaxHbRows];
        int32_t hb_loc[kMaxHbRows];
        int32_t hb_swa_loc[kMaxHbRows];
        int32_t hb_req[kMaxHbRows];
        int32_t hb_c2_loc[kMaxHbRows];
        int32_t hb_kpos[kMaxHbRows];
        int32_t hb_kslot[kMaxHbRows];
        int32_t hb_engram_hist[MAX_BATCH * 4];
        int32_t hb_keep[kMaxHbRows];
        int32_t hb_cp[kMaxHbRows];
        int32_t hb_cl[kMaxHbRows];
        int32_t hb_draft_ids[MAX_BATCH * DSPARK_BLOCK];
        int32_t hb_draft_pos[MAX_BATCH * DSPARK_BLOCK];
        int32_t hb_draft_loc[MAX_BATCH * DSPARK_BLOCK];
        int32_t hb_draft_rs[MAX_BATCH];
        int32_t hb_draft_apos[MAX_BATCH];
        int64_t hb_draft_anc[MAX_BATCH];
        float   hb_draft_temps[MAX_BATCH];
        int64_t hb_draft_out[MAX_BATCH * DSPARK_BLOCK];
        float   hb_argmax_val[kMaxGpus][kMaxHbRows];
        int32_t hb_argmax_idx[kMaxGpus][kMaxHbRows];
        int64_t hb_sacc_offsets[MAX_BATCH / 16 + 1];
        int32_t hb_sacc_correct[MAX_BATCH];
        int64_t hb_sacc_bonus[MAX_BATCH];
        int32_t hb_tree_par[kMaxHbRows];
        int32_t hb_row_base[kMaxHbRows];
        int32_t hb_row_req_idx[kMaxHbRows];
        int32_t hb_tree_out[MAX_BATCH * 4 * 8];
        int32_t hb_keep_src[kMaxHbRows];
        int32_t hb_keep_dst[kMaxHbRows];
        int32_t hb_keep_swa_src[kMaxHbRows];
        int32_t hb_keep_swa_dst[kMaxHbRows];
        int32_t hb_keep_req[kMaxHbRows];
    };
    PinnedStepStaging* pinned_step_ = nullptr;
    struct PendingHbDraft {
        bool active = false;
        bool do_store_logits = false;
        int tree_w = 0;
        int draft_block = DSPARK_BLOCK;
        std::vector<std::string> req_ids;
        hipEvent_t ev = nullptr;
    };
    PendingHbDraft pending_hb_draft_;
    struct ResolvedHbTree {
        int w = 0;
        std::array<int32_t, 8> tok{};
        std::array<int32_t, 8> par{};
        std::array<int32_t, 8> dep{};
        std::array<float, 8> prob{};
    };
    std::unordered_map<std::string, std::array<int32_t, DSPARK_BLOCK>> resolved_hb_drafts_;
    std::unordered_map<std::string, ResolvedHbTree> resolved_hb_trees_;
    void drain_pending_hb_draft();
    void apply_resolved_hb_drafts(const std::vector<GenerationRequest*>& reqs);

    // In-flight state for 1-step-ahead async AQL shadow streaming (CPU SSE overlaps GPU execution!)
    struct InflightAqlBatch {
        bool active = false;
        int prog_id = -1;
        int B = 0;
        int verify_w = DSPARK_VERIFY_W;  // acc_tokens stride & max acc per step (6 for tree/ragged, else chain W)
        int prog_w = DSPARK_VERIFY_W;    // average verify rows per req in AQL program (M = B * prog_w)
        int tree_w = 0;                  // 0 = chain/ragged, 8/12/16 = GPU-resident K=2 Parallel-Beam Markov Tree!
        int draft_block = DSPARK_BLOCK;  // causal DSpark draft rows/req (5 for B<=3, 4 for B=4..12, 3 for B=13..16!)
        bool ragged_mode = false;        // true = Batch-Wide Best-First Ragged Allocation (max 6/req inside fixed M=B*prog_w!)
        bool stoch_tree = false;         // true = Lossless T>0 multi-child without-replacement stochastic tree burst!
        int burst_steps = 0;
        int c1_bucket = 0;
        int c2_bucket = 0;
        std::vector<GenerationRequest*> reqs;
        std::vector<int> start_pos;
        std::chrono::steady_clock::time_point t0{};
    };
    InflightAqlBatch inflight_;
    std::string live_stoch_req_id_;
    int live_stoch_committed_len_ = -1;

    // Zero-graph HSA/AQL program builders (compile once per bucket into HBM3e, 0 HIP graphs)
    int get_or_build_aql_target_prog(
        int M, int W, int lmax_c2, int lmax_c1, bool has_extra,
        bool capture_dspark_feat, bool run_greedy_tv_head, bool run_sharded_accept,
        bool use_targeted_cand, bool gpu_engram_hash);
    int get_or_build_aql_draft_prog(int B, bool has_sampled, bool store_logits, bool use_disjoint_draft_bufs);
    int get_or_build_aql_fused_spec_prog(int B, int W, int lmax_c2, int lmax_c1, bool with_burst_advance, bool tree_mode = false, bool stoch_tree = false);
    bool can_run_aql_greedy_burst(const std::vector<GenerationRequest*>& reqs) const;
    int clamp_aql_burst_steps(
        const std::vector<GenerationRequest*>& reqs, int requested_steps, int& out_c1, int& out_c2) const;
    bool launch_aql_greedy_burst_async(
        const std::vector<GenerationRequest*>& reqs, int burst_steps, bool is_shadow_continue);
    std::unordered_map<std::string, StepOutput> collect_aql_greedy_burst();
    void destroy_all_aql_progs();
    struct ReqRuntimeState {
        int slot_id = -1;                        // row in req_to_token & c2_state_pool [0..MAX_BATCH-1]
        int32_t engram_hist[3] = {2, 2, 2};      // oldest-first 3 predecessor tokens
        int committed_len = 0;                   // tokens committed to SWA/comp/DSpark KV
        std::vector<int8_t> token_types;         // Dsv41TokenType for VL image spans (empty for text-only)
        int last_synced_len = 0;                 // len synced into req_to_token[slot_id]
        int swa_ring = -1;                       // assigned decoupled SWA ring slot synced into req_swa_ring[slot_id]
        bool has_draft_logits = false;           // true when draft_logits_cache[slot_id] matches pending_draft_tokens
        int hb_tree_w = 0;                       // 0=linear chain, 4/5/6/8=high-batch best-first K2 tree!
        std::array<int32_t, 8> hb_tree_tok{};
        std::array<int32_t, 8> hb_tree_par{};
        std::array<int32_t, 8> hb_tree_dep{};
        std::array<float, 8> hb_tree_prob{};
    };
    void parse_hf_config(const Json& hf_cfg);
    void init_gpu_workspaces_and_kv();
    void load_weights_from_safetensors();
    void precompute_rope_tables();
    void free_all_gpu_and_host();

    int acquire_req_slot(const std::string& req_id);
    void sync_req_to_token(int slot_id, const std::vector<int32_t>& kv_slots, int len);
    void sync_req_swa_ring(int slot_id, int swa_ring);
    int resolve_swa_ring(const GenerationRequest& req, int req_slot) const;
    int32_t swa_ring_slot_for_pos(int swa_ring, int pos) const {
        return KV_PAGE_SIZE + swa_ring * swa_ring_stride_ + (pos & (swa_ring_stride_ - 1));
    }
    // Core compute helpers (TP4/TP8 across all GPUs)
    void tp_allreduce_bf16(uint16_t* bufs[kMaxGpus], int elems);
    void tp_allreduce_bf16_stream(int r, uint16_t* const bufs[kMaxGpus], uint16_t* dst, int elems, hipStream_t st);
    void run_prefill_layers_range(
        int l_begin, int l_end, int M, int start_pos,
        bool has_vl_tokens, const std::array<const int64_t*, 2>& engram_h,
        bool capture_dspark_feat,
        int hb_tree_b = 0, int hb_tree_w = 0,
        const int32_t* hb_row_base = nullptr,
        const std::vector<LayerTransferHandle>* h2d_handles = nullptr);
    void run_prefill_layer(
        int layer_id, int M, int start_pos, int req_slot,
        const int32_t* h_tokens, const int32_t* h_slots,
        bool has_vl_tokens, const int64_t* h_engram_hashes,
        bool capture_dspark_feat);
    void run_decode_verify_forward(
        const std::vector<GenerationRequest*>& reqs, int W,
        const std::vector<int32_t>& h_tokens,
        const std::vector<int32_t>& h_positions,
        const std::vector<int32_t>& h_slots,
        const std::vector<int32_t>& h_swa_slots,
        const std::vector<int32_t>& h_req_slots,
        const std::vector<int64_t>& h_engram_hashes,
        bool capture_dspark_feat,
        bool run_greedy_tv_head,
        bool run_sharded_accept,
        std::vector<int32_t>& out_sacc_correct,
        std::vector<int64_t>& out_sacc_bonus,
        std::vector<int32_t>& out_greedy_ids,
        const int32_t* hb_tree_par = nullptr,
        const int32_t* hb_row_base = nullptr,
        const int32_t* hb_row_req_idx = nullptr);
    void run_dspark_commit_kv(
        int M, const int32_t* h_positions, const int32_t* h_slots,
        bool from_prefill_dspark_feat = false, bool use_gathered_peer_feat = false);
    void run_dspark_draft_batch(
        const std::vector<GenerationRequest*>& reqs,
        const std::vector<int32_t>& anchor_tokens,
        const std::vector<int32_t>& anchor_positions,
        bool store_draft_logits,
        std::vector<std::vector<int32_t>>& out_drafts,
        bool async_overlap = false);
    void ensure_idx_scores_cap(int r, int M, int lmax);
    struct GpuSampleJob {
        GenerationRequest* req = nullptr;
        int row_start = 0;
        int block_size = 1;
        bool has_draft = false;
        const int32_t* draft_cands = nullptr;
        int generated_base = 0;
    };
    void sample_rows_gpu_zero_d2h(
        const std::vector<GpuSampleJob>& jobs,
        int total_rows,
        bool compute_lm_head,
        std::vector<std::vector<int32_t>>& out_accepted,
        std::vector<std::vector<TokenLogprobInfo>>& out_logprobs);

    LaminarConfig cfg_;
    Json hf_cfg_;
    int tp_size_ = 4;
    int vocab_size_ = 129280;
    int num_layers_ = NUM_LAYERS;
    int max_pos_embed_ = 1048576;
    float norm_eps_ = 1e-20f;
    float hc_eps_ = 1e-6f;
    int hc_sinkhorn_iters_ = 20;
    float route_scale_ = 1.5f;
    float swiglu_limit_ = 10.0f;
    float rope_theta_ = 10000.0f;
    float compress_rope_theta_ = 160000.0f;
    float rope_factor_ = 16.0f;
    float rope_beta_fast_ = 32.0f;
    float rope_beta_slow_ = 1.0f;
    int orig_max_pos_ = 65536;
    int32_t dspark_noise_token_id_ = 128799;
    bool dspark_enabled_ = true;
    bool swa_ring_pool_ = true;
    int swa_ring_stride_ = 256;
    int swa_ring_num_rings_ = 128;
    int kv_pool_tokens_ = 65536;
    int max_kv_pages_ = 1024;
    int max_comp_pages_ = 1024;
    int swa_max_pages_ = 1024;
    int32_t swa_pf_tmp_base_ = 0;
    int32_t swa_draft_tmp_base_ = 0;
    int32_t swa_tree_tmp_base_ = 0;
    int32_t swa_hb_tree_tmp_base_ = 0;
    std::shared_ptr<KVTransferBackend> kv_xfer_;
    std::shared_ptr<StateTransferBackend> swa_state_xfer_;
    std::vector<int> compress_ratios_;
    std::unordered_set<int> kv_source_set_;
    std::unordered_set<int> index_source_set_;
    std::unordered_set<int> dspark_target_set_;
    int candidate_source_layer_ = 20;

    std::unordered_set<int32_t> eos_ids_;
    BpeTokenizer tokenizer_;
    Dsv41VisionConfig vision_cfg_;
    static constexpr int C2_RING_SIZE = 16;      // >= 6 (DSPARK_VERIFY_W), power-of-2 ring per request for C2 state
    int kv_src_layer_for_layer_[NUM_LAYERS] = {};// maps layer_id -> kv_src_idx (0..3) or -1
    int kv_src_layers_[4] = {2, 8, 14, 20};
    int dspark_target_layers_[3] = {37, 38, 39};
    int32_t pad_token_id_ = 2;
    Dsv41EngramConfig engram_cfg_;
    Dsv41EngramHasher engram_hasher_;
    DeepSeekV41VisionGpu vision_gpu_;

    rt::GpuRuntime gpu_rt_;
    DeepSeekV41Runtime dsv_rt_;
    uint32_t* pinned_guard_ = nullptr;

    PerGpuState gpus_[kMaxGpus];
    HostEngramTable engram_tables_[2];
    bool engram_loaded_ = false;
    bool loaded_ = false;

    std::mutex req_state_mu_;
    std::unordered_map<std::string, ReqRuntimeState> req_states_;
    ReqRuntimeState* slot_to_state_[MAX_BATCH] = {};
    bool req_slot_used_[MAX_BATCH] = {};
    int32_t draft_tmp_slot_base_ = 0;            // reserved top slots of kv_pool for DSpark bidirectional draft block
    struct PrefillSliceState {
        bool active = false;
        std::string req_id;
        int start = 0;
        int end = 0;
        bool last = false;
        bool vl = false;
        int slot_id = -1;
        int next_layer = 0;
        std::vector<int32_t> pos;
        std::vector<int32_t> loc;
        std::vector<int32_t> swa_loc;
        int swa_ring = -1;
        LayerTransferHandle h2d_handle{};
        std::array<std::vector<int64_t>, 2> engram_h;
    };
    PrefillSliceState prefill_slice_;
    int64_t sacc_philox_step_ = 0;
    int64_t markov_philox_step_ = 0;
    uint32_t ar_xgmi_epoch_ = 0;
};

void register_deepseek_v41_package(ModelRegistry& registry);

}  // namespace laminar::dsv41
