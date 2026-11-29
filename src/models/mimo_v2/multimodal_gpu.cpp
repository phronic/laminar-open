// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/mimo_v2/multimodal_gpu.hpp"

#include "laminar/runtime/gpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace laminar::mimo {

namespace {

template <typename T>
T* dev_alloc(size_t n, std::vector<void*>& pool) {
    T* p = nullptr;
    if (hipMalloc(&p, n * sizeof(T)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed in MiMoMultimodalEncoders");
    }
    pool.push_back(p);
    return p;
}

template <typename T>
T* dev_tmp(size_t n) {
    T* p = nullptr;
    if (hipMalloc(&p, n * sizeof(T)) != hipSuccess) {
        throw std::runtime_error("hipMalloc temp failed in MiMoMultimodalEncoders");
    }
    return p;
}

void build_1d_rope_f32(std::vector<float>& cos_out, std::vector<float>& sin_out, int L, int head_dim, double theta) {
    int half = head_dim / 2;
    cos_out.resize(static_cast<size_t>(L) * head_dim);
    sin_out.resize(static_cast<size_t>(L) * head_dim);
    std::vector<double> inv(half);
    for (int i = 0; i < half; ++i) inv[i] = 1.0 / std::pow(theta, (2.0 * i) / static_cast<double>(head_dim));
    for (int t = 0; t < L; ++t) {
        for (int i = 0; i < half; ++i) {
            double a = t * inv[i];
            float c = static_cast<float>(std::cos(a));
            float s = static_cast<float>(std::sin(a));
            cos_out[static_cast<size_t>(t) * head_dim + i] = c;
            cos_out[static_cast<size_t>(t) * head_dim + half + i] = c;
            sin_out[static_cast<size_t>(t) * head_dim + i] = s;
            sin_out[static_cast<size_t>(t) * head_dim + half + i] = s;
        }
    }
}

}  // namespace

MiMoMultimodalEncoders::~MiMoMultimodalEncoders() {
    (void)hipSetDevice(0);
    for (void* p : allocs_) (void)hipFree(p);
}

uint16_t* MiMoMultimodalEncoders::upload_bf16(const SafetensorsFile& sf, const std::string& key) {
    const auto& m = sf.meta(key);
    size_t n = m.nbytes / 2;
    uint16_t* d = dev_alloc<uint16_t>(n, allocs_);
    (void)hipMemcpyAsync(d, sf.data(key), m.nbytes, hipMemcpyHostToDevice, stream_);
    return d;
}

float* MiMoMultimodalEncoders::upload_f32(const SafetensorsFile& sf, const std::string& key) {
    const auto& m = sf.meta(key);
    size_t n = m.nbytes / 4;
    float* d = dev_alloc<float>(n, allocs_);
    (void)hipMemcpyAsync(d, sf.data(key), m.nbytes, hipMemcpyHostToDevice, stream_);
    return d;
}

void MiMoMultimodalEncoders::load(
    const Json& hf_config,
    const SafetensorsFile& shard0,
    const std::string& audio_tokenizer_dir,
    bool enable_vision,
    bool enable_audio,
    rocblas_handle blas0,
    hipStream_t stream0) {
    blas_ = blas0;
    stream_ = stream0;
    (void)hipSetDevice(0);

    // 1. Load Vision ViT weights from shard0
    if (enable_vision && hf_config.at("vision_config").is_object() && shard0.contains("visual.patch_embed.proj.weight")) {
        const Json& vc = hf_config.at("vision_config");
        v_dim_ = static_cast<int>(vc.at("hidden_size").as_int(1280));
        v_inter_ = static_cast<int>(vc.at("intermediate_size").as_int(4608));
        v_heads_ = static_cast<int>(vc.at("num_heads").as_int(32));
        v_kv_ = static_cast<int>(vc.at("num_key_value_heads").as_int(8));
        v_hdim_ = static_cast<int>(vc.at("qk_channels").as_int(64));
        v_merge_ = static_cast<int>(vc.at("spatial_merge_size").as_int(2));
        v_win_ = static_cast<int>(vc.at("visual_token_window_size").as_int(64));
        v_out_ = static_cast<int>(vc.at("out_hidden_size").as_int(4096));
        v_eps_ = static_cast<float>(vc.at("rms_norm_eps").as_double(1e-6));
        int depth = static_cast<int>(vc.at("depth").as_int(28));
        bool use_sink = vc.at("use_sink").as_bool(true);
        std::unordered_set<int> full_idx;
        for (const auto& v : vc.at("fullatt_block_indexes").as_array()) full_idx.insert(static_cast<int>(v.as_int()));
        std::vector<int> wtypes(depth, -1);
        const auto& wt_arr = vc.at("vit_window_attn_types").as_array();
        for (size_t i = 0; i < wt_arr.size() && i < wtypes.size(); ++i) wtypes[i] = static_cast<int>(wt_arr[i].as_int());

        v_patch_w_ = upload_bf16(shard0, "visual.patch_embed.proj.weight");
        v_blocks_.resize(depth);
        for (int i = 0; i < depth; ++i) {
            std::string p = "visual.blocks." + std::to_string(i) + ".";
            auto& b = v_blocks_[i];
            b.norm1 = upload_bf16(shard0, p + "norm1.weight");
            b.norm2 = upload_bf16(shard0, p + "norm2.weight");
            b.qkv_w = upload_bf16(shard0, p + "attn.qkv.weight");
            b.qkv_b = upload_bf16(shard0, p + "attn.qkv.bias");
            b.proj_w = upload_bf16(shard0, p + "attn.proj.weight");
            b.proj_b = upload_bf16(shard0, p + "attn.proj.bias");
            b.full_attn = full_idx.count(i) > 0;
            b.window_type = wtypes[i];
            if (use_sink && !b.full_attn && shard0.contains(p + "attn.sinks")) {
                b.sinks = upload_bf16(shard0, p + "attn.sinks");
            }
            b.gate_w = upload_bf16(shard0, p + "mlp.gate_proj.weight");
            b.gate_b = upload_bf16(shard0, p + "mlp.gate_proj.bias");
            b.up_w = upload_bf16(shard0, p + "mlp.up_proj.weight");
            b.up_b = upload_bf16(shard0, p + "mlp.up_proj.bias");
            b.down_w = upload_bf16(shard0, p + "mlp.down_proj.weight");
            b.down_b = upload_bf16(shard0, p + "mlp.down_proj.bias");
        }
        v_merger_ln_ = upload_bf16(shard0, "visual.merger.ln_q.weight");
        if (shard0.contains("visual.merger.ln_q.bias")) {
            v_merger_ln_b_ = upload_bf16(shard0, "visual.merger.ln_q.bias");
        }
        v_merger_mlp0_ = upload_bf16(shard0, "visual.merger.mlp.0.weight");
        if (shard0.contains("visual.merger.mlp.0.bias")) {
            v_merger_mlp0_b_ = upload_bf16(shard0, "visual.merger.mlp.0.bias");
        }
        v_merger_mlp2_ = upload_bf16(shard0, "visual.merger.mlp.2.weight");
        if (shard0.contains("visual.merger.mlp.2.bias")) {
            v_merger_mlp2_b_ = upload_bf16(shard0, "visual.merger.mlp.2.bias");
        }
        vision_loaded_ = true;
    }

    // 2. Load Audio Projector (from shard0) + Audio Tokenizer Encoder (from audio_tokenizer/model.safetensors)
    namespace fs = std::filesystem;
    if (enable_audio && hf_config.at("audio_config").is_object() && !audio_tokenizer_dir.empty() &&
        fs::exists(fs::path(audio_tokenizer_dir) / "model.safetensors") &&
        shard0.contains("speech_embeddings.0.weight")) {
        const Json& ac = hf_config.at("audio_config");
        ap_channels_ = static_cast<int>(ac.at("audio_channels").as_int(20));
        ap_group_ = static_cast<int>(ac.at("group_size").as_int(4));
        ap_dim_ = static_cast<int>(ac.at("input_local_dim").as_int(1024));
        ap_heads_ = static_cast<int>(ac.at("input_local_attn_heads").as_int(16));
        ap_inter_ = static_cast<int>(ac.at("input_local_intermediate_size").as_int(4096));
        ap_out_ = static_cast<int>(ac.at("out_hidden_size").as_int(4096));
        int ap_nl = static_cast<int>(ac.at("input_local_layers").as_int(6));

        speech_embs_.resize(ap_channels_);
        for (int ch = 0; ch < ap_channels_; ++ch) {
            speech_embs_[ch] = upload_bf16(shard0, "speech_embeddings." + std::to_string(ch) + ".weight");
        }
        ap_layers_.resize(ap_nl);
        for (int i = 0; i < ap_nl; ++i) {
            std::string p = "audio_encoder.input_local_transformer.layers." + std::to_string(i) + ".";
            auto& l = ap_layers_[i];
            l.in_norm = upload_bf16(shard0, p + "input_layernorm.weight");
            l.post_norm = upload_bf16(shard0, p + "post_attention_layernorm.weight");
            l.q_w = upload_bf16(shard0, p + "self_attn.q_proj.weight");
            l.q_b = upload_bf16(shard0, p + "self_attn.q_proj.bias");
            l.k_w = upload_bf16(shard0, p + "self_attn.k_proj.weight");
            l.k_b = upload_bf16(shard0, p + "self_attn.k_proj.bias");
            l.v_w = upload_bf16(shard0, p + "self_attn.v_proj.weight");
            l.v_b = upload_bf16(shard0, p + "self_attn.v_proj.bias");
            l.o_w = upload_bf16(shard0, p + "self_attn.o_proj.weight");
            l.gate_w = upload_bf16(shard0, p + "mlp.gate_proj.weight");
            l.up_w = upload_bf16(shard0, p + "mlp.up_proj.weight");
            l.down_w = upload_bf16(shard0, p + "mlp.down_proj.weight");
        }
        ap_norm_ = upload_bf16(shard0, "audio_encoder.input_local_transformer.norm.weight");
        ap_proj0_ = upload_bf16(shard0, "audio_encoder.projection.mlp.0.weight");
        ap_proj2_ = upload_bf16(shard0, "audio_encoder.projection.mlp.2.weight");

        // Load audio_tokenizer encoder
        Json at_cfg = Json::parse_file((fs::path(audio_tokenizer_dir) / "config.json").string());
        SafetensorsFile at_sf((fs::path(audio_tokenizer_dir) / "model.safetensors").string());
        at_dim_ = static_cast<int>(at_cfg.at("d_model").as_int(1024));
        at_heads_ = static_cast<int>(at_cfg.at("encoder_attention_heads").as_int(16));
        at_ffn_ = static_cast<int>(at_cfg.at("encoder_ffn_dim").as_int(4096));
        at_skip_ = static_cast<int>(at_cfg.at("encoder_skip_layer_id").as_int(3));
        at_avg_ = static_cast<int>(at_cfg.at("avg_pooler").as_int(2));
        int at_nl = static_cast<int>(at_cfg.at("encoder_layers").as_int(24));
        int swa_per = static_cast<int>(at_cfg.at("swa_per_block").as_int(2));
        int win0 = static_cast<int>(at_cfg.at("encoder_attn_window_size")[0].as_int(128));

        at_conv1_w_ = upload_bf16(at_sf, "encoder.conv1.weight");
        at_conv1_b_ = upload_bf16(at_sf, "encoder.conv1.bias");
        at_conv2_w_ = upload_bf16(at_sf, "encoder.conv2.weight");
        at_conv2_b_ = upload_bf16(at_sf, "encoder.conv2.bias");
        at_layers_.resize(at_nl);
        for (int i = 0; i < at_nl; ++i) {
            std::string p = "encoder.layers." + std::to_string(i) + ".";
            auto& l = at_layers_[i];
            l.attn_ln_w = upload_bf16(at_sf, p + "self_attn_layer_norm.weight");
            l.attn_ln_b = upload_bf16(at_sf, p + "self_attn_layer_norm.bias");
            l.q_w = upload_bf16(at_sf, p + "self_attn.q_proj.weight");
            l.q_b = upload_bf16(at_sf, p + "self_attn.q_proj.bias");
            l.k_w = upload_bf16(at_sf, p + "self_attn.k_proj.weight");
            l.v_w = upload_bf16(at_sf, p + "self_attn.v_proj.weight");
            l.v_b = upload_bf16(at_sf, p + "self_attn.v_proj.bias");
            l.o_w = upload_bf16(at_sf, p + "self_attn.out_proj.weight");
            l.o_b = upload_bf16(at_sf, p + "self_attn.out_proj.bias");
            l.ffn_ln_w = upload_bf16(at_sf, p + "final_layer_norm.weight");
            l.ffn_ln_b = upload_bf16(at_sf, p + "final_layer_norm.bias");
            l.fc1_w = upload_bf16(at_sf, p + "fc1.weight");
            l.fc1_b = upload_bf16(at_sf, p + "fc1.bias");
            l.fc2_w = upload_bf16(at_sf, p + "fc2.weight");
            l.fc2_b = upload_bf16(at_sf, p + "fc2.bias");
            l.window = (i % swa_per < swa_per - 1) ? win0 : -1;
        }
        at_ln_w_ = upload_bf16(at_sf, "encoder.layer_norm.weight");
        at_ln_b_ = upload_bf16(at_sf, "encoder.layer_norm.bias");
        at_ds_w_ = upload_bf16(at_sf, "encoder.down_sample_layer.0.weight");
        at_ds_ln_w_ = upload_bf16(at_sf, "encoder.down_sample_norm.weight");
        at_ds_ln_b_ = upload_bf16(at_sf, "encoder.down_sample_norm.bias");

        const auto& bins_arr = at_cfg.at("codebook_size").as_array();
        at_codebooks_.clear();
        for (size_t q = 0; q < bins_arr.size(); ++q) {
            std::string k = "encoder.quantizer.vq.layers." + std::to_string(q) + "._codebook.embed";
            int bins = static_cast<int>(bins_arr[q].as_int());
            at_codebooks_.emplace_back(upload_f32(at_sf, k), bins);
        }
        audio_loaded_ = true;
    }
    (void)hipStreamSynchronize(stream_);
}

std::vector<uint16_t> MiMoMultimodalEncoders::encode_visual(const std::vector<PreprocessedVisual>& items) {
    if (!vision_loaded_ || items.empty()) return {};
    (void)hipSetDevice(0);
    (void)rocblas_set_stream(blas_, stream_);

    std::vector<uint16_t> all_out;
    const int merge_u = v_merge_ * v_merge_;
    const int qkv_dim = (v_heads_ + 2 * v_kv_) * v_hdim_;

    for (const auto& item : items) {
        const int seq_per_frame = item.grid_h * item.grid_w;
        const int N = item.grid_t * seq_per_frame;
        if (N <= 0 || item.flat_patches.empty()) continue;
        const int patch_dim = static_cast<int>(item.flat_patches.size()) / N;
        const int n_groups = N / merge_u;
        // Build 2D vision RoPE (row-order and col-order)
        int half_d = v_hdim_ / 2;  // 32 -> 16 freqs for h + 16 freqs for w
        int q_freqs = half_d / 2;  // 16
        std::vector<float> inv_f(q_freqs);
        for (int i = 0; i < q_freqs; ++i) inv_f[i] = 1.0f / std::pow(10000.0f, (2.0f * i) / static_cast<float>(half_d));

        std::vector<float> row_cos(static_cast<size_t>(N) * v_hdim_);
        std::vector<float> row_sin(static_cast<size_t>(N) * v_hdim_);
        int idx = 0;
        for (int t = 0; t < item.grid_t; ++t) {
            for (int bh = 0; bh < item.grid_h / v_merge_; ++bh) {
                for (int bw = 0; bw < item.grid_w / v_merge_; ++bw) {
                    for (int mh = 0; mh < v_merge_; ++mh) {
                        for (int mw = 0; mw < v_merge_; ++mw) {
                            int hp = bh * v_merge_ + mh;
                            int wp = bw * v_merge_ + mw;
                            for (int f = 0; f < q_freqs; ++f) {
                                float ah = hp * inv_f[f], aw = wp * inv_f[f];
                                float ch = std::cos(ah), sh = std::sin(ah);
                                float cw = std::cos(aw), sw = std::sin(aw);
                                size_t base = static_cast<size_t>(idx) * v_hdim_;
                                row_cos[base + f] = ch;
                                row_cos[base + q_freqs + f] = cw;
                                row_cos[base + half_d + f] = ch;
                                row_cos[base + half_d + q_freqs + f] = cw;
                                row_sin[base + f] = sh;
                                row_sin[base + q_freqs + f] = sw;
                                row_sin[base + half_d + f] = sh;
                                row_sin[base + half_d + q_freqs + f] = sw;
                            }
                            ++idx;
                        }
                    }
                }
            }
        }

        // Column-major window index over merged groups
        int lh = item.grid_h / v_merge_, lw = item.grid_w / v_merge_;
        std::vector<int32_t> col_idx(n_groups), rev_idx(n_groups);
        int g = 0;
        for (int t = 0; t < item.grid_t; ++t) {
            for (int c = 0; c < lw; ++c) {
                for (int r = 0; r < lh; ++r) {
                    col_idx[g++] = t * lh * lw + r * lw + c;
                }
            }
        }
        for (int i = 0; i < n_groups; ++i) rev_idx[col_idx[i]] = i;

        std::vector<float> col_cos(row_cos.size()), col_sin(row_sin.size());
        for (int i = 0; i < n_groups; ++i) {
            int sg = col_idx[i];
            std::memcpy(&col_cos[static_cast<size_t>(i) * merge_u * v_hdim_],
                        &row_cos[static_cast<size_t>(sg) * merge_u * v_hdim_],
                        sizeof(float) * merge_u * v_hdim_);
            std::memcpy(&col_sin[static_cast<size_t>(i) * merge_u * v_hdim_],
                        &row_sin[static_cast<size_t>(sg) * merge_u * v_hdim_],
                        sizeof(float) * merge_u * v_hdim_);
        }

        // Device buffers for this image/video
        float* d_pv = dev_tmp<float>(item.flat_patches.size());
        float* d_rcos = dev_tmp<float>(row_cos.size());
        float* d_rsin = dev_tmp<float>(row_sin.size());
        float* d_ccos = dev_tmp<float>(col_cos.size());
        float* d_csin = dev_tmp<float>(col_sin.size());
        int32_t* d_cidx = dev_tmp<int32_t>(n_groups);
        int32_t* d_ridx = dev_tmp<int32_t>(n_groups);
        uint16_t* d_x = dev_tmp<uint16_t>(static_cast<size_t>(N) * v_dim_);
        uint16_t* d_tmp = dev_tmp<uint16_t>(static_cast<size_t>(N) * v_dim_);
        uint16_t* d_qkv = dev_tmp<uint16_t>(static_cast<size_t>(N) * qkv_dim);
        uint16_t* d_att = dev_tmp<uint16_t>(static_cast<size_t>(N) * v_heads_ * v_hdim_);
        uint16_t* d_proj = dev_tmp<uint16_t>(static_cast<size_t>(N) * v_dim_);
        uint16_t* d_mlp1 = dev_tmp<uint16_t>(static_cast<size_t>(N) * v_inter_);
        uint16_t* d_mlp2 = dev_tmp<uint16_t>(static_cast<size_t>(N) * v_inter_);
        uint16_t* d_gu = dev_tmp<uint16_t>(static_cast<size_t>(N) * 2 * v_inter_);

        (void)hipMemcpyAsync(d_pv, item.flat_patches.data(), item.flat_patches.size() * sizeof(float), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(d_rcos, row_cos.data(), row_cos.size() * sizeof(float), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(d_rsin, row_sin.data(), row_sin.size() * sizeof(float), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(d_ccos, col_cos.data(), col_cos.size() * sizeof(float), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(d_csin, col_sin.data(), col_sin.size() * sizeof(float), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(d_cidx, col_idx.data(), n_groups * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(d_ridx, rev_idx.data(), n_groups * sizeof(int32_t), hipMemcpyHostToDevice, stream_);

        gpu::vision_conv3d_patch_embed(d_pv, v_patch_w_, d_x, N, patch_dim, v_dim_, blas_, stream_);

        bool in_col_order = false;
        for (size_t i = 0; i < v_blocks_.size(); ++i) {
            const auto& blk = v_blocks_[i];
            if (blk.window_type == 1 && !in_col_order) {
                gpu::vision_permute_merge_units(d_x, d_tmp, d_cidx, n_groups, merge_u, v_dim_, stream_);
                std::swap(d_x, d_tmp);
                in_col_order = true;
            } else if (blk.window_type != 1 && in_col_order) {
                gpu::vision_permute_merge_units(d_x, d_tmp, d_ridx, n_groups, merge_u, v_dim_, stream_);
                std::swap(d_x, d_tmp);
                in_col_order = false;
            }
            gpu::rmsnorm_bf16(d_x, blk.norm1, d_tmp, N, v_dim_, v_eps_, stream_);
            gpu::gemm_bf16_nt(blas_, N, qkv_dim, v_dim_, d_tmp, blk.qkv_w, d_qkv);
            gpu::add_bias_bf16_inplace(d_qkv, blk.qkv_b, N, qkv_dim, stream_);
            const float* cur_cos = in_col_order ? d_ccos : d_rcos;
            const float* cur_sin = in_col_order ? d_csin : d_rsin;
            // Attention runs independently per temporal slice (matching cu_seqlens = repeat_interleave(h*w, t))
            for (int t = 0; t < item.grid_t; ++t) {
                const size_t tok_off = static_cast<size_t>(t) * seq_per_frame;
                gpu::vision_rope_and_attn(
                    d_qkv + tok_off * qkv_dim,
                    cur_cos + tok_off * v_hdim_,
                    cur_sin + tok_off * v_hdim_,
                    blk.full_attn ? nullptr : blk.sinks,
                    d_att + tok_off * (v_heads_ * v_hdim_),
                    seq_per_frame, v_heads_, v_kv_, v_hdim_, v_win_, blk.full_attn, stream_);
            }
            gpu::gemm_bf16_nt(blas_, N, v_dim_, v_heads_ * v_hdim_, d_att, blk.proj_w, d_proj);
            gpu::add_bias_bf16_inplace(d_proj, blk.proj_b, N, v_dim_, stream_);
            gpu::add_bf16_inplace(d_x, d_proj, static_cast<size_t>(N) * v_dim_, stream_);

            gpu::rmsnorm_bf16(d_x, blk.norm2, d_tmp, N, v_dim_, v_eps_, stream_);
            gpu::gemm_bf16_nt(blas_, N, v_inter_, v_dim_, d_tmp, blk.gate_w, d_mlp1);
            gpu::add_bias_bf16_inplace(d_mlp1, blk.gate_b, N, v_inter_, stream_);
            gpu::gemm_bf16_nt(blas_, N, v_inter_, v_dim_, d_tmp, blk.up_w, d_mlp2);
            gpu::add_bias_bf16_inplace(d_mlp2, blk.up_b, N, v_inter_, stream_);
            // Pack gate + up into d_gu [N, 2*v_inter] in 2 strided 2D copies instead of 2*N per-row copies
            const size_t row_bytes = static_cast<size_t>(v_inter_) * sizeof(uint16_t);
            (void)hipMemcpy2DAsync(
                d_gu, row_bytes * 2, d_mlp1, row_bytes, row_bytes, N, hipMemcpyDeviceToDevice, stream_);
            (void)hipMemcpy2DAsync(
                d_gu + v_inter_, row_bytes * 2, d_mlp2, row_bytes, row_bytes, N, hipMemcpyDeviceToDevice, stream_);
            gpu::silu_mul_bf16(d_gu, d_mlp1, N, v_inter_, stream_);
            gpu::gemm_bf16_nt(blas_, N, v_dim_, v_inter_, d_mlp1, blk.down_w, d_proj);
            gpu::add_bias_bf16_inplace(d_proj, blk.down_b, N, v_dim_, stream_);
            gpu::add_bf16_inplace(d_x, d_proj, static_cast<size_t>(N) * v_dim_, stream_);
        }
        if (in_col_order) {
            gpu::vision_permute_merge_units(d_x, d_tmp, d_ridx, n_groups, merge_u, v_dim_, stream_);
            std::swap(d_x, d_tmp);
        }

        // PatchMerger: LayerNorm(v_dim) -> reshape [n_groups, 5120] -> Linear(5120, 5120) -> GELU -> Linear(5120, 4096)
        int merge_dim = v_dim_ * merge_u;
        uint16_t* d_m1 = dev_tmp<uint16_t>(static_cast<size_t>(n_groups) * merge_dim);
        uint16_t* d_out = dev_tmp<uint16_t>(static_cast<size_t>(n_groups) * v_out_);
        gpu::layernorm_bf16(d_x, v_merger_ln_, v_merger_ln_b_, d_tmp, N, v_dim_, v_eps_, stream_);
        gpu::gemm_bf16_nt(blas_, n_groups, merge_dim, merge_dim, d_tmp, v_merger_mlp0_, d_m1);
        if (v_merger_mlp0_b_) gpu::add_bias_bf16_inplace(d_m1, v_merger_mlp0_b_, n_groups, merge_dim, stream_);
        gpu::gelu_bf16_inplace(d_m1, static_cast<size_t>(n_groups) * merge_dim, stream_);
        gpu::gemm_bf16_nt(blas_, n_groups, v_out_, merge_dim, d_m1, v_merger_mlp2_, d_out);
        if (v_merger_mlp2_b_) gpu::add_bias_bf16_inplace(d_out, v_merger_mlp2_b_, n_groups, v_out_, stream_);
        size_t old_sz = all_out.size();
        all_out.resize(old_sz + static_cast<size_t>(n_groups) * v_out_);
        (void)hipMemcpyAsync(all_out.data() + old_sz, d_out, static_cast<size_t>(n_groups) * v_out_ * 2, hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);

        for (void* p : std::vector<void*>{d_pv, d_rcos, d_rsin, d_ccos, d_csin, d_cidx, d_ridx, d_x, d_tmp, d_qkv, d_att, d_proj, d_mlp1, d_mlp2, d_gu, d_m1, d_out}) {
            (void)hipFree(p);
        }
    }
    return all_out;
}

std::vector<uint16_t> MiMoMultimodalEncoders::encode_audio(const std::vector<PreprocessedAudio>& items) {
    if (!audio_loaded_ || items.empty()) return {};
    (void)hipSetDevice(0);
    (void)rocblas_set_stream(blas_, stream_);

    std::vector<uint16_t> all_out;
    for (const auto& item : items) {
        int L_mel = item.mel_frames;
        int n_mels = item.n_mels;
        // Convert host float mel -> device BF16
        std::vector<uint16_t> h_mel_bf(item.log_mel.size());
        for (size_t i = 0; i < item.log_mel.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &item.log_mel[i], 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            h_mel_bf[i] = static_cast<uint16_t>(u >> 16);
        }
        uint16_t* d_mel = dev_tmp<uint16_t>(h_mel_bf.size());
        (void)hipMemcpyAsync(d_mel, h_mel_bf.data(), h_mel_bf.size() * 2, hipMemcpyHostToDevice, stream_);

        int L1 = L_mel;
        int L2 = (L1 + 2 - 3) / 2 + 1;
        uint16_t* d_c1 = dev_tmp<uint16_t>(static_cast<size_t>(L1) * at_dim_);
        uint16_t* d_x = dev_tmp<uint16_t>(static_cast<size_t>(L2) * at_dim_);
        uint16_t* d_skip = dev_tmp<uint16_t>(static_cast<size_t>(L2) * at_dim_);
        uint16_t* d_norm = dev_tmp<uint16_t>(static_cast<size_t>(L2) * at_dim_);
        uint16_t* d_q = dev_tmp<uint16_t>(static_cast<size_t>(L2) * at_dim_);
        uint16_t* d_k = dev_tmp<uint16_t>(static_cast<size_t>(L2) * at_dim_);
        uint16_t* d_v = dev_tmp<uint16_t>(static_cast<size_t>(L2) * at_dim_);
        uint16_t* d_att = dev_tmp<uint16_t>(static_cast<size_t>(L2) * at_dim_);
        uint16_t* d_ffn = dev_tmp<uint16_t>(static_cast<size_t>(L2) * at_ffn_);

        gpu::conv1d_bf16(d_mel, at_conv1_w_, at_conv1_b_, d_c1, L_mel, n_mels, at_dim_, 3, 1, 1, true, stream_);
        gpu::conv1d_bf16(d_c1, at_conv2_w_, at_conv2_b_, d_x, L1, at_dim_, at_dim_, 3, 2, 1, true, stream_);

        std::vector<float> h_cos, h_sin;
        build_1d_rope_f32(h_cos, h_sin, L2, at_dim_ / at_heads_, 10000.0);
        float* d_cos = dev_tmp<float>(h_cos.size());
        float* d_sin = dev_tmp<float>(h_sin.size());
        (void)hipMemcpyAsync(d_cos, h_cos.data(), h_cos.size() * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(d_sin, h_sin.data(), h_sin.size() * 4, hipMemcpyHostToDevice, stream_);

        for (size_t i = 0; i < at_layers_.size(); ++i) {
            const auto& l = at_layers_[i];
            gpu::layernorm_bf16(d_x, l.attn_ln_w, l.attn_ln_b, d_norm, L2, at_dim_, 1e-5f, stream_);
            gpu::gemm_bf16_nt(blas_, L2, at_dim_, at_dim_, d_norm, l.q_w, d_q);
            gpu::add_bias_bf16_inplace(d_q, l.q_b, L2, at_dim_, stream_);
            gpu::gemm_bf16_nt(blas_, L2, at_dim_, at_dim_, d_norm, l.k_w, d_k);
            gpu::gemm_bf16_nt(blas_, L2, at_dim_, at_dim_, d_norm, l.v_w, d_v);
            gpu::add_bias_bf16_inplace(d_v, l.v_b, L2, at_dim_, stream_);
            gpu::audio_attn_bf16(d_q, d_k, d_v, d_cos, d_sin, d_att, 1, L2, at_heads_, at_dim_ / at_heads_, l.window, true, stream_);
            gpu::gemm_bf16_nt(blas_, L2, at_dim_, at_dim_, d_att, l.o_w, d_norm);
            gpu::add_bias_bf16_inplace(d_norm, l.o_b, L2, at_dim_, stream_);
            gpu::add_bf16_inplace(d_x, d_norm, static_cast<size_t>(L2) * at_dim_, stream_);

            gpu::layernorm_bf16(d_x, l.ffn_ln_w, l.ffn_ln_b, d_norm, L2, at_dim_, 1e-5f, stream_);
            gpu::gemm_bf16_nt(blas_, L2, at_ffn_, at_dim_, d_norm, l.fc1_w, d_ffn);
            gpu::add_bias_bf16_inplace(d_ffn, l.fc1_b, L2, at_ffn_, stream_);
            gpu::gelu_bf16_inplace(d_ffn, static_cast<size_t>(L2) * at_ffn_, stream_);
            gpu::gemm_bf16_nt(blas_, L2, at_dim_, at_ffn_, d_ffn, l.fc2_w, d_norm);
            gpu::add_bias_bf16_inplace(d_norm, l.fc2_b, L2, at_dim_, stream_);
            gpu::add_bf16_inplace(d_x, d_norm, static_cast<size_t>(L2) * at_dim_, stream_);

            if (static_cast<int>(i) == at_skip_ - 1) {
                (void)hipMemcpyAsync(d_skip, d_x, static_cast<size_t>(L2) * at_dim_ * 2, hipMemcpyDeviceToDevice, stream_);
            }
        }
        gpu::add_bf16_inplace(d_x, d_skip, static_cast<size_t>(L2) * at_dim_, stream_);
        gpu::layernorm_bf16(d_x, at_ln_w_, at_ln_b_, d_x, L2, at_dim_, 1e-5f, stream_);

        // Downsample conv1d (kernel=2, stride=2)
        int L2_pad = ((L2 + at_avg_ - 1) / at_avg_) * at_avg_;
        int T_codes = L2_pad / at_avg_;
        uint16_t* d_xpad = dev_tmp<uint16_t>(static_cast<size_t>(L2_pad) * at_dim_);
        (void)hipMemsetAsync(d_xpad, 0, static_cast<size_t>(L2_pad) * at_dim_ * 2, stream_);
        (void)hipMemcpyAsync(d_xpad, d_x, static_cast<size_t>(L2) * at_dim_ * 2, hipMemcpyDeviceToDevice, stream_);
        uint16_t* d_ds = dev_tmp<uint16_t>(static_cast<size_t>(T_codes) * at_dim_);
        gpu::conv1d_bf16(d_xpad, at_ds_w_, nullptr, d_ds, L2_pad, at_dim_, at_dim_, at_avg_, at_avg_, 0, true, stream_);
        gpu::layernorm_bf16(d_ds, at_ds_ln_w_, at_ds_ln_b_, d_ds, T_codes, at_dim_, 1e-5f, stream_);

        // Convert d_ds -> FP32 residual & run 20-stage RVQ codebook search
        std::vector<uint16_t> h_ds(static_cast<size_t>(T_codes) * at_dim_);
        (void)hipMemcpyAsync(h_ds.data(), d_ds, h_ds.size() * 2, hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);
        std::vector<float> h_res(h_ds.size());
        for (size_t i = 0; i < h_ds.size(); ++i) {
            uint32_t u = static_cast<uint32_t>(h_ds[i]) << 16;
            std::memcpy(&h_res[i], &u, 4);
        }
        float* d_res = dev_tmp<float>(h_res.size());
        int32_t* d_code_q = dev_tmp<int32_t>(T_codes);
        (void)hipMemcpyAsync(d_res, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice, stream_);

        int pad_T = ((T_codes + ap_group_ - 1) / ap_group_) * ap_group_;
        int B_grp = pad_T / ap_group_;
        std::vector<int32_t> codes_all(static_cast<size_t>(pad_T) * ap_channels_, 0);
        std::vector<int32_t> h_code_q(T_codes);
        for (int ch = 0; ch < ap_channels_; ++ch) {
            gpu::rvq_encode_step(d_res, at_codebooks_[ch].first, d_code_q, T_codes, at_dim_, at_codebooks_[ch].second, stream_);
            (void)hipMemcpyAsync(h_code_q.data(), d_code_q, T_codes * sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
            (void)hipStreamSynchronize(stream_);
            for (int t = 0; t < pad_T; ++t) {
                int src_t = std::min(t, T_codes - 1);
                codes_all[static_cast<size_t>(t) * ap_channels_ + ch] = h_code_q[src_t];
            }
        }

        // Audio Projector: sum 20 speech embeddings -> 6L local transformer (B=B_grp, L=4) -> 2-layer MLP -> [B_grp, 4096]
        uint16_t* d_ah = dev_tmp<uint16_t>(static_cast<size_t>(pad_T) * ap_dim_);
        uint16_t* d_atmp = dev_tmp<uint16_t>(static_cast<size_t>(pad_T) * ap_dim_);
        (void)hipMemsetAsync(d_ah, 0, static_cast<size_t>(pad_T) * ap_dim_ * 2, stream_);
        int64_t* d_ids = dev_tmp<int64_t>(pad_T);
        std::vector<int64_t> h_ids(pad_T);
        for (int ch = 0; ch < ap_channels_; ++ch) {
            for (int t = 0; t < pad_T; ++t) h_ids[t] = codes_all[static_cast<size_t>(t) * ap_channels_ + ch];
            (void)hipMemcpyAsync(d_ids, h_ids.data(), pad_T * sizeof(int64_t), hipMemcpyHostToDevice, stream_);
            gpu::embed_lookup_bf16(d_ids, speech_embs_[ch], d_atmp, pad_T, ap_dim_, stream_);
            gpu::add_bf16_inplace(d_ah, d_atmp, static_cast<size_t>(pad_T) * ap_dim_, stream_);
        }

        std::vector<float> ap_cos, ap_sin;
        build_1d_rope_f32(ap_cos, ap_sin, ap_group_, ap_dim_ / ap_heads_, 640000.0);
        float* d_apcos = dev_tmp<float>(ap_cos.size());
        float* d_apsin = dev_tmp<float>(ap_sin.size());
        (void)hipMemcpyAsync(d_apcos, ap_cos.data(), ap_cos.size() * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(d_apsin, ap_sin.data(), ap_sin.size() * 4, hipMemcpyHostToDevice, stream_);

        uint16_t* d_aq = dev_tmp<uint16_t>(static_cast<size_t>(pad_T) * ap_dim_);
        uint16_t* d_ak = dev_tmp<uint16_t>(static_cast<size_t>(pad_T) * ap_dim_);
        uint16_t* d_av = dev_tmp<uint16_t>(static_cast<size_t>(pad_T) * ap_dim_);
        uint16_t* d_aa = dev_tmp<uint16_t>(static_cast<size_t>(pad_T) * ap_dim_);
        uint16_t* d_am1 = dev_tmp<uint16_t>(static_cast<size_t>(pad_T) * ap_inter_);
        uint16_t* d_am2 = dev_tmp<uint16_t>(static_cast<size_t>(pad_T) * ap_inter_);
        uint16_t* d_agu = dev_tmp<uint16_t>(static_cast<size_t>(pad_T) * 2 * ap_inter_);

        for (const auto& l : ap_layers_) {
            gpu::rmsnorm_bf16(d_ah, l.in_norm, d_atmp, pad_T, ap_dim_, 1e-6f, stream_);
            gpu::gemm_bf16_nt(blas_, pad_T, ap_dim_, ap_dim_, d_atmp, l.q_w, d_aq);
            gpu::add_bias_bf16_inplace(d_aq, l.q_b, pad_T, ap_dim_, stream_);
            gpu::gemm_bf16_nt(blas_, pad_T, ap_dim_, ap_dim_, d_atmp, l.k_w, d_ak);
            gpu::add_bias_bf16_inplace(d_ak, l.k_b, pad_T, ap_dim_, stream_);
            gpu::gemm_bf16_nt(blas_, pad_T, ap_dim_, ap_dim_, d_atmp, l.v_w, d_av);
            gpu::add_bias_bf16_inplace(d_av, l.v_b, pad_T, ap_dim_, stream_);
            gpu::audio_attn_bf16(d_aq, d_ak, d_av, d_apcos, d_apsin, d_aa, B_grp, ap_group_, ap_heads_, ap_dim_ / ap_heads_, -1, false, stream_);
            gpu::gemm_bf16_nt(blas_, pad_T, ap_dim_, ap_dim_, d_aa, l.o_w, d_atmp);
            gpu::add_bf16_inplace(d_ah, d_atmp, static_cast<size_t>(pad_T) * ap_dim_, stream_);

            gpu::rmsnorm_bf16(d_ah, l.post_norm, d_atmp, pad_T, ap_dim_, 1e-6f, stream_);
            gpu::gemm_bf16_nt(blas_, pad_T, ap_inter_, ap_dim_, d_atmp, l.gate_w, d_am1);
            gpu::gemm_bf16_nt(blas_, pad_T, ap_inter_, ap_dim_, d_atmp, l.up_w, d_am2);
            for (int r = 0; r < pad_T; ++r) {
                (void)hipMemcpyAsync(d_agu + static_cast<size_t>(r) * 2 * ap_inter_, d_am1 + static_cast<size_t>(r) * ap_inter_, ap_inter_ * 2, hipMemcpyDeviceToDevice, stream_);
                (void)hipMemcpyAsync(d_agu + static_cast<size_t>(r) * 2 * ap_inter_ + ap_inter_, d_am2 + static_cast<size_t>(r) * ap_inter_, ap_inter_ * 2, hipMemcpyDeviceToDevice, stream_);
            }
            gpu::silu_mul_bf16(d_agu, d_am1, pad_T, ap_inter_, stream_);
            gpu::gemm_bf16_nt(blas_, pad_T, ap_dim_, ap_inter_, d_am1, l.down_w, d_atmp);
            gpu::add_bf16_inplace(d_ah, d_atmp, static_cast<size_t>(pad_T) * ap_dim_, stream_);
        }
        gpu::rmsnorm_bf16(d_ah, ap_norm_, d_ah, pad_T, ap_dim_, 1e-6f, stream_);

        int proj_in = ap_dim_ * ap_group_;  // 4096
        int proj_hid = proj_in * 4;         // 16384
        uint16_t* d_p1 = dev_tmp<uint16_t>(static_cast<size_t>(B_grp) * proj_hid);
        uint16_t* d_p2 = dev_tmp<uint16_t>(static_cast<size_t>(B_grp) * ap_out_);
        gpu::gemm_bf16_nt(blas_, B_grp, proj_hid, proj_in, d_ah, ap_proj0_, d_p1);
        gpu::gelu_bf16_inplace(d_p1, static_cast<size_t>(B_grp) * proj_hid, stream_);
        gpu::gemm_bf16_nt(blas_, B_grp, ap_out_, proj_hid, d_p1, ap_proj2_, d_p2);

        size_t old_sz = all_out.size();
        all_out.resize(old_sz + static_cast<size_t>(B_grp) * ap_out_);
        (void)hipMemcpyAsync(all_out.data() + old_sz, d_p2, static_cast<size_t>(B_grp) * ap_out_ * 2, hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);

        for (void* p : std::vector<void*>{d_mel, d_c1, d_x, d_skip, d_norm, d_q, d_k, d_v, d_att, d_ffn, d_cos, d_sin, d_xpad, d_ds, d_res, d_code_q, d_ah, d_atmp, d_ids, d_apcos, d_apsin, d_aq, d_ak, d_av, d_aa, d_am1, d_am2, d_agu, d_p1, d_p2}) {
            (void)hipFree(p);
        }
    }
    return all_out;
}

}  // namespace laminar::mimo
