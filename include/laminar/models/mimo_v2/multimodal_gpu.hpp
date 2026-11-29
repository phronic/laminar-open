// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/json.hpp"
#include "laminar/core/types.hpp"
#include "laminar/runtime/safetensors.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <string>
#include <vector>

namespace laminar::mimo {

/// Pure C++/HIP/rocBLAS GPU Vision ViT + Audio Tokenizer + Audio Projector for MiMo-V2.6.
/// Runs on GPU 0 and produces BF16 `[N_tokens, 4096]` multimodal embeddings for direct scatter into Layer 0.
class MiMoMultimodalEncoders {
public:
    MiMoMultimodalEncoders() = default;
    ~MiMoMultimodalEncoders();

    MiMoMultimodalEncoders(const MiMoMultimodalEncoders&) = delete;
    MiMoMultimodalEncoders& operator=(const MiMoMultimodalEncoders&) = delete;

    void load(
        const Json& hf_config,
        const SafetensorsFile& shard0,
        const std::string& audio_tokenizer_dir,
        bool enable_vision,
        bool enable_audio,
        rocblas_handle blas0,
        hipStream_t stream0);

    bool has_vision() const { return vision_loaded_; }
    bool has_audio() const { return audio_loaded_; }

    /// Encode preprocessed image/video patches on GPU -> host BF16 `[N_tokens, 4096]`.
    std::vector<uint16_t> encode_visual(const std::vector<PreprocessedVisual>& items);

    /// Encode preprocessed log-mel audio spectrograms on GPU -> host BF16 `[N_tokens, 4096]`.
    std::vector<uint16_t> encode_audio(const std::vector<PreprocessedAudio>& items);

private:
    struct VisionBlockW {
        uint16_t* norm1 = nullptr;
        uint16_t* norm2 = nullptr;
        uint16_t* qkv_w = nullptr;
        uint16_t* qkv_b = nullptr;
        uint16_t* proj_w = nullptr;
        uint16_t* proj_b = nullptr;
        uint16_t* sinks = nullptr;
        uint16_t* gate_w = nullptr;
        uint16_t* gate_b = nullptr;
        uint16_t* up_w = nullptr;
        uint16_t* up_b = nullptr;
        uint16_t* down_w = nullptr;
        uint16_t* down_b = nullptr;
        bool full_attn = false;
        int window_type = -1;
    };

    struct AtLayerW {
        uint16_t* attn_ln_w = nullptr;
        uint16_t* attn_ln_b = nullptr;
        uint16_t* q_w = nullptr;
        uint16_t* q_b = nullptr;
        uint16_t* k_w = nullptr;
        uint16_t* v_w = nullptr;
        uint16_t* v_b = nullptr;
        uint16_t* o_w = nullptr;
        uint16_t* o_b = nullptr;
        uint16_t* ffn_ln_w = nullptr;
        uint16_t* ffn_ln_b = nullptr;
        uint16_t* fc1_w = nullptr;
        uint16_t* fc1_b = nullptr;
        uint16_t* fc2_w = nullptr;
        uint16_t* fc2_b = nullptr;
        int window = -1;
    };

    struct LocalAudioLayerW {
        uint16_t* in_norm = nullptr;
        uint16_t* post_norm = nullptr;
        uint16_t* q_w = nullptr;
        uint16_t* q_b = nullptr;
        uint16_t* k_w = nullptr;
        uint16_t* k_b = nullptr;
        uint16_t* v_w = nullptr;
        uint16_t* v_b = nullptr;
        uint16_t* o_w = nullptr;
        uint16_t* gate_w = nullptr;
        uint16_t* up_w = nullptr;
        uint16_t* down_w = nullptr;
    };

    uint16_t* upload_bf16(const SafetensorsFile& sf, const std::string& key);
    float* upload_f32(const SafetensorsFile& sf, const std::string& key);

    rocblas_handle blas_ = nullptr;
    hipStream_t stream_ = nullptr;
    std::vector<void*> allocs_;

    // Vision ViT state
    bool vision_loaded_ = false;
    int v_dim_ = 1280, v_inter_ = 4608, v_heads_ = 32, v_kv_ = 8, v_hdim_ = 64, v_merge_ = 2, v_win_ = 64, v_out_ = 4096;
    float v_eps_ = 1e-6f;
    uint16_t* v_patch_w_ = nullptr;
    std::vector<VisionBlockW> v_blocks_;
    uint16_t* v_merger_ln_ = nullptr;
    uint16_t* v_merger_ln_b_ = nullptr;
    uint16_t* v_merger_mlp0_ = nullptr;
    uint16_t* v_merger_mlp0_b_ = nullptr;
    uint16_t* v_merger_mlp2_ = nullptr;
    uint16_t* v_merger_mlp2_b_ = nullptr;

    // Audio Tokenizer + Audio Projector state
    bool audio_loaded_ = false;
    int at_dim_ = 1024, at_heads_ = 16, at_ffn_ = 4096, at_skip_ = 3, at_avg_ = 2;
    uint16_t* at_conv1_w_ = nullptr;
    uint16_t* at_conv1_b_ = nullptr;
    uint16_t* at_conv2_w_ = nullptr;
    uint16_t* at_conv2_b_ = nullptr;
    std::vector<AtLayerW> at_layers_;
    uint16_t* at_ln_w_ = nullptr;
    uint16_t* at_ln_b_ = nullptr;
    uint16_t* at_ds_w_ = nullptr;
    uint16_t* at_ds_ln_w_ = nullptr;
    uint16_t* at_ds_ln_b_ = nullptr;
    std::vector<std::pair<float*, int>> at_codebooks_;  // 20 x (embed [bins, 1024] fp32, bins)

    int ap_channels_ = 20, ap_group_ = 4, ap_dim_ = 1024, ap_heads_ = 16, ap_inter_ = 4096, ap_out_ = 4096;
    std::vector<uint16_t*> speech_embs_;  // 20 x [1280, 1024]
    std::vector<LocalAudioLayerW> ap_layers_;
    uint16_t* ap_norm_ = nullptr;
    uint16_t* ap_proj0_ = nullptr;
    uint16_t* ap_proj2_ = nullptr;
};

}  // namespace laminar::mimo
