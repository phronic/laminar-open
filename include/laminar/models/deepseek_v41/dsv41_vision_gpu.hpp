// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/json.hpp"
#include "laminar/core/types.hpp"
#include "laminar/models/deepseek_v41/dsv41_frontend.hpp"
#include "laminar/runtime/safetensors.hpp"

#include <cstdint>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace laminar::dsv41 {

/// Native GPU DeepSeek-V4.1 Vision Tower (32-layer ViT with 2D half-split RoPE + 3x3 Aligner MLP)
/// plus learned image span delimiters (`image_start`, `image_end`, `image_newline`).
class DeepSeekV41VisionGpu {
public:
    DeepSeekV41VisionGpu() = default;
    ~DeepSeekV41VisionGpu();

    DeepSeekV41VisionGpu(const DeepSeekV41VisionGpu&) = delete;
    DeepSeekV41VisionGpu& operator=(const DeepSeekV41VisionGpu&) = delete;

    void load(
        const Dsv41VisionConfig& vcfg,
        int llm_hidden_size,
        const std::unordered_map<std::string, const SafetensorsFile*>& key_to_sf,
        rocblas_handle blas0,
        hipStream_t stream0);

    bool enabled() const { return enabled_; }

    /// Encode one `PreprocessedVisual` on GPU 0 and return `[n_llm_h * n_llm_w, llm_hidden]` BF16 on host.
    std::vector<uint16_t> encode_image_to_host_bf16(const PreprocessedVisual& vis) const;

    const std::vector<uint16_t>& image_start_host() const { return img_start_h_; }
    const std::vector<uint16_t>& image_end_host() const { return img_end_h_; }
    const std::vector<uint16_t>& image_newline_host() const { return img_nl_h_; }

private:
    struct BlockWeights {
        uint16_t* norm1 = nullptr;   // [1024] BF16 (or FP32 -> converted/uploaded as FP32/BF16)
        uint16_t* norm2 = nullptr;
        bool norm_is_f32 = false;
        uint16_t* wqkv_w = nullptr;  // [3072, 1024] BF16
        uint16_t* wqkv_b = nullptr;  // [3072] BF16
        uint16_t* wo_w = nullptr;    // [1024, 1024] BF16
        uint16_t* wo_b = nullptr;    // [1024] BF16
        uint16_t* mlp_w1 = nullptr;  // [5632, 1024] BF16
        uint16_t* mlp_w2 = nullptr;  // [1024, 2816] BF16
    };

    void* upload_tensor(const SafetensorsFile& sf, const std::string& key, bool& is_f32_out);
    uint16_t* upload_bf16(const SafetensorsFile& sf, const std::string& key);

    bool enabled_ = false;
    Dsv41VisionConfig cfg_;
    int llm_hidden_ = 5120;
    rocblas_handle blas_ = nullptr;
    hipStream_t stream_ = nullptr;

    uint16_t* patch_w_ = nullptr;  // [1024, 588] BF16
    uint16_t* patch_b_ = nullptr;  // [1024] BF16
    std::vector<BlockWeights> blocks_;
    void* final_norm_ = nullptr;
    bool final_norm_f32_ = false;

    uint16_t* align_w1_ = nullptr; // [5120, 9216] BF16
    uint16_t* align_b1_ = nullptr; // [5120] BF16
    uint16_t* align_w2_ = nullptr; // [5120, 5120] BF16
    uint16_t* align_b2_ = nullptr; // [5120] BF16

    std::vector<uint16_t> img_start_h_;
    std::vector<uint16_t> img_end_h_;
    std::vector<uint16_t> img_nl_h_;
    std::vector<void*> allocs_;
};

}  // namespace laminar::dsv41
