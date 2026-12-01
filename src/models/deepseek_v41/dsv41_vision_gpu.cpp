// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/deepseek_v41/dsv41_vision_gpu.hpp"

#include "laminar/models/deepseek_v41/dsv41_gpu_ops.hpp"
#include "laminar/runtime/gpu_ops.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace laminar::dsv41 {

namespace {

template <typename T>
T* dalloc(size_t n, std::vector<void*>& pool) {
    T* p = nullptr;
    if (hipMalloc(&p, n * sizeof(T)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed in DeepSeekV41VisionGpu");
    }
    pool.push_back(p);
    return p;
}

template <typename T>
T* dtmp(size_t n) {
    T* p = nullptr;
    if (hipMalloc(&p, n * sizeof(T)) != hipSuccess) {
        throw std::runtime_error("hipMalloc temp failed in DeepSeekV41VisionGpu");
    }
    return p;
}

inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void build_2d_rope_cos_sin(int n_h, int n_w, int rope_dim, float theta,
                           std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const int n = n_h * n_w;
    const int half_d = rope_dim / 2;  // 16 for head_dim=64 (rope_dim=32 -> 2x16 = 32)
    std::vector<double> inv_freq(half_d);
    for (int i = 0; i < half_d; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(theta), (2.0 * i) / static_cast<double>(rope_dim));
    }
    cos_out.resize(static_cast<size_t>(n) * rope_dim);
    sin_out.resize(static_cast<size_t>(n) * rope_dim);
    for (int y = 0; y < n_h; ++y) {
        for (int x = 0; x < n_w; ++x) {
            size_t row = static_cast<size_t>(y * n_w + x) * rope_dim;
            for (int i = 0; i < half_d; ++i) {
                double ah = y * inv_freq[i];
                double aw = x * inv_freq[i];
                cos_out[row + i] = static_cast<float>(std::cos(ah));
                sin_out[row + i] = static_cast<float>(std::sin(ah));
                cos_out[row + half_d + i] = static_cast<float>(std::cos(aw));
                sin_out[row + half_d + i] = static_cast<float>(std::sin(aw));
            }
        }
    }
}

}  // namespace

DeepSeekV41VisionGpu::~DeepSeekV41VisionGpu() {
    (void)hipSetDevice(0);
    for (void* p : allocs_) (void)hipFree(p);
    allocs_.clear();
}

void* DeepSeekV41VisionGpu::upload_tensor(const SafetensorsFile& sf, const std::string& key, bool& is_f32_out) {
    const auto& m = sf.meta(key);
    is_f32_out = (m.dtype == "F32");
    void* d = nullptr;
    if (hipMalloc(&d, m.nbytes) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed for vision tensor " + key);
    }
    allocs_.push_back(d);
    (void)hipMemcpyAsync(d, sf.data(key), m.nbytes, hipMemcpyHostToDevice, stream_);
    return d;
}

uint16_t* DeepSeekV41VisionGpu::upload_bf16(const SafetensorsFile& sf, const std::string& key) {
    const auto& m = sf.meta(key);
    if (m.dtype == "BF16") {
        uint16_t* d = dalloc<uint16_t>(m.nbytes / 2, allocs_);
        (void)hipMemcpyAsync(d, sf.data(key), m.nbytes, hipMemcpyHostToDevice, stream_);
        return d;
    }
    if (m.dtype == "F32") {
        size_t n = m.nbytes / 4;
        const float* src = reinterpret_cast<const float*>(sf.data(key));
        std::vector<uint16_t> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = f32_to_bf16_host(src[i]);
        uint16_t* d = dalloc<uint16_t>(n, allocs_);
        (void)hipMemcpyAsync(d, tmp.data(), n * 2, hipMemcpyHostToDevice, stream_);
        (void)hipStreamSynchronize(stream_);
        return d;
    }
    throw std::runtime_error("Unsupported vision weight dtype " + m.dtype + " for " + key);
}

void DeepSeekV41VisionGpu::load(
    const Dsv41VisionConfig& vcfg,
    int llm_hidden_size,
    const std::unordered_map<std::string, const SafetensorsFile*>& key_to_sf,
    rocblas_handle blas0,
    hipStream_t stream0) {
    cfg_ = vcfg;
    llm_hidden_ = llm_hidden_size;
    blas_ = blas0;
    stream_ = stream0;
    if (cfg_.num_layers <= 0) return;

    auto find_sf = [&](const std::string& k) -> const SafetensorsFile* {
        auto it = key_to_sf.find(k);
        return (it != key_to_sf.end()) ? it->second : nullptr;
    };
    if (!find_sf("vision.patch_embed.proj.weight")) return;

    (void)hipSetDevice(0);
    patch_w_ = upload_bf16(*find_sf("vision.patch_embed.proj.weight"), "vision.patch_embed.proj.weight");
    patch_b_ = upload_bf16(*find_sf("vision.patch_embed.proj.bias"), "vision.patch_embed.proj.bias");

    blocks_.resize(static_cast<size_t>(cfg_.num_layers));
    for (int i = 0; i < cfg_.num_layers; ++i) {
        std::string p = "vision.blocks." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        bool f32_1 = false, f32_2 = false;
        b.norm1 = static_cast<uint16_t*>(upload_tensor(*find_sf(p + "norm1.weight"), p + "norm1.weight", f32_1));
        b.norm2 = static_cast<uint16_t*>(upload_tensor(*find_sf(p + "norm2.weight"), p + "norm2.weight", f32_2));
        b.norm_is_f32 = f32_1;
        b.wqkv_w = upload_bf16(*find_sf(p + "attn.wqkv.weight"), p + "attn.wqkv.weight");
        b.wqkv_b = upload_bf16(*find_sf(p + "attn.wqkv.bias"), p + "attn.wqkv.bias");
        b.wo_w = upload_bf16(*find_sf(p + "attn.wo.weight"), p + "attn.wo.weight");
        b.wo_b = upload_bf16(*find_sf(p + "attn.wo.bias"), p + "attn.wo.bias");
        b.mlp_w1 = upload_bf16(*find_sf(p + "mlp.w1.weight"), p + "mlp.w1.weight");
        b.mlp_w2 = upload_bf16(*find_sf(p + "mlp.w2.weight"), p + "mlp.w2.weight");
    }
    final_norm_ = upload_tensor(*find_sf("vision.norm.weight"), "vision.norm.weight", final_norm_f32_);

    align_w1_ = upload_bf16(*find_sf("aligner.w1.weight"), "aligner.w1.weight");
    align_b1_ = upload_bf16(*find_sf("aligner.w1.bias"), "aligner.w1.bias");
    align_w2_ = upload_bf16(*find_sf("aligner.w2.weight"), "aligner.w2.weight");
    align_b2_ = upload_bf16(*find_sf("aligner.w2.bias"), "aligner.w2.bias");

    auto load_host_bf16 = [&](const std::string& k) -> std::vector<uint16_t> {
        const SafetensorsFile* sf = find_sf(k);
        if (!sf) return std::vector<uint16_t>(static_cast<size_t>(llm_hidden_), 0);
        const auto& m = sf->meta(k);
        std::vector<uint16_t> out(static_cast<size_t>(llm_hidden_), 0);
        if (m.dtype == "BF16") {
            std::memcpy(out.data(), sf->data(k), std::min(m.nbytes, out.size() * 2));
        } else if (m.dtype == "F32") {
            const float* fp = reinterpret_cast<const float*>(sf->data(k));
            for (int i = 0; i < llm_hidden_; ++i) out[i] = f32_to_bf16_host(fp[i]);
        }
        return out;
    };
    img_start_h_ = load_host_bf16("image_start");
    img_end_h_ = load_host_bf16("image_end");
    img_nl_h_ = load_host_bf16("image_newline");

    (void)hipStreamSynchronize(stream_);
    enabled_ = true;
}

std::vector<uint16_t> DeepSeekV41VisionGpu::encode_image_to_host_bf16(const PreprocessedVisual& vis) const {
    if (!enabled_) {
        throw std::runtime_error("DeepSeekV41VisionGpu not loaded");
    }
    (void)hipSetDevice(0);
    const int n_h = vis.grid_h;
    const int n_w = vis.grid_w;
    const int N = n_h * n_w;
    const int D = cfg_.hidden_size;           // 1024
    const int H = cfg_.num_heads;             // 16
    const int HD = D / H;                     // 64
    const int I = cfg_.intermediate_size;     // 2816
    const int pdim = 3 * cfg_.patch_size * cfg_.patch_size;  // 588
    const int ds = cfg_.downsample_ratio;     // 3
    const int lh = (n_h + ds - 1) / ds;
    const int lw = (n_w + ds - 1) / ds;
    const int M_llm = lh * lw;

    // Convert patches FP32 -> BF16 on host & upload
    std::vector<uint16_t> patches_bf16(vis.flat_patches.size());
    for (size_t i = 0; i < vis.flat_patches.size(); ++i) patches_bf16[i] = f32_to_bf16_host(vis.flat_patches[i]);

    std::vector<float> h_cos, h_sin;
    build_2d_rope_cos_sin(n_h, n_w, HD / 2, cfg_.rope_theta, h_cos, h_sin);

    uint16_t* d_patches = dtmp<uint16_t>(patches_bf16.size());
    uint16_t* d_x = dtmp<uint16_t>(static_cast<size_t>(N) * D);
    uint16_t* d_norm = dtmp<uint16_t>(static_cast<size_t>(N) * D);
    uint16_t* d_qkv = dtmp<uint16_t>(static_cast<size_t>(N) * 3 * D);
    uint16_t* d_q = dtmp<uint16_t>(static_cast<size_t>(N) * D);
    uint16_t* d_k = dtmp<uint16_t>(static_cast<size_t>(N) * D);
    uint16_t* d_v = dtmp<uint16_t>(static_cast<size_t>(N) * D);
    uint16_t* d_attn = dtmp<uint16_t>(static_cast<size_t>(N) * D);
    uint16_t* d_sub = dtmp<uint16_t>(static_cast<size_t>(N) * D);
    uint16_t* d_gu = dtmp<uint16_t>(static_cast<size_t>(N) * 2 * I);
    uint16_t* d_act = dtmp<uint16_t>(static_cast<size_t>(N) * I);
    float* d_cos = dtmp<float>(h_cos.size());
    float* d_sin = dtmp<float>(h_sin.size());
    uint16_t* d_unfold = dtmp<uint16_t>(static_cast<size_t>(M_llm) * D * ds * ds);
    uint16_t* d_a1 = dtmp<uint16_t>(static_cast<size_t>(M_llm) * llm_hidden_);
    uint16_t* d_a2 = dtmp<uint16_t>(static_cast<size_t>(M_llm) * llm_hidden_);

    (void)hipMemcpyAsync(d_patches, patches_bf16.data(), patches_bf16.size() * 2, hipMemcpyHostToDevice, stream_);
    (void)hipMemcpyAsync(d_cos, h_cos.data(), h_cos.size() * 4, hipMemcpyHostToDevice, stream_);
    (void)hipMemcpyAsync(d_sin, h_sin.data(), h_sin.size() * 4, hipMemcpyHostToDevice, stream_);

    // 1. PatchEmbed: [N, 588] @ [1024, 588]^T + bias
    gpu::gemm_bf16_nt(blas_, N, D, pdim, d_patches, patch_w_, d_x);
    ops::add_bias_bf16(d_x, patch_b_, N, D, stream_);

    // 2. 32 ViT blocks
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& b = blocks_[l];
        ops::rmsnorm_bf16_f32w(d_x, b.norm1, b.norm_is_f32, d_norm, N, D, 1e-6f, stream_);
        gpu::gemm_bf16_nt(blas_, N, 3 * D, D, d_norm, b.wqkv_w, d_qkv);
        ops::add_bias_bf16(d_qkv, b.wqkv_b, N, 3 * D, stream_);
        // Split [N, 3*D] -> q, k, v [N, D] via strided 2D copy
        (void)hipMemcpy2DAsync(d_q, static_cast<size_t>(D) * 2, d_qkv + 0 * D, static_cast<size_t>(3 * D) * 2,
                               static_cast<size_t>(D) * 2, static_cast<size_t>(N), hipMemcpyDeviceToDevice, stream_);
        (void)hipMemcpy2DAsync(d_k, static_cast<size_t>(D) * 2, d_qkv + 1 * D, static_cast<size_t>(3 * D) * 2,
                               static_cast<size_t>(D) * 2, static_cast<size_t>(N), hipMemcpyDeviceToDevice, stream_);
        (void)hipMemcpy2DAsync(d_v, static_cast<size_t>(D) * 2, d_qkv + 2 * D, static_cast<size_t>(3 * D) * 2,
                               static_cast<size_t>(D) * 2, static_cast<size_t>(N), hipMemcpyDeviceToDevice, stream_);
        ops::vision_apply_2d_rope_bf16(d_q, d_k, d_cos, d_sin, N, H, HD, stream_);
        ops::vision_bidirectional_attn_bf16(d_q, d_k, d_v, d_attn, N, H, HD, stream_);
        gpu::gemm_bf16_nt(blas_, N, D, D, d_attn, b.wo_w, d_sub);
        ops::add_bias_bf16(d_sub, b.wo_b, N, D, stream_);
        ops::residual_add_bf16(d_x, d_sub, N * D, stream_);

        ops::rmsnorm_bf16_f32w(d_x, b.norm2, b.norm_is_f32, d_norm, N, D, 1e-6f, stream_);
        gpu::gemm_bf16_nt(blas_, N, 2 * I, D, d_norm, b.mlp_w1, d_gu);
        ops::vision_swiglu_bf16(d_gu, d_act, N, I, stream_);
        gpu::gemm_bf16_nt(blas_, N, D, I, d_act, b.mlp_w2, d_sub);
        ops::residual_add_bf16(d_x, d_sub, N * D, stream_);
    }

    // 3. Final ViT RMSNorm + 3x3 Unfold + Aligner (w1 + GELU + w2)
    ops::rmsnorm_bf16_f32w(d_x, final_norm_, final_norm_f32_, d_norm, N, D, 1e-6f, stream_);
    ops::vision_unfold_3x3_bf16(d_norm, d_unfold, n_h, n_w, D, ds, stream_);
    gpu::gemm_bf16_nt(blas_, M_llm, llm_hidden_, D * ds * ds, d_unfold, align_w1_, d_a1);
    ops::gelu_bias_bf16(d_a1, align_b1_, M_llm, llm_hidden_, stream_);
    gpu::gemm_bf16_nt(blas_, M_llm, llm_hidden_, llm_hidden_, d_a1, align_w2_, d_a2);
    ops::add_bias_bf16(d_a2, align_b2_, M_llm, llm_hidden_, stream_);

    std::vector<uint16_t> out(static_cast<size_t>(M_llm) * llm_hidden_);
    (void)hipMemcpyAsync(out.data(), d_a2, out.size() * 2, hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    (void)hipFree(d_patches); (void)hipFree(d_x); (void)hipFree(d_norm); (void)hipFree(d_qkv);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_attn);
    (void)hipFree(d_sub); (void)hipFree(d_gu); (void)hipFree(d_act);
    (void)hipFree(d_cos); (void)hipFree(d_sin); (void)hipFree(d_unfold);
    (void)hipFree(d_a1); (void)hipFree(d_a2);
    return out;
}

}  // namespace laminar::dsv41
