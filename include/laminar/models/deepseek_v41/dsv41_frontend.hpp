// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/json.hpp"
#include "laminar/core/types.hpp"
#include "laminar/media/media.hpp"
#include "laminar/tokenizer/bpe_tokenizer.hpp"
#include <string>
#include <vector>

namespace laminar::dsv41 {

// ============================================================================
// DeepSeek-V4.1 Chat Template Renderer (exact match to encoding/encoding.py & chat_template.jinja)
// ============================================================================

struct Dsv41ChatTemplateOptions {
    bool enable_thinking = true;
    bool drop_thinking = true;
    int reasoning_effort = 75;          // [1..100]: low/minimal=50, medium/high/xhigh=75, max=100
    bool add_generation_prompt = true;
};

struct Dsv41RenderedPrompt {
    std::string prompt_text;
    std::vector<Json> image_records;    // Ordered raw image dicts/URLs matching each `<｜deepseek_image｜>`
};

/// Render OpenAI messages + tools into DeepSeek-V4.1 prompt text and extract ordered image records.
Dsv41RenderedPrompt render_dsv41_chat_prompt(
    const Json& messages,
    const Json& tools,
    const Dsv41ChatTemplateOptions& opts);

// ============================================================================
// DeepSeek-V4.1 Vision Image Preprocessor (exact match to inference/image_processor.py)
// ============================================================================

struct Dsv41VisionConfig {
    int num_layers = 32;
    int hidden_size = 1024;
    int num_heads = 16;
    int intermediate_size = 2816;
    int patch_size = 14;
    float rope_theta = 10000.0f;
    int downsample_ratio = 3;
    int max_image_tokens = 1024;
    int min_pixels = 295936;
    int max_wh_ratio = 0;               // 0 = disabled (null)
    int32_t image_token_id = 129264;
};

enum Dsv41TokenType : int8_t {
    TOK_TEXT = -1,
    TOK_IMAGE_START = 0,
    TOK_IMAGE = 1,
    TOK_IMAGE_NEWLINE = 2,
    TOK_IMAGE_END = 3,
};

struct Dsv41ImageGridPlan {
    int n_llm_h = 0;
    int n_llm_w = 0;
    int best_height = 0;
    int best_width = 0;
    int n_vit_h = 0;
    int n_vit_w = 0;
    int num_tokens = 0;                 // n_llm_h * (n_llm_w + 1) + 2
};

/// Pure deterministic resize plan matching `image_processor.plan_image_grid()`.
Dsv41ImageGridPlan plan_dsv41_image_grid(int orig_w, int orig_h, const Dsv41VisionConfig& cfg);

/// Preprocess RGB image into `[n_vit_h * n_vit_w, 3 * 14 * 14]` normalized FP32 patches in `[-1, 1]`,
/// padded with gray `(127, 127, 127)` matching `PIL.ImageOps.pad`.
PreprocessedVisual preprocess_dsv41_image(
    const media::ImageRGB& img, const Dsv41VisionConfig& cfg, Dsv41ImageGridPlan* out_plan = nullptr);

/// Expand `<｜deepseek_image｜>` placeholders into full image spans (`[START, (IMG*W, NL)*H, END]`),
/// returning expanded token IDs and per-token types (`Dsv41TokenType`) in `out_token_types`.
std::vector<int32_t> expand_dsv41_image_tokens(
    const std::vector<int32_t>& raw_tokens,
    const std::vector<PreprocessedVisual>& images,
    const Dsv41VisionConfig& cfg,
    std::vector<int8_t>& out_token_types);

// ============================================================================
// DeepSeek-V4.1 Engram Exact N-Gram Hasher (bit-exact match to inference/engram.py!)
// ============================================================================

struct Dsv41EngramConfig {
    std::vector<int> layer_ids = {1, 14};
    std::vector<int64_t> num_embeddings = {384006168, 384016682};
    int max_ngram_size = 4;
    int64_t vocab_size = 16000000;
    int n_heads = 8;
    int head_dim = 256;
    int32_t pad_token_id = 2;
    int compressed_vocab_size = 99092;
    int32_t image_token_id = 129264;
};

class Dsv41EngramHasher {
public:
    /// Build compressed 99092-token map (via ICU NFKC+NFD+StripMarks+Lowercase),
    /// exact NumPy PCG64 per-layer odd multipliers, and deterministic Miller-Rabin primes.
    void init(const BpeTokenizer& tok, const Dsv41EngramConfig& cfg);

    bool enabled() const { return !cfg_.layer_ids.empty() && !token_map_.empty(); }
    int num_layers() const { return static_cast<int>(cfg_.layer_ids.size()); }
    int num_hash_cols() const { return (cfg_.max_ngram_size - 1) * cfg_.n_heads; }
    int max_ngram_size() const { return cfg_.max_ngram_size; }
    const Dsv41EngramConfig& config() const { return cfg_; }

    /// Layer-local hash index (`0` for L1, `1` for L14, or `-1` if not an Engram layer).
    int layer_hash_index(int layer_id) const;

    /// Column boundaries `[0, b1, ..., b24]` for hash layer `lidx`: column `c` owns `[bounds[c], bounds[c+1])`.
    const std::vector<int64_t>& column_bounds(int lidx) const { return col_bounds_[lidx]; }

    /// Compute hash IDs `[T, num_layers, num_hash_cols]` for a contiguous sequence (prefill/chunk).
    /// `prev_tokens` (length <= max_ngram_size - 1, oldest-first) provides predecessors before `start_pos`.
    /// Any token with `tok == image_token_id` blocks n-gram lookback at and past that position.
    std::vector<int64_t> hash_sequence(
        const int32_t* tokens, int T, int start_pos,
        const int32_t* prev_tokens = nullptr, int num_prev = 0) const;

    /// Compute hash IDs `[num_layers, num_hash_cols]` for a single token at `pos` with oldest-first predecessors `hist[3]`.
    void hash_single(
        int32_t tok, int pos, const int32_t hist[3], int64_t* out_hashes) const;

    const std::vector<int32_t>& token_map() const { return token_map_; }
    const std::vector<int64_t>& multipliers_flat() const { return multipliers_; }
    const std::vector<int64_t>& primes_flat() const { return primes_; }
    const std::vector<int64_t>& offsets_flat() const { return offsets_; }
    int32_t compressed_pad_id() const { return pad_compressed_id_; }

private:
    Dsv41EngramConfig cfg_;
    std::vector<int32_t> token_map_;                 // [vocab_size] -> [0..compressed_vocab_size-1]
    int32_t pad_compressed_id_ = 0;
    std::vector<int64_t> multipliers_;               // [num_layers * max_ngram_size]
    std::vector<int64_t> primes_;                    // [num_layers * (max_ngram_size-1) * n_heads]
    std::vector<int64_t> offsets_;                   // [num_layers * (max_ngram_size-1) * n_heads]
    std::vector<std::vector<int64_t>> col_bounds_;   // [num_layers][num_hash_cols + 1]
};

/// Exact deterministic NumPy `np.random.default_rng(seed)` PCG64 integer generator for Engram multipliers.
std::vector<int64_t> compute_engram_hash_multipliers(
    const std::vector<int>& layer_ids, int max_ngram_size, int compressed_vocab_size);

}  // namespace laminar::dsv41
