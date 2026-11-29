// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/types.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace laminar {

/// Sample a single token ID from FP32 logits `[vocab_size]`.
int32_t sample_next_token(
    const float* logits,
    int vocab_size,
    const SamplingParams& params,
    const std::vector<int32_t>* past_tokens = nullptr,
    std::mt19937_64* rng = nullptr);

/// Exact speculative verification + stochastic rejection sampling (Leviathan et al. / SGLang):
/// Given `draft_tokens[0..K-1]` (K = block_size - 1 = 7) and target FP32 logits `[K + 1, vocab_size]`:
/// - If `params.is_greedy()` (no penalties): exact greedy chain match + argmax bonus token.
/// - If non-greedy (`temperature > 0`): applies penalties, temperature, top-k, top-p, min-p to compute
///   exact target distribution `p_target(x)` at each position `j = 0..K-1`. Under DFlash greedy draft
///   proposal `q(draft_j) = 1`, accepts `draft_j` with probability `p_target(draft_j)` (exact lossless
///   rejection sampling for deterministic draft!), and on first rejection samples from residual
///   `p_target` excluding rejected mass (`max(0, p_target - q)` renormalized, falling back to `p_target`
///   if mass is 0). If all K accepted, samples bonus token from `logits[K]`!
/// Returns accepted tokens (1..K+1 tokens: accepted draft tokens + 1 bonus/correction token).
std::vector<int32_t> verify_and_sample_spec_block(
    const float* logits_block,
    int block_size,
    int vocab_size,
    const int32_t* draft_tokens,
    const SamplingParams& params,
    const std::vector<int32_t>* past_tokens = nullptr,
    std::mt19937_64* rng = nullptr);

/// Check if `text` contains any stop string; returns `(stopped, trimmed_text)`.
std::pair<bool, std::string> check_stop_strings(
    const std::string& text,
    const std::vector<std::string>& stop_strings);

}  // namespace laminar
