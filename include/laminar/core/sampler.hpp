// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/types.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <unordered_set>
#include <vector>

namespace laminar {

/// Optional context passed to `sample_next_token` / `verify_and_sample_spec_block` for
/// grammar-constrained decoding, `min_tokens` EOS masking, and exact OpenAI `logprobs`/`top_logprobs`.
struct SampleContext {
    RequestGrammarMatcher* grammar = nullptr;             // Non-null -> mask & advance matcher per accepted token
    const std::unordered_set<int32_t>* eos_ids = nullptr; // Used when `generated_so_far < params.min_tokens`
    const std::vector<int32_t>* prompt_tokens = nullptr;  // Prompt tokens (only affect `repetition_penalty`, never presence/frequency)
    int generated_so_far = 0;                             // Tokens already generated prior to this call
    std::vector<TokenLogprobInfo>* out_logprobs = nullptr;// Non-null -> append exact logprob/top_logprobs per token
};

/// Compute exact log-softmax logprob for `chosen_id` and `top_k_logprobs` highest-logprob tokens from FP32 `logits`.
TokenLogprobInfo compute_token_logprob(
    const float* logits,
    int vocab_size,
    int32_t chosen_id,
    int top_logprobs);

/// Sample a single token ID from FP32 logits `[vocab_size]`.
/// Applies penalties, `logit_bias`, `min_tokens` EOS suppression, optional `grammar_matcher` mask,
/// and optionally records exact `TokenLogprobInfo` and advances `ctx->grammar->accept_token(tok)`.
int32_t sample_next_token(
    const float* logits,
    int vocab_size,
    const SamplingParams& params,
    const std::vector<int32_t>* past_tokens = nullptr,
    std::mt19937_64* rng = nullptr,
    const SampleContext* ctx = nullptr);

/// Exact speculative verification + stochastic rejection sampling (Leviathan et al. / SGLang)
/// with full support for penalties, `logit_bias`, `min_tokens`, exact `logprobs`/`top_logprobs`,
/// and stateful `RequestGrammarMatcher` (masks logits at each position `j`, advances matcher on each
/// accepted token, and stops immediately if matcher terminates!).
std::vector<int32_t> verify_and_sample_spec_block(
    const float* logits_block,
    int block_size,
    int vocab_size,
    const int32_t* draft_tokens,
    const SamplingParams& params,
    const std::vector<int32_t>* past_tokens = nullptr,
    std::mt19937_64* rng = nullptr,
    const SampleContext* ctx = nullptr);

/// Check if `text` contains any stop string; returns `(stopped, trimmed_text)`.
std::pair<bool, std::string> check_stop_strings(
    const std::string& text,
    const std::vector<std::string>& stop_strings,
    bool include_stop_str = false);

/// Length of the longest suffix of `text` that is a strict prefix of any non-empty stop string.
/// Used by streaming/incremental detokenization to hold back partial stop-string matches.
size_t stop_string_holdback_len(
    std::string_view text,
    const std::vector<std::string>& stop_strings);
}  // namespace laminar
