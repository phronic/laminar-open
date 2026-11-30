// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace laminar {

namespace {

void apply_logit_transforms(
    float* work,
    int vocab_size,
    const SamplingParams& params,
    const std::vector<int32_t>* past_tokens,
    const SampleContext* ctx,
    int extra_generated) {
    // 1. Penalties (repetition, presence, frequency)
    if (past_tokens && !past_tokens->empty() && params.has_penalties()) {
        std::unordered_map<int32_t, int> counts;
        counts.reserve(past_tokens->size());
        for (int32_t tid : *past_tokens) {
            if (tid >= 0 && tid < vocab_size) counts[tid] += 1;
        }
        for (const auto& [tid, cnt] : counts) {
            float v = work[tid];
            if (params.repetition_penalty != 1.0f) {
                v = (v > 0.0f) ? (v / params.repetition_penalty) : (v * params.repetition_penalty);
            }
            v -= params.presence_penalty;
            v -= params.frequency_penalty * static_cast<float>(cnt);
            work[tid] = v;
        }
    }

    // 2. Sparse logit_bias (OpenAI logit_bias: -100..+100)
    for (const auto& [tid, bias] : params.logit_bias) {
        if (tid >= 0 && tid < vocab_size && std::isfinite(bias)) {
            work[tid] += bias;
        }
    }

    // 3. min_tokens EOS suppression
    if (ctx && ctx->eos_ids && params.min_tokens > 0 &&
        (ctx->generated_so_far + extra_generated) < params.min_tokens) {
        for (int32_t eid : *ctx->eos_ids) {
            if (eid >= 0 && eid < vocab_size) {
                work[eid] = -std::numeric_limits<float>::infinity();
            }
        }
    }

    // 4. Grammar constraint bitmask (XGrammar)
    if (ctx && ctx->grammar && !ctx->grammar->is_terminated()) {
        ctx->grammar->apply_mask_inplace(work, vocab_size);
    }
}

int32_t argmax_finite_fallback(const float* work, int vocab_size) {
    int32_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab_size; ++i) {
        if (work[i] > best_val) {
            best_val = work[i];
            best_id = i;
        }
    }
    return best_id;
}

}  // namespace

TokenLogprobInfo compute_token_logprob(
    const float* logits,
    int vocab_size,
    int32_t chosen_id,
    int top_logprobs) {
    TokenLogprobInfo info;
    info.token_id = chosen_id;
    if (!logits || vocab_size <= 0) return info;

    float max_l = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab_size; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    if (!std::isfinite(max_l)) {
        info.logprob = 0.0f;
        return info;
    }

    double sum_exp = 0.0;
    const int k = std::clamp(top_logprobs, 0, 20);
    // Keep a small sorted top-k buffer in O(V * k) where k <= 20 (zero heap churn!)
    std::pair<float, int32_t> top_buf[21];
    int top_n = 0;
    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v == -std::numeric_limits<float>::infinity()) continue;
        const float d = v - max_l;
        if (d > -80.0f) sum_exp += std::exp(static_cast<double>(d));
        if (k > 0) {
            if (top_n < k || v > top_buf[top_n - 1].first) {
                int pos = (top_n < k) ? top_n++ : (k - 1);
                top_buf[pos] = {v, i};
                while (pos > 0 && top_buf[pos].first > top_buf[pos - 1].first) {
                    std::swap(top_buf[pos], top_buf[pos - 1]);
                    --pos;
                }
            }
        }
    }
    const double lse = static_cast<double>(max_l) + std::log(std::max(sum_exp, 1e-30));
    if (chosen_id >= 0 && chosen_id < vocab_size && std::isfinite(logits[chosen_id])) {
        info.logprob = static_cast<float>(static_cast<double>(logits[chosen_id]) - lse);
    } else {
        info.logprob = -100.0f;
    }
    if (k > 0) {
        info.top_logprobs.reserve(static_cast<size_t>(top_n));
        for (int i = 0; i < top_n; ++i) {
            TopLogprobEntry e;
            e.token_id = top_buf[i].second;
            e.logprob = static_cast<float>(static_cast<double>(top_buf[i].first) - lse);
            info.top_logprobs.push_back(e);
        }
    }
    return info;
}

int32_t sample_next_token(
    const float* logits,
    int vocab_size,
    const SamplingParams& params,
    const std::vector<int32_t>* past_tokens,
    std::mt19937_64* rng,
    const SampleContext* ctx) {
    if (vocab_size <= 0 || !logits) return 0;

    const bool need_logprobs = (ctx && ctx->out_logprobs && (params.logprobs || params.top_logprobs > 0));
    const bool has_grammar = (ctx && ctx->grammar && !ctx->grammar->is_terminated());
    const bool has_min_tok = (ctx && ctx->eos_ids && params.min_tokens > 0 && ctx->generated_so_far < params.min_tokens);
    const bool has_transforms =
        (past_tokens && !past_tokens->empty() && params.has_penalties()) ||
        !params.logit_bias.empty() || has_min_tok || has_grammar;

    // Fast path: greedy with zero transforms and no logprobs
    if (params.is_greedy() && !has_transforms && !need_logprobs) {
        return argmax_finite_fallback(logits, vocab_size);
    }

    std::vector<float> work(logits, logits + vocab_size);
    if (has_transforms) {
        apply_logit_transforms(work.data(), vocab_size, params, past_tokens, ctx, 0);
    }

    int32_t chosen = 0;
    if (params.is_greedy()) {
        chosen = argmax_finite_fallback(work.data(), vocab_size);
    } else {
        const float inv_t = 1.0f / std::max(params.temperature, 1e-5f);
        float max_l = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            if (!std::isfinite(work[i])) continue;
            float v = work[i] * inv_t;
            if (v > max_l) max_l = v;
        }
        if (!std::isfinite(max_l)) {
            chosen = argmax_finite_fallback(logits, vocab_size);
        } else {
            const float cutoff = max_l - 13.82f;
            std::vector<std::pair<float, int32_t>> cand;
            cand.reserve(256);
            double tail_mass = 0.0;
            for (int i = 0; i < vocab_size; ++i) {
                if (!std::isfinite(work[i])) continue;
                float v = work[i] * inv_t;
                if (v >= cutoff) {
                    cand.emplace_back(v, i);
                } else {
                    tail_mass += std::exp(static_cast<double>(v - max_l));
                }
            }
            if (cand.empty()) {
                chosen = argmax_finite_fallback(work.data(), vocab_size);
            } else {
                int k = (params.top_k > 0 && params.top_k < static_cast<int>(cand.size()))
                            ? params.top_k
                            : static_cast<int>(cand.size());
                if (k < static_cast<int>(cand.size())) {
                    std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    cand.resize(k);
                    tail_mass = 0.0;
                }
                std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

                std::vector<double> probs(cand.size());
                double sum_p = tail_mass;
                for (size_t i = 0; i < cand.size(); ++i) {
                    double p = std::exp(static_cast<double>(cand[i].first - max_l));
                    probs[i] = p;
                    sum_p += p;
                }
                for (double& p : probs) p /= sum_p;

                size_t keep = cand.size();
                if (params.min_p > 0.0f) {
                    double thr = static_cast<double>(params.min_p) * probs[0];
                    for (size_t i = 1; i < keep; ++i) {
                        if (probs[i] < thr) {
                            keep = i;
                            break;
                        }
                    }
                }
                if (params.top_p < 1.0f) {
                    double cum = 0.0;
                    for (size_t i = 0; i < keep; ++i) {
                        cum += probs[i];
                        if (cum > static_cast<double>(params.top_p) && i >= 1) {
                            keep = i + 1;
                            break;
                        }
                    }
                }
                probs.resize(keep);

                thread_local std::mt19937_64 local_rng(std::random_device{}());
                std::mt19937_64* g = rng ? rng : &local_rng;
                std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
                chosen = cand[dist(*g)].second;
            }
        }
    }

    if (need_logprobs) {
        ctx->out_logprobs->push_back(compute_token_logprob(work.data(), vocab_size, chosen, params.top_logprobs));
    }
    if (has_grammar) {
        (void)ctx->grammar->accept_token(chosen);
    }
    return chosen;
}

std::vector<int32_t> verify_and_sample_spec_block(
    const float* logits_block,
    int block_size,
    int vocab_size,
    const int32_t* draft_tokens,
    const SamplingParams& params,
    const std::vector<int32_t>* past_tokens,
    std::mt19937_64* rng,
    const SampleContext* ctx) {
    std::vector<int32_t> accepted;
    if (!logits_block || block_size <= 0 || vocab_size <= 0) return accepted;
    const int K = block_size - 1;
    accepted.reserve(static_cast<size_t>(block_size));

    const bool has_penalties = past_tokens && !past_tokens->empty() && params.has_penalties();
    const bool need_logprobs = (ctx && ctx->out_logprobs && (params.logprobs || params.top_logprobs > 0));
    RequestGrammarMatcher* gm = ctx ? ctx->grammar : nullptr;

    std::vector<int32_t> running_past;
    if (has_penalties) running_past = *past_tokens;

    thread_local std::mt19937_64 local_rng(std::random_device{}());
    std::mt19937_64* g = rng ? rng : &local_rng;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::vector<float> work(static_cast<size_t>(vocab_size));

    for (int j = 0; j < K; ++j) {
        if (gm && gm->is_terminated()) return accepted;

        const float* row = logits_block + static_cast<size_t>(j) * vocab_size;
        int32_t dtok = draft_tokens ? draft_tokens[j] : -1;

        std::copy(row, row + vocab_size, work.begin());
        apply_logit_transforms(work.data(), vocab_size, params, has_penalties ? &running_past : nullptr, ctx, j);

        if (params.is_greedy()) {
            int32_t pred = argmax_finite_fallback(work.data(), vocab_size);
            if (need_logprobs) {
                ctx->out_logprobs->push_back(compute_token_logprob(work.data(), vocab_size, pred, params.top_logprobs));
            }
            if (gm) (void)gm->accept_token(pred);
            accepted.push_back(pred);
            if (has_penalties) running_past.push_back(pred);
            if (pred != dtok || (gm && gm->is_terminated())) return accepted;
            continue;
        }

        const float inv_t = 1.0f / std::max(params.temperature, 1e-5f);
        float max_l = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            if (!std::isfinite(work[i])) continue;
            float v = work[i] * inv_t;
            if (v > max_l) max_l = v;
        }
        if (!std::isfinite(max_l)) {
            int32_t pred = argmax_finite_fallback(row, vocab_size);
            if (need_logprobs) {
                ctx->out_logprobs->push_back(compute_token_logprob(row, vocab_size, pred, params.top_logprobs));
            }
            if (gm) (void)gm->accept_token(pred);
            accepted.push_back(pred);
            return accepted;
        }

        const float cutoff = max_l - 13.82f;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(256);
        double tail_mass = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            if (!std::isfinite(work[i])) continue;
            float v = work[i] * inv_t;
            if (v >= cutoff || i == dtok) {
                cand.emplace_back(v, i);
            } else {
                tail_mass += std::exp(static_cast<double>(v - max_l));
            }
        }
        if (cand.empty()) {
            int32_t pred = argmax_finite_fallback(work.data(), vocab_size);
            if (need_logprobs) {
                ctx->out_logprobs->push_back(compute_token_logprob(work.data(), vocab_size, pred, params.top_logprobs));
            }
            if (gm) (void)gm->accept_token(pred);
            accepted.push_back(pred);
            return accepted;
        }

        int k = (params.top_k > 0 && params.top_k < static_cast<int>(cand.size()))
                    ? params.top_k
                    : static_cast<int>(cand.size());
        if (k < static_cast<int>(cand.size())) {
            std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize(k);
            tail_mass = 0.0;
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        std::vector<double> probs(cand.size());
        double sum_p = tail_mass;
        for (size_t i = 0; i < cand.size(); ++i) {
            double p = std::exp(static_cast<double>(cand[i].first - max_l));
            probs[i] = p;
            sum_p += p;
        }
        for (double& p : probs) p /= sum_p;
        size_t keep = cand.size();
        if (params.min_p > 0.0f) {
            double thresh = probs[0] * static_cast<double>(params.min_p);
            size_t cnt = 0;
            while (cnt < keep && probs[cnt] >= thresh) ++cnt;
            keep = std::max<size_t>(1, cnt);
        }
        if (params.top_p < 1.0f) {
            double cum = 0.0;
            size_t cnt = 0;
            for (; cnt < keep; ++cnt) {
                cum += probs[cnt];
                if (cum >= static_cast<double>(params.top_p)) { ++cnt; break; }
            }
            keep = std::max<size_t>(1, cnt);
        }
        probs.resize(keep);
        double renorm = 0.0;
        for (double p : probs) renorm += p;
        if (renorm > 0.0) {
            for (double& p : probs) p /= renorm;
        }

        double p_draft = 0.0;
        ssize_t draft_idx = -1;
        for (size_t i = 0; i < keep; ++i) {
            if (cand[i].second == dtok) {
                p_draft = probs[i];
                draft_idx = static_cast<ssize_t>(i);
                break;
            }
        }

        if (draft_idx >= 0 && u01(*g) < p_draft) {
            if (need_logprobs) {
                ctx->out_logprobs->push_back(compute_token_logprob(work.data(), vocab_size, dtok, params.top_logprobs));
            }
            if (gm) (void)gm->accept_token(dtok);
            accepted.push_back(dtok);
            if (has_penalties) running_past.push_back(dtok);
            if (gm && gm->is_terminated()) return accepted;
        } else {
            if (draft_idx >= 0 && keep > 1) {
                probs[static_cast<size_t>(draft_idx)] = 0.0;
                double rem = 0.0;
                for (double p : probs) rem += p;
                if (rem <= 1e-12) probs[static_cast<size_t>(draft_idx)] = 1.0;
            }
            std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
            int32_t corr = cand[dist(*g)].second;
            if (need_logprobs) {
                ctx->out_logprobs->push_back(compute_token_logprob(work.data(), vocab_size, corr, params.top_logprobs));
            }
            if (gm) (void)gm->accept_token(corr);
            accepted.push_back(corr);
            return accepted;
        }
    }

    if (gm && gm->is_terminated()) return accepted;

    SampleContext bonus_ctx;
    if (ctx) {
        bonus_ctx = *ctx;
        bonus_ctx.generated_so_far += K;
    }
    const float* bonus_row = logits_block + static_cast<size_t>(K) * vocab_size;
    int32_t bonus = sample_next_token(
        bonus_row, vocab_size, params, has_penalties ? &running_past : nullptr, g, ctx ? &bonus_ctx : nullptr);
    accepted.push_back(bonus);
    return accepted;
}

std::pair<bool, std::string> check_stop_strings(
    const std::string& text, const std::vector<std::string>& stop_strings, bool include_stop_str) {
    if (stop_strings.empty()) return {false, text};
    size_t earliest = std::string::npos;
    size_t match_len = 0;
    for (const auto& s : stop_strings) {
        if (s.empty()) continue;
        size_t pos = text.find(s);
        if (pos != std::string::npos && (earliest == std::string::npos || pos < earliest)) {
            earliest = pos;
            match_len = s.size();
        }
    }
    if (earliest != std::string::npos) {
        return {true, text.substr(0, include_stop_str ? (earliest + match_len) : earliest)};
    }
    return {false, text};
}

}  // namespace laminar
