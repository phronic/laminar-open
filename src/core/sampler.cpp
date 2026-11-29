// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace laminar {

int32_t sample_next_token(
    const float* logits,
    int vocab_size,
    const SamplingParams& params,
    const std::vector<int32_t>* past_tokens,
    std::mt19937_64* rng) {
    if (vocab_size <= 0 || !logits) return 0;

    const bool has_penalties = past_tokens && !past_tokens->empty() &&
                               (params.repetition_penalty != 1.0f ||
                                params.presence_penalty != 0.0f ||
                                params.frequency_penalty != 0.0f);

    // Fast path: greedy with no penalties (zero allocation!)
    if (params.is_greedy() && !has_penalties) {
        int32_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return best_id;
    }

    std::vector<float> work(logits, logits + vocab_size);

    if (has_penalties) {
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

    if (params.is_greedy()) {
        auto it = std::max_element(work.begin(), work.end());
        return static_cast<int32_t>(std::distance(work.begin(), it));
    }

    const float inv_t = 1.0f / std::max(params.temperature, 1e-5f);
    float max_l = -1e30f;
    for (int i = 0; i < vocab_size; ++i) {
        float v = work[i] * inv_t;
        if (v > max_l) max_l = v;
    }
    const float cutoff = max_l - 13.82f;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(256);
    double tail_mass = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        float v = work[i] * inv_t;
        if (v >= cutoff) {
            cand.emplace_back(v, i);
        } else {
            tail_mass += std::exp(static_cast<double>(v - max_l));
        }
    }
    int k = (params.top_k > 0 && params.top_k < vocab_size) ? params.top_k : vocab_size;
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
    // Apply top_p and min_p truncation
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
    return cand[dist(*g)].second;
}

std::vector<int32_t> verify_and_sample_spec_block(
    const float* logits_block,
    int block_size,
    int vocab_size,
    const int32_t* draft_tokens,
    const SamplingParams& params,
    const std::vector<int32_t>* past_tokens,
    std::mt19937_64* rng) {
    std::vector<int32_t> accepted;
    if (!logits_block || block_size <= 0 || vocab_size <= 0) return accepted;
    const int K = block_size - 1;
    accepted.reserve(static_cast<size_t>(block_size));

    std::vector<int32_t> running_past;
    const bool has_penalties = past_tokens && !past_tokens->empty() &&
                               (params.repetition_penalty != 1.0f ||
                                params.presence_penalty != 0.0f ||
                                params.frequency_penalty != 0.0f);
    if (has_penalties) {
        running_past = *past_tokens;
    }

    thread_local std::mt19937_64 local_rng(std::random_device{}());
    std::mt19937_64* g = rng ? rng : &local_rng;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (int j = 0; j < K; ++j) {
        const float* row = logits_block + static_cast<size_t>(j) * vocab_size;
        int32_t dtok = draft_tokens ? draft_tokens[j] : -1;

        if (params.is_greedy()) {
            int32_t pred = sample_next_token(row, vocab_size, params, has_penalties ? &running_past : nullptr, g);
            accepted.push_back(pred);
            if (has_penalties) running_past.push_back(pred);
            if (pred != dtok) return accepted;
            continue;
        }

        // Stochastic rejection sampling (exact target distribution preservation!)
        std::vector<float> work(row, row + vocab_size);
        if (has_penalties) {
            std::unordered_map<int32_t, int> counts;
            for (int32_t t : running_past) counts[t] += 1;
            for (const auto& [t, c] : counts) {
                if (t < 0 || t >= vocab_size) continue;
                if (params.repetition_penalty != 1.0f) {
                    work[t] = (work[t] > 0.0f) ? (work[t] / params.repetition_penalty)
                                               : (work[t] * params.repetition_penalty);
                }
                work[t] -= params.frequency_penalty * static_cast<float>(c) + params.presence_penalty;
            }
        }
        const float inv_t = 1.0f / std::max(params.temperature, 1e-5f);
        // Fast O(V) 2-pass exact top-K/top-P shortlist (eliminates 152K O(V log V) sort -> ~0.15ms vs ~15ms!):
        // Find max logit first, then keep only tokens within log(1e-6) = -13.82 of max (typically < 100 tokens!)
        // plus explicit draft token so exact softmax/top_p/min_p/rejection prob is identical to 1e-6!
        float max_l = -1e30f;
        for (int i = 0; i < vocab_size; ++i) {
            float v = work[i] * inv_t;
            if (v > max_l) max_l = v;
        }
        const float cutoff = max_l - 13.82f;  // exp(-13.82) < 1e-6
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(256);
        double tail_mass = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            float v = work[i] * inv_t;
            if (v >= cutoff || i == dtok) {
                cand.emplace_back(v, i);
            } else {
                tail_mass += std::exp(static_cast<double>(v - max_l));
            }
        }
        int k = (params.top_k > 0 && params.top_k < static_cast<int>(cand.size())) ? params.top_k : static_cast<int>(cand.size());
        if (k < static_cast<int>(cand.size())) {
            std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize(k);
            tail_mass = 0.0;  // top_k truncates tail strictly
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

        // Look up p_target(draft_token) inside filtered distribution
        double p_draft = 0.0;
        ssize_t draft_idx = -1;
        for (size_t i = 0; i < keep; ++i) {
            if (cand[i].second == dtok) {
                p_draft = probs[i];
                draft_idx = static_cast<ssize_t>(i);
                break;
            }
        }

        // Exact rejection test for one-hot greedy draft q(dtok) = 1:
        // Accept with prob min(1, p_target(dtok) / 1) = p_draft; else sample from residual (p_target with dtok zeroed)
        if (draft_idx >= 0 && u01(*g) < p_draft) {
            accepted.push_back(dtok);
            if (has_penalties) running_past.push_back(dtok);
        } else {
            if (draft_idx >= 0 && keep > 1) {
                probs[static_cast<size_t>(draft_idx)] = 0.0;
                double rem = 0.0;
                for (double p : probs) rem += p;
                if (rem <= 1e-12) probs[static_cast<size_t>(draft_idx)] = 1.0;
            }
            std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
            int32_t corr = cand[dist(*g)].second;
            accepted.push_back(corr);
            return accepted;
        }
    }

    // All K draft tokens accepted -> sample bonus token from position K!
    const float* bonus_row = logits_block + static_cast<size_t>(K) * vocab_size;
    int32_t bonus = sample_next_token(bonus_row, vocab_size, params, has_penalties ? &running_past : nullptr, g);
    accepted.push_back(bonus);
    return accepted;
}

std::pair<bool, std::string> check_stop_strings(
    const std::string& text, const std::vector<std::string>& stop_strings) {
    if (stop_strings.empty()) return {false, text};
    size_t earliest = std::string::npos;
    for (const auto& s : stop_strings) {
        if (s.empty()) continue;
        size_t pos = text.find(s);
        if (pos != std::string::npos && (earliest == std::string::npos || pos < earliest)) {
            earliest = pos;
        }
    }
    if (earliest != std::string::npos) {
        return {true, text.substr(0, earliest)};
    }
    return {false, text};
}

}  // namespace laminar
