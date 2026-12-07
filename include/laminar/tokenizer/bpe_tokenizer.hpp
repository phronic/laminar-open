// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <array>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace laminar {

/// Native C++20 Byte-Level BPE tokenizer reading HuggingFace `tokenizer.json` directly.
/// Supports:
/// - Special / added tokens (longest-match splitting before pre-tokenization)
/// - Exact GPT-2 / Qwen2 / MiMo byte-to-unicode table
/// - Exact Qwen2 / MiMo Unicode-aware pre-tokenizer splitting (contractions, letters, single digits, punctuation, whitespace/newlines)
/// - Exact rank-ordered BPE pair merges + UTF-8 byte decoding
class BpeTokenizer {
public:
    BpeTokenizer() = default;

    /// Load vocabulary, merges, and added/special tokens from HuggingFace `tokenizer.json`.
    void load_from_file(const std::string& tokenizer_json_path);

    /// Encode UTF-8 text into token IDs (recognizes added/special tokens like `<|im_start|>`, `<think>`, `<tool_call>`).
    std::vector<int32_t> encode(std::string_view text) const;

    /// Decode token IDs back to UTF-8 text.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const;

    /// Look up exact token ID by string (-1 if absent).
    int32_t token_to_id(std::string_view token) const;

    /// Look up token string by ID (empty if out of range).
    std::string id_to_token(int32_t id) const;

    /// Raw encoded piece table (as stored in tokenizer.json, e.g. GPT-2 ByteLevel pieces) for XGrammar.
    const std::vector<std::string>& encoded_vocab() const { return id_to_piece_; }

    /// Pre-decoded raw UTF-8/bytes per token ID (O(1) lookup for OpenAI logprobs `token`/`bytes`).
    const std::string& id_to_raw_bytes(int32_t id) const {
        static const std::string kEmpty;
        return (id >= 0 && static_cast<size_t>(id) < id_to_raw_bytes_.size()) ? id_to_raw_bytes_[id] : kEmpty;
    }

    size_t vocab_size() const { return id_to_piece_.size(); }
    enum class PreTokenizerMode { Qwen2, DeepSeekV4 };
    PreTokenizerMode pretokenizer_mode() const { return pretok_mode_; }

private:
    struct AddedToken {
        std::string content;
        int32_t id = -1;
        bool special = false;
    };
    struct TrieNode {
        // Small-fanout linear table (most trie nodes have 1-2 children); fast + compact cache footprint.
        std::vector<std::pair<uint8_t, int32_t>> children;
        int32_t match_idx = -1;  // Index into added_tokens_ if a token ends at this node
    };

    void init_byte_tables();
    std::vector<std::string> pretokenize(std::string_view text) const;
    std::vector<std::string> pretokenize_deepseek(std::string_view text) const;
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_raw_bytes_;           // Pre-decoded byte-level UTF-8 per token ID (O(1) decode!)
    std::vector<uint8_t> id_is_special_;                 // Dense bool lookup table (avoids hash set per token!)
    std::unordered_map<uint64_t, int32_t> merge_ranks_;  // (id_a << 32) | id_b -> rank
    std::unordered_map<uint64_t, int32_t> merge_result_; // (id_a << 32) | id_b -> merged_id
    int32_t byte_to_id_[256] = {};                       // Direct single-byte -> vocab token ID (avoids hash lookup)
    std::array<uint8_t, 256> added_first_byte_{};        // 1 if any added_token starts with this byte
    std::vector<TrieNode> added_trie_;                   // Prefix trie over added_tokens_ for O(N) longest-match scan
    std::array<int32_t, 256> added_trie_root_{};         // Direct first-byte -> child node index (-1 if none)
    std::vector<AddedToken> added_tokens_;               // Sorted longest-first for greedy matching
    std::unordered_set<int32_t> special_ids_;
    std::unordered_map<int32_t, std::string> added_id_to_text_;
    PreTokenizerMode pretok_mode_ = PreTokenizerMode::Qwen2;

    // ByteLevel GPT-2/Qwen2 reversible byte <-> UTF-8 string mappings
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
};

}  // namespace laminar
