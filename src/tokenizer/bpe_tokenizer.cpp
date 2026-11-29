// SPDX-License-Identifier: Apache-2.0
#include "laminar/tokenizer/bpe_tokenizer.hpp"

#include "laminar/core/json.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <stdexcept>

namespace laminar {

namespace {

inline uint64_t pair_key(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

void encode_utf8_cp(uint32_t cp, std::string& out) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

/// Decode one UTF-8 codepoint starting at `pos`; advances `pos`.
uint32_t next_utf8(std::string_view s, size_t& pos) {
    unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((b0 & 0x0F) << 12) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((b0 & 0x07) << 18) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
                      ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    ++pos;
    return b0;
}

bool is_unicode_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_unicode_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9') ||
           (cp >= 0xFF10 && cp <= 0xFF19);  // ASCII + fullwidth digits
}

bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    // Latin Extended, Greek, Cyrillic, Arabic, Hebrew, Devanagari, CJK, Hangul, Hiragana, Katakana
    if ((cp >= 0x00C0 && cp <= 0x02AF) && cp != 0x00D7 && cp != 0x00F7) return true;
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;
    if (cp >= 0x3040 && cp <= 0x30FF) return true;  // Hiragana/Katakana
    if (cp >= 0x3400 && cp <= 0x9FFF) return true;  // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;  // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true;
    return false;
}

size_t match_contraction(std::string_view s, size_t pos) {
    if (pos + 2 > s.size() || s[pos] != '\'') return 0;
    auto lo = [](char c) -> char { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); };
    char c1 = lo(s[pos + 1]);
    if (pos + 3 <= s.size()) {
        char c2 = lo(s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    return 0;
}

}  // namespace

void BpeTokenizer::init_byte_tables() {
    bool direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    cp_to_byte_.clear();
    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : next_cp++;
        byte_to_utf8_[b].clear();
        encode_utf8_cp(cp, byte_to_utf8_[b]);
        cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

void BpeTokenizer::load_from_file(const std::string& tokenizer_json_path) {
    init_byte_tables();
    Json root = Json::parse_file(tokenizer_json_path);

    const Json& model = root.at("model");
    const Json& vocab = model.at("vocab");
    if (!vocab.is_object()) {
        throw std::runtime_error("BpeTokenizer: missing model.vocab object in " + tokenizer_json_path);
    }

    int32_t max_id = -1;
    for (const auto& [k, v] : vocab.as_object()) {
        max_id = std::max(max_id, static_cast<int32_t>(v.as_int()));
    }
    const Json& added = root.at("added_tokens");
    if (added.is_array()) {
        for (const auto& item : added.as_array()) {
            max_id = std::max(max_id, static_cast<int32_t>(item.at("id").as_int()));
        }
    }

    piece_to_id_.clear();
    piece_to_id_.reserve(max_id + 1);
    id_to_piece_.assign(static_cast<size_t>(max_id + 1), "");
    for (const auto& [k, v] : vocab.as_object()) {
        int32_t id = static_cast<int32_t>(v.as_int());
        piece_to_id_[k] = id;
        if (id >= 0 && static_cast<size_t>(id) < id_to_piece_.size()) {
            id_to_piece_[id] = k;
        }
    }

    added_tokens_.clear();
    special_ids_.clear();
    added_id_to_text_.clear();
    if (added.is_array()) {
        for (const auto& item : added.as_array()) {
            AddedToken at;
            at.content = item.at("content").as_string();
            at.id = static_cast<int32_t>(item.at("id").as_int());
            at.special = item.at("special").as_bool(false);
            if (at.id >= 0 && !at.content.empty()) {
                piece_to_id_[at.content] = at.id;
                if (static_cast<size_t>(at.id) < id_to_piece_.size()) {
                    id_to_piece_[at.id] = at.content;
                }
                added_id_to_text_[at.id] = at.content;
                if (at.special) special_ids_.insert(at.id);
                added_tokens_.push_back(std::move(at));
            }
        }
    }
    // Longest-first order so e.g. `<|mimo_audio_start|>` matches before any shorter prefix
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });
    // Pre-decode every token ID once at load time -> O(1) memcpy per token during streaming/batched decode!
    id_to_raw_bytes_.assign(id_to_piece_.size(), "");
    id_is_special_.assign(id_to_piece_.size(), 0);
    for (int32_t sid : special_ids_) {
        if (sid >= 0 && static_cast<size_t>(sid) < id_is_special_.size()) id_is_special_[sid] = 1;
    }
    for (size_t id = 0; id < id_to_piece_.size(); ++id) {
        auto ait = added_id_to_text_.find(static_cast<int32_t>(id));
        if (ait != added_id_to_text_.end()) {
            id_to_raw_bytes_[id] = ait->second;
            continue;
        }
        const std::string& piece = id_to_piece_[id];
        std::string raw;
        raw.reserve(piece.size());
        size_t pos = 0;
        while (pos < piece.size()) {
            uint32_t cp = next_utf8(piece, pos);
            auto bit = cp_to_byte_.find(cp);
            if (bit != cp_to_byte_.end()) raw.push_back(static_cast<char>(bit->second));
            else encode_utf8_cp(cp, raw);
        }
        id_to_raw_bytes_[id] = std::move(raw);
    }

    merge_ranks_.clear();
    merge_result_.clear();
    const Json& merges = model.at("merges");
    if (merges.is_array()) {
        merge_ranks_.reserve(merges.size());
        merge_result_.reserve(merges.size());
        int32_t rank = 0;
        for (const auto& m : merges.as_array()) {
            std::string a, b;
            if (m.is_array() && m.size() == 2) {
                a = m[0].as_string();
                b = m[1].as_string();
            } else if (m.is_string()) {
                const std::string& ms = m.as_string();
                size_t sp = ms.find(' ');
                if (sp == std::string::npos) continue;
                a = ms.substr(0, sp);
                b = ms.substr(sp + 1);
            } else {
                continue;
            }
            auto ita = piece_to_id_.find(a);
            auto itb = piece_to_id_.find(b);
            if (ita == piece_to_id_.end() || itb == piece_to_id_.end()) {
                ++rank;
                continue;
            }
            std::string merged = a + b;
            auto itm = piece_to_id_.find(merged);
            if (itm != piece_to_id_.end()) {
                uint64_t pk = pair_key(ita->second, itb->second);
                merge_ranks_[pk] = rank;
                merge_result_[pk] = itm->second;
            }
            ++rank;
        }
    }
}

/// Exact Qwen2 / MiMo pre-tokenizer regex implemented directly in C++20:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
std::vector<std::string> BpeTokenizer::pretokenize(std::string_view text) const {
    std::vector<std::string> chunks;
    size_t pos = 0;
    const size_t n = text.size();

    while (pos < n) {
        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (size_t clen = match_contraction(text, pos); clen > 0) {
            chunks.emplace_back(text.substr(pos, clen));
            pos += clen;
            continue;
        }

        size_t p0 = pos;
        uint32_t cp0 = next_utf8(text, p0);

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_unicode_letter(cp0)) {
            size_t end = p0;
            while (end < n) {
                size_t probe = end;
                uint32_t cp = next_utf8(text, probe);
                if (!is_unicode_letter(cp)) break;
                end = probe;
            }
            chunks.emplace_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_unicode_number(cp0) && p0 < n) {
            size_t p1 = p0;
            uint32_t cp1 = next_utf8(text, p1);
            if (is_unicode_letter(cp1)) {
                size_t end = p1;
                while (end < n) {
                    size_t probe = end;
                    uint32_t cp = next_utf8(text, probe);
                    if (!is_unicode_letter(cp)) break;
                    end = probe;
                }
                chunks.emplace_back(text.substr(pos, end - pos));
                pos = end;
                continue;
            }
        }

        // 3. \p{N} (single digit!)
        if (is_unicode_number(cp0)) {
            chunks.emplace_back(text.substr(pos, p0 - pos));
            pos = p0;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            size_t cur = pos;
            bool ok = false;
            if (cur < n && text[cur] == ' ') {
                size_t p_after_sp = cur + 1;
                if (p_after_sp < n) {
                    size_t probe = p_after_sp;
                    uint32_t cp = next_utf8(text, probe);
                    if (!is_unicode_ws(cp) && !is_unicode_letter(cp) && !is_unicode_number(cp)) {
                        cur = probe;
                        ok = true;
                    }
                }
            } else if (!is_unicode_ws(cp0) && !is_unicode_letter(cp0) && !is_unicode_number(cp0)) {
                cur = p0;
                ok = true;
            }
            if (ok) {
                while (cur < n) {
                    size_t probe = cur;
                    uint32_t cp = next_utf8(text, probe);
                    if (is_unicode_ws(cp) || is_unicode_letter(cp) || is_unicode_number(cp)) break;
                    cur = probe;
                }
                while (cur < n && (text[cur] == '\r' || text[cur] == '\n')) ++cur;
                chunks.emplace_back(text.substr(pos, cur - pos));
                pos = cur;
                continue;
            }
        }

        // 5. \s*[\r\n]+  or  \s+(?!\S)  or  \s+
        if (is_unicode_ws(cp0)) {
            size_t ws_end = p0;
            size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? p0 : std::string::npos;
            while (ws_end < n) {
                size_t probe = ws_end;
                uint32_t cp = next_utf8(text, probe);
                if (!is_unicode_ws(cp)) break;
                ws_end = probe;
                if (cp == '\r' || cp == '\n') last_nl_end = ws_end;
            }
            if (last_nl_end != std::string::npos) {
                // \s*[\r\n]+
                chunks.emplace_back(text.substr(pos, last_nl_end - pos));
                pos = last_nl_end;
            } else if (ws_end < n && ws_end > p0) {
                // \s+(?!\S): leave last single whitespace char for next word!
                // Find start of last whitespace char before ws_end
                size_t prev_ws = pos;
                size_t cur = pos;
                while (cur < ws_end) {
                    prev_ws = cur;
                    next_utf8(text, cur);
                }
                chunks.emplace_back(text.substr(pos, prev_ws - pos));
                pos = prev_ws;
            } else {
                chunks.emplace_back(text.substr(pos, ws_end - pos));
                pos = ws_end;
            }
            continue;
        }

        // Fallback single codepoint
        chunks.emplace_back(text.substr(pos, p0 - pos));
        pos = p0;
    }

    return chunks;
}

void BpeTokenizer::bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    // Fast path: whole byte-encoded piece directly in vocab (e.g. common words)
    std::string bpiece;
    bpiece.reserve(chunk.size() * 2);
    for (unsigned char b : chunk) bpiece += byte_to_utf8_[b];
    if (auto it = piece_to_id_.find(bpiece); it != piece_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    std::vector<int32_t> syms;
    syms.reserve(chunk.size());
    for (unsigned char b : chunk) {
        auto it = piece_to_id_.find(byte_to_utf8_[b]);
        if (it != piece_to_id_.end()) {
            syms.push_back(it->second);
        }
    }

    while (syms.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        int32_t best_merged = -1;
        size_t best_idx = 0;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            uint64_t pk = pair_key(syms[i], syms[i + 1]);
            auto it = merge_ranks_.find(pk);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_merged = merge_result_.at(pk);
                best_idx = i;
            }
        }
        if (best_merged < 0) break;

        // Merge all non-overlapping occurrences of the winning pair
        int32_t a = syms[best_idx];
        int32_t b = syms[best_idx + 1];
        std::vector<int32_t> next;
        next.reserve(syms.size() - 1);
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                next.push_back(best_merged);
                i += 2;
            } else {
                next.push_back(syms[i]);
                ++i;
            }
        }
        syms.swap(next);
    }

    out.insert(out.end(), syms.begin(), syms.end());
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;

    // Split on added/special tokens first (exact longest match at earliest occurrence)
    size_t pos = 0;
    while (pos < text.size()) {
        size_t earliest = std::string::npos;
        const AddedToken* matched = nullptr;
        for (const auto& at : added_tokens_) {
            size_t found = text.find(at.content, pos);
            if (found != std::string::npos) {
                if (earliest == std::string::npos || found < earliest ||
                    (found == earliest && at.content.size() > matched->content.size())) {
                    earliest = found;
                    matched = &at;
                }
            }
        }
        if (!matched) {
            auto chunks = pretokenize(text.substr(pos));
            for (const auto& c : chunks) bpe_encode_chunk(c, out);
            break;
        }
        if (earliest > pos) {
            auto chunks = pretokenize(text.substr(pos, earliest - pos));
            for (const auto& c : chunks) bpe_encode_chunk(c, out);
        }
        out.push_back(matched->id);
        pos = earliest + matched->content.size();
    }
    return out;
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string raw_bytes;
    raw_bytes.reserve(ids.size() * 6);
    const size_t n = id_to_raw_bytes_.size();
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= n) continue;
        if (skip_special_tokens && id_is_special_[static_cast<size_t>(id)]) continue;
        raw_bytes += id_to_raw_bytes_[static_cast<size_t>(id)];
    }
    return raw_bytes;
}

int32_t BpeTokenizer::token_to_id(std::string_view token) const {
    auto it = piece_to_id_.find(std::string(token));
    return it != piece_to_id_.end() ? it->second : -1;
}

std::string BpeTokenizer::id_to_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return "";
    return id_to_piece_[id];
}

}  // namespace laminar
