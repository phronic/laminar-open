// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <sstream>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace laminar {

namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}
#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static size_t scan_json_str_avx2(const char* p, size_t n, size_t i) {
    const __m256i v_quote = _mm256_set1_epi8('"');
    const __m256i v_bs = _mm256_set1_epi8('\\');
    while (i + 32 <= n) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
        const __m256i cmp = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_bs));
        const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(cmp));
        if (mask != 0u) return i + static_cast<size_t>(__builtin_ctz(mask));
        i += 32;
    }
    while (i < n && p[i] != '"' && p[i] != '\\') ++i;
    return i;
}
__attribute__((target("avx2")))
static size_t scan_escape_str_avx2(const char* p, size_t n, size_t i) {
    const __m256i v_quote = _mm256_set1_epi8('"');
    const __m256i v_bs = _mm256_set1_epi8('\\');
    const __m256i v_low = _mm256_set1_epi8(0x20);
    const __m256i v_zero = _mm256_setzero_si256();
    while (i + 32 <= n) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
        const __m256i is_nonascii = _mm256_cmpgt_epi8(v_zero, v);
        const __m256i is_ctrl = _mm256_cmpgt_epi8(v_low, v);
        const __m256i is_special = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_bs));
        const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(is_nonascii, is_ctrl), is_special)));
        if (mask != 0u) return i + static_cast<size_t>(__builtin_ctz(mask));
        i += 32;
    }
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(p[i]);
        if (c < 0x20 || c >= 0x80 || c == '"' || c == '\\') break;
        ++i;
    }
    return i;
}
#endif

static inline size_t scan_json_str(const char* p, size_t n, size_t i) {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2 && n - i >= 32) return scan_json_str_avx2(p, n, i);
#endif
    while (i < n && p[i] != '"' && p[i] != '\\') ++i;
    return i;
}

static inline size_t scan_escape_str(const char* p, size_t n, size_t i) {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2 && n - i >= 32) return scan_escape_str_avx2(p, n, i);
#endif
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(p[i]);
        if (c < 0x20 || c >= 0x80 || c == '"' || c == '\\') break;
        ++i;
    }
    return i;
}

struct Parser {
    std::string_view s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size()) {
            char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos;
            } else {
                break;
            }
        }
    }

    char peek() const { return pos < s.size() ? s[pos] : '\0'; }

    uint32_t parse_hex4() {
        if (pos + 4 > s.size()) throw std::runtime_error("JSON: truncated \\uXXXX escape");
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[pos++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= (c - '0');
            else if (c >= 'a' && c <= 'f') val |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= (c - 'A' + 10);
            else throw std::runtime_error("JSON: invalid hex digit in \\u escape");
        }
        return val;
    }

    std::string parse_string() {
        if (pos >= s.size() || s[pos] != '"') throw std::runtime_error("JSON: expected '\"'");
        ++pos;
        const char* const base = s.data();
        const size_t n = s.size();
        size_t i = scan_json_str(base, n, pos);
        if (i < n && base[i] == '"') {
            std::string out(base + pos, i - pos);
            pos = i + 1;
            return out;
        }
        std::string out;
        if (i > pos) out.append(base + pos, i - pos);
        pos = i;
        while (pos < n) {
            char c = base[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= n) throw std::runtime_error("JSON: unterminated escape");
                char e = base[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos + 2 <= n && base[pos] == '\\' && base[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t lo = parse_hex4();
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                }
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("JSON: invalid escape character");
                }
            } else {
                size_t span_start = pos - 1;
                pos = scan_json_str(base, n, pos);
                out.append(base + span_start, pos - span_start);
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }

    Json parse_number() {
        const char* const base = s.data();
        const size_t n = s.size();
        size_t start = pos;
        if (pos < n && base[pos] == '-') ++pos;
        bool is_float = false;
        while (pos < n && base[pos] >= '0' && base[pos] <= '9') ++pos;
        if (pos < n && base[pos] == '.') {
            is_float = true;
            ++pos;
            while (pos < n && base[pos] >= '0' && base[pos] <= '9') ++pos;
        }
        if (pos < n && (base[pos] == 'e' || base[pos] == 'E')) {
            is_float = true;
            ++pos;
            if (pos < n && (base[pos] == '+' || base[pos] == '-')) ++pos;
            while (pos < n && base[pos] >= '0' && base[pos] <= '9') ++pos;
        }
        const size_t len = pos - start;
        if (!is_float) {
            int64_t v = 0;
            auto res = std::from_chars(base + start, base + pos, v);
            if (res.ec == std::errc{} && res.ptr == base + pos) {
                return Json(v);
            }
        }
        char fbuf[64];
        if (len < sizeof(fbuf)) {
            std::memcpy(fbuf, base + start, len);
            fbuf[len] = '\0';
            char* endp = nullptr;
            double dv = std::strtod(fbuf, &endp);
            if (endp == fbuf + len) return Json(dv);
        } else {
            std::string tmp(base + start, len);
            char* endp = nullptr;
            double dv = std::strtod(tmp.c_str(), &endp);
            if (endp == tmp.c_str() + tmp.size()) return Json(dv);
        }
        throw std::runtime_error("JSON: invalid number '" + std::string(base + start, len) + "'");
    }

    Json parse_array() {
        ++pos;  // '['
        Json::Array arr;
        skip_ws();
        if (peek() == ']') {
            ++pos;
            return Json(std::move(arr));
        }
        while (true) {
            skip_ws();
            arr.push_back(parse_value());
            skip_ws();
            char c = peek();
            if (c == ']') {
                ++pos;
                return Json(std::move(arr));
            }
            if (c != ',') throw std::runtime_error("JSON: expected ',' or ']' in array");
            ++pos;
        }
    }

    Json parse_object() {
        ++pos;  // '{'
        Json::Object obj;
        skip_ws();
        if (peek() == '}') {
            ++pos;
            return Json(std::move(obj));
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("JSON: expected ':' after key");
            ++pos;
            skip_ws();
            obj.insert_or_assign(std::move(key), parse_value());
            skip_ws();
            char c = peek();
            if (c == '}') {
                ++pos;
                return Json(std::move(obj));
            }
            if (c != ',') throw std::runtime_error("JSON: expected ',' or '}' in object");
            ++pos;
        }
    }

    Json parse_value() {
        skip_ws();
        if (pos >= s.size()) throw std::runtime_error("JSON: unexpected end of input");
        char c = s[pos];
        if (c == '"') return Json(parse_string());
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == 't') {
            if (s.substr(pos, 4) == "true") { pos += 4; return Json(true); }
            throw std::runtime_error("JSON: invalid token");
        }
        if (c == 'f') {
            if (s.substr(pos, 5) == "false") { pos += 5; return Json(false); }
            throw std::runtime_error("JSON: invalid token");
        }
        if (c == 'n') {
            if (s.substr(pos, 4) == "null") { pos += 4; return Json(nullptr); }
            throw std::runtime_error("JSON: invalid token");
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("JSON: unexpected char '") + c + "'");
    }
};

void escape_string(std::string& out, const std::string& s) {
    out.push_back('"');
    const char* const p = s.data();
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const size_t span = i;
        i = scan_escape_str(p, n, i);
        if (i > span) out.append(p + span, i - span);
        if (i >= n) break;
        unsigned char c = static_cast<unsigned char>(p[i]);
        if (c < 0x80) {
            switch (c) {
                case '"': out.append("\\\"", 2); break;
                case '\\': out.append("\\\\", 2); break;
                case '\b': out.append("\\b", 2); break;
                case '\f': out.append("\\f", 2); break;
                case '\n': out.append("\\n", 2); break;
                case '\r': out.append("\\r", 2); break;
                case '\t': out.append("\\t", 2); break;
                default: {
                    static constexpr char kHex[] = "0123456789abcdef";
                    char buf[6] = {'\\', 'u', '0', '0', kHex[(c >> 4) & 0xF], kHex[c & 0xF]};
                    out.append(buf, 6);
                    break;
                }
            }
            ++i;
        } else {
            // Validate UTF-8 multibyte sequence; replace truncated/invalid bytes with U+FFFD
            size_t seq_len = 0;
            if ((c & 0xE0) == 0xC0 && c >= 0xC2) seq_len = 2;
            else if ((c & 0xF0) == 0xE0) seq_len = 3;
            else if ((c & 0xF8) == 0xF0 && c <= 0xF4) seq_len = 4;
            bool ok = (seq_len > 0 && i + seq_len <= n);
            if (ok) {
                for (size_t k = 1; k < seq_len; ++k) {
                    if ((static_cast<unsigned char>(p[i + k]) & 0xC0) != 0x80) { ok = false; break; }
                }
            }
            if (ok) {
                out.append(p + i, seq_len);
                i += seq_len;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            }
        }
    }
    out.push_back('"');
}

void dump_impl(std::string& out, const Json& v, int indent, int depth) {
    if (v.is_null()) {
        out.append("null", 4);
    } else if (v.is_bool()) {
        if (v.as_bool()) out.append("true", 4);
        else out.append("false", 5);
    } else if (v.is_int()) {
        char buf[32];
        auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v.as_int());
        if (ec == std::errc{}) out.append(buf, static_cast<size_t>(ptr - buf));
    } else if (v.is_float()) {
        double d = v.as_double();
        if (!std::isfinite(d)) {
            out.append("null", 4);
        } else {
            char buf[64];
            int len = std::snprintf(buf, sizeof(buf), "%.17g", d);
            if (len > 0) out.append(buf, static_cast<size_t>(len));
        }
    } else if (v.is_string()) {
        escape_string(out, v.as_string());
    } else if (v.is_array()) {
        const auto& arr = v.as_array();
        if (arr.empty()) {
            out += "[]";
            return;
        }
        out.push_back('[');
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.push_back(',');
            if (indent >= 0) {
                out.push_back('\n');
                out.append((depth + 1) * indent, ' ');
            }
            dump_impl(out, arr[i], indent, depth + 1);
        }
        if (indent >= 0) {
            out.push_back('\n');
            out.append(depth * indent, ' ');
        }
        out.push_back(']');
    } else if (v.is_object()) {
        const auto& obj = v.as_object();
        if (obj.empty()) {
            out += "{}";
            return;
        }
        out.push_back('{');
        size_t i = 0;
        for (const auto& [k, val] : obj) {
            if (i++ > 0) out.push_back(',');
            if (indent >= 0) {
                out.push_back('\n');
                out.append((depth + 1) * indent, ' ');
            }
            escape_string(out, k);
            out.push_back(':');
            if (indent >= 0) out.push_back(' ');
            dump_impl(out, val, indent, depth + 1);
        }
        if (indent >= 0) {
            out.push_back('\n');
            out.append(depth * indent, ' ');
        }
        out.push_back('}');
    }
}

}  // namespace

Json Json::parse(std::string_view text) {
    Parser p{text, 0};
    Json val = p.parse_value();
    p.skip_ws();
    if (p.pos != text.size()) {
        throw std::runtime_error("JSON: trailing characters after value");
    }
    return val;
}

Json Json::parse_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("JSON: failed to open file " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse(oss.str());
}

std::string Json::dump(int indent) const {
    std::string out;
    out.reserve(256);
    dump_impl(out, *this, indent, 0);
    return out;
}

}  // namespace laminar
