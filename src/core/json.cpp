// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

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
        std::string out;
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= s.size()) throw std::runtime_error("JSON: unterminated escape");
                char e = s[pos++];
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
                            if (pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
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
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }

    Json parse_number() {
        size_t start = pos;
        if (pos < s.size() && s[pos] == '-') ++pos;
        bool is_float = false;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        if (pos < s.size() && s[pos] == '.') {
            is_float = true;
            ++pos;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            is_float = true;
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        std::string_view num = s.substr(start, pos - start);
        if (!is_float) {
            int64_t v = 0;
            auto res = std::from_chars(num.data(), num.data() + num.size(), v);
            if (res.ec == std::errc{} && res.ptr == num.data() + num.size()) {
                return Json(v);
            }
        }
        std::string tmp(num);
        char* endp = nullptr;
        double dv = std::strtod(tmp.c_str(), &endp);
        if (endp != tmp.c_str() + tmp.size()) {
            throw std::runtime_error("JSON: invalid number '" + tmp + "'");
        }
        return Json(dv);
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
    const size_t n = s.size();
    for (size_t i = 0; i < n; ) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
            ++i;
        } else {
            // Validate UTF-8 multibyte sequence; replace truncated/invalid bytes (e.g. mid-char max_tokens cut) with U+FFFD
            size_t seq_len = 0;
            if ((c & 0xE0) == 0xC0 && c >= 0xC2) seq_len = 2;
            else if ((c & 0xF0) == 0xE0) seq_len = 3;
            else if ((c & 0xF8) == 0xF0 && c <= 0xF4) seq_len = 4;
            bool ok = (seq_len > 0 && i + seq_len <= n);
            if (ok) {
                for (size_t k = 1; k < seq_len; ++k) {
                    if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) { ok = false; break; }
                }
            }
            if (ok) {
                out.append(s, i, seq_len);
                i += seq_len;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
        }
    }
    out.push_back('"');
}

void dump_impl(std::string& out, const Json& v, int indent, int depth) {
    if (v.is_null()) {
        out += "null";
    } else if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_int()) {
        out += std::to_string(v.as_int());
    } else if (v.is_float()) {
        double d = v.as_double();
        if (!std::isfinite(d)) {
            out += "null";
        } else {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", d);
            out += buf;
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
