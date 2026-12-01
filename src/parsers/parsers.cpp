// SPDX-License-Identifier: Apache-2.0
#include "laminar/parsers/parsers.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

namespace laminar {

namespace {

size_t partial_suffix_len(std::string_view buf, std::string_view marker) {
    if (marker.size() <= 1 || buf.empty()) return 0;
    size_t max_len = std::min(buf.size(), marker.size() - 1);
    for (size_t n = max_len; n > 0; --n) {
        if (buf.substr(buf.size() - n) == marker.substr(0, n)) return n;
    }
    return 0;
}

std::string trim_copy(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(b, e - b));
}

std::string lower_copy(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string new_call_id() {
    static std::atomic<uint64_t> counter{1};
    uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
    char buf[40];
    std::snprintf(buf, sizeof(buf), "call_lam_%016llx", static_cast<unsigned long long>(id));
    return std::string(buf);
}

std::string infer_param_type(const std::string& func_name, const std::string& param_name, const Json& tools) {
    if (!tools.is_array()) return "auto";
    for (const auto& t : tools.as_array()) {
        const Json& fn = t.contains("function") ? t.at("function") : t;
        if (fn.at("name").as_string() != func_name) continue;
        const Json& props = fn.at("parameters").at("properties");
        if (!props.contains(param_name)) return "string";
        const Json& ps = props.at(param_name);
        if (ps.at("type").is_string()) return lower_copy(ps.at("type").as_string());
        if (ps.at("type").is_array()) {
            for (const auto& e : ps.at("type").as_array()) {
                if (e.is_string() && e.as_string() != "null") return lower_copy(e.as_string());
            }
        }
        return "string";
    }
    return "auto";
}

Json convert_param_value(
    const std::string& raw, const std::string& param_name, const std::string& func_name, const Json& tools) {
    std::string stripped = trim_copy(raw);
    std::string ptype = infer_param_type(func_name, param_name, tools);
    std::string low = lower_copy(stripped);

    if (low == "null" && ptype != "string") return Json(nullptr);
    if (ptype == "string") return Json(raw);

    if (ptype == "integer" || ptype == "int") {
        char* endp = nullptr;
        long long iv = std::strtoll(stripped.c_str(), &endp, 10);
        if (endp == stripped.c_str() + stripped.size() && !stripped.empty()) return Json(static_cast<int64_t>(iv));
        double dv = std::strtod(stripped.c_str(), &endp);
        if (endp == stripped.c_str() + stripped.size() && std::isfinite(dv) && std::floor(dv) == dv) {
            return Json(static_cast<int64_t>(dv));
        }
        return Json(raw);
    }
    if (ptype == "number" || ptype == "float") {
        char* endp = nullptr;
        double dv = std::strtod(stripped.c_str(), &endp);
        if (endp == stripped.c_str() + stripped.size() && std::isfinite(dv) && !stripped.empty()) {
            if (std::floor(dv) == dv && std::abs(dv) < 9e15) return Json(static_cast<int64_t>(dv));
            return Json(dv);
        }
        return Json(raw);
    }
    if (ptype == "boolean" || ptype == "bool") {
        if (low == "true") return Json(true);
        if (low == "false") return Json(false);
        return Json(raw);
    }
    if (ptype == "object" || ptype == "array") {
        try {
            return Json::parse(stripped);
        } catch (...) {
            return Json(raw);
        }
    }

    // Auto inference when no schema is supplied
    if (low == "true") return Json(true);
    if (low == "false") return Json(false);
    if (low == "null") return Json(nullptr);
    if (!stripped.empty() && (stripped[0] == '{' || stripped[0] == '[' || stripped[0] == '"' ||
                              stripped[0] == '-' || (stripped[0] >= '0' && stripped[0] <= '9'))) {
        try {
            return Json::parse(stripped);
        } catch (...) {
        }
    }
    return Json(raw);
}

std::unordered_set<std::string> known_tool_names(const Json& tools) {
    std::unordered_set<std::string> out;
    if (!tools.is_array()) return out;
    for (const auto& t : tools.as_array()) {
        const Json& fn = t.contains("function") ? t.at("function") : t;
        if (fn.at("name").is_string() && !fn.at("name").as_string().empty()) {
            out.insert(fn.at("name").as_string());
        }
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// ThinkTagReasoningParser
// ---------------------------------------------------------------------------
ThinkTagReasoningParser::ThinkTagReasoningParser(
    std::string open_tag, std::string close_tag, bool in_reasoning_at_start, bool strip_leading_newlines_after_close)
    : open_tag_(std::move(open_tag)),
      close_tag_(std::move(close_tag)),
      initial_in_reasoning_(in_reasoning_at_start),
      strip_after_close_(strip_leading_newlines_after_close) {
    reset();
}

void ThinkTagReasoningParser::reset() {
    in_reasoning_ = initial_in_reasoning_;
    seen_any_close_ = false;
    after_close_strip_pending_ = false;
    buf_.clear();
}

ReasoningParseResult ThinkTagReasoningParser::parse_delta(std::string_view delta) {
    if (delta.empty()) return {};
    buf_.append(delta);
    ReasoningParseResult out;

    while (!buf_.empty()) {
        if (in_reasoning_) {
            size_t idx = buf_.find(close_tag_);
            if (idx != std::string::npos) {
                if (idx > 0) out.reasoning_text.append(buf_, 0, idx);
                buf_.erase(0, idx + close_tag_.size());
                in_reasoning_ = false;
                seen_any_close_ = true;
                if (strip_after_close_) after_close_strip_pending_ = true;
                continue;
            }
            size_t hold = partial_suffix_len(buf_, close_tag_);
            size_t emit = buf_.size() - hold;
            if (emit > 0) {
                out.reasoning_text.append(buf_, 0, emit);
                buf_.erase(0, emit);
            }
            break;
        } else {
            if (after_close_strip_pending_) {
                size_t p = 0;
                while (p < buf_.size() && buf_[p] == '\n') ++p;
                buf_.erase(0, p);
                if (buf_.empty()) break;
                after_close_strip_pending_ = false;
            }
            size_t idx = buf_.find(open_tag_);
            if (idx != std::string::npos) {
                if (idx > 0) out.normal_text.append(buf_, 0, idx);
                buf_.erase(0, idx + open_tag_.size());
                in_reasoning_ = true;
                continue;
            }
            if (!seen_any_close_) {
                size_t cidx = buf_.find(close_tag_);
                if (cidx != std::string::npos) {
                    if (cidx > 0) out.reasoning_text.append(buf_, 0, cidx);
                    buf_.erase(0, cidx + close_tag_.size());
                    seen_any_close_ = true;
                    if (strip_after_close_) after_close_strip_pending_ = true;
                    continue;
                }
            }
            size_t hold = partial_suffix_len(buf_, open_tag_);
            if (!seen_any_close_) {
                hold = std::max(hold, partial_suffix_len(buf_, close_tag_));
            }
            size_t emit = buf_.size() - hold;
            if (emit > 0) {
                out.normal_text.append(buf_, 0, emit);
                buf_.erase(0, emit);
            }
            break;
        }
    }
    return out;
}

ReasoningParseResult ThinkTagReasoningParser::flush() {
    ReasoningParseResult out;
    if (buf_.empty()) return out;
    if (in_reasoning_) out.reasoning_text = std::move(buf_);
    else out.normal_text = std::move(buf_);
    buf_.clear();
    return out;
}

// ---------------------------------------------------------------------------
// XmlToolCallParser (XML <function=..><parameter=..> + JSON fallback)
// ---------------------------------------------------------------------------
XmlToolCallParser::XmlToolCallParser(bool allow_unknown_tools)
    : allow_unknown_tools_(allow_unknown_tools) {
    reset();
}

void XmlToolCallParser::reset() {
    buf_.clear();
    next_tool_index_ = 0;
}

static std::vector<std::pair<std::string, Json>> parse_json_tool_block(std::string_view body) {
    std::vector<std::pair<std::string, Json>> calls;
    std::string trimmed = trim_copy(body);
    if (trimmed.empty() || (trimmed[0] != '{' && trimmed[0] != '[')) return calls;
    try {
        Json j = Json::parse(trimmed);
        auto handle_one = [&](const Json& item) {
            if (!item.is_object() || !item.contains("name")) return;
            std::string fname = item.at("name").as_string();
            Json args = item.contains("arguments") ? item.at("arguments") : item.at("parameters");
            if (args.is_string()) {
                try { args = Json::parse(args.as_string()); } catch (...) { args = Json::object(); }
            }
            if (!args.is_object()) args = Json::object();
            calls.emplace_back(std::move(fname), std::move(args));
        };
        if (j.is_array()) {
            for (const auto& it : j.as_array()) handle_one(it);
        } else {
            handle_one(j);
        }
    } catch (...) {
    }
    return calls;
}

static std::vector<std::pair<std::string, Json>> parse_xml_tool_block(std::string_view body, const Json& tools) {
    std::vector<std::pair<std::string, Json>> calls;

    // 1. Native MiMo XML: <function=NAME><parameter=K>V</parameter></function>
    constexpr std::string_view kFuncOpen = "<function=";
    constexpr std::string_view kFuncClose = "</function>";
    constexpr std::string_view kParamOpen = "<parameter=";
    constexpr std::string_view kParamClose = "</parameter>";

    size_t pos = 0;
    while (true) {
        size_t fstart = body.find(kFuncOpen, pos);
        if (fstart == std::string_view::npos) break;
        size_t name_start = fstart + kFuncOpen.size();
        size_t gt = body.find('>', name_start);
        if (gt == std::string_view::npos) break;
        size_t fend = body.find(kFuncClose, gt + 1);
        if (fend == std::string_view::npos) break;

        std::string fname = trim_copy(body.substr(name_start, gt - name_start));
        std::string_view fbody = body.substr(gt + 1, fend - (gt + 1));

        Json args = Json::object();
        bool found_param = false;
        size_t ppos = 0;
        while (true) {
            size_t ps = fbody.find(kParamOpen, ppos);
            if (ps == std::string_view::npos) break;
            size_t pn_start = ps + kParamOpen.size();
            size_t pgt = fbody.find('>', pn_start);
            if (pgt == std::string_view::npos) break;
            size_t pend = fbody.find(kParamClose, pgt + 1);
            if (pend == std::string_view::npos) break;
            found_param = true;
            std::string pname = trim_copy(fbody.substr(pn_start, pgt - pn_start));
            std::string pval(fbody.substr(pgt + 1, pend - (pgt + 1)));
            args[pname] = convert_param_value(pval, pname, fname, tools);
            ppos = pend + kParamClose.size();
        }
        if (!found_param) {
            std::string fb = trim_copy(fbody);
            if (!fb.empty() && fb[0] == '{') {
                try {
                    Json parsed = Json::parse(fb);
                    if (parsed.is_object()) args = std::move(parsed);
                } catch (...) {
                }
            }
        }
        calls.emplace_back(std::move(fname), std::move(args));
        pos = fend + kFuncClose.size();
    }

    if (!calls.empty()) return calls;

    // 2. Fallback: raw JSON inside <tool_call>...</tool_call>
    return parse_json_tool_block(body);
}

ToolParseResult XmlToolCallParser::parse_complete(std::string_view text, const Json& tools) {
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    ToolParseResult out;
    if (text.find(kOpen) == std::string_view::npos) {
        out.normal_text = std::string(text);
        return out;
    }

    auto known = known_tool_names(tools);
    size_t cursor = 0;
    while (cursor < text.size()) {
        size_t s = text.find(kOpen, cursor);
        if (s == std::string_view::npos) {
            out.normal_text.append(text.substr(cursor));
            break;
        }
        size_t e = text.find(kClose, s + kOpen.size());
        if (e == std::string_view::npos) {
            out.normal_text.append(text.substr(cursor));
            break;
        }
        if (s > cursor) out.normal_text.append(text.substr(cursor, s - cursor));

        auto parsed = parse_xml_tool_block(text.substr(s + kOpen.size(), e - (s + kOpen.size())), tools);
        bool emitted = false;
        for (const auto& [fname, args] : parsed) {
            if (!known.empty() && known.find(fname) == known.end() && !allow_unknown_tools_) {
                continue;
            }
            ParsedToolCall tc;
            tc.id = new_call_id();
            tc.name = fname;
            tc.arguments = args.dump();
            out.tool_calls.push_back(std::move(tc));
            emitted = true;
        }
        if (!emitted) {
            out.normal_text.append(text.substr(s, e + kClose.size() - s));
        }
        cursor = e + kClose.size();
    }
    return out;
}

ToolParseResult XmlToolCallParser::parse_delta(std::string_view delta, const Json& tools) {
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    ToolParseResult out;
    if (delta.empty()) return out;
    buf_.append(delta);

    while (!buf_.empty()) {
        size_t s = buf_.find(kOpen);
        if (s == std::string::npos) {
            size_t hold = partial_suffix_len(buf_, kOpen);
            size_t emit = buf_.size() - hold;
            if (emit > 0) {
                out.normal_text.append(buf_, 0, emit);
                buf_.erase(0, emit);
            }
            break;
        }
        if (s > 0) {
            out.normal_text.append(buf_, 0, s);
            buf_.erase(0, s);
        }
        size_t e = buf_.find(kClose, kOpen.size());
        if (e == std::string::npos) break;

        size_t block_end = e + kClose.size();
        std::string block = buf_.substr(0, block_end);
        buf_.erase(0, block_end);

        auto res = parse_complete(block, tools);
        if (!res.normal_text.empty()) out.normal_text += res.normal_text;
        for (auto& tc : res.tool_calls) {
            ToolCallDelta td;
            td.index = next_tool_index_++;
            td.id = tc.id;
            td.name = tc.name;
            td.arguments = tc.arguments;
            out.tool_deltas.push_back(std::move(td));
            out.tool_calls.push_back(std::move(tc));
        }
    }
    return out;
}

ToolParseResult XmlToolCallParser::flush(const Json& /*tools*/) {
    ToolParseResult out;
    if (!buf_.empty()) {
        out.normal_text = std::move(buf_);
        buf_.clear();
    }
    return out;
}

// ---------------------------------------------------------------------------
// HermesJsonToolCallParser
// ---------------------------------------------------------------------------
HermesJsonToolCallParser::HermesJsonToolCallParser(
    std::string open_tag, std::string close_tag, bool allow_unknown_tools)
    : open_tag_(std::move(open_tag)),
      close_tag_(std::move(close_tag)),
      allow_unknown_tools_(allow_unknown_tools) {
    reset();
}

void HermesJsonToolCallParser::reset() {
    buf_.clear();
    next_tool_index_ = 0;
}

ToolParseResult HermesJsonToolCallParser::parse_complete(std::string_view text, const Json& tools) {
    ToolParseResult out;
    if (text.find(open_tag_) == std::string_view::npos) {
        out.normal_text = std::string(text);
        return out;
    }
    auto known = known_tool_names(tools);
    size_t cursor = 0;
    while (cursor < text.size()) {
        size_t s = text.find(open_tag_, cursor);
        if (s == std::string_view::npos) {
            out.normal_text.append(text.substr(cursor));
            break;
        }
        size_t e = text.find(close_tag_, s + open_tag_.size());
        if (e == std::string_view::npos) {
            out.normal_text.append(text.substr(cursor));
            break;
        }
        if (s > cursor) out.normal_text.append(text.substr(cursor, s - cursor));
        auto parsed = parse_json_tool_block(text.substr(s + open_tag_.size(), e - (s + open_tag_.size())));
        bool emitted = false;
        for (const auto& [fname, args] : parsed) {
            if (!known.empty() && known.find(fname) == known.end() && !allow_unknown_tools_) continue;
            ParsedToolCall tc;
            tc.id = new_call_id();
            tc.name = fname;
            tc.arguments = args.dump();
            out.tool_calls.push_back(std::move(tc));
            emitted = true;
        }
        if (!emitted) out.normal_text.append(text.substr(s, e + close_tag_.size() - s));
        cursor = e + close_tag_.size();
    }
    return out;
}

ToolParseResult HermesJsonToolCallParser::parse_delta(std::string_view delta, const Json& tools) {
    ToolParseResult out;
    if (delta.empty()) return out;
    buf_.append(delta);
    while (!buf_.empty()) {
        size_t s = buf_.find(open_tag_);
        if (s == std::string::npos) {
            size_t hold = partial_suffix_len(buf_, open_tag_);
            size_t emit = buf_.size() - hold;
            if (emit > 0) {
                out.normal_text.append(buf_, 0, emit);
                buf_.erase(0, emit);
            }
            break;
        }
        if (s > 0) {
            out.normal_text.append(buf_, 0, s);
            buf_.erase(0, s);
        }
        size_t e = buf_.find(close_tag_, open_tag_.size());
        if (e == std::string::npos) break;
        std::string block = buf_.substr(0, e + close_tag_.size());
        buf_.erase(0, e + close_tag_.size());
        auto res = parse_complete(block, tools);
        out.normal_text += res.normal_text;
        for (auto& tc : res.tool_calls) {
            ToolCallDelta td;
            td.index = next_tool_index_++;
            td.id = tc.id;
            td.name = tc.name;
            td.arguments = tc.arguments;
            out.tool_deltas.push_back(std::move(td));
            out.tool_calls.push_back(std::move(tc));
        }
    }
    return out;
}

ToolParseResult HermesJsonToolCallParser::flush(const Json& /*tools*/) {
    ToolParseResult out;
    if (!buf_.empty()) {
        out.normal_text = std::move(buf_);
        buf_.clear();
    }
    return out;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// DeepSeekV41DsmlToolCallParser
// ---------------------------------------------------------------------------
namespace {
constexpr std::string_view kDsmlCallsOpen = "<\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>";
constexpr std::string_view kDsmlCallsClose = "</\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>";
constexpr std::string_view kDsmlInvokeOpen = "<\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke";
constexpr std::string_view kDsmlInvokeClose = "</\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke>";
constexpr std::string_view kDsmlParamOpen = "<\xef\xbd\x9c" "DSML\xef\xbd\x9c parameter";
constexpr std::string_view kDsmlParamClose = "</\xef\xbd\x9c" "DSML\xef\xbd\x9c parameter>";

std::string extract_xml_attr(std::string_view tag_attrs, std::string_view attr_name) {
    std::string needle = std::string(attr_name) + "=\"";
    size_t p = tag_attrs.find(needle);
    if (p == std::string_view::npos) return "";
    size_t vs = p + needle.size();
    size_t ve = tag_attrs.find('"', vs);
    if (ve == std::string_view::npos) return "";
    return std::string(tag_attrs.substr(vs, ve - vs));
}

std::vector<std::pair<std::string, Json>> parse_dsml_section(std::string_view section) {
    std::vector<std::pair<std::string, Json>> calls;
    size_t pos = 0;
    while (pos < section.size()) {
        size_t is = section.find(kDsmlInvokeOpen, pos);
        if (is == std::string_view::npos) break;
        size_t attr_start = is + kDsmlInvokeOpen.size();
        size_t gt = section.find('>', attr_start);
        if (gt == std::string_view::npos) break;

        bool self_closing = (gt > attr_start && section[gt - 1] == '/');
        std::string_view attrs = section.substr(attr_start, (self_closing ? gt - 1 : gt) - attr_start);
        std::string fname = trim_copy(extract_xml_attr(attrs, "name"));
        if (fname.empty()) {
            pos = gt + 1;
            continue;
        }
        if (self_closing) {
            calls.emplace_back(std::move(fname), Json::object());
            pos = gt + 1;
            continue;
        }
        size_t ie = section.find(kDsmlInvokeClose, gt + 1);
        if (ie == std::string_view::npos) break;
        std::string_view body = section.substr(gt + 1, ie - (gt + 1));

        Json args = Json::object();
        std::string body_trim = trim_copy(body);
        if (!body_trim.empty() && body_trim[0] == '{') {
            try {
                Json parsed = Json::parse(body_trim);
                if (parsed.is_object()) args = std::move(parsed);
            } catch (...) {
            }
        } else {
            size_t ppos = 0;
            while (ppos < body.size()) {
                size_t ps = body.find(kDsmlParamOpen, ppos);
                if (ps == std::string_view::npos) break;
                size_t pa_start = ps + kDsmlParamOpen.size();
                size_t pgt = body.find('>', pa_start);
                if (pgt == std::string_view::npos) break;
                size_t pe = body.find(kDsmlParamClose, pgt + 1);
                if (pe == std::string_view::npos) break;
                std::string_view pattrs = body.substr(pa_start, pgt - pa_start);
                std::string pname = extract_xml_attr(pattrs, "name");
                std::string pstr = extract_xml_attr(pattrs, "string");
                std::string pval(body.substr(pgt + 1, pe - (pgt + 1)));
                if (!pname.empty()) {
                    if (pstr == "true") {
                        args[pname] = Json(pval);
                    } else {
                        std::string vtrim = trim_copy(pval);
                        try {
                            args[pname] = Json::parse(vtrim);
                        } catch (...) {
                            args[pname] = Json(vtrim);
                        }
                    }
                }
                ppos = pe + kDsmlParamClose.size();
            }
        }
        calls.emplace_back(std::move(fname), std::move(args));
        pos = ie + kDsmlInvokeClose.size();
    }
    return calls;
}
}  // namespace

DeepSeekV41DsmlToolCallParser::DeepSeekV41DsmlToolCallParser(bool allow_unknown_tools)
    : allow_unknown_tools_(allow_unknown_tools) {
    reset();
}

void DeepSeekV41DsmlToolCallParser::reset() {
    buf_.clear();
    next_tool_index_ = 0;
}

ToolParseResult DeepSeekV41DsmlToolCallParser::parse_complete(std::string_view text, const Json& tools) {
    ToolParseResult out;
    const bool has_block = (text.find(kDsmlCallsOpen) != std::string_view::npos);
    const bool has_invoke = (text.find(kDsmlInvokeOpen) != std::string_view::npos);
    if (!has_block && !has_invoke) {
        out.normal_text = std::string(text);
        return out;
    }
    auto known = known_tool_names(tools);
    auto emit_calls = [&](const std::vector<std::pair<std::string, Json>>& parsed) -> bool {
        bool emitted = false;
        for (const auto& [fname, args] : parsed) {
            if (!known.empty() && !known.count(fname) && !allow_unknown_tools_) continue;
            ParsedToolCall tc;
            tc.id = new_call_id();
            tc.name = fname;
            tc.arguments = args.dump();
            out.tool_calls.push_back(std::move(tc));
            emitted = true;
        }
        return emitted;
    };
    if (!has_block) {
        size_t s = text.find(kDsmlInvokeOpen);
        std::string_view before = text.substr(0, s);
        if (before.size() >= 2 && before.substr(before.size() - 2) == "\n\n") {
            before.remove_suffix(2);
        }
        out.normal_text.append(before);
        if (!emit_calls(parse_dsml_section(text.substr(s)))) {
            out.normal_text.append(text.substr(s));
        }
        return out;
    }
    size_t cursor = 0;
    while (cursor < text.size()) {
        size_t s = text.find(kDsmlCallsOpen, cursor);
        if (s == std::string_view::npos) {
            out.normal_text.append(text.substr(cursor));
            break;
        }
        size_t e = text.find(kDsmlCallsClose, s + kDsmlCallsOpen.size());
        if (e == std::string_view::npos) {
            out.normal_text.append(text.substr(cursor));
            break;
        }
        std::string_view before = text.substr(cursor, s - cursor);
        if (before.size() >= 2 && before.substr(before.size() - 2) == "\n\n") {
            before.remove_suffix(2);
        }
        out.normal_text.append(before);
        auto parsed = parse_dsml_section(text.substr(s + kDsmlCallsOpen.size(), e - (s + kDsmlCallsOpen.size())));
        if (!emit_calls(parsed)) {
            out.normal_text.append(text.substr(s, e + kDsmlCallsClose.size() - s));
        }
        cursor = e + kDsmlCallsClose.size();
    }
    return out;
}

ToolParseResult DeepSeekV41DsmlToolCallParser::parse_delta(std::string_view delta, const Json& tools) {
    ToolParseResult out;
    if (delta.empty()) return out;
    buf_.append(delta);

    while (!buf_.empty()) {
        size_t s = buf_.find(kDsmlCallsOpen);
        if (s == std::string::npos) {
            // Hold back potential `\n\n<｜DSML｜ calls>` split across arbitrary streaming chunks!
            static const std::string kFullPrefix = std::string("\n\n") + std::string(kDsmlCallsOpen);
            size_t hold = std::max(partial_suffix_len(buf_, kDsmlCallsOpen),
                                   partial_suffix_len(buf_, kFullPrefix));
            size_t emit = buf_.size() - hold;
            if (emit > 0) {
                out.normal_text.append(buf_, 0, emit);
                buf_.erase(0, emit);
            }
            break;
        }
        if (s > 0) {
            size_t text_end = (s >= 2 && buf_[s - 2] == '\n' && buf_[s - 1] == '\n') ? (s - 2) : s;
            if (text_end > 0) out.normal_text.append(buf_, 0, text_end);
            buf_.erase(0, s);
        }
        size_t e = buf_.find(kDsmlCallsClose, kDsmlCallsOpen.size());
        if (e == std::string::npos) break;

        size_t block_end = e + kDsmlCallsClose.size();
        std::string block = buf_.substr(0, block_end);
        buf_.erase(0, block_end);
        auto res = parse_complete(block, tools);
        if (!res.normal_text.empty()) out.normal_text += res.normal_text;
        for (auto& tc : res.tool_calls) {
            ToolCallDelta td;
            td.index = next_tool_index_++;
            td.id = tc.id;
            td.name = tc.name;
            td.arguments = tc.arguments;
            out.tool_deltas.push_back(std::move(td));
            out.tool_calls.push_back(std::move(tc));
        }
    }
    return out;
}

ToolParseResult DeepSeekV41DsmlToolCallParser::flush(const Json& tools) {
    ToolParseResult out;
    if (!buf_.empty()) {
        auto res = parse_complete(buf_, tools);
        out.normal_text = std::move(res.normal_text);
        for (auto& tc : res.tool_calls) {
            ToolCallDelta td;
            td.index = next_tool_index_++;
            td.id = tc.id;
            td.name = tc.name;
            td.arguments = tc.arguments;
            out.tool_deltas.push_back(std::move(td));
            out.tool_calls.push_back(std::move(tc));
        }
        buf_.clear();
    }
    return out;
}

// ---------------------------------------------------------------------------
// ReasoningParserRegistry & ToolCallParserRegistry
// ---------------------------------------------------------------------------
ReasoningParserRegistry& ReasoningParserRegistry::instance() {
    static ReasoningParserRegistry reg;
    return reg;
}

void ReasoningParserRegistry::register_parser(std::string name, Factory factory) {
    for (auto& e : entries_) {
        if (e.name == name) {
            e.factory = std::move(factory);
            return;
        }
    }
    entries_.push_back({std::move(name), std::move(factory)});
}

bool ReasoningParserRegistry::has(std::string_view name) const {
    if (name.empty() || name == "none") return true;
    for (const auto& e : entries_) {
        if (e.name == name) return true;
    }
    return false;
}

std::vector<std::string> ReasoningParserRegistry::list() const {
    std::vector<std::string> out;
    out.reserve(entries_.size() + 1);
    for (const auto& e : entries_) out.push_back(e.name);
    out.push_back("none");
    return out;
}

std::unique_ptr<ReasoningParser> ReasoningParserRegistry::create(std::string_view name, bool enable_thinking) const {
    if (name.empty() || name == "none") return nullptr;
    for (const auto& e : entries_) {
        if (e.name == name) return e.factory(enable_thinking);
    }
    throw std::invalid_argument("Unknown reasoning parser: '" + std::string(name) + "'");
}

ToolCallParserRegistry& ToolCallParserRegistry::instance() {
    static ToolCallParserRegistry reg;
    return reg;
}

void ToolCallParserRegistry::register_parser(std::string name, Factory factory) {
    for (auto& e : entries_) {
        if (e.name == name) {
            e.factory = std::move(factory);
            return;
        }
    }
    entries_.push_back({std::move(name), std::move(factory)});
}

bool ToolCallParserRegistry::has(std::string_view name) const {
    if (name.empty() || name == "none") return true;
    for (const auto& e : entries_) {
        if (e.name == name) return true;
    }
    return false;
}

std::vector<std::string> ToolCallParserRegistry::list() const {
    std::vector<std::string> out;
    out.reserve(entries_.size() + 1);
    for (const auto& e : entries_) out.push_back(e.name);
    out.push_back("none");
    return out;
}

std::unique_ptr<ToolCallParser> ToolCallParserRegistry::create(std::string_view name) const {
    if (name.empty() || name == "none") return nullptr;
    for (const auto& e : entries_) {
        if (e.name == name) return e.factory();
    }
    throw std::invalid_argument("Unknown tool-call parser: '" + std::string(name) + "'");
}

void register_builtin_parsers() {
    static const bool registered = []() {
        auto& r = ReasoningParserRegistry::instance();
        r.register_parser("think_tag", [](bool /*enable_thinking*/) {
            return std::make_unique<ThinkTagReasoningParser>("<think>", "</think>", false, true);
        });
        r.register_parser("deepseek_r1", [](bool enable_thinking) {
            return std::make_unique<ThinkTagReasoningParser>("<think>", "</think>", enable_thinking, true);
        });
        r.register_parser("deepseek_v41", [](bool enable_thinking) {
            return std::make_unique<ThinkTagReasoningParser>("<think>", "</think>", enable_thinking, true);
        });
        r.register_parser("qwen3", [](bool /*enable_thinking*/) {
            return std::make_unique<ThinkTagReasoningParser>("<think>", "</think>", false, true);
        });

        auto& t = ToolCallParserRegistry::instance();
        t.register_parser("mimo_xml", []() {
            return std::make_unique<XmlToolCallParser>(true);
        });
        t.register_parser("hermes", []() {
            return std::make_unique<HermesJsonToolCallParser>("<tool_call>", "</tool_call>", true);
        });
        t.register_parser("deepseek_v41_dsml", []() {
            return std::make_unique<DeepSeekV41DsmlToolCallParser>(true);
        });
        return true;
    }();
    (void)registered;
}
// ---------------------------------------------------------------------------
// ChatResponseParser
// ---------------------------------------------------------------------------
ChatResponseParser::ChatResponseParser(
    std::unique_ptr<ReasoningParser> reasoning,
    std::unique_ptr<ToolCallParser> tool,
    bool parse_reasoning,
    bool parse_tools)
    : reasoning_(std::move(reasoning)),
      tool_(std::move(tool)),
      parse_reasoning_(parse_reasoning && reasoning_ != nullptr),
      parse_tools_(parse_tools && tool_ != nullptr) {}

void ChatResponseParser::reset() {
    if (reasoning_) reasoning_->reset();
    if (tool_) tool_->reset();
}

CombinedParseDelta ChatResponseParser::feed(std::string_view delta, const Json& tools) {
    CombinedParseDelta out;
    std::string normal;
    if (parse_reasoning_ && reasoning_) {
        auto r = reasoning_->parse_delta(delta);
        out.reasoning_content = std::move(r.reasoning_text);
        normal = std::move(r.normal_text);
    } else {
        normal = std::string(delta);
    }
    if (parse_tools_ && tool_ && !normal.empty()) {
        auto t = tool_->parse_delta(normal, tools);
        out.content = std::move(t.normal_text);
        out.tool_calls = std::move(t.tool_calls);
        out.tool_deltas = std::move(t.tool_deltas);
    } else {
        out.content = std::move(normal);
    }
    return out;
}

CombinedParseDelta ChatResponseParser::flush(const Json& tools) {
    CombinedParseDelta out;
    std::string normal;
    if (parse_reasoning_ && reasoning_) {
        auto r = reasoning_->flush();
        out.reasoning_content = std::move(r.reasoning_text);
        normal = std::move(r.normal_text);
    }
    if (parse_tools_ && tool_) {
        if (!normal.empty()) {
            auto t1 = tool_->parse_delta(normal, tools);
            out.content += t1.normal_text;
            for (auto& c : t1.tool_calls) out.tool_calls.push_back(std::move(c));
            for (auto& d : t1.tool_deltas) out.tool_deltas.push_back(std::move(d));
        }
        auto t2 = tool_->flush(tools);
        out.content += t2.normal_text;
        for (auto& c : t2.tool_calls) out.tool_calls.push_back(std::move(c));
        for (auto& d : t2.tool_deltas) out.tool_deltas.push_back(std::move(d));
    } else {
        out.content = std::move(normal);
    }
    return out;
}

CombinedParseDelta ChatResponseParser::parse_complete(std::string_view text, const Json& tools) {
    reset();
    auto a = feed(text, tools);
    auto b = flush(tools);
    a.reasoning_content += b.reasoning_content;
    a.content += b.content;
    for (auto& c : b.tool_calls) a.tool_calls.push_back(std::move(c));
    for (auto& d : b.tool_deltas) a.tool_deltas.push_back(std::move(d));
    return a;
}

}  // namespace laminar
