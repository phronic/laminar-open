// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/deepseek_v41/dsv41_frontend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>

namespace laminar::dsv41 {

namespace {

constexpr const char* kBosTok = "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
constexpr const char* kEosTok = "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
constexpr const char* kSysTok = "<\xef\xbd\x9c" "System\xef\xbd\x9c>";
constexpr const char* kUsrTok = "<\xef\xbd\x9c" "User\xef\xbd\x9c>";
constexpr const char* kAstTok = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>";
constexpr const char* kImgTok = "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>";
constexpr const char* kRemTok = "<\xef\xbd\x9c" "latest_reminder\xef\xbd\x9c>";
constexpr const char* kDsml   = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";

// ============================================================================
// Exact NumPy SeedSequence + PCG64 (XSL-RR-128/64) + Lemire bounded integers
// ============================================================================
struct NumpySeedSequence {
    static constexpr uint32_t INIT_A = 0x43b0d7e5u;
    static constexpr uint32_t MULT_A = 0x931e8875u;
    static constexpr uint32_t INIT_B = 0x8b51f9ddu;
    static constexpr uint32_t MULT_B = 0x58f38dedu;
    static constexpr uint32_t MIX_MULT_L = 0xca01f9ddu;
    static constexpr uint32_t MIX_MULT_R = 0x4973f715u;
    static constexpr uint32_t XSHIFT = 16u;

    uint32_t pool[4] = {};

    explicit NumpySeedSequence(uint64_t seed) {
        std::vector<uint32_t> ent;
        if (seed == 0) {
            ent.push_back(0u);
        } else {
            uint64_t s = seed;
            while (s > 0) {
                ent.push_back(static_cast<uint32_t>(s & 0xFFFFFFFFu));
                s >>= 32;
            }
        }
        uint32_t hash_const = INIT_A;
        auto hashmix = [&](uint32_t v) -> uint32_t {
            v ^= hash_const;
            hash_const *= MULT_A;
            v *= hash_const;
            v ^= (v >> XSHIFT);
            return v;
        };
        auto mix = [](uint32_t x, uint32_t y) -> uint32_t {
            uint32_t res = MIX_MULT_L * x - MIX_MULT_R * y;
            res ^= (res >> XSHIFT);
            return res;
        };
        for (int i = 0; i < 4; ++i) {
            pool[i] = hashmix(i < static_cast<int>(ent.size()) ? ent[i] : 0u);
        }
        for (int i_src = 0; i_src < 4; ++i_src) {
            for (int i_dst = 0; i_dst < 4; ++i_dst) {
                if (i_src != i_dst) pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]));
            }
        }
        for (size_t i_src = 4; i_src < ent.size(); ++i_src) {
            for (int i_dst = 0; i_dst < 4; ++i_dst) {
                pool[i_dst] = mix(pool[i_dst], hashmix(ent[i_src]));
            }
        }
    }

    void generate_u32(uint32_t* out, int n) const {
        uint32_t hash_const = INIT_B;
        for (int i = 0; i < n; ++i) {
            uint32_t v = pool[i % 4];
            v ^= hash_const;
            hash_const *= MULT_B;
            v *= hash_const;
            v ^= (v >> XSHIFT);
            out[i] = v;
        }
    }
};

struct NumpyPcg64 {
    using u128 = unsigned __int128;
    u128 state = 0;
    u128 inc = 0;

    static constexpr u128 kMult = (static_cast<u128>(2549297995355413924ULL) << 64) | 4865540595714422341ULL;

    explicit NumpyPcg64(uint64_t seed) {
        NumpySeedSequence ss(seed);
        uint32_t w[8];
        ss.generate_u32(w, 8);
        auto make_u64 = [&](int idx) -> uint64_t {
            return static_cast<uint64_t>(w[idx]) | (static_cast<uint64_t>(w[idx + 1]) << 32);
        };
        u128 initstate = (static_cast<u128>(make_u64(0)) << 64) | make_u64(2);
        u128 initseq = (static_cast<u128>(make_u64(4)) << 64) | make_u64(6);
        state = 0;
        inc = (initseq << 1) | 1u;
        step();
        state += initstate;
        step();
    }

    void step() { state = state * kMult + inc; }

    uint64_t next_u64() {
        step();
        uint64_t x = static_cast<uint64_t>(state >> 64) ^ static_cast<uint64_t>(state);
        unsigned rot = static_cast<unsigned>(state >> 122);
        return (x >> rot) | (x << ((-rot) & 63u));
    }

    uint64_t bounded_u64_exclusive(uint64_t high) {
        uint64_t rng = high - 1;
        uint64_t x = next_u64();
        u128 m = static_cast<u128>(x) * (static_cast<u128>(rng) + 1u);
        uint64_t l = static_cast<uint64_t>(m);
        if (l <= rng) {
            uint64_t t = static_cast<uint64_t>(-static_cast<int64_t>(rng + 1)) % (rng + 1);
            while (l < t) {
                x = next_u64();
                m = static_cast<u128>(x) * (static_cast<u128>(rng) + 1u);
                l = static_cast<uint64_t>(m);
            }
        }
        return static_cast<uint64_t>(m >> 64);
    }
};

bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    static constexpr uint64_t kWitnesses[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : kWitnesses) {
        if (n % p == 0) return n == p;
    }
    uint64_t d = n - 1;
    int r = 0;
    while ((d & 1u) == 0) { d >>= 1; ++r; }
    auto mulmod = [](uint64_t a, uint64_t b, uint64_t m) -> uint64_t {
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m);
    };
    auto powmod = [&](uint64_t base, uint64_t exp, uint64_t mod) -> uint64_t {
        uint64_t res = 1;
        base %= mod;
        while (exp > 0) {
            if (exp & 1u) res = mulmod(res, base, mod);
            base = mulmod(base, base, mod);
            exp >>= 1;
        }
        return res;
    };
    for (uint64_t a : kWitnesses) {
        uint64_t x = powmod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int i = 0; i < r - 1; ++i) {
            x = mulmod(x, x, n);
            if (x == n - 1) { composite = false; break; }
        }
        if (composite) return false;
    }
    return true;
}

int64_t find_next_prime(int64_t start, std::set<int64_t>& seen) {
    int64_t c = start + 1;
    while (!is_prime_u64(static_cast<uint64_t>(c)) || seen.count(c)) ++c;
    return c;
}

std::string qualified_tool_name(const std::string& raw_name, const Json& ns_val) {
    std::string ns;
    if (ns_val.is_string()) ns = ns_val.as_string();
    else if (ns_val.is_object() && ns_val.contains("name") && ns_val.at("name").is_string()) {
        ns = ns_val.at("name").as_string();
    }
    std::string name = raw_name;
    size_t sep = name.find("::");
    if (sep != std::string::npos) {
        std::string pfx = name.substr(0, sep);
        std::string rest = name.substr(sep + 2);
        if (!ns.empty() && ns != pfx) {
            throw std::invalid_argument("Conflicting tool namespaces: " + ns + " != " + pfx);
        }
        ns = pfx;
        name = rest;
    }
    if (name.find("::") != std::string::npos) {
        throw std::invalid_argument("Tool name must not contain '::': " + name);
    }
    if (!ns.empty() && ns.find("::") != std::string::npos) {
        throw std::invalid_argument("Tool namespace must not contain '::': " + ns);
    }
    return ns.empty() ? name : (ns + "::" + name);
}

std::string render_dsv41_tools_block(const Json& tool_list) {
    std::ostringstream oss;
    oss << "## Tools\n\n"
        << "You have access to a set of tools to help answer the user's question. "
        << "You can invoke tools by writing a \"<" << kDsml << " calls>\" block like the following:\n\n"
        << "<" << kDsml << " calls>\n"
        << "<" << kDsml << " invoke name=\"$TOOL_NAME\">\n"
        << "<" << kDsml << " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</" << kDsml << " parameter>\n"
        << "...\n"
        << "</" << kDsml << " invoke>\n"
        << "<" << kDsml << " invoke name=\"$TOOL_NAME2\">\n"
        << "...\n"
        << "</" << kDsml << " invoke>\n"
        << "</" << kDsml << " calls>\n\n"
        << "String parameters should be specified as is and set `string=\"true\"`. "
        << "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
        << "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> before invoking any tool calls.\n\n"
        << "Here are the tools available in JSON Schema format:\n\n";

    bool first = true;
    for (const auto& tool : tool_list.as_array()) {
        const Json& fn = (tool.is_object() && tool.contains("function")) ? tool.at("function") : tool;
        Json ns_val = Json(nullptr);
        if (tool.is_object() && tool.contains("namespace") && !tool.at("namespace").is_null()) {
            ns_val = tool.at("namespace");
        } else if (fn.is_object() && fn.contains("namespace") && !fn.at("namespace").is_null()) {
            ns_val = fn.at("namespace");
        }
        Json schema = Json::object();
        if (fn.is_object()) {
            for (const auto& [k, v] : fn.as_object()) {
                if (k != "namespace") schema[k] = v;
            }
        }
        std::string fname = (fn.is_object() && fn.contains("name") && fn.at("name").is_string())
                                ? fn.at("name").as_string()
                                : "";
        schema["name"] = qualified_tool_name(fname, ns_val);
        if (ns_val.is_object() && ns_val.contains("description") && ns_val.at("description").is_string() &&
            !ns_val.at("description").as_string().empty()) {
            std::string fdesc = (fn.is_object() && fn.contains("description") && fn.at("description").is_string())
                                    ? fn.at("description").as_string()
                                    : "";
            schema["description"] = ns_val.at("description").as_string() + "\n" + fdesc;
        }
        if (!first) oss << "\n";
        first = false;
        oss << schema.dump();
    }
    oss << "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    return oss.str();
}

std::string join_content_blocks(const Json& blocks, std::vector<Json>& out_images) {
    std::string out;
    bool first = true;
    for (const auto& b : blocks.as_array()) {
        if (!b.is_object()) continue;
        std::string bt = b.contains("type") && b.at("type").is_string() ? b.at("type").as_string() : "";
        if (bt == "text") {
            std::string t = b.contains("text") && b.at("text").is_string() ? b.at("text").as_string() : "";
            if (t.find(kImgTok) != std::string::npos) {
                throw std::invalid_argument("Text block contains image placeholder token");
            }
            if (!first) out += "\n\n";
            first = false;
            out += t;
        } else if (bt == "image" || bt == "image_url") {
            if (!first) out += "\n\n";
            first = false;
            out += kImgTok;
            if (bt == "image_url" && b.contains("image_url")) out_images.push_back(b.at("image_url"));
            else out_images.push_back(b);
        }
    }
    return out;
}

media::ImageRGB resize_rgb_bicubic_local(const media::ImageRGB& src, int dst_w, int dst_h) {
    media::ImageRGB out;
    out.width = dst_w;
    out.height = dst_h;
    out.rgb.resize(static_cast<size_t>(dst_h) * dst_w * 3);
    if (src.width == dst_w && src.height == dst_h) {
        out.rgb = src.rgb;
        return out;
    }
    auto cubic = [](float x) -> float {
        x = std::fabs(x);
        if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
        if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
        return 0.0f;
    };
    const float sx = static_cast<float>(src.width) / static_cast<float>(dst_w);
    const float sy = static_cast<float>(src.height) / static_cast<float>(dst_h);
    for (int y = 0; y < dst_h; ++y) {
        float fy = (y + 0.5f) * sy - 0.5f;
        int iy = static_cast<int>(std::floor(fy));
        float wy[4];
        for (int j = 0; j < 4; ++j) wy[j] = cubic(fy - (iy + j - 1));
        for (int x = 0; x < dst_w; ++x) {
            float fx = (x + 0.5f) * sx - 0.5f;
            int ix = static_cast<int>(std::floor(fx));
            float wx[4];
            for (int i = 0; i < 4; ++i) wx[i] = cubic(fx - (ix + i - 1));
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float wsum = 0.0f;
            for (int j = 0; j < 4; ++j) {
                int cy = std::clamp(iy + j - 1, 0, src.height - 1);
                for (int i = 0; i < 4; ++i) {
                    int cx = std::clamp(ix + i - 1, 0, src.width - 1);
                    float w = wy[j] * wx[i];
                    wsum += w;
                    const uint8_t* sp = &src.rgb[(static_cast<size_t>(cy) * src.width + cx) * 3];
                    acc[0] += w * sp[0];
                    acc[1] += w * sp[1];
                    acc[2] += w * sp[2];
                }
            }
            uint8_t* dp = &out.rgb[(static_cast<size_t>(y) * dst_w + x) * 3];
            float inv = (wsum > 1e-6f) ? (1.0f / wsum) : 1.0f;
            for (int c = 0; c < 3; ++c) {
                dp[c] = static_cast<uint8_t>(std::clamp(std::round(acc[c] * inv), 0.0f, 255.0f));
            }
        }
    }
    return out;
}

}  // namespace

// ============================================================================
// Chat Template Renderer
// ============================================================================
Dsv41RenderedPrompt render_dsv41_chat_prompt(
    const Json& messages,
    const Json& tools,
    const Dsv41ChatTemplateOptions& opts) {
    struct NormMsg {
        std::string role;
        std::string text;
        std::string reasoning;
        std::string task;
        bool has_task = false;
        bool wo_eos = false;
        Json tools = Json(nullptr);
        Json response_format = Json(nullptr);
        Json tool_calls = Json(nullptr);
        Json content_blocks = Json::array();
    };

    std::vector<NormMsg> mlist;
    for (const auto& msg : messages.as_array()) {
        if (!msg.is_object()) continue;
        std::string role = msg.contains("role") && msg.at("role").is_string() ? msg.at("role").as_string() : "";
        const Json* content_ptr = msg.contains("content") ? &msg.at("content") : nullptr;
        if (role == "user" && msg.contains("content_blocks") && !msg.at("content_blocks").is_null()) {
            content_ptr = &msg.at("content_blocks");
        } else if (role == "tool" && msg.contains("content_blocks") && msg.at("content_blocks").is_array() &&
                   !(content_ptr && content_ptr->is_string())) {
            content_ptr = &msg.at("content_blocks");
        }
        bool is_blocks = (content_ptr && content_ptr->is_array());
        if (content_ptr && content_ptr->is_string() && content_ptr->as_string().find(kImgTok) != std::string::npos) {
            throw std::invalid_argument("Message content contains raw image placeholder token");
        }
        std::string rc;
        if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
            rc = msg.at("reasoning_content").as_string();
        } else if (msg.contains("thinking") && msg.at("thinking").is_string()) {
            rc = msg.at("thinking").as_string();
        }
        if (rc.find(kImgTok) != std::string::npos) {
            throw std::invalid_argument("reasoning_content contains raw image placeholder token");
        }

        if (role == "tool") {
            Json tblock = Json::object();
            tblock["type"] = "tool_result";
            tblock["tool_use_id"] = (msg.contains("tool_call_id") && msg.at("tool_call_id").is_string())
                                        ? msg.at("tool_call_id").as_string()
                                        : "";
            if (is_blocks) tblock["content"] = *content_ptr;
            else tblock["content"] = (content_ptr && content_ptr->is_string()) ? content_ptr->as_string() : "";
            if (!mlist.empty() && mlist.back().role == "user") {
                mlist.back().content_blocks.push_back(std::move(tblock));
            } else {
                NormMsg nm;
                nm.role = "user";
                nm.content_blocks.push_back(std::move(tblock));
                mlist.push_back(std::move(nm));
            }
        } else if (role == "user") {
            Json blocks = Json::array();
            if (is_blocks) {
                blocks = *content_ptr;
            } else {
                Json tb = Json::object();
                tb["type"] = "text";
                tb["text"] = (content_ptr && content_ptr->is_string()) ? content_ptr->as_string() : "";
                blocks.push_back(std::move(tb));
            }
            if (!mlist.empty() && mlist.back().role == "user" && !mlist.back().has_task) {
                for (const auto& b : blocks.as_array()) mlist.back().content_blocks.push_back(b);
            } else {
                NormMsg nm;
                nm.role = "user";
                nm.content_blocks = std::move(blocks);
                if (msg.contains("task") && msg.at("task").is_string()) {
                    nm.has_task = true;
                    nm.task = msg.at("task").as_string();
                }
                mlist.push_back(std::move(nm));
            }
        } else {
            NormMsg nm;
            nm.role = role;
            if (content_ptr && content_ptr->is_string()) nm.text = content_ptr->as_string();
            else if (is_blocks) nm.content_blocks = *content_ptr;
            nm.reasoning = std::move(rc);
            if (msg.contains("tools") && msg.at("tools").is_array() && !msg.at("tools").empty()) nm.tools = msg.at("tools");
            if (msg.contains("response_format") && !msg.at("response_format").is_null()) nm.response_format = msg.at("response_format");
            if (msg.contains("tool_calls") && msg.at("tool_calls").is_array() && !msg.at("tool_calls").empty()) nm.tool_calls = msg.at("tool_calls");
            if (msg.contains("wo_eos") && msg.at("wo_eos").is_bool()) nm.wo_eos = msg.at("wo_eos").as_bool(false);
            if (msg.contains("task") && msg.at("task").is_string()) {
                nm.has_task = true;
                nm.task = msg.at("task").as_string();
            }
            mlist.push_back(std::move(nm));
        }
    }

    if (tools.is_array() && !tools.empty()) {
        if (!mlist.empty() && mlist[0].role == "system") {
            if (!mlist[0].tools.is_array() || mlist[0].tools.empty()) mlist[0].tools = tools;
        } else {
            NormMsg sm;
            sm.role = "system";
            sm.tools = tools;
            mlist.insert(mlist.begin(), std::move(sm));
        }
    }

    std::vector<std::string> last_tc_ids;
    for (auto& m : mlist) {
        if (m.role == "assistant" && m.tool_calls.is_array() && !m.tool_calls.empty()) {
            last_tc_ids.clear();
            for (const auto& tc : m.tool_calls.as_array()) {
                std::string id;
                if (tc.is_object() && tc.contains("id") && tc.at("id").is_string()) id = tc.at("id").as_string();
                else if (tc.is_object() && tc.contains("function") && tc.at("function").is_object() &&
                         tc.at("function").contains("id") && tc.at("function").at("id").is_string()) {
                    id = tc.at("function").at("id").as_string();
                }
                last_tc_ids.push_back(std::move(id));
            }
        } else if (m.role == "user" && m.content_blocks.is_array()) {
            std::vector<std::pair<int, Json>> tblocks;
            for (const auto& b : m.content_blocks.as_array()) {
                if (b.is_object() && b.contains("type") && b.at("type").is_string() &&
                    b.at("type").as_string() == "tool_result") {
                    std::string uid = b.contains("tool_use_id") && b.at("tool_use_id").is_string()
                                          ? b.at("tool_use_id").as_string()
                                          : "";
                    int order = 0;
                    for (size_t k = 0; k < last_tc_ids.size(); ++k) {
                        if (!last_tc_ids[k].empty() && last_tc_ids[k] == uid) { order = static_cast<int>(k); break; }
                    }
                    tblocks.emplace_back(order, b);
                }
            }
            if (tblocks.size() > 1) {
                std::stable_sort(tblocks.begin(), tblocks.end(),
                                 [](const auto& a, const auto& b) { return a.first < b.first; });
                Json rebuilt = Json::array();
                size_t ti = 0;
                for (const auto& b : m.content_blocks.as_array()) {
                    if (b.is_object() && b.contains("type") && b.at("type").is_string() &&
                        b.at("type").as_string() == "tool_result") {
                        rebuilt.push_back(tblocks[ti++].second);
                    } else {
                        rebuilt.push_back(b);
                    }
                }
                m.content_blocks = std::move(rebuilt);
            }
        }
    }

    int last_user = -1;
    bool has_tools = false;
    for (size_t i = 0; i < mlist.size(); ++i) {
        const auto& m = mlist[i];
        bool starts_turn = (m.role == "system" && i > 0);
        if (m.role == "user") {
            bool found = !m.content_blocks.is_array() || m.content_blocks.empty();
            if (m.content_blocks.is_array()) {
                for (const auto& b : m.content_blocks.as_array()) {
                    if (b.is_object() && b.contains("type") && b.at("type").is_string()) {
                        const auto& bt = b.at("type").as_string();
                        if (bt == "text" || bt == "image" || bt == "image_url") { found = true; break; }
                    }
                }
            }
            starts_turn = found;
        }
        if (starts_turn) last_user = static_cast<int>(i);
        if (m.tools.is_array() && !m.tools.empty()) has_tools = true;
    }
    const bool effective_drop = opts.drop_thinking && !has_tools;
    const bool thinking = opts.enable_thinking;
    const int budget = std::clamp(opts.reasoning_effort, 1, 100);

    Dsv41RenderedPrompt res;
    std::ostringstream oss;
    oss << kBosTok;

    for (size_t idx = 0; idx < mlist.size(); ++idx) {
        const auto& m = mlist[idx];
        std::string content = m.text;
        if (m.role != "user" && m.content_blocks.is_array() && !m.content_blocks.empty()) {
            content = join_content_blocks(m.content_blocks, res.image_records);
        }

        if (idx == 0) {
            if (thinking || m.role == "system") oss << kSysTok;
            if (thinking) {
                oss << "Reasoning Effort: " << budget
                    << " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            }
        }

        if (m.role == "system") {
            if (idx > 0) oss << kSysTok;
            oss << content;
            if (m.tools.is_array() && !m.tools.empty()) {
                oss << "\n\n" << render_dsv41_tools_block(m.tools);
            }
            if (!m.response_format.is_null()) {
                oss << "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"
                    << m.response_format.dump();
            }
        } else if (m.role == "user") {
            oss << kUsrTok;
            bool first = true;
            for (const auto& b : m.content_blocks.as_array()) {
                if (!b.is_object()) continue;
                std::string bt = b.contains("type") && b.at("type").is_string() ? b.at("type").as_string() : "";
                if (!first) oss << "\n\n";
                first = false;
                if (bt == "text") {
                    std::string t = b.contains("text") && b.at("text").is_string() ? b.at("text").as_string() : "";
                    if (t.find(kImgTok) != std::string::npos) {
                        throw std::invalid_argument("Text block contains raw image placeholder token");
                    }
                    oss << t;
                } else if (bt == "image" || bt == "image_url") {
                    oss << kImgTok;
                    if (bt == "image_url" && b.contains("image_url")) res.image_records.push_back(b.at("image_url"));
                    else res.image_records.push_back(b);
                } else if (bt == "tool_result") {
                    std::string tc;
                    if (b.contains("content") && b.at("content").is_array()) {
                        tc = join_content_blocks(b.at("content"), res.image_records);
                    } else if (b.contains("content") && b.at("content").is_string()) {
                        tc = b.at("content").as_string();
                    }
                    oss << "<tool_result>" << tc << "</tool_result>";
                } else {
                    oss << "[Unsupported " << bt << "]";
                }
            }
        } else if (m.role == "latest_reminder") {
            oss << kRemTok << content;
        } else if (m.role == "assistant") {
            bool prev_has_task = (idx > 0 && mlist[idx - 1].has_task);
            if (thinking && !prev_has_task && (!effective_drop || static_cast<int>(idx) > last_user)) {
                oss << m.reasoning << "</think>";
            }
            oss << content;
            if (m.tool_calls.is_array() && !m.tool_calls.empty()) {
                oss << "\n\n<" << kDsml << " calls>\n";
                bool first_inv = true;
                for (const auto& tc : m.tool_calls.as_array()) {
                    if (!tc.is_object() || !tc.contains("function")) continue;
                    const Json& fn = tc.at("function");
                    std::string fname = fn.contains("name") && fn.at("name").is_string() ? fn.at("name").as_string() : "";
                    Json ns_val = Json(nullptr);
                    if (tc.contains("namespace") && !tc.at("namespace").is_null()) ns_val = tc.at("namespace");
                    else if (fn.contains("namespace") && !fn.at("namespace").is_null()) ns_val = fn.at("namespace");
                    std::string qname = qualified_tool_name(fname, ns_val);

                    Json args = Json::object();
                    if (fn.contains("arguments")) {
                        const Json& raw_a = fn.at("arguments");
                        if (raw_a.is_object()) {
                            args = raw_a;
                        } else if (raw_a.is_string()) {
                            try {
                                Json p = Json::parse(raw_a.as_string());
                                if (p.is_string()) p = Json::parse(p.as_string());
                                if (p.is_object()) args = std::move(p);
                                else args["arguments"] = std::move(p);
                            } catch (...) {
                                args["arguments"] = raw_a;
                            }
                        } else if (!raw_a.is_null()) {
                            args["arguments"] = raw_a;
                        }
                    }
                    if (!first_inv) oss << "\n";
                    first_inv = false;
                    oss << "<" << kDsml << " invoke name=\"" << qname << "\">\n";
                    bool first_p = true;
                    for (const auto& [pk, pv] : args.as_object()) {
                        if (!first_p) oss << "\n";
                        first_p = false;
                        const bool is_s = pv.is_string();
                        oss << "<" << kDsml << " parameter name=\"" << pk << "\" string=\""
                            << (is_s ? "true" : "false") << "\">"
                            << (is_s ? pv.as_string() : pv.dump())
                            << "</" << kDsml << " parameter>";
                    }
                    oss << "\n</" << kDsml << " invoke>";
                }
                oss << "\n</" << kDsml << " calls>";
            }
            if (!m.wo_eos) oss << kEosTok;
        } else {
            throw std::invalid_argument("Unknown chat message role: " + m.role);
        }

        const bool is_last = (idx + 1 == mlist.size());
        if (is_last || mlist[idx + 1].role == "assistant" || mlist[idx + 1].role == "latest_reminder") {
            if (m.has_task) {
                static const std::unordered_map<std::string, std::string> kTaskToks = {
                    {"action", "<\xef\xbd\x9c" "action\xef\xbd\x9c>"},
                    {"query", "<\xef\xbd\x9c" "query\xef\xbd\x9c>"},
                    {"authority", "<\xef\xbd\x9c" "authority\xef\xbd\x9c>"},
                    {"domain", "<\xef\xbd\x9c" "domain\xef\xbd\x9c>"},
                    {"title", "<\xef\xbd\x9c" "title\xef\xbd\x9c>"},
                    {"read_url", "<\xef\xbd\x9c" "read_url\xef\xbd\x9c>"},
                };
                auto tit = kTaskToks.find(m.task);
                if (tit == kTaskToks.end()) throw std::invalid_argument("Invalid task: " + m.task);
                if (m.task == "action") oss << kAstTok << (thinking ? "<think>" : "</think>");
                oss << tit->second;
            } else if ((m.role == "user" || (m.role == "system" && idx > 0)) &&
                       (opts.add_generation_prompt || !is_last)) {
                bool open_think = thinking && (!effective_drop || static_cast<int>(idx) >= last_user);
                oss << kAstTok << (open_think ? "<think>" : "</think>");
            }
        }
    }

    res.prompt_text = oss.str();
    return res;
}

// ============================================================================
// Vision Preprocessor (exact match to inference/image_processor.py)
// ============================================================================
Dsv41ImageGridPlan plan_dsv41_image_grid(int orig_w, int orig_h, const Dsv41VisionConfig& cfg) {
    int width = std::max(1, orig_w);
    int height = std::max(1, orig_h);
    const int p = cfg.patch_size;
    const int ds = cfg.downsample_ratio;
    const int max_n = cfg.max_image_tokens;

    if (cfg.max_wh_ratio > 0 && width > height * cfg.max_wh_ratio) {
        width = height * cfg.max_wh_ratio;
    }
    if (width > 0 && height > 0 && static_cast<int64_t>(width) * height < cfg.min_pixels) {
        double ratio = std::sqrt(static_cast<double>(cfg.min_pixels) / (static_cast<double>(width) * height));
        width = static_cast<int>(width * ratio);
        height = static_cast<int>(height * ratio);
    }
    int best_w = ((width + p - 1) / p) * p;
    int best_h = ((height + p - 1) / p) * p;

    auto calc_llm = [&](int bh, int bw) -> std::pair<int, int> {
        int vh = bh / p;
        int vw = bw / p;
        return {(vh + ds - 1) / ds, (vw + ds - 1) / ds};
    };
    auto num_toks = [](int lh, int lw) -> int { return lh * (lw + 1) + 2; };

    auto [lh, lw] = calc_llm(best_h, best_w);
    if (num_toks(lh, lw) > max_n) {
        double r = static_cast<double>(height) / static_cast<double>(width);
        double max_w_f = std::sqrt(static_cast<double>(max_n - 2) / r + 0.25) - 0.5;
        double max_h_f = max_w_f * r;
        int cell = p * ds;
        if (max_w_f < 1.0) {
            best_h = ((max_n - 2) / 2) * cell;
            best_w = cell;
        } else if (max_h_f < 1.0) {
            best_h = cell;
            best_w = (max_n - 3) * cell;
        } else {
            double beta = std::min(std::floor(max_w_f) * cell / width,
                                   std::floor(max_h_f) * cell / height);
            best_h = static_cast<int>(std::floor(height * beta / p)) * p;
            best_w = static_cast<int>(std::floor(width * beta / p)) * p;
        }
        best_h = std::max(p, best_h);
        best_w = std::max(p, best_w);
        auto p2 = calc_llm(best_h, best_w);
        lh = p2.first;
        lw = p2.second;
    }

    Dsv41ImageGridPlan plan;
    plan.n_llm_h = lh;
    plan.n_llm_w = lw;
    plan.best_height = best_h;
    plan.best_width = best_w;
    plan.n_vit_h = best_h / p;
    plan.n_vit_w = best_w / p;
    plan.num_tokens = num_toks(lh, lw);
    return plan;
}

PreprocessedVisual preprocess_dsv41_image(
    const media::ImageRGB& img, const Dsv41VisionConfig& cfg, Dsv41ImageGridPlan* out_plan) {
    Dsv41ImageGridPlan plan = plan_dsv41_image_grid(img.width, img.height, cfg);
    if (out_plan) *out_plan = plan;

    const int bw = plan.best_width;
    const int bh = plan.best_height;
    const int p = cfg.patch_size;

    std::vector<uint8_t> canvas(static_cast<size_t>(bh) * bw * 3, 127);
    if (cfg.max_wh_ratio > 0 && img.width >= cfg.max_wh_ratio * img.height) {
        auto resized = resize_rgb_bicubic_local(img, bw, bh);
        canvas = std::move(resized.rgb);
    } else {
        double scale = std::min(static_cast<double>(bw) / std::max(1, img.width),
                                static_cast<double>(bh) / std::max(1, img.height));
        int rw = std::clamp(static_cast<int>(std::round(img.width * scale)), 1, bw);
        int rh = std::clamp(static_cast<int>(std::round(img.height * scale)), 1, bh);
        auto resized = resize_rgb_bicubic_local(img, rw, rh);
        int pad_x = (bw - rw) / 2;
        int pad_y = (bh - rh) / 2;
        for (int y = 0; y < rh; ++y) {
            std::memcpy(&canvas[(static_cast<size_t>(pad_y + y) * bw + pad_x) * 3],
                        &resized.rgb[static_cast<size_t>(y) * rw * 3],
                        static_cast<size_t>(rw) * 3);
        }
    }

    PreprocessedVisual vis;
    vis.grid_t = 1;
    vis.grid_h = plan.n_vit_h;
    vis.grid_w = plan.n_vit_w;
    vis.num_tokens = plan.num_tokens;
    const int patch_dim = 3 * p * p;
    vis.flat_patches.resize(static_cast<size_t>(plan.n_vit_h) * plan.n_vit_w * patch_dim);

    size_t dst = 0;
    for (int gy = 0; gy < plan.n_vit_h; ++gy) {
        for (int gx = 0; gx < plan.n_vit_w; ++gx) {
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < p; ++py) {
                    const int y = gy * p + py;
                    for (int px = 0; px < p; ++px) {
                        const int x = gx * p + px;
                        float v = static_cast<float>(canvas[(static_cast<size_t>(y) * bw + x) * 3 + c]) / 255.0f;
                        vis.flat_patches[dst++] = (v - 0.5f) / 0.5f;
                    }
                }
            }
        }
    }
    return vis;
}

std::vector<int32_t> expand_dsv41_image_tokens(
    const std::vector<int32_t>& raw_tokens,
    const std::vector<PreprocessedVisual>& images,
    const Dsv41VisionConfig& cfg,
    std::vector<int8_t>& out_token_types) {
    std::vector<int32_t> expanded;
    out_token_types.clear();
    expanded.reserve(raw_tokens.size() + images.size() * 256);
    out_token_types.reserve(raw_tokens.size() + images.size() * 256);

    size_t img_idx = 0;
    const int ds = cfg.downsample_ratio;
    for (int32_t tok : raw_tokens) {
        if (tok != cfg.image_token_id) {
            expanded.push_back(tok);
            out_token_types.push_back(TOK_TEXT);
            continue;
        }
        if (img_idx >= images.size()) {
            throw std::invalid_argument("Prompt contains more image tokens than provided images");
        }
        const auto& vis = images[img_idx++];
        const int lh = (vis.grid_h + ds - 1) / ds;
        const int lw = (vis.grid_w + ds - 1) / ds;
        expanded.push_back(cfg.image_token_id);
        out_token_types.push_back(TOK_IMAGE_START);
        for (int r = 0; r < lh; ++r) {
            for (int c = 0; c < lw; ++c) {
                expanded.push_back(cfg.image_token_id);
                out_token_types.push_back(TOK_IMAGE);
            }
            expanded.push_back(cfg.image_token_id);
            out_token_types.push_back(TOK_IMAGE_NEWLINE);
        }
        expanded.push_back(cfg.image_token_id);
        out_token_types.push_back(TOK_IMAGE_END);
    }
    return expanded;
}

// ============================================================================
// Exact Engram Hash Multipliers & N-Gram Hasher (bit-exact vs HF reference)
// ============================================================================
std::vector<int64_t> compute_engram_hash_multipliers(
    const std::vector<int>& layer_ids, int max_ngram_size, int compressed_vocab_size) {
    const int64_t max_long = std::numeric_limits<int64_t>::max();
    const uint64_t bound = static_cast<uint64_t>(
        std::max<int64_t>(1, (max_long / std::max(1, compressed_vocab_size)) / 2));
    std::vector<int64_t> out;
    out.reserve(layer_ids.size() * static_cast<size_t>(max_ngram_size));
    for (int lid : layer_ids) {
        NumpyPcg64 rng(static_cast<uint64_t>(10007LL * lid));
        for (int i = 0; i < max_ngram_size; ++i) {
            uint64_t v = rng.bounded_u64_exclusive(bound);
            out.push_back(static_cast<int64_t>(v * 2ULL + 1ULL));
        }
    }
    return out;
}

void Dsv41EngramHasher::init(const BpeTokenizer& tok, const Dsv41EngramConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.layer_ids.empty()) return;

    UErrorCode ec = U_ZERO_ERROR;
    const icu::Normalizer2* nfkc = icu::Normalizer2::getNFKCInstance(ec);
    const icu::Normalizer2* nfd = icu::Normalizer2::getNFDInstance(ec);
    if (U_FAILURE(ec) || !nfkc || !nfd) {
        throw std::runtime_error("ICU Normalizer2 init failed for Engram token compression");
    }

    const size_t V = tok.vocab_size();
    token_map_.assign(V, 0);
    std::unordered_map<std::string, int32_t> key_to_new;
    key_to_new.reserve(static_cast<size_t>(cfg_.compressed_vocab_size) + 1024);

    for (size_t tid = 0; tid < V; ++tid) {
        const std::string& raw = tok.id_to_raw_bytes(static_cast<int32_t>(tid));
        icu::UnicodeString u = icu::UnicodeString::fromUTF8(raw);
        std::string key;
        if (u.indexOf(static_cast<UChar>(0xFFFD)) >= 0) {
            key = tok.id_to_token(static_cast<int32_t>(tid));
        } else {
            UErrorCode nec = U_ZERO_ERROR;
            icu::UnicodeString u1 = nfkc->normalize(u, nec);
            icu::UnicodeString u2 = nfd->normalize(u1, nec);
            icu::UnicodeString u3;
            for (int32_t i = 0; i < u2.length(); ) {
                UChar32 c = u2.char32At(i);
                i += U16_LENGTH(c);
                int8_t cat = u_charType(c);
                if (cat == U_NON_SPACING_MARK || cat == U_COMBINING_SPACING_MARK || cat == U_ENCLOSING_MARK) continue;
                u3.append(c);
            }
            u3.toLower();
            icu::UnicodeString u4;
            bool in_ws = false;
            for (int32_t i = 0; i < u3.length(); ) {
                UChar32 c = u3.char32At(i);
                i += U16_LENGTH(c);
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    if (!in_ws) { u4.append(static_cast<UChar>(' ')); in_ws = true; }
                } else {
                    u4.append(c); in_ws = false;
                }
            }
            std::string normalized;
            if (u4.length() == 1 && u4.charAt(0) == ' ') {
                normalized = " ";
            } else {
                int32_t b = 0, e = u4.length();
                while (b < e) {
                    UChar32 c = u4.char32At(b);
                    if (u_hasBinaryProperty(c, UCHAR_WHITE_SPACE)) b += U16_LENGTH(c);
                    else break;
                }
                while (e > b) {
                    UChar32 c = u4.char32At(e - 1);
                    if (u_hasBinaryProperty(c, UCHAR_WHITE_SPACE)) e -= U16_LENGTH(c);
                    else break;
                }
                u4.tempSubStringBetween(b, e).toUTF8String(normalized);
            }
            key = normalized.empty() ? raw : normalized;
        }
        auto it = key_to_new.find(key);
        if (it == key_to_new.end()) {
            int32_t nid = static_cast<int32_t>(key_to_new.size());
            key_to_new.emplace(std::move(key), nid);
            token_map_[tid] = nid;
        } else {
            token_map_[tid] = it->second;
        }
    }

    const int comp_v = static_cast<int>(key_to_new.size());
    if (cfg_.compressed_vocab_size > 0 && comp_v != cfg_.compressed_vocab_size) {
        throw std::runtime_error(
            "Engram compressed vocab mismatch: got " + std::to_string(comp_v) +
            ", expected " + std::to_string(cfg_.compressed_vocab_size));
    }
    cfg_.compressed_vocab_size = comp_v;
    pad_compressed_id_ = (cfg_.pad_token_id >= 0 && static_cast<size_t>(cfg_.pad_token_id) < token_map_.size())
                             ? token_map_[static_cast<size_t>(cfg_.pad_token_id)]
                             : 0;

    multipliers_ = compute_engram_hash_multipliers(cfg_.layer_ids, cfg_.max_ngram_size, comp_v);

    const int n_layers = static_cast<int>(cfg_.layer_ids.size());
    const int n_orders = cfg_.max_ngram_size - 1;
    const int n_cols = n_orders * cfg_.n_heads;
    primes_.clear();
    offsets_.clear();
    primes_.reserve(static_cast<size_t>(n_layers) * n_cols);
    offsets_.reserve(static_cast<size_t>(n_layers) * n_cols);
    col_bounds_.assign(static_cast<size_t>(n_layers), {});

    std::set<int64_t> seen;
    for (int l = 0; l < n_layers; ++l) {
        int64_t acc = 0;
        col_bounds_[l].push_back(0);
        for (int o = 0; o < n_orders; ++o) {
            int64_t cur = cfg_.vocab_size - 1;
            for (int h = 0; h < cfg_.n_heads; ++h) {
                cur = find_next_prime(cur, seen);
                seen.insert(cur);
                primes_.push_back(cur);
                offsets_.push_back(acc);
                acc += cur;
                col_bounds_[l].push_back(acc);
            }
        }
        if (l < static_cast<int>(cfg_.num_embeddings.size()) && cfg_.num_embeddings[l] != acc) {
            throw std::runtime_error(
                "Engram layer " + std::to_string(cfg_.layer_ids[l]) +
                " prime sum " + std::to_string(acc) +
                " != config engram_num_embeddings " + std::to_string(cfg_.num_embeddings[l]));
        }
    }
}

int Dsv41EngramHasher::layer_hash_index(int layer_id) const {
    for (size_t i = 0; i < cfg_.layer_ids.size(); ++i) {
        if (cfg_.layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
}

void Dsv41EngramHasher::hash_single(
    int32_t tok, int pos, const int32_t hist[3], int64_t* out_hashes) const {
    const int N = cfg_.max_ngram_size;
    const int L = num_layers();
    const int H = cfg_.n_heads;
    const int C = (N - 1) * H;
    const int V = static_cast<int>(token_map_.size());

    int32_t raw[4];
    raw[0] = tok;
    raw[1] = (pos >= 1) ? hist[2] : cfg_.pad_token_id;
    raw[2] = (pos >= 2) ? hist[1] : cfg_.pad_token_id;
    raw[3] = (pos >= 3) ? hist[0] : cfg_.pad_token_id;

    int32_t comp[4];
    bool blocked = false;
    for (int s = 0; s < N; ++s) {
        if (pos < s || raw[s] == cfg_.image_token_id || raw[s] < 0 || raw[s] >= V) {
            blocked = true;
        }
        comp[s] = blocked ? pad_compressed_id_ : token_map_[static_cast<size_t>(raw[s])];
    }

    for (int l = 0; l < L; ++l) {
        const int64_t* mult = multipliers_.data() + l * N;
        const int64_t* prm = primes_.data() + l * C;
        const int64_t* off = offsets_.data() + l * C;
        int64_t* dst = out_hashes + l * C;
        int64_t rolling = static_cast<int64_t>(comp[0]) * mult[0];
        for (int i = 1; i < N; ++i) {
            rolling ^= static_cast<int64_t>(comp[i]) * mult[i];
            const int base = (i - 1) * H;
            for (int h = 0; h < H; ++h) {
                const int64_t p = prm[base + h];
                int64_t rem = rolling % p;
                if (rem < 0) rem += p;
                dst[base + h] = rem + off[base + h];
            }
        }
    }
}

std::vector<int64_t> Dsv41EngramHasher::hash_sequence(
    const int32_t* tokens, int T, int start_pos,
    const int32_t* prev_tokens, int num_prev) const {
    const int L = num_layers();
    const int C = num_hash_cols();
    std::vector<int64_t> out(static_cast<size_t>(T) * L * C, 0);
    if (T <= 0 || L <= 0) return out;

    int32_t hist[3] = {cfg_.pad_token_id, cfg_.pad_token_id, cfg_.pad_token_id};
    if (prev_tokens && num_prev > 0) {
        int take = std::min(3, num_prev);
        for (int i = 0; i < take; ++i) {
            hist[3 - take + i] = prev_tokens[num_prev - take + i];
        }
    }
    for (int t = 0; t < T; ++t) {
        hash_single(tokens[t], start_pos + t, hist, out.data() + static_cast<size_t>(t) * L * C);
        hist[0] = hist[1];
        hist[1] = hist[2];
        hist[2] = tokens[t];
    }
    return out;
}

}  // namespace laminar::dsv41
