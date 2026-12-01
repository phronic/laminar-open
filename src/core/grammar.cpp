// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/grammar.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

#ifdef LAMINAR_USE_XGRAMMAR
#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>
#endif

namespace laminar {

namespace {

void validate_schema_node(const Json& node, int depth) {
    if (depth > 128) {
        throw std::invalid_argument("JSON schema nesting depth exceeds limit (128)");
    }
    if (node.is_bool()) return;
    if (!node.is_object()) {
        throw std::invalid_argument("JSON schema must be an object or boolean");
    }

    static const std::unordered_set<std::string> kValidTypes = {
        "object", "array", "string", "number", "integer", "boolean", "null",
    };

    if (node.contains("type")) {
        const Json& t = node.at("type");
        if (t.is_string()) {
            if (!kValidTypes.count(t.as_string())) {
                throw std::invalid_argument("Invalid JSON schema type: '" + t.as_string() + "'");
            }
        } else if (t.is_array()) {
            if (t.empty()) {
                throw std::invalid_argument("JSON schema `type` array must not be empty");
            }
            for (const auto& e : t.as_array()) {
                if (!e.is_string() || !kValidTypes.count(e.as_string())) {
                    throw std::invalid_argument("Invalid element in JSON schema `type` array");
                }
            }
        } else {
            throw std::invalid_argument("JSON schema `type` must be a string or array of strings");
        }
    }

    if (node.contains("enum")) {
        const Json& en = node.at("enum");
        if (!en.is_array() || en.empty()) {
            throw std::invalid_argument("JSON schema `enum` must be a non-empty array");
        }
    }

    if (node.contains("pattern") && !node.at("pattern").is_string()) {
        throw std::invalid_argument("JSON schema `pattern` must be a string");
    }

    if (node.contains("required")) {
        const Json& req = node.at("required");
        if (!req.is_array()) {
            throw std::invalid_argument("JSON schema `required` must be an array of strings");
        }
        for (const auto& r : req.as_array()) {
            if (!r.is_string()) {
                throw std::invalid_argument("JSON schema `required` entries must be strings");
            }
        }
    }

    if (node.contains("minItems") && node.contains("maxItems") &&
        node.at("minItems").is_number() && node.at("maxItems").is_number()) {
        if (node.at("minItems").as_int() > node.at("maxItems").as_int()) {
            throw std::invalid_argument("JSON schema `minItems` cannot exceed `maxItems`");
        }
    }
    if (node.contains("minLength") && node.contains("maxLength") &&
        node.at("minLength").is_number() && node.at("maxLength").is_number()) {
        if (node.at("minLength").as_int() > node.at("maxLength").as_int()) {
            throw std::invalid_argument("JSON schema `minLength` cannot exceed `maxLength`");
        }
    }
    if (node.contains("minimum") && node.contains("maximum") &&
        node.at("minimum").is_number() && node.at("maximum").is_number()) {
        if (node.at("minimum").as_double() > node.at("maximum").as_double()) {
            throw std::invalid_argument("JSON schema `minimum` cannot exceed `maximum`");
        }
    }

    auto visit_map = [&](const char* key) {
        if (node.contains(key)) {
            const Json& m = node.at(key);
            if (!m.is_object()) {
                throw std::invalid_argument(std::string("JSON schema `") + key + "` must be an object");
            }
            for (const auto& [_, child] : m.as_object()) {
                validate_schema_node(child, depth + 1);
            }
        }
    };
    visit_map("properties");
    visit_map("patternProperties");
    visit_map("$defs");
    visit_map("definitions");

    auto visit_list = [&](const char* key) {
        if (node.contains(key)) {
            const Json& arr = node.at(key);
            if (!arr.is_array() || arr.empty()) {
                throw std::invalid_argument(std::string("JSON schema `") + key + "` must be a non-empty array");
            }
            for (const auto& child : arr.as_array()) {
                validate_schema_node(child, depth + 1);
            }
        }
    };
    visit_list("anyOf");
    visit_list("oneOf");
    visit_list("allOf");
    if (node.contains("prefixItems")) visit_list("prefixItems");

    if (node.contains("items")) {
        const Json& it = node.at("items");
        if (it.is_array()) {
            for (const auto& child : it.as_array()) validate_schema_node(child, depth + 1);
        } else {
            validate_schema_node(it, depth + 1);
        }
    }
    if (node.contains("additionalProperties") && node.at("additionalProperties").is_object()) {
        validate_schema_node(node.at("additionalProperties"), depth + 1);
    }
    if (node.contains("not")) {
        validate_schema_node(node.at("not"), depth + 1);
    }
}
Json make_optional_thinking_prefix_format(const std::string& open_tag, const std::string& close_tag) {
    // Optional thinking block before structured output:
    // supports BOTH `<think>...</think>` (models that emit open tag) AND `...</think>`
    // (models like DeepSeek-V4.1 whose chat template already ends with `<｜Assistant｜><think>`)!
    Json any_body = Json::object();
    any_body["type"] = "any_text";
    Json excl = Json::array();
    excl.push_back(close_tag);
    any_body["excludes"] = std::move(excl);

    Json full_think = Json::object();
    full_think["type"] = "tag";
    full_think["begin"] = open_tag;
    full_think["content"] = any_body;
    full_think["end"] = close_tag;

    Json preopened_think = Json::object();
    preopened_think["type"] = "tag";
    preopened_think["begin"] = "";
    preopened_think["content"] = std::move(any_body);
    preopened_think["end"] = close_tag;

    Json empty_str = Json::object();
    empty_str["type"] = "const_string";
    empty_str["value"] = "";

    Json choices = Json::array();
    choices.push_back(std::move(full_think));
    choices.push_back(std::move(preopened_think));
    choices.push_back(std::move(empty_str));
    Json or_fmt = Json::object();
    or_fmt["type"] = "or";
    or_fmt["elements"] = std::move(choices);
    return or_fmt;
}

Json wrap_with_thinking_prefix(
    Json core_format,
    bool allow_thinking_prefix,
    const std::string& open_tag,
    const std::string& close_tag) {
    Json root = Json::object();
    root["type"] = "structural_tag";
    if (!allow_thinking_prefix || open_tag.empty() || close_tag.empty()) {
        root["format"] = std::move(core_format);
        return root;
    }
    Json ws = Json::object();
    ws["type"] = "regex";
    ws["pattern"] = "[ \\t\\r\\n]*";
    Json elems = Json::array();
    elems.push_back(make_optional_thinking_prefix_format(open_tag, close_tag));
    elems.push_back(std::move(ws));
    elems.push_back(std::move(core_format));
    Json seq = Json::object();
    seq["type"] = "sequence";
    seq["elements"] = std::move(elems);
    root["format"] = std::move(seq);
    return root;
}

Json sanitize_tool_parameters_schema(const Json& raw_params) {
    if (raw_params.is_object() && !raw_params.empty()) {
        return raw_params;
    }
    Json s = Json::object();
    s["type"] = "object";
    s["properties"] = Json::object();
    return s;
}

}  // namespace

void GrammarEngine::validate_json_schema(const Json& schema) {
    validate_schema_node(schema, 0);
}

GrammarConstraintSpec GrammarEngine::build_tool_choice_constraint(
    const Json& tools,
    const Json& tool_choice,
    const std::string& tool_parser_name,
    bool parallel_tool_calls,
    bool allow_thinking_prefix,
    const std::string& think_open_tag,
    const std::string& think_close_tag) {
    GrammarConstraintSpec spec;
    if (!tools.is_array() || tools.empty()) return spec;

    bool required = false;
    std::string named_fn;
    if (tool_choice.is_string()) {
        const std::string& tc = tool_choice.as_string();
        if (tc == "none" || tc == "auto") return spec;
        if (tc == "required") required = true;
        else throw std::invalid_argument("Unsupported `tool_choice` string: '" + tc + "' (expected auto|none|required)");
    } else if (tool_choice.is_object()) {
        if (tool_choice.contains("function") && tool_choice.at("function").is_object() &&
            tool_choice.at("function").contains("name") && tool_choice.at("function").at("name").is_string()) {
            named_fn = tool_choice.at("function").at("name").as_string();
            required = true;
        } else if (tool_choice.contains("name") && tool_choice.at("name").is_string()) {
            named_fn = tool_choice.at("name").as_string();
            required = true;
        } else {
            throw std::invalid_argument("`tool_choice` object must contain `function.name`");
        }
    } else {
        return spec;
    }

    if (!required) return spec;

    // Collect matching tool definitions
    std::vector<std::pair<std::string, Json>> matched;
    for (const auto& t : tools.as_array()) {
        if (!t.is_object()) continue;
        const Json& fn = t.contains("function") ? t.at("function") : t;
        if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) continue;
        const std::string fname = fn.at("name").as_string();
        if (!named_fn.empty() && fname != named_fn) continue;
        Json params = fn.contains("parameters") ? sanitize_tool_parameters_schema(fn.at("parameters"))
                                                : sanitize_tool_parameters_schema(Json::object());
        validate_json_schema(params);
        matched.emplace_back(fname, std::move(params));
    }
    if (matched.empty()) {
        throw std::invalid_argument(
            named_fn.empty()
                ? "`tool_choice` is 'required' but no valid functions were provided in `tools`"
                : ("Requested tool_choice function '" + named_fn + "' not found in `tools`"));
    }

    const bool use_hermes_json = (tool_parser_name == "hermes_json" || tool_parser_name == "hermes");
    const bool use_dsml = (tool_parser_name == "deepseek_v41_dsml" || tool_parser_name == "deepseek_v41");

    Json call_variants = Json::array();
    for (const auto& [fname, params] : matched) {
        if (use_hermes_json) {
            Json ws = Json::object();
            ws["type"] = "regex";
            ws["pattern"] = "[ \\t\\r\\n]*";
            Json open_prefix = Json::object();
            open_prefix["type"] = "const_string";
            open_prefix["value"] = "{\"name\": " + Json(fname).dump() + ", \"arguments\": ";
            Json params_fmt = Json::object();
            params_fmt["type"] = "json_schema";
            params_fmt["json_schema"] = params;
            Json close_brace = Json::object();
            close_brace["type"] = "const_string";
            close_brace["value"] = "}";

            Json seq_elems = Json::array();
            seq_elems.push_back(ws);
            seq_elems.push_back(std::move(open_prefix));
            seq_elems.push_back(std::move(params_fmt));
            seq_elems.push_back(ws);
            seq_elems.push_back(std::move(close_brace));
            seq_elems.push_back(std::move(ws));
            Json seq = Json::object();
            seq["type"] = "sequence";
            seq["elements"] = std::move(seq_elems);

            Json tag = Json::object();
            tag["type"] = "tag";
            tag["begin"] = "<tool_call>";
            tag["content"] = std::move(seq);
            tag["end"] = "</tool_call>";
            call_variants.push_back(std::move(tag));
        } else if (use_dsml) {
            // DeepSeek-V4.1 DSML format:
            // <｜DSML｜ invoke name="FN">\n<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>\n</｜DSML｜ invoke>
            static const std::string kDsml = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
            Json p_elems = Json::array();
            if (params.is_object() && params.contains("properties") && params.at("properties").is_object()) {
                std::unordered_set<std::string> req_set;
                if (params.contains("required") && params.at("required").is_array()) {
                    for (const auto& r : params.at("required").as_array()) {
                        if (r.is_string()) req_set.insert(r.as_string());
                    }
                }
                for (const auto& [pname, pschema] : params.at("properties").as_object()) {
                    const bool is_str = (pschema.is_object() && pschema.contains("type") &&
                                         pschema.at("type").is_string() && pschema.at("type").as_string() == "string");
                    Json val_fmt = Json::object();
                    if (is_str) {
                        val_fmt["type"] = "any_text";
                        Json excl = Json::array();
                        excl.push_back("</" + kDsml + " parameter>");
                        val_fmt["excludes"] = std::move(excl);
                    } else {
                        val_fmt["type"] = "json_schema";
                        val_fmt["json_schema"] = pschema;
                    }
                    Json ptag = Json::object();
                    ptag["type"] = "tag";
                    ptag["begin"] = "\n<" + kDsml + " parameter name=\"" + pname + "\" string=\"" +
                                    (is_str ? "true" : "false") + "\">";
                    ptag["content"] = std::move(val_fmt);
                    ptag["end"] = "</" + kDsml + " parameter>";
                    if (req_set.count(pname)) {
                        p_elems.push_back(std::move(ptag));
                    } else {
                        Json opt = Json::object();
                        opt["type"] = "or";
                        Json opts = Json::array();
                        opts.push_back(std::move(ptag));
                        Json empty_s = Json::object();
                        empty_s["type"] = "const_string";
                        empty_s["value"] = "";
                        opts.push_back(std::move(empty_s));
                        opt["elements"] = std::move(opts);
                        p_elems.push_back(std::move(opt));
                    }
                }
            }
            Json content_fmt = Json::object();
            if (p_elems.empty()) {
                content_fmt["type"] = "const_string";
                content_fmt["value"] = "";
            } else if (p_elems.size() == 1) {
                content_fmt = p_elems.as_array()[0];
            } else {
                content_fmt["type"] = "sequence";
                content_fmt["elements"] = std::move(p_elems);
            }
            Json tag = Json::object();
            tag["type"] = "tag";
            tag["begin"] = "<" + kDsml + " invoke name=\"" + fname + "\">";
            tag["content"] = std::move(content_fmt);
            tag["end"] = "\n</" + kDsml + " invoke>";
            call_variants.push_back(std::move(tag));
        } else {
            // Native MiMo / Qwen XML format:
            // <tool_call><function=NAME><parameter=K>V</parameter>...</function></tool_call>
            Json xml_fmt = Json::object();
            xml_fmt["type"] = "json_schema";
            xml_fmt["style"] = "qwen_xml";
            xml_fmt["json_schema"] = params;
            Json tag = Json::object();
            tag["type"] = "tag";
            tag["begin"] = "<tool_call><function=" + fname + ">";
            tag["content"] = std::move(xml_fmt);
            tag["end"] = "</function></tool_call>";
            call_variants.push_back(std::move(tag));
        }
    }

    Json one_call;
    if (call_variants.size() == 1) {
        one_call = call_variants.as_array()[0];
    } else {
        one_call = Json::object();
        one_call["type"] = "or";
        one_call["elements"] = std::move(call_variants);
    }

    Json core_fmt;
    if (parallel_tool_calls && named_fn.empty()) {
        Json ws = Json::object();
        ws["type"] = "regex";
        ws["pattern"] = "[ \\t\\r\\n]*";
        Json tail_elems = Json::array();
        tail_elems.push_back(std::move(ws));
        tail_elems.push_back(one_call);
        Json tail_seq = Json::object();
        tail_seq["type"] = "sequence";
        tail_seq["elements"] = std::move(tail_elems);
        Json star = Json::object();
        star["type"] = "star";
        star["content"] = std::move(tail_seq);
        Json seq_elems = Json::array();
        seq_elems.push_back(std::move(one_call));
        seq_elems.push_back(std::move(star));
        core_fmt = Json::object();
        core_fmt["type"] = "sequence";
        core_fmt["elements"] = std::move(seq_elems);
    } else {
        core_fmt = std::move(one_call);
    }
    if (use_dsml) {
        static const std::string kDsml = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
        Json wrap = Json::object();
        wrap["type"] = "tag";
        wrap["begin"] = "\n\n<" + kDsml + " calls>\n";
        wrap["content"] = std::move(core_fmt);
        wrap["end"] = "\n</" + kDsml + " calls>";
        core_fmt = std::move(wrap);
    }
    Json stag = wrap_with_thinking_prefix(
        std::move(core_fmt), allow_thinking_prefix, think_open_tag, think_close_tag);
    spec.kind = GrammarConstraintSpec::Kind::StructuralTag;
    spec.payload = stag.dump();
    spec.allow_thinking_prefix = false;  // Already wrapped inside structural_tag
    return spec;
}

#ifdef LAMINAR_USE_XGRAMMAR

struct RequestGrammarMatcher::Impl {
    xgrammar::GrammarMatcher matcher;
    int vocab_size = 0;
    int bitmask_words = 0;
    std::vector<int32_t> scratch_bitmask;

    Impl(xgrammar::CompiledGrammar cg, int vs)
        : matcher(std::move(cg), std::nullopt, false, /*max_rollback_tokens=*/64),
          vocab_size(vs),
          bitmask_words(xgrammar::GetBitmaskSize(vs)),
          scratch_bitmask(static_cast<size_t>(bitmask_words), -1) {}
};

RequestGrammarMatcher::RequestGrammarMatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
RequestGrammarMatcher::~RequestGrammarMatcher() = default;
RequestGrammarMatcher::RequestGrammarMatcher(RequestGrammarMatcher&&) noexcept = default;
RequestGrammarMatcher& RequestGrammarMatcher::operator=(RequestGrammarMatcher&&) noexcept = default;

bool RequestGrammarMatcher::fill_next_token_bitmask(std::vector<int32_t>& bitmask_out) {
    if (!impl_) return false;
    bitmask_out.resize(static_cast<size_t>(impl_->bitmask_words));
    if (impl_->matcher.IsTerminated()) {
        std::fill(bitmask_out.begin(), bitmask_out.end(), 0);
        return true;
    }
    int64_t shape[1] = {impl_->bitmask_words};
    DLTensor t{};
    t.data = bitmask_out.data();
    t.device = DLDevice{kDLCPU, 0};
    t.ndim = 1;
    t.dtype = xgrammar::GetBitmaskDLType();
    t.shape = shape;
    t.strides = nullptr;
    t.byte_offset = 0;
    return impl_->matcher.FillNextTokenBitmask(&t, 0, false);
}

bool RequestGrammarMatcher::apply_mask_inplace(float* logits, int vocab_size) {
    if (!impl_ || !logits || vocab_size <= 0) return false;
    if (!fill_next_token_bitmask(impl_->scratch_bitmask)) return false;
    const int n = std::min(vocab_size, impl_->vocab_size);
    const int32_t* mask = impl_->scratch_bitmask.data();
    bool any_allowed = false;
    for (int i = 0; i < n; ++i) {
        uint32_t word = static_cast<uint32_t>(mask[i >> 5]);
        if ((word & (1u << (i & 31))) == 0u) {
            logits[i] = -std::numeric_limits<float>::infinity();
        } else {
            any_allowed = true;
        }
    }
    for (int i = n; i < vocab_size; ++i) {
        logits[i] = -std::numeric_limits<float>::infinity();
    }
    return any_allowed;
}

bool RequestGrammarMatcher::accept_token(int32_t token_id) {
    if (!impl_ || impl_->matcher.IsTerminated()) return false;
    return impl_->matcher.AcceptToken(token_id, false);
}

void RequestGrammarMatcher::rollback(int num_tokens) {
    if (!impl_ || num_tokens <= 0) return;
    impl_->matcher.Rollback(num_tokens);
}

bool RequestGrammarMatcher::is_terminated() const {
    return !impl_ || impl_->matcher.IsTerminated();
}

int RequestGrammarMatcher::vocab_size() const { return impl_ ? impl_->vocab_size : 0; }
int RequestGrammarMatcher::bitmask_words() const { return impl_ ? impl_->bitmask_words : 0; }

struct GrammarEngine::Impl {
    xgrammar::TokenizerInfo tok_info;
    xgrammar::GrammarCompiler compiler;
    int vocab_size = 0;
    std::mutex mu;

    Impl(const std::vector<std::string>& encoded_vocab,
         xgrammar::VocabType vt,
         int vs,
         const std::vector<int32_t>& stop_ids,
         bool add_prefix_space,
         int max_threads)
        : tok_info(encoded_vocab, vt, vs, stop_ids.empty() ? std::nullopt : std::optional<std::vector<int32_t>>(stop_ids), add_prefix_space),
          compiler(tok_info, std::max(1, max_threads), /*cache_enabled=*/true, /*max_memory_bytes=*/512LL * 1024LL * 1024LL),
          vocab_size(vs) {}
};

GrammarEngine::GrammarEngine(
    const std::vector<std::string>& encoded_vocab,
    VocabEncoding encoding,
    int vocab_size,
    const std::vector<int32_t>& stop_token_ids,
    bool add_prefix_space,
    int max_threads) {
    xgrammar::VocabType vt = xgrammar::VocabType::RAW;
    if (encoding == VocabEncoding::ByteLevel) vt = xgrammar::VocabType::BYTE_LEVEL;
    else if (encoding == VocabEncoding::ByteFallback) vt = xgrammar::VocabType::BYTE_FALLBACK;
    impl_ = std::make_unique<Impl>(encoded_vocab, vt, vocab_size, stop_token_ids, add_prefix_space, max_threads);
}

GrammarEngine::~GrammarEngine() = default;

bool GrammarEngine::available() { return true; }

int GrammarEngine::vocab_size() const { return impl_ ? impl_->vocab_size : 0; }

std::shared_ptr<RequestGrammarMatcher> GrammarEngine::compile_matcher(const GrammarConstraintSpec& spec) {
    if (!spec.active() || !impl_) return nullptr;

    try {
        std::lock_guard<std::mutex> lk(impl_->mu);

        if (spec.kind == GrammarConstraintSpec::Kind::JsonObject) {
            if (spec.allow_thinking_prefix) {
                Json js = Json::object();
                js["type"] = "json_schema";
                Json obj_schema = Json::object();
                obj_schema["type"] = "object";
                js["json_schema"] = std::move(obj_schema);
                Json stag = wrap_with_thinking_prefix(
                    std::move(js), true, spec.think_open_tag, spec.think_close_tag);
                auto cg = impl_->compiler.CompileStructuralTag(stag.dump());
                return std::make_shared<RequestGrammarMatcher>(
                    std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
            }
            // Enforce root JSON object (`{...}`) matching OpenAI `response_format: {"type":"json_object"}`
            auto cg = impl_->compiler.CompileJSONSchema(
                R"({"type":"object"})", /*any_whitespace=*/true, std::nullopt, std::nullopt, /*strict_mode=*/false);
            return std::make_shared<RequestGrammarMatcher>(
                std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
        }

        if (spec.kind == GrammarConstraintSpec::Kind::JsonSchema) {
            Json parsed = Json::parse(spec.payload);
            validate_json_schema(parsed);
            if (spec.allow_thinking_prefix) {
                // Validate schema through XGrammar's schema converter first so invalid regex/refs always fail cleanly
                (void)xgrammar::Grammar::FromJSONSchema(
                    spec.payload, /*any_whitespace=*/true, std::nullopt, std::nullopt, spec.strict_mode);
                Json js = Json::object();
                js["type"] = "json_schema";
                js["json_schema"] = std::move(parsed);
                Json stag = wrap_with_thinking_prefix(
                    std::move(js), true, spec.think_open_tag, spec.think_close_tag);
                auto cg = impl_->compiler.CompileStructuralTag(stag.dump());
                return std::make_shared<RequestGrammarMatcher>(
                    std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
            }
            auto cg = impl_->compiler.CompileJSONSchema(
                spec.payload, /*any_whitespace=*/true, std::nullopt, std::nullopt, spec.strict_mode);
            return std::make_shared<RequestGrammarMatcher>(
                std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
        }

        if (spec.kind == GrammarConstraintSpec::Kind::Regex) {
            if (spec.payload.empty()) {
                throw std::invalid_argument("Regex constraint pattern must not be empty");
            }
            if (spec.allow_thinking_prefix) {
                (void)xgrammar::Grammar::FromRegex(spec.payload);
                Json rx = Json::object();
                rx["type"] = "regex";
                rx["pattern"] = spec.payload;
                Json stag = wrap_with_thinking_prefix(
                    std::move(rx), true, spec.think_open_tag, spec.think_close_tag);
                auto cg = impl_->compiler.CompileStructuralTag(stag.dump());
                return std::make_shared<RequestGrammarMatcher>(
                    std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
            }
            auto cg = impl_->compiler.CompileRegex(spec.payload);
            return std::make_shared<RequestGrammarMatcher>(
                std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
        }

        if (spec.kind == GrammarConstraintSpec::Kind::Ebnf) {
            if (spec.payload.empty()) {
                throw std::invalid_argument("EBNF grammar string must not be empty");
            }
            if (spec.allow_thinking_prefix) {
                (void)xgrammar::Grammar::FromEBNF(spec.payload);
                Json gf = Json::object();
                gf["type"] = "grammar";
                gf["grammar"] = spec.payload;
                Json stag = wrap_with_thinking_prefix(
                    std::move(gf), true, spec.think_open_tag, spec.think_close_tag);
                auto cg = impl_->compiler.CompileStructuralTag(stag.dump());
                return std::make_shared<RequestGrammarMatcher>(
                    std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
            }
            auto cg = impl_->compiler.CompileGrammar(spec.payload);
            return std::make_shared<RequestGrammarMatcher>(
                std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
        }

        if (spec.kind == GrammarConstraintSpec::Kind::Choice) {
            if (spec.choices.empty()) {
                throw std::invalid_argument("`guided_choice` must be a non-empty array of strings");
            }
            Json elems = Json::array();
            for (const auto& c : spec.choices) {
                Json cs = Json::object();
                cs["type"] = "const_string";
                cs["value"] = c;
                elems.push_back(std::move(cs));
            }
            Json core;
            if (elems.size() == 1) {
                core = elems.as_array()[0];
            } else {
                core = Json::object();
                core["type"] = "or";
                core["elements"] = std::move(elems);
            }
            Json stag = wrap_with_thinking_prefix(
                std::move(core), spec.allow_thinking_prefix, spec.think_open_tag, spec.think_close_tag);
            auto cg = impl_->compiler.CompileStructuralTag(stag.dump());
            return std::make_shared<RequestGrammarMatcher>(
                std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
        }

        if (spec.kind == GrammarConstraintSpec::Kind::StructuralTag) {
            auto cg = impl_->compiler.CompileStructuralTag(spec.payload);
            return std::make_shared<RequestGrammarMatcher>(
                std::make_unique<RequestGrammarMatcher::Impl>(std::move(cg), impl_->vocab_size));
        }
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("Invalid grammar/schema constraint: ") + e.what());
    }
    return nullptr;
}

#else

struct RequestGrammarMatcher::Impl {};
RequestGrammarMatcher::RequestGrammarMatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
RequestGrammarMatcher::~RequestGrammarMatcher() = default;
RequestGrammarMatcher::RequestGrammarMatcher(RequestGrammarMatcher&&) noexcept = default;
RequestGrammarMatcher& RequestGrammarMatcher::operator=(RequestGrammarMatcher&&) noexcept = default;
bool RequestGrammarMatcher::fill_next_token_bitmask(std::vector<int32_t>&) { return false; }
bool RequestGrammarMatcher::apply_mask_inplace(float*, int) { return false; }
bool RequestGrammarMatcher::accept_token(int32_t) { return true; }
void RequestGrammarMatcher::rollback(int) {}
bool RequestGrammarMatcher::is_terminated() const { return false; }
int RequestGrammarMatcher::vocab_size() const { return 0; }
int RequestGrammarMatcher::bitmask_words() const { return 0; }

struct GrammarEngine::Impl { int vocab_size = 0; };
GrammarEngine::GrammarEngine(const std::vector<std::string>&, VocabEncoding, int vocab_size,
                             const std::vector<int32_t>&, bool, int)
    : impl_(std::make_unique<Impl>(Impl{vocab_size})) {}
GrammarEngine::~GrammarEngine() = default;
bool GrammarEngine::available() { return false; }
int GrammarEngine::vocab_size() const { return impl_ ? impl_->vocab_size : 0; }
std::shared_ptr<RequestGrammarMatcher> GrammarEngine::compile_matcher(const GrammarConstraintSpec& spec) {
    if (!spec.active()) return nullptr;
    throw std::invalid_argument("Structured outputs / grammar engine not enabled in this build");
}

#endif

}  // namespace laminar
