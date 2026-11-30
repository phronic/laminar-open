// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/json.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace laminar {

/// Grammar-constraint specification attached to a generation request.
/// Model-agnostic: supports OpenAI `response_format` (`json_object`, `json_schema`),
/// `guided_json`, `guided_regex`/`regex`, `guided_choice`, `guided_grammar`/`ebnf`,
/// `structural_tag`, and grammar-enforced `tool_choice` (`required` / named function / `auto`).
struct GrammarConstraintSpec {
    enum class Kind {
        None,
        JsonObject,
        JsonSchema,
        Regex,
        Ebnf,
        Choice,
        StructuralTag,
    };

    Kind kind = Kind::None;
    std::string payload;                    // Schema JSON, regex pattern, EBNF string, or structural-tag JSON
    std::vector<std::string> choices;       // Used when kind == Choice
    bool strict_mode = true;                // Passed to XGrammar JSON Schema converter
    bool allow_thinking_prefix = false;     // Wrap grammar with optional `<think>...</think>\n*` prefix
    std::string think_open_tag = "<think>";
    std::string think_close_tag = "</think>";

    bool active() const { return kind != Kind::None; }
};

/// Thread-safe per-request stateful grammar matcher (wraps XGrammar's NPDA `GrammarMatcher`).
/// Supports token masking, token acceptance, speculative rollback, and termination checks.
class RequestGrammarMatcher {
public:
    struct Impl;
    explicit RequestGrammarMatcher(std::unique_ptr<Impl> impl);
    ~RequestGrammarMatcher();

    RequestGrammarMatcher(const RequestGrammarMatcher&) = delete;
    RequestGrammarMatcher& operator=(const RequestGrammarMatcher&) = delete;
    RequestGrammarMatcher(RequestGrammarMatcher&&) noexcept;
    RequestGrammarMatcher& operator=(RequestGrammarMatcher&&) noexcept;

    /// Fill `bitmask_out` (size = bitmask_words() int32s, 1 bit per vocab token) with allowed tokens.
    /// Returns `true` if masking is needed (not all tokens allowed), `false` if unconstrained at this step.
    bool fill_next_token_bitmask(std::vector<int32_t>& bitmask_out);

    /// Apply current grammar bitmask directly to FP32 logits `[vocab_size]` in-place on CPU.
    /// Returns `true` if any tokens were masked out.
    bool apply_mask_inplace(float* logits, int vocab_size);

    /// Advance the matcher state by one accepted token ID. Returns `false` if rejected by grammar.
    bool accept_token(int32_t token_id);

    /// Rollback the last `num_tokens` accepted tokens (used during speculative verification).
    void rollback(int num_tokens);

    /// Returns true once the matcher has reached a terminal state (EOS accepted).
    bool is_terminated() const;

    int vocab_size() const;
    int bitmask_words() const;

private:
    std::unique_ptr<Impl> impl_;
};

/// Model-wide XGrammar compiler + compiled-grammar cache (thread-safe).
/// Constructed lazily once per `ModelPackage` tokenizer vocabulary.
class GrammarEngine {
public:
    enum class VocabEncoding {
        Raw,
        ByteFallback,
        ByteLevel,
    };

    GrammarEngine(
        const std::vector<std::string>& encoded_vocab,
        VocabEncoding encoding,
        int vocab_size,
        const std::vector<int32_t>& stop_token_ids,
        bool add_prefix_space = false,
        int max_threads = 8);
    ~GrammarEngine();

    GrammarEngine(const GrammarEngine&) = delete;
    GrammarEngine& operator=(const GrammarEngine&) = delete;

    /// Validate and compile a `GrammarConstraintSpec` into a fresh `RequestGrammarMatcher`.
    /// Throws `std::invalid_argument` with a descriptive message on invalid schema/regex/EBNF
    /// (suitable for returning HTTP 400 Bad Request BEFORE request admission!).
    std::shared_ptr<RequestGrammarMatcher> compile_matcher(const GrammarConstraintSpec& spec);

    /// Validate a JSON Schema strictly (checks structure, non-empty `enum`, valid `pattern` regex,
    /// `$ref`/`$defs` integrity, and valid JSON Schema types). Throws `std::invalid_argument` on error.
    static void validate_json_schema(const Json& schema);

    /// Build a `GrammarConstraintSpec` enforcing tool calls for `tool_choice` (`"required"` or specific
    /// function object `{"type":"function","function":{"name":...}}`) matching the parser format
    /// (`"mimo_xml"` / `"qwen_xml"` -> `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`,
    ///  `"hermes_json"` -> `<tool_call>{"name":..., "arguments":...}</tool_call>`).
    /// Throws `std::invalid_argument` if a requested named tool is not present in `tools`.
    static GrammarConstraintSpec build_tool_choice_constraint(
        const Json& tools,
        const Json& tool_choice,
        const std::string& tool_parser_name,
        bool parallel_tool_calls,
        bool allow_thinking_prefix,
        const std::string& think_open_tag = "<think>",
        const std::string& think_close_tag = "</think>");

    static bool available();

    int vocab_size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace laminar
