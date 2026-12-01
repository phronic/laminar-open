// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/json.hpp"
#include "laminar/core/types.hpp"

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
namespace laminar {

struct ReasoningParseResult {
    std::string reasoning_text;
    std::string normal_text;
};

struct ToolParseResult {
    std::string normal_text;
    std::vector<ParsedToolCall> tool_calls;
    std::vector<ToolCallDelta> tool_deltas;
};

/// Modular reasoning parser interface. Implement & register new model formats cleanly.
class ReasoningParser {
public:
    virtual ~ReasoningParser() = default;
    virtual ReasoningParseResult parse_delta(std::string_view delta) = 0;
    virtual ReasoningParseResult flush() = 0;
    virtual void reset() = 0;

    ReasoningParseResult parse_complete(std::string_view text) {
        reset();
        auto a = parse_delta(text);
        auto b = flush();
        return {a.reasoning_text + b.reasoning_text, a.normal_text + b.normal_text};
    }
};

/// Modular tool-call parser interface.
class ToolCallParser {
public:
    virtual ~ToolCallParser() = default;
    virtual ToolParseResult parse_complete(std::string_view text, const Json& tools) = 0;
    virtual ToolParseResult parse_delta(std::string_view delta, const Json& tools) = 0;
    virtual ToolParseResult flush(const Json& tools) = 0;
    virtual void reset() = 0;
};

/// Generic `<think>...</think>` streaming reasoning parser (MiMo-V2.6, Qwen3, DeepSeek-R1, GLM).
class ThinkTagReasoningParser final : public ReasoningParser {
public:
    explicit ThinkTagReasoningParser(
        std::string open_tag = "<think>",
        std::string close_tag = "</think>",
        bool in_reasoning_at_start = false,
        bool strip_leading_newlines_after_close = true);

    ReasoningParseResult parse_delta(std::string_view delta) override;
    ReasoningParseResult flush() override;
    void reset() override;

private:
    std::string open_tag_;
    std::string close_tag_;
    bool initial_in_reasoning_ = false;
    bool strip_after_close_ = true;

    bool in_reasoning_ = false;
    bool seen_any_close_ = false;
    bool after_close_strip_pending_ = false;
    std::string buf_;
};

/// Streaming XML + JSON tool-call parser (`<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
/// and `<tool_call>{"name":..., "arguments":...}</tool_call>`).
/// Default for MiMo-V2.6; also works as a generic XML/Hermes-JSON tool parser.
class XmlToolCallParser final : public ToolCallParser {
public:
    explicit XmlToolCallParser(bool allow_unknown_tools = true);

    ToolParseResult parse_complete(std::string_view text, const Json& tools) override;
    ToolParseResult parse_delta(std::string_view delta, const Json& tools) override;
    ToolParseResult flush(const Json& tools) override;
    void reset() override;

private:
    bool allow_unknown_tools_ = true;
    std::string buf_;
    int next_tool_index_ = 0;
};

/// Standalone Hermes/Qwen JSON-in-tag tool-call parser (`<tool_call>{"name": ..., "arguments": ...}</tool_call>`).
class HermesJsonToolCallParser final : public ToolCallParser {
public:
    explicit HermesJsonToolCallParser(
        std::string open_tag = "<tool_call>",
        std::string close_tag = "</tool_call>",
        bool allow_unknown_tools = true);

    ToolParseResult parse_complete(std::string_view text, const Json& tools) override;
    ToolParseResult parse_delta(std::string_view delta, const Json& tools) override;
    ToolParseResult flush(const Json& tools) override;
    void reset() override;

private:
    std::string open_tag_;
    std::string close_tag_;
    bool allow_unknown_tools_ = true;
    std::string buf_;
    int next_tool_index_ = 0;
};

/// Streaming DeepSeek-V4.1 DSML tool-call parser:
/// `<｜DSML｜ calls><｜DSML｜ invoke name="FN"><｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>`
/// Supports multiple invokes, self-closing `<｜DSML｜ invoke name="FN"/>`, JSON-body fallback, and bare invokes.
class DeepSeekV41DsmlToolCallParser final : public ToolCallParser {
public:
    explicit DeepSeekV41DsmlToolCallParser(bool allow_unknown_tools = true);

    ToolParseResult parse_complete(std::string_view text, const Json& tools) override;
    ToolParseResult parse_delta(std::string_view delta, const Json& tools) override;
    ToolParseResult flush(const Json& tools) override;
    void reset() override;

private:
    bool allow_unknown_tools_ = true;
    std::string buf_;
    int next_tool_index_ = 0;
};

/// Registry of named reasoning parsers (decoupled from model packages).
/// Model packages advertise their default parser name via `ModelPackage::default_reasoning_parser()`,
/// and users can override it via `--reasoning-parser <name>` (`none` disables parsing).
class ReasoningParserRegistry {
public:
    using Factory = std::function<std::unique_ptr<ReasoningParser>(bool enable_thinking)>;

    static ReasoningParserRegistry& instance();

    void register_parser(std::string name, Factory factory);
    bool has(std::string_view name) const;
    std::vector<std::string> list() const;
    std::unique_ptr<ReasoningParser> create(std::string_view name, bool enable_thinking) const;

private:
    struct Entry {
        std::string name;
        Factory factory;
    };
    std::vector<Entry> entries_;
};

/// Registry of named tool-call parsers (decoupled from model packages).
/// Model packages advertise their default parser name via `ModelPackage::default_tool_call_parser()`,
/// and users can override it via `--tool-call-parser <name>` (`none` disables parsing).
class ToolCallParserRegistry {
public:
    using Factory = std::function<std::unique_ptr<ToolCallParser>()>;

    static ToolCallParserRegistry& instance();

    void register_parser(std::string name, Factory factory);
    bool has(std::string_view name) const;
    std::vector<std::string> list() const;
    std::unique_ptr<ToolCallParser> create(std::string_view name) const;

private:
    struct Entry {
        std::string name;
        Factory factory;
    };
    std::vector<Entry> entries_;
};

/// Explicitly register all built-in reasoning & tool-call parsers (idempotent).
void register_builtin_parsers();
struct CombinedParseDelta {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
    std::vector<ToolCallDelta> tool_deltas;
};

/// Chains any ReasoningParser into any ToolCallParser for streaming or non-streaming responses.
class ChatResponseParser {
public:
    ChatResponseParser(
        std::unique_ptr<ReasoningParser> reasoning,
        std::unique_ptr<ToolCallParser> tool,
        bool parse_reasoning = true,
        bool parse_tools = true);

    void reset();
    CombinedParseDelta feed(std::string_view delta, const Json& tools);
    CombinedParseDelta flush(const Json& tools);
    CombinedParseDelta parse_complete(std::string_view text, const Json& tools);

private:
    std::unique_ptr<ReasoningParser> reasoning_;
    std::unique_ptr<ToolCallParser> tool_;
    bool parse_reasoning_ = true;
    bool parse_tools_ = true;
};

}  // namespace laminar
