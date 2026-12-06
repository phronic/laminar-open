// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/grammar.hpp"
#include "laminar/core/scheduler.hpp"
#include "laminar/models/model_package.hpp"

#include <atomic>
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
namespace laminar {

/// Native C++20 epoll HTTP/1.1 + SSE server implementing the full OpenAI & vLLM/SGLang API:
/// - `GET  /health`, `GET|POST /health_generate`
/// - `GET  /metrics` (Prometheus text exposition incl. TTFT/ITL/E2E histograms)
/// - `GET  /v1/metrics.json`, `GET /v1/loads`, `GET /server_info`
/// - `GET  /v1/models`, `GET /v1/models/{id}`
/// - `POST /tokenize`, `POST /v1/tokenize`, `POST /detokenize`, `POST /v1/detokenize`
/// - `POST /flush_cache`, `POST /abort_request`
/// - `POST /v1/chat/completions` (streaming SSE + non-streaming, reasoning_content, tool_calls, structured outputs, multimodal)
/// - `POST /v1/completions` (single & multi-prompt array, streaming SSE + non-streaming)
/// - `POST /v1/audio/transcriptions` (multipart/form-data file upload)
class HttpServer {
public:
    HttpServer(const LaminarConfig& cfg, ModelPackage& model, LaminarScheduler& scheduler);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    /// Bind TCP socket, print ready banner, and serve until `stop()` is called.
    void run();

    /// Start server in a background thread (useful for tests); returns bound port.
    int start_async();

    /// Gracefully shut down listener socket.
    void stop();

private:
    struct HeaderView {
        std::string_view key;
        std::string_view val;
    };
    struct HttpRequest {
        std::string_view method;
        std::string_view path;
        std::string_view version;
        std::string_view body_view;
        std::array<HeaderView, 32> headers_inline{};
        size_t num_headers = 0;
        std::vector<HeaderView> headers_overflow;
        std::vector<std::pair<std::string, std::string>> merged_headers;
        std::string chunked_body;
        bool close_connection = true;

        static inline bool iequals_lower(std::string_view a, std::string_view lower_b) {
            if (a.size() != lower_b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                unsigned char c = static_cast<unsigned char>(a[i]);
                if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
                if (static_cast<char>(c) != lower_b[i]) return false;
            }
            return true;
        }
        std::string_view find_header(std::string_view lower_key) const {
            for (const auto& kv : merged_headers) {
                if (kv.first == lower_key) return kv.second;
            }
            for (size_t i = 0; i < num_headers; ++i) {
                if (iequals_lower(headers_inline[i].key, lower_key)) return headers_inline[i].val;
            }
            for (const auto& kv : headers_overflow) {
                if (iequals_lower(kv.key, lower_key)) return kv.val;
            }
            return {};
        }
        bool has_header(std::string_view lower_key) const {
            for (const auto& kv : merged_headers) {
                if (kv.first == lower_key) return true;
            }
            for (size_t i = 0; i < num_headers; ++i) {
                if (iequals_lower(headers_inline[i].key, lower_key)) return true;
            }
            for (const auto& kv : headers_overflow) {
                if (iequals_lower(kv.key, lower_key)) return true;
            }
            return false;
        }
        void reset() {
            method = {};
            path = {};
            version = {};
            body_view = {};
            num_headers = 0;
            if (!headers_overflow.empty()) headers_overflow.clear();
            if (!merged_headers.empty()) merged_headers.clear();
            if (chunked_body.capacity() > 65536) std::string{}.swap(chunked_body);
            else chunked_body.clear();
            close_connection = true;
        }
    };
    struct Response;
    struct Connection;
    struct Reactor;

    static constexpr int kSocketRecvTimeoutSec = 30;
    static constexpr int kSocketSendTimeoutSec = 30;
    static constexpr size_t kMaxHeaderBytes = 1024ULL * 1024;
    static constexpr size_t kMaxBodyBytes = 64ULL * 1024 * 1024;

    void start_reactors();
    void join_reactors();
    bool parse_headers(Response& response, HttpRequest& req, std::string_view headers);
    void dispatch(Connection& conn, int64_t now_sec);
    bool check_auth(const HttpRequest& req, Response& response, bool close_conn, std::string_view req_id);
    GrammarEngine* ensure_grammar_engine();
    std::shared_ptr<RequestGrammarMatcher> compile_grammar(GrammarEngine& engine, const GrammarConstraintSpec& spec);
    std::string render_prometheus_metrics();
    void handle_chat_completions(const HttpRequest& req, Response& response, bool& close_conn, std::string_view req_id, int64_t now_sec);
    void handle_completions(const HttpRequest& req, Response& response, bool& close_conn, std::string_view req_id, int64_t now_sec);
    void handle_audio_transcriptions(const HttpRequest& req, Response& response, bool& close_conn, std::string_view req_id);
    void handle_health_generate(const HttpRequest& req, Response& response, bool close_conn, std::string_view req_id);

    LaminarConfig cfg_;
    ModelPackage& model_;
    LaminarScheduler& scheduler_;
    std::mutex grammar_mu_;
    std::unique_ptr<GrammarEngine> grammar_engine_;
    std::mutex http_metrics_mu_;
    // Overflow bucket for uncommon status codes; hot status codes live lock-free in each Reactor.
    std::map<std::pair<std::string_view, int>, uint64_t> http_requests_;
    PromHistogram grammar_compile_hist_{0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30};
    PromHistogram get_loads_hist_{0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1};
    std::string system_fingerprint_;
    std::string resolved_model_name_;
    std::string bearer_auth_expected_;
    std::string default_rp_name_;
    std::string default_tp_name_;
    bool has_reasoning_parser_ = false;
    std::string health_json_;
    std::string health_http_pre_;
    std::string model_card_json_;
    std::string models_list_json_;
    std::string models_http_pre_;
    std::string server_info_json_;
    std::string server_info_http_pre_;
    std::string loads_json_prefix_;
    int listen_fd_ = -1;
    int bound_port_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<bool> blocking_run_{false};
    int shutdown_fd_ = -1;
    std::mutex lifecycle_mu_;
    std::vector<std::unique_ptr<Reactor>> reactors_;
    std::atomic<int> active_connections_{0};
};
}  // namespace laminar
