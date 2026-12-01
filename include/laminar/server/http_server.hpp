// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/grammar.hpp"
#include "laminar/core/scheduler.hpp"
#include "laminar/models/model_package.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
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

/// Native C++20 bounded-worker-pool POSIX HTTP/1.1 + SSE server implementing the full OpenAI & vLLM/SGLang API:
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
    struct HttpRequest {
        std::string method;
        std::string path;
        std::string version;
        std::unordered_map<std::string, std::string> headers;  // lowercase keys
        std::string body;
        bool close_connection = true;
    };
    struct Response;

    static constexpr int kSocketRecvTimeoutSec = 30;
    static constexpr int kSocketSendTimeoutSec = 30;
    static constexpr size_t kMaxHeaderBytes = 1024ULL * 1024;
    static constexpr size_t kMaxBodyBytes = 64ULL * 1024 * 1024;

    void accept_loop();
    void worker_loop();
    void handle_client(int fd);
    bool read_http_request(Response& response, HttpRequest& req, std::string& carry_buf, bool is_first_req);
    bool check_auth(const HttpRequest& req, Response& response, bool close_conn, const std::string& req_id);
    GrammarEngine* ensure_grammar_engine();
    std::shared_ptr<RequestGrammarMatcher> compile_grammar(GrammarEngine& engine, const GrammarConstraintSpec& spec);
    std::string render_prometheus_metrics();
    void handle_chat_completions(const HttpRequest& req, Response& response, bool& close_conn, const std::string& req_id);
    void handle_completions(const HttpRequest& req, Response& response, bool& close_conn, const std::string& req_id);
    void handle_audio_transcriptions(const HttpRequest& req, Response& response, bool& close_conn, const std::string& req_id);
    void handle_health_generate(const HttpRequest& req, Response& response, bool close_conn, const std::string& req_id);

    LaminarConfig cfg_;
    ModelPackage& model_;
    LaminarScheduler& scheduler_;
    std::mutex grammar_mu_;
    std::unique_ptr<GrammarEngine> grammar_engine_;
    std::mutex http_metrics_mu_;
    // Endpoint keys refer only to canonical route-name literals, never to request storage.
    std::map<std::pair<std::string_view, int>, uint64_t> http_requests_;
    PromHistogram grammar_compile_hist_{0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30};
    PromHistogram get_loads_hist_{0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1};
    std::string system_fingerprint_;
    int listen_fd_ = -1;
    int bound_port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread accept_thread_;
    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    std::deque<int> conn_queue_;
    std::vector<std::thread> workers_;
    std::atomic<int> active_connections_{0};
};
}  // namespace laminar
