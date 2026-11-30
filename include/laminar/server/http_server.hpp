// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/config.hpp"
#include "laminar/core/grammar.hpp"
#include "laminar/core/scheduler.hpp"
#include "laminar/models/model_package.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
namespace laminar {

/// Native C++20 multi-threaded POSIX HTTP/1.1 + SSE server implementing the full OpenAI API:
/// - `GET  /health`
/// - `GET  /metrics` (Prometheus text exposition)
/// - `GET  /v1/metrics.json`
/// - `GET  /v1/models`
/// - `POST /tokenize`, `POST /detokenize`
/// - `POST /v1/chat/completions` (streaming SSE + non-streaming, reasoning_content, tool_calls, multimodal)
/// - `POST /v1/completions` (streaming SSE + non-streaming)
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

    static constexpr int kSocketRecvTimeoutSec = 30;
    static constexpr int kSocketSendTimeoutSec = 30;
    static constexpr size_t kMaxHeaderBytes = 1024ULL * 1024;
    static constexpr size_t kMaxBodyBytes = 64ULL * 1024 * 1024;

    void accept_loop();
    void handle_client(int fd);
    bool read_http_request(int fd, HttpRequest& req, std::string& carry_buf, bool is_first_req);
    bool check_auth(const HttpRequest& req, int fd, bool close_conn);
    GrammarEngine* ensure_grammar_engine();
    void handle_chat_completions(const HttpRequest& req, int fd, bool& close_conn);
    void handle_completions(const HttpRequest& req, int fd, bool& close_conn);
    void handle_audio_transcriptions(const HttpRequest& req, int fd, bool& close_conn);
    LaminarConfig cfg_;
    ModelPackage& model_;
    LaminarScheduler& scheduler_;
    std::mutex grammar_mu_;
    std::unique_ptr<GrammarEngine> grammar_engine_;
    std::string system_fingerprint_;
    int listen_fd_ = -1;
    int bound_port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread accept_thread_;
};
}  // namespace laminar
