// SPDX-License-Identifier: Apache-2.0
#include "laminar/server/http_server.hpp"

#include "laminar/core/json.hpp"
#include "laminar/media/media.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <limits>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
namespace laminar {

namespace {

std::string gen_id(const char* prefix) {
    static std::atomic<uint64_t> seq{1};
    uint64_t v = seq.fetch_add(1, std::memory_order_relaxed);
    uint64_t t = static_cast<uint64_t>(std::time(nullptr));
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%llx%08llx", prefix,
                  static_cast<unsigned long long>(t), static_cast<unsigned long long>(v));
    return std::string(buf);
}

std::string lower_str(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string trim_sv(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(b, e - b));
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

ssize_t recv_some(int fd, char* buf, size_t len) {
    while (true) {
        ssize_t n = ::recv(fd, buf, len, 0);
        if (n < 0 && errno == EINTR) continue;
        return n;
    }
}

bool header_has_token(std::string_view header_val, std::string_view token_lower) {
    size_t pos = 0;
    while (pos < header_val.size()) {
        size_t comma = header_val.find(',', pos);
        std::string_view part = (comma == std::string_view::npos)
                                    ? header_val.substr(pos)
                                    : header_val.substr(pos, comma - pos);
        if (lower_str(trim_sv(part)) == token_lower) return true;
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return false;
}

bool parse_strict_size_t(std::string_view sv, size_t& out) {
    std::string trimmed = trim_sv(sv);
    if (trimmed.empty()) return false;
    size_t val = 0;
    for (char c : trimmed) {
        if (c < '0' || c > '9') return false;
        size_t d = static_cast<size_t>(c - '0');
        if (val > (std::numeric_limits<size_t>::max() - d) / 10) return false;
        val = val * 10 + d;
    }
    out = val;
    return true;
}

bool send_chunk(int fd, std::string_view data) {
    char hdr[32];
    int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", data.size());
    if (!send_all(fd, hdr, static_cast<size_t>(hlen))) return false;
    if (!data.empty() && !send_all(fd, data.data(), data.size())) return false;
    return send_all(fd, "\r\n", 2);
}

void send_http_response(
    int fd, int status, const char* status_text, const char* content_type,
    const std::string& body, bool close_conn = true) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: " << (close_conn ? "close" : "keep-alive") << "\r\n";
    if (!close_conn) {
        oss << "Keep-Alive: timeout=30\r\n";
    }
    oss << "\r\n";
    std::string hdr = oss.str();
    (void)send_all(fd, hdr.data(), hdr.size());
    if (!body.empty()) (void)send_all(fd, body.data(), body.size());
}

void send_json(int fd, int status, const char* status_text, const Json& body, bool close_conn = true) {
    send_http_response(fd, status, status_text, "application/json", body.dump(), close_conn);
}

void send_error(int fd, int status, const char* status_text, const std::string& msg, bool close_conn = true) {
    Json err = Json::object();
    Json inner = Json::object();
    inner["message"] = msg;
    inner["type"] = "invalid_request_error";
    err["error"] = std::move(inner);
    send_json(fd, status, status_text, err, close_conn);
}

bool start_sse_response(int fd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, hdr, std::strlen(hdr));
}

bool send_sse_data(int fd, const std::string& payload) {
    std::string frame = "data: " + payload + "\n\n";
    return send_chunk(fd, frame);
}

void finish_sse_response(int fd) {
    (void)send_sse_data(fd, "[DONE]");
    (void)send_all(fd, "0\r\n\r\n", 5);
}

/// Parse multipart/form-data parts (used by `/v1/audio/transcriptions`).
struct MultipartPart {
    std::string name;
    std::string filename;
    std::string content_type;
    std::string data;
};

std::vector<MultipartPart> parse_multipart(const std::string& content_type, const std::string& body) {
    std::vector<MultipartPart> parts;
    std::string ct_low = lower_str(content_type);
    size_t bp = ct_low.find("boundary=");
    if (bp == std::string::npos) return parts;
    std::string boundary = content_type.substr(bp + 9);
    if (!boundary.empty() && boundary.front() == '"') {
        size_t q = boundary.find('"', 1);
        boundary = (q != std::string::npos) ? boundary.substr(1, q - 1) : boundary.substr(1);
    } else {
        size_t sc = boundary.find(';');
        if (sc != std::string::npos) boundary.resize(sc);
    }
    boundary = trim_sv(boundary);
    if (boundary.empty()) return parts;
    std::string delim = "--" + boundary;
    size_t pos = body.find(delim);
    while (pos != std::string::npos) {
        pos += delim.size();
        if (pos + 2 <= body.size() && body[pos] == '-' && body[pos + 1] == '-') break;
        if (pos + 2 <= body.size() && body[pos] == '\r' && body[pos + 1] == '\n') pos += 2;
        size_t next = body.find(delim, pos);
        if (next == std::string::npos) break;
        size_t part_end = next;
        if (part_end >= 2 && body[part_end - 2] == '\r' && body[part_end - 1] == '\n') part_end -= 2;

        size_t hdr_end = body.find("\r\n\r\n", pos);
        if (hdr_end != std::string::npos && hdr_end < part_end) {
            std::string hdrs = body.substr(pos, hdr_end - pos);
            MultipartPart p;
            p.data = body.substr(hdr_end + 4, part_end - (hdr_end + 4));
            if (size_t np = hdrs.find("name=\""); np != std::string::npos) {
                size_t ne = hdrs.find('"', np + 6);
                if (ne != std::string::npos) p.name = hdrs.substr(np + 6, ne - (np + 6));
            }
            if (size_t fp = hdrs.find("filename=\""); fp != std::string::npos) {
                size_t fe = hdrs.find('"', fp + 10);
                if (fe != std::string::npos) p.filename = hdrs.substr(fp + 10, fe - (fp + 10));
            }
            parts.push_back(std::move(p));
        }
        pos = next;
    }
    return parts;
}

SamplingParams parse_sampling_params(const Json& body) {
    SamplingParams sp;
    if (body.contains("temperature") && !body.at("temperature").is_null()) {
        if (!body.at("temperature").is_number()) {
            throw std::invalid_argument("`temperature` must be a number");
        }
        double t = body.at("temperature").as_double(0.7);
        if (!std::isfinite(t) || t < 0.0) {
            throw std::invalid_argument("`temperature` must be a finite non-negative number");
        }
        sp.temperature = static_cast<float>(t);
    }
    if (body.contains("top_p") && !body.at("top_p").is_null()) {
        if (!body.at("top_p").is_number()) {
            throw std::invalid_argument("`top_p` must be a number");
        }
        double tp = body.at("top_p").as_double(0.95);
        if (!std::isfinite(tp) || tp <= 0.0 || tp > 1.0) {
            throw std::invalid_argument("`top_p` must be in (0, 1]");
        }
        sp.top_p = static_cast<float>(tp);
    }
    if (body.contains("top_k") && !body.at("top_k").is_null()) {
        if (!body.at("top_k").is_number()) {
            throw std::invalid_argument("`top_k` must be an integer");
        }
        sp.top_k = static_cast<int>(body.at("top_k").as_int(-1));
    }
    if (body.contains("min_p") && !body.at("min_p").is_null()) {
        if (!body.at("min_p").is_number()) {
            throw std::invalid_argument("`min_p` must be a number");
        }
        double mp = body.at("min_p").as_double(0.0);
        if (!std::isfinite(mp) || mp < 0.0 || mp > 1.0) {
            throw std::invalid_argument("`min_p` must be in [0, 1]");
        }
        sp.min_p = static_cast<float>(mp);
    }
    if (body.contains("max_completion_tokens") && !body.at("max_completion_tokens").is_null()) {
        if (!body.at("max_completion_tokens").is_number()) {
            throw std::invalid_argument("`max_completion_tokens` must be an integer");
        }
        int64_t mt = body.at("max_completion_tokens").as_int(1024);
        if (mt < 1) throw std::invalid_argument("`max_completion_tokens` must be >= 1");
        sp.max_tokens = static_cast<int>(std::min<int64_t>(mt, 1048576));
    } else if (body.contains("max_tokens") && !body.at("max_tokens").is_null()) {
        if (!body.at("max_tokens").is_number()) {
            throw std::invalid_argument("`max_tokens` must be an integer");
        }
        int64_t mt = body.at("max_tokens").as_int(1024);
        if (mt < 1) throw std::invalid_argument("`max_tokens` must be >= 1");
        sp.max_tokens = static_cast<int>(std::min<int64_t>(mt, 1048576));
    }
    if (body.contains("repetition_penalty") && !body.at("repetition_penalty").is_null()) {
        double rp = body.at("repetition_penalty").as_double(1.0);
        if (!std::isfinite(rp) || rp <= 0.0) {
            throw std::invalid_argument("`repetition_penalty` must be > 0");
        }
        sp.repetition_penalty = static_cast<float>(rp);
    }
    if (body.contains("presence_penalty") && !body.at("presence_penalty").is_null()) {
        sp.presence_penalty = static_cast<float>(body.at("presence_penalty").as_double(0.0));
    }
    if (body.contains("frequency_penalty") && !body.at("frequency_penalty").is_null()) {
        sp.frequency_penalty = static_cast<float>(body.at("frequency_penalty").as_double(0.0));
    }
    if (body.contains("ignore_eos") && body.at("ignore_eos").is_bool()) {
        sp.ignore_eos = body.at("ignore_eos").as_bool(false);
    }
    if (body.contains("skip_special_tokens") && body.at("skip_special_tokens").is_bool()) {
        sp.skip_special_tokens = body.at("skip_special_tokens").as_bool(true);
    }
    if (body.contains("seed") && body.at("seed").is_number()) {
        sp.seed = static_cast<uint64_t>(body.at("seed").as_int());
    }

    if (body.contains("stop") && !body.at("stop").is_null()) {
        const Json& st = body.at("stop");
        if (st.is_string()) {
            if (!st.as_string().empty()) sp.stop.push_back(st.as_string());
        } else if (st.is_array()) {
            for (const auto& s : st.as_array()) {
                if (s.is_string() && !s.as_string().empty()) sp.stop.push_back(s.as_string());
            }
        } else {
            throw std::invalid_argument("`stop` must be a string, array of strings, or null");
        }
    }
    if (body.contains("stop_token_ids") && !body.at("stop_token_ids").is_null()) {
        if (!body.at("stop_token_ids").is_array()) {
            throw std::invalid_argument("`stop_token_ids` must be an array of integers");
        }
        for (const auto& s : body.at("stop_token_ids").as_array()) {
            if (!s.is_number()) throw std::invalid_argument("`stop_token_ids` elements must be integers");
            sp.stop_token_ids.push_back(static_cast<int32_t>(s.as_int()));
        }
    }
    if (body.contains("enable_thinking") && body.at("enable_thinking").is_bool()) {
        sp.enable_thinking = body.at("enable_thinking").as_bool(true);
    } else if (body.contains("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
        const Json& ctk = body.at("chat_template_kwargs");
        if (ctk.contains("enable_thinking") && ctk.at("enable_thinking").is_bool()) {
            sp.enable_thinking = ctk.at("enable_thinking").as_bool(true);
        }
    }
    return sp;
}

std::string resolve_request_model_name(const Json& body, const std::string& fallback) {
    if (body.contains("model") && body.at("model").is_string() && !body.at("model").as_string().empty()) {
        return body.at("model").as_string();
    }
    return fallback;
}

constexpr auto kMinSseEmitInterval = std::chrono::milliseconds(10);  // 100 events/s max, 0 min

Json make_usage_json(int prompt_tokens, int completion_tokens, int cached_tokens) {
    Json pd = Json::object();
    pd["cached_tokens"] = cached_tokens;
    Json usage = Json::object();
    usage["prompt_tokens"] = prompt_tokens;
    usage["completion_tokens"] = completion_tokens;
    usage["total_tokens"] = prompt_tokens + completion_tokens;
    usage["prompt_tokens_details"] = std::move(pd);
    return usage;
}

void merge_output_delta(EngineOutputDelta& dst, EngineOutputDelta&& src) {
    if (dst.request_id.empty()) dst.request_id = std::move(src.request_id);
    if (!src.new_token_ids.empty()) {
        dst.new_token_ids.insert(dst.new_token_ids.end(), src.new_token_ids.begin(), src.new_token_ids.end());
    }
    if (!src.text.empty()) dst.text += src.text;
    if (!src.reasoning_content.empty()) dst.reasoning_content += src.reasoning_content;
    for (auto& tc : src.tool_calls) {
        if (!dst.tool_calls.empty() && dst.tool_calls.back().index == tc.index) {
            auto& back = dst.tool_calls.back();
            if (back.id.empty() && !tc.id.empty()) back.id = std::move(tc.id);
            if (!tc.name.empty()) back.name += tc.name;
            if (!tc.arguments.empty()) back.arguments += tc.arguments;
        } else {
            dst.tool_calls.push_back(std::move(tc));
        }
    }
    if (src.finish_reason != FinishReason::None) dst.finish_reason = src.finish_reason;
    if (src.prompt_tokens > 0) dst.prompt_tokens = src.prompt_tokens;
    if (src.completion_tokens > dst.completion_tokens) dst.completion_tokens = src.completion_tokens;
    if (src.cached_tokens > 0) dst.cached_tokens = src.cached_tokens;
    if (src.accepted_spec_tokens > dst.accepted_spec_tokens) dst.accepted_spec_tokens = src.accepted_spec_tokens;
    if (src.spec_steps > dst.spec_steps) dst.spec_steps = src.spec_steps;
    if (src.ttft_ms > 0.0) dst.ttft_ms = src.ttft_ms;
    if (src.decode_ms > 0.0) dst.decode_ms = src.decode_ms;
}

/// Thread-safe channel connecting scheduler worker thread to HTTP handler thread, with delta coalescing.
struct DeltaChannel {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<EngineOutputDelta, bool>> q;
    bool closed = false;

    void push(const EngineOutputDelta& d, bool done) {
        {
            std::lock_guard<std::mutex> lk(mu);
            q.emplace_back(d, done);
            if (done) closed = true;
        }
        cv.notify_one();
    }

    /// Drain and merge all currently queued items into `acc` without blocking.
    bool drain_now(EngineOutputDelta& acc, bool& done) {
        std::lock_guard<std::mutex> lk(mu);
        bool got = false;
        while (!q.empty()) {
            auto item = std::move(q.front());
            q.pop_front();
            merge_output_delta(acc, std::move(item.first));
            if (item.second) done = true;
            got = true;
        }
        if (closed) done = true;
        return got;
    }

    /// Wait up to `timeout_ms` for at least one item, then drain and merge ALL queued items into `acc`.
    /// Returns: 1 = merged >=1 item, 0 = timed out, -1 = closed & empty.
    int pop_merged_for(EngineOutputDelta& acc, bool& done, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty() || closed; })) {
            return 0;
        }
        if (q.empty()) {
            done = true;
            return -1;
        }
        while (!q.empty()) {
            auto item = std::move(q.front());
            q.pop_front();
            merge_output_delta(acc, std::move(item.first));
            if (item.second) done = true;
        }
        if (closed) done = true;
        return 1;
    }

    /// Coalesce incoming deltas until `deadline` or until the stream closes, merging all of them into `acc`.
    void coalesce_until(EngineOutputDelta& acc, bool& done, std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(mu);
        while (!done) {
            while (!q.empty()) {
                auto item = std::move(q.front());
                q.pop_front();
                merge_output_delta(acc, std::move(item.first));
                if (item.second) done = true;
            }
            if (closed) {
                done = true;
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) break;
            cv.wait_until(lk, deadline, [&]() { return !q.empty() || closed; });
        }
    }

    /// Wait up to `timeout_ms` for an item (non-streaming helper). Returns: 1 = popped, 0 = timeout, -1 = closed.
    int pop_for(EngineOutputDelta& out, bool& done, int timeout_ms) {
        out = EngineOutputDelta{};
        return pop_merged_for(out, done, timeout_ms);
    }
};

bool is_client_disconnected(int fd) {
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLRDHUP;
    int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL | POLLRDHUP)) return true;
    if (pfd.revents & POLLIN) {
        char c = 0;
        ssize_t n = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

}  // namespace

HttpServer::HttpServer(const LaminarConfig& cfg, ModelPackage& model, LaminarScheduler& scheduler)
    : cfg_(cfg), model_(model), scheduler_(scheduler) {}

HttpServer::~HttpServer() { stop(); }

int HttpServer::start_async() {
    ::signal(SIGPIPE, SIG_IGN);
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) throw std::runtime_error("socket() failed");
    int opt = 1;
    (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (cfg_.host == "0.0.0.0" || cfg_.host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        ::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);
    }
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("bind() failed on " + cfg_.host + ":" + std::to_string(cfg_.port));
    }
    socklen_t alen = sizeof(addr);
    ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen);
    bound_port_ = ntohs(addr.sin_port);

    if (::listen(listen_fd_, 1024) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("listen() failed");
    }

    stop_.store(false);
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    std::fprintf(stderr, "[laminar] Native C++20 HTTP/SSE server listening on http://%s:%d\n",
                 cfg_.host.c_str(), bound_port_);
    std::fflush(stderr);
    return bound_port_;
}

void HttpServer::run() {
    start_async();
    if (accept_thread_.joinable()) accept_thread_.join();
}

void HttpServer::stop() {
    stop_.store(true);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) accept_thread_.join();
}

void HttpServer::accept_loop() {
    while (!stop_.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) {
            if (stop_.load()) break;
            continue;
        }
        int one = 1;
        (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        timeval rtv{};
        rtv.tv_sec = kSocketRecvTimeoutSec;
        rtv.tv_usec = 0;
        (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
        timeval stv{};
        stv.tv_sec = kSocketSendTimeoutSec;
        stv.tv_usec = 0;
        (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
        std::thread([this, cfd]() {
            this->handle_client(cfd);
            ::close(cfd);
        }).detach();
    }
}

bool HttpServer::check_auth(const HttpRequest& req, int fd, bool close_conn) {
    if (cfg_.api_key.empty()) return true;
    auto it = req.headers.find("authorization");
    if (it == req.headers.end() || it->second != ("Bearer " + cfg_.api_key)) {
        send_error(fd, 401, "Unauthorized", "Invalid or missing Bearer API key", close_conn);
        return false;
    }
    return true;
}

bool HttpServer::read_http_request(int fd, HttpRequest& req, std::string& carry_buf, bool is_first_req) {
    req = HttpRequest{};
    char buf[16384];
    size_t hdr_end = carry_buf.find("\r\n\r\n");
    while (hdr_end == std::string::npos) {
        if (carry_buf.size() > kMaxHeaderBytes) {
            send_error(fd, 431, "Request Header Fields Too Large", "HTTP header exceeds 1 MiB limit", true);
            return false;
        }
        ssize_t n = recv_some(fd, buf, sizeof(buf));
        if (n <= 0) {
            (void)is_first_req;
            return false;
        }
        carry_buf.append(buf, static_cast<size_t>(n));
        hdr_end = carry_buf.find("\r\n\r\n");
    }
    if (hdr_end > kMaxHeaderBytes) {
        send_error(fd, 431, "Request Header Fields Too Large", "HTTP header exceeds 1 MiB limit", true);
        return false;
    }

    std::string_view hdr_view(carry_buf.data(), hdr_end);
    size_t line_end = hdr_view.find("\r\n");
    std::string_view req_line = hdr_view.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 || sp2 <= sp1 + 1) {
        send_error(fd, 400, "Bad Request", "Malformed HTTP request line", true);
        return false;
    }
    req.method = std::string(req_line.substr(0, sp1));
    req.path = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    req.version = trim_sv(req_line.substr(sp2 + 1));
    if (size_t q = req.path.find('?'); q != std::string::npos) req.path.resize(q);

    size_t pos = (line_end != std::string_view::npos) ? (line_end + 2) : hdr_view.size();
    while (pos < hdr_view.size()) {
        size_t nxt = hdr_view.find("\r\n", pos);
        std::string_view line = (nxt == std::string_view::npos)
                                    ? hdr_view.substr(pos)
                                    : hdr_view.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string_view::npos) {
            std::string key = lower_str(trim_sv(line.substr(0, col)));
            std::string val = trim_sv(line.substr(col + 1));
            auto it = req.headers.find(key);
            if (it == req.headers.end()) {
                req.headers.emplace(std::move(key), std::move(val));
            } else {
                it->second += ", " + val;
            }
        }
        if (nxt == std::string_view::npos) break;
        pos = nxt + 2;
    }

    // Honor HTTP/1.1 keep-alive vs HTTP/1.0 close semantics
    bool is_http11 = (req.version == "HTTP/1.1");
    if (auto cit = req.headers.find("connection"); cit != req.headers.end()) {
        if (header_has_token(cit->second, "close")) {
            req.close_connection = true;
        } else if (header_has_token(cit->second, "keep-alive")) {
            req.close_connection = false;
        } else {
            req.close_connection = !is_http11;
        }
    } else {
        req.close_connection = !is_http11;
    }

    carry_buf.erase(0, hdr_end + 4);

    // Honor Expect: 100-continue before blocking on request body
    if (auto eit = req.headers.find("expect"); eit != req.headers.end()) {
        if (lower_str(eit->second).find("100-continue") != std::string::npos) {
            static constexpr char k100[] = "HTTP/1.1 100 Continue\r\n\r\n";
            if (!send_all(fd, k100, sizeof(k100) - 1)) return false;
        }
    }

    // Support Transfer-Encoding: chunked in addition to Content-Length
    bool is_chunked = false;
    if (auto teit = req.headers.find("transfer-encoding"); teit != req.headers.end()) {
        if (header_has_token(teit->second, "chunked")) {
            is_chunked = true;
        } else {
            send_error(fd, 501, "Not Implemented", "Unsupported Transfer-Encoding: " + teit->second, true);
            return false;
        }
    }

    if (is_chunked) {
        req.body.clear();
        while (true) {
            size_t crlf = carry_buf.find("\r\n");
            while (crlf == std::string::npos) {
                if (carry_buf.size() > 1024) {
                    send_error(fd, 400, "Bad Request", "Malformed chunked transfer header", true);
                    return false;
                }
                ssize_t n = recv_some(fd, buf, sizeof(buf));
                if (n <= 0) return false;
                carry_buf.append(buf, static_cast<size_t>(n));
                crlf = carry_buf.find("\r\n");
            }
            std::string_view size_line(carry_buf.data(), crlf);
            if (size_t semi = size_line.find(';'); semi != std::string_view::npos) {
                size_line = size_line.substr(0, semi);
            }
            std::string hex_str = trim_sv(size_line);
            if (hex_str.empty()) {
                send_error(fd, 400, "Bad Request", "Empty chunk size", true);
                return false;
            }
            char* endp = nullptr;
            errno = 0;
            unsigned long long chunk_sz = std::strtoull(hex_str.c_str(), &endp, 16);
            if (errno != 0 || endp != hex_str.c_str() + hex_str.size()) {
                send_error(fd, 400, "Bad Request", "Invalid hex chunk size", true);
                return false;
            }
            carry_buf.erase(0, crlf + 2);
            if (chunk_sz == 0) {
                while (true) {
                    size_t tr = carry_buf.find("\r\n");
                    while (tr == std::string::npos) {
                        if (carry_buf.size() > kMaxHeaderBytes) {
                            send_error(fd, 400, "Bad Request", "Malformed chunked trailer", true);
                            return false;
                        }
                        ssize_t n = recv_some(fd, buf, sizeof(buf));
                        if (n <= 0) return false;
                        carry_buf.append(buf, static_cast<size_t>(n));
                        tr = carry_buf.find("\r\n");
                    }
                    carry_buf.erase(0, tr + 2);
                    if (tr == 0) break;
                }
                break;
            }
            if (chunk_sz > kMaxBodyBytes || req.body.size() > kMaxBodyBytes - static_cast<size_t>(chunk_sz)) {
                send_error(fd, 413, "Payload Too Large", "Request body exceeds 64 MiB limit", true);
                return false;
            }
            size_t need = static_cast<size_t>(chunk_sz) + 2;
            while (carry_buf.size() < need) {
                ssize_t n = recv_some(fd, buf, sizeof(buf));
                if (n <= 0) return false;
                carry_buf.append(buf, static_cast<size_t>(n));
            }
            if (carry_buf[static_cast<size_t>(chunk_sz)] != '\r' ||
                carry_buf[static_cast<size_t>(chunk_sz) + 1] != '\n') {
                send_error(fd, 400, "Bad Request", "Missing CRLF after chunk payload", true);
                return false;
            }
            req.body.append(carry_buf.data(), static_cast<size_t>(chunk_sz));
            carry_buf.erase(0, need);
        }
        return true;
    }

    size_t content_len = 0;
    if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
        if (!parse_strict_size_t(it->second, content_len)) {
            send_error(fd, 400, "Bad Request", "Invalid Content-Length header", true);
            return false;
        }
    }
    if (content_len > kMaxBodyBytes) {
        send_error(fd, 413, "Payload Too Large", "Request body exceeds 64 MiB limit", true);
        return false;
    }

    while (carry_buf.size() < content_len) {
        ssize_t n = recv_some(fd, buf, sizeof(buf));
        if (n <= 0) return false;
        carry_buf.append(buf, static_cast<size_t>(n));
    }
    req.body.assign(carry_buf.data(), content_len);
    carry_buf.erase(0, content_len);
    return true;
}

void HttpServer::handle_client(int fd) {
    std::string carry_buf;
    carry_buf.reserve(8192);
    bool is_first_req = true;

    while (!stop_.load()) {
        HttpRequest req;
        if (!read_http_request(fd, req, carry_buf, is_first_req)) return;
        is_first_req = false;
        bool close_conn = req.close_connection || stop_.load();

        if (req.method == "OPTIONS") {
            send_http_response(fd, 204, "No Content", "text/plain", "", close_conn);
            if (close_conn) return;
            continue;
        }

        try {
            if (req.method == "GET" && req.path == "/health") {
                Json j = Json::object();
                j["status"] = "ok";
                j["model"] = cfg_.resolved_model_name();
                j["runtime"] = model_.runtime_info();
                send_json(fd, 200, "OK", j, close_conn);
                if (close_conn) return;
                continue;
            }
            if (req.method == "GET" && req.path == "/metrics") {
                Json m = scheduler_.snapshot_metrics();
                const Json& kv = m.at("kv_cache");
                const Json& cpu = kv.at("cpu_cache");
                const Json& st = kv.at("state_cache");
                std::ostringstream oss;
                oss << "# HELP laminar_requests_total Total inference requests submitted\n"
                    << "# TYPE laminar_requests_total counter\n"
                    << "laminar_requests_total " << m.at("requests_total").as_int() << "\n"
                    << "laminar_requests_completed " << m.at("requests_completed").as_int() << "\n"
                    << "laminar_requests_aborted " << m.at("requests_aborted").as_int() << "\n"
                    << "laminar_prompt_tokens_total " << m.at("prompt_tokens_total").as_int() << "\n"
                    << "laminar_cached_prompt_tokens_total " << m.at("cached_prompt_tokens_total").as_int() << "\n"
                    << "laminar_completion_tokens_total " << m.at("completion_tokens_total").as_int() << "\n"
                    << "laminar_aql_burst_steps_total " << m.at("aql_burst_steps_total").as_int() << "\n"
                    << "laminar_spec_accepted_tokens_total " << m.at("spec_accepted_tokens_total").as_int() << "\n"
                    << "laminar_spec_avg_accept_len " << m.at("avg_accept_len").as_double() << "\n"
                    << "laminar_prefill_chunks_total " << m.at("prefill_chunks_total").as_int() << "\n"
                    << "laminar_preemptions_total " << m.at("preemptions_total").as_int() << "\n"
                    << "laminar_piggyback_steps_total " << m.at("piggyback_steps_total").as_int() << "\n"
                    << "laminar_piggyback_prefill_tokens_total " << m.at("piggyback_prefill_tokens_total").as_int() << "\n"
                    << "laminar_last_decode_step_ms " << m.at("last_decode_step_ms").as_double() << "\n"
                    << "laminar_kv_free_slots " << kv.at("free_slots").as_int() << "\n"
                    << "laminar_kv_active_slots " << kv.at("active_slots").as_int() << "\n"
                    << "laminar_kv_evictable_slots " << kv.at("cached_evictable_slots").as_int() << "\n"
                    << "laminar_kv_prefix_hit_rate " << kv.at("prefix_hit_rate").as_double() << "\n"
                    << "laminar_cpu_kv_used_slots " << cpu.at("used_host_slots").as_int() << "\n"
                    << "laminar_cpu_kv_total_slots " << cpu.at("total_host_slots").as_int() << "\n"
                    << "laminar_cpu_kv_write_through_tokens_total " << cpu.at("write_through_tokens").as_int() << "\n"
                    << "laminar_cpu_kv_write_back_demoted_tokens_total " << cpu.at("write_back_demoted_tokens").as_int() << "\n"
                    << "laminar_cpu_kv_load_back_tokens_total " << cpu.at("load_back_tokens").as_int() << "\n"
                    << "laminar_state_gpu_cached_checkpoints " << st.at("gpu_cached_checkpoints").as_int() << "\n"
                    << "laminar_state_cpu_cached_checkpoints " << st.at("cpu_cached_checkpoints").as_int() << "\n"
                    << "laminar_state_gpu_checkpoint_hits_total " << st.at("gpu_checkpoint_hits").as_int() << "\n"
                    << "laminar_state_cpu_checkpoint_hits_total " << st.at("cpu_checkpoint_hits").as_int() << "\n";
                send_http_response(fd, 200, "OK", "text/plain; version=0.0.4", oss.str(), close_conn);
                if (close_conn) return;
                continue;
            }
            if (!check_auth(req, fd, close_conn)) {
                if (close_conn) return;
                continue;
            }

            if (req.method == "GET" && req.path == "/v1/metrics.json") {
                Json j = Json::object();
                j["runtime"] = model_.runtime_info();
                j["scheduler"] = scheduler_.snapshot_metrics();
                send_json(fd, 200, "OK", j, close_conn);
                if (close_conn) return;
                continue;
            }
            if (req.method == "GET" && req.path == "/v1/models") {
                const std::string rp_name =
                    cfg_.reasoning_parser.empty() ? model_.default_reasoning_parser() : cfg_.reasoning_parser;
                const std::string tp_name =
                    cfg_.tool_call_parser.empty() ? model_.default_tool_call_parser() : cfg_.tool_call_parser;
                Json cap = Json::object();
                cap["chat_completions"] = true;
                cap["completions"] = true;
                cap["reasoning"] = (!rp_name.empty() && rp_name != "none");
                cap["tool_calling"] = (!tp_name.empty() && tp_name != "none");
                cap["vision"] = model_.supports_vision();
                cap["audio"] = model_.supports_audio();
                cap["video"] = model_.supports_vision();
                cap["speculative"] = model_.supports_speculative();
                Json parsers = Json::object();
                parsers["reasoning"] = rp_name.empty() ? "none" : rp_name;
                parsers["tool_call"] = tp_name.empty() ? "none" : tp_name;
                Json card = Json::object();
                card["id"] = cfg_.resolved_model_name();
                card["object"] = "model";
                card["created"] = static_cast<int64_t>(std::time(nullptr));
                card["owned_by"] = "laminar";
                card["max_model_len"] = cfg_.max_seq_len;
                card["capabilities"] = std::move(cap);
                card["parsers"] = std::move(parsers);
                Json resp = Json::object();
                resp["object"] = "list";
                resp["data"] = Json::array();
                resp["data"].push_back(std::move(card));
                send_json(fd, 200, "OK", resp, close_conn);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/tokenize") {
                Json j = Json::parse(req.body);
                if (!j.is_object()) {
                    send_error(fd, 400, "Bad Request", "Request body must be a JSON object", close_conn);
                    if (close_conn) return;
                    continue;
                }
                std::vector<int32_t> ids;
                if (j.contains("messages")) {
                    const Json& msgs = j.at("messages");
                    if (!msgs.is_array() || msgs.empty()) {
                        send_error(fd, 400, "Bad Request", "`messages` must be a non-empty array", close_conn);
                        if (close_conn) return;
                        continue;
                    }
                    Json tools = Json::array();
                    if (j.contains("tools") && !j.at("tools").is_null()) {
                        if (!j.at("tools").is_array()) {
                            send_error(fd, 400, "Bad Request", "`tools` must be an array", close_conn);
                            if (close_conn) return;
                            continue;
                        }
                        tools = j.at("tools");
                    }
                    bool enable_thinking = true;
                    if (j.contains("enable_thinking") && j.at("enable_thinking").is_bool()) {
                        enable_thinking = j.at("enable_thinking").as_bool(true);
                    }
                    bool add_gen_prompt = true;
                    if (j.contains("add_generation_prompt") && j.at("add_generation_prompt").is_bool()) {
                        add_gen_prompt = j.at("add_generation_prompt").as_bool(true);
                    }
                    auto prep = model_.prepare_chat_inputs(msgs, tools, enable_thinking, add_gen_prompt);
                    ids = std::move(prep.prompt_token_ids);
                } else if (j.contains("prompt")) {
                    if (!j.at("prompt").is_string()) {
                        send_error(fd, 400, "Bad Request", "`prompt` must be a string", close_conn);
                        if (close_conn) return;
                        continue;
                    }
                    ids = model_.encode_text(j.at("prompt").as_string());
                } else {
                    send_error(fd, 400, "Bad Request", "Provide either `prompt` or `messages`", close_conn);
                    if (close_conn) return;
                    continue;
                }
                Json out = Json::object();
                Json arr = Json::array();
                for (int32_t t : ids) arr.push_back(t);
                out["tokens"] = std::move(arr);
                out["count"] = ids.size();
                send_json(fd, 200, "OK", out, close_conn);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/detokenize") {
                Json j = Json::parse(req.body);
                if (!j.is_object() || !j.contains("tokens") || !j.at("tokens").is_array()) {
                    send_error(fd, 400, "Bad Request", "`tokens` must be an array of integers", close_conn);
                    if (close_conn) return;
                    continue;
                }
                std::vector<int32_t> ids;
                ids.reserve(j.at("tokens").size());
                bool bad_tok = false;
                for (const auto& v : j.at("tokens").as_array()) {
                    if (!v.is_number()) {
                        bad_tok = true;
                        break;
                    }
                    ids.push_back(static_cast<int32_t>(v.as_int()));
                }
                if (bad_tok) {
                    send_error(fd, 400, "Bad Request", "`tokens` elements must be integers", close_conn);
                    if (close_conn) return;
                    continue;
                }
                bool skip_special = j.contains("skip_special_tokens") && j.at("skip_special_tokens").is_bool()
                                        ? j.at("skip_special_tokens").as_bool(true)
                                        : true;
                Json out = Json::object();
                out["text"] = model_.decode_tokens(ids, skip_special);
                send_json(fd, 200, "OK", out, close_conn);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/v1/chat/completions") {
                handle_chat_completions(req, fd, close_conn);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/v1/completions") {
                handle_completions(req, fd, close_conn);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/v1/audio/transcriptions") {
                handle_audio_transcriptions(req, fd, close_conn);
                if (close_conn) return;
                continue;
            }
            send_error(fd, 404, "Not Found", "Unknown endpoint: " + req.path, close_conn);
        } catch (const std::exception& e) {
            send_error(fd, 400, "Bad Request", e.what(), close_conn);
        }
        if (close_conn) return;
    }
}

void HttpServer::handle_chat_completions(const HttpRequest& req, int fd, bool& close_conn) {
    Json body = Json::parse(req.body);
    if (!body.is_object()) {
        send_error(fd, 400, "Bad Request", "Request body must be a JSON object", close_conn);
        return;
    }
    if (!body.contains("messages") || !body.at("messages").is_array() || body.at("messages").empty()) {
        send_error(fd, 400, "Bad Request", "`messages` must be a non-empty array", close_conn);
        return;
    }
    const Json& messages = body.at("messages");
    for (const auto& m : messages.as_array()) {
        if (!m.is_object() || !m.contains("role") || !m.at("role").is_string() || m.at("role").as_string().empty()) {
            send_error(fd, 400, "Bad Request",
                       "Each message in `messages` must be an object with a non-empty string `role`", close_conn);
            return;
        }
    }
    Json tools = Json::array();
    if (body.contains("tools") && !body.at("tools").is_null()) {
        if (!body.at("tools").is_array()) {
            send_error(fd, 400, "Bad Request", "`tools` must be an array", close_conn);
            return;
        }
        tools = body.at("tools");
    }
    SamplingParams sp = parse_sampling_params(body);
    bool stream = body.contains("stream") && body.at("stream").is_bool() ? body.at("stream").as_bool(false) : false;
    std::string model_name = resolve_request_model_name(body, cfg_.resolved_model_name());

    PreparedInputs prep = model_.prepare_chat_inputs(messages, tools, sp.enable_thinking, true);
    if (prep.prompt_token_ids.empty()) {
        send_error(fd, 400, "Bad Request", "Rendered prompt produced 0 tokens", close_conn);
        return;
    }
    int max_cap = std::min(cfg_.max_seq_len, cfg_.kv_pool_tokens - 16);
    if (static_cast<int>(prep.prompt_token_ids.size()) >= max_cap) {
        send_error(fd, 400, "Bad Request", "Prompt length exceeds server max_seq_len / kv_pool_tokens", close_conn);
        return;
    }

    const int remaining_ctx = std::max(1, max_cap - static_cast<int>(prep.prompt_token_ids.size()));
    sp.max_tokens = (sp.max_tokens <= 0) ? remaining_ctx : std::min(sp.max_tokens, remaining_ctx);

    auto chan = std::make_shared<DeltaChannel>();
    auto greq = std::make_shared<GenerationRequest>();
    greq->request_id = gen_id("lam");
    greq->prompt_token_ids = std::move(prep.prompt_token_ids);
    greq->sampling = sp;
    greq->multimodal = std::move(prep.multimodal);
    greq->tools = tools;
    greq->tool_choice = (body.contains("tool_choice") && !body.at("tool_choice").is_null())
                            ? body.at("tool_choice")
                            : Json("auto");
    greq->parse_chat = true;
    greq->on_delta = [chan](const EngineOutputDelta& d, bool done) { chan->push(d, done); };

    scheduler_.submit(greq);

    std::string cmpl_id = gen_id("chatcmpl");
    int64_t created = static_cast<int64_t>(std::time(nullptr));

    if (stream) {
        close_conn = true;
        if (!start_sse_response(fd)) {
            scheduler_.abort(greq->request_id);
            return;
        }
        bool first_chunk = true;
        bool has_emitted = false;
        auto last_emit = std::chrono::steady_clock::time_point{};
        int last_prompt_tokens = greq->prompt_len();
        int last_completion_tokens = 0;
        int last_cached_tokens = greq->cached_prefix_len;
        bool done = false;
        while (!done) {
            EngineOutputDelta d;
            int prc = chan->pop_merged_for(d, done, 250);
            if (prc == 0) {
                if (stop_.load() || is_client_disconnected(fd)) {
                    scheduler_.abort(greq->request_id);
                    return;
                }
                continue;
            }
            if (prc < 0) break;
            if (has_emitted && !done) {
                const auto next_emit = last_emit + kMinSseEmitInterval;
                if (std::chrono::steady_clock::now() < next_emit) {
                    chan->coalesce_until(d, done, next_emit);
                }
            }
            chan->drain_now(d, done);
            if (d.prompt_tokens > 0) last_prompt_tokens = d.prompt_tokens;
            if (d.completion_tokens > last_completion_tokens) last_completion_tokens = d.completion_tokens;
            if (d.cached_tokens > 0) last_cached_tokens = d.cached_tokens;

            const bool has_content = !d.reasoning_content.empty() || !d.text.empty() || !d.tool_calls.empty();
            const bool has_fin = (d.finish_reason != FinishReason::None);
            if (has_content || has_fin) {
                Json delta = Json::object();
                if (first_chunk) {
                    delta["role"] = "assistant";
                    first_chunk = false;
                }
                if (!d.reasoning_content.empty()) delta["reasoning_content"] = d.reasoning_content;
                if (!d.text.empty()) delta["content"] = d.text;
                if (!d.tool_calls.empty()) {
                    Json tcs = Json::array();
                    for (const auto& tc : d.tool_calls) {
                        Json fn = Json::object();
                        fn["name"] = tc.name;
                        fn["arguments"] = tc.arguments;
                        Json item = Json::object();
                        item["index"] = tc.index;
                        item["id"] = tc.id;
                        item["type"] = "function";
                        item["function"] = std::move(fn);
                        tcs.push_back(std::move(item));
                    }
                    delta["tool_calls"] = std::move(tcs);
                }
                Json ch = Json::object();
                ch["index"] = 0;
                ch["delta"] = std::move(delta);
                ch["logprobs"] = nullptr;
                ch["finish_reason"] = has_fin ? Json(finish_reason_str(d.finish_reason)) : Json(nullptr);
                Json ev = Json::object();
                ev["id"] = cmpl_id;
                ev["object"] = "chat.completion.chunk";
                ev["created"] = created;
                ev["model"] = model_name;
                ev["choices"] = Json::array();
                ev["choices"].push_back(std::move(ch));
                ev["usage"] = nullptr;
                if (!send_sse_data(fd, ev.dump())) {
                    scheduler_.abort(greq->request_id);
                    return;
                }
                last_emit = std::chrono::steady_clock::now();
                has_emitted = true;
            }
        }
        {
            Json ev = Json::object();
            ev["id"] = cmpl_id;
            ev["object"] = "chat.completion.chunk";
            ev["created"] = created;
            ev["model"] = model_name;
            ev["choices"] = Json::array();
            ev["usage"] = make_usage_json(last_prompt_tokens, last_completion_tokens, last_cached_tokens);
            (void)send_sse_data(fd, ev.dump());
        }
        finish_sse_response(fd);
        return;
    }

    // Non-streaming aggregation
    std::string content, reasoning;
    Json tool_calls = Json::array();
    FinishReason fin = FinishReason::Stop;
    int p_toks = greq->prompt_len(), c_toks = 0, cached_toks = 0;
    EngineOutputDelta d;
    bool done = false;
    while (true) {
        int prc = chan->pop_for(d, done, 250);
        if (prc == 0) {
            if (stop_.load() || is_client_disconnected(fd)) {
                scheduler_.abort(greq->request_id);
                close_conn = true;
                return;
            }
            continue;
        }
        if (prc < 0) break;
        content += d.text;
        reasoning += d.reasoning_content;
        for (const auto& tc : d.tool_calls) {
            Json fn = Json::object();
            fn["name"] = tc.name;
            fn["arguments"] = tc.arguments;
            Json item = Json::object();
            item["id"] = tc.id;
            item["type"] = "function";
            item["function"] = std::move(fn);
            tool_calls.push_back(std::move(item));
        }
        if (d.finish_reason != FinishReason::None) {
            fin = d.finish_reason;
            p_toks = d.prompt_tokens;
            c_toks = d.completion_tokens;
            cached_toks = d.cached_tokens;
        }
        if (done) break;
    }

    Json msg = Json::object();
    msg["role"] = "assistant";
    if (!content.empty() || tool_calls.empty()) msg["content"] = content;
    else msg["content"] = nullptr;
    if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
    if (!tool_calls.empty()) msg["tool_calls"] = std::move(tool_calls);

    Json ch = Json::object();
    ch["index"] = 0;
    ch["message"] = std::move(msg);
    ch["logprobs"] = nullptr;
    ch["finish_reason"] = finish_reason_str(fin);

    Json usage = make_usage_json(p_toks, c_toks, cached_toks);
    Json resp = Json::object();
    resp["id"] = cmpl_id;
    resp["object"] = "chat.completion";
    resp["created"] = created;
    resp["model"] = model_name;
    resp["choices"] = Json::array();
    resp["choices"].push_back(std::move(ch));
    resp["usage"] = std::move(usage);
    send_json(fd, 200, "OK", resp, close_conn);
}

void HttpServer::handle_completions(const HttpRequest& req, int fd, bool& close_conn) {
    Json body = Json::parse(req.body);
    if (!body.is_object()) {
        send_error(fd, 400, "Bad Request", "Request body must be a JSON object", close_conn);
        return;
    }
    if (!body.contains("prompt") || body.at("prompt").is_null()) {
        send_error(fd, 400, "Bad Request", "`prompt` is required", close_conn);
        return;
    }
    SamplingParams sp = parse_sampling_params(body);
    std::vector<int32_t> prompt_ids;
    const Json& pr = body.at("prompt");
    if (pr.is_string()) {
        prompt_ids = model_.encode_text(pr.as_string());
    } else if (pr.is_array()) {
        if (pr.empty()) {
            send_error(fd, 400, "Bad Request", "`prompt` array must not be empty", close_conn);
            return;
        }
        if (pr[0].is_string()) {
            prompt_ids = model_.encode_text(pr[0].as_string());
        } else {
            for (const auto& v : pr.as_array()) {
                if (!v.is_number()) {
                    send_error(fd, 400, "Bad Request", "`prompt` array elements must be token IDs or strings", close_conn);
                    return;
                }
                prompt_ids.push_back(static_cast<int32_t>(v.as_int()));
            }
        }
    } else {
        send_error(fd, 400, "Bad Request", "`prompt` must be a string or array", close_conn);
        return;
    }
    if (prompt_ids.empty()) {
        send_error(fd, 400, "Bad Request", "Prompt must contain at least 1 token", close_conn);
        return;
    }
    int max_cap = std::min(cfg_.max_seq_len, cfg_.kv_pool_tokens - 16);
    if (static_cast<int>(prompt_ids.size()) >= max_cap) {
        send_error(fd, 400, "Bad Request", "Prompt length exceeds server max_seq_len / kv_pool_tokens", close_conn);
        return;
    }

    const int remaining_ctx = std::max(1, max_cap - static_cast<int>(prompt_ids.size()));
    sp.max_tokens = (sp.max_tokens <= 0) ? remaining_ctx : std::min(sp.max_tokens, remaining_ctx);

    bool stream = body.contains("stream") && body.at("stream").is_bool() ? body.at("stream").as_bool(false) : false;
    std::string model_name = resolve_request_model_name(body, cfg_.resolved_model_name());
    auto chan = std::make_shared<DeltaChannel>();
    auto greq = std::make_shared<GenerationRequest>();
    greq->request_id = gen_id("lam");
    greq->prompt_token_ids = std::move(prompt_ids);
    greq->sampling = sp;
    greq->parse_chat = false;
    greq->on_delta = [chan](const EngineOutputDelta& d, bool done) { chan->push(d, done); };
    scheduler_.submit(greq);

    std::string cmpl_id = gen_id("cmpl");
    int64_t created = static_cast<int64_t>(std::time(nullptr));

    if (stream) {
        close_conn = true;
        if (!start_sse_response(fd)) {
            scheduler_.abort(greq->request_id);
            return;
        }
        bool has_emitted = false;
        auto last_emit = std::chrono::steady_clock::time_point{};
        int last_prompt_tokens = greq->prompt_len();
        int last_completion_tokens = 0;
        int last_cached_tokens = greq->cached_prefix_len;
        bool done = false;
        while (!done) {
            EngineOutputDelta d;
            int prc = chan->pop_merged_for(d, done, 250);
            if (prc == 0) {
                if (stop_.load() || is_client_disconnected(fd)) {
                    scheduler_.abort(greq->request_id);
                    return;
                }
                continue;
            }
            if (prc < 0) break;
            if (has_emitted && !done) {
                const auto next_emit = last_emit + kMinSseEmitInterval;
                if (std::chrono::steady_clock::now() < next_emit) {
                    chan->coalesce_until(d, done, next_emit);
                }
            }
            chan->drain_now(d, done);
            if (d.prompt_tokens > 0) last_prompt_tokens = d.prompt_tokens;
            if (d.completion_tokens > last_completion_tokens) last_completion_tokens = d.completion_tokens;
            if (d.cached_tokens > 0) last_cached_tokens = d.cached_tokens;

            bool has_fin = (d.finish_reason != FinishReason::None);
            if (!d.text.empty() || has_fin) {
                Json ch = Json::object();
                ch["text"] = d.text;
                ch["index"] = 0;
                ch["logprobs"] = nullptr;
                ch["finish_reason"] = has_fin ? Json(finish_reason_str(d.finish_reason)) : Json(nullptr);
                Json ev = Json::object();
                ev["id"] = cmpl_id;
                ev["object"] = "text_completion";
                ev["created"] = created;
                ev["model"] = model_name;
                ev["choices"] = Json::array();
                ev["choices"].push_back(std::move(ch));
                ev["usage"] = nullptr;
                if (!send_sse_data(fd, ev.dump())) {
                    scheduler_.abort(greq->request_id);
                    return;
                }
                last_emit = std::chrono::steady_clock::now();
                has_emitted = true;
            }
        }
        {
            Json ev = Json::object();
            ev["id"] = cmpl_id;
            ev["object"] = "text_completion";
            ev["created"] = created;
            ev["model"] = model_name;
            ev["choices"] = Json::array();
            ev["usage"] = make_usage_json(last_prompt_tokens, last_completion_tokens, last_cached_tokens);
            (void)send_sse_data(fd, ev.dump());
        }
        finish_sse_response(fd);
        return;
    }

    std::string text;
    FinishReason fin = FinishReason::Stop;
    int p_toks = greq->prompt_len(), c_toks = 0, cached_toks = greq->cached_prefix_len;
    EngineOutputDelta d;
    bool done = false;
    while (true) {
        int prc = chan->pop_for(d, done, 250);
        if (prc == 0) {
            if (stop_.load() || is_client_disconnected(fd)) {
                scheduler_.abort(greq->request_id);
                close_conn = true;
                return;
            }
            continue;
        }
        if (prc < 0) break;
        text += d.text;
        if (d.finish_reason != FinishReason::None) {
            fin = d.finish_reason;
            p_toks = d.prompt_tokens;
            c_toks = d.completion_tokens;
            cached_toks = d.cached_tokens;
        }
        if (done) break;
    }

    Json ch = Json::object();
    ch["text"] = text;
    ch["index"] = 0;
    ch["logprobs"] = nullptr;
    ch["finish_reason"] = finish_reason_str(fin);
    Json usage = make_usage_json(p_toks, c_toks, cached_toks);
    Json resp = Json::object();
    resp["id"] = cmpl_id;
    resp["object"] = "text_completion";
    resp["created"] = created;
    resp["model"] = model_name;
    resp["choices"] = Json::array();
    resp["choices"].push_back(std::move(ch));
    resp["usage"] = std::move(usage);
    send_json(fd, 200, "OK", resp, close_conn);
}

void HttpServer::handle_audio_transcriptions(const HttpRequest& req, int fd, bool& close_conn) {
    auto ctit = req.headers.find("content-type");
    if (ctit == req.headers.end() || lower_str(ctit->second).find("multipart/form-data") == std::string::npos) {
        send_error(fd, 400, "Bad Request", "Expected multipart/form-data for /v1/audio/transcriptions", close_conn);
        return;
    }
    auto parts = parse_multipart(ctit->second, req.body);
    std::string file_bytes, filename = "audio.wav", language, prompt, response_format = "json";
    float temperature = 0.0f;
    for (const auto& p : parts) {
        if (p.name == "file") {
            file_bytes = p.data;
            if (!p.filename.empty()) filename = p.filename;
        } else if (p.name == "language") {
            language = trim_sv(p.data);
        } else if (p.name == "prompt") {
            prompt = trim_sv(p.data);
        } else if (p.name == "response_format") {
            response_format = trim_sv(p.data);
        } else if (p.name == "temperature") {
            temperature = std::strtof(p.data.c_str(), nullptr);
        }
    }
    if (file_bytes.empty()) {
        send_error(fd, 400, "Bad Request", "Uploaded audio `file` is empty", close_conn);
        return;
    }

    std::string ext = "wav";
    if (size_t dot = filename.rfind('.'); dot != std::string::npos && dot + 1 < filename.size()) {
        ext = lower_str(filename.substr(dot + 1));
    }
    std::string b64 = media::base64_encode(reinterpret_cast<const uint8_t*>(file_bytes.data()), file_bytes.size());
    std::string instruction = "Transcribe the speech in this audio verbatim.";
    if (!language.empty()) instruction = "Transcribe the speech in this audio verbatim in language `" + language + "`.";
    if (!prompt.empty()) instruction += " Context: " + prompt;

    Json ia = Json::object();
    ia["data"] = b64;
    ia["format"] = ext;
    Json p0 = Json::object();
    p0["type"] = "input_audio";
    p0["input_audio"] = std::move(ia);
    Json p1 = Json::object();
    p1["type"] = "text";
    p1["text"] = instruction;
    Json content = Json::array();
    content.push_back(std::move(p0));
    content.push_back(std::move(p1));
    Json msg = Json::object();
    msg["role"] = "user";
    msg["content"] = std::move(content);
    Json messages = Json::array();
    messages.push_back(std::move(msg));

    auto prep = model_.prepare_chat_inputs(messages, Json::array(), false, true);
    int max_cap = std::min(cfg_.max_seq_len, cfg_.kv_pool_tokens - 16);
    if (prep.prompt_token_ids.empty() || static_cast<int>(prep.prompt_token_ids.size()) >= max_cap) {
        send_error(fd, 400, "Bad Request", "Audio transcription prompt length exceeds server limit", close_conn);
        return;
    }
    auto chan = std::make_shared<DeltaChannel>();
    auto greq = std::make_shared<GenerationRequest>();
    greq->request_id = gen_id("lam-aud");
    greq->prompt_token_ids = std::move(prep.prompt_token_ids);
    greq->sampling.temperature = temperature;
    greq->sampling.max_tokens = std::max(1, max_cap - static_cast<int>(greq->prompt_token_ids.size()));
    greq->sampling.enable_thinking = false;
    greq->multimodal = std::move(prep.multimodal);
    greq->parse_chat = true;
    greq->on_delta = [chan](const EngineOutputDelta& d, bool done) { chan->push(d, done); };
    scheduler_.submit(greq);

    std::string transcript;
    EngineOutputDelta d;
    bool done = false;
    while (true) {
        int prc = chan->pop_for(d, done, 250);
        if (prc == 0) {
            if (stop_.load() || is_client_disconnected(fd)) {
                scheduler_.abort(greq->request_id);
                close_conn = true;
                return;
            }
            continue;
        }
        if (prc < 0) break;
        transcript += d.text;
        if (done) break;
    }
    transcript = trim_sv(transcript);

    if (response_format == "text") {
        send_http_response(fd, 200, "OK", "text/plain", transcript, close_conn);
        return;
    }
    Json out = Json::object();
    out["text"] = transcript;
    if (response_format == "verbose_json") {
        out["task"] = "transcribe";
        out["language"] = language.empty() ? "auto" : language;
    }
    send_json(fd, 200, "OK", out, close_conn);
}

}  // namespace laminar
