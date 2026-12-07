// SPDX-License-Identifier: Apache-2.0
#include "laminar/server/http_server.hpp"

#include "laminar/core/json.hpp"
#include "laminar/media/media.hpp"

#include <arpa/inet.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iterator>
#include <locale>
#include <limits>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <functional>
#include <system_error>
#include <thread>
#include <unistd.h>
namespace laminar {

namespace {

constexpr char kHexDigits[17] = "0123456789abcdef";

inline int64_t coarse_unix_seconds() {
    timespec ts{};
    ::clock_gettime(CLOCK_REALTIME_COARSE, &ts);
    return static_cast<int64_t>(ts.tv_sec);
}

inline void append_u64_dec(std::string& out, uint64_t v) {
    char buf[32];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) out.append(buf, static_cast<size_t>(ptr - buf));
}

inline void append_i64_dec(std::string& out, int64_t v) {
    char buf[32];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) out.append(buf, static_cast<size_t>(ptr - buf));
}

inline void append_hex_fixed(std::string& out, uint64_t v, int width) {
    char buf[16];
    for (int i = width - 1; i >= 0; --i) {
        buf[i] = kHexDigits[v & 0xFu];
        v >>= 4;
    }
    out.append(buf, static_cast<size_t>(width));
}

inline void append_hex_min(std::string& out, uint64_t v) {
    char buf[16];
    int pos = 16;
    do {
        buf[--pos] = kHexDigits[v & 0xFu];
        v >>= 4;
    } while (v != 0);
    out.append(buf + pos, static_cast<size_t>(16 - pos));
}

inline uint32_t thread_id_tag() {
    static std::atomic<uint32_t> next_tag{1};
    thread_local const uint32_t tag = next_tag.fetch_add(1, std::memory_order_relaxed);
    return tag;
}

// Zero-allocation, zero-contention thread-local ID generator into caller stack buffer.
inline std::string_view gen_id_into(char* buf, std::string_view prefix, int64_t now_sec) {
    thread_local uint64_t tl_seq = 0;
    const uint64_t seq = (static_cast<uint64_t>(thread_id_tag() & 0xFFFFu) << 32) | (++tl_seq & 0xFFFFFFFFULL);
    char* p = buf;
    std::memcpy(p, prefix.data(), prefix.size());
    p += prefix.size();
    *p++ = '-';
    uint64_t t = static_cast<uint64_t>(now_sec);
    char htmp[16];
    int hpos = 16;
    do {
        htmp[--hpos] = kHexDigits[t & 0xFu];
        t >>= 4;
    } while (t != 0);
    const size_t hlen = static_cast<size_t>(16 - hpos);
    std::memcpy(p, htmp + hpos, hlen);
    p += hlen;
    uint64_t v = seq;
    for (int i = 11; i >= 0; --i) {
        p[i] = kHexDigits[v & 0xFu];
        v >>= 4;
    }
    p += 12;
    return std::string_view(buf, static_cast<size_t>(p - buf));
}

std::string gen_id(std::string_view prefix, int64_t now_sec = 0) {
    char buf[64];
    if (now_sec == 0) now_sec = coarse_unix_seconds();
    return std::string(gen_id_into(buf, prefix, now_sec));
}

inline std::string_view trim_view(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return sv.substr(b, e - b);
}

std::string lower_str(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string trim_sv(std::string_view sv) {
    return std::string(trim_view(sv));
}

inline bool iequals_lower(std::string_view a, std::string_view lower_b) {
    if (a.size() != lower_b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char c = a[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != lower_b[i]) return false;
    }
    return true;
}

bool header_has_token(std::string_view header_val, std::string_view token_lower) {
    size_t pos = 0;
    while (pos < header_val.size()) {
        size_t comma = header_val.find(',', pos);
        std::string_view part = (comma == std::string_view::npos)
                                    ? header_val.substr(pos)
                                    : header_val.substr(pos, comma - pos);
        if (iequals_lower(trim_view(part), token_lower)) return true;
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return false;
}

bool parse_strict_size_t(std::string_view sv, size_t& out) {
    std::string_view trimmed = trim_view(sv);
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

inline std::string_view sanitize_header_val_into(char* buf, size_t cap, std::string_view sv) {
    size_t n = 0;
    const size_t lim = std::min<size_t>(cap, 128);
    for (char c : sv) {
        if (c == '\r' || c == '\n') continue;
        buf[n++] = c;
        if (n >= lim) break;
    }
    return std::string_view(buf, n);
}

void append_json_escaped(std::string& out, std::string_view s) {
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        if (i > start) out.append(s.data() + start, i - start);
        switch (c) {
            case '"':  out.append("\\\"", 2); break;
            case '\\': out.append("\\\\", 2); break;
            case '\b': out.append("\\b", 2); break;
            case '\f': out.append("\\f", 2); break;
            case '\n': out.append("\\n", 2); break;
            case '\r': out.append("\\r", 2); break;
            case '\t': out.append("\\t", 2); break;
            default: {
                char u[6] = {'\\', 'u', '0', '0', kHexDigits[(c >> 4) & 0xF], kHexDigits[c & 0xF]};
                out.append(u, 6);
                break;
            }
        }
        start = i + 1;
    }
    if (start < s.size()) out.append(s.data() + start, s.size() - start);
}

constexpr size_t kNumMetricRoutes = 18;
constexpr std::array<std::string_view, kNumMetricRoutes> kMetricRoutes = {
    "/health", "/health_generate", "/metrics", "/v1/metrics.json", "/v1/loads",
    "/server_info", "/flush_cache", "/abort_request", "/v1/models", "/v1/models/{id}",
    "/tokenize", "/v1/tokenize", "/detokenize", "/v1/detokenize",
    "/v1/chat/completions", "/v1/completions", "/v1/audio/transcriptions", "unknown"
};
constexpr size_t kNumStatusSlots = 10;
constexpr std::array<int, kNumStatusSlots> kMetricStatusCodes = {
    200, 204, 400, 401, 404, 413, 431, 500, 501, 503
};
constexpr std::array<double, 9> kLoadsHistBounds = {
    0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0
};

inline size_t metric_endpoint_index(std::string_view path) {
    if (path.size() >= 7 && path[0] == '/') {
        switch (path[1]) {
            case 'h':
                if (path == "/health") return 0;
                if (path == "/health_generate") return 1;
                break;
            case 'm':
                if (path == "/metrics") return 2;
                break;
            case 'v':
                if (path == "/v1/loads") return 4;
                if (path == "/v1/models") return 8;
                if (path == "/v1/chat/completions") return 14;
                if (path == "/v1/completions") return 15;
                if (path == "/v1/metrics.json") return 3;
                if (path == "/v1/tokenize") return 11;
                if (path == "/v1/detokenize") return 13;
                if (path == "/v1/audio/transcriptions") return 16;
                if (path.starts_with("/v1/models/")) return 9;
                break;
            case 's':
                if (path == "/server_info") return 5;
                break;
            case 'f':
                if (path == "/flush_cache") return 6;
                break;
            case 'a':
                if (path == "/abort_request") return 7;
                break;
            case 't':
                if (path == "/tokenize") return 10;
                break;
            case 'd':
                if (path == "/detokenize") return 12;
                break;
            default: break;
        }
    }
    return kNumMetricRoutes - 1;
}

inline int metric_status_slot(int status) {
    switch (status) {
        case 200: return 0;
        case 204: return 1;
        case 400: return 2;
        case 401: return 3;
        case 404: return 4;
        case 413: return 5;
        case 431: return 6;
        case 500: return 7;
        case 501: return 8;
        case 503: return 9;
        default:  return -1;
    }
}

using Clock = std::chrono::steady_clock;

void signal_event(int fd) {
    const uint64_t one = 1;
    while (::write(fd, &one, sizeof(one)) < 0 && errno == EINTR) {}
}

// May briefly outlive the reactor when a scheduler callback races shutdown.
struct Inbox {
    const int fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    std::mutex mu;
    std::vector<uint64_t> ready;
    std::atomic<bool> has_ready{false};
    std::atomic<bool> armed{false};
    std::atomic<bool> reactor_sleeping{false};
    ~Inbox() { if (fd >= 0) ::close(fd); }
    void notify(uint64_t id) {
        bool should_signal = false;
        {
            std::lock_guard lock(mu);
            ready.push_back(id);
            has_ready.store(true, std::memory_order_seq_cst);
            if (reactor_sleeping.load(std::memory_order_seq_cst) &&
                !armed.exchange(true, std::memory_order_acq_rel)) {
                should_signal = true;
            }
        }
        if (should_signal) signal_event(fd);
    }
};

struct DeltaEvent {
    int choice_index;
    EngineOutputDelta delta;
    bool done;
};
}  // namespace

struct alignas(64) ReactorMetrics {
    std::atomic<uint64_t> route_status[kNumMetricRoutes][kNumStatusSlots]{};
    std::atomic<uint64_t> loads_buckets[kLoadsHistBounds.size() + 1]{};
    std::atomic<uint64_t> loads_count{0};
    std::atomic<uint64_t> loads_sum_ns{0};

    inline void record_status(size_t ep_idx, int st_slot) {
        auto& a = route_status[ep_idx][static_cast<size_t>(st_slot)];
        a.store(a.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    }
    inline void observe_loads_ns(uint64_t ns) {
        const double sec = static_cast<double>(ns) * 1e-9;
        size_t b = kLoadsHistBounds.size();
        for (size_t i = 0; i < kLoadsHistBounds.size(); ++i) {
            if (sec <= kLoadsHistBounds[i]) { b = i; break; }
        }
        auto& bc = loads_buckets[b];
        bc.store(bc.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        loads_count.store(loads_count.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        loads_sum_ns.store(loads_sum_ns.load(std::memory_order_relaxed) + ns, std::memory_order_relaxed);
    }
};

struct HttpServer::Connection : std::enable_shared_from_this<Connection> {
    Connection(int fd, uint64_t id, std::shared_ptr<Inbox> inbox, ReactorMetrics* metrics)
        : fd(fd), id(id), inbox(std::move(inbox)), metrics(metrics) {
        input.reserve(8192);
        output.reserve(4096);
        scratch.reserve(512);
        pending.reserve(8);
        requests.reserve(1);
    }
    const int fd;
    const uint64_t id;
    const std::shared_ptr<Inbox> inbox;
    ReactorMetrics* const metrics;

    // The scheduler may call back under its own lock. Only this mailbox is shared;
    // never call the scheduler while holding mailbox_mu or format JSON on its thread.
    std::mutex mailbox_mu;
    uint64_t epoch = 0;
    std::vector<DeltaEvent> pending;
    std::atomic<bool> has_done_hint{false};

    enum Phase { Headers, Body, ChunkSize, ChunkData, ChunkEnd, Trailers, Serving, Reply } phase = Headers;
    HttpRequest req;
    std::string input, output;
    std::string scratch;
    size_t cursor = 0, search = 0, remaining = 0, sent = 0, trailer_bytes = 0;
    size_t hdr_start = 0, hdr_len = 0, body_start = 0, body_len = 0;
    const char* hdr_base_ptr = nullptr;
    bool is_chunked = false;
    size_t metric_ep_idx = kNumMetricRoutes - 1;
    uint32_t interests = EPOLLIN | EPOLLRDHUP;
    bool close_after = false, committed = false, streaming = false;
    Clock::time_point last_read = Clock::now(), last_write = last_read, header_since = last_read;
    Clock::time_point deadline = Clock::time_point::max(), next_emit{};
    bool timer_armed = false;
    int active_fd_idx = -1;
    std::vector<std::string> requests;
    size_t outstanding = 0;
    std::vector<std::shared_ptr<GenerationRequest>> greq_scratch;
    std::function<void(std::vector<DeltaEvent>&, bool)> render;

    void append(std::string_view bytes) {
        if (output.empty()) last_write = Clock::now();
        if (sent >= 16384 && sent >= output.size() / 2) { output.erase(0, sent); sent = 0; }
        output.append(bytes);
    }
    void append_no_ts(std::string_view bytes) {
        if (sent >= 16384 && sent >= output.size() / 2) { output.erase(0, sent); sent = 0; }
        output.append(bytes);
    }

    void cancel(LaminarScheduler& scheduler) {
        {
            std::lock_guard lock(mailbox_mu);
            ++epoch;
            pending.clear();
            has_done_hint.store(false, std::memory_order_relaxed);
        }
        for (const auto& rid : requests) if (!rid.empty()) scheduler.abort(rid);
        requests.clear();
        render = {};
        outstanding = 0;
        deadline = Clock::time_point::max();
    }
};

// One final response per request (including SSE, which commits its status before streaming).
struct HttpServer::Response {
    HttpServer& server;
    const HttpRequest& request;
    Connection& conn;

    void record_status(int status) {
        if (conn.committed) return;
        const size_t ep_idx = conn.metric_ep_idx;
        const int st_slot = metric_status_slot(status);
        if (st_slot >= 0 && conn.metrics != nullptr) {
            conn.metrics->record_status(ep_idx, st_slot);
        } else {
            std::lock_guard lock(server.http_metrics_mu_);
            ++server.http_requests_[{kMetricRoutes[ep_idx], status}];
        }
        conn.committed = true;
    }

    void send_prebaked_200(std::string_view http_pre, std::string_view body,
                           bool close_conn, std::string_view req_id) {
        record_status(200);
        if (conn.sent >= 16384 && conn.sent >= conn.output.size() / 2) {
            conn.output.erase(0, conn.sent);
            conn.sent = 0;
        }
        std::string& out = conn.output;
        out.reserve(out.size() + http_pre.size() + req_id.size() + 64 + body.size());
        out.append(http_pre);
        out.append(req_id);
        if (close_conn) {
            out.append("\r\nConnection: close\r\n\r\n", 23);
        } else {
            out.append("\r\nConnection: keep-alive\r\nKeep-Alive: timeout=30\r\n\r\n", 52);
        }
        out.append(body);
        conn.phase = Connection::Reply;
        conn.close_after = close_conn;
    }

    void send(int status, const char* status_text, const char* content_type, std::string_view body,
              bool close_conn = true, std::string_view req_id = {}, std::string_view extra_headers = {});
    void json(int status, const char* status_text, const Json& body, bool close_conn = true,
              std::string_view req_id = {}, std::string_view extra_headers = {});
    void error(int status, const char* status_text, const std::string& msg, bool close_conn = true,
               std::string_view req_id = {}, const char* err_type = nullptr, const char* err_code = nullptr,
               const char* param = nullptr, std::string_view extra_headers = {});
    void start_sse(std::string_view req_id, bool close_conn = true);
    void sse_data(std::string_view payload);
    void finish_sse(bool close_conn = true);
    bool submit(const std::vector<std::shared_ptr<GenerationRequest>>& batch, bool stream);
};

void HttpServer::Response::send(
    int status, const char* status_text, const char* content_type, std::string_view body,
    bool close_conn, std::string_view req_id, std::string_view extra_headers) {
    record_status(status);
    if (conn.sent >= 16384 && conn.sent >= conn.output.size() / 2) {
        conn.output.erase(0, conn.sent);
        conn.sent = 0;
    }
    std::string& out = conn.output;
    if (status == 200 && content_type[0] == 'a' && extra_headers.empty() && !req_id.empty()) {
        static constexpr std::string_view kPre =
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ";
        static constexpr std::string_view kMid =
            "\r\nAccess-Control-Allow-Origin: *"
            "\r\nAccess-Control-Allow-Headers: *"
            "\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS"
            "\r\nAccess-Control-Expose-Headers: X-Request-Id, Retry-After"
            "\r\nX-Request-Id: ";
        out.reserve(out.size() + kPre.size() + 20 + kMid.size() + req_id.size() + 56 + body.size());
        out.append(kPre);
        append_u64_dec(out, body.size());
        out.append(kMid);
        out.append(req_id);
        if (close_conn) out.append("\r\nConnection: close\r\n\r\n", 23);
        else out.append("\r\nConnection: keep-alive\r\nKeep-Alive: timeout=30\r\n\r\n", 52);
        out.append(body);
        conn.phase = Connection::Reply;
        conn.close_after = close_conn;
        return;
    }
    out.reserve(out.size() + 320 + body.size() + extra_headers.size());
    out.append("HTTP/1.1 ");
    append_i64_dec(out, status);
    out.push_back(' ');
    out.append(status_text);
    out.append("\r\nContent-Type: ");
    out.append(content_type);
    out.append("\r\nContent-Length: ");
    append_u64_dec(out, body.size());
    out.append(
        "\r\nAccess-Control-Allow-Origin: *"
        "\r\nAccess-Control-Allow-Headers: *"
        "\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS"
        "\r\nAccess-Control-Expose-Headers: X-Request-Id, Retry-After\r\n");
    if (!req_id.empty()) {
        out.append("X-Request-Id: ");
        out.append(req_id);
        out.append("\r\n");
    }
    if (!extra_headers.empty()) out.append(extra_headers);
    if (close_conn) {
        out.append("Connection: close\r\n\r\n");
    } else {
        out.append("Connection: keep-alive\r\nKeep-Alive: timeout=30\r\n\r\n");
    }
    out.append(body);
    conn.phase = Connection::Reply;
    conn.close_after = close_conn;
}

void HttpServer::Response::json(int status, const char* status_text, const Json& body,
                               bool close_conn, std::string_view req_id, std::string_view extra_headers) {
    std::string dumped = body.dump();
    send(status, status_text, "application/json", dumped, close_conn, req_id, extra_headers);
}

void HttpServer::Response::error(int status, const char* status_text, const std::string& msg,
                                bool close_conn, std::string_view req_id,
                                const char* err_type, const char* err_code,
                                const char* param, std::string_view extra_headers) {
    const char* default_type = "invalid_request_error";
    const char* default_code = "invalid_request";
    if (status == 401) {
        default_type = "authentication_error";
        default_code = "invalid_api_key";
    } else if (status == 404) {
        default_type = "invalid_request_error";
        default_code = "not_found";
    } else if (status == 413) {
        default_type = "invalid_request_error";
        default_code = "payload_too_large";
    } else if (status == 431) {
        default_type = "invalid_request_error";
        default_code = "headers_too_large";
    } else if (status == 500) {
        default_type = "server_error";
        default_code = "internal_error";
    } else if (status == 501) {
        default_type = "invalid_request_error";
        default_code = "not_implemented";
    } else if (status == 503) {
        default_type = "service_unavailable_error";
        default_code = "server_overloaded";
    }
    Json err = Json::object();
    Json inner = Json::object();
    inner["message"] = msg;
    inner["type"] = err_type ? err_type : default_type;
    inner["param"] = param ? Json(param) : Json(nullptr);
    inner["code"] = err_code ? err_code : default_code;
    err["error"] = std::move(inner);
    std::string hdrs(extra_headers);
    if (status == 503 && hdrs.find("Retry-After:") == std::string::npos) {
        hdrs += "Retry-After: 1\r\n";
    }
    json(status, status_text, err, close_conn, req_id, hdrs);
}

void HttpServer::Response::start_sse(std::string_view req_id, bool close_conn) {
    record_status(200);
    if (conn.output.empty()) conn.last_write = Clock::now();
    std::string& out = conn.output;
    out.reserve(out.size() + 280);
    out.append(
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Expose-Headers: X-Request-Id\r\n");
    if (!req_id.empty()) {
        out.append("X-Request-Id: ");
        size_t n = 0;
        for (char ch : req_id) {
            if (ch == '\r' || ch == '\n') continue;
            out.push_back(ch);
            if (++n >= 128) break;
        }
        out.append("\r\n");
    }
    if (close_conn) {
        out.append("Connection: close\r\n\r\n");
    } else {
        out.append("Connection: keep-alive\r\nKeep-Alive: timeout=30\r\n\r\n");
    }
    // Immediately flush an SSE comment chunk so reverse proxies (Cloudflare/nginx) observe active streaming
    // bytes right away and don't trigger idle-origin read timeouts while long prefills run.
    static constexpr std::string_view kSseKeepaliveChunk = "d\r\n: keepalive\n\n\r\n";
    out.append(kSseKeepaliveChunk);
}

void HttpServer::Response::sse_data(std::string_view payload) {
    if (conn.output.empty()) conn.last_write = Clock::now();
    if (conn.sent >= 16384 && conn.sent >= conn.output.size() / 2) {
        conn.output.erase(0, conn.sent);
        conn.sent = 0;
    }
    std::string& out = conn.output;
    append_hex_min(out, payload.size() + 8);
    out.append("\r\ndata: ", 8);
    out.append(payload);
    out.append("\n\n\r\n", 4);
}

void HttpServer::Response::finish_sse(bool close_conn) {
    sse_data("[DONE]");
    conn.append_no_ts("0\r\n\r\n");
    conn.close_after = close_conn;
    conn.phase = Connection::Reply;
}

bool HttpServer::Response::submit(const std::vector<std::shared_ptr<GenerationRequest>>& batch, bool stream) {
    conn.requests.reserve(batch.size());
    uint64_t epoch;
    {
        std::lock_guard lock(conn.mailbox_mu);
        epoch = ++conn.epoch;
        conn.has_done_hint.store(false, std::memory_order_relaxed);
    }
    conn.streaming = stream;
    conn.next_emit = {};
    for (const auto& g : batch) {
        int choice = static_cast<int>(conn.requests.size());
        g->on_delta = [weak = conn.weak_from_this(), epoch, choice, stream](const EngineOutputDelta& d, bool done) {
            if (auto c = weak.lock()) {
                bool notify;
                {
                    std::lock_guard lock(c->mailbox_mu);
                    if (epoch != c->epoch) return;
                    notify = stream ? (c->pending.empty() || done) : done;
                    if (done) c->has_done_hint.store(true, std::memory_order_release);
                    // Coalesce non-streaming deltas in-place & omit unused request_id/new_token_ids copies!
                    if (!stream && !c->pending.empty() && c->pending.back().choice_index == choice) {
                        auto& ev = c->pending.back();
                        auto& dst = ev.delta;
                        if (!d.text.empty()) dst.text.append(d.text);
                        if (!d.reasoning_content.empty()) dst.reasoning_content.append(d.reasoning_content);
                        if (!d.tool_calls.empty()) dst.tool_calls.insert(dst.tool_calls.end(), d.tool_calls.begin(), d.tool_calls.end());
                        if (!d.token_logprobs.empty()) dst.token_logprobs.insert(dst.token_logprobs.end(), d.token_logprobs.begin(), d.token_logprobs.end());
                        if (d.finish_reason != FinishReason::None) dst.finish_reason = d.finish_reason;
                        if (d.prompt_tokens > 0) dst.prompt_tokens = d.prompt_tokens;
                        dst.completion_tokens = std::max(dst.completion_tokens, d.completion_tokens);
                        dst.reasoning_tokens = std::max(dst.reasoning_tokens, d.reasoning_tokens);
                        dst.cached_tokens = std::max(dst.cached_tokens, d.cached_tokens);
                        if (d.ttft_ms > 0.0) dst.ttft_ms = d.ttft_ms;
                        if (d.decode_ms > 0.0) dst.decode_ms = d.decode_ms;
                        if (d.e2e_ms > 0.0) dst.e2e_ms = d.e2e_ms;
                        ev.done = ev.done || done;
                    } else {
                        EngineOutputDelta lean;
                        lean.text = d.text;
                        if (!d.reasoning_content.empty()) lean.reasoning_content = d.reasoning_content;
                        if (!d.tool_calls.empty()) lean.tool_calls = d.tool_calls;
                        if (!d.token_logprobs.empty()) lean.token_logprobs = d.token_logprobs;
                        lean.finish_reason = d.finish_reason;
                        lean.prompt_tokens = d.prompt_tokens;
                        lean.completion_tokens = d.completion_tokens;
                        lean.reasoning_tokens = d.reasoning_tokens;
                        lean.cached_tokens = d.cached_tokens;
                        lean.ttft_ms = d.ttft_ms;
                        lean.decode_ms = d.decode_ms;
                        lean.e2e_ms = d.e2e_ms;
                        c->pending.push_back({choice, std::move(lean), done});
                    }
                }
                if (notify) c->inbox->notify(c->id);
            }
        };
        if (!server.scheduler_.try_submit(g)) {
            conn.cancel(server.scheduler_);
            return false;
        }
        conn.requests.push_back(g->request_id);
        ++conn.outstanding;
        const int ms = g->timeout_ms > 0 ? g->timeout_ms : server.cfg_.default_request_timeout_ms;
        if (ms > 0) conn.deadline = std::min(conn.deadline, g->created_at + std::chrono::milliseconds(ms));
    }
    return true;
}

namespace {

/// Parse multipart/form-data parts (used by `/v1/audio/transcriptions`).
struct MultipartPart {
    std::string name;
    std::string filename;
    std::string content_type;
    std::string data;
};

std::vector<MultipartPart> parse_multipart(const std::string& content_type, std::string_view body) {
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
            std::string_view hdrs = body.substr(pos, hdr_end - pos);
            MultipartPart p;
            p.data = std::string(body.substr(hdr_end + 4, part_end - (hdr_end + 4)));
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
    if (!body.is_object()) return sp;
    bool has_max_completion_tokens = false;
    bool has_enable_thinking = false;
    const Json* chat_template_kwargs = nullptr;
    for (const auto& [k, v] : body.as_object()) {
        if (v.is_null() || k.empty()) continue;
        switch (k[0]) {
            case 'c':
                if (k == "chat_template_kwargs" && v.is_object()) chat_template_kwargs = &v;
                break;
            case 'e':
                if (k == "echo") {
                    if (v.is_bool()) sp.echo = v.as_bool(false);
                } else if (k == "enable_thinking") {
                    if (v.is_bool()) { sp.enable_thinking = v.as_bool(true); has_enable_thinking = true; }
                }
                break;
            case 'f':
                if (k == "frequency_penalty") {
                    if (!v.is_number()) throw std::invalid_argument("`frequency_penalty` must be a number");
                    double fp = v.as_double(0.0);
                    if (!std::isfinite(fp) || fp < -2.0 || fp > 2.0) throw std::invalid_argument("`frequency_penalty` must be in [-2, 2]");
                    sp.frequency_penalty = static_cast<float>(fp);
                }
                break;
            case 'i':
                if (k == "ignore_eos") {
                    if (v.is_bool()) sp.ignore_eos = v.as_bool(false);
                } else if (k == "include_stop_str_in_output") {
                    if (v.is_bool()) sp.include_stop_str_in_output = v.as_bool(false);
                }
                break;
            case 'l':
                if (k == "logprobs") {
                    if (v.is_bool()) {
                        sp.logprobs = v.as_bool(false);
                    } else if (v.is_number()) {
                        int64_t lv = v.as_int(0);
                        if (lv < 0 || lv > 20) throw std::invalid_argument("`logprobs` integer must be in [0, 20]");
                        sp.logprobs = true;
                        sp.top_logprobs = static_cast<int>(lv);
                    } else {
                        throw std::invalid_argument("`logprobs` must be a boolean or integer");
                    }
                } else if (k == "logit_bias") {
                    if (!v.is_object()) throw std::invalid_argument("`logit_bias` must be an object mapping token IDs to biases");
                    for (const auto& [bk, bv_j] : v.as_object()) {
                        if (!bv_j.is_number()) throw std::invalid_argument("`logit_bias` values must be numbers");
                        char* endp = nullptr;
                        long long tid = std::strtoll(bk.c_str(), &endp, 10);
                        if (bk.empty() || endp != bk.c_str() + bk.size() || tid < 0) {
                            throw std::invalid_argument("`logit_bias` keys must be non-negative integer token IDs");
                        }
                        double bv = bv_j.as_double(0.0);
                        if (!std::isfinite(bv) || bv < -100.0 || bv > 100.0) {
                            throw std::invalid_argument("`logit_bias` values must be in [-100, 100]");
                        }
                        sp.logit_bias.emplace_back(static_cast<int32_t>(tid), static_cast<float>(bv));
                    }
                }
                break;
            case 'm':
                if (k == "max_completion_tokens") {
                    if (!v.is_number()) throw std::invalid_argument("`max_completion_tokens` must be an integer");
                    int64_t mt = v.as_int(1024);
                    if (mt < 1) throw std::invalid_argument("`max_completion_tokens` must be >= 1");
                    sp.max_tokens = static_cast<int>(std::min<int64_t>(mt, std::numeric_limits<int>::max()));
                    has_max_completion_tokens = true;
                } else if (k == "max_tokens") {
                    if (!has_max_completion_tokens) {
                        if (!v.is_number()) throw std::invalid_argument("`max_tokens` must be an integer");
                        int64_t mt = v.as_int(1024);
                        if (mt < 1) throw std::invalid_argument("`max_tokens` must be >= 1");
                        sp.max_tokens = static_cast<int>(std::min<int64_t>(mt, std::numeric_limits<int>::max()));
                    }
                } else if (k == "min_p") {
                    if (!v.is_number()) throw std::invalid_argument("`min_p` must be a number");
                    double mp = v.as_double(0.0);
                    if (!std::isfinite(mp) || mp < 0.0 || mp > 1.0) throw std::invalid_argument("`min_p` must be in [0, 1]");
                    sp.min_p = static_cast<float>(mp);
                } else if (k == "min_tokens") {
                    if (!v.is_number()) throw std::invalid_argument("`min_tokens` must be an integer");
                    int64_t mnt = v.as_int(0);
                    if (mnt < 0) throw std::invalid_argument("`min_tokens` must be >= 0");
                    sp.min_tokens = static_cast<int>(std::min<int64_t>(mnt, std::numeric_limits<int>::max()));
                }
                break;
            case 'n':
                if (k == "n") {
                    if (!v.is_number()) throw std::invalid_argument("`n` must be an integer");
                    int64_t nv = v.as_int(1);
                    if (nv < 1 || nv > 64) throw std::invalid_argument("`n` must be in [1, 64]");
                    sp.n = static_cast<int>(nv);
                }
                break;
            case 'p':
                if (k == "presence_penalty") {
                    if (!v.is_number()) throw std::invalid_argument("`presence_penalty` must be a number");
                    double pp = v.as_double(0.0);
                    if (!std::isfinite(pp) || pp < -2.0 || pp > 2.0) throw std::invalid_argument("`presence_penalty` must be in [-2, 2]");
                    sp.presence_penalty = static_cast<float>(pp);
                } else if (k == "parallel_tool_calls") {
                    if (v.is_bool()) sp.parallel_tool_calls = v.as_bool(true);
                }
                break;
            case 'r':
                if (k == "repetition_penalty") {
                    if (!v.is_number()) throw std::invalid_argument("`repetition_penalty` must be a number");
                    double rp = v.as_double(1.0);
                    if (!std::isfinite(rp) || rp <= 0.0) throw std::invalid_argument("`repetition_penalty` must be > 0");
                    sp.repetition_penalty = static_cast<float>(rp);
                } else if (k == "reasoning_effort") {
                    if (v.is_string()) {
                        std::string eff = lower_str(v.as_string());
                        if (eff == "none" || eff == "off") { if (!has_enable_thinking) sp.enable_thinking = false; }
                        else if (eff == "low" || eff == "medium" || eff == "high" || eff == "max") { if (!has_enable_thinking) sp.enable_thinking = true; }
                        else throw std::invalid_argument("Unsupported `reasoning_effort`: '" + eff + "'");
                    }
                }
                break;
            case 's':
                if (k == "seed") {
                    if (!v.is_number()) throw std::invalid_argument("`seed` must be an integer");
                    sp.seed = static_cast<uint64_t>(v.as_int());
                } else if (k == "skip_special_tokens") {
                    if (v.is_bool()) sp.skip_special_tokens = v.as_bool(true);
                } else if (k == "stop") {
                    if (v.is_string()) {
                        if (!v.as_string().empty()) sp.stop.push_back(v.as_string());
                    } else if (v.is_array()) {
                        for (const auto& s : v.as_array()) {
                            if (s.is_string() && !s.as_string().empty()) sp.stop.push_back(s.as_string());
                        }
                    } else {
                        throw std::invalid_argument("`stop` must be a string, array of strings, or null");
                    }
                } else if (k == "stop_token_ids") {
                    if (!v.is_array()) throw std::invalid_argument("`stop_token_ids` must be an array of integers");
                    for (const auto& s : v.as_array()) {
                        if (!s.is_number()) throw std::invalid_argument("`stop_token_ids` elements must be integers");
                        sp.stop_token_ids.push_back(static_cast<int32_t>(s.as_int()));
                    }
                }
                break;
            case 't':
                if (k == "temperature") {
                    if (!v.is_number()) throw std::invalid_argument("`temperature` must be a number");
                    double t = v.as_double(0.7);
                    if (!std::isfinite(t) || t < 0.0) throw std::invalid_argument("`temperature` must be a finite non-negative number");
                    sp.temperature = static_cast<float>(t);
                } else if (k == "top_p") {
                    if (!v.is_number()) throw std::invalid_argument("`top_p` must be a number");
                    double tp = v.as_double(1.0);
                    if (!std::isfinite(tp) || tp <= 0.0 || tp > 1.0) throw std::invalid_argument("`top_p` must be in (0, 1]");
                    sp.top_p = static_cast<float>(tp);
                } else if (k == "top_k") {
                    if (!v.is_number()) throw std::invalid_argument("`top_k` must be an integer");
                    int64_t tk = v.as_int(-1);
                    if (tk < -1) throw std::invalid_argument("`top_k` must be -1, 0 (disabled), or >= 1");
                    sp.top_k = static_cast<int>(std::min<int64_t>(tk, 1048576));
                } else if (k == "top_logprobs") {
                    if (!v.is_number()) throw std::invalid_argument("`top_logprobs` must be an integer");
                    int64_t tlp = v.as_int(0);
                    if (tlp < 0 || tlp > 20) throw std::invalid_argument("`top_logprobs` must be in [0, 20]");
                    sp.top_logprobs = static_cast<int>(tlp);
                    if (tlp > 0) sp.logprobs = true;
                }
                break;
            default:
                break;
        }
    }
    if (!has_enable_thinking && chat_template_kwargs != nullptr &&
        chat_template_kwargs->contains("enable_thinking") && chat_template_kwargs->at("enable_thinking").is_bool()) {
        sp.enable_thinking = chat_template_kwargs->at("enable_thinking").as_bool(true);
    }
    return sp;
}

/// Parse OpenAI `response_format`, `guided_json`, `guided_regex`/`regex`, `guided_choice`,
/// `guided_grammar`/`ebnf`, `structural_tag`, and grammar-enforced `tool_choice` into a
/// unified `GrammarConstraintSpec`. Throws `std::invalid_argument` on invalid inputs (-> HTTP 400).
GrammarConstraintSpec parse_grammar_constraint(
    const Json& body,
    const Json& tools,
    const Json& tool_choice,
    const std::string& tool_parser_name,
    const SamplingParams& sp,
    bool is_chat,
    bool has_reasoning_parser) {
    GrammarConstraintSpec spec;
    // Fast-path exit for normal requests with no tools and no grammar keys (skips 10 RB-tree lookups!)
    if (tools.empty() && body.is_object()) {
        bool maybe_grammar = false;
        for (const auto& [k, v] : body.as_object()) {
            if (!v.is_null() && !k.empty()) {
                char c = k[0];
                if (c == 'r' || c == 'g' || c == 'j' || c == 'e' || c == 's') {
                    if (k == "response_format" || k == "guided_json" || k == "json_schema" ||
                        k == "guided_regex" || k == "regex" || k == "guided_choice" ||
                        k == "guided_grammar" || k == "ebnf" || k == "structural_tag") {
                        maybe_grammar = true;
                        break;
                    }
                }
            }
        }
        if (!maybe_grammar) return spec;
    }
    const bool wrap_think = is_chat && has_reasoning_parser && sp.enable_thinking;
    // 1. OpenAI `response_format`
    if (body.contains("response_format") && !body.at("response_format").is_null()) {
        const Json& rf = body.at("response_format");
        if (!rf.is_object() || !rf.contains("type") || !rf.at("type").is_string()) {
            throw std::invalid_argument("`response_format` must be an object with string `type`");
        }
        const std::string& rtype = rf.at("type").as_string();
        if (rtype == "text") {
            // Unconstrained text
        } else if (rtype == "json_object") {
            spec.kind = GrammarConstraintSpec::Kind::JsonObject;
            spec.allow_thinking_prefix = wrap_think;
        } else if (rtype == "json_schema") {
            if (!rf.contains("json_schema") || !rf.at("json_schema").is_object()) {
                throw std::invalid_argument("`response_format.json_schema` must be an object");
            }
            const Json& js = rf.at("json_schema");
            if (!js.contains("schema") || js.at("schema").is_null()) {
                throw std::invalid_argument("`response_format.json_schema.schema` is required");
            }
            const Json& schema_val = js.at("schema");
            std::string schema_str;
            if (schema_val.is_string()) {
                Json parsed = Json::parse(schema_val.as_string());
                GrammarEngine::validate_json_schema(parsed);
                schema_str = parsed.dump();
            } else if (schema_val.is_object() || schema_val.is_bool()) {
                GrammarEngine::validate_json_schema(schema_val);
                schema_str = schema_val.dump();
            } else {
                throw std::invalid_argument("`response_format.json_schema.schema` must be a JSON object or JSON string");
            }
            spec.kind = GrammarConstraintSpec::Kind::JsonSchema;
            spec.payload = std::move(schema_str);
            spec.strict_mode = js.contains("strict") && js.at("strict").is_bool() ? js.at("strict").as_bool(true) : true;
            spec.allow_thinking_prefix = wrap_think;
        } else if (rtype == "structural_tag") {
            spec.kind = GrammarConstraintSpec::Kind::StructuralTag;
            spec.payload = rf.dump();
        } else {
            throw std::invalid_argument("Unsupported `response_format.type`: '" + rtype +
                                        "' (expected text|json_object|json_schema|structural_tag)");
        }
    }

    // 2. SGLang / vLLM guided decoding extensions (`guided_json`, `guided_regex`/`regex`, `guided_choice`, `guided_grammar`/`ebnf`)
    if (!spec.active() && body.contains("guided_json") && !body.at("guided_json").is_null()) {
        const Json& gj = body.at("guided_json");
        Json parsed = gj.is_string() ? Json::parse(gj.as_string()) : gj;
        GrammarEngine::validate_json_schema(parsed);
        spec.kind = GrammarConstraintSpec::Kind::JsonSchema;
        spec.payload = parsed.dump();
        spec.allow_thinking_prefix = wrap_think;
    }
    if (!spec.active() && body.contains("json_schema") && !body.at("json_schema").is_null()) {
        const Json& gj = body.at("json_schema");
        Json parsed = gj.is_string() ? Json::parse(gj.as_string()) : gj;
        GrammarEngine::validate_json_schema(parsed);
        spec.kind = GrammarConstraintSpec::Kind::JsonSchema;
        spec.payload = parsed.dump();
        spec.allow_thinking_prefix = wrap_think;
    }
    if (!spec.active()) {
        const char* rx_key = body.contains("guided_regex") ? "guided_regex" : (body.contains("regex") ? "regex" : nullptr);
        if (rx_key && !body.at(rx_key).is_null()) {
            if (!body.at(rx_key).is_string() || body.at(rx_key).as_string().empty()) {
                throw std::invalid_argument(std::string("`") + rx_key + "` must be a non-empty string");
            }
            spec.kind = GrammarConstraintSpec::Kind::Regex;
            spec.payload = body.at(rx_key).as_string();
            spec.allow_thinking_prefix = wrap_think;
        }
    }
    if (!spec.active() && body.contains("guided_choice") && !body.at("guided_choice").is_null()) {
        const Json& gc = body.at("guided_choice");
        if (!gc.is_array() || gc.empty()) {
            throw std::invalid_argument("`guided_choice` must be a non-empty array of strings");
        }
        spec.kind = GrammarConstraintSpec::Kind::Choice;
        for (const auto& item : gc.as_array()) {
            if (!item.is_string()) throw std::invalid_argument("`guided_choice` elements must be strings");
            spec.choices.push_back(item.as_string());
        }
        spec.allow_thinking_prefix = wrap_think;
    }
    if (!spec.active()) {
        const char* eb_key = body.contains("guided_grammar") ? "guided_grammar"
                             : (body.contains("ebnf") ? "ebnf" : nullptr);
        if (eb_key && !body.at(eb_key).is_null()) {
            if (!body.at(eb_key).is_string() || body.at(eb_key).as_string().empty()) {
                throw std::invalid_argument(std::string("`") + eb_key + "` must be a non-empty string");
            }
            spec.kind = GrammarConstraintSpec::Kind::Ebnf;
            spec.payload = body.at(eb_key).as_string();
            spec.allow_thinking_prefix = wrap_think;
        }
    }
    if (!spec.active() && body.contains("structural_tag") && !body.at("structural_tag").is_null()) {
        const Json& st = body.at("structural_tag");
        spec.kind = GrammarConstraintSpec::Kind::StructuralTag;
        spec.payload = st.is_string() ? st.as_string() : st.dump();
    }

    // 3. Grammar-enforced `tool_choice` (`"required"` or named function object)
    if (!spec.active() && is_chat && tools.is_array() && !tools.empty()) {
        spec = GrammarEngine::build_tool_choice_constraint(
            tools, tool_choice, tool_parser_name, sp.parallel_tool_calls, wrap_think);
    }
    return spec;
}

Json token_bytes_json_array(const std::string& raw) {
    Json arr = Json::array();
    for (unsigned char c : raw) arr.push_back(static_cast<int64_t>(c));
    return arr;
}

Json make_chat_logprobs_json(const std::vector<TokenLogprobInfo>& lps, const ModelPackage& model) {
    Json content = Json::array();
    for (const auto& lp : lps) {
        std::string tok_str = model.token_bytes(lp.token_id);
        Json item = Json::object();
        item["token"] = tok_str;
        item["logprob"] = static_cast<double>(lp.logprob);
        item["bytes"] = token_bytes_json_array(tok_str);
        Json tops = Json::array();
        for (const auto& top : lp.top_logprobs) {
            std::string tstr = model.token_bytes(top.token_id);
            Json te = Json::object();
            te["token"] = tstr;
            te["logprob"] = static_cast<double>(top.logprob);
            te["bytes"] = token_bytes_json_array(tstr);
            tops.push_back(std::move(te));
        }
        item["top_logprobs"] = std::move(tops);
        content.push_back(std::move(item));
    }
    Json out = Json::object();
    out["content"] = std::move(content);
    return out;
}

Json make_text_completion_logprobs_json(
    const std::vector<TokenLogprobInfo>& lps, const ModelPackage& model, int start_offset = 0) {
    Json tokens = Json::array();
    Json token_logprobs = Json::array();
    Json top_logprobs = Json::array();
    Json text_offset = Json::array();
    int off = start_offset;
    for (const auto& lp : lps) {
        std::string tok_str = model.token_bytes(lp.token_id);
        tokens.push_back(tok_str);
        token_logprobs.push_back(static_cast<double>(lp.logprob));
        text_offset.push_back(off);
        off += static_cast<int>(tok_str.size());
        if (!lp.top_logprobs.empty()) {
            Json tm = Json::object();
            for (const auto& top : lp.top_logprobs) {
                tm[model.token_bytes(top.token_id)] = static_cast<double>(top.logprob);
            }
            top_logprobs.push_back(std::move(tm));
        } else {
            top_logprobs.push_back(nullptr);
        }
    }
    Json out = Json::object();
    out["tokens"] = std::move(tokens);
    out["token_logprobs"] = std::move(token_logprobs);
    out["top_logprobs"] = std::move(top_logprobs);
    out["text_offset"] = std::move(text_offset);
    return out;
}

std::string resolve_request_model_name(const Json& body, const std::string& fallback) {
    if (body.contains("model") && body.at("model").is_string() && !body.at("model").as_string().empty()) {
        return body.at("model").as_string();
    }
    return fallback;
}

bool parse_stream_include_usage(const Json& body) {
    if (body.contains("stream_options") && body.at("stream_options").is_object()) {
        const Json& so = body.at("stream_options");
        if (so.contains("include_usage") && so.at("include_usage").is_bool()) {
            return so.at("include_usage").as_bool(true);
        }
    }
    return true;
}

constexpr auto kMinSseEmitInterval = std::chrono::milliseconds(1);  // 1ms coalescing (0ms delay on >=4ms GPU steps, merges sub-ms mock bursts)

Json make_usage_json(int prompt_tokens, int completion_tokens, int cached_tokens, int reasoning_tokens = 0) {
    Json pd = Json::object();
    pd["cached_tokens"] = cached_tokens;
    Json cd = Json::object();
    cd["reasoning_tokens"] = reasoning_tokens;
    Json usage = Json::object();
    usage["prompt_tokens"] = prompt_tokens;
    usage["completion_tokens"] = completion_tokens;
    usage["total_tokens"] = prompt_tokens + completion_tokens;
    usage["prompt_tokens_details"] = std::move(pd);
    usage["completion_tokens_details"] = std::move(cd);
    return usage;
}

void apply_request_controls(const Json& body, std::string_view timeout_hdr, GenerationRequest& greq) {
    bool has_disable_pc = false;
    bool has_timeout = false;
    if (body.is_object()) {
        for (const auto& [k, v] : body.as_object()) {
            if (k.empty()) continue;
            switch (k[0]) {
                case 'c':
                    if (k == "cache_salt" && v.is_string()) greq.cache_salt = v.as_string();
                    break;
                case 'd':
                    if (k == "disable_prefix_cache" && v.is_bool()) {
                        greq.disable_prefix_cache = v.as_bool(false);
                        has_disable_pc = true;
                    }
                    break;
                case 'i':
                    if (!has_disable_pc && k == "ignore_prefix_cache" && v.is_bool()) {
                        greq.disable_prefix_cache = v.as_bool(false);
                    }
                    break;
                case 'p':
                    if (k == "priority" && v.is_number()) {
                        greq.priority = static_cast<int>(std::clamp<int64_t>(v.as_int(), -1000, 1000));
                    }
                    break;
                case 't':
                    if (k == "timeout_ms" && v.is_number()) {
                        greq.timeout_ms = static_cast<int>(std::max<int64_t>(0, v.as_int()));
                        has_timeout = true;
                    }
                    break;
                case 'r':
                    if (!has_timeout && k == "request_timeout_ms" && v.is_number()) {
                        greq.timeout_ms = static_cast<int>(std::max<int64_t>(0, v.as_int()));
                        has_timeout = true;
                    }
                    break;
                default:
                    break;
            }
        }
    }
    if (!has_timeout && !timeout_hdr.empty()) {
        size_t parsed = 0;
        if (parse_strict_size_t(timeout_hdr, parsed)) {
            greq.timeout_ms = static_cast<int>(std::min<size_t>(parsed, 3600000));
        }
    }
}

void append_metric_header(std::ostream& out, std::string_view name, std::string_view type, std::string_view help) {
    out << "# HELP " << name << ' ' << help << '\n'
        << "# TYPE " << name << ' ' << type << '\n';
}

void append_label_value(std::string& out, std::string_view value) {
    for (char c : value) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            default:   out += c;
        }
    }
}

void append_histogram_samples(std::ostream& out, std::string_view name, std::string_view labels,
                              const Json& h, bool milliseconds = false) {
    const auto& bounds = h.at(milliseconds ? "bounds_ms" : "bounds").as_array();
    const auto& counts = h.at("counts").as_array();
    for (size_t i = 0; i < counts.size(); ++i) {
        out << name << "_bucket{" << labels << (labels.empty() ? "" : ",") << "le=\"";
        if (i < bounds.size()) out << bounds[i].as_double();
        else out << "+Inf";
        out << "\"} " << counts[i].as_int() << '\n';
    }
    const char* open = labels.empty() ? "" : "{";
    const char* close = labels.empty() ? " " : "} ";
    out << name << "_sum" << open << labels << close << h.at(milliseconds ? "sum_ms" : "sum").as_double() << '\n'
        << name << "_count" << open << labels << close << h.at("count").as_int() << '\n';
}

void merge_output_delta(EngineOutputDelta& dst, EngineOutputDelta&& src) {
    if (dst.request_id.empty()) dst.request_id = std::move(src.request_id);
    if (!src.new_token_ids.empty()) {
        dst.new_token_ids.insert(dst.new_token_ids.end(), src.new_token_ids.begin(), src.new_token_ids.end());
    }
    if (!src.token_logprobs.empty()) {
        dst.token_logprobs.insert(dst.token_logprobs.end(), std::make_move_iterator(src.token_logprobs.begin()),
                                  std::make_move_iterator(src.token_logprobs.end()));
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
    if (src.reasoning_tokens > dst.reasoning_tokens) dst.reasoning_tokens = src.reasoning_tokens;
    if (src.cached_tokens > 0) dst.cached_tokens = src.cached_tokens;
    if (src.accepted_spec_tokens > dst.accepted_spec_tokens) dst.accepted_spec_tokens = src.accepted_spec_tokens;
    if (src.spec_steps > dst.spec_steps) dst.spec_steps = src.spec_steps;
    if (src.ttft_ms > 0.0) dst.ttft_ms = src.ttft_ms;
    if (src.decode_ms > 0.0) dst.decode_ms = src.decode_ms;
    if (src.e2e_ms > 0.0) dst.e2e_ms = src.e2e_ms;
}

}  // namespace

struct HttpServer::Reactor {
    HttpServer& server;
    int listen_fd = -1;
    bool owns_listen_fd = false;
    std::shared_ptr<Inbox> inbox = std::make_shared<Inbox>();
    const int ep = ::epoll_create1(EPOLL_CLOEXEC);
    std::thread thread;
    ReactorMetrics metrics;
    struct FdSlot {
        uint32_t gen = 0;
        std::shared_ptr<Connection> conn;
    };
    // O(1) fd-indexed connection table with 32-bit generation counter (zero hashing, 100% ABA-safe).
    // Client IDs pack `(gen << 32) | fd` with `gen >= 1`, so sentinels 0/1/2 never collide.
    uint32_t next_gen = 1;
    std::vector<FdSlot> fd_slots;
    std::vector<int> active_fds;
    size_t inflight_reqs = 0;
    std::multimap<Clock::time_point, uint64_t> timers;
    std::vector<uint64_t> ready;
    std::vector<DeltaEvent> batch, merged;
    Clock::time_point loop_now = Clock::now();
    int64_t loop_unix_sec = coarse_unix_seconds();

    explicit Reactor(HttpServer& s) : server(s) {
        fd_slots.resize(256);
        active_fds.reserve(128);
        ready.reserve(64);
        batch.reserve(16);
        merged.reserve(16);
    }
    ~Reactor() {
        if (ep >= 0) ::close(ep);
        if (owns_listen_fd && listen_fd >= 0) ::close(listen_fd);
    }

    inline Connection* lookup(uint64_t id) {
        const uint32_t fd = static_cast<uint32_t>(id & 0xFFFFFFFFu);
        const uint32_t gen = static_cast<uint32_t>(id >> 32);
        if (fd < fd_slots.size() && fd_slots[fd].gen == gen) return fd_slots[fd].conn.get();
        return nullptr;
    }

    bool watch(int op, int fd, uint32_t flags, uint64_t id) {
        epoll_event ev{};
        ev.events = flags;
        ev.data.u64 = id;
        return ::epoll_ctl(ep, op, fd, &ev) == 0;
    }
    void init(int lfd, bool own_lfd) {
        listen_fd = lfd;
        owns_listen_fd = own_lfd;
        const uint32_t lflags = own_lfd ? static_cast<uint32_t>(EPOLLIN) : static_cast<uint32_t>(EPOLLIN | EPOLLEXCLUSIVE);
        if (!watch(EPOLL_CTL_ADD, listen_fd, lflags, 0) ||
            !watch(EPOLL_CTL_ADD, inbox->fd, EPOLLIN, 1) ||
            !watch(EPOLL_CTL_ADD, server.shutdown_fd_, EPOLLIN, 2))
            throw std::system_error(errno, std::generic_category(), "register HTTP reactor");
    }
    void accept_clients() {
        for (int i = 0; i < 64; ++i) {
            int fd = ::accept4(listen_fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (fd < 0) {
                if (errno == EINTR || errno == ECONNABORTED) continue;
                break;
            }
            int one = 1;
            (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
            (void)::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
            if (static_cast<size_t>(fd) >= fd_slots.size()) fd_slots.resize(static_cast<size_t>(fd) + 64);
            uint32_t gen = next_gen++;
            if (gen == 0) gen = next_gen++;
            const uint64_t cid = (static_cast<uint64_t>(gen) << 32) | static_cast<uint32_t>(fd);
            auto c = std::make_shared<Connection>(fd, cid, inbox, &metrics);
            c->last_read = c->last_write = c->header_since = loop_now;
            if (!watch(EPOLL_CTL_ADD, fd, c->interests, cid)) { ::close(fd); continue; }
            c->active_fd_idx = static_cast<int>(active_fds.size());
            active_fds.push_back(fd);
            fd_slots[static_cast<size_t>(fd)].gen = gen;
            fd_slots[static_cast<size_t>(fd)].conn = std::move(c);
            server.active_connections_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    void drop(Connection& c) {
        if (c.outstanding > 0 && inflight_reqs >= c.outstanding) inflight_reqs -= c.outstanding;
        c.cancel(server.scheduler_);
        const int fd = c.fd;
        const int idx = c.active_fd_idx;
        if (idx >= 0 && static_cast<size_t>(idx) < active_fds.size()) {
            int last_fd = active_fds.back();
            active_fds[static_cast<size_t>(idx)] = last_fd;
            active_fds.pop_back();
            if (last_fd != fd && static_cast<size_t>(last_fd) < fd_slots.size() && fd_slots[static_cast<size_t>(last_fd)].conn) {
                fd_slots[static_cast<size_t>(last_fd)].conn->active_fd_idx = idx;
            }
        }
        ::close(fd);
        if (static_cast<size_t>(fd) < fd_slots.size()) {
            fd_slots[static_cast<size_t>(fd)].gen = 0;
            fd_slots[static_cast<size_t>(fd)].conn.reset();
        }
        server.active_connections_.fetch_sub(1, std::memory_order_relaxed);
    }

    // Incremental zero-copy parsing: method/path/version/headers/body stay as string_views
    // into c.input; if c.input reallocates while reading a multi-recv body, headers are
    // re-indexed from [hdr_start, hdr_len) right before dispatch().
    bool parse(Connection& c) {
        Response res{server, c.req, c};
        auto fail = [&](int status, const char* reason, const char* msg) {
            res.error(status, reason, msg, true);
            return false;
        };
        for (;;) {
            const std::string_view bytes(c.input.data() + c.cursor, c.input.size() - c.cursor);
            switch (c.phase) {
            case Connection::Headers: {
                auto end = bytes.find("\r\n\r\n", c.search);
                if (end == bytes.npos ? bytes.size() > kMaxHeaderBytes + 3 : end > kMaxHeaderBytes)
                    return fail(431, "Request Header Fields Too Large", "HTTP header exceeds 1 MiB limit");
                if (end == bytes.npos) { c.search = bytes.size() > 3 ? bytes.size() - 3 : 0; return false; }
                c.hdr_start = c.cursor;
                c.hdr_len = end;
                c.hdr_base_ptr = c.input.data();
                c.is_chunked = false;
                if (!server.parse_headers(res, c.req, bytes.substr(0, end))) return false;
                c.cursor += end + 4;
                c.search = 0;
                if (auto exp = c.req.find_header("expect"); !exp.empty() && header_has_token(exp, "100-continue"))
                    c.append("HTTP/1.1 100 Continue\r\n\r\n");
                if (c.req.has_header("transfer-encoding")) {
                    auto te = c.req.find_header("transfer-encoding");
                    if (!header_has_token(te, "chunked")) {
                        res.error(501, "Not Implemented", "Unsupported Transfer-Encoding: " + std::string(te), true);
                        return false;
                    }
                    c.is_chunked = true;
                    c.phase = Connection::ChunkSize;
                    break;
                }
                c.remaining = 0;
                if (c.req.has_header("content-length")) {
                    auto cl = c.req.find_header("content-length");
                    if (!parse_strict_size_t(cl, c.remaining))
                        return fail(400, "Bad Request", "Invalid Content-Length header");
                }
                if (c.remaining > kMaxBodyBytes) return fail(413, "Payload Too Large", "Request body exceeds 64 MiB limit");
                c.body_start = c.cursor;
                c.body_len = c.remaining;
                if (c.remaining == 0) {
                    c.req.body_view = {};
                    return true;
                }
                if (c.input.size() - c.cursor >= c.remaining) {
                    c.req.body_view = std::string_view(c.input.data() + c.body_start, c.body_len);
                    c.cursor += c.remaining;
                    c.remaining = 0;
                    return true;
                }
                if (c.input.capacity() < c.body_start + c.body_len) {
                    c.input.reserve(c.body_start + c.body_len);
                }
                c.phase = Connection::Body;
                return false;
            }
            case Connection::Trailers:
            case Connection::ChunkSize: {
                auto end = bytes.find("\r\n", c.search);
                auto size = end == bytes.npos ? bytes.size() : end;
                if (c.phase == Connection::Trailers) {
                    if (size + c.trailer_bytes > kMaxHeaderBytes)
                        return fail(400, "Bad Request", "Malformed chunked trailer");
                } else if (size > 1024) return fail(400, "Bad Request", "Malformed chunked transfer header");
                if (end == bytes.npos) { c.search = bytes.empty() ? 0 : bytes.size() - 1; return false; }
                c.search = 0;
                c.cursor += end + 2;
                if (c.phase == Connection::Trailers) {
                    if (!end) {
                        c.req.body_view = c.req.chunked_body;
                        return true;
                    }
                    c.trailer_bytes += end + 2;
                    break;
                }
                auto hex = bytes.substr(0, end);
                hex = hex.substr(0, hex.find(';'));
                while (!hex.empty() && (hex.front() == ' ' || hex.front() == '\t')) hex.remove_prefix(1);
                while (!hex.empty() && (hex.back() == ' ' || hex.back() == '\t')) hex.remove_suffix(1);
                if (hex.empty()) return fail(400, "Bad Request", "Empty chunk size");
                auto [ptr, err] = std::from_chars(hex.data(), hex.data() + hex.size(), c.remaining, 16);
                if (err != std::errc{} || ptr != hex.data() + hex.size()) return fail(400, "Bad Request", "Invalid hex chunk size");
                if (c.remaining > kMaxBodyBytes - c.req.chunked_body.size())
                    return fail(413, "Payload Too Large", "Request body exceeds 64 MiB limit");
                c.phase = c.remaining ? Connection::ChunkData : Connection::Trailers;
                break;
            }
            case Connection::Body: {
                const size_t avail = c.input.size() - c.body_start;
                if (avail < c.body_len) {
                    c.cursor = c.input.size();
                    c.remaining = c.body_len - avail;
                    return false;
                }
                if (c.input.data() != c.hdr_base_ptr) {
                    c.hdr_base_ptr = c.input.data();
                    if (!server.parse_headers(res, c.req, std::string_view(c.input.data() + c.hdr_start, c.hdr_len)))
                        return false;
                }
                c.req.body_view = std::string_view(c.input.data() + c.body_start, c.body_len);
                c.cursor = c.body_start + c.body_len;
                c.remaining = 0;
                return true;
            }
            case Connection::ChunkData: {
                const size_t n = std::min(bytes.size(), c.remaining);
                c.req.chunked_body.append(bytes.data(), n);
                c.cursor += n;
                c.remaining -= n;
                if (c.remaining) return false;
                c.phase = Connection::ChunkEnd;
                break;
            }
            case Connection::ChunkEnd:
                if (bytes.size() < 2) return false;
                if (!bytes.starts_with("\r\n")) return fail(400, "Bad Request", "Missing CRLF after chunk payload");
                c.cursor += 2;
                c.phase = Connection::ChunkSize;
                break;
            default: return false;
            }
        }
    }

    bool drive(Connection& c, uint32_t flags) {
        if (flags & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) return false;
        if ((flags & EPOLLIN) && c.phase < Connection::Serving) {
            // In-place recv directly into c.input (zero intermediate 16KB stack buffer copy!)
            // Drain up to 16 x 64-128KB chunks directly into c.input so 120KB-1MB prompts finish in ONE epoll_wait!
            for (int rd = 0; rd < 16; ++rd) {
                const size_t cur_sz = c.input.size();
                const size_t want = (c.phase == Connection::Body && c.remaining > 0)
                                        ? std::min<size_t>(std::max<size_t>(c.remaining, 65536), 262144)
                                        : (rd == 0 ? 65536 : 131072);
                c.input.resize(cur_sz + want);
                ssize_t n;
                do { n = ::recv(c.fd, c.input.data() + cur_sz, want, 0); } while (n < 0 && errno == EINTR);
                if (n > 0) {
                    c.input.resize(cur_sz + static_cast<size_t>(n));
                    c.last_read = loop_now;
                    if (c.phase == Connection::Headers && cur_sz == 0) c.header_since = loop_now;
                    if (static_cast<size_t>(n) < want) break;
                } else {
                    c.input.resize(cur_sz);
                    if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) return false;
                    break;
                }
            }
        }
        // Parse & dispatch all complete (possibly pipelined) requests before flushing output once.
        bool close_now = false;
        for (;;) {
            if (c.phase < Connection::Serving && parse(c)) {
                if (c.is_chunked && c.input.data() != c.hdr_base_ptr) {
                    Response res{server, c.req, c};
                    c.hdr_base_ptr = c.input.data();
                    if (!server.parse_headers(res, c.req, std::string_view(c.input.data() + c.hdr_start, c.hdr_len)))
                        break;
                }
                c.phase = Connection::Serving;
                const size_t prev_out = c.outstanding;
                server.dispatch(c, loop_unix_sec);
                if (c.outstanding > prev_out) inflight_reqs += (c.outstanding - prev_out);
            }
            if (c.phase != Connection::Reply) break;
            if (c.close_after) { close_now = true; break; }
            c.req.reset();
            c.phase = Connection::Headers;
            c.committed = false;
            c.streaming = false;
            c.timer_armed = false;
            c.has_done_hint.store(false, std::memory_order_relaxed);
            c.search = c.trailer_bytes = 0;
            c.header_since = c.last_read = loop_now;
            if (c.cursor == c.input.size()) {
                if (c.input.capacity() > 131072) std::string{}.swap(c.input);
                else c.input.clear();
                c.cursor = 0;
                break;
            }
            if (c.output.size() - c.sent >= 65536) break;
        }
        if (!c.output.empty()) {
            ssize_t n;
            do { n = ::send(c.fd, c.output.data() + c.sent, c.output.size() - c.sent, MSG_NOSIGNAL); }
            while (n < 0 && errno == EINTR);
            if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) return false;
            if (n > 0) {
                c.sent += static_cast<size_t>(n);
                c.last_write = loop_now;
                if (c.sent >= c.output.size()) {
                    c.output.clear();
                    c.sent = 0;
                }
            }
        }
        if (close_now && c.sent >= c.output.size()) return false;
        if (c.cursor && c.phase == Connection::Headers) {
            if (c.cursor == c.input.size()) {
                if (c.input.capacity() > 524288) std::string{}.swap(c.input);
                else c.input.clear();
            } else {
                c.input.erase(0, c.cursor);
            }
            c.cursor = 0;
        }
        uint32_t events = EPOLLRDHUP;
        if (c.phase < Connection::Serving) events |= EPOLLIN;
        if (c.sent < c.output.size()) events |= EPOLLOUT;
        if (events == c.interests) return true;
        c.interests = events;
        return watch(EPOLL_CTL_MOD, c.fd, events, c.id);
    }

    // Timer/notification delivery is serialized with parsing, writes and teardown.
    // No borrowed response or socket crosses the scheduler/reactor boundary.
    void deliver(Connection& c, bool expired = false) {
        if (!c.render) return;
        const bool done_ready = c.has_done_hint.load(std::memory_order_acquire);
        if (!expired && !done_ready && c.streaming && loop_now < c.next_emit) {
            if (!c.timer_armed) { timers.emplace(c.next_emit, c.id); c.timer_armed = true; }
            return;
        }
        {
            std::lock_guard lock(c.mailbox_mu);
            batch.swap(c.pending);
            c.has_done_hint.store(false, std::memory_order_relaxed);
            if (expired) ++c.epoch;
        }
        size_t completed_here = 0;
        for (const auto& e : batch) {
            if (e.done && !c.requests[e.choice_index].empty()) {
                c.requests[e.choice_index].clear();
                --c.outstanding;
                ++completed_here;
            }
        }
        if (expired) {
            for (size_t i = 0; i < c.requests.size(); ++i) if (!c.requests[i].empty()) {
                EngineOutputDelta d;
                d.finish_reason = FinishReason::Aborted;
                batch.push_back({static_cast<int>(i), std::move(d), true});
            }
            completed_here += c.outstanding;
            c.outstanding = 0;
        }
        if (completed_here > 0) inflight_reqs = (inflight_reqs >= completed_here) ? (inflight_reqs - completed_here) : 0;
        if (batch.empty()) return;
        bool done = !c.outstanding;
        if (c.streaming && batch.size() > 1) {
            std::array<int, 256> index;
            std::fill_n(index.begin(), c.requests.size(), -1);
            for (auto& e : batch) {
                int& slot = index[e.choice_index];
                if (slot < 0) {
                    slot = static_cast<int>(merged.size());
                    merged.push_back(std::move(e));
                } else merge_output_delta(merged[slot].delta, std::move(e.delta));
            }
            std::sort(merged.begin(), merged.end(), [](const auto& a, const auto& b) { return a.choice_index < b.choice_index; });
            c.render(merged, done);
            merged.clear();
        } else c.render(batch, done);
        batch.clear();
        if (done) {
            c.render = {};
            c.requests.clear();
            c.deadline = Clock::time_point::max();
        } else if (c.streaming) {
            c.next_emit = loop_now + kMinSseEmitInterval;
        }
    }

    void service(uint64_t id, uint32_t flags, bool deltas = false, bool expired = false) {
        Connection* cp = lookup(id);
        if (!cp) return;
        auto& c = *cp;
        try {
            if (deltas) deliver(c, expired);
            if ((!c.streaming || c.output.size() - c.sent <= kMaxBodyBytes) && drive(c, flags)) return;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[laminar] HTTP connection error: %s\n", e.what());
            batch.clear(); merged.clear();
        }
        drop(c);
    }

    void drain_inbox(bool read_efd) {
        if (read_efd) {
            uint64_t value;
            while (::read(inbox->fd, &value, sizeof(value)) < 0 && errno == EINTR) {}
        }
        {
            std::lock_guard lock(inbox->mu);
            ready.swap(inbox->ready);
            inbox->has_ready.store(false, std::memory_order_seq_cst);
            inbox->armed.store(false, std::memory_order_release);
        }
        for (auto key : ready) service(key, 0, true);
        ready.clear();
    }

    void loop() {
        epoll_event ev[128];
        loop_now = Clock::now();
        loop_unix_sec = coarse_unix_seconds();
        auto sweep = loop_now + std::chrono::milliseconds(200);
        auto active_until = loop_now;
        while (!server.stop_.load(std::memory_order_relaxed)) {
            // Hybrid active-burst poll (~80us): checks BOTH inbox->has_ready AND non-blocking epoll_wait(0)
            // so sibling clients on the same reactor never wait behind an inflight request, and zero
            // eventfd syscalls fire on the scheduler thread during bursts; idles in blocking epoll_wait at 0% CPU.
            int n = 0;
            bool got_work = false;
            if (inflight_reqs > 0 || loop_now < active_until) {
                const auto spin_end = loop_now + std::chrono::microseconds(80);
                while (!server.stop_.load(std::memory_order_relaxed)) {
                    if (inbox->has_ready.load(std::memory_order_acquire)) {
                        loop_now = Clock::now();
                        drain_inbox(false);
                        active_until = loop_now + std::chrono::microseconds(80);
                        got_work = true;
                    }
                    n = ::epoll_wait(ep, ev, 128, 0);
                    if (n > 0) { got_work = true; break; }
                    if (got_work) break;
                    for (int k = 0; k < 8; ++k) {
#if defined(__x86_64__) || defined(_M_X64)
                        __builtin_ia32_pause();
#endif
                    }
                    if (Clock::now() >= spin_end) break;
                }
            }
            if (!got_work) {
                auto next = timers.empty() ? sweep : std::min(sweep, timers.begin()->first);
                int ms = static_cast<int>(std::max<int64_t>(0, std::chrono::ceil<std::chrono::milliseconds>(next - loop_now).count()));
                inbox->reactor_sleeping.store(true, std::memory_order_seq_cst);
                if (inbox->has_ready.load(std::memory_order_seq_cst)) {
                    inbox->reactor_sleeping.store(false, std::memory_order_relaxed);
                    loop_now = Clock::now();
                    drain_inbox(false);
                    active_until = loop_now + std::chrono::microseconds(80);
                    continue;
                }
                n = ::epoll_wait(ep, ev, 128, ms);
                inbox->reactor_sleeping.store(false, std::memory_order_relaxed);
                if (n < 0 && errno != EINTR) break;
            }
            loop_now = Clock::now();
            loop_unix_sec = coarse_unix_seconds();
            if (n > 0) active_until = loop_now + std::chrono::microseconds(80);
            for (int i = 0; i < n && !server.stop_.load(std::memory_order_relaxed); ++i) {
                uint64_t id = ev[i].data.u64;
                if (id == 0) accept_clients();
                else if (id == 1) drain_inbox(true);
                else if (id != 2) service(id, ev[i].events);
            }
            if (inbox->has_ready.load(std::memory_order_acquire)) drain_inbox(false);
            while (!timers.empty() && timers.begin()->first <= loop_now) {
                auto key = timers.begin()->second;
                timers.erase(timers.begin());
                if (Connection* cp = lookup(key)) {
                    cp->timer_armed = false;
                    service(key, 0, true);
                }
            }
            if (loop_now >= sweep) {
                for (size_t i = 0; i < active_fds.size();) {
                    const int fd = active_fds[i];
                    Connection* cp = (static_cast<size_t>(fd) < fd_slots.size()) ? fd_slots[static_cast<size_t>(fd)].conn.get() : nullptr;
                    if (!cp) { ++i; continue; }
                    auto& c = *cp;
                    if ((c.phase == Connection::Headers && loop_now - c.header_since >= std::chrono::seconds(kSocketRecvTimeoutSec)) ||
                        (c.phase < Connection::Serving && loop_now - c.last_read >= std::chrono::seconds(kSocketRecvTimeoutSec)) ||
                        (!c.output.empty() && loop_now - c.last_write >= std::chrono::seconds(kSocketSendTimeoutSec))) {
                        drop(c);
                        continue;
                    }
                    if (c.phase == Connection::Serving && c.streaming && c.output.empty() &&
                        loop_now - c.last_write >= std::chrono::seconds(15)) {
                        static constexpr std::string_view kSseKeepaliveChunk = "d\r\n: keepalive\n\n\r\n";
                        c.append_no_ts(kSseKeepaliveChunk);
                        c.last_write = loop_now;
                        const size_t prev_sz = active_fds.size();
                        service(c.id, 0, false, false);
                        if (active_fds.size() < prev_sz) continue;
                    }
                    if (loop_now >= c.deadline) {
                        const size_t prev_sz = active_fds.size();
                        service(c.id, 0, true, true);
                        if (active_fds.size() < prev_sz) continue;
                    }
                    ++i;
                }
                sweep = loop_now + std::chrono::milliseconds(200);
            }
        }
        while (!active_fds.empty()) {
            const int fd = active_fds.back();
            if (static_cast<size_t>(fd) < fd_slots.size() && fd_slots[static_cast<size_t>(fd)].conn) {
                drop(*fd_slots[static_cast<size_t>(fd)].conn);
            } else {
                active_fds.pop_back();
            }
        }
    }
};

HttpServer::HttpServer(const LaminarConfig& cfg, ModelPackage& model, LaminarScheduler& scheduler)
    : cfg_(cfg), model_(model), scheduler_(scheduler) {
    resolved_model_name_ = cfg_.resolved_model_name();
    system_fingerprint_ = "fp_laminar_" + model_.model_type() + "_tp" + std::to_string(cfg_.tp_size);
    if (!cfg_.api_key.empty()) bearer_auth_expected_ = "Bearer " + cfg_.api_key;
    default_rp_name_ = cfg_.reasoning_parser.empty() ? model_.default_reasoning_parser() : cfg_.reasoning_parser;
    default_tp_name_ = cfg_.tool_call_parser.empty() ? model_.default_tool_call_parser() : cfg_.tool_call_parser;
    has_reasoning_parser_ = (!default_rp_name_.empty() && default_rp_name_ != "none");
    auto build_http_pre = [](size_t body_len) {
        std::string pre;
        pre.reserve(240);
        pre.append("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ");
        append_u64_dec(pre, body_len);
        pre.append(
            "\r\nAccess-Control-Allow-Origin: *"
            "\r\nAccess-Control-Allow-Headers: *"
            "\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS"
            "\r\nAccess-Control-Expose-Headers: X-Request-Id, Retry-After"
            "\r\nX-Request-Id: ");
        return pre;
    };
    // Pre-serialize immutable JSON responses once at startup (zero DOM allocs on hot GET routes).
    {
        Json h = Json::object();
        h["status"] = "ok";
        h["model"] = resolved_model_name_;
        h["runtime"] = model_.runtime_info();
        health_json_ = h.dump();
        health_http_pre_ = build_http_pre(health_json_.size());
    }
    {
        const std::string& rp_name = default_rp_name_;
        const std::string& tp_name = default_tp_name_;
        Json cap = Json::object();
        cap["chat_completions"] = true;
        cap["completions"] = true;
        cap["multi_prompt_completions"] = true;
        cap["reasoning"] = (!rp_name.empty() && rp_name != "none");
        cap["tool_calling"] = (!tp_name.empty() && tp_name != "none");
        cap["structured_outputs"] = GrammarEngine::available();
        cap["json_schema"] = GrammarEngine::available();
        cap["json_object"] = GrammarEngine::available();
        cap["regex"] = GrammarEngine::available();
        cap["logprobs"] = true;
        cap["multi_choice_n"] = true;
        cap["logit_bias"] = true;
        cap["cache_salt"] = true;
        cap["priority"] = true;
        cap["vision"] = model_.supports_vision();
        cap["audio"] = model_.supports_audio();
        cap["video"] = model_.supports_vision();
        cap["speculative"] = model_.supports_speculative();
        Json parsers = Json::object();
        parsers["reasoning"] = rp_name.empty() ? "none" : rp_name;
        parsers["tool_call"] = tp_name.empty() ? "none" : tp_name;
        Json card = Json::object();
        card["id"] = resolved_model_name_;
        card["object"] = "model";
        card["created"] = coarse_unix_seconds();
        card["owned_by"] = "laminar";
        card["max_model_len"] = cfg_.max_seq_len;
        card["capabilities"] = std::move(cap);
        card["parsers"] = std::move(parsers);
        model_card_json_ = card.dump();
        Json list = Json::object();
        list["object"] = "list";
        list["data"] = Json::array();
        list["data"].push_back(std::move(card));
        models_list_json_ = list.dump();
        models_http_pre_ = build_http_pre(models_list_json_.size());
    }
    {
        Json info = Json::object();
        info["model_path"] = cfg_.model_path;
        info["served_model_name"] = resolved_model_name_;
        info["model_type"] = model_.model_type();
        info["architecture"] = model_.hf_architecture();
        info["tp_size"] = cfg_.tp_size;
        info["max_seq_len"] = cfg_.max_seq_len;
        info["max_num_seqs"] = cfg_.max_num_seqs;
        info["max_waiting_requests"] = cfg_.max_waiting_requests;
        info["http_threads"] = cfg_.http_threads;
        info["enable_prefix_cache"] = cfg_.enable_prefix_cache;
        info["enable_speculative"] = cfg_.enable_speculative;
        info["system_fingerprint"] = system_fingerprint_;
        info["runtime"] = model_.runtime_info();
        server_info_json_ = info.dump();
        server_info_http_pre_ = build_http_pre(server_info_json_.size());
    }
    {
        loads_json_prefix_ = "{\"model\":\"";
        append_json_escaped(loads_json_prefix_, resolved_model_name_);
        loads_json_prefix_ += "\",\"max_num_seqs\":";
        append_i64_dec(loads_json_prefix_, cfg_.max_num_seqs);
        loads_json_prefix_ += ",\"max_waiting_requests\":";
        append_i64_dec(loads_json_prefix_, cfg_.max_waiting_requests);
    }
    shutdown_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (shutdown_fd_ < 0) throw std::system_error(errno, std::generic_category(), "HTTP shutdown eventfd");
}

HttpServer::~HttpServer() { stop(); ::close(shutdown_fd_); }

GrammarEngine* HttpServer::ensure_grammar_engine() {
    std::lock_guard<std::mutex> lk(grammar_mu_);
    if (grammar_engine_) return grammar_engine_.get();
    if (!GrammarEngine::available()) return nullptr;
    auto vocab = model_.encoded_vocab();
    const int V = model_.vocab_size();
    if (vocab.empty() && V > 0) {
        // Fallback: synthesize decoded vocab table via decode_tokens() for lightweight/mock ModelPackages
        vocab.resize(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) vocab[i] = model_.token_bytes(i);
    }
    if (vocab.empty()) return nullptr;
    if (static_cast<int>(vocab.size()) < V) vocab.resize(static_cast<size_t>(V));
    std::vector<int32_t> stops(model_.eos_token_ids().begin(), model_.eos_token_ids().end());
    const auto enc = (!model_.encoded_vocab().empty() && model_.vocab_is_byte_level())
                         ? GrammarEngine::VocabEncoding::ByteLevel
                         : GrammarEngine::VocabEncoding::Raw;
    grammar_engine_ = std::make_unique<GrammarEngine>(vocab, enc, V, stops, /*add_prefix_space=*/false, 8);
    return grammar_engine_.get();
}

std::shared_ptr<RequestGrammarMatcher> HttpServer::compile_grammar(GrammarEngine& engine,
                                                                   const GrammarConstraintSpec& spec) {
    const auto start = std::chrono::steady_clock::now();
    auto matcher = engine.compile_matcher(spec);
    if (matcher) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::lock_guard lock(http_metrics_mu_);
        grammar_compile_hist_.observe(seconds);
    }
    return matcher;
}

std::string HttpServer::render_prometheus_metrics() {
    Json m = scheduler_.snapshot_metrics();
    const Json& kv = m.at("kv_cache");
    const Json& cpu = kv.at("cpu_cache");
    const Json& st = kv.at("state_cache");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    auto legacy = [&](std::string_view name, std::string_view type, std::string_view help, auto value) {
        append_metric_header(out, name, type, help);
        out << name << ' ' << value << '\n';
    };
    legacy("laminar_requests_total", "counter", "Total inference requests submitted", m.at("requests_total").as_int());
    legacy("laminar_requests_completed", "counter", "Completed inference requests", m.at("requests_completed").as_int());
    legacy("laminar_requests_aborted", "counter", "Aborted inference requests", m.at("requests_aborted").as_int());
    legacy("laminar_requests_rejected_503", "counter", "Requests rejected due to overload", m.at("requests_rejected_503").as_int());
    legacy("laminar_requests_timed_out", "counter", "Inference requests that timed out", m.at("requests_timed_out").as_int());
    legacy("laminar_queue_waiting", "gauge", "Requests waiting for admission", m.at("queue_waiting").as_int());
    legacy("laminar_queue_prefilling", "gauge", "Requests currently prefilling", m.at("queue_prefilling").as_int());
    legacy("laminar_queue_decoding", "gauge", "Requests currently decoding", m.at("queue_decoding").as_int());
    legacy("laminar_http_active_connections", "gauge", "Connections served by HTTP workers", active_connections_.load(std::memory_order_relaxed));
    legacy("laminar_http_workers", "gauge", "Number of HTTP workers", reactors_.size());
    legacy("laminar_prompt_tokens_total", "counter", "Total prompt tokens", m.at("prompt_tokens_total").as_int());
    legacy("laminar_cached_prompt_tokens_total", "counter", "Prompt tokens served from cache", m.at("cached_prompt_tokens_total").as_int());
    legacy("laminar_completion_tokens_total", "counter", "Total completion tokens", m.at("completion_tokens_total").as_int());
    legacy("laminar_aql_burst_steps_total", "counter", "Total AQL burst steps", m.at("aql_burst_steps_total").as_int());
    legacy("laminar_spec_accepted_tokens_total", "counter", "Tokens accepted by speculative verification", m.at("spec_accepted_tokens_total").as_int());
    legacy("laminar_spec_avg_accept_len", "gauge", "Mean speculative acceptance length", m.at("avg_accept_len").as_double());
    legacy("laminar_prefill_chunks_total", "counter", "Total prefill chunks", m.at("prefill_chunks_total").as_int());
    legacy("laminar_preemptions_total", "counter", "Total scheduler preemptions", m.at("preemptions_total").as_int());
    legacy("laminar_piggyback_steps_total", "counter", "Total piggyback steps", m.at("piggyback_steps_total").as_int());
    legacy("laminar_piggyback_prefill_tokens_total", "counter", "Total piggyback prefill tokens", m.at("piggyback_prefill_tokens_total").as_int());
    legacy("laminar_last_decode_step_ms", "gauge", "Duration of the last decode step in milliseconds", m.at("last_decode_step_ms").as_double());
    legacy("laminar_kv_free_slots", "gauge", "Free device KV slots", kv.at("free_slots").as_int());
    legacy("laminar_kv_active_slots", "gauge", "Active device KV slots", kv.at("active_slots").as_int());
    legacy("laminar_kv_evictable_slots", "gauge", "Evictable cached device KV slots", kv.at("cached_evictable_slots").as_int());
    legacy("laminar_kv_prefix_hit_rate", "gauge", "Prefix cache hit ratio", kv.at("prefix_hit_rate").as_double());
    legacy("laminar_cpu_kv_used_slots", "gauge", "Used host KV slots", cpu.at("used_host_slots").as_int());
    legacy("laminar_cpu_kv_total_slots", "gauge", "Total host KV slots", cpu.at("total_host_slots").as_int());
    legacy("laminar_cpu_kv_write_through_tokens_total", "counter", "Tokens written through to host KV cache", cpu.at("write_through_tokens").as_int());
    legacy("laminar_cpu_kv_write_back_demoted_tokens_total", "counter", "Tokens demoted to host KV cache", cpu.at("write_back_demoted_tokens").as_int());
    legacy("laminar_cpu_kv_load_back_tokens_total", "counter", "Tokens loaded from host KV cache", cpu.at("load_back_tokens").as_int());
    legacy("laminar_state_gpu_cached_checkpoints", "gauge", "State checkpoints cached on device", st.at("gpu_cached_checkpoints").as_int());
    legacy("laminar_state_cpu_cached_checkpoints", "gauge", "State checkpoints cached on host", st.at("cpu_cached_checkpoints").as_int());
    legacy("laminar_state_gpu_checkpoint_hits_total", "counter", "Device state checkpoint cache hits", st.at("gpu_checkpoint_hits").as_int());
    legacy("laminar_state_cpu_checkpoint_hits_total", "counter", "Host state checkpoint cache hits", st.at("cpu_checkpoint_hits").as_int());
    auto legacy_hist = [&](std::string_view name, std::string_view help, std::string_view key) {
        append_metric_header(out, name, "histogram", help);
        append_histogram_samples(out, name, "", m.at(key), true);
    };
    legacy_hist("laminar_time_to_first_token_ms", "Histogram of time to first token in milliseconds", "ttft_ms_hist");
    legacy_hist("laminar_inter_token_latency_ms", "Histogram of per-token inter-token latency in milliseconds", "itl_ms_hist");
    legacy_hist("laminar_e2e_request_latency_ms", "Histogram of end-to-end request latency in milliseconds", "e2e_ms_hist");

    std::string model_label = "model_name=\"";
    append_label_value(model_label, cfg_.resolved_model_name());
    model_label += '"';
    const std::string tok = model_label + ",engine_type=\"unified\"";
    const std::string sched = tok + ",tp_rank=\"0\",pp_rank=\"0\",moe_ep_rank=\"0\"";

    Json& s = m["sglang"];
    append_metric_header(out, "sglang:http_requests_total", "counter", "HTTP requests by endpoint and response status");
    {
        // Aggregate lock-free per-reactor counters + uncommon overflow map (no scheduler lock or socket I/O).
        std::map<std::pair<std::string_view, int>, uint64_t> merged_reqs;
        PromHistogram merged_loads = get_loads_hist_;
        {
            std::lock_guard lock(http_metrics_mu_);
            merged_reqs = http_requests_;
            merged_loads = get_loads_hist_;
            s["grammar_compilation_time_seconds"] = grammar_compile_hist_.snapshot();
            s["num_grammar_total"] = s.at("grammar_compilation_time_seconds").at("count").as_int();
        }
        for (const auto& r : reactors_) {
            for (size_t ei = 0; ei < kNumMetricRoutes; ++ei) {
                for (size_t si = 0; si < kNumStatusSlots; ++si) {
                    uint64_t cnt = r->metrics.route_status[ei][si].load(std::memory_order_relaxed);
                    if (cnt > 0) merged_reqs[{kMetricRoutes[ei], kMetricStatusCodes[si]}] += cnt;
                }
            }
            const uint64_t lc = r->metrics.loads_count.load(std::memory_order_relaxed);
            if (lc > 0) {
                merged_loads.count += lc;
                merged_loads.sum += static_cast<double>(r->metrics.loads_sum_ns.load(std::memory_order_relaxed)) * 1e-9;
                for (size_t bi = 0; bi < merged_loads.bucket_counts.size(); ++bi) {
                    merged_loads.bucket_counts[bi] += r->metrics.loads_buckets[bi].load(std::memory_order_relaxed);
                }
            }
        }
        for (const auto& [key, count] : merged_reqs) {
            const auto& [endpoint, status] = key;
            out << "sglang:http_requests_total{" << model_label << ",endpoint=\"" << endpoint
                << "\",status=\"" << status << "\"} " << count << '\n';
        }
        s["get_loads_duration_seconds"] = merged_loads.snapshot();
    }

    out.precision(std::numeric_limits<double>::digits10);
    constexpr std::string_view prefix = "sglang:";
    std::string name(prefix), split_labels;
    auto family = [&](std::string_view key, std::string_view type, std::string_view help,
                      std::string_view labels, std::string_view dimension = {}) {
        name.resize(prefix.size());
        name += key;
        append_metric_header(out, name, type, help);
        auto samples = [&](std::string_view series_labels, const Json& value) {
            if (type == "histogram") {
                append_histogram_samples(out, name, series_labels, value);
            } else {
                out << name << '{' << series_labels << "} ";
                if (value.is_int()) out << value.as_int();
                else out << value.as_double();
                out << '\n';
            }
        };
        const Json& value = s.at(key);
        if (dimension.empty()) {
            samples(labels, value);
        } else {
            for (const auto& [label, sample] : value.as_object()) {
                split_labels.assign(labels);
                split_labels += ',';
                split_labels += dimension;
                split_labels += "=\"";
                append_label_value(split_labels, label);
                split_labels += '"';
                samples(split_labels, sample);
            }
        }
    };
    auto gauge = [&](std::string_view key, std::string_view help) { family(key, "gauge", help, sched); };
    gauge("num_running_reqs", "Requests running in prefill or decode");
    gauge("num_queue_reqs", "Requests waiting for admission");
    gauge("num_grammar_queue_reqs", "Requests queued for grammar compilation at the scheduler");
    gauge("gen_throughput", "Recent generation throughput in tokens per second");
    gauge("cache_hit_rate", "Fraction of prefix tokens served from cache");
    gauge("decode_sum_seq_lens", "Sum of sequence lengths of decoding requests");
    gauge("token_usage", "Fraction of device KV capacity used by active requests");
    gauge("num_used_tokens", "Active and evictable device KV tokens");
    gauge("kv_available_tokens", "Free device KV tokens");
    gauge("kv_evictable_tokens", "Evictable device KV tokens");
    gauge("kv_used_tokens", "Device KV tokens used by active requests");
    gauge("spec_accept_length", "Mean accepted token count per speculative verify step");
    gauge("spec_accept_rate", "Fraction of proposed draft tokens accepted");
    gauge("spec_num_steps", "Number of speculative draft steps");
    gauge("spec_num_draft_tokens", "Speculative verification width in tokens");
    gauge("utilization", "Scheduler utilization ratio");
    gauge("is_cuda_graph", "Whether graph execution or AQL is enabled");
    gauge("num_retracted_reqs", "Currently retracted requests");
    gauge("num_paused_reqs", "Currently paused requests");
    gauge("max_total_num_tokens", "Device KV capacity in tokens");
    gauge("page_size", "KV page size in tokens");
    gauge("num_pages", "Number of device KV pages");
    gauge("context_len", "Maximum context length in tokens");
    if (s.contains("hicache_host_total_tokens")) {
        gauge("hicache_host_used_tokens", "Used host KV tokens");
        gauge("hicache_host_total_tokens", "Host KV capacity in tokens");
        gauge("hicache_host_used_bytes", "Used host KV bytes");
        gauge("hicache_host_total_bytes", "Host KV capacity in bytes");
    }
    family("num_requests_total", "counter", "Completed inference requests", tok, "is_streaming");
    family("prompt_tokens_total", "counter", "Prompt tokens of completed requests", tok, "is_streaming");
    family("generation_tokens_total", "counter", "Generated tokens of completed requests", tok, "is_streaming");
    family("num_aborted_requests_total", "counter", "Aborted inference requests", tok);
    family("num_so_requests_total", "counter", "Completed structured output requests", tok);
    family("spec_verify_calls_total", "counter", "Speculative verification calls", tok);
    family("cached_tokens_total", "counter", "Cached prompt tokens by cache source", tok, "cache_source");
    family("realtime_tokens_total", "counter", "Tokens processed by execution mode", sched, "mode");
    family("prefill_effective_tokens_total", "counter", "Prefill input tokens and cache hits", sched, "mode");
    family("scheduler_iterations_total", "counter", "Scheduler iterations that performed work", sched);
    family("scheduler_idle_seconds_total", "counter", "Time spent idle by the scheduler in seconds", sched);
    family("num_retracted_requests_total", "counter", "Total retracted requests", sched);
    family("num_grammar_total", "counter", "Successfully compiled request grammar matchers", sched);
    family("forward_execution_seconds_total", "counter", "Batch forward execution time in seconds", sched, "category");
    family("time_to_first_token_seconds", "histogram", "Time to first token in seconds", tok, "is_streaming");
    family("inter_token_latency_seconds", "histogram", "Inter-token latency in seconds per token", tok);
    family("request_time_per_output_token_seconds", "histogram", "Mean decode time per output token in seconds", tok, "is_streaming");
    family("e2e_request_latency_seconds", "histogram", "End-to-end inference request latency in seconds", tok, "is_streaming");
    family("queue_time_seconds", "histogram", "Time waiting for admission in seconds", sched);
    family("prompt_tokens_histogram", "histogram", "Prompt length in tokens", tok);
    family("uncached_prompt_tokens_histogram", "histogram", "Uncached prompt length in tokens", tok);
    family("generation_tokens_histogram", "histogram", "Generation length in tokens", tok);
    family("grammar_compilation_time_seconds", "histogram", "Grammar compilation time in seconds", sched);
    family("get_loads_duration_seconds", "histogram", "Time to collect server load in seconds", tok);
    return std::move(out).str();
}

void HttpServer::start_reactors() {
    auto make_listen_sock = [&](int port, bool want_reuseport, bool& got_reuseport) -> int {
        int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd < 0) return -1;
        int opt = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        got_reuseport = false;
        if (want_reuseport) {
            got_reuseport = (::setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt)) == 0);
        }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (cfg_.host == "0.0.0.0" || cfg_.host.empty()) {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else {
            ::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);
        }
        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return -1;
        }
        if (::listen(fd, 4096) != 0) {
            ::close(fd);
            return -1;
        }
        return fd;
    };

    const int count = std::clamp(cfg_.http_threads, 1, 64);
    bool reuseport = false;
    listen_fd_ = make_listen_sock(cfg_.port, count > 1, reuseport);
    if (listen_fd_ < 0) throw std::runtime_error("bind/listen() failed on " + cfg_.host + ":" + std::to_string(cfg_.port));
    sockaddr_in addr{};
    socklen_t alen = sizeof(addr);
    ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen);
    bound_port_ = ntohs(addr.sin_port);

    try {
        reactors_.reserve(count);
        for (int i = 0; i < count; ++i) {
            auto r = std::make_unique<Reactor>(*this);
            int rfd = listen_fd_;
            bool own_fd = false;
            if (i > 0 && reuseport) {
                bool dummy = false;
                int extra = make_listen_sock(bound_port_, true, dummy);
                if (extra >= 0) { rfd = extra; own_fd = true; }
            }
            r->init(rfd, own_fd);
            reactors_.push_back(std::move(r));
        }
        // Freeze the pool before publishing it to metrics readers.
        for (auto& r : reactors_) r->thread = std::thread(&Reactor::loop, r.get());
    } catch (...) {
        stop_.store(true);
        signal_event(shutdown_fd_);
        join_reactors();
        throw;
    }
    std::fprintf(stderr, "[laminar] HTTP/SSE server listening on http://%s:%d (%d epoll reactors)\n",
                 cfg_.host.c_str(), bound_port_, count);
}

int HttpServer::start_async() {
    std::lock_guard lock(lifecycle_mu_);
    if (listen_fd_ >= 0) throw std::logic_error("HTTP server already started");
    stop_.store(false);
    start_reactors();
    return bound_port_;
}

void HttpServer::join_reactors() {
    for (auto& r : reactors_) if (r->thread.joinable()) r->thread.join();
    reactors_.clear();
    if (listen_fd_ >= 0) { ::close(listen_fd_); listen_fd_ = -1; }
    uint64_t value;
    while (::read(shutdown_fd_, &value, sizeof(value)) < 0 && errno == EINTR) {}
}

void HttpServer::run() {
    blocking_run_.store(true);
    try {
        std::lock_guard lock(lifecycle_mu_);
        start_reactors();
        join_reactors();
    } catch (...) {
        blocking_run_.store(false);
        throw;
    }
    blocking_run_.store(false);
}

void HttpServer::stop() {
    // The CLI calls stop from a signal handler during run(). Only set the
    // flag and write the shared level-triggered eventfd there; run owns joins.
    stop_.store(true);
    signal_event(shutdown_fd_);
    if (!blocking_run_.load()) {
        std::lock_guard lock(lifecycle_mu_);
        join_reactors();
    }
}

bool HttpServer::check_auth(const HttpRequest& req, Response& response, bool close_conn, std::string_view req_id) {
    if (bearer_auth_expected_.empty()) return true;
    auto auth = req.find_header("authorization");
    if (auth.empty() || auth != bearer_auth_expected_) {
        response.error(401, "Unauthorized", "Invalid or missing Bearer API key", close_conn, req_id);
        return false;
    }
    return true;
}

bool HttpServer::parse_headers(Response& response, HttpRequest& req, std::string_view hdr_view) {
    size_t line_end = hdr_view.find("\r\n");
    std::string_view req_line = (line_end == std::string_view::npos) ? hdr_view : hdr_view.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 || sp2 <= sp1 + 1) {
        response.error(400, "Bad Request", "Malformed HTTP request line", true);
        return false;
    }
    req.method = req_line.substr(0, sp1);
    std::string_view raw_path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    if (size_t q = raw_path.find('?'); q != std::string_view::npos) raw_path = raw_path.substr(0, q);
    req.path = raw_path;
    req.version = trim_view(req_line.substr(sp2 + 1));

    req.num_headers = 0;
    if (!req.headers_overflow.empty()) req.headers_overflow.clear();
    if (!req.merged_headers.empty()) req.merged_headers.clear();

    size_t pos = (line_end != std::string_view::npos) ? (line_end + 2) : hdr_view.size();
    const size_t hdr_n = hdr_view.size();
    while (pos < hdr_n) {
        size_t nxt = hdr_view.find("\r\n", pos);
        std::string_view line = (nxt == std::string_view::npos)
                                    ? hdr_view.substr(pos)
                                    : hdr_view.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string_view::npos) {
            std::string_view key_sv = trim_view(line.substr(0, col));
            std::string_view val_sv = trim_view(line.substr(col + 1));
            bool dup = false;
            for (size_t i = 0; i < req.num_headers; ++i) {
                if (req.headers_inline[i].key.size() == key_sv.size()) {
                    bool eq = true;
                    for (size_t j = 0; j < key_sv.size(); ++j) {
                        unsigned char a = static_cast<unsigned char>(req.headers_inline[i].key[j]);
                        unsigned char b = static_cast<unsigned char>(key_sv[j]);
                        if (a >= 'A' && a <= 'Z') a += 32;
                        if (b >= 'A' && b <= 'Z') b += 32;
                        if (a != b) { eq = false; break; }
                    }
                    if (eq) {
                        std::string lk = lower_str(key_sv);
                        bool found_m = false;
                        for (auto& mv : req.merged_headers) {
                            if (mv.first == lk) {
                                mv.second.append(", ", 2);
                                mv.second.append(val_sv.data(), val_sv.size());
                                found_m = true;
                                break;
                            }
                        }
                        if (!found_m) {
                            std::string combined;
                            combined.reserve(req.headers_inline[i].val.size() + 2 + val_sv.size());
                            combined.append(req.headers_inline[i].val.data(), req.headers_inline[i].val.size());
                            combined.append(", ", 2);
                            combined.append(val_sv.data(), val_sv.size());
                            req.merged_headers.emplace_back(std::move(lk), std::move(combined));
                        }
                        dup = true;
                        break;
                    }
                }
            }
            if (!dup) {
                if (req.num_headers < req.headers_inline.size()) {
                    req.headers_inline[req.num_headers++] = {key_sv, val_sv};
                } else {
                    req.headers_overflow.push_back({key_sv, val_sv});
                }
            }
        }
        if (nxt == std::string_view::npos) break;
        pos = nxt + 2;
    }

    // Honor HTTP/1.1 keep-alive vs HTTP/1.0 close semantics
    bool is_http11 = (req.version == "HTTP/1.1");
    if (auto conn_val = req.find_header("connection"); !conn_val.empty()) {
        if (header_has_token(conn_val, "close")) {
            req.close_connection = true;
        } else if (header_has_token(conn_val, "keep-alive")) {
            req.close_connection = false;
        } else {
            req.close_connection = !is_http11;
        }
    } else {
        req.close_connection = !is_http11;
    }

    return true;
}

void HttpServer::dispatch(Connection& conn, int64_t now_sec) {
    auto& req = conn.req;
    conn.metric_ep_idx = metric_endpoint_index(req.path);
    Response response{*this, req, conn};
    bool close_conn = req.close_connection || stop_.load(std::memory_order_relaxed);
    char req_id_buf[136];
    std::string_view req_id;
    if (auto rid_sv = req.find_header("x-request-id"); !rid_sv.empty()) {
        req_id = sanitize_header_val_into(req_id_buf, sizeof(req_id_buf), rid_sv);
    }
    if (req_id.empty()) req_id = gen_id_into(req_id_buf, "req", now_sec);

    if (req.method == "OPTIONS") {
        response.send(204, "No Content", "text/plain", "", close_conn, req_id);
        return;
    }

    try {
        if (req.method == "GET") {
            if (req.path == "/health") {
                response.send_prebaked_200(health_http_pre_, health_json_, close_conn, req_id);
                return;
            }
            if (req.path == "/v1/loads") {
                if (!check_auth(req, response, close_conn, req_id)) return;
                const auto start = Clock::now();
                const auto ls = scheduler_.snapshot_loads();
                const int total_slots = std::max(1, ls.kv_total_slots);
                const double util = static_cast<double>(ls.kv_active_slots) / static_cast<double>(total_slots);
                std::string& body = conn.scratch;
                body.clear();
                body.append(loads_json_prefix_);
                body.append(",\"num_running_reqs\":");
                append_i64_dec(body, ls.prefilling + ls.decoding);
                body.append(",\"num_waiting_reqs\":");
                append_i64_dec(body, ls.waiting);
                body.append(",\"num_prefilling_reqs\":");
                append_i64_dec(body, ls.prefilling);
                body.append(",\"num_decoding_reqs\":");
                append_i64_dec(body, ls.decoding);
                body.append(",\"kv_cache_utilization\":");
                {
                    char dbuf[32];
                    auto [ptr, ec] = std::to_chars(dbuf, dbuf + sizeof(dbuf), util);
                    if (ec == std::errc{}) body.append(dbuf, static_cast<size_t>(ptr - dbuf));
                    else body.append("0");
                }
                body.append(",\"kv_free_slots\":");
                append_i64_dec(body, ls.kv_free_slots);
                body.append(",\"kv_active_slots\":");
                append_i64_dec(body, ls.kv_active_slots);
                body.append(",\"kv_total_slots\":");
                append_i64_dec(body, total_slots);
                body.append(",\"active_http_connections\":");
                append_i64_dec(body, active_connections_.load(std::memory_order_relaxed));
                body.append(",\"http_workers\":");
                append_u64_dec(body, reactors_.size());
                body.push_back('}');
                const auto ns = static_cast<uint64_t>(std::max<int64_t>(
                    0, std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count()));
                if (conn.metrics != nullptr) {
                    conn.metrics->observe_loads_ns(ns);
                } else {
                    std::lock_guard lock(http_metrics_mu_);
                    get_loads_hist_.observe(static_cast<double>(ns) * 1e-9);
                }
                response.send(200, "OK", "application/json", body, close_conn, req_id);
                return;
            }
            if (req.path == "/v1/models") {
                if (!check_auth(req, response, close_conn, req_id)) return;
                response.send_prebaked_200(models_http_pre_, models_list_json_, close_conn, req_id);
                return;
            }
            if (req.path == "/server_info") {
                if (!check_auth(req, response, close_conn, req_id)) return;
                response.send_prebaked_200(server_info_http_pre_, server_info_json_, close_conn, req_id);
                return;
            }
            if (req.path == "/metrics") {
                response.send(200, "OK", "text/plain; version=0.0.4; charset=utf-8",
                              render_prometheus_metrics(), close_conn, req_id);
                return;
            }
            if (req.path == "/health_generate") {
                handle_health_generate(req, response, close_conn, req_id);
                return;
            }
            if (!check_auth(req, response, close_conn, req_id)) return;
            if (req.path == "/v1/metrics.json") {
                Json j = Json::object();
                j["runtime"] = model_.runtime_info();
                j["scheduler"] = scheduler_.snapshot_metrics();
                Json http = Json::object();
                http["active_connections"] = active_connections_.load(std::memory_order_relaxed);
                http["workers"] = reactors_.size();
                j["http"] = std::move(http);
                response.json(200, "OK", j, close_conn, req_id);
                return;
            }
            if (req.path.rfind("/v1/models/", 0) == 0) {
                std::string_view mid(req.path.data() + 11, req.path.size() - 11);
                if (mid == resolved_model_name_ || mid == model_.model_type()) {
                    response.send(200, "OK", "application/json", model_card_json_, close_conn, req_id);
                } else {
                    response.error(404, "Not Found", "Model '" + std::string(mid) + "' not found", close_conn, req_id,
                               "invalid_request_error", "model_not_found", "model");
                }
                return;
            }
            response.error(404, "Not Found", "Unknown endpoint: " + std::string(req.path), close_conn, req_id);
            return;
        }
        if (req.method == "POST" && req.path == "/health_generate") {
            handle_health_generate(req, response, close_conn, req_id);
            return;
        }
        if (!check_auth(req, response, close_conn, req_id)) {
            return;
        }
        if (req.method == "POST" && req.path == "/flush_cache") {
            int flushed = scheduler_.flush_cache();
            Json j = Json::object();
            j["status"] = "ok";
            j["flushed_gpu_slots"] = flushed;
            response.json(200, "OK", j, close_conn, req_id);
            return;
        }
        if (req.method == "POST" && req.path == "/abort_request") {
            Json j = Json::parse(req.body_view);
            if (!j.is_object()) {
                response.error(400, "Bad Request", "Request body must be a JSON object", close_conn, req_id);
                return;
            }
            std::string target_rid;
            if (j.contains("rid") && j.at("rid").is_string()) target_rid = j.at("rid").as_string();
            else if (j.contains("request_id") && j.at("request_id").is_string()) target_rid = j.at("request_id").as_string();
            if (target_rid.empty()) {
                response.error(400, "Bad Request", "`rid` or `request_id` string is required", close_conn, req_id);
                return;
            }
            bool aborted = scheduler_.abort(target_rid);
            Json out = Json::object();
            out["status"] = aborted ? "aborted" : "not_found";
            out["request_id"] = target_rid;
            out["aborted"] = aborted;
            response.json(200, "OK", out, close_conn, req_id);
            return;
        }
        if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
            std::vector<int32_t> ids;
            bool fast_prompt_ok = false;
            // Zero-DOM fast path for simple `{"prompt":"..."}` without escapes
            {
                std::string_view bv = trim_view(req.body_view);
                if (bv.size() >= 14 && bv.front() == '{' && bv.back() == '}') {
                    std::string_view inner = trim_view(bv.substr(1, bv.size() - 2));
                    if (inner.starts_with("\"prompt\"")) {
                        std::string_view rest = trim_view(inner.substr(8));
                        if (!rest.empty() && rest.front() == ':') {
                            rest = trim_view(rest.substr(1));
                            if (rest.size() >= 2 && rest.front() == '"' && rest.back() == '"') {
                                std::string_view txt = rest.substr(1, rest.size() - 2);
                                if (txt.find('"') == std::string_view::npos && txt.find('\\') == std::string_view::npos) {
                                    ids = model_.encode_text(txt);
                                    fast_prompt_ok = true;
                                }
                            }
                        }
                    }
                }
            }
            if (!fast_prompt_ok) {
                Json j = Json::parse(req.body_view);
                if (!j.is_object()) {
                    response.error(400, "Bad Request", "Request body must be a JSON object", close_conn, req_id);
                    return;
                }
                if (j.contains("messages")) {
                    const Json& msgs = j.at("messages");
                    if (!msgs.is_array() || msgs.empty()) {
                        response.error(400, "Bad Request", "`messages` must be a non-empty array", close_conn, req_id);
                        return;
                    }
                    Json tools = Json::array();
                    if (j.contains("tools") && !j.at("tools").is_null()) {
                        if (!j.at("tools").is_array()) {
                            response.error(400, "Bad Request", "`tools` must be an array", close_conn, req_id);
                            return;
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
                        response.error(400, "Bad Request", "`prompt` must be a string", close_conn, req_id);
                        return;
                    }
                    ids = model_.encode_text(j.at("prompt").as_string());
                } else {
                    response.error(400, "Bad Request", "Provide either `prompt` or `messages`", close_conn, req_id);
                    return;
                }
            }
            std::string& body = conn.scratch;
            body.clear();
            body.append("{\"tokens\":[");
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i > 0) body.push_back(',');
                append_i64_dec(body, ids[i]);
            }
            body.append("],\"count\":");
            append_u64_dec(body, ids.size());
            body.append(",\"max_model_len\":");
            append_i64_dec(body, cfg_.max_seq_len);
            body.push_back('}');
            response.send(200, "OK", "application/json", body, close_conn, req_id);
            return;
        }
        if (req.method == "POST" && (req.path == "/detokenize" || req.path == "/v1/detokenize")) {
            Json j = Json::parse(req.body_view);
            if (!j.is_object() || !j.contains("tokens") || !j.at("tokens").is_array()) {
                response.error(400, "Bad Request", "`tokens` must be an array of integers", close_conn, req_id);
                return;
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
                response.error(400, "Bad Request", "`tokens` elements must be integers", close_conn, req_id);
                return;
            }
            bool skip_special = j.contains("skip_special_tokens") && j.at("skip_special_tokens").is_bool()
                                    ? j.at("skip_special_tokens").as_bool(true)
                                    : true;
            Json out = Json::object();
            out["text"] = model_.decode_tokens(ids, skip_special);
            response.json(200, "OK", out, close_conn, req_id);
            return;
        }
        if (req.method == "POST" && req.path == "/v1/chat/completions") {
            handle_chat_completions(req, response, close_conn, req_id, now_sec);
            return;
        }
        if (req.method == "POST" && req.path == "/v1/completions") {
            handle_completions(req, response, close_conn, req_id, now_sec);
            return;
        }
        if (req.method == "POST" && req.path == "/v1/audio/transcriptions") {
            handle_audio_transcriptions(req, response, close_conn, req_id);
            return;
        }
        response.error(404, "Not Found", "Unknown endpoint: " + std::string(req.path), close_conn, req_id);
    } catch (const std::exception& e) {
        conn.cancel(scheduler_);
        response.error(400, "Bad Request", e.what(), close_conn, req_id);
    }
}

void HttpServer::handle_health_generate(const HttpRequest& req, Response& response, bool close_conn, std::string_view req_id) {
    (void)req;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> probe_ids = model_.encode_text("hi");
    if (probe_ids.empty()) probe_ids.push_back(1);
    auto greq = std::make_shared<GenerationRequest>();
    greq->request_id = gen_id("lam-hg");
    greq->prompt_token_ids = std::move(probe_ids);
    greq->sampling.temperature = 0.0f;
    greq->sampling.max_tokens = 1;
    greq->sampling.enable_thinking = false;
    greq->disable_prefix_cache = true;
    greq->priority = 100;
    greq->timeout_ms = 10000;
    greq->parse_chat = false;
    if (!response.submit({greq}, false)) {
        response.error(503, "Service Unavailable", "Scheduler queue full during /health_generate", close_conn, req_id);
        return;
    }
    response.conn.render = [this, response, t0, close_conn, req_id = std::string(req_id), gen_toks = 0,
                            fin = FinishReason::None](std::vector<DeltaEvent>& batch, bool done) mutable {
        for (const auto& e : batch) {
            gen_toks = std::max(gen_toks, e.delta.completion_tokens);
            if (e.delta.finish_reason != FinishReason::None) fin = e.delta.finish_reason;
        }
        if (!done) return;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (fin == FinishReason::Aborted) {
            response.error(503, "Service Unavailable", "Health generate probe failed or timed out", close_conn, req_id);
            return;
        }
        Json j = Json::object();
        j["status"] = "ok";
        j["model"] = cfg_.resolved_model_name();
        j["generated_tokens"] = gen_toks;
        j["latency_ms"] = ms;
        response.json(200, "OK", j, close_conn, req_id);
    };
}

void HttpServer::handle_chat_completions(const HttpRequest& req, Response& response, bool& close_conn, std::string_view req_id, int64_t now_sec) {
    Json body = Json::parse(req.body_view);
    if (!body.is_object()) {
        response.error(400, "Bad Request", "Request body must be a JSON object", close_conn, req_id);
        return;
    }
    if (!body.contains("messages") || !body.at("messages").is_array() || body.at("messages").empty()) {
        response.error(400, "Bad Request", "`messages` must be a non-empty array", close_conn, req_id,
                   "invalid_request_error", "invalid_request", "messages");
        return;
    }
    const Json& messages = body.at("messages");
    for (const auto& m : messages.as_array()) {
        if (!m.is_object() || !m.contains("role") || !m.at("role").is_string() || m.at("role").as_string().empty()) {
            response.error(400, "Bad Request",
                       "Each message in `messages` must be an object with a non-empty string `role`", close_conn, req_id,
                       "invalid_request_error", "invalid_request", "messages");
            return;
        }
    }
    static const Json kEmptyJsonArray = Json::array();
    static const Json kToolChoiceAuto("auto");
    const Json* tools_ptr = &kEmptyJsonArray;
    if (body.contains("tools") && !body.at("tools").is_null()) {
        if (!body.at("tools").is_array()) {
            response.error(400, "Bad Request", "`tools` must be an array", close_conn, req_id,
                       "invalid_request_error", "invalid_request", "tools");
            return;
        }
        tools_ptr = &body.at("tools");
    }
    const Json* tool_choice_ptr = (body.contains("tool_choice") && !body.at("tool_choice").is_null())
                                      ? &body.at("tool_choice")
                                      : &kToolChoiceAuto;
    SamplingParams sp = parse_sampling_params(body);
    bool stream = body.contains("stream") && body.at("stream").is_bool() ? body.at("stream").as_bool(false) : false;
    bool include_usage = parse_stream_include_usage(body);
    std::string model_name = resolve_request_model_name(body, resolved_model_name_);
    GrammarConstraintSpec gspec = parse_grammar_constraint(
        body, *tools_ptr, *tool_choice_ptr, default_tp_name_, sp, /*is_chat=*/true, has_reasoning_parser_);
    const int n_choices = std::clamp(sp.n, 1, 64);
    std::vector<std::shared_ptr<RequestGrammarMatcher>> matchers;
    if (gspec.active()) {
        matchers.resize(static_cast<size_t>(n_choices));
        GrammarEngine* ge = ensure_grammar_engine();
        if (!ge) {
            response.error(400, "Bad Request", "Structured outputs / grammar engine is unavailable", close_conn, req_id);
            return;
        }
        for (int i = 0; i < n_choices; ++i) {
            matchers[static_cast<size_t>(i)] = compile_grammar(*ge, gspec);
        }
    }

    bool add_gen_prompt = true;
    if (body.contains("add_generation_prompt") && body.at("add_generation_prompt").is_bool()) {
        add_gen_prompt = body.at("add_generation_prompt").as_bool(true);
    }
    bool continue_final = body.contains("continue_final_message") && body.at("continue_final_message").is_bool()
                              ? body.at("continue_final_message").as_bool(false)
                              : false;
    const Json* eff_msgs = &messages;
    Json trimmed_msgs;
    std::string assistant_continue_prefix;
    if (continue_final && !messages.empty()) {
        const auto& arr = messages.as_array();
        const Json& last = arr.back();
        if (last.is_object() && last.at("role").as_string() == "assistant" &&
            last.contains("content") && last.at("content").is_string()) {
            assistant_continue_prefix = last.at("content").as_string();
            trimmed_msgs = Json::array();
            for (size_t i = 0; i + 1 < arr.size(); ++i) trimmed_msgs.push_back(arr[i]);
            eff_msgs = &trimmed_msgs;
        }
    }

    const bool tc_is_none = (tool_choice_ptr->is_string() && tool_choice_ptr->as_string() == "none");
    const Json& prompt_tools = tc_is_none ? kEmptyJsonArray : *tools_ptr;
    PreparedInputs prep = model_.prepare_chat_inputs(*eff_msgs, prompt_tools, sp.enable_thinking, add_gen_prompt);
    if (!assistant_continue_prefix.empty()) {
        auto extra = model_.encode_text(assistant_continue_prefix);
        prep.prompt_token_ids.insert(prep.prompt_token_ids.end(), extra.begin(), extra.end());
    }
    if (prep.prompt_token_ids.empty()) {
        response.error(400, "Bad Request", "Rendered prompt produced 0 tokens", close_conn, req_id);
        return;
    }
    int max_cap = std::min(cfg_.max_seq_len, cfg_.kv_pool_tokens - 16);
    if (static_cast<int>(prep.prompt_token_ids.size()) >= max_cap) {
        response.error(400, "Bad Request", "Prompt length exceeds server max_seq_len / kv_pool_tokens", close_conn, req_id,
                   "invalid_request_error", "context_length_exceeded", "messages");
        return;
    }

    const int remaining_ctx = std::max(1, max_cap - static_cast<int>(prep.prompt_token_ids.size()));
    sp.max_tokens = (sp.max_tokens <= 0) ? remaining_ctx : std::min(sp.max_tokens, remaining_ctx);

    auto& greqs = response.conn.greq_scratch;
    greqs.clear();
    if (greqs.capacity() < static_cast<size_t>(n_choices)) greqs.reserve(static_cast<size_t>(n_choices));
    const int prompt_len_val = static_cast<int>(prep.prompt_token_ids.size());
    const std::string_view timeout_hdr = req.find_header("x-request-timeout-ms");
    for (int ci = 0; ci < n_choices; ++ci) {
        auto greq = std::make_shared<GenerationRequest>();
        greq->is_streaming = stream;
        if (n_choices == 1) {
            greq->request_id.assign(req_id.data(), req_id.size());
        } else {
            greq->request_id.reserve(req_id.size() + 8);
            greq->request_id.append(req_id);
            greq->request_id.append("-c", 2);
            append_i64_dec(greq->request_id, ci);
        }
        greq->prompt_token_ids = (ci + 1 == n_choices) ? std::move(prep.prompt_token_ids) : prep.prompt_token_ids;
        greq->cache_token_ids = (ci + 1 == n_choices) ? std::move(prep.cache_token_ids) : prep.cache_token_ids;
        greq->sampling = sp;
        if (sp.seed.has_value() && ci > 0) {
            greq->sampling.seed = *sp.seed + static_cast<uint64_t>(ci);
        }
        // Share multimodal payload across ALL n>1 choices (never drop images/audio on choices 1..n-1!)
        greq->multimodal = (ci + 1 == n_choices) ? std::move(prep.multimodal) : prep.multimodal;
        if (!tools_ptr->empty()) greq->tools = *tools_ptr;
        if (tool_choice_ptr != &kToolChoiceAuto) greq->tool_choice = *tool_choice_ptr;
        else greq->tool_choice = kToolChoiceAuto;
        greq->parse_chat = true;
        apply_request_controls(body, timeout_hdr, *greq);
        if (!matchers.empty()) greq->grammar_matcher = std::move(matchers[static_cast<size_t>(ci)]);
        greqs.push_back(std::move(greq));
    }
    if (!response.submit(greqs, stream)) {
        greqs.clear();
        response.error(503, "Service Unavailable",
                       "Server queue overloaded (`max_waiting_requests` reached); retry shortly", close_conn, req_id);
        return;
    }
    greqs.clear();

    char cmpl_buf[64];
    const std::string_view cmpl_sv = gen_id_into(cmpl_buf, "chatcmpl", now_sec);
    int64_t created = now_sec;

    if (stream) {
        response.start_sse(req_id, close_conn);
        std::string chunk_prefix;
        chunk_prefix.reserve(160 + cmpl_sv.size() + model_name.size() + system_fingerprint_.size());
        chunk_prefix.append("{\"id\":\"");
        chunk_prefix.append(cmpl_sv);
        chunk_prefix.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
        append_i64_dec(chunk_prefix, created);
        chunk_prefix.append(",\"model\":\"");
        append_json_escaped(chunk_prefix, model_name);
        chunk_prefix.append("\",\"system_fingerprint\":\"");
        append_json_escaped(chunk_prefix, system_fingerprint_);
        chunk_prefix.append("\",\"choices\":[{\"index\":");
        // Inline n_choices==1 state + reusable conn.scratch eliminates 4 heap allocations per SSE request!
        std::vector<uint8_t> first_chunk_vec;
        std::vector<int> comp_toks_vec, reas_toks_vec;
        if (n_choices > 1) {
            first_chunk_vec.assign(static_cast<size_t>(n_choices), 1u);
            comp_toks_vec.assign(static_cast<size_t>(n_choices), 0);
            reas_toks_vec.assign(static_cast<size_t>(n_choices), 0);
        }
        bool first_0 = true;
        int comp_0 = 0, reas_0 = 0;
        int last_prompt_tokens = prompt_len_val;
        int last_cached_tokens = 0;
        response.conn.render = [this, response, cmpl_id = std::string(cmpl_sv), created, model_name = std::move(model_name),
            chunk_prefix = std::move(chunk_prefix), close_conn,
            include_usage, logprobs = sp.logprobs || sp.top_logprobs > 0, n_choices,
            first_0, comp_0, reas_0,
            comp_toks = std::move(comp_toks_vec), first_chunk = std::move(first_chunk_vec),
            last_prompt_tokens, last_cached_tokens, reas_toks = std::move(reas_toks_vec)](std::vector<DeltaEvent>& batch_ev, bool done) mutable {
            std::string& chunk_buf = response.conn.scratch;
            for (auto& event : batch_ev) {
                const int ci = event.choice_index;
                const auto& d = event.delta;
                if (d.prompt_tokens > 0) last_prompt_tokens = d.prompt_tokens;
                int& c_ref = (n_choices == 1) ? comp_0 : comp_toks[static_cast<size_t>(ci)];
                int& r_ref = (n_choices == 1) ? reas_0 : reas_toks[static_cast<size_t>(ci)];
                if (d.completion_tokens > c_ref) c_ref = d.completion_tokens;
                if (d.reasoning_tokens > r_ref) r_ref = d.reasoning_tokens;
                if (d.cached_tokens > last_cached_tokens) last_cached_tokens = d.cached_tokens;
                const bool has_content = !d.reasoning_content.empty() || !d.text.empty() || !d.tool_calls.empty();
                const bool has_fin = (d.finish_reason != FinishReason::None);
                if (has_content || has_fin) {
                    if (d.tool_calls.empty() && !(logprobs && !d.token_logprobs.empty())) {
                        // Zero-DOM fast SSE serialization path for normal text/reasoning chunks.
                        chunk_buf.clear();
                        chunk_buf.append(chunk_prefix);
                        append_i64_dec(chunk_buf, ci);
                        chunk_buf.append(",\"delta\":{");
                        bool need_comma = false;
                        bool is_first = (n_choices == 1) ? first_0 : (first_chunk[static_cast<size_t>(ci)] != 0);
                        if (is_first) {
                            chunk_buf.append("\"role\":\"assistant\"");
                            if (n_choices == 1) first_0 = false;
                            else first_chunk[static_cast<size_t>(ci)] = 0;
                            need_comma = true;
                        }
                        if (!d.reasoning_content.empty()) {
                            if (need_comma) chunk_buf.push_back(',');
                            chunk_buf.append("\"reasoning_content\":\"");
                            append_json_escaped(chunk_buf, d.reasoning_content);
                            chunk_buf.push_back('"');
                            need_comma = true;
                        }
                        if (!d.text.empty()) {
                            if (need_comma) chunk_buf.push_back(',');
                            chunk_buf.append("\"content\":\"");
                            append_json_escaped(chunk_buf, d.text);
                            chunk_buf.push_back('"');
                        }
                        chunk_buf.append("},\"logprobs\":null,\"finish_reason\":");
                        if (has_fin) {
                            chunk_buf.push_back('"');
                            chunk_buf.append(finish_reason_str(d.finish_reason));
                            chunk_buf.push_back('"');
                        } else {
                            chunk_buf.append("null");
                        }
                        chunk_buf.append("}],\"usage\":null}");
                        response.sse_data(chunk_buf);
                        continue;
                    }
                    Json delta = Json::object();
                    bool is_first = (n_choices == 1) ? first_0 : (first_chunk[static_cast<size_t>(ci)] != 0);
                    if (is_first) {
                        delta["role"] = "assistant";
                        if (n_choices == 1) first_0 = false;
                        else first_chunk[static_cast<size_t>(ci)] = 0;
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
                    ch["index"] = ci;
                    ch["delta"] = std::move(delta);
                    if (logprobs && !d.token_logprobs.empty()) {
                        ch["logprobs"] = make_chat_logprobs_json(d.token_logprobs, model_);
                    } else {
                        ch["logprobs"] = nullptr;
                    }
                    ch["finish_reason"] = has_fin ? Json(finish_reason_str(d.finish_reason)) : Json(nullptr);
                    Json ev = Json::object();
                    ev["id"] = cmpl_id;
                    ev["object"] = "chat.completion.chunk";
                    ev["created"] = created;
                    ev["model"] = model_name;
                    ev["system_fingerprint"] = system_fingerprint_;
                    ev["choices"] = Json::array();
                    ev["choices"].push_back(std::move(ch));
                    ev["usage"] = nullptr;
                    response.sse_data(ev.dump());
                }
            }
            if (!done) return;
            if (include_usage) {
                int total_comp = (n_choices == 1) ? comp_0 : 0;
                int total_reas = (n_choices == 1) ? reas_0 : 0;
                if (n_choices > 1) {
                    for (int c : comp_toks) total_comp += c;
                    for (int r : reas_toks) total_reas += r;
                }
                chunk_buf.clear();
                // chunk_prefix ends with `,"choices":[{"index":` -> strip last 10 chars (`[{"index":`)!
                chunk_buf.append(chunk_prefix.data(), chunk_prefix.size() - 10);
                chunk_buf.append("[],\"usage\":{\"prompt_tokens\":");
                append_i64_dec(chunk_buf, last_prompt_tokens);
                chunk_buf.append(",\"completion_tokens\":");
                append_i64_dec(chunk_buf, total_comp);
                chunk_buf.append(",\"total_tokens\":");
                append_i64_dec(chunk_buf, last_prompt_tokens + total_comp);
                chunk_buf.append(",\"prompt_tokens_details\":{\"cached_tokens\":");
                append_i64_dec(chunk_buf, last_cached_tokens);
                chunk_buf.append("},\"completion_tokens_details\":{\"reasoning_tokens\":");
                append_i64_dec(chunk_buf, total_reas);
                chunk_buf.append("}}}");
                response.sse_data(chunk_buf);
            }
            response.finish_sse(close_conn);
        };
        return;
    }

    // Non-streaming aggregation across all `n` choices
    struct ChoiceAgg {
        std::string content;
        std::string reasoning;
        Json tool_calls = Json::array();
        std::vector<TokenLogprobInfo> logprobs;
        FinishReason fin = FinishReason::Stop;
        int comp_toks = 0;
        int reas_toks = 0;
        int cached_toks = 0;
    };
    ChoiceAgg agg0;
    std::vector<ChoiceAgg> aggs_vec;
    if (n_choices > 1) aggs_vec.resize(static_cast<size_t>(n_choices));
    int p_toks = prompt_len_val;
    response.conn.render = [this, response, cmpl_id = std::string(cmpl_sv), created, model_name = std::move(model_name),
        req_id = std::string(req_id), close_conn, logprobs = sp.logprobs || sp.top_logprobs > 0,
        agg0 = std::move(agg0), aggs = std::move(aggs_vec),
        n_choices, p_toks](std::vector<DeltaEvent>& batch_ev, bool done) mutable {
        for (auto& ev_item : batch_ev) {
            auto& a = (n_choices == 1) ? agg0 : aggs[static_cast<size_t>(ev_item.choice_index)];
            const auto& d = ev_item.delta;
            a.content += d.text;
            a.reasoning += d.reasoning_content;
            if (!d.token_logprobs.empty()) {
                a.logprobs.insert(a.logprobs.end(), d.token_logprobs.begin(), d.token_logprobs.end());
            }
            for (const auto& tc : d.tool_calls) {
                Json fn = Json::object();
                fn["name"] = tc.name;
                fn["arguments"] = tc.arguments;
                Json item = Json::object();
                item["id"] = tc.id;
                item["type"] = "function";
                item["function"] = std::move(fn);
                a.tool_calls.push_back(std::move(item));
            }
            if (d.finish_reason != FinishReason::None) {
                a.fin = d.finish_reason;
                if (d.prompt_tokens > 0) p_toks = d.prompt_tokens;
                a.comp_toks = d.completion_tokens;
                a.reas_toks = d.reasoning_tokens;
                a.cached_toks = d.cached_tokens;
            }
        }
        if (!done) return;
        if (n_choices == 1 && !logprobs && agg0.tool_calls.empty()) {
            const auto& a = agg0;
            std::string& out = response.conn.scratch;
            out.clear();
            out.append("{\"id\":\"");
            out.append(cmpl_id);
            out.append("\",\"object\":\"chat.completion\",\"created\":");
            append_i64_dec(out, created);
            out.append(",\"model\":\"");
            append_json_escaped(out, model_name);
            out.append("\",\"system_fingerprint\":\"");
            append_json_escaped(out, system_fingerprint_);
            out.append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
            append_json_escaped(out, a.content);
            out.push_back('"');
            if (!a.reasoning.empty()) {
                out.append(",\"reasoning_content\":\"");
                append_json_escaped(out, a.reasoning);
                out.push_back('"');
            }
            out.append("},\"logprobs\":null,\"finish_reason\":\"");
            out.append(finish_reason_str(a.fin));
            out.append("\"}],\"usage\":{\"prompt_tokens\":");
            append_i64_dec(out, p_toks);
            out.append(",\"completion_tokens\":");
            append_i64_dec(out, a.comp_toks);
            out.append(",\"total_tokens\":");
            append_i64_dec(out, p_toks + a.comp_toks);
            out.append(",\"prompt_tokens_details\":{\"cached_tokens\":");
            append_i64_dec(out, a.cached_toks);
            out.append("},\"completion_tokens_details\":{\"reasoning_tokens\":");
            append_i64_dec(out, a.reas_toks);
            out.append("}}}");
            response.send(200, "OK", "application/json", out, close_conn, req_id);
            return;
        }
        int total_c_toks = 0;
        int total_r_toks = 0;
        int max_cached_toks = 0;
        Json choices = Json::array();
        for (int ci = 0; ci < n_choices; ++ci) {
            auto& a = (n_choices == 1) ? agg0 : aggs[static_cast<size_t>(ci)];
            total_c_toks += a.comp_toks;
            total_r_toks += a.reas_toks;
            max_cached_toks = std::max(max_cached_toks, a.cached_toks);
            Json msg = Json::object();
            msg["role"] = "assistant";
            if (!a.content.empty() || a.tool_calls.empty()) msg["content"] = a.content;
            else msg["content"] = nullptr;
            if (!a.reasoning.empty()) msg["reasoning_content"] = a.reasoning;
            if (!a.tool_calls.empty()) msg["tool_calls"] = std::move(a.tool_calls);

            Json ch = Json::object();
            ch["index"] = ci;
            ch["message"] = std::move(msg);
            if (logprobs) {
                ch["logprobs"] = make_chat_logprobs_json(a.logprobs, model_);
            } else {
                ch["logprobs"] = nullptr;
            }
            ch["finish_reason"] = finish_reason_str(a.fin);
            choices.push_back(std::move(ch));
        }

        Json resp = Json::object();
        resp["id"] = cmpl_id;
        resp["object"] = "chat.completion";
        resp["created"] = created;
        resp["model"] = model_name;
        resp["system_fingerprint"] = system_fingerprint_;
        resp["choices"] = std::move(choices);
        resp["usage"] = make_usage_json(p_toks, total_c_toks, max_cached_toks, total_r_toks);
        response.json(200, "OK", resp, close_conn, req_id);
    };
}

void HttpServer::handle_completions(const HttpRequest& req, Response& response, bool& close_conn, std::string_view req_id, int64_t now_sec) {
    Json body = Json::parse(req.body_view);
    if (!body.is_object()) {
        response.error(400, "Bad Request", "Request body must be a JSON object", close_conn, req_id);
        return;
    }
    if (!body.contains("prompt") || body.at("prompt").is_null()) {
        response.error(400, "Bad Request", "`prompt` is required", close_conn, req_id,
                   "invalid_request_error", "invalid_request", "prompt");
        return;
    }
    SamplingParams sp = parse_sampling_params(body);
    struct PromptItem {
        std::vector<int32_t> ids;
        std::string text_echo;
    };
    std::vector<PromptItem> prompts;
    const Json& pr = body.at("prompt");
    if (pr.is_string()) {
        PromptItem pi;
        pi.text_echo = pr.as_string();
        pi.ids = model_.encode_text(pi.text_echo);
        prompts.push_back(std::move(pi));
    } else if (pr.is_array()) {
        if (pr.empty()) {
            response.error(400, "Bad Request", "`prompt` array must not be empty", close_conn, req_id,
                       "invalid_request_error", "invalid_request", "prompt");
            return;
        }
        if (pr[0].is_string()) {
            // Multi-prompt string array: ["p1", "p2", ...]
            prompts.reserve(pr.size());
            for (const auto& elem : pr.as_array()) {
                if (!elem.is_string()) {
                    response.error(400, "Bad Request",
                               "`prompt` array elements must all be strings when first element is a string",
                               close_conn, req_id, "invalid_request_error", "invalid_request", "prompt");
                    return;
                }
                PromptItem pi;
                pi.text_echo = elem.as_string();
                pi.ids = model_.encode_text(pi.text_echo);
                prompts.push_back(std::move(pi));
            }
        } else if (pr[0].is_array()) {
            // Multi-prompt token-ID array: [[1, 2], [3, 4], ...]
            prompts.reserve(pr.size());
            for (const auto& sub : pr.as_array()) {
                if (!sub.is_array() || sub.empty()) {
                    response.error(400, "Bad Request",
                               "Each nested `prompt` token array must be a non-empty array of integers",
                               close_conn, req_id, "invalid_request_error", "invalid_request", "prompt");
                    return;
                }
                PromptItem pi;
                pi.ids.reserve(sub.size());
                for (const auto& v : sub.as_array()) {
                    if (!v.is_number()) {
                        response.error(400, "Bad Request", "Nested `prompt` array elements must be integers",
                                   close_conn, req_id, "invalid_request_error", "invalid_request", "prompt");
                        return;
                    }
                    pi.ids.push_back(static_cast<int32_t>(v.as_int()));
                }
                if (sp.echo) pi.text_echo = model_.decode_tokens(pi.ids, false);
                prompts.push_back(std::move(pi));
            }
        } else {
            // Single prompt as token-ID array: [1, 2, 3]
            PromptItem pi;
            pi.ids.reserve(pr.size());
            for (const auto& v : pr.as_array()) {
                if (!v.is_number()) {
                    response.error(400, "Bad Request", "`prompt` array elements must be token IDs or strings",
                               close_conn, req_id, "invalid_request_error", "invalid_request", "prompt");
                    return;
                }
                pi.ids.push_back(static_cast<int32_t>(v.as_int()));
            }
            if (sp.echo) pi.text_echo = model_.decode_tokens(pi.ids, false);
            prompts.push_back(std::move(pi));
        }
    } else {
        response.error(400, "Bad Request", "`prompt` must be a string or array", close_conn, req_id,
                   "invalid_request_error", "invalid_request", "prompt");
        return;
    }

    int max_cap = std::min(cfg_.max_seq_len, cfg_.kv_pool_tokens - 16);
    const int n_choices = std::clamp(sp.n, 1, 64);
    const int num_prompts = static_cast<int>(prompts.size());
    const int total_choices = num_prompts * n_choices;
    if (total_choices > 256) {
        response.error(400, "Bad Request", "Total completion choices (`len(prompt) * n`) exceeds limit of 256",
                   close_conn, req_id, "invalid_request_error", "invalid_request", "prompt");
        return;
    }
    for (const auto& pi : prompts) {
        if (pi.ids.empty()) {
            response.error(400, "Bad Request", "Prompt must contain at least 1 token", close_conn, req_id,
                       "invalid_request_error", "invalid_request", "prompt");
            return;
        }
        if (static_cast<int>(pi.ids.size()) >= max_cap) {
            response.error(400, "Bad Request", "Prompt length exceeds server max_seq_len / kv_pool_tokens",
                       close_conn, req_id, "invalid_request_error", "context_length_exceeded", "prompt");
            return;
        }
    }

    GrammarConstraintSpec gspec = parse_grammar_constraint(
        body, Json::array(), Json("none"), "", sp, /*is_chat=*/false, /*has_reasoning_parser=*/false);
    std::vector<std::shared_ptr<RequestGrammarMatcher>> matchers(static_cast<size_t>(total_choices));
    if (gspec.active()) {
        GrammarEngine* ge = ensure_grammar_engine();
        if (!ge) {
            response.error(400, "Bad Request", "Structured outputs / grammar engine is unavailable", close_conn, req_id);
            return;
        }
        for (int i = 0; i < total_choices; ++i) {
            matchers[static_cast<size_t>(i)] = compile_grammar(*ge, gspec);
        }
    }

    bool stream = body.contains("stream") && body.at("stream").is_bool() ? body.at("stream").as_bool(false) : false;
    bool include_usage = parse_stream_include_usage(body);
    std::string model_name = resolve_request_model_name(body, cfg_.resolved_model_name());

    std::vector<std::shared_ptr<GenerationRequest>> greqs;
    greqs.reserve(static_cast<size_t>(total_choices));
    std::vector<std::string> choice_echo(static_cast<size_t>(total_choices));
    int total_prompt_tokens = 0;
    for (int p = 0; p < num_prompts; ++p) {
        const int plen = static_cast<int>(prompts[static_cast<size_t>(p)].ids.size());
        total_prompt_tokens += plen;
        const int rem_ctx = std::max(1, max_cap - plen);
        const int eff_max_tok = (sp.max_tokens <= 0) ? rem_ctx : std::min(sp.max_tokens, rem_ctx);
        for (int ni = 0; ni < n_choices; ++ni) {
            const int ci = p * n_choices + ni;
            choice_echo[static_cast<size_t>(ci)] = prompts[static_cast<size_t>(p)].text_echo;
            auto greq = std::make_shared<GenerationRequest>();
            greq->is_streaming = stream;
            if (total_choices == 1) {
                greq->request_id.assign(req_id.data(), req_id.size());
            } else {
                greq->request_id.reserve(req_id.size() + 8);
                greq->request_id.append(req_id);
                greq->request_id.append("-c", 2);
                append_i64_dec(greq->request_id, ci);
            }
            greq->prompt_token_ids = (ni + 1 == n_choices)
                                         ? std::move(prompts[static_cast<size_t>(p)].ids)
                                         : prompts[static_cast<size_t>(p)].ids;
            greq->sampling = sp;
            greq->sampling.max_tokens = eff_max_tok;
            if (sp.seed.has_value() && ni > 0) {
                greq->sampling.seed = *sp.seed + static_cast<uint64_t>(ni);
            }
            greq->parse_chat = false;
            apply_request_controls(body, req.find_header("x-request-timeout-ms"), *greq);
            greq->grammar_matcher = std::move(matchers[static_cast<size_t>(ci)]);
            greqs.push_back(std::move(greq));
        }
    }
    if (!response.submit(greqs, stream)) {
        response.error(503, "Service Unavailable",
                       "Server queue overloaded (`max_waiting_requests` reached); retry shortly", close_conn, req_id);
        return;
    }

    std::string cmpl_id = gen_id("cmpl", now_sec);
    int64_t created = now_sec;

    if (stream) {
        response.start_sse(req_id, close_conn);
        std::vector<bool> echoed(static_cast<size_t>(total_choices), !sp.echo);
        std::vector<int> text_offsets(static_cast<size_t>(total_choices), 0);
        if (sp.echo) {
            for (int ci = 0; ci < total_choices; ++ci) {
                text_offsets[static_cast<size_t>(ci)] = static_cast<int>(choice_echo[static_cast<size_t>(ci)].size());
            }
        }
        std::vector<int> comp_toks(static_cast<size_t>(total_choices), 0);
        std::vector<int> cached_per_prompt(static_cast<size_t>(num_prompts), 0);
        response.conn.render = [this, response, cmpl_id = std::move(cmpl_id), created, model_name = std::move(model_name),
            close_conn, include_usage, logprobs = sp.logprobs || sp.top_logprobs > 0, comp_toks = std::move(comp_toks),
            n_choices, total_prompt_tokens, echoed = std::move(echoed),
            text_offsets = std::move(text_offsets), choice_echo = std::move(choice_echo),
            cached_per_prompt = std::move(cached_per_prompt)](std::vector<DeltaEvent>& batch_ev, bool done) mutable {
            for (auto& event : batch_ev) {
                const int ci = event.choice_index;
                const auto& d = event.delta;
                const int pi = ci / n_choices;
                if (d.completion_tokens > comp_toks[static_cast<size_t>(ci)]) {
                    comp_toks[static_cast<size_t>(ci)] = d.completion_tokens;
                }
                if (d.cached_tokens > cached_per_prompt[static_cast<size_t>(pi)]) {
                    cached_per_prompt[static_cast<size_t>(pi)] = d.cached_tokens;
                }

                std::string chunk_text = d.text;
                if (!echoed[static_cast<size_t>(ci)]) {
                    chunk_text = choice_echo[static_cast<size_t>(ci)] + chunk_text;
                    echoed[static_cast<size_t>(ci)] = true;
                }
                bool has_fin = (d.finish_reason != FinishReason::None);
                if (!chunk_text.empty() || has_fin) {
                    Json ch = Json::object();
                    ch["text"] = chunk_text;
                    ch["index"] = ci;
                    if (logprobs && !d.token_logprobs.empty()) {
                        ch["logprobs"] = make_text_completion_logprobs_json(
                            d.token_logprobs, model_, text_offsets[static_cast<size_t>(ci)]);
                        text_offsets[static_cast<size_t>(ci)] += static_cast<int>(d.text.size());
                    } else {
                        ch["logprobs"] = nullptr;
                    }
                    ch["finish_reason"] = has_fin ? Json(finish_reason_str(d.finish_reason)) : Json(nullptr);
                    Json ev = Json::object();
                    ev["id"] = cmpl_id;
                    ev["object"] = "text_completion";
                    ev["created"] = created;
                    ev["model"] = model_name;
                    ev["system_fingerprint"] = system_fingerprint_;
                    ev["choices"] = Json::array();
                    ev["choices"].push_back(std::move(ch));
                    ev["usage"] = nullptr;
                    response.sse_data(ev.dump());
                }
            }
            if (!done) return;
            if (include_usage) {
                int total_comp = 0;
                int total_cached = 0;
                for (int c : comp_toks) total_comp += c;
                for (int cc : cached_per_prompt) total_cached += cc;
                Json ev = Json::object();
                ev["id"] = cmpl_id;
                ev["object"] = "text_completion";
                ev["created"] = created;
                ev["model"] = model_name;
                ev["system_fingerprint"] = system_fingerprint_;
                ev["choices"] = Json::array();
                ev["usage"] = make_usage_json(total_prompt_tokens, total_comp, total_cached);
                response.sse_data(ev.dump());
            }
            response.finish_sse(close_conn);
        };
        return;
    }

    struct TextAgg {
        std::string text;
        std::vector<TokenLogprobInfo> logprobs;
        FinishReason fin = FinishReason::Stop;
        int comp_toks = 0;
        int cached_toks = 0;
    };
    std::vector<TextAgg> aggs(static_cast<size_t>(total_choices));
    if (sp.echo) {
        for (int ci = 0; ci < total_choices; ++ci) {
            aggs[static_cast<size_t>(ci)].text = choice_echo[static_cast<size_t>(ci)];
        }
    }
    response.conn.render = [this, response, cmpl_id = std::move(cmpl_id), created, model_name = std::move(model_name),
        req_id = std::string(req_id), close_conn, logprobs = sp.logprobs || sp.top_logprobs > 0, aggs = std::move(aggs),
        total_choices, num_prompts, n_choices, total_prompt_tokens, echo = sp.echo,
        choice_echo = std::move(choice_echo)](std::vector<DeltaEvent>& batch_ev, bool done) mutable {
        for (auto& ev_item : batch_ev) {
            auto& a = aggs[static_cast<size_t>(ev_item.choice_index)];
            const auto& d = ev_item.delta;
            a.text += d.text;
            if (!d.token_logprobs.empty()) {
                a.logprobs.insert(a.logprobs.end(), d.token_logprobs.begin(), d.token_logprobs.end());
            }
            if (d.finish_reason != FinishReason::None) {
                a.fin = d.finish_reason;
                a.comp_toks = d.completion_tokens;
                a.cached_toks = d.cached_tokens;
            }
        }
        if (!done) return;

        int total_c_toks = 0;
        std::vector<int> cached_per_prompt(static_cast<size_t>(num_prompts), 0);
        Json choices = Json::array();
        for (int ci = 0; ci < total_choices; ++ci) {
            auto& a = aggs[static_cast<size_t>(ci)];
            const int pi = ci / n_choices;
            total_c_toks += a.comp_toks;
            cached_per_prompt[static_cast<size_t>(pi)] = std::max(cached_per_prompt[static_cast<size_t>(pi)], a.cached_toks);
            Json ch = Json::object();
            ch["text"] = a.text;
            ch["index"] = ci;
            if (logprobs) {
                ch["logprobs"] = make_text_completion_logprobs_json(
                    a.logprobs, model_, echo ? static_cast<int>(choice_echo[static_cast<size_t>(ci)].size()) : 0);
            } else {
                ch["logprobs"] = nullptr;
            }
            ch["finish_reason"] = finish_reason_str(a.fin);
            choices.push_back(std::move(ch));
        }
        int total_cached_toks = 0;
        for (int cc : cached_per_prompt) total_cached_toks += cc;
        Json resp = Json::object();
        resp["id"] = cmpl_id;
        resp["object"] = "text_completion";
        resp["created"] = created;
        resp["model"] = model_name;
        resp["system_fingerprint"] = system_fingerprint_;
        resp["choices"] = std::move(choices);
        resp["usage"] = make_usage_json(total_prompt_tokens, total_c_toks, total_cached_toks);
        response.json(200, "OK", resp, close_conn, req_id);
    };
}

void HttpServer::handle_audio_transcriptions(const HttpRequest& req, Response& response, bool& close_conn, std::string_view req_id) {
    auto ct_sv = req.find_header("content-type");
    if (ct_sv.empty() || lower_str(ct_sv).find("multipart/form-data") == std::string::npos) {
        response.error(400, "Bad Request", "Expected multipart/form-data for /v1/audio/transcriptions", close_conn, req_id);
        return;
    }
    auto parts = parse_multipart(std::string(ct_sv), req.body_view);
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
            std::string ts = trim_sv(p.data);
            if (!ts.empty()) {
                char* endp = nullptr;
                double tv = std::strtod(ts.c_str(), &endp);
                if (endp != ts.c_str() + ts.size() || !std::isfinite(tv) || tv < 0.0) {
                    response.error(400, "Bad Request", "`temperature` must be a finite non-negative number", close_conn, req_id);
                    return;
                }
                temperature = static_cast<float>(tv);
            }
        }
    }
    if (file_bytes.empty()) {
        response.error(400, "Bad Request", "Uploaded audio `file` is empty", close_conn, req_id);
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
        response.error(400, "Bad Request", "Audio transcription prompt length exceeds server limit", close_conn, req_id);
        return;
    }
    auto greq = std::make_shared<GenerationRequest>();
    greq->request_id = req_id;
    greq->prompt_token_ids = std::move(prep.prompt_token_ids);
    greq->cache_token_ids = std::move(prep.cache_token_ids);
    greq->sampling.temperature = temperature;
    greq->sampling.max_tokens = std::max(1, max_cap - static_cast<int>(greq->prompt_token_ids.size()));
    greq->sampling.enable_thinking = false;
    greq->multimodal = std::move(prep.multimodal);
    greq->parse_chat = true;
    if (!response.submit({greq}, false)) {
        response.error(503, "Service Unavailable",
                   "Server queue overloaded (`max_waiting_requests` reached); retry shortly", close_conn, req_id);
        return;
    }

    response.conn.render = [response, response_format = std::move(response_format), language = std::move(language),
                            close_conn, req_id, transcript = std::string{}](std::vector<DeltaEvent>& batch, bool done) mutable {
        for (const auto& e : batch) transcript += e.delta.text;
        if (!done) return;
        transcript = trim_sv(transcript);

        if (response_format == "text") {
            response.send(200, "OK", "text/plain", transcript, close_conn, req_id);
            return;
        }
        Json out = Json::object();
        out["text"] = transcript;
        if (response_format == "verbose_json") {
            out["task"] = "transcribe";
            out["language"] = language.empty() ? "auto" : language;
        }
        response.json(200, "OK", out, close_conn, req_id);
    };
}

}  // namespace laminar
