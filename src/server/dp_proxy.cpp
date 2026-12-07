// SPDX-License-Identifier: Apache-2.0
#include "laminar/server/dp_proxy.hpp"

#include "laminar/core/json.hpp"

#include <algorithm>
#include <array>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace laminar {
namespace {

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char c = a[i];
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c != b[i]) return false;
    }
    return true;
}

std::string_view trim_ws(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return sv.substr(b, e - b);
}

// Synchronous probes are confined to startup, before the public listener exists.
bool send_all_fd(int fd, const char* p, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        sent += static_cast<size_t>(r);
    }
    return true;
}

int connect_health_probe(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    timeval tv{1, 0};
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

int pick_free_local_port() {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket() failed allocating internal DP port");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        throw std::runtime_error("bind() failed allocating internal DP port");
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
        ::close(fd);
        throw std::runtime_error("getsockname() failed allocating internal DP port");
    }
    int port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

bool probe_health(int port) {
    int fd = connect_health_probe(port);
    if (fd < 0) return false;
    const char req[] = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    bool ok = send_all_fd(fd, req, sizeof(req) - 1);
    char buf[256];
    ssize_t n = ok ? ::recv(fd, buf, sizeof(buf) - 1, 0) : -1;
    ::close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';
    return std::strstr(buf, "200 OK") != nullptr;
}

std::vector<std::string> parse_visible_gpus(int total_needed) {
    std::vector<std::string> gpus;
    const char* env = std::getenv("ROCR_VISIBLE_DEVICES");
    if (!env || !*env) env = std::getenv("HIP_VISIBLE_DEVICES");
    if (env && *env) {
        std::string_view sv(env);
        size_t pos = 0;
        while (pos < sv.size()) {
            size_t comma = sv.find(',', pos);
            std::string tok(trim_ws(sv.substr(pos, comma - pos)));
            if (!tok.empty()) gpus.push_back(std::move(tok));
            if (comma == std::string_view::npos) break;
            pos = comma + 1;
        }
    }
    if (gpus.empty()) {
        for (int i = 0; i < total_needed; ++i) gpus.push_back(std::to_string(i));
    }
    return gpus;
}

constexpr size_t kHeaderLimit = 1U << 20;
constexpr size_t kBodyLimit = 64U << 20;

bool parse_size(std::string_view text, int base, size_t& n) {
    if (text.empty()) return false;
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), n, base);
    return ec == std::errc{} && end == text.data() + text.size();
}

// The proxy terminates one request per client socket and sends a length-framed
// request upstream. Keep the header and body separate so a fanout or partial
// write never copies the payload.
struct Request {
    enum Phase { Headers, Fixed, ChunkSize, ChunkData, ChunkEnd, Trailers, Ready };
    Phase phase = Headers;
    std::string input, method, path, upstream_head, body;
    size_t remaining = 0, search = 0, trailer_bytes = 0;
    bool send_continue = false;

    bool headers(std::string_view h) {
        size_t nl = h.find("\r\n");
        auto line = h.substr(0, nl);
        size_t a = line.find(' ');
        if (a == line.npos) return false;
        size_t b = line.find(' ', a + 1);
        if (b == line.npos) return false;
        method = line.substr(0, a);
        path = line.substr(a + 1, b - a - 1);
        upstream_head.assign(line.substr(0, b)).append(" HTTP/1.1\r\n");
        bool host = false, chunked = false, length = false;
        while (nl != h.npos) {
            h.remove_prefix(nl + 2);
            nl = h.find("\r\n");
            line = h.substr(0, nl);
            size_t col = line.find(':');
            if (col == line.npos) return false;
            auto key = trim_ws(line.substr(0, col)), value = trim_ws(line.substr(col + 1));
            if (iequals(key, "content-length")) {
                size_t n;
                if (!parse_size(value, 10, n) || n > kBodyLimit || (length && n != remaining))
                    return false;
                length = true;
                remaining = n;
            } else if (iequals(key, "transfer-encoding")) {
                if (!iequals(value, "chunked") || chunked) return false;
                chunked = true;
            } else if (iequals(key, "expect") && iequals(value, "100-continue")) {
                send_continue = true;
            } else if (!iequals(key, "connection") && !iequals(key, "keep-alive")) {
                upstream_head.append(line).append("\r\n");
                host |= iequals(key, "host");
            }
        }
        if (chunked && length) return false;
        if (!host) upstream_head += "Host: 127.0.0.1\r\n";
        phase = chunked ? ChunkSize : Fixed;
        return true;
    }

    bool parse() {
        if (phase == Headers) {
            size_t end = input.find("\r\n\r\n", search);
            if (end == input.npos) {
                search = input.size() > 3 ? input.size() - 3 : 0;
                return input.size() <= kHeaderLimit;
            }
            if (end + 4 > kHeaderLimit || !headers(std::string_view(input).substr(0, end)))
                return false;
            input.erase(0, end + 4);
            search = 0;
        }
        if (phase == Fixed) {
            if (input.size() < remaining) return true;
            input.resize(remaining);
            body.swap(input);
            phase = Ready;
        } else {
            size_t pos = 0;
            while (pos < input.size() && phase != Ready) {
                if (phase == ChunkData) {
                    size_t n = std::min(remaining, input.size() - pos);
                    body.append(input, pos, n);
                    pos += n;
                    remaining -= n;
                    if (!remaining) phase = ChunkEnd;
                } else if (phase == ChunkEnd) {
                    if (input.size() - pos < 2) break;
                    if (input.compare(pos, 2, "\r\n") != 0) return false;
                    pos += 2;
                    phase = ChunkSize;
                } else {
                    size_t end = input.find("\r\n", pos + search);
                    if (end == input.npos) {
                        size_t n = input.size() - pos;
                        if (n > kHeaderLimit - trailer_bytes) return false;
                        search = n - 1;
                        break;
                    }
                    std::string_view line(input.data() + pos, end - pos);
                    pos = end + 2;
                    search = 0;
                    if (phase == Trailers) {
                        trailer_bytes += line.size() + 2;
                        if (trailer_bytes > kHeaderLimit) return false;
                        if (line.empty()) phase = Ready;
                    } else {
                        if (line.size() > kHeaderLimit ||
                            !parse_size(trim_ws(line.substr(0, line.find(';'))), 16, remaining) ||
                            remaining > kBodyLimit - body.size()) return false;
                        phase = remaining ? ChunkData : Trailers;
                    }
                }
            }
            input.erase(0, pos);
        }
        if (phase == Ready) {
            if (!body.empty() || method == "POST" || method == "PUT")
                upstream_head += "Content-Length: " + std::to_string(body.size()) + "\r\n";
            upstream_head += "Connection: close\r\n\r\n";
            std::string{}.swap(input);
        }
        return true;
    }
};

uint64_t fnv1a_prefix_hash(const std::string& body) {
    if (body.empty()) return 0;
    // Hash leading prompt/messages slice (up to 512 chars after "messages"/"prompt") for prefix affinity
    size_t p = body.find("\"messages\"");
    if (p == std::string::npos) p = body.find("\"prompt\"");
    if (p == std::string::npos) return 0;
    size_t len = std::min<size_t>(body.size() - p, 512);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<unsigned char>(body[p + i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<std::string> build_worker_args(
    const std::string& exe_path, const std::vector<std::string>& raw_args, int worker_port) {
    std::vector<std::string> out;
    out.push_back(exe_path);
    out.push_back("serve");
    for (size_t i = 0; i < raw_args.size(); ++i) {
        const std::string& a = raw_args[i];
        auto skip_val = [&](const char* flag) -> bool {
            if (a == flag) { if (i + 1 < raw_args.size()) ++i; return true; }
            std::string pfx = std::string(flag) + "=";
            return a.rfind(pfx, 0) == 0;
        };
        if (skip_val("--dp-size") || skip_val("--data-parallel-size") ||
            skip_val("--host") || skip_val("--port")) {
            continue;
        }
        out.push_back(a);
    }
    out.push_back("--dp-size");
    out.push_back("1");
    out.push_back("--host");
    out.push_back("127.0.0.1");
    out.push_back("--port");
    out.push_back(std::to_string(worker_port));
    return out;
}

struct Fd {
    int fd;
    explicit Fd(int n = -1) : fd(n) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    ~Fd() { reset(); }
    void reset(int n = -1) {
        if (fd != -1) ::close(fd);
        fd = n;
    }
};

struct Worker {
    int rank = 0;
    int port = 0;
    pid_t pid = -1;
    std::string gpu_list;
    std::atomic<int> inflight{0};
};

struct Cluster {
    std::vector<Worker> workers;
    int dp, tp;
    std::string model;
    std::mutex route_mu;
    std::unordered_map<uint64_t, int> prefix_owner;
    uint64_t rr = 0;

    Cluster(int dp, int tp, std::string name)
        : workers(dp), dp(dp), tp(tp), model(std::move(name)) {}

    Worker& acquire(const Request& req) {
        uint64_t h = (req.path == "/v1/chat/completions" || req.path == "/v1/completions")
                   ? fnv1a_prefix_hash(req.body) : 0;
        std::lock_guard lock(route_mu);
        const int start = static_cast<int>(rr % dp);
        int best = start;
        int load = workers[best].inflight.load(std::memory_order_relaxed);
        for (int step = 1; step < dp; ++step) {
            int i = (start + step) % dp;
            int n = workers[i].inflight.load(std::memory_order_relaxed);
            if (n < load) { best = i; load = n; }
        }
        auto owner = prefix_owner.find(h);
        if (h && owner != prefix_owner.end() &&
            workers[owner->second].inflight.load(std::memory_order_relaxed) <= load + 2) {
            best = owner->second;
        } else {
            ++rr;
            if (h) {
                if (prefix_owner.size() > 8192) prefix_owner.clear();
                prefix_owner[h] = best;
            }
        }
        workers[best].inflight.fetch_add(1, std::memory_order_relaxed);
        return workers[best];
    }
};

using Clock = std::chrono::steady_clock;
enum class Route { Forward, Flush, Abort, Loads, Info };
constexpr std::array<const char*, 7> load_keys = {"num_running_reqs", "num_waiting_reqs",
    "num_prefilling_reqs", "num_decoding_reqs", "kv_free_slots", "kv_active_slots", "kv_total_slots"};

struct Session {
    explicit Session(Fd client_fd) : client(std::move(client_fd)) {}
    ~Session() {
        if (assigned) assigned->inflight.fetch_sub(1, std::memory_order_relaxed);
    }
    Fd client, upstream;
    uint32_t client_events = 0, up_events = 0;
    Request req;
    enum { Connecting, Writing, Reading } up_state = Connecting;
    Route route = Route::Forward;
    Worker* assigned = nullptr;
    int rank = 0;
    size_t sent = 0, out_pos = 0;
    std::string output, aggregate_reply;
    bool finished = false, relayed = false, all_ok = true, aborted = false;
    int64_t flushed = 0;
    std::array<int64_t, load_keys.size()> loads{};
    Json replicas;
    Clock::time_point active = Clock::now();

    void json(std::string_view status, const Json& j) {
        active = Clock::now();
        std::string body = j.dump();
        output.append("HTTP/1.1 ").append(status).append("\r\nContent-Type: application/json\r\nContent-Length: ")
              .append(std::to_string(body.size())).append("\r\nAccess-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n").append(body);
        finished = true;
    }
};

bool retry_io() { return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR; }

class ProxyReactor {
public:
    ProxyReactor(int listener, int wake, Cluster& cluster)
        : ep_(::epoll_create1(EPOLL_CLOEXEC)), listener_(listener), cluster_(cluster) {
        if (ep_.fd < 0 || !ctl(EPOLL_CTL_ADD, listener, EPOLLIN | EPOLLEXCLUSIVE, kListener) ||
            !ctl(EPOLL_CTL_ADD, wake, EPOLLIN, kStop))
            throw std::runtime_error("DP proxy epoll setup failed");
    }

    void run(bool supervise) {
        auto next_tick = Clock::now();
        epoll_event events[128];
        for (;;) {
            int count = ::epoll_wait(ep_.fd, events, 128, 250);
            if (count < 0 && errno != EINTR) throw std::runtime_error("DP proxy epoll_wait failed");
            for (int i = 0; i < count; ++i) {
                uint64_t token = events[i].data.u64;
                if (token == kStop) return;  // Level-triggered latch: wake every reactor.
                if (token == kListener) {
                    accept_clients();
                    continue;
                }
                uint64_t id = token >> 1;
                auto it = sessions_.find(id);
                if (it == sessions_.end()) continue;  // Stale event after paired socket closed.
                auto& s = it->second;
                bool keep = token & 1 ? upstream_ready(s, events[i].events) :
                                        client_ready(s, events[i].events);
                if (!keep || !refresh(id, s)) sessions_.erase(it);
            }
            auto now = Clock::now();
            if (now < next_tick) continue;
            next_tick = now + std::chrono::milliseconds(250);
            if (supervise) {
                for (auto& w : cluster_.workers) {
                    int status = 0;
                    if (::waitpid(w.pid, &status, WNOHANG) == w.pid) {
                        w.pid = -1;
                        std::fprintf(stderr, "[laminar] Fatal: DP%d worker exited unexpectedly (status=%d)\n",
                                     w.rank, status);
                        return;
                    }
                }
            }
            for (auto it = sessions_.begin(); it != sessions_.end();) {
                auto& s = it->second;
                auto limit = s.req.phase == Request::Ready && s.route == Route::Forward
                           ? std::chrono::seconds(600) : std::chrono::seconds(30);
                if (now - s.active >= limit) {
                    if (s.upstream.fd < 0 || !s.output.empty()) {
                        it = sessions_.erase(it);
                        continue;
                    }
                    finish_exchange(s, false);
                    if (!refresh(it->first, s)) {
                        it = sessions_.erase(it);
                        continue;
                    }
                }
                ++it;
            }
        }
    }

private:
    static constexpr uint64_t kListener = 0, kStop = 1;
    Fd ep_;
    int listener_;
    Cluster& cluster_;
    uint64_t next_id_ = 1;
    std::unordered_map<uint64_t, Session> sessions_;
    char buffer_[32768];

    bool ctl(int op, int fd, uint32_t mask, uint64_t token) {
        epoll_event ev{};
        ev.events = mask;
        ev.data.u64 = token;
        return ::epoll_ctl(ep_.fd, op, fd, &ev) == 0;
    }

    bool watch(int fd, uint32_t& old, uint32_t want, uint64_t token) {
        if (want == old) return true;
        int op = !old ? EPOLL_CTL_ADD : !want ? EPOLL_CTL_DEL : EPOLL_CTL_MOD;
        if (!ctl(op, fd, want, token)) return false;
        old = want;
        return true;
    }

    bool refresh(uint64_t id, Session& s) {
        if (s.finished && s.output.empty()) return false;
        uint32_t want = EPOLLRDHUP;
        if (s.req.phase != Request::Ready) want |= EPOLLIN;
        if (!s.output.empty()) want |= EPOLLOUT;
        if (!watch(s.client.fd, s.client_events, want, id << 1)) return false;
        if (s.upstream.fd < 0) return true;
        // Don't even watch HUP on a paused backend: it can have unread final
        // response bytes that must be delivered after the client becomes writable.
        want = s.up_state != Session::Reading ? uint32_t(EPOLLOUT) :
               (s.output.empty() || s.route != Route::Forward ? uint32_t(EPOLLIN) : 0U);
        return watch(s.upstream.fd, s.up_events, want, (id << 1) | 1);
    }

    void accept_clients() {
        for (int i = 0; i < 32; ++i) {
            Fd client(::accept4(listener_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC));
            if (client.fd < 0) return;
            int one = 1;
            (void)::setsockopt(client.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
            (void)::setsockopt(client.fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
            auto id = next_id_++;
            auto it = sessions_.try_emplace(id, std::move(client)).first;
            if (!refresh(id, it->second)) sessions_.erase(it);
        }
    }

    bool client_ready(Session& s, uint32_t events) {
        if (events & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) return false;
        if ((events & EPOLLOUT) && !s.output.empty()) {
            ssize_t n = ::send(s.client.fd, s.output.data() + s.out_pos,
                               s.output.size() - s.out_pos, MSG_NOSIGNAL);
            if (n < 0 && !retry_io()) return false;
            if (n > 0) {
                s.active = Clock::now();
                s.out_pos += static_cast<size_t>(n);
                if (s.out_pos == s.output.size()) {
                    s.out_pos = 0;
                    s.output.clear();
                }
            }
        }
        if (!(events & EPOLLIN) || s.req.phase == Request::Ready) return true;
        for (int rd = 0; rd < 8; ++rd) {
            ssize_t n = ::recv(s.client.fd, buffer_, sizeof(buffer_), 0);
            if (n > 0) {
                s.active = Clock::now();
                s.req.input.append(buffer_, static_cast<size_t>(n));
                if (static_cast<size_t>(n) < sizeof(buffer_)) break;
            } else {
                if (rd == 0) return n < 0 && retry_io();
                if (n == 0 || !retry_io()) return false;
                break;
            }
        }
        auto& req = s.req;
        if (!req.parse()) return false;
        if (std::exchange(req.send_continue, false))
            s.output += "HTTP/1.1 100 Continue\r\n\r\n";
        if (req.phase != Request::Ready) return true;
        if (req.method == "POST" && req.path == "/flush_cache") s.route = Route::Flush;
        else if (req.method == "POST" && req.path == "/abort_request") s.route = Route::Abort;
        else if (req.method == "GET" && req.path == "/v1/loads") {
            s.route = Route::Loads;
            s.replicas = Json::array();
        } else if (req.method == "GET" && req.path == "/server_info") s.route = Route::Info;
        else assign(s);
        start_exchange(s);
        return true;
    }

    void assign(Session& s) {
        s.route = Route::Forward;
        s.assigned = &cluster_.acquire(s.req);
        s.rank = s.assigned->rank;
    }

    bool connect_backend(Session& s) {
        s.active = Clock::now();
        s.sent = 0;
        s.upstream.reset(::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
        if (s.upstream.fd < 0) return false;
        int one = 1;
        (void)::setsockopt(s.upstream.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
        (void)::setsockopt(s.upstream.fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(cluster_.workers[s.rank].port));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        int rc = ::connect(s.upstream.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        s.up_state = rc == 0 ? Session::Writing : Session::Connecting;
        return rc == 0 || errno == EINPROGRESS;
    }

    void start_exchange(Session& s) {
        // Immediate connect failures still advance fanout in rank order.
        while (!connect_backend(s) && consume_result(s, false)) {}
        // On localhost, connect() frequently completes synchronously -> send immediately (skip 1 epoll_wait)!
        if (s.upstream.fd >= 0 && s.up_state == Session::Writing) {
            (void)upstream_ready(s, EPOLLOUT);
        }
    }

    void finish_exchange(Session& s, bool ok) {
        if (consume_result(s, ok)) start_exchange(s);
    }

    bool upstream_ready(Session& s, uint32_t events) {
        if (s.upstream.fd < 0) return true;
        if (s.up_state == Session::Connecting) {
            int err = 0;
            socklen_t len = sizeof(err);
            if (::getsockopt(s.upstream.fd, SOL_SOCKET, SO_ERROR, &err, &len) < 0 || err) {
                finish_exchange(s, false);
                return true;
            }
            s.up_state = Session::Writing;
        }
        if (s.up_state == Session::Writing) {
            auto& h = s.req.upstream_head;
            auto& b = s.req.body;
            // Send headers and payload together without constructing a second body.
            iovec parts[2];
            msghdr msg{};
            msg.msg_iov = parts;
            if (s.sent < h.size())
                parts[msg.msg_iovlen++] = {h.data() + s.sent, h.size() - s.sent};
            size_t body_pos = s.sent > h.size() ? s.sent - h.size() : 0;
            if (body_pos < b.size())
                parts[msg.msg_iovlen++] = {b.data() + body_pos, b.size() - body_pos};
            ssize_t n = ::sendmsg(s.upstream.fd, &msg, MSG_NOSIGNAL);
            if (n <= 0) {
                if (n == 0 || !retry_io()) finish_exchange(s, false);
                return true;
            }
            s.active = Clock::now();
            s.sent += static_cast<size_t>(n);
            if (s.sent == h.size() + b.size()) {
                s.up_state = Session::Reading;
                if (s.route == Route::Forward) {
                    std::string{}.swap(b);
                    std::string{}.swap(h);
                }
            }
            return true;
        }
        if (s.route == Route::Forward && !s.output.empty()) return true;
        ssize_t n = ::recv(s.upstream.fd, buffer_, sizeof(buffer_), 0);
        if (n <= 0) {
            if (!n || !retry_io() || (events & EPOLLERR)) finish_exchange(s, n == 0);
            return true;
        }
        s.active = Clock::now();
        size_t size = static_cast<size_t>(n);
        if (s.route != Route::Forward) {
            if (s.aggregate_reply.size() + size > kHeaderLimit + kBodyLimit)
                finish_exchange(s, false);
            else s.aggregate_reply.append(buffer_, size);
            return true;
        }
        s.relayed = true;
        ssize_t sent = ::send(s.client.fd, buffer_, size, MSG_NOSIGNAL);
        if (sent < 0) {
            if (!retry_io()) return false;
            sent = 0;
        }
        if (static_cast<size_t>(sent) != size) s.output.assign(buffer_ + sent, size - sent);
        return true;
    }

    // Return true when another backend exchange is required. The control
    // endpoints run asynchronously in rank order, preserving replica ordering
    // and /server_info's ordinary forwarding fallback.
    bool consume_result(Session& s, bool ok) {
        s.upstream.reset();
        s.up_events = 0;
        if (s.route == Route::Forward) {
            if (!s.relayed) {
                Json err = Json::object();
                err["error"] = "DP replica connection failed";
                s.json("502 Bad Gateway", err);
            } else s.finished = true;
            return false;
        }
        std::string_view raw(s.aggregate_reply);
        size_t end = raw.find("\r\n\r\n");
        auto status = raw.substr(0, raw.find("\r\n"));
        ok = ok && end != raw.npos && status.find(" 200 ") != status.npos;
        if (ok) {
            auto body = raw.substr(end + 4);
            if (s.route == Route::Abort) {
                s.aborted |= body.find("\"aborted\":true") != body.npos ||
                             body.find("\"aborted\": true") != body.npos;
            } else {
                try {
                    Json j = Json::parse(body);
                    if (s.route == Route::Info) {
                        j["dp_size"] = cluster_.dp;
                        j["total_gpus"] = cluster_.dp * cluster_.tp;
                        s.json("200 OK", j);
                        return false;
                    } else if (s.route == Route::Flush) {
                        s.flushed += j.at("flushed_gpu_slots").as_int();
                    } else {
                        for (size_t i = 0; i < load_keys.size(); ++i)
                            s.loads[i] += j[load_keys[i]].as_int();
                        s.replicas.push_back(std::move(j));
                    }
                } catch (const std::runtime_error&) {}  // Ignore malformed replica JSON.
            }
        }
        s.aggregate_reply.clear();
        s.all_ok &= ok;
        if (s.route == Route::Info) {
            assign(s);
            return true;
        }
        if (++s.rank < cluster_.dp) return true;

        Json out = Json::object();
        if (s.route == Route::Abort) {
            out["status"] = s.aborted ? "aborted" : "not_found";
            out["aborted"] = s.aborted;
        } else if (s.route == Route::Flush) {
            {
                std::lock_guard lock(cluster_.route_mu);
                cluster_.prefix_owner.clear();
            }
            out["status"] = s.all_ok ? "ok" : "partial";
            out["dp_size"] = cluster_.dp;
            out["flushed_gpu_slots"] = s.flushed;
        } else {
            out["model"] = cluster_.model;
            out["dp_size"] = cluster_.dp;
            out["tp_size"] = cluster_.tp;
            for (size_t i = 0; i < load_keys.size(); ++i) out[load_keys[i]] = s.loads[i];
            out["kv_cache_utilization"] = s.loads[6] > 0 ? double(s.loads[5]) / s.loads[6] : 0.0;
            out["replicas"] = std::move(s.replicas);
        }
        s.json(s.route == Route::Flush && !s.all_ok ? "503 Service Unavailable" : "200 OK", out);
        return false;
    }
};

}  // namespace

DpProxyServer::DpProxyServer(const LaminarConfig& cfg, std::string exe_path, std::vector<std::string> raw_args)
    : cfg_(cfg), exe_path_(std::move(exe_path)), raw_args_(std::move(raw_args)),
      wake_fd_(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)) {}

DpProxyServer::~DpProxyServer() {
    stop();
    if (wake_fd_ >= 0) ::close(wake_fd_);
}

void DpProxyServer::stop() {
    static_assert(std::atomic<bool>::is_always_lock_free);
    const int saved_errno = errno;
    stop_.store(true, std::memory_order_relaxed);
    const uint64_t one = 1;
    if (wake_fd_ >= 0)
        while (::write(wake_fd_, &one, sizeof(one)) < 0 && errno == EINTR) {}
    errno = saved_errno;
}

int DpProxyServer::run() {
    if (wake_fd_ < 0) {
        std::fprintf(stderr, "[laminar] Failed to create DP proxy shutdown eventfd\n");
        return 1;
    }
    const int dp = std::max(1, cfg_.dp_size);
    const int tp = std::max(1, cfg_.tp_size);
    const int total_gpus = dp * tp;
    std::vector<std::string> gpus = parse_visible_gpus(total_gpus);
    if (static_cast<int>(gpus.size()) < total_gpus) {
        std::fprintf(stderr,
                     "[laminar] Error: --dp-size %d --tp-size %d requires %d visible GPUs, found %zu\n",
                     dp, tp, total_gpus, gpus.size());
        return 1;
    }

    Cluster cluster(dp, tp, cfg_.resolved_model_name());
    auto& workers = cluster.workers;

    for (int d = 0; d < dp; ++d) {
        auto& w = workers[d];
        w.rank = d;
        w.port = pick_free_local_port();
        for (int g = 0; g < tp; ++g) {
            if (g) w.gpu_list += ",";
            w.gpu_list += gpus[d * tp + g];
        }
    }

    auto kill_all_workers = [&]() {
        for (auto& w : workers) {
            if (w.pid > 0) (void)::kill(w.pid, SIGTERM);
        }
        for (int ms = 0; ms < 5000; ms += 50) {
            bool any_alive = false;
            for (auto& w : workers) {
                if (w.pid > 0) {
                    int st = 0;
                    pid_t r = ::waitpid(w.pid, &st, WNOHANG);
                    if (r == w.pid) w.pid = -1;
                    else any_alive = true;
                }
            }
            if (!any_alive) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        for (auto& w : workers) {
            if (w.pid > 0) {
                (void)::kill(w.pid, SIGKILL);
                int st = 0;
                while (::waitpid(w.pid, &st, 0) < 0 && errno == EINTR) {}
                w.pid = -1;
            }
        }
    };

    std::fprintf(stderr, "[laminar] Starting %dDP x %dTP replica cluster (%d GPUs) on %s:%d\n",
                 dp, tp, total_gpus, cfg_.host.c_str(), cfg_.port);

    for (auto& w : workers) {
        if (stop_.load()) {
            kill_all_workers();
            return 0;
        }
        std::vector<std::string> wargs = build_worker_args(exe_path_, raw_args_, w.port);
        std::vector<char*> argv_c;
        argv_c.reserve(wargs.size() + 1);
        for (auto& s : wargs) argv_c.push_back(s.data());
        argv_c.push_back(nullptr);

        pid_t pid = ::fork();
        if (pid < 0) {
            std::fprintf(stderr, "[laminar] fork() failed spawning DP worker %d\n", w.rank);
            kill_all_workers();
            return 1;
        }
        if (pid == 0) {
            ::setenv("ROCR_VISIBLE_DEVICES", w.gpu_list.c_str(), 1);
            ::unsetenv("HIP_VISIBLE_DEVICES");
            ::unsetenv("CUDA_VISIBLE_DEVICES");
            ::setenv("LAMINAR_DP_REPLICAS", std::to_string(dp).c_str(), 1);
            ::execv(exe_path_.c_str(), argv_c.data());
            std::fprintf(stderr, "[laminar] execv(%s) failed for DP worker %d: %s\n",
                         exe_path_.c_str(), w.rank, std::strerror(errno));
            _exit(127);
        }
        w.pid = pid;
        std::fprintf(stderr, "[laminar] DP%d spawned pid=%d GPUs=%s internal_port=%d\n",
                     w.rank, static_cast<int>(pid), w.gpu_list.c_str(), w.port);
    }

    // Wait for all DP workers to pass /health (up to 10 minutes for cold model load)
    std::vector<bool> ready(dp, false);
    const auto t_start = std::chrono::steady_clock::now();
    while (!stop_.load()) {
        int ready_cnt = 0;
        for (int d = 0; d < dp && !stop_.load(); ++d) {
            if (!ready[d]) {
                int st = 0;
                pid_t r = ::waitpid(workers[d].pid, &st, WNOHANG);
                if (r == workers[d].pid) {
                    workers[d].pid = -1;
                    std::fprintf(stderr, "[laminar] Fatal: DP%d exited during startup (status=%d)\n", d, st);
                    kill_all_workers();
                    return 1;
                }
                if (probe_health(workers[d].port)) {
                    ready[d] = true;
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    std::fprintf(stderr, "[laminar] DP%d ready in %.1fs (GPUs=%s port=%d)\n",
                                 d, sec, workers[d].gpu_list.c_str(), workers[d].port);
                }
            }
            if (ready[d]) ++ready_cnt;
        }
        if (ready_cnt == dp) break;
        if (std::chrono::steady_clock::now() - t_start > std::chrono::minutes(10)) {
            std::fprintf(stderr, "[laminar] Fatal: timed out waiting for DP workers to become ready\n");
            kill_all_workers();
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (stop_.load()) {
        kill_all_workers();
        return 0;
    }

    // Bind public proxy socket
    Fd listener(::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
    if (listener.fd < 0) {
        kill_all_workers();
        return 1;
    }
    int one = 1;
    (void)::setsockopt(listener.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (cfg_.host == "0.0.0.0" || cfg_.host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (::bind(listener.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(listener.fd, 1024) != 0) {
        std::fprintf(stderr, "[laminar] Failed to bind DP proxy on %s:%d: %s\n",
                     cfg_.host.c_str(), cfg_.port, std::strerror(errno));
        stop();
        kill_all_workers();
        return 1;
    }

    const int n = std::clamp(cfg_.http_threads, 1, 64);
    std::vector<std::thread> pool;
    std::atomic<int> status{0};
    auto serve = [&](bool supervise) {
        try {
            ProxyReactor reactor(listener.fd, wake_fd_, cluster);
            reactor.run(supervise);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[laminar] %s\n", e.what());
            status.store(1);
        }
        stop();
    };
    try {
        pool.reserve(n - 1);
        for (int i = 1; i < n; ++i) pool.emplace_back(serve, false);
        std::fprintf(stderr, "[laminar] Native %dDP x %dTP HTTP/SSE proxy listening on http://%s:%d (%d reactors)\n",
                     dp, tp, cfg_.host.c_str(), cfg_.port, n);
        std::fflush(stderr);
        serve(true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[laminar] Failed to start DP proxy reactors: %s\n", e.what());
        status.store(1);
        stop();
    }
    for (auto& thread : pool) thread.join();
    listener.reset();
    kill_all_workers();
    return status.load();
}

}  // namespace laminar
