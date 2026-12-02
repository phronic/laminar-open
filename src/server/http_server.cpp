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
#include <locale>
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

std::string sanitize_header_val(std::string_view sv) {
    std::string out;
    out.reserve(std::min<size_t>(sv.size(), 128));
    for (char c : sv) {
        if (c == '\r' || c == '\n') continue;
        if (out.size() >= 128) break;
        out.push_back(c);
    }
    return out;
}

std::string_view metric_endpoint(std::string_view path) {
    static constexpr std::string_view routes[] = {
        "/health", "/health_generate", "/metrics", "/v1/metrics.json", "/v1/loads",
        "/server_info", "/flush_cache", "/abort_request", "/v1/models", "/tokenize",
        "/v1/tokenize", "/detokenize", "/v1/detokenize", "/v1/chat/completions",
        "/v1/completions", "/v1/audio/transcriptions"
    };
    if (path.starts_with("/v1/models/")) return "/v1/models/{id}";
    for (std::string_view route : routes) {
        if (route == path) return route;
    }
    return "unknown";
}

}  // namespace

// One final response per request (including SSE, which commits its status before streaming).
struct HttpServer::Response {
    HttpServer& server;
    const HttpRequest& request;
    int fd;
    bool committed = false;

    void record_status(int status) {
        if (committed) return;
        const auto endpoint = metric_endpoint(request.path);
        std::lock_guard lock(server.http_metrics_mu_);
        ++server.http_requests_[{endpoint, status}];
        committed = true;
    }

    void send(int status, const char* status_text, const char* content_type, const std::string& body,
              bool close_conn = true, const std::string& req_id = "", const std::string& extra_headers = "");
    void json(int status, const char* status_text, const Json& body, bool close_conn = true,
              const std::string& req_id = "", const std::string& extra_headers = "");
    void error(int status, const char* status_text, const std::string& msg, bool close_conn = true,
               const std::string& req_id = "", const char* err_type = nullptr, const char* err_code = nullptr,
               const char* param = nullptr, const std::string& extra_headers = "");
    bool start_sse(const std::string& req_id);
};

void HttpServer::Response::send(
    int status, const char* status_text, const char* content_type, const std::string& body,
    bool close_conn, const std::string& req_id, const std::string& extra_headers) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Expose-Headers: X-Request-Id, Retry-After\r\n";
    if (!req_id.empty()) {
        oss << "X-Request-Id: " << sanitize_header_val(req_id) << "\r\n";
    }
    if (!extra_headers.empty()) {
        oss << extra_headers;
    }
    oss << "Connection: " << (close_conn ? "close" : "keep-alive") << "\r\n";
    if (!close_conn) {
        oss << "Keep-Alive: timeout=30\r\n";
    }
    oss << "\r\n";
    std::string hdr = oss.str();
    record_status(status);
    (void)send_all(fd, hdr.data(), hdr.size());
    if (!body.empty()) (void)send_all(fd, body.data(), body.size());
}

void HttpServer::Response::json(int status, const char* status_text, const Json& body,
                               bool close_conn, const std::string& req_id, const std::string& extra_headers) {
    send(status, status_text, "application/json", body.dump(), close_conn, req_id, extra_headers);
}

void HttpServer::Response::error(int status, const char* status_text, const std::string& msg,
                                bool close_conn, const std::string& req_id,
                                const char* err_type, const char* err_code,
                                const char* param, const std::string& extra_headers) {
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
    std::string hdrs = extra_headers;
    if (status == 503 && hdrs.find("Retry-After:") == std::string::npos) {
        hdrs += "Retry-After: 1\r\n";
    }
    json(status, status_text, err, close_conn, req_id, hdrs);
}

bool HttpServer::Response::start_sse(const std::string& req_id) {
    std::ostringstream oss;
    oss << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/event-stream\r\n"
        << "Cache-Control: no-cache\r\n"
        << "Transfer-Encoding: chunked\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Expose-Headers: X-Request-Id\r\n";
    if (!req_id.empty()) {
        oss << "X-Request-Id: " << sanitize_header_val(req_id) << "\r\n";
    }
    oss << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    record_status(200);
    return send_all(fd, hdr.data(), hdr.size());
}

namespace {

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
        double tp = body.at("top_p").as_double(1.0);
        if (!std::isfinite(tp) || tp <= 0.0 || tp > 1.0) {
            throw std::invalid_argument("`top_p` must be in (0, 1]");
        }
        sp.top_p = static_cast<float>(tp);
    }
    if (body.contains("top_k") && !body.at("top_k").is_null()) {
        if (!body.at("top_k").is_number()) {
            throw std::invalid_argument("`top_k` must be an integer");
        }
        int64_t tk = body.at("top_k").as_int(-1);
        if (tk < -1) {
            throw std::invalid_argument("`top_k` must be -1, 0 (disabled), or >= 1");
        }
        sp.top_k = static_cast<int>(std::min<int64_t>(tk, 1048576));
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
    if (body.contains("min_tokens") && !body.at("min_tokens").is_null()) {
        if (!body.at("min_tokens").is_number()) {
            throw std::invalid_argument("`min_tokens` must be an integer");
        }
        int64_t mnt = body.at("min_tokens").as_int(0);
        if (mnt < 0) throw std::invalid_argument("`min_tokens` must be >= 0");
        sp.min_tokens = static_cast<int>(std::min<int64_t>(mnt, 1048576));
    }
    if (body.contains("n") && !body.at("n").is_null()) {
        if (!body.at("n").is_number()) {
            throw std::invalid_argument("`n` must be an integer");
        }
        int64_t nv = body.at("n").as_int(1);
        if (nv < 1 || nv > 64) {
            throw std::invalid_argument("`n` must be in [1, 64]");
        }
        sp.n = static_cast<int>(nv);
    }
    if (body.contains("repetition_penalty") && !body.at("repetition_penalty").is_null()) {
        if (!body.at("repetition_penalty").is_number()) {
            throw std::invalid_argument("`repetition_penalty` must be a number");
        }
        double rp = body.at("repetition_penalty").as_double(1.0);
        if (!std::isfinite(rp) || rp <= 0.0) {
            throw std::invalid_argument("`repetition_penalty` must be > 0");
        }
        sp.repetition_penalty = static_cast<float>(rp);
    }
    if (body.contains("presence_penalty") && !body.at("presence_penalty").is_null()) {
        if (!body.at("presence_penalty").is_number()) {
            throw std::invalid_argument("`presence_penalty` must be a number");
        }
        double pp = body.at("presence_penalty").as_double(0.0);
        if (!std::isfinite(pp) || pp < -2.0 || pp > 2.0) {
            throw std::invalid_argument("`presence_penalty` must be in [-2, 2]");
        }
        sp.presence_penalty = static_cast<float>(pp);
    }
    if (body.contains("frequency_penalty") && !body.at("frequency_penalty").is_null()) {
        if (!body.at("frequency_penalty").is_number()) {
            throw std::invalid_argument("`frequency_penalty` must be a number");
        }
        double fp = body.at("frequency_penalty").as_double(0.0);
        if (!std::isfinite(fp) || fp < -2.0 || fp > 2.0) {
            throw std::invalid_argument("`frequency_penalty` must be in [-2, 2]");
        }
        sp.frequency_penalty = static_cast<float>(fp);
    }
    if (body.contains("logit_bias") && !body.at("logit_bias").is_null()) {
        if (!body.at("logit_bias").is_object()) {
            throw std::invalid_argument("`logit_bias` must be an object mapping token IDs to biases");
        }
        for (const auto& [k, v] : body.at("logit_bias").as_object()) {
            if (!v.is_number()) throw std::invalid_argument("`logit_bias` values must be numbers");
            char* endp = nullptr;
            long long tid = std::strtoll(k.c_str(), &endp, 10);
            if (k.empty() || endp != k.c_str() + k.size() || tid < 0) {
                throw std::invalid_argument("`logit_bias` keys must be non-negative integer token IDs");
            }
            double bv = v.as_double(0.0);
            if (!std::isfinite(bv) || bv < -100.0 || bv > 100.0) {
                throw std::invalid_argument("`logit_bias` values must be in [-100, 100]");
            }
            sp.logit_bias.emplace_back(static_cast<int32_t>(tid), static_cast<float>(bv));
        }
    }
    if (body.contains("logprobs") && !body.at("logprobs").is_null()) {
        const Json& lp = body.at("logprobs");
        if (lp.is_bool()) {
            sp.logprobs = lp.as_bool(false);
        } else if (lp.is_number()) {
            int64_t lv = lp.as_int(0);
            if (lv < 0 || lv > 20) throw std::invalid_argument("`logprobs` integer must be in [0, 20]");
            sp.logprobs = true;
            sp.top_logprobs = static_cast<int>(lv);
        } else {
            throw std::invalid_argument("`logprobs` must be a boolean or integer");
        }
    }
    if (body.contains("top_logprobs") && !body.at("top_logprobs").is_null()) {
        if (!body.at("top_logprobs").is_number()) {
            throw std::invalid_argument("`top_logprobs` must be an integer");
        }
        int64_t tlp = body.at("top_logprobs").as_int(0);
        if (tlp < 0 || tlp > 20) {
            throw std::invalid_argument("`top_logprobs` must be in [0, 20]");
        }
        sp.top_logprobs = static_cast<int>(tlp);
        if (tlp > 0) sp.logprobs = true;
    }
    if (body.contains("echo") && body.at("echo").is_bool()) {
        sp.echo = body.at("echo").as_bool(false);
    }
    if (body.contains("include_stop_str_in_output") && body.at("include_stop_str_in_output").is_bool()) {
        sp.include_stop_str_in_output = body.at("include_stop_str_in_output").as_bool(false);
    }
    if (body.contains("parallel_tool_calls") && body.at("parallel_tool_calls").is_bool()) {
        sp.parallel_tool_calls = body.at("parallel_tool_calls").as_bool(true);
    }
    if (body.contains("ignore_eos") && body.at("ignore_eos").is_bool()) {
        sp.ignore_eos = body.at("ignore_eos").as_bool(false);
    }
    if (body.contains("skip_special_tokens") && body.at("skip_special_tokens").is_bool()) {
        sp.skip_special_tokens = body.at("skip_special_tokens").as_bool(true);
    }
    if (body.contains("seed") && !body.at("seed").is_null()) {
        if (!body.at("seed").is_number()) {
            throw std::invalid_argument("`seed` must be an integer");
        }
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
    if (body.contains("reasoning_effort") && body.at("reasoning_effort").is_string()) {
        std::string eff = lower_str(body.at("reasoning_effort").as_string());
        if (eff == "none" || eff == "off") sp.enable_thinking = false;
        else if (eff == "low" || eff == "medium" || eff == "high" || eff == "max") sp.enable_thinking = true;
        else throw std::invalid_argument("Unsupported `reasoning_effort`: '" + eff + "'");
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

constexpr auto kMinSseEmitInterval = std::chrono::milliseconds(10);  // 100 events/s max, 0 min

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

void apply_request_controls(const Json& body, const std::unordered_map<std::string, std::string>& headers,
                            GenerationRequest& greq) {
    if (body.contains("cache_salt") && body.at("cache_salt").is_string()) {
        greq.cache_salt = body.at("cache_salt").as_string();
    }
    if (body.contains("disable_prefix_cache") && body.at("disable_prefix_cache").is_bool()) {
        greq.disable_prefix_cache = body.at("disable_prefix_cache").as_bool(false);
    } else if (body.contains("ignore_prefix_cache") && body.at("ignore_prefix_cache").is_bool()) {
        greq.disable_prefix_cache = body.at("ignore_prefix_cache").as_bool(false);
    }
    if (body.contains("priority") && body.at("priority").is_number()) {
        greq.priority = static_cast<int>(std::clamp<int64_t>(body.at("priority").as_int(), -1000, 1000));
    }
    if (body.contains("timeout_ms") && body.at("timeout_ms").is_number()) {
        greq.timeout_ms = static_cast<int>(std::max<int64_t>(0, body.at("timeout_ms").as_int()));
    } else if (body.contains("request_timeout_ms") && body.at("request_timeout_ms").is_number()) {
        greq.timeout_ms = static_cast<int>(std::max<int64_t>(0, body.at("request_timeout_ms").as_int()));
    } else if (auto tit = headers.find("x-request-timeout-ms"); tit != headers.end()) {
        size_t parsed = 0;
        if (parse_strict_size_t(tit->second, parsed)) {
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
        dst.token_logprobs.insert(dst.token_logprobs.end(), src.token_logprobs.begin(), src.token_logprobs.end());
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


/// Multi-choice (`n >= 1`) thread-safe event channel multiplexing `n` concurrent `GenerationRequest`s
/// onto one HTTP/SSE response with per-choice index tracking and clean disconnect abort.
struct MultiChoiceChannel {
    struct Event {
        int choice_index = 0;
        EngineOutputDelta delta;
        bool done = false;
    };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> q;
    int remaining = 0;

    explicit MultiChoiceChannel(int n) : remaining(n) {}

    void push(int choice_idx, const EngineOutputDelta& d, bool done) {
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(Event{choice_idx, d, done});
            if (done && remaining > 0) --remaining;
        }
        cv.notify_one();
    }

    /// Wait up to `timeout_ms` for at least one event, then drain all currently queued events.
    /// Returns: 1 = drained >=1 event, 0 = timed out, -1 = all choices done & queue empty.
    int pop_batch_for(std::vector<Event>& out, int timeout_ms) {
        out.clear();
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty() || remaining == 0; })) {
            return 0;
        }
        if (q.empty()) return -1;
        while (!q.empty()) {
            out.push_back(std::move(q.front()));
            q.pop_front();
        }
        return 1;
    }

    /// Coalesce additional incoming events until `deadline` or all choices complete (keeps SSE <=100Hz!).
    void coalesce_until(std::vector<Event>& out, std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(mu);
        while (true) {
            while (!q.empty()) {
                out.push_back(std::move(q.front()));
                q.pop_front();
            }
            if (remaining == 0 || std::chrono::steady_clock::now() >= deadline) break;
            cv.wait_until(lk, deadline, [&]() { return !q.empty() || remaining == 0; });
        }
    }

    bool all_done() {
        std::lock_guard<std::mutex> lk(mu);
        return remaining == 0 && q.empty();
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
    : cfg_(cfg), model_(model), scheduler_(scheduler) {
    system_fingerprint_ = "fp_laminar_" + model_.model_type() + "_tp" + std::to_string(cfg_.tp_size);
}

HttpServer::~HttpServer() { stop(); }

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
    legacy("laminar_http_workers", "gauge", "Number of HTTP workers", workers_.size());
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
        // No scheduler lock or socket I/O while taking the HTTP-side snapshot.
        std::lock_guard lock(http_metrics_mu_);
        for (const auto& [key, count] : http_requests_) {
            const auto& [endpoint, status] = key;
            out << "sglang:http_requests_total{" << model_label << ",endpoint=\"" << endpoint
                << "\",status=\"" << status << "\"} " << count << '\n';
        }
        s["grammar_compilation_time_seconds"] = grammar_compile_hist_.snapshot();
        s["num_grammar_total"] = s.at("grammar_compilation_time_seconds").at("count").as_int();
        s["get_loads_duration_seconds"] = get_loads_hist_.snapshot();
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
    const int n_workers = std::clamp(cfg_.http_threads, 1, 1024);
    workers_.reserve(static_cast<size_t>(n_workers));
    for (int i = 0; i < n_workers; ++i) {
        workers_.emplace_back(&HttpServer::worker_loop, this);
    }
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    std::fprintf(stderr, "[laminar] Native C++20 HTTP/SSE server listening on http://%s:%d (%d workers)\n",
                 cfg_.host.c_str(), bound_port_, n_workers);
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
    {
        std::lock_guard<std::mutex> lk(conn_mu_);
        while (!conn_queue_.empty()) {
            ::close(conn_queue_.front());
            conn_queue_.pop_front();
        }
    }
    conn_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

void HttpServer::worker_loop() {
    while (true) {
        int cfd = -1;
        {
            std::unique_lock<std::mutex> lk(conn_mu_);
            conn_cv_.wait(lk, [&]() { return !conn_queue_.empty() || stop_.load(); });
            if (conn_queue_.empty()) {
                if (stop_.load()) return;
                continue;
            }
            cfd = conn_queue_.front();
            conn_queue_.pop_front();
        }
        active_connections_.fetch_add(1, std::memory_order_relaxed);
        this->handle_client(cfd);
        ::close(cfd);
        active_connections_.fetch_sub(1, std::memory_order_relaxed);
    }
}

void HttpServer::accept_loop() {
    const size_t max_conn_q = static_cast<size_t>(std::max(256, cfg_.http_threads * 8));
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
        bool pushed = false;
        {
            std::lock_guard<std::mutex> lk(conn_mu_);
            if (conn_queue_.size() < max_conn_q) {
                conn_queue_.push_back(cfd);
                pushed = true;
            }
        }
        if (pushed) {
            conn_cv_.notify_one();
        } else {
            HttpRequest req;
            Response response{*this, req, cfd};
            response.error(503, "Service Unavailable",
                       "HTTP connection queue saturated; retry shortly", true);
            ::close(cfd);
        }
    }
}

bool HttpServer::check_auth(const HttpRequest& req, Response& response, bool close_conn, const std::string& req_id) {
    if (cfg_.api_key.empty()) return true;
    auto it = req.headers.find("authorization");
    if (it == req.headers.end() || it->second != ("Bearer " + cfg_.api_key)) {
        response.error(401, "Unauthorized", "Invalid or missing Bearer API key", close_conn, req_id);
        return false;
    }
    return true;
}

bool HttpServer::read_http_request(Response& response, HttpRequest& req, std::string& carry_buf, bool is_first_req) {
    const int fd = response.fd;
    req = HttpRequest{};
    char buf[16384];
    size_t hdr_end = carry_buf.find("\r\n\r\n");
    while (hdr_end == std::string::npos) {
        if (carry_buf.size() > kMaxHeaderBytes) {
            response.error(431, "Request Header Fields Too Large", "HTTP header exceeds 1 MiB limit", true);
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
        response.error(431, "Request Header Fields Too Large", "HTTP header exceeds 1 MiB limit", true);
        return false;
    }

    std::string_view hdr_view(carry_buf.data(), hdr_end);
    size_t line_end = hdr_view.find("\r\n");
    std::string_view req_line = hdr_view.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 || sp2 <= sp1 + 1) {
        response.error(400, "Bad Request", "Malformed HTTP request line", true);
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
            response.error(501, "Not Implemented", "Unsupported Transfer-Encoding: " + teit->second, true);
            return false;
        }
    }

    if (is_chunked) {
        req.body.clear();
        while (true) {
            size_t crlf = carry_buf.find("\r\n");
            while (crlf == std::string::npos) {
                if (carry_buf.size() > 1024) {
                    response.error(400, "Bad Request", "Malformed chunked transfer header", true);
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
                response.error(400, "Bad Request", "Empty chunk size", true);
                return false;
            }
            char* endp = nullptr;
            errno = 0;
            unsigned long long chunk_sz = std::strtoull(hex_str.c_str(), &endp, 16);
            if (errno != 0 || endp != hex_str.c_str() + hex_str.size()) {
                response.error(400, "Bad Request", "Invalid hex chunk size", true);
                return false;
            }
            carry_buf.erase(0, crlf + 2);
            if (chunk_sz == 0) {
                while (true) {
                    size_t tr = carry_buf.find("\r\n");
                    while (tr == std::string::npos) {
                        if (carry_buf.size() > kMaxHeaderBytes) {
                            response.error(400, "Bad Request", "Malformed chunked trailer", true);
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
                response.error(413, "Payload Too Large", "Request body exceeds 64 MiB limit", true);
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
                response.error(400, "Bad Request", "Missing CRLF after chunk payload", true);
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
            response.error(400, "Bad Request", "Invalid Content-Length header", true);
            return false;
        }
    }
    if (content_len > kMaxBodyBytes) {
        response.error(413, "Payload Too Large", "Request body exceeds 64 MiB limit", true);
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
        Response response{*this, req, fd};
        if (!read_http_request(response, req, carry_buf, is_first_req)) return;
        is_first_req = false;
        bool close_conn = req.close_connection || stop_.load();
        std::string req_id;
        if (auto rit = req.headers.find("x-request-id"); rit != req.headers.end() && !rit->second.empty()) {
            req_id = sanitize_header_val(rit->second);
        }
        if (req_id.empty()) req_id = gen_id("req");

        if (req.method == "OPTIONS") {
            response.send(204, "No Content", "text/plain", "", close_conn, req_id);
            if (close_conn) return;
            continue;
        }

        try {
            if (req.method == "GET" && req.path == "/health") {
                Json j = Json::object();
                j["status"] = "ok";
                j["model"] = cfg_.resolved_model_name();
                j["runtime"] = model_.runtime_info();
                response.json(200, "OK", j, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if ((req.method == "GET" || req.method == "POST") && req.path == "/health_generate") {
                handle_health_generate(req, response, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "GET" && req.path == "/metrics") {
                response.send(200, "OK", "text/plain; version=0.0.4; charset=utf-8",
                              render_prometheus_metrics(), close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (!check_auth(req, response, close_conn, req_id)) {
                if (close_conn) return;
                continue;
            }

            if (req.method == "GET" && req.path == "/v1/metrics.json") {
                Json j = Json::object();
                j["runtime"] = model_.runtime_info();
                j["scheduler"] = scheduler_.snapshot_metrics();
                Json http = Json::object();
                http["active_connections"] = active_connections_.load(std::memory_order_relaxed);
                http["workers"] = workers_.size();
                j["http"] = std::move(http);
                response.json(200, "OK", j, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "GET" && req.path == "/v1/loads") {
                const auto start = std::chrono::steady_clock::now();
                Json m = scheduler_.snapshot_metrics();
                const Json& kv = m.at("kv_cache");
                const int total_slots = std::max(1, static_cast<int>(kv.at("total_slots").as_int()));
                const int active_slots = static_cast<int>(kv.at("active_slots").as_int());
                Json j = Json::object();
                j["model"] = cfg_.resolved_model_name();
                j["num_running_reqs"] = m.at("queue_prefilling").as_int() + m.at("queue_decoding").as_int();
                j["num_waiting_reqs"] = m.at("queue_waiting").as_int();
                j["num_prefilling_reqs"] = m.at("queue_prefilling").as_int();
                j["num_decoding_reqs"] = m.at("queue_decoding").as_int();
                j["max_num_seqs"] = cfg_.max_num_seqs;
                j["max_waiting_requests"] = cfg_.max_waiting_requests;
                j["kv_cache_utilization"] = static_cast<double>(active_slots) / static_cast<double>(total_slots);
                j["kv_free_slots"] = kv.at("free_slots").as_int();
                j["kv_active_slots"] = active_slots;
                j["kv_total_slots"] = total_slots;
                j["active_http_connections"] = active_connections_.load(std::memory_order_relaxed);
                j["http_workers"] = workers_.size();
                {
                    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    std::lock_guard lock(http_metrics_mu_);
                    get_loads_hist_.observe(seconds);
                }
                response.json(200, "OK", j, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "GET" && req.path == "/server_info") {
                Json j = Json::object();
                j["model_path"] = cfg_.model_path;
                j["served_model_name"] = cfg_.resolved_model_name();
                j["model_type"] = model_.model_type();
                j["architecture"] = model_.hf_architecture();
                j["tp_size"] = cfg_.tp_size;
                j["max_seq_len"] = cfg_.max_seq_len;
                j["max_num_seqs"] = cfg_.max_num_seqs;
                j["max_waiting_requests"] = cfg_.max_waiting_requests;
                j["http_threads"] = cfg_.http_threads;
                j["enable_prefix_cache"] = cfg_.enable_prefix_cache;
                j["enable_speculative"] = cfg_.enable_speculative;
                j["system_fingerprint"] = system_fingerprint_;
                j["runtime"] = model_.runtime_info();
                response.json(200, "OK", j, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/flush_cache") {
                int flushed = scheduler_.flush_cache();
                Json j = Json::object();
                j["status"] = "ok";
                j["flushed_gpu_slots"] = flushed;
                response.json(200, "OK", j, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/abort_request") {
                Json j = Json::parse(req.body);
                if (!j.is_object()) {
                    response.error(400, "Bad Request", "Request body must be a JSON object", close_conn, req_id);
                    if (close_conn) return;
                    continue;
                }
                std::string target_rid;
                if (j.contains("rid") && j.at("rid").is_string()) target_rid = j.at("rid").as_string();
                else if (j.contains("request_id") && j.at("request_id").is_string()) target_rid = j.at("request_id").as_string();
                if (target_rid.empty()) {
                    response.error(400, "Bad Request", "`rid` or `request_id` string is required", close_conn, req_id);
                    if (close_conn) return;
                    continue;
                }
                bool aborted = scheduler_.abort(target_rid);
                Json out = Json::object();
                out["status"] = aborted ? "aborted" : "not_found";
                out["request_id"] = target_rid;
                out["aborted"] = aborted;
                response.json(200, "OK", out, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            auto build_model_card = [&]() -> Json {
                const std::string rp_name =
                    cfg_.reasoning_parser.empty() ? model_.default_reasoning_parser() : cfg_.reasoning_parser;
                const std::string tp_name =
                    cfg_.tool_call_parser.empty() ? model_.default_tool_call_parser() : cfg_.tool_call_parser;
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
                card["id"] = cfg_.resolved_model_name();
                card["object"] = "model";
                card["created"] = static_cast<int64_t>(std::time(nullptr));
                card["owned_by"] = "laminar";
                card["max_model_len"] = cfg_.max_seq_len;
                card["capabilities"] = std::move(cap);
                card["parsers"] = std::move(parsers);
                return card;
            };
            if (req.method == "GET" && req.path == "/v1/models") {
                Json resp = Json::object();
                resp["object"] = "list";
                resp["data"] = Json::array();
                resp["data"].push_back(build_model_card());
                response.json(200, "OK", resp, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "GET" && req.path.rfind("/v1/models/", 0) == 0) {
                std::string mid = req.path.substr(11);
                if (mid == cfg_.resolved_model_name() || mid == model_.model_type()) {
                    response.json(200, "OK", build_model_card(), close_conn, req_id);
                } else {
                    response.error(404, "Not Found", "Model '" + mid + "' not found", close_conn, req_id,
                               "invalid_request_error", "model_not_found", "model");
                }
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
                Json j = Json::parse(req.body);
                if (!j.is_object()) {
                    response.error(400, "Bad Request", "Request body must be a JSON object", close_conn, req_id);
                    if (close_conn) return;
                    continue;
                }
                std::vector<int32_t> ids;
                if (j.contains("messages")) {
                    const Json& msgs = j.at("messages");
                    if (!msgs.is_array() || msgs.empty()) {
                        response.error(400, "Bad Request", "`messages` must be a non-empty array", close_conn, req_id);
                        if (close_conn) return;
                        continue;
                    }
                    Json tools = Json::array();
                    if (j.contains("tools") && !j.at("tools").is_null()) {
                        if (!j.at("tools").is_array()) {
                            response.error(400, "Bad Request", "`tools` must be an array", close_conn, req_id);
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
                        response.error(400, "Bad Request", "`prompt` must be a string", close_conn, req_id);
                        if (close_conn) return;
                        continue;
                    }
                    ids = model_.encode_text(j.at("prompt").as_string());
                } else {
                    response.error(400, "Bad Request", "Provide either `prompt` or `messages`", close_conn, req_id);
                    if (close_conn) return;
                    continue;
                }
                Json out = Json::object();
                Json arr = Json::array();
                for (int32_t t : ids) arr.push_back(t);
                out["tokens"] = std::move(arr);
                out["count"] = ids.size();
                out["max_model_len"] = cfg_.max_seq_len;
                response.json(200, "OK", out, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && (req.path == "/detokenize" || req.path == "/v1/detokenize")) {
                Json j = Json::parse(req.body);
                if (!j.is_object() || !j.contains("tokens") || !j.at("tokens").is_array()) {
                    response.error(400, "Bad Request", "`tokens` must be an array of integers", close_conn, req_id);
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
                    response.error(400, "Bad Request", "`tokens` elements must be integers", close_conn, req_id);
                    if (close_conn) return;
                    continue;
                }
                bool skip_special = j.contains("skip_special_tokens") && j.at("skip_special_tokens").is_bool()
                                        ? j.at("skip_special_tokens").as_bool(true)
                                        : true;
                Json out = Json::object();
                out["text"] = model_.decode_tokens(ids, skip_special);
                response.json(200, "OK", out, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/v1/chat/completions") {
                handle_chat_completions(req, response, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/v1/completions") {
                handle_completions(req, response, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            if (req.method == "POST" && req.path == "/v1/audio/transcriptions") {
                handle_audio_transcriptions(req, response, close_conn, req_id);
                if (close_conn) return;
                continue;
            }
            response.error(404, "Not Found", "Unknown endpoint: " + req.path, close_conn, req_id);
        } catch (const std::exception& e) {
            response.error(400, "Bad Request", e.what(), close_conn, req_id);
        }
        if (close_conn) return;
    }
}

void HttpServer::handle_health_generate(const HttpRequest& req, Response& response, bool close_conn, const std::string& req_id) {
    (void)req;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> probe_ids = model_.encode_text("hi");
    if (probe_ids.empty()) probe_ids.push_back(1);
    auto chan = std::make_shared<DeltaChannel>();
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
    greq->on_delta = [chan](const EngineOutputDelta& d, bool done) { chan->push(d, done); };
    if (!scheduler_.try_submit(greq)) {
        response.error(503, "Service Unavailable", "Scheduler queue full during /health_generate", close_conn, req_id);
        return;
    }
    EngineOutputDelta d;
    bool done = false;
    int gen_toks = 0;
    FinishReason fin = FinishReason::None;
    const auto deadline = t0 + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        int prc = chan->pop_for(d, done, 250);
        if (prc == 0) {
            if (stop_.load()) {
                scheduler_.abort(greq->request_id);
                break;
            }
            continue;
        }
        if (prc < 0) break;
        gen_toks = std::max(gen_toks, d.completion_tokens);
        if (d.finish_reason != FinishReason::None) fin = d.finish_reason;
        if (done) break;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!done || fin == FinishReason::Aborted) {
        scheduler_.abort(greq->request_id);
        response.error(503, "Service Unavailable", "Health generate probe failed or timed out", close_conn, req_id);
        return;
    }
    Json j = Json::object();
    j["status"] = "ok";
    j["model"] = cfg_.resolved_model_name();
    j["generated_tokens"] = gen_toks;
    j["latency_ms"] = ms;
    response.json(200, "OK", j, close_conn, req_id);
}

void HttpServer::handle_chat_completions(const HttpRequest& req, Response& response, bool& close_conn, const std::string& req_id) {
    Json body = Json::parse(req.body);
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
    Json tools = Json::array();
    if (body.contains("tools") && !body.at("tools").is_null()) {
        if (!body.at("tools").is_array()) {
            response.error(400, "Bad Request", "`tools` must be an array", close_conn, req_id,
                       "invalid_request_error", "invalid_request", "tools");
            return;
        }
        tools = body.at("tools");
    }
    Json tool_choice = (body.contains("tool_choice") && !body.at("tool_choice").is_null())
                           ? body.at("tool_choice")
                           : Json("auto");
    SamplingParams sp = parse_sampling_params(body);
    bool stream = body.contains("stream") && body.at("stream").is_bool() ? body.at("stream").as_bool(false) : false;
    bool include_usage = parse_stream_include_usage(body);
    std::string model_name = resolve_request_model_name(body, cfg_.resolved_model_name());

    const std::string rp_name =
        cfg_.reasoning_parser.empty() ? model_.default_reasoning_parser() : cfg_.reasoning_parser;
    const std::string tp_name =
        cfg_.tool_call_parser.empty() ? model_.default_tool_call_parser() : cfg_.tool_call_parser;
    const bool has_reasoning_parser = (!rp_name.empty() && rp_name != "none");

    GrammarConstraintSpec gspec = parse_grammar_constraint(
        body, tools, tool_choice, tp_name, sp, /*is_chat=*/true, has_reasoning_parser);
    const int n_choices = std::clamp(sp.n, 1, 64);
    std::vector<std::shared_ptr<RequestGrammarMatcher>> matchers(static_cast<size_t>(n_choices));
    if (gspec.active()) {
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
    Json effective_messages = messages;
    std::string assistant_continue_prefix;
    if (continue_final && !effective_messages.empty()) {
        const auto& arr = effective_messages.as_array();
        const Json& last = arr.back();
        if (last.is_object() && last.at("role").as_string() == "assistant" &&
            last.contains("content") && last.at("content").is_string()) {
            assistant_continue_prefix = last.at("content").as_string();
            Json trimmed = Json::array();
            for (size_t i = 0; i + 1 < arr.size(); ++i) trimmed.push_back(arr[i]);
            effective_messages = std::move(trimmed);
        }
    }

    const bool tc_is_none = (tool_choice.is_string() && tool_choice.as_string() == "none");
    Json prompt_tools = tc_is_none ? Json::array() : tools;
    PreparedInputs prep = model_.prepare_chat_inputs(effective_messages, prompt_tools, sp.enable_thinking, add_gen_prompt);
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

    std::vector<std::shared_ptr<GenerationRequest>> greqs;
    greqs.reserve(static_cast<size_t>(n_choices));
    auto mchan = std::make_shared<MultiChoiceChannel>(n_choices);
    const int prompt_len_val = static_cast<int>(prep.prompt_token_ids.size());
    for (int ci = 0; ci < n_choices; ++ci) {
        auto greq = std::make_shared<GenerationRequest>();
        greq->is_streaming = stream;
        greq->request_id = (n_choices == 1) ? req_id : (req_id + "-c" + std::to_string(ci));
        greq->prompt_token_ids = (ci + 1 == n_choices) ? std::move(prep.prompt_token_ids) : prep.prompt_token_ids;
        greq->sampling = sp;
        if (sp.seed.has_value() && ci > 0) {
            greq->sampling.seed = *sp.seed + static_cast<uint64_t>(ci);
        }
        // Share multimodal payload across ALL n>1 choices (never drop images/audio on choices 1..n-1!)
        greq->multimodal = (ci + 1 == n_choices) ? std::move(prep.multimodal) : prep.multimodal;
        greq->tools = tools;
        greq->tool_choice = tool_choice;
        greq->parse_chat = true;
        apply_request_controls(body, req.headers, *greq);
        greq->grammar_matcher = std::move(matchers[static_cast<size_t>(ci)]);
        greq->on_delta = [mchan, ci](const EngineOutputDelta& d, bool done) { mchan->push(ci, d, done); };
        greqs.push_back(std::move(greq));
    }
    auto abort_all = [&]() {
        for (const auto& g : greqs) scheduler_.abort(g->request_id);
    };
    for (size_t i = 0; i < greqs.size(); ++i) {
        if (!scheduler_.try_submit(greqs[i])) {
            for (size_t j = 0; j < i; ++j) scheduler_.abort(greqs[j]->request_id);
            response.error(503, "Service Unavailable",
                       "Server queue overloaded (`max_waiting_requests` reached); retry shortly", close_conn, req_id);
            return;
        }
    }

    std::string cmpl_id = gen_id("chatcmpl");
    int64_t created = static_cast<int64_t>(std::time(nullptr));

    if (stream) {
        close_conn = true;
        if (!response.start_sse(req_id)) {
            abort_all();
            return;
        }
        std::vector<bool> first_chunk(static_cast<size_t>(n_choices), true);
        std::vector<int> comp_toks(static_cast<size_t>(n_choices), 0);
        std::vector<int> reas_toks(static_cast<size_t>(n_choices), 0);
        bool has_emitted = false;
        auto last_emit = std::chrono::steady_clock::time_point{};
        int last_prompt_tokens = prompt_len_val;
        int last_cached_tokens = 0;
        std::vector<MultiChoiceChannel::Event> batch_ev;
        while (!mchan->all_done()) {
            int prc = mchan->pop_batch_for(batch_ev, 250);
            if (prc == 0) {
                if (stop_.load() || is_client_disconnected(response.fd)) {
                    abort_all();
                    return;
                }
                continue;
            }
            if (prc < 0) break;
            if (has_emitted && !mchan->all_done()) {
                const auto next_emit = last_emit + kMinSseEmitInterval;
                if (std::chrono::steady_clock::now() < next_emit) {
                    mchan->coalesce_until(batch_ev, next_emit);
                }
            }

            // Coalesce events per choice_index within this drain
            std::vector<EngineOutputDelta> merged(static_cast<size_t>(n_choices));
            std::vector<uint8_t> touched(static_cast<size_t>(n_choices), 0);
            for (auto& ev_item : batch_ev) {
                int ci = ev_item.choice_index;
                merge_output_delta(merged[static_cast<size_t>(ci)], std::move(ev_item.delta));
                touched[static_cast<size_t>(ci)] = 1;
            }
            for (int ci = 0; ci < n_choices; ++ci) {
                if (!touched[static_cast<size_t>(ci)]) continue;
                const auto& d = merged[static_cast<size_t>(ci)];
                if (d.prompt_tokens > 0) last_prompt_tokens = d.prompt_tokens;
                if (d.completion_tokens > comp_toks[static_cast<size_t>(ci)]) {
                    comp_toks[static_cast<size_t>(ci)] = d.completion_tokens;
                }
                if (d.reasoning_tokens > reas_toks[static_cast<size_t>(ci)]) {
                    reas_toks[static_cast<size_t>(ci)] = d.reasoning_tokens;
                }
                if (d.cached_tokens > last_cached_tokens) last_cached_tokens = d.cached_tokens;
                const bool has_content = !d.reasoning_content.empty() || !d.text.empty() || !d.tool_calls.empty();
                const bool has_fin = (d.finish_reason != FinishReason::None);
                if (has_content || has_fin) {
                    Json delta = Json::object();
                    if (first_chunk[static_cast<size_t>(ci)]) {
                        delta["role"] = "assistant";
                        first_chunk[static_cast<size_t>(ci)] = false;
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
                    if ((sp.logprobs || sp.top_logprobs > 0) && !d.token_logprobs.empty()) {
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
                    if (!send_sse_data(response.fd, ev.dump())) {
                        abort_all();
                        return;
                    }
                    last_emit = std::chrono::steady_clock::now();
                    has_emitted = true;
                }
            }
        }
        if (include_usage) {
            int total_comp = 0;
            int total_reas = 0;
            for (int c : comp_toks) total_comp += c;
            for (int r : reas_toks) total_reas += r;
            Json ev = Json::object();
            ev["id"] = cmpl_id;
            ev["object"] = "chat.completion.chunk";
            ev["created"] = created;
            ev["model"] = model_name;
            ev["system_fingerprint"] = system_fingerprint_;
            ev["choices"] = Json::array();
            ev["usage"] = make_usage_json(last_prompt_tokens, total_comp, last_cached_tokens, total_reas);
            (void)send_sse_data(response.fd, ev.dump());
        }
        finish_sse_response(response.fd);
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
    std::vector<ChoiceAgg> aggs(static_cast<size_t>(n_choices));
    int p_toks = prompt_len_val;
    std::vector<MultiChoiceChannel::Event> batch_ev;
    while (!mchan->all_done()) {
        int prc = mchan->pop_batch_for(batch_ev, 250);
        if (prc == 0) {
            if (stop_.load() || is_client_disconnected(response.fd)) {
                abort_all();
                close_conn = true;
                return;
            }
            continue;
        }
        if (prc < 0) break;
        for (auto& ev_item : batch_ev) {
            auto& a = aggs[static_cast<size_t>(ev_item.choice_index)];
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
    }

    int total_c_toks = 0;
    int total_r_toks = 0;
    int max_cached_toks = 0;
    Json choices = Json::array();
    for (int ci = 0; ci < n_choices; ++ci) {
        auto& a = aggs[static_cast<size_t>(ci)];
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
        if (sp.logprobs || sp.top_logprobs > 0) {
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
}

void HttpServer::handle_completions(const HttpRequest& req, Response& response, bool& close_conn, const std::string& req_id) {
    Json body = Json::parse(req.body);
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
    auto mchan = std::make_shared<MultiChoiceChannel>(total_choices);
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
            greq->request_id = (total_choices == 1) ? req_id : (req_id + "-c" + std::to_string(ci));
            greq->prompt_token_ids = (ni + 1 == n_choices)
                                         ? std::move(prompts[static_cast<size_t>(p)].ids)
                                         : prompts[static_cast<size_t>(p)].ids;
            greq->sampling = sp;
            greq->sampling.max_tokens = eff_max_tok;
            if (sp.seed.has_value() && ni > 0) {
                greq->sampling.seed = *sp.seed + static_cast<uint64_t>(ni);
            }
            greq->parse_chat = false;
            apply_request_controls(body, req.headers, *greq);
            greq->grammar_matcher = std::move(matchers[static_cast<size_t>(ci)]);
            greq->on_delta = [mchan, ci](const EngineOutputDelta& d, bool done) { mchan->push(ci, d, done); };
            greqs.push_back(std::move(greq));
        }
    }
    auto abort_all = [&]() {
        for (const auto& g : greqs) scheduler_.abort(g->request_id);
    };
    for (size_t i = 0; i < greqs.size(); ++i) {
        if (!scheduler_.try_submit(greqs[i])) {
            for (size_t j = 0; j < i; ++j) scheduler_.abort(greqs[j]->request_id);
            response.error(503, "Service Unavailable",
                       "Server queue overloaded (`max_waiting_requests` reached); retry shortly", close_conn, req_id);
            return;
        }
    }

    std::string cmpl_id = gen_id("cmpl");
    int64_t created = static_cast<int64_t>(std::time(nullptr));

    if (stream) {
        close_conn = true;
        if (!response.start_sse(req_id)) {
            abort_all();
            return;
        }
        std::vector<bool> echoed(static_cast<size_t>(total_choices), !sp.echo);
        std::vector<int> text_offsets(static_cast<size_t>(total_choices), 0);
        if (sp.echo) {
            for (int ci = 0; ci < total_choices; ++ci) {
                text_offsets[static_cast<size_t>(ci)] = static_cast<int>(choice_echo[static_cast<size_t>(ci)].size());
            }
        }
        std::vector<int> comp_toks(static_cast<size_t>(total_choices), 0);
        std::vector<int> cached_per_prompt(static_cast<size_t>(num_prompts), 0);
        bool has_emitted = false;
        auto last_emit = std::chrono::steady_clock::time_point{};
        std::vector<MultiChoiceChannel::Event> batch_ev;
        while (!mchan->all_done()) {
            int prc = mchan->pop_batch_for(batch_ev, 250);
            if (prc == 0) {
                if (stop_.load() || is_client_disconnected(response.fd)) {
                    abort_all();
                    return;
                }
                continue;
            }
            if (prc < 0) break;
            if (has_emitted && !mchan->all_done()) {
                const auto next_emit = last_emit + kMinSseEmitInterval;
                if (std::chrono::steady_clock::now() < next_emit) {
                    mchan->coalesce_until(batch_ev, next_emit);
                }
            }
            std::vector<EngineOutputDelta> merged(static_cast<size_t>(total_choices));
            std::vector<uint8_t> touched(static_cast<size_t>(total_choices), 0);
            for (auto& ev_item : batch_ev) {
                int ci = ev_item.choice_index;
                merge_output_delta(merged[static_cast<size_t>(ci)], std::move(ev_item.delta));
                touched[static_cast<size_t>(ci)] = 1;
            }
            for (int ci = 0; ci < total_choices; ++ci) {
                if (!touched[static_cast<size_t>(ci)]) continue;
                const auto& d = merged[static_cast<size_t>(ci)];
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
                    if ((sp.logprobs || sp.top_logprobs > 0) && !d.token_logprobs.empty()) {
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
                    if (!send_sse_data(response.fd, ev.dump())) {
                        abort_all();
                        return;
                    }
                    last_emit = std::chrono::steady_clock::now();
                    has_emitted = true;
                }
            }
        }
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
            (void)send_sse_data(response.fd, ev.dump());
        }
        finish_sse_response(response.fd);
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
    std::vector<MultiChoiceChannel::Event> batch_ev;
    while (!mchan->all_done()) {
        int prc = mchan->pop_batch_for(batch_ev, 250);
        if (prc == 0) {
            if (stop_.load() || is_client_disconnected(response.fd)) {
                abort_all();
                close_conn = true;
                return;
            }
            continue;
        }
        if (prc < 0) break;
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
    }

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
        if (sp.logprobs || sp.top_logprobs > 0) {
            ch["logprobs"] = make_text_completion_logprobs_json(
                a.logprobs, model_, sp.echo ? static_cast<int>(choice_echo[static_cast<size_t>(ci)].size()) : 0);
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
}

void HttpServer::handle_audio_transcriptions(const HttpRequest& req, Response& response, bool& close_conn, const std::string& req_id) {
    auto ctit = req.headers.find("content-type");
    if (ctit == req.headers.end() || lower_str(ctit->second).find("multipart/form-data") == std::string::npos) {
        response.error(400, "Bad Request", "Expected multipart/form-data for /v1/audio/transcriptions", close_conn, req_id);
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
    auto chan = std::make_shared<DeltaChannel>();
    auto greq = std::make_shared<GenerationRequest>();
    greq->request_id = req_id;
    greq->prompt_token_ids = std::move(prep.prompt_token_ids);
    greq->sampling.temperature = temperature;
    greq->sampling.max_tokens = std::max(1, max_cap - static_cast<int>(greq->prompt_token_ids.size()));
    greq->sampling.enable_thinking = false;
    greq->multimodal = std::move(prep.multimodal);
    greq->parse_chat = true;
    greq->on_delta = [chan](const EngineOutputDelta& d, bool done) { chan->push(d, done); };
    if (!scheduler_.try_submit(greq)) {
        response.error(503, "Service Unavailable",
                   "Server queue overloaded (`max_waiting_requests` reached); retry shortly", close_conn, req_id);
        return;
    }

    std::string transcript;
    EngineOutputDelta d;
    bool done = false;
    while (true) {
        int prc = chan->pop_for(d, done, 250);
        if (prc == 0) {
            if (stop_.load() || is_client_disconnected(response.fd)) {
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
}

}  // namespace laminar
