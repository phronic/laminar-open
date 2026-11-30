// SPDX-License-Identifier: Apache-2.0
#include "laminar/runtime/hf_hub.hpp"
#include "laminar/core/json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace laminar {
namespace fs = std::filesystem;

namespace {

bool env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    std::string s(v);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return (s == "1" || s == "true" || s == "yes" || s == "on");
}

std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string resolve_endpoint(const HfHubOptions& opts) {
    std::string ep = opts.endpoint;
    if (ep.empty()) {
        if (const char* env_ep = std::getenv("HF_ENDPOINT"); env_ep && env_ep[0] != '\0') {
            ep = env_ep;
        } else {
            ep = "https://huggingface.co";
        }
    }
    while (!ep.empty() && ep.back() == '/') ep.pop_back();
    return ep;
}

std::string resolve_token(const HfHubOptions& opts) {
    if (!opts.token.empty()) return opts.token;
    if (const char* t = std::getenv("HF_TOKEN"); t && t[0] != '\0') return trim_copy(t);
    if (const char* t = std::getenv("HUGGING_FACE_HUB_TOKEN"); t && t[0] != '\0') return trim_copy(t);
    // Standard ~/.cache/huggingface/token (or $HF_HOME/token)
    std::vector<fs::path> candidates;
    if (const char* hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0') {
        candidates.push_back(fs::path(hf_home) / "token");
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        candidates.push_back(fs::path(home) / ".cache" / "huggingface" / "token");
    }
    for (const auto& p : candidates) {
        std::error_code ec;
        if (fs::exists(p, ec)) {
            std::ifstream ifs(p);
            std::string tok;
            if (std::getline(ifs, tok)) {
                tok = trim_copy(tok);
                if (!tok.empty()) return tok;
            }
        }
    }
    return "";
}

bool resolve_offline(const HfHubOptions& opts) {
    return opts.offline || env_truthy("HF_HUB_OFFLINE") || env_truthy("TRANSFORMERS_OFFLINE");
}

bool is_valid_repo_segment(const std::string& seg) {
    if (seg.empty() || seg == "." || seg == "..") return false;
    for (unsigned char c : seg) {
        if (!(std::isalnum(c) || c == '-' || c == '_' || c == '.')) return false;
    }
    return true;
}

bool is_valid_rel_path(const std::string& rel) {
    if (rel.empty() || rel.front() == '/') return false;
    fs::path p(rel);
    for (const auto& part : p) {
        if (part == "..") return false;
    }
    return true;
}

std::string url_encode_path(const std::string& path) {
    static const char* kHex = "0123456789ABCDEF";
    std::string out;
    out.reserve(path.size() * 2);
    for (unsigned char c : path) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || c == '/') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xF]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

std::string sanitize_repo_dir_name(const std::string& repo_id) {
    std::string out = "models--";
    out.reserve(out.size() + repo_id.size() + 2);
    for (char c : repo_id) {
        if (c == '/') out += "--";
        else out.push_back(c);
    }
    return out;
}

// Run curl via fork+execvp (ZERO shell interpolation — safe against metacharacters and hides HF_TOKEN from /proc/cmdline via -K stdin!)
struct CurlResult {
    int exit_code = -1;
    std::string stdout_data;
    std::string stderr_data;
};

CurlResult exec_curl(const std::vector<std::string>& args, const std::string& token) {
    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        throw std::runtime_error("hf_hub: pipe() failed");
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        throw std::runtime_error("hf_hub: fork() failed");
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);

        std::vector<char*> argv;
        argv.reserve(args.size() + 5);
        argv.push_back(const_cast<char*>("curl"));
        if (!token.empty()) {
            argv.push_back(const_cast<char*>("-K"));
            argv.push_back(const_cast<char*>("-"));
        }
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execvp("curl", argv.data());
        _exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    if (!token.empty()) {
        std::string cfg = "header = \"Authorization: Bearer " + token + "\"\n";
        const char* p = cfg.data();
        size_t rem = cfg.size();
        while (rem > 0) {
            ssize_t w = ::write(in_pipe[1], p, rem);
            if (w <= 0) break;
            p += w;
            rem -= static_cast<size_t>(w);
        }
    }
    ::close(in_pipe[1]);

    CurlResult res;
    auto drain_fd = [](int fd, std::string& dst) {
        char buf[16384];
        for (;;) {
            ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n <= 0) break;
            dst.append(buf, static_cast<size_t>(n));
        }
    };
    std::thread err_thr([&]() { drain_fd(err_pipe[0], res.stderr_data); });
    drain_fd(out_pipe[0], res.stdout_data);
    err_thr.join();

    ::close(out_pipe[0]);
    ::close(err_pipe[0]);

    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    else res.exit_code = 128 + WTERMSIG(status);
    return res;
}

std::string http_get_text(const std::string& url, const std::string& token, int timeout_s = 30) {
    std::vector<std::string> args = {
        "-fsSL",
        "--retry", "3",
        "--retry-delay", "1",
        "--connect-timeout", "15",
        "--max-time", std::to_string(timeout_s),
        "-H", "User-Agent: laminar/1.0",
        url,
    };
    CurlResult r = exec_curl(args, token);
    if (r.exit_code != 0) {
        throw std::runtime_error("HuggingFace Hub GET failed (" + url + ", curl exit=" +
                                 std::to_string(r.exit_code) + "): " + trim_copy(r.stderr_data));
    }
    return r.stdout_data;
}

void http_download_file(const std::string& url,
                        const fs::path& dst_file,
                        const std::string& token,
                        int64_t expected_size) {
    std::error_code ec;
    fs::create_directories(dst_file.parent_path(), ec);
    fs::path tmp_file = dst_file;
    tmp_file += ".incomplete";

    // If an earlier run finished the file already, skip.
    if (fs::exists(dst_file, ec)) {
        if (expected_size <= 0 || static_cast<int64_t>(fs::file_size(dst_file, ec)) == expected_size) {
            return;
        }
    }

    std::vector<std::string> args = {
        "-fsSL",
        "--retry", "4",
        "--retry-delay", "2",
        "--connect-timeout", "20",
        "-C", "-",  // Resume partial .incomplete downloads cleanly!
        "-H", "User-Agent: laminar/1.0",
        "-o", tmp_file.string(),
        url,
    };
    CurlResult r = exec_curl(args, token);
    if (r.exit_code != 0) {
        // Exit code 33 = range error (e.g. server ignored resume or file already complete); retry fresh once
        if (r.exit_code == 33) {
            fs::remove(tmp_file, ec);
            args.erase(std::find(args.begin(), args.end(), "-C"),
                       std::find(args.begin(), args.end(), "-C") + 2);
            r = exec_curl(args, token);
        }
    }
    if (r.exit_code != 0) {
        throw std::runtime_error("HuggingFace Hub download failed (" + url + ", curl exit=" +
                                 std::to_string(r.exit_code) + "): " + trim_copy(r.stderr_data));
    }
    if (expected_size > 0) {
        auto got = static_cast<int64_t>(fs::file_size(tmp_file, ec));
        if (ec || got != expected_size) {
            fs::remove(tmp_file, ec);
            throw std::runtime_error("HuggingFace Hub size mismatch for " + url +
                                     " (expected " + std::to_string(expected_size) +
                                     ", got " + std::to_string(got) + ")");
        }
    }
    fs::rename(tmp_file, dst_file, ec);
    if (ec) {
        throw std::runtime_error("Failed to rename downloaded blob " + tmp_file.string() +
                                 " -> " + dst_file.string() + ": " + ec.message());
    }
}

void ensure_snapshot_link(const fs::path& snapshot_file, const fs::path& blob_file) {
    std::error_code ec;
    fs::create_directories(snapshot_file.parent_path(), ec);
    if (fs::exists(snapshot_file, ec) || fs::is_symlink(snapshot_file, ec)) {
        if (fs::exists(snapshot_file, ec)) return;
        fs::remove(snapshot_file, ec);
    }
    // Create relative symlink matching Python huggingface_hub (`../../blobs/<oid>`)
    fs::path rel_target = fs::relative(blob_file, snapshot_file.parent_path(), ec);
    if (!ec && !rel_target.empty()) {
        fs::create_symlink(rel_target, snapshot_file, ec);
        if (!ec) return;
    }
    // Fallback to absolute symlink or hard link
    fs::create_symlink(blob_file, snapshot_file, ec);
    if (ec) {
        fs::create_hard_link(blob_file, snapshot_file, ec);
        if (ec) {
            throw std::runtime_error("Failed to link HF snapshot file " + snapshot_file.string() +
                                     " -> " + blob_file.string() + ": " + ec.message());
        }
    }
}

void write_ref_file(const fs::path& repo_cache_root, const std::string& revision, const std::string& sha) {
    if (revision.empty() || sha.empty() || revision == sha) return;
    std::error_code ec;
    fs::path ref_path = repo_cache_root / "refs" / revision;
    fs::create_directories(ref_path.parent_path(), ec);
    std::ofstream ofs(ref_path, std::ios::binary | std::ios::trunc);
    if (ofs) ofs << sha;
}

std::string read_cached_ref(const fs::path& repo_cache_root, const std::string& revision) {
    std::error_code ec;
    // Direct commit SHA snapshot?
    if (fs::is_directory(repo_cache_root / "snapshots" / revision, ec)) {
        return revision;
    }
    fs::path ref_path = repo_cache_root / "refs" / revision;
    if (fs::exists(ref_path, ec)) {
        std::ifstream ifs(ref_path);
        std::string sha;
        if (std::getline(ifs, sha)) {
            sha = trim_copy(sha);
            if (!sha.empty() && fs::is_directory(repo_cache_root / "snapshots" / sha, ec)) {
                return sha;
            }
        }
    }
    return "";
}

std::string fmt_bytes(int64_t bytes) {
    char buf[64];
    double v = static_cast<double>(bytes);
    if (v >= 1024.0 * 1024.0 * 1024.0) std::snprintf(buf, sizeof(buf), "%.2f GiB", v / (1024.0 * 1024.0 * 1024.0));
    else if (v >= 1024.0 * 1024.0) std::snprintf(buf, sizeof(buf), "%.1f MiB", v / (1024.0 * 1024.0));
    else if (v >= 1024.0) std::snprintf(buf, sizeof(buf), "%.1f KiB", v / 1024.0);
    else std::snprintf(buf, sizeof(buf), "%lld B", static_cast<long long>(bytes));
    return buf;
}

bool ends_with(const std::string& s, const char* suffix) {
    size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

}  // namespace

std::string default_hf_hub_cache_dir(const std::string& override_dir) {
    if (!override_dir.empty()) return override_dir;
    if (const char* v = std::getenv("HF_HUB_CACHE"); v && v[0] != '\0') return v;
    if (const char* v = std::getenv("HUGGINGFACE_HUB_CACHE"); v && v[0] != '\0') return v;
    if (const char* hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0') {
        return (fs::path(hf_home) / "hub").string();
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return (fs::path(home) / ".cache" / "huggingface" / "hub").string();
    }
    return "/tmp/huggingface/hub";
}

bool is_hf_repo_spec(const std::string& path_or_repo) {
    if (path_or_repo.empty()) return false;
    // Explicit hf:// or huggingface.co URL is ALWAYS a Hub spec
    if (path_or_repo.rfind("hf://", 0) == 0 ||
        path_or_repo.rfind("https://huggingface.co/", 0) == 0 ||
        path_or_repo.rfind("http://huggingface.co/", 0) == 0) {
        return true;
    }
    // If it exists on local filesystem, treat as local path!
    std::error_code ec;
    if (fs::exists(path_or_repo, ec)) return false;
    // Explicit filesystem path prefixes are local paths (even if missing — give local not-found error)
    if (path_or_repo[0] == '/' || path_or_repo[0] == '.' || path_or_repo[0] == '~') return false;

    // Strip optional `@revision`
    std::string base = path_or_repo;
    size_t at = base.find('@');
    if (at != std::string::npos) {
        std::string rev = base.substr(at + 1);
        if (rev.empty()) return false;
        base = base.substr(0, at);
    }
    // Must be exact `org/repo` (single slash, valid HF org & repo tokens)
    size_t slash = base.find('/');
    if (slash == std::string::npos || base.find('/', slash + 1) != std::string::npos) return false;
    std::string org = base.substr(0, slash);
    std::string repo = base.substr(slash + 1);
    return is_valid_repo_segment(org) && is_valid_repo_segment(repo);
}

HfRepoSpec parse_hf_repo_spec(const std::string& raw, const std::string& default_revision) {
    std::string s = trim_copy(raw);
    std::string rev = default_revision.empty() ? "main" : default_revision;

    if (s.rfind("hf://", 0) == 0) {
        s = s.substr(5);
    } else if (s.rfind("https://huggingface.co/", 0) == 0) {
        s = s.substr(std::strlen("https://huggingface.co/"));
    } else if (s.rfind("http://huggingface.co/", 0) == 0) {
        s = s.substr(std::strlen("http://huggingface.co/"));
    }
    while (!s.empty() && s.back() == '/') s.pop_back();

    // Handle `org/repo/tree/<rev>` URL form
    size_t tree_pos = s.find("/tree/");
    if (tree_pos != std::string::npos) {
        rev = s.substr(tree_pos + 6);
        s = s.substr(0, tree_pos);
    }
    // Handle `org/repo@<rev>` form
    size_t at_pos = s.find('@');
    if (at_pos != std::string::npos) {
        rev = s.substr(at_pos + 1);
        s = s.substr(0, at_pos);
    }

    size_t slash = s.find('/');
    if (slash == std::string::npos || s.find('/', slash + 1) != std::string::npos) {
        throw std::runtime_error("Invalid HuggingFace repo spec '" + raw + "' (expected 'org/repo' or 'org/repo@rev')");
    }
    std::string org = s.substr(0, slash);
    std::string repo = s.substr(slash + 1);
    if (!is_valid_repo_segment(org) || !is_valid_repo_segment(repo)) {
        throw std::runtime_error("Invalid characters in HuggingFace repo spec '" + raw + "'");
    }
    if (rev.empty() || rev.find("..") != std::string::npos) {
        throw std::runtime_error("Invalid HuggingFace revision '" + rev + "' in '" + raw + "'");
    }
    return {org + "/" + repo, rev};
}

bool is_hf_model_runtime_file(const std::string& rel_path, bool repo_has_safetensors) {
    if (!is_valid_rel_path(rel_path)) return false;
    // Skip hidden dotdirs/files (.gitattributes, .cache/, etc.) and documentation/media assets
    if (rel_path[0] == '.' || rel_path.find("/.") != std::string::npos) return false;
    if (rel_path.rfind("assets/", 0) == 0 || rel_path.rfind("images/", 0) == 0) return false;

    // Weights: always prefer safetensors; skip legacy pytorch_model.bin / flax / tf / onnx if safetensors exist
    if (ends_with(rel_path, ".safetensors")) return true;
    if (ends_with(rel_path, ".safetensors.index.json")) return true;

    // Required small JSON / tokenizer / template / draft auxiliary artifacts
    if (ends_with(rel_path, ".json")) return true;
    if (ends_with(rel_path, ".jinja")) return true;
    if (ends_with(rel_path, ".model")) return true;      // SentencePiece tokenizer.model
    if (ends_with(rel_path, ".tiktoken")) return true;   // Tiktoken vocab
    if (rel_path == "merges.txt" || ends_with(rel_path, "/merges.txt")) return true;
    if (rel_path == "vocab.txt" || ends_with(rel_path, "/vocab.txt")) return true;
    if (rel_path == "mask_embedding.pt" || ends_with(rel_path, "/mask_embedding.pt")) return true;

    // If a repo has NO safetensors at all, allow .pt/.bin weights as fallback
    if (!repo_has_safetensors && (ends_with(rel_path, ".bin") || ends_with(rel_path, ".pt"))) return true;

    return false;
}

HfResolvedRepo hf_resolve_config_only(const std::string& repo_spec, const HfHubOptions& opts) {
    const HfRepoSpec spec = parse_hf_repo_spec(repo_spec, opts.revision.empty() ? "main" : opts.revision);
    const std::string cache_root = default_hf_hub_cache_dir(opts.cache_dir);
    const fs::path repo_cache = fs::path(cache_root) / sanitize_repo_dir_name(spec.repo_id);
    const bool offline = resolve_offline(opts);

    // Offline path: look up existing cached snapshot via refs/<rev> or snapshots/<rev>
    if (offline) {
        std::string sha = read_cached_ref(repo_cache, spec.revision);
        if (sha.empty()) {
            throw std::runtime_error("HF_HUB_OFFLINE is set, and no local cached snapshot exists for '" +
                                     spec.repo_id + "' (revision='" + spec.revision + "') under " +
                                     repo_cache.string());
        }
        fs::path snap_dir = repo_cache / "snapshots" / sha;
        if (!fs::exists(snap_dir / "config.json")) {
            throw std::runtime_error("Cached offline HF snapshot missing config.json: " + snap_dir.string());
        }
        HfResolvedRepo out;
        out.repo_id = spec.repo_id;
        out.revision = spec.revision;
        out.commit_sha = sha;
        out.snapshot_dir = snap_dir.string();
        out.from_cache_only = true;
        return out;
    }

    const std::string endpoint = resolve_endpoint(opts);
    const std::string token = resolve_token(opts);

    // 1. Resolve revision -> immutable commit SHA via `/api/models/<repo>/revision/<rev>`
    const std::string rev_url = endpoint + "/api/models/" + spec.repo_id + "/revision/" + url_encode_path(spec.revision);
    std::string meta_txt;
    try {
        meta_txt = http_get_text(rev_url, token, 30);
    } catch (const std::exception& e) {
        // Fallback to local cache if network is unreachable and a cached snapshot already exists!
        std::string cached_sha = read_cached_ref(repo_cache, spec.revision);
        if (!cached_sha.empty() && fs::exists(repo_cache / "snapshots" / cached_sha / "config.json")) {
            std::fprintf(stderr, "[laminar] HF Hub unreachable (%s); falling back to cached snapshot %s\n",
                         e.what(), (repo_cache / "snapshots" / cached_sha).c_str());
            HfResolvedRepo out;
            out.repo_id = spec.repo_id;
            out.revision = spec.revision;
            out.commit_sha = cached_sha;
            out.snapshot_dir = (repo_cache / "snapshots" / cached_sha).string();
            out.from_cache_only = true;
            return out;
        }
        throw;
    }

    Json meta = Json::parse(meta_txt);
    std::string sha = meta.contains("sha") ? meta.at("sha").as_string() : spec.revision;
    if (sha.empty()) sha = spec.revision;

    // 2. Fetch recursive file tree with blob OIDs + sizes via `/api/models/<repo>/tree/<sha>?recursive=1`
    const std::string tree_url = endpoint + "/api/models/" + spec.repo_id + "/tree/" +
                                 url_encode_path(sha) + "?recursive=1";
    Json tree = Json::parse(http_get_text(tree_url, token, 60));

    std::vector<HfRepoFile> all_files;
    bool has_safetensors = false;
    if (tree.is_array()) {
        for (const auto& entry : tree.as_array()) {
            if (!entry.is_object()) continue;
            if (entry.contains("type") && entry.at("type").as_string() != "file") continue;
            std::string path = entry.contains("path") ? entry.at("path").as_string() : "";
            if (path.empty() || !is_valid_rel_path(path)) continue;
            if (ends_with(path, ".safetensors")) has_safetensors = true;
            HfRepoFile f;
            f.path = path;
            f.size = entry.contains("size") ? entry.at("size").as_int(0) : 0;
            if (entry.contains("lfs") && entry.at("lfs").is_object()) {
                f.is_lfs = true;
                const auto& lfs = entry.at("lfs");
                f.oid = lfs.contains("oid") ? lfs.at("oid").as_string() : "";
                if (lfs.contains("size")) f.size = lfs.at("size").as_int(f.size);
            }
            if (f.oid.empty() && entry.contains("oid")) {
                f.oid = entry.at("oid").as_string();
            }
            if (f.oid.empty()) {
                // Synthetic stable key if server omitted oid
                f.oid = sha + "_" + std::to_string(std::hash<std::string>{}(f.path));
            }
            all_files.push_back(std::move(f));
        }
    }

    HfResolvedRepo out;
    out.repo_id = spec.repo_id;
    out.revision = spec.revision;
    out.commit_sha = sha;
    out.snapshot_dir = (repo_cache / "snapshots" / sha).string();

    const HfRepoFile* config_entry = nullptr;
    for (auto& f : all_files) {
        if (is_hf_model_runtime_file(f.path, has_safetensors)) {
            out.files.push_back(f);
        }
    }
    for (const auto& f : out.files) {
        if (f.path == "config.json") {
            config_entry = &f;
            break;
        }
    }

    std::error_code ec;
    fs::create_directories(repo_cache / "blobs", ec);
    fs::create_directories(fs::path(out.snapshot_dir), ec);
    write_ref_file(repo_cache, spec.revision, sha);

    // 3. Download ONLY config.json now so ModelRegistry can verify HF architecture BEFORE downloading weights!
    if (config_entry) {
        fs::path blob_path = repo_cache / "blobs" / config_entry->oid;
        fs::path snap_path = fs::path(out.snapshot_dir) / "config.json";
        if (!fs::exists(blob_path, ec) ||
            (config_entry->size > 0 && static_cast<int64_t>(fs::file_size(blob_path, ec)) != config_entry->size)) {
            std::string url = endpoint + "/" + spec.repo_id + "/resolve/" +
                              url_encode_path(sha) + "/" + url_encode_path(config_entry->path);
            http_download_file(url, blob_path, token, config_entry->size);
        }
        ensure_snapshot_link(snap_path, blob_path);
    } else {
        throw std::runtime_error("HuggingFace repository '" + spec.repo_id + "' (rev=" + sha +
                                 ") does not contain config.json");
    }

    return out;
}

void hf_download_snapshot_files(const HfResolvedRepo& resolved, const HfHubOptions& opts) {
    if (resolved.from_cache_only || resolved.files.empty()) return;

    const fs::path snap_dir(resolved.snapshot_dir);
    const fs::path repo_cache = snap_dir.parent_path().parent_path();
    const fs::path blobs_dir = repo_cache / "blobs";
    const std::string endpoint = resolve_endpoint(opts);
    const std::string token = resolve_token(opts);

    std::error_code ec;
    fs::create_directories(blobs_dir, ec);
    fs::create_directories(snap_dir, ec);

    // Identify which files still need downloading vs already present in HF blob cache
    std::vector<const HfRepoFile*> to_download;
    int64_t pending_bytes = 0;
    size_t cached_count = 0;
    for (const auto& f : resolved.files) {
        fs::path blob_path = blobs_dir / f.oid;
        fs::path snap_path = snap_dir / f.path;
        bool blob_ok = fs::exists(blob_path, ec) &&
                       (f.size <= 0 || static_cast<int64_t>(fs::file_size(blob_path, ec)) == f.size);
        if (blob_ok) {
            ensure_snapshot_link(snap_path, blob_path);
            ++cached_count;
        } else {
            to_download.push_back(&f);
            pending_bytes += f.size;
        }
    }

    if (to_download.empty()) {
        std::fprintf(stderr, "[laminar] HF Hub cache HIT for %s@%.12s (%zu files ready in %s)\n",
                     resolved.repo_id.c_str(), resolved.commit_sha.c_str(),
                     cached_count, resolved.snapshot_dir.c_str());
        return;
    }

    // Download larger files first for optimal tail-latency load balancing across workers
    std::sort(to_download.begin(), to_download.end(),
              [](const HfRepoFile* a, const HfRepoFile* b) { return a->size > b->size; });

    const int n_workers = std::max(1, std::min<int>(opts.max_concurrency > 0 ? opts.max_concurrency : 8,
                                                    static_cast<int>(to_download.size())));
    std::fprintf(stderr, "[laminar] HF Hub downloading %s@%.12s: %zu/%zu files (%s, %d workers) -> %s\n",
                 resolved.repo_id.c_str(), resolved.commit_sha.c_str(),
                 to_download.size(), resolved.files.size(),
                 fmt_bytes(pending_bytes).c_str(), n_workers, resolved.snapshot_dir.c_str());

    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> done_files{0};
    std::atomic<int64_t> done_bytes{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;

    auto worker = [&]() {
        while (!failed.load(std::memory_order_relaxed)) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= to_download.size()) break;
            const HfRepoFile* f = to_download[idx];
            try {
                fs::path blob_path = blobs_dir / f->oid;
                fs::path snap_path = snap_dir / f->path;
                std::string url = endpoint + "/" + resolved.repo_id + "/resolve/" +
                                  url_encode_path(resolved.commit_sha) + "/" + url_encode_path(f->path);
                http_download_file(url, blob_path, token, f->size);
                ensure_snapshot_link(snap_path, blob_path);
                size_t d_f = done_files.fetch_add(1, std::memory_order_relaxed) + 1;
                int64_t d_b = done_bytes.fetch_add(f->size, std::memory_order_relaxed) + f->size;
                if (f->size >= 64 * 1024 * 1024 || d_f == to_download.size()) {
                    std::fprintf(stderr, "[laminar] HF Hub [%zu/%zu] %s (%s / %s)\n",
                                 d_f, to_download.size(), f->path.c_str(),
                                 fmt_bytes(d_b).c_str(), fmt_bytes(pending_bytes).c_str());
                }
            } catch (const std::exception& e) {
                failed.store(true, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.empty()) first_err = e.what();
                break;
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_workers);
    for (int w = 0; w < n_workers; ++w) pool.emplace_back(worker);
    for (auto& t : pool) t.join();

    if (failed.load()) {
        throw std::runtime_error(first_err.empty() ? "HF Hub snapshot download failed" : first_err);
    }
}

std::string resolve_model_path_or_hf(const std::string& path_or_repo, const HfHubOptions& opts) {
    if (!is_hf_repo_spec(path_or_repo)) return path_or_repo;
    HfResolvedRepo res = hf_resolve_config_only(path_or_repo, opts);
    hf_download_snapshot_files(res, opts);
    return res.snapshot_dir;
}

}  // namespace laminar
