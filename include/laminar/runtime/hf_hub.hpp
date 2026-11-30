// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace laminar {

/// Parsed HuggingFace Hub repository specifier (`org/repo`, `org/repo@rev`, `hf://org/repo[@rev]`,
/// or `https://huggingface.co/org/repo[/tree/rev]`).
struct HfRepoSpec {
    std::string repo_id;   // e.g. "XiaomiMiMo/MiMo-V2-Flash"
    std::string revision;  // e.g. "main" or commit SHA / tag / branch
};

/// Single file entry returned by the HuggingFace Hub `/tree/<rev>?recursive=1` API.
struct HfRepoFile {
    std::string path;      // Repo-relative path (e.g. "model-00001-of-00010.safetensors", "dflash/config.json")
    std::string oid;       // Git blob SHA or LFS SHA-256 (used as blob filename in HF hub cache)
    int64_t size = 0;      // File size in bytes
    bool is_lfs = false;
};

struct HfHubOptions {
    std::string revision;          // Override revision (default "main" if empty and not in repo spec)
    std::string cache_dir;         // Override hub cache root (default: $HF_HUB_CACHE -> $HF_HOME/hub -> ~/.cache/huggingface/hub)
    std::string endpoint;          // Override hub URL (default: $HF_ENDPOINT -> https://huggingface.co)
    std::string token;             // Override auth token (default: $HF_TOKEN -> $HUGGING_FACE_HUB_TOKEN -> $HF_HOME/token)
    bool offline = false;          // If true (or HF_HUB_OFFLINE=1), never touch network; resolve from local cache only
    int max_concurrency = 8;       // Parallel file download workers
};

struct HfResolvedRepo {
    std::string repo_id;
    std::string revision;          // Requested revision
    std::string commit_sha;        // Resolved 40-char commit hash (or local snapshot dir name)
    std::string snapshot_dir;      // Local `<cache>/models--<org>--<repo>/snapshots/<commit_sha>`
    std::vector<HfRepoFile> files; // Filtered model files in the snapshot
    bool from_cache_only = false;  // True if resolved without network (offline or existing complete snapshot)
};

/// Returns true if `path_or_repo` looks like a HuggingFace repo ID (and does NOT exist on local disk).
bool is_hf_repo_spec(const std::string& path_or_repo);

/// Parse a HuggingFace repo specifier into `{repo_id, revision}`.
/// Throws `std::runtime_error` on malformed specs or unsafe path characters.
HfRepoSpec parse_hf_repo_spec(const std::string& spec, const std::string& default_revision = "main");

/// Resolve the local HuggingFace Hub cache directory (matching Python `huggingface_hub` layout).
std::string default_hf_hub_cache_dir(const std::string& override_dir = "");

/// Filter predicate for model-runtime files worth fetching from a HuggingFace repo
/// (configs, tokenizers, safetensors, mask_embedding.pt, jinja templates; skips README/images/legacy .bin when safetensors exist).
bool is_hf_model_runtime_file(const std::string& rel_path, bool repo_has_safetensors);

/// Step 1 (fast): Resolve commit SHA, fetch ONLY `config.json` into the standard HF snapshot cache,
/// and return the resolved repo metadata + local `config.json` path.
/// This allows Laminar to run `ModelRegistry::resolve(hf_cfg)` BEFORE downloading gigabytes of weights!
HfResolvedRepo hf_resolve_config_only(const std::string& repo_spec, const HfHubOptions& opts = {});

/// Step 2 (weights + tokenizer + subdirs): Download all remaining runtime files from `resolved`
/// into `<cache>/models--<org>--<repo>/blobs/<oid>` with relative symlinks inside `resolved.snapshot_dir`
/// (100% compatible with Python `huggingface_hub` cache layout, resumable via `curl -C -`, atomic `.incomplete` rename).
void hf_download_snapshot_files(const HfResolvedRepo& resolved, const HfHubOptions& opts = {});

/// Convenience helper: if `path_or_repo` exists locally, returns it unchanged; otherwise resolves &
/// downloads the HuggingFace snapshot and returns the local snapshot directory path.
std::string resolve_model_path_or_hf(const std::string& path_or_repo, const HfHubOptions& opts = {});

}  // namespace laminar
