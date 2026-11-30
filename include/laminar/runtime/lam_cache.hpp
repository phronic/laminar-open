// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace laminar::rt {

constexpr char LAM_MAGIC[8] = {'L', 'A', 'M', 'C', 'A', 'C', 'H', 'E'};
constexpr uint32_t LAM_FORMAT_VERSION = 1;
constexpr uint64_t LAM_PAGE_ALIGN = 4096;
constexpr uint64_t LAM_TENSOR_ALIGN = 256;

/// Header flags (model-agnostic bit flags)
constexpr uint32_t LAM_FLAG_HAS_DRAFT = 1u << 0;
constexpr uint32_t LAM_FLAG_HAS_DP_EP = 1u << 1;
/// Fixed 128-byte binary header at offset 0 of every per-rank `.lam.r{rank}` file.
struct LamFileHeader {
    char magic[8];            // "LAMCACHE"
    uint32_t format_version;  // LAM_FORMAT_VERSION
    uint32_t header_bytes;    // sizeof(LamFileHeader) == 128
    uint32_t rank;            // TP rank [0..tp_size-1]
    uint32_t tp_size;         // 4
    uint32_t flags;           // LAM_FLAG_*
    uint32_t num_tensors;     // Number of LamTensorEntry records immediately following header
    uint64_t model_hash;      // Fingerprint of model config + safetensors index + package-supplied extra files + schema
    uint64_t arena_bytes;     // Exact size of GPU weight arena slab (256B-aligned)
    uint64_t payload_offset;  // File offset of arena payload (4096B-aligned for O_DIRECT)
    uint64_t payload_bytes;   // File payload size (4096B-rounded up from arena_bytes)
    uint64_t header_crc64;    // FNV-1a 64-bit checksum of header (with crc fields zeroed) + tensor table
    uint64_t payload_hash;    // Fast sampled + boundary FNV-1a 64-bit hash over arena payload
    uint8_t reserved[48];     // Zero-filled for future expansion
};
static_assert(sizeof(LamFileHeader) == 128, "LamFileHeader must be 128 bytes");

/// Fixed 64-byte tensor descriptor inside the `.lam` manifest table.
struct LamTensorEntry {
    uint64_t name_hash;  // FNV-1a 64-bit hash of canonical tensor name
    uint64_t offset;     // Byte offset inside the single GPU weight arena (256B-aligned)
    uint64_t nbytes;     // Exact tensor byte size
    char name[40];       // Null-terminated canonical tensor name (up to 39 chars)
};
static_assert(sizeof(LamTensorEntry) == 64, "LamTensorEntry must be 64 bytes");

inline uint64_t align_up_u64(uint64_t v, uint64_t align) {
    return (v + align - 1) & ~(align - 1);
}

/// Deterministic 64-bit FNV-1a hash.
uint64_t fnv1a64(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ULL);
uint64_t fnv1a64_str(std::string_view s, uint64_t seed = 14695981039346656037ULL);

/// Extra file or string tag to include in a model package's `.lam` cache fingerprint (hashed in order).
struct LamFingerprintItem {
    std::string tag;             // Non-empty -> hash tag string directly
    std::filesystem::path path;  // Used when `tag` is empty -> hash file metadata (or contents)
    bool hash_contents = false;

    static LamFingerprintItem from_tag(std::string t) { return {std::move(t), {}, false}; }
    static LamFingerprintItem from_file(std::filesystem::path p, bool contents = false) {
        return {{}, std::move(p), contents};
    }
};

/// Build a canonical model fingerprint hash covering model config, index.json,
/// model-package-supplied extra items (files/tags hashed in order),
/// architecture, and cache schema version.
uint64_t compute_model_fingerprint(
    const std::string& model_path,
    const std::vector<LamFingerprintItem>& extra_items,
    int tp_size,
    const std::string& arch,
    uint32_t schema_tag);
/// Compute deterministic header + tensor-table checksum.
uint64_t compute_lam_header_checksum(const LamFileHeader& hdr, const std::vector<LamTensorEntry>& entries);

/// Compute fast deterministic payload fingerprint over a host buffer (samples 4KiB strides + full head/tail).
uint64_t compute_lam_payload_sample_hash(const uint8_t* buf, size_t nbytes);

/// Incremental chunked payload sample hasher (matches compute_lam_payload_sample_hash bit-for-bit!).
class LamPayloadHasher {
public:
    explicit LamPayloadHasher(size_t total_bytes);
    void update(uint64_t global_offset, const uint8_t* data, size_t nbytes);
    uint64_t finalize() const;

private:
    size_t total_bytes_ = 0;
    uint64_t h_ = 14695981039346656037ULL;
};

/// Build path `<cache_dir>/<model_tag>_tp<tp>_<hash_hex>.lam.r<rank>`.
std::filesystem::path lam_rank_file_path(
    const std::string& cache_dir,
    std::string_view model_tag,
    uint64_t model_hash,
    int tp_size,
    int rank);
/// Validate header + tensor table from disk (returns true if valid and matches expected metadata).
bool read_and_validate_lam_header(
    const std::filesystem::path& path,
    uint64_t expected_model_hash,
    int expected_tp_size,
    int expected_rank,
    uint32_t expected_flags,
    LamFileHeader& out_hdr,
    std::vector<LamTensorEntry>& out_entries,
    std::string* err_out = nullptr);

/// Write a complete `.lam` file from a host buffer (used for unit tests & host-side assembly).
void write_lam_file_host(
    const std::filesystem::path& path,
    uint64_t model_hash,
    int tp_size,
    int rank,
    uint32_t flags,
    const std::vector<LamTensorEntry>& entries,
    const uint8_t* arena_data,
    size_t arena_bytes);

/// Read a `.lam` payload into a host buffer using O_DIRECT (falling back cleanly to buffered I/O if
/// the filesystem doesn't support O_DIRECT, e.g., tmpfs /dev/shm) and verify payload hash.
struct LamReadStats {
    size_t bytes_read = 0;
    double elapsed_sec = 0.0;
    bool used_o_direct = false;
};

bool read_lam_payload_host(
    const std::filesystem::path& path,
    const LamFileHeader& hdr,
    uint8_t* dst_host,
    bool prefer_o_direct,
    LamReadStats* stats_out = nullptr,
    std::string* err_out = nullptr);

/// Stream a GPU weight arena directly to a `.lam` rank file via double-buffered pinned host staging
/// and write atomically (write to `.tmp` then `rename`).
void write_lam_file_from_gpu(
    const std::filesystem::path& path,
    int gpu_rank,
    uint64_t model_hash,
    int tp_size,
    uint32_t flags,
    const std::vector<LamTensorEntry>& entries,
    const void* d_arena,
    size_t arena_bytes,
    bool prefer_o_direct,
    LamReadStats* stats_out = nullptr);

/// Stream a `.lam` rank file directly into a pre-allocated single-slab GPU weight arena using
/// O_DIRECT (with automatic fallback on tmpfs) + double-buffered pinned host staging (`hipHostMalloc`)
/// + async `hipMemcpyAsync` on a dedicated DMA stream, verifying payload integrity on the fly!
bool stream_lam_file_to_gpu(
    const std::filesystem::path& path,
    int gpu_rank,
    const LamFileHeader& hdr,
    void* d_arena,
    bool prefer_o_direct,
    LamReadStats* stats_out = nullptr,
    std::string* err_out = nullptr);

/// Helper for building a contiguous 256B-aligned GPU weight arena layout.
class LamArenaLayout {
public:
    size_t add(std::string_view name, size_t nbytes);
    size_t total_bytes() const { return align_up_u64(cursor_, LAM_TENSOR_ALIGN); }
    const std::vector<LamTensorEntry>& entries() const { return entries_; }

    /// Resolve a tensor pointer from base arena address by index (O(1)).
    template <typename T>
    T* ptr_at(void* base, size_t entry_idx) const {
        return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + entries_[entry_idx].offset);
    }

    /// Check that an on-disk entry table matches this exact layout (names, offsets, sizes).
    bool matches(const std::vector<LamTensorEntry>& disk_entries, std::string* err_out = nullptr) const;

private:
    size_t cursor_ = 0;
    std::vector<LamTensorEntry> entries_;
};

}  // namespace laminar::rt
