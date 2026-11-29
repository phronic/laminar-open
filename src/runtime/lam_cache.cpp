// SPDX-License-Identifier: Apache-2.0
#include "laminar/runtime/lam_cache.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <thread>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace laminar::rt {

namespace {

constexpr size_t kChunkBytes = 32ULL * 1024 * 1024;  // 32 MiB double-buffered DMA staging chunks (4 KiB multiple)
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr uint64_t kSampleStride = 1ULL << 20;  // Sample 64 bytes every 1 MiB + first/last 4 KiB

void hash_file_metadata_and_contents(const std::filesystem::path& p, uint64_t& h, bool hash_full_contents) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(p, ec)) {
        h = fnv1a64_str("<missing>", h);
        return;
    }
    auto fsz = fs::file_size(p, ec);
    auto mtime = fs::last_write_time(p, ec).time_since_epoch().count();
    h = fnv1a64_str(p.filename().string(), h);
    h = fnv1a64(&fsz, sizeof(fsz), h);
    h = fnv1a64(&mtime, sizeof(mtime), h);
    if (hash_full_contents && fsz > 0 && fsz <= 32ULL * 1024 * 1024) {
        std::ifstream ifs(p, std::ios::binary);
        if (ifs) {
            std::vector<char> buf(static_cast<size_t>(fsz));
            ifs.read(buf.data(), static_cast<std::streamsize>(fsz));
            if (ifs.gcount() > 0) {
                h = fnv1a64(buf.data(), static_cast<size_t>(ifs.gcount()), h);
            }
        }
    }
}

bool pwrite_all(int fd, const uint8_t* buf, size_t nbytes, uint64_t offset) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = ::pwrite(fd, buf + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

bool pread_all(int fd, uint8_t* buf, size_t nbytes, uint64_t offset) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, buf + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

int open_with_optional_direct(const std::filesystem::path& path, int base_flags, mode_t mode,
                              bool prefer_o_direct, bool& used_direct) {
    used_direct = false;
#ifdef O_DIRECT
    if (prefer_o_direct) {
        int fd = ::open(path.c_str(), base_flags | O_DIRECT, mode);
        if (fd >= 0) {
            used_direct = true;
            return fd;
        }
        // tmpfs (/dev/shm) and some virtual filesystems return EINVAL for O_DIRECT -> graceful fallback
        if (errno != EINVAL && errno != EOPNOTSUPP) {
            return -1;
        }
    }
#endif
    int fd = ::open(path.c_str(), base_flags, mode);
    if (fd >= 0 && (base_flags & O_ACCMODE) == O_RDONLY) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    return fd;
}

struct AlignedHostBuf {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    bool pinned = false;

    void alloc(size_t n, bool use_hip_pinned) {
        free();
        bytes = align_up_u64(std::max<size_t>(n, LAM_PAGE_ALIGN), LAM_PAGE_ALIGN);
        if (use_hip_pinned) {
            void* p = nullptr;
            if (hipHostMalloc(&p, bytes, hipHostMallocDefault) == hipSuccess && p &&
                (reinterpret_cast<uintptr_t>(p) & (LAM_PAGE_ALIGN - 1)) == 0) {
                ptr = static_cast<uint8_t*>(p);
                pinned = true;
                return;
            }
            if (p) (void)hipHostFree(p);
        }
        void* p = nullptr;
        if (::posix_memalign(&p, LAM_PAGE_ALIGN, bytes) != 0 || !p) {
            throw std::runtime_error("posix_memalign failed for LAM staging buffer");
        }
        ptr = static_cast<uint8_t*>(p);
        pinned = false;
    }

    void free() {
        if (!ptr) return;
        if (pinned) (void)hipHostFree(ptr);
        else std::free(ptr);
        ptr = nullptr;
        bytes = 0;
        pinned = false;
    }

    ~AlignedHostBuf() { free(); }
};

}  // namespace

uint64_t fnv1a64(const void* data, size_t nbytes, uint64_t seed) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

uint64_t fnv1a64_str(std::string_view s, uint64_t seed) {
    return fnv1a64(s.data(), s.size(), seed);
}

uint64_t compute_model_fingerprint(
    const std::string& model_path,
    const std::string& dflash_path,
    int tp_size,
    const std::string& arch,
    uint32_t schema_tag) {
    namespace fs = std::filesystem;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a64(&LAM_FORMAT_VERSION, sizeof(LAM_FORMAT_VERSION), h);
    h = fnv1a64(&schema_tag, sizeof(schema_tag), h);
    h = fnv1a64(&tp_size, sizeof(tp_size), h);
    h = fnv1a64_str(arch, h);

    fs::path root(model_path);
    hash_file_metadata_and_contents(root / "config.json", h, true);
    hash_file_metadata_and_contents(root / "model.safetensors.index.json", h, true);
    hash_file_metadata_and_contents(root / "model_pp0_ep0_shard0.safetensors", h, false);

    if (!dflash_path.empty()) {
        fs::path df(dflash_path);
        h = fnv1a64_str("dflash:on", h);
        hash_file_metadata_and_contents(df / "dflash_draft_model.safetensors", h, false);
        hash_file_metadata_and_contents(df / "mask_embedding.pt", h, true);
    } else {
        h = fnv1a64_str("dflash:off", h);
    }
    return h;
}

uint64_t compute_lam_header_checksum(const LamFileHeader& hdr, const std::vector<LamTensorEntry>& entries) {
    LamFileHeader copy = hdr;
    copy.header_crc64 = 0;
    uint64_t h = fnv1a64(&copy, sizeof(copy));
    if (!entries.empty()) {
        h = fnv1a64(entries.data(), entries.size() * sizeof(LamTensorEntry), h);
    }
    return h;
}

LamPayloadHasher::LamPayloadHasher(size_t total_bytes) : total_bytes_(total_bytes) {
    h_ = fnv1a64(&total_bytes_, sizeof(total_bytes_), h_);
}

void LamPayloadHasher::update(uint64_t global_offset, const uint8_t* data, size_t nbytes) {
    if (nbytes == 0 || total_bytes_ == 0) return;
    const uint64_t chunk_end = std::min<uint64_t>(global_offset + nbytes, total_bytes_);
    if (global_offset >= chunk_end) return;

    auto hash_range = [&](uint64_t a, uint64_t b) {
        uint64_t lo = std::max(a, global_offset);
        uint64_t hi = std::min(b, chunk_end);
        if (lo < hi) {
            h_ = fnv1a64(data + (lo - global_offset), static_cast<size_t>(hi - lo), h_);
        }
    };

    // Always hash first 4 KiB
    const uint64_t head_end = std::min<uint64_t>(4096, total_bytes_);
    hash_range(0, head_end);

    // Sample 64 bytes at every 1 MiB boundary in the middle
    uint64_t first_sample = std::max<uint64_t>(kSampleStride, (global_offset / kSampleStride) * kSampleStride);
    if (first_sample + 64 <= global_offset) first_sample += kSampleStride;
    for (uint64_t pos = first_sample; pos < chunk_end; pos += kSampleStride) {
        if (pos >= head_end) {
            uint64_t sample_end = std::min<uint64_t>(pos + 64, total_bytes_);
            hash_range(pos, sample_end);
        }
    }

    // Always hash last 4 KiB (non-overlapping with head)
    if (total_bytes_ > head_end) {
        uint64_t tail_start = (total_bytes_ > 4096) ? std::max<uint64_t>(head_end, total_bytes_ - 4096) : head_end;
        hash_range(tail_start, total_bytes_);
    }
}

uint64_t LamPayloadHasher::finalize() const {
    return h_;
}

uint64_t compute_lam_payload_sample_hash(const uint8_t* buf, size_t nbytes) {
    LamPayloadHasher hasher(nbytes);
    hasher.update(0, buf, nbytes);
    return hasher.finalize();
}

std::filesystem::path lam_rank_file_path(
    const std::string& cache_dir,
    uint64_t model_hash,
    int tp_size,
    int rank) {
    char fname[128];
    std::snprintf(fname, sizeof(fname), "mimo_tp%d_%016llx.lam.r%d",
                  tp_size, static_cast<unsigned long long>(model_hash), rank);
    return std::filesystem::path(cache_dir) / fname;
}

bool read_and_validate_lam_header(
    const std::filesystem::path& path,
    uint64_t expected_model_hash,
    int expected_tp_size,
    int expected_rank,
    uint32_t expected_flags,
    LamFileHeader& out_hdr,
    std::vector<LamTensorEntry>& out_entries,
    std::string* err_out) {
    auto fail = [&](const std::string& msg) {
        if (err_out) *err_out = msg;
        return false;
    };

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return fail("file not found: " + path.string());

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return fail("fstat failed: " + path.string());
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (file_size < sizeof(LamFileHeader)) {
        ::close(fd);
        return fail("file too small for LamFileHeader");
    }

    LamFileHeader hdr{};
    if (!pread_all(fd, reinterpret_cast<uint8_t*>(&hdr), sizeof(hdr), 0)) {
        ::close(fd);
        return fail("failed to read LamFileHeader");
    }

    if (std::memcmp(hdr.magic, LAM_MAGIC, sizeof(LAM_MAGIC)) != 0) {
        ::close(fd);
        return fail("magic mismatch");
    }
    if (hdr.format_version != LAM_FORMAT_VERSION) {
        ::close(fd);
        return fail("format_version mismatch: got " + std::to_string(hdr.format_version) +
                    ", expected " + std::to_string(LAM_FORMAT_VERSION));
    }
    if (hdr.header_bytes != sizeof(LamFileHeader)) {
        ::close(fd);
        return fail("header_bytes mismatch");
    }
    if (hdr.tp_size != static_cast<uint32_t>(expected_tp_size)) {
        ::close(fd);
        return fail("tp_size mismatch");
    }
    if (hdr.rank != static_cast<uint32_t>(expected_rank)) {
        ::close(fd);
        return fail("rank mismatch");
    }
    if (hdr.flags != expected_flags) {
        ::close(fd);
        return fail("flags mismatch");
    }
    if (hdr.model_hash != expected_model_hash) {
        ::close(fd);
        return fail("model_hash mismatch");
    }
    if (hdr.num_tensors > 1000000u) {
        ::close(fd);
        return fail("unreasonable num_tensors");
    }
    const uint64_t table_bytes = static_cast<uint64_t>(hdr.num_tensors) * sizeof(LamTensorEntry);
    const uint64_t min_payload_off = align_up_u64(sizeof(LamFileHeader) + table_bytes, LAM_PAGE_ALIGN);
    if (hdr.payload_offset < min_payload_off || (hdr.payload_offset % LAM_PAGE_ALIGN) != 0) {
        ::close(fd);
        return fail("invalid payload_offset alignment");
    }
    if (hdr.payload_bytes < hdr.arena_bytes || (hdr.payload_bytes % LAM_PAGE_ALIGN) != 0) {
        ::close(fd);
        return fail("invalid payload_bytes");
    }
    if (file_size < hdr.payload_offset + hdr.payload_bytes) {
        ::close(fd);
        return fail("truncated payload: file_size=" + std::to_string(file_size) +
                    " expected>=" + std::to_string(hdr.payload_offset + hdr.payload_bytes));
    }

    std::vector<LamTensorEntry> entries(hdr.num_tensors);
    if (table_bytes > 0) {
        if (!pread_all(fd, reinterpret_cast<uint8_t*>(entries.data()), table_bytes, sizeof(LamFileHeader))) {
            ::close(fd);
            return fail("failed to read tensor table");
        }
    }
    ::close(fd);

    const uint64_t expected_crc = compute_lam_header_checksum(hdr, entries);
    if (hdr.header_crc64 != expected_crc) {
        return fail("header_crc64 mismatch (corrupted header or tensor table)");
    }

    for (const auto& e : entries) {
        if (e.offset + e.nbytes > hdr.arena_bytes) {
            return fail("tensor entry out of arena bounds");
        }
    }

    out_hdr = hdr;
    out_entries = std::move(entries);
    return true;
}

void write_lam_file_host(
    const std::filesystem::path& path,
    uint64_t model_hash,
    int tp_size,
    int rank,
    uint32_t flags,
    const std::vector<LamTensorEntry>& entries,
    const uint8_t* arena_data,
    size_t arena_bytes) {
    namespace fs = std::filesystem;
    if (path.has_parent_path()) fs::create_directories(path.parent_path());

    const uint64_t table_bytes = static_cast<uint64_t>(entries.size()) * sizeof(LamTensorEntry);
    const uint64_t payload_offset = align_up_u64(sizeof(LamFileHeader) + table_bytes, LAM_PAGE_ALIGN);
    const uint64_t payload_bytes = align_up_u64(arena_bytes, LAM_PAGE_ALIGN);

    LamFileHeader hdr{};
    std::memcpy(hdr.magic, LAM_MAGIC, sizeof(LAM_MAGIC));
    hdr.format_version = LAM_FORMAT_VERSION;
    hdr.header_bytes = sizeof(LamFileHeader);
    hdr.rank = static_cast<uint32_t>(rank);
    hdr.tp_size = static_cast<uint32_t>(tp_size);
    hdr.flags = flags;
    hdr.num_tensors = static_cast<uint32_t>(entries.size());
    hdr.model_hash = model_hash;
    hdr.arena_bytes = arena_bytes;
    hdr.payload_offset = payload_offset;
    hdr.payload_bytes = payload_bytes;
    hdr.payload_hash = compute_lam_payload_sample_hash(arena_data, arena_bytes);
    hdr.header_crc64 = compute_lam_header_checksum(hdr, entries);

    fs::path tmp_path = path;
    tmp_path += ".tmp." + std::to_string(::getpid());

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Failed to open LAM file for writing: " + tmp_path.string() +
                                 " (" + std::strerror(errno) + ")");
    }

    std::vector<uint8_t> meta_block(payload_offset, 0);
    std::memcpy(meta_block.data(), &hdr, sizeof(hdr));
    if (table_bytes > 0) {
        std::memcpy(meta_block.data() + sizeof(hdr), entries.data(), table_bytes);
    }

    bool ok = pwrite_all(fd, meta_block.data(), meta_block.size(), 0);
    if (ok && arena_bytes > 0) {
        ok = pwrite_all(fd, arena_data, arena_bytes, payload_offset);
    }
    if (ok && payload_bytes > arena_bytes) {
        std::vector<uint8_t> pad(payload_bytes - arena_bytes, 0);
        ok = pwrite_all(fd, pad.data(), pad.size(), payload_offset + arena_bytes);
    }
    if (ok) (void)::fsync(fd);
    ::close(fd);
    if (!ok) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        throw std::runtime_error("Failed writing LAM file: " + path.string());
    }
    fs::rename(tmp_path, path);
}

bool read_lam_payload_host(
    const std::filesystem::path& path,
    const LamFileHeader& hdr,
    uint8_t* dst_host,
    bool prefer_o_direct,
    LamReadStats* stats_out,
    std::string* err_out) {
    auto t0 = std::chrono::steady_clock::now();
    bool used_direct = false;
    int fd = open_with_optional_direct(path, O_RDONLY, 0, prefer_o_direct, used_direct);
    if (fd < 0) {
        if (err_out) *err_out = "open failed: " + std::string(std::strerror(errno));
        return false;
    }

    AlignedHostBuf stage;
    const size_t chunk = std::min<size_t>(kChunkBytes, std::max<size_t>(LAM_PAGE_ALIGN, hdr.payload_bytes));
    stage.alloc(chunk, false);

    LamPayloadHasher hasher(hdr.arena_bytes);
    uint64_t off = 0;
    while (off < hdr.payload_bytes) {
        const size_t io_len = static_cast<size_t>(std::min<uint64_t>(chunk, hdr.payload_bytes - off));
        if (!pread_all(fd, stage.ptr, io_len, hdr.payload_offset + off)) {
            ::close(fd);
            if (err_out) *err_out = "pread failed at offset " + std::to_string(off);
            return false;
        }
        const size_t valid_len = (off < hdr.arena_bytes)
                                     ? static_cast<size_t>(std::min<uint64_t>(io_len, hdr.arena_bytes - off))
                                     : 0;
        if (valid_len > 0) {
            std::memcpy(dst_host + off, stage.ptr, valid_len);
            hasher.update(off, stage.ptr, valid_len);
        }
        off += io_len;
    }
    ::close(fd);

    const uint64_t got_hash = hasher.finalize();
    if (got_hash != hdr.payload_hash) {
        if (err_out) *err_out = "payload_hash mismatch";
        return false;
    }
    if (stats_out) {
        stats_out->bytes_read = hdr.payload_bytes;
        stats_out->elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        stats_out->used_o_direct = used_direct;
    }
    return true;
}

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
    LamReadStats* stats_out) {
    namespace fs = std::filesystem;
    auto t0 = std::chrono::steady_clock::now();
    if (path.has_parent_path()) fs::create_directories(path.parent_path());

    (void)hipSetDevice(gpu_rank);
    hipStream_t dma_stream = nullptr;
    if (hipStreamCreateWithFlags(&dma_stream, hipStreamNonBlocking) != hipSuccess) {
        throw std::runtime_error("hipStreamCreateWithFlags failed for LAM export");
    }

    const uint64_t table_bytes = static_cast<uint64_t>(entries.size()) * sizeof(LamTensorEntry);
    const uint64_t payload_offset = align_up_u64(sizeof(LamFileHeader) + table_bytes, LAM_PAGE_ALIGN);
    const uint64_t payload_bytes = align_up_u64(arena_bytes, LAM_PAGE_ALIGN);

    fs::path tmp_path = path;
    tmp_path += ".tmp." + std::to_string(::getpid()) + ".r" + std::to_string(gpu_rank);

    bool used_direct = false;
    int fd = open_with_optional_direct(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644, prefer_o_direct, used_direct);
    if (fd < 0) {
        (void)hipStreamDestroy(dma_stream);
        throw std::runtime_error("Failed to create LAM temp file: " + tmp_path.string() +
                                 " (" + std::strerror(errno) + ")");
    }
    // Fast metadata-only extent preallocation (NEVER posix_fallocate which zeroes every byte on WekaFS/tmpfs!)
#ifdef __linux__
    (void)::fallocate(fd, 0, 0, static_cast<off_t>(payload_offset + payload_bytes));
#endif
    // Double-buffered pinned host staging for overlapped D2H DMA + sequential disk write
    AlignedHostBuf bufs[2];
    const size_t chunk = std::min<size_t>(kChunkBytes, std::max<size_t>(LAM_PAGE_ALIGN, payload_bytes));
    bufs[0].alloc(chunk, true);
    bufs[1].alloc(chunk, true);
    hipEvent_t ev[2]{};
    (void)hipEventCreateWithFlags(&ev[0], hipEventDisableTiming);
    (void)hipEventCreateWithFlags(&ev[1], hipEventDisableTiming);

    const auto* d_bytes = static_cast<const uint8_t*>(d_arena);
    LamPayloadHasher hasher(arena_bytes);

    auto cleanup = [&]() {
        (void)hipEventDestroy(ev[0]);
        (void)hipEventDestroy(ev[1]);
        (void)hipStreamDestroy(dma_stream);
        if (fd >= 0) { ::close(fd); fd = -1; }
    };

    try {
        struct PendingChunk {
            uint64_t off = 0;
            size_t io_len = 0;
            size_t valid_len = 0;
            bool active = false;
        };
        PendingChunk pend[2]{};

        auto enqueue_d2h = [&](int slot, uint64_t off) {
            size_t io_len = static_cast<size_t>(std::min<uint64_t>(chunk, payload_bytes - off));
            size_t valid_len = (off < arena_bytes)
                                   ? static_cast<size_t>(std::min<uint64_t>(io_len, arena_bytes - off))
                                   : 0;
            if (valid_len > 0) {
                hipError_t e = hipMemcpyAsync(bufs[slot].ptr, d_bytes + off, valid_len,
                                              hipMemcpyDeviceToHost, dma_stream);
                if (e != hipSuccess) {
                    throw std::runtime_error(std::string("hipMemcpyAsync D2H failed: ") + hipGetErrorString(e));
                }
            }
            if (io_len > valid_len) {
                // Zero-pad tail after D2H finishes? Done on host right before write after sync.
            }
            (void)hipEventRecord(ev[slot], dma_stream);
            pend[slot] = {off, io_len, valid_len, true};
        };

        uint64_t next_off = 0;
        int cur = 0;
        if (next_off < payload_bytes) {
            enqueue_d2h(0, next_off);
            next_off += pend[0].io_len;
        }
        while (pend[cur].active) {
            int nxt = cur ^ 1;
            if (next_off < payload_bytes) {
                enqueue_d2h(nxt, next_off);
                next_off += pend[nxt].io_len;
            }
            (void)hipEventSynchronize(ev[cur]);
            if (pend[cur].io_len > pend[cur].valid_len) {
                std::memset(bufs[cur].ptr + pend[cur].valid_len, 0, pend[cur].io_len - pend[cur].valid_len);
            }
            if (pend[cur].valid_len > 0) {
                hasher.update(pend[cur].off, bufs[cur].ptr, pend[cur].valid_len);
            }
            if (!pwrite_all(fd, bufs[cur].ptr, pend[cur].io_len, payload_offset + pend[cur].off)) {
                throw std::runtime_error("pwrite failed during LAM GPU export (" + std::string(std::strerror(errno)) + ")");
            }
            pend[cur].active = false;
            cur = nxt;
        }

        // Write 4 KiB-aligned header + tensor table at offset 0
        LamFileHeader hdr{};
        std::memcpy(hdr.magic, LAM_MAGIC, sizeof(LAM_MAGIC));
        hdr.format_version = LAM_FORMAT_VERSION;
        hdr.header_bytes = sizeof(LamFileHeader);
        hdr.rank = static_cast<uint32_t>(gpu_rank);
        hdr.tp_size = static_cast<uint32_t>(tp_size);
        hdr.flags = flags;
        hdr.num_tensors = static_cast<uint32_t>(entries.size());
        hdr.model_hash = model_hash;
        hdr.arena_bytes = arena_bytes;
        hdr.payload_offset = payload_offset;
        hdr.payload_bytes = payload_bytes;
        hdr.payload_hash = hasher.finalize();
        hdr.header_crc64 = compute_lam_header_checksum(hdr, entries);

        AlignedHostBuf meta_buf;
        meta_buf.alloc(payload_offset, false);
        std::memset(meta_buf.ptr, 0, payload_offset);
        std::memcpy(meta_buf.ptr, &hdr, sizeof(hdr));
        if (table_bytes > 0) {
            std::memcpy(meta_buf.ptr + sizeof(hdr), entries.data(), table_bytes);
        }
        if (!pwrite_all(fd, meta_buf.ptr, payload_offset, 0)) {
            throw std::runtime_error("pwrite header failed (" + std::string(std::strerror(errno)) + ")");
        }
        if (!used_direct) (void)::fdatasync(fd);
    } catch (...) {
        cleanup();
        std::error_code ec;
        fs::remove(tmp_path, ec);
        throw;
    }

    cleanup();
    fs::rename(tmp_path, path);

    if (stats_out) {
        stats_out->bytes_read = payload_offset + payload_bytes;
        stats_out->elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        stats_out->used_o_direct = used_direct;
    }
}

bool stream_lam_file_to_gpu(
    const std::filesystem::path& path,
    int gpu_rank,
    const LamFileHeader& hdr,
    void* d_arena,
    bool prefer_o_direct,
    LamReadStats* stats_out,
    std::string* err_out) {
    auto t0 = std::chrono::steady_clock::now();
    (void)hipSetDevice(gpu_rank);

    bool used_direct = false;
    int fd = open_with_optional_direct(path, O_RDONLY, 0, prefer_o_direct, used_direct);
    if (fd < 0) {
        if (err_out) *err_out = "open failed: " + std::string(std::strerror(errno));
        return false;
    }

    const size_t chunk = std::min<size_t>(kChunkBytes, std::max<size_t>(LAM_PAGE_ALIGN, hdr.payload_bytes));
    // Use 4 parallel reader-DMA workers per rank (16 concurrent pread + H2D streams across 4 GPUs!)
    // so we saturate tmpfs/WekaFS/NVMe queue depth AND all 4 PCIe Gen5 x16 links simultaneously (~60-120 GB/s)!
    constexpr int kRankWorkers = 4;
    const size_t total_chunks = (hdr.payload_bytes + chunk - 1) / chunk;
    const int n_workers = static_cast<int>(std::min<size_t>(kRankWorkers, std::max<size_t>(1, total_chunks)));
    // To keep exact sequential LamPayloadHasher parity without locking, collect sampled slices per chunk
    // and feed them in ascending offset order after all DMA workers join (tiny: ~3 KiB per 32 MiB chunk!).
    struct SampleSlice {
        uint64_t off = 0;
        std::vector<uint8_t> data;
    };
    std::vector<std::vector<SampleSlice>> chunk_samples(total_chunks);
    std::atomic<size_t> next_chunk{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;

    auto extract_samples = [&](uint64_t off, const uint8_t* ptr, size_t valid_len, std::vector<SampleSlice>& out) {
        if (valid_len == 0 || hdr.arena_bytes == 0) return;
        const uint64_t chunk_end = std::min<uint64_t>(off + valid_len, hdr.arena_bytes);
        auto push_range = [&](uint64_t a, uint64_t b) {
            uint64_t lo = std::max(a, off);
            uint64_t hi = std::min(b, chunk_end);
            if (lo < hi) {
                SampleSlice s;
                s.off = lo;
                s.data.assign(ptr + (lo - off), ptr + (hi - off));
                out.push_back(std::move(s));
            }
        };
        const uint64_t head_end = std::min<uint64_t>(4096, hdr.arena_bytes);
        push_range(0, head_end);
        uint64_t first_sample = std::max<uint64_t>(kSampleStride, (off / kSampleStride) * kSampleStride);
        if (first_sample + 64 <= off) first_sample += kSampleStride;
        for (uint64_t pos = first_sample; pos < chunk_end; pos += kSampleStride) {
            if (pos >= head_end) {
                push_range(pos, std::min<uint64_t>(pos + 64, hdr.arena_bytes));
            }
        }
        if (hdr.arena_bytes > head_end) {
            uint64_t tail_start = (hdr.arena_bytes > 4096)
                                      ? std::max<uint64_t>(head_end, hdr.arena_bytes - 4096)
                                      : head_end;
            push_range(tail_start, hdr.arena_bytes);
        }
    };

    auto* d_bytes = static_cast<uint8_t*>(d_arena);
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (int wi = 0; wi < n_workers; ++wi) {
        workers.emplace_back([&]() {
            (void)hipSetDevice(gpu_rank);
            hipStream_t st = nullptr;
            if (hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.empty()) first_err = "hipStreamCreateWithFlags failed";
                failed.store(true);
                return;
            }
            AlignedHostBuf bufs[2];
            bufs[0].alloc(chunk, true);
            bufs[1].alloc(chunk, true);
            hipEvent_t ev[2]{};
            (void)hipEventCreateWithFlags(&ev[0], hipEventDisableTiming);
            (void)hipEventCreateWithFlags(&ev[1], hipEventDisableTiming);
            bool busy[2] = {false, false};
            int slot = 0;

            while (!failed.load(std::memory_order_relaxed)) {
                size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (ci >= total_chunks) break;
                if (busy[slot]) {
                    (void)hipEventSynchronize(ev[slot]);
                    busy[slot] = false;
                }
                const uint64_t off = static_cast<uint64_t>(ci) * chunk;
                const size_t io_len = static_cast<size_t>(std::min<uint64_t>(chunk, hdr.payload_bytes - off));
                if (!pread_all(fd, bufs[slot].ptr, io_len, hdr.payload_offset + off)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err.empty()) first_err = "pread failed at offset " + std::to_string(off);
                    failed.store(true);
                    break;
                }
                const size_t valid_len = (off < hdr.arena_bytes)
                                             ? static_cast<size_t>(std::min<uint64_t>(io_len, hdr.arena_bytes - off))
                                             : 0;
                if (valid_len > 0) {
                    hipError_t e = hipMemcpyAsync(d_bytes + off, bufs[slot].ptr, valid_len,
                                                  hipMemcpyHostToDevice, st);
                    if (e != hipSuccess) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (first_err.empty()) first_err = std::string("hipMemcpyAsync H2D failed: ") + hipGetErrorString(e);
                        failed.store(true);
                        break;
                    }
                    (void)hipEventRecord(ev[slot], st);
                    busy[slot] = true;
                    extract_samples(off, bufs[slot].ptr, valid_len, chunk_samples[ci]);
                }
                slot ^= 1;
            }
            (void)hipStreamSynchronize(st);
            (void)hipEventDestroy(ev[0]);
            (void)hipEventDestroy(ev[1]);
            (void)hipStreamDestroy(st);
        });
    }
    for (auto& th : workers) th.join();
    ::close(fd);

    if (failed.load()) {
        if (err_out) *err_out = first_err;
        return false;
    }
    LamPayloadHasher hasher(hdr.arena_bytes);
    for (size_t ci = 0; ci < total_chunks; ++ci) {
        for (const auto& s : chunk_samples[ci]) {
            hasher.update(s.off, s.data.data(), s.data.size());
        }
    }
    const uint64_t got_hash = hasher.finalize();
    if (got_hash != hdr.payload_hash) {
        if (err_out) *err_out = "payload_hash mismatch during GPU DMA load";
        return false;
    }
    if (stats_out) {
        stats_out->bytes_read = hdr.payload_bytes;
        stats_out->elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        stats_out->used_o_direct = used_direct;
    }
    return true;
}

size_t LamArenaLayout::add(std::string_view name, size_t nbytes) {
    cursor_ = align_up_u64(cursor_, LAM_TENSOR_ALIGN);
    LamTensorEntry e{};
    e.name_hash = fnv1a64_str(name);
    e.offset = cursor_;
    e.nbytes = nbytes;
    const size_t copy_len = std::min<size_t>(name.size(), sizeof(e.name) - 1);
    std::memcpy(e.name, name.data(), copy_len);
    e.name[copy_len] = '\0';
    size_t idx = entries_.size();
    entries_.push_back(e);
    cursor_ += nbytes;
    return idx;
}

bool LamArenaLayout::matches(const std::vector<LamTensorEntry>& disk_entries, std::string* err_out) const {
    if (disk_entries.size() != entries_.size()) {
        if (err_out) {
            *err_out = "tensor count mismatch: disk=" + std::to_string(disk_entries.size()) +
                       " expected=" + std::to_string(entries_.size());
        }
        return false;
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& a = entries_[i];
        const auto& b = disk_entries[i];
        if (a.name_hash != b.name_hash || a.offset != b.offset || a.nbytes != b.nbytes ||
            std::strncmp(a.name, b.name, sizeof(a.name)) != 0) {
            if (err_out) {
                *err_out = "tensor entry[" + std::to_string(i) + "] mismatch: expected " +
                           std::string(a.name) + " (" + std::to_string(a.nbytes) + "B @ " +
                           std::to_string(a.offset) + ") got " + std::string(b.name) + " (" +
                           std::to_string(b.nbytes) + "B @ " + std::to_string(b.offset) + ")";
            }
            return false;
        }
    }
    return true;
}

}  // namespace laminar::rt
