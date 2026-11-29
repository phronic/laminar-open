// SPDX-License-Identifier: Apache-2.0
#include "laminar/runtime/safetensors.hpp"

#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace laminar {

SafetensorsFile::SafetensorsFile(const std::string& path) { open(path); }

SafetensorsFile::~SafetensorsFile() { close(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& o) noexcept
    : fd_(o.fd_),
      mapped_(o.mapped_),
      file_size_(o.file_size_),
      payload_offset_(o.payload_offset_),
      tensors_(std::move(o.tensors_)) {
    o.fd_ = -1;
    o.mapped_ = nullptr;
    o.file_size_ = 0;
    o.payload_offset_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& o) noexcept {
    if (this != &o) {
        close();
        fd_ = o.fd_;
        mapped_ = o.mapped_;
        file_size_ = o.file_size_;
        payload_offset_ = o.payload_offset_;
        tensors_ = std::move(o.tensors_);
        o.fd_ = -1;
        o.mapped_ = nullptr;
        o.file_size_ = 0;
        o.payload_offset_ = 0;
    }
    return *this;
}

void SafetensorsFile::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("SafetensorsFile: failed to open " + path);
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
        close();
        throw std::runtime_error("SafetensorsFile: invalid file size for " + path);
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
        close();
        throw std::runtime_error("SafetensorsFile: mmap failed for " + path);
    }
    mapped_ = static_cast<uint8_t*>(p);

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mapped_, 8);
    if (8 + hdr_len > file_size_) {
        close();
        throw std::runtime_error("SafetensorsFile: corrupt header length in " + path);
    }
    payload_offset_ = 8 + static_cast<size_t>(hdr_len);

    std::string_view hdr_sv(reinterpret_cast<const char*>(mapped_ + 8), static_cast<size_t>(hdr_len));
    Json hdr = Json::parse(hdr_sv);
    tensors_.clear();
    for (const auto& [k, v] : hdr.as_object()) {
        if (k == "__metadata__") continue;
        SafetensorMeta m;
        m.dtype = v.at("dtype").as_string();
        for (const auto& d : v.at("shape").as_array()) {
            m.shape.push_back(d.as_int());
        }
        const auto& offs = v.at("data_offsets").as_array();
        if (offs.size() != 2) continue;
        size_t beg = static_cast<size_t>(offs[0].as_int());
        size_t end = static_cast<size_t>(offs[1].as_int());
        m.data_offset = beg;
        m.nbytes = (end >= beg) ? (end - beg) : 0;
        tensors_.emplace(k, std::move(m));
    }
}

void SafetensorsFile::close() {
    if (mapped_) {
        ::munmap(mapped_, file_size_);
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    payload_offset_ = 0;
    tensors_.clear();
}

bool SafetensorsFile::contains(std::string_view key) const {
    return tensors_.find(std::string(key)) != tensors_.end();
}

const SafetensorMeta& SafetensorsFile::meta(std::string_view key) const {
    auto it = tensors_.find(std::string(key));
    if (it == tensors_.end()) {
        throw std::runtime_error("SafetensorsFile: missing tensor key '" + std::string(key) + "'");
    }
    return it->second;
}

const uint8_t* SafetensorsFile::data(std::string_view key) const {
    const auto& m = meta(key);
    return mapped_ + payload_offset_ + m.data_offset;
}

std::vector<std::string> SafetensorsFile::keys() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& [k, _] : tensors_) out.push_back(k);
    return out;
}

std::vector<uint8_t> read_pt_zip_storage_bytes(const std::string& pt_path) {
    // Parse ZIP Central Directory (handles PyTorch bit-3 data-descriptor archives cleanly!).
    std::ifstream ifs(pt_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open .pt archive: " + pt_path);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (buf.size() < 22) throw std::runtime_error("Truncated .pt zip: " + pt_path);

    // Locate End of Central Directory (PK\x05\x06)
    size_t eocd = std::string::npos;
    size_t min_pos = (buf.size() > 65557) ? (buf.size() - 65557) : 0;
    for (size_t p = buf.size() - 22; p >= min_pos; --p) {
        if (buf[p] == 'P' && buf[p + 1] == 'K' && buf[p + 2] == 5 && buf[p + 3] == 6) {
            eocd = p;
            break;
        }
        if (p == 0) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("No ZIP EOCD in " + pt_path);

    uint16_t num_entries = 0;
    uint32_t cd_offset = 0;
    std::memcpy(&num_entries, buf.data() + eocd + 10, 2);
    std::memcpy(&cd_offset, buf.data() + eocd + 16, 4);

    size_t pos = cd_offset;
    for (uint16_t i = 0; i < num_entries && pos + 46 <= buf.size(); ++i) {
        if (buf[pos] != 'P' || buf[pos + 1] != 'K' || buf[pos + 2] != 1 || buf[pos + 3] != 2) break;
        uint16_t method = 0, name_len = 0, extra_len = 0, comment_len = 0;
        uint32_t comp_sz = 0, local_off = 0;
        std::memcpy(&method, buf.data() + pos + 10, 2);
        std::memcpy(&comp_sz, buf.data() + pos + 20, 4);
        std::memcpy(&name_len, buf.data() + pos + 28, 2);
        std::memcpy(&extra_len, buf.data() + pos + 30, 2);
        std::memcpy(&comment_len, buf.data() + pos + 32, 2);
        std::memcpy(&local_off, buf.data() + pos + 42, 4);
        if (pos + 46 + name_len > buf.size()) break;
        std::string_view name(reinterpret_cast<const char*>(buf.data() + pos + 46), name_len);
        if (name.size() >= 7 && name.substr(name.size() - 7) == "/data/0" && method == 0) {
            if (static_cast<size_t>(local_off) + 30 <= buf.size()) {
                uint16_t l_name = 0, l_extra = 0;
                std::memcpy(&l_name, buf.data() + local_off + 26, 2);
                std::memcpy(&l_extra, buf.data() + local_off + 28, 2);
                size_t data_off = static_cast<size_t>(local_off) + 30 + l_name + l_extra;
                if (data_off + comp_sz <= buf.size()) {
                    return std::vector<uint8_t>(buf.begin() + data_off, buf.begin() + data_off + comp_sz);
                }
            }
        }
        pos += 46 + name_len + extra_len + comment_len;
    }
    throw std::runtime_error("Uncompressed */data/0 storage not found in " + pt_path);
}

}  // namespace laminar
