// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/json.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace laminar {

struct SafetensorMeta {
    std::string dtype;  // "BF16", "F32", "F16", "U8", "I8", "F8_E4M3", ...
    std::vector<int64_t> shape;
    size_t data_offset = 0;  // Offset from start of binary payload
    size_t nbytes = 0;
};

/// Zero-copy POSIX `mmap`-backed safetensors shard reader.
class SafetensorsFile {
public:
    SafetensorsFile() = default;
    explicit SafetensorsFile(const std::string& path);
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;
    SafetensorsFile(SafetensorsFile&& o) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&& o) noexcept;

    void open(const std::string& path);
    void close();

    bool contains(std::string_view key) const;
    const SafetensorMeta& meta(std::string_view key) const;
    const uint8_t* data(std::string_view key) const;
    std::vector<std::string> keys() const;

private:
    int fd_ = -1;
    uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    size_t payload_offset_ = 0;
    std::unordered_map<std::string, SafetensorMeta> tensors_;
};

/// Read raw uncompressed binary storage `data/0` from a PyTorch `.pt` zip archive (e.g. `mask_embedding.pt`).
std::vector<uint8_t> read_pt_zip_storage_bytes(const std::string& pt_path);

}  // namespace laminar
