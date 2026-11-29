// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace laminar {

/// Lightweight, self-contained RFC-8259 JSON value with zero external dependencies.
class Json {
public:
    using Object = std::map<std::string, Json, std::less<>>;
    using Array = std::vector<Json>;
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    Json() : data_(nullptr) {}
    Json(std::nullptr_t) : data_(nullptr) {}
    Json(bool b) : data_(b) {}
    Json(int v) : data_(static_cast<int64_t>(v)) {}
    Json(int64_t v) : data_(v) {}
    Json(uint64_t v) : data_(static_cast<int64_t>(v)) {}
    Json(double v) : data_(v) {}
    Json(float v) : data_(static_cast<double>(v)) {}
    Json(const char* s) : data_(std::string(s ? s : "")) {}
    Json(std::string s) : data_(std::move(s)) {}
    Json(std::string_view s) : data_(std::string(s)) {}
    Json(Array a) : data_(std::move(a)) {}
    Json(Object o) : data_(std::move(o)) {}

    static Json object() { return Json(Object{}); }
    static Json array() { return Json(Array{}); }

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
    bool is_bool() const { return std::holds_alternative<bool>(data_); }
    bool is_int() const { return std::holds_alternative<int64_t>(data_); }
    bool is_float() const { return std::holds_alternative<double>(data_); }
    bool is_number() const { return is_int() || is_float(); }
    bool is_string() const { return std::holds_alternative<std::string>(data_); }
    bool is_array() const { return std::holds_alternative<Array>(data_); }
    bool is_object() const { return std::holds_alternative<Object>(data_); }

    bool as_bool(bool def = false) const {
        return is_bool() ? std::get<bool>(data_) : def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (is_int()) return std::get<int64_t>(data_);
        if (is_float()) return static_cast<int64_t>(std::get<double>(data_));
        return def;
    }
    double as_double(double def = 0.0) const {
        if (is_float()) return std::get<double>(data_);
        if (is_int()) return static_cast<double>(std::get<int64_t>(data_));
        return def;
    }
    const std::string& as_string() const {
        static const std::string kEmpty;
        return is_string() ? std::get<std::string>(data_) : kEmpty;
    }
    std::string as_string_or(std::string def) const {
        return is_string() ? std::get<std::string>(data_) : std::move(def);
    }
    const Array& as_array() const {
        static const Array kEmpty;
        return is_array() ? std::get<Array>(data_) : kEmpty;
    }
    Array& as_array_mut() {
        if (!is_array()) data_ = Array{};
        return std::get<Array>(data_);
    }
    const Object& as_object() const {
        static const Object kEmpty;
        return is_object() ? std::get<Object>(data_) : kEmpty;
    }
    Object& as_object_mut() {
        if (!is_object()) data_ = Object{};
        return std::get<Object>(data_);
    }

    size_t size() const {
        if (is_array()) return std::get<Array>(data_).size();
        if (is_object()) return std::get<Object>(data_).size();
        if (is_string()) return std::get<std::string>(data_).size();
        return 0;
    }
    bool empty() const { return size() == 0; }

    bool contains(std::string_view key) const {
        if (!is_object()) return false;
        const auto& obj = std::get<Object>(data_);
        return obj.find(key) != obj.end();
    }

    const Json& at(std::string_view key) const {
        static const Json kNull;
        if (!is_object()) return kNull;
        const auto& obj = std::get<Object>(data_);
        auto it = obj.find(key);
        return it != obj.end() ? it->second : kNull;
    }

    Json& operator[](const std::string& key) {
        if (!is_object()) data_ = Object{};
        return std::get<Object>(data_)[key];
    }
    const Json& operator[](std::string_view key) const { return at(key); }

    const Json& operator[](size_t idx) const {
        static const Json kNull;
        if (!is_array()) return kNull;
        const auto& arr = std::get<Array>(data_);
        return idx < arr.size() ? arr[idx] : kNull;
    }

    void push_back(Json val) { as_array_mut().push_back(std::move(val)); }

    bool operator==(const Json& o) const { return data_ == o.data_; }
    bool operator!=(const Json& o) const { return data_ != o.data_; }

    /// Parse JSON from UTF-8 string view; throws std::runtime_error on malformed JSON.
    static Json parse(std::string_view text);

    /// Parse JSON from file on disk.
    static Json parse_file(const std::string& path);

    /// Serialize to compact (indent == -1) or pretty-printed JSON.
    std::string dump(int indent = -1) const;

private:
    Storage data_;
};

}  // namespace laminar
