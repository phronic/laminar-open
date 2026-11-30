// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdio>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace laminar {

/// Clean declarative CLI option parser supporting:
///   - Grouped sections with automatic formatted `--help` generation (single source of truth)
///   - Multiple aliases per flag (`{"--tp-size", "--tensor-parallel-size"}`)
///   - Both `--flag value` and `--flag=value` syntax
///   - First-class typed bindings (string, int32, int64, double, bool flag, enable/disable toggle,
///     enum choice, repeatable list, custom key=value) with range/enum validation
///   - Zero `std::exit()` calls inside parsing (returns structured `ParseResult` for testability)
class CliParser {
public:
    enum class Status { Ok, Help, Error };

    struct ParseResult {
        Status status = Status::Ok;
        std::string error;
        bool ok() const { return status == Status::Ok; }
        bool help() const { return status == Status::Help; }
    };

    explicit CliParser(std::string header = "") : header_(std::move(header)) {}

    CliParser& section(std::string title) {
        entries_.push_back({/*is_section=*/true, std::move(title), {}, "", ""});
        return *this;
    }

    CliParser& str(std::initializer_list<const char*> names, const char* metavar,
                   std::string& dst, const char* help) {
        return add_value_opt(names, metavar, help, [&dst](std::string_view val, std::string&) {
            dst = std::string(val);
            return true;
        });
    }

    CliParser& list(std::initializer_list<const char*> names, const char* metavar,
                    std::vector<std::string>& dst, const char* help) {
        return add_value_opt(names, metavar, help, [&dst](std::string_view val, std::string&) {
            dst.emplace_back(val);
            return true;
        });
    }

    CliParser& i32(std::initializer_list<const char*> names, const char* metavar,
                   int& dst, const char* help,
                   int min_val = std::numeric_limits<int>::min(),
                   int max_val = std::numeric_limits<int>::max()) {
        return add_value_opt(names, metavar, help, [&dst, min_val, max_val](std::string_view val, std::string& err) {
            try {
                size_t pos = 0;
                std::string s(val);
                int v = std::stoi(s, &pos);
                if (pos != s.size()) { err = "expected integer, got '" + s + "'"; return false; }
                if (v < min_val || v > max_val) {
                    err = "value " + std::to_string(v) + " out of range [" +
                          std::to_string(min_val) + ", " + std::to_string(max_val) + "]";
                    return false;
                }
                dst = v;
                return true;
            } catch (...) {
                err = "expected integer, got '" + std::string(val) + "'";
                return false;
            }
        });
    }

    CliParser& i64(std::initializer_list<const char*> names, const char* metavar,
                   int64_t& dst, const char* help,
                   int64_t min_val = std::numeric_limits<int64_t>::min()) {
        return add_value_opt(names, metavar, help, [&dst, min_val](std::string_view val, std::string& err) {
            try {
                size_t pos = 0;
                std::string s(val);
                int64_t v = std::stoll(s, &pos);
                if (pos != s.size()) { err = "expected integer, got '" + s + "'"; return false; }
                if (v < min_val) {
                    err = "value " + std::to_string(v) + " must be >= " + std::to_string(min_val);
                    return false;
                }
                dst = v;
                return true;
            } catch (...) {
                err = "expected integer, got '" + std::string(val) + "'";
                return false;
            }
        });
    }

    CliParser& f64(std::initializer_list<const char*> names, const char* metavar,
                   double& dst, const char* help) {
        return add_value_opt(names, metavar, help, [&dst](std::string_view val, std::string& err) {
            try {
                size_t pos = 0;
                std::string s(val);
                double v = std::stod(s, &pos);
                if (pos != s.size()) { err = "expected number, got '" + s + "'"; return false; }
                dst = v;
                return true;
            } catch (...) {
                err = "expected number, got '" + std::string(val) + "'";
                return false;
            }
        });
    }

    CliParser& flag(std::initializer_list<const char*> names, bool& dst, bool set_val, const char* help) {
        return add_flag_opt(names, help, [&dst, set_val]() { dst = set_val; });
    }

    CliParser& action(std::initializer_list<const char*> names, std::function<void()> fn, const char* help) {
        return add_flag_opt(names, help, std::move(fn));
    }

    CliParser& toggle(std::initializer_list<const char*> on_names,
                      std::initializer_list<const char*> off_names,
                      bool& dst, const char* help) {
        // Record a single concise help row showing primary on/off flags, while registering all aliases.
        std::vector<std::string> disp;
        for (const char* n : on_names) {
            register_flag(n, [&dst]() { dst = true; });
            if (disp.empty()) disp.emplace_back(n);
        }
        bool added_off = false;
        for (const char* n : off_names) {
            register_flag(n, [&dst]() { dst = false; });
            if (!added_off) { disp.emplace_back(n); added_off = true; }
        }
        entries_.push_back({false, "", std::move(disp), "", help});
        return *this;
    }

    CliParser& choice(std::initializer_list<const char*> names, const char* metavar,
                      std::vector<std::string> allowed,
                      std::function<void(const std::string&)> on_valid,
                      const char* help) {
        return add_value_opt(names, metavar, help,
                             [allowed = std::move(allowed), on_valid = std::move(on_valid)](
                                 std::string_view val, std::string& err) {
                                 for (const auto& a : allowed) {
                                     if (val == a) {
                                         on_valid(a);
                                         return true;
                                     }
                                 }
                                 err = "invalid value '" + std::string(val) + "' (expected ";
                                 for (size_t i = 0; i < allowed.size(); ++i) {
                                     if (i) err += '|';
                                     err += allowed[i];
                                 }
                                 err += ')';
                                 return false;
                             });
    }

    CliParser& custom(std::initializer_list<const char*> names, const char* metavar,
                      std::function<bool(std::string_view, std::string&)> fn, const char* help) {
        return add_value_opt(names, metavar, help, std::move(fn));
    }

    /// Parse `args[start_idx .. args.size())` (or `argv[start_idx .. argc)`).
    ParseResult parse(int argc, const char* const* argv, int start_idx = 0) const {
        for (int i = start_idx; i < argc; ++i) {
            std::string_view arg(argv[i]);
            if (arg == "-h" || arg == "--help") return {Status::Help, ""};

            std::string_view key = arg;
            std::string_view inline_val;
            bool has_inline = false;
            if (size_t eq = arg.find('='); eq != std::string_view::npos && arg.rfind("--", 0) == 0) {
                key = arg.substr(0, eq);
                inline_val = arg.substr(eq + 1);
                has_inline = true;
            }

            auto it = handlers_.find(std::string(key));
            if (it == handlers_.end()) {
                return {Status::Error, "Unknown option: " + std::string(arg)};
            }
            const Handler& h = it->second;
            if (!h.takes_value) {
                if (has_inline) {
                    return {Status::Error, "Option " + std::string(key) + " does not accept a value"};
                }
                h.on_flag();
            } else {
                std::string_view val;
                if (has_inline) {
                    val = inline_val;
                } else {
                    if (i + 1 >= argc) {
                        return {Status::Error, "Missing value for " + std::string(key)};
                    }
                    val = argv[++i];
                }
                std::string err;
                if (!h.on_val(val, err)) {
                    return {Status::Error, "Invalid " + std::string(key) + ": " + err};
                }
            }
        }
        return {Status::Ok, ""};
    }

    std::string format_help() const {
        std::string out = header_;
        for (const auto& e : entries_) {
            if (e.is_section) {
                out += "\n" + e.section_title + ":\n";
                continue;
            }
            if (e.help.empty()) continue;  // Hidden alias-only entry
            std::string lhs = "  ";
            for (size_t i = 0; i < e.display_names.size(); ++i) {
                if (i) lhs += " / ";
                lhs += e.display_names[i];
            }
            if (!e.metavar.empty()) {
                lhs += " ";
                lhs += e.metavar;
            }
            if (lhs.size() < 36) lhs.append(36 - lhs.size(), ' ');
            else lhs += "\n" + std::string(36, ' ');
            out += lhs + e.help + "\n";
        }
        return out;
    }

    void print_help(FILE* stream = stderr) const {
        std::string h = format_help();
        std::fwrite(h.data(), 1, h.size(), stream);
    }

private:
    struct Handler {
        bool takes_value = false;
        std::function<void()> on_flag;
        std::function<bool(std::string_view, std::string&)> on_val;
    };

    struct HelpEntry {
        bool is_section = false;
        std::string section_title;
        std::vector<std::string> display_names;
        std::string metavar;
        std::string help;
    };

    void register_flag(const char* name, std::function<void()> fn) {
        handlers_[name] = Handler{false, std::move(fn), nullptr};
    }

    CliParser& add_flag_opt(std::initializer_list<const char*> names, const char* help,
                            std::function<void()> fn) {
        std::vector<std::string> disp;
        for (const char* n : names) {
            handlers_[n] = Handler{false, fn, nullptr};
            if (disp.empty()) disp.emplace_back(n);
        }
        entries_.push_back({false, "", std::move(disp), "", help ? help : ""});
        return *this;
    }

    CliParser& add_value_opt(std::initializer_list<const char*> names, const char* metavar,
                             const char* help,
                             std::function<bool(std::string_view, std::string&)> fn) {
        std::vector<std::string> disp;
        for (const char* n : names) {
            handlers_[n] = Handler{true, nullptr, fn};
            if (disp.empty()) disp.emplace_back(n);
        }
        entries_.push_back({false, "", std::move(disp), metavar ? metavar : "", help ? help : ""});
        return *this;
    }

    std::string header_;
    std::vector<HelpEntry> entries_;
    std::unordered_map<std::string, Handler> handlers_;
};

}  // namespace laminar
