// SPDX-License-Identifier: Apache-2.0
// Pure C++20 unit & integration tests for Laminar (JSON, BPE tokenizer, MiMo template,
// reasoning & XML tool parsers, KV radix cache, sampler, PNG/WAV media, and live HTTP/SSE server).

#include "laminar/core/config.hpp"
#include "laminar/core/cli.hpp"
#include "laminar/core/grammar.hpp"
#include "laminar/core/host_memory.hpp"
#include "laminar/core/json.hpp"
#include "laminar/core/kv_cache.hpp"
#include "laminar/core/sampler.hpp"
#include "laminar/core/scheduler.hpp"
#include "laminar/media/media.hpp"
#include "laminar/models/deepseek_v41/dsv41_frontend.hpp"
#include "laminar/models/deepseek_v41/dsv41_runtime.hpp"
#include "laminar/models/deepseek_v41/dsv41_model.hpp"
#include "laminar/models/mimo_v2/mimo_model.hpp"
#include "laminar/models/model_package.hpp"
#include "laminar/parsers/parsers.hpp"
#include "laminar/runtime/gpu_runtime.hpp"
#include "laminar/runtime/lam_cache.hpp"
#include "laminar/runtime/hf_hub.hpp"
#include "laminar/server/http_server.hpp"
#include "laminar/models/mimo_v2/mimo_runtime.hpp"
#include "laminar/runtime/gpu_ops.hpp"
#include "laminar/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <arpa/inet.h>
#include <charconv>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <dlfcn.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <limits>
#include <map>
#include <png.h>
#include <poll.h>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <utility>
#include <unistd.h>
#include <vector>

using namespace laminar;

namespace {

std::vector<uint8_t> make_test_png(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> out;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png_create_info_struct(png);
    png_set_write_fn(
        png, &out,
        [](png_structp p, png_bytep data, png_size_t len) {
            auto* v = static_cast<std::vector<uint8_t>*>(png_get_io_ptr(p));
            v->insert(v->end(), data, data + len);
        },
        nullptr);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    std::vector<uint8_t> row(w * 3);
    for (int x = 0; x < w; ++x) { row[x * 3 + 0] = r; row[x * 3 + 1] = g; row[x * 3 + 2] = b; }
    for (int y = 0; y < h; ++y) png_write_row(png, row.data());
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    return out;
}

std::vector<uint8_t> make_test_wav(int sr, int n_samples) {
    std::vector<uint8_t> wav(44 + n_samples * 2, 0);
    std::memcpy(wav.data(), "RIFF", 4);
    uint32_t riff_sz = static_cast<uint32_t>(36 + n_samples * 2);
    std::memcpy(wav.data() + 4, &riff_sz, 4);
    std::memcpy(wav.data() + 8, "WAVEfmt ", 8);
    uint32_t fmt_sz = 16;
    uint16_t pcm = 1, ch = 1, bits = 16, align = 2;
    uint32_t sr32 = sr, br = sr * 2, data_sz = n_samples * 2;
    std::memcpy(wav.data() + 16, &fmt_sz, 4);
    std::memcpy(wav.data() + 20, &pcm, 2);
    std::memcpy(wav.data() + 22, &ch, 2);
    std::memcpy(wav.data() + 24, &sr32, 4);
    std::memcpy(wav.data() + 28, &br, 4);
    std::memcpy(wav.data() + 32, &align, 2);
    std::memcpy(wav.data() + 34, &bits, 2);
    std::memcpy(wav.data() + 36, "data", 4);
    std::memcpy(wav.data() + 40, &data_sz, 4);
    for (int i = 0; i < n_samples; ++i) {
        int16_t s = static_cast<int16_t>(8000.0 * std::sin(2.0 * 3.14159265 * 440.0 * i / sr));
        std::memcpy(wav.data() + 44 + i * 2, &s, 2);
    }
    return wav;
}

std::string http_request(int port, const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    size_t sent = 0;
    while (sent < raw_req.size()) {
        ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
        assert(n > 0);
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    ssize_t n;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, static_cast<size_t>(n));
    ::close(fd);
    return resp;
}

class ScriptedModel final : public ModelPackage {
public:
    explicit ScriptedModel(std::string script, double step_ms = 0, int decode_width = 1)
        : script_(std::move(script)), step_ms_(step_ms), decode_width_(decode_width) {
        eos_.insert(0);
    }
    std::string model_type() const override { return "scripted_cpp"; }
    std::string hf_architecture() const override { return "ScriptedForCausalLM"; }
    int vocab_size() const override { return 256; }
    const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_; }
    int num_layers() const override { return 4; }
    int hidden_size() const override { return 256; }
    int max_position_embeddings() const override { return 4096; }
    ModelTopologySpec topology_spec() const override { return {{4, 8}, true, 16, false, ""}; }
    EngineCapabilities capabilities() const override { return EngineCapabilities{}; }
    ModelCacheSpec cache_spec() const override { return ModelCacheSpec{}; }
    bool supports_vision() const override { return true; }
    bool supports_audio() const override { return true; }
    void load() override {}
    std::string default_reasoning_parser() const override { return "think_tag"; }
    std::string default_tool_call_parser() const override { return "mimo_xml"; }
    std::vector<int32_t> encode_text(std::string_view text) const override {
        std::vector<int32_t> ids;
        for (unsigned char c : text) if (c != 0) ids.push_back(c);
        return ids;
    }
    std::string decode_tokens(const std::vector<int32_t>& ids, bool) const override {
        std::string s;
        for (int32_t id : ids) if (id > 0 && id < 256) s.push_back(static_cast<char>(id));
        return s;
    }
    PreparedInputs prepare_chat_inputs(const Json& messages, const Json&, bool, bool) const override {
        PreparedInputs p;
        p.prompt_text = messages.dump();
        p.prompt_token_ids = encode_text("hello");
        return p;
    }
    int32_t next_ch(const std::string& rid) {
        size_t& cur = cursors_[rid];
        if (cur >= script_.size()) return 0;
        return static_cast<unsigned char>(script_[cur++]);
    }
    StepOutput prefill_chunk(GenerationRequest& req, int, int, bool is_last, bool) override {
        StepOutput o;
        o.step_ms = step_ms_;
        if (is_last) o.next_token_ids = {next_ch(req.request_id)};
        return o;
    }
    std::unordered_map<std::string, StepOutput> decode_step(const std::vector<GenerationRequest*>& reqs) override {
        std::unordered_map<std::string, StepOutput> m;
        for (auto* r : reqs) {
            StepOutput o;
            o.step_ms = step_ms_;
            o.next_token_ids.reserve(decode_width_);
            for (int i = 0; i < decode_width_; ++i) {
                const auto token = next_ch(r->request_id);
                o.next_token_ids.push_back(token);
                if (token == 0) break;
            }
            m.emplace(r->request_id, std::move(o));
        }
        return m;
    }

private:
    std::string script_;
    double step_ms_;
    int decode_width_;
    std::unordered_set<int32_t> eos_;
    std::unordered_map<std::string, size_t> cursors_;
};

void test_json() {
    Json j = Json::parse(R"({"a":123,"b":[true,false,null,"hi\n\u0041"],"c":3.5})");
    assert(j.at("a").as_int() == 123);
    assert(j.at("b")[0].as_bool() == true);
    assert(j.at("b")[2].is_null());
    assert(j.at("b")[3].as_string() == "hi\nA");
    assert(std::abs(j.at("c").as_double() - 3.5) < 1e-9);
    Json j2 = Json::parse(j.dump());
    assert(j == j2);
    std::printf("  [PASS] test_json\n");
}

void test_parsers() {
    Json tools = Json::parse(R"([{
        "type":"function",
        "function":{
            "name":"get_weather",
            "parameters":{
                "type":"object",
                "properties":{
                    "city":{"type":"string"},
                    "days":{"type":"integer"},
                    "celsius":{"type":"boolean"},
                    "tags":{"type":"array"}
                }
            }
        }
    }])");

    std::string raw =
        "<think>Step 1: check weather.\nStep 2: call tool.</think>\n\n"
        "Calling now. "
        "<tool_call><function=get_weather>"
        "<parameter=city>Tokyo</parameter>"
        "<parameter=days>3</parameter>"
        "<parameter=celsius>true</parameter>"
        R"(<parameter=tags>["rain","wind"]</parameter>)"
        "</function></tool_call>";

    register_builtin_parsers();
    ChatResponseParser cp(
        ReasoningParserRegistry::instance().create("think_tag", true),
        ToolCallParserRegistry::instance().create("mimo_xml"));
    std::string r_acc, c_acc;
    std::vector<ToolCallDelta> tds;
    for (size_t i = 0; i < raw.size(); i += 2) {
        auto d = cp.feed(std::string_view(raw).substr(i, std::min<size_t>(2, raw.size() - i)), tools);
        r_acc += d.reasoning_content;
        c_acc += d.content;
        for (auto& td : d.tool_deltas) tds.push_back(std::move(td));
    }
    auto fl = cp.flush(tools);
    r_acc += fl.reasoning_content;
    c_acc += fl.content;
    for (auto& td : fl.tool_deltas) tds.push_back(std::move(td));

    assert(r_acc == "Step 1: check weather.\nStep 2: call tool.");
    assert(c_acc == "Calling now. ");
    assert(tds.size() == 1);
    assert(tds[0].name == "get_weather");
    Json args = Json::parse(tds[0].arguments);
    assert(args.at("city").as_string() == "Tokyo");
    assert(args.at("days").as_int() == 3);
    assert(args.at("celsius").as_bool() == true);
    assert(args.at("tags").size() == 2);

    // Verify decoupled parser registries: Hermes JSON parser, DeepSeek-R1 start-in-think, "none", and unknown rejection
    {
        assert(ReasoningParserRegistry::instance().has("think_tag"));
        assert(ReasoningParserRegistry::instance().has("deepseek_r1"));
        assert(ReasoningParserRegistry::instance().has("none"));
        assert(!ReasoningParserRegistry::instance().has("nonexistent_parser"));
        assert(ReasoningParserRegistry::instance().create("none", true) == nullptr);

        auto ds = ReasoningParserRegistry::instance().create("deepseek_r1", true);
        auto dsr = ds->parse_complete("internal chain</think>\nFinal answer");
        assert(dsr.reasoning_text == "internal chain");
        assert(dsr.normal_text == "Final answer");

        assert(ToolCallParserRegistry::instance().has("mimo_xml"));
        assert(ToolCallParserRegistry::instance().has("hermes"));
        assert(ToolCallParserRegistry::instance().has("none"));
        assert(ToolCallParserRegistry::instance().create("none") == nullptr);

        auto hp = ToolCallParserRegistry::instance().create("hermes");
        auto hr = hp->parse_complete(R"(Hi <tool_call>{"name":"get_weather","arguments":{"city":"Paris","days":2}}</tool_call>)", tools);
        assert(hr.normal_text == "Hi ");
        assert(hr.tool_calls.size() == 1 && hr.tool_calls[0].name == "get_weather");
        assert(Json::parse(hr.tool_calls[0].arguments).at("city").as_string() == "Paris");
    }
    std::printf("  [PASS] test_parsers (parser registries + streaming reasoning + XML & Hermes JSON tools)\n");
}

void test_kv_and_sampler() {
    PagedKVCacheManager kv(200, true);
    std::vector<int32_t> p1(50);
    for (int i = 0; i < 50; ++i) p1[i] = 10 + i;
    auto [s1, h1] = kv.allocate_for_request("r1", p1, 5);
    assert(h1 == 0 && s1.size() == 55);
    auto comm1 = p1;
    comm1.push_back(999);
    kv.release_request("r1", &comm1, true);

    auto p2 = p1;
    p2.push_back(777);
    auto [s2, h2] = kv.allocate_for_request("r2", p2, 0);
    assert(h2 == 50);
    for (int i = 0; i < 50; ++i) assert(s2[i] == s1[i]);
    kv.release_request("r2", &p2, true);

    std::vector<int32_t> p3(180);
    for (int i = 0; i < 180; ++i) p3[i] = 500 + i;
    auto [s3, h3] = kv.allocate_for_request("r3", p3, 0);
    assert(h3 == 0 && s3.size() == 180);
    kv.release_request("r3", nullptr, false);
    assert(kv.num_free_slots() == 199);

    float logits[4] = {1.0f, 5.0f, 2.0f, 0.5f};
    SamplingParams sp;
    sp.temperature = 0.0f;
    assert(sample_next_token(logits, 4, sp) == 1);
    sp.presence_penalty = 10.0f;
    std::vector<int32_t> past = {1};
    assert(sample_next_token(logits, 4, sp, &past) == 2);
    std::printf("  [PASS] test_kv_and_sampler\n");
}

/// Furnace-modeled in-memory L2TransferEngine mock verifying contiguous Host KV pool,
/// async D2H acks, per-layer H2D overlap handles, and byte-exact round-trips!
class MockKVTransferBackend final : public KVTransferBackend {
public:
    MockKVTransferBackend(int num_gpu_slots, size_t bytes_per_slot)
        : bytes_per_slot_(bytes_per_slot),
          gpu_mem_(static_cast<size_t>(num_gpu_slots) * bytes_per_slot, 0) {}

    void write_slot_pattern(int32_t slot, uint8_t tag) {
        std::lock_guard<std::mutex> lk(mu_);
        std::memset(gpu_mem_.data() + static_cast<size_t>(slot) * bytes_per_slot_, tag, bytes_per_slot_);
    }

    uint8_t read_slot_byte(int32_t slot) const {
        std::lock_guard<std::mutex> lk(mu_);
        return gpu_mem_[static_cast<size_t>(slot) * bytes_per_slot_];
    }

    bool init_host_pool(int total_host_slots, size_t bytes_per_slot) override {
        std::lock_guard<std::mutex> lk(mu_);
        host_mem_.assign(static_cast<size_t>(total_host_slots) * bytes_per_slot, 0);
        return true;
    }
    void destroy_host_pool() override {
        std::lock_guard<std::mutex> lk(mu_);
        host_mem_.clear();
    }

    uint64_t submit_d2h_async(const int32_t* gpu_slots, const int32_t* host_slots, int count) override {
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < count; ++i) {
            std::memcpy(host_mem_.data() + static_cast<size_t>(host_slots[i]) * bytes_per_slot_,
                        gpu_mem_.data() + static_cast<size_t>(gpu_slots[i]) * bytes_per_slot_,
                        bytes_per_slot_);
        }
        d2h_calls.fetch_add(1);
        return ack_.fetch_add(1) + 1;
    }
    bool poll_d2h_done(uint64_t) override { return true; }
    void sync_d2h(uint64_t) override {}

    LayerTransferHandle submit_h2d_layerwise_async(
        const int32_t* host_slots, const int32_t* gpu_slots, int count) override {
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < count; ++i) {
            std::memcpy(gpu_mem_.data() + static_cast<size_t>(gpu_slots[i]) * bytes_per_slot_,
                        host_mem_.data() + static_cast<size_t>(host_slots[i]) * bytes_per_slot_,
                        bytes_per_slot_);
        }
        h2d_calls.fetch_add(1);
        int cid = static_cast<int>(h2d_calls.load() % 3);
        return LayerTransferHandle{cid, ack_.fetch_add(1) + 1};
    }
    void wait_layer_h2d_on_compute(const LayerTransferHandle&, int) override { layer_waits.fetch_add(1); }
    bool poll_h2d_done(const LayerTransferHandle&) override { return true; }
    void sync_h2d(const LayerTransferHandle&) override { sync_calls.fetch_add(1); }

    std::atomic<int> d2h_calls{0};
    std::atomic<int> h2d_calls{0};
    std::atomic<int> layer_waits{0};
    std::atomic<int> sync_calls{0};

private:
    size_t bytes_per_slot_;
    mutable std::mutex mu_;
    std::vector<uint8_t> gpu_mem_;
    std::vector<uint8_t> host_mem_;
    std::atomic<uint64_t> ack_{0};
};

/// In-memory mock recurrent state backend verifying D2D COW, async D2H/H2D & zero reset!
class MockStateTransferBackend final : public StateTransferBackend {
public:
    MockStateTransferBackend(int num_slots, size_t bytes_per_state)
        : bytes_(bytes_per_state), gpu_states_(static_cast<size_t>(num_slots) * bytes_per_state, 0) {}

    void write_state_tag(int32_t slot, uint8_t tag) {
        std::lock_guard<std::mutex> lk(mu_);
        std::memset(gpu_states_.data() + static_cast<size_t>(slot) * bytes_, tag, bytes_);
    }

    uint8_t read_state_tag(int32_t slot) const {
        std::lock_guard<std::mutex> lk(mu_);
        return gpu_states_[static_cast<size_t>(slot) * bytes_];
    }

    bool copy_state_d2d(int32_t src, int32_t dst) override {
        std::lock_guard<std::mutex> lk(mu_);
        std::memcpy(gpu_states_.data() + static_cast<size_t>(dst) * bytes_,
                    gpu_states_.data() + static_cast<size_t>(src) * bytes_, bytes_);
        return true;
    }

    bool zero_state_gpu(int32_t slot) override {
        std::lock_guard<std::mutex> lk(mu_);
        std::memset(gpu_states_.data() + static_cast<size_t>(slot) * bytes_, 0, bytes_);
        return true;
    }

    uint64_t submit_state_d2h_async(int32_t src, void* host_buf) override {
        std::lock_guard<std::mutex> lk(mu_);
        std::memcpy(host_buf, gpu_states_.data() + static_cast<size_t>(src) * bytes_, bytes_);
        return ack_.fetch_add(1) + 1;
    }
    bool poll_state_d2h_done(uint64_t) override { return true; }
    void sync_state_d2h(uint64_t) override {}

    uint64_t submit_state_h2d_async(const void* host_buf, int32_t dst) override {
        std::lock_guard<std::mutex> lk(mu_);
        std::memcpy(gpu_states_.data() + static_cast<size_t>(dst) * bytes_, host_buf, bytes_);
        return ack_.fetch_add(1) + 1;
    }
    bool poll_state_h2d_done(uint64_t) override { return true; }
    void sync_state_h2d(uint64_t) override {}

private:
    size_t bytes_;
    mutable std::mutex mu_;
    std::vector<uint8_t> gpu_states_;
    std::atomic<uint64_t> ack_{0};
};

void test_hybrid_cpu_kv_and_tandem_state_and_swa() {
    // 1. Furnace `write_through_selective` (threshold = 2):
    //    - 1st prompt hit stays GPU-only (0 PCIe D2H waste on one-shot prompt!).
    //    - 2nd hit crosses threshold=2 -> triggers async D2H backup into contiguous pinned Host pool!
    //    - GPU eviction demotes D-leaf -> H-leaf (freeing GPU L1 while keeping Host L2 in same radix tree!).
    //    - 3rd hit transparently promotes H-leaf -> GPU L1 via Furnace layer-wise H2D load_back + restores tandem state!
    ModelCacheSpec spec;
    spec.page_size = 16;
    spec.num_transfer_layers = 8;
    spec.sliding_window = 128;
    spec.has_full_attention = true;
    spec.has_sliding_window = true;
    spec.has_recurrent_state = true;
    spec.kv_groups.push_back(KVSlabGroupSpec{"full_attn", 2, 64, -1});
    spec.state_groups.push_back(StateGroupSpec{"deltanet_ssm", 4, 256, 32});

    auto kv_be = std::make_shared<MockKVTransferBackend>(128, 64);
    auto st_be = std::make_shared<MockStateTransferBackend>(16, 256);

    PagedKVCacheManager mgr(128, true, spec,
                            /*cpu_kv_bytes=*/64 * 16 * 32, kv_be,
                            HiCacheWritePolicy::WriteThroughSelective, /*threshold=*/2,
                            /*gpu_state_slots=*/8, /*cpu_state_bytes=*/256 * 16, st_be);

    // Request A (1st touch): hit_count = 1 < 2 -> MUST NOT offload to CPU yet!
    std::vector<int32_t> prompt_a(80);
    for (int i = 0; i < 80; ++i) prompt_a[i] = 1000 + i;
    auto alloc_a = mgr.allocate_hybrid_for_request("req_a", prompt_a, 8);
    mgr.wait_allocation_ready(alloc_a);
    assert(alloc_a.cached_prefix_len == 0);
    assert(alloc_a.state.active_state_slot >= 0);
    for (int i = 0; i < 80; ++i) kv_be->write_slot_pattern(alloc_a.kv_slots[i], static_cast<uint8_t>(10 + (i % 200)));
    st_be->write_state_tag(alloc_a.state.active_state_slot, 0x32);
    assert(mgr.checkpoint_request_state("req_a", prompt_a, 32));
    st_be->write_state_tag(alloc_a.state.active_state_slot, 0x64);
    assert(mgr.checkpoint_request_state("req_a", prompt_a, 64));
    mgr.release_request("req_a", &prompt_a, true);
    mgr.check_hicache_events();
    assert(kv_be->d2h_calls.load() == 0);  // Selective policy spared 1-shot prompt from D2H!

    // Request B shares first 70 tokens of prompt_a:
    // - Tandem state aligns prefix down to checkpoint 64 (0x64)
    // - 2nd hit pushes prefix node hit_count to 2 >= threshold -> triggers async D2H backup!
    std::vector<int32_t> prompt_b(prompt_a.begin(), prompt_a.begin() + 70);
    for (int i = 0; i < 10; ++i) prompt_b.push_back(9000 + i);
    auto alloc_b = mgr.allocate_hybrid_for_request("req_b", prompt_b, 4);
    mgr.wait_allocation_ready(alloc_b);
    assert(alloc_b.cached_prefix_len == 64);
    assert(alloc_b.gpu_cached_prefix_len == 64);
    assert(alloc_b.state.matched_prefix_len == 64 && alloc_b.state.hit_gpu);
    assert(st_be->read_state_tag(alloc_b.state.active_state_slot) == 0x64);
    mgr.release_request("req_b", &prompt_b, true);
    mgr.flush_async_offloads();
    auto st_after_b = mgr.stats();
    assert(kv_be->d2h_calls.load() >= 1);
    assert(st_after_b.cpu_cache.used_host_slots >= 64);
    assert(st_after_b.state_cache.cpu_cached_checkpoints >= 1);

    // Force complete GPU L1 eviction (127 slots) -> backed-up prefix node DEMOTES to H-leaf instead of deleting!
    std::vector<int32_t> filler(127);
    for (int i = 0; i < 127; ++i) filler[i] = 50000 + i;
    auto alloc_f = mgr.allocate_hybrid_for_request("filler", filler, 0, false);
    mgr.wait_allocation_ready(alloc_f);
    mgr.release_request("filler", nullptr, false);

    // Request C repeats prompt_a -> GPU L1 is empty, unified radix tree matches H-leaf -> Furnace layer-wise H2D load_back!
    auto alloc_c = mgr.allocate_hybrid_for_request("req_c", prompt_a, 4);
    assert(alloc_c.kv_load_handle.consumer_id >= 0 && alloc_c.kv_load_handle.fence_id != 0);
    mgr.wait_allocation_ready(alloc_c);
    assert(alloc_c.gpu_cached_prefix_len == 0);
    assert(alloc_c.cpu_restored_prefix_len == 64);
    assert(alloc_c.cached_prefix_len == 64);
    assert(alloc_c.state.matched_prefix_len == 64);
    assert(st_be->read_state_tag(alloc_c.state.active_state_slot) == 0x64);
    for (int i = 0; i < 64; ++i) {
        assert(kv_be->read_slot_byte(alloc_c.kv_slots[i]) == static_cast<uint8_t>(10 + (i % 200)));
    }
    // Concurrent Request D arrives while Request C is active -> shares promoted GPU L1 slots directly with ZERO extra H2D!
    int h2d_before_d = kv_be->h2d_calls.load();
    auto alloc_d = mgr.allocate_hybrid_for_request("req_d", prompt_a, 4);
    assert(alloc_d.gpu_cached_prefix_len == 64 && alloc_d.cpu_restored_prefix_len == 0);
    assert(kv_be->h2d_calls.load() == h2d_before_d);
    for (int i = 0; i < 64; ++i) assert(alloc_d.kv_slots[i] == alloc_c.kv_slots[i]);
    mgr.release_request("req_d", nullptr, false);
    mgr.release_request("req_c", nullptr, false);

    // 2. Furnace `write_back` policy + 2-pass duplicate host reclamation test!
    ModelCacheSpec wb_spec;
    wb_spec.page_size = 16;
    wb_spec.has_full_attention = true;
    wb_spec.kv_groups.push_back(KVSlabGroupSpec{"full_attn", 2, 64, -1});
    auto wb_be = std::make_shared<MockKVTransferBackend>(128, 64);
    // Tiny Host pool (96 slots) + 127 GPU slots: exercises lazy write_back demotion + duplicate reclaim!
    PagedKVCacheManager wb_mgr(128, true, wb_spec,
                               /*cpu_kv_bytes=*/64 * 96, wb_be,
                               HiCacheWritePolicy::WriteBack, 1);
    std::vector<int32_t> wb_p1(64);
    for (int i = 0; i < 64; ++i) wb_p1[i] = 2000 + i;
    auto wb_a1 = wb_mgr.allocate_hybrid_for_request("wb1", wb_p1, 0);
    for (int i = 0; i < 64; ++i) wb_be->write_slot_pattern(wb_a1.kv_slots[i], static_cast<uint8_t>(55 + i));
    wb_mgr.release_request("wb1", &wb_p1, true);
    assert(wb_be->d2h_calls.load() == 0);  // WriteBack defers D2H until GPU eviction!
    // Evict GPU L1 with a 100-token request -> triggers WriteBack D2H backup + demotion to H-leaf!
    std::vector<int32_t> wb_p2(100);
    for (int i = 0; i < 100; ++i) wb_p2[i] = 3000 + i;
    auto wb_a2 = wb_mgr.allocate_hybrid_for_request("wb2", wb_p2, 0, false);
    assert(wb_be->d2h_calls.load() == 1);
    assert(wb_mgr.stats().cpu_cache.write_back_demoted_tokens == 64);
    wb_mgr.release_request("wb2", nullptr, false);
    // Reload wb_p1 from Host L2 (byte-exact!) -> now wb_p1 is a settled host duplicate (on BOTH L1 & L2)
    auto wb_a3 = wb_mgr.allocate_hybrid_for_request("wb3", wb_p1, 0);
    wb_mgr.wait_allocation_ready(wb_a3);
    assert(wb_a3.cpu_restored_prefix_len == 63 || wb_a3.cached_prefix_len == 63);
    for (int i = 0; i < 63; ++i) assert(wb_be->read_slot_byte(wb_a3.kv_slots[i]) == static_cast<uint8_t>(55 + i));
    wb_mgr.release_request("wb3", nullptr, false);
    wb_mgr.check_hicache_events();
    assert(wb_mgr.stats().cpu_cache.host_duplicate_nodes >= 1);
    // Regression: WriteBack reload of an H-leaf when BOTH GPU L1 AND Host L2 are full!
    // Previously, alloc_raw() evicted a GPU D-leaf via WriteBack -> evict_host_lru() pruned the
    // unlocked H-leaf being loaded back -> use-after-free crash. Pinning host_lock_ref across
    // alloc_raw() protects the H-leaf and keeps its payload byte-exact!
    {
        auto wb2_be = std::make_shared<MockKVTransferBackend>(128, 64);
        PagedKVCacheManager wb2_mgr(128, true, wb_spec,
                                    /*cpu_kv_bytes=*/64 * 96, wb2_be,
                                    HiCacheWritePolicy::WriteBack, 1);
        std::vector<int32_t> p_a(64), p_b(96);
        for (int i = 0; i < 64; ++i) p_a[i] = 7100 + i;
        for (int i = 0; i < 96; ++i) p_b[i] = 7200 + i;
        auto aa = wb2_mgr.allocate_hybrid_for_request("wba", p_a, 0);
        for (int i = 0; i < 64; ++i) wb2_be->write_slot_pattern(aa.kv_slots[i], static_cast<uint8_t>(91 + i));
        wb2_mgr.release_request("wba", &p_a, true);
        // Commit p_b (96 tokens) -> GPU needs 96 > 63 free -> WriteBack demotes p_a (64 toks) to Host L2!
        // Now GPU holds p_b (96 toks, only 31 free) and Host holds p_a (64 toks, only 32 free).
        auto ab = wb2_mgr.allocate_hybrid_for_request("wbb", p_b, 0);
        wb2_mgr.release_request("wbb", &p_b, true);
        assert(wb2_mgr.stats().cpu_cache.write_back_demoted_tokens == 64);
        // Reload p_a (63 toks > 31 GPU free) -> alloc_raw() must evict p_b via WriteBack (needs 96 host > 32 free)!
        // Because p_a's H-leaf is host-locked, evict_host_lru() MUST NOT evict/delete p_a while loading it back!
        auto ac = wb2_mgr.allocate_hybrid_for_request("wbc", p_a, 0);
        wb2_mgr.wait_allocation_ready(ac);
        assert(ac.cpu_restored_prefix_len == 63 && ac.cached_prefix_len == 63);
        for (int i = 0; i < 63; ++i) assert(wb2_be->read_slot_byte(ac.kv_slots[i]) == static_cast<uint8_t>(91 + i));
        wb2_mgr.release_request("wbc", nullptr, false);
    }

    // 3. Pure-SWA sliding-window reclamation test (no full-attention layers -> expired slots recycled!)
    ModelCacheSpec swa_spec;
    swa_spec.page_size = 16;
    swa_spec.sliding_window = 32;
    swa_spec.has_full_attention = false;
    swa_spec.has_sliding_window = true;
    PagedKVCacheManager swa_mgr(96, true, swa_spec);
    std::vector<int32_t> long_p(70);
    for (int i = 0; i < 70; ++i) long_p[i] = 200 + i;
    auto swa_alloc = swa_mgr.allocate_hybrid_for_request("swa_r1", long_p, 8);
    int free_before = swa_mgr.num_free_slots();
    int reclaimed = swa_mgr.trim_expired_swa_slots("swa_r1", swa_alloc.kv_slots, 70, /*margin=*/8);
    assert(reclaimed == 30);
    assert(swa_mgr.num_free_slots() == free_before + 30);
    for (int i = 0; i < 30; ++i) assert(swa_alloc.kv_slots[i] == 0);
    for (int i = 30; i < 70; ++i) assert(swa_alloc.kv_slots[i] > 0);
    swa_mgr.release_request("swa_r1", nullptr, false);
    assert(swa_mgr.num_free_slots() == swa_mgr.total_usable_slots());

    // 4. Repeated identical-prompt + radix node split + extend_request invariant stress test!
    PagedKVCacheManager stress(256, true);
    std::vector<int32_t> rep(64);
    for (int i = 0; i < 64; ++i) rep[i] = 700 + i;
    for (int iter = 0; iter < 6; ++iter) {
        std::string rid = "rep_" + std::to_string(iter);
        auto [slots, hit] = stress.allocate_for_request(rid, rep, 16);
        if (iter == 0) assert(hit == 0);
        else assert(hit == 63);
        auto ext = stress.extend_request(rid, 32);
        assert(ext.size() == 32);
        std::vector<int32_t> committed = rep;
        for (int j = 0; j < 10; ++j) committed.push_back(4000 + iter * 100 + j);
        stress.release_request(rid, &committed, true);
        auto s = stress.stats();
        assert(s.active_slots == 0);
        assert(s.free_slots + s.cached_evictable_slots == s.total_slots);
    }

    std::printf("  [PASS] test_hybrid_cpu_kv_and_tandem_state_and_swa (Furnace selective/write_back, layer-wise H2D, shared L2, tandem state, SWA trim, split stress)\n");
}

void test_swa_ring_wraparound_and_prefix_cache() {
    // Verify SWA-128 decoupled circular ring pool semantics:
    // 1. Ring indexing: pos -> 1 + ring_slot * stride + (pos % stride), wraparound keeps exact tail [L-128, L).
    // 2. Prefix cache interaction: arbitrary prompt length (not multiple of stride/page) checkpoints SWA ring state
    //    via TandemStateCacheManager, aligns KV+SWA joint hit, COW-clones ring slot on hit, and survives CPU offload!
    constexpr int RING_STRIDE = 256;
    constexpr int SWA_W = 128;
    auto ring_loc = [](int ring_slot, int pos) -> int32_t {
        return 1 + ring_slot * RING_STRIDE + (pos % RING_STRIDE);
    };
    // Simulate 600-token sequence (> 2 full wraps of stride=256) writing token values into ring slot 3
    std::vector<int32_t> sim_ring(1 + 8 * RING_STRIDE, -1);
    for (int pos = 0; pos < 600; ++pos) {
        sim_ring[ring_loc(3, pos)] = pos * 17 + 5;
    }
    // Verify last SWA_W (128) tokens [472..599] are 100% intact with zero collision or overwrite!
    for (int pos = 600 - SWA_W; pos < 600; ++pos) {
        assert(sim_ring[ring_loc(3, pos)] == pos * 17 + 5);
    }
    // Verify another request in ring slot 4 is completely isolated from ring slot 3
    for (int pos = 0; pos < 300; ++pos) {
        sim_ring[ring_loc(4, pos)] = 900000 + pos;
    }
    for (int pos = 600 - SWA_W; pos < 600; ++pos) {
        assert(sim_ring[ring_loc(3, pos)] == pos * 17 + 5);
    }
    for (int pos = 300 - SWA_W; pos < 300; ++pos) {
        assert(sim_ring[ring_loc(4, pos)] == 900000 + pos);
    }

    // Now verify PagedKVCacheManager + TandemStateCacheManager joint SWA ring + Full-Attn KV prefix caching!
    ModelCacheSpec spec;
    spec.page_size = 16;
    spec.num_transfer_layers = 48;
    spec.sliding_window = SWA_W;
    spec.has_full_attention = true;
    spec.has_sliding_window = true;
    spec.has_recurrent_state = true;
    spec.swa_ring_decoupled = true;
    spec.swa_ring_stride = RING_STRIDE;
    spec.kv_groups.push_back(KVSlabGroupSpec{"full_attn_fp8_tp4", 9, 64, -1});
    spec.state_groups.push_back(StateGroupSpec{"swa_128_ring_fp8_tp4", 39, 256, 16});

    auto kv_be = std::make_shared<MockKVTransferBackend>(1024, 64);
    auto st_be = std::make_shared<MockStateTransferBackend>(16, 256);
    PagedKVCacheManager mgr(1024, true, spec,
                            /*cpu_kv_bytes=*/64 * 512, kv_be,
                            HiCacheWritePolicy::WriteThrough, /*threshold=*/1,
                            /*gpu_state_slots=*/8, /*cpu_state_bytes=*/256 * 16, st_be);

    // Request 1: odd non-page-aligned prompt length 317 (> RING_STRIDE=256 so ring wrapped!)
    std::vector<int32_t> p1(317);
    for (int i = 0; i < 317; ++i) p1[i] = 10000 + i;
    auto a1 = mgr.allocate_hybrid_for_request("swa_p1", p1, 16);
    assert(a1.cached_prefix_len == 0);
    assert(a1.state.active_state_slot >= 0);
    st_be->write_state_tag(a1.state.active_state_slot, 0xAB);
    // Prefill completion checkpoints SWA ring at exact prompt_len = 317
    assert(mgr.checkpoint_request_state("swa_p1", p1, 317));
    // Decode produces 10 more tokens -> final committed length = 327
    std::vector<int32_t> c1 = p1;
    for (int i = 0; i < 10; ++i) c1.push_back(20000 + i);
    st_be->write_state_tag(a1.state.active_state_slot, 0xCD);
    mgr.release_request("swa_p1", &c1, true);
    mgr.flush_async_offloads();

    // Request 2 shares the exact 317-token prompt + 20 different follow-up tokens!
    // Must match at exact checkpoint 317 (NOT 312/320!) and COW-clone the 0xAB SWA ring snapshot!
    std::vector<int32_t> p2 = p1;
    for (int i = 0; i < 20; ++i) p2.push_back(30000 + i);
    auto a2 = mgr.allocate_hybrid_for_request("swa_p2", p2, 16);
    mgr.wait_allocation_ready(a2);
    assert(a2.cached_prefix_len == 317);
    assert(a2.state.matched_prefix_len == 317);
    assert(a2.state.active_state_slot >= 0);
    assert(st_be->read_state_tag(a2.state.active_state_slot) == 0xAB);
    // Mutating Request 2's SWA ring slot MUST NOT corrupt Request 1's cached checkpoint (COW isolation)!
    st_be->write_state_tag(a2.state.active_state_slot, 0xEE);
    mgr.release_request("swa_p2", nullptr, false);

    // Request 3 also shares the 317-token prompt -> must still see pristine 0xAB SWA ring state!
    auto a3 = mgr.allocate_hybrid_for_request("swa_p3", p2, 16);
    mgr.wait_allocation_ready(a3);
    assert(a3.cached_prefix_len == 317);
    assert(st_be->read_state_tag(a3.state.active_state_slot) == 0xAB);
    mgr.release_request("swa_p3", nullptr, false);

    // Verify stats expose decoupled SWA ring metadata
    auto st = mgr.stats();
    assert(st.swa_ring_decoupled == true);
    assert(st.swa_ring_stride == RING_STRIDE);

    // 3. Exact-checkpoint mode (`swa_ring_require_exact_ckpt = true`, DeepSeek-V4.1):
    //    An arbitrary mid-prefix split (no SWA checkpoint at or near split) MUST clamp to the deepest
    //    exact SWA checkpoint rather than rolling back into a zeroed SWA ring!
    {
        ModelCacheSpec exact_spec = spec;
        exact_spec.page_size = 64;
        exact_spec.swa_ring_require_exact_ckpt = true;
        auto kv_be2 = std::make_shared<MockKVTransferBackend>(1024, 64);
        auto st_be2 = std::make_shared<MockStateTransferBackend>(16, 256);
        PagedKVCacheManager emgr(1024, true, exact_spec,
                                 /*cpu_kv_bytes=*/64 * 512, kv_be2,
                                 HiCacheWritePolicy::WriteThrough, /*threshold=*/1,
                                 /*gpu_state_slots=*/8, /*cpu_state_bytes=*/256 * 16, st_be2);
        std::vector<int32_t> ep1(317);
        for (int i = 0; i < 317; ++i) ep1[i] = 40000 + i;
        auto ea1 = emgr.allocate_hybrid_for_request("ex_1", ep1, 16);
        assert(ea1.cached_prefix_len == 0);
        st_be2->write_state_tag(ea1.state.active_state_slot, 0x5A);
        assert(emgr.checkpoint_request_state("ex_1", ep1, 128));
        st_be2->write_state_tag(ea1.state.active_state_slot, 0x7B);
        assert(emgr.checkpoint_request_state("ex_1", ep1, 317));
        emgr.release_request("ex_1", &ep1, true);
        emgr.flush_async_offloads();

        // Exact non-page-aligned turn continuation (317 % 64 != 0) MUST hit full 317 with host RAM cache enabled!
        std::vector<int32_t> ep1_next = ep1;
        for (int i = 0; i < 25; ++i) ep1_next.push_back(65000 + i);
        auto ea1b = emgr.allocate_hybrid_for_request("ex_1b", ep1_next, 16);
        emgr.wait_allocation_ready(ea1b);
        assert(ea1b.cached_prefix_len == 317);
        assert(ea1b.state.matched_prefix_len == 317);
        assert(st_be2->read_state_tag(ea1b.state.active_state_slot) == 0x7B);
        emgr.release_request("ex_1b", nullptr, false);

        // Diverge at token 260 (between checkpoints 128 and 317): must clamp to exact checkpoint 128 (tag 0x5A)!
        std::vector<int32_t> ep2(ep1.begin(), ep1.begin() + 260);
        for (int i = 0; i < 30; ++i) ep2.push_back(70000 + i);
        auto ea2 = emgr.allocate_hybrid_for_request("ex_2", ep2, 16);
        emgr.wait_allocation_ready(ea2);
        assert(ea2.cached_prefix_len == 128);
        assert(ea2.state.matched_prefix_len == 128);
        assert(st_be2->read_state_tag(ea2.state.active_state_slot) == 0x5A);
        emgr.release_request("ex_2", nullptr, false);

        // Diverge at token 90 (before first checkpoint 128): must clamp to 0 (no approximate fallback)!
        std::vector<int32_t> ep3(ep1.begin(), ep1.begin() + 90);
        for (int i = 0; i < 20; ++i) ep3.push_back(80000 + i);
        auto ea3 = emgr.allocate_hybrid_for_request("ex_3", ep3, 16);
        emgr.wait_allocation_ready(ea3);
        assert(ea3.cached_prefix_len == 0);
        assert(ea3.state.matched_prefix_len == 0);
        emgr.release_request("ex_3", nullptr, false);

        // Content-hashed multimodal keys (negative sentinels < 0) hit on identical image & miss on different image!
        std::vector<int32_t> mm_a = {10, 20, -11111, -22222, -33333, 30, 40, 50};
        auto ma1 = emgr.allocate_hybrid_for_request("mm_1", mm_a, 16);
        assert(ma1.cached_prefix_len == 0);
        st_be2->write_state_tag(ma1.state.active_state_slot, 0xC3);
        assert(emgr.checkpoint_request_state("mm_1", mm_a, static_cast<int>(mm_a.size())));
        emgr.release_request("mm_1", &mm_a, true);

        // Turn 2 with same image + follow-up text -> exact hit on full mm_a (8 tokens, tag 0xC3)!
        std::vector<int32_t> mm_a2 = mm_a;
        mm_a2.push_back(60); mm_a2.push_back(70);
        auto ma2 = emgr.allocate_hybrid_for_request("mm_2", mm_a2, 16);
        emgr.wait_allocation_ready(ma2);
        assert(ma2.cached_prefix_len == 8);
        assert(st_be2->read_state_tag(ma2.state.active_state_slot) == 0xC3);
        emgr.release_request("mm_2", nullptr, false);

        // Turn 2 with DIFFERENT image at same positions -> diverges at token 2 (0 hit because no ckpt at 2)!
        std::vector<int32_t> mm_b = {10, 20, -99991, -99992, -99993, 30, 40, 50, 60};
        auto mb1 = emgr.allocate_hybrid_for_request("mm_3", mm_b, 16);
        emgr.wait_allocation_ready(mb1);
        assert(mb1.cached_prefix_len == 0);
        emgr.release_request("mm_3", nullptr, false);
    }

    std::printf("  [PASS] test_swa_ring_wraparound_and_prefix_cache (wraparound, COW ring isolation, exact non-aligned prefix hit, exact-ckpt SWA clamp, multimodal sentinel keys)\n");
}

void test_tokenizer_and_media() {
    auto png = make_test_png(96, 64, 220, 30, 30);
    std::string img_uri = "data:image/png;base64," + media::base64_encode(png.data(), png.size());
    media::VisualPreprocessConfig vcfg;
    auto vis = media::preprocess_image(img_uri, vcfg);
    assert(vis.num_tokens > 0 && vis.grid_t == 1);

    auto wav = make_test_wav(16000, 8000);
    auto aud = media::preprocess_audio_bytes(wav, media::AudioPreprocessConfig{});
    assert(aud.mel_frames > 40 && aud.num_tokens > 0);

    std::string tok_file = "/root/furnace-test/models/MiMo-V2.6-Flash-RL/tokenizer.json";
    if (std::filesystem::exists(tok_file)) {
        BpeTokenizer tok;
        tok.load_from_file(tok_file);
        auto ids = tok.encode("The capital of France is");
        std::vector<int32_t> expected = {785, 6722, 315, 9625, 374};
        assert(ids == expected);
        assert(tok.decode(ids) == "The capital of France is");
        auto sp_ids = tok.encode("<|im_start|>user\nHello!<|im_end|>");
        assert(sp_ids.front() == 151644 && sp_ids.back() == 151645);
        std::printf("  [PASS] test_tokenizer_and_media (exact MiMo BPE ID match [785,6722,315,9625,374]!)\n");
    } else {
        std::printf("  [PASS] test_tokenizer_and_media (media only)\n");
    }
    std::string dsv_tok_file = "/root/furnace-test/models/DeepSeek-V4.1-Flash-1017/tokenizer.json";
    if (std::filesystem::exists(dsv_tok_file)) {
        BpeTokenizer dtok;
        dtok.load_from_file(dsv_tok_file);
        // Verify exact special/added token splitting (longest-match + mixed DSML/User/Assistant/think tags)
        // AND verify O(N) throughput on a 250-turn ~800KB multi-turn agentic transcript (~1,750 special tokens).
        std::string turn =
            "<\xef\xbd\x9cUser\xef\xbd\x9c>Read file src/foo.cpp\n"
            "int x = compute_value(a, b, c);\n"
            "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think>Checking.</think>"
            "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls><\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke name=\"read\">"
            "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke></\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>"
            "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
        auto single = dtok.encode(turn);
        assert(!single.empty() && single.front() == 128803 && single.back() == 1);
        assert(dtok.decode(single, /*skip_special_tokens=*/false) == turn);
        std::string big = "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
        big.reserve(turn.size() * 250 + 64);
        for (int i = 0; i < 250; ++i) big += turn;
        auto t0 = std::chrono::steady_clock::now();
        auto big_ids = dtok.encode(big);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        assert(big_ids.size() == 1 + single.size() * 250);
        assert(ms < 1000.0);  // Was ~25,700 ms before O(N) trie; now < 100 ms!
        std::printf("  [PASS] test_tokenizer_dsv41_fast_trie (%zu tokens, 250 turns in %.1f ms)\n", big_ids.size(), ms);
    }
}

void test_async_sse_concurrency() {
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    constexpr int count = 256;
    auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };

    // Prefill emits one token. Withhold EOS until every client has received it,
    // but let the scheduler keep admitting requests and processing disconnects.
    class GatedModel final : public ModelPackage {
    public:
        std::atomic<bool> finish{false};
        std::string model_type() const override { return "sse-test"; }
        std::string hf_architecture() const override { return "SseTest"; }
        int vocab_size() const override { return 2; }
        const std::unordered_set<int32_t>& eos_token_ids() const override {
            static const std::unordered_set<int32_t> eos{0};
            return eos;
        }
        int num_layers() const override { return 1; }
        int hidden_size() const override { return 1; }
        int max_position_embeddings() const override { return 64; }
        ModelTopologySpec topology_spec() const override { return {}; }
        EngineCapabilities capabilities() const override { return {}; }
        ModelCacheSpec cache_spec() const override { return {}; }
        void load() override {}
        std::string default_reasoning_parser() const override { return "none"; }
        std::string default_tool_call_parser() const override { return "none"; }
        std::vector<int32_t> encode_text(std::string_view s) const override {
            return std::vector<int32_t>(s.size(), 1);
        }
        std::string decode_tokens(const std::vector<int32_t>& ids, bool) const override {
            return std::string(ids.size(), 'x');
        }
        PreparedInputs prepare_chat_inputs(const Json&, const Json&, bool, bool) const override {
            PreparedInputs p;
            p.prompt_token_ids = {1};
            return p;
        }
        StepOutput prefill_chunk(GenerationRequest&, int, int, bool last, bool) override {
            StepOutput o;
            if (last) o.next_token_ids = {1};
            return o;
        }
        std::unordered_map<std::string, StepOutput> decode_step(
            const std::vector<GenerationRequest*>& reqs) override {
            if (!finish.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                return {};
            }
            std::unordered_map<std::string, StepOutput> out;
            out.reserve(reqs.size());
            for (auto* req : reqs) out[req->request_id].next_token_ids = {0};
            return out;
        }
    } model;

    LaminarConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.served_model_name = model.model_type();
    cfg.http_threads = 4;
    cfg.max_num_seqs = count;
    cfg.max_seq_len = 64;
    cfg.kv_pool_tokens = count * cfg.max_seq_len;
    cfg.enable_prefix_cache = false;
    cfg.cpu_kv_cache_mb = cfg.cpu_state_cache_mb = 0;
    cfg.log_stats_interval_s = 0;
    LaminarScheduler sched(cfg, model);
    sched.start();
    HttpServer server(cfg, model, sched);
    const int port = server.start_async();
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));

    struct Client {
        int fd = -1;
        std::string response;
        Clock::time_point sent;
        ~Client() { if (fd >= 0) ::close(fd); }
    };
    auto connect_client = [&](Client& c) {
        c.fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        require(c.fd >= 0, "SSE client socket failed");
        timeval timeout{10, 0};
        require(::setsockopt(c.fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0 &&
                ::setsockopt(c.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0,
                "SSE client socket timeout setup failed");
        require(::connect(c.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0,
                "SSE client connect failed");
    };
    auto send_request = [&](Client& c, std::string_view request) {
        c.sent = Clock::now();
        while (!request.empty()) {
            const auto n = ::send(c.fd, request.data(), request.size(), MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "SSE client send failed");
            request.remove_prefix(static_cast<size_t>(n));
        }
    };

    const std::string body = R"({"messages":[{"role":"user","content":"x"}],"max_tokens":2,"stream":true})";
    const std::string request = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
        "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    std::array<Client, count> clients;
    for (auto& c : clients) connect_client(c);
    for (auto& c : clients) send_request(c, request);

    std::array<double, count> ttft_ms{};
    auto receive_all = [&](std::string_view marker, bool first_token) {
        std::array<pollfd, count> fds{};
        size_t pending = 0;
        for (size_t i = 0; i < count; ++i) {
            fds[i] = {clients[i].fd, POLLIN, 0};
            if (fds[i].fd >= 0) ++pending;
        }
        const auto deadline = Clock::now() + 10s;
        while (pending) {
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
            require(left > 0, "SSE clients starved waiting for stream progress");
            const auto n = ::poll(fds.data(), fds.size(), static_cast<int>(left));
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "SSE client poll failed or stream progress timed out");
            for (size_t i = 0; i < count; ++i) {
                if (!fds[i].revents) continue;
                char buf[4096];
                const auto nr = ::recv(fds[i].fd, buf, sizeof(buf), MSG_DONTWAIT);
                if (nr < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
                require(nr > 0, "SSE stream closed before expected event");
                auto& c = clients[i];
                c.response.append(buf, static_cast<size_t>(nr));
                if (c.response.find(marker) == std::string::npos) continue;
                if (first_token) {
                    require(c.response.starts_with("HTTP/1.1 200 ") &&
                            c.response.find("text/event-stream") != std::string::npos &&
                            c.response.find("data: {") != std::string::npos, "expected HTTP 200 SSE event");
                    ttft_ms[i] = std::chrono::duration<double, std::milli>(Clock::now() - c.sent).count();
                }
                fds[i].fd = -1;
                --pending;
            }
        }
    };
    receive_all(R"("content":"x")", true);

    // A fresh control request must be serviceable while all 256 live streams await EOS.
    Client probe;
    connect_client(probe);
    send_request(probe, "GET /v1/loads HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    char buf[4096];
    for (;;) {
        const auto n = ::recv(probe.fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        require(n >= 0, "/v1/loads starved behind SSE streams");
        if (!n) break;
        probe.response.append(buf, static_cast<size_t>(n));
    }
    const auto probe_ms = std::chrono::duration<double, std::milli>(Clock::now() - probe.sent).count();
    const auto split = probe.response.find("\r\n\r\n");
    require(probe.response.starts_with("HTTP/1.1 200 ") && split != std::string::npos, "invalid /v1/loads response");
    const Json loads = Json::parse(probe.response.substr(split + 4));
    require(loads.at("http_workers").as_int() == 4 && loads.at("num_running_reqs").as_int() == count,
            "expected 256 overlapping generations on four reactors");

    // No further tokens are produced and no request has a deadline: only a detected
    // disconnect can make the scheduler account for this abort.
    const auto disconnect = Clock::now();
    ::close(std::exchange(clients.back().fd, -1));
    while (sched.snapshot_metrics().at("requests_aborted").as_int() == 0) {
        require(Clock::now() - disconnect < 5s, "disconnected SSE generation was not aborted");
        std::this_thread::sleep_for(1ms);
    }
    const auto abort_ms = std::chrono::duration<double, std::milli>(Clock::now() - disconnect).count();
    const auto release = Clock::now();
    model.finish.store(true);
    receive_all("data: [DONE]", false);
    const auto drain_ms = std::chrono::duration<double, std::milli>(Clock::now() - release).count();
    const auto metrics = sched.snapshot_metrics();
    require(metrics.at("requests_completed").as_int() == count - 1 &&
            metrics.at("requests_aborted").as_int() == 1, "unexpected SSE completion or abort count");
    server.stop();
    sched.stop();
    std::sort(ttft_ms.begin(), ttft_ms.end());
    std::printf("  [PASS] test_async_sse_concurrency: 256 live streams / 4 reactors, 255 completed, 1 aborted; "
                "client TTFT p50/p99/max %.2f/%.2f/%.2f ms, loads %.2f ms, abort %.2f ms, EOS-to-last-DONE %.2f ms\n",
                ttft_ms[count / 2 - 1], ttft_ms[(99 * count + 99) / 100 - 1], ttft_ms.back(), probe_ms, abort_ms, drain_ms);
}

void test_http_server_e2e() {
    std::string script =
        "<think>Check Paris weather.</think>\n"
        "On it. "
        "<tool_call><function=get_weather><parameter=city>Paris</parameter><parameter=days>2</parameter></function></tool_call>";
    LaminarConfig cfg;
    cfg.served_model_name = "mimo-cpp-test";
    cfg.host = "127.0.0.1";
    cfg.port = 0;  // ephemeral port
    cfg.kv_pool_tokens = 2048;

    ScriptedModel model(script);
    LaminarScheduler sched(cfg, model);
    sched.start();
    HttpServer srv(cfg, model, sched);
    int port = srv.start_async();

    // 1. /health (Connection: close for EOF-reading test client)
    std::string h = http_request(port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(h.find("200 OK") != std::string::npos);
    assert(h.find("mimo-cpp-test") != std::string::npos);

    // 2. Non-streaming /v1/chat/completions
    std::string body = R"({"model":"mimo-cpp-test","messages":[{"role":"user","content":"Weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}],"stream":false})";
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    std::string resp = http_request(port, req);
    size_t jpos = resp.find("\r\n\r\n");
    assert(jpos != std::string::npos);
    Json j = Json::parse(resp.substr(jpos + 4));
    assert(j.at("choices")[0].at("finish_reason").as_string() == "tool_calls");
    assert(j.at("choices")[0].at("message").at("reasoning_content").as_string() == "Check Paris weather.");
    assert(j.at("choices")[0].at("message").at("content").as_string() == "On it. ");
    assert(j.at("choices")[0].at("message").at("tool_calls")[0].at("function").at("name").as_string() == "get_weather");

    // 3. Streaming SSE /v1/chat/completions WITHOUT stream_options: must ALWAYS emit OpenAI usage chunk + merge rapid tokens (<=100Hz)!
    std::string sbody = R"({"model":"mimo-cpp-test","messages":[{"role":"user","content":"Weather?"}],"stream":true})";
    std::string sreq = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(sbody.size()) + "\r\n\r\n" + sbody;
    std::string sresp = http_request(port, sreq);
    assert(sresp.find("text/event-stream") != std::string::npos);
    assert(sresp.find("reasoning_content") != std::string::npos);
    assert(sresp.find("data: [DONE]") != std::string::npos);
    // Parse all SSE JSON events to verify merged content, standard OpenAI usage chunk, and <=100Hz coalescing:
    {
        std::vector<Json> evs;
        size_t pos = 0;
        while ((pos = sresp.find("data: ", pos)) != std::string::npos) {
            pos += 6;
            size_t eol = sresp.find('\n', pos);
            std::string line = (eol == std::string::npos) ? sresp.substr(pos) : sresp.substr(pos, eol - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "[DONE]") break;
            evs.push_back(Json::parse(line));
        }
        assert(evs.size() >= 2);
        // ScriptedModel emits ~125 tokens in <5ms -> 100Hz coalescing MUST merge them into <=3 content chunks!
        assert(evs.size() <= 5);
        std::string merged_r, merged_c;
        for (size_t i = 0; i + 1 < evs.size(); ++i) {
            assert(evs[i].contains("usage") && evs[i].at("usage").is_null());
            const auto& dlt = evs[i].at("choices")[0].at("delta");
            if (dlt.contains("reasoning_content") && dlt.at("reasoning_content").is_string()) merged_r += dlt.at("reasoning_content").as_string();
            if (dlt.contains("content") && dlt.at("content").is_string()) merged_c += dlt.at("content").as_string();
        }
        assert(merged_r == "Check Paris weather.");
        assert(merged_c == "On it. ");
        // Final event right before [DONE] MUST be standard OpenAI usage chunk (choices: [], usage: {...})
        const auto& uev = evs.back();
        assert(uev.at("choices").is_array() && uev.at("choices").empty());
        assert(uev.at("usage").is_object());
        assert(uev.at("usage").at("prompt_tokens").as_int() > 0);
        assert(uev.at("usage").at("completion_tokens").as_int() > 0);
        assert(uev.at("usage").at("total_tokens").as_int() ==
               uev.at("usage").at("prompt_tokens").as_int() + uev.at("usage").at("completion_tokens").as_int());
        assert(uev.at("usage").at("prompt_tokens_details").at("cached_tokens").as_int() >= 0);
    }
    // 3b. Omitted max_tokens must default to remaining context window (not truncate at 1024!)
    {
        LaminarConfig c2;
        c2.served_model_name = "mimo-long-test";
        c2.host = "127.0.0.1";
        c2.port = 0;
        c2.max_seq_len = 2048;
        c2.kv_pool_tokens = 2048;
        std::string long_script(1300, 'a');
        ScriptedModel m2(long_script);
        LaminarScheduler s2(c2, m2);
        s2.start();
        HttpServer h2(c2, m2, s2);
        int p2 = h2.start_async();
        std::string lbody = R"({"model":"mimo-long-test","messages":[{"role":"user","content":"go"}],"stream":false})";
        std::string lreq = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(lbody.size()) + "\r\n\r\n" + lbody;
        std::string lresp = http_request(p2, lreq);
        size_t lp = lresp.find("\r\n\r\n");
        assert(lp != std::string::npos);
        Json lj = Json::parse(lresp.substr(lp + 4));
        assert(lj.at("choices")[0].at("finish_reason").as_string() == "stop");
        assert(lj.at("usage").at("completion_tokens").as_int() == 1300);
        h2.stop();
        s2.stop();
    }
    // 3c. Per-server --reasoning-parser / --tool-call-parser overrides supersede ModelPackage defaults
    {
        LaminarConfig c3;
        c3.served_model_name = "mimo-override-test";
        c3.host = "127.0.0.1";
        c3.port = 0;
        c3.kv_pool_tokens = 2048;
        c3.reasoning_parser = "none";
        c3.tool_call_parser = "hermes";
        ScriptedModel m3(R"(<think>raw</think> <tool_call>{"name":"get_weather","arguments":{"city":"Rome"}}</tool_call>)");
        LaminarScheduler s3(c3, m3);
        s3.start();
        HttpServer h3(c3, m3, s3);
        int p3 = h3.start_async();
        std::string mresp = http_request(p3, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        Json mj = Json::parse(mresp.substr(mresp.find("\r\n\r\n") + 4));
        assert(mj.at("data")[0].at("parsers").at("reasoning").as_string() == "none");
        assert(mj.at("data")[0].at("parsers").at("tool_call").as_string() == "hermes");
        assert(mj.at("data")[0].at("capabilities").at("reasoning").as_bool() == false);
        assert(mj.at("data")[0].at("capabilities").at("tool_calling").as_bool() == true);

        std::string obody = R"({"model":"mimo-override-test","messages":[{"role":"user","content":"go"}],"stream":false})";
        std::string oreq = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(obody.size()) + "\r\n\r\n" + obody;
        std::string oresp = http_request(p3, oreq);
        Json oj = Json::parse(oresp.substr(oresp.find("\r\n\r\n") + 4));
        assert(oj.at("choices")[0].at("finish_reason").as_string() == "tool_calls");
        assert(oj.at("choices")[0].at("message").at("content").as_string() == "<think>raw</think> ");
        assert(oj.at("choices")[0].at("message").at("tool_calls")[0].at("function").at("name").as_string() == "get_weather");
        h3.stop();
        s3.stop();
    }
    std::string tbody = R"({"messages":[{"role":"user","content":"hi"}]})";
    std::string treq = "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(tbody.size()) + "\r\n\r\n" + tbody;
    std::string tresp = http_request(port, treq);
    assert(tresp.find("200 OK") != std::string::npos && tresp.find("\"tokens\"") != std::string::npos);

    std::string bad_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: 4\r\n\r\n{bad";
    std::string bad_resp = http_request(port, bad_req);
    assert(bad_resp.find("400 Bad Request") != std::string::npos);

    // 5. /metrics & /v1/metrics.json (verifying Furnace HiCache telemetry present!)
    std::string m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(m.find("laminar_requests_completed 2") != std::string::npos);
    std::string mj = http_request(port, "GET /v1/metrics.json HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(mj.find("200 OK") != std::string::npos && mj.find("\"write_policy\"") != std::string::npos);

    srv.stop();
    sched.stop();
    std::printf("  [PASS] test_http_server_e2e (health, chat JSON, reasoning, tools, SSE, /tokenize, 400 validation, metrics)\n");
}

using PromLabels = std::map<std::string, std::string>;

struct PromSeries {
    std::vector<double> bounds, counts;
    double value = -1, sum = -1, count = -1;
};

struct PromFamily {
    std::string help, type;
    std::map<PromLabels, PromSeries> series;
};

// Parse the wire format, not a scheduler snapshot: label order is immaterial, but
// escaping, distinct series and cumulative bucket order are part of the contract.
std::map<std::string, PromFamily> parse_prometheus_scrape(const std::string& body) {
    const std::regex metadata(R"(# (HELP|TYPE) ([a-zA-Z_:][a-zA-Z0-9_:]*) (.+))");
    const std::regex sample(R"(([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?[ \t]+([^ \t]+))");
    const std::regex label(R"prom(([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\["\\n])*)"(,|$))prom");
    const auto number = [](const std::string& s) {
        double v;
        const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        if (ec != std::errc{} || p != s.data() + s.size() || !std::isfinite(v))
            throw std::runtime_error("Invalid finite Prometheus number: " + s);
        return v;
    };
    std::map<std::string, PromFamily> families;
    assert(!body.empty() && body.back() == '\n');
    std::istringstream input(body);
    for (std::string line; std::getline(input, line);) {
        std::smatch m;
        if (std::regex_match(line, m, metadata)) {
            auto& family = families[m[2].str()];
            auto& field = m[1] == "HELP" ? family.help : family.type;
            assert(field.empty() && family.series.empty());
            field = m[3].str();
            continue;
        }
        if (!std::regex_match(line, m, sample))
            throw std::runtime_error("Invalid Prometheus sample: " + line);
        std::string name = m[1].str();
        const std::string label_text = m[2].str();
        const double value = number(m[3].str());
        assert(value >= 0);  // All families in this workload are non-negative.
        PromLabels labels;
        auto pos = label_text.cbegin();
        while (pos != label_text.cend()) {
            std::smatch kv;
            if (!std::regex_search(pos, label_text.cend(), kv, label, std::regex_constants::match_continuous))
                throw std::runtime_error("Invalid Prometheus labels: " + line);
            if (!labels.emplace(kv[1].str(), kv[2].str()).second)
                throw std::runtime_error("Duplicate Prometheus label: " + line);
            pos = kv[0].second;
        }
        assert(!label_text.ends_with(','));
        std::string part;
        if (!families.contains(name)) {
            const auto split = name.rfind('_');
            assert(split != std::string::npos);
            part = name.substr(split + 1);
            name.erase(split);
        }
        auto& family = families.at(name);
        assert(!family.help.empty() && !family.type.empty());
        if (family.type == "histogram") {
            if (part == "bucket") {
                const auto le = labels.at("le");
                labels.erase("le");
                auto& h = family.series[labels];
                double bound = le == "+Inf" ? std::numeric_limits<double>::infinity() : number(le);
                assert(h.bounds.empty() || bound > h.bounds.back());
                assert(h.counts.empty() || value >= h.counts.back());
                assert(value == std::floor(value));
                h.bounds.push_back(bound);
                h.counts.push_back(value);
            } else {
                assert(!labels.contains("le") && (part == "sum" || part == "count"));
                auto& h = family.series[labels];
                auto& field = part == "sum" ? h.sum : h.count;
                assert(field == -1);
                field = value;
            }
        } else {
            assert(part.empty() && (family.type == "counter" || family.type == "gauge"));
            auto& series = family.series[labels];
            assert(series.value == -1);
            series.value = value;
        }
    }
    for (const auto& [name, f] : families) {
        assert(!f.help.empty() && !f.type.empty() && !f.series.empty());
        if (f.type == "histogram") {
            for (const auto& [labels, h] : f.series) {
                assert(h.bounds.size() > 1 && std::isinf(h.bounds.back()));
                assert(h.sum >= 0 && h.counts.back() == h.count);
            }
        }
    }
    return families;
}

void test_sglang_prometheus_metrics() {
    LaminarConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.http_threads = 2;
    cfg.served_model_name = "metric \"model\"\\name\nv1";
    cfg.log_stats_interval_s = 0;
    cfg.kv_pool_tokens = 1024;
    cfg.max_seq_len = 512;
    cfg.enable_prefix_cache = true;
    cfg.cpu_kv_cache_mb = 0;
    cfg.enable_speculative = false;
    cfg.reasoning_parser = "none";
    // Four tokens per decode step tests ITL weighting; the last streaming step accepts only three.
    ScriptedModel model(std::string(101, 'x'), /*step_ms=*/2, /*decode_width=*/4);
    LaminarScheduler sched(cfg, model);
    sched.start();
    HttpServer server(cfg, model, sched);
    const int port = server.start_async();
    auto request = [&](const std::string& route, const std::string& payload = "") {
        const std::string raw = route + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n" +
            (payload.empty() ? "" : "Content-Type: application/json\r\nContent-Length: " +
                                     std::to_string(payload.size()) + "\r\n") + "\r\n" + payload;
        const auto response = http_request(port, raw);
        const auto split = response.find("\r\n\r\n");
        assert(split != std::string::npos);
        return std::pair{response.substr(0, split), response.substr(split + 4)};
    };
    const bool grammar = GrammarEngine::available();
    const auto chat = [&](int n, bool stream, bool constrained) {
        Json j = Json::parse(R"({"messages":[{"role":"user","content":"same prefix"}]})");
        j["max_tokens"] = n;
        j["stream"] = stream;
        if (constrained) j["guided_choice"] = Json::parse(R"(["x"])");
        auto [headers, body] = request("POST /v1/chat/completions", j.dump());
        assert(headers.starts_with("HTTP/1.1 200 "));
        if (!stream) {
            const auto result = Json::parse(body);
            assert(result.at("choices")[0].at("message").at("content").as_string() == std::string(n, 'x'));
            return result.at("usage");
        }
        assert(headers.find("text/event-stream") != std::string::npos);
        const auto done = body.find("data: [DONE]");
        assert(done != std::string::npos && done > 0);
        const auto event = body.rfind("data: ", done - 1);
        assert(event != std::string::npos);
        return Json::parse(body.substr(event + 6, body.find('\n', event) - event - 6)).at("usage");
    };
    const Json cold = chat(101, false, false);
    const Json repeat = chat(100, true, false);
    const Json single = chat(1, false, grammar);
    const auto cached = [](const Json& u) { return u.at("prompt_tokens_details").at("cached_tokens").as_int(); };
    assert(cold.at("completion_tokens").as_int() == 101 && cached(cold) == 0);
    assert(repeat.at("completion_tokens").as_int() == 100 && cached(repeat) > 0);
    assert(single.at("completion_tokens").as_int() == 1 && cached(single) == cached(repeat));
    const double prompt = cold.at("prompt_tokens").as_int();
    assert(prompt == 5 && repeat.at("prompt_tokens").as_int() == prompt && single.at("prompt_tokens").as_int() == prompt);
    const double hits = cached(repeat) + cached(single);
    const auto invalid = request("POST /v1/chat/completions", "{bad");
    assert(invalid.first.starts_with("HTTP/1.1 400 "));
    auto [load_headers, load_body] = request("GET /v1/loads");
    assert(load_headers.starts_with("HTTP/1.1 200 "));
    const Json loads = Json::parse(load_body);
    auto [headers, body] = request("GET /metrics");
    assert(headers.starts_with("HTTP/1.1 200 "));
    assert(headers.find("Content-Type: text/plain; version=0.0.4; charset=utf-8") != std::string::npos);
    const auto families = parse_prometheus_scrape(body);

    // Raw wire label values: all three escapes must survive in the same label.
    const PromLabels tok{{"model_name", R"(metric \"model\"\\name\nv1)"}, {"engine_type", "unified"}};
    auto with = [](PromLabels labels, std::string key, std::string val) {
        labels.emplace(std::move(key), std::move(val));
        return labels;
    };
    PromLabels rank = tok;
    rank.insert({{"tp_rank", "0"}, {"pp_rank", "0"}, {"moe_ep_rank", "0"}});
    const auto streaming = with(tok, "is_streaming", "true"), nonstream = with(tok, "is_streaming", "false");
    auto scalar = [&](const std::string& name, const char* type, const PromLabels& labels) {
        const auto& family = families.at(name);
        assert(family.type == type);
        return family.series.at(labels).value;
    };
    auto gauge = [&](const std::string& name) { return scalar("sglang:" + name, "gauge", rank); };
    auto counter = [&](const std::string& name, const PromLabels& labels) {
        return scalar("sglang:" + name, "counter", labels);
    };
    for (const char* name : {"num_running_reqs", "num_queue_reqs", "num_grammar_queue_reqs", "decode_sum_seq_lens",
                             "num_retracted_reqs", "num_paused_reqs", "utilization", "spec_accept_rate",
                             "spec_accept_length", "spec_num_steps", "spec_num_draft_tokens", "is_cuda_graph"})
        assert(gauge(name) == 0);
    assert(gauge("gen_throughput") > 0);  // Logging is disabled; this is generation, not a log-interval statistic.
    assert(gauge("context_len") == cfg.max_seq_len && gauge("page_size") == cfg.kv_page_size);
    assert(gauge("max_total_num_tokens") == loads.at("kv_total_slots").as_int());
    assert(gauge("num_pages") == std::floor(gauge("max_total_num_tokens") / gauge("page_size")));
    assert(gauge("kv_available_tokens") == loads.at("kv_free_slots").as_int());
    assert(gauge("kv_used_tokens") == loads.at("kv_active_slots").as_int() && gauge("kv_used_tokens") == 0);
    assert(gauge("token_usage") == loads.at("kv_cache_utilization").as_double());
    assert(gauge("kv_evictable_tokens") == scalar("laminar_kv_evictable_slots", "gauge", {}));
    assert(gauge("num_used_tokens") == gauge("kv_evictable_tokens") && gauge("num_used_tokens") > 0);
    assert(gauge("cache_hit_rate") > 0 && gauge("cache_hit_rate") <= 1);
    assert(std::abs(gauge("cache_hit_rate") - scalar("laminar_kv_prefix_hit_rate", "gauge", {})) < 1e-6);
    for (const char* name : {"hicache_host_used_tokens", "hicache_host_total_tokens", "hicache_host_used_bytes",
                             "hicache_host_total_bytes"})
        assert(!families.contains(std::string("sglang:") + name));

    assert(counter("num_requests_total", streaming) == 1 && counter("num_requests_total", nonstream) == 2);
    assert(counter("prompt_tokens_total", streaming) == prompt && counter("prompt_tokens_total", nonstream) == 2 * prompt);
    assert(counter("generation_tokens_total", streaming) == 100 && counter("generation_tokens_total", nonstream) == 102);
    assert(counter("cached_tokens_total", with(tok, "cache_source", "device")) == hits);
    assert(counter("cached_tokens_total", with(tok, "cache_source", "host")) == 0);
    assert(counter("num_so_requests_total", tok) == grammar && counter("num_grammar_total", rank) == grammar);
    assert(counter("num_aborted_requests_total", tok) == 0 && counter("spec_verify_calls_total", tok) == 0);
    assert(counter("num_retracted_requests_total", rank) == 0);
    assert(counter("scheduler_iterations_total", rank) > 0 && counter("scheduler_idle_seconds_total", rank) >= 0);
    assert(counter("realtime_tokens_total", with(rank, "mode", "prefill_compute")) == 3 * prompt - hits);
    assert(counter("realtime_tokens_total", with(rank, "mode", "prefill_cache")) == hits);
    assert(counter("realtime_tokens_total", with(rank, "mode", "decode")) == 202);
    assert(counter("prefill_effective_tokens_total", with(rank, "mode", "input")) == 3 * prompt - hits);
    assert(counter("prefill_effective_tokens_total", with(rank, "mode", "device_hit")) == hits);
    for (const char* mode : {"host_hit", "storage_hit"})
        assert(counter("prefill_effective_tokens_total", with(rank, "mode", mode)) == 0);
    assert(std::abs(counter("forward_execution_seconds_total", with(rank, "category", "extend")) - 3 * .002) < 1e-9);
    assert(std::abs(counter("forward_execution_seconds_total", with(rank, "category", "decode")) - 50 * .002) < 1e-9);
    const auto& http = families.at("sglang:http_requests_total");
    assert(http.type == "counter");
    auto responses = [&](const std::string& endpoint, const char* exact, const char* status_class) {
        double n = 0;
        for (const auto& [labels, series] : http.series)
            if (labels.at("model_name") == tok.at("model_name") && labels.at("endpoint") == endpoint &&
                (labels.at("status") == exact || labels.at("status") == status_class))
                n += series.value;
        return n;
    };
    assert(responses("/v1/chat/completions", "200", "2xx") == 3);
    assert(responses("/v1/chat/completions", "400", "4xx") == 1);
    assert(responses("/v1/loads", "200", "2xx") == 1);

    const std::vector<double> ttft{.005,.01,.025,.05,.1,.2,.4,.6,.8,1,2,4,6,8,10,20,40,60,80,100,200,400};
    const std::vector<double> itl{.002,.004,.006,.008,.01,.015,.02,.025,.03,.035,.04,.06,.08,.1,.2,.4,.6,.8,1,2,4,6,8};
    const std::vector<double> e2e{.1,.2,.4,.6,.8,1,2,4,6,8,10,20,40,60,80,100,200,400,600,1200,1800,2400};
    const std::vector<double> tokens{100,300,500,700,1000,1500,2000,3000,4000,6000,8000,10000,15000,20000,30000,
                                     40000,60000,80000,100000,200000};
    auto histogram = [&](const std::string& name, const PromLabels& labels, const std::vector<double>& bounds,
                         double count) -> const PromSeries& {
        const auto& family = families.at("sglang:" + name);
        assert(family.type == "histogram");
        const auto& h = family.series.at(labels);
        assert(h.count == count && h.bounds.size() == bounds.size() + 1);
        assert(std::equal(bounds.begin(), bounds.end(), h.bounds.begin()));
        return h;
    };
    for (const auto& labels : {streaming, nonstream}) {
        const double n = labels == streaming ? 1 : 2;
        assert(histogram("time_to_first_token_seconds", labels, ttft, n).sum > 0);
        assert(histogram("e2e_request_latency_seconds", labels, e2e, n).sum > 0);
        assert(histogram("request_time_per_output_token_seconds", labels, itl, 1).sum > 0);
    }
    assert(histogram("inter_token_latency_seconds", tok, itl, 199).sum > 0);
    assert(histogram("queue_time_seconds", rank, {0,.001,.005,.01,.05,.1,.2,.5,1,2,5,10,30,60,120,300,600}, 3).sum > 0);
    assert(histogram("get_loads_duration_seconds", tok, {.0001,.0005,.001,.005,.01,.05,.1,.5,1}, 1).sum > 0);
    const auto& compile = histogram("grammar_compilation_time_seconds", rank, {0,.01,.02,.05,.1,.2,.5,1,2,5,10,30}, grammar);
    assert(grammar ? compile.sum > 0 : compile.sum == 0);
    assert(histogram("prompt_tokens_histogram", tok, tokens, 3).sum == 3 * prompt);
    assert(histogram("uncached_prompt_tokens_histogram", tok, tokens, 3).sum == 3 * prompt - hits);
    const auto& generated = histogram("generation_tokens_histogram", tok, tokens, 3);
    assert(generated.sum == 202 && generated.counts[0] == 2 && generated.counts[1] == 3);

    assert(scalar("laminar_requests_completed", "counter", {}) == 3);
    assert(scalar("laminar_http_workers", "gauge", {}) == cfg.http_threads);
    assert(scalar("laminar_completion_tokens_total", "counter", {}) == generated.sum);
    const auto [legacy_headers, legacy_body] = request("GET /v1/metrics.json");
    assert(legacy_headers.starts_with("HTTP/1.1 200 "));
    const auto snapshot = Json::parse(legacy_body).at("scheduler");
    for (const auto& [key, family] : {std::pair{"ttft_ms_hist", "laminar_time_to_first_token_ms"},
                                      {"itl_ms_hist", "laminar_inter_token_latency_ms"},
                                      {"e2e_ms_hist", "laminar_e2e_request_latency_ms"}}) {
        const auto& h = snapshot.at(key);
        const auto& rendered = families.at(family).series.at({});
        assert(h.at("bounds_ms").size() == 12 && h.at("counts").size() == 13);
        assert(h.at("count").as_int() == rendered.count);
        for (size_t i = 0; i < 12; ++i) {
            assert(h.at("bounds_ms")[i].as_double() == rendered.bounds[i]);
            assert(h.at("counts")[i].as_int() == rendered.counts[i]);
        }
        assert(h.at("counts")[12].as_int() == rendered.count && h.at("sum_ms").as_double() >= 0);
    }
    // The legacy ITL histogram records one per-step mean in ms. SGLang weights that
    // mean by the three or four accepted tokens, reporting total gap time in seconds.
    const double legacy_itl_ms = snapshot.at("itl_ms_hist").at("sum_ms").as_double();
    const double weighted_itl_ms = 1000 * families.at("sglang:inter_token_latency_seconds").series.at(tok).sum;
    assert(snapshot.at("itl_ms_hist").at("count").as_int() == 50);
    assert(weighted_itl_ms >= legacy_itl_ms * 2.9999 && weighted_itl_ms <= legacy_itl_ms * 4.0001);
    const auto& e2e_family = families.at("sglang:e2e_request_latency_seconds");
    const double total_e2e_ms = 1000 * (e2e_family.series.at(streaming).sum + e2e_family.series.at(nonstream).sum);
    assert(std::abs(total_e2e_ms - snapshot.at("e2e_ms_hist").at("sum_ms").as_double()) <= total_e2e_ms * 1e-5);
    server.stop();
    sched.stop();
    std::printf("  [PASS] test_sglang_prometheus_metrics\n");
}

void test_dp4_ep4_config_and_kv_state_invariants() {
    // 1. Default config enables Dual-Topology DP4+EP4 hot-switch at bs >= 65
    LaminarConfig cfg;
    assert(cfg.enable_dp4_ep4 == true);
    assert(cfg.dp4_ep4_min_bs == 65);

    // 2. GenerationRequest starts unassigned with valid KV watermarks at 0
    GenerationRequest req;
    assert(req.dp_rank == -1);
    assert(req.tp4_kv_valid_len == 0);
    assert(req.dp4_kv_valid_len == 0);

    // 3. Verify scheduler invokes on_request_finished() before committing radix prefix cache
    class FinishHookModel final : public ModelPackage {
    public:
        FinishHookModel() { eos_.insert(0); }
        std::string model_type() const override { return "hook_test"; }
        std::string hf_architecture() const override { return "HookTestForCausalLM"; }
        int vocab_size() const override { return 256; }
        const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_; }
        int num_layers() const override { return 4; }
        int hidden_size() const override { return 256; }
        int max_position_embeddings() const override { return 4096; }
        ModelTopologySpec topology_spec() const override { return {{4, 8}, true, 16, true, ""}; }
        EngineCapabilities capabilities() const override { return EngineCapabilities{}; }
        ModelCacheSpec cache_spec() const override { return ModelCacheSpec{}; }
        void load() override {}
        std::string default_reasoning_parser() const override { return "think_tag"; }
        std::string default_tool_call_parser() const override { return "mimo_xml"; }
        std::vector<int32_t> encode_text(std::string_view text) const override {
            std::vector<int32_t> ids;
            for (unsigned char c : text) if (c != 0) ids.push_back(c);
            return ids;
        }
        std::string decode_tokens(const std::vector<int32_t>& ids, bool) const override {
            std::string s;
            for (int32_t id : ids) if (id > 0 && id < 256) s.push_back(static_cast<char>(id));
            return s;
        }
        PreparedInputs prepare_chat_inputs(const Json&, const Json&, bool, bool) const override { return {}; }
        StepOutput prefill_chunk(GenerationRequest& r, int, int chunk_end, bool is_last, bool) override {
            r.tp4_kv_valid_len = chunk_end;
            StepOutput o;
            if (is_last) { o.next_token_ids = {'O'}; o.accepted_count = 1; }
            return o;
        }
        std::unordered_map<std::string, StepOutput> decode_step(const std::vector<GenerationRequest*>& reqs) override {
            std::unordered_map<std::string, StepOutput> out;
            for (auto* r : reqs) {
                r->dp_rank = 2;
                r->dp4_kv_valid_len = r->total_len();
                StepOutput o;
                o.next_token_ids = {0};
                o.accepted_count = 1;
                out.emplace(r->request_id, std::move(o));
            }
            return out;
        }
        void on_request_finished(GenerationRequest& r) override {
            if (r.dp_rank >= 0 && r.tp4_kv_valid_len < r.dp4_kv_valid_len) {
                r.tp4_kv_valid_len = r.dp4_kv_valid_len;
                ++finish_syncs;
            }
        }
        int finish_syncs = 0;
    private:
        std::unordered_set<int32_t> eos_;
    };

    LaminarConfig scfg;
    scfg.kv_pool_tokens = 1024;
    scfg.max_num_seqs = 128;
    FinishHookModel fmodel;
    LaminarScheduler sched(scfg, fmodel);
    sched.start();
    auto greq = std::make_shared<GenerationRequest>();
    greq->request_id = "dp4-hook-1";
    greq->prompt_token_ids = {'h', 'i'};
    greq->sampling.max_tokens = 8;
    greq->parse_chat = false;
    std::atomic<bool> done{false};
    greq->on_delta = [&](const EngineOutputDelta&, bool is_done) { if (is_done) done.store(true); };
    sched.submit(greq);
    for (int i = 0; i < 200 && !done.load(); ++i) ::usleep(10000);
    assert(done.load());
    assert(fmodel.finish_syncs == 1);
    assert(greq->tp4_kv_valid_len == greq->dp4_kv_valid_len);
    sched.stop();
    std::printf("  [PASS] test_dp4_ep4_config_and_kv_state_invariants (config, KV watermarks, on_request_finished sync)\n");
}
void test_fused_fp8_ar_and_v17_abi() {
    // Verify C++ <-> HIP kernel struct ABI sizes and symbol availability for BOTH TP4/EP4 and TP8/EP8!
    static_assert(sizeof(mimo::PrefillArParams4) == 176);
    static_assert(sizeof(mimo::PrefillArParams8) == 208);
    static_assert(sizeof(mimo::V17MoeParams) == 232);
    static_assert(offsetof(mimo::PrefillArParams4, fused_op) == 108);
    static_assert(offsetof(mimo::PrefillArParams4, in_is_f16_x4) == 112);
    static_assert(offsetof(mimo::PrefillArParams4, out_fp8) == 120);
    static_assert(offsetof(mimo::PrefillArParams4, out_fp8_s) == 128);
    static_assert(offsetof(mimo::PrefillArParams4, routing_mode) == 136);
    static_assert(offsetof(mimo::PrefillArParams4, xcc_peer_map) == 140);
    static_assert(offsetof(mimo::PrefillArParams8, routing_mode) == 168);
    static_assert(offsetof(mimo::V17MoeParams, skip_quant_x) == 216);
    static_assert(offsetof(mimo::V17MoeParams, force_m_blk) == 220);
    static_assert(offsetof(mimo::V17MoeParams, yield_flag) == 224);
    static_assert(sizeof(mimo::Ep4Params4) == 464);
    static_assert(sizeof(mimo::Ep8Params8) == 816);
    static_assert(sizeof(mimo::Ep4FusedParams4) == 536);
    static_assert(sizeof(mimo::Ep8FusedParams8) == 888);
    static_assert(offsetof(mimo::Ep4FusedParams4, ep_xq_eo_out) == 464);
    static_assert(offsetof(mimo::Ep8FusedParams8, ep_xq_eo_out) == 816);
    namespace fs = std::filesystem;
    fs::path kdir = fs::path("build") / "kernels";
    fs::path mimo_kdir = kdir / "mimo_v2";
    if (!fs::exists(mimo_kdir / "liblaminar_prefill_ar.so")) mimo_kdir = kdir;
    if (fs::exists(mimo_kdir / "liblaminar_prefill_ar.so") && fs::exists(mimo_kdir / "liblaminar_tp4_moe.so")) {
        void* h_ar = dlopen((mimo_kdir / "liblaminar_prefill_ar.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        assert(h_ar != nullptr);
        auto fn_ar_sz = reinterpret_cast<int(*)()>(dlsym(h_ar, "mimo_prefill_ar_params_size"));
        assert(fn_ar_sz != nullptr);
        assert(fn_ar_sz() == static_cast<int>(sizeof(mimo::PrefillArParams4)));
        dlclose(h_ar);

        void* h_moe = dlopen((mimo_kdir / "liblaminar_tp4_moe.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        assert(h_moe != nullptr);
        auto fn_moe_sz = reinterpret_cast<int(*)()>(dlsym(h_moe, "mimo_moe_v17_params_size"));
        assert(fn_moe_sz != nullptr);
        assert(fn_moe_sz() == static_cast<int>(sizeof(mimo::V17MoeParams)));
        dlclose(h_moe);
    }
    if (fs::exists(mimo_kdir / "liblaminar_prefill_ar_tp8.so") && fs::exists(mimo_kdir / "liblaminar_tp8_moe.so")) {
        void* h_ar8 = dlopen((mimo_kdir / "liblaminar_prefill_ar_tp8.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        assert(h_ar8 != nullptr);
        auto fn_ar8_sz = reinterpret_cast<int(*)()>(dlsym(h_ar8, "mimo_prefill_ar_params_size"));
        assert(fn_ar8_sz != nullptr);
        assert(fn_ar8_sz() == static_cast<int>(sizeof(mimo::PrefillArParams8)));
        dlclose(h_ar8);

        void* h_moe8 = dlopen((mimo_kdir / "liblaminar_tp8_moe.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        assert(h_moe8 != nullptr);
        auto fn_moe8_sz = reinterpret_cast<int(*)()>(dlsym(h_moe8, "mimo_moe_v17_params_size"));
        assert(fn_moe8_sz != nullptr);
        assert(fn_moe8_sz() == static_cast<int>(sizeof(mimo::V17MoeParams)));
        dlclose(h_moe8);
    }
    for (const char* xg_so : {"liblaminar_xgmi.so", "liblaminar_xgmi_tp8.so"}) {
        if (fs::exists(kdir / xg_so)) {
            void* h_xg = dlopen((kdir / xg_so).c_str(), RTLD_NOW | RTLD_LOCAL);
            assert(h_xg != nullptr);
            assert(dlsym(h_xg, "ep4_xgmi_dispatch_fp8_eo") != nullptr);
            assert(dlsym(h_xg, "ep4_xgmi_combine_f16_fp8") != nullptr);
            dlclose(h_xg);
        }
    }
    std::printf("  [PASS] test_fused_fp8_ar_and_v17_abi (TP4: PrefillAr=176B/EpFused=536B, TP8: PrefillAr=208B/EpFused=888B, V17Moe=232B exact ABI match)\n");
}

void test_lam_binary_cache_format() {
    namespace fs = std::filesystem;
    fs::path tmp_dir = fs::temp_directory_path() / ("laminar_lam_test_" + std::to_string(::getpid()));
    fs::create_directories(tmp_dir);

    // 1. Build a 256B-aligned LamArenaLayout and synthetic arena payload (>2 MiB so multi-stride payload hashing is exercised!)
    rt::LamArenaLayout layout;
    const size_t idx_a = layout.add("embed_w", 1024 * 64 + 13);   // unaligned size -> next tensor must be 256B aligned
    const size_t idx_b = layout.add("L0.wq_p", 1024 * 1024 * 2);  // 2 MiB
    const size_t idx_c = layout.add("L47.w2_v14", 65536);
    const size_t arena_bytes = layout.total_bytes();
    assert((layout.entries()[idx_a].offset % rt::LAM_TENSOR_ALIGN) == 0);
    assert((layout.entries()[idx_b].offset % rt::LAM_TENSOR_ALIGN) == 0);
    assert((layout.entries()[idx_c].offset % rt::LAM_TENSOR_ALIGN) == 0);
    assert((arena_bytes % rt::LAM_TENSOR_ALIGN) == 0);
    assert(layout.entries()[idx_b].offset >= layout.entries()[idx_a].offset + layout.entries()[idx_a].nbytes);

    std::vector<uint8_t> src_arena(arena_bytes, 0);
    for (size_t i = 0; i < arena_bytes; ++i) {
        src_arena[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    }

    // Verify incremental chunked LamPayloadHasher matches one-shot compute_lam_payload_sample_hash bit-for-bit!
    const uint64_t oneshot_hash = rt::compute_lam_payload_sample_hash(src_arena.data(), src_arena.size());
    rt::LamPayloadHasher chunk_hasher(src_arena.size());
    const size_t step = 128 * 1024;  // 128 KiB chunks
    for (size_t off = 0; off < src_arena.size(); off += step) {
        size_t len = std::min(step, src_arena.size() - off);
        chunk_hasher.update(off, src_arena.data() + off, len);
    }
    assert(chunk_hasher.finalize() == oneshot_hash);

    // 2. Write .lam rank file & validate round-trip header + tensor table + O_DIRECT/buffered payload integrity
    const uint64_t model_hash = 0xCAFEBABE12345678ULL;
    const uint32_t flags = rt::LAM_FLAG_HAS_DRAFT;
    fs::path lam_path = rt::lam_rank_file_path(tmp_dir.string(), "testmodel", model_hash, 4, 2);
    rt::write_lam_file_host(lam_path, model_hash, 4, 2, flags, layout.entries(), src_arena.data(), src_arena.size());

    rt::LamFileHeader hdr{};
    std::vector<rt::LamTensorEntry> disk_entries;
    std::string err;
    assert(rt::read_and_validate_lam_header(lam_path, model_hash, 4, 2, flags, hdr, disk_entries, &err));
    assert((hdr.payload_offset % rt::LAM_PAGE_ALIGN) == 0);
    assert((hdr.payload_bytes % rt::LAM_PAGE_ALIGN) == 0);
    assert(hdr.arena_bytes == arena_bytes);
    assert(layout.matches(disk_entries, &err));

    std::vector<uint8_t> dst_arena(arena_bytes, 0);
    rt::LamReadStats stats{};
    assert(rt::read_lam_payload_host(lam_path, hdr, dst_arena.data(), true, &stats, &err));
    assert(std::memcmp(src_arena.data(), dst_arena.data(), arena_bytes) == 0);

    // 3. Mismatch invalidation tests: wrong model_hash, wrong rank, wrong flags
    assert(!rt::read_and_validate_lam_header(lam_path, model_hash ^ 1ULL, 4, 2, flags, hdr, disk_entries, &err));
    assert(err.find("model_hash") != std::string::npos);
    assert(!rt::read_and_validate_lam_header(lam_path, model_hash, 4, 1, flags, hdr, disk_entries, &err));
    assert(err.find("rank") != std::string::npos);
    assert(!rt::read_and_validate_lam_header(lam_path, model_hash, 4, 2, 0u, hdr, disk_entries, &err));
    assert(err.find("flags") != std::string::npos);

    // 4. Corruption detection: corrupt magic, corrupt version, corrupt header CRC, corrupt payload byte
    {
        fs::path bad_magic = tmp_dir / "bad_magic.lam";
        fs::copy_file(lam_path, bad_magic, fs::copy_options::overwrite_existing);
        FILE* f = std::fopen(bad_magic.c_str(), "r+b");
        assert(f != nullptr);
        char z = 'X';
        std::fwrite(&z, 1, 1, f);
        std::fclose(f);
        assert(!rt::read_and_validate_lam_header(bad_magic, model_hash, 4, 2, flags, hdr, disk_entries, &err));
        assert(err.find("magic") != std::string::npos);
    }
    {
        fs::path bad_ver = tmp_dir / "bad_ver.lam";
        fs::copy_file(lam_path, bad_ver, fs::copy_options::overwrite_existing);
        FILE* f = std::fopen(bad_ver.c_str(), "r+b");
        assert(f != nullptr);
        uint32_t v99 = 99;
        std::fseek(f, 8, SEEK_SET);
        std::fwrite(&v99, sizeof(v99), 1, f);
        std::fclose(f);
        assert(!rt::read_and_validate_lam_header(bad_ver, model_hash, 4, 2, flags, hdr, disk_entries, &err));
        assert(err.find("format_version") != std::string::npos);
    }
    {
        fs::path bad_crc = tmp_dir / "bad_crc.lam";
        fs::copy_file(lam_path, bad_crc, fs::copy_options::overwrite_existing);
        FILE* f = std::fopen(bad_crc.c_str(), "r+b");
        assert(f != nullptr);
        char b = 'Z';
        std::fseek(f, sizeof(rt::LamFileHeader) + 24, SEEK_SET);  // flip tensor name byte in table
        std::fwrite(&b, 1, 1, f);
        std::fclose(f);
        assert(!rt::read_and_validate_lam_header(bad_crc, model_hash, 4, 2, flags, hdr, disk_entries, &err));
        assert(err.find("header_crc64") != std::string::npos);
    }
    {
        fs::path bad_pay = tmp_dir / "bad_payload.lam";
        fs::copy_file(lam_path, bad_pay, fs::copy_options::overwrite_existing);
        assert(rt::read_and_validate_lam_header(bad_pay, model_hash, 4, 2, flags, hdr, disk_entries, &err));
        FILE* f = std::fopen(bad_pay.c_str(), "r+b");
        assert(f != nullptr);
        std::fseek(f, static_cast<long>(hdr.payload_offset + 1024 * 1024 + 8), SEEK_SET);
        uint8_t flipped = static_cast<uint8_t>(src_arena[1024 * 1024 + 8] ^ 0xFF);
        std::fwrite(&flipped, 1, 1, f);
        std::fclose(f);
        assert(!rt::read_lam_payload_host(bad_pay, hdr, dst_arena.data(), false, nullptr, &err));
        assert(err.find("payload_hash") != std::string::npos);
    }

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    std::printf("  [PASS] test_lam_binary_cache_format (4KiB align, round-trip, hash/magic/ver/CRC/payload invalidation)\n");
}

void test_adaptive_spec_policy_and_chain_walk() {
    using laminar::mimo::select_adaptive_block_size;
    using laminar::mimo::walk_greedy_spec_chain;

    // 1. Disabled adaptive_spec always returns 8 unless fixed override provided
    assert(select_adaptive_block_size(1, false, 0, 0.0, true, "auto") == 8);
    assert(select_adaptive_block_size(32, false, 0, 3.0, false, "auto") == 8);
    assert(select_adaptive_block_size(64, false, 0, 2.5, false, "auto") == 8);
    assert(select_adaptive_block_size(64, false, 4, 2.5, false, "auto") == 4);
    assert(select_adaptive_block_size(64, true, 5, 2.5, false, "auto") == 5);
    // Fixed 16 clamps to 8 for B > 2 to protect M <= 512 buffer invariants
    assert(select_adaptive_block_size(1, true, 16, 0.0, true, "chained16") == 16);
    assert(select_adaptive_block_size(2, true, 16, 0.0, false, "chained16") == 16);
    assert(select_adaptive_block_size(8, true, 16, 0.0, false, "chained16") == 8);

    // 2. Adaptive K(B) Pareto frontier & live EMA gating
    assert(select_adaptive_block_size(1, true, 0, 3.5, true, "auto") == 8);
    assert(select_adaptive_block_size(1, true, 0, 3.5, true, "direct16") == 16);
    assert(select_adaptive_block_size(1, true, 0, 3.5, true, "chained16") == 16);
    assert(select_adaptive_block_size(4, true, 0, 0.0, false, "auto") == 4);
    assert(select_adaptive_block_size(4, true, 0, 6.5, false, "auto") == 8);
    assert(select_adaptive_block_size(8, true, 0, 0.0, false, "auto") == 4);
    assert(select_adaptive_block_size(8, true, 0, 2.1, false, "auto") == 4);
    assert(select_adaptive_block_size(8, true, 0, 5.0, false, "auto") == 6);
    assert(select_adaptive_block_size(8, true, 0, 6.0, false, "auto") == 8);
    assert(select_adaptive_block_size(16, true, 0, 2.7, false, "auto") == 4);
    assert(select_adaptive_block_size(16, true, 0, 4.6, false, "auto") == 5);
    assert(select_adaptive_block_size(32, true, 0, 2.7, false, "auto") == 4);
    assert(select_adaptive_block_size(32, true, 0, 2.1, false, "auto") == 3);
    assert(select_adaptive_block_size(64, true, 0, 2.4, false, "auto") == 3);
    assert(select_adaptive_block_size(64, true, 0, 2.9, false, "auto") == 4);
    assert(select_adaptive_block_size(64, true, 0, 3.9, false, "auto") == 5);

    // 3. Variable block_size greedy chain walk invariants (W = 3, 4, 5, 6, 8, 16)
    for (int W : {3, 4, 5, 6, 8, 16}) {
        std::vector<int32_t> preds(W), drafts(W - 1);
        for (int i = 0; i < W; ++i) preds[i] = 100 + i;
        for (int i = 0; i < W - 1; ++i) drafts[i] = 100 + i;

        // Full accept -> W tokens (all K drafts + bonus token!)
        auto full = walk_greedy_spec_chain(preds.data(), drafts.data(), W, true);
        assert(static_cast<int>(full.size()) == W);
        assert(full.back() == 100 + W - 1);

        // Reject at position 0 -> 1 correction token
        drafts[0] = 999;
        auto r0 = walk_greedy_spec_chain(preds.data(), drafts.data(), W, true);
        assert(r0.size() == 1 && r0[0] == 100);

        // Reject at middle position -> mid + 1 tokens
        drafts[0] = 100;
        int mid = (W - 1) / 2;
        drafts[mid] = 888;
        auto rm = walk_greedy_spec_chain(preds.data(), drafts.data(), W, true);
        assert(static_cast<int>(rm.size()) == mid + 1);
        assert(rm.back() == 100 + mid);

        // No draft -> always 1 token
        auto nd = walk_greedy_spec_chain(preds.data(), drafts.data(), W, false);
        assert(nd.size() == 1 && nd[0] == 100);
    }

    // 4. Verify verify_and_sample_spec_block works cleanly for arbitrary block sizes (W = 3, 4, 5, 6, 16)
    const int V = 32;
    SamplingParams greedy_sp;
    greedy_sp.temperature = 0.0f;
    for (int W : {3, 4, 5, 6, 16}) {
        std::vector<float> logits(static_cast<size_t>(W) * V, -10.0f);
        std::vector<int32_t> drafts(W - 1);
        for (int j = 0; j < W; ++j) {
            logits[static_cast<size_t>(j) * V + (j + 2)] = 10.0f;
            if (j < W - 1) drafts[j] = j + 2;
        }
        auto acc = verify_and_sample_spec_block(logits.data(), W, V, drafts.data(), greedy_sp, nullptr, nullptr);
        assert(static_cast<int>(acc.size()) == W);
        for (int j = 0; j < W; ++j) assert(acc[j] == j + 2);
    }

    // 5. KV slot budgeting invariant: ensure scheduler reserve covers M=16 burst steps cleanly
    LaminarConfig cfg;
    cfg.adaptive_spec = true;
    cfg.spec_block_size = 0;
    cfg.spec_burst_steps = 4;
    int max_blk_reserve = (cfg.spec_block_size == 16 || (cfg.adaptive_spec && cfg.spec_block_size == 0)) ? 16 : 8;
    int extra_reserve = std::max(64, max_blk_reserve * (std::clamp(cfg.spec_burst_steps, 1, 8) + 2));
    assert(extra_reserve >= 16 * (4 + 2));

    std::printf("  [PASS] test_adaptive_spec_policy_and_chain_walk (K(B) Pareto + EMA gating + W=3..16 chain/sampler/KV)\n");
}

void test_gpu_verify_sampler_and_shadow_scheduler() {
    // 1. Test Scheduler async shadow streaming + exact max_tokens & stop string termination
    class AsyncShadowMockModel final : public ModelPackage {
    public:
        std::string model_type() const override { return "async_shadow_mock"; }
        std::string hf_architecture() const override { return "AsyncShadowForCausalLM"; }
        int vocab_size() const override { return 256; }
        const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_; }
        int num_layers() const override { return 4; }
        int hidden_size() const override { return 256; }
        int max_position_embeddings() const override { return 4096; }
        ModelTopologySpec topology_spec() const override { return {{4, 8}, true, 16, false, ""}; }
        ModelCacheSpec cache_spec() const override { return ModelCacheSpec{}; }
        EngineCapabilities capabilities() const override {
            EngineCapabilities c;
            c.max_spec_block = 8;
            c.gpu_resident_burst = true;
            c.elastic_ragged_spec = true;
            return c;
        }
        bool supports_speculative() const override { return true; }
        bool supports_gpu_resident_batch(const std::vector<GenerationRequest*>&) const override { return true; }
        void load() override {}
        std::string default_reasoning_parser() const override { return "think_tag"; }
        std::string default_tool_call_parser() const override { return "mimo_xml"; }
        std::vector<int32_t> encode_text(std::string_view text) const override {
            std::vector<int32_t> ids;
            for (unsigned char c : text) ids.push_back(c);
            return ids;
        }
        std::string decode_tokens(const std::vector<int32_t>& ids, bool) const override {
            std::string s;
            for (int32_t id : ids) if (id > 0 && id < 128) s.push_back(static_cast<char>(id));
            return s;
        }
        PreparedInputs prepare_chat_inputs(const Json&, const Json&, bool, bool) const override {
            PreparedInputs p;
            p.prompt_token_ids = {'H', 'i'};
            return p;
        }
        StepOutput prefill_chunk(GenerationRequest&, int, int, bool is_last, bool) override {
            StepOutput o;
            if (is_last) { o.next_token_ids = {'a'}; o.draft_next_tokens = {'b', 'c', 'd', 'e', 'f', 'g', 'h'}; }
            return o;
        }
        std::unordered_map<std::string, StepOutput> decode_step(const std::vector<GenerationRequest*>& reqs) override {
            std::unordered_map<std::string, StepOutput> out;
            for (auto* r : reqs) { StepOutput o; o.next_token_ids = {'z'}; out.emplace(r->request_id, std::move(o)); }
            return out;
        }
        bool spec_decode_batch_launch_async(const std::vector<GenerationRequest*>& reqs, int burst_steps,
                                            const ElasticSpecPlan* = nullptr,
                                            ExecutionLane = ExecutionLane::FullChip) override {
            inflight_rids_.clear();
            for (auto* r : reqs) inflight_rids_.push_back(r->request_id);
            inflight_burst_ = burst_steps;
            active_ = true;
            launch_count_ += 1;
            return true;
        }
        bool spec_decode_batch_continue_async(int burst_steps) override {
            inflight_burst_ = burst_steps;
            active_ = true;
            continue_count_ += 1;
            return true;
        }
        std::unordered_map<std::string, StepOutput> spec_decode_batch_collect_async() override {
            std::unordered_map<std::string, StepOutput> out;
            for (const auto& rid : inflight_rids_) {
                StepOutput o;
                o.used_aql_switch = true;
                o.spec_steps_executed = inflight_burst_;
                for (int s = 0; s < inflight_burst_; ++s) {
                    for (int j = 0; j < 4; ++j) {
                        int idx = emitted_[rid]++;
                        o.next_token_ids.push_back(static_cast<int32_t>('a' + (idx % 26)));
                    }
                }
                o.accepted_count = static_cast<int>(o.next_token_ids.size());
                o.draft_next_tokens = {'x', 'y', 'z', 'a', 'b', 'c', 'd'};
                out.emplace(rid, std::move(o));
            }
            active_ = false;
            return out;
        }
        bool has_inflight_batch() const override { return active_; }

        int launch_count_ = 0;
        int continue_count_ = 0;
    private:
        std::unordered_set<int32_t> eos_{0};
        std::vector<std::string> inflight_rids_;
        int inflight_burst_ = 1;
        bool active_ = false;
        std::unordered_map<std::string, int> emitted_;
    };

    AsyncShadowMockModel mock;
    LaminarConfig cfg;
    cfg.kv_pool_tokens = 2048;
    cfg.max_seq_len = 512;
    cfg.cpu_kv_cache_mb = 0;
    cfg.cpu_state_cache_mb = 0;
    cfg.spec_burst_steps = 2;
    LaminarScheduler sched(cfg, mock);
    sched.start();

    std::mutex done_mu;
    std::condition_variable done_cv;
    int done_cnt = 0;
    std::string out1, out2;
    int len1 = 0, len2 = 0;
    FinishReason fr1 = FinishReason::None, fr2 = FinishReason::None;

    auto r1 = std::make_shared<GenerationRequest>();
    r1->request_id = "shadow_req_1";
    r1->prompt_token_ids = {'H', 'i'};
    r1->parse_chat = false;
    r1->sampling.temperature = 0.7f;
    r1->sampling.max_tokens = 37;  // Non-multiple of 4 -> verifies zero max_tokens overshoot!
    r1->on_delta = [&](const EngineOutputDelta& d, bool done) {
        std::lock_guard<std::mutex> lk(done_mu);
        out1 += d.text;
        if (done) { len1 = d.completion_tokens; fr1 = d.finish_reason; ++done_cnt; done_cv.notify_all(); }
    };

    auto r2 = std::make_shared<GenerationRequest>();
    r2->request_id = "shadow_req_2";
    r2->prompt_token_ids = {'H', 'i'};
    r2->parse_chat = false;
    r2->sampling.temperature = 0.7f;
    r2->sampling.max_tokens = 64;
    r2->sampling.stop = {"fgh"};
    r2->on_delta = [&](const EngineOutputDelta& d, bool done) {
        std::lock_guard<std::mutex> lk(done_mu);
        out2 += d.text;
        if (done) { len2 = d.completion_tokens; fr2 = d.finish_reason; ++done_cnt; done_cv.notify_all(); }
    };

    sched.submit(r1);
    sched.submit(r2);
    {
        std::unique_lock<std::mutex> lk(done_mu);
        bool ok = done_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return done_cnt == 2; });
        assert(ok);
    }
    sched.stop();
    assert(len1 == 37 && static_cast<int>(out1.size()) == 37 && fr1 == FinishReason::Length);
    assert(fr2 == FinishReason::Stop && out2.find("fgh") == std::string::npos);
    assert(mock.launch_count_ >= 1 && mock.continue_count_ >= 1);

    // 2. Test GPU kernel (if a ROCm device is visible in this process):
    //    verify exact greedy chain walk determinism AND stochastic Philox4x32 distribution!
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) == hipSuccess && ndev >= 1) {
        (void)hipSetDevice(0);
        hipStream_t st = nullptr;
        (void)hipStreamCreate(&st);

        // 2a. Greedy chain walk determinism: B=2
        //     req 0 matches 3 drafts -> accepts 4 tokens (3 matched + 1 mismatch)
        //     req 1 matches all 7 drafts -> accepts 8 tokens (7 matched + 1 bonus)
        const int B = 2, M = B * 8;
        std::vector<float> h_vals(4 * M * 64, -1e30f);
        std::vector<int32_t> h_ids(4 * M * 64, -1);
        std::vector<float> h_stats(4 * M * 4, 0.0f);
        std::vector<int32_t> h_cands(M, 0);
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < M; ++m) {
                h_stats[(r * M + m) * 4 + 0] = -1e30f;
            }
        }
        auto set_top1 = [&](int row, int rank_win, int32_t tok, float val) {
            h_vals[(rank_win * M + row) * 64 + 0] = val;
            h_ids[(rank_win * M + row) * 64 + 0] = tok;
            h_stats[(rank_win * M + row) * 4 + 0] = val;
            h_stats[(rank_win * M + row) * 4 + 1] = 1.0f;
        };
        // req 0 drafts: [10, 20, 30, 40, 50, 60, 70]; target preds: [10, 20, 30, 99, ...]
        h_cands[0] = 5;
        for (int j = 0; j < 7; ++j) h_cands[1 + j] = (j + 1) * 10;
        set_top1(0, 0, 10, 5.0f);
        set_top1(1, 1, 20, 6.0f);
        set_top1(2, 2, 30, 7.0f);
        set_top1(3, 3, 99, 8.0f);
        for (int j = 4; j < 8; ++j) set_top1(j, 0, 111, 2.0f);

        // req 1 drafts: [101..107]; target preds: [101..107, 200]
        h_cands[8] = 100;
        for (int j = 0; j < 7; ++j) h_cands[9 + j] = 101 + j;
        for (int j = 0; j < 7; ++j) set_top1(8 + j, j % 4, 101 + j, 9.0f);
        set_top1(15, 2, 200, 10.0f);

        std::vector<gpu::GpuSamplingParam> h_sp(B);
        for (int b = 0; b < B; ++b) {
            h_sp[b] = {1.0f, 1.0f, 0.0f, -1, 123u, 456u, 0u, 1u | 2u | 4u};
        }

        float *d_vals = nullptr, *d_stats = nullptr;
        int32_t *d_ids = nullptr, *d_cands = nullptr, *d_al = nullptr, *d_toks = nullptr;
        gpu::GpuSamplingParam* d_sp = nullptr;
        assert(hipMalloc(&d_vals, h_vals.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == hipSuccess);
        assert(hipMalloc(&d_stats, h_stats.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_cands, h_cands.size() * sizeof(int32_t)) == hipSuccess);
        assert(hipMalloc(&d_sp, h_sp.size() * sizeof(gpu::GpuSamplingParam)) == hipSuccess);
        assert(hipMalloc(&d_al, B * sizeof(int32_t)) == hipSuccess);
        assert(hipMalloc(&d_toks, M * sizeof(int32_t)) == hipSuccess);

        (void)hipMemcpy(d_vals, h_vals.data(), h_vals.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_stats, h_stats.data(), h_stats.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(gpu::GpuSamplingParam), hipMemcpyHostToDevice);

        gpu::test_gpu_verify_sampler_single_gpu(B, 1, d_vals, d_ids, d_stats, d_cands, d_sp, d_al, d_toks, st);
        (void)hipStreamSynchronize(st);

        std::vector<int32_t> out_al(B), out_toks(M);
        (void)hipMemcpy(out_al.data(), d_al, B * sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(out_toks.data(), d_toks, M * sizeof(int32_t), hipMemcpyDeviceToHost);
        assert(out_al[0] == 4);
        assert(out_toks[0] == 10 && out_toks[1] == 20 && out_toks[2] == 30 && out_toks[3] == 99);
        assert(out_al[1] == 8);
        for (int j = 0; j < 7; ++j) assert(out_toks[8 + j] == 101 + j);
        assert(out_toks[15] == 200);

        // 2b. Stochastic distribution test across 4000 draws:
        //     3 tokens spread across 3 shards with exact target probabilities [0.60, 0.30, 0.10]
        //     Verify (1) exact deterministic replay with identical seed/counter,
        //            (2) empirical frequencies match [0.60, 0.30, 0.10] within +-0.03!
        const int N_TRIALS = 4000;
        std::fill(h_vals.begin(), h_vals.end(), -1e30f);
        const int M1 = 8;
        std::fill(h_ids.begin(), h_ids.end(), -1);
        std::fill(h_stats.begin(), h_stats.end(), 0.0f);
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < M1; ++m) h_stats[(r * M1 + m) * 4 + 0] = -1e30f;
        }
        const float l0 = std::log(0.60f), l1 = std::log(0.30f), l2 = std::log(0.10f);
        // Put token 700 on shard 0, token 701 on shard 1, token 702 on shard 2 (row 0, draft = 701)
        h_vals[(0 * M1 + 0) * 64 + 0] = l0; h_ids[(0 * M1 + 0) * 64 + 0] = 700;
        h_stats[(0 * M1 + 0) * 4 + 0] = l0; h_stats[(0 * M1 + 0) * 4 + 1] = 1.0f;
        h_vals[(1 * M1 + 0) * 64 + 0] = l1; h_ids[(1 * M1 + 0) * 64 + 0] = 701;
        h_stats[(1 * M1 + 0) * 4 + 0] = l1; h_stats[(1 * M1 + 0) * 4 + 1] = 1.0f;
        h_stats[(1 * M1 + 0) * 4 + 2] = l1; h_stats[(1 * M1 + 0) * 4 + 3] = 1.0f;
        h_vals[(2 * M1 + 0) * 64 + 0] = l2; h_ids[(2 * M1 + 0) * 64 + 0] = 702;
        h_stats[(2 * M1 + 0) * 4 + 0] = l2; h_stats[(2 * M1 + 0) * 4 + 1] = 1.0f;
        // Row 1 (if draft 701 accepted): deterministic token 800
        h_vals[(3 * M1 + 1) * 64 + 0] = 5.0f; h_ids[(3 * M1 + 1) * 64 + 0] = 800;
        h_stats[(3 * M1 + 1) * 4 + 0] = 5.0f; h_stats[(3 * M1 + 1) * 4 + 1] = 1.0f;

        h_cands[0] = 1;
        h_cands[1] = 701;  // draft token at j=0 has p=0.30
        h_cands[2] = 999;  // j=1 will always reject (800 != 999)
        (void)hipMemcpy(d_vals, h_vals.data(), h_vals.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_stats, h_stats.data(), h_stats.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(int32_t), hipMemcpyHostToDevice);

        // Determinism check: run twice from same key/ctr
        h_sp[0] = {1.0f, 1.0f, 0.0f, -1, 0xCAFEBABEu, 0x12345678u, 42u, 2u | 4u};
        (void)hipMemcpy(d_sp, h_sp.data(), sizeof(gpu::GpuSamplingParam), hipMemcpyHostToDevice);
        gpu::test_gpu_verify_sampler_single_gpu(1, 2, d_vals, d_ids, d_stats, d_cands, d_sp, d_al, d_toks, st);
        (void)hipStreamSynchronize(st);
        int32_t det_t1 = 0, det_t2 = 0;
        (void)hipMemcpy(&det_t1, d_toks, sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(d_sp, h_sp.data(), sizeof(gpu::GpuSamplingParam), hipMemcpyHostToDevice);
        gpu::test_gpu_verify_sampler_single_gpu(1, 2, d_vals, d_ids, d_stats, d_cands, d_sp, d_al, d_toks, st);
        (void)hipStreamSynchronize(st);
        (void)hipMemcpy(&det_t2, d_toks, sizeof(int32_t), hipMemcpyDeviceToHost);
        assert(det_t1 == det_t2);

        // Distribution check: run N_TRIALS consecutive Philox counter steps
        int c700 = 0, c701 = 0, c702 = 0;
        h_sp[0] = {1.0f, 1.0f, 0.0f, -1, 0x13579BDFu, 0x2468ACE0u, 0u, 2u | 4u};
        (void)hipMemcpy(d_sp, h_sp.data(), sizeof(gpu::GpuSamplingParam), hipMemcpyHostToDevice);
        for (int t = 0; t < N_TRIALS; ++t) {
            gpu::test_gpu_verify_sampler_single_gpu(1, 2, d_vals, d_ids, d_stats, d_cands, d_sp, d_al, d_toks, st);
            int32_t tok0 = -1, al0 = 0;
            (void)hipMemcpyAsync(&tok0, d_toks, sizeof(int32_t), hipMemcpyDeviceToHost, st);
            (void)hipMemcpyAsync(&al0, d_al, sizeof(int32_t), hipMemcpyDeviceToHost, st);
            (void)hipStreamSynchronize(st);
            if (tok0 == 700) { ++c700; assert(al0 == 1); }
            else if (tok0 == 701) { ++c701; assert(al0 == 2); }
            else if (tok0 == 702) { ++c702; assert(al0 == 1); }
            else { assert(false && "unexpected token id"); }
        }
        double p0 = static_cast<double>(c700) / N_TRIALS;
        double p1 = static_cast<double>(c701) / N_TRIALS;
        double p2 = static_cast<double>(c702) / N_TRIALS;
        assert(std::abs(p0 - 0.60) < 0.03);
        assert(std::abs(p1 - 0.30) < 0.03);
        assert(std::abs(p2 - 0.10) < 0.03);

        (void)hipFree(d_vals); (void)hipFree(d_ids); (void)hipFree(d_stats);
        (void)hipFree(d_cands); (void)hipFree(d_sp); (void)hipFree(d_al); (void)hipFree(d_toks);
        (void)hipStreamDestroy(st);
        std::printf("  [PASS] test_gpu_verify_sampler_and_shadow_scheduler (shadow_cont=%d, GPU Philox probs=[%.3f,%.3f,%.3f] vs [0.60,0.30,0.10]!)\n",
                    mock.continue_count_, p0, p1, p2);
    } else {
        std::printf("  [PASS] test_gpu_verify_sampler_and_shadow_scheduler (shadow_cont=%d, CPU-only mode)\n",
                    mock.continue_count_);
    }
}

// Mock model verifying Mode 2 zero-save layer-sliced preemption AND chunked-prefill piggybacking onto decode!
class MixedModeMockModel final : public ModelPackage {
public:
    MixedModeMockModel() { eos_.insert(0); }
    std::string model_type() const override { return "mock_mixed"; }
    std::string hf_architecture() const override { return "MockMixedForCausalLM"; }
    int vocab_size() const override { return 256; }
    const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_; }
    int num_layers() const override { return 4; }
    int hidden_size() const override { return 256; }
    int max_position_embeddings() const override { return 4096; }
    ModelTopologySpec topology_spec() const override { return {{4, 8}, true, 16, false, ""}; }
    ModelCacheSpec cache_spec() const override { return ModelCacheSpec{}; }
    EngineCapabilities capabilities() const override {
        EngineCapabilities c;
        c.max_spec_block = 8;
        c.piggyback_mixed_batch = true;
        return c;
    }
    bool supports_speculative() const override { return true; }
    bool supports_piggyback() const override { return true; }
    void load() override {}
    std::string default_reasoning_parser() const override { return "think_tag"; }
    std::string default_tool_call_parser() const override { return "mimo_xml"; }
    std::vector<int32_t> encode_text(std::string_view text) const override {
        std::vector<int32_t> ids;
        for (unsigned char c : text) if (c != 0) ids.push_back(c);
        return ids;
    }
    std::string decode_tokens(const std::vector<int32_t>& ids, bool) const override {
        std::string s;
        for (int32_t id : ids) if (id > 0 && id < 256) s.push_back(static_cast<char>(id));
        return s;
    }
    PreparedInputs prepare_chat_inputs(const Json&, const Json&, bool, bool) const override {
        return {};
    }
    StepOutput prefill_chunk(GenerationRequest&, int, int, bool is_last, bool) override {
        StepOutput o;
        if (is_last) o.next_token_ids = {'A'};
        return o;
    }
    std::pair<bool, StepOutput> prefill_chunk_sliced(
        GenerationRequest& req, int chunk_start, int chunk_end, bool is_last, int max_layers,
        ExecutionLane = ExecutionLane::FullChip, bool = false) override {
        ++sliced_calls;
        last_slice_chunk_size = std::max(last_slice_chunk_size, chunk_end - chunk_start);
        int next_l = std::min(48, req.prefill_layer_cursor + std::max(1, max_layers));
        if (next_l < 48) {
            req.prefill_layer_cursor = next_l;
            return {false, StepOutput{}};
        }
        req.prefill_layer_cursor = 0;
        StepOutput o;
        if (is_last) {
            o.next_token_ids = {'P'};
            o.draft_next_tokens = {'a', 'b', 'c', 'd', 'e', 'f', 'g'};
        }
        return {true, o};
    }
    StepOutput spec_decode_step(GenerationRequest&, int, ExecutionLane /*lane*/ = ExecutionLane::FullChip) override {
        ++express_calls;
        StepOutput o;
        o.next_token_ids = {'E'};
        o.used_aql_switch = true;
        o.spec_steps_executed = 1;
        o.draft_next_tokens = {'a', 'b', 'c', 'd', 'e', 'f', 'g'};
        return o;
    }
    std::unordered_map<std::string, StepOutput> spec_decode_batch(
        const std::vector<GenerationRequest*>& reqs) override {
        ++batch_decode_calls;
        std::unordered_map<std::string, StepOutput> out;
        for (auto* r : reqs) {
            StepOutput o;
            o.next_token_ids = {'D'};
            o.used_aql_switch = true;
            o.spec_steps_executed = 1;
            o.draft_next_tokens = {'a', 'b', 'c', 'd', 'e', 'f', 'g'};
            out.emplace(r->request_id, std::move(o));
        }
        return out;
    }
    std::unordered_map<std::string, StepOutput> spec_decode_and_prefill_batch(
        const std::vector<GenerationRequest*>& decode_reqs,
        const std::vector<PiggybackPrefillItem>& prefill_items) override {
        ++piggyback_calls;
        for (const auto& it : prefill_items) {
            piggyback_tokens += (it.chunk_end - it.chunk_start);
        }
        std::unordered_map<std::string, StepOutput> out;
        for (auto* r : decode_reqs) {
            StepOutput o;
            o.next_token_ids = {'D'};
            o.used_aql_switch = true;
            o.spec_steps_executed = 1;
            o.draft_next_tokens = {'a', 'b', 'c', 'd', 'e', 'f', 'g'};
            out.emplace(r->request_id, std::move(o));
        }
        for (const auto& it : prefill_items) {
            StepOutput o;
            if (it.is_last_chunk) {
                o.next_token_ids = {'P'};
                o.draft_next_tokens = {'a', 'b', 'c', 'd', 'e', 'f', 'g'};
            }
            out.emplace(it.req->request_id, std::move(o));
        }
        return out;
    }
    std::unordered_map<std::string, StepOutput> decode_step(
        const std::vector<GenerationRequest*>& reqs) override {
        return spec_decode_batch(reqs);
    }

    std::atomic<int> sliced_calls{0};
    std::atomic<int> express_calls{0};
    std::atomic<int> batch_decode_calls{0};
    std::atomic<int> piggyback_calls{0};
    std::atomic<int> piggyback_tokens{0};
    int last_slice_chunk_size = 0;

private:
    std::unordered_set<int32_t> eos_;
};

void test_mixed_mode2_and_piggyback_scheduler() {
    // 1. Piggybacking test: 2 active decoders + 2 arriving medium prompts (700 tokens each -> chunked <=512)
    {
        LaminarConfig cfg;
        cfg.kv_pool_tokens = 16384;
        cfg.enable_prefix_cache = false;
        cfg.enable_piggyback = true;
        cfg.piggyback_max_tokens = 512;
        cfg.piggyback_max_decode_seqs = 32;
        cfg.prefill_slice_layers = 4;
        cfg.mode2_prefill_chunk_size = 4096;
        MixedModeMockModel model;
        LaminarScheduler sched(cfg, model);
        sched.start();

        std::atomic<int> done_cnt{0};
        auto make_req = [&](const std::string& id, int plen, int max_toks) {
            auto r = std::make_shared<GenerationRequest>();
            r->request_id = id;
            r->prompt_token_ids.assign(static_cast<size_t>(plen), 65);
            r->sampling.temperature = 0.0f;
            r->sampling.max_tokens = max_toks;
            r->parse_chat = false;
            r->on_delta = [&](const EngineOutputDelta&, bool done) {
                if (done) done_cnt.fetch_add(1);
            };
            return r;
        };

        // Start 2 decoders with enough tokens so they stay in decoding_ when pb0/pb1 arrive!
        sched.submit(make_req("dec0", 32, 10000));
        sched.submit(make_req("dec1", 32, 10000));
        auto t_wait = std::chrono::steady_clock::now();
        while (sched.snapshot_metrics().at("queue_decoding").as_int() < 2) {
            assert(std::chrono::steady_clock::now() - t_wait < std::chrono::seconds(2));
            std::this_thread::yield();
        }
        // Submit 2 medium arriving prompts (700 tokens each) -> must piggyback onto decode in <=512 chunks!
        sched.submit(make_req("pb0", 700, 4));
        sched.submit(make_req("pb1", 700, 4));

        auto t0 = std::chrono::steady_clock::now();
        while (done_cnt.load() < 2) {
            assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        sched.abort("dec0");
        sched.abort("dec1");
        while (done_cnt.load() < 4) {
            assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Json m = sched.snapshot_metrics();
        sched.stop();
        assert(model.piggyback_calls.load() >= 3);
        assert(model.piggyback_tokens.load() == 1400);
        assert(m.at("piggyback_steps_total").as_int() == model.piggyback_calls.load());
        assert(m.at("piggyback_prefill_tokens_total").as_int() == 1400);
        assert(m.at("requests_completed").as_int() == 2);
    }

    // 2. Mode 2 large prompt (8192 tokens) alongside solo greedy decode:
    //    Must NOT downgrade into piggyback, must slice at mode2_prefill_chunk_size=4096 every 4 layers!
    {
        LaminarConfig cfg;
        cfg.kv_pool_tokens = 16384;
        cfg.enable_prefix_cache = false;
        cfg.enable_piggyback = true;
        cfg.piggyback_max_tokens = 512;
        cfg.prefill_slice_layers = 4;
        cfg.mode2_prefill_chunk_size = 4096;
        MixedModeMockModel model;
        LaminarScheduler sched(cfg, model);
        sched.start();

        std::atomic<int> done_cnt{0};
        auto make_req = [&](const std::string& id, int plen, int max_toks) {
            auto r = std::make_shared<GenerationRequest>();
            r->request_id = id;
            r->prompt_token_ids.assign(static_cast<size_t>(plen), 66);
            r->sampling.temperature = 0.0f;
            r->sampling.max_tokens = max_toks;
            r->parse_chat = false;
            r->on_delta = [&](const EngineOutputDelta&, bool done) {
                if (done) done_cnt.fetch_add(1);
            };
            return r;
        };

        sched.submit(make_req("solo_dec", 32, 10000));
        auto t_wait2 = std::chrono::steady_clock::now();
        while (sched.snapshot_metrics().at("queue_decoding").as_int() < 1) {
            assert(std::chrono::steady_clock::now() - t_wait2 < std::chrono::seconds(2));
            std::this_thread::yield();
        }
        // Submit a 9600-token prompt (= 4096 + 4096 + 1408 tail) -> tail MUST finish cleanly via Mode 2 without livelocking!
        sched.submit(make_req("bulk_10k", 9600, 4));

        auto t0 = std::chrono::steady_clock::now();
        while (done_cnt.load() < 1) {
            assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        sched.abort("solo_dec");
        while (done_cnt.load() < 2) {
            assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Json m = sched.snapshot_metrics();
        sched.stop();
        // Three chunks (4096 + 4096 + 1408) x 12 slices (48/4) = 36 sliced calls, 0 piggyback calls!
        assert(model.last_slice_chunk_size == 4096);
        assert(model.sliced_calls.load() >= 36);
        assert(model.piggyback_calls.load() == 0);
        assert(model.express_calls.load() > 0);
        assert(m.at("preemptions_total").as_int() > 0);
        assert(m.at("requests_completed").as_int() == 1);
    }
    std::printf("  [PASS] test_mixed_mode2_and_piggyback_scheduler (4K/10K Mode 2 slicing + chunked piggyback accounting)\n");
}

void test_laminar3_execution_contract() {
    // 1. Engine-owned Elastic-W per-request ragged speculation width:
    //    Hard request (ema=1.4 @ bs=64) shrinks to W=2, easy request (ema=6.5 @ bs=4) stays W=8,
    //    and cold bs=4 (ema=0.0) stays W=8 (fixing v2.0 premature under-speculation)!
    assert(select_per_request_spec_width(4, true, 0, 6.5, 0.0, 1.0f, 8) == 8);
    assert(select_per_request_spec_width(4, true, 0, 3.4, 0.0, 1.0f, 8) == 4);
    assert(select_per_request_spec_width(4, true, 0, 0.0, 0.0, 1.0f, 8) == 4);
    assert(select_per_request_spec_width(64, true, 0, 1.4, 0.0, 1.0f, 8) == 2);
    assert(select_per_request_spec_width(64, true, 0, 5.0, 0.0, 1.0f, 8) == 6);

    // 2. Engine-owned Expert-Affinity DP4 Placement (hot-rank affinity + strict balance!)
    std::vector<ExpertAffinityProfile> dp_profs(16);
    std::vector<const ExpertAffinityProfile*> dp_ptrs;
    std::vector<int> existing(16, -1);
    for (int i = 0; i < 16; ++i) {
        dp_profs[i].samples = 4;
        int pref_r = i % 4;
        for (int r = 0; r < 4; ++r) dp_profs[i].ep_rank_hist[r] = (r == pref_r) ? 0.85f : 0.05f;
        dp_ptrs.push_back(&dp_profs[i]);
    }
    auto assigned = assign_dp_ep_ranks_by_affinity(dp_ptrs, existing, 4, 4);
    assert(assigned.size() == 16);
    int rcnt[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; ++i) {
        assert(assigned[i] == (i % 4));
        rcnt[assigned[i]]++;
    }
    for (int r = 0; r < 4; ++r) assert(rcnt[r] == 4);

    // 3. Engine-owned Expert-Affinity Queue Weaving (clusters overlapping 256-bit hot-expert masks adjacent!)
    ExpertAffinityProfile wa, wb, wc, wd;
    wa.samples = 2; wa.hot_mask[0] = 0xFFULL;
    wb.samples = 2; wb.hot_mask[1] = 0xFFULL;
    wc.samples = 2; wc.hot_mask[0] = 0xFEULL;
    wd.samples = 2; wd.hot_mask[1] = 0xFEULL;
    std::vector<const ExpertAffinityProfile*> wreqs = {&wa, &wb, &wc, &wd};
    auto order = weave_indices_by_expert_affinity(wreqs);
    assert(order.size() == 4);
    assert(order[0] == 0 && order[1] == 2);
    assert((order[2] == 1 && order[3] == 3) || (order[2] == 3 && order[3] == 1));

    // Startup probe decisions and runtime hysteresis use separate solo and TP batch baselines.
    {
        SpatialPartitionPlan plan;
        plan.valid = plan.wide_valid = true;
        plan.total_cus = 304;
        plan.decode_cus = 266;
        plan.bulk_cus = 24;
        plan.wide_decode_cus = 224;
        plan.wide_bulk_cus = 80;
        plan.compute_dec_ovh = 1.22;
        plan.hbm_dec_ovh = 1.10;
        plan.xgmi_dec_ovh = 1.10;
        plan.gate_hbm_phase_during_decode = false;
        DualQueueController ctrl;
        ctrl.init_from_plan(plan);
        assert(ctrl.mode == DualQueueMode::SpatialPhaseGated);
        ExecutionLane dec, bulk;
        bool gate;
        ctrl.select_lanes(plan, 1, 512, dec, bulk, gate);
        assert(dec == ExecutionLane::SpatialExpress && bulk == ExecutionLane::SpatialBulk && gate);
        // bs=4 stays on Primary when wide_decode_cus < 276 (M<=64 uses 264-WG xgpu_o); bs=16 uses Wide (224+80)!
        ctrl.select_lanes(plan, 4, 512, dec, bulk, gate);
        assert(dec == ExecutionLane::SpatialExpress && bulk == ExecutionLane::SpatialBulk && gate);
        ctrl.select_lanes(plan, 16, 512, dec, bulk, gate);
        assert(dec == ExecutionLane::SpatialExpressWide && bulk == ExecutionLane::SpatialBulkWide && gate);

        ctrl.observe_decode(1, ExecutionLane::FullChip, 4.0, false);
        ctrl.observe_decode(16, ExecutionLane::FullChip, 8.0, false);
        for (int i = 0; i < 8; ++i) {
            assert(ctrl.mode == DualQueueMode::SpatialPhaseGated);
            ctrl.observe_decode(1, ExecutionLane::SpatialExpress, 4.5, true);
        }
        assert(ctrl.mode == DualQueueMode::SpatialWidePhaseGated);
        ctrl.select_lanes(plan, 1, 512, dec, bulk, gate);
        assert(dec == ExecutionLane::SpatialExpress && bulk == ExecutionLane::SpatialBulk && gate);
        auto wide_safe = plan;
        wide_safe.wide_decode_cus = 280;
        ctrl.select_lanes(wide_safe, 1, 512, dec, bulk, gate);
        assert(dec == ExecutionLane::SpatialExpressWide && bulk == ExecutionLane::SpatialBulkWide && gate);
        ctrl.select_lanes(plan, 16, 512, dec, bulk, gate);
        assert(dec == ExecutionLane::SpatialExpressWide && bulk == ExecutionLane::SpatialBulkWide && gate);
        for (int i = 0; i < 4; ++i) ctrl.observe_decode(16, dec, 14.0, true);
        assert(ctrl.mode == DualQueueMode::CooperativeFullChip && ctrl.mode_switches == 2);
        assert(ctrl.fullchip_solo_ms == 4.0 && ctrl.spatial_solo_ms == 4.5);
        assert(ctrl.fullchip_batch_ms == 8.0 && ctrl.spatial_batch_ms == 14.0);
        ctrl.select_lanes(plan, 16, 512, dec, bulk, gate);
        assert(dec == ExecutionLane::FullChip && bulk == ExecutionLane::FullChip && !gate);
        for (int i = 1; i < DualQueueController::kReprobeInterval; ++i) ctrl.observe_decode(16, dec, 9.0, true);
        assert(ctrl.mode == DualQueueMode::CooperativeFullChip && ctrl.reprobe_count == 0);
        ctrl.observe_decode(16, dec, 9.0, true);
        assert(ctrl.mode == DualQueueMode::SpatialPhaseGated && ctrl.reprobe_count == 1 && ctrl.mode_switches == 3);
        assert(ctrl.fullchip_batch_ms == 8.0 && ctrl.spatial_batch_ms == 0.0);
        // Hardware-measured xGMI or HBM contention cliff (e.g. MI325X TP4 hbm_ovh=1.27x / xgmi_ovh=3.51x)
        // selects CooperativeFullChip immediately with zero destructive spatial re-probes!
        auto xgmi_cliff = plan;
        xgmi_cliff.compute_dec_ovh = 1.05;
        xgmi_cliff.xgmi_dec_ovh = 3.51;
        xgmi_cliff.gate_hbm_phase_during_decode = true;
        DualQueueController xctrl;
        xctrl.init_from_plan(xgmi_cliff);
        assert(xctrl.mode == DualQueueMode::CooperativeFullChip && xctrl.xgmi_contended);
        for (int i = 0; i < DualQueueController::kReprobeInterval + 4; ++i) {
            xctrl.observe_decode(1, ExecutionLane::FullChip, 3.8, true);
        }
        assert(xctrl.mode == DualQueueMode::CooperativeFullChip && xctrl.reprobe_count == 0);
        // Low-HBM/low-xGMI gated plan selects Zero-xGMI SpatialPhaseSplit and falls back cleanly if ratio > 1.30x!
        auto split_plan = plan;
        split_plan.compute_dec_ovh = 1.05;
        split_plan.hbm_dec_ovh = 1.12;
        split_plan.xgmi_dec_ovh = 1.10;
        split_plan.gate_hbm_phase_during_decode = true;
        DualQueueController sctrl;
        sctrl.init_from_plan(split_plan);
        assert(sctrl.mode == DualQueueMode::SpatialPhaseSplit && !sctrl.xgmi_contended);
        sctrl.select_lanes(split_plan, 1, 4096, dec, bulk, gate);
        assert(dec == ExecutionLane::SpatialExpress && bulk == ExecutionLane::SpatialBulk && !gate);
        sctrl.observe_decode(1, ExecutionLane::FullChip, 3.8, false);
        for (int i = 0; i < 4; ++i) sctrl.observe_decode(1, ExecutionLane::SpatialExpress, 5.5, true);
        assert(sctrl.mode == DualQueueMode::CooperativeFullChip && sctrl.mode_switches == 1);
        // High compute contention + gated plan falls directly into CooperativeFullChip.
        auto comp_cliff = split_plan;
        comp_cliff.compute_dec_ovh = 1.40;
        DualQueueController cctrl;
        cctrl.init_from_plan(comp_cliff);
        assert(cctrl.mode == DualQueueMode::CooperativeFullChip);
        xctrl.observe_prefill_slice(2, 4.4);
        assert(xctrl.compute_budget_slice_layers(1, 4, 48) == 3);
        assert(xctrl.compute_budget_slice_layers(8, 4, 48) == 4);
        xctrl.prefill_ms_per_layer_ema = 0.5;
        assert(xctrl.compute_budget_slice_layers(1, 4, 48) == 8);
        xctrl.prefill_ms_per_layer_ema = 5.0;
        assert(xctrl.compute_budget_slice_layers(1, 4, 48) == 1);

        plan.compute_dec_ovh = 1.05;
        plan.hbm_dec_ovh = 1.05;
        plan.gate_hbm_phase_during_decode = false;
        DualQueueController ungated;
        ungated.init_from_plan(plan);
        assert(ungated.mode == DualQueueMode::SpatialUngated);
        ungated.select_lanes(plan, 1, 512, dec, bulk, gate);
        assert(dec == ExecutionLane::SpatialExpress && bulk == ExecutionLane::SpatialBulk && !gate);
    }

    // 4. Engine-owned Spatial Dual-Queue Lane Contract in LaminarScheduler:
    //    Verifies SpatialBulk + SpatialExpress are BOTH issued concurrently when both queues active,
    //    AND auto-promotes back to FullChip when prefill drains!
    class SpatialMockModel final : public ModelPackage {
    public:
        SpatialMockModel(int decode_bs, bool gate_enabled) : decode_bs_(decode_bs), gate_enabled_(gate_enabled) {
            eos_.insert(0);
            sp_.valid = sp_.wide_valid = true;
            sp_.total_cus = 304; sp_.decode_cus = 266; sp_.bulk_cus = 38;
            sp_.wide_decode_cus = 228; sp_.wide_bulk_cus = 76;
            sp_.gate_hbm_phase_during_decode = true;
            sp_.decode_overhead = 1.02; sp_.overlap_ratio = 1.43;
        }
        std::string model_type() const override { return "mock_spatial"; }
        std::string hf_architecture() const override { return "MockSpatialForCausalLM"; }
        int vocab_size() const override { return 256; }
        const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_; }
        int num_layers() const override { return 4; }
        int hidden_size() const override { return 256; }
        int max_position_embeddings() const override { return 4096; }
        ModelTopologySpec topology_spec() const override { return {{4, 8}, true, 16, false, ""}; }
        ModelCacheSpec cache_spec() const override { return ModelCacheSpec{}; }
        EngineCapabilities capabilities() const override {
            EngineCapabilities c;
            c.max_spec_block = 8;
            c.spatial_dual_queue = true;
            c.elastic_ragged_spec = true;
            return c;
        }
        SpatialPartitionPlan spatial_plan() const override { return sp_; }
        void load() override {}
        std::string default_reasoning_parser() const override { return "think_tag"; }
        std::string default_tool_call_parser() const override { return "mimo_xml"; }
        std::vector<int32_t> encode_text(std::string_view t) const override {
            std::vector<int32_t> ids;
            for (unsigned char c : t) if (c != 0) ids.push_back(c);
            return ids;
        }
        std::string decode_tokens(const std::vector<int32_t>& ids, bool) const override {
            std::string s;
            for (int32_t id : ids) if (id > 0 && id < 256) s.push_back(static_cast<char>(id));
            return s;
        }
        PreparedInputs prepare_chat_inputs(const Json&, const Json&, bool, bool) const override { return {}; }
        StepOutput prefill_chunk(GenerationRequest&, int, int, bool is_last, bool) override {
            StepOutput o;
            if (is_last) { o.next_token_ids = {'P'}; o.draft_next_tokens = {'a','b','c','d','e','f','g'}; }
            return o;
        }
        std::pair<bool, StepOutput> prefill_chunk_sliced(
            GenerationRequest& req, int, int, bool is_last, int max_layers, ExecutionLane lane, bool gate) override {
            if (lane != ExecutionLane::FullChip) {
                assert(lane == (decode_bs_ < 16 ? ExecutionLane::SpatialBulk : ExecutionLane::SpatialBulkWide));
                ++spatial_bulk_calls;
            }
            assert(gate == (lane != ExecutionLane::FullChip && gate_enabled_));
            int next_l = std::min(48, req.prefill_layer_cursor + std::max(1, max_layers));
            if (next_l < 48) {
                req.prefill_layer_cursor = next_l;
                bulk_running_ = (lane != ExecutionLane::FullChip);
                return {false, StepOutput{}};
            }
            req.prefill_layer_cursor = 0;
            bulk_running_ = false;
            StepOutput o;
            if (is_last) { o.next_token_ids = {'P'}; o.draft_next_tokens = {'a','b','c','d','e','f','g'}; }
            return {true, o};
        }
        bool is_bulk_slice_running() const override { return bulk_running_.load(); }
        StepOutput spec_decode_step(GenerationRequest&, int, ExecutionLane lane) override {
            record_decode(lane);
            StepOutput o;
            o.step_ms = lane == ExecutionLane::FullChip ? 1.0 : 1.25;
            o.next_token_ids = {'E'};
            o.used_aql_switch = true;
            o.spec_steps_executed = 1;
            o.draft_next_tokens = {'a','b','c','d','e','f','g'};
            return o;
        }
        bool supports_gpu_resident_batch(const std::vector<GenerationRequest*>& reqs) const override {
            return reqs.size() >= 2 && reqs.size() <= 32;
        }
        bool spec_decode_batch_launch_async(const std::vector<GenerationRequest*>& reqs, int,
                                            const ElasticSpecPlan*, ExecutionLane lane) override {
            record_decode(lane);
            for (auto* r : reqs) {
                auto& out = pending_[r->request_id];
                out.next_token_ids = {'B'};
                out.step_ms = lane == ExecutionLane::FullChip ? 2.0 : 2.5;
            }
            return true;
        }
        std::unordered_map<std::string, StepOutput> spec_decode_batch_collect_async() override {
            return std::exchange(pending_, {});
        }
        std::unordered_map<std::string, StepOutput> decode_step(const std::vector<GenerationRequest*>& reqs) override {
            std::unordered_map<std::string, StepOutput> out;
            for (auto* r : reqs) { StepOutput o; o.next_token_ids = {'D'}; out.emplace(r->request_id, std::move(o)); }
            return out;
        }
        std::atomic<int> spatial_bulk_calls{0};
        std::atomic<int> spatial_exp_calls{0};
        std::atomic<int> fullchip_exp_calls{0};
    private:
        void record_decode(ExecutionLane lane) {
            if (bulk_running_) {
                assert(lane == (decode_bs_ < 16 ? ExecutionLane::SpatialExpress : ExecutionLane::SpatialExpressWide));
                ++spatial_exp_calls;
                bulk_running_ = false;
            } else {
                assert(lane == ExecutionLane::FullChip);
                ++fullchip_exp_calls;
            }
        }
        int decode_bs_;
        bool gate_enabled_;
        std::unordered_map<std::string, StepOutput> pending_;
        std::unordered_set<int32_t> eos_;
        SpatialPartitionPlan sp_;
        std::atomic<bool> bulk_running_{false};
    };
    for (int decode_bs : {1, 16}) {
        LaminarConfig scfg;
        scfg.kv_pool_tokens = 16384;
        scfg.enable_prefix_cache = false;
        scfg.enable_spatial_partition = true;
        scfg.enable_piggyback = false;
        scfg.prefill_slice_layers = 8;
        scfg.mode2_prefill_chunk_size = 4096;
        scfg.enable_bulk_phase_gate = decode_bs == 1;
        SpatialMockModel smodel(decode_bs, /*gate_enabled=*/false);
        LaminarScheduler sched(scfg, smodel);
        std::atomic<int> done_cnt{0};
        auto mk = [&](const std::string& id, int plen, int mt) {
            auto r = std::make_shared<GenerationRequest>();
            r->request_id = id;
            r->prompt_token_ids.assign(static_cast<size_t>(plen), 66);
            r->sampling.temperature = 0.0f;
            r->sampling.max_tokens = mt;
            r->parse_chat = false;
            r->on_delta = [&](const EngineOutputDelta&, bool done) { if (done) done_cnt.fetch_add(1); };
            return r;
        };
        // FIFO admission before start makes both overlap and post-prefill FullChip decode deterministic.
        for (int b = 0; b < decode_bs; ++b) sched.submit(mk("sp_dec" + std::to_string(b), 32, 24));
        sched.submit(mk("sp_bulk", 4096, 1));
        sched.start();
        auto t0 = std::chrono::steady_clock::now();
        while (done_cnt.load() < decode_bs + 1) {
            assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        sched.stop();
        auto metrics = sched.snapshot_metrics();
        assert(metrics.at("dual_queue_mode").as_string() == "spatial_phase_split");
        assert(metrics.at("dual_queue_switches").as_int() == 0 && metrics.at("dual_queue_reprobes").as_int() == 0);
        assert(metrics.at(decode_bs == 1 ? "fullchip_solo_ms" : "fullchip_batch_ms").as_double() > 0.0);
        assert(metrics.at(decode_bs == 1 ? "spatial_solo_ms" : "spatial_batch_ms").as_double() > 0.0);
        const int expected_slices = (decode_bs == 1) ? 16 : 6;
        assert(smodel.spatial_bulk_calls.load() == expected_slices);
        assert(smodel.spatial_exp_calls.load() == expected_slices - 1);  // One decode for each non-final slice.
        assert(smodel.fullchip_exp_calls.load() >= 2); // Before the first slice and after the final slice.
    }

    // 5. Live GPU verification of Elastic-W ragged batch_build_verify_inputs_gpu + accumulate_expert_affinity_gpu!
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) == hipSuccess && ndev >= 1) {
        auto check_hip = [](hipError_t err) {
            if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
        };
        check_hip(hipSetDevice(0));
        // In-order launches on one device test both paths without relying on host/GPU timing.
        uint32_t* d_gate = nullptr;
        uint64_t* d_stats = nullptr;
        uint64_t stats[4]{};
        check_hip(hipMalloc(&d_gate, sizeof(*d_gate)));
        check_hip(hipMalloc(&d_stats, sizeof(stats)));
        check_hip(hipMemset(d_stats, 0, sizeof(stats)));
        check_hip(hipMemset(d_gate, 0xff, sizeof(*d_gate)));
        gpu::decode_gate_set(d_gate, 0, nullptr);
        gpu::bulk_phase_gate_wait(d_gate, 200, d_stats, nullptr);
        check_hip(hipMemcpy(stats, d_stats, sizeof(stats), hipMemcpyDeviceToHost));
        assert(stats[3] == 1 && stats[0] == 0 && stats[1] == 0 && stats[2] == 0);
        gpu::decode_gate_set(d_gate, 1, nullptr);
        gpu::bulk_phase_gate_wait(d_gate, 200, d_stats, nullptr);
        check_hip(hipMemcpy(stats, d_stats, sizeof(stats), hipMemcpyDeviceToHost));
        assert(stats[0] == 1 && stats[2] == 1 && stats[1] > 0 && stats[3] == 1);
        check_hip(hipFree(d_stats));
        check_hip(hipFree(d_gate));
        constexpr int B_pad = 4, W = 8, max_pos = 64, topk = 8;
        int32_t *d_r2t = nullptr, *d_pref = nullptr, *d_cand = nullptr, *d_act = nullptr, *d_vr = nullptr;
        gpu::GpuSamplingParam* d_sp = nullptr;
        int64_t *d_tids = nullptr, *d_pos = nullptr, *d_loc = nullptr;
        int32_t *d_loc32 = nullptr, *d_kvs = nullptr, *d_kvo = nullptr, *d_swas = nullptr, *d_swao = nullptr, *d_qo = nullptr;
        int32_t* d_moe_ids = nullptr;
        float* d_ep_hist = nullptr;
        uint64_t* d_hot_mask = nullptr;
        (void)hipMalloc(&d_r2t, B_pad * max_pos * 4);
        (void)hipMalloc(&d_pref, B_pad * 4);
        (void)hipMalloc(&d_cand, B_pad * 8 * 4);
        (void)hipMalloc(&d_act, 4);
        (void)hipMalloc(&d_vr, 4);
        (void)hipMalloc(&d_sp, B_pad * sizeof(gpu::GpuSamplingParam));
        (void)hipMalloc(&d_tids, B_pad * W * 8);
        (void)hipMalloc(&d_pos, B_pad * W * 8);
        (void)hipMalloc(&d_loc, B_pad * W * 8);
        (void)hipMalloc(&d_loc32, B_pad * W * 4);
        (void)hipMalloc(&d_kvs, B_pad * max_pos * 4);
        (void)hipMalloc(&d_kvo, (B_pad + 1) * 4);
        (void)hipMalloc(&d_swas, B_pad * max_pos * 4);
        (void)hipMalloc(&d_swao, (B_pad + 1) * 4);
        (void)hipMalloc(&d_qo, (B_pad + 1) * 4);
        (void)hipMalloc(&d_moe_ids, B_pad * W * topk * 4);
        (void)hipMalloc(&d_ep_hist, B_pad * 4 * sizeof(float));
        (void)hipMalloc(&d_hot_mask, B_pad * 4 * sizeof(uint64_t));

        std::vector<int32_t> h_r2t(B_pad * max_pos);
        for (int i = 0; i < B_pad * max_pos; ++i) h_r2t[i] = i + 1;
        int32_t h_pref[4] = {10, 12, 14, 16};
        int32_t h_cand[32]{};
        for (int b = 0; b < 4; ++b) for (int j = 0; j < 8; ++j) h_cand[b * 8 + j] = 1000 + b * 10 + j;
        int32_t h_act = 4;
        gpu::GpuSamplingParam h_sp[4]{};
        // Per-request ragged widths: [8, 4, 2, 6] -> total_active = 20 (vs uniform 32 = 37.5% trimmed!)
        int req_ws[4] = {8, 4, 2, 6};
        for (int b = 0; b < 4; ++b) h_sp[b].flags = 1u | 2u | 4u | (static_cast<uint32_t>(req_ws[b]) << 8);

        (void)hipMemcpy(d_r2t, h_r2t.data(), B_pad * max_pos * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_pref, h_pref, 16, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_cand, h_cand, 128, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_act, &h_act, 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_sp, h_sp, sizeof(h_sp), hipMemcpyHostToDevice);

        gpu::batch_build_verify_inputs_gpu(
            d_r2t, max_pos, d_pref, d_cand, d_sp, d_act, B_pad, W, 128, nullptr, 0,
            d_tids, d_pos, d_loc, d_loc32, nullptr, nullptr,
            d_kvs, d_kvo, d_swas, d_swao, d_qo, nullptr, nullptr, nullptr, d_vr);

        // Build deterministic moe_ids: req b routes exclusively to EP rank b!
        std::vector<int32_t> h_mids(B_pad * W * topk, 0);
        int row = 0;
        for (int b = 0; b < 4; ++b) {
            for (int j = 0; j < req_ws[b]; ++j, ++row) {
                for (int k = 0; k < topk; ++k) h_mids[row * topk + k] = b * 64 + k;
            }
        }
        (void)hipMemcpy(d_moe_ids, h_mids.data(), h_mids.size() * 4, hipMemcpyHostToDevice);
        gpu::accumulate_expert_affinity_gpu(d_moe_ids, d_qo, B_pad, W, topk, 256, /*ep_size=*/4, d_ep_hist, d_hot_mask, nullptr);
        (void)hipDeviceSynchronize();

        int32_t out_vr = 0;
        int32_t out_qo[5]{};
        float out_hist[16]{};
        uint64_t out_mask[16]{};
        (void)hipMemcpy(&out_vr, d_vr, 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(out_qo, d_qo, 20, hipMemcpyDeviceToHost);
        (void)hipMemcpy(out_hist, d_ep_hist, sizeof(out_hist), hipMemcpyDeviceToHost);
        (void)hipMemcpy(out_mask, d_hot_mask, sizeof(out_mask), hipMemcpyDeviceToHost);

        assert(out_vr == 20);
        assert(out_qo[0] == 0 && out_qo[1] == 8 && out_qo[2] == 12 && out_qo[3] == 14 && out_qo[4] == 20);
        for (int b = 0; b < 4; ++b) {
            assert(out_hist[b * 4 + b] > 0.99f);
            assert(out_mask[b * 4 + b] == 0xFFULL);
        }

        // Also verify EP8 expert-affinity histogram (8 ranks, 32 experts/rank) + silu_mul_to_fp8_fnuz(inter=2048)!
        float* d_ep8_hist = nullptr;
        (void)hipMalloc(&d_ep8_hist, B_pad * 8 * sizeof(float));
        std::vector<int32_t> h_mids8(B_pad * W * topk, 0);
        row = 0;
        for (int b = 0; b < 4; ++b) {
            int target_ep = b + 4;  // Test upper EP8 ranks 4, 5, 6, 7!
            for (int j = 0; j < req_ws[b]; ++j, ++row) {
                for (int k = 0; k < topk; ++k) h_mids8[row * topk + k] = target_ep * 32 + k;
            }
        }
        (void)hipMemcpy(d_moe_ids, h_mids8.data(), h_mids8.size() * 4, hipMemcpyHostToDevice);
        gpu::accumulate_expert_affinity_gpu(d_moe_ids, d_qo, B_pad, W, topk, 256, /*ep_size=*/8, d_ep8_hist, d_hot_mask, nullptr);
        float out_hist8[32]{};
        (void)hipMemcpy(out_hist8, d_ep8_hist, sizeof(out_hist8), hipMemcpyDeviceToHost);
        for (int b = 0; b < 4; ++b) {
            assert(out_hist8[b * 8 + (b + 4)] > 0.99f);
            assert(out_hist8[b * 8 + b] == 0.0f);
        }
        (void)hipFree(d_ep8_hist);

        uint16_t* d_gu2048 = nullptr;
        uint8_t* d_fp8_2048 = nullptr;
        float* d_sc_2048 = nullptr;
        (void)hipMalloc(&d_gu2048, 2 * 4096 * sizeof(uint16_t));
        (void)hipMalloc(&d_fp8_2048, 2 * 2048);
        (void)hipMalloc(&d_sc_2048, 2 * sizeof(float));
        (void)hipMemset(d_gu2048, 0, 2 * 4096 * sizeof(uint16_t));
        gpu::silu_mul_to_fp8_fnuz(d_gu2048, d_fp8_2048, d_sc_2048, 2, 2048, nullptr);
        check_hip(hipDeviceSynchronize());
        (void)hipFree(d_gu2048); (void)hipFree(d_fp8_2048); (void)hipFree(d_sc_2048);
        assert(gpu::batch_verify_ipc_bytes(8) == 2 * gpu::batch_verify_ipc_bytes(4));

        (void)hipFree(d_r2t); (void)hipFree(d_pref); (void)hipFree(d_cand); (void)hipFree(d_act); (void)hipFree(d_vr);
        (void)hipFree(d_sp); (void)hipFree(d_tids); (void)hipFree(d_pos); (void)hipFree(d_loc); (void)hipFree(d_loc32);
        (void)hipFree(d_kvs); (void)hipFree(d_kvo); (void)hipFree(d_swas); (void)hipFree(d_swao); (void)hipFree(d_qo);
        (void)hipFree(d_moe_ids); (void)hipFree(d_ep_hist); (void)hipFree(d_hot_mask);
    }
    std::printf("  [PASS] test_laminar3_execution_contract (Spatial Dual-Queue + Elastic-W ragged GPU + Expert-Affinity DP4/EP8/silu2048)\n");
}

void test_model_package_plugin_contract() {
    namespace fs = std::filesystem;
    fs::path plugin_so = fs::path("build") / "models" / "liblaminar_model_mimo_v2.so";
    fs::path manifest_json = fs::path("build") / "models" / "mimo_v2.manifest.json";
    assert(fs::exists(plugin_so));
    assert(fs::exists(manifest_json));

    // 1. Verify ABI version rejection directly via exported C symbol
    void* h = dlopen(plugin_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    assert(h != nullptr);
    auto init_fn = reinterpret_cast<ModelPluginInitFn>(dlsym(h, MODEL_PLUGIN_INIT_SYMBOL));
    assert(init_fn != nullptr);
    ModelRegistry temp_reg;
    assert(init_fn(&temp_reg, MODEL_PACKAGE_ABI_VERSION + 99u) != 0);
    assert(temp_reg.list_packages().empty());
    assert(init_fn(&temp_reg, MODEL_PACKAGE_ABI_VERSION) == 0);
    assert(temp_reg.has_package("mimo_v2"));
    assert(temp_reg.architecture_table().at("MiMoV2ForCausalLM") == "mimo_v2");
    assert(temp_reg.model_type_table().at("mimo_v2") == "mimo_v2");
    dlclose(h);

    // 2. Verify lazy manifest indexing -> HF architecture lookup selects & dlopens ONLY the matching plugin!
    ModelRegistry lazy_reg;
    int n_idx = lazy_reg.index_manifests_from_dir((fs::path("build") / "models").string());
    assert(n_idx >= 1);
    assert(lazy_reg.registrations().empty());  // Manifest indexed WITHOUT dlopen!

    Json cfg_by_arch = Json::parse(R"({"architectures": ["MiMoV2ForCausalLM"], "model_type": "other"})");
    auto res_arch = lazy_reg.resolve(cfg_by_arch);
    assert(res_arch.package_name == "mimo_v2");
    assert(res_arch.matched_by == "architecture:MiMoV2ForCausalLM");
    assert(lazy_reg.has_package("mimo_v2"));   // Lazy-loaded on demand!

    // 3. Fallback by model_type when architectures[] is absent
    Json cfg_by_mt = Json::parse(R"({"model_type": "mimo_v2"})");
    auto res_mt = lazy_reg.resolve(cfg_by_mt);
    assert(res_mt.package_name == "mimo_v2");
    assert(res_mt.matched_by == "model_type:mimo_v2");

    // 4. Unknown HF architecture throws informative error listing known lookup table
    bool threw = false;
    try {
        (void)lazy_reg.resolve(Json::parse(R"({"architectures": ["UnknownArchForCausalLM"], "model_type": "unknown"})"));
    } catch (const std::exception& e) {
        threw = (std::string(e.what()).find("MiMoV2ForCausalLM->mimo_v2") != std::string::npos);
    }
    assert(threw);

    // 5. Idempotent plugin directory loading
    ModelRegistry& global_reg = ModelRegistry::instance();
    (void)global_reg.load_plugins_from_dir((fs::path("build") / "models").string(), /*eager=*/true);
    assert(global_reg.has_package("mimo_v2"));
    assert(global_reg.load_plugin(plugin_so.string()) == 0);
    std::printf("  [PASS] test_model_package_plugin_contract (ABI v%u HF-arch lookup table, lazy manifest dlopen, fallback & mismatch guards)\n",
                MODEL_PACKAGE_ABI_VERSION);
}

void test_hf_hub_resolution_and_cache() {
    namespace fs = std::filesystem;
    // 1. Repo spec detection & parsing
    assert(is_hf_repo_spec("XiaomiMiMo/MiMo-V2-Flash"));
    assert(is_hf_repo_spec("XiaomiMiMo/MiMo-V2-Flash@main"));
    assert(is_hf_repo_spec("hf://XiaomiMiMo/MiMo-V2-Flash@v1.0"));
    assert(is_hf_repo_spec("https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/tree/abc123"));
    assert(!is_hf_repo_spec("/root/furnace-test/models/MiMo-V2.6-Flash-MOPD"));
    assert(!is_hf_repo_spec("./local/model"));
    assert(!is_hf_repo_spec("just_a_single_word"));

    auto s1 = parse_hf_repo_spec("hf://XiaomiMiMo/MiMo-V2-Flash@deadbeef");
    assert(s1.repo_id == "XiaomiMiMo/MiMo-V2-Flash" && s1.revision == "deadbeef");
    auto s2 = parse_hf_repo_spec("https://huggingface.co/org/repo/tree/rev-2");
    assert(s2.repo_id == "org/repo" && s2.revision == "rev-2");

    // 2. Runtime file filtering
    assert(is_hf_model_runtime_file("config.json", true));
    assert(is_hf_model_runtime_file("model-00001-of-00002.safetensors", true));
    assert(is_hf_model_runtime_file("dflash/mask_embedding.pt", true));
    assert(is_hf_model_runtime_file("tokenizer.json", true));
    assert(!is_hf_model_runtime_file("README.md", true));
    assert(!is_hf_model_runtime_file("assets/arch.png", true));
    assert(!is_hf_model_runtime_file("pytorch_model.bin", true));
    assert(is_hf_model_runtime_file("pytorch_model.bin", false));
    assert(!is_hf_model_runtime_file("../escape.json", true));

    // 3. Offline cache resolution (standard HF Hub cache layout: models--org--repo/{refs,blobs,snapshots})
    fs::path tmp_cache = fs::temp_directory_path() / ("laminar_hf_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp_cache);
    fs::path repo_root = tmp_cache / "models--demo--tiny-mimo";
    fs::create_directories(repo_root / "blobs");
    fs::create_directories(repo_root / "refs");
    fs::create_directories(repo_root / "snapshots" / "0123456789abcdef0123456789abcdef01234567");
    {
        std::ofstream(repo_root / "refs" / "main") << "0123456789abcdef0123456789abcdef01234567";
        std::ofstream(repo_root / "blobs" / "cfgblob") << R"({"architectures":["MiMoV2ForCausalLM"],"model_type":"mimo_v2"})";
        fs::create_symlink("../../blobs/cfgblob",
                           repo_root / "snapshots" / "0123456789abcdef0123456789abcdef01234567" / "config.json");
    }
    HfHubOptions opts;
    opts.cache_dir = tmp_cache.string();
    opts.offline = true;
    HfResolvedRepo res = hf_resolve_config_only("demo/tiny-mimo", opts);
    assert(res.from_cache_only);
    assert(res.commit_sha == "0123456789abcdef0123456789abcdef01234567");
    assert(fs::exists(fs::path(res.snapshot_dir) / "config.json"));

    // 4. Live HF Hub end-to-end download + cache hit (tiny 450KB public repo -> verifies real API + blob symlinks)
    HfHubOptions live_opts;
    live_opts.cache_dir = tmp_cache.string();
    live_opts.offline = false;
    live_opts.max_concurrency = 4;
    HfResolvedRepo live = hf_resolve_config_only("hf-internal-testing/tiny-random-gpt2", live_opts);
    assert(live.commit_sha.size() == 40);
    assert(fs::exists(fs::path(live.snapshot_dir) / "config.json"));
    // Verify config-only phase did NOT download model.safetensors yet (fail-fast architecture gate!)
    assert(!fs::exists(fs::path(live.snapshot_dir) / "model.safetensors"));
    // Now run Phase 2 snapshot download & verify safetensors + cache reuse
    hf_download_snapshot_files(live, live_opts);
    assert(fs::exists(fs::path(live.snapshot_dir) / "model.safetensors"));
    assert(fs::is_symlink(fs::path(live.snapshot_dir) / "model.safetensors"));
    // Offline hit immediately works against the downloaded HF cache
    live_opts.offline = true;
    HfResolvedRepo live_cached = hf_resolve_config_only("hf-internal-testing/tiny-random-gpt2", live_opts);
    assert(live_cached.snapshot_dir == live.snapshot_dir);

    fs::remove_all(tmp_cache);
    std::printf("  [PASS] test_hf_hub_resolution_and_cache (spec parser, filter, offline HF cache, live Hub config-first + parallel blob symlink download)\n");
}

void test_cli_parser_and_topology_contract() {
    // 1. Declarative CliParser: --flag val, --flag=val, aliases, toggles, choices, ranges, errors, auto-help
    LaminarConfig cfg;
    CliParser cli("Test CLI\n");
    cli.section("Core")
        .str({"--model-path"}, "<DIR>", cfg.model_path, "Model path")
        .choice({"--tp-size", "--tensor-parallel-size"}, "<4|8>", {"4", "8"},
                [&](const std::string& v) { cfg.tp_size = std::stoi(v); }, "TP size")
        .i32({"--port"}, "<PORT>", cfg.port, "Port", 1, 65535)
        .toggle({"--enable-dp-ep", "--enable-dp4-ep4"}, {"--disable-dp-ep", "--disable-dp4-ep4"},
                cfg.enable_dp4_ep4, "DP+EP")
        .list({"--model-plugin"}, "<PATH>", cfg.model_plugins, "Plugin");

    const char* argv_ok[] = {
        "laminar", "serve",
        "--model-path=/tmp/demo",
        "--tensor-parallel-size", "8",
        "--port=9001",
        "--disable-dp-ep",
        "--model-plugin", "a.so",
        "--model-plugin=b.so",
    };
    auto r_ok = cli.parse(static_cast<int>(std::size(argv_ok)), argv_ok, 2);
    assert(r_ok.ok());
    assert(cfg.model_path == "/tmp/demo");
    assert(cfg.tp_size == 8);
    assert(cfg.port == 9001);
    assert(!cfg.enable_dp4_ep4);
    assert(cfg.model_plugins.size() == 2 && cfg.model_plugins[0] == "a.so" && cfg.model_plugins[1] == "b.so");
    assert(cli.format_help().find("--tp-size") != std::string::npos);

    const char* argv_bad_tp[] = {"laminar", "serve", "--tp-size", "2"};
    assert(cli.parse(4, argv_bad_tp, 2).status == CliParser::Status::Error);
    const char* argv_bad_port[] = {"laminar", "serve", "--port", "99999"};
    assert(cli.parse(4, argv_bad_port, 2).status == CliParser::Status::Error);
    const char* argv_help[] = {"laminar", "serve", "--help"};
    assert(cli.parse(3, argv_help, 2).help());

    // 2. ModelPackage 4-GPU & 8-GPU topology contract enforcement!
    class PolicyTestModel final : public ModelPackage {
    public:
        explicit PolicyTestModel(ModelTopologySpec spec) : spec_(std::move(spec)) { eos_.insert(0); }
        std::string model_type() const override { return "policy_test"; }
        std::string hf_architecture() const override { return "PolicyTestForCausalLM"; }
        int vocab_size() const override { return 1024; }
        const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_; }
        int num_layers() const override { return 32; }
        int hidden_size() const override { return 4096; }
        int max_position_embeddings() const override { return 131072; }
        ModelTopologySpec topology_spec() const override { return spec_; }
        EngineCapabilities capabilities() const override { return EngineCapabilities{}; }
        ModelCacheSpec cache_spec() const override { return ModelCacheSpec{}; }
        void load() override {}
        std::string default_reasoning_parser() const override { return ""; }
        std::string default_tool_call_parser() const override { return ""; }
        std::vector<int32_t> encode_text(std::string_view) const override { return {}; }
        std::string decode_tokens(const std::vector<int32_t>&, bool) const override { return ""; }
        PreparedInputs prepare_chat_inputs(const Json&, const Json&, bool, bool) const override { return {}; }
        StepOutput prefill_chunk(GenerationRequest&, int, int, bool, bool) override { return {}; }
        std::unordered_map<std::string, StepOutput> decode_step(const std::vector<GenerationRequest*>&) override { return {}; }
    private:
        ModelTopologySpec spec_;
        std::unordered_set<int32_t> eos_;
    };

    auto expect_throw = [](auto&& fn) {
        bool threw = false;
        try { fn(); } catch (const std::exception&) { threw = true; }
        assert(threw);
    };

    // Case A: Fits on 4 GPUs and supports {4, 8} -> PASS for both 4 and 8, reject 2
    PolicyTestModel m_both({{4, 8}, true, 360, true, ""});
    validate_model_package_contract(m_both, 4);
    validate_model_package_contract(m_both, 8);
    expect_throw([&]() { validate_model_package_contract(m_both, 2); });

    // Case B: Only supports {4} (missing 8 GPUs) -> REJECTED!
    PolicyTestModel m_tp4_only({{4}, true, 360, false, ""});
    expect_throw([&]() { validate_model_package_contract(m_tp4_only, 4); });

    // Case C: Fits on 4 GPUs (fits_on_4_gpus=true) but omits 4 GPUs ({8} only) -> REJECTED!
    PolicyTestModel m_lazy_tp8({{8}, true, 360, false, ""});
    expect_throw([&]() { validate_model_package_contract(m_lazy_tp8, 8); });

    // Case D: Does NOT fit on 4 GPUs ({8} only) WITHOUT reason/VRAM justification -> REJECTED!
    PolicyTestModel m_unjustified_tp8({{8}, false, 0, false, ""});
    expect_throw([&]() { validate_model_package_contract(m_unjustified_tp8, 8); });

    // Case E: Frontier 1T+ model that does NOT fit on 4 GPUs ({8} only WITH VRAM + reason) -> PASS at 8, clear error at 4!
    PolicyTestModel m_huge_tp8({{8}, false, 1400, true, "weights (1.4 TB) exceed 4x256GB VRAM"});
    validate_model_package_contract(m_huge_tp8, 8);
    expect_throw([&]() { validate_model_package_contract(m_huge_tp8, 4); });

    std::printf("  [PASS] test_cli_parser_and_topology_contract (declarative CliParser + enforced 4&8-GPU / 8-only-if->4-GPU policy)\n");
}

void test_second_architecture_public_contract_and_conformance() {
    // Proves a completely distinct second architecture (e.g. GLM/DeepSeek-style MTP-4 MoE + recurrent hybrid state,
    // max_spec_block=4, buckets={2,3,4}, non-AQL `used_spec_decode=true`, custom `plan_elastic_spec()`,
    // layer-sliced prefill, shadow streaming, DP+EP finish hook, and `effective_state_pool_slots()`) works
    // end-to-end strictly against Laminar's public headers with ZERO MiMo assumptions!
    class SyntheticMtp4HybridModel final : public ModelPackage {
    public:
        SyntheticMtp4HybridModel() { eos_.insert(2); }
        std::string model_type() const override { return "synthetic_mtp4_moe"; }
        std::string hf_architecture() const override { return "SyntheticMtp4MoeForCausalLM"; }
        int vocab_size() const override { return 4096; }
        const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_; }
        int num_layers() const override { return 24; }
        int hidden_size() const override { return 6144; }
        int max_position_embeddings() const override { return 131072; }
        ModelTopologySpec topology_spec() const override {
            return ModelTopologySpec{{4, 8}, true, 240, true, ""};
        }
        EngineCapabilities capabilities() const override {
            EngineCapabilities c{};
            c.num_layers = 24;
            c.num_experts = 128;
            c.ep_size = 8;
            c.max_spec_block = 4;               // MTP-3 -> verify width W=4 (NOT 8!)
            c.max_batch_size = 32;
            c.max_spec_burst_steps = 3;
            c.dp_ep_min_bs = 33;
            c.dp_ep_max_bs = 128;
            c.spatial_max_tp_bs = 16;
            c.piggyback_max_decode_seqs = 16;
            c.piggyback_max_total_tokens = 1024;
            c.spec_width_buckets = {2, 3, 4};   // Architecture-specific graph buckets!
            c.elastic_ragged_spec = true;
            c.expert_affinity_weaving = true;
            c.gpu_resident_burst = true;
            c.dp_ep_gpu_resident = true;
            return c;
        }
        ModelCacheSpec cache_spec() const override {
            ModelCacheSpec s{};
            s.num_transfer_layers = 24;
            s.has_full_attention = true;
            s.has_recurrent_state = true;
            s.kv_groups.push_back({"full_attn", 16, 4096, -1});
            s.state_groups.push_back({"deltanet_ssm", 8, 65536, 64});
            return s;
        }
        int effective_kv_pool_tokens() const override { return 8192; }
        int effective_state_pool_slots() const override { return 40; }
        bool plan_elastic_spec(
            const std::vector<GenerationRequest*>& reqs,
            const LaminarConfig&,
            double,
            ElasticSpecPlan& out_plan) const override {
            plan_elastic_calls_++;
            out_plan.req_w.clear();
            out_plan.max_w = 2;
            for (auto* r : reqs) {
                int w = (r->accept_ema >= 2.5) ? 4 : 3;
                out_plan.req_w.push_back(w);
                out_plan.max_w = std::max(out_plan.max_w, w);
            }
            return true;
        }
        void load() override {}
        std::string default_reasoning_parser() const override { return "think_tag"; }
        std::string default_tool_call_parser() const override { return ""; }
        std::vector<int32_t> encode_text(std::string_view text) const override {
            std::vector<int32_t> ids;
            for (unsigned char ch : text) ids.push_back(10 + (static_cast<int32_t>(ch) % 200));
            if (ids.empty()) ids.push_back(10);
            return ids;
        }
        std::string decode_tokens(const std::vector<int32_t>& ids, bool) const override {
            std::string s;
            for (int32_t id : ids) s += static_cast<char>('a' + (id % 26));
            return s;
        }
        PreparedInputs prepare_chat_inputs(const Json& msgs, const Json&, bool, bool) const override {
            PreparedInputs p;
            std::string acc = "sys:";
            if (msgs.is_array()) {
                for (const auto& m : msgs.as_array()) {
                    if (m.contains("content") && m["content"].is_string()) acc += m["content"].as_string();
                }
            }
            p.prompt_token_ids = encode_text(acc);
            return p;
        }
        StepOutput prefill_chunk(
            GenerationRequest& req, int chunk_start, int chunk_end, bool is_last_chunk, bool) override {
            // Verify slot-0 reservation invariant & active_state_slot validity
            for (int p = chunk_start; p < chunk_end; ++p) {
                assert(p < static_cast<int>(req.kv_slot_ids.size()) && req.kv_slot_ids[p] >= 1);
            }
            assert(req.active_state_slot >= 0 && req.active_state_slot < effective_state_pool_slots());
            StepOutput out;
            out.step_ms = 1.2;
            if (is_last_chunk) {
                out.next_token_ids = {100};
                out.draft_next_tokens = {101, 102, 103};  // W-1 = 3
            }
            return out;
        }
        std::pair<bool, StepOutput> prefill_chunk_sliced(
            GenerationRequest& req, int chunk_start, int chunk_end, bool is_last_chunk,
            int max_layers, ExecutionLane, bool) override {
            int next_l = std::min(num_layers(), req.prefill_layer_cursor + std::max(1, max_layers));
            if (next_l < num_layers()) {
                req.prefill_layer_cursor = next_l;
                StepOutput partial;
                partial.step_ms = 0.5;
                return {false, partial};
            }
            req.prefill_layer_cursor = 0;
            return {true, prefill_chunk(req, chunk_start, chunk_end, is_last_chunk, false)};
        }
        std::unordered_map<std::string, StepOutput> decode_step(
            const std::vector<GenerationRequest*>& reqs) override {
            std::unordered_map<std::string, StepOutput> outs;
            for (auto* r : reqs) {
                StepOutput o;
                o.next_token_ids = {120};
                o.step_ms = 0.8;
                outs.emplace(r->request_id, std::move(o));
            }
            return outs;
        }
        StepOutput spec_decode_step(GenerationRequest& req, int burst_steps, ExecutionLane) override {
            assert(static_cast<int>(req.kv_slot_ids.size()) >= req.total_len() + 4);
            StepOutput o;
            o.used_spec_decode = true;  // Strictly uses model-agnostic flag (NOT used_aql_switch!)
            o.spec_steps_executed = std::max(1, burst_steps);
            o.step_ms = 0.6;
            for (int s = 0; s < o.spec_steps_executed; ++s) {
                o.next_token_ids.push_back(200 + s * 2);
                o.next_token_ids.push_back(201 + s * 2);
            }
            o.accepted_count = static_cast<int>(o.next_token_ids.size());
            o.draft_next_tokens = {210, 211, 212};
            return o;
        }
        bool supports_gpu_resident_batch(const std::vector<GenerationRequest*>& reqs) const override {
            return !reqs.empty() && static_cast<int>(reqs.size()) <= 128;
        }
        bool spec_decode_batch_launch_async(
            const std::vector<GenerationRequest*>& reqs,
            int burst_steps,
            const ElasticSpecPlan* elastic,
            ExecutionLane) override {
            if (elastic) {
                assert(elastic->max_w >= 2 && elastic->max_w <= 4);  // NEVER snapped to MiMo {3,4,6,8} > 4!
                assert(elastic->req_w.size() == reqs.size());
                last_elastic_max_w_ = elastic->max_w;
            }
            inflight_ids_.clear();
            for (auto* r : reqs) inflight_ids_.push_back(r->request_id);
            inflight_burst_ = std::max(1, burst_steps);
            shadow_step_ = 0;
            return true;
        }
        bool spec_decode_batch_continue_async(int burst_steps) override {
            if (inflight_ids_.empty()) return false;
            // Shadow-streamed strictly from GPU/internal state (does NOT depend on req->output_token_ids!)
            inflight_burst_ = std::max(1, burst_steps);
            shadow_step_++;
            shadow_continue_calls_++;
            return true;
        }
        std::unordered_map<std::string, StepOutput> spec_decode_batch_collect_async() override {
            std::unordered_map<std::string, StepOutput> outs;
            for (const auto& id : inflight_ids_) {
                StepOutput o;
                o.used_spec_decode = true;
                o.spec_steps_executed = inflight_burst_;
                o.step_ms = 0.7;
                for (int s = 0; s < inflight_burst_; ++s) {
                    o.next_token_ids.push_back(300 + shadow_step_ * 4 + s);
                    o.next_token_ids.push_back(301 + shadow_step_ * 4 + s);
                }
                o.accepted_count = static_cast<int>(o.next_token_ids.size());
                o.draft_next_tokens = {350, 351, 352};
                outs.emplace(id, std::move(o));
            }
            return outs;
        }
        void on_request_finished(GenerationRequest&) override { finished_calls_++; }
        void on_requests_finished(const std::vector<GenerationRequest*>& reqs) override {
            finished_calls_ += static_cast<int>(reqs.size());
        }
        Json runtime_info() const override {
            Json j = Json::object();
            j["architecture"] = Json(hf_architecture());
            j["spec_type"] = Json("mtp4");
            return j;
        }

        mutable int plan_elastic_calls_ = 0;
        int shadow_continue_calls_ = 0;
        int finished_calls_ = 0;
        int last_elastic_max_w_ = 0;
    private:
        std::unordered_set<int32_t> eos_;
        std::vector<std::string> inflight_ids_;
        int inflight_burst_ = 1;
        int shadow_step_ = 0;
    };

    // 1. Run reusable ModelPackage conformance suite directly on our brand-new architecture!
    SyntheticMtp4HybridModel model;
    run_model_package_conformance_tests(model, 4);
    run_model_package_conformance_tests(model, 8);
    assert(model.shadow_continue_calls_ >= 1);
    assert(model.finished_calls_ >= 2);

    // 2. Drive the brand-new architecture through the real LaminarScheduler (multi-request speculative + shadow streaming)
    LaminarConfig cfg;
    cfg.tp_size = 8;
    cfg.max_num_seqs = 16;
    cfg.kv_pool_tokens = 256;       // Intentionally tiny to verify effective_kv_pool_tokens() = 8192 takes over!
    cfg.state_pool_slots = 4;       // Intentionally tiny to verify effective_state_pool_slots() = 40 takes over!
    cfg.enable_prefix_cache = true;
    cfg.enable_elastic_spec = true;
    cfg.spec_burst_steps = 2;
    LaminarScheduler sched(cfg, model);
    sched.start();

    std::atomic<int> done_cnt{0};
    for (int i = 0; i < 4; ++i) {
        auto req = std::make_shared<GenerationRequest>();
        req->request_id = "mtp4-req-" + std::to_string(i);
        req->prompt_token_ids = model.encode_text("hello second architecture " + std::to_string(i));
        req->sampling.temperature = 0.0f;
        req->sampling.max_tokens = 12;
        req->parse_chat = false;
        req->on_delta = [&](const EngineOutputDelta&, bool done) {
            if (done) done_cnt.fetch_add(1);
        };
        sched.submit(req);
    }
    for (int ms = 0; ms < 4000 && done_cnt.load() < 4; ++ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    sched.stop();
    assert(done_cnt.load() == 4);
    Json st = sched.snapshot_metrics();
    assert(st.at("kv_cache").at("total_slots").as_int() == 8191);                     // 8192 - 1 reserved slot 0
    assert(st.at("kv_cache").at("state_cache").at("gpu_total_slots").as_int() == 40); // From effective_state_pool_slots()!
    assert(st.at("spec_steps_total").as_int() > 0);                                   // Driven by `used_spec_decode=true` (NOT used_aql_switch!)
    assert(st.at("spec_accepted_tokens_total").as_int() >= 40);                       // 4 requests * ~12 tokens via MTP-4
    assert(model.plan_elastic_calls_ > 0);                                            // Custom model Elastic-W planner invoked by Scheduler!
    assert(model.last_elastic_max_w_ >= 2 && model.last_elastic_max_w_ <= 4);

    // 3. Verify `EngineCapabilities::snap_spec_width_bucket()` across arbitrary architecture bucket lists
    EngineCapabilities mtp_caps{};
    mtp_caps.max_spec_block = 4;
    mtp_caps.spec_width_buckets = {2, 3, 4};
    assert(mtp_caps.snap_spec_width_bucket(2) == 2);
    assert(mtp_caps.snap_spec_width_bucket(3) == 3);
    assert(mtp_caps.snap_spec_width_bucket(5) == 4);
    EngineCapabilities dflash_caps{};
    dflash_caps.max_spec_block = 8;
    dflash_caps.spec_width_buckets = {3, 4, 6, 8};
    assert(dflash_caps.snap_spec_width_bucket(2) == 3);
    assert(dflash_caps.snap_spec_width_bucket(5) == 6);
    assert(dflash_caps.snap_spec_width_bucket(7) == 8);
    EngineCapabilities open_caps{};
    open_caps.max_spec_block = 6;
    assert(open_caps.snap_spec_width_bucket(5) == 5);

    // 4. Verify reusable `GpuRuntime::run_hardware_autoprofile()` end-to-end on real GPU hardware!
    {
        laminar::rt::GpuRuntime rt;
        rt.init_devices(1);
        bool ok = rt.run_hardware_autoprofile();
        assert(ok);
        const auto& hw = rt.hardware_plan();
        assert(hw.valid && hw.num_gpus == 1 && hw.n_cus >= 64 && hw.num_xccs >= 1);
        assert(rt.spatial_cu_mask_valid());
        assert(rt.spatial_plan().decode_cus > 0 && rt.spatial_plan().bulk_cus > 0);
        assert(rt.lane_stream(0, ExecutionLane::SpatialExpress) != rt.stream(0));
        assert(rt.lane_stream(0, ExecutionLane::SpatialBulk) != rt.bulk_stream(0));
        assert(rt.lane_blas(0, ExecutionLane::SpatialExpress) != nullptr);
    }

    std::printf("  [PASS] test_second_architecture_public_contract_and_conformance (MTP-4 MoE + recurrent state + custom Elastic-W + shadow streaming + GpuRuntime autoprofile + conformance suite)\n");
}

void test_grammar_engine_and_schema_validation() {
    assert(LaminarConfig{}.max_seq_len == 131072);

    auto expect_invalid = [](auto&& fn) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    };

    // 1. Strict JSON Schema validator checks (valid + every invalid rejection class)
    GrammarEngine::validate_json_schema(Json::parse(R"({"type":"object","properties":{"a":{"type":"integer","minimum":0,"maximum":10},"b":{"type":"string","minLength":1,"maxLength":5,"pattern":"^[a-z]+$"},"c":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":3},"d":{"enum":["x","y"]}},"required":["a"]})"));
    GrammarEngine::validate_json_schema(Json::parse(R"({"type":["string","null"]})"));
    GrammarEngine::validate_json_schema(Json(true));
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"type":"bogus"})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"type":[]})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"type":["string","nope"]})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"type":"string","enum":[]})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"type":"string","pattern":123})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"type":"object","required":[123]})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"type":"array","minItems":5,"maxItems":2})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"type":"string","minLength":4,"maxLength":1})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"type":"number","minimum":10,"maximum":2})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"anyOf":[]})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"oneOf":[]})")); });
    expect_invalid([] { GrammarEngine::validate_json_schema(Json::parse(R"({"allOf":[]})")); });
    {
        std::string deep;
        for (int i = 0; i < 135; ++i) deep += "{\"items\":";
        deep += "{\"type\":\"integer\"}";
        for (int i = 0; i < 135; ++i) deep += "}";
        expect_invalid([&] { GrammarEngine::validate_json_schema(Json::parse(deep)); });
    }

    // 2. tool_choice constraint builder: none, auto, required (XML & Hermes JSON, parallel & single), named, invalid
    Json tools = Json::parse(R"([
        {"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}},
        {"type":"function","function":{"name":"echo","parameters":{"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"]}}}
    ])");
    assert(!GrammarEngine::build_tool_choice_constraint(tools, Json("none"), "mimo_xml", true, false).active());
    assert(!GrammarEngine::build_tool_choice_constraint(tools, Json("auto"), "mimo_xml", true, false).active());
    auto tc_req_xml = GrammarEngine::build_tool_choice_constraint(tools, Json("required"), "mimo_xml", true, true);
    assert(tc_req_xml.active() && tc_req_xml.kind == GrammarConstraintSpec::Kind::StructuralTag);
    assert(tc_req_xml.payload.find("qwen_xml") != std::string::npos);
    assert(tc_req_xml.payload.find("<think>") != std::string::npos);
    assert(tc_req_xml.payload.find("\"star\"") != std::string::npos);
    auto tc_req_single = GrammarEngine::build_tool_choice_constraint(tools, Json("required"), "mimo_xml", false, false);
    assert(tc_req_single.active() && tc_req_single.payload.find("\"star\"") == std::string::npos);
    auto tc_hermes = GrammarEngine::build_tool_choice_constraint(tools, Json("required"), "hermes_json", false, false);
    assert(tc_hermes.active() && tc_hermes.payload.find("arguments") != std::string::npos &&
           tc_hermes.payload.find("qwen_xml") == std::string::npos);
    auto tc_named = GrammarEngine::build_tool_choice_constraint(
        tools, Json::parse(R"({"type":"function","function":{"name":"echo"}})"), "mimo_xml", true, false);
    assert(tc_named.active() && tc_named.payload.find("<function=echo>") != std::string::npos &&
           tc_named.payload.find("<function=calc>") == std::string::npos);
    expect_invalid([&] {
        (void)GrammarEngine::build_tool_choice_constraint(
            tools, Json::parse(R"({"type":"function","function":{"name":"unknown_fn"}})"), "mimo_xml", true, false);
    });
    expect_invalid([&] { (void)GrammarEngine::build_tool_choice_constraint(tools, Json("bogus_mode"), "mimo_xml", true, false); });
    expect_invalid([&] { (void)GrammarEngine::build_tool_choice_constraint(tools, Json::object(), "mimo_xml", true, false); });

    // 3. XGrammar native compilation, masking, accept_token, rollback, and termination
    assert(GrammarEngine::available());
    std::vector<std::string> vocab = {
        "<|im_end|>", "{", "}", "[", "]", "\"", ":", ",", " ", "\n",
        "a", "b", "0", "1", "2", "true", "false", "null", "ok",
        "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<function=calc>", "</function>", "<parameter=a>", "</parameter>",
        "name", "arguments", "calc"
    };
    GrammarEngine eng(vocab, GrammarEngine::VocabEncoding::Raw, static_cast<int>(vocab.size()), {0}, false, 4);
    auto id_of = [&](const std::string& s) -> int32_t {
        for (size_t i = 0; i < vocab.size(); ++i) if (vocab[i] == s) return static_cast<int32_t>(i);
        assert(false);
        return -1;
    };

    // 3a. Rollback + bitmask verification on regex "[0-2]{2}"
    {
        GrammarConstraintSpec sp;
        sp.kind = GrammarConstraintSpec::Kind::Regex;
        sp.payload = "[0-2]{2}";
        auto m = eng.compile_matcher(sp);
        assert(m && !m->is_terminated());
        std::vector<int32_t> bm;
        assert(m->fill_next_token_bitmask(bm));
        auto bit = [&](int32_t id) { return ((static_cast<uint32_t>(bm[id >> 5]) >> (id & 31)) & 1u) != 0u; };
        assert(bit(id_of("0")) && bit(id_of("1")) && bit(id_of("2")));
        assert(!bit(id_of("a")) && !bit(id_of("<|im_end|>")));
        assert(m->accept_token(id_of("1")));
        assert(m->accept_token(id_of("2")));
        assert(m->fill_next_token_bitmask(bm));
        assert(bit(id_of("<|im_end|>")) && !bit(id_of("0")));
        m->rollback(1);
        assert(!m->is_terminated());
        assert(m->fill_next_token_bitmask(bm));
        assert(bit(id_of("0")) && !bit(id_of("<|im_end|>")));
        assert(m->accept_token(id_of("0")));
        assert(m->accept_token(id_of("<|im_end|>")));
        assert(m->is_terminated());
    }

    // 3b. EBNF compilation + thinking-prefix wrapping + invalid EBNF/regex/ref rejection
    {
        GrammarConstraintSpec eb;
        eb.kind = GrammarConstraintSpec::Kind::Ebnf;
        eb.payload = "root ::= \"a\" \"b\"";
        eb.allow_thinking_prefix = true;
        auto m = eng.compile_matcher(eb);
        assert(m->accept_token(id_of("<think>")));
        assert(m->accept_token(id_of("ok")));
        assert(m->accept_token(id_of("</think>")));
        assert(m->accept_token(id_of("\n")));
        assert(m->accept_token(id_of("a")));
        assert(m->accept_token(id_of("b")));
        assert(m->accept_token(id_of("<|im_end|>")));
        assert(m->is_terminated());
    }
    expect_invalid([&] {
        GrammarConstraintSpec bad; bad.kind = GrammarConstraintSpec::Kind::Regex; bad.payload = "[unclosed";
        (void)eng.compile_matcher(bad);
    });
    expect_invalid([&] {
        GrammarConstraintSpec bad; bad.kind = GrammarConstraintSpec::Kind::Ebnf; bad.payload = "not valid ebnf ===";
        (void)eng.compile_matcher(bad);
    });
    expect_invalid([&] {
        GrammarConstraintSpec bad; bad.kind = GrammarConstraintSpec::Kind::Choice;
        (void)eng.compile_matcher(bad);
    });
    expect_invalid([&] {
        GrammarConstraintSpec bad; bad.kind = GrammarConstraintSpec::Kind::JsonSchema;
        bad.payload = R"({"type":"object","properties":{"x":{"$ref":"#/$defs/missing"}},"required":["x"]})";
        (void)eng.compile_matcher(bad);
    });

    // 3c. Hermes JSON tool-call structural tag acceptance
    {
        auto m = eng.compile_matcher(tc_hermes);
        for (const char* tok : {"<tool_call>", "{", "\"", "name", "\"", ":", " ", "\"", "calc", "\"", ",", " ",
                                "\"", "arguments", "\"", ":", " ", "{", "\"", "a", "\"", ":", "1", "}", "}", "</tool_call>", "<|im_end|>"}) {
            assert(m->accept_token(id_of(tok)));
        }
        assert(m->is_terminated());
    }

    std::printf("  [PASS] test_grammar_engine_and_schema_validation (schema validator, XML/Hermes tool_choice, regex/EBNF/think prefix, rollback, 400 error cases)\n");
}

void test_sampler_logprobs_bias_min_tokens_and_spec_grammar() {
    // 1. Exact log-softmax math for `compute_token_logprob` (including -inf masked tokens and top_logprobs ordering)
    {
        float logits[5] = {2.0f, 1.0f, 0.0f, -std::numeric_limits<float>::infinity(), -1.0f};
        double z = std::exp(0.0) + std::exp(-1.0) + std::exp(-2.0) + std::exp(-3.0);
        double lse = 2.0 + std::log(z);
        auto lp = compute_token_logprob(logits, 5, /*chosen_id=*/1, /*top_logprobs=*/3);
        assert(lp.token_id == 1);
        assert(std::abs(lp.logprob - static_cast<float>(1.0 - lse)) < 1e-4f);
        assert(lp.top_logprobs.size() == 3);
        assert(lp.top_logprobs[0].token_id == 0 && lp.top_logprobs[1].token_id == 1 && lp.top_logprobs[2].token_id == 2);
        assert(std::abs(lp.top_logprobs[0].logprob - static_cast<float>(2.0 - lse)) < 1e-4f);
        auto lp_all = compute_token_logprob(logits, 5, 0, 10);
        assert(lp_all.top_logprobs.size() == 4);
        for (const auto& e : lp_all.top_logprobs) assert(e.token_id != 3);
    }

    // 2. `logit_bias` + `min_tokens` EOS suppression in `sample_next_token`
    {
        std::unordered_set<int32_t> eos = {0};
        float logits[4] = {10.0f, 1.0f, 2.0f, 0.5f};
        SamplingParams sp;
        sp.temperature = 0.0f;
        sp.min_tokens = 3;
        sp.logprobs = true;
        sp.top_logprobs = 2;
        sp.logit_bias = {{3, 5.0f}, {2, -10.0f}};

        std::vector<TokenLogprobInfo> lps;
        SampleContext ctx{nullptr, &eos, nullptr, /*generated_so_far=*/1, &lps};
        int32_t tok = sample_next_token(logits, 4, sp, nullptr, nullptr, &ctx);
        assert(tok == 3);
        assert(lps.size() == 1 && lps[0].token_id == 3 && lps[0].top_logprobs.size() == 2);
        assert(lps[0].top_logprobs[0].token_id == 3 && lps[0].top_logprobs[1].token_id == 1);

        SampleContext ctx_done{nullptr, &eos, nullptr, /*generated_so_far=*/3, &lps};
        int32_t tok_eos = sample_next_token(logits, 4, sp, nullptr, nullptr, &ctx_done);
        assert(tok_eos == 0);
    }

    // 2b. top_p off-by-one at i==0, prompt vs output penalty split, and min_tokens stop_token_ids suppression
    {
        // top_p: when probs[0] >= top_p, MUST keep only 1 token (never leak 2nd token!)
        float logits[4] = {10.0f, 5.0f, 0.0f, 0.0f};
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 0.5f;  // probs[0] > 0.99 -> must ALWAYS pick token 0
        std::mt19937_64 rng(12345);
        for (int trial = 0; trial < 200; ++trial) {
            assert(sample_next_token(logits, 4, sp, nullptr, &rng) == 0);
        }

        // presence_penalty / frequency_penalty apply to output tokens ONLY; repetition_penalty applies to prompt + output
        float plogits[3] = {5.0f, 4.5f, 1.0f};
        std::vector<int32_t> prompt_toks = {0, 0, 0, 0};
        std::vector<int32_t> empty_out;
        SampleContext pctx{};
        pctx.prompt_tokens = &prompt_toks;
        SamplingParams sp_pf;
        sp_pf.temperature = 0.0f;
        sp_pf.presence_penalty = 2.0f;
        sp_pf.frequency_penalty = 2.0f;
        // Token 0 is ONLY in prompt, NOT in output -> presence/frequency MUST NOT penalize it!
        assert(sample_next_token(plogits, 3, sp_pf, &empty_out, nullptr, &pctx) == 0);
        // Once token 0 appears in output, presence/frequency MUST penalize it -> picks token 1
        std::vector<int32_t> out_toks = {0};
        assert(sample_next_token(plogits, 3, sp_pf, &out_toks, nullptr, &pctx) == 1);
        // repetition_penalty DOES penalize prompt tokens (5.0 / 2.0 = 2.5 < 4.5) -> picks token 1
        SamplingParams sp_rep;
        sp_rep.temperature = 0.0f;
        sp_rep.repetition_penalty = 2.0f;
        assert(sample_next_token(plogits, 3, sp_rep, &empty_out, nullptr, &pctx) == 1);

        // min_tokens suppresses explicit stop_token_ids too (even when ignore_eos=true)
        float slogits[3] = {10.0f, 9.0f, 1.0f};
        std::unordered_set<int32_t> eos = {0};
        SamplingParams sp_mt;
        sp_mt.temperature = 0.0f;
        sp_mt.min_tokens = 2;
        sp_mt.ignore_eos = true;
        sp_mt.stop_token_ids = {1};
        SampleContext mctx{nullptr, &eos, nullptr, /*generated_so_far=*/0, nullptr};
        // ignore_eos=true lets EOS (0) pass, while stop_token_id (1) is masked because generated < min_tokens
        assert(sample_next_token(slogits, 3, sp_mt, nullptr, nullptr, &mctx) == 0);
        // With ignore_eos=false, BOTH EOS (0) and stop_token_id (1) are masked -> picks token 2
        sp_mt.ignore_eos = false;
        assert(sample_next_token(slogits, 3, sp_mt, nullptr, nullptr, &mctx) == 2);
    }

    // 3. `check_stop_strings` with `include_stop_str = false` vs `true`
    {
        auto [s1, t1] = check_stop_strings("hello<END>world", {"<END>"}, false);
        assert(s1 && t1 == "hello");
        auto [s2, t2] = check_stop_strings("hello<END>world", {"<END>"}, true);
        assert(s2 && t2 == "hello<END>");
        assert(stop_string_holdback_len("hello<EN", {"<END>"}) == 3);
        assert(stop_string_holdback_len("hello<E", {"<END>", "STOP"}) == 2);
        assert(stop_string_holdback_len("hello!", {"<END>", "STOP"}) == 0);
        assert(stop_string_holdback_len("hello<END>", {"<END>"}) == 0);
    }
    // 4. Multi-token speculative verification (`verify_and_sample_spec_block`) with XGrammar + logprobs (greedy & stochastic)
    {
        std::vector<std::string> vocab = {"<|im_end|>", "A", "B", "C", "Z"};
        GrammarEngine eng(vocab, GrammarEngine::VocabEncoding::Raw, 5, {0}, false, 2);
        GrammarConstraintSpec gspec;
        gspec.kind = GrammarConstraintSpec::Kind::Regex;
        gspec.payload = "ABC";

        auto m_greedy = eng.compile_matcher(gspec);
        std::vector<float> blk(4 * 5, 0.0f);
        for (int j = 0; j < 4; ++j) blk[j * 5 + 4] = 9.0f;
        int32_t drafts[3] = {1, 2, 3};
        SamplingParams sp_g;
        sp_g.temperature = 0.0f;
        sp_g.logprobs = true;
        sp_g.top_logprobs = 2;
        std::vector<TokenLogprobInfo> lps_g;
        SampleContext ctx_g{m_greedy.get(), nullptr, nullptr, 0, &lps_g};
        auto acc_g = verify_and_sample_spec_block(blk.data(), 4, 5, drafts, sp_g, nullptr, nullptr, &ctx_g);
        assert(acc_g.size() == 4);
        assert(acc_g[0] == 1 && acc_g[1] == 2 && acc_g[2] == 3 && acc_g[3] == 0);
        assert(m_greedy->is_terminated());
        assert(lps_g.size() == 4);
        for (int j = 0; j < 4; ++j) {
            assert(lps_g[j].token_id == acc_g[j]);
            assert(std::abs(lps_g[j].logprob) < 1e-4f);
        }

        auto m_stoch = eng.compile_matcher(gspec);
        SamplingParams sp_s;
        sp_s.temperature = 0.8f;
        sp_s.top_p = 0.95f;
        sp_s.logprobs = true;
        sp_s.top_logprobs = 2;
        std::mt19937_64 rng(99);
        std::vector<TokenLogprobInfo> lps_s;
        SampleContext ctx_s{m_stoch.get(), nullptr, nullptr, 0, &lps_s};
        auto acc_s = verify_and_sample_spec_block(blk.data(), 4, 5, drafts, sp_s, nullptr, &rng, &ctx_s);
        assert(acc_s.size() == 4 && acc_s[0] == 1 && acc_s[1] == 2 && acc_s[2] == 3 && acc_s[3] == 0);
        assert(m_stoch->is_terminated() && lps_s.size() == 4);
    }

    std::printf("  [PASS] test_sampler_logprobs_bias_min_tokens_and_spec_grammar (exact log-softmax, logit_bias, min_tokens, include_stop_str, greedy+stochastic speculative grammar verify)\n");
}

void test_structured_outputs_logprobs_n_and_anti_poisoning() {
    // Full HTTP/SSE + Scheduler E2E test covering EVERY added feature:
    // - /v1/models & /v1/models/<id> capabilities & 404
    // - response_format: text, json_object (think=false & think=true), json_schema ($defs/recursive/root-array/string-schema), structural_tag
    // - 20x HTTP 400 validation checks across all new params & malformed schemas/regex/EBNF
    // - guided_json, top-level json_schema, guided_regex & regex, guided_choice, guided_grammar & ebnf
    // - tool_choice: none (strips tools + disables parser), auto, required (parallel=true/false), specific named function
    // - logprobs + top_logprobs: chat non-stream, chat SSE stream, completions non-stream, completions SSE stream
    // - n > 1: chat non-stream, chat SSE stream, completions non-stream & SSE stream + echo
    // - logit_bias, min_tokens, include_stop_str_in_output, stream_options.include_usage (true/false), continue_final_message, add_generation_prompt, reasoning_effort, system_fingerprint
    // - Anti-poisoning fast/slow decode partitioning (penalties, logprobs, logit_bias, min_tokens)
    // - Regression test: multi-token speculative block hitting grammar termination + EOS preserves ALL tokens before EOS!
    class LogitGrammarModel final : public ModelPackage {
    public:
        LogitGrammarModel() {
            vocab_ = {
                "<|im_end|>", "{", "}", "[", "]", "\"", ":", ",", " ", "\n",
                "a", "b", "c", "x", "y", "0", "1", "2", "3", "4",
                "true", "false", "null", "yes", "no", "ok", "hi", "val", "next", "root",
                "<tool_call>", "</tool_call>", "<function=calc>", "</function>", "<parameter=a>", "</parameter>",
                "<think>", "</think>", "<function=echo>", "<parameter=msg>", "END"
            };
            eos_.insert(0);
            for (size_t i = 0; i < vocab_.size(); ++i) tok_to_id_[vocab_[i]] = static_cast<int32_t>(i);
        }
        std::string model_type() const override { return "logit_grammar_test"; }
        std::string hf_architecture() const override { return "LogitGrammarForCausalLM"; }
        int vocab_size() const override { return static_cast<int>(vocab_.size()); }
        const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_; }
        int num_layers() const override { return 4; }
        int hidden_size() const override { return 64; }
        int max_position_embeddings() const override { return 131072; }
        ModelTopologySpec topology_spec() const override { return ModelTopologySpec{{4, 8}, true, 16, true, ""}; }
        EngineCapabilities capabilities() const override {
            EngineCapabilities c{};
            c.num_layers = 4;
            c.max_spec_block = 4;
            c.max_batch_size = 32;
            c.gpu_resident_burst = true;
            return c;
        }
        ModelCacheSpec cache_spec() const override { return ModelCacheSpec{}; }
        void load() override {}
        std::string default_reasoning_parser() const override { return "think_tag"; }
        std::string default_tool_call_parser() const override { return "mimo_xml"; }
        std::vector<std::string> encoded_vocab() const override { return vocab_; }
        bool vocab_is_byte_level() const override { return false; }
        std::string token_bytes(int32_t id) const override {
            return (id >= 0 && static_cast<size_t>(id) < vocab_.size()) ? vocab_[static_cast<size_t>(id)] : "";
        }
        std::vector<int32_t> encode_text(std::string_view text) const override {
            std::vector<int32_t> out;
            for (size_t i = 0; i < text.size(); ++i) {
                std::string s(1, text[i]);
                auto it = tok_to_id_.find(s);
                out.push_back(it != tok_to_id_.end() ? it->second : 10);
            }
            if (out.empty()) out.push_back(10);
            return out;
        }
        std::string decode_tokens(const std::vector<int32_t>& ids, bool skip_special) const override {
            std::string s;
            for (int32_t id : ids) {
                if (skip_special && id == 0) continue;
                if (id >= 0 && static_cast<size_t>(id) < vocab_.size()) s += vocab_[static_cast<size_t>(id)];
            }
            return s;
        }
        PreparedInputs prepare_chat_inputs(
            const Json& messages, const Json& tools, bool enable_thinking, bool add_generation_prompt) const override {
            last_prepare_tools_empty_ = (!tools.is_array() || tools.empty());
            last_prepare_enable_thinking_ = enable_thinking;
            last_prepare_add_gen_prompt_ = add_generation_prompt;
            last_prepare_msg_count_ = messages.is_array() ? static_cast<int>(messages.size()) : 0;
            PreparedInputs p;
            p.prompt_token_ids = {10, 11, 12};
            return p;
        }
        std::vector<float> make_logits(int step_idx, bool prefer_think, bool emit_stop_seq, bool emit_raw_tool) const {
            std::vector<float> l(vocab_.size(), 0.0f);
            if (emit_stop_seq) {
                if (step_idx == 0) l[26] = 10.0f;      // "hi"
                else if (step_idx == 1) l[40] = 10.0f; // "END"
                else l[25] = 10.0f;                    // "ok"
                return l;
            }
            if (emit_split_stop_) {
                // Emits "hi" + "ok" + "END" + "yes" across separate steps so stop=["okEND"] spans 2 steps!
                if (step_idx == 0) l[26] = 10.0f;      // "hi"
                else if (step_idx == 1) l[25] = 10.0f; // "ok" (partial prefix of "okEND")
                else if (step_idx == 2) l[40] = 10.0f; // "END" (completes "okEND")
                else l[23] = 10.0f;                    // "yes"
                return l;
            }
            if (emit_raw_tool) {
                const int seq[7] = {30, 32, 34, 16, 35, 33, 31};
                if (step_idx < 7) l[seq[step_idx]] = 10.0f;
                else l[0] = 10.0f;
                return l;
            }
            l[26] = 4.0f;  // "hi"
            l[25] = 3.0f;  // "ok"
            l[23] = 2.5f;  // "yes"
            l[24] = 2.0f;  // "no"
            l[2]  = 4.9f;  // "}"
            l[4]  = 4.9f;  // "]"
            l[7]  = 4.7f;  // ","
            l[5]  = 4.5f;  // "\""
            l[6]  = 4.6f;  // ":"
            l[22] = 4.2f;  // "null"
            l[35] = 5.2f;  // "</parameter>" (closes string parameters instead of emitting '}')
            l[33] = 5.2f;  // "</function>"
            l[31] = 5.2f;  // "</tool_call>"
            l[1]  = 2.8f;  // "{"
            l[3]  = 2.8f;  // "["
            l[29] = 2.7f;  // "root"
            l[27] = 2.6f;  // "val"
            l[28] = 2.5f;  // "next"
            l[16] = 2.4f;  // "1"
            l[30] = 2.3f;  // "<tool_call>"
            l[32] = 2.3f;  // "<function=calc>"
            l[34] = 2.3f;  // "<parameter=a>"
            l[38] = 2.2f;  // "<function=echo>"
            l[39] = 2.2f;  // "<parameter=msg>"
            if (prefer_think) {
                if (step_idx == 0) l[36] = 8.0f;      // "<think>"
                else if (step_idx == 1) l[25] = 8.0f; // "ok"
                else if (step_idx == 2) l[37] = 8.0f; // "</think>"
            }
            l[0] = (step_idx >= (prefer_think ? 4 : 2)) ? 6.0f : -1.0f;
            return l;
        }
        StepOutput sample_one(GenerationRequest& req) {
            const bool prefer_think = (req.parse_chat && req.sampling.enable_thinking && force_think_prefix_);
            auto logits = make_logits(static_cast<int>(req.output_token_ids.size()), prefer_think, force_stop_seq_, force_raw_tool_);
            StepOutput out;
            out.step_ms = 0.2;
            SampleContext sctx{};
            sctx.grammar = req.grammar_matcher.get();
            sctx.eos_ids = &eos_;
            sctx.prompt_tokens = &req.prompt_token_ids;
            sctx.generated_so_far = static_cast<int>(req.output_token_ids.size());
            if (req.sampling.logprobs || req.sampling.top_logprobs > 0) sctx.out_logprobs = &out.token_logprobs;
            std::mt19937_64 rng;
            std::mt19937_64* rp = nullptr;
            if (req.sampling.seed.has_value()) {
                rng.seed(*req.sampling.seed + static_cast<uint64_t>(req.output_token_ids.size()) * 1315423911ULL);
                rp = &rng;
            }
            int32_t tok = sample_next_token(logits.data(), vocab_size(), req.sampling, &req.output_token_ids, rp, &sctx);
            out.next_token_ids = {tok};
            out.accepted_count = 1;
            return out;
        }
        StepOutput prefill_chunk(GenerationRequest& req, int, int, bool is_last, bool) override {
            last_prefill_prompt_ids_ = req.prompt_token_ids;
            if (!is_last) return StepOutput{};
            return sample_one(req);
        }
        std::unordered_map<std::string, StepOutput> decode_step(const std::vector<GenerationRequest*>& reqs) override {
            std::unordered_map<std::string, StepOutput> outs;
            for (auto* r : reqs) outs.emplace(r->request_id, sample_one(*r));
            return outs;
        }
        bool supports_gpu_resident_batch(const std::vector<GenerationRequest*>& reqs) const override {
            for (auto* r : reqs) if (r->needs_slow_sampling()) return false;
            return !reqs.empty();
        }
        bool spec_decode_batch_launch_async(
            const std::vector<GenerationRequest*>& reqs, int, const ElasticSpecPlan*, ExecutionLane) override {
            for (auto* r : reqs) assert(!r->needs_slow_sampling());
            fast_gpu_batch_calls_++;
            inflight_ = reqs;
            return true;
        }
        std::unordered_map<std::string, StepOutput> spec_decode_batch_collect_async() override {
            std::unordered_map<std::string, StepOutput> outs;
            for (auto* r : inflight_) {
                auto o = sample_one(*r);
                o.used_spec_decode = true;
                o.spec_steps_executed = 1;
                outs.emplace(r->request_id, std::move(o));
            }
            inflight_.clear();
            return outs;
        }
        std::unordered_map<std::string, StepOutput> spec_decode_batch(const std::vector<GenerationRequest*>& reqs) override {
            slow_batch_calls_++;
            if (multi_token_spec_grammar_) {
                std::unordered_map<std::string, StepOutput> outs;
                for (auto* r : reqs) {
                    StepOutput o;
                    o.step_ms = 0.2;
                    o.used_spec_decode = true;
                    o.spec_steps_executed = 1;
                    const int W = 4;
                    std::vector<float> blk(static_cast<size_t>(W) * vocab_.size(), 0.0f);
                    for (int j = 0; j < W; ++j) {
                        auto l = make_logits(static_cast<int>(r->output_token_ids.size()) + j, false, false, false);
                        std::copy(l.begin(), l.end(), blk.begin() + static_cast<size_t>(j) * vocab_.size());
                    }
                    int32_t drafts[3] = {15, 16, 17};  // "0", "1", "2"
                    SampleContext sctx{};
                    sctx.grammar = r->grammar_matcher.get();
                    sctx.eos_ids = &eos_;
                    sctx.generated_so_far = static_cast<int>(r->output_token_ids.size());
                    if (r->sampling.logprobs || r->sampling.top_logprobs > 0) sctx.out_logprobs = &o.token_logprobs;
                    o.next_token_ids = verify_and_sample_spec_block(
                        blk.data(), W, vocab_size(), drafts, r->sampling, nullptr, nullptr, &sctx);
                    o.accepted_count = static_cast<int>(o.next_token_ids.size());
                    outs.emplace(r->request_id, std::move(o));
                }
                return outs;
            }
            return decode_step(reqs);
        }
        StepOutput spec_decode_step(GenerationRequest& req, int, ExecutionLane) override {
            assert(!req.needs_slow_sampling());
            auto o = sample_one(req);
            o.used_spec_decode = true;
            o.spec_steps_executed = 1;
            return o;
        }

        int fast_gpu_batch_calls_ = 0;
        int slow_batch_calls_ = 0;
        bool force_think_prefix_ = false;
        bool force_stop_seq_ = false;
        bool emit_split_stop_ = false;
        bool force_raw_tool_ = false;
        bool multi_token_spec_grammar_ = false;
        mutable bool last_prepare_tools_empty_ = false;
        mutable bool last_prepare_enable_thinking_ = true;
        mutable bool last_prepare_add_gen_prompt_ = true;
        mutable int last_prepare_msg_count_ = 0;
        std::vector<int32_t> last_prefill_prompt_ids_;
    private:
        std::vector<std::string> vocab_;
        std::unordered_map<std::string, int32_t> tok_to_id_;
        std::unordered_set<int32_t> eos_;
        std::vector<GenerationRequest*> inflight_;
    };

    LogitGrammarModel model;
    LaminarConfig cfg;
    cfg.served_model_name = "parity-test-model";
    cfg.port = 0;
    cfg.kv_pool_tokens = 4096;
    cfg.max_seq_len = 131072;
    cfg.max_num_seqs = 32;
    cfg.enable_prefix_cache = true;
    LaminarScheduler sched(cfg, model);
    sched.start();
    HttpServer srv(cfg, model, sched);
    int port = srv.start_async();

    auto post_raw = [&](const std::string& path, const std::string& body) -> std::pair<int, std::string> {
        std::string raw = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        std::string resp = http_request(port, raw);
        int status = 0;
        std::sscanf(resp.c_str(), "HTTP/1.1 %d", &status);
        return {status, resp};
    };
    auto post_json = [&](const std::string& path, const std::string& body) -> std::pair<int, Json> {
        auto [status, resp] = post_raw(path, body);
        size_t pos = resp.find("\r\n\r\n");
        return {status, Json::parse(resp.substr(pos + 4))};
    };
    auto parse_sse_events = [](const std::string& resp) -> std::vector<Json> {
        std::vector<Json> evs;
        size_t pos = 0;
        while ((pos = resp.find("data: ", pos)) != std::string::npos) {
            pos += 6;
            size_t eol = resp.find('\n', pos);
            std::string line = (eol == std::string::npos) ? resp.substr(pos) : resp.substr(pos, eol - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "[DONE]") break;
            evs.push_back(Json::parse(line));
        }
        return evs;
    };
    auto get_json = [&](const std::string& path) -> std::pair<int, Json> {
        std::string raw = "GET " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        std::string resp = http_request(port, raw);
        int status = 0;
        std::sscanf(resp.c_str(), "HTTP/1.1 %d", &status);
        size_t pos = resp.find("\r\n\r\n");
        return {status, Json::parse(resp.substr(pos + 4))};
    };

    // A. /v1/models and /v1/models/<id> capabilities
    {
        auto [st1, j1] = get_json("/v1/models");
        assert(st1 == 200);
        assert(j1.at("data")[0].at("max_model_len").as_int() == 131072);
        const auto& cap = j1.at("data")[0].at("capabilities");
        assert(cap.at("structured_outputs").as_bool() == GrammarEngine::available());
        assert(cap.at("json_schema").as_bool() == GrammarEngine::available());
        assert(cap.at("json_object").as_bool() == GrammarEngine::available());
        assert(cap.at("regex").as_bool() == GrammarEngine::available());
        assert(cap.at("logprobs").as_bool() == true);
        assert(cap.at("multi_choice_n").as_bool() == true);
        assert(cap.at("logit_bias").as_bool() == true);
        auto [st2, j2] = get_json("/v1/models/parity-test-model");
        assert(st2 == 200 && j2.at("id").as_string() == "parity-test-model");
        auto [st2b, j2b] = get_json("/v1/models/logit_grammar_test");
        assert(st2b == 200);
        auto [st3, _] = get_json("/v1/models/nonexistent");
        assert(st3 == 404);
    }

    // B. response_format: text, json_object (enable_thinking=false & true)
    {
        auto [st0, j0] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"plain"}],
            "temperature":0, "max_tokens":4, "enable_thinking":false,
            "response_format":{"type":"text"}
        })");
        assert(st0 == 200 && j0.contains("system_fingerprint"));
        const std::string txt0 = j0.at("choices")[0].at("message").at("content").as_string();
        assert(!txt0.empty() && txt0[0] != '{');
        auto [st1, j1] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"json"}],
            "temperature":0, "max_tokens":32, "enable_thinking":false,
            "response_format":{"type":"json_object"}
        })");
        assert(st1 == 200 && j1.contains("system_fingerprint"));
        assert(Json::parse(j1.at("choices")[0].at("message").at("content").as_string()).is_object());

        model.force_think_prefix_ = true;
        auto [st2, j2] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"think json"}],
            "temperature":0, "max_tokens":32, "enable_thinking":true,
            "response_format":{"type":"json_object"}
        })");
        model.force_think_prefix_ = false;
        assert(st2 == 200);
        assert(j2.at("choices")[0].at("message").at("reasoning_content").as_string() == "ok");
        assert(Json::parse(j2.at("choices")[0].at("message").at("content").as_string()).is_object());
    }

    // C. response_format: json_schema ($defs + recursion, root array, stringified schema, guided_json, top-level json_schema)
    {
        auto [st, j] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"tree"}],
            "temperature":0, "max_tokens":48, "enable_thinking":false,
            "response_format":{
                "type":"json_schema",
                "json_schema":{
                    "name":"linked_node",
                    "strict":true,
                    "schema":{
                        "type":"object",
                        "$defs":{
                            "node":{
                                "type":"object",
                                "properties":{
                                    "val":{"type":"integer"},
                                    "next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}
                                },
                                "required":["val","next"],
                                "additionalProperties":false
                            }
                        },
                        "properties":{"root":{"$ref":"#/$defs/node"}},
                        "required":["root"],
                        "additionalProperties":false
                    }
                }
            }
        })");
        assert(st == 200);
        Json parsed = Json::parse(j.at("choices")[0].at("message").at("content").as_string());
        assert(parsed.is_object() && parsed.contains("root") && parsed.at("root").contains("val") && parsed.at("root").contains("next"));

        auto [st_arr, j_arr] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"arr"}],
            "temperature":0, "max_tokens":24, "enable_thinking":false,
            "response_format":{"type":"json_schema","json_schema":{"name":"ints","schema":{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}}}
        })");
        assert(st_arr == 200);
        Json parr = Json::parse(j_arr.at("choices")[0].at("message").at("content").as_string());
        assert(parr.is_array() && parr.size() >= 1 && parr.size() <= 3 && parr.as_array()[0].is_int());
        auto [st_gj, j_gj] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"gj"}],
            "temperature":0, "max_tokens":24, "enable_thinking":false,
            "guided_json":{"type":"object","properties":{"val":{"type":"integer"}},"required":["val"],"additionalProperties":false}
        })");
        assert(st_gj == 200);
        Json pgj = Json::parse(j_gj.at("choices")[0].at("message").at("content").as_string());
        assert(pgj.is_object() && pgj.contains("val") && pgj.at("val").is_int());

        auto [st_top, j_top] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"top"}],
            "temperature":0, "max_tokens":24, "enable_thinking":false,
            "json_schema":"{\"type\":\"object\",\"properties\":{\"val\":{\"type\":\"integer\"}},\"required\":[\"val\"]}"
        })");
        assert(st_top == 200);
        Json ptop = Json::parse(j_top.at("choices")[0].at("message").at("content").as_string());
        assert(ptop.is_object() && ptop.contains("val"));
    }

    // D. Exhaustive HTTP 400 validation checks across all new request parameters
    {
        const char* bad_payloads[] = {
            R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"name":"b","schema":{"type":"object","properties":{"x":{"type":"string","pattern":"[unclosed"}},"required":["x"]}}}})",
            R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"name":"b","schema":{"type":"object","properties":{"x":{"type":"string","enum":[]}},"required":["x"]}}}})",
            R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"name":"b","schema":{"type":"array","minItems":4,"maxItems":1}}}})",
            R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"name":"b"}}})",
            R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"xml_bogus"}})",
            R"({"messages":[{"role":"user","content":"x"}],"guided_regex":"[unclosed"})",
            R"({"messages":[{"role":"user","content":"x"}],"regex":""})",
            R"({"messages":[{"role":"user","content":"x"}],"guided_choice":[]})",
            R"({"messages":[{"role":"user","content":"x"}],"guided_grammar":"bad === ebnf"})",
            R"({"messages":[{"role":"user","content":"x"}],"n":0})",
            R"({"messages":[{"role":"user","content":"x"}],"n":65})",
            R"({"messages":[{"role":"user","content":"x"}],"top_logprobs":21})",
            R"({"messages":[{"role":"user","content":"x"}],"logprobs":"bad"})",
            R"({"messages":[{"role":"user","content":"x"}],"logit_bias":{"abc":5.0}})",
            R"({"messages":[{"role":"user","content":"x"}],"logit_bias":{"1":250.0}})",
            R"({"messages":[{"role":"user","content":"x"}],"min_tokens":-1})",
            R"({"messages":[{"role":"user","content":"x"}],"presence_penalty":3.0})",
            R"({"messages":[{"role":"user","content":"x"}],"frequency_penalty":-3.0})",
            R"({"messages":[{"role":"user","content":"x"}],"repetition_penalty":"bad"})",
            R"({"messages":[{"role":"user","content":"x"}],"presence_penalty":"bad"})",
            R"({"messages":[{"role":"user","content":"x"}],"frequency_penalty":"bad"})",
            R"({"messages":[{"role":"user","content":"x"}],"seed":"not-a-number"})",
            R"({"messages":[{"role":"user","content":"x"}],"top_k":-2})",
            R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"turbo"})",
            R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object"}}}],"tool_choice":{"type":"function","function":{"name":"missing"}}})",
        };
        for (const char* bp : bad_payloads) {
            auto [st, _] = post_json("/v1/chat/completions", bp);
            assert(st == 400);
        }
    }

    // E. guided_choice, guided_regex, regex alias, guided_grammar, ebnf alias, structural_tag + multi-token spec grammar termination regression!
    {
        auto [st1, j1] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"pick"}],
            "temperature":0, "max_tokens":8, "enable_thinking":false,
            "guided_choice":["yes","no"]
        })");
        assert(st1 == 200 && j1.at("choices")[0].at("message").at("content").as_string() == "yes");

        auto [st2, j2] = post_json("/v1/completions", R"({
            "prompt":"abc", "temperature":0, "max_tokens":12,
            "guided_regex":"[0-4]{3}", "echo":true
        })");
        assert(st2 == 200);
        std::string txt = j2.at("choices")[0].at("text").as_string();
        assert(txt.rfind("abc", 0) == 0 && txt.size() == 6);
        for (size_t i = 3; i < 6; ++i) assert(txt[i] >= '0' && txt[i] <= '4');

        model.multi_token_spec_grammar_ = true;
        auto [st3, j3] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"spec_rx"}],
            "temperature":0, "max_tokens":12, "enable_thinking":false,
            "regex":"012"
        })");
        model.multi_token_spec_grammar_ = false;
        assert(st3 == 200);
        assert(j3.at("choices")[0].at("message").at("content").as_string() == "012");
        assert(j3.at("choices")[0].at("finish_reason").as_string() == "stop");

        auto [st4, j4] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"ebnf"}],
            "temperature":0, "max_tokens":12, "enable_thinking":false,
            "guided_grammar":"root ::= \"a\" \"b\" \"c\""
        })");
        assert(st4 == 200 && j4.at("choices")[0].at("message").at("content").as_string() == "abc");

        auto [st5, j5] = post_json("/v1/completions", R"({
            "prompt":"x", "temperature":0, "max_tokens":12,
            "ebnf":"root ::= \"ok\" \"1\""
        })");
        assert(st5 == 200 && j5.at("choices")[0].at("text").as_string() == "ok1");

        auto [st6, j6] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"stag"}],
            "temperature":0, "max_tokens":12, "enable_thinking":false,
            "response_format":{"type":"structural_tag","format":{"type":"const_string","value":"ok"}}
        })");
        assert(st6 == 200 && j6.at("choices")[0].at("message").at("content").as_string() == "ok");
    }

    // F. Tools: none (strips tools & disables parser), auto, required, specific named function
    {
        const std::string two_tools = R"([
            {"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}},
            {"type":"function","function":{"name":"echo","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}}
        ])";

        model.force_raw_tool_ = true;
        auto [st_none, j_none] = post_json("/v1/chat/completions",
            std::string(R"({"messages":[{"role":"user","content":"no tools"}],"temperature":0,"max_tokens":16,"enable_thinking":false,"tools":)") +
            two_tools + R"(,"tool_choice":"none"})");
        model.force_raw_tool_ = false;
        assert(st_none == 200 && model.last_prepare_tools_empty_);
        assert(!j_none.at("choices")[0].at("message").contains("tool_calls"));
        assert(j_none.at("choices")[0].at("finish_reason").as_string() == "stop");

        model.force_raw_tool_ = true;
        auto [st_auto, j_auto] = post_json("/v1/chat/completions",
            std::string(R"({"messages":[{"role":"user","content":"auto"}],"temperature":0,"max_tokens":16,"enable_thinking":false,"tools":)") +
            two_tools + R"(,"tool_choice":"auto"})");
        model.force_raw_tool_ = false;
        assert(st_auto == 200 && !model.last_prepare_tools_empty_);
        assert(j_auto.at("choices")[0].at("finish_reason").as_string() == "tool_calls");
        assert(j_auto.at("choices")[0].at("message").at("tool_calls")[0].at("function").at("name").as_string() == "calc");

        auto [st_req, j_req] = post_json("/v1/chat/completions",
            std::string(R"({"messages":[{"role":"user","content":"req"}],"temperature":0,"max_tokens":32,"enable_thinking":false,"parallel_tool_calls":false,"tools":)") +
            two_tools + R"(,"tool_choice":"required"})");
        assert(st_req == 200 && j_req.at("choices")[0].at("finish_reason").as_string() == "tool_calls");
        assert(j_req.at("choices")[0].at("message").at("tool_calls").size() == 1);

        auto [st_spec, j_spec] = post_json("/v1/chat/completions",
            std::string(R"({"messages":[{"role":"user","content":"spec"}],"temperature":0,"max_tokens":32,"enable_thinking":false,"tools":)") +
            two_tools + R"(,"tool_choice":{"type":"function","function":{"name":"echo"}}})");
        assert(st_spec == 200 && j_spec.at("choices")[0].at("finish_reason").as_string() == "tool_calls");
        assert(j_spec.at("choices")[0].at("message").at("tool_calls")[0].at("function").at("name").as_string() == "echo");
    }

    // G. Exact logprobs + top_logprobs + logit_bias + min_tokens + n > 1 (non-streaming + streaming SSE, chat + completions)
    {
        auto [st, j] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"say ok"}],
            "temperature":0.8, "max_tokens":5, "min_tokens":4, "n":3, "seed":42,
            "enable_thinking":false, "logprobs":true, "top_logprobs":3,
            "logit_bias":{"25":50.0}
        })");
        assert(st == 200 && j.at("choices").size() == 3);
        for (size_t ci = 0; ci < 3; ++ci) {
            const auto& ch = j.at("choices")[ci];
            assert(ch.at("index").as_int() == static_cast<int64_t>(ci));
            const auto& content_lps = ch.at("logprobs").at("content");
            assert(content_lps.is_array() && content_lps.size() >= 4);
            assert(content_lps[0].at("token").as_string() == "ok");
            assert(content_lps[0].at("logprob").as_double() <= 0.0001 && content_lps[0].at("logprob").as_double() > -0.01);
            assert(content_lps[0].at("top_logprobs").size() == 3);
            assert(content_lps[0].at("bytes").is_array() && content_lps[0].at("bytes").size() == 2);
        }
        assert(j.at("usage").at("completion_tokens").as_int() >= 12);

        auto [sts, raws] = post_raw("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"stream n"}],
            "temperature":0.7, "max_tokens":4, "n":3, "seed":7, "stream":true,
            "enable_thinking":false, "logprobs":true, "top_logprobs":2,
            "stream_options":{"include_usage":false}
        })");
        assert(sts == 200 && raws.find("data: [DONE]") != std::string::npos);
        auto evs = parse_sse_events(raws);
        std::unordered_set<int> seen_ci;
        bool saw_stream_lp = false, saw_usage_chunk = false;
        for (const auto& ev : evs) {
            assert(ev.contains("system_fingerprint"));
            if (ev.at("choices").empty() && !ev.at("usage").is_null()) saw_usage_chunk = true;
            if (!ev.at("choices").empty()) {
                seen_ci.insert(static_cast<int>(ev.at("choices")[0].at("index").as_int()));
                if (ev.at("choices")[0].at("logprobs").is_object()) saw_stream_lp = true;
            }
        }
        assert(seen_ci.size() == 3 && seen_ci.count(0) && seen_ci.count(1) && seen_ci.count(2));
        assert(saw_stream_lp && !saw_usage_chunk);

        auto [stc, jc] = post_json("/v1/completions", R"({
            "prompt":[10,11], "temperature":0.7, "max_tokens":4, "n":2, "seed":11,
            "logprobs":3, "echo":true
        })");
        assert(stc == 200 && jc.at("choices").size() == 2 && jc.contains("system_fingerprint"));
        for (size_t ci = 0; ci < 2; ++ci) {
            const auto& ch = jc.at("choices")[ci];
            assert(ch.at("index").as_int() == static_cast<int64_t>(ci));
            assert(ch.at("text").as_string().rfind("ab", 0) == 0);
            const auto& lp = ch.at("logprobs");
            assert(lp.is_object() && lp.at("tokens").size() >= 1 && lp.at("token_logprobs").size() == lp.at("tokens").size());
            assert(lp.at("text_offset")[0].as_int() == 2);
            assert(lp.at("top_logprobs")[0].is_object() && lp.at("top_logprobs")[0].size() == 3);
        }

        auto [stcs, rawcs] = post_raw("/v1/completions", R"({
            "prompt":"ab", "temperature":0.7, "max_tokens":4, "n":2, "stream":true,
            "logprobs":2, "echo":true, "stream_options":{"include_usage":false}
        })");
        assert(stcs == 200 && rawcs.find("data: [DONE]") != std::string::npos);
        auto cevs = parse_sse_events(rawcs);
        std::unordered_set<int> c_seen;
        bool c_lp = false, c_usage = false;
        for (const auto& ev : cevs) {
            if (ev.at("choices").empty() && !ev.at("usage").is_null()) c_usage = true;
            if (!ev.at("choices").empty()) {
                c_seen.insert(static_cast<int>(ev.at("choices")[0].at("index").as_int()));
                if (ev.at("choices")[0].at("logprobs").is_object()) c_lp = true;
            }
        }
        assert(c_seen.size() == 2 && c_lp && !c_usage);
    }

    // H. Prompt & stop controls: continue_final_message, add_generation_prompt=false, reasoning_effort, include_stop_str_in_output
    {
        auto [st_cf, _cf] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"u"},{"role":"assistant","content":"abc"}],
            "continue_final_message":true, "add_generation_prompt":false,
            "reasoning_effort":"none", "temperature":0, "max_tokens":4
        })");
        assert(st_cf == 200);
        assert(model.last_prepare_msg_count_ == 1);
        assert(!model.last_prepare_add_gen_prompt_);
        assert(!model.last_prepare_enable_thinking_);
        assert(model.last_prefill_prompt_ids_.size() == 6);

        auto [st_re, _re] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"u"}], "reasoning_effort":"high", "temperature":0, "max_tokens":4
        })");
        assert(st_re == 200 && model.last_prepare_enable_thinking_);

        model.force_stop_seq_ = true;
        auto [st_s0, j_s0] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"s"}], "temperature":0, "max_tokens":6,
            "enable_thinking":false, "stop":["END"], "include_stop_str_in_output":false
        })");
        auto [st_s1, j_s1] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"s"}], "temperature":0, "max_tokens":6,
            "enable_thinking":false, "stop":["END"], "include_stop_str_in_output":true
        })");
        model.force_stop_seq_ = false;
        assert(st_s0 == 200 && j_s0.at("choices")[0].at("message").at("content").as_string() == "hi");
        assert(st_s1 == 200 && j_s1.at("choices")[0].at("message").at("content").as_string() == "hiEND");

        // Multi-token stop string split across separate decode steps ("ok" + "END" for stop=["okEND"]):
        // MUST NOT leak partial prefix "ok" in EITHER non-streaming or SSE streaming mode, AND MUST flush
        // held-back prefix when stop string never completes (hit max_tokens)!
        model.emit_split_stop_ = true;
        auto [st_ms0, j_ms0] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"ms"}], "temperature":0, "max_tokens":6,
            "enable_thinking":false, "stop":["okEND"], "include_stop_str_in_output":false
        })");
        auto [st_ms1, j_ms1] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"ms"}], "temperature":0, "max_tokens":6,
            "enable_thinking":false, "stop":["okEND"], "include_stop_str_in_output":true
        })");
        auto [st_mss, raw_mss] = post_raw("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"ms"}], "temperature":0, "max_tokens":6,
            "enable_thinking":false, "stop":["okEND"], "include_stop_str_in_output":false, "stream":true
        })");
        auto [st_flush, j_flush] = post_json("/v1/chat/completions", R"({
            "messages":[{"role":"user","content":"ms"}], "temperature":0, "max_tokens":2,
            "enable_thinking":false, "stop":["okEND"], "include_stop_str_in_output":false
        })");
        model.emit_split_stop_ = false;
        assert(st_ms0 == 200 && j_ms0.at("choices")[0].at("message").at("content").as_string() == "hi");
        assert(st_ms1 == 200 && j_ms1.at("choices")[0].at("message").at("content").as_string() == "hiokEND");
        assert(st_mss == 200);
        std::string streamed_ms;
        for (const auto& ev : parse_sse_events(raw_mss)) {
            if (!ev.at("choices").empty() && ev.at("choices")[0].at("delta").contains("content") &&
                ev.at("choices")[0].at("delta").at("content").is_string()) {
                streamed_ms += ev.at("choices")[0].at("delta").at("content").as_string();
            }
        }
        assert(streamed_ms == "hi");
        // When max_tokens=2 ends on held-back partial prefix "ok", finalize MUST flush "ok" -> "hiok"
        assert(st_flush == 200 && j_flush.at("choices")[0].at("message").at("content").as_string() == "hiok");

        // Explicit stop_token_ids MUST still stop even when ignore_eos=true, and /v1/completions logprobs:0 MUST return token logprobs
        model.force_stop_seq_ = true;
        auto [st_sid, j_sid] = post_json("/v1/completions", R"({
            "prompt":"x", "temperature":0, "max_tokens":6,
            "ignore_eos":true, "stop_token_ids":[40], "logprobs":0
        })");
        model.force_stop_seq_ = false;
        assert(st_sid == 200);
        assert(j_sid.at("choices")[0].at("text").as_string() == "hi");
        assert(j_sid.at("choices")[0].at("finish_reason").as_string() == "stop");
        assert(j_sid.at("choices")[0].at("logprobs").is_object());
        assert(j_sid.at("choices")[0].at("logprobs").at("tokens").size() == 1);
    }

    // I. Anti-poisoning verification across ALL slow-sampling causes (penalties, logprobs, logit_bias, min_tokens)
    {
        model.fast_gpu_batch_calls_ = 0;
        model.slow_batch_calls_ = 0;
        std::atomic<int> done_cnt{0};
        for (int i = 0; i < 8; ++i) {
            auto req = std::make_shared<GenerationRequest>();
            req->request_id = "mix-" + std::to_string(i);
            req->prompt_token_ids = {10, 11, 12};
            req->sampling.temperature = 0.0f;
            req->sampling.max_tokens = 12;
            req->sampling.ignore_eos = true;
            if (i == 4) req->sampling.frequency_penalty = 0.8f;
            else if (i == 5) req->sampling.logprobs = true;
            else if (i == 6) req->sampling.logit_bias.push_back({25, 1.0f});
            else if (i == 7) req->sampling.min_tokens = 2;
            req->parse_chat = false;
            req->on_delta = [&](const EngineOutputDelta&, bool done) { if (done) done_cnt.fetch_add(1); };
            sched.submit(req);
        }
        for (int ms = 0; ms < 4000 && done_cnt.load() < 8; ++ms) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        assert(done_cnt.load() == 8);
        assert(model.fast_gpu_batch_calls_ > 0);
        assert(model.slow_batch_calls_ > 0);
    }

    srv.stop();
    sched.stop();
    std::printf("  [PASS] test_structured_outputs_logprobs_n_and_anti_poisoning (all OpenAI/guided endpoints, streaming+non-stream, 20x HTTP 400 checks, tools none/auto/req/spec, n>1, logprobs, echo, continue_final, reasoning_effort, anti-poisoning)\n");
}

void test_gpu_logit_transforms_parity() {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::printf("  [SKIP] test_gpu_logit_transforms_parity (no HIP device visible)\n");
        return;
    }
    (void)hipSetDevice(0);
    hipStream_t stream = nullptr;
    assert(hipStreamCreate(&stream) == hipSuccess);

    // Simulate 4 TP shards covering V = 1024 (shard_rows = 256) and M = 6 rows with every combination:
    // row 0: XGrammar bitmask + repetition_penalty + presence_penalty + frequency_penalty + logit_bias + min_tokens EOS
    // row 1: bitmask only (single allowed token across shards)
    // row 2: negative & positive logits with repetition_penalty > 1.0 (verifies sign-aware multiply vs divide!)
    // row 3: no transforms (baseline LSE & top-k exactness)
    // row 4: sparse logit_bias + EOS suppress (-inf)
    // row 5: stochastic temp=0.7 with penalties + bitmask + draft probe + exact logprobs
    const int V = 1024;
    const int TP = 4;
    const int S = V / TP;
    const int M = 6;
    const int bm_stride = (V + 31) / 32;

    std::vector<float> h_logits_orig(static_cast<size_t>(M * V));
    for (int m = 0; m < M; ++m) {
        for (int v = 0; v < V; ++v) {
            // Deterministic pseudo-random spread in [-8.0, +8.0]
            uint32_t h = static_cast<uint32_t>((m + 1) * 2654435761u ^ (v + 17) * 2246822519u);
            float u = static_cast<float>(h & 0xFFFFu) / 65535.0f;
            h_logits_orig[static_cast<size_t>(m * V + v)] = (u * 16.0f) - 8.0f;
        }
    }
    // Plant clear peaks across different shards
    h_logits_orig[0 * V + 777] = 11.5f;   // shard 3, will be masked out by bitmask!
    h_logits_orig[0 * V + 311] = 10.2f;   // shard 1, allowed, penalized (repeated 3x)
    h_logits_orig[0 * V + 520] = 9.4f;    // shard 2, allowed, boosted +2.5 by logit_bias -> becomes #1!
    h_logits_orig[1 * V + 900] = -3.0f;   // shard 3, ONLY allowed token for row 1!
    h_logits_orig[2 * V + 10] = 15.0f;    // positive -> divided by rep=1.5 -> 10.0
    h_logits_orig[2 * V + 11] = -2.0f;    // negative -> multiplied by rep=1.5 -> -3.0
    h_logits_orig[2 * V + 12] = 11.0f;    // unpenalized -> becomes #1 (beats 10.0 and random [-8, 8])!
    h_logits_orig[4 * V + 2] = 20.0f;     // EOS token 2 suppressed via -inf bias (min_tokens)
    h_logits_orig[4 * V + 600] = 8.0f;    // boosted +3.0 -> becomes #1

    // Build bitmasks (2 mask rows: mask 0 for row 0 & 5, mask 1 for row 1)
    std::vector<int32_t> h_bitmasks(static_cast<size_t>(2 * bm_stride), 0);
    for (int v = 0; v < V; ++v) {
        if (v == 311 || v == 520 || v == 12 || v == 42 || (v >= 100 && v < 140) || v == 888) {
            h_bitmasks[0 * bm_stride + (v >> 5)] |= (1 << (v & 31));
        }
    }
    h_bitmasks[1 * bm_stride + (900 >> 5)] |= (1 << (900 & 31));

    // Sparse penalties & biases
    std::vector<int32_t> h_pen_ids, h_pen_cnts, h_bias_ids;
    std::vector<float> h_bias_vals;
    std::vector<gpu::GpuLogitRowTransform> h_rows(static_cast<size_t>(M));
    std::vector<SamplingParams> sps(static_cast<size_t>(M));
    std::vector<std::vector<int32_t>> pasts(static_cast<size_t>(M));
    std::vector<float> inv_temps(static_cast<size_t>(M), 1.0f);
    std::vector<int32_t> draft_toks = {311, 900, 10, 50, 600, 520};

    // Row 0
    sps[0].repetition_penalty = 1.25f;
    sps[0].presence_penalty = 0.6f;
    sps[0].frequency_penalty = 0.4f;
    sps[0].logit_bias = {{520, 2.5f}, {42, -1.5f}};
    sps[0].min_tokens = 3;
    pasts[0] = {311, 311, 311, 100, 888};
    // Row 1
    sps[1].temperature = 0.0f;
    // Row 2
    sps[2].repetition_penalty = 1.5f;
    pasts[2] = {10, 11};
    // Row 3: plain
    // Row 4: bias + min_tokens EOS suppress on token 2
    sps[4].logit_bias = {{600, 3.0f}};
    sps[4].min_tokens = 2;
    // Row 5: temp=0.7 + bitmask + penalties
    sps[5].temperature = 0.7f;
    sps[5].repetition_penalty = 1.15f;
    sps[5].frequency_penalty = 0.3f;
    pasts[5] = {520, 311, 311};
    inv_temps[5] = 1.0f / 0.7f;

    const std::unordered_set<int32_t> eos_set = {2};
    // Also test prompt-only token (cnt == 0) in row 0: token 100 appears in prompt only ->
    // repetition_penalty MUST apply, presence/frequency MUST NOT apply!
    // Also test same-token penalty + logit_bias + bitmask overlap in single kernel pass (verifies __syncthreads() race fix!).
    for (int m = 0; m < M; ++m) {
        gpu::GpuLogitRowTransform tr{};
        tr.rep_penalty = sps[static_cast<size_t>(m)].repetition_penalty;
        tr.pres_penalty = sps[static_cast<size_t>(m)].presence_penalty;
        tr.freq_penalty = sps[static_cast<size_t>(m)].frequency_penalty;
        tr.bitmask_row = (m == 0 || m == 5) ? 0 : (m == 1 ? 1 : -1);
        tr.pen_offset = static_cast<int32_t>(h_pen_ids.size());
        std::unordered_map<int32_t, int32_t> cnts;
        for (int32_t t : pasts[static_cast<size_t>(m)]) cnts[t] += 1;
        if (m == 0) cnts[100] = 0;  // prompt-only token: cnt == 0
        for (const auto& [tid, c] : cnts) {
            h_pen_ids.push_back(tid);
            h_pen_cnts.push_back(c);
        }
        tr.pen_count = static_cast<int32_t>(h_pen_ids.size()) - tr.pen_offset;
        tr.bias_offset = static_cast<int32_t>(h_bias_ids.size());
        for (const auto& [tid, bv] : sps[static_cast<size_t>(m)].logit_bias) {
            h_bias_ids.push_back(tid);
            h_bias_vals.push_back(bv);
        }
        if (m == 0) {
            // Overlap penalty + bias on token 311 (tests intra-kernel __syncthreads() ordering!)
            h_bias_ids.push_back(311);
            h_bias_vals.push_back(0.5f);
        }
        if (sps[static_cast<size_t>(m)].min_tokens > 0) {
            for (int32_t eid : eos_set) {
                h_bias_ids.push_back(eid);
                h_bias_vals.push_back(-std::numeric_limits<float>::infinity());
            }
        }
        tr.bias_count = static_cast<int32_t>(h_bias_ids.size()) - tr.bias_offset;
        h_rows[static_cast<size_t>(m)] = tr;
    }

    // Run GPU kernel per simulated TP shard and merge top-64 + LSE exactly like MiMoV2ModelPackage::sample_rows_gpu_zero_d2h!
    float *d_shard = nullptr, *d_bias_vals = nullptr, *d_inv_t = nullptr, *d_out_vals = nullptr, *d_out_stats = nullptr;
    int32_t *d_bm = nullptr, *d_pen_ids = nullptr, *d_pen_cnts = nullptr, *d_bias_ids = nullptr, *d_draft = nullptr, *d_out_ids = nullptr;
    gpu::GpuLogitRowTransform* d_rows = nullptr;
    assert(hipMalloc(&d_shard, static_cast<size_t>(M * S) * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_rows, static_cast<size_t>(M) * sizeof(gpu::GpuLogitRowTransform)) == hipSuccess);
    assert(hipMalloc(&d_bm, h_bitmasks.size() * sizeof(int32_t)) == hipSuccess);
    assert(hipMalloc(&d_pen_ids, h_pen_ids.size() * sizeof(int32_t)) == hipSuccess);
    assert(hipMalloc(&d_pen_cnts, h_pen_cnts.size() * sizeof(int32_t)) == hipSuccess);
    assert(hipMalloc(&d_bias_ids, h_bias_ids.size() * sizeof(int32_t)) == hipSuccess);
    assert(hipMalloc(&d_bias_vals, h_bias_vals.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_inv_t, static_cast<size_t>(M) * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_draft, static_cast<size_t>(M) * sizeof(int32_t)) == hipSuccess);
    assert(hipMalloc(&d_out_vals, static_cast<size_t>(M * 64) * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_out_ids, static_cast<size_t>(M * 64) * sizeof(int32_t)) == hipSuccess);
    assert(hipMalloc(&d_out_stats, static_cast<size_t>(M * 4) * sizeof(float)) == hipSuccess);

    assert(hipMemcpyAsync(d_rows, h_rows.data(), h_rows.size() * sizeof(gpu::GpuLogitRowTransform), hipMemcpyHostToDevice, stream) == hipSuccess);
    assert(hipMemcpyAsync(d_bm, h_bitmasks.data(), h_bitmasks.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream) == hipSuccess);
    assert(hipMemcpyAsync(d_pen_ids, h_pen_ids.data(), h_pen_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream) == hipSuccess);
    assert(hipMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), h_pen_cnts.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream) == hipSuccess);
    assert(hipMemcpyAsync(d_bias_ids, h_bias_ids.data(), h_bias_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream) == hipSuccess);
    assert(hipMemcpyAsync(d_bias_vals, h_bias_vals.data(), h_bias_vals.size() * sizeof(float), hipMemcpyHostToDevice, stream) == hipSuccess);
    assert(hipMemcpyAsync(d_inv_t, inv_temps.data(), static_cast<size_t>(M) * sizeof(float), hipMemcpyHostToDevice, stream) == hipSuccess);
    assert(hipMemcpyAsync(d_draft, draft_toks.data(), static_cast<size_t>(M) * sizeof(int32_t), hipMemcpyHostToDevice, stream) == hipSuccess);

    std::vector<std::vector<float>> sh_vals(TP, std::vector<float>(static_cast<size_t>(M * 64)));
    std::vector<std::vector<int32_t>> sh_ids(TP, std::vector<int32_t>(static_cast<size_t>(M * 64)));
    std::vector<std::vector<float>> sh_stats(TP, std::vector<float>(static_cast<size_t>(M * 4)));
    std::vector<float> h_shard_tmp(static_cast<size_t>(M * S));

    for (int r = 0; r < TP; ++r) {
        for (int m = 0; m < M; ++m) {
            std::memcpy(h_shard_tmp.data() + static_cast<size_t>(m * S),
                        h_logits_orig.data() + static_cast<size_t>(m * V + r * S),
                        static_cast<size_t>(S) * sizeof(float));
        }
        assert(hipMemcpyAsync(d_shard, h_shard_tmp.data(), h_shard_tmp.size() * sizeof(float), hipMemcpyHostToDevice, stream) == hipSuccess);
        gpu::apply_logit_transforms_f32(
            d_shard, d_rows, d_bm, bm_stride, d_pen_ids, d_pen_cnts, d_bias_ids, d_bias_vals,
            r * S, S, M, stream);
        gpu::shard_topk64_lse_f32(
            d_shard, d_inv_t, d_draft, r * S, S, M, d_out_vals, d_out_ids, d_out_stats, stream);
        assert(hipMemcpyAsync(sh_vals[r].data(), d_out_vals, static_cast<size_t>(M * 64) * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess);
        assert(hipMemcpyAsync(sh_ids[r].data(), d_out_ids, static_cast<size_t>(M * 64) * sizeof(int32_t), hipMemcpyDeviceToHost, stream) == hipSuccess);
        assert(hipMemcpyAsync(sh_stats[r].data(), d_out_stats, static_cast<size_t>(M * 4) * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess);
        assert(hipStreamSynchronize(stream) == hipSuccess);
    }

    // Compare every single row's merged top-1, top-5, exact LSE, exact logprobs, and draft logit against CPU reference!
    for (int m = 0; m < M; ++m) {
        std::vector<float> ref(h_logits_orig.begin() + m * V, h_logits_orig.begin() + (m + 1) * V);
        const auto& spm = sps[static_cast<size_t>(m)];
        std::unordered_map<int32_t, int> pcnt;
        for (int32_t t : pasts[static_cast<size_t>(m)]) pcnt[t] += 1;
        if (m == 0) pcnt[100] = 0;
        for (const auto& [tid, cnt] : pcnt) {
            if (tid < 0 || tid >= V) continue;
            float& x = ref[static_cast<size_t>(tid)];
            if (spm.repetition_penalty != 1.0f) x = (x > 0.0f) ? (x / spm.repetition_penalty) : (x * spm.repetition_penalty);
            if (cnt > 0) {
                if (spm.presence_penalty != 0.0f) x -= spm.presence_penalty;
                if (spm.frequency_penalty != 0.0f) x -= spm.frequency_penalty * static_cast<float>(cnt);
            }
        }
        for (const auto& [tid, bv] : spm.logit_bias) {
            if (tid >= 0 && tid < V) ref[static_cast<size_t>(tid)] += bv;
        }
        if (m == 0) ref[311] += 0.5f;
        if (spm.min_tokens > 0) {
            for (int32_t eid : eos_set) ref[static_cast<size_t>(eid)] = -std::numeric_limits<float>::infinity();
        }
        if (h_rows[static_cast<size_t>(m)].bitmask_row >= 0) {
            const int32_t* bm = h_bitmasks.data() + h_rows[static_cast<size_t>(m)].bitmask_row * bm_stride;
            for (int v = 0; v < V; ++v) {
                if (((bm[v >> 5] >> (v & 31)) & 1) == 0) ref[static_cast<size_t>(v)] = -std::numeric_limits<float>::infinity();
            }
        }
        // CPU scaled LSE and sorted top-5
        const float inv_t = inv_temps[static_cast<size_t>(m)];
        float ref_max = -1e30f;
        for (int v = 0; v < V; ++v) {
            if (std::isfinite(ref[static_cast<size_t>(v)])) ref_max = std::max(ref_max, ref[static_cast<size_t>(v)] * inv_t);
        }
        double ref_sum = 0.0;
        for (int v = 0; v < V; ++v) {
            if (std::isfinite(ref[static_cast<size_t>(v)])) {
                ref_sum += std::exp(static_cast<double>(ref[static_cast<size_t>(v)] * inv_t - ref_max));
            }
        }
        const double ref_lse = static_cast<double>(ref_max) + std::log(std::max(ref_sum, 1e-30));

        std::vector<std::pair<float, int32_t>> ref_pairs;
        for (int v = 0; v < V; ++v) {
            if (std::isfinite(ref[static_cast<size_t>(v)])) ref_pairs.push_back({ref[static_cast<size_t>(v)] * inv_t, v});
        }
        std::sort(ref_pairs.begin(), ref_pairs.end(), [](auto& a, auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });

        // Merge GPU shards
        float g_max = -1e30f;
        float g_draft = -1e30f;
        for (int r = 0; r < TP; ++r) {
            g_max = std::max(g_max, sh_stats[r][static_cast<size_t>(m * 4 + 0)]);
            if (sh_stats[r][static_cast<size_t>(m * 4 + 3)] > 0.5f) {
                g_draft = sh_stats[r][static_cast<size_t>(m * 4 + 2)];
            }
        }
        double g_sum = 0.0;
        for (int r = 0; r < TP; ++r) {
            float sm = sh_stats[r][static_cast<size_t>(m * 4 + 0)];
            float ss = sh_stats[r][static_cast<size_t>(m * 4 + 1)];
            if (ss > 0.0f && sm > -1e29f) g_sum += static_cast<double>(ss) * std::exp(static_cast<double>(sm - g_max));
        }
        const double g_lse = static_cast<double>(g_max) + std::log(std::max(g_sum, 1e-30));

        std::vector<std::pair<float, int32_t>> gpu_pairs;
        for (int r = 0; r < TP; ++r) {
            for (int k = 0; k < 64; ++k) {
                int32_t tid = sh_ids[r][static_cast<size_t>(m * 64 + k)];
                float val = sh_vals[r][static_cast<size_t>(m * 64 + k)];
                if (tid >= 0 && val > -1e29f) gpu_pairs.push_back({val, tid});
            }
        }
        std::sort(gpu_pairs.begin(), gpu_pairs.end(), [](auto& a, auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });

        assert(!gpu_pairs.empty() && !ref_pairs.empty());
        assert(gpu_pairs[0].second == ref_pairs[0].second);
        assert(std::abs(g_lse - ref_lse) < 1e-3);
        int check_k = std::min<int>(5, static_cast<int>(std::min(gpu_pairs.size(), ref_pairs.size())));
        for (int k = 0; k < check_k; ++k) {
            assert(gpu_pairs[static_cast<size_t>(k)].second == ref_pairs[static_cast<size_t>(k)].second);
            double gpu_lp = static_cast<double>(gpu_pairs[static_cast<size_t>(k)].first) - g_lse;
            double ref_lp = static_cast<double>(ref_pairs[static_cast<size_t>(k)].first) - ref_lse;
            assert(std::abs(gpu_lp - ref_lp) < 1e-3);
        }
        float ref_draft = ref[static_cast<size_t>(draft_toks[static_cast<size_t>(m)])] * inv_t;
        if (std::isfinite(ref_draft)) {
            assert(std::abs(g_draft - ref_draft) < 1e-4f);
        }
        // Explicit expected winners
        if (m == 0) assert(gpu_pairs[0].second == 520);
        if (m == 1) { assert(gpu_pairs.size() == 1 && gpu_pairs[0].second == 900); assert(std::abs(gpu_pairs[0].first - g_lse) < 1e-4); }
        if (m == 2) assert(gpu_pairs[0].second == 12);
        if (m == 4) assert(gpu_pairs[0].second == 600);
    }

    (void)hipFree(d_shard); (void)hipFree(d_rows); (void)hipFree(d_bm);
    (void)hipFree(d_pen_ids); (void)hipFree(d_pen_cnts); (void)hipFree(d_bias_ids); (void)hipFree(d_bias_vals);
    (void)hipFree(d_inv_t); (void)hipFree(d_draft); (void)hipFree(d_out_vals); (void)hipFree(d_out_ids); (void)hipFree(d_out_stats);
    (void)hipStreamDestroy(stream);
    std::printf("  [PASS] test_gpu_logit_transforms_parity (4-shard HIP apply_logit_transforms_f32 + shard_topk64_lse_f32 exact parity vs CPU ref for bitmask, rep/pres/freq penalties, logit_bias, min_tokens EOS, exact LSE & logprobs)\n");
}

void test_production_kv_scheduler_and_http_features() {
    // 1. Unit test: cache_salt tenant isolation + clear_prefix_cache() (/flush_cache)
    {
        PagedKVCacheManager kv(512, true);
        std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80};
        auto a1 = kv.allocate_hybrid_for_request("tA-1", prompt, 4, true, "tenant-A");
        assert(a1.cached_prefix_len == 0);
        std::vector<int32_t> full = prompt;
        full.push_back(90);
        kv.release_request("tA-1", &full, true, "tenant-A");

        // Same prompt under tenant-B MUST NOT hit tenant-A's KV cache!
        auto b1 = kv.allocate_hybrid_for_request("tB-1", prompt, 4, true, "tenant-B");
        assert(b1.cached_prefix_len == 0);
        kv.release_request("tB-1", &full, true, "tenant-B");

        // Same prompt under unsalted default MUST NOT hit tenant-A or tenant-B!
        auto d1 = kv.allocate_hybrid_for_request("def-1", prompt, 4, true, "");
        assert(d1.cached_prefix_len == 0);
        kv.release_request("def-1", nullptr, false, "");

        // Same prompt under tenant-A MUST hit tenant-A's cached prefix!
        auto a2 = kv.allocate_hybrid_for_request("tA-2", prompt, 4, true, "tenant-A");
        assert(a2.cached_prefix_len == static_cast<int>(prompt.size()) - 1);
        kv.release_request("tA-2", &full, true, "tenant-A");

        // clear_prefix_cache() flushes BOTH default and salted roots!
        assert(kv.num_cached_slots() > 0);
        int flushed = kv.clear_prefix_cache();
        assert(flushed > 0);
        assert(kv.num_cached_slots() == 0);
        auto a3 = kv.allocate_hybrid_for_request("tA-3", prompt, 4, true, "tenant-A");
        assert(a3.cached_prefix_len == 0);
        kv.release_request("tA-3", nullptr, false, "tenant-A");
    }

    // 2. Unit test: Scheduler priority ordering + max_waiting_requests backpressure (try_submit -> false) + timeout_ms
    {
        class SlowMockModel final : public ModelPackage {
        public:
            std::mutex mu_;
            std::vector<std::string> admit_order_;
            std::atomic<bool> block_{false};
            std::atomic<int> mm_prefill_seen_{0};
            std::string model_type() const override { return "slow-mock"; }
            std::string hf_architecture() const override { return "SlowMockForCausalLM"; }
            int vocab_size() const override { return 32; }
            const std::unordered_set<int32_t>& eos_token_ids() const override {
                static std::unordered_set<int32_t> s = {2};
                return s;
            }
            int num_layers() const override { return 1; }
            int hidden_size() const override { return 16; }
            int max_position_embeddings() const override { return 128; }
            ModelTopologySpec topology_spec() const override { return ModelTopologySpec{}; }
            EngineCapabilities capabilities() const override { return EngineCapabilities{}; }
            ModelCacheSpec cache_spec() const override { return ModelCacheSpec{}; }
            std::string default_reasoning_parser() const override { return "none"; }
            std::string default_tool_call_parser() const override { return "none"; }
            void load() override {}
            std::vector<int32_t> encode_text(std::string_view t) const override {
                std::vector<int32_t> ids;
                for (char c : t) ids.push_back(3 + (static_cast<unsigned char>(c) % 20));
                if (ids.empty()) ids.push_back(3);
                return ids;
            }
            std::string decode_tokens(const std::vector<int32_t>& ids, bool) const override {
                return std::string(ids.size(), 'x');
            }
            PreparedInputs prepare_chat_inputs(const Json& msgs, const Json&, bool, bool) const override {
                PreparedInputs p;
                p.prompt_token_ids = {4, 5, 6};
                if (msgs.dump().find("img") != std::string::npos) {
                    PreprocessedVisual vis;
                    vis.grid_t = 1; vis.grid_h = 2; vis.grid_w = 2;
                    p.multimodal.images.push_back(std::move(vis));
                }
                return p;
            }
            StepOutput prefill_chunk(GenerationRequest& req, int, int, bool, bool) override {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    admit_order_.push_back(req.request_id);
                }
                if (!req.multimodal.images.empty()) mm_prefill_seen_.fetch_add(1);
                while (block_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
                StepOutput out; out.next_token_ids = {7}; out.accepted_count = 1;
                return out;
            }
            std::unordered_map<std::string, StepOutput> decode_step(
                const std::vector<GenerationRequest*>& reqs) override {
                std::unordered_map<std::string, StepOutput> res;
                for (auto* r : reqs) {
                    StepOutput o; o.next_token_ids = {2}; o.accepted_count = 1;
                    res[r->request_id] = std::move(o);
                }
                return res;
            }
        };

        LaminarConfig cfg;
        cfg.kv_pool_tokens = 2048;
        cfg.max_seq_len = 128;
        cfg.max_num_seqs = 1;
        cfg.max_waiting_requests = 2;
        cfg.http_threads = 4;
        cfg.enable_speculative = false;
        cfg.enable_spatial_partition = false;
        cfg.log_stats_interval_s = 0.0;
        cfg.port = 0;
        cfg.host = "127.0.0.1";

        SlowMockModel model;
        LaminarScheduler sched(cfg, model);
        sched.start();

        // Block the single active slot so subsequent requests sit in `waiting_`
        model.block_.store(true);
        std::atomic<int> done_cnt{0};
        auto mk = [&](const std::string& id, int prio) {
            auto r = std::make_shared<GenerationRequest>();
            r->request_id = id;
            r->prompt_token_ids = {4, 5, 6};
            r->sampling.max_tokens = 2;
            r->priority = prio;
            r->parse_chat = false;
            r->on_delta = [&](const EngineOutputDelta&, bool d) { if (d) done_cnt.fetch_add(1); };
            return r;
        };
        assert(sched.try_submit(mk("blocker", 0)));
        for (int ms = 0; ms < 500; ++ms) {
            std::lock_guard<std::mutex> lk(model.mu_);
            if (!model.admit_order_.empty()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        // Now waiting_ holds up to 2: submit low priority (-5) then high priority (+50); 3rd MUST fail backpressure!
        assert(sched.try_submit(mk("low-prio", -5)));
        assert(sched.try_submit(mk("high-prio", 50)));
        assert(!sched.try_submit(mk("overflow-503", 100)));
        assert(sched.snapshot_metrics().at("requests_rejected_503").as_int() == 1);

        // Unblock and wait for all 3 admitted requests; high-prio MUST be admitted BEFORE low-prio!
        model.block_.store(false);
        for (int ms = 0; ms < 2000 && done_cnt.load() < 3; ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert(done_cnt.load() == 3);
        {
            std::lock_guard<std::mutex> lk(model.mu_);
            assert(model.admit_order_.size() == 3);
            assert(model.admit_order_[0] == "blocker");
            assert(model.admit_order_[1] == "high-prio");
            assert(model.admit_order_[2] == "low-prio");
        }

        // 3. Live HTTP integration tests: bounded worker pool, X-Request-Id, 503 backpressure,
        //    multi-prompt /v1/completions (string[] + int[][]), n>1 multimodal sharing,
        //    /v1/tokenize & /v1/detokenize aliases, /health_generate, /v1/loads, /server_info,
        //    /flush_cache, /abort_request, OpenAI error taxonomy, and Prometheus TTFT/ITL/E2E histograms!
        HttpServer srv(cfg, model, sched);
        int port = srv.start_async();
        auto http_raw = [&](const std::string& method, const std::string& path, const std::string& body = "",
                            const std::string& extra_hdrs = "") -> std::pair<int, std::pair<std::string, std::string>> {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in sa{}; sa.sin_family = AF_INET; sa.sin_port = htons(static_cast<uint16_t>(port));
            ::inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
            assert(::connect(fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0);
            std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n" +
                              extra_hdrs + "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            assert(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
            std::string resp; char buf[4096];
            while (true) { ssize_t n = ::recv(fd, buf, sizeof(buf), 0); if (n <= 0) break; resp.append(buf, static_cast<size_t>(n)); }
            ::close(fd);
            size_t sep = resp.find("\r\n\r\n");
            assert(sep != std::string::npos);
            int status = std::atoi(resp.c_str() + 9);
            return {status, {resp.substr(0, sep), resp.substr(sep + 4)}};
        };

        // X-Request-Id echo & /health_generate & /v1/loads & /server_info
        auto [st_hg, p_hg] = http_raw("GET", "/health_generate", "", "X-Request-Id: trace-abc-123\r\n");
        assert(st_hg == 200 && p_hg.first.find("X-Request-Id: trace-abc-123") != std::string::npos);
        Json j_hg = Json::parse(p_hg.second);
        assert(j_hg.at("status").as_string() == "ok" && j_hg.at("generated_tokens").as_int() >= 1);

        auto [st_ld, p_ld] = http_raw("GET", "/v1/loads");
        assert(st_ld == 200);
        Json j_ld = Json::parse(p_ld.second);
        assert(j_ld.at("http_workers").as_int() == 4 && j_ld.at("max_waiting_requests").as_int() == 2);

        auto [st_si, p_si] = http_raw("GET", "/server_info");
        assert(st_si == 200 && Json::parse(p_si.second).at("http_threads").as_int() == 4);

        // /v1/tokenize & /v1/detokenize aliases
        auto [st_tk, p_tk] = http_raw("POST", "/v1/tokenize", R"({"prompt":"abc"})");
        assert(st_tk == 200 && Json::parse(p_tk.second).at("count").as_int() == 3);
        auto [st_dt, p_dt] = http_raw("POST", "/v1/detokenize", R"({"tokens":[4,5,6]})");
        assert(st_dt == 200 && Json::parse(p_dt.second).at("text").as_string() == "xxx");

        // Verify HTTP 503 + Retry-After when multi-prompt fan-out exceeds `max_waiting_requests=2`!
        {
            model.block_.store(true);
            auto [st_503, p_503] = http_raw("POST", "/v1/completions",
                R"({"prompt":["a","bb","ccc"],"max_tokens":2,"n":2,"temperature":0})");
            model.block_.store(false);
            assert(st_503 == 503);
            assert(p_503.first.find("Retry-After: 1") != std::string::npos);
            Json j_503 = Json::parse(p_503.second);
            assert(j_503.at("error").at("type").as_string() == "service_unavailable_error");
            assert(j_503.at("error").at("code").as_string() == "server_overloaded");
        }
        {
            auto [st_pm1, p_pm1] = http_raw("GET", "/metrics");
            assert(st_pm1 == 200);
            assert(p_pm1.second.find("laminar_requests_rejected_503 2") != std::string::npos);
        }
        srv.stop();
        sched.drain(1000);
        sched.stop();

        // Start a second server with ample queue depth (max_waiting_requests=64) to test multi-prompt + n>1 multimodal!
        cfg.max_num_seqs = 16;
        cfg.max_waiting_requests = 64;
        LaminarScheduler sched2(cfg, model);
        sched2.start();
        HttpServer srv2(cfg, model, sched2);
        port = srv2.start_async();

        // Multi-prompt /v1/completions: string array ["a","bb","ccc"] with n=2 -> 6 choices!
        auto [st_mp, p_mp] = http_raw("POST", "/v1/completions",
            R"({"prompt":["a","bb","ccc"],"max_tokens":2,"n":2,"echo":true,"temperature":0})");
        assert(st_mp == 200);
        Json j_mp = Json::parse(p_mp.second);
        assert(j_mp.at("choices").size() == 6);
        assert(j_mp.at("choices")[0].at("text").as_string().rfind("a", 0) == 0);
        assert(j_mp.at("choices")[2].at("text").as_string().rfind("bb", 0) == 0);
        assert(j_mp.at("choices")[4].at("text").as_string().rfind("ccc", 0) == 0);
        assert(j_mp.at("usage").at("prompt_tokens").as_int() == 1 + 2 + 3);

        // Multi-prompt /v1/completions: nested token-ID array [[4,5],[6,7,8]]
        auto [st_mi, p_mi] = http_raw("POST", "/v1/completions", R"({"prompt":[[4,5],[6,7,8]],"max_tokens":2,"temperature":0})");
        assert(st_mi == 200);
        Json j_mi = Json::parse(p_mi.second);
        assert(j_mi.at("choices").size() == 2 && j_mi.at("usage").at("prompt_tokens").as_int() == 5);

        // n>1 multimodal sharing: ALL 3 choices must receive the image payload!
        model.mm_prefill_seen_.store(0);
        auto [st_mm, p_mm] = http_raw("POST", "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"describe img"}],"n":3,"max_tokens":2,"temperature":0})");
        assert(st_mm == 200 && Json::parse(p_mm.second).at("choices").size() == 3);
        assert(model.mm_prefill_seen_.load() == 3);
        // Verify completion_tokens_details.reasoning_tokens is present in usage
        assert(Json::parse(p_mm.second).at("usage").at("completion_tokens_details").contains("reasoning_tokens"));

        // Content-hashed multimodal prefix caching through LaminarScheduler:
        // Turn 1 with image sentinel keys caches prefix; Turn 2 with same image gets full cache hit;
        // Turn 3 with DIFFERENT image sentinel keys at the same position diverges cleanly at the image!
        {
            auto req1 = std::make_shared<GenerationRequest>();
            req1->request_id = "mm-sched-1";
            req1->prompt_token_ids = {11, 12, 10, 10, 10, 13, 14};
            req1->cache_token_ids  = {11, 12, -101, -102, -103, 13, 14};
            PreprocessedVisual vis1; vis1.grid_t = 1; vis1.grid_h = 2; vis1.grid_w = 2;
            req1->multimodal.images.push_back(vis1);
            req1->sampling.temperature = 0.0f; req1->sampling.max_tokens = 2;
            sched2.submit(req1);
            sched2.drain(2000);
            assert(req1->cached_prefix_len == 0);

            auto req2 = std::make_shared<GenerationRequest>();
            req2->request_id = "mm-sched-2";
            req2->prompt_token_ids = {11, 12, 10, 10, 10, 13, 14, 15, 16};
            req2->cache_token_ids  = {11, 12, -101, -102, -103, 13, 14, 15, 16};
            req2->multimodal.images.push_back(vis1);
            req2->sampling.temperature = 0.0f; req2->sampling.max_tokens = 2;
            sched2.submit(req2);
            sched2.drain(2000);
            assert(req2->cached_prefix_len == 7);

            auto req3 = std::make_shared<GenerationRequest>();
            req3->request_id = "mm-sched-3";
            req3->prompt_token_ids = {11, 12, 10, 10, 10, 13, 14, 15, 16};
            req3->cache_token_ids  = {11, 12, -901, -902, -903, 13, 14, 15, 16};
            req3->multimodal.images.push_back(vis1);
            req3->sampling.temperature = 0.0f; req3->sampling.max_tokens = 2;
            sched2.submit(req3);
            sched2.drain(2000);
            assert(req3->cached_prefix_len == 2);
        }

        // /flush_cache & /abort_request
        auto [st_fc, p_fc] = http_raw("POST", "/flush_cache", "{}");
        assert(st_fc == 200 && Json::parse(p_fc.second).at("status").as_string() == "ok");
        auto [st_ab, p_ab] = http_raw("POST", "/abort_request", R"({"rid":"nonexistent-id"})");
        assert(st_ab == 200 && !Json::parse(p_ab.second).at("aborted").as_bool());

        // OpenAI error taxonomy: 404 model_not_found has type/code/param fields
        auto [st_404, p_404] = http_raw("GET", "/v1/models/does-not-exist");
        assert(st_404 == 404);
        Json j_404 = Json::parse(p_404.second);
        assert(j_404.at("error").at("code").as_string() == "model_not_found");
        assert(j_404.at("error").at("param").as_string() == "model");

        // Prometheus /metrics includes TTFT, ITL, E2E histograms & HTTP worker gauges
        auto [st_pm, p_pm] = http_raw("GET", "/metrics");
        assert(st_pm == 200);
        assert(p_pm.second.find("laminar_time_to_first_token_ms_bucket{le=\"+Inf\"}") != std::string::npos);
        assert(p_pm.second.find("laminar_inter_token_latency_ms_bucket{le=\"+Inf\"}") != std::string::npos);
        assert(p_pm.second.find("laminar_e2e_request_latency_ms_bucket{le=\"+Inf\"}") != std::string::npos);
        assert(p_pm.second.find("laminar_http_workers 4") != std::string::npos);

        srv2.stop();
        sched2.drain(1000);
        sched2.stop();
    }
    std::printf("  [PASS] test_production_kv_scheduler_and_http_features (cache_salt isolation, /flush_cache, priority ordering, 503 backpressure, bounded pool, X-Request-Id, multi-prompt completions, n>1 multimodal, /health_generate, /v1/loads, /server_info, /v1/tokenize, /abort_request, TTFT/ITL/E2E histograms)\n");
}

constexpr const char* dsv41_checkpoint = "/root/furnace-test/models/DeepSeek-V4.1-Flash-1017";

void test_dsv41_tokenizer_and_engram() {
    using namespace dsv41;
    const std::vector<int64_t> multipliers{
        76632096046245, 4839876093313, 35959672319349, 73987337458391,
        67716810739261, 51510806800915, 30921347202721, 82619226485591};
    assert(compute_engram_hash_multipliers({1, 14}, 4, 99092) == multipliers);

    const auto path = std::filesystem::path(dsv41_checkpoint) / "tokenizer.json";
    if (!std::filesystem::exists(path)) {
        std::printf("  [SKIP] checkpoint-dependent DeepSeek-V4.1 tokenizer and Engram fixtures\n");
        return;
    }
    BpeTokenizer tok;
    tok.load_from_file(path.string());
    assert(tok.vocab_size() == 129280 && tok.pretokenizer_mode() == BpeTokenizer::PreTokenizerMode::DeepSeekV4);
    // Actual added-token spellings in the checkpoint: the DSML marker does not include angle brackets.
    for (const auto& [text, id] : std::initializer_list<std::pair<const char*, int32_t>>{
             {"<｜begin▁of▁sentence｜>", 0}, {"<｜end▁of▁sentence｜>", 1}, {"<｜▁pad▁｜>", 2},
             {"<think>", 128821}, {"</think>", 128822}, {"｜DSML｜", 128825}, {"<｜deepseek_image｜>", 129264}}) {
        assert(tok.token_to_id(text) == id && tok.id_to_token(id) == text);
        assert(tok.encode(text) == std::vector<int32_t>{id});
        assert(tok.decode({id}, false) == text);
    }
    // Golden IDs from HF Tokenizer.encode(add_special_tokens=False), not just lossless decoding.
    auto check_tokens = [&](const char* text, const std::vector<int32_t>& expected) {
        const auto ids = tok.encode(text);
        assert(ids == expected && tok.decode(ids, false) == text);
    };
    check_tokens("Hello, world!", {19923, 14, 2058, 3});
    check_tokens("漢字とかなカナ", {29069, 2024, 2495, 49534, 15961, 27071});
    check_tokens("123456", {6895, 18009});  // "123", "456"
    check_tokens("!?Latin...text", {3, 33, 78951, 1613, 2067});
    check_tokens("def f(x):\n    return x + 1", {3465, 285, 4042, 3395, 361, 1354, 1527, 940, 223, 19});
    check_tokens("<｜DSML｜ calls>", {30, 128825, 10699, 32});

    Dsv41EngramHasher h;
    h.init(tok, {});
    assert(h.enabled() && h.num_layers() == 2 && h.num_hash_cols() == 24);
    assert(h.token_map().size() == tok.vocab_size());
    assert(h.config().compressed_vocab_size == 99092 && *std::max_element(h.token_map().begin(), h.token_map().end()) == 99091);
    assert(h.token_map().at(19923) == h.token_map().at(33310));  // Hello / hello
    assert(h.compressed_pad_id() == 2 && h.token_map().at(2) == h.compressed_pad_id());
    assert(h.multipliers_flat() == multipliers);
    assert(h.layer_hash_index(1) == 0 && h.layer_hash_index(14) == 1 && h.layer_hash_index(2) == -1);
    assert(h.column_bounds(0).back() == 384006168 && h.column_bounds(1).back() == 384016682);
    const std::array<int32_t, 9> tokens{0, 1, 2, 3, 129264, 19923, 33, 14, 6895};
    const auto batch = h.hash_sequence(tokens.data(), tokens.size(), 0);
    constexpr int stride = 2 * 24;
    assert(batch.size() == tokens.size() * stride);
    int32_t hist[3] = {2, 2, 2};
    for (size_t t = 0; t < tokens.size(); ++t) {
        std::array<int64_t, stride> row;
        h.hash_single(tokens[t], t, hist, row.data());
        assert(std::equal(row.begin(), row.end(), batch.begin() + t * stride));
        hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = tokens[t];
        for (int l = 0; l < 2; ++l) {
            const auto& bounds = h.column_bounds(l);
            assert(bounds.size() == 25 && bounds.front() == 0);
            for (int c = 0; c < 24; ++c) {
                assert(row[l * 24 + c] >= bounds[c] && row[l * 24 + c] < bounds[c + 1]);
            }
        }
    }
    // Independent goldens for n=2,3,4 in each layer's disjoint prime columns, with history [0,1,2].
    const int cols[] = {0, 8, 16, 23, 24, 32, 40, 47};
    const int64_t expected[] = {7010988, 129446738, 262357271, 376960809, 13250800, 138740953, 264875203, 381870940};
    for (size_t i = 0; i < std::size(cols); ++i) assert(batch[3 * stride + cols[i]] == expected[i]);
    const auto chunk = h.hash_sequence(tokens.data() + 3, tokens.size() - 3, 3, tokens.data(), 3);
    assert(std::equal(chunk.begin(), chunk.end(), batch.begin() + 3 * stride, batch.end()));
    // Image position hashes as all-pad; subsequent tokens must be identical to a fresh sequence.
    const int32_t pad = 2;
    const auto all_pad = h.hash_sequence(&pad, 1, 0);
    assert(std::equal(all_pad.begin(), all_pad.end(), batch.begin() + 4 * stride));
    const auto restarted = h.hash_sequence(tokens.data() + 5, tokens.size() - 5, 0);
    assert(std::equal(restarted.begin(), restarted.end(), batch.begin() + 5 * stride, batch.end()));
}

void test_dsv41_parsers() {
    register_builtin_parsers();
    const Json tools = Json::parse(R"([{"type":"function","function":{"name":"inspect"}},
                                       {"type":"function","function":{"name":"get_time"}}])");
    const std::string typed =
        "<｜DSML｜ invoke name=\"inspect\">\n"
        "<｜DSML｜ parameter name=\"s\" string=\"true\">false</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"n\" string=\"false\">17</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"b\" string=\"false\">false</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"o\" string=\"false\">{\"x\":2}</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"a\" string=\"false\">[1,\"二\"]</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>";
    const std::string zero = "<｜DSML｜ invoke name=\"get_time\"/>";
    const Json args = Json::parse(R"({"s":"false","n":17,"b":false,"o":{"x":2},"a":[1,"二"]})");
    auto check = [&](const std::string& invokes, const std::vector<std::string>& names, bool prompt_open) {
        const std::string block = "\n\n<｜DSML｜ calls>\n" + invokes + "\n</｜DSML｜ calls>";
        auto check_calls = [&](const std::vector<ParsedToolCall>& calls) {
            assert(calls.size() == names.size());
            for (size_t i = 0; i < calls.size(); ++i) {
                assert(calls[i].name == names[i] && !calls[i].id.empty());
                assert(i == 0 || calls[i - 1].id != calls[i].id);
                assert(Json::parse(calls[i].arguments) == (names[i] == "inspect" ? args : Json::object()));
            }
        };
        auto tool = ToolCallParserRegistry::instance().create("deepseek_v41_dsml");
        const auto standalone = tool->parse_complete("before" + block + "after", tools);
        assert(standalone.normal_text == "beforeafter");
        check_calls(standalone.tool_calls);

        const std::string text = std::string(prompt_open ? "" : "<think>") + "reasoning...</think>\n\nbefore" + block + "after";
        ChatResponseParser parser(ReasoningParserRegistry::instance().create("deepseek_v41", prompt_open), std::move(tool));
        auto check_combined = [&](const CombinedParseDelta& d) {
            assert(d.reasoning_content == "reasoning..." && d.content == "beforeafter");
            check_calls(d.tool_calls);
            std::vector<std::string> streamed_names(names.size()), streamed_args(names.size()), streamed_ids(names.size());
            for (const auto& td : d.tool_deltas) {
                assert(td.index >= 0 && static_cast<size_t>(td.index) < names.size());
                if (!td.id.empty()) streamed_ids[td.index] = td.id;
                streamed_names[td.index] += td.name;
                streamed_args[td.index] += td.arguments;
            }
            for (size_t i = 0; i < names.size(); ++i) {
                assert(streamed_ids[i] == d.tool_calls[i].id && streamed_names[i] == names[i]);
                assert(Json::parse(streamed_args[i]) == Json::parse(d.tool_calls[i].arguments));
            }
        };
        check_combined(parser.parse_complete(text, tools));
        for (size_t step : {1, 3, 7}) {  // Byte splits intentionally cut full-width bars and UTF-8 values.
            parser.reset();
            CombinedParseDelta full;
            auto append = [&](CombinedParseDelta d) {
                full.reasoning_content += d.reasoning_content;
                full.content += d.content;
                for (auto& tc : d.tool_calls) full.tool_calls.push_back(std::move(tc));
                for (auto& td : d.tool_deltas) full.tool_deltas.push_back(std::move(td));
            };
            for (size_t i = 0; i < text.size(); i += step) append(parser.feed(std::string_view(text).substr(i, step), tools));
            append(parser.flush(tools));
            check_combined(full);
        }
    };
    check(typed, {"inspect"}, false);
    check(zero, {"get_time"}, false);
    check(typed + "\n" + zero, {"inspect", "get_time"}, true);
}

void test_dsv41_grammar() {
    const Json tools = Json::parse(R"([{"type":"function","function":{"name":"count","parameters":{
        "type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}},
        {"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}}])");
    const Json named = Json::parse(R"({"type":"function","function":{"name":"count"}})");
    auto build = [&](const Json& choice) {
        auto spec = GrammarEngine::build_tool_choice_constraint(tools, choice, "deepseek_v41_dsml", true, false);
        assert(spec.kind == GrammarConstraintSpec::Kind::StructuralTag);
        return spec;
    };
    const auto required = build(Json("required"));
    const auto count_only = build(named);
    if (!GrammarEngine::available()) return;

    // A tiny raw vocabulary exercises real token acceptance, without compiling over the 129k model vocabulary.
    const std::vector<std::string> vocab = {
        "<eos>", "\n\n<｜DSML｜ calls>\n", "<｜DSML｜ invoke name=\"count\">",
        "\n<｜DSML｜ parameter name=\"n\" string=\"false\">", "17", "</｜DSML｜ parameter>",
        "\n</｜DSML｜ invoke>", "\n</｜DSML｜ calls>", "<｜DSML｜ invoke name=\"get_time\">", "\n", "not-a-number"};
    enum { eos, open, count, param, integer, end_param, end_invoke, end_calls, get_time, newline, invalid };
    GrammarEngine engine(vocab, GrammarEngine::VocabEncoding::Raw, vocab.size(), {eos}, false, 1);
    auto accepts = [&](const GrammarConstraintSpec& spec, std::initializer_list<int> ids) {
        auto m = engine.compile_matcher(spec);
        for (int id : ids) if (!m->accept_token(id)) return false;
        return m->accept_token(eos) && m->is_terminated();
    };
    assert(accepts(required, {open, get_time, end_invoke, newline, count, param, integer, end_param, end_invoke, end_calls}));
    assert(accepts(count_only, {open, count, param, integer, end_param, end_invoke, end_calls}));
    assert(!accepts(count_only, {open, get_time, end_invoke, end_calls}));
    for (const auto* spec : {&required, &count_only}) {
        assert(!accepts(*spec, {invalid}));
        assert(!accepts(*spec, {open, count, param, invalid, end_param, end_invoke, end_calls}));
        assert(!accepts(*spec, {open, count, end_invoke, end_calls}));
    }
}

void test_dsv41_chat_prompt() {
    using namespace dsv41;
    const Json turns = Json::parse(R"([
        {"role":"system","content":"Policy."},{"role":"user","content":"First?"},
        {"role":"assistant","reasoning_content":"private","content":"Answer."},{"role":"user","content":"Next?"}
    ])");
    const Json no_tools = Json::array();
    Dsv41ChatTemplateOptions opts;
    const std::string bos = "<｜begin▁of▁sentence｜><｜System｜>";
    const std::string start = "Policy.<｜User｜>First?<｜Assistant｜>";
    const std::string end = "Answer.<｜end▁of▁sentence｜><｜User｜>Next?<｜Assistant｜>";
    for (bool drop : {true, false}) {
        opts.drop_thinking = drop;
        for (int budget : {50, 75, 100}) {
            opts.reasoning_effort = budget;
            const std::string prefix = bos + "Reasoning Effort: " + std::to_string(budget) +
                " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            assert(render_dsv41_chat_prompt(turns, no_tools, opts).prompt_text ==
                   prefix + start + (drop ? "</think>" : "<think>private</think>") + end + "<think>");
        }
    }
    opts.enable_thinking = false;
    // HF emits the closing tag alone when thinking is off.
    assert(render_dsv41_chat_prompt(turns, no_tools, opts).prompt_text == bos + start + "</think>" + end + "</think>");

    const Json tools = Json::parse(R"([{"type":"function","function":{"name":"lookup","parameters":{
        "type":"object","properties":{"q":{"type":"string"}}}}},
        {"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}}])");
    const Json history = Json::parse(R"([
        {"role":"user","content":"Find it."},{"role":"assistant","content":"Looking.","reasoning_content":"choose tools",
         "tool_calls":[{"id":"a","function":{"name":"lookup","arguments":{"q":"city"}}},
                       {"id":"b","function":{"name":"get_time","arguments":{}}}]},
        {"role":"tool","tool_call_id":"b","content":"12:00"},{"role":"tool","tool_call_id":"a","content":"Osaka"}
    ])");
    opts = {};
    const std::string prompt = render_dsv41_chat_prompt(history, tools, opts).prompt_text;
    for (const auto& t : tools.as_array()) assert(prompt.find(t.at("function").dump()) != std::string::npos);
    assert(prompt.ends_with(
        "<｜User｜>Find it.<｜Assistant｜><think>choose tools</think>Looking.\n\n"
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n"
        "<｜DSML｜ parameter name=\"q\" string=\"true\">city</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"get_time\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
        "<｜User｜><tool_result>Osaka</tool_result>\n\n<tool_result>12:00</tool_result><｜Assistant｜><think>"));

    const Json mm = Json::parse(R"([
        {"role":"user","content":[{"type":"image_url","image_url":{"url":"first.png"}},{"type":"text","text":"first"}]},
        {"role":"assistant","content":"ok"},{"role":"user","content":[{"type":"text","text":"second"},
         {"type":"image","source":{"url":"second.png"}}]}
    ])");
    const auto rendered = render_dsv41_chat_prompt(mm, no_tools, opts);
    assert(rendered.prompt_text.ends_with(
        "<｜User｜><｜deepseek_image｜>\n\nfirst<｜Assistant｜></think>ok<｜end▁of▁sentence｜>"
        "<｜User｜>second\n\n<｜deepseek_image｜><｜Assistant｜><think>"));
    assert(rendered.image_records.size() == 2);
    assert(rendered.image_records[0] == Json::parse(R"({"url":"first.png"})"));
    assert(rendered.image_records[1] == Json::parse(R"({"type":"image","source":{"url":"second.png"}})"));
}

void test_dsv41_image_preprocessing() {
    using namespace dsv41;
    Dsv41VisionConfig cfg;
    auto grid = [&](int w, int h, int lh, int lw, int bh, int bw, int tokens) {
        const auto g = plan_dsv41_image_grid(w, h, cfg);
        assert(g.n_llm_h == lh && g.n_llm_w == lw && g.best_height == bh && g.best_width == bw);
        assert(g.n_vit_h == bh / 14 && g.n_vit_w == bw / 14 && g.num_tokens == tokens);
    };
    grid(224, 224, 13, 13, 546, 546, 184);
    grid(640, 480, 12, 16, 490, 644, 206);
    grid(1920, 1080, 23, 41, 966, 1708, 968);  // HF solve_resize_ratio at max_image_tokens=1024.

    cfg.min_pixels = 0;
    media::ImageRGB rgb{100, 55, std::vector<uint8_t>(100 * 55 * 3, 0)};
    for (size_t i = 0; i < rgb.rgb.size(); i += 3) {
        rgb.rgb[i] = 255;
        rgb.rgb[i + 2] = 64;
    }
    Dsv41ImageGridPlan g;
    std::vector<PreprocessedVisual> images;
    images.push_back(preprocess_dsv41_image(rgb, cfg, &g));
    const auto& v = images.front();
    assert(g.best_height == 56 && g.best_width == 112 && g.n_llm_h == 2 && g.n_llm_w == 3);
    assert(v.grid_t == 1 && v.grid_h == 4 && v.grid_w == 8 && v.num_tokens == 10);
    assert(v.flat_patches.size() == 4 * 8 * 3 * 14 * 14);
    // 102x56 centered in 112x56, five gray columns on each side. Check every CHW patch.
    const float gray = (127.0f / 255 - 0.5f) / 0.5f;
    const float color[] = {1.f, -1.f, (64.0f / 255 - 0.5f) / 0.5f};
    size_t i = 0;
    for (int gy = 0; gy < 4; ++gy) for (int gx = 0; gx < 8; ++gx) for (int c = 0; c < 3; ++c) {
        for (int py = 0; py < 14; ++py) for (int px = 0; px < 14; ++px) {
            const int x = gx * 14 + px;
            const float val = v.flat_patches[i++];
            assert(val >= -1.f && val <= 1.f);
            assert(std::abs(val - (x < 5 || x >= 107 ? gray : color[c])) < 1e-6f);
        }
    }
    std::vector<int8_t> types;
    const auto ids = expand_dsv41_image_tokens({13, cfg.image_token_id, 17}, images, cfg, types);
    const std::vector<int8_t> expected = {
        TOK_TEXT, TOK_IMAGE_START, TOK_IMAGE, TOK_IMAGE, TOK_IMAGE, TOK_IMAGE_NEWLINE,
        TOK_IMAGE, TOK_IMAGE, TOK_IMAGE, TOK_IMAGE_NEWLINE, TOK_IMAGE_END, TOK_TEXT};
    assert(types == expected && ids.size() == types.size() && ids.front() == 13 && ids.back() == 17);
    assert(std::all_of(ids.begin() + 1, ids.end() - 1, [&](int32_t id) { return id == cfg.image_token_id; }));
}

void test_deepseek_v41_components() {
    using namespace dsv41;
    namespace fs = std::filesystem;
    test_dsv41_tokenizer_and_engram();
    test_dsv41_parsers();
    test_dsv41_grammar();
    test_dsv41_chat_prompt();
    test_dsv41_image_preprocessing();

    const fs::path manifest = "build/models/deepseek_v41.manifest.json";
    const fs::path so = manifest.parent_path() / "liblaminar_model_deepseek_v41.so";
    assert(fs::is_regular_file(manifest) && fs::is_regular_file(so));
    ModelRegistry registry;
    const int indexed = registry.index_manifests_from_dir(manifest.parent_path().string());
    assert(indexed > 0 && !registry.has_package("deepseek_v41"));
    const auto arch = registry.resolve(Json::parse(R"({"architectures":["DeepseekV41ForCausalLM"]})"));
    const auto type = registry.resolve(Json::parse(R"({"model_type":"deepseek_v41"})"));
    assert(arch.matched_by == "architecture:DeepseekV41ForCausalLM" && type.matched_by == "model_type:deepseek_v41");
    for (const auto* res : {&arch, &type}) {
        assert(res->package_name == "deepseek_v41" && fs::equivalent(so, res->plugin_path));
    }
    const auto config = fs::path(dsv41_checkpoint) / "config.json";
    const Json hf = fs::is_regular_file(config) ? Json::parse_file(config.string()) :
        Json::parse(R"({"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41",
                         "text_config":{"vocab_size":129280,"num_hidden_layers":40,"max_position_embeddings":1048576}})");
    assert(arch.registration && arch.registration == type.registration);
    // Only construct the registered package. Neither model weights nor device allocations are needed.
    const auto pkg = arch.registration->create(LaminarConfig{}, hf);
    assert(dynamic_cast<DeepSeekV41ModelPackage*>(pkg.get()) != nullptr);
    const auto caps = pkg->capabilities();
    assert(!caps.graph_enabled);
    assert(caps.gpu_resident_burst && caps.max_spec_burst_steps == DSV41_AQL_MAX_BURST_STEPS);
    validate_model_package_contract(*pkg, 4);
    validate_model_package_contract(*pkg, 8);
    DeepSeekV41Runtime rt;
    rt.init("build/kernels", 4);
    assert(rt.initialized() && rt.tp_size() == 4);
    // Verify zero-graph 4-GPU HSA/AQL ELF loading & GPU-resident Engram hash parity against CPU reference!
    int ngpu = 0;
    if (hipGetDeviceCount(&ngpu) == hipSuccess && ngpu >= 4) {
        assert(rt.init_aql("build/kernels", nullptr));
        assert(rt.aql_initialized());
        const fs::path tok_path = fs::path(dsv41_checkpoint) / "tokenizer.json";
        if (fs::is_regular_file(tok_path)) {
            BpeTokenizer tok;
            tok.load_from_file(tok_path.string());
            Dsv41EngramConfig ecfg;
            Dsv41EngramHasher hasher;
            hasher.init(tok, ecfg);
            const int B = 2, W = 6, M = B * W;
            std::vector<int32_t> h_ids = {100, 200, 300, 400, 500, 600,  700, 800, 900, 1000, 1100, 1200};
            std::vector<int32_t> h_pos = {0,   1,   2,   3,   4,   5,    10,  11,  12,  13,   14,   15};
            std::vector<int32_t> h_hist = {2, 2, 2, 0,  42, 43, 44, 0};
            std::vector<int64_t> ref_h0(M * 24), ref_h1(M * 24);
            for (int b = 0; b < B; ++b) {
                int32_t hist[3] = {h_hist[b * 4 + 0], h_hist[b * 4 + 1], h_hist[b * 4 + 2]};
                for (int j = 0; j < W; ++j) {
                    int row = b * W + j;
                    int64_t tmp[48];
                    hasher.hash_single(h_ids[row], h_pos[row], hist, tmp);
                    std::copy_n(tmp, 24, ref_h0.data() + row * 24);
                    std::copy_n(tmp + 24, 24, ref_h1.data() + row * 24);
                    hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = h_ids[row];
                }
            }
            const auto& tm = hasher.token_map();
            const auto& ml = hasher.multipliers_flat();
            const auto& pr = hasher.primes_flat();
            const auto& of = hasher.offsets_flat();
            int pid = rt.aql_prog_create();
            assert(pid > 0);
            int32_t *d_ids[4]{}, *d_pos[4]{}, *d_hist[4]{}, *d_tm[4]{};
            int64_t *d_ml[4]{}, *d_pr[4]{}, *d_of[4]{}, *d_h0[4]{}, *d_h1[4]{};
            for (int r = 0; r < 4; ++r) {
                assert(hipSetDevice(r) == hipSuccess);
                assert(hipMalloc(&d_ids[r], M * sizeof(int32_t)) == hipSuccess);
                assert(hipMalloc(&d_pos[r], M * sizeof(int32_t)) == hipSuccess);
                assert(hipMalloc(&d_hist[r], B * 4 * sizeof(int32_t)) == hipSuccess);
                assert(hipMalloc(&d_tm[r], tm.size() * sizeof(int32_t)) == hipSuccess);
                assert(hipMalloc(&d_ml[r], ml.size() * sizeof(int64_t)) == hipSuccess);
                assert(hipMalloc(&d_pr[r], pr.size() * sizeof(int64_t)) == hipSuccess);
                assert(hipMalloc(&d_of[r], of.size() * sizeof(int64_t)) == hipSuccess);
                assert(hipMalloc(&d_h0[r], M * 24 * sizeof(int64_t)) == hipSuccess);
                assert(hipMalloc(&d_h1[r], M * 24 * sizeof(int64_t)) == hipSuccess);
                assert(hipMemcpy(d_ids[r], h_ids.data(), M * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
                assert(hipMemcpy(d_pos[r], h_pos.data(), M * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
                assert(hipMemcpy(d_hist[r], h_hist.data(), B * 4 * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
                assert(hipMemcpy(d_tm[r], tm.data(), tm.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
                assert(hipMemcpy(d_ml[r], ml.data(), ml.size() * sizeof(int64_t), hipMemcpyHostToDevice) == hipSuccess);
                assert(hipMemcpy(d_pr[r], pr.data(), pr.size() * sizeof(int64_t), hipMemcpyHostToDevice) == hipSuccess);
                assert(hipMemcpy(d_of[r], of.data(), of.size() * sizeof(int64_t), hipMemcpyHostToDevice) == hipSuccess);
                Dsv41GlueComputeEngramHashesArgs eh{
                    d_ids[r], d_pos[r], d_hist[r], d_tm[r], d_ml[r], d_pr[r], d_of[r],
                    d_h0[r], d_h1[r], nullptr, nullptr, B, W, static_cast<int>(tm.size()),
                    ecfg.pad_token_id, hasher.compressed_pad_id(), ecfg.image_token_id};
                assert(rt.aql_prog_add_op(pid, r, DK_GLUE_COMPUTE_ENGRAM_HASHES, &eh, sizeof(eh),
                                          1, 1, 1, 64, 1, DSV41_FENCE_SYSTEM, DSV41_FENCE_SYSTEM) == 0);
            }
            assert(rt.aql_prog_finalize(pid) == 0);
            assert(rt.aql_prog_run(pid, 1, nullptr) == 0);
            std::vector<int64_t> got_h0(M * 24), got_h1(M * 24);
            assert(hipSetDevice(0) == hipSuccess);
            assert(hipMemcpy(got_h0.data(), d_h0[0], M * 24 * sizeof(int64_t), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(got_h1.data(), d_h1[0], M * 24 * sizeof(int64_t), hipMemcpyDeviceToHost) == hipSuccess);
            assert(got_h0 == ref_h0 && got_h1 == ref_h1);
            rt.aql_prog_destroy(pid);
            for (int r = 0; r < 4; ++r) {
                (void)hipSetDevice(r);
                (void)hipFree(d_ids[r]); (void)hipFree(d_pos[r]); (void)hipFree(d_hist[r]);
                (void)hipFree(d_tm[r]); (void)hipFree(d_ml[r]); (void)hipFree(d_pr[r]);
                (void)hipFree(d_of[r]); (void)hipFree(d_h0[r]); (void)hipFree(d_h1[r]);
            }
            (void)hipSetDevice(0);
        }
        rt.shutdown_aql();
    }
    std::printf("  [PASS] test_deepseek_v41_components (frontend, DSML, grammar, Engram GPU-AQL parity, TP4/TP8, zero-graph HSA/AQL)\n");
}

void test_container_aware_auto_ram_and_async_next_step_h2d() {
    namespace fs = std::filesystem;
    // 1. Docker / Kubernetes cgroup v2 & v1 + /proc/meminfo RAM probe & 80% auto budget tests
    const fs::path tmp = fs::temp_directory_path() / ("laminar_cg_test_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / "cgv2", ec);
    fs::create_directories(tmp / "cgv1", ec);

    // Write synthetic /proc/meminfo: 3 TiB host, 2 TiB MemAvailable
    const fs::path meminfo = tmp / "meminfo";
    {
        std::ofstream f(meminfo);
        f << "MemTotal:       3221225472 kB\n";
        f << "MemFree:        1073741824 kB\n";
        f << "MemAvailable:   2147483648 kB\n";
    }
    constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;

    // 1a. cgroup v2 container with 200 GiB limit, 120 GiB current, 90 GiB file (20 GiB shmem -> 70 GiB reclaimable), 10 GiB slab_reclaimable
    // Non-reclaimable = 120 - (70 + 10) = 40 GiB -> cgroup available = 160 GiB < 2 TiB host -> effective = 160 GiB!
    {
        std::ofstream(tmp / "cgv2/memory.max") << (200ULL * kGiB) << "\n";
        std::ofstream(tmp / "cgv2/memory.high") << "max\n";
        std::ofstream(tmp / "cgv2/memory.current") << (120ULL * kGiB) << "\n";
        std::ofstream(tmp / "cgv2/memory.stat")
            << "file " << (90ULL * kGiB) << "\n"
            << "shmem " << (20ULL * kGiB) << "\n"
            << "slab_reclaimable " << (10ULL * kGiB) << "\n";
        HostMemoryInfo info = probe_host_memory(meminfo.string(), (tmp / "cgv2").string(), "");
        assert(info.cgroup_limited);
        assert(info.cgroup_source == "cgroupv2");
        assert(info.cgroup_limit_bytes == 200ULL * kGiB);
        assert(info.cgroup_available_bytes == 160ULL * kGiB);
        assert(info.effective_available_bytes == 160ULL * kGiB);

        // 80% auto budget across KV + State (single replica): total = 128 GiB
        AutoRamCacheBudget b1 = resolve_ram_cache_budget(-1, -1, 0.80, true, true, 6ULL * 1024 * 1024, 1, &info);
        assert(b1.kv_cache_bytes + b1.state_cache_bytes <= 128ULL * kGiB);
        assert(b1.kv_cache_bytes >= 110ULL * kGiB);
        assert(b1.state_cache_bytes >= 512ULL * 1024 * 1024);

        // DP=2 splits total budget cleanly in half (~64 GiB per replica)
        AutoRamCacheBudget b2 = resolve_ram_cache_budget(-1, -1, 0.80, true, true, 6ULL * 1024 * 1024, 2, &info);
        assert(b2.kv_cache_bytes + b2.state_cache_bytes <= 64ULL * kGiB);
        assert(b2.kv_cache_bytes >= 54ULL * kGiB);

        // Explicit 0 disables caches cleanly
        AutoRamCacheBudget b0 = resolve_ram_cache_budget(0, 0, 0.80, true, true, 6ULL * 1024 * 1024, 1, &info);
        assert(b0.kv_cache_bytes == 0 && b0.state_cache_bytes == 0);
    }

    // 1b. cgroup v1 container with 100 GiB limit, 50 GiB usage, 30 GiB reclaimable file -> 80 GiB available!
    {
        std::ofstream(tmp / "cgv1/memory.limit_in_bytes") << (100ULL * kGiB) << "\n";
        std::ofstream(tmp / "cgv1/memory.usage_in_bytes") << (50ULL * kGiB) << "\n";
        std::ofstream(tmp / "cgv1/memory.stat")
            << "total_inactive_file " << (20ULL * kGiB) << "\n"
            << "total_active_file " << (10ULL * kGiB) << "\n";
        HostMemoryInfo info = probe_host_memory(meminfo.string(), "", (tmp / "cgv1").string());
        assert(info.cgroup_limited);
        assert(info.cgroup_source == "cgroupv1");
        assert(info.effective_available_bytes == 80ULL * kGiB);
        AutoRamCacheBudget b = resolve_ram_cache_budget(-1, 0, 0.80, true, false, 0, 1, &info);
        assert(b.kv_cache_bytes == 64ULL * kGiB);
        assert(b.state_cache_bytes == 0);
    }
    fs::remove_all(tmp, ec);

    // 2. Zero-stall async next-step H2D deferral test:
    //    An active decoding request MUST NOT stall on a newly admitted request whose H2D load-back is still in flight;
    //    decode steps continue immediately while H2D finishes asynchronously, and the prefill starts on the next step!
    class DelayedH2DKVBackend final : public KVTransferBackend {
    public:
        explicit DelayedH2DKVBackend(int delay_polls) : delay_polls_(delay_polls) {}
        bool init_host_pool(int, size_t) override { return true; }
        void destroy_host_pool() override {}
        uint64_t submit_d2h_async(const int32_t*, const int32_t*, int) override { return ++ack_; }
        bool poll_d2h_done(uint64_t) override { return true; }
        void sync_d2h(uint64_t) override {}
        LayerTransferHandle submit_h2d_layerwise_async(const int32_t*, const int32_t*, int) override {
            h2d_submitted_.fetch_add(1);
            remaining_polls_.store(delay_polls_);
            return LayerTransferHandle{0, ++ack_};
        }
        void wait_layer_h2d_on_compute(const LayerTransferHandle&, int) override {}
        bool poll_h2d_done(const LayerTransferHandle&) override {
            int cur = remaining_polls_.load();
            if (cur > 0) {
                remaining_polls_.fetch_sub(1);
                return false;
            }
            return true;
        }
        void sync_h2d(const LayerTransferHandle&) override {
            sync_stalls_.fetch_add(1);
            remaining_polls_.store(0);
        }
        std::atomic<int> h2d_submitted_{0};
        std::atomic<int> sync_stalls_{0};
    private:
        int delay_polls_;
        std::atomic<int> remaining_polls_{0};
        std::atomic<uint64_t> ack_{0};
    };

    class AsyncH2DTestModel final : public ModelPackage {
    public:
        explicit AsyncH2DTestModel(std::shared_ptr<DelayedH2DKVBackend> be) : be_(std::move(be)) {}
        std::string model_type() const override { return "async_h2d_test"; }
        std::string hf_architecture() const override { return "AsyncH2DTest"; }
        int vocab_size() const override { return 1000; }
        const std::unordered_set<int32_t>& eos_token_ids() const override { static const std::unordered_set<int32_t> e{999}; return e; }
        int num_layers() const override { return 4; }
        int hidden_size() const override { return 64; }
        ModelTopologySpec topology_spec() const override { return {}; }
        std::string default_reasoning_parser() const override { return "none"; }
        std::string default_tool_call_parser() const override { return "none"; }
        int max_position_embeddings() const override { return 4096; }
        EngineCapabilities capabilities() const override { EngineCapabilities c; c.num_layers = 4; return c; }
        ModelCacheSpec cache_spec() const override {
            ModelCacheSpec s;
            s.page_size = 16;
            s.has_full_attention = true;
            s.kv_groups.push_back({"full", 2, 64, -1});
            return s;
        }
        std::shared_ptr<KVTransferBackend> kv_transfer_backend() const override { return be_; }
        void load() override {}
        std::vector<int32_t> encode_text(std::string_view) const override { return {1, 2, 3}; }
        std::string decode_tokens(const std::vector<int32_t>& ids, bool) const override { return std::string(ids.size(), 'a'); }
        PreparedInputs prepare_chat_inputs(const Json&, const Json&, bool, bool) const override { return {}; }
        StepOutput prefill_chunk(GenerationRequest& req, int, int, bool is_last, bool) override {
            if (req.request_id == "r_reload") prefill_reload_saw_dec_steps_.store(decode_steps_r1_.load());
            StepOutput o;
            o.step_ms = 1.0;
            if (is_last) o.next_token_ids = {10};
            return o;
        }
        std::unordered_map<std::string, StepOutput> decode_step(const std::vector<GenerationRequest*>& reqs) override {
            std::unordered_map<std::string, StepOutput> out;
            for (auto* r : reqs) {
                if (r->request_id == "r_dec") decode_steps_r1_.fetch_add(1);
                StepOutput o;
                o.step_ms = 1.0;
                o.next_token_ids = {11};
                out.emplace(r->request_id, std::move(o));
            }
            return out;
        }
        std::atomic<int> decode_steps_r1_{0};
        std::atomic<int> prefill_reload_saw_dec_steps_{-1};
    private:
        std::shared_ptr<DelayedH2DKVBackend> be_;
    };

    auto delayed_be = std::make_shared<DelayedH2DKVBackend>(/*delay_polls=*/3);
    AsyncH2DTestModel model(delayed_be);
    LaminarConfig cfg;
    cfg.kv_pool_tokens = 256;
    cfg.kv_page_size = 16;
    cfg.max_seq_len = 512;
    cfg.cpu_kv_cache_mb = 4;
    cfg.cpu_state_cache_mb = 0;
    cfg.hicache_write_policy = "write_through";
    cfg.enable_speculative = false;
    cfg.enable_piggyback = false;
    cfg.log_stats_interval_s = 0.0;
    LaminarScheduler sched(cfg, model);
    sched.start();

    auto wait_done = [](std::shared_ptr<std::atomic<bool>>& flag) {
        for (int i = 0; i < 400 && !flag->load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        assert(flag->load());
    };

    // Step 1: Seed 64-token prefix into GPU L1 + CPU L2 via write_through
    std::vector<int32_t> shared_p(64);
    for (int i = 0; i < 64; ++i) shared_p[i] = 500 + i;
    {
        auto done = std::make_shared<std::atomic<bool>>(false);
        auto r = std::make_shared<GenerationRequest>();
        r->request_id = "r_seed";
        r->prompt_token_ids = shared_p;
        r->sampling.max_tokens = 1;
        r->on_delta = [done](const EngineOutputDelta&, bool fin) { if (fin) done->store(true); };
        sched.submit(r);
        wait_done(done);
    }
    // Step 2: Evict GPU L1 completely (demoting shared_p to H-leaf on CPU L2!) with a 220-token filler
    {
        auto done = std::make_shared<std::atomic<bool>>(false);
        auto r = std::make_shared<GenerationRequest>();
        r->request_id = "r_evict";
        r->prompt_token_ids.resize(220);
        for (int i = 0; i < 220; ++i) r->prompt_token_ids[i] = 9000 + i;
        r->disable_prefix_cache = true;
        r->sampling.max_tokens = 1;
        r->on_delta = [done](const EngineOutputDelta&, bool fin) { if (fin) done->store(true); };
        sched.submit(r);
        wait_done(done);
    }
    // Step 3: Start an active decoding request (10 steps) AND submit r_reload (hits H-leaf -> async H2D taking 3 polls).
    // While r_reload's H2D is still pending, r_dec MUST execute >= 3 decode steps with ZERO sync_h2d() stalls!
    auto dec_done = std::make_shared<std::atomic<bool>>(false);
    auto rel_done = std::make_shared<std::atomic<bool>>(false);
    {
        auto r_dec = std::make_shared<GenerationRequest>();
        r_dec->request_id = "r_dec";
        r_dec->prompt_token_ids = {1, 2, 3, 4};
        r_dec->disable_prefix_cache = true;
        r_dec->sampling.max_tokens = 12;
        r_dec->on_delta = [dec_done](const EngineOutputDelta&, bool fin) { if (fin) dec_done->store(true); };
        sched.submit(r_dec);
        for (int i = 0; i < 100 && model.decode_steps_r1_.load() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        auto r_rel = std::make_shared<GenerationRequest>();
        r_rel->request_id = "r_reload";
        r_rel->prompt_token_ids = shared_p;
        r_rel->prompt_token_ids.push_back(777);
        r_rel->sampling.max_tokens = 1;
        r_rel->on_delta = [rel_done](const EngineOutputDelta&, bool fin) { if (fin) rel_done->store(true); };
        sched.submit(r_rel);
    }
    wait_done(dec_done);
    wait_done(rel_done);
    sched.stop();
    assert(delayed_be->h2d_submitted_.load() >= 1);
    assert(delayed_be->sync_stalls_.load() == 0);  // ZERO blocking sync_h2d() stalls!
    assert(model.prefill_reload_saw_dec_steps_.load() >= 3);  // Decode kept stepping while H2D streamed!

    // 3. Popularity-aware cold-tail pre-mirroring test (KV + SWA state):
    //    Once VRAM exceeds 75% occupancy, the LEAST popular (`hit_count` ascending, LRU tie-break)
    //    entries are proactively mirrored to RAM over async D2H while hot entries stay VRAM-only.
    //    When VRAM fills and evicts, eviction demotes the pre-mirrored cold entry in O(1) with ZERO
    //    synchronous D2H stalls, and the hot entry stays resident on GPU L1!
    {
        ModelCacheSpec pspec;
        pspec.page_size = 16;
        pspec.has_full_attention = true;
        pspec.has_recurrent_state = true;
        pspec.kv_groups.push_back(KVSlabGroupSpec{"full_attn", 2, 64, -1});
        pspec.state_groups.push_back(StateGroupSpec{"swa_ring", 4, 256, 16});

        auto p_kv = std::make_shared<MockKVTransferBackend>(128, 64);
        auto p_st = std::make_shared<MockStateTransferBackend>(16, 256);
        // 127 usable GPU slots; 75% threshold triggers when free < 31 (used >= 96).
        PagedKVCacheManager pmgr(128, true, pspec,
                                 /*cpu_kv_bytes=*/64 * 256, p_kv,
                                 HiCacheWritePolicy::WriteBack, 1,
                                 /*gpu_state_slots=*/8, /*cpu_state_bytes=*/256 * 16, p_st);

        auto make_prompt = [](int base, int len) {
            std::vector<int32_t> p(len);
            for (int i = 0; i < len; ++i) p[i] = base + i;
            return p;
        };
        auto p_hot = make_prompt(1000, 32);
        auto p_cold_old = make_prompt(2000, 32);
        auto p_cold_new = make_prompt(3000, 32);
        auto p_extra = make_prompt(4000, 16);

        // Insert cold_old first (oldest tick, hit_count=1)
        {
            auto a = pmgr.allocate_hybrid_for_request("cold_old", p_cold_old, 0);
            for (int i = 0; i < 32; ++i) p_kv->write_slot_pattern(a.kv_slots[i], 0x22);
            p_st->write_state_tag(a.state.active_state_slot, 0x22);
            pmgr.release_request("cold_old", &p_cold_old, true);
        }
        // Insert p_hot and hit it twice more so hit_count = 3
        // Use 33-token continuations so max_match=32 hits the exact 32-token Markov state checkpoint!
        auto p_hot_q = p_hot;
        p_hot_q.push_back(9999);
        auto p_cold_old_q = p_cold_old;
        p_cold_old_q.push_back(8888);
        {
            auto a = pmgr.allocate_hybrid_for_request("hot_1", p_hot, 0);
            for (int i = 0; i < 32; ++i) p_kv->write_slot_pattern(a.kv_slots[i], 0x11);
            p_st->write_state_tag(a.state.active_state_slot, 0x11);
            pmgr.release_request("hot_1", &p_hot, true);
            for (int h = 0; h < 2; ++h) {
                auto ah = pmgr.allocate_hybrid_for_request("hot_hit_" + std::to_string(h), p_hot_q, 0);
                assert(ah.gpu_cached_prefix_len == 32);
                pmgr.release_request("hot_hit_" + std::to_string(h), &p_hot, true);
            }
        }
        // Insert cold_new + extra to push VRAM occupancy to 112/127 (88% > 75%)
        {
            auto a = pmgr.allocate_hybrid_for_request("cold_new", p_cold_new, 0);
            for (int i = 0; i < 32; ++i) p_kv->write_slot_pattern(a.kv_slots[i], 0x33);
            pmgr.release_request("cold_new", &p_cold_new, true);
            auto ae = pmgr.allocate_hybrid_for_request("extra", p_extra, 0);
            pmgr.release_request("extra", &p_extra, true);
        }
        assert(p_kv->d2h_calls.load() == 0);

        // Scheduler tick polls check_hicache_events(): proactively mirrors coldest leaf (p_cold_old) to RAM!
        pmgr.check_hicache_events();
        assert(p_kv->d2h_calls.load() >= 1);
        // Second tick drains ack so p_cold_old is settled & ready for instant O(1) eviction!
        pmgr.check_hicache_events();
        const int d2h_before_evict = p_kv->d2h_calls.load();

        // Allocate 32 fresh tokens (forces eviction since only 15 free!):
        // MUST evict p_cold_old instantly with ZERO synchronous D2H calls during eviction!
        auto p_incoming = make_prompt(5000, 32);
        auto ai = pmgr.allocate_hybrid_for_request("incoming", p_incoming, 0, false);
        assert(p_kv->d2h_calls.load() == d2h_before_evict);  // Instant O(1) eviction — 0 blocking D2H!
        pmgr.release_request("incoming", nullptr, false);

        // Verify p_hot stayed on GPU L1 (0 H2D load-back), while p_cold_old demoted to RAM L2 and reloads byte-exact!
        auto ah_check = pmgr.allocate_hybrid_for_request("hot_check", p_hot_q, 0);
        assert(ah_check.gpu_cached_prefix_len == 32 && ah_check.cpu_restored_prefix_len == 0);
        pmgr.release_request("hot_check", nullptr, false);

        auto ac_check = pmgr.allocate_hybrid_for_request("cold_reload", p_cold_old_q, 0);
        pmgr.wait_allocation_ready(ac_check);
        assert(ac_check.gpu_cached_prefix_len == 0 && ac_check.cpu_restored_prefix_len == 32);
        for (int i = 0; i < 32; ++i) assert(p_kv->read_slot_byte(ac_check.kv_slots[i]) == 0x22);
        pmgr.release_request("cold_reload", nullptr, false);
    }

    std::printf("  [PASS] test_container_aware_auto_ram_and_async_next_step_h2d (cgroup v2/v1 80%% auto-RAM, DP split, zero-stall H2D deferral, LFU+LRU pre-mirror eviction)\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--async-sse") {
        test_async_sse_concurrency();
        return 0;
    }
    const bool cpu_only = (argc == 2 && std::string_view(argv[1]) == "--cpu-only");
    std::printf("=== Running Laminar C++20 Test Suite%s ===\n", cpu_only ? " (CPU-only)" : "");
    test_json();
    test_parsers();
    test_kv_and_sampler();
    test_hybrid_cpu_kv_and_tandem_state_and_swa();
    test_swa_ring_wraparound_and_prefix_cache();
    test_tokenizer_and_media();
    test_lam_binary_cache_format();
    test_http_server_e2e();
    test_async_sse_concurrency();
    test_sglang_prometheus_metrics();
    test_fused_fp8_ar_and_v17_abi();
    test_adaptive_spec_policy_and_chain_walk();
    test_gpu_verify_sampler_and_shadow_scheduler();
    test_mixed_mode2_and_piggyback_scheduler();
    test_dp4_ep4_config_and_kv_state_invariants();
    test_laminar3_execution_contract();
    test_model_package_plugin_contract();
    test_hf_hub_resolution_and_cache();
    test_cli_parser_and_topology_contract();
    test_second_architecture_public_contract_and_conformance();
    if (GrammarEngine::available()) {
        test_grammar_engine_and_schema_validation();
        test_sampler_logprobs_bias_min_tokens_and_spec_grammar();
        test_structured_outputs_logprobs_n_and_anti_poisoning();
    } else {
        std::printf("  [SKIP] grammar tests (XGrammar headers not built into this binary)\n");
    }
    if (!cpu_only) {
        test_gpu_logit_transforms_parity();
    }
    test_production_kv_scheduler_and_http_features();
    test_container_aware_auto_ram_and_async_next_step_h2d();
    if (!cpu_only) {
        test_deepseek_v41_components();
    }
    std::printf("=== ALL LAMINAR C++20 TESTS PASSED! ===\n");
    return 0;
}
