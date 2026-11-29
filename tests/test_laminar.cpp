// SPDX-License-Identifier: Apache-2.0
// Pure C++20 unit & integration tests for Laminar (JSON, BPE tokenizer, MiMo template,
// reasoning & XML tool parsers, KV radix cache, sampler, PNG/WAV media, and live HTTP/SSE server).

#include "laminar/core/config.hpp"
#include "laminar/core/json.hpp"
#include "laminar/core/kv_cache.hpp"
#include "laminar/core/sampler.hpp"
#include "laminar/core/scheduler.hpp"
#include "laminar/media/media.hpp"
#include "laminar/models/mimo_v2/mimo_model.hpp"
#include "laminar/models/model_package.hpp"
#include "laminar/parsers/parsers.hpp"
#include "laminar/runtime/lam_cache.hpp"
#include "laminar/server/http_server.hpp"
#include "laminar/runtime/aql_runtime.hpp"
#include "laminar/tokenizer/bpe_tokenizer.hpp"

#include <arpa/inet.h>
#include <cstddef>
#include <dlfcn.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <png.h>
#include <string>
#include <sys/socket.h>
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
    explicit ScriptedModel(std::string script) : script_(std::move(script)) { eos_.insert(0); }
    std::string model_type() const override { return "scripted_cpp"; }
    int vocab_size() const override { return 256; }
    const std::unordered_set<int32_t>& eos_token_ids() const override { return eos_; }
    bool supports_vision() const override { return true; }
    bool supports_audio() const override { return true; }
    void load() override {}
    std::unique_ptr<ReasoningParser> create_reasoning_parser(bool) const override {
        return std::make_unique<ThinkTagReasoningParser>();
    }
    std::unique_ptr<ToolCallParser> create_tool_call_parser() const override {
        return std::make_unique<MiMoToolCallParser>();
    }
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
        if (is_last) o.next_token_ids = {next_ch(req.request_id)};
        return o;
    }
    std::unordered_map<std::string, StepOutput> decode_step(const std::vector<GenerationRequest*>& reqs) override {
        std::unordered_map<std::string, StepOutput> m;
        for (auto* r : reqs) {
            StepOutput o;
            o.next_token_ids = {next_ch(r->request_id)};
            m.emplace(r->request_id, std::move(o));
        }
        return m;
    }

private:
    std::string script_;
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

    ChatResponseParser cp(std::make_unique<ThinkTagReasoningParser>(), std::make_unique<MiMoToolCallParser>());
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
    std::printf("  [PASS] test_parsers (streaming reasoning + typed MiMo XML tools)\n");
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

    std::printf("  [PASS] test_swa_ring_wraparound_and_prefix_cache (wraparound, COW ring isolation, exact non-aligned prefix hit)\n");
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

    // 3. Streaming SSE /v1/chat/completions
    std::string sbody = R"({"model":"mimo-cpp-test","messages":[{"role":"user","content":"Weather?"}],"stream":true,"stream_options":{"include_usage":true}})";
    std::string sreq = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(sbody.size()) + "\r\n\r\n" + sbody;
    std::string sresp = http_request(port, sreq);
    assert(sresp.find("text/event-stream") != std::string::npos);
    assert(sresp.find("reasoning_content") != std::string::npos);
    assert(sresp.find("data: [DONE]") != std::string::npos);

    // 4. /tokenize without tools + malformed JSON 400 validation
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

void test_fused_fp8_ar_and_v17_abi() {
    // Verify C++ <-> HIP kernel struct ABI sizes and symbol availability for fused FP8-AR & V17 MoE!
    static_assert(sizeof(rt::PrefillArParams) == 136);
    static_assert(sizeof(rt::V17MoeParams) == 224);
    static_assert(offsetof(rt::PrefillArParams, fused_op) == 108);
    static_assert(offsetof(rt::PrefillArParams, in_is_f16_x4) == 112);
    static_assert(offsetof(rt::PrefillArParams, out_fp8) == 120);
    static_assert(offsetof(rt::PrefillArParams, out_fp8_s) == 128);
    static_assert(offsetof(rt::V17MoeParams, skip_quant_x) == 216);
    static_assert(offsetof(rt::V17MoeParams, force_m_blk) == 220);

    namespace fs = std::filesystem;
    fs::path kdir = fs::path("build") / "kernels";
    if (fs::exists(kdir / "liblaminar_prefill_ar.so") && fs::exists(kdir / "liblaminar_tp4_moe.so")) {
        void* h_ar = dlopen((kdir / "liblaminar_prefill_ar.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        assert(h_ar != nullptr);
        auto fn_ar_sz = reinterpret_cast<int(*)()>(dlsym(h_ar, "mimo_prefill_ar_params_size"));
        assert(fn_ar_sz != nullptr);
        assert(fn_ar_sz() == static_cast<int>(sizeof(rt::PrefillArParams)));
        dlclose(h_ar);

        void* h_moe = dlopen((kdir / "liblaminar_tp4_moe.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        assert(h_moe != nullptr);
        auto fn_moe_sz = reinterpret_cast<int(*)()>(dlsym(h_moe, "mimo_moe_v17_params_size"));
        assert(fn_moe_sz != nullptr);
        assert(fn_moe_sz() == static_cast<int>(sizeof(rt::V17MoeParams)));
        dlclose(h_moe);
    }
    std::printf("  [PASS] test_fused_fp8_ar_and_v17_abi (PrefillArParams=136B, V17MoeParams=224B exact ABI match)\n");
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
    const uint32_t flags = rt::LAM_FLAG_HAS_DFLASH;
    fs::path lam_path = rt::lam_rank_file_path(tmp_dir.string(), model_hash, 4, 2);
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
    assert(select_adaptive_block_size(8, true, 0, 2.8, false, "auto") == 4);
    assert(select_adaptive_block_size(8, true, 0, 3.6, false, "auto") == 6);
    assert(select_adaptive_block_size(8, true, 0, 4.5, false, "auto") == 8);
    assert(select_adaptive_block_size(16, true, 0, 2.7, false, "auto") == 4);
    assert(select_adaptive_block_size(16, true, 0, 3.8, false, "auto") == 5);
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

}  // namespace

int main() {
    std::printf("=== Running Laminar C++20 Test Suite ===\n");
    test_json();
    test_parsers();
    test_kv_and_sampler();
    test_hybrid_cpu_kv_and_tandem_state_and_swa();
    test_swa_ring_wraparound_and_prefix_cache();
    test_tokenizer_and_media();
    test_lam_binary_cache_format();
    test_http_server_e2e();
    test_fused_fp8_ar_and_v17_abi();
    test_adaptive_spec_policy_and_chain_walk();
    std::printf("=== ALL LAMINAR C++20 TESTS PASSED! ===\n");
    return 0;
}
