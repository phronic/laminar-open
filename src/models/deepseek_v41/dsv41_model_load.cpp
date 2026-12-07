// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/deepseek_v41/dsv41_model.hpp"
#include "laminar/models/deepseek_v41/dsv41_gpu_ops.hpp"
#include "dsv41_kv_transfer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <memory>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>

namespace laminar::dsv41 {
namespace {
namespace fs = std::filesystem;

void check(hipError_t e, const char* operation) {
    if (e != hipSuccess) throw std::runtime_error(std::string("DeepSeek-V4.1: ") + operation + ": " + hipGetErrorString(e));
}

bool enabled_env(const char* name) {
    const char* s = std::getenv(name);
    return !s || std::string_view(s) != "0";
}

template<class F> void parallel_ranks(int tp, F&& f) {
    std::vector<std::future<void>> jobs;
    jobs.reserve(tp);
    for (int r = 0; r < tp; ++r) jobs.push_back(std::async(std::launch::async, [&, r] {
        check(hipSetDevice(r), "select device");
        f(r);
    }));
    for (auto& j : jobs) j.get();
}

// The pointer ledger also owns partial layers if loading fails. Non-owning slices are never inserted.
template<class T> void alloc(T*& out, size_t count, std::vector<void*>& owned) {
    owned.push_back(nullptr);
    check(hipMalloc(&owned.back(), count * sizeof(T)), "allocate device memory");
    out = static_cast<T*>(owned.back());
}

// Drain DMA before any backing mmap or temporary host buffer is released, including on exceptions.
struct Drain {
    hipStream_t st;
    ~Drain() { (void)hipStreamSynchronize(st); }
};

template<class T> std::vector<T> ints(const Json& j, std::vector<T> fallback) {
    if (j.is_null()) return fallback;
    if (!j.is_array()) throw std::invalid_argument("Expected an integer array in DeepSeek config");
    std::vector<T> result;
    result.reserve(j.size());
    for (const auto& x : j.as_array()) {
        if (!x.is_int()) throw std::invalid_argument("Expected an integer in DeepSeek config array");
        result.push_back(static_cast<T>(x.as_int()));
    }
    return result;
}

const Json& first(const Json& a, const Json& b) { return a.is_null() ? b : a; }

using ShardMap = std::unordered_map<std::string, const SafetensorsFile*>;
const uint8_t* tensor(const ShardMap& files, const std::string& key, std::string_view dtype,
                      std::initializer_list<int64_t> shape) {
    const auto it = files.find(key);
    if (it == files.end()) throw std::runtime_error("Missing checkpoint tensor: " + key);
    const auto& m = it->second->meta(key);
    size_t bytes = dtype == "F32" ? 4 : (dtype == "BF16" ? 2 : 1);
    for (auto d : shape) bytes *= static_cast<size_t>(d);
    if (m.dtype != dtype || m.nbytes != bytes || !std::equal(shape.begin(), shape.end(), m.shape.begin(), m.shape.end()))
        throw std::runtime_error("Unexpected checkpoint tensor dtype/shape: " + key);
    return it->second->data(key);
}

std::string image_source(const Json& record) {
    if (record.is_string()) return record.as_string();
    for (auto key : {"url", "image_url", "image", "path", "source"}) {
        if (!record[key].is_null()) return image_source(record[key]);
    }
    return "";
}
} // namespace

DeepSeekV41ModelPackage::DeepSeekV41ModelPackage(const LaminarConfig& cfg, const Json& hf)
    : cfg_(cfg), hf_cfg_(hf) {
    tp_size_ = cfg.tp_size > 0 ? cfg.tp_size : 4;
    dspark_enabled_ = cfg.enable_speculative && cfg.spec_block_size != 1;
    swa_ring_pool_ = cfg.swa_ring_pool;
    const int min_st = std::max(cfg.swa_ring_stride, WINDOW_SIZE + KV_PAGE_SIZE);
    int st = 256;
    while (st < min_st && st < 4096) st <<= 1;
    swa_ring_stride_ = st;
    swa_ring_num_rings_ = std::max(cfg.state_pool_slots, cfg.max_num_seqs * 2);
    parse_hf_config(hf);
    const auto path = fs::path(cfg.model_path) / "tokenizer.json";
    if (!cfg.model_path.empty() && fs::is_regular_file(path)) tokenizer_.load_from_file(path.string());
}
DeepSeekV41ModelPackage::~DeepSeekV41ModelPackage() { free_all_gpu_and_host(); }

void DeepSeekV41ModelPackage::parse_hf_config(const Json& hf) {
    auto text = [&](std::string_view k) -> const Json& { return first(hf["text_config"][k], hf[k]); };
    auto vision = [&](std::string_view k, const char* flat) -> const Json& { return first(hf["vision_config"][k], hf[flat]); };
    vocab_size_ = text("vocab_size").as_int(vocab_size_);
    num_layers_ = first(text("num_hidden_layers"), text("n_layers")).as_int(NUM_LAYERS);
    max_pos_embed_ = first(text("max_position_embeddings"), text("max_seq_len")).as_int(max_pos_embed_);
    norm_eps_ = first(text("rms_norm_eps"), text("norm_eps")).as_double(norm_eps_);
    hc_eps_ = text("hc_eps").as_double(hc_eps_);
    hc_sinkhorn_iters_ = text("hc_sinkhorn_iters").as_int(hc_sinkhorn_iters_);
    route_scale_ = first(text("routed_scaling_factor"), text("route_scale")).as_double(route_scale_);
    swiglu_limit_ = text("swiglu_limit").as_double(swiglu_limit_);
    rope_theta_ = text("rope_theta").as_double(rope_theta_);
    compress_rope_theta_ = text("compress_rope_theta").as_double(compress_rope_theta_);
    const auto& yarn = text("rope_scaling");
    rope_factor_ = first(yarn["factor"], text("rope_factor")).as_double(rope_factor_);
    rope_beta_fast_ = first(yarn["beta_fast"], text("beta_fast")).as_double(rope_beta_fast_);
    rope_beta_slow_ = first(yarn["beta_slow"], text("beta_slow")).as_double(rope_beta_slow_);
    orig_max_pos_ = first(yarn["original_max_position_embeddings"], text("original_seq_len")).as_int(orig_max_pos_);
    dspark_noise_token_id_ = text("dspark_noise_token_id").as_int(dspark_noise_token_id_);
    pad_token_id_ = hf["pad_token_id"].as_int(pad_token_id_);

    std::vector<int> ratios(NUM_LAYERS + NUM_MTP);
    std::fill(ratios.begin() + 2, ratios.begin() + 20, 2);
    std::fill(ratios.begin() + 20, ratios.begin() + NUM_LAYERS, 1);
    compress_ratios_ = ints(text("compress_ratios"), std::move(ratios));
    auto kv = ints<int>(first(text("kv_source_layer_ids"), text("kv_source_layers")), {2,8,14,20});
    auto idx = ints<int>(first(text("index_source_layer_ids"), text("index_source_layers")), {2,8,14,20,24,28,32,36});
    auto targets = ints<int>(text("dspark_target_layer_ids"), {37,38,39});
    if (kv.size() != std::size(kv_src_layers_) || targets.size() != std::size(dspark_target_layers_) ||
        compress_ratios_.size() < NUM_LAYERS || !std::is_sorted(kv.begin(), kv.end()))
        throw std::invalid_argument("Incompatible DeepSeek-V4.1 sparse attention/DSpark layer geometry");
    kv_source_set_.insert(kv.begin(), kv.end());
    index_source_set_.insert(idx.begin(), idx.end());
    dspark_target_set_.insert(targets.begin(), targets.end());
    std::copy(kv.begin(), kv.end(), kv_src_layers_);
    std::copy(targets.begin(), targets.end(), dspark_target_layers_);
    for (int l = 0, ki = -1; l < NUM_LAYERS; ++l) {
        if (kv_source_set_.contains(l)) ++ki;
        kv_src_layer_for_layer_[l] = compress_ratios_[l] ? ki : -1;
    }
    candidate_source_layer_ = first(text("candidate_source_layer_id"), text("candidate_source_layer")).as_int(20);

    auto& v = vision_cfg_;
    v.num_layers = vision("num_hidden_layers", "vision_n_layers").as_int(hf["vision_num_layers"].as_int(v.num_layers));
    v.hidden_size = vision("hidden_size", "vision_dim").as_int(hf["vision_hidden_size"].as_int(v.hidden_size));
    v.num_heads = vision("num_attention_heads", "vision_n_heads").as_int(hf["vision_num_heads"].as_int(v.num_heads));
    v.intermediate_size = vision("intermediate_size", "vision_inter_dim").as_int(hf["vision_intermediate_size"].as_int(v.intermediate_size));
    v.patch_size = vision("patch_size", "vision_patch_size").as_int(v.patch_size);
    v.rope_theta = vision("rope_theta", "vision_rope_theta").as_double(v.rope_theta);
    v.downsample_ratio = vision("downsample_ratio", "vision_downsample_ratio").as_int(v.downsample_ratio);
    v.max_image_tokens = vision("max_image_tokens", "vision_max_image_tokens").as_int(hf["vision_max_n_token"].as_int(v.max_image_tokens));
    v.min_pixels = vision("min_pixels", "vision_min_pixels").as_int(v.min_pixels);
    v.max_wh_ratio = vision("max_wh_ratio", "vision_max_wh_ratio").as_int(v.max_wh_ratio);
    v.image_token_id = hf["image_token_id"].as_int(v.image_token_id);
    auto& e = engram_cfg_;
    e.layer_ids = ints(text("engram_layer_ids"), std::move(e.layer_ids));
    e.num_embeddings = ints(text("engram_num_embeddings"), std::move(e.num_embeddings));
    e.max_ngram_size = text("engram_max_ngram_size").as_int(e.max_ngram_size);
    e.vocab_size = text("engram_vocab_size").as_int(e.vocab_size);
    e.n_heads = text("engram_n_heads").as_int(e.n_heads);
    e.head_dim = text("engram_head_dim").as_int(e.head_dim);
    e.pad_token_id = first(text("engram_pad_token_id"), text("engram_pad_id")).as_int(pad_token_id_);
    e.compressed_vocab_size = text("engram_compressed_vocab_size").as_int(e.compressed_vocab_size);
    e.image_token_id = v.image_token_id;

    auto eos = [&](const Json& j) {
        if (j.is_array()) for (const auto& id : j.as_array()) eos_ids_.insert(id.as_int());
        if (j.is_int()) eos_ids_.insert(j.as_int());
    };
    eos(first(hf["eos_token_id"], text("eos_token_id")));
    const auto gen = fs::path(cfg_.model_path) / "generation_config.json";
    if (!cfg_.model_path.empty() && fs::is_regular_file(gen)) eos(Json::parse_file(gen.string())["eos_token_id"]);
    if (eos_ids_.empty()) eos_ids_.insert(1);
}

PreparedInputs DeepSeekV41ModelPackage::prepare_chat_inputs(const Json& messages, const Json& tools,
                                                           bool thinking, bool generation) const {
    Dsv41ChatTemplateOptions opts;
    opts.enable_thinking = thinking;
    opts.add_generation_prompt = generation;
    auto rendered = render_dsv41_chat_prompt(messages, tools, opts);
    PreparedInputs out;
    out.prompt_text = std::move(rendered.prompt_text);
    out.prompt_token_ids = tokenizer_.encode(out.prompt_text);
    if (!rendered.image_records.empty()) {
        if (!cfg_.enable_multimodal || !cfg_.enable_vision) throw std::invalid_argument("DeepSeek vision is disabled");
        for (const auto& rec : rendered.image_records) {
            auto image = media::decode_image_bytes(media::fetch_bytes(image_source(rec)));
            out.multimodal.images.push_back(preprocess_dsv41_image(image, vision_cfg_));
        }
        std::vector<int8_t> types;
        out.prompt_token_ids = expand_dsv41_image_tokens(out.prompt_token_ids, out.multimodal.images, vision_cfg_, types);
        // Build content-hashed multimodal cache keys (negative sentinels < 0, disjoint from vocab IDs) so
        // multi-turn conversations containing images keep full radix KV + SWA ring prefix caching with zero collisions.
        out.cache_token_ids = out.prompt_token_ids;
        auto mix64 = [](uint64_t x) -> uint64_t {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        std::vector<uint64_t> img_hashes;
        img_hashes.reserve(out.multimodal.images.size());
        for (const auto& vis : out.multimodal.images) {
            uint64_t h = 0x4453563431494d47ULL;
            h = mix64(h ^ (static_cast<uint64_t>(vis.grid_t) << 32) ^ static_cast<uint64_t>(vis.grid_h));
            h = mix64(h ^ (static_cast<uint64_t>(vis.grid_w) << 32) ^ static_cast<uint64_t>(vis.num_tokens));
            const uint32_t* fwords = reinterpret_cast<const uint32_t*>(vis.flat_patches.data());
            const size_t nwords = vis.flat_patches.size();
            size_t wi = 0;
            for (; wi + 1 < nwords; wi += 2) {
                uint64_t w = static_cast<uint64_t>(fwords[wi]) | (static_cast<uint64_t>(fwords[wi + 1]) << 32);
                h = mix64(h ^ w);
            }
            if (wi < nwords) h = mix64(h ^ static_cast<uint64_t>(fwords[wi]));
            img_hashes.push_back(h);
        }
        size_t img_i = 0;
        uint64_t span_off = 0;
        for (size_t pos = 0; pos < types.size() && pos < out.cache_token_ids.size(); ++pos) {
            if (types[pos] == TOK_TEXT) continue;
            if (types[pos] == TOK_IMAGE_START) span_off = 0;
            const uint64_t ih = (img_i < img_hashes.size()) ? img_hashes[img_i] : 0ULL;
            const uint64_t k = mix64(ih ^ (span_off * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(static_cast<uint8_t>(types[pos])));
            int32_t sentinel = -static_cast<int32_t>((k & 0x7fffffffULL) | 1ULL);
            if (sentinel == std::numeric_limits<int32_t>::min()) sentinel = -1;
            out.cache_token_ids[pos] = sentinel;
            ++span_off;
            if (types[pos] == TOK_IMAGE_END) ++img_i;
        }
    }
    return out;
}

void DeepSeekV41ModelPackage::load() {
    if (loaded_) return;
    const bool lprof = (std::getenv("LAMINAR_LOAD_PROF") != nullptr);
    const auto t_ld0 = std::chrono::steady_clock::now();
    auto lmark = [&](const char* tag) {
        if (lprof) std::fprintf(stderr, "[LOAD_PROF] %s: %.2fs\n", tag, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ld0).count());
    };
    if (tp_size_ != 4 && tp_size_ != 8) throw std::invalid_argument("DeepSeek-V4.1 requires TP4 or TP8");
    if (num_layers_ != NUM_LAYERS || vocab_size_ <= 0 || vocab_size_ % (32 * tp_size_) ||
        engram_cfg_.layer_ids.size() > std::size(engram_tables_) ||
        engram_cfg_.layer_ids.size() != engram_cfg_.num_embeddings.size() ||
        engram_cfg_.head_dim != ENGRAM_HEAD_DIM || engram_cfg_.n_heads * (engram_cfg_.max_ngram_size - 1) != ENGRAM_HASH_COLS ||
        cfg_.max_seq_len <= 0 || cfg_.kv_pool_tokens < 0 || max_pos_embed_ <= 0)
        throw std::invalid_argument("Incompatible DeepSeek-V4.1 model or cache geometry");
    if (!tokenizer_.vocab_size()) tokenizer_.load_from_file((fs::path(cfg_.model_path) / "tokenizer.json").string());
    engram_hasher_.init(tokenizer_, engram_cfg_);
    gpu_rt_.init_devices(tp_size_);
    // Probe physical XCC/AID topology & xcc_peer_map for AID-routed xGMI collectives + spatial dual-queue!
    if ((tp_size_ == 4 || tp_size_ == 8) && enabled_env("LAMINAR_DSV41_AUTOPROFILE")) {
        (void)gpu_rt_.run_hardware_autoprofile(cfg_.kernel_dir);
    }
    // Autotune hipBLASLt ONLY on fixed high-batch decode/draft shapes {320, 384, 512, 640, 768} (warmed once at load!);
    // all arbitrary prompt lengths use heuristic[0] (<0.5ms, zero cold-M stalls!).
    gpu_rt_.set_lt_tune_predicate([](bool, int M, int, int) {
        return M == 320 || M == 384 || M == 512 || M == 640 || M == 768;
    });
    check(hipHostMalloc(&pinned_guard_, 32 * sizeof(uint32_t), hipHostMallocMapped), "allocate guard");
    std::memset(pinned_guard_, 0, 32 * sizeof(uint32_t));
    check(hipHostMalloc(&pinned_step_, sizeof(PinnedStepStaging), hipHostMallocMapped), "allocate mapped pinned step staging");
    std::memset(pinned_step_, 0, sizeof(PinnedStepStaging));
    dsv_rt_.init(cfg_.kernel_dir, tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        check(hipSetDevice(r), "select guard device");
        dsv_rt_.set_guard_record(pinned_guard_);
    }
    lmark("before_weights");
    load_weights_from_safetensors();
    lmark("after_weights");
    precompute_rope_tables();
    init_gpu_workspaces_and_kv();
    lmark("after_workspaces");
    if ((tp_size_ == 4 || tp_size_ == 8) && enabled_env("LAMINAR_DSV41_AQL")) {
        aql_enabled_ = dsv_rt_.init_aql(cfg_.kernel_dir, pinned_guard_);
        if (!aql_enabled_) {
            throw std::runtime_error("DeepSeek-V4.1: failed to initialize zero-graph HSA/AQL engine");
        }
        // Pre-compile core short-context fused_spec AQL programs (~15ms total)
        // covering B=1 Tree W=8/12, B=2..3 W=6, B=4..8 Ragged Tree, and B=9..16 W=4/3!
        if (dspark_enabled_ && engram_tables_[0].use_gpu_zerocopy && engram_tables_[1].use_gpu_zerocopy) {
            (void)get_or_build_aql_fused_spec_prog(1, 12, INDEX_TOPK, INDEX_TOPK, true, true);
            (void)get_or_build_aql_fused_spec_prog(1, 8, INDEX_TOPK, INDEX_TOPK, true, true);
            for (int b = 1; b <= DSV41_AQL_MAX_BATCH; ++b) {
                const int w_def = (b <= 3) ? DSPARK_VERIFY_W : (b <= 6 ? 4 : 3);
                (void)get_or_build_aql_fused_spec_prog(b, w_def, INDEX_TOPK, INDEX_TOPK, true, false);
            }
        }
    }
    // Warm up hipBLASLt FP8 & BF16 GEMM plans on core high-batch shapes (~60ms total across ranks in parallel)
    // so the very first B=64/B=128 prefill or decode wave never incurs a ~850ms cold hipBLASLt kernel init stall!
    if ((tp_size_ == 4 || tp_size_ == 8) && gpus_[0].pf_x_fp8 != nullptr && gpus_[0].layers[0].wqkv_a_fp8 != nullptr) {
        const int heads = NUM_HEADS_TOTAL / tp_size_;
        const int inter = MOE_INTER_TOTAL / tp_size_;
        parallel_ranks(tp_size_, [&](int r) {
            auto& g = gpus_[r];
            auto st = gpu_rt_.stream(r);
            const auto& l = g.layers[0];
            for (int wm : {256, 320, 384, 512, 640, 768}) {
                (void)gpu_rt_.gemm_fp8_scaled_nt(r, wm, Q_LORA + HEAD_DIM, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l.wqkv_a_fp8, l.wqkv_a_fp8_s, g.sub_out, st);
                (void)gpu_rt_.gemm_fp8_scaled_nt(r, wm, heads * HEAD_DIM, Q_LORA, g.pf_x_fp8, g.pf_x_fp8_s, l.wq_b_fp8, l.wq_b_fp8_s, g.q_buf, st);
                (void)gpu_rt_.gemm_fp8_scaled_nt(r, wm, 1024, 4096, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_a_fp8, l.wo_a_fp8_s, g.z_buf, st);
                (void)gpu_rt_.gemm_fp8_scaled_nt(r, wm, H_DIM, (O_GROUPS_TOTAL / tp_size_) * 1024, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_b_fp8, l.wo_b_fp8_s, g.sub_out, st);
                (void)gpu_rt_.gemm_fp8_scaled_nt(r, wm, 2 * inter, H_DIM, g.pf_x_fp8, g.pf_x_fp8_s, l.sh_w13_fp8, l.sh_s13_fp8, g.prefill_moe_inter, st);
                (void)gpu_rt_.gemm_fp8_scaled_nt(r, wm, H_DIM, inter, g.pf_x_fp8, g.pf_x_fp8_s, l.sh_w2_fp8, l.sh_s2_fp8, g.sub_out, st);
                (void)gpu_rt_.gemm_bf16_to_f32_nt(r, wm, 24, HC_MULT * H_DIM, g.res_hc_a, l.hc_attn_fn_bf16, g.prefill_hc_mixes, st);
                (void)gpu_rt_.gemm_bf16_to_f32_nt(r, wm, NUM_EXPERTS, H_DIM, g.norm_buf, l.gate_w, g.prefill_router_logits, st);
                (void)gpu_rt_.gemm_bf16_nt(r, wm, g.shard_rows, H_DIM, g.norm_buf, g.lm_head_w, g.draft_logits_bf16, st);
                if (g.layers[2].comp_wkv_raw)
                    (void)gpu_rt_.gemm_bf16_nt(r, wm, 2 * HEAD_DIM, H_DIM, g.norm_buf, g.layers[2].comp_wkv_raw, g.prefill_comp_kv, st);
                if (g.layers[2].idx_wk_raw)
                    (void)gpu_rt_.gemm_bf16_nt(r, wm, INDEX_DIM, HEAD_DIM, g.prefill_comp_kv, g.layers[2].idx_wk_raw, g.prefill_idx_k, st);
            }
            check(hipStreamSynchronize(st), "warmup hipBLASLt high-batch plans");
        });
    }
    loaded_ = true;
}

namespace {
// Coordinates always refer to the logical checkpoint matrix; destination is tightly packed.
struct Slice {
    std::string name;
    int rows, cols, row, col, n, k;
};

struct Upload {
    const ShardMap& files;
    std::vector<void*>& owned;
    hipStream_t st;
    uint8_t* fp8_raw;
    uint8_t* fp8_sc;
    mutable std::vector<uint8_t> column_staging{};

    template<class T> void allocate(T*& p, size_t n) const { alloc(p, n, owned); }
    void copy(void* d, const void* h, size_t bytes) const {
        check(hipMemcpyAsync(d, h, bytes, hipMemcpyHostToDevice, st), "upload checkpoint data");
    }
    template<class T> void whole(T*& d, const std::string& key, std::initializer_list<int64_t> shape) const {
        const auto* h = tensor(files, key, std::is_same_v<T,float> ? "F32" : "BF16", shape);
        size_t n = 1;
        for (auto v : shape) n *= v;
        allocate(d, n);
        copy(d, h, n * sizeof(T));
    }
    void matrix(void* dest, const Slice& s, std::string_view dtype) const {
        size_t unit = dtype == "BF16" ? 2 : 1;
        auto* base = tensor(files, s.name, dtype, {s.rows, s.cols});
        auto* src = base + (static_cast<size_t>(s.row) * s.cols + s.col) * unit;
        if (s.cols == s.k) copy(dest, src, static_cast<size_t>(s.n) * s.k * unit);
        else {
            // Expert scale slices are only 18 bytes wide at TP4 (9 at TP8). Gather their
            // unaligned mmap rows on CPU, instead of issuing thousands of tiny DMA copies.
            const size_t width = s.k * unit, pitch = s.cols * unit;
            const size_t bytes = static_cast<size_t>(s.n) * width;
            if (column_staging.size() < bytes) column_staging.resize(bytes);
            for (int n = 0; n < s.n; ++n)
                std::memcpy(column_staging.data() + n * width, src + n * pitch, width);
            check(hipMemcpyWithStream(dest, column_staging.data(), bytes, hipMemcpyHostToDevice, st),
                  "upload column-sharded weight");
        }
    }
    void pack(uint8_t* w, uint8_t* s, uint8_t*& packed, float*& scales,
              int n, int k, bool wo_a = false) const {
        int kp = (k + 127) / 128 * 128;
        allocate(packed, static_cast<size_t>(n) * kp);
        allocate(scales, static_cast<size_t>(n / 32) * (kp / 32));
        if (wo_a && n == 2048) ops::pack_ocp_wo_a_to_fnuz_b32(w, s, packed, scales, st);
        else ops::pack_ocp_fp8_to_fnuz_b32(w, s, packed, scales, n, k, kp, st);
        check(hipGetLastError(), "pack block-32 FP8");
    }
    void fp8(std::initializer_list<Slice> parts, uint8_t*& packed, float*& scales,
             bool wo_a = false, uint8_t** row_fp8 = nullptr, float** row_s = nullptr) const {
        int n = 0, k = parts.begin()->k;
        for (const auto& p : parts) n += p.n;
        size_t offset = 0;
        for (auto p : parts) {
            const auto name = p.name;
            p.name += ".weight";
            matrix(fp8_raw + offset, p, "F8_E4M3");
            matrix(fp8_sc + offset / 1024, {name + ".scale", p.rows / 32, p.cols / 32,
                   p.row / 32, p.col / 32, p.n / 32, p.k / 32}, "F8_E8M0");
            offset += static_cast<size_t>(p.n) * k;
        }
        pack(fp8_raw, fp8_sc, packed, scales, n, k, wo_a);
        if (row_fp8 && row_s) {
            allocate(*row_fp8, static_cast<size_t>(n) * k);
            allocate(*row_s, static_cast<size_t>(n));
            ops::requant_ocp_b32_to_per_row_fp8(fp8_raw, fp8_sc, *row_fp8, *row_s, n, k, st);
            check(hipGetLastError(), "requant per-row FP8");
        }
    }
    void f32norm(float*& dst, const std::string& key, int n) const {
        const auto* src = tensor(files, key, "BF16", {n});
        std::vector<float> tmp(n);
        for (int i = 0; i < n; ++i) {
            uint16_t bits;
            std::memcpy(&bits, src + 2 * i, sizeof(bits));
            tmp[i] = std::bit_cast<float>(uint32_t(bits) << 16);
        }
        allocate(dst, n);
        check(hipMemcpy(dst, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice), "upload FP32 RMSNorm");
    }
    void mfma(uint16_t*& raw, uint16_t*& packed, const std::string& key, int n, int k) const {
        whole(raw, key, {n, k});
        allocate(packed, static_cast<size_t>(n) * k);
        ops::pack_bf16_mfma(raw, packed, n, k, st);
    }
};
} // namespace

void DeepSeekV41ModelPackage::load_weights_from_safetensors() {
    const fs::path root(cfg_.model_path);
    ShardMap files;
    std::unordered_map<std::string, std::unique_ptr<SafetensorsFile>> shards;
    const fs::path index = root / "model.safetensors.index.json";
    if (fs::is_regular_file(index)) {
        auto manifest = Json::parse_file(index.string());
        const auto& map = manifest["weight_map"].as_object();
        std::set<std::string> names;
        for (const auto& [key, shard] : map) names.insert(shard.as_string());
        std::vector<std::future<std::unique_ptr<SafetensorsFile>>> opened;
        for (const auto& name : names) opened.push_back(std::async(std::launch::async, [path = root / name] {
            return std::make_unique<SafetensorsFile>(path.string());
        }));
        size_t i = 0;
        for (const auto& name : names) shards.emplace(name, opened[i++].get());
        files.reserve(map.size());
        for (const auto& [key, shard] : map) files.emplace(key, shards.at(shard.as_string()).get());
    } else {
        for (const auto& ent : fs::directory_iterator(root)) if (ent.path().extension() == ".safetensors") {
            if (!shards.empty()) throw std::runtime_error("Multiple safetensors files require a weight index");
            auto sf = std::make_unique<SafetensorsFile>(ent.path().string());
            for (const auto& key : sf->keys()) files.emplace(key, sf.get());
            shards.emplace(ent.path().filename().string(), std::move(sf));
        }
    }
    if (cfg_.enable_multimodal && cfg_.enable_vision) {
        check(hipSetDevice(0), "select vision device");
        Drain drain{gpu_rt_.stream(0)};
        vision_gpu_.load(vision_cfg_, H_DIM, files, gpu_rt_.blas(0), drain.st);
        check(hipStreamSynchronize(drain.st), "upload vision tower");
    }

    std::unordered_set<const SafetensorsFile*> keep;
    const bool engram_hbm = (tp_size_ == 8) && enabled_env("LAMINAR_DSV41_ENGRAM_HBM");
    for (int i = 0; i < engram_hasher_.num_layers(); ++i) {
        auto& table = engram_tables_[i];
        table.layer_id = engram_cfg_.layer_ids.at(i);
        table.total_rows = engram_cfg_.num_embeddings.at(i);
        const std::string key = "layers." + std::to_string(table.layer_id) + ".engram.embed.";
        const auto* w = tensor(files, key + "weight", "F8_E4M3", {table.total_rows, ENGRAM_HEAD_DIM});
        const auto* s = tensor(files, key + "scale", "F8_E8M0", {table.total_rows, ENGRAM_HEAD_DIM / 32});
        const auto& bounds = engram_hasher_.column_bounds(i);
        const bool pin = enabled_env("LAMINAR_DSV41_ENGRAM_HOST_PIN");
        const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        parallel_ranks(tp_size_, [&](int r) {
            auto& sh = table.shards[r];
            sh.row_lo = bounds.at(r * ENGRAM_HASH_COLS / tp_size_);
            sh.row_hi = bounds.at((r + 1) * ENGRAM_HASH_COLS / tp_size_);
            sh.weight_host = w + sh.row_lo * ENGRAM_HEAD_DIM;
            sh.scale_host = s + sh.row_lo * (ENGRAM_HEAD_DIM / 32);
            sh.weight_bytes = (sh.row_hi - sh.row_lo) * ENGRAM_HEAD_DIM;
            sh.scale_bytes = sh.weight_bytes / 32;
            const size_t scale_offset = (sh.weight_bytes + page - 1) / page * page;
            const size_t bytes = (scale_offset + sh.scale_bytes + page - 1) / page * page;
            if (engram_hbm) {
                size_t free_b = 0, tot_b = 0;
                if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess && free_b > bytes + (96ULL << 30)) {
                    void* dev_buf = nullptr;
                    if (hipMalloc(&dev_buf, bytes) == hipSuccess) {
                        gpus_[r].allocs.push_back(dev_buf);
                        constexpr size_t kChunk = 128ULL << 20;
                        std::vector<uint8_t> stg(kChunk);
                        const bool stg_pin = (hipHostRegister(stg.data(), kChunk, hipHostRegisterDefault) == hipSuccess);
                        if (!stg_pin) (void)hipGetLastError();
                        auto st = gpu_rt_.stream(r);
                        auto copy_chunked = [&](uint8_t* dst, const uint8_t* src, size_t nbytes) {
                            for (size_t off = 0; off < nbytes; off += kChunk) {
                                const size_t cur = std::min(kChunk, nbytes - off);
                                std::memcpy(stg.data(), src + off, cur);
                                check(hipMemcpyAsync(dst + off, stg.data(), cur, hipMemcpyHostToDevice, st), "upload Engram HBM");
                                check(hipStreamSynchronize(st), "sync Engram HBM chunk");
                            }
                        };
                        auto* dbase = static_cast<uint8_t*>(dev_buf);
                        copy_chunked(dbase, sh.weight_host, sh.weight_bytes);
                        copy_chunked(dbase + scale_offset, sh.scale_host, sh.scale_bytes);
                        if (stg_pin) (void)hipHostUnregister(stg.data());
                        sh.weight_dev_ptr = dev_buf;
                        sh.scale_dev_ptr = dbase + scale_offset;
                        sh.registered_w = false;
                        sh.anon_buf = nullptr;
                        sh.anon_bytes = 0;
                        return;
                    }
                    (void)hipGetLastError();
                }
            }
            if (!pin) return;
            void* buf = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (buf == MAP_FAILED) return;
            (void)::madvise(buf, bytes, MADV_HUGEPAGE);
            auto* base = static_cast<uint8_t*>(buf);
            std::memcpy(base, sh.weight_host, sh.weight_bytes);
            std::memcpy(base + scale_offset, sh.scale_host, sh.scale_bytes);
            void* mapped = nullptr;
            if (hipHostRegister(buf, bytes, hipHostRegisterMapped) == hipSuccess) {
                if (hipHostGetDevicePointer(&mapped, buf, 0) == hipSuccess) {
                    sh.anon_buf = buf;
                    sh.anon_bytes = bytes;
                    sh.registered_w = true;
                    sh.weight_dev_ptr = mapped;
                    sh.scale_dev_ptr = static_cast<uint8_t*>(mapped) + scale_offset;
                    sh.weight_host = base;
                    sh.scale_host = base + scale_offset;
                    return;
                }
                check(hipHostUnregister(buf), "undo Engram registration");
            }
            (void)hipGetLastError();
            (void)::munmap(buf, bytes);
        });
        table.use_gpu_zerocopy = std::all_of(table.shards, table.shards + tp_size_,
                                             [](const auto& sh) { return sh.weight_dev_ptr != nullptr; });
        if (!table.use_gpu_zerocopy) {
            keep.insert(files.at(key + "weight"));
            keep.insert(files.at(key + "scale"));
            if (pin) {
                parallel_ranks(tp_size_, [&](int r) {
                    auto& sh = table.shards[r];
                    if (sh.registered_w) {
                        check(hipHostUnregister(sh.anon_buf), "release partial Engram registration");
                        sh.registered_w = false;
                        (void)::munmap(sh.anon_buf, sh.anon_bytes);
                        sh.anon_buf = nullptr;
                        sh.anon_bytes = 0;
                    }
                    sh.weight_dev_ptr = sh.scale_dev_ptr = nullptr;
                    sh.weight_host = w + sh.row_lo * ENGRAM_HEAD_DIM;
                    sh.scale_host = s + sh.row_lo * (ENGRAM_HEAD_DIM / 32);
                });
            }
        }
    }
    for (auto& [_, sf] : shards) if (keep.contains(sf.get())) persistent_engram_sfs_.push_back(std::move(sf));
    engram_loaded_ = true;
    if (std::getenv("LAMINAR_LOAD_PROF") != nullptr) std::fprintf(stderr, "[LOAD_PROF] engram_done (zc0=%d zc1=%d hbm=%d)\n", (int)engram_tables_[0].use_gpu_zerocopy, (int)engram_tables_[1].use_gpu_zerocopy, (int)engram_hbm);
    std::mutex host_reg_mu;
    parallel_ranks(tp_size_, [&](int r) {
        auto& g = gpus_[r];
        g.rank = r;
        const int V = g.shard_rows = vocab_size_ / tp_size_;
        g.vocab_start = r * V;
        const int I = MOE_INTER_TOTAL / tp_size_, Q = NUM_HEADS_TOTAL * HEAD_DIM / tp_size_;
        const int Z = O_GROUPS_TOTAL * O_LORA / tp_size_, G = NUM_HEADS_TOTAL / O_GROUPS_TOTAL * HEAD_DIM;
        const int EK = ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM / tp_size_;
        hipStream_t st = gpu_rt_.stream(r);
        // All staging copies and pack kernels run on st. FP8 and TP4 expert
        // inputs can therefore share storage, even between packs within a layer.
        const size_t fp8_bytes = std::max({(Q_LORA + HEAD_DIM) * H_DIM, Q * Q_LORA,
            Z * G, H_DIM * Z, 2 * I * H_DIM, INDEX_DIM * INDEX_HEADS * Q_LORA,
            (HC_MULT + 1) * H_DIM * EK, H_DIM * (3 * H_DIM)});
        const size_t ni = static_cast<size_t>(I) * H_DIM;
        const size_t max_w13 = ni * std::max(NUM_EXPERTS, DSPARK_EXPERTS);
        const size_t expert_bytes = max_w13 + max_w13 / 16 + max_w13 / 2 + max_w13 / 32;
        uint8_t* scratch_ptr = nullptr;
        check(hipMalloc(&scratch_ptr, std::max(fp8_bytes + fp8_bytes / 1024, expert_bytes)),
              "allocate rank weight staging");
        std::unique_ptr<uint8_t, decltype(&hipFree)> scratch(scratch_ptr, hipFree);
        std::vector<uint8_t> host_stage(expert_bytes);
        bool host_stage_pinned = false;
        {
            std::lock_guard<std::mutex> reg_lk(host_reg_mu);
            host_stage_pinned = (hipHostRegister(host_stage.data(), expert_bytes, hipHostRegisterDefault) == hipSuccess);
            if (!host_stage_pinned) (void)hipGetLastError();
        }
        struct HostUnreg { void* p; ~HostUnreg() { if (p) (void)hipHostUnregister(p); } } host_unreg{host_stage_pinned ? host_stage.data() : nullptr};
        float* fn_tmp_ptr = nullptr;
        check(hipMalloc(&fn_tmp_ptr, size_t(24) * HC_MULT * H_DIM * sizeof(float)), "stage mHC fn");
        std::unique_ptr<float, decltype(&hipFree)> fn_tmp(fn_tmp_ptr, hipFree);
        auto* tmp_w13_raw = scratch.get();
        auto* tmp_s13_raw = tmp_w13_raw + max_w13;
        auto* tmp_w2_raw = tmp_s13_raw + max_w13 / 16;
        auto* tmp_s2_raw = tmp_w2_raw + max_w13 / 2;
        auto* host_w13_raw = host_stage.data();
        auto* host_s13_raw = host_w13_raw + max_w13;
        auto* host_w2_raw = host_s13_raw + max_w13 / 16;
        auto* host_s2_raw = host_w2_raw + max_w13 / 2;
        Upload u{files, g.allocs, st, scratch.get(), scratch.get() + fp8_bytes};
        // Destroy the drain before the host and device staging, including on failure.
        Drain drain{st};
        auto alloc_vh = [&](uint16_t*& d) { u.allocate(d, static_cast<size_t>(V) * H_DIM); };
        alloc_vh(g.embed_w);
        u.matrix(g.embed_w, {"embed.weight", vocab_size_, H_DIM, r * V, 0, V, H_DIM}, "BF16");
        u.whole(g.final_norm_w, "norm.weight", {H_DIM});
        alloc_vh(g.lm_head_w);
        u.matrix(g.lm_head_w, {"head.weight", vocab_size_, H_DIM, r * V, 0, V, H_DIM}, "BF16");
        alloc_vh(g.lm_head_k128n);
        if (dsv_rt_.bf16_lm_head_pack_k128n(g.lm_head_w, g.lm_head_k128n, V, H_DIM, st))
            throw std::runtime_error("Cannot pack BF16 target head");
        const int n64 = (V + 63) / 64 * 64;
        u.allocate(g.lm_head_i8_pack, static_cast<size_t>(n64) * H_DIM);
        u.allocate(g.lm_head_meta, n64 * 2);
        ops::pack_lm_head_w8a16(g.lm_head_w, g.lm_head_i8_pack, g.lm_head_meta, V, st);
        if (vision_gpu_.enabled()) {
            u.whole(g.img_start_dev, "image_start", {H_DIM});
            u.whole(g.img_end_dev, "image_end", {H_DIM});
            u.whole(g.img_nl_dev, "image_newline", {H_DIM});
        }
        g.layers.resize(NUM_LAYERS);
        g.mtp_layers.resize(NUM_MTP);
        for (int i = 0; i < NUM_LAYERS + NUM_MTP; ++i) {
            const bool mtp = i >= NUM_LAYERS;
            const int l = mtp ? i - NUM_LAYERS : i, E = mtp ? DSPARK_EXPERTS : NUM_EXPERTS;
            auto& w = mtp ? g.mtp_layers[l] : g.layers[l];
            const std::string p = (mtp ? "mtp." : "layers.") + std::to_string(l) + ".";
            const std::string a = p + "attn.", f = p + "ffn.", sh = f + "shared_experts.";
            w.compress_ratio = mtp ? 0 : compress_ratios_[l];
            w.kv_src_idx = mtp ? -1 : kv_src_layer_for_layer_[l];
            w.is_kv_source = !mtp && kv_source_set_.contains(l);
            w.is_index_source = !mtp && index_source_set_.contains(l);
            w.engram_idx = mtp ? -1 : engram_hasher_.layer_hash_index(l);
            u.whole(w.attn_norm, p + "attn_norm.weight", {H_DIM});
            u.whole(w.ffn_norm, p + "ffn_norm.weight", {H_DIM});
            u.whole(w.q_norm, a + "q_norm.weight", {Q_LORA});
            u.whole(w.kv_norm, a + "kv_norm.weight", {HEAD_DIM});
            const int heads = Q / HEAD_DIM;
            u.allocate(w.attn_sink, heads);
            u.copy(w.attn_sink, tensor(files, a + "attn_sink", "F32", {NUM_HEADS_TOTAL}) + r * heads * sizeof(float), heads * sizeof(float));
            u.fp8({{a+"wq_a", Q_LORA,H_DIM,0,0,Q_LORA,H_DIM}, {a+"wkv", HEAD_DIM,H_DIM,0,0,HEAD_DIM,H_DIM}},
                  w.wqkv_a_pack, w.wqkv_a_scale, false, &w.wqkv_a_fp8, &w.wqkv_a_fp8_s);
            if (mtp) {
                constexpr size_t q_bytes = static_cast<size_t>(Q_LORA) * H_DIM;
                u.pack(u.fp8_raw + q_bytes, u.fp8_sc + q_bytes / 1024,
                       w.mtp_wkv_only_pack, w.mtp_wkv_only_scale, HEAD_DIM, H_DIM);
                u.allocate(w.mtp_wkv_only_fp8, static_cast<size_t>(HEAD_DIM) * H_DIM);
                u.allocate(w.mtp_wkv_only_fp8_s, HEAD_DIM);
                ops::requant_ocp_b32_to_per_row_fp8(
                    u.fp8_raw + q_bytes, u.fp8_sc + q_bytes / 1024,
                    w.mtp_wkv_only_fp8, w.mtp_wkv_only_fp8_s, HEAD_DIM, H_DIM, st);
            }
            u.fp8({{a+"wq_b", Q*tp_size_,Q_LORA,r*Q,0,Q,Q_LORA}},
                  w.wq_b_pack, w.wq_b_scale, false, &w.wq_b_fp8, &w.wq_b_fp8_s);
            u.fp8({{a+"wo_a", Z*tp_size_,G,r*Z,0,Z,G}},
                  w.wo_a_pack, w.wo_a_scale, true, &w.wo_a_fp8, &w.wo_a_fp8_s);
            u.fp8({{a+"wo_b", H_DIM,Z*tp_size_,0,r*Z,H_DIM,Z}},
                  w.wo_b_pack, w.wo_b_scale, false, &w.wo_b_fp8, &w.wo_b_fp8_s);
            auto hc = [&](const std::string& name, uint16_t*& fn_bf16, uint16_t*& packed, float*& base, float*& sc) {
                const auto* h = tensor(files, name + "_fn", "F32", {24, HC_MULT * H_DIM});
                u.copy(fn_tmp.get(), h, size_t(24) * HC_MULT * H_DIM * sizeof(float));
                u.allocate(fn_bf16, 24 * HC_MULT * H_DIM);
                ops::fp32_to_bf16(fn_tmp.get(), fn_bf16, 24 * HC_MULT * H_DIM, st);
                u.allocate(packed, 32 * HC_MULT * H_DIM);
                ops::pack_hc_fn_f32_to_bf16(fn_tmp.get(), packed, st);
                u.whole(base, name + "_base", {24});
                u.whole(sc, name + "_scale", {3});
            };
            hc(p+"hc_attn", w.hc_attn_fn_bf16, w.hc_attn_fn_pack, w.hc_attn_base, w.hc_attn_scale);
            hc(p+"hc_ffn", w.hc_ffn_fn_bf16, w.hc_ffn_fn_pack, w.hc_ffn_base, w.hc_ffn_scale);
            u.whole(w.gate_w, f+"gate.weight", {E,H_DIM});
            u.whole(w.gate_bias, f+"gate.bias", {E});
            u.whole(w.gate_bias_vl, f+"gate.bias_vl", {E});
            u.fp8({{sh+"w1", MOE_INTER_TOTAL,H_DIM,r*I,0,I,H_DIM}, {sh+"w3", MOE_INTER_TOTAL,H_DIM,r*I,0,I,H_DIM}},
                  w.sh_w13_pack, w.sh_s13_pack, false, &w.sh_w13_fp8, &w.sh_s13_fp8);
            u.fp8({{sh+"w2", H_DIM,MOE_INTER_TOTAL,0,r*I,H_DIM,I}},
                  w.sh_w2_pack, w.sh_s2_pack, false, &w.sh_w2_fp8, &w.sh_s2_fp8);

            // Both TP4 (I=576) and TP8 (I=288) stage all E experts into pinned host RAM on CPU
            // and upload via 4 large DMA transfers per layer (eliminates ~100K KFD page-pin ioctls/rank!).
            auto stage_host_matrix = [&](uint8_t* dst, const Slice& s, std::string_view dtype) {
                const size_t unit = (dtype == "BF16") ? 2 : 1;
                const auto* base = tensor(files, s.name, dtype, {s.rows, s.cols});
                const auto* src = base + (static_cast<size_t>(s.row) * s.cols + s.col) * unit;
                if (s.cols == s.k) {
                    std::memcpy(dst, src, static_cast<size_t>(s.n) * s.k * unit);
                } else {
                    const size_t width = static_cast<size_t>(s.k) * unit;
                    const size_t pitch = static_cast<size_t>(s.cols) * unit;
                    for (int row = 0; row < s.n; ++row) {
                        std::memcpy(dst + static_cast<size_t>(row) * width, src + static_cast<size_t>(row) * pitch, width);
                    }
                }
            };
            for (int e = 0; e < E; ++e) {
                const std::string ep = f + "experts." + std::to_string(e) + ".";
                for (int j = 0; j < 2; ++j) {
                    const auto key = ep + (j ? "w3." : "w1.");
                    const size_t offset = (e * 2 + j) * ni;
                    stage_host_matrix(host_w13_raw + offset / 2, {key+"weight", MOE_INTER_TOTAL,H_DIM/2,r*I,0,I,H_DIM/2}, "I8");
                    stage_host_matrix(host_s13_raw + offset / 32, {key+"scale", MOE_INTER_TOTAL,H_DIM/32,r*I,0,I,H_DIM/32}, "F8_E8M0");
                }
                stage_host_matrix(host_w2_raw + e * ni / 2, {ep+"w2.weight", H_DIM,MOE_INTER_TOTAL/2,0,r*(I/2),H_DIM,I/2}, "I8");
                stage_host_matrix(host_s2_raw + e * ni / 32, {ep+"w2.scale", H_DIM,MOE_INTER_TOTAL/32,0,r*(I/32),H_DIM,I/32}, "F8_E8M0");
            }
            u.copy(tmp_w13_raw, host_w13_raw, static_cast<size_t>(E) * ni);
            u.copy(tmp_s13_raw, host_s13_raw, static_cast<size_t>(E) * ni / 16);
            u.copy(tmp_w2_raw, host_w2_raw, static_cast<size_t>(E) * ni / 2);
            u.copy(tmp_s2_raw, host_s2_raw, static_cast<size_t>(E) * ni / 32);
            u.allocate(w.w13_p, static_cast<size_t>(E) * (I/16) * (H_DIM/128) * 2176);
            u.allocate(w.w2_p, static_cast<size_t>(E) * (H_DIM/32) * dsv_rt_.moe_w2_pair_bytes());
            if (dsv_rt_.moe_preshuffle_grouped(tmp_w13_raw,tmp_s13_raw,w.w13_p,tmp_w2_raw,tmp_s2_raw,w.w2_p,E,st))
                throw std::runtime_error("Cannot preshuffle " + p + "experts");
            if (w.is_kv_source) {
                const auto comp = a + "compressor.", idx = a + "indexer.";
                int n = HEAD_DIM * (w.compress_ratio == 2 ? 2 : 1);
                u.f32norm(w.comp_norm, comp + "norm.weight", HEAD_DIM);
                u.allocate(w.comp_wkv_raw, n * H_DIM);
                u.matrix(w.comp_wkv_raw, {comp+"wkv.weight", HEAD_DIM,H_DIM,0,0,HEAD_DIM,H_DIM}, "BF16");
                if (w.compress_ratio == 2)
                    u.matrix(w.comp_wkv_raw + HEAD_DIM*H_DIM, {comp+"wgate.weight", HEAD_DIM,H_DIM,0,0,HEAD_DIM,H_DIM}, "BF16");
                u.allocate(w.comp_wkv_pack, n * H_DIM);
                ops::pack_bf16_mfma(w.comp_wkv_raw, w.comp_wkv_pack, n, H_DIM, st);
                u.mfma(w.idx_wk_raw, w.idx_wk_pack, idx+"wk.weight", INDEX_DIM, HEAD_DIM);
                u.f32norm(w.idx_k_norm, idx+"k_norm.weight", INDEX_DIM);
            }
            if (w.is_index_source) {
                const auto idx = a + "indexer.";
                int n = INDEX_DIM * INDEX_HEADS;
                u.fp8({{idx+"wq_b",n,Q_LORA,0,0,n,Q_LORA}}, w.idx_wqb_pack,w.idx_wqb_scale, false, &w.idx_wqb_fp8, &w.idx_wqb_fp8_s);
                u.mfma(w.idx_weights_proj_raw, w.idx_weights_proj_pack, idx+"weights_proj.weight", INDEX_HEADS, H_DIM);
            }
            if (w.engram_idx >= 0) {
                const auto eng = p + "engram.";
                int n = (HC_MULT + 1) * H_DIM;
                u.fp8({{eng+"wkv",n,EK*tp_size_,0,r*EK,n,EK}}, w.eng_wkv_pack,w.eng_wkv_scale, false, &w.eng_wkv_fp8, &w.eng_wkv_fp8_s);
                u.whole(w.eng_q_w, eng+"q_weight", {HC_MULT,H_DIM});
                u.whole(w.eng_k_w, eng+"k_weight", {HC_MULT,H_DIM});
            }
            if (mtp) {
                if (l == 0) {
                    u.whole(w.mtp_main_norm, p+"main_norm.weight", {H_DIM});
                    u.fp8({{p+"main_proj",H_DIM,3*H_DIM,0,0,H_DIM,3*H_DIM}},
                          w.mtp_main_proj_pack,w.mtp_main_proj_scale, false, &w.mtp_main_proj_fp8, &w.mtp_main_proj_fp8_s);
                } else if (l == NUM_MTP - 1) {
                    u.whole(g.mtp_final_norm, p+"norm.weight", {H_DIM});
                    u.whole(g.markov_w1, p+"markov_head.embed.weight", {vocab_size_,MARKOV_RANK});
                    u.allocate(g.markov_w2_pack, static_cast<size_t>((V + 15) / 16 * 16) * MARKOV_RANK);
                    uint16_t* tmp = nullptr;
                    u.allocate(tmp, static_cast<size_t>(V) * MARKOV_RANK);
                    u.matrix(tmp, {p+"markov_head.head.weight",vocab_size_,MARKOV_RANK,r*V,0,V,MARKOV_RANK}, "BF16");
                    ops::pack_markov_w2_bf16(tmp, g.markov_w2_pack, V, st);
                    check(hipStreamSynchronize(st), "pack Markov head");
                    check(hipFree(tmp), "release Markov staging weight");
                    g.allocs.pop_back();
                }
            }
            check(hipGetLastError(), "pack layer weights");
            check(hipStreamSynchronize(st), "upload and pack layer");
        }
    });
}

void DeepSeekV41ModelPackage::precompute_rope_tables() {
    const int positions = static_cast<int>(std::min<int64_t>(max_pos_embed_,
        std::max<int64_t>(static_cast<int64_t>(cfg_.max_seq_len) + 256, 131072)));
    for (bool compressed : {false, true}) {
        const float base = compressed ? compress_rope_theta_ : rope_theta_;
        std::array<float, ROPE_DIM/2> freq;
        auto corrected = [&](double rotations) {
            return ROPE_DIM * std::log(orig_max_pos_ / (rotations * 2 * std::numbers::pi)) / (2 * std::log(double(base)));
        };
        const int lo = compressed && orig_max_pos_ > 0 ? std::max(int(std::floor(corrected(rope_beta_fast_))), 0) : 0;
        const int hi = compressed && orig_max_pos_ > 0 ? std::min(int(std::ceil(corrected(rope_beta_slow_))), ROPE_DIM - 1) : 0;
        for (int i = 0; i < ROPE_DIM / 2; ++i) {
            float f = 1.0f / std::pow(base, (2.0f * i) / ROPE_DIM);
            if (compressed && orig_max_pos_ > 0) {
                const float smooth = 1.0f - std::clamp((i - lo) / std::max(float(hi - lo), 0.001f), 0.0f, 1.0f);
                f = f / rope_factor_ * (1.0f - smooth) + f * smooth;
            }
            freq[i] = f;
        }
        std::vector<float> table(static_cast<size_t>(positions) * ROPE_DIM);
        for (int p = 0; p < positions; ++p) for (int j = 0; j < ROPE_DIM/2; ++j) {
            const float phase = p * freq[j];
            const size_t i = static_cast<size_t>(p) * ROPE_DIM + j * 2;
            table[i] = std::cos(phase);
            table[i+1] = std::sin(phase);
        }
        parallel_ranks(tp_size_, [&](int r) {
            auto& g = gpus_[r];
            auto& ptr = compressed ? g.freqs_comp : g.freqs_swa;
            alloc(ptr, table.size(), g.allocs);
            check(hipMemcpy(ptr, table.data(), table.size() * sizeof(float), hipMemcpyHostToDevice), "upload rotary frequencies");
        });
    }
}

void DeepSeekV41ModelPackage::init_gpu_workspaces_and_kv() {
    constexpr size_t M = MAX_VERIFY_ROWS, P = MAX_PREFILL_CHUNK, H = H_DIM;
    constexpr size_t stripes = 10, xgpu_rows = 256;
    const size_t I = MOE_INTER_TOTAL / tp_size_, heads = NUM_HEADS_TOTAL / tp_size_;
    const size_t Z = O_GROUPS_TOTAL * O_LORA / tp_size_;
    const int req_stride = static_cast<int>(std::min<int64_t>(std::min(cfg_.max_seq_len, max_pos_embed_) + int64_t(256),
                                                             std::numeric_limits<int>::max()));
    std::array<size_t, kMaxGpus> free_bytes{};
    parallel_ranks(tp_size_, [&](int r) {
        auto& g = gpus_[r];
        hipStream_t st = gpu_rt_.stream(r);
        auto a = [&](auto*& ptr, size_t n) { alloc(ptr, n, g.allocs); };
        auto z = [&](auto*& ptr, size_t n) {
            a(ptr, n);
            check(hipMemsetAsync(ptr, 0, n * sizeof(*ptr), st), "clear kernel workspace");
        };
        auto ctl = [&](uint32_t*& p, bool starts_at_one = true) {
            z(p, 64);
            if (starts_at_one) check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(p), 1, 1, st), "set initial epoch");
        };
        z(g.ipc_moe_ar, dsv_rt_.moe_ar_ipc_bytes());
        z(g.ipc_aux, dsv_rt_.aux_ipc_bytes());
        z(g.ipc_tv_w8a16, dsv_rt_.tv_w8a16_ipc_bytes());
        z(g.ipc_markov, dsv_rt_.markov_ipc_bytes());
        if (dsv_rt_.prefill_ar_ipc_bytes() > 0) {
            z(g.ipc_prefill_ar, dsv_rt_.prefill_ar_ipc_bytes());
            ctl(g.ctl_prefill_ar);
        }
        ctl(g.ctl_af); z(g.bank_af, 2*512);
        ctl(g.ctl_moe); z(g.pflags_moe, 2*16384);
        ctl(g.ctl_aux_emb); ctl(g.ctl_aux_eng); ctl(g.ctl_aux_ckv);
        ctl(g.ctl_aux_sacc);
        ctl(g.ctl_tv); ctl(g.ctl_markov);
        ctl(g.ctl_c1, false); z(g.pflags_c1, 2*512);
        ctl(g.ctl_c2, false); z(g.pflags_c2, 2*1024);
        ctl(g.ctl_rad_tk); ctl(g.ctl_rad_1l); z(g.pflags_rad_1l, 2*512);
        z(g.aql_rad_ag_flags, 136);
        a(g.res_hc_a,P*HC_MULT*H); a(g.res_hc_b,P*HC_MULT*H); a(g.norm_buf,P*H);
        a(g.q_lora_buf,P*Q_LORA); a(g.q_buf,P*heads*HEAD_DIM); a(g.attn_out,P*heads*HEAD_DIM);
        a(g.z_buf,P*Z); a(g.sub_out,P*H);
        a(g.dspark_feat,P*NUM_MTP*H); a(g.dspark_main_x,P*H);
        // DSpark main_proj (5120 x 15360) is larger than Engram (25600 x 1536).
        a(g.dequant_scratch, std::max<size_t>((128ULL << 20) / sizeof(uint16_t), H*NUM_MTP*H));
        a(g.f32_scratch,P*H); a(g.lm_logits_f32,M*g.shard_rows);
        constexpr size_t HB_VERIFY_ROWS = MAX_BATCH * DSPARK_VERIFY_W;
        a(g.draft_logits_bf16, std::max<size_t>(M, HB_VERIFY_ROWS) * g.shard_rows);
        a(g.draft_logits_f32, std::max<size_t>(M, 128 * DSPARK_BLOCK) * g.shard_rows);
        a(g.hb_argmax_val, HB_VERIFY_ROWS);
        a(g.hb_argmax_idx, HB_VERIFY_ROWS);
        a(g.pre_buf_a,P*4); a(g.pre_buf_b,P*4); a(g.post_buf,P*4); a(g.comb_buf,P*16);
        a(g.part_mix,xgpu_rows*40*24); a(g.part_sq,xgpu_rows*40);
        z(g.ss_buf,2*xgpu_rows*stripes); z(g.ss_tag,2*xgpu_rows*stripes*16);
        a(g.af_partial,5*M*2048); a(g.woa_sk_part,2*M*2048);
        constexpr size_t SA_MAX_M = 256;
        a(g.sa_part_o, SA_MAX_M * 40 * 16 * HEAD_DIM); a(g.sa_part_lse, SA_MAX_M * 40 * 16); z(g.sa_split_done, SA_MAX_M * 96);
        a(g.lt_z_buf,M*2048); a(g.lt_woa_sk_part,std::max<size_t>(4*16, 2*M)*2048);
        a(g.lt_attn_pre,M*4); a(g.lt_attn_post,M*4); a(g.lt_attn_comb,M*16);
        a(g.lt_attn_part_mix,M*24*20); a(g.lt_attn_part_sq,M*20);
        z(g.lt_attn_ss_buf,2*M*stripes); z(g.lt_attn_ss_tag,2*M*stripes*16);
        a(g.lt_res_after_attn,M*4*H); a(g.lt_ffn_in,M*H);
        a(g.c2_kv_score,M*1024); a(g.idx_cand_scores,std::max(M, size_t(64))*CAND_TOPK_BLOCKS*CAND_BLOCK_SIZE);
        a(g.dyn_dspark_swa_idx, MAX_BATCH * DSPARK_BLOCK * 192); a(g.moe_out, MAX_PREFILL_MOE_TILE * H);
        a(g.prefill_hc_mixes,P*24);
        a(g.prefill_router_logits,P*NUM_EXPERTS); a(g.prefill_moe_inter,P*MOE_INTER_TOTAL);
        a(g.prefill_moe_in,P*H); a(g.prefill_moe_out,P*H); a(g.prefill_sh_up,P*2*I);
        a(g.prefill_comp_kv,P*1024); a(g.prefill_tok_idx,P); a(g.prefill_ar_peer,P*5*H);
        a(g.pf_x_fp8, P * 8192);
        a(g.pf_x_fp8_s, P * 2);
        a(g.prefill_res_rsqrt, P);
        constexpr size_t MT = MAX_PREFILL_MOE_TILE;
        constexpr size_t MAX_GRPS = NUM_EXPERTS + (MT * TOP_K) / 16 + 16;
        a(g.moe_ids,P*TOP_K); a(g.moe_tw,P*TOP_K); a(g.moe_router_part,std::max(10*M, 4*MT)*NUM_EXPERTS);
        a(g.moe_xq_eo,MT*H); a(g.moe_xs_eo,MT*(H/128)*sizeof(float));
        a(g.moe_inter_q,MT*TOP_K*std::max<size_t>(640,I*2)); a(g.moe_inter_s,MT*TOP_K*20*sizeof(float));
        z(g.moe_down,MT*TOP_K*H); a(g.moe_grp_exp,MAX_GRPS); a(g.moe_grp_cnt,MAX_GRPS);
        constexpr size_t MAX_GRP_SLOTS = std::max<size_t>(MAX_GRPS * 16, (NUM_EXPERTS + (MT * TOP_K) / 64 + 16) * 64);
        a(g.moe_grp_slots,MAX_GRP_SLOTS); a(g.moe_num_grps,4); a(g.sh_inter,M*640);
        a(g.sh_down,M*H);
        a(g.comp_scratch,8*M*1024); a(g.c2_sk_partial,4*M*1024);
        a(g.idx_q_buf,P*INDEX_HEADS*INDEX_DIM); a(g.idx_w_buf,P*INDEX_HEADS);
        a(g.idx_w_partial,16*M*INDEX_HEADS); z(g.idx_w_done,64);
        a(g.idx_page_indices,P*INDEX_TOPK); a(g.idx_cand_blocks,P*CAND_TOPK_BLOCKS);
        z(g.rad_hist_sum,128*2*2*256); z(g.rad_rt_bank,128*2*16);
        a(g.rad_gt_buf,128*2048); a(g.rad_eq_buf,128*2048);
        a(g.eng_hash_ids,P*ENGRAM_HASH_COLS); a(g.eng_hash_ids_l14,P*ENGRAM_HASH_COLS);
        a(g.eng_emb_local,P*(ENGRAM_HASH_COLS/tp_size_)*ENGRAM_HEAD_DIM);
        a(g.eng_kv_part,P*5*H); a(g.eng_linear_sk,6*M*H);
        a(g.tv_hidden,2*M*H); z(g.tv_meta,M*4); a(g.tv_part_blk,M*((g.shard_rows+63)/64)*4);
        a(g.tv_argmax_out,M);
        a(g.markov_part,dsv_rt_.markov_part_u32()); z(g.markov_flags,dsv_rt_.markov_flags_u32());
        if (r == 0) {
            void* dp = nullptr;
            check(hipHostGetDevicePointer(&dp, pinned_step_->draft_out, 0), "map draft_out");
            g.markov_draft_out = static_cast<int64_t*>(dp);
        } else {
            a(g.markov_draft_out, MAX_BATCH * 8);
        }
        z(g.markov_offset, 1);
        a(g.markov_temps, MAX_BATCH); a(g.markov_anchors, MAX_BATCH); a(g.draft_req_slots, MAX_BATCH);
        a(g.draft_anchor_pos, MAX_BATCH); a(g.tv_cand_ids, M);
        a(g.ckv_partial,dsv_rt_.commit_kv_partial_f32()); z(g.ckv_bank,dsv_rt_.commit_kv_bank_u32());
        a(g.sacc_scratch, dsv_rt_.sharded_accept_scratch_u32());
        z(g.sacc_flags, dsv_rt_.sharded_accept_flags_u32());
        a(g.sacc_candidates, MAX_BATCH * DSPARK_VERIFY_W);
        a(g.sacc_temps, MAX_BATCH);
        z(g.sacc_offset, MAX_BATCH / 16 + 1);
        a(g.sacc_correct_out, MAX_BATCH);
        a(g.sacc_bonus_out, MAX_BATCH);
        a(g.sacc_cap_trim_out, MAX_BATCH);
        a(g.draft_logits_cache, size_t(MAX_BATCH) * DSPARK_BLOCK * g.shard_rows);
        a(g.slice_res_hc, P * HC_MULT * H);
        a(g.slice_norm, P * H);
        a(g.slice_pre_a, P * 4);
        a(g.slice_dspark_feat, P * NUM_MTP * H);
        a(g.slice_ids, P);
        a(g.slice_pos, P);
        a(g.slice_loc, P);
        a(g.slice_swa_loc, P);
        a(g.slice_req, P);
        a(g.slice_pos_c2, P);
        a(g.slice_idx_k_slots, P);
        check(hipEventCreateWithFlags(&g.ar_ready_ev, hipEventDisableTiming), "create AR ready event");
        check(hipEventCreateWithFlags(&g.ar_done_ev, hipEventDisableTiming), "create AR done event");
        check(hipEventCreateWithFlags(&g.ev_hb_main, hipEventDisableTiming), "create HB main event");
        check(hipEventCreateWithFlags(&g.ev_hb_sh, hipEventDisableTiming), "create HB shared event");
        check(hipEventCreateWithFlags(&g.ev_hb_mix, hipEventDisableTiming), "create HB mix event");
        if (r == 0 && pending_hb_draft_.ev == nullptr) {
            check(hipEventCreateWithFlags(&pending_hb_draft_.ev, hipEventDisableTiming), "create HB draft done event");
        }
        z(g.ar_xgmi_flags, 512);
        a(g.dyn_ids,P); a(g.dyn_pos,P); a(g.dyn_loc,P); a(g.dyn_swa_loc,P); a(g.dyn_c2_loc,P);
        a(g.dyn_req,P); a(g.dyn_swa_idx,P*192);
        a(g.dyn_valid_mask,P); a(g.c2_latent_tmp,P*HEAD_DIM); a(g.prefill_idx_k,P*INDEX_DIM);
        a(g.prefill_pos_c2,P); a(g.prefill_vis_emb,P*H);
        a(g.prefill_idx_k_slots,P);
        a(g.swa_copy_src, P);
        a(g.swa_copy_dst, P);
        z(g.req_swa_ring, MAX_BATCH);
        z(g.pf_req_chunk_start, MAX_BATCH);
        z(g.pf_req_tmp_base, MAX_BATCH);
        // Disjoint GPU-resident DSpark draft input buffers & multi-step AQL burst state
        a(g.aql_draft_ids, DSV41_AQL_MAX_BATCH * DSPARK_BLOCK);
        a(g.aql_draft_pos, DSV41_AQL_MAX_BATCH * DSPARK_BLOCK);
        a(g.aql_draft_loc, DSV41_AQL_MAX_BATCH * DSPARK_BLOCK);
        z(g.aql_engram_hist, MAX_BATCH * 4);
        z(g.aql_burst_step_idx, 4);
        if (r == 0) {
            void* dp_cnt = nullptr;
            void* dp_tok = nullptr;
            check(hipHostGetDevicePointer(&dp_cnt, pinned_step_->burst_acc_counts, 0), "map burst_acc_counts");
            check(hipHostGetDevicePointer(&dp_tok, pinned_step_->burst_acc_tokens, 0), "map burst_acc_tokens");
            g.aql_burst_acc_counts = static_cast<int32_t*>(dp_cnt);
            g.aql_burst_acc_tokens = static_cast<int32_t*>(dp_tok);
        } else {
            z(g.aql_burst_acc_counts, DSV41_AQL_MAX_BURST_STEPS * DSV41_AQL_MAX_BATCH);
            z(g.aql_burst_acc_tokens, DSV41_AQL_MAX_BURST_STEPS * DSV41_AQL_MAX_BATCH * DSV41_AQL_MAX_ACC_STRIDE);
        }
        z(g.aql_markov_margins, DSV41_AQL_MAX_BATCH * DSPARK_BLOCK);
        z(g.aql_valid_rows_mask, 4);
        z(g.aql_active_w, DSV41_AQL_MAX_BATCH);
        z(g.aql_req_row_start, DSV41_AQL_MAX_BATCH);
        z(g.aql_ngram_ring, DSV41_AQL_MAX_BATCH * DSV41_AQL_NGRAM_CAP);
        z(g.aql_ngram_len, DSV41_AQL_MAX_BATCH);
        z(g.aql_tree_out, MAX_BATCH * 4 * 16);
        z(g.aql_tree_parent, HB_VERIFY_ROWS);
        for (int k = 0; k < 3; ++k) z(g.c2_kv_score_tree[k], HB_VERIFY_ROWS * 1024);
        a(g.sub_out_f32, MAX_PREFILL_MOE_TILE * H);
        z(g.hb_row_base, HB_VERIFY_ROWS);
        z(g.hb_row_req_idx, HB_VERIFY_ROWS);
        a(g.d_swa_kv_ptrs, NUM_LAYERS);
        a(g.d_mtp_swa_kv_ptrs, NUM_MTP);
        a(g.d_comp_kv_ptrs, 4);
        a(g.d_idx_k_ptrs, 4);
        a(g.d_c2_state_ptrs, 3);
        a(g.d_c2_scratch_ptrs, 3);
        if (engram_hasher_.enabled()) {
            const auto& tm = engram_hasher_.token_map();
            const auto& ml = engram_hasher_.multipliers_flat();
            const auto& pr = engram_hasher_.primes_flat();
            const auto& of = engram_hasher_.offsets_flat();
            a(g.eng_token_map_dev, tm.size());
            a(g.eng_mult_dev, ml.size());
            a(g.eng_primes_dev, pr.size());
            a(g.eng_offsets_dev, of.size());
            check(hipMemcpyAsync(g.eng_token_map_dev, tm.data(), tm.size() * sizeof(int32_t), hipMemcpyHostToDevice, st), "upload engram token map");
            check(hipMemcpyAsync(g.eng_mult_dev, ml.data(), ml.size() * sizeof(int64_t), hipMemcpyHostToDevice, st), "upload engram multipliers");
            check(hipMemcpyAsync(g.eng_primes_dev, pr.data(), pr.size() * sizeof(int64_t), hipMemcpyHostToDevice, st), "upload engram primes");
            check(hipMemcpyAsync(g.eng_offsets_dev, of.data(), of.size() * sizeof(int64_t), hipMemcpyHostToDevice, st), "upload engram offsets");
        }
        a(g.lt_rows,M); a(g.lt_bitmasks,M*((vocab_size_+31)/32));
        a(g.lt_pen_ids,M*vocab_size_); a(g.lt_pen_cnts,M*vocab_size_);
        a(g.lt_bias_ids,M*vocab_size_); a(g.lt_bias_vals,M*vocab_size_);
        a(g.stoch_inv_t,M); a(g.stoch_draft_toks,M);
        a(g.stoch_top_vals,M*64); a(g.stoch_top_ids,M*64); a(g.stoch_stats,M*4);
        g.max_req_stride = req_stride;
        z(g.req_to_token,size_t(MAX_BATCH)*req_stride);
        z(g.req_to_c2,size_t(MAX_BATCH)*req_stride);
        g.c2_state_pool.resize(3);
        for (auto& state : g.c2_state_pool) z(state,MAX_BATCH*C2_RING_SIZE*1024);
        check(hipStreamSynchronize(st), "initialize kernel workspaces");
        size_t total;
        check(hipMemGetInfo(&free_bytes[r], &total), "query available KV memory");
    });

    constexpr int reserved = MAX_BATCH * DSPARK_BLOCK + 128 + MAX_BATCH * DSPARK_VERIFY_W;
    if (swa_ring_pool_) {
        // Allocate compact decoupled SWA circular rings FIRST (~0.9 GiB/GPU for 128 rings + 4K prefill scratch)
        // so auto-sizing of the global comp+idxk pool uses exact remaining free VRAM!
        swa_pf_tmp_base_ = KV_PAGE_SIZE + swa_ring_num_rings_ * swa_ring_stride_;
        swa_draft_tmp_base_ = swa_pf_tmp_base_ + MAX_PREFILL_CHUNK;
        swa_tree_tmp_base_ = swa_draft_tmp_base_ + MAX_BATCH * DSPARK_BLOCK + 16;
        swa_hb_tree_tmp_base_ = swa_draft_tmp_base_ + MAX_BATCH * DSPARK_BLOCK + 128;
        swa_max_pages_ = (swa_draft_tmp_base_ + reserved + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        parallel_ranks(tp_size_, [&](int r) {
            auto& g = gpus_[r];
            auto cache = [&](auto& pool, int layers, size_t pages, size_t stride) {
                pool.resize(layers);
                for (auto& p : pool) {
                    alloc(p, pages * stride, g.allocs);
                    check(hipMemsetAsync(p, 0, stride, gpu_rt_.stream(r)), "zero cache dummy page");
                }
            };
            cache(g.swa_kv_cache, NUM_LAYERS, swa_max_pages_, KV_PAGE_STRIDE);
            cache(g.mtp_swa_kv_cache, NUM_MTP, swa_max_pages_, KV_PAGE_STRIDE);
            check(hipStreamSynchronize(gpu_rt_.stream(r)), "initialize decoupled SWA rings");
            size_t total;
            check(hipMemGetInfo(&free_bytes[r], &total), "query available global KV memory");
        });
    }

    // Use the least-free rank (usually GPU0, which also owns the ViT). Account for page padding,
    // not just the sum of logical bytes/token, and leave headroom for BLAS/graphs and RAD scratch.
    const size_t bytes_per_page = swa_ring_pool_
        ? (4 * KV_PAGE_STRIDE + 4 * IDX_PAGE_STRIDE)
        : ((NUM_LAYERS + 4 + NUM_MTP) * KV_PAGE_STRIDE + 4 * IDX_PAGE_STRIDE);
    // Cap per-layer buffer strictly < 1.9 GiB (<= 49,152 pages = 3,145,728 tokens) when SWA decoupled,
    // or 2,097,152 tokens when coupled. Always overrideable via --kv-pool-tokens.
    const size_t kAutoMaxKvTokens = swa_ring_pool_ ? 3145728ULL : 2097152ULL;
    const size_t available = *std::min_element(free_bytes.begin(), free_bytes.begin()+tp_size_);
    const size_t physical_budget = (available / 10 * 7 / bytes_per_page) * KV_PAGE_SIZE;
    if (cfg_.kv_pool_tokens == 0 && physical_budget <= size_t(reserved) + KV_PAGE_SIZE)
        throw std::runtime_error("Insufficient GPU memory for DeepSeek KV pool");
    const size_t auto_tokens = (physical_budget > size_t(reserved) + KV_PAGE_SIZE)
        ? std::min<size_t>(kAutoMaxKvTokens, ((physical_budget - reserved) / KV_PAGE_SIZE) * KV_PAGE_SIZE)
        : 0;
    kv_pool_tokens_ = cfg_.kv_pool_tokens ? cfg_.kv_pool_tokens : static_cast<int>(auto_tokens);
    if (kv_pool_tokens_ < 2 || kv_pool_tokens_ > (std::numeric_limits<int>::max()-reserved-KV_PAGE_SIZE)/2)
        throw std::invalid_argument("Invalid DeepSeek KV pool size");
    draft_tmp_slot_base_ = kv_pool_tokens_;
    max_kv_pages_ = (kv_pool_tokens_ + reserved + KV_PAGE_SIZE-1) / KV_PAGE_SIZE;
    max_comp_pages_ = max_kv_pages_;
    if (!swa_ring_pool_) {
        swa_max_pages_ = max_kv_pages_;
        swa_pf_tmp_base_ = 0;
        swa_draft_tmp_base_ = draft_tmp_slot_base_;
        swa_tree_tmp_base_ = draft_tmp_slot_base_ + MAX_BATCH * DSPARK_BLOCK + 16;
        swa_hb_tree_tmp_base_ = draft_tmp_slot_base_ + MAX_BATCH * DSPARK_BLOCK + 128;
    }
    const double swa_gib = swa_ring_pool_
        ? (static_cast<double>(swa_max_pages_) * (NUM_LAYERS + NUM_MTP) * KV_PAGE_STRIDE) / (1024.0 * 1024.0 * 1024.0)
        : 0.0;
    std::fprintf(stderr,
                 "[laminar] DeepSeek-V4.1 KV pool: %d tokens (%s, %.1f GiB/GPU global KV, SWA-ring=%s [%d rings x %d, %.2f GiB/GPU], %.1f GiB/GPU free)\n",
                 kv_pool_tokens_, cfg_.kv_pool_tokens ? "override" : "auto-sized",
                 (static_cast<double>(max_comp_pages_) * bytes_per_page) / (1024.0 * 1024.0 * 1024.0),
                 swa_ring_pool_ ? "ON" : "OFF", swa_ring_num_rings_, swa_ring_stride_, swa_gib,
                 static_cast<double>(available) / (1024.0 * 1024.0 * 1024.0));
    parallel_ranks(tp_size_, [&](int r) {
        auto& g = gpus_[r];
        auto cache = [&](auto& pool, int layers, size_t pages, size_t stride) {
            pool.resize(layers);
            for (auto& p : pool) {
                alloc(p, pages * stride, g.allocs);
                // Slot zero is read for padding; every real token is stored before first use.
                check(hipMemsetAsync(p, 0, stride, gpu_rt_.stream(r)), "zero cache dummy page");
            }
        };
        if (!swa_ring_pool_) {
            cache(g.swa_kv_cache,NUM_LAYERS,max_kv_pages_,KV_PAGE_STRIDE);
            cache(g.mtp_swa_kv_cache,NUM_MTP,max_kv_pages_,KV_PAGE_STRIDE);
        }
        cache(g.comp_kv_cache,4,max_comp_pages_,KV_PAGE_STRIDE);
        cache(g.idx_k_cache,4,max_comp_pages_,IDX_PAGE_STRIDE);
        // Upload device pointer tables for GPU-resident Tree KV & SWA tail compaction
        check(hipMemcpyAsync(g.d_swa_kv_ptrs, g.swa_kv_cache.data(), NUM_LAYERS * sizeof(uint8_t*), hipMemcpyHostToDevice, gpu_rt_.stream(r)), "upload swa ptrs");
        check(hipMemcpyAsync(g.d_mtp_swa_kv_ptrs, g.mtp_swa_kv_cache.data(), NUM_MTP * sizeof(uint8_t*), hipMemcpyHostToDevice, gpu_rt_.stream(r)), "upload mtp swa ptrs");
        check(hipMemcpyAsync(g.d_comp_kv_ptrs, g.comp_kv_cache.data(), 4 * sizeof(uint8_t*), hipMemcpyHostToDevice, gpu_rt_.stream(r)), "upload comp ptrs");
        check(hipMemcpyAsync(g.d_idx_k_ptrs, g.idx_k_cache.data(), 4 * sizeof(uint8_t*), hipMemcpyHostToDevice, gpu_rt_.stream(r)), "upload idxk ptrs");
        check(hipMemcpyAsync(g.d_c2_state_ptrs, g.c2_state_pool.data(), 3 * sizeof(float*), hipMemcpyHostToDevice, gpu_rt_.stream(r)), "upload c2 state ptrs");
        const float* h_c2_scr[3] = {g.c2_kv_score_tree[0], g.c2_kv_score_tree[1], g.c2_kv_score_tree[2]};
        check(hipMemcpyAsync(g.d_c2_scratch_ptrs, h_c2_scr, 3 * sizeof(const float*), hipMemcpyHostToDevice, gpu_rt_.stream(r)), "upload c2 scratch ptrs");
        ensure_idx_scores_cap(r, std::max(MAX_VERIFY_ROWS, 64), req_stride);
        check(hipStreamSynchronize(gpu_rt_.stream(r)), "initialize KV cache");
    });

    // Initialize RAM L2 KV transfer backend + decoupled SWA ring state backend!
    hipStream_t csts[kMaxGpus]{};
    Dsv41KvRankSlabs kv_slabs[kMaxGpus]{};
    Dsv41SwaRankSlabs swa_slabs[kMaxGpus]{};
    for (int r = 0; r < tp_size_; ++r) {
        csts[r] = gpu_rt_.stream(r);
        for (int k = 0; k < 4; ++k) {
            kv_slabs[r].comp[k] = gpus_[r].comp_kv_cache[k];
            kv_slabs[r].idx[k]  = gpus_[r].idx_k_cache[k];
        }
        for (int l = 0; l < NUM_LAYERS; ++l) {
            kv_slabs[r].swa[l] = gpus_[r].swa_kv_cache[l];
            swa_slabs[r].swa[l] = gpus_[r].swa_kv_cache[l];
        }
        for (int s = 0; s < NUM_MTP; ++s) {
            kv_slabs[r].mtp[s] = gpus_[r].mtp_swa_kv_cache[s];
            swa_slabs[r].mtp[s] = gpus_[r].mtp_swa_kv_cache[s];
        }
    }
    kv_xfer_ = make_dsv41_kv_transfer_backend(
        kv_slabs, csts, kv_src_layers_, swa_ring_pool_, dspark_enabled_, tp_size_,
        KV_PAGE_SIZE, KV_PAGE_STRIDE, IDX_PAGE_SIZE, IDX_PAGE_STRIDE);
    if (swa_ring_pool_) {
        swa_state_xfer_ = make_dsv41_swa_state_backend(
            swa_slabs, csts, swa_ring_stride_, dspark_enabled_, tp_size_);
    }
}
void DeepSeekV41ModelPackage::ensure_idx_scores_cap(int r, int rows, int lmax) {
    if (rows <= 0 || lmax <= 0) return;
    auto& g = gpus_[r];
    const int stride = std::max(g.idx_scores_cap, (lmax + 63) / 64 * 64);
    const size_t count = std::max(rows, std::max(MAX_VERIFY_ROWS, 64)) * size_t(stride);
    if (g.idx_scores && stride == g.idx_scores_cap) {
        if (rows <= std::max(MAX_VERIFY_ROWS, 64)) return;
        size_t bytes;
        check(hipMemPtrGetInfo(g.idx_scores, &bytes), "query RAD score capacity");
        if (count <= bytes / sizeof(float)) return;
    }
    check(hipSetDevice(r), "select RAD device");
    // Graphs captured before a resize continue to use the allocations in their argument lists;
    // the per-rank ledger retains ownership of those allocations until graph teardown.
    alloc(g.idx_scores, count, g.allocs);
    alloc(g.idx_block_max, count / CAND_BLOCK_SIZE, g.allocs);
    g.idx_scores_cap = stride;
}

int DeepSeekV41ModelPackage::acquire_req_slot(const std::string& id) {
    std::lock_guard lock(req_state_mu_);
    if (auto it = req_states_.find(id); it != req_states_.end()) return it->second.slot_id;
    const auto end = std::end(req_slot_used_);
    auto pos = std::find(std::begin(req_slot_used_), end, false);
    if (pos == end) throw std::runtime_error("No free DeepSeek request slots");
    auto& state = req_states_.try_emplace(id).first->second;
    state.slot_id = static_cast<int>(pos - std::begin(req_slot_used_));
    std::fill(std::begin(state.engram_hist), std::end(state.engram_hist), engram_cfg_.pad_token_id);
    *pos = true;
    slot_to_state_[state.slot_id] = &state;
    return state.slot_id;
}

void DeepSeekV41ModelPackage::sync_req_to_token(int slot, const std::vector<int32_t>& slots, int len) {
    if (slot < 0 || slot >= MAX_BATCH || len < 0 || size_t(len) > slots.size() || len > gpus_[0].max_req_stride)
        throw std::out_of_range("DeepSeek request KV mapping out of bounds");
    std::lock_guard lock(req_state_mu_);
    ReqRuntimeState* state_ptr = slot_to_state_[slot];
    if (!state_ptr) throw std::logic_error("Unknown DeepSeek request slot");
    auto& state = *state_ptr;
    const int begin_raw = std::min({len, state.last_synced_len, state.committed_len});
    const int begin_c2 = begin_raw & ~1;
    if (begin_raw < len || begin_c2 < len) {
        const int n_raw = len - begin_raw;
        const int n_c2 = len - begin_c2;
        thread_local std::vector<int32_t> c2_vec;
        c2_vec.resize(n_c2);
        for (int p = begin_c2; p < len; ++p) {
            if (slots[p] < 0 || slots[p] >= kv_pool_tokens_) throw std::out_of_range("Invalid scheduler KV slot");
            if ((p & 1) == 0) {
                c2_vec[p - begin_c2] = (p + 1 < len) ? (slots[p + 1] * 2) : 0;
            } else {
                c2_vec[p - begin_c2] = 0;
            }
        }
        const size_t raw_bytes = static_cast<size_t>(n_raw) * sizeof(int32_t);
        const size_t c2_bytes = static_cast<size_t>(n_c2) * sizeof(int32_t);
        for (int r = 0; r < tp_size_; ++r) {
            check(hipSetDevice(r), "select request device");
            auto& g = gpus_[r];
            if (raw_bytes > 0) {
                size_t offset = size_t(slot) * g.max_req_stride + begin_raw;
                check(hipMemcpyWithStream(g.req_to_token + offset, slots.data() + begin_raw, raw_bytes, hipMemcpyHostToDevice,
                                          gpu_rt_.stream(r)), "upload request slots");
            }
            if (c2_bytes > 0) {
                size_t offset_c2 = size_t(slot) * g.max_req_stride + begin_c2;
                check(hipMemcpyWithStream(g.req_to_c2 + offset_c2, c2_vec.data(), c2_bytes, hipMemcpyHostToDevice,
                                          gpu_rt_.stream(r)), "upload C2 slots");
            }
        }
    }
    state.last_synced_len = len;
}

int DeepSeekV41ModelPackage::resolve_swa_ring(const GenerationRequest& req, int req_slot) const {
    if (!swa_ring_pool_) return -1;
    if (req.swa_ring_slot >= 0 && req.swa_ring_slot < swa_ring_num_rings_) return req.swa_ring_slot;
    return req_slot % std::max(1, swa_ring_num_rings_);
}

void DeepSeekV41ModelPackage::sync_req_swa_ring(int slot, int swa_ring) {
    if (!swa_ring_pool_ || slot < 0 || slot >= MAX_BATCH) return;
    if (swa_ring < 0 || swa_ring >= swa_ring_num_rings_) {
        throw std::out_of_range("DeepSeek SWA ring slot out of bounds");
    }
    std::lock_guard lock(req_state_mu_);
    ReqRuntimeState* state_ptr = slot_to_state_[slot];
    if (!state_ptr) throw std::logic_error("Unknown DeepSeek request slot");
    if (state_ptr->swa_ring == swa_ring) return;
    const int32_t v = static_cast<int32_t>(swa_ring);
    for (int r = 0; r < tp_size_; ++r) {
        check(hipSetDevice(r), "select SWA ring device");
        check(hipMemcpyWithStream(gpus_[r].req_swa_ring + slot, &v, sizeof(int32_t),
                                  hipMemcpyHostToDevice, gpu_rt_.stream(r)), "upload SWA ring slot");
    }
    state_ptr->swa_ring = swa_ring;
}
void DeepSeekV41ModelPackage::on_request_finished(GenerationRequest& req) {
    std::lock_guard lock(req_state_mu_);
    resolved_hb_drafts_.erase(req.request_id);
    resolved_hb_trees_.erase(req.request_id);
    auto it = req_states_.find(req.request_id);
    if (it != req_states_.end()) {
        slot_to_state_[it->second.slot_id] = nullptr;
        req_slot_used_[it->second.slot_id] = false;
        req_states_.erase(it);
        if (prefill_slice_.active && prefill_slice_.req_id == req.request_id) prefill_slice_ = {};
        if (live_stoch_req_id_ == req.request_id) { live_stoch_req_id_.clear(); live_stoch_committed_len_ = -1; }
    }
}

void DeepSeekV41ModelPackage::host_engram_gather_upload(int eng_idx, int m, const int64_t* hashes,
                                                        hipStream_t streams[kMaxGpus]) {
    const auto& table = engram_tables_[eng_idx];
    const int cols = ENGRAM_HASH_COLS / tp_size_;
    if (m <= 0) return;
    if (m > MAX_PREFILL_CHUNK) throw std::out_of_range("Engram gather exceeds activation buffer");
    thread_local std::vector<uint16_t> gathered;
    gathered.resize(size_t(m) * cols * ENGRAM_HEAD_DIM);
    for (int r = 0; r < tp_size_; ++r) {
        const auto& sh = table.shards[r];
        for (int t = 0; t < m; ++t) for (int c = 0; c < cols; ++c) {
            auto* dst = gathered.data() + (size_t(t)*cols+c)*ENGRAM_HEAD_DIM;
            const int64_t id = hashes[size_t(t)*ENGRAM_HASH_COLS+r*cols+c];
            if (id < sh.row_lo || id >= sh.row_hi) {
                std::fill_n(dst, ENGRAM_HEAD_DIM, uint16_t(0));
                continue;
            }
            const auto* w = sh.weight_host + (id-sh.row_lo)*ENGRAM_HEAD_DIM;
            const auto* s = sh.scale_host + (id-sh.row_lo)*(ENGRAM_HEAD_DIM/32);
            for (int b = 0; b < ENGRAM_HEAD_DIM/32; ++b) {
                const float scale = std::bit_cast<float>(s[b] ? (uint32_t(s[b]) << 23) : 0x00400000u);
                for (int j = b*32; j < (b+1)*32; ++j) {
                    const uint32_t byte = w[j], exp = (byte >> 3) & 15, man = byte & 7;
                    if (exp == 15 && man == 7) { dst[j] = 0x7fff; continue; }
                    const float mag = exp ? std::bit_cast<float>(((exp+120)<<23) | (man<<20)) : man/512.0f;
                    uint32_t bits = std::bit_cast<uint32_t>(((byte & 128) ? 0.0f-mag : mag)*scale);
                    dst[j] = static_cast<uint16_t>((bits + 0x7fff + ((bits>>16)&1)) >> 16);
                }
            }
        }
        check(hipSetDevice(r), "select Engram device");
        check(hipMemcpyAsync(gpus_[r].eng_emb_local, gathered.data(), gathered.size()*sizeof(uint16_t),
                             hipMemcpyHostToDevice, streams[r]), "upload Engram embeddings");
        check(hipStreamSynchronize(streams[r]), "finish CPU Engram gather upload");
    }
}

Json DeepSeekV41ModelPackage::runtime_info() const {
    Json j = Json::object();
    j["model_type"] = model_type();
    j["architecture"] = hf_architecture();
    j["loaded"] = loaded_;
    j["tp_size"] = tp_size_;
    j["num_layers"] = num_layers_;
    j["kv_pool_tokens"] = kv_pool_tokens_;
    j["kv_page_size"] = KV_PAGE_SIZE;
    j["kv_page_stride"] = KV_PAGE_STRIDE;
    j["kv_dtype"] = "KVLayout.V4";
    j["swa_ring_decoupled"] = swa_ring_pool_;
    j["swa_ring_stride"] = swa_ring_stride_;
    j["swa_ring_num_rings"] = swa_ring_pool_ ? swa_ring_num_rings_ : 0;
    j["dspark_enabled"] = dspark_enabled_;
    j["aql_enabled"] = aql_enabled_;
    j["hip_graphs_enabled"] = false;
    j["vision_enabled"] = vision_gpu_.enabled();
    bool zero_copy = engram_loaded_;
    for (size_t i = 0; i < engram_cfg_.layer_ids.size() && i < std::size(engram_tables_); ++i)
        zero_copy = zero_copy && engram_tables_[i].use_gpu_zerocopy;
    j["engram_zero_copy"] = zero_copy;
    return j;
}

void DeepSeekV41ModelPackage::free_all_gpu_and_host() {
    swa_state_xfer_.reset();
    kv_xfer_.reset();
    if (pending_hb_draft_.active && pending_hb_draft_.ev != nullptr) {
        (void)hipSetDevice(0);
        (void)hipEventSynchronize(pending_hb_draft_.ev);
        pending_hb_draft_.active = false;
        pending_hb_draft_.req_ids.clear();
    }
    resolved_hb_drafts_.clear();
    resolved_hb_trees_.clear();
    if (pending_hb_draft_.ev != nullptr) {
        (void)hipSetDevice(0);
        (void)hipEventDestroy(pending_hb_draft_.ev);
        pending_hb_draft_.ev = nullptr;
    }
    if (inflight_.active && aql_enabled_ && dsv_rt_.aql_wait) {
        (void)dsv_rt_.aql_wait();
        inflight_.active = false;
    }
    if (gpu_rt_.devices_initialized()) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            (void)hipDeviceSynchronize();
        }
        destroy_all_aql_progs();
        dsv_rt_.shutdown_aql();
        aql_enabled_ = false;
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (dsv_rt_.initialized() && pinned_guard_) dsv_rt_.set_guard_record(nullptr);
            for (auto& table : engram_tables_) {
                auto& sh = table.shards[r];
                if (sh.registered_w) (void)hipHostUnregister(sh.anon_buf);
                if (sh.anon_buf) (void)::munmap(sh.anon_buf, sh.anon_bytes);
                sh = {};
            }
            for (void* ptr : gpus_[r].allocs) if (ptr) (void)hipFree(ptr);
            gpus_[r].allocs.clear();
            if (gpus_[r].ar_ready_ev) { (void)hipEventDestroy(gpus_[r].ar_ready_ev); gpus_[r].ar_ready_ev = nullptr; }
            if (gpus_[r].ar_done_ev) { (void)hipEventDestroy(gpus_[r].ar_done_ev); gpus_[r].ar_done_ev = nullptr; }
            if (gpus_[r].ev_hb_main) { (void)hipEventDestroy(gpus_[r].ev_hb_main); gpus_[r].ev_hb_main = nullptr; }
            if (gpus_[r].ev_hb_sh) { (void)hipEventDestroy(gpus_[r].ev_hb_sh); gpus_[r].ev_hb_sh = nullptr; }
            if (gpus_[r].ev_hb_mix) { (void)hipEventDestroy(gpus_[r].ev_hb_mix); gpus_[r].ev_hb_mix = nullptr; }
        }
    }
    persistent_engram_sfs_.clear();
    if (pinned_guard_) (void)hipHostFree(pinned_guard_);
    pinned_guard_ = nullptr;
    if (pinned_step_) (void)hipHostFree(pinned_step_);
    pinned_step_ = nullptr;
    loaded_ = engram_loaded_ = false;
}

void register_deepseek_v41_package(ModelRegistry& registry) {
    ModelPackageRegistration reg;
    reg.name = "deepseek_v41";
    reg.hf_architectures = {"DeepseekV41ForCausalLM"};
    reg.hf_model_types = {"deepseek_v41"};
    reg.supported_tp_sizes = {4,8};
    reg.create = [](const LaminarConfig& cfg, const Json& hf) -> std::unique_ptr<ModelPackage> {
        return std::make_unique<DeepSeekV41ModelPackage>(cfg, hf);
    };
    registry.register_package(std::move(reg));
}

} // namespace laminar::dsv41

LAMINAR_EXPORT_MODEL_PLUGIN(::laminar::dsv41::register_deepseek_v41_package)
