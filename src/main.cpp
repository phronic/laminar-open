// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/cli.hpp"
#include "laminar/core/config.hpp"
#include "laminar/core/scheduler.hpp"
#include "laminar/models/model_package.hpp"
#include "laminar/runtime/hf_hub.hpp"
#include "laminar/server/dp_proxy.hpp"
#include "laminar/server/http_server.hpp"

#include <csignal>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

laminar::HttpServer* g_server = nullptr;
laminar::DpProxyServer* g_dp_proxy = nullptr;

void handle_signal(int) {
    if (g_server) g_server->stop();
    if (g_dp_proxy) g_dp_proxy->stop();
}

laminar::CliParser build_serve_cli(laminar::LaminarConfig& cfg) {
    laminar::CliParser cli(
        "Laminar — Native C++20/HIP GPU-Resident HSA/AQL Multimodal LLM Server\n\n"
        "Usage:\n"
        "  laminar models [--model-plugin-dir <DIR>] [--model-plugin <PATH>]\n"
        "  laminar parsers\n"
        "  laminar pack  --model-path <DIR|HF_REPO> --lam-cache-dir <DIR> [options]\n"
        "  laminar serve --model-path <DIR|HF_REPO> [options]\n");

    cli.section("Model & HuggingFace Hub")
        .str({"--model-path"}, "<DIR|HF_REPO>", cfg.model_path,
             "Local HF model dir OR HuggingFace repo ID (org/repo[@rev], hf://org/repo) [required]")
        .str({"--served-model-name"}, "<NAME>", cfg.served_model_name,
             "Public model ID exposed in /v1/models (defaults to HF repo ID or dir name)")
        .str({"--draft-model-path", "--dflash-path"}, "<DIR|REPO>", cfg.draft_model_path,
             "Optional speculative draft model path or HF repo ID (alias: --dflash-path)")
        .str({"--revision"}, "<REV>", cfg.revision,
             "HuggingFace branch, tag, or commit SHA (default: main)")
        .str({"--hf-cache-dir"}, "<DIR>", cfg.hf_cache_dir,
             "HuggingFace Hub cache dir (default: $HF_HUB_CACHE / $HF_HOME/hub / ~/.cache/huggingface/hub)")
        .flag({"--hf-offline"}, cfg.hf_offline, true,
              "Resolve HF repos strictly from local cache without network access")
        .i32({"--hf-download-concurrency"}, "<N>", cfg.hf_download_concurrency,
             "Parallel download workers for HF Hub snapshots (default: 8)", 1, 64);

    cli.section("Parallelism & Hardware Topology")
        .choice({"--tp-size", "--tensor-parallel-size"}, "<4|8>", {"4", "8"},
                [&cfg](const std::string& v) { cfg.tp_size = std::stoi(v); },
                "Tensor/Expert parallel GPU count per replica: 4 or 8 (alias: --tensor-parallel-size; default: 4)")
        .i32({"--dp-size", "--data-parallel-size"}, "<N>", cfg.dp_size,
             "Data-parallel replica count across disjoint GPU groups (e.g. --dp-size 2 --tp-size 4 on 8 GPUs; default: 1)", 1, 8)
        .toggle({"--enable-dp-ep", "--enable-dp4-ep4"}, {"--disable-dp-ep", "--disable-dp4-ep4"},
                cfg.enable_dp4_ep4,
                "Dual-Topology TP <-> DP+EP hot-switch (aliases: --enable/disable-dp4-ep4; default: on)")
        .i32({"--dp-ep-min-bs", "--dp4-ep4-min-bs"}, "<N>", cfg.dp4_ep4_min_bs,
             "Batch threshold to hot-switch to DP+EP (alias: --dp4-ep4-min-bs; default: 65)", 2, 512)
        .toggle({"--enable-ep4-fp8-combine"}, {"--disable-ep4-fp8-combine"}, cfg.enable_ep4_fp8_combine,
                "Use FP8 for EP expert-output combine (default: on)")
        .toggle({"--enable-prefill-ar-aid"}, {"--disable-prefill-ar-aid"}, cfg.enable_prefill_ar_aid,
                "Use AID-aware routing for prefill all-reduce (default: on)")
        .flag({"--disable-spatial-partition"}, cfg.enable_spatial_partition, false,
              "Disable auto-profiled HSA CU-mask spatial concurrent prefill + decode")
        .i32({"--spatial-decode-cus"}, "<N>", cfg.spatial_decode_cus,
             "Explicit decode CU count for spatial partitioning (0 = auto-profiled)", 0, 512)
        .toggle({"--enable-bulk-phase-gate"}, {"--disable-bulk-phase-gate"}, cfg.enable_bulk_phase_gate,
                "Gate bandwidth-heavy prefill phases during spatial decode (default: on)");

    cli.section("Server, Parsers & Plugins")
        .str({"--host"}, "<ADDR>", cfg.host, "Bind address (default: 0.0.0.0)")
        .i32({"--port"}, "<PORT>", cfg.port, "TCP port (default: 8080)", 1, 65535)
        .i32({"--http-threads"}, "<N>", cfg.http_threads, "Async epoll HTTP/SSE reactor threads (default: 16)", 1, 64)
        .i32({"--max-waiting-requests"}, "<N>", cfg.max_waiting_requests,
             "Queue backpressure limit returning HTTP 503 (0 = unlimited; default: 1024)", 0, 100000)
        .i32({"--request-timeout-ms"}, "<MS>", cfg.default_request_timeout_ms,
             "Default per-request deadline in ms (0 = unlimited; default: 0)", 0, 3600000)
        .str({"--api-key"}, "<KEY>", cfg.api_key, "Optional Bearer API key for /v1/* endpoints")
        .str({"--reasoning-parser"}, "<NAME>", cfg.reasoning_parser,
             "Override reasoning parser (default: model package default; 'none' disables)")
        .str({"--tool-call-parser"}, "<NAME>", cfg.tool_call_parser,
             "Override tool-call parser (default: model package default; 'none' disables)")
        .str({"--kernel-dir"}, "<DIR>", cfg.kernel_dir,
             "Directory with compiled runtime/model kernel .so/.elf (default: <exe_dir>/kernels)")
        .str({"--model-plugin-dir"}, "<DIR>", cfg.model_plugin_dir,
             "Directory scanned for *.manifest.json & liblaminar_model_*.so (default: <exe_dir>/models)")
        .list({"--model-plugin"}, "<PATH>", cfg.model_plugins,
              "Explicit path to a model package plugin .so (repeatable)")
        .custom({"--model-opt"}, "<K=V>",
                [&cfg](std::string_view kv, std::string& err) {
                    size_t eq = kv.find('=');
                    if (eq == std::string_view::npos || eq == 0) {
                        err = "expected key=value";
                        return false;
                    }
                    cfg.model_options[std::string(kv.substr(0, eq))] = std::string(kv.substr(eq + 1));
                    return true;
                },
                "Model-package-specific key=value option (repeatable)")
        .custom({"--audio-tokenizer-path"}, "<DIR>",
                [&cfg](std::string_view v, std::string&) {
                    cfg.model_options["audio_tokenizer_path"] = std::string(v);
                    return true;
                },
                "Override audio tokenizer directory (sets --model-opt audio_tokenizer_path=<DIR>)");

    cli.section("KV Cache, HiCache & State Pool")
        .i32({"--kv-pool-tokens"}, "<N>", cfg.kv_pool_tokens,
             "Total KV token slots per GPU (0 = auto-size from free VRAM; default: 0)", 0)
        .i32({"--kv-page-size"}, "<N>", cfg.kv_page_size, "KV block/page size for CPU offload (default: 16)", 1, 256)
        .choice({"--kv-cache-dtype"}, "<TYPE>", {"bf16", "fp8"},
                [&cfg](const std::string& v) { cfg.kv_cache_dtype = v; },
                "KV cache storage dtype: bf16 | fp8 (default: bf16)")
        .flag({"--disable-prefix-cache"}, cfg.enable_prefix_cache, false,
              "Disable GPU+CPU radix prefix caching")
        .i64({"--cpu-kv-cache-mb"}, "<MB>", cfg.cpu_kv_cache_mb,
             "Overlapped shared CPU KV prefix cache in MiB (-1 = auto 80% container/host RAM, 0 = off; default: -1)", -1)
        .f64({"--cpu-cache-ram-fraction"}, "<FRAC>", cfg.cpu_cache_ram_fraction,
             "Target fraction of container/host available RAM for auto-sized CPU KV+State cache (default: 0.80)")
        .choice({"--hicache-write-policy"}, "<POL>",
                {"write_through", "write_through_selective", "write_back"},
                [&cfg](const std::string& v) { cfg.hicache_write_policy = v; },
                "CPU offload policy: write_through | write_through_selective | write_back")
        .i32({"--hicache-write-threshold"}, "<N>", cfg.hicache_write_through_threshold,
             "Hit-count threshold for selective offload (default: 2)", 1, 1024)
        .i32({"--state-pool-slots"}, "<N>", cfg.state_pool_slots,
             "GPU state cache slots for hybrid/SWA models (default: 64)", 1)
        .i64({"--cpu-state-cache-mb"}, "<MB>", cfg.cpu_state_cache_mb,
             "Overlapped CPU state cache in MiB (-1 = auto from RAM budget, 0 = off; default: -1)", -1)
        .toggle({"--swa-ring-pool"}, {"--disable-swa-ring-pool"}, cfg.swa_ring_pool,
                "Decouple SWA-128 layers into circular ring buffers (default: on)")
        .i32({"--swa-ring-stride"}, "<N>", cfg.swa_ring_stride,
             "Slots per ring in SWA circular buffer (default: 256)", 160, 4096);

    cli.section("Scheduler & Speculative Decoding")
        .i32({"--max-seq-len"}, "<N>", cfg.max_seq_len, "Max sequence length (default: 131072)", 128)
        .i32({"--max-num-seqs"}, "<N>", cfg.max_num_seqs,
             "Max concurrent sequences (default: 64; up to 256 TP4+DP4 / 512 TP8+DP8)", 1, 1024)
        .i32({"--prefill-chunk-size"}, "<N>", cfg.prefill_chunk_size,
             "Prefill chunk size in tokens (default: 16384)", 128)
        .i32({"--prefill-slice-layers"}, "<N>", cfg.prefill_slice_layers,
             "Mode 2 layers per prefill slice while decode active (default: 4)", 1, 128)
        .i32({"--mode2-chunk-size"}, "<N>", cfg.mode2_prefill_chunk_size,
             "Mode 2 bulk prefill chunk size in tokens (default: 4096)", 128)
        .flag({"--mode2-concurrent-streams"}, cfg.mode2_concurrent_streams, true,
              "Enable legacy concurrent LOW/HIGH streams")
        .flag({"--disable-piggyback"}, cfg.enable_piggyback, false,
              "Disable chunked-prefill piggybacking onto active decode")
        .i32({"--piggyback-max-tokens"}, "<N>", cfg.piggyback_max_tokens,
             "Max prefill tokens piggybacked onto one decode step (default: 1024)", 16)
        .i32({"--piggyback-max-decode-seqs"}, "<N>", cfg.piggyback_max_decode_seqs,
             "Max active decode seqs eligible for piggybacking (default: 32)", 1, 512)
        .flag({"--disable-speculative", "--disable-dflash"}, cfg.enable_speculative, false,
              "Disable native speculative decoding (alias: --disable-dflash)")
        .i32({"--spec-burst-steps"}, "<N>", cfg.spec_burst_steps,
             "GPU AQL burst steps per dispatch (default: 4)", 1, 16)
        .custom({"--spec-accept-margin"}, "<FLOAT>",
                [&cfg](std::string_view v, std::string& err) {
                    try { cfg.spec_accept_margin = std::stof(std::string(v)); return cfg.spec_accept_margin >= 0.0f; }
                    catch (...) { err = "invalid float for --spec-accept-margin"; return false; }
                },
                "Logit margin for quality-bounded near-tie spec verify (default: 0.0 = exact greedy)")
        .i32({"--moe-active-topk"}, "<N>", cfg.moe_active_topk,
             "Active routed MoE experts kept per token during decode (0 = full model topk, 1..5 = pruned + renormalized)", 0, 5)
        .i32({"--moe-prune-threshold"}, "<PCT>", cfg.moe_prune_threshold,
             "Dynamic MoE tail-expert retention threshold in % of top-1 router score (default: 100 = hard cap)", 1, 100)
        .toggle({"--adaptive-spec"}, {"--no-adaptive-spec"}, cfg.adaptive_spec,
                "Adaptive speculation length K(B) (default: on)")
        .choice({"--spec-block-size"}, "<MODE>", {"auto", "0", "3", "4", "5", "6", "8", "16"},
                [&cfg](const std::string& v) { cfg.spec_block_size = (v == "auto") ? 0 : std::stoi(v); },
                "Override spec block size: auto | 3 | 4 | 5 | 6 | 8 | 16 (default: auto)")
        .flag({"--disable-elastic-spec"}, cfg.enable_elastic_spec, false,
              "Disable per-request ragged Elastic-W speculation")
        .flag({"--disable-expert-weaving"}, cfg.enable_expert_weaving, false,
              "Disable online MoE expert-affinity queue weaving")
        .choice({"--solo-m16-mode"}, "<MODE>", {"auto", "off", "direct16", "chained16", "tree16"},
                [&cfg](const std::string& v) { cfg.model_options["solo_m16_mode"] = v; },
                "Solo M16 speculation mode: auto | off | direct16 | chained16 | tree16")
        .custom({"--dflash-prune-tau"}, "<FLOAT>",
                [&cfg](std::string_view v, std::string&) {
                    cfg.model_options["dflash_prune_tau"] = std::string(v);
                    return true;
                },
                "DFlash cumulative probability pruning threshold")
        .action({"--enable-targeted-verify-i8"},
                [&cfg]() { cfg.model_options["targeted_verify_i8"] = "true"; },
                "Enable 1-launch INT8->BF16 targeted verify LM-head")
        .action({"--disable-targeted-verify-i8"},
                [&cfg]() { cfg.model_options["targeted_verify_i8"] = "false"; },
                "Disable targeted INT8 verify LM-head (use pure BF16)");

    cli.section("Multimodal, Fast-Load Cache & Telemetry")
        .flag({"--disable-multimodal"}, cfg.enable_multimodal, false, "Disable vision + audio encoders")
        .flag({"--disable-vision"}, cfg.enable_vision, false, "Disable vision encoder")
        .flag({"--disable-audio"}, cfg.enable_audio, false, "Disable audio encoder")
        .str({"--lam-cache-dir", "--cache-dir", "--lam-cache"}, "<DIR>", cfg.lam_cache_dir,
             "Directory for pre-compiled .lam.r{rank} direct-DMA weight cache (aliases: --cache-dir, --lam-cache)")
        .flag({"--no-lam-direct"}, cfg.lam_o_direct, false,
              "Disable O_DIRECT for .lam reads/writes (use OS page cache)")
        .flag({"--lam-read-only"}, cfg.lam_write_on_miss, false,
              "Load from .lam cache on hit, do not write on miss")
        .f64({"--log-stats-interval"}, "<SEC>", cfg.log_stats_interval_s,
             "Periodic Laminar telemetry log interval in seconds (default: 10, 0=off)")
        .action({"--disable-log-stats"}, [&cfg]() { cfg.log_stats_interval_s = 0.0; },
                "Disable periodic engine telemetry logging");

    return cli;
}

int cmd_models(int argc, char** argv) {
    std::string plugin_dir;
    std::vector<std::string> extra_plugins;
    laminar::CliParser cli("Usage: laminar models [--model-plugin-dir <DIR>] [--model-plugin <PATH>]\n");
    cli.section("Options")
        .str({"--model-plugin-dir"}, "<DIR>", plugin_dir, "Plugin/manifest search directory")
        .list({"--model-plugin"}, "<PATH>", extra_plugins, "Explicit plugin .so path (repeatable)");
    auto res = cli.parse(argc, argv, 2);
    if (res.help()) { cli.print_help(); return 0; }
    if (!res.ok()) { std::fprintf(stderr, "Error: %s\n", res.error.c_str()); return 2; }

    try {
        laminar::load_default_model_plugins(plugin_dir, /*eager=*/false);
        for (const auto& p : extra_plugins) laminar::ModelRegistry::instance().load_plugin(p);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[laminar] Error loading model plugins: %s\n", e.what());
        return 1;
    }

    auto& reg = laminar::ModelRegistry::instance();
    std::printf("Laminar HF Architecture Lookup Table (Plugin ABI v%u):\n", laminar::MODEL_PACKAGE_ABI_VERSION);
    auto print_list = [](const char* label, const std::vector<std::string>& items) {
        if (items.empty()) return;
        std::printf("  %s=", label);
        for (size_t i = 0; i < items.size(); ++i) std::printf("%s%s", i ? "," : "", items[i].c_str());
    };
    auto print_tp = [](const std::vector<int>& tps) {
        if (tps.empty()) return;
        std::printf("  tp=");
        for (size_t i = 0; i < tps.size(); ++i) std::printf("%s%d", i ? "," : "", tps[i]);
    };
    std::unordered_set<std::string> shown_pkgs;
    for (const auto& r : reg.registrations()) {
        shown_pkgs.insert(r.name);
        std::printf("  %-14s [loaded]  ", r.name.c_str());
        print_list("archs", r.hf_architectures);
        print_list("model_types", r.hf_model_types);
        print_tp(r.supported_tp_sizes);
        std::printf("  (%s)\n", r.plugin_path.empty() ? "static" : r.plugin_path.c_str());
    }
    for (const auto& m : reg.manifests()) {
        if (shown_pkgs.count(m.name)) continue;
        std::printf("  %-14s [manifest]", m.name.c_str());
        print_list("archs", m.hf_architectures);
        print_list("model_types", m.hf_model_types);
        print_tp(m.supported_tp_sizes);
        std::printf("  (%s)\n", m.plugin_path.c_str());
    }
    return 0;
}

int cmd_parsers() {
    auto rp = laminar::ReasoningParserRegistry::instance().list();
    auto tp = laminar::ToolCallParserRegistry::instance().list();
    std::printf("Reasoning parsers:");
    for (const auto& name : rp) std::printf(" %s", name.c_str());
    std::printf("\nTool-call parsers:");
    for (const auto& name : tp) std::printf(" %s", name.c_str());
    std::printf("\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    laminar::register_builtin_parsers();

    laminar::LaminarConfig cfg;
    laminar::CliParser cli = build_serve_cli(cfg);

    if (argc < 2) {
        cli.print_help();
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help") { cli.print_help(); return 0; }
    if (cmd == "models") return cmd_models(argc, argv);
    if (cmd == "parsers") return cmd_parsers();

    const bool is_pack = (cmd == "pack");
    if (cmd != "serve" && !is_pack) {
        std::fprintf(stderr, "Unknown command: %s\n\n", cmd.c_str());
        cli.print_help();
        return 1;
    }

    namespace fs = std::filesystem;
    cfg.kernel_dir = (fs::canonical(argv[0]).parent_path() / "kernels").string();

    auto parsed = cli.parse(argc, argv, 2);
    if (parsed.help()) { cli.print_help(); return 0; }
    if (!parsed.ok()) {
        std::fprintf(stderr, "Error: %s\n", parsed.error.c_str());
        return 2;
    }
    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "Error: --model-path is required\n");
        return 2;
    }

    // Preserve HF repo ID as served_model_name for HttpServer (/v1/models) before ModelRegistry resolves to snapshot path
    if (cfg.served_model_name.empty() && laminar::is_hf_repo_spec(cfg.model_path)) {
        try {
            cfg.served_model_name = laminar::parse_hf_repo_spec(
                cfg.model_path, cfg.revision.empty() ? "main" : cfg.revision).repo_id;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[laminar] Fatal error: %s\n", e.what());
            return 1;
        }
    }

    try {
        laminar::load_default_model_plugins(cfg.model_plugin_dir);
        for (const auto& p : cfg.model_plugins) {
            laminar::ModelRegistry::instance().load_plugin(p);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[laminar] Fatal plugin load error: %s\n", e.what());
        return 1;
    }

    if (is_pack) {
        if (cfg.lam_cache_dir.empty()) {
            std::fprintf(stderr, "Error: laminar pack requires --lam-cache-dir <DIR>\n");
            return 2;
        }
        try {
            auto model = laminar::ModelRegistry::instance().create(cfg);
            model->pack_cache(cfg.lam_cache_dir);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[laminar] Fatal pack error: %s\n", e.what());
            return 1;
        }
    }

    try {
        if (cfg.dp_size > 1) {
            std::vector<std::string> raw_args;
            for (int i = 2; i < argc; ++i) raw_args.emplace_back(argv[i]);
            std::string exe_path = fs::canonical(argv[0]).string();
            laminar::DpProxyServer proxy(cfg, std::move(exe_path), std::move(raw_args));
            g_dp_proxy = &proxy;
            std::signal(SIGINT, handle_signal);
            std::signal(SIGTERM, handle_signal);
            int rc = proxy.run();
            g_dp_proxy = nullptr;
            return rc;
        }
        if (!cfg.reasoning_parser.empty() && !laminar::ReasoningParserRegistry::instance().has(cfg.reasoning_parser)) {
            std::fprintf(stderr, "Error: unknown --reasoning-parser '%s'\n", cfg.reasoning_parser.c_str());
            return 2;
        }
        if (!cfg.tool_call_parser.empty() && !laminar::ToolCallParserRegistry::instance().has(cfg.tool_call_parser)) {
            std::fprintf(stderr, "Error: unknown --tool-call-parser '%s'\n", cfg.tool_call_parser.c_str());
            return 2;
        }
        auto model = laminar::ModelRegistry::instance().create(cfg);
        model->load();
        if (int eff_kv = model->effective_kv_pool_tokens(); eff_kv > 0) {
            cfg.kv_pool_tokens = eff_kv;
        }

        laminar::LaminarScheduler scheduler(cfg, *model);
        scheduler.start();
        laminar::HttpServer server(cfg, *model, scheduler);
        g_server = &server;
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);

        server.run();
        g_server = nullptr;
        scheduler.drain(5000);
        scheduler.stop();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[laminar] Fatal error: %s\n", e.what());
        return 1;
    }
}
