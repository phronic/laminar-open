// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/config.hpp"
#include "laminar/core/scheduler.hpp"
#include "laminar/models/model_package.hpp"
#include "laminar/runtime/hf_hub.hpp"
#include "laminar/server/http_server.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

laminar::HttpServer* g_server = nullptr;

void handle_signal(int) {
    if (g_server) g_server->stop();
}

void print_usage() {
    std::fprintf(
        stderr,
        "Laminar — Native C++20/HIP GPU-Resident HSA/AQL Multimodal LLM Server\n\n"
        "Usage:\n"
        "  laminar models\n"
        "  laminar parsers\n"
        "  laminar pack  --model-path <DIR|HF_REPO> --lam-cache-dir <DIR> [options]\n"
        "  laminar serve --model-path <DIR|HF_REPO> [options]\n\n"
        "Options:\n"
        "  --model-path <DIR|HF_REPO>    Local HF model dir OR HuggingFace repo ID (e.g. org/repo[@rev], hf://org/repo)\n"
        "  --served-model-name <NAME>    Public model ID exposed in /v1/models\n"
        "  --tp-size <4|8>               Tensor/Expert parallel GPU count: 4 or 8 (alias: --tensor-parallel-size; default: 4)\n"
        "  --revision <REV>              HuggingFace branch, tag, or commit SHA (default: main)\n"
        "  --hf-cache-dir <DIR>          HuggingFace Hub cache dir (default: $HF_HUB_CACHE / $HF_HOME/hub / ~/.cache/huggingface/hub)\n"
        "  --hf-offline                  Resolve HF repos strictly from local cache without network access\n"
        "  --hf-download-concurrency <N> Parallel download workers for HF Hub snapshots (default: 8)\n"
        "  --kernel-dir <DIR>            Directory with compiled runtime/model kernel .so/.elf (default: <exe_dir>/kernels)\n"
        "  --model-plugin-dir <DIR>      Directory scanned for liblaminar_model_*.so plugins (default: <exe_dir>/models)\n"
        "  --model-plugin <PATH>         Explicit path to a model package plugin .so (repeatable)\n"
        "  --draft-model-path <DIR|REPO> Optional speculative draft model path or HF repo ID (alias: --dflash-path)\n"
        "  --reasoning-parser <NAME>     Override reasoning parser (default: model package default; 'none' disables)\n"
        "  --tool-call-parser <NAME>     Override tool-call parser (default: model package default; 'none' disables)\n"
        "  --model-opt <K=V>             Model-package-specific option (repeatable)\n"
        "  --host <ADDR>                 Bind address (default: 0.0.0.0)\n"
        "  --port <PORT>                 TCP port (default: 8080)\n"
        "  --kv-pool-tokens <N>          Total KV token slots per GPU (default: 65536)\n"
        "  --kv-page-size <N>            KV block/page size for CPU offload (default: 16)\n"
        "  --cpu-kv-cache-mb <MB>        Overlapped shared CPU KV prefix cache in MiB (default: 4096, 0=off)\n"
        "  --hicache-write-policy <POL>  CPU offload policy: write_through | write_through_selective | write_back\n"
        "  --hicache-write-threshold <N> Hit-count threshold for selective offload (default: 2)\n"
        "  --state-pool-slots <N>        GPU state cache slots for hybrid recurrent models (default: 64)\n"
        "  --cpu-state-cache-mb <MB>     Overlapped CPU state cache in MiB (default: 512, 0=off)\n"
        "  --swa-ring-pool               Enable SWA-128 circular ring-buffer decoupling (default: enabled)\n"
        "  --disable-swa-ring-pool       Disable SWA ring pool (use legacy monolithic KV pool)\n"
        "  --swa-ring-stride <N>         Slots per ring in SWA circular buffer (default: 256)\n"
        "  --kv-cache-dtype <TYPE>       KV cache dtype: bf16 | fp8 (default: bf16)\n"
        "  --disable-prefix-cache        Disable GPU+CPU radix prefix caching\n"
        "  --max-seq-len <N>             Max sequence length (default: 32768)\n"
        "  --max-num-seqs <N>            Max concurrent sequences (default: 64, up to 256 on TP4+DP4 / 512 on TP8+DP8)\n"
        "  --prefill-slice-layers <N>    Mode 2 layers per prefill slice while decode active (default: 2)\n"
        "  --mode2-chunk-size <N>        Mode 2 bulk prefill chunk size in tokens (default: 8192)\n"
        "  --mode2-concurrent-streams    Enable concurrent LOW-prio bulk + HIGH-prio express streams\n"
        "  --enable-bulk-phase-gate      Gate bandwidth-heavy prefill phases during decode (default: on)\n"
        "  --disable-bulk-phase-gate     Run bulk phases without the decode gate\n"
        "  --enable-prefill-ar-aid       Use AID-aware routing for prefill all-reduce (default: on)\n"
        "  --disable-prefill-ar-aid      Use standard prefill all-reduce routing\n"
        "  --enable-ep4-fp8-combine      Use FP8 for EP4 expert-output combine (default: on)\n"
        "  --disable-ep4-fp8-combine     Disable FP8 for EP4 expert-output combine\n"
        "  --disable-piggyback           Disable chunked-prefill piggybacking onto active decode\n"
        "  --piggyback-max-tokens <N>    Max prefill tokens piggybacked onto decode step (default: 512)\n"
        "  --piggyback-max-decode-seqs <N> Max active decode seqs for piggybacking (default: 32)\n"
        "  --prefill-chunk-size <N>      Prefill chunk size in tokens (default: 16384)\n"
        "  --spec-burst-steps <N>        GPU AQL burst steps per dispatch (default: 4)\n"
        "  --enable-dp4-ep4              Enable Dual-Topology TP <-> DP+EP hot-switch (alias: --enable-dp-ep; default: on)\n"
        "  --disable-dp4-ep4             Disable DP+EP throughput plane (alias: --disable-dp-ep)\n"
        "  --dp4-ep4-min-bs <N>          Batch size threshold to hot-switch to DP+EP (alias: --dp-ep-min-bs; default: 65)\n"
        "  --disable-speculative         Disable native speculative decoding (alias: --disable-dflash)\n"
        "  --adaptive-spec               Enable adaptive speculation length K(B) (default: enabled)\n"
        "  --no-adaptive-spec            Disable adaptive speculation length (fixed block_size=8)\n"
        "  --spec-block-size <MODE>      Override spec block size: auto | 3 | 4 | 5 | 6 | 8 | 16 (default: auto)\n"
        "  --disable-multimodal          Disable vision + audio encoders\n"
        "  --disable-vision              Disable vision encoder\n"
        "  --disable-audio               Disable audio encoder\n"
        "  --lam-cache-dir <DIR>         Directory for pre-compiled .lam.r{rank} direct-DMA binary weight cache\n"
        "  --cache-dir <DIR>             Alias for --lam-cache-dir\n"
        "  --no-lam-direct               Disable O_DIRECT for .lam reads/writes (use OS page cache)\n"
        "  --lam-read-only               Load from .lam cache on hit, do not write on cache miss\n"
        "  --log-stats-interval <SEC>    Periodic Laminar engine telemetry log interval in seconds (default: 10, 0=off)\n"
        "  --disable-log-stats           Disable periodic engine telemetry logging\n");
}

}  // namespace

int main(int argc, char** argv) {
    laminar::register_builtin_parsers();

    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "models") {
        std::string plugin_dir;
        std::vector<std::string> extra_plugins;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model-plugin-dir" && i + 1 < argc) plugin_dir = argv[++i];
            else if (a == "--model-plugin" && i + 1 < argc) extra_plugins.push_back(argv[++i]);
        }
        try {
            laminar::load_default_model_plugins(plugin_dir, /*eager=*/false);
            for (const auto& p : extra_plugins) laminar::ModelRegistry::instance().load_plugin(p);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[laminar] Error loading model plugins: %s\n", e.what());
            return 1;
        }
        auto& reg = laminar::ModelRegistry::instance();
        std::printf("Laminar HF Architecture Lookup Table (Plugin ABI v%u):\n", laminar::MODEL_PACKAGE_ABI_VERSION);
        std::unordered_set<std::string> shown_pkgs;
        for (const auto& r : reg.registrations()) {
            shown_pkgs.insert(r.name);
            std::printf("  %-14s [loaded]   archs=", r.name.c_str());
            for (size_t i = 0; i < r.hf_architectures.size(); ++i) {
                std::printf("%s%s", i ? "," : "", r.hf_architectures[i].c_str());
            }
            if (!r.hf_model_types.empty()) {
                std::printf("  model_types=");
                for (size_t i = 0; i < r.hf_model_types.size(); ++i) {
                    std::printf("%s%s", i ? "," : "", r.hf_model_types[i].c_str());
                }
            }
            std::printf("  (%s)\n", r.plugin_path.empty() ? "static" : r.plugin_path.c_str());
        }
        for (const auto& m : reg.manifests()) {
            if (shown_pkgs.count(m.name)) continue;
            std::printf("  %-14s [manifest] archs=", m.name.c_str());
            for (size_t i = 0; i < m.hf_architectures.size(); ++i) {
                std::printf("%s%s", i ? "," : "", m.hf_architectures[i].c_str());
            }
            if (!m.hf_model_types.empty()) {
                std::printf("  model_types=");
                for (size_t i = 0; i < m.hf_model_types.size(); ++i) {
                    std::printf("%s%s", i ? "," : "", m.hf_model_types[i].c_str());
                }
            }
            std::printf("  (%s)\n", m.plugin_path.c_str());
        }
        return 0;
    }
    if (cmd == "parsers") {
        auto rp = laminar::ReasoningParserRegistry::instance().list();
        auto tp = laminar::ToolCallParserRegistry::instance().list();
        std::printf("Reasoning parsers:");
        for (const auto& name : rp) std::printf(" %s", name.c_str());
        std::printf("\nTool-call parsers:");
        for (const auto& name : tp) std::printf(" %s", name.c_str());
        std::printf("\n");
        return 0;
    }
    const bool is_pack = (cmd == "pack");
    if (cmd != "serve" && !is_pack) {
        print_usage();
        return 1;
    }

    laminar::LaminarConfig cfg;
    namespace fs = std::filesystem;
    cfg.kernel_dir = (fs::canonical(argv[0]).parent_path() / "kernels").string();

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model-path") cfg.model_path = need_val("--model-path");
        else if (a == "--served-model-name") cfg.served_model_name = need_val("--served-model-name");
        else if (a == "--tp-size" || a == "--tensor-parallel-size") {
            int tp = std::stoi(need_val(a.c_str()));
            if (tp != 4 && tp != 8) {
                std::fprintf(stderr, "Invalid %s '%d' (supported: 4 or 8)\n", a.c_str(), tp);
                return 2;
            }
            cfg.tp_size = tp;
        }
        else if (a == "--revision") cfg.revision = need_val("--revision");
        else if (a == "--hf-cache-dir") cfg.hf_cache_dir = need_val("--hf-cache-dir");
        else if (a == "--hf-offline") cfg.hf_offline = true;
        else if (a == "--hf-download-concurrency") cfg.hf_download_concurrency = std::stoi(need_val("--hf-download-concurrency"));
        else if (a == "--kernel-dir") cfg.kernel_dir = need_val("--kernel-dir");
        else if (a == "--model-plugin-dir") cfg.model_plugin_dir = need_val("--model-plugin-dir");
        else if (a == "--model-plugin") cfg.model_plugins.push_back(need_val("--model-plugin"));
        else if (a == "--draft-model-path" || a == "--dflash-path") cfg.draft_model_path = need_val(a.c_str());
        else if (a == "--reasoning-parser") cfg.reasoning_parser = need_val("--reasoning-parser");
        else if (a == "--tool-call-parser") cfg.tool_call_parser = need_val("--tool-call-parser");
        else if (a == "--model-opt") {
            std::string kv = need_val("--model-opt");
            size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) {
                std::fprintf(stderr, "Invalid --model-opt '%s' (expected key=value)\n", kv.c_str());
                return 2;
            }
            cfg.model_options[kv.substr(0, eq)] = kv.substr(eq + 1);
        }
        else if (a == "--audio-tokenizer-path") cfg.model_options["audio_tokenizer_path"] = need_val("--audio-tokenizer-path");
        else if (a == "--host") cfg.host = need_val("--host");
        else if (a == "--port") cfg.port = std::stoi(need_val("--port"));
        else if (a == "--kv-pool-tokens") cfg.kv_pool_tokens = std::stoi(need_val("--kv-pool-tokens"));
        else if (a == "--kv-page-size") cfg.kv_page_size = std::stoi(need_val("--kv-page-size"));
        else if (a == "--cpu-kv-cache-mb") cfg.cpu_kv_cache_mb = std::stoll(need_val("--cpu-kv-cache-mb"));
        else if (a == "--hicache-write-policy") cfg.hicache_write_policy = need_val("--hicache-write-policy");
        else if (a == "--hicache-write-threshold") cfg.hicache_write_through_threshold = std::stoi(need_val("--hicache-write-threshold"));
        else if (a == "--state-pool-slots") cfg.state_pool_slots = std::stoi(need_val("--state-pool-slots"));
        else if (a == "--cpu-state-cache-mb") cfg.cpu_state_cache_mb = std::stoll(need_val("--cpu-state-cache-mb"));
        else if (a == "--swa-ring-pool") cfg.swa_ring_pool = true;
        else if (a == "--disable-swa-ring-pool") cfg.swa_ring_pool = false;
        else if (a == "--swa-ring-stride") cfg.swa_ring_stride = std::stoi(need_val("--swa-ring-stride"));
        else if (a == "--kv-cache-dtype") cfg.kv_cache_dtype = need_val("--kv-cache-dtype");
        else if (a == "--disable-prefix-cache") cfg.enable_prefix_cache = false;
        else if (a == "--max-seq-len") cfg.max_seq_len = std::stoi(need_val("--max-seq-len"));
        else if (a == "--max-num-seqs") cfg.max_num_seqs = std::stoi(need_val("--max-num-seqs"));
        else if (a == "--prefill-slice-layers") cfg.prefill_slice_layers = std::stoi(need_val("--prefill-slice-layers"));
        else if (a == "--mode2-chunk-size") cfg.mode2_prefill_chunk_size = std::stoi(need_val("--mode2-chunk-size"));
        else if (a == "--mode2-concurrent-streams") cfg.mode2_concurrent_streams = true;
        else if (a == "--disable-spatial-partition") cfg.enable_spatial_partition = false;
        else if (a == "--spatial-decode-cus") cfg.spatial_decode_cus = std::stoi(need_val("--spatial-decode-cus"));
        else if (a == "--enable-bulk-phase-gate") cfg.enable_bulk_phase_gate = true;
        else if (a == "--disable-bulk-phase-gate") cfg.enable_bulk_phase_gate = false;
        else if (a == "--enable-prefill-ar-aid") cfg.enable_prefill_ar_aid = true;
        else if (a == "--disable-prefill-ar-aid") cfg.enable_prefill_ar_aid = false;
        else if (a == "--enable-ep4-fp8-combine") cfg.enable_ep4_fp8_combine = true;
        else if (a == "--disable-ep4-fp8-combine") cfg.enable_ep4_fp8_combine = false;
        else if (a == "--disable-elastic-spec") cfg.enable_elastic_spec = false;
        else if (a == "--disable-expert-weaving") cfg.enable_expert_weaving = false;
        else if (a == "--dflash-prune-tau") cfg.model_options["dflash_prune_tau"] = need_val("--dflash-prune-tau");
        else if (a == "--enable-targeted-verify-i8") cfg.model_options["targeted_verify_i8"] = "true";
        else if (a == "--disable-targeted-verify-i8") cfg.model_options["targeted_verify_i8"] = "false";
        else if (a == "--disable-piggyback") cfg.enable_piggyback = false;
        else if (a == "--piggyback-max-tokens") cfg.piggyback_max_tokens = std::stoi(need_val("--piggyback-max-tokens"));
        else if (a == "--piggyback-max-decode-seqs") cfg.piggyback_max_decode_seqs = std::stoi(need_val("--piggyback-max-decode-seqs"));
        else if (a == "--prefill-chunk-size") cfg.prefill_chunk_size = std::stoi(need_val("--prefill-chunk-size"));
        else if (a == "--spec-burst-steps") cfg.spec_burst_steps = std::stoi(need_val("--spec-burst-steps"));
        else if (a == "--enable-dp4-ep4" || a == "--enable-dp-ep") cfg.enable_dp4_ep4 = true;
        else if (a == "--disable-dp4-ep4" || a == "--disable-dp-ep") cfg.enable_dp4_ep4 = false;
        else if (a == "--dp4-ep4-min-bs" || a == "--dp-ep-min-bs") cfg.dp4_ep4_min_bs = std::stoi(need_val(a.c_str()));
        else if (a == "--api-key") cfg.api_key = need_val("--api-key");
        else if (a == "--disable-speculative" || a == "--disable-dflash") cfg.enable_speculative = false;
        else if (a == "--adaptive-spec") cfg.adaptive_spec = true;
        else if (a == "--no-adaptive-spec") cfg.adaptive_spec = false;
        else if (a == "--spec-block-size") {
            std::string v = need_val("--spec-block-size");
            if (v == "auto" || v == "0") {
                cfg.spec_block_size = 0;
            } else {
                int bs = std::stoi(v);
                if (bs != 3 && bs != 4 && bs != 5 && bs != 6 && bs != 8 && bs != 16) {
                    std::fprintf(stderr, "Invalid --spec-block-size '%s' (expected auto|3|4|5|6|8|16)\n", v.c_str());
                    return 2;
                }
                cfg.spec_block_size = bs;
            }
        } else if (a == "--solo-m16-mode") {
            std::string v = need_val("--solo-m16-mode");
            if (v != "auto" && v != "off" && v != "direct16" && v != "chained16" && v != "tree16") {
                std::fprintf(stderr, "Invalid --solo-m16-mode '%s' (expected auto|off|direct16|chained16|tree16)\n", v.c_str());
                return 2;
            }
            cfg.model_options["solo_m16_mode"] = v;
        }
        else if (a == "--disable-multimodal") cfg.enable_multimodal = false;
        else if (a == "--disable-vision") cfg.enable_vision = false;
        else if (a == "--disable-audio") cfg.enable_audio = false;
        else if (a == "--lam-cache-dir" || a == "--cache-dir" || a == "--lam-cache") cfg.lam_cache_dir = need_val(a.c_str());
        else if (a == "--no-lam-direct") cfg.lam_o_direct = false;
        else if (a == "--lam-read-only") cfg.lam_write_on_miss = false;
        else if (a == "--log-stats-interval") cfg.log_stats_interval_s = std::stod(need_val("--log-stats-interval"));
        else if (a == "--disable-log-stats") cfg.log_stats_interval_s = 0.0;
        else if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 2;
        }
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

        laminar::LaminarScheduler scheduler(cfg, *model);
        scheduler.start();
        laminar::HttpServer server(cfg, *model, scheduler);
        g_server = &server;
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);

        server.run();
        g_server = nullptr;
        scheduler.stop();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[laminar] Fatal error: %s\n", e.what());
        return 1;
    }
}
