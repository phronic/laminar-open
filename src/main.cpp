// SPDX-License-Identifier: Apache-2.0
#include "laminar/core/config.hpp"
#include "laminar/core/scheduler.hpp"
#include "laminar/models/model_package.hpp"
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
        "  laminar serve --model-path <DIR> [options]\n\n"
        "Options:\n"
        "  --model-path <DIR>            Path to HF model directory (required)\n"
        "  --served-model-name <NAME>    Public model ID exposed in /v1/models\n"
        "  --kernel-dir <DIR>            Directory with compiled .so/.elf kernels (default: <exe_dir>/kernels)\n"
        "  --dflash-path <DIR>           Optional DFlash draft model path (default: <model>/dflash)\n"
        "  --audio-tokenizer-path <DIR>  Optional audio tokenizer path (default: <model>/audio_tokenizer)\n"
        "  --host <ADDR>                 Bind address (default: 0.0.0.0)\n"
        "  --port <PORT>                 TCP port (default: 8080)\n"
        "  --kv-pool-tokens <N>          Total KV token slots per GPU (default: 65536)\n"
        "  --kv-page-size <N>            KV block/page size for CPU offload (default: 16)\n"
        "  --cpu-kv-cache-mb <MB>        Overlapped shared CPU KV prefix cache in MiB (default: 4096, 0=off)\n"
        "  --hicache-write-policy <POL>  CPU offload policy: write_through | write_through_selective | write_back\n"
        "  --hicache-write-threshold <N> Hit-count threshold for selective offload (default: 2)\n"
        "  --state-pool-slots <N>        GPU state cache slots for hybrid recurrent models (default: 64)\n"
        "  --cpu-state-cache-mb <MB>     Overlapped CPU state cache in MiB (default: 512, 0=off)\n"
        "  --disable-prefix-cache        Disable GPU+CPU radix prefix caching\n"
        "  --max-seq-len <N>             Max sequence length (default: 32768)\n"
        "  --max-num-seqs <N>            Max concurrent sequences (default: 32)\n"
        "  --prefill-slice-layers <N>    Mode 2 layers per prefill slice while decode active (default: 2)\n"
        "  --mode2-chunk-size <N>        Mode 2 bulk prefill chunk size in tokens (default: 8192)\n"
        "  --mode2-concurrent-streams    Enable concurrent LOW-prio bulk + HIGH-prio express streams\n"
        "  --disable-piggyback           Disable chunked-prefill piggybacking onto active decode\n"
        "  --piggyback-max-tokens <N>    Max prefill tokens piggybacked onto decode step (default: 512)\n"
        "  --piggyback-max-decode-seqs <N> Max active decode seqs for piggybacking (default: 32)\n"
        "  --prefill-chunk-size <N>      Prefill chunk size in tokens (default: 16384)\n"
        "  --spec-burst-steps <N>        GPU AQL burst steps per dispatch (default: 4)\n"
        "  --disable-dflash              Disable DFlash speculative AQL burst\n"
        "  --disable-multimodal          Disable vision + audio encoders\n"
        "  --disable-vision              Disable vision encoder\n"
        "  --disable-audio               Disable audio encoder\n");
}

}  // namespace

int main(int argc, char** argv) {
    laminar::register_builtin_model_packages();

    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "models") {
        auto list = laminar::ModelRegistry::instance().list_packages();
        std::printf("Registered Laminar C++ model packages:");
        for (const auto& name : list) std::printf(" %s", name.c_str());
        std::printf("\n");
        return 0;
    }
    if (cmd != "serve") {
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
        else if (a == "--kernel-dir") cfg.kernel_dir = need_val("--kernel-dir");
        else if (a == "--dflash-path") cfg.dflash_path = need_val("--dflash-path");
        else if (a == "--audio-tokenizer-path") cfg.audio_tokenizer_path = need_val("--audio-tokenizer-path");
        else if (a == "--host") cfg.host = need_val("--host");
        else if (a == "--port") cfg.port = std::stoi(need_val("--port"));
        else if (a == "--kv-pool-tokens") cfg.kv_pool_tokens = std::stoi(need_val("--kv-pool-tokens"));
        else if (a == "--kv-page-size") cfg.kv_page_size = std::stoi(need_val("--kv-page-size"));
        else if (a == "--cpu-kv-cache-mb") cfg.cpu_kv_cache_mb = std::stoll(need_val("--cpu-kv-cache-mb"));
        else if (a == "--hicache-write-policy") cfg.hicache_write_policy = need_val("--hicache-write-policy");
        else if (a == "--hicache-write-threshold") cfg.hicache_write_through_threshold = std::stoi(need_val("--hicache-write-threshold"));
        else if (a == "--state-pool-slots") cfg.state_pool_slots = std::stoi(need_val("--state-pool-slots"));
        else if (a == "--cpu-state-cache-mb") cfg.cpu_state_cache_mb = std::stoll(need_val("--cpu-state-cache-mb"));
        else if (a == "--disable-prefix-cache") cfg.enable_prefix_cache = false;
        else if (a == "--max-seq-len") cfg.max_seq_len = std::stoi(need_val("--max-seq-len"));
        else if (a == "--max-num-seqs") cfg.max_num_seqs = std::stoi(need_val("--max-num-seqs"));
        else if (a == "--prefill-slice-layers") cfg.prefill_slice_layers = std::stoi(need_val("--prefill-slice-layers"));
        else if (a == "--mode2-chunk-size") cfg.mode2_prefill_chunk_size = std::stoi(need_val("--mode2-chunk-size"));
        else if (a == "--mode2-concurrent-streams") cfg.mode2_concurrent_streams = true;
        else if (a == "--disable-piggyback") cfg.enable_piggyback = false;
        else if (a == "--piggyback-max-tokens") cfg.piggyback_max_tokens = std::stoi(need_val("--piggyback-max-tokens"));
        else if (a == "--piggyback-max-decode-seqs") cfg.piggyback_max_decode_seqs = std::stoi(need_val("--piggyback-max-decode-seqs"));
        else if (a == "--prefill-chunk-size") cfg.prefill_chunk_size = std::stoi(need_val("--prefill-chunk-size"));
        else if (a == "--spec-burst-steps") cfg.spec_burst_steps = std::stoi(need_val("--spec-burst-steps"));
        else if (a == "--api-key") cfg.api_key = need_val("--api-key");
        else if (a == "--disable-dflash") cfg.enable_dflash = false;
        else if (a == "--disable-multimodal") cfg.enable_multimodal = false;
        else if (a == "--disable-vision") cfg.enable_vision = false;
        else if (a == "--disable-audio") cfg.enable_audio = false;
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

    try {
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
