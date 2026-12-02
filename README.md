# Laminar

**Bare-metal, zero-Python, GPU-resident LLM inference for AMD Instinct.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](https://isocpp.org/)
[![ROCm / HIP](https://img.shields.io/badge/ROCm-HIP_%2F_HSA_AQL-ED1C24.svg)](https://rocm.docs.amd.com/)
[![Models](https://img.shields.io/badge/Models-MiMo--V2.6_%7C_DeepSeek--V4.1-6B4FBB.svg)](#supported-models)

> **Stop burning half your step time in Python, PyTorch, ZMQ, and RCCL.**  
> Laminar is a single-process C++20/HIP/HSA inference engine that drives AMD MI300/MI325X hardware directly (hardware AQL packet queues, CU-masked spatial dual-queue concurrency, live TP ↔ DP+EP topology hot-switching, zero-D2H GPU sampling, and direct xGMI peer-to-peer megakernels) exposed through a drop-in OpenAI-compatible HTTP/SSE server.
>
> Built and optimized with **Phronic's all-in-one 3-component optimization platform**.
>
> **Different by construction:** an open engine and a managed control plane, built ground up AI first and human approved. We do not sell tokens. We remove the ops tax.

---

## Headline Performance (Measured on 4x AMD Instinct MI325X)

> **Benchmark Provenance:** All numbers below and in head-to-head comparisons are measured on **realistic multi-file source-code, technical prose, and ShareGPT/coding workloads** with distinct per-request prompts and cold prefix caches (`POST /flush_cache` / `--disable-prefix-cache`), never synthetic repeated-token loops. Speculative decode benchmarks report true wall-clock step latency, effective TPOT, aggregate throughput, and **per-request SSE inter-event gap percentiles (`p50 / p95 / p99 / max`)** under mixed sequence lengths and concurrent prefill shocks.

### MiMo-V2.6-Flash (FP8 / MXFP4 MoE + 5-Layer DFlash Speculative Decoding)

| Workload | Execution Mode | Step Latency | Effective TPOT | Aggregate Throughput |
| :--- | :--- | ---: | ---: | ---: |
| Solo `B=1` | Zero-Graph 4-GPU HSA/AQL Packet Switch (`M=8`) | **3.16–3.92 ms/step** | **0.52–0.63 ms/tok** | **1,575–1,910 tok/s** |
| Batched `B=2` | Zero-Graph 4-GPU HSA/AQL Multi-Program (`W=8, M=16`) | **5.19 ms/step** | **1.51 ms/tok** | **1,281–1,403 tok/s** |
| Batched `B=4` | Zero-Graph 4-GPU HSA/AQL Multi-Program (`W=4, M=16`) | **5.13 ms/step** | **1.83 ms/tok** | **2,111–2,291 tok/s** |
| Batched `B=8` | Zero-Graph 4-GPU HSA/AQL TP4 (`W=4, M=32`) | **8.70 ms/step** | **2.97 ms/tok** | **2,485–2,696 tok/s** |
| Batched `B=16–64` | Zero-Graph 4-GPU HSA/AQL TP4 (`M=64..512`, greedy + stochastic) | **11.2–18.1 ms/step** | **3.8–7.1 ms/tok** | **3,672–8,118 tok/s** |
| High-batch `B=128–256` | Live Hot-Switched Zero-Graph HSA/AQL DP4+EP4 (`M_global=512..2048`) | **22.0–28.3 ms/step** | **9.5–11.4 ms/tok** | **11.5K–22.5K tok/s** |
| Cold Prefill (`8K`) | FMHA v3 ASM + V17 MXFP4 MoE + AID AR | — | — | **54.9–55.3K tok/s** |

*Mixed Fast + Penalty `B=96`: **4,558 tok/s** (96/96, 0 stalls) via Anti-Poisoning Partitioning + DP4+EP4. 18K Mode 2 concurrent prefill caps max decode ITL at **15.2 ms** (4.1x lower than baseline). Auto-sized KV pool: ~2.13M tokens on 4x MI325X / ~2.54M tokens on 8x MI325X (up to 512 concurrent sequences on TP8/DP8+EP8).*

### DeepSeek-V4.1-Flash (40L Sparse Attn + MXFP4 MoE + Engram + 3-Stage DSpark)

| Workload | Execution Mode | Step Latency | Effective TPOT | Aggregate Throughput |
| :--- | :--- | ---: | ---: | ---: |
| Solo `B=1` (`<=512` ctx, code / prose) | Zero-Graph 4-GPU HSA/AQL Multi-Step Burst | **4.62–4.64 ms/step** | **0.89–1.87 ms/tok** | **536–1,122 tok/s** |
| Solo `B=1` (1K code/long) | Zero-Graph 4-GPU HSA/AQL Multi-Step Burst | **4.86 ms/step** | **1.56 ms/tok** | **640 tok/s** |
| Batched `B=4` (prose / code) | Zero-Graph 4-GPU HSA/AQL + Shadow Streaming | **7.18–7.59 ms/step** | **1.41–2.47 ms/tok** | **1,620–2,828 tok/s** |
| Batched `B=8` (prose / code) | Zero-Graph 4-GPU HSA/AQL + Shadow Streaming | **10.46–10.50 ms/step** | **1.92–3.65 ms/tok** | **2,189–4,172 tok/s** |
| Cold Prefill (`3.5K–7K`) | Single-Sweep BM=64 MXFP4 MoE + 1-Launch xGMI AR | **244–502 ms/req** | — | **14.8K tok/s** (~66K tok/s MoE) |

### Long-Context Scaling, NIAH Recall & Smoothness (8K → 126K on 4x MI325X)

Measured end-to-end on realistic multi-file C++20/HIP codebase archives (`--max-seq-len 131072 --kv-pool-tokens 0`, cold cache via `POST /flush_cache` before every prefill). Auto-sized KV pools hold **262,016 tokens** on DeepSeek-V4.1 (`KVLayout.V4`) and **2,306,048 tokens** on MiMo-V2.6 (`FP8` + decoupled SWA ring).

| Context Length | **DeepSeek-V4.1** NIAH | **DeepSeek-V4.1** Cold Prefill | **DeepSeek-V4.1** Decode (256t) / Max SSE Gap | **MiMo-V2.6** NIAH | **MiMo-V2.6** Cold Prefill | **MiMo-V2.6** Decode (256t) / Max SSE Gap |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: |
| `8K` (`50%` depth) | **PASS** | `610 ms` (**13.5K** tok/s) | **631 tok/s** / `19.98 ms` | **PASS** | `159 ms` (**52.0K** tok/s) | **830 tok/s** / `14.73 ms` |
| `16K` (`25%` depth) | **PASS** | `1,235 ms` (**13.3K** tok/s) | **627 tok/s** / `20.27 ms` | **PASS** | `305 ms` (**54.1K** tok/s) | **1,019 tok/s** / `15.44 ms` |
| `32K` (`70%` depth) | **PASS** | `2,600 ms` (**12.6K** tok/s) | **652 tok/s** / `20.23 ms` | **PASS** | `634 ms` (**51.8K** tok/s) | **956 tok/s** / `16.03 ms` |
| `64K` (`40%` depth) | **PASS** | `5,519 ms` (**11.9K** tok/s) | **654 tok/s** / `20.62 ms` | **PASS** | `1,425 ms` (**46.1K** tok/s) | **818 tok/s** / `16.82 ms` |
| `96K` (`80%` depth) | **PASS** | `8,710 ms` (**11.3K** tok/s) | **645 tok/s** / `20.81 ms` | **PASS** | `2,364 ms` (**41.6K** tok/s) | **846 tok/s** / `16.94 ms` |
| `126K` (`5–15%` depth) | **PASS** | `11,482 ms` (**11.0K** tok/s) | **602 tok/s** / `21.02 ms` | **PASS** | `3,230 ms` (**39.0K** tok/s) | **1,067 tok/s** / `16.99 ms` |

*Additional long-context correctness verified live on DeepSeek-V4.1 zero-graph AQL:* **64K 3-needle (`10%/50%/90%`) + XGrammar `json_schema`** (`PASS`), **32K stochastic (`temp=0.7`) + `logprobs`** (`PASS`), **18K odd & even radix branch divergence** validating C2 odd-token pair keying (`PASS`, cached TTFT drops `1,351 ms → 40 ms`), and **16,362 → 16,762 token live decode crossing the RAD candidate threshold** (`PASS`, `677 tok/s`, max SSE gap `20.14 ms`).

### Mixed-Batch Sequence-Length Smoothness & Prefill-Shock Stuttering (4x MI325X)

Real production batches mix short and long contexts simultaneously while massive cold prompts arrive mid-stream. Below are live measurements across both engines on distinct multi-file C++20/HIP prompts (`512` to `126K` tokens):

| Scenario (Realistic Multi-File Code Prompts) | Active KV | Steady Agg. / E2E Throughput | SSE Gap `p50` | SSE Gap `p95` | SSE Gap `p99` | SSE Gap `max` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **DeepSeek-V4.1** Homogeneous `B=4` (`~532` tok each) | 2K | **1,666 tok/s** | 16.92 ms | 33.13 ms | 33.77 ms | **33.88 ms** |
| **DeepSeek-V4.1** Mixed-Length `B=4` (`147 / 1K / 4K / 8K`, 56x skew) | 13K | **1,505 tok/s** (90.3%) | 17.26 ms | 26.54 ms | 34.83 ms | **35.31 ms** |
| **DeepSeek-V4.1** Mixed-Length `B=4` (`628 / 8K / 32K / 64K`, 104x skew) | 107K | **1,249 tok/s** e2e | 17.83 ms | 36.28 ms | 37.34 ms | **37.39 ms** |
| **DeepSeek-V4.1** Homogeneous Long `B=4` (`60K` tok each) | **240K** | **1,182 tok/s** e2e | 18.38 ms | 37.69 ms | 38.04 ms | **38.09 ms** |
| **DeepSeek-V4.1** Mixed-Length `B=8` (`147..8,212` tok, 8 lengths) | 23K | **2,020 tok/s** (94.8%) | 25.23 ms | 50.49 ms | 51.01 ms | **52.28 ms** |
| **DeepSeek-V4.1** Homogeneous Long `B=8` (`16K` tok each) | **128K** | **1,801 tok/s** e2e | 25.88 ms | 51.95 ms | 53.24 ms | **53.52 ms** |
| **DeepSeek-V4.1** `B=4` Decoders Hit by Cold `4K` + `8K` Prefill Shocks | — | 4K `364 ms` / 8K `715 ms` TTFT | 16.72 ms | 107.08 ms | 116.56 ms | **147.24 ms** (`0` >150 ms) |
| **DeepSeek-V4.1** `B=4` Decoders Hit by Cold `32K` / `64K` Prefill Shock | — | 32K `2.9 s` / 64K `6.1 s` TTFT | 117.0 ms | 155.0 ms | 159.7 ms | **217.6–220.5 ms** (`0` >250 ms) |
| **DeepSeek-V4.1** Anti-Poisoning: Fast `B=4` During Penalty+Logprobs+XGrammar | — | **1,255 tok/s** (fast lane) | 16.79 ms | 45.79 ms | 61.52 ms | **134.70 ms** |
| **MiMo-V2.6** Mixed-Length `B=4` (`562 / 8K / 32K / 64K`, 117x skew) | 107K | **1,674 tok/s** e2e | 11.68 ms | 12.21 ms | 23.77 ms | **24.12 ms** |
| **MiMo-V2.6** Homogeneous Long `B=4` (`64K` tok each) | **256K** | **1,611 tok/s** e2e | 12.17 ms | 12.54 ms | 24.27 ms | **24.82 ms** |
| **MiMo-V2.6** Homogeneous Long `B=8` (`32K` tok each) | **256K** | **2,009 tok/s** e2e | 18.63 ms | 19.30 ms | 38.03 ms | **38.21 ms** |
| **MiMo-V2.6** `B=4` Decoders Hit by Cold `64K` Prefill Shock | — | 64K `2.70 s` TTFT (24.3K t/s) | 12.81 ms | 20.79 ms | 21.98 ms | **46.99 ms** (`0` >50 ms) |
| **MiMo-V2.6** `B=4` Decoders Hit by Cold `126K` Prefill Shock | — | 126K `6.14 s` TTFT (20.5K t/s) | 12.63 ms | 28.06 ms | 45.05 ms | **67.97 ms** (`0` >100 ms) |

*Reading the long-context & smoothness numbers honestly:*
- **Near-flat decode speed from `8K` to `126K`**: DeepSeek-V4.1's dual-cache sparse attention + RAD FP4 indexer keeps solo decode at **602–654 tok/s** all the way from `8K` to `126K` (`max` SSE gap `20.0–21.0 ms`), and MiMo-V2.6's FP8 KV + decoupled SWA-128 ring sustains **818–1,067 tok/s** through `126K` (`max` SSE gap `14.7–17.0 ms`).
- **100x+ mixed-length batches do not stutter**: mixing `~560`-token and `65.6K`-token requests in the same `B=4` batch holds `max` steady SSE gaps at **37.4 ms** on DeepSeek-V4.1 and **24.1 ms** on MiMo-V2.6; full `240K–256K` active KV batches stay locked at **38.1 ms** (`B=4x60K`, DeepSeek-V4.1) and **24.8–38.2 ms** (`B=4x64K` / `B=8x32K`, MiMo-V2.6).
- **64K–126K prefill shocks stay strictly bounded**: when a cold `64K` or `126K` prompt slams into 4 active streaming users, cooperative layer-slicing interleaves decode bursts continuously—capping worst-case decoder pause at **47 ms** (`64K`) and **68 ms** (`126K`, `0` pauses `>100 ms`) on MiMo-V2.6, and **218–220 ms** (`32K`/`64K`, `0` pauses `>250 ms`) on DeepSeek-V4.1 instead of freezing streams for 3–6 seconds.

---

## Why "Laminar"? Smoothness Under Load

Most LLM servers look fast in an empty benchmark and turn turbulent the moment real production traffic arrives: one 64K prompt freezes every streaming user for 20 seconds; one user with `json_schema` or `frequency_penalty` tanks batch throughput by 5x; crossing from 16 to 128 users hits a wall because your parallelism topology was hardcoded at launch.

Laminar is engineered from the metal up for **flat, predictable, laminar token flow under chaotic mixed load**:

- **Startup Hardware Auto-Profiling & Spatial Dual-Queue**: On MiMo-V2, startup (~1.2 s) probes physical XCCs, AID clusters, per-XCC xGMI latency/BW, and a real **3-axis contention matrix** (Compute, HBM+MALL, xGMI) to pick verified disjoint Uniform-XCC CU masks (`280+24` and `224+80` CUs on MI325X) and dynamically switch between spatial overlap, GPU phase-gating, and zero-save layer-sliced full-chip interleaving.
- **Zero-HIP-Graph Multi-Step HSA/AQL Execution**: Across **both DeepSeek-V4.1 and MiMo-V2.6**, Laminar never calls `hipGraphInstantiate` or `hipGraphLaunch` anywhere in the codebase. Hardware HSA AQL ring queues drive multi-step speculative verify → accept → KV/Engram update → draft bursts directly on GPU, overlapped with 1-step-ahead CPU SSE shadow streaming.
- **Unified Dual-Tier KV, Decoupled SWA Rings & Tandem Hybrid State Cache**: Combines a GPU L1 + pinned Host L2 radix prefix tree (with selective write-through/write-back HiCache and zero-stall per-layer H2D overlap), O(1) circular SWA rings, and a Copy-on-Write tandem state manager for hybrid recurrent/SSM/linear-attention architectures.
- **Live Dual-Topology TP ↔ DP+EP Hot-Switch**: On MiMo-V2, one live server runs TP4/TP8 at low concurrency for sub-5 ms steps and seamlessly hot-switches per-batch to DP4+EP4 / DP8+EP8 at high concurrency (`--dp-ep-min-bs`, default `65`) using P2P KV watermarks and online **MoE Expert-Affinity Weaving**.
- **Anti-Poisoning Decode Partitioning & Zero-D2H GPU Logit Transforms**: Isolates penalized/logprobs/XGrammar requests from fast GPU-resident batches and applies bitmasks, penalties, `logit_bias`, `min_tokens`, and exact full-vocab LSE directly on sharded VRAM logits (**5.3x faster `logprobs`**, **7.1x faster penalties**, **1.55x faster unique JSON schemas**).
- **100 Hz Coalesced SSE Streaming**: Adaptive delta coalescing delivers jitter-free token streams (`<=100 events/s` ceiling, `0 events/s` idle, immediate first token and immediate flush on finish) with multi-token stop-string holdback so partial stop prefixes never leak.

---

## Deep Dive: Core Subsystems

### 1. Zero-HIP-Graph HSA/AQL Packet Engine (DeepSeek-V4.1 & MiMo-V2.6)

Laminar has **zero `hipGraphInstantiate` / `hipGraphLaunch` / `hipGraphExec_t` anywhere in `src/` or `include/`**. Instead of launching hundreds of HIP kernels per token through the host driver — or paying HIP graph instantiation, replay, and bucket-capture penalties — Laminar executes decode, verify, and speculative draft bursts directly on hardware **HSA AQL dispatch queues**:

- **DeepSeek-V4.1 Pure Zero-Capture AQL Engine (`dsv41_aql_runtime.hpp`, `aql_dsv41_4gpu.hip`)**:
  - **Zero `hipStreamBeginCapture`, Zero `hipGraph_t`, Zero Warmup Pass**: Every single TP4 decode/verify/commit-KV/draft/burst program is assembled directly in C++ from 8 extracted HSACO `.elf` code objects (**111 kernel descriptors**: `aux_fused`, `compress_index`, `fp8_block32`, `mxfp4_moe`, `sparse_attn`, `tv_w8a16`, `markov_draft`, plus `dsv41_aql_switch.elf` containing **7 GPU-resident glue kernels**), compiled into HBM3e kernarg slabs in `<0.2 ms` per `(B, lmax_c1, lmax_c2)` bucket, and ready on the very first step.
  - **Direct ELF Watchdog Binding & AMDGPU Cov5 Kernargs**: Resolves the host-pinned `tile_guard` record directly into every loaded HSA executable (`_ZN10tile_guard5g_recE`) so hardware synchronization watchdogs remain active under raw AQL dispatch, and stamps exact compiler-verified `Cov5HiddenArgs` offsets into every kernarg slot.
  - **On-GPU Multi-Step Bursts (`1..8` steps) + GPU Engram Hashing**: A single doorbell ring per GPU fires up to `8` speculative verify → greedy accept → DSpark KV commit → GPU-resident Engram n-gram hashing → 3-stage DSpark + Markov rank-256 draft cycles with zero host sync between steps, overlapped with 1-step-ahead CPU SSE shadow streaming.
  - **Per-Packet Fence Elision & `barrier=0` Overlap**: Explicit `AGENT` vs `NONE` HSA L2 acquire/release scopes and `barrier=0` overlap across independent glue/projection ops (`build_swa_idx` ∥ `compute_engram_hashes` ∥ `main_proj`) bring solo 40L+Engram+DSpark latency down to **4.62 ms/step** (faster than HIP graphs on every batch size).
- **MiMo-V2.6 Unlimited-Batch Zero-Graph HSA/AQL Engine (`aql_full_mimo_4gpu.hip`)**:
  - **100% HSA/AQL Across ALL Batch Sizes (`B=1..256+`, TP4/TP8 + DP4+EP4 / DP8+EP8)**: Covers solo `B=1` (`M=8` / `direct16` / `chained16`), interactive TP4 `B=1..64` (`FullChip`, `SpatialExpress`, `SpatialExpressWide`, greedy & stochastic), high-batch DP4+EP4 `B=65..256+` (greedy & stochastic), and slow-path grammar/penalty/logprobs verify & post-prefill draft with zero HIP graph execution.
  - **Two-Tier Compilation Strategy**:
    1. **Direct Zero-Capture AQL (`B=1` solo & `B=1..4, M<=16` greedy)**: Directly assembles pre-extracted HSACO `.elf` descriptors (**61 active descriptors** + **7 batched GPU glue kernels**) into pre-allocated HBM3e kernarg slabs at startup across `FullChip`, `SpatialExpress`, and `SpatialExpressWide` queues — zero stream capture, `barrier=0` overlap, fused `df_norm` + INT8 draft head (`5.07–5.13 ms/step` at `B=4 W=4`, **+5–18.5% faster than HIP graphs**).
    2. **Universal Stream-to-AQL Lowering Compiler (`full4g_prog_lower_graph`) for Unlimited-Batch `M>16`, Stochastic, and DP4+EP4 (`B=1..256+`)**: Because larger batches call dynamic `hipBLASLt`/`rocBLAS` FP8 & BF16 Tensile GEMMs, Laminar captures the sequence once into a transient `hipGraph_t` **strictly as an inspectable launch IR**, resolves every kernel object, LDS/scratch requirement, and AMDGPU ELF MsgPack `.note` kernarg/cov5 layout via official `hsa_ven_amd_loader` (using `dladdr` `.so`-base matching so identical `.kd` names shared between `liblaminar_tp4_moe.so` and `liblaminar_ep4_moe.so` always bind to the exact module), packs variable-stride 64B-aligned kernargs into HBM3e, and **immediately destroys `hipGraph_t` without ever calling `hipGraphInstantiate` or `hipGraphLaunch`**.
  - **Zero-Copy Host-Coherent Mapped Outputs**: Both direct and lowered MiMo-V2 AQL programs write `ring_acc_lens`, `ring_tokens`, `final_drafts`, `ep_hist`, `hot_mask`, and per-rank `step_zero` directly into `hipHostMallocMapped | hipHostMallocCoherent` host memory, eliminating all per-burst D2H `hipMemcpyAsync` copies and skipping steady-state H2D stream syncs when resident batch metadata is unchanged.
  - Matches or beats baseline HIP graphs end-to-end across all batch sizes on 4x MI325X (`B=4` **+18.5%**, `B=32` **+3.3%**, `B=256` **+6.0%** at fixed `W=4`, up to **17.6K e2e / 18.4K steady tok/s** on 256-token `B=256` completions) while capping concurrent `8K` prefill shocks at **33.0 ms** (`B=4+8K`) and **46.7 ms** (`B=16+8K`, `0` pauses `>50 ms`).

#### How DeepSeek-V4.1 and MiMo-V2.6 Execution Differ Today

Both packages share Laminar's zero-HIP-graph scheduler, radix KV tree, GPU logit transforms, XGrammar engine, and OpenAI HTTP/SSE server, while differing intentionally in hardware coverage and runtime features:

| Capability / Runtime Detail | **MiMo-V2.6 (`mimo_v2`)** | **DeepSeek-V4.1 (`deepseek_v41`)** |
| :--- | :--- | :--- |
| **HIP Graph Execution (`hipGraphInstantiate`/`Launch`)** | **None (0)** | **None (0)** |
| **AQL Build Path** | Direct zero-capture AQL for `B=1` & `B=1..4` (`M<=16` greedy); transient Stream-to-AQL lowering (`full4g_prog_lower_graph`) for `M>16`, stochastic, DP4+EP4, and slow-path verify/draft | **100% direct zero-capture AQL** on TP4 (`B=1..8`, `M<=48`, all owned HSACO kernels, zero `hipStreamBeginCapture` anywhere) |
| **AQL Multi-Step Bursts** | `1..4` steps on **both greedy and stochastic** (`B=1..64` TP4 + `B=65..256+` DP4+EP4) with zero-copy mapped host ring outputs | `1..8` steps on **TP4 greedy** (`B=1..8`, `M<=48`, pinned D2H at burst end); stochastic uses single-step AQL target/draft + sharded accept |
| **TP8 Execution Path** | Full TP8 + DP8+EP8 AQL switch (`liblaminar_aql_switch_tp8.so`) | TP8 executes eager multi-threaded HIP launches (AQL switch is currently 4-GPU TP4) |
| **High-Batch Scaling (`B>8`)** | Full TP4 AQL up to `B=64` + live **DP4+EP4 / DP8+EP8 hot-switch** (`B=65..256+`, up to `512` on 8 GPU) + Expert-Affinity Weaving | TP4 AQL chunks decode batches into `B<=8` (`M<=48`) waves (`max_batch_size=64`); no DP+EP hot-switch |
| **Concurrent Prefill Isolation** | Hardware CU-mask **Spatial Dual-Queue** (`280+24` / `224+80` CUs) + GPU phase gating + layer-sliced prefill + 1K piggyback | Cooperative full-chip **layer-sliced prefill** (14-layer slices); no CU-mask spatial dual-queue or piggyback |
| **Startup Hardware Autoprofiler & `hipBLASLt` Autotune** | Runs `run_startup_hw_autoprofile()` + warms/caches `hipBLASLt` plans | Skips spatial autoprofiler and disables per-`M` `hipBLASLt` top-16 autotuning (uses fast heuristic `[0]`) |
| **KV Cache, HiCache & `.lam` Pre-Pack** | Decoupled O(1) SWA-128 circular rings, Host L2 HiCache layer-wise H2D/D2H backend, and `.lam` O_DIRECT pre-packed arenas | `KVLayout.V4` SWA + C1/C2 + FP4 RAD pages, zero-copy pinned CPU Engram tables (`~197 GB`), direct safetensors streaming (no `.lam` or L2 KV backend yet) |
| **Hardware Watchdog (`tile_guard`)** | Kernel-internal bounded wait | Explicit host-pinned `tile_guard` bound into every loaded HSA executable and checked after every AQL wait |

### 2. Startup Hardware Auto-Profiling & Spatial Dual-Queue (`hw_profiler.hpp`, `execution_contract.hpp`)

Hardcoding GPU masks or scheduling heuristics breaks the moment topology, XCD layout, or ROCm KFD bit numbering changes. On launch, `laminar_hw_autoprofile()` measures the exact machine underneath it:

- **Physical XCC / AID & xGMI Topology Discovery**: Uses `s_getreg_b32 hwreg(20, 0, 4)` and `s_memrealtime` probes across all GPUs to count physical XCCs (e.g., 8 XCDs / 304 CUs on MI325X), measure the full `[src_gpu][dst_gpu][xcc]` xGMI latency (`ns`) and bandwidth (`GB/s`) matrices, cluster XCCs into physical AIDs by latency-vector similarity, and populate `fast_lat_xcc`, `fast_bw_xcc`, and AID-localized `xcc_peer_map` tables for collectives.
- **ROCm KFD Uniform-XCC CU-Mask Synthesis & Verification**: On ROCm 7.2 multi-XCD `gfx942`, KFD maps CU bit `k * num_xccs + xcc` to physical `xcc` and silently reverts any XCC with 0 enabled bits back to all 38 CUs. Laminar constructs **Uniform-XCC** per-GPU disjoint masks via `hipExtStreamCreateWithCUMask`:
  - **Primary Split (`280 + 24` CUs = `35x8` Decode + `3x8` Bulk)**: Keeps `>=276` CUs on Decode for 1-wave `moear_qkv_swa` / `xgpu_o` co-residency and exact 2.00-wave fit (`0` 3rd-wave spill) on 560-WG persistent layers.
  - **Wide Split (`224 + 80` CUs = `28x8` Decode + `10x8` Bulk)**: Used for batched `B=16..32` spatial overlap where `M>64` GEMMs benefit from wider bulk throughput.
  - Every candidate split is verified empirically across all GPUs to confirm strictly disjoint active CU sets (`probe_spatial_cu_occupancy`).
- **Empirical 3-Axis Contention Matrix & Closed-Loop `DualQueueController`**: Rather than benchmarking synthetic ALU kernels, startup probes three production interference axes on GPU 0/1:
  1. **Compute (`compute_dec_ovh`)**: HBM-streaming Decode vs Compute-heavy Bulk (FMHA/GEMM).
  2. **HBM + MALL (`hbm_dec_ovh`, `hbm_nt_dec_ovh`)**: 16 MiB MALL-hot + 32 MiB streaming Decode vs 128 MiB Cached and Non-Temporal (NT) Bulk MoE — empirically testing whether NT/MALL-bypass helps (`nt_bypass_helps_mall`).
  3. **xGMI (`xgmi_dec_ovh`)**: 1-hop xGMI latency Decode vs 32 MiB Bulk xGMI push.
  - The rolling `DualQueueController` consumes this matrix to pick `SpatialUngated`, `SpatialPhaseSplit` (compute-only Phase A async on Bulk CUs ∥ Decode, Phase B on FullChip), `SpatialPhaseGated` / `SpatialWidePhaseGated` (hardware `decode_gate_set` + `bulk_phase_gate_wait` before MoE/AR + NT-yield MoE), or zero-save `CooperativeFullChip` layer-slicing whenever hardware exhibits an HBM (`>1.15x`) or xGMI (`>1.80x`) contention cliff — with separate solo/batch EMAs, hysteresis, and periodic re-probing.
  - Startup also warms and caches `hipBLASLt` GEMM algorithms per rank across key prefill/decode `M` buckets (`gpu_runtime.cpp`).

### 3. KV Cache & Hybrid State Architecture (`kv_cache.hpp`, `kv_cache.cpp`)

Laminar treats KV caching and recurrent/SSM state caching as first-class, model-agnostic engine primitives designed for zero-copy prefix reuse and multi-tier memory safety:

- **Unified Dual-Tier Radix KV Tree (GPU L1 + Pinned Host L2 HiCache)**:
  - Every `RadixNode` in `PagedKVCacheManager` tracks both GPU L1 `device_slots` and optional pinned Host L2 `host_slots`, with independent `device_lock_ref` / `host_lock_ref` refcounts, `hit_count`, and pending DMA IDs (`write_through_pending_id`, `load_back_pending_id`).
  - **Zero duplicate host hash table**: GPU demotion frees `device_slots` while retaining `host_slots` (converting a D-leaf to an H-leaf in place), so future requests walk seamlessly from L1 into L2 and share promoted GPU slots immediately. Slot `0` is permanently reserved as zeroed padding; per-request `cache_salt` isolates tenants inside the same radix tree; `POST /flush_cache` evicts unlocked L1+L2 entries safely without disturbing active requests.
- **HiCache Offload Policies (`--cpu-kv-cache-mb`, `--hicache-write-policy`)**:
  - `write_through_selective` *(default)*: Tracks `hit_count` per radix node and triggers ancestor-first async D2H backup only once `hit_count >= 2` (`--hicache-write-through-threshold`), eliminating PCIe bandwidth waste on one-shot prompts.
  - `write_through`: Immediately offloads every committed prefix node asynchronously on the dedicated D2H DMA stream.
  - `write_back`: Defers D2H backup until GPU eviction pressure hits a D-leaf, demoting D-leaf → H-leaf, paired with two-pass duplicate host-copy reclamation before evicting host-only H-leaves.
- **Event-Driven Zero-Stall Layer-Wise H2D Overlap (`LayerTransferHandle`)**:
  - Non-blocking `check_hicache_events()` polls D2H/H2D completion fences once per scheduler step (zero background polling threads). On Host L2 hit, `submit_h2d_layerwise_async()` returns a 3-slot ring `LayerTransferHandle` so layer `L` attention waits only on layer `L`'s DMA event while layers `L+1..N-1` stream over PCIe in parallel with GPU compute.
- **Decoupled SWA Circular Ring Pool (`--swa-ring-pool`, `--swa-ring-stride 256`)**:
  - Sliding-window attention layers (e.g., MiMo-V2.6's 39 SWA-128 layers) allocate fixed O(1) per-request circular rings (`stride >= W + 32`) decoupled from the full-attention paged pool, with Copy-on-Write ring fork isolation on prefix hits and automatic out-of-window slot reclamation (`trim_expired_swa_slots()`) for pure-SWA models.
- **Tandem Recurrent / Hybrid State Cache (`TandemStateCacheManager`)**:
  - Runs in lockstep with `PagedKVCacheManager` for hybrid attention + recurrent/linear models (Mamba/SSM, DeltaNet/KDA, RWKV, Linear Attention): maintains non-truncatable Markov state checkpoints at page-aligned strides (`checkpoint_stride=64`) across GPU (`--state-pool-slots`) and pinned Host RAM (`--cpu-state-cache-mb`), performs GPU Copy-on-Write state forks on prefix hits, offloads checkpoints asynchronously via the same HiCache policies, and negotiates the exact deepest joint resumable prefix `P_joint <= min(P_kv_l1_l2, P_state)` at admission.
- **Architecture-Specialized Physical KV Layouts**:
  - **MiMo-V2.6**: Hybrid 9 Full-Attn + 39 SWA-128 (circular ring) + 5 DFlash draft KV slabs in FP8 E4M3FNUZ (`--kv-cache-dtype fp8`) or BF16, with `--kv-pool-tokens 0` auto-sizing from post-weight free VRAM (~2.13M tokens on 4x MI325X / ~2.54M on 8x MI325X) and P2P xGMI head gather/scatter for live TP ↔ DP+EP hot-switching.
  - **DeepSeek-V4.1**: Dual-cache **`KVLayout.V4`** block-split pages (`64` tokens/page, `37,440 B/page`: 448 FP8 E4M3FNUZ dims + 64 BF16 RoPE dims + 7 UE8M0 scales per token) spanning 40 SWA-128 layers, 4 compressed ratio-1/ratio-2 KV source layers (`L2/L8/L14/L20`), FP4 E2M1 RAD index-K pages (`64B` E2M1 + `4B` UE8M0/token), 3-stage DSpark SWA KV caches, and per-request `C2` ring-buffered pooling state (`C2_RING_SIZE=16`), keying C2 pair slots by their closing odd token so diverging radix branches sharing an even token never collide.

---

## Laminar vs. vLLM vs. SGLang

| Dimension | **Laminar** | **SGLang** | **vLLM** |
| :--- | :--- | :--- | :--- |
| **Runtime Stack** | Single-process **C++20 + HIP + HSA** (zero Python, zero PyTorch, zero GIL, zero ZMQ IPC) | Multi-process Python + PyTorch + ZMQ + RCCL/NCCL | Multi-process Python + PyTorch + Ray/MP + RCCL/NCCL |
| **Host Dispatch Tax** | **Near-zero**: zero-graph GPU-resident HSA AQL packet bursts across both MiMo-V2 and DeepSeek-V4.1 | Per-step Python scheduler + PyTorch/graph dispatch loop | Per-step Python scheduler + PyTorch/graph dispatch loop |
| **Hardware Auto-Profiling** | **~85 ms startup XCC/AID/xGMI + 3-axis contention profiler** (`hw_profiler.hpp`) + closed-loop `DualQueueController` | Static flags / manual tuning | Static flags / manual tuning |
| **Prefill / Decode Isolation on Same GPUs** | **Hardware CU-mask Spatial Dual-Queue** + GPU phase gating + layer-sliced prefill + 1K piggyback | Time-sliced chunked prefill (or separate-GPU P/D disaggregation) | Time-sliced chunked prefill (or separate-GPU P/D disaggregation) |
| **KV & Hybrid State Engine** | **Unified L1+L2 Radix HiCache** + layer-wise H2D overlap + O(1) SWA rings + **Tandem COW State Cache** | RadixAttention + HiCache | PagedAttention + APC |
| **TP ↔ DP+EP Parallelism** | **Live per-batch hot-switch** in one server + online Expert-Affinity Weaving | Static at server launch | Static at server launch |
| **Collectives** | Raw xGMI P2P push/reduce-scatter/all-gather kernels (1-launch, 0 RCCL launch overhead) | RCCL + custom all-reduce | RCCL + custom all-reduce |
| **Logit Transforms & Sampling** | **Zero-D2H sharded GPU** penalties/bias/XGrammar/exact-LSE + anti-poisoning batch isolation | Full-vocab gather / Python-side processors | Full-vocab gather / Python-side processors |
| **Weight Startup** | Pre-packed 4 KiB-aligned `.lam` O_DIRECT arenas + zero-copy pinned Engram tables | Safetensors load + Python online repacking | Safetensors load + Python online repacking |
| **Monitoring Drop-In** | Native `/metrics` exposing **48+ SGLang-compatible `sglang:*`** + `laminar_*` Prometheus metrics | Native `sglang:*` Prometheus metrics | Native `vllm:*` Prometheus metrics |
| **Best Fit** | **Maximum speed & tail-latency smoothness** for flagship MoE/multimodal models on AMD Instinct | Broad PyTorch model support + structured workflows | Broadest HF model zoo, LoRA, multi-node clusters |

*Honest tradeoff:* vLLM and SGLang win on model-zoo breadth (hundreds of HuggingFace architectures out of the box, LoRA hot-swapping, multi-node clusters). Laminar is built for operators running flagship models on AMD Instinct who want every last drop of HBM3e bandwidth, xGMI throughput, and silky-smooth P99 latency under real concurrent load.

---

## Not another inference optimization startup

Most inference optimization companies are organized around one claim: a faster kernel. The claim can be true and still be a point solution. It leaves the expensive parts untouched. A runtime you cannot inspect. Deployments nobody can roll back. A fleet nobody can explain at 3am. A benchmark that does not survive real traffic.

| The pattern | What we build instead |
| :--- | :--- |
| A faster layer on the Python stack | Remove the stack |
| A tuning wizard bolted onto someone else's server | Operate the fleet that produces the number |
| A benchmark that does not survive real traffic | Goodput at SLO, with the scorecard attached |
| A demo with a support contract | A pipeline that re-derives the numbers |

Engine, router, fleet control, releases, verification, tuning and repair are built here, first party, versioned together. That is what full pipeline means: no layer we cannot open, test, reproduce or roll back.

### Where we come from

Our background is game engines and inference engines. Both are the same problem wearing different clothes: a fixed budget per step, a device that must never wait on the host, and a tail that decides whether the thing feels alive.

| What a game engine taught us | Where it shows up in Laminar |
| :--- | :--- |
| The frame budget is sacred, average FPS is vanity | Goodput at SLO and P99, not peak tokens per second |
| Never allocate or lock in the hot loop | Zero-CPU HSA/AQL packet bursts, multi-step decode entirely on GPU |
| Record command buffers, do not make a driver call per draw | Verify, accept, commit and draft as one pre-built AQL packet program with one doorbell ring |
| Run async compute on disjoint queues | CU-mask spatial dual-queue: prefill and decode physically concurrent on the same GPUs |
| Keep the pipeline resident | TP4/TP8 persistent megakernels instead of a launch per layer |
| Specialize the shader, measure the variant | Architecture-keyed kernel and GEMM databases, chosen from profiles |
| Profile, do not guess | Startup autoprofiling, scorecards pinned to commit, model revision and topology |

That is why the restrictions and goals in AIO are not generic SRE policy. They are written by people who have debugged GPU hangs at frame boundaries and know which simplifications are safe at 3am.

### The philosophy

**Cost is a property of the system, not a benchmark.** A kernel win that still needs a Python scheduler and a collective launch per step gives most of its gain back under load. We remove the host tax structurally, then earn the rest at the metal.

**Smoothness is the product.** Peak tokens per second on an empty server is marketing. P99 under a 128K prompt, a prefill storm and a `json_schema` request at the same time is the service. Laminar is tuned for the second.

**Open is a design constraint, not a license choice.** Apache-2.0 is not a community gesture. It is how a customer verifies that we are not the only people who can run their stack, and how they leave if we stop being worth the retainer.

**Nothing consequential ships without a gate.** An optimization is a hypothesis until `.aio-verify` says otherwise. A baseline is promoted only after a reproducible scorecard, and every change can be rolled back in one click.

**We sell operations, not tokens.** We do not host inference and we do not mark up tokens. We make the GPUs you already own cheap to operate. Our revenue is tied to GPUs under management, not to your spend per token, so our incentive is your cost per token.

**An engine is a snapshot. The pipeline is the asset.** Every hand-tuned number belongs to one GPU, one model revision and one compiler. Change any of them and the number is stale. A tuned engine without a pipeline to re-derive it is a demo with a support contract.

### The pipeline is not a wrapper

| Layer | What we built | Why it matters |
| :--- | :--- | :--- |
| **Engine** | Laminar, C++20/HIP/HSA, zero Python runtime | You can read the thing that serves you |
| **Router** | OpenAI compatible, prefix aware, priority classes, mid stream recovery | Drop in with a base URL, not a rewrite |
| **Fleet** | One command enrollment, outbound only nodes, draining, preemption | No inbound ports on GPU hosts |
| **Releases** | Content addressed artifacts, canary, blue/green, one click rollback | Shipping is not a gamble |
| **Verification** | `.aio-verify` per component, golden outputs, A/B with noise floor | Claims come with a reproducible scorecard |
| **Tuning** | Bayesian search and successive halving on real GPUs, spare capacity | Optimization happens on hardware, not slides |
| **Repair** | Doctor findings, audit log, undo where possible | Drift gets an owner before it gets a customer |

### The ecosystem exists because tuned code expires

Hardware, model revisions and compilers move. Hand-written megakernels do not move with them. This is why we built a mostly automated ecosystem around the engine instead of treating the engine as the product.

- Startup autoprofiling reads the actual XCC/AID topology and picks CU masks, partitioning and queue depth for the machine in front of it.
- Kernel and GEMM databases are keyed by GPU architecture and model package, so a new target starts from measurements instead of a blank editor.
- Bayesian search and successive halving tune chunk size, batch limits, speculative depth and instance layout on real GPUs, including spare production capacity.
- Every package and engine version sits in a compatibility matrix, with `.aio-verify` gates and a reproducible scorecard before promotion.

Honest bound: automation does not out-tune a specialist on day zero. What it removes is the months between new hardware arriving and new hardware being tuned, and it reports where the gap remains instead of hiding it. That is the difference between shipping a faster engine and operating one that stays fast.

### Why most AI-built engines disappoint

A generated engine usually compiles, loads a model and answers the first request. The trouble starts after that. The published work on agent-built serving stacks is consistent about where they fail, and it is not where the demo ends.

- **One pass is not a system.** Memory accounting, batching, scheduling, parallelism, the API and the kernels all have to agree under memory pressure and mixed request lengths. A few percent of error in KV accounting is silent corruption or a crash at 2am, not a failing test.
- **The agent grades its own homework.** An agent that implements, checks accuracy and benchmarks its own work skips its own gates and optimizes locally. The systems that work separate the builder from an independent checker and evaluator. Ours are separate agents with separate context, and the checker is in the repository.
- **The benchmark is the deliverable.** Empty server tokens per second, no tail latency, no mixed workload, no noise floor, no commit pin. The number survives the slide deck and not the second request shape.
- **Tuned once, then frozen.** Topology, CU masks and kernel choices fixed at launch. The next GPU, model revision or ROCm release makes the artifact stale, and there is no path back except another regeneration.

We do the same AI-first build, with the parts that make it safe to ship. Every component declares its tests in `.aio-verify`; the C++ and GPU test harness is in this repository; scorecards pin the commit, model revision and topology and report goodput at SLO with target percentiles; autoprofiling, live topology hot-switching and architecture-keyed kernel databases mean retuning is a job, not a rewrite.

The difference is not whether an agent wrote the code. Ours did. The difference is whether anything independent checked it, and whether the result can be re-derived when the target changes.

### AI first, human approved

Every internal system starts with an agent, not a ticket. Components have owner agents, and individual tasks get helper agents. Work arrives as a branch and a candidate version, never as a deployment. Each component declares its own tests in `.aio-verify`, so an agent's work is only as good as the gates it passes. Agents run in scoped sandboxes with token, GPU hour and wall time budgets; credentials go into tmpfs and expire with the sandbox.

Agents propose. Gates verify. A human approves the canary.

That is how a small team builds a full pipeline without lowering the bar: the agents carry the surface area, and the gates carry the risk.

### The contracts are human, the implementations are agents

Human approved is not a rubber stamp at the end. The parts that define correctness are written and owned by people, and they cover the stack from the HTTP surface to the kernel boundary.

**Top to bottom.** There is no layer where the contract is implied. Every one of these is a human-owned file or gate, and they cover the path from the request to the kernel:

| Layer | What the contract pins down |
| :--- | :--- |
| **API surface** | Request validation, OpenAI envelope, streaming and error semantics |
| **Scheduling** | Admission, priorities, preemption, deadlines, queue policy |
| **Execution** | `execution_contract.hpp`: what every step guarantees |
| **KV state** | `kv_cache.hpp`: paged layout, reserved slot 0, prefix reuse |
| **Model ABI** | `model_package.hpp`: manifest, topology policy, conformance |
| **Configuration** | `config.hpp`, `parsers.hpp`: defaults, reasoning and tool-call grammars |
| **Agent rules** | Workspace, egress, caps, budgets, approval gates |
| **Release gates** | `.aio-verify`: what must pass before promotion |

- **Literal files, not policy prose.** A package declares its architectures and supported topologies, must support 8 GPUs, must support 4 when it fits on 4, reserves KV slot 0 as padding, and indexes real tokens by logical position. `validate_model_package_contract()` enforces the topology policy before a package can load.
- **Agents are fenced.** An agent may read the contract and the checker. It may not edit either. Its output is a branch and a candidate version.
- **Rigorous by construction.** Conformance tests are generated around each interface method. Promotion requires build, correctness, numerical and golden output, interface conformance, performance, stability and canary gates. A/B comparisons report significance against the noise floor. Verification is pinned to the exact commit.

<details>
<summary><b>What a fenced agent actually gets</b></summary>

- An isolated workspace per candidate, with the reference implementation and checker mounted read-only.
- An egress allowlist, and CPU, memory, disk and GPU caps.
- Credentials in tmpfs that expire with the sandbox.
- Token, GPU hour and wall time budgets, spent against real hardware.
- A branch and a candidate version as its only output.

</details>

The goals are human too. Agents cannot add an objective, widen a tolerance or relax a topology rule. They propose work inside the goals; changing a goal is a human review, not an agent edit.

An agent may choose how to implement a kernel. It may not choose what correct means.

### Five limits, not one

Most agent stories measure output: lines written, pull requests opened. That is the easy axis. We push on five at once, because a system that is only fast at writing code is a liability.

| Axis | How we push it | What it finds |
| :--- | :--- | :--- |
| **Depth** | HIP kernels, megakernels, ABI packages and scheduler policy | Whether generation survives numerical truth |
| **Breadth** | Many components and fleets in parallel, isolated sandboxes, shared mirrors | Whether coordination survives contention |
| **Time** | Standing owner agents that run for days, with state in the repository instead of a context window | Whether judgment survives context loss |
| **Adversity** | Independent checkers, injected failures, gates the agent cannot edit | Whether confidence survives disagreement |
| **Supervision** | Progressive autonomy per component, earned from gate history | Whether trust survives scale |

Budgets make this honest. An agent with unbounded GPU hours will eventually find a number. One that cannot has to decide what is worth measuring.

The scarce resource is not agent output. It is human approval. Every choice above exists so that one approval covers more verified work.

> If you only need a faster kernel, there are good ones. If you need the whole stack to be cheap, inspectable and operable, it has to be built as one system.

---

## Quick Start

### Prerequisites
- Linux x86_64 with **4x or 8x AMD Instinct MI300X / MI325X** (`gfx942`) and **ROCm 6.x / 7.x** (`/opt/rocm`)
- `g++` with C++20 support, `hipcc`, `rocblas`, `hipblaslt`, `hsa-runtime64`
- System libraries: `libpng`, `libjpeg`, `zlib`, `ffmpeg` (`libavformat`, `libavcodec`, `libavutil`, `libswresample`, `libswscale`), `libicu`, `curl`
- Optional (recommended for structured outputs): **XGrammar** C++ shared library (auto-detected by `Makefile` or passed via `XGRAMMAR_DIR=... TVM_FFI_DIR=...`)

### Build & Test

```bash
git clone https://github.com/phronic/laminar-open.git
cd laminar-open

# Build core engine + all model plugins & HIP kernels
make -j$(nproc)

# Run the full 25-suite C++20 + GPU test harness
ROCR_VISIBLE_DEVICES=0,1,2,3 make test

# Inspect discovered model plugins and built-in parsers
./build/laminar models
./build/laminar parsers
```

### Serve a Model

Laminar accepts **local directories** or **HuggingFace Hub repo IDs** directly (`org/repo[@rev]`, `hf://org/repo`) with native zero-Python parallel downloading compatible with `$HF_HUB_CACHE`:

```bash
# DeepSeek-V4.1-Flash on 4x MI325X (TP4, unified 3-stage DSpark + Vision + Engram)
ROCR_VISIBLE_DEVICES=0,1,2,3 ./build/laminar serve \
  --model-path /path/to/DeepSeek-V4.1-Flash \
  --tp-size 4 --host 0.0.0.0 --port 8080 \
  --max-seq-len 65536 --kv-pool-tokens 0

# MiMo-V2.6-Flash on 4x or 8x MI325X (TP4/TP8 + live DP+EP hot-switch + HSA/AQL + Spatial Dual-Queue)
ROCR_VISIBLE_DEVICES=0,1,2,3 ./build/laminar serve \
  --model-path /path/to/MiMo-V2.6-Flash \
  --draft-model-path /path/to/MiMo-V2.6-DFlash \
  --tp-size 4 --host 0.0.0.0 --port 8080 \
  --kv-cache-dtype fp8 --kv-pool-tokens 0 --max-num-seqs 256
```

### Optional: Pre-Pack Direct-DMA `.lam` Weight Cache (Instant Restarts)

```bash
./build/laminar pack \
  --model-path /path/to/MiMo-V2.6-Flash \
  --draft-model-path /path/to/MiMo-V2.6-DFlash \
  --tp-size 4 --lam-cache-dir /fast-nvme/lam-cache

# Subsequent launches stream pre-repacked arenas straight into VRAM via O_DIRECT
./build/laminar serve ... --lam-cache-dir /fast-nvme/lam-cache
```

### Query via OpenAI SDK or `curl`

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "Return JSON with key status=ok."}],
    "temperature": 0.6,
    "top_p": 0.9,
    "seed": 42,
    "logprobs": true,
    "top_logprobs": 3,
    "response_format": {"type": "json_object"},
    "stream": true
  }'
```

Works out-of-the-box with the official Python/TS `openai` SDKs by pointing `base_url="http://<host>:8080/v1"`.

---

## What's Supported

### Supported Models

| Model Package Plugin | HF Architectures | Parallelism | Highlights |
| :--- | :--- | :--- | :--- |
| `mimo_v2` (`liblaminar_model_mimo_v2.so`) | `MiMoV2ForCausalLM` | TP4, TP8, live DP4+EP4 & DP8+EP8 | 100% zero-HIP-graph HSA/AQL (`B=1..256+`, direct `M<=16` + universal Stream-to-AQL lowering), 5-layer DFlash (adaptive `K(B)`, Elastic-W), zero-copy mapped burst rings, SWA-128 ring pool, FP8/BF16 KV, Spatial Dual-Queue, Vision + Video + Audio encoders, `.lam` cache |
| `deepseek_v41` (`liblaminar_model_deepseek_v41.so`) | `DeepseekV41ForCausalLM`, `DeepSeekV41ForCausalLM`, `DeepseekV4ForCausalLM`, `DeepseekV4ForCausalLMDSpark` | TP4, TP8 | 100% zero-capture 4-GPU HSA/AQL (111 HSACO descriptors, multi-step bursts + shadow streaming), 3-stage DSpark + Markov rank-256 draft, MXFP4 MoE, dual-cache KVLayout.V4 sparse attention + RAD FP4 indexer, GPU-hashed zero-copy pinned Engram tables, 32-layer ViT vision tower, DSML tool calling |

### HTTP / OpenAI-Compatible API Endpoints

- **Inference**: `POST /v1/chat/completions` (streaming & non-streaming, multimodal image/video/audio), `POST /v1/completions` (single & multi-prompt string or token-ID arrays, `echo`), `POST /v1/audio/transcriptions` (multipart Whisper-compatible)
- **Tokenization**: `POST /tokenize`, `POST /v1/tokenize`, `POST /detokenize`, `POST /v1/detokenize`
- **Operations & Control**: `GET /health`, `GET|POST /health_generate`, `GET /v1/models`, `GET /v1/models/{id}`, `GET /server_info`, `GET /v1/loads`, `POST /flush_cache`, `POST /abort_request`
- **Observability**: `GET /metrics` (Prometheus exposition with `laminar_*` + 48+ SGLang-compatible `sglang:*` gauges/counters/histograms), `GET /v1/metrics.json`, live ANSI terminal flow telemetry (`--log-stats-interval`)
- **Production Controls**: Bearer `--api-key`, `X-Request-Id`, HTTP 503 `--max-waiting-requests` backpressure with `Retry-After`, per-request `priority`, `timeout_ms` / `X-Request-Timeout-Ms`, `cache_salt` tenant KV isolation, `disable_prefix_cache`

### Samplers, Structured Outputs & Parsers

- **Sampling**: `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty` (prompt + output), `presence_penalty` & `frequency_penalty` (output-only, OpenAI/vLLM/SGLang semantics), `logit_bias`, `min_tokens` (masks both EOS and `stop_token_ids`), `max_tokens` / `max_completion_tokens` (defaults to remaining context), `n` (up to 64), deterministic `seed`, multi-token `stop` strings with zero-leak holdback, `include_stop_str_in_output`, `stop_token_ids`, `ignore_eos`, `skip_special_tokens`, exact `logprobs` & `top_logprobs` (`0..20`), `echo`, `continue_final_message`, `add_generation_prompt`, `enable_thinking`, `reasoning_effort`
- **Structured Outputs (Native C++ XGrammar)**: `response_format` (`text`, `json_object`, `json_schema` with `$defs`/recursion/strict validation, `structural_tag`), `guided_json`, `guided_regex` / `regex`, `guided_choice`, `guided_grammar` / `ebnf`, `tool_choice` (`none`, `auto`, `required`, named function) with optional `<think>` prefix wrapping
- **Built-in Streaming Parsers**:
  - Reasoning: `think_tag`, `deepseek_r1`, `deepseek_v41`, `qwen3`, `none`
  - Tool Calls: `mimo_xml`, `hermes`, `deepseek_v41_dsml`, `none`
- **KV & State Caching**: GPU paged radix prefix tree + overlapped async Host L2 HiCache (`write_through`, `write_through_selective`, `write_back`) + decoupled SWA circular ring pools + recurrent/SWA state checkpointing

---

## Architecture

Laminar strictly decouples the model-agnostic engine core from architecture-specific megakernels via a versioned C++ plugin ABI (`MODEL_PACKAGE_ABI_VERSION = 1`):

```text
build/
├── laminar                              # Thin CLI binary (zero model deps)
├── liblaminar_core.so                   # Scheduler, radix/HiCache KV, GPU sampler, XGrammar, BPE, media, HTTP/SSE, GpuRuntime
├── kernels/                             # Shared xGMI / hardware autoprofiler kernels (.so + .elf)
│   ├── mimo_v2/                         # Standalone MiMo-V2 HIP kernels + AQL switch + ASM FMHA .co
│   └── deepseek_v41/                    # Standalone DeepSeek-V4.1 HIP megakernels + HSACO .elf + AQL switch (TP4 + TP8)
└── models/                              # Lazy-loaded model package plugins (indexed via *.manifest.json)
    ├── mimo_v2.manifest.json
    ├── liblaminar_model_mimo_v2.so
    ├── deepseek_v41.manifest.json
    └── liblaminar_model_deepseek_v41.so
```

Adding a new architecture requires implementing `laminar::ModelPackage` (documented in `include/laminar/models/model_package.hpp`), exporting `LAMINAR_EXPORT_MODEL_PLUGIN(...)`, adding a `manifest.json` + `package.mk`, and passing the built-in `run_model_package_conformance_tests()` suite, with zero changes to core.

---

## License

Laminar is open-source software licensed under the **[Apache License 2.0](LICENSE)**.
