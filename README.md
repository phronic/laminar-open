# Laminar

**Bare-metal, zero-Python, GPU-resident LLM inference for AMD Instinct.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](https://isocpp.org/)
[![ROCm / HIP](https://img.shields.io/badge/ROCm-HIP_%2F_HSA_AQL-ED1C24.svg)](https://rocm.docs.amd.com/)
[![Models](https://img.shields.io/badge/Models-MiMo--V2.6_%7C_DeepSeek--V4.1-6B4FBB.svg)](#supported-models)

> **Stop burning half your step time in Python, PyTorch, ZMQ, and RCCL.**  
> Laminar is a single-process C++20/HIP/HSA inference engine that drives AMD MI300X/MI325X silicon directly — hardware HSA/AQL packet queues, zero-capture HSACO megakernels, CU-masked spatial dual-queue concurrency, live TP ↔ DP+EP topology hot-switching, zero-D2H GPU sampling, and 1-launch xGMI peer-to-peer collectives — behind a drop-in OpenAI-compatible HTTP/SSE server.
>
> Built and optimized with **Phronic's all-in-one 3-component optimization platform**.
>
> **Different by construction:** an open engine and a managed control plane, built ground up AI first and human approved. We do not sell tokens. We remove the ops tax.

---

## Why Bare-Metal HSA/AQL?

Most GPU inference servers still pay a multi-layered host tax on every single token: Python scheduling → PyTorch dispatch → HIP/CUDA runtime → graph replay → RCCL collectives. Even when you hide launch latency behind HIP graphs, you inherit rigid bucket captures, multi-minute warmup stalls, and opaque driver graphs you cannot mutate at packet granularity.

Laminar bypasses that entire stack. On both **MiMo-V2.6** and **DeepSeek-V4.1**, Laminar has **zero `hipGraphInstantiate`, zero `hipGraphLaunch`, and zero `hipGraphExec_t`**. It extracts raw AMDGPU `.elf` HSACO binaries, binds hardware watchdogs and exact `AMDGPU Cov5` kernarg layouts directly into HBM3e slabs, and rings hardware **HSA AQL doorbells** straight into the GPU command processor. One doorbell fires up to `8` speculative verify → tree accept → KV/Engram commit → draft cycles completely on-GPU while the host streams SSE deltas one step ahead.

---

## Headline Performance (Measured on 4x AMD Instinct MI325X)

> **Benchmark Provenance:** Every figure below is measured on **realistic multi-file source-code, technical prose, JSON/tool-calling, and ShareGPT/coding workloads** with distinct per-request prompts and cold prefix caches (`POST /flush_cache` / `--disable-prefix-cache`), never synthetic repeated-token loops. Speculative decode benchmarks report true wall-clock step latency, effective TPOT, aggregate throughput, and **per-request SSE inter-event gap percentiles (`p50 / p95 / p99 / max`)** under mixed sequence lengths and live prefill shocks.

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

### DeepSeek-V4.1-Flash (40L Sparse Attn + MXFP4 MoE + Engram + 3-Stage DSpark + Markov Tree)

| Workload | Execution Mode | Step Latency | Effective TPOT | Aggregate Throughput |
| :--- | :--- | ---: | ---: | ---: |
| Solo `B=1` (`<=512` ctx, 6-prompt diverse) | Zero-Graph 4-GPU HSA/AQL + K=4 Markov Tree (`W=12`, Wave64 Finalize) + Pruned-Row TV Skip + Disjoint-S0 `cross_tail` + W8A16 Draft LM-Head + Best-First N-Gram | **4.8–5.0 ms/step** | **1.03–1.83 ms/tok** | **546–968 tok/s** (`740` warm / `712` cold) |
| Batched `B=4` (diverse) | Zero-Graph 4-GPU HSA/AQL + Parallel 128T Best-First Ragged Tree (`W=4`, `NMT=1`) + Pruned-Row TV Skip + Disjoint-S0 + W8A8 Draft LM-Head + GPU N-Gram | — | **2.65–2.90 ms/tok** | **1,362–1,508 tok/s** (`341–377/req`) |
| Batched `B=8` (diverse) | Zero-Graph 4-GPU HSA/AQL + 1-Launch `bs<=8` K=2 Ragged Tree (`W=4`, `M=32`, `NMT=2`) + Pruned-Row TV Skip + Disjoint-S0 + W8A8 Draft LM-Head | — | **3.77 ms/tok** | **1,970–2,123 tok/s** (`246–265/req`) |
| Batched `B=16` (diverse) | Zero-Graph 4-GPU HSA/AQL + Ragged Best-First `W=3` (`M=48`, 1-chunk `block=3` DSpark + W8A8 INT8 MFMA Draft LM-Head) + GPU N-Gram | — | **5.68 ms/tok** | **2,798–2,819 tok/s** (`175–176/req`) |
| High-batch `B=32–64` (diverse) | Unified TP4 `M>48` Native FP8 + Cached-`rsqrt` Sinkhorn + `10wg_fp8` 16-Row MXFP4 DN + Pipelined `dual_1pass` + INT10 AID AR | — | **9.2–12.5 ms/tok** | **3,449–5,139 tok/s** (`80.3–108.7/req`) |
| Cold Prefill (`4K–32K`) | Native FP8 hipBLASLt + Cached-`rsqrt` Sinkhorn + Bank-Conflict-Free BM=64 MXFP4 MoE (`pad9`/`pad17`) + Pipelined `dual_1pass` + INT10 AID AR | **157–1,257 ms/req** | — | **25.0K–25.5K tok/s** |

*Sustained HBM3e bandwidth on DeepSeek-V4.1 `cross_tail` MoE hits **4.3–4.77 TB/s (92–99% of MI325X peak)**. Greedy parity is **100% bit-exact** (`6/6` diverse prompts, `256/256` tokens, AQL vs non-AQL FP32 reference) with **0 VGPR spills** across all hot kernels (`dsv41_mxfp4_moe`, `dsv41_sparse_attn`, `dsv41_aql_switch`, `dsv41_markov_tree_k2`).*

### DeepSeek-V4.1-Flash on 8x AMD Instinct MI325X (TP8 Zero-Graph HSA/AQL + 3.15M GPU KV + 583 GiB 0-CU HSA SDMA RAM L2)

Measured on the live `8x MI325X` TP8 deployment (`--max-seq-len 1048576 --hicache-write-policy write_back`, auto-sized **3,145,728 GPU KV tokens** + **128 decoupled SWA-128 rings** + **582.7 GiB / 240M-token lazy 0-CU HSA SDMA RAM L2**, cold cache via `POST /flush_cache` before every run):

| Workload (Realistic C++20/HIP Code, Systems, Math & Bio Tasks) | Execution Mode | TTFT / Shock TTFT | Step / Max SSE Gap | Aggregate Throughput |
| :--- | :--- | ---: | ---: | ---: |
| Solo `B=1` `CHAT-2048` (`ALL-14` diverse tasks, `T=0`, 100% bit-exact) | Zero-Graph 8-GPU HSA/AQL + K=4 Markov Tree (`W=12`, `blk=8`) + Multi-Node 4-Gram | **20–65 ms** | **4.19–4.73 ms/step** (`max 20.95 ms`) | **1,037 tok/s** ALL-14 · **1,189** 7-short · **1,504 tok/s** peak (`3_fastapi_crud`) |
| Solo `B=1` `2K in / 1K out` (10 official `phronic_bench` queries, `T=0`) | Zero-Graph 8-GPU HSA/AQL + K=4 Markov Tree (`W=12`) + GPU N-Gram | **70.5–76.3 ms** | **max 20.1–21.0 ms** | **914 tok/s** p50 · **972** p90 · **1,012** peak |
| Solo `B=1` Stochastic (`T=0.6`, `top_p=1.0 / 0.95`, 6 tasks, 2048 out) | Zero-Graph 8-GPU HSA/AQL Lossless Stochastic Tree + GPU Philox | **20–65 ms** | **4.83–4.86 ms/step** (`acc 5.65–5.79×`) | **1,162–1,197 tok/s** mean · **1,366–1,396 tok/s** peak |
| Batched `B=4` (distinct code / code-refactor, 512 out) | Zero-Graph 8-GPU HSA/AQL Best-First Ragged Tree | **42–139 ms** | **1.39–1.50 ms/tok** | **2,666–2,885 tok/s** (`667–721/req`) |
| Batched `B=8` (distinct code / code-refactor, 512 out) | Zero-Graph 8-GPU HSA/AQL Best-First Ragged Tree | **53–289 ms** | **1.95–2.16 ms/tok** | **3,699–4,109 tok/s** (`462–514/req`) |
| Batched `B=16` (distinct code / code-refactor, 512 out) | Zero-Graph 8-GPU HSA/AQL Best-First Ragged Tree | **73–502 ms** | **3.36–3.53 ms/tok** | **4,534–4,764 tok/s** (`283–298/req`) |
| High-batch `B=32 / B=64` (distinct real code prompts, 512 out) | Unified 8-GPU Native FP8 + BM=64 MXFP4 MoE + xGMI AR | **113 / 148 ms** | **4.56 / 5.46 ms/tok** | **7,020 / 11,725 tok/s** (`219 / 183/req`) |
| Long-Context Cold Prefill & NIAH (`8K → 134K → 287K`, `100%` PASS) | 8-GPU Native FP8 + Pipelined `dual_1pass` + FP4 RAD | **0.23s (8K) → 3.76s (134K) → 8.37s (287K)** | **777–843 tok/s** (`max gap 21.1–22.4 ms`) | **34.3K–36.4K tok/s** cold prefill |
| `64K` Context Prefix Cache (`67K` cold vs GPU L1 hit vs RAM L2 load-back) | Unified L1+L2 Radix Tree + 0-CU HSA SDMA H2D (`55 GB/s`) | **1,852 ms → 70.1 ms (L1, 26.4×)** / **0.50 s (80K RAM L2)** | **0 ms** stall on concurrent decode | **36.1K tok/s** cold → **0-CU** L2 reload |
| Live `B=1` Decode Hit by Cold `135K` Prefill Shock | Cooperative layer-sliced prefill + 8-GPU AQL decode | **4.46 s (135K)** (**30.3K t/s**) | **p50 20.5 ms** / **max 84.1 ms** (`0` >100 ms) | **487 tok/s** live during shock |
| Live `B=4` Decoders Hit by Cold `69K` Prefill Shock | Cooperative layer-sliced prefill + 8-GPU AQL decode | **1.99 s (69K)** (**34.7K t/s**) | **p50 21.1 ms** / **max 235.5 ms** (`0` >250 ms) | **1,163 tok/s** (`291/req`) during shock |

### Long-Context Scaling, NIAH Recall & Smoothness (8K → 126K on 4x MI325X)

Measured end-to-end on realistic multi-file C++20/HIP codebase archives (`--max-seq-len 131072 --kv-pool-tokens 0`, cold cache via `POST /flush_cache` before every prefill). Auto-sized KV pools hold **262,016 tokens** on DeepSeek-V4.1 (`KVLayout.V4`) and **2,306,048 tokens** on MiMo-V2.6 (`FP8` + decoupled SWA ring).

| Context Length | **DeepSeek-V4.1** NIAH | **DeepSeek-V4.1** Cold Prefill | **DeepSeek-V4.1** Decode (256t) / Max SSE Gap | **MiMo-V2.6** NIAH | **MiMo-V2.6** Cold Prefill | **MiMo-V2.6** Decode (256t) / Max SSE Gap |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: |
| `8K` (`50%` depth) | **PASS** | `308 ms` (**25.5K** tok/s) | **631 tok/s** / `19.98 ms` | **PASS** | `159 ms` (**52.0K** tok/s) | **830 tok/s** / `14.73 ms` |
| `16K` (`25%` depth) | **PASS** | `616 ms` (**25.5K** tok/s) | **627 tok/s** / `20.27 ms` | **PASS** | `305 ms` (**54.1K** tok/s) | **1,019 tok/s** / `15.44 ms` |
| `32K` (`70%` depth) | **PASS** | `1,257 ms` (**25.0K** tok/s) | **652 tok/s** / `20.23 ms` | **PASS** | `634 ms` (**51.8K** tok/s) | **956 tok/s** / `16.03 ms` |
| `64K` (`40%` depth) | **PASS** | `5,519 ms` (**11.9K** tok/s)* | **654 tok/s** / `20.62 ms` | **PASS** | `1,425 ms` (**46.1K** tok/s) | **818 tok/s** / `16.82 ms` |
| `96K` (`80%` depth) | **PASS** | `8,710 ms` (**11.3K** tok/s)* | **645 tok/s** / `20.81 ms` | **PASS** | `2,364 ms` (**41.6K** tok/s) | **846 tok/s** / `16.94 ms` |
| `126K` (`5–15%` depth) | **PASS** | `11,482 ms` (**11.0K** tok/s)* | **602 tok/s** / `21.02 ms` | **PASS** | `3,230 ms` (**39.0K** tok/s) | **1,067 tok/s** / `16.99 ms` |

*\*DeepSeek-V4.1 8K–32K cold prefill reflects the updated Native FP8 + Bank-Conflict-Free BM=64 MXFP4 MoE + Pipelined `dual_1pass` stack (`25.0–25.5K tok/s`, **2.0x** over prior baseline); 64K–126K NIAH/decode figures are from the earlier `131K` archive sweep prior to the 2x prefill speedup.*

*Additional live-verified long-context correctness on DeepSeek-V4.1 zero-graph AQL:* **64K 3-needle (`10%/50%/90%`) + XGrammar `json_schema`** (`PASS`), **32K stochastic (`temp=0.7`) + `logprobs`** (`PASS`), **18K odd & even radix branch divergence** validating C2 odd-token pair keying (`PASS`, cached TTFT drops `1,351 ms → 40 ms`), and **16,362 → 16,762 token live decode crossing the RAD candidate threshold** (`PASS`, `677 tok/s`, max SSE gap `20.14 ms`).

### Mixed-Batch Smoothness, Length Skew & Prefill-Shock Isolation (4x MI325X)

Production traffic never arrives in tidy fixed-length buckets. Short and massive prompts share the same batch, greedy and stochastic users collide, someone attaches `frequency_penalty + logprobs + json_object`, and cold `8K–126K` prompts slam into live streams mid-sentence. Below are live 4x MI325X measurements under real mixed traffic:

| Scenario (Realistic Multi-File Prompts & Mixed Sampling) | Active KV | Throughput / Shock TTFT | SSE Gap `p50` | SSE Gap `p95` | SSE Gap `max` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **DeepSeek-V4.1** Mixed-Length `B=4` (`150 / 1K / 4K / 8K`, 56x skew) | 13K | **1,257 tok/s** (`314/req`) | 26.44 ms | 28.01 ms | **40.91 ms** |
| **DeepSeek-V4.1** Mixed-Length `B=4` (`150 / 8K / 16K / 32K`, 218x skew) | 56K | **1,236 tok/s** (`309/req`) | 26.76 ms | 28.17 ms | **42.22 ms** |
| **DeepSeek-V4.1** Mixed-Length `B=4` (`628 / 8K / 32K / 64K`, 104x skew) | 107K | **1,249 tok/s** e2e | 17.83 ms | 36.28 ms | **37.39 ms** |
| **DeepSeek-V4.1** Homogeneous Long `B=4` (`60K` tok each) | **240K** | **1,182 tok/s** e2e | 18.38 ms | 37.69 ms | **38.09 ms** |
| **DeepSeek-V4.1** Mixed Greedy + Stochastic `B=4` (`2x t=0 + 2x t=0.7`) | 2K | **1,286 tok/s** (`322/req`) | 10.06 ms | — | **24.07 ms** |
| **DeepSeek-V4.1** Anti-Poisoning (`4x Fast + 1x Penalty + Logprobs + JSON`) | 2K | **1,245 tok/s** fast (`166 tok/s` slow) | 26.01 ms | — | **38.38 ms** |
| **DeepSeek-V4.1** `B=4` Decoders Hit by Cold `8K` + `16K` Prefill Shock | — | 8K `325 ms` (**24.1K t/s**) / 16K `700 ms` (**22.4K t/s**) | 25.46 ms | 307.61 ms | **319.35 ms** |
| **DeepSeek-V4.1** `B=4` Decoders Hit by Cold `32K` / `64K` Prefill Shock | — | 32K `2.9 s` / 64K `6.1 s` TTFT | 117.0 ms | 155.0 ms | **217.6–220.5 ms** (`0` >250 ms) |
| **MiMo-V2.6** Mixed-Length `B=4` (`562 / 8K / 32K / 64K`, 117x skew) | 107K | **1,674 tok/s** e2e | 11.68 ms | 12.21 ms | **24.12 ms** |
| **MiMo-V2.6** Homogeneous Long `B=4` (`64K` tok each) | **256K** | **1,611 tok/s** e2e | 12.17 ms | 12.54 ms | **24.82 ms** |
| **MiMo-V2.6** Homogeneous Long `B=8` (`32K` tok each) | **256K** | **2,009 tok/s** e2e | 18.63 ms | 19.30 ms | **38.21 ms** |
| **MiMo-V2.6** `B=4` Decoders Hit by Cold `64K` Prefill Shock | — | 64K `2.70 s` TTFT (24.3K t/s) | 12.81 ms | 20.79 ms | **46.99 ms** (`0` >50 ms) |
| **MiMo-V2.6** `B=4` Decoders Hit by Cold `126K` Prefill Shock | — | 126K `6.14 s` TTFT (20.5K t/s) | 12.63 ms | 28.06 ms | **67.97 ms** (`0` >100 ms) |

*Reading the mixed-batch numbers honestly:*
- **Flat decode speed from `8K` to `126K`**: DeepSeek-V4.1's dual-cache sparse attention + RAD FP4 indexer holds solo decode at **602–654 tok/s** across the entire `8K → 126K` sweep (`max` SSE gap `20.0–21.0 ms`); MiMo-V2.6's FP8 KV + decoupled SWA-128 ring sustains **818–1,067 tok/s** through `126K` (`max` SSE gap `14.7–17.0 ms`).
- **200x+ length skew barely registers**: Mixing a `150`-token prompt with `8K`, `16K`, and `32K` prompts in one `B=4` batch holds DeepSeek-V4.1 at **1,236 tok/s** (within `1.7%` of `150/1K/4K/8K`) with `42.2 ms` max SSE gap; `240K–256K` active KV batches stay at **38.1 ms** (DeepSeek-V4.1) and **24.8–38.2 ms** (MiMo-V2.6).
- **One heavy user never poisons the batch**: Adding a `frequency_penalty + logprobs + json_object` request beside 4 fast greedy streams keeps the fast lane at **1,245 tok/s** (`38.4 ms` max gap) while the slow request still streams cleanly at **165.6 tok/s** — zero stalls, zero batch collapse.
- **Cold prefill shocks stay strictly bounded**: Cooperative layer-slicing and spatial dual-queue concurrency interleave decode bursts continuously, capping worst-case pauses at **47 ms** (`64K`) and **68 ms** (`126K`) on MiMo-V2.6 and **218–319 ms** on DeepSeek-V4.1 instead of freezing streams for 3–6 seconds.

---

## Why "Laminar"? Smoothness Under Load

Most LLM servers look fast on an empty box and turn turbulent the second production traffic arrives: one 64K prompt freezes streaming for 20 seconds; one user with `json_schema` or `frequency_penalty` tanks batch throughput 5x; crossing from 16 to 128 users hits a wall because your parallelism topology was bolted down at launch.

Laminar is engineered from the metal up for **flat, predictable, laminar token flow under chaotic mixed load**:

- **Zero-HIP-Graph Multi-Step HSA/AQL Execution**: Across **both DeepSeek-V4.1 and MiMo-V2.6**, Laminar never calls `hipGraphInstantiate` or `hipGraphLaunch`. Hardware HSA AQL ring queues drive multi-step speculative verify → tree accept → KV/Engram commit → draft bursts directly on GPU, overlapped with 1-step-ahead CPU SSE shadow streaming.
- **Hardware-Native Speculative Trees & GPU N-Gram**: DeepSeek-V4.1 couples 3-stage DSpark + rank-256 Markov trees (`K=4 W=12` solo, parallel 128-thread Best-First Ragged Trees for `B=2..16`) with on-GPU prompt+history N-gram grafting and pruned-row target verification skip — eliminating wasted MoE rows and draft work without losing bit-exactness.
- **Startup Hardware Auto-Profiling & Spatial Dual-Queue**: On MiMo-V2, startup (~1.2 s) probes physical XCCs, AID clusters, per-XCC xGMI latency/BW, and a real **3-axis contention matrix** (Compute, HBM+MALL, xGMI) to pick verified disjoint Uniform-XCC CU masks (`280+24` and `224+80` CUs on MI325X) and dynamically switch between spatial overlap, GPU phase-gating, and zero-save layer-sliced full-chip interleaving.
- **Unified Dual-Tier KV, Decoupled SWA Rings & Tandem Hybrid State Cache**: GPU L1 + pinned Host L2 radix prefix tree (with selective write-through/write-back HiCache and zero-stall per-layer H2D overlap), O(1) circular SWA rings, and a Copy-on-Write tandem state manager for hybrid recurrent/SSM/linear-attention models.
- **Live Dual-Topology TP ↔ DP+EP Hot-Switch**: On MiMo-V2, one live server runs TP4/TP8 at low concurrency for sub-5 ms steps and hot-switches per-batch to DP4+EP4 / DP8+EP8 at high concurrency (`--dp-ep-min-bs`, default `65`) using P2P KV watermarks and online **MoE Expert-Affinity Weaving**.
- **Anti-Poisoning Decode Partitioning & Zero-D2H GPU Logit Transforms**: Isolates penalized/logprobs/XGrammar requests from fast GPU-resident batches and applies bitmasks, penalties, `logit_bias`, `min_tokens`, and exact full-vocab LSE directly on sharded VRAM logits (**5.3x faster `logprobs`**, **7.1x faster penalties**, **1.55x faster unique JSON schemas**).
- **100 Hz Coalesced SSE Streaming**: Adaptive delta coalescing delivers jitter-free token streams (`<=100 events/s` ceiling, `0 events/s` idle, immediate first token, immediate flush on finish) with multi-token stop-string holdback so partial stop prefixes never leak.

---

## Deep Dive: Core Subsystems

### 1. Zero-HIP-Graph HSA/AQL Packet Engine (DeepSeek-V4.1 & MiMo-V2.6)

Laminar has **zero `hipGraphInstantiate` / `hipGraphLaunch` / `hipGraphExec_t` anywhere in `src/` or `include/`**. Rather than launching hundreds of HIP kernels per token through the host driver — or paying HIP graph instantiation, replay, and bucket-capture penalties — Laminar compiles decode, verify, and speculative draft bursts directly into hardware **HSA AQL dispatch packets**:

- **DeepSeek-V4.1 Pure Zero-Capture AQL Engine (`dsv41_aql_runtime.hpp`, `aql_dsv41_4gpu.hip`)**:
  - **Zero `hipStreamBeginCapture`, Zero `hipGraph_t`, Zero Warmup Pass**: All TP4 decode, tree verify, KV commit, Engram hash, and DSpark+Markov draft burst programs are assembled directly in C++ from 8 extracted HSACO `.elf` code objects (**129 registered kernel descriptors**: `aux_fused`, `compress_index`, `fp8_block32`, `mxfp4_moe`, `sparse_attn`, `tv_w8a16`, `markov_draft`, plus `dsv41_aql_switch.elf` containing **12 GPU-resident glue & tree-burst kernels**), compiled into HBM3e kernarg slabs in `<0.2 ms` per bucket and ready on step 1.
  - **Direct ELF Watchdog Binding & AMDGPU Cov5 Kernargs**: Resolves the host-pinned `tile_guard` record directly into every loaded HSA executable (`_ZN10tile_guard5g_recE`) so hardware watchdogs remain live under raw AQL dispatch, and stamps exact compiler-verified `Cov5HiddenArgs` offsets into every kernarg slot.
  - **Tree Speculation + On-GPU Multi-Step Bursts (`1..8` steps)**: Each doorbell kicks off up to `8` speculative verify → best-first tree accept/compact → DSpark KV commit → GPU Engram n-gram hash → 3-stage DSpark + Markov rank-256 tree draft + GPU N-gram suffix grafting cycles with zero host sync between steps, overlapped with 1-step-ahead CPU SSE shadow streaming.
  - **Per-Packet Fence Elision, `barrier=0` Overlap & Disjoint-S0 Megakernels**: Explicit `AGENT` vs `NONE` HSA L2 acquire/release scopes, `barrier=0` overlap across independent glue/projection ops, pruned-row `-2LL` fast-skip in `tv_w8a16`, Wave64 tree finalize, and Disjoint-S0 `cross_tail` drive sustained MXFP4 MoE bandwidth to **4.3–4.77 TB/s** while keeping `B=1` at **4.8–5.0 ms/step** (`740 tok/s` warm / `712` cold).
  - **Unified High-Batch & Prefill Engine (`M>48`, `B=16..256`, `4K–32K` Prefill)**: Native FP8 projections (`hipBLASLt` + FP8 MFMA), cached-`rsqrt` Sinkhorn fusion, bank-conflict-free BM=64 MXFP4 MoE (`pad9`/`pad17`), 10-WG 16-row 4-chained FP8-MFMA DN (`10wg_fp8`), pipelined `dual_1pass` sparse attention, and INT10 AID All-Reduce push `B=64` to **5,139 tok/s** and cold prefill to **25.0–25.5K tok/s**.
- **MiMo-V2.6 Unlimited-Batch Zero-Graph HSA/AQL Engine (`aql_full_mimo_4gpu.hip`)**:
  - **100% HSA/AQL Across All Batch Sizes (`B=1..256+`, TP4/TP8 + DP4+EP4 / DP8+EP8)**: Covers solo `B=1` (`M=8` / `direct16` / `chained16`), interactive TP4 `B=1..64` (`FullChip`, `SpatialExpress`, `SpatialExpressWide`, greedy & stochastic), high-batch DP4+EP4 `B=65..256+` (greedy & stochastic), and slow-path grammar/penalty/logprobs verify & post-prefill draft with zero HIP graph execution.
  - **Two-Tier Compilation Strategy**:
    1. **Direct Zero-Capture AQL (`B=1` solo & `B=1..4, M<=16` greedy)**: Directly assembles pre-extracted HSACO `.elf` descriptors (**61 active descriptors** + **7 batched GPU glue kernels**) into pre-allocated HBM3e kernarg slabs at startup across `FullChip`, `SpatialExpress`, and `SpatialExpressWide` queues — zero stream capture, `barrier=0` overlap, fused `df_norm` + INT8 draft head (`5.07–5.13 ms/step` at `B=4 W=4`, **+5–18.5% faster than HIP graphs**).
    2. **Universal Stream-to-AQL Lowering Compiler (`full4g_prog_lower_graph`) for `M>16`, Stochastic & DP4+EP4 (`B=1..256+`)**: Because larger batches call dynamic `hipBLASLt`/`rocBLAS` FP8 & BF16 Tensile GEMMs, Laminar captures the sequence once into a transient `hipGraph_t` **strictly as an inspectable launch IR**, resolves every kernel object, LDS/scratch requirement, and AMDGPU ELF MsgPack `.note` kernarg/cov5 layout via official `hsa_ven_amd_loader` (using `dladdr` `.so`-base matching so identical `.kd` names across `liblaminar_tp4_moe.so` and `liblaminar_ep4_moe.so` always bind to the exact module), packs variable-stride 64B-aligned kernargs into HBM3e, and **immediately destroys `hipGraph_t` without ever calling `hipGraphInstantiate` or `hipGraphLaunch`**.
  - **Zero-Copy Host-Coherent Mapped Outputs**: Direct and lowered MiMo-V2 AQL programs write `ring_acc_lens`, `ring_tokens`, `final_drafts`, `ep_hist`, `hot_mask`, and per-rank `step_zero` straight into `hipHostMallocMapped | hipHostMallocCoherent` host memory, eliminating per-burst D2H `hipMemcpyAsync` copies and skipping steady-state H2D stream syncs when resident batch metadata is unchanged.

#### How DeepSeek-V4.1 and MiMo-V2.6 Execution Differ Today

Both packages share Laminar's zero-HIP-graph scheduler, radix KV tree, GPU logit transforms, XGrammar engine, and OpenAI HTTP/SSE server, while differing intentionally in hardware coverage and runtime features:

| Capability / Runtime Detail | **MiMo-V2.6 (`mimo_v2`)** | **DeepSeek-V4.1 (`deepseek_v41`)** |
| :--- | :--- | :--- |
| **HIP Graph Execution (`hipGraphInstantiate`/`Launch`)** | **None (0)** | **None (0)** |
| **AQL Build Path** | Direct zero-capture AQL for `B=1` & `B=1..4` (`M<=16` greedy); transient Stream-to-AQL lowering (`full4g_prog_lower_graph`) for `M>16`, stochastic, DP4+EP4, and slow-path verify/draft | **100% direct zero-capture AQL** on both **TP4 and TP8** (`B=1..16`, `M<=48`, 129 HSACO descriptors, zero `hipStreamBeginCapture`), plus unified single-pass `M>48` Native FP8 + AID AR + BM=64 MXFP4 MoE engine for `B=32..256` |
| **AQL Multi-Step Bursts** | `1..4` steps on **both greedy and stochastic** (`B=1..64` TP4 + `B=65..256+` DP4+EP4) with zero-copy mapped host ring outputs | `1..8` steps on **TP4 & TP8 greedy + solo stochastic** (`B=1..16`, `M<=48`, K=4/K=2 Markov & Best-First Ragged Trees + GPU N-gram + pruned-row skip); batched stochastic uses single-step AQL target/draft + sharded accept |
| **TP8 Execution Path** | Full TP8 + DP8+EP8 AQL switch (`liblaminar_aql_switch_tp8.so`) | Full **8-GPU TP8 zero-capture AQL switch** (`3.15M` GPU KV tokens, `1M` max context, `583 GiB` 0-CU HSA SDMA RAM L2) + unified TP8 `M>48` Native FP8/MXFP4 high-batch & prefill (`36.5K tok/s`) |
| **High-Batch Scaling (`B>16`)** | Full TP4 AQL up to `B=64` + live **DP4+EP4 / DP8+EP8 hot-switch** (`B=65..256+`, up to `512` on 8 GPU) + Expert-Affinity Weaving | Unified single-pass TP4/TP8 `M=49..1536` target verify & DSpark draft (`max_batch_size=256`, Native FP8 + INT10 AID AR + `10wg_fp8`/BM=64 MXFP4 MoE + sharded RAD) |
| **Concurrent Prefill Isolation** | Hardware CU-mask **Spatial Dual-Queue** (`280+24` / `224+80` CUs) + GPU phase gating + layer-sliced prefill + 1K piggyback | Cooperative full-chip **layer-sliced prefill** (`<=84 ms` max gap on `B=1` 135K shock, `<=236 ms` on `B=4` 69K shock); no CU-mask spatial dual-queue or piggyback |
| **Startup Hardware Autoprofiler & `hipBLASLt` Autotune** | Runs `run_startup_hw_autoprofile()` + warms/caches `hipBLASLt` plans | Skips spatial autoprofiler and disables per-`M` `hipBLASLt` top-16 autotuning (uses fast heuristic `[0]`) |
| **KV Cache, HiCache & `.lam` Pre-Pack** | Decoupled O(1) SWA-128 circular rings, shared **0-CU HSA SDMA** lazy-chunk Host L2 HiCache & SWA state backend (`mimo_kv_transfer.cpp`), and `.lam` O_DIRECT pre-packed arenas | `KVLayout.V4` SWA + C1/C2 + FP4 RAD pages, decoupled SWA-128 circular rings (`128` rings), **0-CU HSA SDMA** lazy-chunk Host L2 KV + SWA state backend (`dsv41_kv_transfer.cpp`, cgroup-aware 80% auto-RAM), zero-copy pinned CPU Engram tables (`~197 GB`) |
| **Hardware Watchdog (`tile_guard`)** | Kernel-internal bounded wait | Explicit host-pinned `tile_guard` bound into every loaded HSA executable and checked after every AQL wait |

### 2. Startup Hardware Auto-Profiling & Spatial Dual-Queue (`hw_profiler.hpp`, `execution_contract.hpp`)

Hardcoding GPU masks or scheduling heuristics breaks the moment topology, XCD layout, or ROCm KFD bit numbering changes. On launch, `laminar_hw_autoprofile()` measures the actual silicon underneath it:

- **Physical XCC / AID & xGMI Topology Discovery**: Uses `s_getreg_b32 hwreg(20, 0, 4)` and `s_memrealtime` probes across every GPU to count physical XCCs (e.g., 8 XCDs / 304 CUs on MI325X), measure the full `[src_gpu][dst_gpu][xcc]` xGMI latency (`ns`) and bandwidth (`GB/s`) matrices, cluster XCCs into physical AIDs by latency-vector similarity, and populate `fast_lat_xcc`, `fast_bw_xcc`, and AID-localized `xcc_peer_map` tables for collectives.
- **ROCm KFD Uniform-XCC CU-Mask Synthesis & Verification**: On ROCm 7.2 multi-XCD `gfx942`, KFD maps CU bit `k * num_xccs + xcc` to physical `xcc` and silently reverts any XCC with 0 enabled bits back to all 38 CUs. Laminar constructs **Uniform-XCC** per-GPU disjoint masks via `hipExtStreamCreateWithCUMask`:
  - **Primary Split (`280 + 24` CUs = `35x8` Decode + `3x8` Bulk)**: Reserves `>=276` CUs on Decode for 1-wave `moear_qkv_swa` / `xgpu_o` co-residency and a tight 2.00-wave fit (`0` 3rd-wave spill) on 560-WG persistent layers.
  - **Wide Split (`224 + 80` CUs = `28x8` Decode + `10x8` Bulk)**: Serves batched `B=16..32` spatial overlap where `M>64` GEMMs benefit from extra bulk width.
  - Every split is verified empirically on every GPU via `probe_spatial_cu_occupancy` to guarantee strictly disjoint active CU sets.
- **Empirical 3-Axis Contention Matrix & Closed-Loop `DualQueueController`**: Probes 3 real axes of production interference on GPU 0/1:
  1. **Compute (`compute_dec_ovh`)**: HBM-streaming Decode against compute-heavy Bulk (FMHA/GEMM).
  2. **HBM + MALL (`hbm_dec_ovh`, `hbm_nt_dec_ovh`)**: 16 MiB MALL-hot + 32 MiB streaming Decode against 128 MiB Cached and Non-Temporal (NT) Bulk MoE, verifying whether NT/MALL-bypass helps (`nt_bypass_helps_mall`).
  3. **xGMI (`xgmi_dec_ovh`)**: 1-hop xGMI latency Decode against a 32 MiB Bulk xGMI push.
  - The rolling `DualQueueController` consumes this matrix to choose `SpatialUngated`, `SpatialPhaseSplit`, `SpatialPhaseGated` / `SpatialWidePhaseGated`, or zero-save `CooperativeFullChip` layer-slicing when hardware hits an HBM (`>1.15x`) or xGMI (`>1.80x`) contention cliff, using separate solo/batch EMAs, hysteresis, and periodic re-probing.
  - Startup also warms and caches `hipBLASLt` GEMM algorithms per rank across key prefill/decode `M` buckets (`gpu_runtime.cpp`).

### 3. KV Cache & Hybrid State Architecture (`kv_cache.hpp`, `kv_cache.cpp`)

KV caching and recurrent/SSM state caching are first-class, model-agnostic primitives in Laminar's core, built for zero-copy prefix reuse and multi-tier memory safety:

- **Unified Dual-Tier Radix KV Tree (GPU L1 + Pinned Host L2 HiCache)**:
  - Each `RadixNode` in `PagedKVCacheManager` stores both GPU L1 `device_slots` and optional pinned Host L2 `host_slots`, with separate `device_lock_ref` / `host_lock_ref` refcounts, `hit_count`, and pending DMA IDs (`write_through_pending_id`, `load_back_pending_id`).
  - **Zero duplicate host hash table**: GPU demotion clears `device_slots` while retaining `host_slots`, converting a D-leaf to an H-leaf in place so lookups walk straight from L1 into L2 and share promoted GPU slots immediately. Slot `0` is permanently reserved as zeroed padding; per-request `cache_salt` isolates tenants in the same radix tree; `POST /flush_cache` evicts unlocked L1+L2 entries safely without disturbing active requests.
- **Zero-CU HSA SDMA Host L2 Cache & Cgroup-Aware Auto-RAM (`hsa_sdma.hpp`, `host_memory.hpp`, `--cpu-kv-cache-mb -1`)**:
  - **100% `hsa_amd_memory_async_copy` (0 GPU compute shaders / 0 blit kernels)**: Both `dsv41_kv_transfer.cpp` and `mimo_kv_transfer.cpp` use a shared `HsaSdmaContext` for D2H backups, H2D load-backs, and decoupled SWA ring COW/zeroing (`~55 GB/s` D2H, `300+ GB/s` aggregate 8-GPU H2D) so full-chip persistent AQL bursts never stall or contend on CUs.
  - **Lazy Chunk-Locked Host Slabs (`mmap` + `hsa_amd_memory_lock`)**: Multi-hundred-GiB RAM L2 pools (e.g., `583 GiB` / `240M` tokens on 8x MI325X) initialize in `<1 ms` with `0 MiB` pre-committed RSS and lock `128–163 MiB` chunks on demand.
  - **Container-Aware 80% Auto-RAM Sizing**: Probes `/proc/meminfo` (`MemAvailable`) and walks cgroup v2 (`memory.max/current/stat`) and v1 hierarchies, allocating 80% of available host RAM across DP replicas automatically (`--cpu-kv-cache-mb -1` default).
- **HiCache Offload Strategies & Popularity-Aware Pre-Mirroring (`--hicache-write-policy`)**:
  - `write_through_selective` *(default)*: Triggers ancestor-first async D2H backup after `hit_count >= 2` (`--hicache-write-through-threshold`), cutting PCIe waste on one-off prompts.
  - `write_through`: Offloads committed prefix nodes asynchronously via 0-CU HSA SDMA.
  - `write_back`: Combines **LFU+LRU cold-tail proactive pre-mirroring** (once GPU L1 exceeds `75%`, asynchronously pre-mirrors the coldest tail to RAM L2 in the background) with `O(1)` instant pointer-drop eviction and two-pass duplicate reclamation — zero eviction stalls on steady-state workloads.
- **Async Next-Step H2D Prefetch & Zero-Stall Layer-Wise Overlap (`LayerTransferHandle`)**:
  - Incoming requests with RAM L2 hits are admitted mid-shadow-loop to start 0-CU SDMA H2D immediately while active decode bursts keep running uninterrupted; `poll_pending_restores()` promotes them on the very next step with zero decode stall.
- **Decoupled SWA Circular Ring Pool (`--swa-ring-pool`, `--swa-ring-stride 256`)**:
  - Sliding-window attention layers (MiMo-V2.6's 39 SWA-128 layers and DeepSeek-V4.1's 40 SWA-128 + 3 DSpark layers) allocate fixed O(1) per-request circular rings (`stride >= W + 32`) separate from the paged KV pool, with 0-CU SDMA COW ring forks on prefix hits and automatic out-of-window slot reclamation (`trim_expired_swa_slots()`).
- **Tandem Recurrent / Hybrid State Cache (`TandemStateCacheManager`)**:
  - Runs in lockstep with `PagedKVCacheManager` for hybrid attention + recurrent/linear models (Mamba/SSM, DeltaNet/KDA, RWKV, Linear Attention): maintains non-truncatable Markov state checkpoints at page-aligned strides (`checkpoint_stride=64`) across GPU (`--state-pool-slots`) and pinned Host RAM (`--cpu-state-cache-mb`), performs GPU Copy-on-Write state forks on prefix hits, offloads checkpoints asynchronously via the same HiCache policies, and negotiates the deepest joint resumable prefix `P_joint <= min(P_kv_l1_l2, P_state)` at admission.
- **Architecture-Specialized Physical KV Layouts**:
  - **MiMo-V2.6**: Hybrid 9 Full-Attn + 39 SWA-128 (circular ring) + 5 DFlash draft KV slabs in FP8 E4M3FNUZ (`--kv-cache-dtype fp8`) or BF16, with `--kv-pool-tokens 0` auto-sizing from post-weight free VRAM (~2.13M tokens on 4x MI325X / ~2.54M on 8x MI325X) and P2P xGMI head gather/scatter for live TP ↔ DP+EP hot-switching.
  - **DeepSeek-V4.1**: Dual-cache **`KVLayout.V4`** block-split pages (`64` tokens/page, `37,440 B/page`: 448 FP8 E4M3FNUZ dims + 64 BF16 RoPE dims + 7 UE8M0 scales per token) spanning 40 SWA-128 layers, 4 compressed ratio-1/ratio-2 KV source layers (`L2/L8/L14/L20`), FP4 E2M1 RAD index-K pages (`64B` E2M1 + `4B` UE8M0/token), 3-stage DSpark SWA KV caches, and per-request `C2` ring-buffered pooling state (`C2_RING_SIZE=16`), keying C2 pair slots by their closing odd token so diverging radix branches sharing an even token never collide.

---

## Laminar vs. vLLM vs. SGLang

| Dimension | **Laminar** | **SGLang** | **vLLM** |
| :--- | :--- | :--- | :--- |
| **Runtime Stack** | Single-process **C++20 + HIP + HSA** (zero Python, zero PyTorch, zero GIL, zero ZMQ IPC) | Multi-process Python + PyTorch + ZMQ + RCCL/NCCL | Multi-process Python + PyTorch + Ray/MP + RCCL/NCCL |
| **Host Dispatch Tax** | **Near-zero**: zero-graph GPU-resident HSA AQL packet bursts across both MiMo-V2 and DeepSeek-V4.1 | Per-step Python scheduler + PyTorch/graph dispatch loop | Per-step Python scheduler + PyTorch/graph dispatch loop |
| **Hardware Auto-Profiling** | **Startup XCC/AID/xGMI + 3-axis contention profiler** (`hw_profiler.hpp`) + closed-loop `DualQueueController` | Static flags / manual tuning | Static flags / manual tuning |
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

Laminar accepts **local directories** or **HuggingFace Hub repo IDs** directly (`org/repo[@rev]`, `hf://org/repo`), with native zero-Python parallel downloading compatible with `$HF_HUB_CACHE`:

```bash
# DeepSeek-V4.1-Flash on 4x MI325X (TP4, unified 3-stage DSpark + Markov Tree + Vision + Engram)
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
| `deepseek_v41` (`liblaminar_model_deepseek_v41.so`) | `DeepseekV41ForCausalLM`, `DeepSeekV41ForCausalLM`, `DeepseekV4ForCausalLM`, `DeepseekV4ForCausalLMDSpark` | TP4, TP8 | 100% zero-capture 4-GPU HSA/AQL (129 HSACO descriptors, multi-step bursts + shadow streaming), 3-stage DSpark + K=4/K=2 Markov & Best-First Ragged Trees + GPU N-gram, Bank-Conflict-Free BM=64 & `10wg_fp8` MXFP4 MoE, dual-cache KVLayout.V4 sparse attention + RAD FP4 indexer, GPU-hashed zero-copy pinned Engram tables, 32-layer ViT vision tower, DSML tool calling |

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

Adding a new architecture requires implementing `laminar::ModelPackage` (documented in `include/laminar/models/model_package.hpp`), exporting `LAMINAR_EXPORT_MODEL_PLUGIN(...)`, adding a `manifest.json` + `package.mk`, and passing the built-in `run_model_package_conformance_tests()` suite with zero changes to core.

---

## License

Laminar is open-source software licensed under the **[Apache License 2.0](LICENSE)**.
