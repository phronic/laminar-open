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

### MiMo-V2.6-Flash (FP8 / MXFP4 MoE + 5-Layer DFlash Speculative Decoding)

| Workload | Execution Mode | Step Latency | Effective TPOT | Aggregate Throughput |
| :--- | :--- | ---: | ---: | ---: |
| Solo `B=1` | Zero-CPU 4-GPU HSA/AQL Packet Switch | **3.16-3.92 ms/step** | **0.52-0.63 ms/tok** | **1,575-1,910 tok/s** |
| Batched `B=4` | TP4 Persistent Megakernel (`W=4` Pareto) | **5.61 ms/step** | **2.01 ms/tok** | **1,995 tok/s** |
| Batched `B=8` | TP4 Persistent Megakernel | **8.91 ms/step** | **2.97 ms/tok** | **2,696 tok/s** |
| Batched `B=16` | TP4 Persistent Megakernel | **11.22 ms/step** | **3.79 ms/tok** | **4,220 tok/s** |
| High-batch `B=256` | Live Hot-Switched DP4+EP4 Mega-Graph | **28.37 ms/step** | **11.36 ms/tok** | **22,532 tok/s** |

*Mixed Fast + Penalty `B=96`: **4,558 tok/s** (96/96, 0 stalls) via Anti-Poisoning Partitioning + DP4+EP4. Auto-sized KV pool: ~2.13M tokens on 4x MI325X / ~2.54M tokens on 8x MI325X (up to 512 concurrent sequences on TP8/DP8+EP8).*

### DeepSeek-V4.1-Flash (40L Sparse Attn + MXFP4 MoE + Engram + 3-Stage DSpark)

| Workload | Execution Mode | Step Latency | Effective TPOT | Aggregate Throughput |
| :--- | :--- | ---: | ---: | ---: |
| Solo `B=1` (`<=512` ctx, code / prose) | Zero-Graph 4-GPU HSA/AQL Multi-Step Burst | **4.62-4.64 ms/step** | **0.89-1.87 ms/tok** | **536-1,122 tok/s** |
| Solo `B=1` (1K code/long) | Zero-Graph 4-GPU HSA/AQL Multi-Step Burst | **4.86 ms/step** | **1.56 ms/tok** | **640 tok/s** |
| Batched `B=4` (prose / code) | Zero-Graph 4-GPU HSA/AQL + Shadow Streaming | **7.18-7.59 ms/step** | **1.41-2.47 ms/tok** | **1,620-2,828 tok/s** |
| Batched `B=8` (prose / code) | Zero-Graph 4-GPU HSA/AQL + Shadow Streaming | **10.46-10.50 ms/step** | **1.92-3.65 ms/tok** | **2,189-4,172 tok/s** |
| Cold Prefill (`3.5K-7K`) | Single-Sweep BM=64 MXFP4 MoE + 1-Launch xGMI AR | **244-502 ms/req** | - | **14.8K tok/s** (~66K tok/s MoE) |

---

## Why "Laminar"? Smoothness Under Load

Most LLM servers look fast in an empty benchmark and turn turbulent the moment real production traffic arrives: one 64K prompt freezes every streaming user for 20 seconds; one user with `json_schema` or `frequency_penalty` tanks batch throughput by 5x; crossing from 16 to 128 users hits a wall because your parallelism topology was hardcoded at launch.

Laminar is engineered from the metal up for **flat, predictable, laminar token flow under chaotic mixed load**:

- **Hardware CU-Mask Spatial Dual-Queue + Phase Gating**: At startup, Laminar auto-profiles your XCC/AID topology (`laminar_hw_autoprofile`) and carves each GPU with native AMD HSA CU masks (`SpatialExpress` for decode, `SpatialBulk` for chunked prefill) plus GPU-side phase gates (`decode_gate_set`). Long prefills and interactive decodes execute **physically concurrently on disjoint CUs of the same GPUs**, cutting worst-case mixed-context decode freezes from **18-28 s down to 0.3-0.4 s** (0 freezes under 128K shock and prefill storms).
- **Zero-Graph, Zero-CPU Multi-Step GPU Execution**: On both MiMo-V2 and DeepSeek-V4.1, Laminar emits raw HSA AQL packets directly into hardware queues with **zero HIP graph capture or warmup stalls**, running multi-step speculative verify -> accept -> KV/Engram update -> draft bursts completely on-GPU (`4.62 ms/step` solo on DeepSeek-V4.1 40L+Engram+DSpark, `3.16 ms/step` on MiMo-V2) overlapped with 1-step-ahead CPU SSE shadow streaming.
- **Live Dual-Topology TP ↔ DP+EP Hot-Switch**: Never choose between solo latency and batch throughput at deployment time. One live Laminar server runs TP4/TP8 at low concurrency for sub-5 ms steps and seamlessly hot-switches per-batch to DP4+EP4 / DP8+EP8 at high concurrency (`--dp-ep-min-bs`, default `65`) using P2P KV watermarks and online **MoE Expert-Affinity Weaving**.
- **Anti-Poisoning Decode Partitioning**: One request with XGrammar structured outputs, penalties, `logit_bias`, `min_tokens`, or `logprobs` is automatically isolated from fast GPU-resident batches and interleaved fairly without starving, sustaining **96/96 mixed fast + penalty concurrency at 4,558 tok/s**.
- **Zero-D2H Sharded GPU Logit Transforms**: Applies penalties, `logit_bias`, `min_tokens` suppression, XGrammar bitmasks, and exact full-vocab LSE directly on sharded logits in VRAM, eliminating 300 MB FP32 PCIe downloads (**5.3x faster `logprobs`**, **7.1x faster penalties**, **1.55x faster unique JSON schemas**).
- **100 Hz Coalesced SSE Streaming**: Adaptive delta coalescing delivers crisp, jitter-free token streams (`<=100 events/s` ceiling, `0 events/s` idle, immediate first token and immediate flush on finish) with proper multi-token stop-string holdback so partial stop prefixes never leak.

---

## Laminar vs. vLLM vs. SGLang

| Dimension | **Laminar** | **SGLang** | **vLLM** |
| :--- | :--- | :--- | :--- |
| **Runtime Stack** | Single-process **C++20 + HIP + HSA** (zero Python, zero PyTorch, zero GIL, zero ZMQ IPC) | Multi-process Python + PyTorch + ZMQ + RCCL/NCCL | Multi-process Python + PyTorch + Ray/MP + RCCL/NCCL |
| **Host Dispatch Tax** | **Near-zero**: zero-graph GPU-resident HSA AQL packet bursts across both MiMo-V2 and DeepSeek-V4.1 | Per-step Python scheduler + PyTorch/graph dispatch loop | Per-step Python scheduler + PyTorch/graph dispatch loop |
| **Prefill / Decode Isolation on Same GPUs** | **Hardware CU-mask Spatial Dual-Queue** + GPU phase gating + layer-sliced prefill + piggyback | Time-sliced chunked prefill (or separate-GPU P/D disaggregation) | Time-sliced chunked prefill (or separate-GPU P/D disaggregation) |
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
| Record command buffers, do not make a driver call per draw | Verify, accept, commit and draft as one GPU graph with one host sync |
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
| `mimo_v2` (`liblaminar_model_mimo_v2.so`) | `MiMoV2ForCausalLM` | TP4, TP8, live DP4+EP4 & DP8+EP8 | Zero-CPU HSA/AQL packet switch, 5-layer DFlash (adaptive `K(B)`, Elastic-W), SWA-128 ring pool, FP8/BF16 KV, Spatial Dual-Queue, Vision + Video + Audio encoders, `.lam` cache |
| `deepseek_v41` (`liblaminar_model_deepseek_v41.so`) | `DeepseekV41ForCausalLM`, `DeepSeekV41ForCausalLM`, `DeepseekV4ForCausalLM`, `DeepseekV4ForCausalLMDSpark` | TP4, TP8 | Zero-graph 4-GPU HSA/AQL multi-step burst + shadow streaming, 3-stage DSpark + Markov rank-256 draft, MXFP4 MoE, dual-cache KVLayout.V4 sparse attention + RAD FP4 indexer, GPU-hashed zero-copy pinned Engram tables, 32-layer ViT vision tower, DSML tool calling |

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
