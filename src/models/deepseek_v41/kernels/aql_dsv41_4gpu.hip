// SPDX-License-Identifier: Apache-2.0
// Zero-Graph 4-GPU HSA/AQL Packet Engine & GPU-Resident Glue Kernels for DeepSeek-V4.1
//
// Highlights:
//   - Loads all 8 HSACO .elf modules (7 Furnace megakernels + self glue .elf) on 4 GPUs via HSA.
//   - Binds host-pinned `tile_guard::g_rec` directly into every HSA-loaded code object so timeout
//     guards remain 100% live under direct AQL dispatch.
//   - Compiles arbitrary cached multi-GPU programs (Target Verify, DSpark Draft, Fused Verify+Commit+Draft,
//     and Multi-Step GPU-Resident Greedy Speculative Burst) into compact HBM3e kernarg slabs + AqlOpDesc vectors
//     in <0.2ms with ZERO hipGraphCreate / hipGraphInstantiate / warmup capture stalls!
//   - GPU-resident Engram n-gram hasher + multi-step burst advance kernel lets N=1..8 back-to-back
//     Verify -> Accept -> Commit-KV -> 3-Stage Draft -> Markov -> Next-Verify steps run completely
//     on-GPU inside ONE AQL doorbell ring per GPU with ZERO host round-trips between steps!
//   - Per-packet optimal HSA fence scopes (`NONE` / `AGENT` / `SYSTEM`) avoid redundant full-L2
//     flushes between back-to-back kernels while preserving strict bit-exact coherence across XCDs
//     and across xGMI peers.

#include "laminar/models/deepseek_v41/dsv41_aql_runtime.hpp"

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

using namespace laminar::dsv41;

namespace {

static constexpr int NGPU = DSV41_AQL_MAX_GPUS;

// ============================================================================
// GPU-Resident Glue Kernels (compiled into dsv41_aql_switch.elf!)
// ============================================================================

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ uint16_t d_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Compute exact Engram n-gram hashes for (tok, pos, hist[3]) -> writes 24 int64s to out_l0 and 24 to out_l1.
// Bit-for-bit identical to Dsv41EngramHasher::hash_single().
__device__ __forceinline__ void compute_engram_hash_row(
    int32_t tok, int32_t pos, const int32_t hist[3],
    const int32_t* __restrict__ token_map,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ primes,
    const int64_t* __restrict__ offsets,
    int64_t* __restrict__ out_l0,
    int64_t* __restrict__ out_l1,
    int vocab_size, int pad_token_id, int pad_comp_id, int image_token_id) {
    constexpr int N = 4;
    constexpr int H = 8;
    constexpr int C = 24;

    int32_t raw[4];
    raw[0] = tok;
    raw[1] = (pos >= 1) ? hist[2] : pad_token_id;
    raw[2] = (pos >= 2) ? hist[1] : pad_token_id;
    raw[3] = (pos >= 3) ? hist[0] : pad_token_id;

    int32_t comp[4];
    bool blocked = false;
#pragma unroll
    for (int s = 0; s < N; ++s) {
        if (pos < s || raw[s] == image_token_id || raw[s] < 0 || raw[s] >= vocab_size) {
            blocked = true;
        }
        comp[s] = blocked ? pad_comp_id : token_map[raw[s]];
    }

#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int64_t* mult = multipliers + l * N;
        const int64_t* prm  = primes + l * C;
        const int64_t* off  = offsets + l * C;
        int64_t* dst = (l == 0) ? out_l0 : out_l1;
        int64_t rolling = static_cast<int64_t>(comp[0]) * mult[0];
#pragma unroll
        for (int i = 1; i < N; ++i) {
            rolling ^= static_cast<int64_t>(comp[i]) * mult[i];
            const int base = (i - 1) * H;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const int64_t p = prm[base + h];
                int64_t rem = rolling % p;
                if (rem < 0) rem += p;
                dst[base + h] = rem + off[base + h];
            }
        }
    }
}

}  // namespace

// 1. Build SWA-128 causal indices [M, K1] from req_to_token
extern "C" __global__ void __launch_bounds__(128, 4)
dsv41_aql_build_swa_idx_kernel(Dsv41GlueBuildSwaIdxArgs a) {
    const int m = blockIdx.x;
    if (m >= a.M) return;
    const int req = a.req_slots[m];
    const int pos = a.positions[m];
    const int start = (pos - a.window_size + 1 > 0) ? (pos - a.window_size + 1) : 0;
    const int32_t* rrow = a.req_to_token + static_cast<size_t>(req) * a.req_stride;
    int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.K1;
    for (int k = threadIdx.x; k < a.K1; k += blockDim.x) {
        const int p = start + k;
        dst[k] = (p <= pos) ? rrow[p] : -1;
    }
}

// 2. Build short compressed KV indices [M, topk] when lmax <= INDEX_TOPK (512)
extern "C" __global__ void __launch_bounds__(256, 2)
dsv41_aql_build_comp_idx_short_kernel(Dsv41GlueBuildCompIdxShortArgs a) {
    const int m = blockIdx.x;
    if (m >= a.M) return;
    const int req = a.req_slots[m];
    const int pos = a.positions[m];
    const int rsh = (a.ratio == 2) ? 1 : 0;
    const int n_vis = (pos + 1) >> rsh;
    const int32_t* rrow = a.req_to_token + static_cast<size_t>(req) * a.req_stride;
    int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.topk;
    for (int j = threadIdx.x; j < a.topk; j += blockDim.x) {
        dst[j] = (j < n_vis) ? (rrow[j << rsh] >> rsh) : -1;
    }
}

// 3. Build DSpark Draft SWA-192 indices [B * block_size, K1]
extern "C" __global__ void __launch_bounds__(128, 4)
dsv41_aql_build_draft_swa_idx_kernel(Dsv41GlueBuildDraftSwaIdxArgs a) {
    const int m = blockIdx.x;
    if (m >= a.B * a.block_size) return;
    const int b = m / a.block_size;
    const int req = a.req_slots[b];
    const int apos = a.anchor_pos[b];
    const int start = (apos - a.window_size + 1 > 0) ? (apos - a.window_size + 1) : 0;
    const int win_len = (apos - start + 1 > 0) ? (apos - start + 1) : 0;
    const int32_t* rrow = a.req_to_token + static_cast<size_t>(req) * a.req_stride;
    const int32_t* drow = a.draft_slots + static_cast<size_t>(b) * a.block_size;
    int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.K1;
    for (int k = threadIdx.x; k < a.K1; k += blockDim.x) {
        if (k < win_len) {
            dst[k] = rrow[start + k];
        } else if (k < win_len + a.block_size) {
            dst[k] = drow[k - win_len];
        } else {
            dst[k] = -1;
        }
    }
}

// 4. Fused mHC 4-stream mean + direct write into dspark_feat[:, slot_idx, :]
//    Replaces 2 launches (mhc_stream_mean_bf16 + dspark_cat3_copy_bf16) AND skips sub_out round-trip!
extern "C" __global__ void __launch_bounds__(256, 2)
dsv41_aql_mhc_stream_mean_cat3_kernel(Dsv41GlueMhcStreamMeanCat3Args a) {
    const int m = blockIdx.x;
    if (m >= a.M) return;
    const int H = a.H;
    const uint16_t* base = a.x_hc + static_cast<size_t>(m) * 4ULL * H;
    uint16_t* dst = a.dst_3x + (static_cast<size_t>(m) * 3ULL + static_cast<size_t>(a.slot_idx)) * H;
    // Vectorized 4x uint32 (8 BF16) per thread when H is a multiple of 8 (H=5120 -> 640 vecs)
    const int n8 = H >> 3;
    const uint4* r0 = reinterpret_cast<const uint4*>(base + 0ULL * H);
    const uint4* r1 = reinterpret_cast<const uint4*>(base + 1ULL * H);
    const uint4* r2 = reinterpret_cast<const uint4*>(base + 2ULL * H);
    const uint4* r3 = reinterpret_cast<const uint4*>(base + 3ULL * H);
    uint4* out8 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        const uint4 v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
        uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
        uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
        uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
        uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
        uint32_t o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float lo = 0.25f * (d_bf16_to_f32(u0[k] & 0xFFFFu) + d_bf16_to_f32(u1[k] & 0xFFFFu) +
                                d_bf16_to_f32(u2[k] & 0xFFFFu) + d_bf16_to_f32(u3[k] & 0xFFFFu));
            float hi = 0.25f * (d_bf16_to_f32(u0[k] >> 16) + d_bf16_to_f32(u1[k] >> 16) +
                                d_bf16_to_f32(u2[k] >> 16) + d_bf16_to_f32(u3[k] >> 16));
            o[k] = static_cast<uint32_t>(d_f32_to_bf16(lo)) | (static_cast<uint32_t>(d_f32_to_bf16(hi)) << 16);
        }
        out8[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// 5. Direct GPU-resident Greedy Verify Bridge (1 WG x 64T):
//    - Computes exact greedy acceptance per request `b in 0..B-1`.
//    - Masks rejected commit KV slots to -1.
//    - Writes draft_ids/draft_pos/draft_loc directly into disjoint draft buffers (ZERO D2D copies!).
//    - Optionally appends accepted tokens & counts to burst ring buffer and updates engram_hist_dev
//      so multi-step AQL bursts run completely on-GPU!
extern "C" __global__ void __launch_bounds__(64, 1)
dsv41_aql_greedy_verify_bridge_kernel(Dsv41GlueVerifyBridgeArgs a) {
    const int b = threadIdx.x;
    if (b >= a.B) return;
    const int base = b * a.W;
    int acc = a.W;
    for (int j = 0; j < a.W - 1; ++j) {
        if (static_cast<int32_t>(a.target_argmax[base + j]) != a.verify_ids[base + j + 1]) {
            acc = j + 1;
            break;
        }
    }
    for (int j = 0; j < a.W; ++j) {
        a.commit_loc_out[base + j] = (j < acc) ? a.verify_loc[base + j] : -1;
    }
    const int64_t anchor_tok = a.target_argmax[base + acc - 1];
    const int32_t anchor_pos = a.verify_pos[base] + acc - 1;
    const int32_t rslot = a.verify_req[base];
    a.draft_req_slots_out[b] = rslot;
    a.draft_anchor_pos_out[b] = anchor_pos;
    a.markov_anchors_out[b] = anchor_tok;

    const int dbase = b * a.draft_block;
    for (int j = 0; j < a.draft_block; ++j) {
        a.draft_ids_out[dbase + j] = (j == 0) ? static_cast<int32_t>(anchor_tok) : a.noise_tok;
        a.draft_pos_out[dbase + j] = anchor_pos + 1 + j;
        a.draft_loc_out[dbase + j] = a.draft_tmp_base + dbase + j;
    }

    // Optional multi-step burst trace & Engram predecessor shift
    if (a.burst_step_idx != nullptr) {
        const int s = a.burst_step_idx[0];
        if (s >= 0 && s < DSV41_AQL_MAX_BURST_STEPS) {
            if (a.burst_acc_counts != nullptr) {
                a.burst_acc_counts[s * a.B + b] = acc;
            }
            if (a.burst_acc_tokens != nullptr) {
                int32_t* dst = a.burst_acc_tokens + (s * a.B + b) * a.W;
                for (int j = 0; j < a.W; ++j) {
                    dst[j] = (j < acc) ? static_cast<int32_t>(a.target_argmax[base + j]) : -1;
                }
            }
            if (a.burst_anchor_pos_hist != nullptr) {
                a.burst_anchor_pos_hist[s * a.B + b] = anchor_pos;
            }
        }
    }
    if (a.engram_hist_dev != nullptr) {
        // Shift verify_ids[base + 0 .. acc-1] into oldest-first 3-token history.
        // After this step, the next verify row 0 is at `pos = anchor_pos + 1`,
        // whose 3 predecessors are the last 3 tokens ending at `anchor_pos` = verify_ids[base + acc - 1]!
        int32_t* h = a.engram_hist_dev + b * 4;
        int32_t h0 = h[0], h1 = h[1], h2 = h[2];
        for (int j = 0; j < acc; ++j) {
            h0 = h1;
            h1 = h2;
            h2 = a.verify_ids[base + j];
        }
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
}

// 6. GPU-Resident Multi-Step Burst Advance + Engram Hasher (1 WG x 64T):
//    Runs right after `markov_draft` at the end of every burst step `s`.
//    Assembles step `s+1`'s verify_ids, verify_pos, verify_loc, verify_req, verify_c2_loc,
//    tv_cand, AND computes exact Engram hashes `eng_h0_out` / `eng_h1_out` completely on GPU!
extern "C" __global__ void __launch_bounds__(64, 1)
dsv41_aql_burst_step_advance_kernel(Dsv41GlueBurstAdvanceArgs a) {
    const int tid = threadIdx.x;
    const int total_rows = a.B * a.W;
    // Phase 1: lane `b < B` populates row metadata for request `b`
    if (tid < a.B) {
        const int b = tid;
        const int base = b * a.W;
        const int dbase = b * a.draft_block;
        const int32_t rslot = a.draft_req_slots[b];
        const int32_t start = a.draft_anchor_pos[b] + 1;  // pos of anchor token = committed_len
        const int32_t* rrow = a.req_to_token + static_cast<size_t>(rslot) * a.req_stride;
        const int32_t anchor = static_cast<int32_t>(a.markov_anchors[b]);

        for (int j = 0; j < a.W; ++j) {
            const int row = base + j;
            const int32_t tok = (j == 0) ? anchor : static_cast<int32_t>(a.markov_draft_out[dbase + j - 1]);
            const int32_t p = start + j;
            const int32_t sl = (p >= 0 && p < a.req_stride) ? rrow[p] : 0;
            a.verify_ids[row] = tok;
            a.verify_pos[row] = p;
            a.verify_loc[row] = sl;
            a.verify_req[row] = rslot;
            a.verify_c2_loc[row] = (p & 1) ? sl : 0;
            a.tv_cand[row] = (j + 1 < a.W) ? a.markov_draft_out[dbase + j] : -1LL;
        }
    }
    if (tid == 0 && a.burst_step_idx != nullptr) {
        a.burst_step_idx[0] = a.burst_step_idx[0] + 1;
    }
    __syncthreads();

    // Phase 2 (optional): 1 thread per verify row computes exact Engram hashes when requested
    if (a.eng_token_map != nullptr && a.eng_h0_out != nullptr && tid < total_rows) {
        const int row = tid;
        const int b = row / a.W;
        const int j = row - b * a.W;
        const int base = b * a.W;
        const int32_t* hb = a.engram_hist_dev + b * 4;
        // Reconstruct oldest-first 3 predecessors for row j from hb[0..2] + verify_ids[base..base+j-1]
        int32_t hist[3];
        if (j == 0) {
            hist[0] = hb[0]; hist[1] = hb[1]; hist[2] = hb[2];
        } else if (j == 1) {
            hist[0] = hb[1]; hist[1] = hb[2]; hist[2] = a.verify_ids[base + 0];
        } else if (j == 2) {
            hist[0] = hb[2]; hist[1] = a.verify_ids[base + 0]; hist[2] = a.verify_ids[base + 1];
        } else {
            hist[0] = a.verify_ids[base + j - 3];
            hist[1] = a.verify_ids[base + j - 2];
            hist[2] = a.verify_ids[base + j - 1];
        }
        compute_engram_hash_row(
            a.verify_ids[row], a.verify_pos[row], hist,
            a.eng_token_map, a.eng_multipliers, a.eng_primes, a.eng_offsets,
            a.eng_h0_out + static_cast<size_t>(row) * DSV41_AQL_ENGRAM_COLS,
            a.eng_h1_out + static_cast<size_t>(row) * DSV41_AQL_ENGRAM_COLS,
            a.vocab_size, a.pad_token_id, a.pad_comp_id, a.image_token_id);
    }
}

// 7. Standalone GPU Engram Hasher for single-step verify/decode (eliminates host hashing + 2x H2D uploads!)
extern "C" __global__ void __launch_bounds__(64, 1)
dsv41_aql_compute_engram_hashes_kernel(Dsv41GlueComputeEngramHashesArgs a) {
    const int row = threadIdx.x;
    const int total_rows = a.B * a.W;
    if (row >= total_rows) return;
    const int b = row / a.W;
    const int j = row - b * a.W;
    const int base = b * a.W;
    const int32_t* hb = a.engram_hist_dev + b * 4;
    int32_t hist[3];
    if (j == 0) {
        hist[0] = hb[0]; hist[1] = hb[1]; hist[2] = hb[2];
    } else if (j == 1) {
        hist[0] = hb[1]; hist[1] = hb[2]; hist[2] = a.verify_ids[base + 0];
    } else if (j == 2) {
        hist[0] = hb[2]; hist[1] = a.verify_ids[base + 0]; hist[2] = a.verify_ids[base + 1];
    } else {
        hist[0] = a.verify_ids[base + j - 3];
        hist[1] = a.verify_ids[base + j - 2];
        hist[2] = a.verify_ids[base + j - 1];
    }
    compute_engram_hash_row(
        a.verify_ids[row], a.verify_pos[row], hist,
        a.eng_token_map, a.eng_multipliers, a.eng_primes, a.eng_offsets,
        a.eng_h0_out + static_cast<size_t>(row) * DSV41_AQL_ENGRAM_COLS,
        a.eng_h1_out + static_cast<size_t>(row) * DSV41_AQL_ENGRAM_COLS,
        a.vocab_size, a.pad_token_id, a.pad_comp_id, a.image_token_id);
}

// ============================================================================
// HSA AQL Runtime Infrastructure & Multi-Program Cache
// ============================================================================

namespace {

struct KernelDesc {
    uint64_t obj = 0;
    uint32_t grp = 0;
    uint32_t prv = 0;
    uint32_t arg_sz = 0;
    int32_t  cov5_off = 0;  // byte offset of AMDGPU cov5 hidden args (0 = none)
};

// Exact AMDGPU code-object v5 hidden kernargs layout (verified via llvm-readelf --notes):
struct Cov5HiddenArgs {
    uint32_t block_count_x;
    uint32_t block_count_y;
    uint32_t block_count_z;
    uint16_t group_size_x;
    uint16_t group_size_y;
    uint16_t group_size_z;
    uint16_t remainder_x;
    uint16_t remainder_y;
    uint16_t remainder_z;
    uint64_t reserved0[2];
    uint64_t global_offset_x;
    uint64_t global_offset_y;
    uint64_t global_offset_z;
    uint16_t grid_dims;
    uint16_t reserved1[3];
};
static_assert(sizeof(Cov5HiddenArgs) == 72, "Cov5HiddenArgs size must match AMDGPU cov5 ABI");

// Max kernarg size across all DeepSeek-V4.1 kernels is 856 bytes (tail_plus_next_front)
// and 648 bytes (sharded_accept with cov5 hidden args). 1024-byte aligned slots fit all cleanly!
struct alignas(64) Dsv41KernArgSlot {
    uint8_t bytes[1024];
};

struct alignas(16) AqlOpDesc {
    uint64_t kobj;
    uint64_t karg;
    uint32_t gx, gy, gz;
    uint16_t wg_x, dims;
    uint32_t prv, grp;
    uint16_t barrier;
    uint16_t rel_scope;
    uint16_t acq_scope;
    uint16_t kid;
};

struct CompiledAqlProgram {
    bool finalized = false;
    std::vector<AqlOpDesc> h_ops[NGPU];
    std::vector<Dsv41KernArgSlot> staged_ka[NGPU];
    Dsv41KernArgSlot* d_ka[NGPU]{};
    size_t ka_cap[NGPU]{};
};

struct Dsv41AqlCtx {
    hsa_agent_t gpu[NGPU]{};
    hsa_queue_t* q[NGPU]{};
    hsa_signal_t sig[NGPU]{};
    std::vector<hsa_executable_t> exes[NGPU];
    KernelDesc kt[NGPU][DK_KERNEL_COUNT]{};

    std::mutex prog_mu;
    int next_prog_id = 1;
    std::unordered_map<int, std::unique_ptr<CompiledAqlProgram>> progs;
};

static Dsv41AqlCtx* g_ctx = nullptr;

struct HsaGpuList {
    std::vector<hsa_agent_t> devs;
};

static hsa_status_t find_gpu_cb(hsa_agent_t a, void* data) {
    hsa_device_type_t t;
    hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU) {
        reinterpret_cast<HsaGpuList*>(data)->devs.push_back(a);
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_executable_t load_elf_and_bind_guard(
    int gpu_idx, hsa_agent_t gpu, const char* path, void* pinned_guard_u32_32) {
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "[dsv41_aql] FATAL: cannot open ELF %s\n", path);
        return {0};
    }
    std::fseek(f, 0, SEEK_END);
    size_t sz = static_cast<size_t>(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(sz);
    if (std::fread(buf.data(), 1, sz, f) != sz) {
        std::fclose(f);
        return {0};
    }
    std::fclose(f);

    hsa_code_object_reader_t rdr{};
    hsa_status_t st = hsa_code_object_reader_create_from_memory(buf.data(), buf.size(), &rdr);
    if (st != HSA_STATUS_SUCCESS) {
        std::fprintf(stderr, "[dsv41_aql] FATAL: reader_create failed for %s (%d)\n", path, int(st));
        return {0};
    }
    hsa_executable_t exe{};
    hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &exe);
    st = hsa_executable_load_agent_code_object(exe, gpu, rdr, nullptr, nullptr);
    (void)hsa_code_object_reader_destroy(rdr);
    if (st != HSA_STATUS_SUCCESS) {
        std::fprintf(stderr, "[dsv41_aql] FATAL: load_agent_code_object %s failed %d\n", path, int(st));
        (void)hsa_executable_destroy(exe);
        return {0};
    }
    hsa_executable_freeze(exe, nullptr);

    // Bind pinned host guard pointer into `_ZN10tile_guardL5g_recE` if present in this ELF!
    if (pinned_guard_u32_32 != nullptr) {
        hsa_executable_symbol_t gsym{};
        if (hsa_executable_get_symbol_by_name(exe, "_ZN10tile_guardL5g_recE", &gpu, &gsym) == HSA_STATUS_SUCCESS) {
            uint64_t addr = 0;
            hsa_executable_symbol_get_info(gsym, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_ADDRESS, &addr);
            if (addr != 0) {
                (void)hipSetDevice(gpu_idx);
                uint64_t val = reinterpret_cast<uint64_t>(pinned_guard_u32_32);
                (void)hipMemcpy(reinterpret_cast<void*>(addr), &val, sizeof(uint64_t), hipMemcpyHostToDevice);
            }
        }
    }
    return exe;
}

static KernelDesc load_kd(hsa_executable_t exe, hsa_agent_t gpu, const char* sym_name, int32_t cov5_off = 0) {
    hsa_executable_symbol_t sym{};
    if (hsa_executable_get_symbol_by_name(exe, sym_name, &gpu, &sym) != HSA_STATUS_SUCCESS) {
        std::fprintf(stderr, "[dsv41_aql] WARN: missing symbol %s\n", sym_name);
        return {};
    }
    KernelDesc kd{};
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kd.obj);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &kd.grp);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &kd.prv);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kd.arg_sz);
    kd.cov5_off = cov5_off;
    return kd;
}

static void host_emit_aql_program(
    hsa_queue_t* q, hsa_signal_t comp_sig, const AqlOpDesc* ops, size_t n_ops, int n_steps) {
    if (!ops || n_ops == 0 || n_steps <= 0) return;
    const uint64_t total_pkts = uint64_t(n_ops) * uint64_t(n_steps);
    const uint64_t mask = uint64_t(q->size) - 1ULL;
    auto* ring = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(q->base_address);
    hsa_signal_store_screlease(comp_sig, 1);
    const uint64_t base = hsa_queue_add_write_index_relaxed(q, total_pkts);
    while (base + total_pkts - hsa_queue_load_read_index_scacquire(q) >= q->size) {
        __builtin_ia32_pause();
    }
    uint64_t idx = base;
    for (int s = 0; s < n_steps; ++s) {
        for (size_t i = 0; i < n_ops; ++i) {
            const AqlOpDesc& op = ops[i];
            const bool is_last = (s == n_steps - 1) && (i + 1 == n_ops);
            hsa_kernel_dispatch_packet_t* pkt = &ring[idx & mask];
            pkt->setup = uint16_t(op.dims) << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
            pkt->workgroup_size_x = op.wg_x;
            pkt->workgroup_size_y = 1;
            pkt->workgroup_size_z = 1;
            pkt->reserved0 = 0;
            pkt->grid_size_x = op.gx * uint32_t(op.wg_x);
            pkt->grid_size_y = op.gy;
            pkt->grid_size_z = op.gz;
            pkt->private_segment_size = op.prv;
            pkt->group_segment_size = op.grp;
            pkt->kernel_object = op.kobj;
            pkt->kernarg_address = reinterpret_cast<void*>(op.karg);
            pkt->reserved2 = 0;
            pkt->completion_signal = is_last ? comp_sig : hsa_signal_t{0};
            const uint16_t rel = is_last ? uint16_t(HSA_FENCE_SCOPE_SYSTEM) : op.rel_scope;
            const uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
                               | ((op.barrier ? 1u : 0u) << HSA_PACKET_HEADER_BARRIER)
                               | (op.acq_scope << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
                               | (rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
            __atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);
            ++idx;
        }
    }
    hsa_signal_store_screlease(q->doorbell_signal, int64_t(base + total_pkts - 1ULL));
}

static void free_program_device_mem(CompiledAqlProgram& p) {
    for (int g = 0; g < NGPU; ++g) {
        if (p.d_ka[g]) {
            (void)hipSetDevice(g);
            (void)hipFree(p.d_ka[g]);
            p.d_ka[g] = nullptr;
            p.ka_cap[g] = 0;
        }
    }
}

}  // namespace

// ============================================================================
// Public C ABI
// ============================================================================

extern "C" int dsv41_aql_init(
    const char* aux_fused_elf,
    const char* compress_index_elf,
    const char* fp8_block32_elf,
    const char* mxfp4_moe_elf,
    const char* sparse_attn_elf,
    const char* tv_w8a16_elf,
    const char* markov_draft_elf,
    const char* self_glue_elf,
    void* pinned_guard_u32_32) {
    if (g_ctx) return 0;

    hsa_status_t st = hsa_init();
    if (st != HSA_STATUS_SUCCESS) {
        std::fprintf(stderr, "[dsv41_aql] FATAL: hsa_init failed (%d)\n", int(st));
        return -1;
    }
    HsaGpuList gpus;
    hsa_iterate_agents(find_gpu_cb, &gpus);
    if (static_cast<int>(gpus.devs.size()) < NGPU) {
        std::fprintf(stderr, "[dsv41_aql] FATAL: need %d GPUs, found %zu\n", NGPU, gpus.devs.size());
        return -2;
    }

    auto ctx = std::make_unique<Dsv41AqlCtx>();
    for (int g = 0; g < NGPU; ++g) {
        (void)hipSetDevice(g);
        ctx->gpu[g] = gpus.devs[g];
        // 16384-packet ring accommodates 8-step bursts (~1500 pkts) with huge headroom
        st = hsa_queue_create(ctx->gpu[g], 16384, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr,
                              UINT32_MAX, UINT32_MAX, &ctx->q[g]);
        if (st != HSA_STATUS_SUCCESS) {
            std::fprintf(stderr, "[dsv41_aql] FATAL: hsa_queue_create GPU %d failed (%d)\n", g, int(st));
            return -3;
        }
        (void)hsa_amd_queue_set_priority(ctx->q[g], HSA_AMD_QUEUE_PRIORITY_HIGH);
        st = hsa_signal_create(0, 0, nullptr, &ctx->sig[g]);
        if (st != HSA_STATUS_SUCCESS) {
            std::fprintf(stderr, "[dsv41_aql] FATAL: hsa_signal_create GPU %d failed (%d)\n", g, int(st));
            return -4;
        }

        hsa_executable_t e_aux  = load_elf_and_bind_guard(g, ctx->gpu[g], aux_fused_elf, pinned_guard_u32_32);
        hsa_executable_t e_cmp  = load_elf_and_bind_guard(g, ctx->gpu[g], compress_index_elf, pinned_guard_u32_32);
        hsa_executable_t e_fp8  = load_elf_and_bind_guard(g, ctx->gpu[g], fp8_block32_elf, pinned_guard_u32_32);
        hsa_executable_t e_moe  = load_elf_and_bind_guard(g, ctx->gpu[g], mxfp4_moe_elf, pinned_guard_u32_32);
        hsa_executable_t e_sa   = load_elf_and_bind_guard(g, ctx->gpu[g], sparse_attn_elf, pinned_guard_u32_32);
        hsa_executable_t e_tv   = load_elf_and_bind_guard(g, ctx->gpu[g], tv_w8a16_elf, pinned_guard_u32_32);
        hsa_executable_t e_mkv  = load_elf_and_bind_guard(g, ctx->gpu[g], markov_draft_elf, pinned_guard_u32_32);
        hsa_executable_t e_glue = load_elf_and_bind_guard(g, ctx->gpu[g], self_glue_elf, nullptr);
        ctx->exes[g] = {e_aux, e_cmp, e_fp8, e_moe, e_sa, e_tv, e_mkv, e_glue};
        for (auto e : ctx->exes[g]) {
            if (e.handle == 0) return -5;
        }

        auto* kt = ctx->kt[g];
        auto lk = [&](int kid, hsa_executable_t e, const char* sym, int32_t cov5_off = 0) {
            kt[kid] = load_kd(e, ctx->gpu[g], sym, cov5_off);
        };

        // 1. dsv41_aux_fused.elf
        lk(DK_AUX_EMBED_XGMI_HC,             e_aux, "_ZN15dsv41_aux_fused26dsv41_embed_xgmi_hc_kernelENS_17EmbedXgmiHcParamsE.kd");
        lk(DK_AUX_ENGRAM_GATHER_LOCAL_FP8,   e_aux, "_ZN15dsv41_aux_fused32dsv41_engram_gather_local_kernelILb0EEEvNS_22EngramGatherXgmiParamsE.kd");
        lk(DK_AUX_ENGRAM_GATHER_LOCAL_FP4,   e_aux, "_ZN15dsv41_aux_fused32dsv41_engram_gather_local_kernelILb1EEEvNS_22EngramGatherXgmiParamsE.kd");
        lk(DK_AUX_ENGRAM_GATHER_XGMI_FP8,    e_aux, "_ZN15dsv41_aux_fused31dsv41_engram_gather_xgmi_kernelILb0EEEvNS_22EngramGatherXgmiParamsE.kd", 136);
        lk(DK_AUX_ENGRAM_GATHER_XGMI_FP4,    e_aux, "_ZN15dsv41_aux_fused31dsv41_engram_gather_xgmi_kernelILb1EEEvNS_22EngramGatherXgmiParamsE.kd", 136);
        lk(DK_AUX_ENGRAM_GATE_XGMI,          e_aux, "_ZN15dsv41_aux_fused29dsv41_engram_gate_xgmi_kernelENS_20EngramGateXgmiParamsE.kd");
        lk(DK_AUX_MHC_COMBINE_RMSNORM,       e_aux, "_ZN15dsv41_aux_fused32dsv41_mhc_combine_rmsnorm_kernelENS_23MhcCombineRmsnormParamsE.kd");
        lk(DK_AUX_DSPARK_COMMIT_KV_M1,       e_aux, "_ZN15dsv41_aux_fused36dsv41_dspark_commit_kv_3stage_kernelILi1EEEvNS_26DsparkCommitKv3StageParamsE.kd");
        lk(DK_AUX_DSPARK_COMMIT_KV_M2,       e_aux, "_ZN15dsv41_aux_fused36dsv41_dspark_commit_kv_3stage_kernelILi2EEEvNS_26DsparkCommitKv3StageParamsE.kd");
        lk(DK_AUX_DSPARK_COMMIT_KV_M3,       e_aux, "_ZN15dsv41_aux_fused36dsv41_dspark_commit_kv_3stage_kernelILi3EEEvNS_26DsparkCommitKv3StageParamsE.kd");
        lk(DK_AUX_DSPARK_SHARDED_ACCEPT_F32, e_aux, "_ZN15dsv41_aux_fused39dsv41_dspark_sharded_accept_xgmi_kernelILb1EEEvNS_29DsparkShardedAcceptXgmiParamsE.kd", 392);
        lk(DK_AUX_DSPARK_SHARDED_ACCEPT_BF16,e_aux, "_ZN15dsv41_aux_fused39dsv41_dspark_sharded_accept_xgmi_kernelILb0EEEvNS_29DsparkShardedAcceptXgmiParamsE.kd", 392);

        // 2. dsv41_compress_index.elf
        lk(DK_C1_COMPRESS_M1,        e_cmp, "_ZN20dsv41_compress_index26c1_compress_1launch_kernelILi1EEEvNS_13C1FusedParamsE.kd");
        lk(DK_C1_COMPRESS_M2,        e_cmp, "_ZN20dsv41_compress_index26c1_compress_1launch_kernelILi2EEEvNS_13C1FusedParamsE.kd");
        lk(DK_C1_COMPRESS_M3,        e_cmp, "_ZN20dsv41_compress_index26c1_compress_1launch_kernelILi3EEEvNS_13C1FusedParamsE.kd");
        lk(DK_C2_COMPRESS_M1,        e_cmp, "_ZN20dsv41_compress_index26c2_compress_1launch_kernelILi1EEEvNS_13C2FusedParamsE.kd");
        lk(DK_C2_COMPRESS_M2,        e_cmp, "_ZN20dsv41_compress_index26c2_compress_1launch_kernelILi2EEEvNS_13C2FusedParamsE.kd");
        lk(DK_C2_COMPRESS_M3,        e_cmp, "_ZN20dsv41_compress_index26c2_compress_1launch_kernelILi3EEEvNS_13C2FusedParamsE.kd");
        lk(DK_RAD_1LAUNCH_M1,        e_cmp, "_ZN10rad_idx_v322rad_idx_1launch_kernelILi1EEEvNS_19RadIdx1LaunchParamsE.kd");
        lk(DK_RAD_WQB_QW_M1,         e_cmp, "_ZN10rad_idx_v321rad_idx_wqb_qw_kernelILi1EEEvNS_17RadIdxWqbQwParamsE.kd");
        lk(DK_RAD_WQB_QW_M2,         e_cmp, "_ZN10rad_idx_v321rad_idx_wqb_qw_kernelILi2EEEvNS_17RadIdxWqbQwParamsE.kd");
        lk(DK_RAD_WQB_QW_M3,         e_cmp, "_ZN10rad_idx_v321rad_idx_wqb_qw_kernelILi3EEEvNS_17RadIdxWqbQwParamsE.kd");
        lk(DK_RAD_LOGITS_FULL_G1,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi1EEEvNS_18RadIdxLogitsParamsE.kd");
        lk(DK_RAD_LOGITS_FULL_G2,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi2EEEvNS_18RadIdxLogitsParamsE.kd");
        lk(DK_RAD_LOGITS_FULL_G3,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi3EEEvNS_18RadIdxLogitsParamsE.kd");
        lk(DK_RAD_LOGITS_FULL_G6,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi6EEEvNS_18RadIdxLogitsParamsE.kd");
        lk(DK_RAD_LOGITS_CAND_G1,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb1ELi1EEEvNS_18RadIdxLogitsParamsE.kd");
        lk(DK_RAD_TOPK_FULL_S1,      e_cmp, "_ZN10rad_idx_v327rad_parallel_topk_v3_kernelILb0ELb0EEEvNS_23RadParallelTopKV3ParamsE.kd");
        lk(DK_RAD_TOPK_CAND_S1,      e_cmp, "_ZN10rad_idx_v327rad_parallel_topk_v3_kernelILb1ELb0EEEvNS_23RadParallelTopKV3ParamsE.kd");
        lk(DK_RAD_TOPK_FULL_SM,      e_cmp, "_ZN10rad_idx_v327rad_parallel_topk_v3_kernelILb0ELb1EEEvNS_23RadParallelTopKV3ParamsE.kd", 160);
        lk(DK_RAD_TOPK_CAND_SM,      e_cmp, "_ZN10rad_idx_v327rad_parallel_topk_v3_kernelILb1ELb1EEEvNS_23RadParallelTopKV3ParamsE.kd", 160);

        // 3. dsv41_fp8_block32.elf
        lk(DK_FP8_ATTN_FRONT_1280_M1, e_fp8, "_ZN13dsv41_fp8_b3239dsv41_fp8_b32_attn_front_1launch_kernelILi1ELi1280ELi5ELi8ELi5ELb1EEEvNS_20AttnFrontFusedParamsE.kd");
        lk(DK_FP8_ATTN_FRONT_1280_N1, e_fp8, "_ZN13dsv41_fp8_b3239dsv41_fp8_b32_attn_front_1launch_kernelILi1ELi1280ELi5ELi8ELi5ELb0EEEvNS_20AttnFrontFusedParamsE.kd");
        lk(DK_FP8_ATTN_FRONT_1280_N2, e_fp8, "_ZN13dsv41_fp8_b3239dsv41_fp8_b32_attn_front_1launch_kernelILi2ELi1280ELi5ELi8ELi5ELb0EEEvNS_20AttnFrontFusedParamsE.kd");
        lk(DK_FP8_ATTN_FRONT_1280_N3, e_fp8, "_ZN13dsv41_fp8_b3239dsv41_fp8_b32_attn_front_1launch_kernelILi3ELi1280ELi5ELi8ELi5ELb0EEEvNS_20AttnFrontFusedParamsE.kd");
        lk(DK_FP8_LINEAR_NC_1_4_2,    e_fp8, "_ZN13dsv41_fp8_b3230dsv41_fp8_b32_linear_nc_kernelILi1ELi4ELi2EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_NC_1_6_4,    e_fp8, "_ZN13dsv41_fp8_b3230dsv41_fp8_b32_linear_nc_kernelILi1ELi6ELi4EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_NC_1_8_4,    e_fp8, "_ZN13dsv41_fp8_b3230dsv41_fp8_b32_linear_nc_kernelILi1ELi8ELi4EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_NC_2_4_4,    e_fp8, "_ZN13dsv41_fp8_b3230dsv41_fp8_b32_linear_nc_kernelILi2ELi4ELi4EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_NC_3_4_4,    e_fp8, "_ZN13dsv41_fp8_b3230dsv41_fp8_b32_linear_nc_kernelILi3ELi4ELi4EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_SK6_N1,      e_fp8, "_ZN13dsv41_fp8_b3233dsv41_fp8_b32_linear_sk_nc_kernelILi1ELi4ELi4ELi6EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_SK6_N2,      e_fp8, "_ZN13dsv41_fp8_b3233dsv41_fp8_b32_linear_sk_nc_kernelILi2ELi4ELi4ELi6EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_SK6_N3,      e_fp8, "_ZN13dsv41_fp8_b3233dsv41_fp8_b32_linear_sk_nc_kernelILi3ELi4ELi4ELi6EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_SK6_RED_NORM,e_fp8, "_ZN13dsv41_fp8_b3246dsv41_fp8_b32_linear_sk_reduce_norm5120_kernelILi6EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_SK6_RED,     e_fp8, "_ZN13dsv41_fp8_b3237dsv41_fp8_b32_linear_sk_reduce_kernelILi6EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_NC_1_8_2,    e_fp8, "_ZN13dsv41_fp8_b3230dsv41_fp8_b32_linear_nc_kernelILi1ELi8ELi2EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_NC_2_8_2,    e_fp8, "_ZN13dsv41_fp8_b3230dsv41_fp8_b32_linear_nc_kernelILi2ELi8ELi2EEEvNS_12LinearParamsE.kd");
        lk(DK_FP8_LINEAR_NC_3_8_2,    e_fp8, "_ZN13dsv41_fp8_b3230dsv41_fp8_b32_linear_nc_kernelILi3ELi8ELi2EEEvNS_12LinearParamsE.kd");
        lk(DK_BF16_LMH_K128N_F32,     e_fp8, "_ZN13dsv41_fp8_b3231dsv41_bf16_lm_head_k128n_kernelILi2ELb1EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_K128N_BF16,    e_fp8, "_ZN13dsv41_fp8_b3231dsv41_bf16_lm_head_k128n_kernelILi2ELb0EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N1_C4_F32,     e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi1ELi4ELb1EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N2_C4_F32,     e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi2ELi4ELb1EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N3_C4_F32,     e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi3ELi4ELb1EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N1_C4_BF16,    e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi1ELi4ELb0EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N2_C4_BF16,    e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi2ELi4ELb0EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N3_C4_BF16,    e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi3ELi4ELb0EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N1_C1_F32,     e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi1ELi1ELb1EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N2_C1_F32,     e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi2ELi1ELb1EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N3_C1_F32,     e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi3ELi1ELb1EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N1_C1_BF16,    e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi1ELi1ELb0EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N2_C1_BF16,    e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi2ELi1ELb0EEEvNS_16Bf16LmHeadParamsE.kd");
        lk(DK_BF16_LMH_N3_C1_BF16,    e_fp8, "_ZN13dsv41_fp8_b3225dsv41_bf16_lm_head_kernelILi3ELi1ELb0EEEvNS_16Bf16LmHeadParamsE.kd");

        // 4. dsv41_mxfp4_moe.elf
        lk(DK_MOE_TAIL_M1,       e_moe, "_ZN9dsv41_moe34dsv41_layer_tail_persistent_kernelILi1ELb1EEEvNS_19LayerTailAttnParamsENS_13GroupedParamsENS_16FusedArMhcParamsE.kd");
        lk(DK_MOE_TAIL_N1,       e_moe, "_ZN9dsv41_moe34dsv41_layer_tail_persistent_kernelILi1ELb0EEEvNS_19LayerTailAttnParamsENS_13GroupedParamsENS_16FusedArMhcParamsE.kd");
        lk(DK_MOE_TAIL_N2,       e_moe, "_ZN9dsv41_moe34dsv41_layer_tail_persistent_kernelILi2ELb0EEEvNS_19LayerTailAttnParamsENS_13GroupedParamsENS_16FusedArMhcParamsE.kd");
        lk(DK_MOE_TAIL_N3,       e_moe, "_ZN9dsv41_moe34dsv41_layer_tail_persistent_kernelILi3ELb0EEEvNS_19LayerTailAttnParamsENS_13GroupedParamsENS_16FusedArMhcParamsE.kd");
        lk(DK_MOE_CROSS_TAIL_M1, e_moe, "_ZN11dsv41_cross33dsv41_tail_plus_next_front_kernelILi1ELb1EEEvN9dsv41_moe19LayerTailAttnParamsENS1_13GroupedParamsENS1_16FusedArMhcParamsENS_19NextAttnFrontParamsE.kd");
        lk(DK_MOE_CROSS_TAIL_N1, e_moe, "_ZN11dsv41_cross33dsv41_tail_plus_next_front_kernelILi1ELb0EEEvN9dsv41_moe19LayerTailAttnParamsENS1_13GroupedParamsENS1_16FusedArMhcParamsENS_19NextAttnFrontParamsE.kd");
        lk(DK_MOE_CROSS_TAIL_N2, e_moe, "_ZN11dsv41_cross33dsv41_tail_plus_next_front_kernelILi2ELb0EEEvN9dsv41_moe19LayerTailAttnParamsENS1_13GroupedParamsENS1_16FusedArMhcParamsENS_19NextAttnFrontParamsE.kd");
        lk(DK_MOE_CROSS_TAIL_N3, e_moe, "_ZN11dsv41_cross33dsv41_tail_plus_next_front_kernelILi3ELb0EEEvN9dsv41_moe19LayerTailAttnParamsENS1_13GroupedParamsENS1_16FusedArMhcParamsENS_19NextAttnFrontParamsE.kd");

        // 5. dsv41_sparse_attn.elf
        lk(DK_SA_SHARED_KV_DRAFT,  e_sa, "_ZN17dsv41_sparse_attn34dsv41_sparse_attn_shared_kv_kernelILi5ELi12ELb0EEEvNS_6ParamsE.kd");
        lk(DK_SA_SHARED_KV_VERIFY, e_sa, "_ZN17dsv41_sparse_attn34dsv41_sparse_attn_shared_kv_kernelILi6ELi9ELb1EEEvNS_6ParamsE.kd");
        lk(DK_SA_DUAL_1PASS,       e_sa, "_ZN17dsv41_sparse_attn35dsv41_sparse_attn_dual_1pass_kernelENS_6ParamsE.kd");
        lk(DK_SA_MAIN_1SPLIT,      e_sa, "_ZN17dsv41_sparse_attn29dsv41_sparse_attn_main_kernelILb1ELb0ELi0EEEvNS_6ParamsE.kd");
        lk(DK_SA_SWA128_4S_P2,     e_sa, "_ZN17dsv41_sparse_attn39dsv41_sparse_attn_swa128_4s_pipe_kernelILi2EEEvNS_6ParamsE.kd");
        lk(DK_SA_SWA128_4S_P3,     e_sa, "_ZN17dsv41_sparse_attn39dsv41_sparse_attn_swa128_4s_pipe_kernelILi3EEEvNS_6ParamsE.kd");
        lk(DK_SA_ASYM_DUAL_B32_S4, e_sa, "_ZN17dsv41_sparse_attn34dsv41_sparse_attn_asym_dual_kernelILb0ELi4EEEvNS_6ParamsE.kd");
        lk(DK_SA_ASYM_DUAL_B16_S8, e_sa, "_ZN17dsv41_sparse_attn34dsv41_sparse_attn_asym_dual_kernelILb1ELi8EEEvNS_6ParamsE.kd");
        lk(DK_SA_ASYM_DUAL_B32_S8, e_sa, "_ZN17dsv41_sparse_attn34dsv41_sparse_attn_asym_dual_kernelILb0ELi8EEEvNS_6ParamsE.kd");
        lk(DK_SA_SWA_1TILE_S8,     e_sa, "_ZN17dsv41_sparse_attn34dsv41_sparse_attn_swa_1tile_kernelILi8EEEvNS_6ParamsE.kd");
        lk(DK_SA_SWA_1TILE_S12,    e_sa, "_ZN17dsv41_sparse_attn34dsv41_sparse_attn_swa_1tile_kernelILi12EEEvNS_6ParamsE.kd");
        lk(DK_SA_TILE16_FUSED_S8,  e_sa, "_ZN17dsv41_sparse_attn31dsv41_sparse_attn_tile16_kernelILb1ELi8EEEvNS_6ParamsE.kd");
        lk(DK_SA_TILE16_FUSED_S16, e_sa, "_ZN17dsv41_sparse_attn31dsv41_sparse_attn_tile16_kernelILb1ELi16EEEvNS_6ParamsE.kd");
        lk(DK_SA_TILE16_FUSED_S0,  e_sa, "_ZN17dsv41_sparse_attn31dsv41_sparse_attn_tile16_kernelILb1ELi0EEEvNS_6ParamsE.kd");
        lk(DK_SA_MAIN_FUSED_S16,   e_sa, "_ZN17dsv41_sparse_attn29dsv41_sparse_attn_main_kernelILb0ELb1ELi16EEEvNS_6ParamsE.kd");
        lk(DK_SA_MAIN_FUSED_S8,    e_sa, "_ZN17dsv41_sparse_attn29dsv41_sparse_attn_main_kernelILb0ELb1ELi8EEEvNS_6ParamsE.kd");
        lk(DK_SA_MAIN_FUSED_S0,    e_sa, "_ZN17dsv41_sparse_attn29dsv41_sparse_attn_main_kernelILb0ELb1ELi0EEEvNS_6ParamsE.kd");
        lk(DK_SA_TILE16_UNFUSED,   e_sa, "_ZN17dsv41_sparse_attn31dsv41_sparse_attn_tile16_kernelILb0ELi0EEEvNS_6ParamsE.kd");
        lk(DK_SA_MAIN_UNFUSED,     e_sa, "_ZN17dsv41_sparse_attn29dsv41_sparse_attn_main_kernelILb0ELb0ELi0EEEvNS_6ParamsE.kd");
        lk(DK_SA_STAGE2,           e_sa, "_ZN17dsv41_sparse_attn31dsv41_sparse_attn_stage2_kernelENS_6ParamsE.kd");

        // 6. dsv41_tv_w8a16.elf
        lk(DK_TV_FUSED_M8_NONORM,  e_tv, "_ZN14dsv41_tv_w8a1627dsv41_tv_w8a16_fused_kernelILi8ELi1ELb0ELi4EEEvNS_6ParamsE.kd", 232);
        lk(DK_TV_FUSED_M16_NONORM, e_tv, "_ZN14dsv41_tv_w8a1627dsv41_tv_w8a16_fused_kernelILi16ELi1ELb0ELi4EEEvNS_6ParamsE.kd", 232);
        lk(DK_TV_S1_M24_NONORM,    e_tv, "_ZN14dsv41_tv_w8a1629dsv41_tv_w8a16_s1_prod_kernelILi24ELi2ELb0ELi2EEEvNS_6ParamsE.kd");
        lk(DK_TV_S1_M32_NONORM,    e_tv, "_ZN14dsv41_tv_w8a1629dsv41_tv_w8a16_s1_prod_kernelILi32ELi2ELb0ELi2EEEvNS_6ParamsE.kd");
        lk(DK_TV_S1_M48_NONORM,    e_tv, "_ZN14dsv41_tv_w8a1629dsv41_tv_w8a16_s1_prod_kernelILi48ELi3ELb0ELi2EEEvNS_6ParamsE.kd");
        lk(DK_TV_S2_NONORM,        e_tv, "_ZN14dsv41_tv_w8a1631dsv41_tv_w8a16_s2_reduce_kernelILb0EEEvNS_6ParamsE.kd");

        // 7. dsv41_markov_draft.elf
        lk(DK_MARKOV_BF16_GREEDY_NOSTORE_S1, e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb0ELb0ELb1EEEvNS_17MarkovDraftParamsE.kd", 184);
        lk(DK_MARKOV_BF16_GREEDY_STORE_S1,   e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb0ELb1ELb1EEEvNS_17MarkovDraftParamsE.kd", 184);
        lk(DK_MARKOV_BF16_SAMP_NOSTORE_S1,   e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb1ELb0ELb1EEEvNS_17MarkovDraftParamsE.kd", 184);
        lk(DK_MARKOV_BF16_SAMP_STORE_S1,     e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb1ELb1ELb1EEEvNS_17MarkovDraftParamsE.kd", 184);
        lk(DK_MARKOV_BF16_GREEDY_NOSTORE_SM, e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb0ELb0ELb0EEEvNS_17MarkovDraftParamsE.kd", 184);
        lk(DK_MARKOV_BF16_GREEDY_STORE_SM,   e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb0ELb1ELb0EEEvNS_17MarkovDraftParamsE.kd", 184);
        lk(DK_MARKOV_BF16_SAMP_NOSTORE_SM,   e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb1ELb0ELb0EEEvNS_17MarkovDraftParamsE.kd", 184);
        lk(DK_MARKOV_BF16_SAMP_STORE_SM,     e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb1ELb1ELb0EEEvNS_17MarkovDraftParamsE.kd", 184);

        // 8. dsv41_aql_switch.elf (GPU glue)
        lk(DK_GLUE_BUILD_SWA_IDX,              e_glue, "dsv41_aql_build_swa_idx_kernel.kd", 48);
        lk(DK_GLUE_BUILD_COMP_IDX_SHORT,       e_glue, "dsv41_aql_build_comp_idx_short_kernel.kd", 48);
        lk(DK_GLUE_BUILD_DSPARK_DRAFT_SWA_IDX, e_glue, "dsv41_aql_build_draft_swa_idx_kernel.kd", 64);
        lk(DK_GLUE_MHC_STREAM_MEAN_CAT3,       e_glue, "dsv41_aql_mhc_stream_mean_cat3_kernel.kd", 32);
        lk(DK_GLUE_GREEDY_VERIFY_BRIDGE_DIRECT,e_glue, "dsv41_aql_greedy_verify_bridge_kernel.kd");
        lk(DK_GLUE_BURST_STEP_ADVANCE,         e_glue, "dsv41_aql_burst_step_advance_kernel.kd");
        lk(DK_GLUE_COMPUTE_ENGRAM_HASHES,      e_glue, "dsv41_aql_compute_engram_hashes_kernel.kd");

        // Verify every single kernel descriptor resolved cleanly!
        for (int k = 0; k < DK_KERNEL_COUNT; ++k) {
            if (kt[k].obj == 0) {
                std::fprintf(stderr, "[dsv41_aql] FATAL: kernel %d failed to resolve on GPU %d\n", k, g);
                return -6;
            }
        }
    }
    (void)hipSetDevice(0);
    g_ctx = ctx.release();
    return 0;
}

extern "C" void dsv41_aql_shutdown() {
    if (!g_ctx) return;
    {
        std::lock_guard<std::mutex> lk(g_ctx->prog_mu);
        for (auto& [_, prog] : g_ctx->progs) {
            if (prog) free_program_device_mem(*prog);
        }
        g_ctx->progs.clear();
    }
    for (int g = 0; g < NGPU; ++g) {
        for (auto e : g_ctx->exes[g]) {
            if (e.handle) (void)hsa_executable_destroy(e);
        }
        g_ctx->exes[g].clear();
        if (g_ctx->sig[g].handle) (void)hsa_signal_destroy(g_ctx->sig[g]);
        if (g_ctx->q[g]) (void)hsa_queue_destroy(g_ctx->q[g]);
    }
    delete g_ctx;
    g_ctx = nullptr;
}

extern "C" int dsv41_aql_is_initialized() {
    return g_ctx != nullptr ? 1 : 0;
}

extern "C" int dsv41_aql_prog_create() {
    if (!g_ctx) return -1;
    std::lock_guard<std::mutex> lk(g_ctx->prog_mu);
    const int id = g_ctx->next_prog_id++;
    g_ctx->progs.emplace(id, std::make_unique<CompiledAqlProgram>());
    return id;
}

extern "C" void dsv41_aql_prog_destroy(int prog_id) {
    if (!g_ctx) return;
    std::lock_guard<std::mutex> lk(g_ctx->prog_mu);
    auto it = g_ctx->progs.find(prog_id);
    if (it != g_ctx->progs.end()) {
        if (it->second) free_program_device_mem(*it->second);
        g_ctx->progs.erase(it);
    }
}

extern "C" int dsv41_aql_prog_add_op(
    int prog_id, int g, int kid,
    const void* karg_data, int karg_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
    int barrier, int acq_scope, int rel_scope) {
    if (!g_ctx || g < 0 || g >= NGPU || kid < 0 || kid >= DK_KERNEL_COUNT) return -1;
    if (karg_bytes < 0 || karg_bytes > static_cast<int>(sizeof(Dsv41KernArgSlot))) return -2;

    std::lock_guard<std::mutex> lk(g_ctx->prog_mu);
    auto it = g_ctx->progs.find(prog_id);
    if (it == g_ctx->progs.end() || !it->second || it->second->finalized) return -3;
    auto& prog = *it->second;

    const KernelDesc& kd = g_ctx->kt[g][kid];
    if (kd.obj == 0) return -4;

    Dsv41KernArgSlot slot{};
    if (karg_data && karg_bytes > 0) {
        std::memcpy(slot.bytes, karg_data, static_cast<size_t>(karg_bytes));
    }
    const uint16_t dims = (gz > 1) ? 3u : ((gy > 1) ? 2u : 1u);
    if (kd.cov5_off > 0) {
        if (static_cast<size_t>(kd.cov5_off) + sizeof(Cov5HiddenArgs) > sizeof(Dsv41KernArgSlot)) {
            return -5;
        }
        Cov5HiddenArgs h{};
        h.block_count_x = gx;
        h.block_count_y = gy;
        h.block_count_z = gz;
        h.group_size_x = wg_x;
        h.group_size_y = 1u;
        h.group_size_z = 1u;
        h.grid_dims = dims;
        std::memcpy(slot.bytes + kd.cov5_off, &h, sizeof(Cov5HiddenArgs));
    }
    const size_t slot_idx = prog.staged_ka[g].size();
    prog.staged_ka[g].push_back(slot);

    AqlOpDesc op{};
    op.kobj = kd.obj;
    op.karg = static_cast<uint64_t>(slot_idx);  // patched to device address at finalize()!
    op.gx = gx;
    op.gy = gy;
    op.gz = gz;
    op.wg_x = wg_x;
    op.dims = dims;
    op.prv = kd.prv;
    op.grp = kd.grp;
    op.barrier = static_cast<uint16_t>(barrier ? 1 : 0);
    op.acq_scope = static_cast<uint16_t>(acq_scope);
    op.rel_scope = static_cast<uint16_t>(rel_scope);
    op.kid = static_cast<uint16_t>(kid);
    prog.h_ops[g].push_back(op);
    return 0;
}

extern "C" int dsv41_aql_prog_finalize(int prog_id) {
    if (!g_ctx) return -1;
    std::lock_guard<std::mutex> lk(g_ctx->prog_mu);
    auto it = g_ctx->progs.find(prog_id);
    if (it == g_ctx->progs.end() || !it->second) return -2;
    auto& prog = *it->second;
    if (prog.finalized) return 0;

    for (int g = 0; g < NGPU; ++g) {
        const size_t n = prog.staged_ka[g].size();
        if (n == 0) continue;
        (void)hipSetDevice(g);
        hipError_t e = hipMalloc(&prog.d_ka[g], n * sizeof(Dsv41KernArgSlot));
        if (e != hipSuccess) {
            free_program_device_mem(prog);
            return -3;
        }
        prog.ka_cap[g] = n;
        // Single bulk H2D memcpy per GPU (~0.03 ms for ~130 KB of kernargs!)
        e = hipMemcpy(prog.d_ka[g], prog.staged_ka[g].data(),
                      n * sizeof(Dsv41KernArgSlot), hipMemcpyHostToDevice);
        if (e != hipSuccess) {
            free_program_device_mem(prog);
            return -4;
        }
        for (auto& op : prog.h_ops[g]) {
            op.karg = reinterpret_cast<uint64_t>(prog.d_ka[g] + op.karg);
        }
        // Release host staging memory immediately after bulk H2D upload
        std::vector<Dsv41KernArgSlot>().swap(prog.staged_ka[g]);
    }
    prog.finalized = true;
    (void)hipSetDevice(0);
    return 0;
}

extern "C" int dsv41_aql_prog_launch_async(int prog_id, int n_steps) {
    if (!g_ctx || n_steps <= 0) return -1;
    CompiledAqlProgram* prog = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ctx->prog_mu);
        auto it = g_ctx->progs.find(prog_id);
        if (it == g_ctx->progs.end() || !it->second || !it->second->finalized) return -2;
        prog = it->second.get();
    }
    static int prof_done = 0;
    static const bool prof_en = (std::getenv("LAMINAR_DSV41_AQL_PROF") != nullptr);
    if (__builtin_expect(prof_en && n_steps >= 1 && prof_done < 2 && prog->h_ops[0].size() > 80, 0)) {
        ++prof_done;
        const size_t n_ops = prog->h_ops[0].size();
        double sum_ms = 0.0;
        std::unordered_map<int, std::pair<int, double>> by_kid;
        for (int s = 0; s < n_steps; ++s) {
            for (size_t i = 0; i < n_ops; ++i) {
                auto ts0 = std::chrono::steady_clock::now();
                for (int g = 0; g < NGPU; ++g) {
                    host_emit_aql_program(g_ctx->q[g], g_ctx->sig[g], &prog->h_ops[g][i], 1, 1);
                }
                for (int g = 0; g < NGPU; ++g) {
                    hsa_signal_wait_scacquire(g_ctx->sig[g], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
                }
                if (s == 0) {
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                    sum_ms += ms;
                    auto& ent = by_kid[prog->h_ops[0][i].kid];
                    ent.first += 1;
                    ent.second += ms;
                }
            }
        }
        std::vector<std::tuple<double, int, int>> rows;
        for (const auto& [k, v] : by_kid) rows.emplace_back(v.second, k, v.first);
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
        std::fprintf(stderr, "[DSV41_AQL_PROF prog=%d n_ops=%zu sum=%.3fms]\n", prog_id, n_ops, sum_ms);
        for (const auto& [ms, k, cnt] : rows) {
            std::fprintf(stderr, "  kid=%3d cnt=%3d total=%6.3fms avg=%6.1fus\n", k, cnt, ms, ms * 1000.0 / cnt);
        }
        return 0;
    }
    // Emit all 4 GPUs' AQL packets back-to-back (~3 us total!) so all ranks enter xGMI simultaneously.
    for (int g = 0; g < NGPU; ++g) {
        host_emit_aql_program(g_ctx->q[g], g_ctx->sig[g],
                              prog->h_ops[g].data(), prog->h_ops[g].size(), n_steps);
    }
    return 0;
}

extern "C" int dsv41_aql_wait() {
    if (!g_ctx) return -1;
    for (int g = 0; g < NGPU; ++g) {
        hsa_signal_wait_scacquire(g_ctx->sig[g], HSA_SIGNAL_CONDITION_EQ, 0,
                                  UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
    }
    return 0;
}

extern "C" int dsv41_aql_prog_run(int prog_id, int n_steps, double* out_elapsed_ms) {
    auto t0 = std::chrono::steady_clock::now();
    int rc = dsv41_aql_prog_launch_async(prog_id, n_steps);
    if (rc != 0) return rc;
    rc = dsv41_aql_wait();
    if (rc != 0) return rc;
    if (out_elapsed_ms) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return 0;
}

extern "C" int dsv41_aql_is_done() {
    if (!g_ctx) return 1;
    for (int g = 0; g < NGPU; ++g) {
        if (hsa_signal_load_scacquire(g_ctx->sig[g]) != 0) return 0;
    }
    return 1;
}

extern "C" int dsv41_aql_prog_num_ops(int prog_id) {
    if (!g_ctx) return -1;
    std::lock_guard<std::mutex> lk(g_ctx->prog_mu);
    auto it = g_ctx->progs.find(prog_id);
    if (it == g_ctx->progs.end() || !it->second) return -1;
    return static_cast<int>(it->second->h_ops[0].size());
}
