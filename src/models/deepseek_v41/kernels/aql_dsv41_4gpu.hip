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

// The burst kernels are single 256-thread workgroups. Group adjacent lanes
// by request so each descending strip of history stays coalesced.
__device__ __forceinline__ int scan_lanes_per_request(int batch) {
    return batch <= 1 ? 256 : batch <= 2 ? 128 : batch <= 4 ? 64 : batch <= 8 ? 32 : 16;
}

// Compute exact Engram n-gram hashes for (tok, pos, hist[3]) -> writes 24 int64s to out_l0 and 24 to out_l1.
// Bit-for-bit identical to Dsv41EngramHasher::hash_single().
template<bool split_heads = false>
__device__ __forceinline__ void compute_engram_hash_row(
    int32_t tok, int32_t pos, const int32_t hist[3],
    const int32_t* __restrict__ token_map,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ primes,
    const int64_t* __restrict__ offsets,
    int64_t* __restrict__ out_l0,
    int64_t* __restrict__ out_l1,
    int vocab_size, int pad_token_id, int pad_comp_id, int image_token_id, int lane = 0) {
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
    for (int l = split_heads ? lane / H : 0; l < 2; l += split_heads ? 2 : 1) {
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
            for (int h = split_heads ? lane % H : 0; h < H; h += split_heads ? H : 1) {
                const int64_t p = prm[base + h];
                int64_t rem = rolling % p;
                if (rem < 0) rem += p;
                dst[base + h] = rem + off[base + h];
            }
        }
    }
}

using RadInt4 = int32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void rad_push_rows(const int32_t* src, int32_t* dst,
                                               int begin, int end, int cols) {
    const int stride4 = cols / 4;  // 512 index columns or 128 candidate columns
    const auto* in = reinterpret_cast<const RadInt4*>(src);
    auto* out = reinterpret_cast<RadInt4*>(dst);
    for (int i = begin * stride4 + threadIdx.x; i < end * stride4; i += 256) {
        const RadInt4 v = in[i];
        asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1" :: "v"(out + i), "v"(v) : "memory");
    }
}

__device__ __forceinline__ uint32_t rad_load_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
                 : "=v"(v) : "v"(p) : "memory");
    return v;
}

__device__ __forceinline__ void rad_store_sys(uint32_t* p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
                 :: "v"(p), "v"(v) : "memory");
}

__device__ __forceinline__ void rad_exchange_flag(uint32_t* dst, const uint32_t* src, uint32_t ep) {
    rad_store_sys(dst, ep);
    for (unsigned spin = 0; rad_load_sys(src) != ep; ++spin)
        if (spin >= 64) __builtin_amdgcn_s_sleep(1);
}

}  // namespace

// Grid (8,1,1), block (256,1,1). One WG exclusively owns both directions of
// one peer link; completing all WGs means all incoming and outgoing rows are
// visible. No grid-wide spin, last-WG atomic, host epoch or event is needed.
extern "C" __global__ void __launch_bounds__(256, 2)
dsv41_aql_xgmi_allgather_rad_tp8_kernel(Dsv41GlueXgmiAllgatherRadTp8Args a) {
    const int peer = blockIdx.x;
    if (peer == a.rank) return;

    // Dedicated, zero-initialized 136-word allocations: [2][8][8] flags
    // (word 0=ready, 1=done), followed by 8 local single-writer epochs.
    uint32_t* mine = a.flg_peers[a.rank];
    uint32_t* theirs = a.flg_peers[peer];
    uint32_t ep = 0;
    if (threadIdx.x == 0) {
        ep = rad_load_sys(mine + 128 + peer) + 1u;
        const int bank = (ep & 1u) * 64;
        // The peer can still be reading its previous layer's output.
        rad_exchange_flag(theirs + bank + a.rank * 8, mine + bank + peer * 8, ep);
    }
    __syncthreads();

    // Balanced slices, also for M < 8: empty senders still rendezvous.
    const int base = a.M / 8, rem = a.M % 8;
    const int begin = a.rank * base + min(a.rank, rem);
    const int end = begin + base + (a.rank < rem);
    rad_push_rows(a.idx_peers[a.rank], a.idx_peers[peer], begin, end, a.idx_cols);
    if (a.cand_cols > 0)
        rad_push_rows(a.cand_peers[a.rank], a.cand_peers[peer], begin, end, a.cand_cols);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        const int bank = (ep & 1u) * 64;
        rad_exchange_flag(theirs + bank + a.rank * 8 + 1, mine + bank + peer * 8 + 1, ep);
        rad_store_sys(mine + 128 + peer, ep);
    }
    __syncthreads();
    asm volatile("buffer_inv sc0" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(128, 4)
dsv41_aql_build_swa_idx_kernel(Dsv41GlueBuildSwaIdxArgs a) {
    const int m = blockIdx.x;
    if (m >= a.M) return;
    int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.K1;
    if (a.verify_loc != nullptr && a.verify_loc[m] < 0) {
        for (int k = threadIdx.x; k < a.K1; k += blockDim.x) dst[k] = -1;
        return;
    }
    const int req = a.req_slots[m];
    const int pos = a.positions[m];
    const int start = (pos - a.window_size + 1 > 0) ? (pos - a.window_size + 1) : 0;
    const bool use_ring = (a.swa_ring_stride > 0 && a.req_swa_ring != nullptr);
    const int ring_base = use_ring ? (64 + a.req_swa_ring[req] * a.swa_ring_stride) : 0;
    const int ring_mask = a.swa_ring_stride - 1;
    const int32_t* rrow = use_ring ? nullptr : (a.req_to_token + static_cast<size_t>(req) * a.req_stride);
    for (int k = threadIdx.x; k < a.K1; k += blockDim.x) {
        const int p = start + k;
        dst[k] = (p <= pos) ? (use_ring ? (ring_base + (p & ring_mask)) : rrow[p]) : -1;
    }
}

// 2. Build short compressed KV indices [M, topk] when lmax <= INDEX_TOPK (512)
extern "C" __global__ void __launch_bounds__(256, 2)
dsv41_aql_build_comp_idx_short_kernel(Dsv41GlueBuildCompIdxShortArgs a) {
    const int m = blockIdx.x;
    if (m >= a.M) return;
    int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.topk;
    if (a.verify_loc != nullptr && a.verify_loc[m] < 0) {
        for (int j = threadIdx.x; j < a.topk; j += blockDim.x) dst[j] = -1;
        return;
    }
    const int req = a.req_slots[m];
    const int pos = a.positions[m];
    const int rsh = (a.ratio == 2) ? 1 : 0;
    const int n_vis = (pos + 1) >> rsh;
    const int32_t* rrow = a.req_to_token + static_cast<size_t>(req) * a.req_stride;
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
    const int m_loc = m - b * a.block_size;
    const int req = a.req_slots[b];
    const int apos = a.anchor_pos[b];
    const int start = (apos - a.window_size + 1 > 0) ? (apos - a.window_size + 1) : 0;
    const int win_len = (apos - start + 1 > 0) ? (apos - start + 1) : 0;
    const bool use_ring = (a.swa_ring_stride > 0 && a.req_swa_ring != nullptr);
    const int ring_base = use_ring ? (64 + a.req_swa_ring[req] * a.swa_ring_stride) : 0;
    const int ring_mask = a.swa_ring_stride - 1;
    const int32_t* rrow = use_ring ? nullptr : (a.req_to_token + static_cast<size_t>(req) * a.req_stride);
    const int32_t* drow = a.draft_slots + static_cast<size_t>(b) * a.block_size;
    const int vis_blk = (a.block_size <= 5) ? a.block_size : ((m_loc < 5) ? 5 : (m_loc + 1));
    int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.K1;
    for (int k = threadIdx.x; k < a.K1; k += blockDim.x) {
        if (k < win_len) {
            dst[k] = use_ring ? (ring_base + ((start + k) & ring_mask)) : rrow[start + k];
        } else if (k < win_len + vis_blk) {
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
    const int tid = threadIdx.x;
    const int total_rows = a.B * a.W;
    if (tid < total_rows) {
        a.commit_loc_out[tid] = -1;
    }
    __syncthreads();
    if (tid >= a.B) return;
    const int b = tid;
    const int base = (a.req_row_start_dev != nullptr) ? a.req_row_start_dev[b] : (b * a.W);
    const int eff_w = (a.active_w_dev != nullptr) ? a.active_w_dev[b] : a.W;
    int acc = eff_w;
    for (int j = 0; j < eff_w - 1; ++j) {
        if (static_cast<int32_t>(a.target_argmax[base + j]) != a.verify_ids[base + j + 1]) {
            acc = j + 1;
            break;
        }
    }
    const int32_t* swa_vloc = (a.verify_swa_loc != nullptr) ? a.verify_swa_loc : a.verify_loc;
    for (int j = 0; j < acc; ++j) {
        a.commit_loc_out[base + j] = swa_vloc[base + j];
    }
    const int64_t anchor_tok = a.target_argmax[base + acc - 1];
    const int32_t anchor_pos = a.verify_pos[base] + acc - 1;
    const int32_t rslot = a.verify_req[base];
    a.draft_req_slots_out[b] = rslot;
    a.draft_anchor_pos_out[b] = anchor_pos;
    a.markov_anchors_out[b] = anchor_tok;

    const int dbase = b * a.draft_block;
    const int d_tmp = (a.swa_draft_tmp_base > 0) ? a.swa_draft_tmp_base : a.draft_tmp_base;
    for (int j = 0; j < a.draft_block; ++j) {
        a.draft_ids_out[dbase + j] = (j == 0) ? static_cast<int32_t>(anchor_tok) : a.noise_tok;
        a.draft_pos_out[dbase + j] = anchor_pos + 1 + j;
        a.draft_loc_out[dbase + j] = d_tmp + dbase + j;
    }

    const int stride = (a.acc_stride > 0) ? a.acc_stride : a.W;
    if (a.burst_step_idx != nullptr) {
        const int s = a.burst_step_idx[0];
        if (s >= 0 && s < DSV41_AQL_MAX_BURST_STEPS) {
            if (a.burst_acc_counts != nullptr) {
                a.burst_acc_counts[s * a.B + b] = acc;
            }
            if (a.burst_acc_tokens != nullptr) {
                int32_t* dst = a.burst_acc_tokens + (s * a.B + b) * stride;
                for (int j = 0; j < stride; ++j) {
                    dst[j] = (j < acc) ? static_cast<int32_t>(a.target_argmax[base + j]) : -1;
                }
            }
        }
    }
    if (a.ngram_ring != nullptr && a.ngram_len != nullptr) {
        int32_t* ring = a.ngram_ring + b * DSV41_AQL_NGRAM_CAP;
        int32_t nlen = a.ngram_len[b];
        for (int j = 0; j < acc; ++j) {
            ring[nlen & (DSV41_AQL_NGRAM_CAP - 1)] = static_cast<int32_t>(a.target_argmax[base + j]);
            ++nlen;
        }
        a.ngram_len[b] = nlen;
    }
    if (a.engram_hist_dev != nullptr) {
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
// 6. GPU-resident burst advance, ragged allocation and Engram hashing (1 WG x 256T).
extern "C" __global__ void __launch_bounds__(256, 2)
dsv41_aql_burst_step_advance_kernel(Dsv41GlueBurstAdvanceArgs a) {
    const int tid = threadIdx.x;
    const int total_rows = a.B * a.W;
    __shared__ int s_ragged_rows;
    __shared__ int32_t s_start[DSV41_AQL_MAX_BATCH];
    __shared__ int32_t s_len[DSV41_AQL_MAX_BATCH];
    __shared__ float s_cump[DSV41_AQL_MAX_BATCH][DSV41_AQL_MAX_ACC_STRIDE];
    __shared__ int32_t s_ext_tok[DSV41_AQL_MAX_BATCH][DSV41_AQL_MAX_ACC_STRIDE];
    __shared__ int32_t s_max_req[DSV41_AQL_MAX_BATCH];
    __shared__ int32_t s_ngram_hit[DSV41_AQL_MAX_BATCH];
    if (tid < DSV41_AQL_MAX_BATCH) s_ngram_hit[tid] = -1;
    __syncthreads();

    const bool ragged = (a.req_row_start_out != nullptr && a.markov_margins != nullptr && a.B >= 2);
    if (ragged) {
        if (tid < a.B) {
            const int dbase = tid * a.draft_block;
            float cp = 1.0f;
            for (int j = 0; j < a.draft_block; ++j) {
                const float mg = a.markov_margins[dbase + j];
                const float pj = 1.0f / (1.0f + __expf(-(0.75f * mg - 0.35f)));
                cp *= pj;
                s_cump[tid][j] = cp;
                s_ext_tok[tid][j] = static_cast<int32_t>(a.markov_draft_out[dbase + j]);
            }
            s_max_req[tid] = a.draft_block + 1;
            s_len[tid] = 1;
        }
        __syncthreads();
        // Search most recent positions first; only fetch the rest of a suffix on a hit.
        const int cap_w = (a.max_req_w > a.draft_block + 1 && a.max_req_w <= DSV41_AQL_MAX_ACC_STRIDE)
                        ? a.max_req_w : (a.draft_block + 1);
        if (a.ngram_ring != nullptr && a.ngram_len != nullptr && a.draft_block >= 3 &&
            cap_w > a.draft_block + 1) {
            const int lanes = scan_lanes_per_request(a.B);
            const int b = tid / lanes;
            const int sub = tid & (lanes - 1);
            if (b < a.B && s_cump[b][a.draft_block - 1] >= 0.35f) {
                const int32_t* ring = a.ngram_ring + b * DSV41_AQL_NGRAM_CAP;
                const int32_t nlen = a.ngram_len[b];
                const int avail = (nlen < DSV41_AQL_NGRAM_CAP) ? nlen : DSV41_AQL_NGRAM_CAP;
                if (avail >= 4) {
                    const int32_t q0 = s_ext_tok[b][a.draft_block - 3];
                    const int32_t q1 = s_ext_tok[b][a.draft_block - 2];
                    const int32_t q2 = s_ext_tok[b][a.draft_block - 1];
                    const int start_i = nlen - avail;
                    constexpr int mask = DSV41_AQL_NGRAM_CAP - 1;
                    for (int pos = nlen - 4 - sub; pos >= start_i; pos -= lanes) {
                        if (ring[pos & mask] != q0) continue;
                        if (ring[(pos + 1) & mask] != q1) continue;
                        if (ring[(pos + 2) & mask] != q2) continue;
                        atomicMax(&s_ngram_hit[b], pos + 3);
                        break;
                    }
                }
            }
        }
        __syncthreads();
        if (tid < a.B && s_ngram_hit[tid] >= 0) {
            const int32_t* ring = a.ngram_ring + tid * DSV41_AQL_NGRAM_CAP;
            const int32_t nlen = a.ngram_len[tid];
            int hit_pos = s_ngram_hit[tid];
            int cur_max = s_max_req[tid];
            float ncp = s_cump[tid][a.draft_block - 1];
            while (cur_max < cap_w && hit_pos < nlen) {
                ncp *= 0.85f;
                s_cump[tid][cur_max - 1] = ncp;
                s_ext_tok[tid][cur_max - 1] = ring[hit_pos & (DSV41_AQL_NGRAM_CAP - 1)];
                ++cur_max;
                ++hit_pos;
            }
            s_max_req[tid] = cur_max;
        }
        __syncthreads();
        if (tid < DSV41_AQL_MAX_BATCH) {
            // Request-index tie breaks are identical to a serial best-first allocation.
            const int b = tid;
            int cur_w = (b < a.B) ? s_len[b] : 0;
            const int max_w = (b < a.B) ? s_max_req[b] : 0;
            int rem = total_rows - a.B;
            const float thr = (a.conf_prune_thresh > 0.0f) ? a.conf_prune_thresh : 0.0f;
            while (rem > 0) {
                const float my_p = (b < a.B && cur_w < max_w) ? s_cump[b][cur_w - 1] : -1.0f;
                float bp = my_p;
                int bb = (my_p >= 0.0f) ? b : 0x7fffffff;
#pragma unroll
                for (int sh = DSV41_AQL_MAX_BATCH / 2; sh >= 1; sh >>= 1) {
                    const float op = __shfl_xor(bp, sh, DSV41_AQL_MAX_BATCH);
                    const int ob = __shfl_xor(bb, sh, DSV41_AQL_MAX_BATCH);
                    if (op > bp || (op == bp && ob < bb)) { bp = op; bb = ob; }
                }
                if (bp < 0.0f || (thr > 0.0f && bp < thr)) break;
                if (b == bb) cur_w += 1;
                --rem;
            }
            int prefix = cur_w;
#pragma unroll
            for (int sh = 1; sh < DSV41_AQL_MAX_BATCH; sh <<= 1) {
                const int lower = __shfl_up(prefix, sh, DSV41_AQL_MAX_BATCH);
                if (b >= sh) prefix += lower;
            }
            if (b < a.B) {
                s_len[b] = cur_w;
                s_start[b] = prefix - cur_w;
            }
            if (b == DSV41_AQL_MAX_BATCH - 1) {
                const int off = prefix;
                s_ragged_rows = off;
                const uint64_t full_mask = (off >= 64) ? ~0ull : ((1ull << off) - 1ull);
                if (a.valid_rows_mask_out != nullptr) {
                    a.valid_rows_mask_out[0] = (off > 0) ? off : 1;
                    a.valid_rows_mask_out[1] = static_cast<int32_t>(full_mask & 0xffffffffull);
                    a.valid_rows_mask_out[2] = static_cast<int32_t>(full_mask >> 32);
                    a.valid_rows_mask_out[3] = 0;
                }
            }
        }
        __syncthreads();
        const int row = s_ragged_rows + tid;
        if (row < total_rows) {
            a.verify_ids[row] = static_cast<int32_t>(a.markov_anchors[0]);
            a.verify_pos[row] = a.draft_anchor_pos[0] + 1;
            a.verify_loc[row] = -1;
            if (a.verify_swa_loc != nullptr) a.verify_swa_loc[row] = -1;
            a.verify_req[row] = a.draft_req_slots[0];
            a.verify_c2_loc[row] = 0;
            a.tv_cand[row] = -2LL;
        }
    } else {
        uint64_t mask = 0;
        if (tid < a.B) {
            const int b = tid;
            const int base = b * a.W;
            const int dbase = b * a.draft_block;
            int act_w = a.W;
            if (a.markov_margins != nullptr && a.conf_prune_thresh > 0.0f) {
                float cum_p = 1.0f;
                act_w = 1;
                for (int j = 0; j < a.W - 1; ++j) {
                    const float mg = a.markov_margins[dbase + j];
                    const float pj = 1.0f / (1.0f + __expf(-(0.75f * mg - 0.35f)));
                    cum_p *= pj;
                    if (cum_p >= a.conf_prune_thresh) {
                        act_w = j + 2;
                    } else {
                        break;
                    }
                }
            }
            s_start[b] = base;
            s_len[b] = act_w;
            mask = ((act_w >= 64) ? ~0ull : ((1ull << act_w) - 1ull)) << base;
        }
        if (tid < DSV41_AQL_MAX_BATCH && a.valid_rows_mask_out != nullptr) {
#pragma unroll
            for (int sh = DSV41_AQL_MAX_BATCH / 2; sh > 0; sh >>= 1)
                mask |= __shfl_xor(mask, sh, DSV41_AQL_MAX_BATCH);
            if (tid == 0) {
                a.valid_rows_mask_out[0] = -1;
                a.valid_rows_mask_out[1] = static_cast<int32_t>(mask);
                a.valid_rows_mask_out[2] = static_cast<int32_t>(mask >> 32);
                a.valid_rows_mask_out[3] = 0;
            }
        }
    }
    __syncthreads();
    const int lanes = scan_lanes_per_request(a.B);
    const int b_write = tid / lanes;
    if (b_write < a.B) {
        const int b = b_write, sub = tid & (lanes - 1);
        const int base = s_start[b], act_w = s_len[b];
        if (sub == 0) {
            if (a.req_row_start_out != nullptr) a.req_row_start_out[b] = base;
            if (a.active_w_out != nullptr) a.active_w_out[b] = act_w;
        }
        const bool use_ring = (a.swa_ring_stride > 0 && a.req_swa_ring != nullptr && a.verify_swa_loc != nullptr);
        const int ring_mask = a.swa_ring_stride - 1;
        for (int j = sub; j < (ragged ? act_w : a.W); j += lanes) {
            const int row = base + j, dbase = b * a.draft_block;
            const int32_t rslot = a.draft_req_slots[b];
            const int p = a.draft_anchor_pos[b] + 1 + j;
            const int sl = (p >= 0 && p < a.req_stride)
                ? a.req_to_token[static_cast<size_t>(rslot) * a.req_stride + p] : 0;
            a.verify_ids[row] = (j == 0) ? static_cast<int32_t>(a.markov_anchors[b])
                : (ragged ? s_ext_tok[b][j - 1] : static_cast<int32_t>(a.markov_draft_out[dbase + j - 1]));
            a.verify_pos[row] = p;
            a.verify_loc[row] = sl;
            if (use_ring) {
                a.verify_swa_loc[row] = (p >= 0) ? (64 + a.req_swa_ring[rslot] * a.swa_ring_stride + (p & ring_mask)) : 0;
            }
            a.verify_req[row] = rslot;
            a.verify_c2_loc[row] = (p & 1) ? sl : 0;
            a.tv_cand[row] = j + 1 < act_w
                ? (ragged ? static_cast<int64_t>(s_ext_tok[b][j]) : a.markov_draft_out[dbase + j]) : -1LL;
        }
    }
    if (tid == 0 && a.burst_step_idx != nullptr) {
        const int nxt = a.burst_step_idx[0] + 1;
        const int lim = a.burst_step_idx[1];
        a.burst_step_idx[0] = (lim > 0 && nxt >= lim) ? 0 : nxt;
    }
    __syncthreads();
    // One lane per (layer, head), rather than 48 serial int64 remainders per row.
    if (a.eng_token_map == nullptr || a.eng_h0_out == nullptr) return;
    for (int row = tid / 16; row < total_rows; row += 256 / 16) {
        int b = 0, j = 0, base = 0;
        if (ragged) {
            for (int k = 0; k < a.B; ++k) {
                if (row >= s_start[k] && row < s_start[k] + s_len[k]) {
                    b = k; base = s_start[k]; j = row - base; break;
                }
            }
        } else {
            b = row / a.W; base = b * a.W; j = row - base;
        }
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
        compute_engram_hash_row<true>(
            a.verify_ids[row], a.verify_pos[row], hist,
            a.eng_token_map, a.eng_multipliers, a.eng_primes, a.eng_offsets,
            a.eng_h0_out + static_cast<size_t>(row) * DSV41_AQL_ENGRAM_COLS,
            a.eng_h1_out + static_cast<size_t>(row) * DSV41_AQL_ENGRAM_COLS,
            a.vocab_size, a.pad_token_id, a.pad_comp_id, a.image_token_id, tid & 15);
    }
}

// 7. Standalone GPU Engram Hasher (supports BOTH uniform stride W and ragged req_row_start/active_w!)
extern "C" __global__ void __launch_bounds__(64, 1)
dsv41_aql_compute_engram_hashes_kernel(Dsv41GlueComputeEngramHashesArgs a) {
    const int row = threadIdx.x;
    const int total_rows = a.B * a.W;
    if (row >= total_rows) return;
    int b = 0, j = 0, base = 0;
    if (a.req_row_start_dev != nullptr && a.active_w_dev != nullptr) {
        for (int k = 0; k < a.B; ++k) {
            const int st = a.req_row_start_dev[k];
            const int ln = a.active_w_dev[k];
            if (row >= st && row < st + ln) {
                b = k; base = st; j = row - st; break;
            }
        }
    } else {
        b = row / a.W;
        base = b * a.W;
        j = row - base;
    }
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
// GPU-Resident Speculative Tree Verification Glue Kernels (100% lossless!)
// ============================================================================

// Helper: copy 1 KVLayout.V4 slot (576B payload + 8B scales) between two slots in `pool`.
__device__ __forceinline__ void copy_kv_v4_slot_256(
    uint8_t* pool, int32_t src_slot, int32_t dst_slot, int page_size, int64_t page_stride, int tid) {
    if (src_slot <= 0 || dst_slot <= 0 || src_slot == dst_slot) return;
    const int64_t sp = src_slot / page_size, so = src_slot - sp * page_size;
    const int64_t dp = dst_slot / page_size, doff = dst_slot - dp * page_size;
    const uint8_t* sp_ptr = pool + sp * page_stride;
    uint8_t* dp_ptr = pool + dp * page_stride;
    // 576B = 36 x uint4 (tid 0..35)
    if (tid < 36) {
        reinterpret_cast<uint4*>(dp_ptr + doff * 576)[tid] =
            reinterpret_cast<const uint4*>(sp_ptr + so * 576)[tid];
    } else if (tid == 36) {
        // 8B scale row at page_size * 576 + off * 8
        *reinterpret_cast<uint64_t*>(dp_ptr + static_cast<int64_t>(page_size) * 576 + doff * 8) =
            *reinterpret_cast<const uint64_t*>(sp_ptr + static_cast<int64_t>(page_size) * 576 + so * 8);
    }
}

// Helper: copy 1 Index-K FP4 slot (64B payload + 4B scales) between two slots in `pool`.
__device__ __forceinline__ void copy_idxk_slot_256(
    uint8_t* pool, int32_t src_slot, int32_t dst_slot, int page_size, int64_t page_stride, int tid) {
    if (src_slot <= 0 || dst_slot <= 0 || src_slot == dst_slot) return;
    const int64_t sp = src_slot / page_size, so = src_slot - sp * page_size;
    const int64_t dp = dst_slot / page_size, doff = dst_slot - dp * page_size;
    const uint8_t* sp_ptr = pool + sp * page_stride;
    uint8_t* dp_ptr = pool + dp * page_stride;
    if (tid < 4) {
        reinterpret_cast<uint4*>(dp_ptr + doff * 64)[tid] =
            reinterpret_cast<const uint4*>(sp_ptr + so * 64)[tid];
    } else if (tid == 4) {
        *reinterpret_cast<uint32_t*>(dp_ptr + static_cast<int64_t>(page_size) * 64 + doff * 4) =
            *reinterpret_cast<const uint32_t*>(sp_ptr + static_cast<int64_t>(page_size) * 64 + so * 4);
    }
}

// 8. Tree SWA-128 causal indices [B * W, K1]:
//    Row m = b*W + j sees committed prefix [0..root_pos-1] from req_to_token PLUS exact ancestor
//    chain (root -> ... -> node j) from verify_loc! ZERO sibling leakage -> 100% bit-exact!
extern "C" __global__ void __launch_bounds__(128, 4)
dsv41_aql_tree_build_swa_idx_kernel(Dsv41GlueTreeBuildSwaIdxArgs a) {
    const int m = blockIdx.x;
    if (m >= a.B * a.W) return;
    int b = m / a.W, base = b * a.W, j = m - base;
    if (a.req_row_start != nullptr && a.active_w != nullptr) {
        bool found = false;
        for (int k = 0; k < a.B; ++k) {
            const int st = a.req_row_start[k], ln = a.active_w[k];
            if (m >= st && m < st + ln) { b = k; base = st; j = m - st; found = true; break; }
        }
        if (!found) {
            int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.K1;
            for (int k = threadIdx.x; k < a.K1; k += blockDim.x) dst[k] = -1;
            return;
        }
    }
    const int req = a.req_slots[m];
    const int pos = a.positions[m];
    const int root_pos = a.positions[base];
    int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.K1;
    if (a.verify_loc[m] < 0 || a.tree_parent[m] == -2) {
        for (int k = threadIdx.x; k < a.K1; k += blockDim.x) dst[k] = -1;
        return;
    }
    const int start = (pos - a.window_size + 1 > 0) ? (pos - a.window_size + 1) : 0;
    const bool use_ring = (a.swa_ring_stride > 0 && a.req_swa_ring != nullptr);
    const int ring_base = use_ring ? (64 + a.req_swa_ring[req] * a.swa_ring_stride) : 0;
    const int ring_mask = a.swa_ring_stride - 1;
    const int32_t* rrow = use_ring ? nullptr : (a.req_to_token + static_cast<size_t>(req) * a.req_stride);

    __shared__ int32_t anc_slots[16];
    if (threadIdx.x == 0) {
        for (int d = 0; d < 16; ++d) anc_slots[d] = -1;
        int cur = j;
        for (int step = 0; step < 16 && cur >= 0; ++step) {
            const int d = a.positions[base + cur] - root_pos;
            if (d >= 0 && d < 16) anc_slots[d] = a.verify_loc[base + cur];
            cur = a.tree_parent[base + cur];
        }
    }
    __syncthreads();

    for (int k = threadIdx.x; k < a.K1; k += blockDim.x) {
        const int p = start + k;
        if (p > pos) {
            dst[k] = -1;
        } else if (p < root_pos) {
            dst[k] = use_ring ? (ring_base + (p & ring_mask)) : rrow[p];
        } else {
            const int d = p - root_pos;
            dst[k] = (d >= 0 && d < 16) ? anc_slots[d] : -1;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
dsv41_aql_tree_build_comp_idx_short_kernel(Dsv41GlueTreeBuildCompIdxShortArgs a) {
    const int m = blockIdx.x;
    if (m >= a.B * a.W) return;
    int b = m / a.W, base = b * a.W, j = m - base;
    if (a.req_row_start != nullptr && a.active_w != nullptr) {
        bool found = false;
        for (int k = 0; k < a.B; ++k) {
            const int st = a.req_row_start[k], ln = a.active_w[k];
            if (m >= st && m < st + ln) { b = k; base = st; j = m - st; found = true; break; }
        }
        if (!found) {
            int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.topk;
            for (int idx = threadIdx.x; idx < a.topk; idx += blockDim.x) dst[idx] = -1;
            return;
        }
    }
    const int req = a.req_slots[m];
    const int pos = a.positions[m];
    const int root_pos = a.positions[base];
    int32_t* dst = a.out_indices + static_cast<size_t>(m) * a.topk;
    if (a.verify_loc[m] < 0 || a.tree_parent[m] == -2) {
        for (int idx = threadIdx.x; idx < a.topk; idx += blockDim.x) dst[idx] = -1;
        return;
    }
    const int rsh = (a.ratio == 2) ? 1 : 0;
    const int n_vis = (pos + 1) >> rsh;
    const int32_t* rrow = a.req_to_token + static_cast<size_t>(req) * a.req_stride;

    __shared__ int32_t anc_slots[16];
    if (threadIdx.x == 0) {
        for (int d = 0; d < 16; ++d) anc_slots[d] = -1;
        int cur = j;
        for (int step = 0; step < 16 && cur >= 0; ++step) {
            const int d = a.positions[base + cur] - root_pos;
            if (d >= 0 && d < 16) anc_slots[d] = a.verify_loc[base + cur];
            cur = a.tree_parent[base + cur];
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < a.topk; idx += blockDim.x) {
        if (idx >= n_vis) {
            dst[idx] = -1;
        } else if (a.ratio == 1) {
            if (idx < root_pos) {
                dst[idx] = rrow[idx];
            } else {
                const int d = idx - root_pos;
                dst[idx] = (d >= 0 && d < 16) ? anc_slots[d] : -1;
            }
        } else {
            const int p_odd = (idx << 1) + 1;
            if (p_odd < root_pos) {
                dst[idx] = rrow[idx << 1] >> 1;
            } else {
                const int d = p_odd - root_pos;
                dst[idx] = (d >= 0 && d < 16 && anc_slots[d] > 0) ? anc_slots[d] : -1;
            }
        }
    }
}

// 10. Tree Greedy Verify Bridge + Parallel 51-WG KV & C2-State Compaction!
//     Grid = (51, B, 1), Block = (256, 1, 1):
//       - Every block resolves the EXACT greedy winning path from root (node 0) in ~20 ns (pure registers/LDS):
//           cur = 0; loop up to 5 steps: pred = argmax[cur]; find child v with parent[v]==cur && tok[v]==pred;
//           if found: accept pred, advance cur = v; else: accept pred as bonus token and stop!
//       - Block x == 0: writes commit_loc_out[W], draft_ids/pos/loc, markov_anchors, burst trace, engram_hist!
//       - Block x in 0..39:  compacts winning path (1..6 slots) in SWA KV layer `x` (scratch -> canonical)!
//       - Block x in 40..43: compacts winning path in comp_kv_cache[x-40] (0..2=C2 odd pos, 3=C1 all pos)!
//       - Block x in 44..47: compacts winning path in idx_k_cache[x-44]   (0..2=C2 odd pos, 3=C1 all pos)!
//       - Block x in 48..50: compacts winning path C2 state_kv_score[x-48] (c2_scratch[node] -> state_pool[pos%ring])!
extern "C" __global__ void __launch_bounds__(256, 2)
dsv41_aql_tree_verify_bridge_and_compact_kernel(Dsv41GlueTreeVerifyBridgeArgs a) {
    const int bid = blockIdx.x;  // 0..50
    const int b = blockIdx.y;    // 0..B-1
    if (b >= a.B) return;
    const int tid = threadIdx.x;
    const bool ragged = (a.req_row_start != nullptr && a.active_w != nullptr);
    const int base = ragged ? a.req_row_start[b] : (b * a.W);
    const int act_w = ragged ? a.active_w[b] : a.W;

    __shared__ int32_t s_path_node[16];  // winning tree node index at depth 0..acc-1
    __shared__ int32_t s_path_tok[16];   // accepted target token at depth 0..acc-1 (= target_argmax[node])
    __shared__ int32_t s_path_pos[16];   // token position of node at depth 0..acc-1
    __shared__ int32_t s_path_src[16];     // scratch comp/idx KV slot of node at depth 0..acc-1
    __shared__ int32_t s_path_dst[16];     // canonical C1/C2 KV slot at depth 0..acc-1 (= req_to_token[p]!)
    __shared__ int32_t s_path_swa_src[16]; // scratch SWA KV slot of node at depth 0..acc-1
    __shared__ int32_t s_path_swa_dst[16]; // canonical SWA ring/KV slot at depth 0..acc-1
    __shared__ int32_t s_acc;
    __shared__ int32_t s_rslot;
    __shared__ int32_t s_anchor_pos;
    __shared__ int64_t s_anchor_tok;

    if (tid == 0) {
        const int32_t rslot = a.verify_req[base];
        const int32_t* rrow = a.req_to_token + static_cast<size_t>(rslot) * a.req_stride;
        const bool use_ring = (a.swa_ring_stride > 0 && a.req_swa_ring != nullptr);
        const int32_t ring_base = use_ring ? (64 + a.req_swa_ring[rslot] * a.swa_ring_stride) : 0;
        const int32_t ring_mask = a.swa_ring_stride - 1;
        const int32_t* swa_vloc = (a.verify_swa_loc != nullptr) ? a.verify_swa_loc : a.verify_loc;
        const int max_acc = (a.acc_stride > 0 && a.acc_stride <= 16) ? a.acc_stride : 6;
        int cur = 0;
        int acc = 0;
        for (int depth = 0; depth < max_acc; ++depth) {
            const int32_t pred = static_cast<int32_t>(a.target_argmax[base + cur]);
            const int32_t p = a.verify_pos[base + cur];
            s_path_node[acc] = cur;
            s_path_tok[acc] = pred;
            s_path_pos[acc] = p;
            s_path_src[acc] = a.verify_loc[base + cur];
            s_path_dst[acc] = rrow[p];
            s_path_swa_src[acc] = swa_vloc[base + cur];
            s_path_swa_dst[acc] = use_ring ? (ring_base + (p & ring_mask)) : rrow[p];
            ++acc;
            if (depth + 1 == max_acc) break;
            int next_node = -1;
            for (int v = cur + 1; v < act_w; ++v) {
                if (a.tree_parent[base + v] == cur && a.verify_ids[base + v] == pred) {
                    next_node = v;
                    break;
                }
            }
            if (next_node < 0) break;
            cur = next_node;
        }
        s_acc = acc;
        s_rslot = rslot;
        s_anchor_pos = s_path_pos[acc - 1];
        s_anchor_tok = static_cast<int64_t>(s_path_tok[acc - 1]);

        if (bid == 0) {
            for (int j = 0; j < act_w; ++j) a.commit_loc_out[base + j] = -1;
            if (ragged && b == a.B - 1) {
                for (int row = base + act_w; row < a.B * a.W; ++row) a.commit_loc_out[row] = -1;
            }
            for (int d = 0; d < acc; ++d) {
                a.commit_loc_out[base + s_path_node[d]] = s_path_swa_dst[d];
            }
            a.draft_req_slots_out[b] = rslot;
            a.draft_anchor_pos_out[b] = s_anchor_pos;
            a.markov_anchors_out[b] = s_anchor_tok;
            const int dbase = b * a.draft_block;
            const int d_tmp = (a.swa_draft_tmp_base > 0) ? a.swa_draft_tmp_base : a.draft_tmp_base;
            for (int j = 0; j < a.draft_block; ++j) {
                a.draft_ids_out[dbase + j] = (j == 0) ? static_cast<int32_t>(s_anchor_tok) : a.noise_tok;
                a.draft_pos_out[dbase + j] = s_anchor_pos + 1 + j;
                a.draft_loc_out[dbase + j] = d_tmp + dbase + j;
            }
            if (a.burst_step_idx != nullptr) {
                const int s = a.burst_step_idx[0];
                if (s >= 0 && s < DSV41_AQL_MAX_BURST_STEPS) {
                    if (a.burst_acc_counts != nullptr) a.burst_acc_counts[s * a.B + b] = acc;
                    if (a.burst_acc_tokens != nullptr) {
                        int32_t* dst = a.burst_acc_tokens + (s * a.B + b) * max_acc;
                        for (int j = 0; j < max_acc; ++j) dst[j] = (j < acc) ? s_path_tok[j] : -1;
                    }
                }
            }
            if (a.ngram_ring != nullptr && a.ngram_len != nullptr) {
                int32_t* ring = a.ngram_ring + b * DSV41_AQL_NGRAM_CAP;
                int32_t nlen = a.ngram_len[b];
                for (int d = 0; d < acc; ++d) {
                    ring[nlen & (DSV41_AQL_NGRAM_CAP - 1)] = s_path_tok[d];
                    ++nlen;
                }
                a.ngram_len[b] = nlen;
            }
            if (a.engram_hist_dev != nullptr) {
                int32_t* h = a.engram_hist_dev + b * 4;
                int32_t h0 = h[0], h1 = h[1], h2 = h[2];
                for (int d = 0; d < acc; ++d) {
                    h0 = h1; h1 = h2; h2 = a.verify_ids[base + s_path_node[d]];
                }
                h[0] = h0; h[1] = h1; h[2] = h2;
            }
        }
    }
    __syncthreads();

    const int acc = s_acc;
    if (bid < 40) {
        uint8_t* pool = a.swa_kv_ptrs[bid];
        for (int d = 0; d < acc; ++d) {
            copy_kv_v4_slot_256(pool, s_path_swa_src[d], s_path_swa_dst[d], a.kv_page_size, a.kv_page_stride, tid);
        }
    } else if (bid < 44) {
        const int k = bid - 40;  // 0..2 = C2, 3 = C1
        uint8_t* pool = a.comp_kv_ptrs[k];
        for (int d = 0; d < acc; ++d) {
            if (k == 3 || ((s_path_pos[d] & 1) != 0)) {
                copy_kv_v4_slot_256(pool, s_path_src[d], s_path_dst[d], a.kv_page_size, a.kv_page_stride, tid);
            }
        }
    } else if (bid < 48) {
        const int k = bid - 44;  // 0..2 = C2, 3 = C1
        uint8_t* pool = a.idx_k_ptrs[k];
        for (int d = 0; d < acc; ++d) {
            if (k == 3 || ((s_path_pos[d] & 1) != 0)) {
                copy_idxk_slot_256(pool, s_path_src[d], s_path_dst[d], a.idx_page_size, a.idx_page_stride, tid);
            }
        }
    } else if (bid < 51) {
        const int k = bid - 48;  // 0..2 = C2 state pools
        float* state_pool = a.c2_state_ptrs[k];
        const float* scratch = a.c2_scratch_ptrs[k];
        const int32_t rslot = s_rslot;
        // Copy each winning path token's 1024-float [cv, cs] into canonical c2_state_pool[rslot * ring + pos % ring]
        // 1024 floats = 256 x float4 -> exact 1 float4 per thread!
        for (int d = 0; d < acc; ++d) {
            const int node = s_path_node[d];
            const int32_t p = s_path_pos[d];
            const int64_t dst_row = static_cast<int64_t>(rslot) * a.c2_ring_size + (p % a.c2_ring_size);
            reinterpret_cast<float4*>(state_pool + dst_row * 1024)[tid] =
                reinterpret_cast<const float4*>(scratch + static_cast<int64_t>(base + node) * 1024)[tid];
        }
    }
}

// 11. Tree Burst Step Advance (1 WG x 256T):
//     Reads tree_out[b * 3 * W] produced by dsv41_markov_tree_k2_kernel and populates
//     next step's verify_ids, verify_pos, verify_loc (disjoint even-aligned scratch slots),
//     verify_req, verify_c2_loc (packed ((par+1)<<24)|(slot>>1) for odd pos), tree_parent, tv_cand!
extern "C" __global__ void __launch_bounds__(256, 2)
dsv41_aql_tree_burst_advance_kernel(Dsv41GlueTreeBurstAdvanceArgs a) {
    const int tid = threadIdx.x;
    const bool stoch_tree = ((a.pool_w & 0x200) != 0) && (a.B == 1);
    const int raw_pw = a.pool_w & 0xff;
    const int pw = (raw_pw > 0 && raw_pw <= 16) ? raw_pw : a.W;
    const bool ragged = (a.req_row_start_out != nullptr && a.active_w_out != nullptr && a.B >= 2);
    const int total_rows = a.B * a.W;
    const int max_dep = (a.max_tree_acc > 6 && a.max_tree_acc <= 16) ? (a.max_tree_acc - 1) : 5;

    __shared__ int32_t s_tok[8][16];
    __shared__ int32_t s_par[8][16];
    __shared__ int32_t s_dep[8][16];
    __shared__ float   s_prb[8][16];
    __shared__ int32_t s_psz[8];
    __shared__ int32_t s_leaf[8][2];        // top-2 deepest high-prob leaves per request
    __shared__ int32_t s_ngram_hit[8][6];   // [b][leaf_slot * 3 + tier] where tier 0=4-gram, 1=3-gram, 2=2-gram
    __shared__ int32_t s_anc_hit[8][2];     // [b][0]=depth-0 anchor 4-gram hit, [1]=depth-0 anchor 3-gram hit
    __shared__ int32_t s_mid_node[8][3];    // [b][0..2]=primary chain internal nodes at depth 1, 2, 3
    __shared__ int32_t s_mid_hit[8][3];     // [b][0..2]=4-gram hit pos for internal nodes at depth 1, 2, 3
    __shared__ int32_t s_start[8];
    __shared__ int32_t s_len[8];
    __shared__ uint64_t s_req_mask[8];
    __shared__ int32_t s_chosen[8][16];
    __shared__ int32_t s_map[8][16];

    if (tid < 8) {
        s_psz[tid] = 0;
        s_leaf[tid][0] = -1; s_leaf[tid][1] = -1;
#pragma unroll
        for (int k = 0; k < 6; ++k) s_ngram_hit[tid][k] = -1;
        s_anc_hit[tid][0] = -1; s_anc_hit[tid][1] = -1;
        s_mid_node[tid][0] = -1; s_mid_node[tid][1] = -1; s_mid_node[tid][2] = -1;
        s_mid_hit[tid][0] = -1; s_mid_hit[tid][1] = -1; s_mid_hit[tid][2] = -1;
        s_start[tid] = 0; s_len[tid] = 0; s_req_mask[tid] = 0ull;
    }
    __syncthreads();

    // Step 1: Load each request's candidate pool (up to pw <= 16 nodes from markov_tree_k2/k4!)
    if (tid < a.B) {
        const int b = tid;
        const int32_t* t_tok = a.tree_out + b * (4 * pw) + 0 * pw;
        const int32_t* t_par = a.tree_out + b * (4 * pw) + 1 * pw;
        const int32_t* t_dep = a.tree_out + b * (4 * pw) + 2 * pw;
        const int32_t* t_prb = a.tree_out + b * (4 * pw) + 3 * pw;
        int t_sz = 0;
        int leaf0 = -1, leaf0_d = 0;
        float leaf0_p = -1.0f;
        int leaf1 = -1, leaf1_d = 0;
        float leaf1_p = -1.0f;
        uint16_t has_child = 0;
        for (int j = 0; j < pw; ++j) {
            const bool active = (j == 0) || (t_par[j] >= 0);
            s_tok[b][j] = (j == 0) ? static_cast<int32_t>(a.markov_anchors[b]) : (active ? t_tok[j] : 0);
            s_par[b][j] = (j == 0) ? -1 : t_par[j];
            s_dep[b][j] = (j == 0) ? 0 : (active ? t_dep[j] : 0);
            s_prb[b][j] = (j == 0) ? 1.0f : (active ? (stoch_tree ? 0.5f : __int_as_float(t_prb[j])) : 0.0f);
            if (active) {
                t_sz = j + 1;
                if (j >= 1 && t_par[j] >= 0 && t_par[j] < 16) has_child |= (uint16_t)(1u << t_par[j]);
            }
        }
        for (int j = 1; j < t_sz; ++j) {
            if (s_par[b][j] < 0) continue;
            if ((has_child & (uint16_t)(1u << j)) != 0) continue; // true leaf only
            const int d = s_dep[b][j];
            const float pr = s_prb[b][j];
            if (d < 2) continue;
            if (d > leaf0_d || (d == leaf0_d && pr > leaf0_p)) {
                leaf1 = leaf0; leaf1_d = leaf0_d; leaf1_p = leaf0_p;
                leaf0 = j; leaf0_d = d; leaf0_p = pr;
            } else if (d > leaf1_d || (d == leaf1_d && pr > leaf1_p)) {
                leaf1 = j; leaf1_d = d; leaf1_p = pr;
            }
        }
        s_psz[b] = t_sz;
        s_leaf[b][0] = (leaf0 >= 0 && leaf0_d >= 2) ? leaf0 : -1;
        s_leaf[b][1] = (leaf1 >= 0 && leaf1_d >= 3 && leaf1_p >= 0.15f) ? leaf1 : -1;
        if (!ragged && !stoch_tree && leaf0 >= 0) {
            for (int cur = s_par[b][leaf0]; cur > 0; cur = s_par[b][cur]) {
                const int cd = s_dep[b][cur];
                if (cd >= 1 && cd <= 3 && s_prb[b][cur] >= 0.25f) s_mid_node[b][cd - 1] = cur;
            }
        }
    }
    __syncthreads();

    // Step 2: Parallel 256-thread hierarchical 4-gram / 3-gram / 2-gram suffix search across top-2 leaves!
    // Reuse all request lanes for each eligible leaf, including single-leaf trees.
    if (a.ngram_ring != nullptr && a.ngram_len != nullptr && max_dep > 5 && (!stoch_tree || s_psz[0] < pw)) {
        const int stride = scan_lanes_per_request(a.B);
        const int b = tid / stride;
        const int sub = tid & (stride - 1);
        if (b < a.B) {
            const int32_t* ring = a.ngram_ring + b * DSV41_AQL_NGRAM_CAP;
            const int32_t nlen = a.ngram_len[b];
            const int avail = (nlen < DSV41_AQL_NGRAM_CAP) ? nlen : DSV41_AQL_NGRAM_CAP;
            if (avail >= 3) {
                constexpr int MASK = DSV41_AQL_NGRAM_CAP - 1;
                const int start_i = nlen - avail;
                // Fused single-pass 16K ring scan covering leaf0, leaf1, AND depth-0 anchor (3x fewer HBM loads, bit-identical!).
                int32_t l_t3[2] = {-1, -1}, l_t2[2] = {-1, -1}, l_t1[2] = {-1, -1}, l_t0[2] = {-1, -1};
                bool l_w4[2] = {false, false}, l_w3[2] = {false, false}, l_w2[2] = {false, false};
                bool any_leaf = false;
                for (int ls = 0; ls < 2; ++ls) {
                    const int leaf = s_leaf[b][ls];
                    if (leaf < 0) continue;
                    const int p1 = s_par[b][leaf];
                    if (p1 < 0) continue;
                    const int p2 = s_par[b][p1];
                    const int p3 = (p2 >= 0) ? s_par[b][p2] : -1;
                    l_t3[ls] = s_tok[b][leaf];
                    l_t2[ls] = s_tok[b][p1];
                    l_t1[ls] = (p2 >= 0) ? s_tok[b][p2] : -1;
                    l_t0[ls] = (p3 >= 0) ? s_tok[b][p3] : -1;
                    l_w4[ls] = (p3 >= 0 && avail >= 5);
                    l_w3[ls] = (p2 >= 0 && avail >= 4);
                    l_w2[ls] = (!ragged && ls == 0 && s_dep[b][leaf] >= 4 && s_prb[b][leaf] >= 0.40f && avail >= 3);
                    if (l_w2[ls] || l_w3[ls] || l_w4[ls]) any_leaf = true;
                }
                const bool do_anc = (!ragged && avail >= 5);
                const int32_t q3 = do_anc ? ring[(nlen - 1) & MASK] : -1;
                const int32_t q2 = do_anc ? ring[(nlen - 2) & MASK] : -1;
                const int32_t q1 = do_anc ? ring[(nlen - 3) & MASK] : -1;
                const int32_t q0 = do_anc ? ring[(nlen - 4) & MASK] : -1;
                int32_t m_t3[3] = {-1, -1, -1}, m_t2[3] = {-1, -1, -1}, m_t1[3] = {-1, -1, -1}, m_t0[3] = {-1, -1, -1};
                bool needm[3] = {false, false, false};
                if (do_anc) {
                    const int n1 = s_mid_node[b][0], n2 = s_mid_node[b][1], n3 = s_mid_node[b][2];
                    if (n1 > 0) {
                        m_t3[0] = s_tok[b][n1]; m_t2[0] = q3; m_t1[0] = q2; m_t0[0] = q1; needm[0] = true;
                    }
                    if (n2 > 0 && n1 > 0) {
                        m_t3[1] = s_tok[b][n2]; m_t2[1] = s_tok[b][n1]; m_t1[1] = q3; m_t0[1] = q2; needm[1] = true;
                    }
                    if (n3 > 0 && n2 > 0 && n1 > 0) {
                        m_t3[2] = s_tok[b][n3]; m_t2[2] = s_tok[b][n2]; m_t1[2] = s_tok[b][n1]; m_t0[2] = q3; needm[2] = true;
                    }
                }
                int b4[2] = {-1, -1}, b3[2] = {-1, -1}, b2[2] = {-1, -1};
                int a4 = -1, a3 = -1;
                int mh[3] = {-1, -1, -1};
                if (any_leaf || do_anc) {
                    bool need0 = (l_w2[0] || l_w3[0] || l_w4[0]);
                    bool need1 = (l_w2[1] || l_w3[1] || l_w4[1]);
                    bool needa = do_anc;
                    for (int pos = (nlen - 2) - sub; pos >= start_i + 1 && (need0 || need1 || needa || needm[0] || needm[1] || needm[2]); pos -= stride) {
                        const int32_t rv = ring[pos & MASK];
                        if (need0 && rv == l_t3[0] && ring[(pos - 1) & MASK] == l_t2[0]) {
                            if (l_w2[0] && b2[0] < 0) b2[0] = pos + 1;
                            if (!l_w3[0]) need0 = false;
                            else if (pos >= start_i + 2 && ring[(pos - 2) & MASK] == l_t1[0]) {
                                if (b3[0] < 0) b3[0] = pos + 1;
                                if (!l_w4[0]) need0 = false;
                                else if (pos >= start_i + 3 && ring[(pos - 3) & MASK] == l_t0[0]) { b4[0] = pos + 1; need0 = false; }
                            }
                        }
                        if (need1 && rv == l_t3[1] && ring[(pos - 1) & MASK] == l_t2[1]) {
                            if (l_w2[1] && b2[1] < 0) b2[1] = pos + 1;
                            if (!l_w3[1]) need1 = false;
                            else if (pos >= start_i + 2 && ring[(pos - 2) & MASK] == l_t1[1]) {
                                if (b3[1] < 0) b3[1] = pos + 1;
                                if (!l_w4[1]) need1 = false;
                                else if (pos >= start_i + 3 && ring[(pos - 3) & MASK] == l_t0[1]) { b4[1] = pos + 1; need1 = false; }
                            }
                        }
                        if (needa && pos <= nlen - 3 && pos >= start_i + 3 && rv == q3 &&
                            ring[(pos - 1) & MASK] == q2 && ring[(pos - 2) & MASK] == q1) {
                            if (a3 < 0) a3 = pos + 1;
                            if (ring[(pos - 3) & MASK] == q0) { a4 = pos + 1; needa = false; }
                        }
#pragma unroll
                        for (int mk = 0; mk < 3; ++mk) {
                            if (needm[mk] && pos >= start_i + 3 && rv == m_t3[mk] &&
                                ring[(pos - 1) & MASK] == m_t2[mk] &&
                                ring[(pos - 2) & MASK] == m_t1[mk] &&
                                ring[(pos - 3) & MASK] == m_t0[mk]) {
                                mh[mk] = pos + 1;
                                needm[mk] = false;
                            }
                        }
                    }
                    for (int ls = 0; ls < 2; ++ls) {
                        if (b4[ls] >= 0) atomicMax(&s_ngram_hit[b][ls * 3 + 0], b4[ls]);
                        if (b3[ls] >= 0) atomicMax(&s_ngram_hit[b][ls * 3 + 1], b3[ls]);
                        if (b2[ls] >= 0) atomicMax(&s_ngram_hit[b][ls * 3 + 2], b2[ls]);
                    }
                    if (a4 >= 0) atomicMax(&s_anc_hit[b][0], a4);
                    if (a3 >= 0) atomicMax(&s_anc_hit[b][1], a3);
#pragma unroll
                    for (int mk = 0; mk < 3; ++mk) {
                        if (mh[mk] >= 0) atomicMax(&s_mid_hit[b][mk], mh[mk]);
                    }
                }
            }
        }
    }
    __syncthreads();

    // Append verified 4/3/2-gram suffix chain into candidate pool (up to 16 nodes/req, depth <= max_dep <= 15!)
    if (tid < a.B && a.ngram_ring != nullptr && a.ngram_len != nullptr && max_dep > 5 && (!stoch_tree || s_psz[0] < pw)) {
        const int b = tid;
        const int32_t* ring = a.ngram_ring + b * DSV41_AQL_NGRAM_CAP;
        const int32_t nlen = a.ngram_len[b];
        int t_sz = s_psz[b];
        const int max_pool_b = ragged ? 16 : a.W;
        for (int ls = 0; ls < 2; ++ls) {
            const int leaf = s_leaf[b][ls];
            if (leaf < 0 || leaf >= t_sz) continue;
            int hit_pos = s_ngram_hit[b][ls * 3 + 0];
            float decay = 0.92f;
            int ext_cap = 10;
            bool can_evict = true;
            if (hit_pos < 0) {
                hit_pos = s_ngram_hit[b][ls * 3 + 1];
                decay = 0.85f;
                ext_cap = 8;
            }
            if (hit_pos < 0 && ls == 0 && !ragged) {
                // 2-gram fallback ONLY fills free slots (NEVER evicts Markov tree branches!)
                hit_pos = s_ngram_hit[b][ls * 3 + 2];
                decay = 0.72f;
                ext_cap = 3;
                can_evict = false;
            }
            if (hit_pos < 0 || hit_pos >= nlen) continue;
            int cur_par = leaf;
            int cur_dep = s_dep[b][leaf];
            float cur_pr = s_prb[b][leaf];
            if (!ragged && !stoch_tree && ls == 0 && can_evict) {
                // Only pop weakest tail leaves (> leaf, so NEVER ancestors of leaf!) when verified 4/3-gram beats them!
                int max_ext = 0;
                float sim_pr = cur_pr;
                int sim_dep = cur_dep;
                int sim_hp = hit_pos;
                int sim_sz = t_sz;
                while (sim_dep < max_dep && sim_hp < nlen && max_ext < ext_cap) {
                    sim_pr *= decay;
                    if (sim_sz < max_pool_b) {
                        ++sim_sz; ++max_ext; ++sim_dep; ++sim_hp;
                    } else if (t_sz - 1 > leaf && s_prb[b][t_sz - 1] < sim_pr) {
                        --t_sz; ++max_ext; ++sim_dep; ++sim_hp;
                    } else {
                        break;
                    }
                }
            }
            int appended = 0;
            while (t_sz < max_pool_b && cur_dep < max_dep && hit_pos < nlen && appended < ext_cap) {
                cur_pr *= decay;
                if (!ragged && ls > 0 && cur_pr < 0.12f) break;
                s_tok[b][t_sz] = ring[hit_pos & (DSV41_AQL_NGRAM_CAP - 1)];
                s_par[b][t_sz] = cur_par;
                s_dep[b][t_sz] = ++cur_dep;
                s_prb[b][t_sz] = cur_pr;
                if (stoch_tree) a.tree_out[3 * pw + t_sz] = -1;
                cur_par = t_sz;
                ++t_sz;
                ++hit_pos;
                ++appended;
            }
        }
        // Depth-0 anchor 4-gram / 3-gram prompt-lookup grafting (fills free slots or replaces weak tail leaves!)
        if (!ragged && !stoch_tree) {
            int ahit = s_anc_hit[b][0];
            float adecay = 0.88f;
            float astart = 0.85f;
            int acap = 8;
            bool aevict = true;
            if (ahit < 0) {
                ahit = s_anc_hit[b][1];
                adecay = 0.78f;
                astart = 0.65f;
                acap = 4;
                aevict = true;
            }
            if (ahit >= 0 && ahit < nlen) {
                // Walk existing tree from root along matching children to avoid duplicate siblings!
                int cur = 0;
                int hp = ahit;
                while (hp < nlen && s_dep[b][cur] < max_dep) {
                    const int32_t nt = ring[hp & (DSV41_AQL_NGRAM_CAP - 1)];
                    int child = -1;
                    for (int v = cur + 1; v < t_sz; ++v) {
                        if (s_par[b][v] == cur && s_tok[b][v] == nt) { child = v; break; }
                    }
                    if (child < 0) break;
                    cur = child;
                    ++hp;
                }
                int cur_dep = s_dep[b][cur];
                float cur_pr = (cur == 0) ? astart : fmaxf(s_prb[b][cur], 0.55f);
                if (aevict && hp < nlen && cur_dep < max_dep) {
                    int sim_ext = 0, sim_dep = cur_dep, sim_hp = hp, sim_sz = t_sz;
                    float sim_pr = cur_pr;
                    while (sim_dep < max_dep && sim_hp < nlen && sim_ext < acap) {
                        sim_pr *= adecay;
                        if (sim_sz < max_pool_b) {
                            ++sim_sz; ++sim_ext; ++sim_dep; ++sim_hp;
                        } else if (t_sz - 1 > cur && s_prb[b][t_sz - 1] < sim_pr) {
                            --t_sz; ++sim_ext; ++sim_dep; ++sim_hp;
                        } else {
                            break;
                        }
                    }
                }
                int app = 0;
                while (t_sz < max_pool_b && cur_dep < max_dep && hp < nlen && app < acap) {
                    cur_pr *= adecay;
                    if (cur_pr < 0.15f) break;
                    s_tok[b][t_sz] = ring[hp & (DSV41_AQL_NGRAM_CAP - 1)];
                    s_par[b][t_sz] = cur;
                    s_dep[b][t_sz] = ++cur_dep;
                    s_prb[b][t_sz] = cur_pr;
                    cur = t_sz;
                    ++t_sz;
                    ++hp;
                    ++app;
                }
            }
            // Internal primary-chain 4-gram grafting (depths 3, 2, 1) -> catches exact prompt/self-copy continuations
            // when anchor was ambiguous (e.g. newline/punct) and leaf0 diverged at deeper steps!
            for (int mk = 2; mk >= 0; --mk) {
                const int mnode = s_mid_node[b][mk];
                int hp = s_mid_hit[b][mk];
                if (mnode <= 0 || mnode >= t_sz || hp < 0 || hp >= nlen) continue;
                int cur = mnode;
                while (hp < nlen && s_dep[b][cur] < max_dep) {
                    const int32_t nt = ring[hp & (DSV41_AQL_NGRAM_CAP - 1)];
                    int child = -1;
                    for (int v = cur + 1; v < t_sz; ++v) {
                        if (s_par[b][v] == cur && s_tok[b][v] == nt) { child = v; break; }
                    }
                    if (child < 0) break;
                    cur = child;
                    ++hp;
                }
                int cur_dep = s_dep[b][cur];
                float cur_pr = fmaxf(s_prb[b][cur], 0.50f);
                constexpr float mdecay = 0.88f;
                constexpr int mcap = 6;
                if (hp < nlen && cur_dep < max_dep) {
                    int sim_ext = 0, sim_dep = cur_dep, sim_hp = hp, sim_sz = t_sz;
                    float sim_pr = cur_pr;
                    while (sim_dep < max_dep && sim_hp < nlen && sim_ext < mcap) {
                        sim_pr *= mdecay;
                        if (sim_sz < max_pool_b) {
                            ++sim_sz; ++sim_ext; ++sim_dep; ++sim_hp;
                        } else if (t_sz - 1 > cur && s_prb[b][t_sz - 1] < sim_pr) {
                            --t_sz; ++sim_ext; ++sim_dep; ++sim_hp;
                        } else {
                            break;
                        }
                    }
                }
                int app = 0;
                while (t_sz < max_pool_b && cur_dep < max_dep && hp < nlen && app < mcap) {
                    cur_pr *= mdecay;
                    if (cur_pr < 0.15f) break;
                    s_tok[b][t_sz] = ring[hp & (DSV41_AQL_NGRAM_CAP - 1)];
                    s_par[b][t_sz] = cur;
                    s_dep[b][t_sz] = ++cur_dep;
                    s_prb[b][t_sz] = cur_pr;
                    cur = t_sz;
                    ++t_sz;
                    ++hp;
                    ++app;
                }
            }
        }
        s_psz[b] = t_sz;
    }
    __syncthreads();

    if (ragged) {
        // GLOBAL BEST-FIRST RAGGED TREE ALLOCATOR across ALL B requests inside M = B * W rows!
        // Every request starts with root (node 0); remaining `M - B` slots go to the globally highest-prob
        // parent-valid tree node across ALL requests (pruning dead nodes below `a.prune_thr` -> live M_active compaction!).
        // Parallel 128-thread (2-wave) Global Best-First Ragged Tree Allocator (replaces 65us serial loop -> ~5us!):
        // Each thread tid in 0..127 owns candidate `(b = tid >> 4, j = tid & 15)` in registers!
        __shared__ uint64_t s_wbest[2];
        if (tid < 128) {
            const int b = tid >> 4;
            const int j = tid & 15;
            s_map[b][j] = (j == 0 && b < a.B) ? 0 : -1;
            if (j == 0 && b < a.B) { s_chosen[b][0] = 0; s_len[b] = 1; }
        }
        __syncthreads();
        {
            const int b = tid >> 4;
            const int j = tid & 15;
            const bool active_c = (tid < 128) && (b < a.B) && (j >= 1) && (j < s_psz[b]);
            const int par = active_c ? s_par[b][j] : -1;
            const float pr = active_c ? s_prb[b][j] : -1.0f;
            const uint64_t my_key = active_c
                ? (((uint64_t)__float_as_uint(pr) << 32) | (uint64_t)(255 - tid))
                : 0ull;
            const float thr = (a.prune_thr > 0.0f) ? a.prune_thr : 0.0f;
            const uint64_t thr_key = (thr > 0.0f) ? ((uint64_t)__float_as_uint(thr) << 32) : 0ull;
            bool picked = false;
            int rem = total_rows - a.B;
            const int wave = tid >> 6;
            while (rem > 0) {
                uint64_t cand = (active_c && !picked && s_len[b] < 16 && par >= 0 && s_map[b][par] >= 0) ? my_key : 0ull;
                if (tid < 128) {
#pragma unroll
                    for (int sh = 32; sh >= 1; sh >>= 1) {
                        const uint32_t olo = (uint32_t)__shfl_xor((int)(uint32_t)cand, sh);
                        const uint32_t ohi = (uint32_t)__shfl_xor((int)(uint32_t)(cand >> 32), sh);
                        const uint64_t ov = ((uint64_t)ohi << 32) | olo;
                        if (ov > cand) cand = ov;
                    }
                    if ((tid & 63) == 0) s_wbest[wave] = cand;
                }
                __syncthreads();
                const uint64_t best = (s_wbest[0] >= s_wbest[1]) ? s_wbest[0] : s_wbest[1];
                if (best == 0ull || (thr_key != 0ull && best < thr_key)) break;
                const int win_tid = 255 - (int)(best & 255ull);
                if (tid == win_tid) {
                    picked = true;
                    const int loc_idx = s_len[b]++;
                    s_map[b][j] = loc_idx;
                    s_chosen[b][loc_idx] = j;
                }
                __syncthreads();
                --rem;
            }
        }
        if (tid == 0) {
            int off = 0;
            for (int b = 0; b < a.B; ++b) {
                s_start[b] = off;
                off += s_len[b];
            }
            const uint64_t full = (off >= 64) ? ~0ull : ((1ull << off) - 1ull);
            if (a.valid_rows_mask_out != nullptr) {
                a.valid_rows_mask_out[0] = (off > 0) ? off : 1;  // LIVE sp.M COMPACTION IN ALL 40 LAYERS!
                a.valid_rows_mask_out[1] = static_cast<int32_t>(full & 0xffffffffull);
                a.valid_rows_mask_out[2] = static_cast<int32_t>(full >> 32);
                a.valid_rows_mask_out[3] = 0;
            }
            // Safe inactive tail padding (loc == -1 => SWA/C1/C2 skip writes, tree_parent == -2!)
            const int32_t rslot0 = a.draft_req_slots[0];
            const int32_t p0 = a.draft_anchor_pos[0] + 1;
            const int32_t tok0 = static_cast<int32_t>(a.markov_anchors[0]);
            for (int row = off; row < total_rows; ++row) {
                a.verify_ids[row] = tok0;
                a.verify_pos[row] = p0;
                a.verify_loc[row] = -1;
                if (a.verify_swa_loc != nullptr) a.verify_swa_loc[row] = -1;
                a.verify_req[row] = rslot0;
                a.verify_c2_loc[row] = 0;
                a.tree_parent_out[row] = -2;
                a.tv_cand[row] = -2LL;
                if (a.row_base_out != nullptr) a.row_base_out[row] = row;
            }
        }
        __syncthreads();
        if (tid < a.B) {
            const int b = tid;
            const int base = s_start[b];
            const int act_w = s_len[b];
            const int32_t rslot = a.draft_req_slots[b];
            const int32_t start = a.draft_anchor_pos[b] + 1;
            a.req_row_start_out[b] = base;
            a.active_w_out[b] = act_w;
            int32_t loc_par[16];
            for (int j = 0; j < act_w; ++j) {
                const int pid = s_chosen[b][j];
                loc_par[j] = (j == 0) ? -1 : s_map[b][s_par[b][pid]];
            }
            for (int j = 0; j < act_w; ++j) {
                const int row = base + j;
                const int pid = s_chosen[b][j];
                const int32_t tok = s_tok[b][pid];
                const int32_t par = loc_par[j];
                const int32_t dep = s_dep[b][pid];
                const int32_t p = start + dep;
                const int32_t sl = a.tree_tmp_base + row;
                a.verify_ids[row] = tok;
                a.verify_pos[row] = p;
                a.verify_loc[row] = sl;
                if (a.verify_swa_loc != nullptr) a.verify_swa_loc[row] = a.swa_tree_tmp_base + row;
                a.verify_req[row] = rslot;
                a.tree_parent_out[row] = par;
                if (a.row_base_out != nullptr) a.row_base_out[row] = base;
                // Global parent batch row encoded in upper 8 bits for C2 (`raw_loc_i64 == 0` ragged tree mode!)
                const int g_par = (par >= 0) ? (base + par) : -1;
                a.verify_c2_loc[row] = (p & 1) ? (((g_par + 1) << 24) | sl) : 0;
                int64_t cand = -1LL;
                for (int v = j + 1; v < act_w; ++v) {
                    if (loc_par[v] == j) { cand = static_cast<int64_t>(s_tok[b][s_chosen[b][v]]); break; }
                }
                a.tv_cand[row] = cand;
            }
        }
    } else {
        if (tid < a.B) {
            const int b = tid;
            const int base = b * a.W;
            const int t_sz = (s_psz[b] < a.W) ? s_psz[b] : a.W;
            const int32_t rslot = a.draft_req_slots[b];
            const int32_t start = a.draft_anchor_pos[b] + 1;
            const int32_t slot_base = a.tree_tmp_base + b * a.W;
            const int32_t swa_slot_base = a.swa_tree_tmp_base + b * a.W;
            uint64_t rmask = 0ull;
            for (int j = 0; j < a.W; ++j) {
                const int row = base + j;
                const bool active = (j < t_sz) && ((j == 0) || (s_par[b][j] >= 0));
                const int32_t tok = active ? s_tok[b][j] : 0;
                const int32_t par = active ? s_par[b][j] : -2;
                const int32_t dep = active ? s_dep[b][j] : 0;
                const int32_t p = start + dep;
                const int32_t sl = active ? (slot_base + j) : -1;
                a.verify_ids[row] = tok;
                a.verify_pos[row] = p;
                a.verify_loc[row] = sl;
                if (a.verify_swa_loc != nullptr) a.verify_swa_loc[row] = active ? (swa_slot_base + j) : -1;
                a.verify_req[row] = rslot;
                a.tree_parent_out[row] = par;
                a.verify_c2_loc[row] = (active && (p & 1)) ? (((par + 1) << 24) | sl) : 0;
                int64_t cand = active ? -1LL : -2LL;
                if (active) {
                    rmask |= (1ull << row);
                    for (int v = j + 1; v < t_sz; ++v) {
                        if (s_par[b][v] == j) { cand = static_cast<int64_t>(s_tok[b][v]); break; }
                    }
                }
                a.tv_cand[row] = cand;
            }
            s_req_mask[b] = rmask;
            s_len[b] = t_sz;
        }
        __syncthreads();
        if (tid == 0 && a.valid_rows_mask_out != nullptr) {
            uint64_t full = 0ull;
            for (int b = 0; b < a.B; ++b) full |= s_req_mask[b];
            a.valid_rows_mask_out[0] = (a.B == 1 && s_len[0] > 0) ? s_len[0] : -1;
            a.valid_rows_mask_out[1] = static_cast<int32_t>(full & 0xffffffffull);
            a.valid_rows_mask_out[2] = static_cast<int32_t>(full >> 32);
            a.valid_rows_mask_out[3] = 0;
        }
    }
    if (tid == 0 && a.burst_step_idx != nullptr) {
        const int nxt = a.burst_step_idx[0] + 1;
        const int lim = a.burst_step_idx[1];
        a.burst_step_idx[0] = (lim > 0 && nxt >= lim) ? 0 : nxt;
    }
}
// 12. Tree Engram Hasher (1 WG x 64T): walks exact tree parent chain for each node's 3 predecessors!
extern "C" __global__ void __launch_bounds__(64, 1)
dsv41_aql_tree_compute_engram_hashes_kernel(Dsv41GlueTreeComputeEngramHashesArgs a) {
    const int row = threadIdx.x;
    const int total_rows = a.B * a.W;
    if (row >= total_rows) return;
    int b = row / a.W, base = b * a.W, j = row - base;
    if (a.req_row_start != nullptr && a.active_w != nullptr) {
        bool found = false;
        for (int k = 0; k < a.B; ++k) {
            const int st = a.req_row_start[k], ln = a.active_w[k];
            if (row >= st && row < st + ln) { b = k; base = st; j = row - st; found = true; break; }
        }
        if (!found) { b = 0; base = 0; j = 0; }
    }
    const int32_t* hb = a.engram_hist_dev + b * 4;
    int32_t anc[3];
    int n_anc = 0;
    int cur = a.tree_parent[base + j];
    while (cur >= 0 && n_anc < 3) {
        anc[n_anc++] = a.verify_ids[base + cur];
        cur = a.tree_parent[base + cur];
    }
    int32_t hist[3];
    if (n_anc == 0) {
        hist[0] = hb[0]; hist[1] = hb[1]; hist[2] = hb[2];
    } else if (n_anc == 1) {
        hist[0] = hb[1]; hist[1] = hb[2]; hist[2] = anc[0];
    } else if (n_anc == 2) {
        hist[0] = hb[2]; hist[1] = anc[1]; hist[2] = anc[0];
    } else {
        hist[0] = anc[2]; hist[1] = anc[1]; hist[2] = anc[0];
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
    int num_gpus = 4;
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

static uint64_t host_fill_aql_program(
    hsa_queue_t* q, hsa_signal_t comp_sig, const AqlOpDesc* ops, size_t n_ops, int n_steps) {
    if (!ops || n_ops == 0 || n_steps <= 0) return UINT64_MAX;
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
    return base + total_pkts - 1ULL;
}

static void host_emit_aql_program(
    hsa_queue_t* q, hsa_signal_t comp_sig, const AqlOpDesc* ops, size_t n_ops, int n_steps) {
    const uint64_t db = host_fill_aql_program(q, comp_sig, ops, n_ops, n_steps);
    if (db != UINT64_MAX) hsa_signal_store_screlease(q->doorbell_signal, int64_t(db));
}
static void free_program_device_mem(CompiledAqlProgram& p, int num_gpus) {
    for (int g = 0; g < num_gpus; ++g) {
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

extern "C" int dsv41_aql_init_tp(
    int num_gpus,
    const char* aux_fused_elf,
    const char* compress_index_elf,
    const char* fp8_block32_elf,
    const char* mxfp4_moe_elf,
    const char* sparse_attn_elf,
    const char* tv_w8a16_elf,
    const char* markov_draft_elf,
    const char* self_glue_elf,
    void* pinned_guard_u32_32) {
    if (g_ctx) return (g_ctx->num_gpus == num_gpus) ? 0 : -10;
    if (num_gpus != 4 && num_gpus != 8) return -11;

    hsa_status_t st = hsa_init();
    if (st != HSA_STATUS_SUCCESS) {
        std::fprintf(stderr, "[dsv41_aql] FATAL: hsa_init failed (%d)\n", int(st));
        return -1;
    }
    HsaGpuList gpus;
    hsa_iterate_agents(find_gpu_cb, &gpus);
    if (static_cast<int>(gpus.devs.size()) < num_gpus) {
        std::fprintf(stderr, "[dsv41_aql] FATAL: need %d GPUs, found %zu\n", num_gpus, gpus.devs.size());
        return -2;
    }

    auto ctx = std::make_unique<Dsv41AqlCtx>();
    ctx->num_gpus = num_gpus;
    for (int g = 0; g < num_gpus; ++g) {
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
        const int32_t engram_xgmi_cov5 = (num_gpus == 8) ? 168 : 136;
        lk(DK_AUX_ENGRAM_GATHER_XGMI_FP8,    e_aux, "_ZN15dsv41_aux_fused31dsv41_engram_gather_xgmi_kernelILb0EEEvNS_22EngramGatherXgmiParamsE.kd", engram_xgmi_cov5);
        lk(DK_AUX_ENGRAM_GATHER_XGMI_FP4,    e_aux, "_ZN15dsv41_aux_fused31dsv41_engram_gather_xgmi_kernelILb1EEEvNS_22EngramGatherXgmiParamsE.kd", engram_xgmi_cov5);
        lk(DK_AUX_ENGRAM_GATE_XGMI,          e_aux, "_ZN15dsv41_aux_fused29dsv41_engram_gate_xgmi_kernelENS_20EngramGateXgmiParamsE.kd");
        lk(DK_AUX_MHC_COMBINE_RMSNORM,       e_aux, "_ZN15dsv41_aux_fused32dsv41_mhc_combine_rmsnorm_kernelENS_23MhcCombineRmsnormParamsE.kd");
        lk(DK_AUX_DSPARK_COMMIT_KV_M1,       e_aux, "_ZN15dsv41_aux_fused36dsv41_dspark_commit_kv_3stage_kernelILi1EEEvNS_26DsparkCommitKv3StageParamsE.kd");
        lk(DK_AUX_DSPARK_COMMIT_KV_M2,       e_aux, "_ZN15dsv41_aux_fused36dsv41_dspark_commit_kv_3stage_kernelILi2EEEvNS_26DsparkCommitKv3StageParamsE.kd");
        lk(DK_AUX_DSPARK_COMMIT_KV_M3,       e_aux, "_ZN15dsv41_aux_fused36dsv41_dspark_commit_kv_3stage_kernelILi3EEEvNS_26DsparkCommitKv3StageParamsE.kd");
        // TP8 DsparkShardedAcceptXgmiParams has 8 peer IPC ptrs (424 bytes) vs TP4 4 peer IPC ptrs (392 bytes).
        const int32_t sharded_accept_cov5 = (num_gpus == 8) ? 424 : 392;
        lk(DK_AUX_DSPARK_SHARDED_ACCEPT_F32, e_aux, "_ZN15dsv41_aux_fused39dsv41_dspark_sharded_accept_xgmi_kernelILb1EEEvNS_29DsparkShardedAcceptXgmiParamsE.kd", sharded_accept_cov5);
        lk(DK_AUX_DSPARK_SHARDED_ACCEPT_BF16,e_aux, "_ZN15dsv41_aux_fused39dsv41_dspark_sharded_accept_xgmi_kernelILb0EEEvNS_29DsparkShardedAcceptXgmiParamsE.kd", sharded_accept_cov5);
        const int32_t tree_stoch_cov5 = (num_gpus == 8) ? 208 : 176;
        lk(DK_AUX_TREE_STOCH_ACCEPT_XGMI,    e_aux, "_ZN15dsv41_aux_fused35dsv41_tree_stoch_accept_xgmi_kernelENS_25TreeStochAcceptXgmiParamsE.kd", tree_stoch_cov5);

        // 2. dsv41_compress_index.elf
        lk(DK_C1_COMPRESS_M1,        e_cmp, "_ZN20dsv41_compress_index26c1_compress_1launch_kernelILi1EEEvNS_13C1FusedParamsE.kd");
        lk(DK_C1_COMPRESS_M2,        e_cmp, "_ZN20dsv41_compress_index26c1_compress_1launch_kernelILi2EEEvNS_13C1FusedParamsE.kd");
        lk(DK_C1_COMPRESS_M3,        e_cmp, "_ZN20dsv41_compress_index26c1_compress_1launch_kernelILi3EEEvNS_13C1FusedParamsE.kd");
        lk(DK_C2_COMPRESS_M1,        e_cmp, "_ZN20dsv41_compress_index26c2_compress_1launch_kernelILi1EEEvNS_13C2FusedParamsE.kd");
        lk(DK_C2_COMPRESS_M2,        e_cmp, "_ZN20dsv41_compress_index26c2_compress_1launch_kernelILi2EEEvNS_13C2FusedParamsE.kd");
        lk(DK_C2_COMPRESS_M3,        e_cmp, "_ZN20dsv41_compress_index26c2_compress_1launch_kernelILi3EEEvNS_13C2FusedParamsE.kd");
        lk(DK_RAD_1LAUNCH_M1,        e_cmp, "_ZN10rad_idx_v322rad_idx_1launch_kernelILi1EEEvNS_19RadIdx1LaunchParamsE.kd", 224);
        lk(DK_RAD_WQB_QW_M1,         e_cmp, "_ZN10rad_idx_v321rad_idx_wqb_qw_kernelILi1EEEvNS_17RadIdxWqbQwParamsE.kd");
        lk(DK_RAD_WQB_QW_M2,         e_cmp, "_ZN10rad_idx_v321rad_idx_wqb_qw_kernelILi2EEEvNS_17RadIdxWqbQwParamsE.kd");
        lk(DK_RAD_WQB_QW_M3,         e_cmp, "_ZN10rad_idx_v321rad_idx_wqb_qw_kernelILi3EEEvNS_17RadIdxWqbQwParamsE.kd");
        lk(DK_RAD_LOGITS_FULL_G1,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi1EEEvNS_18RadIdxLogitsParamsE.kd", 168);
        lk(DK_RAD_LOGITS_FULL_G2,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi2EEEvNS_18RadIdxLogitsParamsE.kd", 168);
        lk(DK_RAD_LOGITS_FULL_G3,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi3EEEvNS_18RadIdxLogitsParamsE.kd", 168);
        lk(DK_RAD_LOGITS_FULL_G6,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi6EEEvNS_18RadIdxLogitsParamsE.kd", 168);
        lk(DK_RAD_LOGITS_FULL_G12,   e_cmp, "rad_fp4_index_logits_v3_full_g12_kernel.kd", 168);
        if (!kt[DK_RAD_LOGITS_FULL_G12].obj)
            lk(DK_RAD_LOGITS_FULL_G12, e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi12EEEvNS_18RadIdxLogitsParamsE.kd", 168);
        lk(DK_RAD_LOGITS_FULL_G16,   e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb0ELi16EEEvNS_18RadIdxLogitsParamsE.kd", 168);
        lk(DK_RAD_LOGITS_CAND_G1,    e_cmp, "_ZN10rad_idx_v330rad_fp4_index_logits_v3_kernelILb1ELi1EEEvNS_18RadIdxLogitsParamsE.kd", 168);
        lk(DK_RAD_TOPK_FULL_S1,      e_cmp, "_ZN10rad_idx_v327rad_parallel_topk_v3_kernelILb0ELb0EEEvNS_23RadParallelTopKV3ParamsE.kd");
        lk(DK_RAD_TOPK_CAND_S1,      e_cmp, "_ZN10rad_idx_v327rad_parallel_topk_v3_kernelILb1ELb0EEEvNS_23RadParallelTopKV3ParamsE.kd");
        lk(DK_RAD_TOPK_FULL_SM,      e_cmp, "_ZN10rad_idx_v327rad_parallel_topk_v3_kernelILb0ELb1EEEvNS_23RadParallelTopKV3ParamsE.kd", 192);
        lk(DK_RAD_TOPK_CAND_SM,      e_cmp, "_ZN10rad_idx_v327rad_parallel_topk_v3_kernelILb1ELb1EEEvNS_23RadParallelTopKV3ParamsE.kd", 192);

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
        lk(DK_SA_B1_TREE,          e_sa, "dsv41_sparse_attn_b1_tree_kernel.kd");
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
        lk(DK_TV_FUSED_M8_NONORM,  e_tv, "_ZN14dsv41_tv_w8a1627dsv41_tv_w8a16_fused_kernelILi8ELi1ELb0ELi4EEEvNS_6ParamsE.kd", 256);
        lk(DK_TV_FUSED_M16_NONORM, e_tv, "_ZN14dsv41_tv_w8a1627dsv41_tv_w8a16_fused_kernelILi16ELi1ELb0ELi4EEEvNS_6ParamsE.kd", 256);
        lk(DK_TV_S1_M24_NONORM,    e_tv, "_ZN14dsv41_tv_w8a1629dsv41_tv_w8a16_s1_prod_kernelILi24ELi2ELb0ELi2EEEvNS_6ParamsE.kd");
        lk(DK_TV_S1_M32_NONORM,    e_tv, "_ZN14dsv41_tv_w8a1629dsv41_tv_w8a16_s1_prod_kernelILi32ELi2ELb0ELi2EEEvNS_6ParamsE.kd");
        lk(DK_TV_S1_M48_NONORM,    e_tv, "_ZN14dsv41_tv_w8a1629dsv41_tv_w8a16_s1_prod_kernelILi48ELi3ELb0ELi2EEEvNS_6ParamsE.kd");
        lk(DK_TV_S2_NONORM,        e_tv, "_ZN14dsv41_tv_w8a1631dsv41_tv_w8a16_s2_reduce_kernelILb0EEEvNS_6ParamsE.kd");
        lk(DK_DRAFT_LMH_W8A16_N1,  e_tv, "_ZN14dsv41_tv_w8a1633dsv41_draft_lmh_w8a16_bf16_kernelILi1EEEvNS_19DraftLmhW8A16ParamsE.kd");
        lk(DK_DRAFT_LMH_W8A16_N2,  e_tv, "_ZN14dsv41_tv_w8a1633dsv41_draft_lmh_w8a16_bf16_kernelILi2EEEvNS_19DraftLmhW8A16ParamsE.kd");
        lk(DK_DRAFT_LMH_W8A16_N3,  e_tv, "_ZN14dsv41_tv_w8a1633dsv41_draft_lmh_w8a16_bf16_kernelILi3EEEvNS_19DraftLmhW8A16ParamsE.kd");
        lk(DK_DRAFT_LMH_QUANT_I8,  e_tv, "_ZN14dsv41_tv_w8a1631dsv41_draft_lmh_quant_i8_kernelENS_18DraftLmhW8A8ParamsE.kd");
        lk(DK_DRAFT_LMH_W8A8_N2,   e_tv, "_ZN14dsv41_tv_w8a1632dsv41_draft_lmh_w8a8_bf16_kernelILi2EEEvNS_18DraftLmhW8A8ParamsE.kd");
        lk(DK_DRAFT_LMH_W8A8_N3,   e_tv, "_ZN14dsv41_tv_w8a1632dsv41_draft_lmh_w8a8_bf16_kernelILi3EEEvNS_18DraftLmhW8A8ParamsE.kd");

        // 7. dsv41_markov_draft.elf
        const int32_t mkv_cov5 = (num_gpus == 8) ? 216 : 184;
        lk(DK_MARKOV_BF16_GREEDY_NOSTORE_S1, e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb0ELb0ELb1EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_BF16_GREEDY_STORE_S1,   e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb0ELb1ELb1EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_BF16_SAMP_NOSTORE_S1,   e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb1ELb0ELb1EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_BF16_SAMP_STORE_S1,     e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb1ELb1ELb1EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_BF16_GREEDY_NOSTORE_SM, e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb0ELb0ELb0EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_BF16_GREEDY_STORE_SM,   e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb0ELb1ELb0EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_BF16_SAMP_NOSTORE_SM,   e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb1ELb0ELb0EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_BF16_SAMP_STORE_SM,     e_mkv, "_ZN18dsv41_markov_draft25dsv41_markov_draft_kernelILb0ELb1ELb1ELb0EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_TREE_K2_W6,             e_mkv, "_ZN18dsv41_markov_draft27dsv41_markov_tree_k2_kernelILi6EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_TREE_K2_W8,             e_mkv, "_ZN18dsv41_markov_draft27dsv41_markov_tree_k2_kernelILi8EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_TREE_K2_W12,            e_mkv, "_ZN18dsv41_markov_draft27dsv41_markov_tree_k2_kernelILi12EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_TREE_K2_W16,            e_mkv, "_ZN18dsv41_markov_draft27dsv41_markov_tree_k2_kernelILi16EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_TREE_K4_W8,             e_mkv, "_ZN18dsv41_markov_draft27dsv41_markov_tree_k4_kernelILi8EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_TREE_K4_W12,            e_mkv, "_ZN18dsv41_markov_draft27dsv41_markov_tree_k4_kernelILi12EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_TREE_K4_W16,            e_mkv, "_ZN18dsv41_markov_draft27dsv41_markov_tree_k4_kernelILi16EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_TREE_K4_STOCH_W12,      e_mkv, "_ZN18dsv41_markov_draft33dsv41_markov_tree_k4_stoch_kernelILi12EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);
        lk(DK_MARKOV_TREE_K4_STOCH_W16,      e_mkv, "_ZN18dsv41_markov_draft33dsv41_markov_tree_k4_stoch_kernelILi16EEEvNS_17MarkovDraftParamsE.kd", mkv_cov5);

        // 8. dsv41_aql_switch.elf (GPU glue)
        lk(DK_GLUE_BUILD_SWA_IDX,              e_glue, "dsv41_aql_build_swa_idx_kernel.kd", 72);
        lk(DK_GLUE_BUILD_COMP_IDX_SHORT,       e_glue, "dsv41_aql_build_comp_idx_short_kernel.kd", 56);
        lk(DK_GLUE_BUILD_DSPARK_DRAFT_SWA_IDX, e_glue, "dsv41_aql_build_draft_swa_idx_kernel.kd", 72);
        lk(DK_GLUE_MHC_STREAM_MEAN_CAT3,       e_glue, "dsv41_aql_mhc_stream_mean_cat3_kernel.kd", 32);
        lk(DK_GLUE_GREEDY_VERIFY_BRIDGE_DIRECT,e_glue, "dsv41_aql_greedy_verify_bridge_kernel.kd");
        lk(DK_GLUE_BURST_STEP_ADVANCE,         e_glue, "dsv41_aql_burst_step_advance_kernel.kd");
        lk(DK_GLUE_COMPUTE_ENGRAM_HASHES,      e_glue, "dsv41_aql_compute_engram_hashes_kernel.kd");
        lk(DK_GLUE_TREE_BUILD_SWA_IDX,         e_glue, "dsv41_aql_tree_build_swa_idx_kernel.kd", 96);
        lk(DK_GLUE_TREE_BUILD_COMP_IDX_SHORT,  e_glue, "dsv41_aql_tree_build_comp_idx_short_kernel.kd", 88);
        lk(DK_GLUE_TREE_VERIFY_BRIDGE_AND_COMPACT, e_glue, "dsv41_aql_tree_verify_bridge_and_compact_kernel.kd");
        lk(DK_GLUE_TREE_BURST_ADVANCE,         e_glue, "dsv41_aql_tree_burst_advance_kernel.kd");
        lk(DK_GLUE_TREE_COMPUTE_ENGRAM_HASHES, e_glue, "dsv41_aql_tree_compute_engram_hashes_kernel.kd");
        lk(DK_GLUE_XGMI_ALLGATHER_RAD_TP8, e_glue, "dsv41_aql_xgmi_allgather_rad_tp8_kernel.kd");
        for (int k = 0; k < DK_KERNEL_COUNT; ++k) {
            // Older compression modules may lack these two optional variants.
            // prog_add_op rejects an actual dispatch of an unresolved symbol.
            if (k == DK_RAD_LOGITS_FULL_G12 || k == DK_RAD_LOGITS_FULL_G16) continue;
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
    return dsv41_aql_init_tp(
        4, aux_fused_elf, compress_index_elf, fp8_block32_elf, mxfp4_moe_elf,
        sparse_attn_elf, tv_w8a16_elf, markov_draft_elf, self_glue_elf, pinned_guard_u32_32);
}

extern "C" void dsv41_aql_shutdown() {
    if (!g_ctx) return;
    const int n_gpu = g_ctx->num_gpus;
    {
        std::lock_guard<std::mutex> lk(g_ctx->prog_mu);
        for (auto& [_, prog] : g_ctx->progs) {
            if (prog) free_program_device_mem(*prog, n_gpu);
        }
        g_ctx->progs.clear();
    }
    for (int g = 0; g < n_gpu; ++g) {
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

extern "C" int dsv41_aql_num_gpus() {
    return g_ctx ? g_ctx->num_gpus : 0;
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
        if (it->second) free_program_device_mem(*it->second, g_ctx->num_gpus);
        g_ctx->progs.erase(it);
    }
}

extern "C" int dsv41_aql_prog_add_op(
    int prog_id, int g, int kid,
    const void* karg_data, int karg_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
    int barrier, int acq_scope, int rel_scope) {
    if (!g_ctx || g < 0 || g >= g_ctx->num_gpus || kid < 0 || kid >= DK_KERNEL_COUNT) return -1;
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

    const int n_gpu = g_ctx->num_gpus;
    for (int g = 0; g < n_gpu; ++g) {
        const size_t n = prog.staged_ka[g].size();
        if (n == 0) continue;
        (void)hipSetDevice(g);
        hipError_t e = hipMalloc(&prog.d_ka[g], n * sizeof(Dsv41KernArgSlot));
        if (e != hipSuccess) {
            free_program_device_mem(prog, n_gpu);
            return -3;
        }
        prog.ka_cap[g] = n;
        // Single bulk H2D memcpy per GPU (~0.03 ms for ~130 KB of kernargs!)
        e = hipMemcpy(prog.d_ka[g], prog.staged_ka[g].data(),
                      n * sizeof(Dsv41KernArgSlot), hipMemcpyHostToDevice);
        if (e != hipSuccess) {
            free_program_device_mem(prog, n_gpu);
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
    static std::unordered_map<int, int> prof_calls;
    static const bool prof_en = (std::getenv("LAMINAR_DSV41_AQL_PROF") != nullptr);
    if (__builtin_expect(prof_en && n_steps >= 1 && prog->h_ops[0].size() > 80 && ++prof_calls[prog_id] == 2, 0)) {
        const size_t n_ops = prog->h_ops[0].size();
        double sum_ms = 0.0;
        std::unordered_map<int, std::pair<int, double>> by_kid;
        for (int s = 0; s < n_steps; ++s) {
            for (size_t i = 0; i < n_ops; ++i) {
                auto ts0 = std::chrono::steady_clock::now();
                for (int g = 0; g < g_ctx->num_gpus; ++g) {
                    host_emit_aql_program(g_ctx->q[g], g_ctx->sig[g], &prog->h_ops[g][i], 1, 1);
                }
                for (int g = 0; g < g_ctx->num_gpus; ++g) {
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
    // Fill all GPUs' AQL rings first, then ring all doorbells back-to-back (<0.5 us) for zero start skew!
    uint64_t doorbells[NGPU]{};
    for (int g = 0; g < g_ctx->num_gpus; ++g) {
        doorbells[g] = host_fill_aql_program(g_ctx->q[g], g_ctx->sig[g],
                                             prog->h_ops[g].data(), prog->h_ops[g].size(), n_steps);
    }
    for (int g = 0; g < g_ctx->num_gpus; ++g) {
        if (doorbells[g] != UINT64_MAX) {
            hsa_signal_store_screlease(g_ctx->q[g]->doorbell_signal, int64_t(doorbells[g]));
        }
    }
    return 0;
}

extern "C" int dsv41_aql_wait() {
    if (!g_ctx) return -1;
    for (int g = 0; g < g_ctx->num_gpus; ++g) {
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

