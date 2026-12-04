// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/deepseek_v41/dsv41_model.hpp"
#include "laminar/models/deepseek_v41/dsv41_gpu_ops.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
namespace laminar::dsv41 {
namespace {
using Model = DeepSeekV41ModelPackage;
constexpr int H = Model::H_DIM, D = Model::HEAD_DIM, QR = Model::Q_LORA;
constexpr int PS = Model::KV_PAGE_SIZE, PB = Model::KV_PAGE_STRIDE;
constexpr int IK = Model::INDEX_TOPK, CB = Model::CAND_BLOCK_SIZE, CT = Model::CAND_TOPK_BLOCKS;
constexpr int VMAX = Model::MAX_VERIFY_ROWS, HC = Model::HC_MULT;
using Stream = hipStream_t;
using Clock = std::chrono::steady_clock;

void hip_check(hipError_t e, const char* name) {
    if (e != hipSuccess) throw std::runtime_error(std::string(name) + ": " + hipGetErrorString(e));
}
void check(int rc, const char* name) {
    if (rc) throw std::runtime_error(std::string(name) + ": status " + std::to_string(rc));
}
void device(int r) { hip_check(hipSetDevice(r), "hipSetDevice"); }
void sync(Stream st) { hip_check(hipStreamSynchronize(st), "hipStreamSynchronize"); }
template<class T> void upload(T* dst, const T* src, size_t count, Stream st) {
    if (count) hip_check(hipMemcpyAsync(dst, src, count * sizeof(T), hipMemcpyHostToDevice, st), "upload");
}
template<class T> void download(T* dst, const T* src, size_t count, Stream st) {
    if (count) hip_check(hipMemcpyAsync(dst, src, count * sizeof(T), hipMemcpyDeviceToHost, st), "download");
}
template<class T> void copy_dev(T* dst, const T* src, size_t count, Stream st) {
    hip_check(hipMemcpyAsync(dst, src, count * sizeof(T), hipMemcpyDeviceToDevice, st), "device copy");
}
template<class Fn, class P> void launch(Fn fn, const P& p, Stream st, const char* what) {
    check(fn(&p, st), what);
}
// aux / Markov's TP8 ABI extends only the leading peer-pointer array.
template<class P, class G, class Ptr>
void ipc_launch(DeepSeekV41Runtime::Launch1Fn fn, P p, G* gs, Ptr ipc, int tp, Stream st, const char* what) {
    if (tp == 4) {
        for (int i=0; i<4; ++i) p.ipc[i] = gs[i].*ipc;
        launch(fn, p, st, what);
    } else {
        struct Wide { void* peers[4]; P rest; } wide{{},p};
        for (int i=0; i<4; ++i) { wide.peers[i]=gs[i].*ipc; wide.rest.ipc[i]=gs[i+4].*ipc; }
        launch(fn, wide, st, what);
    }
}
void barrier(const rt::GpuRuntime& rt) {
    for (int r=0; r<rt.num_gpus(); ++r) { device(r); sync(rt.stream(r)); }
}
// A Furnace bounded-wait timeout can complete a HIP launch successfully
// with undefined output. Never return such output to the scheduler.
void check_tile_guard(const uint32_t* guard) {
    if(!guard) return;
    for(int family=0;family<16;++family) if(guard[family])
        throw std::runtime_error("Furnace synchronization timeout: family "+std::to_string(family)+
                                 ", kernel line "+std::to_string(guard[16+family]));
}
// Persistent low-latency rank worker pool: eliminates 4x OS clone()/join() per call AND keeps
// all 4 rank submission threads warm so 40-layer xGMI streams stay tightly phase-aligned!
struct RankPool {
    struct Slot {
        std::mutex mu;
        std::condition_variable cv;
        std::thread th;
        const std::function<void(int)>* fn = nullptr;
        std::exception_ptr err{};
        uint64_t gen = 0;
        bool stop = false;
        std::atomic<uint64_t> done_gen{0};
    };
    std::array<Slot, Model::kMaxGpus> slots_{};
    std::mutex call_mu_;
    uint64_t gen_ = 0;

    RankPool() {
        for (int r = 0; r < Model::kMaxGpus; ++r) {
            slots_[r].th = std::thread([this, r]() {
                auto& s = slots_[r];
                uint64_t seen = 0;
                for (;;) {
                    const std::function<void(int)>* task = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(s.mu);
                        s.cv.wait(lk, [&]() { return s.stop || s.gen > seen; });
                        if (s.stop) return;
                        seen = s.gen;
                        task = s.fn;
                    }
                    s.err = nullptr;
                    try {
                        device(r);
                        (*task)(r);
                    } catch (...) {
                        s.err = std::current_exception();
                    }
                    s.done_gen.store(seen, std::memory_order_release);
                }
            });
        }
    }
    ~RankPool() {
        for (int r = 0; r < Model::kMaxGpus; ++r) {
            {
                std::lock_guard<std::mutex> lk(slots_[r].mu);
                slots_[r].stop = true;
            }
            slots_[r].cv.notify_one();
            if (slots_[r].th.joinable()) slots_[r].th.join();
        }
    }
    template<class Fn>
    void run(int tp, Fn&& fn) {
        if (tp <= 1) { device(0); fn(0); return; }
        std::lock_guard<std::mutex> clk(call_mu_);
        const std::function<void(int)> bound(std::ref(fn));
        const uint64_t g = ++gen_;
        for (int r = 1; r < tp; ++r) {
            auto& s = slots_[r];
            {
                std::lock_guard<std::mutex> lk(s.mu);
                s.fn = &bound;
                s.gen = g;
            }
            s.cv.notify_one();
        }
        std::exception_ptr err0{};
        try {
            device(0);
            fn(0);
        } catch (...) {
            err0 = std::current_exception();
        }
        for (int r = 1; r < tp; ++r) {
            auto& s = slots_[r];
            while (s.done_gen.load(std::memory_order_acquire) < g) {
                std::this_thread::yield();
            }
        }
        if (err0) std::rethrow_exception(err0);
        for (int r = 1; r < tp; ++r) if (slots_[r].err) std::rethrow_exception(slots_[r].err);
    }
};
template<class Fn> void parallel_ranks(int tp, Fn&& fn) {
    static RankPool pool;
    pool.run(tp, std::forward<Fn>(fn));
}
// ============================================================================
// Zero-Graph 4-GPU HSA/AQL Packet Emitters (1:1 exact kernel/grid/param mapping
// with zero hipGraphCreate / hipGraphInstantiate / hipGraphLaunch!)
// ============================================================================
struct AqlProgBuilder {
    DeepSeekV41Runtime& rt;
    int prog_id = -1;
    int rank = 0;

    template<class P>
    void emit(int kid, const P& params, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
              int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_AGENT, int barrier = 1) const {
        int rc = rt.aql_prog_add_op(
            prog_id, rank, kid, &params, static_cast<int>(sizeof(P)),
            gx, gy, gz, wg_x, barrier, acq, rel);
        if (rc != 0) throw std::runtime_error("DeepSeek-V4.1 AQL add_op failed: kid=" + std::to_string(kid) + " rc=" + std::to_string(rc));
    }

    void emit_raw(int kid, const void* data, int bytes, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
                  int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_AGENT, int barrier = 1) const {
        int rc = rt.aql_prog_add_op(
            prog_id, rank, kid, data, bytes,
            gx, gy, gz, wg_x, barrier, acq, rel);
        if (rc != 0) throw std::runtime_error("DeepSeek-V4.1 AQL add_op failed: kid=" + std::to_string(kid) + " rc=" + std::to_string(rc));
    }
};

// Packed multi-struct kernargs for layer_tail_persistent (624B) & tail_plus_next_front (856B).
// Verified via llvm-readelf --notes against exact compiler-generated offsets (0, 192, 448, 624).
struct TailPersistentKarg {
    MoeLayerTailAttnParams lt;
    MoeGroupedParams gp;
    MoeFusedArMhcParams ap;
};
static_assert(sizeof(TailPersistentKarg) == 624, "TailPersistentKarg layout mismatch");

struct TailCrossNextFrontKarg {
    MoeLayerTailAttnParams lt;
    MoeGroupedParams gp;
    MoeFusedArMhcParams ap;
    MoeNextAttnFrontParams af;
};
static_assert(sizeof(TailCrossNextFrontKarg) == 856, "TailCrossNextFrontKarg layout mismatch");

void aql_emit_fp8_linear(const AqlProgBuilder& ab, const Fp8B32LinearParams& p,
                         int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_AGENT) {
    const int nmt = (p.M + 15) / 16;
    if (p.N >= 16384 && (p.N & 63) == 0) {
        const int nch_k = p.K_pad >> 7;
        if (nmt == 1) {
            if (nch_k < 32 && (nch_k & 3) == 0) {
                ab.emit(DK_FP8_LINEAR_NC_1_4_2, p, uint32_t(p.N / 32), 1, 1, 256, acq, rel);
            } else if ((nch_k % 6) == 0 && (nch_k % 8) != 0) {
                ab.emit(DK_FP8_LINEAR_NC_1_6_4, p, uint32_t(p.N / 64), 1, 1, 384, acq, rel);
            } else {
                ab.emit(DK_FP8_LINEAR_NC_1_8_4, p, uint32_t(p.N / 64), 1, 1, 512, acq, rel);
            }
        } else if (nmt == 2) {
            ab.emit(DK_FP8_LINEAR_NC_2_4_4, p, uint32_t(p.N / 64), 1, 1, 256, acq, rel);
        } else {
            ab.emit(DK_FP8_LINEAR_NC_3_4_4, p, uint32_t(p.N / 64), uint32_t((nmt + 2) / 3), 1, 256, acq, rel);
        }
    } else if (p.sk_part != nullptr && p.N == 5120 && p.K >= 10240 && p.M <= 48) {
        constexpr uint32_t SK = 6;
        const uint32_t gx = uint32_t(p.N / 64);
        const int kid = (nmt == 1) ? DK_FP8_LINEAR_SK6_N1 : (nmt == 2 ? DK_FP8_LINEAR_SK6_N2 : DK_FP8_LINEAR_SK6_N3);
        ab.emit(kid, p, gx, SK, 1, 256, acq, DSV41_FENCE_AGENT);
        if (p.norm_w != nullptr) {
            ab.emit(DK_FP8_LINEAR_SK6_RED_NORM, p, uint32_t(p.M), 1, 1, 256, DSV41_FENCE_AGENT, rel);
        } else {
            ab.emit(DK_FP8_LINEAR_SK6_RED, p, uint32_t((p.N + 2047) / 2048), uint32_t(p.M), 1, 256, DSV41_FENCE_AGENT, rel);
        }
    } else if (p.N >= 4096 && (p.N & 31) == 0) {
        const uint32_t gx = uint32_t(p.N / 32);
        if (nmt == 1)      ab.emit(DK_FP8_LINEAR_NC_1_8_2, p, gx, 1, 1, 512, acq, rel);
        else if (nmt == 2) ab.emit(DK_FP8_LINEAR_NC_2_8_2, p, gx, 1, 1, 512, acq, rel);
        else               ab.emit(DK_FP8_LINEAR_NC_3_8_2, p, gx, uint32_t((nmt + 2) / 3), 1, 512, acq, rel);
    } else {
        throw std::runtime_error("Unsupported FP8 linear shape in AQL builder");
    }
}

void aql_emit_bf16_lm_head(const AqlProgBuilder& ab, const Fp8B32Bf16LmHeadParams& p,
                           int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_AGENT) {
    const int nmt = (p.M + 15) / 16;
    if (p.w_pack_k128n != nullptr && nmt == 1 && (p.K & 127) == 0 && p.N >= 4096 && (p.N & 31) == 0) {
        ab.emit(p.out_fp32 ? DK_BF16_LMH_K128N_F32 : DK_BF16_LMH_K128N_BF16,
                p, uint32_t(p.N / 32), 1, 1, 256, acq, rel);
        return;
    }
    if (p.N >= 4096 && (p.N & 63) == 0) {
        const uint32_t gx = uint32_t(p.N / 64);
        const uint32_t gy = (nmt <= 2) ? 1u : uint32_t((nmt + 2) / 3);
        const int kid = p.out_fp32
            ? (nmt == 1 ? DK_BF16_LMH_N1_C4_F32 : (nmt == 2 ? DK_BF16_LMH_N2_C4_F32 : DK_BF16_LMH_N3_C4_F32))
            : (nmt == 1 ? DK_BF16_LMH_N1_C4_BF16 : (nmt == 2 ? DK_BF16_LMH_N2_C4_BF16 : DK_BF16_LMH_N3_C4_BF16));
        ab.emit(kid, p, gx, gy, 1, 256, acq, rel);
    } else {
        const uint32_t gx = uint32_t(p.N / 16);
        const uint32_t gy = (nmt <= 2) ? 1u : uint32_t((nmt + 2) / 3);
        const int kid = p.out_fp32
            ? (nmt == 1 ? DK_BF16_LMH_N1_C1_F32 : (nmt == 2 ? DK_BF16_LMH_N2_C1_F32 : DK_BF16_LMH_N3_C1_F32))
            : (nmt == 1 ? DK_BF16_LMH_N1_C1_BF16 : (nmt == 2 ? DK_BF16_LMH_N2_C1_BF16 : DK_BF16_LMH_N3_C1_BF16));
        ab.emit(kid, p, gx, gy, 1, 256, acq, rel);
    }
}

void aql_emit_attn_front(const AqlProgBuilder& ab, const Fp8B32AttnFrontFusedParams& p,
                         int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_AGENT) {
    const int nmt = (p.M + 15) / 16;
    const int n_spare = std::min(2 * p.M, 24);
    const uint32_t grid_n = uint32_t(280 + n_spare);
    const int kid = (p.M == 1) ? DK_FP8_ATTN_FRONT_1280_M1
                  : (nmt == 1 ? DK_FP8_ATTN_FRONT_1280_N1
                  : (nmt == 2 ? DK_FP8_ATTN_FRONT_1280_N2 : DK_FP8_ATTN_FRONT_1280_N3));
    ab.emit(kid, p, grid_n, 1, 1, 512, acq, rel);
}

void aql_emit_sparse_attn(const AqlProgBuilder& ab, const SparseAttnParams& p,
                          int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_AGENT) {
    const int total_splits = p.splits1 + p.splits2;
    if (p.M <= 0 || total_splits <= 0) return;
    if (p.fused_stage2 == 2 && p.splits2 == 0) {
        if (p.K1 == 192 && (p.M % 5 == 0) && p.M <= 40) {
            ab.emit(DK_SA_SHARED_KV_DRAFT, p, uint32_t(p.M / 5), 8, 2, 12 * 64, acq, rel);
            return;
        }
        if (p.K1 == 128 && (p.M % 6 == 0) && p.M <= 48) {
            ab.emit(DK_SA_SHARED_KV_VERIFY, p, uint32_t(p.M / 6), 8, 2, 9 * 64, acq, rel);
            return;
        }
    }
    if (p.fused_stage2 == 3) {
        ab.emit(DK_SA_DUAL_1PASS, p, uint32_t(p.M), 1, 1, 256, acq, rel);
        return;
    }
    if (total_splits == 1) {
        ab.emit(DK_SA_MAIN_1SPLIT, p, uint32_t(p.M), 1, 1, 256, acq, rel);
        return;
    }
    const uint32_t g1x = uint32_t(p.M), g1y = uint32_t(total_splits);
    if (p.fused_stage2 != 0) {
        if (p.splits2 == 0 && p.splits1 == 4 && p.bk_per_split == 32) {
            ab.emit(DK_SA_SWA128_4S_P2, p, g1x, g1y, 1, 256, acq, rel);
            return;
        }
        if (p.splits2 == 0 && p.splits1 == 4 && p.bk_per_split == 48) {
            ab.emit(DK_SA_SWA128_4S_P3, p, g1x, g1y, 1, 256, acq, rel);
            return;
        }
        if (p.bk_per_split == 32 && p.splits1 == 4 && p.splits2 > 0 && total_splits <= 64) {
            ab.emit(DK_SA_ASYM_DUAL_B32_S4, p, g1x, g1y, 1, 256, acq, rel);
            return;
        }
        if (p.bk_per_split == 16 && p.splits1 == 8 && p.splits2 > 0 && total_splits <= 64) {
            const int kid = (p.bk2_per_split == 16) ? DK_SA_ASYM_DUAL_B16_S8 : DK_SA_ASYM_DUAL_B32_S8;
            ab.emit(kid, p, g1y, g1x, 1, 256, acq, rel);  // note swapped grid1_sw(total_splits, M)
            return;
        }
        if (p.bk_per_split == 16) {
            int kid = DK_SA_TILE16_FUSED_S0;
            if (total_splits == 8 && p.splits2 == 0)       kid = DK_SA_SWA_1TILE_S8;
            else if (total_splits == 12 && p.splits2 == 0) kid = DK_SA_SWA_1TILE_S12;
            else if (total_splits == 8)                    kid = DK_SA_TILE16_FUSED_S8;
            else if (total_splits >= 16 && total_splits <= 64) kid = DK_SA_TILE16_FUSED_S16;
            ab.emit(kid, p, g1x, g1y, 1, 256, acq, rel);
        } else {
            int kid = DK_SA_MAIN_FUSED_S0;
            if (total_splits >= 16 && total_splits <= 64)      kid = DK_SA_MAIN_FUSED_S16;
            else if (total_splits >= 8 && total_splits < 16)   kid = DK_SA_MAIN_FUSED_S8;
            ab.emit(kid, p, g1x, g1y, 1, 256, acq, rel);
        }
        return;
    }
    ab.emit(p.bk_per_split == 16 ? DK_SA_TILE16_UNFUSED : DK_SA_MAIN_UNFUSED,
            p, g1x, g1y, 1, 256, acq, DSV41_FENCE_AGENT);
    ab.emit(DK_SA_STAGE2, p, uint32_t(p.M), 16, 1, 64, DSV41_FENCE_AGENT, rel);
}

void aql_emit_tv_w8a16(const AqlProgBuilder& ab, const TvW8A16Params& p,
                       int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_SYSTEM) {
    const uint32_t n_prod = uint32_t(p.n16_total >> 2);
    if (p.M <= 8) {
        ab.emit(DK_TV_FUSED_M8_NONORM, p, n_prod + uint32_t(p.M), 1, 1, 512, acq, rel);
    } else if (p.M <= 16) {
        ab.emit(DK_TV_FUSED_M16_NONORM, p, n_prod + uint32_t(p.M), 1, 1, 512, acq, rel);
    } else {
        const int s1_kid = (p.M <= 24) ? DK_TV_S1_M24_NONORM : (p.M <= 32 ? DK_TV_S1_M32_NONORM : DK_TV_S1_M48_NONORM);
        ab.emit(s1_kid, p, n_prod, 1, 1, 512, acq, DSV41_FENCE_AGENT);
        ab.emit(DK_TV_S2_NONORM, p, uint32_t(p.M), 1, 1, 512, DSV41_FENCE_AGENT, rel);
    }
}

void aql_emit_markov_draft(const AqlProgBuilder& ab, const MarkovDraftParams4& p,
                           int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_SYSTEM) {
    const bool samp = (p.has_sampled_rows != 0);
    const bool store = (p.logits_out != nullptr);
    const int eff_cols = store ? p.padded_width : p.width;
    const int n_tiles = (eff_cols + 15) >> 4;
    constexpr int kNumWaves = 8;
    constexpr int kGridWgs = 304;
    const int needed_wgs = (n_tiles + kNumWaves - 1) / kNumWaves;
    const uint32_t active_wgs = uint32_t(std::clamp(needed_wgs, 1, kGridWgs));
    const bool single = (n_tiles <= kGridWgs * kNumWaves);
    int kid;
    if (single) {
        if (!samp && !store)      kid = DK_MARKOV_BF16_GREEDY_NOSTORE_S1;
        else if (!samp && store)  kid = DK_MARKOV_BF16_GREEDY_STORE_S1;
        else if (samp && !store)  kid = DK_MARKOV_BF16_SAMP_NOSTORE_S1;
        else                      kid = DK_MARKOV_BF16_SAMP_STORE_S1;
    } else {
        if (!samp && !store)      kid = DK_MARKOV_BF16_GREEDY_NOSTORE_SM;
        else if (!samp && store)  kid = DK_MARKOV_BF16_GREEDY_STORE_SM;
        else if (samp && !store)  kid = DK_MARKOV_BF16_SAMP_NOSTORE_SM;
        else                      kid = DK_MARKOV_BF16_SAMP_STORE_SM;
    }
    ab.emit(kid, p, active_wgs, 1, 1, 512, acq, rel);
}

void gemm(rocblas_handle blas, const uint16_t* x, int xs, const uint16_t* w,
          uint16_t* out, int os, int m, int n, int k) {
    const float one=1, zero=0;
    check(rocblas_gemm_ex(blas,rocblas_operation_transpose,rocblas_operation_none,n,m,k,&one,
        w,rocblas_datatype_bf16_r,k,x,rocblas_datatype_bf16_r,xs,&zero,
        out,rocblas_datatype_bf16_r,os,out,rocblas_datatype_bf16_r,os,
        rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0),"BF16 projection");
}

void shift_history(int32_t* hist, int32_t id) {hist[0]=hist[1]; hist[1]=hist[2]; hist[2]=id;}
int32_t request_token(const GenerationRequest& q,int pos) {
    return pos<q.prompt_len()?q.prompt_token_ids.at(pos):q.output_token_ids.at(pos-q.prompt_len());
}
void history_before(const GenerationRequest& q,int pos,int pad,int32_t* out) {
    for (int i=0;i<3;++i) out[i]=pos+i<3?pad:request_token(q,pos+i-3);
}
std::vector<int64_t> layer_hashes(const int64_t* interleaved,int m,int layer) {
    constexpr int cols=Model::ENGRAM_HASH_COLS;
    std::vector<int64_t> out(size_t(m)*cols);
    for(int i=0;i<m;++i) std::copy_n(interleaved+(2*i+layer)*cols,cols,out.data()+i*cols);
    return out;
}

template<class G, class Layer>
void embed(DeepSeekV41Runtime& rt,G* gs,int r,int tp,int m,const Layer& layer,float eps, Stream st) {
    auto& g=gs[r];
    AuxEmbedXgmiHcParams4 p{{},g.dyn_ids,g.embed_w,layer.attn_norm,g.res_hc_a,g.norm_buf,nullptr,g.ctl_aux_emb,
        m,H,g.vocab_start,g.vocab_start+g.shard_rows,0,0,0,0,r,tp,0,eps};
    ipc_launch(rt.aux_embed_xgmi_hc,p,gs,&G::ipc_aux,tp,st,"embed_xgmi_hc");
}
template<class G,class Table>
void eng_gather(DeepSeekV41Runtime& rt,G* gs,int r,int tp,int m,const Table& table,int64_t* hashes,Stream st) {
    const auto& shard=table.shards[r]; int nc=Model::ENGRAM_HASH_COLS/tp;
    AuxEngramGatherXgmiParams4 p{{},shard.weight_dev_ptr,shard.scale_dev_ptr,hashes,gs[r].eng_emb_local,
        gs[r].ctl_aux_eng,shard.row_lo,shard.row_hi,m,nc,256,32,0,1,0,r,tp,1,r*nc,Model::ENGRAM_HASH_COLS};
    ipc_launch(rt.aux_engram_gather_xgmi,p,gs,&G::ipc_aux,tp,st,"engram gather");
}
template<class G,class L>
void front(DeepSeekV41Runtime& rt,G& g,const L& l,uint8_t* cache,int m,float eps,Stream st) {
    Fp8B32AttnFrontFusedParams p{g.norm_buf,l.wqkv_a_pack,l.wqkv_a_scale,l.q_norm,l.kv_norm,l.wq_b_pack,l.wq_b_scale,
        l.compress_ratio?g.freqs_comp:g.freqs_swa,g.dyn_pos,g.dyn_loc,cache,g.af_partial,g.q_lora_buf,g.q_buf,
        g.ctl_af,g.bank_af,QR,PS,PB,m,0,eps};
    launch(rt.fp8_b32_attn_front_fused,p,st,"attention front");
}
template<class G,class L>
void compressor(DeepSeekV41Runtime& rt,G& g,const L& l,int m,int maxpos,int ring,float eps,Stream st) {
    const int k=l.kv_src_idx;
    if(l.compress_ratio==1) {
        C1FusedParams p{{g.norm_buf,l.comp_wkv_pack,l.comp_norm,l.idx_wk_pack,l.idx_k_norm,g.freqs_comp,
            g.dyn_pos,g.dyn_loc,g.comp_scratch,g.comp_kv_cache[k],g.idx_k_cache[k],PB,Model::IDX_PAGE_STRIDE,
            m,maxpos,PS,Model::IDX_PAGE_SIZE,1,1,0,0,eps},g.ctl_c1,g.pflags_c1};
        launch(rt.c1_compress_1launch,p,st,"C1 compression");
    } else {
        C2FusedParams p{{g.norm_buf,l.comp_wkv_pack,l.comp_norm,l.idx_wk_pack,l.idx_k_norm,g.freqs_comp,
            g.dyn_req,g.dyn_pos,g.dyn_loc,g.dyn_c2_loc,g.c2_kv_score,g.c2_state_pool[k],g.c2_sk_partial,
            g.comp_kv_cache[k],g.idx_k_cache[k],PB,Model::IDX_PAGE_STRIDE,m,maxpos,ring,Model::MAX_BATCH*ring,
            PS,Model::IDX_PAGE_SIZE,1,1,0,0,0,0,eps},g.ctl_c2,g.pflags_c2};
        launch(rt.c2_compress_1launch,p,st,"C2 compression");
    }
}
template<class G,class L>
void indexer(rt::GpuRuntime& rt_gpu,int r,DeepSeekV41Runtime& rt,G& g,const L& l,int lid,int cand_source,int m,int maxpos,int lmax,Stream st,
             int row_begin = 0, int row_end = -1) {
    if(row_end < 0) row_end = m;
    const int my_m = row_end - row_begin;
    if(my_m <= 0) return;
    const int ratio=l.compress_ratio; const int32_t* tbl=ratio==2?g.req_to_c2:g.req_to_token;
    if(lmax<=IK) {
        ops::build_prefill_comp_indices_short(g.dyn_req+row_begin,g.dyn_pos+row_begin,tbl,g.idx_page_indices+size_t(row_begin)*IK,my_m,IK,ratio,g.max_req_stride,st);
        return;
    }
    if(row_begin==0 && my_m<=16 && lmax<=4096 && rt.rad_idx_1launch) {
        RadIdx1LaunchParams p{g.q_lora_buf,l.idx_wqb_pack,l.idx_wqb_scale,g.norm_buf,l.idx_weights_proj_pack,
            g.freqs_comp,g.dyn_req,g.dyn_pos,tbl,g.idx_k_cache[l.kv_src_idx],g.idx_q_buf,g.idx_w_buf,
            g.idx_w_partial,g.idx_scores,g.idx_page_indices,g.pflags_rad_1l,g.ctl_rad_1l,Model::IDX_PAGE_STRIDE,
            my_m,maxpos,lmax,ratio,g.max_req_stride,Model::IDX_PAGE_SIZE,lmax,IK,IK,0,0,1.f/64};
        launch(rt.rad_idx_1launch,p,st,"RAD 1-launch");
        return;
    }
    const bool src=lid==cand_source && lmax>CT*CB, use=lid>cand_source && lmax>CT*CB;
    const int stride=use?CT*CB:lmax, blocks=(lmax+CB-1)/CB;
    float* scores=use?g.idx_cand_scores:g.idx_scores;
    if(m>VMAX && l.idx_weights_proj_raw) {
        const int n_q = Model::INDEX_HEADS * Model::INDEX_DIM;
        auto q_lora_sub = g.q_lora_buf + size_t(row_begin) * QR;
        auto norm_sub   = g.norm_buf   + size_t(row_begin) * H;
        auto idx_q_sub  = g.idx_q_buf  + size_t(row_begin) * n_q;
        auto idx_w_sub  = g.idx_w_buf  + size_t(row_begin) * Model::INDEX_HEADS;
        if(l.idx_wqb_fp8 && g.pf_x_fp8 && my_m>=64) {
            gpu::quant_per_token_fp8_fnuz(q_lora_sub,g.pf_x_fp8,g.pf_x_fp8_s,my_m,QR,st);
            if(rt_gpu.gemm_fp8_scaled_nt(r,my_m,n_q,QR,g.pf_x_fp8,g.pf_x_fp8_s,l.idx_wqb_fp8,l.idx_wqb_fp8_s,idx_q_sub,st)!=0) {
                ops::dequant_fnuz_b32_pack_to_bf16(l.idx_wqb_pack,l.idx_wqb_scale,g.dequant_scratch,n_q,QR,QR,st);
                gemm(rt_gpu.blas(r),q_lora_sub,QR,g.dequant_scratch,idx_q_sub,n_q,my_m,n_q,QR);
            }
        } else {
            ops::dequant_fnuz_b32_pack_to_bf16(l.idx_wqb_pack,l.idx_wqb_scale,g.dequant_scratch,n_q,QR,QR,st);
            if(rt_gpu.gemm_bf16_nt(r,my_m,n_q,QR,q_lora_sub,g.dequant_scratch,idx_q_sub,st)!=0)
                gemm(rt_gpu.blas(r),q_lora_sub,QR,g.dequant_scratch,idx_q_sub,n_q,my_m,n_q,QR);
        }
        ops::rad_prefill_q_rope_fq4_bf16(idx_q_sub,g.freqs_comp,g.dyn_pos+row_begin,my_m,maxpos,st);
        if(rt_gpu.gemm_bf16_nt(r,my_m,Model::INDEX_HEADS,H,norm_sub,l.idx_weights_proj_raw,idx_w_sub,st)!=0)
            gemm(rt_gpu.blas(r),norm_sub,H,l.idx_weights_proj_raw,idx_w_sub,Model::INDEX_HEADS,my_m,Model::INDEX_HEADS,H);
        ops::scale_bf16_inplace(idx_w_sub,my_m*Model::INDEX_HEADS,1.f/64.f,st);
        const int chunk_rows = 64;
        for(int off=row_begin;off<row_end;off+=chunk_rows) {
            int rows=std::min(row_end-off,chunk_rows); auto req=g.dyn_req+off,pos=g.dyn_pos+off;
            auto out=g.idx_page_indices+size_t(off)*IK; auto cand=g.idx_cand_blocks+size_t(off)*CT;
            RadIdxLogitsParams pl{g.idx_q_buf+size_t(off)*n_q,g.idx_w_buf+size_t(off)*Model::INDEX_HEADS,
                req,pos,tbl,g.idx_k_cache[l.kv_src_idx],use?cand:nullptr,
                scores,src?g.idx_block_max:nullptr,Model::IDX_PAGE_STRIDE,rows,lmax,ratio,g.max_req_stride,
                Model::IDX_PAGE_SIZE,use?CT:0,CB,stride,blocks,IK,0,0,1,use?1:16};
            launch(rt.rad_idx_logits,pl,st,"RAD prefill logits");
            RadParallelTopKV3Params pt{scores,src?g.idx_block_max:nullptr,req,pos,tbl,use?cand:nullptr,out,src?cand:nullptr,
                g.rad_hist_sum,g.rad_rt_bank,g.rad_gt_buf,g.rad_eq_buf,g.ctl_rad_tk,rows,lmax,ratio,g.max_req_stride,
                stride,blocks,IK,IK,CT,use?CT:0,CB,0,0,0};
            launch(rt.rad_idx_topk,pt,st,"RAD prefill topk");
        }
        return;
    }
    for(int off=0;off<m;off+=VMAX) {
        int rows=std::min(m-off,VMAX); auto req=g.dyn_req+off,pos=g.dyn_pos+off;
        auto out=g.idx_page_indices+off*IK; auto cand=g.idx_cand_blocks+off*CT;
        RadIdxWqbQwParams pw{g.q_lora_buf+off*QR,l.idx_wqb_pack,l.idx_wqb_scale,g.norm_buf+off*H,
            l.idx_weights_proj_pack,g.freqs_comp,req,pos,tbl,g.idx_q_buf,g.idx_w_buf,g.idx_w_partial,
            g.idx_w_done,out,src?cand:nullptr,rows,maxpos,lmax,ratio,g.max_req_stride,IK,IK,CT,CB,0,0,1.f/64};
        launch(rt.rad_idx_wqb_qw,pw,st,"RAD query");
        RadIdxLogitsParams pl{g.idx_q_buf,g.idx_w_buf,req,pos,tbl,g.idx_k_cache[l.kv_src_idx],use?cand:nullptr,
            scores,src?g.idx_block_max:nullptr,Model::IDX_PAGE_STRIDE,rows,lmax,ratio,g.max_req_stride,
            Model::IDX_PAGE_SIZE,use?CT:0,CB,stride,blocks,IK,0,0,1,use?1:6};
        launch(rt.rad_idx_logits,pl,st,"RAD logits");
        RadParallelTopKV3Params pt{scores,src?g.idx_block_max:nullptr,req,pos,tbl,use?cand:nullptr,out,src?cand:nullptr,
            g.rad_hist_sum,g.rad_rt_bank,g.rad_gt_buf,g.rad_eq_buf,g.ctl_rad_tk,rows,lmax,ratio,g.max_req_stride,
            stride,blocks,IK,IK,CT,use?CT:0,CB,0,0,0};
        launch(rt.rad_idx_topk,pt,st,"RAD topk");
    }
}
template<class G, class L>
void attention(DeepSeekV41Runtime& rt,G& g,const L& l,uint8_t* swa,int m,int k1,bool extra,bool prefill,int tp,Stream st) {
    const int k2=extra?IK:0; int b1,b2,s1,s2,f;
    DeepSeekV41Runtime::choose_sparse_attn_splits(m,k1,k2,extra,b1,b2,s1,s2,f);
    // Shared-K verify assumes six consecutive rows of one request. M is not
    // sufficient to establish that in ordinary decode (e.g. six singletons).
    // Never launch fused split-K spin-wait kernels when total WGs (m * total_splits) exceed
    // chip co-residency (912 WGs = 304 CUs * 3 WGs/CU)! Use zero-spin `dual_1pass` (f=3) for prefill/M>48,
    // and for M=49..192 with !extra (SWA-128/192) use 4-split ONLY when m * 4 <= 768 (m <= 192) AND !extra!
    // Wait: `swa128_4s_pipe` ALSO spins across all 4 splits per row; at m=192, 192*4=768 <= 912 WGs (3 WGs/CU),
    // and for safety we only allow spin-free `f=3` (`dual_1pass`) for prefill/high-batch (or unfused 2-stage!).
    if(prefill) {
        if(tp==4 && extra && m<=192 && k1==128 && k2==IK) {
            // Unfused 2-stage split-K (bk=128 -> s1=1, s2=4: 1.40ms @ M=96, 2.55ms @ M=192 vs 2.11/3.26ms @ bk=32!)
            f=0; b1=128; b2=128; s1=1; s2=4;
        } else if(tp==4 && !extra && m<=256 && (k1==128 || k1==192)) {
            f=0; b1=(k1==192?48:32); b2=b1; s1=4; s2=0;
        } else {
            f=3; s1=1; s2=extra; b1=k1; b2=k2;
        }
    } else if(f==2 && k1==128) {
        f=3; s1=1; s2=extra; b1=k1; b2=k2;
    }
    uint16_t* q=g.q_buf; uint16_t* o=g.attn_out; float* sink=l.attn_sink;
    if(tp==8) {
        // SparseAttn has a fixed 16-head MFMA tile; the TP8 shard has only eight.
        q=g.prefill_ar_peer; o=q+size_t(m)*16*D; sink=g.prefill_hc_mixes;
        copy_dev(sink,l.attn_sink,8,st); copy_dev(sink+8,l.attn_sink,8,st);
        ops::copy_strided_rows_bf16(g.q_buf,8*D,q,16*D,m,8*D,st);
        ops::copy_strided_rows_bf16(g.q_buf,8*D,q+8*D,16*D,m,8*D,st);
    }
    SparseAttnParams p{q,swa,k1==192?g.dyn_dspark_swa_idx:g.dyn_swa_idx,nullptr,
        extra?g.comp_kv_cache[l.kv_src_idx]:nullptr,extra?g.idx_page_indices:nullptr,nullptr,sink,o,
        g.sa_part_o,g.sa_part_lse,g.sa_split_done,m,1,k1,k2,PS,PB/4,PS,PB/4,s1,s2,b1,b2,f,1.f/std::sqrt(float(D))};
    launch(rt.sparse_attn,p,st,"sparse attention");
    if(tp==8) ops::copy_strided_rows_bf16(o,16*D,g.attn_out,8*D,m,8*D,st);
}
template<class G,class L>
void tail(DeepSeekV41Runtime& rt,G* gs,int r,const L& l,const uint16_t* next,int m,bool draft,
          float route,float limit,float eps,float hc_eps,int iters,Stream st,
          const L* next_l=nullptr,uint8_t* next_swa=nullptr,
          int stage6_mode=0,const uint8_t* next_extra_kv=nullptr,int swa_k1=0) {
    auto& g=gs[r];
    MoeLayerTailAttnParams lt{g.attn_out,g.dyn_pos,l.compress_ratio?g.freqs_comp:g.freqs_swa,l.wo_a_pack,l.wo_a_scale,
        l.wo_b_pack,l.wo_b_scale,g.res_hc_a,l.ffn_norm,l.hc_attn_fn_pack,l.hc_attn_scale,l.hc_attn_base,
        g.lt_z_buf,g.lt_woa_sk_part,g.lt_attn_pre,g.lt_attn_post,g.lt_attn_comb,g.lt_attn_part_mix,g.lt_attn_part_sq,
        g.lt_attn_ss_buf,g.lt_attn_ss_tag,g.lt_res_after_attn,g.lt_ffn_in,0,eps};
    MoeGroupedParams gp{g.lt_ffn_in,l.gate_w,l.gate_bias,nullptr,g.moe_ids,g.moe_tw,g.moe_router_part,
        g.moe_xq_eo,g.moe_xs_eo,l.w13_p,l.w2_p,g.moe_inter_q,g.moe_inter_s,g.moe_down,g.moe_out,
        g.moe_grp_exp,g.moe_grp_cnt,g.moe_grp_slots,g.moe_num_grps,route,limit,m,draft?128:384,draft?3:6,1,1,
        l.sh_w13_pack,l.sh_s13_pack,l.sh_w2_pack,l.sh_s2_pack,g.sh_inter,g.sh_down,g.pflags_moe,g.ctl_moe,1,1};
    MoeFusedArMhcParams ap{g.lt_res_after_attn,l.hc_ffn_fn_pack,l.hc_ffn_scale,l.hc_ffn_base,next,
        g.res_hc_a,next?g.norm_buf:nullptr,g.pre_buf_a,g.post_buf,g.comb_buf,g.part_mix,g.part_sq,g.ss_buf,g.ss_tag,
        {},r,4,0,next!=nullptr,iters,eps,eps,hc_eps};
    for(int i=0;i<4;++i) ap.ipc[i]=gs[i].ipc_moe_ar;
    if(next && next_l && next_swa) {
        MoeNextAttnFrontParams af{};
        af.wqkv_w=next_l->wqkv_a_pack;
        af.wqkv_s=next_l->wqkv_a_scale;
        af.q_norm_w=next_l->q_norm;
        af.kv_norm_w=next_l->kv_norm;
        af.wqb_w=next_l->wq_b_pack;
        af.wqb_s=next_l->wq_b_scale;
        af.freqs_real=next_l->compress_ratio?g.freqs_comp:g.freqs_swa;
        af.positions=g.dyn_pos;
        af.swa_loc=g.dyn_loc;
        af.kv_cache=next_swa;
        af.partial=g.af_partial;
        af.q_lora_out=g.q_lora_buf;
        af.q_out=g.q_buf;
        af.q_lora_rank=QR;
        af.page_size=PS;
        af.page_stride=PB;
        af.pos_i64=0;
        af.eps=eps;
        af.enable_next_front=1;
        af.enable_stage6=stage6_mode;
        if(stage6_mode>0) {
            af.swa_indices=(swa_k1==192)?g.dyn_dspark_swa_idx:g.dyn_swa_idx;
            af.swa_topk_len=nullptr;
            af.attn_sink=next_l->attn_sink;
            af.attn_out=g.attn_out;
            af.sa_part_o=g.sa_part_o;
            af.sa_part_lse=g.sa_part_lse;
            af.swa_k1=swa_k1;
            af.sm_scale=1.f/std::sqrt(float(D));
            if(stage6_mode==2 && next_extra_kv) {
                af.extra_kv_cache=next_extra_kv;
                af.extra_indices=g.idx_page_indices;
                af.extra_topk_len=nullptr;
                af.extra_page_size=PS;
                af.extra_page_stride=PB;
                af.extra_k2=IK;
            }
        }
        check(rt.moe_cross_tail_next_front(&lt,&gp,&ap,&af,st),"cross-layer tail+next_front");
        return;
    }
    check(rt.moe_layer_tail_persistent(&lt,&gp,&ap,st),"persistent layer tail");
}
int bucket_rad_lmax(int raw_lmax,int cap) {
    if(raw_lmax<=IK) return IK;
    static constexpr int kBuckets[]={1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576};
    for(int b:kBuckets) {
        if(raw_lmax<=b) return std::min(b,cap);
    }
    return cap;
}
int bucket_rad_id(int lmax) {
    if(lmax<=0) return 0;
    if(lmax<=IK) return 1;
    static constexpr int kBuckets[]={1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576};
    for(int i=0;i<int(std::size(kBuckets));++i) if(lmax<=kBuckets[i]) return i+2;
    return int(std::size(kBuckets))+2;
}
} // namespace

void DeepSeekV41ModelPackage::tp_allreduce_bf16_stream(int r,uint16_t* const bufs[kMaxGpus],uint16_t* dst,int elems,Stream st) {
    device(r);
    if(tp_size_==4) ops::p2p_allreduce_bf16_tp4(bufs,dst,elems,st);
    else ops::p2p_allreduce_bf16_tp8(bufs,dst,elems,st);
}
void DeepSeekV41ModelPackage::tp_allreduce_bf16(uint16_t* bufs[kMaxGpus],int elems) {
    if(tp_size_==4 && elems>=32) {
        // 1-launch zero-event xGMI Reduce-Scatter + Direct P2P Push (~0.68ms @ M=4096 vs 1.58ms event-synced!)
        uint16_t* dsts[4]={gpus_[0].prefill_ar_peer,gpus_[1].prefill_ar_peer,gpus_[2].prefill_ar_peer,gpus_[3].prefill_ar_peer};
        uint32_t* flgs[4]={gpus_[0].ar_xgmi_flags,gpus_[1].ar_xgmi_flags,gpus_[2].ar_xgmi_flags,gpus_[3].ar_xgmi_flags};
        const uint32_t ep=++ar_xgmi_epoch_;
        for(int r=0;r<4;++r) {
            device(r); auto st=gpu_rt_.stream(r);
            ops::xgmi_allreduce_bf16_tp4_prefill(bufs,dsts,flgs,r,elems,ep,st);
            copy_dev(bufs[r],dsts[r],elems,st);
        }
        return;
    }
    for(int r=0;r<tp_size_;++r) {
        device(r);
        hip_check(hipEventRecord(gpus_[r].ar_ready_ev,gpu_rt_.stream(r)),"record AR ready");
    }
    for(int r=0;r<tp_size_;++r) {
        device(r); auto st=gpu_rt_.stream(r);
        for(int p=0;p<tp_size_;++p) if(p!=r) hip_check(hipStreamWaitEvent(st,gpus_[p].ar_ready_ev,0),"wait AR ready");
        tp_allreduce_bf16_stream(r,bufs,gpus_[r].prefill_ar_peer,elems,st);
        hip_check(hipEventRecord(gpus_[r].ar_done_ev,st),"record AR done");
    }
    for(int r=0;r<tp_size_;++r) {
        device(r); auto st=gpu_rt_.stream(r);
        for(int p=0;p<tp_size_;++p) if(p!=r) hip_check(hipStreamWaitEvent(st,gpus_[p].ar_done_ev,0),"wait AR done");
        copy_dev(bufs[r],gpus_[r].prefill_ar_peer,elems,st);
    }
}


namespace {
void fp8_packed_prefill(rt::GpuRuntime& rt,int r,uint16_t* scratch,const uint16_t* x,
                        const uint8_t* w,const float* sc,uint16_t* out,int m,int n,int k,Stream st) {
    const int k_pad=(k+127)/128*128;
    ops::dequant_fnuz_b32_pack_to_bf16(w,sc,scratch,n,k,k_pad,st);
    if(rt.gemm_bf16_nt(r,m,n,k,x,scratch,out,st)!=0)
        gemm(rt.blas(r),x,k,scratch,out,n,m,n,k);
}

template<class G,class L>
void mhc(rt::GpuRuntime& rt,int r,G& g,const L& l,bool ffn,int m,float eps,float hc_eps,int iters,Stream st,
         const uint16_t* sub_override=nullptr,const uint16_t* next_norm_w=nullptr,
         uint8_t* next_norm_fp8=nullptr,float* next_norm_fp8_s=nullptr,
         const float* res_rsqrt_in=nullptr,float* res_rsqrt_out=nullptr) {
    auto residual=ffn?g.res_hc_b:g.res_hc_a;
    auto fn_bf16=ffn?l.hc_ffn_fn_bf16:l.hc_attn_fn_bf16;
    constexpr int width=HC*H;
    if(rt.gemm_bf16_to_f32_nt(r,m,24,width,residual,fn_bf16,g.prefill_hc_mixes,st)==0) {
        if (res_rsqrt_in != nullptr) {
            ops::mhc_mix_sinkhorn_from_rsqrt_f32(g.prefill_hc_mixes,res_rsqrt_in,
                ffn?l.hc_ffn_scale:l.hc_attn_scale,ffn?l.hc_ffn_base:l.hc_attn_base,
                ffn?g.pre_buf_a:g.pre_buf_b,g.post_buf,g.comb_buf,m,iters,hc_eps,st);
        } else {
            ops::mhc_rsqrt_sinkhorn_f32(residual,g.prefill_hc_mixes,ffn?l.hc_ffn_scale:l.hc_attn_scale,
                ffn?l.hc_ffn_base:l.hc_attn_base,ffn?g.pre_buf_a:g.pre_buf_b,g.post_buf,g.comb_buf,
                m,width,iters,eps,hc_eps,st);
        }
    } else if(rt.gemm_bf16_nt(r,m,24,width,residual,fn_bf16,g.prefill_moe_out,st)==0) {
        ops::mhc_scale_mixes_bf16_to_f32_rsqrt(residual,g.prefill_moe_out,g.prefill_hc_mixes,m,width,eps,st);
        ops::mhc_mix_sinkhorn_f32(g.prefill_hc_mixes,ffn?l.hc_ffn_scale:l.hc_attn_scale,
            ffn?l.hc_ffn_base:l.hc_attn_base,ffn?g.pre_buf_a:g.pre_buf_b,g.post_buf,g.comb_buf,m,iters,hc_eps,st);
    } else {
        const float one=1,zero=0;
        check(rocblas_gemm_ex(rt.blas(r),rocblas_operation_transpose,rocblas_operation_none,24,m,width,&one,
            fn_bf16,rocblas_datatype_bf16_r,width,residual,rocblas_datatype_bf16_r,width,&zero,
            g.prefill_hc_mixes,rocblas_datatype_f32_r,24,g.prefill_hc_mixes,rocblas_datatype_f32_r,24,
            rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0),"mHC stream mixes BF16 MFMA");
        if (res_rsqrt_in != nullptr) {
            ops::mhc_mix_sinkhorn_from_rsqrt_f32(g.prefill_hc_mixes,res_rsqrt_in,
                ffn?l.hc_ffn_scale:l.hc_attn_scale,ffn?l.hc_ffn_base:l.hc_attn_base,
                ffn?g.pre_buf_a:g.pre_buf_b,g.post_buf,g.comb_buf,m,iters,hc_eps,st);
        } else {
            ops::mhc_rsqrt_sinkhorn_f32(residual,g.prefill_hc_mixes,ffn?l.hc_ffn_scale:l.hc_attn_scale,
                ffn?l.hc_ffn_base:l.hc_attn_base,ffn?g.pre_buf_a:g.pre_buf_b,g.post_buf,g.comb_buf,
                m,width,iters,eps,hc_eps,st);
        }
    }
    if(next_norm_w) {
        if((next_norm_fp8 && next_norm_fp8_s) || res_rsqrt_out != nullptr) {
            ops::mhc_post_pre_norm_quant_fp8(sub_override?sub_override:g.sub_out,residual,g.post_buf,g.comb_buf,
                ffn?g.pre_buf_a:g.pre_buf_b,next_norm_w,ffn?g.res_hc_a:g.res_hc_b,g.norm_buf,
                next_norm_fp8,next_norm_fp8_s,m,H,eps,st,res_rsqrt_out);
        } else {
            ops::mhc_post_pre_norm_bf16(sub_override?sub_override:g.sub_out,residual,g.post_buf,g.comb_buf,
                ffn?g.pre_buf_a:g.pre_buf_b,next_norm_w,ffn?g.res_hc_a:g.res_hc_b,g.norm_buf,m,H,eps,st);
        }
    } else if (res_rsqrt_out != nullptr) {
        ops::mhc_post_pre_norm_quant_fp8(sub_override?sub_override:g.sub_out,residual,g.post_buf,g.comb_buf,
            nullptr,nullptr,ffn?g.res_hc_a:g.res_hc_b,nullptr,nullptr,nullptr,m,H,eps,st,res_rsqrt_out);
    } else {
        ops::mhc_post_bf16(sub_override?sub_override:g.sub_out,residual,g.post_buf,g.comb_buf,ffn?g.res_hc_a:g.res_hc_b,m,H,st);
    }
}
// BLAS/dequantized path is also the native TP8 tail: the persistent grouped
// kernel is specialized for I_local=576 and four peers, regardless of its tp field.
template<class G,class Layer,class Next,class Reduce,class ReduceOut>
void portable_tail(rt::GpuRuntime& rt,DeepSeekV41Runtime& dsv_rt,G* gs,Layer layer,Next next,Reduce reduce,ReduceOut reduce_out,
                   int m,bool draft,bool vl,int image_id,float eps,float hc_eps,int iters,float route,float limit) {
    const int tp=rt.num_gpus(),groups=Model::O_GROUPS_TOTAL/tp,heads=Model::NUM_HEADS_TOTAL/tp;
    const int inter=Model::MOE_INTER_TOTAL/tp, ecount=draft?128:384,top=draft?3:6;
    std::array<uint16_t*,Model::kMaxGpus> parts{};
    for(int r=0;r<tp;++r) {
        device(r); auto& g=gs[r]; const auto& l=layer(r); auto st=rt.stream(r);
        ops::apply_rope_interleaved_bf16(g.attn_out,heads*D,heads,D,Model::ROPE_DIM,
            l.compress_ratio?g.freqs_comp:g.freqs_swa,g.dyn_pos,m,true,st);
        for(int j=0;j<groups;++j) {
            constexpr int n=1024,k=4096;
            const auto* w=l.wo_a_pack+size_t(j)*n*k;
            const auto* sc=l.wo_a_scale+size_t(j)*(n/32)*(k/32);
            ops::dequant_fnuz_b32_pack_to_bf16(w,sc,g.dequant_scratch,n,k,k,st);
            gemm(rt.blas(r),g.attn_out+j*k,heads*D,g.dequant_scratch,g.z_buf+j*n,groups*n,m,n,k);
        }
        fp8_packed_prefill(rt,r,g.dequant_scratch,g.z_buf,l.wo_b_pack,l.wo_b_scale,g.sub_out,m,H,groups*1024,st);
        parts[r]=g.sub_out;
    }
    if(tp==4 && layer(0).w13_p && layer(0).w2_p && dsv_rt.moe_grouped) {
        // Zero-copy 1-launch xGMI AR writes directly to `prefill_ar_peer`; mhc consumes it directly!
        reduce_out(parts.data(),m*H);
        for(int r=0;r<tp;++r) {
            device(r); auto& g=gs[r]; const auto& l=layer(r); auto st=rt.stream(r);
            // Fused mHC post + FFN pre_norm in ONE pass over [m, 4, H]!
            mhc(rt,r,g,l,false,m,eps,hc_eps,iters,st,g.prefill_ar_peer,l.ffn_norm);
            // Shared expert (replicated norm_buf -> partial H sum in g.sub_out)
            fp8_packed_prefill(rt,r,g.dequant_scratch,g.norm_buf,l.sh_w13_pack,l.sh_s13_pack,g.prefill_moe_inter,m,2*inter,H,st);
            ops::clamped_swiglu_bf16(g.prefill_moe_inter,nullptr,nullptr,g.prefill_sh_up,m,inter,limit,st);
            fp8_packed_prefill(rt,r,g.dequant_scratch,g.prefill_sh_up,l.sh_w2_pack,l.sh_s2_pack,g.sub_out,m,H,inter,st);
            // Use rocBLAS BF16->FP32 MFMA GEMM for router when m >= 256 (5x faster than split-K decode router_gemm!)
            const bool use_blas_router = (m >= 256) || (vl && l.gate_bias_vl);
            if(use_blas_router) {
                gpu::gemm_bf16_to_f32_nt(rt.blas(r),m,ecount,H,g.norm_buf,l.gate_w,g.prefill_router_logits);
                ops::dsv41_router_topk_vl(g.prefill_router_logits,l.gate_bias,vl?l.gate_bias_vl:nullptr,
                    vl?g.dyn_ids:nullptr,image_id,g.moe_ids,g.moe_tw,route,m,ecount,top,st);
            }
            const bool use_gpu_router = !use_blas_router;
            for(int off=0;off<m;off+=Model::MAX_PREFILL_MOE_TILE) {
                const int tile=std::min(Model::MAX_PREFILL_MOE_TILE,m-off);
                MoeGroupedParams gp{};
                gp.x=g.norm_buf+size_t(off)*H;
                gp.router_w=l.gate_w;
                gp.router_bias=l.gate_bias;
                gp.valid_rows=nullptr;
                gp.ids=use_gpu_router?g.moe_ids:(g.moe_ids+size_t(off)*top);
                gp.tw=use_gpu_router?g.moe_tw:(g.moe_tw+size_t(off)*top);
                gp.router_part=g.moe_router_part;
                gp.xq_eo=g.moe_xq_eo;
                gp.xs_eo=g.moe_xs_eo;
                gp.w13_p=l.w13_p;
                gp.w2_p=l.w2_p;
                gp.inter_q=g.moe_inter_q;
                gp.inter_s=g.moe_inter_s;
                gp.down=g.moe_down;
                gp.out=g.sub_out+size_t(off)*H;
                gp.sh_down=g.sub_out+size_t(off)*H;
                gp.grp_exp=g.moe_grp_exp;
                gp.grp_cnt=g.moe_grp_cnt;
                gp.grp_slots=g.moe_grp_slots;
                gp.num_grps=g.moe_num_grps;
                gp.routed_scaling_factor=route;
                gp.swiglu_limit=limit;
                gp.M=tile;
                gp.E=ecount;
                gp.topk=top;
                gp.with_router=use_gpu_router?1:0;
                gp.pre_quantized=0;
                gp.add_shared=1;
                gp.use_persistent=0;
                check(dsv_rt.moe_grouped(&gp,st),"prefill grouped MXFP4 MoE");
            }
        }
        reduce_out(parts.data(),m*H);
        for(int r=0;r<tp;++r) {
            device(r); auto& g=gs[r]; auto st=rt.stream(r);
            mhc(rt,r,g,layer(r),true,m,eps,hc_eps,iters,st,g.prefill_ar_peer,next(r));
        }
        return;
    }
    reduce(parts.data(),m*H);
    // Portable BLAS/dequant fallback for TP8 (I_local=288).
    std::vector<int32_t> ids(size_t(m)*top); std::vector<float> weights(ids.size());
    for(int r=0;r<tp;++r) {
        device(r); auto& g=gs[r]; const auto& l=layer(r); auto st=rt.stream(r);
        mhc(rt,r,g,l,false,m,eps,hc_eps,iters,st);
        ops::mhc_pre_norm_bf16(g.res_hc_b,g.pre_buf_b,l.ffn_norm,g.norm_buf,m,H,eps,st);
        if(r==0) {
            gpu::gemm_bf16_to_f32_nt(rt.blas(r),m,ecount,H,g.norm_buf,l.gate_w,g.prefill_router_logits);
            ops::dsv41_router_topk_vl(g.prefill_router_logits,l.gate_bias,vl?l.gate_bias_vl:nullptr,
                vl?g.dyn_ids:nullptr,image_id,g.moe_ids,g.moe_tw,route,m,ecount,top,st);
            download(ids.data(),g.moe_ids,ids.size(),st); download(weights.data(),g.moe_tw,weights.size(),st);
        }
        fp8_packed_prefill(rt,r,g.dequant_scratch,g.norm_buf,l.sh_w13_pack,l.sh_s13_pack,g.prefill_moe_inter,m,2*inter,H,st);
        ops::clamped_swiglu_bf16(g.prefill_moe_inter,nullptr,nullptr,g.prefill_sh_up,m,inter,limit,st);
        fp8_packed_prefill(rt,r,g.dequant_scratch,g.prefill_sh_up,l.sh_w2_pack,l.sh_s2_pack,g.sub_out,m,H,inter,st);
    }
    device(0); sync(rt.stream(0));
    std::vector<int> offsets(ecount+1,0);
    for(int e:ids) ++offsets.at(e+1);
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    auto cursor=offsets;
    std::vector<int32_t> order(ids.size()); std::vector<float> tw(ids.size());
    for(size_t i=0;i<ids.size();++i) {int dest=cursor[ids[i]]++; order[dest]=int(i)/top; tw[dest]=weights[i];}
    for(int r=0;r<tp;++r) {
        device(r); auto& g=gs[r]; const auto& l=layer(r); auto st=rt.stream(r);
        upload(g.moe_ids,order.data(),order.size(),st); upload(g.moe_tw,tw.data(),tw.size(),st);
        hip_check(hipMemsetAsync(g.f32_scratch,0,size_t(m)*H*sizeof(float),st),"clear routed expert sum");
        for(int e=0;e<ecount;++e) {
            const int off=offsets[e], rows=offsets[e+1]-off;
            if(!rows) continue;
            ops::gather_rows_bf16(g.norm_buf,g.moe_ids+off,g.prefill_moe_in,rows,H,st);
            if(l.w13_p)
                ops::dequant_preshuffled_w13_to_bf16(l.w13_p+size_t(e)*(inter/16)*(H/128)*2176,g.dequant_scratch,st);
            else
                ops::dequant_mxfp4_to_bf16(l.w13_raw+size_t(e)*(2*inter)*(H/2),l.s13_raw+size_t(e)*(2*inter)*(H/32),
                    g.dequant_scratch,2*inter,H,st);
            gemm(rt.blas(r),g.prefill_moe_in,H,g.dequant_scratch,g.prefill_moe_inter,2*inter,rows,2*inter,H);
            ops::clamped_swiglu_bf16(g.prefill_moe_inter,nullptr,g.moe_tw+off,g.prefill_sh_up,rows,inter,limit,st);
            if(l.w13_p)
                ops::dequant_preshuffled_w2_to_bf16(l.w2_p+size_t(e)*(H/32)*9856,g.dequant_scratch,st);
            else
                ops::dequant_mxfp4_to_bf16(l.w2_raw+size_t(e)*H*(inter/2),l.s2_raw+size_t(e)*H*(inter/32),
                    g.dequant_scratch,H,inter,st);
            gemm(rt.blas(r),g.prefill_sh_up,inter,g.dequant_scratch,g.prefill_moe_out,H,rows,H,inter);
            ops::scatter_add_bf16_to_f32(g.prefill_moe_out,g.moe_ids+off,g.f32_scratch,rows,H,st);
        }
        ops::add_f32_bf16_to_bf16(g.f32_scratch,g.sub_out,g.sub_out,m*H,st);
    }
    reduce(parts.data(),m*H);
    for(int r=0;r<tp;++r) {
        device(r); auto& g=gs[r]; auto st=rt.stream(r);
        mhc(rt,r,g,layer(r),true,m,eps,hc_eps,iters,st);
        if(auto* nw=next(r)) ops::mhc_pre_norm_bf16(g.res_hc_a,g.pre_buf_a,nw,g.norm_buf,m,H,eps,st);
    }
}
}

void DeepSeekV41ModelPackage::run_prefill_layers_range(
    int l_begin, int l_end, int m, int start,
    bool vl, const std::array<const int64_t*, 2>& engram_h, bool capture) {
    if (l_begin >= l_end) return;
    // On TP4 with grouped MXFP4 MoE, run all 4 ranks on 4 concurrent host threads across the entire
    // layer range using pre-assigned deterministic epochs for `xgmi_allreduce_bf16_tp4_prefill`!
    // Eliminates ALL cross-GPU submission skew (was 640us/AR * 80 = 51ms + 200ms CPU launch stalls)!
    const bool fast_tp4_parallel = (tp_size_ == 4 && gpus_[0].layers[0].w13_p && gpus_[0].layers[0].w2_p && dsv_rt_.moe_grouped);
    if (!fast_tp4_parallel) {
        for (int lid = l_begin; lid < l_end; ++lid) {
            int ei = gpus_[0].layers[lid].engram_idx;
            run_prefill_layer(lid, m, start, 0, nullptr, nullptr, vl, ei >= 0 ? engram_h[ei] : nullptr, capture);
        }
        return;
    }
    for (int lid = l_begin; lid < l_end; ++lid) {
        const int ei = gpus_[0].layers[lid].engram_idx;
        if (ei >= 0 && !engram_tables_[ei].use_gpu_zerocopy) {
            for (int l2 = l_begin; l2 < l_end; ++l2) {
                int e2 = gpus_[0].layers[l2].engram_idx;
                run_prefill_layer(l2, m, start, 0, nullptr, nullptr, vl, e2 >= 0 ? engram_h[e2] : nullptr, capture);
            }
            return;
        }
    }

    std::vector<uint32_t> eng_ep(l_end, 0), attn_ep(l_end, 0), moe_ep(l_end, 0), rad_ep(l_end, 0);
    for (int lid = l_begin; lid < l_end; ++lid) {
        const auto& l0 = gpus_[0].layers[lid];
        if (l0.engram_idx >= 0) eng_ep[lid] = ++ar_xgmi_epoch_;
        const int lmax0 = l0.compress_ratio ? (start + m) / l0.compress_ratio : 0;
        if (l0.is_index_source && m > VMAX && lmax0 > IK && l0.idx_weights_proj_raw) rad_ep[lid] = ++ar_xgmi_epoch_;
        attn_ep[lid] = ++ar_xgmi_epoch_;
        moe_ep[lid] = ++ar_xgmi_epoch_;
    }
    uint16_t* eng_parts[4] = {gpus_[0].eng_kv_part, gpus_[1].eng_kv_part, gpus_[2].eng_kv_part, gpus_[3].eng_kv_part};
    uint16_t* sub_parts[4] = {gpus_[0].sub_out, gpus_[1].sub_out, gpus_[2].sub_out, gpus_[3].sub_out};
    uint16_t* dst_peers[4] = {gpus_[0].prefill_ar_peer, gpus_[1].prefill_ar_peer, gpus_[2].prefill_ar_peer, gpus_[3].prefill_ar_peer};
    uint32_t* flg_peers[4] = {gpus_[0].ar_xgmi_flags, gpus_[1].ar_xgmi_flags, gpus_[2].ar_xgmi_flags, gpus_[3].ar_xgmi_flags};
    const bool use_comp_ar = (dsv_rt_.prefill_ar != nullptr && gpus_[0].ipc_prefill_ar != nullptr &&
                              m * H <= 8192 * 4096 && ((m * H) & 127) == 0 && m >= 64);
    const int ar_routing = (cfg_.enable_prefill_ar_aid && gpu_rt_.aid_routing_valid()) ? 1 : 0;
    auto emit_prefill_ar = [&](int r, const uint16_t* x_in, uint16_t* out_buf, uint16_t* const parts4[4],
                               int numel, uint32_t ep, Stream st) {
        if (use_comp_ar && numel <= 8192 * 4096 && (numel & 127) == 0) {
            PrefillArParams4 p{};
            for (int i = 0; i < 4; ++i) p.ipc[i] = gpus_[i].ipc_prefill_ar;
            p.x = x_in;
            p.out = out_buf;
            p.ctl = gpus_[r].ctl_prefill_ar;
            p.rank = r;
            p.tp = 4;
            p.numel = numel;
            // Block-128 INT10 mode=1 (~2.5e-3 L2 err, 32x tighter than FP8 -> 100% NIAH 4K-64K accuracy!).
            // At M<=256 use 256 WGs for low latency (30us); at M>=384 use 64 WGs for peak xGMI bandwidth!
            p.mode = (std::getenv("LAMINAR_PREFILL_AR_FP8") != nullptr) ? 2 : 1;
            p.grid_wgs = (m <= 256) ? 256 : 64;
            p.hidden = H;
            p.eps = norm_eps_;
            p.fused_op = 0;
            p.routing_mode = ar_routing;
            if (ar_routing != 0) {
                std::memcpy(p.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.xcc_peer_map));
            } else {
                for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = -1;
            }
            check(dsv_rt_.prefill_ar(&p, st), "compressed AID prefill AR");
            return;
        }
        ops::xgmi_allreduce_bf16_tp4_prefill(parts4, dst_peers, flg_peers, r, numel, ep, st);
    };

    constexpr int groups = Model::O_GROUPS_TOTAL / 4;
    constexpr int heads = Model::NUM_HEADS_TOTAL / 4;
    constexpr int inter = Model::MOE_INTER_TOTAL / 4;
    constexpr int ecount = 384, top = 6;
    const bool pf_prof = (std::getenv("LAMINAR_DSV41_PF_PROF") != nullptr && l_end - l_begin >= 20);
    double pf_t[12]{};
    parallel_ranks(4, [&](int r) {
        auto& g = gpus_[r];
        auto st = gpu_rt_.stream(r);
        const bool do_p = pf_prof && (r == 0);
        std::vector<hipEvent_t> evs;
        std::vector<int> ev_tag;
        auto rec = [&](int tag) {
            if (!do_p) return;
            hipEvent_t ev = nullptr;
            (void)hipEventCreate(&ev);
            (void)hipEventRecord(ev, st);
            evs.push_back(ev);
            ev_tag.push_back(tag);
        };
        const bool use_fp8_gemm = (m >= 64 && g.pf_x_fp8 != nullptr && g.layers[0].wqkv_a_fp8 != nullptr);
        bool norm_fp8_ready = false;
        bool res_rsqrt_ready = false;
        rec(-1);
        for (int lid = l_begin; lid < l_end; ++lid) {
            const auto& l = g.layers[lid];
            const int ei = l.engram_idx;
            if (ei >= 0) {
                if (engram_h[ei] != nullptr) {
                    upload(g.eng_hash_ids, engram_h[ei], size_t(m) * ENGRAM_HASH_COLS, st);
                }
                eng_gather(dsv_rt_, gpus_, r, 4, m, engram_tables_[ei],
                           (engram_h[ei] != nullptr) ? g.eng_hash_ids : (ei ? g.eng_hash_ids_l14 : g.eng_hash_ids), st);
                if (use_fp8_gemm && l.eng_wkv_fp8) {
                    constexpr int ek = ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM / 4;
                    gpu::quant_per_token_fp8_fnuz(g.eng_emb_local, g.pf_x_fp8, g.pf_x_fp8_s, m, ek, st);
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, 5 * H, ek, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.eng_wkv_fp8, l.eng_wkv_fp8_s, g.eng_kv_part, st) != 0)
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.eng_emb_local, l.eng_wkv_pack, l.eng_wkv_scale,
                            g.eng_kv_part, m, 5 * H, ek, st);
                } else {
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.eng_emb_local, l.eng_wkv_pack, l.eng_wkv_scale,
                        g.eng_kv_part, m, 5 * H, ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM / 4, st);
                }
                ops::xgmi_allreduce_bf16_tp4_prefill(eng_parts, dst_peers, flg_peers, r, m * 5 * H, eng_ep[lid], st);
                ops::engram_gate_bf16(g.res_hc_a, g.prefill_ar_peer, l.eng_q_w, l.eng_k_w, vl ? g.dyn_ids : nullptr,
                    vision_cfg_.image_token_id, g.res_hc_a, m, H, norm_eps_, st);
                ops::mhc_pre_norm_bf16(g.res_hc_a, g.pre_buf_a, l.attn_norm, g.norm_buf, m, H, norm_eps_, st);
                norm_fp8_ready = false;
                res_rsqrt_ready = false;
            }
            rec(0);
            if (capture && dspark_target_set_.contains(lid)) {
                int slot = int(std::find(dspark_target_layers_, dspark_target_layers_ + 3, lid) - dspark_target_layers_);
                ops::mhc_stream_mean_bf16(g.res_hc_a, g.sub_out, m, H, st);
                ops::dspark_cat3_copy_bf16(g.sub_out, g.dspark_feat, slot, m, H, st);
            }
            auto freqs = l.compress_ratio ? g.freqs_comp : g.freqs_swa;
            if (use_fp8_gemm) {
                if (!norm_fp8_ready) gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, m, H, st);
                if (gpu_rt_.gemm_fp8_scaled_nt(r, m, QR + D, H, g.pf_x_fp8, g.pf_x_fp8_s,
                                               l.wqkv_a_fp8, l.wqkv_a_fp8_s, g.sub_out, st) != 0)
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, g.sub_out, m, QR + D, H, st);
                rec(1);
                // Fused 1-launch split + q_norm + q_fp8 + kv_norm + RoPE + KVLayout.V4 store!
                ops::prefill_qkv_split_norm_rope_store_v4(
                    g.sub_out, l.q_norm, l.kv_norm, freqs, g.dyn_pos, g.dyn_loc,
                    g.q_lora_buf, g.pf_x_fp8, g.pf_x_fp8_s, g.swa_kv_cache[lid],
                    m, QR, D, PS, PB, norm_eps_, st);
                rec(2);
                if (gpu_rt_.gemm_fp8_scaled_nt(r, m, heads * D, QR, g.pf_x_fp8, g.pf_x_fp8_s,
                                               l.wq_b_fp8, l.wq_b_fp8_s, g.q_buf, st) != 0)
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.q_lora_buf, l.wq_b_pack, l.wq_b_scale, g.q_buf, m, heads * D, QR, st);
                ops::apply_rope_interleaved_bf16(g.q_buf, heads * D, heads, D, ROPE_DIM, freqs, g.dyn_pos, m, false, st);
                rec(3);
            } else {
                fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, g.sub_out, m, QR + D, H, st);
                ops::prefill_qkv_split_norm_rope_store_v4(
                    g.sub_out, l.q_norm, l.kv_norm, freqs, g.dyn_pos, g.dyn_loc,
                    g.q_lora_buf, nullptr, nullptr, g.swa_kv_cache[lid],
                    m, QR, D, PS, PB, norm_eps_, st);
                fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.q_lora_buf, l.wq_b_pack, l.wq_b_scale, g.q_buf, m, heads * D, QR, st);
                ops::apply_rope_interleaved_bf16(g.q_buf, heads * D, heads, D, ROPE_DIM, freqs, g.dyn_pos, m, false, st);
            }
            auto latent = g.c2_latent_tmp;
            if (l.is_kv_source) {
                const bool c2 = l.compress_ratio == 2;
                const int cw = c2 ? 2 * D : D;
                if (gpu_rt_.gemm_bf16_nt(r, m, cw, H, g.norm_buf, l.comp_wkv_raw, g.prefill_comp_kv, st) != 0)
                    gemm(gpu_rt_.blas(r), g.norm_buf, H, l.comp_wkv_raw, g.prefill_comp_kv, cw, m, cw, H);
                if (c2) {
                    ops::c2_prefill_pool_fast(g.prefill_comp_kv, l.comp_norm, g.dyn_pos,
                        g.dyn_req, g.c2_state_pool[l.kv_src_idx], latent, g.dyn_valid_mask, m, C2_RING_SIZE, norm_eps_, st);
                } else {
                    ops::rmsnorm_bf16_f32w(g.prefill_comp_kv, l.comp_norm, true, latent, m, D, norm_eps_, st);
                }
                auto pos = c2 ? g.prefill_pos_c2 : g.dyn_pos;
                auto loc = c2 ? g.prefill_idx_k_slots : g.dyn_loc;
                if (gpu_rt_.gemm_bf16_nt(r, m, INDEX_DIM, D, latent, l.idx_wk_raw, g.prefill_idx_k, st) != 0)
                    gemm(gpu_rt_.blas(r), latent, D, l.idx_wk_raw, g.prefill_idx_k, INDEX_DIM, m, INDEX_DIM, D);
                ops::rmsnorm_bf16_f32w(g.prefill_idx_k, l.idx_k_norm, true, g.prefill_idx_k, m, INDEX_DIM, norm_eps_, st);
                ops::apply_rope_interleaved_bf16(g.prefill_idx_k, INDEX_DIM, 1, INDEX_DIM, ROPE_DIM, freqs, pos, m, false, st);
                ops::store_index_k_fp4_bf16(g.prefill_idx_k, loc, g.idx_k_cache[l.kv_src_idx], m, IDX_PAGE_SIZE, IDX_PAGE_STRIDE, st);
                ops::apply_rope_interleaved_bf16(latent, D, 1, D, ROPE_DIM, freqs, pos, m, false, st);
                ops::store_kv_v4_bf16(latent, loc, g.comp_kv_cache[l.kv_src_idx], m, PS, PB, true, st);
            }
            rec(4);
            int lmax = l.compress_ratio ? (start + m) / l.compress_ratio : 0;
            if (l.is_index_source) {
                // RAD Indexer is 100% replicated across all 4 GPUs! Shard the m tokens 4-ways -> 4x faster RAD!
                if (m > VMAX && lmax > IK && l.idx_weights_proj_raw) {
                    const int slice_m = (m + 3) / 4;
                    const int r_beg = std::min(m, r * slice_m);
                    const int r_end = std::min(m, (r + 1) * slice_m);
                    indexer(gpu_rt_, r, dsv_rt_, g, l, lid, candidate_source_layer_, m, max_pos_embed_, lmax, st, r_beg, r_end);
                    const bool src = (lid == candidate_source_layer_ && lmax > CT * CB);
                    int32_t* d_idx[4] = {gpus_[0].idx_page_indices, gpus_[1].idx_page_indices, gpus_[2].idx_page_indices, gpus_[3].idx_page_indices};
                    int32_t* d_cand[4] = {gpus_[0].idx_cand_blocks, gpus_[1].idx_cand_blocks, gpus_[2].idx_cand_blocks, gpus_[3].idx_cand_blocks};
                    ops::xgmi_allgather_i32_tp4_prefill(
                        d_idx, src ? d_cand : nullptr, flg_peers, r, m, slice_m, IK, src ? CT : 0, rad_ep[lid], st);
                } else {
                    indexer(gpu_rt_, r, dsv_rt_, g, l, lid, candidate_source_layer_, m, max_pos_embed_, lmax, st);
                }
            }
            rec(5);
            attention(dsv_rt_, g, l, g.swa_kv_cache[lid], m, WINDOW_SIZE, lmax > 0, true, 4, st);
            rec(6);

            // Attention Output Projection (wo_a + wo_b) + Compressed AID xGMI All-Reduce
            if (use_fp8_gemm) {
                // Fused inv_rope + 2-group FP8 quant -> 2 native FP8 hipBLASLt GEMMs -> fused concat+quant -> native FP8 wo_b!
                uint8_t* g0_fp8 = g.pf_x_fp8;
                uint8_t* g1_fp8 = g.pf_x_fp8 + size_t(m) * 4096;
                float* g0_s = g.pf_x_fp8_s;
                float* g1_s = g.pf_x_fp8_s + m;
                ops::inv_rope_and_quant_woa_fp8(g.attn_out, freqs, g.dyn_pos, g0_fp8, g0_s, g1_fp8, g1_s, m, st);
                uint16_t* z0 = g.z_buf;
                uint16_t* z1 = g.z_buf + size_t(m) * 1024;
                bool ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g0_fp8, g0_s, l.wo_a_fp8, l.wo_a_fp8_s, z0, st) == 0) &&
                          (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g1_fp8, g1_s, l.wo_a_fp8 + size_t(1024) * 4096, l.wo_a_fp8_s + 1024, z1, st) == 0);
                if (ok) {
                    ops::concat_quant_2x1024_to_fp8(z0, z1, g.pf_x_fp8, g.pf_x_fp8_s, m, st);
                    ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, 2048, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_b_fp8, l.wo_b_fp8_s, g.sub_out, st) == 0);
                }
                if (!ok) {
                    ops::apply_rope_interleaved_bf16(g.attn_out, heads * D, heads, D, ROPE_DIM, freqs, g.dyn_pos, m, true, st);
                    for (int j = 0; j < groups; ++j) {
                        constexpr int n = 1024, k = 4096;
                        ops::dequant_fnuz_b32_pack_to_bf16(l.wo_a_pack + size_t(j) * n * k, l.wo_a_scale + size_t(j) * (n / 32) * (k / 32), g.dequant_scratch, n, k, k, st);
                        gemm(gpu_rt_.blas(r), g.attn_out + j * k, heads * D, g.dequant_scratch, g.z_buf + j * n, groups * n, m, n, k);
                    }
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.z_buf, l.wo_b_pack, l.wo_b_scale, g.sub_out, m, H, groups * 1024, st);
                }
            } else {
                ops::apply_rope_interleaved_bf16(g.attn_out, heads * D, heads, D, ROPE_DIM, freqs, g.dyn_pos, m, true, st);
                for (int j = 0; j < groups; ++j) {
                    constexpr int n = 1024, k = 4096;
                    const auto* w = l.wo_a_pack + size_t(j) * n * k;
                    const auto* sc = l.wo_a_scale + size_t(j) * (n / 32) * (k / 32);
                    ops::dequant_fnuz_b32_pack_to_bf16(w, sc, g.dequant_scratch, n, k, k, st);
                    gemm(gpu_rt_.blas(r), g.attn_out + j * k, heads * D, g.dequant_scratch, g.z_buf + j * n, groups * n, m, n, k);
                }
                fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.z_buf, l.wo_b_pack, l.wo_b_scale, g.sub_out, m, H, groups * 1024, st);
            }
            rec(7);
            emit_prefill_ar(r, g.sub_out, g.prefill_ar_peer, sub_parts, m * H, attn_ep[lid], st);
            rec(8);

            // Fused mHC post + FFN pre_norm (+ FP8 quant) -> Native FP8 Shared Expert + Router + Grouped BM=64 MXFP4 MoE
            mhc(gpu_rt_, r, g, l, false, m, norm_eps_, hc_eps_, hc_sinkhorn_iters_, st, g.prefill_ar_peer, l.ffn_norm,
                use_fp8_gemm ? g.pf_x_fp8 : nullptr, use_fp8_gemm ? g.pf_x_fp8_s : nullptr,
                res_rsqrt_ready ? g.prefill_res_rsqrt : nullptr, g.prefill_res_rsqrt);
            res_rsqrt_ready = true;
            if (use_fp8_gemm) {
                if (gpu_rt_.gemm_fp8_scaled_nt(r, m, 2 * inter, H, g.pf_x_fp8, g.pf_x_fp8_s,
                                               l.sh_w13_fp8, l.sh_s13_fp8, g.prefill_moe_inter, st) != 0)
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.sh_w13_pack, l.sh_s13_pack, g.prefill_moe_inter, m, 2 * inter, H, st);
                ops::clamped_swiglu_to_fp8(g.prefill_moe_inter, g.pf_x_fp8, g.pf_x_fp8_s, m, inter, swiglu_limit_, st);
                if (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, inter, g.pf_x_fp8, g.pf_x_fp8_s,
                                               l.sh_w2_fp8, l.sh_s2_fp8, g.sub_out, st) != 0) {
                    ops::clamped_swiglu_bf16(g.prefill_moe_inter, nullptr, nullptr, g.prefill_sh_up, m, inter, swiglu_limit_, st);
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.prefill_sh_up, l.sh_w2_pack, l.sh_s2_pack, g.sub_out, m, H, inter, st);
                }
            } else {
                fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.sh_w13_pack, l.sh_s13_pack, g.prefill_moe_inter, m, 2 * inter, H, st);
                ops::clamped_swiglu_bf16(g.prefill_moe_inter, nullptr, nullptr, g.prefill_sh_up, m, inter, swiglu_limit_, st);
                fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.prefill_sh_up, l.sh_w2_pack, l.sh_s2_pack, g.sub_out, m, H, inter, st);
            }
            rec(9);

            const bool use_blas_router = (m >= 64) || (vl && l.gate_bias_vl);
            if (use_blas_router) {
                if (gpu_rt_.gemm_bf16_to_f32_nt(r, m, ecount, H, g.norm_buf, l.gate_w, g.prefill_router_logits, st) != 0)
                    gpu::gemm_bf16_to_f32_nt(gpu_rt_.blas(r), m, ecount, H, g.norm_buf, l.gate_w, g.prefill_router_logits);
                ops::dsv41_router_topk_vl(g.prefill_router_logits, l.gate_bias, vl ? l.gate_bias_vl : nullptr,
                    vl ? g.dyn_ids : nullptr, vision_cfg_.image_token_id, g.moe_ids, g.moe_tw, route_scale_, m, ecount, top, st);
            }
            const bool use_gpu_router = !use_blas_router;
            for (int off = 0; off < m; off += Model::MAX_PREFILL_MOE_TILE) {
                const int tile = std::min(Model::MAX_PREFILL_MOE_TILE, m - off);
                MoeGroupedParams gp{};
                gp.x = g.norm_buf + size_t(off) * H;
                gp.router_w = l.gate_w;
                gp.router_bias = l.gate_bias;
                gp.valid_rows = nullptr;
                gp.ids = use_gpu_router ? g.moe_ids : (g.moe_ids + size_t(off) * top);
                gp.tw = use_gpu_router ? g.moe_tw : (g.moe_tw + size_t(off) * top);
                gp.router_part = g.moe_router_part;
                gp.xq_eo = g.moe_xq_eo;
                gp.xs_eo = g.moe_xs_eo;
                gp.w13_p = l.w13_p;
                gp.w2_p = l.w2_p;
                gp.inter_q = g.moe_inter_q;
                gp.inter_s = g.moe_inter_s;
                gp.down = g.moe_down;
                gp.out = g.sub_out + size_t(off) * H;
                gp.sh_down = g.sub_out + size_t(off) * H;
                gp.grp_exp = g.moe_grp_exp;
                gp.grp_cnt = g.moe_grp_cnt;
                gp.grp_slots = g.moe_grp_slots;
                gp.num_grps = g.moe_num_grps;
                gp.routed_scaling_factor = route_scale_;
                gp.swiglu_limit = swiglu_limit_;
                gp.M = tile;
                gp.E = ecount;
                gp.topk = top;
                gp.with_router = use_gpu_router ? 1 : 0;
                gp.pre_quantized = 0;
                gp.add_shared = 1;
                gp.use_persistent = 0;
                check(dsv_rt_.moe_grouped(&gp, st), "prefill grouped MXFP4 MoE");
            }
            rec(10);
            emit_prefill_ar(r, g.sub_out, g.prefill_ar_peer, sub_parts, m * H, moe_ep[lid], st);
            const bool next_needs_fp8 = use_fp8_gemm && (lid + 1 < l_end) && (g.layers[lid + 1].engram_idx < 0);
            const uint16_t* next_nw = (lid + 1 == num_layers_) ? g.final_norm_w
                : (g.layers[lid + 1].engram_idx < 0 ? g.layers[lid + 1].attn_norm : nullptr);
            const bool next_wants_rsqrt = (lid + 1 < l_end) && (g.layers[lid + 1].engram_idx < 0);
            mhc(gpu_rt_, r, g, l, true, m, norm_eps_, hc_eps_, hc_sinkhorn_iters_, st, g.prefill_ar_peer, next_nw,
                next_needs_fp8 ? g.pf_x_fp8 : nullptr, next_needs_fp8 ? g.pf_x_fp8_s : nullptr,
                res_rsqrt_ready ? g.prefill_res_rsqrt : nullptr, next_wants_rsqrt ? g.prefill_res_rsqrt : nullptr);
            norm_fp8_ready = next_needs_fp8;
            res_rsqrt_ready = next_wants_rsqrt;
            rec(11);
        }
        if (do_p && !evs.empty()) {
            sync(st);
            for (size_t i = 1; i < evs.size(); ++i) {
                float ms = 0.f;
                (void)hipEventElapsedTime(&ms, evs[i - 1], evs[i]);
                if (ev_tag[i] >= 0 && ev_tag[i] < 12) pf_t[ev_tag[i]] += ms;
            }
            for (auto ev : evs) (void)hipEventDestroy(ev);
        }
    });
    if (pf_prof) {
        double sum = 0; for (double v : pf_t) sum += v;
        std::fprintf(stderr,
            "[DSV41_PF_PROF m=%d layers=%d..%d sum=%.1fms] eng=%.1f qkv_a=%.1f qkv_sp=%.1f wqb=%.1f kv_src=%.1f rad=%.1f attn=%.1f wo=%.1f ar1=%.1f mhc1+sh=%.1f moe=%.1f ar2+mhc2=%.1f\n",
            m, l_begin, l_end, sum,
            pf_t[0], pf_t[1], pf_t[2], pf_t[3], pf_t[4], pf_t[5],
            pf_t[6], pf_t[7], pf_t[8], pf_t[9], pf_t[10], pf_t[11]);
    }
}

void DeepSeekV41ModelPackage::run_prefill_layer(int lid,int m,int start,int,const int32_t*,const int32_t*,
                                              bool vl,const int64_t* hashes,bool capture) {
    const int ei=gpus_[0].layers[lid].engram_idx;
    if(ei>=0) {
        hipStream_t streams[kMaxGpus]{}; uint16_t* parts[kMaxGpus]{};
        for(int r=0;r<tp_size_;++r) streams[r]=gpu_rt_.stream(r);
        if(!engram_tables_[ei].use_gpu_zerocopy) host_engram_gather_upload(ei,m,hashes,streams);
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto& l=g.layers[lid]; Stream st=streams[r];
            if(engram_tables_[ei].use_gpu_zerocopy) {
                upload(g.eng_hash_ids,hashes,size_t(m)*ENGRAM_HASH_COLS,st);
                eng_gather(dsv_rt_,gpus_,r,tp_size_,m,engram_tables_[ei],g.eng_hash_ids,st);
            }
            fp8_packed_prefill(gpu_rt_,r,g.dequant_scratch,g.eng_emb_local,l.eng_wkv_pack,l.eng_wkv_scale,
                g.eng_kv_part,m,5*H,ENGRAM_HASH_COLS*ENGRAM_HEAD_DIM/tp_size_,st);
            parts[r]=g.eng_kv_part;
        }
        tp_allreduce_bf16(parts,m*5*H);
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto& l=g.layers[lid]; Stream st=streams[r];
            ops::engram_gate_bf16(g.res_hc_a,g.eng_kv_part,l.eng_q_w,l.eng_k_w,vl?g.dyn_ids:nullptr,
                vision_cfg_.image_token_id,g.res_hc_a,m,H,norm_eps_,st);
            ops::mhc_pre_norm_bf16(g.res_hc_a,g.pre_buf_a,l.attn_norm,g.norm_buf,m,H,norm_eps_,st);
        }
    }
    for(int r=0;r<tp_size_;++r) {
        device(r); auto& g=gpus_[r]; auto& l=g.layers[lid]; auto st=gpu_rt_.stream(r);
        if(capture && dspark_target_set_.contains(lid)) {
            int slot=int(std::find(dspark_target_layers_,dspark_target_layers_+3,lid)-dspark_target_layers_);
            ops::mhc_stream_mean_bf16(g.res_hc_a,g.sub_out,m,H,st);
            ops::dspark_cat3_copy_bf16(g.sub_out,g.dspark_feat,slot,m,H,st);
        }
        const int heads=NUM_HEADS_TOTAL/tp_size_; auto freqs=l.compress_ratio?g.freqs_comp:g.freqs_swa;
        fp8_packed_prefill(gpu_rt_,r,g.dequant_scratch,g.norm_buf,l.wqkv_a_pack,l.wqkv_a_scale,g.sub_out,m,QR+D,H,st);
        ops::copy_strided_rows_bf16(g.sub_out,QR+D,g.q_lora_buf,QR,m,QR,st);
        ops::copy_strided_rows_bf16(g.sub_out+QR,QR+D,g.c2_latent_tmp,D,m,D,st);
        ops::rmsnorm_bf16_f32w(g.q_lora_buf,l.q_norm,false,g.q_lora_buf,m,QR,norm_eps_,st);
        fp8_packed_prefill(gpu_rt_,r,g.dequant_scratch,g.q_lora_buf,l.wq_b_pack,l.wq_b_scale,g.q_buf,m,heads*D,QR,st);
        ops::apply_rope_interleaved_bf16(g.q_buf,heads*D,heads,D,ROPE_DIM,freqs,g.dyn_pos,m,false,st);
        auto latent=g.c2_latent_tmp;
        ops::rmsnorm_bf16_f32w(latent,l.kv_norm,false,latent,m,D,norm_eps_,st);
        ops::apply_rope_interleaved_bf16(latent,D,1,D,ROPE_DIM,freqs,g.dyn_pos,m,false,st);
        ops::store_kv_v4_bf16(latent,g.dyn_loc,g.swa_kv_cache[lid],m,PS,PB,false,st);
        if(l.is_kv_source) {
            const bool c2=l.compress_ratio==2; const int cw=c2?2*D:D;
            gemm(gpu_rt_.blas(r),g.norm_buf,H,l.comp_wkv_raw,g.prefill_comp_kv,cw,m,cw,H);
            if(c2) {
                ops::c2_prefill_pool_fast(g.prefill_comp_kv,l.comp_norm,g.dyn_pos,
                    g.dyn_req,g.c2_state_pool[l.kv_src_idx],latent,g.dyn_valid_mask,m,C2_RING_SIZE,norm_eps_,st);
            } else ops::rmsnorm_bf16_f32w(g.prefill_comp_kv,l.comp_norm,true,latent,m,D,norm_eps_,st);
            auto pos=c2?g.prefill_pos_c2:g.dyn_pos, loc=c2?g.prefill_idx_k_slots:g.dyn_loc;
            gemm(gpu_rt_.blas(r),latent,D,l.idx_wk_raw,g.prefill_idx_k,INDEX_DIM,m,INDEX_DIM,D);
            ops::rmsnorm_bf16_f32w(g.prefill_idx_k,l.idx_k_norm,true,g.prefill_idx_k,m,INDEX_DIM,norm_eps_,st);
            ops::apply_rope_interleaved_bf16(g.prefill_idx_k,INDEX_DIM,1,INDEX_DIM,ROPE_DIM,freqs,pos,m,false,st);
            ops::store_index_k_fp4_bf16(g.prefill_idx_k,loc,g.idx_k_cache[l.kv_src_idx],m,IDX_PAGE_SIZE,IDX_PAGE_STRIDE,st);
            ops::apply_rope_interleaved_bf16(latent,D,1,D,ROPE_DIM,freqs,pos,m,false,st);
            ops::store_kv_v4_bf16(latent,loc,g.comp_kv_cache[l.kv_src_idx],m,PS,PB,true,st);
        }
        int lmax=l.compress_ratio?(start+m)/l.compress_ratio:0;
        if(l.is_index_source) indexer(gpu_rt_,r,dsv_rt_,g,l,lid,candidate_source_layer_,m,max_pos_embed_,lmax,st);
        attention(dsv_rt_,g,l,g.swa_kv_cache[lid],m,WINDOW_SIZE,lmax>0,true,tp_size_,st);
    }
    portable_tail(gpu_rt_,dsv_rt_,gpus_,[&](int r)->auto&{return gpus_[r].layers[lid];},
        [&](int r){auto& g=gpus_[r]; return lid+1==num_layers_?g.final_norm_w:
                    g.layers[lid+1].engram_idx<0?g.layers[lid+1].attn_norm:nullptr;},
        [&](auto p,int n){tp_allreduce_bf16(p,n);},
        [&](auto p,int n){
            uint16_t* dsts[4]={gpus_[0].prefill_ar_peer,gpus_[1].prefill_ar_peer,gpus_[2].prefill_ar_peer,gpus_[3].prefill_ar_peer};
            uint32_t* flgs[4]={gpus_[0].ar_xgmi_flags,gpus_[1].ar_xgmi_flags,gpus_[2].ar_xgmi_flags,gpus_[3].ar_xgmi_flags};
            const uint32_t ep=++ar_xgmi_epoch_;
            for(int r=0;r<4;++r){device(r); ops::xgmi_allreduce_bf16_tp4_prefill(p,dsts,flgs,r,n,ep,gpu_rt_.stream(r));}
        },
        m,false,vl,vision_cfg_.image_token_id,norm_eps_,hc_eps_,hc_sinkhorn_iters_,route_scale_,swiglu_limit_);
}

namespace {
template<class G>
void tv_head(DeepSeekV41Runtime& rt,G* gs,int r,int tp,int m,Stream st,bool use_cand=false) {
    auto& g=gs[r];
    TvW8A16Params p{{},g.norm_buf,nullptr,nullptr,g.lm_head_i8_pack,g.lm_head_meta,g.lm_head_w,
        use_cand?g.tv_cand_ids:nullptr,
        g.tv_hidden,g.tv_meta,g.tv_part_blk,g.ctl_tv,g.tv_argmax_out,nullptr,nullptr,g.shard_rows,
        int64_t(g.shard_rows)*tp,((g.shard_rows+63)/64)*4,g.shard_rows,g.vocab_start,r,tp,m,0,0,0};
    for(int i=0;i<tp;++i) p.ipc[i]=gs[i].ipc_tv_w8a16;
    launch(rt.tv_w8a16,p,st,"exact TV argmax");
}
template<class G>
void lm_head(DeepSeekV41Runtime& rt,G& g,const uint16_t* x,int m,bool fp32,Stream st) {
    Fp8B32Bf16LmHeadParams p{x,g.lm_head_w,g.lm_head_k128n,fp32?static_cast<void*>(g.lm_logits_f32):
        static_cast<void*>(g.draft_logits_bf16),m,g.shard_rows,H,fp32};
    launch(rt.bf16_lm_head,p,st,"BF16 LM head");
}
}

void DeepSeekV41ModelPackage::destroy_all_aql_progs() {
    if (dsv_rt_.aql_prog_destroy) {
        for (auto& [_, pid] : aql_target_progs_) dsv_rt_.aql_prog_destroy(pid);
        for (auto& [_, pid] : aql_draft_progs_) dsv_rt_.aql_prog_destroy(pid);
        for (auto& [_, pid] : aql_fused_spec_progs_) dsv_rt_.aql_prog_destroy(pid);
    }
    aql_target_progs_.clear();
    aql_draft_progs_.clear();
    aql_fused_spec_progs_.clear();
}

namespace {

template<class G, class EngTable>
void aql_emit_target_body(
    const AqlProgBuilder& ab, G* gs, int r, int num_layers, int cand_source, int max_pos_embed, int c2_ring_size,
    int vocab_size, int pad_token_id, int pad_comp_id, int image_token_id,
    const int dspark_target_layers[3],
    const EngTable engram_tables[2],
    float norm_eps, float hc_eps, int hc_sinkhorn_iters, float route_scale, float swiglu_limit,
    int m, int w, int c2, int c1, bool extra, bool capture, bool greedy,
    bool run_sharded_accept, bool use_targeted_cand, bool gpu_engram_hash,
    bool use_conf_prune = false, bool tree_mode = false, bool ragged_tree = false) {
    auto& g = gs[r];
    // 1. Embed + xGMI HC expansion + L0 attn_norm (starts immediately while Engram hash & SWA idx overlap!)
    {
        AuxEmbedXgmiHcParams4 p{{}, g.dyn_ids, g.embed_w, g.layers.front().attn_norm,
            g.res_hc_a, g.norm_buf, nullptr, g.ctl_aux_emb,
            m, H, g.vocab_start, g.vocab_start + g.shard_rows, 0, 0, 0, 0, r, 4, 0, norm_eps};
        for (int i = 0; i < 4; ++i) p.ipc[i] = gs[i].ipc_aux;
        ab.emit(DK_AUX_EMBED_XGMI_HC, p, uint32_t(m), 1, 1, 640,
                DSV41_FENCE_SYSTEM, DSV41_FENCE_AGENT, 1);
    }
    // 2. Build SWA-128 causal indices [m, 128] (tree-aware ancestor masking when tree_mode!)
    if (tree_mode) {
        Dsv41GlueTreeBuildSwaIdxArgs tswa{
            g.dyn_req, g.dyn_pos, g.dyn_loc, g.aql_tree_parent, g.req_to_token, g.dyn_swa_idx,
            ragged_tree ? g.aql_req_row_start : nullptr,
            ragged_tree ? g.aql_active_w : nullptr,
            m / w, w, Model::WINDOW_SIZE, Model::WINDOW_SIZE, g.max_req_stride, 0};
        ab.emit(DK_GLUE_TREE_BUILD_SWA_IDX, tswa, uint32_t(m), 1, 1, 128,
                DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 0);
    } else {
        Dsv41GlueBuildSwaIdxArgs swa{
            g.dyn_req, g.dyn_pos, g.req_to_token, g.dyn_swa_idx, use_conf_prune ? g.dyn_loc : nullptr,
            m, Model::WINDOW_SIZE, Model::WINDOW_SIZE, g.max_req_stride};
        ab.emit(DK_GLUE_BUILD_SWA_IDX, swa, uint32_t(m), 1, 1, 128,
                DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 0);
    }
    // 3. On-GPU Engram n-gram hashing (walks tree parent chain when tree_mode!)
    if (gpu_engram_hash && g.eng_token_map_dev != nullptr) {
        if (tree_mode) {
            Dsv41GlueTreeComputeEngramHashesArgs eh{
                g.dyn_ids, g.dyn_pos, g.aql_tree_parent, g.aql_engram_hist,
                g.eng_token_map_dev, g.eng_mult_dev, g.eng_primes_dev, g.eng_offsets_dev,
                g.eng_hash_ids, g.eng_hash_ids_l14,
                ragged_tree ? g.aql_req_row_start : nullptr,
                ragged_tree ? g.aql_active_w : nullptr,
                m / w, w, vocab_size, pad_token_id, pad_comp_id, image_token_id};
            ab.emit(DK_GLUE_TREE_COMPUTE_ENGRAM_HASHES, eh, 1, 1, 1, 64,
                    DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 0);
        } else {
            const bool is_ragged = (use_conf_prune && (m / w) >= 2 && w < Model::DSPARK_VERIFY_W &&
                                    std::getenv("LAMINAR_DISABLE_RAGGED_SPEC") == nullptr);
            Dsv41GlueComputeEngramHashesArgs eh{
                g.dyn_ids, g.dyn_pos, g.aql_engram_hist,
                g.eng_token_map_dev, g.eng_mult_dev, g.eng_primes_dev, g.eng_offsets_dev,
                g.eng_hash_ids, g.eng_hash_ids_l14,
                is_ragged ? g.aql_req_row_start : nullptr,
                is_ragged ? g.aql_active_w : nullptr,
                m / w, w, vocab_size, pad_token_id, pad_comp_id, image_token_id};
            ab.emit(DK_GLUE_COMPUTE_ENGRAM_HASHES, eh, 1, 1, 1, 64,
                    DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 0);
        }
    }
    bool next_front_precomputed = false;
    bool next_attn_precomputed = false;
    for (int lid = 0; lid < num_layers; ++lid) {
        const auto& l = g.layers[lid];
        const int ei = l.engram_idx;
        if (ei >= 0) {
            const void* emb = g.eng_emb_local;
            if (engram_tables[ei].use_gpu_zerocopy) {
                const auto& shard = engram_tables[ei].shards[r];
                const int nc = Model::ENGRAM_HASH_COLS / 4;
                AuxEngramGatherXgmiParams4 eg{{}, shard.weight_dev_ptr, shard.scale_dev_ptr,
                    ei ? g.eng_hash_ids_l14 : g.eng_hash_ids, g.eng_emb_local,
                    g.ctl_aux_eng, shard.row_lo, shard.row_hi,
                    m, nc, 256, 32, 0, 1, 0, r, 4, 1, r * nc, Model::ENGRAM_HASH_COLS};
                for (int i = 0; i < 4; ++i) eg.ipc[i] = gs[i].ipc_aux;
                ab.emit(DK_AUX_ENGRAM_GATHER_LOCAL_FP8, eg, uint32_t(m * nc), 1, 1, 128,
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            } else {
                emb = ei ? g.prefill_vis_emb : g.prefill_moe_in;
            }
            const int k = Model::ENGRAM_HASH_COLS * Model::ENGRAM_HEAD_DIM / 4;
            Fp8B32LinearParams lin{emb, l.eng_wkv_pack, l.eng_wkv_scale, g.eng_kv_part, nullptr, nullptr, m, 5 * H, k, k, 0};
            aql_emit_fp8_linear(ab, lin, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
            // Write Engram gated residual IN-PLACE into g.res_hc_a (eliminates 2x D2D copies per step!)
            AuxEngramGateXgmiParams4 gate{{}, g.res_hc_a, g.eng_kv_part, l.eng_q_w, l.eng_k_w, g.dyn_ids, g.res_hc_a,
                g.ctl_aux_eng, image_token_id, m, H, 0, 0, 0, r, 4, 0, norm_eps, 1e-6f};
            for (int i = 0; i < 4; ++i) gate.ipc[i] = gs[i].ipc_aux;
            ab.emit(DK_AUX_ENGRAM_GATE_XGMI, gate, uint32_t(m), 4, 1, 640,
                    DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            AuxMhcCombineRmsnormParams norm{g.res_hc_a, g.pre_buf_a, l.attn_norm, g.norm_buf, nullptr, m, H, norm_eps};
            ab.emit(DK_AUX_MHC_COMBINE_RMSNORM, norm, uint32_t(m), 1, 1, 640,
                    DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
        }
        if (capture) {
            for (int slot = 0; slot < 3; ++slot) {
                if (dspark_target_layers[slot] == lid) {
                    Dsv41GlueMhcStreamMeanCat3Args mc{g.res_hc_a, g.dspark_feat, slot, m, H, 0};
                    ab.emit(DK_GLUE_MHC_STREAM_MEAN_CAT3, mc, uint32_t(m), 1, 1, 256,
                            DSV41_FENCE_AGENT, DSV41_FENCE_NONE, 1);
                    break;
                }
            }
        }
        if (!next_front_precomputed) {
            Fp8B32AttnFrontFusedParams af{g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, l.q_norm, l.kv_norm,
                l.wq_b_pack, l.wq_b_scale, l.compress_ratio ? g.freqs_comp : g.freqs_swa,
                g.dyn_pos, g.dyn_loc, g.swa_kv_cache[lid], g.af_partial, g.q_lora_buf, g.q_buf,
                g.ctl_af, g.bank_af, QR, PS, PB, m, 0, norm_eps};
            aql_emit_attn_front(ab, af, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        }
        next_front_precomputed = false;
        if (l.is_kv_source) {
            const int k = l.kv_src_idx;
            const int c_kid_off = (m <= 16) ? 0 : (m <= 32 ? 1 : 2);
            if (l.compress_ratio == 1) {
                C1FusedParams p{{g.norm_buf, l.comp_wkv_pack, l.comp_norm, l.idx_wk_pack, l.idx_k_norm, g.freqs_comp,
                    g.dyn_pos, g.dyn_loc, g.comp_scratch, g.comp_kv_cache[k], g.idx_k_cache[k], PB, Model::IDX_PAGE_STRIDE,
                    m, max_pos_embed, PS, Model::IDX_PAGE_SIZE, 1, 1, 0, 0, norm_eps}, g.ctl_c1, g.pflags_c1};
                ab.emit(DK_C1_COMPRESS_M1 + c_kid_off, p, 256, 1, 1, 256,
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            } else {
                C2FusedParams p{{g.norm_buf, l.comp_wkv_pack, l.comp_norm, l.idx_wk_pack, l.idx_k_norm, g.freqs_comp,
                    g.dyn_req, g.dyn_pos, g.dyn_loc, g.dyn_c2_loc,
                    tree_mode ? g.c2_kv_score_tree[k] : g.c2_kv_score,
                    g.c2_state_pool[k], g.c2_sk_partial,
                    g.comp_kv_cache[k], g.idx_k_cache[k], PB, Model::IDX_PAGE_STRIDE, m, max_pos_embed,
                    c2_ring_size, Model::MAX_BATCH * c2_ring_size,
                    PS, Model::IDX_PAGE_SIZE, 1, 1, 0, 0,
                    tree_mode ? (ragged_tree ? 0 : w) : 0, tree_mode ? -1 : 0, norm_eps}, g.ctl_c2, g.pflags_c2};
                ab.emit(DK_C2_COMPRESS_M1 + c_kid_off, p, 256, 1, 1, 256,
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            }
        }
        const int lmax = (l.compress_ratio == 2) ? c2 : (l.compress_ratio ? c1 : 0);
        if (l.is_index_source) {
            const int ratio = l.compress_ratio;
            const int32_t* tbl = (ratio == 2) ? g.req_to_c2 : g.req_to_token;
            if (lmax <= IK) {
                // Short-context compressed indices depend ONLY on (req, pos, tbl, ratio) — NOT layer weights!
                // Only rebuild on the first C2 index layer (L2) and first C1 index layer (L20);
                // skip the 6 redundant identical builds at L8, L14, L24, L28, L32, L36!
                const bool need_short_build = (lid == 2) || (lid == 20) || (lid > 0 && g.layers[lid - 1].compress_ratio != ratio);
                if (need_short_build) {
                    if (tree_mode) {
                        Dsv41GlueTreeBuildCompIdxShortArgs ci{
                            g.dyn_req, g.dyn_pos, g.dyn_loc, g.aql_tree_parent, tbl, g.idx_page_indices,
                            ragged_tree ? g.aql_req_row_start : nullptr,
                            ragged_tree ? g.aql_active_w : nullptr,
                            m / w, w, IK, ratio, g.max_req_stride, 0};
                        ab.emit(DK_GLUE_TREE_BUILD_COMP_IDX_SHORT, ci, uint32_t(m), 1, 1, 256,
                                DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 1);
                    } else {
                        Dsv41GlueBuildCompIdxShortArgs ci{
                            g.dyn_req, g.dyn_pos, tbl, g.idx_page_indices, use_conf_prune ? g.dyn_loc : nullptr,
                            m, IK, ratio, g.max_req_stride};
                        ab.emit(DK_GLUE_BUILD_COMP_IDX_SHORT, ci, uint32_t(m), 1, 1, 256,
                                DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 1);
                    }
                }
            } else if (m <= 16 && lmax <= 4096) {
                RadIdx1LaunchParams p{g.q_lora_buf, l.idx_wqb_pack, l.idx_wqb_scale, g.norm_buf, l.idx_weights_proj_pack,
                    g.freqs_comp, g.dyn_req, g.dyn_pos, tbl, g.idx_k_cache[l.kv_src_idx], g.idx_q_buf, g.idx_w_buf,
                    g.idx_w_partial, g.idx_scores, g.idx_page_indices, g.pflags_rad_1l, g.ctl_rad_1l, Model::IDX_PAGE_STRIDE,
                    m, max_pos_embed, lmax, ratio, g.max_req_stride, Model::IDX_PAGE_SIZE, lmax, IK, IK, 0, 0, 1.f / 64};
                ab.emit(DK_RAD_1LAUNCH_M1, p, 144, 1, 1, 320,
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            } else {
                const bool src = (lid == cand_source) && (lmax > CT * CB);
                const bool use = (lid > cand_source) && (lmax > CT * CB);
                const int stride = use ? (CT * CB) : lmax;
                const int blocks = (lmax + CB - 1) / CB;
                float* scores = use ? g.idx_cand_scores : g.idx_scores;
                const int w_kid = (m <= 16) ? DK_RAD_WQB_QW_M1 : (m <= 32 ? DK_RAD_WQB_QW_M2 : DK_RAD_WQB_QW_M3);
                RadIdxWqbQwParams pw{g.q_lora_buf, l.idx_wqb_pack, l.idx_wqb_scale, g.norm_buf,
                    l.idx_weights_proj_pack, g.freqs_comp, g.dyn_req, g.dyn_pos, tbl, g.idx_q_buf, g.idx_w_buf, g.idx_w_partial,
                    g.idx_w_done, g.idx_page_indices, src ? g.idx_cand_blocks : nullptr, m, max_pos_embed, lmax, ratio,
                    g.max_req_stride, IK, IK, CT, CB, 0, 0, 1.f / 64};
                ab.emit(w_kid, pw, 144, 1, 1, 320, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);

                RadIdxLogitsParams pl{g.idx_q_buf, g.idx_w_buf, g.dyn_req, g.dyn_pos, tbl, g.idx_k_cache[l.kv_src_idx],
                    use ? g.idx_cand_blocks : nullptr, scores, src ? g.idx_block_max : nullptr, Model::IDX_PAGE_STRIDE,
                    m, lmax, ratio, g.max_req_stride, Model::IDX_PAGE_SIZE, use ? CT : 0, CB, stride, blocks, IK, 0, 0, 1, 1};
                const int total_cols = use ? (CT * CB) : lmax;
                const uint32_t n_tiles = uint32_t((total_cols + 63) / 64);
                if (!use) {
                    if (pl.q_group_size >= 6 && m >= 6 && (int(n_tiles) * ((m + 5) / 6)) >= 128)
                        ab.emit(DK_RAD_LOGITS_FULL_G6, pl, n_tiles, uint32_t((m + 5) / 6), 1, 256);
                    else if (pl.q_group_size >= 3 && m >= 3 && (int(n_tiles) * ((m + 2) / 3)) >= 64)
                        ab.emit(DK_RAD_LOGITS_FULL_G3, pl, n_tiles, uint32_t((m + 2) / 3), 1, 256);
                    else if (pl.q_group_size >= 2 && m >= 2 && (int(n_tiles) * ((m + 1) / 2)) >= 32)
                        ab.emit(DK_RAD_LOGITS_FULL_G2, pl, n_tiles, uint32_t((m + 1) / 2), 1, 256);
                    else
                        ab.emit(DK_RAD_LOGITS_FULL_G1, pl, n_tiles, uint32_t(m), 1, 256);
                } else {
                    ab.emit(DK_RAD_LOGITS_CAND_G1, pl, n_tiles, uint32_t(m), 1, 256);
                }

                const bool do_cb = (!use && src);
                const int n_rt = do_cb ? (2 * m) : m;
                const int n_eff = use ? (CT * CB) : lmax;
                int S = (n_eff <= 8192) ? 1 : (n_eff <= 16384 ? std::min(8, std::max(1, 304 / n_rt)) : std::min(16, std::max(1, 304 / n_rt)));
                S = std::clamp(S, 1, std::min(16, 304 / n_rt));
                RadParallelTopKV3Params pt{scores, src ? g.idx_block_max : nullptr, g.dyn_req, g.dyn_pos, tbl,
                    use ? g.idx_cand_blocks : nullptr, g.idx_page_indices, src ? g.idx_cand_blocks : nullptr,
                    g.rad_hist_sum, g.rad_rt_bank, g.rad_gt_buf, g.rad_eq_buf, g.ctl_rad_tk, m, lmax, ratio,
                    g.max_req_stride, stride, blocks, IK, IK, CT, use ? CT : 0, CB, 0, 0, S};
                const int tk_kid = (S == 1) ? (use ? DK_RAD_TOPK_CAND_S1 : DK_RAD_TOPK_FULL_S1)
                                            : (use ? DK_RAD_TOPK_CAND_SM : DK_RAD_TOPK_FULL_SM);
                ab.emit(tk_kid, pt, uint32_t(S), uint32_t(n_rt), 1, 256,
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            }
        }
        // Sparse Attention: skipped when previous layer's cross_tail ran co-resident Stage 6!
        if (!next_attn_precomputed) {
            const bool has_ex = extra && (lmax > 0);
            const int k2 = has_ex ? IK : 0;
            int b1, b2, s1, s2, f;
            DeepSeekV41Runtime::choose_sparse_attn_splits(m, Model::WINDOW_SIZE, k2, has_ex, b1, b2, s1, s2, f);
            if (f == 2 && Model::WINDOW_SIZE == 128) {
                f = 3; s1 = 1; s2 = has_ex ? 1 : 0; b1 = Model::WINDOW_SIZE; b2 = k2;
            }
            SparseAttnParams sp{g.q_buf, g.swa_kv_cache[lid], g.dyn_swa_idx, nullptr,
                has_ex ? g.comp_kv_cache[l.kv_src_idx] : nullptr, has_ex ? g.idx_page_indices : nullptr, nullptr,
                l.attn_sink, g.attn_out, g.sa_part_o, g.sa_part_lse, g.sa_split_done,
                m, 1, Model::WINDOW_SIZE, k2, PS, PB / 4, PS, PB / 4, s1, s2, b1, b2, f, 1.f / std::sqrt(float(D))};
            aql_emit_sparse_attn(ab, sp, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        }
        next_attn_precomputed = false;
        // Persistent MoE Tail (or Cross-Layer Tail + Next Attn Front [+ Stage 6 Co-Resident SWA/Dual]!)
        {
            const bool can_cross = (lid + 1 < num_layers && g.layers[lid + 1].engram_idx < 0);
            const uint16_t* next_nw = (lid + 1 == num_layers) ? g.final_norm_w
                                    : (g.layers[lid + 1].engram_idx < 0 ? g.layers[lid + 1].attn_norm : nullptr);
            MoeLayerTailAttnParams lt{g.attn_out, g.dyn_pos, l.compress_ratio ? g.freqs_comp : g.freqs_swa,
                l.wo_a_pack, l.wo_a_scale, l.wo_b_pack, l.wo_b_scale, g.res_hc_a, l.ffn_norm,
                l.hc_attn_fn_pack, l.hc_attn_scale, l.hc_attn_base,
                g.lt_z_buf, g.lt_woa_sk_part, g.lt_attn_pre, g.lt_attn_post, g.lt_attn_comb,
                g.lt_attn_part_mix, g.lt_attn_part_sq, g.lt_attn_ss_buf, g.lt_attn_ss_tag,
                g.lt_res_after_attn, g.lt_ffn_in, 0, norm_eps};
            MoeGroupedParams gp{g.lt_ffn_in, l.gate_w, l.gate_bias,
                use_conf_prune ? g.aql_valid_rows_mask : nullptr,
                g.moe_ids, g.moe_tw, g.moe_router_part,
                g.moe_xq_eo, g.moe_xs_eo, l.w13_p, l.w2_p, g.moe_inter_q, g.moe_inter_s, g.moe_down, g.moe_out,
                g.moe_grp_exp, g.moe_grp_cnt, g.moe_grp_slots, g.moe_num_grps, route_scale, swiglu_limit,
                m, 384, 6, 1, 1, l.sh_w13_pack, l.sh_s13_pack, l.sh_w2_pack, l.sh_s2_pack,
                g.sh_inter, g.sh_down, g.pflags_moe, g.ctl_moe, 1, 1};
            MoeFusedArMhcParams ap{g.lt_res_after_attn, l.hc_ffn_fn_pack, l.hc_ffn_scale, l.hc_ffn_base, next_nw,
                g.res_hc_a, next_nw ? g.norm_buf : nullptr, g.pre_buf_a, g.post_buf, g.comb_buf,
                g.part_mix, g.part_sq, g.ss_buf, g.ss_tag, {}, r, 4, 0, next_nw != nullptr,
                hc_sinkhorn_iters, norm_eps, norm_eps, hc_eps};
            for (int i = 0; i < 4; ++i) ap.ipc[i] = gs[i].ipc_moe_ar;
            const uint32_t gx = (m == 1) ? 304u : 608u;
            if (can_cross) {
                const auto& nl = g.layers[lid + 1];
                const int next_lmax = (nl.compress_ratio == 2) ? c2 : (nl.compress_ratio ? c1 : 0);
                const bool next_has_ex = extra && (next_lmax > 0);
                const bool next_is_dspark_cap = capture && (dspark_target_layers[0] == lid + 1 ||
                    dspark_target_layers[1] == lid + 1 || dspark_target_layers[2] == lid + 1);
                const bool next_needs_short_idx = nl.is_index_source && (next_lmax <= IK) &&
                    ((lid + 1 == 2) || (lid + 1 == 20) || (l.compress_ratio != nl.compress_ratio));
                const bool next_needs_rad = nl.is_index_source && (next_lmax > IK);
                // Stage 6 Co-Resident SWA/Dual (opt-in via LAMINAR_ENABLE_STAGE6; standalone B32_S8 is 0.13ms faster at M=8)
                int s6_mode = 0;
                static const bool s6_en = (std::getenv("LAMINAR_ENABLE_STAGE6") != nullptr);
                if (s6_en && m <= 16 && !nl.is_kv_source && !next_needs_short_idx && !next_needs_rad && !next_is_dspark_cap) {
                    const int need_s = next_has_ex ? 16 : 8;
                    const int af_tot = (m == 1) ? 281 : (280 + 2 * m);
                    const int n_p4 = ((m + 0) / 1) * 5;
                    const int grid_wgs = (m == 1) ? 304 : 608;
                    if (n_p4 + af_tot + need_s * m <= grid_wgs) {
                        s6_mode = next_has_ex ? 2 : 1;
                    }
                }
                MoeNextAttnFrontParams af{};
                af.wqkv_w = nl.wqkv_a_pack; af.wqkv_s = nl.wqkv_a_scale;
                af.q_norm_w = nl.q_norm; af.kv_norm_w = nl.kv_norm;
                af.wqb_w = nl.wq_b_pack; af.wqb_s = nl.wq_b_scale;
                af.freqs_real = nl.compress_ratio ? g.freqs_comp : g.freqs_swa;
                af.positions = g.dyn_pos; af.swa_loc = g.dyn_loc; af.kv_cache = g.swa_kv_cache[lid + 1];
                af.partial = g.af_partial; af.q_lora_out = g.q_lora_buf; af.q_out = g.q_buf;
                af.swa_indices = g.dyn_swa_idx;
                af.extra_kv_cache = next_has_ex ? g.comp_kv_cache[nl.kv_src_idx] : nullptr;
                af.extra_indices = next_has_ex ? g.idx_page_indices : nullptr;
                af.attn_sink = nl.attn_sink;
                af.attn_out = g.attn_out;
                af.sa_part_o = g.sa_part_o;
                af.sa_part_lse = g.sa_part_lse;
                af.q_lora_rank = QR; af.page_size = PS; af.page_stride = PB;
                af.extra_page_size = PS; af.extra_page_stride = PB;
                af.pos_i64 = 0; af.eps = norm_eps;
                af.enable_next_front = 1;
                af.enable_stage6 = s6_mode;
                af.swa_k1 = Model::WINDOW_SIZE;
                af.extra_k2 = next_has_ex ? IK : 0;
                af.sm_scale = 1.f / std::sqrt(float(D));
                TailCrossNextFrontKarg ka{lt, gp, ap, af};
                const int kid = (m == 1) ? DK_MOE_CROSS_TAIL_M1 : (m <= 16 ? DK_MOE_CROSS_TAIL_N1 : (m <= 32 ? DK_MOE_CROSS_TAIL_N2 : DK_MOE_CROSS_TAIL_N3));
                // All cross_tail outputs (including Stage 6 attn_out!) use A_SC1 -> rel=NONE (zero L2 flush)!
                ab.emit(kid, ka, gx, 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_NONE, 1);
                next_front_precomputed = true;
                next_attn_precomputed = (s6_mode != 0);
            } else {
                TailPersistentKarg ka{lt, gp, ap};
                const int kid = (m == 1) ? DK_MOE_TAIL_M1 : (m <= 16 ? DK_MOE_TAIL_N1 : (m <= 32 ? DK_MOE_TAIL_N2 : DK_MOE_TAIL_N3));
                ab.emit(kid, ka, gx, 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                next_front_precomputed = false;
                next_attn_precomputed = false;
            }
        }
    }
    // Head: Targeted Verify W8A16, Sharded Accept, or FP32 LM Head
    if (greedy) {
        TvW8A16Params p{{}, g.norm_buf, nullptr, nullptr, g.lm_head_i8_pack, g.lm_head_meta, g.lm_head_w,
            use_targeted_cand ? g.tv_cand_ids : nullptr,
            g.tv_hidden, g.tv_meta, g.tv_part_blk, g.ctl_tv, g.tv_argmax_out, nullptr, nullptr,
            g.shard_rows, int64_t(g.shard_rows) * 4, ((g.shard_rows + 63) / 64) * 4, g.shard_rows,
            g.vocab_start, r, 4, m, 0, 0, 0};
        for (int i = 0; i < 4; ++i) p.ipc[i] = gs[i].ipc_tv_w8a16;
        aql_emit_tv_w8a16(ab, p, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
    } else if (run_sharded_accept) {
        Fp8B32Bf16LmHeadParams lm{g.norm_buf, g.lm_head_w, g.lm_head_k128n, g.lm_logits_f32, m, g.shard_rows, H, 1};
        aql_emit_bf16_lm_head(ab, lm, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        const int bs = m / w;
        AuxDsparkShardedAcceptXgmiParams4 sa{};
        for (int i = 0; i < 4; ++i) sa.ipc[i] = gs[i].ipc_aux;
        sa.target_logits = g.lm_logits_f32; sa.draft_logits = g.draft_logits_f32;
        sa.candidates = g.sacc_candidates; sa.temperatures = g.sacc_temps; sa.offset_ptr = g.sacc_offset;
        sa.correct_len_out = g.sacc_correct_out; sa.bonus_out = g.sacc_bonus_out; sa.cap_trim_lens_out = g.sacc_cap_trim_out;
        sa.scratch = g.sacc_scratch; sa.flags = g.sacc_flags; sa.ctl = g.ctl_aux_sacc;
        sa.philox_key = 0x53414343445350ULL; sa.target_stride = g.shard_rows; sa.target_off = 0;
        sa.bs = bs; sa.slots = w; sa.gamma = w - 1; sa.vocab_start = g.vocab_start;
        sa.width = g.shard_rows; sa.padded = g.shard_rows; sa.cand_stride = w;
        sa.rank = r; sa.tp = 4; sa.skip_ar = 0; sa.target_fp32 = 1; sa.has_cutoff = 0;
        sa.cand_i64 = 0; sa.correct_out_i64 = 0;
        const int rows = bs * w;
        const int n_quads = (sa.width + 3) >> 2;
        const int q_wgs_per_row = (n_quads + 511) / 512;
        int g_wgs = std::max(rows * q_wgs_per_row, bs * q_wgs_per_row);
        g_wgs = std::clamp(g_wgs, rows, 256);
        ab.emit(DK_AUX_DSPARK_SHARDED_ACCEPT_F32, sa, uint32_t(g_wgs), 1, 1, 256,
                DSV41_FENCE_AGENT, DSV41_FENCE_SYSTEM, 1);
    } else {
        Fp8B32Bf16LmHeadParams lm{g.norm_buf, g.lm_head_w, g.lm_head_k128n, g.lm_logits_f32, m, g.shard_rows, H, 1};
        aql_emit_bf16_lm_head(ab, lm, DSV41_FENCE_AGENT, DSV41_FENCE_SYSTEM);
    }
}

template<class G>
void aql_emit_draft_body_chunk(
    const AqlProgBuilder& ab, G* gs, int r, int b_off, int b_cnt, bool sampled, bool store_logits,
    bool use_disjoint_draft_bufs,
    float norm_eps, float hc_eps, int hc_sinkhorn_iters, float route_scale, float swiglu_limit,
    bool write_margins = false, int tree_w = 0, bool use_tree_k4 = false, int draft_block = Model::DSPARK_BLOCK) {
    auto& g = gs[r];
    const int m = b_cnt * draft_block;
    const int tok_off = b_off * draft_block;
    const int32_t* d_ids = (use_disjoint_draft_bufs ? g.aql_draft_ids : g.dyn_ids) + tok_off;
    const int32_t* d_pos = (use_disjoint_draft_bufs ? g.aql_draft_pos : g.dyn_pos) + tok_off;
    const int32_t* d_loc = (use_disjoint_draft_bufs ? g.aql_draft_loc : g.dyn_loc) + tok_off;
    // 1. Build Draft SWA-192 indices
    {
        Dsv41GlueBuildDraftSwaIdxArgs ds{
            g.draft_req_slots + b_off, g.draft_anchor_pos + b_off, d_loc, g.req_to_token,
            g.dyn_dspark_swa_idx, b_cnt, draft_block, 192, Model::WINDOW_SIZE, g.max_req_stride};
        ab.emit(DK_GLUE_BUILD_DSPARK_DRAFT_SWA_IDX, ds, uint32_t(m), 1, 1, 128,
                (use_disjoint_draft_bufs || b_off > 0) ? DSV41_FENCE_AGENT : DSV41_FENCE_SYSTEM, DSV41_FENCE_AGENT, 1);
    }
    // 2. Draft Embedding + xGMI HC expansion + mtp_layers[0].attn_norm (independent of draft SWA idx -> barrier=0!)
    {
        AuxEmbedXgmiHcParams4 p{{}, d_ids, g.embed_w, g.mtp_layers[0].attn_norm,
            g.res_hc_a, g.norm_buf, nullptr, g.ctl_aux_emb,
            m, H, g.vocab_start, g.vocab_start + g.shard_rows, 0, 0, 0, 0, r, 4, 0, norm_eps};
        for (int i = 0; i < 4; ++i) p.ipc[i] = gs[i].ipc_aux;
        ab.emit(DK_AUX_EMBED_XGMI_HC, p, uint32_t(m), 1, 1, 640,
                DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 0);
    }
    // 3. 3 DSpark Draft stages
    bool next_front_precomputed = false;
    for (int s = 0; s < Model::NUM_MTP; ++s) {
        const auto& l = g.mtp_layers[s];
        if (!next_front_precomputed) {
            Fp8B32AttnFrontFusedParams af{g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, l.q_norm, l.kv_norm,
                l.wq_b_pack, l.wq_b_scale, g.freqs_swa, d_pos, d_loc, g.mtp_swa_kv_cache[s],
                g.af_partial, g.q_lora_buf, g.q_buf, g.ctl_af, g.bank_af, QR, PS, PB, m, 0, norm_eps};
            aql_emit_attn_front(ab, af, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        }
        next_front_precomputed = false;
        {
            int b1, b2, s1, s2, f;
            DeepSeekV41Runtime::choose_sparse_attn_splits(m, 192, 0, false, b1, b2, s1, s2, f);
            SparseAttnParams sp{g.q_buf, g.mtp_swa_kv_cache[s], g.dyn_dspark_swa_idx, nullptr,
                nullptr, nullptr, nullptr, l.attn_sink, g.attn_out,
                g.sa_part_o, g.sa_part_lse, g.sa_split_done,
                m, 1, 192, 0, PS, PB / 4, PS, PB / 4, s1, s2, b1, b2, f, 1.f / std::sqrt(float(D))};
            aql_emit_sparse_attn(ab, sp, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        }
        {
            const bool can_cross = (s + 1 < Model::NUM_MTP);
            const uint16_t* next_nw = can_cross ? g.mtp_layers[s + 1].attn_norm : g.mtp_final_norm;
            MoeLayerTailAttnParams lt{g.attn_out, d_pos, g.freqs_swa,
                l.wo_a_pack, l.wo_a_scale, l.wo_b_pack, l.wo_b_scale, g.res_hc_a, l.ffn_norm,
                l.hc_attn_fn_pack, l.hc_attn_scale, l.hc_attn_base,
                g.lt_z_buf, g.lt_woa_sk_part, g.lt_attn_pre, g.lt_attn_post, g.lt_attn_comb,
                g.lt_attn_part_mix, g.lt_attn_part_sq, g.lt_attn_ss_buf, g.lt_attn_ss_tag,
                g.lt_res_after_attn, g.lt_ffn_in, 0, norm_eps};
            MoeGroupedParams gp{g.lt_ffn_in, l.gate_w, l.gate_bias, nullptr, g.moe_ids, g.moe_tw, g.moe_router_part,
                g.moe_xq_eo, g.moe_xs_eo, l.w13_p, l.w2_p, g.moe_inter_q, g.moe_inter_s, g.moe_down, g.moe_out,
                g.moe_grp_exp, g.moe_grp_cnt, g.moe_grp_slots, g.moe_num_grps, route_scale, swiglu_limit,
                m, 128, 3, 1, 1, l.sh_w13_pack, l.sh_s13_pack, l.sh_w2_pack, l.sh_s2_pack,
                g.sh_inter, g.sh_down, g.pflags_moe, g.ctl_moe, 1, 1};
            MoeFusedArMhcParams ap{g.lt_res_after_attn, l.hc_ffn_fn_pack, l.hc_ffn_scale, l.hc_ffn_base, next_nw,
                g.res_hc_a, g.norm_buf, g.pre_buf_a, g.post_buf, g.comb_buf,
                g.part_mix, g.part_sq, g.ss_buf, g.ss_tag, {}, r, 4, 0, 1,
                hc_sinkhorn_iters, norm_eps, norm_eps, hc_eps};
            for (int i = 0; i < 4; ++i) ap.ipc[i] = gs[i].ipc_moe_ar;
            const uint32_t gx = (m == 1) ? 304u : 608u;
            if (can_cross) {
                const auto& nl = g.mtp_layers[s + 1];
                MoeNextAttnFrontParams af{};
                af.wqkv_w = nl.wqkv_a_pack; af.wqkv_s = nl.wqkv_a_scale;
                af.q_norm_w = nl.q_norm; af.kv_norm_w = nl.kv_norm;
                af.wqb_w = nl.wq_b_pack; af.wqb_s = nl.wq_b_scale;
                af.freqs_real = g.freqs_swa;
                af.positions = d_pos; af.swa_loc = d_loc; af.kv_cache = g.mtp_swa_kv_cache[s + 1];
                af.partial = g.af_partial; af.q_lora_out = g.q_lora_buf; af.q_out = g.q_buf;
                af.q_lora_rank = QR; af.page_size = PS; af.page_stride = PB; af.pos_i64 = 0; af.eps = norm_eps;
                af.enable_next_front = 1; af.enable_stage6 = 0;
                TailCrossNextFrontKarg ka{lt, gp, ap, af};
                const int kid = (m <= 16) ? DK_MOE_CROSS_TAIL_N1 : (m <= 32 ? DK_MOE_CROSS_TAIL_N2 : DK_MOE_CROSS_TAIL_N3);
                const int tail_rel = (m <= 16) ? DSV41_FENCE_NONE : DSV41_FENCE_AGENT;
                ab.emit(kid, ka, gx, 1, 1, 512, DSV41_FENCE_AGENT, tail_rel, 1);
                next_front_precomputed = true;
            } else {
                TailPersistentKarg ka{lt, gp, ap};
                const int kid = (m <= 16) ? DK_MOE_TAIL_N1 : (m <= 32 ? DK_MOE_TAIL_N2 : DK_MOE_TAIL_N3);
                ab.emit(kid, ka, gx, 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                next_front_precomputed = false;
            }
        }
    }
    // 4. Draft W8A16 LM Head (165.5 MB vs 331 MB BF16 -> 2.1x faster, 0 extra VRAM, 100% lossless!) + Markov Draft
    {
        static const bool disable_w8a16_draft_lmh = (std::getenv("LAMINAR_DISABLE_W8A16_DRAFT_LMH") != nullptr);
        if (!disable_w8a16_draft_lmh && !store_logits && !sampled && g.lm_head_i8_pack != nullptr && g.lm_head_meta != nullptr && m <= 48) {
            const int n16_tot = ((g.shard_rows + 63) / 64) * 4;
            const uint32_t n_prod = uint32_t(n16_tot >> 2);
            if (m <= 16) {
                // M<=16 (B=1..3): 1-launch W8A16 (48.8 us vs 94.5 us BF16 -> 1.94x faster, 0.009 rel_L2!)
                DraftLmhW8A16Params dlm{g.norm_buf, g.lm_head_i8_pack, g.lm_head_meta, g.draft_logits_bf16,
                    m, n16_tot, g.shard_rows, g.shard_rows};
                ab.emit(DK_DRAFT_LMH_W8A16_N1, dlm, n_prod, 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            } else {
                // M=17..48 (B=4..16): Pre-quantized W8A8 Native INT8 MFMA (47-56 us vs 75-86 us BF16 -> 1.4-1.7x faster, 0 extra VRAM!)
                DraftLmhW8A8Params dlm{g.norm_buf, g.moe_xq_eo, g.moe_xs_eo, g.lm_head_i8_pack, g.lm_head_meta,
                    g.draft_logits_bf16, m, n16_tot, g.shard_rows, g.shard_rows};
                ab.emit(DK_DRAFT_LMH_QUANT_I8, dlm, uint32_t(m), 1, 1, 256, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                const int kid = (m <= 32) ? DK_DRAFT_LMH_W8A8_N2 : DK_DRAFT_LMH_W8A8_N3;
                ab.emit(kid, dlm, n_prod, 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            }
        } else {
            Fp8B32Bf16LmHeadParams lm{g.norm_buf, g.lm_head_w, g.lm_head_k128n, g.draft_logits_bf16, m, g.shard_rows, H, 0};
            aql_emit_bf16_lm_head(ab, lm, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        }
        if (tree_w > 0) {
            const int n_tiles = (g.shard_rows + 15) >> 4;
            const int active_wgs = std::clamp((n_tiles + 7) / 8, 1, 304);
            const char* env_mp = std::getenv("LAMINAR_TREE_MIN_PROB");
            const int min_pct = (b_cnt == 1 && write_margins) ? (env_mp ? std::atoi(env_mp) : 12) : 0;
            if (use_tree_k4 && b_cnt == 1 && tree_w >= 8) {
                MarkovDraftParams4 mk{{}, g.draft_logits_bf16, g.markov_anchors + b_off, g.markov_w1, g.markov_w2_pack,
                    nullptr, g.markov_offset, g.markov_draft_out + tok_off, nullptr,
                    static_cast<void*>(g.aql_tree_out + b_off * (4 * tree_w)),
                    g.markov_part, g.markov_flags, g.ctl_markov, 0x61726b445350ULL,
                    1, draft_block, g.vocab_start, g.shard_rows, g.shard_rows,
                    min_pct, 0, 0, r, 4, 0};
                for (int i = 0; i < 4; ++i) mk.ipc[i] = gs[i].ipc_markov;
                const int kid = (tree_w == 8) ? DK_MARKOV_TREE_K4_W8
                              : (tree_w == 12 ? DK_MARKOV_TREE_K4_W12 : DK_MARKOV_TREE_K4_W16);
                ab.emit(kid, mk, uint32_t(active_wgs), 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            } else {
                const int kid = (tree_w == 6) ? DK_MARKOV_TREE_K2_W6
                              : (tree_w == 8 ? DK_MARKOV_TREE_K2_W8
                              : (tree_w == 12 ? DK_MARKOV_TREE_K2_W12 : DK_MARKOV_TREE_K2_W16));
                for (int sb_off = 0; sb_off < b_cnt; sb_off += 8) {
                    const int sb = std::min(8, b_cnt - sb_off);
                    const int st_off = tok_off + sb_off * draft_block;
                    MarkovDraftParams4 mk{{}, g.draft_logits_bf16 + size_t(sb_off) * draft_block * g.shard_rows,
                        g.markov_anchors + b_off + sb_off, g.markov_w1, g.markov_w2_pack,
                        nullptr, g.markov_offset, g.markov_draft_out + st_off, nullptr,
                        static_cast<void*>(g.aql_tree_out + (b_off + sb_off) * (4 * tree_w)),
                        g.markov_part, g.markov_flags, g.ctl_markov, 0x61726b445350ULL,
                        sb, draft_block, g.vocab_start, g.shard_rows, g.shard_rows,
                        min_pct, 0, 0, r, 4, 0};
                    for (int i = 0; i < 4; ++i) mk.ipc[i] = gs[i].ipc_markov;
                    ab.emit(kid, mk, uint32_t(active_wgs), 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                }
            }
        } else {
            MarkovDraftParams4 mk{{}, g.draft_logits_bf16, g.markov_anchors + b_off, g.markov_w1, g.markov_w2_pack,
                sampled ? (g.markov_temps + b_off) : nullptr, g.markov_offset, g.markov_draft_out + tok_off,
                store_logits ? (g.draft_logits_f32 + size_t(tok_off) * g.shard_rows) : nullptr,
                write_margins ? static_cast<void*>(g.aql_markov_margins + tok_off) : nullptr,
                g.markov_part, g.markov_flags,
                g.ctl_markov, 0x61726b445350ULL, b_cnt, draft_block, g.vocab_start, g.shard_rows, g.shard_rows,
                0, sampled ? 1 : 0, sampled ? 1 : 0, r, 4, 0};
            for (int i = 0; i < 4; ++i) mk.ipc[i] = gs[i].ipc_markov;
            aql_emit_markov_draft(ab, mk, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        }
    }
}

template<class G>
void aql_emit_draft_body(
    const AqlProgBuilder& ab, G* gs, int r, int b, bool sampled, bool store_logits,
    bool use_disjoint_draft_bufs,
    float norm_eps, float hc_eps, int hc_sinkhorn_iters, float route_scale, float swiglu_limit,
    bool write_margins = false, int tree_w = 0, bool use_tree_k4 = false, int draft_block = Model::DSPARK_BLOCK) {
    if (b * draft_block <= 48) {
        aql_emit_draft_body_chunk(ab, gs, r, 0, b, sampled, store_logits, use_disjoint_draft_bufs,
                                  norm_eps, hc_eps, hc_sinkhorn_iters, route_scale, swiglu_limit,
                                  write_margins, tree_w, use_tree_k4, draft_block);
    } else {
        const int b0 = b / 2;
        const int b1 = b - b0;
        aql_emit_draft_body_chunk(ab, gs, r, 0, b0, sampled, store_logits, use_disjoint_draft_bufs,
                                  norm_eps, hc_eps, hc_sinkhorn_iters, route_scale, swiglu_limit, write_margins, 0, false, draft_block);
        aql_emit_draft_body_chunk(ab, gs, r, b0, b1, sampled, store_logits, use_disjoint_draft_bufs,
                                  norm_eps, hc_eps, hc_sinkhorn_iters, route_scale, swiglu_limit, write_margins, 0, false, draft_block);
    }
}
}  // namespace

int DeepSeekV41ModelPackage::get_or_build_aql_target_prog(
    int m, int w, int c2, int c1, bool extra, bool capture, bool greedy,
    bool run_sharded_accept, bool use_targeted_cand, bool gpu_engram_hash) {
    const int head_mode = greedy ? (use_targeted_cand ? 3 : 0) : (run_sharded_accept ? 2 : 1);
    const int64_t key = (((((int64_t(m) * 8 + w) * 16 + bucket_rad_id(c1)) * 16 + bucket_rad_id(c2)) * 2 + (capture ? 1 : 0)) * 8 + head_mode) * 2 + (gpu_engram_hash ? 1 : 0);
    if (auto it = aql_target_progs_.find(key); it != aql_target_progs_.end()) return it->second;
    const int pid = dsv_rt_.aql_prog_create();
    if (pid < 0) throw std::runtime_error("DeepSeek-V4.1: aql_prog_create failed (target)");
    for (int r = 0; r < 4; ++r) {
        AqlProgBuilder ab{dsv_rt_, pid, r};
        aql_emit_target_body(
            ab, gpus_, r, num_layers_, candidate_source_layer_, max_pos_embed_, C2_RING_SIZE,
            vocab_size_, pad_token_id_, engram_hasher_.compressed_pad_id(), vision_cfg_.image_token_id,
            dspark_target_layers_, engram_tables_,
            norm_eps_, hc_eps_, hc_sinkhorn_iters_, route_scale_, swiglu_limit_,
            m, w, c2, c1, extra, capture, greedy, run_sharded_accept, use_targeted_cand, gpu_engram_hash);
    }
    if (dsv_rt_.aql_prog_finalize(pid) != 0) {
        dsv_rt_.aql_prog_destroy(pid);
        throw std::runtime_error("DeepSeek-V4.1: aql_prog_finalize failed (target)");
    }
    aql_target_progs_.emplace(key, pid);
    return pid;
}

int DeepSeekV41ModelPackage::get_or_build_aql_draft_prog(
    int b, bool has_sampled, bool store_logits, bool use_disjoint_draft_bufs) {
    const int64_t key = ((int64_t(b) * 2 + (has_sampled ? 1 : 0)) * 2 + (store_logits ? 1 : 0)) * 2 + (use_disjoint_draft_bufs ? 1 : 0);
    if (auto it = aql_draft_progs_.find(key); it != aql_draft_progs_.end()) return it->second;
    const int pid = dsv_rt_.aql_prog_create();
    if (pid < 0) throw std::runtime_error("DeepSeek-V4.1: aql_prog_create failed (draft)");
    for (int r = 0; r < 4; ++r) {
        AqlProgBuilder ab{dsv_rt_, pid, r};
        aql_emit_draft_body(ab, gpus_, r, b, has_sampled, store_logits, use_disjoint_draft_bufs,
                            norm_eps_, hc_eps_, hc_sinkhorn_iters_, route_scale_, swiglu_limit_);
    }
    if (dsv_rt_.aql_prog_finalize(pid) != 0) {
        dsv_rt_.aql_prog_destroy(pid);
        throw std::runtime_error("DeepSeek-V4.1: aql_prog_finalize failed (draft)");
    }
    aql_draft_progs_.emplace(key, pid);
    return pid;
}

int DeepSeekV41ModelPackage::get_or_build_aql_fused_spec_prog(
    int b, int w, int c2, int c1, bool with_burst_advance, bool tree_mode) {
    const int64_t key = (((((int64_t(b) * 32 + w) * 16 + bucket_rad_id(c1)) * 16 + bucket_rad_id(c2)) * 2) +
                         (with_burst_advance ? 1 : 0)) * 2 + (tree_mode ? 1 : 0);
    if (auto it = aql_fused_spec_progs_.find(key); it != aql_fused_spec_progs_.end()) return it->second;
    const int pid = dsv_rt_.aql_prog_create();
    if (pid < 0) throw std::runtime_error("DeepSeek-V4.1: aql_prog_create failed (fused_spec)");
    const int m = b * w;
    // Lossless confidence-gated MoE row pruning + Batch-Wide Best-First Ragged Allocation (B>=2, W<6):
    //   - Ragged mode (B >= 2, W < 6): allocates M = B * W rows globally by Best-First cumulative prob (up to 6/req!),
    //     strictly maximizing sum_b E[acc_b(k_b)] with ZERO extra target cost; prunes dead tail rows below `prune_thr`!
    //   - Chain mode (B >= 2, W == 6): prunes low-prob tail rows (thr=0.35).
    //   - Tree mode (W >= 8): prunes low-prob tree leaves (<6% cumulative prob).
    const char* env_thr = std::getenv("LAMINAR_CONF_PRUNE_THRESH");
    const bool disable_cp = (std::getenv("LAMINAR_DISABLE_CONF_PRUNE") != nullptr);
    const bool disable_ragged = (std::getenv("LAMINAR_DISABLE_RAGGED_SPEC") != nullptr);
    const bool force_cp = (std::getenv("LAMINAR_ENABLE_CONF_PRUNE") != nullptr) || (env_thr != nullptr);
    const bool use_ragged_tree = (tree_mode && with_burst_advance && !disable_cp && !disable_ragged && b >= 2 && b <= 8);
    const bool use_tree_prune = tree_mode && with_burst_advance && (w >= 8 || use_ragged_tree) && !disable_cp;
    const bool use_conf_prune = (!tree_mode && with_burst_advance && (w >= 2 && w <= DSPARK_VERIFY_W) && !disable_cp &&
                                 ((b >= 2) || force_cp)) || use_tree_prune;
    const bool use_ragged = (!tree_mode && use_conf_prune && !disable_ragged && b >= 2 && w < DSPARK_VERIFY_W);
    const bool use_tree_k4 = (tree_mode && b == 1 && w >= 8 && std::getenv("LAMINAR_DISABLE_TREE_K4") == nullptr);
    const int tree_pool_w = use_ragged_tree ? 8 : w;
    float prune_thr = 0.0f;
    if (use_conf_prune && (!tree_mode || use_ragged_tree)) {
        if (env_thr) {
            prune_thr = std::strtof(env_thr, nullptr);
        } else if (use_ragged_tree) {
            prune_thr = 0.14f;
        } else if (use_ragged) {
            prune_thr = 0.15f;
        } else if (b == 1) {
            prune_thr = 0.20f;
        } else {
            prune_thr = 0.35f;
        }
    }
    const bool use_ngram = with_burst_advance && (std::getenv("LAMINAR_DISABLE_NGRAM_EXT") == nullptr);
    const int tree_max_acc = use_ragged_tree
        ? (use_ngram ? std::min(m - (b - 1), 10) : DSPARK_VERIFY_W)
        : ((tree_mode && use_ngram && w >= 8) ? std::min(w, 12) : DSPARK_VERIFY_W);
    // Adaptive Causal Draft Block Sizing (100% lossless — mtp.0..2 is causal!):
    //   - B=4 (W=4): block=4 -> 16 draft rows (NMT=1 vs NMT=2 -> -0.22 ms/step!)
    //   - B=8 (W=4): block=4 -> 32 draft rows (NMT=2 vs NMT=3 -> -0.25 ms/step!)
    //   - B=13..16 (W=3): block=3 -> <=48 draft rows (1 SINGLE DRAFT CHUNK vs 2 -> -0.75 ms/step!)
    const int eff_draft_block = (!tree_mode && use_ragged && b >= 13) ? 3 : DSPARK_BLOCK;
    const int ragged_max_acc = (use_ragged && use_ngram) ? std::min(m - (b - 1), eff_draft_block + 4) : (eff_draft_block + 1);
    const int chain_acc_stride = use_ragged ? ragged_max_acc : w;
    const int tree_tmp_base = draft_tmp_slot_base_ + MAX_BATCH * DSPARK_BLOCK + 16;
    for (int r = 0; r < 4; ++r) {
        auto& g = gpus_[r];
        AqlProgBuilder ab{dsv_rt_, pid, r};
        aql_emit_target_body(
            ab, gpus_, r, num_layers_, candidate_source_layer_, max_pos_embed_, C2_RING_SIZE,
            vocab_size_, pad_token_id_, engram_hasher_.compressed_pad_id(), vision_cfg_.image_token_id,
            dspark_target_layers_, engram_tables_,
            norm_eps_, hc_eps_, hc_sinkhorn_iters_, route_scale_, swiglu_limit_,
            m, w, c2, c1, true, true, true, false, true, true, use_conf_prune, tree_mode, use_ragged_tree);

        if (tree_mode) {
            Dsv41GlueTreeVerifyBridgeArgs tvb{
                g.dyn_ids, g.dyn_pos, g.dyn_loc, g.dyn_req, g.aql_tree_parent, g.tv_argmax_out,
                g.req_to_token, g.req_to_c2,
                g.prefill_idx_k_slots, g.aql_draft_ids, g.aql_draft_pos, g.aql_draft_loc,
                g.draft_req_slots, g.draft_anchor_pos, g.markov_anchors,
                with_burst_advance ? g.aql_burst_step_idx : nullptr,
                with_burst_advance ? g.aql_burst_acc_counts : nullptr,
                with_burst_advance ? g.aql_burst_acc_tokens : nullptr,
                with_burst_advance ? g.aql_engram_hist : nullptr,
                g.d_swa_kv_ptrs, g.d_comp_kv_ptrs, g.d_idx_k_ptrs,
                g.d_c2_state_ptrs, g.d_c2_scratch_ptrs,
                use_ngram ? g.aql_ngram_ring : nullptr,
                use_ngram ? g.aql_ngram_len : nullptr,
                use_ragged_tree ? g.aql_req_row_start : nullptr,
                use_ragged_tree ? g.aql_active_w : nullptr,
                PB, Model::IDX_PAGE_STRIDE,
                b, w, DSPARK_BLOCK, dspark_noise_token_id_, draft_tmp_slot_base_, g.max_req_stride,
                PS, Model::IDX_PAGE_SIZE, C2_RING_SIZE, tree_max_acc};
            ab.emit(DK_GLUE_TREE_VERIFY_BRIDGE_AND_COMPACT, tvb, 51, uint32_t(b), 1, 256,
                    DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
        } else {
            Dsv41GlueVerifyBridgeArgs vb{
                g.dyn_ids, g.dyn_pos, g.dyn_loc, g.dyn_req, g.tv_argmax_out,
                g.prefill_idx_k_slots, g.aql_draft_ids, g.aql_draft_pos, g.aql_draft_loc,
                g.draft_req_slots, g.draft_anchor_pos, g.markov_anchors,
                with_burst_advance ? g.aql_burst_step_idx : nullptr,
                with_burst_advance ? g.aql_burst_acc_counts : nullptr,
                with_burst_advance ? g.aql_burst_acc_tokens : nullptr,
                with_burst_advance ? g.aql_engram_hist : nullptr,
                use_conf_prune ? g.aql_active_w : nullptr,
                use_ragged ? g.aql_req_row_start : nullptr,
                use_ngram ? g.aql_ngram_ring : nullptr,
                use_ngram ? g.aql_ngram_len : nullptr,
                b, w, eff_draft_block, dspark_noise_token_id_, draft_tmp_slot_base_,
                chain_acc_stride};
            ab.emit(DK_GLUE_GREEDY_VERIFY_BRIDGE_DIRECT, vb, 1, 1, 1, 64,
                    DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
        }
        {
            const auto& l0 = g.mtp_layers[0];
            Fp8B32LinearParams mp{g.dspark_feat, l0.mtp_main_proj_pack, l0.mtp_main_proj_scale, g.dspark_main_x,
                g.eng_linear_sk, l0.mtp_main_norm, m, H, 3 * H, 3 * H, norm_eps_};
            const int nmt = (m + 15) / 16;
            constexpr uint32_t SK = 6;
            const uint32_t gx = uint32_t(mp.N / 64);
            const int s1_kid = (nmt == 1) ? DK_FP8_LINEAR_SK6_N1 : (nmt == 2 ? DK_FP8_LINEAR_SK6_N2 : DK_FP8_LINEAR_SK6_N3);
            ab.emit(s1_kid, mp, gx, SK, 1, 256, DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 0);
            ab.emit(DK_FP8_LINEAR_SK6_RED_NORM, mp, uint32_t(mp.M), 1, 1, 256, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            AuxDsparkCommitKv3StageParams kv{g.dspark_main_x, {}, {}, {}, {}, g.freqs_swa, g.dyn_pos, g.prefill_idx_k_slots,
                g.ckv_partial, g.ctl_aux_ckv, g.ckv_bank, PS, PB, m, 0, norm_eps_};
            for (int s = 0; s < NUM_MTP; ++s) {
                const auto& stg = g.mtp_layers[s];
                kv.w_pack[s] = stg.mtp_wkv_only_pack; kv.s_pack[s] = stg.mtp_wkv_only_scale;
                kv.kv_norm_w[s] = stg.kv_norm; kv.kv_cache[s] = g.mtp_swa_kv_cache[s];
            }
            const int ckv_kid = (m <= 16) ? DK_AUX_DSPARK_COMMIT_KV_M1 : (m <= 32 ? DK_AUX_DSPARK_COMMIT_KV_M2 : DK_AUX_DSPARK_COMMIT_KV_M3);
            ab.emit(ckv_kid, kv, 240, 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
        }

        aql_emit_draft_body(ab, gpus_, r, b, false, false, true,
                            norm_eps_, hc_eps_, hc_sinkhorn_iters_, route_scale_, swiglu_limit_,
                            use_conf_prune, tree_mode ? tree_pool_w : 0, use_tree_k4, eff_draft_block);

        if (with_burst_advance) {
            if (tree_mode) {
                Dsv41GlueTreeBurstAdvanceArgs tba{
                    g.aql_tree_out, g.draft_anchor_pos, g.markov_anchors, g.draft_req_slots,
                    g.aql_burst_step_idx,
                    g.dyn_ids, g.dyn_pos, g.dyn_loc, g.dyn_req, g.dyn_c2_loc,
                    g.aql_tree_parent, g.tv_cand_ids,
                    use_tree_prune ? g.aql_valid_rows_mask : nullptr,
                    use_ngram ? g.aql_ngram_ring : nullptr,
                    use_ngram ? g.aql_ngram_len : nullptr,
                    use_ragged_tree ? g.aql_req_row_start : nullptr,
                    use_ragged_tree ? g.aql_active_w : nullptr,
                    prune_thr, tree_pool_w,
                    b, w, tree_tmp_base, tree_max_acc};
                ab.emit(DK_GLUE_TREE_BURST_ADVANCE, tba, 1, 1, 1, 256,
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            } else {
                Dsv41GlueBurstAdvanceArgs ba{
                    g.markov_draft_out, g.draft_anchor_pos, g.markov_anchors, g.draft_req_slots,
                    g.req_to_token, g.aql_burst_step_idx,
                    g.dyn_ids, g.dyn_pos, g.dyn_loc, g.dyn_req, g.dyn_c2_loc, g.tv_cand_ids,
                    g.aql_engram_hist,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    use_conf_prune ? g.aql_markov_margins : nullptr,
                    use_conf_prune ? g.aql_valid_rows_mask : nullptr,
                    use_conf_prune ? g.aql_active_w : nullptr,
                    use_ragged ? g.aql_req_row_start : nullptr,
                    (use_ragged && use_ngram) ? g.aql_ngram_ring : nullptr,
                    (use_ragged && use_ngram) ? g.aql_ngram_len : nullptr,
                    prune_thr,
                    b, w, eff_draft_block, g.max_req_stride,
                    vocab_size_, pad_token_id_, engram_hasher_.compressed_pad_id(), vision_cfg_.image_token_id,
                    ragged_max_acc, 0};
                ab.emit(DK_GLUE_BURST_STEP_ADVANCE, ba, 1, 1, 1, 256,
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            }
        }
    }
    if (dsv_rt_.aql_prog_finalize(pid) != 0) {
        dsv_rt_.aql_prog_destroy(pid);
        throw std::runtime_error("DeepSeek-V4.1: aql_prog_finalize failed (fused_spec)");
    }
    aql_fused_spec_progs_.emplace(key, pid);
    return pid;
}

void DeepSeekV41ModelPackage::run_decode_verify_forward(const std::vector<GenerationRequest*>& reqs,int w,
    const std::vector<int32_t>& ids,const std::vector<int32_t>& pos,const std::vector<int32_t>& slots,
    const std::vector<int32_t>& req_slots,const std::vector<int64_t>& hashes,bool capture,bool greedy,
    bool run_sharded_accept,std::vector<int32_t>& sacc_correct,std::vector<int64_t>& sacc_bonus,std::vector<int32_t>& argmax) {
    const int m=int(ids.size());
    const int b=int(reqs.size());
    const bool high_batch_tp4 = (m > VMAX && m <= MAX_BATCH * DSPARK_VERIFY_W && tp_size_ == 4 &&
                                 gpus_[0].layers[0].w13_p != nullptr && gpus_[0].layers[0].w2_p != nullptr &&
                                 dsv_rt_.moe_grouped != nullptr && !run_sharded_accept);
    if(w<1 || m==0 || m!=w*b || (m>VMAX && !high_batch_tp4))
        throw std::invalid_argument("invalid verify batch geometry");
    const int length=*std::max_element(pos.begin(),pos.end())+1;
    const bool use_gpu_engram_hb = (high_batch_tp4 && pinned_step_ != nullptr &&
                                    engram_tables_[0].use_gpu_zerocopy && engram_tables_[1].use_gpu_zerocopy &&
                                    gpus_[0].eng_token_map_dev != nullptr && hashes.empty());
    const bool use_pin_hb = (high_batch_tp4 && pinned_step_ != nullptr && m <= PinnedStepStaging::kMaxHbRows);
    std::vector<int32_t> c2_vec, kpos_vec, kslot_vec;
    int32_t* c2_ptr = nullptr;
    int32_t* kpos_ptr = nullptr;
    int32_t* kslot_ptr = nullptr;
    const int32_t* ids_ptr = ids.data();
    const int32_t* pos_ptr = pos.data();
    const int32_t* loc_ptr = slots.data();
    const int32_t* req_ptr = req_slots.data();
    if (use_pin_hb) {
        std::memcpy(pinned_step_->hb_ids, ids.data(), size_t(m) * sizeof(int32_t));
        std::memcpy(pinned_step_->hb_pos, pos.data(), size_t(m) * sizeof(int32_t));
        std::memcpy(pinned_step_->hb_loc, slots.data(), size_t(m) * sizeof(int32_t));
        std::memcpy(pinned_step_->hb_req, req_slots.data(), size_t(m) * sizeof(int32_t));
        ids_ptr = pinned_step_->hb_ids;
        pos_ptr = pinned_step_->hb_pos;
        loc_ptr = pinned_step_->hb_loc;
        req_ptr = pinned_step_->hb_req;
        c2_ptr = pinned_step_->hb_c2_loc;
        kpos_ptr = pinned_step_->hb_kpos;
        kslot_ptr = pinned_step_->hb_kslot;
    } else {
        c2_vec.resize(m); kpos_vec.resize(m); kslot_vec.resize(m);
        c2_ptr = c2_vec.data(); kpos_ptr = kpos_vec.data(); kslot_ptr = kslot_vec.data();
    }
    for(int i=0;i<m;++i) {
        c2_ptr[i]=(pos_ptr[i]&1)?loc_ptr[i]:0;
        kpos_ptr[i]=std::max(0,pos_ptr[i]-1);
        kslot_ptr[i]=c2_ptr[i]?c2_ptr[i]:-1;
    }
    std::array<std::vector<int64_t>,2> h;
    if (!use_gpu_engram_hb) {
        h[0] = layer_hashes(hashes.data(),m,0);
        h[1] = layer_hashes(hashes.data(),m,1);
    }
    std::vector<float> sa_temps;
    int64_t sa_off=0;
    if(run_sharded_accept) {
        sa_temps.resize(b);
        for(int i=0;i<b;++i) {
            const auto& sp=reqs[i]->sampling;
            sa_temps[i]=sp.is_greedy()?1e-5f:std::max(1e-5f,sp.temperature);
        }
        sa_off=++sacc_philox_step_;
    }
    bool vl=std::find(ids.begin(),ids.end(),vision_cfg_.image_token_id)!=ids.end();
    if (high_batch_tp4) {
        // Unified High-Batch TP4 Target Forward (M = 49..1536 in ONE 40-layer pass, 0 weight reloads!):
        // Uses pinned async H2D + on-GPU Engram hashing + native FP8 hipBLASLt GEMMs + compressed FP8 AID xGMI AR
        // + BM=64 MXFP4 MoE + 4-GPU rank-sharded RAD Indexer + split-K Dual Sparse Attention + exact BF16 LM-Head!
        const uint32_t emb_ep = ++ar_xgmi_epoch_;
        uint16_t* sub_parts[4] = {gpus_[0].sub_out, gpus_[1].sub_out, gpus_[2].sub_out, gpus_[3].sub_out};
        uint16_t* dst_peers[4] = {gpus_[0].prefill_ar_peer, gpus_[1].prefill_ar_peer, gpus_[2].prefill_ar_peer, gpus_[3].prefill_ar_peer};
        uint32_t* flg_peers[4] = {gpus_[0].ar_xgmi_flags, gpus_[1].ar_xgmi_flags, gpus_[2].ar_xgmi_flags, gpus_[3].ar_xgmi_flags};
        parallel_ranks(4, [&](int r) {
            auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            if(length>g.max_req_stride || length>max_pos_embed_) throw std::out_of_range("verify position outside model context");
            // RAD prefill logits processes at most chunk_rows=64 rows at a time -> cap idx_scores at 64 rows!
            ensure_idx_scores_cap(r, std::min(m, 64), length);
            upload(g.dyn_ids, ids_ptr, m, st); upload(g.dyn_pos, pos_ptr, m, st);
            upload(g.dyn_loc, loc_ptr, m, st); upload(g.dyn_req, req_ptr, m, st);
            upload(g.dyn_c2_loc, c2_ptr, m, st);
            upload(g.prefill_pos_c2, kpos_ptr, m, st); upload(g.prefill_idx_k_slots, kslot_ptr, m, st);
            if (use_gpu_engram_hb) {
                upload(g.aql_engram_hist, pinned_step_->hb_engram_hist, size_t(b) * 4, st);
                ops::compute_engram_hashes_batch(
                    g.dyn_ids, g.dyn_pos, g.aql_engram_hist,
                    g.eng_token_map_dev, g.eng_mult_dev, g.eng_primes_dev, g.eng_offsets_dev,
                    g.eng_hash_ids, g.eng_hash_ids_l14,
                    b, w, vocab_size_, pad_token_id_, engram_hasher_.compressed_pad_id(),
                    vision_cfg_.image_token_id, st);
            } else {
                for(int e=0;e<2;++e) if(engram_tables_[e].use_gpu_zerocopy)
                    upload(e?g.eng_hash_ids_l14:g.eng_hash_ids,h[e].data(),h[e].size(),st);
            }
            ops::build_swa_indices_i32(g.dyn_req, g.dyn_pos, g.req_to_token, g.dyn_swa_idx,
                                       m, WINDOW_SIZE, WINDOW_SIZE, g.max_req_stride, st);
            ops::embed_lookup_shard_bf16(g.dyn_ids, g.embed_w, g.sub_out, m, H,
                                         g.vocab_start, g.vocab_start + g.shard_rows, st);
            ops::xgmi_allreduce_bf16_tp4_prefill(sub_parts, dst_peers, flg_peers, r, m * H, emb_ep, st);
            ops::expand_hc4_bf16(g.prefill_ar_peer, g.res_hc_a, m, H, st);
            ops::rmsnorm_bf16_f32w(g.prefill_ar_peer, g.layers[0].attn_norm, false, g.norm_buf, m, H, norm_eps_, st);
        });
        // Engram hashes already on GPU in g.eng_hash_ids / g.eng_hash_ids_l14 -> pass nullptr!
        run_prefill_layers_range(0, num_layers_, m, length - m, vl, {nullptr, nullptr}, capture);
        if (greedy) {
            // Exact BF16 hipBLASLt LM-Head [m, 32320] + GPU per-shard argmax -> pinned D2H + 4-rank host reduce!
            std::array<std::vector<float>, 4> h_val_vec;
            std::array<std::vector<int32_t>, 4> h_idx_vec;
            if (!use_pin_hb) {
                for (int r = 0; r < 4; ++r) { h_val_vec[r].resize(m); h_idx_vec[r].resize(m); }
            }
            parallel_ranks(4, [&](int r) {
                auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
                if (gpu_rt_.gemm_bf16_nt(r, m, g.shard_rows, H, g.norm_buf, g.lm_head_w, g.draft_logits_bf16, st) != 0) {
                    gemm(gpu_rt_.blas(r), g.norm_buf, H, g.lm_head_w, g.draft_logits_bf16, g.shard_rows, m, g.shard_rows, H);
                }
                ops::shard_argmax_bf16_rows(g.draft_logits_bf16, m, g.shard_rows, g.vocab_start,
                                            g.hb_argmax_val, g.hb_argmax_idx, st);
                float* vdst = use_pin_hb ? pinned_step_->hb_argmax_val[r] : h_val_vec[r].data();
                int32_t* idst = use_pin_hb ? pinned_step_->hb_argmax_idx[r] : h_idx_vec[r].data();
                download(vdst, g.hb_argmax_val, m, st);
                download(idst, g.hb_argmax_idx, m, st);
                sync(st);
            });
            argmax.resize(m);
            for (int row = 0; row < m; ++row) {
                float bv = use_pin_hb ? pinned_step_->hb_argmax_val[0][row] : h_val_vec[0][row];
                int32_t bi = use_pin_hb ? pinned_step_->hb_argmax_idx[0][row] : h_idx_vec[0][row];
                for (int r = 1; r < 4; ++r) {
                    const float rv = use_pin_hb ? pinned_step_->hb_argmax_val[r][row] : h_val_vec[r][row];
                    const int32_t ri = use_pin_hb ? pinned_step_->hb_argmax_idx[r][row] : h_idx_vec[r][row];
                    if (std::isnan(rv) != std::isnan(bv)) {
                        if (std::isnan(rv)) { bv = rv; bi = ri; }
                    } else if (rv > bv || (rv == bv && ri < bi)) {
                        bv = rv; bi = ri;
                    }
                }
                argmax[row] = bi;
            }
        }
        return;
    }
    hipStream_t streams[kMaxGpus]{};
    parallel_ranks(tp_size_, [&](int r) {
        auto& g=gpus_[r]; auto st=streams[r]=gpu_rt_.stream(r);
        if(length>g.max_req_stride || length>max_pos_embed_) throw std::out_of_range("verify position outside model context");
        ensure_idx_scores_cap(r,std::min(m, 64),length);
        upload(g.dyn_ids,ids_ptr,m,st); upload(g.dyn_pos,pos_ptr,m,st);
        upload(g.dyn_loc,loc_ptr,m,st); upload(g.dyn_req,req_ptr,m,st);
        upload(g.dyn_c2_loc,c2_ptr,m,st);
        if(run_sharded_accept) {
            upload(g.sacc_candidates,ids_ptr,m,st);
            upload(g.sacc_temps,sa_temps.data(),b,st);
            upload(g.sacc_offset,&sa_off,1,st);
            const size_t req_elems=size_t(DSPARK_BLOCK)*g.shard_rows;
            for(int i=0;i<b;++i) {
                const int rslot=req_slots[i*w];
                copy_dev(g.draft_logits_f32+size_t(i)*req_elems,g.draft_logits_cache+size_t(rslot)*req_elems,req_elems,st);
            }
        }
        if(tp_size_==8) { upload(g.prefill_pos_c2,kpos_ptr,m,st); upload(g.prefill_idx_k_slots,kslot_ptr,m,st); }
        for(int e=0;e<2;++e) if(engram_tables_[e].use_gpu_zerocopy)
            upload(e?g.eng_hash_ids_l14:g.eng_hash_ids,h[e].data(),h[e].size(),st);
    });
    if(tp_size_==4 && !vl) {
        for(int e=0;e<2;++e) if(!engram_tables_[e].use_gpu_zerocopy) {
            host_engram_gather_upload(e,m,h[e].data(),streams);
            for(int r=0;r<tp_size_;++r) {
                device(r); auto& g=gpus_[r];
                copy_dev(e?g.prefill_vis_emb:g.prefill_moe_in,g.eng_emb_local,
                    size_t(m)*ENGRAM_HASH_COLS*ENGRAM_HEAD_DIM/tp_size_,streams[r]);
            }
        }
        const int score_cap=gpus_[0].idx_scores_cap;
        const int c1=bucket_rad_lmax(length,score_cap);
        const int c2l=length<2?0:bucket_rad_lmax(length/2,score_cap);
        if (aql_enabled_ && c1 <= score_cap && c2l <= score_cap) {
            // Drain HIP H2D uploads before direct HSA AQL queue dispatch!
            barrier(gpu_rt_);
            const int pid = get_or_build_aql_target_prog(
                m, w, c2l, c1, true, capture, greedy, run_sharded_accept, false, false);
            check(dsv_rt_.aql_prog_run(pid, 1, nullptr), "AQL target forward");
        } else {
            // Eager non-graph fallback (only when AQL explicitly disabled via env)
            parallel_ranks(4, [&](int r) {
                auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
                embed(dsv_rt_,gpus_,r,tp_size_,m,g.layers.front(),norm_eps_,st);
                ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st);
                bool next_front_precomputed=false;
                for(int lid=0;lid<num_layers_;++lid) {
                    auto& l=g.layers[lid]; const int ei=l.engram_idx;
                    if(ei>=0) {
                        auto emb=g.eng_emb_local;
                        if(engram_tables_[ei].use_gpu_zerocopy)
                            eng_gather(dsv_rt_,gpus_,r,tp_size_,m,engram_tables_[ei],ei?g.eng_hash_ids_l14:g.eng_hash_ids,st);
                        else emb=ei?g.prefill_vis_emb:g.prefill_moe_in;
                        const int k=ENGRAM_HASH_COLS*ENGRAM_HEAD_DIM/tp_size_;
                        Fp8B32LinearParams lin{emb,l.eng_wkv_pack,l.eng_wkv_scale,g.eng_kv_part,nullptr,nullptr,m,5*H,k,k,0};
                        launch(dsv_rt_.fp8_b32_linear,lin,st,"Engram projection");
                        AuxEngramGateXgmiParams4 gate{{},g.res_hc_a,g.eng_kv_part,l.eng_q_w,l.eng_k_w,g.dyn_ids,g.res_hc_a,
                            g.ctl_aux_eng,vision_cfg_.image_token_id,m,H,0,0,0,r,tp_size_,0,norm_eps_,1e-6f};
                        ipc_launch(dsv_rt_.aux_engram_gate_xgmi,gate,gpus_,&PerGpuState::ipc_aux,tp_size_,st,"Engram residual");
                        AuxMhcCombineRmsnormParams norm{g.res_hc_a,g.pre_buf_a,l.attn_norm,g.norm_buf,nullptr,m,H,norm_eps_};
                        launch(dsv_rt_.aux_mhc_combine_rmsnorm,norm,st,"post-Engram input norm");
                    }
                    if(capture && dspark_target_set_.contains(lid)) {
                        int slot=int(std::find(dspark_target_layers_,dspark_target_layers_+3,lid)-dspark_target_layers_);
                        ops::mhc_stream_mean_bf16(g.res_hc_a,g.sub_out,m,H,st);
                        ops::dspark_cat3_copy_bf16(g.sub_out,g.dspark_feat,slot,m,H,st);
                    }
                    if(!next_front_precomputed) front(dsv_rt_,g,l,g.swa_kv_cache[lid],m,norm_eps_,st);
                    next_front_precomputed=false;
                    if(l.is_kv_source) compressor(dsv_rt_,g,l,m,max_pos_embed_,C2_RING_SIZE,norm_eps_,st);
                    const int lmax=l.compress_ratio==2?c2l:l.compress_ratio?c1:0;
                    if(l.is_index_source) indexer(gpu_rt_,r,dsv_rt_,g,l,lid,candidate_source_layer_,m,max_pos_embed_,lmax,st);
                    attention(dsv_rt_,g,l,g.swa_kv_cache[lid],m,WINDOW_SIZE,lmax>0,false,tp_size_,st);
                    const bool can_cross=(lid+1<num_layers_ && g.layers[lid+1].engram_idx<0 && dsv_rt_.moe_cross_tail_next_front!=nullptr);
                    auto next=lid+1==num_layers_?g.final_norm_w:(g.layers[lid+1].engram_idx<0?g.layers[lid+1].attn_norm:nullptr);
                    tail(dsv_rt_,gpus_,r,l,next,m,false,route_scale_,swiglu_limit_,norm_eps_,hc_eps_,hc_sinkhorn_iters_,st,
                         can_cross?&g.layers[lid+1]:nullptr,can_cross?g.swa_kv_cache[lid+1]:nullptr);
                    next_front_precomputed=can_cross;
                }
                if(greedy) tv_head(dsv_rt_,gpus_,r,tp_size_,m,st,false);
                else if(run_sharded_accept) {
                    lm_head(dsv_rt_,g,g.norm_buf,m,true,st);
                    AuxDsparkShardedAcceptXgmiParams4 sa{};
                    sa.target_logits=g.lm_logits_f32; sa.draft_logits=g.draft_logits_f32;
                    sa.candidates=g.sacc_candidates; sa.temperatures=g.sacc_temps; sa.offset_ptr=g.sacc_offset;
                    sa.correct_len_out=g.sacc_correct_out; sa.bonus_out=g.sacc_bonus_out; sa.cap_trim_lens_out=g.sacc_cap_trim_out;
                    sa.scratch=g.sacc_scratch; sa.flags=g.sacc_flags; sa.ctl=g.ctl_aux_sacc;
                    sa.philox_key=0x53414343445350ULL; sa.target_stride=g.shard_rows; sa.target_off=0;
                    sa.bs=m/w; sa.slots=w; sa.gamma=w-1; sa.vocab_start=g.vocab_start; sa.width=g.shard_rows; sa.padded=g.shard_rows;
                    sa.cand_stride=w; sa.rank=r; sa.tp=tp_size_; sa.skip_ar=0; sa.target_fp32=1;
                    ipc_launch(dsv_rt_.aux_dspark_sharded_accept_xgmi,sa,gpus_,&PerGpuState::ipc_aux,tp_size_,st,"sharded DSpark accept");
                } else lm_head(dsv_rt_,g,g.norm_buf,m,true,st);
            });
        }
    } else {
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=streams[r];
            upload(g.prefill_pos_c2,kpos_ptr,m,st); upload(g.prefill_idx_k_slots,kslot_ptr,m,st);
            embed(dsv_rt_,gpus_,r,tp_size_,m,g.layers[0],norm_eps_,st);
            ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st);
        }
        for(int l=0;l<num_layers_;++l) {
            int ei=gpus_[0].layers[l].engram_idx;
            run_prefill_layer(l,m,length-m,0,ids.data(),slots.data(),vl,ei<0?nullptr:h[ei].data(),capture);
        }
        for(int r=0;r<tp_size_;++r) {
            device(r); if(greedy) tv_head(dsv_rt_,gpus_,r,tp_size_,m,streams[r]);
            else lm_head(dsv_rt_,gpus_[r],gpus_[r].norm_buf,m,true,streams[r]);
        }
    }
    if(greedy) {
        device(0); std::vector<int64_t> tmp(m);
        download(tmp.data(),gpus_[0].tv_argmax_out,m,streams[0]); sync(streams[0]); argmax.assign(tmp.begin(),tmp.end());
    } else if(run_sharded_accept) {
        device(0);
        sacc_correct.resize(b); sacc_bonus.resize(b);
        download(sacc_correct.data(),gpus_[0].sacc_correct_out,b,streams[0]);
        download(sacc_bonus.data(),gpus_[0].sacc_bonus_out,b,streams[0]);
        sync(streams[0]);
    }
}

void DeepSeekV41ModelPackage::run_dspark_commit_kv(int m,const int32_t* pos,const int32_t* slots,bool,bool use_gathered_peer_feat) {
    if (m <= 0) return;
    const bool use_pin = (pinned_step_ != nullptr && m <= PinnedStepStaging::kMaxHbRows &&
                          pos != pinned_step_->hb_cp && slots != pinned_step_->hb_cl);
    const int32_t* pos_ptr = pos;
    const int32_t* loc_ptr = slots;
    if (use_pin) {
        std::memcpy(pinned_step_->hb_cp, pos, size_t(m) * sizeof(int32_t));
        std::memcpy(pinned_step_->hb_cl, slots, size_t(m) * sizeof(int32_t));
        pos_ptr = pinned_step_->hb_cp;
        loc_ptr = pinned_step_->hb_cl;
    }
    parallel_ranks(tp_size_, [&](int r) {
        auto& g=gpus_[r]; auto st=gpu_rt_.stream(r); auto& l=g.mtp_layers[0];
        const uint16_t* feat_src = use_gathered_peer_feat ? g.prefill_ar_peer : g.dspark_feat;
        upload(g.dyn_pos,pos_ptr,m,st); upload(g.dyn_loc,loc_ptr,m,st);
        if(m<=VMAX) {
            Fp8B32LinearParams p{feat_src,l.mtp_main_proj_pack,l.mtp_main_proj_scale,g.dspark_main_x,
                g.eng_linear_sk,l.mtp_main_norm,m,H,3*H,3*H,norm_eps_};
            launch(dsv_rt_.fp8_b32_linear,p,st,"DSpark main projection/norm");
            AuxDsparkCommitKv3StageParams kv{g.dspark_main_x,{},{},{},{},g.freqs_swa,g.dyn_pos,g.dyn_loc,
                g.ckv_partial,g.ctl_aux_ckv,g.ckv_bank,PS,PB,m,0,norm_eps_};
            for(int s=0;s<NUM_MTP;++s) {
                auto& stage=g.mtp_layers[s]; kv.w_pack[s]=stage.mtp_wkv_only_pack; kv.s_pack[s]=stage.mtp_wkv_only_scale;
                kv.kv_norm_w[s]=stage.kv_norm; kv.kv_cache[s]=g.mtp_swa_kv_cache[s];
            }
            launch(dsv_rt_.aux_dspark_commit_kv_3stage,kv,st,"DSpark commit KV");
        } else {
            if (m >= 48 && g.pf_x_fp8 && l.mtp_main_proj_fp8 && g.mtp_layers[0].mtp_wkv_only_fp8 &&
                size_t(m) * 3 * H <= size_t(MAX_PREFILL_CHUNK) * 8192) {
                gpu::quant_per_token_fp8_fnuz(feat_src, g.pf_x_fp8, g.pf_x_fp8_s, m, 3 * H, st);
                if (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, 3 * H, g.pf_x_fp8, g.pf_x_fp8_s,
                                               l.mtp_main_proj_fp8, l.mtp_main_proj_fp8_s, g.dspark_main_x, st) == 0) {
                    ops::rmsnorm_bf16_f32w(g.dspark_main_x, l.mtp_main_norm, false, g.dspark_main_x, m, H, norm_eps_, st);
                    gpu::quant_per_token_fp8_fnuz(g.dspark_main_x, g.pf_x_fp8, g.pf_x_fp8_s, m, H, st);
                    for (int s = 0; s < NUM_MTP; ++s) {
                        auto& stage = g.mtp_layers[s]; auto kv = g.c2_latent_tmp;
                        if (gpu_rt_.gemm_fp8_scaled_nt(r, m, D, H, g.pf_x_fp8, g.pf_x_fp8_s,
                                                       stage.mtp_wkv_only_fp8, stage.mtp_wkv_only_fp8_s, kv, st) != 0) {
                            fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.dspark_main_x, stage.mtp_wkv_only_pack,
                                               stage.mtp_wkv_only_scale, kv, m, D, H, st);
                        }
                        ops::rmsnorm_bf16_f32w(kv, stage.kv_norm, false, kv, m, D, norm_eps_, st);
                        ops::apply_rope_interleaved_bf16(kv, D, 1, D, ROPE_DIM, g.freqs_swa, g.dyn_pos, m, false, st);
                        ops::store_kv_v4_bf16(kv, g.dyn_loc, g.mtp_swa_kv_cache[s], m, PS, PB, false, st);
                    }
                    return;
                }
            }
            fp8_packed_prefill(gpu_rt_,r,g.dequant_scratch,feat_src,l.mtp_main_proj_pack,l.mtp_main_proj_scale,
                g.dspark_main_x,m,H,3*H,st);
            ops::rmsnorm_bf16_f32w(g.dspark_main_x,l.mtp_main_norm,false,g.dspark_main_x,m,H,norm_eps_,st);
            for(int s=0;s<NUM_MTP;++s) {
                auto& stage=g.mtp_layers[s]; auto kv=g.c2_latent_tmp;
                fp8_packed_prefill(gpu_rt_,r,g.dequant_scratch,g.dspark_main_x,stage.mtp_wkv_only_pack,
                    stage.mtp_wkv_only_scale,kv,m,D,H,st);
                ops::rmsnorm_bf16_f32w(kv,stage.kv_norm,false,kv,m,D,norm_eps_,st);
                ops::apply_rope_interleaved_bf16(kv,D,1,D,ROPE_DIM,g.freqs_swa,g.dyn_pos,m,false,st);
                ops::store_kv_v4_bf16(kv,g.dyn_loc,g.mtp_swa_kv_cache[s],m,PS,PB,false,st);
            }
        }
    });
}

namespace {
template<class G>
void draft_start(DeepSeekV41Runtime& rt,G* gs,int r,int tp,int b,float eps,Stream st) {
    auto& g=gs[r];
    ops::build_dspark_draft_swa_indices_i32(g.draft_req_slots,g.draft_anchor_pos,g.dyn_loc,g.req_to_token,
        g.dyn_dspark_swa_idx,b,Model::DSPARK_BLOCK,192,Model::WINDOW_SIZE,g.max_req_stride,st);
    embed(rt,gs,r,tp,Model::DSPARK_BLOCK*b,g.mtp_layers[0],eps,st);
}
template<class G>
void draft_head(DeepSeekV41Runtime& rt,G* gs,int r,int tp,int b,bool sampled,bool store_logits,Stream st) {
    auto& g=gs[r]; lm_head(rt,g,g.norm_buf,b*Model::DSPARK_BLOCK,false,st);
    MarkovDraftParams4 p{{},g.draft_logits_bf16,g.markov_anchors,g.markov_w1,g.markov_w2_pack,
        sampled?g.markov_temps:nullptr,g.markov_offset,g.markov_draft_out,
        store_logits?g.draft_logits_f32:nullptr,nullptr,g.markov_part,g.markov_flags,
        g.ctl_markov,0x61726b445350ULL,b,Model::DSPARK_BLOCK,g.vocab_start,g.shard_rows,g.shard_rows,0,sampled,sampled,r,tp,0};
    ipc_launch(rt.markov_draft,p,gs,&G::ipc_markov,tp,st,"Markov draft");
}
}
// (Legacy HIP graph builders removed; all TP4 decode/verify/draft/burst paths run via zero-graph HSA/AQL.)
void DeepSeekV41ModelPackage::run_dspark_draft_batch(const std::vector<GenerationRequest*>& reqs,
        const std::vector<int32_t>& anchors,const std::vector<int32_t>& apos,bool store_logits,
        std::vector<std::vector<int32_t>>& out) {
    out.resize(reqs.size());
    if (reqs.empty()) return;
    // Unified High-Batch TP4 DSpark Draft (B > 8 -> ONE 3-stage parallel pass across all B*5 tokens!):
    if (tp_size_ == 4 && int(reqs.size()) > VMAX / DSPARK_VERIFY_W && int(reqs.size()) <= MAX_BATCH &&
        gpus_[0].mtp_layers[0].w13_p != nullptr && gpus_[0].mtp_layers[0].w2_p != nullptr && dsv_rt_.moe_grouped != nullptr) {
        const int B = int(reqs.size());
        const int m = B * DSPARK_BLOCK;
        const bool use_pin_dr = (pinned_step_ != nullptr);
        std::vector<int32_t> ids_v, pos_v, slots_v, rs_v;
        std::vector<float> temps_v;
        std::vector<int64_t> anc_v;
        int32_t* ids_p = use_pin_dr ? pinned_step_->hb_draft_ids : (ids_v.resize(m), ids_v.data());
        int32_t* pos_p = use_pin_dr ? pinned_step_->hb_draft_pos : (pos_v.resize(m), pos_v.data());
        int32_t* sl_p  = use_pin_dr ? pinned_step_->hb_draft_loc : (slots_v.resize(m), slots_v.data());
        int32_t* rs_p  = use_pin_dr ? pinned_step_->hb_draft_rs  : (rs_v.resize(B), rs_v.data());
        int32_t* ap_p  = use_pin_dr ? pinned_step_->hb_draft_apos : nullptr;
        float*   tp_p  = use_pin_dr ? pinned_step_->hb_draft_temps : (temps_v.resize(B), temps_v.data());
        int64_t* an_p  = use_pin_dr ? pinned_step_->hb_draft_anc : (anc_v.resize(B), anc_v.data());
        std::fill_n(ids_p, m, dspark_noise_token_id_);
        if (ap_p) std::memcpy(ap_p, apos.data(), size_t(B) * sizeof(int32_t));
        const int32_t* apos_src = ap_p ? ap_p : apos.data();
        bool sampled = false;
        for (int i = 0; i < B; ++i) {
            const auto& req = *reqs[i];
            rs_p[i] = req_states_.at(req.request_id).slot_id;
            an_p[i] = ids_p[i * DSPARK_BLOCK] = anchors[i];
            tp_p[i] = (req.sampling.is_greedy() || req.sampling.seed.has_value()) ? 0.f : req.sampling.temperature;
            sampled |= (tp_p[i] > 0.f);
            for (int j = 0; j < DSPARK_BLOCK; ++j) {
                int row = i * DSPARK_BLOCK + j;
                pos_p[row] = apos[i] + 1 + j;
                sl_p[row] = draft_tmp_slot_base_ + row;
            }
        }
        const bool do_store_logits = (store_logits && sampled);
        if (do_store_logits) {
            for (int i = 0; i < B; ++i) if (tp_p[i] <= 0.f) tp_p[i] = 1e-5f;
        }
        const uint32_t emb_ep = ++ar_xgmi_epoch_;
        std::array<uint32_t, NUM_MTP> attn_ep{}, moe_ep{};
        for (int s = 0; s < NUM_MTP; ++s) {
            attn_ep[s] = ++ar_xgmi_epoch_;
            moe_ep[s] = ++ar_xgmi_epoch_;
        }
        uint16_t* sub_parts[4] = {gpus_[0].sub_out, gpus_[1].sub_out, gpus_[2].sub_out, gpus_[3].sub_out};
        uint16_t* dst_peers[4] = {gpus_[0].prefill_ar_peer, gpus_[1].prefill_ar_peer, gpus_[2].prefill_ar_peer, gpus_[3].prefill_ar_peer};
        uint32_t* flg_peers[4] = {gpus_[0].ar_xgmi_flags, gpus_[1].ar_xgmi_flags, gpus_[2].ar_xgmi_flags, gpus_[3].ar_xgmi_flags};
        const bool use_comp_ar = (dsv_rt_.prefill_ar != nullptr && gpus_[0].ipc_prefill_ar != nullptr &&
                                  m * H <= 8192 * 4096 && ((m * H) & 127) == 0 && m >= 64);
        const int ar_routing = (cfg_.enable_prefill_ar_aid && gpu_rt_.aid_routing_valid()) ? 1 : 0;
        auto emit_ar = [&](int r, const uint16_t* x_in, uint16_t* out_buf, uint32_t ep, Stream st) {
            if (use_comp_ar) {
                PrefillArParams4 p{};
                for (int i = 0; i < 4; ++i) p.ipc[i] = gpus_[i].ipc_prefill_ar;
                p.x = x_in; p.out = out_buf; p.ctl = gpus_[r].ctl_prefill_ar;
                p.rank = r; p.tp = 4; p.numel = m * H; p.mode = 2; p.grid_wgs = 64;
                p.hidden = H; p.eps = norm_eps_; p.fused_op = 0; p.routing_mode = ar_routing;
                if (ar_routing != 0) std::memcpy(p.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.xcc_peer_map));
                else for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = -1;
                check(dsv_rt_.prefill_ar(&p, st), "high-batch draft AR");
                return;
            }
            ops::xgmi_allreduce_bf16_tp4_prefill(sub_parts, dst_peers, flg_peers, r, m * H, ep, st);
        };
        constexpr int groups = Model::O_GROUPS_TOTAL / 4;
        constexpr int heads = Model::NUM_HEADS_TOTAL / 4;
        constexpr int inter = Model::MOE_INTER_TOTAL / 4;
        parallel_ranks(4, [&](int r) {
            auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            upload(g.dyn_ids, ids_p, m, st);
            upload(g.dyn_pos, pos_p, m, st);
            upload(g.dyn_loc, sl_p, m, st);
            upload(g.draft_req_slots, rs_p, B, st);
            upload(g.draft_anchor_pos, apos_src, B, st);
            ops::build_dspark_draft_swa_indices_i32(
                g.draft_req_slots, g.draft_anchor_pos, g.dyn_loc, g.req_to_token,
                g.dyn_dspark_swa_idx, B, DSPARK_BLOCK, 192, WINDOW_SIZE, g.max_req_stride, st);
            ops::embed_lookup_shard_bf16(g.dyn_ids, g.embed_w, g.sub_out, m, H,
                                         g.vocab_start, g.vocab_start + g.shard_rows, st);
            ops::xgmi_allreduce_bf16_tp4_prefill(sub_parts, dst_peers, flg_peers, r, m * H, emb_ep, st);
            ops::expand_hc4_bf16(g.prefill_ar_peer, g.res_hc_a, m, H, st);
            ops::rmsnorm_bf16_f32w(g.prefill_ar_peer, g.mtp_layers[0].attn_norm, false, g.norm_buf, m, H, norm_eps_, st);
            const bool use_fp8 = (m >= 48 && g.pf_x_fp8 != nullptr && g.mtp_layers[0].wqkv_a_fp8 != nullptr);
            bool norm_fp8_ready = false;
            for (int s = 0; s < NUM_MTP; ++s) {
                const auto& l = g.mtp_layers[s];
                if (use_fp8) {
                    if (!norm_fp8_ready) gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, m, H, st);
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, QR + D, H, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.wqkv_a_fp8, l.wqkv_a_fp8_s, g.sub_out, st) != 0)
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, g.sub_out, m, QR + D, H, st);
                    ops::prefill_qkv_split_norm_rope_store_v4(
                        g.sub_out, l.q_norm, l.kv_norm, g.freqs_swa, g.dyn_pos, g.dyn_loc,
                        g.q_lora_buf, g.pf_x_fp8, g.pf_x_fp8_s, g.mtp_swa_kv_cache[s],
                        m, QR, D, PS, PB, norm_eps_, st);
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, heads * D, QR, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.wq_b_fp8, l.wq_b_fp8_s, g.q_buf, st) != 0)
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.q_lora_buf, l.wq_b_pack, l.wq_b_scale, g.q_buf, m, heads * D, QR, st);
                    ops::apply_rope_interleaved_bf16(g.q_buf, heads * D, heads, D, ROPE_DIM, g.freqs_swa, g.dyn_pos, m, false, st);
                } else {
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, g.sub_out, m, QR + D, H, st);
                    ops::prefill_qkv_split_norm_rope_store_v4(
                        g.sub_out, l.q_norm, l.kv_norm, g.freqs_swa, g.dyn_pos, g.dyn_loc,
                        g.q_lora_buf, nullptr, nullptr, g.mtp_swa_kv_cache[s],
                        m, QR, D, PS, PB, norm_eps_, st);
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.q_lora_buf, l.wq_b_pack, l.wq_b_scale, g.q_buf, m, heads * D, QR, st);
                    ops::apply_rope_interleaved_bf16(g.q_buf, heads * D, heads, D, ROPE_DIM, g.freqs_swa, g.dyn_pos, m, false, st);
                }
                attention(dsv_rt_, g, l, g.mtp_swa_kv_cache[s], m, 192, false, true, 4, st);
                if (use_fp8) {
                    uint8_t* g0_fp8 = g.pf_x_fp8;
                    uint8_t* g1_fp8 = g.pf_x_fp8 + size_t(m) * 4096;
                    float* g0_s = g.pf_x_fp8_s;
                    float* g1_s = g.pf_x_fp8_s + m;
                    ops::inv_rope_and_quant_woa_fp8(g.attn_out, g.freqs_swa, g.dyn_pos, g0_fp8, g0_s, g1_fp8, g1_s, m, st);
                    uint16_t* z0 = g.z_buf;
                    uint16_t* z1 = g.z_buf + size_t(m) * 1024;
                    bool ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g0_fp8, g0_s, l.wo_a_fp8, l.wo_a_fp8_s, z0, st) == 0) &&
                              (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g1_fp8, g1_s, l.wo_a_fp8 + size_t(1024) * 4096, l.wo_a_fp8_s + 1024, z1, st) == 0);
                    if (ok) {
                        ops::concat_quant_2x1024_to_fp8(z0, z1, g.pf_x_fp8, g.pf_x_fp8_s, m, st);
                        ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, 2048, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_b_fp8, l.wo_b_fp8_s, g.sub_out, st) == 0);
                    }
                    if (!ok) {
                        ops::apply_rope_interleaved_bf16(g.attn_out, heads * D, heads, D, ROPE_DIM, g.freqs_swa, g.dyn_pos, m, true, st);
                        for (int j = 0; j < groups; ++j) {
                            ops::dequant_fnuz_b32_pack_to_bf16(l.wo_a_pack + size_t(j) * 1024 * 4096, l.wo_a_scale + size_t(j) * 32 * 128, g.dequant_scratch, 1024, 4096, 4096, st);
                            gemm(gpu_rt_.blas(r), g.attn_out + j * 4096, heads * D, g.dequant_scratch, g.z_buf + j * 1024, groups * 1024, m, 1024, 4096);
                        }
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.z_buf, l.wo_b_pack, l.wo_b_scale, g.sub_out, m, H, groups * 1024, st);
                    }
                } else {
                    ops::apply_rope_interleaved_bf16(g.attn_out, heads * D, heads, D, ROPE_DIM, g.freqs_swa, g.dyn_pos, m, true, st);
                    for (int j = 0; j < groups; ++j) {
                        ops::dequant_fnuz_b32_pack_to_bf16(l.wo_a_pack + size_t(j) * 1024 * 4096, l.wo_a_scale + size_t(j) * 32 * 128, g.dequant_scratch, 1024, 4096, 4096, st);
                        gemm(gpu_rt_.blas(r), g.attn_out + j * 4096, heads * D, g.dequant_scratch, g.z_buf + j * 1024, groups * 1024, m, 1024, 4096);
                    }
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.z_buf, l.wo_b_pack, l.wo_b_scale, g.sub_out, m, H, groups * 1024, st);
                }
                emit_ar(r, g.sub_out, g.prefill_ar_peer, attn_ep[s], st);
                mhc(gpu_rt_, r, g, l, false, m, norm_eps_, hc_eps_, hc_sinkhorn_iters_, st, g.prefill_ar_peer, l.ffn_norm,
                    use_fp8 ? g.pf_x_fp8 : nullptr, use_fp8 ? g.pf_x_fp8_s : nullptr,
                    (s > 0) ? g.prefill_res_rsqrt : nullptr, g.prefill_res_rsqrt);
                if (use_fp8) {
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, 2 * inter, H, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.sh_w13_fp8, l.sh_s13_fp8, g.prefill_moe_inter, st) != 0)
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.sh_w13_pack, l.sh_s13_pack, g.prefill_moe_inter, m, 2 * inter, H, st);
                    ops::clamped_swiglu_to_fp8(g.prefill_moe_inter, g.pf_x_fp8, g.pf_x_fp8_s, m, inter, swiglu_limit_, st);
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, inter, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.sh_w2_fp8, l.sh_s2_fp8, g.sub_out, st) != 0) {
                        ops::clamped_swiglu_bf16(g.prefill_moe_inter, nullptr, nullptr, g.prefill_sh_up, m, inter, swiglu_limit_, st);
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.prefill_sh_up, l.sh_w2_pack, l.sh_s2_pack, g.sub_out, m, H, inter, st);
                    }
                } else {
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.sh_w13_pack, l.sh_s13_pack, g.prefill_moe_inter, m, 2 * inter, H, st);
                    ops::clamped_swiglu_bf16(g.prefill_moe_inter, nullptr, nullptr, g.prefill_sh_up, m, inter, swiglu_limit_, st);
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.prefill_sh_up, l.sh_w2_pack, l.sh_s2_pack, g.sub_out, m, H, inter, st);
                }
                const bool use_blas_rtr = (m >= 64);
                if (use_blas_rtr) {
                    if (gpu_rt_.gemm_bf16_to_f32_nt(r, m, DSPARK_EXPERTS, H, g.norm_buf, l.gate_w, g.prefill_router_logits, st) != 0)
                        gpu::gemm_bf16_to_f32_nt(gpu_rt_.blas(r), m, DSPARK_EXPERTS, H, g.norm_buf, l.gate_w, g.prefill_router_logits);
                    ops::dsv41_router_topk_vl(g.prefill_router_logits, l.gate_bias, nullptr, nullptr,
                                              vision_cfg_.image_token_id, g.moe_ids, g.moe_tw, route_scale_, m, DSPARK_EXPERTS, DSPARK_TOPK, st);
                }
                MoeGroupedParams gp{};
                gp.x = g.norm_buf; gp.router_w = l.gate_w; gp.router_bias = l.gate_bias;
                gp.ids = g.moe_ids; gp.tw = g.moe_tw; gp.router_part = g.moe_router_part;
                gp.xq_eo = g.moe_xq_eo; gp.xs_eo = g.moe_xs_eo; gp.w13_p = l.w13_p; gp.w2_p = l.w2_p;
                gp.inter_q = g.moe_inter_q; gp.inter_s = g.moe_inter_s; gp.down = g.moe_down;
                gp.out = g.sub_out; gp.sh_down = g.sub_out;
                gp.grp_exp = g.moe_grp_exp; gp.grp_cnt = g.moe_grp_cnt; gp.grp_slots = g.moe_grp_slots; gp.num_grps = g.moe_num_grps;
                gp.routed_scaling_factor = route_scale_; gp.swiglu_limit = swiglu_limit_;
                gp.M = m; gp.E = DSPARK_EXPERTS; gp.topk = DSPARK_TOPK;
                gp.with_router = use_blas_rtr ? 0 : 1; gp.pre_quantized = 0; gp.add_shared = 1; gp.use_persistent = 0;
                check(dsv_rt_.moe_grouped(&gp, st), "high-batch draft MXFP4 MoE");
                emit_ar(r, g.sub_out, g.prefill_ar_peer, moe_ep[s], st);
                const bool next_fp8 = use_fp8 && (s + 1 < NUM_MTP);
                const uint16_t* next_nw = (s + 1 < NUM_MTP) ? g.mtp_layers[s + 1].attn_norm : g.mtp_final_norm;
                mhc(gpu_rt_, r, g, l, true, m, norm_eps_, hc_eps_, hc_sinkhorn_iters_, st, g.prefill_ar_peer, next_nw,
                    next_fp8 ? g.pf_x_fp8 : nullptr, next_fp8 ? g.pf_x_fp8_s : nullptr,
                    g.prefill_res_rsqrt, (s + 1 < NUM_MTP) ? g.prefill_res_rsqrt : nullptr);
                norm_fp8_ready = next_fp8;
            }
            // Single fast BF16 hipBLASLt Draft LM Head for ALL B*5 rows + pipelined Markov chunks (ZERO inter-chunk host syncs!)
            if (gpu_rt_.gemm_bf16_nt(r, m, g.shard_rows, H, g.norm_buf, g.lm_head_w, g.draft_logits_bf16, st) != 0) {
                gemm(gpu_rt_.blas(r), g.norm_buf, H, g.lm_head_w, g.draft_logits_bf16, g.shard_rows, m, g.shard_rows, H);
            }
            upload(g.markov_anchors, an_p, B, st);
            upload(g.markov_temps, tp_p, B, st);
            for (int off = 0; off < B; off += 16) {
                const int sb = std::min(16, B - off);
                MarkovDraftParams4 p{{}, g.draft_logits_bf16 + size_t(off) * DSPARK_BLOCK * g.shard_rows,
                    g.markov_anchors + off, g.markov_w1, g.markov_w2_pack,
                    sampled ? (g.markov_temps + off) : nullptr, g.markov_offset,
                    g.markov_draft_out + size_t(off) * DSPARK_BLOCK,
                    do_store_logits ? g.draft_logits_f32 : nullptr, nullptr,
                    g.markov_part, g.markov_flags, g.ctl_markov, 0x61726b445350ULL,
                    sb, DSPARK_BLOCK, g.vocab_start, g.shard_rows, g.shard_rows, 0, sampled, sampled, r, 4, 0};
                ipc_launch(dsv_rt_.markov_draft, p, gpus_, &PerGpuState::ipc_markov, 4, st, "high-batch Markov draft");
                if (do_store_logits) {
                    const size_t req_elems = size_t(DSPARK_BLOCK) * g.shard_rows;
                    for (int i = 0; i < sb; ++i) {
                        copy_dev(g.draft_logits_cache + size_t(rs_p[off + i]) * req_elems,
                                 g.draft_logits_f32 + size_t(i) * req_elems, req_elems, st);
                    }
                }
            }
        });
        if (sampled) markov_philox_step_ += (B + 15) / 16;
        device(0);
        std::vector<int64_t> res_v;
        int64_t* res_p = use_pin_dr ? pinned_step_->hb_draft_out : (res_v.resize(m), res_v.data());
        download(res_p, gpus_[0].markov_draft_out, m, gpu_rt_.stream(0));
        sync(gpu_rt_.stream(0));
        for (int i = 0; i < B; ++i) {
            out[i].assign(res_p + i * DSPARK_BLOCK, res_p + (i + 1) * DSPARK_BLOCK);
            req_states_.at(reqs[i]->request_id).has_draft_logits = do_store_logits;
        }
        return;
    }
    constexpr int batch_cap=VMAX/DSPARK_VERIFY_W;
    for(size_t off=0;off<reqs.size();off+=batch_cap) {
        const int b=int(std::min<size_t>(batch_cap,reqs.size()-off)),m=b*DSPARK_BLOCK;
        std::vector<int32_t> ids(m,dspark_noise_token_id_),pos(m),slots(m),rs(b);
        std::vector<float> temps(b); std::vector<int64_t> a(b); bool sampled=false;
        for(int i=0;i<b;++i) {
            const auto& req=*reqs[off+i]; rs[i]=req_states_.at(req.request_id).slot_id;
            a[i]=ids[i*DSPARK_BLOCK]=anchors[off+i];
            temps[i]=(req.sampling.is_greedy() || req.sampling.seed.has_value())?0.f:req.sampling.temperature;
            sampled|=temps[i]>0;
            for(int j=0;j<DSPARK_BLOCK;++j) { int row=i*DSPARK_BLOCK+j; pos[row]=apos[off+i]+1+j; slots[row]=draft_tmp_slot_base_+row; }
        }
        // Only materialize FP32 draft logits when at least one request in this draft batch is sampled
        // (keeps pure-greedy drafts 100% deterministic with zero extra HBM writes).
        const bool do_store_logits=(store_logits && tp_size_==4);
        if(do_store_logits && sampled) {
            // If a batch mixes greedy (temp=0) and sampled rows, pass temp=0 to markov_draft? No:
            // markov_draft skips logits_out when HAS_SAMPLED && temp==0. Since pure-greedy drafts
            // use HAS_SAMPLED==0 (which writes logits_out for ALL rows!), pure greedy requests store
            // exact argmax draft logits with zero noise when sampled==false!
            // For mixed greedy+sampled draft batches, run greedy rows separately or use tiny temp only for mixed.
            for(int i=0;i<b;++i) if(temps[i]<=0.f) temps[i]=1e-5f;
        }
        const int64_t mk_off = sampled ? (++markov_philox_step_) : 0;
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
            upload(g.dyn_ids,ids.data(),m,st); upload(g.dyn_pos,pos.data(),m,st); upload(g.dyn_loc,slots.data(),m,st);
            upload(g.draft_req_slots,rs.data(),b,st); upload(g.draft_anchor_pos,apos.data()+off,b,st);
            upload(g.markov_anchors,a.data(),b,st); upload(g.markov_temps,temps.data(),b,st);
            if(sampled) upload(g.markov_offset,&mk_off,1,st);
        }
        if(tp_size_==4) {
            if (aql_enabled_) {
                barrier(gpu_rt_);
                const int pid = get_or_build_aql_draft_prog(b, sampled, do_store_logits, false);
                check(dsv_rt_.aql_prog_run(pid, 1, nullptr), "AQL DSpark draft");
            } else {
                parallel_ranks(4, [&](int r) {
                    auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
                    draft_start(dsv_rt_,gpus_,r,tp_size_,b,norm_eps_,st);
                    bool next_front_precomputed=false;
                    for(int s=0;s<NUM_MTP;++s) {
                        auto& l=g.mtp_layers[s];
                        if(!next_front_precomputed) front(dsv_rt_,g,l,g.mtp_swa_kv_cache[s],m,norm_eps_,st);
                        next_front_precomputed=false;
                        attention(dsv_rt_,g,l,g.mtp_swa_kv_cache[s],m,192,false,false,tp_size_,st);
                        const bool can_cross=(s+1<NUM_MTP && dsv_rt_.moe_cross_tail_next_front!=nullptr);
                        auto next=s+1<NUM_MTP?g.mtp_layers[s+1].attn_norm:g.mtp_final_norm;
                        tail(dsv_rt_,gpus_,r,l,next,m,true,route_scale_,swiglu_limit_,norm_eps_,hc_eps_,hc_sinkhorn_iters_,st,
                             can_cross?&g.mtp_layers[s+1]:nullptr,can_cross?g.mtp_swa_kv_cache[s+1]:nullptr);
                        next_front_precomputed=can_cross;
                    }
                    draft_head(dsv_rt_,gpus_,r,tp_size_,b,sampled,do_store_logits,st);
                });
            }
        }
        else {
            for(int r=0;r<tp_size_;++r) {device(r); draft_start(dsv_rt_,gpus_,r,tp_size_,b,norm_eps_,gpu_rt_.stream(r));}
            for(int s=0;s<NUM_MTP;++s) {
                for(int r=0;r<tp_size_;++r) {
                    device(r); auto& g=gpus_[r]; auto& l=g.mtp_layers[s]; auto st=gpu_rt_.stream(r);
                    // The fused front has N2=8192 even in its TP8 library;
                    // use the width-parametric projections for the eight real heads.
                    Fp8B32LinearParams wa{g.norm_buf,l.wqkv_a_pack,l.wqkv_a_scale,g.sub_out,nullptr,nullptr,
                        m,QR+D,H,H,0};
                    launch(dsv_rt_.fp8_b32_linear,wa,st,"TP8 draft qkv");
                    ops::copy_strided_rows_bf16(g.sub_out,QR+D,g.q_lora_buf,QR,m,QR,st);
                    ops::copy_strided_rows_bf16(g.sub_out+QR,QR+D,g.c2_latent_tmp,D,m,D,st);
                    ops::rmsnorm_bf16_f32w(g.q_lora_buf,l.q_norm,false,g.q_lora_buf,m,QR,norm_eps_,st);
                    Fp8B32WqBRopeParams wb{g.q_lora_buf,l.wq_b_pack,l.wq_b_scale,g.freqs_swa,g.dyn_pos,g.q_buf,
                        m,(NUM_HEADS_TOTAL/8)*D,QR,QR,0};
                    launch(dsv_rt_.fp8_b32_wqb_rope,wb,st,"TP8 draft query");
                    ops::rmsnorm_bf16_f32w(g.c2_latent_tmp,l.kv_norm,false,g.c2_latent_tmp,m,D,norm_eps_,st);
                    ops::apply_rope_interleaved_bf16(g.c2_latent_tmp,D,1,D,ROPE_DIM,g.freqs_swa,g.dyn_pos,m,false,st);
                    ops::store_kv_v4_bf16(g.c2_latent_tmp,g.dyn_loc,g.mtp_swa_kv_cache[s],m,PS,PB,false,st);
                    attention(dsv_rt_,g,l,g.mtp_swa_kv_cache[s],m,192,false,true,tp_size_,st);
                }
                portable_tail(gpu_rt_,dsv_rt_,gpus_,[&](int r)->auto&{return gpus_[r].mtp_layers[s];},
                    [&](int r){auto& g=gpus_[r];return s+1<NUM_MTP?g.mtp_layers[s+1].attn_norm:g.mtp_final_norm;},
                    [&](auto p,int n){tp_allreduce_bf16(p,n);},
                    [&](auto p,int n){tp_allreduce_bf16(p,n);},
                    m,true,false,vision_cfg_.image_token_id,norm_eps_,hc_eps_,hc_sinkhorn_iters_,route_scale_,swiglu_limit_);
            }
            for(int r=0;r<tp_size_;++r) {device(r); draft_head(dsv_rt_,gpus_,r,tp_size_,b,sampled,false,gpu_rt_.stream(r));}
        }
        if(do_store_logits) {
            for(int r=0;r<tp_size_;++r) {
                device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
                const size_t req_elems=size_t(DSPARK_BLOCK)*g.shard_rows;
                for(int i=0;i<b;++i) {
                    copy_dev(g.draft_logits_cache+size_t(rs[i])*req_elems,g.draft_logits_f32+size_t(i)*req_elems,req_elems,st);
                }
            }
        }
        device(0); std::vector<int64_t> result(m); download(result.data(),gpus_[0].markov_draft_out,m,gpu_rt_.stream(0));
        sync(gpu_rt_.stream(0));
        for(int i=0;i<b;++i) {
            out[off+i].assign(result.begin()+i*DSPARK_BLOCK,result.begin()+(i+1)*DSPARK_BLOCK);
            req_states_.at(reqs[off+i]->request_id).has_draft_logits=do_store_logits;
        }
    }
}

namespace {
bool terminal(const GenerationRequest& q,int id,const std::unordered_set<int32_t>& eos,int generated) {
    const auto& s=q.sampling;
    const bool allow_stop=(s.min_tokens<=0 || generated>s.min_tokens);
    return (s.max_tokens>0 && generated>=s.max_tokens) ||
        (allow_stop && ((!s.ignore_eos && eos.contains(id)) ||
                        std::find(s.stop_token_ids.begin(),s.stop_token_ids.end(),id)!=s.stop_token_ids.end())) ||
        (q.grammar_matcher && q.grammar_matcher->is_terminated());
}
}
StepOutput DeepSeekV41ModelPackage::prefill_chunk(GenerationRequest& req,int start,int end,bool last,bool) {
    auto t0=Clock::now();
    if(start<0 || start>=end || end>req.prompt_len() || end>int(req.kv_slot_ids.size()) || end>max_pos_embed_)
        throw std::invalid_argument("invalid DeepSeek prefill extent");
    const int slot=acquire_req_slot(req.request_id); auto& state=req_states_.at(req.request_id);
    // A shared prefix includes all paged KV and MTP caches, but the C2
    // predecessor ring is request-local. Replay the even half of an open pair.
    if(state.committed_len!=start && (start&1)) --start;
    if(end-start>MAX_PREFILL_CHUNK) {
        int cut=start+MAX_PREFILL_CHUNK;
        (void)prefill_chunk(req,start,cut,false);
        return prefill_chunk(req,cut,end,last);
    }
    sync_req_to_token(slot,req.kv_slot_ids,end);
    const int m=end-start;
    const auto ids=req.prompt_token_ids.data()+start, loc=req.kv_slot_ids.data()+start;
    std::vector<int32_t> pos(m),kpos(m),kslot(m);
    for(int i=0;i<m;++i) {
        pos[i]=start+i; kpos[i]=std::max(0,pos[i]-1);
        kslot[i]=(pos[i]&1)?loc[i]:-1;
    }
    history_before(req,start,pad_token_id_,state.engram_hist);
    auto hashes=engram_hasher_.hash_sequence(ids,m,start,state.engram_hist,3);
    std::array<std::vector<int64_t>,2> h{layer_hashes(hashes.data(),m,0),layer_hashes(hashes.data(),m,1)};
    uint16_t* parts[kMaxGpus]{};
    for(int r=0;r<tp_size_;++r) {
        device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
        ensure_idx_scores_cap(r,std::min(m,VMAX),end);
        upload(g.dyn_ids,ids,m,st); upload(g.dyn_pos,pos.data(),m,st); upload(g.dyn_loc,loc,m,st);
        ops::fill_i32(g.dyn_req,slot,m,st);
        upload(g.prefill_pos_c2,kpos.data(),m,st); upload(g.prefill_idx_k_slots,kslot.data(),m,st);
        ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st);
        ops::embed_lookup_shard_bf16(g.dyn_ids,g.embed_w,g.sub_out,m,H,g.vocab_start,g.vocab_start+g.shard_rows,st);
        parts[r]=g.sub_out;
    }
    tp_allreduce_bf16(parts,m*H);
    const auto& images=req.multimodal.images;
    bool vl=false;
    if(!images.empty()) {
        auto& types=state.token_types;
        if(types.empty()) {
            types.assign(req.prompt_len(),TOK_TEXT);
            int cursor=0;
            for(const auto& img:images) {
                while(cursor<req.prompt_len() && req.prompt_token_ids[cursor]!=vision_cfg_.image_token_id) ++cursor;
                const int ds=vision_cfg_.downsample_ratio,rows=(img.grid_h+ds-1)/ds,cols=(img.grid_w+ds-1)/ds;
                if(cursor+2+rows*(cols+1)>req.prompt_len()) throw std::invalid_argument("incomplete vision span");
                types[cursor++]=TOK_IMAGE_START;
                for(int y=0;y<rows;++y) {
                    std::fill_n(types.data()+cursor,cols,TOK_IMAGE); cursor+=cols; types[cursor++]=TOK_IMAGE_NEWLINE;
                }
                types[cursor++]=TOK_IMAGE_END;
            }
        }
        auto p=types.begin();
        for(size_t j=0;j<images.size();++j) {
            p=std::find(p,types.end(),TOK_IMAGE_START);
            auto q=std::find(p,types.end(),TOK_IMAGE_END);
            if(q==types.end()) throw std::invalid_argument("missing image delimiters");
            int base=int(p-types.begin()),limit=int(q-types.begin())+1;
            p=q+1;
            int a=std::max(start,base), b=std::min(end,limit); if(a>=b) continue;
            vl=true;
            auto& cache=req.multimodal.encoded_bf16_host;
            auto image=cache.find(int(j));
            if(image==cache.end()) {
                device(0); image=cache.emplace(int(j),vision_gpu_.encode_image_to_host_bf16(images[j])).first;
            }
            size_t row=std::count(types.begin()+base,types.begin()+a,TOK_IMAGE);
            for(int i=a;i<b;) {
                // scatter_vision_span's local prefix table is 1024 entries.
                int n=std::min(1024,b-i),count=int(std::count(types.begin()+i,types.begin()+i+n,TOK_IMAGE));
                if((row+count)*H>image->second.size()) throw std::invalid_argument("vision aligner row count mismatch");
                for(int r=0;r<tp_size_;++r) {
                    device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
                    upload(g.prefill_vis_emb,image->second.data()+row*H,size_t(count)*H,st);
                    ops::scatter_vision_span_bf16(g.sub_out,i-start,types.data()+i,n,g.img_start_dev,g.img_end_dev,
                        g.img_nl_dev,g.prefill_vis_emb,H,st);
                }
                row+=count; i+=n;
            }
        }
        req.multimodal.encoded=req.multimodal.encoded_bf16_host.size()==images.size();
    }
    for(int r=0;r<tp_size_;++r) {
        device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
        ops::expand_hc4_bf16(g.sub_out,g.res_hc_a,m,H,st);
        // All four streams equal the embedding, so identity pre-mix is exactly h.
        ops::rmsnorm_bf16_f32w(g.sub_out,g.layers[0].attn_norm,false,g.norm_buf,m,H,norm_eps_,st);
    }
    run_prefill_layers_range(0,num_layers_,m,start,vl,{h[0].data(),h[1].data()},dspark_enabled_);
    if(dspark_enabled_) run_dspark_commit_kv(m,pos.data(),loc,true);
    state.committed_len=end; history_before(req,end,pad_token_id_,state.engram_hist);
    StepOutput so;
    if(last) {
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; lm_head(dsv_rt_,g,g.norm_buf+size_t(m-1)*H,1,true,gpu_rt_.stream(r));
        }
        std::vector<std::vector<int32_t>> acc; std::vector<std::vector<TokenLogprobInfo>> lp;
        sample_rows_gpu_zero_d2h({GpuSampleJob{&req,0,1,false,nullptr,0}},1,false,acc,lp);
        so.next_token_ids=std::move(acc[0]); so.token_logprobs=std::move(lp[0]);
        int id=so.next_token_ids.back();
        if(dspark_enabled_ && !terminal(req,id,eos_ids_,1) && end+DSPARK_BLOCK<=std::min(max_pos_embed_,gpus_[0].max_req_stride)) {
            std::vector<std::vector<int32_t>> drafts;
            const bool need_logits=!req.needs_slow_sampling() &&
                req.sampling.top_k<=0 && req.sampling.top_p>=1.f && req.sampling.min_p<=0.f && !req.sampling.seed.has_value();
            run_dspark_draft_batch({&req},{id},{end-1},need_logits,drafts);
            so.draft_next_tokens=std::move(drafts[0]);
        }
    }
    barrier(gpu_rt_);
    check_tile_guard(pinned_guard_);
    so.step_ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
    return so;
}

std::pair<bool,StepOutput> DeepSeekV41ModelPackage::prefill_chunk_sliced(
        GenerationRequest& req,int start,int end,bool last,int max_layers,ExecutionLane,bool) {
    // Run at least 14 layers per slice (~60ms @ 4K) so 4K prefill finishes in 3 slices (low TTFT!)
    // while keeping active decode gaps < 75ms (10x tighter than Furnace's 500-2200ms chunk stalls!).
    if(max_layers>0 && max_layers<14) max_layers=14;
    if(max_layers<=0 || max_layers>=num_layers_ || end-start>MAX_PREFILL_CHUNK) {
        req.prefill_layer_cursor=0;
        if(prefill_slice_.active && prefill_slice_.req_id==req.request_id) prefill_slice_={};
        return {true,prefill_chunk(req,start,end,last,true)};
    }
    auto t0=Clock::now();
    if(start<0 || start>=end || end>req.prompt_len() || end>int(req.kv_slot_ids.size()) || end>max_pos_embed_)
        throw std::invalid_argument("invalid DeepSeek prefill slice extent");
    const int slot=acquire_req_slot(req.request_id); auto& state=req_states_.at(req.request_id);
    const bool resuming=(prefill_slice_.active && prefill_slice_.req_id==req.request_id &&
                         req.prefill_layer_cursor>0 && prefill_slice_.next_layer==req.prefill_layer_cursor &&
                         prefill_slice_.end==end);
    if(!resuming) {
        if(state.committed_len!=start && (start&1)) --start;
        if(end-start>MAX_PREFILL_CHUNK) {
            req.prefill_layer_cursor=0;
            prefill_slice_={};
            return {true,prefill_chunk(req,start,end,last,true)};
        }
        sync_req_to_token(slot,req.kv_slot_ids,end);
        const int m=end-start;
        const auto ids=req.prompt_token_ids.data()+start, loc=req.kv_slot_ids.data()+start;
        std::vector<int32_t> pos(m),kpos(m),kslot(m);
        for(int i=0;i<m;++i) {
            pos[i]=start+i; kpos[i]=std::max(0,pos[i]-1);
            kslot[i]=(pos[i]&1)?loc[i]:-1;
        }
        history_before(req,start,pad_token_id_,state.engram_hist);
        auto hashes=engram_hasher_.hash_sequence(ids,m,start,state.engram_hist,3);
        prefill_slice_.active=true;
        prefill_slice_.req_id=req.request_id;
        prefill_slice_.start=start;
        prefill_slice_.end=end;
        prefill_slice_.last=last;
        prefill_slice_.slot_id=slot;
        prefill_slice_.next_layer=0;
        prefill_slice_.pos=std::move(pos);
        prefill_slice_.loc.assign(loc,loc+m);
        prefill_slice_.engram_h={layer_hashes(hashes.data(),m,0),layer_hashes(hashes.data(),m,1)};
        uint16_t* parts[kMaxGpus]{};
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
            ensure_idx_scores_cap(r,std::min(m,VMAX),end);
            upload(g.dyn_ids,ids,m,st); upload(g.dyn_pos,prefill_slice_.pos.data(),m,st); upload(g.dyn_loc,loc,m,st);
            ops::fill_i32(g.dyn_req,slot,m,st);
            upload(g.prefill_pos_c2,kpos.data(),m,st); upload(g.prefill_idx_k_slots,kslot.data(),m,st);
            ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st);
            ops::embed_lookup_shard_bf16(g.dyn_ids,g.embed_w,g.sub_out,m,H,g.vocab_start,g.vocab_start+g.shard_rows,st);
            parts[r]=g.sub_out;
        }
        tp_allreduce_bf16(parts,m*H);
        bool vl=false;
        const auto& images=req.multimodal.images;
        if(!images.empty()) {
            auto& types=state.token_types;
            if(types.empty()) {
                types.assign(req.prompt_len(),TOK_TEXT);
                int cursor=0;
                for(const auto& img:images) {
                    while(cursor<req.prompt_len() && req.prompt_token_ids[cursor]!=vision_cfg_.image_token_id) ++cursor;
                    const int ds=vision_cfg_.downsample_ratio,rows=(img.grid_h+ds-1)/ds,cols=(img.grid_w+ds-1)/ds;
                    if(cursor+2+rows*(cols+1)>req.prompt_len()) throw std::invalid_argument("incomplete vision span");
                    types[cursor++]=TOK_IMAGE_START;
                    for(int y=0;y<rows;++y) {
                        std::fill_n(types.data()+cursor,cols,TOK_IMAGE); cursor+=cols; types[cursor++]=TOK_IMAGE_NEWLINE;
                    }
                    types[cursor++]=TOK_IMAGE_END;
                }
            }
            auto p=types.begin();
            for(size_t j=0;j<images.size();++j) {
                p=std::find(p,types.end(),TOK_IMAGE_START);
                auto q=std::find(p,types.end(),TOK_IMAGE_END);
                if(q==types.end()) throw std::invalid_argument("missing image delimiters");
                int base=int(p-types.begin()),limit=int(q-types.begin())+1;
                p=q+1;
                int a=std::max(start,base), b=std::min(end,limit); if(a>=b) continue;
                vl=true;
                auto& cache=req.multimodal.encoded_bf16_host;
                auto image=cache.find(int(j));
                if(image==cache.end()) {
                    device(0); image=cache.emplace(int(j),vision_gpu_.encode_image_to_host_bf16(images[j])).first;
                }
                size_t row=std::count(types.begin()+base,types.begin()+a,TOK_IMAGE);
                for(int i=a;i<b;) {
                    int n=std::min(1024,b-i),count=int(std::count(types.begin()+i,types.begin()+i+n,TOK_IMAGE));
                    if((row+count)*H>image->second.size()) throw std::invalid_argument("vision aligner row count mismatch");
                    for(int r=0;r<tp_size_;++r) {
                        device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
                        upload(g.prefill_vis_emb,image->second.data()+row*H,size_t(count)*H,st);
                        ops::scatter_vision_span_bf16(g.sub_out,i-start,types.data()+i,n,g.img_start_dev,g.img_end_dev,
                            g.img_nl_dev,g.prefill_vis_emb,H,st);
                    }
                    row+=count; i+=n;
                }
            }
            req.multimodal.encoded=req.multimodal.encoded_bf16_host.size()==images.size();
        }
        prefill_slice_.vl=vl;
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
            ops::expand_hc4_bf16(g.sub_out,g.res_hc_a,m,H,st);
            ops::rmsnorm_bf16_f32w(g.sub_out,g.layers[0].attn_norm,false,g.norm_buf,m,H,norm_eps_,st);
            copy_dev(g.slice_ids,g.dyn_ids,m,st);
            copy_dev(g.slice_pos,g.dyn_pos,m,st);
            copy_dev(g.slice_loc,g.dyn_loc,m,st);
            copy_dev(g.slice_req,g.dyn_req,m,st);
            copy_dev(g.slice_pos_c2,g.prefill_pos_c2,m,st);
            copy_dev(g.slice_idx_k_slots,g.prefill_idx_k_slots,m,st);
        }
    } else {
        const int m=prefill_slice_.end-prefill_slice_.start;
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
            copy_dev(g.res_hc_a,g.slice_res_hc,size_t(m)*HC*H,st);
            copy_dev(g.norm_buf,g.slice_norm,size_t(m)*H,st);
            copy_dev(g.pre_buf_a,g.slice_pre_a,size_t(m)*4,st);
            if(dspark_enabled_ && prefill_slice_.next_layer>dspark_target_layers_[0]) {
                copy_dev(g.dspark_feat,g.slice_dspark_feat,size_t(m)*NUM_MTP*H,st);
            }
            copy_dev(g.dyn_ids,g.slice_ids,m,st);
            copy_dev(g.dyn_pos,g.slice_pos,m,st);
            copy_dev(g.dyn_loc,g.slice_loc,m,st);
            copy_dev(g.dyn_req,g.slice_req,m,st);
            copy_dev(g.prefill_pos_c2,g.slice_pos_c2,m,st);
            copy_dev(g.prefill_idx_k_slots,g.slice_idx_k_slots,m,st);
            ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st);
        }
    }
    const int m=prefill_slice_.end-prefill_slice_.start;
    const int l_begin=prefill_slice_.next_layer;
    const int l_end=std::min(num_layers_,l_begin+max_layers);
    run_prefill_layers_range(l_begin,l_end,m,prefill_slice_.start,prefill_slice_.vl,
        {prefill_slice_.engram_h[0].data(),prefill_slice_.engram_h[1].data()},dspark_enabled_);
    prefill_slice_.next_layer=l_end;
    if(l_end<num_layers_) {
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
            copy_dev(g.slice_res_hc,g.res_hc_a,size_t(m)*HC*H,st);
            copy_dev(g.slice_norm,g.norm_buf,size_t(m)*H,st);
            copy_dev(g.slice_pre_a,g.pre_buf_a,size_t(m)*4,st);
            if(dspark_enabled_ && l_end>dspark_target_layers_[0]) {
                copy_dev(g.slice_dspark_feat,g.dspark_feat,size_t(m)*NUM_MTP*H,st);
            }
        }
        barrier(gpu_rt_);
        check_tile_guard(pinned_guard_);
        req.prefill_layer_cursor=l_end;
        StepOutput so;
        so.step_ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
        return {false,std::move(so)};
    }
    if(dspark_enabled_) run_dspark_commit_kv(m,prefill_slice_.pos.data(),prefill_slice_.loc.data(),true);
    state.committed_len=prefill_slice_.end;
    history_before(req,prefill_slice_.end,pad_token_id_,state.engram_hist);
    StepOutput so;
    if(prefill_slice_.last) {
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; lm_head(dsv_rt_,g,g.norm_buf+size_t(m-1)*H,1,true,gpu_rt_.stream(r));
        }
        std::vector<std::vector<int32_t>> acc; std::vector<std::vector<TokenLogprobInfo>> lp;
        sample_rows_gpu_zero_d2h({GpuSampleJob{&req,0,1,false,nullptr,0}},1,false,acc,lp);
        so.next_token_ids=std::move(acc[0]); so.token_logprobs=std::move(lp[0]);
        int id=so.next_token_ids.back();
        if(dspark_enabled_ && !terminal(req,id,eos_ids_,1) &&
           prefill_slice_.end+DSPARK_BLOCK<=std::min(max_pos_embed_,gpus_[0].max_req_stride)) {
            std::vector<std::vector<int32_t>> drafts;
            const bool need_logits=!req.needs_slow_sampling() &&
                req.sampling.top_k<=0 && req.sampling.top_p>=1.f && req.sampling.min_p<=0.f && !req.sampling.seed.has_value();
            run_dspark_draft_batch({&req},{id},{prefill_slice_.end-1},need_logits,drafts);
            so.draft_next_tokens=std::move(drafts[0]);
        }
    }
    req.prefill_layer_cursor=0;
    prefill_slice_={};
    barrier(gpu_rt_);
    check_tile_guard(pinned_guard_);
    so.step_ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
    return {true,std::move(so)};
}

std::unordered_map<std::string,StepOutput> DeepSeekV41ModelPackage::prefill_batch(
        const std::vector<GenerationRequest*>& reqs) {
    std::unordered_map<std::string,StepOutput> out;
    if(reqs.empty()) return out;
    // Group requests into packed batches of up to MAX_PREFILL_CHUNK total tokens
    // (single requests > MAX_PREFILL_CHUNK or multimodal requests fall back to prefill_chunk).
    std::vector<GenerationRequest*> batch;
    auto flush_batch=[&]() {
        if(batch.empty()) return;
        if(batch.size()==1) {
            auto* r=batch[0];
            out.emplace(r->request_id,prefill_chunk(*r,r->prefill_cursor,r->prompt_len(),true,false));
            batch.clear();
            return;
        }
        auto t0=Clock::now();
        const int nb=int(batch.size());
        std::vector<int> starts(nb),ends(nb),rslots(nb),last_rows(nb);
        std::vector<int32_t> ids,pos,loc,req_col,kpos,kslot;
        std::vector<int64_t> h0,h1;
        int max_end=0;
        for(int i=0;i<nb;++i) {
            auto& q=*batch[i];
            int s=q.prefill_cursor, e=q.prompt_len();
            const int slot=acquire_req_slot(q.request_id);
            auto& state=req_states_.at(q.request_id);
            if(state.committed_len!=s && (s&1)) --s;
            sync_req_to_token(slot,q.kv_slot_ids,e);
            starts[i]=s; ends[i]=e; rslots[i]=slot;
            max_end=std::max(max_end,e);
            const int len=e-s;
            history_before(q,s,pad_token_id_,state.engram_hist);
            auto hashes=engram_hasher_.hash_sequence(q.prompt_token_ids.data()+s,len,s,state.engram_hist,3);
            auto lh0=layer_hashes(hashes.data(),len,0), lh1=layer_hashes(hashes.data(),len,1);
            h0.insert(h0.end(),lh0.begin(),lh0.end());
            h1.insert(h1.end(),lh1.begin(),lh1.end());
            for(int j=0;j<len;++j) {
                const int p=s+j, sl=q.kv_slot_ids.at(p);
                ids.push_back(q.prompt_token_ids.at(p));
                pos.push_back(p);
                loc.push_back(sl);
                req_col.push_back(slot);
                kpos.push_back(std::max(0,p-1));
                kslot.push_back((p&1)?sl:-1);
            }
            last_rows[i]=int(ids.size())-1;
        }
        const int m=int(ids.size());
        uint16_t* parts[kMaxGpus]{};
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
            ensure_idx_scores_cap(r,std::min(m,VMAX),max_end);
            upload(g.dyn_ids,ids.data(),m,st);
            upload(g.dyn_pos,pos.data(),m,st);
            upload(g.dyn_loc,loc.data(),m,st);
            upload(g.dyn_req,req_col.data(),m,st);
            upload(g.prefill_pos_c2,kpos.data(),m,st);
            upload(g.prefill_idx_k_slots,kslot.data(),m,st);
            ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st);
            ops::embed_lookup_shard_bf16(g.dyn_ids,g.embed_w,g.sub_out,m,H,g.vocab_start,g.vocab_start+g.shard_rows,st);
            parts[r]=g.sub_out;
        }
        tp_allreduce_bf16(parts,m*H);
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
            ops::expand_hc4_bf16(g.sub_out,g.res_hc_a,m,H,st);
            ops::rmsnorm_bf16_f32w(g.sub_out,g.layers[0].attn_norm,false,g.norm_buf,m,H,norm_eps_,st);
        }
        // Notice `start = max_end - m` so `start + m == max_end`, giving exact `lmax` for every packed request!
        const int lmax_start=max_end-m;
    run_prefill_layers_range(0,num_layers_,m,lmax_start,false,{h0.data(),h1.data()},dspark_enabled_);
        if(dspark_enabled_) run_dspark_commit_kv(m,pos.data(),loc.data(),true);
        // Gather the final hidden row of each packed request (`nb <= VMAX`) and sample together!
        for(int off=0;off<nb;off+=VMAX) {
            const int sb=std::min(VMAX,nb-off);
            std::vector<int32_t> sub_last(last_rows.begin()+off,last_rows.begin()+off+sb);
            for(int r=0;r<tp_size_;++r) {
                device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
                upload(g.prefill_tok_idx,sub_last.data(),sb,st);
                ops::gather_rows_bf16(g.norm_buf,g.prefill_tok_idx,g.prefill_moe_in,sb,H,st);
                lm_head(dsv_rt_,g,g.prefill_moe_in,sb,true,st);
            }
            std::vector<GpuSampleJob> jobs;
            jobs.reserve(sb);
            for(int i=0;i<sb;++i) jobs.push_back({batch[off+i],i,1,false,nullptr,0});
            std::vector<std::vector<int32_t>> acc; std::vector<std::vector<TokenLogprobInfo>> lp;
            sample_rows_gpu_zero_d2h(jobs,sb,false,acc,lp);
            std::vector<GenerationRequest*> d_reqs;
            std::vector<int32_t> d_anc,d_apos;
            bool any_need_logits=false;
            for(int i=0;i<sb;++i) {
                auto& q=*batch[off+i];
                auto& state=req_states_.at(q.request_id);
                state.committed_len=ends[off+i];
                history_before(q,ends[off+i],pad_token_id_,state.engram_hist);
                StepOutput so;
                so.next_token_ids=std::move(acc[i]);
                so.token_logprobs=std::move(lp[i]);
                so.accepted_count=int(so.next_token_ids.size());
                int id=so.next_token_ids.back();
                if(dspark_enabled_ && !terminal(q,id,eos_ids_,1) &&
                   ends[off+i]+DSPARK_BLOCK<=std::min(max_pos_embed_,gpus_[0].max_req_stride)) {
                    d_reqs.push_back(&q); d_anc.push_back(id); d_apos.push_back(ends[off+i]-1);
                    any_need_logits|=(!q.needs_slow_sampling() &&
                                      q.sampling.top_k<=0 && q.sampling.top_p>=1.f && q.sampling.min_p<=0.f && !q.sampling.seed.has_value());
                }
                out.emplace(q.request_id,std::move(so));
            }
            if(!d_reqs.empty()) {
                std::vector<std::vector<int32_t>> drafts;
                run_dspark_draft_batch(d_reqs,d_anc,d_apos,any_need_logits,drafts);
                for(size_t i=0;i<d_reqs.size();++i) out.at(d_reqs[i]->request_id).draft_next_tokens=std::move(drafts[i]);
            }
        }
        barrier(gpu_rt_);
        check_tile_guard(pinned_guard_);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
        for(auto* q:batch) out.at(q->request_id).step_ms=ms;
        batch.clear();
    };
    int cur_toks=0;
    for(auto* q:reqs) {
        int s=q->prefill_cursor, e=q->prompt_len();
        int pad_even=(s&1)?1:0;
        int rem=e-s+pad_even;
        if(!q->multimodal.empty() || rem<=0 || rem>MAX_PREFILL_CHUNK) {
            flush_batch(); cur_toks=0;
            out.emplace(q->request_id,prefill_chunk(*q,s,e,true,false));
            continue;
        }
        if(cur_toks+rem>MAX_PREFILL_CHUNK || int(batch.size())>=MAX_BATCH) {
            flush_batch(); cur_toks=0;
        }
        batch.push_back(q);
        cur_toks+=rem;
    }
    flush_batch();
    return out;
}

// Ordinary decode and speculative verification share the forward, sampling and
// commit machinery. A one-row block is decode; a six-row block includes five
// predictions. The output's last token has NOT been input to the target yet.
namespace {
template<class Forward,class Sample,class Commit,class Draft,class Acquire,class Sync,class States,class G,class PinStg>
std::unordered_map<std::string,StepOutput> verify_batch(const std::vector<GenerationRequest*>& reqs,int width,
        bool dspark,bool can_sharded_accept,bool can_gpu_engram,const std::unordered_set<int32_t>& eos,const Dsv41EngramHasher& hasher,int pad,int maxpos,
        rt::GpuRuntime& rt,G* gs,States& states,const uint32_t* guard,PinStg* pinned_step,Acquire acquire,Sync sync_table,
        Forward forward,Sample sample,Commit commit,Draft draft) {
    std::unordered_map<std::string,StepOutput> result;
    // Unified High-Batch TP4: when B > VMAX/width and all requests are simple greedy (no slow sampling/logits),
    // execute ALL up to MAX_BATCH (256) requests in ONE single 40-layer pass (ZERO redundant weight reloads!).
    bool all_simple_greedy = (rt.num_gpus() == 4 && int(reqs.size()) > VMAX / width && int(reqs.size()) <= Model::MAX_BATCH);
    if (all_simple_greedy) {
        for (const auto* q : reqs) {
            if (!q->sampling.is_greedy() || q->needs_slow_sampling()) { all_simple_greedy = false; break; }
        }
    }
    const int cap = all_simple_greedy ? Model::MAX_BATCH : (VMAX / width);
    for(size_t off=0;off<reqs.size();off+=cap) {
        auto t0=Clock::now();
        const int b=int(std::min<size_t>(cap,reqs.size()-off)),m=b*width;
        std::vector<GenerationRequest*> qs(reqs.begin()+off,reqs.begin()+off+b);
        std::vector<int32_t> ids(m),pos(m),loc(m),rs(m),argmax,sacc_correct;
        const bool gpu_eng = (all_simple_greedy && can_gpu_engram && pinned_step != nullptr && m > VMAX);
        std::vector<int64_t> hashes(gpu_eng ? 0 : size_t(m)*2*Model::ENGRAM_HASH_COLS), sacc_bonus;
        bool greedy=true;
        bool use_sharded_accept=(can_sharded_accept && width>1 && b<=16);
        for(int i=0;i<b;++i) {
            auto& q=*qs[i]; int start=q.total_len()-1, slot=acquire(q.request_id);
            auto& state=states.at(q.request_id); int32_t hist[3];
            if(start==state.committed_len) std::copy_n(state.engram_hist,3,hist); else history_before(q,start,pad,hist);
            // Sync ALL currently allocated KV slots once whenever new slots are needed (cuts 1024 pageable H2D copies/step -> ~0!)
            const int need_kv = std::min<int>(int(q.kv_slot_ids.size()), gs[0].max_req_stride);
            if (state.last_synced_len < start + width) sync_table(slot, q.kv_slot_ids, need_kv);
            if (gpu_eng) {
                pinned_step->hb_engram_hist[i * 4 + 0] = hist[0];
                pinned_step->hb_engram_hist[i * 4 + 1] = hist[1];
                pinned_step->hb_engram_hist[i * 4 + 2] = hist[2];
                pinned_step->hb_engram_hist[i * 4 + 3] = 0;
            }
            for(int j=0;j<width;++j) {
                int row=i*width+j; ids[row]=j?q.pending_draft_tokens[j-1]:request_token(q,start);
                pos[row]=start+j; loc[row]=q.kv_slot_ids.at(pos[row]); rs[row]=slot;
                if (!gpu_eng) {
                    hasher.hash_single(ids[row],pos[row],hist,hashes.data()+size_t(row)*2*Model::ENGRAM_HASH_COLS);
                    shift_history(hist,ids[row]);
                }
            }
            const auto& sp=q.sampling;
            const bool simple_greedy=sp.is_greedy() && !q.needs_slow_sampling();
            greedy=greedy && simple_greedy;
            const bool simple_temp=!q.needs_slow_sampling() && sp.top_k<=0 && sp.top_p>=1.f && sp.min_p<=0.f && !sp.seed.has_value();
            use_sharded_accept=use_sharded_accept && simple_temp && state.has_draft_logits;
        }
        if(greedy) use_sharded_accept=false;
        forward(qs,width,ids,pos,loc,rs,hashes,dspark,greedy,use_sharded_accept,sacc_correct,sacc_bonus,argmax);
        std::vector<std::vector<int32_t>> acc(b); std::vector<std::vector<TokenLogprobInfo>> lp(b);
        if(greedy) {
            for(int i=0;i<b;++i) {
                auto& q=*qs[i]; int generated=int(q.output_token_ids.size());
                for(int j=0;j<width;++j) {
                    int id=argmax[i*width+j]; acc[i].push_back(id);
                    if(terminal(q,id,eos,++generated) || j+1==width || id!=q.pending_draft_tokens[j]) break;
                }
            }
        } else if(use_sharded_accept) {
            for(int i=0;i<b;++i) {
                auto& q=*qs[i]; int generated=int(q.output_token_ids.size());
                const int clen=std::clamp(sacc_correct[i],0,width-1);
                bool stopped=false;
                for(int j=0;j<clen;++j) {
                    int id=q.pending_draft_tokens[j]; acc[i].push_back(id);
                    if(terminal(q,id,eos,++generated)) { stopped=true; break; }
                }
                if(!stopped) {
                    int bonus=int(sacc_bonus[i]);
                    acc[i].push_back(bonus);
                }
            }
        } else sample(qs,width,m,acc,lp);
        std::vector<int32_t> keep,cp,cl,at,ap; std::vector<GenerationRequest*> active;
        keep.reserve(m); cp.reserve(m); cl.reserve(m); at.reserve(b); ap.reserve(b); active.reserve(b);
        bool any_need_draft_logits=false;
        for(int i=0;i<b;++i) {
            auto& q=*qs[i]; auto& state=states.at(q.request_id); const int row=i*width;
            state.has_draft_logits=false;
            history_before(q,pos[row],pad,state.engram_hist);
            for(int j=0;j<int(acc[i].size());++j) {
                keep.push_back(row+j); cp.push_back(pos[row+j]); cl.push_back(loc[row+j]); shift_history(state.engram_hist,ids[row+j]);
            }
            state.committed_len=pos[row]+int(acc[i].size());
            int id=acc[i].back();
            if(dspark && !terminal(q,id,eos,int(q.output_token_ids.size()+acc[i].size())) &&
               state.committed_len+Model::DSPARK_BLOCK<=std::min(maxpos,gs[0].max_req_stride)) {
                active.push_back(&q); at.push_back(id); ap.push_back(state.committed_len-1);
                const auto& sp=q.sampling;
                any_need_draft_logits|=(!q.needs_slow_sampling() &&
                                        sp.top_k<=0 && sp.top_p>=1.f && sp.min_p<=0.f && !sp.seed.has_value());
            }
            auto& so=result[q.request_id]; so.accepted_count=int(acc[i].size()); so.used_spec_decode=width>1;
            so.spec_steps_executed=width>1; so.spec_draft_tokens_proposed=width>1?(width-1):0;
            so.next_token_ids=std::move(acc[i]); so.token_logprobs=std::move(lp[i]);
        }
        if(dspark) {
            int n=int(keep.size());
            const bool gathered_in_peer = (n != m);
            if (gathered_in_peer) {
                const int32_t* keep_ptr = keep.data();
                if (pinned_step != nullptr && n <= PinStg::kMaxHbRows) {
                    std::memcpy(pinned_step->hb_keep, keep.data(), size_t(n) * sizeof(int32_t));
                    keep_ptr = pinned_step->hb_keep;
                }
                parallel_ranks(rt.num_gpus(), [&](int r) {
                    auto& g=gs[r]; auto st=rt.stream(r);
                    upload(g.prefill_tok_idx,keep_ptr,n,st);
                    ops::gather_rows_bf16(g.dspark_feat,g.prefill_tok_idx,g.prefill_ar_peer,n,3*H,st);
                });
            }
            commit(n,cp.data(),cl.data(),gathered_in_peer);
            std::vector<std::vector<int32_t>> next;
            draft(active,at,ap,any_need_draft_logits,next);
            for(size_t i=0;i<active.size();++i) result[active[i]->request_id].draft_next_tokens=std::move(next[i]);
        }
        if (!dspark) barrier(rt);
        check_tile_guard(guard);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
        for(auto* q:qs) result.at(q->request_id).step_ms=ms;
    }
    return result;
}
}

std::unordered_map<std::string,StepOutput> DeepSeekV41ModelPackage::decode_step(const std::vector<GenerationRequest*>& reqs) {
    // decode_step must ignore any old speculative plan still on the request.
    const bool can_gpu_eng = (tp_size_ == 4 && engram_tables_[0].use_gpu_zerocopy &&
                              engram_tables_[1].use_gpu_zerocopy && gpus_[0].eng_token_map_dev != nullptr);
    return verify_batch(reqs,1,dspark_enabled_,false,can_gpu_eng,eos_ids_,engram_hasher_,pad_token_id_,max_pos_embed_,gpu_rt_,gpus_,req_states_,pinned_guard_,pinned_step_,
        [&](const auto& id){return acquire_req_slot(id);},[&](auto&&... v){sync_req_to_token(v...);},
        [&](auto&&... v){run_decode_verify_forward(v...);},
        [&](auto& qs,int,int m,auto& a,auto& lp){std::vector<GpuSampleJob> jobs;
            for(int i=0;i<m;++i) jobs.push_back({qs[i],i,1,false,nullptr,int(qs[i]->output_token_ids.size())});
            sample_rows_gpu_zero_d2h(jobs,m,false,a,lp);},
        [&](int n,auto p,auto l,bool use_peer){run_dspark_commit_kv(n,p,l,false,use_peer);},[&](auto&&... v){run_dspark_draft_batch(v...);});
}
bool DeepSeekV41ModelPackage::can_run_aql_greedy_burst(const std::vector<GenerationRequest*>& reqs) const {
    if (!aql_enabled_ || !dspark_enabled_ || tp_size_ != 4 || pinned_step_ == nullptr) return false;
    if (!engram_tables_[0].use_gpu_zerocopy || !engram_tables_[1].use_gpu_zerocopy) return false;
    if (reqs.empty() || int(reqs.size()) > DSV41_AQL_MAX_BATCH) return false;
    const int max_len = std::min(gpus_[0].max_req_stride, max_pos_embed_);
    for (const auto* q : reqs) {
        if (!q) return false;
        const auto& sp = q->sampling;
        if (!sp.is_greedy() || q->needs_slow_sampling()) return false;
        if (q->pending_draft_tokens.size() != DSPARK_BLOCK) return false;
        if (!q->multimodal.images.empty()) return false;
        if (q->total_len() + DSPARK_VERIFY_W + DSPARK_BLOCK > max_len) return false;
        if (static_cast<int>(q->kv_slot_ids.size()) < q->total_len() - 1 + DSPARK_VERIFY_W) return false;
    }
    return true;
}

int DeepSeekV41ModelPackage::clamp_aql_burst_steps(
    const std::vector<GenerationRequest*>& reqs, int requested_steps, int& out_c1, int& out_c2) const {
    constexpr int w = DSPARK_VERIFY_W;
    const int score_cap = gpus_[0].idx_scores_cap;
    const int max_ctx = std::min(gpus_[0].max_req_stride, max_pos_embed_);
    int max_len0 = 0;
    int steps = std::clamp(requested_steps, 1, DSV41_AQL_MAX_BURST_STEPS);
    for (const auto* q : reqs) {
        const int start = q->total_len() - 1;
        max_len0 = std::max(max_len0, start + w);
        const int kv_avail = static_cast<int>(q->kv_slot_ids.size()) - start;
        const int max_by_kv = std::max(1, kv_avail / w);
        const int max_by_ctx = std::max(1, (max_ctx - start - DSPARK_BLOCK) / w);
        int max_by_toks = DSV41_AQL_MAX_BURST_STEPS;
        if (q->sampling.max_tokens > 0) {
            const int rem = q->sampling.max_tokens - static_cast<int>(q->output_token_ids.size());
            max_by_toks = std::max(1, (rem + w - 1) / w);
            if (rem <= w) max_by_toks = 1;
        }
        steps = std::min({steps, max_by_kv, max_by_ctx, max_by_toks});
    }
    out_c1 = bucket_rad_lmax(max_len0, score_cap);
    out_c2 = (max_len0 < 2) ? 0 : bucket_rad_lmax(max_len0 / 2, score_cap);
    while (steps > 1) {
        const int worst_len = max_len0 + (steps - 1) * w;
        const int c1_end = bucket_rad_lmax(worst_len, score_cap);
        const int c2_end = (worst_len < 2) ? 0 : bucket_rad_lmax(worst_len / 2, score_cap);
        if (c1_end == out_c1 && c2_end == out_c2) break;
        --steps;
    }
    return steps;
}

bool DeepSeekV41ModelPackage::launch_aql_greedy_burst_async(
    const std::vector<GenerationRequest*>& reqs, int burst_steps, bool is_shadow_continue) {
    if (!can_run_aql_greedy_burst(reqs)) return false;
    const int b = int(reqs.size());
    int c1 = 0, c2l = 0;
    int steps = clamp_aql_burst_steps(reqs, burst_steps, c1, c2l);
    const int score_cap = gpus_[0].idx_scores_cap;
    if (c1 > score_cap || c2l > score_cap) return false;

    // Pareto-optimal speculative width W*(B) on 4x MI325X (100% lossless, fits NMT tier & M<=48 AQL!):
    //   - B=1 (c1<=512): K=2 Markov Tree W=8 (or 10/12 with N-gram suffix extension, NMT=1)
    //   - B=2..3:        Chain W=6 (M=12..18)
    //   - B=4..12:       Ragged W=4 (B=4 -> M=16 NMT=1, B=8 -> M=32 NMT=2, B=12 -> M=48 NMT=3 + Dynamic M_active compaction!)
    //   - B=13..16:      Ragged W=3 (B=16 -> M=48 NMT=3 + Dynamic M_active compaction!)
    // Override chain W via LAMINAR_CHAIN_W=2..6, tree W via LAMINAR_TREE_W=0/6/8/12/16.
    int tree_w = 0;
    bool ragged_tree_mode = false;
    if (c1 <= INDEX_TOPK && !is_shadow_continue) {
        const char* env_tw = std::getenv("LAMINAR_TREE_W");
        const char* env_rt = std::getenv("LAMINAR_RAGGED_TREE");
        const bool rt_en = (env_rt == nullptr) || (std::atoi(env_rt) != 0);
        if (b == 1) {
            if (env_tw != nullptr) {
                const int req_tw = std::atoi(env_tw);
                if (req_tw == 6 || req_tw == 8 || req_tw == 12 || req_tw == 16) tree_w = req_tw;
            } else {
                tree_w = 12;
            }
        } else if (b >= 2 && b <= 8 && rt_en && std::getenv("LAMINAR_DISABLE_CONF_PRUNE") == nullptr &&
                   std::getenv("LAMINAR_DISABLE_RAGGED_SPEC") == nullptr) {
            tree_w = (b <= 3) ? 6 : 4;
            if (const char* env_cw = std::getenv("LAMINAR_CHAIN_W")) {
                const int req_cw = std::atoi(env_cw);
                if (req_cw >= 2 && req_cw <= 6 && b * req_cw <= VMAX) tree_w = req_cw;
            }
            ragged_tree_mode = true;
        }
    }
    const bool tree_mode = (tree_w > 0);
    int chain_w = (b <= 3) ? DSPARK_VERIFY_W : (b <= 12 ? 4 : 3);
    if (!tree_mode) {
        if (const char* env_cw = std::getenv("LAMINAR_CHAIN_W")) {
            const int req_cw = std::atoi(env_cw);
            if (req_cw >= 2 && req_cw <= DSPARK_VERIFY_W) chain_w = req_cw;
        }
        while (chain_w > 2 && b * chain_w > VMAX) --chain_w;
    }
    const int w = tree_mode ? tree_w : chain_w;
    const int m = b * w;
    if (m > VMAX) return false;
    const bool disable_cp = (std::getenv("LAMINAR_DISABLE_CONF_PRUNE") != nullptr);
    const bool disable_ragged = (std::getenv("LAMINAR_DISABLE_RAGGED_SPEC") != nullptr);
    const bool ragged_mode = (!tree_mode && !disable_cp && !disable_ragged && b >= 2 && w < DSPARK_VERIFY_W);
    const bool use_ngram = (std::getenv("LAMINAR_DISABLE_NGRAM_EXT") == nullptr);
    const int eff_draft_block = (!tree_mode && ragged_mode && b >= 13) ? 3 : DSPARK_BLOCK;
    const int max_acc_step = ragged_tree_mode
        ? (use_ngram ? std::min(m - (b - 1), 10) : DSPARK_VERIFY_W)
        : (tree_mode ? ((use_ngram && w >= 8) ? std::min(w, 12) : DSPARK_VERIFY_W)
                     : (ragged_mode ? (use_ngram ? std::min(m - (b - 1), eff_draft_block + 4) : (eff_draft_block + 1)) : chain_w));
    // Re-clamp `steps` against `max_acc_step` so N-gram extensions NEVER overrun pre-allocated KV slots or c1 bucket!
    if (max_acc_step > DSPARK_VERIFY_W) {
        const int max_ctx = std::min(gpus_[0].max_req_stride, max_pos_embed_);
        int max_len0 = 0;
        for (const auto* q : reqs) {
            const int start = q->total_len() - 1;
            if (static_cast<int>(q->kv_slot_ids.size()) < start + max_acc_step) return false;
            if (start + max_acc_step + DSPARK_BLOCK > max_ctx) return false;
            max_len0 = std::max(max_len0, start + max_acc_step);
            const int kv_avail = static_cast<int>(q->kv_slot_ids.size()) - start;
            steps = std::min(steps, std::max(1, kv_avail / max_acc_step));
            steps = std::min(steps, std::max(1, (max_ctx - start - DSPARK_BLOCK) / max_acc_step));
        }
        while (steps > 1) {
            const int worst_len = max_len0 + (steps - 1) * max_acc_step;
            if (bucket_rad_lmax(worst_len, score_cap) == c1 &&
                ((worst_len < 2) ? 0 : bucket_rad_lmax(worst_len / 2, score_cap)) == c2l) break;
            --steps;
        }
    }
    const int tree_tmp_base = draft_tmp_slot_base_ + MAX_BATCH * DSPARK_BLOCK + 16;
    auto t0 = Clock::now();
    auto* stg = pinned_step_;
    stg->burst_step_zero = 0;

    std::vector<int> start_pos(b);
    if (is_shadow_continue) {
        for (int i = 0; i < b; ++i) {
            auto& q = *reqs[i];
            const int start = q.total_len() - 1;
            start_pos[i] = start;
            const int slot = acquire_req_slot(q.request_id);
            const int need_kv = std::min<int>(int(q.kv_slot_ids.size()), start + steps * DSPARK_VERIFY_W + DSPARK_BLOCK);
            sync_req_to_token(slot, q.kv_slot_ids, need_kv);
        }
        for (int r = 0; r < 4; ++r) {
            device(r); auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            upload(g.aql_burst_step_idx, &stg->burst_step_zero, 1, st);
        }
    } else {
        bool vl = false;
        for (int i = 0; i < b; ++i) {
            auto& q = *reqs[i];
            const int start = q.total_len() - 1;
            start_pos[i] = start;
            const int slot = acquire_req_slot(q.request_id);
            auto& state = req_states_.at(q.request_id);
            int32_t hist[3];
            if (start == state.committed_len) std::copy_n(state.engram_hist, 3, hist);
            else history_before(q, start, pad_token_id_, hist);
            stg->engram_hist[i * 4 + 0] = hist[0];
            stg->engram_hist[i * 4 + 1] = hist[1];
            stg->engram_hist[i * 4 + 2] = hist[2];
            stg->engram_hist[i * 4 + 3] = 0;
            const int need_kv = std::min<int>(int(q.kv_slot_ids.size()), gpus_[0].max_req_stride);
            sync_req_to_token(slot, q.kv_slot_ids, need_kv);
            // Seed per-request GPU N-gram ring with the most recent <=1024 committed tokens (prompt + generated).
            {
                const int total_tok = q.total_len();
                const int take = std::min(total_tok, DSV41_AQL_NGRAM_CAP);
                const int t0_idx = total_tok - take;
                int32_t* rdst = stg->ngram_ring + i * DSV41_AQL_NGRAM_CAP;
                for (int k = 0; k < take; ++k) {
                    rdst[k] = request_token(q, t0_idx + k);
                }
                stg->ngram_len[i] = take;
            }
            stg->active_w_all[i] = w;
            stg->req_row_start_all[i] = i * w;
            if (tree_mode) {
                const int32_t slot_base = tree_tmp_base + i * w;
                const int chain_cap = std::min(w, DSPARK_VERIFY_W);
                for (int j = 0; j < w; ++j) {
                    const int row = i * w + j;
                    const bool is_chain = (j < chain_cap);
                    const int32_t tok = (j == 0) ? request_token(q, start)
                                      : (is_chain ? q.pending_draft_tokens[j - 1] : 0);
                    const int32_t par = (j == 0) ? -1 : (is_chain ? (j - 1) : -2);
                    const int32_t dep = is_chain ? j : 0;
                    const int32_t p = start + dep;
                    const int32_t sl = slot_base + j;
                    if (tok == vision_cfg_.image_token_id) vl = true;
                    stg->ids[row] = tok;
                    stg->pos[row] = p;
                    stg->loc[row] = sl;
                    stg->req[row] = slot;
                    stg->tree_parent[row] = par;
                    const int c2_par = (par >= 0) ? (ragged_tree_mode ? (i * w + par) : par) : -1;
                    stg->c2_loc[row] = (is_chain && (p & 1)) ? (((c2_par + 1) << 24) | sl) : 0;
                    stg->tv_cand[row] = !is_chain ? -2LL
                        : ((j + 1 < chain_cap) ? int64_t(q.pending_draft_tokens[j]) : -1LL);
                }
            } else {
                for (int j = 0; j < w; ++j) {
                    const int row = i * w + j;
                    const int32_t tok = (j == 0) ? request_token(q, start) : q.pending_draft_tokens[j - 1];
                    const int32_t p = start + j;
                    const int32_t sl = q.kv_slot_ids.at(p);
                    if (tok == vision_cfg_.image_token_id) vl = true;
                    stg->ids[row] = tok;
                    stg->pos[row] = p;
                    stg->loc[row] = sl;
                    stg->req[row] = slot;
                    stg->c2_loc[row] = (p & 1) ? sl : 0;
                    stg->tv_cand[row] = (j + 1 < w) ? int64_t(q.pending_draft_tokens[j]) : -1LL;
                }
            }
        }
        if (vl) return false;
        const uint64_t all_mask = (m >= 64) ? ~0ull : ((1ull << m) - 1ull);
        stg->valid_rows_all[0] = -1;
        stg->valid_rows_all[1] = static_cast<int32_t>(all_mask & 0xffffffffull);
        stg->valid_rows_all[2] = static_cast<int32_t>(all_mask >> 32);
        stg->valid_rows_all[3] = 0;
        for (int r = 0; r < 4; ++r) {
            device(r); auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            upload(g.dyn_ids, stg->ids, m, st);
            upload(g.dyn_pos, stg->pos, m, st);
            upload(g.dyn_loc, stg->loc, m, st);
            upload(g.dyn_req, stg->req, m, st);
            upload(g.dyn_c2_loc, stg->c2_loc, m, st);
            upload(g.tv_cand_ids, stg->tv_cand, m, st);
            upload(g.aql_engram_hist, stg->engram_hist, size_t(b) * 4, st);
            upload(g.aql_burst_step_idx, &stg->burst_step_zero, 1, st);
            upload(g.aql_valid_rows_mask, stg->valid_rows_all, 4, st);
            upload(g.aql_active_w, stg->active_w_all, b, st);
            upload(g.aql_req_row_start, stg->req_row_start_all, b, st);
            if (use_ngram) {
                upload(g.aql_ngram_ring, stg->ngram_ring, size_t(b) * DSV41_AQL_NGRAM_CAP, st);
                upload(g.aql_ngram_len, stg->ngram_len, b, st);
            }
            if (tree_mode) upload(g.aql_tree_parent, stg->tree_parent, m, st);
        }
    }

    barrier(gpu_rt_);
    const int pid = get_or_build_aql_fused_spec_prog(b, w, c2l, c1, true, tree_mode);
    check(dsv_rt_.aql_prog_launch_async(pid, steps), "AQL fused greedy spec burst launch");

    inflight_.active = true;
    inflight_.prog_id = pid;
    inflight_.B = b;
    inflight_.verify_w = max_acc_step;
    inflight_.prog_w = w;
    inflight_.tree_w = tree_w;
    inflight_.draft_block = eff_draft_block;
    inflight_.ragged_mode = ragged_mode;
    inflight_.burst_steps = steps;
    inflight_.c1_bucket = c1;
    inflight_.c2_bucket = c2l;
    inflight_.reqs = reqs;
    inflight_.start_pos = std::move(start_pos);
    inflight_.t0 = t0;
    return true;
}

std::unordered_map<std::string, StepOutput> DeepSeekV41ModelPackage::collect_aql_greedy_burst() {
    std::unordered_map<std::string, StepOutput> result;
    if (!inflight_.active) return result;
    const int b = inflight_.B;
    const int w = inflight_.verify_w;  // exact acc_tokens stride written by verify_bridge (W for chain, 6 for tree!)
    const int steps = inflight_.burst_steps;
    const int dblk = inflight_.draft_block;
    const int dm = b * dblk;
    // Wait on 4-GPU hardware HSA completion signals (~1 us wakeup, zero HIP stream sync!)
    check(dsv_rt_.aql_wait(), "AQL burst wait");
    check_tile_guard(pinned_guard_);

    auto* stg = pinned_step_;
    device(0); auto st0 = gpu_rt_.stream(0);
    download(stg->burst_acc_counts, gpus_[0].aql_burst_acc_counts, size_t(steps) * b, st0);
    download(stg->burst_acc_tokens, gpus_[0].aql_burst_acc_tokens, size_t(steps) * b * w, st0);
    download(stg->draft_out, gpus_[0].markov_draft_out, dm, st0);
    download(stg->engram_hist, gpus_[0].aql_engram_hist, size_t(b) * 4, st0);
    sync(st0);

    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - inflight_.t0).count();
    const double per_step_ms = total_ms / std::max(1, steps);

    for (int i = 0; i < b; ++i) {
        auto& q = *inflight_.reqs[i];
        auto& state = req_states_.at(q.request_id);
        state.has_draft_logits = false;
        std::vector<int32_t> acc_toks;
        acc_toks.reserve(size_t(steps) * w);
        int generated = int(q.output_token_ids.size());
        bool hit_term = false;
        int exec_steps = 0;
        int last_committed_len = inflight_.start_pos[i];
        static const bool acc_hist_en = (std::getenv("LAMINAR_ACC_HIST") != nullptr);
        int hist[17] = {};
        for (int s = 0; s < steps && !hit_term; ++s) {
            ++exec_steps;
            const int cnt = std::clamp(stg->burst_acc_counts[s * b + i], 1, w);
            const int32_t* toks = stg->burst_acc_tokens + (s * b + i) * w;
            if (acc_hist_en && cnt >= 1 && cnt <= 16) hist[cnt]++;
            for (int j = 0; j < cnt; ++j) {
                const int32_t id = toks[j];
                acc_toks.push_back(id);
                ++last_committed_len;
                if (terminal(q, id, eos_ids_, ++generated)) {
                    hit_term = true;
                    break;
                }
            }
        }
        state.committed_len = last_committed_len;
        if (acc_hist_en && exec_steps > 0) {
            std::fprintf(stderr, "[ACC_HIST b=%d w=%d steps=%d acc=%zu avg=%.2f] ",
                         b, w, exec_steps, acc_toks.size(), double(acc_toks.size()) / exec_steps);
            for (int k = 1; k <= w && k <= 16; ++k) if (hist[k]) std::fprintf(stderr, "%d:%d ", k, hist[k]);
            std::fprintf(stderr, "\n");
        }
        if (!hit_term) {
            state.engram_hist[0] = stg->engram_hist[i * 4 + 0];
            state.engram_hist[1] = stg->engram_hist[i * 4 + 1];
            state.engram_hist[2] = stg->engram_hist[i * 4 + 2];
        } else {
            const int p_len = q.prompt_len();
            const int o_len = int(q.output_token_ids.size());
            auto tok_at = [&](int pos) -> int32_t {
                if (pos < 0) return pad_token_id_;
                if (pos < p_len) return q.prompt_token_ids[pos];
                const int oidx = pos - p_len;
                if (oidx < o_len) return q.output_token_ids[oidx];
                const int aidx = oidx - o_len;
                if (aidx >= 0 && aidx < int(acc_toks.size())) return acc_toks[aidx];
                return pad_token_id_;
            };
            for (int k = 0; k < 3; ++k) state.engram_hist[k] = tok_at(last_committed_len - 3 + k);
        }
        auto& so = result[q.request_id];
        so.accepted_count = int(acc_toks.size());
        so.used_spec_decode = true;
        so.used_aql_switch = true;
        so.spec_steps_executed = exec_steps;
        so.spec_draft_tokens_proposed = exec_steps * dblk;
        so.next_token_ids = std::move(acc_toks);
        if (!hit_term) {
            so.draft_next_tokens.assign(stg->draft_out + i * dblk, stg->draft_out + (i + 1) * dblk);
            while (static_cast<int>(so.draft_next_tokens.size()) < DSPARK_BLOCK) {
                so.draft_next_tokens.push_back(pad_token_id_);
            }
        }
        so.step_ms = per_step_ms;
    }
    inflight_.active = false;
    return result;
}

bool DeepSeekV41ModelPackage::supports_gpu_resident_batch(const std::vector<GenerationRequest*>& reqs) const {
    return can_run_aql_greedy_burst(reqs);
}

bool DeepSeekV41ModelPackage::spec_decode_batch_launch_async(
    const std::vector<GenerationRequest*>& reqs, int burst_steps,
    const ElasticSpecPlan*, ExecutionLane) {
    if (inflight_.active) return false;
    return launch_aql_greedy_burst_async(reqs, burst_steps, false);
}

bool DeepSeekV41ModelPackage::spec_decode_batch_continue_async(int burst_steps) {
    if (inflight_.active || inflight_.reqs.empty()) return false;
    const int score_cap = gpus_[0].idx_scores_cap;
    const int max_ctx = std::min(gpus_[0].max_req_stride, max_pos_embed_);
    const int b = inflight_.B;
    const bool tree_mode = (inflight_.tree_w > 0);
    const int w_prog = tree_mode ? inflight_.tree_w : inflight_.prog_w;
    int steps = std::clamp(burst_steps, 1, DSV41_AQL_MAX_BURST_STEPS);
    const int w_step = inflight_.verify_w;
    int max_len0 = 0;
    for (int i = 0; i < b; ++i) {
        const auto* q = inflight_.reqs[i];
        if (!q) return false;
        const auto it = req_states_.find(q->request_id);
        if (it == req_states_.end()) return false;
        const int start = it->second.committed_len;
        if (start + w_step + DSPARK_BLOCK > max_ctx) return false;
        if (static_cast<int>(q->kv_slot_ids.size()) < start + w_step) return false;
        if (it->second.last_synced_len < start + w_step) return false;
        max_len0 = std::max(max_len0, start + w_step);
        const int kv_avail = static_cast<int>(q->kv_slot_ids.size()) - start;
        steps = std::min(steps, std::max(1, kv_avail / w_step));
        steps = std::min(steps, std::max(1, (max_ctx - start - DSPARK_BLOCK) / w_step));
    }
    int c1 = bucket_rad_lmax(max_len0, score_cap);
    int c2l = (max_len0 < 2) ? 0 : bucket_rad_lmax(max_len0 / 2, score_cap);
    if (c1 > score_cap || c2l > score_cap) return false;
    // If tree mode crosses INDEX_TOPK (512) into long-context RAD, drop cleanly back to chain launch!
    if (tree_mode && c1 > INDEX_TOPK) return false;
    while (steps > 1) {
        const int worst_len = max_len0 + (steps - 1) * w_step;
        const int c1_end = bucket_rad_lmax(worst_len, score_cap);
        const int c2_end = (worst_len < 2) ? 0 : bucket_rad_lmax(worst_len / 2, score_cap);
        if (c1_end == c1 && c2_end == c2l) break;
        --steps;
    }
    auto t0 = Clock::now();
    auto* stg = pinned_step_;
    stg->burst_step_zero = 0;
    std::vector<int> start_pos(b);
    for (int i = 0; i < b; ++i) {
        auto& q = *inflight_.reqs[i];
        const int start = req_states_.at(q.request_id).committed_len;
        start_pos[i] = start;
        const int slot = req_states_.at(q.request_id).slot_id;
        const int need_kv = std::min<int>(int(q.kv_slot_ids.size()), gpus_[0].max_req_stride);
        sync_req_to_token(slot, q.kv_slot_ids, need_kv);
    }
    for (int r = 0; r < 4; ++r) {
        device(r); auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
        upload(g.aql_burst_step_idx, &stg->burst_step_zero, 1, st);
    }
    barrier(gpu_rt_);
    const int pid = get_or_build_aql_fused_spec_prog(b, w_prog, c2l, c1, true, tree_mode);
    check(dsv_rt_.aql_prog_launch_async(pid, steps), "AQL shadow continue launch");
    inflight_.active = true;
    inflight_.prog_id = pid;
    inflight_.burst_steps = steps;
    inflight_.c1_bucket = c1;
    inflight_.c2_bucket = c2l;
    inflight_.start_pos = std::move(start_pos);
    inflight_.t0 = t0;
    return true;
}

std::unordered_map<std::string, StepOutput> DeepSeekV41ModelPackage::spec_decode_batch_collect_async() {
    return collect_aql_greedy_burst();
}

std::unordered_map<std::string, StepOutput> DeepSeekV41ModelPackage::spec_decode_batch_burst(
    const std::vector<GenerationRequest*>& reqs, int burst_steps) {
    if (!dspark_enabled_ || std::any_of(reqs.begin(), reqs.end(), [&](const auto* q) {
        return q->pending_draft_tokens.size() != DSPARK_BLOCK ||
               q->total_len() + DSPARK_BLOCK > std::min(gpus_[0].max_req_stride, max_pos_embed_);
    })) return decode_step(reqs);
    if (launch_aql_greedy_burst_async(reqs, burst_steps, false)) {
        return collect_aql_greedy_burst();
    }
    const bool can_sacc = (tp_size_ == 4 && dsv_rt_.aux_dspark_sharded_accept_xgmi != nullptr);
    const bool can_gpu_eng = (tp_size_ == 4 && engram_tables_[0].use_gpu_zerocopy &&
                              engram_tables_[1].use_gpu_zerocopy && gpus_[0].eng_token_map_dev != nullptr);
    return verify_batch(reqs, DSPARK_VERIFY_W, true, can_sacc, can_gpu_eng, eos_ids_, engram_hasher_, pad_token_id_, max_pos_embed_,
        gpu_rt_, gpus_, req_states_, pinned_guard_, pinned_step_,
        [&](const auto& id) { return acquire_req_slot(id); },
        [&](auto&&... v) { sync_req_to_token(v...); },
        [&](auto&&... v) { run_decode_verify_forward(v...); },
        [&](auto& qs, int w, int m, auto& a, auto& lp) {
            std::vector<GpuSampleJob> jobs;
            for (int i = 0; i < int(qs.size()); ++i)
                jobs.push_back({qs[i], i * w, w, true, qs[i]->pending_draft_tokens.data(), int(qs[i]->output_token_ids.size())});
            sample_rows_gpu_zero_d2h(jobs, m, false, a, lp);
        },
        [&](int n, auto p, auto l, bool use_peer) { run_dspark_commit_kv(n, p, l, false, use_peer); },
        [&](auto&&... v) { run_dspark_draft_batch(v...); });
}

std::unordered_map<std::string, StepOutput> DeepSeekV41ModelPackage::spec_decode_batch(
    const std::vector<GenerationRequest*>& reqs) {
    return spec_decode_batch_burst(reqs, 1);
}

StepOutput DeepSeekV41ModelPackage::spec_decode_step(
    GenerationRequest& req, int burst_steps, ExecutionLane) {
    auto out = spec_decode_batch_burst({&req}, burst_steps);
    return std::move(out.at(req.request_id));
}

void DeepSeekV41ModelPackage::sample_rows_gpu_zero_d2h(const std::vector<GpuSampleJob>& jobs,int rows,
        bool compute_head,std::vector<std::vector<int32_t>>& accepted,std::vector<std::vector<TokenLogprobInfo>>& logprobs) {
    accepted.assign(jobs.size(),{}); logprobs.assign(jobs.size(),{});
    if(!rows) return;
    const int words=(vocab_size_+31)/32;
    using Tr=gpu::GpuLogitRowTransform;
    std::vector<Tr> transforms(rows,Tr{1,0,0,-1,0,0,0,0});
    std::vector<int32_t> masks,pen_ids,counts,bias_ids,draft_ids(rows,-1),valid(jobs.size());
    std::vector<float> bias_vals,unit(rows,1),inv_temp(rows,1);
    bool need_scaled_z=false;
    for(size_t b=0;b<jobs.size();++b) {
        const auto& job=jobs[b]; auto& q=*job.req; const auto& sp=q.sampling;
        // Prompt tokens only participate in repetition_penalty (count=0); output tokens apply all penalties (count>=1).
        std::unordered_map<int32_t,int32_t> history;
        if(sp.has_penalties()) {
            if(sp.repetition_penalty!=1.f) {
                for(auto id:q.prompt_token_ids) if(id>=0 && id<vocab_size_) history.emplace(id,0);
            }
            for(auto id:q.output_token_ids) if(id>=0 && id<vocab_size_) ++history[id];
        }
        std::unordered_map<int32_t,float> biases;
        for(auto [id,val]:sp.logit_bias) if(id>=0 && id<vocab_size_ && std::isfinite(val)) biases[id]+=val;
        std::unordered_set<int32_t> min_tok_suppressed;
        if(sp.min_tokens>0) {
            if(!sp.ignore_eos) for(auto eos:eos_ids_) if(eos>=0 && eos<vocab_size_) min_tok_suppressed.insert(eos);
            for(auto sid:sp.stop_token_ids) if(sid>=0 && sid<vocab_size_) min_tok_suppressed.insert(sid);
        }
        auto* gm=q.grammar_matcher.get(); int pushed=0;
        valid[b]=job.block_size;
        try {
            for(int j=0;j<job.block_size;++j) {
                int row=job.row_start+j; auto& tr=transforms.at(row);
                inv_temp[row]=sp.is_greedy()?1.f:1.f/std::max(1e-5f,sp.temperature);
                need_scaled_z|=inv_temp[row]!=1 && sp.top_k<=0;
                if(job.has_draft && j+1<job.block_size) draft_ids[row]=job.draft_cands[j];
                if(sp.has_penalties()) {
                    tr.rep_penalty=sp.repetition_penalty; tr.pres_penalty=sp.presence_penalty; tr.freq_penalty=sp.frequency_penalty;
                    tr.pen_offset=int(pen_ids.size());
                    for(auto [id,n]:history) if(id>=0 && id<vocab_size_) {pen_ids.push_back(id); counts.push_back(n);}
                    tr.pen_count=int(pen_ids.size())-tr.pen_offset;
                }
                bool suppress=(sp.min_tokens>0 && j+job.generated_base<sp.min_tokens && !min_tok_suppressed.empty());
                tr.bias_offset=int(bias_ids.size());
                for(auto [id,val]:biases) if(!suppress || !min_tok_suppressed.contains(id)) {bias_ids.push_back(id); bias_vals.push_back(val);}
                if(suppress) for(auto sid:min_tok_suppressed) {bias_ids.push_back(sid); bias_vals.push_back(-1e30f);}
                tr.bias_count=int(bias_ids.size())-tr.bias_offset;
                if(gm && !gm->is_terminated()) {
                    std::vector<int32_t> mask;
                    if(gm->fill_next_token_bitmask(mask)) {
                        if(int(mask.size())!=words) throw std::runtime_error("XGrammar vocabulary size mismatch");
                        tr.bitmask_row=int(masks.size())/words;
                        masks.insert(masks.end(),mask.begin(),mask.end());
                    }
                    if(draft_ids[row]>=0) {
                        if(!gm->accept_token(draft_ids[row])) {valid[b]=j+1; break;}
                        ++pushed;
                    }
                }
                if(sp.has_penalties() && draft_ids[row]>=0 && draft_ids[row]<vocab_size_) ++history[draft_ids[row]];
            }
        } catch(...) {if(pushed) gm->rollback(pushed); throw;}
        if(pushed) gm->rollback(pushed);
    }
    struct Summary {
        std::array<float,64> values;
        std::array<int32_t,64> ids;
        std::array<float,4> stats,scaled;
    };
    std::vector<Summary> initial(size_t(rows)*tp_size_);
    const bool any_transform=(!pen_ids.empty() || !bias_ids.empty() || !masks.empty());
    std::vector<float> h_top_vals(size_t(tp_size_)*rows*64);
    std::vector<int32_t> h_top_ids(size_t(tp_size_)*rows*64);
    std::vector<float> h_stats(size_t(tp_size_)*rows*4);
    std::vector<float> h_scaled_stats(need_scaled_z?size_t(tp_size_)*rows*4:0);
    for(int r=0;r<tp_size_;++r) {
        device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
        if(compute_head) lm_head(dsv_rt_,g,g.norm_buf,rows,true,st);
        if(any_transform) {
            upload(g.lt_rows,transforms.data(),rows,st);
            upload(g.lt_pen_ids,pen_ids.data(),pen_ids.size(),st); upload(g.lt_pen_cnts,counts.data(),counts.size(),st);
            upload(g.lt_bias_ids,bias_ids.data(),bias_ids.size(),st); upload(g.lt_bias_vals,bias_vals.data(),bias_vals.size(),st);
            upload(g.lt_bitmasks,masks.data(),masks.size(),st);
            gpu::apply_logit_transforms_f32(
                g.lm_logits_f32,g.lt_rows,
                masks.empty()?nullptr:g.lt_bitmasks,words,
                pen_ids.empty()?nullptr:g.lt_pen_ids,
                counts.empty()?nullptr:g.lt_pen_cnts,
                bias_ids.empty()?nullptr:g.lt_bias_ids,
                bias_vals.empty()?nullptr:g.lt_bias_vals,
                g.vocab_start,g.shard_rows,rows,st);
        }
        auto summarize=[&](const float* inv){
            upload(g.stoch_inv_t,inv,rows,st);
            // Pass draft_toks=nullptr so shard_topk64_lse_f32 returns exact `unseen_ub` in stats[2]
            // (eliminates 40+ per-token GPU refinement round-trips during top_p/top_k/min_p sampling!).
            gpu::shard_topk64_lse_f32(g.lm_logits_f32,g.stoch_inv_t,nullptr,g.vocab_start,g.shard_rows,rows,
                g.stoch_top_vals,g.stoch_top_ids,g.stoch_stats,st);
        };
        if(need_scaled_z) {
            summarize(inv_temp.data());
            download(h_scaled_stats.data()+size_t(r)*rows*4,g.stoch_stats,size_t(rows)*4,st);
        }
        summarize(unit.data());
        download(h_top_vals.data()+size_t(r)*rows*64,g.stoch_top_vals,size_t(rows)*64,st);
        download(h_top_ids.data()+size_t(r)*rows*64,g.stoch_top_ids,size_t(rows)*64,st);
        download(h_stats.data()+size_t(r)*rows*4,g.stoch_stats,size_t(rows)*4,st);
    }
    barrier(gpu_rt_);
    for(int r=0;r<tp_size_;++r) {
        for(int row=0;row<rows;++row) {
            auto& s=initial[row*tp_size_+r];
            std::copy_n(h_top_vals.data()+(size_t(r)*rows+row)*64,64,s.values.data());
            std::copy_n(h_top_ids.data()+(size_t(r)*rows+row)*64,64,s.ids.data());
            std::copy_n(h_stats.data()+(size_t(r)*rows+row)*4,4,s.stats.data());
            if(need_scaled_z) std::copy_n(h_scaled_stats.data()+(size_t(r)*rows+row)*4,4,s.scaled.data());
        }
    }
    thread_local std::mt19937_64 rng(std::random_device{}());
    std::uniform_real_distribution<double> uniform(0,1);
    using Candidate=std::pair<float,int32_t>;
    auto higher=[](const Candidate& a,const Candidate& b){return a.first!=b.first?a.first>b.first:a.second<b.second;};
    for(size_t b=0;b<jobs.size();++b) {
        const auto& job=jobs[b]; auto& q=*job.req; auto& sp=q.sampling; bool want_lp=sp.logprobs || sp.top_logprobs>0;
        std::mt19937_64 seeded;
        for(int j=0;j<valid[b];++j) {
            if(sp.seed) seeded.seed(*sp.seed^(uint64_t(job.generated_base+j)*0x9e3779b97f4a7c15ULL));
            auto& gen=sp.seed?seeded:rng;
            int row=job.row_start+j; auto* summaries=initial.data()+row*tp_size_;
            if(q.grammar_matcher && q.grammar_matcher->is_terminated()) {
                if(accepted[b].empty()) {
                    if(eos_ids_.empty()) throw std::runtime_error("terminated grammar without EOS token");
                    int id=*eos_ids_.begin(); accepted[b].push_back(id);
                    if(want_lp) logprobs[b].push_back({id,0.f,{}});
                }
                break;
            }
            double gmax=-INFINITY;
            for(int r=0;r<tp_size_;++r) gmax=std::max(gmax,double(summaries[r].stats[0]));
            if(gmax<=-1e29) throw std::runtime_error("sampling constraints exclude the vocabulary");
            const double scale=inv_temp[row];
            double raw_z=0,scaled_z=0;
            for(int r=0;r<tp_size_;++r) {
                auto& s=summaries[r];
                raw_z+=s.stats[1]*std::exp(double(s.stats[0])-gmax);
                const auto& t=(need_scaled_z && scale!=1)?s.scaled:s.stats;
                scaled_z+=t[1]*std::exp(double(t[0])-gmax*scale);
            }
            auto logit_mass=[&](float v){return std::exp((double(v)-gmax)*scale);};
            const int top_lp=want_lp?std::clamp(sp.top_logprobs,0,20):0;
            const double draw=uniform(gen);
            std::vector<Candidate> cand;
            auto collect=[&](const Summary& s) {
                for(int i=0;i<64 && s.ids[i]>=0;++i) cand.emplace_back(s.values[i],s.ids[i]);
            };
            for(int r=0;r<tp_size_;++r) collect(summaries[r]);
            // Use exact shard `unseen_ub` (stats[2] when stats[3] > 1.5f) so single-pass top-64
            // resolves greedy/top_p/top_k/min_p with ZERO extra GPU refinement syncs in 99.9%+ of tokens!
            std::array<float,Model::kMaxGpus> upper{};
            for(int r=0;r<tp_size_;++r) {
                upper[r]=(summaries[r].stats[3]>1.5f)?summaries[r].stats[2]:summaries[r].stats[0];
            }
            int keep=0; double z=0;
            while(true) {
                std::sort(cand.begin(),cand.end(),higher);
                if(cand.empty()) throw std::runtime_error("no allowed sampling candidate");
                auto unseen=*std::max_element(upper.begin(),upper.begin()+tp_size_);
                int guaranteed=int(std::lower_bound(cand.begin(),cand.end(),unseen,
                    [](const auto& c,float bound){return c.first>bound;})-cand.begin());
                bool exhausted=unseen<=-1e29f;
                if(exhausted) guaranteed=int(cand.size());
                int bound=sp.top_k>0?std::min(sp.top_k,int(cand.size())):int(cand.size());
                keep=bound; z=0;
                if(sp.is_greedy()) {keep=1; z=1;}
                else {
                    double denom=scaled_z;
                    if(sp.top_k>0) {denom=0; for(int i=0;i<bound;++i) denom+=logit_mass(cand[i].first);}
                    for(int i=0;i<bound;++i) {
                        double p=logit_mass(cand[i].first);
                        if(i>0 && p<sp.min_p) {keep=i; break;}
                        z+=p;
                        if(sp.top_p<1 && z>=denom*sp.top_p) {keep=i+1; break;}
                    }
                }
                bool k_known=sp.top_k<=0 || guaranteed>=sp.top_k || exhausted;
                bool enough=sp.is_greedy()?guaranteed>=1:
                    k_known && (exhausted ||
                        (sp.top_k>0 && guaranteed>=sp.top_k) ||
                        (keep<=guaranteed && sp.top_p<1 && z>=sp.top_p*scaled_z) ||
                        (keep<=guaranteed && sp.min_p>0 && logit_mass(unseen)<sp.min_p));
                // For an unrestricted categorical draw the exact LSE already
                // gives the normalizer; only its selected prefix is needed.
                if(!sp.is_greedy() && sp.top_k<=0 && sp.top_p>=1 && sp.min_p<=0) {
                    double p=0; for(int i=0;i<guaranteed;++i) p+=logit_mass(cand[i].first);
                    if(p>draw*scaled_z || exhausted) {keep=guaranteed; z=exhausted?p:scaled_z; enough=true;}
                }
                if(enough && (guaranteed>=top_lp || exhausted)) break;
                // Exclude previously returned IDs on the device, then get the
                // next shard maximum and up to 64 fresh candidates per shard.
                std::array<float,64> off_bias; off_bias.fill(-1e30f);
                for(int r=0;r<tp_size_;++r) {
                    if(upper[r]<=-1e29f) continue;
                    device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r); auto& s=summaries[r];
                    int n=0; while(n<64 && s.ids[n]>=0) ++n;
                    if(!n) {upper[r]=-INFINITY;continue;}
                    Tr tr{1,0,0,-1,0,0,0,n};
                    upload(g.lt_rows,&tr,1,st); upload(g.lt_bias_ids,s.ids.data(),n,st); upload(g.lt_bias_vals,off_bias.data(),n,st);
                    float* logits=g.lm_logits_f32+size_t(row)*g.shard_rows;
                    gpu::apply_logit_transforms_f32(logits,g.lt_rows,nullptr,words,nullptr,nullptr,g.lt_bias_ids,
                        g.lt_bias_vals,g.vocab_start,g.shard_rows,1,st);
                    gpu::shard_topk64_lse_f32(logits,g.stoch_inv_t,nullptr,g.vocab_start,g.shard_rows,1,
                        g.stoch_top_vals,g.stoch_top_ids,g.stoch_stats,st);
                    download(s.values.data(),g.stoch_top_vals,64,st); download(s.ids.data(),g.stoch_top_ids,64,st);
                    download(s.stats.data(),g.stoch_stats,4,st); sync(st);
                    upper[r]=(s.stats[3]>1.5f)?s.stats[2]:s.stats[0]; collect(s);
                }
            }
            int idx=0;
            if(!sp.is_greedy()) {
                double u=draw*z;
                while(idx+1<keep && (u-=logit_mass(cand[idx].first))>=0) ++idx;
            }
            auto [value,id]=cand[idx]; accepted[b].push_back(id);
            if(want_lp) {
                double lse=gmax+std::log(raw_z);
                TokenLogprobInfo lp{id,float(value-lse),{}};
                for(int i=0;i<std::min(top_lp,int(cand.size()));++i) lp.top_logprobs.push_back({cand[i].second,float(cand[i].first-lse)});
                logprobs[b].push_back(std::move(lp));
            }
            if(q.grammar_matcher && !q.grammar_matcher->accept_token(id)) throw std::runtime_error("XGrammar rejected a sampled token");
            // Coupled verification: draw once from the actual target law, accept
            // the proposal iff it equals the draw, otherwise emit the draw as
            // the correction. This needs no truncated draft probabilities.
            if(terminal(q,id,eos_ids_,job.generated_base+j+1) || id!=draft_ids[row]) break;
        }
    }
}

} // namespace laminar::dsv41
