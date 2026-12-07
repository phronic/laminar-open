// SPDX-License-Identifier: Apache-2.0
#pragma once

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
namespace detail {
using Model = DeepSeekV41ModelPackage;
constexpr int H = Model::H_DIM, D = Model::HEAD_DIM, QR = Model::Q_LORA;
constexpr int PS = Model::KV_PAGE_SIZE, PB = Model::KV_PAGE_STRIDE;
constexpr int IK = Model::INDEX_TOPK, CB = Model::CAND_BLOCK_SIZE, CT = Model::CAND_TOPK_BLOCKS;
constexpr int VMAX = Model::MAX_VERIFY_ROWS, HC = Model::HC_MULT;
using Stream = hipStream_t;
using Clock = std::chrono::steady_clock;

inline void hip_check(hipError_t e, const char* name) {
    if (e != hipSuccess) throw std::runtime_error(std::string(name) + ": " + hipGetErrorString(e));
}
inline void check(int rc, const char* name) {
    if (rc) throw std::runtime_error(std::string(name) + ": status " + std::to_string(rc));
}
inline void device(int r) { hip_check(hipSetDevice(r), "hipSetDevice"); }
inline void sync(Stream st) { hip_check(hipStreamSynchronize(st), "hipStreamSynchronize"); }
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
template<class P, class G, class Ptr>
void ipc_launch_int(DeepSeekV41Runtime::Launch1IntFn fn, P p, int extra, G* gs, Ptr ipc, int tp, Stream st, const char* what) {
    if (tp == 4) {
        for (int i=0; i<4; ++i) p.ipc[i] = gs[i].*ipc;
        check(fn(&p, extra, st), what);
    } else {
        struct Wide { void* peers[4]; P rest; } wide{{},p};
        for (int i=0; i<4; ++i) { wide.peers[i]=gs[i].*ipc; wide.rest.ipc[i]=gs[i+4].*ipc; }
        check(fn(&wide, extra, st), what);
    }
}
inline void barrier(const rt::GpuRuntime& rt) {
    for (int r=0; r<rt.num_gpus(); ++r) { device(r); sync(rt.stream(r)); }
}
// A Furnace bounded-wait timeout can complete a HIP launch successfully
// with undefined output. Never return such output to the scheduler.
inline void check_tile_guard(const uint32_t* guard) {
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
inline RankPool& shared_rank_pool() {
    static RankPool pool;
    return pool;
}
template<class Fn> void parallel_ranks(int tp, Fn&& fn) {
    shared_rank_pool().run(tp, std::forward<Fn>(fn));
}

inline void gemm(rocblas_handle blas, const uint16_t* x, int xs, const uint16_t* w,
          uint16_t* out, int os, int m, int n, int k) {
    const float one=1, zero=0;
    check(rocblas_gemm_ex(blas,rocblas_operation_transpose,rocblas_operation_none,n,m,k,&one,
        w,rocblas_datatype_bf16_r,k,x,rocblas_datatype_bf16_r,xs,&zero,
        out,rocblas_datatype_bf16_r,os,out,rocblas_datatype_bf16_r,os,
        rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0),"BF16 projection");
}

inline void shift_history(int32_t* hist, int32_t id) {hist[0]=hist[1]; hist[1]=hist[2]; hist[2]=id;}
inline int32_t request_token(const GenerationRequest& q,int pos) {
    return pos<q.prompt_len()?q.prompt_token_ids.at(pos):q.output_token_ids.at(pos-q.prompt_len());
}
inline void history_before(const GenerationRequest& q,int pos,int pad,int32_t* out) {
    for (int i=0;i<3;++i) out[i]=pos+i<3?pad:request_token(q,pos+i-3);
}
inline std::vector<int64_t> layer_hashes(const int64_t* interleaved,int m,int layer) {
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
void front(DeepSeekV41Runtime& rt,G& g,const L& l,uint8_t* cache,int m,float eps,Stream st,const int32_t* swa_loc=nullptr) {
    Fp8B32AttnFrontFusedParams p{g.norm_buf,l.wqkv_a_pack,l.wqkv_a_scale,l.q_norm,l.kv_norm,l.wq_b_pack,l.wq_b_scale,
        l.compress_ratio?g.freqs_comp:g.freqs_swa,g.dyn_pos,swa_loc?swa_loc:g.dyn_swa_loc,cache,g.af_partial,g.q_lora_buf,g.q_buf,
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
             int row_begin = 0, int row_end = -1,
             const int32_t* tree_loc = nullptr, const int32_t* tree_parent = nullptr,
             const int32_t* tree_row_base = nullptr, int tree_w = 0) {
    if(row_end < 0) row_end = m;
    const int my_m = row_end - row_begin;
    if(my_m <= 0) return;
    const int ratio=l.compress_ratio; const int32_t* tbl=ratio==2?g.req_to_c2:g.req_to_token;
    if(lmax<=IK) {
        ops::build_prefill_comp_indices_short(g.dyn_req+row_begin,g.dyn_pos+row_begin,tbl,g.idx_page_indices+size_t(row_begin)*IK,my_m,IK,ratio,g.max_req_stride,st);
        return;
    }
    const bool src=lid==cand_source && lmax>CT*CB, use=lid>cand_source && lmax>CT*CB;
    if(my_m<=16 && lmax<=8192 && !src && !use && rt.rad_idx_1launch) {
        RadIdx1LaunchParams p{g.q_lora_buf,l.idx_wqb_pack,l.idx_wqb_scale,g.norm_buf,l.idx_weights_proj_pack,
            g.freqs_comp,g.dyn_req,g.dyn_pos,tbl,g.idx_k_cache[l.kv_src_idx],g.idx_q_buf,g.idx_w_buf,
            g.idx_w_partial,g.idx_scores,g.idx_page_indices,g.pflags_rad_1l,g.ctl_rad_1l,Model::IDX_PAGE_STRIDE,
            my_m,maxpos,lmax,ratio,g.max_req_stride,Model::IDX_PAGE_SIZE,lmax,IK,IK,0,0,1.f/64,
            tree_loc,tree_parent,tree_row_base,tree_w,row_begin};
        launch(rt.rad_idx_1launch,p,st,"RAD 1-launch");
        return;
    }
    const int stride=use?CT*CB:lmax, blocks=(lmax+CB-1)/CB;
    float* scores=use?g.idx_cand_scores:g.idx_scores;
    if(my_m>VMAX && l.idx_weights_proj_raw) {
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
            int rows=std::min(row_end-off,chunk_rows);
            RadIdxLogitsParams pl{g.idx_q_buf+size_t(off)*n_q,g.idx_w_buf+size_t(off)*Model::INDEX_HEADS,
                g.dyn_req,g.dyn_pos,tbl,g.idx_k_cache[l.kv_src_idx],use?g.idx_cand_blocks:nullptr,
                scores,src?g.idx_block_max:nullptr,Model::IDX_PAGE_STRIDE,rows,lmax,ratio,g.max_req_stride,
                Model::IDX_PAGE_SIZE,use?CT:0,CB,stride,blocks,IK,0,0,1,use?1:16,
                tree_loc,tree_parent,tree_row_base,tree_w,off};
            launch(rt.rad_idx_logits,pl,st,"RAD prefill logits");
            RadParallelTopKV3Params pt{scores,src?g.idx_block_max:nullptr,g.dyn_req,g.dyn_pos,tbl,use?g.idx_cand_blocks:nullptr,
                g.idx_page_indices,src?g.idx_cand_blocks:nullptr,
                g.rad_hist_sum,g.rad_rt_bank,g.rad_gt_buf,g.rad_eq_buf,g.ctl_rad_tk,rows,lmax,ratio,g.max_req_stride,
                stride,blocks,IK,IK,CT,use?CT:0,CB,0,0,0,
                tree_loc,tree_parent,tree_row_base,tree_w,off};
            launch(rt.rad_idx_topk,pt,st,"RAD prefill topk");
        }
        return;
    }
    for(int off=row_begin;off<row_end;off+=VMAX) {
        int rows=std::min(row_end-off,VMAX);
        RadIdxWqbQwParams pw{g.q_lora_buf,l.idx_wqb_pack,l.idx_wqb_scale,g.norm_buf,
            l.idx_weights_proj_pack,g.freqs_comp,g.dyn_req,g.dyn_pos,tbl,g.idx_q_buf,g.idx_w_buf,g.idx_w_partial,
            g.idx_w_done,g.idx_page_indices,src?g.idx_cand_blocks:nullptr,rows,maxpos,lmax,ratio,g.max_req_stride,
            IK,IK,CT,CB,0,0,1.f/64,off};
        launch(rt.rad_idx_wqb_qw,pw,st,"RAD query");
        RadIdxLogitsParams pl{g.idx_q_buf,g.idx_w_buf,g.dyn_req,g.dyn_pos,tbl,g.idx_k_cache[l.kv_src_idx],
            use?g.idx_cand_blocks:nullptr,scores,src?g.idx_block_max:nullptr,Model::IDX_PAGE_STRIDE,rows,lmax,ratio,
            g.max_req_stride,Model::IDX_PAGE_SIZE,use?CT:0,CB,stride,blocks,IK,0,0,1,use?1:(rows>=16?16:(rows>=12?12:6)),
            tree_loc,tree_parent,tree_row_base,tree_w,off};
        launch(rt.rad_idx_logits,pl,st,"RAD logits");
        RadParallelTopKV3Params pt{scores,src?g.idx_block_max:nullptr,g.dyn_req,g.dyn_pos,tbl,use?g.idx_cand_blocks:nullptr,
            g.idx_page_indices,src?g.idx_cand_blocks:nullptr,
            g.rad_hist_sum,g.rad_rt_bank,g.rad_gt_buf,g.rad_eq_buf,g.ctl_rad_tk,rows,lmax,ratio,g.max_req_stride,
            stride,blocks,IK,IK,CT,use?CT:0,CB,0,0,0,
            tree_loc,tree_parent,tree_row_base,tree_w,off};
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
        if(extra && m<=192 && k1==128 && k2==IK) {
            // Unfused 2-stage split-K (bk=128 -> s1=1, s2=4: 1.40ms @ M=96, 2.55ms @ M=192 vs 2.11/3.26ms @ bk=32!)
            f=0; b1=128; b2=128; s1=1; s2=4;
        } else if(!extra && m<=256 && (k1==128 || k1==192)) {
            f=0; b1=(k1==192?48:32); b2=b1; s1=4; s2=0;
        } else {
            f=3; s1=1; s2=extra; b1=k1; b2=k2;
        }
    } else if(f==2 && k1==128) {
        f=3; s1=1; s2=extra; b1=k1; b2=k2;
    }
    SparseAttnParams p{g.q_buf,swa,k1==192?g.dyn_dspark_swa_idx:g.dyn_swa_idx,nullptr,
        extra?g.comp_kv_cache[l.kv_src_idx]:nullptr,extra?g.idx_page_indices:nullptr,nullptr,l.attn_sink,g.attn_out,
        g.sa_part_o,g.sa_part_lse,g.sa_split_done,m,1,k1,k2,PS,PB/4,PS,PB/4,s1,s2,b1,b2,f,1.f/std::sqrt(float(D))};
    launch(rt.sparse_attn,p,st,"sparse attention");
}
template<class G,class L>
void tail(DeepSeekV41Runtime& rt,G* gs,int r,int tp,const L& l,const uint16_t* next,int m,bool draft,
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
    MoeFusedArMhcParams ap4{g.lt_res_after_attn,l.hc_ffn_fn_pack,l.hc_ffn_scale,l.hc_ffn_base,next,
        g.res_hc_a,next?g.norm_buf:nullptr,g.pre_buf_a,g.post_buf,g.comb_buf,g.part_mix,g.part_sq,g.ss_buf,g.ss_tag,
        {},r,tp,0,next!=nullptr,iters,eps,eps,hc_eps};
    MoeFusedArMhcParams8 ap8{g.lt_res_after_attn,l.hc_ffn_fn_pack,l.hc_ffn_scale,l.hc_ffn_base,next,
        g.res_hc_a,next?g.norm_buf:nullptr,g.pre_buf_a,g.post_buf,g.comb_buf,g.part_mix,g.part_sq,g.ss_buf,g.ss_tag,
        {},r,tp,0,next!=nullptr,iters,eps,eps,hc_eps};
    for(int i=0;i<tp;++i) {
        if (tp == 4) ap4.ipc[i] = gs[i].ipc_moe_ar;
        else ap8.ipc[i] = gs[i].ipc_moe_ar;
    }
    const void* ap_ptr = (tp == 8) ? static_cast<const void*>(&ap8) : static_cast<const void*>(&ap4);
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
        af.swa_loc=draft?g.dyn_loc:g.dyn_swa_loc;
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
        check(rt.moe_cross_tail_next_front(&lt,&gp,ap_ptr,&af,st),"cross-layer tail+next_front");
        return;
    }
    check(rt.moe_layer_tail_persistent(&lt,&gp,ap_ptr,st),"persistent layer tail");
}
inline int bucket_rad_lmax(int raw_lmax,int cap) {
    if(raw_lmax<=IK) return IK;
    static constexpr int kBuckets[]={1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576};
    for(int b:kBuckets) {
        if(raw_lmax<=b) return std::min(b,cap);
    }
    return cap;
}
inline int bucket_rad_id(int lmax) {
    if(lmax<=0) return 0;
    if(lmax<=IK) return 1;
    static constexpr int kBuckets[]={1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576};
    for(int i=0;i<int(std::size(kBuckets));++i) if(lmax<=kBuckets[i]) return i+2;
    return int(std::size(kBuckets))+2;
}

inline void fp8_packed_prefill(rt::GpuRuntime& rt,int r,uint16_t* scratch,const uint16_t* x,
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
         const float* res_rsqrt_in=nullptr,float* res_rsqrt_out=nullptr,
         uint32_t* xq_eo_out=nullptr,float* xs_eo_out=nullptr,
         bool mix_precomputed=false) {
    auto residual=ffn?g.res_hc_b:g.res_hc_a;
    auto fn_bf16=ffn?l.hc_ffn_fn_bf16:l.hc_attn_fn_bf16;
    auto hsc=ffn?l.hc_ffn_scale:l.hc_attn_scale;
    auto hbs=ffn?l.hc_ffn_base:l.hc_attn_base;
    auto pre_dst=ffn?g.pre_buf_a:g.pre_buf_b;
    constexpr int width=HC*H;
    // Fast fused path: when res_rsqrt_in is ready AND next_norm_w or res_rsqrt_out uses mhc_post_pre_norm_quant_fp8,
    // run Sinkhorn(20) INSIDE mhc_post_pre_norm_quant_fp8_kernel (eliminates 80 kernel launches/step!).
    const bool use_post_quant = (next_norm_w != nullptr && ((next_norm_fp8 && next_norm_fp8_s) || res_rsqrt_out != nullptr || (xq_eo_out && xs_eo_out))) ||
                                (next_norm_w == nullptr && res_rsqrt_out != nullptr);
    const bool can_fuse_sinkhorn = (res_rsqrt_in != nullptr) && use_post_quant;
    bool sinkhorn_fused = false;
    if(mix_precomputed || rt.gemm_bf16_to_f32_nt(r,m,24,width,residual,fn_bf16,g.prefill_hc_mixes,st)==0) {
        if (can_fuse_sinkhorn) {
            sinkhorn_fused = true;
        } else if (res_rsqrt_in != nullptr) {
            ops::mhc_mix_sinkhorn_from_rsqrt_f32(g.prefill_hc_mixes,res_rsqrt_in,
                hsc,hbs,pre_dst,g.post_buf,g.comb_buf,m,iters,hc_eps,st);
        } else {
            ops::mhc_rsqrt_sinkhorn_f32(residual,g.prefill_hc_mixes,hsc,hbs,pre_dst,g.post_buf,g.comb_buf,
                m,width,iters,eps,hc_eps,st);
        }
    } else if(rt.gemm_bf16_nt(r,m,24,width,residual,fn_bf16,g.prefill_moe_out,st)==0) {
        ops::mhc_scale_mixes_bf16_to_f32_rsqrt(residual,g.prefill_moe_out,g.prefill_hc_mixes,m,width,eps,st);
        ops::mhc_mix_sinkhorn_f32(g.prefill_hc_mixes,hsc,hbs,pre_dst,g.post_buf,g.comb_buf,m,iters,hc_eps,st);
    } else {
        const float one=1,zero=0;
        check(rocblas_gemm_ex(rt.blas(r),rocblas_operation_transpose,rocblas_operation_none,24,m,width,&one,
            fn_bf16,rocblas_datatype_bf16_r,width,residual,rocblas_datatype_bf16_r,width,&zero,
            g.prefill_hc_mixes,rocblas_datatype_f32_r,24,g.prefill_hc_mixes,rocblas_datatype_f32_r,24,
            rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0),"mHC stream mixes BF16 MFMA");
        if (can_fuse_sinkhorn) {
            sinkhorn_fused = true;
        } else if (res_rsqrt_in != nullptr) {
            ops::mhc_mix_sinkhorn_from_rsqrt_f32(g.prefill_hc_mixes,res_rsqrt_in,
                hsc,hbs,pre_dst,g.post_buf,g.comb_buf,m,iters,hc_eps,st);
        } else {
            ops::mhc_rsqrt_sinkhorn_f32(residual,g.prefill_hc_mixes,hsc,hbs,pre_dst,g.post_buf,g.comb_buf,
                m,width,iters,eps,hc_eps,st);
        }
    }
    if(next_norm_w) {
        if(use_post_quant) {
            ops::mhc_post_pre_norm_quant_fp8(sub_override?sub_override:g.sub_out,residual,g.post_buf,g.comb_buf,
                pre_dst,next_norm_w,ffn?g.res_hc_a:g.res_hc_b,g.norm_buf,
                next_norm_fp8,next_norm_fp8_s,m,H,eps,st,res_rsqrt_out,xq_eo_out,xs_eo_out,
                sinkhorn_fused ? g.prefill_hc_mixes : nullptr,
                sinkhorn_fused ? res_rsqrt_in : nullptr,
                sinkhorn_fused ? hsc : nullptr,
                sinkhorn_fused ? hbs : nullptr,
                nullptr, iters, hc_eps);
        } else {
            ops::mhc_post_pre_norm_bf16(sub_override?sub_override:g.sub_out,residual,g.post_buf,g.comb_buf,
                pre_dst,next_norm_w,ffn?g.res_hc_a:g.res_hc_b,g.norm_buf,m,H,eps,st);
        }
    } else if (res_rsqrt_out != nullptr) {
        ops::mhc_post_pre_norm_quant_fp8(sub_override?sub_override:g.sub_out,residual,g.post_buf,g.comb_buf,
            nullptr,nullptr,ffn?g.res_hc_a:g.res_hc_b,nullptr,nullptr,nullptr,m,H,eps,st,res_rsqrt_out,
            nullptr,nullptr,
            sinkhorn_fused ? g.prefill_hc_mixes : nullptr,
            sinkhorn_fused ? res_rsqrt_in : nullptr,
            sinkhorn_fused ? hsc : nullptr,
            sinkhorn_fused ? hbs : nullptr,
            sinkhorn_fused ? pre_dst : nullptr, iters, hc_eps);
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

template<class G>
void tv_head(DeepSeekV41Runtime& rt,G* gs,int r,int tp,int m,Stream st,bool use_cand=false) {
    auto& g=gs[r];
    TvW8A16Params p{{},g.norm_buf,nullptr,nullptr,g.lm_head_i8_pack,g.lm_head_meta,g.lm_head_w,
        use_cand?g.tv_cand_ids:nullptr,
        g.tv_hidden,g.tv_meta,g.tv_part_blk,g.ctl_tv,g.tv_argmax_out,nullptr,nullptr,g.shard_rows,
        int64_t(g.shard_rows)*tp,((g.shard_rows+63)/64)*4,g.shard_rows,g.vocab_start,r,tp,m,0,0,0.0f,0.0f,nullptr,nullptr,0};
    for(int i=0;i<tp;++i) p.ipc[i]=gs[i].ipc_tv_w8a16;
    launch(rt.tv_w8a16,p,st,"exact TV argmax");
}
template<class G>
void lm_head(DeepSeekV41Runtime& rt,G& g,const uint16_t* x,int m,bool fp32,Stream st) {
    Fp8B32Bf16LmHeadParams p{x,g.lm_head_w,g.lm_head_k128n,fp32?static_cast<void*>(g.lm_logits_f32):
        static_cast<void*>(g.draft_logits_bf16),m,g.shard_rows,H,fp32};
    launch(rt.bf16_lm_head,p,st,"BF16 LM head");
}

inline bool terminal(const GenerationRequest& q,int id,const std::unordered_set<int32_t>& eos,int generated) {
    const auto& s=q.sampling;
    const bool allow_stop=(s.min_tokens<=0 || generated>s.min_tokens);
    return (s.max_tokens>0 && generated>=s.max_tokens) ||
        (allow_stop && ((!s.ignore_eos && eos.contains(id)) ||
                        std::find(s.stop_token_ids.begin(),s.stop_token_ids.end(),id)!=s.stop_token_ids.end())) ||
        (q.grammar_matcher && q.grammar_matcher->is_terminated());
}

} // namespace detail
} // namespace laminar::dsv41
