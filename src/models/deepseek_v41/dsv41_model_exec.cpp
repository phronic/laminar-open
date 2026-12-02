// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/deepseek_v41/dsv41_model.hpp"
#include "laminar/models/deepseek_v41/dsv41_gpu_ops.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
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
// Submit eagerly on independent host threads: a rank must not fill its HIP queue
// waiting for xGMI epochs before its peers have even started submitting work.
template<class Fn> void parallel_ranks(int tp, Fn fn) {
    std::array<std::exception_ptr,Model::kMaxGpus> errors{};
    std::array<std::jthread,Model::kMaxGpus> threads;
    for (int r=0; r<tp; ++r) threads[r]=std::jthread([&,r]{ try {device(r); fn(r);} catch (...) {errors[r]=std::current_exception();} });
    for (int r=0; r<tp; ++r) threads[r].join();
    for (int r=0; r<tp; ++r) if (errors[r]) std::rethrow_exception(errors[r]);
}
// First use warms the exact shape. Capture records only static device pointers;
// all request data, including index tables and positions, is uploaded outside.
template<class Cache, class Fn>
void graph_or_eager(const rt::GpuRuntime& rt, Cache& cache, bool enabled, int64_t key, Fn body) {
    int tp=rt.num_gpus();
    if (!enabled) { parallel_ranks(tp, body); return; }
    auto [it, first] = cache.try_emplace(key);
    if (first) { parallel_ranks(tp, body); return; }
    auto& graph=it->second;
    if (!graph.captured) {
        // Ensure all ranks have drained prior work before capturing a new multi-GPU graph
        // (prevents capturing while a peer rank is still advancing an xGMI epoch).
        barrier(rt);
        bool ok=true;
        for (int r=0; r<tp && ok; ++r) {
            device(r); Stream st=rt.stream(r);
            ok=hipStreamBeginCapture(st,hipStreamCaptureModeThreadLocal)==hipSuccess;
            if (!ok) break;
            try { body(r); } catch (...) { ok=false; }
            if (hipStreamEndCapture(st,&graph.graphs[r])!=hipSuccess || !graph.graphs[r]) ok=false;
            if (ok) ok=hipGraphInstantiate(&graph.execs[r],graph.graphs[r],nullptr,nullptr,0)==hipSuccess;
        }
        if (!ok) {
            for (int r=0; r<tp; ++r) {
                device(r);
                if (graph.execs[r]) (void)hipGraphExecDestroy(graph.execs[r]);
                if (graph.graphs[r]) (void)hipGraphDestroy(graph.graphs[r]);
                (void)hipGetLastError();
            }
            cache.erase(it); parallel_ranks(tp, body); return;
        }
        graph.captured=true;
    }
    for (int r=0; r<tp; ++r) { device(r); hip_check(hipGraphLaunch(graph.execs[r],rt.stream(r)),"HIP graph launch"); }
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
void indexer(DeepSeekV41Runtime& rt,G& g,const L& l,int lid,int cand_source,int m,int maxpos,int lmax,Stream st) {
    const int ratio=l.compress_ratio; const int32_t* tbl=ratio==2?g.req_to_c2:g.req_to_token;
    if(lmax<=IK) {
        ops::build_prefill_comp_indices_short(g.dyn_req,g.dyn_pos,tbl,g.idx_page_indices,m,IK,ratio,g.max_req_stride,st);
        return;
    }
    // 1-launch fused RAD v3 indexer for M <= 16 and lmax <= 4096 (replaces 3 launches with 1!)
    if(m<=16 && lmax<=4096 && rt.rad_idx_1launch) {
        RadIdx1LaunchParams p{g.q_lora_buf,l.idx_wqb_pack,l.idx_wqb_scale,g.norm_buf,l.idx_weights_proj_pack,
            g.freqs_comp,g.dyn_req,g.dyn_pos,tbl,g.idx_k_cache[l.kv_src_idx],g.idx_q_buf,g.idx_w_buf,
            g.idx_w_partial,g.idx_scores,g.idx_page_indices,g.pflags_rad_1l,g.ctl_rad_1l,Model::IDX_PAGE_STRIDE,
            m,maxpos,lmax,ratio,g.max_req_stride,Model::IDX_PAGE_SIZE,lmax,IK,IK,0,0,1.f/64};
        launch(rt.rad_idx_1launch,p,st,"RAD 1-launch");
        return;
    }
    const bool src=lid==cand_source && lmax>CT*CB, use=lid>cand_source && lmax>CT*CB;
    const int stride=use?CT*CB:lmax, blocks=(lmax+CB-1)/CB;
    float* scores=use?g.idx_cand_scores:g.idx_scores;
    for(int off=0;off<m;off+=VMAX) {
        int rows=std::min(m-off,VMAX); auto req=g.dyn_req+off,pos=g.dyn_pos+off;
        auto out=g.idx_page_indices+off*IK; auto cand=g.idx_cand_blocks+off*CT;
        RadIdxWqbQwParams pw{g.q_lora_buf+off*QR,l.idx_wqb_pack,l.idx_wqb_scale,g.norm_buf+off*H,
            l.idx_weights_proj_pack,g.freqs_comp,req,pos,tbl,g.idx_q_buf,g.idx_w_buf,g.idx_w_partial,
            g.idx_w_done,out,src?cand:nullptr,rows,maxpos,lmax,ratio,g.max_req_stride,IK,IK,CT,CB,0,0,1.f/64};
        launch(rt.rad_idx_wqb_qw,pw,st,"RAD query");
        RadIdxLogitsParams pl{g.idx_q_buf,g.idx_w_buf,req,pos,tbl,g.idx_k_cache[l.kv_src_idx],use?cand:nullptr,
            scores,src?g.idx_block_max:nullptr,Model::IDX_PAGE_STRIDE,rows,lmax,ratio,g.max_req_stride,
            Model::IDX_PAGE_SIZE,use?CT:0,CB,stride,blocks,IK,0,0,1,1};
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
    if(prefill || (f==2 && k1==128)) { f=3; s1=1; s2=extra; b1=k1; b2=k2; }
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

void DeepSeekV41ModelPackage::run_fp8_b32_linear_prefill(int r,const uint16_t* x,const uint8_t* w,const uint8_t* sc,
                                                       uint16_t* out,int m,int n,int k,Stream st) {
    auto& g=gpus_[r];
    // Scratch holds the largest matrix (the 3H-wide DSpark projection).
    ops::dequant_ocp_fp8_b32_to_bf16(w,sc,g.dequant_scratch,n,k,st);
    if(gpu_rt_.gemm_bf16_nt(r,m,n,k,x,g.dequant_scratch,out,st)!=0)
        gemm(gpu_rt_.blas(r),x,k,g.dequant_scratch,out,n,m,n,k);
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
void mhc(rt::GpuRuntime& rt,int r,G& g,const L& l,bool ffn,int m,float eps,float hc_eps,int iters,Stream st,const uint16_t* sub_override=nullptr) {
    auto residual=ffn?g.res_hc_b:g.res_hc_a;
    auto fn_bf16=ffn?l.hc_ffn_fn_bf16:l.hc_attn_fn_bf16;
    constexpr int width=HC*H;
    if(rt.gemm_bf16_nt(r,m,24,width,residual,fn_bf16,g.prefill_moe_out,st)==0) {
        ops::mhc_scale_mixes_bf16_to_f32_rsqrt(residual,g.prefill_moe_out,g.prefill_hc_mixes,m,width,eps,st);
    } else {
        const float one=1,zero=0;
        check(rocblas_gemm_ex(rt.blas(r),rocblas_operation_transpose,rocblas_operation_none,24,m,width,&one,
            fn_bf16,rocblas_datatype_bf16_r,width,residual,rocblas_datatype_bf16_r,width,&zero,
            g.prefill_hc_mixes,rocblas_datatype_f32_r,24,g.prefill_hc_mixes,rocblas_datatype_f32_r,24,
            rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0),"mHC stream mixes BF16 MFMA");
        ops::mhc_scale_mixes_by_rsqrt(residual,g.prefill_hc_mixes,m,width,eps,st);
    }
    ops::mhc_mix_sinkhorn_f32(g.prefill_hc_mixes,ffn?l.hc_ffn_scale:l.hc_attn_scale,
        ffn?l.hc_ffn_base:l.hc_attn_base,ffn?g.pre_buf_a:g.pre_buf_b,g.post_buf,g.comb_buf,m,iters,hc_eps,st);
    ops::mhc_post_bf16(sub_override?sub_override:g.sub_out,residual,g.post_buf,g.comb_buf,ffn?g.res_hc_a:g.res_hc_b,m,H,st);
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
            mhc(rt,r,g,l,false,m,eps,hc_eps,iters,st,g.prefill_ar_peer);
            ops::mhc_pre_norm_bf16(g.res_hc_b,g.pre_buf_b,l.ffn_norm,g.norm_buf,m,H,eps,st);
            // Shared expert (replicated norm_buf -> partial H sum in g.sub_out)
            fp8_packed_prefill(rt,r,g.dequant_scratch,g.norm_buf,l.sh_w13_pack,l.sh_s13_pack,g.prefill_moe_inter,m,2*inter,H,st);
            ops::clamped_swiglu_bf16(g.prefill_moe_inter,nullptr,nullptr,g.prefill_sh_up,m,inter,limit,st);
            fp8_packed_prefill(rt,r,g.dequant_scratch,g.prefill_sh_up,l.sh_w2_pack,l.sh_s2_pack,g.sub_out,m,H,inter,st);
            if(vl && l.gate_bias_vl) {
                gpu::gemm_bf16_to_f32_nt(rt.blas(r),m,ecount,H,g.norm_buf,l.gate_w,g.prefill_router_logits);
                ops::dsv41_router_topk_vl(g.prefill_router_logits,l.gate_bias,l.gate_bias_vl,
                    g.dyn_ids,image_id,g.moe_ids,g.moe_tw,route,m,ecount,top,st);
            }
            const bool use_gpu_router=!(vl && l.gate_bias_vl);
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
                gp.out=g.moe_out;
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
                gp.add_shared=0;
                gp.use_persistent=0;
                check(dsv_rt.moe_grouped(&gp,st),"prefill grouped MXFP4 MoE");
                ops::residual_add_bf16(g.sub_out+size_t(off)*H,g.moe_out,tile*H,st);
            }
        }
        reduce_out(parts.data(),m*H);
        for(int r=0;r<tp;++r) {
            device(r); auto& g=gs[r]; auto st=rt.stream(r);
            mhc(rt,r,g,layer(r),true,m,eps,hc_eps,iters,st,g.prefill_ar_peer);
            if(auto* nw=next(r)) ops::mhc_pre_norm_bf16(g.res_hc_a,g.pre_buf_a,nw,g.norm_buf,m,H,eps,st);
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
                vision_cfg_.image_token_id,g.res_hc_b,m,H,norm_eps_,st);
            copy_dev(g.res_hc_a,g.res_hc_b,size_t(m)*HC*H,st);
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
                ops::copy_strided_rows_bf16(g.prefill_comp_kv,cw,g.sub_out,D,m,D,st);
                ops::copy_strided_rows_bf16(g.prefill_comp_kv+D,cw,g.sub_out+size_t(m)*D,D,m,D,st);
                // Separate launches prevent a later token wrapping the ring before
                // its predecessor has been consumed (including an odd chunk start).
                for(int i=0;i<m;) {
                    const int n=std::min(m-i,C2_RING_SIZE-1);
                    ops::c2_prefill_pool_store(g.sub_out+i*D,g.sub_out+(m+i)*D,l.comp_norm,g.dyn_pos+i,
                        g.dyn_req+i,g.c2_state_pool[l.kv_src_idx],latent+i*D,g.dyn_valid_mask+i,n,C2_RING_SIZE,norm_eps_,st);
                    i+=n;
                }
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
        if(l.is_index_source) indexer(dsv_rt_,g,l,lid,candidate_source_layer_,m,max_pos_embed_,lmax,st);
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

void DeepSeekV41ModelPackage::emit_decode_verify_graph_body(
    int r,int m,int w,int c2,int c1,bool extra,bool capture,bool greedy,bool run_sharded_accept,bool use_targeted_cand) {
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
            AuxEngramGateXgmiParams4 gate{{},g.res_hc_a,g.eng_kv_part,l.eng_q_w,l.eng_k_w,g.dyn_ids,g.res_hc_b,
                g.ctl_aux_eng,vision_cfg_.image_token_id,m,H,0,0,0,r,tp_size_,0,norm_eps_,1e-6f};
            ipc_launch(dsv_rt_.aux_engram_gate_xgmi,gate,gpus_,&PerGpuState::ipc_aux,tp_size_,st,"Engram residual");
            copy_dev(g.res_hc_a,g.res_hc_b,size_t(m)*HC*H,st);
            AuxMhcCombineRmsnormParams norm{g.res_hc_a,g.pre_buf_a,l.attn_norm,g.norm_buf,nullptr,m,H,norm_eps_};
            launch(dsv_rt_.aux_mhc_combine_rmsnorm,norm,st,"post-Engram input norm");
        }
        if(capture && dspark_target_set_.contains(lid)) {
            int slot=int(std::find(dspark_target_layers_,dspark_target_layers_+3,lid)-dspark_target_layers_);
            ops::mhc_stream_mean_bf16(g.res_hc_a,g.sub_out,m,H,st);
            ops::dspark_cat3_copy_bf16(g.sub_out,g.dspark_feat,slot,m,H,st);
        }
        if(!next_front_precomputed) {
            front(dsv_rt_,g,l,g.swa_kv_cache[lid],m,norm_eps_,st);
        }
        next_front_precomputed=false;
        if(l.is_kv_source) compressor(dsv_rt_,g,l,m,max_pos_embed_,C2_RING_SIZE,norm_eps_,st);
        const int lmax=l.compress_ratio==2?c2:l.compress_ratio?c1:0;
        if(l.is_index_source) indexer(dsv_rt_,g,l,lid,candidate_source_layer_,m,max_pos_embed_,lmax,st);
        attention(dsv_rt_,g,l,g.swa_kv_cache[lid],m,WINDOW_SIZE,extra && lmax>0,false,tp_size_,st);
        const bool can_cross=(lid+1<num_layers_ && g.layers[lid+1].engram_idx<0 && dsv_rt_.moe_cross_tail_next_front!=nullptr);
        auto next=lid+1==num_layers_?g.final_norm_w:(g.layers[lid+1].engram_idx<0?g.layers[lid+1].attn_norm:nullptr);
        tail(dsv_rt_,gpus_,r,l,next,m,false,route_scale_,swiglu_limit_,norm_eps_,hc_eps_,hc_sinkhorn_iters_,st,
             can_cross?&g.layers[lid+1]:nullptr,can_cross?g.swa_kv_cache[lid+1]:nullptr);
        next_front_precomputed=can_cross;
    }
    if(greedy) {
        tv_head(dsv_rt_,gpus_,r,tp_size_,m,st,use_targeted_cand);
    } else if(run_sharded_accept) {
        lm_head(dsv_rt_,g,g.norm_buf,m,true,st);
        const int bs=m/w;
        AuxDsparkShardedAcceptXgmiParams4 sa{};
        sa.target_logits=g.lm_logits_f32;
        sa.draft_logits=g.draft_logits_f32;
        sa.candidates=g.sacc_candidates;
        sa.temperatures=g.sacc_temps;
        sa.offset_ptr=g.sacc_offset;
        sa.correct_len_out=g.sacc_correct_out;
        sa.bonus_out=g.sacc_bonus_out;
        sa.cap_trim_lens_out=g.sacc_cap_trim_out;
        sa.scratch=g.sacc_scratch;
        sa.flags=g.sacc_flags;
        sa.ctl=g.ctl_aux_sacc;
        sa.philox_key=0x53414343445350ULL;
        sa.target_stride=g.shard_rows;
        sa.target_off=0;
        sa.bs=bs;
        sa.slots=w;
        sa.gamma=w-1;
        sa.vocab_start=g.vocab_start;
        sa.width=g.shard_rows;
        sa.padded=g.shard_rows;
        sa.cand_stride=w;
        sa.rank=r;
        sa.tp=tp_size_;
        sa.skip_ar=0;
        sa.target_fp32=1;
        sa.has_cutoff=0;
        sa.cand_i64=0;
        sa.correct_out_i64=0;
        ipc_launch(dsv_rt_.aux_dspark_sharded_accept_xgmi,sa,gpus_,&PerGpuState::ipc_aux,tp_size_,st,"sharded DSpark accept");
    } else {
        lm_head(dsv_rt_,g,g.norm_buf,m,true,st);
    }
}

void DeepSeekV41ModelPackage::run_decode_verify_forward(const std::vector<GenerationRequest*>& reqs,int w,
    const std::vector<int32_t>& ids,const std::vector<int32_t>& pos,const std::vector<int32_t>& slots,
    const std::vector<int32_t>& req_slots,const std::vector<int64_t>& hashes,bool capture,bool greedy,
    bool run_sharded_accept,std::vector<int32_t>& sacc_correct,std::vector<int64_t>& sacc_bonus,std::vector<int32_t>& argmax) {
    const int m=int(ids.size());
    if(w<1 || m==0 || m!=w*int(reqs.size()) || m>VMAX) throw std::invalid_argument("invalid verify batch geometry");
    const int b=int(reqs.size());
    const int length=*std::max_element(pos.begin(),pos.end())+1;
    std::vector<int32_t> c2(m),kpos(m),kslot(m);
    for(int i=0;i<m;++i) {
        c2[i]=(pos[i]&1)?slots[i]:0;
        kpos[i]=std::max(0,pos[i]-1); kslot[i]=c2[i]?c2[i]:-1;
    }
    std::array<std::vector<int64_t>,2> h{layer_hashes(hashes.data(),m,0),layer_hashes(hashes.data(),m,1)};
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
    hipStream_t streams[kMaxGpus]{};
    for(int r=0;r<tp_size_;++r) {
        device(r); auto& g=gpus_[r]; auto st=streams[r]=gpu_rt_.stream(r);
        if(length>g.max_req_stride || length>max_pos_embed_) throw std::out_of_range("verify position outside model context");
        ensure_idx_scores_cap(r,m,length);
        upload(g.dyn_ids,ids.data(),m,st); upload(g.dyn_pos,pos.data(),m,st);
        upload(g.dyn_loc,slots.data(),m,st); upload(g.dyn_req,req_slots.data(),m,st);
        upload(g.dyn_c2_loc,c2.data(),m,st);
        if(run_sharded_accept) {
            upload(g.sacc_candidates,ids.data(),m,st);
            upload(g.sacc_temps,sa_temps.data(),b,st);
            upload(g.sacc_offset,&sa_off,1,st);
            // Gather per-request cached draft logits [slot, gamma, shard_rows] into contiguous g.draft_logits_f32 [b, gamma, shard_rows]
            const size_t req_elems=size_t(DSPARK_BLOCK)*g.shard_rows;
            for(int i=0;i<b;++i) {
                const int rslot=req_slots[i*w];
                copy_dev(g.draft_logits_f32+size_t(i)*req_elems,g.draft_logits_cache+size_t(rslot)*req_elems,req_elems,st);
            }
        }
        if(tp_size_==8) { upload(g.prefill_pos_c2,kpos.data(),m,st); upload(g.prefill_idx_k_slots,kslot.data(),m,st); }
        for(int e=0;e<2;++e) if(engram_tables_[e].use_gpu_zerocopy)
            upload(e?g.eng_hash_ids_l14:g.eng_hash_ids,h[e].data(),h[e].size(),st);
    }
    bool vl=std::find(ids.begin(),ids.end(),vision_cfg_.image_token_id)!=ids.end();
    if(tp_size_==4 && !vl) {
        for(int e=0;e<2;++e) if(!engram_tables_[e].use_gpu_zerocopy) {
            host_engram_gather_upload(e,m,h[e].data(),streams);
            for(int r=0;r<tp_size_;++r) {
                device(r); auto& g=gpus_[r];
                copy_dev(e?g.prefill_vis_emb:g.prefill_moe_in,g.eng_emb_local,
                    size_t(m)*ENGRAM_HASH_COLS*ENGRAM_HEAD_DIM/tp_size_,streams[r]);
            }
        }
        // Pre-allocated fixed RAD score buffers allow HIP graph capture across ALL sequence lengths
        // via power-of-2 bucketed `lmax`!
        const int score_cap=gpus_[0].idx_scores_cap;
        const int c1=bucket_rad_lmax(length,score_cap);
        const int c2l=length<2?0:bucket_rad_lmax(length/2,score_cap);
        const int head_mode=greedy?0:(run_sharded_accept?2:1);
        const bool can_graph=enable_hip_graphs_ && c1<=score_cap && c2l<=score_cap;
        int64_t key=((((int64_t(m)*16+bucket_rad_id(c1))*16+bucket_rad_id(c2l))*2+capture)*4+head_mode);
        graph_or_eager(gpu_rt_,target_graphs_,can_graph,key,[&](int r){
            emit_decode_verify_graph_body(r,m,w,c2l,c1,true,capture,greedy,run_sharded_accept);
        });
    } else {
        // Same row-major portable path for TP8 and VL routing; all sparse maps
        // are per-row, not inferred from the packed verify batch shape.
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=streams[r];
            upload(g.prefill_pos_c2,kpos.data(),m,st); upload(g.prefill_idx_k_slots,kslot.data(),m,st);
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

void DeepSeekV41ModelPackage::run_dspark_commit_kv(int m,const int32_t* pos,const int32_t* slots,bool) {
    for(int r=0;r<tp_size_;++r) {
        device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r); auto& l=g.mtp_layers[0];
        upload(g.dyn_pos,pos,m,st); upload(g.dyn_loc,slots,m,st);
        if(m<=VMAX) {
            Fp8B32LinearParams p{g.dspark_feat,l.mtp_main_proj_pack,l.mtp_main_proj_scale,g.dspark_main_x,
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
            fp8_packed_prefill(gpu_rt_,r,g.dequant_scratch,g.dspark_feat,l.mtp_main_proj_pack,l.mtp_main_proj_scale,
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
    }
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
void DeepSeekV41ModelPackage::emit_dspark_draft_graph_body(int r,int b,bool sampled,bool store_logits) {
    auto& g=gpus_[r]; auto st=gpu_rt_.stream(r); const int m=b*DSPARK_BLOCK;
    draft_start(dsv_rt_,gpus_,r,tp_size_,b,norm_eps_,st);
    bool next_front_precomputed=false;
    for(int s=0;s<NUM_MTP;++s) {
        auto& l=g.mtp_layers[s];
        if(!next_front_precomputed) {
            front(dsv_rt_,g,l,g.mtp_swa_kv_cache[s],m,norm_eps_,st);
        }
        next_front_precomputed=false;
        attention(dsv_rt_,g,l,g.mtp_swa_kv_cache[s],m,192,false,false,tp_size_,st);
        const bool can_cross=(s+1<NUM_MTP && dsv_rt_.moe_cross_tail_next_front!=nullptr);
        auto next=s+1<NUM_MTP?g.mtp_layers[s+1].attn_norm:g.mtp_final_norm;
        tail(dsv_rt_,gpus_,r,l,next,m,true,route_scale_,swiglu_limit_,norm_eps_,hc_eps_,hc_sinkhorn_iters_,st,
             can_cross?&g.mtp_layers[s+1]:nullptr,can_cross?g.mtp_swa_kv_cache[s+1]:nullptr);
        next_front_precomputed=can_cross;
    }
    draft_head(dsv_rt_,gpus_,r,tp_size_,b,sampled,store_logits,st);
}

void DeepSeekV41ModelPackage::emit_fused_greedy_spec_graph_body(int r,int b,int w,int c2,int c1) {
    auto& g=gpus_[r]; auto st=gpu_rt_.stream(r); const int m=b*w;
    // 1. Target verify (40 layers + Mode B targeted tv_w8a16 exact argmax head)
    emit_decode_verify_graph_body(r,m,w,c2,c1,true,true,true,false,true);
    // 2. 1-WG GPU-resident greedy accept + reject masking + draft metadata build (~2us, ZERO host sync!)
    //    Write masked commit slots into `prefill_idx_k_slots` (disjoint from `dyn_loc`),
    //    and draft inputs into `dyn_ids` / `dyn_pos` / `dyn_loc` AFTER commit KV reads verify `dyn_pos`?
    //    Wait: `commit_kv_3stage` reads `dyn_pos` (verify positions)! So write draft_pos into `prefill_c1_pos`
    //    or run `commit_kv_3stage` reading `dyn_pos` BEFORE overwriting `dyn_pos`!
    //    Even cleaner: write commit_loc -> `prefill_idx_k_slots`, draft_ids -> `slice_ids`,
    //    draft_pos -> `slice_pos`, draft_loc -> `slice_loc`, then after commit_kv_3stage copy to dyn_*?
    //    NO! `slice_*` is used by prefill_chunk_sliced! Use `prefill_c1_pos` / `dyn_valid_mask` / `prefill_tok_idx`
    //    (100% disjoint from `slice_*`!) -> zero conflict with active interleaved prefill slices!
    ops::dspark_greedy_verify_bridge(
        g.dyn_ids,g.dyn_pos,g.dyn_loc,g.dyn_req,g.tv_argmax_out,
        g.prefill_idx_k_slots,g.prefill_tok_idx,g.prefill_c1_pos,g.dyn_valid_mask,
        g.draft_req_slots,g.draft_anchor_pos,g.markov_anchors,
        b,w,DSPARK_BLOCK,dspark_noise_token_id_,draft_tmp_slot_base_,st);
    // 3. DSpark Commit KV in-place on all `m` verify rows (rejected rows have commit_loc==-1 -> skipped!)
    {
        auto& l=g.mtp_layers[0];
        Fp8B32LinearParams p{g.dspark_feat,l.mtp_main_proj_pack,l.mtp_main_proj_scale,g.dspark_main_x,
            g.eng_linear_sk,l.mtp_main_norm,m,H,3*H,3*H,norm_eps_};
        launch(dsv_rt_.fp8_b32_linear,p,st,"DSpark main projection/norm");
        AuxDsparkCommitKv3StageParams kv{g.dspark_main_x,{},{},{},{},g.freqs_swa,g.dyn_pos,g.prefill_idx_k_slots,
            g.ckv_partial,g.ctl_aux_ckv,g.ckv_bank,PS,PB,m,0,norm_eps_};
        for(int s=0;s<NUM_MTP;++s) {
            auto& stage=g.mtp_layers[s]; kv.w_pack[s]=stage.mtp_wkv_only_pack; kv.s_pack[s]=stage.mtp_wkv_only_scale;
            kv.kv_norm_w[s]=stage.kv_norm; kv.kv_cache[s]=g.mtp_swa_kv_cache[s];
        }
        launch(dsv_rt_.aux_dspark_commit_kv_3stage,kv,st,"DSpark commit KV");
    }
    // 4. Copy tiny draft metadata (b*5 int32s) into dyn_ids/dyn_pos/dyn_loc and run 3-stage DSpark Draft + Markov!
    const int dm=b*DSPARK_BLOCK;
    copy_dev(g.dyn_ids,g.prefill_tok_idx,dm,st);
    copy_dev(g.dyn_pos,g.prefill_c1_pos,dm,st);
    copy_dev(g.dyn_loc,g.dyn_valid_mask,dm,st);
    emit_dspark_draft_graph_body(r,b,false,false);
}
void DeepSeekV41ModelPackage::run_dspark_draft_batch(const std::vector<GenerationRequest*>& reqs,
        const std::vector<int32_t>& anchors,const std::vector<int32_t>& apos,bool store_logits,
        std::vector<std::vector<int32_t>>& out) {
    out.resize(reqs.size());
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
        if(tp_size_==4) graph_or_eager(gpu_rt_,draft_graphs_,enable_hip_graphs_,(2*b+sampled)*2+do_store_logits,[&](int r){
            emit_dspark_draft_graph_body(r,b,sampled,do_store_logits);
        });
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
    auto hashes=engram_hasher_.hash_sequence(ids,m,start,state.engram_hist,std::min(3,start));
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
    for(int l=0;l<num_layers_;++l) {
        int ei=gpus_[0].layers[l].engram_idx;
        run_prefill_layer(l,m,start,slot,ids,loc,vl,ei>=0?h[ei].data():nullptr,dspark_enabled_);
    }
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
        auto hashes=engram_hasher_.hash_sequence(ids,m,start,state.engram_hist,std::min(3,start));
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
    const auto ids=req.prompt_token_ids.data()+prefill_slice_.start;
    for(int l=l_begin;l<l_end;++l) {
        int ei=gpus_[0].layers[l].engram_idx;
        run_prefill_layer(l,m,prefill_slice_.start,prefill_slice_.slot_id,ids,prefill_slice_.loc.data(),
                          prefill_slice_.vl,ei>=0?prefill_slice_.engram_h[ei].data():nullptr,dspark_enabled_);
    }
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
            auto hashes=engram_hasher_.hash_sequence(q.prompt_token_ids.data()+s,len,s,state.engram_hist,std::min(3,s));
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
        for(int l=0;l<num_layers_;++l) {
            int ei=gpus_[0].layers[l].engram_idx;
            run_prefill_layer(l,m,lmax_start,0,ids.data(),loc.data(),false,
                              ei==0?h0.data():(ei==1?h1.data():nullptr),dspark_enabled_);
        }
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
template<class Forward,class Sample,class Commit,class Draft,class Acquire,class Sync,class States,class G>
std::unordered_map<std::string,StepOutput> verify_batch(const std::vector<GenerationRequest*>& reqs,int width,
        bool dspark,bool can_sharded_accept,const std::unordered_set<int32_t>& eos,const Dsv41EngramHasher& hasher,int pad,int maxpos,
        rt::GpuRuntime& rt,G* gs,States& states,const uint32_t* guard,Acquire acquire,Sync sync_table,
        Forward forward,Sample sample,Commit commit,Draft draft) {
    std::unordered_map<std::string,StepOutput> result; const int cap=VMAX/width;
    for(size_t off=0;off<reqs.size();off+=cap) {
        auto t0=Clock::now();
        const int b=int(std::min<size_t>(cap,reqs.size()-off)),m=b*width;
        std::vector<GenerationRequest*> qs(reqs.begin()+off,reqs.begin()+off+b);
        std::vector<int32_t> ids(m),pos(m),loc(m),rs(m),argmax,sacc_correct;
        std::vector<int64_t> hashes(size_t(m)*2*Model::ENGRAM_HASH_COLS),sacc_bonus;
        bool greedy=true;
        bool use_sharded_accept=(can_sharded_accept && width>1 && b<=16);
        for(int i=0;i<b;++i) {
            auto& q=*qs[i]; int start=q.total_len()-1, slot=acquire(q.request_id);
            auto& state=states.at(q.request_id); int32_t hist[3];
            if(start==state.committed_len) std::copy_n(state.engram_hist,3,hist); else history_before(q,start,pad,hist);
            sync_table(slot,q.kv_slot_ids,start+width);
            for(int j=0;j<width;++j) {
                int row=i*width+j; ids[row]=j?q.pending_draft_tokens[j-1]:request_token(q,start);
                pos[row]=start+j; loc[row]=q.kv_slot_ids.at(pos[row]); rs[row]=slot;
                hasher.hash_single(ids[row],pos[row],hist,hashes.data()+size_t(row)*2*Model::ENGRAM_HASH_COLS);
                shift_history(hist,ids[row]);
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
            if(n!=m) for(int r=0;r<rt.num_gpus();++r) {
                device(r); auto& g=gs[r]; auto st=rt.stream(r);
                upload(g.prefill_tok_idx,keep.data(),n,st);
                // Gather out-of-place: compacting into dspark_feat itself races
                // later blocks that still read uncompacted feature rows.
                ops::gather_rows_bf16(g.dspark_feat,g.prefill_tok_idx,g.prefill_ar_peer,n,3*H,st);
                copy_dev(g.dspark_feat,g.prefill_ar_peer,size_t(n)*3*H,st);
            }
            commit(n,cp.data(),cl.data());
            std::vector<std::vector<int32_t>> next;
            draft(active,at,ap,any_need_draft_logits,next);
            for(size_t i=0;i<active.size();++i) result[active[i]->request_id].draft_next_tokens=std::move(next[i]);
        }
        barrier(rt);
        check_tile_guard(guard);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
        for(auto* q:qs) result.at(q->request_id).step_ms=ms;
    }
    return result;
}
}

std::unordered_map<std::string,StepOutput> DeepSeekV41ModelPackage::decode_step(const std::vector<GenerationRequest*>& reqs) {
    // decode_step must ignore any old speculative plan still on the request.
    return verify_batch(reqs,1,dspark_enabled_,false,eos_ids_,engram_hasher_,pad_token_id_,max_pos_embed_,gpu_rt_,gpus_,req_states_,pinned_guard_,
        [&](const auto& id){return acquire_req_slot(id);},[&](auto&&... v){sync_req_to_token(v...);},
        [&](auto&&... v){run_decode_verify_forward(v...);},
        [&](auto& qs,int,int m,auto& a,auto& lp){std::vector<GpuSampleJob> jobs;
            for(int i=0;i<m;++i) jobs.push_back({qs[i],i,1,false,nullptr,int(qs[i]->output_token_ids.size())});
            sample_rows_gpu_zero_d2h(jobs,m,false,a,lp);},
        [&](int n,auto p,auto l){run_dspark_commit_kv(n,p,l);},[&](auto&&... v){run_dspark_draft_batch(v...);});
}
std::unordered_map<std::string,StepOutput> DeepSeekV41ModelPackage::spec_decode_batch(const std::vector<GenerationRequest*>& reqs) {
    if(!dspark_enabled_ || std::any_of(reqs.begin(),reqs.end(),[&](const auto* q){
        return q->pending_draft_tokens.size()!=DSPARK_BLOCK || q->total_len()+DSPARK_BLOCK>std::min(gpus_[0].max_req_stride,max_pos_embed_);
    })) return decode_step(reqs);
    // Fast Unified Single-Graph Greedy Speculative Path (TP4, GPU zero-copy Engram, all simple greedy, no VL):
    // Fuses Target Verify (Mode B targeted tv_w8a16) + Greedy Accept + Commit KV + 3-Stage Draft into
    // ONE 4-GPU HIP graph launch with ONE host sync and pinned staging!
    const bool can_fused_greedy = (tp_size_==4 && enable_hip_graphs_ && pinned_step_!=nullptr &&
        engram_tables_[0].use_gpu_zerocopy && engram_tables_[1].use_gpu_zerocopy &&
        !reqs.empty() && int(reqs.size())<=VMAX/DSPARK_VERIFY_W &&
        std::all_of(reqs.begin(),reqs.end(),[&](const auto* q){
            const auto& sp=q->sampling;
            // Require enough context headroom for the follow-up draft block too.
            return sp.is_greedy() && !q->needs_slow_sampling() &&
                   q->total_len()+DSPARK_VERIFY_W+DSPARK_BLOCK<=std::min(gpus_[0].max_req_stride,max_pos_embed_);
        }));
    if(can_fused_greedy) {
        auto t0=Clock::now();
        const int b=int(reqs.size()), w=DSPARK_VERIFY_W, m=b*w;
        auto* stg=pinned_step_;
        int length=0;
        bool vl=false;
        for(int i=0;i<b;++i) {
            auto& q=*reqs[i]; int start=q.total_len()-1, slot=acquire_req_slot(q.request_id);
            auto& state=req_states_.at(q.request_id); int32_t hist[3];
            if(start==state.committed_len) std::copy_n(state.engram_hist,3,hist);
            else history_before(q,start,pad_token_id_,hist);
            sync_req_to_token(slot,q.kv_slot_ids,start+w);
            for(int j=0;j<w;++j) {
                int row=i*w+j;
                int32_t tok=j?q.pending_draft_tokens[j-1]:request_token(q,start);
                int32_t p=start+j, sl=q.kv_slot_ids.at(p);
                if(tok==vision_cfg_.image_token_id) vl=true;
                stg->ids[row]=tok; stg->pos[row]=p; stg->loc[row]=sl; stg->req[row]=slot;
                stg->c2_loc[row]=(p&1)?sl:0;
                // Mode B targeted candidate for row j is the next draft token (j<w-1), or -1 (blind) for bonus row j==w-1!
                stg->tv_cand[row]=(j+1<w)?int64_t(q.pending_draft_tokens[j]):-1;
                int64_t htmp[2*ENGRAM_HASH_COLS];
                engram_hasher_.hash_single(tok,p,hist,htmp);
                std::copy_n(htmp,ENGRAM_HASH_COLS,stg->eng_h0+size_t(row)*ENGRAM_HASH_COLS);
                std::copy_n(htmp+ENGRAM_HASH_COLS,ENGRAM_HASH_COLS,stg->eng_h1+size_t(row)*ENGRAM_HASH_COLS);
                shift_history(hist,tok);
            }
            length=std::max(length,start+w);
        }
        if(!vl) {
            const int score_cap=gpus_[0].idx_scores_cap;
            const int c1=bucket_rad_lmax(length,score_cap);
            const int c2l=length<2?0:bucket_rad_lmax(length/2,score_cap);
            if(c1<=score_cap && c2l<=score_cap) {
                for(int r=0;r<4;++r) {
                    device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
                    upload(g.dyn_ids,stg->ids,m,st);
                    upload(g.dyn_pos,stg->pos,m,st);
                    upload(g.dyn_loc,stg->loc,m,st);
                    upload(g.dyn_req,stg->req,m,st);
                    upload(g.dyn_c2_loc,stg->c2_loc,m,st);
                    upload(g.tv_cand_ids,stg->tv_cand,m,st);
                    upload(g.eng_hash_ids,stg->eng_h0,size_t(m)*ENGRAM_HASH_COLS,st);
                    upload(g.eng_hash_ids_l14,stg->eng_h1,size_t(m)*ENGRAM_HASH_COLS,st);
                }
                int64_t key=((int64_t(b)*16+bucket_rad_id(c1))*16+bucket_rad_id(c2l));
                graph_or_eager(gpu_rt_,fused_spec_graphs_,true,key,[&](int r){
                    emit_fused_greedy_spec_graph_body(r,b,w,c2l,c1);
                });
                // Single pinned D2H of BOTH target argmax + next draft block from rank 0,
                // followed by barrier(gpu_rt_) so ranks 1..3 finish their pinned H2D/graph before
                // the next step mutates `pinned_step_` or captures a new graph!
                const int dm=b*DSPARK_BLOCK;
                device(0); auto st0=gpu_rt_.stream(0);
                download(stg->argmax_out,gpus_[0].tv_argmax_out,m,st0);
                download(stg->draft_out,gpus_[0].markov_draft_out,dm,st0);
                barrier(gpu_rt_);
                check_tile_guard(pinned_guard_);
                std::unordered_map<std::string,StepOutput> result;
                double ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
                for(int i=0;i<b;++i) {
                    auto& q=*reqs[i]; auto& state=req_states_.at(q.request_id);
                    const int row=i*w;
                    state.has_draft_logits=false;
                    std::vector<int32_t> acc_toks; acc_toks.reserve(w);
                    int generated=int(q.output_token_ids.size());
                    bool hit_term=false;
                    for(int j=0;j<w;++j) {
                        int32_t id=int32_t(stg->argmax_out[row+j]);
                        acc_toks.push_back(id);
                        if(terminal(q,id,eos_ids_,++generated)) { hit_term=true; break; }
                        if(j+1==w || id!=q.pending_draft_tokens[j]) break;
                    }
                    history_before(q,stg->pos[row],pad_token_id_,state.engram_hist);
                    for(int j=0;j<int(acc_toks.size());++j) shift_history(state.engram_hist,stg->ids[row+j]);
                    state.committed_len=stg->pos[row]+int(acc_toks.size());
                    auto& so=result[q.request_id];
                    so.accepted_count=int(acc_toks.size());
                    so.used_spec_decode=true;
                    so.spec_steps_executed=true;
                    so.spec_draft_tokens_proposed=DSPARK_BLOCK;
                    so.next_token_ids=std::move(acc_toks);
                    if(!hit_term) {
                        so.draft_next_tokens.assign(stg->draft_out+i*DSPARK_BLOCK,stg->draft_out+(i+1)*DSPARK_BLOCK);
                    }
                    so.step_ms=ms;
                }
                return result;
            }
        }
    }
    const bool can_sacc=(tp_size_==4 && dsv_rt_.aux_dspark_sharded_accept_xgmi!=nullptr);
    return verify_batch(reqs,DSPARK_VERIFY_W,true,can_sacc,eos_ids_,engram_hasher_,pad_token_id_,max_pos_embed_,gpu_rt_,gpus_,req_states_,pinned_guard_,
        [&](const auto& id){return acquire_req_slot(id);},[&](auto&&... v){sync_req_to_token(v...);},
        [&](auto&&... v){run_decode_verify_forward(v...);},
        [&](auto& qs,int w,int m,auto& a,auto& lp){std::vector<GpuSampleJob> jobs;
            for(int i=0;i<int(qs.size());++i) jobs.push_back({qs[i],i*w,w,true,qs[i]->pending_draft_tokens.data(),int(qs[i]->output_token_ids.size())});
            sample_rows_gpu_zero_d2h(jobs,m,false,a,lp);},
        [&](int n,auto p,auto l){run_dspark_commit_kv(n,p,l);},[&](auto&&... v){run_dspark_draft_batch(v...);});
}
StepOutput DeepSeekV41ModelPackage::spec_decode_step(GenerationRequest& req,int,ExecutionLane) {
    auto out=spec_decode_batch({&req}); return std::move(out.at(req.request_id));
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
