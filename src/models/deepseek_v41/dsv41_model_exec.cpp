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
        // q_group_size=1 is valid for mixed requests, including unrelated decode rows.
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
          float route,float limit,float eps,float hc_eps,int iters,Stream st) {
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
    check(rt.moe_layer_tail_persistent(&lt,&gp,&ap,st),"persistent layer tail");
}
} // namespace

void DeepSeekV41ModelPackage::tp_allreduce_bf16_stream(int r,uint16_t* const bufs[kMaxGpus],uint16_t* dst,int elems,Stream st) {
    device(r);
    if(tp_size_==4) ops::p2p_allreduce_bf16_tp4(bufs,dst,elems,st);
    else ops::p2p_allreduce_bf16_tp8(bufs,dst,elems,st);
}
void DeepSeekV41ModelPackage::tp_allreduce_bf16(uint16_t* bufs[kMaxGpus],int elems) {
    // The local result must not overwrite any peer's input until all reads finish.
    barrier(gpu_rt_);
    for(int r=0;r<tp_size_;++r) tp_allreduce_bf16_stream(r,bufs,gpus_[r].prefill_ar_peer,elems,gpu_rt_.stream(r));
    barrier(gpu_rt_);
    for(int r=0;r<tp_size_;++r) { device(r); copy_dev(bufs[r],gpus_[r].prefill_ar_peer,elems,gpu_rt_.stream(r)); }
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
void mhc(G& g,rocblas_handle blas,const L& l,bool ffn,int m,float eps,float hc_eps,int iters,Stream st) {
    auto residual=ffn?g.res_hc_b:g.res_hc_a;
    auto fn=ffn?l.hc_ffn_fn_f32:l.hc_attn_fn_f32;
    constexpr int width=HC*H, tile=Model::MAX_PREFILL_CHUNK/HC;
    const float one=1,zero=0;
    for(int i=0;i<m;i+=tile) {
        const int rows=std::min(tile,m-i);
        ops::bf16_to_fp32(residual+size_t(i)*width,g.f32_scratch,rows*width,st);
        check(rocblas_sgemm(blas,rocblas_operation_transpose,rocblas_operation_none,24,rows,width,
            &one,fn,width,g.f32_scratch,width,&zero,g.prefill_hc_mixes+i*24,24),"mHC stream mixes");
    }
    ops::mhc_scale_mixes_by_rsqrt(residual,g.prefill_hc_mixes,m,width,eps,st);
    ops::mhc_mix_sinkhorn_f32(g.prefill_hc_mixes,ffn?l.hc_ffn_scale:l.hc_attn_scale,
        ffn?l.hc_ffn_base:l.hc_attn_base,ffn?g.pre_buf_a:g.pre_buf_b,g.post_buf,g.comb_buf,m,iters,hc_eps,st);
    ops::mhc_post_bf16(g.sub_out,residual,g.post_buf,g.comb_buf,ffn?g.res_hc_a:g.res_hc_b,m,H,st);
}
// BLAS/dequantized path is also the native TP8 tail: the persistent grouped
// kernel is specialized for I_local=576 and four peers, regardless of its tp field.
template<class G,class Layer,class Next,class Reduce>
void portable_tail(rt::GpuRuntime& rt,G* gs,Layer layer,Next next,Reduce reduce,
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
    reduce(parts.data(),m*H);
    // The FFN input and router weights are replicated; calculate the routing
    // plan once, then use exactly the same buckets on every rank.
    std::vector<int32_t> ids(size_t(m)*top); std::vector<float> weights(ids.size());
    for(int r=0;r<tp;++r) {
        device(r); auto& g=gs[r]; const auto& l=layer(r); auto st=rt.stream(r);
        mhc(g,rt.blas(r),l,false,m,eps,hc_eps,iters,st);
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
        mhc(g,rt.blas(r),layer(r),true,m,eps,hc_eps,iters,st);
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
    portable_tail(gpu_rt_,gpus_,[&](int r)->auto&{return gpus_[r].layers[lid];},
        [&](int r){auto& g=gpus_[r]; return lid+1==num_layers_?g.final_norm_w:
                    g.layers[lid+1].engram_idx<0?g.layers[lid+1].attn_norm:nullptr;},
        [&](auto p,int n){tp_allreduce_bf16(p,n);},
        m,false,vl,vision_cfg_.image_token_id,norm_eps_,hc_eps_,hc_sinkhorn_iters_,route_scale_,swiglu_limit_);
}

namespace {
template<class G>
void tv_head(DeepSeekV41Runtime& rt,G* gs,int r,int tp,int m,Stream st) {
    auto& g=gs[r];
    TvW8A16Params p{{},g.norm_buf,nullptr,nullptr,g.lm_head_i8_pack,g.lm_head_meta,g.lm_head_w,nullptr,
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

void DeepSeekV41ModelPackage::emit_decode_verify_graph_body(int r,int m,int c2,int c1,bool extra,bool capture,bool greedy) {
    auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
    embed(dsv_rt_,gpus_,r,tp_size_,m,g.layers.front(),norm_eps_,st);
    ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st);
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
        front(dsv_rt_,g,l,g.swa_kv_cache[lid],m,norm_eps_,st);
        if(l.is_kv_source) compressor(dsv_rt_,g,l,m,max_pos_embed_,C2_RING_SIZE,norm_eps_,st);
        const int lmax=l.compress_ratio==2?c2:l.compress_ratio?c1:0;
        if(l.is_index_source) indexer(dsv_rt_,g,l,lid,candidate_source_layer_,m,max_pos_embed_,lmax,st);
        attention(dsv_rt_,g,l,g.swa_kv_cache[lid],m,WINDOW_SIZE,extra && lmax>0,false,tp_size_,st);
        auto next=lid+1==num_layers_?g.final_norm_w:(g.layers[lid+1].engram_idx<0?g.layers[lid+1].attn_norm:nullptr);
        tail(dsv_rt_,gpus_,r,l,next,m,false,route_scale_,swiglu_limit_,norm_eps_,hc_eps_,hc_sinkhorn_iters_,st);
    }
    if(greedy) tv_head(dsv_rt_,gpus_,r,tp_size_,m,st); else lm_head(dsv_rt_,g,g.norm_buf,m,true,st);
}

void DeepSeekV41ModelPackage::run_decode_verify_forward(const std::vector<GenerationRequest*>& reqs,int w,
    const std::vector<int32_t>& ids,const std::vector<int32_t>& pos,const std::vector<int32_t>& slots,
    const std::vector<int32_t>& req_slots,const std::vector<int64_t>& hashes,bool capture,bool greedy,std::vector<int32_t>& argmax) {
    const int m=int(ids.size());
    if(w<1 || m==0 || m!=w*int(reqs.size()) || m>VMAX) throw std::invalid_argument("invalid verify batch geometry");
    const int length=*std::max_element(pos.begin(),pos.end())+1;
    std::vector<int32_t> c2(m),kpos(m),kslot(m);
    for(int i=0;i<m;++i) {
        c2[i]=(pos[i]&1)?slots[i]:0;
        kpos[i]=std::max(0,pos[i]-1); kslot[i]=c2[i]?c2[i]:-1;
    }
    std::array<std::vector<int64_t>,2> h{layer_hashes(hashes.data(),m,0),layer_hashes(hashes.data(),m,1)};
    hipStream_t streams[kMaxGpus]{};
    for(int r=0;r<tp_size_;++r) {
        device(r); auto& g=gpus_[r]; auto st=streams[r]=gpu_rt_.stream(r);
        if(length>g.max_req_stride || length>max_pos_embed_) throw std::out_of_range("verify position outside model context");
        ensure_idx_scores_cap(r,m,length);
        upload(g.dyn_ids,ids.data(),m,st); upload(g.dyn_pos,pos.data(),m,st);
        upload(g.dyn_loc,slots.data(),m,st); upload(g.dyn_req,req_slots.data(),m,st);
        upload(g.dyn_c2_loc,c2.data(),m,st);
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
        // Long contexts use eager RAD: growing scratch cannot invalidate pointers
        // in previously captured graphs. Short graphs contain no score pointers.
        int c1=length<=IK?IK:length,c2l=length<2?0:(length/2<=IK?IK:length/2);
        int64_t key=(((int64_t(m)*2+(c2l>0))*2+capture)*2+greedy);
        graph_or_eager(gpu_rt_,target_graphs_,enable_hip_graphs_ && length<=IK,key,[&](int r){
            emit_decode_verify_graph_body(r,m,c2l,c1,true,capture,greedy);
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
void draft_head(DeepSeekV41Runtime& rt,G* gs,int r,int tp,int b,bool sampled,Stream st) {
    auto& g=gs[r]; lm_head(rt,g,g.norm_buf,b*Model::DSPARK_BLOCK,false,st);
    MarkovDraftParams4 p{{},g.draft_logits_bf16,g.markov_anchors,g.markov_w1,g.markov_w2_pack,
        sampled?g.markov_temps:nullptr,g.markov_offset,g.markov_draft_out,nullptr,nullptr,g.markov_part,g.markov_flags,
        g.ctl_markov,0x61726b445350ULL,b,Model::DSPARK_BLOCK,g.vocab_start,g.shard_rows,g.shard_rows,0,sampled,sampled,r,tp,0};
    ipc_launch(rt.markov_draft,p,gs,&G::ipc_markov,tp,st,"Markov draft");
}
}
void DeepSeekV41ModelPackage::emit_dspark_draft_graph_body(int r,int b,bool sampled) {
    auto& g=gpus_[r]; auto st=gpu_rt_.stream(r); const int m=b*DSPARK_BLOCK;
    draft_start(dsv_rt_,gpus_,r,tp_size_,b,norm_eps_,st);
    for(int s=0;s<NUM_MTP;++s) {
        auto& l=g.mtp_layers[s];
        front(dsv_rt_,g,l,g.mtp_swa_kv_cache[s],m,norm_eps_,st);
        attention(dsv_rt_,g,l,g.mtp_swa_kv_cache[s],m,192,false,false,tp_size_,st);
        auto next=s+1<NUM_MTP?g.mtp_layers[s+1].attn_norm:g.mtp_final_norm;
        tail(dsv_rt_,gpus_,r,l,next,m,true,route_scale_,swiglu_limit_,norm_eps_,hc_eps_,hc_sinkhorn_iters_,st);
    }
    draft_head(dsv_rt_,gpus_,r,tp_size_,b,sampled,st);
}
void DeepSeekV41ModelPackage::run_dspark_draft_batch(const std::vector<GenerationRequest*>& reqs,
        const std::vector<int32_t>& anchors,const std::vector<int32_t>& apos,std::vector<std::vector<int32_t>>& out) {
    out.resize(reqs.size());
    constexpr int batch_cap=VMAX/DSPARK_VERIFY_W;
    for(size_t off=0;off<reqs.size();off+=batch_cap) {
        const int b=int(std::min<size_t>(batch_cap,reqs.size()-off)),m=b*DSPARK_BLOCK;
        std::vector<int32_t> ids(m,dspark_noise_token_id_),pos(m),slots(m),rs(b);
        std::vector<float> temps(b); std::vector<int64_t> a(b); bool sampled=false;
        for(int i=0;i<b;++i) {
            const auto& req=*reqs[off+i]; rs[i]=req_states_.at(req.request_id).slot_id;
            a[i]=ids[i*DSPARK_BLOCK]=anchors[off+i]; temps[i]=req.sampling.is_greedy()?0.f:req.sampling.temperature;
            sampled|=temps[i]>0;
            for(int j=0;j<DSPARK_BLOCK;++j) { int row=i*DSPARK_BLOCK+j; pos[row]=apos[off+i]+1+j; slots[row]=draft_tmp_slot_base_+row; }
        }
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
            upload(g.dyn_ids,ids.data(),m,st); upload(g.dyn_pos,pos.data(),m,st); upload(g.dyn_loc,slots.data(),m,st);
            upload(g.draft_req_slots,rs.data(),b,st); upload(g.draft_anchor_pos,apos.data()+off,b,st);
            upload(g.markov_anchors,a.data(),b,st); upload(g.markov_temps,temps.data(),b,st);
        }
        if(tp_size_==4) graph_or_eager(gpu_rt_,draft_graphs_,enable_hip_graphs_,2*b+sampled,[&](int r){
            emit_dspark_draft_graph_body(r,b,sampled);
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
                portable_tail(gpu_rt_,gpus_,[&](int r)->auto&{return gpus_[r].mtp_layers[s];},
                    [&](int r){auto& g=gpus_[r];return s+1<NUM_MTP?g.mtp_layers[s+1].attn_norm:g.mtp_final_norm;},
                    [&](auto p,int n){tp_allreduce_bf16(p,n);},
                    m,true,false,vision_cfg_.image_token_id,norm_eps_,hc_eps_,hc_sinkhorn_iters_,route_scale_,swiglu_limit_);
            }
            for(int r=0;r<tp_size_;++r) {device(r); draft_head(dsv_rt_,gpus_,r,tp_size_,b,sampled,gpu_rt_.stream(r));}
        }
        device(0); std::vector<int64_t> result(m); download(result.data(),gpus_[0].markov_draft_out,m,gpu_rt_.stream(0));
        sync(gpu_rt_.stream(0));
        for(int i=0;i<b;++i) out[off+i].assign(result.begin()+i*DSPARK_BLOCK,result.begin()+(i+1)*DSPARK_BLOCK);
    }
}

namespace {
bool terminal(const GenerationRequest& q,int id,const std::unordered_set<int32_t>& eos,int generated) {
    const auto& s=q.sampling;
    return (s.max_tokens>0 && generated>=s.max_tokens) ||
        (!s.ignore_eos && eos.contains(id)) ||
        std::find(s.stop_token_ids.begin(),s.stop_token_ids.end(),id)!=s.stop_token_ids.end() ||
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
            run_dspark_draft_batch({&req},{id},{end-1},drafts); so.draft_next_tokens=std::move(drafts[0]);
        }
    }
    barrier(gpu_rt_);
    check_tile_guard(pinned_guard_);
    so.step_ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
    return so;
}

// Ordinary decode and speculative verification share the forward, sampling and
// commit machinery. A one-row block is decode; a six-row block includes five
// predictions. The output's last token has NOT been input to the target yet.
namespace {
template<class Forward,class Sample,class Commit,class Draft,class Acquire,class Sync,class States,class G>
std::unordered_map<std::string,StepOutput> verify_batch(const std::vector<GenerationRequest*>& reqs,int width,
        bool dspark,const std::unordered_set<int32_t>& eos,const Dsv41EngramHasher& hasher,int pad,int maxpos,
        rt::GpuRuntime& rt,G* gs,States& states,const uint32_t* guard,Acquire acquire,Sync sync_table,
        Forward forward,Sample sample,Commit commit,Draft draft) {
    std::unordered_map<std::string,StepOutput> result; const int cap=VMAX/width;
    for(size_t off=0;off<reqs.size();off+=cap) {
        auto t0=Clock::now();
        const int b=int(std::min<size_t>(cap,reqs.size()-off)),m=b*width;
        std::vector<GenerationRequest*> qs(reqs.begin()+off,reqs.begin()+off+b);
        std::vector<int32_t> ids(m),pos(m),loc(m),rs(m),argmax;
        std::vector<int64_t> hashes(size_t(m)*2*Model::ENGRAM_HASH_COLS); bool greedy=true;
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
            greedy=greedy && q.sampling.is_greedy() && !q.needs_slow_sampling();
        }
        forward(qs,width,ids,pos,loc,rs,hashes,dspark,greedy,argmax);
        std::vector<std::vector<int32_t>> acc(b); std::vector<std::vector<TokenLogprobInfo>> lp(b);
        if(greedy) {
            for(int i=0;i<b;++i) {
                auto& q=*qs[i]; int generated=int(q.output_token_ids.size());
                for(int j=0;j<width;++j) {
                    int id=argmax[i*width+j]; acc[i].push_back(id);
                    if(terminal(q,id,eos,++generated) || j+1==width || id!=q.pending_draft_tokens[j]) break;
                }
            }
        } else sample(qs,width,m,acc,lp);
        std::vector<int32_t> keep,cp,cl,at,ap; std::vector<GenerationRequest*> active;
        for(int i=0;i<b;++i) {
            auto& q=*qs[i]; auto& state=states.at(q.request_id); const int row=i*width;
            history_before(q,pos[row],pad,state.engram_hist);
            for(int j=0;j<int(acc[i].size());++j) {
                keep.push_back(row+j); cp.push_back(pos[row+j]); cl.push_back(loc[row+j]); shift_history(state.engram_hist,ids[row+j]);
            }
            state.committed_len=pos[row]+int(acc[i].size());
            int id=acc[i].back();
            if(dspark && !terminal(q,id,eos,int(q.output_token_ids.size()+acc[i].size())) &&
               state.committed_len+Model::DSPARK_BLOCK<=std::min(maxpos,gs[0].max_req_stride)) {
                active.push_back(&q); at.push_back(id); ap.push_back(state.committed_len-1);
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
            draft(active,at,ap,next);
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
    return verify_batch(reqs,1,dspark_enabled_,eos_ids_,engram_hasher_,pad_token_id_,max_pos_embed_,gpu_rt_,gpus_,req_states_,pinned_guard_,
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
    return verify_batch(reqs,DSPARK_VERIFY_W,true,eos_ids_,engram_hasher_,pad_token_id_,max_pos_embed_,gpu_rt_,gpus_,req_states_,pinned_guard_,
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
        std::unordered_map<int32_t,int32_t> history;
        if(sp.has_penalties()) {
            for(auto id:q.prompt_token_ids) ++history[id];
            for(auto id:q.output_token_ids) ++history[id];
        }
        std::unordered_map<int32_t,float> biases;
        for(auto [id,val]:sp.logit_bias) if(id>=0 && id<vocab_size_ && std::isfinite(val)) biases[id]+=val;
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
                bool suppress=j+job.generated_base<sp.min_tokens;
                tr.bias_offset=int(bias_ids.size());
                for(auto [id,val]:biases) if(!suppress || !eos_ids_.contains(id)) {bias_ids.push_back(id); bias_vals.push_back(val);}
                if(suppress) for(auto eos:eos_ids_) {bias_ids.push_back(eos); bias_vals.push_back(-1e30f);}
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
                if(sp.has_penalties() && draft_ids[row]>=0) ++history[draft_ids[row]];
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
    // The core transform kernel doesn't synchronize between its three operations.
    // Use separate passes so a token present in more than one set cannot race.
    std::array<std::vector<Tr>,3> pass;
    for(int k=0;k<3;++k) {
        pass[k]=transforms;
        for(auto& tr:pass[k]) {
            if(k!=0) tr.pen_count=0;
            if(k!=1) tr.bias_count=0;
            if(k!=2) tr.bitmask_row=-1;
        }
    }
    for(int r=0;r<tp_size_;++r) {
        device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
        if(compute_head) lm_head(dsv_rt_,g,g.norm_buf,rows,true,st);
        upload(g.lt_pen_ids,pen_ids.data(),pen_ids.size(),st); upload(g.lt_pen_cnts,counts.data(),counts.size(),st);
        upload(g.lt_bias_ids,bias_ids.data(),bias_ids.size(),st); upload(g.lt_bias_vals,bias_vals.data(),bias_vals.size(),st);
        upload(g.lt_bitmasks,masks.data(),masks.size(),st);
        for(int k=0;k<3;++k) {
            if((k==0 && pen_ids.empty()) || (k==1 && bias_ids.empty()) || (k==2 && masks.empty())) continue;
            upload(g.lt_rows,pass[k].data(),rows,st);
            gpu::apply_logit_transforms_f32(g.lm_logits_f32,g.lt_rows,g.lt_bitmasks,words,g.lt_pen_ids,g.lt_pen_cnts,
                g.lt_bias_ids,g.lt_bias_vals,g.vocab_start,g.shard_rows,rows,st);
        }
        upload(g.stoch_draft_toks,draft_ids.data(),rows,st);
        auto summarize=[&](const float* inv){
            upload(g.stoch_inv_t,inv,rows,st);
            gpu::shard_topk64_lse_f32(g.lm_logits_f32,g.stoch_inv_t,g.stoch_draft_toks,g.vocab_start,g.shard_rows,rows,
                g.stoch_top_vals,g.stoch_top_ids,g.stoch_stats,st);
        };
        if(need_scaled_z) {
            summarize(inv_temp.data());
            for(int row=0;row<rows;++row) download(initial[row*tp_size_+r].scaled.data(),g.stoch_stats+row*4,4,st);
        }
        summarize(unit.data());
        for(int row=0;row<rows;++row) {
            auto& s=initial[row*tp_size_+r];
            download(s.values.data(),g.stoch_top_vals+row*64,64,st); download(s.ids.data(),g.stoch_top_ids+row*64,64,st);
            download(s.stats.data(),g.stoch_stats+row*4,4,st);
        }
    }
    barrier(gpu_rt_);
    thread_local std::mt19937_64 rng(std::random_device{}());
    std::uniform_real_distribution<double> uniform(0,1);
    using Candidate=std::pair<float,int32_t>;
    auto higher=[](const Candidate& a,const Candidate& b){return a.first!=b.first?a.first>b.first:a.second<b.second;};
    for(size_t b=0;b<jobs.size();++b) {
        const auto& job=jobs[b]; auto& q=*job.req; auto& sp=q.sampling; bool want_lp=sp.logprobs || sp.top_logprobs>0;
        std::mt19937_64 seeded;
        if(sp.seed) seeded.seed(*sp.seed^(uint64_t(job.generated_base)*0x9e3779b97f4a7c15ULL));
        auto& gen=sp.seed?seeded:rng;
        for(int j=0;j<valid[b];++j) {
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
            // Each shard summary guarantees its maximum, but not that all
            // tokens above the 64th merged value were returned (flat logits).
            // Refine only when the unexamined tail could affect the draw,
            // nucleus boundary, or reported top-logprobs. No vocab-sized copy.
            std::array<float,Model::kMaxGpus> upper{};
            for(int r=0;r<tp_size_;++r) upper[r]=summaries[r].stats[0];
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
                        (keep<=guaranteed && sp.min_p>0 && logit_mass(unseen)<sp.min_p &&
                         (keep<int(cand.size()) || exhausted)));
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
                    upper[r]=s.stats[0]; collect(s);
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
