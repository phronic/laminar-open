// SPDX-License-Identifier: Apache-2.0
#include "dsv41_exec_common.hpp"

namespace laminar::dsv41 {
using namespace detail;

void DeepSeekV41ModelPackage::tp_allreduce_bf16_stream(int r,uint16_t* const bufs[kMaxGpus],uint16_t* dst,int elems,Stream st) {
    device(r);
    if(tp_size_==4) ops::p2p_allreduce_bf16_tp4(bufs,dst,elems,st);
    else ops::p2p_allreduce_bf16_tp8(bufs,dst,elems,st);
}
void DeepSeekV41ModelPackage::tp_allreduce_bf16(uint16_t* bufs[kMaxGpus],int elems) {
    if((tp_size_==4 || tp_size_==8) && elems>=32) {
        // 1-launch zero-event xGMI Reduce-Scatter + Direct P2P Push for both TP4 and TP8!
        uint16_t* dsts[kMaxGpus]{};
        uint32_t* flgs[kMaxGpus]{};
        for(int r=0;r<tp_size_;++r) { dsts[r]=gpus_[r].prefill_ar_peer; flgs[r]=gpus_[r].ar_xgmi_flags; }
        const uint32_t ep=++ar_xgmi_epoch_;
        for(int r=0;r<tp_size_;++r) {
            device(r); auto st=gpu_rt_.stream(r);
            if(tp_size_==4) ops::xgmi_allreduce_bf16_tp4_prefill(bufs,dsts,flgs,r,elems,ep,st);
            else ops::xgmi_allreduce_bf16_tp8_prefill(bufs,dsts,flgs,r,elems,ep,st);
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

void DeepSeekV41ModelPackage::run_prefill_layers_range(
    int l_begin, int l_end, int m, int start,
    bool vl, const std::array<const int64_t*, 2>& engram_h, bool capture,
    int hb_tree_b, int hb_tree_w, const int32_t* hb_row_base,
    const std::vector<LayerTransferHandle>* h2d_handles) {
    if (l_begin >= l_end) return;
    // layer range using pre-assigned deterministic epochs for `xgmi_allreduce_bf16_tp4_prefill`!
    // Eliminates ALL cross-GPU submission skew (was 640us/AR * 80 = 51ms + 200ms CPU launch stalls)!
    const bool fast_tp_parallel = ((tp_size_ == 4 || tp_size_ == 8) && gpus_[0].layers[0].w13_p && gpus_[0].layers[0].w2_p && dsv_rt_.moe_grouped);
    if (!fast_tp_parallel) {
        for (int lid = l_begin; lid < l_end; ++lid) {
            if (h2d_handles && kv_xfer_) {
                for (const auto& hh : *h2d_handles) kv_xfer_->wait_layer_h2d_on_compute(hh, lid);
            }
            int ei = gpus_[0].layers[lid].engram_idx;
            run_prefill_layer(lid, m, start, 0, nullptr, nullptr, vl, ei >= 0 ? engram_h[ei] : nullptr, capture);
        }
        return;
    }
    for (int lid = l_begin; lid < l_end; ++lid) {
        const int ei = gpus_[0].layers[lid].engram_idx;
        if (ei >= 0 && !engram_tables_[ei].use_gpu_zerocopy) {
            for (int l2 = l_begin; l2 < l_end; ++l2) {
                if (h2d_handles && kv_xfer_) {
                    for (const auto& hh : *h2d_handles) kv_xfer_->wait_layer_h2d_on_compute(hh, l2);
                }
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
    const int tp = tp_size_;
    uint16_t* eng_parts[kMaxGpus]{};
    uint16_t* sub_parts[kMaxGpus]{};
    uint16_t* dst_peers[kMaxGpus]{};
    uint32_t* flg_peers[kMaxGpus]{};
    for (int i = 0; i < tp; ++i) {
        eng_parts[i] = gpus_[i].eng_kv_part;
        sub_parts[i] = gpus_[i].sub_out;
        dst_peers[i] = gpus_[i].prefill_ar_peer;
        flg_peers[i] = gpus_[i].ar_xgmi_flags;
    }
    const bool use_comp_ar = (dsv_rt_.prefill_ar != nullptr && gpus_[0].ipc_prefill_ar != nullptr &&
                              m * H <= 8192 * 4096 && ((m * H) & 127) == 0 && m >= 64);
    const int ar_routing = (cfg_.enable_prefill_ar_aid && gpu_rt_.aid_routing_valid()) ? 1 : 0;
    const int ar_mode = (std::getenv("LAMINAR_PREFILL_AR_INT10") != nullptr)
                            ? 1
                            : ((tp == 8 || std::getenv("LAMINAR_PREFILL_AR_FP8") != nullptr) ? 2 : 1);
    const int ar_gwgs = (tp == 8)
                            ? ((ar_routing != 0) ? ((m <= 256) ? 64 : 128) : ((m <= 512) ? 256 : 64))
                            : ((m <= 256) ? 256 : 64);
    const int fused_ar_gwgs = (tp == 8) ? 304 : ((m <= 256) ? 256 : 304);
    const bool can_fused_ar_mhc = (use_comp_ar && ar_mode == 2 && (m % tp == 0) &&
                                   dsv_rt_.prefill_ar_mhc != nullptr &&
                                   std::getenv("LAMINAR_DISABLE_FUSED_AR_MHC") == nullptr);
    auto emit_prefill_ar = [&](int r, const uint16_t* x_in, uint16_t* out_buf, uint16_t* const parts[kMaxGpus],
                               int numel, uint32_t ep, Stream st, int gwgs_override = 0) {
        if (use_comp_ar && numel <= 8192 * 4096 && (numel & 127) == 0) {
            const int gwgs = (gwgs_override > 0) ? gwgs_override : ar_gwgs;
            if (tp == 4) {
                PrefillArParams4 p{};
                for (int i = 0; i < 4; ++i) p.ipc[i] = gpus_[i].ipc_prefill_ar;
                p.x = x_in; p.out = out_buf; p.ctl = gpus_[r].ctl_prefill_ar;
                p.rank = r; p.tp = 4; p.numel = numel; p.mode = ar_mode; p.grid_wgs = gwgs;
                p.hidden = H; p.eps = norm_eps_; p.fused_op = 0; p.routing_mode = ar_routing;
                if (ar_routing != 0) std::memcpy(p.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.xcc_peer_map));
                else for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = -1;
                check(dsv_rt_.prefill_ar(&p, st), "compressed AID prefill AR");
            } else {
                PrefillArParams8 p{};
                for (int i = 0; i < 8; ++i) p.ipc[i] = gpus_[i].ipc_prefill_ar;
                p.x = x_in; p.out = out_buf; p.ctl = gpus_[r].ctl_prefill_ar;
                p.rank = r; p.tp = 8; p.numel = numel; p.mode = ar_mode; p.grid_wgs = gwgs;
                p.hidden = H; p.eps = norm_eps_; p.fused_op = 0; p.routing_mode = ar_routing;
                if (ar_routing != 0) std::memcpy(p.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.xcc_peer_map));
                else for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = -1;
                check(dsv_rt_.prefill_ar(&p, st), "compressed AID prefill AR TP8");
            }
            return;
        }
        if (tp == 4) ops::xgmi_allreduce_bf16_tp4_prefill(parts, dst_peers, flg_peers, r, numel, ep, st);
        else ops::xgmi_allreduce_bf16_tp8_prefill(parts, dst_peers, flg_peers, r, numel, ep, st);
    };
    auto emit_mhc_mix = [&](int r, auto& g, const auto& l, bool ffn, bool rsqrt_ready, Stream mst, bool use_bulk_ws) {
        const uint16_t* res_in = ffn ? g.res_hc_b : g.res_hc_a;
        const uint16_t* fn_bf16 = ffn ? l.hc_ffn_fn_bf16 : l.hc_attn_fn_bf16;
        if (!rsqrt_ready || m == 256 || m == 384) {
            ops::mhc_mix_gemm_bf16_f32(res_in, fn_bf16, g.prefill_hc_mixes, g.f32_scratch,
                                       rsqrt_ready ? nullptr : g.prefill_res_rsqrt, m, norm_eps_, mst);
        } else if (gpu_rt_.gemm_bf16_to_f32_nt(r, m, 24, HC * H, res_in, fn_bf16, g.prefill_hc_mixes, mst, use_bulk_ws) != 0) {
            ops::mhc_mix_gemm_bf16_f32(res_in, fn_bf16, g.prefill_hc_mixes, g.f32_scratch,
                                       nullptr, m, norm_eps_, mst);
        }
    };
    auto emit_ar_mhc = [&](int r, auto& g, const auto& l, bool ffn, uint32_t ep, Stream st,
                           const uint16_t* next_nw, uint8_t* next_fp8, float* next_fp8_s,
                           bool rsqrt_ready, float* rsqrt_out,
                           uint32_t* xq_eo_out, float* xs_eo_out, bool in_is_f32 = false,
                           bool mix_precomputed = false) {
        if (can_fused_ar_mhc) {
            const uint16_t* res_in = ffn ? g.res_hc_b : g.res_hc_a;
            uint16_t* res_out = ffn ? g.res_hc_a : g.res_hc_b;
            const float* hsc = ffn ? l.hc_ffn_scale : l.hc_attn_scale;
            const float* hbs = ffn ? l.hc_ffn_base : l.hc_attn_base;
            float* pre_save = next_nw ? nullptr : (ffn ? g.pre_buf_a : g.pre_buf_b);
            if (!mix_precomputed) {
                emit_mhc_mix(r, g, l, ffn, rsqrt_ready, st, false);
            }
            if (tp == 4) {
                ops::Dsv41PrefillArMhcParams<PrefillArParams4> p{};
                for (int i = 0; i < 4; ++i) p.ar.ipc[i] = gpus_[i].ipc_prefill_ar;
                p.ar.x = in_is_f32 ? reinterpret_cast<const uint16_t*>(g.sub_out_f32) : g.sub_out;
                p.ar.out = next_nw ? g.norm_buf : nullptr;
                p.ar.resid = res_in; p.ar.out_resid = res_out; p.ar.gamma = next_nw;
                p.ar.ctl = g.ctl_prefill_ar; p.ar.rank = r; p.ar.tp = 4; p.ar.numel = m * H;
                p.ar.mode = 2; p.ar.grid_wgs = fused_ar_gwgs; p.ar.hidden = H; p.ar.eps = norm_eps_;
                p.ar.fused_op = 5; p.ar.out_fp8 = next_fp8; p.ar.out_fp8_s = next_fp8_s;
                p.ar.routing_mode = ar_routing; p.ar.in_is_f16_x4 = in_is_f32 ? 2 : 0;
                if (ar_routing != 0) std::memcpy(p.ar.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.ar.xcc_peer_map));
                else for (int x = 0; x < 8; ++x) p.ar.xcc_peer_map[x] = -1;
                p.mixes_raw = g.prefill_hc_mixes; p.res_rsqrt_in = g.prefill_res_rsqrt;
                p.hc_scale = hsc; p.hc_base = hbs; p.pre_out_save = pre_save;
                p.res_rsqrt_out = rsqrt_out; p.xq_eo_out = xq_eo_out; p.xs_eo_out = xs_eo_out;
                p.sinkhorn_iters = hc_sinkhorn_iters_; p.hc_eps = hc_eps_;
                check(dsv_rt_.prefill_ar_mhc(&p, st), "fused prefill AR+mHC TP4");
            } else {
                ops::Dsv41PrefillArMhcParams<PrefillArParams8> p{};
                for (int i = 0; i < 8; ++i) p.ar.ipc[i] = gpus_[i].ipc_prefill_ar;
                p.ar.x = in_is_f32 ? reinterpret_cast<const uint16_t*>(g.sub_out_f32) : g.sub_out;
                p.ar.out = next_nw ? g.norm_buf : nullptr;
                p.ar.resid = res_in; p.ar.out_resid = res_out; p.ar.gamma = next_nw;
                p.ar.ctl = g.ctl_prefill_ar; p.ar.rank = r; p.ar.tp = 8; p.ar.numel = m * H;
                p.ar.mode = 2; p.ar.grid_wgs = fused_ar_gwgs; p.ar.hidden = H; p.ar.eps = norm_eps_;
                p.ar.fused_op = 5; p.ar.out_fp8 = next_fp8; p.ar.out_fp8_s = next_fp8_s;
                p.ar.routing_mode = ar_routing; p.ar.in_is_f16_x4 = in_is_f32 ? 2 : 0;
                if (ar_routing != 0) std::memcpy(p.ar.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.ar.xcc_peer_map));
                else for (int x = 0; x < 8; ++x) p.ar.xcc_peer_map[x] = -1;
                p.mixes_raw = g.prefill_hc_mixes; p.res_rsqrt_in = g.prefill_res_rsqrt;
                p.hc_scale = hsc; p.hc_base = hbs; p.pre_out_save = pre_save;
                p.res_rsqrt_out = rsqrt_out; p.xq_eo_out = xq_eo_out; p.xs_eo_out = xs_eo_out;
                p.sinkhorn_iters = hc_sinkhorn_iters_; p.hc_eps = hc_eps_;
                check(dsv_rt_.prefill_ar_mhc(&p, st), "fused prefill AR+mHC TP8");
            }
            return;
        }
        emit_prefill_ar(r, g.sub_out, g.prefill_ar_peer, sub_parts, m * H, ep, st);
        const float* eff_rsqrt = (rsqrt_ready || mix_precomputed) ? g.prefill_res_rsqrt : nullptr;
        mhc(gpu_rt_, r, g, l, ffn, m, norm_eps_, hc_eps_, hc_sinkhorn_iters_, st, g.prefill_ar_peer, next_nw,
            next_fp8, next_fp8_s, eff_rsqrt, rsqrt_out, xq_eo_out, xs_eo_out, mix_precomputed);
    };

    const int groups = Model::O_GROUPS_TOTAL / tp;
    const int heads = Model::NUM_HEADS_TOTAL / tp;
    const int inter = Model::MOE_INTER_TOTAL / tp;
    constexpr int ecount = 384, top = 6;
    const bool pf_prof = (std::getenv("LAMINAR_DSV41_PF_PROF") != nullptr && l_end - l_begin >= 20);
    double pf_t[12]{};
    parallel_ranks(tp, [&](int r) {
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
        static const bool allow_dual_st = (std::getenv("LAMINAR_DISABLE_DUAL_STREAM_HB") == nullptr);
        Stream st_aux = gpu_rt_.comm_stream(r);
        const bool dual_st = (allow_dual_st && use_fp8_gemm && !pf_prof &&
                              m >= 256 && m <= Model::MAX_PREFILL_CHUNK && ((m & 31) == 0) &&
                              st_aux != nullptr && g.ev_hb_main != nullptr &&
                              g.ev_hb_sh != nullptr && g.ev_hb_mix != nullptr);
        rec(-1);
        for (int lid = l_begin; lid < l_end; ++lid) {
            if (h2d_handles && kv_xfer_) {
                for (const auto& hh : *h2d_handles) kv_xfer_->wait_layer_h2d_on_rank(hh, lid, r);
            }
            const auto& l = g.layers[lid];
            const int ei = l.engram_idx;
            if (ei >= 0) {
                if (engram_h[ei] != nullptr) {
                    upload(g.eng_hash_ids, engram_h[ei], size_t(m) * ENGRAM_HASH_COLS, st);
                }
                eng_gather(dsv_rt_, gpus_, r, tp, m, engram_tables_[ei],
                           (engram_h[ei] != nullptr) ? g.eng_hash_ids : (ei ? g.eng_hash_ids_l14 : g.eng_hash_ids), st);
                const int ek = ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM / tp;
                if (use_fp8_gemm && l.eng_wkv_fp8) {
                    gpu::quant_per_token_fp8_fnuz(g.eng_emb_local, g.pf_x_fp8, g.pf_x_fp8_s, m, ek, st);
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, 5 * H, ek, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.eng_wkv_fp8, l.eng_wkv_fp8_s, g.eng_kv_part, st) != 0)
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.eng_emb_local, l.eng_wkv_pack, l.eng_wkv_scale,
                            g.eng_kv_part, m, 5 * H, ek, st);
                } else {
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.eng_emb_local, l.eng_wkv_pack, l.eng_wkv_scale,
                        g.eng_kv_part, m, 5 * H, ek, st);
                }
                emit_prefill_ar(r, g.eng_kv_part, g.prefill_ar_peer, eng_parts, m * 5 * H, eng_ep[lid], st, (tp == 8) ? 256 : 0);
                ops::engram_gate_bf16(g.res_hc_a, g.prefill_ar_peer, l.eng_q_w, l.eng_k_w, vl ? g.dyn_ids : nullptr,
                    vision_cfg_.image_token_id, g.res_hc_a, m, H, norm_eps_, st);
                ops::mhc_pre_norm_bf16(g.res_hc_a, g.pre_buf_a, l.attn_norm, g.norm_buf, m, H, norm_eps_, st);
                norm_fp8_ready = false;
                res_rsqrt_ready = false;
            }
            rec(0);
            if (dual_st) {
                (void)hipEventRecord(g.ev_hb_main, st);
                (void)hipStreamWaitEvent(st_aux, g.ev_hb_main, 0);
                emit_mhc_mix(r, g, l, false, res_rsqrt_ready, st_aux, true);
                (void)hipEventRecord(g.ev_hb_mix, st_aux);
            }
            if (capture && dspark_target_set_.contains(lid)) {
                int slot = int(std::find(dspark_target_layers_, dspark_target_layers_ + 3, lid) - dspark_target_layers_);
                ops::mhc_stream_mean_bf16(g.res_hc_a, g.sub_out, m, H, st);
                ops::dspark_cat3_copy_bf16(g.sub_out, g.dspark_feat, slot, m, H, st);
            }
            auto freqs = l.compress_ratio ? g.freqs_comp : g.freqs_swa;
            const int lmax = l.compress_ratio ? (start + m) / l.compress_ratio : 0;
            static const bool allow_fused_quad = (std::getenv("LAMINAR_DISABLE_FUSED_QUAD_ATTN") == nullptr);
            const bool try_fused_quad = (allow_fused_quad && tp == 8 && groups == 1 && use_fp8_gemm &&
                                         dsv_rt_.sparse_attn_quad_fused != nullptr &&
                                         l.wo_a_fp8 != nullptr && l.wo_b_fp8 != nullptr &&
                                         ((m & 3) == 0) && m >= 256);
            if (use_fp8_gemm) {
                if (!norm_fp8_ready) gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, m, H, st);
                if (gpu_rt_.gemm_fp8_scaled_nt(r, m, QR + D, H, g.pf_x_fp8, g.pf_x_fp8_s,
                                               l.wqkv_a_fp8, l.wqkv_a_fp8_s, g.sub_out, st) != 0)
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, g.sub_out, m, QR + D, H, st);
                rec(1);
                // Fused 1-launch split + q_norm + q_fp8 + kv_norm + RoPE + KVLayout.V4 store!
                ops::prefill_qkv_split_norm_rope_store_v4(
                    g.sub_out, l.q_norm, l.kv_norm, freqs, g.dyn_pos, g.dyn_swa_loc,
                    g.q_lora_buf, g.pf_x_fp8, g.pf_x_fp8_s, g.swa_kv_cache[lid],
                    m, QR, D, PS, PB, norm_eps_, st);
                rec(2);
                if (gpu_rt_.gemm_fp8_scaled_nt(r, m, heads * D, QR, g.pf_x_fp8, g.pf_x_fp8_s,
                                               l.wq_b_fp8, l.wq_b_fp8_s, g.q_buf, st) != 0)
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.q_lora_buf, l.wq_b_pack, l.wq_b_scale, g.q_buf, m, heads * D, QR, st);
                if (!try_fused_quad) {
                    ops::apply_rope_interleaved_bf16(g.q_buf, heads * D, heads, D, ROPE_DIM, freqs, g.dyn_pos, m, false, st);
                }
                rec(3);
            } else {
                fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, g.sub_out, m, QR + D, H, st);
                ops::prefill_qkv_split_norm_rope_store_v4(
                    g.sub_out, l.q_norm, l.kv_norm, freqs, g.dyn_pos, g.dyn_swa_loc,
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
                    if (hb_tree_b > 0 && hb_tree_w > 0) {
                        ops::c2_prefill_pool_tree_fast(
                            g.prefill_comp_kv, l.comp_norm, g.dyn_pos, g.dyn_req, g.aql_tree_parent,
                            g.c2_state_pool[l.kv_src_idx], g.c2_kv_score_tree[l.kv_src_idx],
                            latent, g.dyn_valid_mask, hb_tree_b, hb_tree_w, C2_RING_SIZE, norm_eps_, st,
                            hb_row_base ? g.hb_row_base : nullptr, m);
                    } else {
                        ops::c2_prefill_pool_fast(g.prefill_comp_kv, l.comp_norm, g.dyn_pos,
                            g.dyn_req, g.c2_state_pool[l.kv_src_idx], latent, g.dyn_valid_mask, m, C2_RING_SIZE, norm_eps_, st);
                    }
                } else {
                    ops::rmsnorm_bf16_f32w(g.prefill_comp_kv, l.comp_norm, true, latent, m, D, norm_eps_, st);
                }
                auto pos = c2 ? g.prefill_pos_c2 : g.dyn_pos;
                auto loc = c2 ? g.prefill_idx_k_slots : g.dyn_loc;
                if (gpu_rt_.gemm_bf16_nt(r, m, INDEX_DIM, D, latent, l.idx_wk_raw, g.prefill_idx_k, st) != 0)
                    gemm(gpu_rt_.blas(r), latent, D, l.idx_wk_raw, g.prefill_idx_k, INDEX_DIM, m, INDEX_DIM, D);
                ops::kv_src_norm_rope_store_v4_fp4(
                    g.prefill_idx_k, l.idx_k_norm, latent, freqs, pos, loc,
                    g.idx_k_cache[l.kv_src_idx], g.comp_kv_cache[l.kv_src_idx],
                    m, IDX_PAGE_SIZE, IDX_PAGE_STRIDE, PS, PB, norm_eps_, st);
            }
            rec(4);
            if (l.is_index_source) {
                // RAD Indexer is 100% replicated across all GPUs! Shard the m tokens TP-ways -> 4x/8x faster RAD!
                const bool hb_tree_rad = (hb_tree_b > 0 && hb_tree_w > 0);
                const int32_t* t_loc = hb_tree_rad ? g.dyn_loc : nullptr;
                const int32_t* t_par = hb_tree_rad ? g.aql_tree_parent : nullptr;
                const int32_t* t_rb  = (hb_tree_rad && hb_row_base != nullptr) ? g.hb_row_base : nullptr;
                const int t_w = hb_tree_rad ? hb_tree_w : 0;
                if (m > VMAX && lmax > IK && l.idx_weights_proj_raw) {
                    const int slice_m = (m + tp - 1) / tp;
                    const int r_beg = std::min(m, r * slice_m);
                    const int r_end = std::min(m, (r + 1) * slice_m);
                    indexer(gpu_rt_, r, dsv_rt_, g, l, lid, candidate_source_layer_, m, max_pos_embed_, lmax, st,
                            r_beg, r_end, t_loc, t_par, t_rb, t_w);
                    const bool src = (lid == candidate_source_layer_ && lmax > CT * CB);
                    int32_t* d_idx[kMaxGpus]{};
                    int32_t* d_cand[kMaxGpus]{};
                    for (int i = 0; i < tp; ++i) { d_idx[i] = gpus_[i].idx_page_indices; d_cand[i] = gpus_[i].idx_cand_blocks; }
                    if (tp == 4) {
                        ops::xgmi_allgather_i32_tp4_prefill(
                            d_idx, src ? d_cand : nullptr, flg_peers, r, m, slice_m, IK, src ? CT : 0, rad_ep[lid], st);
                    } else {
                        ops::xgmi_allgather_i32_tp8_prefill(
                            d_idx, src ? d_cand : nullptr, flg_peers, r, m, slice_m, IK, src ? CT : 0, rad_ep[lid], st);
                    }
                } else {
                    const bool skip_short = (lmax <= IK && lid != 2 && lid != 20 &&
                                             lid > l_begin && g.layers[lid - 1].compress_ratio == l.compress_ratio);
                    if (!skip_short) {
                        if (hb_tree_b > 0 && hb_tree_w > 0 && lmax <= IK) {
                            const int ratio = l.compress_ratio;
                            ops::build_hb_tree_comp_idx_short_i32(
                                g.dyn_req, g.dyn_pos, g.dyn_loc, g.aql_tree_parent,
                                (ratio == 2) ? g.req_to_c2 : g.req_to_token,
                                g.idx_page_indices, hb_tree_b, hb_tree_w, IK, ratio, g.max_req_stride, st,
                                hb_row_base ? g.hb_row_base : nullptr, m);
                        } else {
                            indexer(gpu_rt_, r, dsv_rt_, g, l, lid, candidate_source_layer_, m, max_pos_embed_, lmax, st,
                                    0, -1, t_loc, t_par, t_rb, t_w);
                        }
                    }
                }
            }
            rec(5);
            bool fused_quad_ran = false;
            if (try_fused_quad) {
                const bool extra = (lmax > 0);
                const int k2 = extra ? IK : 0;
                SparseAttnQuadFusedParams qp{};
                qp.base = SparseAttnParams{g.q_buf, g.swa_kv_cache[lid], g.dyn_swa_idx, nullptr,
                    extra ? g.comp_kv_cache[l.kv_src_idx] : nullptr, extra ? g.idx_page_indices : nullptr, nullptr,
                    l.attn_sink, g.attn_out, g.sa_part_o, g.sa_part_lse, g.sa_split_done,
                    m, 1, WINDOW_SIZE, k2, PS, PB / 4, PS, PB / 4, 1, extra ? 1 : 0, WINDOW_SIZE, k2, 3,
                    1.f / std::sqrt(float(D))};
                qp.freqs_real = freqs;
                qp.positions = g.dyn_pos;
                qp.out_fp8 = g.pf_x_fp8;
                qp.out_fp8_s = g.pf_x_fp8_s;
                qp.apply_q_rope = 1;
                qp.fuse_woa_fp8 = 1;
                if (dsv_rt_.sparse_attn_quad_fused(&qp, st) == 0) {
                    fused_quad_ran = true;
                } else {
                    (void)hipGetLastError();
                    ops::apply_rope_interleaved_bf16(g.q_buf, heads * D, heads, D, ROPE_DIM, freqs, g.dyn_pos, m, false, st);
                }
            }
            if (!fused_quad_ran) {
                attention(dsv_rt_, g, l, g.swa_kv_cache[lid], m, WINDOW_SIZE, lmax > 0, true, tp, st);
            }

            // Attention Output Projection (wo_a + wo_b) + Compressed AID xGMI All-Reduce
            if (use_fp8_gemm) {
                bool ok = false;
                if (groups == 2) {
                    uint8_t* g0_fp8 = g.pf_x_fp8;
                    uint8_t* g1_fp8 = g.pf_x_fp8 + size_t(m) * 4096;
                    float* g0_s = g.pf_x_fp8_s;
                    float* g1_s = g.pf_x_fp8_s + m;
                    ops::inv_rope_and_quant_woa_fp8(g.attn_out, freqs, g.dyn_pos, g0_fp8, g0_s, g1_fp8, g1_s, m, st);
                    uint16_t* z0 = g.z_buf;
                    uint16_t* z1 = g.z_buf + size_t(m) * 1024;
                    ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g0_fp8, g0_s, l.wo_a_fp8, l.wo_a_fp8_s, z0, st) == 0) &&
                         (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g1_fp8, g1_s, l.wo_a_fp8 + size_t(1024) * 4096, l.wo_a_fp8_s + 1024, z1, st) == 0);
                    if (ok) {
                        ops::concat_quant_2x1024_to_fp8(z0, z1, g.pf_x_fp8, g.pf_x_fp8_s, m, st);
                        ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, 2048, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_b_fp8, l.wo_b_fp8_s, g.sub_out, st) == 0);
                    }
                } else {
                    // TP8: 1 local group [M, 4096] -> wo_a [1024, 4096] -> wo_b [5120, 1024]
                    if (!fused_quad_ran) {
                        ops::inv_rope_and_quant_woa_fp8_tp8(g.attn_out, freqs, g.dyn_pos, g.pf_x_fp8, g.pf_x_fp8_s, m, st);
                    }
                    ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_a_fp8, l.wo_a_fp8_s, g.z_buf, st) == 0);
                    if (ok) {
                        ops::quant_per_token_fp8_fnuz_fast(g.z_buf, g.pf_x_fp8, g.pf_x_fp8_s, m, st);
                        ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, 1024, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_b_fp8, l.wo_b_fp8_s, g.sub_out, st) == 0);
                    }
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
            const bool fuse_xq_eo = (m <= Model::MAX_PREFILL_MOE_TILE);
            if (dual_st) (void)hipStreamWaitEvent(st, g.ev_hb_mix, 0);
            emit_ar_mhc(r, g, l, false, attn_ep[lid], st, l.ffn_norm,
                        use_fp8_gemm ? g.pf_x_fp8 : nullptr, use_fp8_gemm ? g.pf_x_fp8_s : nullptr,
                        res_rsqrt_ready, g.prefill_res_rsqrt,
                        fuse_xq_eo ? reinterpret_cast<uint32_t*>(g.moe_xq_eo) : nullptr,
                        fuse_xq_eo ? reinterpret_cast<float*>(g.moe_xs_eo) : nullptr,
                        false, dual_st);
            rec(8);
            res_rsqrt_ready = true;
            static const bool enable_f32_moe_dn = (std::getenv("LAMINAR_DISABLE_F32_MOE_DN") == nullptr);
            const int bm64_thresh = (tp == 8) ? 1792 : 1280;
            const bool use_f32_moe_dn = (enable_f32_moe_dn && use_fp8_gemm && can_fused_ar_mhc &&
                                         g.sub_out_f32 != nullptr && m >= 256 && m < bm64_thresh &&
                                         m <= Model::MAX_PREFILL_MOE_TILE);
            const bool overlap_bm64_sh = (dual_st && !use_f32_moe_dn && m >= bm64_thresh &&
                                          m <= Model::MAX_PREFILL_MOE_TILE &&
                                          l.sh_w13_fp8 != nullptr && l.sh_w2_fp8 != nullptr);
            const bool overlap_sh_moe = (dual_st && (use_f32_moe_dn || overlap_bm64_sh) &&
                                         l.sh_w13_fp8 != nullptr && l.sh_w2_fp8 != nullptr);
            bool mix2_precomputed = false;
            if (overlap_sh_moe) {
                (void)hipEventRecord(g.ev_hb_main, st);
                (void)hipStreamWaitEvent(st_aux, g.ev_hb_main, 0);
                if (gpu_rt_.gemm_fp8_scaled_nt(r, m, 2 * inter, H, g.pf_x_fp8, g.pf_x_fp8_s,
                                               l.sh_w13_fp8, l.sh_s13_fp8, g.prefill_moe_inter, st_aux, true) != 0) {
                    (void)hipStreamSynchronize(st_aux);
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.sh_w13_pack, l.sh_s13_pack, g.prefill_moe_inter, m, 2 * inter, H, st);
                    ops::clamped_swiglu_bf16(g.prefill_moe_inter, nullptr, nullptr, g.prefill_sh_up, m, inter, swiglu_limit_, st);
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.prefill_sh_up, l.sh_w2_pack, l.sh_s2_pack, g.sub_out, m, H, inter, st);
                    if (use_f32_moe_dn) ops::copy_bf16_to_f32(g.sub_out, g.sub_out_f32, size_t(m) * H, st);
                    (void)hipEventRecord(g.ev_hb_sh, st);
                } else {
                    ops::clamped_swiglu_to_fp8(g.prefill_moe_inter, g.pf_x_fp8, g.pf_x_fp8_s, m, inter, swiglu_limit_, st_aux);
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, inter, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.sh_w2_fp8, l.sh_s2_fp8, g.sub_out, st_aux, true) != 0) {
                        (void)hipStreamSynchronize(st_aux);
                        ops::clamped_swiglu_bf16(g.prefill_moe_inter, nullptr, nullptr, g.prefill_sh_up, m, inter, swiglu_limit_, st);
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.prefill_sh_up, l.sh_w2_pack, l.sh_s2_pack, g.sub_out, m, H, inter, st);
                        if (use_f32_moe_dn) ops::copy_bf16_to_f32(g.sub_out, g.sub_out_f32, size_t(m) * H, st);
                        (void)hipEventRecord(g.ev_hb_sh, st);
                    } else {
                        if (use_f32_moe_dn) ops::copy_bf16_to_f32(g.sub_out, g.sub_out_f32, size_t(m) * H, st_aux);
                        (void)hipEventRecord(g.ev_hb_sh, st_aux);
                    }
                }
                emit_mhc_mix(r, g, l, true, true, st_aux, true);
                (void)hipEventRecord(g.ev_hb_mix, st_aux);
                mix2_precomputed = true;
            } else {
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
                if (use_f32_moe_dn) {
                    ops::copy_bf16_to_f32(g.sub_out, g.sub_out_f32, size_t(m) * H, st);
                }
                if (dual_st) {
                    (void)hipEventRecord(g.ev_hb_main, st);
                    (void)hipStreamWaitEvent(st_aux, g.ev_hb_main, 0);
                    emit_mhc_mix(r, g, l, true, true, st_aux, true);
                    (void)hipEventRecord(g.ev_hb_mix, st_aux);
                    mix2_precomputed = true;
                }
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
                gp.pre_quantized = (fuse_xq_eo && off == 0) ? 1 : 0;
                gp.add_shared = use_f32_moe_dn ? -1 : (overlap_bm64_sh ? -2 : 1);
                gp.use_persistent = 0;
                check(dsv_rt_.moe_grouped(&gp, st), "prefill grouped MXFP4 MoE");
                if (use_f32_moe_dn) {
                    if (overlap_sh_moe && off == 0) (void)hipStreamWaitEvent(st, g.ev_hb_sh, 0);
                    ops::dsv41_grouped_dn_10wg_f32_atomic(
                        reinterpret_cast<const uint16_t*>(g.moe_inter_q), l.w2_p,
                        static_cast<const float*>(gp.tw),
                        g.moe_grp_exp, g.moe_grp_cnt, g.moe_grp_slots, g.moe_num_grps,
                        g.sub_out_f32 + size_t(off) * H, tile, top, tp, st);
                } else if (overlap_bm64_sh) {
                    if (off == 0) (void)hipStreamWaitEvent(st, g.ev_hb_sh, 0);
                    gp.add_shared = -3;
                    check(dsv_rt_.moe_grouped(&gp, st), "prefill bm64 finalize");
                }
            }
            rec(10);
            const bool next_needs_fp8 = use_fp8_gemm && (lid + 1 < l_end) && (g.layers[lid + 1].engram_idx < 0);
            const uint16_t* next_nw = (lid + 1 == num_layers_) ? g.final_norm_w
                : (g.layers[lid + 1].engram_idx < 0 ? g.layers[lid + 1].attn_norm : nullptr);
            const bool next_wants_rsqrt = (lid + 1 < l_end) && (g.layers[lid + 1].engram_idx < 0);
            if (mix2_precomputed) (void)hipStreamWaitEvent(st, g.ev_hb_mix, 0);
            emit_ar_mhc(r, g, l, true, moe_ep[lid], st, next_nw,
                        next_needs_fp8 ? g.pf_x_fp8 : nullptr, next_needs_fp8 ? g.pf_x_fp8_s : nullptr,
                        res_rsqrt_ready, next_wants_rsqrt ? g.prefill_res_rsqrt : nullptr,
                        nullptr, nullptr, use_f32_moe_dn, mix2_precomputed);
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
        ops::store_kv_v4_bf16(latent,g.dyn_swa_loc,g.swa_kv_cache[lid],m,PS,PB,false,st);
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

StepOutput DeepSeekV41ModelPackage::prefill_chunk(GenerationRequest& req,int start,int end,bool last,bool) {
    drain_pending_hb_draft();
    live_stoch_req_id_.clear();
    live_stoch_committed_len_ = -1;
    auto t0=Clock::now();
    if(start<0 || start>=end || end>req.prompt_len() || end>int(req.kv_slot_ids.size()) || end>max_pos_embed_)
        throw std::invalid_argument("invalid DeepSeek prefill extent");
    const int slot=acquire_req_slot(req.request_id); auto& state=req_states_.at(req.request_id);
    // A shared prefix includes all paged KV and MTP caches, but the C2
    // predecessor ring is request-local. Replay the even half of an open pair.
    if(state.committed_len!=start && (start&1)) --start;
    if(end-start>MAX_PREFILL_CHUNK) {
        int cut=start+MAX_PREFILL_CHUNK;
        if(end-cut<64) {
            cut=start+(((end-start)/2)&~3);
            if(cut<=start) cut=start+MAX_PREFILL_CHUNK/2;
        }
        (void)prefill_chunk(req,start,cut,false);
        return prefill_chunk(req,cut,end,last);
    }
    sync_req_to_token(slot,req.kv_slot_ids,end);
    const int swa_ring = swa_ring_pool_ ? resolve_swa_ring(req, slot) : -1;
    if (swa_ring_pool_) sync_req_swa_ring(slot, swa_ring);
    const int m=end-start;
    const auto ids=req.prompt_token_ids.data()+start, loc=req.kv_slot_ids.data()+start;
    const bool use_pf_scratch = swa_ring_pool_ && (m > swa_ring_stride_ - WINDOW_SIZE);
    std::vector<int32_t> pos(m),kpos(m),kslot(m),swa_loc(m);
    for(int i=0;i<m;++i) {
        pos[i]=start+i; kpos[i]=std::max(0,pos[i]-1);
        kslot[i]=(pos[i]&1)?loc[i]:-1;
        swa_loc[i]=!swa_ring_pool_ ? loc[i]
            : (use_pf_scratch ? (swa_pf_tmp_base_ + i) : swa_ring_slot_for_pos(swa_ring, pos[i]));
    }
    const int32_t pf_start_val = start;
    const int32_t pf_base_val = swa_pf_tmp_base_;
    history_before(req,start,pad_token_id_,state.engram_hist);
    auto hashes=engram_hasher_.hash_sequence(ids,m,start,state.engram_hist,3);
    std::array<std::vector<int64_t>,2> h{layer_hashes(hashes.data(),m,0),layer_hashes(hashes.data(),m,1)};
    uint16_t* parts[kMaxGpus]{};
    for(int r=0;r<tp_size_;++r) {
        device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
        ensure_idx_scores_cap(r,std::min(m,VMAX),end);
        upload(g.dyn_ids,ids,m,st); upload(g.dyn_pos,pos.data(),m,st); upload(g.dyn_loc,loc,m,st);
        upload(g.dyn_swa_loc,swa_loc.data(),m,st);
        ops::fill_i32(g.dyn_req,slot,m,st);
        upload(g.prefill_pos_c2,kpos.data(),m,st); upload(g.prefill_idx_k_slots,kslot.data(),m,st);
        if (use_pf_scratch) {
            upload(g.pf_req_chunk_start + slot, &pf_start_val, 1, st);
            upload(g.pf_req_tmp_base + slot, &pf_base_val, 1, st);
        }
        ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st,
            swa_ring_pool_ ? g.req_swa_ring : nullptr, swa_ring_pool_ ? swa_ring_stride_ : 0,
            use_pf_scratch ? g.pf_req_chunk_start : nullptr, use_pf_scratch ? g.pf_req_tmp_base : nullptr);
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
    std::vector<LayerTransferHandle> h2d_handles;
    if (req.h2d_layer_consumer_id >= 0 && req.h2d_layer_fence_id != 0) {
        h2d_handles.push_back(LayerTransferHandle{req.h2d_layer_consumer_id, req.h2d_layer_fence_id});
    }
    run_prefill_layers_range(0,num_layers_,m,start,vl,{h[0].data(),h[1].data()},dspark_enabled_,
                             0,0,nullptr, h2d_handles.empty() ? nullptr : &h2d_handles);
    if (use_pf_scratch) {
        const int tail_n = std::min(m, swa_ring_stride_);
        const int t0_idx = m - tail_n;
        std::vector<int32_t> cp_src(tail_n), cp_dst(tail_n);
        for (int i = 0; i < tail_n; ++i) {
            cp_src[i] = swa_pf_tmp_base_ + t0_idx + i;
            cp_dst[i] = swa_ring_slot_for_pos(swa_ring, start + t0_idx + i);
        }
        for (int r = 0; r < tp_size_; ++r) {
            device(r); auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            upload(g.swa_copy_src, cp_src.data(), tail_n, st);
            upload(g.swa_copy_dst, cp_dst.data(), tail_n, st);
            ops::copy_swa_slots_batch(g.d_swa_kv_ptrs, NUM_LAYERS, g.swa_copy_src, g.swa_copy_dst, tail_n, PS, PB, st);
        }
    }
    if(dspark_enabled_) {
        if (swa_ring_pool_) {
            const int tail_n = std::min(m, swa_ring_stride_);
            const int t0_idx = m - tail_n;
            std::vector<int32_t> mtp_dst(tail_n);
            for (int i = 0; i < tail_n; ++i) mtp_dst[i] = swa_ring_slot_for_pos(swa_ring, start + t0_idx + i);
            if (t0_idx > 0) {
                std::vector<int32_t> tail_rows(tail_n);
                for (int i = 0; i < tail_n; ++i) tail_rows[i] = t0_idx + i;
                parallel_ranks(tp_size_, [&](int r) {
                    auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
                    upload(g.prefill_tok_idx, tail_rows.data(), tail_n, st);
                    ops::gather_rows_bf16(g.dspark_feat, g.prefill_tok_idx, g.prefill_ar_peer, tail_n, 3 * H, st);
                });
            }
            run_dspark_commit_kv(tail_n, pos.data() + t0_idx, mtp_dst.data(), true, t0_idx > 0);
        } else {
            run_dspark_commit_kv(m, pos.data(), loc, true);
        }
    }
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
                req.sampling.top_k<=0 && req.sampling.top_p>0.f && req.sampling.min_p<=0.f && !req.sampling.seed.has_value();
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
    live_stoch_req_id_.clear();
    live_stoch_committed_len_ = -1;
    drain_pending_hb_draft();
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
        const int swa_ring = swa_ring_pool_ ? resolve_swa_ring(req, slot) : -1;
        if (swa_ring_pool_) sync_req_swa_ring(slot, swa_ring);
        const int m=end-start;
        const auto ids=req.prompt_token_ids.data()+start, loc=req.kv_slot_ids.data()+start;
        const bool use_pf_scratch = swa_ring_pool_ && (m > swa_ring_stride_ - WINDOW_SIZE);
        std::vector<int32_t> pos(m),kpos(m),kslot(m),swa_loc(m);
        for(int i=0;i<m;++i) {
            pos[i]=start+i; kpos[i]=std::max(0,pos[i]-1);
            kslot[i]=(pos[i]&1)?loc[i]:-1;
            swa_loc[i]=!swa_ring_pool_ ? loc[i]
                : (use_pf_scratch ? (swa_pf_tmp_base_ + i) : swa_ring_slot_for_pos(swa_ring, pos[i]));
        }
        const int32_t pf_start_val = start;
        const int32_t pf_base_val = swa_pf_tmp_base_;
        history_before(req,start,pad_token_id_,state.engram_hist);
        auto hashes=engram_hasher_.hash_sequence(ids,m,start,state.engram_hist,3);
        prefill_slice_.active=true;
        prefill_slice_.req_id=req.request_id;
        prefill_slice_.start=start;
        prefill_slice_.end=end;
        prefill_slice_.last=last;
        prefill_slice_.slot_id=slot;
        prefill_slice_.swa_ring=swa_ring;
        prefill_slice_.h2d_handle=LayerTransferHandle{req.h2d_layer_consumer_id, req.h2d_layer_fence_id};
        prefill_slice_.next_layer=0;
        prefill_slice_.pos=std::move(pos);
        prefill_slice_.loc.assign(loc,loc+m);
        prefill_slice_.swa_loc=std::move(swa_loc);
        prefill_slice_.engram_h={layer_hashes(hashes.data(),m,0),layer_hashes(hashes.data(),m,1)};
        uint16_t* parts[kMaxGpus]{};
        for(int r=0;r<tp_size_;++r) {
            device(r); auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
            ensure_idx_scores_cap(r,std::min(m,VMAX),end);
            upload(g.dyn_ids,ids,m,st); upload(g.dyn_pos,prefill_slice_.pos.data(),m,st); upload(g.dyn_loc,loc,m,st);
            upload(g.dyn_swa_loc,prefill_slice_.swa_loc.data(),m,st);
            ops::fill_i32(g.dyn_req,slot,m,st);
            upload(g.prefill_pos_c2,kpos.data(),m,st); upload(g.prefill_idx_k_slots,kslot.data(),m,st);
            if (use_pf_scratch) {
                upload(g.pf_req_chunk_start + slot, &pf_start_val, 1, st);
                upload(g.pf_req_tmp_base + slot, &pf_base_val, 1, st);
            }
            ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st,
                swa_ring_pool_ ? g.req_swa_ring : nullptr, swa_ring_pool_ ? swa_ring_stride_ : 0,
                use_pf_scratch ? g.pf_req_chunk_start : nullptr, use_pf_scratch ? g.pf_req_tmp_base : nullptr);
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
            copy_dev(g.slice_swa_loc,g.dyn_swa_loc,m,st);
            copy_dev(g.slice_req,g.dyn_req,m,st);
            copy_dev(g.slice_pos_c2,g.prefill_pos_c2,m,st);
            copy_dev(g.slice_idx_k_slots,g.prefill_idx_k_slots,m,st);
        }
    } else {
        const int m=prefill_slice_.end-prefill_slice_.start;
        const bool use_pf_scratch = swa_ring_pool_ && (m > swa_ring_stride_ - WINDOW_SIZE);
        const int32_t pf_start_val = prefill_slice_.start;
        const int32_t pf_base_val = swa_pf_tmp_base_;
        if (swa_ring_pool_) sync_req_swa_ring(prefill_slice_.slot_id, prefill_slice_.swa_ring);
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
            copy_dev(g.dyn_swa_loc,g.slice_swa_loc,m,st);
            copy_dev(g.dyn_req,g.slice_req,m,st);
            copy_dev(g.prefill_pos_c2,g.slice_pos_c2,m,st);
            copy_dev(g.prefill_idx_k_slots,g.slice_idx_k_slots,m,st);
            if (use_pf_scratch) {
                upload(g.pf_req_chunk_start + prefill_slice_.slot_id, &pf_start_val, 1, st);
                upload(g.pf_req_tmp_base + prefill_slice_.slot_id, &pf_base_val, 1, st);
            }
            ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st,
                swa_ring_pool_ ? g.req_swa_ring : nullptr, swa_ring_pool_ ? swa_ring_stride_ : 0,
                use_pf_scratch ? g.pf_req_chunk_start : nullptr, use_pf_scratch ? g.pf_req_tmp_base : nullptr);
        }
    }
    const int m=prefill_slice_.end-prefill_slice_.start;
    const int l_begin=prefill_slice_.next_layer;
    const int l_end=std::min(num_layers_,l_begin+max_layers);
    std::vector<LayerTransferHandle> h2d_handles;
    if (prefill_slice_.h2d_handle.consumer_id >= 0 && prefill_slice_.h2d_handle.fence_id != 0) {
        h2d_handles.push_back(prefill_slice_.h2d_handle);
    }
    run_prefill_layers_range(l_begin,l_end,m,prefill_slice_.start,prefill_slice_.vl,
        {prefill_slice_.engram_h[0].data(),prefill_slice_.engram_h[1].data()},dspark_enabled_,
        0,0,nullptr, h2d_handles.empty() ? nullptr : &h2d_handles);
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
    if (swa_ring_pool_ && m > swa_ring_stride_ - WINDOW_SIZE) {
        const int tail_n = std::min(m, swa_ring_stride_);
        const int t0_idx = m - tail_n;
        std::vector<int32_t> cp_src(tail_n), cp_dst(tail_n);
        for (int i = 0; i < tail_n; ++i) {
            cp_src[i] = swa_pf_tmp_base_ + t0_idx + i;
            cp_dst[i] = swa_ring_slot_for_pos(prefill_slice_.swa_ring, prefill_slice_.start + t0_idx + i);
        }
        for (int r = 0; r < tp_size_; ++r) {
            device(r); auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            upload(g.swa_copy_src, cp_src.data(), tail_n, st);
            upload(g.swa_copy_dst, cp_dst.data(), tail_n, st);
            ops::copy_swa_slots_batch(g.d_swa_kv_ptrs, NUM_LAYERS, g.swa_copy_src, g.swa_copy_dst, tail_n, PS, PB, st);
        }
    }
    if(dspark_enabled_) {
        if (swa_ring_pool_) {
            const int tail_n = std::min(m, swa_ring_stride_);
            const int t0_idx = m - tail_n;
            std::vector<int32_t> mtp_dst(tail_n);
            for (int i = 0; i < tail_n; ++i) mtp_dst[i] = swa_ring_slot_for_pos(prefill_slice_.swa_ring, prefill_slice_.start + t0_idx + i);
            if (t0_idx > 0) {
                std::vector<int32_t> tail_rows(tail_n);
                for (int i = 0; i < tail_n; ++i) tail_rows[i] = t0_idx + i;
                parallel_ranks(tp_size_, [&](int r) {
                    auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
                    upload(g.prefill_tok_idx, tail_rows.data(), tail_n, st);
                    ops::gather_rows_bf16(g.dspark_feat, g.prefill_tok_idx, g.prefill_ar_peer, tail_n, 3 * H, st);
                });
            }
            run_dspark_commit_kv(tail_n, prefill_slice_.pos.data() + t0_idx, mtp_dst.data(), true, t0_idx > 0);
        } else {
            run_dspark_commit_kv(m,prefill_slice_.pos.data(),prefill_slice_.loc.data(),true);
        }
    }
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
                req.sampling.top_k<=0 && req.sampling.top_p>0.f && req.sampling.min_p<=0.f && !req.sampling.seed.has_value();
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
    live_stoch_req_id_.clear();
    live_stoch_committed_len_ = -1;
    drain_pending_hb_draft();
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
        std::vector<int> starts(nb),ends(nb),rslots(nb),srings(nb),last_rows(nb),tmp_bases(nb);
        std::vector<int32_t> ids,pos,loc,swa_loc,req_col,kpos,kslot;
        std::vector<int64_t> h0,h1;
        std::vector<LayerTransferHandle> h2d_handles;
        int max_end=0;
        for(int i=0;i<nb;++i) {
            auto& q=*batch[i];
            int s=q.prefill_cursor, e=q.prompt_len();
            const int slot=acquire_req_slot(q.request_id);
            auto& state=req_states_.at(q.request_id);
            if(state.committed_len!=s && (s&1)) --s;
            sync_req_to_token(slot,q.kv_slot_ids,e);
            const int sring = swa_ring_pool_ ? resolve_swa_ring(q, slot) : -1;
            if (swa_ring_pool_) sync_req_swa_ring(slot, sring);
            if (q.h2d_layer_consumer_id >= 0 && q.h2d_layer_fence_id != 0) {
                h2d_handles.push_back(LayerTransferHandle{q.h2d_layer_consumer_id, q.h2d_layer_fence_id});
            }
            starts[i]=s; ends[i]=e; rslots[i]=slot; srings[i]=sring;
            tmp_bases[i] = swa_pf_tmp_base_ + int(ids.size());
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
                swa_loc.push_back(swa_ring_pool_ ? (tmp_bases[i] + j) : sl);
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
            upload(g.dyn_swa_loc,swa_loc.data(),m,st);
            upload(g.dyn_req,req_col.data(),m,st);
            upload(g.prefill_pos_c2,kpos.data(),m,st);
            upload(g.prefill_idx_k_slots,kslot.data(),m,st);
            if (swa_ring_pool_) {
                for (int i = 0; i < nb; ++i) {
                    const int32_t s_val = starts[i];
                    const int32_t b_val = tmp_bases[i];
                    upload(g.pf_req_chunk_start + rslots[i], &s_val, 1, st);
                    upload(g.pf_req_tmp_base + rslots[i], &b_val, 1, st);
                }
            }
            ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st,
                swa_ring_pool_ ? g.req_swa_ring : nullptr, swa_ring_pool_ ? swa_ring_stride_ : 0,
                swa_ring_pool_ ? g.pf_req_chunk_start : nullptr, swa_ring_pool_ ? g.pf_req_tmp_base : nullptr);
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
        run_prefill_layers_range(0,num_layers_,m,lmax_start,false,{h0.data(),h1.data()},dspark_enabled_,
                                 0,0,nullptr, h2d_handles.empty() ? nullptr : &h2d_handles);
        if (swa_ring_pool_) {
            std::vector<int32_t> cp_src, cp_dst, mtp_rows, mtp_pos, mtp_dst;
            cp_src.reserve(size_t(nb) * swa_ring_stride_);
            cp_dst.reserve(size_t(nb) * swa_ring_stride_);
            for (int i = 0; i < nb; ++i) {
                const int len = ends[i] - starts[i];
                const int tail_n = std::min(len, swa_ring_stride_);
                const int row0 = (last_rows[i] + 1 - len) + (len - tail_n);
                const int p0 = ends[i] - tail_n;
                for (int k = 0; k < tail_n; ++k) {
                    const int32_t dst_sl = swa_ring_slot_for_pos(srings[i], p0 + k);
                    cp_src.push_back(tmp_bases[i] + (len - tail_n) + k);
                    cp_dst.push_back(dst_sl);
                    mtp_rows.push_back(row0 + k);
                    mtp_pos.push_back(p0 + k);
                    mtp_dst.push_back(dst_sl);
                }
            }
            if (!cp_src.empty()) {
                for (int r = 0; r < tp_size_; ++r) {
                    device(r); auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
                    upload(g.swa_copy_src, cp_src.data(), int(cp_src.size()), st);
                    upload(g.swa_copy_dst, cp_dst.data(), int(cp_dst.size()), st);
                    ops::copy_swa_slots_batch(g.d_swa_kv_ptrs, NUM_LAYERS, g.swa_copy_src, g.swa_copy_dst, int(cp_src.size()), PS, PB, st);
                }
            }
            if (dspark_enabled_ && !mtp_rows.empty()) {
                const int n_mtp = int(mtp_rows.size());
                const bool need_gather = (n_mtp != m);
                if (need_gather) {
                    parallel_ranks(tp_size_, [&](int r) {
                        auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
                        upload(g.prefill_tok_idx, mtp_rows.data(), n_mtp, st);
                        ops::gather_rows_bf16(g.dspark_feat, g.prefill_tok_idx, g.prefill_ar_peer, n_mtp, 3 * H, st);
                    });
                }
                run_dspark_commit_kv(n_mtp, mtp_pos.data(), mtp_dst.data(), true, need_gather);
            }
        } else if(dspark_enabled_) {
            run_dspark_commit_kv(m,pos.data(),loc.data(),true);
        }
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
                                      q.sampling.top_k<=0 && q.sampling.top_p>0.f && q.sampling.min_p<=0.f && !q.sampling.seed.has_value());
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

} // namespace laminar::dsv41
