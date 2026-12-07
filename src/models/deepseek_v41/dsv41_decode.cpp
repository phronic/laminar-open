// SPDX-License-Identifier: Apache-2.0
#include "dsv41_exec_common.hpp"

namespace laminar::dsv41 {
using namespace detail;

void DeepSeekV41ModelPackage::run_decode_verify_forward(const std::vector<GenerationRequest*>& reqs,int w,
    const std::vector<int32_t>& ids,const std::vector<int32_t>& pos,const std::vector<int32_t>& slots,
    const std::vector<int32_t>& swa_slots,
    const std::vector<int32_t>& req_slots,const std::vector<int64_t>& hashes,bool capture,bool greedy,
    bool run_sharded_accept,std::vector<int32_t>& sacc_correct,std::vector<int64_t>& sacc_bonus,std::vector<int32_t>& argmax,
    const int32_t* hb_tree_par, const int32_t* hb_row_base, const int32_t* hb_row_req_idx) {
    live_stoch_req_id_.clear();
    live_stoch_committed_len_ = -1;
    const int m=int(ids.size());
    const int b=int(reqs.size());
    const int tp = tp_size_;
    const bool ragged_hb_tree = (hb_tree_par != nullptr && hb_row_base != nullptr && hb_row_req_idx != nullptr);
    const bool high_batch_tp = (m > VMAX && m <= MAX_BATCH * DSPARK_VERIFY_W && (tp == 4 || tp == 8) &&
                                gpus_[0].layers[0].w13_p != nullptr && gpus_[0].layers[0].w2_p != nullptr &&
                                dsv_rt_.moe_grouped != nullptr && (greedy || run_sharded_accept));
    if(w<1 || m==0 || (!ragged_hb_tree && m!=w*b) || (ragged_hb_tree && !high_batch_tp) || (m>VMAX && !high_batch_tp))
        throw std::invalid_argument("invalid verify batch geometry");
    const int length=*std::max_element(pos.begin(),pos.end())+1;
    const bool use_gpu_engram_hb = (high_batch_tp && pinned_step_ != nullptr &&
                                    engram_tables_[0].use_gpu_zerocopy && engram_tables_[1].use_gpu_zerocopy &&
                                    gpus_[0].eng_token_map_dev != nullptr && hashes.empty());
    const bool use_pin_hb = (high_batch_tp && pinned_step_ != nullptr && m <= PinnedStepStaging::kMaxHbRows);
    std::vector<int32_t> c2_vec, kpos_vec, kslot_vec;
    int32_t* c2_ptr = nullptr;
    int32_t* kpos_ptr = nullptr;
    int32_t* kslot_ptr = nullptr;
    const int32_t* ids_ptr = ids.data();
    const int32_t* pos_ptr = pos.data();
    const int32_t* loc_ptr = slots.data();
    const int32_t* swa_loc_ptr = swa_slots.empty() ? slots.data() : swa_slots.data();
    const int32_t* req_ptr = req_slots.data();
    if (use_pin_hb) {
        std::memcpy(pinned_step_->hb_ids, ids.data(), size_t(m) * sizeof(int32_t));
        std::memcpy(pinned_step_->hb_pos, pos.data(), size_t(m) * sizeof(int32_t));
        std::memcpy(pinned_step_->hb_loc, slots.data(), size_t(m) * sizeof(int32_t));
        std::memcpy(pinned_step_->hb_swa_loc, swa_loc_ptr, size_t(m) * sizeof(int32_t));
        std::memcpy(pinned_step_->hb_req, req_slots.data(), size_t(m) * sizeof(int32_t));
        ids_ptr = pinned_step_->hb_ids;
        pos_ptr = pinned_step_->hb_pos;
        loc_ptr = pinned_step_->hb_loc;
        swa_loc_ptr = pinned_step_->hb_swa_loc;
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
    if (high_batch_tp) {
        // Unified High-Batch TP4/TP8 Target Forward (M = 49..1536 in ONE 40-layer pass, 0 weight reloads!):
        const uint32_t emb_ep = ++ar_xgmi_epoch_;
        uint16_t* sub_parts[kMaxGpus]{};
        uint16_t* dst_peers[kMaxGpus]{};
        uint32_t* flg_peers[kMaxGpus]{};
        for (int i = 0; i < tp; ++i) {
            sub_parts[i] = gpus_[i].sub_out;
            dst_peers[i] = gpus_[i].prefill_ar_peer;
            flg_peers[i] = gpus_[i].ar_xgmi_flags;
        }
        parallel_ranks(tp, [&](int r) {
            auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            if(length>g.max_req_stride || length>max_pos_embed_) throw std::out_of_range("verify position outside model context");
            // RAD prefill logits processes at most chunk_rows=64 rows at a time -> cap idx_scores at 64 rows!
            ensure_idx_scores_cap(r, std::min(m, 64), length);
            upload(g.dyn_ids, ids_ptr, m, st); upload(g.dyn_pos, pos_ptr, m, st);
            upload(g.dyn_loc, loc_ptr, m, st); upload(g.dyn_swa_loc, swa_loc_ptr, m, st);
            upload(g.dyn_req, req_ptr, m, st);
            upload(g.dyn_c2_loc, c2_ptr, m, st);
            upload(g.prefill_pos_c2, kpos_ptr, m, st); upload(g.prefill_idx_k_slots, kslot_ptr, m, st);
            const bool use_hb_tree = (hb_tree_par != nullptr && w >= 2);
            if (use_hb_tree) {
                upload(g.aql_tree_parent, hb_tree_par, m, st);
                if (ragged_hb_tree) {
                    upload(g.hb_row_base, hb_row_base, m, st);
                    upload(g.hb_row_req_idx, hb_row_req_idx, m, st);
                }
            }
            if (use_gpu_engram_hb) {
                upload(g.aql_engram_hist, pinned_step_->hb_engram_hist, size_t(b) * 4, st);
                if (use_hb_tree) {
                    ops::compute_hb_tree_engram_hashes(
                        g.dyn_ids, g.dyn_pos, g.aql_tree_parent, g.aql_engram_hist,
                        g.eng_token_map_dev, g.eng_mult_dev, g.eng_primes_dev, g.eng_offsets_dev,
                        g.eng_hash_ids, g.eng_hash_ids_l14,
                        b, w, vocab_size_, pad_token_id_, engram_hasher_.compressed_pad_id(),
                        vision_cfg_.image_token_id, st,
                        ragged_hb_tree ? g.hb_row_base : nullptr,
                        ragged_hb_tree ? g.hb_row_req_idx : nullptr, m);
                } else {
                    ops::compute_engram_hashes_batch(
                        g.dyn_ids, g.dyn_pos, g.aql_engram_hist,
                        g.eng_token_map_dev, g.eng_mult_dev, g.eng_primes_dev, g.eng_offsets_dev,
                        g.eng_hash_ids, g.eng_hash_ids_l14,
                        b, w, vocab_size_, pad_token_id_, engram_hasher_.compressed_pad_id(),
                        vision_cfg_.image_token_id, st);
                }
            } else {
                for(int e=0;e<2;++e) if(engram_tables_[e].use_gpu_zerocopy)
                    upload(e?g.eng_hash_ids_l14:g.eng_hash_ids,h[e].data(),h[e].size(),st);
            }
            if (use_hb_tree) {
                ops::build_hb_tree_swa_indices_i32(
                    g.dyn_req, g.dyn_pos, swa_ring_pool_ ? g.dyn_swa_loc : g.dyn_loc, g.aql_tree_parent, g.req_to_token, g.dyn_swa_idx,
                    b, w, WINDOW_SIZE, WINDOW_SIZE, g.max_req_stride, st,
                    ragged_hb_tree ? g.hb_row_base : nullptr, m,
                    swa_ring_pool_ ? g.req_swa_ring : nullptr, swa_ring_pool_ ? swa_ring_stride_ : 0);
            } else {
                ops::build_swa_indices_i32(g.dyn_req, g.dyn_pos, g.req_to_token, g.dyn_swa_idx,
                                           m, WINDOW_SIZE, WINDOW_SIZE, g.max_req_stride, st,
                                           swa_ring_pool_ ? g.req_swa_ring : nullptr, swa_ring_pool_ ? swa_ring_stride_ : 0);
            }
            ops::embed_lookup_shard_bf16(g.dyn_ids, g.embed_w, g.sub_out, m, H,
                                         g.vocab_start, g.vocab_start + g.shard_rows, st);
            if (dsv_rt_.prefill_ar != nullptr && gpus_[0].ipc_prefill_ar != nullptr &&
                m * H <= 8192 * 4096 && ((m * H) & 127) == 0 && m >= 64) {
                const int ar_rt = (cfg_.enable_prefill_ar_aid && gpu_rt_.aid_routing_valid()) ? 1 : 0;
                const int gwgs = (tp == 8) ? (ar_rt == 0 ? (m <= 256 ? 64 : (m <= 512 ? 128 : 64)) : (m <= 256 ? 64 : 256)) : 64;
                if (tp == 4) {
                    PrefillArParams4 ap{};
                    for (int i = 0; i < 4; ++i) ap.ipc[i] = gpus_[i].ipc_prefill_ar;
                    ap.x = g.sub_out; ap.out = g.prefill_ar_peer; ap.ctl = g.ctl_prefill_ar;
                    ap.rank = r; ap.tp = 4; ap.numel = m * H; ap.mode = 2; ap.grid_wgs = gwgs;
                    ap.hidden = H; ap.eps = norm_eps_; ap.fused_op = 0; ap.routing_mode = ar_rt;
                    if (ar_rt != 0) std::memcpy(ap.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(ap.xcc_peer_map));
                    else for (int x = 0; x < 8; ++x) ap.xcc_peer_map[x] = -1;
                    check(dsv_rt_.prefill_ar(&ap, st), "high-batch verify embed AR");
                } else {
                    PrefillArParams8 ap{};
                    for (int i = 0; i < 8; ++i) ap.ipc[i] = gpus_[i].ipc_prefill_ar;
                    ap.x = g.sub_out; ap.out = g.prefill_ar_peer; ap.ctl = g.ctl_prefill_ar;
                    ap.rank = r; ap.tp = 8; ap.numel = m * H; ap.mode = 2; ap.grid_wgs = gwgs;
                    ap.hidden = H; ap.eps = norm_eps_; ap.fused_op = 0; ap.routing_mode = ar_rt;
                    if (ar_rt != 0) std::memcpy(ap.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(ap.xcc_peer_map));
                    else for (int x = 0; x < 8; ++x) ap.xcc_peer_map[x] = -1;
                    check(dsv_rt_.prefill_ar(&ap, st), "high-batch verify embed AR TP8");
                }
            } else if (tp == 4) ops::xgmi_allreduce_bf16_tp4_prefill(sub_parts, dst_peers, flg_peers, r, m * H, emb_ep, st);
            else ops::xgmi_allreduce_bf16_tp8_prefill(sub_parts, dst_peers, flg_peers, r, m * H, emb_ep, st);
            ops::expand_hc4_bf16(g.prefill_ar_peer, g.res_hc_a, m, H, st);
            ops::rmsnorm_bf16_f32w(g.prefill_ar_peer, g.layers[0].attn_norm, false, g.norm_buf, m, H, norm_eps_, st);
        });
        // When use_gpu_engram_hb, Engram hashes are already on GPU; otherwise pass host hashes h[0]/h[1].
        run_prefill_layers_range(
            0, num_layers_, m, length - m, vl,
            {use_gpu_engram_hb ? nullptr : h[0].data(), use_gpu_engram_hb ? nullptr : h[1].data()},
            capture, (hb_tree_par != nullptr) ? b : 0, (hb_tree_par != nullptr) ? w : 0,
            ragged_hb_tree ? hb_row_base : nullptr);
        if (greedy) {
            std::array<std::vector<float>, kMaxGpus> h_val_vec;
            std::array<std::vector<int32_t>, kMaxGpus> h_idx_vec;
            if (!use_pin_hb) {
                for (int r = 0; r < tp; ++r) { h_val_vec[r].resize(m); h_idx_vec[r].resize(m); }
            }
            parallel_ranks(tp, [&](int r) {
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
                for (int r = 1; r < tp; ++r) {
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
        } else if (run_sharded_accept) {
            // High-batch unified sharded stochastic acceptance (B = 9..256 in ONE 40-layer pass):
            // Single fast BF16 hipBLASLt LM Head + fully GPU-pipelined 16-req sharded accept (ONE final sync instead of 8!).
            const int n_chunks = (b + 15) / 16;
            std::vector<int64_t> chunk_offs_v;
            int64_t* chunk_offs = use_pin_hb ? pinned_step_->hb_sacc_offsets : (chunk_offs_v.resize(n_chunks), chunk_offs_v.data());
            for (int c = 0; c < n_chunks; ++c) chunk_offs[c] = ++sacc_philox_step_;
            parallel_ranks(tp, [&](int r) {
                auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
                if (gpu_rt_.gemm_bf16_nt(r, m, g.shard_rows, H, g.norm_buf, g.lm_head_w, g.draft_logits_bf16, st) != 0) {
                    gemm(gpu_rt_.blas(r), g.norm_buf, H, g.lm_head_w, g.draft_logits_bf16, g.shard_rows, m, g.shard_rows, H);
                }
                upload(g.sacc_candidates, ids_ptr, m, st);
                upload(g.sacc_temps, sa_temps.data(), b, st);
                upload(g.sacc_offset, chunk_offs, n_chunks, st);
                const size_t req_elems = size_t(DSPARK_BLOCK) * g.shard_rows;
                for (int c = 0; c < n_chunks; ++c) {
                    const int boff = c * 16;
                    const int sb = std::min(16, b - boff);
                    for (int i = 0; i < sb; ++i) {
                        const int rslot = req_slots[(boff + i) * w];
                        copy_dev(g.draft_logits_f32 + size_t(i) * req_elems,
                                 g.draft_logits_cache + size_t(rslot) * req_elems, req_elems, st);
                    }
                    AuxDsparkShardedAcceptXgmiParams4 sa{};
                    sa.target_logits = g.draft_logits_bf16 + size_t(boff) * w * g.shard_rows;
                    sa.draft_logits = g.draft_logits_f32;
                    sa.candidates = g.sacc_candidates + size_t(boff) * w;
                    sa.temperatures = g.sacc_temps + boff;
                    sa.offset_ptr = g.sacc_offset + c;
                    sa.correct_len_out = g.sacc_correct_out + boff;
                    sa.bonus_out = g.sacc_bonus_out + boff;
                    sa.cap_trim_lens_out = g.sacc_cap_trim_out + boff;
                    sa.scratch = g.sacc_scratch; sa.flags = g.sacc_flags; sa.ctl = g.ctl_aux_sacc;
                    sa.philox_key = 0x53414343445350ULL; sa.target_stride = g.shard_rows; sa.target_off = 0;
                    sa.bs = sb; sa.slots = w; sa.gamma = DSPARK_BLOCK; sa.vocab_start = g.vocab_start;
                    sa.width = g.shard_rows; sa.padded = g.shard_rows; sa.cand_stride = w;
                    sa.rank = r; sa.tp = tp; sa.skip_ar = 0; sa.target_fp32 = 0;
                    ipc_launch(dsv_rt_.aux_dspark_sharded_accept_xgmi, sa, gpus_, &PerGpuState::ipc_aux, tp, st, "high-batch sharded DSpark accept");
                }
            });
            device(0); auto st0 = gpu_rt_.stream(0);
            sacc_correct.resize(b);
            sacc_bonus.resize(b);
            int32_t* cdst = use_pin_hb ? pinned_step_->hb_sacc_correct : sacc_correct.data();
            int64_t* bdst = use_pin_hb ? pinned_step_->hb_sacc_bonus : sacc_bonus.data();
            download(cdst, gpus_[0].sacc_correct_out, b, st0);
            download(bdst, gpus_[0].sacc_bonus_out, b, st0);
            sync(st0);
            if (use_pin_hb) {
                std::copy_n(cdst, b, sacc_correct.data());
                std::copy_n(bdst, b, sacc_bonus.data());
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
        upload(g.dyn_loc,loc_ptr,m,st); upload(g.dyn_swa_loc,swa_loc_ptr,m,st);
        upload(g.dyn_req,req_ptr,m,st);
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
    if((tp == 4 || tp == 8) && !vl) {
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
            parallel_ranks(tp, [&](int r) {
                auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
                embed(dsv_rt_,gpus_,r,tp_size_,m,g.layers.front(),norm_eps_,st);
                ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st,
                    swa_ring_pool_ ? g.req_swa_ring : nullptr, swa_ring_pool_ ? swa_ring_stride_ : 0);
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
                    tail(dsv_rt_,gpus_,r,tp,l,next,m,false,route_scale_,swiglu_limit_,norm_eps_,hc_eps_,hc_sinkhorn_iters_,st,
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
            ops::build_swa_indices_i32(g.dyn_req,g.dyn_pos,g.req_to_token,g.dyn_swa_idx,m,WINDOW_SIZE,WINDOW_SIZE,g.max_req_stride,st,
                swa_ring_pool_ ? g.req_swa_ring : nullptr, swa_ring_pool_ ? swa_ring_stride_ : 0);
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
void draft_start(DeepSeekV41Runtime& rt,G* gs,int r,int tp,int b,float eps,Stream st,int swa_ring_stride=0) {
    auto& g=gs[r];
    ops::build_dspark_draft_swa_indices_i32(g.draft_req_slots,g.draft_anchor_pos,g.dyn_loc,g.req_to_token,
        g.dyn_dspark_swa_idx,b,Model::DSPARK_BLOCK,192,Model::WINDOW_SIZE,g.max_req_stride,st,
        swa_ring_stride > 0 ? g.req_swa_ring : nullptr, swa_ring_stride);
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
static int hb_tree_target_width(int batch_size) {
    if (const char* env_w = std::getenv("LAMINAR_HB_TREE_W")) {
        const int w = std::atoi(env_w);
        return (w == 4 || w == 5 || w == 6 || w == 8) ? w : 0;
    }
    if (std::getenv("LAMINAR_DISABLE_HB_RAGGED") == nullptr && batch_size >= 17 && batch_size <= 128) {
        return 8;  // Width-8 best-first candidate pool for global ragged batch allocation
    }
    return (batch_size > 88) ? 4 : 6;
}

void DeepSeekV41ModelPackage::drain_pending_hb_draft() {
    if (!pending_hb_draft_.active) return;
    if (pending_hb_draft_.ev != nullptr) {
        device(0);
        check(hipEventSynchronize(pending_hb_draft_.ev), "sync pending HB draft");
    }
    const int n_req = static_cast<int>(pending_hb_draft_.req_ids.size());
    const int tw = pending_hb_draft_.tree_w;
    const int dr_blk = std::clamp(pending_hb_draft_.draft_block, 1, DSPARK_BLOCK);
    for (int i = 0; i < n_req; ++i) {
        const auto& rid = pending_hb_draft_.req_ids[i];
        if (req_states_.find(rid) == req_states_.end()) continue;
        std::array<int32_t, DSPARK_BLOCK> toks{};
        for (int j = 0; j < dr_blk; ++j) {
            toks[j] = static_cast<int32_t>(pinned_step_->hb_draft_out[i * dr_blk + j]);
        }
        resolved_hb_drafts_[rid] = toks;
        if (tw >= 4 && tw <= 8) {
            ResolvedHbTree tr{};
            tr.w = tw;
            const int32_t* base = pinned_step_->hb_tree_out + i * (4 * tw);
            for (int j = 0; j < tw; ++j) {
                tr.tok[j] = base[0 * tw + j];
                tr.par[j] = base[1 * tw + j];
                tr.dep[j] = base[2 * tw + j];
                float p_val = 0.0f;
                std::memcpy(&p_val, &base[3 * tw + j], sizeof(float));
                tr.prob[j] = p_val;
            }
            resolved_hb_trees_[rid] = tr;
        }
    }
    pending_hb_draft_.active = false;
    pending_hb_draft_.tree_w = 0;
    pending_hb_draft_.req_ids.clear();
}

void DeepSeekV41ModelPackage::apply_resolved_hb_drafts(const std::vector<GenerationRequest*>& reqs) {
    drain_pending_hb_draft();
    if (resolved_hb_drafts_.empty() && resolved_hb_trees_.empty()) return;
    for (auto* q : reqs) {
        if (!q) continue;
        auto it = resolved_hb_drafts_.find(q->request_id);
        if (it != resolved_hb_drafts_.end()) {
            if (static_cast<int>(q->pending_draft_tokens.size()) == DSPARK_BLOCK) {
                q->pending_draft_tokens.assign(it->second.begin(), it->second.end());
            }
            resolved_hb_drafts_.erase(it);
        }
        auto tit = resolved_hb_trees_.find(q->request_id);
        if (tit != resolved_hb_trees_.end()) {
            auto sit = req_states_.find(q->request_id);
            if (sit != req_states_.end()) {
                sit->second.hb_tree_w = tit->second.w;
                sit->second.hb_tree_tok = tit->second.tok;
                sit->second.hb_tree_par = tit->second.par;
                sit->second.hb_tree_dep = tit->second.dep;
                sit->second.hb_tree_prob = tit->second.prob;
            }
            resolved_hb_trees_.erase(tit);
        }
    }
}
void DeepSeekV41ModelPackage::run_dspark_draft_batch(const std::vector<GenerationRequest*>& reqs,
        const std::vector<int32_t>& anchors,const std::vector<int32_t>& apos,bool store_logits,
        std::vector<std::vector<int32_t>>& out, bool async_overlap) {
    live_stoch_req_id_.clear();
    live_stoch_committed_len_ = -1;
    out.resize(reqs.size());
    if (reqs.empty()) return;
    // Unified High-Batch TP4 DSpark Draft (B > 8 -> ONE 3-stage parallel pass across all B*5 tokens!):
    const int tp = tp_size_;
    if ((tp == 4 || tp == 8) && int(reqs.size()) > VMAX / DSPARK_VERIFY_W && int(reqs.size()) <= MAX_BATCH &&
        gpus_[0].mtp_layers[0].w13_p != nullptr && gpus_[0].mtp_layers[0].w2_p != nullptr && dsv_rt_.moe_grouped != nullptr) {
        const int B = int(reqs.size());
        bool sampled = false;
        for (int i = 0; i < B; ++i) {
            const auto& req = *reqs[i];
            if (!req.sampling.is_greedy() && !req.sampling.seed.has_value() && req.sampling.temperature > 0.f) sampled = true;
        }
        const bool do_store_logits = (store_logits && sampled);
        const int hb_tw_top = (!sampled && !do_store_logits && dsv_rt_.markov_tree_k2_hb != nullptr && B <= 128)
                                  ? hb_tree_target_width(B)
                                  : 0;
        int dr_blk = DSPARK_BLOCK;
        if (do_store_logits && B > 88) {
            int sacc_w = 4;
            if (const char* env_sw = std::getenv("LAMINAR_HB_SACC_W")) {
                const int parsed = std::atoi(env_sw);
                if (parsed >= 2 && parsed <= DSPARK_VERIFY_W) sacc_w = parsed;
            }
            dr_blk = std::clamp(sacc_w - 1, 1, DSPARK_BLOCK);
        } else if (hb_tw_top > 0 && B > 88 && std::getenv("LAMINAR_DISABLE_HB_RAGGED") == nullptr) {
            if (const char* env_db = std::getenv("LAMINAR_HB_DRAFT_BLK")) {
                const int parsed = std::atoi(env_db);
                if (parsed >= 3 && parsed <= DSPARK_BLOCK) dr_blk = parsed;
            }
        }
        const int m = B * dr_blk;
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
        for (int i = 0; i < B; ++i) {
            const auto& req = *reqs[i];
            rs_p[i] = req_states_.at(req.request_id).slot_id;
            if (swa_ring_pool_) sync_req_swa_ring(rs_p[i], resolve_swa_ring(req, rs_p[i]));
            an_p[i] = ids_p[i * dr_blk] = anchors[i];
            tp_p[i] = (req.sampling.is_greedy() || req.sampling.seed.has_value()) ? 0.f : req.sampling.temperature;
            if (do_store_logits && tp_p[i] <= 0.f) tp_p[i] = 1e-5f;
            for (int j = 0; j < dr_blk; ++j) {
                int row = i * dr_blk + j;
                pos_p[row] = apos[i] + 1 + j;
                sl_p[row] = swa_draft_tmp_base_ + row;
            }
        }
        const uint32_t emb_ep = ++ar_xgmi_epoch_;
        std::array<uint32_t, NUM_MTP> attn_ep{}, moe_ep{};
        for (int s = 0; s < NUM_MTP; ++s) {
            attn_ep[s] = ++ar_xgmi_epoch_;
            moe_ep[s] = ++ar_xgmi_epoch_;
        }
        uint16_t* sub_parts[kMaxGpus]{};
        uint16_t* dst_peers[kMaxGpus]{};
        uint32_t* flg_peers[kMaxGpus]{};
        for (int i = 0; i < tp; ++i) {
            sub_parts[i] = gpus_[i].sub_out;
            dst_peers[i] = gpus_[i].prefill_ar_peer;
            flg_peers[i] = gpus_[i].ar_xgmi_flags;
        }
        const bool use_comp_ar = (dsv_rt_.prefill_ar != nullptr && gpus_[0].ipc_prefill_ar != nullptr &&
                                  m * H <= 8192 * 4096 && ((m * H) & 127) == 0 && m >= 64);
        const int ar_routing = (cfg_.enable_prefill_ar_aid && gpu_rt_.aid_routing_valid()) ? 1 : 0;
        auto emit_ar = [&](int r, const uint16_t* x_in, uint16_t* out_buf, uint32_t ep, Stream st) {
            if (use_comp_ar) {
                if (tp == 4) {
                    PrefillArParams4 p{};
                    for (int i = 0; i < 4; ++i) p.ipc[i] = gpus_[i].ipc_prefill_ar;
                    p.x = x_in; p.out = out_buf; p.ctl = gpus_[r].ctl_prefill_ar;
                    p.rank = r; p.tp = 4; p.numel = m * H; p.mode = 2; p.grid_wgs = 64;
                    p.hidden = H; p.eps = norm_eps_; p.fused_op = 0; p.routing_mode = ar_routing;
                    if (ar_routing != 0) std::memcpy(p.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.xcc_peer_map));
                    else for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = -1;
                    check(dsv_rt_.prefill_ar(&p, st), "high-batch draft AR");
                } else {
                    PrefillArParams8 p{};
                    for (int i = 0; i < 8; ++i) p.ipc[i] = gpus_[i].ipc_prefill_ar;
                    p.x = x_in; p.out = out_buf; p.ctl = gpus_[r].ctl_prefill_ar;
                    p.rank = r; p.tp = 8; p.numel = m * H; p.mode = 2; p.grid_wgs = 64;
                    p.hidden = H; p.eps = norm_eps_; p.fused_op = 0; p.routing_mode = ar_routing;
                    if (ar_routing != 0) std::memcpy(p.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.xcc_peer_map));
                    else for (int x = 0; x < 8; ++x) p.xcc_peer_map[x] = -1;
                    check(dsv_rt_.prefill_ar(&p, st), "high-batch draft AR TP8");
                }
                return;
            }
            if (tp == 4) ops::xgmi_allreduce_bf16_tp4_prefill(sub_parts, dst_peers, flg_peers, r, m * H, ep, st);
            else ops::xgmi_allreduce_bf16_tp8_prefill(sub_parts, dst_peers, flg_peers, r, m * H, ep, st);
        };
        const int groups = Model::O_GROUPS_TOTAL / tp;
        const int heads = Model::NUM_HEADS_TOTAL / tp;
        const int inter = Model::MOE_INTER_TOTAL / tp;
        parallel_ranks(tp, [&](int r) {
            auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            upload(g.dyn_ids, ids_p, m, st);
            upload(g.dyn_pos, pos_p, m, st);
            upload(g.dyn_loc, sl_p, m, st);
            upload(g.draft_req_slots, rs_p, B, st);
            upload(g.draft_anchor_pos, apos_src, B, st);
            ops::build_dspark_draft_swa_indices_i32(
                g.draft_req_slots, g.draft_anchor_pos, g.dyn_loc, g.req_to_token,
                g.dyn_dspark_swa_idx, B, dr_blk, 192, WINDOW_SIZE, g.max_req_stride, st,
                swa_ring_pool_ ? g.req_swa_ring : nullptr, swa_ring_pool_ ? swa_ring_stride_ : 0);
            ops::embed_lookup_shard_bf16(g.dyn_ids, g.embed_w, g.sub_out, m, H,
                                         g.vocab_start, g.vocab_start + g.shard_rows, st);
            emit_ar(r, g.sub_out, g.prefill_ar_peer, emb_ep, st);
            ops::expand_hc4_bf16(g.prefill_ar_peer, g.res_hc_a, m, H, st);
            ops::rmsnorm_bf16_f32w(g.prefill_ar_peer, g.mtp_layers[0].attn_norm, false, g.norm_buf, m, H, norm_eps_, st);
            const bool use_fp8 = (m >= 48 && g.pf_x_fp8 != nullptr && g.mtp_layers[0].wqkv_a_fp8 != nullptr);
            const bool can_dr_fused = (use_comp_ar && (m % tp == 0) && (tp == 4 || m <= 768) &&
                                       dsv_rt_.prefill_ar_mhc != nullptr &&
                                       std::getenv("LAMINAR_DISABLE_FUSED_AR_MHC") == nullptr);
            static const bool allow_dr_dual = (std::getenv("LAMINAR_DISABLE_DUAL_STREAM_HB") == nullptr);
            Stream st_aux = gpu_rt_.comm_stream(r);
            const bool dr_dual = (allow_dr_dual && can_dr_fused && use_fp8 &&
                                  m >= 256 && m <= Model::MAX_PREFILL_MOE_TILE &&
                                  st_aux != nullptr && g.ev_hb_main != nullptr &&
                                  g.ev_hb_sh != nullptr && g.ev_hb_mix != nullptr);
            bool norm_fp8_ready = false;
            for (int s = 0; s < NUM_MTP; ++s) {
                const auto& l = g.mtp_layers[s];
                auto emit_dr_mix = [&](bool ffn, bool rsq_in_ok, Stream mst, bool use_bulk_ws) {
                    const uint16_t* res_in = ffn ? g.res_hc_b : g.res_hc_a;
                    const uint16_t* fn_bf16 = ffn ? l.hc_ffn_fn_bf16 : l.hc_attn_fn_bf16;
                    if (!rsq_in_ok || m == 256 || m == 384) {
                        ops::mhc_mix_gemm_bf16_f32(res_in, fn_bf16, g.prefill_hc_mixes, g.f32_scratch,
                                                   rsq_in_ok ? nullptr : g.prefill_res_rsqrt, m, norm_eps_, mst);
                    } else if (gpu_rt_.gemm_bf16_to_f32_nt(r, m, 24, HC * H, res_in, fn_bf16, g.prefill_hc_mixes, mst, use_bulk_ws) != 0) {
                        ops::mhc_mix_gemm_bf16_f32(res_in, fn_bf16, g.prefill_hc_mixes, g.f32_scratch,
                                                   nullptr, m, norm_eps_, mst);
                    }
                };
                if (dr_dual) {
                    (void)hipEventRecord(g.ev_hb_main, st);
                    (void)hipStreamWaitEvent(st_aux, g.ev_hb_main, 0);
                    emit_dr_mix(false, (s > 0), st_aux, true);
                    (void)hipEventRecord(g.ev_hb_mix, st_aux);
                }
                if (use_fp8) {
                    if (!norm_fp8_ready) gpu::quant_per_token_fp8_fnuz(g.norm_buf, g.pf_x_fp8, g.pf_x_fp8_s, m, H, st);
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, QR + D, H, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.wqkv_a_fp8, l.wqkv_a_fp8_s, g.sub_out, st) != 0)
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, g.sub_out, m, QR + D, H, st);
                    ops::prefill_qkv_split_norm_rope_store_v4(
                        g.sub_out, l.q_norm, l.kv_norm, g.freqs_swa, g.dyn_pos, g.dyn_loc,
                        g.q_lora_buf, g.pf_x_fp8, g.pf_x_fp8_s, g.mtp_swa_kv_cache[s],
                        m, QR, D, PS, PB, norm_eps_, st);
                    static const bool allow_dr_fused_quad = (std::getenv("LAMINAR_DISABLE_FUSED_QUAD_ATTN") == nullptr);
                    const bool try_dr_fq = (allow_dr_fused_quad && tp == 8 && groups == 1 &&
                                            dsv_rt_.sparse_attn_quad_fused != nullptr &&
                                            l.wo_a_fp8 != nullptr && l.wo_b_fp8 != nullptr &&
                                            (m == 256 || m == 384 || m == 512 || m == 640 || m == 768));
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, heads * D, QR, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.wq_b_fp8, l.wq_b_fp8_s, g.q_buf, st) != 0)
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.q_lora_buf, l.wq_b_pack, l.wq_b_scale, g.q_buf, m, heads * D, QR, st);
                    bool dr_fq_ran = false;
                    if (try_dr_fq) {
                        SparseAttnQuadFusedParams qp{};
                        qp.base = SparseAttnParams{g.q_buf, g.mtp_swa_kv_cache[s], g.dyn_dspark_swa_idx, nullptr,
                            nullptr, nullptr, nullptr, l.attn_sink, g.attn_out, g.sa_part_o, g.sa_part_lse, g.sa_split_done,
                            m, 1, 192, 0, PS, PB / 4, PS, PB / 4, 1, 0, 192, 0, 3, 1.f / std::sqrt(float(D))};
                        qp.freqs_real = g.freqs_swa;
                        qp.positions = g.dyn_pos;
                        qp.out_fp8 = g.pf_x_fp8;
                        qp.out_fp8_s = g.pf_x_fp8_s;
                        qp.apply_q_rope = 1;
                        qp.fuse_woa_fp8 = 1;
                        dr_fq_ran = (dsv_rt_.sparse_attn_quad_fused(&qp, st) == 0);
                    }
                    if (!dr_fq_ran) {
                        ops::apply_rope_interleaved_bf16(g.q_buf, heads * D, heads, D, ROPE_DIM, g.freqs_swa, g.dyn_pos, m, false, st);
                        attention(dsv_rt_, g, l, g.mtp_swa_kv_cache[s], m, 192, false, true, tp, st);
                    }
                    bool ok = false;
                    if (groups == 2) {
                        uint8_t* g0_fp8 = g.pf_x_fp8;
                        uint8_t* g1_fp8 = g.pf_x_fp8 + size_t(m) * 4096;
                        float* g0_s = g.pf_x_fp8_s;
                        float* g1_s = g.pf_x_fp8_s + m;
                        ops::inv_rope_and_quant_woa_fp8(g.attn_out, g.freqs_swa, g.dyn_pos, g0_fp8, g0_s, g1_fp8, g1_s, m, st);
                        uint16_t* z0 = g.z_buf;
                        uint16_t* z1 = g.z_buf + size_t(m) * 1024;
                        ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g0_fp8, g0_s, l.wo_a_fp8, l.wo_a_fp8_s, z0, st) == 0) &&
                             (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g1_fp8, g1_s, l.wo_a_fp8 + size_t(1024) * 4096, l.wo_a_fp8_s + 1024, z1, st) == 0);
                        if (ok) {
                            ops::concat_quant_2x1024_to_fp8(z0, z1, g.pf_x_fp8, g.pf_x_fp8_s, m, st);
                            ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, 2048, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_b_fp8, l.wo_b_fp8_s, g.sub_out, st) == 0);
                        }
                    } else {
                        if (!dr_fq_ran) {
                            ops::inv_rope_and_quant_woa_fp8_tp8(g.attn_out, g.freqs_swa, g.dyn_pos, g.pf_x_fp8, g.pf_x_fp8_s, m, st);
                        }
                        ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, 1024, 4096, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_a_fp8, l.wo_a_fp8_s, g.z_buf, st) == 0);
                        if (ok) {
                            ops::quant_per_token_fp8_fnuz_fast(g.z_buf, g.pf_x_fp8, g.pf_x_fp8_s, m, st);
                            ok = (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, 1024, g.pf_x_fp8, g.pf_x_fp8_s, l.wo_b_fp8, l.wo_b_fp8_s, g.sub_out, st) == 0);
                        }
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
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, g.sub_out, m, QR + D, H, st);
                    ops::prefill_qkv_split_norm_rope_store_v4(
                        g.sub_out, l.q_norm, l.kv_norm, g.freqs_swa, g.dyn_pos, g.dyn_loc,
                        g.q_lora_buf, nullptr, nullptr, g.mtp_swa_kv_cache[s],
                        m, QR, D, PS, PB, norm_eps_, st);
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.q_lora_buf, l.wq_b_pack, l.wq_b_scale, g.q_buf, m, heads * D, QR, st);
                    ops::apply_rope_interleaved_bf16(g.q_buf, heads * D, heads, D, ROPE_DIM, g.freqs_swa, g.dyn_pos, m, false, st);
                    attention(dsv_rt_, g, l, g.mtp_swa_kv_cache[s], m, 192, false, true, tp, st);
                    ops::apply_rope_interleaved_bf16(g.attn_out, heads * D, heads, D, ROPE_DIM, g.freqs_swa, g.dyn_pos, m, true, st);
                    for (int j = 0; j < groups; ++j) {
                        ops::dequant_fnuz_b32_pack_to_bf16(l.wo_a_pack + size_t(j) * 1024 * 4096, l.wo_a_scale + size_t(j) * 32 * 128, g.dequant_scratch, 1024, 4096, 4096, st);
                        gemm(gpu_rt_.blas(r), g.attn_out + j * 4096, heads * D, g.dequant_scratch, g.z_buf + j * 1024, groups * 1024, m, 1024, 4096);
                    }
                    fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.z_buf, l.wo_b_pack, l.wo_b_scale, g.sub_out, m, H, groups * 1024, st);
                }
                const bool fuse_dr_xq = (m <= Model::MAX_PREFILL_MOE_TILE);
                auto emit_dr_ar_mhc = [&](bool ffn, uint32_t ep, const uint16_t* nw,
                                          uint8_t* nfp8, float* nfp8_s, bool rsq_in_ok, float* rsq_out,
                                          uint32_t* xq, float* xs, bool in_is_f32 = false, bool mix_pre = false) {
                    if (can_dr_fused) {
                        const uint16_t* res_in = ffn ? g.res_hc_b : g.res_hc_a;
                        uint16_t* res_out = ffn ? g.res_hc_a : g.res_hc_b;
                        if (!mix_pre) emit_dr_mix(ffn, rsq_in_ok, st, false);
                        const int dr_gwgs = (tp == 8) ? 304 : ((m <= 256) ? 256 : 304);
                        if (tp == 4) {
                            ops::Dsv41PrefillArMhcParams<PrefillArParams4> p{};
                            for (int i = 0; i < 4; ++i) p.ar.ipc[i] = gpus_[i].ipc_prefill_ar;
                            p.ar.x = in_is_f32 ? reinterpret_cast<const uint16_t*>(g.sub_out_f32) : g.sub_out;
                            p.ar.out = nw ? g.norm_buf : nullptr;
                            p.ar.resid = res_in; p.ar.out_resid = res_out; p.ar.gamma = nw;
                            p.ar.ctl = g.ctl_prefill_ar; p.ar.rank = r; p.ar.tp = 4; p.ar.numel = m * H;
                            p.ar.mode = 2; p.ar.grid_wgs = dr_gwgs; p.ar.hidden = H; p.ar.eps = norm_eps_;
                            p.ar.fused_op = 5; p.ar.out_fp8 = nfp8; p.ar.out_fp8_s = nfp8_s;
                            p.ar.routing_mode = ar_routing; p.ar.in_is_f16_x4 = in_is_f32 ? 2 : 0;
                            if (ar_routing != 0) std::memcpy(p.ar.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.ar.xcc_peer_map));
                            else for (int x = 0; x < 8; ++x) p.ar.xcc_peer_map[x] = -1;
                            p.mixes_raw = g.prefill_hc_mixes; p.res_rsqrt_in = g.prefill_res_rsqrt;
                            p.hc_scale = ffn ? l.hc_ffn_scale : l.hc_attn_scale;
                            p.hc_base = ffn ? l.hc_ffn_base : l.hc_attn_base;
                            p.res_rsqrt_out = rsq_out; p.xq_eo_out = xq; p.xs_eo_out = xs;
                            p.sinkhorn_iters = hc_sinkhorn_iters_; p.hc_eps = hc_eps_;
                            check(dsv_rt_.prefill_ar_mhc(&p, st), "fused draft AR+mHC TP4");
                        } else {
                            ops::Dsv41PrefillArMhcParams<PrefillArParams8> p{};
                            for (int i = 0; i < 8; ++i) p.ar.ipc[i] = gpus_[i].ipc_prefill_ar;
                            p.ar.x = in_is_f32 ? reinterpret_cast<const uint16_t*>(g.sub_out_f32) : g.sub_out;
                            p.ar.out = nw ? g.norm_buf : nullptr;
                            p.ar.resid = res_in; p.ar.out_resid = res_out; p.ar.gamma = nw;
                            p.ar.ctl = g.ctl_prefill_ar; p.ar.rank = r; p.ar.tp = 8; p.ar.numel = m * H;
                            p.ar.mode = 2; p.ar.grid_wgs = dr_gwgs; p.ar.hidden = H; p.ar.eps = norm_eps_;
                            p.ar.fused_op = 5; p.ar.out_fp8 = nfp8; p.ar.out_fp8_s = nfp8_s;
                            p.ar.routing_mode = ar_routing; p.ar.in_is_f16_x4 = in_is_f32 ? 2 : 0;
                            if (ar_routing != 0) std::memcpy(p.ar.xcc_peer_map, gpu_rt_.xcc_peer_map(r), sizeof(p.ar.xcc_peer_map));
                            else for (int x = 0; x < 8; ++x) p.ar.xcc_peer_map[x] = -1;
                            p.mixes_raw = g.prefill_hc_mixes; p.res_rsqrt_in = g.prefill_res_rsqrt;
                            p.hc_scale = ffn ? l.hc_ffn_scale : l.hc_attn_scale;
                            p.hc_base = ffn ? l.hc_ffn_base : l.hc_attn_base;
                            p.res_rsqrt_out = rsq_out; p.xq_eo_out = xq; p.xs_eo_out = xs;
                            p.sinkhorn_iters = hc_sinkhorn_iters_; p.hc_eps = hc_eps_;
                            check(dsv_rt_.prefill_ar_mhc(&p, st), "fused draft AR+mHC TP8");
                        }
                        return;
                    }
                    emit_ar(r, g.sub_out, g.prefill_ar_peer, ep, st);
                    mhc(gpu_rt_, r, g, l, ffn, m, norm_eps_, hc_eps_, hc_sinkhorn_iters_, st, g.prefill_ar_peer, nw,
                        nfp8, nfp8_s, rsq_in_ok ? g.prefill_res_rsqrt : nullptr, rsq_out, xq, xs);
                };
                if (dr_dual) (void)hipStreamWaitEvent(st, g.ev_hb_mix, 0);
                emit_dr_ar_mhc(false, attn_ep[s], l.ffn_norm,
                               use_fp8 ? g.pf_x_fp8 : nullptr, use_fp8 ? g.pf_x_fp8_s : nullptr,
                               (s > 0), g.prefill_res_rsqrt,
                               fuse_dr_xq ? reinterpret_cast<uint32_t*>(g.moe_xq_eo) : nullptr,
                               fuse_dr_xq ? reinterpret_cast<float*>(g.moe_xs_eo) : nullptr,
                               false, dr_dual);
                static const bool enable_dr_f32_dn = (std::getenv("LAMINAR_DISABLE_F32_MOE_DN") == nullptr);
                const bool use_dr_f32_dn = (enable_dr_f32_dn && use_fp8 && can_dr_fused &&
                                            g.sub_out_f32 != nullptr && m >= 256 && m <= Model::MAX_PREFILL_MOE_TILE);
                const bool dr_overlap_sh = (dr_dual && use_dr_f32_dn && fuse_dr_xq &&
                                            l.sh_w13_fp8 != nullptr && l.sh_w2_fp8 != nullptr);
                bool dr_mix2_pre = false;
                if (dr_overlap_sh) {
                    (void)hipEventRecord(g.ev_hb_main, st);
                    (void)hipStreamWaitEvent(st_aux, g.ev_hb_main, 0);
                    if (gpu_rt_.gemm_fp8_scaled_nt(r, m, 2 * inter, H, g.pf_x_fp8, g.pf_x_fp8_s,
                                                   l.sh_w13_fp8, l.sh_s13_fp8, g.prefill_moe_inter, st_aux, true) != 0) {
                        (void)hipStreamSynchronize(st_aux);
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.norm_buf, l.sh_w13_pack, l.sh_s13_pack, g.prefill_moe_inter, m, 2 * inter, H, st);
                        ops::clamped_swiglu_bf16(g.prefill_moe_inter, nullptr, nullptr, g.prefill_sh_up, m, inter, swiglu_limit_, st);
                        fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.prefill_sh_up, l.sh_w2_pack, l.sh_s2_pack, g.sub_out, m, H, inter, st);
                        ops::copy_bf16_to_f32(g.sub_out, g.sub_out_f32, size_t(m) * H, st);
                        (void)hipEventRecord(g.ev_hb_sh, st);
                    } else {
                        ops::clamped_swiglu_to_fp8(g.prefill_moe_inter, g.pf_x_fp8, g.pf_x_fp8_s, m, inter, swiglu_limit_, st_aux);
                        if (gpu_rt_.gemm_fp8_scaled_nt(r, m, H, inter, g.pf_x_fp8, g.pf_x_fp8_s,
                                                       l.sh_w2_fp8, l.sh_s2_fp8, g.sub_out, st_aux, true) != 0) {
                            (void)hipStreamSynchronize(st_aux);
                            ops::clamped_swiglu_bf16(g.prefill_moe_inter, nullptr, nullptr, g.prefill_sh_up, m, inter, swiglu_limit_, st);
                            fp8_packed_prefill(gpu_rt_, r, g.dequant_scratch, g.prefill_sh_up, l.sh_w2_pack, l.sh_s2_pack, g.sub_out, m, H, inter, st);
                            ops::copy_bf16_to_f32(g.sub_out, g.sub_out_f32, size_t(m) * H, st);
                            (void)hipEventRecord(g.ev_hb_sh, st);
                        } else {
                            ops::copy_bf16_to_f32(g.sub_out, g.sub_out_f32, size_t(m) * H, st_aux);
                            (void)hipEventRecord(g.ev_hb_sh, st_aux);
                        }
                    }
                    emit_dr_mix(true, true, st_aux, true);
                    (void)hipEventRecord(g.ev_hb_mix, st_aux);
                    dr_mix2_pre = true;
                } else {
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
                    if (use_dr_f32_dn) {
                        ops::copy_bf16_to_f32(g.sub_out, g.sub_out_f32, size_t(m) * H, st);
                    }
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
                gp.with_router = use_blas_rtr ? 0 : 1; gp.pre_quantized = fuse_dr_xq ? 1 : 0;
                gp.add_shared = use_dr_f32_dn ? -1 : 1; gp.use_persistent = 0;
                check(dsv_rt_.moe_grouped(&gp, st), "high-batch draft MXFP4 MoE");
                if (use_dr_f32_dn) {
                    if (dr_overlap_sh) (void)hipStreamWaitEvent(st, g.ev_hb_sh, 0);
                    ops::dsv41_grouped_dn_10wg_f32_atomic(
                        reinterpret_cast<const uint16_t*>(g.moe_inter_q), l.w2_p,
                        static_cast<const float*>(gp.tw),
                        g.moe_grp_exp, g.moe_grp_cnt, g.moe_grp_slots, g.moe_num_grps,
                        g.sub_out_f32, m, DSPARK_TOPK, tp, st);
                }
                const bool next_fp8 = use_fp8 && (s + 1 < NUM_MTP);
                const uint16_t* next_nw = (s + 1 < NUM_MTP) ? g.mtp_layers[s + 1].attn_norm : g.mtp_final_norm;
                if (dr_mix2_pre) (void)hipStreamWaitEvent(st, g.ev_hb_mix, 0);
                emit_dr_ar_mhc(true, moe_ep[s], next_nw,
                               next_fp8 ? g.pf_x_fp8 : nullptr, next_fp8 ? g.pf_x_fp8_s : nullptr,
                               true, (s + 1 < NUM_MTP) ? g.prefill_res_rsqrt : nullptr,
                               nullptr, nullptr, use_dr_f32_dn, dr_mix2_pre);
                norm_fp8_ready = next_fp8;
            }
            // Single fast BF16 hipBLASLt Draft LM Head for ALL B*5 rows + pipelined Markov chunks (ZERO inter-chunk host syncs!)
            if (gpu_rt_.gemm_bf16_nt(r, m, g.shard_rows, H, g.norm_buf, g.lm_head_w, g.draft_logits_bf16, st) != 0) {
                gemm(gpu_rt_.blas(r), g.norm_buf, H, g.lm_head_w, g.draft_logits_bf16, g.shard_rows, m, g.shard_rows, H);
            }
            upload(g.markov_anchors, an_p, B, st);
            upload(g.markov_temps, tp_p, B, st);
            const int64_t mk_base_off = markov_philox_step_;
            const int hb_tw = (!sampled && !do_store_logits && dsv_rt_.markov_tree_k2_hb != nullptr && B <= 128)
                                  ? hb_tree_target_width(B)
                                  : 0;
            if (hb_tw > 0) {
                MarkovDraftParams4 p{{}, g.draft_logits_bf16,
                    g.markov_anchors, g.markov_w1, g.markov_w2_pack,
                    nullptr, g.markov_offset,
                    g.markov_draft_out, nullptr, g.aql_tree_out,
                    g.markov_part, g.markov_flags, g.ctl_markov, 0x61726b445350ULL,
                    B, dr_blk, g.vocab_start, g.shard_rows, g.shard_rows, 0, 0, 0, r, tp, 0};
                ipc_launch_int(dsv_rt_.markov_tree_k2_hb, p, hb_tw, gpus_, &PerGpuState::ipc_markov, tp, st, "high-batch Markov K2 tree");
            } else {
                const int mk_chunk = (dsv_rt_.markov_draft_hb != nullptr && B > 16) ? 128 : 16;
                auto mk_fn = (mk_chunk == 128) ? dsv_rt_.markov_draft_hb : dsv_rt_.markov_draft;
                for (int off = 0; off < B; off += mk_chunk) {
                    const int sb = std::min(mk_chunk, B - off);
                    if (sampled) {
                        const int64_t mk_off = mk_base_off + 1 + (off / 16);
                        upload(g.markov_offset, &mk_off, 1, st);
                    }
                    MarkovDraftParams4 p{{}, g.draft_logits_bf16 + size_t(off) * dr_blk * g.shard_rows,
                        g.markov_anchors + off, g.markov_w1, g.markov_w2_pack,
                        sampled ? (g.markov_temps + off) : nullptr, g.markov_offset,
                        g.markov_draft_out + size_t(off) * dr_blk,
                        do_store_logits ? g.draft_logits_f32 : nullptr, nullptr,
                        g.markov_part, g.markov_flags, g.ctl_markov, 0x61726b445350ULL,
                        sb, dr_blk, g.vocab_start, g.shard_rows, g.shard_rows, 0, sampled, sampled, r, tp, 0};
                    ipc_launch(mk_fn, p, gpus_, &PerGpuState::ipc_markov, tp, st, "high-batch Markov draft");
                    if (do_store_logits) {
                        const size_t dst_stride = size_t(DSPARK_BLOCK) * g.shard_rows;
                        const size_t copy_elems = size_t(dr_blk) * g.shard_rows;
                        for (int i = 0; i < sb; ++i) {
                            copy_dev(g.draft_logits_cache + size_t(rs_p[off + i]) * dst_stride,
                                     g.draft_logits_f32 + size_t(i) * copy_elems, copy_elems, st);
                        }
                    }
                }
            }
        });
        const int hb_tw = (!sampled && !do_store_logits && dsv_rt_.markov_tree_k2_hb != nullptr && B <= 128)
                              ? hb_tree_target_width(B)
                              : 0;
        if (sampled) markov_philox_step_ += (B + 15) / 16;
        device(0);
        if (async_overlap && use_pin_dr && pending_hb_draft_.ev != nullptr &&
            std::getenv("LAMINAR_DISABLE_ASYNC_HB_DRAFT") == nullptr) {
            download(pinned_step_->hb_draft_out, gpus_[0].markov_draft_out, m, gpu_rt_.stream(0));
            if (hb_tw > 0) {
                download(pinned_step_->hb_tree_out, gpus_[0].aql_tree_out, size_t(B) * 4 * hb_tw, gpu_rt_.stream(0));
            }
            check(hipEventRecord(pending_hb_draft_.ev, gpu_rt_.stream(0)), "record HB draft done");
            pending_hb_draft_.active = true;
            pending_hb_draft_.do_store_logits = do_store_logits;
            pending_hb_draft_.tree_w = hb_tw;
            pending_hb_draft_.draft_block = dr_blk;
            pending_hb_draft_.req_ids.resize(B);
            for (int i = 0; i < B; ++i) {
                pending_hb_draft_.req_ids[i] = reqs[i]->request_id;
                out[i].assign(DSPARK_BLOCK, 0);
                req_states_.at(reqs[i]->request_id).has_draft_logits = do_store_logits;
            }
            return;
        }
        std::vector<int64_t> res_v;
        int64_t* res_p = use_pin_dr ? pinned_step_->hb_draft_out : (res_v.resize(m), res_v.data());
        std::vector<int32_t> tr_v;
        int32_t* tr_p = (hb_tw > 0) ? (use_pin_dr ? pinned_step_->hb_tree_out : (tr_v.resize(size_t(B) * 4 * hb_tw), tr_v.data())) : nullptr;
        download(res_p, gpus_[0].markov_draft_out, m, gpu_rt_.stream(0));
        if (hb_tw > 0) download(tr_p, gpus_[0].aql_tree_out, size_t(B) * 4 * hb_tw, gpu_rt_.stream(0));
        sync(gpu_rt_.stream(0));
        for (int i = 0; i < B; ++i) {
            out[i].assign(DSPARK_BLOCK, 0);
            for (int j = 0; j < dr_blk; ++j) out[i][j] = static_cast<int32_t>(res_p[i * dr_blk + j]);
            auto& st_req = req_states_.at(reqs[i]->request_id);
            st_req.has_draft_logits = do_store_logits;
            if (hb_tw > 0) {
                st_req.hb_tree_w = hb_tw;
                const int32_t* base = tr_p + i * (4 * hb_tw);
                for (int j = 0; j < hb_tw; ++j) {
                    st_req.hb_tree_tok[j] = base[0 * hb_tw + j];
                    st_req.hb_tree_par[j] = base[1 * hb_tw + j];
                    st_req.hb_tree_dep[j] = base[2 * hb_tw + j];
                    float p_val = 0.0f;
                    std::memcpy(&p_val, &base[3 * hb_tw + j], sizeof(float));
                    st_req.hb_tree_prob[j] = p_val;
                }
            } else {
                st_req.hb_tree_w = 0;
            }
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
            if (swa_ring_pool_) sync_req_swa_ring(rs[i], resolve_swa_ring(req, rs[i]));
            a[i]=ids[i*DSPARK_BLOCK]=anchors[off+i];
            temps[i]=(req.sampling.is_greedy() || req.sampling.seed.has_value())?0.f:req.sampling.temperature;
            sampled|=temps[i]>0;
            for(int j=0;j<DSPARK_BLOCK;++j) { int row=i*DSPARK_BLOCK+j; pos[row]=apos[off+i]+1+j; slots[row]=swa_draft_tmp_base_+row; }
        }
        // Only materialize FP32 draft logits when at least one request in this draft batch is sampled
        // (keeps pure-greedy drafts 100% deterministic with zero extra HBM writes).
        const bool do_store_logits=(store_logits && (tp==4 || tp==8));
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
        if(tp==4 || tp==8) {
            if (aql_enabled_) {
                barrier(gpu_rt_);
                const int pid = get_or_build_aql_draft_prog(b, sampled, do_store_logits, false);
                check(dsv_rt_.aql_prog_run(pid, 1, nullptr), "AQL DSpark draft");
            } else {
                parallel_ranks(tp, [&](int r) {
                    auto& g=gpus_[r]; auto st=gpu_rt_.stream(r);
                    draft_start(dsv_rt_,gpus_,r,tp_size_,b,norm_eps_,st, swa_ring_pool_ ? swa_ring_stride_ : 0);
                    bool next_front_precomputed=false;
                    for(int s=0;s<NUM_MTP;++s) {
                        auto& l=g.mtp_layers[s];
                        if(!next_front_precomputed) front(dsv_rt_,g,l,g.mtp_swa_kv_cache[s],m,norm_eps_,st,g.dyn_loc);
                        next_front_precomputed=false;
                        attention(dsv_rt_,g,l,g.mtp_swa_kv_cache[s],m,192,false,false,tp_size_,st);
                        const bool can_cross=(s+1<NUM_MTP && dsv_rt_.moe_cross_tail_next_front!=nullptr);
                        auto next=s+1<NUM_MTP?g.mtp_layers[s+1].attn_norm:g.mtp_final_norm;
                        tail(dsv_rt_,gpus_,r,tp,l,next,m,true,route_scale_,swiglu_limit_,norm_eps_,hc_eps_,hc_sinkhorn_iters_,st,
                             can_cross?&g.mtp_layers[s+1]:nullptr,can_cross?g.mtp_swa_kv_cache[s+1]:nullptr);
                        next_front_precomputed=can_cross;
                    }
                    draft_head(dsv_rt_,gpus_,r,tp_size_,b,sampled,do_store_logits,st);
                });
            }
        }
        else {
            for(int r=0;r<tp_size_;++r) {device(r); draft_start(dsv_rt_,gpus_,r,tp_size_,b,norm_eps_,gpu_rt_.stream(r), swa_ring_pool_ ? swa_ring_stride_ : 0);}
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

// Ordinary decode and speculative verification share the forward, sampling and
// commit machinery. A one-row block is decode; a six-row block includes five
// predictions. The output's last token has NOT been input to the target yet.
namespace {
template<class Forward,class Sample,class Commit,class Draft,class Acquire,class Sync,class SwaSync,class States,class G,class PinStg>
std::unordered_map<std::string,StepOutput> verify_batch(const std::vector<GenerationRequest*>& reqs,int width,
        bool dspark,bool can_sharded_accept,bool can_gpu_engram,const std::unordered_set<int32_t>& eos,const Dsv41EngramHasher& hasher,int pad,int maxpos,
        rt::GpuRuntime& rt,G* gs,States& states,const uint32_t* guard,PinStg* pinned_step,Acquire acquire,Sync sync_table,SwaSync swa_sync,
        Forward forward,Sample sample,Commit commit,Draft draft,
        bool swa_ring_pool,int swa_ring_stride,int hb_tree_tmp_base=-1,int hb_tree_swa_tmp_base=-1,int hb_tree_req_w=0) {
    std::unordered_map<std::string,StepOutput> result;
    bool all_simple_greedy = ((rt.num_gpus() == 4 || rt.num_gpus() == 8) && int(reqs.size()) > VMAX / width && int(reqs.size()) <= Model::MAX_BATCH);
    bool all_simple_sacc = (all_simple_greedy && can_sharded_accept && width > 1);
    if (all_simple_greedy) {
        for (const auto* q : reqs) {
            const auto& sp = q->sampling;
            if (!sp.is_greedy() || q->needs_slow_sampling()) all_simple_greedy = false;
            auto sit = states.find(q->request_id);
            const bool has_dl = (sit != states.end() && sit->second.has_draft_logits);
            const bool simple_t = !q->needs_slow_sampling() && sp.top_k <= 0 && sp.top_p >= 1.f && sp.min_p <= 0.f && !sp.seed.has_value();
            if (!simple_t || !has_dl) all_simple_sacc = false;
        }
    }
    const bool unified_hb = all_simple_greedy || all_simple_sacc;
    const int cap = unified_hb ? Model::MAX_BATCH : (VMAX / width);
    for(size_t off=0;off<reqs.size();off+=cap) {
        auto t0=Clock::now();
        const int b=int(std::min<size_t>(cap,reqs.size()-off));
        std::vector<GenerationRequest*> qs(reqs.begin()+off,reqs.begin()+off+b);
        bool use_hb_tree = (unified_hb && all_simple_greedy && dspark && can_gpu_engram && pinned_step != nullptr &&
                            hb_tree_tmp_base > 0 && hb_tree_req_w > 0 && b <= 128 && width == Model::DSPARK_VERIFY_W);
        int detected_tw = 0;
        if (use_hb_tree) {
            for (int i = 0; i < b; ++i) {
                auto& q = *qs[i];
                const int start = q.total_len() - 1;
                auto sit = states.find(q.request_id);
                const int req_tw = (sit != states.end()) ? sit->second.hb_tree_w : 0;
                if (i == 0) detected_tw = req_tw;
                int max_dep = 0;
                if (sit != states.end() && req_tw >= 4 && req_tw <= 8) {
                    for (int j = 0; j < req_tw; ++j) max_dep = std::max(max_dep, sit->second.hb_tree_dep[j]);
                }
                if (!q.multimodal.images.empty() || req_tw < 4 || req_tw > 8 || req_tw != detected_tw ||
                    sit->second.hb_tree_tok[0] != request_token(q, start) ||
                    start + max_dep + 1 > int(q.kv_slot_ids.size())) {
                    use_hb_tree = false;
                    break;
                }
            }
        }
        // Batch-Wide Best-First Ragged Speculative Tree Allocator:
        // Given a fixed total row budget M (default 512 for B>88, min(B*6, 384) for B<=88),
        // allocate speculative nodes globally across all B requests by cumulative path probability!
        const int tp_n = rt.num_gpus();
        bool use_hb_ragged = false;
        std::vector<int32_t> req_row_start, req_eff_w;
        std::vector<uint8_t> req_picked_mask;
        int eff_w = use_hb_tree ? detected_tw : width;
        if (!use_hb_tree && !all_simple_greedy && all_simple_sacc && width == Model::DSPARK_VERIFY_W && b > 88) {
            int sacc_w = 4;
            if (const char* env_sw = std::getenv("LAMINAR_HB_SACC_W")) {
                const int parsed = std::atoi(env_sw);
                if (parsed >= 2 && parsed <= width) sacc_w = parsed;
            }
            eff_w = sacc_w;
        }
        int m = b * eff_w;
        int min_rag_w = eff_w, max_rag_w = eff_w;
        if (use_hb_tree && b >= 17 && std::getenv("LAMINAR_DISABLE_HB_RAGGED") == nullptr) {
            int target_m = (b > 88) ? 512 : std::min(b * 6, 384);
            if (const char* env_m = std::getenv("LAMINAR_HB_RAGGED_M")) {
                const int parsed = std::atoi(env_m);
                if (parsed > 0) target_m = parsed;
            }
            const int max_m = std::min(b * detected_tw, PinStg::kMaxHbRows);
            target_m = std::clamp(target_m, b, max_m);
            if (tp_n > 0 && (target_m % tp_n) != 0) {
                const int up = ((target_m + tp_n - 1) / tp_n) * tp_n;
                const int dn = (target_m / tp_n) * tp_n;
                target_m = (up <= max_m) ? up : ((dn >= b) ? dn : target_m);
            }
            if (target_m < b * detected_tw && target_m > VMAX) {
                use_hb_ragged = true;
                req_row_start.resize(b, 0);
                req_eff_w.resize(b, 1);
                req_picked_mask.assign(b, uint8_t(1));  // root node 0 mandatory for every request
                struct RagCand { float prob; int16_t req; int8_t node; int8_t dep; };
                std::vector<RagCand> cands;
                cands.reserve(size_t(b) * size_t(detected_tw - 1));
                for (int i = 0; i < b; ++i) {
                    const auto& st_i = states.at(qs[i]->request_id);
                    float eff_p[8]{};
                    eff_p[0] = 1.0f;
                    for (int j = 1; j < detected_tw; ++j) {
                        const int par = st_i.hb_tree_par[j];
                        if (par < 0 || par >= j) continue;
                        const float rp = std::isfinite(st_i.hb_tree_prob[j]) ? st_i.hb_tree_prob[j] : 0.0f;
                        eff_p[j] = std::min(rp, eff_p[par]);
                        cands.push_back({eff_p[j], int16_t(i), int8_t(j), int8_t(st_i.hb_tree_dep[j])});
                    }
                }
                const int need_extra = std::min<int>(target_m - b, int(cands.size()));
                auto cmp = [](const RagCand& a, const RagCand& z) {
                    if (a.prob != z.prob) return a.prob > z.prob;
                    if (a.dep != z.dep) return a.dep < z.dep;
                    return a.node < z.node;
                };
                if (need_extra < int(cands.size())) {
                    std::nth_element(cands.begin(), cands.begin() + need_extra, cands.end(), cmp);
                }
                for (int c = 0; c < need_extra; ++c) {
                    req_picked_mask[cands[c].req] |= uint8_t(1u << cands[c].node);
                }
                // Ensure topological closure (parent always picked if child picked; handles exact ties at nth_element boundary)
                int cur_m = 0;
                min_rag_w = detected_tw;
                max_rag_w = 1;
                std::array<std::vector<int>, 9> w_buckets;
                for (int i = 0; i < b; ++i) {
                    const auto& st_i = states.at(qs[i]->request_id);
                    uint8_t mask = req_picked_mask[i] | uint8_t(1u);
                    for (int j = 1; j < detected_tw; ++j) {
                        if (mask & (1u << j)) {
                            const int par = st_i.hb_tree_par[j];
                            if (par < 0 || !(mask & (1u << par))) mask &= uint8_t(~(1u << j));
                        }
                    }
                    req_picked_mask[i] = mask;
                    const int cnt = __builtin_popcount(unsigned(mask));
                    req_eff_w[i] = cnt;
                    w_buckets[std::clamp(cnt, 1, 8)].push_back(i);
                    min_rag_w = std::min(min_rag_w, cnt);
                    max_rag_w = std::max(max_rag_w, cnt);
                }
                // Canonical mod-4 packing for cooperative quad/pair sparse attention:
                // 1) w==8, 2) w==4, 3) paired (6,2), 4) paired (5,3), 5) paired (7,1), 6) remaining even, 7) remaining odd.
                auto emit_req = [&](int idx) {
                    req_row_start[idx] = cur_m;
                    cur_m += req_eff_w[idx];
                };
                for (int idx : w_buckets[8]) emit_req(idx);
                for (int idx : w_buckets[4]) emit_req(idx);
                auto emit_pairs = [&](int wa, int wb) {
                    auto& va = w_buckets[wa]; auto& vb = w_buckets[wb];
                    const size_t np = std::min(va.size(), vb.size());
                    for (size_t k = 0; k < np; ++k) { emit_req(va[k]); emit_req(vb[k]); }
                    va.erase(va.begin(), va.begin() + np);
                    vb.erase(vb.begin(), vb.begin() + np);
                };
                emit_pairs(6, 2);
                emit_pairs(5, 3);
                emit_pairs(7, 1);
                for (int wv : {6, 2, 7, 5, 3, 1}) {
                    for (int idx : w_buckets[wv]) emit_req(idx);
                }
                m = cur_m;
            }
        }
        std::vector<int32_t> ids(m),pos(m),loc(m),swa_loc(m),rs(m),req_sring(b, -1),argmax,sacc_correct;
        const bool gpu_eng = (unified_hb && can_gpu_engram && pinned_step != nullptr && m > VMAX);
        std::vector<int64_t> hashes(gpu_eng ? 0 : size_t(m)*2*Model::ENGRAM_HASH_COLS), sacc_bonus;
        bool greedy=true;
        bool use_sharded_accept=(can_sharded_accept && width>1 && (b<=16 || all_simple_sacc));
        auto ring_slot_for = [&](int sring, int p) -> int32_t {
            return Model::KV_PAGE_SIZE + sring * swa_ring_stride + (p & (swa_ring_stride - 1));
        };
        for(int i=0;i<b;++i) {
            auto& q=*qs[i]; int start=q.total_len()-1, slot=acquire(q.request_id);
            auto& state=states.at(q.request_id); int32_t hist[3];
            if(start==state.committed_len) std::copy_n(state.engram_hist,3,hist); else history_before(q,start,pad,hist);
            const int need_kv = std::min<int>(int(q.kv_slot_ids.size()), gs[0].max_req_stride);
            int req_need_depth = eff_w;
            if (use_hb_tree) {
                req_need_depth = 1;
                for (int j = 0; j < detected_tw; ++j) {
                    if (!use_hb_ragged || (req_picked_mask[i] & (1u << j))) {
                        req_need_depth = std::max(req_need_depth, state.hb_tree_dep[j] + 1);
                    }
                }
            }
            if (state.last_synced_len < start + req_need_depth) sync_table(slot, q.kv_slot_ids, need_kv);
            req_sring[i] = swa_ring_pool ? swa_sync(q, slot) : -1;
            if (gpu_eng) {
                pinned_step->hb_engram_hist[i * 4 + 0] = hist[0];
                pinned_step->hb_engram_hist[i * 4 + 1] = hist[1];
                pinned_step->hb_engram_hist[i * 4 + 2] = hist[2];
                pinned_step->hb_engram_hist[i * 4 + 3] = 0;
            }
            if (use_hb_ragged) {
                const int base = req_row_start[i];
                const uint8_t mask = req_picked_mask[i];
                int8_t orig_to_loc[8];
                std::fill_n(orig_to_loc, 8, int8_t(-1));
                int loc_j = 0;
                for (int j = 0; j < detected_tw; ++j) {
                    if (!(mask & (1u << j))) continue;
                    orig_to_loc[j] = int8_t(loc_j);
                    const int row = base + loc_j;
                    const int orig_par = state.hb_tree_par[j];
                    ids[row] = state.hb_tree_tok[j];
                    pos[row] = start + state.hb_tree_dep[j];
                    loc[row] = hb_tree_tmp_base + row;
                    swa_loc[row] = swa_ring_pool ? (hb_tree_swa_tmp_base + row) : loc[row];
                    rs[row] = slot;
                    pinned_step->hb_tree_par[row] = (orig_par >= 0) ? int32_t(orig_to_loc[orig_par]) : -1;
                    pinned_step->hb_row_base[row] = base;
                    pinned_step->hb_row_req_idx[row] = i;
                    ++loc_j;
                }
            } else if (use_hb_tree) {
                for (int j = 0; j < eff_w; ++j) {
                    const int row = i * eff_w + j;
                    ids[row] = state.hb_tree_tok[j];
                    pos[row] = start + state.hb_tree_dep[j];
                    loc[row] = hb_tree_tmp_base + row;
                    swa_loc[row] = swa_ring_pool ? (hb_tree_swa_tmp_base + row) : loc[row];
                    rs[row] = slot;
                    pinned_step->hb_tree_par[row] = state.hb_tree_par[j];
                }
            } else {
                for(int j=0;j<eff_w;++j) {
                    int row=i*eff_w+j; ids[row]=j?q.pending_draft_tokens[j-1]:request_token(q,start);
                    pos[row]=start+j; loc[row]=q.kv_slot_ids.at(pos[row]);
                    swa_loc[row]=swa_ring_pool ? ring_slot_for(req_sring[i], pos[row]) : loc[row];
                    rs[row]=slot;
                    if (!gpu_eng) {
                        hasher.hash_single(ids[row],pos[row],hist,hashes.data()+size_t(row)*2*Model::ENGRAM_HASH_COLS);
                        shift_history(hist,ids[row]);
                    }
                }
            }
            const auto& sp=q.sampling;
            const bool simple_greedy=sp.is_greedy() && !q.needs_slow_sampling();
            greedy=greedy && simple_greedy;
            const bool simple_temp=!q.needs_slow_sampling() && sp.top_k<=0 && sp.top_p>=1.f && sp.min_p<=0.f && !sp.seed.has_value();
            use_sharded_accept=use_sharded_accept && simple_temp && state.has_draft_logits;
        }
        if(greedy) use_sharded_accept=false;
        static const bool hb_prof = (std::getenv("LAMINAR_DSV41_HB_PROF") && std::string_view(std::getenv("LAMINAR_DSV41_HB_PROF")) == "1");
        const auto t_hb0 = hb_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        forward(qs,eff_w,ids,pos,loc,swa_loc,rs,hashes,dspark,greedy,use_sharded_accept,sacc_correct,sacc_bonus,argmax,
                use_hb_tree ? pinned_step->hb_tree_par : nullptr,
                use_hb_ragged ? pinned_step->hb_row_base : nullptr,
                use_hb_ragged ? pinned_step->hb_row_req_idx : nullptr);
        const auto t_hb1 = hb_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::vector<std::vector<int32_t>> acc(b); std::vector<std::vector<TokenLogprobInfo>> lp(b);
        std::vector<std::vector<int32_t>> path_nodes(use_hb_tree ? b : 0);
        if (use_hb_tree) {
            for (int i = 0; i < b; ++i) {
                auto& q = *qs[i]; int generated = int(q.output_token_ids.size());
                const int base = use_hb_ragged ? req_row_start[i] : (i * eff_w);
                const int w_i = use_hb_ragged ? req_eff_w[i] : eff_w;
                int cur = 0;
                for (int step = 0; step < w_i; ++step) {
                    const int id = argmax[base + cur];
                    acc[i].push_back(id);
                    path_nodes[i].push_back(cur);
                    if (terminal(q, id, eos, ++generated) || step + 1 == w_i) break;
                    int nxt = -1;
                    for (int v = cur + 1; v < w_i; ++v) {
                        if (pinned_step->hb_tree_par[base + v] == cur && ids[base + v] == id) { nxt = v; break; }
                    }
                    if (nxt < 0) break;
                    cur = nxt;
                }
            }
        } else if(greedy) {
            for(int i=0;i<b;++i) {
                auto& q=*qs[i]; int generated=int(q.output_token_ids.size());
                for(int j=0;j<eff_w;++j) {
                    int id=argmax[i*eff_w+j]; acc[i].push_back(id);
                    if(terminal(q,id,eos,++generated) || j+1==eff_w || id!=q.pending_draft_tokens[j]) break;
                }
            }
        } else if(use_sharded_accept) {
            for(int i=0;i<b;++i) {
                auto& q=*qs[i]; int generated=int(q.output_token_ids.size());
                const int clen=std::clamp(sacc_correct[i],0,eff_w-1);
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
        } else sample(qs,eff_w,m,acc,lp);
        std::vector<int32_t> keep,cp,cl,at,ap; std::vector<GenerationRequest*> active;
        keep.reserve(m); cp.reserve(m); cl.reserve(m); at.reserve(b); ap.reserve(b); active.reserve(b);
        int n_compact = 0;
        bool any_need_draft_logits=false;
        for(int i=0;i<b;++i) {
            auto& q=*qs[i]; auto& state=states.at(q.request_id);
            const int row = use_hb_ragged ? req_row_start[i] : (i * eff_w);
            const int w_i = use_hb_ragged ? req_eff_w[i] : eff_w;
            state.has_draft_logits=false;
            state.hb_tree_w=0;
            history_before(q,pos[row],pad,state.engram_hist);
            if (use_hb_tree) {
                for (int j = 0; j < int(acc[i].size()); ++j) {
                    const int node = path_nodes[i][j];
                    const int r_idx = row + node;
                    const int p_tok = pos[r_idx];
                    const int dst_sl = q.kv_slot_ids.at(p_tok);
                    const int dst_swa = swa_ring_pool ? ring_slot_for(req_sring[i], p_tok) : dst_sl;
                    keep.push_back(r_idx); cp.push_back(p_tok); cl.push_back(dst_swa);
                    pinned_step->hb_keep[n_compact] = r_idx;
                    pinned_step->hb_keep_src[n_compact] = loc[r_idx];
                    pinned_step->hb_keep_dst[n_compact] = dst_sl;
                    pinned_step->hb_keep_swa_src[n_compact] = swa_loc[r_idx];
                    pinned_step->hb_keep_swa_dst[n_compact] = dst_swa;
                    pinned_step->hb_cp[n_compact] = p_tok;
                    pinned_step->hb_keep_req[n_compact] = state.slot_id;
                    ++n_compact;
                    shift_history(state.engram_hist, ids[r_idx]);
                }
            } else {
                for(int j=0;j<int(acc[i].size());++j) {
                    keep.push_back(row+j); cp.push_back(pos[row+j]); cl.push_back(swa_loc[row+j]); shift_history(state.engram_hist,ids[row+j]);
                }
            }
            state.committed_len=pos[row]+int(acc[i].size());
            int id=acc[i].back();
            if(dspark && !terminal(q,id,eos,int(q.output_token_ids.size()+acc[i].size())) &&
               state.committed_len+Model::DSPARK_BLOCK<=std::min(maxpos,gs[0].max_req_stride)) {
                active.push_back(&q); at.push_back(id); ap.push_back(state.committed_len-1);
                const auto& sp=q.sampling;
                any_need_draft_logits|=(!q.needs_slow_sampling() &&
                                        sp.top_k<=0 && sp.top_p>0.f && sp.min_p<=0.f && !sp.seed.has_value());
            }
            auto& so=result[q.request_id]; so.accepted_count=int(acc[i].size()); so.used_spec_decode=w_i>1;
            so.spec_steps_executed=w_i>1; so.spec_draft_tokens_proposed=w_i>1?(w_i-1):0;
            so.next_token_ids=std::move(acc[i]); so.token_logprobs=std::move(lp[i]);
        }
        if (use_hb_tree && n_compact > 0) {
            parallel_ranks(rt.num_gpus(), [&](int r) {
                auto& g = gs[r]; auto st = rt.stream(r);
                upload(g.prefill_tok_idx, pinned_step->hb_keep, n_compact, st);
                upload(g.dyn_loc, pinned_step->hb_keep_src, n_compact, st);
                upload(g.prefill_idx_k_slots, pinned_step->hb_keep_dst, n_compact, st);
                if (swa_ring_pool) {
                    upload(g.swa_copy_src, pinned_step->hb_keep_swa_src, n_compact, st);
                    upload(g.swa_copy_dst, pinned_step->hb_keep_swa_dst, n_compact, st);
                }
                upload(g.dyn_pos, pinned_step->hb_cp, n_compact, st);
                upload(g.dyn_req, pinned_step->hb_keep_req, n_compact, st);
                ops::HbTreeCompactPools pools{};
                for (int l = 0; l < Model::NUM_LAYERS; ++l) pools.swa[l] = g.swa_kv_cache[l];
                for (int k = 0; k < 4; ++k) { pools.comp[k] = g.comp_kv_cache[k]; pools.idx[k] = g.idx_k_cache[k]; }
                for (int k = 0; k < 3; ++k) { pools.c2_state[k] = g.c2_state_pool[k]; pools.c2_scratch[k] = g.c2_kv_score_tree[k]; }
                ops::compact_hb_tree_kv_batch(
                    pools, g.prefill_tok_idx, g.dyn_loc, g.prefill_idx_k_slots, g.dyn_pos, g.dyn_req,
                    n_compact, Model::KV_PAGE_SIZE, Model::KV_PAGE_STRIDE,
                    Model::IDX_PAGE_SIZE, Model::IDX_PAGE_STRIDE, 16, st,
                    swa_ring_pool ? g.swa_copy_src : nullptr,
                    swa_ring_pool ? g.swa_copy_dst : nullptr);
            });
        }
        if(dspark) {
            int n=int(keep.size());
            const bool gathered_in_peer = (n != m) || use_hb_tree;
            if (gathered_in_peer) {
                const int32_t* keep_ptr = keep.data();
                if (!use_hb_tree && pinned_step != nullptr && n <= PinStg::kMaxHbRows) {
                    std::memcpy(pinned_step->hb_keep, keep.data(), size_t(n) * sizeof(int32_t));
                    keep_ptr = pinned_step->hb_keep;
                }
                parallel_ranks(rt.num_gpus(), [&](int r) {
                    auto& g=gs[r]; auto st=rt.stream(r);
                    if (!use_hb_tree) upload(g.prefill_tok_idx,keep_ptr,n,st);
                    ops::gather_rows_bf16(g.dspark_feat,g.prefill_tok_idx,g.prefill_ar_peer,n,3*H,st);
                });
            }
            const auto t_hb2 = hb_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            commit(n,cp.data(),cl.data(),gathered_in_peer);
            const auto t_hb3 = hb_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            std::vector<std::vector<int32_t>> next;
            draft(active,at,ap,any_need_draft_logits,next);
            const auto t_hb4 = hb_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (hb_prof && b >= 16) {
                auto ms = [](auto a, auto z) { return std::chrono::duration<double, std::milli>(z - a).count(); };
                std::fprintf(stderr, "[HB_PROF B=%d W=%d%s m=%d n=%d act=%zu acc=%.2f w=[%d..%d]] fwd=%.2f cpu=%.2f commit=%.2f draft=%.2f tot=%.2f ms\n",
                             b, eff_w, use_hb_ragged ? "R" : (use_hb_tree ? "T" : ""), m, n, active.size(), double(n) / double(b),
                             min_rag_w, max_rag_w,
                             ms(t_hb0, t_hb1), ms(t_hb1, t_hb2), ms(t_hb2, t_hb3), ms(t_hb3, t_hb4), ms(t_hb0, t_hb4));
            }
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
    drain_pending_hb_draft();
    // decode_step must ignore any old speculative plan still on the request.
    const bool can_gpu_eng = ((tp_size_ == 4 || tp_size_ == 8) && engram_tables_[0].use_gpu_zerocopy &&
                              engram_tables_[1].use_gpu_zerocopy && gpus_[0].eng_token_map_dev != nullptr);
    return verify_batch(reqs,1,dspark_enabled_,false,can_gpu_eng,eos_ids_,engram_hasher_,pad_token_id_,max_pos_embed_,gpu_rt_,gpus_,req_states_,pinned_guard_,pinned_step_,
        [&](const auto& id){return acquire_req_slot(id);},
        [&](auto&&... v){sync_req_to_token(v...);},
        [&](const GenerationRequest& q, int slot){int sr = resolve_swa_ring(q, slot); sync_req_swa_ring(slot, sr); return sr;},
        [&](auto&&... v){run_decode_verify_forward(v...);},
        [&](auto& qs,int,int m,auto& a,auto& lp){std::vector<GpuSampleJob> jobs;
            for(int i=0;i<m;++i) jobs.push_back({qs[i],i,1,false,nullptr,int(qs[i]->output_token_ids.size())});
            sample_rows_gpu_zero_d2h(jobs,m,false,a,lp);},
        [&](int n,auto p,auto l,bool use_peer){run_dspark_commit_kv(n,p,l,false,use_peer);},[&](auto&&... v){run_dspark_draft_batch(v...);},
        swa_ring_pool_, swa_ring_stride_);
}
bool DeepSeekV41ModelPackage::can_run_aql_greedy_burst(const std::vector<GenerationRequest*>& reqs) const {
    if (!aql_enabled_ || !dspark_enabled_ || (tp_size_ != 4 && tp_size_ != 8) || pinned_step_ == nullptr) return false;
    if (!engram_tables_[0].use_gpu_zerocopy || !engram_tables_[1].use_gpu_zerocopy) return false;
    if (reqs.empty() || int(reqs.size()) > DSV41_AQL_MAX_BATCH) return false;
    const int max_len = std::min(gpus_[0].max_req_stride, max_pos_embed_);
    const bool single_req = (reqs.size() == 1);
    for (const auto* q : reqs) {
        if (!q) return false;
        const auto& sp = q->sampling;
        const bool ok_greedy = sp.is_greedy() && !q->needs_slow_sampling();
        bool ok_stoch_tree = false;
        if (single_req && !ok_greedy && !q->needs_slow_sampling() && sp.temperature > 0.0f &&
            sp.top_k <= 0 && sp.top_p > 0.0f && sp.min_p <= 0.0f && !sp.seed.has_value() &&
            std::getenv("LAMINAR_DISABLE_STOCH_TREE_AQL") == nullptr) {
            const auto it = req_states_.find(q->request_id);
            const bool has_live_gpu_tree = (!live_stoch_req_id_.empty() &&
                                            live_stoch_req_id_ == q->request_id &&
                                            live_stoch_committed_len_ == q->total_len() - 1);
            ok_stoch_tree = (it != req_states_.end() && (it->second.has_draft_logits || has_live_gpu_tree));
        }
        if (!ok_greedy && !ok_stoch_tree) return false;
        if (q->pending_draft_tokens.size() != DSPARK_BLOCK) return false;
        // Decode tokens after a multimodal prefill are pure text (launch_aql_greedy_burst_async still guards on any image token in the step).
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
    const bool stoch_tree = (b == 1 && !reqs[0]->sampling.is_greedy() && reqs[0]->sampling.temperature > 0.0f);
    int tree_w = 0;
    bool ragged_tree_mode = false;
    if (!is_shadow_continue) {
        const char* env_tw = std::getenv("LAMINAR_TREE_W");
        const char* env_rt = std::getenv("LAMINAR_RAGGED_TREE");
        const bool rt_en = (env_rt == nullptr) || (std::atoi(env_rt) != 0);
        if (b == 1) {
            if (env_tw != nullptr) {
                const int req_tw = std::atoi(env_tw);
                if (stoch_tree) {
                    if (req_tw == 12 || req_tw == 16) tree_w = req_tw;
                    else tree_w = 12;
                } else if (req_tw == 6 || req_tw == 8 || req_tw == 12 || req_tw == 16) {
                    tree_w = req_tw;
                }
            } else {
                tree_w = 12;
            }
        } else if (b >= 2 && b <= 8 && (b <= 3 || c1 <= INDEX_TOPK) && rt_en &&
                   std::getenv("LAMINAR_DISABLE_CONF_PRUNE") == nullptr &&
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
    int eff_draft_block = (!tree_mode && ragged_mode && b >= 13) ? 3 : DSPARK_BLOCK;
    if (tree_mode && b == 1) {
        eff_draft_block = (w >= 8) ? 8 : DSPARK_BLOCK;
        if (const char* eb = std::getenv("LAMINAR_B1_DRAFT_BLK")) {
            const int v = std::atoi(eb);
            if (v >= 5 && v <= 11) eff_draft_block = v;
        }
    }
    const int max_acc_step = ragged_tree_mode
        ? (use_ngram ? std::min(m - (b - 1), 10) : DSPARK_VERIFY_W)
        : (tree_mode ? ((use_ngram && w >= 8) ? std::min(w, 16) : DSPARK_VERIFY_W)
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
    stg->burst_step_init[0] = 0;
    stg->burst_step_init[1] = steps;

    const bool resume_live_stoch = (stoch_tree && !is_shadow_continue &&
                                    !live_stoch_req_id_.empty() &&
                                    live_stoch_req_id_ == reqs[0]->request_id &&
                                    live_stoch_committed_len_ == reqs[0]->total_len() - 1 &&
                                    inflight_.stoch_tree && inflight_.B == 1 &&
                                    inflight_.tree_w == tree_w && inflight_.verify_w == max_acc_step);
    if (!resume_live_stoch) {
        live_stoch_req_id_.clear();
        live_stoch_committed_len_ = -1;
    }
    std::vector<int> start_pos(b);
    if (is_shadow_continue || resume_live_stoch) {
        for (int i = 0; i < b; ++i) {
            auto& q = *reqs[i];
            const int start = q.total_len() - 1;
            start_pos[i] = start;
            const int slot = acquire_req_slot(q.request_id);
            const int need_kv = std::min<int>(int(q.kv_slot_ids.size()), gpus_[0].max_req_stride);
            sync_req_to_token(slot, q.kv_slot_ids, need_kv);
            if (swa_ring_pool_) sync_req_swa_ring(slot, resolve_swa_ring(q, slot));
        }
        for (int r = 0; r < tp_size_; ++r) {
            device(r); auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            upload(g.aql_burst_step_idx, stg->burst_step_init, 2, st);
        }
        barrier(gpu_rt_);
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
            const int swa_ring = swa_ring_pool_ ? resolve_swa_ring(q, slot) : -1;
            if (swa_ring_pool_) sync_req_swa_ring(slot, swa_ring);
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
                const int32_t swa_slot_base = swa_tree_tmp_base_ + i * w;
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
                    stg->swa_loc[row] = swa_ring_pool_ ? (swa_slot_base + j) : sl;
                    stg->req[row] = slot;
                    stg->tree_parent[row] = par;
                    if (ragged_tree_mode) stg->hb_row_base[row] = i * w;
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
                    stg->swa_loc[row] = swa_ring_pool_ ? swa_ring_slot_for_pos(swa_ring, p) : sl;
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
        const float stoch_req_tp[2] = {
            stoch_tree ? reqs[0]->sampling.temperature : 0.0f,
            stoch_tree ? reqs[0]->sampling.top_p : 1.0f
        };
        const int stoch_slot0 = stoch_tree ? acquire_req_slot(reqs[0]->request_id) : 0;
        const int64_t stoch_sa_off = sacc_philox_step_ + 64;
        const int64_t stoch_mk_off = markov_philox_step_ + 64;
        std::array<int32_t, 16 + 64> stoch_init_meta{};
        if (stoch_tree) {
            for (int j = 0; j < w; ++j) stoch_init_meta[j] = (j < DSPARK_BLOCK) ? j : -1;
        }
        for (int r = 0; r < tp_size_; ++r) {
            device(r); auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            upload(g.dyn_ids, stg->ids, m, st);
            upload(g.dyn_pos, stg->pos, m, st);
            upload(g.dyn_loc, stg->loc, m, st);
            upload(g.dyn_swa_loc, stg->swa_loc, m, st);
            upload(g.dyn_req, stg->req, m, st);
            upload(g.dyn_c2_loc, stg->c2_loc, m, st);
            upload(g.tv_cand_ids, stg->tv_cand, m, st);
            upload(g.aql_engram_hist, stg->engram_hist, size_t(b) * 4, st);
            upload(g.aql_burst_step_idx, stg->burst_step_init, 2, st);
            upload(g.aql_valid_rows_mask, stg->valid_rows_all, 4, st);
            upload(g.aql_active_w, stg->active_w_all, b, st);
            upload(g.aql_req_row_start, stg->req_row_start_all, b, st);
            if (use_ngram) {
                upload(g.aql_ngram_ring, stg->ngram_ring, size_t(b) * DSV41_AQL_NGRAM_CAP, st);
                upload(g.aql_ngram_len, stg->ngram_len, b, st);
            }
            if (tree_mode) upload(g.aql_tree_parent, stg->tree_parent, m, st);
            if (ragged_tree_mode) upload(g.hb_row_base, stg->hb_row_base, m, st);
            if (stoch_tree) {
                const size_t req_elems = size_t(DSPARK_BLOCK) * g.shard_rows;
                copy_dev(g.draft_logits_f32, g.draft_logits_cache + size_t(stoch_slot0) * req_elems, req_elems, st);
                upload(g.sacc_temps, stoch_req_tp, 2, st);
                upload(g.markov_temps, stoch_req_tp, 2, st);
                upload(g.sacc_offset, &stoch_sa_off, 1, st);
                upload(g.markov_offset, &stoch_mk_off, 1, st);
                upload(g.aql_tree_out + 3 * w, stoch_init_meta.data(), size_t(w) + 64, st);
            }
        }
        if (stoch_tree) {
            sacc_philox_step_ += 128;
            markov_philox_step_ += 128;
        }
        barrier(gpu_rt_);
    }
    if (is_shadow_continue) barrier(gpu_rt_);
    const int pid = get_or_build_aql_fused_spec_prog(b, w, c2l, c1, true, tree_mode, stoch_tree);
    check(dsv_rt_.aql_prog_launch_async(pid, steps), "AQL fused greedy spec burst launch");

    inflight_.active = true;
    inflight_.prog_id = pid;
    inflight_.B = b;
    inflight_.verify_w = max_acc_step;
    inflight_.prog_w = w;
    inflight_.tree_w = tree_w;
    inflight_.draft_block = eff_draft_block;
    inflight_.ragged_mode = ragged_mode;
    inflight_.stoch_tree = stoch_tree;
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
    // Wait on 4-GPU hardware HSA completion signals (~1 us wakeup, zero HIP stream sync!)
    check(dsv_rt_.aql_wait(), "AQL burst wait");
    check_tile_guard(pinned_guard_);

    // Zero-copy host-mapped read: GPU 0 writes burst_acc_counts, burst_acc_tokens, and draft_out
    // directly into pinned_step_ with DSV41_FENCE_SYSTEM release before HSA completion signal!
    // Eliminates 4x hipMemcpyAsync D2H + hipStreamSynchronize(st0) (~100-150 us/burst)!
    auto* stg = pinned_step_;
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
        {
            int32_t h0 = state.engram_hist[0], h1 = state.engram_hist[1], h2 = state.engram_hist[2];
            if (!acc_toks.empty()) {
                // Exact match to GPU verify_bridge: shifts in [anchor_0, acc_toks[0], ..., acc_toks[N-2]].
                const int32_t anc0 = request_token(q, inflight_.start_pos[i]);
                h0 = h1; h1 = h2; h2 = anc0;
                for (size_t k = 0; k + 1 < acc_toks.size(); ++k) {
                    h0 = h1; h1 = h2; h2 = acc_toks[k];
                }
            }
            state.engram_hist[0] = h0;
            state.engram_hist[1] = h1;
            state.engram_hist[2] = h2;
        }
        auto& so = result[q.request_id];
        so.accepted_count = int(acc_toks.size());
        so.used_spec_decode = true;
        so.used_aql_switch = true;
        so.spec_steps_executed = exec_steps;
        so.spec_draft_tokens_proposed = exec_steps * dblk;
        so.next_token_ids = std::move(acc_toks);
        if (!hit_term) {
            const int take_d = std::min(dblk, DSPARK_BLOCK);
            so.draft_next_tokens.assign(stg->draft_out + i * dblk, stg->draft_out + i * dblk + take_d);
            while (static_cast<int>(so.draft_next_tokens.size()) < DSPARK_BLOCK) {
                so.draft_next_tokens.push_back(pad_token_id_);
            }
        }
        so.step_ms = per_step_ms;
        if (inflight_.stoch_tree && b == 1 && !hit_term) {
            live_stoch_req_id_ = q.request_id;
            live_stoch_committed_len_ = last_committed_len;
        } else {
            live_stoch_req_id_.clear();
            live_stoch_committed_len_ = -1;
        }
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
    apply_resolved_hb_drafts(reqs);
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
    while (steps > 1) {
        const int worst_len = max_len0 + (steps - 1) * w_step;
        const int c1_end = bucket_rad_lmax(worst_len, score_cap);
        const int c2_end = (worst_len < 2) ? 0 : bucket_rad_lmax(worst_len / 2, score_cap);
        if (c1_end == c1 && c2_end == c2l) break;
        --steps;
    }
    auto t0 = Clock::now();
    auto* stg = pinned_step_;
    std::vector<int> start_pos(b);
    bool need_gpu_sync = false;
    for (int i = 0; i < b; ++i) {
        auto& q = *inflight_.reqs[i];
        const auto& st_i = req_states_.at(q.request_id);
        const int start = st_i.committed_len;
        start_pos[i] = start;
        const int slot = st_i.slot_id;
        const int need_kv = std::min<int>(int(q.kv_slot_ids.size()), gpus_[0].max_req_stride);
        if (need_kv > st_i.last_synced_len) {
            sync_req_to_token(slot, q.kv_slot_ids, need_kv);
            need_gpu_sync = true;
        }
    }
    // On-GPU burst_step_idx automatically wrapped to 0 at end of previous burst when steps matches!
    // Only upload {0, steps} and sync streams if burst length changed or new KV slots arrived!
    if (steps != inflight_.burst_steps) {
        stg->burst_step_init[0] = 0;
        stg->burst_step_init[1] = steps;
        for (int r = 0; r < tp_size_; ++r) {
            device(r); auto& g = gpus_[r]; auto st = gpu_rt_.stream(r);
            upload(g.aql_burst_step_idx, stg->burst_step_init, 2, st);
        }
        need_gpu_sync = true;
    }
    if (need_gpu_sync) {
        barrier(gpu_rt_);
    } else {
        // Defensive zero-cost check (~0.5 us when idle): if anything external enqueued work on a HIP
        // compute stream between AQL bursts, drain it before launching 608-WG full-chip persistent AQL!
        for (int r = 0; r < tp_size_; ++r) {
            device(r);
            if (hipStreamQuery(gpu_rt_.stream(r)) == hipErrorNotReady) {
                sync(gpu_rt_.stream(r));
            } else {
                (void)hipGetLastError();
            }
        }
    }
    const int pid = get_or_build_aql_fused_spec_prog(b, w_prog, c2l, c1, true, tree_mode, inflight_.stoch_tree);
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
    apply_resolved_hb_drafts(reqs);
    if (!dspark_enabled_ || std::any_of(reqs.begin(), reqs.end(), [&](const auto* q) {
        return q->pending_draft_tokens.size() != DSPARK_BLOCK ||
               q->total_len() + DSPARK_BLOCK > std::min(gpus_[0].max_req_stride, max_pos_embed_) ||
               static_cast<int>(q->kv_slot_ids.size()) < q->total_len() - 1 + DSPARK_VERIFY_W;
    })) return decode_step(reqs);
    if (launch_aql_greedy_burst_async(reqs, burst_steps, false)) {
        return collect_aql_greedy_burst();
    }
    const bool can_sacc = ((tp_size_ == 4 || tp_size_ == 8) && dsv_rt_.aux_dspark_sharded_accept_xgmi != nullptr);
    const bool can_gpu_eng = ((tp_size_ == 4 || tp_size_ == 8) && engram_tables_[0].use_gpu_zerocopy &&
                              engram_tables_[1].use_gpu_zerocopy && gpus_[0].eng_token_map_dev != nullptr);
    return verify_batch(reqs, DSPARK_VERIFY_W, true, can_sacc, can_gpu_eng, eos_ids_, engram_hasher_, pad_token_id_, max_pos_embed_,
        gpu_rt_, gpus_, req_states_, pinned_guard_, pinned_step_,
        [&](const auto& id) { return acquire_req_slot(id); },
        [&](auto&&... v) { sync_req_to_token(v...); },
        [&](const GenerationRequest& q, int slot){int sr = resolve_swa_ring(q, slot); sync_req_swa_ring(slot, sr); return sr;},
        [&](auto&&... v) { run_decode_verify_forward(v...); },
        [&](auto& qs, int w, int m, auto& a, auto& lp) {
            std::vector<GpuSampleJob> jobs;
            for (int i = 0; i < int(qs.size()); ++i)
                jobs.push_back({qs[i], i * w, w, true, qs[i]->pending_draft_tokens.data(), int(qs[i]->output_token_ids.size())});
            sample_rows_gpu_zero_d2h(jobs, m, false, a, lp);
        },
        [&](int n, auto p, auto l, bool use_peer) { run_dspark_commit_kv(n, p, l, false, use_peer); },
        [&](auto&&... v) { run_dspark_draft_batch(v..., true); },
        swa_ring_pool_, swa_ring_stride_,
        draft_tmp_slot_base_ + MAX_BATCH * DSPARK_BLOCK + 128,
        swa_hb_tree_tmp_base_,
        dsv_rt_.markov_tree_k2_hb ? hb_tree_target_width(int(reqs.size())) : 0);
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
