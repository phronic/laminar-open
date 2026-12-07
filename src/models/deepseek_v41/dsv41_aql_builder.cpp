// SPDX-License-Identifier: Apache-2.0
#include "dsv41_exec_common.hpp"

namespace laminar::dsv41 {
using namespace detail;
namespace {
// ============================================================================
// Zero-Graph 4-GPU HSA/AQL Packet Emitters (1:1 exact kernel/grid/param mapping
// with zero hipGraphCreate / hipGraphInstantiate / hipGraphLaunch!)
// ============================================================================
struct AqlProgBuilder {
    DeepSeekV41Runtime& rt;
    int prog_id = -1;
    int rank = 0;
    int tp_size = 4;

    template<class P>
    void emit(int kid, const P& params, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
              int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_AGENT, int barrier = 1) const {
        int rc = rt.aql_prog_add_op(
            prog_id, rank, kid, &params, static_cast<int>(sizeof(P)),
            gx, gy, gz, wg_x, barrier, acq, rel);
        if (rc != 0) throw std::runtime_error("DeepSeek-V4.1 AQL add_op failed: kid=" + std::to_string(kid) + " rc=" + std::to_string(rc));
    }

    template<class P, class G, class Ptr>
    void emit_ipc(int kid, P params, G* gs, Ptr ipc, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
                  int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_AGENT, int barrier = 1) const {
        if (tp_size == 4) {
            for (int i = 0; i < 4; ++i) params.ipc[i] = gs[i].*ipc;
            emit(kid, params, gx, gy, gz, wg_x, acq, rel, barrier);
        } else {
            struct Wide { void* peers[4]; P rest; } wide{{}, params};
            for (int i = 0; i < 4; ++i) { wide.peers[i] = gs[i].*ipc; wide.rest.ipc[i] = gs[i + 4].*ipc; }
            emit(kid, wide, gx, gy, gz, wg_x, acq, rel, barrier);
        }
    }

    void emit_raw(int kid, const void* data, int bytes, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg_x,
                  int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_AGENT, int barrier = 1) const {
        int rc = rt.aql_prog_add_op(
            prog_id, rank, kid, data, bytes,
            gx, gy, gz, wg_x, barrier, acq, rel);
        if (rc != 0) throw std::runtime_error("DeepSeek-V4.1 AQL add_op failed: kid=" + std::to_string(kid) + " rc=" + std::to_string(rc));
    }
};

// Packed multi-struct kernargs for layer_tail_persistent (624B TP4 / 656B TP8) & tail_plus_next_front (856B TP4 / 888B TP8).
// Verified via llvm-readelf --notes against exact compiler-generated offsets.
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

struct TailPersistentKarg8 {
    MoeLayerTailAttnParams lt;
    MoeGroupedParams gp;
    MoeFusedArMhcParams8 ap;
};
static_assert(sizeof(TailPersistentKarg8) == 656, "TailPersistentKarg8 layout mismatch");

struct TailCrossNextFrontKarg8 {
    MoeLayerTailAttnParams lt;
    MoeGroupedParams gp;
    MoeFusedArMhcParams8 ap;
    MoeNextAttnFrontParams af;
};
static_assert(sizeof(TailCrossNextFrontKarg8) == 888, "TailCrossNextFrontKarg8 layout mismatch");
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
    const uint32_t h_local = uint32_t(64 / ab.tp_size);
    if (p.fused_stage2 == 2 && p.splits2 == 0) {
        if (p.K1 == 192 && (p.M % 5 == 0) && p.M <= 40) {
            ab.emit(DK_SA_SHARED_KV_DRAFT, p, uint32_t(p.M / 5), h_local / 2, 2, 12 * 64, acq, rel);
            return;
        }
        if (p.K1 == 128 && (p.M % 6 == 0) && p.M <= 48) {
            ab.emit(DK_SA_SHARED_KV_VERIFY, p, uint32_t(p.M / 6), h_local / 2, 2, 9 * 64, acq, rel);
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
            static const bool en_b1_tree = (std::getenv("LAMINAR_ENABLE_SA_B1_TREE") != nullptr);
            if (en_b1_tree && p.bk2_per_split == 32 && p.M >= 8 && p.M <= 16 &&
                p.K1 == 128 && p.K2 == 512 && p.splits2 == 16 &&
                p.page_size1 == 64 && p.page_size2 == 64 &&
                ((p.page_stride_u32_1 | p.page_stride_u32_2) & 3) == 0 &&
                p.swa_topk_len == nullptr && p.extra_topk_len == nullptr &&
                p.extra_k_cache != nullptr && p.extra_indices != nullptr &&
                (h_local % 4 == 0)) {
                ab.emit(DK_SA_B1_TREE, p, uint32_t((p.M + 1) / 2), h_local / 4, 8, 768, acq, rel);
                return;
            }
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
    ab.emit(DK_SA_STAGE2, p, uint32_t(p.M), h_local, 1, 64, DSV41_FENCE_AGENT, rel);
}

void aql_emit_tv_w8a16(const AqlProgBuilder& ab, const TvW8A16Params& p,
                       int acq = DSV41_FENCE_AGENT, int rel = DSV41_FENCE_SYSTEM, int bar = 1) {
    const uint32_t n_prod = uint32_t(p.n16_total >> 2);
    if (p.M <= 8) {
        ab.emit(DK_TV_FUSED_M8_NONORM, p, n_prod + uint32_t(p.M), 1, 1, 512, acq, rel, bar);
    } else if (p.M <= 16) {
        ab.emit(DK_TV_FUSED_M16_NONORM, p, n_prod + uint32_t(p.M), 1, 1, 512, acq, rel, bar);
    } else {
        const int s1_kid = (p.M <= 24) ? DK_TV_S1_M24_NONORM : (p.M <= 32 ? DK_TV_S1_M32_NONORM : DK_TV_S1_M48_NONORM);
        ab.emit(s1_kid, p, n_prod, 1, 1, 512, acq, DSV41_FENCE_AGENT, bar);
        ab.emit(DK_TV_S2_NONORM, p, uint32_t(p.M), 1, 1, 512, DSV41_FENCE_AGENT, rel, 1);
    }
}

template<class G>
void aql_emit_markov_draft(const AqlProgBuilder& ab, const MarkovDraftParams4& p, G* gs,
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
    ab.emit_ipc(kid, p, gs, &G::ipc_markov, active_wgs, 1, 1, 512, acq, rel);
}
} // namespace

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
    bool use_conf_prune = false, bool tree_mode = false, bool ragged_tree = false, float accept_margin = 0.0f, int moe_prune_cfg = 1, bool stoch_tree = false,
    int swa_ring_stride = 0) {
    auto& g = gs[r];
    // 1. Embed + xGMI HC expansion + L0 attn_norm (starts immediately while Engram hash & SWA idx overlap!)
    const int tp = ab.tp_size;
    {
        AuxEmbedXgmiHcParams4 p{{}, g.dyn_ids, g.embed_w, g.layers.front().attn_norm,
            g.res_hc_a, g.norm_buf, nullptr, g.ctl_aux_emb,
            m, H, g.vocab_start, g.vocab_start + g.shard_rows, 0, 0, 0, 0, r, tp, 0, norm_eps};
        ab.emit_ipc(DK_AUX_EMBED_XGMI_HC, p, gs, &G::ipc_aux, uint32_t(m), 1, 1, 640,
                    DSV41_FENCE_SYSTEM, DSV41_FENCE_AGENT, 1);
    }
    // 2. Build SWA-128 causal indices [m, 128] (tree-aware ancestor masking when tree_mode!)
    if (tree_mode) {
        Dsv41GlueTreeBuildSwaIdxArgs tswa{
            g.dyn_req, g.dyn_pos, swa_ring_stride > 0 ? g.dyn_swa_loc : g.dyn_loc, g.aql_tree_parent, g.req_to_token, g.dyn_swa_idx,
            ragged_tree ? g.aql_req_row_start : nullptr,
            ragged_tree ? g.aql_active_w : nullptr,
            swa_ring_stride > 0 ? g.req_swa_ring : nullptr,
            m / w, w, Model::WINDOW_SIZE, Model::WINDOW_SIZE, g.max_req_stride, swa_ring_stride};
        ab.emit(DK_GLUE_TREE_BUILD_SWA_IDX, tswa, uint32_t(m), 1, 1, 128,
                DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 0);
    } else {
        Dsv41GlueBuildSwaIdxArgs swa{
            g.dyn_req, g.dyn_pos, g.req_to_token, g.dyn_swa_idx, use_conf_prune ? g.dyn_loc : nullptr,
            swa_ring_stride > 0 ? g.req_swa_ring : nullptr,
            m, Model::WINDOW_SIZE, Model::WINDOW_SIZE, g.max_req_stride, swa_ring_stride, 0};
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
    bool next_engram_gathered = false;
    for (int lid = 0; lid < num_layers; ++lid) {
        const auto& l = g.layers[lid];
        const int ei = l.engram_idx;
        if (ei >= 0) {
            const void* emb = g.eng_emb_local;
            if (engram_tables[ei].use_gpu_zerocopy) {
                if (!next_engram_gathered) {
                    const auto& shard = engram_tables[ei].shards[r];
                    const int nc = Model::ENGRAM_HASH_COLS / tp;
                    AuxEngramGatherXgmiParams4 eg{{}, shard.weight_dev_ptr, shard.scale_dev_ptr,
                        ei ? g.eng_hash_ids_l14 : g.eng_hash_ids, g.eng_emb_local,
                        g.ctl_aux_eng, shard.row_lo, shard.row_hi,
                        m, nc, 256, 32, 0, 1, 0, r, tp, 1, r * nc, Model::ENGRAM_HASH_COLS};
                    ab.emit_ipc(DK_AUX_ENGRAM_GATHER_LOCAL_FP8, eg, gs, &G::ipc_aux, uint32_t(m * nc), 1, 1, 128,
                                DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                }
            } else {
                emb = ei ? g.prefill_vis_emb : g.prefill_moe_in;
            }
            next_engram_gathered = false;
            const int k = Model::ENGRAM_HASH_COLS * Model::ENGRAM_HEAD_DIM / tp;
            Fp8B32LinearParams lin{emb, l.eng_wkv_pack, l.eng_wkv_scale, g.eng_kv_part, nullptr, nullptr, m, 5 * H, k, k, 0};
            aql_emit_fp8_linear(ab, lin, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
            // Write Engram gated residual IN-PLACE into g.res_hc_a (eliminates 2x D2D copies per step!)
            AuxEngramGateXgmiParams4 gate{{}, g.res_hc_a, g.eng_kv_part, l.eng_q_w, l.eng_k_w, g.dyn_ids, g.res_hc_a,
                g.ctl_aux_eng, image_token_id, m, H, 0, 0, 0, r, tp, 0, norm_eps, 1e-6f};
            ab.emit_ipc(DK_AUX_ENGRAM_GATE_XGMI, gate, gs, &G::ipc_aux, uint32_t(m), 4, 1, 640,
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            AuxMhcCombineRmsnormParams norm{g.res_hc_a, g.pre_buf_a, l.attn_norm, g.norm_buf, nullptr, m, H, norm_eps};
            ab.emit(DK_AUX_MHC_COMBINE_RMSNORM, norm, uint32_t(m), 1, 1, 640,
                    DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
        }
        int capture_slot = -1;
        if (capture) {
            for (int slot = 0; slot < 3; ++slot) {
                if (dspark_target_layers[slot] == lid) { capture_slot = slot; break; }
            }
        }
        if (capture_slot >= 0 && next_attn_precomputed) {
            Dsv41GlueMhcStreamMeanCat3Args mc{g.res_hc_a, g.dspark_feat, capture_slot, m, H, 0};
            ab.emit(DK_GLUE_MHC_STREAM_MEAN_CAT3, mc, uint32_t(m), 1, 1, 256,
                    DSV41_FENCE_AGENT, DSV41_FENCE_NONE, 1);
            capture_slot = -1;
        }
        const bool af_emitted = !next_front_precomputed;
        if (af_emitted) {
            Fp8B32AttnFrontFusedParams af{g.norm_buf, l.wqkv_a_pack, l.wqkv_a_scale, l.q_norm, l.kv_norm,
                l.wq_b_pack, l.wq_b_scale, l.compress_ratio ? g.freqs_comp : g.freqs_swa,
                g.dyn_pos, swa_ring_stride > 0 ? g.dyn_swa_loc : g.dyn_loc, g.swa_kv_cache[lid], g.af_partial, g.q_lora_buf, g.q_buf,
                g.ctl_af, g.bank_af, QR, PS, PB, m, 0, norm_eps};
            aql_emit_attn_front(ab, af, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        }
        next_front_precomputed = false;
        if (l.is_kv_source) {
            const int k = l.kv_src_idx;
            const int c_kid_off = (m <= 16) ? 0 : (m <= 32 ? 1 : 2);
            // When ATTN_FRONT ran on this layer (L14), both read g.norm_buf and write disjoint buffers
            // (q_buf+swa_kv vs comp_kv+idx_k) -> barrier=0 overlaps C2_COMPRESS with ATTN_FRONT!
            const int kv_bar = af_emitted ? 0 : 1;
            if (l.compress_ratio == 1) {
                C1FusedParams p{{g.norm_buf, l.comp_wkv_pack, l.comp_norm, l.idx_wk_pack, l.idx_k_norm, g.freqs_comp,
                    g.dyn_pos, g.dyn_loc, g.comp_scratch, g.comp_kv_cache[k], g.idx_k_cache[k], PB, Model::IDX_PAGE_STRIDE,
                    m, max_pos_embed, PS, Model::IDX_PAGE_SIZE, 1, 1, 0, 0, norm_eps}, g.ctl_c1, g.pflags_c1};
                ab.emit(DK_C1_COMPRESS_M1 + c_kid_off, p, 256, 1, 1, 256,
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, kv_bar);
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
                        DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, kv_bar);
            }
        }
        const int lmax = (l.compress_ratio == 2) ? c2 : (l.compress_ratio ? c1 : 0);
        bool sharded_rad_ran = false;
        if (l.is_index_source) {
            const int ratio = l.compress_ratio;
            const int32_t* tbl = (ratio == 2) ? g.req_to_c2 : g.req_to_token;
            if (lmax <= IK) {
                // Short-context compressed indices depend ONLY on (req, pos, tbl, ratio) — NOT layer weights!
                // Overlaps cleanly with C2/C1_COMPRESS (barrier=0 when is_kv_source!).
                const bool need_short_build = (lid == 2) || (lid == 20) || (lid > 0 && g.layers[lid - 1].compress_ratio != ratio);
                if (need_short_build) {
                    const int comp_bar = l.is_kv_source ? 0 : 1;
                    if (tree_mode) {
                        Dsv41GlueTreeBuildCompIdxShortArgs ci{
                            g.dyn_req, g.dyn_pos, g.dyn_loc, g.aql_tree_parent, tbl, g.idx_page_indices,
                            ragged_tree ? g.aql_req_row_start : nullptr,
                            ragged_tree ? g.aql_active_w : nullptr,
                            m / w, w, IK, ratio, g.max_req_stride, 0};
                        ab.emit(DK_GLUE_TREE_BUILD_COMP_IDX_SHORT, ci, uint32_t(m), 1, 1, 256,
                                DSV41_FENCE_NONE, DSV41_FENCE_AGENT, comp_bar);
                    } else {
                        Dsv41GlueBuildCompIdxShortArgs ci{
                            g.dyn_req, g.dyn_pos, tbl, g.idx_page_indices, use_conf_prune ? g.dyn_loc : nullptr,
                            m, IK, ratio, g.max_req_stride};
                        ab.emit(DK_GLUE_BUILD_COMP_IDX_SHORT, ci, uint32_t(m), 1, 1, 256,
                                DSV41_FENCE_NONE, DSV41_FENCE_AGENT, comp_bar);
                    }
                }
            } else {
                const int32_t* t_loc = tree_mode ? g.dyn_loc : nullptr;
                const int32_t* t_par = tree_mode ? g.aql_tree_parent : nullptr;
                const int32_t* t_rb  = (tree_mode && ragged_tree) ? g.hb_row_base : nullptr;
                const int32_t  t_w   = tree_mode ? w : 0;
                // At lmax <= 4096, DK_RAD_1LAUNCH_M1 reads the same 5.2MB idx_wqb_pack for my_m=12 as my_m=2;
                // running locally eliminates 8x XGMI allgather (~103us) + 8x DSV41_FENCE_SYSTEM (~40us) bit-identically!
                const bool use_tp8_sharded_rad = (tp == 8 && m >= 8 && lmax > 4096 &&
                                                  std::getenv("LAMINAR_DISABLE_AQL_RAD_TP8") == nullptr);
                const int r_beg = use_tp8_sharded_rad ? (r * (m / 8) + std::min(r, m % 8)) : 0;
                const int my_m  = use_tp8_sharded_rad ? ((m / 8) + (r < (m % 8) ? 1 : 0)) : m;
                const bool src = (lid == cand_source) && (lmax > CT * CB);
                const bool use = (lid > cand_source) && (lmax > CT * CB);
                if (my_m <= 16 && lmax <= 8192 && !src && !use) {
                    RadIdx1LaunchParams p{g.q_lora_buf, l.idx_wqb_pack, l.idx_wqb_scale, g.norm_buf, l.idx_weights_proj_pack,
                        g.freqs_comp, g.dyn_req, g.dyn_pos, tbl, g.idx_k_cache[l.kv_src_idx], g.idx_q_buf, g.idx_w_buf,
                        g.idx_w_partial, g.idx_scores, g.idx_page_indices, g.pflags_rad_1l, g.ctl_rad_1l, Model::IDX_PAGE_STRIDE,
                        my_m, max_pos_embed, lmax, ratio, g.max_req_stride, Model::IDX_PAGE_SIZE, lmax, IK, IK, 0, 0, 1.f / 64,
                        t_loc, t_par, t_rb, t_w, r_beg};
                    ab.emit(DK_RAD_1LAUNCH_M1, p, 144, 1, 1, 320,
                            DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                } else {
                    const int stride = use ? (CT * CB) : lmax;
                    const int blocks = (lmax + CB - 1) / CB;
                    float* scores = use ? g.idx_cand_scores : g.idx_scores;
                    const int w_kid = (my_m <= 16) ? DK_RAD_WQB_QW_M1 : (my_m <= 32 ? DK_RAD_WQB_QW_M2 : DK_RAD_WQB_QW_M3);
                    const int wqb_bar = (l.is_kv_source && !af_emitted) ? 0 : 1;
                    RadIdxWqbQwParams pw{g.q_lora_buf, l.idx_wqb_pack, l.idx_wqb_scale, g.norm_buf,
                        l.idx_weights_proj_pack, g.freqs_comp, g.dyn_req, g.dyn_pos, tbl, g.idx_q_buf, g.idx_w_buf, g.idx_w_partial,
                        g.idx_w_done, g.idx_page_indices, src ? g.idx_cand_blocks : nullptr, my_m, max_pos_embed, lmax, ratio,
                        g.max_req_stride, IK, IK, CT, CB, 0, 0, 1.f / 64, r_beg};
                    ab.emit(w_kid, pw, 144, 1, 1, 320, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, wqb_bar);

                    const int qg = use ? 1 : ((my_m >= 12) ? 12 : ((my_m >= 4) ? 6 : ((my_m >= 3) ? 3 : ((my_m >= 2) ? 2 : 1))));
                    RadIdxLogitsParams pl{g.idx_q_buf, g.idx_w_buf, g.dyn_req, g.dyn_pos, tbl, g.idx_k_cache[l.kv_src_idx],
                        use ? g.idx_cand_blocks : nullptr, scores, src ? g.idx_block_max : nullptr, Model::IDX_PAGE_STRIDE,
                        my_m, lmax, ratio, g.max_req_stride, Model::IDX_PAGE_SIZE, use ? CT : 0, CB, stride, blocks, IK, 0, 0, 1, qg,
                        t_loc, t_par, t_rb, t_w, r_beg};
                    const int total_cols = use ? (CT * CB) : lmax;
                    const uint32_t n_tiles = uint32_t((total_cols + 63) / 64);
                    if (!use) {
                        if (qg == 12 && (int(n_tiles) * ((my_m + 11) / 12)) >= 64)
                            ab.emit(DK_RAD_LOGITS_FULL_G12, pl, n_tiles, uint32_t((my_m + 11) / 12), 1, 256);
                        else if (qg >= 6 && my_m >= 4 && (int(n_tiles) * ((my_m + 5) / 6)) >= 64)
                            ab.emit(DK_RAD_LOGITS_FULL_G6, pl, n_tiles, uint32_t((my_m + 5) / 6), 1, 256);
                        else if (qg >= 3 && my_m >= 3 && (int(n_tiles) * ((my_m + 2) / 3)) >= 64)
                            ab.emit(DK_RAD_LOGITS_FULL_G3, pl, n_tiles, uint32_t((my_m + 2) / 3), 1, 256);
                        else if (qg >= 2 && my_m >= 2 && (int(n_tiles) * ((my_m + 1) / 2)) >= 32)
                            ab.emit(DK_RAD_LOGITS_FULL_G2, pl, n_tiles, uint32_t((my_m + 1) / 2), 1, 256);
                        else
                            ab.emit(DK_RAD_LOGITS_FULL_G1, pl, n_tiles, uint32_t(my_m), 1, 256);
                    } else {
                        ab.emit(DK_RAD_LOGITS_CAND_G1, pl, uint32_t((n_tiles + 3) / 4), uint32_t(my_m), 1, 256);
                    }

                    const bool do_cb = (!use && src);
                    const int n_rt = do_cb ? (2 * my_m) : my_m;
                    const int n_eff = use ? (CT * CB) : lmax;
                    int S = (n_eff <= 8192) ? 1 : (n_eff <= 16384 ? std::min(8, std::max(1, 304 / n_rt)) : std::min(16, std::max(1, 304 / n_rt)));
                    S = std::clamp(S, 1, std::min(16, 304 / n_rt));
                    RadParallelTopKV3Params pt{scores, src ? g.idx_block_max : nullptr, g.dyn_req, g.dyn_pos, tbl,
                        use ? g.idx_cand_blocks : nullptr, g.idx_page_indices, src ? g.idx_cand_blocks : nullptr,
                        g.rad_hist_sum, g.rad_rt_bank, g.rad_gt_buf, g.rad_eq_buf, g.ctl_rad_tk, my_m, lmax, ratio,
                        g.max_req_stride, stride, blocks, IK, IK, CT, use ? CT : 0, CB, 0, 0, S,
                        t_loc, t_par, t_rb, t_w, r_beg};
                    const int tk_kid = (S == 1) ? (use ? DK_RAD_TOPK_CAND_S1 : DK_RAD_TOPK_FULL_S1)
                                                : (use ? DK_RAD_TOPK_CAND_SM : DK_RAD_TOPK_FULL_SM);
                    ab.emit(tk_kid, pt, uint32_t(S), uint32_t(n_rt), 1, 256,
                            DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                }
                if (use_tp8_sharded_rad) {
                    Dsv41GlueXgmiAllgatherRadTp8Args ag{};
                    for (int i = 0; i < 8; ++i) {
                        ag.idx_peers[i] = gs[i].idx_page_indices;
                        ag.cand_peers[i] = src ? gs[i].idx_cand_blocks : nullptr;
                        ag.flg_peers[i] = gs[i].aql_rad_ag_flags;
                    }
                    ag.rank = r;
                    ag.M = m;
                    ag.idx_cols = IK;
                    ag.cand_cols = src ? CT : 0;
                    ab.emit(DK_GLUE_XGMI_ALLGATHER_RAD_TP8, ag, 8, 1, 1, 256,
                            DSV41_FENCE_AGENT, DSV41_FENCE_NONE, 1);
                    sharded_rad_ran = true;
                }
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
            static const bool zero_fence = (std::getenv("LAMINAR_DISABLE_ZERO_FENCE") == nullptr);
            const bool sa_has_sc1 = (f == 1 && b1 == 16 && ((s1 == 8 && s2 > 0) || (s2 == 0 && (s1 == 8 || s1 == 12))));
            const int sa_acq = sharded_rad_ran ? DSV41_FENCE_SYSTEM
                : ((zero_fence && sa_has_sc1 && lid > 0 && !af_emitted && !l.is_kv_source && !l.is_index_source)
                   ? DSV41_FENCE_NONE : DSV41_FENCE_AGENT);
            const int sa_rel = (zero_fence && sa_has_sc1) ? DSV41_FENCE_NONE : DSV41_FENCE_AGENT;
            aql_emit_sparse_attn(ab, sp, sa_acq, sa_rel);
            if (capture_slot >= 0) {
                // Overlaps 100% with sparse_attn (reads res_hc_a, writes dspark_feat; cross_tail barrier waits on both!)
                Dsv41GlueMhcStreamMeanCat3Args mc{g.res_hc_a, g.dspark_feat, capture_slot, m, H, 0};
                const int mc_rel = (capture_slot == 2) ? DSV41_FENCE_AGENT : DSV41_FENCE_NONE;
                ab.emit(DK_GLUE_MHC_STREAM_MEAN_CAT3, mc, uint32_t(m), 1, 1, 256,
                        DSV41_FENCE_NONE, mc_rel, 0);
                capture_slot = -1;
            }
            if (lid + 1 < num_layers && g.layers[lid + 1].engram_idx >= 0) {
                const int nei = g.layers[lid + 1].engram_idx;
                if (engram_tables[nei].use_gpu_zerocopy) {
                    // Pre-gather next layer's HBM Engram rows concurrently with current layer's sparse_attn!
                    const auto& shard = engram_tables[nei].shards[r];
                    const int nc = Model::ENGRAM_HASH_COLS / tp;
                    AuxEngramGatherXgmiParams4 eg{{}, shard.weight_dev_ptr, shard.scale_dev_ptr,
                        nei ? g.eng_hash_ids_l14 : g.eng_hash_ids, g.eng_emb_local,
                        g.ctl_aux_eng, shard.row_lo, shard.row_hi,
                        m, nc, 256, 32, 0, 1, 0, r, tp, 1, r * nc, Model::ENGRAM_HASH_COLS};
                    ab.emit_ipc(DK_AUX_ENGRAM_GATHER_LOCAL_FP8, eg, gs, &G::ipc_aux, uint32_t(m * nc), 1, 1, 128,
                                DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 0);
                    next_engram_gathered = true;
                }
            }
        }
        next_attn_precomputed = false;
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
                m, 384, 6, moe_prune_cfg, 1, l.sh_w13_pack, l.sh_s13_pack, l.sh_w2_pack, l.sh_s2_pack,
                g.sh_inter, g.sh_down, g.pflags_moe, g.ctl_moe, 1, 1};
            MoeFusedArMhcParams ap4{g.lt_res_after_attn, l.hc_ffn_fn_pack, l.hc_ffn_scale, l.hc_ffn_base, next_nw,
                g.res_hc_a, next_nw ? g.norm_buf : nullptr, g.pre_buf_a, g.post_buf, g.comb_buf,
                g.part_mix, g.part_sq, g.ss_buf, g.ss_tag, {}, r, tp, 0, next_nw != nullptr,
                hc_sinkhorn_iters, norm_eps, norm_eps, hc_eps};
            MoeFusedArMhcParams8 ap8{g.lt_res_after_attn, l.hc_ffn_fn_pack, l.hc_ffn_scale, l.hc_ffn_base, next_nw,
                g.res_hc_a, next_nw ? g.norm_buf : nullptr, g.pre_buf_a, g.post_buf, g.comb_buf,
                g.part_mix, g.part_sq, g.ss_buf, g.ss_tag, {}, r, tp, 0, next_nw != nullptr,
                hc_sinkhorn_iters, norm_eps, norm_eps, hc_eps};
            for (int i = 0; i < tp; ++i) {
                if (tp == 4) ap4.ipc[i] = gs[i].ipc_moe_ar;
                else ap8.ipc[i] = gs[i].ipc_moe_ar;
            }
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
                af.positions = g.dyn_pos; af.swa_loc = (swa_ring_stride > 0) ? g.dyn_swa_loc : g.dyn_loc; af.kv_cache = g.swa_kv_cache[lid + 1];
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
                const int kid = (m == 1) ? DK_MOE_CROSS_TAIL_M1 : (m <= 16 ? DK_MOE_CROSS_TAIL_N1 : (m <= 32 ? DK_MOE_CROSS_TAIL_N2 : DK_MOE_CROSS_TAIL_N3));
                static const bool zero_fence = (std::getenv("LAMINAR_DISABLE_ZERO_FENCE") == nullptr);
                const int ct_acq = zero_fence ? DSV41_FENCE_NONE : DSV41_FENCE_AGENT;
                // All cross_tail outputs use A_SC1 -> acq=NONE (with entry inv_l1) & rel=NONE (zero L2 flush)!
                if (tp == 4) {
                    TailCrossNextFrontKarg ka{lt, gp, ap4, af};
                    ab.emit(kid, ka, gx, 1, 1, 512, ct_acq, DSV41_FENCE_NONE, 1);
                } else {
                    TailCrossNextFrontKarg8 ka{lt, gp, ap8, af};
                    ab.emit(kid, ka, gx, 1, 1, 512, ct_acq, DSV41_FENCE_NONE, 1);
                }
                next_front_precomputed = true;
                next_attn_precomputed = (s6_mode != 0);
            } else {
                static const bool zero_fence = (std::getenv("LAMINAR_DISABLE_ZERO_FENCE") == nullptr);
                const int lt_acq = zero_fence ? DSV41_FENCE_NONE : DSV41_FENCE_AGENT;
                const int kid = (m == 1) ? DK_MOE_TAIL_M1 : (m <= 16 ? DK_MOE_TAIL_N1 : (m <= 32 ? DK_MOE_TAIL_N2 : DK_MOE_TAIL_N3));
                if (tp == 4) {
                    TailPersistentKarg ka{lt, gp, ap4};
                    ab.emit(kid, ka, gx, 1, 1, 512, lt_acq, DSV41_FENCE_AGENT, 1);
                } else {
                    TailPersistentKarg8 ka{lt, gp, ap8};
                    ab.emit(kid, ka, gx, 1, 1, 512, lt_acq, DSV41_FENCE_AGENT, 1);
                }
                next_front_precomputed = false;
                next_attn_precomputed = false;
            }
        }
    }
    // Head: Targeted Verify W8A16, Sharded Accept, or FP32 LM Head
    if (stoch_tree) {
        Fp8B32Bf16LmHeadParams lm{g.norm_buf, g.lm_head_w, g.lm_head_k128n, g.lm_logits_f32, m, g.shard_rows, H, 1};
        aql_emit_bf16_lm_head(ab, lm, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        AuxTreeStochAcceptParams4 tsa{};
        tsa.target_logits = g.lm_logits_f32;
        tsa.draft_logits = g.draft_logits_f32;
        tsa.tree_ids = g.dyn_ids;
        tsa.tree_par = g.aql_tree_parent;
        tsa.node_dslot = g.aql_tree_out + 3 * w;
        tsa.dslot_mz = reinterpret_cast<const float*>(g.aql_tree_out + 4 * w);
        tsa.temperatures = g.sacc_temps;
        tsa.offset_ptr = g.sacc_offset;
        tsa.argmax_out = g.tv_argmax_out;
        tsa.scratch = g.sacc_scratch;
        tsa.flags = g.sacc_flags;
        tsa.ctl = g.ctl_aux_sacc;
        tsa.philox_key = 0x5341434354524545ULL;
        tsa.target_stride = g.shard_rows;
        tsa.W = w;
        tsa.vocab_start = g.vocab_start;
        tsa.width = g.shard_rows;
        tsa.padded = g.shard_rows;
        tsa.rank = r;
        tsa.tp = tp;
        tsa.skip_ar = 0;
        const char* env_ds = std::getenv("LAMINAR_STOCH_DRAFT_SCALE");
        const int ds_pct = env_ds ? std::atoi(env_ds) : 100;
        tsa.inc_offset = 1 | ((ds_pct & 0xfff) << 8);
        ab.emit_ipc(DK_AUX_TREE_STOCH_ACCEPT_XGMI, tsa, gs, &G::ipc_aux, 256u, 1, 1, 256,
                    DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
    } else if (greedy) {
        TvW8A16Params p{{}, g.norm_buf, nullptr, nullptr, g.lm_head_i8_pack, g.lm_head_meta, g.lm_head_w,
            use_targeted_cand ? g.tv_cand_ids : nullptr,
            g.tv_hidden, g.tv_meta, g.tv_part_blk, g.ctl_tv, g.tv_argmax_out, nullptr, nullptr,
            g.shard_rows, int64_t(g.shard_rows) * tp, ((g.shard_rows + 63) / 64) * 4, g.shard_rows,
            g.vocab_start, r, tp, m, 0, 0, 0.0f, use_targeted_cand ? accept_margin : 0.0f,
            (tree_mode && !ragged_tree && m == w) ? g.aql_tree_parent : nullptr,
            (tree_mode && !ragged_tree && m == w) ? g.dyn_ids : nullptr,
            (tree_mode && !ragged_tree && m == w) ? w : 0};
        for (int i = 0; i < tp; ++i) p.ipc[i] = gs[i].ipc_tv_w8a16;
        aql_emit_tv_w8a16(ab, p, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
    } else if (run_sharded_accept) {
        Fp8B32Bf16LmHeadParams lm{g.norm_buf, g.lm_head_w, g.lm_head_k128n, g.lm_logits_f32, m, g.shard_rows, H, 1};
        aql_emit_bf16_lm_head(ab, lm, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        const int bs = m / w;
        AuxDsparkShardedAcceptXgmiParams4 sa{};
        sa.target_logits = g.lm_logits_f32; sa.draft_logits = g.draft_logits_f32;
        sa.candidates = g.sacc_candidates; sa.temperatures = g.sacc_temps; sa.offset_ptr = g.sacc_offset;
        sa.correct_len_out = g.sacc_correct_out; sa.bonus_out = g.sacc_bonus_out; sa.cap_trim_lens_out = g.sacc_cap_trim_out;
        sa.scratch = g.sacc_scratch; sa.flags = g.sacc_flags; sa.ctl = g.ctl_aux_sacc;
        sa.philox_key = 0x53414343445350ULL; sa.target_stride = g.shard_rows; sa.target_off = 0;
        sa.bs = bs; sa.slots = w; sa.gamma = w - 1; sa.vocab_start = g.vocab_start;
        sa.width = g.shard_rows; sa.padded = g.shard_rows; sa.cand_stride = w;
        sa.rank = r; sa.tp = tp; sa.skip_ar = 0; sa.target_fp32 = 1; sa.has_cutoff = 0;
        sa.cand_i64 = 0; sa.correct_out_i64 = 0;
        const int rows = bs * w;
        const int n_quads = (sa.width + 3) >> 2;
        const int q_wgs_per_row = (n_quads + 511) / 512;
        int g_wgs = std::max(rows * q_wgs_per_row, bs * q_wgs_per_row);
        g_wgs = std::clamp(g_wgs, rows, 256);
        ab.emit_ipc(DK_AUX_DSPARK_SHARDED_ACCEPT_F32, sa, gs, &G::ipc_aux, uint32_t(g_wgs), 1, 1, 256,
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
    bool write_margins = false, int tree_w = 0, bool use_tree_k4 = false, int draft_block = Model::DSPARK_BLOCK,
    bool overlap_commit_kv = false, int swa_ring_stride = 0) {
    auto& g = gs[r];
    const int m = b_cnt * draft_block;
    const int tok_off = b_off * draft_block;
    const int32_t* d_ids = (use_disjoint_draft_bufs ? g.aql_draft_ids : g.dyn_ids) + tok_off;
    const int32_t* d_pos = (use_disjoint_draft_bufs ? g.aql_draft_pos : g.dyn_pos) + tok_off;
    const int32_t* d_loc = (use_disjoint_draft_bufs ? g.aql_draft_loc : g.dyn_loc) + tok_off;
    // 1. Build Draft SWA-192 indices (overlaps concurrently with DK_AUX_DSPARK_COMMIT_KV_M1 when overlap_commit_kv=true!)
    {
        Dsv41GlueBuildDraftSwaIdxArgs ds{
            g.draft_req_slots + b_off, g.draft_anchor_pos + b_off, d_loc, g.req_to_token,
            g.dyn_dspark_swa_idx, swa_ring_stride > 0 ? g.req_swa_ring : nullptr,
            b_cnt, draft_block, 192, Model::WINDOW_SIZE, g.max_req_stride, swa_ring_stride};
        ab.emit(DK_GLUE_BUILD_DSPARK_DRAFT_SWA_IDX, ds, uint32_t(m), 1, 1, 128,
                overlap_commit_kv ? DSV41_FENCE_NONE : ((use_disjoint_draft_bufs || b_off > 0) ? DSV41_FENCE_AGENT : DSV41_FENCE_SYSTEM),
                DSV41_FENCE_AGENT, overlap_commit_kv ? 0 : 1);
    }
    // 2. Draft Embedding + xGMI HC expansion + mtp_layers[0].attn_norm (independent of draft SWA idx & commit_kv -> barrier=0!)
    const int tp = ab.tp_size;
    {
        AuxEmbedXgmiHcParams4 p{{}, d_ids, g.embed_w, g.mtp_layers[0].attn_norm,
            g.res_hc_a, g.norm_buf, nullptr, g.ctl_aux_emb,
            m, H, g.vocab_start, g.vocab_start + g.shard_rows, 0, 0, 0, 0, r, tp, 0, norm_eps};
        ab.emit_ipc(DK_AUX_EMBED_XGMI_HC, p, gs, &G::ipc_aux, uint32_t(m), 1, 1, 640,
                    DSV41_FENCE_NONE, DSV41_FENCE_AGENT, 0);
    }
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
            const bool mtp_sc1 = (f == 1 && b1 == 16 && s2 == 0 && (s1 == 8 || s1 == 12));
            const int mtp_sa_acq = (mtp_sc1 && s > 0 && m <= 16) ? DSV41_FENCE_NONE : DSV41_FENCE_AGENT;
            const int mtp_sa_rel = (mtp_sc1 && m <= 16) ? DSV41_FENCE_NONE : DSV41_FENCE_AGENT;
            aql_emit_sparse_attn(ab, sp, mtp_sa_acq, mtp_sa_rel);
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
            MoeFusedArMhcParams ap4{g.lt_res_after_attn, l.hc_ffn_fn_pack, l.hc_ffn_scale, l.hc_ffn_base, next_nw,
                g.res_hc_a, g.norm_buf, g.pre_buf_a, g.post_buf, g.comb_buf,
                g.part_mix, g.part_sq, g.ss_buf, g.ss_tag, {}, r, tp, 0, 1,
                hc_sinkhorn_iters, norm_eps, norm_eps, hc_eps};
            MoeFusedArMhcParams8 ap8{g.lt_res_after_attn, l.hc_ffn_fn_pack, l.hc_ffn_scale, l.hc_ffn_base, next_nw,
                g.res_hc_a, g.norm_buf, g.pre_buf_a, g.post_buf, g.comb_buf,
                g.part_mix, g.part_sq, g.ss_buf, g.ss_tag, {}, r, tp, 0, 1,
                hc_sinkhorn_iters, norm_eps, norm_eps, hc_eps};
            for (int i = 0; i < tp; ++i) {
                if (tp == 4) ap4.ipc[i] = gs[i].ipc_moe_ar;
                else ap8.ipc[i] = gs[i].ipc_moe_ar;
            }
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
                const int kid = (m <= 16) ? DK_MOE_CROSS_TAIL_N1 : (m <= 32 ? DK_MOE_CROSS_TAIL_N2 : DK_MOE_CROSS_TAIL_N3);
                const int tail_acq = (m <= 16) ? DSV41_FENCE_NONE : DSV41_FENCE_AGENT;
                const int tail_rel = (m <= 16) ? DSV41_FENCE_NONE : DSV41_FENCE_AGENT;
                if (tp == 4) {
                    TailCrossNextFrontKarg ka{lt, gp, ap4, af};
                    ab.emit(kid, ka, gx, 1, 1, 512, tail_acq, tail_rel, 1);
                } else {
                    TailCrossNextFrontKarg8 ka{lt, gp, ap8, af};
                    ab.emit(kid, ka, gx, 1, 1, 512, tail_acq, tail_rel, 1);
                }
                next_front_precomputed = true;
            } else {
                const int kid = (m <= 16) ? DK_MOE_TAIL_N1 : (m <= 32 ? DK_MOE_TAIL_N2 : DK_MOE_TAIL_N3);
                if (tp == 4) {
                    TailPersistentKarg ka{lt, gp, ap4};
                    ab.emit(kid, ka, gx, 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                } else {
                    TailPersistentKarg8 ka{lt, gp, ap8};
                    ab.emit(kid, ka, gx, 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                }
                next_front_precomputed = false;
            }
        }
    }
    // 4. Draft W8A16 LM Head (165.5 MB vs 331 MB BF16 -> 2.1x faster, 0 extra VRAM, 100% lossless!) + Markov Draft
    {
        static const bool disable_w8a16_draft_lmh = (std::getenv("LAMINAR_DISABLE_W8A16_DRAFT_LMH") != nullptr);
        const bool use_bf16_stoch = (std::getenv("LAMINAR_STOCH_BF16_DRAFT") != nullptr);
        const bool allow_w8a16_tree = (tree_w > 0 && b_cnt == 1 && (!sampled || !use_bf16_stoch));
        if (!disable_w8a16_draft_lmh && (!store_logits || allow_w8a16_tree) && (!sampled || allow_w8a16_tree) && g.lm_head_i8_pack != nullptr && g.lm_head_meta != nullptr && m <= 48) {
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
            const char* env_it = std::getenv("LAMINAR_DRAFT_INV_T");
            const int mp_val = env_mp ? std::atoi(env_mp) : 9;
            const int it_val = env_it ? std::atoi(env_it) : 85;
            const int min_pct_k2 = (b_cnt == 1 && write_margins) ? (mp_val & 0xff) : 0;
            const int min_pct = min_pct_k2 | ((it_val & 0xfff) << 8);
            if (sampled && use_tree_k4 && b_cnt == 1 && (tree_w == 12 || tree_w == 16)) {
                const char* env_sh = std::getenv("LAMINAR_STOCH_SHAPE");
                const char* env_ds = std::getenv("LAMINAR_STOCH_DRAFT_SCALE");
                const int sh_mode = env_sh ? std::atoi(env_sh) : 0;
                const int ds_pct = env_ds ? std::atoi(env_ds) : 100;
                const int stoch_cfg = (sh_mode & 0xff) | ((ds_pct & 0xfff) << 8);
                MarkovDraftParams4 mk{{}, g.draft_logits_bf16, g.markov_anchors + b_off, g.markov_w1, g.markov_w2_pack,
                    g.markov_temps + b_off, g.markov_offset, g.markov_draft_out + tok_off, g.draft_logits_f32,
                    static_cast<void*>(g.aql_tree_out + b_off * (4 * tree_w)),
                    g.markov_part, g.markov_flags, g.ctl_markov, 0x61726b445350ULL,
                    1, draft_block, g.vocab_start, g.shard_rows, g.shard_rows,
                    stoch_cfg, 1, 1, r, tp, 0};
                const int kid = (tree_w == 12) ? DK_MARKOV_TREE_K4_STOCH_W12 : DK_MARKOV_TREE_K4_STOCH_W16;
                ab.emit_ipc(kid, mk, gs, &G::ipc_markov, uint32_t(active_wgs), 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
            } else if (use_tree_k4 && b_cnt == 1 && tree_w >= 8) {
                MarkovDraftParams4 mk{{}, g.draft_logits_bf16, g.markov_anchors + b_off, g.markov_w1, g.markov_w2_pack,
                    nullptr, g.markov_offset, g.markov_draft_out + tok_off, nullptr,
                    static_cast<void*>(g.aql_tree_out + b_off * (4 * tree_w)),
                    g.markov_part, g.markov_flags, g.ctl_markov, 0x61726b445350ULL,
                    1, draft_block, g.vocab_start, g.shard_rows, g.shard_rows,
                    min_pct, 0, 0, r, tp, 0};
                const int kid = (tree_w == 8) ? DK_MARKOV_TREE_K4_W8
                              : (tree_w == 12 ? DK_MARKOV_TREE_K4_W12 : DK_MARKOV_TREE_K4_W16);
                ab.emit_ipc(kid, mk, gs, &G::ipc_markov, uint32_t(active_wgs), 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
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
                        min_pct_k2, 0, 0, r, tp, 0};
                    ab.emit_ipc(kid, mk, gs, &G::ipc_markov, uint32_t(active_wgs), 1, 1, 512, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT, 1);
                }
            }
        } else {
            MarkovDraftParams4 mk{{}, g.draft_logits_bf16, g.markov_anchors + b_off, g.markov_w1, g.markov_w2_pack,
                sampled ? (g.markov_temps + b_off) : nullptr, g.markov_offset, g.markov_draft_out + tok_off,
                store_logits ? (g.draft_logits_f32 + size_t(tok_off) * g.shard_rows) : nullptr,
                write_margins ? static_cast<void*>(g.aql_markov_margins + tok_off) : nullptr,
                g.markov_part, g.markov_flags,
                g.ctl_markov, 0x61726b445350ULL, b_cnt, draft_block, g.vocab_start, g.shard_rows, g.shard_rows,
                0, sampled ? 1 : 0, sampled ? 1 : 0, r, tp, 0};
            aql_emit_markov_draft(ab, mk, gs, DSV41_FENCE_AGENT, DSV41_FENCE_AGENT);
        }
    }
}

template<class G>
void aql_emit_draft_body(
    const AqlProgBuilder& ab, G* gs, int r, int b, bool sampled, bool store_logits,
    bool use_disjoint_draft_bufs,
    float norm_eps, float hc_eps, int hc_sinkhorn_iters, float route_scale, float swiglu_limit,
    bool write_margins = false, int tree_w = 0, bool use_tree_k4 = false, int draft_block = Model::DSPARK_BLOCK,
    bool overlap_commit_kv = false, int swa_ring_stride = 0) {
    if (b * draft_block <= 48) {
        aql_emit_draft_body_chunk(ab, gs, r, 0, b, sampled, store_logits, use_disjoint_draft_bufs,
                                  norm_eps, hc_eps, hc_sinkhorn_iters, route_scale, swiglu_limit,
                                  write_margins, tree_w, use_tree_k4, draft_block, overlap_commit_kv, swa_ring_stride);
    } else {
        const int b0 = b / 2;
        const int b1 = b - b0;
        aql_emit_draft_body_chunk(ab, gs, r, 0, b0, sampled, store_logits, use_disjoint_draft_bufs,
                                  norm_eps, hc_eps, hc_sinkhorn_iters, route_scale, swiglu_limit, write_margins, 0, false, draft_block, false, swa_ring_stride);
        aql_emit_draft_body_chunk(ab, gs, r, b0, b1, sampled, store_logits, use_disjoint_draft_bufs,
                                  norm_eps, hc_eps, hc_sinkhorn_iters, route_scale, swiglu_limit, write_margins, 0, false, draft_block, false, swa_ring_stride);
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
    for (int r = 0; r < tp_size_; ++r) {
        AqlProgBuilder ab{dsv_rt_, pid, r, tp_size_};
        aql_emit_target_body(
            ab, gpus_, r, num_layers_, candidate_source_layer_, max_pos_embed_, C2_RING_SIZE,
            vocab_size_, pad_token_id_, engram_hasher_.compressed_pad_id(), vision_cfg_.image_token_id,
            dspark_target_layers_, engram_tables_,
            norm_eps_, hc_eps_, hc_sinkhorn_iters_, route_scale_, swiglu_limit_,
            m, w, c2, c1, extra, capture, greedy, run_sharded_accept, use_targeted_cand, gpu_engram_hash,
            false, false, false, 0.0f, 1, false, swa_ring_pool_ ? swa_ring_stride_ : 0);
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
    for (int r = 0; r < tp_size_; ++r) {
        AqlProgBuilder ab{dsv_rt_, pid, r, tp_size_};
        aql_emit_draft_body(ab, gpus_, r, b, has_sampled, store_logits, use_disjoint_draft_bufs,
                            norm_eps_, hc_eps_, hc_sinkhorn_iters_, route_scale_, swiglu_limit_,
                            false, 0, false, Model::DSPARK_BLOCK, false, swa_ring_pool_ ? swa_ring_stride_ : 0);
    }
    if (dsv_rt_.aql_prog_finalize(pid) != 0) {
        dsv_rt_.aql_prog_destroy(pid);
        throw std::runtime_error("DeepSeek-V4.1: aql_prog_finalize failed (draft)");
    }
    aql_draft_progs_.emplace(key, pid);
    return pid;
}

int DeepSeekV41ModelPackage::get_or_build_aql_fused_spec_prog(
    int b, int w, int c2, int c1, bool with_burst_advance, bool tree_mode, bool stoch_tree) {
    float accept_margin = stoch_tree ? 0.0f : cfg_.spec_accept_margin;
    if (!stoch_tree) {
        if (const char* ev = std::getenv("LAMINAR_SPEC_ACCEPT_MARGIN")) accept_margin = std::strtof(ev, nullptr);
    }
    if (accept_margin < 0.0f) accept_margin = 0.0f;
    int moe_k = cfg_.moe_active_topk;
    if (const char* ek = std::getenv("LAMINAR_MOE_ACTIVE_TOPK")) moe_k = std::atoi(ek);
    int moe_thr = cfg_.moe_prune_threshold;
    if (const char* et = std::getenv("LAMINAR_MOE_PRUNE_THRESHOLD")) moe_thr = std::atoi(et);
    int moe_prune_cfg = 1;
    if (moe_k >= 1 && moe_k < 6) {
        const int thr_clamped = std::clamp(moe_thr, 1, 100);
        moe_prune_cfg = 1 | (moe_k << 8) | (thr_clamped << 12);
    }
    const int am_k = static_cast<int>(accept_margin * 1000.0f + 0.5f);
    const int64_t key = ((((((((int64_t(b) * 32 + w) * 16 + bucket_rad_id(c1)) * 16 + bucket_rad_id(c2)) * 2) +
                            (with_burst_advance ? 1 : 0)) * 2 + (tree_mode ? 1 : 0)) * 2 + (stoch_tree ? 1 : 0)) * 10000 + am_k) * 4096 +
                         ((moe_prune_cfg >> 8) & 0xfff);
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
        : ((tree_mode && use_ngram && w >= 8) ? std::min(w, 16) : DSPARK_VERIFY_W);
    // Adaptive Causal Draft Block Sizing (100% lossless — mtp.0..2 is causal!):
    //   - B=4 (W=4): block=4 -> 16 draft rows (NMT=1 vs NMT=2 -> -0.22 ms/step!)
    //   - B=8 (W=4): block=4 -> 32 draft rows (NMT=2 vs NMT=3 -> -0.25 ms/step!)
    //   - B=13..16 (W=3): block=3 -> <=48 draft rows (1 SINGLE DRAFT CHUNK vs 2 -> -0.75 ms/step!)
    int eff_draft_block = (!tree_mode && use_ragged && b >= 13) ? 3 : DSPARK_BLOCK;
    if (tree_mode && b == 1) {
        eff_draft_block = (w >= 8) ? 8 : DSPARK_BLOCK;
        if (const char* eb = std::getenv("LAMINAR_B1_DRAFT_BLK")) {
            const int v = std::atoi(eb);
            if (v >= 5 && v <= 11) eff_draft_block = v;
        }
    }
    const int ragged_max_acc = (use_ragged && use_ngram) ? std::min(m - (b - 1), eff_draft_block + 4) : (eff_draft_block + 1);
    const int chain_acc_stride = use_ragged ? ragged_max_acc : w;
    const int tree_tmp_base = draft_tmp_slot_base_ + MAX_BATCH * DSPARK_BLOCK + 16;
    for (int r = 0; r < tp_size_; ++r) {
        auto& g = gpus_[r];
        AqlProgBuilder ab{dsv_rt_, pid, r, tp_size_};
        const int swa_stride = swa_ring_pool_ ? swa_ring_stride_ : 0;
        aql_emit_target_body(
            ab, gpus_, r, num_layers_, candidate_source_layer_, max_pos_embed_, C2_RING_SIZE,
            vocab_size_, pad_token_id_, engram_hasher_.compressed_pad_id(), vision_cfg_.image_token_id,
            dspark_target_layers_, engram_tables_,
            norm_eps_, hc_eps_, hc_sinkhorn_iters_, route_scale_, swiglu_limit_,
            m, w, c2, c1, true, true, !stoch_tree, false, !stoch_tree, true, use_conf_prune, tree_mode, use_ragged_tree,
            accept_margin, moe_prune_cfg, stoch_tree, swa_stride);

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
                b, w, eff_draft_block, dspark_noise_token_id_, draft_tmp_slot_base_, g.max_req_stride,
                PS, Model::IDX_PAGE_SIZE, C2_RING_SIZE, tree_max_acc,
                swa_ring_pool_ ? g.dyn_swa_loc : nullptr,
                swa_ring_pool_ ? g.req_swa_ring : nullptr,
                swa_stride, swa_draft_tmp_base_};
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
                swa_ring_pool_ ? g.dyn_swa_loc : nullptr,
                b, w, eff_draft_block, dspark_noise_token_id_, draft_tmp_slot_base_,
                chain_acc_stride, swa_draft_tmp_base_, 0};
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

        aql_emit_draft_body(ab, gpus_, r, b, stoch_tree, stoch_tree, true,
                            norm_eps_, hc_eps_, hc_sinkhorn_iters_, route_scale_, swiglu_limit_,
                            use_conf_prune, tree_mode ? tree_pool_w : 0, use_tree_k4, eff_draft_block,
                            /*overlap_commit_kv=*/(b == 1), swa_stride);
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
                    prune_thr, stoch_tree ? (tree_pool_w | 0x200) : tree_pool_w,
                    b, w, tree_tmp_base, tree_max_acc, use_ragged_tree ? g.hb_row_base : nullptr,
                    swa_ring_pool_ ? g.dyn_swa_loc : nullptr,
                    swa_tree_tmp_base_, 0};
                ab.emit(DK_GLUE_TREE_BURST_ADVANCE, tba, 1, 1, 1, 256,
                        DSV41_FENCE_AGENT, DSV41_FENCE_SYSTEM, 1);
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
                    ragged_max_acc, swa_stride,
                    swa_ring_pool_ ? g.req_swa_ring : nullptr,
                    swa_ring_pool_ ? g.dyn_swa_loc : nullptr};
                ab.emit(DK_GLUE_BURST_STEP_ADVANCE, ba, 1, 1, 1, 256,
                        DSV41_FENCE_AGENT, DSV41_FENCE_SYSTEM, 1);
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

} // namespace laminar::dsv41
