// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/mimo_v2/mimo_runtime.hpp"

#include <dlfcn.h>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace laminar::mimo {

namespace {

void* must_dlopen(const std::string& path) {
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        throw std::runtime_error("dlopen(" + path + ") failed: " + std::string(dlerror()));
    }
    return h;
}

template <typename Fn>
void must_dlsym(void* h, const char* sym, Fn& out) {
    void* p = dlsym(h, sym);
    if (!p) {
        throw std::runtime_error(std::string("dlsym(") + sym + ") failed: " + std::string(dlerror()));
    }
    out = reinterpret_cast<Fn>(p);
}

struct FmhaP2 { uint32_t _p0, _p1; };
struct FmhaP3 { uint32_t _p0, _p1, _p2; };
struct __attribute__((packed)) FmhaV3GroupArgs {
    void* ptr_o; FmhaP2 _p0;
    const void* ptr_q; FmhaP2 _p1;
    const void* ptr_k; FmhaP2 _p2;
    const void* ptr_v; FmhaP2 _p3;
    void* ptr_lse; FmhaP2 _p4;
    float scalar; FmhaP3 _p5;
    uint32_t s_seq_len; FmhaP3 _p6;
    uint32_t s_Seqs; FmhaP3 _p7;
    uint32_t s_Ts; FmhaP3 _p8;
    uint32_t s_Hs; FmhaP3 _p9;
    uint32_t s_Bs; FmhaP3 _p10;
    uint32_t s_gqa; FmhaP3 _p11;
    uint32_t s_k_Seqs; FmhaP3 _p12;
    uint32_t s_k_Hs; FmhaP3 _p13;
    uint32_t s_k_Bs; FmhaP3 _p14;
    uint32_t s_opt; FmhaP3 _p15;
    uint32_t s_lse; FmhaP3 _p16;
    uint32_t s_kv_seq_len; FmhaP3 _p17;
    uint32_t s_qk_head_dim; FmhaP3 _p18;
    uint32_t s_v_head_dim; FmhaP3 _p19;
    uint32_t s_q_head_num; FmhaP3 _p20;
    uint32_t s_v_Seqs; FmhaP3 _p21;
    uint32_t s_v_Hs; FmhaP3 _p22;
    uint32_t s_v_Bs; FmhaP3 _p23;
    uint32_t s_o_Seqs; FmhaP3 _p24;
    uint32_t s_o_Hs; FmhaP3 _p25;
    uint32_t s_o_Bs; FmhaP3 _p26;
    const void* ptr_qseq; FmhaP2 _p27;
    const void* ptr_kseq; FmhaP2 _p28;
    uint32_t s_lse_Hs; FmhaP3 _p29;
    const void* ptr_qseq_padding; FmhaP2 _p30;
    const void* ptr_kseq_padding; FmhaP2 _p31;
    const void* ptr_q_descale; FmhaP2 _p32;
    const void* ptr_k_descale; FmhaP2 _p33;
    const void* ptr_v_descale; FmhaP2 _p34;
    uint32_t s_descale_q_Bs; FmhaP3 _p35;
    uint32_t s_descale_q_Hs; FmhaP3 _p36;
    uint32_t s_descale_k_Bs; FmhaP3 _p37;
    uint32_t s_descale_k_Hs; FmhaP3 _p38;
    uint32_t s_descale_v_Bs; FmhaP3 _p39;
    uint32_t s_descale_v_Hs; FmhaP3 _p40;
};

// Pack any TP8 host struct whose `ipc[TP]` sits at offset 0 into its exact TP4 ABI struct.
template <typename T4, typename T8>
inline T4 pack_ipc0_tp4(const T8& src) {
    static_assert(sizeof(T8) - sizeof(T4) == 32, "Expected 4 extra void* IPC pointers (+32B)");
    T4 dst{};
    std::memcpy(&dst, &src, 32);
    std::memcpy(reinterpret_cast<uint8_t*>(&dst) + 32,
                reinterpret_cast<const uint8_t*>(&src) + 64,
                sizeof(T4) - 32);
    return dst;
}

inline Ep4Params4 pack_ep_tp4(const Ep4Params& src) {
    Ep4Params4 dst{};
    dst.rank = src.rank;
    dst.M_local = src.M_local;
    dst.epoch = src.epoch;
    for (int i = 0; i < 4; ++i) {
        dst.fast_bw_xcc[i] = src.fast_bw_xcc[i];
        dst.fast_lat_xcc[i] = src.fast_lat_xcc[i];
        dst.ipc[i] = src.ipc[i];
    }
    std::memcpy(dst.xcc_peer_map, src.xcc_peer_map, sizeof(dst.xcc_peer_map));
    dst.routing_mode = src.routing_mode;
    dst.x_local = src.x_local;
    dst.ids_local = src.ids_local;
    dst.tw_local = src.tw_local;
    dst.ep_x_out = src.ep_x_out;
    dst.ep_ids_out = src.ep_ids_out;
    dst.ep_tw_out = src.ep_tw_out;
    dst.ep_y_in = src.ep_y_in;
    dst.y_local_out = src.y_local_out;
    return dst;
}

inline Ep4FusedParams4 pack_ep_fused_tp4(const Ep4FusedParams& src) {
    Ep4FusedParams4 dst{};
    dst.base = pack_ep_tp4(src.base);
    dst.ep_xq_eo_out = src.ep_xq_eo_out;
    dst.ep_xs_eo_out = src.ep_xs_eo_out;
    dst.ep_y_f16_inout = src.ep_y_f16_inout;
    dst.resid_inout = src.resid_inout;
    dst.norm_gamma = src.norm_gamma;
    dst.out_fp8 = src.out_fp8;
    dst.out_fp8_s = src.out_fp8_s;
    dst.aux_cat = src.aux_cat;
    dst.aux_slot = src.aux_slot;
    dst.norm_eps = src.norm_eps;
    return dst;
}

}  // namespace
MiMoRuntime::~MiMoRuntime() {
    for (int g = 0; g < num_gpus_; ++g) {
        (void)hipSetDevice(g);
        if (fmha_v3_mod_[g]) (void)hipModuleUnload(fmha_v3_mod_[g]);
    }
}

void MiMoRuntime::init(const std::string& kernel_dir, int tp_size) {
    if (initialized_) return;
    if (tp_size != 4 && tp_size != 8) {
        throw std::invalid_argument("MiMoRuntime supports tp_size 4 or 8, got " + std::to_string(tp_size));
    }
    tp_size_ = tp_size;
    const bool is_tp8 = (tp_size_ == 8);
    namespace fs = std::filesystem;
    fs::path dir(kernel_dir);

    init_devices(tp_size_);

    // MiMo-V2 empirically verified high-gain hipBLASLt autotune shapes on gfx942 (TP4, TP8 & DP4/DP8)
    set_lt_tune_predicate([](bool bf16, int M, int N, int K) {
        return (bf16 && M <= 512 && (M % 16 == 0)) ||
               (!bf16 && M == 256 && (N == 13568 || N == 14848 || K == 16384 || N == 152576)) ||
               (!bf16 && (M == 4096 || M == 8192) && (N == 3392 || N == 1856 || N == 8192 || N == 4096));
    });

    // Resolve model-specific kernels from `<kernel_dir>/mimo_v2` first, falling back to `<kernel_dir>`
    // (shared runtime kernels like `liblaminar_xgmi[_tp8].so` live in `<kernel_dir>`).
    auto resolve_k = [&](const std::string& fname) {
        fs::path p_pkg = dir / "mimo_v2" / fname;
        if (fs::exists(p_pkg)) return p_pkg.string();
        return (dir / fname).string();
    };
    auto so = [&](const std::string& name) { return resolve_k("liblaminar_" + name + ".so"); };
    auto elf = [&](const std::string& name) { return resolve_k("laminar_" + name + ".elf"); };
    auto tpn = [&](const char* base) -> std::string { return is_tp8 ? (std::string(base) + "_tp8") : std::string(base); };

    h_aql_ = must_dlopen(so(tpn("aql_switch")));
    h_mq_ = must_dlopen(so(tpn("moear_qkv")));
    h_va_ = must_dlopen(so("verify_attn"));
    h_xo_ = must_dlopen(so(tpn("xgpu_o")));
    h_dm_ = must_dlopen(so(tpn("dense_mlp")));
    h_dh_ = must_dlopen(so(tpn("draft_head")));
    h_dfm_ = must_dlopen(so(tpn("draft_mlp")));
    h_moe_ = must_dlopen(so(is_tp8 ? "tp8_moe" : "tp4_moe"));
    h_ep4_moe_ = must_dlopen(so("ep4_moe"));  // I=2048 shared by both EP4 and EP8
    h_xgmi_ = must_dlopen(so(tpn("xgmi")));
    h_pfar_ = must_dlopen(so(tpn("prefill_ar")));
    h_rkv_ = must_dlopen(so("rope_kv"));
    h_pl_ = must_dlopen(so(tpn("persistent")));
    must_dlsym(h_aql_, "full4g_init", fn_full4g_init_);
    must_dlsym(h_aql_, "full4g_profile_ms", fn_full4g_profile_ms_);
    must_dlsym(h_aql_, "full4g_get_ep4_ipc", fn_full4g_get_ep4_ipc_);
    must_dlsym(h_aql_, "full4g_get_xcc_peer_map", fn_full4g_get_xcc_peer_map_);
    must_dlsym(h_aql_, "full4g_get_spatial_plan", fn_full4g_get_spatial_plan_);
    must_dlsym(h_aql_, "full4g_get_decode_gate_ptrs", fn_full4g_get_decode_gate_ptrs_);
    must_dlsym(h_aql_, "full4g_reset_programs", fn_full4g_reset_);
    must_dlsym(h_aql_, "full4g_add_op", fn_full4g_add_op_);
    must_dlsym(h_aql_, "full4g_finalize_programs", fn_full4g_finalize_);
    must_dlsym(h_aql_, "full4g_run_express_burst_ex", fn_full4g_run_express_burst_ex_);
    must_dlsym(h_aql_, "full4g_prog_create", fn_full4g_prog_create_);
    must_dlsym(h_aql_, "full4g_prog_destroy", fn_full4g_prog_destroy_);
    must_dlsym(h_aql_, "full4g_prog_add_op", fn_full4g_prog_add_op_);
    must_dlsym(h_aql_, "full4g_prog_lower_graph", fn_full4g_prog_lower_graph_);
    must_dlsym(h_aql_, "full4g_prog_finalize", fn_full4g_prog_finalize_);
    must_dlsym(h_aql_, "full4g_prog_launch_async", fn_full4g_prog_launch_async_);
    must_dlsym(h_aql_, "full4g_prog_wait", fn_full4g_prog_wait_);

    must_dlsym(h_mq_, "mimo_moear_qkv_ipc_bytes", fn_mq_ipc_);
    must_dlsym(h_mq_, "mimo_moear_qkv_launch", fn_mq_launch_);
    must_dlsym(h_va_, "mimo_verify_attn_launch", fn_va_launch_);
    must_dlsym(h_va_, "mimo_swa128_prefill_launch", fn_swa_prefill_launch_);
    must_dlsym(h_xo_, "mimo_xgpu_o_ipc_bytes", fn_xo_ipc_);
    must_dlsym(h_xo_, "mimo_xgpu_o_launch", fn_xo_launch_);
    must_dlsym(h_xo_, "mimo_xgpu_o_fc5120_launch", fn_fc5120_launch_);
    must_dlsym(h_xo_, "mimo_draft_linear_k4096_bf16_launch", fn_linear_k4096_launch_);
    must_dlsym(h_xo_, "mimo_draft_qkv_qk_norm_rope_kv_launch", fn_draft_qkv_launch_);
    must_dlsym(h_dfm_, "mimo_draft_mlp_fp8_launch", fn_draft_mlp_launch_);
    must_dlsym(h_dh_, "mimo_draft_head_launch", fn_draft_head_launch_);
    must_dlsym(h_dm_, "mimo_dense_mlp_launch", fn_dm_launch_);
    must_dlsym(h_dh_, "mimo_draft_head_ipc_bytes", fn_dh_ipc_);
    must_dlsym(h_dh_, "mimo_draft_head_part_bytes", fn_dh_part_);
    must_dlsym(h_dh_, "mimo_tv_i8_ipc_bytes", fn_tv_ipc_);
    must_dlsym(h_moe_, "mimo_moe_v17_launch", fn_moe_v17_launch_);
    must_dlsym(h_moe_, "mimo_moe_router_only_launch", fn_moe_router_only_launch_);
    must_dlsym(h_moe_, "mimo_moe_preshuffle_v16_pair", fn_moe_preshuffle_v16_);
    must_dlsym(h_moe_, "mimo_moe_preshuffle_router", fn_moe_preshuffle_router_);
    must_dlsym(h_ep4_moe_, "mimo_moe_v17_launch", fn_ep4_moe_v17_launch_);
    must_dlsym(h_ep4_moe_, "mimo_moe_preshuffle_v16_pair", fn_ep4_moe_preshuffle_v16_);
    must_dlsym(h_xgmi_, "ep4_xgmi_dispatch_fp8_launch", fn_ep4_disp_fp8_launch_);
    must_dlsym(h_xgmi_, "ep4_xgmi_combine_bf16_launch", fn_ep4_comb_bf16_launch_);
    must_dlsym(h_xgmi_, "ep4_xgmi_combine_fp8_launch", fn_ep4_comb_fp8_launch_);
    must_dlsym(h_xgmi_, "ep4_xgmi_dispatch_fp8_eo", fn_ep4_disp_fp8_eo_launch_);
    must_dlsym(h_xgmi_, "ep4_xgmi_combine_f16_fp8", fn_ep4_comb_f16_fp8_launch_);
    must_dlsym(h_pfar_, "mimo_prefill_ar_ipc_bytes", fn_pfar_ipc_);
    must_dlsym(h_pfar_, "mimo_prefill_ar_launch", fn_pfar_launch_);
    must_dlsym(h_rkv_, "mimo_rope_kv_launch", fn_rkv_launch_);
    must_dlsym(h_rkv_, "mimo_rope_kv_launch_ex", fn_rkv_launch_ex_);
    must_dlsym(h_pl_, "mimo_persistent_layer_launch", fn_pl_launch_);

    // Load MI300 FMHA v3 ASM hd192x128 causal group .co onto all TP GPUs (supports GQA 16:1 and 8:1!)
    fs::path fmha_co = dir / "mimo_v2" / "fmha_v3_hd192x128_causal_group.co";
    if (!fs::exists(fmha_co)) fmha_co = dir / "fmha_v3_hd192x128_causal_group.co";
    if (!fs::exists(fmha_co)) {
        fmha_co = dir.parent_path().parent_path() / "src" / "models" / "mimo_v2" / "kernels" / "fmha_v3_hd192x128_causal_group.co";
    }
    if (fs::exists(fmha_co)) {
        bool all_ok = true;
        for (int g = 0; g < tp_size_; ++g) {
            (void)hipSetDevice(g);
            if (hipModuleLoad(&fmha_v3_mod_[g], fmha_co.c_str()) != hipSuccess ||
                hipModuleGetFunction(&fmha_v3_fn_[g], fmha_v3_mod_[g],
                                     "_ZN5aiter41fmha_fwd_hd192x128_bf16_causal_rtna_groupE") != hipSuccess) {
                all_ok = false;
                break;
            }
        }
        (void)hipSetDevice(0);
        fmha_v3_ready_ = all_ok;
    }

    std::string e_mq = elf(tpn("moear_qkv")), e_va = elf("verify_attn"), e_xo = elf(tpn("xgpu_o")),
                e_dm = elf(tpn("dense_mlp")), e_pl = elf(tpn("persistent")), e_dfm = elf(tpn("draft_mlp")),
                e_dh = elf(tpn("draft_head")), e_tp_moe = elf(is_tp8 ? "tp8_moe" : "tp4_moe"), e_ep_moe = elf("ep4_moe"),
                e_xg = elf(tpn("xgmi")), e_gl = elf(tpn("aql_switch"));
    int rc = fn_full4g_init_(
        e_mq.c_str(), e_va.c_str(), e_xo.c_str(), e_dm.c_str(), e_pl.c_str(),
        e_dfm.c_str(), e_dh.c_str(), e_tp_moe.c_str(), e_ep_moe.c_str(), e_xg.c_str(), e_gl.c_str());
    if (rc != 0) {
        throw std::runtime_error("full4g_init(tp=" + std::to_string(tp_size_) + ") failed with rc=" + std::to_string(rc));
    }

    profile_ms_ = fn_full4g_profile_ms_();
    bool all_aid_ok = true;
    const int expected_xccs_per_bucket = 8 / tp_size_;  // 2 for TP4, 1 for TP8 (7 peers + 1 self = 8 XCCs!)
    for (int g = 0; g < tp_size_; ++g) {
        fn_full4g_get_ep4_ipc_(g, &ep4_ipcs_[g]);
        fn_full4g_get_xcc_peer_map_(g, xcc_maps_[g]);
        int cnt[kMaxGpus] = {};
        for (int x = 0; x < 8; ++x) {
            int p = xcc_maps_[g][x];
            if (p < -1 || p >= tp_size_ || p == g) { all_aid_ok = false; break; }
            cnt[(p >= 0) ? p : g]++;
        }
        for (int b = 0; b < tp_size_; ++b) {
            if (cnt[b] != expected_xccs_per_bucket) all_aid_ok = false;
        }
    }
    ep4_aid_routing_valid_ = all_aid_ok;
    fn_full4g_get_decode_gate_ptrs_(d_decode_active_, d_gate_stats_);

    struct SpatialPlanAbi {
        int valid;
        int total_cus;
        int decode_cus;
        int bulk_cus;
        int mask_words;
        uint32_t decode_mask[16];
        uint32_t bulk_mask[16];
        uint32_t decode_mask_per_gpu[8][16];
        uint32_t bulk_mask_per_gpu[8][16];
        double decode_overhead;
        double overlap_ratio;
        int wide_valid;
        int wide_decode_cus;
        int wide_bulk_cus;
        uint32_t wide_decode_mask_per_gpu[8][16];
        uint32_t wide_bulk_mask_per_gpu[8][16];
        double wide_decode_overhead;
        double wide_overlap_ratio;
        double compute_dec_ovh;
        double hbm_dec_ovh;
        double hbm_nt_dec_ovh;
        double xgmi_dec_ovh;
        int nt_bypass_helps_mall;
        int gate_hbm_phase_during_decode;
        int gate_xgmi_phase_during_decode;
    };
    SpatialPlanAbi sp_abi{};
    fn_full4g_get_spatial_plan_(&sp_abi);
    if (sp_abi.valid && sp_abi.mask_words > 0 && sp_abi.mask_words <= 16) {
        SpatialPartitionPlan plan{};
        plan.valid = true;
        plan.total_cus = sp_abi.total_cus;
        plan.decode_cus = sp_abi.decode_cus;
        plan.bulk_cus = sp_abi.bulk_cus;
        plan.mask_words = sp_abi.mask_words;
        for (int w = 0; w < 16; ++w) {
            plan.decode_mask[w] = sp_abi.decode_mask[w];
            plan.bulk_mask[w] = sp_abi.bulk_mask[w];
        }
        for (int g = 0; g < 8; ++g) {
            for (int w = 0; w < 16; ++w) {
                plan.decode_mask_per_gpu[g][w] = sp_abi.decode_mask_per_gpu[g][w];
                plan.bulk_mask_per_gpu[g][w] = sp_abi.bulk_mask_per_gpu[g][w];
                plan.wide_decode_mask_per_gpu[g][w] = sp_abi.wide_decode_mask_per_gpu[g][w];
                plan.wide_bulk_mask_per_gpu[g][w] = sp_abi.wide_bulk_mask_per_gpu[g][w];
            }
        }
        plan.decode_overhead = sp_abi.decode_overhead;
        plan.overlap_ratio = sp_abi.overlap_ratio;
        plan.wide_valid = (sp_abi.wide_valid != 0);
        plan.wide_decode_cus = sp_abi.wide_decode_cus;
        plan.wide_bulk_cus = sp_abi.wide_bulk_cus;
        plan.wide_decode_overhead = sp_abi.wide_decode_overhead;
        plan.wide_overlap_ratio = sp_abi.wide_overlap_ratio;
        plan.compute_dec_ovh = sp_abi.compute_dec_ovh;
        plan.hbm_dec_ovh = sp_abi.hbm_dec_ovh;
        plan.hbm_nt_dec_ovh = sp_abi.hbm_nt_dec_ovh;
        plan.xgmi_dec_ovh = sp_abi.xgmi_dec_ovh;
        plan.nt_bypass_helps_mall = (sp_abi.nt_bypass_helps_mall != 0);
        plan.gate_hbm_phase_during_decode = (sp_abi.gate_hbm_phase_during_decode != 0);
        plan.gate_xgmi_phase_during_decode = (sp_abi.gate_xgmi_phase_during_decode != 0);
        apply_spatial_plan(plan);
    }
    initialized_ = true;
}

void MiMoRuntime::reset_programs() { fn_full4g_reset_(); }

void MiMoRuntime::add_op(
    int gpu, int kid, const void* arg_ptr, int arg_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg,
    int prog_sel, int cov5_off, bool barrier, int acq, int rel) {
    int rc = fn_full4g_add_op_(
        gpu, prog_sel, kid, arg_ptr, arg_bytes, cov5_off,
        gx, gy, gz, wg, barrier ? 1 : 0, acq, rel);
    if (rc != 0) {
        throw std::runtime_error(
            "full4g_add_op failed: gpu=" + std::to_string(gpu) +
            " kid=" + std::to_string(kid) + " rc=" + std::to_string(rc));
    }
}

void MiMoRuntime::add_op_tp(
    int gpu, int kid, const MoearQkvParams& p,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int prog_sel, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) {
        add_op(gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    } else {
        auto p4 = pack_ipc0_tp4<MoearQkvParams4>(p);
        add_op(gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    }
}
void MiMoRuntime::add_op_tp(
    int gpu, int kid, const XgpuOParams& p,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int prog_sel, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) {
        add_op(gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    } else {
        auto p4 = pack_ipc0_tp4<XgpuOParams4>(p);
        add_op(gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    }
}
void MiMoRuntime::add_op_tp(
    int gpu, int kid, const PersistentLayerArgs& p,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int prog_sel, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) {
        add_op(gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    } else {
        PersistentLayerArgs4 a4{};
        a4.p = pack_ipc0_tp4<PersistentLayerParams4>(p.p);
        a4.total_wgs = p.total_wgs;
        a4._pad_tail = p._pad_tail;
        add_op(gpu, kid, &a4, static_cast<int>(sizeof(a4)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    }
}
void MiMoRuntime::add_op_tp(
    int gpu, int kid, const DraftMlpFp8Params& p,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int prog_sel, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) {
        add_op(gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    } else {
        auto p4 = pack_ipc0_tp4<DraftMlpFp8Params4>(p);
        add_op(gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    }
}
void MiMoRuntime::add_op_tp(
    int gpu, int kid, const DraftHeadParams& p,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int prog_sel, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) {
        add_op(gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    } else {
        auto p4 = pack_ipc0_tp4<DraftHeadParams4>(p);
        add_op(gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    }
}
void MiMoRuntime::add_op_tp(
    int gpu, int kid, const TvI8Params& p,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int prog_sel, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) {
        add_op(gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    } else {
        auto p4 = pack_ipc0_tp4<TvI8Params4>(p);
        add_op(gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, prog_sel, cov5_off, barrier, acq, rel);
    }
}
void MiMoRuntime::add_op_tp(
    int gpu, int kid, const Ep4Params& p,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int prog_sel, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) {
        int c5 = (cov5_off < 0) ? static_cast<int>(sizeof(p)) : cov5_off;
        add_op(gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, prog_sel, c5, barrier, acq, rel);
    } else {
        auto p4 = pack_ep_tp4(p);
        int c5 = (cov5_off < 0) ? static_cast<int>(sizeof(p4)) : cov5_off;
        add_op(gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, prog_sel, c5, barrier, acq, rel);
    }
}

void MiMoRuntime::finalize_programs() {
    int rc = fn_full4g_finalize_();
    if (rc != 0) throw std::runtime_error("full4g_finalize_programs failed: rc=" + std::to_string(rc));
}

double MiMoRuntime::run_express_burst(int n_steps, ExecutionLane lane) {
    double ms = 0.0;
    int use_sp = 0;
    if (lane == ExecutionLane::SpatialExpressWide && spatial_plan_.wide_valid) use_sp = 2;
    else if ((lane == ExecutionLane::SpatialExpress || lane == ExecutionLane::SpatialExpressWide) && spatial_plan_.valid) use_sp = 1;
    int rc = fn_full4g_run_express_burst_ex_(n_steps, use_sp, &ms);
    if (rc != 0) throw std::runtime_error("full4g_run_express_burst failed: rc=" + std::to_string(rc));
    return ms;
}

int MiMoRuntime::prog_create() {
    int id = fn_full4g_prog_create_();
    if (id < 0) throw std::runtime_error("full4g_prog_create failed: rc=" + std::to_string(id));
    return id;
}
void MiMoRuntime::prog_destroy(int prog_id) {
    if (fn_full4g_prog_destroy_ && prog_id > 0) fn_full4g_prog_destroy_(prog_id);
}
void MiMoRuntime::prog_add_op(
    int prog_id, int gpu, int kid, const void* arg_ptr, int arg_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg,
    int cov5_off, bool barrier, int acq, int rel) {
    int rc = fn_full4g_prog_add_op_(
        prog_id, gpu, kid, arg_ptr, arg_bytes, cov5_off,
        gx, gy, gz, wg, barrier ? 1 : 0, acq, rel);
    if (rc != 0) {
        throw std::runtime_error(
            "full4g_prog_add_op failed: prog=" + std::to_string(prog_id) +
            " gpu=" + std::to_string(gpu) + " kid=" + std::to_string(kid) + " rc=" + std::to_string(rc));
    }
}
void MiMoRuntime::prog_add_op_tp(int prog_id, int gpu, int kid, const MoearQkvParams& p, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) prog_add_op(prog_id, gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, cov5_off, barrier, acq, rel);
    else { auto p4 = pack_ipc0_tp4<MoearQkvParams4>(p); prog_add_op(prog_id, gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, cov5_off, barrier, acq, rel); }
}
void MiMoRuntime::prog_add_op_tp(int prog_id, int gpu, int kid, const XgpuOParams& p, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) prog_add_op(prog_id, gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, cov5_off, barrier, acq, rel);
    else { auto p4 = pack_ipc0_tp4<XgpuOParams4>(p); prog_add_op(prog_id, gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, cov5_off, barrier, acq, rel); }
}
void MiMoRuntime::prog_add_op_tp(int prog_id, int gpu, int kid, const PersistentLayerArgs& p, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) prog_add_op(prog_id, gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, cov5_off, barrier, acq, rel);
    else {
        PersistentLayerArgs4 a4{};
        a4.p = pack_ipc0_tp4<PersistentLayerParams4>(p.p);
        a4.total_wgs = p.total_wgs;
        a4._pad_tail = p._pad_tail;
        prog_add_op(prog_id, gpu, kid, &a4, static_cast<int>(sizeof(a4)), gx, gy, gz, wg, cov5_off, barrier, acq, rel);
    }
}
void MiMoRuntime::prog_add_op_tp(int prog_id, int gpu, int kid, const DraftMlpFp8Params& p, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) prog_add_op(prog_id, gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, cov5_off, barrier, acq, rel);
    else { auto p4 = pack_ipc0_tp4<DraftMlpFp8Params4>(p); prog_add_op(prog_id, gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, cov5_off, barrier, acq, rel); }
}
void MiMoRuntime::prog_add_op_tp(int prog_id, int gpu, int kid, const DraftHeadParams& p, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) prog_add_op(prog_id, gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, cov5_off, barrier, acq, rel);
    else { auto p4 = pack_ipc0_tp4<DraftHeadParams4>(p); prog_add_op(prog_id, gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, cov5_off, barrier, acq, rel); }
}
void MiMoRuntime::prog_add_op_tp(int prog_id, int gpu, int kid, const Ep4Params& p, uint32_t gx, uint32_t gy, uint32_t gz, uint16_t wg, int cov5_off, bool barrier, int acq, int rel) {
    if (tp_size_ == 8) {
        int c5 = (cov5_off < 0) ? static_cast<int>(sizeof(p)) : cov5_off;
        prog_add_op(prog_id, gpu, kid, &p, static_cast<int>(sizeof(p)), gx, gy, gz, wg, c5, barrier, acq, rel);
    } else {
        auto p4 = pack_ep_tp4(p);
        int c5 = (cov5_off < 0) ? static_cast<int>(sizeof(p4)) : cov5_off;
        prog_add_op(prog_id, gpu, kid, &p4, static_cast<int>(sizeof(p4)), gx, gy, gz, wg, c5, barrier, acq, rel);
    }
}
void MiMoRuntime::prog_lower_graph(int prog_id, int gpu, hipGraph_t graph, hipStream_t stream) {
    int rc = fn_full4g_prog_lower_graph_(prog_id, gpu, static_cast<void*>(graph), static_cast<void*>(stream));
    if (rc != 0) {
        throw std::runtime_error(
            "full4g_prog_lower_graph failed: prog=" + std::to_string(prog_id) +
            " gpu=" + std::to_string(gpu) + " rc=" + std::to_string(rc));
    }
}
void MiMoRuntime::prog_finalize(int prog_id) {
    int rc = fn_full4g_prog_finalize_(prog_id);
    if (rc != 0) throw std::runtime_error("full4g_prog_finalize failed: rc=" + std::to_string(rc));
}
void MiMoRuntime::prog_launch_async(int prog_id, int n_steps, ExecutionLane lane) {
    int use_sp = 0;
    if (lane == ExecutionLane::SpatialExpressWide && spatial_plan_.wide_valid) use_sp = 2;
    else if ((lane == ExecutionLane::SpatialExpress || lane == ExecutionLane::SpatialExpressWide) && spatial_plan_.valid) use_sp = 1;
    int rc = fn_full4g_prog_launch_async_(prog_id, n_steps, use_sp);
    if (rc != 0) throw std::runtime_error("full4g_prog_launch_async failed: rc=" + std::to_string(rc));
}
void MiMoRuntime::prog_wait() {
    int rc = fn_full4g_prog_wait_();
    if (rc != 0) throw std::runtime_error("full4g_prog_wait failed: rc=" + std::to_string(rc));
}

size_t MiMoRuntime::moear_ipc_bytes() const { return fn_mq_ipc_(); }
size_t MiMoRuntime::xgpu_o_ipc_bytes() const { return fn_xo_ipc_(); }
size_t MiMoRuntime::draft_head_ipc_bytes() const { return fn_dh_ipc_(); }
size_t MiMoRuntime::draft_head_part_bytes() const { return fn_dh_part_(); }
size_t MiMoRuntime::tv_i8_ipc_bytes() const { return fn_tv_ipc_(); }
size_t MiMoRuntime::prefill_ar_ipc_bytes() const { return fn_pfar_ipc_(); }

int MiMoRuntime::launch_moear_qkv(const MoearQkvParams& p, hipStream_t s) const {
    if (tp_size_ == 8) return fn_mq_launch_(&p, s);
    auto p4 = pack_ipc0_tp4<MoearQkvParams4>(p);
    return fn_mq_launch_(&p4, s);
}
int MiMoRuntime::launch_verify_attn(const VerifyAttnParams& p, hipStream_t s) const { return fn_va_launch_(&p, s); }
int MiMoRuntime::launch_swa128_prefill(const SwaPrefillParams& p, hipStream_t s) const { return fn_swa_prefill_launch_(&p, s); }
int MiMoRuntime::launch_xgpu_o(const XgpuOParams& p, hipStream_t s) const {
    if (tp_size_ == 8) return fn_xo_launch_(&p, s);
    auto p4 = pack_ipc0_tp4<XgpuOParams4>(p);
    return fn_xo_launch_(&p4, s);
}
int MiMoRuntime::launch_persistent_layer(const PersistentLayerParams& p, hipStream_t s) const {
    if (tp_size_ == 8) return fn_pl_launch_(&p, s);
    auto p4 = pack_ipc0_tp4<PersistentLayerParams4>(p);
    return fn_pl_launch_(&p4, s);
}
int MiMoRuntime::launch_fc5120(const XgpuOParams& p, hipStream_t s) const {
    if (tp_size_ == 8) return fn_fc5120_launch_(&p, s);
    auto p4 = pack_ipc0_tp4<XgpuOParams4>(p);
    return fn_fc5120_launch_(&p4, s);
}
int MiMoRuntime::launch_draft_linear_k4096(const void* x, const void* w_pack, void* out, int M, int N, hipStream_t s) const {
    return fn_linear_k4096_launch_(x, w_pack, out, M, N, s);
}
int MiMoRuntime::launch_draft_qkv_rope_kv(const DraftQkvArgs& a, hipStream_t s) const {
    return fn_draft_qkv_launch_(
        a.x, a.w_pack, a.q_weight, a.k_weight, a.cos_sin_cache,
        a.positions, a.kv_loc, a.q_out, a.k_cache, a.v_cache,
        a.head_buf, a.cnt, a.M, a.NHQ, a.NHK, a.rotary_dim, a.eps,
        a.q_stride_tok, a.q_stride_head, a.k_stride_tok, a.k_stride_head,
        a.v_stride_tok, a.v_stride_head, a.bf16_table, a.pos_i64, a.loc_i64, s);
}
int MiMoRuntime::launch_draft_mlp_fp8(const DraftMlpFp8Params& p, hipStream_t s) const {
    if (tp_size_ == 8) return fn_draft_mlp_launch_(&p, s);
    auto p4 = pack_ipc0_tp4<DraftMlpFp8Params4>(p);
    return fn_draft_mlp_launch_(&p4, s);
}
int MiMoRuntime::launch_draft_head(const DraftHeadParams& p, hipStream_t s) const {
    if (tp_size_ == 8) return fn_draft_head_launch_(&p, s);
    auto p4 = pack_ipc0_tp4<DraftHeadParams4>(p);
    return fn_draft_head_launch_(&p4, s);
}
int MiMoRuntime::launch_dense_mlp(const DenseMlpParams& p, hipStream_t s) const { return fn_dm_launch_(&p, s); }
int MiMoRuntime::launch_moe_v17(const V17MoeParams& p, hipStream_t s) const { return fn_moe_v17_launch_(&p, s); }
int MiMoRuntime::launch_moe_router_only(const V17MoeParams& p, hipStream_t s) const { return fn_moe_router_only_launch_(&p, s); }
int MiMoRuntime::launch_ep4_moe_v17(const V17MoeParams& p, hipStream_t s) const { return fn_ep4_moe_v17_launch_(&p, s); }
int MiMoRuntime::preshuffle_moe_v16_pair(
    const void* w13, const void* s13, void* w13_v14,
    const void* w2, const void* s2, void* w2_v14, int E_cnt, hipStream_t s) const {
    return fn_moe_preshuffle_v16_(w13, s13, w13_v14, w2, s2, w2_v14, E_cnt, s);
}
int MiMoRuntime::preshuffle_ep4_moe_v16_pair(
    const void* w13, const void* s13, void* w13_v14,
    const void* w2, const void* s2, void* w2_v14, int E_cnt, hipStream_t s) const {
    return fn_ep4_moe_preshuffle_v16_(w13, s13, w13_v14, w2, s2, w2_v14, E_cnt, s);
}
int MiMoRuntime::preshuffle_moe_router(const void* rw, void* rwp, hipStream_t s) const {
    return fn_moe_preshuffle_router_(rw, rwp, s);
}
int MiMoRuntime::launch_ep4_dispatch_fp8(const Ep4Params& p, int grid_wgs, hipStream_t s) const {
    if (tp_size_ == 8) return fn_ep4_disp_fp8_launch_(&p, grid_wgs, s);
    auto p4 = pack_ep_tp4(p);
    return fn_ep4_disp_fp8_launch_(&p4, grid_wgs, s);
}
int MiMoRuntime::launch_ep4_combine_bf16(const Ep4Params& p, int grid_wgs, hipStream_t s) const {
    if (tp_size_ == 8) return fn_ep4_comb_bf16_launch_(&p, grid_wgs, s);
    auto p4 = pack_ep_tp4(p);
    return fn_ep4_comb_bf16_launch_(&p4, grid_wgs, s);
}
int MiMoRuntime::launch_ep4_combine_fp8(const Ep4Params& p, int grid_wgs, hipStream_t s) const {
    if (tp_size_ == 8) return fn_ep4_comb_fp8_launch_(&p, grid_wgs, s);
    auto p4 = pack_ep_tp4(p);
    return fn_ep4_comb_fp8_launch_(&p4, grid_wgs, s);
}
int MiMoRuntime::launch_ep4_dispatch_fp8_eo(const Ep4FusedParams& p, int grid_wgs, hipStream_t s) const {
    if (tp_size_ == 8) return fn_ep4_disp_fp8_eo_launch_(&p, grid_wgs, s);
    auto p4 = pack_ep_fused_tp4(p);
    return fn_ep4_disp_fp8_eo_launch_(&p4, grid_wgs, s);
}
int MiMoRuntime::launch_ep4_combine_f16_fp8(const Ep4FusedParams& p, int grid_wgs, hipStream_t s) const {
    if (tp_size_ == 8) return fn_ep4_comb_f16_fp8_launch_(&p, grid_wgs, s);
    auto p4 = pack_ep_fused_tp4(p);
    return fn_ep4_comb_f16_fp8_launch_(&p4, grid_wgs, s);
}
int MiMoRuntime::launch_prefill_ar(const PrefillArParams& p, hipStream_t s) const {
    if (tp_size_ == 8) return fn_pfar_launch_(&p, s);
    auto p4 = pack_ipc0_tp4<PrefillArParams4>(p);
    return fn_pfar_launch_(&p4, s);
}
int MiMoRuntime::launch_rope_kv(
    const void* qkv, const void* positions, const void* cos_sin_cache, const void* locations,
    void* q_out, void* k_cache, void* v_cache,
    int M, int num_q_heads, int num_kv_heads, int rotary_dim,
    int64_t k_stride0, int64_t v_stride0, float v_scale, int cos_sin_bf16, hipStream_t s) const {
    return fn_rkv_launch_(
        qkv, positions, cos_sin_cache, locations, q_out, k_cache, v_cache,
        M, num_q_heads, num_kv_heads, rotary_dim, k_stride0, v_stride0, v_scale, cos_sin_bf16, s);
}
int MiMoRuntime::launch_rope_kv_ex(
    const void* qkv, const void* positions, const void* cos_sin_cache, const void* locations,
    void* q_out, void* k_cache, void* v_cache,
    void* k_contig_out, void* v_contig_out, const void* contig_indices,
    int M, int num_q_heads, int num_kv_heads, int rotary_dim,
    int64_t k_stride0, int64_t v_stride0, float v_scale, int cos_sin_bf16,
    int kv_fp8, float k_inv_scale, float v_inv_scale, hipStream_t s) const {
    return fn_rkv_launch_ex_(
        qkv, positions, cos_sin_cache, locations, q_out, k_cache, v_cache,
        k_contig_out, v_contig_out, contig_indices,
        M, num_q_heads, num_kv_heads, rotary_dim, k_stride0, v_stride0, v_scale, cos_sin_bf16,
        kv_fp8, k_inv_scale, v_inv_scale, s);
}

int MiMoRuntime::launch_fmha_v3_causal_group(
    int gpu,
    const void* q, const void* k, const void* v, void* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_k,
    int bs, int max_seqlen_q, int max_seqlen_k, int nq, int nkv,
    float sm_scale, hipStream_t s) const {
    if (!fmha_v3_ready_ || gpu < 0 || gpu >= tp_size_ || !fmha_v3_fn_[gpu]) return -1;
    constexpr uint32_t DQ = 192, DV = 128, TS_QO = 128;
    FmhaV3GroupArgs a{};
    a.ptr_o = out; a.ptr_q = q; a.ptr_k = k; a.ptr_v = v;
    a.scalar = sm_scale;
    a.s_seq_len = static_cast<uint32_t>(max_seqlen_q);
    a.s_Seqs = static_cast<uint32_t>(nq) * DQ * 2;
    a.s_Ts = TS_QO * a.s_Seqs;
    a.s_Hs = DQ * 2;
    a.s_gqa = static_cast<uint32_t>(nq / nkv);
    a.s_k_Seqs = static_cast<uint32_t>(nkv) * DQ * 2;
    a.s_k_Hs = DQ * 2;
    a.s_opt = 0; a.s_lse = 0;
    a.s_kv_seq_len = static_cast<uint32_t>(max_seqlen_k);
    a.s_qk_head_dim = DQ; a.s_v_head_dim = DV; a.s_q_head_num = static_cast<uint32_t>(nq);
    a.s_v_Seqs = static_cast<uint32_t>(nkv) * DV * 2;
    a.s_v_Hs = DV * 2;
    a.s_o_Seqs = static_cast<uint32_t>(nq) * DV * 2;
    a.s_o_Hs = DV * 2;
    a.ptr_qseq = cu_seqlens_q; a.ptr_kseq = cu_seqlens_k;
    a.ptr_qseq_padding = cu_seqlens_q; a.ptr_kseq_padding = cu_seqlens_k;

    size_t sz = sizeof(a);
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
    uint32_t gdz = static_cast<uint32_t>((max_seqlen_q + static_cast<int>(TS_QO) - 1) / static_cast<int>(TS_QO));
    return static_cast<int>(hipModuleLaunchKernel(
        fmha_v3_fn_[gpu], static_cast<uint32_t>(nq), static_cast<uint32_t>(bs), gdz,
        256, 1, 1, 0, s, nullptr, cfg));
}

}  // namespace laminar::mimo
