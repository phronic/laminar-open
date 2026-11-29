// SPDX-License-Identifier: Apache-2.0
#include "laminar/runtime/aql_runtime.hpp"

// ROCm 7.2's extension header declares const-qualified scalar return types.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#include <hipblaslt/hipblaslt-ext.hpp>
#pragma GCC diagnostic pop

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace laminar::rt {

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

}  // namespace

AqlRuntime::LtPlan::~LtPlan() {
    if (layA) hipblasLtMatrixLayoutDestroy(layA);
    if (layB) hipblasLtMatrixLayoutDestroy(layB);
    if (layC) hipblasLtMatrixLayoutDestroy(layC);
    if (desc) hipblasLtMatmulDescDestroy(desc);
}

AqlRuntime::~AqlRuntime() {
    for (int g = 0; g < 4; ++g) {
        (void)hipSetDevice(g);
        lt_plan_cache_[g].clear();
        if (fmha_v3_mod_[g]) (void)hipModuleUnload(fmha_v3_mod_[g]);
        if (bulk_lt_ws_[g]) (void)hipFree(bulk_lt_ws_[g]);
        if (lt_ws_[g]) (void)hipFree(lt_ws_[g]);
        if (blaslt_[g]) hipblasLtDestroy(blaslt_[g]);
        if (spatial_wide_bulk_blas_[g]) rocblas_destroy_handle(spatial_wide_bulk_blas_[g]);
        if (spatial_wide_exp_blas_[g]) rocblas_destroy_handle(spatial_wide_exp_blas_[g]);
        if (spatial_bulk_blas_[g]) rocblas_destroy_handle(spatial_bulk_blas_[g]);
        if (spatial_exp_blas_[g]) rocblas_destroy_handle(spatial_exp_blas_[g]);
        if (bulk_blas_[g]) rocblas_destroy_handle(bulk_blas_[g]);
        if (blas_[g]) rocblas_destroy_handle(blas_[g]);
        if (spatial_wide_bulk_comm_streams_[g]) (void)hipStreamDestroy(spatial_wide_bulk_comm_streams_[g]);
        if (spatial_wide_bulk_streams_[g]) (void)hipStreamDestroy(spatial_wide_bulk_streams_[g]);
        if (spatial_wide_exp_streams_[g]) (void)hipStreamDestroy(spatial_wide_exp_streams_[g]);
        if (spatial_bulk_comm_streams_[g]) (void)hipStreamDestroy(spatial_bulk_comm_streams_[g]);
        if (spatial_bulk_streams_[g]) (void)hipStreamDestroy(spatial_bulk_streams_[g]);
        if (spatial_exp_streams_[g]) (void)hipStreamDestroy(spatial_exp_streams_[g]);
        if (bulk_streams_[g]) (void)hipStreamDestroy(bulk_streams_[g]);
        if (exp_streams_[g]) (void)hipStreamDestroy(exp_streams_[g]);
        if (comm_streams_[g]) (void)hipStreamDestroy(comm_streams_[g]);
        if (streams_[g]) (void)hipStreamDestroy(streams_[g]);
    }
}

void AqlRuntime::init(const std::string& kernel_dir) {
    if (initialized_) return;
    namespace fs = std::filesystem;
    fs::path dir(kernel_dir);

    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 4) {
        throw std::runtime_error("Laminar TP4 requires >= 4 AMD Instinct GPUs, found " + std::to_string(ndev));
    }

    // Initialize HIP contexts, streams, P2P access, and rocBLAS handles on all 4 GPUs
    for (int g = 0; g < 4; ++g) {
        (void)hipSetDevice(g);
        (void)hipFree(nullptr);
        int prio_lo = 0, prio_hi = 0;
        (void)hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        (void)hipStreamCreateWithPriority(&streams_[g], hipStreamNonBlocking, prio_hi);
        (void)hipStreamCreateWithPriority(&comm_streams_[g], hipStreamNonBlocking, prio_hi);
        (void)hipStreamCreateWithPriority(&exp_streams_[g], hipStreamNonBlocking, prio_hi);
        (void)hipStreamCreateWithPriority(&bulk_streams_[g], hipStreamNonBlocking, prio_lo);
        (void)hipStreamCreateWithPriority(&bulk_comm_streams_[g], hipStreamNonBlocking, prio_lo);
        rocblas_create_handle(&blas_[g]);
        rocblas_set_stream(blas_[g], streams_[g]);
        rocblas_create_handle(&bulk_blas_[g]);
        rocblas_set_stream(bulk_blas_[g], bulk_streams_[g]);
        if (hipblasLtCreate(&blaslt_[g]) != HIPBLAS_STATUS_SUCCESS ||
            hipMalloc(&lt_ws_[g], lt_ws_bytes_) != hipSuccess ||
            hipMalloc(&bulk_lt_ws_[g], lt_ws_bytes_) != hipSuccess)
            throw std::runtime_error("hipBLASLt initialization failed on GPU " + std::to_string(g));
        for (int p = 0; p < 4; ++p) {
            if (p != g) (void)hipDeviceEnablePeerAccess(p, 0);
        }
    }

    auto so = [&](const char* name) { return (dir / (std::string("liblaminar_") + name + ".so")).string(); };
    auto elf = [&](const char* name) { return (dir / (std::string("laminar_") + name + ".elf")).string(); };

    h_aql_ = must_dlopen(so("aql_switch"));
    h_mq_ = must_dlopen(so("moear_qkv"));
    h_va_ = must_dlopen(so("verify_attn"));
    h_xo_ = must_dlopen(so("xgpu_o"));
    h_dm_ = must_dlopen(so("dense_mlp"));
    h_dh_ = must_dlopen(so("draft_head"));
    h_dfm_ = must_dlopen(so("draft_mlp"));
    h_moe_ = must_dlopen(so("tp4_moe"));
    h_ep4_moe_ = must_dlopen(so("ep4_moe"));
    h_xgmi_ = must_dlopen(so("xgmi"));
    h_pfar_ = must_dlopen(so("prefill_ar"));
    h_rkv_ = must_dlopen(so("rope_kv"));
    h_pl_ = must_dlopen(so("persistent"));
    must_dlsym(h_aql_, "full4g_init", fn_full4g_init_);
    must_dlsym(h_aql_, "full4g_profile_ms", fn_full4g_profile_ms_);
    must_dlsym(h_aql_, "full4g_get_ep4_ipc", fn_full4g_get_ep4_ipc_);
    must_dlsym(h_aql_, "full4g_get_xcc_peer_map", fn_full4g_get_xcc_peer_map_);
    must_dlsym(h_aql_, "full4g_get_spatial_plan", fn_full4g_get_spatial_plan_);
    must_dlsym(h_aql_, "full4g_get_decode_gate_ptrs", fn_full4g_get_decode_gate_ptrs_);
    must_dlsym(h_aql_, "full4g_reset_programs", fn_full4g_reset_);
    must_dlsym(h_aql_, "full4g_add_op", fn_full4g_add_op_);
    must_dlsym(h_aql_, "full4g_finalize_programs", fn_full4g_finalize_);
    must_dlsym(h_aql_, "full4g_run_express_burst", fn_full4g_run_express_burst_);
    must_dlsym(h_aql_, "full4g_run_express_burst_ex", fn_full4g_run_express_burst_ex_);
    must_dlsym(h_aql_, "full4g_update_op_karg", fn_full4g_update_op_karg_);
    must_dlsym(h_aql_, "full4g_submit_bulk_async", fn_full4g_submit_bulk_async_);
    must_dlsym(h_aql_, "full4g_bulk_done", fn_full4g_bulk_done_);
    must_dlsym(h_aql_, "full4g_wait_bulk", fn_full4g_wait_bulk_);
    must_dlsym(h_aql_, "full4g_run_tp4_ar_bf16", fn_full4g_run_tp4_ar_bf16_);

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

    // Load MI300 FMHA v3 ASM hd192x128 causal group .co onto all 4 GPUs (pure C++, 0 Python!)
    fs::path fmha_co = dir.parent_path().parent_path() / "kernels" / "mimo" / "fmha_v3_hd192x128_causal_group.co";
    if (!fs::exists(fmha_co)) fmha_co = dir / "fmha_v3_hd192x128_causal_group.co";
    if (fs::exists(fmha_co)) {
        bool all_ok = true;
        for (int g = 0; g < 4; ++g) {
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

    std::string e_mq = elf("moear_qkv"), e_va = elf("verify_attn"), e_xo = elf("xgpu_o"),
                e_dm = elf("dense_mlp"), e_pl = elf("persistent"), e_dfm = elf("draft_mlp"),
                e_dh = elf("draft_head"), e_tp4 = elf("tp4_moe"), e_ep4 = elf("ep4_moe"),
                e_xg = elf("xgmi"), e_gl = elf("aql_switch");
    int rc = fn_full4g_init_(
        e_mq.c_str(), e_va.c_str(), e_xo.c_str(), e_dm.c_str(), e_pl.c_str(),
        e_dfm.c_str(), e_dh.c_str(), e_tp4.c_str(), e_ep4.c_str(), e_xg.c_str(), e_gl.c_str());
    if (rc != 0) {
        throw std::runtime_error("full4g_init failed with rc=" + std::to_string(rc));
    }

    profile_ms_ = fn_full4g_profile_ms_();
    bool all_aid_ok = true;
    for (int g = 0; g < 4; ++g) {
        fn_full4g_get_ep4_ipc_(g, &ep4_ipcs_[g]);
        fn_full4g_get_xcc_peer_map_(g, xcc_maps_[g]);
        int cnt[4] = {0, 0, 0, 0};
        for (int x = 0; x < 8; ++x) {
            int p = xcc_maps_[g][x];
            if (p < -1 || p >= 4 || p == g) { all_aid_ok = false; break; }
            cnt[(p >= 0) ? p : g]++;
        }
        for (int b = 0; b < 4; ++b) {
            if (cnt[b] != 2) all_aid_ok = false;
        }
    }
    ep4_aid_routing_valid_ = all_aid_ok;

    fn_full4g_get_decode_gate_ptrs_(d_decode_active_, d_gate_stats_);

    // Fetch auto-profiled per-GPU 3-axis spatial CU-mask plan and instantiate disjoint CU-masked HIP streams!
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
        bool all_streams_ok = true;
        for (int g = 0; g < 4; ++g) {
            (void)hipSetDevice(g);
            if (hipExtStreamCreateWithCUMask(&spatial_exp_streams_[g], static_cast<uint32_t>(sp_abi.mask_words), sp_abi.decode_mask_per_gpu[g]) != hipSuccess ||
                hipExtStreamCreateWithCUMask(&spatial_bulk_streams_[g], static_cast<uint32_t>(sp_abi.mask_words), sp_abi.bulk_mask_per_gpu[g]) != hipSuccess ||
                hipExtStreamCreateWithCUMask(&spatial_bulk_comm_streams_[g], static_cast<uint32_t>(sp_abi.mask_words), sp_abi.bulk_mask_per_gpu[g]) != hipSuccess) {
                all_streams_ok = false;
                break;
            }
            rocblas_create_handle(&spatial_exp_blas_[g]);
            rocblas_set_stream(spatial_exp_blas_[g], spatial_exp_streams_[g]);
            rocblas_create_handle(&spatial_bulk_blas_[g]);
            rocblas_set_stream(spatial_bulk_blas_[g], spatial_bulk_streams_[g]);
        }
        bool wide_ok = (sp_abi.wide_valid != 0);
        if (all_streams_ok && wide_ok) {
            for (int g = 0; g < 4; ++g) {
                (void)hipSetDevice(g);
                if (hipExtStreamCreateWithCUMask(&spatial_wide_exp_streams_[g], static_cast<uint32_t>(sp_abi.mask_words), sp_abi.wide_decode_mask_per_gpu[g]) != hipSuccess ||
                    hipExtStreamCreateWithCUMask(&spatial_wide_bulk_streams_[g], static_cast<uint32_t>(sp_abi.mask_words), sp_abi.wide_bulk_mask_per_gpu[g]) != hipSuccess ||
                    hipExtStreamCreateWithCUMask(&spatial_wide_bulk_comm_streams_[g], static_cast<uint32_t>(sp_abi.mask_words), sp_abi.wide_bulk_mask_per_gpu[g]) != hipSuccess) {
                    wide_ok = false;
                    break;
                }
                rocblas_create_handle(&spatial_wide_exp_blas_[g]);
                rocblas_set_stream(spatial_wide_exp_blas_[g], spatial_wide_exp_streams_[g]);
                rocblas_create_handle(&spatial_wide_bulk_blas_[g]);
                rocblas_set_stream(spatial_wide_bulk_blas_[g], spatial_wide_bulk_streams_[g]);
            }
        }
        (void)hipSetDevice(0);
        if (all_streams_ok) {
            spatial_plan_.valid = true;
            spatial_plan_.total_cus = sp_abi.total_cus;
            spatial_plan_.decode_cus = sp_abi.decode_cus;
            spatial_plan_.bulk_cus = sp_abi.bulk_cus;
            spatial_plan_.mask_words = sp_abi.mask_words;
            for (int w = 0; w < 16; ++w) {
                spatial_plan_.decode_mask[w] = sp_abi.decode_mask[w];
                spatial_plan_.bulk_mask[w] = sp_abi.bulk_mask[w];
            }
            for (int g = 0; g < 8; ++g) {
                for (int w = 0; w < 16; ++w) {
                    spatial_plan_.decode_mask_per_gpu[g][w] = sp_abi.decode_mask_per_gpu[g][w];
                    spatial_plan_.bulk_mask_per_gpu[g][w] = sp_abi.bulk_mask_per_gpu[g][w];
                    spatial_plan_.wide_decode_mask_per_gpu[g][w] = sp_abi.wide_decode_mask_per_gpu[g][w];
                    spatial_plan_.wide_bulk_mask_per_gpu[g][w] = sp_abi.wide_bulk_mask_per_gpu[g][w];
                }
            }
            spatial_plan_.decode_overhead = sp_abi.decode_overhead;
            spatial_plan_.overlap_ratio = sp_abi.overlap_ratio;
            spatial_plan_.wide_valid = wide_ok;
            spatial_plan_.wide_decode_cus = sp_abi.wide_decode_cus;
            spatial_plan_.wide_bulk_cus = sp_abi.wide_bulk_cus;
            spatial_plan_.wide_decode_overhead = sp_abi.wide_decode_overhead;
            spatial_plan_.wide_overlap_ratio = sp_abi.wide_overlap_ratio;
            spatial_plan_.compute_dec_ovh = sp_abi.compute_dec_ovh;
            spatial_plan_.hbm_dec_ovh = sp_abi.hbm_dec_ovh;
            spatial_plan_.hbm_nt_dec_ovh = sp_abi.hbm_nt_dec_ovh;
            spatial_plan_.xgmi_dec_ovh = sp_abi.xgmi_dec_ovh;
            spatial_plan_.nt_bypass_helps_mall = (sp_abi.nt_bypass_helps_mall != 0);
            spatial_plan_.gate_hbm_phase_during_decode = (sp_abi.gate_hbm_phase_during_decode != 0);
            spatial_plan_.gate_xgmi_phase_during_decode = (sp_abi.gate_xgmi_phase_during_decode != 0);
        }
    }
    initialized_ = true;
}

void AqlRuntime::reset_programs() { fn_full4g_reset_(); }

void AqlRuntime::add_op(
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

void AqlRuntime::finalize_programs() {
    int rc = fn_full4g_finalize_();
    if (rc != 0) throw std::runtime_error("full4g_finalize_programs failed: rc=" + std::to_string(rc));
}

double AqlRuntime::run_express_burst(int n_steps, ExecutionLane lane) {
    double ms = 0.0;
    int use_sp = 0;
    if (lane == ExecutionLane::SpatialExpressWide && spatial_plan_.wide_valid) use_sp = 2;
    else if ((lane == ExecutionLane::SpatialExpress || lane == ExecutionLane::SpatialExpressWide) && spatial_plan_.valid) use_sp = 1;
    int rc = fn_full4g_run_express_burst_ex_(n_steps, use_sp, &ms);
    if (rc != 0) throw std::runtime_error("full4g_run_express_burst failed: rc=" + std::to_string(rc));
    return ms;
}

void AqlRuntime::update_op_karg(
    int gpu, int op_idx, const void* arg_ptr, int arg_bytes,
    bool is_bulk, int cov5_off) {
    int rc = fn_full4g_update_op_karg_(gpu, is_bulk ? 1 : 0, op_idx, arg_ptr, arg_bytes, cov5_off);
    if (rc != 0) {
        throw std::runtime_error(
            "full4g_update_op_karg failed: gpu=" + std::to_string(gpu) +
            " op_idx=" + std::to_string(op_idx) + " rc=" + std::to_string(rc));
    }
}

void AqlRuntime::submit_bulk_async() {
    int rc = fn_full4g_submit_bulk_async_();
    if (rc != 0) throw std::runtime_error("full4g_submit_bulk_async failed: rc=" + std::to_string(rc));
}

bool AqlRuntime::bulk_done() const {
    return fn_full4g_bulk_done_() != 0;
}

void AqlRuntime::wait_bulk() {
    int rc = fn_full4g_wait_bulk_();
    if (rc != 0) throw std::runtime_error("full4g_wait_bulk failed: rc=" + std::to_string(rc));
}

int AqlRuntime::launch_tp4_ar_bf16(
    int M, uint16_t* const in_ptrs[4], uint16_t* const out_ptrs[4],
    hipStream_t const streams[4]) const {
    if (!initialized_ || !in_ptrs || !out_ptrs || M < 0) return -1;
    if (M == 0) return 0;

    hipStream_t const* sts = streams ? streams : streams_;
    for (int g = 0; g < 4; ++g) {
        if (!in_ptrs[g] || !out_ptrs[g]) return -1;
        (void)hipSetDevice(g);
        if (sts[g]) {
            hipError_t e = hipStreamSynchronize(sts[g]);
            if (e != hipSuccess) return -4;
        }
    }

    uint64_t in_u64[4];
    uint64_t out_u64[4];
    for (int g = 0; g < 4; ++g) {
        in_u64[g] = reinterpret_cast<uint64_t>(in_ptrs[g]);
        out_u64[g] = reinterpret_cast<uint64_t>(out_ptrs[g]);
    }
    return fn_full4g_run_tp4_ar_bf16_(M, in_u64, out_u64);
}

int AqlRuntime::run_tp4_ar_bf16(
    int M, uint16_t* const in_ptrs[4], uint16_t* const out_ptrs[4]) const {
    return launch_tp4_ar_bf16(M, in_ptrs, out_ptrs, streams_);
}

size_t AqlRuntime::moear_ipc_bytes() const { return fn_mq_ipc_(); }
size_t AqlRuntime::xgpu_o_ipc_bytes() const { return fn_xo_ipc_(); }
size_t AqlRuntime::draft_head_ipc_bytes() const { return fn_dh_ipc_(); }
size_t AqlRuntime::draft_head_part_bytes() const { return fn_dh_part_(); }
size_t AqlRuntime::tv_i8_ipc_bytes() const { return fn_tv_ipc_(); }
size_t AqlRuntime::prefill_ar_ipc_bytes() const { return fn_pfar_ipc_(); }

int AqlRuntime::launch_moear_qkv(const MoearQkvParams& p, hipStream_t s) const { return fn_mq_launch_(&p, s); }
int AqlRuntime::launch_verify_attn(const VerifyAttnParams& p, hipStream_t s) const { return fn_va_launch_(&p, s); }
int AqlRuntime::launch_swa128_prefill(const SwaPrefillParams& p, hipStream_t s) const { return fn_swa_prefill_launch_(&p, s); }
int AqlRuntime::launch_xgpu_o(const XgpuOParams& p, hipStream_t s) const { return fn_xo_launch_(&p, s); }
int AqlRuntime::launch_persistent_layer(const PersistentLayerParams& p, hipStream_t s) const { return fn_pl_launch_(&p, s); }
int AqlRuntime::launch_fc5120(const XgpuOParams& p, hipStream_t s) const { return fn_fc5120_launch_(&p, s); }
int AqlRuntime::launch_draft_linear_k4096(const void* x, const void* w_pack, void* out, int M, int N, hipStream_t s) const {
    return fn_linear_k4096_launch_(x, w_pack, out, M, N, s);
}
int AqlRuntime::launch_draft_qkv_rope_kv(const DraftQkvArgs& a, hipStream_t s) const {
    return fn_draft_qkv_launch_(
        a.x, a.w_pack, a.q_weight, a.k_weight, a.cos_sin_cache,
        a.positions, a.kv_loc, a.q_out, a.k_cache, a.v_cache,
        a.head_buf, a.cnt, a.M, a.NHQ, a.NHK, a.rotary_dim, a.eps,
        a.q_stride_tok, a.q_stride_head, a.k_stride_tok, a.k_stride_head,
        a.v_stride_tok, a.v_stride_head, a.bf16_table, a.pos_i64, a.loc_i64, s);
}
int AqlRuntime::launch_draft_mlp_fp8(const DraftMlpFp8Params& p, hipStream_t s) const {
    return fn_draft_mlp_launch_(&p, s);
}
int AqlRuntime::launch_draft_head(const DraftHeadParams& p, hipStream_t s) const {
    return fn_draft_head_launch_(&p, s);
}
int AqlRuntime::launch_dense_mlp(const DenseMlpParams& p, hipStream_t s) const { return fn_dm_launch_(&p, s); }
int AqlRuntime::launch_moe_v17(const V17MoeParams& p, hipStream_t s) const { return fn_moe_v17_launch_(&p, s); }
int AqlRuntime::launch_moe_router_only(const V17MoeParams& p, hipStream_t s) const { return fn_moe_router_only_launch_(&p, s); }
int AqlRuntime::launch_ep4_moe_v17(const V17MoeParams& p, hipStream_t s) const { return fn_ep4_moe_v17_launch_(&p, s); }
int AqlRuntime::preshuffle_moe_v16_pair(
    const void* w13, const void* s13, void* w13_v14,
    const void* w2, const void* s2, void* w2_v14, int E_cnt, hipStream_t s) const {
    return fn_moe_preshuffle_v16_(w13, s13, w13_v14, w2, s2, w2_v14, E_cnt, s);
}
int AqlRuntime::preshuffle_ep4_moe_v16_pair(
    const void* w13, const void* s13, void* w13_v14,
    const void* w2, const void* s2, void* w2_v14, int E_cnt, hipStream_t s) const {
    return fn_ep4_moe_preshuffle_v16_(w13, s13, w13_v14, w2, s2, w2_v14, E_cnt, s);
}
int AqlRuntime::preshuffle_moe_router(const void* rw, void* rwp, hipStream_t s) const {
    return fn_moe_preshuffle_router_(rw, rwp, s);
}
int AqlRuntime::launch_ep4_dispatch_fp8(const Ep4Params& p, int grid_wgs, hipStream_t s) const {
    return fn_ep4_disp_fp8_launch_(&p, grid_wgs, s);
}
int AqlRuntime::launch_ep4_combine_bf16(const Ep4Params& p, int grid_wgs, hipStream_t s) const {
    return fn_ep4_comb_bf16_launch_(&p, grid_wgs, s);
}
int AqlRuntime::launch_ep4_combine_fp8(const Ep4Params& p, int grid_wgs, hipStream_t s) const {
    return fn_ep4_comb_fp8_launch_(&p, grid_wgs, s);
}
int AqlRuntime::launch_ep4_dispatch_fp8_eo(const Ep4FusedParams& p, int grid_wgs, hipStream_t s) const {
    return fn_ep4_disp_fp8_eo_launch_(&p, grid_wgs, s);
}
int AqlRuntime::launch_ep4_combine_f16_fp8(const Ep4FusedParams& p, int grid_wgs, hipStream_t s) const {
    return fn_ep4_comb_f16_fp8_launch_(&p, grid_wgs, s);
}
int AqlRuntime::launch_prefill_ar(const PrefillArParams& p, hipStream_t s) const {
    return fn_pfar_launch_(&p, s);
}

int AqlRuntime::launch_rope_kv(
    const void* qkv, const void* positions, const void* cos_sin_cache, const void* locations,
    void* q_out, void* k_cache, void* v_cache,
    int M, int num_q_heads, int num_kv_heads, int rotary_dim,
    int64_t k_stride0, int64_t v_stride0, float v_scale, int cos_sin_bf16, hipStream_t s) const {
    return fn_rkv_launch_(
        qkv, positions, cos_sin_cache, locations, q_out, k_cache, v_cache,
        M, num_q_heads, num_kv_heads, rotary_dim, k_stride0, v_stride0, v_scale, cos_sin_bf16, s);
}
int AqlRuntime::launch_rope_kv_ex(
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

namespace {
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
}  // namespace

int AqlRuntime::launch_fmha_v3_causal_group(
    int gpu,
    const void* q, const void* k, const void* v, void* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_k,
    int bs, int max_seqlen_q, int max_seqlen_k, int nq, int nkv,
    float sm_scale, hipStream_t s) const {
    if (!fmha_v3_ready_ || gpu < 0 || gpu >= 4 || !fmha_v3_fn_[gpu]) return -1;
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

namespace {

// Best effort only. Hold a nonblocking file lock, never trust a foreign /tmp
// file, and never use an opaque algorithm across library or format versions.
class LtDiskEntry {
    struct Header { uint64_t magic; int hip, lt; };
    struct Record { uint64_t key; int32_t heur_idx; int32_t _pad; };
    int fd_ = -1;
    off_t offset_ = -1;
    uint64_t key_;
public:
    explicit LtDiskEntry(uint64_t key) : key_(key) {}
    ~LtDiskEntry() { if (fd_ >= 0) close(fd_); }

    bool load(int gpu, hipblasLtHandle_t handle, int32_t& heur_idx) {
        hipDeviceProp_t prop{};
        Header version{0x4c54494458303002ULL, 0, 0};  // v2: stores safe heuristic index (0..15)
        if (hipGetDeviceProperties(&prop, gpu) != hipSuccess ||
            std::strncmp(prop.gcnArchName, "gfx942", 6) != 0 ||
            (prop.gcnArchName[6] && prop.gcnArchName[6] != ':') ||
            hipRuntimeGetVersion(&version.hip) != hipSuccess ||
            hipblasLtGetVersion(handle, &version.lt) != HIPBLAS_STATUS_SUCCESS) return false;
        fd_ = open("/tmp/laminar_lt_cache_gfx942.bin",
                   O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        struct stat st{};
        if (fd_ < 0 || fstat(fd_, &st) || !S_ISREG(st.st_mode) ||
            st.st_uid != geteuid() || (st.st_mode & 0077) || st.st_nlink != 1 ||
            flock(fd_, LOCK_EX | LOCK_NB) != 0) return false;
        Header old{};
        constexpr off_t start = sizeof(Header), stride = sizeof(Record);
        if (pread(fd_, &old, sizeof(old), 0) != sizeof(old) || old.magic != version.magic ||
            old.hip != version.hip || old.lt != version.lt || (st.st_size - start) % stride ||
            st.st_size > start + 65536 * stride) {
            if (ftruncate(fd_, 0) == 0 && pwrite(fd_, &version, sizeof(version), 0) == sizeof(version))
                offset_ = start;
            return false;
        }
        for (off_t pos = start; pos < st.st_size;) {
            Record records[64];
            const size_t bytes = std::min<off_t>(sizeof(records), st.st_size - pos);
            if (pread(fd_, records, bytes, pos) != static_cast<ssize_t>(bytes)) return false;
            for (size_t i = 0; i < bytes / sizeof(Record); ++i) {
                if (records[i].key == key_) {
                    heur_idx = records[i].heur_idx;
                    offset_ = pos + i * stride;
                    return true;
                }
            }
            pos += bytes;
        }
        offset_ = st.st_size;
        return false;
    }

    void save(int32_t heur_idx) const {
        const Record record{key_, heur_idx, 0};
        if (offset_ >= 0 && pwrite(fd_, &record, sizeof(record), offset_) != sizeof(record))
            return;
    }
};

struct LtTimers {
    hipEvent_t start = nullptr, stop = nullptr;
    ~LtTimers() {
        if (start) (void)hipEventDestroy(start);
        if (stop) (void)hipEventDestroy(stop);
    }
};

}  // namespace

int AqlRuntime::gemm_fp8_scaled_nt(
    int gpu, int M, int N, int K,
    const uint8_t* A_fp8, const float* scale_a,
    const uint8_t* B_fp8, const float* scale_b,
    uint16_t* C_bf16, hipStream_t s, bool use_bulk_ws) const {
    return gemm_lt_nt(gpu, M, N, K, HIP_R_8F_E4M3_FNUZ, A_fp8, scale_a, B_fp8, scale_b,
                      C_bf16, s, use_bulk_ws);
}

int AqlRuntime::gemm_bf16_nt(
    int gpu, int M, int N, int K,
    const uint16_t* A_bf16, const uint16_t* B_bf16, uint16_t* C_bf16,
    hipStream_t s, bool use_bulk_ws) const {
    return gemm_lt_nt(gpu, M, N, K, HIP_R_16BF, A_bf16, nullptr, B_bf16, nullptr,
                      C_bf16, s, use_bulk_ws);
}

int AqlRuntime::gemm_lt_nt(
    int gpu, int M, int N, int K, hipDataType dtype,
    const void* A, const float* scale_a, const void* B, const float* scale_b,
    uint16_t* C, hipStream_t s, bool use_bulk_ws) const {
    constexpr int limit = 1 << 21;
    if (gpu < 0 || gpu >= 4 || !blaslt_[gpu] || M <= 0 || M >= limit ||
        N <= 0 || N >= limit || K <= 0 || K >= limit) return -1;
    const bool bf16 = dtype == HIP_R_16BF;
    const uint64_t key = (uint64_t(bf16) << 63) | (uint64_t(M) << 42) | (uint64_t(N) << 21) | K;
    const float alpha = 1.0f, beta = 0.0f;
    void* ws = use_bulk_ws ? bulk_lt_ws_[gpu] : lt_ws_[gpu];
    auto handle = blaslt_[gpu];

    std::lock_guard plan_lock(lt_plan_mu_[gpu]);
    auto& plans = lt_plan_cache_[gpu];
    auto [it, fresh] = plans.try_emplace(key);
    auto& p = it->second;
    auto attr = [&](auto id, auto value) {
        return hipblasLtMatmulDescSetAttribute(p.desc, id, &value, sizeof(value)) == HIPBLAS_STATUS_SUCCESS;
    };
    // Column-major B^T * A interprets the output as a row-major M x N matrix.
    if (fresh &&
        (hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
         !attr(HIPBLASLT_MATMUL_DESC_TRANSA, HIPBLAS_OP_T) ||
         !attr(HIPBLASLT_MATMUL_DESC_TRANSB, HIPBLAS_OP_N) ||
         (!bf16 && (!attr(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F) ||
                    !attr(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F))) ||
         hipblasLtMatrixLayoutCreate(&p.layA, dtype, K, N, K) != HIPBLAS_STATUS_SUCCESS ||
         hipblasLtMatrixLayoutCreate(&p.layB, dtype, K, M, K) != HIPBLAS_STATUS_SUCCESS ||
         hipblasLtMatrixLayoutCreate(&p.layC, HIP_R_16BF, N, M, N) != HIPBLAS_STATUS_SUCCESS)) {
        plans.erase(it);
        return -2;
    }
    if (!bf16 && (!attr(HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, scale_b) ||
                  !attr(HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, scale_a))) return -2;
    auto run = [&](const hipblasLtMatmulAlgo_t& algo) {
        return hipblasLtMatmul(handle, p.desc, &alpha, B, p.layA, A, p.layB, &beta,
                               C, p.layC, C, p.layC, &algo, ws, lt_ws_bytes_, s);
    };

    if (!p.tuned) {
        std::lock_guard tune_lock(lt_tune_mu_);
        if (auto best = lt_best_algo_cache_.find(key); best != lt_best_algo_cache_.end()) {
            p.algo = best->second;
            p.tuned = true;
        } else {
            hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
            if (hipStreamIsCapturing(s, &capture) != hipSuccess ||
                capture == hipStreamCaptureStatusInvalidated) return -3;
            const char* env = std::getenv("LAMINAR_LT_AUTOTUNE");
            // Empirically verified shapes where top-16 hipBLASLt beats heur[0] by >=5% on gfx942
            // (all other shapes already hit 1.00x at heur[0]; avoids multi-second stalls on dynamic M!):
            const bool high_gain_shape =
                (bf16 && M <= 512 && (M % 64 == 0)) ||
                (!bf16 && M == 256 && (N == 13568 || K == 16384 || N == 152576)) ||
                (!bf16 && (M == 4096 || M == 8192) && (N == 3392 || N == 8192));
            const bool tune = capture == hipStreamCaptureStatusNone &&
                              (!env || std::strcmp(env, "0")) &&
                              (high_gain_shape || (env && std::strcmp(env, "all") == 0));
            LtDiskEntry disk(key);
            int32_t cached_idx = -1;
            const bool has_disk_idx = tune && disk.load(gpu, handle, cached_idx) && cached_idx >= 0 && cached_idx < 16;
            if (tune || !p.has_algo) {
                hipblasLtMatmulPreference_t pref = nullptr;
                if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) return -3;
                hipblasLtMatmulHeuristicResult_t hrs[16];
                int count = 0;
                auto st = hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                                &lt_ws_bytes_, sizeof(lt_ws_bytes_));
                if (st == HIPBLAS_STATUS_SUCCESS)
                    st = hipblasLtMatmulAlgoGetHeuristic(handle, p.desc, p.layA, p.layB, p.layC, p.layC,
                                                         pref, tune ? 16 : 1, hrs, &count);
                hipblasLtMatmulPreferenceDestroy(pref);
                if (st != HIPBLAS_STATUS_SUCCESS || count == 0) return -3;
                if (has_disk_idx && cached_idx < count &&
                    hrs[cached_idx].state == HIPBLAS_STATUS_SUCCESS &&
                    hrs[cached_idx].workspaceSize <= lt_ws_bytes_) {
                    p.algo = hrs[cached_idx].algo;
                    p.has_algo = true;
                    p.tuned = true;
                } else {
                    LtTimers events;
                    if (tune && (hipEventCreate(&events.start) != hipSuccess ||
                                 hipEventCreate(&events.stop) != hipSuccess)) return -3;
                    float best_ms = std::numeric_limits<float>::infinity();
                    int32_t best_idx = -1;
                    for (int i = 0; i < count; ++i) {
                        auto& h = hrs[i];
                        if (h.state != HIPBLAS_STATUS_SUCCESS || h.workspaceSize > lt_ws_bytes_) continue;
                        if (!tune) {
                            p.algo = h.algo;
                            p.has_algo = true;
                            break;
                        }
                        // beta is zero: each trial overwrites C; always launch the winner once more below.
                        if (run(h.algo) != HIPBLAS_STATUS_SUCCESS) continue;
                        if (hipEventRecord(events.start, s) != hipSuccess) return -3;
                        int j = 0;
                        for (; j < 4 && run(h.algo) == HIPBLAS_STATUS_SUCCESS; ++j) {}
                        if (j != 4) continue;
                        float ms = 0;
                        if (hipEventRecord(events.stop, s) != hipSuccess || hipEventSynchronize(events.stop) != hipSuccess ||
                            hipEventElapsedTime(&ms, events.start, events.stop) != hipSuccess) return -3;
                        if (ms < best_ms) {
                            best_ms = ms;
                            best_idx = i;
                            p.algo = h.algo;
                        }
                    }
                    if (tune) {
                        if (best_idx < 0) return -3;
                        p.has_algo = true;
                        p.tuned = true;
                        disk.save(best_idx);
                    } else if (!p.has_algo) {
                        return -3;
                    }
                }
            }
            if (p.tuned) lt_best_algo_cache_.emplace(key, p.algo);
        }
    }
    return run(p.algo) == HIPBLAS_STATUS_SUCCESS ? 0 : -4;
}

}  // namespace laminar::rt
