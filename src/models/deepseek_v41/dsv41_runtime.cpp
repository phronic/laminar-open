// SPDX-License-Identifier: Apache-2.0
#include "laminar/models/deepseek_v41/dsv41_runtime.hpp"

#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>

namespace laminar::dsv41 {

namespace {

void* must_dlopen(const std::string& path) {
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        throw std::runtime_error("DeepSeekV41Runtime: dlopen(" + path + ") failed: " + std::string(dlerror()));
    }
    return h;
}

template <typename Fn>
void must_dlsym(void* h, const char* sym, Fn& out) {
    void* p = dlsym(h, sym);
    if (!p) {
        throw std::runtime_error(std::string("DeepSeekV41Runtime: dlsym(") + sym + ") failed: " + std::string(dlerror()));
    }
    out = reinterpret_cast<Fn>(p);
}

void check_abi(void* h, const char* size_sym, size_t expected, const char* name) {
    int (*fn)() = nullptr;
    must_dlsym(h, size_sym, fn);
    int actual = fn();
    if (static_cast<size_t>(actual) != expected) {
        throw std::runtime_error(
            std::string("DeepSeekV41Runtime ABI mismatch for ") + name +
            ": kernel=" + std::to_string(actual) + " vs host=" + std::to_string(expected));
    }
}

}  // namespace

DeepSeekV41Runtime::~DeepSeekV41Runtime() {
    shutdown_aql();
    auto close = [](void*& h) { if (h) { dlclose(h); h = nullptr; } };
    close(h_aql_);
    close(h_fp8_b32_);
    close(h_moe_);
    close(h_sparse_attn_);
    close(h_xgpu_);
    close(h_compress_);
    close(h_tv_w8a16_);
    close(h_aux_);
    close(h_markov_);
}

void DeepSeekV41Runtime::init(const std::string& kernel_dir, int tp_size) {
    if (initialized_) return;
    if (tp_size != 4 && tp_size != 8) {
        throw std::invalid_argument("DeepSeekV41Runtime supports tp_size 4 or 8, got " + std::to_string(tp_size));
    }
    tp_size_ = tp_size;
    namespace fs = std::filesystem;
    fs::path dir = fs::path(kernel_dir) / "deepseek_v41";
    const std::string tp8_sfx = (tp_size == 8) ? "_tp8" : "";

    auto p = [&](const std::string& name) { return (dir / ("libdsv41_" + name + ".so")).string(); };

    h_fp8_b32_ = must_dlopen(p("fp8_block32" + tp8_sfx));
    h_moe_ = must_dlopen(p("mxfp4_moe"));
    h_sparse_attn_ = must_dlopen(p("sparse_attn"));
    h_xgpu_ = must_dlopen(p("xgpu_o_mhc"));
    h_compress_ = must_dlopen(p("compress_index"));
    h_tv_w8a16_ = must_dlopen(p("tv_w8a16" + tp8_sfx));
    h_aux_ = must_dlopen(p("aux_fused" + tp8_sfx));
    h_markov_ = must_dlopen(p("markov_draft" + tp8_sfx));

    // Verify exact C ABI sizes against host structs!
    check_abi(h_fp8_b32_, "dsv41_fp8_b32_linear_params_size", sizeof(Fp8B32LinearParams), "Fp8B32LinearParams");
    check_abi(h_fp8_b32_, "dsv41_fp8_b32_wqb_rope_params_size", sizeof(Fp8B32WqBRopeParams), "Fp8B32WqBRopeParams");
    check_abi(h_fp8_b32_, "dsv41_fp8_b32_attn_front_fused_params_size", sizeof(Fp8B32AttnFrontFusedParams), "Fp8B32AttnFrontFusedParams");
    check_abi(h_fp8_b32_, "dsv41_fp8_b32_attn_front_sa_m1_params_size", sizeof(Fp8B32AttnFrontSaM1Params), "Fp8B32AttnFrontSaM1Params");
    check_abi(h_fp8_b32_, "dsv41_fp8_b32_shared_mlp_params_size", sizeof(Fp8B32SharedMlpParams), "Fp8B32SharedMlpParams");
    check_abi(h_fp8_b32_, "dsv41_bf16_lm_head_params_size", sizeof(Fp8B32Bf16LmHeadParams), "Fp8B32Bf16LmHeadParams");

    check_abi(h_moe_, "dsv41_moe_grouped_params_size", sizeof(MoeGroupedParams), "MoeGroupedParams");
    check_abi(h_moe_, "dsv41_moe_fused_ar_mhc_params_size", sizeof(MoeFusedArMhcParams), "MoeFusedArMhcParams");
    check_abi(h_moe_, "dsv41_layer_tail_params_size", sizeof(MoeLayerTailAttnParams), "MoeLayerTailAttnParams");
    check_abi(h_moe_, "dsv41_cross_next_af_params_size", sizeof(MoeNextAttnFrontParams), "MoeNextAttnFrontParams");

    check_abi(h_sparse_attn_, "dsv41_sparse_attn_params_size", sizeof(SparseAttnParams), "SparseAttnParams");

    check_abi(h_xgpu_, "dsv41_xgpu_o_mhc_inv_rope_fp8_params_size", sizeof(XgpuInvRopeWoAFp8Params), "XgpuInvRopeWoAFp8Params");
    check_abi(h_xgpu_, "dsv41_xgpu_o_mhc_wob_mhc_norm_params_size", sizeof(XgpuWoBMhcNormParams4), "XgpuWoBMhcNormParams4");
    check_abi(h_xgpu_, "dsv41_xgpu_o_mhc_ar_mhc_params_size", sizeof(XgpuArMhcParams4), "XgpuArMhcParams4");

    check_abi(h_compress_, "dsv41_c1_params_size", sizeof(C1Params), "C1Params");
    check_abi(h_compress_, "dsv41_c2_params_size", sizeof(C2Params), "C2Params");
    check_abi(h_compress_, "dsv41_c1_fused_params_size", sizeof(C1FusedParams), "C1FusedParams");
    check_abi(h_compress_, "dsv41_c2_fused_params_size", sizeof(C2FusedParams), "C2FusedParams");
    check_abi(h_compress_, "dsv41_idx_qw_params_size", sizeof(IdxQWParams), "IdxQWParams");
    check_abi(h_compress_, "rad_idx_wqb_qw_params_size", sizeof(RadIdxWqbQwParams), "RadIdxWqbQwParams");
    check_abi(h_compress_, "rad_idx_logits_params_size", sizeof(RadIdxLogitsParams), "RadIdxLogitsParams");
    check_abi(h_compress_, "rad_idx_topk_params_size", sizeof(RadParallelTopKV3Params), "RadParallelTopKV3Params");
    check_abi(h_compress_, "rad_idx_1launch_params_size", sizeof(RadIdx1LaunchParams), "RadIdx1LaunchParams");

    check_abi(h_tv_w8a16_, "dsv41_tv_w8a16_params_size", sizeof(TvW8A16Params), "TvW8A16Params");

    if (tp_size == 4) {
        check_abi(h_aux_, "dsv41_aux_embed_params_size", sizeof(AuxEmbedXgmiHcParams4), "AuxEmbedXgmiHcParams4");
        check_abi(h_aux_, "dsv41_aux_engram_params_size", sizeof(AuxEngramGatherXgmiParams4), "AuxEngramGatherXgmiParams4");
        check_abi(h_aux_, "dsv41_aux_engram_gate_params_size", sizeof(AuxEngramGateXgmiParams4), "AuxEngramGateXgmiParams4");
        check_abi(h_aux_, "dsv41_aux_sharded_accept_params_size", sizeof(AuxDsparkShardedAcceptXgmiParams4), "AuxDsparkShardedAcceptXgmiParams4");
        check_abi(h_markov_, "dsv41_markov_params_size", sizeof(MarkovDraftParams4), "MarkovDraftParams4");
    }
    check_abi(h_aux_, "dsv41_aux_mhc_combine_rmsnorm_params_size", sizeof(AuxMhcCombineRmsnormParams), "AuxMhcCombineRmsnormParams");
    check_abi(h_aux_, "dsv41_aux_commit_kv_params_size", sizeof(AuxDsparkCommitKv3StageParams), "AuxDsparkCommitKv3StageParams");

    // Bind function pointers
    must_dlsym(h_fp8_b32_, "dsv41_fp8_b32_linear_launch", fp8_b32_linear);
    must_dlsym(h_fp8_b32_, "dsv41_fp8_b32_wqb_rope_launch", fp8_b32_wqb_rope);
    must_dlsym(h_fp8_b32_, "dsv41_fp8_b32_attn_front_fused_launch", fp8_b32_attn_front_fused);
    must_dlsym(h_fp8_b32_, "dsv41_fp8_b32_attn_front_sa_m1_launch", fp8_b32_attn_front_sa_m1);
    must_dlsym(h_fp8_b32_, "dsv41_fp8_b32_shared_mlp_launch", fp8_b32_shared_mlp);
    must_dlsym(h_fp8_b32_, "dsv41_bf16_lm_head_launch", bf16_lm_head);
    must_dlsym(h_fp8_b32_, "dsv41_bf16_lm_head_pack_k128n", bf16_lm_head_pack_k128n);
    must_dlsym(h_fp8_b32_, "dsv41_fp8_b32_dequant_bf16", fp8_b32_dequant_bf16);

    must_dlsym(h_moe_, "dsv41_moe_preshuffle_grouped", moe_preshuffle_grouped);
    must_dlsym(h_moe_, "dsv41_moe_grouped_launch", moe_grouped);
    must_dlsym(h_moe_, "dsv41_moe_fused_ar_mhc_launch", moe_fused_ar_mhc);
    must_dlsym(h_moe_, "dsv41_layer_tail_persistent_launch", moe_layer_tail_persistent);
    must_dlsym(h_moe_, "dsv41_cross_tail_next_front_launch", moe_cross_tail_next_front);

    must_dlsym(h_sparse_attn_, "dsv41_sparse_attn_launch", sparse_attn);

    must_dlsym(h_xgpu_, "dsv41_xgpu_o_mhc_inv_rope_wo_a_fp8_launch", xgpu_inv_rope_wo_a_fp8);
    must_dlsym(h_xgpu_, "dsv41_xgpu_o_mhc_wob_mhc_norm_launch", xgpu_wob_mhc_norm);
    must_dlsym(h_xgpu_, "dsv41_xgpu_o_mhc_ar_mhc_launch", xgpu_ar_mhc);

    must_dlsym(h_compress_, "dsv41_c1_compress_launch", c1_compress);
    must_dlsym(h_compress_, "dsv41_c1_compress_1launch", c1_compress_1launch);
    must_dlsym(h_compress_, "dsv41_c2_compress_launch", c2_compress);
    must_dlsym(h_compress_, "dsv41_c2_compress_1launch", c2_compress_1launch);
    must_dlsym(h_compress_, "dsv41_idx_qw_launch", idx_qw);
    must_dlsym(h_compress_, "rad_idx_wqb_qw_launch", rad_idx_wqb_qw);
    must_dlsym(h_compress_, "rad_idx_logits_launch", rad_idx_logits);
    must_dlsym(h_compress_, "rad_idx_topk_launch", rad_idx_topk);
    must_dlsym(h_compress_, "rad_idx_1launch_launch", rad_idx_1launch);

    must_dlsym(h_tv_w8a16_, "dsv41_tv_w8a16_launch", tv_w8a16);

    must_dlsym(h_aux_, "dsv41_aux_embed_xgmi_hc_launch", aux_embed_xgmi_hc);
    must_dlsym(h_aux_, "dsv41_aux_dspark_commit_kv_3stage_launch", aux_dspark_commit_kv_3stage);
    must_dlsym(h_aux_, "dsv41_aux_engram_gather_xgmi_launch", aux_engram_gather_xgmi);
    must_dlsym(h_aux_, "dsv41_aux_engram_gate_xgmi_launch", aux_engram_gate_xgmi);
    must_dlsym(h_aux_, "dsv41_aux_mhc_combine_rmsnorm_launch", aux_mhc_combine_rmsnorm);
    must_dlsym(h_aux_, "dsv41_aux_dspark_sharded_accept_xgmi_launch", aux_dspark_sharded_accept_xgmi);

    must_dlsym(h_markov_, "dsv41_markov_draft_launch", markov_draft);

    // Query IPC sizes & scratch dimensions
    size_t (*get_sz)() = nullptr;
    int (*get_i)() = nullptr;
    must_dlsym(h_moe_, "dsv41_moe_ar_ipc_bytes", get_sz); moe_ar_ipc_bytes_ = get_sz();
    must_dlsym(h_xgpu_, "dsv41_xgpu_o_mhc_ipc_bytes", get_sz); xgpu_ipc_bytes_ = get_sz();
    must_dlsym(h_aux_, "dsv41_aux_ipc_bytes", get_sz); aux_ipc_bytes_ = get_sz();
    must_dlsym(h_aux_, "dsv41_aux_commit_kv_partial_f32", get_sz); commit_kv_partial_f32_ = get_sz();
    must_dlsym(h_aux_, "dsv41_aux_commit_kv_bank_u32", get_i); commit_kv_bank_u32_ = get_i();
    must_dlsym(h_aux_, "dsv41_aux_sharded_accept_scratch_u32", get_i); sharded_accept_scratch_u32_ = get_i();
    must_dlsym(h_aux_, "dsv41_aux_sharded_accept_flags_u32", get_i); sharded_accept_flags_u32_ = get_i();
    must_dlsym(h_tv_w8a16_, "dsv41_tv_w8a16_ipc_bytes", get_sz); tv_w8a16_ipc_bytes_ = get_sz();
    must_dlsym(h_markov_, "dsv41_markov_ipc_bytes", get_sz); markov_ipc_bytes_ = get_sz();
    must_dlsym(h_markov_, "dsv41_markov_part_u32", get_i); markov_part_u32_ = get_i();
    must_dlsym(h_markov_, "dsv41_markov_flags_u32", get_i); markov_flags_u32_ = get_i();

    // Collect guard setters
    num_guard_fns_ = 0;
    must_dlsym(h_fp8_b32_, "dsv41_fp8_b32_set_guard", guard_fns_[num_guard_fns_++]);
    must_dlsym(h_moe_, "dsv41_moe_set_guard", guard_fns_[num_guard_fns_++]);
    must_dlsym(h_xgpu_, "dsv41_xgpu_o_mhc_set_guard", guard_fns_[num_guard_fns_++]);
    must_dlsym(h_compress_, "dsv41_compress_index_set_guard", guard_fns_[num_guard_fns_++]);
    must_dlsym(h_tv_w8a16_, "dsv41_tv_w8a16_set_guard", guard_fns_[num_guard_fns_++]);
    must_dlsym(h_aux_, "dsv41_aux_set_guard", guard_fns_[num_guard_fns_++]);
    must_dlsym(h_markov_, "dsv41_markov_set_guard", guard_fns_[num_guard_fns_++]);

    initialized_ = true;
}

void DeepSeekV41Runtime::set_guard_record(void* pinned_guard_u32_32) {
    for (int i = 0; i < num_guard_fns_; ++i) {
        if (guard_fns_[i]) (void)guard_fns_[i](pinned_guard_u32_32);
    }
}

bool DeepSeekV41Runtime::init_aql(const std::string& kernel_dir, void* pinned_guard_u32_32) {
    if (aql_initialized_) return true;
    if (tp_size_ != 4) return false;
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(kernel_dir) / "deepseek_v41";
    const std::string so_path = (dir / "libdsv41_aql_switch.so").string();
    if (!fs::is_regular_file(so_path)) return false;
    if (!h_aql_) {
        h_aql_ = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h_aql_) return false;
        must_dlsym(h_aql_, "dsv41_aql_init", aql_init_fn);
        must_dlsym(h_aql_, "dsv41_aql_shutdown", aql_shutdown_fn);
        must_dlsym(h_aql_, "dsv41_aql_prog_create", aql_prog_create);
        must_dlsym(h_aql_, "dsv41_aql_prog_destroy", aql_prog_destroy);
        must_dlsym(h_aql_, "dsv41_aql_prog_add_op", aql_prog_add_op);
        must_dlsym(h_aql_, "dsv41_aql_prog_finalize", aql_prog_finalize);
        must_dlsym(h_aql_, "dsv41_aql_prog_launch_async", aql_prog_launch_async);
        must_dlsym(h_aql_, "dsv41_aql_wait", aql_wait);
        must_dlsym(h_aql_, "dsv41_aql_prog_run", aql_prog_run);
        must_dlsym(h_aql_, "dsv41_aql_is_done", aql_is_done);
        must_dlsym(h_aql_, "dsv41_aql_prog_num_ops", aql_prog_num_ops);
    }
    auto elf = [&](const char* name) { return (dir / name).string(); };
    const std::string p_aux  = elf("dsv41_aux_fused.elf");
    const std::string p_cmp  = elf("dsv41_compress_index.elf");
    const std::string p_fp8  = elf("dsv41_fp8_block32.elf");
    const std::string p_moe  = elf("dsv41_mxfp4_moe.elf");
    const std::string p_sa   = elf("dsv41_sparse_attn.elf");
    const std::string p_tv   = elf("dsv41_tv_w8a16.elf");
    const std::string p_mkv  = elf("dsv41_markov_draft.elf");
    const std::string p_glue = elf("dsv41_aql_switch.elf");
    for (const auto& p : {p_aux, p_cmp, p_fp8, p_moe, p_sa, p_tv, p_mkv, p_glue}) {
        if (!fs::is_regular_file(p)) return false;
    }
    int rc = aql_init_fn(
        p_aux.c_str(), p_cmp.c_str(), p_fp8.c_str(), p_moe.c_str(),
        p_sa.c_str(), p_tv.c_str(), p_mkv.c_str(), p_glue.c_str(),
        pinned_guard_u32_32);
    aql_initialized_ = (rc == 0);
    return aql_initialized_;
}

void DeepSeekV41Runtime::shutdown_aql() {
    if (aql_initialized_ && aql_shutdown_fn) {
        aql_shutdown_fn();
    }
    aql_initialized_ = false;
}

void DeepSeekV41Runtime::choose_sparse_attn_splits(
    int M, int K1, int K2, bool has_extra,
    int& bk1, int& bk2, int& splits1, int& splits2, int& fused_stage2) {
    if (!has_extra && K1 <= 192) {
        if (K1 <= 0) { bk1 = 64; bk2 = 64; splits1 = 0; splits2 = 0; fused_stage2 = 0; return; }
        if (K1 <= 16) { bk1 = K1; bk2 = K1; splits1 = 1; splits2 = 0; fused_stage2 = 0; return; }
        if (K1 == 192 && M <= 20) { bk1 = 16; bk2 = 16; splits1 = 12; splits2 = 0; fused_stage2 = 1; return; }
        if (K1 == 192 && M <= 48) { bk1 = 48; bk2 = 48; splits1 = 4; splits2 = 0; fused_stage2 = 1; return; }
        if (K1 == 128 && M > 24 && M <= 48) { bk1 = 32; bk2 = 32; splits1 = 4; splits2 = 0; fused_stage2 = 1; return; }
        if (M > 96) { bk1 = K1; bk2 = K1; splits1 = 1; splits2 = 0; fused_stage2 = 3; return; }
        int bk = (M <= 48) ? 16 : 32;
        int s1 = (K1 + bk - 1) / bk;
        bk1 = bk; bk2 = bk; splits1 = s1; splits2 = 0;
        fused_stage2 = (s1 > 1 && M * s1 <= 608) ? 1 : 0;
        return;
    }
    if (M >= 256) {
        bk1 = (K1 > 16) ? K1 : 16;
        bk2 = (K2 > 16) ? K2 : 16;
        splits1 = (K1 > 0) ? 1 : 0;
        splits2 = (has_extra && K2 > 0) ? 1 : 0;
        fused_stage2 = 3;
        return;
    }
    if (has_extra && K1 == 128 && K2 > 0 && M <= 48) {
        if (M <= 7)       { bk1 = 16; splits1 = 8; bk2 = 16; }
        else if (M <= 12) { bk1 = 16; splits1 = 8; bk2 = 32; }
        else if (M <= 24) { bk1 = 32; splits1 = 4; bk2 = 32; }
        else              { bk1 = 32; splits1 = 4; bk2 = 48; }
        splits2 = (K2 + bk2 - 1) / bk2;
        if (splits1 + splits2 <= 64 && M * (splits1 + splits2) <= 768) {
            fused_stage2 = 1;
            return;
        }
    }
    int bk = (M <= 24) ? 32 : ((M <= 48) ? 64 : 128);
    bk1 = bk; bk2 = bk;
    splits1 = (K1 > 0) ? ((K1 + bk - 1) / bk) : 0;
    splits2 = (has_extra && K2 > 0) ? ((K2 + bk - 1) / bk) : 0;
    fused_stage2 = ((splits1 + splits2) > 1 && M * (splits1 + splits2) <= 608) ? 1 : 0;
}

}  // namespace laminar::dsv41
