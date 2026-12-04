// SPDX-License-Identifier: Apache-2.0
#include "laminar/runtime/gpu_runtime.hpp"

// ROCm 7.2's extension header declares const-qualified scalar return types.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#include <hipblaslt/hipblaslt-ext.hpp>
#pragma GCC diagnostic pop

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace laminar::rt {

GpuRuntime::LtPlan::~LtPlan() {
    if (layA) hipblasLtMatrixLayoutDestroy(layA);
    if (layB) hipblasLtMatrixLayoutDestroy(layB);
    if (layC) hipblasLtMatrixLayoutDestroy(layC);
    if (desc) hipblasLtMatmulDescDestroy(desc);
}

GpuRuntime::~GpuRuntime() {
    for (int g = 0; g < num_gpus_; ++g) {
        (void)hipSetDevice(g);
        lt_plan_cache_[g].clear();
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

void GpuRuntime::init_devices(int num_gpus) {
    if (devices_initialized_) return;
    if (num_gpus < 1 || num_gpus > kMaxGpus) {
        throw std::invalid_argument("GpuRuntime num_gpus out of range: " + std::to_string(num_gpus));
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < num_gpus) {
        throw std::runtime_error(
            "Laminar requires >= " + std::to_string(num_gpus) +
            " AMD Instinct GPUs, found " + std::to_string(ndev));
    }
    num_gpus_ = num_gpus;

    for (int g = 0; g < num_gpus_; ++g) {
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
            hipMalloc(&bulk_lt_ws_[g], lt_ws_bytes_) != hipSuccess) {
            throw std::runtime_error("hipBLASLt initialization failed on GPU " + std::to_string(g));
        }
        for (int p = 0; p < num_gpus_; ++p) {
            if (p != g) (void)hipDeviceEnablePeerAccess(p, 0);
        }
    }
    (void)hipSetDevice(0);
    devices_initialized_ = true;
}

void GpuRuntime::apply_spatial_plan(const SpatialPartitionPlan& plan) {
    if (!devices_initialized_ || !plan.valid || plan.mask_words <= 0 || plan.mask_words > 16) return;
    bool all_streams_ok = true;
    for (int g = 0; g < num_gpus_; ++g) {
        (void)hipSetDevice(g);
        if (hipExtStreamCreateWithCUMask(&spatial_exp_streams_[g], static_cast<uint32_t>(plan.mask_words), plan.decode_mask_per_gpu[g]) != hipSuccess ||
            hipExtStreamCreateWithCUMask(&spatial_bulk_streams_[g], static_cast<uint32_t>(plan.mask_words), plan.bulk_mask_per_gpu[g]) != hipSuccess ||
            hipExtStreamCreateWithCUMask(&spatial_bulk_comm_streams_[g], static_cast<uint32_t>(plan.mask_words), plan.bulk_mask_per_gpu[g]) != hipSuccess) {
            all_streams_ok = false;
            break;
        }
        rocblas_create_handle(&spatial_exp_blas_[g]);
        rocblas_set_stream(spatial_exp_blas_[g], spatial_exp_streams_[g]);
        rocblas_create_handle(&spatial_bulk_blas_[g]);
        rocblas_set_stream(spatial_bulk_blas_[g], spatial_bulk_streams_[g]);
    }
    bool wide_ok = plan.wide_valid;
    if (all_streams_ok && wide_ok) {
        for (int g = 0; g < num_gpus_; ++g) {
            (void)hipSetDevice(g);
            if (hipExtStreamCreateWithCUMask(&spatial_wide_exp_streams_[g], static_cast<uint32_t>(plan.mask_words), plan.wide_decode_mask_per_gpu[g]) != hipSuccess ||
                hipExtStreamCreateWithCUMask(&spatial_wide_bulk_streams_[g], static_cast<uint32_t>(plan.mask_words), plan.wide_bulk_mask_per_gpu[g]) != hipSuccess ||
                hipExtStreamCreateWithCUMask(&spatial_wide_bulk_comm_streams_[g], static_cast<uint32_t>(plan.mask_words), plan.wide_bulk_mask_per_gpu[g]) != hipSuccess) {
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
        spatial_plan_ = plan;
        spatial_plan_.valid = true;
        spatial_plan_.wide_valid = wide_ok;
    }
}

namespace {
// Exact mirror of `RuntimeHwPlan` from `kernels/runtime/hw_profiler.hpp` for ABI-safe dlopen bridge.
struct RuntimeHwPlanAbi {
    int ndev = 0;
    int n_cus = 0;
    int num_xccs = 0;
    int cus_per_xcc = 0;
    int num_aids = 0;
    int aid_of_xcc[8][8] = {};
    int fast_lat_xcc[8][8] = {};
    int fast_bw_xcc[8][8] = {};
    int worst_lat_xcc[8][8] = {};
    int xcc_peer_map[8][8] = {};
    double lat_ns[8][8][8] = {};
    double bw_gbs[8][8][8] = {};
    uint32_t express_xcc_mask[8] = {};
    uint32_t compute_xcc_mask[8] = {};
    bool spatial_cu_mask_valid = false;
    int spatial_cu_mask_words = 0;
    int spatial_decode_cus = 0;
    int spatial_bulk_cus = 0;
    uint32_t spatial_decode_mask[16] = {};
    uint32_t spatial_bulk_mask[16] = {};
    uint32_t spatial_decode_mask_per_gpu[8][16] = {};
    uint32_t spatial_bulk_mask_per_gpu[8][16] = {};
    double spatial_decode_overhead = 1.0;
    double spatial_overlap_ratio = 1.0;
    bool spatial_wide_valid = false;
    int spatial_wide_decode_cus = 0;
    int spatial_wide_bulk_cus = 0;
    uint32_t spatial_wide_decode_mask_per_gpu[8][16] = {};
    uint32_t spatial_wide_bulk_mask_per_gpu[8][16] = {};
    double spatial_wide_decode_overhead = 1.0;
    double spatial_wide_overlap_ratio = 1.0;
    double spatial_compute_dec_ovh = 1.0;
    double spatial_hbm_dec_ovh = 1.0;
    double spatial_hbm_nt_dec_ovh = 1.0;
    double spatial_xgmi_dec_ovh = 1.0;
    bool nt_bypass_helps_mall = false;
    bool gate_hbm_phase_during_decode = false;
    bool gate_xgmi_phase_during_decode = false;
    double profile_ms = 0.0;
};
}  // namespace

bool GpuRuntime::run_hardware_autoprofile(const std::string& kernel_dir) {
    if (!devices_initialized_ || num_gpus_ <= 0) return false;
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    const std::string soname = (num_gpus_ == 8) ? "liblaminar_xgmi_tp8.so" : "liblaminar_xgmi.so";
    if (!kernel_dir.empty()) {
        candidates.push_back(fs::path(kernel_dir) / soname);
        candidates.push_back(fs::path(kernel_dir) / "liblaminar_xgmi.so");
    }
    char exe_buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        fs::path kdir = fs::path(exe_buf).parent_path() / "kernels";
        candidates.push_back(kdir / soname);
        candidates.push_back(kdir / "liblaminar_xgmi.so");
    }
    void* h = nullptr;
    for (const auto& p : candidates) {
        std::error_code ec;
        if (fs::exists(p, ec)) {
            h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (h) break;
        }
    }
    if (!h) return false;
    using AutoProfFn = int (*)(int, RuntimeHwPlanAbi*);
    auto fn = reinterpret_cast<AutoProfFn>(dlsym(h, "laminar_hw_autoprofile"));
    if (!fn) {
        dlclose(h);
        return false;
    }
    RuntimeHwPlanAbi raw{};
    int rc = fn(num_gpus_, &raw);
    dlclose(h);
    if (rc != 0 || raw.ndev != num_gpus_) return false;

    HardwareTopologyPlan out{};
    out.valid = true;
    out.num_gpus = raw.ndev;
    out.n_cus = raw.n_cus;
    out.num_xccs = raw.num_xccs;
    out.cus_per_xcc = raw.cus_per_xcc;
    out.num_aids = raw.num_aids;
    out.profile_ms = raw.profile_ms;
    std::memcpy(out.aid_of_xcc, raw.aid_of_xcc, sizeof(out.aid_of_xcc));
    std::memcpy(out.fast_lat_xcc, raw.fast_lat_xcc, sizeof(out.fast_lat_xcc));
    std::memcpy(out.fast_bw_xcc, raw.fast_bw_xcc, sizeof(out.fast_bw_xcc));
    std::memcpy(out.xcc_peer_map, raw.xcc_peer_map, sizeof(out.xcc_peer_map));
    out.aid_routing_valid = (raw.num_xccs == 8 && raw.num_aids >= 2);

    SpatialPartitionPlan sp{};
    sp.valid = raw.spatial_cu_mask_valid;
    sp.total_cus = raw.n_cus;
    sp.decode_cus = raw.spatial_decode_cus;
    sp.bulk_cus = raw.spatial_bulk_cus;
    sp.mask_words = raw.spatial_cu_mask_words;
    std::memcpy(sp.decode_mask, raw.spatial_decode_mask, sizeof(sp.decode_mask));
    std::memcpy(sp.bulk_mask, raw.spatial_bulk_mask, sizeof(sp.bulk_mask));
    std::memcpy(sp.decode_mask_per_gpu, raw.spatial_decode_mask_per_gpu, sizeof(sp.decode_mask_per_gpu));
    std::memcpy(sp.bulk_mask_per_gpu, raw.spatial_bulk_mask_per_gpu, sizeof(sp.bulk_mask_per_gpu));
    sp.decode_overhead = raw.spatial_decode_overhead;
    sp.overlap_ratio = raw.spatial_overlap_ratio;
    sp.wide_valid = raw.spatial_wide_valid;
    sp.wide_decode_cus = raw.spatial_wide_decode_cus;
    sp.wide_bulk_cus = raw.spatial_wide_bulk_cus;
    std::memcpy(sp.wide_decode_mask_per_gpu, raw.spatial_wide_decode_mask_per_gpu, sizeof(sp.wide_decode_mask_per_gpu));
    std::memcpy(sp.wide_bulk_mask_per_gpu, raw.spatial_wide_bulk_mask_per_gpu, sizeof(sp.wide_bulk_mask_per_gpu));
    sp.wide_decode_overhead = raw.spatial_wide_decode_overhead;
    sp.wide_overlap_ratio = raw.spatial_wide_overlap_ratio;
    sp.compute_dec_ovh = raw.spatial_compute_dec_ovh;
    sp.hbm_dec_ovh = raw.spatial_hbm_dec_ovh;
    sp.hbm_nt_dec_ovh = raw.spatial_hbm_nt_dec_ovh;
    sp.xgmi_dec_ovh = raw.spatial_xgmi_dec_ovh;
    sp.nt_bypass_helps_mall = raw.nt_bypass_helps_mall;
    sp.gate_hbm_phase_during_decode = raw.gate_hbm_phase_during_decode;
    sp.gate_xgmi_phase_during_decode = raw.gate_xgmi_phase_during_decode;
    out.spatial = sp;

    hw_plan_ = out;
    if (sp.valid) {
        apply_spatial_plan(sp);
    }
    return true;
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

int GpuRuntime::gemm_fp8_scaled_nt(
    int gpu, int M, int N, int K,
    const uint8_t* A_fp8, const float* scale_a,
    const uint8_t* B_fp8, const float* scale_b,
    uint16_t* C_bf16, hipStream_t s, bool use_bulk_ws) const {
    return gemm_lt_nt(gpu, M, N, K, HIP_R_8F_E4M3_FNUZ, HIP_R_16BF, A_fp8, scale_a, B_fp8, scale_b,
                      C_bf16, s, use_bulk_ws);
}

int GpuRuntime::gemm_bf16_nt(
    int gpu, int M, int N, int K,
    const uint16_t* A_bf16, const uint16_t* B_bf16, uint16_t* C_bf16,
    hipStream_t s, bool use_bulk_ws) const {
    return gemm_lt_nt(gpu, M, N, K, HIP_R_16BF, HIP_R_16BF, A_bf16, nullptr, B_bf16, nullptr,
                      C_bf16, s, use_bulk_ws);
}

int GpuRuntime::gemm_bf16_to_f32_nt(
    int gpu, int M, int N, int K,
    const uint16_t* A_bf16, const uint16_t* B_bf16, float* C_f32,
    hipStream_t s, bool use_bulk_ws) const {
    return gemm_lt_nt(gpu, M, N, K, HIP_R_16BF, HIP_R_32F, A_bf16, nullptr, B_bf16, nullptr,
                      C_f32, s, use_bulk_ws);
}

int GpuRuntime::gemm_lt_nt(
    int gpu, int M, int N, int K, hipDataType dtype, hipDataType out_dtype,
    const void* A, const float* scale_a, const void* B, const float* scale_b,
    void* C, hipStream_t s, bool use_bulk_ws) const {
    constexpr int limit = 1 << 20;
    if (gpu < 0 || gpu >= num_gpus_ || !blaslt_[gpu] || M <= 0 || M >= limit ||
        N <= 0 || N >= limit || K <= 0 || K >= limit) return -1;
    const bool bf16 = dtype == HIP_R_16BF;
    const bool out_f32 = out_dtype == HIP_R_32F;
    const uint64_t mode_tag = (uint64_t(out_f32) << 1) | uint64_t(bf16);
    const uint64_t key = (mode_tag << 60) | (uint64_t(M) << 40) | (uint64_t(N) << 20) | uint64_t(K);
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
    if (fresh &&
        (hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
         !attr(HIPBLASLT_MATMUL_DESC_TRANSA, HIPBLAS_OP_T) ||
         !attr(HIPBLASLT_MATMUL_DESC_TRANSB, HIPBLAS_OP_N) ||
         (!bf16 && (!attr(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F) ||
                    !attr(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F))) ||
         hipblasLtMatrixLayoutCreate(&p.layA, dtype, K, N, K) != HIPBLAS_STATUS_SUCCESS ||
         hipblasLtMatrixLayoutCreate(&p.layB, dtype, K, M, K) != HIPBLAS_STATUS_SUCCESS ||
         hipblasLtMatrixLayoutCreate(&p.layC, out_dtype, N, M, N) != HIPBLAS_STATUS_SUCCESS)) {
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
            const bool high_gain_shape = lt_tune_pred_
                                             ? lt_tune_pred_(bf16, M, N, K)
                                             : (bf16 && M <= 512 && (M % 16 == 0));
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
                            p.tuned = true;
                            break;
                        }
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
