// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/execution_contract.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <mutex>
#include <rocblas/rocblas.h>
#include <string>
#include <unordered_map>

namespace laminar::rt {

/// Model-agnostic startup hardware topology & spatial contention profile populated by
/// `GpuRuntime::run_hardware_autoprofile()` (XCC/AID cluster discovery, per-peer fast xGMI
/// XCC mappings, and 3-axis Compute/HBM/xGMI disjoint CU-mask spatial partition plans).
struct HardwareTopologyPlan {
    bool valid = false;
    int num_gpus = 0;
    int n_cus = 0;
    int num_xccs = 0;
    int cus_per_xcc = 0;
    int num_aids = 0;
    double profile_ms = 0.0;
    int aid_of_xcc[8][8] = {};          // [gpu][xcc] -> AID cluster index
    int fast_lat_xcc[8][8] = {};        // [src_gpu][dst_gpu] -> lowest-latency physical XCC
    int fast_bw_xcc[8][8] = {};         // [src_gpu][dst_gpu] -> highest-BW physical XCC
    int xcc_peer_map[8][8] = {};        // [gpu][xcc] -> assigned remote peer rank (-1 = local AID)
    bool aid_routing_valid = false;     // true when xcc_peer_map is populated for all ranks
    SpatialPartitionPlan spatial{};     // Disjoint CU-mask plan ready for `apply_spatial_plan()`
};

/// Model-agnostic multi-GPU HIP/rocBLAS/hipBLASLt runtime.
///
/// Owns per-GPU contexts, P2P access, priority + spatial CU-masked HIP streams,
/// rocBLAS handles, and auto-tuned hipBLASLt FP8/BF16 GEMM plans with disk caching.
/// Model packages instantiate/compose `GpuRuntime` and layer their own custom kernels
/// or HSA/AQL packet switches on top without leaking model ABI into `src/runtime/`.
class GpuRuntime {
public:
    static constexpr int kMaxGpus = 8;

    using LtTunePredicate = std::function<bool(bool bf16, int M, int N, int K)>;

    GpuRuntime() = default;
    virtual ~GpuRuntime();

    GpuRuntime(const GpuRuntime&) = delete;
    GpuRuntime& operator=(const GpuRuntime&) = delete;

    /// Initialize `num_gpus` devices (1..kMaxGpus), P2P links, streams, rocBLAS, and hipBLASLt.
    void init_devices(int num_gpus);

    /// Run the built-in startup hardware auto-profiler (`liblaminar_xgmi[_tp8].so`), discovering
    /// physical XCC/AID topology, per-peer 1-hop xGMI routing maps, and 3-axis Spatial Dual-Queue
    /// CU masks, then automatically calling `apply_spatial_plan(hw_plan.spatial)` when valid.
    /// Any new model package gets optimal spatial CU-masked streams & AID routing in one line!
    bool run_hardware_autoprofile(const std::string& kernel_dir = "");

    /// Attach an auto-profiled spatial CU-mask plan and create disjoint CU-masked HIP streams & rocBLAS handles.
    void apply_spatial_plan(const SpatialPartitionPlan& plan);

    /// Optional model-package predicate selecting shapes worth top-16 hipBLASLt autotuning.
    void set_lt_tune_predicate(LtTunePredicate pred) { lt_tune_pred_ = std::move(pred); }

    int num_gpus() const { return num_gpus_; }
    bool devices_initialized() const { return devices_initialized_; }

    const HardwareTopologyPlan& hardware_plan() const { return hw_plan_; }
    const int* xcc_peer_map(int gpu) const { return hw_plan_.xcc_peer_map[gpu]; }
    bool aid_routing_valid() const { return hw_plan_.aid_routing_valid; }
    double hardware_profile_ms() const { return hw_plan_.profile_ms; }

    const SpatialPartitionPlan& spatial_plan() const { return spatial_plan_; }
    bool spatial_cu_mask_valid() const { return spatial_plan_.valid; }
    bool spatial_wide_valid() const { return spatial_plan_.wide_valid; }
    hipStream_t stream(int gpu) const { return streams_[gpu]; }
    hipStream_t comm_stream(int gpu) const { return comm_streams_[gpu]; }
    hipStream_t exp_stream(int gpu) const { return exp_streams_[gpu]; }
    hipStream_t bulk_stream(int gpu) const { return bulk_streams_[gpu]; }
    hipStream_t bulk_comm_stream(int gpu) const { return bulk_comm_streams_[gpu]; }

    hipStream_t lane_stream(int gpu, ExecutionLane lane) const {
        if (lane == ExecutionLane::SpatialBulkWide && spatial_wide_bulk_streams_[gpu]) return spatial_wide_bulk_streams_[gpu];
        if (lane == ExecutionLane::SpatialExpressWide && spatial_wide_exp_streams_[gpu]) return spatial_wide_exp_streams_[gpu];
        if (lane == ExecutionLane::SpatialBulk && spatial_bulk_streams_[gpu]) return spatial_bulk_streams_[gpu];
        if (lane == ExecutionLane::SpatialExpress && spatial_exp_streams_[gpu]) return spatial_exp_streams_[gpu];
        if (lane == ExecutionLane::SpatialBulk || lane == ExecutionLane::SpatialBulkWide) return bulk_streams_[gpu];
        return streams_[gpu];
    }

    hipStream_t lane_comm_stream(int gpu, ExecutionLane lane) const {
        if (lane == ExecutionLane::SpatialBulkWide && spatial_wide_bulk_comm_streams_[gpu]) return spatial_wide_bulk_comm_streams_[gpu];
        if (lane == ExecutionLane::SpatialBulk && spatial_bulk_comm_streams_[gpu]) return spatial_bulk_comm_streams_[gpu];
        if (lane == ExecutionLane::SpatialBulk || lane == ExecutionLane::SpatialBulkWide) return bulk_comm_streams_[gpu];
        return comm_streams_[gpu];
    }

    rocblas_handle blas(int gpu) const { return blas_[gpu]; }
    rocblas_handle bulk_blas(int gpu) const { return bulk_blas_[gpu]; }

    rocblas_handle lane_blas(int gpu, ExecutionLane lane) const {
        if (lane == ExecutionLane::SpatialBulkWide && spatial_wide_bulk_blas_[gpu]) return spatial_wide_bulk_blas_[gpu];
        if (lane == ExecutionLane::SpatialExpressWide && spatial_wide_exp_blas_[gpu]) return spatial_wide_exp_blas_[gpu];
        if (lane == ExecutionLane::SpatialBulk && spatial_bulk_blas_[gpu]) return spatial_bulk_blas_[gpu];
        if (lane == ExecutionLane::SpatialExpress && spatial_exp_blas_[gpu]) return spatial_exp_blas_[gpu];
        if (lane == ExecutionLane::SpatialBulk || lane == ExecutionLane::SpatialBulkWide) return bulk_blas_[gpu];
        return blas_[gpu];
    }

    void* lt_workspace(int gpu) const { return lt_ws_[gpu]; }
    size_t lt_workspace_bytes() const { return lt_ws_bytes_; }

    /// High-throughput hipBLASLt FP8 (E4M3_FNUZ) outer-vec scaled GEMM:
    /// C_row[M, N] (BF16) = (A_row[M, K] * scale_a[M]) * (B_row[N, K] * scale_b[N])^T
    int gemm_fp8_scaled_nt(
        int gpu, int M, int N, int K,
        const uint8_t* A_fp8, const float* scale_a,
        const uint8_t* B_fp8, const float* scale_b,
        uint16_t* C_bf16, hipStream_t s, bool use_bulk_ws = false) const;

    /// BF16 row-major A[M,K] * B[N,K]^T -> BF16 C[M,N], accumulated in FP32.
    int gemm_bf16_nt(
        int gpu, int M, int N, int K,
        const uint16_t* A_bf16, const uint16_t* B_bf16,
        uint16_t* C_bf16, hipStream_t s, bool use_bulk_ws = false) const;

    /// BF16 row-major A[M,K] * B[N,K]^T -> FP32 C[M,N] via hipBLASLt (~18x faster than rocBLAS on CDNA3).
    int gemm_bf16_to_f32_nt(
        int gpu, int M, int N, int K,
        const uint16_t* A_bf16, const uint16_t* B_bf16,
        float* C_f32, hipStream_t s, bool use_bulk_ws = false) const;

protected:
    int gemm_lt_nt(
        int gpu, int M, int N, int K, hipDataType dtype, hipDataType out_dtype,
        const void* A, const float* scale_a, const void* B, const float* scale_b,
        void* C, hipStream_t s, bool use_bulk_ws) const;
    int num_gpus_ = 0;
    bool devices_initialized_ = false;
    SpatialPartitionPlan spatial_plan_{};
    HardwareTopologyPlan hw_plan_{};
    hipStream_t streams_[kMaxGpus]{};
    hipStream_t comm_streams_[kMaxGpus]{};
    hipStream_t exp_streams_[kMaxGpus]{};
    hipStream_t bulk_streams_[kMaxGpus]{};
    hipStream_t bulk_comm_streams_[kMaxGpus]{};
    hipStream_t spatial_exp_streams_[kMaxGpus]{};
    hipStream_t spatial_bulk_streams_[kMaxGpus]{};
    hipStream_t spatial_bulk_comm_streams_[kMaxGpus]{};
    hipStream_t spatial_wide_exp_streams_[kMaxGpus]{};
    hipStream_t spatial_wide_bulk_streams_[kMaxGpus]{};
    hipStream_t spatial_wide_bulk_comm_streams_[kMaxGpus]{};
    rocblas_handle blas_[kMaxGpus]{};
    rocblas_handle bulk_blas_[kMaxGpus]{};
    rocblas_handle spatial_exp_blas_[kMaxGpus]{};
    rocblas_handle spatial_bulk_blas_[kMaxGpus]{};
    rocblas_handle spatial_wide_exp_blas_[kMaxGpus]{};
    rocblas_handle spatial_wide_bulk_blas_[kMaxGpus]{};
    hipblasLtHandle_t blaslt_[kMaxGpus]{};
    void* lt_ws_[kMaxGpus]{};
    void* bulk_lt_ws_[kMaxGpus]{};
    size_t lt_ws_bytes_ = 128 * 1024 * 1024;
    LtTunePredicate lt_tune_pred_;

    struct LtPlan {
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr;
        hipblasLtMatrixLayout_t layB = nullptr;
        hipblasLtMatrixLayout_t layC = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        bool has_algo = false;
        bool tuned = false;
        ~LtPlan();
    };
    mutable std::unordered_map<uint64_t, LtPlan> lt_plan_cache_[kMaxGpus];
    mutable std::mutex lt_plan_mu_[kMaxGpus];
    mutable std::mutex lt_tune_mu_;
    mutable std::unordered_map<uint64_t, hipblasLtMatmulAlgo_t> lt_best_algo_cache_;
};

}  // namespace laminar::rt
