// SPDX-License-Identifier: Apache-2.0
// Poll-timeout record shared by the tile-flow kernels (megakernel_tile_*.cuh).
//
// Every wait loop in those kernels has a bounded spin; when it gives up, the loop is left (the launch finishes with
// undefined results) and trip() records it in a host-visible pinned int32[32]: word FAM counts the timeouts of kernel
// family FAM, word 16 + FAM holds the source line of the latest one. The host (Megakernel) logs it; nothing hangs.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace tile_guard {

enum Family { PRO = 0, FLOW3 = 1, XGPU = 2, T6 = 3, IDX = 4, DRAFT = 5, LAYER = 6, T6F = 7, IDXC = 8 };

// One copy per translation unit; each TU exports a setter (no relocatable device code in the JIT build).
static __device__ unsigned* g_rec;

__device__ __forceinline__ void trip(int fam, int line) {
  unsigned* r = g_rec;
  if (r == nullptr) return;
  // Racy read-modify-write on purpose: PCIe system-scope atomics are not guaranteed; an undercount is acceptable.
  __hip_atomic_store(r + 16 + fam, (unsigned)line, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  __hip_atomic_store(r + fam, __hip_atomic_load(r + fam, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) + 1u, __ATOMIC_RELAXED,
                     __HIP_MEMORY_SCOPE_SYSTEM);
}

inline int set_record(void* rec) { return (int)hipMemcpyToSymbol(HIP_SYMBOL(g_rec), &rec, sizeof(rec)); }

}  // namespace tile_guard
