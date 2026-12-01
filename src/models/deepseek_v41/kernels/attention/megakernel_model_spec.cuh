// SPDX-License-Identifier: Apache-2.0
#pragma once
#if defined(FURNACE_TILE_TP) && (FURNACE_TILE_TP == 8)
#include "megakernel_model_spec_tp8.cuh"
#else
#include "megakernel_model_spec_tp4.cuh"
#endif
