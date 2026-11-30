#pragma once
#include "megakernel_model_spec.cuh"
#ifndef FURNACE_TILE_TP
#define FURNACE_TILE_TP SPEC_TP
#endif
static_assert(FURNACE_TILE_TP == SPEC_TP, "Model spec and native tensor-parallel degree differ");
static_assert(SPEC_TP == 4 || SPEC_TP == 8, "TP4 or TP8 only");
