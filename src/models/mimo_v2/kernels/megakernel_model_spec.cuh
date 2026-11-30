// SPDX-License-Identifier: Apache-2.0
// Laminar MiMo-V2.6 tensor-parallel geometry.
#pragma once

static constexpr int SPEC_HIDDEN = 4096;
static constexpr int SPEC_LAYERS = 48;
static constexpr int SPEC_DENSE_LAYERS = 1;
#ifndef SPEC_TP
#define SPEC_TP 4
#endif
static_assert(SPEC_TP == 4 || SPEC_TP == 8, "MiMo requires TP4 or TP8");
static constexpr int SPEC_HEADS_TOTAL = 64;
static constexpr int SPEC_HEADS = SPEC_HEADS_TOTAL / SPEC_TP;
static constexpr int SPEC_QLORA = 0;
static constexpr int SPEC_KVLORA = 0;
static constexpr int SPEC_QK_NOPE = 0;
static constexpr int SPEC_QK_ROPE = 0;
static constexpr int SPEC_VHEAD = 128;
static constexpr int SPEC_QKV = 0;
static constexpr int SPEC_DK = 0;
static constexpr int SPEC_DV = 0;
static constexpr int SPEC_QB = 2048;
static constexpr int SPEC_MTP_PAD_HEADS = 16;
static constexpr int SPEC_QCAT = 0;
static constexpr int SPEC_MOE_I_TOTAL = 2048;
static constexpr int SPEC_MOE_I = SPEC_MOE_I_TOTAL / SPEC_TP;
static constexpr int SPEC_EXPERTS_ROUTED = 256;
static constexpr int SPEC_EXPERTS = 256;
static constexpr int SPEC_SHARED_EXPERTS = 0;
static constexpr int SPEC_TOPK = 8;
static constexpr int SPEC_ROUTES = 8;
static constexpr int SPEC_INDEX_HEADS = 0;
static constexpr int SPEC_INDEX_DIM = 0;
static constexpr int SPEC_INDEX_TOPK = 0;
static constexpr int SPEC_KV_HEADS_TOTAL = 4;
// At TP8 each full-attention KV head is shared by two neighboring ranks.
static constexpr int SPEC_KV_HEADS = SPEC_KV_HEADS_TOTAL >= SPEC_TP ? SPEC_KV_HEADS_TOTAL / SPEC_TP : 1;
static constexpr int SPEC_SWA_KV_HEADS_TOTAL = 8;
static constexpr int SPEC_SWA_KV_HEADS = SPEC_SWA_KV_HEADS_TOTAL / SPEC_TP;
static constexpr int SPEC_HEAD_DIM = 192;
static constexpr int SPEC_DENSE_I_TOTAL = 16384;
static constexpr int SPEC_DENSE_I = SPEC_DENSE_I_TOTAL / SPEC_TP;
