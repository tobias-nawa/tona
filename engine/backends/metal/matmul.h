// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Matrix products of a pass, shared by the architectures: dense matrices over nb tokens and routed experts over their
// slots. The kernel and its shape depend on the matrix (and the pass kind) alone, never on nb, so every width gives
// bit-identical rows (switches.h).
#pragma once
#include <cstdint>

#include "backends/metal/device.h"
#include "backends/metal/weights.h"

namespace tona::metal {

// How the products of one pass are encoded; the switches as in switches.h (TONA_METAL_MMA, _MMA_WIDE, _MV5, _MVG_SPLIT)
struct MvConfig {
    bool gemm = false;       // a prefill: GEMMs
    bool mma = true;         // half MMA mat-vecs for chunks of at least 4 tokens
    int mma_tokens = 8;      // most tokens of one MMA dispatch
    bool mv5 = true;         // up to 5 tokens per f32 mat-vec dispatch
    uint32_t mvg_split = 0;  // slots per threadgroup row of a grouped expert (0: one row)
    uint32_t vocab = 0;      // rows of the LM head (no MMA for it)
    uint32_t n_used = 0;     // experts per token (the GEMM grid of the routed experts)
    uint32_t mma_min_rows = 256;
    uint32_t gemm_split = 0;  // compacted glist expert GEMM tile width (0: legacy gemmx, 16: gemmxg16, 64: gemmxg)
};

// Routed experts of a mat-vec: one slot per chosen expert (expert ids[s]), slot s reads input s / xdiv
struct Slots {
    uint32_t n = 1;
    Buf ids;
    uint32_t xstride = 0, xdiv = 1;
    bool grouped = false;  // moe_group ran: experts grouped (mvg); else one slot per expert (one token)
    Buf tab;               // the arena's offset table of the matrix (kernels/moe_table.metal); nil: expert * bytes
};

// The grouping moe_group wrote: slot offsets per expert, the slots in expert order, the experts the pass uses
struct Groups {
    Buf goff, perm, glist;
};

// The slots of one routed mat-vec and the grouping they use
struct Route {
    Slots sl;
    Groups g;
};

struct MatPair {
    const Mat& g;
    const Mat& u;
};

void mv(Dispatch& d, const MvConfig& c, const Mat& w, const Buf& x, const Buf& y, int nb);
void mv_experts(Dispatch& d, const MvConfig& c, const Mat& w, const Buf& x, const Buf& y, const Route& r);
bool mv_experts_swiglu(Dispatch& d, const MvConfig& c, const MatPair& w, const Buf& x, const Buf& y, const Route& r);

}  // namespace tona::metal
