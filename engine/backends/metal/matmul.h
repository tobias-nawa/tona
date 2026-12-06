// Matrix products of a pass, shared by the architectures: dense matrices over nb tokens and routed experts over their
// slots. The kernel and its shape depend on the matrix (and the pass kind) alone, never on nb, so every width gives
// bit-identical rows (pass.h).
#pragma once
#include <cstdint>

#include "backends/metal/device.h"
#include "backends/metal/weights.h"

namespace tona::metal {

// How the products of one pass are encoded; the switches as in pass.h (TONA_METAL_MMA, _MMA_WIDE, _MV5, _MVG_SPLIT)
struct MvConfig {
    bool gemm = false;       // a prefill: GEMMs
    bool mma = true;         // half MMA mat-vecs for chunks of at least 4 tokens
    int mma_tokens = 8;      // most tokens of one MMA dispatch
    bool mv5 = true;         // up to 5 tokens per f32 mat-vec dispatch
    uint32_t mvg_split = 0;  // slots per threadgroup row of a grouped expert (0: one row)
    uint32_t vocab = 0;      // rows of the LM head (no MMA for it)
    uint32_t n_used = 0;     // experts per token (the GEMM grid of the routed experts)
    uint32_t mma_min_rows = 256;
    bool gemm_glist = false;  // compacted glist expert GEMM (moe_group ran with split = 64)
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

void mv(Dispatch& d, const MvConfig& c, const Mat& w, const Buf& x, const Buf& y, int nb);
void mv_experts(Dispatch& d, const MvConfig& c, const Mat& w, const Buf& x, const Buf& y, const Route& r);
bool mv_experts_swiglu(Dispatch& d, const Mat& wg, const Mat& wu, const Buf& x, const Buf& y, const Slots& sl);

}  // namespace tona::metal
