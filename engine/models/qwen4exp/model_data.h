// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The measured numbers of each model file the qwen4exp backend runs: the miss curve of its router and the gain of its
// MTP head. The architecture is one, the files differ (layers, width, experts per token), and so do their numbers; a
// file without an entry gets no borrowed ones: the rule then keeps the head as the engine did before the rule had one.
#pragma once

#include <cstdint>

#include "models/qwen4exp/drafter_gain_data.h"
#include "models/qwen4exp/miss_curve_data.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona {

// What a cold cell costs a decode step against the price from bytes over the link: the sparse attention reads the
// selected rows of the cold part as many small reads, not one stream. Measured at 100,000 tokens on the RTX 5060 Ti
// (Qwen4-35B-A3B, split with 0.55 GB hot against the whole cache, 2026-12-24): the cold part cost about 1.7 times the
// bytes-over-link price; 20,000 tokens read nothing cold with the 47,616-cell head, so the ratio is from the 100K run.
inline constexpr double kQwen4ExpColdReadFactor = 1.7;

struct Q4ModelData {
    const char* name;
    uint32_t n_layer, d, expert_ff;  // what tells the file: no two of them agree in all three
    const MissCurve* miss;           // the router's miss curve for this file
    const DrafterGain* gain;         // the head's gain; null: not measured, the rule keeps the head
};

// Qwen4-35B-A3B Q4_K_M with its Q8_0 head, code workload, card runs of 2026-12-24 at context 262,144 (RTX 5060 Ti 16
// GB, KV int8): 87.5 tok/s with the head at 108 slots against 68.5 plain at 131 slots (head 1.28 net at 23 slots
// fewer); 2.0 to 2.3 tokens per pass, so 2.15 with a net factor of 1.35 at equal slots gives the pass ratio 2.15
// / 1.35. The miss curve is the Coder's until a trace of this file is replayed (the plain step comes out dearer than
// measured: 20.5 ms against 14.6 ms at 131 slots).
inline constexpr DrafterGain kQwen4A3bDrafterGain{5, 2.15, 2.15 / 1.35, 108,
                                                  "card runs of 2026-12-24 (head on 108 slots 87.5 tok/s, plain 131 "
                                                  "slots 68.5 tok/s), tokens per pass and net factor read from them"};

inline const Q4ModelData* q4_model_data(const Hparams& h) {
    static const Q4ModelData table[] = {
        {"coder-iq1_m", 48, 2560, 640, &kQwen4ExpMissCurve, &kQwen4ExpDrafterGain},
        {"qwen4-35b-a3b", 40, 2048, 512, &kQwen4ExpMissCurve, &kQwen4A3bDrafterGain},
    };
    for (const Q4ModelData& e : table)
        if (e.n_layer == h.n_layer && e.d == h.d && e.expert_ff == h.expert_ff) return &e;
    return nullptr;
}

}  // namespace tona
