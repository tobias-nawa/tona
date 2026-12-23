// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// TONA_REF_TRACE_OUT=file of tona-check: the oracle's residual after each layer of every step
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "core/backend.h"
#include "models/ref/ref.h"

namespace tona::check {

// TONA_REF_TRACE_OUT=file: the oracle's residual after each mixer and each layer of every step, in the layout of the
// GPU tap (gpu/mega_tap.h, TONA_TAP_OUT), for tools/tap_compare.py
struct TraceFile {
    std::FILE* fp = nullptr;
    TraceFile() {
        if (const char* f = std::getenv("TONA_REF_TRACE_OUT"); f && *f) fp = std::fopen(f, "wb");
    }
    TraceFile(const TraceFile&) = delete;
    TraceFile& operator=(const TraceFile&) = delete;
    ~TraceFile() {
        if (fp) std::fclose(fp);
    }
};

// Width limit of one slot's share of a pass: BMAX when the backend runs each slot in its own pass
// (PassCosts::serial_multi), else what is left of the one shared pass of BMAX tokens after `used` tokens, keeping one
// token for each slot still to come
inline int pass_cap(const tona::backend::Backend& be, size_t used, int slots_after) {
    const tona::backend::PassCosts* costs = be.pass_costs();
    return costs && costs->serial_multi ? tona::backend::BMAX : tona::backend::BMAX - (int)used - slots_after;
}

inline std::vector<float> ref_step(tona::ref::Oracle& ref, int32_t token, TraceFile& out) {
    if (!out.fp) return ref.step(token);
    const int64_t pos = ref.pos();
    tona::ref::Trace trace;
    std::vector<float> logits = ref.step(token, &trace);
    if (trace.residual_mid.size() != trace.residual.size())
        throw std::runtime_error(
            "TONA_REF_TRACE_OUT: this oracle does not trace the residual after the mixers (Ornith only)");
    const int32_t hd[4] = {(int32_t)(2 * trace.residual.size()), (int32_t)trace.residual[0].size(), 1, (int32_t)pos};
    std::fwrite(hd, sizeof hd, 1, out.fp);
    for (size_t l = 0; l < trace.residual.size(); l++) {
        std::fwrite(trace.residual_mid[l].data(), sizeof(float), trace.residual_mid[l].size(), out.fp);
        std::fwrite(trace.residual[l].data(), sizeof(float), trace.residual[l].size(), out.fp);
    }
    std::fflush(out.fp);
    return logits;
}

}  // namespace tona::check
