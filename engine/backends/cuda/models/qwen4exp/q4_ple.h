// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-side PLE n-gram row collection, parallel read-ahead (madvise MADV_WILLNEED), and dequantization.
// The 28.8 GB PLE table is file-mapped; faulting 16 rows serially stalls decode by ~3.5 ms/token on the 4090 VM
// (research/measurements/2026-12-02-cuda-decode-4090.md). Issuing MADV_WILLNEED for all rows together and
// overlapping the read with layer 0..ple_layer-1 keeps the GPU busy and is 100% bit-exact.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "base/env.h"
#include "core/image_rows.h"
#include "gguf/quant.h"
#include "models/qwen4exp/ple.h"
#include "models/qwen4exp/ple_prefetch.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::cuda {

inline bool cuda_ple_prefetch_on() {
    static const bool on = (env::integer("TONA_CUDA_PLE_PREFETCH", 1) != 0);
    return on;
}

inline void collect_ple_rows(const Hparams& h, const std::vector<int32_t>& prefix, const int32_t* tokens, int n,
                             std::vector<int32_t>& out_rows) {
    const size_t keep = std::min<size_t>(prefix.size(), h.ple_ngram);
    std::vector<int32_t> seq(keep + static_cast<size_t>(n));
    if (keep > 0) std::memcpy(seq.data(), prefix.data() + (prefix.size() - keep), keep * sizeof(int32_t));
    std::memcpy(seq.data() + keep, tokens, static_cast<size_t>(n) * sizeof(int32_t));
    // An image row is the token ple.image_token_id for the hash (llama.cpp stores that id for the cells of an image)
    for (int32_t& t : seq) t = backend::is_virtual_token(t) ? static_cast<int32_t>(h.ple_image_token) : t;
    const uint32_t nheads = h.ple_heads;
    if (nheads > kQ4PleMaxHeads) throw std::runtime_error("CUDA qwen4exp PLE: ple_heads exceeds row buffer limit 32");
    out_rows.resize(static_cast<size_t>(n) * nheads);
    for (int i = 0; i < n; ++i) {
        int64_t rows[kQ4PleMaxHeads];
        ple::rows_at(h, seq.data(), static_cast<int64_t>(keep) + i, rows);
        for (uint32_t hh = 0; hh < nheads; ++hh) {
            out_rows[static_cast<size_t>(i) * nheads + hh] = static_cast<int32_t>(rows[hh]);
        }
    }
}

inline void prefetch_ple_rows(const Qwen4ExpModel& m, const std::vector<int32_t>& rows) {
    if (!cuda_ple_prefetch_on() || rows.empty()) return;
    const TensorInfo& tbl = *m.ple_embd();
    const uint64_t row_bytes = tbl.bytes / static_cast<uint64_t>(tbl.dims[1]);
    (void)backend::ple_prefetch::prefetch(tbl.data, row_bytes, rows.data(), rows.size());
}

inline void dequant_ple_rows(const Qwen4ExpModel& m, const std::vector<int32_t>& rows, int n, float* out) {
    const Hparams& h = m.hp();
    const TensorInfo& tbl = *m.ple_embd();
    const int64_t d = static_cast<int64_t>(h.d);
    const int64_t pdim = static_cast<int64_t>(h.ple_dim);
    const uint32_t nheads = h.ple_heads;
    for (int i = 0; i < n; ++i) {
        float* dst = out + static_cast<int64_t>(i) * d;
        for (uint32_t hh = 0; hh < nheads; ++hh) {
            const int64_t row = rows[static_cast<size_t>(i) * nheads + hh];
            dequantize_rows(tbl.type, tbl.data, row, 1, pdim, dst + static_cast<int64_t>(hh) * pdim);
        }
    }
}

}  // namespace tona::cuda
