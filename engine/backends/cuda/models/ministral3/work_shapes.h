// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device buffers of the Ministral 3 forward pass apart from weights and cache, sized from the model's shapes and
// the pass: the allocation (forward.cu alloc_buffers) and the planner (backend.cu fit_context) read the same function,
// so the plan counts what is allocated. Host-only so a unit test can check it.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "backends/cuda/fp8_limits.h"
#include "core/backend_types.h"
#include "models/ministral3/ministral3.h"

namespace tona::cuda::ministral3 {

// Prefill positions per pass when nothing sets it: a card with a display watchdog (a pass must end within the driver's
// timeout) takes 512 below 9 GiB of usable memory, a headless card with 15 GiB and more takes 2,048
constexpr int kM3PrefillChunk = 1024;
inline int m3_default_chunk(size_t usable_vram, bool has_watchdog) {
    if (has_watchdog) return usable_vram < (9ULL << 30) ? 512 : kM3PrefillChunk;
    return usable_vram >= (15ULL << 30) ? 2048 : kM3PrefillChunk;
}

struct M3Pass {
    int chunk = 1024;  // prefill positions per pass
    bool fp8 = false;  // fp8 prefill weights requested; applied only where every width is valid (m3_fp8_active)
    int splits = 16;   // attention splits of the decode kernel
};

// What Forward does with a request for fp8: it needs every GEMM width to be valid
inline bool m3_fp8_active(const Mistral3Hparams& h, bool requested) {
    return requested && fp8_dequant_k_valid(static_cast<int>(h.d)) && fp8_dequant_k_valid(static_cast<int>(h.d_ff)) &&
           fp8_dequant_k_valid(static_cast<int>(h.n_head * h.head_dim));
}

enum M3Buf : size_t {
    kBufPos,
    kBufX,
    kBufXn,
    kBufQ,
    kBufK,
    kBufV,
    kBufAttnO,
    kBufG,
    kBufU,
    kBufAct,
    kBufLogits,
    kBufX16,
    kBufXq,
    kBufXqMeta,
    kBufWScratch,
    kBufWScale,
    kBufX8,
    kBufXScale,
    kBufPartO,
    kBufPartM,
    kBufPartS,
    kBufCount
};

struct M3Work {
    std::array<size_t, kBufCount> bytes{};
    size_t total() const {
        size_t t = 0;
        for (const size_t b : bytes) t += b;
        return t;
    }
    static const char* name(size_t i) {
        static constexpr std::array<const char*, kBufCount> n = {
            "pos", "x",  "xn",      "q",         "k",       "v",  "attn_o",  "g",      "u",      "act",   "logits",
            "x16", "xq", "xq_meta", "w_scratch", "w_scale", "x8", "x_scale", "part_o", "part_m", "part_s"};
        return n[i];
    }
};

// sizeof(kern::Q8Meta), checked in forward.cu
constexpr size_t kQ8MetaBytes = 8;

// Bytes of every buffer; the same expressions as the allocation
inline M3Work m3_work(const Mistral3Hparams& h, const M3Pass& p) {
    const size_t nc = static_cast<size_t>(p.chunk), d = h.d, ff = h.d_ff;
    const size_t qd = static_cast<size_t>(h.n_head) * h.head_dim, kvd = static_cast<size_t>(h.n_head_kv) * h.head_dim;
    const size_t max_in = std::max<size_t>({d, ff, qd});
    const size_t max_w_elems = std::max<size_t>({ff * d, qd * d});
    const size_t bmax = static_cast<size_t>(backend::BMAX);
    const size_t splits = static_cast<size_t>(p.splits);
    const bool fp8 = m3_fp8_active(h, p.fp8);
    M3Work w;
    w.bytes[kBufPos] = sizeof(int64_t);
    w.bytes[kBufX] = w.bytes[kBufXn] = nc * d * sizeof(float);
    w.bytes[kBufQ] = w.bytes[kBufAttnO] = nc * qd * sizeof(float);
    w.bytes[kBufK] = w.bytes[kBufV] = nc * kvd * sizeof(float);
    w.bytes[kBufG] = w.bytes[kBufU] = w.bytes[kBufAct] = nc * ff * sizeof(float);
    w.bytes[kBufLogits] = bmax * h.vocab * sizeof(float);
    w.bytes[kBufX16] = nc * max_in * 2;
    w.bytes[kBufXq] = bmax * max_in;
    w.bytes[kBufXqMeta] = bmax * ((max_in + 31) / 32) * kQ8MetaBytes;
    w.bytes[kBufWScratch] = max_w_elems * (fp8 ? 1 : 2);
    if (fp8) {
        w.bytes[kBufWScale] = std::max<size_t>({d, ff, qd}) * sizeof(float);
        w.bytes[kBufX8] = nc * max_in;
        w.bytes[kBufXScale] = nc * sizeof(float);
    }
    w.bytes[kBufPartO] = bmax * h.n_head * splits * h.head_dim * sizeof(float);
    w.bytes[kBufPartM] = w.bytes[kBufPartS] = bmax * h.n_head * splits * sizeof(float);
    return w;
}

}  // namespace tona::cuda::ministral3
