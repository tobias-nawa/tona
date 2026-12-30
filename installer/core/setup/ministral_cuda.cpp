// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/ministral_cuda.h"

#include <algorithm>

#include "backends/cuda/cache_rule/start_terms.h"
#include "backends/cuda/models/ministral3/work_shapes.h"
#include "core/setup/ministral_geometry.h"

namespace tona::install {

namespace {

// The hyperparameters the work buffers follow, from the shape the Mac plan already holds
tona::Mistral3Hparams ministral_hparams() {
    const auto& s = kMinistralShape;
    tona::Mistral3Hparams h;
    h.n_layer = static_cast<uint32_t>(s.n_layer), h.d = static_cast<uint32_t>(s.d),
    h.d_ff = static_cast<uint32_t>(s.d_ff);
    h.n_head = static_cast<uint32_t>(s.n_head), h.n_head_kv = static_cast<uint32_t>(s.n_head_kv);
    h.head_dim = static_cast<uint32_t>(s.head_dim), h.vocab = static_cast<uint32_t>(s.vocab);
    return h;
}

}  // namespace

int64_t ministral_cuda_ctx(const Settings& s, int64_t card, int64_t wanted) {
    const tona::Mistral3Hparams h = ministral_hparams();
    const auto reserve = static_cast<int64_t>(engine_reserve_gb(s) * 1e9);
    const int64_t usable = card - backend::kCudaContextBytes - reserve;
    // fp8 prefill weights are left out: the work buffers are larger without them, so the context never shows above
    // what the engine gives on a card where fp8 is on
    const cuda::ministral3::M3Pass pass{
        cuda::ministral3::m3_default_chunk(static_cast<size_t>(std::max<int64_t>(0, usable)), !s.vram_headless), false,
        16};
    const int64_t fixed = kMinistralWeightBytes + static_cast<int64_t>(cuda::ministral3::m3_work(h, pass).total());
    // the F16 view of one layer that the prefill attention reads, per position (Forward::plan_row_bytes)
    const auto kv_row = static_cast<int64_t>(kv_bytes_per_pos("cuda", s.model, s.drafter));
    const int64_t row = kv_row + 2 * kMinistralShape.n_head_kv * kMinistralShape.head_dim * 2;
    return std::clamp<int64_t>((usable - fixed) / row, 0, wanted);
}

}  // namespace tona::install
