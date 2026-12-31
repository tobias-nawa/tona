// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/hip_slot_state.h"

#include "backends/hip/kernels/mega_invariants.h"
#include "core/backend_types.h"
#include "core/module.h"
#include "core/setup/kolibri_files.h"
#include "core/setup/ornith_geometry.h"
#include "core/setup/q4_rule.h"
#include "models/kolibri1/slot_state.h"
#include "models/qwen35moe/slot_state.h"
#include "models/qwen4exp/slot_state.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;
constexpr int kDefaultSlotCtx = 262144;

const KolibriFile* kolibri_file_of(const std::string& model) {
    for (const KolibriFile& f : kKolibriFiles)
        if (model == f.id) return &f;
    return nullptr;
}

tona::Kolibri1Hparams kolibri_hparams(const KolibriFile& f) {
    tona::Kolibri1Hparams h;
    h.n_layer = f.u[0], h.d = f.u[1], h.vocab = f.u[2], h.n_head = f.u[3], h.n_head_kv = f.u[4];
    h.head_dim = f.u[5], h.window = f.u[6], h.n_dense = f.u[7], h.dense_ff = f.u[8];
    h.n_expert = f.u[9], h.n_expert_used = f.u[10], h.expert_ff = f.u[11], h.shexp_ff = f.u[12];
    h.index_topk = f.u[13], h.pool_block = f.u[14], h.pool_blocks = f.u[15];
    for (uint32_t l = 0; l < h.n_layer; l++) {
        h.is_window.push_back(static_cast<uint8_t>(f.is_window[l]));
        h.is_pool_source.push_back(static_cast<uint8_t>(f.is_pool_source[l]));
        h.kv_source.push_back(f.kv_source[l]);
    }
    return h;
}

}  // namespace

double hip_slot_vram_gb(const Settings& s, double fallback) {
    if (!is_hip_backend(s.backend)) return fallback;
    const bool mtp = s.drafter == "mtp";
    if (s.model == "ornith-1.5-35b-a3b")
        return static_cast<double>(tona::qwen35moe::hip_slot_state_bytes(ornith_hparams(), tona::backend::BMAX, mtp)) /
               GB;
    if (const Q4File* f = q4_file_of(s.model))
        return static_cast<double>(tona::qwen4exp::hip_slot_state_bytes(q4_hparams(*f), tona::backend::BMAX,
                                                                        tona::gpu::kMegaRawRing, mtp)) /
               GB;
    if (const KolibriFile* f = kolibri_file_of(s.model)) {
        const int max_ctx = s.ctx > 0 ? s.ctx : kDefaultSlotCtx;
        return static_cast<double>(
                   tona::kolibri1::hip_slot_state_bytes(kolibri_hparams(*f), max_ctx, tona::backend::BMAX)) /
               GB;
    }
    return fallback;
}

}  // namespace tona::install
