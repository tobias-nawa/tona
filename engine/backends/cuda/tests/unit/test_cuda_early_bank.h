// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Plan cases of the early expert copy: how many tail layers the plan borrows for the staging banks.
#pragma once
#include <algorithm>
#include <cstddef>

#include "backends/cuda/plan.h"
#include "testing/test_support.h"

namespace tona::cuda::test_early_bank {

using tona::Qwen35Hparams;
using tona::WeightPlan;

// Layers the plan borrows from the tail of the expert arena for a cold-prompt prefill: the pool alone, plus two staging
// banks of the experts that are not resident, one layer's worth each, so the next layer's experts copy while the
// current one computes. Both Ornith cases below are the 16 GB card at 4K context, where the early copy is in use.
inline int expected_borrow_layers(const OffloadPlan& op, const WeightPlan& wp, int n_layer) {
    const size_t one_layer = static_cast<size_t>(op.slots_per_layer) * wp.expert_bytes;
    const size_t misses = static_cast<size_t>(op.n_expert - op.slots_per_layer);
    const size_t need = op.prefill_pool_bytes + 2 * misses * early_bank_stride(wp.expert_bytes);
    return std::min(n_layer / 4, static_cast<int>((need + one_layer - 1) / one_layer));
}

// The pool is one layer and the plan borrows `layers` in total, as the formula above says.
inline bool borrow_ok(const OffloadPlan& op, const WeightPlan& wp, const Qwen35Hparams& hp, int layers) {
    return op.borrow_pool_layers == 1 && op.borrow_layers == layers &&
           op.borrow_layers == expected_borrow_layers(op, wp, static_cast<int>(hp.n_layer));
}

// The borrow stays at the pool layers when the arena has no room for banks (the cap of a quarter of the layers is
// reached) and when every expert has a slot (nothing streams, so there is nothing to copy early).
inline void borrow_edges() {
    WeightPlan wp;
    wp.expert_bytes = 2039808ull;
    Qwen35Hparams hp;
    OffloadPlan p;
    p.n_expert = 256;
    p.borrow_layers = 1;
    p.prefill_pool_bytes = 248ull * 1024 * 1024;
    hp.n_layer = 4;  // a quarter of the layers is one
    add_early_bank_layers(wp, hp, 171, p);
    EXPECT(p.borrow_pool_layers == 1 && p.borrow_layers == 1);
    hp.n_layer = 40;
    p.borrow_layers = 1;
    add_early_bank_layers(wp, hp, 256, p);
    EXPECT(p.borrow_layers == 1);
}

}  // namespace tona::cuda::test_early_bank
