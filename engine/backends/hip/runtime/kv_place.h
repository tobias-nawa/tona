// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The HIP face of the KV split (Ornith, Bolt): the planner and its math are backend-free in core/memory/kv_place.h.
// These wrappers keep the call shape of the Mega programs and bind the policy of the Ornith family.
#pragma once

#include "core/memory/kv_place.h"

namespace tona::gpu {

struct KvSplit : backend::KvSplit {
    KvSplit() = default;
    explicit KvSplit(const backend::KvSplit& p) : backend::KvSplit(p) {}

    static KvSplit plan(size_t n_main, size_t n_mtp, int64_t max_ctx, size_t row, size_t budget) {
        return KvSplit(backend::KvSplit::plan({n_main, n_mtp, max_ctx, row}, budget));
    }
    static size_t default_budget(size_t n_main, size_t n_mtp, int64_t max_ctx, size_t row, int64_t free_bytes,
                                 int64_t reserve_bytes) {
        return backend::KvSplit::default_budget({n_main, n_mtp, max_ctx, row}, free_bytes, reserve_bytes,
                                                backend::kOrnithFamilyKvPolicy);
    }
};

}  // namespace tona::gpu
