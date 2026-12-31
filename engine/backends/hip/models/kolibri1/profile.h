// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kernel profile of Kolibri 1.1 (kolibri1): sandwich RMSNorm, sliding-window ring attention, token-level NVFP4
// indexed sparse attention, and ungated SwiGLU MoE (384 experts -> MEGA_MAX_EXPERTS_WIDE).
#pragma once

#include "backends/hip/kernels/mega_kernel.h"
#include "backends/hip/kernels/ops/mega_op_moe.h"
#include "backends/hip/models/kolibri1/mega_op_sandwich.h"
#include "backends/hip/models/kolibri1/mega_op_sliding.h"
#include "backends/hip/models/kolibri1/mega_op_sparse.h"

namespace tona::gpu {
namespace {

template <Q6Layout L, ExtraQuants X = ExtraQuants::kNone>
struct Kolibri1Profile {
    static constexpr Q6Layout q6 = L;
    static constexpr ExtraQuants quants = X;
    static constexpr int max_experts = MEGA_MAX_EXPERTS_WIDE;
    static_assert(mailbox_matches_profile(max_experts, ArchId::Kolibri1, 1), "host mailbox width of Kolibri 1.1");
    static constexpr bool bypass = (X == ExtraQuants::kKolibri);

    template <int NB>
    static __device__ __forceinline__ bool dispatch(const MegaOp& op, const Ctx& c) {
        return dispatch_kolibri_norm_moe(op, c) || dispatch_kolibri_sliding(op, c) || dispatch_kolibri_sparse(op, c) ||
               dispatch_moe(op, c);
    }
};

}  // namespace
}  // namespace tona::gpu
