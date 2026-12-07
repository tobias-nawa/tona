// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Test-only profile of the matvec phase with the IQ2_XXS, IQ2_XS and IQ1_S loops of Inkling (probe_kernels.h): k_mega
// runs OP_MATVEC steps only, as it does for a model whose profile names ExtraQuants::kInkling.
#include "backends/hip/probe/probe_kernels.h"
#include "backends/hip/probe/probe_set.h"

namespace tona::gpu::probe {
namespace {

struct InklingQuantProfile {
    static constexpr Q6Layout q6 = Q6Layout::kPlain;
    static constexpr ExtraQuants quants = ExtraQuants::kKolibri;
    static constexpr int max_experts = MEGA_MAX_EXPERTS;
    template <int NB>
    static __device__ __forceinline__ bool dispatch(const MegaOp&, const Ctx&) {
        return false;
    }
};

}  // namespace

const KernelSet& inkling_quant_kernels() { return ProbeKernels<InklingQuantProfile>::set; }

}  // namespace tona::gpu::probe
