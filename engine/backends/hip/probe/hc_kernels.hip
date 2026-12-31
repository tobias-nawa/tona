// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Test-only profile of the hyper-connection steps of the Coder (probe_kernels.h): the norm steps that quantize the
// stream and the fused down and up products of mega_op_hc.h.
#include "backends/hip/kernels/ops/mega_op_norm.h"
#include "backends/hip/models/qwen4exp/mega_op_hc.h"
#include "backends/hip/probe/probe_kernels.h"
#include "backends/hip/probe/probe_set.h"

namespace tona::gpu::probe {
namespace {

// k_mega with the norm steps and the fused hyper-connection steps only
struct HcProfile {
    static constexpr Q6Layout q6 = Q6Layout::kPlain;
    static constexpr int max_experts = MEGA_MAX_EXPERTS;
    template <int NB>
    static __device__ __forceinline__ bool dispatch(const MegaOp& op, const Ctx& c) {
        return dispatch_hc<NB>(op, c) || dispatch_norm(op, c);
    }
};

}  // namespace

const KernelSet& hc_kernels() { return ProbeKernels<HcProfile>::set; }

}  // namespace tona::gpu::probe
