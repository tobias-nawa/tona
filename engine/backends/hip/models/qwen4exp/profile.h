// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kernel profile of the Coder (qwen4exp): the op families its program runs, in the order the kernel tries them, and
// the Q6_K layouts of its kernel instantiation (see KernelProfile in gpu/mega_kernel.h). Only this architecture's
// kernel translation unit includes it, and with it the op headers of these families.
#pragma once

#include "backends/hip/kernels/mega_kernel.h"
#include "backends/hip/kernels/ops/mega_op_attn.h"
#include "backends/hip/kernels/ops/mega_op_dattn.h"
#include "backends/hip/kernels/ops/mega_op_dn.h"
#include "backends/hip/kernels/ops/mega_op_moe.h"
#include "backends/hip/kernels/ops/mega_op_mtp.h"
#include "backends/hip/kernels/ops/mega_op_norm.h"
#include "backends/hip/models/qwen4exp/mega_op_hc.h"
#include "backends/hip/models/qwen4exp/mega_op_ple.h"

namespace tona::gpu {
namespace {

// M: the instantiation for passes of a sequence with an image in its context (the RoPE position of the QSA prep op
// is the cache index + the M-RoPE delta); the text instantiation (M = false) has none of that code
template <Q6Layout L, bool M = false>
struct Qwen4ExpProfile {
    static constexpr Q6Layout q6 = L;
    static constexpr bool vision = true;  // has the instantiation M
    static constexpr int max_experts = MEGA_MAX_EXPERTS;
    static_assert(mailbox_matches_profile(max_experts, ArchId::Qwen4Exp, MEGA_MAX_EXPERTS), "host mailbox width");
    static constexpr const char* unit =
        M ? "backends/hip/models/qwen4exp/kernel_mrope.hip" : "backends/hip/models/qwen4exp/kernel.hip";

    // Hyper-connection norms, DeltaNet, QSA, drafter, MoE, PLE, MTP head. The order is the machine code's: the
    // first family that knows the step kind runs it.
    template <int NB>
    static __device__ __forceinline__ bool dispatch(const MegaOp& op, const Ctx& c) {
        return dispatch_hc<NB>(op, c) || dispatch_norm(op, c) || dispatch_dn<NB>(op, c) || dispatch_qsa_m<M>(op, c) ||
               dispatch_draft(op, c) || dispatch_moe(op, c) || dispatch_ple(op, c) || dispatch_mtp(op, c);
    }
};

// The profile of the 512-expert Flash-Next (same architecture, same op families): only the size class of the router
// rows differs. A struct of its own, so that the Coder's profile keeps its name and its kernel its machine code.
template <Q6Layout L, bool M = false>
struct Qwen4Exp512Profile : Qwen4ExpProfile<L, M> {
    static constexpr bool vision = false;
    static constexpr int max_experts = MEGA_MAX_EXPERTS_WIDE;
    static_assert(mailbox_matches_profile(max_experts, ArchId::Qwen4Exp, MEGA_MAX_EXPERTS + 1), "host mailbox width");
    static constexpr const char* unit = "backends/hip/models/qwen4exp/kernel_512.hip";
};

}  // namespace
}  // namespace tona::gpu
