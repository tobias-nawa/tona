// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Separate megakernel translation unit for Bolt's DFlash / LiLiCorr drafter (NemotronHDraftProfile).
// Isolated from arch/nemotron_h/kernel.hip so MegaKernel(&k_mega<NemotronHProfile>) compiles with identical ISA and
// VGPR budget.
#include "backends/hip/kernels/matvec/matvec_dev.h"
#include "backends/hip/kernels/mega_dev.h"
#include "backends/hip/kernels/mega_kernel.h"
#include "backends/hip/kernels/ops/mega_op_draft_ext.h"
#include "backends/hip/models/nemotron_h/draft_kernel.h"
#include "backends/hip/runtime/mega_util.h"

static_assert(!TONA_MATVEC_STAGED, "row_staged needs an LDS buffer, k_mega passes none");

namespace tona::gpu {
namespace {

struct NemotronHDraftProfile {
    static constexpr Q6Layout q6 = Q6Layout::kPlain;
    static constexpr ExtraQuants quants = ExtraQuants::kNvfp4Iq2xxs;
    static constexpr int max_experts = MEGA_MAX_EXPERTS_WIDE;
    static_assert(mailbox_matches_profile(max_experts, ArchId::NemotronHMoe, 1), "host mailbox width of Nemotron");

    template <int NB>
    static __device__ __forceinline__ bool dispatch(const MegaOp& op, const Ctx& c) {
        return dispatch_draft_ext(op, c);
    }
};

using MegaKernel = void (*)(const MegaOp*, const DevTask*, MegaParams*, unsigned*, unsigned long long*, MegaScalars);

MegaKernel draft_kernel_ptr(int width_class) {
    return width_class == 0   ? MegaKernel(&k_mega<1, NemotronHDraftProfile>)
           : width_class == 1 ? MegaKernel(&k_mega<4, NemotronHDraftProfile>)
                              : MegaKernel(&k_mega<8, NemotronHDraftProfile>);
}

}  // namespace

void nemotron_h_draft_init_tables() { upload_tables(); }

KernelProbe nemotron_h_draft_probe(int width_class) {
    const void* kernel = reinterpret_cast<const void*>(draft_kernel_ptr(width_class));
    hipFuncAttributes fa{};
    HIPCHECK(hipFuncGetAttributes(&fa, kernel));
    KernelProbe p;
    p.vgprs = fa.numRegs, p.max_threads = fa.maxThreadsPerBlock;
    p.lds_bytes = fa.sharedSizeBytes, p.scratch_bytes = fa.localSizeBytes;
    HIPCHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&p.blocks_per_cu, kernel, THREADS, 0));
    return p;
}

void nemotron_h_draft_launch(int width_class, const KernelArgs& a) {
    hipLaunchKernelGGL(draft_kernel_ptr(width_class), dim3(a.blocks), dim3(THREADS), 0, 0,
                       static_cast<const MegaOp*>(a.ops), static_cast<const DevTask*>(a.tasks), a.dparams, a.bar,
                       a.prof, a.scalars);
}

}  // namespace tona::gpu
