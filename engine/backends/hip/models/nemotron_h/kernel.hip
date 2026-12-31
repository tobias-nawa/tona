// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The megakernel of Bolt (nemotron_h_moe): the instantiations of k_mega with its profile and the functions that launch
// and probe them. A launch needs the kernel in the same translation unit (no -fgpu-rdc); the host code in
// gpu/mega_launch.cpp reaches these functions through the KernelSet.

#include "backends/hip/kernels/matvec/matvec_dev.h"
#include "backends/hip/kernels/mega_dev.h"
#include "backends/hip/kernels/mega_kernel.h"
#include "backends/hip/models/nemotron_h/draft_kernel.h"
#include "backends/hip/models/nemotron_h/kernel_set.h"
#include "backends/hip/models/nemotron_h/kernel_wide.h"
#include "backends/hip/models/nemotron_h/profile.h"
#include "backends/hip/runtime/mega_util.h"

static_assert(!TONA_MATVEC_STAGED, "row_staged needs an LDS buffer, k_mega passes none");

namespace tona::gpu {
namespace {

static_assert(kBoltFattnSplits == FA_SPL, "the host sizes the partial results of the full attention by this");

using MegaKernel = void (*)(const MegaOp*, const DevTask*, MegaParams*, unsigned*, unsigned long long*, MegaScalars);

// Width classes 0 (NB = 1) and 1 (NB = 4); class 2 (NB = 8) lives in kernel_wide.hip
MegaKernel kernel_ptr(int width_class) {
    return width_class == 0 ? MegaKernel(&k_mega<1, NemotronHProfile>) : MegaKernel(&k_mega<4, NemotronHProfile>);
}

// No RoPE in the model, so no YaRN table
void init_tables(const rope::YarnTable&) {
    upload_tables();
    nemotron_h_wide_init_tables();
    nemotron_h_draft_init_tables();
}

KernelProbe probe(int width_class, KernelTraits traits) {
    if (traits.draft) return nemotron_h_draft_probe(width_class);
    if (width_class != 0 && width_class != 1) return nemotron_h_wide_probe();
    const void* kernel = reinterpret_cast<const void*>(kernel_ptr(width_class));
    hipFuncAttributes fa{};
    HIPCHECK(hipFuncGetAttributes(&fa, kernel));
    KernelProbe p;
    p.vgprs = fa.numRegs, p.max_threads = fa.maxThreadsPerBlock;
    p.lds_bytes = fa.sharedSizeBytes, p.scratch_bytes = fa.localSizeBytes;
    HIPCHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&p.blocks_per_cu, kernel, THREADS, 0));
    return p;
}

void launch(int width_class, KernelTraits traits, const KernelArgs& a) {
    if (traits.draft) {
        nemotron_h_draft_launch(width_class, a);
        return;
    }
    if (width_class != 0 && width_class != 1) {
        nemotron_h_wide_launch(a);
        return;
    }
    hipLaunchKernelGGL(kernel_ptr(width_class), dim3(a.blocks), dim3(THREADS), 0, 0, static_cast<const MegaOp*>(a.ops),
                       static_cast<const DevTask*>(a.tasks), a.dparams, a.bar, a.prof, a.scalars);
}

}  // namespace

const KernelSet& nemotron_h_kernels() {
    static constexpr KernelSet set{init_tables, probe, launch};
    return set;
}

}  // namespace tona::gpu
