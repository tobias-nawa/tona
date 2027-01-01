// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Wide-batch (NB = 8) megakernel translation unit of Bolt (nemotron_h_moe).
// Isolated from models/nemotron_h/kernel.hip so NB = 8 compiles in parallel with NB = 1 and NB = 4.
#include "backends/hip/kernels/matvec/matvec_dev.h"
#include "backends/hip/kernels/mega_dev.h"
#include "backends/hip/kernels/mega_kernel.h"
#include "backends/hip/models/nemotron_h/kernel_wide.h"
#include "backends/hip/models/nemotron_h/profile.h"
#include "backends/hip/runtime/mega_util.h"

static_assert(!TONA_MATVEC_STAGED, "row_staged needs an LDS buffer, k_mega passes none");

namespace tona::gpu {

void nemotron_h_wide_init_tables() { upload_tables(); }

KernelProbe nemotron_h_wide_probe() {
    const void* kernel = reinterpret_cast<const void*>(&k_mega<8, NemotronHProfile>);
    hipFuncAttributes fa{};
    HIPCHECK(hipFuncGetAttributes(&fa, kernel));
    KernelProbe p;
    p.vgprs = fa.numRegs, p.max_threads = fa.maxThreadsPerBlock;
    p.lds_bytes = fa.sharedSizeBytes, p.scratch_bytes = fa.localSizeBytes;
    HIPCHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&p.blocks_per_cu, kernel, THREADS, 0));
    return p;
}

void nemotron_h_wide_launch(const KernelArgs& a) {
    hipLaunchKernelGGL((k_mega<8, NemotronHProfile>), dim3(a.blocks), dim3(THREADS), 0, 0,
                       static_cast<const MegaOp*>(a.ops), static_cast<const DevTask*>(a.tasks), a.dparams, a.bar,
                       a.prof, a.scalars);
}

}  // namespace tona::gpu
