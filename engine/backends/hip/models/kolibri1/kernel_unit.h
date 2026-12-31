// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The functions that launch and probe the k_mega instantiations of one Kolibri 1.1 extra-quant profile, shared by
// kernel.hip (base formats) and kernel_kolibri.hip (IQ2_XXS/IQ2_XS/IQ1_S/NVFP4). Each unit instantiates one profile
// so Ninja compiles both in parallel and each keeps its own device tables.
#pragma once

#include "backends/hip/kernels/matvec/matvec_dev.h"
#include "backends/hip/kernels/mega_dev.h"
#include "backends/hip/kernels/mega_kernel.h"
#include "backends/hip/models/kolibri1/kernel_set.h"
#include "backends/hip/models/kolibri1/profile.h"
#include "backends/hip/runtime/mega_util.h"

static_assert(!TONA_MATVEC_STAGED, "row_staged needs an LDS buffer, k_mega passes none");

namespace tona::gpu {
namespace {

using MegaKernel = void (*)(const MegaOp*, const DevTask*, MegaParams*, unsigned*, unsigned long long*, MegaScalars);

template <int NB, ExtraQuants X>
MegaKernel kernel_of(KernelTraits traits) {
    return traits.q6_tile ? k_mega<NB, Kolibri1Profile<Q6Layout::kBoth, X>>
                          : k_mega<NB, Kolibri1Profile<Q6Layout::kPlain, X>>;
}

template <ExtraQuants X>
MegaKernel kernel_ptr(int width_class, KernelTraits traits) {
    return width_class == 0   ? kernel_of<1, X>(traits)
           : width_class == 1 ? kernel_of<4, X>(traits)
                              : kernel_of<8, X>(traits);
}

template <ExtraQuants X>
void init_tables_x(const rope::YarnTable& yarn) {
    upload_tables();
    upload_yarn(yarn);
    check_yarn(yarn, X == ExtraQuants::kKolibri ? "backends/hip/models/kolibri1/kernel_kolibri.hip"
                                                : "backends/hip/models/kolibri1/kernel.hip");
}

template <ExtraQuants X>
KernelProbe probe_x(int width_class, KernelTraits traits) {
    const void* kernel = reinterpret_cast<const void*>(kernel_ptr<X>(width_class, traits));
    hipFuncAttributes fa{};
    HIPCHECK(hipFuncGetAttributes(&fa, kernel));
    KernelProbe p;
    p.vgprs = fa.numRegs, p.max_threads = fa.maxThreadsPerBlock;
    p.lds_bytes = fa.sharedSizeBytes, p.scratch_bytes = fa.localSizeBytes;
    HIPCHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&p.blocks_per_cu, kernel, THREADS, 0));
    return p;
}

template <ExtraQuants X>
void launch_x(int width_class, KernelTraits traits, const KernelArgs& a) {
    hipLaunchKernelGGL(kernel_ptr<X>(width_class, traits), dim3(a.blocks), dim3(THREADS), 0, 0,
                       static_cast<const MegaOp*>(a.ops), static_cast<const DevTask*>(a.tasks), a.dparams, a.bar,
                       a.prof, a.scalars);
}

template <ExtraQuants X>
const KernelSet& kolibri1_kernel_set() {
    static constexpr KernelSet set{init_tables_x<X>, probe_x<X>, launch_x<X>};
    return set;
}

}  // namespace
}  // namespace tona::gpu
