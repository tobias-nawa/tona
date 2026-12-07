// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GEMM with the weights in IQ2_XS and IQ1_S (Inkling); a unit of its own so that the machine code of the units of the
// other architectures does not move (kernels: gpu/gemm_q_dev.h).
#include "backends/hip/kernels/gemm/gemm_q_inkling.h"
// The unpackers of the other formats stay unused in this unit
#pragma clang diagnostic ignored "-Wunused-function"

#include "backends/hip/kernels/gemm/gemm_q_dev.h"

namespace tona::gpu {

namespace {

constexpr QFormat FORMATS[] = {{17, launch_gemm_q<17>}, {19, launch_gemm_q<19>}, {29, launch_gemm_q<29>}};

}  // namespace

bool gemm_q_inkling_type(uint32_t type) { return type == 17 || type == 19 || type == 29; }

void gemm_q_inkling(uint32_t type, const GemmQSeg* segs, int nseg, hipStream_t stream) {
    upload_tables();
    if (!run_gemm_q(FORMATS, std::size(FORMATS), type, segs, nseg, stream))
        throw std::runtime_error(std::format("gemm_q: no kernel for type {}", type));
}

}  // namespace tona::gpu
