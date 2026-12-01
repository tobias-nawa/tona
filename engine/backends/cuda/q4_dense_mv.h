// The dense matvec arguments of the qwen4exp runners, shared by the files of Q4Runner
#pragma once
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/q4_runner.h"

namespace tona::cuda {

inline kern::MatvecArgs q4_dense_mv(const DevMat& m, const Q4Scratch& sc, const float* xf, float* y, int nb) {
    kern::MatvecArgs a{};
    a.w = m.ptr();
    a.xq = sc.xq.as<int8_t>();
    a.meta = sc.xmeta.as<kern::Q8Meta>();
    a.xf = xf;
    a.y = y;
    a.row_bytes = m.row_bytes;
    a.k = static_cast<int>(m.k);
    a.out_rows = static_cast<int>(m.out_rows);
    a.n_used = 1;
    a.nb = nb;
    a.x_div = 1;
    return a;
}

}  // namespace tona::cuda
