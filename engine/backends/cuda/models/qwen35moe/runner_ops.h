// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Graph capture and the RMSNorm helpers of the Qwen MoE runner (runner.cu).
#pragma once
#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/decode_fast.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/models/qwen35moe/runner.h"

namespace tona::cuda {

template <typename Fn>
inline void launch_or_capture(CudaGraphExec& g, cudaStream_t st, Fn&& fn) {
    if (!g) {
        cuda_check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "graph begin capture");
        fn();
        cudaGraph_t raw = nullptr;
        cuda_check(cudaStreamEndCapture(st, &raw), "graph end capture");
        cudaGraphExec_t exec = nullptr;
        cudaError_t err = cudaGraphInstantiate(&exec, raw, 0);
        cudaGraphDestroy(raw);
        cuda_check(err, "graph instantiate");
        g.set(exec);
    }
    cuda_check(cudaGraphLaunch(g.get(), st), "cudaGraphLaunch");
}

inline void launch_norm_q8(const float* x, const float* w, const Scratch& sc, const Qwen35Hparams& h, int nb,
                           cudaStream_t st) {
    const int d = static_cast<int>(h.d);
    if (d >= 32 && (d % 32) == 0) {
        kern::launch_rmsnorm_q8(
            {x, w, sc.xnorm.as<float>(), sc.xq.as<int8_t>(), sc.xmeta.as<kern::Q8Meta>(), d, h.rms_eps}, nb, st);
        return;
    }
    kern::k_rmsnorm<<<nb, 256, 0, st>>>(x, w, sc.xnorm.as<float>(), d, h.rms_eps);
    kern::launch_quantize_q8(sc.xnorm.as<float>(), sc.xq.as<int8_t>(), sc.xmeta.as<kern::Q8Meta>(), d, nb, st);
}

inline void launch_add_norm_q8(const float* w, const Scratch& sc, const Qwen35Hparams& h, int nb, cudaStream_t st) {
    const int d = static_cast<int>(h.d);
    float* r = sc.r.as<float>();
    const float* y = sc.y.as<float>();
    if (d >= 32 && (d % 32) == 0) {
        kern::launch_rmsnorm_q8(
            {nullptr, w, sc.xnorm.as<float>(), sc.xq.as<int8_t>(), sc.xmeta.as<kern::Q8Meta>(), d, h.rms_eps, r, y}, nb,
            st);
        return;
    }
    kern::k_add_residual<<<(nb * d + 255) / 256, 256, 0, st>>>(r, y, nb * d);
    kern::k_rmsnorm<<<nb, 256, 0, st>>>(r, w, sc.xnorm.as<float>(), d, h.rms_eps);
    kern::launch_quantize_q8(sc.xnorm.as<float>(), sc.xq.as<int8_t>(), sc.xmeta.as<kern::Q8Meta>(), d, nb, st);
}

}  // namespace tona::cuda
