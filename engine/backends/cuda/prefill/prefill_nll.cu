// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Negative log-likelihood of the tokens of one prefill chunk (perplexity runs of the prefill engine).
#include <algorithm>
#include <cmath>

#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/prefill/prefill.h"
#include "core/host_logits.h"
#include "core/image_rows.h"

namespace tona::cuda {

void PrefillEngine::compute_chunk_nll(int n_tok, int global_off, int total_n, const int32_t* all_toks,
                                      std::vector<float>& nll, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int vocab = static_cast<int>(h_.vocab);
    kern::launch_rmsnorm_to_f16({m_.H, w_.output_norm().as<float>(), m_.xn_f16, nullptr, d, h_.rms_eps}, n_tok, st);
    // Reuse [m_.xn_f32 .. m_.y0) inside the workspace (dead during NLL, disjoint from m_.y0) to avoid cudaMalloc.
    const size_t avail_f = static_cast<size_t>(m_.y0 - m_.xn_f32);
    const int fit_t = static_cast<int>(avail_f / static_cast<size_t>(vocab));
    const int sub_t = std::min(n_tok, std::max(1, std::min(32, fit_t)));
    DevBuf fallback_logits;
    float* sub_ptr = m_.xn_f32;
    if (fit_t < 1) {
        fallback_logits.alloc(static_cast<size_t>(vocab) * sizeof(float));
        sub_ptr = fallback_logits.as<float>();
    }
    std::vector<float> h_lg(static_cast<size_t>(sub_t) * vocab);
    const int row_tile = 4096;
    for (int t0 = 0; t0 < n_tok; t0 += sub_t) {
        const int nt = std::min(sub_t, n_tok - t0);
        if (global_off + t0 + 1 >= total_n) break;
        for (int r0 = 0; r0 < vocab; r0 += row_tile) {
            const int nr = std::min(row_tile, vocab - r0);
            const RawMat rm{w_.output().type, w_.output().ptr() + static_cast<int64_t>(r0) * w_.output().row_bytes,
                            w_.output().row_bytes, nr, d};
            gemm_raw(rm, m_.xn_f16 + static_cast<int64_t>(t0) * d, m_.y0, nt, st);
            for (int b = 0; b < nt; ++b) {
                cuda_check(cudaMemcpyAsync(sub_ptr + static_cast<int64_t>(b) * vocab + r0,
                                           m_.y0 + static_cast<int64_t>(b) * nr, nr * sizeof(float),
                                           cudaMemcpyDeviceToDevice, st),
                           "pf nll tile");
            }
        }
        cuda_check(cudaMemcpyAsync(h_lg.data(), sub_ptr, static_cast<size_t>(nt) * vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "pf d2h nll");
        cuda_check(cudaStreamSynchronize(st), "pf sync nll");
        for (int b = 0; b < nt && global_off + t0 + b + 1 < total_n; ++b) {
            const int32_t target = all_toks[global_off + t0 + b + 1];
            if (backend::is_virtual_token(target)) continue;  // an image row is no token to predict
            nll[global_off + t0 + b] =
                static_cast<float>(backend::neg_log_p(h_lg.data() + static_cast<size_t>(b) * vocab, vocab, target));
        }
    }
}

}  // namespace tona::cuda
