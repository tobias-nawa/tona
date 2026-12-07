// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The dense matvec arguments and shared fused gated-residual launch for Q4Runner and Q4MtpEngine.
#pragma once
#include "backends/cuda/kernels/decode_fast.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/models/qwen4exp/q4_runner.h"

namespace tona::cuda {

inline bool q4_is_float_mat_type(uint32_t t) { return t == 0 || t == 1 || t == 30; }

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

struct Q4GrLaunch {
    const Hparams& h;
    const DevGR& gr;
    Q4Scratch& sc;
    float* R_buf;
    float* inj_out;
    int nb;
};

inline void q4_gr_norm_down(const Q4GrLaunch& g, cudaStream_t st) {
    const int d = static_cast<int>(g.h.d), hc = static_cast<int>(g.h.n_hc);
    const bool has_inj = (g.inj_out && g.gr.inject.ptr());
    const bool need_q8 = !q4_is_float_mat_type(g.gr.down.type) || (has_inj && !q4_is_float_mat_type(g.gr.inject.type));
    if (need_q8 && d <= 2048 && (d & 31) == 0) {
        kern::k_hc_norm_q8<<<dim3(hc, g.nb), 256, 0, st>>>({g.R_buf, g.gr.norm.as<float>(), g.sc.xn.as<float>(),
                                                            g.sc.xq.as<int8_t>(), g.sc.xmeta.as<kern::Q8Meta>(), d,
                                                            g.h.rms_eps});
    } else {
        kern::k_hc_norm<<<dim3(hc, g.nb), 256, 0, st>>>(g.R_buf, g.gr.norm.as<float>(), g.sc.xn.as<float>(), nullptr, d,
                                                        g.h.rms_eps);
        if (need_q8)
            kern::launch_quantize_q8(g.sc.xn.as<float>(), g.sc.xq.as<int8_t>(), g.sc.xmeta.as<kern::Q8Meta>(), hc * d,
                                     g.nb, st);
    }
    const kern::MatvecArgs da = q4_dense_mv(g.gr.down, g.sc, g.sc.xn.as<float>(), g.sc.hc_lo.as<float>(), g.nb);
    if (!has_inj) {
        kern::launch_matvec(g.gr.down.type, da, st);
    } else if (g.gr.down.type == 8 && g.gr.inject.type == 8) {
        kern::launch_matvec_pair(
            8, 8, {da, g.gr.inject.ptr(), g.inj_out, g.gr.inject.row_bytes, 0, static_cast<int>(g.gr.inject.out_rows)},
            st);
    } else {
        kern::launch_f16_matvec_pair(g.gr.down.type, da, g.gr.inject.type,
                                     q4_dense_mv(g.gr.inject, g.sc, g.sc.xn.as<float>(), g.inj_out, g.nb), st);
    }
}

// Runs gated residual and leaves sc.xq / sc.xmeta quantized for sc.mixed.
inline void q4_encode_gr(const Q4GrLaunch& g, cudaStream_t st) {
    q4_gr_norm_down(g, st);
    const int d = static_cast<int>(g.h.d), hc = static_cast<int>(g.h.n_hc), rank = static_cast<int>(g.h.hc_rank);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (!q4_is_float_mat_type(g.gr.up.type) && (rank & 31) == 0) {
        const int tot_subs = g.nb * (rank >> 5);
        kern::k_hc_silu_div_q8<<<(tot_subs + 3) / 4, 128, 0, st>>>(g.sc.hc_lo.as<float>(), g.sc.xq.as<int8_t>(),
                                                                   g.sc.xmeta.as<kern::Q8Meta>(), tot_subs, inv_hc);
    } else {
        kern::k_hc_silu_div<<<(g.nb * rank + 255) / 256, 256, 0, st>>>(g.sc.hc_lo.as<float>(), nullptr, g.nb * rank,
                                                                       inv_hc);
        if (!q4_is_float_mat_type(g.gr.up.type))
            kern::launch_quantize_q8(g.sc.hc_lo.as<float>(), g.sc.xq.as<int8_t>(), g.sc.xmeta.as<kern::Q8Meta>(), rank,
                                     g.nb, st);
    }
    kern::launch_matvec(g.gr.up.type,
                        q4_dense_mv(g.gr.up, g.sc, g.sc.hc_lo.as<float>(), g.sc.hc_gate.as<float>(), g.nb), st);
    if ((d & 31) == 0) {
        kern::k_hc_mix_gate_q8<<<dim3((d + 255) / 256, g.nb), 256, 0, st>>>(
            {g.sc.xn.as<float>(), g.sc.hc_gate.as<float>(), g.sc.mixed.as<float>(), g.sc.xq.as<int8_t>(),
             g.sc.xmeta.as<kern::Q8Meta>(), d, hc});
    } else {
        kern::k_hc_mix_gate<<<dim3((d + 255) / 256, g.nb), 256, 0, st>>>(g.sc.xn.as<float>(), g.sc.hc_gate.as<float>(),
                                                                         g.sc.mixed.as<float>(), nullptr, d, hc);
        kern::launch_quantize_q8(g.sc.mixed.as<float>(), g.sc.xq.as<int8_t>(), g.sc.xmeta.as<kern::Q8Meta>(), d, g.nb,
                                 st);
    }
}

}  // namespace tona::cuda
