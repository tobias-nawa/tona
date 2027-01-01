// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling short convolution (kernels/ik_conv.h) against ref::short_conv at the shapes of the model (K and V 1024
// channels with 8 heads, attention and MoE output 2304 channels), token by token and in calls of several tokens, with
// and without input-dependent taps. Needs the GPU, no model file. The kernel avoids fma, while the CPU reference is
// compiled by the host compiler (which may contract fma under -march=x86-64-v3): outputs must agree to the rounding of
// the sum (8 ulp of the sum of the absolute summands per output, the bound of a sum that cancels); the widths must
// agree bit for bit.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/inkling/ik_conv.h"
#include "models/inkling/ref/ref_inkling_ops.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(77);

std::vector<float> random_vec(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

struct Case {
    int ch, taps, n_tok, n_heads;
    std::vector<float> x, w, dyn, hist0;  // dyn empty: static taps only
};

// The case through the GPU in calls of `width` tokens; returns all outputs followed by the final state
std::vector<float> run_gpu(const Case& c, int width) {
    const int ch = c.ch, taps = c.taps;
    const bool dyn = !c.dyn.empty();
    std::vector<float> hist = c.hist0;
    DevBuf dx(c.x.size() * 4), dout(c.x.size() * 4), dhist(hist.size() * 4), dw(c.w.size() * 4);
    DevBuf ddyn(dyn ? c.dyn.size() * 4 : 4);
    cuda_check(cudaMemcpy(dx.raw(), c.x.data(), c.x.size() * 4, cudaMemcpyHostToDevice), "x");
    cuda_check(cudaMemcpy(dhist.raw(), hist.data(), hist.size() * 4, cudaMemcpyHostToDevice), "hist");
    cuda_check(cudaMemcpy(dw.raw(), c.w.data(), c.w.size() * 4, cudaMemcpyHostToDevice), "w");
    if (dyn) cuda_check(cudaMemcpy(ddyn.raw(), c.dyn.data(), c.dyn.size() * 4, cudaMemcpyHostToDevice), "dyn");
    const float f = 1.0f / std::sqrt((float)((dyn ? 2 : 1) * taps + 1));
    for (int t = 0; t < c.n_tok; t += width) {
        const int n = std::min(width, c.n_tok - t);
        IkConvArgs a{dx.as<const float>() + (size_t)t * ch,
                     dout.as<float>() + (size_t)t * ch,
                     dhist.as<float>(),
                     dw.as<const float>(),
                     dyn ? ddyn.as<const float>() + (size_t)t * c.n_heads * taps : nullptr,
                     ch,
                     taps,
                     n,
                     c.n_heads,
                     f};
        launch_ik_short_conv(a, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "sync");
    std::vector<float> out(c.x.size());
    cuda_check(cudaMemcpy(out.data(), dout.raw(), out.size() * 4, cudaMemcpyDeviceToHost), "out");
    cuda_check(cudaMemcpy(hist.data(), dhist.raw(), hist.size() * 4, cudaMemcpyDeviceToHost), "hist back");
    out.insert(out.end(), hist.begin(), hist.end());
    return out;
}

// The CPU reference, token by token; outputs followed by the final state
std::vector<float> run_cpu(const Case& c) {
    std::vector<float> hist = c.hist0, ref;
    for (int t = 0; t < c.n_tok; ++t) {
        const std::vector<float> xt(c.x.begin() + (size_t)t * c.ch, c.x.begin() + (size_t)(t + 1) * c.ch);
        const float* d = c.dyn.empty() ? nullptr : c.dyn.data() + (size_t)t * c.n_heads * c.taps;
        const auto o = tona::ref::short_conv(hist, c.taps, xt, c.w.data(), d, c.n_heads);
        ref.insert(ref.end(), o.begin(), o.end());
    }
    ref.insert(ref.end(), hist.begin(), hist.end());
    return ref;
}

// Per output, the sum of the absolute values of everything that is added up (the input, the taps, the dynamic taps),
// times the output factor: the rounding bound of a sum that cancels is a few ulp of this, not of the result
std::vector<double> abs_sums(const Case& c) {
    std::vector<double> sums;
    std::vector<float> win((size_t)(c.taps - 1) * c.ch);
    std::copy(c.hist0.begin(), c.hist0.end(), win.begin());
    const double f = 1.0 / std::sqrt((double)((c.dyn.empty() ? 1 : 2) * c.taps + 1));
    for (int t = 0; t < c.n_tok; ++t) {
        for (int ch = 0; ch < c.ch; ++ch) {
            auto in = [&](int i) { return i < c.taps - 1 ? win[(size_t)i * c.ch + ch] : c.x[(size_t)t * c.ch + ch]; };
            double sum = std::fabs((double)c.x[(size_t)t * c.ch + ch]);
            for (int i = 0; i < c.taps; ++i) sum += std::fabs((double)in(i)*c.w[(size_t)ch * c.taps + i]);
            if (!c.dyn.empty())
                for (int lag = 0; lag < c.taps; ++lag)
                    sum += std::fabs((double)in(c.taps - 1 - lag) *
                                     c.dyn[((size_t)t * c.n_heads + ch / (c.ch / c.n_heads)) * c.taps + lag]);
            sums.push_back(sum * f);
        }
        for (int i = 0; i + 1 < c.taps; ++i)
            for (int ch = 0; ch < c.ch; ++ch)
                win[(size_t)i * c.ch + ch] =
                    i + 2 < c.taps ? win[(size_t)(i + 1) * c.ch + ch] : c.x[(size_t)t * c.ch + ch];
    }
    return sums;
}

int check(const char* name, int ch, int taps, int n_tok, int n_heads, bool dynamic) {
    Case c{ch,
           taps,
           n_tok,
           n_heads,
           random_vec((size_t)n_tok * ch, -2.0f, 2.0f),
           random_vec((size_t)ch * taps, -0.5f, 0.5f),
           dynamic ? random_vec((size_t)n_tok * n_heads * taps, -0.5f, 0.5f) : std::vector<float>(),
           random_vec((size_t)(taps - 1) * ch, -2.0f, 2.0f)};
    const auto ref = run_cpu(c);
    const auto g1 = run_gpu(c, 1);
    int fails = 0;
    double worst = 0;
    size_t worst_i = 0;
    const auto bound = abs_sums(c);
    for (size_t i = 0; i < ref.size(); ++i) {
        // the state after the outputs is copied, not computed: it must be identical
        const double scale = i < bound.size() ? bound[i] : 0.0;
        const double e = scale > 0 ? std::fabs((double)g1[i] - ref[i]) / scale : (g1[i] != ref[i] ? 1.0 : 0.0);
        if (e > worst) {
            worst = e;
            worst_i = i;
        }
    }
    // 8*6e-8 covers 1-2 ulp FMA contraction in the GCC CPU reference; GPU widths stay bit-exact below
    if (worst > 8 * 6e-8) {
        std::printf("  worst at %zu: gpu %.9g cpu %.9g\n", worst_i, g1[worst_i], ref[worst_i]);
        ++fails;
    }
    for (int width : {2, 3, 8, n_tok}) {
        const auto gw = run_gpu(c, width);
        if (std::memcmp(gw.data(), g1.data(), g1.size() * 4) != 0) {
            std::printf("  width %d differs from width 1\n", width);
            ++fails;
        }
    }
    std::printf("%s: channels %d, %d tokens, worst error (relative to the sum of |summands|) %.2e, %s\n", name, ch,
                n_tok, worst, fails ? "FAILED" : "ok");
    return fails;
}

}  // namespace

int main() {
    int fails = 0;
    fails += check("k_conv (static taps)", 1024, 4, 11, 8, false);
    fails += check("global k_conv (dynamic taps)", 1024, 4, 11, 8, true);
    fails += check("attention output conv", 2304, 4, 8, 8, false);
    fails += check("moe output conv", 2304, 4, 1, 8, false);
    std::printf(fails ? "test_cuda_ik_conv: %d FAILED\n" : "test_cuda_ik_conv: ok\n", fails);
    return fails ? 1 : 0;
}
