// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The chunked Mamba-2 scan (k_mamba_ssd, 32-token chunks, mma.m16n8k16) against the serial scan
// k_mamba_scan_warp_128. Error bound, stated before the first run: y and state differ by at most 3e-3 of the largest
// absolute value of the serial result (the bound of the HIP version of this kernel). The tokens after the last whole
// chunk run in the serial scan, as in the engine. Cut test: one pass against two passes cut at a multiple of 32 are
// bit-identical. Needs the GPU, no model file.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "backends/cuda/kernels/scan/mamba_ssd.h"

namespace {

using namespace tona::cuda::kern;

constexpr int kHeads = 8, kGroups = 2, kP = 64, kN = 128, kInner = kHeads * kP;
constexpr int kConv = kInner + 2 * kGroups * kN;
std::mt19937 rng(5);

std::vector<float> rnd(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

float* up(const std::vector<float>& v) {
    float* p = nullptr;
    cudaMalloc(&p, v.size() * 4);
    cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    return p;
}

struct Data {
    std::vector<float> conv, dt, dtb, a, d, state;
};

Data make(int n, float a_lo, float a_hi) {
    return {rnd((size_t)n * kConv, -1, 1), rnd((size_t)n * kHeads, -3, 1), rnd(kHeads, -1, 1),
            rnd(kHeads, a_lo, a_hi),       rnd(kHeads, 0.5f, 1.5f),        rnd((size_t)kInner * kN, -0.3f, 0.3f)};
}

struct Result {
    std::vector<float> y, state;
};

// mode 0: serial scan; mode 1: chunked kernel for the whole chunks, serial for the rest; cut >= 0: two passes
Result run(const Data& d, int n, int mode, int cut) {
    float *conv = up(d.conv), *dt = up(d.dt), *dtb = up(d.dtb), *a = up(d.a), *dk = up(d.d), *st = up(d.state);
    float* y = nullptr;
    cudaMalloc(&y, (size_t)n * kInner * 4);
    cudaMemset(y, 0, (size_t)n * kInner * 4);
    const int pieces[2] = {cut >= 0 ? cut : n, cut >= 0 ? n - cut : 0};
    int t0 = 0;
    for (int pc = 0; pc < 2; ++pc) {
        if (pieces[pc] == 0) continue;
        MambaScanArgs sa{conv + (size_t)t0 * kConv,
                         dt + (size_t)t0 * kHeads,
                         dtb,
                         a,
                         dk,
                         st,
                         y + (size_t)t0 * kInner,
                         kInner,
                         kHeads,
                         kP,
                         kN,
                         kGroups,
                         kConv,
                         kHeads,
                         0,
                         pieces[pc],
                         1.0f};
        if (mode == 1 && sa.nb >= kSsdQ) {
            MambaScanArgs w = sa;
            w.nb = sa.nb / kSsdQ * kSsdQ;
            k_mamba_ssd<<<kHeads, 128>>>(w);
            sa.conv += (size_t)w.nb * kConv;
            sa.dt_in += (size_t)w.nb * kHeads;
            sa.y_out += (size_t)w.nb * kInner;
            sa.nb -= w.nb;
        }
        if (sa.nb > 0) launch_mamba_scan(sa, true, nullptr);
        t0 += pieces[pc];
    }
    cudaDeviceSynchronize();
    Result r;
    r.y.resize((size_t)n * kInner);
    r.state.resize((size_t)kInner * kN);
    cudaMemcpy(r.y.data(), y, r.y.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(r.state.data(), st, r.state.size() * 4, cudaMemcpyDeviceToHost);
    for (float* p : {conv, dt, dtb, a, dk, st, y}) cudaFree(p);
    return r;
}

double rel_err(const std::vector<float>& x, const std::vector<float>& ref) {
    double mx = 0, md = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(x[i])) return 1e9;
        mx = std::fmax(mx, std::fabs(ref[i]));
        md = std::fmax(md, std::fabs(x[i] - ref[i]));
    }
    return md / mx;
}

bool same(const std::vector<float>& x, const std::vector<float>& y) {
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i] != y[i]) return false;
    return true;
}

}  // namespace

int main() {
    constexpr double kBound = 3e-3;
    struct Regime {
        const char* name;
        float a_lo, a_hi;
        int n;
    };
    const Regime regimes[] = {{"mild decay, 1024 tokens", -1.0f, -0.05f, 1024},
                              {"strong decay, 1000 tokens (tail of 8)", -16.0f, -4.0f, 1000},
                              {"one chunk and a tail", -1.0f, -0.05f, 45}};
    int fails = 0;
    for (const Regime& r : regimes) {
        const Data d = make(r.n, r.a_lo, r.a_hi);
        const Result ref = run(d, r.n, 0, -1), got = run(d, r.n, 1, -1);
        const double ey = rel_err(got.y, ref.y), es = rel_err(got.state, ref.state);
        const bool ok = ey <= kBound && es <= kBound;
        std::printf("%-40s y %.2e state %.2e (bound %.0e) %s\n", r.name, ey, es, kBound, ok ? "ok" : "FAIL");
        fails += !ok;
    }
    const Data d = make(1024, -1.0f, -0.05f);
    const Result whole = run(d, 1024, 1, -1), cut = run(d, 1024, 1, 512);
    const bool cut_ok = same(whole.y, cut.y) && same(whole.state, cut.state);
    std::printf("cut at 512 bit-identical: %s\n", cut_ok ? "ok" : "FAIL");
    fails += !cut_ok;
    return fails == 0 ? 0 : 1;
}
