// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The chunked WY DeltaNet prefill (launch_dn_wy plus the serial kernel for the last tokens) against the serial prefill
// kernel k_deltanet_prefill_128. Error bound, stated before the first run: output and state differ by at most 3e-3 of
// the largest absolute value of the serial result (the f16 operands alone give about 5e-4, the same bound the HIP
// version of this kernel is tested with). Cut test: one pass of n tokens against two passes cut at a multiple of 32 are
// bit-identical in output and state. Needs the GPU, no model file.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/kernels/scan/dn_wy_scan.h"

namespace {

using namespace tona::cuda::kern;

constexpr int kS = 128, kKHeads = 4, kVHeads = 8;
std::mt19937 rng(91);

std::vector<float> rnd(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

void normalize_rows(std::vector<float>& v) {
    for (size_t r = 0; r < v.size() / kS; ++r) {
        double ss = 0;
        for (int i = 0; i < kS; ++i) ss += (double)v[r * kS + i] * v[r * kS + i];
        const float inv = 1.0f / std::sqrt((float)ss + 1e-6f);
        for (int i = 0; i < kS; ++i) v[r * kS + i] *= inv;
    }
}

float* up(const std::vector<float>& v) {
    float* p = nullptr;
    cudaMalloc(&p, v.size() * 4);
    cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    return p;
}

struct Regime {
    const char* name;
    float a_lo, a_hi;  // a_log range (decay strength)
    float al_lo, al_hi;
    int n;
};

struct Data {
    std::vector<float> q, k, v, z, beta, alpha, dt, a_log, nw, state;
};

Data make(const Regime& r) {
    Data d;
    d.q = rnd((size_t)r.n * kKHeads * kS, -1, 1);
    d.k = rnd((size_t)r.n * kKHeads * kS, -1, 1);
    normalize_rows(d.q);
    normalize_rows(d.k);
    d.v = rnd((size_t)r.n * kVHeads * kS, -1, 1);
    d.z = rnd((size_t)r.n * kVHeads * kS, -1, 1);
    d.beta = rnd((size_t)r.n * kVHeads, -3, 3);
    d.alpha = rnd((size_t)r.n * kVHeads, r.al_lo, r.al_hi);
    d.dt = rnd(kVHeads, -1, 1);
    d.a_log = rnd(kVHeads, r.a_lo, r.a_hi);
    d.nw = rnd(kS, 0.5f, 1.5f);
    d.state = rnd((size_t)kVHeads * kS * kS, -0.2f, 0.2f);
    return d;
}

struct Result {
    std::vector<float> out, state;
};

// mode 0: serial kernel; mode 1: chunked then serial tail; cut >= 0: two passes cut at `cut` tokens
Result run(const Data& d, int n, int mode, int cut, size_t scratch_bytes) {
    float *q = up(d.q), *k = up(d.k), *v = up(d.v), *z = up(d.z), *beta = up(d.beta), *alpha = up(d.alpha),
          *dt = up(d.dt), *al = up(d.a_log), *nw = up(d.nw), *st = up(d.state);
    float* out = nullptr;
    cudaMalloc(&out, (size_t)n * kVHeads * kS * 4);
    cudaMemset(out, 0, (size_t)n * kVHeads * kS * 4);
    void* scratch = nullptr;
    cudaMalloc(&scratch, scratch_bytes ? scratch_bytes : 16);
    DeltaNetArgs a{q, k, v, z, beta, alpha, dt, al, nw, st, out, kKHeads, kVHeads, kS, n, 1e-6f};
    const int pieces[2] = {cut >= 0 ? cut : n, cut >= 0 ? n - cut : 0};
    int t0 = 0;
    for (int pc = 0; pc < 2; ++pc) {
        if (pieces[pc] == 0) continue;
        DeltaNetArgs p = dn_args_from(a, t0);
        p.nb = pieces[pc];
        int done = mode == 1 ? launch_dn_wy(p, scratch, scratch_bytes, nullptr) : 0;
        if (done < p.nb) {
            const DeltaNetArgs tail = dn_args_from(p, done);
            k_deltanet_prefill_128<<<dim3(kVHeads, 4), 128>>>(tail);
        }
        t0 += pieces[pc];
    }
    cudaDeviceSynchronize();
    Result r;
    r.out.resize((size_t)n * kVHeads * kS);
    r.state.resize((size_t)kVHeads * kS * kS);
    cudaMemcpy(r.out.data(), out, r.out.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(r.state.data(), st, r.state.size() * 4, cudaMemcpyDeviceToHost);
    for (float* p : {q, k, v, z, beta, alpha, dt, al, nw, st, out}) cudaFree(p);
    cudaFree(scratch);
    return r;
}

double rel_err(const std::vector<float>& x, const std::vector<float>& ref) {
    double mx = 0, md = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::fmax(mx, std::fabs(ref[i]));
        md = std::fmax(md, std::fabs(x[i] - ref[i]));
        if (!std::isfinite(x[i])) return 1e9;
    }
    return md / mx;
}

bool same(const std::vector<float>& x, const std::vector<float>& y) {
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i] != y[i]) return false;
    return true;
}

// One warp, one mma: A (16x16, row-major) and B (8 columns, B[n][k] row-major) hold small distinct integers, the
// fragments are loaded with the layout the kernels use, and D is compared with the plain product (exact in FP32)
__global__ void k_frag_layout(const __half* A, const __half* B, float* D) {
    const int lane = threadIdx.x, g = lane >> 2, t4 = lane & 3;
    const uint32_t a[4] = {wy_ld32(&A[g * 16 + 2 * t4]), wy_ld32(&A[(g + 8) * 16 + 2 * t4]),
                           wy_ld32(&A[g * 16 + 8 + 2 * t4]), wy_ld32(&A[(g + 8) * 16 + 8 + 2 * t4])};
    float d[4] = {};
    wy_mma(d, a, wy_ld32(&B[g * 16 + 2 * t4]), wy_ld32(&B[g * 16 + 8 + 2 * t4]));
    D[g * 8 + 2 * t4] = d[0];
    D[g * 8 + 2 * t4 + 1] = d[1];
    D[(g + 8) * 8 + 2 * t4] = d[2];
    D[(g + 8) * 8 + 2 * t4 + 1] = d[3];
}

bool frag_layout_ok() {
    std::vector<__half> a(256), b(128);
    for (int i = 0; i < 256; ++i) a[i] = __float2half((float)((i * 7) % 13 - 6));
    for (int i = 0; i < 128; ++i) b[i] = __float2half((float)((i * 5) % 11 - 5));
    __half *da, *db;
    float* dd;
    cudaMalloc(&da, 512);
    cudaMalloc(&db, 256);
    cudaMalloc(&dd, 512);
    cudaMemcpy(da, a.data(), 512, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), 256, cudaMemcpyHostToDevice);
    k_frag_layout<<<1, 32>>>(da, db, dd);
    std::vector<float> d(128);
    cudaMemcpy(d.data(), dd, 512, cudaMemcpyDeviceToHost);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dd);
    int bad = 0;
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 8; ++n) {
            float ref = 0;
            for (int k = 0; k < 16; ++k) ref += __half2float(a[m * 16 + k]) * __half2float(b[n * 16 + k]);
            bad += d[m * 8 + n] != ref;
        }
    std::printf("mma fragment layout: %d of 128 outputs differ %s\n", bad, bad ? "FAIL" : "ok");
    return bad == 0;
}

}  // namespace

int main() {
    constexpr double kBound = 3e-3;
    int fails = 0;
    if (!frag_layout_ok()) return 1;  // a wrong layout makes every later number meaningless
    const Regime regimes[] = {{"mild decay, 2048 tokens", -0.5f, -0.01f, -2, 2, 2048},
                              {"strong decay, 1000 tokens (tail of 8)", -8.0f, -2.0f, 0, 3, 1000},
                              {"one chunk and a tail", -0.5f, -0.01f, -2, 2, 45}};
    const size_t seg = tona::cuda::kern::dn_wy_scratch_bytes(kVHeads, 5);  // 5 chunks per segment
    for (const Regime& r : regimes) {
        const Data d = make(r);
        const Result ref = run(d, r.n, 0, -1, 0);
        const Result got = run(d, r.n, 1, -1, seg);
        const double eo = rel_err(got.out, ref.out), es = rel_err(got.state, ref.state);
        const bool ok = eo <= kBound && es <= kBound;
        std::printf("%-40s output %.2e state %.2e (bound %.0e) %s\n", r.name, eo, es, kBound, ok ? "ok" : "FAIL");
        fails += !ok;
    }
    const Data d = make(regimes[0]);
    const Result whole = run(d, 2048, 1, -1, seg), cut = run(d, 2048, 1, 1024, seg);
    const bool cut_ok = same(whole.out, cut.out) && same(whole.state, cut.state);
    std::printf("cut at 1024 bit-identical: %s\n", cut_ok ? "ok" : "FAIL");
    fails += !cut_ok;
    return fails == 0 ? 0 : 1;
}
