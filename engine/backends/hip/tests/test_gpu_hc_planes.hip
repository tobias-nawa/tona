// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The hyper-connection products of the Coder with two int8 planes per activation (gpu/mega_op_hc.h, run inside the real
// k_mega with a test-only profile, probe/hc_kernels.hip): norm and quantization of the stream, fused down product (with
// inject rows) and fused up product with the sigmoid mix, against float64 on the same Q8_0 weights. Two planes must
// leave only the rounding of the weights (error against the exact activations <= 2e-4, at least 10 times below the
// one-plane form), the device must agree with the planes it wrote, and the second plane must be what carries the gain.
// Needs the GPU, no model.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

#include "backends/hip/probe/probe_kernels.h"
#include "mega_rig.h"

namespace {

using namespace rig;
using tona::gpu::MegaOp;
using tona::gpu::Q8Meta;

int fails = 0;
#define EXPECT(c)                                                                    \
    do {                                                                             \
        if (!(c)) std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c), fails++; \
    } while (0)

constexpr int HC = 4, D = 2560, R_IN = HC * D, RANK = 320, N_INJ = 4;
constexpr float EPS = 1e-6f;

std::vector<float> randoms(size_t n, uint32_t seed, float sd, float mean = 0.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(mean, sd);
    std::vector<float> v(n);
    for (float& x : v) x = g(rng);
    return v;
}

class Dev : public DeviceBuffer {
public:
    template <class T>
    explicit Dev(const std::vector<T>& v) : DeviceBuffer(std::max<size_t>(v.size() * sizeof(T), 16)) {
        CHECK(hipMemcpy(get(), v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
};

template <class T>
std::vector<T> download(const DeviceBuffer& b, size_t n) {
    std::vector<T> v(n);
    CHECK(hipMemcpy(v.data(), b.get(), n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}

// A matrix [rows][k] as Q8_0 rows (F16 scale, 32 int8) and its dequantized values
struct Q8Matrix {
    std::vector<uint8_t> bytes;
    std::vector<double> dq;
    Q8Matrix(const std::vector<float>& w, int rows, int k) : dq(w.size()) {
        const int subs = k / 32;
        bytes.resize((size_t)rows * subs * 34);
        for (int r = 0; r < rows; r++)
            for (int s = 0; s < subs; s++) {
                const float* b = &w[(size_t)r * k + s * 32];
                float m = 0;
                for (int i = 0; i < 32; i++) m = std::max(m, std::fabs(b[i]));
                const _Float16 h = (_Float16)(m / 127.0f);
                const float d = (float)h;
                uint8_t* out = &bytes[((size_t)r * subs + s) * 34];
                std::memcpy(out, &h, 2);
                for (int i = 0; i < 32; i++) {
                    const int q = d > 0 ? (int)std::lrintf(b[i] / d) : 0;
                    out[2 + i] = (uint8_t)(int8_t)std::clamp(q, -127, 127);
                    dq[(size_t)r * k + s * 32 + i] = (double)std::clamp(q, -127, 127) * d;
                }
            }
    }
};

double rel_l2(const std::vector<double>& a, const std::vector<double>& ref) {
    double e = 0, n = 0;
    for (size_t i = 0; i < ref.size(); i++) e += (a[i] - ref[i]) * (a[i] - ref[i]), n += ref[i] * ref[i];
    return std::sqrt(e / n);
}

struct Out {
    std::vector<float> xn, lo, inj, mixed;
    std::vector<int8_t> q, q2;
    std::vector<Q8Meta> m, m2;
};

struct Weights {
    Q8Matrix down, inj, up;
    std::vector<float> norm;
    Weights()
        : down(randoms((size_t)RANK * R_IN, 1, 0.02f), RANK, R_IN),
          inj(randoms((size_t)N_INJ * R_IN, 2, 0.02f), N_INJ, R_IN),
          up(randoms((size_t)R_IN * RANK, 3, 0.06f), R_IN, RANK),
          norm(randoms(R_IN, 4, 0.2f, 1.0f)) {}
};

// The program on tokens of the stream R: norm + quantize, down + inject, up + mix. planes: 1 or 2 int8 planes.
Out run(Rig& rig, const Weights& w, const std::vector<float>& R, int nb, int planes) {
    const Dev dR(R), dw(w.norm), dwd(w.down.bytes), dwi(w.inj.bytes), dwu(w.up.bytes);
    const size_t n = (size_t)nb * R_IN;
    const DeviceBuffer dxn(n * 4), dq(n), dm(n / 32 * sizeof(Q8Meta)), dq2(n), dm2(n / 32 * sizeof(Q8Meta));
    const DeviceBuffer dlo((size_t)nb * RANK * 4), dinj((size_t)nb * 32 * 4), dmixed((size_t)nb * D * 4);
    const DeviceBuffer dqm((size_t)nb * D), dmm((size_t)nb * D / 32 * sizeof(Q8Meta));
    for (const DeviceBuffer* b : {&dq, &dq2}) CHECK(hipMemset(b->get(), 0, n));
    for (const DeviceBuffer* b : {&dm, &dm2}) CHECK(hipMemset(b->get(), 0, n / 32 * sizeof(Q8Meta)));
    const bool two = planes == 2;
    MegaOp comb, down, up;
    comb.kind = tona::gpu::OP_COMBINE_NORM, comb.i[0] = HC, comb.i[1] = D, comb.f[0] = EPS;
    comb.p[0] = dR.get(), comb.p[4] = dw.get(), comb.p[5] = dxn.get(), comb.p[6] = dq.get(), comb.p[7] = dm.get();
    comb.p[8] = two ? dq2.get() : nullptr, comb.p[9] = two ? dm2.get() : nullptr;
    down.kind = tona::gpu::OP_GR_DOWN, down.i[0] = R_IN, down.i[1] = RANK, down.i[2] = N_INJ, down.f[0] = 1.0f / HC;
    down.p[0] = dwd.get(), down.p[1] = dwi.get(), down.p[2] = dq.get(), down.p[3] = dm.get(), down.p[4] = dlo.get();
    down.p[5] = dinj.get(), down.p[8] = comb.p[8], down.p[9] = comb.p[9];
    up.kind = tona::gpu::OP_GR_UP_MIX, up.i[0] = HC, up.i[1] = D, up.i[2] = RANK, up.i[3] = two ? 1 : 0;
    up.p[0] = dwu.get(), up.p[1] = dlo.get(), up.p[2] = dxn.get(), up.p[3] = dmixed.get(), up.p[4] = dqm.get();
    up.p[5] = dmm.get();
    tona::gpu::MegaParams p{};
    p.nb = nb, p.commit = nb;
    EXPECT(rig.run({comb, down, up}, p));
    Out o;
    o.xn = download<float>(dxn, n), o.lo = download<float>(dlo, (size_t)nb * RANK);
    o.inj = download<float>(dinj, (size_t)nb * 32), o.mixed = download<float>(dmixed, (size_t)nb * D);
    o.q = download<int8_t>(dq, n), o.m = download<Q8Meta>(dm, n / 32);
    o.q2 = download<int8_t>(dq2, n), o.m2 = download<Q8Meta>(dm2, n / 32);
    return o;
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

// Float64 products of the weights with the activations a (nb tokens, R_IN each): lo, inject rows, then up + mix
struct Ref {
    std::vector<double> lo, inj, mixed;
};
Ref reference(const Weights& w, const std::vector<double>& a, const std::vector<float>& xn, int nb) {
    Ref r;
    r.lo.assign((size_t)nb * RANK, 0.0), r.inj.assign((size_t)nb * N_INJ, 0.0), r.mixed.assign((size_t)nb * D, 0.0);
    for (int t = 0; t < nb; t++) {
        for (int j = 0; j < RANK; j++) {
            double s = 0;
            for (int i = 0; i < R_IN; i++) s += w.down.dq[(size_t)j * R_IN + i] * a[(size_t)t * R_IN + i];
            r.lo[(size_t)t * RANK + j] = silu(s / HC);
        }
        for (int j = 0; j < N_INJ; j++) {
            double s = 0;
            for (int i = 0; i < R_IN; i++) s += w.inj.dq[(size_t)j * R_IN + i] * a[(size_t)t * R_IN + i];
            r.inj[(size_t)t * N_INJ + j] = s;
        }
        for (int c = 0; c < D; c++) {
            double m = 0;
            for (int g = 0; g < HC; g++) {
                double s = 0;
                for (int k = 0; k < RANK; k++)
                    s += w.up.dq[(size_t)(g * D + c) * RANK + k] * r.lo[(size_t)t * RANK + k];
                m += xn[(size_t)t * R_IN + g * D + c] / (1.0 + std::exp(-s));
            }
            r.mixed[(size_t)t * D + c] = m / HC;
        }
    }
    return r;
}

std::vector<double> planes_value(const Out& o, bool two) {
    std::vector<double> v(o.q.size());
    for (size_t i = 0; i < v.size(); i++)
        v[i] = (double)o.q[i] * o.m[i / 32].d + (two ? (double)o.q2[i] * o.m2[i / 32].d : 0.0);
    return v;
}

void check(Rig& rig, const Weights& w, int nb) {
    const auto R = randoms((size_t)nb * R_IN, 50 + (uint32_t)nb, 1.5f, 0.2f);
    const Out two = run(rig, w, R, nb, 2), one = run(rig, w, R, nb, 1);
    const std::vector<double> exact_in(two.xn.begin(), two.xn.end());
    const Ref exact = reference(w, exact_in, two.xn, nb);
    const Ref r2 = reference(w, planes_value(two, true), two.xn, nb);
    auto widen = [](const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); };
    std::vector<double> inj2, inj1;
    for (int t = 0; t < nb; t++)
        for (int j = 0; j < N_INJ; j++)
            inj2.push_back(two.inj[(size_t)t * 32 + j]), inj1.push_back(one.inj[(size_t)t * 32 + j]);
    const double dev_lo = rel_l2(widen(two.lo), r2.lo), dev_inj = rel_l2(inj2, r2.inj);
    const double e2_lo = rel_l2(widen(two.lo), exact.lo), e1_lo = rel_l2(widen(one.lo), exact.lo);
    const double e2_inj = rel_l2(inj2, exact.inj), e1_inj = rel_l2(inj1, exact.inj);
    const double e2_mix = rel_l2(widen(two.mixed), exact.mixed), e1_mix = rel_l2(widen(one.mixed), exact.mixed);
    const double plane2 = rel_l2(planes_value(two, true), exact_in),
                 plane1 = rel_l2(planes_value(one, false), exact_in);
    const bool ok = dev_lo <= 2e-5 && dev_inj <= 2e-5 && e2_lo <= 2e-4 && e2_inj <= 2e-4 && e2_mix <= 2e-4 &&
                    10 * e2_lo <= e1_lo && 10 * e2_inj <= e1_inj && 10 * e2_mix <= e1_mix && plane2 * 100 <= plane1;
    EXPECT(ok);
    std::printf(
        "%d tokens: activation error plane 1 %.1e, planes 1+2 %.1e; down %.1e (one plane %.1e), inject %.1e (%.1e), "
        "up+mix "
        "%.1e (%.1e); device against its own planes %.1e, %.1e: %s\n",
        nb, plane1, plane2, e2_lo, e1_lo, e2_inj, e1_inj, e2_mix, e1_mix, dev_lo, dev_inj, ok ? "ok" : "FAILED");
}

}  // namespace

int main() try {
    Rig rig(tona::gpu::probe::hc_kernels());
    const Weights w;
    for (int nb : {1, 2, 4}) check(rig, w, nb);
    std::printf(fails ? "FAILED\n" : "all ok\n");
    return fails ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "test_gpu_hc_planes: %s\n", e.what());
    return 2;
}
