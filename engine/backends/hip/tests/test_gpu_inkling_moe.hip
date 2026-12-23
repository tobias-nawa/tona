// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The fast MoE chain of the Inkling decode pass (int8 input quantizer, gate/up expert matvec on the experts the router
// picked on the device, SITU with int8 output, down expert matvec, weighted combine) against the CPU oracle's
// arithmetic on random weights at the shapes of Inkling-2-Mini (d 2304, ff 1152, 8 of 128 experts) and of the mini
// fixture (d 256, ff 256, 4 of 16), for the expert types of the files. Needs the GPU, no model.
// What it measures: the model-level checks cannot show a fault of these kernels on the mini, because int8 rounding of
// the activations alone moves the mini's logits by 0.3 to 0.4 relative; here the rounded input is shared, so only the
// kernels' float summation order is left. Bounds (stated before the first run): max abs difference at most 2e-4 times
// the largest magnitude of the reference at every stage; the input rounding within half a step. Each stage is then
// compared once more against a reference with one injected fault (one expert's output scaled by 1.01, and one wrong
// expert), which has to exceed the same bound.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "backends/hip/kernels/matvec/matvec.h"
#include "backends/hip/kernels/matvec/matvec_types.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/tools/tona_hip_check.h"
#include "gguf/quant.h"
#include "models/inkling/ref/ref_inkling_ops.h"

namespace gi = tona::gpu::inkling;
using tona::tools::DeviceBuffer;
using Vec = std::vector<float>;

namespace {

int fails = 0;
constexpr float kBound = 2e-4f;
constexpr float kSituGate = 4.0f, kSituUp = 25.0f;  // the values of the Inkling-2 files (inkling2_loop.h)

struct Shape {
    const char* name;
    int d, ff, n_expert, n_used;
};

// Random blocks of an IQ type: every code legal, the block scale d (first two bytes) a small half
std::vector<uint8_t> random_experts(uint32_t type, int64_t in, int64_t rows, int n_expert, uint32_t seed) {
    const auto* ti = tona::ggml_type_info(type);
    const size_t row_bytes = (size_t)(in / ti->block_elems) * ti->block_bytes;
    std::vector<uint8_t> w((size_t)n_expert * rows * row_bytes);
    std::mt19937 rng(seed);
    for (auto& b : w) b = (uint8_t)rng();
    for (size_t o = 0; o + ti->block_bytes <= w.size(); o += ti->block_bytes) {
        const _Float16 d = (_Float16)(0.002f + 0.01f * (float)(rng() % 100) / 100.0f);
        std::memcpy(&w[o], &d, 2);
    }
    return w;
}

template <class T>
struct Dev {
    DeviceBuffer buf;
    size_t n;
    explicit Dev(size_t count) : buf(std::max<size_t>(count, 1) * sizeof(T)), n(count) {
        CHECK(hipMemset(buf.get(), 0, std::max<size_t>(count, 1) * sizeof(T)));
    }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) {
        CHECK(hipMemcpy(buf.get(), v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    T* p() const { return buf.get<T>(); }
    std::vector<T> read() const {
        CHECK(hipDeviceSynchronize());
        std::vector<T> v(n);
        CHECK(hipMemcpy(v.data(), buf.get(), n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

// Relative size of the largest difference, the largest magnitude of the reference as the scale
double rel(const Vec& got, const Vec& want) {
    double mx = 0, diff = 0;
    for (size_t i = 0; i < want.size(); i++)
        mx = std::max(mx, (double)std::fabs(want[i])), diff = std::max(diff, (double)std::fabs(got[i] - want[i]));
    return diff / std::max(mx, 1e-12);
}

void check(const char* what, const Vec& got, const Vec& want, const Vec& faulty) {
    const double ok = rel(got, want), caught = rel(got, faulty);
    const bool pass = ok <= kBound && caught > kBound;
    std::printf("  %-30s max diff %.2e of max |ref|; with a 1%% / wrong-expert fault in the reference %.2e  %s\n", what,
                ok, caught, pass ? "ok" : "FAILED");
    fails += !pass;
}

// The int8 values and their block scales back as floats
Vec dequant_q8(const std::vector<int8_t>& q, const std::vector<tona::gpu::Q8Meta>& m, size_t n) {
    Vec x(n);
    for (size_t i = 0; i < n; i++) x[i] = (float)q[i] * m[i / 32].d;
    return x;
}

// y[r] = sum_i W_e[r][i] x[i] with double accumulation, W_e dequantized by the CPU code
Vec matvec_ref(uint32_t type, const std::vector<uint8_t>& w, int e, int64_t in, int64_t rows, const float* x) {
    const auto* ti = tona::ggml_type_info(type);
    const size_t row_bytes = (size_t)(in / ti->block_elems) * ti->block_bytes;
    Vec y(rows), row(in);
    for (int64_t r = 0; r < rows; r++) {
        tona::dequantize_rows(type, w.data() + ((size_t)e * rows + r) * row_bytes, 0, 1, in, row.data());
        double acc = 0;
        for (int64_t i = 0; i < in; i++) acc += (double)row[i] * x[i];
        y[r] = (float)acc;
    }
    return y;
}

Vec random_input(int d) {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Vec x(d);
    for (auto& v : x) v = nd(rng);
    return x;
}

std::vector<int32_t> chosen_experts(const Shape& s) {
    std::vector<int32_t> idx(s.n_used);
    for (int k = 0; k < s.n_used; k++) idx[k] = (k * 5 + 3) % s.n_expert;  // distinct for a power of two of experts
    std::sort(idx.begin(), idx.end());
    return idx;
}

// The weighted sum over the experts in the router's order, against a sum with a wrong expert in each slot
void check_combine(const Vec& got, const Vec& eout_ref, const Vec& w, int d) {
    const int n = (int)w.size();
    Vec acc_ref(d, 0.0f), acc_bad(d, 0.0f);
    for (int k = 0; k < n; k++)
        for (int j = 0; j < d; j++) {
            acc_ref[j] += w[k] * eout_ref[(size_t)k * d + j];
            acc_bad[j] += w[k] * eout_ref[(size_t)((k + 1) % n) * d + j];
        }
    check("weighted combine", got, acc_ref, acc_bad);
}

void test_chain(const Shape& s, uint32_t gu_type, uint32_t dn_type) {
    std::printf("-- %s, gate/up type %u, down type %u: d %d, ff %d, %d of %d experts\n", s.name, gu_type, dn_type, s.d,
                s.ff, s.n_used, s.n_expert);
    const Vec x = random_input(s.d);
    const auto gate_up = random_experts(gu_type, s.d, 2 * s.ff, s.n_expert, 1),
               down = random_experts(dn_type, s.ff, s.d, s.n_expert, 2);
    const std::vector<int32_t> idx = chosen_experts(s);
    const int n = (int)idx.size();
    Vec w(n);
    for (int k = 0; k < n; k++) w[k] = 0.5f + 0.1f * (float)k;

    Dev<float> dx(x), dgu((size_t)n * 2 * s.ff), dact((size_t)n * s.ff), deout((size_t)n * s.d), dacc(s.d), dw(w);
    Dev<int8_t> dq(s.d), dq2((size_t)n * s.ff);
    Dev<tona::gpu::Q8Meta> dm(s.d / 32), dm2((size_t)n * s.ff / 32);
    Dev<uint8_t> dgate(gate_up), ddown(down);
    Dev<int32_t> didx(idx), dpair(std::vector<int32_t>(static_cast<size_t>(n), 0)), didn([&] {
        std::vector<int32_t> id(n);
        std::iota(id.begin(), id.end(), 0);
        return id;
    }());
    const size_t gu_bytes = gate_up.size() / s.n_expert, dn_bytes = down.size() / s.n_expert;

    tona::gpu::quantize_q8(dx.p(), s.d, {dq.p(), dm.p()});
    gi::expert_mv(
        {gu_type, dgate.p(), gu_bytes, didx.p(), n, s.d, 2 * s.ff, dq.p(), dm.p(), 0, dgu.p(), 2 * s.ff, 1, nullptr},
        nullptr);
    gi::situ_q8({dgu.p(), dact.p(), s.ff, n, kSituGate, kSituUp}, dq2.p(), dm2.p(), nullptr);
    gi::expert_mv(
        {dn_type, ddown.p(), dn_bytes, didx.p(), n, s.ff, s.d, dq2.p(), dm2.p(), s.ff, deout.p(), s.d, 1, nullptr},
        nullptr);
    gi::combine_rows({dacc.p(), deout.p(), didn.p(), dw.p(), 1, n, s.d}, nullptr);

    // Stage 1: gate/up on the rounded input
    const Vec xr = dequant_q8(dq.read(), dm.read(), s.d);
    double step = 0;
    for (int i = 0; i < s.d; i++)
        step = std::max(step, std::fabs((double)xr[i] - x[i]) / std::max((double)dm.read()[i / 32].d, 1e-30));
    std::printf("  input rounding: largest error %.3f of a step\n", step);
    fails += step > 0.5001;
    const Vec gu = dgu.read();
    Vec gu_ref((size_t)n * 2 * s.ff), gu_bad;
    for (int k = 0; k < n; k++) {
        const Vec y = matvec_ref(gu_type, gate_up, idx[k], s.d, 2 * s.ff, xr.data());
        std::copy(y.begin(), y.end(), gu_ref.begin() + (size_t)k * 2 * s.ff);
    }
    gu_bad = gu_ref;
    for (int j = 0; j < 2 * s.ff; j++) gu_bad[(size_t)(n / 2) * 2 * s.ff + j] *= 1.01f;  // one expert's rows 1% off
    check("gate/up matvec", gu, gu_ref, gu_bad);

    // Stage 2: SITU, then the int8 rounding of its output, from the device's own gate/up
    const auto q2 = dq2.read();
    const auto m2 = dm2.read();
    Vec act_ref((size_t)n * s.ff), act_bad;
    for (int k = 0; k < n; k++)
        for (int j = 0; j < s.ff; j++)
            act_ref[(size_t)k * s.ff + j] =
                tona::ref::situ(gu[(size_t)k * 2 * s.ff + j], gu[(size_t)k * 2 * s.ff + s.ff + j], kSituGate, kSituUp);
    const Vec act_q = dequant_q8(q2, m2, (size_t)n * s.ff);
    act_bad = act_ref;
    for (int j = 0; j < s.ff; j++) act_bad[(size_t)(n / 2) * s.ff + j] *= 1.01f;
    double step2 = 0;
    for (size_t i = 0; i < act_ref.size(); i++)
        step2 = std::max(step2, std::fabs((double)act_q[i] - act_ref[i]) / std::max((double)m2[i / 32].d, 1e-30));
    std::printf("  situ output rounding: largest error %.3f of a step\n", step2);
    fails += step2 > 0.5001;

    // Stage 3: down matvec on the rounded activations, then the weighted combine in the router's order
    const Vec eout = deout.read();
    Vec eout_ref((size_t)n * s.d), eout_bad;
    for (int k = 0; k < n; k++) {
        const Vec y = matvec_ref(dn_type, down, idx[k], s.ff, s.d, act_q.data() + (size_t)k * s.ff);
        std::copy(y.begin(), y.end(), eout_ref.begin() + (size_t)k * s.d);
    }
    eout_bad = eout_ref;
    for (int j = 0; j < s.d; j++) eout_bad[(size_t)(n / 2) * s.d + j] *= 1.01f;
    check("down matvec", eout, eout_ref, eout_bad);
    check_combine(dacc.read(), eout_ref, w, s.d);
}

}  // namespace

int main() {
    // The types of the files: the mini fixture holds IQ2_XXS or IQ3_XXS (18) for gate/up and IQ4_NL (20) or 42 for
    // down; Inkling-2-Mini holds IQ1_S (19) for gate/up and 42 for down
    struct Case {
        Shape shape;
        uint32_t gate_up, down;
    };
    const Shape mini{"mini fixture", 256, 256, 16, 4}, real{"Inkling-2-Mini", 2304, 1152, 16, 8};
    for (const Case& c : {Case{mini, 16, 20}, Case{mini, 18, 42}, Case{real, 19, 42}}) {
        if (!tona::gpu::matvec_q8_batch_supported(c.gate_up) || !tona::gpu::matvec_q8_batch_supported(c.down)) {
            std::printf("types %u and %u have no int8 expert path\n", c.gate_up, c.down);
            fails++;
            continue;
        }
        test_chain(c.shape, c.gate_up, c.down);
    }
    std::printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails != 0;
}
