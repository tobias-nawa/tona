// The small kernels of the Inkling forward pass (gpu/inkling/kernels.h) against the CPU oracle's primitives
// (cpu/ref_inkling_ops.h, cpu/ref_ops.h) on random data at the real shapes: RMS norm, L2 clip, depth attention,
// short convolution (static and with dynamic taps, over several steps), SITU, sigmoid router (with ties), soft cap and
// the relative-bias attention with sink (window ring and global, up to 3000 positions). Needs the GPU, no model.
// Bound (stated before the first run): max abs difference at most 2e-4 times the largest magnitude of the reference
// (float summation order only); the router must pick the same experts, with weights inside the same bound.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "cpu/ref_inkling_ops.h"
#include "cpu/ref_ops.h"
#include "gpu/inkling/kernels.h"
#include "tools/tona_hip_check.h"

namespace gi = tona::gpu::inkling;
using tona::tools::DeviceBuffer;
using Vec = std::vector<float>;

namespace {

int fails = 0;
std::mt19937 rng(7);

Vec random_vec(size_t n, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale);
    Vec v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

struct Dev {
    DeviceBuffer buf;
    size_t n;
    explicit Dev(const Vec& v) : buf(std::max<size_t>(v.size(), 1) * 4), n(v.size()) {
        CHECK(hipMemcpy(buf.get(), v.data(), n * 4, hipMemcpyHostToDevice));
    }
    explicit Dev(size_t count) : buf(count * 4), n(count) { CHECK(hipMemset(buf.get(), 0, count * 4)); }
    float* f() const { return buf.get<float>(); }
    Vec read() const {
        CHECK(hipDeviceSynchronize());
        Vec v(n);
        CHECK(hipMemcpy(v.data(), buf.get(), n * 4, hipMemcpyDeviceToHost));
        return v;
    }
};

void compare(const char* what, const Vec& got, const Vec& want) {
    float mx = 0, diff = 0;
    for (size_t i = 0; i < want.size(); i++) {
        mx = std::max(mx, std::fabs(want[i]));
        diff = std::max(diff, std::fabs(got[i] - want[i]));
    }
    const bool ok = diff <= 2e-4f * std::max(mx, 1e-3f);
    std::printf("%-34s max|ref| %.4g  max diff %.3g  %s\n", what, mx, diff, ok ? "ok" : "FAILED");
    if (!ok) fails++;
}

void test_norms() {
    const int d = 2304;
    const Vec x = random_vec(2 * d, 3.0f), w = random_vec(d);
    Dev dx(x), dw(w), out(2 * d);
    gi::rms_rows({dx.f(), dw.f(), out.f(), 2, d, 1e-6f}, nullptr);
    Vec want = x;
    for (int r = 0; r < 2; r++) tona::ref::rms_norm(&want[r * d], d, 1e-6f, w.data());
    compare("rms_rows (weight)", out.read(), want);

    Vec q = random_vec(24 * 128, 40.0f);
    const Vec scale = random_vec(24 * 128);
    Dev dq(q), ds(scale);
    gi::clip_rows({dq.f(), ds.f(), 24, 128, 22.627417f}, nullptr);
    for (int h = 0; h < 24; h++) tona::ref::clip_row(&q[h * 128], 128, &scale[h * 128], 22.627417f);
    compare("clip_rows (scale)", dq.read(), q);
}

void test_depth_mix() {
    const int d = 2304;
    for (int nb : {1, 3, 4}) {
        std::vector<Vec> blocks;
        for (int b = 0; b < nb; b++) blocks.push_back(random_vec(d, 2.0f));
        const Vec cur = random_vec(d, 2.0f), queries = random_vec(3 * d, 0.2f);
        Vec flat;
        for (const Vec& b : blocks) flat.insert(flat.end(), b.begin(), b.end());
        Dev db(flat), dc(cur), dq(queries), out(3 * d);
        gi::depth_mix({db.f(), dc.f(), dq.f(), out.f(), nb, 3, d}, nullptr);
        Vec want;
        for (const Vec& v : tona::ref::depth_mix(blocks, cur, queries, 3)) want.insert(want.end(), v.begin(), v.end());
        char name[48];
        std::snprintf(name, sizeof name, "depth_mix (%d blocks, 3 queries)", nb);
        compare(name, out.read(), want);
    }
}

void test_short_conv(bool dynamic) {
    const int ch = 1024, taps = 4, heads = 8;
    const Vec w = random_vec(ch * taps, 0.5f), dyn = random_vec(heads * taps, 0.5f);
    Vec hist_ref((taps - 1) * ch, 0.0f);
    Dev dw(w), ddyn(dyn), dhist((taps - 1) * ch), out(ch);
    Vec got_all, want_all;
    for (int step = 0; step < 6; step++) {
        const Vec x = random_vec(ch);
        Dev dx(x);
        gi::short_conv({dhist.f(), dx.f(), dw.f(), dynamic ? ddyn.f() : nullptr, out.f(), ch, taps, ch / heads},
                       nullptr);
        const Vec got = out.read();
        got_all.insert(got_all.end(), got.begin(), got.end());
        const Vec want = tona::ref::short_conv(hist_ref, taps, x, w.data(), dynamic ? dyn.data() : nullptr, heads);
        want_all.insert(want_all.end(), want.begin(), want.end());
    }
    compare(dynamic ? "short_conv (dynamic taps, 6 steps)" : "short_conv (6 steps)", got_all, want_all);
}

void test_situ_route_cap() {
    const int ff = 1152;
    const Vec gu = random_vec(2 * ff, 6.0f);
    Dev dgu(gu), act(ff);
    gi::situ(dgu.f(), act.f(), ff, 4.0f, 25.0f, nullptr);
    Vec want(ff);
    for (int j = 0; j < ff; j++) want[j] = tona::ref::situ(gu[j], gu[ff + j], 4.0f, 25.0f);
    compare("situ", act.read(), want);

    Vec logits = random_vec(128, 2.0f);
    for (auto& x : logits) x = std::round(x * 4.0f) / 4.0f;  // quantized: ties in the scores and keys
    const Vec bias = random_vec(128, 0.05f);
    Dev dl(logits), db(bias), dw(8);
    DeviceBuffer idx(8 * 4);
    gi::route({dl.f(), db.f(), idx.get<int32_t>(), dw.f(), 128, 8, 1e-20f, 8.0f}, nullptr);
    const tona::ref::Routing r = tona::ref::route_sigmoid_eps(logits, bias.data(), 8, 1e-20f, 8.0f);
    std::vector<int32_t> gi_idx(8);
    CHECK(hipMemcpy(gi_idx.data(), idx.get(), 32, hipMemcpyDeviceToHost));
    bool same = true;
    for (int i = 0; i < 8; i++) same &= gi_idx[i] == r.experts[i];
    std::printf("%-34s %s\n", "route (experts)", same ? "ok" : "FAILED");
    if (!same) fails++;
    compare("route (weights)", dw.read(), r.weights);

    Vec x = random_vec(100, 60.0f), expect(100);
    Dev dx(x);
    gi::softcap(dx.f(), 90, 100, 30.0f, nullptr);
    for (int i = 0; i < 100; i++) expect[i] = i >= 90 ? -INFINITY : 30.0f * std::tanh(x[i] / 30.0f);
    const Vec got = dx.read();
    bool cap_ok = true;
    for (int i = 0; i < 100; i++) cap_ok &= (i >= 90 ? got[i] == -INFINITY : std::fabs(got[i] - expect[i]) < 1e-4f);
    std::printf("%-34s %s\n", "softcap", cap_ok ? "ok" : "FAILED");
    if (!cap_ok) fails++;
}

// The cache of positions 0..pos; ring > 0: only the last ring positions are kept, at slot pos % ring
void test_attend(const char* name, int64_t pos, int64_t ring) {
    const int nh = 24, nkv = 8, hd = 128, rel = 16, extent = 1024, kv = nkv * hd;
    const Vec q = random_vec(nh * hd, 3.0f), r = random_vec(nh * rel, 2.0f), sink = random_vec(nh, 1.0f);
    const Vec rb = random_vec(extent * rel, 0.3f), K = random_vec((pos + 1) * kv), V = random_vec((pos + 1) * kv);
    const int64_t first = ring ? std::max<int64_t>(0, pos - ring + 1) : 0, n = pos - first + 1;
    Vec Kc, Vc;
    if (ring) {
        Kc.assign(ring * kv, 0.0f), Vc.assign(ring * kv, 0.0f);
        for (int64_t p = first; p <= pos; p++)
            std::copy_n(&K[p * kv], kv, &Kc[(p % ring) * kv]), std::copy_n(&V[p * kv], kv, &Vc[(p % ring) * kv]);
    } else {
        Kc = K, Vc = V;
    }
    Dev dq(q), dr(r), dsink(sink), drb(rb), dK(Kc), dV(Vc), scratch(nh * (n + 1)), out(nh * hd);
    gi::attend_rel({dq.f(), dr.f(), dsink.f(), drb.f(), dK.f(), dV.f(), scratch.f(), out.f(), nh, nkv, hd, rel, extent,
                    pos, first, ring},
                   nullptr);
    Vec bias(extent * nh);
    for (int dist = 0; dist < extent; dist++)
        for (int h = 0; h < nh; h++) {
            float acc = 0;
            for (int i = 0; i < rel; i++) acc += rb[dist * rel + i] * r[h * rel + i];
            bias[dist * nh + h] = acc;
        }
    const Vec want = tona::ref::attend_rel({nh, nkv, hd, extent, first, pos}, q.data(), K, V, bias.data(), sink.data());
    compare(name, out.read(), want);
}

}  // namespace

int main() {
    test_norms();
    test_depth_mix();
    test_short_conv(false);
    test_short_conv(true);
    test_situ_route_cap();
    test_attend("attend_rel (3 positions)", 2, 0);
    test_attend("attend_rel (window ring, pos 1500)", 1500, 1024);
    test_attend("attend_rel (window, pos 300)", 300, 1024);
    test_attend("attend_rel (global, pos 2999)", 2999, 0);
    std::printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails != 0;
}
