// The small kernels of the Inkling forward pass (runtime/inkling/kernels.h) against the CPU oracle's primitives
// (cpu/ref_inkling_ops.h, cpu/ref_ops.h) on random data at the real shapes: RMS norm, L2 clip, depth attention,
// short convolution (static and with dynamic taps, over several steps), SITU, sigmoid router (with ties), soft cap and
// the relative-bias attention with sink (window ring and global, up to 3000 positions). Needs the GPU, no model.
// Bound (stated before the first run): max abs difference at most 2e-4 times the largest magnitude of the reference
// (float summation order only); the router must pick the same experts, with weights inside the same bound.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/tools/tona_hip_check.h"
#include "models/inkling/ref/ref_inkling_ops.h"
#include "models/ref/ref_ops.h"

namespace gi = tona::gpu::inkling;
using tona::tools::DeviceBuffer;
using Vec = std::vector<float>;

namespace {

int fails = 0;

Vec random_vec(size_t n, float scale = 1.0f) {
    static std::mt19937 rng(7);  // a function-local static: the constructor runs after main starts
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

    // Three tokens of 24 heads: the scale repeats per token (period 24)
    Vec q = random_vec(3 * 24 * 128, 40.0f);
    const Vec scale = random_vec(24 * 128);
    Dev dq(q), ds(scale);
    gi::clip_rows({dq.f(), ds.f(), 3 * 24, 128, 22.627417f, 24}, nullptr);
    for (int h = 0; h < 3 * 24; h++) tona::ref::clip_row(&q[h * 128], 128, &scale[(h % 24) * 128], 22.627417f);
    compare("clip_rows (scale, 3 tokens)", dq.read(), q);
}

void test_depth_mix() {
    const int d = 2304, tokens = 3;
    const int64_t stride = 6 * d;  // room for 6 blocks per token, 1 to 4 used
    for (int nb : {1, 3, 4}) {
        std::vector<std::vector<Vec>> blocks(tokens);
        Vec flat(tokens * stride, 0.0f), cur_all;
        std::vector<Vec> curs;
        for (int t = 0; t < tokens; t++) {
            for (int b = 0; b < nb; b++) {
                blocks[t].push_back(random_vec(d, 2.0f));
                std::copy(blocks[t][b].begin(), blocks[t][b].end(), flat.begin() + t * stride + b * d);
            }
            curs.push_back(random_vec(d, 2.0f));
            cur_all.insert(cur_all.end(), curs[t].begin(), curs[t].end());
        }
        const Vec queries = random_vec(3 * d, 0.2f);
        Dev db(flat), dc(cur_all), dq(queries), out(tokens * 3 * d);
        gi::depth_mix({db.f(), dc.f(), dq.f(), out.f(), nb, 3, d, tokens, stride}, nullptr);
        Vec want;
        for (int t = 0; t < tokens; t++)
            for (const Vec& v : tona::ref::depth_mix(blocks[t], curs[t], queries, 3))
                want.insert(want.end(), v.begin(), v.end());
        char name[64];
        std::snprintf(name, sizeof name, "depth_mix (%d blocks, 3 queries, 3 tokens)", nb);
        compare(name, out.read(), want);
        // the batched kernel against the same oracle, then with the RMS norm folded in against a separate norm launch
        Dev outb(tokens * 3 * d), outn(tokens * 3 * d), w1(random_vec(d, 1.0f)), w2(random_vec(d, 1.0f)),
            w3(random_vec(d, 1.0f));
        gi::depth_mix_batched({db.f(), dc.f(), dq.f(), outb.f(), nb, 3, d, tokens, stride}, nullptr);
        std::snprintf(name, sizeof name, "depth_mix_batched (%d blocks)", nb);
        compare(name, outb.read(), want);
        gi::DepthMix fused{db.f(), dc.f(), dq.f(), outn.f(), nb, 3, d, tokens, stride};
        fused.norm[0] = w1.f(), fused.norm[1] = w2.f(), fused.norm[2] = w3.f(), fused.norm_eps = 1e-6f;
        gi::depth_mix_batched(fused, nullptr);
        Vec ref_norm = outb.read();
        Dev dn(ref_norm);
        const Dev* ws[3] = {&w1, &w2, &w3};
        for (int t = 0; t < tokens; t++)
            for (int q = 0; q < 3; q++)
                gi::rms_rows(
                    {dn.f() + (size_t)(t * 3 + q) * d, ws[q]->f(), dn.f() + (size_t)(t * 3 + q) * d, 1, d, 1e-6f},
                    nullptr);
        std::snprintf(name, sizeof name, "depth_mix_batched + norm (%d blocks)", nb);
        compare(name, outn.read(), dn.read());
    }
}

// calls: kernel calls of `per_call` tokens each, against the oracle's step by step
void test_short_conv(bool dynamic, int per_call) {
    const int ch = 1024, taps = 4, heads = 8, calls = 3;
    const Vec w = random_vec(ch * taps, 0.5f);
    Vec hist_ref((taps - 1) * ch, 0.0f);
    Dev dw(w), dhist((taps - 1) * ch), out(per_call * ch);
    Vec got_all, want_all;
    for (int call = 0; call < calls; call++) {
        const Vec x = random_vec(per_call * ch), dyn = random_vec(per_call * heads * taps, 0.5f);
        Dev dx(x), ddyn(dyn);
        gi::short_conv(
            {dhist.f(), dx.f(), dw.f(), dynamic ? ddyn.f() : nullptr, out.f(), ch, taps, ch / heads, per_call},
            nullptr);
        const Vec got = out.read();
        got_all.insert(got_all.end(), got.begin(), got.end());
        for (int t = 0; t < per_call; t++) {
            const Vec xt(x.begin() + t * ch, x.begin() + (t + 1) * ch);
            const Vec want =
                tona::ref::short_conv(hist_ref, taps, xt, w.data(), dynamic ? &dyn[t * heads * taps] : nullptr, heads);
            want_all.insert(want_all.end(), want.begin(), want.end());
        }
    }
    char name[64];
    std::snprintf(name, sizeof name, "short_conv (%s, %d tokens per call)", dynamic ? "dynamic taps" : "static",
                  per_call);
    compare(name, got_all, want_all);
}

void test_situ_route_cap() {
    const int ff = 1152, rows = 3;
    const Vec gu = random_vec(rows * 2 * ff, 6.0f);
    Dev dgu(gu), act(rows * ff);
    gi::situ({dgu.f(), act.f(), ff, rows, 4.0f, 25.0f}, nullptr);
    Vec want(rows * ff);
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < ff; j++)
            want[r * ff + j] = tona::ref::situ(gu[r * 2 * ff + j], gu[r * 2 * ff + ff + j], 4.0f, 25.0f);
    compare("situ (3 rows)", act.read(), want);

    const int tokens = 3;
    Vec logits = random_vec(tokens * 128, 2.0f);
    for (auto& x : logits) x = std::round(x * 4.0f) / 4.0f;  // quantized: ties in the scores and keys
    const Vec bias = random_vec(128, 0.05f);
    Dev dl(logits), db(bias), dw(tokens * 8);
    DeviceBuffer idx(tokens * 8 * 4);
    gi::route({dl.f(), db.f(), idx.get<int32_t>(), dw.f(), 128, 8, tokens, 1e-20f, 8.0f}, nullptr);
    std::vector<int32_t> gi_idx(tokens * 8);
    CHECK(hipMemcpy(gi_idx.data(), idx.get(), tokens * 32, hipMemcpyDeviceToHost));
    bool same = true;
    Vec want_w;
    for (int t = 0; t < tokens; t++) {
        const tona::ref::Routing r = tona::ref::route_sigmoid_eps(
            Vec(logits.begin() + t * 128, logits.begin() + (t + 1) * 128), bias.data(), 8, 1e-20f, 8.0f);
        for (int i = 0; i < 8; i++) same &= gi_idx[t * 8 + i] == r.experts[i];
        want_w.insert(want_w.end(), r.weights.begin(), r.weights.end());
    }
    std::printf("%-34s %s\n", "route (experts, 3 tokens)", same ? "ok" : "FAILED");
    if (!same) fails++;
    compare("route (weights)", dw.read(), want_w);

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

// small_gemm with F32 and BF16 weights, the concat of the controller input and the controller mix
void test_small_gemm(int in, int rows, int tokens, bool split) {
    const Vec w = random_vec((size_t)in * rows, 0.05f), x = random_vec((size_t)in * tokens);
    std::vector<uint16_t> bf(w.size());
    Vec w_bf(w.size());
    for (size_t i = 0; i < w.size(); i++) {
        bf[i] = (uint16_t)(std::bit_cast<uint32_t>(w[i]) >> 16);  // truncation: the reference uses the same weights
        w_bf[i] = std::bit_cast<float>((uint32_t)bf[i] << 16);
    }
    Dev dw(w), dx(x), y32(tokens * rows), y16(tokens * rows);
    DeviceBuffer dbf(bf.size() * 2);
    CHECK(hipMemcpy(dbf.get(), bf.data(), bf.size() * 2, hipMemcpyHostToDevice));
    Dev scratch((size_t)gi::kSplitK * tokens * rows);
    float* sc = split ? scratch.f() : nullptr;
    gi::small_gemm({dw.f(), 0, dx.f(), y32.f(), in, rows, tokens, in, rows, sc}, nullptr);
    gi::small_gemm({dbf.get(), 30, dx.f(), y16.f(), in, rows, tokens, in, rows, sc}, nullptr);
    Vec want32(tokens * rows), want16(tokens * rows);
    for (int t = 0; t < tokens; t++)
        for (int r = 0; r < rows; r++) {
            double a = 0, b = 0;
            for (int k = 0; k < in; k++)
                a += (double)x[t * in + k] * w[(size_t)r * in + k],
                    b += (double)x[t * in + k] * w_bf[(size_t)r * in + k];
            want32[t * rows + r] = (float)a, want16[t * rows + r] = (float)b;
        }
    char n32[64], n16[64];
    std::snprintf(n32, sizeof n32, "small_gemm F32 (%d x %d, %d tokens%s)", in, rows, tokens, split ? ", split" : "");
    std::snprintf(n16, sizeof n16, "small_gemm BF16 (%d x %d, %d tokens%s)", in, rows, tokens, split ? ", split" : "");
    compare(n32, y32.read(), want32);
    compare(n16, y16.read(), want16);
}

void test_small_ops() {
    test_small_gemm(4608, 64, 11, false);
    test_small_gemm(4608, 64, 128, true);
    test_small_gemm(4608, 64, 100, true);
    test_small_gemm(64, 2304, 100, false);
    test_small_gemm(2304, 24, 128, true);
    const int d = 2304, tk = 3;
    const Vec a = random_vec(tk * d), msgs = random_vec(tk * 4 * d);
    Dev da(a), dm(msgs), cat(tk * 2 * d);
    gi::concat_rows({da.f(), dm.f() + d, 4 * d, cat.f(), d, tk}, nullptr);  // the message of controller 1
    Vec want_cat;
    for (int t = 0; t < tk; t++) {
        want_cat.insert(want_cat.end(), a.begin() + t * d, a.begin() + (t + 1) * d);
        want_cat.insert(want_cat.end(), msgs.begin() + (t * 4 + 1) * d, msgs.begin() + (t * 4 + 2) * d);
    }
    compare("concat_rows", cat.read(), want_cat);

    const Vec gain = random_vec(tk * d), forget = random_vec(tk * d);
    Dev dg(gain), df(forget), mixed(tk * d);
    gi::controller_mix({da.f(), dm.f() + d, dg.f(), df.f(), mixed.f(), d, tk, 4 * d}, nullptr);
    Vec want_mix(tk * d);
    for (int t = 0; t < tk; t++)
        for (int i = 0; i < d; i++) {
            const int k = t * d + i;
            want_mix[k] = (a[k] - std::tanh(forget[k]) * a[k]) + std::tanh(gain[k]) * msgs[(t * 4 + 1) * d + i];
        }
    compare("controller_mix (3 tokens)", mixed.read(), want_mix);

    // combine_rows: 3 tokens, 8 rows each out of 24 rows, picked in a shuffled order
    const int pairs = 24, nu = 8;
    const Vec y = random_vec((size_t)pairs * d), wv = random_vec(pairs);
    std::vector<int32_t> pair(pairs);
    for (int i = 0; i < pairs; i++) pair[i] = (i * 7 + 3) % pairs;
    Dev dy(y), dwv(wv), acc(tk * d);
    DeviceBuffer dpair(pairs * 4);
    CHECK(hipMemcpy(dpair.get(), pair.data(), pairs * 4, hipMemcpyHostToDevice));
    gi::combine_rows({acc.f(), dy.f(), dpair.get<int32_t>(), dwv.f(), tk, nu, d}, nullptr);
    Vec want_acc(tk * d, 0.0f);
    for (int t = 0; t < tk; t++)
        for (int i = 0; i < nu; i++)
            for (int k = 0; k < d; k++)
                want_acc[t * d + k] += wv[pair[t * nu + i]] * y[(size_t)pair[t * nu + i] * d + k];
    compare("combine_rows", acc.read(), want_acc);

    Vec v = random_vec(3 * 1000);
    Dev dv(v);
    gi::tau_scale({dv.f(), 1000, 3, 9000, 0.1f, 8192.0f}, nullptr);
    for (int t = 0; t < 3; t++)
        for (int i = 0; i < 1000; i++)
            v[t * 1000 + i] *= 1.0f + 0.1f * std::log(std::max(1.0f, (float)(9000 + t + 1) / 8192.0f));
    compare("tau_scale", dv.read(), v);
}

// `tokens` queries at positions pos0 ..; the cache of positions 0..pos0+tokens-1 (ring > 0: kept at pos % ring)
void test_attend(const char* name, int64_t pos0, int tokens, int64_t window, int64_t ring) {
    const int nh = 24, nkv = 8, hd = 128, rel = 16, extent = 1024, kv = nkv * hd;
    const int64_t last = pos0 + tokens - 1;
    const Vec q = random_vec(tokens * nh * hd, 3.0f), r = random_vec(tokens * nh * rel, 2.0f);
    const Vec sink = random_vec(tokens * nh, 1.0f), rb = random_vec(extent * rel, 0.3f);
    Vec K = random_vec((last + 1) * kv), V = random_vec((last + 1) * kv);
    for (float& x : K) x = (float)(_Float16)x;
    for (float& x : V) x = (float)(_Float16)x;
    std::vector<_Float16> Kc, Vc;
    if (ring) {
        Kc.assign(ring * kv, (_Float16)0.0f), Vc.assign(ring * kv, (_Float16)0.0f);
        for (int64_t p = std::max<int64_t>(0, pos0 - window + 1); p <= last; p++)
            for (int i = 0; i < kv; i++)
                Kc[(p % ring) * kv + i] = (_Float16)K[p * kv + i], Vc[(p % ring) * kv + i] = (_Float16)V[p * kv + i];
    } else {
        Kc.resize(K.size()), Vc.resize(V.size());
        for (size_t i = 0; i < K.size(); i++) Kc[i] = (_Float16)K[i], Vc[i] = (_Float16)V[i];
    }
    DeviceBuffer dK(std::max<size_t>(Kc.size(), 1) * sizeof(_Float16));
    DeviceBuffer dV(std::max<size_t>(Vc.size(), 1) * sizeof(_Float16));
    CHECK(hipMemcpy(dK.get(), Kc.data(), Kc.size() * sizeof(_Float16), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dV.get(), Vc.data(), Vc.size() * sizeof(_Float16), hipMemcpyHostToDevice));
    Dev dq(q), dr(r), dsink(sink), drb(rb), out(tokens * nh * hd);
    Dev scratch((size_t)std::min(tokens, 8) * nh * gi::kAttnSplits * (hd + 2));
    gi::attend_rel({dq.f(), dr.f(), dsink.f(), drb.f(), dK.get<_Float16>(), dV.get<_Float16>(), out.f(), nh, nkv, hd,
                    rel, extent, tokens, pos0, window, ring, nullptr, tokens <= 8 ? scratch.f() : nullptr},
                   nullptr);
    Vec want;
    for (int t = 0; t < tokens; t++) {
        Vec bias(extent * nh);
        for (int dist = 0; dist < extent; dist++)
            for (int h = 0; h < nh; h++) {
                float acc = 0;
                for (int i = 0; i < rel; i++) acc += rb[dist * rel + i] * r[(t * nh + h) * rel + i];
                bias[dist * nh + h] = acc;
            }
        const int64_t pos = pos0 + t, first = window ? std::max<int64_t>(0, pos - window + 1) : 0;
        const Vec o =
            tona::ref::attend_rel({nh, nkv, hd, extent, first, pos}, &q[t * nh * hd], K, V, bias.data(), &sink[t * nh]);
        want.insert(want.end(), o.begin(), o.end());
    }
    compare(name, out.read(), want);
}

void test_route_group() {
    const int E = 128, nu = 8, T = 5;
    const Vec lg = random_vec((size_t)T * E, 3.0f), bias = random_vec(E, 0.5f);
    Dev dlg(lg), db(bias), idx_ref((size_t)T * nu), w_ref((size_t)T * nu), idx_fg((size_t)T * nu), w_fg((size_t)T * nu);
    Dev grp_ref((sizeof(gi::ExpertGroup) + 3) / 4), grp_fg((sizeof(gi::ExpertGroup) + 3) / 4);
    gi::route({dlg.f(), db.f(), idx_ref.buf.get<int32_t>(), w_ref.f(), E, nu, T, 1e-20f, 1.5f}, nullptr);
    gi::group_experts(idx_ref.buf.get<int32_t>(), T, nu, E, grp_ref.buf.get<gi::ExpertGroup>(), nullptr);
    gi::route_group({dlg.f(), db.f(), idx_fg.buf.get<int32_t>(), w_fg.f(), E, nu, T, 1e-20f, 1.5f},
                    grp_fg.buf.get<gi::ExpertGroup>(), nullptr);
    std::vector<int32_t> ir((size_t)T * nu), ifg((size_t)T * nu);
    CHECK(hipMemcpy(ir.data(), idx_ref.buf.get(), ir.size() * 4, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(ifg.data(), idx_fg.buf.get(), ifg.size() * 4, hipMemcpyDeviceToHost));
    gi::ExpertGroup gr{}, gfg{};
    CHECK(hipMemcpy(&gr, grp_ref.buf.get(), sizeof(gr), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(&gfg, grp_fg.buf.get(), sizeof(gfg), hipMemcpyDeviceToHost));
    const bool ok = (ir == ifg) && (gr.n_uniq == gfg.n_uniq);
    std::printf("%-34s %s\n", "route_group (5 tokens)", ok ? "ok" : "FAIL");
    if (!ok) fails++;
    compare("route_group weights", w_fg.read(), w_ref.read());
}

void test_attend_fused_gate() {
    const int nh = 6, nkv = 2, hd = 128, rel = 16, extent = 32, tokens = 4;
    const int64_t pos0 = 60, cells = pos0 + tokens, kv = nkv * hd;
    const Vec q = random_vec((size_t)tokens * nh * hd, 0.5f), r = random_vec((size_t)tokens * nh * rel, 0.5f);
    const Vec sink = random_vec((size_t)tokens * nh, 1.0f), rb = random_vec((size_t)extent * rel, 0.2f);
    const Vec K = random_vec((size_t)cells * kv, 0.5f), V = random_vec((size_t)cells * kv, 0.5f);
    const Vec gate = random_vec((size_t)tokens * nh * hd, 1.0f);
    Dev dq(q), dr(r), dsink(sink), drb(rb), dg(gate), out_ref((size_t)tokens * nh * hd),
        out_f((size_t)tokens * nh * hd);
    Dev dK((size_t)cells * kv / 2), dV((size_t)cells * kv / 2);
    Dev scratch((size_t)tokens * nh * gi::kAttnSplits * (hd + 2));
    Dev q8q((size_t)tokens * nh * hd / 4), q8m((size_t)tokens * nh * hd / 16);
    std::vector<_Float16> kh(K.size()), vh(V.size());
    for (size_t i = 0; i < K.size(); i++) kh[i] = (_Float16)K[i], vh[i] = (_Float16)V[i];
    CHECK(hipMemcpy(dK.buf.get(), kh.data(), kh.size() * 2, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dV.buf.get(), vh.data(), vh.size() * 2, hipMemcpyHostToDevice));
    gi::attend_rel({dq.f(), dr.f(), dsink.f(), drb.f(), dK.buf.get<_Float16>(), dV.buf.get<_Float16>(), out_ref.f(), nh,
                    nkv, hd, rel, extent, tokens, pos0, 0, 0, nullptr, scratch.f()},
                   nullptr);
    gi::mul_sigmoid(out_ref.f(), dg.f(), tokens * nh * hd, nullptr);
    gi::attend_rel({dq.f(),
                    dr.f(),
                    dsink.f(),
                    drb.f(),
                    dK.buf.get<_Float16>(),
                    dV.buf.get<_Float16>(),
                    out_f.f(),
                    nh,
                    nkv,
                    hd,
                    rel,
                    extent,
                    tokens,
                    pos0,
                    0,
                    0,
                    nullptr,
                    scratch.f(),
                    dg.f(),
                    q8q.buf.get<int8_t>(),
                    q8m.buf.get<tona::gpu::Q8Meta>()},
                   nullptr);
    compare("attend_rel fused gate+q8 (4 tok)", out_f.read(), out_ref.read());
}

}  // namespace

int main() {
    test_norms();
    test_depth_mix();
    test_short_conv(false, 1);
    test_short_conv(true, 1);
    test_short_conv(false, 5);
    test_short_conv(true, 5);
    test_situ_route_cap();
    test_route_group();
    test_small_ops();
    test_attend_fused_gate();
    test_attend("attend_rel (3 positions)", 2, 1, 0, 0);
    test_attend("attend_rel (window ring, pos 1500)", 1500, 1, 1024, 1280);
    test_attend("attend_rel (window, pos 300)", 300, 1, 1024, 1280);
    test_attend("attend_rel (global, pos 2999)", 2999, 1, 0, 0);
    test_attend("attend_rel (global, 7 tokens, 2500)", 2500, 7, 0, 0);
    test_attend("attend_rel (ring, 40 tokens, 1300)", 1300, 40, 1024, 1280);
    test_attend("attend_rel (ring, 40 tokens, 100)", 100, 40, 1024, 1280);
    test_attend("attend_rel (global, 100 tokens, 3000)", 3000, 100, 0, 0);
    test_attend("attend_rel (ring, 100 tokens, 2000)", 2000, 100, 1024, 1280);
    test_attend("attend_rel (global, 13 tokens, 0)", 0, 13, 0, 0);
    std::printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails != 0;
}
