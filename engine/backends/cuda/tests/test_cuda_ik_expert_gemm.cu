// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The grouped expert GEMMs of the MoE prefill (GroupedExperts) against a double-precision host computation, for every
// weight type of the grouped tensor-core kernels and both tile heights: gate/up with silu (and the single-matrix relu^2
// form), then the down matrix with the weighted fixed-point scatter. Also: the result of a token does not depend on the
// tile height or on the other experts of the pass (bit-identical between 32 and 64). Needs the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/gemm/grouped_experts.h"
#include "gguf/quant.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(11);

struct TypeInfo {
    uint32_t type;
    const char* name;
    int block_bytes;
    std::vector<int> half_offsets;
};

const TypeInfo kTypes[] = {
    {8, "Q8_0", 34, {0}},     {12, "Q4_K", 144, {0, 2}}, {13, "Q5_K", 176, {0, 2}}, {14, "Q6_K", 210, {208}},
    {16, "IQ2_XXS", 66, {0}}, {17, "IQ2_XS", 74, {0}},   {18, "IQ3_XXS", 98, {0}},  {19, "IQ1_S", 50, {0}},
    {20, "IQ4_NL", 18, {0}},  {21, "IQ3_S", 110, {0}},   {22, "IQ2_S", 82, {0}},    {23, "IQ4_XS", 136, {0}},
    {42, "Q2_0", 18, {0}},
};

std::vector<uint8_t> random_rows(const TypeInfo& ti, int64_t rows, int k) {
    const int64_t rb = tona::type_row_bytes(ti.type, k);
    std::vector<uint8_t> w((size_t)(rb * rows));
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> d(0.0002f, 0.002f);
    for (auto& v : w) v = (uint8_t)byte(rng);
    for (size_t b = 0; b * ti.block_bytes < w.size(); ++b)
        for (int off : ti.half_offsets) {
            const __half h = __float2half(d(rng));
            std::memcpy(&w[b * ti.block_bytes + off], &h, 2);
        }
    return w;
}

template <class T>
DevBuf upload(const std::vector<T>& v) {
    DevBuf b(std::max<size_t>(v.size() * sizeof(T), 4));
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return b;
}

constexpr int kExp = 4, kTok = 70, kUsed = 3, kD = 256, kEff = 256;

struct Case {
    std::vector<int> counts, offsets, idx;  // idx: token of each entry
    std::vector<float> w;
};

Case route() {
    Case c;
    std::vector<std::vector<int>> per(kExp);
    for (int t = 0; t < kTok; ++t)
        for (int j = 0; j < kUsed; ++j) per[(t + 2 * j + t / 7) % kExp].push_back(t);
    for (int e = 0; e < kExp; ++e) {
        c.offsets.push_back((int)c.idx.size());
        c.counts.push_back((int)per[e].size());
        for (int t : per[e]) c.idx.push_back(t), c.w.push_back(0.1f + 0.01f * (float)((t + e) % 9));
    }
    return c;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

struct HostWeights {
    std::vector<float> fg, fu, fd, xr;  // dequantised gate, up, down (rounded to F16 like the tile) and the activations
};

void host_reference(const HostWeights& h, const Case& c, bool gated, std::vector<double>& ref,
                    std::vector<double>& mag) {
    const auto &fg = h.fg, &fu = h.fu, &fd = h.fd, &xr = h.xr;
    // The same chain in double, the activations rounded to F16 like the device
    ref.assign((size_t)kTok * kD, 0), mag.assign((size_t)kTok * kD, 0);
    for (int e = 0; e < kExp; ++e)
        for (int m = 0; m < c.counts[e]; ++m) {
            const int ent = c.offsets[e] + m, t = c.idx[ent];
            std::vector<float> act(kEff);
            for (int j = 0; j < kEff; ++j) {
                double g = 0, u = 0;
                for (int i = 0; i < kD; ++i) {
                    const size_t o = ((size_t)e * kEff + j) * kD + i;
                    g += (double)fg[o] * xr[(size_t)t * kD + i], u += (double)fu[o] * xr[(size_t)t * kD + i];
                }
                act[j] = __half2float(__float2half(gated ? silu((float)g) * (float)u : (u > 0 ? (float)(u * u) : 0.f)));
            }
            for (int r = 0; r < kD; ++r) {
                double s = 0, ms = 0;
                for (int j = 0; j < kEff; ++j) {
                    const double v = (double)fd[((size_t)e * kD + r) * kEff + j] * act[j];
                    s += v, ms += std::fabs(v);
                }
                ref[(size_t)t * kD + r] += s * c.w[ent], mag[(size_t)t * kD + r] += ms * c.w[ent];
            }
        }
}

// Returns the result of the device in `out` ([token][kD], double) and the worst error against the host
bool run_case(const TypeInfo& ti, bool gated, int bm, std::vector<double>& out, double& worst) {
    rng.seed(11);  // the same weights and activations for every tile height
    const Case c = route();
    const auto wg = random_rows(ti, (int64_t)kExp * kEff, kD), wu = random_rows(ti, (int64_t)kExp * kEff, kD);
    const auto wd = random_rows(ti, (int64_t)kExp * kD, kEff);
    std::vector<float> fg((size_t)kExp * kEff * kD), fu(fg.size()), fd((size_t)kExp * kD * kEff);
    tona::dequantize_rows(ti.type, wg.data(), 0, kExp * kEff, kD, fg.data());
    tona::dequantize_rows(ti.type, wu.data(), 0, kExp * kEff, kD, fu.data());
    tona::dequantize_rows(ti.type, wd.data(), 0, kExp * kD, kEff, fd.data());
    // The tile decodes a weight to F16 in shared memory (scale * q + offset rounded once), so the host rounds the
    // dequantised weights the same way; against unrounded weights relu^2 of a Q5_K sum near zero shows 6e-3
    for (auto* f : {&fg, &fu, &fd})
        for (float& v : *f) v = __half2float(__float2half(v));
    std::vector<__half> xh((size_t)kTok * kD);
    std::vector<float> xr(xh.size());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < xh.size(); ++i) xh[i] = __float2half(nd(rng)), xr[i] = __half2float(xh[i]);

    DevBuf dg = upload(wg), du = upload(wu), dd = upload(wd), dx = upload(xh), di = upload(c.idx), dw = upload(c.w);
    DevBuf dacc((size_t)kTok * kD * 8);
    cuda_check(cudaMemset(dacc.raw(), 0, dacc.bytes()), "acc");
    GroupedExperts gx;
    gx.init(c.idx.size(), kEff, kExp);
    std::vector<std::pair<int, int>> experts;
    for (int e = 0; e < kExp; ++e) experts.emplace_back(e, e);
    const int64_t rg = tona::type_row_bytes(ti.type, kD), rd = tona::type_row_bytes(ti.type, kEff);
    const GxWeights gw{gated ? dg.as<uint8_t>() : nullptr,
                       du.as<uint8_t>(),
                       dd.as<uint8_t>(),
                       rg,
                       rg * kEff,
                       rd,
                       rd * kD,
                       ti.type,
                       ti.type};
    const GxCall call{gw,
                      {kD, kEff, kD},
                      dx.as<__half>(),
                      di.as<int32_t>(),
                      dw.as<float>(),
                      dacc.as<int64_t>(),
                      &experts,
                      &c.counts,
                      &c.offsets,
                      bm};
    if (!gx.run(call, nullptr)) return false;
    cuda_check(cudaDeviceSynchronize(), "gx");
    std::vector<int64_t> acc((size_t)kTok * kD);
    cuda_check(cudaMemcpy(acc.data(), dacc.raw(), acc.size() * 8, cudaMemcpyDeviceToHost), "dl");
    out.assign(acc.size(), 0);
    for (size_t i = 0; i < acc.size(); ++i) out[i] = (double)acc[i] * std::ldexp(1.0, -36);
    std::vector<double> ref, mag;
    host_reference({fg, fu, fd, xr}, c, gated, ref, mag);
    worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs(out[i] - ref[i]) / (mag[i] + 1e-30);
        worst =
            std::isfinite(e) && std::isfinite(mag[i]) ? std::max(worst, e) : 1.0;  // a non-finite value is a failure
    }
    return true;
}

// Mixed gate != up quant types (e.g. Kolibri 1.1 IQ1_S / IQ2_XXS / IQ2_XS layers): separate silu + mul_act path.
bool run_mixed_case(const TypeInfo& tg, const TypeInfo& tu, const TypeInfo& td, int bm, std::vector<double>& out,
                    double& worst) {
    rng.seed(17);
    const Case c = route();
    const auto wg = random_rows(tg, (int64_t)kExp * kEff, kD), wu = random_rows(tu, (int64_t)kExp * kEff, kD);
    const auto wd = random_rows(td, (int64_t)kExp * kD, kEff);
    std::vector<float> fg((size_t)kExp * kEff * kD), fu(fg.size()), fd((size_t)kExp * kD * kEff);
    tona::dequantize_rows(tg.type, wg.data(), 0, kExp * kEff, kD, fg.data());
    tona::dequantize_rows(tu.type, wu.data(), 0, kExp * kEff, kD, fu.data());
    tona::dequantize_rows(td.type, wd.data(), 0, kExp * kD, kEff, fd.data());
    for (auto* f : {&fg, &fu, &fd})
        for (float& v : *f) v = __half2float(__float2half(v));
    std::vector<__half> xh((size_t)kTok * kD);
    std::vector<float> xr(xh.size());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < xh.size(); ++i) xh[i] = __float2half(nd(rng)), xr[i] = __half2float(xh[i]);

    DevBuf dg = upload(wg), du = upload(wu), dd = upload(wd), dx = upload(xh), di = upload(c.idx), dw = upload(c.w);
    DevBuf dacc((size_t)kTok * kD * 8);
    cuda_check(cudaMemset(dacc.raw(), 0, dacc.bytes()), "acc");
    GroupedExperts gx;
    gx.init(c.idx.size(), kEff, kExp);
    std::vector<std::pair<int, int>> experts;
    for (int e = 0; e < kExp; ++e) experts.emplace_back(e, e);
    const int64_t rg = tona::type_row_bytes(tg.type, kD), ru = tona::type_row_bytes(tu.type, kD);
    const int64_t rd = tona::type_row_bytes(td.type, kEff);
    const GxWeights gw{dg.as<uint8_t>(), du.as<uint8_t>(), dd.as<uint8_t>(), rg, rg * kEff, rd,
                       rd * kD,          tg.type,          td.type,          ru, ru * kEff, tu.type};
    const GxCall call{gw,
                      {kD, kEff, kD},
                      dx.as<__half>(),
                      di.as<int32_t>(),
                      dw.as<float>(),
                      dacc.as<int64_t>(),
                      &experts,
                      &c.counts,
                      &c.offsets,
                      bm};
    if (!gx.run(call, nullptr)) return false;
    cuda_check(cudaDeviceSynchronize(), "gx mixed");
    std::vector<int64_t> acc((size_t)kTok * kD);
    cuda_check(cudaMemcpy(acc.data(), dacc.raw(), acc.size() * 8, cudaMemcpyDeviceToHost), "dl");
    out.assign(acc.size(), 0);
    for (size_t i = 0; i < acc.size(); ++i) out[i] = (double)acc[i] * std::ldexp(1.0, -36);
    std::vector<double> ref, mag;
    host_reference({fg, fu, fd, xr}, c, true, ref, mag);
    worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs(out[i] - ref[i]) / (mag[i] + 1e-30);
        worst = std::isfinite(e) && std::isfinite(mag[i]) ? std::max(worst, e) : 1.0;
    }
    return true;
}

}  // namespace

// --bench: the three kernels at the size of the Coder (2,560 wide, experts of 640, 256 experts, 2,048 tokens times 10
// experts), per type and tile height; TFLOPS counts the useful multiply-adds
void bench() {
    const int d = 2560, eff = 640, n_exp = 256, entries = 20480;
    std::vector<int> counts(n_exp, 0), offsets(n_exp);
    std::uniform_int_distribution<int> pick(0, n_exp - 1);
    for (int i = 0; i < entries; ++i) ++counts[pick(rng)];
    int off = 0;
    for (int e = 0; e < n_exp; ++e) offsets[e] = off, off += counts[e];
    std::vector<int32_t> idx(entries);
    for (int i = 0; i < entries; ++i) idx[i] = i % 2048;
    std::vector<float> wt(entries, 0.1f);
    std::vector<std::pair<int, int>> experts;
    for (int e = 0; e < n_exp; ++e) experts.emplace_back(e, e);
    for (const uint32_t t : {22u, 21u, 18u, 20u, 42u, 23u, 8u}) {
        for (const TypeInfo& ti : kTypes) {
            if (ti.type != t) continue;
            const int64_t rg = tona::type_row_bytes(t, d), rd = tona::type_row_bytes(t, eff);
            DevBuf dg((size_t)rg * eff * n_exp), du((size_t)rg * eff * n_exp), dd((size_t)rd * d * n_exp);
            cuda_check(cudaMemset(dg.raw(), 0x11, dg.bytes()), "w"),
                cuda_check(cudaMemset(du.raw(), 0x11, du.bytes()), "w");
            cuda_check(cudaMemset(dd.raw(), 0x11, dd.bytes()), "w");
            DevBuf dx((size_t)2048 * d * 2), di = upload(idx), dw = upload(wt), dacc((size_t)2048 * d * 8);
            cuda_check(cudaMemset(dx.raw(), 0, dx.bytes()), "x");
            GroupedExperts gx;
            gx.init(entries, eff, n_exp);
            for (const int bm : {32, 64}) {
                const GxWeights gw{
                    dg.as<uint8_t>(), du.as<uint8_t>(), dd.as<uint8_t>(), rg, rg * eff, rd, rd * d, t, t};
                const GxCall call{gw,
                                  {d, eff, d},
                                  dx.as<__half>(),
                                  di.as<int32_t>(),
                                  dw.as<float>(),
                                  dacc.as<int64_t>(),
                                  &experts,
                                  &counts,
                                  &offsets,
                                  bm};
                gx.run(call, nullptr);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0), cudaEventCreate(&e1);
                cudaEventRecord(e0);
                for (int r = 0; r < 10; ++r) gx.run(call, nullptr);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                std::printf("%s BM %d: %.3f ms per layer call (gate+up+silu+down), %.1f TFLOPS useful\n", ti.name, bm,
                            ms / 10, 3.0 * 2 * entries * eff * d / (ms / 10 * 1e9));
            }
        }
    }
}

const TypeInfo& find_type_info(uint32_t t) {
    for (const TypeInfo& ti : kTypes)
        if (ti.type == t) return ti;
    return kTypes[0];
}

int run_same_type_cases() {
    int fails = 0;
    for (const TypeInfo& ti : kTypes)
        for (const bool gated : {true, false}) {
            std::vector<double> o32, o64;
            double w32 = 0, w64 = 0;
            const bool ok = run_case(ti, gated, 32, o32, w32) && run_case(ti, gated, 64, o64, w64);
            const bool same = ok && o32 == o64;  // the tile height must not change a bit
            const bool pass = same && w32 < 4e-3 && w64 < 4e-3;
            std::printf("%s %s: worst error %.2e (BM 32) %.2e (BM 64), %s, %s\n", ti.name, gated ? "silu" : "relu2",
                        w32, w64, same ? "bit-identical" : "DIFFERENT", pass ? "ok" : "FAILED");
            fails += !pass;
        }
    return fails;
}

int run_mixed_type_cases() {
    int fails = 0;
    const std::tuple<uint32_t, uint32_t, uint32_t> mixed_cases[] = {{19u, 16u, 17u}, {16u, 19u, 16u}, {12u, 14u, 8u}};
    for (const auto& [tg, tu, td] : mixed_cases) {
        const TypeInfo &ig = find_type_info(tg), &iu = find_type_info(tu), &id = find_type_info(td);
        std::vector<double> o32, o64;
        double w32 = 0, w64 = 0;
        const bool ok = run_mixed_case(ig, iu, id, 32, o32, w32) && run_mixed_case(ig, iu, id, 64, o64, w64);
        const bool same = ok && o32 == o64;
        const bool pass = same && w32 < 4e-3 && w64 < 4e-3;
        std::printf("mixed %s/%s/%s: worst %.2e (BM 32) %.2e (BM 64), %s, %s\n", ig.name, iu.name, id.name, w32, w64,
                    same ? "bit-identical" : "DIFFERENT", pass ? "ok" : "FAILED");
        fails += !pass;
    }
    return fails;
}

int main(int argc, char** argv) {
    if (argc > 1) return bench(), 0;
    const int fails = run_same_type_cases() + run_mixed_type_cases();
    std::printf(fails ? "test_cuda_ik_expert_gemm: %d FAILED\n" : "test_cuda_ik_expert_gemm: ok\n", fails);
    return fails ? 1 : 0;
}
