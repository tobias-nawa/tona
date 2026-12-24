// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill attention kernels against each other (test_gpu_fattn --prefill-cmp and --prefill-bench): the wave kernel
// (gpu/fattn_wave.h) and the tile kernels must give the same bits for every group size and ragged token count; the
// bench times them in one process and reports the TFLOPS of the causal pairs against the WMMA peak. Included by
// test_gpu_fattn.hip after randoms, Dev and Shape; not a stand-alone header.
#pragma once

#include <cstring>
#include <string>

namespace {

using gpu::FattnPrefillKernel;

constexpr double WMMA_PEAK_TFLOPS = 93.0;  // measured f16 WMMA peak (docs/backends/hip-rx9060xt.md)

// Buffers of one prefill call
struct PrefillBuffers {
    Dev q, gate;
    DeviceBuffer o;
    gpu::FattnPrefillArgs a;
    PrefillBuffers(const Shape& s, const RandomCache& cache, int64_t pos0, int tokens)
        : q(randoms((size_t)tokens * s.os(), 31 + (uint32_t)tokens, 2.0f)),
          gate(randoms((size_t)tokens * s.os(), 32, 2.0f)),
          o((size_t)tokens * s.os() * 2),
          a{q.get<float>(),
            cache.get(),
            cache.row(),
            s.cfg.gate ? gate.get<float>() : nullptr,
            o.get<_Float16>(),
            pos0,
            tokens,
            s.nh,
            s.nkv,
            s.cfg.hd,
            1.0f / std::sqrt((float)s.cfg.hd)} {}
};

// Same bits from the wave kernel and both tile kernels. A difference names the kernels that differ from the first.
bool cmp_prefill(const Shape& s, const RandomCache& cache, int64_t pos0, int tokens) {
    PrefillBuffers b(s, cache, pos0, tokens);
    b.a.zero_masked_v = false;  // the tile kernels have no such step: compare the plain accumulation
    const size_t n = (size_t)tokens * s.os();
    std::vector<_Float16> ref;
    std::string differ;
    for (FattnPrefillKernel k :
         {FattnPrefillKernel::multi_tile, FattnPrefillKernel::single_tile, FattnPrefillKernel::wave}) {
        CHECK(hipMemset(b.o.get(), 0xff, n * 2));
        if (!gpu::launch_fattn_prefill(b.a, nullptr, k)) return false;
        CHECK(hipDeviceSynchronize());
        const auto got = download<_Float16>(b.o, n);
        if (ref.empty()) ref = got;
        if (std::memcmp(got.data(), ref.data(), n * 2) != 0)
            differ += k == FattnPrefillKernel::single_tile ? " single_tile" : " wave";
    }
    printf("prefill bits hd %3d nh %2d nkv %d pos0 %6lld x %4d tokens: wave = tiles: %s%s\n", s.cfg.hd, s.nh, s.nkv,
           (long long)pos0, tokens, differ.empty() ? "yes" : "NO, differ from multi_tile:", differ.c_str());
    return differ.empty();
}

// One pass over all tokens against two passes (the first n1 tokens, then the rest on the cache they filled): a token
// must get the same bits whatever the pass boundary is, for the kernel the engine uses (the wave kernel). With the
// masked V left as staged (zero_masked_v false) a difference is printed only: it shows whether the RDNA 3 effect is
// real.
bool cmp_split(const Shape& s, const RandomCache& cache, int64_t pos0, int tokens, int n1, bool zero_masked_v) {
    PrefillBuffers b(s, cache, pos0, tokens);
    b.a.zero_masked_v = zero_masked_v;
    const size_t n = (size_t)tokens * s.os(), n_first = (size_t)n1 * s.os();
    CHECK(hipMemset(b.o.get(), 0xff, n * 2));
    if (!gpu::launch_fattn_prefill(b.a, nullptr, FattnPrefillKernel::wave)) return false;
    CHECK(hipDeviceSynchronize());
    const auto whole = download<_Float16>(b.o, n);
    CHECK(hipMemset(b.o.get(), 0xff, n * 2));
    gpu::FattnPrefillArgs first = b.a, rest = b.a;
    first.n_tokens = n1;
    rest.q += n_first, rest.o += n_first, rest.pos0 += n1, rest.n_tokens = tokens - n1;
    if (rest.gate) rest.gate += n_first;
    if (!gpu::launch_fattn_prefill(first, nullptr, FattnPrefillKernel::wave) ||
        !gpu::launch_fattn_prefill(rest, nullptr, FattnPrefillKernel::wave))
        return false;
    CHECK(hipDeviceSynchronize());
    const auto split = download<_Float16>(b.o, n);
    const bool same = std::memcmp(whole.data(), split.data(), n * 2) == 0;
    printf(
        "prefill split hd %3d nh %2d nkv %d pos0 %6lld x %4d tokens in %d + %d, masked V %s: one pass = two passes: "
        "%s\n",
        s.cfg.hd, s.nh, s.nkv, (long long)pos0, tokens, n1, tokens - n1, zero_masked_v ? "zeroed" : "as staged",
        same ? "yes" : "NO");
    return same;
}

bool cmp_all() {
    bool ok = true;
    for (const auto& cfg : {kOrnith, kBolt})
        for (int nh : {2, 4, 8, 16, 32}) {
            const Shape s{cfg, nh, 2};
            RandomCache cache(12000, s.nkv, cfg.hd, 77);
            for (const auto& c :
                 {std::pair<int64_t, int>{0, 1}, {0, 75}, {100, 130}, {5000, 33}, {0, 1000}, {3000, 4097}})
                ok = cmp_prefill(s, cache, c.first, c.second) && ok;
        }
    for (const auto& cfg : {kOrnith, kBolt})
        for (int nh : {2, 16, 32}) {
            const Shape s{cfg, nh, 2};
            RandomCache cache(12000, s.nkv, cfg.hd, 77);
            for (const int n1 : {1, 7, 100, 1000})
                for (const bool zero : {false, true}) {
                    const bool same = cmp_split(s, cache, 3000, 1100, n1, zero);
                    ok = (same || !zero) && ok;  // only with the masked V zeroed the passes must agree
                }
        }
    printf(ok ? "prefill bits all equal\n" : "prefill bits DIFFER\n");
    return ok;
}

// Median milliseconds of `reps` launches of one kernel
double prefill_ms(PrefillBuffers& b, FattnPrefillKernel k, int reps) {
    hipEvent_t e0, e1;
    CHECK(hipEventCreate(&e0)), CHECK(hipEventCreate(&e1));
    std::vector<float> ms;
    for (int rep = 0; rep <= reps; rep++) {
        CHECK(hipEventRecord(e0));
        gpu::launch_fattn_prefill(b.a, nullptr, k);
        CHECK(hipEventRecord(e1)), CHECK(hipEventSynchronize(e1));
        float t = 0;
        CHECK(hipEventElapsedTime(&t, e0, e1));
        if (rep > 0) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

// The wave kernel with the masked V zeroed against as staged (RDNA 3 only; elsewhere both are the same code),
// alternating, until the 95 % interval of the time ratio is below 1 % of its mean (at least 5 and at most 30 rounds)
void bench_zero_masked(PrefillBuffers& b, const Shape& sh, int tokens) {
    std::vector<double> ratio;
    double mean = 0, half = 1;
    while (ratio.size() < 30 && (ratio.size() < 5 || half >= 0.01)) {
        b.a.zero_masked_v = false;
        const double plain = prefill_ms(b, FattnPrefillKernel::wave, 3);
        b.a.zero_masked_v = true;
        ratio.push_back(prefill_ms(b, FattnPrefillKernel::wave, 3) / plain);
        mean = 0;
        for (const double r : ratio) mean += r / ratio.size();
        double var = 0;
        for (const double r : ratio) var += (r - mean) * (r - mean) / std::max<size_t>(ratio.size() - 1, 1);
        half = 1.96 * std::sqrt(var / ratio.size()) / mean;
    }
    printf("prefill hd %3d nh %2d %6d tokens wave, masked V zeroed / as staged: time ratio %.4f +- %.4f (%zu rounds)\n",
           sh.cfg.hd, sh.nh, tokens, mean, half * mean, ratio.size());
}

int prefill_bench() {
    for (const auto& sh : {Shape{kOrnith, 16, 2}, Shape{kBolt, 32, 2}})
        for (int tokens : {2048, 16384, 32768}) {
            RandomCache cache(tokens + 64, sh.nkv, sh.cfg.hd, 97);
            PrefillBuffers b(sh, cache, 0, tokens);
            // QK^T and PV: 2 * hd flops each per (query head, key) pair, causal pairs only
            const double flop = 4.0 * sh.cfg.hd * sh.nh * ((double)tokens * (tokens + 1) / 2);
            for (const auto& [name, k] : {std::pair{"multi_tile", FattnPrefillKernel::multi_tile},
                                          std::pair{"wave", FattnPrefillKernel::wave}}) {
                const double ms = prefill_ms(b, k, 5);
                printf(
                    "prefill hd %3d nh %2d %6d tokens %-10s: %9.3f ms, %6.2f us per token, %5.2f TFLOPS (%4.1f %% of "
                    "peak)\n",
                    sh.cfg.hd, sh.nh, tokens, name, ms, 1000.0 * ms / tokens, flop / ms / 1e9,
                    100.0 * flop / ms / 1e9 / WMMA_PEAK_TFLOPS);
            }
            bench_zero_masked(b, sh, tokens);
        }
    return 0;
}

}  // namespace
