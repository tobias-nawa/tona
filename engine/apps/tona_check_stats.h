// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Statistics of tona-check: quantiles and the block bootstrap of the prefill nll difference.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tona::check {

// The q-quantile (0 to 1) of the values, by sorting a copy
inline double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[(size_t)(q * (double)(v.size() - 1))];
}

// 95% interval of the mean of `d` by a block bootstrap: neighboring tokens are not independent, so whole blocks of 64
// tokens are resampled (the method of research/measurements/2026-12-05-hip-prefill-all-models-9060xt.md); 1,000
// resamples with a fixed seed
inline std::pair<double, double> block_interval(const std::vector<double>& d) {
    constexpr size_t kBlock = 64, kResamples = 1000;
    const size_t nb = std::max<size_t>(1, d.size() / kBlock);
    std::vector<double> sums(nb, 0.0);
    for (size_t i = 0; i < nb * kBlock && i < d.size(); i++) sums[i / kBlock] += d[i];
    std::mt19937 rng(1);
    std::vector<double> means;
    for (size_t r = 0; r < kResamples; r++) {
        double t = 0;
        for (size_t b = 0; b < nb; b++) t += sums[rng() % nb];
        means.push_back(t / (double)(nb * kBlock));
    }
    return {quantile(means, 0.025), quantile(means, 0.975)};
}

// TONA_CHECK_NLL=FILE: one line "pos nll" per prefilled position, the input of scripts/nll-pair.py, so two settings of
// the same backend (for example TONA_INKLING_KV=f16 and int8) compare on the same text
inline void dump_nll(const std::vector<float>& nll, int n, const char* variable = "TONA_CHECK_NLL") {
    const char* path = std::getenv(variable);
    if (!path) return;
    std::FILE* f = std::fopen(path, "w");
    if (!f) throw std::runtime_error(std::string("cannot write ") + path);
    for (int i = 0; i + 1 < n; i++) std::fprintf(f, "%d %.6f\n", i, nll[(size_t)i]);
    std::fclose(f);
}

}  // namespace tona::check
