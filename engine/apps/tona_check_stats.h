// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Statistics of tona-check: quantiles and the block bootstrap of the prefill nll difference.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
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
// tokens (the last one may be shorter) are resampled, 4,000 draws with a fixed seed. The same statistic as boot() in
// scripts/nll-compare.py (blocks, draws and the percentile ranks are the same; the random generators differ, so the
// two intervals agree to the bootstrap's own noise, not digit for digit)
inline std::pair<double, double> block_interval(const std::vector<double>& d) {
    constexpr size_t kBlock = 64, kDraws = 4000;
    const size_t nb = std::max<size_t>(1, (d.size() + kBlock - 1) / kBlock);
    std::vector<double> sums(nb, 0.0), sizes(nb, 0.0);
    for (size_t i = 0; i < d.size(); i++) sums[i / kBlock] += d[i], sizes[i / kBlock] += 1;
    std::mt19937 rng(1);
    std::vector<double> means;
    for (size_t r = 0; r < kDraws; r++) {
        double total = 0, n = 0;
        for (size_t b = 0; b < nb; b++) {
            const size_t pick = rng() % nb;
            total += sums[pick], n += sizes[pick];
        }
        means.push_back(total / n);
    }
    std::sort(means.begin(), means.end());
    return {means[(size_t)(0.025 * kDraws)], means[(size_t)(0.975 * kDraws)]};
}

// The bootstrap resamples whole blocks, so its 2.5% and 97.5% ranks mean something only with enough of them: the
// outermost resampled mean needs about 1 / (2 * 0.025) = 20 blocks to be told from the next one
inline size_t block_count(size_t tokens) { return std::max<size_t>(1, (tokens + 63) / 64); }
inline constexpr size_t kMinBlocks = 20;

// "95% interval over N blocks of 64 tokens [lo, hi]"; with strict and fewer than kMinBlocks blocks no interval is given
inline std::string interval_text(const std::vector<double>& d, bool strict = false) {
    char buf[160];
    const size_t nb = block_count(d.size());
    if (strict && nb < kMinBlocks) {
        std::snprintf(buf, sizeof buf, "no interval: %zu blocks of 64 tokens, too few (at least %zu needed)", nb,
                      kMinBlocks);
        return buf;
    }
    const auto [lo, hi] = block_interval(d);
    std::snprintf(buf, sizeof buf, "95%% interval over %zu blocks of 64 tokens [%+.5f, %+.5f]", nb, lo, hi);
    return buf;
}

// The prompt argument "@FILE" reads the text from FILE: a command-line argument is limited to 128 KiB, about 35,000
// tokens of code, and the long-context checks need 60,000 to 100,000
inline std::string read_prompt_arg(const std::string& arg) {
    if (arg.empty() || arg[0] != '@') return arg;
    std::ifstream f(arg.substr(1), std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + arg.substr(1));
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// TONA_CHECK_NLL=FILE: one line "pos nll" per prefilled position, the input of scripts/nll-pair.py, so two settings of
// the same backend (for example TONA_KV_FORMAT=f16 and int8) compare on the same text
inline void dump_nll(const std::vector<float>& nll, int n, const char* variable = "TONA_CHECK_NLL") {
    const char* path = std::getenv(variable);
    if (!path) return;
    std::FILE* f = std::fopen(path, "w");
    if (!f) throw std::runtime_error(std::string("cannot write ") + path);
    for (int i = 0; i + 1 < n; i++) std::fprintf(f, "%d %.6f\n", i, nll[(size_t)i]);
    std::fclose(f);
}

// Card minus oracle -log p of the prompt tokens, step by step; `ref` is NaN where the oracle did not run
inline void report_card_vs_oracle(const std::vector<double>& card, const std::vector<double>& ref) {
    std::vector<double> d;
    double mean_ref = 0;
    for (size_t i = 0; i < card.size() && i < ref.size(); i++) {
        if (std::isnan(ref[i])) continue;
        d.push_back(card[i] - ref[i]), mean_ref += ref[i];
    }
    if (d.empty()) return;
    std::fprintf(stderr, "Card minus oracle nll: mean %+.5f, %s, %zu tokens, mean nll of the oracle %.5f\n",
                 std::accumulate(d.begin(), d.end(), 0.0) / (double)d.size(), interval_text(d, true).c_str(), d.size(),
                 mean_ref / (double)d.size());
}

}  // namespace tona::check
