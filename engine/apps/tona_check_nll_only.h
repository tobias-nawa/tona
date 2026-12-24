// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona-check with TONA_CHECK_NLL_ONLY=SEG: the -log p of every prompt token from the backend's own chunked prefill,
// written to TONA_CHECK_NLL as it goes. No oracle, no width-1 decode run, no logits kept on the host: a 96K-token text
// costs one prefill per setting, and a stopped run keeps the segments done.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/backend.h"

namespace tona::check {

// The width-1 run keeps one row of logits per prompt token on the host: refuse a text whose rows need more than half
// of the free RAM (Linux; elsewhere the size is not known and nothing is refused)
inline void require_host_logits_fit(size_t tokens, size_t vocab) {
    std::ifstream in("/proc/meminfo");
    std::string key, unit;
    double kib = 0;
    while (in >> key >> kib >> unit)
        if (key == "MemAvailable:") break;
    const double need = (double)tokens * (double)vocab * sizeof(float), have = kib * 1024;
    if (key == "MemAvailable:" && need > have / 2)
        throw std::runtime_error("the logits of " + std::to_string(tokens) + " prompt tokens need " +
                                 std::to_string((int64_t)(need / 1e9)) + " GB of the " +
                                 std::to_string((int64_t)(have / 1e9)) +
                                 " GB free; use TONA_CHECK_NLL_ONLY=SEG for long texts");
}

// Segments of `seg` tokens go through prefill(); the last token of a segment has no target inside it, so one position
// per segment is not scored (the same positions in every run of the same text and segment size).
inline int run_nll_only(backend::Backend& be, const std::vector<int32_t>& ids, int64_t seg) {
    const char* path = std::getenv("TONA_CHECK_NLL");
    if (!path) throw std::invalid_argument("TONA_CHECK_NLL_ONLY needs TONA_CHECK_NLL=FILE");
    std::FILE* f = std::fopen(path, "w");
    if (!f) throw std::runtime_error(std::string("cannot write ") + path);
    be.use_slot(0);
    be.reset();
    const int n = (int)ids.size();
    std::vector<float> nll;
    double sum = 0;
    int scored = 0;
    for (int at = 0; at < n; at += (int)seg) {
        const int c = (int)std::min<int64_t>(seg, n - at);
        be.prefill(ids.data() + at, c, &nll);
        for (int i = 0; i + 1 < c; i++) std::fprintf(f, "%d %.6f\n", at + i, nll[(size_t)i]), sum += nll[(size_t)i];
        scored += std::max(0, c - 1);
        std::fflush(f);
        std::fprintf(stderr, "nll-only: %d of %d tokens, mean %.5f\n", at + c, n, sum / std::max(1, scored));
    }
    std::fclose(f);
    return 0;
}

}  // namespace tona::check
