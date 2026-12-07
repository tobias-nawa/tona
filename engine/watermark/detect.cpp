// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "watermark/detect.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <unordered_set>

#include "gguf/tokenizer.h"

namespace tona::watermark {

double binomial_tail(uint64_t n, uint64_t hits) {
    if (hits == 0) return 1;
    if (hits > n) return 0;
    // Below the mean the tail is above one half: P(X >= k) = 1 - P(X >= n - k + 1) by symmetry
    if (2 * hits < n) return 1 - binomial_tail(n, n - hits + 1);
    const double dn = (double)n, ln2 = std::log(2.0);
    // Term at k = hits, then each next term from the one before: t(k+1) = t(k) * (n - k) / (k + 1)
    double t =
        std::exp(std::lgamma(dn + 1) - std::lgamma((double)hits + 1) - std::lgamma(dn - (double)hits + 1) - dn * ln2);
    double sum = 0;
    for (uint64_t k = hits; k <= n && t > 0; k++) {
        sum += t;
        if (t < sum * 1e-18) break;
        t *= (dn - (double)k) / ((double)k + 1);
    }
    return std::min(1.0, sum);
}

Result detect(const std::vector<int32_t>& ids, const GateTables& tables) {
    Result r;
    r.tokens = ids.size();
    Cursor c;
    std::unordered_set<uint64_t> seen;
    for (const int32_t id : ids) {
        if (c.active() && seen.insert(c.ctx()).second) {
            r.scored++;
            r.hits += (uint64_t)std::popcount(layer_bits(c.ctx(), id));
        }
        c.advance(tables, id);
    }
    if (r.scored) {
        const uint64_t n = r.scored * kLayers;
        r.mean = (double)r.hits / (double)n;
        r.p_value = binomial_tail(n, r.hits);
    }
    return r;
}

Verdict verdict(const Result& r, int tests) {
    if (r.scored < kMinScored) return Verdict::too_short;
    return r.p_value * (double)std::max(1, tests) <= kAlpha ? Verdict::marked : Verdict::none;
}

std::string verdict_text(Verdict v) {
    switch (v) {
        case Verdict::marked:
            return "likely marked by Tona";
        case Verdict::none:
            return "no mark found";
        case Verdict::too_short:
            return "too short to tell";
    }
    return "";
}

GateTables gate_tables(const Tokenizer& tok) {
    GateTables t;
    t.think_open = tok.find("<think>"), t.think_end = tok.find("</think>");
    t.call_open = tok.find("<tool_call>"), t.call_end = tok.find("</tool_call>");
    for (int32_t id = 0; id < tok.n_vocab(); id++)
        if (std::string piece = tok.decode(id, false); piece.contains('`')) t.tick_pieces.emplace(id, std::move(piece));
    return t;
}

}  // namespace tona::watermark
