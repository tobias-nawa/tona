// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// no_repeat_ngram_size against the banned sets of transformers' NoRepeatNGramLogitsProcessor (vocabulary of 6, random
// sequences, the whole sequence counts as input).
#include <algorithm>
#include <cstdio>
#include <vector>

#include "models/mineru/ngram_ban.h"

namespace {

using tona::mineru::NgramBan;

struct Case {
    int n;
    std::vector<int32_t> seq;
    std::vector<int32_t> banned;
};

// Generated with transformers 5.27.1: NoRepeatNGramLogitsProcessor(n)(input_ids, zeros) and the -inf positions.
const std::vector<Case>& cases() {
    static const std::vector<Case> k = {
        {1, {2}, {2}},
        {1, {1, 3}, {1, 3}},
        {1, {0, 0, 0, 2, 0, 1, 0, 0, 3, 3, 0, 1}, {0, 1, 2, 3}},
        {1, {0, 3, 0, 0, 1, 0, 3, 0, 1, 0, 1, 2, 3, 1, 0, 2, 1, 0, 1, 2, 0, 0, 0, 1, 3}, {0, 1, 2, 3}},
        {2, {3}, {}},
        {2, {2, 3}, {}},
        {2, {3, 2, 2}, {2}},
        {2, {1, 1, 1, 0, 2, 3, 2, 3, 2, 0, 0, 3}, {2}},
        {2, {1, 2, 1, 3, 3, 0, 0, 2, 2, 2, 3, 3, 0, 0, 2, 3, 0, 0, 2, 3, 2, 3, 2, 0, 3}, {0, 2, 3}},
        {3, {2, 1}, {}},
        {3, {0, 3, 0}, {}},
        {3, {1, 2, 1, 1}, {}},
        {3, {3, 3, 3, 0, 1, 3, 3, 2, 1, 3, 2, 3}, {}},
        {3, {2, 3, 1, 1, 0, 1, 1, 1, 1, 0, 3, 1, 2, 2, 0, 1, 3, 2, 2, 1, 0, 3, 3, 3, 3}, {3}},
        {4, {3, 0, 3}, {}},
        {4, {3, 0, 1, 0}, {}},
        {4, {1, 3, 1, 0, 2}, {}},
        {4, {0, 0, 0, 1, 0, 2, 0, 0, 1, 3, 1, 2}, {}},
        {4, {2, 2, 3, 0, 0, 3, 3, 3, 3, 2, 0, 1, 0, 2, 2, 3, 1, 0, 1, 2, 1, 0, 2, 0, 2}, {}},
        {5, {2, 1, 2, 1}, {}},
        {5, {2, 1, 1, 1, 3}, {}},
        {5, {1, 1, 3, 2, 0, 0}, {}},
        {5, {2, 3, 2, 1, 2, 3, 2, 2, 0, 1, 0, 1}, {}},
        {5, {3, 1, 2, 1, 3, 0, 3, 2, 0, 0, 3, 1, 3, 1, 3, 2, 0, 3, 3, 3, 0, 1, 1, 1, 0}, {}},
        {3, {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2}, {3}},
        {4, {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2}, {3}},
    };
    return k;
}

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

}  // namespace

int main() {
    for (size_t i = 0; i < cases().size(); ++i) {
        const Case& c = cases()[i];
        NgramBan ban(c.n);
        for (int32_t t : c.seq) ban.push(t);
        auto got = ban.banned();
        std::sort(got.begin(), got.end());
        got.erase(std::unique(got.begin(), got.end()), got.end());
        if (got != c.banned) {
            std::fprintf(stderr, "case %zu (n=%d, length %zu) differs from transformers\n", i, c.n, c.seq.size());
            ++g_failures;
        }
    }
    {
        NgramBan off(0);
        for (int32_t t : {1, 1, 1, 1}) off.push(t);
        check(off.banned().empty(), "n = 0 switches the ban off");
    }
    {
        // The prompt counts: an n-gram that sits in the prompt cannot be produced again by the answer.
        NgramBan ban(3);
        for (int32_t t : {7, 8, 9, 5, 7, 8}) ban.push(t);
        const auto b = ban.banned();
        check(b.size() == 1 && b[0] == 9, "a repeat of a prompt trigram is banned");
    }
    if (g_failures == 0) std::printf("mineru_ngram: ok\n");
    return g_failures == 0 ? 0 : 1;
}
