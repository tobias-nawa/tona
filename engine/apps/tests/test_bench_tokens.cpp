// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona-bench's tokens: the prompt and the decode picks stay inside the tokenizer's tokens when the LM head has padding
// rows (Inkling 2 Mini: 201,024 rows, 200,058 tokens), and stay as before when both are equal.
#include <cstdio>
#include <vector>

#include "apps/bench_tokens.h"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL: %s\n", what), failures++;
}

void test_padded_head() {
    const tona::bench::Vocab v = tona::bench::vocab_of(201024, 200058);
    check(v.row == 201024 && v.tokens == 200058, "a padded head: rows stay the stride, tokens the tokenizer's");
    bool inside = true;
    for (int32_t t : tona::bench::prompt(70000, v)) inside = inside && t >= 0 && (size_t)t < v.tokens;
    check(inside, "a padded head: every prompt id is a token");
    std::vector<float> row(v.row, 0.f);
    row[100] = 1.f, row[200500] = 5.f;  // the padding row is the largest: it must not be picked
    check(tona::bench::pick(row.data(), v) == 100, "a padded head: the pick skips the padding rows");
}

void test_equal_head() {
    const tona::bench::Vocab v = tona::bench::vocab_of(248320, 248320);
    const std::vector<int32_t> p = tona::bench::prompt(4096, v);
    bool same = true;  // the spread tona-bench used before, so earlier bench numbers stay comparable
    for (int i = 0; i < 4096; i++) same = same && p[i] == (int32_t)((uint64_t)(i + 1) * 2654435761u % 248320);
    check(same, "equal head and tokenizer: the prompt as before");
    std::vector<float> row(v.row, 0.f);
    row[248319] = 1.f;
    check(tona::bench::pick(row.data(), v) == 248319, "equal head and tokenizer: the last row is a token");
    check(tona::bench::vocab_of(1000, 2000).tokens == 1000, "more tokens than rows: ids stay rows");
}

}  // namespace

int main() {
    test_padded_head();
    test_equal_head();
    if (failures == 0) std::printf("bench_tokens: ok\n");
    return failures == 0 ? 0 : 1;
}
