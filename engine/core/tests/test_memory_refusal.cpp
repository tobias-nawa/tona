// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cstdio>
#include <string>

#include "core/memory/memory_refusal.h"

using tona::backend::memory_refusal_text;
using tona::backend::MemoryRefusal;

namespace {
int failures = 0;
void expect(bool ok, const char* what, const std::string& text) {
    if (!ok) std::fprintf(stderr, "FAIL %s: %s\n", what, text.c_str()), ++failures;
}
bool has(const std::string& s, const char* p) { return s.find(p) != std::string::npos; }
constexpr int64_t kGB = 1000000000;
}  // namespace

int main() {
    MemoryRefusal r;
    r.model = "Ministral 3";
    r.needed_bytes = 10 * kGB;
    r.reserve_bytes = kGB;
    r.total_bytes = 16 * kGB;
    r.free_bytes = 8 * kGB;

    r.held_by_others = 4 * kGB;
    std::string t = memory_refusal_text(r);
    expect(has(t, "Not enough") && has(t, "needs 10.0 GB") && has(t, "only 8.0 GB are free") && has(t, "4.0 GB") &&
               has(t, "Close programs") && has(t, "smaller model"),
           "others hold much", t);

    r.total_bytes = 8 * kGB;
    r.held_by_others = 0;
    t = memory_refusal_text(r);
    expect(has(t, "8.0 GB in total") && has(t, "Choose a smaller model") && !has(t, "Close programs"), "card too small",
           t);

    r.total_bytes = 16 * kGB;
    r.held_by_others = -1;
    t = memory_refusal_text(r);
    expect(!has(t, "used by other programs") && has(t, "Close programs") && has(t, "smaller model"), "unknown", t);

    for (const char* bad : {"HIP", "CUDA", "VRAM", "ROCm"}) expect(!has(t, bad), "jargon", t);
    return failures == 0 ? 0 : 1;
}
