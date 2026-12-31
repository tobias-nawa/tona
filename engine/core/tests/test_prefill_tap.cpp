// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// PrefillTapRows: rows that arrive layer by layer and chunk by chunk leave as one record per token in position order,
// in the layout of a decode step's tap.
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/prefill_tap.h"

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAILED: %s\n", what), g_fail++;
}

constexpr int kLayers = 3, kD = 4, kTokens = 5;

// the value says the layer and the position
std::vector<float> rows(int layer, int pos0, int n) {
    std::vector<float> r((size_t)n * kD);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < kD; k++) r[(size_t)i * kD + k] = (float)(layer * 100 + (pos0 + i) * 10 + k);
    return r;
}

void test_chunks_join_by_position() {
    tona::backend::PrefillTapRows tap(kLayers, kD);
    for (int l = 0; l < kLayers; l++) {
        const auto a = rows(l, 0, 3), b = rows(l, 3, 2);
        tap.add(l, 0, 3, a.data());
        tap.add(l, 3, 2, b.data());
    }
    check(tap.tokens() == kTokens, "one entry per token");
    std::FILE* fp = std::tmpfile();
    check(fp != nullptr, "tmpfile");
    if (!fp) return;
    tap.write(fp);
    if (std::fseek(fp, 0, SEEK_SET) != 0) {
        check(false, "seek");
        std::fclose(fp);
        return;
    }
    bool read_ok = true;
    for (int p = 0; p < kTokens; p++) {
        int32_t h[4];
        errno = 0;
        if (std::fread(h, sizeof h, 1, fp) != 1) {
            check(false, "header");
            read_ok = false;
            break;
        }
        check(h[0] == kLayers && h[1] == kD && h[2] == 1 && h[3] == p, "header values");
        std::vector<float> s((size_t)kLayers * kD);
        errno = 0;
        if (std::fread(s.data(), sizeof(float), s.size(), fp) != s.size()) {
            check(false, "slots");
            read_ok = false;
            break;
        }
        for (int l = 0; l < kLayers; l++)
            for (int k = 0; k < kD; k++) check(s[(size_t)l * kD + k] == (float)(l * 100 + p * 10 + k), "row value");
    }
    if (read_ok) check(std::fgetc(fp) == EOF, "nothing after the last token");
    std::fclose(fp);
}

void test_partial_token() {
    // a token that did not go through the last layer (the tail of a prompt) has fewer slots
    tona::backend::PrefillTapRows part(kLayers, kD);
    const auto r0 = rows(0, 0, 1), r1 = rows(1, 0, 1);
    part.add(0, 7, 1, r0.data());
    part.add(1, 7, 1, r1.data());
    std::FILE* fp = std::tmpfile();
    check(fp != nullptr, "tmpfile");
    if (!fp) return;
    part.write(fp);
    if (std::fseek(fp, 0, SEEK_SET) != 0) {
        check(false, "seek");
        std::fclose(fp);
        return;
    }
    int32_t h[4];
    errno = 0;
    check(std::fread(h, sizeof h, 1, fp) == 1 && h[0] == 2 && h[3] == 7, "a token with two layers has two slots");
    std::fclose(fp);
    check(part.tokens() == 0, "write empties the tap");
}

void test_sink() {
    // the sink: off without a path, and with one it writes the records that the rows give
    tona::backend::PrefillTapSink off;
    off.open(kLayers, kD, nullptr);
    const auto z = rows(0, 0, 1);
    off.add(0, 0, 1, z.data());
    off.done();
    check(!off.on(), "no path: the sink is off");
    const char* tmpdir = std::getenv("TMPDIR");
    const std::string path = std::string(tmpdir ? tmpdir : ".") + "/prefill_tap_sink.bin";
    {
        tona::backend::PrefillTapSink sink;
        sink.open(kLayers, kD, path.c_str());
        check(sink.on(), "a path: the sink is on");
        for (int l = 0; l < kLayers; l++) {
            const auto a = rows(l, 0, 2);
            sink.add(l, 0, 2, a.data());
        }
        sink.done();
    }
    int32_t h[4];
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    check(fp && std::fread(h, sizeof h, 1, fp) == 1 && h[0] == kLayers && h[1] == kD && h[3] == 0, "sink record");
    if (fp) std::fclose(fp);
    std::remove(path.c_str());
}

}  // namespace

int main() {
    test_chunks_join_by_position();
    test_partial_token();
    test_sink();
    if (g_fail == 0) std::puts("test_prefill_tap: ok");
    return g_fail == 0 ? 0 : 1;
}
