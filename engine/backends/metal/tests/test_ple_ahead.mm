// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// PleAhead (models/qwen4exp/ple_ahead.h): a finished copy of the same rows is taken and swaps the buffers; other rows,
// a copy ended early and too many rows are never taken, so the chunk copies its own rows; a stop leaves no thread.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/models/qwen4exp/ple_ahead.h"
#include "testing/test_guard.h"

static int g_fail = 0;
#define EXPECT(c)                                                                       \
    do {                                                                                \
        if (!(c)) {                                                                     \
            fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, __LINE__, #c); \
            g_fail++;                                                                   \
        }                                                                               \
    } while (0)

using tona::metal::Buf;
using tona::metal::Device;
using tona::metal::PleAhead;

namespace {

constexpr uint64_t kRow = 72;  // Qwen4's row: 128 values in IQ4_NL

const uint8_t* bytes(const Buf& b) { return static_cast<const uint8_t*>(b.b.contents) + b.off; }

std::vector<int32_t> some_rows(int n, int seed) {
    std::vector<int32_t> r(n);
    for (int i = 0; i < n; i++) r[i] = (int32_t)((i * 7919 + seed * 104729) % 4096);
    return r;
}

// The same rows: taken, the stage holds them in order, the old stage became the spare
void test_hit(Device& dev, const std::vector<uint8_t>& table) {
    PleAhead a(dev.floats(2048 * kRow / 4));
    Buf stage = dev.floats(2048 * kRow / 4);
    const id<MTLBuffer> old_stage = stage.b;
    const std::vector<int32_t> rows = some_rows(2048, 1);
    a.start(table.data(), kRow, rows);
    EXPECT(a.take(rows, stage));
    EXPECT(stage.b != old_stage);
    bool same = true;
    for (size_t i = 0; i < rows.size(); i++)
        same = same && std::memcmp(bytes(stage) + i * kRow, table.data() + (uint64_t)rows[i] * kRow, kRow) == 0;
    EXPECT(same);
    EXPECT(!a.take(rows, stage));  // taken once: a second look finds nothing
}

// Other rows (a retry, another slot), a copy that was stopped, more rows than the spare holds: not taken
void test_misses(Device& dev, const std::vector<uint8_t>& table) {
    PleAhead a(dev.floats(2048 * kRow / 4));
    Buf stage = dev.floats(2048 * kRow / 4);
    const id<MTLBuffer> old_stage = stage.b;
    a.start(table.data(), kRow, some_rows(2048, 1));
    EXPECT(!a.take(some_rows(2048, 2), stage));
    a.start(table.data(), kRow, some_rows(2048, 3));
    a.stop();
    EXPECT(!a.take(some_rows(2048, 3), stage));
    a.start(table.data(), kRow, some_rows(4096, 4));  // twice the spare: no copy at all
    EXPECT(!a.take(some_rows(4096, 4), stage));
    a.start(table.data(), kRow, {});
    EXPECT(!a.take({}, stage));
    EXPECT(stage.b == old_stage);  // no miss swapped
}

// A start while a copy runs ends that one first; the destructor waits for the thread
void test_restart(Device& dev, const std::vector<uint8_t>& table) {
    Buf stage = dev.floats(2048 * kRow / 4);
    {
        PleAhead a(dev.floats(2048 * kRow / 4));
        for (int k = 0; k < 8; k++) a.start(table.data(), kRow, some_rows(2048, k));
        EXPECT(a.take(some_rows(2048, 7), stage));
        a.start(table.data(), kRow, some_rows(2048, 9));
    }
    EXPECT(true);  // reached: the thread of the last start ended with the object
}

}  // namespace

static int test_main() {
    Device dev;
    std::vector<uint8_t> table(4096 * kRow);
    for (size_t i = 0; i < table.size(); i++) table[i] = (uint8_t)(i * 31 + i / kRow);
    test_hit(dev, table);
    test_misses(dev, table);
    test_restart(dev, table);
    if (g_fail != 0) {
        fprintf(stderr, "ple_ahead: %d failure(s)\n", g_fail);
        return 1;
    }
    printf("ple_ahead: ok\n");
    return 0;
}

int main() {
    return tona::test::guard("ple_ahead", [] { return test_main(); });
}
