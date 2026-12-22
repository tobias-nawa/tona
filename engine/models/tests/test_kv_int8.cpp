// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// models/kv_int8.h: the row layout, the rounding (write and read are the same functions), the sizes of Inkling 2 Mini
// and the format tag that keeps an F16 state from being read as int8.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "models/kv_int8.h"
#include "models/kv_probe.h"
#include "testing/test_support.h"

namespace {

using namespace tona::kv8;

constexpr int kNkv = 8, kHd = 128;  // Inkling 2 Mini

std::vector<float> ramp(int n, float amp, uint32_t seed) {
    std::vector<float> x((size_t)n);
    uint32_t s = seed;
    for (auto& v : x) {
        s = s * 1664525u + 1013904223u;
        v = amp * ((float)(s >> 8) / 16777216.0f - 0.5f) * 2.0f;
    }
    return x;
}

void test_row_sizes() {
    // 8 heads x (K + V) x 128 int8 = 2048 B, plus 8 x 2 x 4 f32 scales = 256 B
    EXPECT(row_bytes(kNkv, kHd) == 2304);
    EXPECT(f16_row_bytes(kNkv, kHd) == 4096);
    // The 6 global visits of Inkling 2 Mini: 24,576 B in F16, 13,824 B in int8, 1.125 bytes per value
    EXPECT(6 * f16_row_bytes(kNkv, kHd) == 24576);
    EXPECT(6 * row_bytes(kNkv, kHd) == 13824);
    EXPECT(row_bytes(kNkv, kHd) * 8 == (int64_t)kNkv * 2 * kHd * 9);
    // Offsets: heads do not overlap and the scales sit behind all vectors
    EXPECT(vec_offset(kHd, 0, true) == 128 && vec_offset(kHd, 1, false) == 256);
    EXPECT(scale_offset(kNkv, kHd, 0, false) == 2048);
    EXPECT(scale_offset(kNkv, kHd, 0, true) == 2048 + 16);
    EXPECT(scale_offset(kNkv, kHd, 7, true) + 16 == row_bytes(kNkv, kHd));
}

void test_rounding() {
    EXPECT(scale_of(0.0f) == 1.0f);
    EXPECT(scale_of(127.0f) == 1.0f);
    // Ties go to the even integer, as the device's __float2int_rn
    EXPECT(quantize(0.5f, 1.0f) == 0 && quantize(1.5f, 1.0f) == 2 && quantize(2.5f, 1.0f) == 2);
    EXPECT(quantize(-2.5f, 1.0f) == -2 && quantize(-0.5f, 1.0f) == 0);
    // The largest value of a group lands on +-127
    float g[32] = {};
    g[3] = -3.5f, g[9] = 1.0f;
    int8_t q[32];
    float sc[1];
    quantize_vec(g, 32, q, sc);
    EXPECT(q[3] == -127 && sc[0] == 3.5f / 127.0f);
    EXPECT(dequantize(q[3], sc[0]) == -127.0f * sc[0]);
}

void test_round_trip_error_bound() {
    // The error of every value is at most half a step of its group: scale / 2, i.e. max|x| / 254
    const auto x = ramp(kNkv * kHd, 3.0f, 7);
    auto y = x;
    round_trip(y.data(), kNkv, kHd);
    for (int i = 0; i < kNkv; i++)
        for (int gi = 0; gi < kHd / kGroup; gi++) {
            float m = 0.0f;
            for (int j = 0; j < kGroup; j++) m = std::fmax(m, std::fabs(x[(size_t)i * kHd + (size_t)gi * kGroup + j]));
            for (int j = 0; j < kGroup; j++) {
                const size_t at = (size_t)i * kHd + (size_t)gi * kGroup + j;
                EXPECT(std::fabs(x[at] - y[at]) <= scale_of(m) * 0.5f * 1.0001f);
            }
        }
    // Rounding twice changes nothing: a stored value is a fixed point
    auto z = y;
    round_trip(z.data(), kNkv, kHd);
    EXPECT(std::memcmp(y.data(), z.data(), y.size() * sizeof(float)) == 0);
}

// The 4-bit probe: 15 levels per group (-7..7), the 127-level call equals round_trip, a stored value is a fixed point
void test_probe_rounding() {
    const auto x = ramp(kNkv * kHd, 3.0f, 11);
    auto a = x, b = x, c = x;
    round_trip(a.data(), kNkv, kHd);
    round_trip_levels(b.data(), kNkv, kHd, kLevels);
    EXPECT(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    round_trip_levels(c.data(), kNkv, kHd, kProbeLowLevels);
    for (int i = 0; i < kNkv; i++)
        for (int gi = 0; gi < kHd / kGroup; gi++) {
            float m = 0.0f;
            int steps = 0;
            for (int j = 0; j < kGroup; j++) m = std::fmax(m, std::fabs(x[(size_t)(i * kHd + gi * kGroup + j)]));
            for (int j = 0; j < kGroup; j++) {
                const size_t at = (size_t)(i * kHd + gi * kGroup + j);
                EXPECT(std::fabs(x[at] - c[at]) <= m / 7.0f * 0.5f * 1.0001f);
                steps = std::max(steps, (int)std::lround(std::fabs(c[at]) / (m / 7.0f)));
            }
            EXPECT(steps <= kProbeLowLevels);
        }
    auto d = c;
    round_trip_levels(d.data(), kNkv, kHd, kProbeLowLevels);
    EXPECT(std::memcmp(c.data(), d.data(), c.size() * sizeof(float)) == 0);
}

// The switch: arms K8V4 and K4V4, a layer list, position ranges
void test_probe_switch() {
    const Probe plain = parse_probe(nullptr, nullptr, nullptr);
    EXPECT(plain.arm_levels(3, false) == kLevels && plain.arm_levels(3, true) == kLevels);
    const Probe v4 = parse_probe("k8v4", nullptr, nullptr);
    EXPECT(v4.arm_levels(0, false) == kLevels && v4.arm_levels(0, true) == 7);
    const Probe both = parse_probe("k4v4", "1,5", nullptr);
    EXPECT(both.arm_levels(1, false) == 7 && both.arm_levels(5, true) == 7);
    EXPECT(both.arm_levels(0, false) == kLevels && both.arm_levels(2, true) == kLevels);
    const Probe u = parse_probe("k8v8", nullptr, nullptr, nullptr, "3K,5-6V,9KV");  // units ignore the arm
    EXPECT(u.arm_levels(3, false) == 7 && u.arm_levels(3, true) == kLevels);
    EXPECT(u.arm_levels(5, true) == 7 && u.arm_levels(6, true) == 7 && u.arm_levels(7, true) == kLevels);
    EXPECT(u.arm_levels(5, false) == kLevels && u.arm_levels(9, false) == 7 && u.arm_levels(9, true) == 7);
    EXPECT(parse_probe("k4v4", nullptr, nullptr, "32").rot == 32);
    bool threw = false;
    try {
        (void)parse_probe("k2v2", nullptr, nullptr);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw);
    Probe r = parse_probe("k4v4", nullptr, nullptr);  // ranges are filled by hand: the parser reads a file
    r.has_ranges = true, r.ranges = {{100, 200}, {300, 310}};
    EXPECT(r.write_levels(0, false, 99) == kLevels && r.write_levels(0, false, 100) == 7);
    EXPECT(r.write_levels(0, true, 199) == 7 && r.write_levels(0, true, 200) == kLevels);
    EXPECT(r.write_levels(0, true, 305) == 7 && r.write_levels(0, true, 310) == kLevels);
}

// The write path (write_row) and the read path (read_value) give what round_trip, the oracle's model, gives
void test_read_equals_write() {
    const auto k = ramp(kNkv * kHd, 2.0f, 11), v = ramp(kNkv * kHd, 40.0f, 13);
    std::vector<uint8_t> row((size_t)row_bytes(kNkv, kHd));
    write_row(k.data(), v.data(), kNkv, kHd, row.data());
    auto k2 = k, v2 = v;
    round_trip(k2.data(), kNkv, kHd);
    round_trip(v2.data(), kNkv, kHd);
    for (int h = 0; h < kNkv; h++)
        for (int d = 0; d < kHd; d++) {
            EXPECT(read_value(row.data(), kNkv, kHd, h, false, d) == k2[(size_t)(h * kHd + d)]);
            EXPECT(read_value(row.data(), kNkv, kHd, h, true, d) == v2[(size_t)(h * kHd + d)]);
        }
}

// An outlier raises only the scale of its own group of 32
void test_group_isolation() {
    auto x = ramp(kHd, 1.0f, 5);
    x[40] = 500.0f;  // group 1
    auto y = x;
    round_trip(y.data(), 1, kHd);
    for (int j = 0; j < kGroup; j++) EXPECT(std::fabs(x[(size_t)j] - y[(size_t)j]) <= scale_of(1.0f) * 0.5f);
    EXPECT(std::fabs(y[40] - 500.0f) <= scale_of(500.0f) * 0.5f);
}

void test_state_format_tag() {
    const uint64_t f16 = layout_fingerprint(StateFormat::F16, kNkv, kHd);
    const uint64_t i8 = layout_fingerprint(StateFormat::Int8, kNkv, kHd);
    EXPECT(f16 != i8);
    EXPECT(i8 == layout_fingerprint(StateFormat::Int8, kNkv, kHd));
    EXPECT(i8 != layout_fingerprint(StateFormat::Int8, kNkv, 64));  // another shape never matches
    EXPECT(i8 != layout_fingerprint(StateFormat::Int8, 4, kHd));
}

}  // namespace

int main() {
    test_row_sizes();
    test_rounding();
    test_round_trip_error_bound();
    test_read_equals_write();
    test_group_isolation();
    test_probe_rounding();
    test_probe_switch();
    test_state_format_tag();
    return tona::test::finish("kv_int8");
}
