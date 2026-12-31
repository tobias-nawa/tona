// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The packed KV row (models/kv_int8.h with a RowFormat): sizes, offsets, the nibbles, that a row holds bit for
// bit the values of the level rounding (round_trip, the model of the CPU oracle), the golden
// vector from an independent implementation, and the state tags that keep one format from being read as another.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#include "models/kv_int8.h"
#include "models/kv_row_ref.h"
#include "models/tests/kv_row_golden.h"
#include "testing/test_support.h"

namespace {

using namespace tona::kv8;

constexpr int kNkv = 8, kHd = 128;  // Inkling 2 Mini and Ministral 3

// Values of mixed size: a group of ordinary values, a large one, a tiny one, an all-zero one
std::vector<float> mixed(int n, uint32_t seed) {
    std::vector<float> x((size_t)n);
    uint32_t s = seed;
    for (int i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        const float u = ((float)(s >> 8) / 16777216.0f - 0.5f) * 2.0f;
        const int g = (i / kGroup) % 4;
        x[(size_t)i] = g == 0 ? 3.0f * u : g == 1 ? 900.0f * u : g == 2 ? 1e-4f * u : 0.0f;
    }
    return x;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void test_sizes() {
    EXPECT(row_bytes(kNkv, kHd) == 2304);  // int8, as before
    EXPECT(row_bytes(kNkv, kHd, kInt4) == 1280);
    EXPECT(row_bytes(kNkv, kHd, kK8V4) == 1792);
    EXPECT(row_bytes(kNkv, kHd, kInt8) == row_bytes(kNkv, kHd));
    EXPECT(8 * row_bytes(kNkv, kHd, kInt4) == 10240);   // Inkling: 8 global visits
    EXPECT(40 * row_bytes(kNkv, kHd, kK8V4) == 71680);  // Ministral 3: 40 layers
    // K, V of every head and the scales tile the row without a gap or an overlap
    for (RowFormat f : {kInt8, kInt4, kK8V4}) {
        int64_t at = 0;
        for (int h = 0; h < kNkv; h++)
            for (bool is_v : {false, true}) {
                EXPECT(vec_offset(kHd, h, is_v, f) == at);
                at += vec_bytes(kHd, f.bits(is_v));
            }
        EXPECT(scale_offset(kNkv, kHd, 0, false, f) == at);
        EXPECT(scale_offset(kNkv, kHd, kNkv - 1, true, f) + int64_t{4} * scales_per_vec(kHd) ==
               row_bytes(kNkv, kHd, f));
    }
}

void test_nibbles() {
    for (int q = -7; q <= 7; q++)
        for (int d = 0; d < 4; d++) {
            const uint8_t before[2] = {0xa5, 0x5a};  // the neighbors stay as they are
            uint8_t vec[2] = {before[0], before[1]};
            store_q(vec, 4, d, (int8_t)q);
            EXPECT(load_q(vec, 4, d) == q);
            for (int o = 0; o < 4; o++)
                if (o != d) EXPECT(load_q(vec, 4, o) == load_q(before, 4, o));
        }
    const uint8_t b[1] = {0x9e};  // low nibble 0xe = -2, high nibble 0x9 = -7
    EXPECT(load_q(b, 4, 0) == -2 && load_q(b, 4, 1) == -7);
    const uint8_t b8[1] = {0xfe};
    EXPECT(load_q(b8, 8, 0) == -2);
}

// A row of any format holds exactly what the level rounding gives, in the same float bits
void test_equals_rounding() {
    for (uint32_t seed : {1u, 2u, 3u, 77u}) {
        const auto k = mixed(kNkv * kHd, seed), v = mixed(kNkv * kHd, seed + 100);
        for (RowFormat f : {kInt8, kInt4, kK8V4}) {
            auto pk = k, pv = v;
            round_trip(pk.data(), kNkv, kHd, levels_of(f.k_bits));
            round_trip(pv.data(), kNkv, kHd, levels_of(f.v_bits));
            std::vector<uint8_t> row((size_t)row_bytes(kNkv, kHd, f), 0xcc);  // garbage must not matter
            write_row(k.data(), v.data(), kNkv, kHd, row.data(), f);
            std::vector<float> gk((size_t)kNkv * kHd), gv(gk.size());
            for (int h = 0; h < kNkv; h++)
                for (int d = 0; d < kHd; d++) {
                    gk[static_cast<size_t>(h) * kHd + static_cast<size_t>(d)] =
                        read_value(row.data(), {kNkv, kHd, f}, h, false, d);
                    gv[static_cast<size_t>(h) * kHd + static_cast<size_t>(d)] =
                        read_value(row.data(), {kNkv, kHd, f}, h, true, d);
                }
            EXPECT(same_bits(gk, pk));
            EXPECT(same_bits(gv, pv));
            auto ok = k, ov = v;  // the oracle's helper goes through the same bytes
            round_trip_row(ok.data(), ov.data(), kNkv, kHd, f);
            EXPECT(same_bits(ok, pk) && same_bits(ov, pv));
            // a value read back is a fixed point: writing it again gives the same bytes
            std::vector<uint8_t> again(row.size(), 0x33);
            write_row(gk.data(), gv.data(), kNkv, kHd, again.data(), f);
            EXPECT(again == row);
        }
    }
}

// The stored 4-bit values stay in -7..7 and the extreme of a group reaches 7
void test_four_bit_range() {
    const auto k = mixed(kNkv * kHd, 9);
    std::vector<uint8_t> row((size_t)row_bytes(kNkv, kHd, kInt4));
    write_row(k.data(), k.data(), kNkv, kHd, row.data(), kInt4);
    for (int h = 0; h < kNkv; h++)
        for (int g = 0; g < kHd / kGroup; g++) {
            int top = 0;
            for (int j = 0; j < kGroup; j++) {
                const int q =
                    +load_q(row.data() + vec_offset(kHd, h, false, kInt4), 4, g * kGroup + j);  // unary plus: int
                EXPECT(q >= -7 && q <= 7);
                top = std::abs(q) > top ? std::abs(q) : top;
            }
            const bool zero_group = (g % 4) == 3;
            EXPECT(zero_group ? top == 0 : top == 7);
        }
}

void test_golden() {
    namespace g = golden;
    std::vector<float> k(sizeof(g::kK) / 4), v(k.size());
    std::memcpy(k.data(), g::kK, sizeof(g::kK));
    std::memcpy(v.data(), g::kV, sizeof(g::kV));
    struct Case {
        RowFormat f;
        const uint8_t* want;
        size_t n;
    };
    for (const Case& c : {Case{kInt8, g::kRowK8V8, sizeof(g::kRowK8V8)}, Case{kInt4, g::kRowK4V4, sizeof(g::kRowK4V4)},
                          Case{kK8V4, g::kRowK8V4, sizeof(g::kRowK8V4)}}) {
        EXPECT(c.n == (size_t)row_bytes(g::kNkv, g::kHd, c.f));
        std::vector<uint8_t> row(c.n, 0xee);
        write_row(k.data(), v.data(), g::kNkv, g::kHd, row.data(), c.f);
        EXPECT(std::memcmp(row.data(), c.want, c.n) == 0);
    }
}

// The read of a 4-bit vector: 16 bits at a time, four int8
void check_four_at_a_time_read(const uint8_t* vec) {
    for (int d0 = 0; d0 < golden::kHd; d0 += 4) {
        const uint32_t w = vec[d0 / 2] | ((uint32_t)vec[d0 / 2 + 1] << 8);
        const uint32_t four = unpack4_i8x4(w);
        for (int i = 0; i < 4; i++) EXPECT((int8_t)(four >> (8 * i)) == load_q(vec, 4, d0 + i));
    }
}

// One vector of one head replayed lane by lane into the row
void replay_lanes(const float* x, const RowFormat& f, int head, bool is_v, std::vector<uint8_t>& row) {
    namespace g = golden;
    const int bits = f.bits(is_v), levels = levels_of(bits);
    uint8_t* vec = row.data() + vec_offset(g::kHd, head, is_v, f);
    std::vector<int> q(g::kHd);
    std::vector<float> sc(g::kHd / kGroup);
    for (int grp = 0; grp < g::kHd / kGroup; grp++) {
        float m = 0;
        for (int i = 0; i < kGroup; i++) m = std::max(m, std::fabs(x[grp * kGroup + i]));
        sc[grp] = scale_of(m, levels);  // the warp max, then every lane the same scale
    }
    for (int d = 0; d < g::kHd; d++) q[d] = +quantize(x[d], sc[d / kGroup]);  // unary plus: int, sign kept
    for (int d = 0; d < g::kHd; d++) {                                        // lane d
        if (bits == 8)
            vec[d] = (uint8_t)(int8_t)q[d];
        else if ((d & 1) == 0)
            vec[d >> 1] = pack_pair(q[d], q[d + 1]);  // q[d + 1] by a shuffle
    }
    float* scales = (float*)(row.data() + scale_offset(g::kNkv, g::kHd, head, is_v, f));
    for (int grp = 0; grp < g::kHd / kGroup; grp++) scales[grp] = sc[grp];
    if (bits == 4) check_four_at_a_time_read(vec);
}

// The device kernels (HIP, CUDA) call these functions: a lane holds one value, the group is the warp, the even lane of
// a 4-bit pair writes the whole byte, the scale is written by lane 0 of the group. This replays that on the host, lane
// by lane, and compares every byte of the row with the golden row; the read side expands four values at a time.
void test_device_lane_scheme() {
    namespace g = golden;
    std::vector<float> k(sizeof(g::kK) / 4), v(k.size());
    std::memcpy(k.data(), g::kK, sizeof(g::kK));
    std::memcpy(v.data(), g::kV, sizeof(g::kV));
    struct Case {
        RowFormat f;
        const uint8_t* want;
    };
    for (const Case& c : {Case{kInt8, g::kRowK8V8}, Case{kInt4, g::kRowK4V4}, Case{kK8V4, g::kRowK8V4}}) {
        std::vector<uint8_t> row((size_t)row_bytes(g::kNkv, g::kHd, c.f), 0xee);
        for (int head = 0; head < g::kNkv; head++)
            for (int is_v = 0; is_v < 2; is_v++) {
                const float* x = (is_v ? v.data() : k.data()) + static_cast<ptrdiff_t>(head) * g::kHd;
                replay_lanes(x, c.f, head, is_v != 0, row);
            }
        EXPECT(std::memcmp(row.data(), c.want, row.size()) == 0);
    }
}

void test_state_formats() {
    std::set<uint64_t> seen;
    for (StateFormat f : {StateFormat::F16, StateFormat::Int8, StateFormat::Int4, StateFormat::K8V4}) {
        EXPECT(seen.insert(layout_fingerprint(f, kNkv, kHd)).second);  // every format has its own
        EXPECT(layout_fingerprint(f, kNkv, kHd) == layout_fingerprint(f, kNkv, kHd));
    }
    EXPECT(row_format_of(StateFormat::Int4) == kInt4 && row_format_of(StateFormat::K8V4) == kK8V4);
    EXPECT(row_format_of(StateFormat::Int8) == kInt8);
    EXPECT(is_quantized(StateFormat::Int4) && !is_quantized(StateFormat::F16));
    EXPECT(!is_quantized(StateFormat::None));
    EXPECT(std::string(state_name(StateFormat::None)) == "none");
}

}  // namespace

int main() {
    test_sizes();
    test_nibbles();
    test_equals_rounding();
    test_four_bit_range();
    test_golden();
    test_device_lane_scheme();
    test_state_formats();
    return tona::test::finish("kv_packed");
}
