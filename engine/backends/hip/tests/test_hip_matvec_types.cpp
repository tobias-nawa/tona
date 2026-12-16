// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP matvec / Q8 dispatch predicates (matvec_types.h).
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "backends/hip/kernels/matvec/matvec_types.h"
#include "testing/test_support.h"

namespace {

bool in_set(uint32_t value, const std::vector<uint32_t>& allowed) {
    return std::find(allowed.begin(), allowed.end(), value) != allowed.end();
}

std::vector<uint32_t> probe_types() {
    std::vector<uint32_t> out;
    for (uint32_t t = 0; t <= 64; ++t) out.push_back(t);
    for (uint32_t t : {1018u, 1019u, 1020u, 1021u, std::numeric_limits<uint32_t>::max()}) out.push_back(t);
    return out;
}

void test_direct_q8_types() {
    using tona::gpu::matvec_q8_direct_supported;
    const std::vector<uint32_t> expected = {8, 12, 13, 14, 18, 20, 21, 22, 23, 42, 1019};
    for (uint32_t t : probe_types()) EXPECT(matvec_q8_direct_supported(t) == in_set(t, expected));
    // Megakernel-only ExtraQuants must be rejected by standalone matvec_q8.
    for (uint32_t t : {16u, 17u, 19u, 29u, 40u}) EXPECT(!matvec_q8_direct_supported(t));
    // Dense float types are never Q8 matvec types.
    for (uint32_t t : {0u, 1u, 30u}) EXPECT(!matvec_q8_direct_supported(t));
}

void test_batch_q8_types() {
    using tona::gpu::matvec_q8_batch_supported;
    const std::vector<uint32_t> expected = {8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 42};
    for (uint32_t t : probe_types()) EXPECT(matvec_q8_batch_supported(t) == in_set(t, expected));
    // Inkling batch Q8 supports IQ2_XXS/IQ2_XS/IQ1_S, but rejects IQ1_M (29), NVFP4 (40), and TONA_Q6_K_T (1019).
    for (uint32_t t : {16u, 17u, 19u}) EXPECT(matvec_q8_batch_supported(t));
    for (uint32_t t : {29u, 40u, 1019u}) EXPECT(!matvec_q8_batch_supported(t));
    for (uint32_t t : {0u, 1u, 30u}) EXPECT(!matvec_q8_batch_supported(t));
}

void test_mega_and_float_types() {
    using tona::gpu::matvec_float_supported;
    using tona::gpu::matvec_q8_batch_supported;
    using tona::gpu::matvec_q8_direct_supported;
    using tona::gpu::matvec_q8_mega_supported;
    const std::vector<uint32_t> mega = {8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42, 1019};
    const std::vector<uint32_t> flt = {0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42};
    for (uint32_t t : probe_types()) {
        EXPECT(matvec_q8_mega_supported(t) == in_set(t, mega));
        EXPECT(matvec_float_supported(t) == in_set(t, flt));
        if (matvec_q8_direct_supported(t)) EXPECT(matvec_q8_mega_supported(t));
        if (matvec_q8_batch_supported(t)) EXPECT(matvec_q8_mega_supported(t));
    }
    // Types without standalone float matvec must route to GEMM at width 1 instead of gpu::matvec.
    for (uint32_t t : {16u, 17u, 19u, 29u, 40u, 1019u}) EXPECT(!matvec_float_supported(t));
}

void test_mega_path_guard() {
    using tona::gpu::matvec_float_supported;
    using tona::gpu::matvec_q8_mega_supported;
    using tona::gpu::mega_matvec_path_supported;

    // Without q8 (int8_ off or no Q8Vec), types without dispatch_float loops must be rejected instead of no-oping.
    for (uint32_t t : {16u, 17u, 19u, 29u, 40u, 1019u}) {
        EXPECT(mega_matvec_path_supported(t, true));
        EXPECT(!mega_matvec_path_supported(t, false));
    }
    // Float-only types work when q8 is false and are not Q8 types.
    for (uint32_t t : {0u, 1u, 30u}) {
        EXPECT(mega_matvec_path_supported(t, false));
        EXPECT(!mega_matvec_path_supported(t, true));
    }
    // Exact parity across all probed type IDs.
    for (uint32_t t : probe_types()) {
        EXPECT(mega_matvec_path_supported(t, true) == matvec_q8_mega_supported(t));
        EXPECT(mega_matvec_path_supported(t, false) == matvec_float_supported(t));
    }
}

void test_quantize_q8_len() {
    using tona::gpu::quantize_q8_len_supported;
    for (int64_t n : {-64, -32, -1, 0, 1, 16, 31, 33, 48, 63, 100, 2300}) EXPECT(!quantize_q8_len_supported(n));
    for (int64_t n : {32, 64, 96, 128, 256, 2304, 5120, 16384}) EXPECT(quantize_q8_len_supported(n));
}

}  // namespace

int main() {
    return tona::test::run("hip_matvec_types", [] {
        test_direct_q8_types();
        test_batch_q8_types();
        test_mega_and_float_types();
        test_mega_path_guard();
        test_quantize_q8_len();
    });
}
