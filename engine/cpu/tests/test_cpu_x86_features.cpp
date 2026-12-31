// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The AVX-512 feature test of cpu/x86_features.h: the bit layout of CPUID leaf 7, the XCR0 gate, and, where the
// compiler has __builtin_cpu_supports, the same answer as that builtin on this CPU. MSVC has no builtin, so the
// first two parts are what its run-time dispatch rests on.
#include <cstdio>
#include <initializer_list>

#include "cpu/x86_features.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void check_decode() {
    using tona::cpu::decode_avx512;
    constexpr uint32_t kEbx = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);  // F, DQ, BW, VL
    constexpr uint32_t kEcx = (1u << 1) | (1u << 11);                             // VBMI, VNNI
    constexpr uint64_t kXcr0 = 0xE7;
    auto all = decode_avx512(kEbx, kEcx, kXcr0);
    expect(all.f && all.bw && all.dq && all.vl && all.vnni && all.vbmi && all.experts() && all.dot() && all.q8(),
           "all bits set");
    // each feature comes from its own bit
    expect(!decode_avx512(kEbx & ~(1u << 16), kEcx, kXcr0).f, "F bit");
    expect(!decode_avx512(kEbx & ~(1u << 17), kEcx, kXcr0).dq, "DQ bit");
    expect(!decode_avx512(kEbx & ~(1u << 30), kEcx, kXcr0).bw, "BW bit");
    expect(!decode_avx512(kEbx & ~(1u << 31), kEcx, kXcr0).vl, "VL bit");
    expect(!decode_avx512(kEbx, kEcx & ~(1u << 1), kXcr0).vbmi, "VBMI bit");
    expect(!decode_avx512(kEbx, kEcx & ~(1u << 11), kXcr0).vnni, "VNNI bit");
    // Skylake-X: no VNNI and no VBMI, so the expert kernels stay off but the dot GEMM runs
    const auto skx = decode_avx512(kEbx, 0, kXcr0);
    expect(!skx.experts() && !skx.q8() && skx.dot(), "AVX-512 without VNNI and VBMI");
    // the OS must save the opmask and ZMM state: any missing XCR0 bit turns everything off
    for (uint64_t gone : {0x02ull, 0x04ull, 0x20ull, 0x40ull, 0x80ull}) {
        const auto r = decode_avx512(kEbx, kEcx, kXcr0 & ~gone);
        expect(!r.f && !r.dot() && !r.experts(), "XCR0 without the full ZMM state");
    }
    expect(!decode_avx512(0, 0, kXcr0).dot(), "no CPU bits");
}

void check_decode_avx2() {
    using tona::cpu::decode_avx2;
    constexpr uint32_t kEcx1 = (1u << 12) | (1u << 28) | (1u << 29);  // FMA, AVX, F16C
    constexpr uint32_t kEbx7 = 1u << 5;                               // AVX2
    constexpr uint64_t kXcr0 = 0x6;                                   // XMM and YMM state
    expect(decode_avx2(kEcx1, kEbx7, kXcr0).gemm(), "AVX2, FMA and F16C all set");
    expect(!decode_avx2(kEcx1 & ~(1u << 12), kEbx7, kXcr0).gemm(), "FMA bit");
    expect(!decode_avx2(kEcx1 & ~(1u << 29), kEbx7, kXcr0).gemm(), "F16C bit");
    expect(!decode_avx2(kEcx1, 0, kXcr0).gemm(), "AVX2 bit");
    expect(!decode_avx2(kEcx1 & ~(1u << 28), kEbx7, kXcr0).gemm(), "AVX bit");
    expect(!decode_avx2(kEcx1, kEbx7, 0x2).gemm() && !decode_avx2(kEcx1, kEbx7, 0x4).gemm(), "XCR0 without YMM state");
    expect(!decode_avx2(0, 0, kXcr0).gemm(), "no CPU bits");
}

void check_against_builtin() {
#if defined(TONA_X86_FEATURES) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    __builtin_cpu_init();
    const auto f = tona::cpu::detect_avx512();
    expect(f.f == (__builtin_cpu_supports("avx512f") != 0), "avx512f as the builtin");
    expect(f.bw == (__builtin_cpu_supports("avx512bw") != 0), "avx512bw as the builtin");
    expect(f.dq == (__builtin_cpu_supports("avx512dq") != 0), "avx512dq as the builtin");
    expect(f.vl == (__builtin_cpu_supports("avx512vl") != 0), "avx512vl as the builtin");
    expect(f.vnni == (__builtin_cpu_supports("avx512vnni") != 0), "avx512vnni as the builtin");
    expect(f.vbmi == (__builtin_cpu_supports("avx512vbmi") != 0), "avx512vbmi as the builtin");
    const auto g = tona::cpu::detect_avx2();
    expect(g.avx2 == (__builtin_cpu_supports("avx2") != 0), "avx2 as the builtin");
    expect(g.fma == (__builtin_cpu_supports("fma") != 0), "fma as the builtin");
    expect(g.f16c == (__builtin_cpu_supports("f16c") != 0), "f16c as the builtin");
#endif
}

}  // namespace

int main() {
    check_decode();
    check_decode_avx2();
    check_against_builtin();
    if (g_failures) return 1;
    std::puts("cpu_x86_features: ok");
    return 0;
}
