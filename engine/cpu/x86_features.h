// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Run-time test for the AVX-512 and AVX2 kernels, one source for every compiler. GCC and clang have
// __builtin_cpu_supports, MSVC has not, and that builtin also trusts the compile-time ISA of the file; CPUID leaf 1 and
// 7 plus XCR0 (the OS saves the opmask and ZMM state) answer the same question the same way everywhere. decode_avx512
// is a pure function so a test can feed it any CPU.
#pragma once

#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#define TONA_X86_FEATURES 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace tona::cpu {

struct Avx512Features {
    bool f = false, bw = false, dq = false, vl = false, vnni = false, vbmi = false;
    bool experts() const { return f && bw && dq && vl && vnni && vbmi; }  // kernels of cpu/experts/experts.cpp
    bool dot() const { return f && dq && vl; }                            // cpu/ops/gemm_dot_avx512.cpp
    bool q8() const { return f && bw && vl && vnni; }                     // cpu/ops/gemm_q8_avx512.cpp
};

// ebx7 and ecx7: CPUID leaf 7 subleaf 0; xcr0: XGETBV(0). XCR0 bits 1, 2 (XMM, YMM) and 5, 6, 7 (opmask, ZMM0-15 high,
// ZMM16-31) must all be set, else the OS does not preserve the registers and any AVX-512 instruction is unsafe.
inline Avx512Features decode_avx512(uint32_t ebx7, uint32_t ecx7, uint64_t xcr0) {
    constexpr uint64_t kZmmState = 0xE6;
    Avx512Features r;
    if ((xcr0 & kZmmState) != kZmmState) return r;
    const auto bit = [](uint32_t v, int n) { return ((v >> n) & 1u) != 0; };
    r.f = bit(ebx7, 16), r.dq = bit(ebx7, 17), r.bw = bit(ebx7, 30), r.vl = bit(ebx7, 31);
    r.vbmi = bit(ecx7, 1), r.vnni = bit(ecx7, 11);
    return r;
}

inline Avx512Features detect_avx512() {
#ifdef TONA_X86_FEATURES
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    const uint32_t max_leaf = static_cast<uint32_t>(r[0]);
    if (max_leaf < 7) return {};
    __cpuid(r, 1);
    if (((static_cast<uint32_t>(r[2]) >> 27) & 1u) == 0) return {};  // OSXSAVE: XGETBV is usable
    const uint64_t xcr0 = _xgetbv(0);
    __cpuidex(r, 7, 0);
    return decode_avx512(static_cast<uint32_t>(r[1]), static_cast<uint32_t>(r[2]), xcr0);
#else
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return {};
    __cpuid(1, eax, ebx, ecx, edx);
    if (((ecx >> 27) & 1u) == 0) return {};
    uint32_t xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return decode_avx512(ebx, ecx, (static_cast<uint64_t>(xhi) << 32) | xlo);
#endif
#else
    return {};
#endif
}

// The AVX2, FMA and F16C instructions of the F16/F32 GEMM tiles (cpu/ops/gemm_f16_avx2.cpp).
struct Avx2Features {
    bool avx2 = false, fma = false, f16c = false;
    bool gemm() const { return avx2 && fma && f16c; }
};

// ecx1: CPUID leaf 1 ECX; ebx7: CPUID leaf 7 subleaf 0 EBX; xcr0: XGETBV(0). XCR0 bits 1 and 2 (XMM, YMM) must both be
// set, else the OS does not preserve the upper halves of the YMM registers and any 256-bit instruction is unsafe.
inline Avx2Features decode_avx2(uint32_t ecx1, uint32_t ebx7, uint64_t xcr0) {
    constexpr uint64_t kYmmState = 0x6;
    Avx2Features r;
    const auto bit = [](uint32_t v, int n) { return ((v >> n) & 1u) != 0; };
    if ((xcr0 & kYmmState) != kYmmState || !bit(ecx1, 28)) return r;  // ecx1 bit 28: AVX
    r.fma = bit(ecx1, 12), r.f16c = bit(ecx1, 29), r.avx2 = bit(ebx7, 5);
    return r;
}

inline Avx2Features detect_avx2() {
#ifdef TONA_X86_FEATURES
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (static_cast<uint32_t>(r[0]) < 7) return {};
    __cpuid(r, 1);
    const uint32_t ecx1 = static_cast<uint32_t>(r[2]);
    if (((ecx1 >> 27) & 1u) == 0) return {};  // OSXSAVE: XGETBV is usable
    const uint64_t xcr0 = _xgetbv(0);
    __cpuidex(r, 7, 0);
    return decode_avx2(ecx1, static_cast<uint32_t>(r[1]), xcr0);
#else
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return {};
    __cpuid(1, eax, ebx, ecx, edx);
    if (((ecx >> 27) & 1u) == 0) return {};
    const uint32_t ecx1 = ecx;
    uint32_t xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return decode_avx2(ecx1, ebx, (static_cast<uint64_t>(xhi) << 32) | xlo);
#endif
#else
    return {};
#endif
}

}  // namespace tona::cpu
