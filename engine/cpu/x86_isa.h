// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The one place that decides, at compile time, whether a translation unit may use AVX2 + FMA (+ F16C) intrinsics.
// GCC and clang define __FMA__ and __F16C__ with -mfma, -mf16c or -march=x86-64-v3; MSVC with /arch:AVX2 defines
// __AVX2__ but neither of those, although every AVX2 CPU has both. A bare `#if defined(__FMA__)` therefore leaves MSVC
// on the scalar path; tools/gates/cpp_safety_msvc.py rejects it outside this header.
#pragma once

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#if defined(_MSC_VER) || defined(__FMA__)
#define TONA_X86_AVX2_FMA 1
#endif
#if defined(_MSC_VER) || (defined(__FMA__) && defined(__F16C__))
#define TONA_X86_AVX2_FMA_F16C 1
#endif
#endif
