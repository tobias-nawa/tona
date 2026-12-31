// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Forced inlining of the SIMD kernels in cpu/, spelled for MSVC and for GCC and clang.
#pragma once

#ifndef TONA_ALWAYS_INLINE
#if defined(_MSC_VER) && !defined(__clang__)
#define TONA_ALWAYS_INLINE __forceinline
#else
#define TONA_ALWAYS_INLINE [[gnu::always_inline]] inline
#endif
#endif
