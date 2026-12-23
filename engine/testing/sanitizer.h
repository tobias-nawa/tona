// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// For the unit tests: whether the program runs under AddressSanitizer (`just sanitize`), a note for checks that cannot
// run there, and a scope that keeps a system library's own allocations out of the leak report.
#pragma once

#include <cstdio>

#if defined(__SANITIZE_ADDRESS__)
#define TONA_TEST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TONA_TEST_ASAN 1
#endif
#endif

#ifdef TONA_TEST_ASAN
#include <sanitizer/lsan_interface.h>
#endif

namespace tona::test {

#ifdef TONA_TEST_ASAN
inline constexpr bool kAddressSanitized = true;
#else
inline constexpr bool kAddressSanitized = false;
#endif

// One line on stderr naming the check that is skipped and why, so a green run never hides it.
inline void note_skipped_under_asan(const char* check, const char* reason) {
    std::fprintf(stderr, "note: %s skipped under AddressSanitizer: %s\n", check, reason);
}

// While alive, memory that is allocated is not reported as leaked. For the constructors of third-party shared
// libraries (GTK, WebKit) that a test loads on purpose and unloads again: their allocations have no owner in our code.
class ScopedLeakCheckOff {
public:
#ifdef TONA_TEST_ASAN
    ScopedLeakCheckOff() { __lsan_disable(); }
    ~ScopedLeakCheckOff() { __lsan_enable(); }
#else
    ScopedLeakCheckOff() = default;
    ~ScopedLeakCheckOff() = default;
#endif
    ScopedLeakCheckOff(const ScopedLeakCheckOff&) = delete;
    ScopedLeakCheckOff& operator=(const ScopedLeakCheckOff&) = delete;
};

}  // namespace tona::test
