// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// For the unit tests: whether the program runs under AddressSanitizer (`just sanitize`) or ThreadSanitizer, a note for
// checks that cannot run there, and a scope that keeps a system library's own allocations out of the leak report.
#pragma once

#include <cstdio>

#if defined(__SANITIZE_ADDRESS__)
#define TONA_TEST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TONA_TEST_ASAN 1
#endif
#endif

#if defined(__SANITIZE_THREAD__)
#define TONA_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define TONA_TEST_TSAN 1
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

#ifdef TONA_TEST_TSAN
inline constexpr bool kThreadSanitized = true;
#else
inline constexpr bool kThreadSanitized = false;
#endif

// libgomp is not built with ThreadSanitizer, so it cannot see the edges that an OpenMP region makes by itself: what
// the main thread wrote before the region is visible in the iterations, and what the iterations wrote is visible after
// the region. A test that checks the guard around such a region states the two edges with OmpEdges; in a build
// without ThreadSanitizer every call is empty.
#ifdef TONA_TEST_TSAN
extern "C" {
void __tsan_acquire(void* addr);
void __tsan_release(void* addr);
}
#endif

class OmpEdges {
public:
#ifdef TONA_TEST_TSAN
    void before_region() { __tsan_release(&fork_); }
    void in_iteration_begin() { __tsan_acquire(&fork_); }
    void in_iteration_end() { __tsan_release(&join_); }
    void after_region() { __tsan_acquire(&join_); }

private:
    char fork_ = 0, join_ = 0;
#else
    void before_region() {}
    void in_iteration_begin() {}
    void in_iteration_end() {}
    void after_region() {}
#endif
};

// The confined child process (the AAC helper) limits its address space to 1 GiB; both sanitizers reserve terabytes of
// shadow memory and cannot start under that limit. One constant for every check that expects the child.
inline constexpr bool kHelperCannotStart = kAddressSanitized || kThreadSanitized;

// How much slower a timed section may run under the sanitizer than the plain build: the documented slowdown of
// AddressSanitizer is about 2x, of ThreadSanitizer 5x to 15x (clang.llvm.org/docs/AddressSanitizer.html,
// ThreadSanitizer.html).
inline constexpr double kTimeFactor = kThreadSanitized ? 15.0 : kAddressSanitized ? 2.0 : 1.0;

// A time per token or call says something about the product only in an optimized build without coverage
// instrumentation. The coverage build compiles at -Og (which defines __OPTIMIZE__) with atomic gcov counters that add
// large per-branch overhead on CI runners.
#if !defined(TONA_COVERAGE) && (defined(__OPTIMIZE__) || (defined(_MSC_VER) && defined(NDEBUG)))
inline constexpr bool kOptimizedBuild = true;
#else
inline constexpr bool kOptimizedBuild = false;
#endif

// One line on stderr naming the check that is skipped and why, so a green run never hides it.
inline void note_skipped_under_asan(const char* check, const char* reason) {
    std::fprintf(stderr, "note: %s skipped under a sanitizer: %s\n", check, reason);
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
