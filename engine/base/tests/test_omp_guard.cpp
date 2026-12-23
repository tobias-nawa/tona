// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// OmpErrors: an exception thrown inside an OpenMP region reaches the caller after the region instead of ending the
// program; the first one is kept, the iterations after a failure are skipped, a region without failure is unchanged.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "base/omp_guard.h"
#include "testing/sanitizer.h"
#include "testing/test_guard.h"

using tona::backend::OmpErrors;

namespace {

int fails = 0;
#define EXPECT(c)                                                                    \
    do {                                                                             \
        if (!(c)) std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c), fails++; \
    } while (0)

constexpr int N = 4096;

// The region reads these and not captured locals: the compiler hands captured locals to the threads in a stack
// structure that it writes right at the pragma, after any edge that the test states, and libgomp is not instrumented
OmpErrors* g_err = nullptr;
std::vector<int>* g_done = nullptr;
tona::test::OmpEdges g_edges;

// The loop of read_misses: one failing iteration in the middle
void test_error_propagates() {
    std::vector<int> done(N, 0);
    OmpErrors err;
    g_err = &err;
    g_done = &done;
    g_edges.before_region();
#pragma omp parallel for schedule(static) num_threads(4)
    for (int i = 0; i < N; i++) {
        g_edges.in_iteration_begin();
        g_err->run([&] {
            if (i == 1234) throw std::runtime_error("pread: injected");
            (*g_done)[(size_t)i] = 1;
        });
        g_edges.in_iteration_end();
    }
    g_edges.after_region();
    EXPECT(err.failed());
    bool caught = false;
    try {
        err.rethrow();
    } catch (const std::runtime_error& e) {
        caught = std::string(e.what()) == "pread: injected";
    }
    EXPECT(caught);
    EXPECT(done[1234] == 0);
    // The iteration right before it ran: same thread, same static chunk. Iteration 0 is another thread's, which a
    // loaded runner may start only after the failure, and then skips it.
    EXPECT(done[1233] == 1);
}

// Several failures: exactly one exception comes out, no terminate
void test_many_failures_give_one_error() {
    OmpErrors err;
    g_err = &err;
    g_edges.before_region();
#pragma omp parallel for schedule(static) num_threads(4)
    for (int i = 0; i < N; i++) {
        g_edges.in_iteration_begin();
        g_err->run([&] {
            if (i % 7 == 0) throw std::runtime_error("many");
        });
        g_edges.in_iteration_end();
    }
    g_edges.after_region();
    int thrown = 0;
    try {
        err.rethrow();
    } catch (const std::exception&) {
        thrown++;
    }
    EXPECT(thrown == 1);
}

void test_no_failure_is_silent() {
    std::vector<int> done(N, 0);
    OmpErrors err;
    g_err = &err;
    g_done = &done;
    g_edges.before_region();
#pragma omp parallel for schedule(static) num_threads(4)
    for (int i = 0; i < N; i++) {
        g_edges.in_iteration_begin();
        g_err->run([&] { (*g_done)[(size_t)i] = i + 1; });
        g_edges.in_iteration_end();
    }
    g_edges.after_region();
    EXPECT(!err.failed());
    err.rethrow();  // does not throw
    long sum = 0;
    for (int v : done) sum += v;
    EXPECT(sum == (long)N * (N + 1) / 2);
}

// A loop without OpenMP (compiled without the flag) behaves the same
void test_serial_loop() {
    OmpErrors err;
    for (int i = 0; i < 10; i++)
        err.run([&] {
            if (i == 3) throw std::logic_error("serial");
        });
    bool caught = false;
    try {
        err.rethrow();
    } catch (const std::logic_error&) {
        caught = true;
    }
    EXPECT(caught);
}

}  // namespace

int main() {
    return tona::test::guard("omp_guard", [&] {
        test_error_propagates();
        test_many_failures_give_one_error();
        test_no_failure_is_silent();
        test_serial_loop();
        if (fails) return 1;
        std::printf("test_omp_guard: ok\n");
        return 0;
    });
}
