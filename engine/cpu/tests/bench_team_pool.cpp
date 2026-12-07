// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Microbench of the empty expert call (fork, two inner barriers, join) on the team pool against an OpenMP region:
// microseconds per call for 8, 16 and 26 threads with gaps between the calls. Not a ctest; read by hand.
#include <omp.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "cpu/team_pool.h"

namespace {
using Clock = std::chrono::steady_clock;

void gap(double us) {
    if (us <= 0) return;
    const auto end = Clock::now() + std::chrono::nanoseconds(static_cast<int64_t>(us * 1000));
    while (Clock::now() < end) {
    }
}

template <class Call>
double per_call_us(Call&& call, int calls, double gap_us) {
    double busy = 0;
    for (int i = 0; i < calls; i++) {
        const auto t0 = Clock::now();
        call();
        busy += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        gap(gap_us);
    }
    return busy / calls;
}
}  // namespace

int main(int argc, char** argv) {
    const double gap_us = argc > 1 ? std::strtod(argv[1], nullptr) : 300.0;
    const int calls = argc > 2 ? static_cast<int>(std::strtol(argv[2], nullptr, 10)) : 4000;
    // argv[3]: "pool" or "omp" runs only that one (a process of its own: the threads of the other keep spinning)
    const char* only = argc > 3 ? argv[3] : "";
    const bool do_pool = only[0] == '\0' || std::strcmp(only, "pool") == 0;
    const bool do_omp = only[0] == '\0' || std::strcmp(only, "omp") == 0;
    for (int n : {8, 16, 20, 26}) {
        auto pool = [&] {
            tona::cpu::TeamPool::instance().run(n, [&](tona::cpu::Team& t) {
                t.dynamic(static_cast<int64_t>(n) * 2, 2, [](int64_t) {});
                t.blocks(n, [](int64_t) {});
            });
        };
        auto omp = [&] {
#pragma omp parallel num_threads(n)
            {
#pragma omp for schedule(dynamic, 2)
                for (int k = 0; k < n * 2; k++) {
                }
#pragma omp for schedule(static)
                for (int k = 0; k < n; k++) {
                }
            }
        };
        double p = 0, o = 0;
        if (do_pool) {
            per_call_us(pool, 500, gap_us);
            p = per_call_us(pool, calls, gap_us);
        }
        if (do_omp) {
            per_call_us(omp, 500, gap_us);
            o = per_call_us(omp, calls, gap_us);
        }
        std::printf("threads %2d gap %4.0f us: pool %7.1f us (budget %u us), openmp %7.1f us\n", n, gap_us, p,
                    tona::cpu::TeamPool::instance().budget_us(), o);
    }
    return 0;
}
