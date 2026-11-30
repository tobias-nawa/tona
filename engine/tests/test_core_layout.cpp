// Core layout and straggler detection with injected tables and timings. No hardware needed.
#include <cstdio>
#include <vector>

#include "backend/core_layout.h"
#include "cpu/straggler.h"

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), fails++;
}
using tona::core_layout::LogicalCpu;
using tona::core_layout::performance_cores;
using tona::cpu::StragglerDetector;
using tona::cpu::StragglerParams;

// n_cores physical cores with smt threads each, all of speed perf
void add(std::vector<LogicalCpu>& v, int first_core, int n_cores, int smt, long perf) {
    for (int c = 0; c < n_cores; c++)
        for (int t = 0; t < smt; t++) v.push_back({0, first_core + c, perf});
}

void test_layout() {
    std::vector<LogicalCpu> raptor;  // 8 P cores with SMT (5.7 GHz) and 16 E cores (4.3 GHz): 32 logical CPUs
    add(raptor, 0, 8, 2, 5700000);
    add(raptor, 8, 16, 1, 4300000);
    expect(performance_cores(raptor) == 8, "Intel hybrid: the 8 P cores");

    std::vector<LogicalCpu> epyc;  // 64 cores with SMT, all equal
    add(epyc, 0, 64, 2, 3400000);
    expect(performance_cores(epyc) == 0, "uniform server CPU: not hybrid");

    std::vector<LogicalCpu> turbo;  // equal cores, favoured cores 6 % faster
    add(turbo, 0, 4, 2, 5400000);
    add(turbo, 4, 12, 2, 5100000);
    expect(performance_cores(turbo) == 0, "turbo spread of equal cores: not hybrid");

    std::vector<LogicalCpu> biglittle;  // cpu_capacity 1024 and 512
    add(biglittle, 0, 4, 1, 1024);
    add(biglittle, 4, 4, 1, 512);
    expect(performance_cores(biglittle) == 4, "big.LITTLE by capacity: 4 big cores");

    std::vector<LogicalCpu> unknown;
    add(unknown, 0, 8, 2, 0);
    expect(performance_cores(unknown) == 0, "unknown speeds: not hybrid");
    expect(performance_cores({}) == 0, "no CPUs: not hybrid");

    std::vector<LogicalCpu> two_pkg;  // two packages, core ids repeat
    for (int p = 0; p < 2; p++)
        for (int c = 0; c < 4; c++) two_pkg.push_back({p, c, c < 2 ? 5000000L : 3000000L});
    expect(performance_cores(two_pkg) == 4, "core ids are per package: 2 fast cores in each");
}

// arrival times for n members: 10 us apart; member `late` (if >= 0) arrives lag_ns behind the median
void make(std::vector<int64_t>& a, int n, int late, int64_t lag_ns, int64_t base) {
    a.assign(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; i++) a[static_cast<size_t>(i)] = base + i * 10'000;
    if (late >= 0) a[static_cast<size_t>(late)] = base + n * 10'000 / 2 + lag_ns;
}

void test_straggler() {
    constexpr int n = 8;
    StragglerParams p;
    std::vector<bool> active(n, true);
    std::vector<int64_t> a;
    {
        StragglerDetector d(n, p);
        int got = -1;
        for (int i = 0; i < 500; i++) {
            make(a, n, -1, 0, i * 1'000'000LL);
            got = std::max(got, d.on_call(a.data(), active));
        }
        expect(got == -1, "calm calls never exclude");
    }
    {
        StragglerDetector d(n, p);
        int got = -1;
        for (int i = 0; i < 64 && got < 0; i++) {
            make(a, n, 5, 300'000, i * 1'000'000LL);
            got = d.on_call(a.data(), active);
        }
        expect(got == 5, "member 5 is 300 us late in every call: excluded after one window");
    }
    {
        StragglerDetector d(n, p);
        int got = -1;
        for (int i = 0; i < 640; i++) {
            make(a, n, 1 + i % 6, 300'000, i * 1'000'000LL);
            got = std::max(got, d.on_call(a.data(), active));
        }
        expect(got == -1, "late calls spread over many members: nobody is the straggler");
    }
    {
        StragglerDetector d(n, p);
        int got = -1;
        for (int i = 0; i < 640; i++) {
            make(a, n, i % 4 == 0 ? 5 : -1, 300'000, i * 1'000'000LL);
            got = std::max(got, d.on_call(a.data(), active));
        }
        expect(got == -1, "late in 1 of 4 calls: below the confirm count");
    }
    {
        StragglerParams q = p;
        q.min_team = 8;
        StragglerDetector d(n, q);
        int got = -1;
        for (int i = 0; i < 200; i++) {
            make(a, n, 5, 300'000, i * 1'000'000LL);
            got = std::max(got, d.on_call(a.data(), active));
        }
        expect(got == -1, "the team never shrinks below min_team");
    }
    {
        StragglerDetector d(n, p);
        for (int i = 0; i < 64; i++) {
            make(a, n, 0, 300'000, i * 1'000'000LL);
            expect(d.on_call(a.data(), active) != 0, "member 0, the caller, is never excluded");
        }
    }
    {
        StragglerParams q = p;
        q.reprobe_calls = 100;
        StragglerDetector d(n, q);
        int got = -1;
        for (int i = 0; i < 64 && got < 0; i++) {
            make(a, n, 5, 300'000, i * 1'000'000LL);
            got = d.on_call(a.data(), active);
        }
        active[5] = false;
        bool reprobed = false;
        for (int i = 0; i < 150; i++) {
            make(a, n, -1, 0, (100 + i) * 1'000'000LL);
            d.on_call(a.data(), active);
            reprobed = reprobed || d.reprobe();
        }
        expect(got == 5 && reprobed, "excluded members take part again after reprobe_calls");
    }
}
}  // namespace

int main() {
    test_layout();
    test_straggler();
    if (fails == 0) std::puts("core_layout: all passed");
    return fails == 0 ? 0 : 1;
}
