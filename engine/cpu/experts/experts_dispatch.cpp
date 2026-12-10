// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Runtime CPUID dispatch for CPU experts: picks AVX-512 (Zen 4/5, Ice Lake+) when supported, otherwise the
// bit-identical AVX2 (x86-64-v3) fallback. On a native -march=znver5 build the check constant-folds to true.
#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <string_view>
#include <thread>

#include "base/env.h"
#include "base/runtime_env.h"
#include "cpu/detmath.h"
#include "cpu/experts/experts.h"
#include "cpu/experts/experts_internal.h"
#include "cpu/stall_guard.h"
#include "cpu/team_pool.h"

namespace tona::cpu {

namespace {

bool detect_avx512_experts() {
#if defined(_MSC_VER) && !defined(__clang__)
    return false;
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && \
    defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
    return true;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi");
#endif
}

#if !defined(_MSC_VER) || defined(__clang__)
bool use_avx512() {
    static const bool enabled = [] {
        if (const char* simd = env::text("TONA_CPU_SIMD"); simd && std::string_view(simd) == "avx2") return false;
        return detect_avx512_experts();
    }();
    return enabled;
}
#endif

}  // namespace

bool has_avx512_experts() {
    static const bool supported = detect_avx512_experts();
    return supported;
}

int64_t row_bytes(uint32_t type, int64_t n) { return detail::row_bytes_of(type, n); }

bool expert_type_supported(uint32_t type) {
    return type == 16 || type == 17 || type == 19 || type == 29 || type == 22 || type == 18 || type == 21 ||
           type == 23 || type == 20 || type == 42 || type == 12 || type == 14;
}

void quantize_q8(const float* x, int64_t n, int8_t* q, Q8Meta* m) {
    for (int64_t b = 0; b < n / 32; b++) {
        float amax = 0.0f;
        bool finite = true;
        for (int k = 0; k < 32; k++) {
            const float v = x[b * 32 + k];
            if (!std::isfinite(v)) {
                finite = false;
                break;
            }
            amax = std::max(amax, std::fabs(v));
        }
        const float d = finite ? (amax / 127.0f) : 0.0f;
        const bool valid = finite && d > 0.0f && std::isfinite(d);
        int s0 = 0, s1 = 0;
        for (int k = 0; k < 32; k++) {
            int qi = 0;
            if (valid) {
                const float scaled = x[b * 32 + k] / d;
                if (std::isfinite(scaled)) qi = static_cast<int>(std::rint(std::clamp(scaled, -127.0f, 127.0f)));
            }
            q[b * 32 + k] = static_cast<int8_t>(qi);
            (k < 16 ? s0 : s1) += qi;
        }
        m[b] = {valid ? d : 0.0f, static_cast<int16_t>(s0), static_cast<int16_t>(s1)};
    }
}

// Threads of the experts: OMP_NUM_THREADS, which main() sets to the physical cores unless a launcher or the user chose
// (backend/runtime_env.h). Without it (tests, tools that do not restart) also the physical cores: with SMT, 12 instead
// of 6 threads on the 9600X made the experts slower. The planner's 60 us per CPU expert (backend/cpu_cost.h) was
// measured at 6 threads on the 9600X (6 physical cores); on the 9950X the engine runs 16 and the constant has not been
// re-fitted (research/measurements/2026-11-17-omp-threads.md measured decode +1.3 to +4.3 % with 16 against 6 threads).
namespace {
int full_expert_threads() { return default_threads(); }
std::atomic<int> g_reduced{0};  // 0: the full count; else the count after the first measured stall
}  // namespace

int expert_threads() {
    const int r = g_reduced.load(std::memory_order_relaxed);
    return r > 0 ? r : full_expert_threads();
}

static Sample take_sample() {
#ifdef _WIN32
    return {0, 0};
#else
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return {read_steal_ticks(), ru.ru_majflt};
#endif
}

// Times one call of the experts; on a stall window with steal and no major fault (cpu/stall_guard.h), drops to
// vm_threads for the rest of the process (one line). TONA_STALL_GUARD=0 turns it off, TONA_STALL_DEBUG=1 prints every
// window and never switches.
static void guard_stall(double ms) {
    static const bool off = env::integer("TONA_STALL_GUARD", 1) == 0;
    static const bool debug = env::text("TONA_STALL_DEBUG") != nullptr;
    static std::mutex win_mu;
    static StallWindow win;
    static const auto t0 = std::chrono::steady_clock::now();
    if (off || g_reduced.load(std::memory_order_relaxed) > 0) return;
    std::lock_guard<std::mutex> lk(win_mu);
    if (g_reduced.load(std::memory_order_relaxed) > 0) return;
    const double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int full = full_expert_threads();
    const int less = runtime_env::vm_threads(full);
    const int procs = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    if (!win.observe(ms, now, take_sample, procs)) {
        if (debug && win.last().ms > 0 && win.last().steal_ticks + win.last().major_faults > 0)
            std::fprintf(stderr, "stall-debug: window %.0f ms steal %lld ticks major %lld -> no\n", win.last().ms,
                         static_cast<long long>(win.last().steal_ticks),
                         static_cast<long long>(win.last().major_faults));
        return;
    }
    if (debug || less >= full) return;
    g_reduced.store(less, std::memory_order_relaxed);
    std::fprintf(stderr,
                 "cpu experts: barrier stalls with host steal (%lld ticks in %.0f ms), %d instead of %d threads from "
                 "now on\n",
                 static_cast<long long>(win.last().steal_ticks), win.last().ms, less, full);
}

void matvec_q8(const MatvecArgs& a) {
#if !defined(_MSC_VER) || defined(__clang__)
    if (use_avx512()) return detail::avx512::matvec_q8(a);
#endif
    detail::avx2::matvec_q8(a);
}

void experts_ffn(const FfnArgs& a, float* y, ExpertScratch& s) {
    s.yfix.resize(static_cast<size_t>(a.nb * a.d));
    experts_ffn_fix(a, s.yfix.data(), s);
    for (int64_t i = 0; i < a.nb * a.d; i++) y[i] = det::from_fix(s.yfix[i]);
}

void experts_ffn_fix(const FfnArgs& a, int64_t* y, ExpertScratch& s) {
    const auto t0 = std::chrono::steady_clock::now();
#if !defined(_MSC_VER) || defined(__clang__)
    if (use_avx512())
        detail::avx512::experts_ffn_fix(a, y, s);
    else
#endif
        detail::avx2::experts_ffn_fix(a, y, s);
    guard_stall(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace tona::cpu
