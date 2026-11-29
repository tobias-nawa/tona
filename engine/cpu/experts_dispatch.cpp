// Runtime CPUID dispatch for CPU experts: picks AVX-512 (Zen 4/5, Ice Lake+) when supported, otherwise the
// bit-identical AVX2 (x86-64-v3) fallback. On a native -march=znver5 build the check constant-folds to true.
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <string_view>

#include "backend/env.h"
#include "backend/runtime_env.h"
#include "cpu/detmath.h"
#include "cpu/experts.h"
#include "cpu/experts_internal.h"

namespace tona::cpu {

namespace {

bool detect_avx512_experts() {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && \
    defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
    return true;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi");
#endif
}

bool use_avx512() {
    static const bool enabled = [] {
        if (const char* simd = env::text("TONA_CPU_SIMD"); simd && std::string_view(simd) == "avx2") return false;
        return detect_avx512_experts();
    }();
    return enabled;
}

}  // namespace

bool has_avx512_experts() {
    static const bool supported = detect_avx512_experts();
    return supported;
}

int64_t row_bytes(uint32_t type, int64_t n) { return detail::row_bytes_of(type, n); }

bool expert_type_supported(uint32_t type) {
    return type == 16 || type == 17 || type == 19 || type == 22 || type == 18 || type == 21 || type == 23 ||
           type == 20 || type == 42 || type == 12 || type == 14;
}

void quantize_q8(const float* x, int64_t n, int8_t* q, Q8Meta* m) {
    for (int64_t b = 0; b < n / 32; b++) {
        float amax = 0;
        for (int k = 0; k < 32; k++) amax = std::max(amax, std::fabs(x[b * 32 + k]));
        const float d = amax / 127.0f;
        int s0 = 0, s1 = 0;
        for (int k = 0; k < 32; k++) {
            const int qi = d > 0 ? static_cast<int>(std::rint(x[b * 32 + k] / d)) : 0;
            q[b * 32 + k] = static_cast<int8_t>(qi);
            (k < 16 ? s0 : s1) += qi;
        }
        m[b] = {d, static_cast<int16_t>(s0), static_cast<int16_t>(s1)};
    }
}

// Threads of the experts: OMP_NUM_THREADS, which main() sets to the physical cores unless a launcher or the user chose
// (backend/runtime_env.h). Without it (tests, tools that do not restart) also the physical cores: with SMT, 12 instead
// of 6 threads on the 9600X made the experts slower. The planner's 60 us per CPU expert (backend/cpu_cost.h) was
// measured at 6 threads on the 9600X (6 physical cores); on the 9950X the engine runs 16 and the constant has not been
// re-fitted (research/measurements/2026-11-17-omp-threads.md measured decode +1.3 to +4.3 % with 16 against 6 threads).
int expert_threads() {
    static const int n = [] {
        if (env::text("OMP_NUM_THREADS")) return omp_get_max_threads();
        return runtime_env::detect_physical_cores();
    }();
    return n;
}

void matvec_q8(const MatvecArgs& a) {
    if (use_avx512()) return detail::avx512::matvec_q8(a);
    detail::avx2::matvec_q8(a);
}

void experts_ffn(const FfnArgs& a, float* y, ExpertScratch& s) {
    s.yfix.resize(static_cast<size_t>(a.nb * a.d));
    experts_ffn_fix(a, s.yfix.data(), s);
    for (int64_t i = 0; i < a.nb * a.d; i++) y[i] = det::from_fix(s.yfix[i]);
}

void experts_ffn_fix(const FfnArgs& a, int64_t* y, ExpertScratch& s) {
    if (use_avx512()) return detail::avx512::experts_ffn_fix(a, y, s);
    detail::avx2::experts_ffn_fix(a, y, s);
}

}  // namespace tona::cpu
