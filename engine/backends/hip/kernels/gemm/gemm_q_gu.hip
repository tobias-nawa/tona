// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Gate and up GEMM of the experts with the SwiGLU in the epilogue (kernel: gemm_q4k_gu_dev.h).
// gemm_q_dev.h holds the kernels of every format as templates in an unnamed namespace; this unit instantiates one
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "backends/hip/kernels/gemm/gemm_q4k_gu_dev.h"
#pragma clang diagnostic pop

namespace tona::gpu {

namespace {

constexpr uint32_t GGML_Q4_K = 12;

struct GuLaunch {
    GuArgs a{};
    int tiles = 0, next = 0;
    bool wide = false;
};

// Up to GEMM_Q_MAX_SEGS non-empty segments from segs[first]; the 128-token tile when the mean tokens per segment
// reaches the threshold of gemm_q (wide_min)
GuLaunch collect_gu(const GemmQGuSeg* segs, int nseg, int first) {
    GuLaunch l;
    int i = first;
    int64_t tokens = 0;
    for (; i < nseg && l.a.nseg < GEMM_Q_MAX_SEGS; i++) {
        const GemmQGuSeg& s = segs[i];
        if (s.t <= 0 || s.n <= 0) continue;
        if (s.k % BK2 || s.ldx % 8 || reinterpret_cast<uintptr_t>(s.x) % 16)
            throw std::runtime_error(std::format("gemm_q_gu: K = {} or alignment does not fit", s.k));
        l.a.s[l.a.nseg++] = s;
        tokens += s.t;
    }
    l.wide = wide_min() > 0 && l.a.nseg > 0 && tokens >= (int64_t)wide_min() * l.a.nseg;
    const int tt = l.wide ? 2 * QT : QT;
    for (int k = 0; k < l.a.nseg; k++) {
        l.a.tile0[k] = l.tiles;
        l.tiles += ((l.a.s[k].t + tt - 1) / tt) * ((l.a.s[k].n + GU_COLS - 1) / GU_COLS);
    }
    l.a.tile0[l.a.nseg] = l.tiles;
    l.next = i;
    return l;
}

}  // namespace

bool gemm_q_gu_ok(uint32_t gate_type, uint32_t up_type, int n, int k) {
    static const bool off = tona::env::flag("TONA_GEMMQ_GU_OFF") || tona::env::flag("TONA_GEMMQ_LEGACY");
    return !off && gate_type == GGML_Q4_K && up_type == GGML_Q4_K && n > 0 && k % BK2 == 0 && gemm_q_is_gfx12();
}

void gemm_q_gu(const GemmQGuSeg* segs, int nseg, hipStream_t stream) {
    for (int i0 = 0; i0 < nseg;) {
        const GuLaunch l = collect_gu(segs, nseg, i0);
        i0 = l.next;
        if (l.tiles == 0) continue;
        if (l.wide)
            k_gemm_q4k_gu<2 * QT><<<l.tiles, GU_THREADS, 0, stream>>>(l.a);
        else
            k_gemm_q4k_gu<QT><<<l.tiles, GU_THREADS, 0, stream>>>(l.a);
        HIPCHECK(hipGetLastError());
    }
}

}  // namespace tona::gpu
