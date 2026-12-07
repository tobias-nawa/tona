// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Time of the CUDA decode attention kernels over split count, context, pass width and head layout, as CSV on stdout:
// the data the split formula is fitted on one GPU and checked on another
// (research/measurements/2026-12-01-cuda-attn-splits-calibration.md). Usage: tona-attn-sweep [--max-ctx N]   (no model:
// private buffers, a few seconds)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

#include "backends/cuda/attn_calib.h"

using tona::cuda::AttnBench;
using tona::cuda::AttnKind;
using tona::cuda::AttnShape;

namespace {

void row(const char* kind, AttnBench& b, const AttnShape& s, int ctx, int nb, int splits) {
    std::printf("%s,%d,%d,%d,%d,%d,%d,%.6f\n", kind, s.n_head, s.n_kv, s.head_dim, ctx, nb, splits,
                b.ms(ctx, nb, splits));
    std::fflush(stdout);
}

void dense(const char* name, AttnKind kind, int hd, int max_ctx) {
    constexpr int kGroup = 8;
    for (const int n_kv : {1, 2, 4, 8}) {
        const int n_head = n_kv * kGroup;
        const AttnShape shape{n_head, n_kv, hd, max_ctx + 8};
        AttnBench b(kind, shape);
        for (const int ctx : {512, 2048, 8192, 16384, 32768}) {
            if (ctx > max_ctx) continue;
            for (const int nb : {1, 4, 8})
                for (const int splits : {8, 16, 32, 64, 128, 256}) row(name, b, shape, ctx, nb, splits);
        }
    }
}

void sparse(int max_ctx) {
    constexpr int kHeads = 24, kKv = 2, kHd = 256;
    const AttnShape shape{kHeads, kKv, kHd, max_ctx + 8};
    AttnBench b(AttnKind::Qsa256, shape);
    for (const int ctx : {4096, 16384}) {
        if (ctx > max_ctx) continue;
        for (const int nb : {1, 4, 8})
            for (const int splits : {4, 8, 16, 32, 64, 128}) row("qsa256", b, shape, ctx, nb, splits);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int max_ctx = 32768;
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--max-ctx")) max_ctx = std::atoi(argv[i + 1]);
    try {
        const tona::cuda::GpuLimits d = tona::cuda::gpu_limits();
        std::printf("# device sms=%d bandwidth_gbs=%.1f l2_mb=%d\n", d.sms, d.bandwidth_gbs, d.l2_mb);
        std::printf("kind,n_head,n_kv,head_dim,ctx,nb,splits,ms\n");
        dense("dense256", AttnKind::Dense256, 256, max_ctx);
        dense("dense128", AttnKind::Dense128, 128, max_ctx);
        sparse(max_ctx);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tona-attn-sweep: %s\n", e.what());
        return 1;
    }
    return 0;
}
