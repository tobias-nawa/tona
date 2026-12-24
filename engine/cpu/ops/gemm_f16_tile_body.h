// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The tile loops of gemm_f16.cpp and gemm_f16_avx2.cpp. Included by both, inside their anonymous namespace, after they
// define unpack_f16_row() and dot_mr4_nr4(): each unit then holds its own copy with internal linkage, so the linker can
// never take the copy compiled for AVX2 into the unit that runs on any CPU. Nothing here uses a standard library
// template for the same reason.
// Needs <cstdint>, <cstdlib>, <cstring> and cpu/ops/gemm_f16_kernels.h.

// Zeroed scratch rows of one tile, kept per thread.
struct Scratch {
    float* p = nullptr;
    size_t cap = 0;
    Scratch() = default;
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch() { std::free(p); }
    float* zeroed(size_t n) {
        if (n > cap) {
            std::free(p);
            p = nullptr;
            cap = 0;
            p = static_cast<float*>(std::malloc(n * sizeof(float)));
            if (p == nullptr) detail::gemm_scratch_failed();
            cap = n;
        }
        if (n == 0) return p;  // no buffer was needed; memset of a null pointer is undefined even for 0 bytes
        std::memset(p, 0, n * sizeof(float));
        return p;
    }
};

struct TileOut {
    float* base = nullptr;
    int64_t n_stride = 0;
    const float* bias = nullptr;
    bool accumulate = false;
};

void store_tile_vals(const float vals[4][4], int64_t mr, int64_t nr, const TileOut& dst_info) {
    for (int64_t mi = 0; mi < mr; ++mi) {
        float* dst = dst_info.base + mi * dst_info.n_stride;
        for (int64_t r = 0; r < nr; ++r) {
            if (dst_info.accumulate) {
                dst[r] += vals[mi][r];
            } else {
                dst[r] = dst_info.bias ? (vals[mi][r] + dst_info.bias[r]) : vals[mi][r];
            }
        }
    }
}

void run_f16_tile(const GemmF16Args& args, int64_t n0, int64_t nr) {
    thread_local Scratch scratch;
    float* w_tile = scratch.zeroed(static_cast<size_t>(4 * args.k));
    for (int64_t r = 0; r < nr; ++r) {
        unpack_f16_row(args.w + (n0 + r) * args.k, w_tile + r * args.k, args.k);
    }
    const float* bias_tile = args.bias ? (args.bias + n0) : nullptr;
    for (int64_t m0 = 0; m0 < args.m; m0 += 4) {
        const int64_t mr = (args.m - m0 < 4 ? args.m - m0 : 4);
        float vals[4][4] = {};
        dot_mr4_nr4(args.a + m0 * args.k, w_tile, args.k, mr, vals);
        store_tile_vals(vals, mr, nr, TileOut{args.out + m0 * args.n + n0, args.n, bias_tile, args.accumulate});
    }
}

void run_f32_tile(const GemmF32Args& args, int64_t n0, int64_t nr) {
    thread_local Scratch scratch;
    const float* w_ptr = args.w + n0 * args.k;
    if (nr < 4) {
        float* w_pad = scratch.zeroed(static_cast<size_t>(4 * args.k));
        std::memcpy(w_pad, w_ptr, static_cast<size_t>(nr * args.k) * sizeof(float));
        w_ptr = w_pad;
    }
    const float* bias_tile = args.bias ? (args.bias + n0) : nullptr;
    for (int64_t m0 = 0; m0 < args.m; m0 += 4) {
        const int64_t mr = (args.m - m0 < 4 ? args.m - m0 : 4);
        float vals[4][4] = {};
        dot_mr4_nr4(args.a + m0 * args.k, w_ptr, args.k, mr, vals);
        store_tile_vals(vals, mr, nr, TileOut{args.out + m0 * args.n + n0, args.n, bias_tile, args.accumulate});
    }
}
