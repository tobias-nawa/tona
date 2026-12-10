// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared types and runtime-dispatch declarations for cpu/experts (AVX-512 and AVX2 implementations). Internal to cpu/.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "cpu/experts/experts.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define TONA_ALWAYS_INLINE __forceinline
#else
#define TONA_ALWAYS_INLINE [[gnu::always_inline]] inline
#endif

namespace tona::cpu::detail {

// Metadata of x per sub-block as float fields (padded to 8), once per call instead of per row; writing them scalar
// and reading them as a vector right away stalled store forwarding
inline constexpr int kMaxSubs = 128;
inline constexpr int64_t kChunk = 16;  // rows per work chunk

struct XMeta {
    alignas(32) float d[kMaxSubs], s0[kMaxSubs], s1[kMaxSubs];
};

// std::vector<uint8_t> only guarantees 16-byte alignment; XMeta needs 32/64-byte alignment for aligned vector stores
inline XMeta* align_xmeta(uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    return reinterpret_cast<XMeta*>((addr + 63u) & ~uintptr_t{63});
}

// A matvec over the rows [r0, r1) of nb vectors, with x metadata already expanded to XMeta
struct MatvecJob {
    uint32_t type;
    const uint8_t* w;
    int64_t row_bytes, in, r0, r1;
    const int8_t* xq;
    const XMeta* xm;
    int64_t xs;
    int nb;
    uint32_t mask;
    float* y;
    int64_t ys;
    int64_t y_row_off = 0;  // row index subtracted from r when indexing y (avoids out-of-bounds y - r0 pointer)
};

// State shared by the three parallel stages of experts_ffn_fix
struct FfnCtx {
    FfnCtx(const FfnArgs& args, ExpertScratch& scratch, int64_t* out)
        : a(args),
          s(scratch),
          xa(align_xmeta(scratch.xa.data())),
          y(out),
          mask(args.E.size(), 0),
          ne(static_cast<int>(args.E.size())) {}

    XMeta xx[8];  // metadata of x, once per layer (left uninitialized, filled by build_xmeta)
    const FfnArgs& a;
    ExpertScratch& s;
    XMeta* xa;  // metadata of the activations per (expert, token), after rounding
    int64_t* y;
    std::vector<uint32_t> mask;  // per expert: tokens that use it
    int ne;
};

inline void build_xmeta(const Q8Meta* m, int64_t subs, XMeta& o) {
    for (int64_t j = 0; j < (subs + 7) / 8 * 8; j++) {
        const bool in_row = j < subs;
        o.d[j] = in_row ? m[j].d : 0.0f;
        o.s0[j] = in_row ? static_cast<float>(m[j].s0) : 0.0f;
        o.s1[j] = in_row ? static_cast<float>(m[j].s1) : 0.0f;
    }
}

// K-quant rows hold whole blocks of 256 values; a row that does not would read past its end
inline int64_t k_quant_row_bytes(int64_t n, int64_t block_bytes) {
    if (n < 0 || n % 256 != 0) throw std::runtime_error("cpu::experts: a K-quant row is not a multiple of 256 values");
    return n / 256 * block_bytes;
}

inline int64_t row_bytes_of(uint32_t type, int64_t n) {
    switch (type) {
        case 16:
            return k_quant_row_bytes(n, 66);
        case 17:
            return k_quant_row_bytes(n, 74);
        case 19:
            return k_quant_row_bytes(n, 50);
        case 29:
            return k_quant_row_bytes(n, 56);
        case 22:
            return k_quant_row_bytes(n, 82);
        case 18:
            return k_quant_row_bytes(n, 98);
        case 21:
            return k_quant_row_bytes(n, 110);
        case 23:
            return k_quant_row_bytes(n, 136);
        case 20:
            return n / 32 * 18;
        case 42:
            return n / 64 * 18;
        case 12:
            return k_quant_row_bytes(n, 144);
        case 14:
            return k_quant_row_bytes(n, 210);
        default:
            break;
    }
    throw std::runtime_error("cpu::experts: format not supported");
}

// Throws if matvec_q8 could throw: a throw inside the OpenMP region ends in std::terminate
inline void check_ffn_args(const FfnArgs& a) {
    if (a.nb < 1 || a.nb > 8 || a.d % 64 || a.ff % 64 || a.d / 32 > kMaxSubs || a.ff / 32 > kMaxSubs)
        throw std::runtime_error("cpu::experts_ffn: shapes do not fit");
    for (const ExpertW& X : a.E)
        (void)(X.gate ? row_bytes_of(X.t_gate, a.d) : 0), (void)row_bytes_of(X.t_up, a.d),
            (void)row_bytes_of(X.t_down, a.ff);
}

namespace avx512 {
void matvec_q8(const MatvecArgs& a);
void experts_ffn_fix(const FfnArgs& a, int64_t* y, ExpertScratch& s);
}  // namespace avx512

namespace avx2 {
void matvec_q8(const MatvecArgs& a);
void experts_ffn_fix(const FfnArgs& a, int64_t* y, ExpertScratch& s);
}  // namespace avx2

}  // namespace tona::cpu::detail
