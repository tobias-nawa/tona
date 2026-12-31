// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/ops/gemm_q8.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "cpu/team_pool.h"
#include "cpu/x86_features.h"
#include "gguf/quant.h"

// gemm_q8_avx512.cpp is compiled with -mavx512vnni (GCC and clang, also clang on Windows); MSVC defines no
// __AVX512VNNI__ for it, so that file stays empty there
#if !defined(_MSC_VER) || defined(__clang__)
#define TONA_Q8_AVX512_COMPILED 1
#else
#define TONA_Q8_AVX512_COMPILED 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#include <immintrin.h>
#define TONA_AUDIO_HAS_AVX2 1
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define TONA_AUDIO_HAS_NEON 1
#endif

namespace tona::cpu::ops {

namespace {

constexpr int64_t kTileN = 4;

int32_t dot_block_scalar(const int8_t* qa, const int8_t* qw) {
    int32_t sum = 0;
    for (int j = 0; j < kQ8Block; ++j) {
        sum += static_cast<int32_t>(qa[j]) * static_cast<int32_t>(qw[j]);
    }
    return sum;
}

#ifdef TONA_AUDIO_HAS_AVX2
int32_t dot_block_avx2(const int8_t* qa, const int8_t* qw) {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qa));
    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qw));
    // Weights can contain -128 in GGUF Q8_0, while activations are clamped to [-127, 127].
    // Passing vw to abs yields unsigned 128 without overflow and sign(va, vw) stays in [-127, 127].
    const __m256i uw = _mm256_abs_epi8(vw);
    const __m256i sa = _mm256_sign_epi8(va, vw);
    const __m256i p16 = _mm256_maddubs_epi16(uw, sa);
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    const __m128i lo = _mm256_castsi256_si128(p32);
    const __m128i hi = _mm256_extracti128_si256(p32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

#ifdef TONA_AUDIO_HAS_NEON
int32_t dot_block_neon(const int8_t* qa, const int8_t* qw) {
    int32x4_t acc = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_s32(acc, vld1q_s8(qa), vld1q_s8(qw));
    acc = vdotq_s32(acc, vld1q_s8(qa + 16), vld1q_s8(qw + 16));
#else
    for (int off = 0; off < kQ8Block; off += 16) {
        const int8x16_t a = vld1q_s8(qa + off);
        const int8x16_t b = vld1q_s8(qw + off);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
        acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
    }
#endif
    return vaddvq_s32(acc);
}
#endif

using BlockDotFn = int32_t (*)(const int8_t*, const int8_t*);

void run_tile_generic(const GemmQ8Args& args, const BlockQ8_0* w_blocks, int64_t n0, int64_t nr, BlockDotFn dot_fn) {
    const Q8Matrix& a = *args.a;
    const int64_t nb = a.k / kQ8Block;
    const int64_t n_out = static_cast<int64_t>(args.w->dims[1]);
    thread_local std::vector<int8_t> qw_buf;
    thread_local std::vector<float> dw_buf;
    qw_buf.resize(static_cast<size_t>(nr * nb * kQ8Block));
    dw_buf.resize(static_cast<size_t>(nr * nb));
    for (int64_t r = 0; r < nr; ++r) {
        const BlockQ8_0* src = w_blocks + (n0 + r) * nb;
        for (int64_t b = 0; b < nb; ++b) {
            dw_buf[static_cast<size_t>(r * nb + b)] = fp16_to_fp32(src[b].d);
            std::memcpy(qw_buf.data() + static_cast<size_t>((r * nb + b) * kQ8Block), src[b].qs, kQ8Block);
        }
    }
    for (int64_t m = 0; m < a.rows; ++m) {
        const int8_t* qa = a.q.data() + static_cast<size_t>(m * a.k);
        const float* da = a.d.data() + static_cast<size_t>(m * nb);
        float* out_row = args.out + m * n_out + n0;
        for (int64_t r = 0; r < nr; ++r) {
            const int8_t* qw = qw_buf.data() + static_cast<size_t>(r * nb * kQ8Block);
            const float* dw = dw_buf.data() + static_cast<size_t>(r * nb);
            float acc = 0.0f;
            for (int64_t b = 0; b < nb; ++b) {
                const int32_t dot = dot_fn(qa + b * kQ8Block, qw + b * kQ8Block);
                acc = std::fma(static_cast<float>(dot), da[b] * dw[b], acc);
            }
            if (args.accumulate) {
                out_row[r] += acc;
            } else {
                out_row[r] = args.bias ? (acc + args.bias[n0 + r]) : acc;
            }
        }
    }
}

Q8Kernel resolve_kernel(Q8Kernel req) {
    if (req != Q8Kernel::Auto) return req;
    if (has_q8_avx512_vnni()) return Q8Kernel::Avx512Vnni;
    if (has_q8_avx2()) return Q8Kernel::Avx2;
#ifdef TONA_AUDIO_HAS_NEON
    return Q8Kernel::Neon;
#else
    return Q8Kernel::Scalar;
#endif
}

void run_tile(const GemmQ8Args& args, const BlockQ8_0* w_blocks, int64_t n0, int64_t nr, Q8Kernel kind) {
#if (defined(__x86_64__) || defined(_M_X64)) && TONA_Q8_AVX512_COMPILED
    if (kind == Q8Kernel::Avx512Vnni && has_q8_avx512_vnni()) {
        detail::gemm_q8_tile_avx512(args, w_blocks, n0, nr);
        return;
    }
#endif
#ifdef TONA_AUDIO_HAS_AVX2
    if (kind == Q8Kernel::Avx2) {
        run_tile_generic(args, w_blocks, n0, nr, dot_block_avx2);
        return;
    }
#endif
#ifdef TONA_AUDIO_HAS_NEON
    if (kind == Q8Kernel::Neon) {
        run_tile_generic(args, w_blocks, n0, nr, dot_block_neon);
        return;
    }
#endif
    run_tile_generic(args, w_blocks, n0, nr, dot_block_scalar);
}

void quantize_row(const float* src, int64_t k, int8_t* dst_q, float* dst_d) {
    const int64_t nb = k / kQ8Block;
    for (int64_t b = 0; b < nb; ++b) {
        const float* v = src + b * kQ8Block;
        float amax = 0.0f;
        bool finite = true;
        for (int j = 0; j < kQ8Block; ++j) {
            if (!std::isfinite(v[j])) {
                finite = false;
                break;
            }
            amax = std::max(amax, std::fabs(v[j]));
        }
        const float d = finite ? (amax / 127.0f) : 0.0f;
        const float id = (d > 0.0f && std::isfinite(d)) ? (1.0f / d) : 0.0f;
        int8_t* q = dst_q + b * kQ8Block;
        if (!finite || !(d > 0.0f) || !std::isfinite(id)) {
            dst_d[b] = 0.0f;
            std::memset(q, 0, kQ8Block);
            continue;
        }
        dst_d[b] = fp16_to_fp32(fp32_to_fp16(d));
        for (int j = 0; j < kQ8Block; ++j) {
            const float scaled = std::clamp(v[j] * id, -127.0f, 127.0f);
            const int qv = static_cast<int>(std::lroundf(scaled));
            q[j] = static_cast<int8_t>(std::clamp(qv, -127, 127));
        }
    }
}

}  // namespace

bool has_q8_avx512_vnni() {
#if (defined(__x86_64__) || defined(_M_X64)) && TONA_Q8_AVX512_COMPILED
    static const bool supported = detect_avx512().q8();
    return supported;
#else
    return false;
#endif
}

bool has_q8_avx2() {
#ifdef TONA_AUDIO_HAS_AVX2
    return true;
#else
    return false;
#endif
}

void quantize_f32_to_q8(const float* x, int64_t rows, int64_t k, Q8Matrix& out, int n_threads) {
    if (k <= 0 || (k % kQ8Block) != 0) {
        throw std::invalid_argument("quantize_f32_to_q8: width k must be a positive multiple of 32");
    }
    out.resize(rows, k);
    const int64_t nb = k / kQ8Block;
    const int nt = (rows >= 16 && n_threads > 1) ? std::min<int>(n_threads, static_cast<int>(rows)) : 1;
    if (nt <= 1) {
        for (int64_t r = 0; r < rows; ++r) {
            quantize_row(x + r * k, k, out.q.data() + r * k, out.d.data() + r * nb);
        }
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(rows, [&](int64_t r) { quantize_row(x + r * k, k, out.q.data() + r * k, out.d.data() + r * nb); });
    });
}

void gemm_q8_0(const GemmQ8Args& args) {
    if (!args.a || !args.w || !args.out) {
        throw std::invalid_argument("gemm_q8_0: null argument");
    }
    const Q8Matrix& a = *args.a;
    const TensorInfo& w = *args.w;
    if (w.type != 8 || w.dims.size() < 2 || static_cast<int64_t>(w.dims[0]) != a.k) {
        throw std::invalid_argument("gemm_q8_0: weight must be Q8_0 with dims[0] == a.k");
    }
    if (a.rows == 0) return;
    const int64_t n_out = static_cast<int64_t>(w.dims[1]);
    const int64_t n_tiles = (n_out + kTileN - 1) / kTileN;
    const auto* w_blocks = reinterpret_cast<const BlockQ8_0*>(w.data);
    const Q8Kernel kind = resolve_kernel(args.kernel);
    const int64_t work = a.rows * a.k * n_out;
    const int nt = (args.n_threads > 1 && work >= 131072 && n_tiles > 1)
                       ? std::min<int>(args.n_threads, static_cast<int>(n_tiles))
                       : 1;
    if (nt <= 1) {
        for (int64_t t = 0; t < n_tiles; ++t) {
            const int64_t n0 = t * kTileN;
            run_tile(args, w_blocks, n0, std::min(kTileN, n_out - n0), kind);
        }
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(n_tiles, [&](int64_t t) {
            const int64_t n0 = t * kTileN;
            run_tile(args, w_blocks, n0, std::min(kTileN, n_out - n0), kind);
        });
    });
}

void linear_q8_0(const LinearQ8Args& args) {
    if (!args.w || args.w->dims.size() < 2) throw std::invalid_argument("linear_q8_0: weight must be 2D");
    const int64_t k = static_cast<int64_t>(args.w->dims[0]);
    Q8Matrix local_q;
    Q8Matrix& q_act = args.scratch ? *args.scratch : local_q;
    quantize_f32_to_q8(args.x, args.m, k, q_act, args.n_threads);
    gemm_q8_0(GemmQ8Args{&q_act, args.w, args.bias, args.out, args.n_threads, false, Q8Kernel::Auto});
}

void linear_q8_0(const float* x, int64_t m, const TensorInfo& w, const float* bias, float* out, int n_threads) {
    linear_q8_0(LinearQ8Args{x, m, &w, bias, out, n_threads, nullptr});
}

}  // namespace tona::cpu::ops
