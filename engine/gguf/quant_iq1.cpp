// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "gguf/quant_iq1.h"

#include <cstring>

#include "gguf/quant.h"
#include "gguf/quant_tables.h"
#include "gguf/quant_tables_iq1s.h"
#include "gguf/quant_tables_iq2xs.h"

namespace tona {

namespace {

constexpr int QK_K = 256;
constexpr float IQ1S_DELTA = 0.125f;  // ggml: a shift of the ternary grid, sign in qh bit 15

struct BlockIQ2XS {
    uint16_t d;
    uint16_t qs[QK_K / 8];
    uint8_t scales[QK_K / 32];
};
struct BlockIQ1S {
    uint16_t d;
    uint8_t qs[QK_K / 8];
    uint16_t qh[QK_K / 32];
};
// IQ1_M has no d of its own: the four high nibbles of the 16-bit scale words hold the f16 super-scale
struct BlockIQ1M {
    uint8_t qs[QK_K / 8];
    uint8_t qh[QK_K / 16];
    uint16_t scales[QK_K / 64];
};
static_assert(sizeof(BlockIQ2XS) == 74 && sizeof(BlockIQ1S) == 50 && sizeof(BlockIQ1M) == 56);

void deq_iq2_xs(const BlockIQ2XS* x, float* y, int64_t k) {
    for (int64_t i = 0; i < k / QK_K; i++) {
        const float d = fp16_to_fp32(x[i].d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const float db[2] = {d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f,
                                 d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f};
            for (int l = 0; l < 4; ++l) {
                const uint16_t q = x[i].qs[4 * ib32 + l];
                const auto* grid = reinterpret_cast<const uint8_t*>(tables::iq2xs_grid + (q & 511));
                const uint8_t signs = tables::ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & tables::kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

void deq_iq1_s(const BlockIQ1S* x, float* y, int64_t k) {
    for (int64_t i = 0; i < k / QK_K; i++) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs = x[i].qs;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const uint16_t qh = x[i].qh[ib];
            const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
            const float delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const auto* grid =
                    reinterpret_cast<const int8_t*>(tables::iq1s_grid + (qs[l] | (((qh >> 3 * l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) y[j] = dl * ((float)grid[j] + delta);
                y += 8;
            }
            qs += 4;
        }
    }
}

void deq_iq1_m(const BlockIQ1M* x, float* y, int64_t k) {
    for (int64_t i = 0; i < k / QK_K; i++) {
        const uint16_t* sc = x[i].scales;
        const uint16_t scale16 =
            (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float d = fp16_to_fp32(scale16);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl[2] = {d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1),
                                 d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1)};
            const uint16_t idx[4] = {
                (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700)), (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700)), (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700))};
            const float delta[4] = {qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA,
                                    qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA};
            for (int l = 0; l < 4; ++l) {
                const auto* grid = reinterpret_cast<const int8_t*>(tables::iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl[l / 2] * ((float)grid[j] + delta[l]);
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

}  // namespace

bool dequantize_iq1_xs(uint32_t type, const void* src, float* dst, int64_t n) {
    if (type == kTypeIq2Xs) return deq_iq2_xs(static_cast<const BlockIQ2XS*>(src), dst, n), true;
    if (type == kTypeIq1S) return deq_iq1_s(static_cast<const BlockIQ1S*>(src), dst, n), true;
    if (type == kTypeIq1M) return deq_iq1_m(static_cast<const BlockIQ1M*>(src), dst, n), true;
    return false;
}

}  // namespace tona
