// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/qwen3_embed/q8.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "cpu/team_pool.h"
#include "gguf/quant.h"

namespace tona::qwen3_embed {

void quantize_rows(const float* x, int64_t rows, int64_t k, Q8Rows& out) {
    out.resize(rows, k);
    const int64_t nb = k / kBlock;
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t b = 0; b < nb; b++) {
            const float* v = x + r * k + b * kBlock;
            float amax = 0.0f;
            for (int j = 0; j < kBlock; j++) amax = std::max(amax, std::fabs(v[j]));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            out.d[(size_t)(r * nb + b)] = fp16_to_fp32(fp32_to_fp16(d));
            int8_t* q = &out.q[(size_t)(r * k + b * kBlock)];
            for (int j = 0; j < kBlock; j++) q[j] = (int8_t)std::roundf(v[j] * id);
        }
    }
}

void unpack_q8_0(const TensorInfo& w, int64_t row0, int64_t n, Q8Rows& out) {
    const int64_t k = (int64_t)w.dims[0], nb = k / kBlock;
    if (w.type != 8 || row0 + n > (int64_t)w.dims[1])
        throw std::runtime_error("unpack_q8_0: not a Q8_0 matrix or too many rows");
    out.resize(n, k);
    const auto* blocks = reinterpret_cast<const BlockQ8*>(w.data) + row0 * nb;
    for (int64_t i = 0; i < n * nb; i++) {
        out.d[(size_t)i] = fp16_to_fp32(blocks[i].d);
        std::memcpy(&out.q[(size_t)(i * kBlock)], blocks[i].qs, kBlock);
    }
}

float dot_blocks(const int8_t* qa, const float* da, const int8_t* qw, const float* dw, int64_t n_blocks) {
    float sum = 0.0f;
    for (int64_t b = 0; b < n_blocks; b++) {
        int32_t isum = 0;
        for (int j = 0; j < kBlock; j++) isum += (int32_t)qa[b * kBlock + j] * (int32_t)qw[b * kBlock + j];
        sum = std::fma((float)isum, da[b] * dw[b], sum);
    }
    return sum;
}

void matmul_q8(const Q8Rows& a, const TensorInfo& w, float* out, bool accumulate) {
    const int64_t k = a.k, nb = k / kBlock, n_out = (int64_t)w.dims[1], m = a.rows;
    if (w.type != 8 || (int64_t)w.dims[0] != k)
        throw std::runtime_error("matmul_q8: weight is not Q8_0 of the width of a");
    const auto* blocks = reinterpret_cast<const BlockQ8*>(w.data);
    if (n_out <= 0) return;
    const int nt = static_cast<int>(std::min<int64_t>(cpu::default_threads(), n_out));
    cpu::TeamPool::instance().run(nt, [&](cpu::Team& team) {
        std::vector<int8_t> qw((size_t)k);
        std::vector<float> dw((size_t)nb);
        team.blocks(n_out, [&](int64_t n) {
            for (int64_t b = 0; b < nb; b++) {
                const BlockQ8& blk = blocks[n * nb + b];
                dw[(size_t)b] = fp16_to_fp32(blk.d);
                std::memcpy(&qw[(size_t)(b * kBlock)], blk.qs, kBlock);
            }
            for (int64_t i = 0; i < m; i++) {
                const float v = dot_blocks(&a.q[(size_t)(i * k)], &a.d[(size_t)(i * nb)], qw.data(), dw.data(), nb);
                float& o = out[i * n_out + n];
                o = accumulate ? o + v : v;
            }
        });
    });
}

void matmul_f32_act(const float* a, int64_t m, int64_t k, const TensorInfo& w, float* out, bool accumulate) {
    const int64_t n_out = (int64_t)w.dims[1], row_bytes = type_row_bytes(8, k);
    if (w.type != 8 || (int64_t)w.dims[0] != k)
        throw std::runtime_error("matmul_f32_act: weight is not Q8_0 of the width of a");
    if (n_out <= 0) return;
    const int nt = static_cast<int>(std::min<int64_t>(cpu::default_threads(), n_out));
    cpu::TeamPool::instance().run(nt, [&](cpu::Team& team) {
        std::vector<float> row((size_t)k);
        team.blocks(n_out, [&](int64_t n) {
            dequantize_row(8, w.data + n * row_bytes, row.data(), k);
            for (int64_t i = 0; i < m; i++) {
                double s = 0;
                for (int64_t c = 0; c < k; c++) s += (double)row[(size_t)c] * a[i * k + c];
                float& o = out[i * n_out + n];
                o = accumulate ? o + (float)s : (float)s;
            }
        });
    });
}

}  // namespace tona::qwen3_embed
