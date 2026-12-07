// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unpacking of IQ2_XS and IQ1_S weights to f16 and E4M3 (Inkling); a unit of its own so that the machine code of the
// Bolt units does not move (kernels: gpu/gemm_dequant_dev.h). The unpackers of the other formats stay unused in this
// unit
#pragma clang diagnostic ignored "-Wunused-function"

#include "backends/hip/kernels/gemm/gemm_dequant_dev.h"
#include "backends/hip/kernels/gemm/gemm_q_inkling.h"

namespace tona::gpu {

namespace {

template <>
__device__ void deq_sub<17>(const uint8_t* row, int sub, float* o) {  // IQ2_XS, 74 bytes per 256
    const uint8_t* b = row + (sub / 8) * 74;
    const int ib = sub % 8;
    const uint8_t sc = b[66 + ib];
    const float d = h2f(b);
    for (int l = 0; l < 4; l++) {
        const uint32_t q = u16(b + 2 + 8 * ib + 2 * l);
        const float db = d * (0.5f + (float)((l < 2 ? sc : sc >> 4) & 0xf)) * 0.25f;
        const uint8_t sg = d_ksigns[q >> 9];
        const uint8_t* grid = reinterpret_cast<const uint8_t*>(&d_iq2xs_grid.v[q & 511]);
        for (int j = 0; j < 8; j++) o[8 * l + j] = db * (float)grid[j] * ((sg >> j) & 1 ? -1.0f : 1.0f);
    }
}
template <>
__device__ void deq_sub<19>(const uint8_t* row, int sub, float* o) {  // IQ1_S, 50 bytes per 256
    const uint8_t* b = row + (sub / 8) * 50;
    const int ib = sub % 8;
    const uint32_t qh = u16(b + 34 + 2 * ib);
    const float dl = h2f(b) * (float)(2 * ((qh >> 12) & 7) + 1);
    const float delta = qh & 0x8000 ? -0.125f : 0.125f;
    for (int l = 0; l < 4; l++) {
        const uint16_t p = d_iq1s_pack.v[b[2 + 4 * ib + l] | (((qh >> 3 * l) & 7) << 8)];
        for (int j = 0; j < 8; j++) o[8 * l + j] = dl * ((float)((int)((p >> (2 * j)) & 3u) - 1) + delta);
    }
}
template <>
__device__ void deq_sub<29>(const uint8_t* row, int sub, float* o) {  // IQ1_M, 56 bytes per 256
    const uint8_t* b = row + (sub / 8) * 56;
    const int ib = sub % 8;
    const uint32_t s0 = u16(b + 48), s1 = u16(b + 50), s2 = u16(b + 52), s3 = u16(b + 54);
    const uint16_t d16 = (uint16_t)((s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u));
    const float d = h2f(reinterpret_cast<const uint8_t*>(&d16));
    const uint32_t sc = u16(b + 48 + 2 * (ib >> 1)) >> (6 * (ib & 1));
    const float dl[2] = {d * (float)(1 + 2 * (int)(sc & 7u)), d * (float)(1 + 2 * (int)((sc >> 3) & 7u))};
    const uint8_t* qs = b + 4 * ib;
    const uint8_t* qh = b + 32 + 2 * ib;
    const uint32_t idx[4] = {(uint32_t)(qs[0] | ((qh[0] << 8) & 0x700)), (uint32_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                             (uint32_t)(qs[2] | ((qh[1] << 8) & 0x700)), (uint32_t)(qs[3] | ((qh[1] << 4) & 0x700))};
    const float delta[4] = {qh[0] & 0x08 ? -0.125f : 0.125f, qh[0] & 0x80 ? -0.125f : 0.125f,
                            qh[1] & 0x08 ? -0.125f : 0.125f, qh[1] & 0x80 ? -0.125f : 0.125f};
    for (int l = 0; l < 4; l++) {
        const uint16_t p = d_iq1s_pack.v[idx[l]];
        for (int j = 0; j < 8; j++) o[8 * l + j] = dl[l / 2] * ((float)((int)((p >> (2 * j)) & 3u) - 1) + delta[l]);
    }
}
constexpr DequantFormat FORMATS[] = {
    {17, launch_dequant<17>, launch_dequant_fp8<17>},
    {19, launch_dequant<19>, launch_dequant_fp8<19>},
    {29, launch_dequant<29>, launch_dequant_fp8<29>},
};

}  // namespace

void dequant_inkling_multi(const DequantShape& d, const void* const* w, _Float16* const* out, int n,
                           hipStream_t stream) {
    upload_tables();
    if (!dequant_multi_in(FORMATS, d, w, out, n, stream))
        throw std::runtime_error(std::format("dequant_f16: no kernel for type {}", d.type));
}

void dequant_inkling_fp8(const DequantShape& d, const void* w, uint8_t* out, float* scale, hipStream_t stream) {
    upload_tables();
    if (!dequant_fp8_in(FORMATS, d, w, out, scale, stream))
        throw std::runtime_error(std::format("dequant_fp8: no kernel for type {}", d.type));
}

}  // namespace tona::gpu
