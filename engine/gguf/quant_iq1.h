// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU dequantization of IQ1_S, IQ1_M and IQ2_XS, the types that quant.cpp does not carry.
#pragma once

#include <cstdint>

namespace tona {

// ggml type ids as in ggml.h
constexpr uint32_t kTypeIq2Xs = 17, kTypeIq1S = 19, kTypeIq1M = 29;

// Dequantizes n elements (a whole number of 256-weight blocks) of type IQ2_XS, IQ1_S or IQ1_M; false for any other
// type. Bit-exact with ggml's dequantize_row_iq2_xs, dequantize_row_iq1_s and dequantize_row_iq1_m.
bool dequantize_iq1_xs(uint32_t type, const void* src, float* dst, int64_t n);

}  // namespace tona
