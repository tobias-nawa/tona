// CPU dequantization of IQ1_S and IQ2_XS, the two types of the Inkling expert tensors that quant.cpp does not carry.
#pragma once

#include <cstdint>

namespace tona {

// ggml type ids as in ggml.h
constexpr uint32_t kTypeIq2Xs = 17, kTypeIq1S = 19;

// Dequantizes n elements (a whole number of 256-weight blocks) of type IQ2_XS or IQ1_S; false for any other type.
// Bit-exact with ggml's dequantize_row_iq2_xs and dequantize_row_iq1_s.
bool dequantize_iq1_xs(uint32_t type, const void* src, float* dst, int64_t n);

}  // namespace tona
