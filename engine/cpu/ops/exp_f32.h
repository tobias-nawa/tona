// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// expf over an array. On x86 with AVX-512 it runs the algorithm of glibc's expf (Szabolcs Nagy, ARM optimized routines,
// MIT: 32-entry table of 2^(i/32), cubic polynomial, double arithmetic with fused multiply-adds) sixteen lanes at a
// time and returns exactly the floats that glibc 2.43's __expf_fma returns, which the scalar loop it replaces called;
// inputs beyond the range of the fast path, NaN and infinities take std::exp.
#pragma once

#include <cstdint>

namespace tona::cpu::ops {

// x[i] = expf(x[i])
void exp_inplace(float* x, int64_t n);

}  // namespace tona::cpu::ops
