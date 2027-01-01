// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefix header for pure-host HIP C++ sources compiled with GCC: ROCm's host_defines.h defines __noinline__ as a
// macro, which breaks GCC 16's <format> attribute [[__gnu__::__noinline__]] if any HIP header precedes it.
#pragma once

#include <hip/hip_runtime_api.h>
#undef __noinline__
