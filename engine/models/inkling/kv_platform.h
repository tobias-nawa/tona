// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The row format of the global visits of Inkling 2 Mini that each platform starts with when TONA_INKLING_KV is not set.
// One line per platform: a platform changes its line only after its own proof (byte and read tests on its kernels, the
// quality gate against int8 on the real model, the context run on its smallest card); research/measurements/
// 2026-12-23-kv4-packed.md. The setup's context table (core/memory/kv_rows.h) reads the same lines.
#pragma once

#include "models/kv_int8.h"

namespace tona::inkling {

enum class KvPlatform { Hip, Cuda, Metal, Cpu };

inline constexpr tona::kv8::StateFormat kKvDefaultHip = tona::kv8::StateFormat::Int4;
inline constexpr tona::kv8::StateFormat kKvDefaultCuda = tona::kv8::StateFormat::Int8;
inline constexpr tona::kv8::StateFormat kKvDefaultMetal = tona::kv8::StateFormat::Int4;
inline constexpr tona::kv8::StateFormat kKvDefaultCpu = tona::kv8::StateFormat::Int8;

constexpr tona::kv8::StateFormat kv_default(KvPlatform p) {
    return p == KvPlatform::Hip     ? kKvDefaultHip
           : p == KvPlatform::Cuda  ? kKvDefaultCuda
           : p == KvPlatform::Metal ? kKvDefaultMetal
                                    : kKvDefaultCpu;
}

// The platform of this build: the build system defines one of the macros for the backend it links (engine/backends/
// module.cmake); a build without a GPU backend is the CPU
constexpr KvPlatform build_platform() {
#if defined(TONA_KV_PLATFORM_HIP)
    return KvPlatform::Hip;
#elif defined(TONA_KV_PLATFORM_CUDA)
    return KvPlatform::Cuda;
#elif defined(TONA_KV_PLATFORM_METAL)
    return KvPlatform::Metal;
#else
    return KvPlatform::Cpu;
#endif
}

}  // namespace tona::inkling
