// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The row format of the global visits of Inkling 2 Mini that each platform starts with when TONA_KV_FORMAT is not set.
// One line per platform: a platform changes its line only after its own proof (byte and read tests on its kernels, the
// quality gate against int8 on the real model, the context run on its smallest card); research/measurements/
// 2026-12-23-kv4-packed.md. The setup's context table (core/memory/kv_rows.h) reads the same lines.
#pragma once

#include "models/kv_choice.h"
#include "models/kv_int8.h"
#include "models/kv_platform.h"

namespace tona::inkling {

using tona::build_platform;
using tona::KvPlatform;

inline constexpr tona::kv8::StateFormat kKvDefaultHip = tona::kv8::StateFormat::Int4;
// CUDA: int4 since research/measurements/2026-12-24-cuda-inkling-int4-default.md (RTX 5060 Ti 16 GB: short chat decode
// -0.7 %, fill of 84K +0.9 %, decode at 84K depth -7.4 %, context +58 %; the 10% rule counts the short chat)
inline constexpr tona::kv8::StateFormat kKvDefaultCuda = tona::kv8::StateFormat::Int4;
inline constexpr tona::kv8::StateFormat kKvDefaultMetal = tona::kv8::StateFormat::Int4;
inline constexpr tona::kv8::StateFormat kKvDefaultCpu = tona::kv8::StateFormat::Int8;

constexpr tona::kv8::StateFormat kv_default(KvPlatform p) {
    return p == KvPlatform::Hip     ? kKvDefaultHip
           : p == KvPlatform::Cuda  ? kKvDefaultCuda
           : p == KvPlatform::Metal ? kKvDefaultMetal
                                    : kKvDefaultCpu;
}

// What TONA_KV_FORMAT may ask of this model on each platform (models/kv_choice.h): every row except k8v4, whose keys at
// 4 bit lose on prose; the start is the line of the platform above. The order is that of KvPlatform.
inline constexpr uint32_t kSupported = tona::kv8::format_bit(tona::kv8::StateFormat::F16) |
                                       tona::kv8::format_bit(tona::kv8::StateFormat::Int8) |
                                       tona::kv8::format_bit(tona::kv8::StateFormat::Int4);
inline constexpr tona::kv8::ModelFormats kFormats = {
    "Inkling 2 Mini",
    {kKvDefaultHip, kKvDefaultCuda, kKvDefaultMetal, kKvDefaultCpu},
    {kSupported, kSupported, kSupported, kSupported},
    {nullptr, nullptr, nullptr, "f32"}};  // the CPU reference holds f32

}  // namespace tona::inkling
