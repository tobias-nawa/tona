// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The row format of Ministral 3 that each platform starts with when TONA_MINISTRAL_KV is not set (the Inkling twin is
// models/inkling/kv_platform.h). The setup's context table (core/memory/kv_rows.h) reads the same lines.
#pragma once

#include "models/kv_choice.h"
#include "models/kv_int8.h"
#include "models/kv_platform.h"

namespace tona::ministral3 {

using KvFormat = tona::kv8::StateFormat;
using tona::build_platform;
using tona::KvPlatform;

// The format each platform starts with when TONA_MINISTRAL_KV is not set, one line per platform. A platform changes its
// line only after its own proof: HIP has it (needles 120 of 120 at 60,000 tokens in both formats, decode and prefill
// within -1% to +6% of int8, 28.6% more context on a 16 GB card;
// research/measurements/2026-12-23-ministral-k8v4-hip.md), so does CUDA (rows byte-equal to the host rows, decode
// and prefill within the spread of int8, NLL within the bound), Metal reads int8 until its own proof. The setup's
// context table (core/memory/kv_rows.h) reads the same lines.
inline constexpr KvFormat kKvDefaultHip = KvFormat::K8V4;
inline constexpr KvFormat kKvDefaultCuda = KvFormat::K8V4;
inline constexpr KvFormat kKvDefaultMetal = KvFormat::Int8;
inline constexpr KvFormat kKvDefaultCpu = KvFormat::Int8;

constexpr KvFormat kv_default(KvPlatform p) {
    return p == KvPlatform::Hip     ? kKvDefaultHip
           : p == KvPlatform::Cuda  ? kKvDefaultCuda
           : p == KvPlatform::Metal ? kKvDefaultMetal
                                    : kKvDefaultCpu;
}

// What TONA_KV_FORMAT may ask of this model on each platform (models/kv_choice.h): f16, int8 and k8v4, not int4 (4-bit
// keys lose quality on prose); the start is the line of the platform above. The order is that of KvPlatform.
inline constexpr uint32_t kSupported = tona::kv8::format_bit(KvFormat::F16) | tona::kv8::format_bit(KvFormat::Int8) |
                                       tona::kv8::format_bit(KvFormat::K8V4);
inline constexpr tona::kv8::ModelFormats kFormats = {"Ministral 3",
                                                     {kKvDefaultHip, kKvDefaultCuda, kKvDefaultMetal, kKvDefaultCpu},
                                                     {kSupported, kSupported, kSupported, kSupported}};

}  // namespace tona::ministral3
