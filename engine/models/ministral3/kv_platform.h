// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The row format of Ministral 3 that each platform starts with when TONA_MINISTRAL_KV is not set (the Inkling twin is
// models/inkling/kv_platform.h). The setup's context table (core/memory/kv_rows.h) reads the same lines.
#pragma once

#include "models/kv_int8.h"
#include "models/kv_platform.h"

namespace tona::ministral3 {

using KvFormat = tona::kv8::StateFormat;
using tona::build_platform;
using tona::KvPlatform;

// The format each platform starts with when TONA_MINISTRAL_KV is not set, one line per platform. A platform changes its
// line only after its own proof: HIP has it (needles 120 of 120 at 60,000 tokens in both formats, decode and prefill
// within -1% to +6% of int8, 28.6% more context on a 16 GB card;
// research/measurements/2026-12-23-ministral-k8v4-hip.md), CUDA and Metal read int8 until theirs. The setup's context
// table (core/memory/kv_rows.h) reads the same lines.
inline constexpr KvFormat kKvDefaultHip = KvFormat::K8V4;
inline constexpr KvFormat kKvDefaultCuda = KvFormat::Int8;
inline constexpr KvFormat kKvDefaultMetal = KvFormat::Int8;
inline constexpr KvFormat kKvDefaultCpu = KvFormat::Int8;

constexpr KvFormat kv_default(KvPlatform p) {
    return p == KvPlatform::Hip     ? kKvDefaultHip
           : p == KvPlatform::Cuda  ? kKvDefaultCuda
           : p == KvPlatform::Metal ? kKvDefaultMetal
                                    : kKvDefaultCpu;
}

}  // namespace tona::ministral3
