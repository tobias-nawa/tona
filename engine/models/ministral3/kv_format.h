// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How Ministral 3 stores K and V, the same on every backend of a platform: int8 with one f32 scale per 32 values
// (models/kv_int8.h) unless the platform's default says otherwise (kv_platform_default), F16 with
// TONA_MINISTRAL_KV=f16, k8v4 with TONA_MINISTRAL_KV=k8v4 (K 8 bit and V 4 bit: the quality runs held K at 8 bit
// because 4-bit keys lose on prose, with and without a rotation). Every layer attends over every position, so unlike a
// model with local layers the rounding is not diluted by a window: the quality checks of the plan decide the default.
// The format sets the row size, so each backend's context planner reads it from here, and it is part of the model
// fingerprint, so a saved state of one format never matches a server of the other.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "base/env.h"
#include "gguf/hasher.h"
#include "models/kv_int8.h"
#include "models/kv_platform.h"
#include "models/ministral3/kv_platform.h"
#include "models/ministral3/ministral3.h"

namespace tona::ministral3 {

// The configured format: the platform's default unless TONA_MINISTRAL_KV is "f16", "int8" or "k8v4"; another value is
// refused, "int4" with the reason (read at every model load)
inline KvFormat kv_format(KvPlatform platform = build_platform()) {
    const char* e = tona::env::text("TONA_MINISTRAL_KV");
    if (!e || !*e) return kv_default(platform);
    if (std::strcmp(e, "int8") == 0) return KvFormat::Int8;
    if (std::strcmp(e, "f16") == 0) return KvFormat::F16;
    if (std::strcmp(e, "k8v4") == 0) return KvFormat::K8V4;
    std::string why = std::string("TONA_MINISTRAL_KV=") + e + " is not offered";
    if (std::strcmp(e, "int4") == 0) why += ": 4-bit keys lose quality on prose, use k8v4 (keys 8 bit, values 4 bit)";
    throw std::invalid_argument(why + "; allowed values: f16, int8, k8v4");
}

// The int8 cache needs head groups of 32; another head size keeps F16
inline KvFormat kv_format_for(const Mistral3Hparams& h, KvPlatform platform = build_platform()) {
    return h.head_dim % tona::kv8::kGroup == 0 ? kv_format(platform) : KvFormat::F16;
}

// Bytes of one position of one layer (K and V of every head)
inline int64_t layer_row_bytes(const Mistral3Hparams& h, KvFormat f) {
    return tona::kv8::is_quantized(f)
               ? tona::kv8::row_bytes((int)h.n_head_kv, (int)h.head_dim, tona::kv8::row_format_of(f))
               : tona::kv8::f16_row_bytes((int)h.n_head_kv, (int)h.head_dim);
}

// Bytes of one context position over all layers: the number the planners use as bytes_per_pos
inline int64_t kv_bytes_per_position(const Mistral3Hparams& h, KvFormat f) {
    return (int64_t)h.n_layer * layer_row_bytes(h, f);
}
inline int64_t kv_bytes_per_position(const Mistral3Hparams& h) { return kv_bytes_per_position(h, kv_format_for(h)); }

// The format and the layout into a fingerprint
inline void hash_kv_format(tona::Hasher& h, const Mistral3Hparams& hp, KvFormat f) {
    h.value((uint32_t)f);
    h.value(tona::kv8::layout_fingerprint(f, (int)hp.n_head_kv, (int)hp.head_dim));
}

}  // namespace tona::ministral3
