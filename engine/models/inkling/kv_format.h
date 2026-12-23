// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How Inkling 2 Mini stores the K and V of its global visits, the same on every backend: int8 with one f32 scale per 32
// values (models/kv_int8.h) with TONA_INKLING_KV=int8, F16 with =f16, 4 bit for K and V (K4V4) with =int4. Unset, the
// platform decides (kv_platform.h). The rings of the local visits (1,024 positions) stay F16 either way. The format
// sets the row size, so the context planner of each backend reads it from here, and it is part of every saved state
// (stash, prompt cache, session file), which is refused when it was written in the other format.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "base/env.h"
#include "gguf/hasher.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/kv_platform.h"
#include "models/kv_int8.h"

namespace tona::inkling {

using KvFormat = tona::kv8::StateFormat;

// The configured format: the one of TONA_INKLING_KV ("f16", "int8", "int4" for K4V4), else the default of the platform
// (kv_platform.h); another value is refused (read at every model load)
inline KvFormat kv_format(KvPlatform platform = build_platform()) {
    const char* e = tona::env::text("TONA_INKLING_KV");
    if (!e || !*e) return kv_default(platform);
    if (std::strcmp(e, "int8") == 0) return KvFormat::Int8;
    if (std::strcmp(e, "f16") == 0) return KvFormat::F16;
    if (std::strcmp(e, "int4") == 0) return KvFormat::Int4;
    throw std::invalid_argument(std::string("TONA_INKLING_KV=") + e +
                                " is not offered; allowed values: f16, int8, int4");
}

// The int8 cache needs head groups of 32; another head size keeps F16
inline KvFormat kv_format_for(const Inkling2Hparams& h, KvPlatform platform = build_platform()) {
    return h.head_dim % tona::kv8::kGroup == 0 ? kv_format(platform) : KvFormat::F16;
}

// Bytes of one position of one global visit (K and V of every head)
inline int64_t visit_row_bytes(const Inkling2Hparams& h, KvFormat f) {
    return tona::kv8::is_quantized(f)
               ? tona::kv8::row_bytes((int)h.n_head_kv, (int)h.head_dim, tona::kv8::row_format_of(f))
               : tona::kv8::f16_row_bytes((int)h.n_head_kv, (int)h.head_dim);
}

// Bytes of one context position over all global visits: the number the planners use as bytes_per_pos
inline int64_t kv_bytes_per_position(const Inkling2Hparams& h, KvFormat f) {
    return (int64_t)h.n_global_visits() * visit_row_bytes(h, f);
}
inline int64_t kv_bytes_per_position(const Inkling2Hparams& h) { return kv_bytes_per_position(h, kv_format_for(h)); }

// Tag of a saved state: the format and the layout fingerprint, 8 + 4 bytes in front of the rows
struct KvStateTag {
    uint32_t format = 0;
    uint64_t layout = 0;
    bool operator==(const KvStateTag&) const = default;
};
inline KvStateTag kv_state_tag(const Inkling2Hparams& h, KvFormat f) {
    return {(uint32_t)f, tona::kv8::layout_fingerprint(f, (int)h.n_head_kv, (int)h.head_dim)};
}

// The state tag into a fingerprint: a prompt-cache file of one format never matches a server of the other
inline void hash_kv_format(tona::Hasher& h, const Inkling2Hparams& hp, KvFormat f) {
    const KvStateTag t = kv_state_tag(hp, f);
    h.value(t.format);
    h.value(t.layout);
}

}  // namespace tona::inkling
