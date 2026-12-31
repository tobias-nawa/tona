// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The int8 K and V planes of the Ornith family on Metal (kernels/kv_q8.metal): per (cell, KV head) hd int8 values and
// hd / 32 f32 scales. The decode and the prefill attention read them directly (attend_gpart*_q8,
// attend_prefill_*_q8), as q * scale in f32.
#pragma once

#include <cstdint>
#include <string>

#include "backends/metal/device.h"
#include "backends/metal/kernels/params.h"
#include "models/kv_choice.h"

namespace tona::metal {

// TONA_KV_FORMAT on the F16 path (TONA_METAL_KV_FP16=1): int8 planes unless it asks for f16
inline bool kv_q8_from_env(bool kv_fp16, const char* model) {
    return kv_fp16 &&
           kv8::resolve_from_env(kv8::ornith_family_rows(model), KvPlatform::Metal).format == kv8::StateFormat::Int8;
}

// Floats of a plane of `cells` cells of `row` values (KV heads times head size): 9 / 8 bytes per value
inline uint64_t kv_q8_plane_floats(uint64_t cells, uint64_t row) { return (cells * row * 9 / 8 + 3) / 4; }

// Rows [p.n][p.nkv][p.hd] of the pass (float, after the norm and RoPE) into a plane at cells p.pos0 ..
inline void kv_q8_commit(Dispatch& d, const Buf& src, const Buf& plane, const M3Kv8Params& p) {
    d.run("kvq8_commit", {src, plane}, p, MTLSizeMake(p.n, p.nkv, 1), MTLSizeMake(32, 1, 1));
}

// The decode kernel of a cache format: `stem` ("attend_gpart", "attend_gpart_plain") with _q8, _f16 or nothing, and
// _legacy without the lazy path, which the int8 planes do not have
inline std::string gpart_kernel(const char* stem, bool kv8, bool fp16, bool lazy) {
    if (kv8) return std::string(stem) + "_q8";
    return std::string(stem) + (fp16 ? "_f16" : "") + (lazy ? "" : "_legacy");
}

}  // namespace tona::metal
