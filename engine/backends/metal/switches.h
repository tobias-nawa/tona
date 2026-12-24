// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared pass constants and environment switches used across all Metal model architectures.
#pragma once
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>

#include "backends/metal/attn_slice.h"
#include "base/env.h"
#include "models/kv_choice.h"

namespace tona::metal {

constexpr int BMAX = 8;     // tokens per pass (backend::BMAX)
constexpr int MV_BMAX = 4;  // tokens per f32 mat-vec dispatch with TONA_METAL_MV5=0 (kernels for B = 1..5)

// TONA_METAL_MMA: half MMA mat-vec for chunks of 4 tokens (kernels/matvec_mma.metal). On by default: lossy, but within
// the quality check (research/measurements/2026-11-12-mac-mma-quality.md) and decode +7.4% code, +4.9% text in the
// server (2026-11-12-mac-mma-server-ab.md); 0 brings the f32 path back, and so does TONA_DETERMINISTIC (every width
// bit-identical, as the reference drops its wide kernel). Read by the pass and by the pass costs, which must agree.
inline bool mma_from_env() { return !env::flag("TONA_DETERMINISTIC") && env::integer("TONA_METAL_MMA", 1) != 0; }
// TONA_METAL_ATTN_GROUP=0: the dense decode attention of Ornith and Bolt per (part, Q head) and token (attend_dpart)
// instead of per (part, KV head) for the whole pass (attend_gpart); same parts, for the A/B and the bit-exact check
inline bool attn_group_from_env() { return env::integer("TONA_METAL_ATTN_GROUP", 1) != 0; }
// TONA_METAL_ATTN_MULTI=0: run attend_gpart one token per tg.z instead of sharing each KV read across up to B verify
// tokens (attend_gpart_m, bit-exact); TONA_METAL_ATTN_MB caps B (default 4 on hd=128 Bolt, 2 on hd=256 Ornith; wider
// chunks spill registers on M1 Max, research/measurements/2026-11-28-mac-metal-sdpa-opt.md)
inline bool attn_multi_from_env() { return env::integer("TONA_METAL_ATTN_MULTI", 1) != 0; }
// TONA_METAL_ATTN_LAZY=0: use legacy per-cell exp() and unconditional rescale in attend_gpart (for A/B and Rule 3)
inline bool attn_lazy_from_env() { return env::integer("TONA_METAL_ATTN_LAZY", 1) != 0; }
inline int attn_mb_from_env(int def, int max_b) {
    return (int)std::clamp<int64_t>(env::integer("TONA_METAL_ATTN_MB", def), 1, max_b);
}
// TONA_METAL_FUSE_ADD=0: keep residual add, scale, and RMSNorm as separate dispatches (for bit-exact A/B)
// TONA_METAL_TEST_CANCEL=KIND:CHUNK:COUNT (tests only): in Qwen4 prefill, the first command buffer of kind KIND (0
// layer part, 1 attention, 2 experts, 3 ends, 4 indexer) in chunk CHUNK (0-based, per prefill call) counts as cancelled
// by macOS, COUNT times in a row: tests the retry of a chunk without a real cancel
struct TestCancel {
    int kind = -1, chunk = 0, left = 0;
};
inline TestCancel test_cancel_from_env() {
    const char* p = env::text("TONA_METAL_TEST_CANCEL");
    if (!p) return {};
    int got[3] = {};
    for (int i = 0; i < 3; i++) {  // three integers separated by ':'; anything else: no test cancel
        char* end = nullptr;
        const long n = std::strtol(p, &end, 10);
        if (end == p || n < INT_MIN || n > INT_MAX || (i < 2 && *end != ':')) return {};
        got[i] = static_cast<int>(n);
        p = end + (i < 2 ? 1 : 0);
    }
    return {got[0], got[1], got[2]};
}
inline bool fuse_add_from_env() { return env::integer("TONA_METAL_FUSE_ADD", 1) != 0; }
// TONA_METAL_PREFILL_TILED=0: dense prefill attention through attend_t (Ornith) and attend_flat (Bolt) instead of the
// tiled FlashAttention kernel (kernels/attend_prefill.metal); for A/B and quality checks
inline bool prefill_tiled_from_env() { return env::integer("TONA_METAL_PREFILL_TILED", 1) != 0; }
// TONA_METAL_M3_ATTEND_V5=1: Ministral 3 prefill attention through attend_prefill_g4_v5_64 (64-key tiles staged as
// half, widened to float in registers) instead of attend_prefill_128_g4_f16; off until its quality checks pass
inline bool m3_attend_v5_from_env() { return env::integer("TONA_METAL_M3_ATTEND_V5", 0) != 0; }
// TONA_METAL_ATTN_SLICE: 0 (default) sizes prefill attention slices from measured GPU buffer time (#179); > 0 fixes
// the slice token count (aligned to AttnSliceSizer::kAlign = 16 in [16, kMaxSlice] for tiled prefill kernels).
inline uint32_t attn_slice_from_env() {
    const int64_t raw = env::integer("TONA_METAL_ATTN_SLICE", 0);
    if (raw <= 0) return 0;
    return AttnSliceSizer::align_fixed(
        (uint32_t)std::clamp<int64_t>(raw, AttnSliceSizer::kAlign, AttnSliceSizer::kMaxSlice));
}
// TONA_METAL_KV_FP16: K and V caches of Ornith, Bolt and Qwen4 in IEEE FP16 (half4, widened in hardware) instead of
// f32: half the cache memory, stash and read bytes. On by default: quality check passed and decode +4.8% (Ornith) and
// +2.6% (Bolt) at 64K (research/measurements/2026-12-02-mac-metal-fp16-kv.md); 0 brings f32 back (for bit-exact A/B).
// Stored conversations of the other format do not load: the KV row size is part of the cache fingerprint.
// The default is the start format of the family row (models/kv_choice.h int8_card_rows), the constant the setup plans
// with.
inline bool kv_fp16_from_env() {
    constexpr bool start_is_f16 =
        kv8::int8_card_rows("").start[kv8::platform_index(KvPlatform::Metal)] == kv8::StateFormat::F16;
    return env::integer("TONA_METAL_KV_FP16", start_is_f16 ? 1 : 0) != 0;
}
// Qwen4's QSA prefill attention over each token's own cells (attend_g) instead of the union of a tile of 8 tokens
// (attend_t), which at 64K is 2.5 to 3 times the work: 34 instead of 134 GPU seconds for a 68K prompt
// (research/measurements/2026-12-22-mac-qwen4-64k-prefill-stall.md). TONA_METAL_QSA_GATHER=0 is the way back to
// attend_t.
inline bool qsa_gather_from_env() { return env::integer("TONA_METAL_QSA_GATHER", 1) != 0; }
// TONA_METAL_PLE_AHEAD=0: copy a prefill chunk's n-gram rows when the chunk starts instead of on a host thread during
// the chunk before (models/qwen4exp/ple_ahead.h); the same bytes either way
inline bool ple_ahead_from_env() { return env::integer("TONA_METAL_PLE_AHEAD", 1) != 0; }
// TONA_METAL_FAST_ROLLBACK=0: copy recurrent live<->backup buffers with blit encoders instead of split-buffer
// read/write + pointer swap (for 100% bit-exact A/B)
inline bool fast_rollback_from_env() { return env::integer("TONA_METAL_FAST_ROLLBACK", 1) != 0; }
// TONA_METAL_MOE_GROUP_FAST=0: use serial e==0 prefix sum in moe_group instead of parallel simdgroup scan (bit-exact
// A/B)
inline bool moe_group_fast_from_env() { return env::integer("TONA_METAL_MOE_GROUP_FAST", 1) != 0; }
// TONA_METAL_BATCH_MULTI=0: run forward_multi slots one after the other instead of sharing one batched verify pass
// across all active slots (sum(n[i]) <= BMAX, #5); for A/B and bit-exact checks
inline bool batch_multi_from_env() { return env::integer("TONA_METAL_BATCH_MULTI", 1) != 0; }
// TONA_METAL_MMA_WIDE: up to 8 tokens per MMA dispatch (W5 to W8 in one) instead of chunks of 4 plus an f32 rest. On
// by default: W8 rows bit-equal to the 4-token chunks, decode +2.6% code, +1.2% text in the server
// (research/measurements/2026-11-13-mac-mma-wide-server-ab.md); 0 brings the 4-token chunks back.
inline int mma_tokens_from_env() { return env::integer("TONA_METAL_MMA_WIDE", 1) != 0 ? 8 : 4; }
// TONA_METAL_MV5: up to 5 tokens per dense f32 mat-vec dispatch (mv, mvs; 6 to 8 split as 3+3, 4+3, 4+4) instead of
// 4: W5 4.4 ms, W6 1.3 ms faster. With 8 tokens per threadgroup the kernels spilled (W8 +31 ms per pass); llama.cpp's
// mul_mv_ext holds 5 at most. Bit-identical per token (rows_dot keeps the tokens apart). On by default (maintainer
// decision 2026-11-13: server decode code +3.6%, text -0.2% within tolerance,
// research/measurements/2026-11-13-mac-mv5-server-ab.md); 0 brings the 4-token chunks back. Read by the pass and by
// the pass costs.
inline bool mv5_from_env() { return env::integer("TONA_METAL_MV5", 1) != 0; }
// TONA_METAL_MVG_SPLIT (probe, off): the slots of one routed expert over several threadgroup rows of at most this
// many slots each instead of one row that takes them 4 at a time; 1 and 2 use an instance of at most 2 slots per
// weight pass (fewer registers). Bit-identical per slot (rows_dot_at keeps the slots apart).
inline uint32_t mvg_split_from_env() {
    return (uint32_t)std::clamp<int64_t>(env::integer("TONA_METAL_MVG_SPLIT", 0), 0, 4);
}
// Prefill attention tokens per dispatch, each slice its own command buffer: in a 2048-token chunk at positions 2048 to
// 4095 the longest buffer took 0.53 s with the whole QSA layer in one, 0.22 s with slices of 512
// (research/measurements/2026-11-11-mac-prefill-gemm64.md)
constexpr uint32_t ATTN_SLICE = 512;

}  // namespace tona::metal
