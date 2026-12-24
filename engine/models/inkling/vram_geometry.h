// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Device buffers of Inkling-2-Mini that the VRAM planners (vram_plan.h and the CUDA counterpart) subtract before the
// cache: pure functions of the attention and MoE shape, so that the backends, the setup and the tests use one formula.
#pragma once

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>

#include "models/inkling/vram_constants.h"

namespace tona::inkling {

// The numbers of the hyperparameters that the buffers depend on
struct BufferShape {
    int64_t d = 0;              // embedding width (2304)
    int64_t n_head = 0;         // 24
    int64_t n_head_kv = 0;      // 8
    int64_t head_dim = 0;       // 128
    int64_t expert_ff = 0;      // 1152
    int64_t gate_rank = 0;      // 64
    int64_t n_used = 0;         // experts per token (8)
    int64_t conv = 0;           // taps of the short convolutions (4)
    int64_t window = 0;         // window of the local layers (1024)
    int64_t vocab = 0;          // rows of the output head (201,024)
    int64_t visits = 0;         // layer visits of one token (48)
    int64_t global_visits = 0;  // of them with global attention (8)
    int64_t rel = 0;            // rank of the relative bias (16); Metal work buffers
    int64_t vocab_real = 0;     // tokens of the tokenizer (200,058); rows of the embedding table
    int64_t res_block = 0;      // visits per block of the depth attention (6)
    int64_t n_layer = 0;        // physical layers (24)
    int64_t n_expert = 0;       // routed experts per layer (128)
};

// HIP: work buffers of a chunk of `chunk_w` tokens, the local rings of the KV, the convolution histories and the logits
// (backends/hip/runtime/inkling/decode.hip Forward::fixed_bytes)
inline int64_t hip_fixed_buffer_bytes(const BufferShape& s, int chunk_w) {
    const int64_t kv = s.n_head_kv * s.head_dim, T = chunk_w;
    const int64_t local = s.visits - s.global_visits;
    const int64_t max_in = std::max({2 * s.d, s.n_head * s.head_dim, s.expert_ff, s.gate_rank});
    const int64_t chunk = T * 4 * (60 * s.d + s.n_used * (2 * s.d + 3 * s.expert_ff) + 3 * max_in / 2);
    return local * (s.window + T) * kv * 4 + s.visits * (s.conv - 1) * (2 * kv + 2 * s.d) * 8 + chunk + s.vocab * 4;
}

// CUDA: the state outside the global caches for passes of `pass` tokens, twice (backends/cuda/models/inkling2/
// ik_backend.cu ik_state_bytes), and the scratch of the workspace
inline int64_t cuda_state_bytes(const BufferShape& s, int pass) {
    const int64_t kv = s.n_head_kv * s.head_dim, hist = s.conv - 1;
    const int64_t local = s.visits - s.global_visits;
    return s.visits * hist * (2 * kv + 2 * s.d) * 4 + local * (s.window + pass) * kv * 2 * 2;
}

// CUDA: the FP8 E4M3 copies of the attention matrices (q, gate, k, v, output of every layer: one byte per weight and a
// float scale per output row) and the FP8 activation tiles of a pass of `pass` tokens. The engine makes them in the
// first wide pass when every expert is resident (ik_prefill.cu fp8_mat); 594 MiB measured at 24 layers, the sum below
// gives 594.96 MiB for the weights.
inline int64_t cuda_fp8_bytes(const BufferShape& s, int pass) {
    constexpr int64_t kFp8 = 1, kScale = 4, kTiles = 4;
    const int64_t nq = s.n_head * s.head_dim, nkv = s.n_head_kv * s.head_dim;
    const int64_t per_layer = kFp8 * (3 * s.d * nq + 2 * s.d * nkv) + kScale * (2 * nq + 2 * nkv + s.d);
    return s.n_layer * per_layer + kTiles * pass * std::max(s.d, nq) + kTiles * pass * kScale;
}

// CUDA: the scratch of a pass of `pass` tokens, allocated once at the load for the widest pass the server sends
// (backends/cuda/models/inkling2/ik_visit.cu and ik_forward.cu sc() buffers, the Q8/F16 input copies, the draft feature
// buffer of `taps` target layers). Summed from the shapes: the float vectors of a token, the quantized copies in bytes
// (an 8-byte Q8 meta record per 32 values), and the logits rows of the 8 narrow-pass tokens, which do not grow with
// the pass. Measured on the 16 GB card at passes of 512, 1024 and 2048: 231, 450 and 887 MiB (the sum is within 1 %).
inline int64_t cuda_work_bytes(const BufferShape& s, int pass, int taps) {
    constexpr int64_t kFloat = 4, kHalf = 2, kMeta = 8, kBlock = 32, kNarrow = 8;
    const int64_t nq = s.n_head * s.head_dim, nkv = s.n_head_kv * s.head_dim;
    const int64_t floats = (16 + taps) * s.d + 4 * nq + 4 * nkv + s.n_head * s.rel + 2 * s.n_expert + s.n_used * s.d +
                           2 * s.n_used * s.expert_ff + 2 * s.conv * s.n_head_kv + s.n_head;
    const int64_t quant =
        s.n_used * s.expert_ff * kHalf + 3 * s.d * kHalf + nq * (kHalf + 1) + nq / kBlock * kMeta + s.d * kHalf;
    return pass * (floats * kFloat + quant) + kNarrow * (s.vocab + s.vocab_real) * kFloat;
}

// CUDA: the live state is the saved one (cuda_state_bytes: the histories and the local rings) plus the trail rows of
// every visit (the histories and eight rows more, ik_forward.cu), the split-K partial buffer of the row GEMM, four
// bytes of 2d per token of the pass, and what cudaMalloc rounds up of the local rings (a K and a V buffer of (window +
// pass) rows per local visit: 3 MiB each at a pass of 512 rounds to 4, 80 MiB over the 40 buffers; 4 MiB each at 1,024
// loses nothing). Measured at the 16 GB card, passes of 1,024 and 512: 371 and 282 MiB as buffers, 388 and 366 taken;
// the sum gives 371.2 and 282.9, and 371.2 and 362.9 with the rounding.
inline int64_t cuda_live_state_bytes(const BufferShape& s, int pass) {
    constexpr int64_t kFloat = 4, kTrailRows = 8, kHalf = 2;
    const int64_t kv = s.n_head_kv * s.head_dim, trail = s.conv - 1 + kTrailRows;
    const int64_t ring = (s.window + pass) * kv * kHalf;
    const int64_t ring_loss = (kCudaGranuleBytes - ring % kCudaGranuleBytes) % kCudaGranuleBytes;
    return cuda_state_bytes(s, pass) + s.visits * trail * (2 * kv + 2 * s.d) * kFloat + kCudaRowPartBytes +
           static_cast<int64_t>(pass) * 2 * s.d * kFloat + 2 * (s.visits - s.global_visits) * ring_loss;
}

// CUDA: device memory of the captured graphs of the narrow passes
inline int64_t cuda_graph_bytes(const BufferShape& s) { return kCudaGraphCount * s.visits * kCudaGraphBytesPerVisit; }

// CUDA: what cudaMalloc rounds up. The dense tensors of 2 MiB and more lose what the real sizes say (`dense_loss`, from
// the file); each routed-expert buffer (gate and down of a layer, the part of the experts in VRAM) loses half a granule
// on average, because its size follows the slot count continuously.
inline int64_t cuda_rounding_bytes(const BufferShape& s, int64_t dense_loss) {
    return dense_loss + 2 * s.n_layer * (kCudaGranuleBytes / 2);
}

// CUDA: everything the load holds beside the weights, the drafter's tensors and the host ring: the live and the saved
// state, the drafter's snapshot copy, the work buffers, the graphs and the rounding
inline int64_t cuda_fixed_bytes(const BufferShape& s, int pass, int taps, bool drafter, int64_t dense_loss) {
    return cuda_live_state_bytes(s, pass) + cuda_state_bytes(s, pass) + (drafter ? kCudaDrafterSaveBytes : 0) +
           cuda_work_bytes(s, pass, taps) + cuda_graph_bytes(s) + cuda_rounding_bytes(s, dense_loss);
}

// Metal: what the load holds beside the weights and the global caches, for passes of `chunk` tokens and one slot
// (backends/metal/models/inkling2/pass.mm Pass::Pass and make_state): the work buffers (floats per token times the
// chunk), the fixed ones (router offsets, split-K parts, padded logits), the local rings and histories of the state,
// live and saved, and the host-visible logits of every slot (runner.mm). The token embedding is not here: Metal
// gathers its rows from the file mapping (pass.mm), so it counts with the weights (metal_embedding_bytes). The
// attention partial count 64 and its 130 floats per part are those of kernels/params.h (INK_ATTN_PARTS); the 4 slots
// are backend::SMAX.
inline int64_t metal_fixed_buffer_bytes(const BufferShape& s, int chunk) {
    constexpr int64_t kBmax = 8, kAttnParts = 64, kPartFloats = 130, kFloat = 4, kSlots = 4;
    const int64_t nq = s.n_head * s.head_dim, nkv = s.n_head_kv * s.head_dim;
    const int64_t max_blk = s.res_block > 0 ? s.n_layer / s.res_block + 2 : 0;
    const int64_t per_token = 4 * s.d + 2 * max_blk * s.d + 4 * s.d + 3 * s.d + (2 * s.d + s.gate_rank + 2 * s.d) + nq +
                              4 * nkv + 2 * s.n_head_kv * s.conv + s.n_head * s.rel + s.n_head + 2 * nq + 2 * s.d +
                              4 * s.d + s.n_expert + 2 * s.n_used + s.n_used * 2 * s.expert_ff +
                              s.n_used * s.expert_ff + s.n_used * s.d + 2 + 2 * s.n_used;
    const int64_t pass_cap = std::max<int64_t>(chunk, kBmax);
    const int64_t fixed = 1 + (s.n_expert + 1) + kBmax * s.n_head * kAttnParts * kPartFloats +
                          (s.vocab > s.vocab_real ? std::max<int64_t>(kBmax, 64) * s.vocab : 0);
    const int64_t kv = nkv, hist = (s.conv > 0 ? s.conv - 1 : 0) + kBmax, ring = s.window + kBmax;
    const int64_t local = s.visits - s.global_visits;
    const int64_t state = s.visits * (4 * hist * kv + 4 * hist * s.d) * kFloat + local * 2 * ring * kv * kFloat;
    return (per_token * pass_cap + fixed + kBmax * kSlots * s.vocab_real) * kFloat + state;
}

// Metal: the rows of the token embedding, read from the file mapping as BF16 (2 bytes a value); the loader maps them
// with the other tensors, but the planners' dense weights leave them out because HIP and CUDA look them up on the host
inline int64_t metal_embedding_bytes(const BufferShape& s) { return s.vocab * s.d * 2; }

// Metal: the scratch of the DSpark drafter and the feature buffer of the target layers it reads, for passes of `cap`
// tokens (backends/metal/models/inkling2/dspark.mm alloc_scratch, runner set_feat_targets): the context and KV
// temporaries and the feature buffer grow with the pass, the block buffers do not. The 8 is DSpark's kMaxBlock, the 64
// attention parts and 130 floats per part are those of kernels/params.h (DSPARK_ATTN_PARTS).
struct DsparkShape {
    int64_t ff = 0, targets = 0, kv_dim = 0, key_length = 0;
};
inline int64_t metal_dspark_scratch_bytes(const BufferShape& s, const DsparkShape& dr, int64_t cap) {
    constexpr int64_t kBlock = 8, kParts = 64, kPartFloats = 130, kFloat = 4;
    const int64_t nq = s.n_head * s.head_dim;
    const int64_t floats = cap * (s.d + dr.kv_dim + dr.key_length) + kBlock * s.vocab + s.vocab +
                           kBlock * (3 * s.d + 2 * nq + 2 * dr.kv_dim + 2 * dr.ff) +
                           kBlock * s.n_head * kParts * kPartFloats + dr.targets * cap * s.d;
    return floats * kFloat;
}

// Unified memory (Metal): what one pool holds for the model, the smaller of the GPU working set and the RAM left
// after the engine's reserve
inline int64_t unified_pool_bytes(int64_t working_set, int64_t ram_total, int64_t ram_reserve) {
    return std::max<int64_t>(0, std::min(working_set, ram_total - ram_reserve));
}

// True when the load (weights, buffers and the first part of the context) holds more than the pool; the backend then
// refuses with core/memory/memory_refusal.h
inline bool unified_pool_short(int64_t needed, int64_t pool) { return needed > pool; }

// DSpark drafter on the device, split like the main model's cache: a fixed part (weights, the rings of the
// sliding-window layers, scratch) and the bytes of its one global layer per context position (K and V in F16). The
// planner charges the per-position part with the context it plans, not with the context that was asked for
// (backends/hip/runtime/inkling/dspark.hip DSpark::fixed_bytes and kv_bytes_per_position)
inline constexpr int64_t kDsparkScratchEstimate = 32ll << 20;  // HIP scratch; Metal sums its shapes instead

inline int64_t dspark_fixed_bytes(int64_t weight_bytes, int64_t n_head_kv, int64_t key_length, int64_t window,
                                  int64_t max_block) {
    return weight_bytes + 2 * (window + max_block) * n_head_kv * key_length * 4 + kDsparkScratchEstimate;
}

inline int64_t dspark_bytes_per_position(int64_t n_head_kv, int64_t key_length) { return n_head_kv * key_length * 4; }

inline int64_t dspark_estimate_bytes(int64_t weight_bytes, int64_t n_head_kv, int64_t key_length, int64_t window,
                                     int64_t max_block, int64_t max_ctx) {
    return dspark_fixed_bytes(weight_bytes, n_head_kv, key_length, window, max_block) +
           max_ctx * dspark_bytes_per_position(n_head_kv, key_length);
}

}  // namespace tona::inkling
