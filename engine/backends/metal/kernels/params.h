// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Parameter structs of the Metal kernels, shared by the kernels (MSL) and the host encoders (C++), so both sides
// always agree on the layout.
#pragma once
#ifdef __METAL_VERSION__
#define TONA_METAL_BEGIN
#define TONA_METAL_END
#define TONA_CONST constant
#else
#include <cstdint>
#define TONA_METAL_BEGIN namespace tona::metal {
#define TONA_METAL_END }
#define TONA_CONST constexpr
#endif

TONA_METAL_BEGIN
#ifndef __METAL_VERSION__
using uint = uint32_t;
#endif

// Decode attention in parts of ATTN_PART cells (attend_part), at most ATTN_PARTS per head, then attend_join
TONA_CONST uint ATTN_PART = 128;
TONA_CONST uint ATTN_PARTS = 32;
TONA_CONST uint ATTN_MAX_CELLS = ATTN_PART * ATTN_PARTS;

struct MvParams {
    uint rows, k, row_bytes;
    uint ebytes;   // bytes per expert; 0 for dense matrices
    uint xstride;  // floats between the inputs of two slots; 0: all slots read the same x
    uint use_ids;  // 1: slot s reads expert ids[s]
    uint xdiv;     // slot s reads input s / xdiv (experts of token b: xdiv = experts per token)
    uint tokens;   // mvm: tokens of the dispatch, 1 to 8; mvg: slots per glist entry (0: all slots)
};

#ifndef __METAL_VERSION__
// Host descriptor for routed expert mat-vec parameters (grouped or ungrouped).
struct MvExpertsSpec {
    uint rows = 0;
    uint k = 0;
    uint row_bytes = 0;
    uint ebytes = 0;
    uint xstride = 0;
    uint xdiv = 1;
    uint mvg_split = 0;  // 0: ungrouped or single glist entry per expert; >0: slots per glist entry
};

// Build MvParams for routed expert kernels (mve/mvg/mve_swiglu_q4k/mvg_swiglu_q4k), always setting use_ids = 1 and
// placing mvg_split in tokens so grouped split offsets cannot swap with use_ids.
inline MvParams make_mv_experts_params(const MvExpertsSpec& s) {
    return MvParams{
        .rows = s.rows,
        .k = s.k,
        .row_bytes = s.row_bytes,
        .ebytes = s.ebytes,
        .xstride = s.xstride,
        .use_ids = 1u,
        .xdiv = s.xdiv,
        .tokens = s.mvg_split,
    };
}
#endif

struct GemmParams {
    uint rows, k, row_bytes, tokens;
    uint ebytes;  // routed experts: bytes per expert
    uint xdiv;    // routed experts: slot s reads x row s / xdiv
};

struct GroupParams {
    uint n_expert, slots;
    uint split;  // slots per glist entry (mvg threadgroup row); 0: all slots of an expert in one entry
};

struct GatherParams {
    uint n, row_bytes, copies;
};

struct NormParams {
    uint n, in_stride, out_stride, w_stride, use_w;
    uint w_rows;  // weight row of row r: r % w_rows
    float eps, post;
};

struct ScaleParams {
    uint n;
    float s;
};

struct HcParams {
    uint d, hc, nb;
};

struct NormRopeParams {
    uint dim, head_stride, rope_dims;
    uint heads;         // heads per token; token t has its own cos/sin (cs + t * rope_dims)
    uint token_stride;  // floats between the first heads of two tokens
    float eps;
};

struct DnParams {
    uint ch;     // conv channels: q, k (nk heads each) and v (nv heads)
    uint kconv;  // conv taps (4)
    uint nk, nv;
    uint nb;  // tokens of the pass, in order
    float eps;
};

// Raw key at position p: row row0 + p - pass_pos of the pass's keys if p >= pass_pos, else slot p % ring of the
// ring (ring 0: the buffer holds every position)
struct PoolParams {
    uint idim, blk, b0, rope_dims;
    float eps;
    uint pass_pos, row0, ring;
};

// Raw keys of positions [first, first + n) of a pass (rows row0 + first - pass_pos ...) into their ring slots
struct RawStoreParams {
    uint idim, pass_pos, row0, first, n, ring;
};

struct ScoreParams {
    uint idim, heads, n_pool;
};

struct TopParams {
    uint n_pool, n_top, blk;
};

struct ScoreTParams {
    uint idim, heads, q_row, score_row, pos0, nb, blk;
};

struct SelectParams {
    uint pos0, blk, n_top, score_row, bm_row;
};

struct AttnTParams {
    uint nh, nkv, hd, q_row, o_row, blk, pos0, nb, bm_row;
    uint t_base;  // first token of this dispatch (attention runs in slices, each its own command buffer)
    float scale;
};

struct AttnParams {
    uint nh, nkv, hd, ncells;
    float scale;
};

// Decode attention over all cached positions (kernels/dense.metal): parts per head in the part buffer
struct AttnDParams {
    uint nh, nkv, hd, ncells, parts;
    float scale;
};

// Decode attention per (part, KV head, token) with a simdgroup per Q head (kernels/attend_group.metal): ncells of
// token 0 (token t sees ncells + t), parts the stride of the part buffer per (token, head) = ATTN_GPARTS, qstride the
// floats of q per token. The part size of a token with n cells: at least 32 cells, at most ATTN_GPARTS parts
TONA_CONST uint ATTN_GPARTS = 64;
static inline uint attn_gpart_size(uint n) {
    const uint s = ((n + ATTN_GPARTS - 1) / ATTN_GPARTS + 31) / 32 * 32;
    return s > 32 ? s : 32;
}
struct AttnGParams {
    uint nh, nkv, hd, ncells, parts, nb, qstride;
    float scale;
};
// Maximum partition count across tokens 0 .. p.nb - 1: attn_gpart_size(n) steps up at multiples of 2048
// (n = 2048 -> 64 parts, n = 2049 -> 33 parts), so checking only the last token can under-dispatch earlier tokens.
static inline uint attn_gparts_of(AttnGParams p) {
    uint best = 0u;
    for (uint t = 0u; t < p.nb; ++t) {
        const uint n = p.ncells + t, s = attn_gpart_size(n), parts = (n + s - 1u) / s;
        if (parts > best) best = parts;
    }
    return best;
}

// Mamba-2 block of nb tokens (kernels/mamba2.metal): in_proj rows [z | x B C | dt] of in_dim, conv channels ch
struct M2Params {
    uint in_dim, inner, ch, heads, head_dim, state, groups, conv, nb;
    float eps;
};

// Prefill attention without gate, one simdgroup per Q head over every position up to its token (kernels/mamba2.metal)
struct AttnFParams {
    uint nh, nkv, hd, pos0, t_base, nb;
    float scale;
};

// Tiled dense causal prefill attention (kernels/attend_prefill.metal): 8 tokens × 8 Q heads per threadgroup
struct AttnPParams {
    uint nh, nkv, hd, q_row, o_row, pos0, t_base, nb;
    float scale;
};

// Sigmoid routing with a selection bias (backend/route_policy.h sigmoid_route)
struct RouteSParams {
    uint n_expert, n_used;
    float scale;
};

struct RouteParams {
    uint n_expert, n_used;
};

struct SumParams {
    uint d, n_used, nb;
};

struct PickParams {
    uint rows, per, groups;  // rows of the head, rows per threadgroup, threadgroups (at most 256)
};

static inline uint ple_ring_cap(uint kconv, uint dil, uint bmax) { return (kconv > 1u ? kconv - 1u : 0u) * dil + bmax; }
static inline uint ple_ring_slot(uint start, uint t, uint ring_cap) { return (start + t) % ring_cap; }
static inline uint ple_ring_back_slot(uint cur, uint back, uint ring_cap) { return (cur + ring_cap - back) % ring_cap; }

struct PleParams {
    uint d, hc, kconv, dil;  // stream width, streams, conv taps, dilation (n-gram order)
    uint ring_cap, start;    // ring capacity ((kconv - 1) * dil + BMAX); start = next write slot
    uint nb;                 // tokens of the pass, in order
    float eps;
};

// DFlash drafter kernels (kernels/dflash.metal)
TONA_CONST uint DF_ATTN_PARTS = 64;
static inline uint dflash_part_size(uint n) {
    const uint s = ((n + DF_ATTN_PARTS - 1) / DF_ATTN_PARTS + 63) / 64 * 64;
    return s > 64 ? s : 64;
}
static inline uint dflash_attn_c0(uint pos, uint swa, uint t) {
    const uint p_abs = pos + t;
    return (swa > 0u && p_abs + 1u > swa) ? (p_abs + 1u - swa) : 0u;
}
static inline uint dflash_max_parts(uint pos, uint nb, uint swa) {
    uint best = 0u;
    for (uint t = 0u; t < nb; ++t) {
        const uint c0 = dflash_attn_c0(pos, swa, t);
        const uint n_tot = (pos > c0 ? (pos - c0) : 0u) + nb;
        const uint ps = dflash_part_size(n_tot), parts = (n_tot + ps - 1u) / ps;
        if (parts > best) best = parts;
    }
    return best;
}

struct DFlashTapParams {
    uint d, n_feat, fi, nb, t0;
};

struct DFlashKvParams {
    uint nkv, hd, ring, nb, pos0;
};

struct DFlashConvParams {
    uint d, group, side, add_res, nb;
};

struct DFlashAttnParams {
    uint nh, nkv, hd, pos, nb, swa, ring, parts, has_sinks;
    float scale;
};

// LiLiCorr GPU scorer kernels (kernels/lilicorr.metal)
TONA_CONST uint LC_TOPK_MAX = 16;

struct LcBiasParams {
    uint rows, nb, has_scale;
};

struct LcTopkParams {
    uint vocab, slots, k, groups, per;
};

struct LcFeatParams {
    uint n, h;
    float eps;
};

struct LcSumParams {
    uint s, k, h;
};

struct LcAttnParams {
    uint n, h, heads, hd;
    float scale;
};

struct LcL2Params {
    uint n, f;
    float eps;
};

struct LcScoreParams {
    uint s, k, f;
    float scale;
};

// Kolibri 1.1 kernels (kernels/kolibri.metal)
TONA_CONST uint KOLIBRI_NVFP4_HEAD_BYTES = 72;  // 64 nibble bytes + 8 E4M3 scale bytes (head_dim = 128)
TONA_CONST uint KOLIBRI_SINK = 8;
TONA_CONST uint KOLIBRI_RECENT = 128;
TONA_CONST uint KOLIBRI_ROUTE_MAX = 12;

struct KolibriNormParams {
    uint d, nb, has_y, has_next;
    float eps;
};

struct KolibriSlideParams {
    uint nh, nkv, hd, win, rcap, pos0, nb, parts;
    float scale;
};

struct KolibriKvPackParams {
    uint nkv, pos0, nb, raw_cap, pblk, blk0, n_blks;
};

struct KolibriSparseParams {
    uint nh, nkv, n_route, pos0, nb, topk, pblk, pblks, max_blk, max_ctx, max_cells, parts;
    float inv, scale;
};

struct KolibriJoinParams {
    uint nh, nb, parts;
};

// Inkling-2-Mini (inkling2_loop) kernels (kernels/inkling.metal)
struct InklingDepthParams {
    uint d, nb, nb_stride, n_blocks, nq;
    float eps, scale;
};

struct InklingConvParams {
    uint ch, taps, n_heads, pos0, nb, hcap, has_dyn;
    float scale;
};

struct InklingClipParams {
    uint dim, heads, nb, use_w, use_tau;
    float thresh;
};

TONA_CONST uint INK_ATTN_PARTS = 64;
static inline uint ink_attn_part_size(uint n) {
    const uint s = ((n + INK_ATTN_PARTS - 1) / INK_ATTN_PARTS + 31) / 32 * 32;
    return s > 32 ? s : 32;
}
static inline uint ink_attn_max_parts(uint pos0, uint nb, uint win, uint local) {
    uint best = 0u;
    for (uint b = 0u; b < nb; ++b) {
        const uint pos = pos0 + b;
        const uint c0 = (local && pos + 1u > win) ? (pos + 1u - win) : 0u;
        const uint n = pos - c0 + 1u, ps = ink_attn_part_size(n), parts = (n + ps - 1u) / ps;
        if (parts > best) best = parts;
    }
    return best;
}

struct InklingAttnParams {
    uint nh, nkv, hd, rel, extent, win, rcap, pos0, nb, local, parts;
    float scale;
    uint kv_bits;  // 8 or 4: the cache buffer holds quantized rows of that many bits per value (models/kv_int8.h)
                   // that already hold every position of the pass; 0: F16 cells
};

struct InklingRouteParams {
    uint n_expert, n_used;
    float eps, scale;
};

struct InklingSituParams {
    uint ff, slots;
    float beta, lb;
};

struct InklingSoftcapParams {
    uint vocab, vocab_real, nb;
    float cap;
};

// Inkling-2-Mini DSpark speculative drafter kernels (kernels/dspark.metal)
TONA_CONST uint DSPARK_PICK_BLOCKS = 256;
TONA_CONST uint DSPARK_ATTN_PARTS = 64;
static inline uint dspark_attn_part_size(uint n) {
    const uint s = ((n + DSPARK_ATTN_PARTS - 1) / DSPARK_ATTN_PARTS + 31) / 32 * 32;
    return s > 32 ? s : 32;
}

struct DsparkMixParams {
    uint n, feat_stride, d;
    float eps;
};

struct DsparkRopeParams {
    uint n, nh, hd, pos0, ring, write_cache;
    float eps;
};

struct DsparkKvParams {
    uint n, width, pos0, ring;
};

struct DsparkInputParams {
    uint nb, d;
    float eps;
};

struct DsparkAttnParams {
    uint nh, nkv, hd, nb, pos, win, ring, parts;
    float scale;
};

struct DsparkMarkovInParams {
    uint rank, d, w1_bf16;
};

struct DsparkPickParams {
    uint vocab, has_bias, rank;
    float softcap;
};

// Ministral 3 kernels (kernels/ministral3.metal): NORM interleaved YaRN RoPE + Llama-4 query scale + KV store
struct M3RopeParams {
    uint nh, nkv, hd, n_rot, nb;
};

// Ministral 3 int8 KV cache (kernels/ministral3_kv8.metal); n: tokens (commit) or cells (to_f16)
struct M3Kv8Params {
    uint nkv, hd, n, pos0;
};

// Granite Docling V2 kernels (kernels/granite_docling.metal and kernels/granite_docling_vision.metal)
struct GdRopeParams {
    uint nh, nkv, hd, n_rot, nb;
};

struct GdDeepStackParams {
    uint nt, d;
};

struct GdVitGemmParams {
    uint M, N, K, has_bias, epilogue;
};

struct GdVitLnParams {
    uint d;
    float eps;
};

struct GdVitMhaParams {
    uint n_tok, n_head, hd;
    float scale;
};

struct GdVitShuffleParams {
    uint gh, gw, d, scale;
};

struct GdRouterPoolParams {
    uint n_tok, d;
};

// The page reader's language model (models/mineru/text.mm, kernels/mineru_text.metal). A row of a pass: its sequence,
// its position (it sees 0 .. at), its cache row and its three rotary positions; the layout of mineru::gpu::TextRow
struct MrTextRow {
    int seq, at, cache_row, pos_t, pos_h, pos_w;
};

struct MrNormParams {
    uint d, use_rows;  // use_rows: output row i reads row rows[i] of x
    float eps;
};

// sec_t, sec_h: the pair index where the height and the width sections of M-RoPE start
struct MrQkvParams {
    uint n_head, n_kv, hd, sec_t, sec_h;
};

struct MrAttnParams {
    uint n_head, n_kv, hd, pages_per_seq, page_rows;
    float scale;
};

TONA_METAL_END
