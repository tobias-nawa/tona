// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/matmul.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

#include "backends/metal/host_math.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/matmul_policy.h"
#include "base/env.h"

namespace tona::metal {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

// Tokens of the next f32 mat-vec dispatch with n left: chunks of 4, with TONA_METAL_MV5 as few chunks of at most 5 as
// fit, evenly split (llama.cpp mul_mv_ext: 6 as 3+3, 7 as 4+3, 8 as 4+4)
int mv_chunk(const MvConfig& c, int n) {
    if (!c.mv5) return std::min(4, n);
    const int chunks = (n + 4) / 5;
    return (n + chunks - 1) / chunks;
}

// The half MMA kernel: at least 3 tokens left, K a positive multiple of 32, whole 8-row tiles, supported type
bool use_mma(const MvConfig& c, const Mat& w, int nb) {
    static const std::set<std::string> types = {"F16", "BF16", "Q80",   "Q4K",   "Q5K",
                                                "Q6K", "Q6KT", "IQ4XS", "IQ4NL", "NVFP4"};
    // not the LM head: its 151k rows ran 2.0 ms slower per pass (research/measurements/2026-11-12-mac-q6k-tile.md)
    return c.mma && metal_use_mma_shape(w.k, w.rows, c.mma_min_rows, c.vocab, nb) && types.contains(w.kernel_type);
}

bool use_dequant_gemm(const Mat& w, int nb) {
    static const bool enabled = env::integer("TONA_METAL_DEQUANT_GEMM", 1) != 0;
    static const std::set<std::string> qtypes = {"Q4K",     "Q5K",   "Q6K",  "Q6KT", "IQ4XS", "IQ4NL",
                                                 "IQ2XXS",  "IQ2XS", "IQ2S", "IQ1S", "IQ1M",  "IQ3XXS",
                                                 "IQ3XXSR", "IQ3S",  "Q20",  "NVFP4"};
    const uint64_t bytes = (uint64_t)w.rows * w.k * 2;
    // Keep FP16 scratch L2-friendly: fast Q4K stays fused above 36 MB (avoids 42-168 MB DRAM spills on dense 14B),
    // while heavier IQ*/NVFP4/Q5K/Q6K decoders still win up to 80 MB.
    const uint64_t limit = w.kernel_type == "Q4K" ? (36ull << 20) : kDequantGemmLimitBytes;
    return enabled && nb >= 256 && w.rows >= 64 && bytes <= limit && qtypes.contains(w.kernel_type);
}

void gemm(Dispatch& d, const MvConfig& c, const Mat& w, const Buf& x, const Buf& y, int nb) {
    if (w.k == 0 || w.k % 32) throw std::runtime_error("Metal: GEMM needs K a multiple of 32");
    if (w.rows < 16) {  // a simdgroup per row (kernels/gemm.metal, gemv_narrow)
        d.run("gemv_narrow_" + w.kernel_type, {w.w, x, y}, GemmParams{w.rows, w.k, w.row_bytes, (uint32_t)nb, 0, 1},
              n1(nb), n1(32ull * w.rows));
        return;
    }
    if (use_dequant_gemm(w, nb)) {
        const bool conc = d.enc.dispatchType == MTLDispatchTypeConcurrent;
        if (conc) [d.enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const Buf& scratch = d.dev.dequant_scratch((uint64_t)w.rows * w.k * 2);
        d.run("dequant_f16_" + w.kernel_type, {w.w, scratch}, GemmParams{w.rows, w.k, w.row_bytes, 0, 0, 1},
              MTLSizeMake(w.k / 32, ceil_div(w.rows, 64), 1), n1(128));
        if (conc) [d.enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        d.run("gemm_F16", {scratch, x, y}, GemmParams{w.rows, w.k, w.k * 2, (uint32_t)nb, 0, 1},
              MTLSizeMake(ceil_div(w.rows, 64), ceil_div(nb, 64), 1), n1(128));
        return;
    }
    const std::string kn =
        (c.mma && w.kernel_type == "Q80" && w.k >= 512u && w.rows >= 64u) ? "gemm_Q80_f16" : ("gemm_" + w.kernel_type);
    d.run(kn, {w.w, x, y}, GemmParams{w.rows, w.k, w.row_bytes, (uint32_t)nb, 0, 1},
          MTLSizeMake(ceil_div(w.rows, 64), ceil_div(nb, 64), 1), n1(128));
}

}  // namespace

// Dense matrix over nb tokens: in a prefill one GEMM (tiles of 64 rows × 64 tokens), otherwise at most 4 tokens per
// mat-vec dispatch (5 with TONA_METAL_MV5). Narrow matrices (< 2048 rows) split K over 8 simdgroups, wider ones spread
// rows over 4 simdgroups (research/measurements/2026-11-11-mac-densek.md).
void mv(Dispatch& d, const MvConfig& c, const Mat& w, const Buf& x, const Buf& y, int nb) {
    if (metal_use_gemm_shape(c.gemm, w.k)) return gemm(d, c, w, x, y, nb);
    const uint32_t R = w.rows % 4 == 0 ? 4 : 1;
    MvParams p{w.rows, w.k, w.row_bytes, 0, 0, 0, 1, 0};
    for (int t0 = 0, B = 0; t0 < nb; t0 += B) {
        const Buf xt = x.at((uint64_t)t0 * w.k * 4), yt = y.at((uint64_t)t0 * w.rows * 4);
        if (use_mma(c, w, nb - t0)) {
            p.tokens = B = std::min(c.mma_tokens, nb - t0);
            d.run("mvm_" + w.kernel_type, {w.w, xt, yt, yt}, p, MTLSizeMake(w.rows / 8, 1, 1), n1(256));
            continue;
        }
        B = mv_chunk(c, nb - t0);
        const std::string name = "_" + w.kernel_type + "_r" + std::to_string(R) + "_b" + std::to_string(B);
        if (w.rows < 2048)
            d.run("mvs" + name, {w.w, xt, yt, yt}, p, MTLSizeMake(w.rows / R, 1, 1), n1(256));
        else
            d.run("mv" + name, {w.w, xt, yt, yt}, p, MTLSizeMake(ceil_div(w.rows, 4ull * R), 1, 1), n1(128));
    }
}

void mv_experts(Dispatch& d, const MvConfig& c, const Mat& w, const Buf& x, const Buf& y, const Route& r) {
    const Slots& sl = r.sl;
    const Groups& g = r.g;
    if (metal_use_gemm_shape(c.gemm, w.k)) {  // a tile column per expert; an expert has at most one slot per token
        const GemmParams p{w.rows, w.k, w.row_bytes, sl.n, (uint32_t)w.expert_bytes, sl.xdiv};
        if (c.gemm_split > 0 && !sl.tab.b) {
            const uint32_t sp = c.gemm_split;
            const uint32_t max_g = std::min<uint32_t>(sl.n, w.experts + sl.n / sp);
            const std::string kname = sp == 16u ? "gemmxg16_" : "gemmxg_";
            d.run(kname + w.kernel_type, {w.w, x, y, g.goff, g.perm, g.glist}, p,
                  MTLSizeMake(ceil_div(w.rows, 64), max_g, 1), n1(128));
            return;
        }
        const MTLSize grid = MTLSizeMake(ceil_div(w.rows, 64), ceil_div(sl.n / c.n_used, 64), w.experts);
        if (sl.tab.b)
            d.run("gemmxt_" + w.kernel_type, {x, y, g.goff, g.perm, sl.tab}, p, grid, n1(128));
        else
            d.run("gemmx_" + w.kernel_type, {w.w, x, y, g.goff, g.perm}, p, grid, n1(128));
        return;
    }
    // Grouped by expert: a threadgroup row per expert the pass uses, at most one per slot. One token: a row per slot
    // with mv, the same arithmetic as mvg with one slot, so widths stay bit-identical
    const uint32_t R = w.rows % 4 == 0 ? 4 : 1;
    const MvExpertsSpec spec{
        .rows = w.rows,
        .k = w.k,
        .row_bytes = w.row_bytes,
        .ebytes = static_cast<uint32_t>(w.expert_bytes),
        .xstride = sl.xstride,
        .xdiv = sl.xdiv,
        .mvg_split = 0u,
    };
    const MvParams p = make_mv_experts_params(spec);
    const MTLSize grid = MTLSizeMake(ceil_div(w.rows, 4ull * R), sl.n, 1);
    const std::string tr = w.kernel_type + "_r" + std::to_string(R);
    if (!metal_use_grouped_experts_mv(c.gemm, sl.grouped)) {
        if (sl.tab.b)
            d.run("mvt_" + tr, {x, y, sl.ids, sl.tab}, p, grid, n1(128));
        else if (w.kernel_type == "Q4K")
            d.run("mve_Q4K_r" + std::to_string(R), {w.w, x, y, sl.ids}, p, grid, n1(128));
        else
            d.run("mv_" + tr + "_b1", {w.w, x, y, sl.ids}, p, grid, n1(128));
        return;
    }
    MvExpertsSpec gspec = spec;
    gspec.mvg_split = c.mvg_split;  // slots per glist entry
    const MvParams pg = make_mv_experts_params(gspec);
    if (sl.tab.b) {  // one instance of at most 4 slots per weight pass (moe_table.metal)
        d.run("mvgt_" + tr, {x, y, g.goff, g.perm, g.glist, sl.tab}, pg, grid, n1(128));
        return;
    }
    const bool use_mvg2 = mvg_use_mb2(w.kernel_type, w.k, sl.n, c.n_used, c.mvg_split);
    const std::string kind = use_mvg2 ? "mvg2_" : "mvg_";
    d.run(kind + tr, {w.w, x, y, g.goff, g.perm, g.glist}, pg, grid, n1(128));
}

bool mv_experts_swiglu(Dispatch& d, const MvConfig& c, const MatPair& w, const Buf& x, const Buf& y, const Route& r) {
    const Mat& wg = w.g;
    const Mat& wu = w.u;
    const Slots& sl = r.sl;
    if (c.gemm || sl.tab.b || wg.kernel_type != "Q4K" || wu.kernel_type != "Q4K" || wg.rows != wu.rows ||
        wg.k != wu.k || wg.k < 1024u || wg.k % 256u != 0u || wg.row_bytes != wu.row_bytes ||
        wg.expert_bytes != wu.expert_bytes)
        return false;
    const MTLSize grid = MTLSizeMake(ceil_div(wg.rows, 8), sl.n, 1);
    const MvExpertsSpec spec{
        .rows = wg.rows,
        .k = wg.k,
        .row_bytes = wg.row_bytes,
        .ebytes = static_cast<uint32_t>(wg.expert_bytes),
        .xstride = sl.xstride,
        .xdiv = sl.xdiv,
        .mvg_split = 0u,
    };
    if (!sl.grouped) {
        const MvParams p = make_mv_experts_params(spec);
        d.run("mve_swiglu_q4k", {wg.w, wu.w, x, y, sl.ids}, p, grid, n1(128));
        return true;
    }
    // At b = 2 (<= 2 slots/expert), mvg2_Q4K_r4 (4 rows/SG) beats 2-row mvg_swiglu_q4k; at b >= 3, mvg_swiglu_q4k
    // avoids mvg_Q4K_r4's B=3..4 register spills and eliminates the second dispatch + swiglu_v4 pass.
    if (sl.xdiv == 0 || sl.n < 3u * sl.xdiv) return false;
    MvExpertsSpec gspec = spec;
    gspec.mvg_split = c.mvg_split;
    const MvParams pg = make_mv_experts_params(gspec);
    d.run("mvg_swiglu_q4k", {wg.w, wu.w, x, y, r.g.goff, r.g.perm, r.g.glist}, pg, grid, n1(128));
    return true;
}

}  // namespace tona::metal
