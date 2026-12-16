// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Building blocks of the op programs that every architecture uses: matvec phases and ops.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string_view>

#include "backends/hip/kernels/matvec/matvec_types.h"
#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/runtime/mega_build.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"
#include "gguf/quant.h"

namespace tona::gpu {

namespace {

// Dense formats whose int8 tasks may run on the wide (WMMA) path
bool wide_type(uint32_t type) {
    return type == 8 || type == 12 || type == 13 || type == 14 || type == 23 || type == 1019 || type == 16 ||
           type == 40;
}

void check_norm_war_race(const MegaOp& o) {
    if (o.kind == OP_RES_NORM && res_norm_has_war_race(o.p[0], o.p[1], o.p[2], o.p[3]))
        throw std::invalid_argument(
            "gpu::Mega: OP_RES_NORM Rout must not alias R when y and w are non-null (cross-block WAR race)");
    if (o.kind == OP_SANDWICH_NORM && sandwich_norm_has_war_race(o.p[0], o.p[1], o.p[3], o.p[4]))
        throw std::invalid_argument(
            "gpu::Mega: OP_SANDWICH_NORM Rout must not alias R when y and w_next are non-null (cross-block WAR race)");
    if (o.kind == OP_COMBINE_NORM && res_norm_has_war_race(o.p[0], o.p[1], o.p[4], o.p[3]))
        throw std::invalid_argument(
            "gpu::Mega: OP_COMBINE_NORM Rout must not alias R when y and w are non-null (cross-block WAR race)");
    if (o.kind == OP_NORM && norm_has_war_race(o.p[0], o.p[2]))
        throw std::invalid_argument("gpu::Mega: OP_NORM out must not alias x (cross-block WAR race)");
}

}  // namespace

void ProgramBuilder::mv_begin() { phase0_ = (int)tg_.tasks->size(); }

void ProgramBuilder::mv_end(const char* label) const {
    MegaOp o;
    o.kind = OP_MATVEC, o.a = phase0_, o.b = (int)tg_.tasks->size();
    if (o.b > o.a) tg_.ops->push_back(o), tg_.labels->emplace_back(label);
}

// Distances per token come from the buffers
void ProgramBuilder::add(const Mv& mv) { add(mv, MvExtra{}); }

void ProgramBuilder::add(const Mv& mv, const MvExtra& ex) {
    MegaTask t;
    const bool q8 = g_.int8_ && mv.xq && matvec_q8_supported(mv.type);
    // Any format without a dispatch_float loop (TONA_Q6_K_T, NVFP4, IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M) would silently
    // compute nothing when int8 x is absent or disabled.
    if (!mega_matvec_path_supported(mv.type, q8))
        throw std::runtime_error(
            std::format("gpu::Mega: ggml type {} has no float matvec path (requires int8 x)", mv.type));
    t.t = {mv.type, mv.in, mv.rows, mv.w, mv.x, mv.y, q8 ? *mv.xq : Q8Vec{}};
    t.slot_e = ex.slot_e, t.slot_stride = ex.slot_stride, t.act_scale = ex.act_scale;
    t.xb = g_.stride_of(mv.x);
    t.yb = g_.stride_of(mv.y);
    if (q8 && g_.stride_of(mv.xq->q) != t.xb)
        throw std::runtime_error("gpu::Mega: distance per token of x and of int8 x differ");
    // Wide passes: dense int8 tasks of the target model whose x also exists as float. Only matrices with many rows:
    // wide_loop runs 16 rows per wave over the whole row length, with few rows too few waves work (320 x 10240: 20
    // of 512). TONA_WIDE_ROWS = minimum number of rows
    static const int64_t wide_rows = env::integer("TONA_WIDE_ROWS", 4096);
    t.wide = wide_mark_ && q8 && mv.in % 64 == 0 && mv.rows >= wide_rows && wide_type(mv.type);
    tg_.tasks->push_back(t);
}

void ProgramBuilder::addw(const TensorInfo& t, const void* w, const float* x, const Q8Vec* xq, float* y,
                          float act_scale) {
    const int64_t in = (int64_t)t.dims[0];
    add({g_.weight_type(t, w), in, (int64_t)t.elements() / in, w, x, xq, y}, {-1, 0, act_scale});
}

void ProgramBuilder::op(int kind, std::initializer_list<void*> p, std::initializer_list<int> i,
                        std::initializer_list<float> f) const {
    MegaOp o;
    o.kind = kind;
    int k = 0;
    for (void* v : p) o.p[k++] = v;
    k = 0;
    for (int v : i) o.i[k++] = v;
    k = 0;
    for (float v : f) o.f[k++] = v;
    check_norm_war_race(o);
    tg_.ops->push_back(o);
    tg_.labels->emplace_back(kind_names[kind]);
}

// One task for UMAX expert places at once (before: 2 per expert; the bookkeeping per task cost more than the work)
void ProgramBuilder::group(const Mv& mv, int64_t slot_bytes, int64_t x_e, int64_t y_e) {
    add(mv, {0, slot_bytes, 0});
    tg_.tasks->back().n_exp = UMAX, tg_.tasks->back().x_e = x_e, tg_.tasks->back().y_e = y_e;
}

PfW ProgramBuilder::pw(const TensorInfo& t, const void* w) const {
    const int64_t in = (int64_t)t.dims[0];
    return PfW{g_.weight_type(t, w), in, (int64_t)t.elements() / in, w};
}

namespace {

bool pack_router_f16(const TensorInfo& t, std::vector<uint16_t>& out) {
    const size_t n = t.elements();
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        float v = 0.0f;
        std::memcpy(&v, t.data + i * sizeof(float), sizeof(float));
        if (!std::isfinite(v) || std::fabs(v) > 65504.0f) return false;
        out[i] = tona::fp32_to_fp16(v);
    }
    return true;
}

bool pack_router_q8(const TensorInfo& t, std::vector<uint8_t>& out) {
    const size_t n = t.elements();
    if (n % 32 != 0 || t.dims[0] % 32 != 0) return false;
    const size_t nb = n / 32;
    out.resize(nb * 34);
    for (size_t b = 0; b < nb; ++b) {
        float vals[32], amax = 0.0f;
        std::memcpy(vals, t.data + b * 32 * sizeof(float), sizeof(vals));
        for (float v : vals) {
            if (!std::isfinite(v)) return false;
            amax = std::max(amax, std::fabs(v));
        }
        const uint16_t dh = tona::fp32_to_fp16(amax / 127.0f);
        const float d = tona::fp16_to_fp32(dh);
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t* dst = out.data() + b * 34;
        std::memcpy(dst, &dh, 2);
        for (int j = 0; j < 32; ++j)
            dst[2 + j] = (uint8_t)(int8_t)std::clamp<int>((int)std::lround(vals[j] * inv), -127, 127);
    }
    return true;
}

}  // namespace

std::pair<const void*, uint32_t> ProgramBuilder::upload_router(const TensorInfo& t, uint32_t default_type) {
    uint32_t want = default_type;
    if (const char* env_q = env::text("TONA_ROUTER_QUANT")) {
        const std::string_view mode(env_q);
        want = mode == "q8" ? 8u : mode == "f16" ? 1u : 0u;
    }
    if (t.type == 0 && t.data && want == 8u) {
        std::vector<uint8_t> q8;
        if (pack_router_q8(t, q8)) return {dev_buf(q8.data(), q8.size()), 8u};
    } else if (t.type == 0 && t.data && want == 1u) {
        std::vector<uint16_t> f16;
        if (pack_router_f16(t, f16)) return {dev_buf(f16.data(), f16.size() * sizeof(uint16_t)), 1u};
    }
    const void* w = g_.upload(t);
    return {w, g_.weight_type(t, w)};
}

}  // namespace tona::gpu
