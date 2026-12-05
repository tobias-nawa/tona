// Matrix products of the prefill: Y[t][r] = sum_k W[r][k] X[t][k] for T tokens over any decoded weight type, on the
// 8x8 matrix units (simdgroup_matrix, f32: on Apple7 f16 runs at the same rate). A threadgroup computes 64 weight rows
// × 64 tokens; per K step of 32 it decodes its weight tile into threadgroup memory and loads the token tile beside it.
// Each decoded weight serves up to 64 tokens; a simdgroup whose 16 tokens lie past the end of the tile (an expert with
// few tokens) skips its products, so the work follows the token count in steps of 16.
// Every output element is reduced over K alone, in a fixed order, and never across tokens: a token's result does not
// depend on which other tokens share its tile, so where a prefill is cut does not matter (docs/use/prompt-cache.md).

constant constexpr uint GM = 64;      // weight rows per threadgroup
constant constexpr uint GT = 64;      // tokens per threadgroup
constant constexpr uint GTH = 256;    // threads per threadgroup: 8 simdgroups
constant constexpr uint GK = 32;      // K per step
constant constexpr uint GS = GK + 4;  // row stride in threadgroup memory: rows 32 floats apart share their banks
constant constexpr uint XS = GT + 4;  // the token tile is stored [k][token]

// Threadgroup memory of a tile and the source and target row of each of its tokens (-1: no token)
struct GemmTg {
    threadgroup float* ws;  // [row][k]
    threadgroup float* xs;  // [token][k]
    threadgroup int* xr;
    threadgroup int* yr;
};

struct GemmAt {
    uint r0, tid, sg, lane;
    bool contig;  // token j of the tile is row yr[0] + j for all valid j: direct stores
};

template <typename T>
static inline void gemm_load_w(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                               threadgroup float* ws) {
    for (uint i = tid; i < GM * GK / 8; i += GTH) {
        const uint r = i / (GK / 8), g = i % (GK / 8);
        float v[8];
        if (r0 + r < P.rows)
            RowAt<T>::dec(w, r0 + r, P.row_bytes, k0 / 8 + g, v);
        else
            for (int j = 0; j < 8; ++j) v[j] = 0.f;
        threadgroup float4* dst = (threadgroup float4*)(ws + r * GS + g * 8);
        dst[0] = float4(v[0], v[1], v[2], v[3]);
        dst[1] = float4(v[4], v[5], v[6], v[7]);
    }
}

static inline void gemm_load_x(device const float* x, constant GemmParams& P, uint k0, uint tid, GemmTg m) {
    for (uint i = tid; i < GT * GK / 4; i += GTH) {
        const uint t = i / (GK / 4), q = i % (GK / 4);
        const int row = m.xr[t];
        const float4 v = row >= 0 ? ((device const float4*)(x + ulong(row) * P.k + k0))[q] : float4(0.f);
        for (uint e = 0; e < 4; ++e) m.xs[(q * 4 + e) * XS + t] = v[e];
    }
}

// The 8x8 result block (rows r ... r + 7, tile tokens j ... j + 7) into y[row][r]; blocks on the edge or with scattered
// rows go through threadgroup memory
static inline void gemm_store(simdgroup_float8x8 c, device float* y, constant GemmParams& P, uint2 at, GemmTg m,
                              GemmAt a) {
    const uint r = at.x, j = at.y;
    if (a.contig && r + 8 <= P.rows && m.yr[j + 7] >= 0) {
        simdgroup_store(c, y + ulong(m.yr[j]) * P.rows + r, P.rows, ulong2(0, 0), true);
        return;
    }
    threadgroup float* stage = m.ws + a.sg * 64;
    simdgroup_store(c, stage, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = a.lane; e < 64; e += 32) {
        const int row = m.yr[j + e % 8];
        if (r + e / 8 < P.rows && row >= 0) y[ulong(row) * P.rows + r + e / 8] = stage[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// 8 simdgroups: simdgroup s takes rows (s / 4) * 32 ... + 32 and tokens (s % 4) * 16 ... + 16 of the tile
template <typename T>
static inline void gemm_body(device const uchar* w, device const float* x, device float* y, constant GemmParams& P,
                             GemmTg m, GemmAt a) {
    const uint mr = (a.sg / 4) * 32, mt = (a.sg % 4) * 16;
    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // xr, yr written
    const bool busy = m.xr[mt] >= 0;                  // tokens fill a tile from its start
    for (uint k0 = 0; k0 < P.k; k0 += GK) {
        gemm_load_w<T>(w, P, a.r0, k0, a.tid, m.ws);
        gemm_load_x(x, P, k0, a.tid, m);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; busy && kk < GK; kk += 8) {
            simdgroup_float8x8 wa[4], xb[2];
            for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], m.ws + (mr + i * 8) * GS + kk, GS);
            for (int j = 0; j < 2; ++j) simdgroup_load(xb[j], m.xs + kk * XS + mt + j * 8, XS);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4 && busy; ++i)
        for (int j = 0; j < 2; ++j) gemm_store(acc[i][j], y, P, uint2(a.r0 + mr + i * 8, mt + j * 8), m, a);
}

// Small-batch expert GEMM path (n <= 16 tokens): all 8 simdgroups split GM = 64 rows (8 rows/sg) instead of
// idling 6/8 simdgroups on the 4-token-column split. Bit-identical to gemm_body (same K=32/kk=8 MMA order).
template <typename T>
static inline void gemm_body16(device const uchar* w, device const float* x, device float* y, constant GemmParams& P,
                               GemmTg m, GemmAt a) {
    const uint mr = a.sg * 8u;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // xr, yr written
    const bool has1 = m.xr[8] >= 0;
    for (uint k0 = 0; k0 < P.k; k0 += GK) {
        gemm_load_w<T>(w, P, a.r0, k0, a.tid, m.ws);
        if (a.tid < 16u * (GK / 4u)) {
            const uint t = a.tid / (GK / 4u), q = a.tid % (GK / 4u);
            const int row = m.xr[t];
            const float4 v = row >= 0 ? ((device const float4*)(x + ulong(row) * P.k + k0))[q] : float4(0.f);
            for (uint e = 0; e < 4; ++e) m.xs[(q * 4 + e) * XS + t] = v[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < GK; kk += 8) {
            simdgroup_float8x8 wa, xb0;
            simdgroup_load(wa, m.ws + mr * GS + kk, GS);
            simdgroup_load(xb0, m.xs + kk * XS, XS);
            simdgroup_multiply_accumulate(acc0, wa, xb0, acc0);
            if (has1) {
                simdgroup_float8x8 xb1;
                simdgroup_load(xb1, m.xs + kk * XS + 8u, XS);
                simdgroup_multiply_accumulate(acc1, wa, xb1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    gemm_store(acc0, y, P, uint2(a.r0 + mr, 0u), m, a);
    if (has1) gemm_store(acc1, y, P, uint2(a.r0 + mr, 8u), m, a);
}

// FP16-staged GEMM helpers for low-bit IQ* types (1-3 bpw): half the TG memory (2x occupancy) and 2x MMA throughput
// on Apple Silicon while accumulating in FP32. Kept off for Q8_0/K-quants so synthetic 1e-4 tests stay bit-identical.
template <typename T>
struct GemmUseFp16 {
    static inline bool enabled() { return false; }
};
template <>
struct GemmUseFp16<IQ1S> {
    static inline bool enabled() { return true; }
};
template <>
struct GemmUseFp16<IQ1M> {
    static inline bool enabled() { return true; }
};
template <>
struct GemmUseFp16<IQ2XS> {
    static inline bool enabled() { return true; }
};
template <>
struct GemmUseFp16<IQ2XXS> {
    static inline bool enabled() { return true; }
};
template <>
struct GemmUseFp16<IQ2S> {
    static inline bool enabled() { return true; }
};
template <>
struct GemmUseFp16<IQ3XXS> {
    static inline bool enabled() { return true; }
};
template <>
struct GemmUseFp16<IQ3S> {
    static inline bool enabled() { return true; }
};

constant constexpr uint GS_H = GK + 8;  // half stride: 40 halfs = 80 B
constant constexpr uint XS_H = GT + 8;  // half stride: 72 halfs = 144 B

struct GemmTgH {
    threadgroup half* ws;
    threadgroup half* xs;
    threadgroup int* xr;
    threadgroup int* yr;
};

template <typename T>
static inline void gemm_load_w_h(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                                 threadgroup half* ws) {
    for (uint i = tid; i < GM * GK / 8; i += GTH) {
        const uint r = i / (GK / 8), g = i % (GK / 8);
        float v[8];
        if (r0 + r < P.rows)
            RowAt<T>::dec(w, r0 + r, P.row_bytes, k0 / 8 + g, v);
        else
            for (int j = 0; j < 8; ++j) v[j] = 0.f;
        threadgroup half4* dst = (threadgroup half4*)(ws + r * GS_H + g * 8);
        dst[0] = half4(v[0], v[1], v[2], v[3]);
        dst[1] = half4(v[4], v[5], v[6], v[7]);
    }
}

static inline void gemm_load_x_h(device const float* x, constant GemmParams& P, uint k0, uint tid, GemmTgH m) {
    for (uint i = tid; i < GT * GK / 4; i += GTH) {
        const uint t = i / (GK / 4), q = i % (GK / 4);
        const int row = m.xr[t];
        const half4 v = row >= 0 ? half4(((device const float4*)(x + ulong(row) * P.k + k0))[q]) : half4(0.h);
        for (uint e = 0; e < 4; ++e) m.xs[(q * 4 + e) * XS_H + t] = v[e];
    }
}

static inline void gemm_store_h(simdgroup_float8x8 c, device float* y, constant GemmParams& P, uint2 at, GemmTgH m,
                                GemmAt a) {
    const uint r = at.x, j = at.y;
    if (a.contig && r + 8 <= P.rows && m.yr[j + 7] >= 0) {
        simdgroup_store(c, y + ulong(m.yr[j]) * P.rows + r, P.rows, ulong2(0, 0), true);
        return;
    }
    threadgroup float* stage = (threadgroup float*)m.ws + a.sg * 64;
    simdgroup_store(c, stage, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = a.lane; e < 64; e += 32) {
        const int row = m.yr[j + e % 8];
        if (r + e / 8 < P.rows && row >= 0) y[ulong(row) * P.rows + r + e / 8] = stage[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T>
static inline void gemm_body16_h(device const uchar* w, device const float* x, device float* y, constant GemmParams& P,
                                 GemmTgH m, GemmAt a) {
    const uint mr = a.sg * 8u;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool has1 = m.xr[8] >= 0;
    for (uint k0 = 0; k0 < P.k; k0 += GK) {
        gemm_load_w_h<T>(w, P, a.r0, k0, a.tid, m.ws);
        if (a.tid < 16u * (GK / 4u)) {
            const uint t = a.tid / (GK / 4u), q = a.tid % (GK / 4u);
            const int row = m.xr[t];
            const half4 v = row >= 0 ? half4(((device const float4*)(x + ulong(row) * P.k + k0))[q]) : half4(0.h);
            for (uint e = 0; e < 4; ++e) m.xs[(q * 4 + e) * XS_H + t] = v[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < GK; kk += 8) {
            simdgroup_half8x8 wa, xb0;
            simdgroup_load(wa, m.ws + mr * GS_H + kk, GS_H);
            simdgroup_load(xb0, m.xs + kk * XS_H, XS_H);
            simdgroup_multiply_accumulate(acc0, wa, xb0, acc0);
            if (has1) {
                simdgroup_half8x8 xb1;
                simdgroup_load(xb1, m.xs + kk * XS_H + 8u, XS_H);
                simdgroup_multiply_accumulate(acc1, wa, xb1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    gemm_store_h(acc0, y, P, uint2(a.r0 + mr, 0u), m, a);
    if (has1) gemm_store_h(acc1, y, P, uint2(a.r0 + mr, 8u), m, a);
}

template <typename T>
static inline void gemm_body_h(device const uchar* w, device const float* x, device float* y, constant GemmParams& P,
                               GemmTgH m, GemmAt a) {
    const uint mr = (a.sg / 4) * 32, mt = (a.sg % 4) * 16;
    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool busy = m.xr[mt] >= 0;
    for (uint k0 = 0; k0 < P.k; k0 += GK) {
        gemm_load_w_h<T>(w, P, a.r0, k0, a.tid, m.ws);
        gemm_load_x_h(x, P, k0, a.tid, m);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; busy && kk < GK; kk += 8) {
            simdgroup_half8x8 wa[4], xb[2];
            for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], m.ws + (mr + i * 8) * GS_H + kk, GS_H);
            for (int j = 0; j < 2; ++j) simdgroup_load(xb[j], m.xs + kk * XS_H + mt + j * 8, XS_H);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4 && busy; ++i)
        for (int j = 0; j < 2; ++j) gemm_store_h(acc[i][j], y, P, uint2(a.r0 + mr + i * 8, mt + j * 8), m, a);
}

// Dense: tokens t0 ... t0 + 63 of x and y
template <typename T>
kernel void gemm(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                 device float* y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[GM * GS], xs[GK * XS];
    threadgroup int xr[GT], yr[GT];
    if (tid < GT) xr[tid] = yr[tid] = tg.y * GT + tid < P.tokens ? int(tg.y * GT + tid) : -1;
    gemm_body<T>(w, x, y, P, GemmTg{ws, xs, xr, yr}, GemmAt{tg.x * GM, tid, sg, lane, true});
}

struct GemmxIo {
    device const uchar* we;
    device const float* x;
    device float* y;
    device const int* perm;
    int first, n;
};

template <typename T>
static inline void gemmx_dispatch(GemmxIo io, constant GemmParams& P, GemmTg m, GemmAt at) {
    if (at.tid < GT) {
        const int s = int(at.tid) < io.n ? io.perm[io.first + int(at.tid)] : -1;
        m.xr[at.tid] = s >= 0 ? s / int(P.xdiv) : -1;
        m.yr[at.tid] = s;
    }
    if (GemmUseFp16<T>::enabled()) {
        threadgroup half* hb = (threadgroup half*)m.ws;
        const GemmTgH tgh{hb, hb + GM * GS_H, m.xr, m.yr};
        if (io.n <= 16)
            gemm_body16_h<T>(io.we, io.x, io.y, P, tgh, at);
        else
            gemm_body_h<T>(io.we, io.x, io.y, P, tgh, at);
        return;
    }
    if (io.n <= 16)
        gemm_body16<T>(io.we, io.x, io.y, P, m, at);
    else
        gemm_body<T>(io.we, io.x, io.y, P, m, at);
}

// Routed experts grouped by expert (tg.z): the tile takes slots off[e] + tg.y * 64 ... of the slot list perm
template <typename T>
kernel void gemmx(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                  device float* y [[buffer(2)]], device const int* off [[buffer(3)]],
                  device const int* perm [[buffer(4)]], constant GemmParams& P [[buffer(5)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const int first = off[tg.z] + int(tg.y * GT), n = off[tg.z + 1] - first;
    if (n <= 0) return;
    threadgroup float tg_buf[GM * GS + GK * XS];
    threadgroup int xr[GT], yr[GT];
    gemmx_dispatch<T>({w + ulong(tg.z) * P.ebytes, x, y, perm, first, n}, P, {tg_buf, tg_buf + GM * GS, xr, yr},
                      GemmAt{tg.x * GM, tid, sg, lane, false});
}

// Compacted routed-expert GEMM over glist (split = 64): avoids launching empty TGs for sparse 384-expert MoE
template <typename T>
kernel void gemmxg(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], device const int* off [[buffer(3)]],
                   device const int* perm [[buffer(4)]], device const int* glist [[buffer(5)]],
                   constant GemmParams& P [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const int g = glist[tg.y];
    if (g < 0) return;
    const uint e = uint(g & 0xffff), chunk = uint(g >> 16);
    const int first = off[e] + int(chunk * GT), n = off[e + 1] - first;
    if (n <= 0) return;
    threadgroup float tg_buf[GM * GS + GK * XS];
    threadgroup int xr[GT], yr[GT];
    gemmx_dispatch<T>({w + ulong(e) * P.ebytes, x, y, perm, first, n}, P, {tg_buf, tg_buf + GM * GS, xr, yr},
                      GemmAt{tg.x * GM, tid, sg, lane, false});
}

// Matrices of fewer than 16 rows (the gated reads' inject, 4 rows): a GEMM tile of 64 rows would idle 94 % of its
// work. Threadgroup per token, simdgroup per row; lane l sums the groups l, l + 32, ... and the lanes add in a fixed
// order, so a token's result does not depend on the other tokens.
template <typename T>
kernel void gemv_narrow(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                        device float* y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
                        uint t [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    if (sg >= P.rows) return;
    device const float4* xt = (device const float4*)(x + ulong(t) * P.k);
    float acc = 0.f;
    for (uint g = lane; g < P.k / 8; g += 32) {
        float v[8];
        RowAt<T>::dec(w, sg, P.row_bytes, g, v);
        acc += dot(float4(v[0], v[1], v[2], v[3]), xt[2 * g]) + dot(float4(v[4], v[5], v[6], v[7]), xt[2 * g + 1]);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[ulong(t) * P.rows + sg] = acc;
}

// clang-format off
#define GEMM(T) \
    template [[host_name("gemm_" #T)]] kernel void gemm<T>(device const uchar*, device const float*, device float*, \
                                                           constant GemmParams&, uint2, uint, uint, uint); \
    template [[host_name("gemmx_" #T)]] kernel void gemmx<T>(device const uchar*, device const float*, device float*, \
        device const int*, device const int*, constant GemmParams&, uint3, uint, uint, uint); \
    template [[host_name("gemmxg_" #T)]] kernel void gemmxg<T>(device const uchar*, device const float*, device float*, \
        device const int*, device const int*, device const int*, constant GemmParams&, uint2, uint, uint, uint); \
    template [[host_name("gemv_narrow_" #T)]] kernel void gemv_narrow<T>(device const uchar*, device const float*, \
        device float*, constant GemmParams&, uint, uint, uint);
GEMM(F32)
GEMM(F16)
GEMM(BF16)
GEMM(Q80)
GEMM(Q4K)
GEMM(Q5K)
GEMM(Q6K)
GEMM(IQ4XS)
GEMM(IQ4NL)
GEMM(IQ2XXS)
GEMM(IQ2XS)
GEMM(IQ2S)
GEMM(IQ1S)
GEMM(IQ1M)
GEMM(IQ3XXS)
GEMM(IQ3XXSR)
// tile type: dense matrices only, no expert GEMM
template [[host_name("gemm_Q6KT")]] kernel void gemm<Q6KT>(device const uchar*, device const float*, device float*,
                                                          constant GemmParams&, uint2, uint, uint, uint);
template [[host_name("gemv_narrow_Q6KT")]] kernel void gemv_narrow<Q6KT>(device const uchar*, device const float*,
                                                                        device float*, constant GemmParams&, uint, uint,
                                                                        uint);
GEMM(IQ3S)
GEMM(Q20)
GEMM(NVFP4)
// clang-format on
