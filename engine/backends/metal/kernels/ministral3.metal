// Kernels for mistral3 (Ministral 3 14B Instruct): NORM (interleaved) YaRN RoPE with precomputed double-precision
// cos/sin tables from the host (including Llama-4 query temperature scaling), fused with KV cache store, plus
// decode-fused Q4_K gate+up+SwiGLU and Q+K+V projections (8-lanes-per-superblock Q4_K dot product, 100 % width
// bit-identical across B = 1..4).

// In-place NORM interleaved RoPE on Q: pairs (2i, 2i+1) rotated by cs[t][i], cs[t][half + i] (already multiplied by
// q_scale on the host). Any trailing unrotated dims >= n_rot are scaled by qscale[t].
kernel void m3_rope_norm_q(device float* q [[buffer(0)]], device const float* cs [[buffer(1)]],
                           device const float* qscale [[buffer(2)]], constant M3RopeParams& P [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const uint h = tg.x, t = tg.y, half_rot = P.n_rot / 2;
    device float* qp = q + (ulong(t) * P.nh + h) * P.hd;
    device const float* cst = cs + ulong(t) * P.n_rot;
    if (i < half_rot) {
        const float c = cst[i], s = cst[half_rot + i];
        const float x0 = qp[2 * i], x1 = qp[2 * i + 1];
        qp[2 * i] = x0 * c - x1 * s;
        qp[2 * i + 1] = x0 * s + x1 * c;
    } else if (2 * i + 1 < P.hd) {
        const float qs = qscale[t];
        qp[2 * i] *= qs;
        qp[2 * i + 1] *= qs;
    }
}

static inline half m3_clamp_f16(float v) { return isfinite(v) ? half(clamp(v, -65504.f, 65504.f)) : half(v); }

// NORM interleaved RoPE on K + direct store of K and V into the linear KV cache (at pos0 offset bound by caller).
template <bool FP16>
kernel void m3_rope_norm_kv_impl(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                                 device const float* cs [[buffer(2)]], device void* kc [[buffer(3)]],
                                 device void* vc [[buffer(4)]], constant M3RopeParams& P [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const uint kh = tg.x, t = tg.y, half_rot = P.n_rot / 2;
    const ulong off = (ulong(t) * P.nkv + kh) * P.hd + 2 * i;
    if (2 * i + 1 >= P.hd) return;
    float k0 = k[off], k1 = k[off + 1];
    if (i < half_rot) {
        device const float* cst = cs + ulong(t) * P.n_rot;
        const float c = cst[i], s = cst[half_rot + i];
        const float r0 = k0 * c - k1 * s;
        const float r1 = k0 * s + k1 * c;
        k0 = r0;
        k1 = r1;
    }
    const float v0 = v[off], v1 = v[off + 1];
    if (FP16) {
        device half* kdst = (device half*)kc + off;
        device half* vdst = (device half*)vc + off;
        kdst[0] = m3_clamp_f16(k0), kdst[1] = m3_clamp_f16(k1);
        vdst[0] = m3_clamp_f16(v0), vdst[1] = m3_clamp_f16(v1);
    } else {
        device float* kdst = (device float*)kc + off;
        device float* vdst = (device float*)vc + off;
        kdst[0] = k0, kdst[1] = k1;
        vdst[0] = v0, vdst[1] = v1;
    }
}

// Single-dispatch fused Q RoPE + K RoPE + KV cache store (grid.x = nh + nkv, saves 40 dispatches/pass).
template <bool FP16>
kernel void m3_rope_norm_qkv_impl(device float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                                  device const float* v [[buffer(2)]], device const float* cs_q [[buffer(3)]],
                                  device const float* cs_k [[buffer(4)]], device const float* qscale [[buffer(5)]],
                                  device void* kc [[buffer(6)]], device void* vc [[buffer(7)]],
                                  constant M3RopeParams& P [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint i [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const uint t = tg.y, half_rot = P.n_rot / 2;
    if (2 * i + 1 >= P.hd) return;
    if (tg.x < P.nh) {
        device float* qp = q + (ulong(t) * P.nh + tg.x) * P.hd;
        if (i < half_rot) {
            device const float* cst = cs_q + ulong(t) * P.n_rot;
            const float c = cst[i], s = cst[half_rot + i];
            const float x0 = qp[2 * i], x1 = qp[2 * i + 1];
            qp[2 * i] = x0 * c - x1 * s;
            qp[2 * i + 1] = x0 * s + x1 * c;
        } else {
            const float qs = qscale[t];
            qp[2 * i] *= qs;
            qp[2 * i + 1] *= qs;
        }
        return;
    }
    const uint kh = tg.x - P.nh;
    const ulong off = (ulong(t) * P.nkv + kh) * P.hd + 2 * i;
    float k0 = k[off], k1 = k[off + 1];
    if (i < half_rot) {
        device const float* cst = cs_k + ulong(t) * P.n_rot;
        const float c = cst[i], s = cst[half_rot + i];
        const float r0 = k0 * c - k1 * s;
        const float r1 = k0 * s + k1 * c;
        k0 = r0;
        k1 = r1;
    }
    const float v0 = v[off], v1 = v[off + 1];
    if (FP16) {
        device half* kdst = (device half*)kc + off;
        device half* vdst = (device half*)vc + off;
        kdst[0] = m3_clamp_f16(k0), kdst[1] = m3_clamp_f16(k1);
        vdst[0] = m3_clamp_f16(v0), vdst[1] = m3_clamp_f16(v1);
    } else {
        device float* kdst = (device float*)kc + off;
        device float* vdst = (device float*)vc + off;
        kdst[0] = k0, kdst[1] = k1;
        vdst[0] = v0, vdst[1] = v1;
    }
}

static inline float m3_sum4(float4 v) { return (v.x + v.y) + (v.z + v.w); }

static inline void m3_k4_sc_mn(uint idx, uint s0, uint s1, uint s2, thread uint& sc, thread uint& mn) {
    const uint sh = (idx & 3u) << 3;
    sc = idx < 4u ? ((s0 >> sh) & 63u) : (((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4));
    mn = idx < 4u ? ((s1 >> sh) & 63u) : (((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4));
}

struct M3X32 {
    float4 l0, l1, l2, l3, h0, h1, h2, h3;
    float sl, sh;
};

static inline M3X32 m3_load_x32(device const float* xp) {
    device const float4* xl = (device const float4*)xp;
    device const float4* xh = xl + 8;
    M3X32 r;
    r.l0 = xl[0], r.l1 = xl[1], r.l2 = xl[2], r.l3 = xl[3];
    r.h0 = xh[0], r.h1 = xh[1], r.h2 = xh[2], r.h3 = xh[3];
    r.sl = m3_sum4((r.l0 + r.l1) + (r.l2 + r.l3));
    r.sh = m3_sum4((r.h0 + r.h1) + (r.h2 + r.h3));
    return r;
}

// 8-lanes-per-superblock Q4_K dot (4 superblocks = 1024 weights/iter, 16-byte uint4 header + qs loads = 32
// weights/lane) in full FP32 arithmetic for exact oracle parity and width bit-identity.
template <int B>
static inline void m3_dot32_q4k(device const uchar* blk, uint c, uint sub, thread const M3X32 (&xv)[B],
                                thread float (&acc)[B]) {
    const uint4 hdr = *(device const uint4*)blk;
    const uint4 q = *(device const uint4*)(blk + 16u + (c << 5) + (sub << 4));
    const half2 dm = as_type<half2>(hdr.x);
    uint sc0, mn0, sc1, mn1;
    m3_k4_sc_mn(c << 1, hdr.y, hdr.z, hdr.w, sc0, mn0);
    m3_k4_sc_mn((c << 1) | 1u, hdr.y, hdr.z, hdr.w, sc1, mn1);
    const float dl0 = float(dm.x) * float(sc0), ml0 = float(dm.y) * float(mn0);
    const float dl1 = float(dm.x) * float(sc1), ml1 = float(dm.y) * float(mn1);
    const uint4 ql = q & 0x0F0F0F0Fu, qh = (q >> 4) & 0x0F0F0F0Fu;
    for (int b = 0; b < B; ++b) {
        const float dlo =
            (dot(float4(as_type<uchar4>(ql.x)), xv[b].l0) + dot(float4(as_type<uchar4>(ql.y)), xv[b].l1)) +
            (dot(float4(as_type<uchar4>(ql.z)), xv[b].l2) + dot(float4(as_type<uchar4>(ql.w)), xv[b].l3));
        const float dhi =
            (dot(float4(as_type<uchar4>(qh.x)), xv[b].h0) + dot(float4(as_type<uchar4>(qh.y)), xv[b].h1)) +
            (dot(float4(as_type<uchar4>(qh.z)), xv[b].h2) + dot(float4(as_type<uchar4>(qh.w)), xv[b].h3));
        acc[b] += (dl0 * dlo - ml0 * xv[b].sl) + (dl1 * dhi - ml1 * xv[b].sh);
    }
}

// 8-lanes-per-superblock Q6_K dot (4 superblocks = 1024 weights/iter, 32 weights/lane: 16 at ql_lo + 16 at ql_hi).
// Lane l in 0..7: n = l >> 2 (half 0/1 of 256), qh_p = (l >> 1) & 1 (pair of quarters: {0,2} or {1,3}),
// sub = l & 1 (16-weight sub-half within each 32-weight quarter).
struct M3X32Q6 {
    float4 a0, a1, a2, a3, b0, b1, b2, b3;
    float sa, sb;
};

static inline M3X32Q6 m3_load_x32_q6(device const float* xp) {
    device const float4* xa = (device const float4*)xp;
    device const float4* xb = xa + 16;  // +64 floats (quarter + 2)
    M3X32Q6 r;
    r.a0 = xa[0], r.a1 = xa[1], r.a2 = xa[2], r.a3 = xa[3];
    r.b0 = xb[0], r.b1 = xb[1], r.b2 = xb[2], r.b3 = xb[3];
    r.sa = m3_sum4((r.a0 + r.a1) + (r.a2 + r.a3));
    r.sb = m3_sum4((r.b0 + r.b1) + (r.b2 + r.b3));
    return r;
}

template <int B>
static inline void m3_dot32_q6k(device const uchar* blk, uint n, uint qp, uint sub, thread const M3X32Q6 (&xv)[B],
                                thread float (&acc)[B]) {
    const float d = h2f(blk + 208u);
    device const char* sc = (device const char*)(blk + 192u + (n << 3));
    const float da = d * float(sc[(qp << 1) + sub]);
    const float db = d * float(sc[((qp + 2u) << 1) + sub]);
    const uint l0 = sub << 4;
    const uint2 ql0 = load8_a2(blk + (n << 6) + (qp << 5) + l0);
    const uint2 ql1 = load8_a2(blk + (n << 6) + (qp << 5) + l0 + 8u);
    const uint2 qh0 = load8_a2(blk + 128u + (n << 5) + l0);
    const uint2 qh1 = load8_a2(blk + 128u + (n << 5) + l0 + 8u);
    const uint s2a = qp << 1, s2b = (qp + 2u) << 1;
    const uint a0 = (ql0.x & 0x0F0F0F0Fu) | (((qh0.x >> s2a) & 0x03030303u) << 4);
    const uint a1 = (ql0.y & 0x0F0F0F0Fu) | (((qh0.y >> s2a) & 0x03030303u) << 4);
    const uint a2 = (ql1.x & 0x0F0F0F0Fu) | (((qh1.x >> s2a) & 0x03030303u) << 4);
    const uint a3 = (ql1.y & 0x0F0F0F0Fu) | (((qh1.y >> s2a) & 0x03030303u) << 4);
    const uint b0 = ((ql0.x >> 4) & 0x0F0F0F0Fu) | (((qh0.x >> s2b) & 0x03030303u) << 4);
    const uint b1 = ((ql0.y >> 4) & 0x0F0F0F0Fu) | (((qh0.y >> s2b) & 0x03030303u) << 4);
    const uint b2 = ((ql1.x >> 4) & 0x0F0F0F0Fu) | (((qh1.x >> s2b) & 0x03030303u) << 4);
    const uint b3 = ((ql1.y >> 4) & 0x0F0F0F0Fu) | (((qh1.y >> s2b) & 0x03030303u) << 4);
    for (int b = 0; b < B; ++b) {
        const float va = (dot(float4(as_type<uchar4>(a0)), xv[b].a0) + dot(float4(as_type<uchar4>(a1)), xv[b].a1)) +
                         (dot(float4(as_type<uchar4>(a2)), xv[b].a2) + dot(float4(as_type<uchar4>(a3)), xv[b].a3));
        const float vb = (dot(float4(as_type<uchar4>(b0)), xv[b].b0) + dot(float4(as_type<uchar4>(b1)), xv[b].b1)) +
                         (dot(float4(as_type<uchar4>(b2)), xv[b].b2) + dot(float4(as_type<uchar4>(b3)), xv[b].b3));
        acc[b] += da * (va - 32.0f * xv[b].sa) + db * (vb - 32.0f * xv[b].sb);
    }
}

// 8-lanes-per-superblock Q4_K matvec (2 rows/simdgroup, 2 simdgroups = 4 rows/TG) for attn_output and ffn_down.
template <int B>
kernel void m3_mv_q4k_impl(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                           device float* y [[buffer(2)]], constant M3MvParams& P [[buffer(3)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg * 2u + sg) * 2u;
    if (r0 >= P.rows) return;
    const uint sb_lane = lane >> 3, l = lane & 7u, c = l >> 1, sub = l & 1u;
    const uint n_sb = P.k >> 8, x_off = (c << 6) + (sub << 4);
    const bool has1 = r0 + 1u < P.rows;
    float a0[B], a1[B];
    for (int b = 0; b < B; ++b) a0[b] = 0.f, a1[b] = 0.f;
    device const uchar* p0 = w + ulong(r0) * P.row_bytes;
    device const uchar* p1 = p0 + P.row_bytes;
    for (uint sb = sb_lane; sb < n_sb; sb += 4u) {
        M3X32 xv[B];
        for (int b = 0; b < B; ++b) xv[b] = m3_load_x32(x + ulong(b) * P.k + (sb << 8) + x_off);
        const ulong bo = ulong(sb) * 144u;
        m3_dot32_q4k<B>(p0 + bo, c, sub, xv, a0);
        if (has1) m3_dot32_q4k<B>(p1 + bo, c, sub, xv, a1);
    }
    for (int b = 0; b < B; ++b) {
        const float s0 = simd_sum(a0[b]);
        if (lane == 0u) y[ulong(b) * P.rows + r0] = s0;
        if (has1) {
            const float s1 = simd_sum(a1[b]);
            if (lane == 0u) y[ulong(b) * P.rows + r0 + 1u] = s1;
        }
    }
}

// 8-lanes-per-superblock Q6_K matvec (4 rows/simdgroup, 16 rows/TG) for Q6_K attn_v, ffn_down, and lm_head.
template <int B>
kernel void m3_mv_q6k_impl(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                           device float* y [[buffer(2)]], constant M3MvParams& P [[buffer(3)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg * 4u + sg) * 4u;
    if (r0 >= P.rows) return;
    const uint sb_lane = lane >> 3, l = lane & 7u, n = l >> 2, qp = (l >> 1) & 1u, sub = l & 1u;
    const uint n_sb = P.k >> 8, x_off = (n << 7) + (qp << 5) + (sub << 4);
    float acc[4][B];
    for (int r = 0; r < 4; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    device const uchar* pw = w + ulong(r0) * P.row_bytes;
    for (uint sb = sb_lane; sb < n_sb; sb += 4u) {
        M3X32Q6 xv[B];
        for (int b = 0; b < B; ++b) xv[b] = m3_load_x32_q6(x + ulong(b) * P.k + (sb << 8) + x_off);
        const ulong bo = ulong(sb) * 210u;
        for (int r = 0; r < 4; ++r)
            if (r0 + uint(r) < P.rows) m3_dot32_q6k<B>(pw + ulong(r) * P.row_bytes + bo, n, qp, sub, xv, acc[r]);
    }
    for (int r = 0; r < 4; ++r) {
        if (r0 + uint(r) >= P.rows) break;
        for (int b = 0; b < B; ++b) {
            const float s = simd_sum(acc[r][b]);
            if (lane == 0u) y[ulong(b) * P.rows + r0 + uint(r)] = s;
        }
    }
}

// Fused gate + up + SwiGLU Q4_K matvec (1 output row = 1 gate + 1 up per simdgroup, 2 simdgroups = 2 rows/TG).
template <int B>
kernel void m3_mv_swiglu_q4k_impl(device const uchar* wg [[buffer(0)]], device const uchar* wu [[buffer(1)]],
                                  device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                                  constant M3SwigluParams& P [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = tg * 2u + sg;
    if (r0 >= P.rows) return;
    const uint sb_lane = lane >> 3, l = lane & 7u, c = l >> 1, sub = l & 1u;
    const uint n_sb = P.k >> 8, x_off = (c << 6) + (sub << 4);
    float ga[B], ua[B];
    for (int b = 0; b < B; ++b) ga[b] = 0.f, ua[b] = 0.f;
    device const uchar* pg = wg + ulong(r0) * P.row_bytes;
    device const uchar* pu = wu + ulong(r0) * P.row_bytes;
    for (uint sb = sb_lane; sb < n_sb; sb += 4u) {
        M3X32 xv[B];
        for (int b = 0; b < B; ++b) xv[b] = m3_load_x32(x + ulong(b) * P.k + (sb << 8) + x_off);
        const ulong bo = ulong(sb) * 144u;
        m3_dot32_q4k<B>(pg + bo, c, sub, xv, ga);
        m3_dot32_q4k<B>(pu + bo, c, sub, xv, ua);
    }
    for (int b = 0; b < B; ++b) {
        const float gv = simd_sum(ga[b]), uv = simd_sum(ua[b]);
        if (lane == 0u) y[ulong(b) * P.rows + r0] = siluf(gv) * uv;
    }
}

// Fused Q + K (+ V when has_v) Q4_K matvec (2 rows/simdgroup, 2 simdgroups = 4 rows/TG): 8 lanes/superblock.
template <int B>
kernel void m3_mv_qkv_q4k_impl(device const uchar* wq [[buffer(0)]], device const uchar* wk [[buffer(1)]],
                               device const uchar* wv [[buffer(2)]], device const float* x [[buffer(3)]],
                               device float* oq [[buffer(4)]], device float* ok [[buffer(5)]],
                               device float* ov [[buffer(6)]], constant M3QkvParams& P [[buffer(7)]],
                               uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg * 2u + sg) * 2u;
    const uint total = P.nq + P.nkv + (P.has_v ? P.nkv : 0u);
    if (r0 >= total) return;
    device const uchar* w = wq;
    device float* y = oq;
    uint lr = r0, rows = P.nq;
    if (r0 >= P.nq + P.nkv) {
        w = wv, y = ov, lr = r0 - P.nq - P.nkv, rows = P.nkv;
    } else if (r0 >= P.nq) {
        w = wk, y = ok, lr = r0 - P.nq, rows = P.nkv;
    }
    const uint sb_lane = lane >> 3, l = lane & 7u, c = l >> 1, sub = l & 1u;
    const uint n_sb = P.k >> 8, x_off = (c << 6) + (sub << 4);
    float a0[B], a1[B];
    for (int b = 0; b < B; ++b) a0[b] = 0.f, a1[b] = 0.f;
    device const uchar* p0 = w + ulong(lr) * P.row_bytes;
    device const uchar* p1 = p0 + P.row_bytes;
    for (uint sb = sb_lane; sb < n_sb; sb += 4u) {
        M3X32 xv[B];
        for (int b = 0; b < B; ++b) xv[b] = m3_load_x32(x + ulong(b) * P.k + (sb << 8) + x_off);
        const ulong bo = ulong(sb) * 144u;
        m3_dot32_q4k<B>(p0 + bo, c, sub, xv, a0);
        m3_dot32_q4k<B>(p1 + bo, c, sub, xv, a1);
    }
    for (int b = 0; b < B; ++b) {
        const float s0 = simd_sum(a0[b]), s1 = simd_sum(a1[b]);
        if (lane == 0u) {
            y[ulong(b) * rows + lr] = s0;
            y[ulong(b) * rows + lr + 1u] = s1;
        }
    }
}

// clang-format off
template [[host_name("m3_rope_norm_kv_f16")]] kernel void m3_rope_norm_kv_impl<true>(
    device const float*, device const float*, device const float*, device void*, device void*,
    constant M3RopeParams&, uint2, uint);
template [[host_name("m3_rope_norm_kv_f32")]] kernel void m3_rope_norm_kv_impl<false>(
    device const float*, device const float*, device const float*, device void*, device void*,
    constant M3RopeParams&, uint2, uint);
template [[host_name("m3_rope_norm_qkv_f16")]] kernel void m3_rope_norm_qkv_impl<true>(
    device float*, device const float*, device const float*, device const float*, device const float*,
    device const float*, device void*, device void*, constant M3RopeParams&, uint2, uint);
template [[host_name("m3_rope_norm_qkv_f32")]] kernel void m3_rope_norm_qkv_impl<false>(
    device float*, device const float*, device const float*, device const float*, device const float*,
    device const float*, device void*, device void*, constant M3RopeParams&, uint2, uint);
#define M3_FUSED_INST(B) \
    template [[host_name("m3_mv_swiglu_q4k_b" #B)]] kernel void m3_mv_swiglu_q4k_impl<B>( \
        device const uchar*, device const uchar*, device const float*, device float*, constant M3SwigluParams&, \
        uint, uint, uint); \
    template [[host_name("m3_mv_qkv_q4k_b" #B)]] kernel void m3_mv_qkv_q4k_impl<B>( \
        device const uchar*, device const uchar*, device const uchar*, device const float*, device float*, \
        device float*, device float*, constant M3QkvParams&, uint, uint, uint); \
    template [[host_name("m3_mv_q4k_b" #B)]] kernel void m3_mv_q4k_impl<B>( \
        device const uchar*, device const float*, device float*, constant M3MvParams&, uint, uint, uint); \
    template [[host_name("m3_mv_q6k_b" #B)]] kernel void m3_mv_q6k_impl<B>( \
        device const uchar*, device const float*, device float*, constant M3MvParams&, uint, uint, uint);
M3_FUSED_INST(1)
M3_FUSED_INST(2)
M3_FUSED_INST(3)
M3_FUSED_INST(4)
// clang-format on
