// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kernels for mistral3 (Ministral 3 14B Instruct): NORM (interleaved) YaRN RoPE with precomputed double-precision
// cos/sin tables from the host (including Llama-4 query temperature scaling), fused with KV cache store. The mat-vecs
// use the shared kernels of matmul.mm.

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
// clang-format on
