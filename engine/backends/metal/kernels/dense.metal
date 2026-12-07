// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kernels of the models with one residual stream and full-context attention (qwen35moe, arch/qwen35moe): the plain
// residual add, the DeltaNet readout with a silu gate, and decode attention over every cached position.

// R[i] += y[i] (scalar and float4-vectorized, plus fused add-chains)
kernel void add_rows(device float* R [[buffer(0)]], device const float* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) R[i] += y[i];
}

kernel void add_rows_v4(device float4* R [[buffer(0)]], device const float4* y [[buffer(1)]],
                        constant uint& n4 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n4) R[i] += y[i];
}

kernel void add2_rows_v4(device float4* R [[buffer(0)]], device const float4* a [[buffer(1)]],
                         device const float4* b [[buffer(2)]], constant uint& n4 [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < n4) R[i] += (a[i] + b[i]);
}

kernel void add_scaled_rows_v4(device float4* R [[buffer(0)]], device const float4* y [[buffer(1)]],
                               device const float* s [[buffer(2)]], constant uint& n4 [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
    if (i < n4) R[i] += y[i] * s[0];
}

// dst[i] = src[i]: scatters per-slot KV / DeltaNet keep slices from a batched multi-sequence pass (#5; vectorized
// float4 path after llama.cpp #32824)
kernel void copy_f32(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
}

kernel void copy_f32_v4(device const float4* src [[buffer(0)]], device float4* dst [[buffer(1)]],
                        constant uint& n4 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n4) dst[i] = src[i];
}

// Round f32 to IEEE FP16 (hardware half4) for the KV cache; clamp finite values to +-65504 so outliers stay finite
// while NaN and +-inf pass through unchanged
kernel void f32_to_f16_v4(device const float4* src [[buffer(0)]], device half4* dst [[buffer(1)]],
                          constant uint& n4 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n4) {
        const float4 v = src[i];
        dst[i] = select(half4(v), half4(clamp(v, float4(-65504.f), float4(65504.f))), isfinite(v));
    }
}

// dn_out with the silu gate of Qwen3.5 (z * sigmoid(z)) instead of the Coder's sigmoid(z) (cpu/ref_blocks.cpp, OutGate)
// 4 heads per threadgroup = 4 simdgroups × 32 lanes × float4, zero TG memory/barriers.
kernel void dn_out_silu(device float* o [[buffer(0)]], device const float* z [[buffer(1)]],
                        device const float* w [[buffer(2)]], constant DnParams& P [[buffer(3)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tg * 4 + sg;
    if (head >= P.nv * P.nb) return;
    device float4* oh = (device float4*)(o + ulong(head) * 128);
    const float4 v = oh[lane];
    const float ss = simd_sum(dot(v, v));
    const float scale = rsqrt(ss / 128.0f + P.eps);
    const float4 ww = ((device const float4*)w)[lane];
    const float4 g = ((device const float4*)(z + ulong(head) * 128))[lane];
    oh[lane] = v * scale * ww * (g / (1.0f + exp(-g)));
}

// Decode attention over the positions 0 .. ncells - 1 (all cached), split as attend_part: threadgroup (part p, Q head
// h) takes positions p * ATTN_PART ... and writes [hd | max | sum] to part[h][p] (stride P.parts). The split depends on
// the position alone, never on the width of the pass. G: q holds [q | gate] per head (Ornith); else q alone (Bolt).
template <bool G>
kernel void attend_dpart(device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]],
                         device const float* vc [[buffer(2)]], device float* part [[buffer(3)]],
                         constant AttnDParams& P [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    threadgroup float sc[ATTN_PART];
    const uint h = tg.y, c0 = tg.x * ATTN_PART, n = min(ATTN_PART, P.ncells - c0);
    const uint kvh = h / (P.nh / P.nkv);
    device const float4* qh = (device const float4*)(q + h * (G ? 2 : 1) * P.hd);
    for (uint c = sg; c < n; c += 8) {
        device const float4* k = (device const float4*)(kc + (ulong(c0 + c) * P.nkv + kvh) * P.hd);
        float d = 0.f;
        for (uint i = lane; i < P.hd / 4; i += 32) d += dot(qh[i], k[i]);
        d = simd_sum(d);
        if (lane == 0) sc[c] = d * P.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = tg_max(tid < n ? sc[tid] : -INFINITY, tmp, sg, lane);
    const float e = tid < n ? exp(sc[tid] - mx) : 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n) sc[tid] = e;
    const float sum = tg_sum(e, tmp, tid, sg, lane);
    device float* out = part + (ulong(h) * P.parts + tg.x) * (P.hd + 2);
    for (uint i = tid; i < P.hd; i += 256) {
        float acc = 0.f;
        for (uint c = 0; c < n; ++c) acc += sc[c] * vc[(ulong(c0 + c) * P.nkv + kvh) * P.hd + i];
        out[i] = acc;
    }
    if (tid == 0) out[P.hd] = mx, out[P.hd + 1] = sum;
}

// The parts of Q head h in part order, scaled to the common maximum, times sigmoid(gate) when G
template <bool G>
kernel void attend_djoin(device const float* q [[buffer(0)]], device const float* part [[buffer(1)]],
                         device float* o [[buffer(2)]], constant AttnDParams& P [[buffer(3)]],
                         uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint parts = (P.ncells + ATTN_PART - 1) / ATTN_PART;
    device const float* ph = part + ulong(h) * P.parts * (P.hd + 2);
    float mx = -INFINITY;
    for (uint p = 0; p < parts; ++p) mx = max(mx, ph[p * (P.hd + 2) + P.hd]);
    float sum = 0.f;
    for (uint p = 0; p < parts; ++p) sum += exp(ph[p * (P.hd + 2) + P.hd] - mx) * ph[p * (P.hd + 2) + P.hd + 1];
    device const float* gate = q + h * 2 * P.hd + P.hd;
    for (uint i = tid; i < P.hd; i += 256) {
        float acc = 0.f;
        for (uint p = 0; p < parts; ++p) acc += exp(ph[p * (P.hd + 2) + P.hd] - mx) * ph[p * (P.hd + 2) + i];
        o[h * P.hd + i] = G ? acc / sum * sigmoidf(gate[i]) : acc / sum;
    }
}

// clang-format off
#define ATTEND_D(G, SUFFIX) \
    template [[host_name("attend_dpart" SUFFIX)]] kernel void attend_dpart<G>(device const float*, device const float*, \
        device const float*, device float*, constant AttnDParams&, uint2, uint, uint, uint); \
    template [[host_name("attend_djoin" SUFFIX)]] kernel void attend_djoin<G>(device const float*, device const float*, \
        device float*, constant AttnDParams&, uint, uint);
// clang-format on
ATTEND_D(true, "")
ATTEND_D(false, "_plain")
