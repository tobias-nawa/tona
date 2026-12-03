// Kolibri 1.1 (kolibri1, arch/kolibri1) Metal kernels:
//   - NVFP4 (E2M1 + per-16 E4M3 scale) pack/unpack/dot matching tona::ref::nvfp4_round bit-for-bit
//   - Fused sandwich RMSNorm (y' = rmsnorm(y) * w_post; R += y'; xn = rmsnorm(R) * w_next)
//   - Sliding-window 513 attention over f16 ring cache (works for any chunk size nb, bit-identical cuts)
//   - Token-level indexed sparse attention (NVFP4 K/V sharing, raw-mean block-16 summaries, parallel pool/key scoring)
//   - Raw-logit sigmoid+bias MoE router (unrenormalized sigmoid weights) and ungated shared-expert sum
// Needs ops.metal and moe.metal.

constant float kKolibriE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

static inline uchar k_e4m3_encode(float v) {
    if (!(v > 0.0f)) return 0;
    const float clamped = min(448.0f, max(v, 0x1p-9f));
    const int e = int((as_type<uint>(clamped) >> 23) & 0xffu) - 127;
    if (e < -6) {
        const int m = int(rint(clamped * 512.0f));
        return uchar(m >= 8 ? 8 : m);
    }
    const float step = as_type<float>(uint(e - 3 + 127) << 23);
    const float r = min(448.0f, rint(clamped / step) * step);
    const uint ru = as_type<uint>(r);
    const int re = int((ru >> 23) & 0xffu) - 127;
    const int man = int((ru >> 20) & 7u);
    const int code = ((re + 7) << 3) | man;
    return uchar(code > 0x7e ? 0x7e : code);
}

static inline float k_e4m3_decode(uchar code) {
    const int e = (code >> 3) & 15;
    const int m = code & 7;
    if (e == 0) return float(m) * 0x1p-9f;
    return as_type<float>((uint(e - 7 + 127) << 23) | (uint(m) << 20));
}

static inline uchar k_e2m1_encode(float x, float scale) {
    if (scale == 0.0f) return 0;
    const float a = min(fabs(x / scale), 6.0f);
    uchar mag = 0;
    if (a < 1.75f)
        mag = uchar(rint(a * 2.0f));
    else if (a <= 2.5f)
        mag = 4;
    else if (a < 3.5f)
        mag = 5;
    else if (a <= 5.0f)
        mag = 6;
    else
        mag = 7;
    return uchar((signbit(x) ? 8u : 0u) | mag);
}

static inline float k_e2m1_decode(uchar nib) {
    const float v = kKolibriE2M1Mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static inline void k_nvfp4_pack16_dev(device const float* src, device uchar* dst_nib, device uchar* dst_scale) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = max(amax, fabs(src[i]));
    const uchar sc = k_e4m3_encode(amax / 6.0f);
    const float scale = k_e4m3_decode(sc);
    *dst_scale = sc;
    for (int i = 0; i < 8; ++i) {
        const uchar lo = k_e2m1_encode(src[2 * i], scale);
        const uchar hi = k_e2m1_encode(src[2 * i + 1], scale);
        dst_nib[i] = uchar(lo | (hi << 4));
    }
}

static inline void k_nvfp4_pack_head_dev(device const float* src, device uchar* dst) {
    device uchar* scales = dst + 64;
    for (int b = 0; b < 8; ++b) k_nvfp4_pack16_dev(src + b * 16, dst + b * 8, scales + b);
}

static inline void k_nvfp4_pack16_thr(thread const float* src, device uchar* dst_nib, device uchar* dst_scale) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = max(amax, fabs(src[i]));
    const uchar sc = k_e4m3_encode(amax / 6.0f);
    const float scale = k_e4m3_decode(sc);
    *dst_scale = sc;
    for (int i = 0; i < 8; ++i) {
        const uchar lo = k_e2m1_encode(src[2 * i], scale);
        const uchar hi = k_e2m1_encode(src[2 * i + 1], scale);
        dst_nib[i] = uchar(lo | (hi << 4));
    }
}

static inline float k_nvfp4_read_val(device const uchar* head, uint idx) {
    const uchar byte = head[idx >> 1];
    const uchar nib = (idx & 1u) ? uchar(byte >> 4) : uchar(byte & 0x0fu);
    return k_e2m1_decode(nib) * k_e4m3_decode(head[64u + (idx >> 4)]);
}

static inline float k_nvfp4_dot128(device const uchar* a, device const uchar* b) {
    device const uchar* sa = a + 64;
    device const uchar* sb = b + 64;
    float sum = 0.0f;
    for (int blk = 0; blk < 8; ++blk) {
        const float sc = k_e4m3_decode(sa[blk]) * k_e4m3_decode(sb[blk]);
        float acc = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uchar pa = a[blk * 8 + i], pb = b[blk * 8 + i];
            acc += k_e2m1_decode(pa & 0x0fu) * k_e2m1_decode(pb & 0x0fu);
            acc += k_e2m1_decode(pa >> 4) * k_e2m1_decode(pb >> 4);
        }
        sum += acc * sc;
    }
    return sum;
}

// Fused sandwich RMSNorm: optionally R += rmsnorm(y) * w_post, then optionally xn = rmsnorm(R) * w_next
kernel void kolibri_sandwich_norm(device float* R [[buffer(0)]], device const float* y [[buffer(1)]],
                                  device const float* w_post [[buffer(2)]], device const float* w_next [[buffer(3)]],
                                  device float* xn [[buffer(4)]], constant KolibriNormParams& P [[buffer(5)]],
                                  uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    device float* Rr = R + ulong(row) * P.d;
    if (P.has_y) {
        device const float* yr = y + ulong(row) * P.d;
        float ss = 0.0f;
        for (uint i = tid; i < P.d; i += 256) ss += yr[i] * yr[i];
        const float y_scale = 1.0f / sqrt(tg_sum(ss, tmp, tid, sg, lane) / float(P.d) + P.eps);
        for (uint i = tid; i < P.d; i += 256) Rr[i] += yr[i] * y_scale * w_post[i];
    }
    if (P.has_next) {
        float ss = 0.0f;
        for (uint i = tid; i < P.d; i += 256) ss += Rr[i] * Rr[i];
        const float r_scale = 1.0f / sqrt(tg_sum(ss, tmp, tid, sg, lane) / float(P.d) + P.eps);
        device float* xr = xn + ulong(row) * P.d;
        for (uint i = tid; i < P.d; i += 256) xr[i] = Rr[i] * r_scale * w_next[i];
    }
}

// Sliding-window causal attention (head_dim = 128): reads p < pos0 from f16 ring and p >= pos0 from k_buf/v_buf
// rounded to half4 so prefill chunks of any size produce identical bits to decode passes.
kernel void kolibri_sliding_attn(device const float* q [[buffer(0)]], device const half* ring [[buffer(1)]],
                                 device const float* k_buf [[buffer(2)]], device const float* v_buf [[buffer(3)]],
                                 device float* o [[buffer(4)]], constant KolibriSlideParams& P [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, kvh = tg.y, h = kvh * (P.nh / P.nkv) + sg;
    const uint pos = P.pos0 + b, c0 = pos + 1u > P.win ? pos + 1u - P.win : 0u;
    const float4 qv = ((device const float4*)(q + (ulong(b) * P.nh + h) * 128u))[lane];
    float m = -INFINITY, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint p = c0; p <= pos; ++p) {
        float4 kv, vv;
        if (p < P.pos0) {
            const ulong slot = p % P.rcap;
            const ulong base = slot * 2u * P.nkv;
            kv = float4(((device const half4*)(ring + (base + kvh) * 128u))[lane]);
            vv = float4(((device const half4*)(ring + (base + P.nkv + kvh) * 128u))[lane]);
        } else {
            const ulong row = (ulong(p - P.pos0) * P.nkv + kvh) * 128u;
            kv = float4(half4(((device const float4*)(k_buf + row))[lane]));
            vv = float4(half4(((device const float4*)(v_buf + row))[lane]));
        }
        const float s = simd_sum(dot(qv, kv)) * P.scale;
        const float mn = max(m, s), corr = exp(m - mn), w = exp(s - mn);
        l = l * corr + w;
        acc = acc * corr + w * vv;
        m = mn;
    }
    ((device float4*)(o + (ulong(b) * P.nh + h) * 128u))[lane] = l > 0.0f ? acc / l : float4(0.0f);
}

// Commit the last min(nb, rcap) tokens of k_buf and v_buf into the f16 sliding ring cache
kernel void kolibri_ring_commit(device const float* k_buf [[buffer(0)]], device const float* v_buf [[buffer(1)]],
                                device half* ring [[buffer(2)]], constant KolibriSlideParams& P [[buffer(3)]],
                                uint idx [[thread_position_in_grid]]) {
    const uint n_write = min(P.nb, P.rcap), b_off = P.nb - n_write;
    const uint total = n_write * P.nkv * 32u;
    if (idx >= total) return;
    const uint vec = idx % 32u, rem = idx / 32u, kvh = rem % P.nkv, b = b_off + rem / P.nkv;
    const ulong src_row = (ulong(b) * P.nkv + kvh) * 128u;
    const ulong slot = (P.pos0 + b) % P.rcap;
    const ulong dst_base = slot * 2u * P.nkv;
    ((device half4*)(ring + (dst_base + kvh) * 128u))[vec] = half4(((device const float4*)(k_buf + src_row))[vec]);
    ((device half4*)(ring + (dst_base + P.nkv + kvh) * 128u))[vec] =
        half4(((device const float4*)(v_buf + src_row))[vec]);
}

// Exact raw-mean block-16 summaries for blocks completing inside [pos0, pos0 + nb); reads raw_k0 for p < pos0
kernel void kolibri_blk_summary(device const float* k_buf [[buffer(0)]], device const float* raw_k0 [[buffer(1)]],
                                device uchar* blk_sum [[buffer(2)]], constant KolibriKvPackParams& P [[buffer(3)]],
                                uint bi [[thread_position_in_grid]]) {
    if (bi >= P.n_blks) return;
    const uint blk = P.blk0 + bi, start = blk * P.pblk;
    const float inv = 1.0f / float(P.pblk);
    float mean[128];
    for (uint i = 0; i < 128u; ++i) {
        float acc = 0.0f;
        for (uint j = 0; j < P.pblk; ++j) {
            const uint p = start + j;
            acc += p < P.pos0 ? raw_k0[(p % P.raw_cap) * 128u + i] : k_buf[ulong(p - P.pos0) * P.nkv * 128u + i];
        }
        mean[i] = acc * inv;
    }
    device uchar* dst = blk_sum + ulong(blk) * KOLIBRI_NVFP4_HEAD_BYTES;
    for (int b = 0; b < 8; ++b) k_nvfp4_pack16_thr(mean + b * 16, dst + b * 8, dst + 64 + b);
}

// Pack K and V of [pos0, pos0 + nb) to NVFP4 and update raw_k0 ring with the last min(nb, raw_cap) head-0 keys
kernel void kolibri_kv_pack_nvfp4(device const float* k_buf [[buffer(0)]], device const float* v_buf [[buffer(1)]],
                                  device uchar* kv_nvfp4 [[buffer(2)]], device float* raw_k0 [[buffer(3)]],
                                  constant KolibriKvPackParams& P [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= P.nb * P.nkv) return;
    const uint b = idx / P.nkv, h = idx % P.nkv, pos = P.pos0 + b;
    const ulong kv_stride = ulong(2u * P.nkv) * KOLIBRI_NVFP4_HEAD_BYTES;
    device uchar* row = kv_nvfp4 + ulong(pos) * kv_stride;
    device const float* kh = k_buf + (ulong(b) * P.nkv + h) * 128u;
    device const float* vh = v_buf + (ulong(b) * P.nkv + h) * 128u;
    k_nvfp4_pack_head_dev(kh, row + ulong(h) * KOLIBRI_NVFP4_HEAD_BYTES);
    k_nvfp4_pack_head_dev(vh, row + ulong(P.nkv + h) * KOLIBRI_NVFP4_HEAD_BYTES);
    const uint n_raw = min(P.nb, P.raw_cap);
    if (h == 0u && b >= P.nb - n_raw) {
        device float* dst = raw_k0 + ulong(pos % P.raw_cap) * 128u;
        for (uint i = 0; i < 128u; ++i) dst[i] = kh[i];
    }
}

// Pack the first n_route Q heads per token to NVFP4 for indexer routing
kernel void kolibri_q_route_pack(device const float* q [[buffer(0)]], device uchar* q_route [[buffer(1)]],
                                 constant KolibriSparseParams& P [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= P.nb * P.n_route) return;
    const uint b = idx / P.n_route, h = idx % P.n_route;
    device const float* qh = q + (ulong(b) * P.nh + h) * 128u;
    device uchar* dst = q_route + (ulong(b) * P.n_route + h) * KOLIBRI_NVFP4_HEAD_BYTES;
    k_nvfp4_pack_head_dev(qh, dst);
}

static inline float k_route_score(device const uchar* qr, uint n_route, device const uchar* k0, float inv) {
    float total = 0.0f;
    for (uint h = 0; h < n_route; ++h) total += max(k_nvfp4_dot128(qr + ulong(h) * KOLIBRI_NVFP4_HEAD_BYTES, k0), 0.0f);
    return total * inv;
}

// Score candidate block summaries for pool-source layers (grid: ceil(max_blk, 256) x nb)
kernel void kolibri_pool_score(device const uchar* q_route [[buffer(0)]], device const uchar* blk_sum [[buffer(1)]],
                               device float* scores [[buffer(2)]], constant KolibriSparseParams& P [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint bi = gid.x, b = gid.y;
    if (b >= P.nb) return;
    const uint n = P.pos0 + b + 1u;
    if (n <= P.pblks * P.pblk) return;
    const uint n_full = n / P.pblk;
    if (bi > n_full) return;
    device float* sc = scores + ulong(b) * P.max_ctx;
    if (bi == n_full) {
        sc[bi] = (n % P.pblk == 0u) ? -INFINITY : 0.0f;
        return;
    }
    device const uchar* qr = q_route + ulong(b) * P.n_route * KOLIBRI_NVFP4_HEAD_BYTES;
    sc[bi] = k_route_score(qr, P.n_route, blk_sum + ulong(bi) * KOLIBRI_NVFP4_HEAD_BYTES, P.inv);
}

// Parallel reduction across 256 threads to find (max value, lowest index on tie)
static inline int tg256_argmax(float val, int idx, threadgroup float* s_val, threadgroup int* s_idx, uint tid) {
    s_val[tid] = val;
    s_idx[tid] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const int oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi >= 0 && (s_idx[tid] < 0 || oi < s_idx[tid])))
                s_val[tid] = ov, s_idx[tid] = oi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return s_idx[0];
}

// Select top pool_blocks into pool_mask[b] (1 threadgroup of 256 per token)
kernel void kolibri_pool_select(device float* scores [[buffer(0)]], device uchar* pool_mask [[buffer(1)]],
                                constant KolibriSparseParams& P [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_val[256];
    threadgroup int s_idx[256];
    const uint n = P.pos0 + b + 1u, n_blk = n / P.pblk + 1u;
    device uchar* pm = pool_mask + ulong(b) * P.max_blk;
    if (n <= P.pblks * P.pblk) {
        for (uint i = tid; i < n_blk; i += 256u) pm[i] = 1;
        return;
    }
    for (uint i = tid; i < n_blk; i += 256u) pm[i] = 0;
    threadgroup_barrier(mem_flags::mem_device);
    device float* sc = scores + ulong(b) * P.max_ctx;
    const uint want = min(P.pblks, n_blk);
    for (uint t = 0; t < want; ++t) {
        float bv = -INFINITY;
        int bi = -1;
        for (uint i = tid; i < n_blk; i += 256u) {
            const float v = sc[i];
            if (v > bv) bv = v, bi = int(i);
        }
        const int best = tg256_argmax(bv, bi, s_val, s_idx, tid);
        if (best < 0) break;
        if (tid == 0u) pm[best] = 1, sc[best] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// Score candidate keys j in [N_SINK, n - N_RECENT) belonging to selected pool blocks (grid: ceil(max_n, 256) x nb)
kernel void kolibri_key_score(device const uchar* q_route [[buffer(0)]], device const uchar* kv_nvfp4 [[buffer(1)]],
                              device const uchar* pool_mask [[buffer(2)]], device float* scores [[buffer(3)]],
                              constant KolibriSparseParams& P [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, b = gid.y;
    if (b >= P.nb) return;
    const uint n = P.pos0 + b + 1u;
    if (n <= P.topk + KOLIBRI_SINK + KOLIBRI_RECENT || j >= n) return;
    device float* sc = scores + ulong(b) * P.max_ctx;
    if (j < KOLIBRI_SINK || j >= n - KOLIBRI_RECENT) {
        sc[j] = -INFINITY;
        return;
    }
    device const uchar* pm = pool_mask + ulong(b) * P.max_blk;
    if (!pm[j / P.pblk]) {
        sc[j] = -INFINITY;
        return;
    }
    const ulong kv_stride = ulong(2u * P.nkv) * KOLIBRI_NVFP4_HEAD_BYTES;
    device const uchar* qr = q_route + ulong(b) * P.n_route * KOLIBRI_NVFP4_HEAD_BYTES;
    sc[j] = k_route_score(qr, P.n_route, kv_nvfp4 + ulong(j) * kv_stride, P.inv);
}

// Select sinks + top-k scored keys + recent keys into cells[b] and write n_cells[b] (1 TG of 256 per token)
kernel void kolibri_key_select(device float* scores [[buffer(0)]], device int* cells [[buffer(1)]],
                               device int* n_cells [[buffer(2)]], constant KolibriSparseParams& P [[buffer(3)]],
                               uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_val[256];
    threadgroup int s_idx[256];
    const uint n = P.pos0 + b + 1u;
    device int* cb = cells + ulong(b) * P.max_cells;
    if (n <= P.topk + KOLIBRI_SINK + KOLIBRI_RECENT) {
        for (uint j = tid; j < n; j += 256u) cb[j] = int(j);
        if (tid == 0u) n_cells[b] = int(n);
        return;
    }
    if (tid < KOLIBRI_SINK) cb[tid] = int(tid);
    device float* sc = scores + ulong(b) * P.max_ctx;
    uint out_n = KOLIBRI_SINK;
    const uint end_j = n - KOLIBRI_RECENT;
    for (uint t = 0; t < P.topk; ++t) {
        float bv = -INFINITY;
        int bi = -1;
        for (uint j = KOLIBRI_SINK + tid; j < end_j; j += 256u) {
            const float v = sc[j];
            if (v > bv) bv = v, bi = int(j);
        }
        const int best = tg256_argmax(bv, bi, s_val, s_idx, tid);
        if (best < 0) break;
        if (tid == 0u) cb[out_n] = best, sc[best] = -INFINITY;
        out_n++;
        threadgroup_barrier(mem_flags::mem_device);
    }
    if (tid < KOLIBRI_RECENT) cb[out_n + tid] = int(end_j + tid);
    if (tid == 0u) n_cells[b] = int(out_n + KOLIBRI_RECENT);
}

// Gather attention over NVFP4 K/V cells selected in cells[b][0..n_cells[b]) (grid: nb x nkv, TG: 32 * (nh / nkv))
kernel void kolibri_sparse_attn(device const float* q [[buffer(0)]], device const uchar* kv_nvfp4 [[buffer(1)]],
                                device const int* cells [[buffer(2)]], device const int* n_cells [[buffer(3)]],
                                device float* o [[buffer(4)]], constant KolibriSparseParams& P [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, kvh = tg.y, h = kvh * (P.nh / P.nkv) + sg;
    device const float* qh = q + (ulong(b) * P.nh + h) * 128u;
    const float q0 = qh[lane], q1 = qh[lane + 32u], q2 = qh[lane + 64u], q3 = qh[lane + 96u];
    const int nc = n_cells[b];
    device const int* cb = cells + ulong(b) * P.max_cells;
    const ulong kv_stride = ulong(2u * P.nkv) * KOLIBRI_NVFP4_HEAD_BYTES;
    float m = -INFINITY, s = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int ci = 0; ci < nc; ++ci) {
        device const uchar* row = kv_nvfp4 + ulong(cb[ci]) * kv_stride;
        device const uchar* kh = row + ulong(kvh) * KOLIBRI_NVFP4_HEAD_BYTES;
        device const uchar* vh = row + ulong(P.nkv + kvh) * KOLIBRI_NVFP4_HEAD_BYTES;
        float dot = q0 * k_nvfp4_read_val(kh, lane) + q1 * k_nvfp4_read_val(kh, lane + 32u) +
                    q2 * k_nvfp4_read_val(kh, lane + 64u) + q3 * k_nvfp4_read_val(kh, lane + 96u);
        dot = simd_sum(dot) * P.scale;
        const float mn = max(m, dot), alpha = exp(m - mn), beta = exp(dot - mn);
        s = s * alpha + beta;
        a0 = a0 * alpha + beta * k_nvfp4_read_val(vh, lane);
        a1 = a1 * alpha + beta * k_nvfp4_read_val(vh, lane + 32u);
        a2 = a2 * alpha + beta * k_nvfp4_read_val(vh, lane + 64u);
        a3 = a3 * alpha + beta * k_nvfp4_read_val(vh, lane + 96u);
        m = mn;
    }
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    device float* oh = o + (ulong(b) * P.nh + h) * 128u;
    oh[lane] = a0 * inv;
    oh[lane + 32u] = a1 * inv;
    oh[lane + 64u] = a2 * inv;
    oh[lane + 96u] = a3 * inv;
}

// Raw-logit sigmoid+bias router: top n_used by (logit + bias), weights = sigmoid(logit), NOT renormalized
kernel void kolibri_route_sig_raw(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                                  device int* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                                  device atomic_uint* nan_count [[buffer(4)]], constant RouteParams& P [[buffer(5)]],
                                  uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    logits += t * P.n_expert, ids += t * P.n_used, weights += t * P.n_used;
    threadgroup float key[1024];
    const float l = clean_logit(logits, tid, P.n_expert, nan_count);
    key[tid] = tid < P.n_expert ? l + bias[tid] : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= P.n_expert) return;
    const float ke = key[tid];
    uint rank = 0;
    for (uint j = 0; j < P.n_expert; ++j) rank += key[j] > ke || (key[j] == ke && j < tid);
    if (rank < P.n_used) ids[rank] = int(tid), weights[rank] = sigmoidf(l);
}

// Ungated MoE sum: y[t][j] = sum_s weights[t][s] * out[t][s][j] + shared_out[t][j]
kernel void kolibri_moe_sum(device const float* out [[buffer(0)]], device const float* weights [[buffer(1)]],
                            device const float* shared_out [[buffer(2)]], device float* y [[buffer(3)]],
                            constant SumParams& P [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= P.d * P.nb) return;
    const uint t = i / P.d, j = i % P.d;
    float acc = 0.0f;
    for (uint s = 0; s < P.n_used; ++s) acc += weights[t * P.n_used + s] * out[(t * P.n_used + s) * P.d + j];
    y[i] = acc + shared_out[i];
}
