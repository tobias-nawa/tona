// One-pass dequantization into a scratch FP16 matrix for Pre-M3 Apple Silicon prefill GEMMs (nb >= 256,
// ml-explore/mlx #5057): dequantizes W once using the exact same gemm_load_w<T> math as fused gemm<T>, then feeds
// gemm_F16 so large prefill chunks (up to 32 token tiles at nb = 2048) avoid 32x redundant dequant ALU while staying
// bit-identical to fused gemm<T>.

template <>
inline void gemm_load_w<F16>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                             threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    device const half4* src = (device const half4*)(w + ulong(r0 + r) * P.row_bytes + ((k0 + (h16 << 4)) << 1));
    dst[0] = src[0], dst[1] = src[1], dst[2] = src[2], dst[3] = src[3];
}

template <typename T>
kernel void dequant_f16(device const uchar* w [[buffer(0)]], device half* out [[buffer(1)]],
                        constant GemmParams& P [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[GM * GS];
    const uint k0 = tg.x * GK, r0 = tg.y * GM;
    gemm_load_w<T>(w, P, r0, k0, tid, ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tid >> 1, h16 = tid & 1u;
    if (r0 + r >= P.rows) return;
    threadgroup const half4* src = (threadgroup const half4*)(ws + r * GS + (h16 << 4));
    device half4* dst = (device half4*)(out + ulong(r0 + r) * P.k + k0 + (h16 << 4));
    dst[0] = src[0], dst[1] = src[1], dst[2] = src[2], dst[3] = src[3];
}

// clang-format off
#define DEQUANT_F16(T) \
    template [[host_name("dequant_f16_" #T)]] kernel void dequant_f16<T>(device const uchar*, device half*, \
                                                                         constant GemmParams&, uint2, uint);
DEQUANT_F16(Q4K)
DEQUANT_F16(Q5K)
DEQUANT_F16(Q6K)
DEQUANT_F16(Q6KT)
DEQUANT_F16(IQ4XS)
DEQUANT_F16(IQ4NL)
DEQUANT_F16(IQ2XXS)
DEQUANT_F16(IQ2XS)
DEQUANT_F16(IQ2S)
DEQUANT_F16(IQ1S)
DEQUANT_F16(IQ1M)
DEQUANT_F16(IQ3XXS)
DEQUANT_F16(IQ3XXSR)
DEQUANT_F16(IQ3S)
DEQUANT_F16(Q20)
DEQUANT_F16(NVFP4)
// clang-format on
