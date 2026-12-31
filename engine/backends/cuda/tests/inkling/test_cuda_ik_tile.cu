// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The K and V tiles of the tensor-core attention (kernels/ik_attn_tc.h) from the int8 cache against the tiles from an
// F16 cache that holds the same values. Every key and dim has its own value, so a wrong swizzle, a swapped half or a
// misplaced key shows as a different tile. The tile loaded from F16 is the reference: it is the path whose order the
// ldmatrix reads were written for. Needs the GPU (sm_80 or newer), no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/inkling/ik_attn.h"
#include "backends/cuda/kernels/inkling/ik_attn_tc.h"
#include "models/kv_int8.h"

namespace {

using namespace tona::cuda;
constexpr int kNkv = 8, kHd = 128, kKeys = kIkTcKeys;

// The tile through the engine's split path (fetch into registers, then convert and store; 128 threads) when the call
// has an int8 cache, checked byte for byte against the one-step loader; a difference makes the first value 0xFFFF
template <class Fm>
__global__ void k_tiles(IkAttnArgs a, int kvh, int cnt, uint16_t* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __half tile[kKeys * 128], whole[kKeys * 128];
    for (int is_v = 0; is_v < 2; ++is_v) {
        if (a.kv8) {
            IkRawTile<128> raw;
            ik_tc_fetch_kv8<Fm, 128>(a, is_v != 0, 0, cnt, kvh, raw);
            ik_tc_store_kv8<128>(raw, cnt, tile);
            ik_tc_load_kv8<Fm>(a, is_v != 0, 0, cnt, kvh, whole);
        } else {
            ik_tc_load_tile<Fm>(a, is_v != 0, 0, cnt, kvh, tile);
        }
        ik_tc_wait_loads();
        __syncthreads();
        for (int i = threadIdx.x; i < kKeys * 128; i += blockDim.x) {
            const uint16_t v = reinterpret_cast<const uint16_t*>(tile)[i];
            const bool same = !a.kv8 || v == reinterpret_cast<const uint16_t*>(whole)[i];
            out[is_v * kKeys * 128 + i] = same ? v : 0xFFFF;
        }
        __syncthreads();
    }
#endif
}

template <class Fm>
std::vector<uint16_t> run_fmt(const IkAttnArgs& a, int kvh, int cnt) {
    DevBuf d(2 * kKeys * 128 * 2);
    k_tiles<Fm><<<1, 128>>>(a, kvh, cnt, d.as<uint16_t>());
    cuda_check(cudaDeviceSynchronize(), "tiles");
    std::vector<uint16_t> out(2 * kKeys * 128);
    cuda_check(cudaMemcpy(out.data(), d.raw(), out.size() * 2, cudaMemcpyDeviceToHost), "download");
    return out;
}

// The tile of a call whose rows have the format of a.kv8_fmt (the instance the launchers pick)
std::vector<uint16_t> run(const IkAttnArgs& a, int kvh, int cnt) {
    return a.kv8_fmt == tona::kv8::kInt4 ? run_fmt<IkFmtI4>(a, kvh, cnt) : run_fmt<IkFmtI8>(a, kvh, cnt);
}

// Integers in [-63, 63]: distinct for 127 of the 128 dims of a key and different for every key, and far enough apart
// that no two land on one int8 step (the scale of a group is at most 63 / 127)
float value_of(int key, int head, int d, int is_v) {
    return (float)((key * 131 + head * 17 + d * 5 + is_v * 53) % 127 - 63);
}

int run_case(int cnt, tona::kv8::RowFormat fmt) {
    const int rows = kKeys;
    const int64_t rb = tona::kv8::row_bytes(kNkv, kHd, fmt);
    std::vector<uint8_t> c8(rows * rb);
    std::vector<uint16_t> kf((size_t)rows * kNkv * kHd), vf(kf.size());
    for (int key = 0; key < rows; ++key) {
        std::vector<float> k(kNkv * kHd), v(kNkv * kHd);
        for (int h = 0; h < kNkv; ++h)
            for (int d = 0; d < kHd; ++d)
                k[h * kHd + d] = value_of(key, h, d, 0), v[h * kHd + d] = value_of(key, h, d, 1);
        tona::kv8::write_row(k.data(), v.data(), kNkv, kHd, c8.data() + key * rb, fmt);
        for (int h = 0; h < kNkv; ++h)
            for (int d = 0; d < kHd; ++d) {
                const __half hk =
                    __float2half(tona::kv8::read_value(c8.data() + key * rb, {kNkv, kHd, fmt}, h, false, d));
                const __half hv =
                    __float2half(tona::kv8::read_value(c8.data() + key * rb, {kNkv, kHd, fmt}, h, true, d));
                std::memcpy(&kf[((size_t)key * kNkv + h) * kHd + d], &hk, 2);
                std::memcpy(&vf[((size_t)key * kNkv + h) * kHd + d], &hv, 2);
            }
    }
    DevBuf d8(c8.size()), dk(kf.size() * 2), dv(vf.size() * 2);
    cuda_check(cudaMemcpy(d8.raw(), c8.data(), c8.size(), cudaMemcpyHostToDevice), "up8");
    cuda_check(cudaMemcpy(dk.raw(), kf.data(), kf.size() * 2, cudaMemcpyHostToDevice), "upk");
    cuda_check(cudaMemcpy(dv.raw(), vf.data(), vf.size() * 2, cudaMemcpyHostToDevice), "upv");
    IkAttnArgs a8{}, a16{};
    a8.n_head_kv = a16.n_head_kv = kNkv, a8.head_dim = a16.head_dim = kHd;
    a8.kv8 = d8.as<uint8_t>(), a8.kv8_fmt = fmt;
    a16.kc = dk.as<uint16_t>(), a16.vc = dv.as<uint16_t>();
    int bad = 0;
    for (int kvh = 0; kvh < kNkv; ++kvh) bad += run(a8, kvh, cnt) != run(a16, kvh, cnt);
    std::printf("tensor-core tiles from K%dV%d rows against F16, %d keys of 32: %d of %d heads differ, %s\n",
                fmt.k_bits, fmt.v_bits, cnt, bad, kNkv, bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    int bad = 0;
    for (const auto& f : {tona::kv8::kInt8, tona::kv8::kInt4})
        bad += run_case(kKeys, f) + run_case(19, f) + run_case(1, f);
    return bad;
}
