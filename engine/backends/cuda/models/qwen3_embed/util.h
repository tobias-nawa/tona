// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Small CUDA helpers of the embedding kernels: error checks, owning device buffers, warp reductions.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace tona::qwen3_embed::cu {

inline void check(cudaError_t e, const char* what, const char* file, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + what + ": " +
                                 cudaGetErrorString(e));
}
#define TONA_CK(x) ::tona::qwen3_embed::cu::check((x), #x, __FILE__, __LINE__)

// Device memory owned by the object
template <class T>
class Buf {
public:
    Buf() = default;
    explicit Buf(size_t n) { alloc(n); }
    ~Buf() { cudaFree(p_); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr, o.n_ = 0; }
    Buf& operator=(Buf&& o) noexcept {
        std::swap(p_, o.p_), std::swap(n_, o.n_);
        return *this;
    }
    void alloc(size_t n) {
        cudaFree(p_);
        p_ = nullptr, n_ = n;
        if (n) TONA_CK(cudaMalloc(&p_, n * sizeof(T)));
        if (n) TONA_CK(cudaMemset(p_, 0, n * sizeof(T)));
    }
    void upload(const T* host, size_t n, size_t offset = 0) {
        TONA_CK(cudaMemcpy(p_ + offset, host, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    T* get() const { return p_; }
    size_t size() const { return n_; }

private:
    T* p_ = nullptr;
    size_t n_ = 0;
};

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
__device__ __forceinline__ double warp_sum(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

}  // namespace tona::qwen3_embed::cu
