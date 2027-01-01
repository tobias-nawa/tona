// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA tower encoder: see encoder_cuda.h. Kernels and host orchestration live in media/image/gpu/ (shared with HIP).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <format>
#include <stdexcept>

#include "backends/cuda/vision/encoder_cuda.h"
#include "media/image/gpu/tower_encoder.h"

#define CUDACHECK(x)                                                                                            \
    do {                                                                                                        \
        cudaError_t err_ = (x);                                                                                 \
        if (err_ != cudaSuccess) throw std::runtime_error(std::format("{}: {}", #x, cudaGetErrorString(err_))); \
    } while (0)

namespace tona::vision {

namespace {

struct CudaOps {
    static void* alloc(size_t bytes) {
        void* p = nullptr;
        CUDACHECK(cudaMalloc(&p, bytes));
        return p;
    }
    static void free(void* p) { (void)cudaFree(p); }
    static void copy_h2d(void* dst, const void* src, size_t bytes) {
        CUDACHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    }
    static void copy_d2h(void* dst, const void* src, size_t bytes) {
        CUDACHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
    }
    static void check_last() { CUDACHECK(cudaGetLastError()); }

    template <dev::Epilogue E>
    static void gemm(int type, const dev::GemmArgs& a) {
        const dim3 grid((a.n + dev::kTile - 1) / dev::kTile, (a.m + dev::kTile - 1) / dev::kTile);
        if (type == dev::kF32)
            dev::k_gemm<dev::kF32, E><<<grid, 256>>>(a);
        else if (type == dev::kF16)
            dev::k_gemm<dev::kF16, E><<<grid, 256>>>(a);
        else if (type == dev::kQ8_0)
            dev::k_gemm<dev::kQ8_0, E><<<grid, 256>>>(a);
        else
            dev::k_gemm<dev::kBF16, E><<<grid, 256>>>(a);
    }

    static void layer_norm(const float* x, const float* w, const float* b, float* y, dev::NormCfg c) {
        dev::k_layer_norm<<<c.n, 256>>>(x, w, b, y, c.d, c.eps);
    }
    static void rms_norm(const float* x, const float* w, float* y, dev::NormCfg c) {
        dev::k_rms_norm<<<c.n, 256>>>(x, w, y, c.d, c.eps);
    }
    static void rope_qwen(const dev::RopeArgs& a) { dev::k_rope<<<a.n, a.D>>>(a); }
    static void rope_normal(const dev::RopeNormalArgs& a) { dev::k_rope_normal<<<a.n, a.D>>>(a); }
    static void attention(const dev::AttnArgs& a) {
        dev::k_attention<<<dim3(a.n, a.heads), dev::kAttnBlockThreads, dev::attn_dynamic_lds_bytes()>>>(a);
    }
    static void layerscale_add(float* x, const float* delta, const float* scale, int n, int d) {
        const size_t total = size_t(n) * size_t(d);
        dev::k_layerscale_add<<<unsigned((total + 255) / 256), 256>>>(x, delta, scale, n, d);
    }
    static void swiglu(const float* gate, float* up, size_t total) {
        dev::k_swiglu<<<unsigned((total + 255) / 256), 256>>>(gate, up, total);
    }
    static void merge_spatial(const dev::MergeArgs& a) {
        const size_t total = size_t(a.grid_w / 2) * size_t(a.grid_h / 2) * 4 * size_t(a.E);
        dev::k_merge_spatial<<<unsigned((total + 255) / 256), 256>>>(a);
    }
    static void merge_unfold(const dev::MergeArgs& a) {
        const size_t total = size_t(a.grid_w / 2) * size_t(a.grid_h / 2) * 4 * size_t(a.E);
        dev::k_merge_unfold<<<unsigned((total + 255) / 256), 256>>>(a);
    }
    static void insert_img_break(const dev::BreakArgs& a) {
        dev::k_insert_img_break<<<a.px * a.py + a.py - 1, 256>>>(a);
    }
};

}  // namespace

struct CudaEncoder::Impl : gpu_detail::TowerEncoderImpl<CudaOps> {
    using TowerEncoderImpl::TowerEncoderImpl;
};

CudaEncoder::CudaEncoder(const Mmproj& tower, TowerPlacement where) : impl_(std::make_unique<Impl>(tower, where)) {}
CudaEncoder::~CudaEncoder() = default;

std::vector<float> CudaEncoder::encode(const Image& resized, const Plan& plan) { return impl_->run(resized, plan); }

void CudaEncoder::set_scratch(void* base, size_t bytes) { impl_->set_scratch(base, bytes); }

size_t CudaEncoder::resident_bytes() const { return impl_->resident_bytes(); }

}  // namespace tona::vision
