// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP tower encoder: see encoder_hip.h. Kernels and host orchestration live in media/image/gpu/ (shared with CUDA).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <format>
#include <stdexcept>

#include "backends/hip/vision/encoder_hip.h"
#include "media/image/gpu/tower_encoder.h"

#define HIPCHECK(x)                                                                                           \
    do {                                                                                                      \
        hipError_t err_ = (x);                                                                                \
        if (err_ != hipSuccess) throw std::runtime_error(std::format("{}: {}", #x, hipGetErrorString(err_))); \
    } while (0)

namespace tona::vision {

namespace {

struct HipOps {
    static void* alloc(size_t bytes) {
        void* p = nullptr;
        HIPCHECK(hipMalloc(&p, bytes));
        return p;
    }
    static void free(void* p) { (void)hipFree(p); }
    static void copy_h2d(void* dst, const void* src, size_t bytes) {
        HIPCHECK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
    }
    static void copy_d2h(void* dst, const void* src, size_t bytes) {
        HIPCHECK(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost));
    }
    static void check_last() { HIPCHECK(hipGetLastError()); }

    template <dev::Epilogue E>
    static void gemm(int type, const dev::GemmArgs& a) {
        const dim3 grid((a.n + dev::kTile - 1) / dev::kTile, (a.m + dev::kTile - 1) / dev::kTile);
        if (type == dev::kF32)
            hipLaunchKernelGGL((dev::k_gemm<dev::kF32, E>), grid, dim3(256), 0, nullptr, a);
        else if (type == dev::kF16)
            hipLaunchKernelGGL((dev::k_gemm<dev::kF16, E>), grid, dim3(256), 0, nullptr, a);
        else if (type == dev::kQ8_0)
            hipLaunchKernelGGL((dev::k_gemm<dev::kQ8_0, E>), grid, dim3(256), 0, nullptr, a);
        else
            hipLaunchKernelGGL((dev::k_gemm<dev::kBF16, E>), grid, dim3(256), 0, nullptr, a);
    }

    static void layer_norm(const float* x, const float* w, const float* b, float* y, dev::NormCfg c) {
        hipLaunchKernelGGL(dev::k_layer_norm, dim3(c.n), dim3(256), 0, nullptr, x, w, b, y, c.d, c.eps);
    }
    static void rms_norm(const float* x, const float* w, float* y, dev::NormCfg c) {
        hipLaunchKernelGGL(dev::k_rms_norm, dim3(c.n), dim3(256), 0, nullptr, x, w, y, c.d, c.eps);
    }
    static void rope_qwen(const dev::RopeArgs& a) {
        hipLaunchKernelGGL(dev::k_rope, dim3(a.n), dim3(a.D), 0, nullptr, a);
    }
    static void rope_normal(const dev::RopeNormalArgs& a) {
        hipLaunchKernelGGL(dev::k_rope_normal, dim3(a.n), dim3(a.D), 0, nullptr, a);
    }
    static void attention(const dev::AttnArgs& a) {
        hipLaunchKernelGGL(dev::k_attention, dim3(a.n, a.heads), dim3(dev::kAttnBlockThreads),
                           dev::attn_dynamic_lds_bytes(), nullptr, a);
    }
    static void layerscale_add(float* x, const float* delta, const float* scale, int n, int d) {
        const size_t total = size_t(n) * size_t(d);
        hipLaunchKernelGGL(dev::k_layerscale_add, dim3(unsigned((total + 255) / 256)), dim3(256), 0, nullptr, x, delta,
                           scale, n, d);
    }
    static void swiglu(const float* gate, float* up, size_t total) {
        hipLaunchKernelGGL(dev::k_swiglu, dim3(unsigned((total + 255) / 256)), dim3(256), 0, nullptr, gate, up, total);
    }
    static void merge_spatial(const dev::MergeArgs& a) {
        const size_t total = size_t(a.grid_w / 2) * size_t(a.grid_h / 2) * 4 * size_t(a.E);
        hipLaunchKernelGGL(dev::k_merge_spatial, dim3(unsigned((total + 255) / 256)), dim3(256), 0, nullptr, a);
    }
    static void merge_unfold(const dev::MergeArgs& a) {
        const size_t total = size_t(a.grid_w / 2) * size_t(a.grid_h / 2) * 4 * size_t(a.E);
        hipLaunchKernelGGL(dev::k_merge_unfold, dim3(unsigned((total + 255) / 256)), dim3(256), 0, nullptr, a);
    }
    static void insert_img_break(const dev::BreakArgs& a) {
        hipLaunchKernelGGL(dev::k_insert_img_break, dim3(a.px * a.py + a.py - 1), dim3(256), 0, nullptr, a);
    }
};

}  // namespace

struct HipEncoder::Impl : gpu_detail::TowerEncoderImpl<HipOps> {
    using TowerEncoderImpl::TowerEncoderImpl;
};

HipEncoder::HipEncoder(const Mmproj& tower, TowerPlacement where) : impl_(std::make_unique<Impl>(tower, where)) {}
HipEncoder::~HipEncoder() = default;

std::vector<float> HipEncoder::encode(const Image& resized, const Plan& plan) { return impl_->run(resized, plan); }

void HipEncoder::set_scratch(void* base, size_t bytes) { impl_->set_scratch(base, bytes); }

size_t HipEncoder::resident_bytes() const { return impl_->resident_bytes(); }

}  // namespace tona::vision
