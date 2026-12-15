// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// 2D and 1D convolution primitives and load-time BatchNorm1d folding for native audio models.
#pragma once

#include <cstdint>
#include <vector>

namespace tona::models::audio::ops {

struct FoldedBatchNorm1d {
    std::vector<float> scale;
    std::vector<float> shift;
};

// Folds BatchNorm1d parameters at model load time: scale = w / sqrt(var + eps), shift = b - mean * scale.
FoldedBatchNorm1d fold_batch_norm_1d(const float* weight, const float* bias, const float* running_mean,
                                     const float* running_var, int channels, float eps = 1e-5f);

struct Conv2dArgs {
    const float* in = nullptr;      // [h_in, w_in, c_in] NHWC
    const float* weight = nullptr;  // standard: [c_out, c_in, 3, 3]; depthwise: [c, 3, 3]; pw: [c_out, c_in]
    const float* bias = nullptr;    // [c_out] optional
    float* out = nullptr;           // [h_out, w_out, c_out] NHWC
    int h_in = 0;
    int w_in = 0;
    int c_in = 0;
    int c_out = 0;
    bool relu = false;
    int n_threads = 1;
    bool weight_packed = false;  // true when weight was pre-packed via pack_* at model load time
};

// Load-time weight packers that avoid repeating runtime transposes on every inference call.
std::vector<float> pack_conv2d_c1_3x3(const float* weight, int c_out);
std::vector<float> pack_dw_conv2d_3x3(const float* weight, int channels);
std::vector<float> pack_conv1d_okc(const float* weight, int c_out, int c_in, int kernel);
std::vector<float> pack_dw_conv1d_kc(const float* weight, int channels, int kernel);

inline int conv_s2_out_dim(int dim) { return (dim > 0) ? ((dim - 1) / 2 + 1) : 0; }

// Standard 3x3 stride-2 pad-1 Conv2D (e.g. FastConformer subsampler conv.0).
void conv2d_3x3_s2_f32(const Conv2dArgs& args);

// Depthwise 3x3 stride-2 pad-1 Conv2D (groups == c_in == c_out).
void dw_conv2d_3x3_s2_f32(const Conv2dArgs& args);

// Pointwise 1x1 stride-1 Conv2D via gemm_f32.
void pw_conv2d_1x1_f32(const Conv2dArgs& args);

struct Conv1dArgs {
    const float* in = nullptr;      // [t_in, c_in]
    const float* weight = nullptr;  // general: [c_out, c_in, k]; depthwise: [c, k]
    const float* bias = nullptr;    // [c_out] optional
    float* out = nullptr;           // [t_out, c_out]
    int t_in = 0;
    int c_in = 0;
    int c_out = 0;
    int kernel = 1;
    int stride = 1;
    int64_t pad = 0;
    int dilation = 1;
    const FoldedBatchNorm1d* bn = nullptr;  // optional fused affine BN after depthwise conv
    int n_threads = 1;
    bool weight_packed = false;  // true when weight was pre-packed via pack_* at model load time
};

// General (possibly dilated) 1D convolution.
void conv1d_f32(const Conv1dArgs& args);

// Depthwise (possibly dilated) 1D convolution with optional fused folded BatchNorm1d.
void dw_conv1d_f32(const Conv1dArgs& args);

}  // namespace tona::models::audio::ops
