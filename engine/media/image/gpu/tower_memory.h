// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// VRAM of a GPU tower encoder (HIP and CUDA), computed from the dimensions of the tower so that the plan of setup and
// of the engine counts it before the language model takes the rest of the card. Host code, no GPU.
#pragma once

#include <cstdint>

#include "media/image/mmproj.h"

namespace tona::vision {

struct TowerVram {
    int64_t weights = 0;    // matrices on the card between two images: all layers (resident) or one (streamed), plus
                            // the merger matrices
    int64_t params = 0;     // biases and norms, F32, always resident
    int64_t workspace = 0;  // activations of one image of max_tokens rows for the language model
    bool lendable = false;  // streamed placement: the matrices and the workspace can sit in memory lent by a backend
    int64_t total() const { return weights + params + workspace; }
    // What a backend may lend for the time of one image (an arena it owns anyway): everything but the F32 parameters.
    // A little slack covers the 256-byte alignment of the roughly fifteen buffers carved from it.
    int64_t lent() const { return lendable ? weights + workspace + int64_t{16} * 256 : 0; }
    // What stays on the card between two images and has to be kept free by the plan when nothing is lent
    int64_t held() const { return lendable ? params : total(); }
};

// What the encoders allocate (encoder_hip.hip, encoder_cuda.cu): per patch the residual, the normed copy, the attention
// output and the qkv rows (6 n_embd floats), the up projection (n_ff floats) and one int2 position; per language-model
// row the output (proj_dim floats). A row stands for 2 x 2 patches.
TowerVram tower_vram(const Mmproj& tower, int max_tokens, bool resident);

}  // namespace tona::vision
