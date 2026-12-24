// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the engine's planners of Inkling-2-Mini take from the shipped files: tensor bytes of the IQ3_S file and of the
// DSpark drafter (sums of the tensor directory), the routed expert bytes of each layer, and the shape the device
// buffers follow (models/inkling/vram_geometry.h, the functions the backends call). engine/backends/cuda/tests/
// test_setup_plan_matrix.cpp compares the shape with Inkling2Hparams.
#pragma once

#include <array>
#include <cstdint>

#include "models/inkling/vram_geometry.h"

namespace tona::install {

struct InklingFiles {
    int64_t dense_bytes;      // device weights without the routed experts and without the token embedding (host lookup)
    int64_t drafter_weights;  // DSpark tensors
    int64_t native_ctx;
    int n_expert, n_layer, loop_start, loop_end, loop_count;
    int64_t drafter_window, drafter_kv_heads, drafter_key_length, drafter_max_block;
    int64_t drafter_ff, drafter_targets;                 // feed-forward width, target layers it reads features from
    std::array<int64_t, 24> layer_expert_bytes;          // gate/up and down tensors of each layer
    std::array<int64_t, 24> layer_largest_tensor_bytes;  // the larger of the two (the slot of the host-expert ring)
    inkling::BufferShape shape;
};

inline constexpr InklingFiles kInklingFiles{
    963664896,
    491956352,
    1048576,
    128,
    24,
    6,
    18,
    3,
    1025,
    8,
    128,
    8,
    9216,
    4,
    {228261888, 228261888, 323813376, 270729216, 366280704, 366280704, 408748032, 366280704,
     451215360, 483065856, 483065856, 451215360, 387514368, 451215360, 387514368, 483065856,
     408748032, 451215360, 366280704, 366280704, 451215360, 483065856, 451215360, 408748032},
    {132710400, 132710400, 191102976, 175177728, 191102976, 191102976, 217645056, 191102976,
     260112384, 291962880, 291962880, 260112384, 196411392, 260112384, 196411392, 291962880,
     217645056, 260112384, 191102976, 191102976, 260112384, 291962880, 260112384, 217645056},
    {2304, 24, 8, 128, 1152, 64, 8, 4, 1024, 201024, 48, 8, 16, 200058, 6, 24, 128}};

// What cudaMalloc rounds up of the file's dense tensors of 2 MiB and more (81 of them; every tensor but the token
// embedding and the routed experts), summed from the sizes in the file: 59,993,088 bytes. The engine sums the same from
// the tensors it loads (ik_geometry.h ik_dense_rounding_bytes).
inline constexpr int64_t kInklingDenseRoundLoss = 59993088;

}  // namespace tona::install
