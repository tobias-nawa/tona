// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the Mac plan of Ministral 3 14B takes from the shipped file: the bytes of its tensor data (the backend maps them
// as the weights) and the shape its device buffers follow (models/ministral3/vram_geometry.h, the functions the backend
// checks its start with). Both from the GGUF of Ministral-3-14B-Instruct-2512-Q4_K_M: 363 tensors, data from byte
// 8,414,784 to the end of the file.
#pragma once

#include <cstdint>

#include "models/ministral3/vram_geometry.h"

namespace tona::install {

inline constexpr int64_t kMinistralWeightBytes = 8231178240;
inline constexpr ministral3::BufferShape kMinistralShape{5120, 32, 8, 128, 16384, 128, 40, 131072};
// The token embedding is a Q4_K tensor (256 weights in 144 bytes: the format's block size) that the HIP engine keeps in
// host memory, so the card holds the file's weights less these bytes (360 MiB against 7,490 MiB planned in the engine's
// start line)
inline constexpr int64_t kQ4KBlockWeights = 256, kQ4KBlockBytes = 144;
inline constexpr int64_t kMinistralEmbeddingBytes =
    kMinistralShape.vocab * kMinistralShape.d / kQ4KBlockWeights * kQ4KBlockBytes;

}  // namespace tona::install
