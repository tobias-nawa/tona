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

}  // namespace tona::install
