// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The platform a build is for, shared by the models that start with a different KV row format on each platform
// (models/inkling/kv_platform.h, models/ministral3/kv_format.h).
#pragma once

namespace tona {

enum class KvPlatform { Hip, Cuda, Metal, Cpu };

// The platform of this build: the build system defines one of the macros for the backend it links (engine/backends/
// module.cmake); a build without a GPU backend is the CPU
constexpr KvPlatform build_platform() {
#if defined(TONA_KV_PLATFORM_HIP)
    return KvPlatform::Hip;
#elif defined(TONA_KV_PLATFORM_CUDA)
    return KvPlatform::Cuda;
#elif defined(TONA_KV_PLATFORM_METAL)
    return KvPlatform::Metal;
#else
    return KvPlatform::Cpu;
#endif
}

}  // namespace tona
