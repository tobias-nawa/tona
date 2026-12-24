// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Device memory helpers of the HIP reader parts (tower.hip, text.hip): error check, bump allocator over one block.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <format>
#include <vector>

#include "models/mineru/gpu_reader.h"

namespace tona::gpu::mineru {

inline void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw tona::mineru::GpuFailed(std::format("{}: {}", what, hipGetErrorString(e)));
}

inline int pad32(int v) { return (v + 31) / 32 * 32; }

// Bump allocator over one block of device memory: lent by the owner of the card, or allocated here once
class Arena {
public:
    Arena(const tona::mineru::GpuArena& lent, int64_t need) {
        if (lent.base) {
            base_ = static_cast<uint8_t*>(lent.base);
            cap_ = lent.bytes;
        } else {
            check(hipMalloc(reinterpret_cast<void**>(&base_), static_cast<size_t>(need)), "hipMalloc");
            cap_ = static_cast<size_t>(need);
            own_ = true;
        }
    }
    ~Arena() {
        if (own_) (void)hipFree(base_);
    }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    template <class T>
    T* take(int64_t count) {
        off_ = (off_ + 255) / 256 * 256;
        const size_t bytes = static_cast<size_t>(count) * sizeof(T);
        if (off_ + bytes > cap_) throw tona::mineru::GpuFailed("the memory given to the reader tower does not suffice");
        T* p = reinterpret_cast<T*>(base_ + off_);
        off_ += bytes;
        return p;
    }
    size_t used() const { return off_; }

private:
    uint8_t* base_ = nullptr;
    size_t cap_ = 0, off_ = 0;
    bool own_ = false;
};

inline float* upload_f32(Arena& a, const std::vector<float>& v, hipStream_t st) {
    float* p = a.take<float>(static_cast<int64_t>(v.size()));
    check(hipMemcpyAsync(p, v.data(), v.size() * 4, hipMemcpyHostToDevice, st), "parameters to the card");
    return p;
}

}  // namespace tona::gpu::mineru
