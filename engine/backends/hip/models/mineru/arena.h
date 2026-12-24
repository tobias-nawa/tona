// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Device memory helpers of the HIP reader parts (tower.hip, text.hip): error check, bump allocator over one block.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "models/mineru/gpu_pieces.h"
#include "models/mineru/gpu_reader.h"

namespace tona::gpu::mineru {

inline void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw tona::mineru::GpuFailed(std::format("{}: {}", what, hipGetErrorString(e)));
}

inline int pad32(int v) { return (v + 31) / 32 * 32; }

// Bump allocator over one block of device memory: lent by the owner of the card, or allocated here once
class Arena {
public:
    // The range holds exactly the pieces of the list (models/mineru/gpu_pieces.h); the build takes each by name
    Arena(const tona::mineru::GpuArena& lent, const std::vector<tona::mineru::ReaderPiece>& pieces)
        : pieces_(pieces), need_(tona::mineru::pieces_bytes(pieces)) {
        if (lent.base) {
            base_ = static_cast<uint8_t*>(lent.base);
            cap_ = lent.bytes;
        } else {
            check(hipMalloc(reinterpret_cast<void**>(&base_), static_cast<size_t>(need_)), "hipMalloc");
            cap_ = static_cast<size_t>(need_);
            own_ = true;
        }
        map_ = std::make_unique<tona::mineru::PieceMap>(pieces_, base_, static_cast<int64_t>(cap_));
    }
    ~Arena() {
        if (own_) (void)hipFree(base_);
    }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    template <class T>
    T* take(const char* name, int64_t count) {
        return map_->take<T>(name, count);
    }
    // At the end of the build: every listed piece was taken
    void done() const { map_->done(); }

private:
    std::vector<tona::mineru::ReaderPiece> pieces_;
    int64_t need_ = 0;
    std::unique_ptr<tona::mineru::PieceMap> map_;
    uint8_t* base_ = nullptr;
    size_t cap_ = 0;
    bool own_ = false;
};

inline float* upload_f32(Arena& a, const std::string& name, const std::vector<float>& v, hipStream_t st) {
    float* p = a.take<float>(name.c_str(), static_cast<int64_t>(v.size()));
    check(hipMemcpyAsync(p, v.data(), v.size() * 4, hipMemcpyHostToDevice, st), "parameters to the card");
    return p;
}

}  // namespace tona::gpu::mineru
