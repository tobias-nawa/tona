// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Device memory of the reader's CUDA parts: a bump allocator over one block (lent by the owner of the card, or
// allocated once here) and the error check that turns a CUDA failure into GpuFailed, so a page falls back to the CPU
// path.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <format>

#include "models/mineru/gpu_reader.h"

namespace tona::cuda::reader {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw tona::mineru::GpuFailed(std::format("{}: {}", what, cudaGetErrorString(e)));
}

// Bump allocator over one block of device memory: lent by the owner of the card, or allocated here once
class Arena {
public:
    Arena(const tona::mineru::GpuArena& lent, int64_t need) {
        if (lent.base) {
            base_ = static_cast<uint8_t*>(lent.base);
            cap_ = lent.bytes;
        } else {
            check(cudaMalloc(reinterpret_cast<void**>(&base_), static_cast<size_t>(need)), "cudaMalloc");
            cap_ = static_cast<size_t>(need);
            own_ = true;
        }
    }
    ~Arena() {
        if (own_) (void)cudaFree(base_);
    }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    template <class T>
    T* take(int64_t count) {
        off_ = (off_ + 255) / 256 * 256;
        const size_t bytes = static_cast<size_t>(count) * sizeof(T);
        if (off_ + bytes > cap_)
            throw tona::mineru::GpuFailed(std::format(
                "the memory given to the reader tower does not suffice: {} bytes used, {} more wanted, {} given", off_,
                bytes, cap_));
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

}  // namespace tona::cuda::reader
