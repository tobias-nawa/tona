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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/mineru/gpu_pieces.h"
#include "models/mineru/gpu_reader.h"

namespace tona::cuda::reader {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw tona::mineru::GpuFailed(std::format("{}: {}", what, cudaGetErrorString(e)));
}

// The device memory of one reader part: a range lent by the owner of the card, or one allocation made here, carved by
// the named pieces of the plan (models/mineru/gpu_pieces.h). A piece that is not listed, has another size, or is never
// taken throws GpuFailed.
class Arena {
public:
    Arena(const tona::mineru::GpuArena& lent, std::vector<tona::mineru::ReaderPiece> pieces) {
        const int64_t need = tona::mineru::pieces_bytes(pieces);
        if (lent.base) {
            base_ = static_cast<uint8_t*>(lent.base);
            cap_ = lent.bytes;
        } else {
            check(cudaMalloc(reinterpret_cast<void**>(&base_), static_cast<size_t>(need)), "cudaMalloc");
            cap_ = static_cast<size_t>(need);
            own_ = true;
        }
        try {
            map_.emplace(std::move(pieces), base_, static_cast<int64_t>(cap_));
        } catch (...) {
            if (own_) (void)cudaFree(base_);
            throw;
        }
    }
    ~Arena() {
        if (own_) (void)cudaFree(base_);
    }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    template <class T>
    T* take(const std::string& name, int64_t count) {
        return map_->take<T>(name.c_str(), count);
    }
    void done() const { map_->done(); }

private:
    uint8_t* base_ = nullptr;
    size_t cap_ = 0;
    bool own_ = false;
    std::optional<tona::mineru::PieceMap> map_;
};

}  // namespace tona::cuda::reader
