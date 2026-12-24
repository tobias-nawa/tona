// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The copy of a lent state block (core/memory/state_block.h) between the card and host RAM: the runs the block names
// go to one host vector in order and come back to the same addresses, so pointers and captured graphs stay valid.
#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

#include "backends/cuda/cuda.h"
#include "core/memory/state_block.h"

namespace tona::cuda {

// False when the host has no room for the copy (nothing is changed then); the caller declines the loan
inline bool save_block(const backend::StateBlock& b, const void* dev, size_t pos, std::vector<uint8_t>& host,
                       cudaStream_t st) {
    try {
        host.resize(b.saved_bytes(pos));
    } catch (const std::bad_alloc&) {
        host = {};
        return false;
    }
    size_t at = 0;
    for (const backend::StateBlock::Run& r : b.runs(pos)) {
        cuda_check(cudaMemcpyAsync(host.data() + at, static_cast<const uint8_t*>(dev) + r.offset, r.bytes,
                                   cudaMemcpyDeviceToHost, st),
                   "save state block");
        at += r.bytes;
    }
    cuda_check(cudaStreamSynchronize(st), "save state block sync");
    return true;
}

inline void restore_block(const backend::StateBlock& b, void* dev, size_t pos, std::vector<uint8_t>& host,
                          cudaStream_t st) {
    size_t at = 0;
    for (const backend::StateBlock::Run& r : b.runs(pos)) {
        cuda_check(cudaMemcpyAsync(static_cast<uint8_t*>(dev) + r.offset, host.data() + at, r.bytes,
                                   cudaMemcpyHostToDevice, st),
                   "restore state block");
        at += r.bytes;
    }
    cuda_check(cudaStreamSynchronize(st), "restore state block sync");
    host = {};
}

}  // namespace tona::cuda
