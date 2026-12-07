// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// M-RoPE state of the backend (backend/image_rows.h). Text carries one position on all three axes, so after an image
// the RoPE position and the cache index of a token part ways by a constant: `delta`. The prefill rotates every token of
// an image request by its own (t, h, w) triple; the decode steps rotate at cache index + delta.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "backends/hip/runtime/alloc_trace.h"
#include "backends/hip/runtime/mega_util.h"
#include "core/image_rows.h"

namespace tona::gpu {

// Per slot: RoPE position minus cache index of the next token, and the same at its restore point
struct RopeState {
    int64_t delta = 0, snap_delta = 0;

    // After a prefill that ended at cache index `end`: the delta of the next token. Without rows the text of an earlier
    // prefill goes on (delta unchanged).
    void after_prefill(const backend::ImageRows* rows, int64_t end) {
        if (rows && !rows->rope.empty()) delta = backend::rope_delta_after(rows->rope, end);
    }
};

// The (t, h, w) triples of one prefill chunk on the device
class RopeAxesBuf {
public:
    RopeAxesBuf() = default;
    RopeAxesBuf(const RopeAxesBuf&) = delete;
    RopeAxesBuf& operator=(const RopeAxesBuf&) = delete;
    ~RopeAxesBuf() { release(); }

    // Positions [pos0, pos0 + n) of the request; nullptr when the request has no image rows. Allocates on first use
    // (an image request is the only one that needs it; a prefill is not inside a kernel that waits on the CPU).
    const int32_t* upload(const backend::ImageRows* rows, int64_t pos0, int n, hipStream_t st) {
        if (!rows || rows->rope.empty()) return nullptr;
        if (pos0 < 0 || pos0 + n > (int64_t)rows->rope.size())
            throw std::runtime_error("gpu::Mega: the M-RoPE positions do not cover the prompt");
        if ((size_t)n > cap_) grow((size_t)n);
        host_.resize((size_t)n * 3);
        for (int i = 0; i < n; i++) {
            const backend::RopePos& p = rows->rope[(size_t)pos0 + i];
            host_[(size_t)i * 3] = p.t, host_[(size_t)i * 3 + 1] = p.h, host_[(size_t)i * 3 + 2] = p.w;
        }
        // Pageable source: the copy is staged before the call returns, so host_ may change afterwards
        HIPCHECK(hipMemcpyAsync(dev_, host_.data(), host_.size() * sizeof(int32_t), hipMemcpyHostToDevice, st));
        return dev_;
    }
    // The (t, h, w) of the first member of the indexer pool block that each token of [pos0, pos0 + n) completes (blocks
    // of blk positions; zeros for the other tokens). A block can start in an earlier chunk, so the chunk's own triples
    // do not hold it.
    const int32_t* upload_pool(const backend::ImageRows* rows, int64_t pos0, int n, int blk, hipStream_t st) {
        if (!rows || rows->rope.empty() || blk <= 0) return nullptr;
        if (pos0 < 0 || pos0 + n > (int64_t)rows->rope.size())
            throw std::runtime_error("gpu::Mega: the M-RoPE positions do not cover the prompt");
        if ((size_t)n > cap_) grow((size_t)n);
        host_.assign((size_t)n * 3, 0);
        for (int i = 0; i < n; i++) {
            const int64_t pos = pos0 + i;
            if ((pos + 1) % blk != 0) continue;
            const backend::RopePos& p = rows->rope[(size_t)(pos + 1 - blk)];
            host_[(size_t)i * 3] = p.t, host_[(size_t)i * 3 + 1] = p.h, host_[(size_t)i * 3 + 2] = p.w;
        }
        HIPCHECK(hipMemcpyAsync(dev_, host_.data(), host_.size() * sizeof(int32_t), hipMemcpyHostToDevice, st));
        return dev_;
    }
    void release() {
        if (dev_) (void)trace::dev_free(dev_);
        dev_ = nullptr, cap_ = 0;
    }

private:
    void grow(size_t n) {
        release();
        HIPCHECK(trace::dev_malloc(reinterpret_cast<void**>(&dev_), n * 3 * sizeof(int32_t)));
        cap_ = n;
    }
    int32_t* dev_ = nullptr;
    size_t cap_ = 0;  // tokens
    std::vector<int32_t> host_;
};

}  // namespace tona::gpu
