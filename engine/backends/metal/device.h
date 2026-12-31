// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal device, queue, kernel library and the helpers the pass encoders share. Objective-C++ only (included by .mm).
#pragma once
#import <Metal/Metal.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "backends/metal/guards.h"
#include "backends/metal/keepalive.h"

namespace tona::metal {

// A range inside a Metal buffer
struct Buf {
    id<MTLBuffer> b = nil;
    uint64_t off = 0;
    Buf at(uint64_t bytes) const { return {b, off + bytes}; }
    float* f32() const { return (float*)((uint8_t*)b.contents + off); }
    int32_t* i32() const { return (int32_t*)((uint8_t*)b.contents + off); }
};

// Kernel library: the prebuilt tona.metallib next to the program (bin/ or lib/tona/), or, for development only,
// the sources under TONA_METAL_SOURCES compiled at start
id<MTLLibrary> load_library(id<MTLDevice> dev);

class Device {
public:
    Device();
    id<MTLDevice> dev() const { return dev_; }
    id<MTLCommandQueue> queue() const { return queue_; }
    id<MTLComputePipelineState> pipe(const std::string& name);
    Buf floats(uint64_t n);
    void release(Buf& b);  // shared storage, zeroed
    // Read by the server's thread too (backend info for the unload rule) while the engine allocates
    uint64_t allocated() const { return allocated_.load(std::memory_order_relaxed); }
    // Bytes of buffers that were freed again (the trial builds of auto_ctx.h); floats() counts up only
    void uncount(uint64_t bytes) { allocated_ -= std::min<uint64_t>(bytes, allocated()); }
    // GPU memory other programs held when this device was made, before any buffer of ours; -1: not readable
    int64_t others_in_use() const { return others_in_use_; }
    // Before a pass (keepalive.h)
    void touch() {
        if (keep_) keep_->touch();
    }
    void keepalive_reads(const std::vector<id<MTLBuffer>>& bufs) {
        if (keep_) keep_->reads(bufs);
    }
    Buf& dequant_scratch(uint64_t bytes) {
        if (!deq_.b || deq_.b.length < bytes) {
            if (deq_.b) release(deq_);
            deq_ = floats((bytes + 3) / 4);
        }
        return deq_;
    }

private:
    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> lib_ = nil;
    std::map<std::string, id<MTLComputePipelineState>> pipes_;
    std::atomic<uint64_t> allocated_{0};  // one writer: the engine thread
    int64_t others_in_use_ = -1;
    Buf deq_;
    // Probe (TONA_METAL_PIN_OWN=1): every buffer of floats() in a residency set on the queue, so pages the GPU has not
    // used for a while (decode's during a long prefill) stay resident;
    // research/measurements/2026-11-15-mac-cold-submit.log
    id own_ = nil;  // id<MTLResidencySet>
    std::unique_ptr<Keepalive> keep_;
};

using ScopedBuf = ScopedBufT<Device, Buf>;

// The scalar kernel parameter of Dispatch::run, in the width the kernel declares (`constant uint&`, `constant ulong&`)
struct KernelU32 {
    uint32_t v;
};
struct KernelU64 {
    uint64_t v;
};
template <class T>
    requires std::is_integral_v<T>
constexpr KernelU32 u32(T v) {
    return {static_cast<uint32_t>(v)};
}
template <class T>
    requires std::is_integral_v<T>
constexpr KernelU64 u64(T v) {
    return {static_cast<uint64_t>(v)};
}

// A threadgroup larger than the pipeline allows is not an error to Metal: the dispatch runs no thread and the output
// keeps what it held (a 512-thread dispatch of a pipeline compiled for 384 returned zeros,
// research/measurements/2026-12-24-mac-ornith-kv8.md), so every dispatch checks it
inline void check_threadgroup(const std::string& kernel, uint64_t threads, uint64_t max_threads) {
    if (threads > max_threads)
        throw std::runtime_error("Metal: kernel " + kernel + " dispatched with " + std::to_string(threads) +
                                 " threads per threadgroup, its pipeline allows " + std::to_string(max_threads));
}

// One dispatch: pipeline, buffers at indices 0.., constant bytes at the next index, threadgroups and their size
struct Dispatch {
    id<MTLComputeCommandEncoder> enc;
    Device& dev;

    // A bare number is refused: the kernel reads exactly the bytes of its `constant T&`, so a uint64_t product handed
    // to a `constant uint&` sends 8 bytes and works only while the low half comes first. A scalar says its width with
    // u32() or u64(); structs come from kernels/params.h, which host and MSL share.
    template <class P>
        requires(!std::is_arithmetic_v<P>)
    void run(const std::string& kernel, std::initializer_list<Buf> bufs, const P& params, MTLSize grid, MTLSize tg) {
        run_raw(kernel, bufs, &params, sizeof(P), grid, tg);
    }
    void run_raw(const std::string& kernel, std::initializer_list<Buf> bufs, const void* params, size_t bytes,
                 MTLSize grid, MTLSize tg);
};

}  // namespace tona::metal
