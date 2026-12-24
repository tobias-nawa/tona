// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// RAII CUDA resource wrappers (device memory, pinned host memory, stream, graph) and device query helpers.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "backends/cuda/graph_raii.h"
#include "backends/cuda/plan.h"
#include "base/env.h"

namespace tona::cuda {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(err));
}

// Device buffers allocated so far: a backend that promises no allocation after its load compares two readings
inline std::atomic<uint64_t>& dev_alloc_count() {
    static std::atomic<uint64_t> n{0};
    return n;
}

// Bytes the live DevBufs asked for; the memory stage log (TONA_CUDA_ALLOC_CHECK) sets it beside what the card gave
inline std::atomic<int64_t>& dev_live_bytes() {
    static std::atomic<int64_t> n{0};
    return n;
}

// Bytes that rounding every live-asked buffer of 2 MiB or more up to a multiple of 2 MiB would add (the allocation
// granularity of current NVIDIA GPUs, CUDA Programming Guide, virtual memory management: the minimum granularity of
// device allocations). Buffers below 2 MiB are left out: the driver packs them. Read by the load-step lines to set
// against the memory the card lost beyond the engine's own buffers.
inline std::atomic<uint64_t>& dev_round_loss() {
    static std::atomic<uint64_t> n{0};
    return n;
}
constexpr size_t kDevAllocGranule = size_t{2} << 20;

class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(size_t bytes) { alloc(bytes); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept
        : ptr_(std::exchange(o.ptr_, nullptr)),
          bytes_(std::exchange(o.bytes_, 0)),
          owned_(std::exchange(o.owned_, true)) {}
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = std::exchange(o.ptr_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
            owned_ = std::exchange(o.owned_, true);
        }
        return *this;
    }

    void alloc(size_t bytes) {
        reset();
        if (bytes == 0) return;
        cuda_check(cudaMalloc(&ptr_, bytes), "cudaMalloc");
        dev_alloc_count().fetch_add(1, std::memory_order_relaxed);
        dev_live_bytes().fetch_add((int64_t)bytes, std::memory_order_relaxed);
        if (bytes >= kDevAllocGranule)
            dev_round_loss().fetch_add((0 - bytes) % kDevAllocGranule, std::memory_order_relaxed);
        bytes_ = bytes;
        owned_ = true;
    }
    void bind(void* p, size_t bytes) {
        reset();
        ptr_ = p;
        bytes_ = bytes;
        owned_ = false;
    }
    void zero(cudaStream_t st = nullptr) {
        if (!ptr_ || bytes_ == 0) return;
        cuda_check(cudaMemsetAsync(ptr_, 0, bytes_, st), "cudaMemsetAsync");
    }
    void reset() {
        if (ptr_ && owned_) {
            cudaFree(ptr_);
            dev_live_bytes().fetch_sub((int64_t)bytes_, std::memory_order_relaxed);
        }
        ptr_ = nullptr;
        bytes_ = 0;
        owned_ = true;
    }
    void* raw() const { return ptr_; }
    template <typename T>
    T* as() const {
        return static_cast<T*>(ptr_);
    }
    size_t bytes() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
    bool owned_ = true;
};

class PinnedBuf {
public:
    PinnedBuf() = default;
    explicit PinnedBuf(size_t bytes) { alloc(bytes); }
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    PinnedBuf(PinnedBuf&& o) noexcept
        : ptr_(std::exchange(o.ptr_, nullptr)),
          dev_ptr_(std::exchange(o.dev_ptr_, nullptr)),
          bytes_(std::exchange(o.bytes_, 0)) {}
    PinnedBuf& operator=(PinnedBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = std::exchange(o.ptr_, nullptr);
            dev_ptr_ = std::exchange(o.dev_ptr_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
        }
        return *this;
    }

    void alloc(size_t bytes) {
        reset();
        if (bytes == 0) return;
        cuda_check(cudaHostAlloc(&ptr_, bytes, cudaHostAllocDefault), "cudaHostAlloc");
        bytes_ = bytes;
    }
    void alloc_mapped(size_t bytes) {
        reset();
        if (bytes == 0) return;
        cuda_check(cudaHostAlloc(&ptr_, bytes, cudaHostAllocMapped), "cudaHostAllocMapped");
        cuda_check(cudaHostGetDevicePointer(&dev_ptr_, ptr_, 0), "cudaHostGetDevicePointer");
        bytes_ = bytes;
    }
    void reset() {
        if (ptr_) cudaFreeHost(ptr_);
        ptr_ = nullptr;
        dev_ptr_ = nullptr;
        bytes_ = 0;
    }
    template <typename T>
    T* as() const {
        return static_cast<T*>(ptr_);
    }
    template <typename T>
    T* dev_as() const {
        return static_cast<T*>(dev_ptr_);
    }
    size_t bytes() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    void* dev_ptr_ = nullptr;
    size_t bytes_ = 0;
};

// Stage H2D weight uploads through a reusable 32 MiB pinned buffer: on GB10 UMA (CUDA 13.5 / KMD 620.70.06), direct
// cudaMemcpy from MAP_SHARED file mappings collapses ~1,000x to 0.01-0.05 GB/s, whereas pinned staging sustains
// 17+ GB/s (research/measurements/2026-11-29-cuda-dgx-spark-gb10.md).
inline constexpr size_t kStageChunkBytes = 32ull << 20;

inline void cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, PinnedBuf& stage, const char* what) {
    if (bytes == 0) return;
    constexpr size_t kChunk = kStageChunkBytes;
    if (stage.bytes() < kChunk) stage.alloc(kChunk);
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    uint8_t* p = stage.as<uint8_t>();
    for (size_t off = 0; off < bytes; off += kChunk) {
        const size_t n = std::min(kChunk, bytes - off);
        std::memcpy(p, s + off, n);
        cuda_check(cudaMemcpy(d + off, p, n, cudaMemcpyHostToDevice), what);
    }
}

class CudaStream {
public:
    explicit CudaStream(unsigned flags = cudaStreamNonBlocking) {
        cuda_check(cudaStreamCreateWithFlags(&st_, flags), "cudaStreamCreate");
    }
    ~CudaStream() {
        if (st_) cudaStreamDestroy(st_);
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    CudaStream(CudaStream&& o) noexcept : st_(std::exchange(o.st_, nullptr)) {}
    CudaStream& operator=(CudaStream&& o) noexcept {
        if (this != &o) {
            if (st_) cudaStreamDestroy(st_);
            st_ = std::exchange(o.st_, nullptr);
        }
        return *this;
    }
    cudaStream_t get() const { return st_; }
    void sync() const { cuda_check(cudaStreamSynchronize(st_), "cudaStreamSynchronize"); }

private:
    cudaStream_t st_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() : CudaEvent(cudaEventDisableTiming) {}
    explicit CudaEvent(unsigned flags) { create(flags); }
    ~CudaEvent() { reset(); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    CudaEvent(CudaEvent&& o) noexcept : ev_(std::exchange(o.ev_, nullptr)) {}
    CudaEvent& operator=(CudaEvent&& o) noexcept {
        if (this != &o) {
            reset();
            ev_ = std::exchange(o.ev_, nullptr);
        }
        return *this;
    }
    void create(unsigned flags = cudaEventDisableTiming) {
        reset();
        cuda_check(cudaEventCreateWithFlags(&ev_, flags), "cudaEventCreate");
    }
    void reset() noexcept {
        if (ev_) cudaEventDestroy(ev_);
        ev_ = nullptr;
    }
    cudaEvent_t get() const { return ev_; }
    operator cudaEvent_t() const { return ev_; }

private:
    cudaEvent_t ev_ = nullptr;
};

class CudaGraphExec {
public:
    CudaGraphExec() = default;
    ~CudaGraphExec() { reset(); }
    CudaGraphExec(const CudaGraphExec&) = delete;
    CudaGraphExec& operator=(const CudaGraphExec&) = delete;
    CudaGraphExec(CudaGraphExec&& o) noexcept : exec_(std::exchange(o.exec_, nullptr)) {}
    CudaGraphExec& operator=(CudaGraphExec&& o) noexcept {
        if (this != &o) {
            reset();
            exec_ = std::exchange(o.exec_, nullptr);
        }
        return *this;
    }

    void reset() {
        if (exec_) cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    void set(cudaGraphExec_t e) {
        reset();
        exec_ = e;
    }
    cudaGraphExec_t get() const { return exec_; }
    explicit operator bool() const { return exec_ != nullptr; }

private:
    cudaGraphExec_t exec_ = nullptr;
};

struct CudaGraphDestroyer {
    void operator()(cudaGraph_t g) const noexcept { (void)cudaGraphDestroy(g); }
};

struct CudaStreamCaptureEnder {
    cudaError_t operator()(cudaStream_t st, cudaGraph_t* out) const noexcept { return cudaStreamEndCapture(st, out); }
};

using GraphHandle = GraphHandleT<cudaGraph_t, CudaGraphDestroyer>;

// Begins CUDA stream capture on construction and ends it on unwind if end() was not reached.
class StreamCaptureGuard {
public:
    explicit StreamCaptureGuard(cudaStream_t st, cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal,
                                const char* ctx = "graph begin capture")
        : inner_(begin(st, mode, ctx), CudaStreamCaptureEnder{}, CudaGraphDestroyer{}) {}

    StreamCaptureGuard(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard& operator=(const StreamCaptureGuard&) = delete;

    void end(GraphHandle& out, const char* ctx = "graph end capture") { cuda_check(inner_.end(out), ctx); }

private:
    static cudaStream_t begin(cudaStream_t st, cudaStreamCaptureMode mode, const char* ctx) {
        cuda_check(cudaStreamBeginCapture(st, mode), ctx);
        return st;
    }

    StreamCaptureGuardT<cudaStream_t, cudaGraph_t, CudaStreamCaptureEnder, CudaGraphDestroyer> inner_;
};

template <typename Fn>
inline void launch_or_capture_graph(CudaGraphExec& g, cudaStream_t st, Fn&& fn,
                                    cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal) {
    if (!g) {
        GraphHandle raw;
        {
            StreamCaptureGuard cap{st, mode};
            fn();
            cap.end(raw);
        }
        cudaGraphExec_t exec = nullptr;
        cuda_check(cudaGraphInstantiate(&exec, raw.get(), 0), "graph instantiate");
        g.set(exec);
    }
    cuda_check(cudaGraphLaunch(g.get(), st), "cudaGraphLaunch");
}

struct DeviceInfo {
    int device = 0;
    int major = 0;
    int minor = 0;
    bool has_watchdog = false;
    bool can_map_host = false;
    bool integrated = false;
    int64_t wait_ms = kDefaultWaitMs;
    size_t free_vram = 0;
    size_t total_vram = 0;
    double bw_gbps = 448.0;
    std::string arch_name;
};

inline DeviceInfo init_device() {
    DeviceInfo d;
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count <= 0) throw std::runtime_error("CUDA: no device found");
    d.device = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_CUDA_DEVICE", 0), 0, count - 1));
    cuda_check(cudaSetDevice(d.device), "cudaSetDevice");
    cuda_check(cudaDeviceGetAttribute(&d.major, cudaDevAttrComputeCapabilityMajor, d.device), "cc major");
    cuda_check(cudaDeviceGetAttribute(&d.minor, cudaDevAttrComputeCapabilityMinor, d.device), "cc minor");
    int tdr = 0;
    cuda_check(cudaDeviceGetAttribute(&tdr, cudaDevAttrKernelExecTimeout, d.device), "exec timeout");
    d.has_watchdog = (tdr != 0);
    int can_map = 0;
    if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, d.device) == cudaSuccess) {
        d.can_map_host = (can_map != 0);
    }
    int integ = 0;
    if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, d.device) == cudaSuccess) {
        d.integrated = (integ != 0);
    }
    int mem_khz = 0;
    int bus_bits = 0;
    if (cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, d.device) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, d.device) == cudaSuccess && mem_khz > 0 &&
        bus_bits > 0) {
        // Integrated LPDDR5X (GB10) reports effective MT/s in mem_khz (1x), discrete GDDR reports clock (2x DDR).
        const double mult = d.integrated ? 1.0 : 2.0;
        d.bw_gbps = mult * static_cast<double>(mem_khz) * 1e3 * (static_cast<double>(bus_bits) / 8.0) / 1e9;
    }
    d.wait_ms = clamp_wait_ms(env::integer("TONA_CUDA_WAIT_MS", kDefaultWaitMs), d.has_watchdog);
    cuda_check(cudaMemGetInfo(&d.free_vram, &d.total_vram), "cudaMemGetInfo");
    d.arch_name = format_arch_name(d.major, d.minor);
    return d;
}

// The free memory of the card, asked from the driver at most once in kFreeVramFreshMs: the room check of a parked chat
// runs before every pass, and a pass lasts far longer, so one answer serves it. A stale answer errs only toward a
// resume that fails its reserve and parks again.
inline size_t device_free_vram() {
    constexpr int64_t kFreeVramFreshMs = 2;
    static std::atomic<int64_t> asked_ms{-(int64_t{1} << 40)};
    static std::atomic<size_t> last{0};
    const int64_t now =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    if (now - asked_ms.load(std::memory_order_relaxed) < kFreeVramFreshMs) return last.load(std::memory_order_relaxed);
    size_t free_bytes = 0, total_bytes = 0;
    cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    last.store(free_bytes, std::memory_order_relaxed);
    asked_ms.store(now, std::memory_order_relaxed);
    return free_bytes;
}

}  // namespace tona::cuda
