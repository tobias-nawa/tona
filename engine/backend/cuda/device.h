// RAII CUDA resource wrappers (device memory, pinned host memory, stream, graph) and device query helpers.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "backend/cuda/plan.h"
#include "backend/env.h"

namespace tona::cuda {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(err));
}

// Chunk large H2D uploads at 64 MiB: on GB10 UMA (CUDA 13.5 / KMD 620.70.06), a single cudaMemcpy H2D above 256 MiB
// from an mmap'd file drops 1,200x from 37 GB/s to 0.03 GB/s (research/measurements/2026-11-29-cuda-dgx-spark-gb10.md).
inline void cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, const char* what) {
    constexpr size_t kMaxChunk = 64ull << 20;
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    for (size_t off = 0; off < bytes; off += kMaxChunk) {
        const size_t n = std::min(kMaxChunk, bytes - off);
        cuda_check(cudaMemcpy(d + off, s + off, n, cudaMemcpyHostToDevice), what);
    }
}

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
        if (ptr_ && owned_) cudaFree(ptr_);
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
    PinnedBuf(PinnedBuf&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), bytes_(std::exchange(o.bytes_, 0)) {}
    PinnedBuf& operator=(PinnedBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = std::exchange(o.ptr_, nullptr);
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

class CudaStream {
public:
    CudaStream() { cuda_check(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~CudaStream() {
        if (st_) cudaStreamDestroy(st_);
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t get() const { return st_; }
    void sync() const { cuda_check(cudaStreamSynchronize(st_), "cudaStreamSynchronize"); }

private:
    cudaStream_t st_ = nullptr;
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
    d.wait_ms = clamp_wait_ms(env::integer("TONA_CUDA_WAIT_MS", kDefaultWaitMs), d.has_watchdog);
    cuda_check(cudaMemGetInfo(&d.free_vram, &d.total_vram), "cudaMemGetInfo");
    d.arch_name = format_arch_name(d.major, d.minor);
    return d;
}

}  // namespace tona::cuda
