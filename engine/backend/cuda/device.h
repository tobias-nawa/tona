// RAII CUDA resource wrappers (device memory, pinned host memory, stream, graph) and device query helpers.
#pragma once
#include <cuda_runtime.h>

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

class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(size_t bytes) { alloc(bytes); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), bytes_(std::exchange(o.bytes_, 0)) {}
    DevBuf& operator=(DevBuf&& o) noexcept {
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
        cuda_check(cudaMalloc(&ptr_, bytes), "cudaMalloc");
        bytes_ = bytes;
    }
    void zero(cudaStream_t st = nullptr) {
        if (!ptr_ || bytes_ == 0) return;
        cuda_check(cudaMemsetAsync(ptr_, 0, bytes_, st), "cudaMemsetAsync");
    }
    void reset() {
        if (ptr_) cudaFree(ptr_);
        ptr_ = nullptr;
        bytes_ = 0;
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
    int l2_persist_max = 0;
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
    int l2p = 0;
    if (cudaDeviceGetAttribute(&l2p, cudaDevAttrMaxPersistingL2CacheSize, d.device) == cudaSuccess) {
        d.l2_persist_max = l2p;
    }
    d.wait_ms = clamp_wait_ms(env::integer("TONA_CUDA_WAIT_MS", kDefaultWaitMs), d.has_watchdog);
    cuda_check(cudaMemGetInfo(&d.free_vram, &d.total_vram), "cudaMemGetInfo");
    d.arch_name = format_arch_name(d.major, d.minor);
    return d;
}

inline void configure_l2_persist(cudaStream_t st, void* base_ptr, size_t bytes, int max_persist) {
    if (!base_ptr || bytes == 0 || max_persist <= 0) return;
    const size_t win = std::min(bytes, static_cast<size_t>(max_persist));
    (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, win);
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = win;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    (void)cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
}

}  // namespace tona::cuda
