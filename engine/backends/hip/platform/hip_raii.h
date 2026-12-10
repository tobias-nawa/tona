// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// RAII wrappers for HIP streams, events, graph executables, and device/pinned-host buffers.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <format>
#include <stdexcept>
#include <utility>

#include "backends/hip/platform/scoped_handle.h"

namespace tona::gpu {

namespace detail {

inline void hip_raii_check(hipError_t err, const char* what) {
    if (err != hipSuccess) throw std::runtime_error(std::format("{}: {}", what, hipGetErrorString(err)));
}

struct HipStreamDestroyer {
    void operator()(hipStream_t s) const noexcept { (void)hipStreamDestroy(s); }
};

struct HipEventDestroyer {
    void operator()(hipEvent_t e) const noexcept { (void)hipEventDestroy(e); }
};

struct HipGraphExecDestroyer {
    void operator()(hipGraphExec_t g) const noexcept { (void)hipGraphExecDestroy(g); }
};

struct HipDevFreer {
    void operator()(void* p) const noexcept { (void)hipFree(p); }
};

struct HipHostFreer {
    void operator()(void* p) const noexcept { (void)hipHostFree(p); }
};

}  // namespace detail

class HipStream {
public:
    HipStream() = default;
    void create() { detail::hip_raii_check(hipStreamCreate(h_.put()), "hipStreamCreate"); }
    void reset() noexcept { h_.reset(); }
    hipStream_t get() const noexcept { return h_.get(); }
    explicit operator bool() const noexcept { return static_cast<bool>(h_); }

private:
    ScopedHandle<hipStream_t, detail::HipStreamDestroyer> h_;
};

class HipEvent {
public:
    HipEvent() = default;
    void create(unsigned flags = hipEventDisableTiming) {
        detail::hip_raii_check(hipEventCreateWithFlags(h_.put(), flags), "hipEventCreateWithFlags");
    }
    void reset() noexcept { h_.reset(); }
    hipEvent_t get() const noexcept { return h_.get(); }
    explicit operator bool() const noexcept { return static_cast<bool>(h_); }

private:
    ScopedHandle<hipEvent_t, detail::HipEventDestroyer> h_;
};

using HipGraphExec = ScopedHandle<hipGraphExec_t, detail::HipGraphExecDestroyer>;

template <typename T>
class HipDevPtr {
public:
    HipDevPtr() = default;
    void alloc(size_t bytes) {
        h_.reset();
        void* p = nullptr;
        detail::hip_raii_check(hipMalloc(&p, bytes), "hipMalloc");
        h_.reset(p);
    }
    void reset() noexcept { h_.reset(); }
    T* get() const noexcept { return static_cast<T*>(h_.get()); }
    explicit operator bool() const noexcept { return static_cast<bool>(h_); }

private:
    ScopedHandle<void*, detail::HipDevFreer> h_;
};

template <typename T>
class HipHostPtr {
public:
    HipHostPtr() = default;
    void alloc(size_t bytes) {
        h_.reset();
        void* p = nullptr;
        detail::hip_raii_check(hipHostMalloc(&p, bytes), "hipHostMalloc");
        h_.reset(p);
    }
    void reset() noexcept { h_.reset(); }
    T* get() const noexcept { return static_cast<T*>(h_.get()); }
    explicit operator bool() const noexcept { return static_cast<bool>(h_); }

private:
    ScopedHandle<void*, detail::HipHostFreer> h_;
};

}  // namespace tona::gpu
