// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// RAII wrappers for HIP stream capture and intermediate hipGraph_t handles so exceptions never leave a stream in
// capture mode or leak an uninstantiated graph.
#pragma once

#include <hip/hip_runtime.h>

#include <format>
#include <stdexcept>
#include <utility>

namespace tona::gpu {

// Owns an intermediate hipGraph_t and destroys it on scope exit.
class HipGraphHandle {
public:
    HipGraphHandle() = default;
    ~HipGraphHandle() { reset(); }
    HipGraphHandle(const HipGraphHandle&) = delete;
    HipGraphHandle& operator=(const HipGraphHandle&) = delete;
    HipGraphHandle(HipGraphHandle&& o) noexcept : g_(std::exchange(o.g_, nullptr)) {}
    HipGraphHandle& operator=(HipGraphHandle&& o) noexcept {
        if (this != &o) {
            reset();
            g_ = std::exchange(o.g_, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (g_) {
            (void)hipGraphDestroy(g_);
            g_ = nullptr;
        }
    }
    hipGraph_t get() const noexcept { return g_; }
    hipGraph_t* put() noexcept {
        reset();
        return &g_;
    }

private:
    hipGraph_t g_ = nullptr;
};

// Begins HIP stream capture on construction and guarantees hipStreamEndCapture runs on unwind if end() was not called.
class HipStreamCaptureGuard {
public:
    explicit HipStreamCaptureGuard(hipStream_t st, hipStreamCaptureMode mode = hipStreamCaptureModeThreadLocal)
        : st_(st) {
        const hipError_t err = hipStreamBeginCapture(st_, mode);
        if (err != hipSuccess)
            throw std::runtime_error(std::format("hipStreamBeginCapture: {}", hipGetErrorString(err)));
        active_ = true;
    }

    ~HipStreamCaptureGuard() {
        if (!active_) return;
        hipGraph_t abandoned = nullptr;
        (void)hipStreamEndCapture(st_, &abandoned);
        if (abandoned) (void)hipGraphDestroy(abandoned);
    }

    HipStreamCaptureGuard(const HipStreamCaptureGuard&) = delete;
    HipStreamCaptureGuard& operator=(const HipStreamCaptureGuard&) = delete;

    void end(HipGraphHandle& out) {
        active_ = false;
        const hipError_t err = hipStreamEndCapture(st_, out.put());
        if (err != hipSuccess) throw std::runtime_error(std::format("hipStreamEndCapture: {}", hipGetErrorString(err)));
    }

private:
    hipStream_t st_ = nullptr;
    bool active_ = false;
};

}  // namespace tona::gpu
