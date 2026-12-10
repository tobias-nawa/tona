// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Header-only RAII templates for GPU stream capture and intermediate graph handles (host-testable without CUDA SDK).
#pragma once

#include <utility>

namespace tona::cuda {

// Owns an intermediate graph handle and destroys it on scope exit unless released.
template <typename Handle, typename DestroyFn>
class GraphHandleT {
public:
    explicit GraphHandleT(DestroyFn destroy = DestroyFn{}) noexcept : destroy_(std::move(destroy)) {}
    ~GraphHandleT() { reset(); }
    GraphHandleT(const GraphHandleT&) = delete;
    GraphHandleT& operator=(const GraphHandleT&) = delete;

    void reset() noexcept {
        if (handle_) {
            destroy_(handle_);
            handle_ = nullptr;
        }
    }
    Handle get() const noexcept { return handle_; }
    Handle* put() noexcept {
        reset();
        return &handle_;
    }

private:
    Handle handle_ = nullptr;
    DestroyFn destroy_{};
};

// Ends an active stream capture and destroys the abandoned graph if end() was not called before scope exit.
template <typename Stream, typename Handle, typename EndFn, typename DestroyFn>
class StreamCaptureGuardT {
public:
    StreamCaptureGuardT(Stream st, EndFn end_fn, DestroyFn destroy_fn) noexcept
        : st_(st), end_(std::move(end_fn)), destroy_(std::move(destroy_fn)), active_(true) {}

    ~StreamCaptureGuardT() {
        if (!active_) return;
        Handle abandoned = nullptr;
        (void)end_(st_, &abandoned);
        if (abandoned) destroy_(abandoned);
    }

    StreamCaptureGuardT(const StreamCaptureGuardT&) = delete;
    StreamCaptureGuardT& operator=(const StreamCaptureGuardT&) = delete;

    auto end(GraphHandleT<Handle, DestroyFn>& out) {
        active_ = false;
        return end_(st_, out.put());
    }

private:
    Stream st_{};
    EndFn end_{};
    DestroyFn destroy_{};
    bool active_ = false;
};

}  // namespace tona::cuda
