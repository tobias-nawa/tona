// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Header-only move-only RAII handle wrapper for nullable GPU handles and allocations (host-testable without HIP SDK).
#pragma once

#include <utility>

namespace tona::gpu {

template <typename Handle, typename DestroyFn>
class ScopedHandle {
public:
    explicit ScopedHandle(Handle h = nullptr, DestroyFn destroy = DestroyFn{}) noexcept
        : h_(h), destroy_(std::move(destroy)) {}
    ~ScopedHandle() { reset(); }
    ScopedHandle(const ScopedHandle&) = delete;
    ScopedHandle& operator=(const ScopedHandle&) = delete;
    ScopedHandle(ScopedHandle&& o) noexcept : h_(std::exchange(o.h_, nullptr)), destroy_(std::move(o.destroy_)) {}
    ScopedHandle& operator=(ScopedHandle&& o) noexcept {
        if (this != &o) {
            reset();
            h_ = std::exchange(o.h_, nullptr);
            destroy_ = std::move(o.destroy_);
        }
        return *this;
    }

    void reset(Handle next = nullptr) noexcept {
        if (h_) destroy_(h_);
        h_ = next;
    }
    Handle release() noexcept { return std::exchange(h_, nullptr); }
    Handle get() const noexcept { return h_; }
    Handle* put() noexcept {
        reset();
        return &h_;
    }
    explicit operator bool() const noexcept { return h_ != nullptr; }

private:
    Handle h_ = nullptr;
    DestroyFn destroy_{};
};

}  // namespace tona::gpu
