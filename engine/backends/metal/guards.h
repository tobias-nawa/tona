// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Header-only RAII scope guards for Metal pass split callbacks and transient device buffers (host-testable in C++).
#pragma once

#include <utility>

namespace tona::metal {

// Installs a pass split callback (and optional concurrent flag) and unconditionally resets both on scope exit.
template <typename SplitFn>
class PassSplitGuard {
public:
    template <typename Fn>
    PassSplitGuard(SplitFn& split, Fn&& fn, bool* concurrent = nullptr, bool concurrent_val = false)
        : split_(split), concurrent_(concurrent) {
        split_ = std::forward<Fn>(fn);
        if (concurrent_) *concurrent_ = concurrent_val;
    }

    ~PassSplitGuard() {
        split_ = nullptr;
        if (concurrent_) *concurrent_ = false;
    }

    PassSplitGuard(const PassSplitGuard&) = delete;
    PassSplitGuard& operator=(const PassSplitGuard&) = delete;

private:
    SplitFn& split_;
    bool* concurrent_ = nullptr;
};

template <typename SplitFn, typename Fn>
PassSplitGuard(SplitFn&, Fn&&, bool* = nullptr, bool = false) -> PassSplitGuard<SplitFn>;

// Owns a transient buffer allocated from DeviceT and releases it back to DeviceT on scope exit.
template <typename DeviceT, typename BufT>
class ScopedBufT {
public:
    explicit ScopedBufT(DeviceT& dev, BufT buf = {}) noexcept : dev_(&dev), buf_(std::move(buf)) {}
    ~ScopedBufT() { reset(); }
    ScopedBufT(const ScopedBufT&) = delete;
    ScopedBufT& operator=(const ScopedBufT&) = delete;
    ScopedBufT(ScopedBufT&& o) noexcept : dev_(o.dev_), buf_(std::exchange(o.buf_, BufT{})) {}
    ScopedBufT& operator=(ScopedBufT&& o) noexcept {
        if (this != &o) {
            reset();
            dev_ = o.dev_;
            buf_ = std::exchange(o.buf_, BufT{});
        }
        return *this;
    }

    void reset() noexcept {
        if (dev_) dev_->release(buf_);
    }
    const BufT& get() const noexcept { return buf_; }
    BufT& get() noexcept { return buf_; }

private:
    DeviceT* dev_ = nullptr;
    BufT buf_{};
};

}  // namespace tona::metal
