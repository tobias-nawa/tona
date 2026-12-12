// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Header-only RAII scope guards for Metal pass split callbacks and transient device buffers (host-testable in C++).
#pragma once

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#if !defined(_WIN32)
#include <unistd.h>
#endif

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

// Owns a POSIX-style integer file descriptor and closes it on scope exit (host-testable with a mock closer).
template <typename CloseFn>
class ScopedFdT {
public:
    explicit ScopedFdT(int fd = -1, CloseFn close_fn = CloseFn{}) noexcept : fd_(fd), close_(std::move(close_fn)) {}
    ~ScopedFdT() { reset(); }
    ScopedFdT(const ScopedFdT&) = delete;
    ScopedFdT& operator=(const ScopedFdT&) = delete;
    ScopedFdT(ScopedFdT&& o) noexcept : fd_(std::exchange(o.fd_, -1)), close_(std::move(o.close_)) {}
    ScopedFdT& operator=(ScopedFdT&& o) noexcept {
        if (this != &o) {
            reset();
            fd_ = std::exchange(o.fd_, -1);
            close_ = std::move(o.close_);
        }
        return *this;
    }

    void reset(int next = -1) noexcept {
        if (fd_ >= 0) close_(fd_);
        fd_ = next;
    }
    int get() const noexcept { return fd_; }
    explicit operator bool() const noexcept { return fd_ >= 0; }

private:
    int fd_ = -1;
    CloseFn close_{};
};

#if !defined(_WIN32)
struct PosixFdCloser {
    void operator()(int fd) const noexcept { (void)::close(fd); }
};
using ScopedFd = ScopedFdT<PosixFdCloser>;
#endif

// Ends an active compute command encoder (and clears an optional concurrent flag) on scope exit or explicit end().
// Holds a reference to the caller's encoder handle so split callbacks that replace the encoder stay guarded.
template <typename EncoderT, typename EndFn>
class ComputeEncoderGuardT {
public:
    explicit ComputeEncoderGuardT(EncoderT& enc, bool* concurrent = nullptr, bool concurrent_val = false,
                                  EndFn end_fn = EndFn{}) noexcept
        : enc_(enc), concurrent_(concurrent), end_(std::move(end_fn)) {
        if (concurrent_) *concurrent_ = concurrent_val;
    }

    ~ComputeEncoderGuardT() { end(); }

    ComputeEncoderGuardT(const ComputeEncoderGuardT&) = delete;
    ComputeEncoderGuardT& operator=(const ComputeEncoderGuardT&) = delete;

    void end() noexcept {
        if (enc_) end_(enc_);
        if (concurrent_) *concurrent_ = false;
    }

private:
    EncoderT& enc_;
    bool* concurrent_ = nullptr;
    EndFn end_{};
};

#ifdef __OBJC__
// ObjC++ RAII guard for an active MTLComputeCommandEncoder and optional pass_.concurrent flag.
class ComputeEncoderGuard {
public:
    explicit ComputeEncoderGuard(id<MTLComputeCommandEncoder> __strong& enc, bool* concurrent = nullptr,
                                 bool concurrent_val = false) noexcept
        : enc_(enc), concurrent_(concurrent) {
        if (concurrent_) *concurrent_ = concurrent_val;
    }

    ~ComputeEncoderGuard() { end(); }

    ComputeEncoderGuard(const ComputeEncoderGuard&) = delete;
    ComputeEncoderGuard& operator=(const ComputeEncoderGuard&) = delete;

    void end() noexcept {
        if (enc_) {
            [enc_ endEncoding];
            enc_ = nil;
        }
        if (concurrent_) *concurrent_ = false;
    }

private:
    id<MTLComputeCommandEncoder> __strong& enc_;
    bool* concurrent_ = nullptr;
};
#endif

}  // namespace tona::metal
