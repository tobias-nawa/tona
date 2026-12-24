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

#include <cstdint>
#include <cstdio>
#include <stdexcept>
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

    // Device::release does not throw; a device whose release can throw (a test fake) must not end the program from
    // a destructor
    void reset() noexcept {
        try {
            if (dev_) dev_->release(buf_);
        } catch (...) {
            std::fputs("Metal: a buffer release failed\n", stderr);
        }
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

// Drains the last committed command buffer on scope exit (or explicit drain()) unless disarmed.
// Metal command queues execute buffers in commit order, so waiting on the last committed buffer drains all earlier
// buffers before Arena::PassScope or caller buffers are released on unwind.
template <typename CbT, typename WaitFn>
class CbDrainGuardT {
public:
    explicit CbDrainGuardT(WaitFn wait_fn = WaitFn{}) noexcept : wait_(std::move(wait_fn)) {}
    ~CbDrainGuardT() { drain(); }

    CbDrainGuardT(const CbDrainGuardT&) = delete;
    CbDrainGuardT& operator=(const CbDrainGuardT&) = delete;

    void track(CbT cb) noexcept { last_ = std::move(cb); }
    void disarm() noexcept { last_ = CbT{}; }
    void drain() noexcept {
        if (last_) {
            CbT cb = std::exchange(last_, CbT{});
            wait_(cb);
        }
    }

private:
    CbT last_{};
    WaitFn wait_{};
};

#ifdef __OBJC__
// ObjC++ RAII guard that waits on the last committed MTLCommandBuffer on scope exit unless disarmed or drained.
class CbDrainGuard {
public:
    CbDrainGuard() = default;
    ~CbDrainGuard() { drain(); }

    CbDrainGuard(const CbDrainGuard&) = delete;
    CbDrainGuard& operator=(const CbDrainGuard&) = delete;

    void track(id<MTLCommandBuffer> cb) noexcept { last_ = cb; }
    void disarm() noexcept { last_ = nil; }
    void drain() noexcept {
        if (last_) {
            id<MTLCommandBuffer> cb = last_;
            last_ = nil;
            [cb waitUntilCompleted];
        }
    }

private:
    id<MTLCommandBuffer> last_ = nil;
};
#endif

// Validates that all n token IDs lie in [0, vocab) before copying them to GPU buffers for embedding gather.
inline void validate_tokens(const int32_t* tokens, int n, uint32_t vocab) {
    for (int t = 0; t < n; ++t) {
        if (tokens[t] < 0 || static_cast<uint64_t>(tokens[t]) >= vocab)
            throw std::out_of_range("Metal: token outside vocabulary");
    }
}

}  // namespace tona::metal
