// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Metal RAII PassSplitGuard and ScopedBufT (no Metal SDK required).
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <vector>

#include "backends/metal/guards.h"
#include "testing/test_support.h"

namespace {

using tona::metal::ComputeEncoderGuardT;
using tona::metal::PassSplitGuard;
using tona::metal::ScopedBufT;
using tona::metal::ScopedFdT;

struct FakeBuf {
    int id = 0;
};

struct FakeDevice {
    std::vector<int> released;
    void release(FakeBuf& b) {
        if (b.id != 0) {
            released.push_back(b.id);
            b.id = 0;
        }
    }
};

void test_pass_split_guard_normal_and_exception() {
    std::function<int(const char*)> split;
    bool concurrent = false;

    {
        PassSplitGuard guard{split, [](const char*) { return 42; }, &concurrent, true};
        EXPECT(static_cast<bool>(split));
        EXPECT(split("attend") == 42);
        EXPECT(concurrent);
    }
    EXPECT(!split);
    EXPECT(!concurrent);

    bool caught = false;
    try {
        PassSplitGuard guard{split, [](const char*) { return 7; }, &concurrent, true};
        EXPECT(static_cast<bool>(split));
        EXPECT(concurrent);
        throw std::runtime_error("simulated encoder error");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT(caught);
    EXPECT(!split);
    EXPECT(!concurrent);

    {
        PassSplitGuard guard{split, [](const char*) { return 9; }};
        EXPECT(static_cast<bool>(split));
    }
    EXPECT(!split);
}

void test_scoped_buf_release_move_and_unwind() {
    FakeDevice dev;
    {
        ScopedBufT<FakeDevice, FakeBuf> b1{dev, FakeBuf{101}};
        EXPECT(b1.get().id == 101);
        ScopedBufT<FakeDevice, FakeBuf> b2{std::move(b1)};
        EXPECT(b2.get().id == 101);
        EXPECT(dev.released.empty());
    }
    EXPECT(dev.released.size() == 1 && dev.released[0] == 101);

    dev.released.clear();
    bool caught = false;
    try {
        std::vector<ScopedBufT<FakeDevice, FakeBuf>> bufs;
        bufs.reserve(3);
        bufs.emplace_back(dev, FakeBuf{1});
        bufs.emplace_back(dev, FakeBuf{2});
        throw std::runtime_error("simulated mid-loop OOM");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT(caught);
    EXPECT(dev.released.size() == 2);
}

struct FakeFdCloser {
    std::vector<int>* closed = nullptr;
    void operator()(int fd) const noexcept {
        if (closed) closed->push_back(fd);
    }
};

void test_scoped_fd_move_reset_and_partial_open_unwind() {
    std::vector<int> closed;
    FakeFdCloser closer{&closed};
    using FakeFd = ScopedFdT<FakeFdCloser>;

    {
        FakeFd invalid(-1, closer);
        EXPECT(!invalid && invalid.get() == -1);
        FakeFd a(10, closer);
        EXPECT(static_cast<bool>(a) && a.get() == 10);
        FakeFd b(std::move(a));
        EXPECT(b.get() == 10);
        EXPECT(closed.empty());
        FakeFd c(11, closer);
        b = std::move(c);
        EXPECT(closed.size() == 1 && closed[0] == 10);
        b.reset();
        EXPECT(closed.size() == 2 && closed[1] == 11);
        b.reset();  // double reset is a no-op
        EXPECT(closed.size() == 2);
    }
    // Moved-from a and c must not double-close on scope exit.
    EXPECT(closed.size() == 2);

    // Simulate Arena::Arena opening 4 shard FDs where shard 2 throws: shards 0 and 1 must be closed on unwind.
    closed.clear();
    bool caught = false;
    try {
        std::vector<FakeFd> fds;
        fds.reserve(4);
        for (int shard = 0; shard < 4; ++shard) {
            if (shard == 2) throw std::runtime_error("Metal arena: cannot open shard 2");
            fds.emplace_back(100 + shard, closer);
        }
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT(caught);
    EXPECT(closed.size() == 2);
    // std::vector destruction order is implementation-defined (libstdc++ forward vs libc++ reverse).
    std::sort(closed.begin(), closed.end());
    EXPECT(closed[0] == 100 && closed[1] == 101);
}

struct FakeEncoderEnder {
    std::vector<int>* ended = nullptr;
    void operator()(int& enc) const noexcept {
        if (ended) ended->push_back(enc);
        enc = 0;
    }
};

void test_compute_encoder_guard_normal_unwind_and_split() {
    std::vector<int> ended;
    FakeEncoderEnder ender{&ended};
    using FakeEncGuard = ComputeEncoderGuardT<int, FakeEncoderEnder>;

    // Normal path: explicit end() ends encoder once, clears concurrent flag, and destructor does not double-end.
    int enc = 1;
    bool concurrent = false;
    {
        FakeEncGuard g{enc, &concurrent, true, ender};
        EXPECT(concurrent);
        g.end();
        EXPECT(enc == 0 && !concurrent);
        EXPECT(ended.size() == 1 && ended[0] == 1);
        g.end();  // idempotent
        EXPECT(ended.size() == 1);
    }
    EXPECT(ended.size() == 1);

    // Exception unwind: active encoder is ended and concurrent flag is cleared.
    ended.clear();
    enc = 2;
    bool caught = false;
    try {
        FakeEncGuard g{enc, &concurrent, true, ender};
        EXPECT(concurrent);
        throw std::runtime_error("simulated token outside vocabulary");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT(caught && enc == 0 && !concurrent);
    EXPECT(ended.size() == 1 && ended[0] == 2);

    // Split callback replacement: ending encoder 3 then replacing with encoder 4 and throwing ends 4 once.
    ended.clear();
    enc = 3;
    caught = false;
    try {
        FakeEncGuard g{enc, nullptr, false, ender};
        g.end();
        enc = 4;
        throw std::runtime_error("simulated mid-layer throw");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT(caught && enc == 0);
    EXPECT(ended.size() == 2 && ended[0] == 3 && ended[1] == 4);
}

}  // namespace

int main() {
    test_pass_split_guard_normal_and_exception();
    test_scoped_buf_release_move_and_unwind();
    test_scoped_fd_move_reset_and_partial_open_unwind();
    test_compute_encoder_guard_normal_unwind_and_split();
    return tona::test::finish("metal_guards");
}
