// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Metal RAII PassSplitGuard and ScopedBufT (no Metal SDK required).
#include <functional>
#include <stdexcept>
#include <vector>

#include "backends/metal/guards.h"
#include "testing/test_support.h"

namespace {

using tona::metal::PassSplitGuard;
using tona::metal::ScopedBufT;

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

}  // namespace

int main() {
    test_pass_split_guard_normal_and_exception();
    test_scoped_buf_release_move_and_unwind();
    return tona::test::finish("metal_guards");
}
