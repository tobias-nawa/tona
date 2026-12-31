// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Metal RAII PassSplitGuard and ScopedBufT (no Metal SDK required).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/metal/guards.h"
#include "backends/metal/tests/test_metal_kernel_types.h"
#include "backends/metal/tests/test_metal_params_checks.h"
#include "testing/test_support.h"

namespace {

using tona::metal::CbDrainGuardT;
using tona::metal::ComputeEncoderGuardT;
using tona::metal::PassSplitGuard;
using tona::metal::ScopedBufT;
using tona::metal::ScopedFdT;
using tona::metal::validate_tokens;

struct FakeBuf {
    int id = 0;
};

struct FakeDevice {
    std::vector<int> released;
    void release(FakeBuf& b) noexcept {
        if (b.id == 0) return;
        try {
            released.push_back(b.id);
        } catch (...) {
            std::fputs("metal_guards: the fake's log is full\n", stderr);
        }
        b.id = 0;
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
        try {
            if (closed) closed->push_back(fd);
        } catch (...) {
            std::fputs("metal_guards: the fake's log is full\n", stderr);
        }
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
        try {
            if (ended) ended->push_back(enc);
        } catch (...) {
            std::fputs("metal_guards: the fake's log is full\n", stderr);
        }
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

struct FakeCbWaiter {
    std::vector<std::string>* log = nullptr;
    void operator()(int cb) const noexcept {
        try {
            if (log) log->push_back("wait:" + std::to_string(cb));
        } catch (...) {
            std::fputs("metal_guards: the fake's log is full\n", stderr);
        }
    }
};

struct FakePassScope {
    explicit FakePassScope(std::vector<std::string>* l) : log(l) {}
    ~FakePassScope() {
        try {
            if (log) log->emplace_back("pass_scope_exit");
        } catch (...) {
            std::fputs("metal_guards: the fake's log is full\n", stderr);
        }
    }
    FakePassScope(const FakePassScope&) = delete;
    FakePassScope& operator=(const FakePassScope&) = delete;
    std::vector<std::string>* log = nullptr;
};

void test_cb_drain_guard_normal_and_disarm() {
    std::vector<std::string> log;
    FakeCbWaiter waiter{&log};
    using FakeDrain = CbDrainGuardT<int, FakeCbWaiter>;

    // Normal drain waits once on the last tracked CB; destructor does not double-wait.
    {
        FakeDrain d{waiter};
        d.track(1);
        d.track(2);
        d.drain();
        EXPECT(log.size() == 1 && log[0] == "wait:2");
        d.drain();
        EXPECT(log.size() == 1);
    }
    EXPECT(log.size() == 1);

    // Disarm suppresses wait on scope exit.
    log.clear();
    {
        FakeDrain d{waiter};
        d.track(3);
        d.disarm();
    }
    EXPECT(log.empty());
}

void test_cb_drain_guard_unwind() {
    std::vector<std::string> log;
    FakeCbWaiter waiter{&log};
    using FakeDrain = CbDrainGuardT<int, FakeCbWaiter>;

    // Mid-loop throw: last committed CB drains BEFORE outer PassScope destructor runs.
    bool caught = false;
    try {
        const FakePassScope scope{&log};
        FakeDrain d{waiter};
        d.track(10);
        d.track(11);
        throw std::runtime_error("simulated layer failure");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT(caught && log.size() == 2);
    EXPECT(log[0] == "wait:11" && log[1] == "pass_scope_exit");
}

void test_cb_drain_guard_wait_chunk_error() {
    std::vector<std::string> log;
    FakeCbWaiter waiter{&log};
    using FakeDrain = CbDrainGuardT<int, FakeCbWaiter>;

    // Earlier CB error during wait_chunk: later committed CBs drain BEFORE throwing and BEFORE PassScope exits.
    bool caught = false;
    std::string err_msg;
    try {
        const FakePassScope scope{&log};
        FakeDrain d{waiter};
        const std::vector<int> cbs{20, 21, 22};
        for (int cb : cbs) d.track(cb);
        std::string first_err;
        for (int cb : cbs) {
            waiter(cb);
            if (cb == 20 && first_err.empty()) first_err = "cb20 failed";
        }
        d.disarm();
        if (!first_err.empty()) throw std::runtime_error(first_err);
    } catch (const std::runtime_error& e) {
        caught = true;
        err_msg = e.what();
    }
    EXPECT(caught && err_msg == "cb20 failed");
    EXPECT(log.size() == 4 && log[0] == "wait:20");
    EXPECT(log[1] == "wait:21" && log[2] == "wait:22" && log[3] == "pass_scope_exit");
}

void test_validate_tokens_bounds() {
    const uint32_t vocab = 128;
    const int32_t valid[] = {0, 1, 63, 127};
    bool threw_valid = false;
    try {
        validate_tokens(valid, 4, vocab);
        validate_tokens(valid, 0, 0);
    } catch (const std::out_of_range&) {
        threw_valid = true;
    }
    EXPECT(!threw_valid);

    auto expect_oob = [&](const int32_t* toks, int n, uint32_t v) {
        bool threw = false;
        try {
            validate_tokens(toks, n, v);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        EXPECT(threw);
    };

    const int32_t neg_one[] = {0, -1, 5};
    const int32_t int_min[] = {std::numeric_limits<int32_t>::min()};
    const int32_t eq_vocab[] = {0, static_cast<int32_t>(vocab)};
    const int32_t over_vocab[] = {static_cast<int32_t>(vocab + 1)};
    const int32_t zero_tok[] = {0};

    expect_oob(neg_one, 3, vocab);
    expect_oob(int_min, 1, vocab);
    expect_oob(eq_vocab, 2, vocab);
    expect_oob(over_vocab, 1, vocab);
    expect_oob(zero_tok, 1, 0);
}

std::filesystem::path find_metal_kernel(const char* dir_arg, const char* filename) {
    if (dir_arg && dir_arg[0] != '\0') return std::filesystem::path(dir_arg) / filename;
    for (std::filesystem::path p = std::filesystem::current_path();;) {
        const auto cand = p / "engine/backends/metal/kernels" / filename;
        if (std::filesystem::exists(cand)) return cand;
        const auto parent = p.parent_path();
        if (parent.empty() || parent == p) break;
        p = parent;
    }
    return std::filesystem::path(__FILE__).parent_path().parent_path() / "kernels" / filename;
}

void test_m2_ssd_prefill_diag_barrier(const char* kernel_dir) {
    const auto path = find_metal_kernel(kernel_dir, "models/mamba2_ssd.metal");
    std::ifstream f(path);
    EXPECT(f.is_open());
    if (!f.is_open()) return;
    const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t kpos = src.find("kernel void m2_ssd_prefill");
    EXPECT(kpos != std::string::npos);
    if (kpos == std::string::npos) return;
    const size_t init_pos = src.find("tg_diag[tid] = 0.f;", kpos);
    const size_t loop_pos = src.find("for (uint c0 = 0;", kpos);
    EXPECT(init_pos != std::string::npos);
    EXPECT(loop_pos != std::string::npos);
    EXPECT(init_pos < loop_pos);
    if (init_pos == std::string::npos || loop_pos == std::string::npos || init_pos >= loop_pos) return;
    const size_t bar_pos = src.find("threadgroup_barrier(mem_flags::mem_threadgroup);", init_pos);
    EXPECT(bar_pos != std::string::npos);
    EXPECT(bar_pos < loop_pos);
}

}  // namespace

static int test_main(int argc, char** argv) {
    test_pass_split_guard_normal_and_exception();
    test_scoped_buf_release_move_and_unwind();
    test_scoped_fd_move_reset_and_partial_open_unwind();
    test_compute_encoder_guard_normal_unwind_and_split();
    test_cb_drain_guard_normal_and_disarm();
    test_cb_drain_guard_unwind();
    test_cb_drain_guard_wait_chunk_error();
    test_validate_tokens_bounds();
    const char* kernel_dir = argc > 1 ? argv[1] : nullptr;
    test_m2_ssd_prefill_diag_barrier(kernel_dir);
    test_metal_kernel_types::run_all(find_metal_kernel(kernel_dir, "matvec.metal").parent_path().parent_path());
    test_metal_params::run_all();
    return tona::test::finish("metal_guards");
}

int main(int argc, char** argv) {
    return tona::test::guard("metal_guards", [&] { return test_main(argc, argv); });
}
