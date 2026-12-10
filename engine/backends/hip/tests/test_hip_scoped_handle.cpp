// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP RAII ScopedHandle template (no HIP SDK required).
#include <stdexcept>
#include <utility>
#include <vector>

#include "backends/hip/platform/scoped_handle.h"
#include "testing/test_support.h"

namespace {

using tona::gpu::ScopedHandle;

struct FakeRes {
    int id = 0;
};

struct Recorder {
    std::vector<int> freed;
    void operator()(FakeRes* r) const noexcept {
        if (r) freed_ptr->push_back(r->id);
    }
    std::vector<int>* freed_ptr = nullptr;
};

using FakeHandle = ScopedHandle<FakeRes*, Recorder>;

void test_basic_move_put_and_reset() {
    std::vector<int> freed;
    Recorder rec{{}, &freed};
    FakeRes r1{1}, r2{2}, r3{3};

    {
        FakeHandle h1(&r1, rec);
        EXPECT(static_cast<bool>(h1) && h1.get() == &r1);
        FakeHandle h2(std::move(h1));
        EXPECT(h2.get() == &r1);
        EXPECT(freed.empty());

        *h2.put() = &r2;
        EXPECT(freed.size() == 1 && freed[0] == 1);
        EXPECT(h2.get() == &r2);

        FakeHandle h3(&r3, rec);
        h2 = std::move(h3);
        EXPECT(freed.size() == 2 && freed[1] == 2);
        EXPECT(h2.get() == &r3);

        h2.reset();
        EXPECT(freed.size() == 3 && freed[2] == 3);
        h2.reset();  // double reset is a no-op
        EXPECT(freed.size() == 3);
    }
    // Moved-from h1 and h3 must not double-free on scope exit.
    EXPECT(freed.size() == 3);
}

void test_partial_constructor_oom_frees_all_handles_in_reverse() {
    std::vector<int> freed;
    Recorder rec{{}, &freed};
    FakeRes stream_res{10}, arena_res{20}, kv_res{30}, pin_res{40};

    struct FakeForward {
        FakeHandle st;
        FakeHandle w_arena;
        FakeHandle kv_buf;
        FakeHandle host_pin;

        FakeForward(const Recorder& r, FakeRes* s, FakeRes* w, FakeRes* k, FakeRes* p, bool fail_pin)
            : st(nullptr, r), w_arena(nullptr, r), kv_buf(nullptr, r), host_pin(nullptr, r) {
            *st.put() = s;
            *w_arena.put() = w;
            *kv_buf.put() = k;
            if (fail_pin) throw std::runtime_error("simulated hipHostMalloc OOM");
            *host_pin.put() = p;
        }
    };

    bool threw = false;
    try {
        FakeForward fw(rec, &stream_res, &arena_res, &kv_res, &pin_res, true);
        (void)fw;
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw);
    // Destroyed in reverse declaration order: kv_buf (30), w_arena (20), st (10); host_pin was never allocated.
    EXPECT(freed.size() == 3);
    EXPECT(freed[0] == 30 && freed[1] == 20 && freed[2] == 10);
}

}  // namespace

int main() {
    test_basic_move_put_and_reset();
    test_partial_constructor_oom_frees_all_handles_in_reverse();
    return tona::test::finish("hip_scoped_handle");
}
