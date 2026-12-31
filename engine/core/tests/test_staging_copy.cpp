// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// core/memory/staging_copy.h: the link fit, the block plan and the pipelined copy through a ring of pinned blocks,
// against a fake device whose copies complete only when waited for. Bits must come back identical.
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/memory/staging_copy.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;

std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t x = seed * 2654435761u + 1;
    for (auto& b : v) x = x * 1664525u + 1013904223u, b = static_cast<uint8_t>(x >> 24);
    return v;
}

// A device whose copy "runs" until wait(): data moves at wait time, never earlier, so a block that is read or
// overwritten too early shows up as wrong bits. Counts the copies in flight to see the overlap.
struct FakeOps {
    struct Pending {
        bool d2h = false;
        void* to = nullptr;
        const void* from = nullptr;
        size_t n = 0;
        bool busy = false;
    };
    Pending slot[8];
    int in_flight = 0, max_in_flight = 0, host_work_with_device_busy = 0, host_work = 0, bad_reuse = 0;

    void begin(int s, Pending p) {
        if (slot[s].busy) bad_reuse++;
        p.busy = true;
        slot[s] = p;
        max_in_flight = std::max(max_in_flight, ++in_flight);
    }
    void start_d2h(void* pinned, const void* dev, size_t n, int s) { begin(s, {true, pinned, dev, n}); }
    void start_h2d(void* dev, const void* pinned, size_t n, int s) {
        // the pinned block is read by the device later: snapshot it so a premature overwrite is caught at wait()
        begin(s, {false, dev, pinned, n});
    }
    void wait(int s) {
        Pending& p = slot[s];
        if (!p.busy) return;
        std::memcpy(p.to, p.from, p.n);
        p.busy = false;
        in_flight--;
        host_work++;
        if (in_flight > 0) host_work_with_device_busy++;
    }
};

void test_link_fit_and_plan() {
    // 20 us per call and 40 GB/s: 100 KB takes 22.5 us, 100 MB 2.5 ms + 20 us
    const LinkModel m = fit_link(100e3, 20e-6 + 100e3 / 40e9, 100e6, 20e-6 + 100e6 / 40e9);
    EXPECT(m.known() && m.bytes_per_s > 39e9 && m.bytes_per_s < 41e9);
    EXPECT(m.call_s > 19e-6 && m.call_s < 21e-6);
    EXPECT(!fit_link(100e6, 1e-3, 100e3, 2e-3).known());  // sizes out of order
    EXPECT(!fit_link(100e3, 2e-3, 100e6, 1e-3).known());  // time does not grow: noise, no model
    LinkModel r = refine_link({}, 4e9, 0.1);
    EXPECT(r.bytes_per_s == 4e10);
    r = refine_link(r, 4e9, 0.2);  // 20 GB/s: 0.75 * 40 + 0.25 * 20
    EXPECT(r.bytes_per_s > 34.9e9 && r.bytes_per_s < 35.1e9);
    EXPECT(refine_link(r, 0, 1).bytes_per_s == r.bytes_per_s);

    // call share 5%: block >= 20 us * 40 GB/s / 0.05 = 16 MB -> 16 MiB (power of two above), ring of 3
    StagingPlan p = plan_staging(m, size_t{256} << 20, 0);
    EXPECT(p.blocks == 3 && p.block_bytes == (size_t{16} << 20) && p.pinned_bytes() == (size_t{48} << 20));
    // a slow link with a cheap call needs small blocks, never below 1 MiB
    p = plan_staging({5e-6, 3e9}, size_t{256} << 20, 0);
    EXPECT(p.block_bytes == (size_t{1} << 20));
    // the pinned budget wins over the wish
    p = plan_staging(m, size_t{12} << 20, 0);
    EXPECT(p.pinned_bytes() <= (size_t{12} << 20) && p.block_bytes == (size_t{4} << 20));
    // unknown link: a fixed start of 8 MiB, small transfers shrink the block
    EXPECT(plan_staging({}, size_t{256} << 20, 0).block_bytes == (size_t{8} << 20));
    EXPECT(plan_staging({}, size_t{256} << 20, 5000).block_bytes == 8192);
}

void test_d2h_bit_exact_and_overlapped() {
    for (size_t total :
         {size_t{0}, size_t{1}, size_t{4095}, size_t{4096}, size_t{4097}, size_t{100000}, size_t{1000003}}) {
        const std::vector<uint8_t> dev = pattern(total, 7);
        std::vector<uint8_t> host(total, 0xEE), pinned(size_t{3} * 4096);
        FakeOps ops;
        StagedCopy<FakeOps> cp(ops, pinned.data(), {4096, 3});
        // three calls with ragged boundaries, like the arrays of one stash
        const size_t a = total / 3, b = total / 2;
        cp.d2h(host.data(), dev.data(), a);
        cp.d2h(host.data() + a, dev.data() + a, b - a);
        cp.d2h(host.data() + b, dev.data() + b, total - b);
        cp.finish();
        EXPECT(host == dev);
        EXPECT(ops.bad_reuse == 0 && ops.in_flight == 0);
        if (total > size_t{4} * 4096) {
            EXPECT(ops.max_in_flight == 3);
            // the host copied a block while the device still had another one queued, except for the last ones
            EXPECT(ops.host_work_with_device_busy >= ops.host_work - 3);
        }
    }
}

void test_h2d_bit_exact_and_ring_reuse() {
    for (size_t total : {size_t{1}, size_t{4096}, size_t{4097}, size_t{250000}, size_t{1000003}}) {
        const std::vector<uint8_t> src = pattern(total, 11);
        std::vector<uint8_t> dev(total, 0), pinned(size_t{3} * 4096);
        FakeOps ops;
        StagedCopy<FakeOps> cp(ops, pinned.data(), {4096, 3});
        const size_t a = total / 4;
        cp.h2d(dev.data(), src.data(), a);
        cp.h2d(dev.data() + a, src.data() + a, total - a);
        cp.finish();
        EXPECT(dev == src);
        EXPECT(ops.bad_reuse == 0 && ops.in_flight == 0);
    }
}

void test_two_transfers_reuse_one_ring() {
    std::vector<uint8_t> pinned(size_t{3} * 4096);
    FakeOps ops;
    StagedCopy<FakeOps> cp(ops, pinned.data(), {4096, 3});
    for (uint32_t round = 0; round < 4; round++) {
        const std::vector<uint8_t> dev = pattern(30001 + round * 777, round);
        std::vector<uint8_t> host(dev.size());
        cp.d2h(host.data(), dev.data(), dev.size());
        cp.finish();
        EXPECT(host == dev);
        std::vector<uint8_t> back(dev.size());
        cp.h2d(back.data(), host.data(), host.size());
        cp.finish();
        EXPECT(back == dev);
    }
    EXPECT(ops.bad_reuse == 0);
}

}  // namespace

int main() {
    test_link_fit_and_plan();
    test_d2h_bit_exact_and_overlapped();
    test_h2d_bit_exact_and_ring_reuse();
    test_two_transfers_reuse_one_ring();
    return tona::test::finish("staging_copy");
}
