// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pipelined copy between device memory and ordinary (pageable) host memory through a small ring of pinned staging
// blocks. While the device copies block k+1 into or out of pinned memory, the calling thread moves block k between the
// pinned block and the caller's buffer, so the two sides run at the same time and the copy takes as long as the slower
// one. Pinned memory is limited and other programs need the RAM, so only a ring of a few blocks is pinned, never a
// whole checkpoint (HIP docs, "host memory": pinned memory improves transfer bandwidth, up to 3x over pageable, but
// reduces the RAM left for other processes; CUDA runtime API, cudaHostAlloc: "best used sparingly to allocate staging
// areas for data exchange between host and device").
//
// Pure host logic, unit-tested with a fake device. The platform supplies the copy call and the wait (Ops):
//   void start_d2h(void* pinned, const void* dev, size_t n, int slot)   enqueue device -> pinned, return at once
//   void start_h2d(void* dev, const void* pinned, size_t n, int slot)   enqueue pinned -> device, return at once
//   void wait(int slot)                                                 until the last copy of that slot is done
// Copies of one StagedCopy run in the order they were started (one stream), so an import never reads a block that an
// earlier call of the same sequence has not written.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>

namespace tona::backend {

// What the link looks like: time of one copy call and sustained rate. Both are measured by the platform (two copies of
// different sizes: t = call_s + n / bytes_per_s) and refined from every finished transfer.
struct LinkModel {
    double call_s = 0.0;
    double bytes_per_s = 0.0;

    bool known() const { return bytes_per_s > 0.0; }
    double seconds(double bytes) const { return known() ? call_s + bytes / bytes_per_s : 0.0; }
};

// Two copies (n1 < n2 bytes in t1 and t2 seconds): the line t = call_s + n / bytes_per_s. A noisy pair that does not
// grow gives an unknown model.
inline LinkModel fit_link(double n1, double t1, double n2, double t2) {
    if (n2 <= n1 || t2 <= t1 || n1 <= 0.0) return {};
    LinkModel m;
    m.bytes_per_s = (n2 - n1) / (t2 - t1);
    m.call_s = std::max(0.0, t1 - n1 / m.bytes_per_s);
    return m;
}

// Moving average of the rate after each transfer (alpha 1/4: a new run counts a quarter, the history decides the rest).
inline LinkModel refine_link(LinkModel m, double bytes, double seconds) {
    if (bytes <= 0.0 || seconds <= 0.0) return m;
    const double rate = bytes / seconds;
    m.bytes_per_s = m.known() ? 0.75 * m.bytes_per_s + 0.25 * rate : rate;
    return m;
}

struct StagingPlan {
    size_t block_bytes = 0;
    int blocks = 0;
    size_t pinned_bytes() const { return block_bytes * static_cast<size_t>(blocks); }
};

// One call costs call_s and a block takes block / bytes_per_s: the call stays below `call_share` of a block when
// block >= call_s * bytes_per_s / call_share. Rounded up to a power of two so blocks stay aligned, clamped so that the
// pinned ring stays small (`max_pinned` bytes in total) and never exceeds the data of one transfer.
// 3 blocks: one being copied by the device, one by the host, one of slack against jitter of the memcpy.
inline StagingPlan plan_staging(const LinkModel& link, size_t max_pinned, size_t transfer_bytes,
                                double call_share = 0.05) {
    constexpr int kBlocks = 3;
    constexpr size_t kMinBlock = size_t{1} << 20;  // below this the copy engine has no room to reach its rate
    StagingPlan p;
    p.blocks = kBlocks;
    const double want = link.known() ? link.call_s * link.bytes_per_s / call_share : static_cast<double>(8 * kMinBlock);
    size_t block = std::bit_ceil(static_cast<size_t>(std::max<double>(want, static_cast<double>(kMinBlock))));
    block = std::min(block, std::bit_floor(std::max<size_t>(max_pinned / kBlocks, kMinBlock)));
    if (transfer_bytes > 0 && transfer_bytes < block) block = std::max<size_t>(std::bit_ceil(transfer_bytes), 4096);
    p.block_bytes = block;
    return p;
}

template <class Ops>
class StagedCopy {
public:
    // `pinned` holds plan.pinned_bytes() bytes of page-locked memory
    StagedCopy(Ops& ops, uint8_t* pinned, const StagingPlan& plan) : ops_(ops), pinned_(pinned), plan_(plan) {}

    // device -> host buffer. Returns after the device copy of the last block of this call is queued; finish() ends it.
    void d2h(uint8_t* host, const uint8_t* dev, size_t n) {
        for (size_t off = 0; off < n; off += plan_.block_bytes) {
            const size_t len = std::min(plan_.block_bytes, n - off);
            if (full()) drain_one();
            const int slot = next_slot();
            ops_.start_d2h(block(slot), dev + off, len, slot);
            flight_.push_back({slot, host + off, len});
        }
    }

    // host buffer -> device
    void h2d(uint8_t* dev, const uint8_t* host, size_t n) {
        for (size_t off = 0; off < n; off += plan_.block_bytes) {
            const size_t len = std::min(plan_.block_bytes, n - off);
            if (full()) drain_one();
            const int slot = next_slot();
            std::memcpy(block(slot), host + off, len);
            ops_.start_h2d(dev + off, block(slot), len, slot);
            flight_.push_back({slot, nullptr, len});
        }
    }

    // Everything started is finished and, for d2h, in the caller's buffers
    void finish() {
        while (!flight_.empty()) drain_one();
    }

private:
    struct Flight {
        int slot;
        uint8_t* host;  // destination of a d2h block, null for h2d
        size_t len;
    };

    bool full() const { return static_cast<int>(flight_.size()) >= plan_.blocks; }
    int next_slot() { return (cursor_++) % plan_.blocks; }
    uint8_t* block(int slot) const { return pinned_ + static_cast<size_t>(slot) * plan_.block_bytes; }

    void drain_one() {
        const Flight f = flight_.front();
        flight_.pop_front();
        ops_.wait(f.slot);
        if (f.host) std::memcpy(f.host, block(f.slot), f.len);
    }

    Ops& ops_;
    uint8_t* pinned_;
    StagingPlan plan_;
    std::deque<Flight> flight_;
    int cursor_ = 0;
};

}  // namespace tona::backend
