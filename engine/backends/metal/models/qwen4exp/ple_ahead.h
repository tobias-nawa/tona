// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The n-gram rows of the next prefill chunk, copied on a host thread while the GPU computes the current one. The table
// is a file mapping as large as the RAM; with the memory full, the copy of a chunk's 32,768 rows waited 0.4 to 3 s for
// the SSD before the chunk's first command buffer could go
// (research/measurements/2026-12-22-mac-qwen4-64k-prefill-stall.md). The copy is the same bytes from the same rows; the
// chunk takes it only if its own row list is the same, otherwise it copies as before (a retry, another slot, slices
// that end elsewhere). One spare buffer of a chunk's rows, allocated with the pass, so the expert arena counts it.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#include "backends/metal/device.h"
#include "models/qwen4exp/ple_prefetch.h"

namespace tona::metal {

class PleAhead {
public:
    explicit PleAhead(Buf spare) : spare_(std::move(spare)) {}
    ~PleAhead() { stop(); }
    PleAhead(const PleAhead&) = delete;
    PleAhead& operator=(const PleAhead&) = delete;

    // Copies the rows of the table (row_bytes each) into the spare buffer on a thread; an earlier copy ends first
    void start(const uint8_t* table, uint64_t row_bytes, std::vector<int32_t> rows) {
        stop();
        if (rows.empty() || rows.size() * row_bytes > spare_.b.length - spare_.off) return;
        rows_ = std::move(rows), quit_ = false, complete_ = false;
        th_ = std::thread([this, table, row_bytes] { copy(table, row_bytes); });
    }

    // true: the spare held exactly these rows and is now `stage` (the old stage becomes the spare). The GPU must be
    // done with `stage`: the caller asks before it writes the pass's inputs.
    bool take(const std::vector<int32_t>& rows, Buf& stage) {
        wait();
        const bool hit = complete_ && rows == rows_;
        rows_.clear(), complete_ = false;
        if (hit) std::swap(stage, spare_);
        return hit;
    }

    // Ends a copy early (an abort, the end of the pass) and waits for the thread, so the spare is never written after
    void stop() {
        quit_ = true;
        wait();
        rows_.clear(), complete_ = false;
    }

private:
    void wait() {
        if (th_.joinable()) th_.join();
    }
    void copy(const uint8_t* table, uint64_t row_bytes) {
        // Ask for all pages first: the SSD serves them together instead of one fault at a time (ple_prefetch.h)
        backend::ple_prefetch::prefetch(table, row_bytes, rows_.data(), rows_.size());
        uint8_t* dst = static_cast<uint8_t*>(spare_.b.contents) + spare_.off;
        constexpr size_t kStep = 1024;  // rows between two looks at quit_: 72 KB for Qwen4
        for (size_t at = 0; at < rows_.size(); at++) {
            if (at % kStep == 0 && quit_.load(std::memory_order_relaxed)) return;
            std::memcpy(dst + at * row_bytes, table + (uint64_t)rows_[at] * row_bytes, row_bytes);
        }
        complete_ = true;
    }

    Buf spare_;
    std::vector<int32_t> rows_;
    std::thread th_;
    std::atomic<bool> quit_{false};
    bool complete_ = false;  // written by the thread, read after join
};

}  // namespace tona::metal
