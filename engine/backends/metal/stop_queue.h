// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The command buffers of one prompt chunk that a stop may end (Backend::set_prefill_abort): a stoppable queue commits
// buffer k + 1 only after k finished and the stop was not asked, so a stop waits for one buffer; an unstoppable one
// commits each buffer at once and waits at the end. Every buffer that ran stays listed for the caller's timing.
#pragma once

#ifdef __OBJC__
#import <Metal/Metal.h>

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tona::metal {

class StopQueue {
public:
    StopQueue(bool stoppable, std::function<bool()> stop) : stoppable_(stoppable), stop_(std::move(stop)) {}

    // Commits cb, which holds `units` layers; false when the stop came first: cb is not committed, nor any after it
    bool submit(id<MTLCommandBuffer> cb, uint32_t units) {
        if (stopped_) return false;
        if (stoppable_ && !settle()) return false;
        [cb commit];
        ran_.push_back(cb);
        running_units_ = units;
        return true;
    }

    // Waits for every committed buffer; throws on a GPU error
    void drain() {
        for (id<MTLCommandBuffer> cb : ran_) wait_ok(cb);
    }

    bool stopped() const { return stopped_; }
    // GPU seconds per layer of the last buffer a stoppable queue waited for (0 before the first)
    double unit_s() const { return unit_s_; }
    const std::vector<id<MTLCommandBuffer>>& ran() const { return ran_; }

private:
    static void wait_ok(id<MTLCommandBuffer> cb) {
        [cb waitUntilCompleted];
        if (cb.error)
            throw std::runtime_error(std::string("Metal: prefill failed: ") + cb.error.description.UTF8String);
    }

    bool settle() {
        if (ran_.empty()) return true;
        id<MTLCommandBuffer> last = ran_.back();
        wait_ok(last);
        if (running_units_ > 0) unit_s_ = (last.GPUEndTime - last.GPUStartTime) / running_units_;
        stopped_ = stop_ && stop_();
        return !stopped_;
    }

    bool stoppable_ = false;
    std::function<bool()> stop_;
    std::vector<id<MTLCommandBuffer>> ran_;
    uint32_t running_units_ = 0;
    double unit_s_ = 0;
    bool stopped_ = false;
};

}  // namespace tona::metal
#endif
