// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Who lends the card to the page reader (models/mineru/gpu_host.h): the engine of the chat model when one runs, else
// nobody and the reader allocates for itself within the reserve of the desktop.
#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>

#include "models/mineru/gpu_host.h"
#include "server/model_pool.h"

namespace tona::server {

// The card of a chat engine: calls run on its thread between passes when no chat runs or waits; the memory is lent by
// its backend (Backend::lend_scratch) and goes back before a chat is admitted. `room` is what a plain allocation may
// take (free memory beyond the reserve) for a backend that has no slots to lend.
// Whether a chat model is loading anywhere in the pool, and the time left of that load when it is known
struct LoadInfo {
    bool loading = false;
    double remaining_ms = -1;
};
using LoadProbe = std::function<LoadInfo()>;
// Blocks up to `max` until no load runs or `stop` is set; true: no load runs (or stopped)
bool wait_load_end(const LoadProbe& probe, std::chrono::milliseconds max, const std::atomic<bool>* stop);

// The card of the chat model of `slot`, whatever state it is in: its engine lends when it runs; while a model loads
// the page waits or reads on the CPU; with no engine and no load the reader allocates for itself (as the standalone
// host). Whatever it built in its own memory goes back before any load starts (ModelSlot::release_card).
std::shared_ptr<mineru::GpuHost> make_engine_card_host(std::shared_ptr<ModelSlot> slot, std::function<int64_t()> room,
                                                       LoadProbe probe = {}, const std::atomic<bool>* stop = nullptr);

}  // namespace tona::server
