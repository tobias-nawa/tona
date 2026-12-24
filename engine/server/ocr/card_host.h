// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Who lends the card to the page reader (models/mineru/gpu_host.h): the engine of the chat model when one runs, else
// nobody and the reader allocates for itself within the reserve of the desktop.
#pragma once

#include <functional>
#include <memory>

#include "models/mineru/gpu_host.h"
#include "server/model_pool.h"

namespace tona::server {

// The card of a chat engine: calls run on its thread between passes when no chat runs or waits; the memory is lent by
// its backend (Backend::lend_scratch) and goes back before a chat is admitted. `room` is what a plain allocation may
// take (free memory beyond the reserve) for a backend that has no slots to lend.
std::shared_ptr<mineru::GpuHost> make_engine_card_host(std::shared_ptr<ModelSlot> slot, std::function<int64_t()> room);

}  // namespace tona::server
