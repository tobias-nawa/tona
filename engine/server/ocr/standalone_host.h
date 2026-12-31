// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The card when no chat engine runs on it: the reader allocates for itself as long as `available()` (free memory of
// the card minus the reserve of the desktop) covers what it asks for.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "models/mineru/gpu_host.h"
#include "server/ocr/card_host.h"

namespace tona::server {

// `probe` tells whether a chat model loads: the host refuses calls meanwhile and waits for the end of the load
std::shared_ptr<mineru::GpuHost> make_standalone_card_host(std::function<int64_t()> available, LoadProbe probe = {},
                                                           const std::atomic<bool>* stop = nullptr);

}  // namespace tona::server
