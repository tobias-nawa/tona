// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The save at a stop, for every loaded model of the pool (server/routes_common.cpp, shutdown_server).
#pragma once

#include <chrono>
#include <cstdio>
#include <exception>

#include "server/engine.h"
#include "server/generator.h"
#include "server/model_pool.h"
#include "server/routes/http_util.h"
#include "server/server_context.h"

namespace tona::server {

// The first call of a stop starts its clock (a stop that did not come through stop_server starts it in shutdown_server)
inline void begin_stop(ServerContext& ctx) {
    if (ctx.stopping.exchange(true)) return;
    const auto budget = std::chrono::duration<double>(stop_budget_s());
    ctx.stop_deadline_ns.store(
        (std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::nanoseconds>(budget))
            .time_since_epoch()
            .count(),
        std::memory_order_release);
}

// The conversations of one model go to the SSD (TONA_PROMPT_CACHE) after its engine thread ended, within the time of
// the stop and never after a second stop signal (cache/stop_save.h). A model that unloads for another reason saves
// nothing.
inline void save_conversations_on_stop(ServerContext& c, ModelSlot& slot) {
    if (!slot.engine || !slot.gen) return;
    try {
        const bool idle = slot.engine->halt();
        const auto deadline = std::chrono::steady_clock::time_point(
            std::chrono::steady_clock::duration(c.stop_deadline_ns.load(std::memory_order_acquire)));
        const double left = std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
        const StopSaved r =
            slot.gen->persist_on_stop({left, [&c] { return c.stop_abort.load(std::memory_order_acquire); }, idle});
        if (r.files > 0)
            fprintf(stderr, "Saved %d conversation%s (%.1f GB) in %.1f s\n", r.files, r.files == 1 ? "" : "s",
                    r.bytes / 1e9, r.seconds);
    } catch (const std::exception& e) {
        fprintf(stderr, "Conversations not saved at the stop: %s\n", e.what());
    }
}

}  // namespace tona::server
