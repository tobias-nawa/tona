// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// TONA_CTX_AUTO=1 (the context left on auto in the setup): a start lowers its context to what the GPU memory beside
// other programs holds, before it builds the cache. Over the working set a model runs several times slower
// (research/measurements/2026-12-24-mac-gpu-working-set-cliff.md), so the warning of pool_check.h is not enough. The
// cost of a context comes from two trial builds of the runner, not from a formula, so it cannot drift from the code.
// A context set by hand stays as asked; pool_check.h warns about it.
#pragma once

#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>

#include "backends/metal/auto_ctx_plan.h"
#include "backends/metal/device.h"
#include "backends/metal/pool_check.h"
#include "backends/metal/slot_kv.h"
#include "base/env.h"
#include "core/memory/second_chat.h"
#include "models/context_floors.h"

namespace tona::metal {

// No further conversation reserves anything at the start
struct NoSlotReserve {
    template <class R>
    int64_t operator()(const R&, int64_t) const {
        return 0;
    }
};

// build(ctx) returns an owner of the runner for ctx positions; each is dropped (and under ARC its buffers freed) before
// the next. A build may leave caches in the weights the first time: counted once, they stay counted. reserve(runner,
// per_pos) of the second build: the bytes the further conversations reserve beside the first (slot_kv.h).
template <class Build, class Reserve = NoSlotReserve>
CtxCost trial_ctx_cost(Device& dev, Build&& build, Reserve&& reserve = {}) {
    id<MTLDevice> d = dev.dev();
    const int64_t live0 = (int64_t)d.currentAllocatedSize, counted0 = (int64_t)dev.allocated();
    @autoreleasepool {
        (void)build(kCtxTrialA);
    }
    const int64_t kept = std::max<int64_t>(0, (int64_t)d.currentAllocatedSize - live0);
    const int64_t a = (int64_t)dev.allocated() - counted0 - kept, counted1 = (int64_t)dev.allocated();
    CtxCost c;
    @autoreleasepool {
        const auto r = build(kCtxTrialB);
        const int64_t b = (int64_t)dev.allocated() - counted1;
        c.per_pos = std::max<int64_t>(0, (b - a) / (kCtxTrialB - kCtxTrialA));
        c.fixed = std::max<int64_t>(0, b - kCtxTrialB * c.per_pos) + reserve(*r, c.per_pos);
        dev.uncount((uint64_t)(a + b));
    }
    return c;
}

inline void log_ctx_cut(const char* model, int64_t ctx, int64_t asked, const Device& dev, double ms) {
    if (ctx < asked)
        std::fprintf(stderr,
                     "Metal: %s starts with a context of %lld instead of %lld: other programs hold %.2f GB of GPU "
                     "memory (trial builds %.0f ms)\n",
                     model, (long long)ctx, (long long)asked, (double)std::max<int64_t>(0, dev.others_in_use()) / 1e9,
                     ms);
}

// The context a start builds: asked, or with TONA_CTX_AUTO=1 at most what fits; `mapped` are the bytes of the
// weights file, counted as held like in the pool check
template <class Build>
int64_t start_ctx(const char* model, Device& dev, int64_t mapped, int64_t asked, Build&& build) {
    if (env::integer("TONA_CTX_AUTO", 0) == 0 || asked <= kCtxTrialB) return asked;
    const auto t0 = std::chrono::steady_clock::now();
    const CtxCost c = trial_ctx_cost(dev, build);
    const int64_t usable = usable_bytes((int64_t)dev.dev().recommendedMaxWorkingSetSize, dev.others_in_use());
    const int64_t ctx = fit_ctx(asked, c, mapped + (int64_t)dev.allocated(), usable);
    log_ctx_cut(model, ctx, asked, dev,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return ctx;
}

// A start with several conversations: the context and the cells each further one reserves
struct StartPlan {
    int64_t ctx = 0;
    int64_t seq_step = 0;  // 0: nothing reserved, the further conversations take turns (second_chat.h)
};

// As start_ctx, and with TONA_CTX_AUTO=1 the further conversations' reserve chosen by the shared rule
// (core/memory/second_chat.h): the first KV step, else half of it, else none, as long as the lone chat loses at most
// kContextLossShare of the context it would have alone. Metal has no expert slots, so the context is the measure.
// held_of(runner): slot 0's storage in the second trial build, whose planes hold kCtxTrialB cells.
// What a start asks for: the model's name for the log, the bytes of its weights file, the context, the conversations
struct StartAsk {
    const char* model;
    int64_t mapped, asked;
    int seqs;
};

template <class Build, class Held>
StartPlan start_plan(Device& dev, const StartAsk& q, Build&& build, Held&& held_of) {
    const char* model = q.model;
    const int64_t mapped = q.mapped, asked = q.asked;
    const int seqs = q.seqs;
    const int64_t first = backend::kv_step_init(asked, slot_kv_step_init());
    if (seqs <= 1) return {start_ctx(model, dev, mapped, asked, build), first};
    if (env::integer("TONA_CTX_AUTO", 0) == 0 || asked <= kCtxTrialB) return {asked, first};
    const auto t0 = std::chrono::steady_clock::now();
    int64_t held = 0;
    const CtxCost c = trial_ctx_cost(dev, build, [&](const auto& r, int64_t) { return held = (int64_t)held_of(r), 0; });
    const int64_t usable = usable_bytes((int64_t)dev.dev().recommendedMaxWorkingSetSize, dev.others_in_use());
    const int64_t taken = mapped + (int64_t)dev.allocated();
    const auto ctx_of = [&](int64_t step) {
        const int64_t reserve =
            step > 0 ? (seqs - 1) * std::max<int64_t>(0, held + (step - kCtxTrialB) * c.per_pos) : 0;
        return fit_ctx(asked, {c.fixed + reserve, c.per_pos}, taken, usable);
    };
    const backend::SecondChat sc = backend::choose_second_chat([&](int64_t step) { return (int)ctx_of(step); }, nullptr,
                                                               tona::kContextLossShare, first);
    const StartPlan out{ctx_of(sc.step), sc.step};
    log_ctx_cut(model, out.ctx, asked, dev,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    std::fprintf(stderr,
                 "Metal: %s second chat: %s (reserve %lld cells; a lone chat keeps a context of %lld of %lld)\n", model,
                 backend::second_chat_text(sc), (long long)sc.step, (long long)out.ctx, (long long)ctx_of(0));
    return out;
}

}  // namespace tona::metal
