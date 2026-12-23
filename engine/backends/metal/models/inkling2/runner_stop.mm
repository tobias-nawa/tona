// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One prompt chunk through all visits, and its stop between command buffers (backend.h set_prefill_abort): the rings
// are copied into the free global rows first (chunk_backup.h) and put back on a stop, so the slot stays at the last
// whole chunk. A chunk without room for the copy runs as one unit and stops only at its end.
#include <stdexcept>
#include <string>

#include "backends/metal/guards.h"
#include "backends/metal/models/inkling2/runner.h"
#include "base/env.h"

namespace tona::metal::ink {

namespace {

constexpr uint32_t kVisitsPerBuffer = 6;  // an unstoppable chunk: about 0.9 s per buffer at 2,048 tokens on an M1 Max
// GPU seconds of the buffer a stop waits for: the next answer within 0.5 s of the stop, with the drain and the copy
// back (research/measurements/2026-12-24-mac-inkling-prefill-stop.md)
constexpr double kStopBufferS = 0.25;

void wait_ok(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("Metal: prefill failed: ") + cb.error.description.UTF8String);
}

void blit_pieces(id<MTLCommandBuffer> cb, const std::vector<Buf>& rings, const std::vector<Buf>& globals,
                 const std::vector<backend::BackupPiece>& plan, bool back) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (const backend::BackupPiece& p : plan) {
        id<MTLBuffer> ring = rings[p.ring].b, global = globals[p.global].b;
        if (back)
            [blit copyFromBuffer:global
                     sourceOffset:p.global_off
                         toBuffer:ring
                destinationOffset:p.ring_off
                             size:p.bytes];
        else
            [blit copyFromBuffer:ring
                     sourceOffset:p.ring_off
                         toBuffer:global
                destinationOffset:p.global_off
                             size:p.bytes];
    }
    [blit endEncoding];
}

}  // namespace

std::vector<backend::BackupPiece> Runner::chunk_backup(const Slot& s, int nb) const {
    std::vector<uint64_t> sizes;
    for (const Buf& b : ring_buffers(s.st.live)) sizes.push_back(b.b ? (uint64_t)b.b.length : 0);
    // rows a snapshot behind the chunk still holds are not free
    const int64_t free_row = std::max<int64_t>(s.pos + nb, s.snap ? s.snap_pos : 0);
    return backend::backup_plan(sizes, (uint32_t)s.st.global_kv.size(), layout_.kv_stride, free_row, s.st.kv_cap);
}

uint32_t Runner::visits_per_buffer(bool stoppable) const {
    if (!stoppable) return kVisitsPerBuffer;
    static const int64_t test = env::integer("TONA_TEST_STOP_VISITS", 0);  // test only: a fixed group
    return test > 0 ? (uint32_t)test : backend::stop_group(visit_s_, kStopBufferS, kVisitsPerBuffer);
}

// Buffer k + 1 is committed only after k finished and the stop was not asked, so a stop waits for one buffer
bool Runner::by_visit(State& st, const PassIn& in, const std::vector<backend::BackupPiece>& backup) {
    const bool stoppable = !backup.empty();
    const std::vector<Buf> rings = ring_buffers(st.live);
    std::vector<id<MTLCommandBuffer>> cbs;
    id<MTLCommandBuffer> cb = nil, running = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    ComputeEncoderGuard enc_guard{enc, &pass_.concurrent, false};
    uint32_t in_running = 0, in_cb = 0;
    auto open = [&] {
        cb = [dev_.queue() commandBuffer];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        pass_.concurrent = true;
    };
    auto settle = [&]() -> bool {  // waits for the running buffer; false: the stop came
        if (!running) return true;
        wait_ok(running);
        if (in_running > 0) visit_s_ = (running.GPUEndTime - running.GPUStartTime) / in_running;
        running = nil;
        return !aborted();
    };
    auto close = [&]() -> bool {
        enc_guard.end();
        if (stoppable && !settle()) return false;
        [cb commit];
        if (stoppable)
            running = cb;
        else
            cbs.push_back(cb);
        in_running = in_cb, in_cb = 0, cb = nil;
        return true;
    };
    if (stoppable) {
        cb = [dev_.queue() commandBuffer];
        blit_pieces(cb, rings, st.global_kv, backup, false);
        [cb commit], running = cb, in_running = 0, cb = nil;  // the copy: no visit time
    }
    open();
    pass_.begin(enc, in);
    const uint32_t nv = pass_.visits();
    for (uint32_t vi = 0, group = visits_per_buffer(stoppable); vi < nv; vi++) {
        pass_.visit(enc, st, in, vi), in_cb++;
        if (in_cb < group && vi + 1 < nv) continue;
        if (vi + 1 == nv) pass_.finish(enc, in);
        if (!close()) {
            @autoreleasepool {
                id<MTLCommandBuffer> back = [dev_.queue() commandBuffer];
                blit_pieces(back, rings, st.global_kv, backup, true);
                [back commit];
                wait_ok(back);
            }
            return false;
        }
        group = visits_per_buffer(stoppable);
        if (vi + 1 < nv) open();
    }
    if (stoppable) settle();  // a stop after the last buffer comes too late: the chunk is whole
    for (id<MTLCommandBuffer> c : cbs) wait_ok(c);
    return true;
}

}  // namespace tona::metal::ink
