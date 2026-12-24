// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One prompt chunk through all visits, and its stop between command buffers (backend.h set_prefill_abort): the rings
// are copied into the free global rows first (chunk_backup.h) and put back on a stop, so the slot stays at the last
// whole chunk. A chunk without room for the copy runs as one unit and stops only at its end.
#include <stdexcept>
#include <string>

#include "backends/metal/guards.h"
#include "backends/metal/models/inkling2/runner.h"
#include "backends/metal/stop_queue.h"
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

// A stoppable chunk commits buffer k + 1 only after k finished and the stop was not asked (stop_queue.h)
bool Runner::by_visit(State& st, const PassIn& in, const std::vector<backend::BackupPiece>& backup) {
    const bool stoppable = !backup.empty();
    const std::vector<Buf> rings = ring_buffers(st.live);
    StopQueue q(stoppable, [this] { return aborted(); });
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    ComputeEncoderGuard enc_guard{enc, &pass_.concurrent, false};
    uint32_t in_cb = 0;
    auto open = [&] {
        cb = [dev_.queue() commandBuffer];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        pass_.concurrent = true;
    };
    if (stoppable) {
        id<MTLCommandBuffer> copy = [dev_.queue() commandBuffer];
        blit_pieces(copy, rings, st.global_kv, backup, false);
        q.submit(copy, 0);  // the copy: no visit time
    }
    open();
    pass_.begin(enc, in);
    const uint32_t nv = pass_.visits();
    for (uint32_t vi = 0, group = visits_per_buffer(stoppable); vi < nv; vi++) {
        pass_.visit(enc, st, in, vi), in_cb++;
        if (in_cb < group && vi + 1 < nv) continue;
        if (vi + 1 == nv) pass_.finish(enc, in);
        enc_guard.end();
        if (!q.submit(cb, in_cb)) break;
        visit_s_ = q.unit_s() > 0 ? q.unit_s() : visit_s_;
        in_cb = 0, group = visits_per_buffer(stoppable);
        if (vi + 1 < nv) open();
    }
    q.drain();
    if (!q.stopped()) return true;
    @autoreleasepool {
        id<MTLCommandBuffer> back = [dev_.queue() commandBuffer];
        blit_pieces(back, rings, st.global_kv, backup, true);
        [back commit];
        wait_ok(back);
    }
    return false;
}

}  // namespace tona::metal::ink
