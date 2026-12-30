// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host VRAM budget planner for CUDA Inkling-2-Mini (inkling2_loop): decides context length and how many routed
// experts per layer reside in VRAM vs zero-copy mapped host RAM. Keeps the 100 % VRAM fast path on 16+ GB GPUs.
#pragma once
#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/memory/memory_refusal.h"
#include "models/inkling/vram_plan.h"

namespace tona::cuda {

struct IkVramBudget {
    int64_t free_vram = 0;
    int64_t reserve = 0;
    bool auto_ctx = false;  // the user left the context on auto: the loss rule sets it (plan_default_context)
    // decode speed lost with `slots` experts per layer on the card (host_read_price.h make_decode_loss); empty: the
    // planner's constant rule
    std::function<double(const std::vector<int>&)> decode_loss;
    // device bytes of the host-expert ring for `slots` experts per layer (host_ring_plan.h ring_need): the ring is
    // allocated after the weights, so its bytes come out of what the experts and the cache share; empty: none
    std::function<int64_t(const std::vector<int>&, double)> ring_bytes;
    // parts per layer of that ring at the link the plan assumed: the engine's ring is at least as fine
    // (ring_parts_used)
    std::function<int(const std::vector<int>&, double)> ring_parts;
    // seconds the link needs for the missing bytes of one pass (the ring's copy), for the pass choice
    std::function<double(const std::vector<int>&, double)> ring_copy_seconds;
    double host_exposed_share = 0.6;  // of that time (kRingExposedShare; 1 for direct reads: ik_host_path.h)
    // bytes of the FP8 attention copies when every expert is resident (vram_geometry.h cuda_fp8_bytes), 0 when the card
    // has no FP8 tensor cores; prefill speed that they give (rate with / rate without - 1), traded 1:1 against context
    int64_t dense_fp8_bytes = 0;
    double fp8_prefill_gain = 0.0;
    int64_t total_vram = 0;       // the whole card, 0 when unknown
    int64_t held_by_others = -1;  // bytes other programs hold, -1 when unknown
    int64_t dense_weights = 0;
    int64_t expert_weights = 0;
    int64_t state_and_work = 0;
    int64_t drafter_vram = 0;
    int64_t kv_per_pos = 0;
    int64_t wanted_ctx = 0;
    int64_t native_ctx = 0;
    int n_expert = 0;
    int n_layer = 0;
    int loop_start = 0;
    int loop_end = 0;
    int loop_count = 1;
    std::vector<int64_t> layer_expert_bytes;  // optional per-layer bytes (mixed-bpw GGUF); empty = uniform
    int64_t free_host_ram = 0;                // host bytes the experts may take, reserve left free; 0 = unchecked
    int64_t floor_host_ram = 0;               // the same with the floor left free (a warning between the two)
    std::vector<double> cold_share;  // share of picks on the n least picked experts (pick_order.h); empty: n / E
    bool can_map_host = true;
};

struct IkVramPlan {
    int64_t max_ctx = 0;
    int vram_experts_per_layer = 0;
    int64_t vram_expert_bytes = 0;
    int64_t host_expert_bytes = 0;
    std::vector<int> vram_experts_by_layer;  // empty: uniform vram_experts_per_layer
    bool fp8_dense = false;                  // the FP8 attention copies are made (every expert resident and they pay)
    int ring_parts = 1;                      // parts per layer of the host-expert ring the plan reserved bytes for
    int64_t host_short_bytes = 0;            // host experts beyond the reserve's room that the floor allowed
};

inline void check_ik_host_offload(const IkVramBudget& b, int64_t host_bytes) {
    if (host_bytes <= 0) return;
    if (!b.can_map_host)
        throw std::runtime_error("CUDA inkling2_loop: GPU does not support mapped host memory for expert offload");
    if (b.free_host_ram > 0 && host_bytes > std::max(b.free_host_ram, b.floor_host_ram))
        throw tona::inkling::HostRamShort("CUDA inkling2_loop: offloaded experts need " +
                                              std::to_string(host_bytes >> 20) + " MiB of host RAM, only " +
                                              std::to_string(std::max(b.free_host_ram, b.floor_host_ram) >> 20) +
                                              " MiB are available",
                                          host_bytes);
}

// With every expert resident the FP8 attention copies take context. Keep them (and plan with them, `p` is replaced)
// when the context they cost is no larger than the prefill speed they give (a 1:1 exchange), else keep the context and
// leave the copies out; a plan that offloads experts makes none (the engine makes them only when every expert is
// resident).
inline bool ik_keep_fp8(const IkVramBudget& b, const tona::inkling::VramBudget& s, tona::inkling::VramPlan& p) {
    if (b.dense_fp8_bytes <= 0 || p.offload()) return false;
    tona::inkling::VramBudget with = s;
    with.fixed_buffers = s.fixed_buffers + b.dense_fp8_bytes;
    const tona::inkling::VramPlan q = tona::inkling::plan_vram(with);
    const bool keep =
        !q.offload() && (double)q.max_ctx >= (double)p.max_ctx / (1.0 + std::max(0.0, b.fp8_prefill_gain));
    if (keep) p = q;
    return keep;
}

// The planner of HIP (models/inkling/vram_plan.h) decides context and expert placement, so both backends give the same
// plan at the same free memory: all experts in VRAM when they fit with the wanted context, else the offload when it
// holds more context. CUDA keeps its 2048-position floor and its host-mapping checks.
inline IkVramPlan plan_ik_vram_at(const IkVramBudget& b) {
    constexpr int64_t kMinCtx = 2048;
    const int64_t base = b.dense_weights + b.state_and_work + b.drafter_vram;
    const int64_t room = b.free_vram - b.reserve - base;
    const auto refuse = [&](int64_t needed) {
        backend::MemoryRefusal r;
        r.model = "Inkling";
        r.needed_bytes = needed;
        r.reserve_bytes = b.reserve;
        r.free_bytes = b.free_vram;
        r.total_bytes = b.total_vram;
        r.held_by_others = b.held_by_others;
        throw std::runtime_error(backend::memory_refusal_text(r));
    };
    if (room <= 0) refuse(base + kMinCtx * std::max<int64_t>(0, b.kv_per_pos));
    const int64_t native = b.native_ctx > 0 ? b.native_ctx : kMinCtx;
    if (b.kv_per_pos > 0 && room < kMinCtx * b.kv_per_pos) refuse(base + kMinCtx * b.kv_per_pos);
    tona::inkling::VramBudget s;
    s.free_vram = b.free_vram, s.reserve = b.reserve, s.non_expert_weights = b.dense_weights;
    s.expert_weights = b.expert_weights, s.fixed_buffers = b.state_and_work, s.drafter_bytes = b.drafter_vram;
    s.bytes_per_pos = b.kv_per_pos, s.wanted_ctx = b.wanted_ctx > 0 ? std::min(b.wanted_ctx, native) : native;
    s.n_expert = b.n_expert, s.free_host_ram = b.free_host_ram, s.floor_host_ram = b.floor_host_ram,
    s.cold_share = b.cold_share;
    s.auto_ctx = b.auto_ctx;
    s.decode_loss = b.decode_loss;
    if (b.n_layer > 0) s.n_layer = b.n_layer, s.loop_start = b.loop_start, s.loop_end = b.loop_end;
    if ((int)b.layer_expert_bytes.size() == s.n_layer) s.layer_expert_bytes = b.layer_expert_bytes;
    tona::inkling::VramPlan p = tona::inkling::plan_vram(s);
    // The ring's bytes depend on how many experts are missing and that on the ring's bytes: plan again with the ring of
    // the last plan until they agree (each step only moves experts out of VRAM, so two steps settle it)
    // The parts of the ring trade its bytes against pass time, so the bytes the cache and the ring share enter (zero
    // where the context is at its request: the freed bytes would buy nothing).
    int64_t ring = 0;
    double shared = 0.0;
    const auto shared_of = [&](const tona::inkling::VramPlan& q, int64_t ring_now) {
        return q.max_ctx < s.wanted_ctx ? (double)(q.max_ctx * b.kv_per_pos + ring_now) : 0.0;
    };
    for (int step = 0; step < 4 && b.ring_bytes; ++step) {
        shared = shared_of(p, ring);
        const int64_t need = b.ring_bytes(p.vram_experts, shared);
        if (need == ring) break;
        ring = std::max(ring, need);
        s.fixed_buffers = b.state_and_work + ring;
        p = tona::inkling::plan_vram(s);
    }
    const bool fp8 = ik_keep_fp8(b, s, p);
    if (p.max_ctx < kMinCtx) p.max_ctx = std::min(kMinCtx, native);
    check_ik_host_offload(b, (int64_t)p.host_expert_bytes);
    shared = shared_of(p, ring);
    const int ring_parts = b.ring_parts ? b.ring_parts(p.vram_experts, shared) : 1;
    return {p.max_ctx,
            p.vram_experts_per_layer,
            (int64_t)p.vram_expert_bytes,
            (int64_t)p.host_expert_bytes,
            std::move(p.vram_experts),
            fp8,
            ring_parts,
            p.host_short_bytes};
}

// The same plan, with one more rule for "auto": what a request of N positions gets is never less than N when a request
// of the native context gets N or more. The ring of the host experts is sized for the bytes the cache and the ring
// share, and those are zero where the context is at its request, so a request that is met can plan a larger ring than
// the larger request did; the plan of the larger request holds at the smaller context too (the cache only needs less),
// so it stands.
inline IkVramPlan plan_ik_vram(const IkVramBudget& b) {
    const auto bigger = [&](const std::exception_ptr& refusal) {
        IkVramBudget top = b;
        top.wanted_ctx = 0;  // the native context
        IkVramPlan t = plan_ik_vram_at(top);
        if (t.max_ctx < b.wanted_ctx) {
            if (refusal) std::rethrow_exception(refusal);
            throw std::logic_error("no larger plan");
        }
        t.max_ctx = b.wanted_ctx;
        return t;
    };
    if (!b.auto_ctx || b.wanted_ctx <= 0) return plan_ik_vram_at(b);
    std::exception_ptr refusal;
    try {
        IkVramPlan p = plan_ik_vram_at(b);
        if (p.max_ctx >= b.wanted_ctx) return p;
        try {
            return bigger(nullptr);
        } catch (const std::logic_error&) {
            return p;
        }
    } catch (const std::runtime_error&) {
        refusal = std::current_exception();
    }
    return bigger(refusal);
}

// Per-call token stride of IkCudaBackend::prefill(). Under TONA_DETERMINISTIC=1 without NLL, stay in narrow passes
// (<= max_narrow = 8) so prefill matches single-token decode arithmetic bit-for-bit across cached vs fresh turns.
inline int ik_prefill_step_chunk(int chunk, bool want_nll, bool deterministic, int max_narrow = 8) {
    if (want_nll) return 128;
    if (deterministic) return max_narrow;
    return chunk;
}

// Minimum VRAM expert slots across looped core layers [loop_start, loop_end), or vram_experts_per_layer if unlooped.
inline int ik_loop_core_min_slots(const IkVramBudget& b, const IkVramPlan& p) {
    if (p.vram_experts_by_layer.empty() || b.loop_count <= 1 || b.loop_start < 0 || b.loop_end <= b.loop_start ||
        b.loop_end > (int)p.vram_experts_by_layer.size())
        return p.vram_experts_per_layer;
    int m = b.n_expert;
    for (int l = b.loop_start; l < b.loop_end; ++l) m = std::min(m, p.vram_experts_by_layer[(size_t)l]);
    return m;
}

// True when reserving VRAM for the optional DSpark drafter evicts looped core experts from VRAM. Looped core layers
// execute loop_count (4x) per token, so spilling core experts to host RAM costs more PCIe latency than DSpark recovers
// on 8 GB GPUs (research/measurements/2026-12-07-cuda-final-sweep-rtx4060ti.md).
inline bool ik_should_skip_drafter(const IkVramBudget& b, const IkVramPlan& with_dr, const IkVramPlan& without_dr) {
    if (b.drafter_vram <= 0 || b.n_expert <= 0 || b.loop_count <= 1) return false;
    const int c_with = ik_loop_core_min_slots(b, with_dr);
    const int c_without = ik_loop_core_min_slots(b, without_dr);
    return c_with < b.n_expert && c_with < c_without;
}

}  // namespace tona::cuda
