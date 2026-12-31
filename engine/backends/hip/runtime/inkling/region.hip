// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations in the global KV caches of Inkling (core/memory/kv_regions.h): each owns a run of rows of every
// global layer's cache and of the drafter's, the first from row 0, the second in the free end. The recurrent state
// and the local window rings are not rows: they belong to the conversation that runs and move through the host when
// the turn passes on (Backend::use_slot).
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/runtime/inkling/dspark.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "models/kv_int8.h"

namespace tona::gpu::inkling {

void Forward::destroy_set(GraphSet& gs) noexcept {
    if (gs.exec) (void)hipGraphExecDestroy(gs.exec), gs.exec = nullptr;
    for (auto*& e : gs.verify)
        if (e) (void)hipGraphExecDestroy(e), e = nullptr;
}

void Forward::release() noexcept {
    if (exec_) (void)hipGraphExecDestroy(exec_), exec_ = nullptr;
    for (auto*& e : verify_exec_)
        if (e) (void)hipGraphExecDestroy(e), e = nullptr;
    for (auto& [row0, gs] : graph_sets_) destroy_set(gs);
    graph_sets_.clear();
    if (cap_) (void)hipStreamDestroy(cap_), cap_ = nullptr;
    if (moe_ev_) (void)hipEventDestroy(moe_ev_), moe_ev_ = nullptr;
    auto freeh = [](auto*& p) {
        if (p) (void)hipHostFree(p), p = nullptr;
    };
    freeh(logits_pin_), freeh(embed_pin_), freeh(moe_off_pin_);
    arena_.release(), dspark_.reset();
}

void Forward::set_region(int64_t row0, int64_t rows) {
    if (row0 < 0 || rows < 0 || row0 + rows > max_ctx_)
        throw std::logic_error("inkling::Forward: region outside the cache");
    if (row0 != row0_) {
        const int64_t row0_old = row0_;
        GraphSet& out = graph_sets_[row0_];
        out.exec = exec_, exec_ = nullptr;
        for (int i = 0; i <= kVerify; i++) out.verify[i] = verify_exec_[i], verify_exec_[i] = nullptr;
        if (auto it = graph_sets_.find(row0); it != graph_sets_.end()) {
            exec_ = it->second.exec;
            for (int i = 0; i <= kVerify; i++) verify_exec_[i] = it->second.verify[i];
            graph_sets_.erase(it);
        }
        // Two sets are enough for two conversations (the one that runs and the one that ran last); a third region start
        // would only hold device memory
        for (auto it = graph_sets_.begin(); it != graph_sets_.end();) {
            if (it->first == row0_old) {
                ++it;
                continue;
            }
            destroy_set(it->second);
            it = graph_sets_.erase(it);
        }
    }
    row0_ = row0, region_rows_ = rows;
    if (dspark_) dspark_->set_region(row0);
}

// [int stride][kTargets][stride][d] floats of the last narrow pass: the features the next draft() injects; none after a
// wide pass (a prefill chunk injects at once)
size_t Forward::feat_bytes() const {
    if (!feat_buf_ || last_feat_stride_ > kVerify) return sizeof(int);
    return sizeof(int) + (size_t)DSpark::kTargets * (size_t)last_feat_stride_ * h_.d * sizeof(float);
}

// The copies run on the stream of the passes (a plain hipMemcpy goes through the default stream, which a non-blocking
// stream does not wait for) and end before the call returns, so the host buffer outlives them
void Forward::export_feat(uint8_t* host) const {
    const int stride = feat_bytes() > sizeof(int) ? last_feat_stride_ : 0;
    std::memcpy(host, &stride, sizeof(int));
    if (stride == 0) return;
    HIPCHECK(hipMemcpyAsync(host + sizeof(int), feat_buf_, feat_bytes() - sizeof(int), hipMemcpyDeviceToHost, st_));
    HIPCHECK(hipStreamSynchronize(st_));
}

void Forward::import_feat(const uint8_t* host) {
    int stride = 0;
    std::memcpy(&stride, host, sizeof(int));
    if (stride == 0) return;
    last_feat_stride_ = stride;
    HIPCHECK(hipMemcpyAsync(feat_buf_, host + sizeof(int), feat_bytes() - sizeof(int), hipMemcpyHostToDevice, st_));
    HIPCHECK(hipStreamSynchronize(st_));
}

namespace {

struct SlotRowMove {
    int64_t from;
    int64_t to;
    int64_t rows;
    size_t kvd;
    size_t row8;
};

void shift_slot_rows(uint8_t* k8, _Float16* k, _Float16* v, const SlotRowMove& mv) {
    const int64_t step = mv.from - mv.to;
    for (int64_t r = 0; r < mv.rows; r += step) {
        const size_t n = (size_t)std::min(step, mv.rows - r);
        if (k8) {
            HIPCHECK(hipMemcpy(k8 + (size_t)(mv.to + r) * mv.row8, k8 + (size_t)(mv.from + r) * mv.row8, n * mv.row8,
                               hipMemcpyDeviceToDevice));
            continue;
        }
        for (_Float16* plane : {k, v})
            HIPCHECK(hipMemcpy(plane + (size_t)(mv.to + r) * mv.kvd, plane + (size_t)(mv.from + r) * mv.kvd,
                               n * mv.kvd * sizeof(_Float16), hipMemcpyDeviceToDevice));
    }
}

}  // namespace

// Ascending chunks no longer than the distance, so that a chunk never overlaps its own source
void Forward::move_rows(int64_t from, int64_t to, int64_t rows) {
    if (to < 0 || to >= from || from + rows > max_ctx_) throw std::logic_error("inkling::Forward: bad row move");
    HIPCHECK(hipDeviceSynchronize());
    const SlotRowMove mv{from, to, rows, kv_cells(),
                         (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format())};
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    for (uint32_t slot = 0; slot < slots_.size(); slot++) {
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        if (h_.is_local(il)) continue;
        const Slot& s = slots_[slot];
        shift_slot_rows(s.K8, s.K, s.V, mv);
    }
    if (dspark_) dspark_->move_rows(from, to, rows, nullptr);
}

}  // namespace tona::gpu::inkling
