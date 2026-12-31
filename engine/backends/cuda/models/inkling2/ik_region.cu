// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations in the global KV caches of Inkling on CUDA (core/memory/kv_regions.h): the rows of each
// conversation in the caches of the target and of the drafter, moving a run of rows down, and the live state to and
// from host memory when the other conversation takes the device buffers.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/models/inkling2/ik_draft.h"
#include "backends/cuda/models/inkling2/ik_impl.h"
#include "models/kv_int8.h"

namespace tona::cuda {

void IkForward::set_region(int64_t row0, int64_t rows) {
    if (row0 < 0 || rows < 0 || row0 + rows > p_->kv_rows)
        throw std::logic_error("IkForward: region outside the cache");
    p_->row0 = row0, p_->region_rows = rows;
}

size_t IkForward::feat_bytes() const {
    return sizeof(int) + (size_t)p_->feat_rows * p_->feat_taps.size() * p_->h.d * sizeof(float);
}

// The copies go through the stream of the passes (a plain cudaMemcpy runs in the legacy default stream, which does not
// wait for a non-blocking stream) and finish before the call returns, so the host buffer outlives them
void IkForward::export_feat(uint8_t* host) const {
    std::memcpy(host, &p_->feat_rows, sizeof(int));
    if (feat_bytes() == sizeof(int)) return;
    cuda_check(cudaMemcpyAsync(host + sizeof(int), p_->feat_buf.raw(), feat_bytes() - sizeof(int),
                               cudaMemcpyDeviceToHost, p_->st),
               "feat export");
    cuda_check(cudaStreamSynchronize(p_->st), "feat export");
}

void IkForward::import_feat(const uint8_t* host) {
    std::memcpy(&p_->feat_rows, host, sizeof(int));
    if (feat_bytes() == sizeof(int)) return;
    cuda_check(cudaMemcpyAsync(p_->feat_buf.raw(), host + sizeof(int), feat_bytes() - sizeof(int),
                               cudaMemcpyHostToDevice, p_->st),
               "feat import");
    cuda_check(cudaStreamSynchronize(p_->st), "feat import");
}

// Two conversations run on two region starts; the narrow graphs of the second start are captured on its first pass,
// also after the seal (they hold device memory the plan reserves for one more set, see ik_make_plan). A third start
// replaces the graphs of the one that ran longer ago, so the memory stays bounded.
bool IkForward::Impl::graph_start_ok() {
    if (const auto it = std::find(graph_starts.begin(), graph_starts.end(), row0); it != graph_starts.end()) {
        std::rotate(it, it + 1, graph_starts.end());  // the newest start last, so front() ran longest ago
        return true;
    }
    if (!sealed && graph_starts.empty()) return graph_starts.push_back(row0), true;
    if (graph_starts.size() >= 2) {
        const int64_t gone = graph_starts.front();
        for (auto it = graph_narrow.begin(); it != graph_narrow.end();)
            it = (it->first >> 16) == gone ? graph_narrow.erase(it) : std::next(it);
        for (auto it = graph_wide.begin(); it != graph_wide.end();)
            it = (it->first >> 16) == gone ? graph_wide.erase(it) : std::next(it);
        graph_starts.erase(graph_starts.begin());
    }
    return graph_starts.push_back(row0), true;
}

int64_t IkForward::region_rows() const { return p_->region_rows; }

// Rows [from, from + rows) of every global cache down to `to` (to < from): chunks no longer than the distance, so that
// a chunk never overlaps its own source
void IkForward::move_rows(int64_t from, int64_t to, int64_t rows) {
    if (to < 0 || to >= from || from + rows > p_->kv_rows) throw std::logic_error("IkForward: bad row move");
    cuda_check(cudaStreamSynchronize(p_->st), "move rows");
    const size_t kv = (size_t)p_->h.n_head_kv * p_->h.head_dim;
    const size_t row8 =
        (size_t)kv8::row_bytes((int)p_->h.n_head_kv, (int)p_->h.head_dim, kv8::row_format_of(p_->kv_fmt));
    const int64_t step = from - to;
    auto move = [&](uint8_t* base, size_t row) {
        for (int64_t r = 0; r < rows; r += step) {
            const size_t n = (size_t)std::min(step, rows - r);
            cuda_check(cudaMemcpy(base + (size_t)(to + r) * row, base + (size_t)(from + r) * row, n * row,
                                  cudaMemcpyDeviceToDevice),
                       "move rows");
        }
    };
    for (IkSlot* s : p_->global_slots()) {
        if (p_->kv_int8)
            move(s->kv8.as<uint8_t>(), row8);
        else
            move(s->kc.as<uint8_t>(), kv * 2), move(s->vc.as<uint8_t>(), kv * 2);
    }
}

// The live state (the histories and the rings of the local layers) to and from host memory, buffer by buffer
void IkForward::export_live(uint8_t* host) const {
    cuda_check(cudaStreamSynchronize(p_->st), "export live");
    for (const DevBuf* b : p_->state_bufs()) {
        cuda_check(cudaMemcpy(host, b->raw(), b->bytes(), cudaMemcpyDeviceToHost), "export live");
        host += b->bytes();
    }
}

void IkForward::import_live(const uint8_t* host) {
    cuda_check(cudaStreamSynchronize(p_->st), "import live");
    for (DevBuf* b : p_->state_bufs()) {
        cuda_check(cudaMemcpy(b->raw(), host, b->bytes(), cudaMemcpyHostToDevice), "import live");
        host += b->bytes();
    }
}

void IkDrafter::move_rows(int64_t from, int64_t to, int64_t rows, cudaStream_t st) {
    cuda_check(cudaStreamSynchronize(st), "dspark move rows");
    const size_t row = (size_t)nkv_ * kIkDraftHd * sizeof(__half);
    const int64_t step = from - to;
    for (const Layer& L : layers_) {
        if (L.ring > 0) continue;
        for (uint8_t* base : {L.kc.as<uint8_t>(), L.vc.as<uint8_t>()})
            for (int64_t r = 0; r < rows; r += step) {
                const size_t n = (size_t)std::min(step, rows - r);
                cuda_check(cudaMemcpy(base + (size_t)(to + r) * row, base + (size_t)(from + r) * row, n * row,
                                      cudaMemcpyDeviceToDevice),
                           "dspark move rows");
            }
    }
}

void IkDrafter::export_live(uint8_t* host, cudaStream_t st) const {
    cuda_check(cudaStreamSynchronize(st), "dspark export live");
    auto cp = [&](const DevBuf& b) {
        cuda_check(cudaMemcpy(host, b.raw(), b.bytes(), cudaMemcpyDeviceToHost), "dspark export live");
        host += b.bytes();
    };
    cp(f_rnn_);
    for (const Layer& L : layers_)
        if (L.ring > 0) cp(L.kc), cp(L.vc);
}

void IkDrafter::import_live(const uint8_t* host, cudaStream_t st) {
    cuda_check(cudaStreamSynchronize(st), "dspark import live");
    auto cp = [&](DevBuf& b) {
        cuda_check(cudaMemcpy(b.raw(), host, b.bytes(), cudaMemcpyHostToDevice), "dspark import live");
        host += b.bytes();
    };
    cp(f_rnn_);
    for (Layer& L : layers_)
        if (L.ring > 0) cp(L.kc), cp(L.vc);
}

}  // namespace tona::cuda
