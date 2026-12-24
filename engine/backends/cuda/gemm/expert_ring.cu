// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>

#include "backends/cuda/gemm/expert_ring.h"

namespace tona::cuda {

ExpertRing::~ExpertRing() {
    if (!slots_.empty()) (void)cudaStreamSynchronize(copy_.get());
    for (auto& s : slots_) {
        if (s.ready) cudaEventDestroy(s.ready);
        if (s.free_ev) cudaEventDestroy(s.free_ev);
    }
}

void ExpertRing::configure(int n_ring, int n_expert, const RingLayout& lay, uint8_t* mem, size_t bytes) {
    n_ring_ = mem ? std::max(0, n_ring) : 0;
    n_expert_ = n_expert;
    lay_ = lay;
    slots_.resize(static_cast<size_t>(n_ring_));
    cap_ = n_ring_ > 0 && lay.stride > 0 ? bytes / (static_cast<size_t>(n_ring_) * lay.stride) : 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
        Slot& s = slots_[i];
        s.buf = mem + i * cap_ * lay.stride;
        cuda_check(cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming), "ring ready");
        cuda_check(cudaEventCreateWithFlags(&s.free_ev, cudaEventDisableTiming), "ring free");
        s.idx.assign(static_cast<size_t>(n_expert_), -1);
    }
}

bool ExpertRing::begin(const std::vector<std::vector<int>>& lists, size_t total_steps) {
    if (!enabled()) return false;
    // Layers whose host set is larger than the buffers (the tail layers a prefill borrows are entirely on the host)
    // keep the on-demand copies; the buffers are sized for the 70th percentile, within the free VRAM
    std::vector<size_t> sizes;
    for (const auto& l : lists) sizes.push_back(l.size());
    std::sort(sizes.begin(), sizes.end());
    const size_t need = sizes.empty() ? 0 : sizes[sizes.size() * 7 / 10];
    if (need == 0) return false;
    if (std::min(need, cap_) < 8) return false;
    lists_ = lists;
    issued_ = 0;
    total_ = total_steps;
    for (auto& s : slots_) {
        s.used = false;
        s.step = ~size_t{0};
    }
    return true;
}

bool ExpertRing::resume(const std::vector<std::vector<int>>& lists, size_t total_steps, size_t from_step) {
    if (!begin(lists, total_steps)) return false;
    issued_ = from_step;
    return true;
}

void ExpertRing::sync() {
    if (!slots_.empty()) cuda_check(cudaStreamSynchronize(copy_.get()), "ring sync");
}

void ExpertRing::issue(size_t last_step, const std::function<const HostLayerExps&(size_t)>& he_of_layer,
                       size_t n_layer) {
    cudaStream_t cs = copy_.get();
    for (; issued_ <= last_step && issued_ < total_; ++issued_) {
        const size_t layer = issued_ % n_layer;
        Slot& s = slots_[issued_ % static_cast<size_t>(n_ring_)];
        if (s.used) cuda_check(cudaStreamWaitEvent(cs, s.free_ev, 0), "ring wait free");
        std::fill(s.idx.begin(), s.idx.end(), static_cast<int16_t>(-1));
        const HostLayerExps& h = he_of_layer(layer);
        const auto& list = lists_[layer];
        uint8_t* base = s.buf;
        for (size_t i = 0; i < list.size() && list.size() <= cap_; ++i) {
            const int64_t e = list[i];
            uint8_t* dst = base + i * lay_.stride;
            cuda_check(cudaMemcpyAsync(dst, h.gate + e * h.gate_eb, h.gate_eb, cudaMemcpyHostToDevice, cs), "ring g");
            cuda_check(cudaMemcpyAsync(dst + lay_.up_off, h.up + e * h.up_eb, h.up_eb, cudaMemcpyHostToDevice, cs),
                       "ring u");
            cuda_check(
                cudaMemcpyAsync(dst + lay_.down_off, h.down + e * h.down_eb, h.down_eb, cudaMemcpyHostToDevice, cs),
                "ring d");
            s.idx[static_cast<size_t>(e)] = static_cast<int16_t>(i);
        }
        cuda_check(cudaEventRecord(s.ready, cs), "ring ready rec");
        s.step = issued_;
        s.used = true;
    }
}

const uint8_t* ExpertRing::buffer(size_t step) const {
    if (!enabled()) return nullptr;
    const Slot& s = slots_[step % static_cast<size_t>(n_ring_)];
    return s.step == step ? s.buf : nullptr;
}

void ExpertRing::wait_ready(size_t step, cudaStream_t st) {
    cuda_check(cudaStreamWaitEvent(st, slots_[step % static_cast<size_t>(n_ring_)].ready, 0), "ring wait ready");
}

void ExpertRing::release(size_t step, cudaStream_t st) {
    cuda_check(cudaEventRecord(slots_[step % static_cast<size_t>(n_ring_)].free_ev, st), "ring free rec");
}

void ExpertRing::end() {
    if (slots_.empty()) return;
    (void)cudaStreamSynchronize(copy_.get());
    lists_.clear();
}

}  // namespace tona::cuda
