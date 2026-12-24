// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cold KV cells of a QSA layer in a device scratch for the length of the layer's pass over a sweep. Without it the
// sparse prefill attention reads the cells every token selects from pinned host memory over PCIe, once per token; with
// it the layer's cold range crosses the link once per sweep and the kernels read the card (kv_cold_stage.h has the
// rules: the ranges, and that the host buffer is whole again before any hand-over, stash, decode or the end of a
// sweep).
#include <cstdio>

#include "backends/cuda/models/qwen4exp/q4_prefill.h"

namespace tona::cuda {

namespace {

// The copies of the ranges of one layer, as ColdStager asks for them
struct StageDev {
    Q4SeqState& seq;
    uint32_t layer;
    int64_t hot;
    size_t k_one, v_one;
    uint8_t* stage_k;
    uint8_t* stage_v;
    cudaStream_t st;

    void copy(const ColdRange& r, bool in) {
        const auto one = [&](uint8_t* dev, uint8_t* host, size_t cell) {
            if (dev == nullptr || host == nullptr || cell == 0) return;
            const size_t off = static_cast<size_t>(r.lo - hot) * cell;
            const size_t bytes = static_cast<size_t>(r.cells()) * cell;
            cuda_check(in ? cudaMemcpyAsync(dev + off, host + off, bytes, cudaMemcpyHostToDevice, st)
                          : cudaMemcpyAsync(host + off, dev + off, bytes, cudaMemcpyDeviceToHost, st),
                       in ? "q4 pf stage cold in" : "q4 pf stage cold out");
        };
        one(stage_k, seq.kv_k_cold[layer].as<uint8_t>(), k_one);
        one(stage_v, seq.kv_v_cold.empty() ? nullptr : seq.kv_v_cold[layer].as<uint8_t>(), v_one);
    }
    void copy_in(const ColdRange& r) { copy(r, true); }
    void copy_out(const ColdRange& r) { copy(r, false); }
    void sync() { cuda_check(cudaStreamSynchronize(st), "q4 pf stage sync"); }
};

}  // namespace

void Q4PrefillEngine::stage_begin(Q4SeqState& seq, uint32_t qsa_idx, cudaStream_t st) {
    stage_active_ = false;
    if (ring_plan_.stage_cells <= 0 || seq.kv_k_cold.empty()) return;
    stager_.configure(seq.kv_hot, ring_plan_.stage_cells);
    StageDev dev{seq, qsa_idx, seq.kv_hot, ring_plan_.stage_k_one, ring_plan_.stage_v_one, m_.stage_k, m_.stage_v, st};
    const ColdStageStep s = stager_.begin_layer(dev, sw_.base_pos, sw_.span);
    if (s.staged) {
        stage_active_ = true;
    } else if (s.shortfall > 0 && !stage_short_logged_) {
        stage_short_logged_ = true;
        std::fprintf(stderr,
                     "CUDA qwen4exp: cold KV staging for the prefill: the scratch holds %lld cells, this prompt needs "
                     "%lld more; "
                     "those sweeps read the cold cells over PCIe\n",
                     static_cast<long long>(ring_plan_.stage_cells), static_cast<long long>(s.shortfall));
    }
}

void Q4PrefillEngine::stage_end(Q4SeqState& seq, uint32_t qsa_idx, cudaStream_t st) {
    if (!stage_active_) return;
    StageDev dev{seq, qsa_idx, seq.kv_hot, ring_plan_.stage_k_one, ring_plan_.stage_v_one, m_.stage_k, m_.stage_v, st};
    stager_.end_layer(dev);
    stage_active_ = false;
}

void Q4PrefillEngine::stage_barrier(cudaStream_t st) {
    struct Sync {
        cudaStream_t st;
        void copy_in(const ColdRange&) {}
        void copy_out(const ColdRange&) {}
        void sync() { cuda_check(cudaStreamSynchronize(st), "q4 pf stage barrier"); }
    } dev{st};
    stager_.barrier(dev);
}

void Q4PrefillEngine::log_stage_choice() const {
    if (ring_plan_.stage_cells <= 0) return;
    const double mib = static_cast<double>(static_cast<size_t>(ring_plan_.stage_cells) *
                                           (ring_plan_.stage_k_one + ring_plan_.stage_v_one)) /
                       1048576.0;
    std::fprintf(
        stderr,
        "CUDA qwen4exp: cold KV staging for the prefill: %.0f MiB scratch for %lld cells (in the prefill pool)\n", mib,
        static_cast<long long>(ring_plan_.stage_cells));
}

}  // namespace tona::cuda
