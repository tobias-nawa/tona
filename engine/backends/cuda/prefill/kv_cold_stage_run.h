// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device side of the cold KV staging (kv_cold_stage.h) for the prefill engines of the CUDA models: the scratch
// pointers, the copies of the ranges between the pinned host buffers of a layer and the scratch, and the binding of the
// scratch into the argument structs of the attention kernels in place of the host pointers (same indexing, cell - hot).
// The State is a sequence state with kv_k_cold, kv_v_cold (a PinnedBuf per layer) and kv_hot (kv_cold.h).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/prefill/kv_cold_stage.h"

namespace tona::cuda {

struct ColdStageSpec {
    int64_t cells = 0;            // cold cells of one layer the scratch holds; 0: no staging
    size_t k_one = 0, v_one = 0;  // bytes of one cell of one layer in the K and the V tensor
    const char* who = "";         // for the log lines
    // Bytes of one cell per attention layer where the layers differ (k_one, v_one are then the largest: the scratch)
    std::vector<size_t> k_cells, v_cells;
    size_t k_at(uint32_t layer) const { return k_cells.empty() ? k_one : k_cells[layer]; }
    size_t v_at(uint32_t layer) const { return v_cells.empty() ? v_one : v_cells[layer]; }
    size_t k_bytes() const { return static_cast<size_t>(cells) * k_one; }
    size_t v_bytes() const { return static_cast<size_t>(cells) * v_one; }
    size_t bytes() const { return k_bytes() + v_bytes(); }
};

class ColdStageRun {
public:
    void set(const ColdStageSpec& s) { spec_ = s; }
    const ColdStageSpec& spec() const { return spec_; }
    bool configured() const { return spec_.cells > 0; }
    void place(uint8_t* k, uint8_t* v) { k_ = k, v_ = v; }  // where the workspace put the scratch (inside the pool)
    void drop() { spec_.cells = 0; }                        // the loan did not take it: off
    bool active() const { return active_; }

    // Layer `layer` runs over positions [base_pos, base_pos + span): the cold cells before base_pos go to the scratch
    template <class State>
    bool begin(State& seq, uint32_t layer, int64_t base_pos, int64_t span, cudaStream_t st) {
        active_ = false;
        if (!configured() || seq.kv_k_cold.empty()) return false;
        stager_.configure(seq.kv_hot, spec_.cells);
        Copies<State> dev{seq, layer, seq.kv_hot, spec_, k_, v_, st};
        const ColdStageStep s = stager_.begin_layer(dev, base_pos, span);
        if (s.staged) return active_ = true;
        if (s.shortfall > 0 && !short_logged_) {
            short_logged_ = true;
            std::fprintf(stderr,
                         "CUDA %s: cold KV staging for the prefill: the scratch holds %lld cells, this prompt needs "
                         "%lld more; those layers read the cold cells over PCIe\n",
                         spec_.who, static_cast<long long>(spec_.cells), static_cast<long long>(s.shortfall));
        }
        return false;
    }

    // The layer is done: the cells it wrote are queued back to the host buffer
    template <class State>
    void end(State& seq, uint32_t layer, cudaStream_t st) {
        if (!active_) return;
        Copies<State> dev{seq, layer, seq.kv_hot, spec_, k_, v_, st};
        stager_.end_layer(dev);
        active_ = false;
    }

    // Completes the copies back: before the position moves on, and before any hand-over, stash or decode
    void barrier(cudaStream_t st) {
        Sync dev{st};
        stager_.barrier(dev);
    }
    // A prefill starts: whatever an aborted one left in a layer is void (its position never moved on)
    void reset(cudaStream_t st) {
        if (stager_.dirty() || stager_.in_layer()) {
            Sync dev{st};
            dev.sync();
        }
        stager_ = ColdStager{};
        active_ = false;
    }
    void require_clean(const char* where) const { stager_.require_clean(where); }

    // The scratch in place of the host pointers of the kernel arguments (after bind_kv_cold)
    template <class... A>
    void bind_args(A&... args) const {
        if (!active_) return;
        ((args.kv_k_cold = reinterpret_cast<__half*>(k_), args.kv_v_cold = reinterpret_cast<__half*>(v_)), ...);
    }

    void log_choice() const {
        if (!configured()) return;
        std::fprintf(
            stderr, "CUDA %s: cold KV staging for the prefill: %.0f MiB scratch for %lld cells (in the prefill pool)\n",
            spec_.who, static_cast<double>(spec_.bytes()) / 1048576.0, static_cast<long long>(spec_.cells));
    }

private:
    template <class State>
    struct Copies {
        State& seq;
        uint32_t layer;
        int64_t hot;
        const ColdStageSpec& spec;
        uint8_t* k;
        uint8_t* v;
        cudaStream_t st;

        void copy(const ColdRange& r, bool in) {
            const auto one = [&](uint8_t* dev, uint8_t* host, size_t cell) {
                if (dev == nullptr || host == nullptr || cell == 0) return;
                const size_t off = static_cast<size_t>(r.lo - hot) * cell;
                const size_t bytes = static_cast<size_t>(r.cells()) * cell;
                cuda_check(in ? cudaMemcpyAsync(dev + off, host + off, bytes, cudaMemcpyHostToDevice, st)
                              : cudaMemcpyAsync(host + off, dev + off, bytes, cudaMemcpyDeviceToHost, st),
                           in ? "pf stage cold in" : "pf stage cold out");
            };
            one(k, seq.kv_k_cold[layer].template as<uint8_t>(), spec.k_at(layer));
            one(v, seq.kv_v_cold.empty() ? nullptr : seq.kv_v_cold[layer].template as<uint8_t>(), spec.v_at(layer));
        }
        void copy_in(const ColdRange& r) { copy(r, true); }
        void copy_out(const ColdRange& r) { copy(r, false); }
        void sync() { cuda_check(cudaStreamSynchronize(st), "pf stage sync"); }
    };

    struct Sync {
        cudaStream_t st;
        void copy_in(const ColdRange&) {}
        void copy_out(const ColdRange&) {}
        void sync() { cuda_check(cudaStreamSynchronize(st), "pf stage barrier"); }
    };

    ColdStageSpec spec_;
    ColdStager stager_;
    uint8_t* k_ = nullptr;
    uint8_t* v_ = nullptr;
    bool active_ = false;
    bool short_logged_ = false;
};

}  // namespace tona::cuda
