// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Reads of routed experts by the card, per weight layer: how many picks hit an expert that sits in VRAM and how many
// one that the card reads from pinned host RAM, and the bytes that cross the link. The router kernel counts every pick
// on the device (one atomic add, no host synchronization); the table is read only when stats() is asked for. Passes
// over a chunk read each expert of a layer once per pass, so their bytes are counted from the host's per-expert row
// counts (exact); decode and verify passes read the experts per pick, so their bytes are picks times the bytes of an
// expert (a verify pass that repeats an expert reads it once, so this is an upper bound there).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/hip/runtime/inkling/weights.h"

namespace tona::gpu::inkling {

struct ReadTotals {
    int64_t picks_vram = 0, picks_host = 0;  // (token, expert) pairs by where the expert lives
    double host_bytes = 0;                   // bytes the card read from host RAM
    int64_t wide_passes = 0;                 // MoE visits of passes over a chunk of tokens
    int64_t wide_host_experts = 0;           // distinct host experts those visits read
};

class ReadCounts {
public:
    ReadCounts() = default;
    ReadCounts(const ReadCounts&) = delete;
    ReadCounts& operator=(const ReadCounts&) = delete;
    ~ReadCounts();

    // Allocates the device table and takes the residency of every expert from the weights
    void init(const std::vector<DevLayer>& layers, int experts);
    // Counter row of a weight layer; nullptr before init
    uint32_t* row(int layer) const {
        return dev_ && layer >= 0 && layer < (int)layer_.size() ? dev_ + (int64_t)layer * experts_ : nullptr;
    }
    // A pass over a chunk: off[e + 1] - off[e] rows of expert e (the prefix offsets the host already has)
    void note_wide(int layer, const int32_t* off);
    // The table read back and added to the totals of the host
    ReadTotals totals();

private:
    struct Layer {
        std::vector<uint8_t> host;  // 1: the expert is read from host RAM
        size_t pick_bytes = 0;      // gate_up plus down bytes of one expert
    };
    uint32_t* dev_ = nullptr;
    int experts_ = 0;
    std::vector<Layer> layer_;
    std::vector<uint32_t> last_;  // the table at the previous read (counters are 32 bit, the totals 64 bit)
    ReadTotals sum_;
    double wide_picks_bytes_ = 0, wide_exact_bytes_ = 0;  // wide visits: bytes per pick, bytes per distinct expert
    int64_t carry_vram_ = 0, carry_host_ = 0;
    double carry_picked_bytes_ = 0;
};

}  // namespace tona::gpu::inkling
