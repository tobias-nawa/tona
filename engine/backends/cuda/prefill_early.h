// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Early copy of the streamed experts of the next MoE layer during long prefill passes: two banks in the borrowed tail
// of the expert arena, one being filled for layer L+1 while layer L runs from the other.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tona::cuda {

// Experts per completion event; equals the batch the consumer runs, so a batch waits for its own copies only
constexpr int kEarlyGroup = 8;

struct EarlyBank {
    uint8_t* base[2] = {nullptr, nullptr};
    size_t cap = 0;     // experts one bank holds
    size_t stride = 0;  // bytes of one expert in a bank (same layout as the staging buffers)
    std::vector<cudaEvent_t> group_ev[2];
    cudaEvent_t free_ev[2] = {nullptr, nullptr};  // the consumer of the bank has finished reading it
    std::vector<int> slot_of[2];                  // expert -> bank slot of the copy in flight, -1 when not copied
    int layer[2] = {-1, -1};                      // layer whose experts the bank holds, -1 when empty
    long long copied = 0;                         // experts copied early / of those used, since the request began
    long long used = 0;
    bool enabled() const { return cap > 0; }
};

// Experts a pass of n_tok tokens leaves unrouted, in expectation, when each token picks n_used of n_expert at random.
// The early copy moves every expert the layer streams, so it is chosen when at most one of them is expected to be
// copied in vain: a pass that wide hits nearly all experts, a short prompt or a chat turn hits few and keeps the late
// copy, which moves only the hit ones. Real routing is skewed toward some experts, which leaves more unrouted, so the
// uniform figure is the optimistic one; the measured share of used experts is printed with the stage table.
inline double early_expected_unhit(int n_expert, int n_used, int n_tok) {
    return static_cast<double>(n_expert) * std::pow(1.0 - static_cast<double>(n_used) / n_expert, n_tok);
}

inline bool early_copy_worth_it(int n_expert, int n_used, int n_tok) {
    return n_tok > 0 && early_expected_unhit(n_expert, n_used, n_tok) <= 1.0;
}

}  // namespace tona::cuda
