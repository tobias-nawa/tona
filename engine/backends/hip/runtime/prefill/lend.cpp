// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The slots of the last layers for the image encoder between two passes. A prefill borrows the same slots (PrefillRun::
// borrow_slots) and gives them back with pf_return_loans, which reloads the pinned experts; the encoder takes them for
// one image the same way. Safety rules are those of Backend::lend_scratch: engine thread, no pass, no prefill.
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

#include "backends/hip/runtime/mega.h"
#include "base/env.h"

namespace tona::gpu {

void* Mega::lend_scratch(size_t bytes) {
    const uint32_t L = h_.n_layer;
    // The loop below takes the smallest k whose tail slots hold the request. The image encoder stays within the share
    // the prefill's own pool is planned for (pf_loan_layers()). A larger request (the page reader's) may take every
    // layer with slots: no chat runs while the loan is out (the engine refuses card calls while one runs or waits and
    // takes the loan back before it admits one), and the lent slots only hold experts that reload after it.
    const uint32_t kmax = bytes > pf_loan_cap() ? L : pf_loan_layers();
    if (!slots_base_ || bytes == 0 || L == 0) return nullptr;
    uint32_t k = 1;
    while (k <= kmax && slots_total_ - slot_off_[L - k] < bytes) k++;
    if (k > kmax) return nullptr;
    uint8_t* arena = slots_base_ + slot_off_[L - k];
    return loan_.lend(bytes, arena, slots_total_ - slot_off_[L - k], [&] {
        if (!pf_loans_.empty()) pf_return_loans();  // left by a prefill that stopped on an error
        prefetch_drain();                           // copies into the slots are done
        if (hipDeviceSynchronize() != hipSuccess) throw std::runtime_error("gpu::Mega: wait before lending failed");
        for (uint32_t l = L - k; l < L; l++) {
            LayerCache& LC = cache_[l];
            pf_loans_.push_back({l, std::move(LC)});
            const LayerCache& sv = pf_loans_.back().saved;
            LC = LayerCache{};
            LC.slots = sv.slots, LC.slot_bytes = sv.slot_bytes, LC.off_up = sv.off_up, LC.off_down = sv.off_down;
        }
        slot_map_dirty_ = true;
        if (env::text("TONA_VRAM_LOG"))
            std::fprintf(stderr, "Image encoder: %.0f MB lent from the slots of the last %u layers\n", bytes / 1e6, k);
    });
}

size_t Mega::lend_capacity() const { return !slots_base_ || h_.n_layer == 0 ? 0 : slots_total_ - slot_off_[0]; }

void Mega::return_scratch() {
    pf_return_loans();
    loan_.give_back();
}

}  // namespace tona::gpu
