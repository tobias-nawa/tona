// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which conversation slots can be used right now. A slot whose storage is made at its first use (CUDA, HIP) can fail
// to get it when memory is short. Such a slot counts as not available: the scheduler sees fewer slots, so requests take
// turns on the others as with one slot, instead of ending in an error. The slots are tried again when the server is
// idle.
#pragma once

#include <cstdio>
#include <exception>
#include <stdexcept>

#include "core/backend.h"

namespace tona::server {

// No slot can take the request now, and one could not get its storage: the request waits for a free slot instead of
// failing, as when the server has fewer slots
struct SlotUnavailable : std::runtime_error {
    SlotUnavailable() : std::runtime_error("no slot has memory for another conversation") {}
};

class SlotAvailability {
public:
    // Slots of the backend that can be used
    int usable(int total) const {
        int n = total;
        for (int s = 0; s < total && s < backend::SMAX; ++s) n -= failed_[s] ? 1 : 0;
        return n;
    }
    bool failed(int s) const { return s >= 0 && s < backend::SMAX && failed_[s]; }

    // The server runs nothing: memory may be back, every slot is tried again
    void retry_all() {
        for (bool& f : failed_) f = false;
    }

    bool any_failed(int total) const { return usable(total) < total; }

    // Makes `s` the current slot of the backend. false: its storage could not be made, the slot is out until the next
    // retry_all(); the backend keeps its current slot.
    bool activate(backend::Backend& be, int s) {
        if (failed(s)) return false;
        if (be.slot_active(s)) {
            be.use_slot(s);
            return true;
        }
        try {
            be.use_slot(s);
        } catch (const std::exception& e) {
            failed_[s] = true;
            if (!warned_)
                std::fprintf(stderr,
                             "Slot %d: no memory for another conversation (%s); requests take turns on the others\n", s,
                             e.what());
            warned_ = true;
            return false;
        }
        warned_ = false;
        return true;
    }

private:
    bool failed_[backend::SMAX] = {};
    bool warned_ = false;  // one log line per run of failures
};

}  // namespace tona::server
