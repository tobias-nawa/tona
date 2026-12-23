// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The two rates the planner prices a missing expert with, measured once on this card: how fast its memory moves bytes,
// and how fast it takes bytes from pinned host memory over the PCIe link.
#pragma once

namespace tona::gpu::inkling {

struct CardRates {
    double device_bytes_per_s = 0;  // device memory traffic of a copy inside the card (bytes read plus bytes written)
    double host_bytes_per_s = 0;    // pinned host memory to the card
    bool known() const { return device_bytes_per_s > 0 && host_bytes_per_s > 0; }
};

// The first call measures (a few tens of milliseconds) and logs the figures; later calls return the same ones. A rate
// that could not be measured is 0.
const CardRates& card_rates();

}  // namespace tona::gpu::inkling
