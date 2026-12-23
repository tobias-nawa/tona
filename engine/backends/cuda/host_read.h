// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The rate at which this card reads mapped host memory (the path of an expert that waits in host RAM), measured once.
#pragma once

namespace tona::cuda {

// Bytes per second a kernel reads from pinned, mapped host memory; 0 when it could not be measured. The first call
// measures (a few tens of milliseconds), later calls return the same figure.
double host_read_bytes_per_s();

}  // namespace tona::cuda
