// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The rate at which this card reads mapped host memory (the path of an expert that waits in host RAM), measured once.
#pragma once

namespace tona::cuda {

// Bytes per second a kernel reads from pinned, mapped host memory; 0 when it could not be measured. The first call
// measures (a few tens of milliseconds), later calls return the same figure.
double host_read_bytes_per_s();

// Bytes per second a copy of pinned host memory to the card reaches (the path of the host-expert ring); measured once;
// 0 when it could not be measured.
double host_copy_bytes_per_s();

}  // namespace tona::cuda
