// The memory bandwidth of the GPU as a short measurement: a copy of two buffers of 128 MB, read plus write bytes over
// the time, median of 5. The physical prior of the cache-scan time of the draft planning is bytes over this number.
#pragma once

#include "backends/metal/device.h"

namespace tona::metal {

double copy_bandwidth_gbs(Device& dev);

}  // namespace tona::metal
