// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Test hook of the Ministral 3 decode pass: copies of the residual between the parts of a layer (set_residual_tap).
#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/models/ministral3/forward.h"
#include "backends/hip/platform/hip_device.h"

namespace tona::gpu::ministral3 {

std::vector<float> Forward::copy_x() const {
    std::vector<float> x(h_.d);
    HIPCHECK(hipStreamSynchronize(st_));
    HIPCHECK(hipMemcpy(x.data(), x_, (size_t)h_.d * sizeof(float), hipMemcpyDeviceToHost));
    return x;
}

// x_ holds the residual before the down projection of the layer, which sits in xn_ and is added by the next kernel
void Forward::tap_residual() {
    std::vector<float> x(h_.d), dn(h_.d);
    HIPCHECK(hipStreamSynchronize(st_));
    HIPCHECK(hipMemcpy(x.data(), x_, (size_t)h_.d * sizeof(float), hipMemcpyDeviceToHost));
    HIPCHECK(hipMemcpy(dn.data(), xn_, (size_t)h_.d * sizeof(float), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < h_.d; i++) x[i] += dn[i];
    tap_->push_back(std::move(x));
}

}  // namespace tona::gpu::ministral3
