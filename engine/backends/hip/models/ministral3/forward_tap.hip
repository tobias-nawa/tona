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

void Forward::tap_vec(const float* p, int n, std::vector<std::vector<float>>& dst) const {
    std::vector<float> v((size_t)n);
    HIPCHECK(hipStreamSynchronize(st_));
    HIPCHECK(hipMemcpy(v.data(), p, (size_t)n * sizeof(float), hipMemcpyDeviceToHost));
    dst.push_back(std::move(v));
}

void Forward::tap_at(TapStage stage, int n) {
    if (!tap_) return;
    if (stage == TapStage::Mid) tap_mid_.emplace_back(copy_x());
    if (stage == TapStage::GateUp) tap_vec(g_, n, tap_gate_), tap_vec(u_, n, tap_up_);
    if (stage == TapStage::Down) tap_vec(xn_, n, tap_down_), tap_residual();
}

void Forward::tap_wide(bool layer_end, int n) {
    if (!tap_) return;
    const size_t count = (size_t)n * h_.d;
    std::vector<float> x(count), pending(count);
    HIPCHECK(hipStreamSynchronize(st_));
    HIPCHECK(hipMemcpy(x.data(), x_, count * sizeof(float), hipMemcpyDeviceToHost));
    if (layer_end) {
        HIPCHECK(hipMemcpy(pending.data(), xn_, count * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; i++) x[i] += pending[i];
    }
    (layer_end ? *tap_ : tap_mid_).push_back(std::move(x));
}

void Forward::fault_fp8_row(uint32_t l, int n, int row_len) {
    // Without FP8 (RDNA3 and older) the row buffers do not exist: nothing to fault
    if (!fp8_on_ || fp8_fault_.layer != (int)l || fp8_fault_.row >= n) return;
    HIPCHECK(hipStreamSynchronize(st_));
    if (fp8_fault_.skip) {
        HIPCHECK(hipMemset(x8_ + (size_t)fp8_fault_.row * row_len, 0, (size_t)row_len));
        return;
    }
    float sc = 0;
    HIPCHECK(hipMemcpy(&sc, sx_ + fp8_fault_.row, sizeof(float), hipMemcpyDeviceToHost));
    sc *= fp8_fault_.scale;
    HIPCHECK(hipMemcpy(sx_ + fp8_fault_.row, &sc, sizeof(float), hipMemcpyHostToDevice));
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
