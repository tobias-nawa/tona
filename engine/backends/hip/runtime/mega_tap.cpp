// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host side of the per-layer tap (gpu/mega_tap.h): after a pass, the tapped residuals go to the file.
#include "backends/hip/runtime/mega_tap.h"

#include "backends/hip/runtime/mega_util.h"

namespace tona::gpu {

void MegaTap::dump(int nb, int64_t pos) {
    const int32_t hd[4] = {(int32_t)bufs.size(), d, nb, (int32_t)pos};
    std::fwrite(hd, sizeof hd, 1, fp);
    std::vector<float> h((size_t)nb * (size_t)d);
    for (const float* b : bufs) {
        HIPCHECK(hipMemcpy(h.data(), b, h.size() * sizeof(float), hipMemcpyDeviceToHost));
        std::fwrite(h.data(), sizeof(float), h.size(), fp);
    }
    std::fflush(fp);
}

void MegaTap::prefill_layer(int layer, int n_layer, int64_t pos0, int n, const float* dev, void* stream) {
    if (!rows) rows = std::make_unique<backend::PrefillTapRows>(n_layer, d);
    std::vector<float> h((size_t)n * (size_t)d);
    HIPCHECK(hipMemcpyAsync(h.data(), dev, h.size() * sizeof(float), hipMemcpyDeviceToHost, (hipStream_t)stream));
    HIPCHECK(hipStreamSynchronize((hipStream_t)stream));
    rows->add(layer, pos0, n, h.data());
}

void MegaTap::prefill_done() const {
    if (rows) rows->write(fp);
}

}  // namespace tona::gpu
