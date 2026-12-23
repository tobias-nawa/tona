// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV cache of Ministral 3 on the HIP backend: the store of one layer's K and V after RoPE, and the export and
// import of the rows for saved states (F16 rows, or the int8 rows of models/kv_int8.h).
#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/models/ministral3/forward.h"
#include "backends/hip/models/ministral3/kernels.h"
#include "backends/hip/platform/hip_device.h"
#include "models/kv_int8.h"

namespace tona::gpu::ministral3 {

// RoPE on q and k of layer l and the store of k and v into its cache (F16 rows, or int8 rows through a second kernel)
void Forward::rope_and_store(uint32_t l, int n, int64_t pos, const int64_t* pos_dev) {
    RopeKvArgs ra{q_,
                  k_,
                  v_,
                  kc_[l],
                  vc_[l],
                  inv_freq_dev_,
                  (int)h_.n_head,
                  (int)h_.n_head_kv,
                  (int)h_.head_dim,
                  (int)h_.n_rot,
                  n,
                  pos,
                  (int64_t)h_.yarn_orig_ctx,
                  h_.attn_temp_scale,
                  pos_dev,
                  nullptr,
                  {}};
    ra.kv8 = kv8_layer(l);
    ra.kv8_fmt = kv_row_format();
    launch_rope_kv(ra, st_);
    if (kv8_) launch_kv8_write(ra, st_);
}

void Forward::export_kv(uint8_t* dst, int64_t n_pos) const {
    if (n_pos <= 0) return;
    HIPCHECK(hipStreamSynchronize(st_));
    if (kv8_) {  // one row of K, V and scales per position and layer
        const size_t row8 = (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
        for (uint32_t l = 0; l < h_.n_layer; ++l, dst += (size_t)n_pos * row8)
            HIPCHECK(hipMemcpy(dst, kv8_layer(l), (size_t)n_pos * row8, hipMemcpyDeviceToHost));
        return;
    }
    const size_t bytes = (size_t)n_pos * h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        HIPCHECK(hipMemcpy(dst, kc_[l], bytes, hipMemcpyDeviceToHost));
        HIPCHECK(hipMemcpy(dst + bytes, vc_[l], bytes, hipMemcpyDeviceToHost));
        dst += 2 * bytes;
    }
}

std::vector<size_t> Forward::kv_plane_bytes() const {
    if (kv8_) {
        const auto row8 = (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
        return std::vector<size_t>(h_.n_layer, row8);
    }
    return std::vector<size_t>(2 * (size_t)h_.n_layer, (size_t)h_.n_head_kv * h_.head_dim * sizeof(_Float16));
}

void Forward::export_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* dst) const {
    HIPCHECK(hipStreamSynchronize(st_));
    const size_t row = kv_plane_bytes().at(plane);
    const uint8_t* dev = kv8_ ? kv8_layer((uint32_t)plane)
                              : reinterpret_cast<const uint8_t*>(plane % 2 == 0 ? kc_[plane / 2] : vc_[plane / 2]);
    HIPCHECK(hipMemcpy(dst, dev + row0 * row, rows * row, hipMemcpyDeviceToHost));
}

void Forward::import_kv(const uint8_t* src, int64_t n_pos) {
    if (n_pos <= 0) return;
    HIPCHECK(hipStreamSynchronize(st_));
    if (kv8_) {
        const size_t row8 = (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
        for (uint32_t l = 0; l < h_.n_layer; ++l, src += (size_t)n_pos * row8)
            HIPCHECK(hipMemcpy(kv8_layer(l), src, (size_t)n_pos * row8, hipMemcpyHostToDevice));
        return;
    }
    const size_t bytes = (size_t)n_pos * h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        HIPCHECK(hipMemcpy(kc_[l], src, bytes, hipMemcpyHostToDevice));
        HIPCHECK(hipMemcpy(vc_[l], src + bytes, bytes, hipMemcpyHostToDevice));
        src += 2 * bytes;
    }
}

}  // namespace tona::gpu::ministral3
