// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV cache of Ministral 3 on the CUDA backend: the store of one layer's K and V after RoPE, the F16 view of an int8
// layer for the tensor-core prefill, and the export and import of the rows for saved states (F16 rows, or the int8
// rows of models/kv_int8.h).
#include "backends/cuda/models/ministral3/forward.h"
#include "backends/cuda/models/ministral3/kernels.h"
#include "models/kv_int8.h"

namespace tona::cuda::ministral3 {

// RoPE on q and k of layer l and the store of k and v into its cache (F16 rows, or int8 rows through a second kernel)
void Forward::rope_and_store(uint32_t l, int n, int64_t pos, const int64_t* pos_dev) {
    RopeKvArgs ra{q_.as<float>(),
                  k_.as<float>(),
                  v_.as<float>(),
                  kc_[l],
                  vc_[l],
                  inv_freq_dev_.as<double>(),
                  pos_dev,
                  static_cast<int>(h_.n_head),
                  static_cast<int>(h_.n_head_kv),
                  static_cast<int>(h_.head_dim),
                  static_cast<int>(h_.n_rot),
                  n,
                  pos,
                  static_cast<int64_t>(h_.yarn_orig_ctx),
                  h_.attn_temp_scale};
    ra.kv8 = kv8_ ? kv8_layer(l) : nullptr;
    ra.kv8_fmt = kv_row_format();
    launch_rope_kv(ra, st_);
    if (kv8_) launch_kv8_write(ra, st_);
}

// K and V tensors the prefill attention reads for layer l over the cells [0, n_cells): the F16 cache itself, or the
// int8 layer dequantized into the scratch (the prefill kernel reads F16 tiles)
void Forward::prefill_kv(uint32_t l, int64_t n_cells, const __half*& k, const __half*& v) {
    if (!kv8_) {
        k = kc_[l], v = vc_[l];
        return;
    }
    __half* sk = kv_scratch_.as<__half>();
    __half* sv = sk + static_cast<size_t>(max_ctx_) * h_.n_head_kv * h_.head_dim;
    launch_kv8_to_f16(
        {kv8_layer(l), n_cells, static_cast<int>(h_.n_head_kv), static_cast<int>(h_.head_dim), kv_row_format()}, sk, sv,
        st_);
    k = sk, v = sv;
}

void Forward::export_kv(uint8_t* dst, int64_t n_pos) const {
    if (kv8_) {
        const size_t bytes =
            static_cast<size_t>(n_pos) *
            tona::kv8::row_bytes(static_cast<int>(h_.n_head_kv), static_cast<int>(h_.head_dim), kv_row_format());
        for (uint32_t l = 0; l < h_.n_layer; ++l)
            cuda_check(cudaMemcpyAsync(dst + l * bytes, kv8_layer(l), bytes, cudaMemcpyDeviceToHost, st_),
                       "export kv8");
        cuda_check(cudaStreamSynchronize(st_), "export kv sync");
        return;
    }
    const size_t bytes = static_cast<size_t>(n_pos) * h_.n_head_kv * h_.head_dim * sizeof(__half);
    size_t off = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        cuda_check(cudaMemcpyAsync(dst + off, kc_[l], bytes, cudaMemcpyDeviceToHost, st_), "export k");
        off += bytes;
        cuda_check(cudaMemcpyAsync(dst + off, vc_[l], bytes, cudaMemcpyDeviceToHost, st_), "export v");
        off += bytes;
    }
    cuda_check(cudaStreamSynchronize(st_), "export kv sync");
}

void Forward::import_kv(const uint8_t* src, int64_t n_pos) {
    if (kv8_) {
        const size_t bytes =
            static_cast<size_t>(n_pos) *
            tona::kv8::row_bytes(static_cast<int>(h_.n_head_kv), static_cast<int>(h_.head_dim), kv_row_format());
        for (uint32_t l = 0; l < h_.n_layer; ++l)
            cuda_check(cudaMemcpyAsync(kv8_layer(l), src + l * bytes, bytes, cudaMemcpyHostToDevice, st_),
                       "import kv8");
        cuda_check(cudaStreamSynchronize(st_), "import kv sync");
        return;
    }
    const size_t bytes = static_cast<size_t>(n_pos) * h_.n_head_kv * h_.head_dim * sizeof(__half);
    size_t off = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        cuda_check(cudaMemcpyAsync(kc_[l], src + off, bytes, cudaMemcpyHostToDevice, st_), "import k");
        off += bytes;
        cuda_check(cudaMemcpyAsync(vc_[l], src + off, bytes, cudaMemcpyHostToDevice, st_), "import v");
        off += bytes;
    }
    cuda_check(cudaStreamSynchronize(st_), "import kv sync");
}

}  // namespace tona::cuda::ministral3
