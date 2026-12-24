// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV cache of Ministral 3 on the CUDA backend: the store of one layer's K and V after RoPE, the F16 view of an int8
// layer for the tensor-core prefill, and the export and import of the rows for saved states (F16 rows, or the int8
// rows of models/kv_int8.h).
#include "backends/cuda/cache_rule/state_block_copy.h"
#include "backends/cuda/kv_pieces.h"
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

std::vector<KvPlane> Forward::kv_planes() const {
    const std::vector<size_t> w = kv_uniform_widths(h_.n_layer, kv8_ != nullptr, kv_row_bytes() / h_.n_layer);
    std::vector<KvPlane> v;
    size_t i = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        if (kv8_) {
            v.push_back({kv8_layer(l), nullptr, w[i++], SIZE_MAX});
            continue;
        }
        v.push_back({reinterpret_cast<uint8_t*>(kc_[l]), nullptr, w[i++], SIZE_MAX});
        v.push_back({reinterpret_cast<uint8_t*>(vc_[l]), nullptr, w[i++], SIZE_MAX});
    }
    return v;
}

void Forward::export_kv(uint8_t* dst, int64_t n_pos) const {
    kv_planes_read(kv_planes(), static_cast<size_t>(n_pos), dst, st_);
}

void Forward::import_kv(const uint8_t* src, int64_t n_pos, bool mapped) {
    kv_planes_write(kv_planes(), static_cast<size_t>(n_pos), src, st_, mapped);
}

void Forward::export_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* dst) const {
    kv_plane_read(kv_planes().at(plane), row0, rows, dst, st_);
}

// Every byte of the arena is cache: sections of one layer (int8 rows) or of one K or V plane (F16), each with max_ctx
// rows of which the first pos are live. The block would not seal if the arena held anything else.
void Forward::register_kv_block() {
    const size_t sections = kv8_ ? h_.n_layer : 2 * static_cast<size_t>(h_.n_layer);
    const size_t section = kv_arena_.bytes() / sections;
    kv_block_ = tona::backend::StateBlock(kv_arena_.bytes());
    kv_block_.add({"kv", 0, kv_arena_.bytes(), tona::backend::StateRule::RowsPrefix, section,
                   section / static_cast<size_t>(max_ctx_)});
    kv_block_.seal();
}

bool Forward::save_kv_block(size_t rows, std::vector<uint8_t>& host) const {
    return save_block(kv_block_, kv_arena_.raw(), rows, host, st_);
}

void Forward::restore_kv_block(size_t rows, std::vector<uint8_t>& host) {
    restore_block(kv_block_, kv_arena_.raw(), rows, host, st_);
}

}  // namespace tona::cuda::ministral3
