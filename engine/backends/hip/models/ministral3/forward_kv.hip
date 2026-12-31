// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV cache of Ministral 3 on the HIP backend: the store of one layer's K and V after RoPE, and the export and
// import of the rows for saved states (F16 rows, or the int8 rows of models/kv_int8.h).
#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/models/ministral3/forward.h"
#include "backends/hip/models/ministral3/kernels.h"
#include "backends/hip/platform/guarded_copy.h"
#include "backends/hip/platform/hip_device.h"
#include "base/stall.h"
#include "models/kv_int8.h"

namespace tona::gpu::ministral3 {

void Forward::release() noexcept {
    if (st_) (void)hipStreamSynchronize(st_);
    for (auto& [row0, g] : decode_graphs_) (void)hipGraphExecDestroy(g);
    decode_graphs_.clear();
    auto freep = [](auto*& p) {
        if (p) (void)hipFree(p), p = nullptr;
    };
    auto freeh = [](auto*& p) {
        if (p) (void)hipHostFree(p), p = nullptr;
    };
    freep(w_arena_), freep(inv_freq_dev_), freep(kv_buf_), freep(kv8_), freep(x_), freep(xn_), freep(q_), freep(k_),
        freep(v_);
    freep(attn_o_), freep(g_), freep(u_), freep(act_), freep(logits_), freep(part_o_), freep(part_m_), freep(part_s_);
    freep(x16_), freep(x8_), freep(w8_), freep(sx_), freep(sw_), freep(xq_buf_), freep(xq_meta_), freep(pos_dev_);
    freeh(host_emb_pin_), freeh(host_pos_pin_), freeh(host_logits_pin_);
    if (st_) (void)hipStreamDestroy(st_), st_ = nullptr;
}

// RoPE on q and k of layer l and the store of k and v into its cache (F16 rows, or int8 rows through a second kernel)
void Forward::rope_and_store(uint32_t l, int n, int64_t pos, const int64_t* pos_dev) {
    RopeKvArgs ra{q_,
                  k_,
                  v_,
                  kc(l),
                  vc(l),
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
    ra.kv8 = kv8_at(l);
    ra.kv8_fmt = kv_row_format();
    launch_rope_kv(ra, st_);
    if (kv8_) launch_kv8_write(ra, st_);
}

void Forward::set_region(int64_t row0, int64_t rows) {
    if (row0 < 0 || rows < 0 || row0 + rows > max_ctx_)
        throw std::logic_error("HIP mistral3: region outside the cache");
    row0_ = row0, region_rows_ = rows;
}

namespace {

struct MoveSlice {
    int64_t dst_row;
    int64_t src_row;
    int64_t n;
    size_t kvd;
    hipStream_t st;
};

void copy_kv8_chunk(uint8_t* base, int64_t row_bytes, const MoveSlice& s) {
    HIPCHECK(hipMemcpyAsync(base + s.dst_row * row_bytes, base + s.src_row * row_bytes, (size_t)(s.n * row_bytes),
                            hipMemcpyDeviceToDevice, s.st));
}

void copy_kv16_chunk(_Float16* kc, _Float16* vc, const MoveSlice& s) {
    for (_Float16* plane : {kc, vc})
        HIPCHECK(hipMemcpyAsync(plane + (size_t)s.dst_row * s.kvd, plane + (size_t)s.src_row * s.kvd,
                                (size_t)s.n * s.kvd * sizeof(_Float16), hipMemcpyDeviceToDevice, s.st));
}

void sync_stream(hipStream_t st) { HIPCHECK(hipStreamSynchronize(st)); }

}  // namespace

// Ascending chunks no longer than the distance, so that a chunk never overlaps its own source
void Forward::move_rows(int64_t from, int64_t to, int64_t rows) {
    if (to < 0 || to >= from || from + rows > max_ctx_) throw std::logic_error("HIP mistral3: bad row move");
    const int64_t step = from - to;
    const size_t kvd = (size_t)h_.n_head_kv * h_.head_dim;
    sync_stream(st_);
    for (int64_t r = 0; r < rows; r += step) {
        const MoveSlice s{to + r, from + r, std::min(step, rows - r), kvd, st_};
        for (uint32_t l = 0; l < h_.n_layer; ++l) {
            if (kv8_)
                copy_kv8_chunk(kv8_layer(l), kv8_row_bytes_, s);
            else
                copy_kv16_chunk(kc_[l], vc_[l], s);
        }
        sync_stream(st_);
    }
}

// The pieces of the first n_pos rows of every layer, host side in the order of the planes (kv_plane_bytes)
std::vector<GuardedCopy::Region> Forward::kv_regions(uint8_t* host, int64_t n_pos) const {
    if (n_pos > region_rows_) throw std::logic_error("HIP mistral3: KV rows beyond the region of the conversation");
    std::vector<GuardedCopy::Region> out;
    if (kv8_) {  // one row of K, V and scales per position and layer
        const size_t row8 = (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
        for (uint32_t l = 0; l < h_.n_layer; ++l, host += (size_t)n_pos * row8)
            out.push_back({host, kv8_at(l), (size_t)n_pos * row8});
        return out;
    }
    const size_t bytes = (size_t)n_pos * h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    for (uint32_t l = 0; l < h_.n_layer; ++l, host += 2 * bytes) {
        out.push_back({host, kc(l), bytes});
        out.push_back({host + bytes, vc(l), bytes});
    }
    return out;
}

namespace {

// Idle device, then one pipeline through the bounce ring of GuardedCopy with a time limit per chunk
void cross(bool to_host, const std::vector<GuardedCopy::Region>& regions, const GuardedCopy::Relief& relief) {
    GuardedCopy& gc = GuardedCopy::get();
    if (!gc.wait_idle({nullptr}, backend::STREAM_IDLE_S, nullptr))
        throw backend::CopyStalled("Ministral: KV copy stalled");
    const bool ok = to_host ? gc.to_host(regions, relief) : gc.to_device(regions, relief);
    if (!ok) throw backend::CopyStalled("Ministral: KV copy stalled");
}

}  // namespace

void Forward::export_kv(uint8_t* dst, int64_t n_pos, const GuardedCopy::Relief& relief) const {
    if (n_pos <= 0) return;
    cross(true, kv_regions(dst, n_pos), relief);
}

std::vector<size_t> Forward::kv_plane_bytes() const {
    if (kv8_) {
        const auto row8 = (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
        return std::vector<size_t>(h_.n_layer, row8);
    }
    return std::vector<size_t>(2 * (size_t)h_.n_layer, (size_t)h_.n_head_kv * h_.head_dim * sizeof(_Float16));
}

void Forward::export_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* dst) const {
    if ((int64_t)(row0 + rows) > region_rows_) throw std::logic_error("HIP mistral3: KV rows beyond the region");
    const size_t row = kv_plane_bytes().at(plane);
    uint8_t* dev = kv8_
                       ? kv8_at((uint32_t)plane)
                       : reinterpret_cast<uint8_t*>(plane % 2 == 0 ? kc((uint32_t)plane / 2) : vc((uint32_t)plane / 2));
    cross(true, {{dst, dev + row0 * row, rows * row}}, [] {});
}

void Forward::import_kv(const uint8_t* src, int64_t n_pos) {
    if (n_pos <= 0) return;
    cross(false, kv_regions(const_cast<uint8_t*>(src), n_pos), [] {});
}

namespace {
// The cache of all layers is one piece: sections of one plane (kv8: one layer), the rows of a position in each
backend::StateBlock kv_state(size_t bytes, size_t section, size_t row) {
    backend::StateBlock b(bytes);
    b.add({"kv", 0, bytes, backend::StateRule::RowsPrefix, section, row});
    b.seal();
    return b;
}

std::vector<GuardedCopy::Region> kv_runs(const backend::StateBlock& state, uint8_t* block, uint8_t* host,
                                         const std::vector<backend::RowSpan>& live) {
    std::vector<GuardedCopy::Region> out;
    for (const backend::StateBlock::Run& r : state.runs(live)) {
        out.push_back({host, block + r.offset, r.bytes});
        host += r.bytes;
    }
    return out;
}
}  // namespace

size_t Forward::kv_saved_bytes(const std::vector<backend::RowSpan>& live) const {
    const size_t section =
        kv8_ ? (size_t)kv8_layer_bytes_ : (size_t)max_ctx_ * h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    return kv_state(kv_block_bytes(), section, kv_plane_bytes().at(0)).saved_bytes(live);
}

void Forward::kv_block_save(uint8_t* host, const std::vector<backend::RowSpan>& live) const {
    const size_t section =
        kv8_ ? (size_t)kv8_layer_bytes_ : (size_t)max_ctx_ * h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    const auto state = kv_state(kv_block_bytes(), section, kv_plane_bytes().at(0));
    cross(true, kv_runs(state, static_cast<uint8_t*>(kv_block()), host, live), [] {});
}

void Forward::kv_block_load(const uint8_t* host, const std::vector<backend::RowSpan>& live) {
    const size_t section =
        kv8_ ? (size_t)kv8_layer_bytes_ : (size_t)max_ctx_ * h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    const auto state = kv_state(kv_block_bytes(), section, kv_plane_bytes().at(0));
    cross(false, kv_runs(state, static_cast<uint8_t*>(kv_block()), const_cast<uint8_t*>(host), live), [] {});
}

}  // namespace tona::gpu::ministral3
