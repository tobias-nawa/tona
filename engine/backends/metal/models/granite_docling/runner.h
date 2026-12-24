// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Driving the Granite Docling V2 Metal Pass across slots, decode passes with commit, chunked prefill, vision
// encoding + DeepStack prefill, save points, and stashes.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "backends/metal/models/granite_docling/pass.h"
#include "backends/metal/models/granite_docling/vision_metal.h"
#include "backends/metal/switches.h"
#include "core/backend.h"
#include "core/image_rows.h"

namespace tona::metal::gd {

struct Layout {
    uint32_t n_layer = 0;
    uint64_t kv_stride = 0;      // bytes per position of K (or V) in one layer
    const char* kv_format = "";  // what the cache stores, set where the cache is sized (Info::kv_format)
    uint64_t kv_row() const { return static_cast<uint64_t>(n_layer) * 2 * kv_stride; }
};

struct Slot {
    State st;
    int64_t pos = 0;
    int64_t snap_pos = 0;
    std::vector<int32_t> tokens, pass, snap_tokens;
    bool snap = false;
};

class Runner : public backend::PrefillStop {
public:
    Runner(Device& dev, Weights& w, const GraniteDoclingModel& m, int64_t max_ctx, int seqs, int chunk);

    const float* forward(const int* slots, const int* n, int k, const int32_t* tok);
    void commit(int m);
    void prefill(const int32_t* tok, int n, std::vector<float>* nll);
    bool set_image_rows(const backend::ImageRows* rows);
    GraniteDoclingVisionOutput encode_vision(const VisionTileInput& in);
    std::vector<float> prefill_vision(const std::vector<int32_t>& tokens, const GraniteDoclingVisionOutput* vision);
    void reset();
    void save_state();
    void load_state();
    void stash(backend::HostSnap& out) const;
    size_t stash_bytes() const;
    void unstash(const backend::HostSnap& in);
    bool snap_fits(const backend::HostSnap& in) const;

    int seqs() const { return static_cast<int>(slots_.size()); }
    int slot() const { return cur_; }
    void use(int s);
    int chunk() const { return chunk_; }
    const Slot& cur() const { return *slots_[cur_]; }
    const Slot& at(int s) const { return *slots_[s]; }
    const Layout& layout() const { return layout_; }
    bool has_vision() const { return vision_ != nullptr; }
    uint64_t vision_weight_bytes() const { return vision_ ? vision_->weight_bytes() : 0; }

private:
    Slot& cur() { return *slots_[cur_]; }
    void check_idle(const char* what) const;
    void run(Slot& s, const int32_t* tok, int nb, const Buf& logits);
    void run_batch(const int* slots, const int* n, int k, const int32_t* tok);
    void by_layer(State& st, const PassIn& in);
    void prefill_chunk(Slot& s, const int32_t* tok, int nb, std::vector<float>* nll, size_t at, int64_t total);
    void nll_of(const int32_t* next, int t0, int n, float* out);
    std::vector<float> head_row(int t0);

    Device& dev_;
    const GraniteDoclingModel& m_;
    const GraniteDoclingHparams& h_;
    Pass pass_;
    std::unique_ptr<VisionForward> vision_;
    Layout layout_;
    int64_t max_ctx_;
    uint32_t vocab_;
    int chunk_;
    bool batch_multi_ = batch_multi_from_env();
    const backend::ImageRows* image_rows_ = nullptr;
    Buf logits_, head_, img_slot_buf_;
    std::vector<std::unique_ptr<Slot>> slots_;
    int cur_ = 0;
};

}  // namespace tona::metal::gd
