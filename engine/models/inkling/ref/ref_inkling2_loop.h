// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference of Inkling-2-Mini (inkling2_loop), see ref.h for the interface. Structure follows llama.cpp b12828
// src/models/inkling2.cpp and inkling2-loop.cpp: 24 layers with depth attention over residual blocks, the core of
// layers [loop_start, loop_end) visited loop_count times (every pass starts from the prelude output; later passes get
// messages from the previous pass), short convolutions, relative-bias attention with a sink, sigmoid-routed SITU MoE.
// Every visit has its own KV cache and convolution state (48 slots for the real file).
#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "models/inkling/inkling2_loop.h"
#include "models/inkling/ref/ref_inkling_ops.h"
#include "models/kv_int8.h"
#include "models/ref/ref.h"

namespace tona::ref {

class Inkling2Oracle final : public Oracle {
public:
    // kv8: K and V of the global layers go through the int8 KV cache of the GPU backends (kv_int8.h) before the
    // attention reads them, with the rounding of the debug probe (kv_probe.h) when it is set. Default: TONA_REF_KV8 =
    // 1 (int8), int4 (K4V4) or k8v4. With a RowFormat the values go through the bytes of that row, probe off.
    explicit Inkling2Oracle(const Inkling2LoopModel& m);
    Inkling2Oracle(const Inkling2LoopModel& m, bool kv8);
    Inkling2Oracle(const Inkling2LoopModel& m, kv8::RowFormat row);

    std::vector<float> step(int32_t token, Trace* trace = nullptr) override;
    int64_t pos() const override { return pos_; }
    void reset() override;
    int64_t max_ctx() const override { return h_.native_context; }

private:
    struct Slot {
        std::vector<float> hist_k, hist_v, hist_o, hist_f;  // [taps-1][channels], oldest first
        std::vector<float> k, v;                            // [pos][n_head_kv x head_dim]
    };
    using Vec = std::vector<float>;

    const Vec& weights(const TensorInfo& t);  // a small tensor dequantized once
    Vec mv(const TensorInfo& w, const Vec& x) const;
    Vec layer(uint32_t slot, uint32_t ip, const Vec& cur, std::vector<Vec>& blocks, const std::vector<Vec>* messages);
    std::array<Vec, 3> attention_inputs(uint32_t ip, const Vec& cur, const std::vector<Vec>& blocks,
                                        const std::vector<Vec>* messages);
    void clip_qkvr(const Inkling2Layer& L, Vec& q, Vec& k, Vec& v, Vec& r);
    Vec bias_table(const Inkling2Layer& L, const Vec& r);
    Vec attention(uint32_t slot, uint32_t ip, const std::array<Vec, 3>& in);
    Vec moe(uint32_t ip, const Vec& x, Trace* trace);
    Vec control(uint32_t ip, int c, const Vec& cur, const std::vector<Vec>& messages);

    const Inkling2LoopModel& m_;
    const Inkling2Hparams& h_;
    void round_global_kv(uint32_t slot, Vec& k, Vec& v) const;  // K and V of a global visit through the KV cache
    int global_ordinal(
        uint32_t slot) const;  // number of global visits before this slot (the 4-bit probe's layer number)
    bool kv8_ = false;
    bool real_row_ = false;  // the oracle rounds through a row of row_, not through the probe
    kv8::RowFormat row_ = kv8::kInt8;
    int64_t pos_ = 0;
    float tau_ = 1.0f;
    Trace* trace_ = nullptr;
    std::vector<Slot> slots_;
    std::unordered_map<const TensorInfo*, Vec> cache_;
};

}  // namespace tona::ref
