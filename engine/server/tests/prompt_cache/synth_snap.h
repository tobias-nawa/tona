// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Test doubles of the prompt cache tests: a deterministic snapshot whose KV rows and pool blocks depend strictly on the
// tokens up to them, and a mock Backend that stashes and restores such snapshots.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/backend.h"
#include "server/cache/prefix_store.h"

namespace tona::server::synth {

using tona::backend::HostSnap;
using tona::backend::SnapLayout;

uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void fill_synth_kv(const std::vector<uint64_t>& prefix_h, const SnapLayout& layout, tona::backend::Bytes& kv) {
    const size_t n = prefix_h.size();
    kv.resize(n * layout.kv_bytes_per_token());
    size_t plane_off = 0;
    for (size_t p = 0; p < layout.kv_plane_bytes.size(); ++p) {
        const size_t w = layout.kv_plane_bytes[p];
        for (size_t t = 0; t < n; ++t) {
            for (size_t b = 0; b < w; ++b)
                kv[plane_off + t * w + b] = static_cast<uint8_t>(mix64(prefix_h[t] ^ (p * 97 + b)) & 0xffu);
        }
        plane_off += n * w;
    }
}

void fill_synth_pool(const std::vector<uint64_t>& prefix_h, const SnapLayout& layout, bool plus_one,
                     tona::backend::Bytes& pool) {
    if (layout.pool_planes == 0) return;
    const size_t n = prefix_h.size();
    const size_t rows = n / layout.pool_block + (plus_one ? 1u : 0u);
    const size_t w = layout.pool_row_bytes;
    pool.resize(layout.pool_planes * rows * w);
    for (size_t p = 0; p < layout.pool_planes; ++p) {
        for (size_t r = 0; r < rows; ++r) {
            const size_t last_t = std::min(n, (r + 1) * layout.pool_block);
            const uint64_t bh = last_t > 0 ? prefix_h[last_t - 1] : 0x5555ull;
            // Partial/trailing row depends on total length n too (models unfinished block mutations)
            const uint64_t salt = ((r + 1) * layout.pool_block <= n) ? 0ull : (n * 7919ull + 17ull);
            for (size_t b = 0; b < w; ++b)
                pool[(p * rows + r) * w + b] = static_cast<uint8_t>(mix64(bh ^ salt ^ (p * 31 + b)) & 0xffu);
        }
    }
}

// Builds a deterministic HostSnap whose KV[t] and complete pool[block] depend strictly on tokens[0..t].
// `state_n`: bytes of the recurrent state (a backend with an MTP head adds the head's saved part to it).
HostSnap synth_snap(const std::vector<int32_t>& tokens, const SnapLayout& layout, bool plus_one_pool = true,
                    size_t state_n = 64) {
    HostSnap h;
    h.tokens = tokens;
    h.pos = static_cast<int64_t>(tokens.size());
    h.commit = 2, h.parity = 1, h.rope_delta = -5;
    std::vector<uint64_t> prefix_h(tokens.size());
    uint64_t acc = 0x123456789abcdef0ull;
    for (size_t t = 0; t < tokens.size(); ++t) {
        acc = mix64(acc ^ (static_cast<uint64_t>(tokens[t]) + t * 1315423911ull));
        prefix_h[t] = acc;
    }
    h.state.resize(state_n);
    for (size_t i = 0; i < h.state.size(); ++i) h.state[i] = static_cast<uint8_t>(mix64(acc + i) & 0xffu);
    h.dring.resize(16);
    for (size_t i = 0; i < h.dring.size(); ++i) h.dring[i] = static_cast<uint8_t>(mix64(acc + 1000 + i) & 0xffu);
    fill_synth_kv(prefix_h, layout, h.kv);
    fill_synth_pool(prefix_h, layout, plus_one_pool, h.pool);
    return h;
}

bool snaps_equal(const HostSnap& a, const HostSnap& b) {
    return a.tokens == b.tokens && a.pos == b.pos && a.commit == b.commit && a.parity == b.parity &&
           a.rope_delta == b.rope_delta && a.state == b.state && a.kv == b.kv && a.pool == b.pool && a.dring == b.dring;
}

std::vector<int32_t> make_tokens(size_t n, int32_t seed) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>((i * 17 + static_cast<size_t>(seed) * 101) % 9 + 1);
    return out;
}

// Stateful mock Backend with multi-plane KV + indexer pool to test Generator RAM budget, restore, and /status.
class MultiPlaneBackend : public tona::backend::Backend {
public:
    // With report_layout false the backend does not override snap_layout(): it reports only its planes
    // (stash_plane_bytes) and the shared default builds the layout from them.
    // state_n: the bytes of the snapshot's state, which state_bytes() reports
    MultiPlaneBackend(uint32_t vocab, int64_t max_ctx, SnapLayout layout, bool report_layout = true,
                      size_t state_n = 64)
        : vocab_(vocab),
          max_ctx_(max_ctx),
          layout_(std::move(layout)),
          report_layout_(report_layout),
          state_n_(state_n) {}

    tona::backend::Info info() const override { return {"mock-multiplane"}; }
    const tona::backend::Stats& stats() const override { return stats_; }
    const float* forward(const int32_t* tok, int nb) override {
        pending_.assign(tok, tok + nb);
        logits_.assign(static_cast<size_t>(nb) * vocab_, -2.0f);
        for (int i = 0; i < nb; ++i) logits_[static_cast<size_t>(i) * vocab_ + 1] = 4.0f;
        return logits_.data();
    }
    const float* forward_multi(const int*, const int*, int, const int32_t*) override {
        throw std::runtime_error("unused");
    }
    void commit(int m) override {
        for (int i = 0; i < m; ++i) tokens_.push_back(pending_[static_cast<size_t>(i)]);
        pending_.clear();
    }
    void prefill(const int32_t* tok, int n, std::vector<float>*) override {
        tokens_.insert(tokens_.end(), tok, tok + n);
    }
    int prefill_chunk() const override { return 64; }
    void reset() override { tokens_.clear(), snap_tokens_.clear(), has_saved_ = false; }
    int64_t pos() const override { return static_cast<int64_t>(tokens_.size()); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }
    void save_state() override { snap_tokens_ = tokens_, has_saved_ = true; }
    void load_state() override { tokens_ = snap_tokens_; }
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }
    void stash(HostSnap& out) const override { out = synth_snap(snap_tokens_, layout_, true, state_n_); }
    size_t stash_bytes() const override {
        return has_saved_ ? synth_snap(snap_tokens_, layout_, true, state_n_).bytes() : 0;
    }
    void unstash(const HostSnap& in) override {
        if (!snaps_equal(in, synth_snap(in.tokens, layout_, true, state_n_)))
            throw std::runtime_error("unstash byte mismatch!");
        tokens_ = snap_tokens_ = in.tokens;
        has_saved_ = true;
        unstash_count_++;
    }
    bool snap_fits(const HostSnap& in) const override {
        size_t rows = 0;
        return in.pos >= 0 && in.pos <= max_ctx_ && in.state.size() == state_n_ &&
               snap_matches_layout(in, layout_, rows);
    }
    SnapLayout snap_layout() const override { return report_layout_ ? layout_ : StashableBackend::snap_layout(); }
    std::vector<size_t> stash_plane_bytes() const override { return layout_.kv_plane_bytes; }
    size_t state_bytes() const override { return state_n_; }
    size_t dring_bytes() const override { return 16; }
    size_t kv_row_bytes() const override { return layout_.kv_bytes_per_token(); }
    int unstash_count() const { return unstash_count_; }

private:
    uint32_t vocab_;
    int64_t max_ctx_;
    SnapLayout layout_;
    bool report_layout_;
    size_t state_n_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    std::vector<float> logits_;
    tona::backend::Stats stats_;
    bool has_saved_ = false;
    int unstash_count_ = 0;
};

}  // namespace tona::server::synth
