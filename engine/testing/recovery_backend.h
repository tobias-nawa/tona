// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Backend stand-in for the prompt-cache tests: a state of 64 bytes and a KV row of `row_bytes` per token.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/backend.h"

namespace tona::test {

using tona::backend::HostSnap;

class RecoveryBackend final : public tona::backend::Backend {
public:
    RecoveryBackend(uint32_t vocab, int64_t max_ctx, size_t row_bytes = 256)
        : vocab_(vocab), max_ctx_(max_ctx), row_(row_bytes) {}

    tona::backend::Info info() const override { return {"mock-recovery"}; }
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
        for (int at = 0; at < n; at += prefill_chunk()) {
            throw_if_prefill_aborted();  // at a chunk boundary: the chunks done are in tokens_
            const int c = std::min(prefill_chunk(), n - at);
            tokens_.insert(tokens_.end(), tok + at, tok + at + c);
        }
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
    void stash(HostSnap& out) const override {
        out = {};
        out.tokens = snap_tokens_;
        out.pos = static_cast<int64_t>(snap_tokens_.size());
        out.state.assign(64, 1);
        out.kv.assign(snap_tokens_.size() * row_, 2);
        if (pieces_)
            for (size_t pl = 0; pl < 2; ++pl)
                for (size_t r = 0; r < snap_tokens_.size(); ++r)
                    fill_row(pl, r, out.kv.data() + (pl * snap_tokens_.size() + r) * (row_ / 2));
        ++stash_calls_;
    }
    // Two KV planes of row_ / 2 bytes whose bytes depend on plane, row and offset, readable in pieces
    void enable_pieces() { pieces_ = true; }
    // As the CPU reference: unstash computes the conversation again
    void set_replays(bool on) { replays_ = on; }
    bool unstash_replays() const override { return replays_; }
    std::vector<size_t> stash_plane_bytes() const override {
        return pieces_ ? std::vector<size_t>{row_ / 2, row_ / 2} : std::vector<size_t>{};
    }
    bool stash_in_pieces() const override { return pieces_; }
    void stash_head(HostSnap& out) const override {
        out = {};
        out.tokens = snap_tokens_;
        out.pos = static_cast<int64_t>(snap_tokens_.size());
        out.state.assign(64, 1);
    }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override {
        if (fail_rows_) throw std::runtime_error("mock: read failed");
        for (size_t r = 0; r < rows; ++r) fill_row(plane, row0 + r, scratch + r * (row_ / 2));
        ++row_reads_;
        return scratch;
    }
    void fail_reads() { fail_rows_ = true; }
    int stash_calls() const { return stash_calls_; }
    int row_reads() const { return row_reads_; }
    size_t stash_bytes() const override { return has_saved_ ? 64 + snap_tokens_.size() * row_ : 0; }
    void unstash(const HostSnap& in) override {
        tokens_ = snap_tokens_ = in.tokens;
        has_saved_ = true;
        unstash_count_++;
        restored_kv_.assign(in.kv_data(), in.kv_data() + in.kv_size());
    }
    const std::vector<uint8_t>& restored_kv() const { return restored_kv_; }
    bool snap_fits(const HostSnap& in) const override {
        return in.pos >= 0 && in.pos <= max_ctx_ && in.state.size() == 64 &&
               in.kv_size() == static_cast<size_t>(in.pos) * row_;
    }
    size_t state_bytes() const override { return 64; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return row_; }
    int unstash_count() const { return unstash_count_; }

private:
    void fill_row(size_t plane, size_t row, uint8_t* dst) const {
        for (size_t b = 0; b < row_ / 2; ++b) dst[b] = static_cast<uint8_t>(plane * 31 + row * 7 + b * 3);
    }
    uint32_t vocab_;
    int64_t max_ctx_;
    size_t row_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    std::vector<float> logits_;
    tona::backend::Stats stats_;
    bool has_saved_ = false;
    int unstash_count_ = 0;
    std::vector<uint8_t> restored_kv_;  // what the last unstash got, for the tests of the mapped load
    bool pieces_ = false, fail_rows_ = false, replays_ = false;
    mutable int stash_calls_ = 0, row_reads_ = 0;
};

}  // namespace tona::test
