// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Multi-slot stateful mock Backend for Stage 2c preemption and park/resume unit tests.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "base/stall.h"
#include "core/backend.h"

namespace tona::test::preempt {

// Deterministic per-slot state hash: every token updates hash, so corrupted restore or missed state alters output.
inline uint64_t step_hash(uint64_t h, int32_t tok) {
    h ^= static_cast<uint64_t>(tok) + 0x9e3779b97f4a7c15ull;
    h *= 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 31);
}

class PreemptBackend : public tona::backend::Backend {
public:
    PreemptBackend(int n_seqs, uint32_t vocab, int64_t max_ctx = 128, bool mtp = true)
        : n_seqs_(n_seqs), vocab_(vocab), max_ctx_(max_ctx), mtp_(mtp), slots_((size_t)n_seqs) {
        slots_[0].active = true;
    }

    // Optional callback invoked inside forward()/forward_multi() after computing logits
    std::function<void(int slot, int64_t pos)> on_forward;
    // Optional callback invoked inside prefill() with (slot, n) before updating state
    std::function<void(int slot, int n)> on_prefill;
    // Optional deterministic next-token override (returns token in [0..vocab-1], or < 0 to use state-hash formula)
    std::function<int32_t(const std::vector<int32_t>& history, uint64_t state_hash)> token_rule;
    // Not empty: every position gets these logits (one row of `vocab` values) instead of a single peak, for sampling
    // tests
    std::vector<float> flat_row;
    int chunk = 0;  // kernel chunk reported by prefill_chunk()
    bool fail_next_stash = false;
    bool fail_next_unstash = false;
    bool fail_activate = false;  // a cold slot cannot get its storage (cudaMalloc fails)
    bool park_request = false;   // what the real backend sets under Work priority and short VRAM

    std::atomic<int> stash_calls{0};
    std::atomic<int> unstash_calls{0};
    std::atomic<int> deactivate_calls{0};
    std::atomic<int> mtp_drain_calls{0};
    std::atomic<int> mtp_dirty_on_stash{0};

    tona::backend::Info info() const override { return {"mock-preempt"}; }
    const tona::backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tok, int nb) override {
        logits_.assign((size_t)nb * vocab_, -5.0f);
        eval_slot(cur_, tok, nb, logits_.data());
        if (on_forward) on_forward(cur_, slots_[(size_t)cur_].pos);
        return logits_.data();
    }

    const float* forward_multi(const int* sl, const int* n, int k, const int32_t* tok) override {
        int total = 0;
        for (int i = 0; i < k; i++) total += n[i];
        logits_.assign((size_t)total * vocab_, -5.0f);
        int off = 0;
        for (int i = 0; i < k; i++) {
            eval_slot(sl[i], tok + off, n[i], logits_.data() + (size_t)off * vocab_);
            if (on_forward) on_forward(sl[i], slots_[(size_t)sl[i]].pos);
            off += n[i];
        }
        return logits_.data();
    }

    void commit(int m) override {
        Slot& s = slots_[(size_t)cur_];
        for (int i = 0; i < m; i++) {
            const int32_t t = s.pending_tok[(size_t)i];
            s.tokens.push_back(t);
            s.state = step_hash(s.state, t);
            s.kv.push_back(s.state);
            s.pos++;
        }
        s.pending_tok.clear();
        if (mtp_) s.mtp_pending += m;
    }

    void prefill(const int32_t* tok, int n, std::vector<float>*) override {
        if (on_prefill) on_prefill(cur_, n);
        Slot& s = slots_[(size_t)cur_];
        for (int i = 0; i < n; i++) {
            s.tokens.push_back(tok[i]);
            s.state = step_hash(s.state, tok[i]);
            s.kv.push_back(s.state);
            s.pos++;
        }
    }

    int prefill_chunk() const override { return chunk; }
    uint64_t state_of(int slot) const { return slots_[(size_t)slot].state; }
    bool take_park_request() override { return std::exchange(park_request, false); }

    void reset() override {
        Slot& s = slots_[(size_t)cur_];
        s.pos = 0;
        s.state = 0x123456789abcdef0ull;
        s.tokens.clear();
        s.kv.clear();
        s.pending_tok.clear();
        s.mtp_pending = 0;
        s.snap_valid = false;
        s.snap_tokens.clear();
    }

    void recover() override { reset(); }
    int64_t pos() const override { return slots_[(size_t)cur_].pos; }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return slots_[(size_t)cur_].tokens; }

    void save_state() override {
        Slot& s = slots_[(size_t)cur_];
        if (mtp_ && s.mtp_pending > 0) mtp_dirty_on_stash++;
        s.snap_valid = true;
        s.snap_pos = s.pos;
        s.snap_state = s.state;
        s.snap_tokens = s.tokens;
        s.snap_kv = s.kv;
    }

    void load_state() override {
        Slot& s = slots_[(size_t)cur_];
        s.pos = s.snap_pos;
        s.state = s.snap_state;
        s.tokens = s.snap_tokens;
        s.kv = s.snap_kv;
        s.mtp_pending = 0;
    }

    bool has_state() const override { return slots_[(size_t)cur_].snap_valid; }
    const std::vector<int32_t>& snap_tokens() const override { return slots_[(size_t)cur_].snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int slot) const override {
        static const std::vector<int32_t> empty;
        return slot >= 0 && slot < n_seqs_ && slots_[(size_t)slot].snap_valid ? slots_[(size_t)slot].snap_tokens
                                                                              : empty;
    }

    void stash(tona::backend::HostSnap& out) const override {
        if (fail_next_stash) {
            const_cast<PreemptBackend*>(this)->fail_next_stash = false;
            throw tona::backend::CopyStalled("injected stall");
        }
        const Slot& s = slots_[(size_t)cur_];
        if (!s.snap_valid) throw std::runtime_error("mock stash without save_state");
        out.tokens = s.snap_tokens;
        out.pos = s.snap_pos;
        out.commit = 0;
        out.parity = 0;
        out.state.resize(sizeof(uint64_t));
        std::memcpy(out.state.data(), &s.snap_state, sizeof(uint64_t));
        out.kv.resize(s.snap_kv.size() * sizeof(uint64_t));
        if (!out.kv.empty()) std::memcpy(out.kv.data(), s.snap_kv.data(), out.kv.size());
        out.pool.clear();
        out.dring.clear();
        const_cast<PreemptBackend*>(this)->stash_calls++;
    }

    // The restore point of the current slot in pieces (one plane of one word per token), for the tests of a file that
    // is written between the passes of other streams; on_piece runs inside every piece read
    void enable_pieces() { pieces_ = true; }
    std::function<void()> on_piece;
    std::atomic<int> piece_reads{0};
    std::vector<size_t> stash_plane_bytes() const override {
        return pieces_ ? std::vector<size_t>{sizeof(uint64_t)} : std::vector<size_t>{};
    }
    bool stash_in_pieces() const override { return pieces_; }
    void stash_head(tona::backend::HostSnap& out) const override {
        const Slot& s = slots_[(size_t)cur_];
        if (!s.snap_valid) throw std::runtime_error("mock stash_head without save_state");
        out = {};
        out.tokens = s.snap_tokens;
        out.pos = s.snap_pos;
        out.state.resize(sizeof(uint64_t));
        std::memcpy(out.state.data(), &s.snap_state, sizeof(uint64_t));
    }
    const uint8_t* stash_kv_rows(size_t, size_t row0, size_t rows, uint8_t* scratch) const override {
        const Slot& s = slots_[(size_t)cur_];  // the slot that is current: a piece of the wrong slot reads wrong rows
        if (row0 + rows > s.snap_kv.size()) throw std::runtime_error("mock stash_kv_rows past the restore point");
        std::memcpy(scratch, s.snap_kv.data() + row0, rows * sizeof(uint64_t));
        const_cast<PreemptBackend*>(this)->piece_reads++;
        if (on_piece) on_piece();
        return scratch;
    }

    size_t stash_bytes() const override {
        const Slot& s = slots_[(size_t)cur_];
        return s.snap_valid ? sizeof(uint64_t) + s.snap_kv.size() * sizeof(uint64_t) : 0;
    }

    void unstash(const tona::backend::HostSnap& in) override {
        if (fail_next_unstash) {
            fail_next_unstash = false;
            throw tona::backend::CopyStalled("injected unstash stall");
        }
        if (!snap_fits(in)) throw std::runtime_error("mock unstash bad snap");
        Slot& s = slots_[(size_t)cur_];
        s.active = true;
        s.snap_valid = true;
        s.snap_pos = in.pos;
        s.snap_tokens = in.tokens;
        std::memcpy(&s.snap_state, in.state.data(), sizeof(uint64_t));
        s.snap_kv.resize((size_t)in.pos);
        if (in.kv_size() > 0) std::memcpy(s.snap_kv.data(), in.kv_data(), in.kv_size());
        load_state();
        unstash_calls++;
    }

    bool snap_fits(const tona::backend::HostSnap& in) const override {
        return in.pos >= 0 && in.pos <= max_ctx_ && in.state.size() == sizeof(uint64_t) &&
               in.kv_size() == (size_t)in.pos * sizeof(uint64_t) && in.tokens.size() == (size_t)in.pos;
    }

    tona::backend::SnapLayout snap_layout() const override { return {{sizeof(uint64_t)}, 0, 0, 0}; }

    size_t state_bytes() const override { return sizeof(uint64_t); }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return sizeof(uint64_t); }

    int seqs() const override { return n_seqs_; }
    int slot() const override { return cur_; }
    bool slot_active(int s) const override { return s >= 0 && s < n_seqs_ && slots_[(size_t)s].active; }

    void use_slot(int s) override {
        if (s < 0 || s >= n_seqs_) throw std::runtime_error("mock bad slot");
        if (fail_activate && !slots_[(size_t)s].active) throw std::runtime_error("mock: out of memory");
        cur_ = s;
        slots_[(size_t)s].active = true;
    }

    bool deactivate_slot(int s) override {
        if (s <= 0 || s >= n_seqs_ || !slots_[(size_t)s].active) return false;
        if (cur_ == s) cur_ = 0;
        slots_[(size_t)s] = Slot{};
        deactivate_calls++;
        return true;
    }

    void draft(int, const float*, int) override {}
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }

    bool has_mtp() const override { return mtp_; }

    tona::backend::MtpPick mtp_fill(int32_t next) override {
        Slot& s = slots_[(size_t)cur_];
        s.mtp_pending = 0;
        if (next < 0) {
            mtp_drain_calls++;
            return {};
        }
        const uint64_t h = step_hash(s.state, next);
        s.mtp_h = h;
        return {pick_token(s.tokens, h), 0.75};
    }

    tona::backend::MtpPick mtp_step(int32_t tok) override {
        Slot& s = slots_[(size_t)cur_];
        s.mtp_h = step_hash(s.mtp_h, tok);
        return {pick_token(s.tokens, s.mtp_h), 0.6};
    }

    void mtp_step_multi(const int* sl, const int32_t* toks, int k, tona::backend::MtpPick* out) override {
        for (int i = 0; i < k; i++) {
            use_slot(sl[i]);
            out[i] = mtp_step(toks[i]);
        }
    }

    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    struct Slot {
        // read by /status on another thread, like the slot table of a backend; copyable so that a slot can be reset
        struct Flag {
            std::atomic<bool> v{false};
            Flag() = default;
            Flag(const Flag& o) : v(o.v.load(std::memory_order_relaxed)) {}
            Flag& operator=(const Flag& o) {
                if (this != &o) v.store(o.v.load(std::memory_order_relaxed), std::memory_order_relaxed);
                return *this;
            }
            Flag& operator=(bool b) {
                v.store(b, std::memory_order_relaxed);
                return *this;
            }
            explicit operator bool() const { return v.load(std::memory_order_relaxed); }
        } active;
        int64_t pos = 0;
        uint64_t state = 0x123456789abcdef0ull;
        uint64_t mtp_h = 0;
        int mtp_pending = 0;
        std::vector<int32_t> tokens, pending_tok;
        std::vector<uint64_t> kv;
        bool snap_valid = false;
        int64_t snap_pos = 0;
        uint64_t snap_state = 0;
        std::vector<int32_t> snap_tokens;
        std::vector<uint64_t> snap_kv;
    };

    int32_t pick_token(const std::vector<int32_t>& hist, uint64_t h) const {
        if (token_rule) {
            const int32_t forced = token_rule(hist, h);
            if (forced >= 0) return forced;
        }
        // Avoid EOS (token 11 in write_tiny_bolt) so tests decode exact max_tokens
        int32_t t = static_cast<int32_t>(h % 10);
        return t;
    }

    void eval_slot(int sl, const int32_t* tok, int nb, float* out) {
        Slot& s = slots_[(size_t)sl];
        s.pending_tok.assign(tok, tok + nb);
        uint64_t h = s.state;
        std::vector<int32_t> hist = s.tokens;
        for (int i = 0; i < nb; i++) {
            h = step_hash(h, tok[i]);
            hist.push_back(tok[i]);
            const int32_t pred = pick_token(hist, h);
            if (flat_row.empty())
                out[(size_t)i * vocab_ + (size_t)pred] = 5.0f;
            else
                std::copy(flat_row.begin(), flat_row.end(), out + (size_t)i * vocab_);
        }
    }

    bool pieces_ = false;
    int n_seqs_;
    uint32_t vocab_;
    int64_t max_ctx_;
    bool mtp_;
    int cur_ = 0;
    std::vector<Slot> slots_;
    std::vector<float> logits_;
    tona::backend::Stats stats_;
};

}  // namespace tona::test::preempt
