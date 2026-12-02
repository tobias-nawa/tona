// A toy backend for the tests of the generator and of the cost derivation: the token at position p of a slot always
// follows as next_tok(slot, p), the MTP head proposes it with q = 0.99 so every draft is accepted. Records the per-slot
// widths of every forward_multi call; `on_forward` lets a test count time per pass.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

#include "core/backend.h"
#include "testing/test_support.h"

namespace tona::test {

constexpr uint32_t FAKE_VOCAB = 32;

class FakeBackend final : public backend::Backend {
public:
    explicit FakeBackend(bool serial_multi, double depth_ms = 0) {
        const double ms[backend::BMAX + 1] = {0, 42.4, 59.7, 75.0, 85.0, 99.7, 114.4, 127.4, 139.8};
        std::copy(ms, ms + backend::BMAX + 1, costs_.pass);
        std::copy(ms, ms + backend::BMAX + 1, costs_.multi);
        costs_.step = 2.13, costs_.fill = 4.0, costs_.serial_multi = serial_multi, costs_.depth_ms = depth_ms;
    }

    static int32_t next_tok(int slot, int64_t pos) {
        return 1 + (int32_t)((int64_t{slot} * 7 + pos) % (FAKE_VOCAB - 1));
    }

    backend::Info info() const override { return {"fake", 0, 0, 0, false, 0}; }
    const backend::Stats& stats() const override { return stats_; }
    const float* forward(const int32_t* tokens, int nb) override { return forward_multi(&slot_, &nb, 1, tokens); }
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        if (on_forward) on_forward(slots, n, k);
        int sum = 0;
        std::vector<int> widths(n, n + k);
        for (int i = 0; i < k; i++) {
            EXPECT(n[i] >= 1 && n[i] <= backend::BMAX);
            sum += n[i];
        }
        calls_.push_back(std::move(widths));
        logits_.assign((size_t)sum * FAKE_VOCAB, 0.0f);
        int row = 0;
        for (int i = 0; i < k; i++) {
            Slot& s = slots_[slots[i]];
            s.pass.assign(tok + row, tok + row + n[i]);
            for (int b = 0; b < n[i]; b++) {
                const int32_t want = next_tok(slots[i], s.pos + b + 1);
                logits_[(size_t)(row + b) * FAKE_VOCAB + want] = 10.0f;
            }
            row += n[i];
        }
        return logits_.data();
    }
    void commit(int m) override {
        Slot& s = slots_[slot_];
        if (on_commit) on_commit(m, (int)s.pass.size());
        s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
        s.pos += m;
        s.pass.clear();
    }
    void prefill(const int32_t* tokens, int n, std::vector<float>*) override {
        Slot& s = slots_[slot_];
        s.tokens.insert(s.tokens.end(), tokens, tokens + n);  // appends, like the real backends
        s.pos += n;
    }
    int prefill_chunk() const override { return 0; }
    void reset() override { slots_[slot_] = {}; }
    void recover() override { reset(); }
    int64_t pos() const override { return slots_[slot_].pos; }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return slots_[slot_].tokens; }
    void save_state() override {}
    void load_state() override {}
    bool has_state() const override { return false; }
    const std::vector<int32_t>& snap_tokens() const override { return empty_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return empty_; }
    void stash(backend::HostSnap&) const override {}
    size_t stash_bytes() const override { return 0; }
    void unstash(const backend::HostSnap&) override {}
    bool snap_fits(const backend::HostSnap&) const override { return false; }
    size_t state_bytes() const override { return 0; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return 0; }
    int seqs() const override { return backend::SMAX; }
    int slot() const override { return slot_; }
    void use_slot(int s) override { slot_ = s; }
    void draft(int, const float*, int) override {}
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return true; }
    const backend::PassCosts* pass_costs() const override { return &costs_; }
    backend::MtpPick mtp_fill(int32_t next) override {
        if (next < 0) return {};
        slots_[slot_].mtp_pos = slots_[slot_].pos + 1;
        return {next_tok(slot_, slots_[slot_].mtp_pos), 0.99};
    }
    backend::MtpPick mtp_step(int32_t) override {
        slots_[slot_].mtp_pos++;
        return {next_tok(slot_, slots_[slot_].mtp_pos), 0.99};
    }
    void mtp_step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out) override {
        const int was = slot_;
        for (int i = 0; i < k; i++) slot_ = slots[i], out[i] = mtp_step(toks[i]);
        slot_ = was;
    }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

    const std::vector<std::vector<int>>& calls() const { return calls_; }
    int64_t pos_of(int slot) const { return slots_[slot].pos; }
    backend::PassCosts& costs() { return costs_; }
    std::function<void(int, int)> on_commit;                      // kept and verified tokens of the commit
    std::function<void(const int*, const int*, int)> on_forward;  // before the pass, with the positions still unchanged
    int64_t max_ctx_ = 256;

private:
    struct Slot {
        std::vector<int32_t> tokens, pass;
        int64_t pos = 0, mtp_pos = 0;
    };
    Slot slots_[backend::SMAX];
    int slot_ = 0;
    backend::PassCosts costs_;
    backend::Stats stats_;
    std::vector<float> logits_;
    std::vector<int32_t> empty_;
    std::vector<std::vector<int>> calls_;
};

}  // namespace tona::test
