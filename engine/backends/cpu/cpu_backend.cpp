// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cpu backend: one oracle (cpu/ref.h) per slot. A pass runs its tokens one after the other; commit(m) of fewer
// tokens than the pass rewinds to the state before it. A save point is a snapshot of the oracle where it has one (the
// Coder), else the tokens: the state is then rebuilt by running them again. Not supported: DFlash and MTP (the
// generator asks has_mtp() first).
#include <algorithm>
#include <stdexcept>
#include <string>

#include "backends/cpu/cpu.h"
#include "core/backend.h"
#include "core/host_logits.h"
#include "core/memory/snap_layout.h"
#include "models/ref/ref.h"

namespace tona::backend::cpu {

namespace {

// A state to come back to: the snapshot of the oracle if it can, always the tokens that lead to it
struct Point {
    std::unique_ptr<ref::Snapshot> snap;
    std::vector<int32_t> tokens;
    bool set = false;
};

struct Slot {
    std::unique_ptr<ref::Oracle> oracle;
    std::vector<int32_t> tokens;  // accepted up to pos()
    Point save;                   // save_state()
    Point before;                 // the state before the running pass (passes of several tokens only)
    std::vector<int32_t> pass;    // tokens of the running pass; empty: none
};

int seqs_from_env() { return (int)std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, SMAX); }

class CpuBackend final : public Backend {
public:
    CpuBackend(const ModelBase& m, const CreateOptions& o) : max_ctx_(o.max_ctx) {
        if (o.drafter || !o.feat_layers.empty())
            throw std::runtime_error("cpu backend: the DFlash drafter is not supported");
        if (o.mtp) throw std::runtime_error("cpu backend: the MTP head is not supported");
        vocab_ = m.dims().vocab;  // the rows the server reads: an oracle may return padded rows (Inkling)
        hidden_ = m.dims().d_model;
        slots_.resize((size_t)seqs_from_env());
        for (Slot& s : slots_) s.oracle = ref::make_oracle(m);
        if (const int64_t native = slots_[0].oracle->max_ctx(); native > 0 && max_ctx_ > native) max_ctx_ = native;
        info_.name = "cpu";
        info_.kv_host = true;
    }

    Info info() const override { return info_; }
    const Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override { return run(cur(), tokens, nb, nb > 1); }
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        logits_multi_.clear();
        const int32_t* at = tok;
        for (int i = 0; i < k; i++) {
            const float* lg = run(slots_.at((size_t)slots[i]), at, n[i], n[i] > 1);
            logits_multi_.insert(logits_multi_.end(), lg, lg + (size_t)n[i] * vocab_);
            at += n[i];
        }
        return logits_multi_.data();
    }
    void commit(int m) override {
        Slot& s = cur();
        const int nb = (int)s.pass.size();
        if (nb < 1 || m < 1 || m > nb) throw std::logic_error("cpu backend: commit without a matching pass");
        if (m < nb) {
            // The tokens past m were stepped too: back to the state before the pass, then only the accepted ones
            return_to(s, s.before);
            for (int i = 0; i < m; i++) s.oracle->step(s.pass[(size_t)i]);
        }
        s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
        s.pass.clear(), s.before = {};
    }

    bool set_image_rows(const ImageRows* rows) override {
        if (!slots_[0].oracle->supports_image_rows()) return false;
        if (rows && rows->width != static_cast<int>(hidden_)) return false;
        image_rows_ = rows;
        return true;
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        Slot& s = cur();
        const bool allow_virtual = image_rows_ != nullptr;
        check_prompt_ids(tokens, n, vocab_, allow_virtual, "cpu backend prefill");
        if (nll) nll->assign(n > 1 ? (size_t)n - 1 : 0, 0.0f);
        for (int i = 0; i < n; i++) {
            throw_if_prefill_aborted();  // the tokens done are in s.tokens
            const std::vector<float> lg = step_token(*s.oracle, tokens[i]);
            s.tokens.push_back(tokens[i]);
            if (nll && i + 1 < n && !is_virtual_token(tokens[i + 1]))
                (*nll)[(size_t)i] = (float)neg_log_p(lg.data(), vocab_, tokens[i + 1]);
            if (i + 1 == n) logits_.assign(lg.begin(), lg.begin() + (std::ptrdiff_t)std::min(lg.size(), vocab_));
        }
    }
    int prefill_chunk() const override { return 0; }

    void reset() override { reset_slot(cur()); }
    void recover() override { reset_slot(cur()); }
    int64_t pos() const override { return (int64_t)cur().tokens.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return cur().tokens; }

    StashableBackend* as_stashable() override { return this; }
    const StashableBackend* as_stashable() const override { return this; }

    void save_state() override {
        Slot& s = cur();
        if (!s.pass.empty()) throw std::logic_error("cpu backend: save_state before commit");
        s.save = capture(s);
    }
    void load_state() override {
        Slot& s = cur();
        if (!s.save.set) throw std::logic_error("cpu backend: load_state without a save point");
        return_to(s, s.save);
        s.pass.clear();
    }
    bool has_state() const override { return cur().save.set; }
    const std::vector<int32_t>& snap_tokens() const override { return cur().save.tokens; }
    const std::vector<int32_t>& snap_tokens_of(int slot) const override { return slots_.at((size_t)slot).save.tokens; }

    // The RAM copy of a save point is its tokens: unstash runs them again (slow, but exact and the same for every
    // architecture)
    void stash(HostSnap& out) const override {
        const Slot& s = cur();
        if (!s.save.set) throw std::runtime_error("cpu backend: stash without a save point");
        out = {};
        out.tokens = s.save.tokens, out.pos = (int64_t)s.save.tokens.size();
    }
    size_t stash_bytes() const override { return cur().save.set ? cur().save.tokens.size() * sizeof(int32_t) : 0; }
    void unstash(const HostSnap& in) override {
        if (!snap_fits(in)) throw std::runtime_error("cpu backend: stash of another layout");
        Slot& s = cur();
        reset_slot(s);
        for (int32_t t : in.tokens) step_token(*s.oracle, t);
        s.tokens = in.tokens;
        s.save = capture(s);
    }
    bool unstash_replays() const override { return true; }
    bool snap_fits(const HostSnap& s) const override {
        return s.commit == 0 && s.parity == 0 && snap_pos_ok(s, max_ctx_) && s.state.empty() && s.kv.empty();
    }
    size_t state_bytes() const override { return 0; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return 0; }

    int seqs() const override { return (int)slots_.size(); }
    int slot() const override { return slot_; }
    void use_slot(int s) override {
        if (s < 0 || s >= seqs()) throw std::out_of_range("cpu backend: slot out of range");
        slot_ = s;
    }

    void draft(int, const float*, int) override { throw std::runtime_error("cpu backend: no DFlash drafter"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return false; }
    MtpPick mtp_fill(int32_t) override { throw std::runtime_error("cpu backend: no MTP head"); }
    MtpPick mtp_step(int32_t) override { throw std::runtime_error("cpu backend: no MTP head"); }
    void mtp_step_multi(const int*, const int32_t*, int, MtpPick*) override {
        throw std::runtime_error("cpu backend: no MTP head");
    }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    Slot& cur() { return slots_[(size_t)slot_]; }
    const Slot& cur() const { return slots_[(size_t)slot_]; }

    Point capture(const Slot& s) const {
        Point p;
        p.tokens = s.tokens, p.set = true;
        try {
            p.snap = s.oracle->snapshot();
        } catch (const std::runtime_error&) {
            p.snap = nullptr;  // this architecture has no snapshot: the tokens rebuild the state
        }
        return p;
    }
    std::vector<float> step_token(ref::Oracle& o, int32_t tok) const {
        if (image_rows_ && is_virtual_token(tok))
            return o.step_image_row(image_row(image_rows_, tok), static_cast<int>(hidden_));
        return o.step(tok);
    }

    // The slot back at the state of p
    void return_to(Slot& s, const Point& p) const {
        if (p.snap) {
            s.oracle->restore(*p.snap);
        } else {
            (*s.oracle).reset();
            for (int32_t t : p.tokens) step_token(*s.oracle, t);
        }
        s.tokens = p.tokens;
    }
    void reset_slot(Slot& s) const {
        (*s.oracle).reset();
        s.tokens.clear(), s.save = {}, s.before = {}, s.pass.clear();
    }

    // The tokens run one after the other; the pass is accepted whole or in part by commit()
    const float* run(Slot& s, const int32_t* tokens, int nb, bool rewindable) {
        if (nb < 1 || nb > BMAX) throw std::invalid_argument("cpu backend: pass width out of range");
        if (!s.pass.empty()) throw std::logic_error("cpu backend: pass before the commit of the last one");
        if ((int64_t)s.tokens.size() + nb > max_ctx_) throw std::runtime_error("cpu backend: context is full");
        if (rewindable) s.before = capture(s);
        logits_.clear();
        for (int i = 0; i < nb; i++) {
            const std::vector<float> lg = s.oracle->step(tokens[i]);
            logits_.insert(logits_.end(), lg.begin(), lg.begin() + (std::ptrdiff_t)std::min(lg.size(), vocab_));
        }
        s.pass.assign(tokens, tokens + nb);
        return logits_.data();
    }

    int64_t max_ctx_;
    std::vector<Slot> slots_;
    int slot_ = 0;
    size_t vocab_ = 0;
    size_t hidden_ = 0;
    const ImageRows* image_rows_ = nullptr;
    std::vector<float> logits_, logits_multi_;
    Info info_;
    Stats stats_;
};

}  // namespace

bool probe(std::string&) { return true; }

std::set<uint32_t> weight_types() { return {0, 1, 8, 12, 13, 14, 16, 18, 20, 21, 22, 23, 30, 40, 42, 1018}; }

std::unique_ptr<Backend> create(const ModelBase& m, const CreateOptions& o) {
    return std::make_unique<CpuBackend>(m, o);
}

}  // namespace tona::backend::cpu
