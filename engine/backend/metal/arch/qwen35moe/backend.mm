// The Backend of qwen35moe (Ornith) on Metal: passes of up to BMAX tokens, TONA_SEQS slots, save points and stashes,
// prefill in chunks, the MTP layer inside the model file (TONA_NO_MTP=1 leaves it out). Not yet: DFlash (throws, as the
// interface allows, docs/backends/README.md#interface-contract).
#include <crt_externs.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backend/calibrate_costs.h"
#include "backend/env.h"
#include "backend/host_logits.h"
#include "backend/metal/arch/qwen35moe/runner.h"
#include "backend/metal/metal.h"
#include "backend/metal/pass.h"
#include "model/hasher.h"

namespace tona::metal {

namespace {

[[noreturn]] void unsupported(const char* what) {
    throw std::runtime_error(std::string("Metal backend (qwen35moe): ") + what + " is not supported yet");
}

std::string device_name(id<MTLDevice> dev) {
    std::string n = "metal-";
    const char* name = dev.name.UTF8String;
    for (const char* p = name ? name : ""; *p; p++) n += *p == ' ' ? '-' : (char)std::tolower((unsigned char)*p);
    return n;
}

// As the Coder's path (backend.mm): TONA_SEQS slots, TONA_PREFILL_CHUNK tokens per prefill pass (a multiple of 32)
int seqs_from_env() { return (int)std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, backend::SMAX); }
int chunk_from_env() { return (int)std::clamp<int64_t>(env::integer("TONA_PREFILL_CHUNK", 2048) / 32 * 32, 0, 4096); }

// Pass costs of Ornith Q4_K_M on the M1 Max at a 3,500-token depth with grouped decode attention, medians of 3 rounds
// (tona-bench --mtp embedded, research/measurements/2026-11-27-mac-attend-group.md); the fill is its value at width 3
// (2.0 to 4.4 ms over the widths), as the Coder's table takes it. forward_multi runs each slot in its own pass, so
// serial_multi lets each slot plan its draft width independently up to BMAX (#5; TONA_METAL_SERIAL_MULTI=0 for A/B).
const backend::PassCosts& ornith_pass_costs() {
    static const backend::PassCosts c = [] {
        const double ms[backend::BMAX + 1] = {0, 26.1, 39.3, 48.8, 57.6, 68.3, 80.0, 90.0, 97.6};
        backend::PassCosts p;
        std::copy(ms, ms + backend::BMAX + 1, p.pass);
        std::copy(ms, ms + backend::BMAX + 1, p.multi);
        p.step = 1.56, p.fill = 2.7;
        const char* v = env::text("TONA_METAL_SERIAL_MULTI");
        // With batched multi-sequence passes on, slots share one BMAX pass (serial_multi = false); when off, resident
        // weights run per-slot passes up to BMAX. Explicit TONA_METAL_SERIAL_MULTI=0/1 overrides for A/B.
        p.serial_multi = (!v || !*v || std::strcmp(v, "auto") == 0) ? !batch_multi_from_env()
                                                                    : env::integer("TONA_METAL_SERIAL_MULTI", 1) != 0;
        return p;
    }();
    return c;
}

class Qwen35Backend final : public backend::Backend {
public:
    Qwen35Backend(const Qwen35MoeModel& m, const backend::CreateOptions& o)
        : w_(dev_, m.gguf()),
          run_(dev_, w_, m, o.max_ctx, seqs_from_env(), chunk_from_env()),
          max_ctx_(o.max_ctx),
          vocab_(m.hp().vocab) {
        if (o.drafter || !o.feat_layers.empty()) unsupported("the DFlash drafter");
        if (o.mtp) unsupported("an MTP head file");
        dev_.keepalive_reads(w_.buffers());
        info_.name = device_name(dev_.dev());
        info_.vram_bytes = w_.mapped_bytes() + dev_.allocated();
        // The MTP layer's K and V are one more attention layer per slot
        const uint64_t kv_row = run_.layout().kv_row() + (run_.has_mtp() ? 2 * run_.layout().kv : 0);
        info_.kv_bytes = run_.seqs() * (3 * run_.layout().recurrent + max_ctx_ * kv_row);
        // TONA_METAL_COSTS=1: the pass costs of the draft planning from timed passes of this start
        // (backend/calibrate_costs.h) instead of the table of the M1 Max at 3.5K; 0 (default) the table
        // (research/measurements/2026-12-01-mac-batched-pass-cost.md)
        if (env::integer("TONA_METAL_COSTS", 0) != 0) derive_costs(m);
    }

    backend::Info info() const override { return info_; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        const int slot = run_.slot();
        return forward_multi(&slot, &nb, 1, tokens);
    }
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        const float* lg = run_.forward(slots, n, k, tok, true);
        stats_.launches += k;
        stats_.nan_rows = run_.router_nans();
        return lg;
    }
    void commit(int m) override { run_.commit(m); }

    // With TONA_PREFILL_CHUNK=0 decode passes of up to BMAX tokens, all accepted, so no backup
    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (run_.chunk() > 0) return run_.prefill(tokens, n, nll);
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        const int slot = run_.slot();
        for (int i = 0; i < n; i += q35::BMAX) {
            const int nb = std::min(q35::BMAX, n - i);
            const float* lg = run_.forward(&slot, &nb, 1, tokens + i, false);
            for (int t = 0; nll && t < nb && i + t + 1 < n; t++)
                (*nll)[i + t] = (float)backend::neg_log_p(lg + (size_t)t * vocab_, vocab_, tokens[i + t + 1]);
            run_.commit(nb);
        }
    }
    int prefill_chunk() const override { return run_.chunk(); }
    void reset() override { run_.reset(); }
    void recover() override { run_.reset(); }
    int64_t pos() const override { return run_.cur().pos; }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return run_.cur().tokens; }

    void save_state() override { run_.save_state(); }
    void load_state() override { run_.load_state(); }
    bool has_state() const override { return run_.cur().snap; }
    const std::vector<int32_t>& snap_tokens() const override { return run_.cur().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return run_.at(s).snap_tokens; }
    void stash(backend::HostSnap& s) const override { run_.stash(s); }
    size_t stash_bytes() const override { return run_.stash_bytes(); }
    void unstash(const backend::HostSnap& s) override { run_.unstash(s); }
    bool snap_fits(const backend::HostSnap& s) const override { return run_.snap_fits(s); }
    size_t state_bytes() const override { return run_.layout().recurrent + 4; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return run_.layout().kv_row(); }

    int seqs() const override { return run_.seqs(); }
    int slot() const override { return run_.slot(); }
    void use_slot(int s) override { run_.use(s); }

    void draft(int, const float*, int) override { unsupported("the DFlash drafter"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return run_.has_mtp(); }
    const backend::PassCosts* pass_costs() const override { return derived_ ? &costs_ : &ornith_pass_costs(); }
    backend::MtpPick mtp_fill(int32_t next) override { return counted(run_.mtp_fill(next)); }
    backend::MtpPick mtp_step(int32_t tok) override { return counted(run_.mtp_step(tok)); }
    // One slot after the other (the reference runs them in one pass)
    void mtp_step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out) override {
        const int was = run_.slot();
        for (int i = 0; i < k; i++) run_.use(slots[i]), out[i] = mtp_step(toks[i]);
        run_.use(was);
    }
    // The logits are in shared memory after every pass
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return run_.has_mtp() ? run_.mtp_logits() : nullptr; }
    size_t mtp_rows() const override { return run_.has_mtp() ? run_.mtp_vocab().rows() : 0; }
    int32_t mtp_token(size_t r) const override { return run_.has_mtp() ? run_.mtp_vocab().token(r) : -1; }

private:
    // The width, slot and depth terms from timed passes; the MTP step and fill and the mode of the batched pass stay as
    // in the table. The time it took goes to stderr: it is part of the start
    void derive_costs(const Qwen35MoeModel& m) {
        const auto t0 = std::chrono::steady_clock::now();
        costs_ = ornith_pass_costs();
        backend::CalibrateOptions o;
        o.experts = (int)m.hp().n_expert, o.experts_used = (int)m.hp().n_expert_used;
        o.cache_key = cost_key(m);
        const backend::PassCosts c = backend::calibrate_pass_costs(*this, vocab_, o);
        std::copy(c.pass, c.pass + backend::BMAX + 1, costs_.pass);
        std::copy(c.multi, c.multi + backend::BMAX + 1, costs_.multi);
        costs_.multi_slot = c.multi_slot, costs_.depth_ms = c.depth_ms, costs_.scan_ms = c.scan_ms;
        costs_.reject_ms = c.reject_ms, costs_.reject_token_ms = c.reject_token_ms;
        derived_ = true;
        std::fprintf(stderr,
                     "pass costs derived in %.1f s: width 1 %.1f, 2 %.1f, 4 %.1f, 8 %.1f ms, per further slot %.1f ms, "
                     "per token and 1000 positions %.3f ms, per slot scan %.3f ms, rollback %.2f + %.3f per token ms\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), c.pass[1], c.pass[2],
                     c.pass[4], c.pass[8], c.multi_slot, c.depth_ms, c.scan_ms, c.reject_ms, c.reject_token_ms);
    }

    // What the timing depends on: the model, the device, the slots and the context, the TONA_METAL_* switches and this
    // build of the file (a faster kernel makes an old fit wrong)
    uint64_t cost_key(const Qwen35MoeModel& m) const {
        Hasher h;
        m.fingerprint(h);
        const std::string dev = info_.name, stamp = std::string(__DATE__) + __TIME__;
        h.bytes(dev.data(), dev.size()), h.bytes(stamp.data(), stamp.size());
        const int seqs = run_.seqs();
        h.value(seqs), h.value(max_ctx_);
        for (char** e = *_NSGetEnviron(); e && *e; e++)
            if (std::strncmp(*e, "TONA_METAL_", 11) == 0) h.bytes(*e, std::strlen(*e));
        return h.digest();
    }

    backend::MtpPick counted(backend::MtpPick p) {
        stats_.mtp_passes = run_.mtp_passes(), stats_.mtp_stale = run_.mtp_stale();
        stats_.mtp_dyn = run_.mtp_vocab().loaded();
        return p;
    }

    Device dev_;
    Weights w_;
    q35::Runner run_;
    int64_t max_ctx_;
    uint32_t vocab_;
    backend::Info info_;
    backend::Stats stats_;
    backend::PassCosts costs_;
    bool derived_ = false;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Qwen35MoeModel& m, const backend::CreateOptions& o) {
    return std::make_unique<Qwen35Backend>(m, o);
}

}  // namespace tona::metal
