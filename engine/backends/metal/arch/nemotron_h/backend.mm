// The Backend of nemotron_h_moe (Bolt) on Metal: passes of up to BMAX tokens, TONA_SEQS slots, save points and
// stashes, prefill in chunks, and DFlash + LiLiCorr speculative drafting. Bolt has no MTP layer (throws, as the
// interface allows, docs/backends/README.md#interface-contract). The structure follows arch/qwen35moe/backend.mm.
#include <crt_externs.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "backends/metal/arch/nemotron_h/runner.h"
#include "backends/metal/bandwidth.h"
#include "backends/metal/metal.h"
#include "backends/metal/pass.h"
#include "base/env.h"
#include "core/calibrate_costs.h"
#include "core/host_logits.h"
#include "gguf/hasher.h"

namespace tona::metal {

namespace {

[[noreturn]] void unsupported(const char* what) {
    throw std::runtime_error(std::string("Metal backend (nemotron_h_moe): ") + what + " is not supported yet");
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

constexpr int REST_TICKS = 8;  // 2 s of idle time (a tick every 250 ms) before the idle fit starts

nh::RunnerCfg runner_cfg(const backend::CreateOptions& o) {
    return {o.max_ctx, seqs_from_env(), chunk_from_env(), o.drafter, o.feat_layers};
}

// Pass costs of Bolt 74B-A9B on the M1 Max at 3,500-token depth with mvm_NVFP4, medians of 3 rounds
// (tona-bench, research/measurements/2026-11-28-mac-bolt-lilicorr.md); dflash_drf is the single-CB DFlash + GPU
// LiLiCorr time (14.5 ms, or 235 ms with TONA_LILICORR_CPU=1).
const backend::PassCosts& bolt_pass_costs() {
    static const backend::PassCosts c = [] {
        const double ms[backend::BMAX + 1] = {0, 48.3, 63.2, 86.2, 89.3, 102.1, 117.4, 130.6, 142.6};
        backend::PassCosts p;
        std::copy(ms, ms + backend::BMAX + 1, p.pass);
        std::copy(ms, ms + backend::BMAX + 1, p.multi);
        std::copy(ms, ms + backend::BMAX + 1, p.dflash_pass);
        p.dflash_drf = env::flag("TONA_LILICORR_CPU") ? 235.0 : 14.5;
        const char* v = env::text("TONA_METAL_SERIAL_MULTI");
        p.serial_multi = (!v || !*v || std::strcmp(v, "auto") == 0) ? !batch_multi_from_env()
                                                                    : env::integer("TONA_METAL_SERIAL_MULTI", 1) != 0;
        return p;
    }();
    return c;
}

class NemotronHBackend final : public backend::Backend {
public:
    NemotronHBackend(const NemotronHMoeModel& m, const backend::CreateOptions& o)
        : w_(dev_, m.gguf()), run_(dev_, w_, m, runner_cfg(o)), max_ctx_(o.max_ctx), vocab_(m.hp().vocab) {
        if (o.mtp) unsupported("an MTP head file");
        dev_.keepalive_reads(w_.buffers());
        info_.name = device_name(dev_.dev());
        info_.vram_bytes = w_.mapped_bytes() + dev_.allocated();
        info_.kv_bytes =
            run_.seqs() * (3 * run_.layout().recurrent + max_ctx_ * run_.layout().kv_row() + 2 * run_.dring_bytes());
        // TONA_METAL_COSTS: 0 (default for Bolt until its A/B is measured) the table of the reference; 1 the costs
        // derived from timed passes (backend/calibrate_costs.h), from the cache of an earlier start, else in the idle
        // time while the table stands; 2 derived at the start. Not under TONA_DETERMINISTIC=1: its numbers are timings
        // (research/measurements/2026-12-01-mac-batched-pass-cost.md)
        const int64_t mode = env::integer("TONA_METAL_COSTS", 0);
        if (mode != 0 && !env::flag("TONA_DETERMINISTIC")) setup_costs(m, mode == 2);
    }

    backend::Info info() const override { return info_; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        const int slot = run_.slot();
        return forward_multi(&slot, &nb, 1, tokens);
    }
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        used();
        const float* lg = run_.forward(slots, n, k, tok, true);
        stats_.launches += k;
        stats_.nan_rows = run_.router_nans();
        return lg;
    }
    void commit(int m) override {
        used();
        run_.commit(m);
    }

    // With TONA_PREFILL_CHUNK=0 decode passes of up to BMAX tokens, all accepted, so no backup
    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        used();
        if (run_.chunk() > 0) return run_.prefill(tokens, n, nll);
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        const int slot = run_.slot();
        for (int i = 0; i < n; i += nh::BMAX) {
            const int nb = std::min(nh::BMAX, n - i);
            const float* lg = run_.forward(&slot, &nb, 1, tokens + i, false);
            for (int t = 0; nll && t < nb && i + t + 1 < n; t++)
                (*nll)[i + t] = (float)backend::neg_log_p(lg + (size_t)t * vocab_, vocab_, tokens[i + t + 1]);
            run_.commit(nb);
        }
    }
    int prefill_chunk() const override { return run_.chunk(); }
    // The idle fit of the pass costs, one step per tick (the server calls this every 250 ms while no request runs):
    // after a rest of 2 s, on slots that nobody has used; a request in the middle of it ends the fit and the table
    // stands
    bool vram_tick() override {
        if (!job_) return false;
        if (abandoned_) return job_.reset(), false;
        if (rest_ < REST_TICKS) return ++rest_, true;
        if (!job_->started() && !slots_empty()) return true;
        in_job_ = true;
        const bool more = job_->step();
        in_job_ = false;
        if (more) return true;
        backend::store_calibration(key_, job_->result());
        adopt(job_->result(), "idle time");
        job_.reset();
        return false;
    }
    void reset() override {
        used();
        run_.reset();
    }
    void recover() override {
        used();
        run_.reset();
    }
    int64_t pos() const override { return run_.cur().pos; }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return run_.cur().tokens; }

    void save_state() override { run_.save_state(); }
    void load_state() override {
        used();
        run_.load_state();
    }
    bool has_state() const override { return run_.cur().snap; }
    const std::vector<int32_t>& snap_tokens() const override { return run_.cur().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return run_.at(s).snap_tokens; }
    void stash(backend::HostSnap& s) const override { run_.stash(s); }
    size_t stash_bytes() const override { return run_.stash_bytes(); }
    void unstash(const backend::HostSnap& s) override {
        used();
        run_.unstash(s);
    }
    bool snap_fits(const backend::HostSnap& s) const override { return run_.snap_fits(s); }
    size_t state_bytes() const override { return run_.layout().recurrent + 4; }
    size_t dring_bytes() const override { return run_.dring_bytes(); }
    size_t kv_row_bytes() const override { return run_.layout().kv_row(); }

    int seqs() const override { return run_.seqs(); }
    int slot() const override { return run_.slot(); }
    void use_slot(int s) override { run_.use(s); }

    void draft(int m, const float* emb, int nb) override { run_.draft(m, emb, nb); }
    const float* draft_logits() const override { return run_.draft_logits(); }
    const float* draft_gate() const override { return run_.draft_gate(); }
    const float* draft_hidden() const override { return run_.draft_hidden(); }
    const float* draft_anchor() const override { return run_.draft_anchor(); }
    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override {
        const int32_t* t = run_.draft_tokens();
        const float* p = run_.draft_probs();
        if (!t || !p) return false;
        tokens.assign(t, t + run_.draft_picks());
        probs.assign(p, p + run_.draft_picks());
        return true;
    }
    const backend::PassCosts* pass_costs() const override { return derived_ ? &costs_ : &bolt_pass_costs(); }
    bool has_mtp() const override { return false; }
    backend::MtpPick mtp_fill(int32_t) override { unsupported("the MTP layer"); }
    backend::MtpPick mtp_step(int32_t) override { unsupported("the MTP layer"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { unsupported("the MTP layer"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    // From the cache of an earlier start, else at the start (`now`) or in the idle time. The scan prior is the bytes of
    // K and V of one position (the attention layers only) over the measured copy bandwidth, per 1000 positions
    void setup_costs(const NemotronHMoeModel& m, bool now) {
        key_ = cost_key(m);
        backend::PassCosts c;
        if (backend::load_calibration(key_, c)) return adopt(c, "the cache");
        backend::CalibrateOptions o;
        // The routed experts of the largest MoE layer and the experts used per token there
        o.experts = (int)m.hp().n_expert_max;
        for (const uint32_t k : m.hp().expert_used) o.experts_used = std::max(o.experts_used, (int)k);
        o.scan_prior_ms = (double)run_.layout().kv_row() * 1000.0 / (copy_bandwidth_gbs(dev_) * 1e9) * 1e3;
        o.cache_key = key_;
        if (!now) {
            job_ = std::make_unique<backend::CostCalibration>(*this, vocab_, o);
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        adopt(backend::calibrate_pass_costs(*this, vocab_, o), "this start");
        std::fprintf(stderr, "pass costs derived in %.1f s\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    // The derived numbers replace those of the table; the DFlash drafter time and the mode of the batched pass stay
    void adopt(const backend::PassCosts& c, const char* from) {
        const unsigned revision = costs_.revision + 1;
        costs_ = bolt_pass_costs();
        std::copy(c.pass, c.pass + backend::BMAX + 1, costs_.pass);
        std::copy(c.multi, c.multi + backend::BMAX + 1, costs_.multi);
        std::copy(c.pass, c.pass + backend::BMAX + 1, costs_.dflash_pass);
        costs_.multi_slot = c.multi_slot, costs_.depth_ms = c.depth_ms, costs_.scan_ms = c.scan_ms;
        costs_.reject_ms = c.reject_ms, costs_.reject_token_ms = c.reject_token_ms;
        costs_.revision = revision;
        derived_ = true;
        std::fprintf(stderr,
                     "pass costs from %s: width 1 %.1f, 2 %.1f, 4 %.1f, 8 %.1f ms, per further slot %.1f ms, per token "
                     "and 1000 positions %.3f ms, per slot scan %.3f ms, rollback %.2f + %.3f per token ms\n",
                     from, c.pass[1], c.pass[2], c.pass[4], c.pass[8], c.multi_slot, c.depth_ms, c.scan_ms, c.reject_ms,
                     c.reject_token_ms);
    }

    bool slots_empty() const {
        for (int s = 0; s < run_.seqs(); s++)
            if (run_.at(s).pos != 0 || !run_.at(s).tokens.empty()) return false;
        return true;
    }

    // The idle fit is only valid while nobody else uses the slots: a request restarts the rest, and in the middle of
    // the fit it ends it
    void used() {
        if (!job_ || in_job_) return;
        rest_ = 0;
        if (job_->started()) abandoned_ = true;
    }

    // What the timing depends on: the model, the device, the slots and the context, the TONA_METAL_* switches and this
    // build of the file (a faster kernel makes an old fit wrong)
    uint64_t cost_key(const NemotronHMoeModel& m) const {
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

    Device dev_;
    Weights w_;
    nh::Runner run_;
    int64_t max_ctx_;
    uint32_t vocab_;
    backend::Info info_;
    backend::Stats stats_;
    backend::PassCosts costs_;
    bool derived_ = false;
    std::unique_ptr<backend::CostCalibration> job_;  // the idle fit, until it is done or given up
    uint64_t key_ = 0;
    int rest_ = 0;
    bool in_job_ = false, abandoned_ = false;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const NemotronHMoeModel& m, const backend::CreateOptions& o) {
    return std::make_unique<NemotronHBackend>(m, o);
}

}  // namespace tona::metal
