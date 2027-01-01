// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Backend of nemotron_h_moe (Bolt) on Metal: passes of up to BMAX tokens, TONA_SEQS slots, save points and
// stashes, prefill in chunks, and DFlash + LiLiCorr speculative drafting. Bolt has no MTP layer (throws, as the
// interface allows, docs/backends/README.md#interface-contract). The structure follows models/qwen35moe/backend.mm.
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "backends/metal/auto_ctx.h"
#include "backends/metal/host_math.h"
#include "backends/metal/metal.h"
#include "backends/metal/models/nemotron_h/runner.h"
#include "backends/metal/pool_check.h"
#include "backends/metal/slot_kv.h"
#include "backends/metal/switches.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/kv_pool.h"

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
int chunk_from_env(uint64_t working_set) {
    const int def = metal_prefill_chunk(working_set, 2048);
    return (int)std::clamp<int64_t>(env::integer("TONA_PREFILL_CHUNK", def) / 32 * 32, 0, 4096);
}

nh::RunnerCfg runner_cfg(const backend::CreateOptions& o, int64_t ctx, uint64_t working_set) {
    return {ctx, seqs_from_env(), chunk_from_env(working_set), o.drafter, o.feat_layers};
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
        : w_(dev_, m.gguf()),
          plan_(start_plan(
              dev_,
              {"Bolt", (int64_t)w_.mapped_bytes(), o.max_ctx,
               runner_cfg(o, 0, dev_.dev().recommendedMaxWorkingSetSize).seqs},
              [&](int64_t c) {
                  return std::make_unique<nh::Runner>(dev_, w_, m,
                                                      runner_cfg(o, c, dev_.dev().recommendedMaxWorkingSetSize));
              },
              [](const nh::Runner& r) { return r.slot_held(0); })),
          run_(dev_, w_, m, runner_cfg(o, plan_.ctx, dev_.dev().recommendedMaxWorkingSetSize)),
          max_ctx_(plan_.ctx),
          vocab_(m.hp().vocab) {
        if (o.mtp) unsupported("an MTP head file");
        dev_.keepalive_reads(w_.buffers());
        info_.name = device_name(dev_.dev());
        run_.set_mapped((int64_t)w_.mapped_bytes());
        run_.set_seq_step(plan_.seq_step);
        info_.vram_bytes = w_.mapped_bytes() + run_.planned_bytes();
        info_.unified_heap_bytes = run_.planned_bytes();
        // One conversation at the full context, plus further slots when the plan reserves them (second_chat.h)
        const uint64_t rec = 3 * run_.layout().recurrent + 2 * run_.dring_bytes(), row = run_.layout().kv_row();
        const uint64_t extra = plan_.seq_step > 0 ? (run_.seqs() - 1) * (rec + run_.first_cells(1) * row) : 0;
        info_.kv_bytes = rec + max_ctx_ * row + extra;
        info_.kv_format = run_.layout().kv_format;
        refuse_if_pool_short({"Bolt", (int64_t)info_.vram_bytes, (int64_t)dev_.dev().recommendedMaxWorkingSetSize,
                              dev_.others_in_use()});
        kv_pool_.init(run_.seqs(), backend::priority());
        sync_kv_pool();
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
        sync_kv_pool();
        return lg;
    }
    void commit(int m) override { run_.commit(m); }

    bool set_image_rows(const backend::ImageRows* rows) override { return run_.set_image_rows(rows); }

    // With TONA_PREFILL_CHUNK=0 decode passes of up to BMAX tokens, all accepted, so no backup
    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (nll) backend::check_prompt_ids(tokens, n, vocab_, run_.has_image_rows(), "Metal nemotron_h prefill");
        run_.set_stop(&prefill_abort());
        if (run_.chunk() > 0) {
            run_.prefill(tokens, n, nll);
            return sync_kv_pool();
        }
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        const int slot = run_.slot();
        const int64_t end = run_.cur().pos + n;
        const int64_t swa = run_.dflash_swa();
        const int64_t win0 = swa > 0 ? std::max<int64_t>(run_.cur().pos, end - swa) : run_.cur().pos;
        for (int i = 0; i < n; i += nh::BMAX) {
            throw_if_prefill_aborted();
            const int nb = std::min(nh::BMAX, n - i);
            const float* lg = run_.forward(&slot, &nb, 1, tokens + i, false);
            for (int t = 0; nll && t < nb && i + t + 1 < n; t++) {
                if (backend::is_virtual_token(tokens[i + t + 1])) continue;
                (*nll)[i + t] = (float)backend::neg_log_p(lg + (size_t)t * vocab_, vocab_, tokens[i + t + 1]);
            }
            run_.commit(nb);
            if (run_.has_dflash() && run_.cur().pos > win0) run_.draft(nb, nullptr, 0);
        }
    }
    int prefill_chunk() const override { return run_.chunk(); }
    void reset() override {
        run_.reset();
        sync_kv_pool();
    }
    void recover() override {
        run_.reset();
        sync_kv_pool();
    }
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
    // The file is written through a small buffer: K0, V0, K1, V1, ... as stash() lays them out
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override {
        return std::vector<size_t>(2 * (size_t)run_.layout().n_attn, run_.layout().kv);
    }
    void stash_head(backend::HostSnap& s) const override { run_.stash_head(s); }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t, uint8_t*) const override {
        return run_.stash_kv_rows(plane, row0);  // shared memory: read where it lies, no copy
    }
    void unstash(const backend::HostSnap& s) override {
        run_.unstash(s);
        sync_kv_pool();
    }
    bool snap_fits(const backend::HostSnap& s) const override { return run_.snap_fits(s); }
    size_t state_bytes() const override { return run_.layout().recurrent + 4; }
    size_t dring_bytes() const override { return run_.dring_bytes(); }
    size_t kv_row_bytes() const override { return run_.layout().kv_row(); }

    int seqs() const override { return run_.seqs(); }
    int slot() const override { return run_.slot(); }
    void use_slot(int s) override {
        run_.use(s);
        sync_kv_pool();
    }
    bool slot_active(int s) const override { return run_.slot_active(s); }
    bool deactivate_slot(int s) override {
        if (!run_.deactivate_slot(s)) return false;
        sync_kv_pool();
        return true;
    }
    bool kv_reserve(int64_t positions) override {
        const bool ok = run_.kv_reserve(positions);
        sync_kv_pool();
        return ok;
    }
    bool kv_fits(int slot, int64_t positions) const override { return run_.slot_fits(slot, positions); }
    int kv_blocker() const override { return run_.kv_blocker(); }
    backend::KvPoolStats kv_pool_stats() const override { return kv_pool_.snapshot(); }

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
    const backend::PassCosts* pass_costs() const override { return &bolt_pass_costs(); }
    bool has_mtp() const override { return false; }
    backend::MtpPick mtp_fill(int32_t) override { unsupported("the MTP layer"); }
    backend::MtpPick mtp_step(int32_t) override { unsupported("the MTP layer"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { unsupported("the MTP layer"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    void sync_kv_pool() {
        const size_t row = run_.layout().kv_row();
        for (int s = 0; s < run_.seqs(); s++) {
            const bool act = run_.slot_active(s);
            kv_pool_.set_slot_state(s, act, act ? static_cast<size_t>(run_.kv_cap(s)) * row : 0, 0);
        }
    }

    Device dev_;
    Weights w_;
    StartPlan plan_;  // before run_: the context run_ is built for and the further conversations' first step
    nh::Runner run_;
    int64_t max_ctx_;
    uint32_t vocab_;
    backend::KvPool kv_pool_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const NemotronHMoeModel& m, const backend::CreateOptions& o) {
    return std::make_unique<NemotronHBackend>(m, o);
}

}  // namespace tona::metal
