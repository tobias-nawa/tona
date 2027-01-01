// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Backend of kolibri1 (Kolibri 1.1, 75B-A3.4B) on Metal: passes of up to BMAX tokens, TONA_SEQS slots, save
// points and stashes, chunked prefill. No MTP or DFlash drafter (Kolibri 1.1 has none).
#include <algorithm>
#include <cctype>
#include <memory>
#include <stdexcept>
#include <string>

#include "backends/metal/auto_ctx.h"
#include "backends/metal/host_math.h"
#include "backends/metal/metal.h"
#include "backends/metal/models/kolibri1/runner.h"
#include "backends/metal/pool_check.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/kv_pool.h"

namespace tona::metal {

namespace {

[[noreturn]] void unsupported(const char* what) {
    throw std::runtime_error(std::string("Metal backend (kolibri1): ") + what + " is not supported");
}

std::string device_name(id<MTLDevice> dev) {
    std::string n = "metal-";
    const char* name = dev.name.UTF8String;
    for (const char* p = name ? name : ""; *p; p++) n += *p == ' ' ? '-' : (char)std::tolower((unsigned char)*p);
    return n;
}

int seqs_from_env() { return (int)std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, backend::SMAX); }
int chunk_from_env(uint64_t working_set) {
    const int def = metal_prefill_chunk(working_set, 512);
    return (int)std::clamp<int64_t>(env::integer("TONA_PREFILL_CHUNK", def) / 32 * 32, 0, 4096);
}

class Kolibri1Backend final : public backend::Backend {
public:
    Kolibri1Backend(const Kolibri1Model& m, const backend::CreateOptions& o)
        : w_(dev_, m.gguf()),
          ctx_(start_ctx("Kolibri", dev_, (int64_t)w_.mapped_bytes(), o.max_ctx,
                         [&](int64_t c) {
                             return std::make_unique<kol::Runner>(
                                 dev_, w_, m, c, seqs_from_env(),
                                 chunk_from_env(dev_.dev().recommendedMaxWorkingSetSize));
                         })),
          run_(dev_, w_, m, ctx_, seqs_from_env(), chunk_from_env(dev_.dev().recommendedMaxWorkingSetSize)),
          max_ctx_(ctx_),
          vocab_(m.hp().vocab) {
        if (o.drafter || !o.feat_layers.empty()) unsupported("the DFlash drafter");
        if (o.mtp) unsupported("an MTP head file");
        dev_.keepalive_reads(w_.buffers());
        info_.name = device_name(dev_.dev());
        info_.vram_bytes = w_.mapped_bytes() + dev_.allocated();
        info_.unified_heap_bytes = dev_.allocated();
        info_.kv_bytes = run_.seqs() * (2 * run_.layout().ring_bytes + max_ctx_ * run_.layout().kv_row());
        info_.kv_format = run_.layout().kv_format;
        refuse_if_pool_short({"Kolibri", (int64_t)info_.vram_bytes, (int64_t)dev_.dev().recommendedMaxWorkingSetSize,
                              dev_.others_in_use(), max_ctx_, max_ctx_ > 0 ? (int64_t)info_.kv_bytes / max_ctx_ : 0});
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
        const float* lg = run_.forward(slots, n, k, tok);
        stats_.launches += k;
        stats_.nan_rows = run_.router_nans();
        return lg;
    }
    void commit(int m) override { run_.commit(m); }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (nll) backend::check_prompt_ids(tokens, n, vocab_, false, "Metal kolibri1 prefill");
        run_.set_stop(&prefill_abort());
        if (run_.chunk() > 0) return run_.prefill(tokens, n, nll);
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        const int slot = run_.slot();
        for (int i = 0; i < n; i += kol::BMAX) {
            throw_if_prefill_aborted();
            const int nb = std::min(kol::BMAX, n - i);
            const float* lg = run_.forward(&slot, &nb, 1, tokens + i);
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
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override { return run_.stash_plane_bytes(); }
    void stash_head(backend::HostSnap& s) const override { run_.stash_head(s); }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t, uint8_t*) const override {
        return run_.stash_kv_rows(plane, row0);
    }
    void unstash(const backend::HostSnap& s) override { run_.unstash(s); }
    bool snap_fits(const backend::HostSnap& s) const override { return run_.snap_fits(s); }
    size_t state_bytes() const override { return run_.layout().ring_bytes + 4; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return run_.layout().kv_row(); }

    int seqs() const override { return run_.seqs(); }
    int slot() const override { return run_.slot(); }
    bool slot_active(int s) const override { return run_.slot_active(s); }
    void use_slot(int s) override {
        run_.use(s);
        sync_kv_pool();
    }
    bool deactivate_slot(int s) override {
        if (!run_.deactivate_slot(s)) return false;
        sync_kv_pool();
        return true;
    }
    backend::KvPoolStats kv_pool_stats() const override { return kv_pool_.snapshot(); }

    void draft(int, const float*, int) override { unsupported("the DFlash drafter"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return false; }
    const backend::PassCosts* pass_costs() const override { return nullptr; }
    backend::MtpPick mtp_fill(int32_t) override { unsupported("MTP"); }
    backend::MtpPick mtp_step(int32_t) override { unsupported("MTP"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { unsupported("MTP"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    void sync_kv_pool() {
        for (int s = 0; s < run_.seqs(); s++) kv_pool_.set_slot_state(s, run_.slot_active(s), run_.kv_bytes(s), 0);
    }

    Device dev_;
    Weights w_;
    int64_t ctx_;  // before run_: the context run_ is built for
    kol::Runner run_;
    int64_t max_ctx_;
    uint32_t vocab_;
    backend::KvPool kv_pool_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Kolibri1Model& m, const backend::CreateOptions& o) {
    return std::make_unique<Kolibri1Backend>(m, o);
}

}  // namespace tona::metal
