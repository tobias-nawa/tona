// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "backends/metal/auto_ctx.h"
#include "backends/metal/host_math.h"
#include "backends/metal/metal.h"
#include "backends/metal/models/inkling2/runner.h"
#include "backends/metal/pool_check.h"
#include "backends/metal/switches.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/kv_pool.h"
#include "core/memory/memory_refusal.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/kv_format.h"
#include "models/inkling/vram_geometry.h"

namespace tona::metal {

namespace {

[[noreturn]] void unsupported(const char* what) {
    throw std::runtime_error(std::string("Metal backend (inkling2_loop): ") + what + " is not supported");
}

std::string device_name(id<MTLDevice> dev) {
    std::string n = "metal-";
    const char* name = dev.name.UTF8String;
    for (const char* p = name ? name : ""; *p; p++) n += *p == ' ' ? '-' : (char)std::tolower((unsigned char)*p);
    return n;
}

int seqs_from_env(bool has_drafter) {
    const int n = (int)std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, backend::SMAX);
    // ink::Runner holds a single shared DSpark state, so speculative decoding must stay single-slot.
    if (has_drafter && n > 1) {
        std::fprintf(stderr, "Metal backend (inkling2_loop): clamping TONA_SEQS=%d to 1 with DSpark drafter\n", n);
        return 1;
    }
    return n;
}
int chunk_from_env(uint64_t working_set) {
    const int def = metal_prefill_chunk(working_set, 2048);
    return (int)std::clamp<int64_t>(env::integer("TONA_PREFILL_CHUNK", def) / 32 * 32, 0, 4096);
}

const backend::PassCosts& inkling_dspark_costs() {
    static const backend::PassCosts c = [] {
        backend::PassCosts p;
        // Measured on Apple M1 Max 32 GB (research/measurements/2026-12-04-metal-inkling-dspark-opt.md)
        const double dp[] = {0.0, 42.6, 55.0, 68.6, 76.7, 90.0, 102.0, 114.0, 126.0};
        for (int i = 0; i <= std::min(backend::BMAX, 8); i++) p.dflash_pass[i] = dp[i];
        p.dflash_drf = 10.0;
        p.dflash_gate = false;
        return p;
    }();
    return c;
}

class Inkling2Backend final : public backend::Backend {
public:
    Inkling2Backend(const Inkling2LoopModel& m, const backend::CreateOptions& o)
        : w_(dev_, m.gguf()),
          ctx_(start_ctx("Inkling", dev_, (int64_t)w_.mapped_bytes(), o.max_ctx > 0 ? o.max_ctx : 8192,
                         [&](int64_t c) {
                             return std::make_unique<ink::Runner>(
                                 dev_, w_, m,
                                 ink::RunnerCfg{c, seqs_from_env(o.drafter != nullptr),
                                                chunk_from_env(dev_.dev().recommendedMaxWorkingSetSize), o.drafter});
                         })),
          run_(dev_, w_, m,
               {ctx_, seqs_from_env(o.drafter != nullptr), chunk_from_env(dev_.dev().recommendedMaxWorkingSetSize),
                o.drafter}),
          max_ctx_(ctx_),
          vocab_(m.hp().vocab_real) {
        if (o.mtp) unsupported("an MTP head file");
        run_.set_batch_multi(batch_multi_from_env());
        dev_.keepalive_reads(w_.buffers());
        dev_.dequant_scratch(kDequantGemmLimitBytes);  // the prefill GEMM would allocate it at the first prompt
        info_.name = device_name(dev_.dev());
        info_.vram_bytes = w_.mapped_bytes() + dev_.allocated() + run_.dspark_bytes();
        info_.unified_heap_bytes = dev_.allocated();
        refuse_if_pool_short({"Inkling", (int64_t)info_.vram_bytes, (int64_t)dev_.dev().recommendedMaxWorkingSetSize,
                              dev_.others_in_use()});
        kv_pool_.init(run_.seqs(), backend::priority());
        sync_kv_pool();
        info_.kv_bytes = (uint64_t)run_.seqs() * 2 * run_.layout().ring_bytes + kv_pool_.vram_kv_bytes();
        info_.kv_format = tona::kv8::state_name(inkling::kv_format_for(m.hp()));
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
        sync_kv_pool();
        return lg;
    }

    void commit(int m) override { run_.commit(m); }

    bool set_image_rows(const backend::ImageRows* rows) override { return run_.set_image_rows(rows); }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (nll) backend::check_prompt_ids(tokens, n, vocab_, run_.has_image_rows(), "Metal inkling2 prefill");
        run_.set_stop(&prefill_abort());
        if (run_.chunk() > 0) {
            try {
                run_.prefill(tokens, n, nll);
            } catch (const backend::PrefillAborted&) {
                sync_kv_pool();  // the chunks done hold their rows
                throw;
            }
            return sync_kv_pool();
        }
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        const int slot = run_.slot();
        for (int i = 0; i < n; i += ink::BMAX) {
            throw_if_prefill_aborted();
            const int nb = std::min(ink::BMAX, n - i);
            const float* lg = run_.forward(&slot, &nb, 1, tokens + i);
            for (int t = 0; nll && t < nb && i + t + 1 < n; t++) {
                if (backend::is_virtual_token(tokens[i + t + 1])) continue;
                (*nll)[i + t] = (float)backend::neg_log_p(lg + (size_t)t * vocab_, vocab_, tokens[i + t + 1]);
            }
            run_.commit(nb);
            if (run_.has_dspark()) run_.inject_dspark(nb);
        }
    }

    int prefill_chunk() const override { return run_.chunk(); }
    void reset() override {
        run_.reset();
        draft_toks_.clear(), draft_probs_.clear();
        sync_kv_pool();
    }
    void recover() override { reset(); }
    bool kv_reserve(int64_t positions) override {
        const bool ok = run_.kv_reserve(positions);
        sync_kv_pool();
        return ok;
    }
    backend::KvPoolStats kv_pool_stats() const override { return kv_pool_.snapshot(); }
    int64_t pos() const override { return run_.cur().pos; }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return run_.cur().tokens; }

    void save_state() override { run_.save_state(); }
    void load_state() override {
        run_.load_state();
        draft_toks_.clear(), draft_probs_.clear();
    }
    bool has_state() const override { return run_.cur().snap; }
    const std::vector<int32_t>& snap_tokens() const override { return run_.cur().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return run_.at(s).snap_tokens; }
    void stash(backend::HostSnap& s) const override { run_.stash(s); }
    size_t stash_bytes() const override { return run_.stash_bytes(); }
    bool stash_in_pieces() const override { return run_.stash_in_pieces(); }
    std::vector<size_t> stash_plane_bytes() const override { return run_.stash_plane_bytes(); }
    void stash_head(backend::HostSnap& s) const override { run_.stash_head(s); }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t, uint8_t*) const override {
        return run_.stash_kv_rows(plane, row0);  // shared memory: read where it lies, no copy
    }
    void unstash(const backend::HostSnap& s) override {
        run_.unstash(s);
        draft_toks_.clear(), draft_probs_.clear();
        sync_kv_pool();
    }
    bool snap_fits(const backend::HostSnap& s) const override { return run_.snap_fits(s); }
    size_t state_bytes() const override { return run_.state_bytes(); }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return run_.kv_row_bytes(); }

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

    void set_draft_anchor(int32_t tok) override { draft_anchor_ = tok; }
    void draft(int m, const float* emb, int nb) override {
        run_.draft(m, backend::table_id(draft_anchor_), emb, nb, draft_toks_, draft_probs_);
    }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override {
        if (!run_.has_dspark() || draft_toks_.empty()) return false;
        tokens = draft_toks_, probs = draft_probs_;
        return true;
    }
    const backend::PassCosts* pass_costs() const override {
        return run_.has_dspark() ? &inkling_dspark_costs() : nullptr;
    }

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
        for (int s = 0; s < run_.seqs(); s++) kv_pool_.set_slot_state(s, run_.slot_active(s), run_.kv_bytes(s), 0);
    }

    Device dev_;
    Weights w_;
    int64_t ctx_;  // before run_: the context run_ is built for
    ink::Runner run_;
    int64_t max_ctx_;
    uint32_t vocab_;
    backend::Info info_;
    backend::Stats stats_;
    backend::KvPool kv_pool_;
    int32_t draft_anchor_ = 0;
    std::vector<int32_t> draft_toks_;
    std::vector<float> draft_probs_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Inkling2LoopModel& m, const backend::CreateOptions& o) {
    return std::make_unique<Inkling2Backend>(m, o);
}

}  // namespace tona::metal
