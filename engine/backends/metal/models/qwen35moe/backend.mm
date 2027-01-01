// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Backend of qwen35moe (Ornith) on Metal: passes of up to BMAX tokens, TONA_SEQS slots, save points and stashes,
// prefill in chunks, the MTP layer inside the model file (TONA_NO_MTP=1 leaves it out). Not yet: DFlash (throws, as the
// interface allows, docs/backends/README.md#interface-contract).
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "backends/metal/auto_ctx.h"
#include "backends/metal/host_math.h"
#include "backends/metal/metal.h"
#include "backends/metal/models/qwen35moe/runner.h"
#include "backends/metal/pool_check.h"
#include "backends/metal/slot_kv.h"
#include "backends/metal/switches.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/kv_pool.h"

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
int chunk_from_env(uint64_t working_set) {
    const int def = metal_prefill_chunk(working_set, 2048);
    return (int)std::clamp<int64_t>(env::integer("TONA_PREFILL_CHUNK", def) / 32 * 32, 0, 4096);
}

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
          plan_(start_plan(
              dev_, {"Ornith", (int64_t)w_.mapped_bytes(), o.max_ctx, seqs_from_env()},
              [&](int64_t c) { return std::make_unique<q35::Runner>(dev_, w_, m, c, seqs_from_env(), env_chunk()); },
              [](const q35::Runner& r) { return r.slot_held(0); })),
          run_(dev_, w_, m, plan_.ctx, seqs_from_env(), env_chunk()),
          max_ctx_(plan_.ctx),
          vocab_(m.hp().vocab),
          hidden_(m.hp().d),
          mrope_ok_(m.hp().rope_sections[0] == 11 && m.hp().rope_sections[1] == 11 && m.hp().rope_sections[2] == 10) {
        if (o.drafter || !o.feat_layers.empty()) unsupported("the DFlash drafter");
        if (o.mtp) unsupported("an MTP head file");
        dev_.keepalive_reads(w_.buffers());
        info_.name = device_name(dev_.dev());
        run_.set_mapped((int64_t)w_.mapped_bytes());
        run_.set_seq_step(plan_.seq_step);
        info_.vram_bytes = w_.mapped_bytes() + run_.planned_bytes();
        info_.unified_heap_bytes = run_.planned_bytes();
        // The MTP layer's K and V are one more attention layer per slot
        const uint64_t kv_row = run_.layout().kv_row() + (run_.has_mtp() ? 2 * run_.layout().kv : 0);
        // One conversation at the full context, plus further slots when the plan reserves them (second_chat.h)
        const uint64_t rec = 3 * run_.layout().recurrent;
        const uint64_t extra = plan_.seq_step > 0 ? (run_.seqs() - 1) * (rec + run_.first_cells(1) * kv_row) : 0;
        info_.kv_bytes = rec + max_ctx_ * kv_row + extra;
        info_.kv_format = run_.layout().kv_format;
        refuse_if_pool_short({"Ornith", (int64_t)info_.vram_bytes, (int64_t)dev_.dev().recommendedMaxWorkingSetSize,
                              dev_.others_in_use(), max_ctx_, (int64_t)kv_row});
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

    bool set_image_rows(const backend::ImageRows* rows) override {
        if (rows && (rows->width != static_cast<int>(hidden_) || !mrope_ok_)) return false;
        run_.set_image_rows(rows);
        return true;
    }

    // With TONA_PREFILL_CHUNK=0 decode passes of up to BMAX tokens, all accepted, so no backup
    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (nll) backend::check_prompt_ids(tokens, n, vocab_, run_.image_rows() != nullptr, "Metal qwen35moe prefill");
        run_.set_stop(&prefill_abort());
        if (run_.chunk() > 0) {
            run_.prefill(tokens, n, nll);
            if (run_.has_mtp())
                counted({});  // the prompt's MTP entries count in the stats at once, not at the next fill
            sync_kv_pool();
            return;
        }
        if (run_.image_rows() && std::any_of(tokens, tokens + n, backend::is_virtual_token))
            throw std::runtime_error("Metal qwen35moe: a prompt with images needs chunked prefill");
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        const int slot = run_.slot();
        for (int i = 0; i < n; i += q35::BMAX) {
            throw_if_prefill_aborted();
            const int nb = std::min(q35::BMAX, n - i);
            const float* lg = run_.forward(&slot, &nb, 1, tokens + i, false);
            for (int t = 0; nll && t < nb && i + t + 1 < n; t++)
                (*nll)[i + t] = (float)backend::neg_log_p(lg + (size_t)t * vocab_, vocab_, tokens[i + t + 1]);
            run_.commit(nb);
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
    // The file is written through a small buffer: K0, V0, K1, V1, ... in the order stash() copies them (runner.mm)
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override {
        return std::vector<size_t>(2 * (size_t)run_.layout().n_attn, run_.layout().kv);
    }
    void stash_head(backend::HostSnap& s) const override { run_.stash_head(s); }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t, uint8_t*) const override {
        return run_.stash_kv_rows(plane, row0);  // shared memory: the rows are read where they are, no copy
    }
    void unstash(const backend::HostSnap& s) override {
        run_.unstash(s);
        sync_kv_pool();
    }
    bool snap_fits(const backend::HostSnap& s) const override { return run_.snap_fits(s); }
    size_t state_bytes() const override { return run_.layout().recurrent + 4; }
    size_t dring_bytes() const override { return run_.mtp_part_bytes(); }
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

    void draft(int, const float*, int) override { unsupported("the DFlash drafter"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return run_.has_mtp(); }
    const backend::PassCosts* pass_costs() const override { return &ornith_pass_costs(); }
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
    backend::MtpPick counted(backend::MtpPick p) {
        stats_.mtp_passes = run_.mtp_passes(), stats_.mtp_stale = run_.mtp_stale();
        stats_.mtp_dyn = run_.mtp_vocab().loaded();
        return p;
    }

    void sync_kv_pool() {
        const size_t row = run_.layout().kv_row() + (run_.has_mtp() ? 2 * run_.layout().kv : 0);
        for (int s = 0; s < run_.seqs(); s++) {
            const bool act = run_.slot_active(s);
            kv_pool_.set_slot_state(s, act, act ? static_cast<size_t>(run_.kv_cap(s)) * row : 0, 0);
        }
    }

    int env_chunk() const { return chunk_from_env(dev_.dev().recommendedMaxWorkingSetSize); }

    Device dev_;
    Weights w_;
    StartPlan plan_;  // before run_: the context run_ is built for and the further conversations' first step
    q35::Runner run_;
    int64_t max_ctx_;
    uint32_t vocab_;
    uint32_t hidden_;
    bool mrope_ok_ = false;
    backend::KvPool kv_pool_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Qwen35MoeModel& m, const backend::CreateOptions& o) {
    return std::make_unique<Qwen35Backend>(m, o);
}

}  // namespace tona::metal
