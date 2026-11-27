// The Backend of nemotron_h_moe (Bolt) on Metal: passes of up to BMAX tokens, TONA_SEQS slots, save points and
// stashes, prefill in chunks. Bolt has no MTP layer; DFlash is not supported (both throw or report none, as the
// interface allows, docs/backends/README.md#interface-contract). The structure follows arch/qwen35moe/backend.mm.
#include <algorithm>
#include <stdexcept>
#include <string>

#include "backend/env.h"
#include "backend/host_logits.h"
#include "backend/metal/arch/nemotron_h/runner.h"
#include "backend/metal/metal.h"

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

class NemotronHBackend final : public backend::Backend {
public:
    NemotronHBackend(const NemotronHMoeModel& m, const backend::CreateOptions& o)
        : w_(dev_, m.gguf()),
          run_(dev_, w_, m, o.max_ctx, seqs_from_env(), chunk_from_env()),
          max_ctx_(o.max_ctx),
          vocab_(m.hp().vocab) {
        if (o.drafter || !o.feat_layers.empty()) unsupported("the DFlash drafter");
        if (o.mtp) unsupported("an MTP head file");
        dev_.keepalive_reads(w_.buffers());
        info_.name = device_name(dev_.dev());
        info_.vram_bytes = w_.mapped_bytes() + dev_.allocated();
        info_.kv_bytes = run_.seqs() * (3 * run_.layout().recurrent + max_ctx_ * run_.layout().kv_row());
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
        for (int i = 0; i < n; i += nh::BMAX) {
            const int nb = std::min(nh::BMAX, n - i);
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
    bool has_mtp() const override { return false; }
    backend::MtpPick mtp_fill(int32_t) override { unsupported("the MTP layer"); }
    backend::MtpPick mtp_step(int32_t) override { unsupported("the MTP layer"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { unsupported("the MTP layer"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    Device dev_;
    Weights w_;
    nh::Runner run_;
    int64_t max_ctx_;
    uint32_t vocab_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const NemotronHMoeModel& m, const backend::CreateOptions& o) {
    return std::make_unique<NemotronHBackend>(m, o);
}

}  // namespace tona::metal
