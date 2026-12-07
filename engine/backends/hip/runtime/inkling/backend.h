// backend::Backend for Inkling-2-Mini over gpu::inkling::Forward: what the generator and the server need to serve a
// chat. One sequence with optional DSpark drafter. A pass of several tokens saves the convolution states and rolls back
// on commit(m) < nb; save_state/load_state keep the prompt-end conv histories and local KV rings in host RAM (zero
// extra VRAM) so follow-up turns reuse the cached prefix cleanly, and stash/unstash also export the global KV rows.
#pragma once

#include <memory>
#include <vector>

#include "backends/hip/runtime/inkling/forward.h"
#include "core/backend.h"

namespace tona::gpu::inkling {

class Backend final : public backend::Backend {
public:
    // max_ctx: the context asked for; the backend keeps what the VRAM left after the weights allows (see max_ctx())
    Backend(const Inkling2LoopModel& m, int64_t max_ctx, const Gguf* drafter = nullptr);

    backend::Info info() const override;
    const backend::Stats& stats() const override { return stats_; }
    const float* forward(const int32_t* tokens, int nb) override;
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override;
    void commit(int m) override;
    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override;
    int prefill_chunk() const override { return fwd_->chunk(); }
    void reset() override;
    void recover() override { reset(); }
    int64_t pos() const override { return (int64_t)tokens_.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }

    void save_state() override;
    void load_state() override;
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }
    void stash(backend::HostSnap& s) const override;
    size_t stash_bytes() const override;
    void unstash(const backend::HostSnap& s) override;
    bool snap_fits(const backend::HostSnap& s) const override;
    size_t state_bytes() const override;
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return kv_row_; }

    int seqs() const override { return 1; }
    int slot() const override { return 0; }
    void use_slot(int s) override;

    void set_draft_anchor(int32_t tok) override { draft_anchor_ = tok; }
    const backend::PassCosts* pass_costs() const override;
    void draft(int m, const float* emb, int nb) override;
    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override;
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return false; }
    backend::MtpPick mtp_fill(int32_t) override { unsupported("mtp_fill"); }
    backend::MtpPick mtp_step(int32_t) override { unsupported("mtp_step"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { unsupported("mtp_step_multi"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    [[noreturn]] static void unsupported(const char* what);

    const Inkling2LoopModel& m_;
    int64_t max_ctx_;
    std::unique_ptr<Forward> fwd_;
    backend::Stats stats_;
    std::vector<int32_t> tokens_, snap_tokens_, last_tokens_;
    backend::Bytes saved_state_;
    std::vector<float> logits_;  // [BMAX][vocab_real]
    std::vector<int32_t> draft_toks_;
    std::vector<float> draft_probs_;
    size_t kv_row_ = 0;
    int32_t draft_anchor_ = 0;
    int pending_ = 0;  // tokens run by forward() and not yet committed
    bool has_saved_ = false;
};

}  // namespace tona::gpu::inkling
