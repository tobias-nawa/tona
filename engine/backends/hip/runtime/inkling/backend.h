// backend::Backend for Inkling-2-Mini over gpu::inkling::Forward: what the generator and the server need to serve a
// chat. One sequence, no drafter. A pass of several tokens (a draft from the history) saves the convolution states and
// is taken back by commit(m) with m < nb (the tokens before m are computed again); the state cannot be stashed or
// restored (has_state() is false), so a request whose prompt does not continue the running conversation starts from
// position 0. The prompt goes through Forward::prefill in chunks, the last token and decode through
// forward().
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
    int prefill_chunk() const override { return Forward::kChunk; }
    void reset() override;
    void recover() override { reset(); }
    int64_t pos() const override { return (int64_t)tokens_.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }

    void save_state() override {}
    void load_state() override { unsupported("load_state"); }
    bool has_state() const override { return false; }
    const std::vector<int32_t>& snap_tokens() const override { return none_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return none_; }
    void stash(backend::HostSnap&) const override { unsupported("stash"); }
    size_t stash_bytes() const override { return 0; }
    void unstash(const backend::HostSnap&) override { unsupported("unstash"); }
    bool snap_fits(const backend::HostSnap&) const override { return false; }
    size_t state_bytes() const override { return 0; }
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
    std::vector<int32_t> tokens_, none_, last_tokens_;
    std::vector<float> logits_;  // [BMAX][vocab_real]
    std::vector<int32_t> draft_toks_;
    std::vector<float> draft_probs_;
    int32_t draft_anchor_ = 0;
    int pending_ = 0;  // tokens run by forward() and not yet committed
    size_t kv_row_ = 0;
};

}  // namespace tona::gpu::inkling
