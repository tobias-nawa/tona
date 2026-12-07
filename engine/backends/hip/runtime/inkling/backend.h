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
    int prefill_chunk() const override { return fwd_->chunk(); }
    void reset() override;
    int64_t pos() const override { return (int64_t)tokens_.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }

    size_t kv_row_bytes() const override { return kv_row_; }

    void set_draft_anchor(int32_t tok) override { draft_anchor_ = tok; }
    const backend::PassCosts* pass_costs() const override;
    void draft(int m, const float* emb, int nb) override;
    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override;

private:
    [[noreturn]] static void unsupported(const char* what);

    const Inkling2LoopModel& m_;
    int64_t max_ctx_;
    std::unique_ptr<Forward> fwd_;
    backend::Stats stats_;
    std::vector<int32_t> tokens_, last_tokens_;
    std::vector<float> logits_;  // [BMAX][vocab_real]
    std::vector<int32_t> draft_toks_;
    std::vector<float> draft_probs_;
    int32_t draft_anchor_ = 0;
    int pending_ = 0;  // tokens run by forward() and not yet committed
    size_t kv_row_ = 0;
};

}  // namespace tona::gpu::inkling
