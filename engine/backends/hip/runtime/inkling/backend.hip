#include <algorithm>
#include <cstring>
#include <format>
#include <stdexcept>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/runtime/inkling/backend.h"
#include "backends/hip/runtime/inkling/dspark.h"

namespace tona::gpu::inkling {

namespace {

constexpr int64_t kReserve = 2LL << 30;  // desktop growth and the program's buffers (docs/hardware/README.md)

// The most positions the caches can hold in the VRAM that is free before the weights go up
int64_t fit_context(const Inkling2LoopModel& m, int64_t wanted, const Gguf* drafter) {
    size_t free_b = 0, total = 0;
    HIPCHECK(hipMemGetInfo(&free_b, &total));
    const int64_t weights = (int64_t)Forward::weight_bytes(m);
    const int64_t drf = drafter ? (int64_t)DSpark::estimate_bytes(*drafter, wanted) : 0;
    const int64_t avail = (int64_t)free_b - weights - Forward::fixed_bytes(m) - drf - kReserve;
    const int64_t fit = avail / Forward::bytes_per_position(m);
    if (fit < 256)
        throw std::runtime_error(
            std::format("Inkling: {:.1f} GiB of VRAM free, not enough for the weights", free_b / 1073741824.0));
    return std::min(wanted, fit);
}

}  // namespace

Backend::Backend(const Inkling2LoopModel& m, int64_t max_ctx, const Gguf* drafter)
    : m_(m), max_ctx_(fit_context(m, max_ctx, drafter)) {
    fwd_ = std::make_unique<Forward>(m, max_ctx_, drafter);
    logits_.resize((size_t)backend::BMAX * m.hp().vocab_real);
    kv_row_ = Forward::bytes_per_position(m);
}

void Backend::unsupported(const char* what) {
    throw std::runtime_error(std::format("Inkling backend: {} is not supported", what));
}

backend::Info Backend::info() const {
    backend::Info i;
    i.name = "hip-gfx1200";
    i.vram_bytes = fwd_->vram_bytes();
    i.kv_bytes = (size_t)max_ctx_ * kv_row_;
    return i;
}

void Backend::use_slot(int s) {
    if (s != 0) unsupported("a second sequence");
}

// One token: decode. Several (a draft from the history to verify): one pass with the logits of every token; the state
// before it is saved, so commit(m) can take back the rejected tokens
const float* Backend::forward(const int32_t* tokens, int nb) {
    if (nb < 1 || nb > backend::BMAX) throw std::runtime_error("Inkling backend: pass width out of range");
    if (pending_ != 0) throw std::logic_error("Inkling backend: forward before the commit of the last pass");
    if ((int64_t)tokens_.size() + nb > max_ctx_) throw std::runtime_error("Inkling backend: context full");
    const size_t V = m_.hp().vocab_real, row = m_.hp().vocab;
    last_tokens_.assign(tokens, tokens + nb);
    if (nb == 1) {
        std::memcpy(logits_.data(), fwd_->step(tokens[0]).data(), V * sizeof(float));
    } else {
        fwd_->save();
        const std::vector<float>& lg = fwd_->verify(tokens, nb);
        for (int i = 0; i < nb; i++) std::memcpy(&logits_[(size_t)i * V], &lg[(size_t)i * row], V * sizeof(float));
    }
    pending_ = nb;
    return logits_.data();
}

const float* Backend::forward_multi(const int* slots, const int* n, int k, const int32_t* tok) {
    if (k != 1 || slots[0] != 0) unsupported("a pass over several sequences");
    return forward(tok, n[0]);
}

// The first m tokens of the pass stay: a shorter commit rolls back the conv state in O(1)
void Backend::commit(int m) {
    if (m < 1 || m > pending_) throw std::logic_error("Inkling backend: commit(m) outside the last pass");
    if (m < pending_) fwd_->rollback(m);
    tokens_.insert(tokens_.end(), last_tokens_.begin(), last_tokens_.begin() + m);
    last_tokens_.clear();
    pending_ = 0;
}

const backend::PassCosts* Backend::pass_costs() const {
    if (!fwd_->has_dspark()) return nullptr;
    static const backend::PassCosts kCosts = [] {
        backend::PassCosts c;
        // Measured on gfx1200 with DSpark Q8_0: decode(1) ~16 ms, verify(4) ~34 ms, verify(8) ~50 ms, draft(4) ~4.2 ms
        const double dp[] = {0.0, 16.0, 24.0, 29.0, 34.0, 38.0, 42.0, 46.0, 50.0};
        for (int i = 0; i <= std::min(backend::BMAX, 8); i++) c.dflash_pass[i] = dp[i];
        c.dflash_drf = 4.2;
        c.dflash_gate = false;
        return c;
    }();
    return &kCosts;
}

void Backend::draft(int m, const float* emb, int nb) {
    if (!fwd_->has_dspark()) unsupported("draft");
    fwd_->draft(m, draft_anchor_, emb, nb, draft_toks_, draft_probs_);
}

bool Backend::draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const {
    if (!fwd_->has_dspark() || draft_toks_.empty()) return false;
    tokens = draft_toks_;
    probs = draft_probs_;
    return true;
}

void Backend::prefill(const int32_t* tokens, int n, std::vector<float>* nll) {
    if (pending_ != 0) throw std::logic_error("Inkling backend: prefill before the commit of the last pass");
    if ((int64_t)tokens_.size() + n > max_ctx_) throw std::runtime_error("Inkling backend: context full");
    fwd_->prefill(tokens, n, nll);
    tokens_.insert(tokens_.end(), tokens, tokens + n);
}

void Backend::reset() {
    (*fwd_).reset();
    tokens_.clear();
    last_tokens_.clear();
    pending_ = 0;
}

}  // namespace tona::gpu::inkling
