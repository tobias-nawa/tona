#include <algorithm>
#include <cstring>
#include <format>
#include <stdexcept>

#include "gpu/forward_util.h"
#include "gpu/inkling/backend.h"

namespace tona::gpu::inkling {

namespace {

constexpr int64_t kReserve = 2LL << 30;  // desktop growth and the program's buffers (docs/hardware/README.md)

// The most positions the caches can hold in the VRAM that is free before the weights go up
int64_t fit_context(const Inkling2LoopModel& m, int64_t wanted) {
    size_t free_b = 0, total = 0;
    HIPCHECK(hipMemGetInfo(&free_b, &total));
    const int64_t weights = (int64_t)Forward::weight_bytes(m);
    const int64_t avail = (int64_t)free_b - weights - Forward::fixed_bytes(m) - kReserve;
    const int64_t fit = avail / Forward::bytes_per_position(m);
    if (fit < 256)
        throw std::runtime_error(
            std::format("Inkling: {:.1f} GiB of VRAM free, not enough for the weights", free_b / 1073741824.0));
    return std::min(wanted, fit);
}

}  // namespace

Backend::Backend(const Inkling2LoopModel& m, int64_t max_ctx) : m_(m), max_ctx_(fit_context(m, max_ctx)) {
    fwd_ = std::make_unique<Forward>(m, max_ctx_);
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

const float* Backend::forward(const int32_t* tokens, int nb) {
    if (nb < 1 || nb > backend::BMAX) throw std::runtime_error("Inkling backend: pass width out of range");
    if (pending_ != 0) throw std::logic_error("Inkling backend: forward before the commit of the last pass");
    if ((int64_t)tokens_.size() + nb > max_ctx_) throw std::runtime_error("Inkling backend: context full");
    const size_t V = m_.hp().vocab_real;
    last_tokens_.assign(tokens, tokens + nb);
    for (int i = 0; i < nb; i++) {
        const std::vector<float>& lg = fwd_->step(tokens[i]);
        std::memcpy(&logits_[(size_t)i * V], lg.data(), V * sizeof(float));
        pending_++;
    }
    return logits_.data();
}

const float* Backend::forward_multi(const int* slots, const int* n, int k, const int32_t* tok) {
    if (k != 1 || slots[0] != 0) unsupported("a pass over several sequences");
    return forward(tok, n[0]);
}

// The model has no rollback: a pass is committed whole (no drafter proposes tokens that could be rejected)
void Backend::commit(int m) {
    if (m != pending_) throw std::logic_error("Inkling backend: commit(m) must take the whole pass (no rollback)");
    tokens_.insert(tokens_.end(), last_tokens_.begin(), last_tokens_.end());
    last_tokens_.clear();
    pending_ = 0;
}

void Backend::prefill(const int32_t* tokens, int n, std::vector<float>* nll) {
    if (nll) unsupported("prefill with log-likelihoods");
    for (int i = 0; i < n; i += backend::BMAX) {
        const int nb = std::min(backend::BMAX, n - i);
        forward(tokens + i, nb);
        commit(nb);
    }
}

void Backend::reset() {
    fwd_->reset();
    tokens_.clear();
    last_tokens_.clear();
    pending_ = 0;
}

}  // namespace tona::gpu::inkling
