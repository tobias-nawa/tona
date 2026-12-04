#include <algorithm>
#include <cstring>
#include <format>
#include <stdexcept>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/runtime/inkling/backend.h"
#include "backends/hip/runtime/inkling/dspark.h"
#include "backends/hip/runtime/inkling/vram_plan.h"
#include "core/memory/budget.h"
#include "core/memory/priority.h"

namespace tona::gpu::inkling {

namespace {

VramPlan make_vram_plan(const Inkling2LoopModel& m, int64_t wanted, const Gguf* drafter) {
    size_t free_b = 0, total = 0;
    HIPCHECK(hipMemGetInfo(&free_b, &total));
    int64_t free_vram = (int64_t)free_b;
    const double cap_gb = backend::vram_limit_gb();
    if (cap_gb > 0.0) free_vram = std::min(free_vram, (int64_t)(cap_gb * 1e9));
    const int64_t total_w = (int64_t)Forward::weight_bytes(m);
    const int64_t exp_w = (int64_t)Forward::expert_weight_bytes(m);
    const int64_t drf = drafter ? (int64_t)DSpark::estimate_bytes(*drafter, wanted) : 0;
    double host_ram = backend::free_ram_bytes();
    if (const double ram_cap = backend::ram_limit_gb(); ram_cap > 0.0) host_ram = std::min(host_ram, ram_cap * 1e9);
    const int64_t headroom = 1024ll << 20;
    const int64_t free_host = host_ram > (double)headroom ? (int64_t)host_ram - headroom : 1;
    return plan_vram({free_vram, backend::vram_reserve_bytes(backend::priority()), total_w - exp_w, exp_w,
                      Forward::fixed_bytes(m), drf, Forward::bytes_per_position(m), wanted, (int)m.hp().n_expert,
                      free_host});
}

}  // namespace

Backend::Backend(const Inkling2LoopModel& m, int64_t max_ctx, const Gguf* drafter) : m_(m), max_ctx_(0) {
    const VramPlan plan = make_vram_plan(m, max_ctx, drafter);
    max_ctx_ = plan.max_ctx;
    fwd_ = std::make_unique<Forward>(m, max_ctx_, drafter, plan.vram_experts_per_layer);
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
    i.pinned_bytes = fwd_->host_bytes();
    i.kv_bytes = (size_t)max_ctx_ * kv_row_;
    i.expert_slots = fwd_->vram_experts();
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
        fwd_->mark_verify_pos();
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
        // Measured on gfx1200 with DSpark Q8_0 (research/measurements/2026-12-05-inkling2-hip-fusions-9060xt.md)
        const double dp[] = {0.0, 14.6, 18.0, 20.9, 23.4, 26.2, 28.6, 30.8, 33.1};
        for (int i = 0; i <= std::min(backend::BMAX, 8); i++) c.dflash_pass[i] = dp[i];
        c.dflash_drf = 2.5;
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
