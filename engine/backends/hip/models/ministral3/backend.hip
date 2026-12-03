#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/models/ministral3/backend.h"
#include "backends/hip/models/ministral3/forward.h"
#include "core/host_logits.h"

namespace tona::gpu::ministral3 {

namespace {

constexpr int64_t kReserveBytes = 1536LL << 20;  // desktop + runtime headroom
constexpr int64_t kScratchBytes = 192LL << 20;   // scratch + Q8 + prefill f16 buffers

int64_t fit_context(const Mistral3Model& m, int64_t wanted) {
    size_t free_b = 0, total = 0;
    HIPCHECK(hipMemGetInfo(&free_b, &total));
    const int64_t fixed = (int64_t)Forward::weight_bytes(m) + kScratchBytes + kReserveBytes;
    const int64_t avail = (int64_t)free_b - fixed;
    const int64_t row = (int64_t)Forward::kv_row_bytes(m.hp());
    const int64_t fit = avail > 0 ? avail / row : 0;
    if (fit < 256) throw std::runtime_error("HIP mistral3: insufficient VRAM for weights and minimum context");
    const int64_t cap = std::min<int64_t>(fit, (int64_t)m.hp().native_context);
    return wanted > 0 ? std::min(wanted, cap) : cap;
}

class Mistral3HipBackend final : public backend::Backend {
public:
    Mistral3HipBackend(const Mistral3Model& m, int64_t max_ctx)
        : h_(m.hp()), max_ctx_(fit_context(m, max_ctx)), fw_(std::make_unique<Forward>(m, max_ctx_)) {
        logits_.resize((size_t)backend::BMAX * h_.vocab);
        info_.name = "hip-gfx1200";
        info_.vram_bytes = fw_->vram_bytes();
        info_.kv_bytes = (size_t)max_ctx_ * fw_->kv_row_bytes();
    }

    backend::Info info() const override { return info_; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        if (nb < 1 || nb > backend::BMAX) throw std::logic_error("HIP mistral3: pass width out of range");
        if (pos() + nb > max_ctx_) throw std::runtime_error("HIP mistral3: context length exceeded");
        pending_.assign(tokens, tokens + nb);
        fw_->run(tokens, nb, nb, logits_.data());
        stats_.launches += nb;
        return logits_.data();
    }

    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        if (k != 1 || slots[0] != 0) throw std::logic_error("HIP mistral3: one sequence only");
        return forward(tok, n[0]);
    }

    void commit(int m) override {
        const int nb = (int)pending_.size();
        if (m < 1 || m > nb) throw std::logic_error("HIP mistral3: commit out of range");
        if (m < nb) fw_->set_pos(pos() + m);
        tokens_.insert(tokens_.end(), pending_.begin(), pending_.begin() + m);
        pending_.clear();
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (n <= 0) return;
        if (pos() + n > max_ctx_) throw std::runtime_error("HIP mistral3: context length exceeded");
        if (nll) nll->assign((size_t)n - 1, 0.0f);
        const int chunk = nll ? 64 : kM3PrefillChunk;
        std::vector<float> buf;
        if (nll) buf.resize((size_t)chunk * h_.vocab);
        for (int i = 0; i < n; i += chunk) {
            const int c = std::min(chunk, n - i);
            fw_->run(tokens + i, c, nll ? c : 0, nll ? buf.data() : nullptr);
            for (int t = 0; nll && t < c && i + t + 1 < n; ++t) {
                (*nll)[(size_t)i + (size_t)t] =
                    (float)backend::neg_log_p(buf.data() + (size_t)t * h_.vocab, h_.vocab, tokens[i + t + 1]);
            }
            tokens_.insert(tokens_.end(), tokens + i, tokens + i + c);
        }
    }

    int prefill_chunk() const override { return kM3PrefillChunk; }

    void reset() override {
        (*fw_).reset();
        tokens_.clear();
        pending_.clear();
        has_saved_ = false;
        snap_tokens_.clear();
    }
    void recover() override { reset(); }
    int64_t pos() const override { return (int64_t)tokens_.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }

    void save_state() override {
        has_saved_ = true;
        snap_tokens_ = tokens_;
    }
    void load_state() override {
        if (!has_saved_) throw std::logic_error("HIP mistral3: load_state without save_state");
        tokens_ = snap_tokens_;
        fw_->set_pos((int64_t)tokens_.size());
        pending_.clear();
    }
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }

    void stash(backend::HostSnap& s) const override {
        if (!has_saved_) throw std::logic_error("HIP mistral3: stash without save_state");
        s.pos = (int64_t)snap_tokens_.size();
        s.tokens = snap_tokens_;
        s.state.clear();
        s.kv.resize((size_t)s.pos * fw_->kv_row_bytes());
        fw_->export_kv(s.kv.data(), s.pos);
        s.dring.clear();
        s.pool.clear();
    }
    size_t stash_bytes() const override { return has_saved_ ? snap_tokens_.size() * fw_->kv_row_bytes() : 0; }
    void unstash(const backend::HostSnap& s) override {
        if (!snap_fits(s)) throw std::runtime_error("HIP mistral3: incompatible snapshot");
        fw_->import_kv(s.kv.data(), s.pos);
        tokens_ = snap_tokens_ = s.tokens;
        fw_->set_pos(s.pos);
        has_saved_ = true;
        pending_.clear();
    }
    bool snap_fits(const backend::HostSnap& s) const override {
        return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == (size_t)s.pos && s.state.empty() &&
               s.kv.size() == (size_t)s.pos * fw_->kv_row_bytes();
    }
    size_t state_bytes() const override { return 0; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return fw_->kv_row_bytes(); }

    int seqs() const override { return 1; }
    int slot() const override { return 0; }
    void use_slot(int s) override {
        if (s != 0) throw std::logic_error("HIP mistral3: one sequence only");
    }

    void draft(int, const float*, int) override { unsupported("DFlash"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return false; }
    backend::MtpPick mtp_fill(int32_t) override { unsupported("MTP"); }
    backend::MtpPick mtp_step(int32_t) override { unsupported("MTP"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { unsupported("MTP"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    [[noreturn]] static void unsupported(const char* what) {
        throw std::runtime_error(std::string("HIP mistral3: ") + what + " is not supported");
    }

    const Mistral3Hparams& h_;
    int64_t max_ctx_ = 0;
    std::unique_ptr<Forward> fw_;
    std::vector<float> logits_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    bool has_saved_ = false;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Mistral3Model& m, int64_t max_ctx) {
    return std::make_unique<Mistral3HipBackend>(m, max_ctx);
}

}  // namespace tona::gpu::ministral3
