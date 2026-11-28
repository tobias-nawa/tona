// CUDA Backend implementation of tona::backend::Backend for resident qwen35moe (M1).
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "backend/cuda/cuda.h"
#include "backend/cuda/device.h"
#include "backend/cuda/plan.h"
#include "backend/cuda/runner.h"
#include "backend/cuda/weights.h"
#include "backend/env.h"
#include "backend/host_logits.h"

namespace tona::cuda {

namespace {

[[noreturn]] void unsupported(const char* what) {
    throw std::runtime_error(std::string("CUDA backend: ") + what + " is not supported yet");
}

int seqs_from_env() { return static_cast<int>(std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, backend::SMAX)); }

class CudaBackend final : public backend::Backend {
public:
    CudaBackend(const Qwen35MoeModel& m, const backend::CreateOptions& o)
        : dev_(init_device()), max_ctx_(o.max_ctx), vocab_(m.hp().vocab) {
        if (o.drafter || !o.feat_layers.empty()) unsupported("the DFlash drafter");
        if (o.mtp) unsupported("external MTP head");
        const int seqs = seqs_from_env();
        const SeqLayout sl = compute_seq_layout(m.hp());
        const VramPlan vp = plan_resident_vram(m.plan(), sl, max_ctx_, seqs, dev_.free_vram);
        if (!vp.fits) {
            throw std::runtime_error("CUDA backend: resident model requires " +
                                     std::to_string(vp.total_bytes / (1024 * 1024)) + " MiB VRAM, only " +
                                     std::to_string(vp.usable_bytes / (1024 * 1024)) + " MiB usable");
        }
        w_ = std::make_unique<Weights>(m);
        run_ = std::make_unique<Runner>(dev_, *w_, m, max_ctx_, seqs);
        info_.name = dev_.arch_name;
        info_.vram_bytes = w_->total_bytes() + run_->allocated_bytes();
        info_.kv_bytes = static_cast<size_t>(seqs) * (3 * sl.recurrent + static_cast<size_t>(max_ctx_) * sl.kv_row());
    }

    backend::Info info() const override { return info_; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        const int s = run_->slot();
        return forward_multi(&s, &nb, 1, tokens);
    }

    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        const float* lg = run_->forward(slots, n, k, tok, true);
        stats_.launches += k;
        if (k > 1) stats_.multi_passes += 1;
        stats_.nan_rows = run_->router_nans();
        stats_.nan_reported = run_->nan_reported();
        return lg;
    }

    void commit(int m) override { run_->commit(m); }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        const int s = run_->slot();
        for (int i = 0; i < n; i += backend::BMAX) {
            const int nb = std::min(backend::BMAX, n - i);
            const float* lg = run_->forward(&s, &nb, 1, tokens + i, false);
            for (int t = 0; nll && t < nb && i + t + 1 < n; ++t) {
                (*nll)[i + t] = static_cast<float>(
                    backend::neg_log_p(lg + static_cast<size_t>(t) * vocab_, vocab_, tokens[i + t + 1]));
            }
            run_->commit(nb);
        }
    }

    int prefill_chunk() const override { return 0; }
    void reset() override { run_->reset(); }
    void recover() override { run_->recover(); }
    int64_t pos() const override { return run_->cur().pos; }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return run_->cur().tokens; }

    void save_state() override { run_->save_state(); }
    void load_state() override { run_->load_state(); }
    bool has_state() const override { return run_->cur().has_saved; }
    const std::vector<int32_t>& snap_tokens() const override { return run_->cur().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return run_->at(s).snap_tokens; }
    void stash(backend::HostSnap& s) const override { run_->stash(s); }
    size_t stash_bytes() const override { return run_->stash_bytes(); }
    void unstash(const backend::HostSnap& s) override { run_->unstash(s); }
    bool snap_fits(const backend::HostSnap& s) const override { return run_->snap_fits(s); }
    size_t state_bytes() const override { return run_->layout().recurrent; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return run_->layout().kv_row(); }

    int seqs() const override { return run_->seqs(); }
    int slot() const override { return run_->slot(); }
    void use_slot(int s) override { run_->use_slot(s); }

    void draft(int, const float*, int) override { unsupported("the DFlash drafter"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return false; }
    backend::MtpPick mtp_fill(int32_t) override { unsupported("MTP head"); }
    backend::MtpPick mtp_step(int32_t) override { unsupported("MTP head"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { unsupported("MTP head"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    DeviceInfo dev_;
    int64_t max_ctx_ = 0;
    uint32_t vocab_ = 0;
    std::unique_ptr<Weights> w_;
    std::unique_ptr<Runner> run_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

bool probe(std::string& why) {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        why = cudaGetErrorString(err);
        return false;
    }
    if (count <= 0) {
        why = "no CUDA device";
        return false;
    }
    return true;
}

std::set<uint32_t> weight_types() { return supported_weight_types(); }

std::unique_ptr<backend::Backend> create(const Qwen35MoeModel& m, const backend::CreateOptions& o) {
    return std::make_unique<CudaBackend>(m, o);
}

}  // namespace tona::cuda
