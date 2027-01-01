// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/models/granite_docling/backend.h"
#include "backends/hip/models/granite_docling/forward.h"
#include "backends/hip/models/granite_docling/plan.h"
#include "backends/hip/platform/hip_device.h"
#include "backends/hip/platform/runtime_probe.h"
#include "backends/hip/platform/vram_sysfs.h"
#include "backends/hip/platform/vram_tick.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/memory_refusal.h"
#include "core/memory/priority.h"
#include "core/memory/vram_reserve.h"

namespace tona::gpu::granite_docling {

namespace {

int64_t fit_context(const GraniteDoclingModel& m, int64_t wanted) {
    load_runtime_and_report();                 // the code objects take VRAM at the first launch: plan after it
    const VramSysfs card = vram_info_sysfs();  // all programs counted
    const int64_t free_b = card.free, total = card.total;
    int64_t free_vram = free_b;
    if (const double cap_gb = backend::vram_limit_gb(); cap_gb > 0.0)
        free_vram = std::min(free_vram, (int64_t)(cap_gb * 1e9));
    const auto rcfg = backend::VramReserveConfig::from_env(backend::priority(), total);
    const int64_t reserve = backend::startup_vram_reserve_bytes(rcfg, free_b, 0);
    const size_t weight_b = gd_decoder_weight_bytes(m, kMatvecReadPad);
    const size_t vision_extra =
        m.has_vision_weights() ? gd_vision_weight_bytes(m) + gd_vision_scratch_bytes(m.hp().vision) : 0;
    const int64_t ctx = gd_fit_context(m.hp(), free_vram, reserve, weight_b, wanted, vision_extra);
    if (ctx < kMinContext) {
        backend::MemoryRefusal r;
        r.model = "Granite Docling";
        r.needed_bytes = (int64_t)(weight_b + vision_extra + gd_scratch_bytes(m.hp(), 512, true)) +
                         kMinContext * (int64_t)gd_kv_row_bytes(m.hp());
        r.reserve_bytes = reserve;
        r.free_bytes = free_vram;
        r.total_bytes = (int64_t)total;
        r.held_by_others = std::max<int64_t>(0, total - free_b);  // sysfs counts every program
        throw std::runtime_error(backend::memory_refusal_text(r));
    }
    return ctx;
}

class GraniteDoclingHipBackend final : public backend::Backend {
public:
    GraniteDoclingHipBackend(const GraniteDoclingModel& m, int64_t max_ctx)
        : h_(m.hp()), max_ctx_(fit_context(m, max_ctx)), fw_(std::make_unique<Forward>(m, max_ctx_)) {
        logits_.resize((size_t)backend::BMAX * h_.vocab);
        info_.name = hip_arch_name();
        info_.vram_bytes = fw_->vram_bytes();
        info_.kv_bytes = (size_t)max_ctx_ * fw_->kv_row_bytes();
        info_.kv_format = "F16";  // the cache is __half/_Float16 (forward alloc, sizeof in export_kv)
        vram_tick_.init(static_cast<size_t>(std::max<int64_t>(0, vram_info_sysfs().total)));
    }

    backend::Info info() const override { return info_; }
    bool needs_warm_up() const override { return true; }
    bool vram_tick() override { return vram_tick_.tick(info_.vram_bytes, hipStreamQuery(nullptr) == hipSuccess); }
    bool take_park_request() override { return vram_tick_.take_park_request(); }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        if (nb < 1 || nb > backend::BMAX) throw std::logic_error("HIP granite_docling: pass width out of range");
        if (pos() + nb > max_ctx_) throw std::runtime_error("HIP granite_docling: context length exceeded");
        if (!pending_.empty()) {
            fw_->set_pos(static_cast<int64_t>(tokens_.size()));
            pending_.clear();
        }
        fw_->run(tokens, nb, nb, logits_.data());
        pending_.assign(tokens, tokens + nb);
        stats_.launches += nb;
        return logits_.data();
    }

    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        if (k != 1 || slots[0] != 0) throw std::logic_error("HIP granite_docling: one sequence only");
        return forward(tok, n[0]);
    }

    void commit(int m) override {
        const int nb = (int)pending_.size();
        if (m < 1 || m > nb) throw std::logic_error("HIP granite_docling: commit out of range");
        if (m < nb) fw_->set_pos(pos() + m);
        tokens_.insert(tokens_.end(), pending_.begin(), pending_.begin() + m);
        pending_.clear();
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (n <= 0) return;
        if (pos() + n > max_ctx_) throw std::runtime_error("HIP granite_docling: context length exceeded");
        if (nll) backend::check_prompt_ids(tokens, n, h_.vocab, true, "HIP granite_docling prefill");
        if (!pending_.empty()) {
            fw_->set_pos(static_cast<int64_t>(tokens_.size()));
            pending_.clear();
        }
        if (nll) nll->assign((size_t)n - 1, 0.0f);
        const int chunk = nll ? 64 : fw_->prefill_chunk();
        std::vector<float> buf;
        if (nll) buf.resize((size_t)chunk * h_.vocab);
        for (int i = 0; i < n; i += chunk) {
            throw_if_prefill_aborted();
            const int c = std::min(chunk, n - i);
            fw_->run(tokens + i, c, nll ? c : 0, nll ? buf.data() : nullptr);
            for (int t = 0; nll && t < c && i + t + 1 < n; ++t) {
                if (backend::is_virtual_token(tokens[i + t + 1])) continue;  // image row: no logit target
                (*nll)[(size_t)i + (size_t)t] =
                    (float)backend::neg_log_p(buf.data() + (size_t)t * h_.vocab, h_.vocab, tokens[i + t + 1]);
            }
            tokens_.insert(tokens_.end(), tokens + i, tokens + i + c);
        }
    }

    int prefill_chunk() const override { return fw_->prefill_chunk(); }
    bool set_image_rows(const backend::ImageRows* rows) override { return fw_->set_image_rows(rows); }

    void reset() override {
        (*fw_).reset();
        tokens_.clear();
        pending_.clear();
        has_saved_ = false;
        snap_tokens_.clear();
    }
    int64_t pos() const override { return (int64_t)tokens_.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }

    void save_state() override {
        if (!pending_.empty()) throw std::logic_error("HIP granite_docling: save_state with uncommitted pass");
        has_saved_ = true;
        snap_tokens_ = tokens_;
    }
    void load_state() override {
        if (!has_saved_) throw std::logic_error("HIP granite_docling: load_state without save_state");
        tokens_ = snap_tokens_;
        fw_->set_pos((int64_t)tokens_.size());
        pending_.clear();
    }
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }

    void stash(backend::HostSnap& s) const override {
        if (!has_saved_) throw std::logic_error("HIP granite_docling: stash without save_state");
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
        if (!snap_fits(s)) throw std::runtime_error("HIP granite_docling: incompatible snapshot");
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
    size_t kv_row_bytes() const override { return fw_->kv_row_bytes(); }

private:
    const GraniteDoclingHparams& h_;
    int64_t max_ctx_ = 0;
    std::unique_ptr<Forward> fw_;
    std::vector<float> logits_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    bool has_saved_ = false;
    HipVramTicker vram_tick_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const GraniteDoclingModel& m, int64_t max_ctx) {
    return std::make_unique<GraniteDoclingHipBackend>(m, max_ctx);
}

}  // namespace tona::gpu::granite_docling
