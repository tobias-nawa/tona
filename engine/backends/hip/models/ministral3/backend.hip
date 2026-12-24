// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/models/ministral3/backend.h"
#include "backends/hip/models/ministral3/forward.h"
#include "backends/hip/platform/hip_device.h"
#include "backends/hip/platform/runtime_probe.h"
#include "backends/hip/platform/vram_sysfs.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/memory_refusal.h"
#include "core/memory/priority.h"
#include "core/memory/vram_reserve.h"

namespace tona::gpu::ministral3 {

namespace {

int64_t fit_context(const Mistral3Model& m, int64_t wanted) {
    load_runtime_and_report();                 // the code objects take VRAM at the first launch: plan after it
    const VramSysfs card = vram_info_sysfs();  // all programs counted
    const int64_t free_b = card.free, total = card.total;
    int64_t free_vram = free_b;
    if (const double cap_gb = backend::vram_limit_gb(); cap_gb > 0.0)
        free_vram = std::min(free_vram, (int64_t)(cap_gb * 1e9));
    const auto rcfg = backend::VramReserveConfig::from_env(backend::priority(), total);
    const int64_t reserve = backend::startup_vram_reserve_bytes(rcfg, free_b, 0);
    const int64_t scratch = (int64_t)Forward::scratch_bytes(m.hp(), (int)tona::ministral3::kHipPlanChunk, true);
    const int64_t fixed = (int64_t)Forward::weight_bytes(m) + scratch + reserve;
    const int64_t avail = free_vram - fixed;
    const int64_t row = (int64_t)Forward::kv_row_bytes(m.hp());
    const int64_t fit = avail > 0 ? avail / row : 0;
    std::fprintf(
        stderr,
        "ministral3: %.0f MiB free after the runtime, reserve %.0f MiB, weights %.0f MiB, work buffers %.0f MiB, "
        "%lld B per position: %lld positions fit\n",
        (double)free_vram / 1048576.0, (double)reserve / 1048576.0, (double)Forward::weight_bytes(m) / 1048576.0,
        (double)scratch / 1048576.0, (long long)row, (long long)fit);
    if (fit < 256) {
        backend::MemoryRefusal r;
        r.model = "Ministral 3";
        r.needed_bytes = fixed - reserve + 256 * row;
        r.reserve_bytes = reserve;
        r.free_bytes = free_vram;
        r.total_bytes = (int64_t)total;
        r.held_by_others = std::max<int64_t>(0, total - free_b);  // sysfs counts every program
        throw std::runtime_error(backend::memory_refusal_text(r));
    }
    const int64_t cap = std::min<int64_t>(fit, (int64_t)m.hp().native_context);
    return wanted > 0 ? std::min(wanted, cap) : cap;
}

class Mistral3HipBackend final : public backend::Backend {
public:
    Mistral3HipBackend(const Mistral3Model& m, int64_t max_ctx)
        : h_(m.hp()), max_ctx_(fit_context(m, max_ctx)), fw_(std::make_unique<Forward>(m, max_ctx_)) {
        logits_.resize((size_t)backend::BMAX * h_.vocab);
        info_.name = hip_arch_name();
        info_.vram_bytes = fw_->vram_bytes();
        info_.kv_bytes = (size_t)max_ctx_ * fw_->kv_row_bytes();
        info_.kv_format =
            tona::kv8::state_name(fw_->kv_state_format());  // what Forward::alloc_kv_and_scratch allocated
    }

    backend::Info info() const override { return info_; }
    bool needs_warm_up() const override { return true; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        if (nb < 1 || nb > backend::BMAX) throw std::logic_error("HIP mistral3: pass width out of range");
        if (pos() + nb > max_ctx_) throw std::runtime_error("HIP mistral3: context length exceeded");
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
        if (nll) backend::check_prompt_ids(tokens, n, h_.vocab, false, "HIP mistral3 prefill");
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
                (*nll)[(size_t)i + (size_t)t] =
                    (float)backend::neg_log_p(buf.data() + (size_t)t * h_.vocab, h_.vocab, tokens[i + t + 1]);
            }
            tokens_.insert(tokens_.end(), tokens + i, tokens + i + c);
        }
    }

    int prefill_chunk() const override { return fw_->prefill_chunk(); }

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
        if (!pending_.empty()) throw std::logic_error("HIP mistral3: save_state with uncommitted pass");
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
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override { return fw_->kv_plane_bytes(); }
    void stash_head(backend::HostSnap& s) const override {
        if (!has_saved_) throw std::logic_error("HIP mistral3: stash without save_state");
        s.pos = (int64_t)snap_tokens_.size();
        s.tokens = snap_tokens_;
        s.state.clear(), s.kv.clear(), s.dring.clear(), s.pool.clear();
    }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override {
        fw_->export_kv_rows(plane, row0, rows, scratch);
        return scratch;
    }
    size_t stash_bytes() const override { return has_saved_ ? snap_tokens_.size() * fw_->kv_row_bytes() : 0; }
    void unstash(const backend::HostSnap& s) override {
        if (!snap_fits(s)) throw std::runtime_error("HIP mistral3: incompatible snapshot");
        fw_->import_kv(s.kv_data(), s.pos);
        tokens_ = snap_tokens_ = s.tokens;
        fw_->set_pos(s.pos);
        has_saved_ = true;
        pending_.clear();
    }
    bool snap_fits(const backend::HostSnap& s) const override {
        return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == (size_t)s.pos && s.state.empty() &&
               s.kv_size() == (size_t)s.pos * fw_->kv_row_bytes();
    }
    size_t kv_row_bytes() const override { return fw_->kv_row_bytes(); }

private:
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
