// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA Backend implementation of tona::backend::Backend for Kolibri 1.1 (kolibri1).
#include <algorithm>
#include <stdexcept>
#include <string>

#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/kv/kv_pieces.h"
#include "backends/cuda/kv_plan.h"
#include "backends/cuda/models/kolibri1/kernels_sparse.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "backends/cuda/models/kolibri1/runner.h"
#include "backends/cuda/models/kolibri1/weights.h"
#include "backends/cuda/refusal.h"
#include "backends/cuda/vision_lend.h"
#include "backends/cuda/vram_tick.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/kv_pool.h"

namespace tona::cuda {

namespace {

[[noreturn]] void kolibri_unsupported(const char* what) {
    throw std::runtime_error(std::string("CUDA kolibri1: ") + what + " is not supported");
}

int kolibri_seqs_from_env() {
    return static_cast<int>(std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, backend::SMAX));
}

OffloadLimits kolibri_read_limits(const DeviceInfo& dev, int64_t max_ctx, int seqs) {
    OffloadLimits lim;
    lim.max_ctx = max_ctx;
    lim.seqs = seqs;
    lim.free_ram_bytes = static_cast<size_t>(std::max(0.0, backend::free_ram_for_plan_bytes()));
    lim.total_ram_bytes = static_cast<size_t>(std::max(0.0, backend::total_ram_bytes()));
    lim.priority = backend::priority();
    lim.has_watchdog = dev.has_watchdog;
    lim.free_vram = effective_free_vram(dev.free_vram, dev.total_vram, lim.free_ram_bytes, dev.integrated);
    lim.reserve_vram = cuda_startup_reserve_bytes(lim.free_vram, dev.total_vram, dev.has_watchdog, dev.integrated);
    const double vram_gb = backend::vram_limit_gb();
    if (vram_gb > 0.0) lim.vram_cap_bytes = static_cast<size_t>(vram_gb * 1e9);
    const double ram_gb = backend::ram_cap_gb();
    if (ram_gb > 0.0) lim.ram_cap_bytes = static_cast<size_t>(ram_gb * 1e9);
    lim.forced_slots = static_cast<int>(env::integer("TONA_EXPERT_SLOTS", -1));
    lim.enable_mtp = false;
    lim.can_map_host = dev.can_map_host && (env::integer("TONA_CUDA_HOST_EMBD", 1) != 0);
    return lim;
}

static_assert(kolibri::kKolibriShapeMaxCells == static_cast<uint32_t>(kolibri::kKolibriMaxCells));

class KolibriCudaBackend final : public backend::Backend {
public:
    KolibriCudaBackend(const Kolibri1Model& m, const backend::CreateOptions& o)
        : dev_(init_device_for_kv()), max_ctx_(o.max_ctx), vocab_(m.hp().vocab) {
        if (o.drafter || !o.feat_layers.empty()) kolibri_unsupported("the DFlash drafter");
        if (o.mtp) kolibri_unsupported("an external MTP head");
        kolibri::kolibri_check_shapes(m.hp());
        const int seqs = kolibri_seqs_from_env();
        const kolibri::KolibriSeqLayout sl = kolibri::compute_kolibri_seq_layout(m.hp(), max_ctx_);
        OffloadLimits lim = kolibri_read_limits(dev_, max_ctx_, seqs);
        choose_seq_step(
            lim, [&](const OffloadLimits& l) { return kolibri::plan_kolibri_offload_vram(m.plan(), m.hp(), sl, l); },
            nullptr, kContextLossShare);
        kolibri::KolibriOffloadPlan op = kolibri::plan_kolibri_offload_vram(m.plan(), m.hp(), sl, lim);
        if (!op.base.dense_fits) {
            throw std::runtime_error(cuda_refusal_text("Kolibri 1", op.base.fixed_vram_bytes, op.base.usable_vram_bytes,
                                                       lim.reserve_vram, dev_));
        }
        // The page reader may borrow the slots of the last layers between passes; resident weights have none to lend
        if (!op.base.resident && op.base.slots_per_layer > 0) op.base.lend_bytes = allow_loan(loan_, 0, o);
        w_ = std::make_unique<kolibri::KolibriWeights>(m, op);
        run_ = std::make_unique<kolibri::KolibriRunner>(dev_, *w_, m, max_ctx_, seqs);
        vram_tick_.init(dev_);
        pass_costs_ = kolibri::cuda_pass_costs_kolibri1(dev_.bw_gbps, w_->resident());
        info_.name = dev_.arch_name;
        info_.vram_bytes = w_->total_bytes() + run_->allocated_bytes();
        info_.pinned_bytes = w_->pinned_bytes();
        info_.kv_bytes = static_cast<size_t>(seqs) * (2 * sl.state_bytes + sl.kv_total_bytes);
        info_.kv_format = "NVFP4";  // kv_own_row of the plan: 2 * n_kv * kNvfp4HeadBytes
        info_.expert_slots = w_->slots_per_layer();
        kv_pool_.init(seqs, backend::priority());
        vram_tick_.sync_reserve(kv_pool_);
        sync_kv_pool();
    }

    backend::Info info() const override { return info_; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        const int s = run_->slot();
        return forward_multi(&s, &nb, 1, tokens);
    }

    // Pinned experts back to the system under RAM pressure, and again when it is gone: only while the compute and copy
    // streams are idle, so no copy reads the layer that goes (pin/host_exps_tier.h)
    void ram_tick(bool idle) { w_->ram_tick(idle, run_->host_reads_idle()); }

    // The slots of the last layers are free for the page reader between passes; their cached experts are dropped and
    // refill by misses
    void* lend_scratch(size_t bytes) override {
        return loan_.lend(bytes, w_->borrow_arena(), w_->lend_arena_bytes(), [&] {
            cuda_check(cudaDeviceSynchronize(), "lend_scratch sync");
            const LendBlock& b = w_->lend_block();
            const int k = b.units_for(bytes);
            log_lend(bytes, k);
            run_->evict_layers(b.evict_start(k), k);
        });
    }
    size_t lend_capacity() const override { return w_->lend_arena_bytes(); }
    void return_scratch() override { loan_.give_back(); }

    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        loan_.check_pass();
        ram_tick(false);
        const float* lg = run_->forward(slots, n, k, tok);
        stats_.launches += k;
        if (k > 1) stats_.multi_passes += 1;
        sync_kv_pool();
        sync_stats();
        return lg;
    }

    void commit(int m) override { run_->commit(m); }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (n <= 0) return;
        loan_.check_pass();
        if (pos() + n > max_ctx_) throw std::runtime_error("CUDA kolibri1: context length exceeded");
        if (run_->prefill_chunk() > 0) {
            run_->prefill(tokens, n, nll, &prefill_abort());
            stats_.launches += (n + run_->prefill_chunk() - 1) / run_->prefill_chunk();
            sync_kv_pool();
            sync_stats();
            return;
        }
        const int s = run_->slot();
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        for (int i = 0; i < n; i += backend::BMAX) {
            throw_if_prefill_aborted();
            const int nb = std::min(backend::BMAX, n - i);
            const float* lg = run_->forward(&s, &nb, 1, tokens + i);
            for (int t = 0; nll && t < nb && i + t + 1 < n; ++t) {
                (*nll)[i + t] = static_cast<float>(
                    backend::neg_log_p(lg + static_cast<size_t>(t) * vocab_, vocab_, tokens[i + t + 1]));
            }
            run_->commit(nb);
        }
        sync_kv_pool();
        sync_stats();
    }

    int prefill_chunk() const override { return run_->prefill_chunk(); }
    void reset() override {
        run_->reset();
        sync_kv_pool();
    }
    bool kv_reserve(int64_t positions) override {
        const bool ok = run_->kv_reserve(positions);
        sync_kv_pool();
        return ok;
    }
    bool kv_fits(int slot, int64_t positions) const override { return run_->kv_fits(slot, positions); }
    void recover() override {
        run_->recover();
        sync_kv_pool();
    }
    int64_t pos() const override { return run_->cur().pos; }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return run_->cur().tokens; }

    void save_state() override { run_->save_state(); }
    void load_state() override { run_->load_state(); }
    bool has_state() const override { return run_->cur().has_saved; }
    const std::vector<int32_t>& snap_tokens() const override { return run_->cur().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return run_->at(s).snap_tokens; }
    void stash(backend::HostSnap& s) const override { run_->stash(s); }
    // The file through a small buffer: one plane per KV-owning layer as stash() lays them out
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override { return run_->stash_plane_bytes(); }
    void stash_head(backend::HostSnap& s) const override { run_->stash_head(s); }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override {
        return run_->stash_kv_rows(plane, row0, rows, scratch);
    }
    size_t stash_bytes() const override { return run_->stash_bytes(); }
    void unstash(const backend::HostSnap& s) override {
        run_->unstash(s);
        sync_kv_pool();
    }
    bool snap_fits(const backend::HostSnap& s) const override { return run_->snap_fits(s); }
    size_t state_bytes() const override { return run_->layout().state_bytes; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return run_->layout().kv_row_bytes; }

    int seqs() const override { return run_->seqs(); }
    int slot() const override { return run_->slot(); }
    void use_slot(int s) override {
        run_->use_slot(s);
        sync_kv_pool();
    }
    bool slot_active(int s) const override { return run_->slot_active(s); }
    bool deactivate_slot(int s) override {
        if (!run_->deactivate_slot(s)) return false;
        sync_kv_pool();
        return true;
    }
    bool vram_tick() override {
        ram_tick(true);
        return vram_tick_.tick_pool(info_.vram_bytes, kv_pool_);
    }
    bool take_park_request() override { return vram_tick_.take_park_request(); }
    backend::KvPoolStats kv_pool_stats() const override { return kv_pool_.snapshot(); }

    void draft(int, const float*, int) override { kolibri_unsupported("the DFlash drafter"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }

    bool has_mtp() const override { return false; }
    const backend::PassCosts* pass_costs() const override { return &pass_costs_; }
    backend::MtpPick mtp_fill(int32_t) override { kolibri_unsupported("MTP"); }
    backend::MtpPick mtp_step(int32_t) override { kolibri_unsupported("MTP"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { kolibri_unsupported("MTP"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    void sync_stats() {
        stats_.nan_rows = run_->router_nans();
        stats_.nan_reported = run_->nan_reported();
        if (const OffloadStats* os = run_->offload_stats()) {
            stats_.expert_hits = os->hits;
            stats_.expert_misses = os->misses;
            stats_.cpu_experts = os->cpu_experts;
            stats_.fills = os->fills;
            stats_.upload_bytes = os->upload_bytes;
            stats_.cpu_s = os->cpu_s;
        }
    }

    void sync_kv_pool() {
        for (int s = 0; s < run_->seqs(); ++s) {
            const bool act = run_->slot_active(s);
            const size_t kb = act ? static_cast<size_t>(run_->at(s).kv_cap) * run_->layout().kv_row_bytes : 0;
            kv_pool_.set_slot_state(s, act, kb, 0);
        }
    }

    DeviceInfo dev_;
    int64_t max_ctx_ = 0;
    uint32_t vocab_ = 0;
    std::unique_ptr<kolibri::KolibriWeights> w_;
    std::unique_ptr<kolibri::KolibriRunner> run_;
    backend::KvPool kv_pool_;
    CudaVramTicker vram_tick_;
    backend::ScratchLoan loan_;
    backend::PassCosts pass_costs_{};
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Kolibri1Model& m, const backend::CreateOptions& o) {
    return std::make_unique<KolibriCudaBackend>(m, o);
}

}  // namespace tona::cuda
