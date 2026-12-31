// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA Backend implementation of tona::backend::Backend for resident and offloaded qwen35moe (M1 + M2).
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/host_read.h"
#include "backends/cuda/kv/kv_env.h"
#include "backends/cuda/kv/kv_pieces.h"
#include "backends/cuda/kv_plan.h"
#include "backends/cuda/models/qwen35moe/runner.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/prefill/prefill.h"
#include "backends/cuda/prefill/prefill_yield_common.h"
#include "backends/cuda/refusal.h"
#include "backends/cuda/start_outside_dev.h"
#include "backends/cuda/vision_lend.h"
#include "backends/cuda/vram_audit.h"
#include "backends/cuda/vram_tick.h"
#include "backends/cuda/weights.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/kv_pool.h"
#include "models/model_registry.h"
#include "models/qwen35moe/miss_curve_data.h"

namespace tona::cuda {

namespace {

[[noreturn]] void unsupported(const char* what) {
    throw std::runtime_error(std::string("CUDA backend: ") + what + " is not supported yet");
}

int seqs_from_env() { return static_cast<int>(std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, backend::SMAX)); }

OffloadLimits read_limits(const DeviceInfo& dev, int64_t max_ctx, int seqs) {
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
    lim.enable_mtp = !env::flag("TONA_NO_MTP") && !env::old_switch_off("TONA_CUDA_MTP", "TONA_NO_MTP");
    lim.requested_prefill_chunk = static_cast<int>(env::integer("TONA_PREFILL_CHUNK", 0));
    lim.can_map_host = dev.can_map_host && (env::integer("TONA_CUDA_HOST_EMBD", 1) != 0);
    return lim;
}

// The plan with the image encoder beside the model: kept free only where the arena of the borrowed layers cannot take
// it. The second chat is decided inside on the limits of each try (pages move on demand, so absent chats reserve no
// KV step).
VisionPlan<OffloadPlan> plan_with_images(const Qwen35MoeModel& m, const SeqLayout& sl, const KvPlanOptions& kv_opt,
                                         const OffloadLimits& lim, const backend::CreateOptions& o, bool paged) {
    const auto plan_fn = [&](const OffloadLimits& l) {
        return plan_offload_vram_split(m.plan(), m.hp(), sl, l, kv_opt);
    };
    return plan_with_vision<OffloadPlan>(
        lim, o,
        [&](OffloadLimits& l) {
            if (paged)
                l.seq_step = 0;
            else
                choose_seq_step(l, plan_fn, nullptr, kContextLossShare);
            return plan_lowering_ctx(l, plan_fn, [](const OffloadPlan& p) { return p.dense_fits; });
        },
        [&](const OffloadPlan& p) { return lend_arena_max_bytes(p, m.plan().expert_bytes, m.hp().n_layer); });
}

// Where the KV cells lie and, with the context on auto (TONA_CTX_AUTO), how far it goes (ornith_cache.h); the rates are
// this card's: its memory bandwidth and the rate its kernels read mapped host memory at, measured once. Returns true
// when the pool of moving pages drove the choice.
bool apply_cache_rule(const Qwen35MoeModel& m, const DeviceInfo& dev, const SeqLayout& sl, OffloadLimits& lim,
                      KvPlanOptions& opt) {
    if (dev.integrated) return false;
    const WeightPlan wp = m.plan();
    OrnithCacheInput in;
    in.weights = &wp, in.hp = &m.hp(), in.layout = &sl, in.limits = lim, in.options = opt;
    in.step =
        ornith_step_shape(wp, m.hp(), sl.kv_row(), dev.bw_gbps * 1e9, host_read_bytes_per_s(), host_copy_bytes_per_s());
    in.curve = qwen35moe::kOrnithMissCurve;
    const bool ctx_auto = env::integer("TONA_CTX_AUTO", 0) != 0;
    const int64_t asked = lim.max_ctx;
    size_t granule = 0;
    tona::backend::SlotRecord rec;
    const bool pages = slot_pool_possible(m, m.hp().n_layer, granule, rec);
    if (pages) {
        const int ranges = sl.kv_v_one() > 0 ? 2 : 1;  // K and V are ranges of their own
        const backend::PageShape shape{granule,
                                       static_cast<int>(m.hp().n_layer),
                                       1,
                                       rec.stride,
                                       static_cast<int>(sl.n_attn) * ranges,
                                       (sl.kv_k_one() + sl.kv_v_one()) / static_cast<size_t>(ranges),
                                       true};
        if (!ornith_apply_grow(in, ctx_auto, shape, lim, opt)) return false;
        log_cache_choice(asked, lim, opt);
        return true;
    }
    if (!ornith_apply(in, ctx_auto, lim, opt)) return false;
    log_cache_choice(asked, lim, opt);
    return false;
}

// The cold KV scratch of the prefill did not fit the loan of the tail layers
void log_stage_off(const OffloadPlan& op) {
    if (op.stage_wanted_bytes == 0) return;
    std::fprintf(
        stderr,
        "CUDA qwen35moe: cold KV staging for the prefill is off: %.0f MiB of scratch do not fit the loan of the "
        "tail layers; the prefill reads the cold cells over PCIe\n",
        static_cast<double>(op.stage_wanted_bytes) / 1048576.0);
}

class CudaBackend final : public backend::Backend {
public:
    CudaBackend(const Qwen35MoeModel& m, const backend::CreateOptions& o)
        : dev_(init_device_for_kv()),
          max_ctx_(o.max_ctx),
          vocab_(m.hp().vocab),
          hidden_(m.hp().d),
          n_layer_(static_cast<int>(m.hp().n_layer)),
          mrope_ok_(m.hp().rope_sections[0] == 11 && m.hp().rope_sections[1] == 11 && m.hp().rope_sections[2] == 10) {
        if (o.drafter || !o.feat_layers.empty()) unsupported("the DFlash drafter");
        if (o.mtp) unsupported("external MTP head");
        const int seqs = seqs_from_env();
        KvPlanOptions kv_opt = kv_options_from_env(dev_, tona::model_descriptor(tona::ArchId::Qwen35Moe).kv_formats);
        const SeqLayout sl = compute_seq_layout(m.hp(), kv_opt.int8);
        OffloadLimits lim = read_limits(dev_, max_ctx_, seqs);
        const OutsideKey okey = outside_key_for(dev_, m.gguf(), seqs);
        apply_outside(lim, okey);
        OffloadLimits rule_lim = with_vision_reserved(lim, o);
        const bool paged = apply_cache_rule(m, dev_, sl, rule_lim, kv_opt);
        lim.max_ctx = rule_lim.max_ctx;
        lim.enable_mtp =
            rule_lim.enable_mtp;  // off where the start without the head is the faster one (cache_choice.h)
        const int64_t planned_ctx = lim.max_ctx;  // after the rule: only what the dense weights force counts as lowered
        const auto vp = plan_with_images(m, sl, kv_opt, lim, o, paged);
        OffloadPlan op = vp.op;  // a copy: the profile path is set on it below
        lim = vp.lim;
        op.lend_bytes = allow_loan(loan_, vp.lend, o);
        note_lowered_ctx("CUDA backend", planned_ctx, lim.max_ctx, seqs);
        max_ctx_ = op.max_ctx;
        log_kv_split(op, lim.max_ctx, sl.kv_row(), sl.kv_row8 > 0);
        log_stage_off(op);
        if (!op.dense_fits) {
            throw std::runtime_error(
                cuda_refusal_text("Qwen 3.5", op.fixed_vram_bytes, op.usable_vram_bytes, lim.reserve_vram, dev_));
        }
        VramStepper vs{"qwen35moe", dev_.free_vram};
        const auto get_free = [] {
            size_t f = 0, t = 0;
            cudaMemGetInfo(&f, &t);
            return f;
        };
        op.profile_path = o.profile_path;
        w_ = std::make_unique<Weights>(m, op, &sl);
        vs.step(get_free, "weights", w_->total_bytes(), dev_round_loss().load());
        run_ = std::make_unique<Runner>(dev_, *w_, m,
                                        RunnerLimits{max_ctx_, seqs, op.mtp_enabled, op.kv_hot, sl.kv_row8 > 0});
        vs.step(get_free, "runner", run_->allocated_bytes(), dev_round_loss().load());
        if (op.prefill_chunk > 0) {
            pf_ = std::make_unique<PrefillEngine>(
                *w_, m.hp(), op.prefill_chunk, run_->stream(), dev_.has_watchdog,
                ColdStageSpec{op.stage_cells, sl.kv_k_one(), sl.kv_v_one(), "qwen35moe", {}, {}});
        }
        vs.step(get_free, "prefill", pf_ ? pf_->allocated_bytes() : 0, dev_round_loss().load());
        vram_tick_.init(dev_);
        pass_costs_ = cuda_pass_costs_qwen35(!w_->resident(), dev_.bw_gbps);
        info_.name = dev_.arch_name;
        info_.vram_bytes = w_->total_bytes() + run_->allocated_bytes() + (pf_ ? pf_->allocated_bytes() : 0);
        info_.pinned_bytes = w_->pinned_bytes() + run_->kv_cold_bytes();
        info_.expert_slots = w_->slots_per_layer();
        info_.kv_format = sl.kv_row8 > 0 ? "int8" : "F16";
        info_.kv_fast_ctx = kv_fast_ctx_of(op);
        kv_pool_.init(seqs, backend::priority());
        const auto rsnap = cuda_startup_reserve(lim.free_vram, dev_.total_vram, dev_.has_watchdog, dev_.integrated);
        kv_pool_.set_vram_reserve_bytes(static_cast<size_t>(rsnap.effective_reserve_bytes),
                                        static_cast<size_t>(rsnap.floor_bytes),
                                        static_cast<size_t>(rsnap.observed_other_bytes), rsnap.adaptive);
        sync_kv_pool();
        info_.kv_bytes = static_cast<size_t>(seqs) * (3 * sl.recurrent) + kv_pool_.vram_kv_bytes();
        log_vram_audit(op, lim, sl, seqs, okey);
    }

    // The load line of the plan against the allocation (vram_audit.h)
    void log_vram_audit(const OffloadPlan& op, const OffloadLimits& lim, const SeqLayout& sl, int seqs,
                        const OutsideKey& okey) const {
        size_t free_after = 0, total_after = 0;
        cudaMemGetInfo(&free_after, &total_after);
        const size_t cache_whole =
            static_cast<size_t>(seqs) * static_cast<size_t>(std::min(max_ctx_, op.kv_hot)) * sl.kv_row();
        const size_t cache_now = w_->slot_pool() ? cache_whole : kv_pool_.vram_kv_bytes();
        const VramAudit au{"qwen35moe",
                           dev_.free_vram,
                           free_after,
                           w_->total_bytes(),
                           run_->allocated_bytes(),
                           pf_ ? pf_->allocated_bytes() : 0,
                           cache_whole,
                           cache_now};
        std::fprintf(stderr, "%s\n", vram_audit_text(op, lim.reserve_vram, au).c_str());
        record_outside(okey, lim, au);
    }

    // Pinned experts back to the system under RAM pressure, and again when it is gone: only while the compute and copy
    // streams are idle, so no copy reads the layer that goes (pin/host_exps_tier.h)
    void ram_tick(bool idle) {
        auto* off = run_->offload_engine();
        const bool copies_idle = cudaStreamQuery(run_->stream()) == cudaSuccess && (!off || off->copies_idle());
        w_->ram_tick(idle, copies_idle);
    }

    backend::Info info() const override { return info_; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        const int s = run_->slot();
        return forward_multi(&s, &nb, 1, tokens);
    }

    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        loan_.check_pass();
        ram_tick(false);
        const float* lg = run_->forward(slots, n, k, tok, true);
        stats_.launches += k;
        if (k > 1) stats_.multi_passes += 1;
        sync_kv_pool();
        sync_stats();
        return lg;
    }

    void commit(int m) override { run_->commit(m); }

    // The arena the prefill borrows from the tail layers' expert slots: free for the image encoder between passes.
    // The cache of those layers is dropped (as at the start of a prefill) and refills by misses.
    void* lend_scratch(size_t bytes) override {
        return loan_.lend(bytes, w_->borrow_arena(), w_->lend_arena_bytes(), [&] {
            cuda_check(cudaDeviceSynchronize(), "lend_scratch sync");
            const LendBlock& b = w_->lend_block();
            log_lend(bytes, b.units_for(bytes));
            if (OffloadEngine* off = run_->offload_engine())
                off->evict_layers(b.evict_start(b.units_for(bytes)), b.units_for(bytes));
        });
    }
    size_t lend_capacity() const override { return w_->lend_arena_bytes(); }
    void return_scratch() override { loan_.give_back(); }

    // The tower of the server has to match this model: the rows are as wide as the hidden size and the attention
    // layers rotate with the interleaved sections 11, 11, 10 that the kernels hard-code (kernels/mrope.h)
    bool set_image_rows(const backend::ImageRows* rows) override {
        if (rows && (rows->width != static_cast<int>(hidden_) || !mrope_ok_)) return false;
        image_rows_ = rows;
        return true;
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (n <= 0) return;
        const backend::ScratchLoan::Prefill in_prefill(loan_);
        const int min_pf = static_cast<int>(env::integer("TONA_CUDA_PREFILL_MIN", 64));
        const bool images = image_rows_ && std::any_of(tokens, tokens + n, backend::is_virtual_token);
        const bool batched = pf_ && pf_->available();
        if (images && !batched)
            throw std::runtime_error("CUDA backend: a prompt with images needs the batched prefill");
        if (batched && (n >= min_pf || images))
            prefill_batched(tokens, n, nll);
        else
            prefill_by_passes(tokens, n, nll);
        sync_stats();
    }

    int prefill_chunk() const override { return (pf_ && pf_->available()) ? pf_->chunk_size() : 0; }
    bool kv_reserve(int64_t positions) override {
        const bool ok = run_->kv_reserve(positions);
        sync_kv_pool();
        return ok;
    }
    bool kv_fits(int slot, int64_t positions) const override { return run_->kv_fits(slot, positions); }
    bool supports_prefill_layer_yield() const override { return pf_ && pf_->available(); }
    double prefill_pause_ms() const override { return PrefillYieldHook::pause_ms(); }
    void set_prefill_yield(const backend::PrefillYield& y) override { pf_yield_.set(y); }
    void reset() override {
        run_->reset();
        sync_kv_pool();
    }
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
    // The file through a small buffer: K0, V0, K1, V1, ... of the attention layers as stash() lays them out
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
    size_t state_bytes() const override { return run_->snap_state_bytes(); }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return run_->snap_row_bytes(); }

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
        const bool active = vram_tick_.tick(info_.vram_bytes, run_->stream());
        if (active) {
            const auto s = vram_tick_.snapshot();
            kv_pool_.set_vram_reserve_bytes(static_cast<size_t>(s.effective_reserve_bytes),
                                            static_cast<size_t>(s.floor_bytes),
                                            static_cast<size_t>(s.observed_other_bytes), s.adaptive);
        }
        return active;
    }
    bool take_park_request() override { return vram_tick_.take_park_request(); }
    backend::KvPoolStats kv_pool_stats() const override { return kv_pool_.snapshot(); }

    void draft(int, const float*, int) override { unsupported("the DFlash drafter"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return run_->has_mtp(); }
    const backend::PassCosts* pass_costs() const override { return &pass_costs_; }
    backend::MtpPick mtp_fill(int32_t next) override {
        const backend::MtpPick pk = run_->mtp_fill(next);
        sync_stats();
        return pk;
    }
    backend::MtpPick mtp_step(int32_t tok) override {
        const backend::MtpPick pk = run_->mtp_step(tok);
        sync_stats();
        return pk;
    }
    void mtp_step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out) override {
        run_->mtp_step_multi(slots, toks, k, out);
        stats_.mtp_multi += 1;
        sync_stats();
    }
    void mtp_keep_logits(bool on) override { run_->mtp_keep_logits(on); }
    const float* mtp_logits() const override { return run_->mtp_logits(); }
    size_t mtp_rows() const override { return run_->mtp_rows(); }
    int32_t mtp_token(size_t r) const override { return run_->mtp_token(r); }

private:
    void prefill_batched(const int32_t* tokens, int n, std::vector<float>* nll) {
        const int s = run_->slot();
        if (run_->cur_mut().pos + n > max_ctx_) throw std::runtime_error("CUDA backend: context length exceeded");
        run_->ensure_kv_capacity(s, run_->cur_mut().pos + n);
        if (run_->has_mtp() && run_->cur().pos > 0) run_->mtp_fill(-1);
        run_->invalidate_pass_window(s);
        const backend::PrefillYield y = pf_yield_.for_slot([this, s] { run_->use_slot(s); });
        pf_->run({s, &run_->cur_mut(), tokens, n, nll, run_->offload_engine(), run_->mtp_engine(), &prefill_abort(),
                  image_rows_, y.fn ? &y : nullptr},
                 run_->stream());
        sync_kv_pool();
    }

    void prefill_by_passes(const int32_t* tokens, int n, std::vector<float>* nll) {
        const int s = run_->slot();
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        for (int i = 0; i < n; i += backend::BMAX) {
            throw_if_prefill_aborted();
            const int nb = std::min(backend::BMAX, n - i);
            const float* lg = run_->forward(&s, &nb, 1, tokens + i, false);
            for (int t = 0; nll && t < nb && i + t + 1 < n; ++t) {
                (*nll)[i + t] = static_cast<float>(
                    backend::neg_log_p(lg + static_cast<size_t>(t) * vocab_, vocab_, tokens[i + t + 1]));
            }
            run_->commit(nb);
            if (run_->has_mtp()) run_->mtp_fill(-1);
        }
    }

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
        if (const MtpStats* ms = run_->mtp_stats()) {
            stats_.mtp_passes = ms->passes;
            stats_.mtp_stale = ms->stale;
            stats_.mtp_dyn = ms->dyn_rows;
        }
    }

    void sync_kv_pool() {
        for (int s = 0; s < run_->seqs(); ++s)
            kv_pool_.set_slot_state(s, run_->slot_active(s), run_->slot_kv_bytes(s), 0);
    }

    DeviceInfo dev_;
    int64_t max_ctx_ = 0;
    uint32_t vocab_ = 0;
    uint32_t hidden_ = 0;
    int n_layer_ = 0;
    bool mrope_ok_ = false;
    backend::ScratchLoan loan_;                       // the image encoder in the borrowed arena
    const backend::ImageRows* image_rows_ = nullptr;  // rows of the images of the next prefill (set_image_rows)
    std::unique_ptr<Weights> w_;
    std::unique_ptr<Runner> run_;
    std::unique_ptr<PrefillEngine> pf_;
    PrefillYieldHook pf_yield_;  // the server's hook for the others' turn inside a long prefill
    backend::KvPool kv_pool_;
    CudaVramTicker vram_tick_;
    backend::PassCosts pass_costs_{};
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Qwen35MoeModel& m, const backend::CreateOptions& o) {
    return std::make_unique<CudaBackend>(m, o);
}

}  // namespace tona::cuda
