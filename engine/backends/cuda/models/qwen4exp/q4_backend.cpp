// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA Backend implementation of tona::backend::Backend for qwen4exp (Coder IQ1_M + external mtp-q8_0).
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/host_read.h"
#include "backends/cuda/kv/kv_env.h"
#include "backends/cuda/kv/kv_pieces.h"
#include "backends/cuda/kv_plan.h"
#include "backends/cuda/models/qwen4exp/q4_cache.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/models/qwen4exp/q4_prefill.h"
#include "backends/cuda/models/qwen4exp/q4_runner.h"
#include "backends/cuda/models/qwen4exp/q4_weights.h"
#include "backends/cuda/prefill/prefill_yield_common.h"
#include "backends/cuda/refusal.h"
#include "backends/cuda/start_outside_dev.h"
#include "backends/cuda/vision_lend.h"
#include "backends/cuda/vram_audit.h"
#include "backends/cuda/vram_tick.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/kv_pool.h"
#include "models/model_registry.h"
#include "models/qwen4exp/miss_curve_data.h"

namespace tona::cuda {

namespace {

[[noreturn]] void q4_unsupported(const char* what) {
    throw std::runtime_error(std::string("CUDA qwen4exp: ") + what + " is not supported yet");
}

int q4_seqs_from_env() { return static_cast<int>(std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, backend::SMAX)); }

OffloadLimits q4_read_limits(const DeviceInfo& dev, int64_t max_ctx, int seqs) {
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
    lim.sweep_override = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_CUDA_PF_SWEEP", 0), 0, 64));
    lim.ring_depth = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_CUDA_PF_RING", -1), -1, 8));
    lim.requested_prefill_chunk = static_cast<int>(env::integer("TONA_PREFILL_CHUNK", 0));
    lim.can_map_host = dev.can_map_host && (env::integer("TONA_CUDA_HOST_EMBD", 1) != 0);
    return lim;
}

struct Q4PlanInputs {
    const Qwen4ExpModel& m;
    const Q4SeqLayout& sl;
    const KvPlanOptions& kv_opt;
    const OffloadLimits& lim;
    const backend::CreateOptions& o;
    const Q4CacheInput& terms;
    bool paged = false;
};

// The plan with the image encoder beside the model: kept free only where the arena of the borrowed layers cannot take
// it. The second chat is decided inside, on the limits of each try.
VisionPlan<OffloadPlan> plan_with_images(const Q4PlanInputs& in) {
    const auto plan_fn = [&](const OffloadLimits& l) {
        return plan_kv_split<OffloadPlan>(in.terms.shape, l, in.kv_opt, [&](const OffloadLimits& h) {
            return plan_q4_offload_vram(in.m.plan(), in.m.hp(), in.sl, h, in.terms.mtp_weight_bytes);
        });
    };
    return plan_with_vision<OffloadPlan>(
        in.lim, in.o,
        [&](OffloadLimits& l) {
            if (in.paged)
                l.seq_step = 0;
            else
                choose_seq_step(l, plan_fn, nullptr, kContextLossShare);
            return plan_lowering_ctx(l, plan_fn, [](const OffloadPlan& p) { return p.dense_fits; });
        },
        [&](const OffloadPlan& p) { return lend_arena_max_bytes(p, in.m.plan().expert_bytes, in.m.hp().n_layer); });
}

// Where the KV cells lie and, with the context on auto (TONA_CTX_AUTO), how far it goes (cache_choice.h); the rates are
// this card's: its memory bandwidth and the rate its kernels read mapped host memory at, measured once. Returns true
// when the pool of moving pages drove the choice.
bool apply_cache_rule(const Qwen4ExpModel& m, const DeviceInfo& dev, const Q4SeqLayout& sl, const Q4CacheInput& terms,
                      OffloadLimits& lim, KvPlanOptions& opt) {
    if (dev.integrated) return false;
    const WeightPlan wp = m.plan();
    Q4CacheInput in = terms;  // the shape of the KV and the MTP bytes as the backend plans with them
    in.weights = &wp, in.hp = &m.hp(), in.layout = &sl;
    in.limits = lim, in.options = opt;
    in.step = moe_step_shape(wp, static_cast<int>(m.hp().n_expert), sl.kv_row(), dev.bw_gbps * 1e9,
                             host_read_bytes_per_s(), host_copy_bytes_per_s());
    const Q4ModelData* data = q4_model_data(m.hp());
    in.curve = data ? *data->miss : kQwen4ExpMissCurve;
    in.gain = data ? data->gain : nullptr;
    const bool ctx_auto = env::integer("TONA_CTX_AUTO", 0) != 0;
    const int64_t asked = lim.max_ctx;
    size_t granule = 0;
    tona::backend::SlotRecord rec;
    if (q4_slot_pool_possible(m, m.hp().n_layer, granule, rec)) {
        const int ranges = sl.kv_v_one() > 0 ? 2 : 1;
        const backend::PageShape shape{granule,
                                       static_cast<int>(m.hp().n_layer),
                                       1,
                                       rec.stride,
                                       static_cast<int>(sl.n_qsa) * ranges,
                                       (sl.kv_k_one() + sl.kv_v_one()) / static_cast<size_t>(ranges),
                                       true};
        if (!q4_apply_grow(in, ctx_auto, shape, lim, opt)) return false;
        log_cache_choice(asked, lim, opt);
        return true;
    }
    if (!q4_apply(in, ctx_auto, lim, opt)) return false;
    log_cache_choice(asked, lim, opt);
    return false;
}

class Q4CudaBackend final : public backend::Backend {
public:
    Q4CudaBackend(const Qwen4ExpModel& m, const backend::CreateOptions& o)
        : dev_(init_device_for_kv()),
          max_ctx_(o.max_ctx),
          vocab_(m.hp().vocab),
          hidden_(m.hp().d),
          mrope_ok_(m.hp().rope_sections[0] == 11 && m.hp().rope_sections[1] == 11 && m.hp().rope_sections[2] == 10) {
        if (o.drafter || !o.feat_layers.empty()) q4_unsupported("the DFlash drafter");
        const int seqs = q4_seqs_from_env();
        KvPlanOptions kv_opt = kv_options_from_env(dev_, tona::model_descriptor(tona::ArchId::Qwen4Exp).kv_formats);
        const Q4SeqLayout sl = compute_q4_seq_layout(m.hp(), kv_opt.int8);
        OffloadLimits lim = q4_read_limits(dev_, max_ctx_, seqs);
        const OutsideKey okey = outside_key_for(dev_, m.gguf(), seqs);
        apply_outside(lim, okey);
        const size_t mtp_wb = q4_mtp_weight_bytes(o.mtp);
        const KvShape shape{1, 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(m.hp().n_expert_used)};
        Q4CacheInput terms;
        terms.shape = shape, terms.mtp_weight_bytes = mtp_wb;
        OffloadLimits rule_lim = with_vision_reserved(lim, o);
        const bool paged = apply_cache_rule(m, dev_, sl, terms, rule_lim, kv_opt);
        lim.max_ctx = rule_lim.max_ctx;
        lim.enable_mtp =
            rule_lim.enable_mtp;  // off where the start without the head is the faster one (cache_choice.h)
        const int64_t planned_ctx = lim.max_ctx;  // after the rule: only what the dense weights force counts as lowered
        const auto vp = plan_with_images({m, sl, kv_opt, lim, o, terms, paged});
        OffloadPlan op = vp.op;  // a copy: the profile path is set on it below
        lim = vp.lim;
        op.lend_bytes = allow_loan(loan_, vp.lend, o);
        note_lowered_ctx("CUDA qwen4exp", planned_ctx, lim.max_ctx, seqs);
        max_ctx_ = op.max_ctx;
        log_kv_split(op, lim.max_ctx, sl.kv_row(), sl.kv_row8 > 0);
        if (op.stage_wanted_bytes > 0) {
            std::fprintf(
                stderr,
                "CUDA qwen4exp: cold KV staging for the prefill is off: %.0f MiB of scratch do not fit the loan of the "
                "tail layers; the prefill reads the cold cells over PCIe\n",
                static_cast<double>(op.stage_wanted_bytes) / 1048576.0);
        }
        if (!op.dense_fits) {
            throw std::runtime_error(
                cuda_refusal_text("Qwen 4", op.fixed_vram_bytes, op.usable_vram_bytes, lim.reserve_vram, dev_));
        }
        VramStepper vs{"qwen4exp", dev_.free_vram};
        const auto get_free = [] {
            size_t f = 0, t = 0;
            cudaMemGetInfo(&f, &t);
            return f;
        };
        op.profile_path = o.profile_path;
        w_ = std::make_unique<Q4Weights>(m, o.mtp, op, &sl);
        vs.step(get_free, "weights", w_->total_bytes(), dev_round_loss().load());
        run_ = std::make_unique<Q4Runner>(
            dev_, *w_, m,
            Q4RunnerLimits{max_ctx_, seqs, op.mtp_enabled && o.mtp != nullptr, op.kv_hot, sl.kv_row8 > 0});
        vs.step(get_free, "runner", run_->allocated_bytes(), dev_round_loss().load());
        if (op.prefill_chunk > 0) {
            pf_ = std::make_unique<Q4PrefillEngine>(m, *w_, op.prefill_chunk, max_ctx_, run_->stream(),
                                                    Q4PfPlan{op.ring_depth, op.ring_experts, op.sweep_chunks,
                                                             op.stage_cells, sl.kv_k_one(), sl.kv_v_one()});
        }
        vs.step(get_free, "prefill", pf_ ? pf_->allocated_bytes() : 0, dev_round_loss().load());
        vram_tick_.init(dev_);
        pass_costs_ = cuda_pass_costs_qwen4exp(w_->resident(), dev_.bw_gbps);
        info_.name = dev_.arch_name;
        info_.vram_bytes = w_->total_bytes() + run_->allocated_bytes() + (pf_ ? pf_->allocated_bytes() : 0);
        info_.pinned_bytes = w_->pinned_bytes() + run_->kv_cold_bytes();
        const size_t idx_pool_b = sl.idx_pool_bytes(max_ctx_, m.hp().idx_block, m.hp().idx_dim);
        info_.kv_bytes =
            static_cast<size_t>(seqs) *
            (3 * sl.recurrent + static_cast<size_t>(std::min(max_ctx_, op.kv_hot)) * sl.kv_row() + idx_pool_b);
        info_.expert_slots = w_->slots_per_layer();
        info_.kv_format = sl.kv_row8 > 0 ? "int8" : "F16";
        info_.kv_fast_ctx = kv_fast_ctx_of(op);
        kv_pool_.init(seqs, backend::priority());
        vram_tick_.sync_reserve(kv_pool_);
        sync_kv_pool();
        log_vram_audit(op, lim, sl, idx_pool_b, okey);
    }

    // The load line of the plan against the allocation, including deferred MTP KV growth (vram_audit.h)
    void log_vram_audit(const OffloadPlan& op, const OffloadLimits& lim, const Q4SeqLayout& sl, size_t idx_pool_b,
                        const OutsideKey& okey) const {
        size_t free_after = 0, total_after = 0;
        cudaMemGetInfo(&free_after, &total_after);
        // MTP slot 0 starts at kv_step_init and grows later toward counted_cells (q4_mtp_slots.cu, q4_plan.h)
        const size_t mtp_row = sl.kv_k_one() + sl.kv_v_one();
        const int64_t mtp_init_cap = backend::kv_step_init(max_ctx_, lim.env.kv_step_init);
        const int64_t mtp_full_cells = std::max<int64_t>(1, backend::counted_cells(lim.count(), max_ctx_));
        const size_t mtp_kv_now = run_->has_mtp() ? static_cast<size_t>(mtp_init_cap) * mtp_row : 0;
        const size_t mtp_kv_whole = run_->has_mtp() ? static_cast<size_t>(mtp_full_cells) * mtp_row : 0;
        size_t trunk_now = w_->slot_pool() ? info_.kv_bytes : 0;  // VMM pool pages sit in w_->total_bytes()
        for (int s = 0; !w_->slot_pool() && s < run_->seqs(); ++s) {
            if (!run_->slot_active(s)) continue;
            const auto& st = run_->at(s);
            trunk_now +=
                3 * sl.recurrent + static_cast<size_t>(std::min(st.kv_cap, st.kv_hot)) * sl.kv_row() + idx_pool_b;
        }
        const VramAudit au{"qwen4exp",
                           dev_.free_vram,
                           free_after,
                           w_->total_bytes(),
                           run_->allocated_bytes(),
                           pf_ ? pf_->allocated_bytes() : 0,
                           info_.kv_bytes + mtp_kv_whole,
                           trunk_now + mtp_kv_now};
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

    // The arena the prefill borrows from the tail layers' expert slots (see CudaBackend::lend_scratch of qwen35moe)
    void* lend_scratch(size_t bytes) override {
        return loan_.lend(bytes, w_->borrow_arena(), w_->lend_arena_bytes(), [&] {
            cuda_check(cudaDeviceSynchronize(), "lend_scratch sync");
            const LendBlock& b = w_->lend_block();
            log_lend(bytes, b.units_for(bytes));
            if (Q4OffloadEngine* off = run_->offload_engine())
                off->evict_layers(b.evict_start(b.units_for(bytes)), b.units_for(bytes));
        });
    }
    size_t lend_capacity() const override { return w_->lend_arena_bytes(); }
    void return_scratch() override { loan_.give_back(); }

    // The tower of the server has to match this model: the rows are as wide as the hidden size and the attention and
    // indexer rotate with the interleaved sections 11, 11, 10 that the kernels hard-code (kernels/mrope.h)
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
            throw std::runtime_error("CUDA qwen4exp: a prompt with images needs the batched prefill");
        if (batched && (n >= min_pf || images))
            prefill_batched(tokens, n, nll);
        else
            prefill_by_passes(tokens, n, nll);
        sync_kv_pool();
        sync_stats();
    }

    bool kv_reserve(int64_t positions) override {
        const bool ok = run_->kv_reserve(positions);
        sync_kv_pool();
        return ok;
    }
    bool kv_fits(int slot, int64_t positions) const override { return run_->kv_fits(slot, positions); }
    int prefill_chunk() const override { return (pf_ && pf_->available()) ? pf_->chunk_size() : 0; }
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
    // The file through a small buffer: K0, V0, K1, V1, ... of the QSA layers as stash() lays them out; the pooled
    // index rows are in the head
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override { return run_->stash_plane_bytes(); }
    backend::SnapLayout snap_layout() const override { return run_->snap_layout(); }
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
        return vram_tick_.tick_pool(info_.vram_bytes, kv_pool_, run_->stream());
    }
    bool take_park_request() override { return vram_tick_.take_park_request(); }
    backend::KvPoolStats kv_pool_stats() const override { return kv_pool_.snapshot(); }

    void draft(int, const float*, int) override { q4_unsupported("the DFlash drafter"); }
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
        if (run_->cur_mut().pos + n > max_ctx_) throw std::runtime_error("CUDA qwen4exp: context length exceeded");
        run_->ensure_kv_capacity(s, run_->cur_mut().pos + n);
        if (run_->has_mtp() && run_->cur().pos > 0) run_->mtp_fill(-1);
        run_->invalidate_pass_window(s);
        const backend::PrefillYield y = pf_yield_.for_slot([this, s] { run_->use_slot(s); });
        pf_->run({s, &run_->cur_mut(), tokens, n, nll, run_->offload_engine(), run_->mtp_engine(), &prefill_abort(),
                  image_rows_, y.fn ? &y : nullptr},
                 run_->stream());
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
        for (int s = 0; s < run_->seqs(); ++s) {
            const bool act = run_->slot_active(s);
            const auto& st = run_->at(s);
            const size_t vram_kv =
                act ? static_cast<size_t>(std::min(st.kv_cap, st.kv_hot)) * run_->layout().kv_row() : 0;
            kv_pool_.set_slot_state(s, act, vram_kv, act ? kv_cold_total(st.kv_k_cold, st.kv_v_cold) : 0);
        }
    }

    DeviceInfo dev_;
    int64_t max_ctx_ = 0;
    uint32_t vocab_ = 0;
    uint32_t hidden_ = 0;
    bool mrope_ok_ = false;
    backend::ScratchLoan loan_;                       // the image encoder in the borrowed arena
    const backend::ImageRows* image_rows_ = nullptr;  // rows of the images of the next prefill (set_image_rows)
    std::unique_ptr<Q4Weights> w_;
    std::unique_ptr<Q4Runner> run_;
    std::unique_ptr<Q4PrefillEngine> pf_;
    PrefillYieldHook pf_yield_;  // the server's hook for the others' turn inside a long prefill
    backend::KvPool kv_pool_;
    CudaVramTicker vram_tick_;
    backend::PassCosts pass_costs_{};
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Qwen4ExpModel& m, const backend::CreateOptions& o) {
    return std::make_unique<Q4CudaBackend>(m, o);
}

}  // namespace tona::cuda
