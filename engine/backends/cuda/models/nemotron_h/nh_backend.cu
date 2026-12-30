// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA Backend implementation of tona::backend::Backend for nemotron_h_moe (Bolt 74B).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/host_read.h"
#include "backends/cuda/kv_env.h"
#include "backends/cuda/kv_pieces.h"
#include "backends/cuda/kv_plan.h"
#include "backends/cuda/models/nemotron_h/nh_cache.h"
#include "backends/cuda/models/nemotron_h/nh_draft.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/nemotron_h/nh_prefill.h"
#include "backends/cuda/models/nemotron_h/nh_runner.h"
#include "backends/cuda/models/nemotron_h/nh_weights.h"
#include "backends/cuda/prefill_yield_common.h"
#include "backends/cuda/refusal.h"
#include "backends/cuda/start_outside_dev.h"
#include "backends/cuda/vision_lend.h"
#include "backends/cuda/vram_audit.h"
#include "backends/cuda/vram_tick.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "models/model_registry.h"
#include "models/nemotron_h/miss_curve_data.h"

namespace tona::cuda {

namespace {

[[noreturn]] void nh_unsupported(const char* what) {
    throw std::runtime_error(std::string("CUDA nemotron_h_moe: ") + what + " is not supported");
}

int nh_seqs_from_env() { return static_cast<int>(std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, backend::SMAX)); }

OffloadLimits nh_read_limits(const DeviceInfo& dev, int64_t max_ctx, int seqs, size_t extra_reserve) {
    OffloadLimits lim;
    lim.max_ctx = max_ctx;
    lim.seqs = seqs;
    lim.free_ram_bytes = static_cast<size_t>(std::max(0.0, backend::free_ram_for_plan_bytes()));
    lim.total_ram_bytes = static_cast<size_t>(std::max(0.0, backend::total_ram_bytes()));
    lim.priority = backend::priority();
    lim.has_watchdog = dev.has_watchdog;
    lim.free_vram = effective_free_vram(dev.free_vram, dev.total_vram, lim.free_ram_bytes, dev.integrated);
    lim.reserve_vram =
        cuda_startup_reserve_bytes(lim.free_vram, dev.total_vram, dev.has_watchdog, dev.integrated) + extra_reserve;
    const double vram_gb = backend::vram_limit_gb();
    if (vram_gb > 0.0) lim.vram_cap_bytes = static_cast<size_t>(vram_gb * 1e9);
    const double ram_gb = backend::ram_cap_gb();
    if (ram_gb > 0.0) lim.ram_cap_bytes = static_cast<size_t>(ram_gb * 1e9);
    lim.forced_slots = static_cast<int>(env::integer("TONA_EXPERT_SLOTS", -1));
    lim.enable_mtp = false;
    lim.requested_prefill_chunk = static_cast<int>(env::integer("TONA_PREFILL_CHUNK", 0));
    lim.can_map_host = dev.can_map_host && (env::integer("TONA_CUDA_HOST_EMBD", 1) != 0);
    return lim;
}

// Where the KV cells lie and, with the context on auto (TONA_CTX_AUTO), how far it goes (cache_choice.h); the rates are
// this card's: its memory bandwidth and the rate its kernels read mapped host memory at, measured once. Returns true
// when the pool of moving pages drove the choice.
bool apply_cache_rule(const NemotronHMoeModel& m, const DeviceInfo& dev, const NhSeqLayout& sl, const KvShape& shape,
                      OffloadLimits& lim, KvPlanOptions& opt) {
    if (dev.integrated) return false;
    const WeightPlan wp = m.plan();
    NhCacheInput in;
    in.weights = &wp, in.hp = &m.hp(), in.layers = &m.layers(), in.layout = &sl, in.shape = shape;
    in.limits = lim, in.options = opt;
    in.step = moe_step_shape(wp, static_cast<int>(m.hp().n_expert_max), sl.kv_row_bytes, dev.bw_gbps * 1e9,
                             host_read_bytes_per_s(), host_copy_bytes_per_s());
    in.curve = kNemotronHMissCurve;
    const bool ctx_auto = env::integer("TONA_CTX_AUTO", 0) != 0;
    const int64_t asked = lim.max_ctx;
    size_t granule = 0;
    if (nh_slot_pool_possible(m, granule) && sl.n_moe > 0 && sl.n_attn > 0) {
        size_t sum_exp = 0;
        for (const NemotronLayer& l : m.layers()) {
            if (l.kind == BoltBlockKind::Moe && l.n_expert > 0)
                sum_exp +=
                    nh_align256(l.moe.up_exps->bytes / l.n_expert) + nh_align256(l.moe.down_exps->bytes / l.n_expert);
        }
        const int ranges = sl.kv_v_cell[0] > 0 ? 2 : 1;
        const int n_buf = static_cast<int>(sl.n_attn) * ranges;
        const backend::PageShape ps{granule, static_cast<int>(sl.n_moe),
                                    1,       sum_exp / sl.n_moe,
                                    n_buf,   sl.kv_row_bytes / static_cast<size_t>(n_buf),
                                    true};
        if (!nh_apply_grow(in, ctx_auto, ps, lim, opt)) return false;
        log_cache_choice(asked, lim, opt);
        return true;
    }
    if (!nh_apply(in, ctx_auto, lim, opt)) return false;
    log_cache_choice(asked, lim, opt);
    return false;
}

struct NhPlanInputs {
    const NemotronHMoeModel& m;
    const NhSeqLayout& sl;
    const KvPlanOptions& kv_opt;
    const OffloadLimits& lim;
    const backend::CreateOptions& o;
    const KvShape& shape;
    bool paged = false;
};

// The plan with the image encoder beside the model: kept free only where the arena of the borrowed layers cannot take
// it. The second chat is decided inside, on the limits of each try.
VisionPlan<NhOffloadPlan> plan_with_images(const NhPlanInputs& in) {
    const auto plan_fn = [&](const OffloadLimits& l) {
        return plan_kv_split<NhOffloadPlan>(in.shape, l, in.kv_opt, [&](const OffloadLimits& h) {
            return plan_nh_offload_vram(in.m.plan(), in.m.hp(), in.m.layers(), in.sl, h);
        });
    };
    return plan_with_vision<NhOffloadPlan>(
        in.lim, in.o,
        [&](OffloadLimits& l) {
            if (in.paged)
                l.seq_step = 0;
            else
                choose_seq_step(l, plan_fn, nullptr, kContextLossShare);
            return plan_lowering_ctx(l, plan_fn, [](const NhOffloadPlan& p) { return p.base.dense_fits; });
        },
        // The arena is allocated only when the borrowed layers hold the whole pool: the pool is its least size
        [](const NhOffloadPlan& p) {
            return p.base.borrow_prefill_scratch && !p.base.resident ? p.base.prefill_pool_bytes : size_t{0};
        });
}

// The cold KV cells of the prefill (kv_cold_stage_run.h): the scratch holds the largest layer's cell size
ColdStageSpec stage_spec(const OffloadPlan& p, const NhSeqLayout& sl) {
    ColdStageSpec s{p.stage_cells, 0, 0, "nemotron_h_moe", sl.kv_k_cell, sl.kv_v_cell};
    for (size_t i = 0; i < sl.kv_k_cell.size(); ++i) {
        s.k_one = std::max(s.k_one, sl.kv_k_cell[i]);
        s.v_one = std::max(s.v_one, sl.kv_v_cell[i]);
    }
    return s;
}

// The cold KV scratch of the prefill did not fit the loan of the tail layers
void log_stage_off(const OffloadPlan& p) {
    if (p.stage_wanted_bytes == 0) return;
    std::fprintf(
        stderr,
        "CUDA nemotron_h_moe: cold KV staging for the prefill is off: %.0f MiB of scratch do not fit the loan of "
        "the tail layers; the prefill reads the cold cells over PCIe\n",
        static_cast<double>(p.stage_wanted_bytes) / 1048576.0);
}

class NhCudaBackend final : public backend::Backend {
public:
    NhCudaBackend(const NemotronHMoeModel& m, const backend::CreateOptions& o)
        : dev_(init_device_for_kv()), max_ctx_(o.max_ctx), vocab_(m.hp().vocab), hidden_(m.hp().d) {
        if (o.drafter && (o.feat_layers.empty() || nh_seqs_from_env() != 1))
            nh_unsupported("the DFlash drafter with other settings than one slot and its feature layers");
        if (o.mtp) nh_unsupported("an external MTP head");
        const int seqs = nh_seqs_from_env();
        KvPlanOptions kv_opt = kv_options_from_env(dev_, tona::model_descriptor(tona::ArchId::NemotronHMoe).kv_formats);
        const NhSeqLayout sl = compute_nh_seq_layout(m.hp(), m.layers(), kv_opt.int8);
        const bool kv_int8 = sl.kv_int8();
        const size_t est = o.drafter ? NhDrafter::estimate_bytes(*o.drafter) : 0;
        const size_t dr_res = nh_drafter_reserve(est);
        OffloadLimits lim = nh_read_limits(dev_, max_ctx_, seqs, dr_res);
        const OutsideKey okey = outside_key_for(dev_, m.gguf(), seqs);
        apply_outside(lim, okey);
        int used = 0;  // experts a token uses in the MoE blocks
        for (const NemotronLayer& l : m.layers()) used = std::max<int>(used, static_cast<int>(l.n_used));
        const KvShape shape{1, 0, sl.kv_row_bytes, sl.kv_row_bytes, 0, used};
        OffloadLimits rule_lim = with_vision_reserved(lim, o);
        const bool paged = apply_cache_rule(m, dev_, sl, shape, rule_lim, kv_opt);
        lim.max_ctx = rule_lim.max_ctx;
        const int64_t planned_ctx = lim.max_ctx;  // after the rule: only what the dense weights force counts as lowered
        const auto vp = plan_with_images({m, sl, kv_opt, lim, o, shape, paged});
        NhOffloadPlan op = vp.op;  // a copy: the profile path is set on it below
        lim = vp.lim;
        op.base.lend_bytes = allow_loan(loan_, vp.lend, o);
        note_lowered_ctx("CUDA nemotron_h_moe", planned_ctx, lim.max_ctx, seqs);
        max_ctx_ = op.base.max_ctx;
        log_kv_split(op.base, lim.max_ctx, sl.kv_row_bytes, kv_int8);
        log_stage_off(op.base);
        if (!op.base.dense_fits) {
            throw std::runtime_error(cuda_refusal_text("Nemotron H", op.base.fixed_vram_bytes,
                                                       op.base.usable_vram_bytes, lim.reserve_vram, dev_));
        }
        VramStepper vs{"nemotron_h", dev_.free_vram};
        const auto get_free = [] {
            size_t f = 0, t = 0;
            cudaMemGetInfo(&f, &t);
            return f;
        };
        op.base.profile_path = o.profile_path;
        w_ = std::make_unique<NhWeights>(m, op, &sl);
        vs.step(get_free, "weights", w_->total_bytes(), dev_round_loss().load());
        run_ = std::make_unique<NhRunner>(dev_, *w_, m, max_ctx_, seqs, NhKvOptions{op.base.kv_hot, kv_int8});
        vs.step(get_free, "runner", run_->allocated_bytes(), dev_round_loss().load());
        if (o.drafter) {
            const LcEmbed emb{w_->tok_embd().ptr(), w_->tok_embd().type, w_->tok_embd().row_bytes, m.hp().vocab};
            drafter_ = std::make_unique<NhDrafter>(*o.drafter, *w_, emb, run_->stream());
            if (drafter_->tap_layers() != o.feat_layers)
                nh_unsupported("feature layers that differ from the drafter's");
            run_->set_feature_taps(drafter_->feat_pass(), drafter_->tap_layers());
            snap_ring_.alloc(drafter_->ring_bytes());
        }
        if (op.base.prefill_chunk > 0) {
            pf_ = std::make_unique<NhPrefillEngine>(m, *w_, op.base.prefill_chunk, max_ctx_, run_->stream(),
                                                    stage_spec(op.base, sl));
        }
        vs.step(get_free, "drafter and prefill", late_bytes(), dev_round_loss().load());
        vram_tick_.init(dev_);
        pass_costs_ = cuda_pass_costs_nemotron_h(dev_.bw_gbps, w_->pinned_bytes() == 0, w_->experts_pinned());
        info_.name = dev_.arch_name;
        info_.vram_bytes = w_->total_bytes() + run_->allocated_bytes() + (pf_ ? pf_->allocated_bytes() : 0) +
                           (drafter_ ? drafter_->bytes() : 0);
        info_.pinned_bytes = w_->pinned_bytes() + run_->kv_cold_bytes();
        info_.kv_bytes = static_cast<size_t>(seqs) *
                         (3 * sl.recurrent + static_cast<size_t>(std::min(max_ctx_, op.base.kv_hot)) * sl.kv_row_bytes);
        info_.expert_slots = w_->min_slots();
        info_.kv_format = kv_int8 ? "int8" : "F16";
        info_.kv_fast_ctx = kv_fast_ctx_of(op.base);
        log_vram_audit(op.base, lim, dr_res, okey);
    }

    // Bytes the drafter and the prefill engine allocated after the runner
    size_t late_bytes() const { return (pf_ ? pf_->allocated_bytes() : 0) + (drafter_ ? drafter_->bytes() : 0); }

    // The load line of the plan against the allocation (vram_audit.h)
    void log_vram_audit(const OffloadPlan& plan, const OffloadLimits& lim, size_t drafter_reserve,
                        const OutsideKey& okey) const {
        size_t free_after = 0, total_after = 0;
        cudaMemGetInfo(&free_after, &total_after);
        const size_t run = run_->allocated_bytes() + (drafter_ ? drafter_->bytes() : 0);
        const size_t pf = pf_ ? pf_->allocated_bytes() : 0;
        size_t cache_now = w_->slot_pool() ? info_.kv_bytes : 0;  // VMM pool pages sit in w_->total_bytes()
        for (int s = 0; !w_->slot_pool() && s < run_->seqs(); ++s) {
            if (!run_->slot_active(s)) continue;
            const auto& st = run_->at(s);
            cache_now += 3 * run_->layout().recurrent +
                         static_cast<size_t>(std::min(st.kv_cap, st.kv_hot)) * run_->layout().kv_row_bytes;
        }
        const VramAudit au{"nemotron_h", dev_.free_vram, free_after, w_->total_bytes(), run,
                           pf,           info_.kv_bytes, cache_now,  drafter_reserve};
        std::fprintf(stderr, "%s\n", vram_audit_text(plan, lim.reserve_vram, au).c_str());
        record_outside(okey, lim, au);
    }

    // Pinned experts back to the system under RAM pressure, and again when it is gone: only while the compute and copy
    // streams are idle, so no copy reads the block that goes (pin/host_exps_tier.h)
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
        sync_stats();
        return lg;
    }

    void commit(int m) override { run_->commit(m); }

    // The arena the prefill borrows from the tail layers' expert slots (see CudaBackend::lend_scratch of qwen35moe)
    void* lend_scratch(size_t bytes) override {
        return loan_.lend(bytes, w_->borrow_ptr(), w_->lend_bytes(), [&] {
            cuda_check(cudaDeviceSynchronize(), "lend_scratch sync");
            const LendBlock& b = w_->lend_block();
            log_lend(bytes, b.units_for(bytes));
            if (NhOffloadEngine* off = run_->offload_engine())
                off->evict_layers(b.evict_start(b.units_for(bytes)), b.units_for(bytes));
        });
    }
    size_t lend_capacity() const override { return w_->lend_bytes(); }
    void return_scratch() override { loan_.give_back(); }

    // Rows as wide as the hidden size; the model has no RoPE, so no positions come with them
    bool set_image_rows(const backend::ImageRows* rows) override {
        if (rows && rows->width != static_cast<int>(hidden_)) return false;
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
            throw std::runtime_error("CUDA nemotron_h_moe: a prompt with images needs the batched prefill");
        if (batched && (n >= min_pf || images))
            prefill_chunked(tokens, n, nll);
        else
            prefill_forward(tokens, n, nll);
        sync_stats();
    }

    bool kv_reserve(int64_t positions) override { return run_->kv_reserve(positions); }
    bool kv_fits(int slot, int64_t positions) const override { return run_->kv_fits(slot, positions); }
    int prefill_chunk() const override { return (pf_ && pf_->available()) ? pf_->chunk_size() : 0; }
    bool supports_prefill_layer_yield() const override { return pf_ && pf_->available(); }
    double prefill_pause_ms() const override { return PrefillYieldHook::pause_ms(); }
    void set_prefill_yield(const backend::PrefillYield& y) override { pf_yield_.set(y); }
    void reset() override {
        run_->reset();
        has_ring_ = false;
    }
    void recover() override {
        run_->recover();
        has_ring_ = false;
    }
    int64_t pos() const override { return run_->cur().pos; }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return run_->cur().tokens; }

    void save_state() override {
        run_->save_state();
        if (drafter_) drafter_->save_ring(snap_ring_.as<uint8_t>()), has_ring_ = true;
    }
    void load_state() override {
        run_->load_state();
        if (drafter_ && has_ring_) drafter_->load_ring(snap_ring_.as<uint8_t>());
    }
    bool has_state() const override { return run_->cur().has_saved; }
    const std::vector<int32_t>& snap_tokens() const override { return run_->cur().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return run_->at(s).snap_tokens; }
    void stash(backend::HostSnap& s) const override {
        run_->stash(s);
        s.dring.clear();
        if (drafter_ && has_ring_)
            s.dring.assign(snap_ring_.as<uint8_t>(), snap_ring_.as<uint8_t>() + snap_ring_.bytes());
    }
    // The file through a small buffer: K then V of every attention layer as stash() lays them out; the states and the
    // drafter ring are the head
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override { return run_->stash_plane_bytes(); }
    void stash_head(backend::HostSnap& s) const override {
        run_->stash_head(s);
        s.dring.clear();
        if (drafter_ && has_ring_)
            s.dring.assign(snap_ring_.as<uint8_t>(), snap_ring_.as<uint8_t>() + snap_ring_.bytes());
    }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override {
        return run_->stash_kv_rows(plane, row0, rows, scratch);
    }
    size_t stash_bytes() const override {
        if (!has_state()) return 0;
        return run_->stash_bytes() + (drafter_ && has_ring_ ? snap_ring_.bytes() : 0);
    }
    void unstash(const backend::HostSnap& s) override {
        if (!snap_fits(s)) throw std::runtime_error("CUDA nemotron_h_moe: incompatible snap");
        run_->unstash(s);
        if (drafter_ && !s.dring.empty() && s.dring.size() == snap_ring_.bytes()) {
            std::memcpy(snap_ring_.as<uint8_t>(), s.dring.data(), s.dring.size());
            has_ring_ = true;
            drafter_->load_ring(snap_ring_.as<uint8_t>());
        } else if (drafter_) {
            has_ring_ = false;
        }
    }
    bool snap_fits(const backend::HostSnap& s) const override {
        return run_->snap_fits(s) && (s.dring.empty() || (drafter_ && s.dring.size() == snap_ring_.bytes()));
    }
    size_t state_bytes() const override { return run_->layout().recurrent; }
    size_t dring_bytes() const override { return drafter_ ? drafter_->ring_bytes() : 0; }
    size_t kv_row_bytes() const override { return run_->layout().kv_row_bytes; }

    int seqs() const override { return run_->seqs(); }
    int slot() const override { return run_->slot(); }
    void use_slot(int s) override { run_->use_slot(s); }
    bool slot_active(int s) const override { return run_->slot_active(s); }
    bool deactivate_slot(int s) override { return run_->deactivate_slot(s); }
    bool vram_tick() override {
        ram_tick(true);
        return vram_tick_.tick(info_.vram_bytes, run_->stream());
    }
    bool take_park_request() override { return vram_tick_.take_park_request(); }

    void draft(int m, const float* emb, int nb) override {
        if (!drafter_) nh_unsupported("the DFlash drafter");
        drafter_->draft(m, emb, nb, run_->cur().pos);
    }
    const float* draft_logits() const override {
        return drafter_ && drafter_->host_mode() ? drafter_->host_logits() : nullptr;
    }
    const float* draft_hidden() const override {
        return drafter_ && drafter_->host_mode() ? drafter_->host_hidden() : nullptr;
    }
    const float* draft_anchor() const override {
        return drafter_ && drafter_->host_mode() ? drafter_->host_anchor() : nullptr;
    }
    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override {
        return drafter_ && drafter_->result(tokens, probs);
    }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return false; }
    const backend::PassCosts* pass_costs() const override { return &pass_costs_; }
    backend::MtpPick mtp_fill(int32_t) override { nh_unsupported("MTP"); }
    backend::MtpPick mtp_step(int32_t) override { nh_unsupported("MTP"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { nh_unsupported("MTP"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    // Chunked prefill; the drafter gets the features of the last kWindow positions and injects them afterwards
    void prefill_chunked(const int32_t* tokens, int n, std::vector<float>* nll) {
        if (run_->cur_mut().pos + n > max_ctx_)
            throw std::runtime_error("CUDA nemotron_h_moe: context length exceeded");
        run_->ensure_kv_capacity(run_->slot(), run_->cur().pos + n);
        const int64_t end = run_->cur().pos + n;
        const int64_t base = std::max<int64_t>(run_->cur().pos, end - NhDrafter::kWindow);
        NhPrefillTaps taps;
        if (drafter_) taps = {drafter_->feat_window(), &drafter_->tap_layers(), base};
        const int s = run_->slot();
        const backend::PrefillYield y = pf_yield_.for_slot([this, s] { run_->use_slot(s); });
        pf_->run({&run_->cur_mut(), tokens, n, nll, run_->offload_engine(), drafter_ ? &taps : nullptr,
                  &prefill_abort(), image_rows_, y.fn ? &y : nullptr},
                 run_->stream());
        if (drafter_) drafter_->inject_window(base, static_cast<int>(end - base));
    }

    // Short prompts: ordinary passes, the drafter follows each one
    void prefill_forward(const int32_t* tokens, int n, std::vector<float>* nll) {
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
            if (drafter_) drafter_->draft(nb, nullptr, 0, run_->cur().pos);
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
            stats_.gpu_direct = os->promoted;
            stats_.upload_bytes = os->upload_bytes;
            stats_.cpu_s = os->cpu_s;
        }
    }

    DeviceInfo dev_;
    int64_t max_ctx_ = 0;
    uint32_t vocab_ = 0;
    uint32_t hidden_ = 0;
    backend::ScratchLoan loan_;                       // the image encoder in the borrowed arena
    const backend::ImageRows* image_rows_ = nullptr;  // rows of the images of the next prefill (set_image_rows)
    std::unique_ptr<NhWeights> w_;
    std::unique_ptr<NhRunner> run_;
    std::unique_ptr<NhPrefillEngine> pf_;
    PrefillYieldHook pf_yield_;  // the server's hook for the others' turn inside a long prefill
    std::unique_ptr<NhDrafter> drafter_;
    PinnedBuf snap_ring_;
    bool has_ring_ = false;
    CudaVramTicker vram_tick_;
    backend::PassCosts pass_costs_{};
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const NemotronHMoeModel& m, const backend::CreateOptions& o) {
    return std::make_unique<NhCudaBackend>(m, o);
}

}  // namespace tona::cuda
