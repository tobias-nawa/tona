// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA Backend for inkling2_loop (Inkling-2-Mini): IkForward behind the Backend interface. One sequence (seqs() == 1),
// no drafter and no MTP head. A pass of nb tokens runs the tokens one after the other; commit(m < nb) rolls the
// convolution histories back and replays m tokens (the caches need nothing: global rows are appended, the rings of the
// local layers are wider than a pass). Everything is resident: the context is what the VRAM leaves after the weights.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/host_read.h"
#include "backends/cuda/kv_pieces.h"
#include "backends/cuda/models/inkling2/ik_draft.h"
#include "backends/cuda/models/inkling2/ik_expert_order.h"
#include "backends/cuda/models/inkling2/ik_forward.h"
#include "backends/cuda/models/inkling2/ik_geometry.h"
#include "backends/cuda/models/inkling2/ik_mem_stages.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/vram_tick.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/kv_fit.h"
#include "models/inkling/host_read_price.h"
#include "models/inkling/kv_format.h"
#include "models/inkling/pass_choice.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_geometry.h"

namespace tona::cuda {

namespace {

// The decode speed lost with a placement of experts (models/inkling/host_read_price.h): the picks that miss in each
// layer over its visits, at the rate the card reads mapped host memory (measured at the start) times the share a decode
// pass reaches, against the time of a token with every expert resident. A rate that could not be measured counts as
// almost nothing, so no expert is moved for context.
std::function<double(const std::vector<int>&)> ik_decode_loss(const Inkling2Hparams& h, const IkVramBudget& b,
                                                              const DeviceInfo& dev) {
    inkling::HostReadShape s;
    s.n_layer = b.n_layer, s.loop_start = b.loop_start, s.loop_end = b.loop_end, s.loop_count = b.loop_count;
    s.n_expert = b.n_expert, s.n_used = (int)h.n_used, s.dense_bytes = b.dense_weights;
    s.layer_expert_bytes = b.layer_expert_bytes;
    const double measured = host_read_bytes_per_s();
    constexpr double kUnmeasured = 1e6;  // bytes per second: a price so high that the rule keeps every expert
    return inkling::make_decode_loss(std::move(s), dev.bw_gbps * 1e9,
                                     (measured > 0.0 ? measured : kUnmeasured) * inkling::kDecodeBandwidthShare,
                                     b.cold_share);
}

IkVramBudget ik_make_budget(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass,
                            bool has_drafter = false) {
    const Inkling2Hparams& h = m.hp();
    double host_ram = backend::free_ram_bytes();
    const size_t free_ram_b = static_cast<size_t>(std::max(0.0, host_ram));
    size_t usable = effective_free_vram(dev.free_vram, dev.total_vram, free_ram_b, dev.integrated);
    const size_t reserve = cuda_startup_reserve_bytes(usable, dev.total_vram, dev.has_watchdog, dev.integrated);
    const double cap_gb = backend::vram_limit_gb();
    if (cap_gb > 0.0) usable = std::min(usable, (size_t)(cap_gb * 1e9));
    const size_t total_w = ik_weight_bytes(m);
    const size_t exp_w = ik_expert_weight_bytes(m);
    IkVramBudget b{};
    b.free_vram = (int64_t)usable;
    b.reserve = (int64_t)reserve;
    b.total_vram = (int64_t)dev.total_vram;
    b.held_by_others = dev.integrated ? -1 : b.total_vram - (int64_t)dev.free_vram;
    b.dense_weights = (int64_t)(total_w - exp_w);
    b.expert_weights = (int64_t)exp_w;
    b.state_and_work = (int64_t)(2 * ik_state_bytes(h, pass) + ik_work_bytes(h, pass, has_drafter));
    b.drafter_vram = has_drafter ? (int64_t)kDrafterVram : 0;
    b.kv_per_pos = (int64_t)ik_kv_row_bytes(h) + (has_drafter ? (int64_t)ik_drafter_kv_row_bytes(h) : 0);
    b.wanted_ctx = wanted;
    b.native_ctx = (int64_t)h.native_context;
    b.n_expert = (int)h.n_expert;
    b.n_layer = (int)h.n_layer;
    b.loop_start = (int)h.loop_start;
    b.loop_end = (int)h.loop_end;
    b.loop_count = (int)h.loop_count;
    b.layer_expert_bytes.reserve(h.n_layer);
    for (const Inkling2Layer& L : m.layers()) {
        int64_t lb = 0;
        if (L.moe.gate_exps) lb += (int64_t)L.moe.gate_exps->bytes;
        if (L.moe.down_exps) lb += (int64_t)L.moe.down_exps->bytes;
        b.layer_expert_bytes.push_back(lb);
    }
    b.cold_share = ik_expert_order(m).cold_share;
    b.auto_ctx = env::integer("TONA_CTX_AUTO", 0) != 0;
    b.decode_loss = ik_decode_loss(h, b, dev);
    b.can_map_host = dev.can_map_host;
    if (const double ram_cap = backend::ram_limit_gb(); ram_cap > 0.0) host_ram = std::min(host_ram, ram_cap * 1e9);
    b.free_host_ram = inkling::free_host_bytes_after_headroom(host_ram);
    return b;
}

IkVramPlan ik_make_plan(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass,
                        bool has_drafter = false) {
    return plan_ik_vram(ik_make_budget(m, dev, wanted, pass, has_drafter));
}

bool ik_enable_drafter(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, bool requested) {
    if (!requested || env::flag("TONA_CUDA_FORCE_DRAFTER")) return requested;
    const IkVramBudget bw = ik_make_budget(m, dev, wanted, kIkMaxPass, true);
    const IkVramBudget bn = ik_make_budget(m, dev, wanted, kIkMaxPass, false);
    try {
        const IkVramPlan pn = plan_ik_vram(bn);
        const IkVramPlan pw = plan_ik_vram(bw);
        if (!ik_should_skip_drafter(bw, pw, pn)) return true;
        std::fprintf(stderr,
                     "inkling offload: skipping DSpark on tight VRAM (would drop loop-core experts from %d/%d to "
                     "%d/%d; set TONA_CUDA_FORCE_DRAFTER=1 to force)\n",
                     ik_loop_core_min_slots(bn, pn), bw.n_expert, ik_loop_core_min_slots(bw, pw), bw.n_expert);
        return false;
    } catch (const std::runtime_error&) {
        try {
            (void)plan_ik_vram(bn);
            std::fprintf(stderr, "inkling offload: skipping DSpark on tight VRAM (dense + drafter exceeds budget)\n");
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    }
}

// The prefill chunk (the widest pass): 1,024 or 512, by the comparison of time in models/inkling/pass_choice.h (the
// faster prefill of the wide pass against the decode lost on the experts its buffers push to host RAM). Never above
// 1,024: 2,048 gave 12 % less prefill at 17K and 2 % more at 58K, and costs 816 MiB (ABBA 2026-12-23).
int ik_choose_pass(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, bool has_drafter = false) {
    const int forced = (int)env::integer("TONA_IK_PREFILL_CHUNK", 0);
    if (forced) return std::clamp(forced, 128, kIkWidestPass);
    if (dev.has_watchdog && dev.total_vram <= (9ULL << 30)) return kIkMaxPass;
    // the placement each pass leaves, and what it costs in decode speed
    auto placed = [&](int pass) {
        try {
            return ik_make_plan(m, dev, wanted, pass, has_drafter).vram_experts_by_layer;
        } catch (const std::runtime_error&) {
            return std::vector<int>{};  // the card does not start with this pass
        }
    };
    const std::vector<int> narrow = placed(kIkMaxPass), wide = placed(kIkDefaultPass);
    if (wide.empty()) return kIkMaxPass;
    if (narrow.empty()) return kIkDefaultPass;
    const auto loss = ik_make_budget(m, dev, wanted, kIkDefaultPass, has_drafter).decode_loss;
    return tona::inkling::pass_tradeoff(loss(narrow), loss(wide)).wide_pays ? kIkDefaultPass : kIkMaxPass;
}

class IkCudaBackend final : public backend::Backend {
public:
    IkCudaBackend(const Inkling2LoopModel& m, const backend::CreateOptions& o)
        : dev_(init_device()),
          h_(m.hp()),
          use_drafter_(ik_enable_drafter(m, dev_, o.max_ctx, o.drafter != nullptr)),
          drafter_skipped_(o.drafter != nullptr && !use_drafter_),
          chunk_(ik_choose_pass(m, dev_, o.max_ctx, use_drafter_)),
          plan_(ik_make_plan(m, dev_, o.max_ctx, chunk_, use_drafter_)),
          max_ctx_(plan_.max_ctx) {
        if (o.mtp) throw std::runtime_error("CUDA inkling2_loop: an MTP head is not supported");
        // Everything but the KV rows first (weights, experts, drafter, state, the work buffers of every pass shape and
        // the graphs), then the free memory is measured and the rows get what is left above the reserve
        const int64_t planned_ctx = max_ctx_;
        IkMemStages stages;
        fw_ =
            std::make_unique<IkForward>(m, max_ctx_, chunk_, plan_.vram_experts_per_layer, plan_.vram_experts_by_layer,
                                        IkForwardFlags{dev_.has_watchdog ? wddm_flush_layers(dev_.wait_ms) : 0, true});
        vram_tick_.init(dev_);
        stages.mark("state", ik_state_bytes(h_, chunk_));
        if (use_drafter_ && o.drafter) {
            dr_ = std::make_unique<IkDrafter>(*o.drafter, m, fw_->kv_rows());
            fw_->set_feat_taps(dr_->target_layers());
        }
        stages.mark("drafter", dr_ ? kDrafterVram : 0);
        fw_->warm();
        stages.mark("weights and pass buffers", ik_weight_bytes(m) - ik_expert_weight_bytes(m) +
                                                    (size_t)plan_.vram_expert_bytes +
                                                    ik_work_bytes(h_, chunk_, dr_ != nullptr));
        fw_->warm_graphs();
        stages.mark("graphs", 0);
        fw_->prepare_snapshots();  // the buffers a request would allocate
        if (dr_) dr_->save(static_cast<cudaStream_t>(fw_->stream_raw()));
        stages.mark("snapshots", ik_state_bytes(h_, chunk_));  // the plan counts the state twice
        if (env::flag("TONA_CUDA_ALLOC_CHECK"))
            std::fprintf(stderr, "cuda inkling2: load stages: %s; the plan saw %zu MiB free and %lld positions\n",
                         stages.text().c_str(), (size_t)dev_.free_vram >> 20, (long long)planned_ctx);
        fit_kv(planned_ctx);
        fw_->seal();
        logits_.resize((size_t)backend::BMAX * h_.vocab_real);
        info_.name = dev_.arch_name;
        const size_t host_b = fw_->host_bytes();
        info_.vram_bytes = measured_vram_;  // the difference of the free memory over the whole load
        info_.pinned_bytes = host_b;
        info_.kv_bytes = (size_t)max_ctx_ * ik_kv_row_bytes(h_);
        info_.kv_format = kv8::state_name(inkling::kv_format_for(h_));
        info_.expert_slots = fw_->vram_experts();
        if (host_b > 0) {
            const int core_e = (h_.loop_start < plan_.vram_experts_by_layer.size())
                                   ? plan_.vram_experts_by_layer[h_.loop_start]
                                   : fw_->vram_experts();
            const int outer_e =
                !plan_.vram_experts_by_layer.empty() ? plan_.vram_experts_by_layer[0] : fw_->vram_experts();
            std::fprintf(stderr,
                         "inkling offload: core %d/%d, outer %d/%d experts/layer in VRAM (avg %d, %.2f GB total), %.2f "
                         "GB in host RAM\n",
                         core_e, (int)h_.n_expert, outer_e, (int)h_.n_expert, fw_->vram_experts(),
                         (double)info_.vram_bytes / 1e9, (double)host_b / 1e9);
        }
    }

    // The rows the card holds above the reserve, measured after everything else is allocated. The graphs hold the
    // cache addresses, so they are captured again once the rows have their size.
    void fit_kv(int64_t planned) {
        size_t free_b = 0, total_b = 0;
        cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");  // everything but the KV rows is in
        const int64_t row = (int64_t)ik_kv_row_bytes(h_) + (dr_ ? (int64_t)ik_drafter_kv_row_bytes(h_) : 0);
        const int64_t held = (int64_t)(fw_->kv_bytes_held() + (dr_ ? dr_->kv_bytes_held() : 0));
        const int64_t reserve = (int64_t)cuda_startup_reserve_bytes(free_b + (size_t)held, dev_.total_vram,
                                                                    dev_.has_watchdog, dev_.integrated);
        const int64_t avail = (int64_t)free_b + held;
        const backend::KvFit fit = backend::kv_rows_that_fit(planned, avail, reserve, row);
        if (fit.rows < 1) throw std::runtime_error("CUDA inkling2_loop: no room for a KV cache above the reserve");
        fw_->resize_kv(fit.rows);
        if (dr_) dr_->resize_ctx(fit.rows);
        max_ctx_ = fw_->max_ctx();
        fw_->warm_graphs();
        fw_->reset();
        std::fprintf(stderr, "cuda inkling2: work buffers %zu MiB (plan %lld MiB)%s%s\n", fw_->work_bytes() >> 20,
                     (long long)(ik_work_bytes(h_, chunk_, dr_ != nullptr) >> 20),
                     env::flag("TONA_CUDA_ALLOC_CHECK") ? "; " : "",
                     env::flag("TONA_CUDA_ALLOC_CHECK") ? fw_->work_report().c_str() : "");
        cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        measured_vram_ = dev_.free_vram > free_b ? dev_.free_vram - free_b : 0;  // free before the load less after
        std::fprintf(
            stderr, "%s\n",
            backend::kv_fit_log_line("cuda inkling2", fit, planned, avail, reserve, (size_t)fit.rows * row).c_str());
    }

    backend::Info info() const override { return info_; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        if (nb < 1 || nb > backend::BMAX) throw std::logic_error("CUDA inkling2_loop: pass width out of range");
        if (pos() + nb > max_ctx_) throw std::runtime_error("CUDA inkling2_loop: context length exceeded");
        rewind_pending();
        last_pos_ = pos();
        padded_.resize((size_t)nb * h_.vocab);
        fw_->forward(tokens, nb, nb, padded_.data());
        pending_.assign(tokens, tokens + nb);
        for (int i = 0; i < nb; ++i)  // rows of the tokenizer's vocabulary, as the server reads them
            std::memcpy(logits_.data() + (size_t)i * h_.vocab_real, padded_.data() + (size_t)i * h_.vocab,
                        (size_t)h_.vocab_real * sizeof(float));
        stats_.launches += nb;
        return logits_.data();
    }

    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        if (k != 1 || slots[0] != 0) throw std::logic_error("CUDA inkling2_loop: one sequence only");
        return forward(tok, n[0]);
    }

    void commit(int m) override {
        const int nb = (int)pending_.size();
        if (m < 1 || m > nb) throw std::logic_error("CUDA inkling2_loop: commit out of range");
        if (m < nb) {  // zero-replay GPU rollback of convolution histories + position rewind
            fw_->commit_hist(m);
            fw_->set_pos(pos() + m);
        }
        tokens_.insert(tokens_.end(), pending_.begin(), pending_.begin() + m);
        pending_.clear();
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (n <= 0) return;
        if (pos() + n > max_ctx_) throw std::runtime_error("CUDA inkling2_loop: context length exceeded");
        if (nll) backend::check_prompt_ids(tokens, n, h_.vocab_real, false, "CUDA inkling2_loop prefill");
        rewind_pending();
        if (nll) nll->assign((size_t)n - 1, 0.0f);
        const bool det = env::flag("TONA_DETERMINISTIC");
        const int chunk = ik_prefill_step_chunk(chunk_, nll != nullptr, det, backend::BMAX);
        const bool force_wide = nll != nullptr || !det;
        for (int i = 0; i < n; i += chunk) {
            throw_if_prefill_aborted();
            const int c = std::min(chunk, n - i);
            const int64_t p0 = pos();
            padded_.resize((size_t)c * h_.vocab);
            fw_->forward(tokens + i, c, nll ? c : 0, padded_.data(), force_wide);
            if (dr_) dr_->inject(fw_->feat_dev(), c, p0, static_cast<cudaStream_t>(fw_->stream_raw()));
            for (int t = 0; nll && t < c && i + t + 1 < n; ++t)
                (*nll)[(size_t)(i + t)] =
                    (float)backend::neg_log_p(padded_.data() + (size_t)t * h_.vocab, h_.vocab_real, tokens[i + t + 1]);
            tokens_.insert(tokens_.end(), tokens + i, tokens + i + c);
        }
    }

    int prefill_chunk() const override { return chunk_; }

    void reset() override {
        // Test hook: after the load a request allocates nothing (docs/use/environment.md)
        if (env::flag("TONA_CUDA_ALLOC_CHECK") && fw_->allocs_since_seal() > 0)
            std::fprintf(stderr, "cuda inkling2: %llu device allocations since the load\n",
                         (unsigned long long)fw_->allocs_since_seal());
        fw_->reset();
        if (dr_) dr_->reset(static_cast<cudaStream_t>(fw_->stream_raw()));
        tokens_.clear();
        pending_.clear();
        draft_toks_.clear();
        draft_probs_.clear();
        has_saved_ = false;
        snap_tokens_.clear();
    }
    void recover() override {
        fw_->recover();
        if (dr_) dr_->reset(static_cast<cudaStream_t>(fw_->stream_raw()));
        tokens_.clear();
        pending_.clear();
        draft_toks_.clear();
        draft_probs_.clear();
        has_saved_ = false;
        snap_tokens_.clear();
    }
    int64_t pos() const override { return (int64_t)tokens_.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }

    void save_state() override {
        if (!pending_.empty()) throw std::logic_error("CUDA inkling2_loop: save_state with uncommitted pass");
        fw_->save();
        if (dr_) dr_->save(static_cast<cudaStream_t>(fw_->stream_raw()));
        has_saved_ = true;
        snap_tokens_ = tokens_;
    }
    void load_state() override {
        if (!has_saved_) throw std::logic_error("CUDA inkling2_loop: load_state without save_state");
        fw_->restore();
        if (dr_) dr_->restore(static_cast<cudaStream_t>(fw_->stream_raw()));
        tokens_ = snap_tokens_;
        fw_->set_pos((int64_t)tokens_.size());
        pending_.clear();
        draft_toks_.clear();
        draft_probs_.clear();
    }
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }

    // The file goes through a small buffer: head = saved states, planes = global visits, then the DSpark drafter
    std::vector<KvPlane> kv_planes() const { return ik_kv_planes(*fw_, dr_.get()); }
    void stash(backend::HostSnap& s) const override {
        stash_head(s);
        s.kv.resize((size_t)s.pos * kv_row_bytes());
        kv_planes_read(kv_planes(), (size_t)s.pos, s.kv.data(), static_cast<cudaStream_t>(fw_->stream_raw()));
    }
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override { return kv_plane_widths(kv_planes()); }
    void stash_head(backend::HostSnap& s) const override {
        if (!has_saved_) throw std::logic_error("CUDA inkling2_loop: stash without save_state");
        auto st = static_cast<cudaStream_t>(fw_->stream_raw());
        s.pos = (int64_t)snap_tokens_.size();
        s.tokens = snap_tokens_;
        s.state.resize(state_bytes());
        ik_export_saved(*fw_, dr_.get(), s.state.data(), st);
        s.kv.clear(), s.dring.clear(), s.pool.clear();
    }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override {
        return kv_plane_read(kv_planes().at(plane), row0, rows, scratch, static_cast<cudaStream_t>(fw_->stream_raw()));
    }
    size_t stash_bytes() const override {
        return has_saved_ ? state_bytes() + snap_tokens_.size() * kv_row_bytes() : 0;
    }
    void unstash(const backend::HostSnap& s) override {
        if (!snap_fits(s)) throw std::runtime_error("CUDA inkling2_loop: incompatible snapshot");
        auto st = static_cast<cudaStream_t>(fw_->stream_raw());
        ik_import_saved(*fw_, dr_.get(), s.state.data(), st);
        kv_planes_write(kv_planes(), (size_t)s.pos, s.kv_data(), st);
        fw_->restore();
        if (dr_) dr_->restore(st);
        tokens_ = snap_tokens_ = s.tokens;
        fw_->set_pos(s.pos);
        has_saved_ = true;
        pending_.clear();
        draft_toks_.clear();
        draft_probs_.clear();
    }
    bool snap_fits(const backend::HostSnap& s) const override {
        return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == (size_t)s.pos && s.state.size() == state_bytes() &&
               s.kv_size() == (size_t)s.pos * kv_row_bytes();
    }
    size_t state_bytes() const override { return fw_->state_bytes() + (dr_ ? dr_->state_bytes() : 0); }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return fw_->kv_row_bytes() + (dr_ ? dr_->kv_row_bytes() : 0); }

    int seqs() const override { return 1; }
    int slot() const override { return 0; }
    void use_slot(int s) override {
        if (s != 0) throw std::logic_error("CUDA inkling2_loop: one sequence only");
    }
    bool vram_tick() override {
        return vram_tick_.tick(info_.vram_bytes, static_cast<cudaStream_t>(fw_->stream_raw()));
    }
    bool take_park_request() override { return vram_tick_.take_park_request(); }

    void set_draft_anchor(int32_t tok) override { draft_anchor_ = tok; }

    void draft(int m, const float*, int nb) override {
        draft_toks_.clear();
        draft_probs_.clear();
        if (!dr_) {
            if (drafter_skipped_) return;
            unsupported("the DFlash drafter");
        }
        auto st = static_cast<cudaStream_t>(fw_->stream_raw());
        if (m > 0) dr_->inject(fw_->feat_dev(), m, last_pos_, st);
        if (nb > 1) {
            dr_->draft(
                {draft_anchor_, pos(), nb - 1, static_cast<const DevBuf*>(fw_->lm_head_buf()), fw_->lm_head_type()},
                draft_toks_, draft_probs_, st);
        }
    }

    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override {
        if (drafter_skipped_) {
            tokens.clear();
            probs.clear();
            return true;
        }
        if (!dr_ || draft_toks_.empty()) return false;
        tokens = draft_toks_;
        probs = draft_probs_;
        return true;
    }

    const backend::PassCosts* pass_costs() const override {
        if (!dr_) return nullptr;
        static const backend::PassCosts kCosts = [] {
            backend::PassCosts c{};
            // Measured on RTX 4090 with DSpark Q8_0 (research/measurements/2026-12-02-inkling-dspark-cuda-4090.md):
            // decode(1) 7.2 ms, verify(4) 13.3 ms, verify(8) 20.4 ms, draft(4) 1.8 ms
            const double dp[] = {0.0, 7.2, 9.5, 11.4, 13.3, 15.1, 16.9, 18.7, 20.4};
            for (int i = 0; i <= std::min(backend::BMAX, 8); ++i) c.dflash_pass[i] = dp[i];
            c.dflash_drf = 1.8;
            c.dflash_gate = false;
            return c;
        }();
        return &kCosts;
    }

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
    void rewind_pending() {
        if (pending_.empty()) return;
        fw_->commit_hist(0);
        fw_->set_pos(pos());
        pending_.clear();
    }

    [[noreturn]] static void unsupported(const char* what) {
        throw std::runtime_error(std::string("CUDA inkling2_loop: ") + what + " is not supported");
    }

    DeviceInfo dev_;
    size_t measured_vram_ = 0;
    const Inkling2Hparams& h_;
    bool use_drafter_ = false;
    bool drafter_skipped_ = false;
    int chunk_ = kIkMaxPass;  // tokens per prefill pass (the widest pass of the forward)
    IkVramPlan plan_{};
    int64_t max_ctx_ = 0;
    int64_t last_pos_ = 0;
    int32_t draft_anchor_ = 0;
    std::unique_ptr<IkForward> fw_;
    std::unique_ptr<IkDrafter> dr_;
    std::vector<int32_t> draft_toks_;
    std::vector<float> draft_probs_;
    std::vector<float> logits_;
    std::vector<float> padded_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    bool has_saved_ = false;
    CudaVramTicker vram_tick_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Inkling2LoopModel& m, const backend::CreateOptions& o) {
    return std::make_unique<IkCudaBackend>(m, o);
}

}  // namespace tona::cuda
