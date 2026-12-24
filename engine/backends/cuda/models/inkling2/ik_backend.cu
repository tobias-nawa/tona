// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA Backend for inkling2_loop (Inkling-2-Mini): IkForward behind the Backend interface. One sequence (seqs() == 1),
// no drafter and no MTP head. A pass of nb tokens runs the tokens one after the other; commit(m < nb) rolls the
// convolution histories back and replays m tokens (the caches need nothing: global rows are appended, the rings of the
// local layers are wider than a pass). Everything is resident: the context is what the VRAM leaves after the weights.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/cuda/cache_rule/state_block_copy.h"
#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/host_read.h"
#include "backends/cuda/kv_pieces.h"
#include "backends/cuda/models/inkling2/ik_draft.h"
#include "backends/cuda/models/inkling2/ik_expert_order.h"
#include "backends/cuda/models/inkling2/ik_forward.h"
#include "backends/cuda/models/inkling2/ik_geometry.h"
#include "backends/cuda/models/inkling2/ik_make_plan.h"
#include "backends/cuda/models/inkling2/ik_mem_stages.h"
#include "backends/cuda/models/inkling2/ik_ring_budget.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/vision_lend.h"
#include "backends/cuda/vram_tick.h"
#include "core/host_logits.h"
#include "core/memory/host_leave.h"
#include "core/memory/kv_fit.h"
#include "core/memory/kv_rows.h"
#include "core/memory/resident_slots.h"
#include "models/inkling/host_read_price.h"
#include "models/inkling/kv_format.h"
#include "models/inkling/pass_choice.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_geometry.h"

namespace tona::cuda {
namespace {

class IkCudaBackend final : public backend::Backend {
public:
    IkCudaBackend(const Inkling2LoopModel& m, const backend::CreateOptions& o)
        : dev_(init_device_for_kv()),
          h_(m.hp()),
          use_drafter_(ik_enable_drafter(m, dev_, o.max_ctx, o.drafter != nullptr)),
          drafter_skipped_(o.drafter != nullptr && !use_drafter_),
          chunk_(ik_choose_pass(m, dev_, o.max_ctx, use_drafter_)),
          plan_(ik_make_plan(m, dev_, o.max_ctx, chunk_, use_drafter_)),
          max_ctx_(plan_.max_ctx) {
        if (o.mtp) throw std::runtime_error("CUDA inkling2_loop: an MTP head is not supported");
        backend::warn_host_short("cuda inkling2", plan_.host_short_bytes);
        // Everything but the KV rows first (weights, experts, drafter, state, the work buffers of every pass shape and
        // the graphs), then the free memory is measured and the rows get what is left above the reserve
        const int64_t planned_ctx = max_ctx_;
        if (env::flag("TONA_CUDA_ALLOC_CHECK")) ik_log_plan(plan_, chunk_, dev_);
        IkMemStages stages;
        fw_ =
            std::make_unique<IkForward>(m, max_ctx_, chunk_, plan_.vram_experts_per_layer, plan_.vram_experts_by_layer,
                                        IkForwardFlags{dev_.has_watchdog ? wddm_flush_layers(dev_.wait_ms) : 0, true,
                                                       plan_.fp8_dense, plan_.ring_parts});
        vram_tick_.init(dev_);
        (void)allow_loan(loan_, 0, o);  // the page reader borrows the global caches between passes
        const IkStagePlan sp = ik_stage_plan(m, h_, chunk_, use_drafter_ && o.drafter, plan_.vram_expert_bytes);
        stages.mark("state", sp.state);
        if (use_drafter_ && o.drafter) {
            dr_ = std::make_unique<IkDrafter>(*o.drafter, m, fw_->kv_rows());
            fw_->set_feat_taps(dr_->target_layers());
        }
        stages.mark("drafter", sp.drafter);
        if (dr_ && env::flag("TONA_CUDA_ALLOC_CHECK"))
            std::fprintf(
                stderr,
                "cuda inkling2: drafter holds %zu MiB in weights and rings (the stage above is what the card took)\n",
                dr_->vram_bytes() >> 20);
        fw_->warm();
        stages.mark("weights and pass buffers", sp.weights);
        fw_->warm_graphs();
        stages.mark("graphs", sp.graphs);
        fw_->prepare_snapshots();  // the buffers a request would allocate
        if (dr_) dr_->save(static_cast<cudaStream_t>(fw_->stream_raw()));
        stages.mark("snapshots", sp.snapshots);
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
        if (drafter_skipped_) info_.drafter_skipped = "not enough VRAM next to the other programs on the card";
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
        rs_.set_rows(max_ctx_);
        rs_.use(0);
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
        loan_.check_pass();
        if (!rs_.reserve(pos() + nb)) throw std::runtime_error("CUDA inkling2_loop: no KV rows left for this pass");
        ensure_loaded();
        rewind_pending();
        sl().last_pos = pos();
        padded_.resize((size_t)nb * h_.vocab);
        fw_->forward(tokens, nb, nb, padded_.data());
        sl().pending.assign(tokens, tokens + nb);
        for (int i = 0; i < nb; ++i)  // rows of the tokenizer's vocabulary, as the server reads them
            std::memcpy(logits_.data() + (size_t)i * h_.vocab_real, padded_.data() + (size_t)i * h_.vocab,
                        (size_t)h_.vocab_real * sizeof(float));
        stats_.launches += nb;
        return logits_.data();
    }

    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        if (k != 1) throw std::logic_error("CUDA inkling2_loop: one slot per pass");
        use_slot(slots[0]);
        return forward(tok, n[0]);
    }

    void commit(int m) override {
        const int nb = (int)sl().pending.size();
        if (m < 1 || m > nb) throw std::logic_error("CUDA inkling2_loop: commit out of range");
        ensure_loaded();
        if (m < nb) {  // zero-replay GPU rollback of convolution histories + position rewind
            fw_->commit_hist(m);
            fw_->set_pos(pos() + m);
        }
        sl().tokens.insert(sl().tokens.end(), sl().pending.begin(), sl().pending.begin() + m);
        sl().pending.clear();
        rs_.note_used(pos());
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        loan_.check_pass();
        if (n <= 0) return;
        if (pos() + n > max_ctx_) throw std::runtime_error("CUDA inkling2_loop: context length exceeded");
        if (nll) backend::check_prompt_ids(tokens, n, h_.vocab_real, false, "CUDA inkling2_loop prefill");
        if (!rs_.reserve(pos() + n)) throw std::runtime_error("CUDA inkling2_loop: no KV rows left for this prompt");
        ensure_loaded();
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
            sl().tokens.insert(sl().tokens.end(), tokens + i, tokens + i + c);
            rs_.note_used(pos());
        }
    }

    int prefill_chunk() const override { return chunk_; }

    void reset() override {
        // Test hook: after the load a request allocates nothing (docs/use/environment.md)
        if (env::flag("TONA_CUDA_ALLOC_CHECK") && fw_->allocs_since_seal() > 0)
            std::fprintf(stderr, "cuda inkling2: %llu device allocations since the load\n",
                         (unsigned long long)fw_->allocs_since_seal());
        rs_.reset();
        if (rs_.loaded() == rs_.cur()) fw_->set_pos(0);
    }
    void recover() override {
        fw_->recover();  // every conversation is gone: the device is blank and no slot has state or rows
        for (int s = 0; s < kSlots; ++s) rs_.deactivate(s);
        if (dr_) dr_->reset(static_cast<cudaStream_t>(fw_->stream_raw()));
    }
    // The global caches (one block) go to host RAM and come back to the same addresses between passes; everything else
    // the passes read (convolution state, local rings, the save point, the drafter) stays where it is and is never
    // lent. No room in host RAM: nothing is lent and the caller reads on the CPU.
    void* lend_scratch(size_t bytes) override { return block_loan_.lend(*fw_, loan_, bytes, live_spans()); }
    size_t lend_capacity() const override { return fw_->kv_block_bytes(); }
    void return_scratch() override { block_loan_.give_back(*fw_, loan_); }

    int64_t pos() const override { return (int64_t)sl().tokens.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return sl().tokens; }

    void save_state() override {
        if (!sl().pending.empty()) throw std::logic_error("CUDA inkling2_loop: save_state with uncommitted pass");
        ensure_loaded();
        fw_->save();
        if (dr_) dr_->save(static_cast<cudaStream_t>(fw_->stream_raw()));
        sl().has_saved = true;
        sl().snap_tokens = sl().tokens;
    }
    void load_state() override {
        if (!sl().has_saved) throw std::logic_error("CUDA inkling2_loop: load_state without save_state");
        ensure_loaded();
        fw_->restore();
        if (dr_) dr_->restore(static_cast<cudaStream_t>(fw_->stream_raw()));
        sl().tokens = sl().snap_tokens;
        fw_->set_pos((int64_t)sl().tokens.size());
        sl().pending.clear();
        sl().draft_toks.clear();
        sl().draft_probs.clear();
    }
    bool has_state() const override { return sl().has_saved; }
    const std::vector<int32_t>& snap_tokens() const override { return sl().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return slots_[(size_t)s].snap_tokens; }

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
        if (!sl().has_saved) throw std::logic_error("CUDA inkling2_loop: stash without save_state");
        auto st = static_cast<cudaStream_t>(fw_->stream_raw());
        s.pos = (int64_t)sl().snap_tokens.size();
        s.tokens = sl().snap_tokens;
        if (rs_.loaded() == rs_.cur()) {
            s.state.resize(state_bytes());
            ik_export_saved(*fw_, dr_.get(), s.state.data(), st);
        } else {
            s.state = sl().saved;  // the save point went to host memory when the other conversation took the device
        }
        s.kv.clear(), s.dring.clear(), s.pool.clear();
    }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override {
        return kv_plane_read(kv_planes().at(plane), row0, rows, scratch, static_cast<cudaStream_t>(fw_->stream_raw()));
    }
    size_t stash_bytes() const override {
        return sl().has_saved ? state_bytes() + sl().snap_tokens.size() * kv_row_bytes() : 0;
    }
    void unstash(const backend::HostSnap& s) override {
        if (!snap_fits(s)) throw std::runtime_error("CUDA inkling2_loop: incompatible snapshot");
        auto st = static_cast<cudaStream_t>(fw_->stream_raw());
        if (!rs_.reserve(s.pos)) throw std::runtime_error("CUDA inkling2_loop: no KV rows left for the conversation");
        ensure_loaded(false);
        ik_import_saved(*fw_, dr_.get(), s.state.data(), st);
        kv_planes_write(kv_planes(), (size_t)s.pos, s.kv_data(), st, s.kv_view != nullptr);
        fw_->restore();
        if (dr_) dr_->restore(st);
        sl().tokens = sl().snap_tokens = s.tokens;
        fw_->set_pos(s.pos);
        sl().has_saved = true;
        sl().pending.clear();
        sl().draft_toks.clear();
        sl().draft_probs.clear();
        rs_.note_used(s.pos);
    }
    bool snap_fits(const backend::HostSnap& s) const override {
        return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == (size_t)s.pos && s.state.size() == state_bytes() &&
               s.kv_size() == (size_t)s.pos * kv_row_bytes();
    }
    size_t state_bytes() const override { return fw_->state_bytes() + (dr_ ? dr_->state_bytes() : 0); }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return fw_->kv_row_bytes() + (dr_ ? dr_->kv_row_bytes() : 0); }

    // Two conversations in two regions of the caches; their state swaps through host memory (core/memory/
    // resident_slots.h), one conversation per turn (slot_state_swap). As many as the table says (kvrows::engine_slots).
    static constexpr int kSlots = 2;
    int seqs() const override {
        return std::min(kSlots, kvrows::engine_slots("inkling-2-mini-iq3_s", kvrows::Backend::Cuda));
    }
    int slot() const override { return rs_.cur(); }
    bool slot_active(int s) const override { return rs_.active(s); }
    void use_slot(int s) override { rs_.use(s); }
    bool deactivate_slot(int s) override { return rs_.deactivate(s); }
    bool slot_state_swap() const override { return true; }
    void load_slot() override { ensure_loaded(); }
    bool kv_reserve(int64_t positions) override { return rs_.reserve(positions); }
    bool kv_fits(int slot, int64_t positions) const override { return rs_.fits(slot, positions); }
    int kv_blocker() const override { return rs_.blocker(); }
    void inject_swap_fault() override { rs_.inject_import_fault(); }  // test only
    bool vram_tick() override {
        return vram_tick_.tick(info_.vram_bytes, static_cast<cudaStream_t>(fw_->stream_raw()));
    }
    bool take_park_request() override { return vram_tick_.take_park_request(); }

    void set_draft_anchor(int32_t tok) override { sl().draft_anchor = tok; }

    void draft(int m, const float*, int nb) override {
        sl().draft_toks.clear();
        sl().draft_probs.clear();
        if (!dr_) {
            if (drafter_skipped_) return;
            unsupported("the DFlash drafter");
        }
        ensure_loaded();
        auto st = static_cast<cudaStream_t>(fw_->stream_raw());
        if (m > 0) dr_->inject(fw_->feat_dev(), m, sl().last_pos, st);
        if (nb > 1) {
            dr_->draft(
                {sl().draft_anchor, pos(), nb - 1, static_cast<const DevBuf*>(fw_->lm_head_buf()), fw_->lm_head_type()},
                sl().draft_toks, sl().draft_probs, st);
        }
    }

    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override {
        if (drafter_skipped_) {
            tokens.clear();
            probs.clear();
            return true;
        }
        if (!dr_ || sl().draft_toks.empty()) return false;
        tokens = sl().draft_toks;
        probs = sl().draft_probs;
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
        if (sl().pending.empty()) return;
        fw_->commit_hist(0);
        fw_->set_pos(pos());
        sl().pending.clear();
    }

    [[noreturn]] static void unsupported(const char* what) {
        throw std::runtime_error(std::string("CUDA inkling2_loop: ") + what + " is not supported");
    }

    struct Slot {
        std::vector<int32_t> tokens, pending, snap_tokens;
        std::vector<int32_t> draft_toks;
        std::vector<float> draft_probs;
        int32_t draft_anchor = 0;
        int64_t last_pos = 0;
        bool has_saved = false, live_valid = false;
        backend::Bytes live, saved;  // the live state and the save point while another conversation has the device
    };
    // The rows each resident conversation has written in its region of the global caches (an uncommitted pass
    // included); the state of the one that does not run is on the host and is not in the block
    std::vector<backend::RowSpan> live_spans() const {
        std::vector<backend::RowSpan> v;
        for (int s = 0; s < kSlots; ++s)
            if (const backend::KvSeg* r = rs_.regions().find(s)) {
                const Slot& c = slots_[(size_t)s];
                v.push_back({(size_t)r->row0, std::min((size_t)r->rows, c.tokens.size() + c.pending.size())});
            }
        return v;
    }
    Slot& sl() { return slots_[(size_t)rs_.cur()]; }
    const Slot& sl() const { return slots_[(size_t)rs_.cur()]; }
    // The device holds the state of the running conversation: the other one's goes to host memory first
    void ensure_loaded(bool import = true) {
        rs_.ensure_loaded(import);
        fw_->set_pos(pos() + (int64_t)sl().pending.size());
    }
    // What ResidentSlots asks of this backend: the copies of the state and the rows (target and drafter)
    struct SwapOps {
        IkCudaBackend& b;
        cudaStream_t st() const { return static_cast<cudaStream_t>(b.fw_->stream_raw()); }
        void bind(int64_t row0, int64_t rows) {
            b.fw_->set_region(row0, rows);
            if (b.dr_) b.dr_->set_region(row0);
        }
        void move_rows(int64_t from, int64_t to, int64_t n) {
            b.fw_->move_rows(from, to, n);
            if (b.dr_) b.dr_->move_rows(from, to, n, st());
        }
        void export_live(int slot) {
            Slot& o = b.slots_[(size_t)slot];
            const size_t n = b.state_bytes();
            o.live.resize(n + b.fw_->feat_bytes());
            b.fw_->export_live(o.live.data());
            if (b.dr_) b.dr_->export_live(o.live.data() + b.fw_->state_bytes(), st());
            if (o.has_saved) o.saved.resize(n), ik_export_saved(*b.fw_, b.dr_.get(), o.saved.data(), st());
            b.fw_->export_feat(o.live.data() + n);
            o.live_valid = true;
        }
        void import_live(int slot) {
            Slot& o = b.slots_[(size_t)slot];
            b.fw_->import_live(o.live.data());
            if (b.dr_) b.dr_->import_live(o.live.data() + b.fw_->state_bytes(), st());
            if (o.has_saved) ik_import_saved(*b.fw_, b.dr_.get(), o.saved.data(), st());
            b.fw_->import_feat(o.live.data() + b.state_bytes());
        }
        void blank() {
            b.fw_->reset();
            if (b.dr_) b.dr_->reset(st());
        }
        void drop(int slot) { b.slots_[(size_t)slot] = Slot{}; }
        void drop_copy(int slot) {
            Slot& o = b.slots_[(size_t)slot];
            o.live.clear(), o.saved.clear(), o.live_valid = false;
        }
        bool has_copy(int slot) const { return b.slots_[(size_t)slot].live_valid; }
    };

    DeviceInfo dev_;
    size_t measured_vram_ = 0;
    const Inkling2Hparams& h_;
    bool use_drafter_ = false;
    bool drafter_skipped_ = false;
    int chunk_ = kIkMaxPass;  // tokens per prefill pass (the widest pass of the forward)
    IkVramPlan plan_{};
    int64_t max_ctx_ = 0;
    std::unique_ptr<IkForward> fw_;
    std::unique_ptr<IkDrafter> dr_;
    std::array<Slot, kSlots> slots_;
    SwapOps ops_{*this};
    backend::ResidentSlots<SwapOps, kSlots> rs_{ops_};
    std::vector<float> logits_;
    std::vector<float> padded_;
    backend::ScratchLoan loan_;
    BlockLoan block_loan_;
    CudaVramTicker vram_tick_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Inkling2LoopModel& m, const backend::CreateOptions& o) {
    return std::make_unique<IkCudaBackend>(m, o);
}

}  // namespace tona::cuda
