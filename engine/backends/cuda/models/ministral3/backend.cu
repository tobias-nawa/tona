// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/cache_rule/state_block_copy.h"
#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/fp8_limits.h"
#include "backends/cuda/kv/kv_pieces.h"
#include "backends/cuda/models/ministral3/forward.h"
#include "backends/cuda/models/ministral3/kernels.h"
#include "backends/cuda/models/ministral3/work_shapes.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/split_pick.h"
#include "backends/cuda/vram_tick.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/kv_pool.h"
#include "core/memory/kv_regions.h"
#include "core/memory/kv_rows.h"
#include "core/memory/memory_refusal.h"
#include "core/memory/priority.h"
#include "core/scratch_loan.h"

namespace tona::cuda {

namespace {

struct M3Vram {
    size_t free_bytes = 0;
    size_t reserve = 0;
    size_t usable() const { return free_bytes > reserve ? free_bytes - reserve : 0; }
};

M3Vram m3_vram(const DeviceInfo& dev) {
    const size_t free_ram = static_cast<size_t>(std::max(0.0, backend::free_ram_bytes()));
    size_t free_v = effective_free_vram(dev.free_vram, dev.total_vram, free_ram, dev.integrated);
    const auto rcfg =
        backend::VramReserveConfig::from_env(backend::priority(), static_cast<int64_t>(dev.total_vram), dev.integrated);
    const size_t reserve =
        static_cast<size_t>(backend::startup_vram_reserve_bytes(rcfg, static_cast<int64_t>(free_v), 0));
    const double cap_gb = backend::vram_limit_gb();
    if (cap_gb > 0.0) free_v = std::min(free_v, static_cast<size_t>(cap_gb * 1e9));
    return {free_v, reserve};
}

size_t m3_usable_vram(const DeviceInfo& dev) { return m3_vram(dev).usable(); }

int choose_m3_chunk(size_t usable_vram, bool has_watchdog) {
    const int64_t ov = env::integer("TONA_PREFILL_CHUNK", 0);
    if (ov >= 64) return static_cast<int>(std::min<int64_t>(ov, 4096));
    return ministral3::m3_default_chunk(usable_vram, has_watchdog);
}

int choose_m3_splits(const DeviceInfo& dev, const Mistral3Hparams& h) {
    const int64_t ov = env::integer("TONA_CUDA_M3_SPLITS", 0);
    if (ov > 0) return static_cast<int>(std::clamp<int64_t>(ov, 1, ministral3::kM3AttnSplitsMax));
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev.device) != cudaSuccess) sms = 0;
    return m3_attn_splits(sms, dev.bw_gbps, static_cast<int>(h.n_head), static_cast<int>(h.n_head_kv),
                          static_cast<int>(h.head_dim));
}

bool choose_m3_fp8(const DeviceInfo& dev, const Mistral3Hparams& h) {
    return m3_fp8_supported(dev.major, dev.minor, static_cast<int>(h.d), static_cast<int>(h.d_ff),
                            static_cast<int>(h.n_head * h.head_dim)) &&
           (env::integer("TONA_CUDA_FP8", 1) != 0);
}

ministral3::M3Pass choose_m3_pass(const DeviceInfo& dev, const Mistral3Hparams& h, int chunk) {
    return {chunk, choose_m3_fp8(dev, h), choose_m3_splits(dev, h)};
}

// The work buffers are the sum of the shapes the forward pass allocates (ministral3/work_shapes.h), for the pass the
// backend runs with
int64_t fit_context(const DeviceInfo& dev, size_t usable_vram, const Mistral3Model& m, int64_t wanted,
                    const ministral3::M3Pass& pass) {
    const int64_t scratch = static_cast<int64_t>(ministral3::m3_work(m.hp(), pass).total());
    const int64_t fixed = static_cast<int64_t>(ministral3::Forward::weight_bytes(m)) + scratch;
    const int64_t avail = static_cast<int64_t>(usable_vram) - fixed;
    const int64_t row = static_cast<int64_t>(ministral3::Forward::plan_row_bytes(m.hp()));
    const int64_t fit = avail > 0 ? avail / row : 0;
    if (fit < 256) {
        const M3Vram v = m3_vram(dev);
        backend::MemoryRefusal r;
        r.model = "Ministral 3";
        r.needed_bytes = fixed + 256 * row;
        r.reserve_bytes = static_cast<int64_t>(v.reserve);
        r.free_bytes = static_cast<int64_t>(v.free_bytes);
        r.total_bytes = static_cast<int64_t>(dev.total_vram);
        r.held_by_others = dev.integrated ? -1 : r.total_bytes - r.free_bytes;
        throw std::runtime_error(backend::memory_refusal_text(r));
    }
    const int64_t cap = std::min<int64_t>(fit, static_cast<int64_t>(m.hp().native_context));
    return wanted > 0 ? std::min(wanted, cap) : cap;
}

// Two conversations share the one KV buffer of the layers (core/memory/kv_regions.h), as on HIP: each owns a run of
// rows, the first from row 0, the second in the free end. A switch moves no rows. Position p of a conversation is row
// row0 + p, the kernels get the plane pointers shifted by row0, and a pass that would cross the border throws before it
// writes.
class Mistral3CudaBackend final : public backend::Backend {
    // What one conversation holds besides its rows
    struct Slot {
        std::vector<int32_t> tokens, pending, snap_tokens;
        bool has_saved = false;
    };

public:
    Mistral3CudaBackend(const Mistral3Model& m, int64_t max_ctx)
        : dev_(init_device_for_kv()),
          h_(m.hp()),
          usable_vram_(m3_usable_vram(dev_)),
          chunk_(choose_m3_chunk(usable_vram_, dev_.has_watchdog)),
          pass_(choose_m3_pass(dev_, h_, chunk_)),
          reserve_(m3_vram(dev_).reserve),
          max_ctx_(fit_context(dev_, usable_vram_, m, max_ctx, pass_)),
          fw_(std::make_unique<ministral3::Forward>(m, max_ctx_, pass_.chunk, pass_.fp8, pass_.splits,
                                                    dev_.has_watchdog ? wddm_flush_layers(dev_.wait_ms) : 0)),
          regions_(max_ctx_) {
        vram_tick_.init(dev_);
        loan_.allow(fw_->kv_block_bytes());
        logits_.resize(static_cast<size_t>(backend::BMAX) * h_.vocab);
        multi_.resize(static_cast<size_t>(backend::BMAX) * kSlots * h_.vocab);
        info_.name = dev_.arch_name;
        info_.vram_bytes = fw_->vram_bytes();
        info_.kv_bytes = static_cast<size_t>(max_ctx_) * fw_->kv_row_bytes();
        info_.kv_format = tona::kv8::state_name(fw_->kv_state_format());  // what Forward::alloc_buffers allocated
        kv_pool_.init(seqs(), backend::priority());
        kv_pool_.set_vram_reserve_bytes(reserve_, reserve_, 0, vram_tick_.snapshot().adaptive);
        sync_kv_pool();
        log_load(m);
    }

    backend::Info info() const override { return info_; }

    backend::KvPoolStats kv_pool_stats() const override { return kv_pool_.snapshot(); }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        loan_.check_pass();
        if (nb < 1 || nb > backend::BMAX) throw std::logic_error("CUDA mistral3: pass width out of range");
        if (pos() + nb > max_ctx_) throw std::runtime_error("CUDA mistral3: context length exceeded");
        if (!sl().pending.empty()) {
            fw_->set_pos(static_cast<int64_t>(sl().tokens.size()));
            sl().pending.clear();
        }
        if (!reserve_rows(pos() + nb)) throw std::runtime_error("CUDA mistral3: no KV rows left for this pass");
        fw_->run(tokens, nb, nb, logits_.data());
        sl().pending.assign(tokens, tokens + nb);
        stats_.launches += 1;
        return logits_.data();
    }

    // Each slot in its own pass, one after the other; the logits of all rows in the order of the slots
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        if (k < 1 || k > kSlots) throw std::logic_error("CUDA mistral3: forward over no or too many slots");
        size_t row = 0;
        for (int i = 0; i < k; i++) {
            use_slot(slots[i]);
            const float* lg = forward(tok, n[i]);
            std::copy(lg, lg + static_cast<size_t>(n[i]) * h_.vocab,
                      multi_.begin() + static_cast<ptrdiff_t>(row * h_.vocab));
            tok += n[i], row += static_cast<size_t>(n[i]);
        }
        return multi_.data();
    }

    const std::vector<int32_t>& tokens() const override { return sl().tokens; }

    // The cache is lent to the page reader or the image encoder between passes. The live rows of every conversation
    // (its region of the one cache, the rows of an uncommitted pass included) go to host RAM and come back to the same
    // addresses, so the captured decode graph stays valid. No room in host RAM: nothing is lent and the caller reads on
    // the CPU.
    void* lend_scratch(size_t bytes) override { return block_loan_.lend(*fw_, loan_, bytes, live_spans()); }
    size_t lend_capacity() const override { return fw_->kv_block_bytes(); }
    void return_scratch() override { block_loan_.give_back(*fw_, loan_); }

    void commit(int m) override {
        if (m < 0 || m > static_cast<int>(sl().pending.size())) {
            throw std::logic_error("CUDA mistral3: commit out of range");
        }
        sl().tokens.insert(sl().tokens.end(), sl().pending.begin(), sl().pending.begin() + m);
        fw_->set_pos(static_cast<int64_t>(sl().tokens.size()));
        sl().pending.clear();
        regions_.note_used(cur_, pos());
    }

    bool set_image_rows(const backend::ImageRows* rows) override { return fw_->set_image_rows(rows); }

    void record_nll(const float* buf, const int32_t* tokens, int i, int c, int n, std::vector<float>& nll) const {
        for (int t = 0; t < c && i + t + 1 < n; ++t) {
            if (backend::is_virtual_token(tokens[i + t + 1])) continue;
            nll[static_cast<size_t>(i + t)] = static_cast<float>(
                backend::neg_log_p(buf + static_cast<size_t>(t) * h_.vocab, h_.vocab, tokens[i + t + 1]));
        }
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (n <= 0) return;
        loan_.check_pass();
        if (pos() + n > max_ctx_) throw std::runtime_error("CUDA mistral3: context length exceeded");
        if (nll) backend::check_prompt_ids(tokens, n, h_.vocab, fw_->has_image_rows(), "CUDA mistral3 prefill");
        if (!sl().pending.empty()) {
            fw_->set_pos(static_cast<int64_t>(sl().tokens.size()));
            sl().pending.clear();
        }
        if (!reserve_rows(pos() + n)) throw std::runtime_error("CUDA mistral3: no KV rows left for this prompt");
        if (nll) nll->assign(static_cast<size_t>(std::max(0, n - 1)), 0.0f);
        const int chunk = nll ? 64 : chunk_;
        std::vector<float> buf;
        if (nll) buf.resize(static_cast<size_t>(chunk) * h_.vocab);
        for (int i = 0; i < n; i += chunk) {
            throw_if_prefill_aborted();
            const int c = std::min(chunk, n - i);
            fw_->run(tokens + i, c, nll ? c : 0, nll ? buf.data() : nullptr);
            if (nll) record_nll(buf.data(), tokens, i, c, n, *nll);
            sl().tokens.insert(sl().tokens.end(), tokens + i, tokens + i + c);
            regions_.note_used(cur_, pos());
        }
    }

    int prefill_chunk() const override { return chunk_; }

    void reset() override {
        loan_.check_pass();
        regions_.release(cur_);
        sl() = Slot{};
        bind();
        fw_->reset();
        sync_kv_pool();
    }
    void recover() override { reset(); }
    int64_t pos() const override { return static_cast<int64_t>(sl().tokens.size()); }
    int64_t max_ctx() const override { return max_ctx_; }

    void save_state() override {
        if (!sl().pending.empty()) throw std::logic_error("CUDA mistral3: save_state with uncommitted pass");
        sl().has_saved = true;
        sl().snap_tokens = sl().tokens;
    }
    void load_state() override {
        if (!sl().has_saved) throw std::logic_error("CUDA mistral3: load_state without save_state");
        sl().tokens = sl().snap_tokens;
        fw_->set_pos(static_cast<int64_t>(sl().tokens.size()));
        sl().pending.clear();
        regions_.note_used(cur_, pos());
    }
    bool has_state() const override { return sl().has_saved; }
    const std::vector<int32_t>& snap_tokens() const override { return sl().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override {
        return slots_[static_cast<size_t>(s)].snap_tokens;
    }

    void stash(backend::HostSnap& s) const override {
        if (!sl().has_saved) throw std::logic_error("CUDA mistral3: stash without save_state");
        s.pos = static_cast<int64_t>(sl().snap_tokens.size());
        s.tokens = sl().snap_tokens;
        s.state.clear();
        s.kv.resize(static_cast<size_t>(s.pos) * fw_->kv_row_bytes());
        fw_->export_kv(s.kv.data(), s.pos);
        s.dring.clear();
        s.pool.clear();
    }
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override { return kv_plane_widths(fw_->kv_planes()); }
    void stash_head(backend::HostSnap& s) const override {
        if (!sl().has_saved) throw std::logic_error("CUDA mistral3: stash without save_state");
        s.pos = static_cast<int64_t>(sl().snap_tokens.size());
        s.tokens = sl().snap_tokens;
        s.state.clear(), s.kv.clear(), s.dring.clear(), s.pool.clear();
    }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override {
        fw_->export_kv_rows(plane, row0, rows, scratch);
        return scratch;
    }
    size_t stash_bytes() const override { return sl().has_saved ? sl().snap_tokens.size() * fw_->kv_row_bytes() : 0; }
    void unstash(const backend::HostSnap& s) override {
        if (!snap_fits(s)) throw std::runtime_error("CUDA mistral3: incompatible snapshot");
        if (!reserve_rows(s.pos)) throw std::runtime_error("CUDA mistral3: no KV rows left for the conversation");
        fw_->import_kv(s.kv_data(), s.pos, s.kv_view != nullptr);
        sl().tokens = sl().snap_tokens = s.tokens;
        fw_->set_pos(s.pos);
        sl().has_saved = true;
        sl().pending.clear();
        regions_.note_used(cur_, s.pos);
    }
    bool snap_fits(const backend::HostSnap& s) const override {
        return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == static_cast<size_t>(s.pos) && s.state.empty() &&
               s.kv_size() == static_cast<size_t>(s.pos) * fw_->kv_row_bytes();
    }
    size_t state_bytes() const override { return 0; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return fw_->kv_row_bytes(); }

    // The backend can hold two conversations (regions of one cache, kv_regions.h); the engine runs as many as the table
    // the installer offers agents from says (kvrows::engine_slots)
    static constexpr int kSlots = 2;
    int seqs() const override {
        return std::min(kSlots, kvrows::engine_slots("ministral-3-14b", kvrows::Backend::Cuda));
    }
    int slot() const override { return cur_; }
    bool slot_active(int s) const override { return s == cur_ || regions_.find(s) != nullptr; }
    void use_slot(int s) override {
        if (s < 0 || s >= kSlots) throw std::out_of_range("CUDA mistral3: no such slot");
        cur_ = s;
        bind();
        sync_kv_pool();
    }
    bool deactivate_slot(int s) override {
        if (s < 0 || s >= kSlots) return false;
        regions_.release(s);
        slots_[static_cast<size_t>(s)] = Slot{};
        if (s == cur_) bind(), fw_->set_pos(0);
        sync_kv_pool();
        return true;
    }
    // Room for `positions` rows in the current conversation, between passes. False: the rows after its region belong to
    // the other conversation (kv_blocker() names it), or the buffer is too small.
    bool kv_reserve(int64_t positions) override {
        blocker_ = -1;
        return reserve_rows(std::min(positions, max_ctx_));
    }
    bool kv_fits(int slot, int64_t positions) const override {
        return regions_.fits(slot, std::min(positions, max_ctx_));
    }
    int kv_blocker() const override { return blocker_; }
    bool vram_tick() override { return vram_tick_.tick_pool(info_.vram_bytes, kv_pool_); }
    bool take_park_request() override { return vram_tick_.take_park_request(); }

    void draft(int, const float*, int) override { unsupported("DFlash"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return false; }
    // Pure dense model without a drafter: PassCostModel learns timings online.
    const backend::PassCosts* pass_costs() const override { return nullptr; }
    backend::MtpPick mtp_fill(int32_t) override { unsupported("MTP"); }
    backend::MtpPick mtp_step(int32_t) override { unsupported("MTP"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { unsupported("MTP"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    Slot& sl() { return slots_[static_cast<size_t>(cur_)]; }
    const Slot& sl() const { return slots_[static_cast<size_t>(cur_)]; }

    // The kernels work in the rows of the current conversation: its region if it has one, empty while another slot
    // owns rows, else the whole buffer (the first pass places it).
    bool other_owns() const {
        for (int s = 0; s < kSlots; s++)
            if (s != cur_ && regions_.find(s)) return true;
        return false;
    }
    void bind() {
        if (const backend::KvSeg* r = regions_.find(cur_))
            fw_->set_region(r->row0, r->rows);
        else
            fw_->set_region(0, other_owns() ? 0 : max_ctx_);
        fw_->set_pos(pos() + static_cast<int64_t>(sl().pending.size()));  // a pass that is not committed has run
    }

    // The current conversation has the rows for `need` positions: its region is placed, grown into a free neighbor or
    // moved down to a free start. Not while the other conversation holds the rows after it (blocker_ names it).
    bool reserve_rows(int64_t need) {
        if (!regions_.find(cur_) && !regions_.place(cur_)) return blocked_by_other();
        for (;;) {
            const backend::KvGrow g = regions_.grow(cur_, need);
            if (g.kind == backend::KvGrow::Ok) break;
            if (g.kind == backend::KvGrow::Evict) return blocker_ = g.victim, false;
            if (g.kind == backend::KvGrow::Full) return false;
            fw_->move_rows(g.move.from, g.move.to, g.move.rows);
        }
        bind();
        sync_kv_pool();
        return true;
    }
    void sync_kv_pool() {
        for (int s = 0; s < seqs(); s++) {
            const backend::KvSeg* seg = regions_.find(s);
            const size_t kb = seg ? static_cast<size_t>(seg->rows) * fw_->kv_row_bytes() : 0;
            kv_pool_.set_slot_state(s, slot_active(s), kb, 0);
        }
    }
    bool blocked_by_other() {
        for (int s = 0; s < kSlots; s++)
            if (s != cur_ && regions_.find(s)) blocker_ = s;
        return false;
    }

    [[noreturn]] static void unsupported(const char* what) {
        throw std::runtime_error(std::string("CUDA mistral3: ") + what + " is not supported");
    }

    // One line at the load: what the plan counted and what the card has left; with TONA_CUDA_ALLOC_CHECK=1 also every
    // work buffer with its bytes
    void log_load(const Mistral3Model& m) const {
        size_t free_b = 0, total = 0;
        if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) return;
        const ministral3::M3Work work = ministral3::m3_work(h_, pass_);
        const double mib = 1.0 / (1 << 20);
        std::fprintf(stderr,
                     "cuda mistral3: weights %.0f MiB, work buffers %.0f MiB (chunk %d, fp8 %d, splits %d), KV %lld "
                     "positions %.0f MiB; reserve %.0f MiB kept, %.0f MiB free after the load\n",
                     static_cast<double>(ministral3::Forward::weight_bytes(m)) * mib,
                     static_cast<double>(work.total()) * mib, pass_.chunk,
                     ministral3::m3_fp8_active(h_, pass_.fp8) ? 1 : 0, pass_.splits, static_cast<long long>(max_ctx_),
                     static_cast<double>(info_.kv_bytes) * mib, static_cast<double>(reserve_) * mib,
                     static_cast<double>(free_b) * mib);
        if (!env::flag("TONA_CUDA_ALLOC_CHECK")) return;
        for (size_t i = 0; i < ministral3::kBufCount; i++)
            if (work.bytes[i] > 0)
                std::fprintf(stderr, "cuda mistral3: buffer %s %zu\n", ministral3::M3Work::name(i), work.bytes[i]);
    }

    // The rows each conversation has written (its region of the one cache, an uncommitted pass included)
    std::vector<backend::RowSpan> live_spans() const {
        std::vector<backend::RowSpan> v;
        for (int s = 0; s < kSlots; s++)
            if (const backend::KvSeg* r = regions_.find(s)) {
                const Slot& c = slots_[static_cast<size_t>(s)];
                v.push_back({static_cast<size_t>(r->row0),
                             std::min(static_cast<size_t>(r->rows), c.tokens.size() + c.pending.size())});
            }
        return v;
    }

    DeviceInfo dev_;
    const Mistral3Hparams& h_;
    size_t usable_vram_ = 0;
    int chunk_ = ministral3::kM3PrefillChunk;
    ministral3::M3Pass pass_;
    size_t reserve_ = 0;
    int64_t max_ctx_ = 0;
    std::unique_ptr<ministral3::Forward> fw_;
    backend::KvRegions regions_;
    std::vector<float> logits_;
    std::vector<float> multi_;
    std::array<Slot, kSlots> slots_;
    int cur_ = 0;
    int blocker_ = -1;
    backend::KvPool kv_pool_;
    CudaVramTicker vram_tick_;
    backend::ScratchLoan loan_;
    BlockLoan block_loan_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Mistral3Model& m, const backend::CreateOptions& o) {
    if (o.drafter || !o.feat_layers.empty()) throw std::runtime_error("CUDA mistral3: drafter is not supported");
    if (o.mtp) throw std::runtime_error("CUDA mistral3: MTP is not supported");
    return std::make_unique<Mistral3CudaBackend>(m, o.max_ctx);
}

}  // namespace tona::cuda
