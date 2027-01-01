// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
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
#include "backends/hip/platform/vram_tick.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/host_leave.h"
#include "core/memory/kv_pool.h"
#include "core/memory/kv_regions.h"
#include "core/memory/kv_rows.h"
#include "core/memory/memory_refusal.h"
#include "core/memory/priority.h"
#include "core/memory/vram_reserve.h"
#include "core/scratch_loan.h"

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

// Two conversations share the one KV buffer of the layers (core/memory/kv_regions.h): each owns a run of rows, the
// first from row 0, the second in the free end. A switch moves no rows. Position p of a conversation is row row0 + p,
// the kernels get the plane pointers shifted by row0, and a pass that would cross the border throws before it writes.
class Mistral3HipBackend final : public backend::Backend {
    // What one conversation holds besides its rows
    struct Slot {
        std::vector<int32_t> tokens, pending, snap_tokens;
        bool has_saved = false;
    };

public:
    Mistral3HipBackend(const Mistral3Model& m, int64_t max_ctx)
        : h_(m.hp()),
          max_ctx_(fit_context(m, max_ctx)),
          fw_(std::make_unique<Forward>(m, max_ctx_)),
          regions_(max_ctx_) {
        loan_.allow(fw_->kv_block_bytes());
        logits_.resize((size_t)backend::BMAX * h_.vocab);
        multi_.resize((size_t)backend::BMAX * kSlots * h_.vocab);
        GuardedCopy::get();  // its pinned bounce ring and copy threads start here, not under memory pressure
        info_.name = hip_arch_name();
        info_.vram_bytes = fw_->vram_bytes();
        info_.kv_bytes = (size_t)max_ctx_ * fw_->kv_row_bytes();
        info_.kv_format =
            tona::kv8::state_name(fw_->kv_state_format());  // what Forward::alloc_kv_and_scratch allocated
        vram_tick_.init(static_cast<size_t>(std::max<int64_t>(0, vram_info_sysfs().total)));
        kv_pool_.init(seqs(), backend::priority());
        vram_tick_.sync_reserve(kv_pool_);
        sync_kv_pool();
    }

    backend::Info info() const override { return info_; }
    bool needs_warm_up() const override { return true; }
    // The backend can hold two conversations (regions of one cache, kv_regions.h); the engine runs as many as the table
    // the installer offers agents from says (kvrows::engine_slots), so a row of one keeps the proven single-slot path
    static constexpr int kSlots = 2;
    int seqs() const override {
        return std::min(kSlots, kvrows::engine_slots("ministral-3-14b", kvrows::Backend::Hip));
    }
    int slot() const override { return cur_; }
    bool slot_active(int s) const override { return s == cur_ || regions_.find(s) != nullptr; }
    void use_slot(int s) override {
        if (s < 0 || s >= kSlots) throw std::out_of_range("HIP mistral3: no such slot");
        cur_ = s;
        bind();
        sync_kv_pool();
    }
    bool deactivate_slot(int s) override {
        if (s < 0 || s >= kSlots) return false;
        regions_.release(s);
        slots_[s] = Slot{};
        if (s == cur_) bind(), fw_->set_pos(0);
        sync_kv_pool();
        return true;
    }
    backend::KvPoolStats kv_pool_stats() const override { return kv_pool_.snapshot(); }
    bool vram_tick() override {
        return vram_tick_.tick(info_.vram_bytes, kv_pool_, hipStreamQuery(nullptr) == hipSuccess);
    }
    bool take_park_request() override { return vram_tick_.take_park_request(); }
    // Pure dense model without a drafter: PassCostModel learns timings online.
    const backend::PassCosts* pass_costs() const override { return nullptr; }
    const backend::Stats& stats() const override { return stats_; }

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

    // The cache of all layers as scratch for the page reader: the used rows of both conversations go to host memory,
    // the block is handed out, and after the return it is cleared and the rows go back to the same addresses (so no
    // pointer or captured graph changes). What lies above the used rows is never read by a pass.
    size_t lend_capacity() const override {
        for (const Slot& s : slots_)
            if (!s.pending.empty()) return 0;
        return fw_->kv_block_bytes();
    }
    // The rows each conversation holds (its region, the positions below its length)
    std::vector<backend::RowSpan> live_rows() const {
        std::vector<backend::RowSpan> live;
        for (int s = 0; s < kSlots; s++) {
            const backend::KvSeg* seg = slot_active(s) ? regions_.find(s) : nullptr;
            const size_t n = slots_[(size_t)s].tokens.size();
            if (seg && n > 0) live.push_back({static_cast<size_t>(seg->row0), n});
        }
        return live;
    }
    void* lend_scratch(size_t bytes) override {
        if (bytes == 0 || bytes > fw_->kv_block_bytes() || lend_capacity() == 0) return nullptr;
        const std::vector<backend::RowSpan> live = live_rows();
        const size_t need = fw_->kv_saved_bytes(live);
        if (static_cast<int64_t>(need) > backend::host_room_now(backend::free_ram_bytes()).leave_floor) return nullptr;
        try {
            parked_.assign(need, 0);
            fw_->kv_block_save(parked_.data(), live);
        } catch (const std::exception&) {
            parked_ = {};
            return nullptr;
        }
        void* p = loan_.lend(bytes, fw_->kv_block(), fw_->kv_block_bytes(), [] {});
        if (!p) parked_ = {};
        return p;
    }
    void return_scratch() override {
        const std::vector<backend::RowSpan> live = live_rows();
        if (hipMemset(fw_->kv_block(), 0, fw_->kv_block_bytes()) != hipSuccess)
            std::fprintf(stderr, "HIP mistral3: clearing the cache block failed\n");
        try {
            fw_->kv_block_load(parked_.data(), live);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "HIP mistral3: the rows did not come back (%s): the conversations start over\n",
                         e.what());
            for (int s = 0; s < kSlots; s++) deactivate_slot(s);
        }
        parked_ = {};
        loan_.give_back();
    }

    const float* forward(const int32_t* tokens, int nb) override {
        loan_.check_pass();
        if (nb < 1 || nb > backend::BMAX) throw std::logic_error("HIP mistral3: pass width out of range");
        if (pos() + nb > max_ctx_) throw std::runtime_error("HIP mistral3: context length exceeded");
        if (!sl().pending.empty()) {
            fw_->set_pos(static_cast<int64_t>(sl().tokens.size()));
            sl().pending.clear();
        }
        if (!reserve_rows(pos() + nb)) throw std::runtime_error("HIP mistral3: no KV rows left for this pass");
        fw_->run(tokens, nb, nb, logits_.data());
        sl().pending.assign(tokens, tokens + nb);
        stats_.launches += nb;
        return logits_.data();
    }

    // Each slot in its own pass, one after the other; the logits of all rows in the order of the slots
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        if (k < 1 || k > kSlots) throw std::logic_error("HIP mistral3: forward over no or too many slots");
        size_t row = 0;
        for (int i = 0; i < k; i++) {
            use_slot(slots[i]);
            const float* lg = forward(tok, n[i]);
            std::copy(lg, lg + (size_t)n[i] * h_.vocab, multi_.begin() + (ptrdiff_t)(row * h_.vocab));
            tok += n[i], row += (size_t)n[i];
        }
        return multi_.data();
    }

    void commit(int m) override {
        const int nb = (int)sl().pending.size();
        if (m < 1 || m > nb) throw std::logic_error("HIP mistral3: commit out of range");
        if (m < nb) fw_->set_pos(pos() + m);
        sl().tokens.insert(sl().tokens.end(), sl().pending.begin(), sl().pending.begin() + m);
        sl().pending.clear();
        regions_.note_used(cur_, pos());
    }

    bool set_image_rows(const backend::ImageRows* rows) override { return fw_->set_image_rows(rows); }

    void record_nll(const float* buf, const int32_t* tokens, int i, int c, int n, std::vector<float>& nll) const {
        for (int t = 0; t < c && i + t + 1 < n; ++t) {
            if (backend::is_virtual_token(tokens[i + t + 1])) continue;
            nll[size_t(i) + size_t(t)] =
                (float)backend::neg_log_p(buf + (size_t)t * h_.vocab, h_.vocab, tokens[i + t + 1]);
        }
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        loan_.check_pass();
        if (n <= 0) return;
        if (pos() + n > max_ctx_) throw std::runtime_error("HIP mistral3: context length exceeded");
        if (nll) backend::check_prompt_ids(tokens, n, h_.vocab, fw_->has_image_rows(), "HIP mistral3 prefill");
        if (!sl().pending.empty()) {
            fw_->set_pos(static_cast<int64_t>(sl().tokens.size()));
            sl().pending.clear();
        }
        if (!reserve_rows(pos() + n)) throw std::runtime_error("HIP mistral3: no KV rows left for this prompt");
        if (nll) nll->assign((size_t)n - 1, 0.0f);
        const int chunk = nll ? 64 : fw_->prefill_chunk();
        std::vector<float> buf;
        if (nll) buf.resize((size_t)chunk * h_.vocab);
        for (int i = 0; i < n; i += chunk) {
            throw_if_prefill_aborted();
            const int c = std::min(chunk, n - i);
            fw_->run(tokens + i, c, nll ? c : 0, nll ? buf.data() : nullptr);
            if (nll) record_nll(buf.data(), tokens, i, c, n, *nll);
            sl().tokens.insert(sl().tokens.end(), tokens + i, tokens + i + c);
            regions_.note_used(cur_, pos());
        }
    }

    int prefill_chunk() const override { return fw_->prefill_chunk(); }

    void reset() override {
        regions_.release(cur_);
        sl() = Slot{};
        bind();
        (*fw_).reset();
        sync_kv_pool();
    }
    int64_t pos() const override { return (int64_t)sl().tokens.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return sl().tokens; }

    void save_state() override {
        if (!sl().pending.empty()) throw std::logic_error("HIP mistral3: save_state with uncommitted pass");
        sl().has_saved = true;
        sl().snap_tokens = sl().tokens;
    }
    void load_state() override {
        if (!sl().has_saved) throw std::logic_error("HIP mistral3: load_state without save_state");
        sl().tokens = sl().snap_tokens;
        fw_->set_pos((int64_t)sl().tokens.size());
        sl().pending.clear();
        regions_.note_used(cur_, pos());
    }
    bool has_state() const override { return sl().has_saved; }
    const std::vector<int32_t>& snap_tokens() const override { return sl().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return slots_[(size_t)s].snap_tokens; }

    void stash(backend::HostSnap& s) const override {
        if (!sl().has_saved) throw std::logic_error("HIP mistral3: stash without save_state");
        s.pos = (int64_t)sl().snap_tokens.size();
        s.tokens = sl().snap_tokens;
        s.state.clear();
        s.kv.resize((size_t)s.pos * fw_->kv_row_bytes());
        fw_->export_kv(s.kv.data(), s.pos, [&s] { s = backend::HostSnap{}; });
        s.dring.clear();
        s.pool.clear();
    }
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override { return fw_->kv_plane_bytes(); }
    void stash_head(backend::HostSnap& s) const override {
        if (!sl().has_saved) throw std::logic_error("HIP mistral3: stash without save_state");
        s.pos = (int64_t)sl().snap_tokens.size();
        s.tokens = sl().snap_tokens;
        s.state.clear(), s.kv.clear(), s.dring.clear(), s.pool.clear();
    }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override {
        fw_->export_kv_rows(plane, row0, rows, scratch);
        return scratch;
    }
    size_t stash_bytes() const override { return sl().has_saved ? sl().snap_tokens.size() * fw_->kv_row_bytes() : 0; }
    void unstash(const backend::HostSnap& s) override {
        if (!snap_fits(s)) throw std::runtime_error("HIP mistral3: incompatible snapshot");
        if (!reserve_rows(s.pos)) throw std::runtime_error("HIP mistral3: no KV rows left for the conversation");
        fw_->import_kv(s.kv_data(), s.pos);
        sl().tokens = sl().snap_tokens = s.tokens;
        fw_->set_pos(s.pos);
        sl().has_saved = true;
        sl().pending.clear();
        regions_.note_used(cur_, s.pos);
    }
    bool snap_fits(const backend::HostSnap& s) const override {
        return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == (size_t)s.pos && s.state.empty() &&
               s.kv_size() == (size_t)s.pos * fw_->kv_row_bytes();
    }
    size_t kv_row_bytes() const override { return fw_->kv_row_bytes(); }

private:
    Slot& sl() { return slots_[(size_t)cur_]; }
    const Slot& sl() const { return slots_[(size_t)cur_]; }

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
        fw_->set_pos(pos() + (int64_t)sl().pending.size());  // a pass that is not committed has run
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

    const Mistral3Hparams& h_;
    int64_t max_ctx_ = 0;
    std::unique_ptr<Forward> fw_;
    backend::KvRegions regions_;
    std::vector<float> logits_, multi_;
    std::array<Slot, kSlots> slots_;
    backend::ScratchLoan loan_;
    std::vector<uint8_t> parked_;  // the live rows of both conversations while the block is lent
    int cur_ = 0;
    int blocker_ = -1;
    HipVramTicker vram_tick_;
    backend::KvPool kv_pool_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Mistral3Model& m, int64_t max_ctx) {
    return std::make_unique<Mistral3HipBackend>(m, max_ctx);
}

}  // namespace tona::gpu::ministral3
