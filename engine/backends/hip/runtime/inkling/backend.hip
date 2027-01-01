// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstring>
#include <format>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/platform/hip_device.h"
#include "backends/hip/platform/runtime_probe.h"
#include "backends/hip/platform/vram_sysfs.h"
#include "backends/hip/runtime/inkling/backend.h"
#include "backends/hip/runtime/inkling/card_rates.h"
#include "backends/hip/runtime/inkling/device_arena.h"
#include "backends/hip/runtime/inkling/dspark.h"
#include "backends/hip/runtime/inkling/expert_key.h"
#include "backends/hip/runtime/inkling/outside_hip.h"
#include "backends/hip/runtime/inkling/pass_hash.h"
#include "backends/hip/start_terms.h"
#include "base/env.h"
#include "base/stall.h"
#include "core/experts/pick_order.h"
#include "core/memory/budget.h"
#include "core/memory/host_leave.h"
#include "core/memory/priority.h"
#include "core/memory/vram_reserve.h"
#include "models/inkling/host_read_price.h"
#include "models/inkling/kv_format.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_plan.h"

namespace tona::gpu::inkling {

namespace {

struct InitPlan {
    tona::inkling::VramPlan vram;
    int chunk = Forward::kChunk;
    bool fp8_core = false;
    int64_t reserve = 0;      // bytes of the card that stay free
    backend::OutsideKey key;  // this load, for the bytes it takes outside the buffers (core/memory/start_outside.h)
};

// slack: what the buffers may round up to beyond their size (one arena block); the reserve is already out of spare
void choose_prefill_extras(const Inkling2LoopModel& m, const Gguf* drafter, int64_t fixed_1024, int64_t spare,
                           int64_t slack, InitPlan& out) {
    const int64_t env_chunk = env::integer("TONA_PREFILL_CHUNK", 0);
    const int want_chunk = env_chunk > 0 ? (int)std::clamp<int64_t>(env_chunk, 256, 2048) : 2048;
    const int64_t extra_chunk = Forward::fixed_bytes(m, want_chunk) - fixed_1024 +
                                (drafter ? (int64_t)(want_chunk - Forward::kChunk) * (int64_t)m.hp().d * 32 : 0);
    if (want_chunk > Forward::kChunk && spare >= extra_chunk + slack) {
        out.chunk = want_chunk;
        spare -= extra_chunk;
    } else if (env_chunk > 0 && env_chunk <= Forward::kChunk) {
        out.chunk = (int)env_chunk;
    }
    hipDeviceProp_t prop{};
    const bool has_fp8 = hipGetDeviceProperties(&prop, 0) == hipSuccess && prop.major >= 12;
    const int64_t fp8_bytes = Forward::fp8_core_bytes(m);
    if (has_fp8 && env::integer("TONA_INKLING_PF_FP8", 1) != 0 && spare >= fp8_bytes + slack) out.fp8_core = true;
}

// The decode share lost with `slots` experts per layer on the card (host_read_price.h): the card's own memory rate and
// its host link, both measured at the start. A rate that could not be measured counts as almost nothing, so no expert
// is moved for context.
std::function<double(const std::vector<int>&)> decode_loss_of(const Inkling2LoopModel& m,
                                                              const tona::inkling::VramBudget& b, int64_t dense) {
    const Inkling2Hparams& h = m.hp();
    tona::inkling::HostReadShape s;
    s.n_layer = b.n_layer, s.loop_start = b.loop_start, s.loop_end = b.loop_end, s.loop_count = (int)h.loop_count;
    s.n_expert = b.n_expert, s.n_used = (int)h.n_used, s.dense_bytes = dense;
    s.layer_expert_bytes = b.layer_expert_bytes;
    const CardRates& r = card_rates();
    constexpr double kUnmeasured = 1e6;  // bytes per second: a price so high that the rule keeps every expert
    return tona::inkling::make_decode_loss(std::move(s), r.device_bytes_per_s > 0 ? r.device_bytes_per_s : 1e12,
                                           r.host_bytes_per_s > 0 ? r.host_bytes_per_s : kUnmeasured, b.cold_share);
}

InitPlan make_init_plan(const Inkling2LoopModel& m, int64_t wanted, const Gguf* drafter) {
    // the card as the system sees it: hipMemGetInfo does not count what the desktop and other programs hold
    load_runtime_and_report();
    const VramSysfs card = vram_info_sysfs();
    const int64_t free_b = card.free, total = card.total;
    int64_t free_vram = free_b;
    const double cap_gb = backend::vram_limit_gb();
    if (cap_gb > 0.0) free_vram = std::min(free_vram, (int64_t)(cap_gb * 1e9));
    const auto rcfg = backend::VramReserveConfig::from_env(backend::priority(), total);
    const int64_t reserve = backend::startup_vram_reserve_bytes(rcfg, free_b, 0);
    // what an earlier start of this model took outside its buffers: counted off the free memory instead of the constant
    const backend::OutsideKey okey = outside_key(m.gguf(), total, drafter != nullptr);
    const uint64_t outside = take_outside_off(okey, reserve, total, free_vram);
    const int64_t total_w = (int64_t)Forward::weight_bytes(m);
    const int64_t exp_w = (int64_t)Forward::expert_weight_bytes(m);
    // the drafter's weights and work buffers, plus the target features it keeps for one prompt chunk
    const int64_t drf = drafter ? (int64_t)DSpark::fixed_bytes(*drafter) +
                                      (int64_t)(DSpark::kTargets * (size_t)Forward::kChunk + 1) * (int64_t)m.hp().d * 4
                                : 0;
    const backend::HostRoom host_room = backend::host_room_now(backend::free_ram_for_plan_bytes());
    const int64_t free_host = host_room.leave_reserve;
    const int64_t fixed_1024 = Forward::fixed_bytes(m, Forward::kChunk);
    // The drafter's cache of its global layer grows with the context like the main cache: it is charged per planned
    // position (a card that plans less than was asked for does not pay for the positions it does not allocate)
    const int64_t kv_per_pos = Forward::bytes_per_position(m) + (drafter ? DSpark::kv_bytes_per_position(*drafter) : 0);
    InitPlan out{};
    tona::inkling::VramBudget budget{free_vram,
                                     reserve,
                                     total_w - exp_w,
                                     exp_w,
                                     fixed_1024,
                                     drf,
                                     kv_per_pos,
                                     wanted,
                                     (int)m.hp().n_expert,
                                     free_host,
                                     (int)m.hp().n_layer,
                                     (int)m.hp().loop_start,
                                     (int)m.hp().loop_end,
                                     Forward::layer_expert_weight_bytes(m)};
    // the share of the VRAM that the cache may take is counted on the main cache row (the drafter row follows it)
    budget.cap_bytes_per_pos = Forward::bytes_per_position(m);
    budget.floor_host_ram = host_room.leave_floor;
    // "auto" (set by the setup) takes the context of the loss-share formula; a number the user set always wins
    // the part the probe above cannot see (Windows): the constant until a start has measured it, then the measure
    budget.runtime_bytes = outside > 0 ? 0 : tona::backend::kHipLateRuntimeBytes;
    budget.auto_ctx = env::integer("TONA_CTX_AUTO", 0) != 0;
    // the share of the router's picks that the coldest experts take, from the profile that decides which stay in VRAM
    budget.cold_share = tona::inkling::expert_pick_order(m).cold_share;
    budget.decode_loss = decode_loss_of(m, budget, total_w - exp_w);
    out.vram = tona::inkling::plan_vram(budget);
    backend::warn_host_short("inkling", out.vram.host_short_bytes);
    if (budget.decode_loss && out.vram.offload())
        std::fprintf(stderr, "inkling plan: predicted decode loss %.2f %% against every expert resident\n",
                     100.0 * budget.decode_loss(out.vram.vram_experts));
    out.reserve = reserve;
    out.key = okey;
    if (!out.vram.offload()) {
        const int64_t spare = (free_vram - reserve) - (total_w + fixed_1024 + drf + out.vram.max_ctx * kv_per_pos);
        choose_prefill_extras(m, drafter, fixed_1024, spare, (int64_t)DeviceArena::block_bytes_for((size_t)total), out);
    }
    std::fprintf(stderr, "inkling prefill: chunk %d, FP8 core copy %s\n", out.chunk, out.fp8_core ? "on" : "off");
    return out;
}

}  // namespace

Backend::Backend(const Inkling2LoopModel& m, int64_t max_ctx, const Gguf* drafter) : m_(m), max_ctx_(0) {
    GuardedCopy::get();  // its pinned bounce ring and copy threads start here, not under memory pressure
    const InitPlan plan = make_init_plan(m, max_ctx, drafter);
    const backend::LoadMeter load(card_memory_now);
    fwd_ = std::make_unique<Forward>(m, Forward::CtxLimit{plan.vram.max_ctx, plan.reserve}, drafter,
                                     plan.vram.vram_experts, plan.chunk, plan.fp8_core);
    max_ctx_ = fwd_->max_ctx();
    loan_.allow(fwd_->kv_block_bytes());
    // planned weights, buffers and caches (the drafter's too) against what the allocations took: the gap is what the
    // plan does not count
    const int64_t drafter_planned =
        drafter ? (int64_t)DSpark::fixed_bytes(*drafter) +
                      (int64_t)(DSpark::kTargets * (size_t)plan.chunk + 1) * (int64_t)m.hp().d * 4 +
                      max_ctx_ * DSpark::kv_bytes_per_position(*drafter)
                : 0;
    const int64_t planned_total = (int64_t)Forward::weight_bytes(m) - (int64_t)Forward::expert_weight_bytes(m) +
                                  (int64_t)plan.vram.vram_expert_bytes + Forward::fixed_bytes(m, plan.chunk) +
                                  max_ctx_ * Forward::bytes_per_position(m) + drafter_planned;
    std::fprintf(stderr, "VRAM: planned %.0f MiB for weights, buffers and the caches; the engine holds %.0f MiB\n",
                 (double)planned_total / 1048576.0, (double)fwd_->vram_bytes() / 1048576.0);
    const Forward::ArenaTotals at = fwd_->arena_totals();
    std::fprintf(
        stderr,
        "VRAM: the driver holds %.0f MiB in %zu allocations (granule %zu MiB): weights %.0f, buffers and caches "
        "%.0f, drafter %.0f; unused block tails %.1f MiB\n",
        (double)(at.weights + at.main + at.drafter) / 1048576.0, at.allocations, arena_granule_bytes() >> 20,
        (double)at.weights / 1048576.0, (double)at.main / 1048576.0, (double)at.drafter / 1048576.0,
        (double)at.tails / 1048576.0);
    record_outside_of_load(load, plan.key, fwd_->vram_bytes(), plan.reserve);
    rs_.set_rows(max_ctx_);
    logits_.resize((size_t)backend::BMAX * m.hp().vocab_real);
    kv_row_ = fwd_->kv_row_bytes();
    vram_tick_.init(static_cast<size_t>(std::max<int64_t>(0, vram_info_sysfs().total)));
    kv_pool_.init(seqs(), backend::priority());
    vram_tick_.sync_reserve(kv_pool_);
    sync_kv_pool();
}

void Backend::unsupported(const char* what) {
    throw std::runtime_error(std::format("Inkling backend: {} is not supported", what));
}

const backend::Stats& Backend::stats() const {
    const ReadTotals t = fwd_->read_totals();
    stats_.expert_hits = t.picks_vram;
    stats_.gpu_direct = t.picks_host;
    stats_.upload_bytes = t.host_bytes;
    return stats_;
}

backend::Info Backend::info() const {
    backend::Info i;
    i.name = hip_arch_name();
    i.vram_bytes = fwd_->vram_bytes();
    i.pinned_bytes = fwd_->host_bytes();
    i.kv_bytes = (size_t)max_ctx_ * kv_row_;
    i.kv_format = tona::kv8::state_name(fwd_->kv_state_format());
    i.expert_slots = fwd_->vram_experts();
    return i;
}

// One token: decode. Several (a draft from the history to verify): one pass with the logits of every token; the state
// before it is saved, so commit(m) can take back the rejected tokens
const float* Backend::forward(const int32_t* tokens, int nb) {
    loan_.check_pass();
    if (nb < 1 || nb > backend::BMAX) throw std::runtime_error("Inkling backend: pass width out of range");
    if (sl().pending != 0) throw std::logic_error("Inkling backend: forward before the commit of the last pass");
    if ((int64_t)sl().tokens.size() + nb > max_ctx_) throw std::runtime_error("Inkling backend: context full");
    if (!rs_.reserve(pos() + nb)) throw std::runtime_error("Inkling backend: no KV rows left for this pass");
    sync_kv_pool();
    ensure_loaded();
    const size_t V = m_.hp().vocab_real, row = m_.hp().vocab;
    sl().last_tokens.assign(tokens, tokens + nb);
    if (nb == 1) {
        std::memcpy(logits_.data(), fwd_->step(tokens[0]).data(), V * sizeof(float));
    } else {
        fwd_->save();
        const std::vector<float>& lg = fwd_->verify(tokens, nb);
        for (int i = 0; i < nb; i++) std::memcpy(&logits_[(size_t)i * V], &lg[(size_t)i * row], V * sizeof(float));
    }
    log_pass_hash(rs_.cur(), pos(), nb, logits_.data(), V, V);
    sl().pending = nb;
    return logits_.data();
}

const float* Backend::forward_multi(const int* slots, const int* n, int k, const int32_t* tok) {
    if (k != 1) unsupported("a pass over several sequences at once");
    use_slot(slots[0]);
    return forward(tok, n[0]);
}

// The first m tokens of the pass stay: a shorter commit rolls back the conv state in O(1)
void Backend::commit(int m) {
    if (m < 1 || m > sl().pending) throw std::logic_error("Inkling backend: commit(m) outside the last pass");
    ensure_loaded();
    if (m < sl().pending) fwd_->rollback(m);
    sl().tokens.insert(sl().tokens.end(), sl().last_tokens.begin(), sl().last_tokens.begin() + m);
    sl().last_tokens.clear();
    sl().pending = 0;
    rs_.note_used(pos());
}

const backend::PassCosts* Backend::pass_costs() const {
    if (!fwd_->has_dspark()) return nullptr;
    static const backend::PassCosts kCosts = [] {
        backend::PassCosts c;
        // Measured on gfx1200 with DSpark Q8_0 (Wave C): decode(1) ~14 ms, verify(5) ~28.5 ms, draft(4) ~3.5 ms
        const double dp[] = {0.0, 14.0, 20.0, 23.5, 26.5, 29.0, 32.5, 36.0, 39.5};
        for (int i = 0; i <= std::min(backend::BMAX, 8); i++) c.dflash_pass[i] = dp[i];
        c.dflash_drf = 3.5;
        c.dflash_gate = false;
        return c;
    }();
    return &kCosts;
}

void Backend::draft(int m, const float* emb, int nb) {
    if (!fwd_->has_dspark()) unsupported("draft");
    loan_.check_pass();
    ensure_loaded();
    fwd_->draft(m, backend::table_id(sl().draft_anchor), emb, nb, sl().draft_toks, sl().draft_probs);
}

bool Backend::draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const {
    if (!fwd_->has_dspark() || sl().draft_toks.empty()) return false;
    tokens = sl().draft_toks;
    probs = sl().draft_probs;
    return true;
}

bool Backend::set_image_rows(const backend::ImageRows* rows) {
    if (rows && rows->width != static_cast<int>(m_.hp().d)) return false;
    fwd_->set_image_rows(rows);
    return true;
}

void Backend::prefill(const int32_t* tokens, int n, std::vector<float>* nll) {
    loan_.check_pass();
    if (sl().pending != 0) throw std::logic_error("Inkling backend: prefill before the commit of the last pass");
    if ((int64_t)sl().tokens.size() + n > max_ctx_) throw std::runtime_error("Inkling backend: context full");
    if (!rs_.reserve(pos() + n)) throw std::runtime_error("Inkling backend: no KV rows left for this prompt");
    sync_kv_pool();
    ensure_loaded();
    const int64_t p0 = fwd_->pos();
    fwd_->set_stop(&prefill_abort());
    try {
        fwd_->prefill(tokens, n, nll);
    } catch (const backend::PrefillAborted&) {
        // The chunks done are in the caches: the token list follows them, so pos() is that of a chunk boundary
        sl().tokens.insert(sl().tokens.end(), tokens, tokens + (fwd_->pos() - p0));
        rs_.note_used(pos());
        throw;
    }
    sl().tokens.insert(sl().tokens.end(), tokens, tokens + n);
    rs_.note_used(pos());
}

void Backend::reset() {
    rs_.reset();
    if (rs_.loaded() == rs_.cur()) fwd_->set_pos(0);
    sync_kv_pool();
}

void Backend::save_state() {
    if (sl().pending != 0) throw std::logic_error("Inkling backend: save_state before commit");
    ensure_loaded();
    sl().saved_state.resize(fwd_->state_bytes());
    fwd_->export_state(sl().saved_state.data(), [this] { sl().saved_state.clear(), sl().has_saved = false; });
    sl().snap_tokens = sl().tokens;
    sl().has_saved = true;
}

void Backend::load_state() {
    if (!sl().has_saved) throw std::logic_error("Inkling backend: load_state without save_state");
    if (sl().pending != 0) throw std::logic_error("Inkling backend: load_state before commit");
    ensure_loaded(false);
    fwd_->import_state(sl().saved_state.data());
    sl().tokens = sl().snap_tokens;
    fwd_->set_pos((int64_t)sl().tokens.size());
    sl().last_tokens.clear();
    sl().draft_toks.clear();
    sl().draft_probs.clear();
}

void Backend::stash(backend::HostSnap& s) const {
    if (!sl().has_saved) throw std::logic_error("Inkling backend: stash without save_state");
    s.pos = (int64_t)sl().snap_tokens.size();
    s.tokens = sl().snap_tokens;
    s.state = sl().saved_state;
    s.kv.resize((size_t)s.pos * kv_row_);
    fwd_->export_kv(s.kv.data(), s.pos, [&s] { s = backend::HostSnap{}; });
    s.dring.clear();
    s.pool.clear();
}

// The 507 MB-class recurrent state is already a host vector here (sl().saved_state); the head copies it into the
// snapshot, the KV planes come from VRAM one piece at a time, on the same stream and with the same wait as export_kv
std::vector<size_t> Backend::stash_plane_bytes() const {
    std::vector<size_t> v;
    for (const auto& [dev, row] : fwd_->kv_planes()) v.push_back(row);
    return v;
}

void Backend::stash_head(backend::HostSnap& s) const {
    if (!sl().has_saved) throw std::logic_error("Inkling backend: stash without save_state");
    s.pos = (int64_t)sl().snap_tokens.size();
    s.tokens = sl().snap_tokens;
    s.state = sl().saved_state;
    s.kv.clear(), s.dring.clear(), s.pool.clear();
}

const uint8_t* Backend::stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const {
    fwd_->export_kv_rows(plane, row0, rows, scratch);
    return scratch;
}

size_t Backend::stash_bytes() const {
    return sl().has_saved ? sl().saved_state.size() + sl().snap_tokens.size() * kv_row_ : 0;
}

void Backend::unstash(const backend::HostSnap& s) {
    if (!snap_fits(s)) throw std::runtime_error("Inkling backend: incompatible snapshot");
    if (!rs_.reserve(s.pos)) throw std::runtime_error("Inkling backend: no KV rows left for the conversation");
    sync_kv_pool();
    ensure_loaded(false);
    sl().saved_state = s.state;
    fwd_->import_state(sl().saved_state.data());
    fwd_->import_kv(s.kv_data(), s.pos);
    sl().tokens = sl().snap_tokens = s.tokens;
    fwd_->set_pos(s.pos);
    sl().has_saved = true;
    sl().last_tokens.clear();
    sl().draft_toks.clear();
    sl().draft_probs.clear();
    sl().draft_anchor = 0;
    sl().pending = 0;
    rs_.note_used(s.pos);
}

bool Backend::snap_fits(const backend::HostSnap& s) const {
    return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == (size_t)s.pos &&
           s.state.size() == fwd_->state_bytes() && s.kv_size() == (size_t)s.pos * kv_row_;
}

size_t Backend::state_bytes() const { return fwd_->state_bytes(); }

void Backend::use_slot(int s) {
    rs_.use(s);
    sync_kv_pool();
}

bool Backend::deactivate_slot(int s) {
    const bool ok = rs_.deactivate(s);
    if (ok) sync_kv_pool();
    return ok;
}

bool Backend::vram_tick() {
    return vram_tick_.tick(fwd_->vram_bytes(), kv_pool_, hipStreamQuery(nullptr) == hipSuccess);
}

void Backend::sync_kv_pool() {
    for (int s = 0; s < seqs(); s++) {
        const backend::KvSeg* seg = rs_.regions().find(s);
        const size_t kb = seg ? static_cast<size_t>(seg->rows) * kv_row_ : 0;
        kv_pool_.set_slot_state(s, rs_.active(s), kb, 0);
    }
}

// The first pass of a turn pays the swap (about the state size over the card's link); a lone chat never does
void Backend::ensure_loaded(bool import) {
    rs_.ensure_loaded(import);
    fwd_->set_pos(pos() + sl().pending);
}

void Backend::SwapOps::export_live(int slot) {
    Slot& out = b.slots_[(size_t)slot];
    out.live_state.resize(b.fwd_->state_bytes());
    b.fwd_->export_state(out.live_state.data(), [] {});
    out.live_feat.resize(b.fwd_->feat_bytes());
    b.fwd_->export_feat(out.live_feat.data());
    out.live_valid = true;
}

bool Backend::kv_reserve(int64_t positions) {
    const bool ok = rs_.reserve(positions);
    sync_kv_pool();
    return ok;
}

size_t Forward::state_bytes() const {
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    const size_t kv = (size_t)h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    const size_t ring_bytes = (h_.window + (size_t)chunk_) * kv;
    size_t bytes = hist_floats_ * sizeof(float);
    for (uint32_t slot = 0; slot < slots_.size(); slot++) {
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        if (h_.is_local(il)) bytes += 2 * ring_bytes;
    }
    if (dspark_) bytes += dspark_->state_bytes();
    return bytes;
}

size_t Forward::kv_row_bytes() const {
    return (size_t)bytes_per_position(m_) + (dspark_ ? dspark_->kv_row_bytes() : 0);
}

}  // namespace tona::gpu::inkling
