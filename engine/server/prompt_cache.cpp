// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prompt cache: stashed conversations in RAM and checkpoint files on the SSD
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <unordered_set>

#include "base/stall.h"
#include "core/memory/budget.h"
#include "core/memory/priority.h"
#include "server/cache/forget_files.h"
#include "server/cache/image_tags.h"
#include "server/checkpoint_file.h"
#include "server/generator.h"

namespace tona::server {

namespace {

// Fingerprint of all tensors (name, type, shape, offset), what else the model says changes its tokens or states
// (ModelBase::fingerprint) and the state sizes. Another model, another quantization or another context size gives
// another value (KV in RAM or VRAM does not change the content).
uint64_t model_fingerprint(const ModelBase& m, const backend::Backend& be) {
    Hasher h;
    for (const TensorInfo& t : m.gguf().tensors()) {
        h.bytes(t.name.data(), t.name.size());
        h.value(t.type);
        h.bytes(t.dims.data(), t.dims.size() * sizeof(uint64_t));
        h.value(t.offset);
    }
    m.fingerprint(h);
    // Sizes and layout of the states: if a commit changes the KV row or the states, old files no longer fit
    const uint64_t sizes[4] = {be.state_bytes(), be.dring_bytes(), be.kv_row_bytes(), DISK_VERSION};
    uint8_t size_bytes[sizeof sizes];
    for (size_t k = 0; k < 4; k++)
        for (size_t j = 0; j < 8; j++) size_bytes[k * 8 + j] = static_cast<uint8_t>((sizes[k] >> (8 * j)) & 0xffu);
    h.bytes(size_bytes, sizeof size_bytes);
    return h.digest();
}

void protect_file(const std::string& path) {
    std::error_code ec;
    std::filesystem::permissions(path, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                                 std::filesystem::perm_options::replace, ec);
}

void prune_orphan_segments(const std::string& dir, uint64_t fp, const std::unordered_set<std::string>& live_seg_names) {
    const std::string fp_prefix = std::format("{:016x}-", fp);
    std::error_code ec;
    for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
        if (f.is_symlink() || f.path().extension() != ".seg") continue;
        const std::string name = f.path().filename().string();
        if (!name.starts_with(fp_prefix)) continue;
        if (!live_seg_names.contains(name)) {
            std::error_code rec;
            std::filesystem::remove(f.path(), rec);
        }
    }
}

bool is_strict_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a.size() < b.size() && std::equal(a.begin(), a.end(), b.begin());
}

double wall_s(const std::function<double()>& slice_clock) {
    if (slice_clock) return slice_clock() * 1e-3;
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

void Generator::init_fingerprint() { fingerprint_ = model_fingerprint(m_, backend_); }

void Generator::disk_scan() {
    std::error_code ec;
    const bool created = std::filesystem::create_directories(disk_dir_, ec);
    if (std::string why; !secure_checkpoint_dir(disk_dir_, created, why)) {
        fprintf(stderr, "Error: SSD prompt cache off: %s is %s\n", disk_dir_.c_str(), why.c_str());
        disk_dir_.clear();
        return;
    }
    if (const ForgetStats gone = sweep_unknown(*tag_index(disk_dir_), disk_dir_, DISK_MAGIC, SEG_MAGIC); gone.files > 0)
        fprintf(stderr, "SSD cache: %zu files (%.1f MB) were not in the chat index and are deleted\n", gone.files,
                static_cast<double>(gone.bytes) / 1e6);
    std::vector<OnDisk> initial;
    std::unordered_set<std::string> live_segs;
    // Another model may share this folder: its in-flight writes (<fp>-*.tmp) and parked streams (park-<fp>-*.park)
    // belong to it, so only leftovers carrying our fingerprint are swept
    const std::string own_tmp = std::format("{:016x}-", fingerprint_),
                      own_park = std::format("park-{:016x}-", fingerprint_);
    for (const auto& f : std::filesystem::directory_iterator(disk_dir_, ec)) {
        if (f.is_symlink()) continue;
        const auto ext = f.path().extension();
        if (ext == ".tmp" || ext == ".park") {
            const std::string name = f.path().filename().string();
            if (name.starts_with(ext == ".tmp" ? own_tmp : own_park)) {
                std::error_code rec;
                std::filesystem::remove(f.path(), rec);
            }
            continue;
        }
        if (ext != ".bin") continue;
        OnDisk d{f.path().string(), {}, true, {}};
        if (read_checkpoint_tokens(d.path, fingerprint_, d.tokens, d.logits, &d.images)) {
            protect_file(d.path);
            std::vector<SegHash> seg_ids;
            if (read_checkpoint_seg_refs(d.path, fingerprint_, seg_ids)) {
                for (const SegHash& id : seg_ids) live_segs.insert(segment_filename(fingerprint_, id));
            }
            initial.push_back(std::move(d));
        }
    }
    prune_orphan_segments(disk_dir_, fingerprint_, live_segs);
    fprintf(stderr, "Checkpoints on the SSD (%s): %zu matching\n", disk_dir_.c_str(), initial.size());
    disk_writer_.set_mark_source([this] { return chat.write_mark(backend_.slot()); });
    disk_writer_.start(disk_dir_, fingerprint_, disk_gb_, std::move(initial), backend_.snap_layout());
}

void Generator::disk_write(const Stashed& s) {
    if (disk_dir_.empty() || disk_writer_.has_or_pending(s.tokens(), s.images())) return;
    chat.writing_for = &s.mark;  // the file holds the chats of the entry, not those of the slot that is current
    disk_writer_.enqueue_shared(s.snap, s.logits);
    chat.writing_for = nullptr;
}

void Generator::disk_write(backend::HostSnap snap, std::vector<float> logits) {
    if (disk_dir_.empty()) return;
    disk_writer_.enqueue(std::move(snap), std::move(logits));
}

// Checks the head and all sizes before anything is allocated (broken or foreign file: false, the caller deletes it)
bool Generator::disk_read(const OnDisk& d, backend::HostSnap& snap, std::vector<float>& logits) const {
    const backend::SnapLayout layout = backend_.snap_layout();
    if (!read_checkpoint(d.path, {fingerprint_, d.tokens, m_.dims().vocab, backend_.state_bytes(), &layout, &d.images},
                         logits, snap) ||
        !backend_.snap_fits(snap))
        return false;
    std::error_code ec;
    std::filesystem::last_write_time(d.path, std::filesystem::file_time_type::clock::now(), ec);
    return true;
}

std::vector<SharedSnap*> Generator::stash_peers() {
    std::vector<SharedSnap*> out;
    out.reserve(stash_.size());
    for (Stashed& s : stash_) out.push_back(&s.snap);
    return out;
}

std::vector<const SharedSnap*> Generator::stash_const_peers() const {
    std::vector<const SharedSnap*> out;
    out.reserve(stash_.size());
    for (const Stashed& s : stash_) out.push_back(&s.snap);
    return out;
}

void Generator::sync_stash_stats() {
    std::vector<const SharedSnap*> entries;
    std::vector<size_t> extras;
    entries.reserve(stash_.size());
    extras.reserve(stash_.size());
    for (const Stashed& s : stash_) {
        entries.push_back(&s.snap);
        extras.push_back(s.logits.size() * sizeof(float));
    }
    const StashStats st = compute_stash_accounting(entries, extras, nullptr).stats;
    st_entries_.store(st.entries, std::memory_order_relaxed);
    st_segments_.store(st.shared_segments, std::memory_order_relaxed);
    st_held_.store(st.held_bytes, std::memory_order_relaxed);
    st_logical_.store(st.logical_bytes, std::memory_order_relaxed);
    st_saved_.store(st.saved_bytes, std::memory_order_relaxed);
}

StashStats Generator::stash_stats() const {
    return {st_entries_.load(std::memory_order_relaxed), st_segments_.load(std::memory_order_relaxed),
            st_held_.load(std::memory_order_relaxed), st_logical_.load(std::memory_order_relaxed),
            st_saved_.load(std::memory_order_relaxed)};
}

bool Generator::touch_stashed(const std::vector<int32_t>& t, const std::vector<backend::ImageTag>& images, bool ckpt) {
    for (Stashed& s : stash_)
        if (s.tokens() == t && s.images() == images) {
            if (s.used != keep_) s.used = ++clock_;
            s.ckpt |= ckpt;
            return true;
        }
    return false;
}

// Checkpoint of the running conversation into RAM; short conversations are not worth it (recomputed in under 1 s).
// A stashed end replaces older ends it continues and inherits their count: the main history keeps its hits, while
// the changing ends of review requests (they continue no older end) stay at 0 and are evicted first.
// A plain end is replaced by any longer state that continues it, a checkpoint only by one of its own kind.
bool Generator::replaceable_by(const Stashed& s, bool tail, bool hint) {
    return !s.ckpt || (tail && s.tail) || (hint && s.hint);
}

bool Generator::stash_current(bool ckpt, bool tail, bool hint) {
    if (!backend_.has_state() || backend_.snap_tokens().size() < checkpoint_thresholds().stash_min) return true;
    if (slots_ < 2) return false;  // no RAM stash by setting (TONA_PROMPT_SLOTS): the SSD may still take it
    const auto& t = backend_.snap_tokens();
    const std::vector<backend::ImageTag> images = image_tags_upto(slot_images(), t.size());
    if (touch_stashed(t, images, ckpt)) return true;
    auto is_old = [&](const Stashed& s) {
        return replaceable_by(s, tail, hint) && s.used != keep_ && is_strict_prefix(s.tokens(), t);
    };
    const backend::SnapLayout layout = backend_.snap_layout();
    std::vector<const SharedSnap*> surviving;
    for (const Stashed& s : stash_)
        if (!is_old(s)) surviving.push_back(&s.snap);
    const double raw_need = backend_.stash_bytes() + snap_logits().size() * sizeof(float);
    const double shared_est = static_cast<double>(estimate_shared_bytes(t, surviving, layout));
    if (!can_stash(std::max(0.0, raw_need - shared_est), raw_need)) return false;
    int hits = 0;
    std::erase_if(stash_, [&](const Stashed& s) {
        const bool old = is_old(s);
        if (old) hits = std::max(hits, s.hits);
        return old;
    });
    make_room_for(t, raw_need);
    backend::HostSnap raw_snap;
    const double t0 = wall_s(slice_clock_);
    try {
        backend_.stash(raw_snap);
    } catch (const backend::CopyStalled& e) {
        // The copy stalled and the backend released the stash (backend/stall.h); the conversation is computed again
        // when it comes back, as if it had not fitted (can_stash)
        fprintf(stderr, "Conversation of %zu tokens not stashed: %s\n", backend_.snap_tokens().size(), e.what());
        sync_stash_stats();
        return true;  // the copy stalled: no second copy of it to the SSD either
    }
    raw_snap.image_tags = images;
    SharedSnap shared = dedup_insert(std::move(raw_snap), stash_peers(), layout, fingerprint_);
    const double stash_s = wall_s(slice_clock_) - t0;
    ckpt_policy_.observe_stash(stash_s);
    Stashed& dst = stash_.emplace_back();
    dst.snap = std::move(shared);
    dst.ckpt = ckpt, dst.tail = tail, dst.hint = hint, dst.hits = hits;
    dst.logits = snap_logits();
    dst.mark = chat.write_mark(backend_.slot());
    dst.used = ++clock_;
    sync_stash_stats();
    const auto& h = dst.snap.local;
    const size_t saved_b = dst.snap.logical_bytes() - dst.snap.private_bytes();
    fprintf(stderr,
            "Conversation of %zu tokens stashed: %.0f MB (private %.0f, shared %.0f, state %.0f, drafter %.0f) in "
            "%.2f s\n",
            h.tokens.size(), dst.snap.logical_bytes() / 1e6, dst.snap.private_bytes() / 1e6, saved_b / 1e6,
            h.state.size() / 1e6, h.dring.size() / 1e6, stash_s);
    return true;
}

// Protected is what was fetched before and used in the last 16 operations (stash, fetch; ~2-3 per request);
// otherwise entries of old conversations with hits would stay forever
bool Generator::evict_one() {
    auto prot = [&](const Stashed& s) { return s.hits > 0 && clock_ - s.used <= 16; };
    auto worse = [&](const Stashed& a, const Stashed& b) {
        return std::pair(prot(a), a.used) < std::pair(prot(b), b.used);
    };
    auto victim = stash_.end();
    for (auto it = stash_.begin(); it != stash_.end(); ++it)
        if (it->used != keep_ && (victim == stash_.end() || worse(*it, *victim))) victim = it;
    if (victim == stash_.end()) return false;
    stash_.erase(victim);
    sync_stash_stats();
    return true;
}

// All entries, or with `evictable` only those evict_one may drop (not the one being fetched, keep_)
double Generator::stash_held_bytes(bool evictable) const {
    std::vector<const SharedSnap*> entries;
    std::vector<size_t> extras;
    entries.reserve(stash_.size());
    extras.reserve(stash_.size());
    const SharedSnap* pinned = nullptr;
    for (const Stashed& s : stash_) {
        entries.push_back(&s.snap);
        extras.push_back(s.logits.size() * sizeof(float));
        if (evictable && s.used == keep_) pinned = &s.snap;
    }
    const StashAccounting acc = compute_stash_accounting(entries, extras, pinned);
    return static_cast<double>(evictable ? acc.evictable_bytes : acc.stats.held_bytes);
}

void Generator::trim_stash() {
    while (!stash_.empty() && ((int)stash_.size() > std::max(0, slots_ - 1) || stash_held_bytes() > ram_gb_ * 1e9) &&
           evict_one()) {
    }
}

std::pair<size_t, size_t> Generator::evict_stash() {
    if (stash_.empty()) return {0, 0};
    const size_t before_n = stash_.size();
    const size_t before_bytes = static_cast<size_t>(stash_held_bytes());
    while (evict_one()) {
    }
    const size_t dropped = before_n - stash_.size();
    const size_t after_bytes = static_cast<size_t>(stash_held_bytes());
    const size_t freed = before_bytes > after_bytes ? before_bytes - after_bytes : 0;
    return {dropped, freed};
}

// Decides before the copy is made whether a stash fits both the steady-state budget (`budget_bytes` after dedup) and
// the transient OS RAM reserve (`peak_bytes` during GPU-to-host copy). The reason is logged once per server run.
bool Generator::can_stash(double budget_bytes, double peak_bytes) {
    // The entry being fetched cannot make room: counting it would let a stash through that leaves less than the reserve
    const double held = stash_held_bytes(true), free = backend::free_ram_bytes();
    const bool budget_ok = budget_bytes <= ram_gb_ * 1e9;
    const bool ram_ok = peak_bytes + backend::stash_reserve_gb() * 1e9 <= free + held;
    if (!budget_ok || !ram_ok) {
        if (!stash_skip_logged_)
            fprintf(stderr,
                    "Conversation of %zu tokens not stashed: needs %.1f GB (%.1f GB peak), budget %.1f GB "
                    "(TONA_PROMPT_RAM_GB), free RAM %.1f GB; further skips are not logged\n",
                    backend_.snap_tokens().size(), budget_bytes / 1e9, peak_bytes / 1e9, ram_gb_, free / 1e9);
        stash_skip_logged_ = true;
        return false;
    }
    return true;
}

// Drops older entries until `bytes` more fit the budget and the free RAM
void Generator::make_room(double bytes) {
    // The entry being fetched (keep_) stays; evict_one reports when nothing else is left
    while ((stash_held_bytes() + bytes > ram_gb_ * 1e9 ||
            bytes + backend::stash_reserve_gb() * 1e9 > backend::free_ram_bytes()) &&
           evict_one()) {
    }
}

void Generator::make_room_for(const std::vector<int32_t>& tokens, double peak_bytes) {
    const backend::SnapLayout layout = backend_.snap_layout();
    while (true) {
        const double shared = static_cast<double>(estimate_shared_bytes(tokens, stash_const_peers(), layout));
        const double net = std::max(0.0, peak_bytes - shared);
        const bool over_budget = stash_held_bytes() + net > ram_gb_ * 1e9;
        const bool over_ram = peak_bytes + backend::stash_reserve_gb() * 1e9 > backend::free_ram_bytes();
        if ((!over_budget && !over_ram) || !evict_one()) break;
    }
}

void ParkedSnap::release() noexcept {
    snap = backend::HostSnap{};
    tokens.clear();
    pos = 0;
    if (!disk_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(disk_path, ec);
        disk_path.clear();
    }
}

int Generator::pick_resume_slot(const std::vector<int>& busy) {
    int best = -1;
    std::tuple<int, uint64_t> key{};
    for (int s = 0; s < backend_.seqs(); s++) {
        if (std::find(busy.begin(), busy.end(), s) != busy.end() || avail_.failed(s)) continue;
        bool empty = !backend_.slot_active(s);
        if (!empty) {
            backend_.use_slot(s);
            empty = backend_.pos() == 0 && !backend_.has_state();
        }
        const std::tuple<int, uint64_t> k{empty ? 1 : 0, ~slot_used_[s]};
        if (best < 0 || k > key) best = s, key = k;
    }
    return best;
}

bool Generator::park_stream(Stream& s, ParkedSnap& out) {
    if (s.done || s.slot < 0) return false;
    const int slot = s.slot;
    const auto t_park = std::chrono::steady_clock::now();
    backend_.use_slot(slot);
    catch_up_drafter();
    slot_rewinds(slot, true);
    backend_.save_state();
    const double need = static_cast<double>(backend_.stash_bytes());
    const double free = backend::free_ram_bytes();
    const bool ram_ok = need == 0 || backend::stash_fits(need, ram_gb_, free, stash_held_bytes(true));
    // The file needs the copy only for the write: the transient floor, not the reserve of a lasting stash
    const bool disk_ok = !disk_dir_.empty() && (need == 0 || backend::transient_fits(need, free));
    if (!ram_ok && !disk_ok) return false;
    if (ram_ok && need > 0) make_room(need);
    backend::HostSnap snap;
    try {
        backend_.stash(snap);
    } catch (const backend::CopyStalled& e) {
        fprintf(stderr, "Stream on slot %d not parked: %s\n", slot, e.what());
        return false;
    }
    out.release();
    out.pos = snap.pos;
    out.tokens = snap.tokens;
    out.image_tags = snap.image_tags = image_tags_upto(slot_images(), snap.tokens.size());
    if (!ram_ok) {
        const std::string path = std::format("{}/park-{:016x}-{}.park", disk_dir_, fingerprint_, ++clock_);
        if (!write_checkpoint(path, fingerprint_, {}, snap)) {
            fprintf(stderr, "Parked stream not written to SSD: %s\n", path.c_str());
            return false;
        }
        out.disk_path = path;
    } else {
        out.snap = std::move(snap);
    }
    snap_logits_[slot].clear();
    slot_rewinds(slot);
    if (!backend_.deactivate_slot(slot)) backend_.reset();
    s.slot = -1;
    const double park_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_park).count();
    switch_meter_.observe_park(park_s);
    if (env::flag("TONA_DIAG"))
        fprintf(stderr, "SWITCH park %zu tokens, %.1f MB in %.0f ms\n", out.tokens.size(), need / 1e6, park_s * 1e3);
    return true;
}

namespace {

// The conversation is in the RAM stash or on the SSD (written or queued)
template <class Stash, class Writer>
bool held_somewhere(const Stash& stash, const Writer& disk, const std::vector<int32_t>& tokens,
                    const std::vector<backend::ImageTag>& images) {
    if (disk.has_or_pending(tokens, images)) return true;
    return std::any_of(stash.begin(), stash.end(),
                       [&](const auto& s) { return s.tokens() == tokens && s.images() == images; });
}

}  // namespace

// The least recently used active slot that no stream runs on: its conversation is a cache, so it can go to RAM and
// come back through the normal stash path. A conversation that cannot be stashed (RAM short) stays where it is.
bool Generator::park_idle_if_requested(const std::vector<int>& busy) {
    if (!backend_.take_park_request()) return false;
    int victim = -1;
    for (int s = 1; s < backend_.seqs(); s++) {
        if (std::find(busy.begin(), busy.end(), s) != busy.end() || !backend_.slot_active(s)) continue;
        if (victim < 0 || slot_used_[s] < slot_used_[victim]) victim = s;
    }
    if (victim < 0) return false;
    backend_.use_slot(victim);
    const size_t n = backend_.snap_tokens().size();
    if (backend_.has_state() && backend_.pos() > 0) {
        keep_current(), trim_stash();
        const bool kept =
            held_somewhere(stash_, disk_writer_, backend_.snap_tokens(), image_tags_upto(slot_images(), n));
        if (!kept && n >= checkpoint_thresholds().stash_min) return false;  // would be lost, not parked
    }
    slot_rewinds(victim);
    if (!backend_.deactivate_slot(victim)) return false;
    pending_[static_cast<size_t>(victim)] = 0;
    snap_logits_[victim].clear();
    idle_parks_++;
    if (env::flag("TONA_DIAG"))
        fprintf(stderr, "Priority work: short VRAM, idle conversation on slot %d parked (%zu tokens)\n", victim, n);
    return true;
}

bool Generator::resume_stream(Stream& s, ParkedSnap& in, const std::vector<int>& busy) {
    if (in.empty()) return false;
    if (busy.empty()) avail_.retry_all();
    int slot = pick_resume_slot(busy);
    while (slot >= 0 && !avail_.activate(backend_, slot)) slot = pick_resume_slot(busy);
    if (slot < 0) return false;
    backend::HostSnap disk_snap;
    const backend::HostSnap* src = &in.snap;
    if (in.on_disk()) {
        std::vector<float> unused_logits;
        const backend::SnapLayout layout = backend_.snap_layout();
        if (!read_checkpoint(
                in.disk_path,
                {fingerprint_, in.tokens, m_.dims().vocab, backend_.state_bytes(), &layout, &in.image_tags},
                unused_logits, disk_snap) ||
            !backend_.snap_fits(disk_snap)) {
            in.release();
            throw std::runtime_error("parked checkpoint unusable");
        }
        src = &disk_snap;
    }
    const auto t_resume = std::chrono::steady_clock::now();
    backend_.use_slot(slot);
    if (backend_.has_state() && backend_.pos() > 0) keep_current(), trim_stash();
    slot_rewinds(slot);
    backend_.unstash(*src);
    pending() = 0;
    snap_logits_[slot].clear();
    slot_images_[slot] = in.image_tags;
    s.slot = slot;
    slot_used_[slot] = ++clock_;
    const double resume_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_resume).count();
    switch_meter_.observe_resume(resume_s);
    if (env::flag("TONA_DIAG"))
        fprintf(stderr, "SWITCH resume %zu tokens in %.0f ms\n", src->tokens.size(), resume_s * 1e3);
    in.release();
    return true;
}

}  // namespace tona::server
