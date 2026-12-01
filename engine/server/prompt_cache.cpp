// Prompt cache: stashed conversations in RAM and checkpoint files on the SSD

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>

#include "base/stall.h"
#include "core/memory/budget.h"
#include "core/memory/priority.h"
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

}  // namespace

void Generator::disk_scan() {
    fingerprint_ = model_fingerprint(m_, backend_);
    std::error_code ec;
    const bool created = std::filesystem::create_directories(disk_dir_, ec);
    if (std::string why; !secure_checkpoint_dir(disk_dir_, created, why)) {
        fprintf(stderr, "Error: SSD prompt cache off: %s is %s\n", disk_dir_.c_str(), why.c_str());
        disk_dir_.clear();
        return;
    }
    for (const auto& f : std::filesystem::directory_iterator(disk_dir_, ec)) {
        if (f.path().extension() != ".bin" || f.is_symlink()) continue;
        OnDisk d{f.path().string(), {}, true};
        if (read_checkpoint_tokens(d.path, fingerprint_, d.tokens, d.logits))
            protect_file(d.path), disk_.push_back(std::move(d));
    }
    fprintf(stderr, "Checkpoints on the SSD (%s): %zu matching\n", disk_dir_.c_str(), disk_.size());
}

// Makes room: deletes the longest unused files (modification time, renewed on read) until the limit holds
void Generator::disk_prune(const std::string& keep_path) {
    std::vector<std::pair<std::filesystem::file_time_type, std::string>> files;
    uintmax_t total = 0;
    std::error_code ec;
    for (const auto& f : std::filesystem::directory_iterator(disk_dir_, ec))
        if (f.path().extension() == ".bin")
            files.emplace_back(f.last_write_time(), f.path().string()), total += f.file_size();
    std::sort(files.begin(), files.end());
    for (const auto& [t, p] : files) {
        if (total <= disk_gb_ * 1e9 || p == keep_path) break;
        total -= std::filesystem::file_size(p, ec);
        std::filesystem::remove(p, ec);
        std::erase_if(disk_, [&](const OnDisk& d) { return d.path == p; });
    }
}

void Generator::disk_write(const Stashed& s) {
    if (disk_dir_.empty()) return;
    const auto& h = s.snap;
    const std::string path = checkpoint_path(disk_dir_, fingerprint_, h.tokens);
    // The name is a 64-bit hash of the tokens: an existing valid file under it is the same prompt (nothing to do) or a
    // collision (must not be overwritten, a client could aim at another prompt's checkpoint)
    for (const OnDisk& d : disk_)
        if (d.path == path || d.tokens == h.tokens) return;
    if (!write_checkpoint(path + ".tmp", fingerprint_, s.logits, h)) {
        fprintf(stderr, "Checkpoint not written: %s\n", path.c_str());
        std::filesystem::remove(path + ".tmp");
        return;
    }
    std::error_code rc;
    std::filesystem::rename(path + ".tmp", path, rc);
    if (rc) {
        fprintf(stderr, "Checkpoint not renamed: %s (%s)\n", path.c_str(), rc.message().c_str());
        std::filesystem::remove(path + ".tmp", rc);
        return;
    }
    disk_.push_back({path, h.tokens, !s.logits.empty()});
    disk_prune(path);
}

// Checks the head and all sizes before anything is allocated (broken or foreign file: false, the caller deletes it)
bool Generator::disk_read(const OnDisk& d, Stashed& s) const {
    if (!read_checkpoint(d.path, {fingerprint_, d.tokens, m_.dims().vocab, backend_.state_bytes()}, s.logits, s.snap) ||
        !backend_.snap_fits(s.snap))
        return false;
    std::error_code ec;
    std::filesystem::last_write_time(d.path, std::filesystem::file_time_type::clock::now(), ec);
    return true;
}

// Checkpoint of the running conversation into RAM; short conversations are not worth it (recomputed in under 1 s).
// A stashed end replaces older ends it continues and inherits their count: the main history keeps its hits, while
// the changing ends of review requests (they continue no older end) stay at 0 and are evicted first.
void Generator::stash_current(bool ckpt, bool tail) {
    if (slots_ < 2 || !backend_.has_state() || backend_.snap_tokens().size() < 1024) return;
    const auto& t = backend_.snap_tokens();
    for (Stashed& s : stash_)
        if (s.snap.tokens == t) {
            s.used = ++clock_, s.ckpt |= ckpt;
            return;
        }
    const double need = backend_.stash_bytes() + snap_logits().size() * sizeof(float);
    if (!can_stash(need)) return;  // before the older ends are dropped: they stay if the new one cannot be kept
    int hits = 0;
    std::erase_if(stash_, [&](const Stashed& s) {
        const bool old = (!s.ckpt || (tail && s.tail)) && s.used != keep_ && s.snap.tokens.size() < t.size() &&
                         std::equal(s.snap.tokens.begin(), s.snap.tokens.end(), t.begin());
        if (old) hits = std::max(hits, s.hits);
        return old;
    });
    make_room(need);
    Stashed* dst = &stash_.emplace_back();
    dst->ckpt = ckpt, dst->tail = tail, dst->hits = hits;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        backend_.stash(dst->snap);
    } catch (const backend::CopyStalled& e) {
        // The copy stalled and the backend released the stash (backend/stall.h); the conversation is computed again
        // when it comes back, as if it had not fitted (can_stash)
        fprintf(stderr, "Conversation of %zu tokens not stashed: %s\n", backend_.snap_tokens().size(), e.what());
        stash_.pop_back();
        return;
    } catch (...) {
        stash_.pop_back();  // whatever else went wrong, a snapshot that may be incomplete is not kept
        throw;
    }
    const double stash_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    dst->logits = snap_logits();
    const auto& h = dst->snap;
    fprintf(stderr,
            "Conversation of %zu tokens stashed: %.0f MB (state %.0f, KV %.0f, pool %.0f, drafter %.0f) in %.2f s\n",
            h.tokens.size(), h.bytes() / 1e6, h.state.size() / 1e6, h.kv.size() / 1e6, h.pool.size() / 1e6,
            h.dring.size() / 1e6, stash_s);
    dst->used = ++clock_;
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
    return true;
}

// All entries, or with `evictable` only those evict_one may drop (not the one being fetched, keep_)
double Generator::stash_held_bytes(bool evictable) const {
    double b = 0;
    for (const Stashed& s : stash_)
        if (!evictable || s.used != keep_) b += (double)s.snap.bytes() + s.logits.size() * sizeof(float);
    return b;
}

void Generator::trim_stash() {
    while (!stash_.empty() && ((int)stash_.size() > std::max(0, slots_ - 1) || stash_held_bytes() > ram_gb_ * 1e9) &&
           evict_one()) {
    }
}

// Decides before the copy is made whether a stash of `bytes` fits (backend::stash_fits). A conversation that does not
// fit is not stored at all: its next request is computed from scratch (a stash is a cache, and an OOM kill loses every
// conversation). The reason is logged once per server run.
bool Generator::can_stash(double bytes) {
    // The entry being fetched cannot make room: counting it would let a stash through that leaves less than the reserve
    const double held = stash_held_bytes(true), free = backend::free_ram_bytes();
    if (!backend::stash_fits(bytes, ram_gb_, free, held)) {
        if (!stash_skip_logged_)
            fprintf(
                stderr,
                "Conversation of %zu tokens not stashed: needs %.1f GB, budget %.1f GB (TONA_PROMPT_RAM_GB), free RAM "
                "%.1f GB; further skips are not logged\n",
                backend_.snap_tokens().size(), bytes / 1e9, ram_gb_, free / 1e9);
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
        if (std::find(busy.begin(), busy.end(), s) != busy.end()) continue;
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
    backend_.use_slot(slot);
    catch_up_drafter();
    backend_.save_state();
    const double need = static_cast<double>(backend_.stash_bytes());
    const double free = backend::free_ram_bytes();
    const bool ram_ok = need == 0 || backend::stash_fits(need, ram_gb_, free, stash_held_bytes(true));
    const bool disk_ok = !disk_dir_.empty() && (need == 0 || need + backend::stash_reserve_gb() * 1e9 <= free);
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
    if (!backend_.deactivate_slot(slot)) backend_.reset();
    s.slot = -1;
    return true;
}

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
        stash_current(), trim_stash();
        const bool kept = std::any_of(stash_.begin(), stash_.end(),
                                      [&](const Stashed& s) { return s.snap.tokens == backend_.snap_tokens(); });
        if (!kept && n >= 1024) return false;  // would be lost, not parked
    }
    if (!backend_.deactivate_slot(victim)) return false;
    snap_logits_[victim].clear();
    idle_parks_++;
    if (env::flag("TONA_DIAG"))
        fprintf(stderr, "Priority work: short VRAM, idle conversation on slot %d parked (%zu tokens)\n", victim, n);
    return true;
}

bool Generator::resume_stream(Stream& s, ParkedSnap& in, const std::vector<int>& busy) {
    if (in.empty()) return false;
    const int slot = pick_resume_slot(busy);
    if (slot < 0) return false;
    backend::HostSnap disk_snap;
    const backend::HostSnap* src = &in.snap;
    if (in.on_disk()) {
        std::vector<float> unused_logits;
        if (!read_checkpoint(in.disk_path, {fingerprint_, in.tokens, m_.dims().vocab, backend_.state_bytes()},
                             unused_logits, disk_snap) ||
            !backend_.snap_fits(disk_snap)) {
            in.release();
            throw std::runtime_error("parked checkpoint unusable");
        }
        src = &disk_snap;
    }
    backend_.use_slot(slot);
    if (backend_.has_state() && backend_.pos() > 0) stash_current(), trim_stash();
    backend_.unstash(*src);
    snap_logits_[slot].clear();
    s.slot = slot;
    slot_used_[slot] = ++clock_;
    in.release();
    return true;
}

}  // namespace tona::server
