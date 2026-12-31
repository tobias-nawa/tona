// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One rule for every internal request that selects a slot (Lookback summaries, titles, memory): it never costs the
// conversation in that slot its state. The job takes the slot when the conversation continues there, is not worth
// keeping, is held somewhere already, or can still be kept (RAM stash, else the SSD); otherwise Generator::select_slot
// throws BackgroundHeld and the job waits for a better moment.
#include "server/cache/keep_check.h"

#include <algorithm>
#include <format>

#include "core/memory/budget.h"
#include "core/memory/priority.h"
#include "server/cache/displace_mark.h"
#include "server/cache/image_tags.h"
#include "server/generator.h"

namespace tona::server {

// The RAM stash would take the current conversation now: the budget after dedup against the entries that survive it,
// and the OS reserve at the peak of the copy. `log`: say once why not. The rule of stash_current, without the copy.
bool Generator::stash_admits(bool tail, bool hint, bool log) {
    const auto& t = backend_.snap_tokens();
    std::vector<const SharedSnap*> surviving;
    for (const Generator::Stashed& s : stash_) {
        const bool old = replaceable_by(s, tail, hint) && s.used != keep_ && s.tokens().size() < t.size() &&
                         std::equal(s.tokens().begin(), s.tokens().end(), t.begin());
        if (!old) surviving.push_back(&s.snap);
    }
    const double raw_need = backend_.stash_bytes() + snap_logits().size() * sizeof(float);
    const double shared_est = static_cast<double>(estimate_shared_bytes(t, surviving, backend_.snap_layout()));
    return can_stash(std::max(0.0, raw_need - shared_est), raw_need, log);
}

bool KeepRule::kept_elsewhere(Generator& g) {
    const auto& t = g.backend_.snap_tokens();
    const std::vector<backend::ImageTag> images = image_tags_upto(g.slot_images(), t.size());
    // has_or_pending is true for a writer that is off: only a running writer holds a file
    return (!g.disk_dir_.empty() && g.disk_writer_.has_or_pending(t, images)) ||
           std::any_of(g.stash_.begin(), g.stash_.end(),
                       [&](const Generator::Stashed& s) { return s.tokens() == t && s.images() == images; });
}

bool KeepRule::spare(Generator& g) {
    if (!g.backend_.has_state() || g.backend_.pos() == 0) return true;
    return g.backend_.snap_tokens().size() < g.checkpoint_thresholds().stash_min || kept_elsewhere(g);
}

void KeepRule::explain(Generator& g, int slot, std::string& why) {
    why = std::format(
        "the conversation of {} tokens in slot {} cannot be kept: the RAM stash needs {:.1f} GB with {:.1f} GB free "
        "(budget {:.1f} GB){}",
        g.backend_.snap_tokens().size(), slot, g.backend_.stash_bytes() / 1e9, backend::free_ram_bytes() / 1e9,
        g.ram_gb_, g.disk_dir_.empty() ? ", and the SSD cache is off" : ", and the SSD would not take it");
}

bool KeepRule::keeps(Generator& g, int slot, const std::vector<int32_t>& prompt, size_t& held_tokens,
                     std::string& why) {
    held_tokens = 0;
    if (!g.backend_.slot_active(slot)) return true;
    struct Back {
        Generator& g;
        int slot;
        ~Back() { g.restore_slot(slot); }
    } back{g, g.backend_.slot()};
    g.backend_.use_slot(slot);
    if (spare(g)) return true;
    const Generator::Source src = g.find_source(prompt);
    if (src.pick == 0 || src.pick == 1) return true;  // the prompt continues the conversation: nothing leaves
    struct KeepGuard {
        uint64_t& slot;
        uint64_t saved;
        ~KeepGuard() { slot = saved; }
    } guard{g.keep_, g.keep_};
    if (src.pick == 2) g.keep_ = g.stash_[src.stash].used;  // must not evict the entry this prompt will fetch
    if (g.slots_ >= 2 && g.stash_admits(false, false, false)) return true;
    if (!g.disk_dir_.empty() && !g.backend_.unstash_replays() && g.displace_plan(false)) return true;
    held_tokens = g.backend_.snap_tokens().size();
    explain(g, slot, why);
    return false;
}

bool KeepRule::disk_ram_fits(const Generator& g, double bytes) {
    const double free = backend::free_ram_bytes();
    if (backend::stash_fits(bytes, g.ram_gb_, free, 0)) return true;
    if (reads_in_pieces(g.backend_)) {
        size_t row = 0;
        for (const size_t w : g.backend_.stash_plane_bytes()) row += w;
        const size_t kv = row * g.backend_.snap_tokens().size();
        const size_t all = g.backend_.stash_bytes();
        const double head = static_cast<double>(all > kv ? all - kv : 0);
        return backend::transient_fits(head + static_cast<double>(row), free);
    }
    return backend::transient_fits(bytes, free) && g.disk_writer_.transient_free();
}

}  // namespace tona::server
