// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/space.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <sstream>

#include "core/catalog.h"
#include "core/release/model_fetch.h"

namespace fs = std::filesystem;

namespace tona::install {

namespace {

// The install step (fetch_model) takes a file with the pinned size and hashes it instead of fetching it
bool file_here(const fs::path& file, const ModelFile& f) {
    std::error_code ec;
    return file_marked_verified(file, f) || (fs::is_regular_file(file, ec) && fs::file_size(file, ec) == f.size);
}

#ifndef _WIN32
// The folder that exists, going up from `p`
fs::path existing_part(fs::path p) {
    std::error_code ec;
    while (!p.empty() && !fs::exists(p, ec) && p != p.parent_path()) p = p.parent_path();
    return p;
}

dev_t device_of(const std::string& path) {
    struct stat st{};
    return ::stat(existing_part(path).c_str(), &st) == 0 ? st.st_dev : 0;
}

bool real_filesystem(const std::string& type) {
    static const std::set<std::string> kinds = {"ext4", "xfs", "btrfs", "f2fs", "exfat", "ntfs3", "ntfs", "zfs"};
    return kinds.contains(type);
}
#endif

// Languages the old model is strong in and the new one is not: what the swap costs
std::string weaker_in(const std::string& from, const std::string& to) {
    const offer::ModelCard *a = offer::model_card(from), *b = offer::model_card(to);
    std::string out;
    if (!a || !b) return out;
    for (const offer::Language& l : offer::languages()) {
        const offer::LanguageVerdict *va = a->verdict(l.id), *vb = b->verdict(l.id);
        if (va && vb && va->level == offer::Level::Strong && vb->level != offer::Level::Strong)
            out += (out.empty() ? "" : ", ") + l.label;
    }
    return out;
}

// "Inkling 2 Mini (11.9 GB), Ornith 1.5 35B (21.7 GB)": the size is what the model takes with its drafter
std::string names_of(const std::vector<std::string>& ids) {
    std::string out;
    for (const std::string& id : ids) {
        const offer::ModelCard* c = offer::model_card(id);
        out += (out.empty() ? "" : ", ") + (c ? c->name : id) +
               std::format(" ({})", size_text(static_cast<double>(model_bytes(id))));
    }
    return out;
}

}  // namespace

uint64_t entry_bytes(const std::string& id) {
    const CatalogEntry* e = find_entry(id);
    uint64_t n = 0;
    if (e)
        for (const ModelFile& f : e->files) n += f.size;
    return n;
}

LoadSplit entry_split(const std::string& id, const std::string& models_dir) {
    LoadSplit n;
    const CatalogEntry* e = id.empty() ? nullptr : find_entry(id);
    if (!e) return n;
    for (const ModelFile& f : e->files)
        (!models_dir.empty() && file_here(model_dir(models_dir, *e) / f.name(), f) ? n.here : n.download) += f.size;
    return n;
}

LoadSplit load_split(const Settings& s, const std::string& models_dir) {
    std::vector<std::string> ids = models_of(s);
    std::vector<std::string> seen_companions;
    const auto add_unique = [&](const std::string& cid) {
        if (!cid.empty() && std::find(seen_companions.begin(), seen_companions.end(), cid) == seen_companions.end()) {
            seen_companions.push_back(cid);
            ids.push_back(cid);
        }
    };
    for (const std::string& id : models_of(s)) {
        const std::string kind = id == s.model ? s.drafter : default_drafter(id, s);
        if (kind != "none") add_unique(drafter_entry_id(kind, id));
        add_unique(mmproj_entry_id(id));
    }
    LoadSplit n;
    for (const std::string& id : ids) {
        const LoadSplit one = entry_split(id, models_dir);
        n.download += one.download, n.here += one.here;
    }
    return n;
}

LoadSplit model_split(const std::string& id, const std::string& models_dir) {
    LoadSplit n = entry_split(id, models_dir);
    const std::string d = default_drafter(id);
    if (d != "none") {
        const LoadSplit x = entry_split(drafter_entry_id(d, id), models_dir);
        n.download += x.download, n.here += x.here;
    }
    if (const std::string vp = mmproj_entry_id(id); !vp.empty()) {
        const LoadSplit x = entry_split(vp, models_dir);
        n.download += x.download, n.here += x.here;
    }
    return n;
}

uint64_t model_bytes(const std::string& id) {
    const std::string d = default_drafter(id);
    const std::string vp = mmproj_entry_id(id);
    return entry_bytes(id) + (d == "none" ? 0 : entry_bytes(drafter_entry_id(d, id))) +
           (vp.empty() ? 0 : entry_bytes(vp));
}

std::vector<KeptModel> kept_models(const Settings& s, const std::string& models_dir) {
    std::vector<KeptModel> out;
    if (models_dir.empty()) return out;
    const std::vector<std::string> chosen = models_of(s);
    for (const offer::ModelCard& c : offer::model_cards()) {
        if (!find_entry(c.id) || std::find(chosen.begin(), chosen.end(), c.id) != chosen.end()) continue;
        // complete only: the control center removes what it lists as installed, a half download is not one
        const LoadSplit n = model_split(c.id, models_dir);
        if (n.here > 0 && n.download == 0) out.push_back({c.id, c.name, n.here});
    }
    return out;
}

std::string kept_line(const KeptModel& k) {
    // 78 columns for a name of 24 glyphs: one row on the last page of the wizard, which has no room to spare at 80x24
    return std::format("Kept, not chosen: {} ({}). Remove: tona, 2, then x.", k.name,
                       size_text(static_cast<double>(k.bytes)));
}

std::string load_text(const LoadSplit& n) {
    std::string t = size_text(static_cast<double>(n.download));
    if (n.here) t += std::format(" ({} already here, verified on install)", size_text(static_cast<double>(n.here)));
    return t;
}

uint64_t bytes_to_load(const Settings& s, const std::string& models_dir) { return load_split(s, models_dir).download; }

double seconds_to_load(uint64_t bytes, double mbit_per_s) {
    return static_cast<double>(bytes) * 8 / (mbit_per_s * 1e6);
}

std::string size_text(double bytes) {
    const double gb = bytes / 1e9;
    return gb >= 1000 ? std::format("{:.1f} TB", gb / 1000) : std::format("{:.1f} GB", gb);
}

std::string disk_need_text(uint64_t download, uint64_t free_bytes) {
    return std::format("need {} (download {} + buffer {}), free {}",
                       size_text(static_cast<double>(disk_need(download))), size_text(static_cast<double>(download)),
                       size_text(static_cast<double>(kBufferBytes)), size_text(static_cast<double>(free_bytes)));
}

std::string duration_text(double seconds) {
    const long min = std::lround(seconds / 60);
    if (min < 1) return "< 1 min";
    if (min < 60) return std::format("≈ {} min", min);
    return min % 60 == 0 ? std::format("≈ {} h", min / 60) : std::format("≈ {} h {} min", min / 60, min % 60);
}

std::vector<Place> find_places(const std::string& current_dir) {
    std::vector<Place> out;
#ifdef _WIN32
    std::error_code ec;
    const std::string cur_root = fs::absolute(current_dir, ec).root_name().string();
    char drives[512] = {};
    const DWORD n = GetLogicalDriveStringsA(sizeof drives - 1, drives);
    for (const char* p = drives; p < drives + n && *p; p += std::strlen(p) + 1) {
        if (GetDriveTypeA(p) != DRIVE_FIXED) continue;
        const std::string root(p);
        if (!cur_root.empty() && root.starts_with(cur_root)) continue;
        const fs::space_info sp = fs::space(root, ec);
        if (!ec) out.push_back({root, static_cast<uint64_t>(sp.available)});
    }
#else
    std::set<dev_t> seen = {device_of(current_dir)};
    std::ifstream in("/proc/mounts");
    for (std::string line; std::getline(in, line);) {
        std::istringstream f(line);
        std::string dev, mnt, type;
        f >> dev >> mnt >> type;
        // /proc/mounts writes a space in a path as \040
        for (size_t p; (p = mnt.find("\\040")) != std::string::npos;) mnt.replace(p, 4, " ");
        if (!real_filesystem(type) || mnt.starts_with("/boot") || ::access(mnt.c_str(), W_OK) != 0) continue;
        const dev_t d = device_of(mnt);
        std::error_code ec;
        const fs::space_info sp = fs::space(mnt, ec);
        if (!seen.insert(d).second || ec) continue;
        out.push_back({mnt, static_cast<uint64_t>(sp.available)});
    }
#endif
    return out;
}

bool fits(const Settings& s, const std::string& models_dir, uint64_t free_bytes) {
    return bytes_to_load(s, models_dir) + kBufferBytes <= free_bytes;
}

namespace {

// Smaller lists that fit, the longest first (at most two): "only the Coder, Bolt later"
void add_shorter_list(const Settings& s, const Selection& sel, const HwBudget& budget, const SpaceContext& ctx,
                      std::vector<SpaceOption>& out) {
    const size_t n = sel.models.size();
    for (size_t keep = n; keep-- > 1 && out.size() < 2;) {
        for (unsigned mask = 1; mask < (1U << n) && out.size() < 2; mask++) {
            if (static_cast<size_t>(std::popcount(mask)) != keep) continue;
            std::vector<std::string> now, later;
            for (size_t i = 0; i < n; i++) (mask >> i & 1U ? now : later).push_back(sel.models[i]);
            Selection part;
            FlowError err;
            if (!selection_from_names({{}, sel.languages, now}, budget, part, err)) continue;
            if (!fits(apply_selection(s, part), ctx.models_dir, ctx.free_bytes)) continue;
            out.push_back(
                {std::format("{} {}, {} {}", "Download only:", names_of(part.models), "not now:", names_of(later)), "",
                 part, ""});
        }
    }
}

void add_swaps(const Settings& s, const Selection& sel, const HwBudget& budget, const SpaceContext& ctx,
               std::vector<SpaceOption>& out) {
    for (const TaskModels& tm : task_models(sel, budget)) {
        if (!tm.alternative || !contains(sel.models, tm.recommended->id) || contains(sel.models, tm.alternative->id))
            continue;
        if (model_bytes(tm.alternative->id) >= model_bytes(tm.recommended->id)) continue;
        Selection swapped = sel;
        toggle_model(swapped, tm.recommended->id, budget);
        toggle_model(swapped, tm.alternative->id, budget);
        if (!fits(apply_selection(s, swapped), ctx.models_dir, ctx.free_bytes)) continue;
        const std::string weaker = weaker_in(tm.recommended->id, tm.alternative->id);
        const std::string label =
            std::format("Replace {} ({}) by {} ({})", tm.recommended->name,
                        size_text(static_cast<double>(model_bytes(tm.recommended->id))), tm.alternative->name,
                        size_text(static_cast<double>(model_bytes(tm.alternative->id))));
        out.push_back({label, weaker.empty() ? "" : std::string("weaker in ") + weaker, swapped, ""});
    }
}

void add_places(const Settings& s, const Selection& sel, const SpaceContext& ctx, std::vector<SpaceOption>& out) {
    for (const Place& p : ctx.places) {
        const std::string dir = p.path + "/tona";
        if (!fits(apply_selection(s, sel), dir + "/models", p.free_bytes)) continue;
        out.push_back({std::format("{} {} {}", "Another place:", p.path,
                                   std::format("({} {})", size_text(static_cast<double>(p.free_bytes)), "free")),
                       "", sel, dir});
    }
}

}  // namespace

std::vector<SpaceOption> space_options(const Settings& s, const Selection& sel, const HwBudget& budget,
                                       const SpaceContext& ctx) {
    std::vector<SpaceOption> out;
    add_shorter_list(s, sel, budget, ctx, out);
    add_places(s, sel, ctx, out);
    add_swaps(s, sel, budget, ctx, out);
    return out;
}

std::vector<SpaceOption> space_options(const Settings& s, const Selection& sel, const std::string& cls,
                                       const SpaceContext& ctx) {
    return space_options(s, sel, budget_for_class(cls), ctx);
}

}  // namespace tona::install
