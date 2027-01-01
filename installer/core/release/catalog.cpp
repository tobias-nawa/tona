// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/catalog.h"

#include <algorithm>

#include "core/flow.h"
#include "core/release/model_fetch.h"
#include "core/setup/kv_plan.h"
#include "offer/offer.h"

namespace fs = std::filesystem;

namespace tona::install {

double CatalogEntry::size_gb() const {
    double n = 0;
    for (const ModelFile& f : files) n += static_cast<double>(f.size);
    return n / 1e9;
}

std::string default_drafter(const std::string& model) {
    if (const CatalogEntry* e = find_entry(model))
        return !e->mtp.empty() ? "mtp" : !e->dflash.empty() ? "dflash" : "none";
    return "none";
}

// On cards below this much graphics memory DSpark displaces Inkling experts into PCIe host RAM (37.4 vs 80.7 tok/s on
// an RTX 4070 12 GB, measured). The memory counted is the card's, as on an idle card: a game that holds the card while
// the setup runs must not decide a drafter that stays until the next setup. (The engine's own planner, asked on the
// idle 12 GB card, would keep the drafter: the threshold is the measurement, not the planner.)
inline constexpr double kDrafterMinCardGb = 14.0;

std::string default_drafter(const std::string& model, const Settings& s) {
    if (model == "inkling-2-mini-iq3_s" && s.backend == "cuda" && idle_card(s).vram_gb > 0 &&
        idle_card(s).vram_gb < kDrafterMinCardGb)
        return "none";
    return default_drafter(model);
}

std::string drafter_entry_id(const std::string& drafter, const std::string& model) {
    const CatalogEntry* m = find_entry(model);
    if (!m) return "";
    if (drafter == "mtp") return m->mtp;
    if (drafter == "dflash") return m->dflash;
    return "";
}

std::string mmproj_entry_id(const std::string& model) {
    const CatalogEntry* m = find_entry(model);
    return m ? m->mmproj : "";
}

bool pinned(const CatalogEntry& e) {
    const auto is_commit = [](const std::string& r) {
        return r.size() == 40 && r.find_first_not_of("0123456789abcdef") == std::string::npos;
    };
    for (const ModelFile& f : e.files)
        if (!e.repo_of(f).contains('/') || !is_commit(e.revision_of(f))) return false;
    return !e.files.empty();
}

const CatalogEntry* find_entry(const std::string& id) {
    for (const CatalogEntry& e : embedded_catalog())
        if (e.id == id) return &e;
    return nullptr;
}

const ProfileBlob* find_profile(const std::string& id) {
    for (const ProfileBlob& p : embedded_profiles())
        if (p.id == id) return &p;
    return nullptr;
}

bool is_audio_model(std::string_view id) {
    if (id == "nemotron-3-diarization") return true;
    const offer::ModelCard* c = offer::model_card(std::string(id));
    if (!c || c->tasks.empty()) return false;
    return std::all_of(c->tasks.begin(), c->tasks.end(), [](const std::string& t) { return t == "transcription"; });
}

bool is_document_model(std::string_view id) {
    const offer::ModelCard* c = offer::model_card(std::string(id));
    if (!c || c->tasks.empty()) return false;
    return std::all_of(c->tasks.begin(), c->tasks.end(), [](const std::string& t) { return t == "documents"; });
}

bool is_side_model(std::string_view id) { return is_audio_model(id) || is_document_model(id); }

fs::path model_dir(const std::string& models_dir, const CatalogEntry& e) {
    if (e.kind == "mmproj") {
        for (const CatalogEntry& m : embedded_catalog())
            if (m.mmproj == e.id) return fs::path(models_dir) / m.id;
    }
    return fs::path(models_dir) / e.id;
}

bool model_present(const std::string& models_dir, const CatalogEntry& e) {
    for (const ModelFile& f : e.files)
        if (!file_marked_verified(model_dir(models_dir, e) / f.name(), f)) return false;
    return true;
}

std::vector<ModelInfo> release_catalog(const std::string& models_dir) {
    std::vector<ModelInfo> out;
    for (const CatalogEntry& e : embedded_catalog()) {
        ModelInfo m;
        m.id = e.id, m.title = e.title, m.kind = e.kind, m.license = e.license, m.quality = e.quality;
        m.first_file = e.files.front().name(), m.size_gb = e.size_gb(), m.tested = e.tested;
        m.present = model_present(models_dir, e);
        if (!m.present) m.partial_bytes = bytes_on_disk(e, models_dir);
        out.push_back(std::move(m));
    }
    return out;
}

std::vector<ModelInfo> catalog_of(const Target& t) {
    return t.release ? release_catalog(t.models_dir) : load_catalog(t.repo);
}

}  // namespace tona::install
