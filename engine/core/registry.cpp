// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/registry.h"

#include <algorithm>
#include <format>
#include <limits>
#include <mutex>
#include <stdexcept>

#include "models/audio/registry.h"
#include "models/kv_choice.h"
#include "models/model_registry.h"
#include "models/qwen3_embed/embedder.h"

namespace tona::backend::registry {

namespace {

std::vector<Entry>& list() {
    static std::vector<Entry> l;
    return l;
}

std::mutex& modality_mu() {
    static std::mutex mu;
    return mu;
}

std::vector<EmbedEntry>& embed_list() {
    static std::vector<EmbedEntry> l;
    return l;
}

std::vector<VisionEntry>& vision_list() {
    static std::vector<VisionEntry> l;
    return l;
}

std::vector<ReaderEntry>& reader_list() {
    static std::vector<ReaderEntry> l;
    return l;
}

std::vector<AudioEntry>& audio_list() {
    static std::vector<AudioEntry> l;
    return l;
}

const char* tier_name(Tier t) {
    switch (t) {
        case Tier::One:
            return "tier 1";
        case Tier::Two:
            return "tier 2";
        case Tier::Three:
            return "tier 3";
    }
    return "?";
}

std::vector<std::string>& auto_order() {
    static std::vector<std::string> o;
    return o;
}

size_t order_of(const Entry& e) {
    const auto& o = auto_order();
    for (size_t i = 0; i < o.size(); ++i)
        if (o[i] == e.name) return i;
    throw std::logic_error("backend " + e.name + " is missing from the auto order (engine/backends/auto_order.txt)");
}

size_t soft_order_of(std::string_view name) {
    const auto& o = auto_order();
    for (size_t i = 0; i < o.size(); ++i)
        if (o[i] == name) return i;
    return std::numeric_limits<size_t>::max();
}

// a ranks before b for arch: the better tier first, then the auto order
bool ranks_before(const Entry& a, const Entry& b, ArchId arch) {
    const Tier ta = a.support(arch)->tier, tb = b.support(arch)->tier;
    if (ta != tb) return ta < tb;
    return order_of(a) < order_of(b);
}

std::string type_name(uint32_t type) { return ggml_type_info(type)->name; }

bool match_name_or_alias(std::string_view primary, const std::vector<std::string>& aliases, std::string_view n) {
    if (primary == n) return true;
    return std::any_of(aliases.begin(), aliases.end(), [&](const std::string& a) { return a == n; });
}

bool probe_ok(const ProbeFn& probe, std::string& why) { return !probe || probe(why); }

template <class E>
std::string join_names(const std::vector<E>& entries) {
    std::string names;
    for (const E& e : entries) names += (names.empty() ? "" : ", ") + e.name;
    return names;
}

template <class E>
void upsert_modality(std::vector<E>& vec, E entry) {
    auto it = std::find_if(vec.begin(), vec.end(), [&](const E& x) { return x.name == entry.name; });
    if (it != vec.end())
        *it = std::move(entry);
    else
        vec.push_back(std::move(entry));
}

template <class E>
void erase_modality(std::vector<E>& vec, std::string_view name) {
    std::erase_if(vec, [&](const E& x) { return x.matches_name(name); });
}

template <class E>
const E* find_auto_modality(const std::vector<E>& vec, bool cpu_fallback, std::string& tried) {
    const E* best = nullptr;
    size_t best_ord = std::numeric_limits<size_t>::max();
    const E* cpu = nullptr;
    for (const E& e : vec) {
        if (cpu_fallback && e.name == "cpu") cpu = &e;
        if (!e.auto_pick) continue;
        std::string why;
        if (!probe_ok(e.probe, why)) {
            tried += "\n  " + e.name + ": " + (why.empty() ? "unavailable" : why);
            continue;
        }
        const size_t ord = soft_order_of(e.name);
        if (!best || ord < best_ord) {
            best = &e;
            best_ord = ord;
        }
    }
    if (best) return best;
    if (cpu) {
        std::string why;
        if (probe_ok(cpu->probe, why)) return cpu;
        tried += "\n  " + cpu->name + ": " + (why.empty() ? "unavailable" : why);
    }
    return nullptr;
}

template <class E>
const E& pick_modality(const std::vector<E>& vec, std::string_view modality, std::string_view name, bool cpu_fallback) {
    const bool any = name.empty() || name == "auto";
    std::string tried;
    if (any) {
        if (const E* chosen = find_auto_modality(vec, cpu_fallback, tried)) return *chosen;
        if (vec.empty()) throw std::runtime_error(std::format("no {} backend is registered in this build", modality));
        if (!tried.empty()) throw std::runtime_error(std::format("no usable {} backend:{}", modality, tried));
        throw std::runtime_error(
            std::format("no {} backend is taken automatically (registered: {})", modality, join_names(vec)));
    }
    for (const E& e : vec) {
        if (!e.matches_name(name)) continue;
        std::string why;
        if (probe_ok(e.probe, why)) return e;
        throw std::runtime_error(
            std::format("{} backend {} is not usable: {}", modality, e.name, why.empty() ? "unavailable" : why));
    }
    throw std::runtime_error(std::format("backend {} has no path for {} (registered: {})", name, modality,
                                         vec.empty() ? "none" : join_names(vec)));
}

// Why pick found nothing: no backend built in, none taken by "auto", an unknown name, or every candidate refused
std::runtime_error no_pick_error(std::string_view name, bool any, const std::string& tried) {
    if (list().empty()) return std::runtime_error("this program was built without a backend");
    if (!tried.empty()) return std::runtime_error("no usable backend:" + tried);
    if (any) return std::runtime_error("no backend is taken automatically here; name one with --backend");
    return std::runtime_error("unknown backend \"" + std::string(name) + "\" (built in: " + join_names(list()) + ")");
}

}  // namespace

const ArchSupport* Entry::support(ArchId a) const {
    for (const ArchSupport& s : archs)
        if (s.arch == a) return &s;
    return nullptr;
}

bool Entry::matches_name(std::string_view n) const { return match_name_or_alias(name, aliases, n); }
bool EmbedEntry::matches_name(std::string_view n) const { return match_name_or_alias(name, aliases, n); }
bool VisionEntry::matches_name(std::string_view n) const { return match_name_or_alias(name, aliases, n); }
bool ReaderEntry::matches_name(std::string_view n) const { return match_name_or_alias(name, aliases, n); }
bool AudioEntry::matches_name(std::string_view n) const { return match_name_or_alias(name, aliases, n); }

void add(Entry e) {
    for (const Entry& x : list()) {
        if (x.matches_name(e.name)) throw std::logic_error("backend registered twice: " + e.name);
        for (const std::string& alias : e.aliases)
            if (x.matches_name(alias)) throw std::logic_error("backend alias registered twice: " + alias);
    }
    list().push_back(std::move(e));
}

const std::vector<Entry>& entries() { return list(); }

void set_auto_order(std::vector<std::string> names) { auto_order() = std::move(names); }

const Entry& pick(std::string_view name, ArchId arch) {
    const bool any = name.empty() || name == "auto";
    std::string tried;
    const Entry* best = nullptr;
    for (const Entry& e : list()) {
        if (!any && !e.matches_name(name)) continue;
        if (any && !e.auto_pick) continue;
        std::string why;
        if (!e.support(arch))
            tried += std::format("\n  {}: no support for {}", e.name, arch_name(arch));
        else if (!e.probe(why))
            tried += "\n  " + e.name + ": " + why;
        else if (!any)
            return e;
        else if (!best || ranks_before(e, *best, arch))
            best = &e;
    }
    if (best) return *best;
    throw no_pick_error(name, any, tried);
}

void check_weight_types(const Entry& e, const ModelBase& m) {
    const ArchSupport* s = e.support(m.arch());
    if (!s) throw std::runtime_error(std::format("{}: no support for {}", e.name, arch_name(m.arch())));
    for (const WeightType& w : weight_types(m.gguf()))
        if (!s->types.contains(w.type))
            throw std::runtime_error(std::format("{} is {}; {} has no kernel for it for {}", w.first_tensor,
                                                 type_name(w.type), e.name, arch_name(m.arch())));
}

std::string kv_format_notice(std::string_view backend, ArchId arch) {
    const KvPlatform p = backend == "hip"     ? KvPlatform::Hip
                         : backend == "cuda"  ? KvPlatform::Cuda
                         : backend == "metal" ? KvPlatform::Metal
                                              : KvPlatform::Cpu;
    if (p == KvPlatform::Cpu) return "";
    for (const ModelDescriptor& d : registered_models())
        if (d.id == arch) return kv8::resolve_from_env(d.kv_formats, p).notice;
    return "";
}

std::unique_ptr<Backend> create(std::string_view name, const ModelBase& m, const CreateOptions& o) {
    const Entry& e = pick(name, m.arch());
    check_weight_types(e, m);
    kv8::say_once(kv_format_notice(e.name, m.arch()));
    return e.create(m, o);
}

void add_embed(EmbedEntry e) {
    std::lock_guard lk(modality_mu());
    upsert_modality(embed_list(), std::move(e));
}

void remove_embed(std::string_view name) {
    std::lock_guard lk(modality_mu());
    erase_modality(embed_list(), name);
}

const std::vector<EmbedEntry>& embed_entries() { return embed_list(); }

bool has_embed(std::string_view name) {
    std::lock_guard lk(modality_mu());
    const auto& vec = embed_list();
    if (name.empty() || name == "auto") return !vec.empty();
    return std::any_of(vec.begin(), vec.end(), [&](const EmbedEntry& e) { return e.matches_name(name); });
}

const EmbedEntry& pick_embed(std::string_view name) {
    std::lock_guard lk(modality_mu());
    return pick_modality(embed_list(), "embedding", name, /*cpu_fallback=*/true);
}

std::unique_ptr<qwen3_embed::Embedder> create_embed(std::string_view name, const qwen3_embed::Model& m, int device) {
    std::function<std::unique_ptr<qwen3_embed::Embedder>(const qwen3_embed::Model&, int)> factory;
    {
        std::lock_guard lk(modality_mu());
        factory = pick_modality(embed_list(), "embedding", name, /*cpu_fallback=*/true).create;
    }
    return factory(m, device);
}

void add_vision(VisionEntry e) {
    std::lock_guard lk(modality_mu());
    upsert_modality(vision_list(), std::move(e));
}

void remove_vision(std::string_view name) {
    std::lock_guard lk(modality_mu());
    erase_modality(vision_list(), name);
}

const std::vector<VisionEntry>& vision_entries() { return vision_list(); }

bool has_vision(std::string_view name) {
    std::lock_guard lk(modality_mu());
    const auto& vec = vision_list();
    if (name.empty() || name == "auto") return !vec.empty();
    return std::any_of(vec.begin(), vec.end(), [&](const VisionEntry& e) { return e.matches_name(name); });
}

std::shared_ptr<vision::ImageEncoder> create_vision(std::string_view name, const vision::Mmproj& tower, bool resident) {
    std::function<std::shared_ptr<vision::ImageEncoder>(const vision::Mmproj&, bool)> factory;
    {
        std::lock_guard lk(modality_mu());
        const auto& vec = vision_list();
        const bool any = name.empty() || name == "auto";
        if (any) {
            std::string tried;
            if (const VisionEntry* chosen = find_auto_modality(vec, /*cpu_fallback=*/false, tried))
                factory = chosen->create;
        } else {
            for (const VisionEntry& e : vec) {
                std::string why;
                if (e.matches_name(name) && probe_ok(e.probe, why)) {
                    factory = e.create;
                    break;
                }
            }
        }
    }
    return factory ? factory(tower, resident) : nullptr;
}

void add_reader(ReaderEntry e) {
    std::lock_guard lk(modality_mu());
    upsert_modality(reader_list(), std::move(e));
}

void remove_reader(std::string_view name) {
    std::lock_guard lk(modality_mu());
    erase_modality(reader_list(), name);
}

std::function<mineru::GpuParts(const mineru::ReaderBuild&)> reader_builder(std::string_view name) {
    std::lock_guard lk(modality_mu());
    const auto& vec = reader_list();
    if (name.empty() || name == "auto") {
        std::string tried;
        const ReaderEntry* chosen = find_auto_modality(vec, /*cpu_fallback=*/false, tried);
        return chosen ? chosen->build : nullptr;
    }
    for (const ReaderEntry& e : vec) {
        std::string why;
        if (e.matches_name(name) && probe_ok(e.probe, why)) return e.build;
    }
    return nullptr;
}

void add_audio(AudioEntry e) {
    std::lock_guard lk(modality_mu());
    upsert_modality(audio_list(), std::move(e));
}

void remove_audio(std::string_view name) {
    std::lock_guard lk(modality_mu());
    erase_modality(audio_list(), name);
}

const std::vector<AudioEntry>& audio_entries() { return audio_list(); }

bool has_audio(std::string_view name) {
    std::lock_guard lk(modality_mu());
    const auto& vec = audio_list();
    if (name.empty() || name == "auto") return !vec.empty();
    return std::any_of(vec.begin(), vec.end(), [&](const AudioEntry& e) { return e.matches_name(name); });
}

const AudioEntry& pick_audio(std::string_view name) {
    std::lock_guard lk(modality_mu());
    return pick_modality(audio_list(), "audio", name, /*cpu_fallback=*/true);
}

std::unique_ptr<models::audio::AudioModel> create_audio(std::string_view name, const std::string& gguf_path,
                                                        int device) {
    std::function<std::unique_ptr<models::audio::AudioModel>(const std::string&, int)> factory;
    {
        std::lock_guard lk(modality_mu());
        factory = pick_modality(audio_list(), "audio", name, /*cpu_fallback=*/true).create;
    }
    return factory(gguf_path, device);
}

std::string support_matrix() {
    std::string out;
    for (const Entry& e : list())
        for (const ArchSupport& s : e.archs) {
            std::string types;
            for (uint32_t t : s.types.types()) types += (types.empty() ? "" : " ") + type_name(t);
            out += std::format("{:<12} {:<16} {}  types: {}\n", e.name, arch_name(s.arch), tier_name(s.tier), types);
        }
    return out;
}

}  // namespace tona::backend::registry
