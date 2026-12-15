// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/model_pool.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

#include "base/json_safe.h"

namespace fs = std::filesystem;

namespace tona::server {

namespace {

bool matches_slot(const ModelSlot& slot, const std::string& name) {
    if (slot.id == name) return true;
    return std::find(slot.aliases.begin(), slot.aliases.end(), name) != slot.aliases.end();
}

}  // namespace

ModelPool::ModelPool() { add("default", true); }

ModelPool::~ModelPool() {
    shutdown_all();
    std::vector<std::shared_ptr<ModelSlot>> doomed;
    {
        std::lock_guard<std::mutex> lock(mu_);
        doomed.swap(slots_);
    }
}

ModelSlot& ModelPool::add(std::string id, bool make_default) {
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i]->id == id) {
            if (make_default) default_idx_ = i;
            return *slots_[i];
        }
    }
    auto slot = std::make_shared<ModelSlot>();
    slot->id = std::move(id);
    slots_.push_back(std::move(slot));
    if (make_default || slots_.size() == 1) default_idx_ = slots_.size() - 1;
    return *slots_.back();
}

bool ModelPool::add_populated(std::shared_ptr<ModelSlot> slot) {
    if (!slot || slot->id.empty()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (find_locked(slot->id) != nullptr) return false;
    slots_.push_back(std::move(slot));
    if (slots_.size() == 1) default_idx_ = 0;
    return true;
}

void ModelPool::add_alias(ModelSlot& slot, std::string alias) {
    if (alias.empty()) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (slot.id == alias) return;
    if (std::find(slot.aliases.begin(), slot.aliases.end(), alias) == slot.aliases.end())
        slot.aliases.push_back(std::move(alias));
}

void ModelPool::set_default_identity(std::string id, std::string display_name) {
    std::lock_guard<std::mutex> lock(mu_);
    ModelSlot& s = *slots_[default_idx_];
    if (!id.empty()) s.id = std::move(id);
    if (!display_name.empty()) s.display_name = std::move(display_name);
}

void ModelPool::set_slot_identity(ModelSlot& slot, std::string id, std::string display_name) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!id.empty()) {
        if (slot.id.empty() || slot.id == "default")
            slot.id = std::move(id);
        else if (slot.id != id && std::find(slot.aliases.begin(), slot.aliases.end(), id) == slot.aliases.end())
            slot.aliases.push_back(std::move(id));
    }
    if (!display_name.empty() && slot.display_name.empty()) slot.display_name = std::move(display_name);
}

void ModelPool::set_slot_task(ModelSlot& slot, std::string task) {
    if (task.empty()) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (slot.task.empty()) slot.task = std::move(task);
}

SlotIdentity ModelPool::identity_of(const ModelSlot& slot) const {
    std::lock_guard<std::mutex> lock(mu_);
    return {slot.id, slot.display_name, slot.task};
}

ModelSlotSpec ModelPool::spec_of(const ModelSlot& slot) const {
    std::lock_guard<std::mutex> lock(mu_);
    return slot.spec;
}

void ModelPool::fill_slot_spec(ModelSlot& slot, const ModelCatalogEntry& entry) {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot.spec.model_path.empty()) slot.spec.model_path = entry.spec.model_path;
    if (slot.spec.drafter_flag.empty() && !entry.spec.drafter_flag.empty()) {
        slot.spec.drafter_flag = entry.spec.drafter_flag;
        slot.spec.drafter_path = entry.spec.drafter_path;
    }
    if (slot.spec.mmproj_path.empty()) slot.spec.mmproj_path = entry.spec.mmproj_path;
    if (slot.spec.profile_path.empty()) slot.spec.profile_path = entry.spec.profile_path;
    if (slot.spec.n_ctx == 0) slot.spec.n_ctx = entry.spec.n_ctx;
}

void ModelPool::set_active(const ModelSlot& slot) {
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].get() == &slot) {
            default_idx_ = i;
            return;
        }
    }
}

bool ModelPool::is_active(const ModelSlot& slot) const {
    std::lock_guard<std::mutex> lock(mu_);
    return !slots_.empty() && slots_[default_idx_].get() == &slot;
}

std::shared_ptr<ModelSlot> ModelPool::find_locked(const std::string& id) const {
    if (id.empty()) return nullptr;
    for (const auto& s : slots_)
        if (matches_slot(*s, id)) return s;
    return nullptr;
}

std::shared_ptr<ModelSlot> ModelPool::find(const std::string& id) {
    std::lock_guard<std::mutex> lock(mu_);
    return find_locked(id);
}

std::shared_ptr<const ModelSlot> ModelPool::find(const std::string& id) const {
    std::lock_guard<std::mutex> lock(mu_);
    return find_locked(id);
}

std::shared_ptr<ModelSlot> ModelPool::resolve_locked(const std::string& requested_model) const {
    if (slots_.empty()) return nullptr;
    if (requested_model.empty() || requested_model == "default") return slots_[default_idx_];
    if (auto exact = find_locked(requested_model)) return exact;
    // Single-model servers accept arbitrary client model names; multi-model servers still map Claude Code's
    // claude-* subagent aliases onto the active slot so subagents keep working during live switching.
    if (slots_.size() == 1 || requested_model.starts_with("claude-")) return slots_[default_idx_];
    return nullptr;
}

std::shared_ptr<ModelSlot> ModelPool::resolve(const std::string& requested_model) {
    std::lock_guard<std::mutex> lock(mu_);
    return resolve_locked(requested_model);
}

std::shared_ptr<const ModelSlot> ModelPool::resolve(const std::string& requested_model) const {
    std::lock_guard<std::mutex> lock(mu_);
    return resolve_locked(requested_model);
}

bool ModelPool::contains(const ModelSlot& slot) const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& s : slots_)
        if (s.get() == &slot) return true;
    return false;
}

bool ModelPool::drain_others_locked(const ModelSlot& keep) {
    for (const auto& other : all()) {
        if (other.get() == &keep || !other->lifecycle) continue;
        if (other->lifecycle->state() == ModelState::Unloaded) continue;
        if (!other->lifecycle->drain_and_unload()) return false;
    }
    return true;
}

ModelLifecycle::LeaseResult ModelPool::acquire_lease(const std::shared_ptr<ModelSlot>& target, bool evict_others) {
    if (!target || target->removed.load(std::memory_order_acquire))
        return {ModelLifecycle::Lease{}, ModelState::Exiting, "model was removed"};
    if (!target->lifecycle) return {ModelLifecycle::Lease{}, ModelState::Loaded, {}};
    if (auto lease = target->lifecycle->try_lease(true)) {
        lease.pin(target);
        return {std::move(lease), ModelState::Loaded, {}};
    }
    if (!evict_others) {
        if (target->removed.load(std::memory_order_acquire) || !contains(*target))
            return {ModelLifecycle::Lease{}, ModelState::Exiting, "model was removed"};
        auto got = target->lifecycle->acquire_lease(true, true);
        if (got) {
            got.lease.pin(target);
            set_active(*target);
        }
        return got;
    }
    std::lock_guard<std::mutex> swap_lock(swap_mu_);
    if (target->removed.load(std::memory_order_acquire) || !contains(*target))
        return {ModelLifecycle::Lease{}, ModelState::Exiting, "model was removed"};
    if (auto lease = target->lifecycle->try_lease(true)) {
        lease.pin(target);
        return {std::move(lease), ModelState::Loaded, {}};
    }
    if (!drain_others_locked(*target)) return {ModelLifecycle::Lease{}, ModelState::Exiting, "server is exiting"};
    auto got = target->lifecycle->acquire_lease(true, true);
    if (got) {
        got.lease.pin(target);
        set_active(*target);
    }
    return got;
}

ModelLifecycle::LeaseResult ModelPool::acquire_lease(ModelSlot& target, bool evict_others) {
    return acquire_lease(target.weak_from_this().lock(), evict_others);
}

SwitchResult ModelPool::switch_to(const std::string& id, bool evict_others) {
    if (!evict_others) {
        std::shared_ptr<ModelSlot> target = find(id);
        if (!target || target->removed.load(std::memory_order_acquire))
            return {false, false, "model not found: " + id, nullptr};
        set_active(*target);
        if (!target->lifecycle) return {true, true, {}, std::move(target)};
        std::string err = target->lifecycle->load_now();
        return {true, err.empty(), std::move(err), std::move(target)};
    }
    std::lock_guard<std::mutex> swap_lock(swap_mu_);
    std::shared_ptr<ModelSlot> target = find(id);
    if (!target) return {false, false, "model not found: " + id, nullptr};
    if (!target->lifecycle) {
        set_active(*target);
        return {true, true, {}, std::move(target)};
    }
    if (!drain_others_locked(*target)) return {true, false, "server is exiting", std::move(target)};
    set_active(*target);
    std::string err = target->lifecycle->load_now();
    return {true, err.empty(), std::move(err), std::move(target)};
}

LoadResult ModelPool::load_active(bool evict_others) {
    if (!evict_others) {
        const std::shared_ptr<ModelSlot> target = active();
        if (!target || !target->lifecycle) return {false, false, {}};
        std::string err = target->lifecycle->load_now();
        return {true, err.empty(), std::move(err)};
    }
    std::lock_guard<std::mutex> swap_lock(swap_mu_);
    const std::shared_ptr<ModelSlot> target = active();
    if (!target || !target->lifecycle) return {false, false, {}};
    if (!drain_others_locked(*target)) return {true, false, "server is exiting"};
    std::string err = target->lifecycle->load_now();
    return {true, err.empty(), std::move(err)};
}

RemoveResult ModelPool::remove(const std::string& id) {
    std::lock_guard<std::mutex> swap_lock(swap_mu_);
    std::shared_ptr<ModelSlot> target;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (!matches_slot(*slots_[i], id)) continue;
            if (slots_.size() <= 1) return {true, false, true, "cannot remove the last remaining model slot"};
            target = slots_[i];
            target->removed.store(true, std::memory_order_release);
            slots_.erase(slots_.begin() + static_cast<ptrdiff_t>(i));
            if (default_idx_ == i)
                default_idx_ = 0;
            else if (default_idx_ > i)
                default_idx_--;
            break;
        }
        if (!target) return {false, false, false, "model not found: " + id};
    }
    if (target->lifecycle) target->lifecycle->drain_unload_and_shutdown();
    return {true, true, false, {}};
}

void ModelPool::shutdown_all() {
    for (const auto& s : all())
        if (s->lifecycle) s->lifecycle->shutdown();
}

std::vector<IdleExitSnapshot> ModelPool::idle_exit_snapshots() const {
    std::vector<std::shared_ptr<ModelSlot>> slots;
    {
        std::lock_guard<std::mutex> lock(mu_);
        slots = slots_;
    }
    std::vector<IdleExitSnapshot> snaps;
    snaps.reserve(slots.size());
    for (const auto& s : slots)
        if (s && s->lifecycle) snaps.push_back(s->lifecycle->idle_exit_snapshot());
    return snaps;
}

std::optional<ModelLifecycle::Clock::duration> pool_idle_exit_wait(const ModelPool& pool,
                                                                   std::chrono::milliseconds idle_exit,
                                                                   ModelLifecycle::Clock::time_point now) {
    return group_idle_exit_wait(pool.idle_exit_snapshots(), idle_exit, now);
}

std::shared_ptr<ModelSlot> ModelPool::active() {
    std::lock_guard<std::mutex> lock(mu_);
    return slots_[default_idx_];
}

std::shared_ptr<const ModelSlot> ModelPool::active() const {
    std::lock_guard<std::mutex> lock(mu_);
    return slots_[default_idx_];
}

std::vector<std::shared_ptr<ModelSlot>> ModelPool::all() {
    std::lock_guard<std::mutex> lock(mu_);
    return slots_;
}

size_t ModelPool::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return slots_.size();
}

namespace {

std::string norm_path(const std::string& p) {
    if (p.empty()) return {};
    std::error_code ec;
    const fs::path c = fs::weakly_canonical(fs::path(p), ec);
    return ec ? fs::path(p).lexically_normal().string() : c.string();
}

bool is_non_model_dir(const std::string& name) {
    if (name.empty() || name[0] == '.') return true;
    return name == "draft" || name.starts_with("mtp-") || name.starts_with("dflash-") ||
           name.starts_with("lilicorr-") || name.starts_with("dspark-") || name.ends_with("-mmproj");
}

std::string pick_model_gguf(const fs::path& dir) {
    std::vector<std::string> files;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (!name.ends_with(".gguf") || name.starts_with("mmproj")) continue;
        files.push_back(entry.path().string());
    }
    if (files.empty()) return {};
    std::sort(files.begin(), files.end());
    for (const std::string& f : files)
#if __cplusplus >= 202302L
        if (f.contains("-00001-of-")) return f;
#else
        if (f.find("-00001-of-") != std::string::npos) return f;
#endif
    return files.front();
}

std::string str_field(const json& obj, const char* key) {
    return obj.contains(key) && obj[key].is_string() ? obj[key].get<std::string>() : std::string{};
}

int64_t int_field(const json& obj, const char* key) {
    return obj.contains(key) && obj[key].is_number_integer() ? obj[key].get<int64_t>() : 0;
}

bool parse_catalog_entry(const json& item, ModelCatalogEntry& out) {
    if (!item.is_object()) return false;
    out.id = str_field(item, "id");
    out.spec.model_path = str_field(item, "model_path");
    if (out.id.empty() || out.spec.model_path.empty()) return false;
    std::error_code ec;
    if (!fs::is_regular_file(out.spec.model_path, ec)) return false;
    out.display_name = str_field(item, "display_name");
    out.task = str_field(item, "task");
    if (out.task.empty() && item.contains("tasks") && item["tasks"].is_array() && !item["tasks"].empty() &&
        item["tasks"][0].is_string()) {
        out.task = item["tasks"][0].get<std::string>();
    }
    out.spec.drafter_flag = str_field(item, "drafter_flag");
    out.spec.drafter_path = str_field(item, "drafter_path");
    out.spec.mmproj_path = str_field(item, "mmproj_path");
    out.spec.profile_path = str_field(item, "profile_path");
    out.spec.n_ctx = std::max<int64_t>(0, int_field(item, "n_ctx"));
    return true;
}

bool check_catalog_version(const json& doc, std::string* error) {
    if (!doc.contains("version")) return true;
    const json& v = doc["version"];
    std::string msg;
    if (!v.is_number_integer() || v.is_boolean()) {
        msg = "models-catalog.json: \"version\" must be an integer";
    } else if (const int64_t ver = v.get<int64_t>(); ver < 1 || ver > kModelCatalogVersion) {
        msg = "models-catalog.json: unsupported version " + std::to_string(ver) +
              " (supported: " + std::to_string(kModelCatalogVersion) + ")";
    }
    if (msg.empty()) return true;
    if (error)
        *error = std::move(msg);
    else
        std::fprintf(stderr, "tona-server: %s\n", msg.c_str());
    return false;
}

}  // namespace

std::vector<ModelCatalogEntry> load_model_catalog_file(const std::string& path, std::string* error) {
    std::vector<ModelCatalogEntry> out;
    if (error) error->clear();
    if (path.empty()) return out;
    std::ifstream f(path);
    if (!f) return out;
    std::stringstream ss;
    ss << f.rdbuf();
    const json doc = tona::safe_json_parse<json>(ss.str());
    const json* arr = nullptr;
    if (doc.is_array()) {
        arr = &doc;
    } else if (doc.is_object()) {
        if (!check_catalog_version(doc, error)) return out;
        if (doc.contains("models") && doc["models"].is_array()) arr = &doc["models"];
    }
    if (!arr) return out;
    for (const json& item : *arr) {
        ModelCatalogEntry e;
        if (parse_catalog_entry(item, e)) out.push_back(std::move(e));
    }
    return out;
}

std::vector<ModelCatalogEntry> scan_models_dir(const std::string& dir) {
    std::vector<ModelCatalogEntry> out;
    if (dir.empty()) return out;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return out;
    std::vector<fs::path> subdirs;
    for (const auto& entry : fs::directory_iterator(dir, ec))
        if (entry.is_directory(ec)) subdirs.push_back(entry.path());
    std::sort(subdirs.begin(), subdirs.end());
    for (const fs::path& sub : subdirs) {
        const std::string id = sub.filename().string();
        if (is_non_model_dir(id)) continue;
        const std::string gguf = pick_model_gguf(sub);
        if (gguf.empty()) continue;
        ModelCatalogEntry e;
        e.id = id;
        e.spec.model_path = gguf;
        out.push_back(std::move(e));
    }
    return out;
}

size_t register_catalog_entries(ModelPool& pool, const std::vector<ModelCatalogEntry>& entries,
                                const std::string& primary_path, const SlotInitFn& on_new_slot) {
    std::lock_guard<std::mutex> cat_lock(pool.catalog_mutex());
    const std::string primary_norm = norm_path(primary_path);
    size_t added = 0;
    for (const ModelCatalogEntry& e : entries) {
        if (e.id.empty() || e.spec.model_path.empty()) continue;
        const bool is_primary = !primary_norm.empty() && norm_path(e.spec.model_path) == primary_norm;
        const auto active_slot = pool.active();
        if (is_primary && pool.identity_of(*active_slot).id == "default") {
            pool.fill_slot_spec(*active_slot, e);
            pool.set_slot_task(*active_slot, e.task);
            pool.set_default_identity(e.id, e.display_name);
            continue;
        }
        if (auto existing = pool.find(e.id)) {
            pool.set_slot_task(*existing, e.task);
            continue;
        }
        if (is_primary) {
            pool.set_slot_task(*active_slot, e.task);
            continue;
        }
        // Populate all metadata and attach lifecycle before publishing into slots_ under mu_.
        auto slot = std::make_shared<ModelSlot>();
        slot->id = e.id;
        slot->display_name = e.display_name;
        slot->task = e.task;
        slot->spec = e.spec;
        if (on_new_slot) on_new_slot(*slot);
        if (pool.add_populated(slot)) {
            added++;
        } else if (slot->lifecycle) {
            slot->lifecycle->shutdown();
        }
    }
    return added;
}

}  // namespace tona::server
