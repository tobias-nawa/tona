// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/model_pool.h"

#include <utility>

namespace tona::server {

ModelPool::ModelPool() { add("default", true); }

ModelSlot& ModelPool::add(std::string id, bool make_default) {
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i]->id == id) {
            if (make_default) default_idx_ = i;
            return *slots_[i];
        }
    }
    auto slot = std::make_unique<ModelSlot>();
    slot->id = std::move(id);
    slots_.push_back(std::move(slot));
    if (make_default || slots_.size() == 1) default_idx_ = slots_.size() - 1;
    return *slots_.back();
}

void ModelPool::set_default_identity(std::string id, std::string display_name) {
    std::lock_guard<std::mutex> lock(mu_);
    ModelSlot& s = *slots_[default_idx_];
    if (!id.empty()) s.id = std::move(id);
    if (!display_name.empty()) s.display_name = std::move(display_name);
}

SlotIdentity ModelPool::identity_of(const ModelSlot& slot) const {
    std::lock_guard<std::mutex> lock(mu_);
    return {slot.id, slot.display_name};
}

ModelSlot* ModelPool::resolve_locked(const std::string& requested_model) const {
    if (slots_.empty()) return nullptr;
    if (requested_model.empty() || requested_model == "default") return slots_[default_idx_].get();
    for (const auto& s : slots_)
        if (s->id == requested_model) return s.get();
    // Single-model servers accept arbitrary client model names (e.g. Claude Code's claude-sonnet-*)
    if (slots_.size() == 1) return slots_[default_idx_].get();
    return nullptr;
}

ModelSlot* ModelPool::resolve(const std::string& requested_model) {
    std::lock_guard<std::mutex> lock(mu_);
    return resolve_locked(requested_model);
}

const ModelSlot* ModelPool::resolve(const std::string& requested_model) const {
    std::lock_guard<std::mutex> lock(mu_);
    return resolve_locked(requested_model);
}

ModelSlot& ModelPool::active() {
    std::lock_guard<std::mutex> lock(mu_);
    return *slots_[default_idx_];
}

const ModelSlot& ModelPool::active() const {
    std::lock_guard<std::mutex> lock(mu_);
    return *slots_[default_idx_];
}

std::vector<ModelSlot*> ModelPool::all() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<ModelSlot*> out;
    out.reserve(slots_.size());
    for (const auto& s : slots_) out.push_back(s.get());
    return out;
}

size_t ModelPool::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return slots_.size();
}

}  // namespace tona::server
