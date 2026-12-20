// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "offer/offer.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace tona::offer {

std::string basis_word(Basis b) {
    static const char* const words[] = {"measured", "provisional", "vendor", "independent", "open"};
    return words[static_cast<size_t>(b)];
}

const LanguageVerdict* ModelCard::verdict(const std::string& language) const {
    for (const auto& v : languages)
        if (v.language == language) return &v;
    return nullptr;
}

bool ModelCard::answers_to(const std::string& typed_lower) const {
    const auto same = [&](const std::string& s) {
        return std::ranges::equal(s, typed_lower, [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
        });
    };
    return same(name) || std::ranges::any_of(aliases, same);
}

const Rate* ModelCard::rate_at(uint32_t context_tokens) const {
    const auto pick = [&](bool single_only) -> const Rate* {
        const Rate* best = nullptr;
        for (const auto& r : rates) {
            if (single_only && r.agents != 1) continue;
            if (r.context_tokens <= context_tokens && (!best || r.context_tokens >= best->context_tokens)) best = &r;
        }
        if (!best)
            for (const auto& r : rates) {
                if (single_only && r.agents != 1) continue;
                if (!best || r.context_tokens < best->context_tokens) best = &r;
            }
        return best;
    };
    if (const Rate* r = pick(true)) return r;
    return pick(false);
}

namespace {

template <class T>
const T* find_by_id(const std::vector<T>& v, const std::string& id) {
    for (const auto& x : v)
        if (x.id == id) return &x;
    return nullptr;
}

}  // namespace

namespace {
const std::vector<Task>* g_fixture_tasks = nullptr;  // set by ScopedTaskFixture, only in tests
}

ScopedTaskFixture::ScopedTaskFixture(std::vector<Task> tasks) : tasks_(std::move(tasks)) { g_fixture_tasks = &tasks_; }
ScopedTaskFixture::~ScopedTaskFixture() { g_fixture_tasks = nullptr; }

const std::vector<Task>& active_tasks() { return g_fixture_tasks ? *g_fixture_tasks : tasks(); }

const Task* find_task(const std::string& id) { return find_by_id(active_tasks(), id); }

const HwClass* find_hw_class(const std::string& id) { return find_by_id(hw_classes(), id); }

const Offer* offer_for(const std::string& task, const std::string& hw_class) {
    for (const auto& o : offers())
        if (o.task == task && o.hw_class == hw_class) return &o;
    return nullptr;
}

const ModelCard* model_card(const std::string& id) { return find_by_id(model_cards(), id); }

}  // namespace tona::offer
