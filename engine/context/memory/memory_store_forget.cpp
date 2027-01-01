// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deleting what the project memory took from a chat (#1644).
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <set>

#include "context/memory/memory_overlap.h"
#include "context/memory/memory_store.h"
#include "context/memory/memory_thresholds.h"

namespace tona::context {

namespace {

// `chat` was a second source of the entry: it stops being one. Returns true when the entry changed
bool leave_source(MemoryEntry& e, const std::string& chat) {
    if (chat.empty() || e.chat == chat) return false;
    const auto it = std::find(e.also.begin(), e.also.end(), chat);
    if (it == e.also.end()) return false;
    e.also.erase(it);
    return true;
}

// The first source `chat` is deleted: another chat that said it takes over. False when there is none
bool next_source(MemoryEntry& e, const std::string& chat) {
    if (chat.empty() || e.chat != chat || e.also.empty()) return false;
    e.chat = e.also.front();
    e.also.erase(e.also.begin());
    return true;
}

// What the deletion of `chat` does to the entries of one project: the ids that go, and whether anything changed
struct ChatScan {
    std::set<std::string> gone;
    bool changed = false;
};

ChatScan scan_chat(MemoryProject& work, const std::string& chat, ChatForgot& out) {
    ChatScan scan;
    for (auto& e : work.entries) {
        scan.changed |= leave_source(e, chat);
        if (!(chat.empty() ? !e.chat.empty() : e.chat == chat)) continue;
        if (next_source(e, chat)) {  // the next chat that said it is the source now: the entry stays
            scan.changed = true;
        } else if (e.kept) {
            out.kept += e.status == MemoryStatus::Active;
        } else {
            scan.gone.insert(e.id);
        }
    }
    return scan;
}

// The entries that go, and the older statement that a removed entry replaced (unless the user asked for that one)
void drop_entries(MemoryProject& work, const std::set<std::string>& gone, ChatForgot& out) {
    std::vector<MemoryEntry> left;
    for (auto& e : work.entries) {
        const bool older = gone.contains(e.superseded_by) && !e.kept;
        if (gone.contains(e.id) || older) {
            out.removed++;
        } else {
            left.push_back(std::move(e));
        }
    }
    work.entries = std::move(left);
}

// The entry a "forget" means: the best word match, or (no words) the newest of this chat. Empty when unsure: a weak
// match, or two that come close.
const MemoryEntry* best_match(const MemoryProject& p, const std::string& words, const std::string& session) {
    double best = 0.0, second = 0.0;
    const MemoryEntry* pick = nullptr;
    for (const auto& e : p.entries) {
        if (e.status != MemoryStatus::Active) continue;
        // With no words the newest entry of this chat is meant (the entries are in the order they were made)
        const double score =
            words.empty() ? (!session.empty() && e.session == session ? 1.0 : 0.0) : word_overlap(e.text, words);
        if (score <= 0.0) continue;
        if (words.empty() || score > best) {
            second = words.empty() ? 0.0 : best;
            best = score;
            pick = &e;
        } else {
            second = std::max(second, score);
        }
    }
    if (!pick || (!words.empty() && (best < kForgetMatch || best < second * kForgetMargin))) return nullptr;
    return pick;
}

const MemoryEntry* best_semantic_match(const MemoryProject& p, const std::string& words,
                                       const SemanticMatcher& semantic) {
    double best = 0.0, second = 0.0;
    const MemoryEntry* pick = nullptr;
    for (const auto& e : p.entries) {
        if (e.status != MemoryStatus::Active) continue;
        const double score = semantic.cosine(e.text, words);
        if (score <= 0.0) continue;
        if (score > best) {
            second = best;
            best = score;
            pick = &e;
        } else {
            second = std::max(second, score);
        }
    }
    if (!pick || best < kForgetCosine || best < second * kForgetCosineMargin) return nullptr;
    return pick;
}

}  // namespace

std::string MemoryStore::forget_best(uint64_t tenant, const std::string& key, const std::string& words,
                                     const std::string& session) {
    std::string id;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const MemoryProject* cur = load_locked(tenant, key);
        if (!cur || !cur->enabled) return {};
        const MemoryEntry* pick = best_match(*cur, words, session);
        if (!pick && !words.empty() && semantic_ && semantic_->active()) {
            pick = best_semantic_match(*cur, words, *semantic_);
        }
        if (!pick) return {};
        id = pick->id;
    }
    return erase(tenant, key, id) == StoreResult::Ok ? id : std::string{};
}

std::vector<uint64_t> MemoryStore::tenants() const {
    std::vector<uint64_t> out;
    if (!active()) return out;
    const std::lock_guard<std::mutex> lock(mu_);
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
        if (ec) break;
        const std::string name = de.path().filename().string();
        if (name.size() < 18 || name[16] != '-' || de.path().extension() != ".json") continue;
        uint64_t t = 0;
        const auto parsed = std::from_chars(name.data(), name.data() + 16, t, 16);
        if (parsed.ec == std::errc() && parsed.ptr == name.data() + 16 &&
            std::find(out.begin(), out.end(), t) == out.end())
            out.push_back(t);
    }
    return out;
}

ChatForgot MemoryStore::forget_chat(std::optional<uint64_t> tenant, const std::string& chat) {
    ChatForgot out;
    if (!active()) return out;
    if (tenant) return forget_in_tenant(*tenant, chat);
    for (const uint64_t t : tenants()) {
        const ChatForgot one = forget_in_tenant(t, chat);
        out.removed += one.removed, out.kept += one.kept;
    }
    return out;
}

ChatForgot MemoryStore::forget_in_tenant(uint64_t tenant, const std::string& chat) {
    ChatForgot out;
    for (const MemoryProject& listed : list(tenant)) {
        const std::lock_guard<std::mutex> lock(mu_);
        const MemoryProject* cur = load_locked(tenant, listed.key);
        if (!cur) continue;
        MemoryProject work = *cur;
        const ChatScan scan = scan_chat(work, chat, out);
        if (scan.gone.empty()) {
            if (scan.changed) (void)save_locked(tenant, work);
            continue;
        }
        drop_entries(work, scan.gone, out);
        (void)save_locked(tenant, work);
    }
    return out;
}

}  // namespace tona::context
