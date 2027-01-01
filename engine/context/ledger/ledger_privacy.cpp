// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Forgetting a ledger item erases it; only a salted hash stays, so that extraction cannot bring the sentence back.
#include <cctype>
#include <random>

#include "context/ledger/ledger.h"
#include "context/ledger/secrets.h"

namespace tona::context {

namespace {

// FNV-1a over the salt and the normalized text (lower case, one space between words)
std::string forget_hash(uint64_t salt, std::string_view text) {
    uint64_t h = 1469598103934665603ULL ^ salt;
    bool space = true;
    const auto mix = [&h](unsigned char c) {
        h ^= c;
        h *= 1099511628211ULL;
    };
    for (const unsigned char c : text) {
        if (std::isspace(c) != 0) {
            if (!space) mix(' ');
            space = true;
        } else {
            mix(static_cast<unsigned char>(std::tolower(c)));
            space = false;
        }
    }
    return std::to_string(h);
}

}  // namespace

bool Ledger::forget_by_id(const std::string& id, const std::string& reason) {
    (void)reason;  // the caller's words may quote the item
    LedgerItem* item = find_mut(id);
    if (!item) return false;
    if (salt_ == 0) {
        std::random_device rd;
        salt_ = (static_cast<uint64_t>(rd()) << 32) ^ rd() ^ 0x9e3779b97f4a7c15ULL;
    }
    if (!item->text.empty()) forgotten_.insert(forget_hash(salt_, item->text));
    item->text.clear();
    item->subject.clear();
    item->anchors.clear();
    item->scope.clear();
    item->superseded_by.clear();
    item->status = LedgerStatus::Resolved;
    item->pinned = false;
    item->reason = "forgotten by user";
    ++mutations_;
    return true;
}

bool Ledger::is_forgotten(std::string_view text) const {
    return salt_ != 0 && forgotten_.contains(forget_hash(salt_, text));
}

bool Ledger::refuses(std::string_view text) const { return contains_secret(text) || is_forgotten(text); }

}  // namespace tona::context
