// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Project memory (#1642): lasting rules, decisions, facts and dead ends of one project, carried into its new chats.
// Plain data types shared by the store, the extraction gate, the selection and the routes.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tona::context {

enum class MemoryKind { Rule, Decision, Fact, DeadEnd };
// `Sure` acts as a rule in every new chat of the project; `Noted` is used only when it matches the request and is
// worded as something the user said, not as a rule. Nothing waits for the user's approval.
enum class MemoryStrength { Sure, Noted };
enum class MemoryStatus { Active, Replaced };

const char* memory_kind_name(MemoryKind k);  // rule, decision, fact, dead_end
bool parse_memory_kind(std::string_view name, MemoryKind& out);
const char* memory_strength_name(MemoryStrength s);  // sure, noted
bool parse_memory_strength(std::string_view name, MemoryStrength& out);
const char* memory_status_name(MemoryStatus s);  // active, replaced
bool parse_memory_status(std::string_view name, MemoryStatus& out);

struct MemoryEntry {
    std::string id;  // M1, M2, ...
    MemoryKind kind = MemoryKind::Fact;
    std::string text;
    std::string date;     // YYYY-MM-DD (UTC) of creation
    std::string session;  // the source session: a hash of the chat the entry came from, never the chat's own text
    MemoryStrength strength = MemoryStrength::Sure;
    MemoryStatus status = MemoryStatus::Active;
    std::string replaced;       // the text before the last edit, until the entry is deleted
    std::string superseded_by;  // id of the entry that replaced this one (status Replaced)
    std::string chat;           // tag of the first chat the entry came from (hex, see chat_tag_of); empty: none known
    // Other chats that said the same statement (merged into this entry): deleting the first chat leaves the entry to
    // the next one
    std::vector<std::string> also;
    bool kept =
        false;  // the user asked for it ("remember that", by hand, made sure or edited): a deleted chat keeps it
    // The distinct words of `text` as sorted hashes, for the comparison of statements; filled when first needed and
    // again when the text changed (memory_store.cpp)
    mutable std::vector<uint64_t> words;
    mutable size_t words_of_text = 0;
};

// One project of one tenant, as stored in its file.
struct MemoryProject {
    std::string key;   // 16 hex digits, hash of the git root (project_key.h)
    std::string name;  // folder name, as the launcher sent it
    std::string path;  // folder, as the launcher sent it: shown to the user, never opened by the server
    bool enabled = false;
    int next_id = 1;
    std::string salt;                 // random, for the hashes of erased texts
    std::vector<std::string> erased;  // salted hashes of erased texts: extraction cannot bring them back
    std::vector<MemoryEntry> entries;
};

}  // namespace tona::context
