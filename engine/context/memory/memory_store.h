// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The files of project memory (#1642): one JSON file per tenant and project, 0600 in a 0700 folder, atomic replace, a
// size cap. A deleted entry loses its text from the file (the copies in `replaced` and in a replaced entry too); only
// a salted hash stays, so that extraction does not bring the sentence back from a chat that still holds it.
// Tenants and projects never share a file: the name holds both, and the file is checked against them on load.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "context/memory/memory_semantic.h"
#include "context/memory/memory_types.h"

namespace tona::context {

enum class StoreResult {
    Ok,
    NotFound,
    Disabled,
    Empty,
    TooLong,
    Secret,
    Hidden,
    Erased,
    Full,
    BadKey,
    Failed,
    StillThere
};

const char* store_result_reason(StoreResult r);  // empty, too_long, secret, ... (the `reason` of a 422)

struct NewEntry {
    MemoryKind kind = MemoryKind::Fact;
    std::string text;
    MemoryStrength strength = MemoryStrength::Sure;
    std::string session;
    // The user typed it in the app or with `tona memory add`: it is sure, and it also overrides the hash of an erased
    // text. An entry that comes out of a chat never does.
    bool by_hand = false;
    // The sentence came from the first user message of its chat. The same sentence in the first message of every chat
    // is what a client writes on its own, not what a user says again: it never becomes sure by repetition.
    bool opening = false;
    // The sentence came in a message that asks something ("Which database does it use? Answer in one word."). It
    // shapes that answer: saying it again with another question in another chat is no sign of a standing wish, so it
    // never becomes sure by repetition either.
    bool attached = false;
    std::string chat;   // tag of the chat (hex), empty when the request names none
    bool kept = false;  // the user asked for it on purpose ("remember that"): deleting its chat keeps it
};

// What deleting one chat or all chats did to the notes of a tenant
struct ChatForgot {
    size_t removed = 0;  // entries that came out of the chat and went with it
    size_t kept = 0;     // entries from the chat that stay because the user asked for them
};

struct ProjectLabel {
    std::string name;
    std::string path;
};

class MemoryStore {
public:
    // `dir` empty: nothing is read or written.
    explicit MemoryStore(std::filesystem::path dir);

    bool active() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    void set_clock(std::function<std::string()> today) { today_ = std::move(today); }
    void set_semantic(std::shared_ptr<SemanticMatcher> matcher);
    std::shared_ptr<SemanticMatcher> semantic() const;

    std::optional<MemoryProject> get(uint64_t tenant, const std::string& key) const;
    std::vector<MemoryProject> list(uint64_t tenant) const;

    // Turning a project on creates its file. Turning it off keeps the file (the user's entries stay) and writes nothing
    // else.
    StoreResult set_enabled(uint64_t tenant, const std::string& key, bool enabled, const ProjectLabel& label = {});

    // Adds an entry to an enabled project. A text that equals a live entry adds nothing (`id` names that one); said
    // again in another chat, a noted entry becomes sure. A text close to a live entry of the same kind replaces it (the
    // old one becomes Replaced).
    StoreResult add(uint64_t tenant, const std::string& key, const NewEntry& e, std::string* id = nullptr);
    // New text for an entry; the old text is kept as `replaced`.
    StoreResult edit(uint64_t tenant, const std::string& key, const std::string& id, const std::string& text);
    // A noted entry becomes sure.
    StoreResult make_sure(uint64_t tenant, const std::string& key, const std::string& id);
    // "Forget that": erases the one entry that `words` (the user's words after the cue) names, or, with no words, the
    // newest entry of `session`. With two close matches nothing changes. Returns the id, or empty when nothing was
    // erased; never erases two.
    std::string forget_best(uint64_t tenant, const std::string& key, const std::string& words,
                            const std::string& session);

    // Deleting a chat: removes the entries of all projects of the tenant that came out of that chat (tag `chat`, hex)
    // and that the user did not ask for. An entry that the user asked for stays and is counted in `kept`. Nothing is
    // added to the erased hashes, so another chat can bring the statement back. An empty `chat` means every chat that
    // has a tag.
    // No tenant: the notes of every tenant of this folder (the delete route acts for the whole server)
    ChatForgot forget_chat(std::optional<uint64_t> tenant, const std::string& chat);
    std::vector<uint64_t> tenants() const;
    ChatForgot forget_in_tenant(uint64_t tenant, const std::string& chat);

    // The setting for every project that has none of its own, per tenant. On by default; `tona memory off --all`
    // switches the default and existing projects of the tenant off.
    bool default_enabled(uint64_t tenant) const;
    StoreResult set_default(uint64_t tenant, bool enabled);
    // The project's own setting wins over the default; a project without a file follows the default.
    bool effective_enabled(uint64_t tenant, const std::string& key) const;
    // Erases the entry, its `replaced` text, and the entries it replaced.
    StoreResult erase(uint64_t tenant, const std::string& key, const std::string& id);
    // Removes the file.
    StoreResult erase_project(uint64_t tenant, const std::string& key);
    // Moves the entries of `from` (whose folder is gone) into `to`, then removes `from`.
    StoreResult adopt(uint64_t tenant, const std::string& to, const std::string& from,
                      const std::function<bool(const std::string&)>& folder_exists);

    // Remembers that something was done once (a salted hash of `token`), so an old chat read again does not do it
    // twice. Used for "forget that", which must never erase a second entry.
    StoreResult note_done(uint64_t tenant, const std::string& key, const std::string& token);

    // True when the text was erased from this project and no user has put it back by hand.
    bool refuses(uint64_t tenant, const std::string& key, const std::string& text) const;

private:
    struct Slot {
        MemoryProject project;
        bool loaded = false;
    };
    using Id = std::pair<uint64_t, std::string>;

    std::filesystem::path file_for(uint64_t tenant, const std::string& key) const;
    std::vector<std::string> list_keys_locked(uint64_t tenant) const;
    MemoryProject* load_locked(uint64_t tenant, const std::string& key) const;
    StoreResult save_locked(uint64_t tenant, MemoryProject& p) const;
    std::string today() const;

    std::filesystem::path dir_;
    std::function<std::string()> today_;
    mutable std::mutex mu_;
    std::shared_ptr<SemanticMatcher> semantic_;
    mutable std::map<Id, Slot> cache_;
    mutable std::map<uint64_t, bool> defaults_;
};

// The hash that an erased text leaves behind (salt and text normalized to lower case with single blanks).
std::string erased_hash(const std::string& salt, const std::string& text);

}  // namespace tona::context
