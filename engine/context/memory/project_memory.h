// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Project memory in a conversation (#1642): the marker, what the user's own words add to the store, and the block of
// notes that a new chat starts with. The block is chosen when the conversation is first seen and again at a batch event
// of Lookback (a compaction, a mask batch, the agent's own summary); between two events the same text goes into the
// same message, so the prompt cache keeps hitting. On by default: a project that is turned off (per project or via
// `tona memory off --all`) changes no prompt and writes nothing.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "context/memory/memory_corrections.h"
#include "context/memory/memory_gate.h"
#include "context/memory/memory_judge_queue.h"
#include "context/memory/memory_nomem.h"
#include "context/memory/memory_select.h"
#include "context/memory/memory_semantic.h"
#include "context/memory/memory_store.h"

namespace tona::context {

// Who asks: the tenant (API key), the project (headers of the launcher), and the chat.
struct MemoryScope {
    uint64_t tenant = 0;
    std::string key;  // empty: the request names no project, so there is no project memory
    std::string name;
    std::string path;
    std::string session;  // session key of the request, may be empty
    std::string chat;     // tag of the chat the request belongs to (hex), may be empty
};

struct MemoryPass {
    bool marker = false;  // the marker was in the first user message (and is removed)
    bool active = false;  // the project is enabled and the conversation takes part
    uint64_t conversation = 0;
    size_t reserved_tokens = 0;  // what the block of this conversation adds to the prompt, for the window arithmetic
};

struct ProjectView {
    std::string key, name, path;
    bool enabled = false;
    size_t sure = 0, noted = 0;
};

class ProjectMemory {
public:
    // `dir`: folder of the project files; empty switches the feature off.
    explicit ProjectMemory(const std::filesystem::path& dir);

    MemoryStore& store() { return store_; }
    const MemoryStore& store() const { return store_; }

    // Before Lookback sees the request: takes the marker out and adds what the user's words say to the store.
    MemoryPass begin(std::vector<Message>& msgs, const MemoryScope& scope);

    // Takes the marker out of a request that takes no part otherwise (helper and summary requests, Lookback off).
    void remove_marker(std::vector<Message>& msgs, const MemoryScope& scope);

    // After Lookback: puts the block into the system message. `event` says that the head of the prompt was rebuilt at
    // this request. `effective_ctx` is the window the prompt may fill.
    void finish(const MemoryPass& pass, std::vector<Message>& msgs, const MemoryScope& scope, bool event,
                size_t effective_ctx, const TokenCounter& count);

    // The same for counting tokens: the stored block when the conversation has one, else a fresh one that is not kept.
    void peek(std::vector<Message>& msgs, const MemoryScope& scope, size_t effective_ctx, const TokenCounter& count);

    // Projects of a tenant: those with a file, and those a launcher announced since the server started.
    std::vector<ProjectView> projects(uint64_t tenant) const;
    // What the label of a project is when the request names none.
    ProjectLabel label_of(uint64_t tenant, const std::string& key) const;
    // Remembers that a launcher started in this project (in RAM only; nothing is written for a project that is off).
    void announce(const MemoryScope& scope);
    // Entries that a text selects (the preview of the app and `tona memory`); `why` is "always" or "match".
    MemoryBlock preview(uint64_t tenant, const std::string& key, const std::string& text, size_t effective_ctx,
                        const TokenCounter& count) const;

    // The judge: while one is set, sentences found by wording alone wait for it instead of becoming noted entries. The
    // server calls judge_idle() when it is idle; `stop` says that a request came in.
    void set_judge_enabled(bool on) { judge_enabled_ = on; }
    // Optional semantic similarity matcher (backed by a local embedding model on CPU when installed).
    void set_semantic(std::shared_ptr<SemanticMatcher> matcher) { store_.set_semantic(std::move(matcher)); }
    size_t judge_waiting() const { return queue_.size(); }
    // Deleting a chat (`chat`: its tag in hex; empty: every chat with a tag): the entries that came out of it go, the
    // ones the user asked for stay and are counted, and the sentences of it that wait for the judge are dropped.
    ChatForgot forget_chat(std::optional<uint64_t> tenant, const std::string& chat) {
        queue_.erase_chat(tenant, chat);
        corrections_.erase_chat(tenant, chat);
        return store_.forget_chat(tenant, chat);
    }
    template <typename Stop>
    size_t judge_idle(MemoryJudge& judge, const JudgeThresholds& t, size_t max_items, Stop stop) {
        const size_t added = queue_.run(judge, t, store_, max_items, stop);
        judged_added_ += static_cast<int64_t>(added);
        return added;
    }

    // Counters for the status of the server.
    json status() const;

private:
    struct Conversation {
        std::string block;
        size_t tokens = 0;
        bool chosen = false;  // the block is decided (it may be empty); it stays until the next batch event
        std::unordered_set<uint64_t> scanned;
        uint64_t used = 0;
    };

    uint64_t conversation_id(const std::vector<Message>& msgs, const MemoryScope& scope) const;
    // `opening`: the message is the first user message of its chat (NewEntry::opening)
    void queue_for_judge(const std::string& content, const std::vector<GateCandidate>& found, const MemoryScope& scope,
                         uint64_t conversation, bool opening);
    void store_candidate(const MemoryScope& scope, const GateCandidate& g, uint64_t conversation, bool opening,
                         bool attached);
    void observe_corrections(const std::string& content, const std::vector<GateCandidate>& found,
                             const MemoryScope& scope, uint64_t conversation, bool opening, bool attached);
    void scan(const std::vector<Message>& msgs, const MemoryScope& scope, uint64_t conversation);
    void forget(const MemoryScope& scope, const GateCandidate& g, uint64_t conversation, uint64_t message);
    Conversation& conversation_locked(uint64_t id);
    std::string query_of(const std::vector<Message>& msgs) const;
    void put_block(std::vector<Message>& msgs, const std::string& block) const;

    // True when the request belongs to a session that asked for no memory, or asks now (the marker is cut out).
    // `id` is the session as the request came in, before the marker left the first message.
    bool no_memory(std::vector<Message>& msgs, const MemoryScope& scope);

    MemoryStore store_;
    NoMemorySessions nomem_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, Conversation> conversations_;
    uint64_t tick_ = 0;
    std::map<std::pair<uint64_t, std::string>, std::pair<ProjectLabel, uint64_t>> seen_;

    std::atomic<int64_t> blocks_{0};
    std::atomic<int64_t> block_events_{0};
    std::atomic<int64_t> markers_{0};
    std::atomic<int64_t> added_sure_{0};
    std::atomic<int64_t> added_noted_{0};
    std::atomic<int64_t> forgotten_{0};
    std::atomic<int64_t> omitted_{0};
    std::atomic<int64_t> judged_added_{0};
    std::atomic<int64_t> corrections_proposed_{0};
    std::atomic<bool> judge_enabled_{false};
    JudgeQueue queue_;
    CorrectionTracker corrections_;
};

}  // namespace tona::context
