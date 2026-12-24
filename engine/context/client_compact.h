// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Recognizes the agent's own compaction (#1637): the request that asks the model for a summary and the first request
// after the history was replaced by that summary. Markers are text the agent writes; they can change with agent
// versions, so they live in one table (agent, version, place) and the replaced history is also found by structure.
// A marker only switches Lookback behavior (what is added to the prompt, what is not extracted); it grants nothing.
#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

#include "context/text.h"

namespace tona::context {

enum class ClientAgent { Unknown, ClaudeCode, Pi, OpenCode, Junie };
// Request: asks for a summary of the history. Resume: first request after the history became a summary. Side: a
// helper request of the agent (per-step summary, title) that is no conversation of the user.
enum class CompactionKind { None, Request, Resume, Side };
// Where in the history the marker text sits
enum class MarkerPlace {
    LastUserText,   // the instruction is the final user message
    FirstSystem,    // the instruction is the system prompt of a separate summary conversation
    FirstBodyUser,  // the summary is the first non-system message
};

struct ClientMarker {
    ClientAgent agent;
    const char* versions;  // agent versions the text was captured from
    CompactionKind kind;
    MarkerPlace place;
    bool at_start;        // text must start the message (else it may appear anywhere in it)
    size_t min_chars;     // shorter messages never match, so a quoted marker in a short note does nothing
    bool assistant_next;  // the summary is an assistant message right after the marker message
    const char* text;
};

const std::vector<ClientMarker>& client_markers();

struct ClientCompaction {
    CompactionKind kind = CompactionKind::None;
    ClientAgent agent = ClientAgent::Unknown;
    size_t index = 0;  // message that carries the instruction (Request) or the summary (Resume)
    size_t split =
        0;  // byte offset in that message where the instruction starts (the server merges adjacent user texts)
    size_t span = 1;  // messages the marker and the summary text take (2 when the summary is an assistant turn)
    // The request is a conversation of its own (system prompt of a summarizer), not the user's history plus an ask
    bool separate = false;
    explicit operator bool() const { return kind != CompactionKind::None; }
};

// Looks at `msgs` (system messages first) and reports a compaction request or the first request after one.
ClientCompaction detect_client_compaction(const std::vector<Message>& msgs);

// Number of messages from `section[i]` on that are a client summary (0 when `section[i]` is not one): its text restates
// what the ledger already holds, so the extractor must not turn the summarizer's wording into rules or goals.
size_t client_summary_span(const std::vector<Message>& section, size_t i);

}  // namespace tona::context
