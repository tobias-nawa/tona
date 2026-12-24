// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/client_compact.h"

#include "context/section.h"

namespace tona::context {

namespace {

// Offset of the marker in the message text, or npos. A marker that must start the message may follow whitespace only.
size_t marker_pos(const ClientMarker& mk, const Message& m) {
    const std::string_view text = m.content;
    size_t lead = 0;
    while (lead < text.size() && (text[lead] == ' ' || text[lead] == '\n' || text[lead] == '\t' || text[lead] == '\r'))
        lead++;
    const size_t pos =
        mk.at_start ? (text.substr(lead).starts_with(mk.text) ? lead : std::string_view::npos) : text.find(mk.text);
    // Shorter than `min_chars` from the marker on: a quoted marker in a short note, never a compaction
    if (pos == std::string_view::npos || text.size() - pos < mk.min_chars) return std::string_view::npos;
    return pos;
}

bool marker_hits(const ClientMarker& mk, const Message& m) { return marker_pos(mk, m) != std::string_view::npos; }

bool place_matches(const ClientMarker& mk, const std::vector<Message>& msgs, size_t body, size_t& index) {
    switch (mk.place) {
        case MarkerPlace::LastUserText:
            if (msgs.empty() || msgs.back().role != "user") return false;
            index = msgs.size() - 1;
            return true;
        case MarkerPlace::FirstSystem:
            if (msgs.empty() || msgs.front().role != "system") return false;
            index = 0;
            return true;
        case MarkerPlace::FirstBodyUser:
            if (body >= msgs.size() || msgs[body].role != "user") return false;
            index = body;
            return true;
    }
    return false;
}

}  // namespace

const std::vector<ClientMarker>& client_markers() {
    // Captured from Claude Code 2.1.354 (/compact) and pi 1.5.0 (compaction); OpenCode 1.18.35 and Junie 26.11.3 from
    // research/78-compaction.md section 9. Texts are the opening words the agent
    // writes; a changed wording needs a new row, and the structural check in SessionStore still sees the replaced
    // history.
    static const std::vector<ClientMarker> kMarkers = {
        {ClientAgent::ClaudeCode, "2.1.354", CompactionKind::Request, MarkerPlace::LastUserText, false, 1500, false,
         "CRITICAL: Respond with TEXT ONLY."},
        {ClientAgent::ClaudeCode, "2.1.354", CompactionKind::Request, MarkerPlace::LastUserText, false, 1500, false,
         "Your task is to create a detailed summary of the conversation so far"},
        {ClientAgent::ClaudeCode, "2.1.354", CompactionKind::Resume, MarkerPlace::FirstBodyUser, true, 0, false,
         "This session is being continued from a previous conversation that ran out of context."},
        {ClientAgent::Pi, "1.5.0", CompactionKind::Request, MarkerPlace::FirstSystem, true, 0, false,
         "You are a context summarization assistant."},
        {ClientAgent::Pi, "1.5.0", CompactionKind::Resume, MarkerPlace::FirstBodyUser, true, 0, false,
         "The conversation history before this point was compacted into the following summary:"},
        {ClientAgent::OpenCode, "1.18.35", CompactionKind::Request, MarkerPlace::FirstSystem, true, 0, false,
         "You are a context summarization agent"},
        {ClientAgent::OpenCode, "1.18.35", CompactionKind::Resume, MarkerPlace::FirstBodyUser, true, 0, true,
         "What did we do so far?"},
        {ClientAgent::Junie, "26.11.3", CompactionKind::Side, MarkerPlace::FirstSystem, true, 0, false,
         "You are a task step summarizer"},
    };
    return kMarkers;
}

ClientCompaction detect_client_compaction(const std::vector<Message>& msgs) {
    const size_t body = body_start(msgs);
    for (const ClientMarker& mk : client_markers()) {
        size_t index = 0;
        if (!place_matches(mk, msgs, body, index) || !marker_hits(mk, msgs[index])) continue;
        if (mk.assistant_next && (index + 1 >= msgs.size() || msgs[index + 1].role != "assistant")) continue;
        ClientCompaction cc{mk.kind,
                            mk.agent,
                            index,
                            0,
                            mk.assistant_next ? size_t{2} : size_t{1},
                            mk.place == MarkerPlace::FirstSystem};
        if (mk.place == MarkerPlace::LastUserText) cc.split = marker_pos(mk, msgs[index]);
        return cc;
    }
    return {};
}

size_t client_summary_span(const std::vector<Message>& section, size_t i) {
    if (i >= section.size() || section[i].role != "user") return 0;
    for (const ClientMarker& mk : client_markers()) {
        if (mk.kind != CompactionKind::Resume || !marker_hits(mk, section[i])) continue;
        if (!mk.assistant_next) return 1;
        if (i + 1 < section.size() && section[i + 1].role == "assistant") return 2;
    }
    return 0;
}

}  // namespace tona::context
