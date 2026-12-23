// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/last_resort.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "context/tool_mask.h"

namespace tona::context {

namespace {

struct Ladder {
    std::vector<Message>& m;
    size_t& prompt;
    const LadderInput& in;
    const TokenCounter& count;
    LadderStats st;
    // Bytes per token of a message's content, measured once per message that is clipped (one count of its text): the
    // script and the kind of text decide it (English prose 3, code 3, German 4.7, Japanese 4 to 6, Russian 6.5 to 8)
    std::unordered_map<size_t, double> density;

    double bytes_per_token(size_t i) {
        const auto it = density.find(i);
        if (it != density.end()) return it->second;
        const size_t tokens = std::max<size_t>(count(m[i].content), 1);
        return density[i] = std::max(1.0, static_cast<double>(m[i].content.size()) / static_cast<double>(tokens));
    }
    size_t chars_of(size_t i, size_t tokens) {
        return static_cast<size_t>(std::ceil(static_cast<double>(tokens) * bytes_per_token(i)));
    }
    // The tokens that a clip adds as its note (the text of the note with a hint, counted)
    size_t note_tokens(size_t i) const {
        const std::string hint = restore_hint(find_call(m, i));
        return count("\n[... 99999 bytes omitted ...]\n\n[Clipped from 99999 chars to fit the context. " + hint + "]");
    }

    bool fits() const { return prompt <= in.window; }
    size_t excess() const { return prompt > in.window ? prompt - in.window : 0; }

    void replace_content(size_t i, std::string text) {
        const size_t before = message_tokens(m[i], count);
        m[i].content = std::move(text);
        prompt = prompt - std::min(prompt, before) + message_tokens(m[i], count);
    }
};

size_t last_user(const std::vector<Message>& m) {
    for (size_t i = m.size(); i-- > 0;) {
        if (m[i].role == "user" && !m[i].content.empty()) return i;
    }
    return 0;
}

// First tool message of the trailing group of results (the outputs the model has not answered yet).
size_t last_group(const std::vector<Message>& m) {
    size_t i = m.size();
    while (i > 0 && m[i - 1].role == "tool") i--;
    return i;
}

std::string clipped(const std::vector<Message>& m, size_t i, size_t keep_chars) {
    const std::string& c = m[i].content;
    const std::string hint = restore_hint(find_call(m, i));
    return clip_middle(c, keep_chars * 3 / 5, keep_chars * 2 / 5) + "\n[Clipped from " + std::to_string(c.size()) +
           " chars to fit the context." + (hint.empty() ? "]" : " " + hint + "]");
}

// Tool messages in [from, to) by size, largest first.
std::vector<size_t> by_size(const std::vector<Message>& m, size_t from, size_t to) {
    std::vector<size_t> idx;
    for (size_t i = from; i < to; i++) {
        if (m[i].role == "tool") idx.push_back(i);
    }
    std::stable_sort(idx.begin(), idx.end(),
                     [&](size_t a, size_t b) { return m[a].content.size() > m[b].content.size(); });
    return idx;
}

// Step 2. Each round cuts the largest outputs to a quarter of their size, the next round to a quarter again, down to a
// floor of 1/64 of the window per output (a head and tail that still show what the output was).
void clip_largest(Ladder& l, size_t group) {
    const size_t floor_tokens = std::max<size_t>(l.in.window / 64, 1);
    for (size_t round = 0; round < 4 && !l.fits(); round++) {
        for (const size_t i : by_size(l.m, l.in.protected_head, group)) {
            if (l.fits()) return;
            const size_t size = l.m[i].content.size();
            if (size <= floor_tokens) continue;  // a token is at least one byte: nothing left to cut, nothing to count
            const size_t keep = std::max(size / 4, l.chars_of(i, floor_tokens));
            if (keep >= size) continue;
            std::string text = clipped(l.m, i, keep);
            if (text.size() >= size) continue;
            l.replace_content(i, std::move(text));
            l.st.clips++;
        }
    }
}

std::string step_digest(const std::vector<Message>& m, size_t tool_idx) {
    return "[output omitted: " + tool_label_for(m, tool_idx) + ", " + std::to_string(m[tool_idx].content.size()) +
           " chars]";
}

// Step 3. A finished step keeps its call and its results (the pairs stay complete); the arguments shrink to the path
// and each result to one line.
void drop_steps(Ladder& l, size_t group) {
    const size_t from = std::max(l.in.protected_head, last_user(l.m) + 1);
    const size_t last_step = group > 0 ? group - 1 : 0;  // the call that the newest results answer
    for (size_t i = from; i < last_step && !l.fits(); i++) {
        if (l.m[i].role != "assistant" || l.m[i].calls.empty()) continue;
        const size_t before = message_tokens(l.m[i], l.count);
        for (auto& c : l.m[i].calls) {
            json small = json::object();
            for (const char* k : {"file_path", "path", "filePath", "filename", "file", "notebook_path"}) {
                if (c.args.is_object() && c.args.contains(k)) small[k] = c.args[k];
            }
            c.args = std::move(small);
        }
        l.prompt = l.prompt - std::min(l.prompt, before) + message_tokens(l.m[i], l.count);
        for (size_t k = i + 1; k < last_step && l.m[k].role == "tool"; k++) {
            const std::string line = step_digest(l.m, k);
            if (line.size() < l.m[k].content.size()) l.replace_content(k, line);
        }
        l.st.dropped++;
    }
}

// Step 4. Only the newest results are left; cut the largest of them by what is missing.
void clip_newest(Ladder& l, size_t group) {
    for (const size_t i : by_size(l.m, group, l.m.size())) {
        if (l.fits()) return;
        const size_t size = l.m[i].content.size();
        const size_t cut = l.chars_of(i, l.excess() + l.note_tokens(i));
        const size_t floor_chars = l.chars_of(i, std::max<size_t>(l.in.window / 64, 1));
        const size_t keep = size > cut + floor_chars ? size - cut : std::min(size, floor_chars);
        if (keep >= size) continue;
        std::string text = clipped(l.m, i, keep);
        if (text.size() >= size) continue;
        l.replace_content(i, std::move(text));
        l.st.newest_clips++;
    }
}

}  // namespace

LadderStats run_last_resort(std::vector<Message>& sent, size_t& prompt_tokens, const LadderInput& in,
                            const TokenCounter& count) {
    Ladder l{sent, prompt_tokens, in, count, {}, {}};
    if (l.fits()) return l.st;
    const size_t group = last_group(sent);
    clip_largest(l, group);
    drop_steps(l, group);
    // Rounds of clip_newest repeat while the excess shrinks: a cut sized with the density of the whole message misses a
    // little where the clipped part is denser or sparser than the rest.
    for (int round = 0; round < 4 && !l.fits(); round++) clip_newest(l, group);
    return l.st;
}

}  // namespace tona::context
