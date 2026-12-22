// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The seams of the prompt cache and the warm-up follow from what each chat format says about its message tokens: the
// last-message seam is the start of the last message before the answer in every family, for the shapes of real use.
#include <array>
#include <cstdio>
#include <string>
#include <vector>

#include "models/chat/chat.h"
#include "models/chat/chat_format.h"
#include "server/cache/message_seams.h"
#include "testing/test_support.h"

using tona::server::ChatFormat;
using tona::server::json;
using tona::server::Message;
using tona::server::MessageSeams;

namespace {

// What each family really does, written down independently of the format classes: the strings that open a message, and
// whether the rendered prompt ends with an opener for the answer
struct Facts {
    tona::ChatFamily family;
    std::vector<std::string> openers;
    bool answer_opener;
};

std::vector<Facts> facts() {
    return {
        {tona::ChatFamily::Qwen3Coder, {"<|im_start|>"}, true},
        {tona::ChatFamily::Qwen35, {"<|im_start|>"}, true},
        {tona::ChatFamily::Qwen4, {"<|im_start|>"}, true},
        {tona::ChatFamily::Nemotron, {"<|im_start|>"}, true},
        {tona::ChatFamily::Kolibri, {"<|im_start|>"}, true},
        {tona::ChatFamily::GraniteDocling, {"<|start_of_role|>"}, true},
        {tona::ChatFamily::Inkling,
         {"<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>"},
         false},
        {tona::ChatFamily::Mistral3, {"[SYSTEM_PROMPT]", "[INST]", "[TOOL_RESULTS]"}, false},
    };
}

constexpr int32_t kFiller = 1000;

// A rendered prompt as tokens: an id for each opener of the family (the position in its list), and filler tokens for
// all other text; where the marker of a message starts is recorded
struct Tokens {
    std::vector<int32_t> ids;
    std::vector<size_t> marker;  // marker[i]: the first token of the text that holds "ZQ<i>Q"
};

std::string marker_text(size_t i) { return "ZQ" + std::to_string(i) + "Q"; }

// Template text: an id for each opener, a filler token for 4 characters of other text; records where markers start
void scan_scaffold(const Facts& f, const std::string& text, Tokens& t) {
    size_t run = 0;
    for (size_t at = 0; at < text.size();) {
        int found = -1;
        for (size_t k = 0; k < f.openers.size(); k++)
            if (text.compare(at, f.openers[k].size(), f.openers[k]) == 0) found = static_cast<int>(k);
        for (size_t i = 0; i < t.marker.size(); i++)
            if (text.compare(at, marker_text(i).size(), marker_text(i)) == 0) t.marker[i] = t.ids.size();
        if (found >= 0) {
            t.ids.push_back(found + 1);
            at += f.openers[static_cast<size_t>(found)].size();
            run = 0;
        } else {
            if (run++ % 4 == 0) t.ids.push_back(kFiller);
            at++;
        }
    }
}

Tokens tokenize(const Facts& f, const ChatFormat& fmt, const std::vector<Message>& msgs) {
    Tokens t;
    t.marker.assign(msgs.size(), 0);
    for (const auto& piece : fmt.render_pieces(msgs, json::array(), false, "")) {
        if (!piece.content) {
            scan_scaffold(f, piece.text, t);
            continue;
        }
        for (size_t i = 0; i < msgs.size(); i++)
            if (piece.text.contains(marker_text(i))) t.marker[i] = t.ids.size();
        t.ids.insert(t.ids.end(), std::max<size_t>(1, piece.text.size() / 4), kFiller);
    }
    return t;
}

MessageSeams seams_of(const Facts& f, const ChatFormat& fmt) {
    MessageSeams s;
    for (const auto& o : fmt.message_openers()) {
        for (size_t k = 0; k < f.openers.size(); k++)
            if (o == f.openers[k]) s.openers.push_back(static_cast<int32_t>(k + 1));
    }
    s.answer_opener = !fmt.answer_opener().empty();
    s.closing = fmt.closing_tokens();
    return s;
}

Message msg(const char* role, size_t i, size_t pad = 40) {
    return {role, "ZQ" + std::to_string(i) + "Q " + std::string(pad, 'x'), "", {}, ""};
}

// The last opener before the text of message i: where that message starts
size_t start_of(const Facts& f, const Tokens& t, size_t i) {
    for (size_t k = t.marker[i]; k-- > 0;)
        if (t.ids[k] >= 1 && static_cast<size_t>(t.ids[k]) <= f.openers.size()) return k;
    return 0;
}

std::vector<Message> tool_steps(size_t n) {
    std::vector<Message> m = {msg("system", 0), msg("user", 1)};
    for (size_t s = 0; s < n; s++) {
        Message call{"assistant", "", "", {}, ""};
        call.calls.push_back({"c" + std::to_string(s), "Read", json{{"path", "f"}}});
        m.push_back(call);
        Message res = msg("tool", m.size(), 400);
        res.call_id = "c" + std::to_string(s);
        m.push_back(res);
    }
    return m;
}

void check_shape(const Facts& f, const ChatFormat& fmt, const std::vector<Message>& msgs, const char* shape) {
    const Tokens t = tokenize(f, fmt, msgs);
    const MessageSeams s = seams_of(f, fmt);
    const size_t want = start_of(f, t, msgs.size() - 1);
    const size_t got = s.last_message_start(t.ids, 0);
    if (got != want) std::fprintf(stderr, "%s: seam %zu, the last message starts at %zu\n", shape, got, want);
    EXPECT(got == want && want > 0);
    // The warm-up head reaches into the last message (it is long) and never past what the follow-up shares
    const size_t cut = s.warm_cut(t.ids, 16);
    if (cut <= want)
        std::fprintf(stderr, "%s: warm head %zu does not reach the last message at %zu\n", shape, cut, want);
    EXPECT(cut > want && cut + 16 <= t.ids.size());
}

void test_family(const Facts& f) {
    const ChatFormat& fmt = tona::server::chat_format(f.family);
    const MessageSeams s = seams_of(f, fmt);
    EXPECT(s.openers.size() == f.openers.size() && s.answer_opener == f.answer_opener);

    check_shape(f, fmt, {msg("system", 0), msg("user", 1, 400), msg("assistant", 2, 400), msg("user", 3, 400)},
                "plain chat");
    check_shape(f, fmt, tool_steps(20), "one user message, 20 tool steps");

    // A document, a fixed answer and a changing last question: both variants share everything before the last message
    std::vector<Message> a = {msg("system", 0), msg("user", 1, 800), msg("assistant", 2, 200), msg("user", 3, 120)};
    std::vector<Message> b = a;
    b[3].content = "ZQ3Q another question of another length " + std::string(60, 'y');
    const Tokens ta = tokenize(f, fmt, a), tb = tokenize(f, fmt, b);
    const size_t sa = s.last_message_start(ta.ids, 0), sb = s.last_message_start(tb.ids, 0);
    EXPECT(sa == sb && sa > 0);
    EXPECT(std::equal(ta.ids.begin(), ta.ids.begin() + static_cast<ptrdiff_t>(sa), tb.ids.begin()));
    EXPECT(sa == start_of(f, ta, 3));

    // Warm-up, then the real request: the head of the warm-up is a prefix of the real prompt
    std::vector<Message> warm = {msg("system", 0), msg("user", 1, 600)};
    std::vector<Message> real = warm;
    real.push_back(msg("assistant", 2, 100));
    real.push_back(msg("user", 3, 100));
    const Tokens tw = tokenize(f, fmt, warm), tr = tokenize(f, fmt, real);
    const size_t head = s.warm_cut(tw.ids, 16);
    EXPECT(head > start_of(f, tw, 1) && head <= tr.ids.size());
    EXPECT(std::equal(tw.ids.begin(), tw.ids.begin() + static_cast<ptrdiff_t>(head), tr.ids.begin()));
}

}  // namespace

int main() {
    return tona::test::run("test_message_seams", [] {
        for (const Facts& f : facts()) test_family(f);
    });
}
